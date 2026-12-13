#include "range_check_overflow.hpp"
#include "counted_affine.hpp"
#include "ir_clone.hpp"
#include <brass/mir/builder.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/mir/uses.hpp>
#include <brass/mir/verifier.hpp>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brass::detail {

namespace {

using counted_affine::Counted;
using counted_affine::counted_loop;

constexpr const char* kOvfSuffix = "_ovf";
constexpr size_t kMaxLoopInsts = 1200;

bool const_i32(const Value* v, int32_t& out) {
    if (!v || !v->is_instruction()) return false;
    const Instruction* d = v->defining_instruction();
    if (!d || d->opcode() != Opcode::iconst_i32) return false;
    out = d->imm_i32();
    return true;
}

Value* to_preheader_i64(Builder& b, Value* v) {
    int32_t k32 = 0;
    if (const_i32(v, k32)) return b.build_iconst_i64(static_cast<int64_t>(k32));
    int64_t k64 = 0;
    if (counted_affine::const_i64(v, k64)) return b.build_iconst_i64(k64);
    if (v->type() == Type::i32()) return b.build_sext_i64(v);
    return v;
}

bool is_outer_inv_i32(const LoopInfo& outer, const Value* v) {
    int32_t k = 0;
    return v && v->type() == Type::i32() && (outer.is_loop_invariant(v) || const_i32(v, k));
}

// Unwrap `and(sadd_overflow(a, b), 1)` or `ne(sadd_overflow(a, b), 0)` or plain `sadd_overflow(a, b)`.
const Instruction* unwrap_sadd_ovf(const Value* cond) {
    if (!cond || !cond->is_instruction()) return nullptr;
    const Instruction* d = cond->defining_instruction();
    if (!d) return nullptr;
    if (d->opcode() == Opcode::and_ && d->operand_count() == 2) {
        int32_t k = 0;
        if (const_i32(d->operand(1), k) && k == 1)
            d = d->operand(0)->is_instruction() ? d->operand(0)->defining_instruction() : nullptr;
        else if (const_i32(d->operand(0), k) && k == 1)
            d = d->operand(1)->is_instruction() ? d->operand(1)->defining_instruction() : nullptr;
    } else if (d->opcode() == Opcode::ne && d->operand_count() == 2) {
        int32_t k = 0;
        if (const_i32(d->operand(1), k) && k == 0)
            d = d->operand(0)->is_instruction() ? d->operand(0)->defining_instruction() : nullptr;
        else if (const_i32(d->operand(0), k) && k == 0)
            d = d->operand(1)->is_instruction() ? d->operand(1)->defining_instruction() : nullptr;
    }
    if (!d || d->opcode() != Opcode::sadd_overflow || d->operand_count() != 2) return nullptr;
    if (!d->operand(0) || !d->operand(1) || d->operand(0)->type() != Type::i32() || d->operand(1)->type() != Type::i32()) {
        return nullptr;
    }
    return d;
}

struct DeltaBound {
    Value* max_val = nullptr;     // outer-invariant i32 upper bound (null => uses const_max)
    Value* init_check = nullptr;  // optional outer-invariant i32 init that must satisfy 0 <= init_check <= max_val
    int64_t const_max = 0;
    int64_t max_bias = 0;         // +1 when bound is inclusive (sle)
};

// Prove `0 <= delta <= max_delta` where `max_delta` is invariant wrt `outer`.
bool bound_nonneg_delta(const LoopInfo& outer, const LoopInfo& container, Value* delta, DeltaBound& out) {
    out = DeltaBound{};
    if (!delta || delta->type() != Type::i32()) return false;
    int32_t k = 0;
    if (const_i32(delta, k)) {
        if (k < 0) return false;
        out.const_max = k;
        return true;
    }
    if (delta->is_instruction() && delta->defining_instruction()) {
        const Instruction* d = delta->defining_instruction();
        switch (d->opcode()) {
            case Opcode::eq: case Opcode::ne:
            case Opcode::slt: case Opcode::sle: case Opcode::sgt: case Opcode::sge:
            case Opcode::ult: case Opcode::ule: case Opcode::ugt: case Opcode::uge:
                out.const_max = 1;
                return true;
            case Opcode::and_:
                if (d->operand_count() == 2) {
                    if (const_i32(d->operand(1), k) && k >= 0) { out.const_max = k; return true; }
                    if (const_i32(d->operand(0), k) && k >= 0) { out.const_max = k; return true; }
                }
                return false;
            case Opcode::select:
                if (d->operand_count() == 3) {
                    int32_t a = 0, b = 0;
                    if (const_i32(d->operand(1), a) && const_i32(d->operand(2), b) && a >= 0 && b >= 0) {
                        out.const_max = std::max(a, b);
                        return true;
                    }
                }
                return false;
            default:
                break;
        }
    }
    // Check if `delta` is the IV of a counted sub-loop inside `container`
    // (possibly with early break exits, e.g. mandelbrot's inner `iter` loop).
    if (delta->is_block_param() && delta->defining_block()) {
        const BasicBlock* hdr = delta->defining_block();
        for (const auto& sub : container.sub_loops()) {
            if (!sub || sub->header() != hdr) continue;
            BasicBlock* ph = nullptr;
            bool one_entry = true;
            for (BasicBlock* p : hdr->predecessors()) {
                if (!p || sub->contains(p)) continue;
                if (ph && ph != p) { one_entry = false; break; }
                ph = p;
            }
            if (!one_entry || !ph) continue;
            Counted cl;
            if (!counted_loop(*sub, ph, cl, /*allow_i32=*/true)) continue;
            if (cl.iv != delta || !cl.iv_is_i32 || cl.wide_cmp) continue;
            if (!is_outer_inv_i32(outer, cl.init) || !is_outer_inv_i32(outer, cl.last)) continue;
            out.max_val = cl.last;
            out.init_check = cl.init;
            out.max_bias = cl.inclusive ? 1 : 0;
            return true;
        }
    }
    return false;
}

// Collect closed dead-end `unreachable` exit regions entered only from `loop`.
void collect_dead_end_tails(const LoopInfo& loop, std::unordered_set<const BasicBlock*>& tails) {
    std::unordered_set<BasicBlock*> cand;
    std::vector<BasicBlock*> wl;
    for (BasicBlock* bb : loop.blocks()) {
        Instruction* term = bb->terminator();
        if (!term) continue;
        for_each_edge(*term, [&](BranchTarget& bt) {
            if (bt.block && !loop.contains(bt.block) && cand.insert(bt.block).second) wl.push_back(bt.block);
        });
    }
    while (!wl.empty() && cand.size() <= 32) {
        BasicBlock* cur = wl.back();
        wl.pop_back();
        const Instruction* et = cur->terminator();
        if (!et || et->opcode() == Opcode::ret || et->opcode() == Opcode::invoke) continue;
        for_each_edge(*et, [&](const BranchTarget& bt) {
            if (bt.block && !loop.contains(bt.block) && cand.size() <= 32 && cand.insert(bt.block).second) {
                wl.push_back(bt.block);
            }
        });
    }
    bool changed = true;
    while (changed) {
        changed = false;
        for (auto it = cand.begin(); it != cand.end();) {
            BasicBlock* b = *it;
            const Instruction* et = b->terminator();
            bool ok = (et != nullptr && et->opcode() != Opcode::ret && et->opcode() != Opcode::invoke);
            if (ok) {
                for_each_edge(*et, [&](const BranchTarget& bt) {
                    if (!bt.block || loop.contains(bt.block) || !cand.count(bt.block)) ok = false;
                });
            }
            if (ok) {
                for (const BasicBlock* p : b->predecessors()) {
                    if (!loop.contains(p) && !cand.count(const_cast<BasicBlock*>(p))) ok = false;
                }
            }
            if (!ok) {
                it = cand.erase(it);
                changed = true;
            } else {
                ++it;
            }
        }
    }
    std::unordered_set<BasicBlock*> reaches_unreach;
    for (BasicBlock* b : cand) {
        if (b->terminator() && b->terminator()->opcode() == Opcode::unreachable) reaches_unreach.insert(b);
    }
    bool grew = true;
    while (grew) {
        grew = false;
        for (BasicBlock* b : cand) {
            if (reaches_unreach.count(b)) continue;
            bool all_reach = true;
            for_each_edge(*b->terminator(), [&](const BranchTarget& bt) {
                if (!bt.block || !reaches_unreach.count(bt.block)) all_reach = false;
            });
            if (all_reach) {
                reaches_unreach.insert(b);
                grew = true;
            }
        }
    }
    for (BasicBlock* b : reaches_unreach) tails.insert(b);
}

struct OvfCheck {
    Instruction* br_term = nullptr;
    bool ok_on_true = false;
    Value* init_acc = nullptr;
    Counted outer_cl;
    bool has_inner = false;
    Counted inner_cl;
    DeltaBound delta_bound;
};

bool find_single_add_guard(const LoopInfo& outer, const LoopInfo& container, Value* acc,
                           const std::unordered_set<const BasicBlock*>& tails,
                           Instruction*& out_br, bool& out_ok_on_true, DeltaBound& out_bound) {
    BasicBlock* hdr = container.header();
    if (!hdr || container.latches().size() != 1) return false;
    BasicBlock* latch = container.latches()[0];
    Instruction* lt = latch ? latch->terminator() : nullptr;
    if (!lt || lt->opcode() != Opcode::br || lt->branch_target().block != hdr) return false;
    const size_t acc_idx = acc->param_index();
    if (acc_idx >= lt->branch_target().args.size()) return false;
    Value* next = lt->branch_target().args[acc_idx];

    // Extract the `add.i32(acc, delta)` instruction from:
    //  - direct `next = add.i32(acc, delta)`,
    //  - `select(cond, add.i32(acc, delta), acc)` (either arm), or
    //  - 2-pred merge block param `{acc, add.i32(acc, delta)}` (e.g. `if (c) count++`).
    Instruction* add_i = nullptr;
    auto as_acc_add = [acc](Value* v) -> Instruction* {
        Instruction* i = v && v->is_instruction() ? v->defining_instruction() : nullptr;
        if (!i || i->opcode() != Opcode::add || i->type() != Type::i32() || i->operand_count() != 2) return nullptr;
        return (i->operand(0) == acc || i->operand(1) == acc) ? i : nullptr;
    };
    add_i = as_acc_add(next);
    if (!add_i && next && next->is_instruction() && next->defining_instruction() &&
        next->defining_instruction()->opcode() == Opcode::select &&
        next->defining_instruction()->operand_count() == 3) {
        const Instruction* sel = next->defining_instruction();
        if (sel->operand(1) == acc) add_i = as_acc_add(sel->operand(2));
        else if (sel->operand(2) == acc) add_i = as_acc_add(sel->operand(1));
    }
    if (!add_i && next && next->is_block_param() && next->defining_block()) {
        BasicBlock* join = next->defining_block();
        if (container.contains(join) && join != hdr && join->predecessors().size() == 2) {
            const size_t pidx = next->param_index();
            Value* in_vals[2] = {nullptr, nullptr};
            int n_edges = 0;
            for (BasicBlock* pred : join->predecessors()) {
                if (!pred || !container.contains(pred) || !pred->terminator()) break;
                for_each_edge(*pred->terminator(), [&](const BranchTarget& bt) {
                    if (bt.block != join) return;
                    if (n_edges < 2 && pidx < bt.args.size()) in_vals[n_edges] = bt.args[pidx];
                    ++n_edges;
                });
            }
            if (n_edges == 2 && (in_vals[0] == acc) != (in_vals[1] == acc)) {
                add_i = as_acc_add(in_vals[0] == acc ? in_vals[1] : in_vals[0]);
            }
        }
    }
    if (!add_i) return false;
    Value* delta = (add_i->operand(0) == acc) ? add_i->operand(1) : add_i->operand(0);

    // Find the matching `sadd_overflow.i32(acc, delta)` branch inside `container`
    // (outside sub-loops) whose overflow edge enters a dead-end `tails` block.
    Instruction* found_br = nullptr;
    bool ok_on_true = false;
    for (BasicBlock* bb : container.blocks()) {
        bool in_sub = false;
        for (const auto& sub : container.sub_loops()) {
            if (sub && sub->contains(bb)) { in_sub = true; break; }
        }
        if (in_sub) continue;
        Instruction* term = bb->terminator();
        if (!term || term->opcode() != Opcode::br_if) continue;
        const Instruction* ovf = unwrap_sadd_ovf(term->operand(0));
        if (!ovf) continue;
        const bool same_ops = (ovf->operand(0) == acc && ovf->operand(1) == delta) ||
                              (ovf->operand(0) == delta && ovf->operand(1) == acc);
        if (!same_ops) continue;
        BasicBlock* t_blk = term->true_target().block;
        BasicBlock* f_blk = term->false_target().block;
        if (t_blk && tails.count(t_blk) && f_blk && container.contains(f_blk)) {
            if (found_br) return false;
            found_br = term;
            ok_on_true = false;
        }
    }
    if (!found_br) return false;
    if (!bound_nonneg_delta(outer, container, delta, out_bound)) return false;
    out_br = found_br;
    out_ok_on_true = ok_on_true;
    return true;
}

bool version_outer_sum_loop(Function& fn, LoopInfo& loop) {
    BasicBlock* header = loop.header();
    if (!header || header->is_cold()) return false;
    if (header->name().find(kOvfSuffix) != std::string_view::npos) return false;
    if (loop.latches().size() != 1) return false;

    BasicBlock* preheader = loop.preheader();
    if (!preheader) preheader = LoopAnalysis::ensure_preheader(fn, loop);
    if (!preheader) return false;
    Instruction* ph_term = preheader->terminator();
    if (!ph_term || ph_term->opcode() != Opcode::br || ph_term->branch_target().block != header) return false;

    Counted outer_cl;
    if (!counted_loop(loop, preheader, outer_cl, /*allow_i32=*/true)) return false;
    if (!outer_cl.iv_is_i32 || outer_cl.wide_cmp) return false;

    size_t inst_count = 0;
    for (const BasicBlock* bb : loop.blocks()) {
        for (const Instruction* inst : *bb) {
            if (!inst) continue;
            if (++inst_count > kMaxLoopInsts) return false;
            if (inst->opcode() == Opcode::invoke) return false;
        }
    }

    fn.rebuild_cfg_predecessors();
    std::unordered_set<const BasicBlock*> tails;
    collect_dead_end_tails(loop, tails);
    if (tails.empty()) return false;

    BasicBlock* outer_latch = loop.latches()[0];
    Instruction* outer_lt = outer_latch ? outer_latch->terminator() : nullptr;
    if (!outer_lt || outer_lt->opcode() != Opcode::br || outer_lt->branch_target().block != header ||
        outer_lt->branch_target().args.size() != header->param_count()) {
        return false;
    }

    // Match an i32 sum-reduction parameter on `header` (either updated directly
    // in `loop` or carried through one counted inner sub-loop).
    std::vector<OvfCheck> checks;
    for (size_t i = 0; i < header->param_count(); ++i) {
        if (i == outer_cl.iv_idx) continue;
        Value* param = header->param(i);
        if (!param || param->type() != Type::i32()) continue;
        Value* init_acc = ph_term->branch_target().args[i];
        Value* next = outer_lt->branch_target().args[i];
        if (!init_acc || next == param) continue;

        OvfCheck chk;
        chk.init_acc = init_acc;
        chk.outer_cl = outer_cl;

        // Case A: flat update directly in `loop`.
        if (find_single_add_guard(loop, loop, param, tails, chk.br_term, chk.ok_on_true, chk.delta_bound)) {
            checks.push_back(chk);
            continue;
        }

        // Case B: carried through one direct counted sub-loop `sub`.
        if (next && next->is_block_param() && next->defining_block()) {
            const BasicBlock* sub_hdr = next->defining_block();
            for (const auto& sub : loop.sub_loops()) {
                if (!sub || sub->header() != sub_hdr) continue;
                BasicBlock* sub_ph = nullptr;
                bool one_entry = true;
                for (BasicBlock* p : sub_hdr->predecessors()) {
                    if (!p || sub->contains(p)) continue;
                    if (sub_ph && sub_ph != p) { one_entry = false; break; }
                    sub_ph = p;
                }
                if (!one_entry || !sub_ph || !loop.contains(sub_ph)) continue;
                Instruction* sub_pht = sub_ph->terminator();
                if (!sub_pht || sub_pht->opcode() != Opcode::br || sub_pht->branch_target().block != sub_hdr) continue;
                const size_t sub_idx = next->param_index();
                if (sub_idx >= sub_pht->branch_target().args.size() || sub_pht->branch_target().args[sub_idx] != param) {
                    continue;
                }
                Counted inner_cl;
                if (!counted_loop(*sub, sub_ph, inner_cl, /*allow_i32=*/true)) continue;
                if (!inner_cl.iv_is_i32 || inner_cl.wide_cmp) continue;
                if (!is_outer_inv_i32(loop, inner_cl.init) || !is_outer_inv_i32(loop, inner_cl.last)) continue;
                if (find_single_add_guard(loop, *sub, next, tails, chk.br_term, chk.ok_on_true, chk.delta_bound)) {
                    chk.has_inner = true;
                    chk.inner_cl = inner_cl;
                    checks.push_back(chk);
                    break;
                }
            }
        }
    }
    if (checks.empty()) return false;

    // Collect non-tail exits and verify escaping values are dominated by a
    // single exit whose predecessors all lie inside `loop`.
    const DominatorTree dom(fn);
    std::vector<BasicBlock*> exits;
    for (BasicBlock* bb : loop.blocks()) {
        Instruction* term = bb->terminator();
        if (!term) continue;
        for_each_edge(*term, [&](BranchTarget& bt) {
            if (!bt.block || loop.contains(bt.block) || tails.count(bt.block) ||
                std::find(exits.begin(), exits.end(), bt.block) != exits.end()) {
                return;
            }
            exits.push_back(bt.block);
        });
    }
    auto in_region = [&](const BasicBlock* bb) { return loop.contains(bb) || tails.count(bb) != 0; };
    auto defined_in_loop = [&](const Value* v) {
        if (!v) return false;
        if (v->is_block_param()) return loop.contains(v->defining_block());
        return v->is_instruction() && v->defining_instruction() && loop.contains(v->defining_instruction()->parent());
    };
    struct Escape { BasicBlock* exit; Value* value; Value* param; };
    std::vector<Escape> escapes;
    for (BasicBlock* bb : fn.blocks()) {
        if (!bb || in_region(bb)) continue;
        for (Instruction* inst : *bb) {
            if (!inst) continue;
            bool ok_use = true;
            for_each_use(*inst, [&](Value* v) {
                if (!ok_use || !defined_in_loop(v)) return;
                BasicBlock* under = nullptr;
                for (BasicBlock* e : exits) {
                    if (dom.dominates(e, bb)) under = e;
                }
                if (!under) { ok_use = false; return; }
                for (const Escape& x : escapes) {
                    if (x.exit == under && x.value == v) return;
                }
                escapes.push_back({under, v, nullptr});
            });
            if (!ok_use) return false;
        }
    }
    for (const Escape& x : escapes) {
        for (const BasicBlock* p : x.exit->predecessors()) {
            if (!loop.contains(p)) return false;
        }
    }

    // Build overflow-free condition in `preheader`.
    Builder b(*fn.parent());
    b.set_function(&fn);
    b.position_before(ph_term);
    Value* ok = nullptr;
    auto require = [&](Value* cond) { ok = ok ? b.build_and(ok, cond) : cond; };
    constexpr int64_t kMaxDim = int64_t{1} << 30;
    constexpr int64_t kMaxIters = int64_t{1} << 31;

    auto trips_of = [&](const Counted& cl) -> Value* {
        Value* init = to_preheader_i64(b, cl.init);
        Value* lim = to_preheader_i64(b, cl.last);
        Value* end_excl = cl.inclusive ? b.build_add(lim, b.build_iconst_i64(1)) : lim;
        Value* diff = b.build_sub(end_excl, init);
        // Ensure non-negative trips <= 2^30 and last iv + 1 cannot wrap int32.
        require(b.build_sge(diff, b.build_iconst_i64(0)));
        require(b.build_sle(diff, b.build_iconst_i64(kMaxDim)));
        require(b.build_sle(end_excl, b.build_iconst_i64(INT32_MAX)));
        return diff;
    };

    for (const OvfCheck& c : checks) {
        Value* trips = trips_of(c.outer_cl);
        if (c.has_inner) {
            Value* inner_trips = trips_of(c.inner_cl);
            trips = b.build_mul(trips, inner_trips);
            require(b.build_sle(trips, b.build_iconst_i64(kMaxIters)));
        }
        Value* max_d = c.delta_bound.max_val
                           ? to_preheader_i64(b, c.delta_bound.max_val)
                           : b.build_iconst_i64(c.delta_bound.const_max);
        if (c.delta_bound.max_bias != 0) {
            max_d = b.build_add(max_d, b.build_iconst_i64(c.delta_bound.max_bias));
        }
        require(b.build_sge(max_d, b.build_iconst_i64(0)));
        require(b.build_sle(max_d, b.build_iconst_i64(INT32_MAX)));
        if (c.delta_bound.init_check) {
            Value* di = to_preheader_i64(b, c.delta_bound.init_check);
            require(b.build_sge(di, b.build_iconst_i64(0)));
            require(b.build_sle(di, max_d));
        }
        Value* max_add = b.build_mul(trips, max_d);
        Value* init_acc = to_preheader_i64(b, c.init_acc);
        Value* max_sum = b.build_add(init_acc, max_add);
        require(b.build_sle(max_sum, b.build_iconst_i64(INT32_MAX)));
    }
    if (!ok) return false;

    // Clone region (loop + dead-end tails).
    std::vector<BasicBlock*> ordered;
    for (BasicBlock* bb : fn.blocks()) {
        if (bb && in_region(bb)) ordered.push_back(bb);
    }
    ir::BlockMap blocks;
    ir::ValueMap values;
    for (BasicBlock* bb : ordered) {
        BasicBlock* copy = ir::new_block(fn, std::string(bb->name()) + kOvfSuffix);
        copy->set_cold(bb->is_cold());
        blocks[bb] = copy;
        for (size_t i = 0; i < bb->param_count(); ++i) {
            values[bb->param(i)] = ir::new_block_param(fn, copy, bb->param(i)->type());
        }
    }
    std::unordered_map<const Instruction*, bool> folded;
    for (const OvfCheck& c : checks) folded[c.br_term] = c.ok_on_true;
    std::vector<std::pair<const Instruction*, Instruction*>> pairs;
    std::vector<std::pair<Instruction*, bool>> to_fold;
    for (BasicBlock* bb : ordered) {
        for (const Instruction* inst : *bb) {
            if (!inst) continue;
            Instruction* shell = ir::clone_shell(fn, *inst, values);
            blocks[bb]->append_instruction(shell);
            pairs.emplace_back(inst, shell);
            auto it = folded.find(inst);
            if (it != folded.end()) to_fold.emplace_back(shell, it->second);
        }
    }
    for (auto& [orig, copy] : pairs) ir::clone_uses(*orig, *copy, values, blocks);
    for (auto [term, on_true] : to_fold) {
        const BranchTarget kept = on_true ? term->true_target() : term->false_target();
        b.position_before(term);
        b.build_br(kept.block, Span<Value* const>(kept.args.data(), kept.args.size()));
        term->parent()->remove_instruction(term);
    }

    // Wire escaping values through exit block params.
    std::vector<std::pair<BasicBlock*, size_t>> exit_params;
    for (Escape& x : escapes) {
        auto known = std::find_if(exit_params.begin(), exit_params.end(),
                                  [&](const auto& e) { return e.first == x.exit; });
        if (known == exit_params.end()) exit_params.emplace_back(x.exit, x.exit->param_count());
        x.param = ir::new_block_param(fn, x.exit, x.value->type());
        auto mapped = values.find(x.value);
        Value* copied = mapped != values.end() ? mapped->second : x.value;
        for (BasicBlock* bb : ordered) {
            for (BasicBlock* from : {bb, blocks[bb]}) {
                for_each_edge(*from->terminator(), [&](BranchTarget& bt) {
                    if (bt.block == x.exit) bt.args.push_back(from == bb ? x.value : copied);
                });
            }
        }
    }
    std::unordered_set<const BasicBlock*> copies;
    for (const auto& [orig, copy] : blocks) copies.insert(copy);
    std::vector<std::pair<Value**, Value*>> rewritten;
    for (BasicBlock* bb : fn.blocks()) {
        if (!bb || in_region(bb) || copies.count(bb)) continue;
        for (Instruction* inst : *bb) {
            if (!inst) continue;
            for_each_use_slot(*inst, [&](Value*& slot) {
                for (const Escape& x : escapes) {
                    if (slot == x.value && dom.dominates(x.exit, bb)) {
                        rewritten.emplace_back(&slot, slot);
                        slot = x.param;
                        return;
                    }
                }
            });
        }
    }

    // Give the fast copy its own dedicated `br`-terminated preheader so
    // downstream loop passes (parallel_loops, vectorize) see a canonical shape.
    const std::vector<Value*> args = ph_term->branch_target().args;
    BasicBlock* fast_ph = ir::new_block(fn, std::string(header->name()) + "_ovf_preheader");
    b.position_at_end(fast_ph);
    b.build_br(blocks[header], Span<Value* const>(args.data(), args.size()));
    b.position_before(ph_term);
    Instruction* choose = b.build_br_if(ok, fast_ph, {}, header, Span<Value* const>(args.data(), args.size()));
    preheader->remove_instruction(ph_term);
    fn.rebuild_cfg_predecessors();

    if (verify_function(fn)) {
        for (BasicBlock* bb : ordered) bb->set_cold();
        // Prune copied dead-end deopt tails made unreachable by folding.
        std::unordered_set<const BasicBlock*> reach;
        std::vector<BasicBlock*> wl{blocks[header]};
        reach.insert(blocks[header]);
        while (!wl.empty()) {
            BasicBlock* cur = wl.back();
            wl.pop_back();
            if (!cur || !cur->terminator()) continue;
            for_each_edge(*cur->terminator(), [&](const BranchTarget& bt) {
                if (bt.block && copies.count(bt.block) && reach.insert(bt.block).second) wl.push_back(bt.block);
            });
        }
        bool removed = false;
        for (BasicBlock* bb : ordered) {
            if (!reach.count(blocks[bb])) {
                fn.remove_block(blocks[bb]);
                removed = true;
            }
        }
        if (removed) fn.rebuild_cfg_predecessors();
        return true;
    }

    // Rollback on any unexpected verification issue.
    for (auto& [slot, held] : rewritten) *slot = held;
    for (const auto& [exit, count] : exit_params) {
        for (BasicBlock* bb : ordered) {
            for_each_edge(*bb->terminator(), [&](BranchTarget& bt) {
                if (bt.block == exit) bt.args.resize(count);
            });
        }
        exit->params().resize(count);
    }
    b.position_before(choose);
    b.build_br(header, Span<Value* const>(args.data(), args.size()));
    preheader->remove_instruction(choose);
    fn.remove_block(fast_ph);
    for (BasicBlock* bb : ordered) fn.remove_block(blocks[bb]);
    fn.rebuild_cfg_predecessors();
    return false;
}

} // namespace

bool version_bounded_sum_overflow_loops(Function& fn) {
    if (!fn.parent() || fn.blocks().empty()) return false;
    std::unordered_set<const BasicBlock*> tried;
    bool changed = false;
    for (int round = 0; round < 8; ++round) {
        fn.rebuild_cfg_predecessors();
        DominatorTree dom(fn);
        LoopAnalysis loops(fn, dom);
        // Outermost first so a 2D nest versions as one unit instead of inner-only.
        std::vector<LoopInfo*> ordered = loops.post_order_loops();
        std::stable_sort(ordered.begin(), ordered.end(), [](const LoopInfo* a, const LoopInfo* b) {
            return (a ? a->depth() : 0u) < (b ? b->depth() : 0u);
        });
        bool any = false;
        for (LoopInfo* loop : ordered) {
            if (!loop || !tried.insert(loop->header()).second) continue;
            if (version_outer_sum_loop(fn, *loop)) {
                any = changed = true;
                break;
            }
        }
        if (!any) break;
    }
    return changed;
}

Value* match_signed_shift_fits_i64(const Instruction* cmp, int64_t& bound_out) {
    if (!cmp || cmp->opcode() != Opcode::eq || cmp->operand_count() != 2) return nullptr;
    Value* a = cmp->operand(0);
    Value* b = cmp->operand(1);
    if (!a || !b || a->type() != Type::i64() || b->type() != Type::i64()) return nullptr;
    auto check_pair = [&](Value* shifted, Value* raw) -> Value* {
        if (!shifted || !shifted->is_instruction()) return nullptr;
        const Instruction* ashr_i = shifted->defining_instruction();
        if (!ashr_i || ashr_i->opcode() != Opcode::ashr || ashr_i->operand_count() != 2) return nullptr;
        Value* shl_v = ashr_i->operand(0);
        if (!shl_v || !shl_v->is_instruction()) return nullptr;
        const Instruction* shl_i = shl_v->defining_instruction();
        if (!shl_i || shl_i->opcode() != Opcode::shl || shl_i->operand_count() != 2) return nullptr;
        if (shl_i->operand(0) != raw) return nullptr;
        auto as_const_i64 = [](Value* v, int64_t& out) -> bool {
            if (!v || !v->is_instruction()) return false;
            const Instruction* d = v->defining_instruction();
            if (!d || d->opcode() != Opcode::iconst_i64) return false;
            out = d->imm_i64();
            return true;
        };
        int64_t k1 = 0, k2 = 0;
        if (!as_const_i64(shl_i->operand(1), k1) || !as_const_i64(ashr_i->operand(1), k2)) return nullptr;
        if (k1 != k2 || k1 < 1 || k1 > 62) return nullptr;
        bound_out = (int64_t{1} << (63 - k1)) - 1;
        return raw;
    };
    if (Value* r = check_pair(a, b)) return r;
    return check_pair(b, a);
}

} // namespace brass::detail
