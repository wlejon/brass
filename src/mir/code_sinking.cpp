#include <brass/mir/code_sinking.hpp>

#include <brass/mir/critical_edge.hpp>
#include <brass/mir/dense_id_map.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/gc_refs.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <brass/mir/uses.hpp>

#include "ir_clone.hpp"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brass {

namespace {

bool is_gc_typed(const Value* v) { return v && v->type().is_gc_root(); }

// `gc_after`: a GC point lies between `inst` and the end of its block.
bool sinkable(const Instruction& inst, bool gc_after) {
    if (!inst.produces_value() || inst.has_side_effects()) return false;
    const Opcode op = inst.opcode();
    // Bits made a tagged value: before a GC point the collector keeps the
    // value current, after one the bits would be what it was.
    const bool boxes = op == Opcode::bitcast_tagged_i64;
    if (boxes && gc_after) return false;
    if (!(boxes || is_arithmetic(op) || is_bitwise(op) || is_comparison(op) || is_conversion(op) || is_select(op))) {
        return false;
    }
    switch (op) {
        case Opcode::sadd_overflow:
        case Opcode::ssub_overflow:
        case Opcode::smul_overflow:
        case Opcode::uadd_overflow:
        case Opcode::usub_overflow:
        case Opcode::umul_overflow:
            return false;
        case Opcode::sdiv:
        case Opcode::udiv:
        case Opcode::smod:
        case Opcode::umod:
            if (!inst.type().is_float()) return false;
            break;
        default:
            break;
    }
    if ((!boxes && is_gc_typed(inst.result())) || is_derived_gcref(inst.result())) return false;
    if (!inst.state_map().empty()) return false;
    for (const Value* v : inst.operands()) {
        if (!v || is_gc_typed(v) || is_derived_gcref(v)) return false;
    }
    return true;
}

// More exits than this reading one value and it stays where it is.
constexpr size_t kMaxCopies = 4;

using ResumedSet = DenseIdMap<BasicBlock, uint8_t>;

bool is_resumed(const ResumedSet& resumed, const BasicBlock* bb) noexcept {
    return !resumed.empty() && resumed.contains(bb);
}

// The one successor of `bb` an instruction of it may sink into when every
// use lies there: a block entered only from `bb`, by one edge that carries no
// arguments. A deoptimization's resume target (`resumed`) is entered from
// outside the graph as well.
bool edge_takes(const BasicBlock* bb, const BasicBlock* succ, const ResumedSet& resumed) {
    if (succ == bb || succ->param_count() != 0 || is_resumed(resumed, succ)) return false;
    if (succ->head() && succ->head()->opcode() == Opcode::landing_pad) return false;
    const auto& preds = succ->predecessors();
    if (preds.size() != 1 || preds[0] != bb) return false;
    size_t edges = 0;
    for_each_edge(*bb->terminator(), [&](const BranchTarget& t) { edges += t.block == succ; });
    return edges == 1;
}

// A block entered by one edge needs no parameters: each is the argument the
// edge passes. A split edge's block is left with them (critical_edge.hpp),
// and with them it is a block nothing can be moved into ahead of its branch.
void forward_single_edge_params(Function& fn, const ResumedSet& resumed) {
    DenseIdMap<Value, Value*> is;
    for (BasicBlock* bb : fn.blocks()) {
        if (!bb || bb == fn.entry_block() || bb->param_count() == 0 || bb->predecessors().size() != 1) continue;
        if (is_resumed(resumed, bb)) continue;
        Instruction* term = bb->predecessors()[0]->terminator();
        if (!term || term->opcode() == Opcode::invoke) continue;
        BranchTarget* edge = nullptr;
        size_t edges = 0;
        for_each_edge(*term, [&](BranchTarget& t) {
            if (t.block == bb) {
                edge = &t;
                ++edges;
            }
        });
        if (edges != 1 || edge->args.size() != bb->param_count()) continue;
        for (size_t i = 0; i < bb->param_count(); ++i) is[bb->param(i)] = edge->args[i];
        edge->args.clear();
        bb->params().clear();
    }
    if (is.empty()) return;
    for (BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (Instruction* inst : *bb) {
            for_each_use_slot(*inst, [&](Value*& v) {
                // An argument may itself be a forwarded parameter; for_each_use_slot visits null slots.
                for (Value** found = v ? is.find(v) : nullptr; found != nullptr; found = v ? is.find(v) : nullptr) {
                    v = *found;
                }
            });
        }
    }
}

// Reusable stamp table keyed by BasicBlock pointer via DenseIdMap.
struct BlockStamps {
    DenseIdMap<BasicBlock, uint32_t> stamps;
    uint32_t cur = 0;
    explicit BlockStamps(size_t ids = 0) : stamps(ids) {}
    void next_gen() {
        if (++cur == 0) {
            stamps.clear();
            cur = 1;
        }
    }
    bool mark(const BasicBlock* bb) {
        uint32_t& s = stamps[bb];
        if (s == cur) return false;
        s = cur;
        return true;
    }
    bool has(const BasicBlock* bb) const {
        const uint32_t* s = stamps.find(bb);
        return s != nullptr && *s == cur;
    }
};

// More blocks than this between a value and the join that reads it and it
// stays where it is.
constexpr size_t kMaxJoinRegion = 16;

// `users` all lie in one block that some path out of `bb` does not reach,
// with no GC point and no loop between: that block, else null. The blocks
// between are the ones that reach it without passing `bb` (which dominates
// it); an edge out of them or out of `bb` to anywhere else is a path that
// goes without the value.
BasicBlock* join_that_takes(const BasicBlock* bb, const std::vector<Instruction*>& users,
                            const ResumedSet& resumed,
                            BlockStamps& between_stamps,
                            std::vector<const BasicBlock*>& between,
                            std::vector<const BasicBlock*>& work) {
    BasicBlock* join = users.front()->parent();
    for (const Instruction* u : users) {
        if (u->parent() != join) return nullptr;
    }
    if (join == bb || is_resumed(resumed, join)) return nullptr;
    if (join->head() && join->head()->opcode() == Opcode::landing_pad) return nullptr;
    between_stamps.next_gen();
    between.clear();
    work.assign(1, join);
    while (!work.empty()) {
        const BasicBlock* at = work.back();
        work.pop_back();
        for (const BasicBlock* p : at->predecessors()) {
            if (p == join) return nullptr;
            if (p == bb || !between_stamps.mark(p)) continue;
            if (between.size() == kMaxJoinRegion || is_resumed(resumed, p)) return nullptr;
            for (const Instruction* inst : *p) {
                if (may_trigger_gc(*inst)) return nullptr;
            }
            between.push_back(p);
            work.push_back(p);
        }
    }
    auto leaves = [&](const BasicBlock* from) {
        for (const BasicBlock* s : from->successors()) {
            if (s != join && !between_stamps.has(s)) return true;
        }
        return false;
    };
    if (leaves(bb) || std::any_of(between.begin(), between.end(), leaves)) return join;
    return nullptr;
}

bool is_overflow_check_op(Opcode op) {
    switch (op) {
        case Opcode::sadd_overflow:
        case Opcode::uadd_overflow:
        case Opcode::ssub_overflow:
        case Opcode::usub_overflow:
        case Opcode::smul_overflow:
        case Opcode::umul_overflow:
            return true;
        default:
            return false;
    }
}

Opcode overflow_arith_op(Opcode op) {
    switch (op) {
        case Opcode::sadd_overflow:
        case Opcode::uadd_overflow: return Opcode::add;
        case Opcode::ssub_overflow:
        case Opcode::usub_overflow: return Opcode::sub;
        default: return Opcode::mul;
    }
}

bool as_i32_imm(const Value* v, int64_t& out) {
    const Instruction* def = v && v->is_instruction() ? v->defining_instruction() : nullptr;
    if (!def || (def->opcode() != Opcode::iconst_i32 && def->opcode() != Opcode::iconst_i64)) return false;
    out = def->imm_i64();
    return out >= INT32_MIN && out <= INT32_MAX;
}

bool defined_in_block(const Value* v, const BasicBlock* bb) {
    if (!v || !bb) return false;
    if (v->is_instruction()) return v->defining_instruction()->parent() == bb;
    for (const Value* p : bb->params()) {
        if (p == v) return true;
    }
    return false;
}

bool same_val_or_i32_imm(const Value* x, const Value* y) {
    if (x == y) return true;
    int64_t xi = 0, yi = 0;
    return as_i32_imm(x, xi) && as_i32_imm(y, yi) && xi == yi;
}

bool matches_overflow_sum(const Instruction& check, const Instruction& cand) {
    if (cand.opcode() != overflow_arith_op(check.opcode()) || cand.operand_count() != 2 || cand.result() == nullptr ||
        check.operand_count() != 2 || check.operand(0) == nullptr) {
        return false;
    }
    if (cand.result()->type() != check.operand(0)->type()) return false;
    const Value* a = check.operand(0);
    const Value* b = check.operand(1);
    const Value* x = cand.operand(0);
    const Value* y = cand.operand(1);
    if (same_val_or_i32_imm(x, a) && same_val_or_i32_imm(y, b)) return true;
    return cand.opcode() != Opcode::sub && same_val_or_i32_imm(x, b) && same_val_or_i32_imm(y, a);
}

using UserMap = DenseIdMap<Value, std::vector<Instruction*>>;

bool is_cmp_or_overflow_val(const Value* v) {
    const Instruction* def = v && v->is_instruction() ? v->defining_instruction() : nullptr;
    return def && (is_comparison(def->opcode()) || is_overflow_check_op(def->opcode())) && def->operand_count() == 2;
}

bool find_overflow_branch(const Instruction& term, const UserMap& users, const Instruction*& out_check,
                          const BasicBlock*& out_passes) {
    if (term.opcode() != Opcode::br_if || term.operand_count() == 0) return false;
    const BasicBlock* bb = term.parent();
    const Value* cond = term.operand(0);
    bool negate = false;
    for (int depth = 0; depth < 6 && cond; ++depth) {
        const Instruction* def = cond->is_instruction() ? cond->defining_instruction() : nullptr;
        if (!def || def->parent() != bb || def->operand_count() != 2) return false;
        const std::vector<Instruction*>* u = users.find(cond);
        if (!u || u->size() != 1) return false;
        const Value* a = def->operand(0);
        const Value* b = def->operand(1);
        int64_t ia = 0, ib = 0;
        const bool has_ia = as_i32_imm(a, ia);
        const bool has_ib = as_i32_imm(b, ib);
        const Value* inner = nullptr;
        bool flips = false;
        if (def->opcode() == Opcode::and_) {
            if (has_ib && ib == 1 && is_cmp_or_overflow_val(a)) inner = a;
            else if (has_ia && ia == 1 && is_cmp_or_overflow_val(b)) inner = b;
        } else if ((def->opcode() == Opcode::eq || def->opcode() == Opcode::ne) && a && !a->type().is_float()) {
            if (has_ib && ib == 0 && is_cmp_or_overflow_val(a)) inner = a;
            else if (has_ia && ia == 0 && is_cmp_or_overflow_val(b)) inner = b;
            flips = def->opcode() == Opcode::eq;
        }
        if (!inner) {
            if (!is_overflow_check_op(def->opcode())) return false;
            out_check = def;
            out_passes = negate ? term.true_target().block : term.false_target().block;
            return out_passes != nullptr;
        }
        negate = negate != flips;
        cond = inner;
    }
    return false;
}

void collect_overflow_pairs(const Function& fn, const UserMap& users, std::unordered_set<const Instruction*>& pinned,
                            std::unordered_map<const Instruction*, const BasicBlock*>& pin_in_pass) {
    for (const BasicBlock* bb : fn.blocks()) {
        if (!bb || !bb->terminator()) continue;
        const Instruction* check = nullptr;
        const BasicBlock* passes = nullptr;
        if (!find_overflow_branch(*bb->terminator(), users, check, passes)) continue;
        for (const Instruction* inst : *bb) {
            if (inst && matches_overflow_sum(*check, *inst)) pin_in_pass.emplace(inst, passes);
        }
        const BasicBlock* cur = passes;
        const BasicBlock* prev = bb;
        for (int depth = 0; depth < 4; ++depth) {
            if (!cur || cur == prev || cur->predecessors().size() != 1 || cur->predecessors()[0] != prev) break;
            bool has_call = false;
            bool found = false;
            for (const Instruction* inst : *cur) {
                if (!inst) continue;
                if (matches_overflow_sum(*check, *inst)) {
                    pinned.insert(inst);
                    found = true;
                    break;
                }
                if (inst->is_call()) {
                    has_call = true;
                    break;
                }
            }
            if (found || has_call) break;
            const Instruction* term = cur->terminator();
            if (!term) break;
            const BasicBlock* next = nullptr;
            if (term->opcode() == Opcode::br && term->branch_target().args.empty()) {
                next = term->branch_target().block;
            } else if (term->opcode() == Opcode::br_if) {
                const auto& t = term->true_target();
                const auto& f = term->false_target();
                if (f.block && f.block->is_cold() && t.args.empty()) next = t.block;
                else if (t.block && t.block->is_cold() && f.args.empty()) next = f.block;
            }
            if (!next) break;
            prev = cur;
            cur = next;
        }
    }
}

// The values `inst` is made of that would have to stay live in its place were
// it and what feeds only it computed later: its operands, through those
// defined in its block for it alone, constants left out. False when there are
// more than `limit`.
bool inputs_within(const Instruction& inst, const UserMap& users, size_t limit, std::vector<const Value*>& inputs,
                   unsigned depth = 0) {
    for (const Value* v : inst.operands()) {
        const Instruction* def = v->is_instruction() ? v->defining_instruction() : nullptr;
        if (def && (def->opcode() == Opcode::iconst_i32 || def->opcode() == Opcode::iconst_i64 ||
                    def->opcode() == Opcode::fconst_f64)) {
            continue;
        }
        const std::vector<Instruction*>* u = users.find(v);
        if (def && depth < 4 && def->parent() == inst.parent() && sinkable(*def, false) && u != nullptr &&
            std::all_of(u->begin(), u->end(), [&](const Instruction* r) { return r == &inst; })) {
            if (!inputs_within(*def, users, limit, inputs, depth + 1)) return false;
            continue;
        }
        if (std::find(inputs.begin(), inputs.end(), v) != inputs.end()) continue;
        if (inputs.size() == limit) return false;
        inputs.push_back(v);
    }
    return true;
}

// More blocks than this walked from a value's block and it stays where it is.
constexpr size_t kMaxReadRegion = 256;

// Each block's innermost loop.
using LoopOf = DenseIdMap<BasicBlock, const LoopInfo*>;

// Collect the blocks holding `users` if a copy at the head of each can stand
// for the value (without yet running the reachability BFS).
bool collect_readers(const BasicBlock* bb, const std::vector<Instruction*>& users,
                     const DominatorTree& dom, const LoopOf& loop_of,
                     const ResumedSet& resumed,
                     BlockStamps& reader_stamps,
                     std::vector<BasicBlock*>& readers) {
    reader_stamps.next_gen();
    readers.clear();
    size_t hot_readers = 0;
    for (Instruction* u : users) {
        BasicBlock* at = u->parent();
        if (!reader_stamps.mark(at)) continue;
        if (at == bb || is_resumed(resumed, at) || !dom.dominates(bb, at)) return false;
        if (!at->is_cold() && hot_readers++ == kMaxCopies) return false;
        if (at->head() && at->head()->opcode() == Opcode::landing_pad) return false;
        if (const LoopInfo* const* loop = loop_of.find(at)) {
            if (!(*loop)->contains(bb)) return false;
        }
        readers.push_back(at);
    }
    return !readers.empty();
}

// True if some path out of `bb` returns to `bb` or leaves the function
// passing none of the blocks marked in `reader_stamps`.
bool has_bypass_path(const BasicBlock* bb, const BlockStamps& reader_stamps,
                     BlockStamps& seen_stamps, std::vector<const BasicBlock*>& work) {
    seen_stamps.next_gen();
    work.assign(1, bb);
    for (size_t next = 0; next < work.size(); ++next) {
        const auto succs = work[next]->successors();
        if (succs.empty()) return true;
        for (const BasicBlock* s : succs) {
            if (!s) continue;
            if (s == bb) return true;
            if (s->is_cold() && !bb->is_cold()) continue;
            if (reader_stamps.has(s) || !seen_stamps.mark(s)) continue;
            if (work.size() == kMaxReadRegion) return false;
            work.push_back(s);
        }
    }
    return false;
}

} // namespace

size_t sink_code(Function& fn) {
    if (fn.blocks().empty() || !fn.entry_block()) return 0;
    split_critical_edges(fn);
    fn.rebuild_cfg_predecessors();
    ResumedSet resumed;
    if (!fn.resume_points().empty()) {
        resumed.reserve(fn.current_next_block_id());
        for (const auto& rp : fn.resume_points()) {
            if (rp.second) resumed[rp.second] = 1;
        }
    }
    forward_single_edge_params(fn, resumed);

    bool any_multi_succ = false;
    for (const BasicBlock* b : fn.blocks()) {
        if (b && b->successors().size() >= 2) {
            any_multi_succ = true;
            break;
        }
    }
    if (!any_multi_succ) return 0;

    const DominatorTree dom(fn);
    const LoopAnalysis loops(fn, dom);
    LoopOf loop_of(fn.current_next_block_id());
    for (const LoopInfo* loop : loops.post_order_loops()) {
        for (const BasicBlock* b : loop->blocks()) loop_of.insert(b, loop);
    }

    UserMap users(fn.current_next_value_id());
    for (BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (Instruction* inst : *bb) {
            if (inst) for_each_use(*inst, [&](Value* v) { users[v].push_back(inst); });
        }
    }
    std::unordered_set<const Instruction*> pinned;
    std::unordered_map<const Instruction*, const BasicBlock*> pin_in_pass;
    collect_overflow_pairs(fn, users, pinned, pin_in_pass);

    std::vector<BasicBlock*> targets;
    std::vector<std::pair<BasicBlock*, std::vector<Instruction*>>> groups;
    std::vector<BasicBlock*> readers;
    std::vector<const BasicBlock*> work;
    std::vector<const BasicBlock*> between;
    std::vector<const Value*> inputs;
    BlockStamps reader_stamps(fn.current_next_block_id());
    BlockStamps seen_stamps(fn.current_next_block_id());
    BlockStamps between_stamps(fn.current_next_block_id());

    size_t moved = 0;
    // Dominator preorder: what a block receives is weighed again against its
    // own branch. Within a block last to first, so a chain follows its end.
    // Then once more in reverse dominator order so sinking a cold-only user
    // frees its hot operands to sink right behind it in the same pass.
    const auto& reachable = dom.reachable_blocks();
    for (const bool to_readers : {false, true})
    for (size_t bi = 0; bi < reachable.size(); ++bi) {
        const BasicBlock* cbb = to_readers ? reachable[reachable.size() - 1 - bi] : reachable[bi];
        BasicBlock* bb = const_cast<BasicBlock*>(cbb);
        Instruction* term = bb->terminator();
        if (!term) continue;
        const size_t num_succs = bb->successors().size();
        if (num_succs < 2) continue;
        if (!to_readers) {
            targets.clear();
            for_each_edge(*term, [&](const BranchTarget& t) {
                if (edge_takes(bb, t.block, resumed)) targets.push_back(t.block);
            });
        }

        bool gc_after = may_trigger_gc(*term);
        for (Instruction* inst = term->prev(); inst;) {
            Instruction* prev = inst->prev();
            Value* res = inst->result();
            if (res && (pinned.empty() || pinned.count(inst) == 0) &&
                (!to_readers || inst->opcode() != Opcode::bitcast_tagged_i64) &&
                sinkable(*inst, gc_after)) {
                std::vector<Instruction*>* use_list = users.find(res);
                if (use_list && !use_list->empty() && !to_readers) {
                    // Each use's edge: the target that dominates it.
                    groups.clear();
                    bool all = true;
                    for (Instruction* u : *use_list) {
                        BasicBlock* at = nullptr;
                        if (u->parent() != bb) {
                            for (BasicBlock* t : targets) {
                                if (dom.dominates(t, u->parent())) {
                                    at = t;
                                    break;
                                }
                            }
                        }
                        if (!at) {
                            all = false;
                            break;
                        }
                        auto g = std::find_if(groups.begin(), groups.end(), [&](const auto& e) { return e.first == at; });
                        if (g == groups.end()) g = groups.insert(groups.end(), {at, {}});
                        g->second.push_back(u);
                    }
                    // Copies pay when an edge goes without one, or when one lands
                    // in a block that only passes it on, to be weighed again
                    // there; a copy for every edge, each read at once, is the
                    // same work in more code.
                    bool pays = all && groups.size() <= kMaxCopies;
                    if (pays && groups.size() > 1 && groups.size() == num_succs) {
                        pays = false;
                        for (const auto& [at, us] : groups) {
                            const BasicBlock* t = at;
                            pays = pays || std::none_of(us.begin(), us.end(),
                                                        [&](const Instruction* u) { return u->parent() == t; });
                        }
                        // A comparison read only as selects' conditions goes with
                        // them: beside its select it is the select's flags, a
                        // block above it is a byte made there and tested here.
                        pays = pays || (is_comparison(inst->opcode()) &&
                                        std::all_of(use_list->begin(), use_list->end(), [&](const Instruction* u) {
                                            return is_select(u->opcode()) && u->operand(0) == res &&
                                                   u->operand(1) != res && u->operand(2) != res;
                                        }));
                    }
                    // A bitcast_tagged_i64 of a value made in this block shares one
                    // vreg with its source (X64ISel::name_tagged_sources); cloning
                    // it onto multiple edges breaks that coalescing and forces copies.
                    const bool tied_box = inst->opcode() == Opcode::bitcast_tagged_i64 && inst->operand_count() == 1 &&
                                          defined_in_block(inst->operand(0), bb);
                    if (tied_box && groups.size() > 1) pays = false;
                    if (pays) {
                        // One edge is taken, so one copy runs where one ran.
                        for (size_t i = 1; i < groups.size(); ++i) {
                            ir::ValueMap values;
                            Instruction* copy = ir::clone_instruction(fn, *inst, values, {});
                            groups[i].first->prepend_instruction(copy);
                            for (Instruction* u : groups[i].second) replace_uses_in(*u, res, copy->result());
                            users[copy->result()] = std::move(groups[i].second);
                            for (Value* v : inst->operands()) users[v].push_back(copy);
                        }
                        bb->remove_instruction(inst);
                        groups[0].first->prepend_instruction(inst);
                        users[res] = std::move(groups[0].second);
                        if (groups.size() == 1) {
                            if (auto pit = pin_in_pass.find(inst); pit != pin_in_pass.end() && pit->second == groups[0].first) {
                                pinned.insert(inst);
                            }
                        }
                        moved += groups.size();
                    } else if (!tied_box) {
                        if (BasicBlock* join = gc_after ? nullptr : join_that_takes(bb, *use_list, resumed, between_stamps, between, work)) {
                            bb->remove_instruction(inst);
                            join->prepend_instruction(inst);
                            ++moved;
                        }
                    }
                } else if (use_list && !use_list->empty() && to_readers) {
                    if (collect_readers(bb, *use_list, dom, loop_of, resumed, reader_stamps, readers)) {
                        const bool all_cold = !bb->is_cold() &&
                                              std::all_of(readers.begin(), readers.end(),
                                                          [](const BasicBlock* r) { return r->is_cold(); });
                        inputs.clear();
                        bool ok = inputs_within(*inst, users, 1, inputs);
                        if (!ok && all_cold && readers.size() <= 8) {
                            inputs.clear();
                            if (inputs_within(*inst, users, 4, inputs)) {
                                size_t cold_only_inputs = 0;
                                for (const Value* v : inputs) {
                                    const std::vector<Instruction*>* uit = users.find(v);
                                    bool other_hot = false;
                                    if (uit) {
                                        for (const Instruction* u : *uit) {
                                            if (u != inst && u->parent() && !u->parent()->is_cold()) {
                                                other_hot = true;
                                                break;
                                            }
                                        }
                                    }
                                    if (!other_hot) ++cold_only_inputs;
                                }
                                ok = cold_only_inputs <= 2;
                            }
                        }
                        if (ok && has_bypass_path(bb, reader_stamps, seen_stamps, work)) {
                            std::vector<Instruction*> all_users = std::move(*use_list);
                            for (size_t i = 0; i < readers.size(); ++i) {
                                Instruction* at = inst;
                                if (i != 0) {
                                    ir::ValueMap values;
                                    at = ir::clone_instruction(fn, *inst, values, {});
                                    for (Value* v : inst->operands()) users[v].push_back(at);
                                } else {
                                    bb->remove_instruction(inst);
                                }
                                readers[i]->prepend_instruction(at);
                                std::vector<Instruction*> mine;
                                for (Instruction* u : all_users) {
                                    if (u->parent() != readers[i]) continue;
                                    if (i != 0) replace_uses_in(*u, res, at->result());
                                    mine.push_back(u);
                                }
                                users[at->result()] = std::move(mine);
                            }
                            moved += readers.size();
                        }
                    }
                }
            }
            if (inst->parent() == bb && may_trigger_gc(*inst)) gc_after = true;
            inst = prev;
        }
    }
    return moved;
}

} // namespace brass
