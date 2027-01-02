#include <brass/mir/bounds_check_elim.hpp>
#include <brass/mir/alias_analysis.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/cfg_simplify.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <brass/mir/loop_unswitch.hpp>
#include <brass/mir/scalar_opt.hpp>
#include <brass/mir/uses.hpp>
#include "bounds_check_elim_internal.hpp"
#include "loop_unswitch_internal.hpp"
#include "range_check_version.hpp"
#include <brass/mir/dense_id_map.hpp>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brass {

namespace {

using namespace detail;

// The i64 that sign-extending the i32 `v` gives, computed at 64 bits from
// what `v` is computed from: `trunc(x)` is x and an add or sub is done at 64
// bits, wherever the ranges show the 32-bit step does not wrap. A front end
// that holds integers as i64 and indexes with their low halves computes
// `zext(trunc(j) - 1)`; at 64 bits that is `j - 1`, which addressing absorbs,
// and j needs no second, 32-bit copy. With `b` null this only says whether
// it can (returning `v`), and counts in `folds` the truncations it drops.
Value* widened(Value* v, const RangeAnalysis& ra, BasicBlock* bb, Builder* b, int& folds, int depth = 0) {
    if (!v || v->type() != Type::i32() || depth > 6) return nullptr;
    auto range = [&](const Value* x) { return ra.get_range_at(x, bb); };
    auto in_i32 = [](int64_t lo, int64_t hi) { return lo >= INT32_MIN && hi <= INT32_MAX; };
    const Instruction* d = v->is_instruction() ? v->defining_instruction() : nullptr;
    if (d && d->opcode() == Opcode::iconst_i32) return b ? b->build_iconst_i64(d->imm_i32()) : v;
    if (d && d->opcode() == Opcode::trunc_i32 && d->operand_count() == 1 && d->operand(0)->type() == Type::i64()) {
        const ValueRange r = range(d->operand(0));
        if (!r.is_empty() && in_i32(r.min_val, r.max_val)) {
            ++folds;
            return b ? d->operand(0) : v;
        }
    }
    if (d && (d->opcode() == Opcode::add || d->opcode() == Opcode::sub) && d->operand_count() == 2) {
        const ValueRange r0 = range(d->operand(0));
        const ValueRange r1 = range(d->operand(1));
        if (!r0.is_empty() && !r1.is_empty() && in_i32(r0.min_val, r0.max_val) && in_i32(r1.min_val, r1.max_val)) {
            const bool add = d->opcode() == Opcode::add;
            const int64_t lo = add ? r0.min_val + r1.min_val : r0.min_val - r1.max_val;
            const int64_t hi = add ? r0.max_val + r1.max_val : r0.max_val - r1.min_val;
            if (in_i32(lo, hi)) {
                Value* x = widened(d->operand(0), ra, bb, b, folds, depth + 1);
                Value* y = x ? widened(d->operand(1), ra, bb, b, folds, depth + 1) : nullptr;
                if (x && y) return b ? (add ? b->build_add(x, y) : b->build_sub(x, y)) : v;
            }
        }
    }
    return b ? b->build_sext_i64(v) : v;
}

// The low half of `min(sext(p) + c, sext(v))`, c in [0, 1], computed at 32
// bits: `min32(p == INT32_MAX ? p : p + c, v)`. The 64-bit sum passes int32
// only at p = INT32_MAX, c = 1, where the minimum is v either way. A front
// end that adds an int32 and a 0/1 without overflow checks, at 64 bits, and
// takes the minimum with an int32 (an edit distance's substitution step)
// otherwise sign-extends both sides on the way into the comparison, which
// in a dynamic-programming loop lies on the loop-carried chain; the
// saturating add does not depend on v.
Value* narrowed_min(Instruction* trunc, const RangeAnalysis& ra, BasicBlock* bb, Builder& b) {
    auto def = [](Value* v, Opcode op) -> Instruction* {
        Instruction* d = v && v->is_instruction() ? v->defining_instruction() : nullptr;
        return d && d->opcode() == op ? d : nullptr;
    };
    auto from_i32 = [&](Value* v) -> Value* {
        Instruction* d = def(v, Opcode::sext_i64);
        return d && d->operand(0)->type() == Type::i32() ? d->operand(0) : nullptr;
    };
    Instruction* sel = def(trunc->operand(0), Opcode::select);
    if (!sel || sel->type() != Type::i64() || sel->operand_count() != 3) return nullptr;
    Instruction* cmp = def(sel->operand(0), Opcode::slt);
    if (!cmp) cmp = def(sel->operand(0), Opcode::sle);
    if (!cmp || cmp->operand(0) != sel->operand(1) || cmp->operand(1) != sel->operand(2)) return nullptr;
    // select(a < b, a, b) with a = sext(p) + c, b = sext(v), or the other way round.
    for (int side = 0; side < 2; ++side) {
        Value* sum = cmp->operand(side);
        Value* v = from_i32(cmp->operand(1 - side));
        Instruction* add = def(sum, Opcode::add);
        if (!v || !add) continue;
        for (int k = 0; k < 2; ++k) {
            Value* p = from_i32(add->operand(k));
            Value* c = add->operand(1 - k);
            if (!p) continue;
            const ValueRange rc = ra.get_range_at(c, bb);
            if (rc.is_empty() || rc.min_val < 0 || rc.max_val > 1) continue;
            Value* c32 = nullptr;
            if (Instruction* cs = def(c, Opcode::select); cs && cs->operand_count() == 3) {
                int64_t t = 0, f = 0;
                if (bce_get_const_int(cs->operand(1), t) && bce_get_const_int(cs->operand(2), f)) {
                    c32 = b.build_select(cs->operand(0), b.build_iconst_i32(static_cast<int32_t>(t)),
                                         b.build_iconst_i32(static_cast<int32_t>(f)));
                }
            }
            if (!c32) c32 = b.build_trunc_i32(c);
            Value* at_max = b.build_eq(p, b.build_iconst_i32(INT32_MAX));
            Value* sat = b.build_select(at_max, p, b.build_add(p, c32));
            // Ties pick either side: they are equal.
            Value* lt = side == 0 ? b.build_slt(sat, v) : b.build_slt(v, sat);
            return side == 0 ? b.build_select(lt, sat, v) : b.build_select(lt, v, sat);
        }
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// Comparisons, guards and branches whose outcome value ranges decide.

struct LazyUseIndex {
    explicit LazyUseIndex(Function& fn) : fn_(fn) {}

    void invalidate() {
        built_ = false;
        users_.clear();
        removed_.clear();
    }

    void mark_removed(const Instruction* inst) {
        if (built_ && inst) removed_.insert(inst);
    }

    void replace_all(const Value* old_val, Value* new_val) {
        if (!old_val || !new_val || old_val == new_val) return;
        if (!built_) {
            built_ = true;
            users_.clear();
            users_.reserve(fn_.current_next_value_id());
            for (BasicBlock* bb : fn_.blocks()) {
                if (!bb) continue;
                for (Instruction* inst : *bb) {
                    if (!inst) continue;
                    for_each_use(*inst, [&](const Value* v) {
                        if (!v) return;
                        auto& list = users_[v];
                        if (list.empty() || list.back() != inst) list.push_back(inst);
                    });
                }
            }
        }
        if (auto* list = users_.find(old_val)) {
            std::vector<Instruction*> work = std::move(*list);
            list->clear();
            for (Instruction* inst : work) {
                if (inst && removed_.find(inst) == removed_.end()) {
                    replace_uses_in(*inst, old_val, new_val);
                    auto& dst = users_[new_val];
                    if (dst.empty() || dst.back() != inst) dst.push_back(inst);
                }
            }
        }
    }

private:
    Function& fn_;
    bool built_ = false;
    DenseIdMap<Value, std::vector<Instruction*>> users_;
    std::unordered_set<const Instruction*> removed_;
};

bool eliminate_range_decided_checks(
    Function& fn,
    Module& mod,
    const RangeAnalysis& ra,
    const RangeAnalysisOptions& opts,
    bool& branches_folded,
    std::unordered_map<const Value*, GuardElimCert>& pending_certs
) {
    bool changed = false;
    LazyUseIndex use_index(fn);

    for (BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;

        Instruction* cur = bb->head();
        while (cur) {
            Instruction* next = cur->next();

            if (cur->opcode() == Opcode::trunc_i32 && cur->operand_count() == 1) {
                Builder b(mod);
                b.set_function(&fn);
                b.position_before(cur);
                if (Value* narrow = narrowed_min(cur, ra, bb, b)) {
                    use_index.replace_all(cur->result(), narrow);
                    bb->remove_instruction(cur);
                    use_index.invalidate();
                    changed = true;
                    cur = next;
                    continue;
                }
            }

            // A widened i32 computed at 64 bits (widened). `sext(trunc(x))`
            // becomes x itself, so the round trip a front end makes to test
            // that a 64-bit integer is an int32 (`sext(trunc(x)) == x`)
            // compares x with itself, which folds. A zero extension is a sign
            // extension where the value is not negative.
            if ((cur->opcode() == Opcode::sext_i64 || cur->opcode() == Opcode::zext_i64) &&
                cur->operand_count() == 1 && cur->operand(0) && cur->operand(0)->type() == Type::i32()) {
                Value* narrow = cur->operand(0);
                bool signed_ok = cur->opcode() == Opcode::sext_i64;
                if (!signed_ok) {
                    const ValueRange r = ra.get_range_at(narrow, bb);
                    signed_ok = !r.is_empty() && r.min_val >= 0 && r.max_val <= INT32_MAX;
                }
                int folds = 0;
                if (signed_ok && widened(narrow, ra, bb, nullptr, folds) && folds > 0) {
                    Builder b(mod);
                    b.set_function(&fn);
                    b.position_before(cur);
                    Value* wide = widened(narrow, ra, bb, &b, folds);
                    use_index.replace_all(cur->result(), wide);
                    bb->remove_instruction(cur);
                    use_index.invalidate();
                    changed = true;
                    cur = next;
                    continue;
                }
            }

            if (bce_as_int_comparison(cur->result()) && bce_is_int_value(cur->operand(0)) && bce_is_int_value(cur->operand(1))) {
                ValueRange r = ra.get_range_at(cur->result(), bb);
                // An integer compared with itself.
                if (cur->operand(0) == cur->operand(1)) {
                    const Opcode o = cur->opcode();
                    const bool holds = o == Opcode::eq || o == Opcode::sle || o == Opcode::sge ||
                                       o == Opcode::ule || o == Opcode::uge;
                    r = ValueRange(holds ? 1 : 0, holds ? 1 : 0);
                }
                if (r.is_constant() && (r.min_val == 0 || r.min_val == 1)) {
                    Builder b(mod);
                    b.set_function(&fn);
                    b.position_before(cur);
                    Value* folded = b.build_iconst_i32(static_cast<int32_t>(r.min_val));
                    if (r.min_val == 1) {
                        GuardElimCert cert;
                        cert.check_op = cur->opcode();
                        const Value* lhs = cur->operand(0);
                        cert.witness_inst_or_val_id = lhs ? lhs->id() : 0;
                        int64_t mask_c = 0;
                        if (lhs && lhs->is_instruction() && lhs->defining_instruction() &&
                            lhs->defining_instruction()->opcode() == Opcode::and_ &&
                            ((bce_get_const_int(lhs->defining_instruction()->operand(1), mask_c) && mask_c >= 0) ||
                             (bce_get_const_int(lhs->defining_instruction()->operand(0), mask_c) && mask_c >= 0))) {
                            cert.reason = GuardElimCert::Reason::NonNegativeMask;
                            cert.bound_min = 0;
                            cert.bound_max = mask_c;
                        } else {
                            ValueRange r_lhs = ra.get_range_at(lhs, bb);
                            cert.reason = GuardElimCert::Reason::RangeProven;
                            cert.bound_min = r_lhs.is_empty() ? 0 : r_lhs.min_val;
                            cert.bound_max = r_lhs.is_empty() ? 0 : r_lhs.max_val;
                        }
                        pending_certs[folded] = cert;
                    }
                    use_index.replace_all(cur->result(), folded);

                    Instruction* term = bb->terminator();
                    if (term && term->opcode() == Opcode::br_if && term->operand(0) == folded) {
                        bce_fold_branch(term, r.min_val != 0);
                        if (opts.stats) opts.stats->branches_folded++;
                        branches_folded = true;
                    }
                    if (opts.stats) opts.stats->bounds_checks_eliminated++;
                    changed = true;
                }
            } else if (cur->opcode() == Opcode::guard) {
                ValueRange r_cond = ra.get_range_at(cur->operand(0), bb);
                if (r_cond.is_constant() && r_cond.min_val != 0) {
                    GuardElimCert cert;
                    auto it = pending_certs.find(cur->operand(0));
                    if (it != pending_certs.end()) {
                        cert = it->second;
                    } else {
                        cert.reason = GuardElimCert::Reason::RangeProven;
                        cert.bound_min = r_cond.min_val;
                        cert.bound_max = r_cond.max_val;
                    }
                    cert.eliminated_resume_id = cur->resume_id();
                    cert.block_id = bb->id();
                    cert.same_id_guards = count_guards_with_resume_id(*bb, cur->resume_id());
                    fn.add_guard_elim_cert(cert);
                    use_index.mark_removed(cur);
                    bb->remove_instruction(cur);
                    if (opts.stats) opts.stats->guards_eliminated++;
                    changed = true;
                }
            } else if (cur->opcode() == Opcode::br_if) {
                ValueRange r_cond = ra.get_range_at(cur->operand(0), bb);
                if (r_cond.is_constant()) {
                    bce_fold_branch(cur, r_cond.min_val != 0);
                    if (opts.stats) opts.stats->branches_folded++;
                    branches_folded = true;
                    changed = true;
                }
            }

            cur = next;
        }
    }

    return changed;
}

bool fold_boolean_and_branches(Function& fn, Module& mod, const RangeAnalysisOptions& opts, bool& branches_folded) {
    bool changed = false;
    LazyUseIndex use_index(fn);
    for (BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (Instruction* cur = bb->head(); cur; cur = cur->next()) {
            if ((cur->opcode() == Opcode::and_ || cur->opcode() == Opcode::or_) && cur->operand_count() == 2 && cur->type() == Type::i32()) {
                int64_t c0 = 0, c1 = 0;
                bool has0 = bce_get_const_int(cur->operand(0), c0);
                bool has1 = bce_get_const_int(cur->operand(1), c1);
                Value* rep = nullptr;
                if (has0 && has1) {
                    Builder b(mod);
                    b.set_function(&fn);
                    b.position_before(cur);
                    int32_t res = (cur->opcode() == Opcode::and_) ? static_cast<int32_t>(c0 & c1) : static_cast<int32_t>(c0 | c1);
                    rep = b.build_iconst_i32(res);
                } else if (cur->opcode() == Opcode::and_) {
                    if (has0 && c0 == 1 && bce_is_bool_expr(cur->operand(1))) rep = cur->operand(1);
                    else if (has1 && c1 == 1 && bce_is_bool_expr(cur->operand(0))) rep = cur->operand(0);
                    else if ((has0 && c0 == 0) || (has1 && c1 == 0)) {
                        Builder b(mod);
                        b.set_function(&fn);
                        b.position_before(cur);
                        rep = b.build_iconst_i32(0);
                    }
                } else if (cur->opcode() == Opcode::or_) {
                    if (has0 && c0 == 0) rep = cur->operand(1);
                    else if (has1 && c1 == 0) rep = cur->operand(0);
                    else if ((has0 && c0 == 1 && bce_is_bool_expr(cur->operand(1))) ||
                             (has1 && c1 == 1 && bce_is_bool_expr(cur->operand(0)))) {
                        Builder b(mod);
                        b.set_function(&fn);
                        b.position_before(cur);
                        rep = b.build_iconst_i32(1);
                    }
                }
                if (rep && rep->type() == cur->type()) {
                    use_index.replace_all(cur->result(), rep);
                    changed = true;
                }
            } else if (cur->opcode() == Opcode::br_if) {
                int64_t c = 0;
                if (bce_get_const_int(cur->operand(0), c)) {
                    bce_fold_branch(cur, c != 0);
                    if (opts.stats) opts.stats->branches_folded++;
                    branches_folded = true;
                    changed = true;
                }
            }
        }
    }
    return changed;
}

void remove_dead_pure_instructions(Function& fn) {
    auto uses = compute_use_counts(fn);
    DenseIdMap<Value, uint8_t> queued(fn.current_next_value_id());
    std::vector<Instruction*> worklist;
    for (BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (Instruction* inst : *bb) {
            if (!inst || inst->has_side_effects() || !inst->produces_value()) continue;
            const Value* res = inst->result();
            if (uses[res] == 0 && queued.insert(res, 1)) {
                worklist.push_back(inst);
            }
        }
    }
    while (!worklist.empty()) {
        Instruction* inst = worklist.back();
        worklist.pop_back();
        if (!inst || !inst->parent()) continue;
        for_each_use(*inst, [&](const Value* v) {
            if (!v) return;
            uint32_t* cnt = uses.find(v);
            if (!cnt || *cnt == 0) return;
            if (--(*cnt) == 0 && v->is_instruction()) {
                Instruction* def = v->defining_instruction();
                if (def && def->parent() && !def->has_side_effects() && def->produces_value()) {
                    if (queued.insert(v, 1)) {
                        worklist.push_back(def);
                    }
                }
            }
        });
        inst->parent()->remove_instruction(inst);
    }
}

bool function_has_bce_candidates(const Function& fn) noexcept {
    for (const BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (const Instruction* inst : *bb) {
            if (!inst) continue;
            const Opcode op = inst->opcode();
            if (op == Opcode::br_if || op == Opcode::guard || op == Opcode::trunc_i32 ||
                op == Opcode::sext_i64 || op == Opcode::zext_i64 || op == Opcode::and_ ||
                op == Opcode::or_ || is_comparison(op)) {
                return true;
            }
        }
    }
    return false;
}

} // namespace

bool run_bounds_check_elimination(Function& fn, Module& mod, const RangeAnalysisOptions& opts) {
    if (fn.blocks().empty() || !fn.entry_block()) return false;
    if (!opts.enable_bce && !opts.enable_implied_checks) return false;
    if (!function_has_bce_candidates(fn)) {
        if (!fn.guard_elim_certs().empty()) fn.reconcile_guard_elim_certs();
        return false;
    }

    bool any_changed = false;
    bool has_loops = true;
    bool last_branches_folded = false;
    std::unordered_map<const Value*, GuardElimCert> pending_certs;
    constexpr size_t kMaxRounds = 4;
    for (size_t round = 0; round < kMaxRounds; ++round) {
        fn.rebuild_cfg_predecessors();
        DominatorTree dom(fn);
        LoopAnalysis loops(fn, dom);
        has_loops = !loops.top_level_loops().empty();
        RangeAnalysis ra(fn, dom, loops);
        std::optional<AliasAnalysis> aa;
        if (opts.enable_implied_checks) aa.emplace(fn);

        bool round_changed = false;
        bool branches_folded = false;
        if (opts.enable_implied_checks) {
            round_changed |= run_implied_check_folder(fn, mod, dom, loops, ra, *aa, opts, pending_certs);
        }
        if (opts.enable_bce) {
            round_changed |= eliminate_range_decided_checks(fn, mod, ra, opts, branches_folded, pending_certs);
        }
        if (round == 0 || round_changed) {
            round_changed |= fold_boolean_and_branches(fn, mod, opts, branches_folded);
        }
        if (round_changed) {
            any_changed = true;
            fn.rebuild_cfg_predecessors();
            cfg_simplify_function(fn);
            fn.rebuild_cfg_predecessors();
            remove_dead_pure_instructions(fn);
            fn.rebuild_cfg_predecessors();
        }
        last_branches_folded = branches_folded;
        if (!branches_folded) break;
    }
    if (last_branches_folded) has_loops = true;

    if (opts.enable_bce && has_loops) {
        bool loop_changed = false;
        LoopUnswitchOptions uo;
        for (size_t round = 0; round < kMaxRounds; ++round) {
            fn.rebuild_cfg_predecessors();
            DominatorTree dom(fn);
            LoopAnalysis loops(fn, dom);
            bool unswitched = false;
            bool cfg_changed = false;
            for (LoopInfo* loop : loops.post_order_loops()) {
                if (!loop) continue;
                const size_t blocks_before = fn.blocks().size();
                if (unswitch_fast_slow_loop(fn, *loop, dom, uo)) {
                    unswitched = true;
                    loop_changed = true;
                    any_changed = true;
                    break;
                }
                if (fn.blocks().size() != blocks_before) {
                    cfg_changed = true;
                    loop_changed = true;
                    any_changed = true;
                    break;
                }
            }
            if (!unswitched && !cfg_changed) break;
        }
        for (int rcv_round = 0; rcv_round < 2; ++rcv_round) {
            if (!version_loops_on_range_checks(fn)) break;
            loop_changed = true;
            any_changed = true;
            fn.rebuild_cfg_predecessors();
            cfg_simplify_function(fn);
            hoist_loop_invariants(fn);
        }
        if (loop_changed) {
            fn.rebuild_cfg_predecessors();
            remove_dead_pure_instructions(fn);
            fn.rebuild_cfg_predecessors();
        }
    }

    fn.reconcile_guard_elim_certs();
    return any_changed;
}

bool run_bounds_check_elimination(Module& mod, const RangeAnalysisOptions& opts) {
    bool changed = false;
    for (Function* fn : mod.functions()) {
        if (fn) {
            changed |= run_bounds_check_elimination(*fn, mod, opts);
        }
    }
    return changed;
}

} // namespace brass
