#include <brass/mir/bounds_check_elim.hpp>
#include <brass/mir/alias_analysis.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/cfg_simplify.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <brass/mir/loop_unswitch.hpp>
#include <brass/mir/uses.hpp>
#include "bounds_check_elim_internal.hpp"
#include "loop_unswitch_internal.hpp"
#include "range_check_version.hpp"
#include <cstdint>
#include <unordered_map>

namespace brass {

namespace {

using namespace detail;

// ---------------------------------------------------------------------------
// Comparisons, guards and branches whose outcome value ranges decide.

bool eliminate_range_decided_checks(
    Function& fn,
    Module& mod,
    const RangeAnalysis& ra,
    const RangeAnalysisOptions& opts,
    bool& branches_folded,
    std::unordered_map<const Value*, GuardElimCert>& pending_certs
) {
    bool changed = false;

    for (BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;

        Instruction* cur = bb->head();
        while (cur) {
            Instruction* next = cur->next();

            if (bce_as_int_comparison(cur->result()) && bce_is_int_value(cur->operand(0)) && bce_is_int_value(cur->operand(1))) {
                ValueRange r = ra.get_range_at(cur->result(), bb);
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
                    replace_all_uses(fn, cur->result(), folded);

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
                    replace_all_uses(fn, cur->result(), rep);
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
    bool progress = true;
    while (progress) {
        progress = false;
        auto uses = compute_use_counts(fn);
        for (BasicBlock* bb : fn.blocks()) {
            if (!bb) continue;
            Instruction* cur = bb->head();
            while (cur) {
                Instruction* next = cur->next();
                if (!cur->has_side_effects() && cur->produces_value() && uses[cur->result()] == 0) {
                    bb->remove_instruction(cur);
                    progress = true;
                }
                cur = next;
            }
        }
    }
}

} // namespace

bool run_bounds_check_elimination(Function& fn, Module& mod, const RangeAnalysisOptions& opts) {
    if (fn.blocks().empty() || !fn.entry_block()) return false;
    if (!opts.enable_bce && !opts.enable_implied_checks) return false;

    bool any_changed = false;
    std::unordered_map<const Value*, GuardElimCert> pending_certs;
    constexpr size_t kMaxRounds = 4;
    for (size_t round = 0; round < kMaxRounds; ++round) {
        fn.rebuild_cfg_predecessors();
        DominatorTree dom(fn);
        LoopAnalysis loops(fn, dom);
        RangeAnalysis ra(fn, dom, loops);
        AliasAnalysis aa(fn);

        bool round_changed = false;
        bool branches_folded = false;
        if (opts.enable_implied_checks) {
            round_changed |= run_implied_check_folder(fn, mod, dom, loops, ra, aa, opts, pending_certs);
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
        if (!branches_folded) break;
    }

    if (opts.enable_bce) {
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
                    any_changed = true;
                    break;
                }
                if (fn.blocks().size() != blocks_before) {
                    cfg_changed = true;
                    any_changed = true;
                    break;
                }
            }
            if (!unswitched && !cfg_changed) break;
        }
        if (version_loops_on_range_checks(fn)) {
            any_changed = true;
            fn.rebuild_cfg_predecessors();
            cfg_simplify_function(fn);
        }
        if (any_changed) {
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
