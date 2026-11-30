#include <brass/verify/bv_algebra.hpp>
#include <brass/verify/bv_incremental.hpp>
#include <brass/verify/bv_simplex.hpp>
#include <brass/verify/bv_theories.hpp>
#include "bv_bitblast.hpp"
#include "bv_solver.hpp"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>

namespace brass::verify {

struct BVIncrementalSolver::Impl {
    using Lit = CDCLSolver::Lit;

    BVContext& ctx;
    BitBlaster blaster;
    bool root_unsat = false;
    bool concrete_checked_once = false;

    struct Scope {
        Lit act_lit = CDCLSolver::kLitUndef;
        std::vector<BVNodeId> conds;
    };
    std::vector<BVNodeId> permanent_conds;
    std::vector<Scope> scopes;

    struct TrackedEntry {
        BVNodeId cond = 0;
        uint32_t tag = 0;
        Lit act_lit = CDCLSolver::kLitUndef;
    };
    std::vector<TrackedEntry> tracked;
    std::unordered_map<uint32_t, size_t> tag_to_index;
    std::unordered_map<Lit, uint32_t> lit_to_tag;

    explicit Impl(BVContext& c) : ctx(c), blaster(c) {}

    Lit node_nonzero_lit(BVNodeId cond) {
        blaster.blast_cone(cond);
        const auto& bvec = blaster.bits[cond];
        if (bvec.empty()) return blaster.sat.false_lit();
        if (bvec.size() == 1) return bvec[0];
        Lit acc = blaster.sat.false_lit();
        for (Lit l : bvec) acc = blaster.sat.mk_or(acc, l);
        return acc;
    }

    bool verify_model(const std::vector<uint64_t>& model,
                      const std::vector<BVNodeId>& extra_conds) const {
        for (BVNodeId c : permanent_conds) {
            if (ctx.eval_concrete(c, model) == 0) return false;
        }
        for (const auto& sc : scopes) {
            for (BVNodeId c : sc.conds) {
                if (ctx.eval_concrete(c, model) == 0) return false;
            }
        }
        for (BVNodeId c : extra_conds) {
            if (ctx.eval_concrete(c, model) == 0) return false;
        }
        return true;
    }

    IncrementalSolveResult run_solve(
        const std::vector<Lit>& extra_assumps,
        const std::vector<BVNodeId>& extra_conds,
        uint32_t max_conflicts,
        uint64_t timeout_ms,
        bool map_core_tags
    ) {
        IncrementalSolveResult res;
        if (root_unsat || !blaster.sat.is_ok()) {
            res.status = SolveOutcome::Unsat;
            return res;
        }

        // If any active assertion involves arrays or uninterpreted functions, run
        // Ackermann/McCarthy elimination on the active slice and map models back.
        bool any_theory = false;
        auto check_th = [&](BVNodeId c) {
            if (!any_theory && cone_has_arrays_or_uf(ctx, c)) any_theory = true;
        };
        for (BVNodeId c : permanent_conds) check_th(c);
        for (const auto& sc : scopes) for (BVNodeId c : sc.conds) check_th(c);
        for (BVNodeId c : extra_conds) check_th(c);
        if (any_theory) {
            auto make_bool = [&](BVNodeId c) {
                uint32_t cw = ctx.width(c);
                return (cw == 1) ? c : ctx.make_binary(BVOp::Ne, c, ctx.make_const(0, cw), 1);
            };
            auto build_conj = [&](const std::vector<BVNodeId>& sub_extras) {
                BVNodeId conj = ctx.make_const(1, 1);
                for (BVNodeId c : permanent_conds) conj = ctx.make_binary(BVOp::And, conj, make_bool(c), 1);
                for (const auto& sc : scopes) {
                    for (BVNodeId c : sc.conds) conj = ctx.make_binary(BVOp::And, conj, make_bool(c), 1);
                }
                for (BVNodeId c : sub_extras) conj = ctx.make_binary(BVOp::And, conj, make_bool(c), 1);
                return conj;
            };
            BVNodeId conj = build_conj(extra_conds);
            BVContext lowered;
            BVNodeId lroot = 0;
            std::vector<uint32_t> orig_to_out;
            if (!eliminate_arrays_and_uf(ctx, conj, lowered, lroot, orig_to_out)) {
                res.status = SolveOutcome::Unknown;
                return res;
            }
            SolveOutcome sub = solve_nonzero_internal(lowered, lroot, max_conflicts, true);
            res.status = sub.status;
            if (sub.status == SolveOutcome::Sat) {
                res.model.assign(ctx.vars().size(), 0);
                for (size_t vi = 0; vi < ctx.vars().size(); ++vi) {
                    uint32_t ov = orig_to_out[vi];
                    if (ov < sub.model.size()) res.model[vi] = sub.model[ov];
                }
            } else if (sub.status == SolveOutcome::Unsat && map_core_tags &&
                       extra_assumps.size() == extra_conds.size()) {
                // Quick deletion-based core minimization for tracked array/UF assertions
                std::vector<size_t> keep(extra_conds.size());
                for (size_t k = 0; k < extra_conds.size(); ++k) keep[k] = k;
                for (size_t pos = 0; pos < keep.size(); ) {
                    std::vector<BVNodeId> trial;
                    trial.reserve(keep.size() - 1);
                    for (size_t k = 0; k < keep.size(); ++k) {
                        if (k != pos) trial.push_back(extra_conds[keep[k]]);
                    }
                    BVContext tlow;
                    BVNodeId troot = 0;
                    std::vector<uint32_t> tmap;
                    BVNodeId tc = build_conj(trial);
                    if (eliminate_arrays_and_uf(ctx, tc, tlow, troot, tmap) &&
                        solve_nonzero_internal(tlow, troot, max_conflicts, true).status == SolveOutcome::Unsat) {
                        keep.erase(keep.begin() + static_cast<ptrdiff_t>(pos));
                    } else {
                        ++pos;
                    }
                }
                for (size_t k : keep) {
                    auto it = lit_to_tag.find(extra_assumps[k]);
                    if (it != lit_to_tag.end()) res.unsat_core_tags.push_back(it->second);
                }
            }
            return res;
        }

        // Fast concrete seed & cheap algebraic/Simplex tiers when query is un-scoped
        if (!concrete_checked_once && scopes.empty() && extra_conds.empty() &&
            !permanent_conds.empty() && tracked.empty()) {
            concrete_checked_once = true;
            BVNodeId combined = permanent_conds[0];
            for (size_t pi = 1; pi < permanent_conds.size(); ++pi) {
                if (ctx.width(combined) == 1 && ctx.width(permanent_conds[pi]) == 1) {
                    combined = ctx.make_binary(BVOp::And, combined, permanent_conds[pi], 1);
                } else {
                    combined = UINT32_MAX;
                    break;
                }
            }
            if (combined != UINT32_MAX) {
                std::vector<uint64_t> fast_model;
                if (try_concrete_search(ctx, combined, fast_model)) {
                    res.status = SolveOutcome::Sat;
                    res.model = std::move(fast_model);
                    return res;
                }
                SolveOutcome simp = solve_linear_bv_simplex(ctx, combined);
                if (simp.status != SolveOutcome::Unknown) {
                    res.status = simp.status;
                    res.model = std::move(simp.model);
                    return res;
                }
                SolveOutcome alg = try_algebraic_refute(ctx, combined);
                if (alg.status != SolveOutcome::Unknown) {
                    res.status = alg.status;
                    res.model = std::move(alg.model);
                    return res;
                }
            }
        }

        std::vector<Lit> all_assumps;
        all_assumps.reserve(scopes.size() + extra_assumps.size());
        for (const auto& sc : scopes) {
            all_assumps.push_back(sc.act_lit);
        }
        all_assumps.insert(all_assumps.end(), extra_assumps.begin(), extra_assumps.end());

        SolveOutcome::Status st = blaster.sat.solve_assuming(
            all_assumps, max_conflicts, timeout_ms);
        res.conflicts = blaster.sat.last_conflicts();

        if (st == SolveOutcome::Unsat) {
            res.status = SolveOutcome::Unsat;
            if (map_core_tags) {
                for (Lit cl : blaster.sat.unsat_core()) {
                    auto it = lit_to_tag.find(cl);
                    if (it != lit_to_tag.end()) {
                        res.unsat_core_tags.push_back(it->second);
                    }
                }
            }
            return res;
        }
        if (st != SolveOutcome::Sat) {
            res.status = SolveOutcome::Unknown;
            return res;
        }

        std::vector<uint64_t> model = blaster.extract_model();
        if (verify_model(model, extra_conds)) {
            res.status = SolveOutcome::Sat;
            res.model = std::move(model);
            return res;
        }

        if (!blaster.has_unsupported_op) {
            if (strict_solver_check_enabled()) {
                assert(false && "BVIncrementalSolver soundness bug: SAT model failed concrete eval");
                std::abort();
            }
            static std::atomic<bool> s_logged{false};
            if (!s_logged.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                    "[brass::verify] warning: BVIncrementalSolver SAT model failed concrete eval; "
                    "returning Unknown\n");
            }
        }
        res.status = SolveOutcome::Unknown;
        return res;
    }
};

BVIncrementalSolver::BVIncrementalSolver(BVContext& ctx)
    : impl_(std::make_unique<Impl>(ctx)) {}

BVIncrementalSolver::~BVIncrementalSolver() = default;
BVIncrementalSolver::BVIncrementalSolver(BVIncrementalSolver&&) noexcept = default;
BVIncrementalSolver& BVIncrementalSolver::operator=(BVIncrementalSolver&&) noexcept = default;

bool BVIncrementalSolver::assert_true(BVNodeId cond) {
    if (impl_->root_unsat) return false;
    const auto& nodes = impl_->ctx.nodes();
    if (cond >= nodes.size()) return true;

    if (impl_->scopes.empty()) {
        if (!impl_->blaster.propagate_conjunct_bounds(cond)) {
            impl_->root_unsat = true;
            return false;
        }
        // Split top-level 1-bit And conjuncts into separate clauses for unit propagation.
        if (nodes[cond].width == 1) {
            std::vector<BVNodeId> stack = {cond};
            while (!stack.empty()) {
                BVNodeId u = stack.back();
                stack.pop_back();
                const BVNode& n = nodes[u];
                if (n.op == BVOp::And && n.width == 1) {
                    stack.push_back(n.a);
                    stack.push_back(n.b);
                } else {
                    impl_->permanent_conds.push_back(u);
                    Impl::Lit lit = impl_->node_nonzero_lit(u);
                    if (!impl_->blaster.sat.add_clause(lit)) {
                        impl_->root_unsat = true;
                        return false;
                    }
                }
            }
            return true;
        }
        impl_->permanent_conds.push_back(cond);
        Impl::Lit lit = impl_->node_nonzero_lit(cond);
        if (!impl_->blaster.sat.add_clause(lit)) {
            impl_->root_unsat = true;
            return false;
        }
        return true;
    }

    auto& top = impl_->scopes.back();
    top.conds.push_back(cond);
    Impl::Lit lit = impl_->node_nonzero_lit(cond);
    return impl_->blaster.sat.add_clause(CDCLSolver::neg(top.act_lit), lit);
}

void BVIncrementalSolver::add_tracked_assertion(BVNodeId cond, uint32_t tag) {
    Impl::Lit act = CDCLSolver::mk_lit(impl_->blaster.sat.new_var());
    Impl::Lit lit = impl_->node_nonzero_lit(cond);
    impl_->blaster.sat.add_clause(CDCLSolver::neg(act), lit);
    size_t idx = impl_->tracked.size();
    impl_->tracked.push_back({cond, tag, act});
    impl_->tag_to_index[tag] = idx;
    impl_->lit_to_tag[act] = tag;
}

IncrementalSolveResult BVIncrementalSolver::solve(
    const std::vector<BVNodeId>& assumptions,
    uint32_t max_conflicts,
    uint64_t timeout_ms
) {
    std::vector<Impl::Lit> assumps;
    assumps.reserve(assumptions.size());
    for (BVNodeId c : assumptions) {
        assumps.push_back(impl_->node_nonzero_lit(c));
    }
    return impl_->run_solve(assumps, assumptions, max_conflicts, timeout_ms, false);
}

IncrementalSolveResult BVIncrementalSolver::solve_tracked(
    const std::vector<uint32_t>& active_tags,
    uint32_t max_conflicts,
    uint64_t timeout_ms
) {
    std::vector<Impl::Lit> assumps;
    std::vector<BVNodeId> conds;
    assumps.reserve(active_tags.size());
    conds.reserve(active_tags.size());
    for (uint32_t tag : active_tags) {
        auto it = impl_->tag_to_index.find(tag);
        if (it == impl_->tag_to_index.end()) continue;
        const auto& entry = impl_->tracked[it->second];
        assumps.push_back(entry.act_lit);
        conds.push_back(entry.cond);
    }
    return impl_->run_solve(assumps, conds, max_conflicts, timeout_ms, true);
}

bool BVIncrementalSolver::block_model(
    const std::vector<uint32_t>& var_indices,
    const std::vector<uint64_t>& model
) {
    if (impl_->root_unsat) return false;
    const auto& vars = impl_->ctx.vars();
    std::vector<Impl::Lit> clause;
    for (uint32_t vi : var_indices) {
        if (vi >= vars.size()) continue;
        BVNodeId vid = vars[vi].node_id;
        impl_->blaster.blast_cone(vid);
        const auto& vbits = impl_->blaster.bits[vid];
        uint64_t val = (vi < model.size()) ? model[vi] : 0ULL;
        for (size_t bi = 0; bi < vbits.size(); ++bi) {
            bool bit_is_1 = ((val >> bi) & 1ULL) != 0;
            clause.push_back(bit_is_1 ? CDCLSolver::neg(vbits[bi]) : vbits[bi]);
        }
    }
    if (clause.empty()) {
        if (impl_->scopes.empty()) {
            impl_->root_unsat = true;
            return false;
        }
        return impl_->blaster.sat.add_clause(CDCLSolver::neg(impl_->scopes.back().act_lit));
    }
    if (!impl_->scopes.empty()) {
        clause.push_back(CDCLSolver::neg(impl_->scopes.back().act_lit));
    }
    if (!impl_->blaster.sat.add_clause(clause)) {
        if (impl_->scopes.empty()) impl_->root_unsat = true;
        return false;
    }
    return true;
}

void BVIncrementalSolver::push() {
    Impl::Lit act = CDCLSolver::mk_lit(impl_->blaster.sat.new_var());
    impl_->scopes.push_back({act, {}});
}

void BVIncrementalSolver::pop() {
    if (impl_->scopes.empty()) return;
    Impl::Lit act = impl_->scopes.back().act_lit;
    impl_->scopes.pop_back();
    // Permanently deactivate the popped scope literal to free its clauses during propagation.
    impl_->blaster.sat.add_clause(CDCLSolver::neg(act));
}

IncrementalSolveResult BVIncrementalSolver::optimize(
    BVNodeId objective,
    bool minimize,
    bool is_signed,
    uint32_t max_conflicts,
    uint64_t timeout_ms,
    int64_t* out_opt_val
) {
    auto t0 = std::chrono::steady_clock::now();
    auto remaining_ms = [&]() -> uint64_t {
        if (timeout_ms == 0) return 0;
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        if (elapsed >= static_cast<int64_t>(timeout_ms)) return 1;
        return timeout_ms - static_cast<uint64_t>(elapsed);
    };

    IncrementalSolveResult init = solve({}, max_conflicts, timeout_ms);
    if (init.status != SolveOutcome::Sat) {
        return init;
    }

    impl_->blaster.blast_cone(objective);
    const uint32_t w = impl_->ctx.width(objective);
    if (w == 0 || w > 64) {
        init.optimal = true;
        return init;
    }

    std::vector<uint64_t> best_model = std::move(init.model);
    uint64_t best_raw = impl_->ctx.eval_concrete(objective, best_model) & width_mask(w);
    uint32_t total_conflicts = init.conflicts;
    bool proven_optimal = true;

    std::vector<Impl::Lit> fixed_bits;
    fixed_bits.reserve(w);

    for (uint32_t step = 0; step < w; ++step) {
        uint32_t bit = w - 1u - step;
        bool is_sign_bit = is_signed && (bit == w - 1u);
        bool want_one = minimize ? is_sign_bit : !is_sign_bit;
        bool cur_one = ((best_raw >> bit) & 1ULL) != 0;

        Impl::Lit b_lit = impl_->blaster.bit_at(impl_->blaster.bits[objective], bit);
        Impl::Lit desired_lit = want_one ? b_lit : CDCLSolver::neg(b_lit);
        Impl::Lit fallback_lit = want_one ? CDCLSolver::neg(b_lit) : b_lit;

        if (cur_one == want_one) {
            fixed_bits.push_back(desired_lit);
            continue;
        }

        if (timeout_ms > 0) {
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            if (elapsed >= static_cast<int64_t>(timeout_ms)) {
                proven_optimal = false;
                break;
            }
        }

        fixed_bits.push_back(desired_lit);
        IncrementalSolveResult probe = impl_->run_solve(
            fixed_bits, {}, max_conflicts, remaining_ms(), false);
        total_conflicts += probe.conflicts;

        if (probe.status == SolveOutcome::Sat) {
            uint64_t new_raw = impl_->ctx.eval_concrete(objective, probe.model) & width_mask(w);
            if (((new_raw >> bit) & 1ULL) != (want_one ? 1ULL : 0ULL)) {
                proven_optimal = false;
                break;
            }
            best_model = std::move(probe.model);
            best_raw = new_raw;
        } else if (probe.status == SolveOutcome::Unsat) {
            fixed_bits.back() = fallback_lit;
        } else {
            proven_optimal = false;
            break;
        }
    }

    if (out_opt_val) {
        *out_opt_val = is_signed ? sign_extend_bits(best_raw, w) : static_cast<int64_t>(best_raw);
    }

    IncrementalSolveResult out;
    out.status = SolveOutcome::Sat;
    out.optimal = proven_optimal;
    out.model = std::move(best_model);
    out.conflicts = total_conflicts;
    return out;
}

} // namespace brass::verify
