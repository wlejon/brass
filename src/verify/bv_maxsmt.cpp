#include <brass/verify/bv_maxsmt.hpp>
#include "bv_bitblast.hpp"
#include <algorithm>
#include <chrono>
#include <unordered_map>

namespace brass::verify {

namespace {

using Lit = CDCLSolver::Lit;

Lit make_nonzero_lit(BitBlaster& blaster, BVNodeId cond) {
    blaster.blast_cone(cond);
    const auto& bvec = blaster.bits[cond];
    if (bvec.empty()) return blaster.sat.false_lit();
    if (bvec.size() == 1) return bvec[0];
    Lit acc = blaster.sat.false_lit();
    for (Lit l : bvec) acc = blaster.sat.mk_or(acc, l);
    return acc;
}

void add_exactly_one(CDCLSolver& sat, const std::vector<Lit>& b) {
    if (b.empty()) return;
    if (b.size() == 1) {
        sat.add_clause(b[0]);
        return;
    }
    sat.add_clause(b);
    if (b.size() <= 8) {
        for (size_t i = 0; i < b.size(); ++i) {
            for (size_t j = i + 1; j < b.size(); ++j) {
                sat.add_clause(CDCLSolver::neg(b[i]), CDCLSolver::neg(b[j]));
            }
        }
        return;
    }
    // Sequential AtMost1 ladder: linear size 3k - 4 clauses
    const size_t k = b.size();
    std::vector<Lit> s(k - 1);
    for (size_t i = 0; i < k - 1; ++i) {
        s[i] = CDCLSolver::mk_lit(sat.new_var());
    }
    sat.add_clause(CDCLSolver::neg(b[0]), s[0]);
    for (size_t i = 1; i + 1 < k; ++i) {
        sat.add_clause(CDCLSolver::neg(b[i]), s[i]);
        sat.add_clause(CDCLSolver::neg(s[i - 1]), s[i]);
        sat.add_clause(CDCLSolver::neg(b[i]), CDCLSolver::neg(s[i - 1]));
    }
    sat.add_clause(CDCLSolver::neg(b[k - 1]), CDCLSolver::neg(s[k - 2]));
}

} // namespace

MaxSmtResult solve_maxsmt(
    BVContext& ctx,
    const std::vector<std::pair<BVNodeId, uint32_t>>& hard_constraints,
    const std::vector<SoftConstraint>& soft_constraints,
    uint32_t max_conflicts,
    uint64_t timeout_ms
) {
    MaxSmtResult out;
    auto t0 = std::chrono::steady_clock::now();
    auto remaining_ms = [&]() -> uint64_t {
        if (timeout_ms == 0) return 0;
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        if (elapsed >= static_cast<int64_t>(timeout_ms)) return 1;
        return timeout_ms - static_cast<uint64_t>(elapsed);
    };
    auto timed_out = [&]() -> bool {
        if (timeout_ms == 0) return false;
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        return elapsed >= static_cast<int64_t>(timeout_ms);
    };

    BitBlaster blaster(ctx);

    // Try propagating domain bounds across hard constraints; if consistent, keep narrowed intervals.
    bool bounds_ok = true;
    for (const auto& [hc, tag] : hard_constraints) {
        (void)tag;
        if (!blaster.propagate_conjunct_bounds(hc)) {
            bounds_ok = false;
            break;
        }
    }
    if (!bounds_ok) {
        // Reset intervals so tracked assumption literals can extract exact hard_unsat_core.
        for (size_t i = 0; i < ctx.nodes().size(); ++i) {
            blaster.local_iv[i] = ctx.interval(static_cast<BVNodeId>(i));
        }
        blaster.local_unsat = false;
    }

    // 1. Check hard constraints with tracked assumption literals.
    std::vector<Lit> hard_assumps;
    std::vector<Lit> hard_lits;
    std::unordered_map<Lit, uint32_t> hard_lit_to_tag;
    hard_assumps.reserve(hard_constraints.size());
    hard_lits.reserve(hard_constraints.size());

    for (const auto& [hc, tag] : hard_constraints) {
        Lit act = CDCLSolver::mk_lit(blaster.sat.new_var());
        Lit hl = make_nonzero_lit(blaster, hc);
        blaster.sat.add_clause(CDCLSolver::neg(act), hl);
        hard_assumps.push_back(act);
        hard_lits.push_back(hl);
        hard_lit_to_tag[act] = tag;
    }

    auto verify_hard = [&](const std::vector<uint64_t>& model) -> bool {
        for (const auto& [hc, tag] : hard_constraints) {
            (void)tag;
            if (ctx.eval_concrete(hc, model) == 0) return false;
        }
        return true;
    };

    SolveOutcome::Status hard_st = blaster.sat.solve_assuming(hard_assumps, max_conflicts, remaining_ms());
    out.conflicts += blaster.sat.last_conflicts();
    if (hard_st == SolveOutcome::Unsat) {
        out.status = SolveOutcome::Unsat;
        for (Lit cl : blaster.sat.unsat_core()) {
            auto it = hard_lit_to_tag.find(cl);
            if (it != hard_lit_to_tag.end()) out.hard_unsat_core.push_back(it->second);
        }
        return out;
    }
    if (hard_st != SolveOutcome::Sat) {
        out.status = SolveOutcome::Unknown;
        return out;
    }

    std::vector<uint64_t> best_model = blaster.extract_model();
    if (!verify_hard(best_model)) {
        out.status = SolveOutcome::Unknown;
        return out;
    }

    // Now lock hard constraints permanently as unit clauses.
    for (Lit hl : hard_lits) {
        if (!blaster.sat.add_clause(hl)) {
            out.status = SolveOutcome::Unsat;
            return out;
        }
    }
    for (Lit act : hard_assumps) {
        blaster.sat.add_clause(act);
    }

    auto compute_cost = [&](const std::vector<uint64_t>& model) -> uint64_t {
        uint64_t cost = 0;
        for (const auto& sc : soft_constraints) {
            if (sc.weight == 0) continue;
            if (ctx.eval_concrete(sc.cond, model) == 0) {
                cost += sc.weight;
            }
        }
        return cost;
    };

    auto finalize_result = [&](bool is_optimal) {
        out.status = SolveOutcome::Sat;
        out.optimal = is_optimal;
        out.model = std::move(best_model);
        out.total_cost = compute_cost(out.model);
        out.satisfied_tags.clear();
        out.violated_tags.clear();
        for (const auto& sc : soft_constraints) {
            if (ctx.eval_concrete(sc.cond, out.model) != 0) {
                out.satisfied_tags.push_back(sc.tag);
            } else {
                out.violated_tags.push_back(sc.tag);
            }
        }
    };

    uint64_t best_cost = compute_cost(best_model);
    if (best_cost == 0 || soft_constraints.empty()) {
        finalize_result(true);
        return out;
    }

    // 2. Stratified Fu-Malik MaxSMT loop
    struct ActiveClause {
        Lit lit = CDCLSolver::kLitUndef;
        uint64_t weight = 0;
    };
    std::vector<ActiveClause> pool;
    uint64_t max_w = 0;
    for (const auto& sc : soft_constraints) {
        if (sc.weight == 0) continue;
        Lit cl = make_nonzero_lit(blaster, sc.cond);
        Lit act = CDCLSolver::mk_lit(blaster.sat.new_var());
        blaster.sat.add_clause(CDCLSolver::neg(act), cl);
        pool.push_back({act, sc.weight});
        max_w = std::max(max_w, sc.weight);
    }

    uint64_t threshold = 1;
    while (threshold <= max_w / 2) threshold <<= 1;

    uint32_t total_conflict_budget = std::max<uint32_t>(max_conflicts, max_conflicts * 4u);
    uint64_t lower_bound = 0;

    while (true) {
        if (timed_out() || out.conflicts >= total_conflict_budget) {
            finalize_result(false);
            return out;
        }

        std::vector<Lit> active_assumps;
        std::unordered_map<Lit, size_t> lit_to_pool_idx;
        for (size_t i = 0; i < pool.size(); ++i) {
            if (pool[i].weight >= threshold && pool[i].weight > 0) {
                active_assumps.push_back(pool[i].lit);
                lit_to_pool_idx[pool[i].lit] = i;
            }
        }

        if (active_assumps.empty()) {
            if (threshold <= 1) {
                finalize_result(true);
                return out;
            }
            threshold >>= 1;
            continue;
        }

        uint32_t rem_conf = total_conflict_budget - out.conflicts;
        SolveOutcome::Status st = blaster.sat.solve_assuming(
            active_assumps, std::min(rem_conf, max_conflicts), remaining_ms());
        out.conflicts += blaster.sat.last_conflicts();

        if (st == SolveOutcome::Unknown) {
            finalize_result(false);
            return out;
        }

        if (st == SolveOutcome::Sat) {
            std::vector<uint64_t> m = blaster.extract_model();
            if (verify_hard(m)) {
                uint64_t c = compute_cost(m);
                if (c < best_cost) {
                    best_cost = c;
                    best_model = std::move(m);
                }
            }
            if (threshold <= 1 || best_cost <= lower_bound) {
                finalize_result(true);
                return out;
            }
            threshold >>= 1;
            continue;
        }

        // Unsat: refine using unsat core
        const auto& core = blaster.sat.unsat_core();
        if (core.empty()) {
            finalize_result(false);
            return out;
        }

        uint64_t min_w = UINT64_MAX;
        std::vector<size_t> core_indices;
        core_indices.reserve(core.size());
        for (Lit cl : core) {
            auto it = lit_to_pool_idx.find(cl);
            if (it != lit_to_pool_idx.end()) {
                core_indices.push_back(it->second);
                min_w = std::min(min_w, pool[it->second].weight);
            }
        }
        if (core_indices.empty() || min_w == 0 || min_w == UINT64_MAX) {
            finalize_result(false);
            return out;
        }

        lower_bound += min_w;

        if (core_indices.size() == 1) {
            size_t idx = core_indices[0];
            Lit dead = pool[idx].lit;
            blaster.sat.add_clause(CDCLSolver::neg(dead));
            pool[idx].weight -= min_w;
        } else {
            std::vector<Lit> b_vars;
            b_vars.reserve(core_indices.size());
            std::vector<Lit> new_act_lits;
            new_act_lits.reserve(core_indices.size());

            for (size_t idx : core_indices) {
                Lit orig_act = pool[idx].lit;
                pool[idx].weight -= min_w;
                Lit b = CDCLSolver::mk_lit(blaster.sat.new_var());
                Lit new_act = CDCLSolver::mk_lit(blaster.sat.new_var());
                blaster.sat.add_clause(CDCLSolver::neg(new_act), orig_act, b);
                b_vars.push_back(b);
                new_act_lits.push_back(new_act);
            }
            add_exactly_one(blaster.sat, b_vars);
            for (Lit na : new_act_lits) {
                pool.push_back({na, min_w});
            }
        }

        // Compact zero-weight entries from pool
        size_t wpos = 0;
        for (size_t i = 0; i < pool.size(); ++i) {
            if (pool[i].weight > 0) pool[wpos++] = pool[i];
        }
        pool.resize(wpos);

        if (best_cost <= lower_bound) {
            finalize_result(true);
            return out;
        }
    }
}

} // namespace brass::verify
