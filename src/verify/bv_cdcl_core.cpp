#include "bv_cdcl_solver.hpp"
#include <algorithm>
#include <chrono>

namespace brass::verify {

namespace {

void push_unique_u64(std::vector<uint64_t>& vec, uint64_t v) {
    if (v == 0) return;
    if (std::find(vec.begin(), vec.end(), v) == vec.end()) {
        vec.push_back(v);
    }
}

} // namespace

CDCLSolver::CDCLSolver(bool record_proof) {
    // var 0 = constant FALSE (mk_lit(0, true) is TRUE, mk_lit(0, false) is FALSE)
    new_var();
    assign(mk_lit(0, true), kReasonDecision);
    if (record_proof) {
        enable_proof_recording();
    }
}

void CDCLSolver::reset_to_root() {
    if (decision_level() > 0) {
        backtrack(0);
    }
}

uint32_t CDCLSolver::new_var() {
    reset_to_root();
    uint32_t v = static_cast<uint32_t>(assigns_.size());
    assigns_.push_back(-1);
    level_.push_back(0);
    reason_.push_back(kReasonDecision);
    trail_pos_.push_back(UINT32_MAX);
    seen_.push_back(0);
    activity_.push_back(0.0);
    phase_.push_back(false);
    xor_lhs_.push_back(kLitUndef);
    xor_rhs_.push_back(kLitUndef);
    watches_.emplace_back();
    watches_.emplace_back();
    heap_pos_.push_back(-1);
    if (record_proof_) {
        root_unit_proof_id_.push_back(0);
    }
    if (v > 0) heap_insert(v);
    return v;
}

uint32_t CDCLSolver::alloc_clause(
    std::span<const Lit> lits,
    bool learnt,
    uint32_t lbd,
    uint64_t proof_id
) {
    uint32_t cid = static_cast<uint32_t>(clauses_.size());
    ClauseHeader hdr;
    hdr.offset = static_cast<uint32_t>(arena_.size());
    hdr.size = static_cast<uint32_t>(lits.size());
    hdr.lbd = lbd;
    hdr.activity = learnt ? cla_inc_ : 0.0f;
    hdr.learnt = learnt ? 1u : 0u;
    hdr.deleted = 0u;
    hdr.proof_id = proof_id;
    arena_.insert(arena_.end(), lits.begin(), lits.end());
    clauses_.push_back(hdr);
    if (learnt) ++num_learnts_;
    return cid;
}

bool CDCLSolver::add_clause(std::vector<Lit> lits) {
    if (!ok_) return false;
    reset_to_root();

    const size_t raw_size = lits.size();
    uint64_t orig_pid = 0;
    if (record_proof_) {
        orig_pid = next_proof_id_++;
        SatClause sc;
        sc.id = orig_pid;
        sc.lits.reserve(lits.size());
        for (Lit l : lits) sc.lits.push_back(to_dimacs_lit(l));
        proof_.original_clauses.push_back(std::move(sc));
    }

    std::vector<uint64_t> dropped_l0_hints;
    size_t j = 0;
    for (size_t i = 0; i < lits.size(); ++i) {
        int8_t val = value_lit(lits[i]);
        if (val == 1) return true;
        if (val == 0) {
            if (record_proof_) {
                push_unique_u64(dropped_l0_hints, root_unit_proof_id_[var(lits[i])]);
            }
            continue;
        }
        lits[j++] = lits[i];
    }
    lits.resize(j);

    std::sort(lits.begin(), lits.end());
    j = 0;
    for (size_t i = 0; i < lits.size(); ++i) {
        if (i > 0 && lits[i] == neg(lits[i - 1])) return true;
        if (i == 0 || lits[i] != lits[i - 1]) lits[j++] = lits[i];
    }
    lits.resize(j);

    const bool simplified = (!dropped_l0_hints.empty()) || (lits.size() != raw_size);

    if (lits.empty()) {
        if (record_proof_ && !proof_has_empty_) {
            dropped_l0_hints.push_back(orig_pid);
            emit_proof_add(std::span<const Lit>{}, std::move(dropped_l0_hints));
            proof_has_empty_ = true;
        }
        ok_ = false;
        return false;
    }
    if (lits.size() == 1) {
        uint64_t unit_pid = orig_pid;
        if (record_proof_ && simplified) {
            dropped_l0_hints.push_back(orig_pid);
            unit_pid = emit_proof_add(lits, std::move(dropped_l0_hints));
        }
        int8_t v = value_lit(lits[0]);
        if (v == 0) {
            if (record_proof_ && !proof_has_empty_) {
                emit_proof_add(std::span<const Lit>{}, {root_unit_proof_id_[var(lits[0])], unit_pid});
                proof_has_empty_ = true;
            }
            ok_ = false;
            return false;
        }
        if (v < 0) {
            if (record_proof_) {
                root_unit_proof_id_[var(lits[0])] = unit_pid;
            }
            assign(lits[0], kReasonDecision);
            uint32_t confl = propagate();
            if (confl != UINT32_MAX) {
                if (record_proof_) record_level0_conflict_proof(confl);
                ok_ = false;
                return false;
            }
        }
        return true;
    }
    uint64_t clause_pid = orig_pid;
    if (record_proof_ && simplified) {
        dropped_l0_hints.push_back(orig_pid);
        clause_pid = emit_proof_add(lits, std::move(dropped_l0_hints));
    }
    Lit l0 = lits[0];
    Lit l1 = lits[1];
    uint32_t cid = alloc_clause(lits, false, 0, clause_pid);
    watches_[neg(l0)].push_back({cid, l1});
    watches_[neg(l1)].push_back({cid, l0});
    return true;
}

CDCLSolver::Lit CDCLSolver::mk_and(Lit a, Lit b) {
    if (a == false_lit() || b == false_lit()) return false_lit();
    if (a == true_lit()) return b;
    if (b == true_lit()) return a;
    if (a == b) return a;
    if (a == neg(b)) return false_lit();
    if (a > b) std::swap(a, b);
    uint64_t key = (1ULL << 62) | (static_cast<uint64_t>(a) << 30) | static_cast<uint64_t>(b);
    auto it = gate_cache_.find(key);
    if (it != gate_cache_.end()) return it->second;
    Lit out = mk_lit(new_var());
    gate_cache_[key] = out;
    add_clause(neg(a), neg(b), out);
    add_clause(a, neg(out));
    add_clause(b, neg(out));
    return out;
}

CDCLSolver::Lit CDCLSolver::mk_xor(Lit a, Lit b) {
    if (a == false_lit()) return b;
    if (b == false_lit()) return a;
    if (a == true_lit()) return neg(b);
    if (b == true_lit()) return neg(a);
    if (a == b) return false_lit();
    if (a == neg(b)) return true_lit();
    bool neg_out = sign(a) ^ sign(b);
    Lit ua = mk_lit(var(a), false);
    Lit ub = mk_lit(var(b), false);
    uint32_t va = var(ua), vb = var(ub);
    if (xor_lhs_[va] != kLitUndef) {
        if (xor_lhs_[va] == ub) return neg_out ? neg(xor_rhs_[va]) : xor_rhs_[va];
        if (xor_rhs_[va] == ub) return neg_out ? neg(xor_lhs_[va]) : xor_lhs_[va];
    }
    if (xor_lhs_[vb] != kLitUndef) {
        if (xor_lhs_[vb] == ua) return neg_out ? neg(xor_rhs_[vb]) : xor_rhs_[vb];
        if (xor_rhs_[vb] == ua) return neg_out ? neg(xor_lhs_[vb]) : xor_lhs_[vb];
    }
    if (ua > ub) std::swap(ua, ub);
    uint64_t key = (2ULL << 62) | (static_cast<uint64_t>(ua) << 30) | static_cast<uint64_t>(ub);
    auto it = gate_cache_.find(key);
    if (it != gate_cache_.end()) return neg_out ? neg(it->second) : it->second;
    uint32_t vout = new_var();
    Lit out = mk_lit(vout, false);
    xor_lhs_[vout] = ua;
    xor_rhs_[vout] = ub;
    gate_cache_[key] = out;
    add_clause(neg(ua), neg(ub), neg(out));
    add_clause(ua, ub, neg(out));
    add_clause(ua, neg(ub), out);
    add_clause(neg(ua), ub, out);
    return neg_out ? neg(out) : out;
}

CDCLSolver::Lit CDCLSolver::mk_ite(Lit c, Lit t, Lit f) {
    if (c == true_lit()) return t;
    if (c == false_lit()) return f;
    if (t == f) return t;
    if (t == true_lit() && f == false_lit()) return c;
    if (t == false_lit() && f == true_lit()) return neg(c);
    if (t == true_lit()) return mk_or(c, f);
    if (f == false_lit()) return mk_and(c, t);
    if (t == false_lit()) return mk_and(neg(c), f);
    if (f == true_lit()) return mk_or(neg(c), t);
    if (sign(c)) {
        c = neg(c);
        std::swap(t, f);
    }
    IteKey key{c, t, f};
    auto it = ite_cache_.find(key);
    if (it != ite_cache_.end()) return it->second;
    Lit out = mk_lit(new_var());
    ite_cache_[key] = out;
    add_clause(neg(c), neg(t), out);
    add_clause(neg(c), t, neg(out));
    add_clause(c, neg(f), out);
    add_clause(c, f, neg(out));
    return out;
}

SolveOutcome::Status CDCLSolver::solve_assuming(
    std::span<const Lit> assumptions,
    uint32_t max_conflicts,
    uint64_t timeout_ms
) {
    props_ = 0;
    last_conflicts_ = 0;
    conflict_core_.clear();
    last_core_proof_id_ = 0;
    last_core_direct_contradiction_ = false;
    if (!ok_) return SolveOutcome::Unsat;
    backtrack(0);
    {
        uint32_t confl = propagate();
        if (confl != UINT32_MAX) {
            if (record_proof_) record_level0_conflict_proof(confl);
            ok_ = false;
            return SolveOutcome::Unsat;
        }
    }

    const uint64_t max_props = std::max<uint64_t>(
        500000ULL, static_cast<uint64_t>(max_conflicts) * 2000ULL);
    const bool has_deadline = timeout_ms > 0;
    const auto deadline = has_deadline
        ? (std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms))
        : std::chrono::steady_clock::time_point{};

    uint32_t conflicts = 0;
    uint32_t conflicts_since_restart = 0;
    uint32_t restart_idx = 0;
    auto luby = [](uint32_t idx) noexcept -> uint32_t {
        uint32_t size = 1, seq = 0;
        while (size < idx + 1) {
            ++seq;
            size = 2 * size + 1;
        }
        while (size - 1 != idx) {
            size = (size - 1) >> 1;
            --seq;
            idx %= size;
        }
        return 1u << seq;
    };
    uint32_t next_restart = 64u * luby(0);
    std::vector<Lit> learnt;
    std::vector<uint64_t> learnt_hints;
    const uint32_t assump_count = static_cast<uint32_t>(assumptions.size());

    while (true) {
        uint32_t confl = propagate();
        if (confl != UINT32_MAX) {
            ++conflicts;
            ++conflicts_since_restart;
            if (decision_level() == 0) {
                if (record_proof_) record_level0_conflict_proof(confl);
                ok_ = false;
                last_conflicts_ = conflicts;
                return SolveOutcome::Unsat;
            }
            uint32_t bt_level = 0;
            uint32_t lbd = 0;
            learnt.clear();
            learnt_hints.clear();
            analyze(confl, learnt, bt_level, lbd, record_proof_ ? &learnt_hints : nullptr);
            uint64_t learnt_pid = 0;
            if (record_proof_) {
                learnt_pid = emit_proof_add(learnt, std::move(learnt_hints));
            }
            backtrack(bt_level);

            if (learnt.size() == 1) {
                if (record_proof_) {
                    root_unit_proof_id_[var(learnt[0])] = learnt_pid;
                }
                assign(learnt[0], kReasonDecision);
            } else {
                Lit l0 = learnt[0];
                Lit l1 = learnt[1];
                uint32_t cid = alloc_clause(learnt, true, lbd, learnt_pid);
                watches_[neg(l0)].push_back({cid, l1});
                watches_[neg(l1)].push_back({cid, l0});
                assign(l0, cid);
            }

            var_inc_ *= 1.05;
            if (var_inc_ > 1e100) {
                for (double& a : activity_) a *= 1e-100;
                var_inc_ *= 1e-100;
            }
            cla_inc_ *= 1.001f;
            if (cla_inc_ > 1e20f) {
                for (auto& hdr : clauses_) {
                    if (hdr.learnt && !hdr.deleted) hdr.activity *= 1e-20f;
                }
                cla_inc_ *= 1e-20f;
            }

            if (conflicts >= max_conflicts || props_ >= max_props) {
                last_conflicts_ = conflicts;
                backtrack(0);
                return SolveOutcome::Unknown;
            }
            if (has_deadline && (conflicts & 255u) == 0 &&
                std::chrono::steady_clock::now() >= deadline) {
                last_conflicts_ = conflicts;
                backtrack(0);
                return SolveOutcome::Unknown;
            }
            if (conflicts_since_restart >= next_restart && decision_level() > assump_count) {
                backtrack(std::min(decision_level(), assump_count));
                conflicts_since_restart = 0;
                ++restart_idx;
                next_restart = 64u * luby(restart_idx);
                if (num_learnts_ >= max_learnts_) {
                    reduce_db();
                    max_learnts_ = static_cast<uint32_t>(static_cast<double>(max_learnts_) * 1.1) + 256u;
                }
            }
        } else {
            if (props_ >= max_props) {
                last_conflicts_ = conflicts;
                backtrack(0);
                return SolveOutcome::Unknown;
            }
            if (has_deadline && (props_ & 65535ULL) == 0 &&
                std::chrono::steady_clock::now() >= deadline) {
                last_conflicts_ = conflicts;
                backtrack(0);
                return SolveOutcome::Unknown;
            }

            bool pushed_assump = false;
            while (decision_level() < assump_count) {
                Lit next = assumptions[decision_level()];
                int8_t nv = value_lit(next);
                if (nv == 0) {
                    analyze_final(next, conflict_core_);
                    last_conflicts_ = conflicts;
                    backtrack(0);
                    return SolveOutcome::Unsat;
                }
                trail_lim_.push_back(static_cast<uint32_t>(trail_.size()));
                if (nv < 0) {
                    assign(next, kReasonDecision);
                    pushed_assump = true;
                    break;
                }
            }
            if (pushed_assump) continue;

            uint32_t next_v = pick_branch_var();
            if (next_v == UINT32_MAX) {
                last_conflicts_ = conflicts;
                return SolveOutcome::Sat;
            }
            trail_lim_.push_back(static_cast<uint32_t>(trail_.size()));
            assign(mk_lit(next_v, !phase_[next_v]), kReasonDecision);
        }
    }
}

void CDCLSolver::assign(Lit l, uint32_t reason_cid) {
    uint32_t v = var(l);
    assigns_[v] = sign(l) ? 0 : 1;
    phase_[v] = (assigns_[v] == 1);
    level_[v] = decision_level();
    reason_[v] = reason_cid;
    trail_pos_[v] = static_cast<uint32_t>(trail_.size());
    trail_.push_back(l);
}

void CDCLSolver::backtrack(uint32_t lvl) {
    if (decision_level() <= lvl) return;
    uint32_t target = trail_lim_[lvl];
    for (size_t i = trail_.size(); i > target; --i) {
        uint32_t v = var(trail_[i - 1]);
        assigns_[v] = -1;
        trail_pos_[v] = UINT32_MAX;
        heap_insert(v);
    }
    trail_.resize(target);
    trail_lim_.resize(lvl);
    qhead_ = target;
}

uint32_t CDCLSolver::propagate() {
    while (qhead_ < trail_.size()) {
        ++props_;
        Lit p = trail_[qhead_++];
        auto& ws = watches_[p];
        size_t i = 0;
        size_t j = 0;
        uint32_t confl = UINT32_MAX;
        const Lit false_l = neg(p);

        while (i < ws.size()) {
            Watch w = ws[i++];
            ClauseHeader& hdr = clauses_[w.cid];
            if (hdr.deleted) continue;
            if (value_lit(w.blocker) == 1) {
                ws[j++] = w;
                continue;
            }
            Lit* c = arena_.data() + hdr.offset;
            const uint32_t sz = hdr.size;
            if (c[0] == false_l) {
                std::swap(c[0], c[1]);
            }
            if (c[1] != false_l) {
                ws[j++] = w;
                continue;
            }
            Lit first = c[0];
            int8_t val_first = value_lit(first);
            if (val_first == 1) {
                ws[j++] = Watch{w.cid, first};
                continue;
            }
            bool found_watch = false;
            for (uint32_t k = 2; k < sz; ++k) {
                if (value_lit(c[k]) != 0) {
                    std::swap(c[1], c[k]);
                    watches_[neg(c[1])].push_back(Watch{w.cid, first});
                    found_watch = true;
                    break;
                }
            }
            if (found_watch) continue;

            ws[j++] = Watch{w.cid, first};
            if (val_first == 0) {
                confl = w.cid;
                qhead_ = static_cast<uint32_t>(trail_.size());
                while (i < ws.size()) ws[j++] = ws[i++];
            } else {
                if (record_proof_ && decision_level() == 0) {
                    record_level0_unit_proof(first, w.cid);
                }
                assign(first, w.cid);
            }
        }
        ws.resize(j);
        if (confl != UINT32_MAX) return confl;
    }
    return UINT32_MAX;
}

bool CDCLSolver::lit_redundant(
    Lit p,
    uint64_t abstract_levels,
    std::vector<uint32_t>* out_reason_vars
) {
    analyze_stack_.clear();
    analyze_stack_.push_back(var(p));
    const size_t top = analyze_to_clear_.size();
    std::vector<uint32_t> local_vars;
    while (!analyze_stack_.empty()) {
        uint32_t v = analyze_stack_.back();
        analyze_stack_.pop_back();
        uint32_t r_cid = reason_[v];
        if (r_cid == kReasonDecision) {
            for (size_t k = top; k < analyze_to_clear_.size(); ++k) {
                seen_[analyze_to_clear_[k]] = 0;
            }
            analyze_to_clear_.resize(top);
            return false;
        }
        if (out_reason_vars) {
            local_vars.push_back(v);
        }
        const ClauseHeader& hdr = clauses_[r_cid];
        const Lit* c = arena_.data() + hdr.offset;
        for (uint32_t i = 1; i < hdr.size; ++i) {
            Lit q = c[i];
            uint32_t qv = var(q);
            if (seen_[qv] == 0 && level_[qv] > 0) {
                uint64_t lvl_bit = 1ULL << (level_[qv] & 63u);
                if (reason_[qv] != kReasonDecision && (abstract_levels & lvl_bit) != 0) {
                    seen_[qv] = 1;
                    analyze_stack_.push_back(qv);
                    analyze_to_clear_.push_back(qv);
                } else {
                    for (size_t k = top; k < analyze_to_clear_.size(); ++k) {
                        seen_[analyze_to_clear_[k]] = 0;
                    }
                    analyze_to_clear_.resize(top);
                    return false;
                }
            }
        }
    }
    if (out_reason_vars) {
        out_reason_vars->insert(out_reason_vars->end(), local_vars.begin(), local_vars.end());
    }
    return true;
}

uint32_t CDCLSolver::compute_lbd(std::span<const Lit> lits) {
    ++lbd_stamp_;
    if (lbd_stamp_ == 0) {
        std::fill(lbd_mark_.begin(), lbd_mark_.end(), 0u);
        lbd_stamp_ = 1;
    }
    if (lbd_mark_.size() <= decision_level()) {
        lbd_mark_.resize(static_cast<size_t>(decision_level()) + 1u, 0u);
    }
    uint32_t lbd = 0;
    for (Lit l : lits) {
        uint32_t lvl = level_[var(l)];
        if (lvl > 0 && lbd_mark_[lvl] != lbd_stamp_) {
            lbd_mark_[lvl] = lbd_stamp_;
            ++lbd;
        }
    }
    return lbd;
}

void CDCLSolver::analyze(
    uint32_t confl_cid,
    std::vector<Lit>& out_learnt,
    uint32_t& out_btlevel,
    uint32_t& out_lbd,
    std::vector<uint64_t>* out_hints
) {
    int path_c = 0;
    Lit p = kLitUndef;
    out_learnt.push_back(kLitUndef);
    size_t index = trail_.size();
    const uint32_t cur_lvl = decision_level();

    std::vector<uint32_t> resolved_vars;

    uint32_t cid = confl_cid;
    do {
        ClauseHeader& hdr = clauses_[cid];
        if (hdr.learnt) hdr.activity += cla_inc_;
        const Lit* c = arena_.data() + hdr.offset;
        for (uint32_t j = (p == kLitUndef ? 0u : 1u); j < hdr.size; ++j) {
            Lit q = c[j];
            uint32_t v = var(q);
            if (!seen_[v] && level_[v] > 0) {
                bump_var_activity(v);
                seen_[v] = 1;
                if (level_[v] >= cur_lvl) {
                    ++path_c;
                } else {
                    out_learnt.push_back(q);
                }
            }
        }
        while (!seen_[var(trail_[--index])]) {}
        p = trail_[index];
        cid = reason_[var(p)];
        seen_[var(p)] = 0;
        --path_c;
        if (out_hints && path_c > 0) {
            resolved_vars.push_back(var(p));
        }
    } while (path_c > 0);

    out_learnt[0] = neg(p);

    // Learned-clause minimization (recursive self-subsumption)
    analyze_to_clear_.clear();
    for (size_t i = 1; i < out_learnt.size(); ++i) {
        analyze_to_clear_.push_back(var(out_learnt[i]));
    }
    uint64_t abstract_levels = 0;
    for (size_t i = 1; i < out_learnt.size(); ++i) {
        abstract_levels |= 1ULL << (level_[var(out_learnt[i])] & 63u);
    }
    size_t keep = 1;
    for (size_t i = 1; i < out_learnt.size(); ++i) {
        Lit q = out_learnt[i];
        if (reason_[var(q)] == kReasonDecision ||
            !lit_redundant(q, abstract_levels, out_hints ? &resolved_vars : nullptr)) {
            out_learnt[keep++] = q;
        }
    }
    out_learnt.resize(keep);

    for (uint32_t v : analyze_to_clear_) seen_[v] = 0;
    analyze_to_clear_.clear();

    if (out_hints) {
        // Order all resolved reason clauses by ascending trail position so every
        // hint is strictly unit under the negation of out_learnt, ending in confl_cid.
        std::sort(resolved_vars.begin(), resolved_vars.end(), [&](uint32_t a, uint32_t b) {
            return trail_pos_[a] < trail_pos_[b];
        });
        resolved_vars.erase(std::unique(resolved_vars.begin(), resolved_vars.end()), resolved_vars.end());

        std::vector<uint64_t> l0_hints;
        auto collect_l0 = [&](uint32_t clause_id, uint32_t start_idx) {
            const ClauseHeader& ch = clauses_[clause_id];
            const Lit* cl = arena_.data() + ch.offset;
            for (uint32_t k = start_idx; k < ch.size; ++k) {
                uint32_t lv = var(cl[k]);
                if (level_[lv] == 0) {
                    push_unique_u64(l0_hints, root_unit_proof_id_[lv]);
                }
            }
        };
        collect_l0(confl_cid, 0u);
        for (uint32_t rv : resolved_vars) {
            collect_l0(reason_[rv], 1u);
        }

        out_hints->reserve(l0_hints.size() + resolved_vars.size() + 1u);
        out_hints->insert(out_hints->end(), l0_hints.begin(), l0_hints.end());
        for (uint32_t rv : resolved_vars) {
            out_hints->push_back(clauses_[reason_[rv]].proof_id);
        }
        out_hints->push_back(clauses_[confl_cid].proof_id);
    }

    out_lbd = compute_lbd(out_learnt);

    if (out_learnt.size() == 1) {
        out_btlevel = 0;
    } else {
        size_t max_i = 1;
        for (size_t i = 2; i < out_learnt.size(); ++i) {
            if (level_[var(out_learnt[i])] > level_[var(out_learnt[max_i])]) {
                max_i = i;
            }
        }
        std::swap(out_learnt[1], out_learnt[max_i]);
        out_btlevel = level_[var(out_learnt[1])];
    }
}

void CDCLSolver::analyze_final(Lit p, std::vector<Lit>& out_conflict) {
    out_conflict.clear();
    out_conflict.push_back(p);
    last_core_proof_id_ = 0;
    last_core_direct_contradiction_ = false;
    if (level_[var(p)] == 0) {
        if (record_proof_) {
            last_core_proof_id_ = root_unit_proof_id_[var(p)];
        }
        return;
    }
    if (trail_lim_.empty()) return;

    std::vector<uint32_t> resolved_vars;
    seen_[var(p)] = 1;
    const size_t lim0 = trail_lim_[0];
    for (size_t i = trail_.size(); i > lim0; --i) {
        Lit x = trail_[i - 1];
        uint32_t vx = var(x);
        if (seen_[vx]) {
            seen_[vx] = 0;
            uint32_t r_cid = reason_[vx];
            if (r_cid == kReasonDecision) {
                if (x == neg(p)) {
                    last_core_direct_contradiction_ = true;
                }
                out_conflict.push_back(x);
            } else {
                if (record_proof_) {
                    resolved_vars.push_back(vx);
                }
                const ClauseHeader& hdr = clauses_[r_cid];
                const Lit* c = arena_.data() + hdr.offset;
                for (uint32_t j = 1; j < hdr.size; ++j) {
                    uint32_t qv = var(c[j]);
                    if (level_[qv] > 0) seen_[qv] = 1;
                }
            }
        }
    }
    seen_[var(p)] = 0;

    if (record_proof_ && !last_core_direct_contradiction_ && !resolved_vars.empty()) {
        std::sort(resolved_vars.begin(), resolved_vars.end(), [&](uint32_t a, uint32_t b) {
            return trail_pos_[a] < trail_pos_[b];
        });
        resolved_vars.erase(std::unique(resolved_vars.begin(), resolved_vars.end()), resolved_vars.end());

        std::vector<uint64_t> hints;
        for (uint32_t rv : resolved_vars) {
            const ClauseHeader& hdr = clauses_[reason_[rv]];
            const Lit* c = arena_.data() + hdr.offset;
            for (uint32_t j = 1; j < hdr.size; ++j) {
                uint32_t qv = var(c[j]);
                if (level_[qv] == 0) {
                    push_unique_u64(hints, root_unit_proof_id_[qv]);
                }
            }
        }
        for (uint32_t rv : resolved_vars) {
            hints.push_back(clauses_[reason_[rv]].proof_id);
        }

        std::vector<Lit> core_clause;
        core_clause.reserve(out_conflict.size());
        for (Lit a : out_conflict) {
            Lit nl = neg(a);
            if (std::find(core_clause.begin(), core_clause.end(), nl) == core_clause.end()) {
                core_clause.push_back(nl);
            }
        }
        last_core_proof_id_ = emit_proof_add(core_clause, std::move(hints));
    }
}

void CDCLSolver::reduce_db() {
    std::vector<uint32_t> candidates;
    candidates.reserve(num_learnts_);
    for (uint32_t cid = 0; cid < static_cast<uint32_t>(clauses_.size()); ++cid) {
        const ClauseHeader& hdr = clauses_[cid];
        if (!hdr.learnt || hdr.deleted) continue;
        if (hdr.lbd <= 2 || hdr.size <= 2) continue;
        Lit l0 = arena_[hdr.offset];
        uint32_t v0 = var(l0);
        if (assigns_[v0] >= 0 && value_lit(l0) == 1 && reason_[v0] == cid) continue;
        candidates.push_back(cid);
    }
    if (candidates.size() < 64) return;

    std::sort(candidates.begin(), candidates.end(), [&](uint32_t a, uint32_t b) {
        if (clauses_[a].lbd != clauses_[b].lbd) return clauses_[a].lbd > clauses_[b].lbd;
        return clauses_[a].activity < clauses_[b].activity;
    });

    const size_t remove_cnt = candidates.size() / 2;
    std::vector<uint64_t> deleted_pids;
    if (record_proof_) deleted_pids.reserve(remove_cnt);
    for (size_t i = 0; i < remove_cnt; ++i) {
        ClauseHeader& hdr = clauses_[candidates[i]];
        hdr.deleted = 1u;
        if (record_proof_ && hdr.proof_id != 0) {
            deleted_pids.push_back(hdr.proof_id);
        }
        if (num_learnts_ > 0) --num_learnts_;
        dead_arena_lits_ += hdr.size;
    }
    if (record_proof_ && !deleted_pids.empty()) {
        emit_proof_delete(std::move(deleted_pids));
    }

    for (auto& ws : watches_) {
        size_t j = 0;
        for (size_t i = 0; i < ws.size(); ++i) {
            if (!clauses_[ws[i].cid].deleted) ws[j++] = ws[i];
        }
        ws.resize(j);
    }

    if (dead_arena_lits_ > arena_.size() / 2) {
        compact_arena();
    }
}

void CDCLSolver::compact_arena() {
    std::vector<Lit> new_arena;
    new_arena.reserve(arena_.size() - dead_arena_lits_);
    for (auto& hdr : clauses_) {
        if (hdr.deleted) continue;
        uint32_t new_off = static_cast<uint32_t>(new_arena.size());
        new_arena.insert(new_arena.end(),
                         arena_.begin() + static_cast<ptrdiff_t>(hdr.offset),
                         arena_.begin() + static_cast<ptrdiff_t>(hdr.offset + hdr.size));
        hdr.offset = new_off;
    }
    arena_ = std::move(new_arena);
    dead_arena_lits_ = 0;
}

void CDCLSolver::heap_swap(size_t i, size_t j) noexcept {
    uint32_t a = heap_[i];
    uint32_t b = heap_[j];
    heap_[i] = b;
    heap_[j] = a;
    heap_pos_[b] = static_cast<int32_t>(i);
    heap_pos_[a] = static_cast<int32_t>(j);
}

void CDCLSolver::heap_sift_up(size_t i) noexcept {
    while (i > 0) {
        size_t p = (i - 1) >> 1;
        if (activity_[heap_[p]] < activity_[heap_[i]]) {
            heap_swap(i, p);
            i = p;
        } else {
            break;
        }
    }
}

void CDCLSolver::heap_sift_down(size_t i) noexcept {
    const size_t n = heap_.size();
    while (true) {
        size_t l = (i << 1) + 1;
        if (l >= n) break;
        size_t r = l + 1;
        size_t c = (r < n && activity_[heap_[l]] < activity_[heap_[r]]) ? r : l;
        if (activity_[heap_[i]] < activity_[heap_[c]]) {
            heap_swap(i, c);
            i = c;
        } else {
            break;
        }
    }
}

void CDCLSolver::heap_insert(uint32_t v) {
    if (v == 0 || v >= heap_pos_.size() || heap_pos_[v] >= 0) return;
    size_t i = heap_.size();
    heap_.push_back(v);
    heap_pos_[v] = static_cast<int32_t>(i);
    heap_sift_up(i);
}

void CDCLSolver::bump_var_activity(uint32_t v) noexcept {
    activity_[v] += var_inc_;
    if (activity_[v] > 1e100) {
        for (double& a : activity_) a *= 1e-100;
        var_inc_ *= 1e-100;
    }
    if (v < heap_pos_.size() && heap_pos_[v] >= 0) {
        heap_sift_up(static_cast<size_t>(heap_pos_[v]));
    }
}

uint32_t CDCLSolver::pick_branch_var() noexcept {
    while (!heap_.empty()) {
        uint32_t best = heap_[0];
        uint32_t last = heap_.back();
        heap_.pop_back();
        heap_pos_[best] = -1;
        if (!heap_.empty()) {
            heap_[0] = last;
            heap_pos_[last] = 0;
            heap_sift_down(0);
        }
        if (assigns_[best] < 0) return best;
    }
    return UINT32_MAX;
}

} // namespace brass::verify
