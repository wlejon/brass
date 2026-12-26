#include <brass/verify/sat_proof.hpp>

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace brass::verify {

namespace {

constexpr uint32_t kMaxSatProofVars = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());

inline uint32_t lit_var(int32_t lit) noexcept {
    return static_cast<uint32_t>(lit < 0 ? -static_cast<int64_t>(lit) : static_cast<int64_t>(lit));
}

inline int8_t eval_lit(int32_t lit, const std::vector<int8_t>& assigns) noexcept {
    const uint32_t v = lit_var(lit);
    const int8_t a = assigns[v];
    if (a == 0) return 0;
    return (lit > 0) ? a : static_cast<int8_t>(-a);
}

inline void assign_lit(
    int32_t lit,
    std::vector<int8_t>& assigns,
    std::vector<uint32_t>& touched
) {
    const uint32_t v = lit_var(lit);
    if (assigns[v] == 0) {
        touched.push_back(v);
    }
    assigns[v] = (lit > 0) ? static_cast<int8_t>(1) : static_cast<int8_t>(-1);
}

inline void rollback_assigns(
    std::vector<int8_t>& assigns,
    std::vector<uint32_t>& touched
) noexcept {
    for (uint32_t v : touched) {
        assigns[v] = 0;
    }
    touched.clear();
}

bool validate_clause_lits(
    const std::vector<int32_t>& lits,
    uint32_t num_vars,
    std::string& err
) {
    for (int32_t l : lits) {
        if (l == 0) {
            err = "clause contains literal 0";
            return false;
        }
        if (l == std::numeric_limits<int32_t>::min()) {
            err = "clause contains invalid INT32_MIN literal";
            return false;
        }
        const uint32_t v = lit_var(l);
        if (v == 0 || v > num_vars) {
            err = "clause literal variable " + std::to_string(v) +
                  " exceeds num_vars (" + std::to_string(num_vars) + ")";
            return false;
        }
    }
    return true;
}

bool load_initial_clauses(
    const SatProof& proof,
    std::unordered_map<uint64_t, const std::vector<int32_t>*>& active,
    std::unordered_set<uint64_t>& all_used_ids,
    SatProofCheckResult& res
) {
    if (proof.num_vars > kMaxSatProofVars) {
        res.diagnostic = "num_vars exceeds INT32_MAX";
        return false;
    }

    auto register_clause = [&](const SatClause& c, bool require_unit) -> bool {
        if (c.id == 0) {
            res.diagnostic = "initial clause has invalid id 0";
            return false;
        }
        if (!all_used_ids.insert(c.id).second) {
            res.failing_clause_id = c.id;
            res.diagnostic = "duplicate initial clause id " + std::to_string(c.id);
            return false;
        }
        if (require_unit && c.lits.size() != 1) {
            res.failing_clause_id = c.id;
            res.diagnostic = "assumption clause " + std::to_string(c.id) + " must be unit";
            return false;
        }
        std::string err;
        if (!validate_clause_lits(c.lits, proof.num_vars, err)) {
            res.failing_clause_id = c.id;
            res.diagnostic = "initial clause " + std::to_string(c.id) + ": " + err;
            return false;
        }
        active.emplace(c.id, &c.lits);
        return true;
    };

    for (const SatClause& c : proof.original_clauses) {
        if (!register_clause(c, false)) return false;
    }
    for (const SatClause& c : proof.assumption_clauses) {
        if (!register_clause(c, true)) return false;
    }
    return true;
}

uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

class ProofHash128 {
public:
    void mix(uint64_t v) noexcept {
        lo_ ^= splitmix64(v);
        lo_ *= 0x9E3779B97F4A7C15ULL;
        hi_ ^= splitmix64(v ^ 0xBF58476D1CE4E5B9ULL);
        hi_ = (hi_ << 27) | (hi_ >> 37);
        hi_ *= 0x94D049BB133111EBULL;
    }

    std::pair<uint64_t, uint64_t> finish() const noexcept {
        return {splitmix64(lo_ ^ hi_), splitmix64(hi_ ^ (lo_ + 0x517CC1B727220A95ULL))};
    }

private:
    uint64_t lo_ = 0xCBF29CE484222325ULL;
    uint64_t hi_ = 0x100000001B3ULL;
};

} // namespace

SatProofCheckResult verify_lrat_proof(const SatProof& proof) {
    SatProofCheckResult res;
    if (proof.steps.empty()) {
        res.diagnostic = "proof has no steps";
        return res;
    }

    std::unordered_map<uint64_t, const std::vector<int32_t>*> active;
    std::unordered_set<uint64_t> all_used_ids;
    active.reserve(proof.original_clauses.size() + proof.assumption_clauses.size() + proof.steps.size());
    all_used_ids.reserve(proof.original_clauses.size() + proof.assumption_clauses.size() + proof.steps.size());

    if (!load_initial_clauses(proof, active, all_used_ids, res)) {
        return res;
    }

    // assigns[v]: 0 = unassigned, +1 = true, -1 = false.
    std::vector<int8_t> assigns(static_cast<size_t>(proof.num_vars) + 1u, 0);
    std::vector<uint32_t> touched;
    touched.reserve(64);

    bool derived_empty = false;

    for (size_t si = 0; si < proof.steps.size(); ++si) {
        const SatProofStep& step = proof.steps[si];
        res.failing_step_index = si;
        res.failing_clause_id = step.id;

        if (derived_empty) {
            res.diagnostic = "unexpected step " + std::to_string(si) +
                             " after empty clause was already derived";
            return res;
        }

        if (step.kind == SatProofStep::Kind::Delete) {
            if (step.hints.empty()) {
                res.diagnostic = "delete step " + std::to_string(si) + " has no clause ids";
                return res;
            }
            for (uint64_t del_id : step.hints) {
                auto it = active.find(del_id);
                if (it == active.end()) {
                    res.failing_clause_id = del_id;
                    res.diagnostic = "delete step " + std::to_string(si) +
                                     " references unknown or already-deleted clause id " +
                                     std::to_string(del_id);
                    return res;
                }
                active.erase(it);
            }
            ++res.steps_checked;
            continue;
        }

        if (step.kind != SatProofStep::Kind::Add) {
            res.diagnostic = "step " + std::to_string(si) + " has invalid step kind";
            return res;
        }

        if (step.id == 0) {
            res.diagnostic = "add step " + std::to_string(si) + " has invalid clause id 0";
            return res;
        }
        if (!all_used_ids.insert(step.id).second) {
            res.diagnostic = "add step " + std::to_string(si) +
                             " reuses clause id " + std::to_string(step.id);
            return res;
        }
        std::string err;
        if (!validate_clause_lits(step.lits, proof.num_vars, err)) {
            res.diagnostic = "add step " + std::to_string(si) + ": " + err;
            return res;
        }
        if (step.hints.empty()) {
            res.diagnostic = "add step " + std::to_string(si) + " (clause " +
                             std::to_string(step.id) + ") has no LRAT hints";
            return res;
        }

        // Assume the negation of every literal in the derived clause C.
        // Reject duplicates and tautologies (l and -l in C).
        bool bad_clause = false;
        for (int32_t l : step.lits) {
            const int8_t cur = eval_lit(l, assigns);
            if (cur == -1) {
                bad_clause = true;
                res.diagnostic = "add step " + std::to_string(si) +
                                 " contains duplicate literal " + std::to_string(l);
                break;
            }
            if (cur == 1) {
                bad_clause = true;
                res.diagnostic = "add step " + std::to_string(si) +
                                 " is tautological on literal " + std::to_string(l);
                break;
            }
            assign_lit(-l, assigns, touched);
        }
        if (bad_clause) {
            rollback_assigns(assigns, touched);
            return res;
        }

        bool conflict_found = false;
        for (size_t hi = 0; hi < step.hints.size(); ++hi) {
            const uint64_t hid = step.hints[hi];
            auto it = active.find(hid);
            if (it == active.end()) {
                rollback_assigns(assigns, touched);
                res.diagnostic = "add step " + std::to_string(si) + " (clause " +
                                 std::to_string(step.id) + ") references inactive hint clause " +
                                 std::to_string(hid);
                return res;
            }
            ++res.hints_checked;

            const std::vector<int32_t>& hclause = *(it->second);
            bool sat = false;
            int32_t unit_lit = 0;
            uint32_t unassigned = 0;

            for (int32_t hl : hclause) {
                const int8_t v = eval_lit(hl, assigns);
                if (v == 1) {
                    sat = true;
                    break;
                }
                if (v == 0) {
                    if (unassigned == 0) {
                        unit_lit = hl;
                        unassigned = 1;
                    } else if (hl != unit_lit) {
                        unassigned = 2;
                        break;
                    }
                }
            }

            if (sat) {
                rollback_assigns(assigns, touched);
                res.diagnostic = "add step " + std::to_string(si) + " (clause " +
                                 std::to_string(step.id) + "): hint clause " +
                                 std::to_string(hid) + " is already satisfied";
                return res;
            }
            if (unassigned == 0) {
                if (hi + 1 != step.hints.size()) {
                    rollback_assigns(assigns, touched);
                    res.diagnostic = "add step " + std::to_string(si) + " (clause " +
                                     std::to_string(step.id) + "): conflict at hint " +
                                     std::to_string(hid) + " with trailing unused hints";
                    return res;
                }
                conflict_found = true;
                break;
            }
            if (unassigned == 1) {
                assign_lit(unit_lit, assigns, touched);
            } else {
                rollback_assigns(assigns, touched);
                res.diagnostic = "add step " + std::to_string(si) + " (clause " +
                                 std::to_string(step.id) + "): hint clause " +
                                 std::to_string(hid) + " is neither unit nor falsified";
                return res;
            }
        }

        rollback_assigns(assigns, touched);
        if (!conflict_found) {
            res.diagnostic = "add step " + std::to_string(si) + " (clause " +
                             std::to_string(step.id) + ") did not end in a conflict";
            return res;
        }

        active.emplace(step.id, &step.lits);
        ++res.steps_checked;
        if (step.lits.empty()) {
            derived_empty = true;
        }
    }

    if (!derived_empty) {
        res.diagnostic = "proof ended without deriving the empty clause";
        return res;
    }

    res.valid = true;
    res.failing_step_index = 0;
    res.failing_clause_id = 0;
    return res;
}

SatProofCheckResult verify_rup_proof(const SatProof& proof) {
    SatProofCheckResult res;
    if (proof.steps.empty()) {
        res.diagnostic = "proof has no steps";
        return res;
    }

    std::unordered_map<uint64_t, const std::vector<int32_t>*> active;
    std::unordered_set<uint64_t> all_used_ids;
    if (!load_initial_clauses(proof, active, all_used_ids, res)) {
        return res;
    }

    std::vector<int8_t> assigns(static_cast<size_t>(proof.num_vars) + 1u, 0);
    std::vector<uint32_t> touched;
    touched.reserve(64);

    bool derived_empty = false;

    for (size_t si = 0; si < proof.steps.size(); ++si) {
        const SatProofStep& step = proof.steps[si];
        res.failing_step_index = si;
        res.failing_clause_id = step.id;

        if (derived_empty) {
            res.diagnostic = "unexpected step after empty clause";
            return res;
        }

        if (step.kind == SatProofStep::Kind::Delete) {
            if (step.hints.empty()) {
                res.diagnostic = "delete step " + std::to_string(si) + " has no clause ids";
                return res;
            }
            for (uint64_t del_id : step.hints) {
                auto it = active.find(del_id);
                if (it == active.end()) {
                    res.failing_clause_id = del_id;
                    res.diagnostic = "delete step " + std::to_string(si) +
                                     " references unknown or already-deleted clause id " +
                                     std::to_string(del_id);
                    return res;
                }
                active.erase(it);
            }
            ++res.steps_checked;
            continue;
        }

        if (step.kind != SatProofStep::Kind::Add) {
            res.diagnostic = "step " + std::to_string(si) + " has invalid step kind";
            return res;
        }

        if (step.id == 0 || !all_used_ids.insert(step.id).second) {
            res.diagnostic = "invalid or duplicate clause id " + std::to_string(step.id);
            return res;
        }
        std::string err;
        if (!validate_clause_lits(step.lits, proof.num_vars, err)) {
            res.diagnostic = "add step " + std::to_string(si) + ": " + err;
            return res;
        }

        bool bad_clause = false;
        for (int32_t l : step.lits) {
            const int8_t cur = eval_lit(l, assigns);
            if (cur == -1) {
                bad_clause = true;
                res.diagnostic = "add step " + std::to_string(si) + " contains duplicate literal";
                break;
            }
            if (cur == 1) {
                bad_clause = true;
                res.diagnostic = "add step " + std::to_string(si) + " is tautological";
                break;
            }
            assign_lit(-l, assigns, touched);
        }
        if (bad_clause) {
            rollback_assigns(assigns, touched);
            return res;
        }

        // Fixed-point Reverse Unit Propagation over active clauses.
        bool conflict_found = false;
        bool progressed = true;
        while (progressed && !conflict_found) {
            progressed = false;
            for (const auto& [cid, cptr] : active) {
                bool sat = false;
                int32_t unit_lit = 0;
                uint32_t unassigned = 0;
                for (int32_t hl : *cptr) {
                    const int8_t v = eval_lit(hl, assigns);
                    if (v == 1) {
                        sat = true;
                        break;
                    }
                    if (v == 0) {
                        if (unassigned == 0) {
                            unit_lit = hl;
                            unassigned = 1;
                        } else if (hl != unit_lit) {
                            unassigned = 2;
                            break;
                        }
                    }
                }
                if (sat) continue;
                if (unassigned == 0) {
                    conflict_found = true;
                    break;
                }
                if (unassigned == 1) {
                    assign_lit(unit_lit, assigns, touched);
                    progressed = true;
                    ++res.hints_checked;
                }
            }
        }

        rollback_assigns(assigns, touched);
        if (!conflict_found) {
            res.diagnostic = "add step " + std::to_string(si) + " (clause " +
                             std::to_string(step.id) + ") failed RUP check";
            return res;
        }

        active.emplace(step.id, &step.lits);
        ++res.steps_checked;
        if (step.lits.empty()) {
            derived_empty = true;
        }
    }

    if (!derived_empty) {
        res.diagnostic = "proof ended without deriving the empty clause";
        return res;
    }

    res.valid = true;
    res.failing_step_index = 0;
    res.failing_clause_id = 0;
    return res;
}

SatProof canonicalize_sat_proof(const SatProof& proof) {
    SatProof out;
    out.num_vars = proof.num_vars;

    std::unordered_map<uint64_t, uint64_t> id_map;
    id_map.reserve(proof.original_clauses.size() + proof.assumption_clauses.size() + proof.steps.size());
    uint64_t next_id = 1;

    out.original_clauses.reserve(proof.original_clauses.size());
    for (const SatClause& c : proof.original_clauses) {
        const uint64_t nid = next_id++;
        const bool inserted = (c.id != 0) && id_map.emplace(c.id, nid).second;
        out.original_clauses.push_back(SatClause{inserted ? nid : 0, c.lits});
    }

    out.assumption_clauses.reserve(proof.assumption_clauses.size());
    for (const SatClause& c : proof.assumption_clauses) {
        const uint64_t nid = next_id++;
        const bool inserted = (c.id != 0) && id_map.emplace(c.id, nid).second;
        out.assumption_clauses.push_back(SatClause{inserted ? nid : 0, c.lits});
    }

    out.steps.reserve(proof.steps.size());
    for (const SatProofStep& s : proof.steps) {
        SatProofStep ns;
        ns.kind = s.kind;
        ns.lits = s.lits;
        ns.hints.reserve(s.hints.size());
        for (uint64_t h : s.hints) {
            auto it = id_map.find(h);
            ns.hints.push_back(it != id_map.end() ? it->second : 0);
        }
        if (s.kind == SatProofStep::Kind::Add) {
            const uint64_t nid = next_id++;
            const bool inserted = (s.id != 0) && id_map.emplace(s.id, nid).second;
            ns.id = inserted ? nid : 0;
        } else {
            ns.id = 0;
        }
        out.steps.push_back(std::move(ns));
    }
    return out;
}

namespace {

// (A string stream takes several times as long, and a proof has millions of
// numbers.)
template <typename Int>
void append_int(std::string& out, Int v) {
    char digits[24];
    out.append(digits, std::to_chars(digits, digits + sizeof digits, v).ptr);
}

} // namespace

std::string export_dimacs_cnf(const SatProof& proof) {
    const size_t total = proof.original_clauses.size() + proof.assumption_clauses.size();
    std::string out = "p cnf ";
    append_int(out, proof.num_vars);
    out += ' ';
    append_int(out, total);
    out += '\n';
    auto emit = [&](const SatClause& c) {
        for (int32_t l : c.lits) {
            append_int(out, l);
            out += ' ';
        }
        out += "0\n";
    };
    for (const SatClause& c : proof.original_clauses) emit(c);
    for (const SatClause& c : proof.assumption_clauses) emit(c);
    return out;
}

std::string export_lrat(const SatProof& proof) {
    const SatProof canon = canonicalize_sat_proof(proof);
    std::string out;
    uint64_t last_add_id = static_cast<uint64_t>(
        canon.original_clauses.size() + canon.assumption_clauses.size());
    for (const SatProofStep& step : canon.steps) {
        if (step.kind == SatProofStep::Kind::Add) {
            last_add_id = step.id;
            append_int(out, step.id);
            for (int32_t l : step.lits) {
                out += ' ';
                append_int(out, l);
            }
            out += " 0";
        } else if (step.kind == SatProofStep::Kind::Delete) {
            append_int(out, last_add_id);
            out += " d";
        } else {
            continue;
        }
        for (uint64_t h : step.hints) {
            out += ' ';
            append_int(out, h);
        }
        out += " 0\n";
    }
    return out;
}

std::string export_drat(const SatProof& proof) {
    std::unordered_map<uint64_t, const std::vector<int32_t>*> by_id;
    for (const SatClause& c : proof.original_clauses) by_id[c.id] = &c.lits;
    for (const SatClause& c : proof.assumption_clauses) by_id[c.id] = &c.lits;

    std::ostringstream os;
    for (const SatProofStep& step : proof.steps) {
        if (step.kind == SatProofStep::Kind::Add) {
            by_id[step.id] = &step.lits;
            for (int32_t l : step.lits) os << l << " ";
            os << "0\n";
        } else if (step.kind == SatProofStep::Kind::Delete) {
            for (uint64_t h : step.hints) {
                auto it = by_id.find(h);
                if (it == by_id.end()) continue;
                os << "d ";
                for (int32_t l : *(it->second)) os << l << " ";
                os << "0\n";
            }
        }
    }
    return os.str();
}

std::pair<uint64_t, uint64_t> hash_sat_proof(const SatProof& proof) noexcept {
    ProofHash128 h;
    h.mix(0x53415450524F4F46ULL); // "SATPROOF"
    h.mix(proof.num_vars);
    h.mix(proof.original_clauses.size());
    for (const SatClause& c : proof.original_clauses) {
        h.mix(c.id);
        h.mix(c.lits.size());
        for (int32_t l : c.lits) h.mix(static_cast<uint64_t>(static_cast<int64_t>(l)));
    }
    h.mix(proof.assumption_clauses.size());
    for (const SatClause& c : proof.assumption_clauses) {
        h.mix(c.id);
        h.mix(c.lits.size());
        for (int32_t l : c.lits) h.mix(static_cast<uint64_t>(static_cast<int64_t>(l)));
    }
    h.mix(proof.steps.size());
    for (const SatProofStep& s : proof.steps) {
        h.mix(static_cast<uint64_t>(s.kind));
        h.mix(s.id);
        h.mix(s.lits.size());
        for (int32_t l : s.lits) h.mix(static_cast<uint64_t>(static_cast<int64_t>(l)));
        h.mix(s.hints.size());
        for (uint64_t hint : s.hints) h.mix(hint);
    }
    return h.finish();
}

} // namespace brass::verify
