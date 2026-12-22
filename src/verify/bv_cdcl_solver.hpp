#pragma once

#include <brass/verify/bv_solver.hpp>
#include <brass/verify/sat_proof.hpp>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace brass::verify {

// ---------------------------------------------------------------------------
// High-Performance Zero-Dependency CDCL SAT Solver
// (Flat Clause Arena + Watch Blockers + 1-UIP + Recursive Minimization +
//  LBD Clause DB Reduction + Multi-Assumption Unsat Cores + Timeout +
//  Optional Exact LRAT Proof Recording)
// ---------------------------------------------------------------------------
class CDCLSolver {
public:
    using Lit = uint32_t;
    static constexpr Lit kLitUndef = UINT32_MAX;
    static constexpr uint32_t kReasonDecision = UINT32_MAX;

    static constexpr Lit mk_lit(uint32_t var, bool neg = false) noexcept {
        return (var << 1) | (neg ? 1u : 0u);
    }
    static constexpr Lit neg(Lit l) noexcept { return l ^ 1u; }
    static constexpr uint32_t var(Lit l) noexcept { return l >> 1; }
    static constexpr bool sign(Lit l) noexcept { return (l & 1u) != 0; }

    static constexpr int32_t to_dimacs_lit(Lit l) noexcept {
        const int32_t dv = static_cast<int32_t>(var(l)) + 1;
        return sign(l) ? -dv : dv;
    }

    explicit CDCLSolver(bool record_proof = false);

    Lit true_lit() const noexcept { return mk_lit(0, true); }
    Lit false_lit() const noexcept { return mk_lit(0, false); }

    bool is_ok() const noexcept { return ok_; }
    uint32_t num_vars() const noexcept { return static_cast<uint32_t>(assigns_.size()); }
    uint32_t last_conflicts() const noexcept { return last_conflicts_; }
    const std::vector<Lit>& unsat_core() const noexcept { return conflict_core_; }

    /// Enable LRAT proof recording before any clauses are added.
    /// Returns false without modifying state if clauses were already added or
    /// the solver is no longer at its initial state.
    bool enable_proof_recording();
    bool proof_recording_enabled() const noexcept { return record_proof_; }
    uint64_t last_core_proof_id() const noexcept { return last_core_proof_id_; }

    /// Extract the recorded LRAT proof (for unconditional UNSAT).
    SatProof extract_proof() const;

    /// Extract a self-contained LRAT proof of UNSAT under `assumptions`
    /// immediately after `solve_assuming(assumptions, ...)` returned Unsat.
    SatProof extract_assumption_proof(std::span<const Lit> assumptions) const;

    void reset_to_root();
    uint32_t new_var();

    int8_t value_var(uint32_t v) const noexcept { return assigns_[v]; }
    int8_t value_lit(Lit l) const noexcept {
        int8_t v = assigns_[var(l)];
        if (v < 0) return -1;
        return static_cast<int8_t>(sign(l) ? (v ^ 1) : v);
    }

    bool add_clause(std::vector<Lit> lits);
    bool add_clause(Lit a) { return add_clause(std::vector<Lit>{a}); }
    bool add_clause(Lit a, Lit b) { return add_clause(std::vector<Lit>{a, b}); }
    bool add_clause(Lit a, Lit b, Lit c) { return add_clause(std::vector<Lit>{a, b, c}); }

    /// Assert a unit literal at level 0 whose LRAT proof ID already exists in
    /// the current proof trace (e.g. derived by a preceding `solve_assuming`).
    /// Does not add an extra original clause.
    bool assert_derived_unit(Lit l, uint64_t derived_proof_id);

    Lit mk_and(Lit a, Lit b);
    Lit mk_or(Lit a, Lit b) { return neg(mk_and(neg(a), neg(b))); }
    Lit mk_xor(Lit a, Lit b);
    Lit mk_ite(Lit c, Lit t, Lit f);

    SolveOutcome::Status solve_assuming(
        std::span<const Lit> assumptions,
        uint32_t max_conflicts,
        uint64_t timeout_ms = 0);

    SolveOutcome::Status solve_assuming(Lit assumption, uint32_t max_conflicts, uint64_t timeout_ms = 0) {
        Lit arr[1] = {assumption};
        return solve_assuming(std::span<const Lit>(arr, 1), max_conflicts, timeout_ms);
    }

    SolveOutcome::Status solve(uint32_t max_conflicts, uint64_t timeout_ms = 0) {
        return solve_assuming(std::span<const Lit>{}, max_conflicts, timeout_ms);
    }

    // Hint preferred branching phase for a variable (useful in incremental/optimization loops).
    void set_polarity(uint32_t v, bool pol) noexcept {
        if (v < phase_.size()) phase_[v] = pol;
    }

private:
    struct ClauseHeader {
        uint32_t offset = 0;
        uint32_t size = 0;
        uint32_t lbd = 0;
        float activity = 0.0f;
        uint8_t learnt = 0;
        uint8_t deleted = 0;
        uint64_t proof_id = 0;
    };

    struct Watch {
        uint32_t cid = 0;
        Lit blocker = kLitUndef;
    };

    struct IteKey {
        Lit c, t, f;
        bool operator==(const IteKey& o) const noexcept {
            return c == o.c && t == o.t && f == o.f;
        }
    };
    struct IteKeyHasher {
        size_t operator()(const IteKey& k) const noexcept {
            size_t h = static_cast<size_t>(k.c) * 1099511628211ULL;
            h ^= static_cast<size_t>(k.t) + 0x9e3779b9 + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>(k.f) + 0x9e3779b9 + (h << 6) + (h >> 2);
            return h;
        }
    };

    uint32_t decision_level() const noexcept {
        return static_cast<uint32_t>(trail_lim_.size());
    }

    uint32_t alloc_clause(std::span<const Lit> lits, bool learnt, uint32_t lbd, uint64_t proof_id);
    void assign(Lit l, uint32_t reason_cid);
    void backtrack(uint32_t lvl);
    uint32_t propagate();
    void analyze(
        uint32_t confl_cid,
        std::vector<Lit>& out_learnt,
        uint32_t& out_btlevel,
        uint32_t& out_lbd,
        std::vector<uint64_t>* out_hints);
    bool lit_redundant(Lit p, uint64_t abstract_levels, std::vector<uint32_t>* out_reason_vars);
    void analyze_final(Lit p, std::vector<Lit>& out_conflict);
    uint32_t compute_lbd(std::span<const Lit> lits);
    void reduce_db();
    void compact_arena();

    void init_proof_root();
    uint64_t emit_proof_add(std::span<const Lit> lits, std::vector<uint64_t> hints);
    void emit_proof_delete(std::vector<uint64_t> ids);
    void record_level0_conflict_proof(uint32_t confl_cid);
    void record_level0_unit_proof(Lit unit_lit, uint32_t reason_cid);

    void heap_swap(size_t i, size_t j) noexcept;
    void heap_sift_up(size_t i) noexcept;
    void heap_sift_down(size_t i) noexcept;
    void heap_insert(uint32_t v);
    void bump_var_activity(uint32_t v) noexcept;
    uint32_t pick_branch_var() noexcept;

    bool ok_ = true;
    std::vector<Lit> arena_;
    std::vector<ClauseHeader> clauses_;
    std::vector<std::vector<Watch>> watches_;
    std::vector<int8_t> assigns_;
    std::vector<uint32_t> level_;
    std::vector<uint32_t> reason_;
    std::vector<uint32_t> trail_pos_;
    std::vector<uint8_t> seen_;
    std::vector<double> activity_;
    std::vector<bool> phase_;
    std::vector<uint32_t> heap_;
    std::vector<int32_t> heap_pos_;
    std::vector<Lit> trail_;
    std::vector<uint32_t> trail_lim_;
    std::vector<Lit> xor_lhs_;
    std::vector<Lit> xor_rhs_;
    std::unordered_map<uint64_t, Lit> gate_cache_;
    std::unordered_map<IteKey, Lit, IteKeyHasher> ite_cache_;
    std::vector<Lit> conflict_core_;
    std::vector<uint32_t> analyze_stack_;
    std::vector<uint32_t> analyze_to_clear_;
    std::vector<uint32_t> lbd_mark_;
    uint32_t lbd_stamp_ = 0;
    uint32_t qhead_ = 0;
    uint32_t last_conflicts_ = 0;
    uint64_t props_ = 0;
    double var_inc_ = 1.0;
    float cla_inc_ = 1.0f;
    uint32_t num_learnts_ = 0;
    uint32_t max_learnts_ = 2000;
    uint32_t dead_arena_lits_ = 0;

    // Exact LRAT proof recording state (inactive when record_proof_ == false)
    bool record_proof_ = false;
    bool proof_has_empty_ = false;
    bool last_core_direct_contradiction_ = false;
    uint64_t next_proof_id_ = 1;
    uint64_t last_core_proof_id_ = 0;
    std::vector<uint64_t> root_unit_proof_id_;
    SatProof proof_;
};

} // namespace brass::verify
