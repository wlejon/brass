#pragma once

#include <brass/core/int128.hpp>
#include <brass/verify/bv_solver.hpp>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace brass::verify {

enum class SimplexStatus : uint8_t {
    Sat,
    Unsat,
    Unknown,
};

struct ExactRational {
    i128 num = 0;
    i128 den = 1;
};

// A linear inequality: sum(coeff_i * x_{var_i}) <= rhs.
// When is_eq_pair is true, the original problem asserted equality == rhs.
struct LinearInequality {
    std::vector<std::pair<uint32_t, i128>> terms;
    i128 rhs = 0;
    i128 gcd_divisor = 1; // > 1 when integer-GCD tightening was applied
    bool is_equality = false;
};

struct LinearProblemSpec {
    std::vector<bool> is_int;
    std::vector<LinearInequality> inequalities;
};

// Independently checkable Farkas infeasibility certificate:
// nonnegative multipliers lambda_k > 0 on inequalities[k] such that
// sum_k lambda_k * a_{k,j} == 0 for every variable j and sum_k lambda_k * b_k < 0.
struct FarkasCertificate {
    std::vector<std::pair<uint32_t, ExactRational>> multipliers;
};

// Independently checkable LRA/LIA UNSAT proof tree.
struct LiaProofNode {
    enum class Kind : uint8_t {
        None = 0,
        Farkas = 1,   // Farkas linear combination contradicting current inequalities
        GcdEq = 2,    // Integer equality sum(c_i * x_i) == rhs where gcd(c_i) does not divide rhs
        Branch = 3    // Integer split: left adds x_v <= floor_bound, right adds -x_v <= -(floor_bound + 1)
    };

    Kind kind = Kind::None;
    FarkasCertificate farkas;
    uint32_t gcd_ineq_index = 0;
    uint32_t split_var = 0;
    i128 split_floor = 0;
    std::unique_ptr<LiaProofNode> left;
    std::unique_ptr<LiaProofNode> right;
};

struct LiaProofCheckResult {
    bool valid = false;
    uint32_t leaves_checked = 0;
    uint32_t branches_checked = 0;
    std::string diagnostic;
};

/// Independently verify a Farkas certificate against a LinearProblemSpec.
LiaProofCheckResult verify_farkas_certificate(
    const LinearProblemSpec& spec,
    const FarkasCertificate& cert);

/// Independently verify a full LRA/LIA UNSAT proof tree against a LinearProblemSpec.
LiaProofCheckResult verify_lia_proof(
    const LinearProblemSpec& spec,
    const LiaProofNode& root);

/// Compute a deterministic 128-bit digest over a LinearProblemSpec and LiaProofNode.
std::pair<uint64_t, uint64_t> hash_lia_proof(
    const LinearProblemSpec& spec,
    const LiaProofNode& root) noexcept;

// Exact rational (i128, overflow-guarded) Dutertre-de Moura Dual Simplex
// solver for Linear Real Arithmetic (LRA) and Branch-and-Bound Linear Integer
// Arithmetic (LIA). Overflow sets internal failure and returns Unknown cleanly.
class LraSimplex {
public:
    uint32_t add_var(bool is_int = true, int64_t lo = INT64_MIN, bool has_lo = false,
                     int64_t hi = INT64_MAX, bool has_hi = false);

    // Constrain: sum(coeff_i * x_{var_i}) <= rhs
    bool add_linear_le(const std::vector<std::pair<uint32_t, int64_t>>& terms, int64_t rhs);
    // Constrain: sum(coeff_i * x_{var_i}) >= rhs
    bool add_linear_ge(const std::vector<std::pair<uint32_t, int64_t>>& terms, int64_t rhs);
    // Constrain: sum(coeff_i * x_{var_i}) == rhs
    bool add_linear_eq(const std::vector<std::pair<uint32_t, int64_t>>& terms, int64_t rhs);

    SimplexStatus check_lra();
    SimplexStatus check_lia(uint32_t max_bb_nodes = 512);

    /// Run LRA/LIA and extract an independently checkable proof tree on Unsat.
    SimplexStatus check_lra_certified(LiaProofNode& out_proof);
    SimplexStatus check_lia_certified(LiaProofNode& out_proof, uint32_t max_bb_nodes = 512);

    /// Export the original linear problem specification (used to verify certificates).
    const LinearProblemSpec& problem_spec() const noexcept { return spec_; }

    int64_t get_int_value(uint32_t var) const noexcept;
    double get_double_value(uint32_t var) const noexcept;

private:
    using Rational = ExactRational;
    struct Bound {
        bool has = false;
        Rational val;
        uint32_t ineq_idx = UINT32_MAX; // Index in spec_.inequalities (or B&B stack)
        Rational scale{1, 1};           // Positive multiplier turning (ineq) into bound:
                                        // for hi: scale * ineq => x_v <= val;
                                        // for lo: scale * ineq => -x_v <= -val.
    };
    struct Row {
        uint32_t basic_var = 0;
        std::vector<std::pair<uint32_t, Rational>> coeffs; // var -> coeff in definition basic = sum(coeff * nb)
    };

    struct State {
        std::vector<bool> is_int;
        std::vector<bool> is_basic;
        std::vector<bool> is_slack;
        std::vector<Bound> lo;
        std::vector<Bound> hi;
        std::vector<Rational> val;
        std::vector<Row> rows;
        bool overflow = false;
        bool trivial_unsat = false;
        LiaProofNode::Kind trivial_kind = LiaProofNode::Kind::None;
        uint32_t trivial_ineq_a = UINT32_MAX;
        uint32_t trivial_ineq_b = UINT32_MAX;
        Rational trivial_scale_a{1, 1};
        Rational trivial_scale_b{1, 1};
    };

    State state_;
    LinearProblemSpec spec_;

    static SimplexStatus solve_lra_state(State& st, uint32_t max_pivots = 4096, LiaProofNode* out_proof = nullptr);
    static SimplexStatus solve_lia_state(
        State& st,
        uint32_t max_bb_nodes,
        uint32_t base_ineq_count,
        LiaProofNode* out_proof = nullptr);
};

// Attempts to decide pure integer linear BV conjunctions via Dual-Simplex LIA.
// Returns Sat (with verified concrete model) or Unsat only when the entire
// condition is proven to lie in overflow-free linear integer arithmetic.
SolveOutcome solve_linear_bv_simplex(const BVContext& ctx, BVNodeId bad_cond);

// Same as solve_linear_bv_simplex, additionally verifying an exact Farkas/B&B
// UNSAT proof certificate before returning Unsat.
SolveOutcome solve_linear_bv_simplex_certified(
    const BVContext& ctx,
    BVNodeId bad_cond,
    LiaProofCheckResult* out_check = nullptr,
    std::pair<uint64_t, uint64_t>* out_proof_hash = nullptr);

} // namespace brass::verify
