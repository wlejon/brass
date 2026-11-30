#pragma once

#include <brass/core/int128.hpp>
#include <brass/verify/bv_solver.hpp>
#include <cstdint>
#include <utility>
#include <vector>

namespace brass::verify {

enum class SimplexStatus : uint8_t {
    Sat,
    Unsat,
    Unknown,
};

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

    int64_t get_int_value(uint32_t var) const noexcept;
    double get_double_value(uint32_t var) const noexcept;

private:
    struct Impl;
    struct Rational {
        i128 num = 0;
        i128 den = 1;
    };
    struct Bound {
        bool has = false;
        Rational val;
    };
    struct Row {
        uint32_t basic_var = 0;
        // Sparse/dense row over nonbasic vars? Use dense vector of coeffs per nonbasic idx
        //? Keeping fixed variable basis mapping lets pivots swap basic & nonbasic cleanly.
        std::vector<std::pair<uint32_t, Rational>> coeffs; // var -> coeff in definition basic = sum(coeff * nb)
    };

    struct State {
        std::vector<bool> is_int;
        std::vector<bool> is_basic;
        std::vector<Bound> lo;
        std::vector<Bound> hi;
        std::vector<Rational> val;
        std::vector<Row> rows;
        bool overflow = false;
        bool trivial_unsat = false;
    };

    State state_;

    static SimplexStatus solve_lra_state(State& st, uint32_t max_pivots = 4096);
    static SimplexStatus solve_lia_state(State& st, uint32_t max_bb_nodes);
};

// Attempts to decide pure integer linear BV conjunctions via Dual-Simplex LIA.
// Returns Sat (with verified concrete model) or Unsat only when the entire
// condition is proven to lie in overflow-free linear integer arithmetic.
SolveOutcome solve_linear_bv_simplex(const BVContext& ctx, BVNodeId bad_cond);

} // namespace brass::verify
