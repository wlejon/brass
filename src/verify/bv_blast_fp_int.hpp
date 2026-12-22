#pragma once

#include "bv_blast_fp.hpp"
#include <cstdint>
#include <vector>

namespace brass::verify::fp_blast_detail {

using Lit = CDCLSolver::Lit;

/// Strip provably redundant sign-extension bits (syntactically identical top literals)
/// from a two's-complement bit-vector while preserving its exact signed integer value.
std::vector<Lit> narrow_signed_lits(const std::vector<Lit>& v);

void blast_twos_neg(CDCLSolver& sat, const std::vector<Lit>& a, std::vector<Lit>& out);

void blast_ripple_add_sub(CDCLSolver& sat, const std::vector<Lit>& a, const std::vector<Lit>& b,
                          bool is_sub, std::vector<Lit>& out);

/// Unsigned Wallace-tree multiplication of `a` (wa bits) * `b` (wb bits), exact to `out_w` bits.
void blast_umul_wallace(CDCLSolver& sat, const std::vector<Lit>& a, const std::vector<Lit>& b,
                        size_t out_w, std::vector<Lit>& out);

/// Exact signed two's-complement integer + exact IEEE-754 sign bit (tracking `-0.0`).
struct ExtractedExactInt {
    std::vector<Lit> bits; ///< Minimal signed two's-complement bit-vector (size <= 53)
    Lit sign = 0;          ///< Exact IEEE-754 sign bit (1 for negative numbers AND `-0.0`)
};

/// Structurally extract an exact finite signed integer (width <= 53, value in [-2^52, 2^52 - 1])
/// and its exact IEEE-754 sign bit from an f64 BVNode. Never reads unconstrained/unblasted bits.
bool try_extract_exact_int_from_f64(
    CDCLSolver& sat,
    const std::vector<BVNode>& nodes,
    const std::vector<std::vector<Lit>>& bits,
    BVNodeId id,
    ExtractedExactInt& out,
    int depth = 10
);

/// Exact IEEE-754 signed integer -> float conversion (for `eff_w <= spec.mant_bits + 1`).
void blast_sitofp_signed_to_fp(
    CDCLSolver& sat,
    const std::vector<Lit>& ba,
    uint32_t eff_w,
    FpSpec spec,
    std::vector<Lit>& out
);

/// Exact IEEE-754 f64 -> signed i32/i64 truncation matching BVContext::eval_concrete.
void blast_fptosi_f64(CDCLSolver& sat, const std::vector<Lit>& ba, uint32_t w, std::vector<Lit>& out);

/// Returns literal `1` iff every bit in `v` is `0`.
Lit is_all_zero_lits(CDCLSolver& sat, const std::vector<Lit>& v);

} // namespace brass::verify::fp_blast_detail
