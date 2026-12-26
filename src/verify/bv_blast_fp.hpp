#pragma once

#include "bv_cdcl_solver.hpp"
#include <brass/verify/bv_solver.hpp>
#include <cstdint>
#include <vector>

namespace brass::verify {

/// IEEE-754 binary floating-point layout parameters (f16, f32, f64).
struct FpSpec {
    uint32_t width;     ///< Total bit width (16, 32, 64)
    uint32_t mant_bits; ///< Explicit significand bits (10, 23, 52)
    uint32_t exp_bias;  ///< Exponent bias (15, 127, 1023)
};

constexpr FpSpec kFp16Spec{16u, 10u, 15u};
constexpr FpSpec kFp32Spec{32u, 23u, 127u};
constexpr FpSpec kFp64Spec{64u, 52u, 1023u};

/// Exact IEEE-754 multiply by +2.0 (negate_sign=false) or -2.0 (negate_sign=true).
void blast_fp_scale_two(
    CDCLSolver& sat,
    const std::vector<CDCLSolver::Lit>& bx,
    FpSpec spec,
    bool negate_sign,
    std::vector<CDCLSolver::Lit>& out
);

/// Exact IEEE-754 multiply by +0.5 (negate_sign=false) or -0.5 (negate_sign=true),
/// including normal->subnormal and subnormal->subnormal round-to-nearest-even.
void blast_fp_scale_half(
    CDCLSolver& sat,
    const std::vector<CDCLSolver::Lit>& bx,
    FpSpec spec,
    bool negate_sign,
    std::vector<CDCLSolver::Lit>& out
);

/// Exact IEEE-754 encoding of `(sign, mag)` into `spec` for `mag.size() <= spec.mant_bits + 1`.
/// Preserves exact IEEE-754 sign bit including `-0.0` when `mag == 0` and `sign == true`.
void blast_fp_sign_mag_to_fp(
    CDCLSolver& sat,
    CDCLSolver::Lit sign,
    const std::vector<CDCLSolver::Lit>& mag,
    FpSpec spec,
    std::vector<CDCLSolver::Lit>& out
);

/// Exact IEEE-754 floor (`is_ceil=false`) or ceil (`is_ceil=true`), preserving
/// signed zeros (-0.0), NaNs (quieted), infinities, and exact integer boundaries.
void blast_fp_floor_ceil(
    CDCLSolver& sat,
    const std::vector<CDCLSolver::Lit>& ba,
    FpSpec spec,
    bool is_ceil,
    std::vector<CDCLSolver::Lit>& out
);

/// Exact IEEE-754 roundTowardZero (`BVOp::FTrunc` / `std::trunc` / `Math.trunc`),
/// preserving signed zeros (-0.0), NaNs (quieted), infinities, and integers.
void blast_fp_trunc(
    CDCLSolver& sat,
    const std::vector<CDCLSolver::Lit>& ba,
    FpSpec spec,
    std::vector<CDCLSolver::Lit>& out
);

/// Exact IEEE-754 roundTiesToAway (`BVOp::FRound` / `std::round` / SMT2 RNA),
/// preserving signed zeros (-0.0), NaNs (quieted), infinities, and integers.
void blast_fp_round(
    CDCLSolver& sat,
    const std::vector<CDCLSolver::Lit>& ba,
    FpSpec spec,
    std::vector<CDCLSolver::Lit>& out
);

/// Exact IEEE-754 `x + c`, to nearest with ties to even, for a finite `c` (so
/// that no NaN is made, only passed on, quieted, with its own sign).
void blast_fp_add_finite(
    CDCLSolver& sat,
    const std::vector<CDCLSolver::Lit>& x,
    const std::vector<CDCLSolver::Lit>& c,
    FpSpec spec,
    std::vector<CDCLSolver::Lit>& out
);

/// Exact IEEE-754 ordered strict less-than (`a < b`, false if either is NaN or both are ±0).
CDCLSolver::Lit blast_fp_compare_lt(
    CDCLSolver& sat,
    const std::vector<CDCLSolver::Lit>& a,
    const std::vector<CDCLSolver::Lit>& b,
    FpSpec spec
);

/// Attempt exact IEEE-754 bit-blasting of a floating-point BVNode into `sat`.
/// Returns true if `n` was bit-blasted with 100% bit-accurate semantics into `out`,
/// or false if `n` requires uninterpreted fallback.
bool blast_fp_node(
    CDCLSolver& sat,
    const BVContext& ctx,
    const BVNode& n,
    const std::vector<std::vector<CDCLSolver::Lit>>& bits,
    std::vector<CDCLSolver::Lit>& out
);

} // namespace brass::verify
