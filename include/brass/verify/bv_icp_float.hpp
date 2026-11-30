#pragma once

#include <brass/verify/bv_solver.hpp>
#include <cstdint>

namespace brass::verify {

struct FloatIcpOptions {
    double default_lo = -1e6;
    double default_hi = 1e6;
    double epsilon = 1e-7;
    uint32_t max_boxes = 4096;
    uint64_t timeout_ms = 0;
    bool allow_special_values = false;
};

// Interval Constraint Propagation (HC4Revise + Branch-and-Bound) for BVContext
// formulas containing IEEE-754 floating-point arithmetic.
// Soundness: Sat models are always verified via BVContext::eval_concrete;
// Unsat is returned only when every variable is proven finitely bounded and
// every sub-box is refuted by outward-rounded interval arithmetic.
SolveOutcome solve_fp_icp(
    const BVContext& ctx,
    BVNodeId bad_cond,
    const FloatIcpOptions& opts = {});

} // namespace brass::verify
