#pragma once

#include <brass/verify/bv_solver.hpp>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace brass::verify {

struct FloatIcpOptions {
    double default_lo = -1e6;
    double default_hi = 1e6;
    double epsilon = 1e-7;
    uint32_t max_boxes = 4096;
    uint64_t timeout_ms = 0;
    bool allow_special_values = false;
    // Signed bounds of integer variables, by index into ctx.vars(). Integer
    // nodes are over-approximated from these and the context's intervals
    // (never split), so they hold in every box.
    std::unordered_map<uint32_t, std::pair<int64_t, int64_t>> int_var_bounds;
    // An assignment of the integer variables (their bits, by index) to try
    // first for the points sampled: one that meets the conjuncts holding no
    // float, as a solver of those alone finds it.
    std::unordered_map<uint32_t, uint64_t> int_seed;
};

// Interval Constraint Propagation (HC4Revise + Branch-and-Bound) for BVContext
// formulas containing IEEE-754 floating-point arithmetic.
// Soundness: Sat models are always verified via BVContext::eval_concrete;
// Unsat is returned only when every float variable of the formula is proven
// finitely bounded and every sub-box is refuted by outward-rounded interval
// arithmetic. Integer variables are allowed: every integer node is
// over-approximated, and a float made from integer bits (a conversion, or a
// bit pattern whose sign and exponent the integer ranges fix) gets the floats
// those bits can spell.
SolveOutcome solve_fp_icp(
    const BVContext& ctx,
    BVNodeId bad_cond,
    const FloatIcpOptions& opts = {});

// What a float node can be wherever `cond` holds.
struct FpRange {
    double lo = -INFINITY;
    double hi = +INFINITY;
    bool may_be_nan = true;
    bool reachable = true;   // false: `cond` was refuted, no value at all
};

// An outward-rounded enclosure of `value` over every assignment satisfying
// `cond` (which should bound the float variables, `x >= lo && x <= hi`):
// contraction on `cond`, then boxes split widest-first up to
// `opts.max_boxes` / `opts.timeout_ms`, the result the join of the boxes left.
// Sound for every satisfying assignment; tighter with more boxes.
FpRange enclose_fp(
    const BVContext& ctx,
    BVNodeId value,
    BVNodeId cond,
    const FloatIcpOptions& opts = {});

// enclose_fp for many values under one condition, in one pass over their cone.
std::vector<FpRange> enclose_fp(
    const BVContext& ctx,
    const std::vector<BVNodeId>& values,
    BVNodeId cond,
    const FloatIcpOptions& opts = {});

} // namespace brass::verify
