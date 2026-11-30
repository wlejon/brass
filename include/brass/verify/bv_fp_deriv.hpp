#pragma once

#include <brass/verify/bv_solver.hpp>
#include <cmath>
#include <vector>

namespace brass::verify {

struct FpDerivInterval {
    double lo = -INFINITY;
    double hi = +INFINITY;
    bool may_be_nan = true;

    bool real_empty() const noexcept { return lo > hi; }
    bool empty() const noexcept { return !may_be_nan && lo > hi; }
};

/// Sound Mean-Value Form (MVF) + forward-mode partial-derivative interval AD
/// + rigorous IEEE-754 rounding error enclosure + univariate polynomial monotonicity.
/// Intersects tighter outward-rounded enclosures into `node_ivs` and prunes
/// `bdom_can_true`/`bdom_can_false` on float comparison nodes (FLt/FLe/FGt/FGe).
/// Returns false if any enclosure becomes empty or root becomes unsatisfiable.
bool tighten_fp_box_mvf(
    const BVContext& ctx,
    const std::vector<BVNodeId>& order,
    const std::vector<uint32_t>& float_vars,
    const std::vector<FpDerivInterval>& var_ivs,
    std::vector<FpDerivInterval>& node_ivs,
    std::vector<uint8_t>* bdom_can_true = nullptr,
    std::vector<uint8_t>* bdom_can_false = nullptr);

/// Sound interval enclosure for float Math.* UF nodes (`Math.sin`, `Math.cos`, `Math.hypot`).
FpDerivInterval eval_fp_uf_interval(
    const BVContext& ctx,
    BVNodeId id,
    const std::vector<FpDerivInterval>& node_ivs);

/// Intersects `node_ivs[id]` with `[1 - 1e-14, 1 + 1e-14]` when `id` is `sin(t)^2 + cos(t)^2`.
bool tighten_fp_pythagorean(
    const BVContext& ctx,
    BVNodeId id,
    std::vector<FpDerivInterval>& node_ivs);

/// Fast-path relational UNSAT rules over IEEE-754 floats (FMin/FMax, FLt(x,x), monotonic add).
bool check_float_relational_unsat(
    const BVContext& ctx,
    BVNodeId root,
    bool finite_vars_no_nan);

} // namespace brass::verify
