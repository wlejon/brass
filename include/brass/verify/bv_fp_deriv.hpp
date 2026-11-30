#pragma once

#include <brass/verify/bv_solver.hpp>
#include <cmath>
#include <vector>

namespace brass::verify {

struct FpDerivInterval {
    double lo = -INFINITY;
    double hi = +INFINITY;
    bool may_be_nan = true;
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

} // namespace brass::verify
