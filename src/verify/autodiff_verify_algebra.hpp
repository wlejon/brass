#pragma once

#include <brass/verify/autodiff_verify.hpp>
#include <brass/verify/bv_solver.hpp>

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace brass::verify::ad_verify_detail {

uint64_t fp_const_bits(double v, uint32_t w) noexcept;
double bits_to_double(uint64_t bits, uint32_t w) noexcept;

/// Rewrites byte-reconstructed `BVOp::Concat` trees from `read_memory_bv` back
/// into clean FP/integer `BVNodeId` expressions.
BVNodeId normalize_mem_nodes(BVContext& ctx, BVNodeId id,
                             std::unordered_map<BVNodeId, BVNodeId>& memo,
                             int depth = 0);

/// Proves exact real-arithmetic identity `lhs == rhs` across all branch paths
/// by splitting on float comparison guards and canonicalizing multivariate polynomials.
bool prove_real_algebra_equal(const BVContext& ctx, BVNodeId lhs, BVNodeId rhs);

/// Proves every symbolic gradient node is finite and non-NaN over `[input_lo, input_hi]`
/// using path-sensitive outward-rounded IEEE-754 interval enclosures.
bool prove_all_grads_interval_non_nan(const BVContext& ctx,
                                      const std::vector<BVNodeId>& grad_nodes,
                                      const std::vector<BVNodeId>& x_vars,
                                      BVNodeId u_var,
                                      const AdVerifyOptions& opts);

} // namespace brass::verify::ad_verify_detail
