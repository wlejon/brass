#pragma once

#include <brass/verify/bv_solver.hpp>
#include <cstdint>
#include <vector>

namespace brass::verify {

inline constexpr uint32_t shift_mask(uint32_t w) noexcept {
    if (w <= 1) return 0;
    uint32_t p = 1;
    while (p < w) p <<= 1;
    return p - 1;
}

bool try_concrete_search(
    const BVContext& ctx,
    BVNodeId bad_cond,
    std::vector<uint64_t>& out_model
);

// True when a and b normalize to the same polynomial over Z / 2^w (bv_ring.cpp):
// equal for every input. False says nothing.
bool ring_proves_equal(const BVContext& ctx, BVNodeId a, BVNodeId b);

void debug_verify_unsat_samples(
    const BVContext& ctx,
    BVNodeId bad_cond
);

SolveOutcome solve_nonzero_internal(
    const BVContext& ctx,
    BVNodeId bad_cond,
    uint32_t max_sat_conflicts,
    bool allow_substitution
);

} // namespace brass::verify
