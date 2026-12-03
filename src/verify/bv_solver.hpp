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

// `|name|`, with any `|` or `\` replaced: a symbol SMT-LIB accepts.
std::string smt2_symbol(std::string_view name);
// Variable vi's symbol in export_smt2: its name, with its index added when
// an earlier variable has the same name.
std::string smt2_var_symbol(const BVContext& ctx, uint32_t vi);

// The Z3 differential check (bv_z3_oracle.cpp): a no-op unless
// BRASS_Z3_ORACLE names a log file.
void z3_oracle_check(const BVContext& ctx, BVNodeId bad_cond, const SolveOutcome& out);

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
