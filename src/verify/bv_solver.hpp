#pragma once

#include <brass/verify/bv_icp_float.hpp>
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
// `theory` names the log's theory column; null: from the query's ops.
void z3_oracle_check(const BVContext& ctx, BVNodeId bad_cond, const SolveOutcome& out,
                     const char* theory = nullptr);
// The same for a solve_fp_icp refutation, with the integer bounds it assumed
// put in the query. Theory "icp".
void z3_oracle_check_icp(const BVContext& ctx, BVNodeId bad_cond, const FloatIcpOptions& opts,
                         const SolveOutcome& out);

// solve_fp_icp without the oracle, for solve_nonzero, whose own answer is checked.
SolveOutcome solve_fp_icp_unchecked(const BVContext& ctx, BVNodeId bad_cond, const FloatIcpOptions& opts);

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

SolveOutcome solve_bitblasted_cdcl(
    const BVContext& ctx,
    BVNodeId bad_cond,
    uint32_t max_sat_conflicts,
    bool record_and_verify_proof,
    bool allow_bound_narrowing,
    bool allow_fp_icp_fallback,
    CertifiedSolveOutcome* cert_out = nullptr
);

} // namespace brass::verify
