#pragma once

#include <brass/core/int128.hpp>
#include <brass/verify/bv_solver.hpp>
#include <cstdint>
#include <vector>

namespace brass::verify::alg_detail {

struct SignedAtom {
    BVOp cmp = BVOp::Eq;
    BVNodeId a = 0;
    BVNodeId b = 0;
};

BVNodeId unwrap_bool_id(const BVContext& ctx, BVNodeId id, int depth = 0);
bool width_signed_range(uint32_t w, i128& lo, i128& hi) noexcept;

bool branch_uses_srem_or_value_ite(const BVContext& ctx, const std::vector<SignedAtom>& branch);
SolveOutcome solve_srem_ite_branch_lia(
    const BVContext& ctx,
    BVNodeId bad_cond,
    const std::vector<SignedAtom>& atoms);

} // namespace brass::verify::alg_detail
