#pragma once

#include "gpu_equiv_internal.hpp"
#include <unordered_map>
#include <vector>

namespace brass::verify {

struct DivConstraint {
    BVNodeId dividend = 0;
    BVNodeId divisor = 0;
};

struct Monomial {
    uint64_t const_mul = 1;
    std::vector<BVNodeId> sym_factors;
};

bool is_disjoint_add_like_bv(const BVContext& ctx, const BVNode& n) noexcept;
void flatten_monomial(const BVContext& ctx, BVNodeId node, Monomial& out, int depth = 0);
BVNodeId build_product_32(BVContext& ctx, const Monomial& m);

bool match_monomial_div(
    BVContext& ctx,
    BVNodeId term,
    const std::vector<BVNodeId>& div_factors,
    BVNodeId& out_q);

bool match_factors_multiset(
    BVContext& ctx,
    BVNodeId rhs,
    const std::vector<BVNodeId>& factors);

void flatten_add32_into(const BVContext& ctx, BVNodeId expr32, std::vector<BVNodeId>& out);
BVNodeId sum_terms_32(BVContext& ctx, const std::vector<BVNodeId>& terms);
BVNodeId sum_terms_64(BVContext& ctx, const std::vector<BVNodeId>& terms);
std::vector<BVNodeId> cancel_add_sub_terms_32(BVContext& ctx, const std::vector<BVNodeId>& terms);

void collect_active_bounds(
    const BVContext& ctx,
    BVNodeId root,
    std::unordered_map<BVNodeId, uint64_t>& umin_map,
    std::unordered_map<BVNodeId, uint64_t>& umax_map);

uint64_t eval_umax_32(
    const BVContext& ctx,
    BVNodeId node,
    const std::unordered_map<BVNodeId, uint64_t>& umax_map,
    int depth = 0);

uint64_t eval_umin_32(
    const BVContext& ctx,
    BVNodeId node,
    const std::unordered_map<BVNodeId, uint64_t>& umin_map,
    const std::unordered_map<BVNodeId, uint64_t>& umax_map,
    int depth = 0);

bool peel_byte_offset_64(
    BVContext& ctx,
    BVNodeId node64,
    uint32_t elem_bytes,
    const std::unordered_map<BVNodeId, uint64_t>& umax_map,
    std::vector<BVNodeId>& out_terms32,
    BVNodeId& out_single32,
    bool& out_from_add64,
    bool& out_saw_sext,
    int depth = 0);

std::vector<uint32_t> collect_buffer_dim_params(const GpuBufferSpec& bspec, const GpuSymEnv& env);

BVNodeId build_buffer_capacity_64(BVContext& ctx, const GpuBufferSpec& bspec, const GpuSymEnv& env);

bool try_prove_global_access_algebraic(
    BVContext& ctx,
    BVNodeId light_domain,
    BVNodeId guard_domain,
    BVNodeId active,
    BVNodeId byte_off,
    uint32_t access_bytes,
    const GpuBufferSpec* bspec,
    const GpuSymEnv& env,
    const std::vector<DivConstraint>& div_pairs,
    uint32_t max_conflicts);

} // namespace brass::verify
