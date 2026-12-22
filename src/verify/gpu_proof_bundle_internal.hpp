#pragma once

#include <brass/verify/gpu_proof_receipt.hpp>
#include "gpu_mem_safety_internal.hpp"
#include <string>

namespace brass::verify::gpu_bundle_detail {

GpuProverOptions canonicalize_opts_from_contract(
    const GpuKernelContract& contract,
    const GpuProverOptions& opts);

BVNodeId build_gpu_domain_constraints(
    BVContext& ctx,
    const GpuSymEnv& env,
    const GpuProverOptions& eff);

bool is_const_one(const BVContext& ctx, BVNodeId id) noexcept;

bool verify_vc_record_against_node(
    const BVContext& ctx,
    const std::string& expected_name,
    BVNodeId bad_cond,
    const GpuVcProofRecord& rec,
    std::string* err_out);

} // namespace brass::verify::gpu_bundle_detail
