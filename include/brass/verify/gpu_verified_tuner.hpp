#pragma once

#include <brass/mir/function.hpp>
#include <brass/mir/gpu_opt.hpp>
#include <brass/mir/module.hpp>
#include <brass/target/spirv_target.hpp>
#include <brass/verify/gpu_kernel_prover.hpp>
#include <brass/verify/gpu_proof_receipt.hpp>
#include <brass/verify/smt_equiv.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace brass::verify {

struct GpuTuneCandidate {
    std::string name;
    GpuOptOptions opt_opts{};
    std::function<bool(Function&, Module&)> custom_transform;
};

struct GpuTuneCandidateReport {
    std::string name;
    bool accepted = false;
    bool portable_ok = false;
    bool memory_safe = false;
    bool barrier_uniform = false;
    bool equiv_ok = true;
    double cost = 0.0;
    std::string reject_reason;
    GpuProofReceipt receipt{};
};

struct GpuTuneOptions {
    target::SpirvOptions spirv_opts{};
    uint32_t loop_unroll_bound = 2;
    uint32_t max_sat_conflicts = 4000;
    bool check_mir_equivalence = true;
    EquivOptions equiv_opts{};
};

struct GpuTuneResult {
    bool found = false;
    size_t best_index = SIZE_MAX;
    std::string best_name;
    double best_cost = 0.0;
    target::SpirvKernel best_spirv;
    GpuProofReceipt best_receipt{};
    std::vector<GpuTuneCandidateReport> reports;
};

using GpuTuneCostFn = std::function<double(const Function&, const target::SpirvKernel&)>;

GpuTuneResult tune_gpu_kernel_verified(
    const Function& ref_fn,
    const GpuKernelContract& contract,
    std::span<const GpuTuneCandidate> candidates,
    const GpuTuneOptions& opts = {},
    GpuTuneCostFn cost_fn = {});

} // namespace brass::verify

namespace brass {
using verify::GpuTuneCandidate;
using verify::GpuTuneCandidateReport;
using verify::GpuTuneCostFn;
using verify::GpuTuneOptions;
using verify::GpuTuneResult;
using verify::tune_gpu_kernel_verified;
} // namespace brass
