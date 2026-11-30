#pragma once

#include <brass/verify/gpu_kernel_prover.hpp>
#include <brass/verify/gpu_sandbox_instrument.hpp>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace brass::verify {

struct GpuProofReceipt {
    uint32_t schema_version = 1;
    uint64_t spirv_hash_lo = 0;
    uint64_t spirv_hash_hi = 0;
    uint64_t contract_hash_lo = 0;
    uint64_t contract_hash_hi = 0;
    uint64_t codegen_fp_hash = 0;
    uint8_t memory_status = 0;
    uint8_t barrier_status = 0;
    uint8_t hardening_tier = 0;
    uint32_t global_accesses_proven = 0;
    uint32_t shared_accesses_proven = 0;
    uint32_t alignments_proven = 0;
    uint32_t barriers_proven = 0;
    uint32_t clamped_accesses = 0;

    constexpr bool is_pure_proven() const noexcept {
        return memory_status == static_cast<uint8_t>(EquivStatus::ProvenEquivalent) &&
               barrier_status == static_cast<uint8_t>(EquivStatus::ProvenEquivalent) &&
               hardening_tier == static_cast<uint8_t>(HardeningTier::PureSmtZeroOverhead) &&
               clamped_accesses == 0;
    }
};

std::pair<uint64_t, uint64_t> hash_spirv_words(std::span<const uint32_t> words) noexcept;
std::pair<uint64_t, uint64_t> hash_gpu_contract(const GpuKernelContract& contract) noexcept;
uint64_t current_codegen_fingerprint_hash() noexcept;

GpuProofReceipt issue_gpu_proof_receipt(
    std::span<const uint32_t> spirv_words,
    const GpuKernelContract& contract,
    const GpuMemorySafetyResult& mem,
    const BarrierUniformityResult& bar,
    HardeningTier tier = HardeningTier::PureSmtZeroOverhead,
    uint32_t clamped_accesses = 0) noexcept;

bool verify_gpu_proof_receipt(
    const GpuProofReceipt& receipt,
    std::span<const uint32_t> spirv_words,
    const GpuKernelContract& contract,
    std::string* err_out = nullptr,
    bool require_pure_smt = false);

std::vector<uint8_t> serialize_gpu_proof_receipt(const GpuProofReceipt& receipt);
bool deserialize_gpu_proof_receipt(std::span<const uint8_t> bytes, GpuProofReceipt& out);

} // namespace brass::verify

namespace brass {
using verify::GpuProofReceipt;
using verify::current_codegen_fingerprint_hash;
using verify::deserialize_gpu_proof_receipt;
using verify::hash_gpu_contract;
using verify::hash_spirv_words;
using verify::issue_gpu_proof_receipt;
using verify::serialize_gpu_proof_receipt;
using verify::verify_gpu_proof_receipt;
} // namespace brass
