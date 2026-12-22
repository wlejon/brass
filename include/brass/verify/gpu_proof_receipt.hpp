#pragma once

#include <brass/verify/bv_solver.hpp>
#include <brass/verify/gpu_kernel_prover.hpp>
#include <brass/verify/gpu_sandbox_instrument.hpp>
#include <brass/verify/sat_proof.hpp>
#include <brass/verify/verify_sha256.hpp>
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
    // Schema v2 proof-carrying certificate fields (0 in schema v1)
    uint64_t proof_bundle_hash_lo = 0;
    uint64_t proof_bundle_hash_hi = 0;
    uint32_t proof_count = 0;
    uint32_t checked_proof_steps = 0;

    constexpr bool is_pure_proven() const noexcept {
        return memory_status == static_cast<uint8_t>(EquivStatus::ProvenEquivalent) &&
               barrier_status == static_cast<uint8_t>(EquivStatus::ProvenEquivalent) &&
               hardening_tier == static_cast<uint8_t>(HardeningTier::PureSmtZeroOverhead) &&
               clamped_accesses == 0;
    }

    constexpr bool has_proof_bundle() const noexcept {
        return schema_version >= 2 && proof_count > 0;
    }
};

struct GpuProofBundle {
    GpuProofReceipt receipt{};
    std::vector<SatProof> sat_proofs;
};

/// One verification condition (VC) proof record bound to its exact SMT-LIB2
/// formula digest and bit-blasted DIMACS CNF SHA-256 digest.
struct GpuVcProofRecord {
    std::string vc_name;
    Sha256Digest vc_smt2_sha256{};
    Sha256Digest cnf_sha256{};
    ProofCertificateKind cert_kind = ProofCertificateKind::None;
    SatProof sat_proof;
};

/// VC-bound, SHA-256-digested proof-carrying GPU kernel safety bundle.
/// Unlike raw `GpuProofBundle`, `verify_gpu_mir_proof_bundle` re-derives every
/// expected VC and its bit-blasted CNF directly from `(mir_fn, contract, opts)`
/// (without running SAT search) and checks 1:1 SHA-256 correspondence with
/// every attached LRAT proof, preventing dummy-proof forgery.
struct GpuCertifiedBundle {
    GpuProofReceipt receipt{};
    Sha256Digest spirv_sha256{};
    Sha256Digest contract_sha256{};
    Sha256Digest prover_opts_sha256{};
    Sha256Digest vc_bundle_sha256{};
    std::vector<GpuVcProofRecord> vc_records;
    // Optional end-to-end MIR <-> SPIR-V binary equivalence proof records
    // populated by `issue_gpu_mir_spirv_proof_bundle` and verified with zero
    // SAT search by `verify_gpu_mir_spirv_proof_bundle`.
    Sha256Digest spirv_equiv_bundle_sha256{};
    std::vector<GpuVcProofRecord> spirv_equiv_records;
    bool spirv_equiv_proven = false;
    bool proven = false;
    std::string diagnostic;
};

std::pair<uint64_t, uint64_t> hash_spirv_words(std::span<const uint32_t> words) noexcept;
std::pair<uint64_t, uint64_t> hash_gpu_contract(const GpuKernelContract& contract) noexcept;
std::pair<uint64_t, uint64_t> hash_gpu_proof_bundle(std::span<const SatProof> proofs) noexcept;
Sha256Digest sha256_spirv_words(std::span<const uint32_t> words) noexcept;
Sha256Digest sha256_gpu_contract(const GpuKernelContract& contract) noexcept;
Sha256Digest sha256_gpu_prover_options(
    const GpuKernelContract& contract,
    const GpuProverOptions& opts) noexcept;
Sha256Digest sha256_gpu_vc_records(std::span<const GpuVcProofRecord> records) noexcept;
uint64_t current_codegen_fingerprint_hash() noexcept;

GpuProofReceipt issue_gpu_proof_receipt(
    std::span<const uint32_t> spirv_words,
    const GpuKernelContract& contract,
    const GpuMemorySafetyResult& mem,
    const BarrierUniformityResult& bar,
    HardeningTier tier = HardeningTier::PureSmtZeroOverhead,
    uint32_t clamped_accesses = 0) noexcept;

/// Issue a schema v2 proof-carrying GPU bundle that attaches one or more LRAT
/// SatProofs and binds their digest into the receipt header.
/// Note: this binds the bundle's integrity (non-cryptographic Hash128 digest);
/// verifying semantic correspondence between `spirv_words` and the attached
/// CNF verification conditions requires trusted issuance or VC re-derivation.
GpuProofBundle issue_gpu_proof_bundle(
    std::span<const uint32_t> spirv_words,
    const GpuKernelContract& contract,
    const GpuMemorySafetyResult& mem,
    const BarrierUniformityResult& bar,
    std::vector<SatProof> sat_proofs,
    HardeningTier tier = HardeningTier::PureSmtZeroOverhead,
    uint32_t clamped_accesses = 0);

bool verify_gpu_proof_receipt(
    const GpuProofReceipt& receipt,
    std::span<const uint32_t> spirv_words,
    const GpuKernelContract& contract,
    std::string* err_out = nullptr,
    bool require_pure_smt = false);

/// Verify a schema v2 GPU proof bundle: checks receipt header bindings,
/// proof-bundle digest integrity, and independently runs `verify_lrat_proof`
/// on every attached SatProof. Does NOT re-derive SPIR-V verification
/// conditions from `spirv_words` (see docs/formalization.md).
bool verify_gpu_proof_bundle(
    const GpuProofBundle& bundle,
    std::span<const uint32_t> spirv_words,
    const GpuKernelContract& contract,
    std::string* err_out = nullptr,
    bool require_pure_smt = false);

/// Extract all memory-safety & barrier VCs from `(mir_fn, contract, opts)`,
/// discharge every VC with `solve_nonzero_certified` (LRAT), and package a
/// SHA-256 VC-bound `GpuCertifiedBundle`.
GpuCertifiedBundle issue_gpu_mir_proof_bundle(
    const Function& mir_fn,
    std::span<const uint32_t> spirv_words,
    const GpuKernelContract& contract,
    const GpuProverOptions& opts);

/// Verify a VC-bound `GpuCertifiedBundle` in linear time (zero SAT search):
/// checks SHA-256 digests of SPIR-V, contract, and VC records; re-derives every
/// expected VC and its canonical DIMACS CNF SHA-256 from `(mir_fn, contract, opts)`;
/// enforces 1:1 VC correspondence; and independently runs `verify_lrat_proof`
/// on every LRAT record.
bool verify_gpu_mir_proof_bundle(
    const Function& mir_fn,
    const GpuCertifiedBundle& bundle,
    std::span<const uint32_t> spirv_words,
    const GpuKernelContract& contract,
    const GpuProverOptions& opts,
    std::string* err_out = nullptr);

/// Issue an end-to-end VC-bound `GpuCertifiedBundle` that certifies BOTH:
///   1. All MIR memory-safety, alignment, division-by-zero, and barrier VCs, AND
///   2. Symbolic equivalence between `mir_fn` and the decoded binary `spirv_words`
///      (structural validity + LRAT proofs for trace equivalence and completion).
GpuCertifiedBundle issue_gpu_mir_spirv_proof_bundle(
    const Function& mir_fn,
    std::span<const uint32_t> spirv_words,
    const GpuKernelContract& contract,
    const GpuProverOptions& opts);

/// Verify an end-to-end MIR + SPIR-V binary `GpuCertifiedBundle` in linear time
/// (zero SAT search): verifies all MIR safety/barrier VCs, decodes and structurally
/// validates `spirv_words`, re-derives the MIR <-> SPIR-V equivalence VCs and their
/// canonical DIMACS CNF SHA-256 digests, enforces 1:1 VC correspondence, and
/// independently runs `verify_lrat_proof` on every attached LRAT record.
bool verify_gpu_mir_spirv_proof_bundle(
    const Function& mir_fn,
    const GpuCertifiedBundle& bundle,
    std::span<const uint32_t> spirv_words,
    const GpuKernelContract& contract,
    const GpuProverOptions& opts,
    std::string* err_out = nullptr);

std::vector<uint8_t> serialize_gpu_proof_receipt(const GpuProofReceipt& receipt);
bool deserialize_gpu_proof_receipt(std::span<const uint8_t> bytes, GpuProofReceipt& out);

} // namespace brass::verify

namespace brass {
using verify::GpuCertifiedBundle;
using verify::GpuProofBundle;
using verify::GpuProofReceipt;
using verify::GpuVcProofRecord;
using verify::current_codegen_fingerprint_hash;
using verify::deserialize_gpu_proof_receipt;
using verify::hash_gpu_contract;
using verify::hash_gpu_proof_bundle;
using verify::hash_spirv_words;
using verify::issue_gpu_mir_proof_bundle;
using verify::issue_gpu_mir_spirv_proof_bundle;
using verify::issue_gpu_proof_bundle;
using verify::issue_gpu_proof_receipt;
using verify::serialize_gpu_proof_receipt;
using verify::sha256_gpu_contract;
using verify::sha256_gpu_prover_options;
using verify::sha256_gpu_vc_records;
using verify::sha256_spirv_words;
using verify::verify_gpu_mir_proof_bundle;
using verify::verify_gpu_mir_spirv_proof_bundle;
using verify::verify_gpu_proof_bundle;
using verify::verify_gpu_proof_receipt;
} // namespace brass
