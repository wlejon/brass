#pragma once

#include <brass/mir/module.hpp>
#include <brass/verify/gpu_proof_receipt.hpp>
#include <brass/verify/smt_equiv.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace brass::verify {

/// One exported verification condition inside a proof-carrying compilation receipt bundle.
struct ProofBundleEntry {
    std::string stage;
    std::string function_name;
    std::string vc_name;
    ProofCertificateKind cert_kind = ProofCertificateKind::None;
    std::string cnf_file;  // relative path inside bundle directory (empty for ConstantFalse)
    std::string lrat_file; // relative path inside bundle directory (empty for ConstantFalse)
    Sha256Digest vc_smt2_sha256{};
    Sha256Digest cnf_sha256{};
    uint64_t proof_steps = 0;
    uint64_t proof_hints = 0;
};

/// Options controlling multi-tier end-to-end proof bundle export across MIR,
/// inductive loops, deopt/OSR guards, x64/ARM64 ISel, register allocation,
/// GC stack maps, machine-code emission, and bytecode.
struct FullPipelineProofBundleOptions {
    bool include_mir_end_to_end = true;
    bool try_loop_induction = true;
    bool include_deopt_guard = false;
    bool include_x64_isel = true;
    bool include_x64_regalloc = true;
    bool include_x64_emit = true;
    bool include_x64_stack_map = true;
    bool include_arm64_isel = true;
    bool include_arm64_regalloc = true;
    bool include_arm64_emit = true;
    bool include_arm64_stack_map = true;
    bool include_bytecode_emit = true;
    bool x64_avx = false;
    bool verify_zero_sat_certificates = true;
};

/// Outcome of `export_full_pipeline_proof_bundle`.
struct FullPipelineProofBundleReport {
    bool ok = false;
    std::string error;
    std::vector<ProofBundleEntry> entries;
    size_t functions_certified = 0;
    size_t tiers_certified = 0;
    size_t loop_inductive_certified = 0;
    size_t deopt_guards_certified = 0;
    size_t stack_maps_verified = 0;
    size_t lrat_vcs_exported = 0;
    uint64_t total_proof_steps = 0;
    uint64_t total_proof_hints = 0;
};

/// Export every VC of a verified `CertifiedMirEquivResult` into `bundle_dir`:
/// for each `LratSatProof` VC, writes canonical DIMACS `.cnf` and ASCII `.lrat`
/// files and appends a `ProofBundleEntry` to `out_entries`.
/// Fails if `cert` is not `ProvenEquivalent`, or if any `LratSatProof` VC lacks
/// retained proof clauses or fails SHA-256 consistency against its canonical CNF.
bool export_certified_equiv_bundle(
    const std::string& bundle_dir,
    const std::string& stage,
    const std::string& function_name,
    const CertifiedMirEquivResult& cert,
    std::vector<ProofBundleEntry>& out_entries,
    std::string* err_out = nullptr
);

/// Export all verified GPU MIR safety/barrier VCs (`gpu_mir_safety`) and
/// MIR <-> SPIR-V binary equivalence VCs (`gpu_mir_to_spirv`) from a
/// `GpuCertifiedBundle` into canonical DIMACS `.cnf` and ASCII `.lrat` files
/// inside `bundle_dir`, appending `ProofBundleEntry` records to `out_entries`.
/// Fails if `!bundle.proven`, if `require_spirv_equiv && !bundle.spirv_equiv_proven`,
/// if any SHA-256 digest or LRAT self-check fails, or if `require_lrat` is true
/// and any VC is not `LratSatProof`. Cleans up any files it created on write failure.
bool export_gpu_certified_bundle(
    const std::string& bundle_dir,
    const std::string& function_name,
    const GpuCertifiedBundle& bundle,
    std::vector<ProofBundleEntry>& out_entries,
    bool require_spirv_equiv = true,
    bool require_lrat = false,
    std::string* err_out = nullptr
);

/// Write a canonical JSON receipt (`manifest.json`) describing all exported proof
/// entries into `bundle_dir`.
bool write_proof_bundle_manifest(
    const std::string& bundle_dir,
    const std::vector<ProofBundleEntry>& entries,
    std::string* err_out = nullptr
);

/// Certify and export a self-contained multi-tier LRAT proof bundle across
/// `before_mod -> after_mod` and all enabled backend tiers (x64 ISel/RA/MC,
/// ARM64 ISel/RA/MC, FastInterpreter bytecode). When
/// `opts.verify_zero_sat_certificates` is true, re-checks every tier's
/// certificate with zero SAT search before writing any files or `manifest.json`.
FullPipelineProofBundleReport export_full_pipeline_proof_bundle(
    const Module& before_mod,
    const Module& after_mod,
    const std::string& bundle_dir,
    const FullPipelineProofBundleOptions& opts = {}
);

} // namespace brass::verify
