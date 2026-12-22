#pragma once

#include <brass/verify/smt_equiv.hpp>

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

/// Write a canonical JSON receipt (`manifest.json`) describing all exported proof
/// entries into `bundle_dir`.
bool write_proof_bundle_manifest(
    const std::string& bundle_dir,
    const std::vector<ProofBundleEntry>& entries,
    std::string* err_out = nullptr
);

} // namespace brass::verify
