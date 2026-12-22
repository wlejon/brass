#include <brass/verify/proof_bundle.hpp>
#include <brass/verify/sat_proof.hpp>
#include <brass/verify/verify_sha256.hpp>

#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <tuple>

namespace brass::verify {

namespace {

std::string sanitize_filename(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '_' || c == '-') out.push_back(static_cast<char>(c));
        else out.push_back('_');
    }
    return out.empty() ? "unnamed" : out;
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            std::ostringstream hex;
            hex << "\\u00" << std::hex << std::setw(2) << std::setfill('0') << static_cast<unsigned>(c);
            out += hex.str();
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

const char* cert_kind_name(ProofCertificateKind k) noexcept {
    switch (k) {
        case ProofCertificateKind::ConstantFalse:      return "ConstantFalse";
        case ProofCertificateKind::LratSatProof:       return "LratSatProof";
        case ProofCertificateKind::SimplexFarkasProof: return "SimplexFarkasProof";
        case ProofCertificateKind::SatModelVerified:   return "SatModelVerified";
        case ProofCertificateKind::HeuristicUnchecked: return "HeuristicUnchecked";
        case ProofCertificateKind::None:               return "None";
    }
    return "None";
}

bool write_text_file(const std::filesystem::path& p, const std::string& content, std::string* err_out) {
    std::ofstream f(p, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!f.is_open()) {
        if (err_out) *err_out = "failed to open output file: " + p.string();
        return false;
    }
    f.write(content.data(), static_cast<std::streamsize>(content.size()));
    f.flush();
    f.close();
    if (f.fail()) {
        if (err_out) *err_out = "failed writing/flushing output file: " + p.string();
        return false;
    }
    return true;
}

} // namespace

bool export_certified_equiv_bundle(
    const std::string& bundle_dir,
    const std::string& stage,
    const std::string& function_name,
    const CertifiedMirEquivResult& cert,
    std::vector<ProofBundleEntry>& out_entries,
    std::string* err_out) {

    if (!cert.is_equivalent() || !cert.independently_verified) {
        if (err_out) *err_out = "cannot export proof bundle for unverified or non-equivalent result";
        return false;
    }
    if (cert.vcs.empty()) {
        if (err_out) *err_out = "certified result contains no verification conditions";
        return false;
    }

    // Stage and validate EVERY VC before creating files or mutating `out_entries`.
    struct StagedVc {
        ProofBundleEntry entry;
        std::string cnf_text;
        std::string lrat_text;
    };
    std::vector<StagedVc> staged;
    staged.reserve(cert.vcs.size());

    for (size_t vi = 0; vi < cert.vcs.size(); ++vi) {
        const MirEquivVcRecord& vc = cert.vcs[vi];
        if (!vc.independently_verified) {
            if (err_out) *err_out = "VC '" + vc.vc_name + "' is not marked independently_verified";
            return false;
        }
        if (vc.vc_smt2_sha256.is_zero()) {
            if (err_out) *err_out = "VC '" + vc.vc_name + "' is missing vc_smt2_sha256";
            return false;
        }

        StagedVc item;
        item.entry.stage = stage;
        item.entry.function_name = function_name;
        item.entry.vc_name = vc.vc_name;
        item.entry.cert_kind = vc.cert_kind;
        item.entry.vc_smt2_sha256 = vc.vc_smt2_sha256;
        item.entry.cnf_sha256 = vc.cnf_sha256;
        item.entry.proof_steps = vc.proof_steps_checked;
        item.entry.proof_hints = vc.proof_hints_checked;

        if (vc.cert_kind == ProofCertificateKind::LratSatProof) {
            if (!vc.sat_proof.assumption_clauses.empty()) {
                if (err_out) *err_out = "VC '" + vc.vc_name + "' LRAT certificate must not carry assumption clauses";
                return false;
            }
            if (vc.sat_proof.original_clauses.empty() || vc.sat_proof.steps.empty()) {
                if (err_out) {
                    *err_out = "VC '" + vc.vc_name + "' missing retained SAT proof payload (set retain_sat_proof=true)";
                }
                return false;
            }
            if (vc.cnf_sha256.is_zero()) {
                if (err_out) *err_out = "VC '" + vc.vc_name + "' LRAT certificate is missing cnf_sha256";
                return false;
            }
            const SatProof canon = canonicalize_sat_proof(vc.sat_proof);
            const SatProofCheckResult lrat_check = verify_lrat_proof(canon);
            if (!lrat_check.valid) {
                if (err_out) *err_out = "VC '" + vc.vc_name + "' LRAT proof failed check: " + lrat_check.diagnostic;
                return false;
            }
            if (lrat_check.steps_checked != vc.proof_steps_checked ||
                lrat_check.hints_checked != vc.proof_hints_checked) {
                if (err_out) *err_out = "VC '" + vc.vc_name + "' LRAT proof step/hint counts mismatch";
                return false;
            }
            item.cnf_text = export_dimacs_cnf(canon);
            item.lrat_text = export_lrat(canon);
            const Sha256Digest actual_cnf_sha = sha256_string(item.cnf_text);
            if (actual_cnf_sha != vc.cnf_sha256) {
                if (err_out) *err_out = "VC '" + vc.vc_name + "' exported CNF SHA-256 mismatch";
                return false;
            }
            const size_t idx = out_entries.size() + vi;
            const std::string stem = std::to_string(idx) + "_" + sanitize_filename(stage) + "_" +
                                     sanitize_filename(function_name) + "_" + sanitize_filename(vc.vc_name);
            item.entry.cnf_file = stem + ".cnf";
            item.entry.lrat_file = stem + ".lrat";
        } else if (vc.cert_kind == ProofCertificateKind::ConstantFalse) {
            if (!vc.cnf_sha256.is_zero() || vc.proof_steps_checked != 0 || vc.proof_hints_checked != 0 ||
                !vc.sat_proof.original_clauses.empty() || !vc.sat_proof.assumption_clauses.empty() ||
                !vc.sat_proof.steps.empty()) {
                if (err_out) {
                    *err_out = "VC '" + vc.vc_name + "' ConstantFalse carries unexpected CNF/SAT proof payload";
                }
                return false;
            }
        } else {
            if (err_out) {
                *err_out = "VC '" + vc.vc_name + "' has non-LRAT/non-ConstantFalse certificate kind " +
                           std::string(cert_kind_name(vc.cert_kind));
            }
            return false;
        }
        staged.push_back(std::move(item));
    }

    std::error_code ec;
    std::filesystem::path dir(bundle_dir);
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        if (err_out) *err_out = "failed to create proof bundle directory '" + bundle_dir + "': " + ec.message();
        return false;
    }

    for (const auto& item : staged) {
        if (item.entry.cert_kind == ProofCertificateKind::LratSatProof) {
            if (!write_text_file(dir / item.entry.cnf_file, item.cnf_text, err_out)) return false;
            if (!write_text_file(dir / item.entry.lrat_file, item.lrat_text, err_out)) return false;
        }
    }
    for (auto& item : staged) out_entries.push_back(std::move(item.entry));
    return true;
}

bool write_proof_bundle_manifest(
    const std::string& bundle_dir,
    const std::vector<ProofBundleEntry>& entries,
    std::string* err_out) {

    std::error_code ec;
    std::filesystem::path dir(bundle_dir);
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        if (err_out) *err_out = "failed to create proof bundle directory '" + bundle_dir + "': " + ec.message();
        return false;
    }

    std::ostringstream os;
    os << "{\n  \"format\": \"brass-proof-bundle-v1\",\n  \"entries\": [\n";
    for (size_t i = 0; i < entries.size(); ++i) {
        const ProofBundleEntry& e = entries[i];
        os << "    {\n"
           << "      \"stage\": \"" << json_escape(e.stage) << "\",\n"
           << "      \"function\": \"" << json_escape(e.function_name) << "\",\n"
           << "      \"vc\": \"" << json_escape(e.vc_name) << "\",\n"
           << "      \"cert_kind\": \"" << cert_kind_name(e.cert_kind) << "\",\n"
           << "      \"cnf_file\": \"" << json_escape(e.cnf_file) << "\",\n"
           << "      \"lrat_file\": \"" << json_escape(e.lrat_file) << "\",\n"
           << "      \"vc_smt2_sha256\": \"" << e.vc_smt2_sha256.hex() << "\",\n"
           << "      \"cnf_sha256\": \"" << e.cnf_sha256.hex() << "\",\n"
           << "      \"proof_steps\": " << e.proof_steps << ",\n"
           << "      \"proof_hints\": " << e.proof_hints << "\n"
           << "    }" << (i + 1 < entries.size() ? "," : "") << "\n";
    }
    os << "  ]\n}\n";
    return write_text_file(dir / "manifest.json", os.str(), err_out);
}

} // namespace brass::verify
