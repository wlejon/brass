#include <brass/verify/proof_bundle.hpp>
#include <brass/codegen/emit_context.hpp>
#include <brass/codegen/linear_scan.hpp>
#include <brass/codegen/live_range.hpp>
#include <brass/core/parallel_for.hpp>
#include <brass/target/aarch64/aarch64_emit.hpp>
#include <brass/target/aarch64/aarch64_isel.hpp>
#include <brass/target/calling_conv.hpp>
#include <brass/target/target.hpp>
#include <brass/target/x64/x64_isel.hpp>
#include <brass/verify/bytecode_equiv.hpp>
#include <brass/verify/mc_equiv.hpp>
#include <brass/verify/regalloc_verify.hpp>
#include <brass/verify/sat_proof.hpp>
#include <brass/verify/verify_sha256.hpp>
#include <brass/vm/bytecode.hpp>
#include <brass/vm/bytecode_compiler.hpp>

#include <cctype>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <tuple>
#include <unordered_map>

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

struct StagedVc {
    ProofBundleEntry entry;
    std::string cnf_text;
    std::string lrat_text;
};

// One query's entry and files, its proof checked once more.
bool stage_vc(const std::string& stage, const std::string& function_name, const MirEquivVcRecord& vc,
              size_t idx, StagedVc& item, std::string* err_out) {
    if (!vc.independently_verified) {
        if (err_out) *err_out = "VC '" + vc.vc_name + "' is not marked independently_verified";
        return false;
    }
    if (vc.vc_smt2_sha256.is_zero()) {
        if (err_out) *err_out = "VC '" + vc.vc_name + "' is missing vc_smt2_sha256";
        return false;
    }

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
    return true;
}

bool stage_certified_equiv_vcs(
    const std::string& stage,
    const std::string& function_name,
    const CertifiedMirEquivResult& cert,
    size_t base_index,
    std::vector<StagedVc>& out_staged,
    std::string* err_out) {

    if (!cert.is_equivalent() || !cert.independently_verified) {
        if (err_out) *err_out = "cannot export proof bundle for unverified or non-equivalent result";
        return false;
    }
    if (cert.vcs.empty()) {
        if (err_out) *err_out = "certified result contains no verification conditions";
        return false;
    }

    std::vector<StagedVc> local_staged(cert.vcs.size());
    std::vector<std::string> errors(cert.vcs.size());
    std::vector<size_t> order(cert.vcs.size());
    for (size_t vi = 0; vi < order.size(); ++vi) order[vi] = vi;
    parallel_for_each(order, order.size() < 4 ? 1 : resolve_thread_count(0), [&](size_t vi) {
        if (!stage_vc(stage, function_name, cert.vcs[vi], base_index + vi, local_staged[vi], &errors[vi]) &&
            errors[vi].empty()) {
            errors[vi] = "VC '" + cert.vcs[vi].vc_name + "' could not be exported";
        }
    });
    for (std::string& error : errors) {
        if (error.empty()) continue;
        if (err_out) *err_out = std::move(error);
        return false;
    }

    for (auto& item : local_staged) out_staged.push_back(std::move(item));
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

    std::vector<StagedVc> staged;
    if (!stage_certified_equiv_vcs(stage, function_name, cert, out_entries.size(), staged, err_out)) {
        return false;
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

bool export_gpu_certified_bundle(
    const std::string& bundle_dir,
    const std::string& function_name,
    const GpuCertifiedBundle& bundle,
    std::vector<ProofBundleEntry>& out_entries,
    bool require_spirv_equiv,
    bool require_lrat,
    std::string* err_out) {

    if (bundle_dir.empty()) {
        if (err_out) *err_out = "proof bundle directory must not be empty";
        return false;
    }
    if (function_name.empty()) {
        if (err_out) *err_out = "GPU proof bundle function name must not be empty";
        return false;
    }
    if (!bundle.proven) {
        if (err_out) *err_out = "cannot export unverified GpuCertifiedBundle";
        return false;
    }
    if (bundle.spirv_sha256.is_zero() || bundle.contract_sha256.is_zero() ||
        bundle.prover_opts_sha256.is_zero()) {
        if (err_out) *err_out = "GpuCertifiedBundle is missing required spirv/contract/prover_opts SHA-256 digest";
        return false;
    }
    if (!bundle.receipt.is_pure_proven()) {
        if (err_out) *err_out = "GpuCertifiedBundle receipt is not pure SMT proven";
        return false;
    }
    if (bundle.vc_bundle_sha256 != sha256_gpu_vc_records(bundle.vc_records)) {
        if (err_out) *err_out = "GpuCertifiedBundle vc_bundle_sha256 mismatch";
        return false;
    }
    if (bundle.spirv_equiv_proven != !bundle.spirv_equiv_records.empty()) {
        if (err_out) *err_out = "GpuCertifiedBundle has inconsistent spirv_equiv_proven flag and spirv_equiv_records";
        return false;
    }
    if (require_spirv_equiv && !bundle.spirv_equiv_proven) {
        if (err_out) *err_out = "GpuCertifiedBundle does not carry verified MIR<->SPIR-V equivalence VCs";
        return false;
    }
    if (!bundle.spirv_equiv_records.empty()) {
        if (bundle.spirv_equiv_bundle_sha256.is_zero() ||
            bundle.spirv_equiv_bundle_sha256 != sha256_gpu_vc_records(bundle.spirv_equiv_records)) {
            if (err_out) *err_out = "GpuCertifiedBundle spirv_equiv_bundle_sha256 mismatch";
            return false;
        }
    }
    if (bundle.vc_records.empty() && bundle.spirv_equiv_records.empty()) {
        if (err_out) *err_out = "GpuCertifiedBundle contains zero verification conditions";
        return false;
    }

    uint32_t vc_lrat_count = 0;
    for (const auto& rec : bundle.vc_records) {
        if (rec.cert_kind == ProofCertificateKind::LratSatProof) ++vc_lrat_count;
    }
    if (bundle.receipt.proof_count != vc_lrat_count) {
        if (err_out) *err_out = "GpuCertifiedBundle receipt proof_count does not match MIR safety LRAT records";
        return false;
    }

    std::vector<StagedVc> staged;
    auto stage_records = [&](const std::string& stage,
                             const std::vector<GpuVcProofRecord>& records) -> bool {
        for (const auto& rec : records) {
            if (rec.vc_name.empty()) {
                if (err_out) *err_out = "GPU VC record has empty vc_name";
                return false;
            }
            if (rec.vc_smt2_sha256.is_zero()) {
                if (err_out) *err_out = "GPU VC '" + rec.vc_name + "' is missing vc_smt2_sha256";
                return false;
            }
            StagedVc item;
            item.entry.stage = stage;
            item.entry.function_name = function_name;
            item.entry.vc_name = rec.vc_name;
            item.entry.cert_kind = rec.cert_kind;
            item.entry.vc_smt2_sha256 = rec.vc_smt2_sha256;
            item.entry.cnf_sha256 = rec.cnf_sha256;

            if (rec.cert_kind == ProofCertificateKind::LratSatProof) {
                if (!rec.sat_proof.assumption_clauses.empty()) {
                    if (err_out) *err_out = "GPU VC '" + rec.vc_name + "' must not carry assumption clauses";
                    return false;
                }
                if (rec.sat_proof.original_clauses.empty() || rec.sat_proof.steps.empty()) {
                    if (err_out) *err_out = "GPU VC '" + rec.vc_name + "' missing retained SAT proof payload";
                    return false;
                }
                if (rec.cnf_sha256.is_zero()) {
                    if (err_out) *err_out = "GPU VC '" + rec.vc_name + "' LRAT record missing cnf_sha256";
                    return false;
                }
                const SatProof canon = canonicalize_sat_proof(rec.sat_proof);
                const SatProofCheckResult lrat_check = verify_lrat_proof(canon);
                if (!lrat_check.valid) {
                    if (err_out) *err_out = "GPU VC '" + rec.vc_name + "' LRAT check failed: " + lrat_check.diagnostic;
                    return false;
                }
                item.cnf_text = export_dimacs_cnf(canon);
                item.lrat_text = export_lrat(canon);
                if (sha256_string(item.cnf_text) != rec.cnf_sha256) {
                    if (err_out) *err_out = "GPU VC '" + rec.vc_name + "' exported CNF SHA-256 mismatch";
                    return false;
                }
                item.entry.proof_steps = lrat_check.steps_checked;
                item.entry.proof_hints = lrat_check.hints_checked;
                const size_t idx = out_entries.size() + staged.size();
                const std::string stem = std::to_string(idx) + "_" + sanitize_filename(stage) + "_" +
                                         sanitize_filename(function_name) + "_" + sanitize_filename(rec.vc_name);
                item.entry.cnf_file = stem + ".cnf";
                item.entry.lrat_file = stem + ".lrat";
            } else if (rec.cert_kind == ProofCertificateKind::ConstantFalse) {
                if (require_lrat) {
                    if (err_out) *err_out = "GPU VC '" + rec.vc_name + "' is ConstantFalse (rejected by require_lrat)";
                    return false;
                }
                if (!rec.cnf_sha256.is_zero() || !rec.sat_proof.original_clauses.empty() ||
                    !rec.sat_proof.assumption_clauses.empty() || !rec.sat_proof.steps.empty()) {
                    if (err_out) *err_out = "GPU VC '" + rec.vc_name + "' ConstantFalse carries unexpected payload";
                    return false;
                }
                item.entry.proof_steps = 0;
                item.entry.proof_hints = 0;
            } else {
                if (err_out) {
                    *err_out = "GPU VC '" + rec.vc_name + "' has non-exportable certificate kind " +
                               std::string(cert_kind_name(rec.cert_kind));
                }
                return false;
            }
            staged.push_back(std::move(item));
        }
        return true;
    };

    if (!stage_records("gpu_mir_safety", bundle.vc_records)) return false;
    if (bundle.spirv_equiv_proven && !bundle.spirv_equiv_records.empty()) {
        if (!stage_records("gpu_mir_to_spirv", bundle.spirv_equiv_records)) return false;
    }

    std::error_code ec;
    const std::filesystem::path dir(bundle_dir);
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        if (err_out) *err_out = "failed to create proof bundle directory '" + bundle_dir + "': " + ec.message();
        return false;
    }

    std::vector<std::filesystem::path> written;
    auto rollback = [&]() {
        std::error_code rm_ec;
        for (const auto& p : written) std::filesystem::remove(p, rm_ec);
    };

    for (const auto& item : staged) {
        if (item.entry.cert_kind == ProofCertificateKind::LratSatProof) {
            const auto cp = dir / item.entry.cnf_file;
            const auto lp = dir / item.entry.lrat_file;
            written.push_back(cp);
            if (!write_text_file(cp, item.cnf_text, err_out)) { rollback(); return false; }
            written.push_back(lp);
            if (!write_text_file(lp, item.lrat_text, err_out)) { rollback(); return false; }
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

namespace {

std::unique_ptr<codegen::LirFunction> clone_lir_for_bundle(const codegen::LirFunction& fn) {
    auto copy = std::make_unique<codegen::LirFunction>();
    copy->name = fn.name;
    copy->return_type = fn.return_type;
    copy->calling_conv = fn.calling_conv;
    copy->vreg_table = fn.vreg_table;
    copy->frame = fn.frame;
    copy->resume_entries = fn.resume_entries;
    copy->reserved_gprs = fn.reserved_gprs;
    copy->forced_saved_gprs = fn.forced_saved_gprs;
    copy->pinned_constants = fn.pinned_constants;
    copy->clear_dead_roots_at_calls = fn.clear_dead_roots_at_calls;
    copy->loop_depths_computed = fn.loop_depths_computed;
    copy->x64_avx = fn.x64_avx;
    copy->allow_tail_calls = fn.allow_tail_calls;

    std::unordered_map<uint32_t, codegen::LirBlock*> id_map;
    for (const auto& blk : fn.blocks) {
        if (!blk) continue;
        auto cloned = std::make_unique<codegen::LirBlock>(blk->id, blk->name);
        cloned->loop_depth = blk->loop_depth;
        cloned->is_landing_pad = blk->is_landing_pad;
        cloned->cold = blk->cold;
        cloned->rotated_loop_top = blk->rotated_loop_top;
        cloned->rotated_loop_test = blk->rotated_loop_test;
        for (const auto& inst : blk->instructions) {
            if (inst) cloned->append_inst(std::make_unique<codegen::LirInst>(*inst));
        }
        id_map[cloned->id] = cloned.get();
        copy->blocks.push_back(std::move(cloned));
    }
    for (const auto& blk : fn.blocks) {
        if (!blk) continue;
        auto src_it = id_map.find(blk->id);
        if (src_it == id_map.end()) continue;
        for (const codegen::LirBlock* succ : blk->successors) {
            if (succ && id_map.count(succ->id)) codegen::link_blocks(*src_it->second, *id_map[succ->id]);
        }
    }
    return copy;
}

bool has_loop_backedge(const Function& fn) {
    const auto& blocks = fn.blocks();
    const size_t n = blocks.size();
    if (n == 0) return false;
    std::unordered_map<const BasicBlock*, size_t> idx;
    idx.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (blocks[i]) idx.emplace(blocks[i], i);
    }
    std::vector<uint8_t> color(n, 0);
    struct Frame {
        size_t node = 0;
        SuccessorList succs;
        size_t next = 0;
    };
    std::vector<Frame> stack;
    for (size_t start = 0; start < n; ++start) {
        if (color[start] != 0 || !blocks[start]) continue;
        color[start] = 1;
        stack.push_back(Frame{start, blocks[start]->successors(), 0});
        while (!stack.empty()) {
            Frame& top = stack.back();
            if (top.next >= top.succs.size()) {
                color[top.node] = 2;
                stack.pop_back();
                continue;
            }
            BasicBlock* succ = top.succs[top.next++];
            if (!succ) continue;
            auto it = idx.find(succ);
            if (it == idx.end()) continue;
            const size_t v = it->second;
            if (color[v] == 1) return true;
            if (color[v] == 0) {
                color[v] = 1;
                stack.push_back(Frame{v, blocks[v]->successors(), 0});
            }
        }
    }
    return false;
}

bool has_mir_guard(const Function& fn) {
    for (const BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (const Instruction* inst = bb->head(); inst; inst = inst->next()) {
            if (inst->opcode() == Opcode::guard) return true;
        }
    }
    return false;
}

} // namespace

FullPipelineProofBundleReport export_full_pipeline_proof_bundle(
    const Module& before_mod,
    const Module& after_mod,
    const std::string& bundle_dir,
    const FullPipelineProofBundleOptions& opts) {

    FullPipelineProofBundleReport rep;
    if (bundle_dir.empty()) {
        rep.error = "proof bundle output directory must not be empty";
        return rep;
    }

    // Invalidate any pre-existing manifest.json upfront so a failed export can
    // never leave stale previously-verified receipts behind.
    {
        std::error_code rm_ec;
        std::filesystem::remove(std::filesystem::path(bundle_dir) / "manifest.json", rm_ec);
    }

    const bool any_x64 = opts.include_x64_isel || opts.include_x64_regalloc || opts.include_x64_emit ||
                         opts.include_x64_stack_map;
    const bool any_arm64 = opts.include_arm64_isel || opts.include_arm64_regalloc || opts.include_arm64_emit ||
                           opts.include_arm64_stack_map;
    const bool any_vc_tier = opts.include_mir_end_to_end || opts.include_deopt_guard ||
                             opts.include_x64_isel || opts.include_x64_regalloc || opts.include_x64_emit ||
                             opts.include_arm64_isel || opts.include_arm64_regalloc || opts.include_arm64_emit ||
                             opts.include_bytecode_emit;
    if (!any_vc_tier) {
        rep.error = "no proof bundle verification tiers enabled";
        return rep;
    }

    CertifiedMirEquivOptions bopts;
    bopts.raw_no_rewrite = true;
    bopts.prefer_lrat_only = true;
    bopts.retain_sat_proof = true;

    auto fail = [&](std::string msg) -> FullPipelineProofBundleReport {
        rep.ok = false;
        rep.error = std::move(msg);
        rep.entries.clear();
        return rep;
    };

    // Stage ALL tiers & functions in memory before touching disk (atomic bundle commit).
    std::vector<StagedVc> all_staged;
    auto stage_tier = [&](const std::string& stage,
                          const std::string& fn_name,
                          const CertifiedMirEquivResult& cert,
                          bool zero_sat_ok,
                          const std::string& zero_sat_err) -> bool {
        if (!cert.is_equivalent()) {
            rep.error = "tier '" + stage + "' certification failed for @" + fn_name + ": " + cert.equiv.diagnostic;
            return false;
        }
        if (opts.verify_zero_sat_certificates && !zero_sat_ok) {
            rep.error = "tier '" + stage + "' zero-SAT certificate recheck failed for @" + fn_name + ": " +
                        zero_sat_err;
            return false;
        }
        std::string berr;
        if (!stage_certified_equiv_vcs(stage, fn_name, cert, all_staged.size(), all_staged, &berr)) {
            rep.error = "tier '" + stage + "' bundle export failed for @" + fn_name + ": " + berr;
            return false;
        }
        rep.tiers_certified += 1;
        return true;
    };

    std::vector<std::pair<const Function*, const Function*>> fn_pairs;
    const bool need_before_pairs = opts.include_mir_end_to_end || opts.include_deopt_guard;
    if (need_before_pairs) {
        for (const Function* fb : before_mod.functions()) {
            if (!fb || fb->blocks().empty()) continue;
            const Function* fa = after_mod.get_function(fb->name());
            if (!fa || fa->blocks().empty()) {
                return fail("proof bundle certification failed: function @" + std::string(fb->name()) +
                            " was removed or emptied during optimization");
            }
            if (fb->param_types() != fa->param_types() || fb->return_type() != fa->return_type()) {
                return fail("proof bundle certification failed: function @" + std::string(fb->name()) +
                            " changed signature during optimization");
            }
            fn_pairs.emplace_back(fb, fa);
        }
        // Reject newly-added defined functions in after_mod so no uncertified code can slip through.
        for (const Function* fa : after_mod.functions()) {
            if (!fa || fa->blocks().empty()) continue;
            const Function* fb = before_mod.get_function(fa->name());
            if (!fb || fb->blocks().empty()) {
                return fail("proof bundle certification failed: newly-added defined function @" +
                            std::string(fa->name()) + " has no counterpart in pre-optimization module");
            }
        }
    } else {
        for (const Function* fa : after_mod.functions()) {
            if (!fa || fa->blocks().empty()) continue;
            fn_pairs.emplace_back(nullptr, fa);
        }
    }

    if (fn_pairs.empty()) {
        return fail("proof bundle module contains no defined functions");
    }

    try {
        for (const auto& [fb, fa] : fn_pairs) {
            const std::string fname(fa->name());

            const bool use_deopt_guard = opts.include_deopt_guard && fb != nullptr &&
                                         has_mir_guard(*fa) && !has_mir_guard(*fb);
            if (use_deopt_guard) {
                CertifiedMirEquivResult cert = verify_deopt_guard_equivalence_certified(*fa, *fb, bopts);
                std::string zerr;
                const bool zok = !opts.verify_zero_sat_certificates ||
                                 (cert.is_equivalent() &&
                                  verify_deopt_guard_certificate(*fa, *fb, cert, bopts, &zerr));
                if (!stage_tier("deopt_guard", fname, cert, zok, zerr)) return fail(rep.error);
                rep.deopt_guards_certified += 1;
            } else if (opts.include_mir_end_to_end) {
                CertifiedMirEquivResult cert = verify_mir_equivalence_certified(*fb, *fa, bopts);
                bool used_loop_induction = false;
                if (!cert.is_equivalent() && !cert.equiv.is_counterexample() &&
                    opts.try_loop_induction && (has_loop_backedge(*fb) || has_loop_backedge(*fa))) {
                    CertifiedMirEquivResult lcert = verify_mir_loop_equivalence_certified(*fb, *fa, bopts);
                    if (lcert.is_equivalent() || lcert.equiv.is_counterexample()) {
                        cert = std::move(lcert);
                        used_loop_induction = cert.is_equivalent();
                    }
                }
                std::string zerr;
                const bool zok = !opts.verify_zero_sat_certificates ||
                                 (cert.is_equivalent() &&
                                  (used_loop_induction
                                       ? verify_mir_loop_equivalence_certificate(*fb, *fa, cert, bopts, &zerr)
                                       : verify_mir_equivalence_certificate(*fb, *fa, cert, bopts, &zerr)));
                if (!stage_tier("mir_end_to_end", fname, cert, zok, zerr)) return fail(rep.error);
                if (used_loop_induction) rep.loop_inductive_certified += 1;
            } else if (opts.include_deopt_guard) {
                if (fb == nullptr) {
                    return fail("deopt_guard tier requires pre-optimization baseline for @" + fname);
                }
                if (!has_mir_guard(*fa)) {
                    return fail("deopt_guard tier expected guard instruction in @" + fname);
                }
                return fail("deopt_guard tier cannot certify doubly-guarded @" + fname +
                            " when include_mir_end_to_end=false");
            }

            if (any_x64) {
                const CallingConvention cc = CallingConvention::sysv64();
                x64::X64ISel isel(Target::x64_linux(), cc);
                isel.set_callee_module(&after_mod);
                isel.set_avx(opts.x64_avx);
                auto lir_fn = isel.lower(*fa);
                if (!lir_fn) return fail("x64 ISel returned null for @" + fname);
                lir_fn->sort_blocks_rpo();

                if (opts.include_x64_isel) {
                    CertifiedMirEquivResult cert = verify_x64_isel_equivalence_certified(*fa, *lir_fn, bopts);
                    std::string zerr;
                    const bool zok = !opts.verify_zero_sat_certificates ||
                                     (cert.is_equivalent() &&
                                      verify_x64_isel_certificate(*fa, *lir_fn, cert, bopts, &zerr));
                    if (!stage_tier("x64_isel", fname, cert, zok, zerr)) return fail(rep.error);
                }

                const bool need_x64_ra = opts.include_x64_regalloc || opts.include_x64_emit ||
                                         opts.include_x64_stack_map;
                if (need_x64_ra) {
                    std::unique_ptr<codegen::LirFunction> pre_ra;
                    if (opts.include_x64_regalloc || opts.include_x64_stack_map) {
                        pre_ra = clone_lir_for_bundle(*lir_fn);
                    }
                    codegen::LivenessAnalysis live(*lir_fn);
                    live.run();
                    codegen::run_linear_scan_regalloc(*lir_fn, live, cc);

                    if (opts.include_x64_stack_map) {
                        RegallocVerifyReport gc_rep = verify_gc_root_liveness_independent(*pre_ra, *lir_fn, cc);
                        if (!gc_rep.ok) {
                            return fail("x64 GC root liveness check failed for @" + fname + ": " +
                                        gc_rep.format_summary());
                        }
                        rep.stack_maps_verified += 1;
                    }
                    if (opts.include_x64_regalloc) {
                        CertifiedMirEquivResult cert =
                            verify_x64_regalloc_equivalence_certified(*fa, *pre_ra, *lir_fn, bopts);
                        std::string zerr;
                        const bool zok = !opts.verify_zero_sat_certificates ||
                                         (cert.is_equivalent() &&
                                          verify_x64_regalloc_certificate(*fa, *pre_ra, *lir_fn, cert, bopts, &zerr));
                        if (!stage_tier("x64_regalloc", fname, cert, zok, zerr)) return fail(rep.error);
                    }
                    if (opts.include_x64_emit || opts.include_x64_stack_map) {
                        codegen::CompilationResult cr = codegen::compile_lir_to_x64(*lir_fn, Target::x64_linux());
                        const auto& bytes = cr.code_buffer.bytes();
                        if (bytes.empty()) return fail("x64 machine-code emitter returned empty bytes for @" + fname);
                        if (opts.include_x64_stack_map) {
                            RegallocVerifyReport sm_rep =
                                verify_emitted_stack_map(*lir_fn, cr.stack_map, cc, &cr.frame_info);
                            if (!sm_rep.ok) {
                                return fail("x64 emitted stack map verification failed for @" + fname + ": " +
                                            sm_rep.format_summary());
                            }
                            rep.stack_maps_verified += 1;
                        }
                        if (opts.include_x64_emit) {
                            CertifiedMirEquivResult cert =
                                verify_x64_mc_equivalence_certified(*fa, *lir_fn, bytes, bopts);
                            std::string zerr;
                            const bool zok = !opts.verify_zero_sat_certificates ||
                                             (cert.is_equivalent() &&
                                              verify_x64_mc_certificate(*fa, *lir_fn, bytes, cert, bopts, &zerr));
                            if (!stage_tier("x64_emit", fname, cert, zok, zerr)) return fail(rep.error);
                        }
                    }
                }
            }

            if (any_arm64) {
                const CallingConvention cc = CallingConvention::apple_aapcs64();
                aarch64::AArch64ISel isel(Target::aarch64_macos(), cc);
                isel.set_callee_module(&after_mod);
                auto lir_fn = isel.lower(*fa);
                if (!lir_fn) return fail("AArch64 ISel returned null for @" + fname);
                lir_fn->sort_blocks_rpo();

                if (opts.include_arm64_isel) {
                    CertifiedMirEquivResult cert = verify_arm64_isel_equivalence_certified(*fa, *lir_fn, bopts);
                    std::string zerr;
                    const bool zok = !opts.verify_zero_sat_certificates ||
                                     (cert.is_equivalent() &&
                                      verify_arm64_isel_certificate(*fa, *lir_fn, cert, bopts, &zerr));
                    if (!stage_tier("arm64_isel", fname, cert, zok, zerr)) return fail(rep.error);
                }

                const bool need_arm64_ra = opts.include_arm64_regalloc || opts.include_arm64_emit ||
                                           opts.include_arm64_stack_map;
                if (need_arm64_ra) {
                    std::unique_ptr<codegen::LirFunction> pre_ra;
                    if (opts.include_arm64_regalloc || opts.include_arm64_stack_map) {
                        pre_ra = clone_lir_for_bundle(*lir_fn);
                    }
                    codegen::LivenessAnalysis live(*lir_fn);
                    live.run();
                    codegen::run_linear_scan_regalloc(*lir_fn, live, cc);

                    if (opts.include_arm64_stack_map) {
                        RegallocVerifyReport gc_rep = verify_gc_root_liveness_independent(*pre_ra, *lir_fn, cc);
                        if (!gc_rep.ok) {
                            return fail("AArch64 GC root liveness check failed for @" + fname + ": " +
                                        gc_rep.format_summary());
                        }
                        rep.stack_maps_verified += 1;
                    }
                    if (opts.include_arm64_regalloc) {
                        CertifiedMirEquivResult cert =
                            verify_arm64_regalloc_equivalence_certified(*fa, *pre_ra, *lir_fn, bopts);
                        std::string zerr;
                        const bool zok = !opts.verify_zero_sat_certificates ||
                                         (cert.is_equivalent() &&
                                          verify_arm64_regalloc_certificate(*fa, *pre_ra, *lir_fn, cert, bopts, &zerr));
                        if (!stage_tier("arm64_regalloc", fname, cert, zok, zerr)) return fail(rep.error);
                    }
                    if (opts.include_arm64_emit || opts.include_arm64_stack_map) {
                        aarch64::AArch64CompilationResult cr =
                            aarch64::compile_lir_to_aarch64(*lir_fn, Target::aarch64_macos());
                        const auto& bytes = cr.code_buffer.bytes();
                        if (bytes.empty()) {
                            return fail("AArch64 machine-code emitter returned empty bytes for @" + fname);
                        }
                        if (opts.include_arm64_stack_map) {
                            RegallocVerifyReport sm_rep =
                                verify_emitted_stack_map(*lir_fn, cr.stack_map, cc, nullptr);
                            if (!sm_rep.ok) {
                                return fail("AArch64 emitted stack map verification failed for @" + fname + ": " +
                                            sm_rep.format_summary());
                            }
                            rep.stack_maps_verified += 1;
                        }
                        if (opts.include_arm64_emit) {
                            CertifiedMirEquivResult cert =
                                verify_arm64_mc_equivalence_certified(*fa, *lir_fn, bytes, bopts);
                            std::string zerr;
                            const bool zok = !opts.verify_zero_sat_certificates ||
                                             (cert.is_equivalent() &&
                                              verify_arm64_mc_certificate(*fa, *lir_fn, bytes, cert, bopts, &zerr));
                            if (!stage_tier("arm64_emit", fname, cert, zok, zerr)) return fail(rep.error);
                        }
                    }
                }
            }

            if (opts.include_bytecode_emit) {
                BytecodeCompiler compiler;
                auto bfn = compiler.compile(*fa);
                if (!bfn) return fail("BytecodeCompiler::compile returned null for @" + fname);
                CertifiedMirEquivResult cert = verify_bytecode_equivalence_certified(*fa, *bfn, bopts);
                std::string zerr;
                const bool zok = !opts.verify_zero_sat_certificates ||
                                 (cert.is_equivalent() &&
                                  verify_bytecode_certificate(*fa, *bfn, cert, bopts, &zerr));
                if (!stage_tier("bytecode_emit", fname, cert, zok, zerr)) return fail(rep.error);
            }

            rep.functions_certified += 1;
        }
    } catch (const std::exception& ex) {
        return fail(std::string("proof bundle backend exception: ") + ex.what());
    }

    if (all_staged.empty()) {
        return fail("proof bundle export produced zero verification conditions");
    }

    std::error_code ec;
    std::filesystem::path dir(bundle_dir);
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        return fail("failed to create proof bundle directory '" + bundle_dir + "': " + ec.message());
    }

    // Write all staged `.cnf`/`.lrat` files only after every tier & function passed.
    std::string werr;
    rep.entries.reserve(all_staged.size());
    for (auto& item : all_staged) {
        if (item.entry.cert_kind == ProofCertificateKind::LratSatProof) {
            if (!write_text_file(dir / item.entry.cnf_file, item.cnf_text, &werr)) return fail(werr);
            if (!write_text_file(dir / item.entry.lrat_file, item.lrat_text, &werr)) return fail(werr);
            rep.lrat_vcs_exported += 1;
            rep.total_proof_steps += item.entry.proof_steps;
            rep.total_proof_hints += item.entry.proof_hints;
        }
        rep.entries.push_back(std::move(item.entry));
    }

    std::string merr;
    if (!write_proof_bundle_manifest(bundle_dir, rep.entries, &merr)) {
        return fail("failed writing manifest.json: " + merr);
    }

    rep.ok = true;
    return rep;
}

} // namespace brass::verify
