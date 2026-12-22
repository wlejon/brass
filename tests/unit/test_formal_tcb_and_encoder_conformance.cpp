#include "test_framework.hpp"

#include <brass/brass.hpp>
#include <brass/codegen/emit_context.hpp>
#include <brass/codegen/jit_exec.hpp>
#include <brass/codegen/linear_scan.hpp>
#include <brass/codegen/live_range.hpp>
#include <brass/interpreter/interpreter.hpp>
#include <brass/mir/parser.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/target/aarch64/aarch64_isel.hpp>
#include <brass/target/calling_conv.hpp>
#include <brass/target/target.hpp>
#include <brass/target/x64/x64_isel.hpp>
#include <brass/verify/bytecode_equiv.hpp>
#include <brass/verify/mc_equiv.hpp>
#include <brass/verify/proof_bundle.hpp>
#include <brass/verify/smt_equiv.hpp>
#include <brass/vm/fast_interpreter.hpp>
#include "verify/arm64_lir_fn_sym_exec.hpp"
#include "verify/mir_sym_exec.hpp"
#include "verify/x64_lir_fn_sym_exec.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace brass;
using namespace brass::codegen;
using namespace brass::verify;

namespace {

std::unique_ptr<Module> parse_verified_mir(std::string_view src) {
    DiagnosticReporter diag;
    auto mod = parse_module(src, &diag, "<tcb_conf_test>");
    if (!mod || diag.has_errors()) std::cerr << "MIR parse diag:\n" << diag.format_all() << "\n";
    REQUIRE(mod != nullptr);
    REQUIRE(!diag.has_errors());
    if (!verify_module(*mod, &diag) || diag.has_errors()) std::cerr << "MIR verify diag:\n" << diag.format_all() << "\n";
    REQUIRE(!diag.has_errors());
    return mod;
}

int run_process_exit_code(const std::string& cmd) {
    int rc = std::system(cmd.c_str());
    if (rc < 0) return -1;
#if !defined(_WIN32)
    if (WIFEXITED(rc)) return WEXITSTATUS(rc);
    return -1;
#else
    return rc;
#endif
}

std::string shell_quote(const std::string& s) {
#if defined(_WIN32)
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else out.push_back(c);
    }
    out.push_back('"');
    return out;
#else
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out.push_back(c);
    }
    out.push_back('\'');
    return out;
#endif
}

const char* null_redirect() noexcept {
#if defined(_WIN32)
    return " >NUL 2>&1";
#else
    return " >/dev/null 2>&1";
#endif
}

int invoke_lrat_checker(const std::filesystem::path& cnf, const std::filesystem::path& lrat) {
    std::string inner = shell_quote(BRASS_LRAT_CHECK_PATH) + " " +
                        shell_quote(cnf.string()) + " " +
                        shell_quote(lrat.string()) + null_redirect();
#if defined(_WIN32)
    return run_process_exit_code("\"" + inner + "\"");
#else
    return run_process_exit_code(inner);
#endif
}

int invoke_lrat_bundle_checker(const std::filesystem::path& bundle_dir, bool require_lrat) {
    std::string inner = shell_quote(BRASS_LRAT_CHECK_PATH) + " --bundle " +
                        (require_lrat ? "--require-lrat " : "") +
                        shell_quote(bundle_dir.string()) + null_redirect();
#if defined(_WIN32)
    return run_process_exit_code("\"" + inner + "\"");
#else
    return run_process_exit_code(inner);
#endif
}

void write_file_str(const std::filesystem::path& p, const std::string& s) {
    std::ofstream f(p, std::ios::out | std::ios::binary | std::ios::trunc);
    REQUIRE(f.is_open());
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
    f.flush();
    f.close();
    REQUIRE(!f.fail());
}

std::string read_file_str(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::in | std::ios::binary);
    REQUIRE(f.is_open());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::unique_ptr<LirFunction> lower_and_regalloc_x64(const Module& mod, const Function& fn) {
    x64::X64ISel isel(Target::x64_linux(), CallingConvention::sysv64());
    isel.set_callee_module(&mod);
    auto lir = isel.lower(fn);
    REQUIRE(lir != nullptr);
    lir->sort_blocks_rpo();
    LivenessAnalysis live(*lir);
    live.run();
    run_linear_scan_regalloc(*lir, live, CallingConvention::sysv64());
    return lir;
}

std::unique_ptr<LirFunction> lower_and_regalloc_arm64(const Module& mod, const Function& fn) {
    aarch64::AArch64ISel isel(Target::aarch64_macos(), CallingConvention::apple_aapcs64());
    isel.set_callee_module(&mod);
    auto lir = isel.lower(fn);
    REQUIRE(lir != nullptr);
    lir->sort_blocks_rpo();
    LivenessAnalysis live(*lir);
    live.run();
    run_linear_scan_regalloc(*lir, live, CallingConvention::apple_aapcs64());
    return lir;
}

struct ScopedTempDir {
    std::filesystem::path path;
    explicit ScopedTempDir(const std::string& tag) {
        static std::atomic<uint64_t> counter{0};
#if defined(_WIN32)
        const auto pid = static_cast<uint64_t>(_getpid());
#else
        const auto pid = static_cast<uint64_t>(getpid());
#endif
        const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
        path = std::filesystem::temp_directory_path() /
               ("brass_tcb_test_" + tag + "_" + std::to_string(pid) + "_" + std::to_string(seq));
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path, ec);
        REQUIRE(!ec);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

} // namespace

TEST_CASE("Formal TCB - Standalone Pure-C11 brass-lrat-check Verifies Multi-Tier Bundles And Rejects Tampering") {
    ScopedTempDir tmp("lrat_bundle");

    auto mod = parse_verified_mir(R"(
module @bundle_mod

func @branch_opt(%a: i64, %b: i64) -> i64 {
bb0:
  %c0 = iconst.i64 0
  %x0 = add.i64 %a, %c0
  %x1 = add.i64 %a, %b
  %x2 = add.i64 %x0, %b
  %lt = slt.i64 %x1, %x2
  br_if %lt, bb1, bb2
bb1:
  %d = sub.i64 %x1, %b
  br bb3(%d)
bb2:
  %e = xor.i64 %x2, %a
  br bb3(%e)
bb3(%v: i64):
  ret %v
}
)");

    CertifiedMirEquivOptions copts;
    copts.raw_no_rewrite = true;
    copts.prefer_lrat_only = true;
    copts.retain_sat_proof = true;

    std::vector<ProofBundleEntry> entries;
    std::string err;

    // 1) MIR opt TV (before vs GVN+SCCP)
    auto opt_mod = clone_module(*mod);
    gvn_module(*opt_mod);
    sccp_module(*opt_mod);
    const Function* fn_before = mod->get_function("branch_opt");
    const Function* fn_after = opt_mod->get_function("branch_opt");
    REQUIRE(fn_before && fn_after);

    CertifiedMirEquivResult mir_cert = verify_mir_equivalence_certified(*fn_before, *fn_after, copts);
    REQUIRE(mir_cert.is_equivalent());
    REQUIRE(export_certified_equiv_bundle(tmp.path.string(), "mir_gvn_sccp", "branch_opt", mir_cert, entries, &err));

    // 2) x86-64 Machine-Code TV
    auto x64_lir = lower_and_regalloc_x64(*opt_mod, *fn_after);
    CertifiedMirEquivResult x64_cert = verify_x64_emit_certified(*fn_after, *x64_lir, Target::x64_linux(), copts);
    REQUIRE(x64_cert.is_equivalent());
    REQUIRE(export_certified_equiv_bundle(tmp.path.string(), "x64_emit", "branch_opt", x64_cert, entries, &err));

    // 3) AArch64 Machine-Code TV
    auto arm_lir = lower_and_regalloc_arm64(*opt_mod, *fn_after);
    CertifiedMirEquivResult arm_cert = verify_arm64_emit_certified(*fn_after, *arm_lir, Target::aarch64_macos(), copts);
    REQUIRE(arm_cert.is_equivalent());
    REQUIRE(export_certified_equiv_bundle(tmp.path.string(), "arm64_emit", "branch_opt", arm_cert, entries, &err));

    // 4) FastInterpreter Bytecode TV
    CertifiedMirEquivResult bc_cert = verify_bytecode_compile_certified(*fn_after, copts);
    REQUIRE(bc_cert.is_equivalent());
    REQUIRE(export_certified_equiv_bundle(tmp.path.string(), "bytecode_emit", "branch_opt", bc_cert, entries, &err));

    REQUIRE(write_proof_bundle_manifest(tmp.path.string(), entries, &err));
    REQUIRE(std::filesystem::exists(tmp.path / "manifest.json"));

    // Verify EVERY exported `.cnf` + `.lrat` pair with standalone pure-C11 `brass-lrat-check`
    // and assert per-stage LRAT coverage!
    std::map<std::string, size_t> per_stage_lrat;
    std::filesystem::path sample_cnf, sample_lrat;
    for (const auto& e : entries) {
        if (e.cert_kind == ProofCertificateKind::LratSatProof) {
            std::filesystem::path cnf_p = tmp.path / e.cnf_file;
            std::filesystem::path lrat_p = tmp.path / e.lrat_file;
            REQUIRE(std::filesystem::exists(cnf_p));
            REQUIRE(std::filesystem::exists(lrat_p));
            CHECK_EQ(invoke_lrat_checker(cnf_p, lrat_p), 0);
            if (sample_cnf.empty()) { sample_cnf = cnf_p; sample_lrat = lrat_p; }
            per_stage_lrat[e.stage] += 1;
        }
    }
    CHECK(per_stage_lrat["mir_gvn_sccp"] >= 1);
    CHECK(per_stage_lrat["x64_emit"] >= 1);
    CHECK(per_stage_lrat["arm64_emit"] >= 1);
    CHECK(per_stage_lrat["bytecode_emit"] >= 1);

    // 4a) Single-shot pure-C11 TCB `--bundle --require-lrat` verification of the 4-tier bundle
    // (checks manifest.json schema, FIPS 180-4 SHA-256 of every .cnf, proof step/hint counts, and LRAT proofs)
    CHECK_EQ(invoke_lrat_bundle_checker(tmp.path, false), 0);
    CHECK_EQ(invoke_lrat_bundle_checker(tmp.path, true), 0);

    // Adversarial tampering against `--bundle` mode (every tamper must exit 1):
    {
        const std::string orig_manifest = read_file_str(tmp.path / "manifest.json");
        const auto copy_bundle_to = [&](const std::string& tag) -> ScopedTempDir {
            ScopedTempDir d(tag);
            for (const auto& e : std::filesystem::directory_iterator(tmp.path)) {
                if (e.is_regular_file()) {
                    const auto ext = e.path().extension();
                    if (ext == ".cnf" || ext == ".lrat" || e.path().filename() == "manifest.json") {
                        std::filesystem::copy_file(e.path(), d.path / e.path().filename());
                    }
                }
            }
            return d;
        };

        // (a) Flip 1 hex nibble in cnf_sha256 -> SHA-256 mismatch
        {
            auto d = copy_bundle_to("bt_sha");
            std::string m = orig_manifest;
            auto pos = m.find("\"cnf_sha256\": \"");
            REQUIRE(pos != std::string::npos);
            size_t idx = pos + std::strlen("\"cnf_sha256\": \"");
            m[idx] = (m[idx] == 'a') ? 'b' : 'a';
            write_file_str(d.path / "manifest.json", m);
            CHECK_EQ(invoke_lrat_bundle_checker(d.path, true), 1);
        }

        // (b) Append a harmless DIMACS comment to .cnf (still LRAT-valid, but breaks cnf_sha256!)
        {
            auto d = copy_bundle_to("bt_cnf_comment");
            auto target_cnf = d.path / sample_cnf.filename();
            std::string c = read_file_str(target_cnf);
            write_file_str(target_cnf, "c tampered comment\n" + c);
            CHECK_EQ(invoke_lrat_bundle_checker(d.path, true), 1);
        }

        // (c) Tamper proof_steps and proof_hints counts in manifest.json
        for (const char* field : {"\"proof_steps\": ", "\"proof_hints\": "}) {
            auto d = copy_bundle_to("bt_cnt");
            std::string m = orig_manifest;
            auto pos = m.find(field);
            REQUIRE(pos != std::string::npos);
            m.insert(pos + std::strlen(field), "99");
            write_file_str(d.path / "manifest.json", m);
            CHECK_EQ(invoke_lrat_bundle_checker(d.path, true), 1);
        }

        // (d) Tamper cert_kind to HeuristicUnchecked
        {
            auto d = copy_bundle_to("bt_kind");
            std::string m = orig_manifest;
            auto pos = m.find("\"LratSatProof\"");
            REQUIRE(pos != std::string::npos);
            m.replace(pos, std::strlen("\"LratSatProof\""), "\"HeuristicUnchecked\"");
            write_file_str(d.path / "manifest.json", m);
            CHECK_EQ(invoke_lrat_bundle_checker(d.path, false), 1);
        }

        // (e) Path traversal & forbidden filename variants (../, \, :, leading ., \u002f, CON.cnf)
        for (const char* bad_prefix : {"../", "sub\\\\", "C:", ".", "a\\u002f"}) {
            auto d = copy_bundle_to("bt_trav");
            std::string m = orig_manifest;
            auto pos = m.find("\"cnf_file\": \"");
            REQUIRE(pos != std::string::npos);
            m.insert(pos + std::strlen("\"cnf_file\": \""), bad_prefix);
            write_file_str(d.path / "manifest.json", m);
            CHECK_EQ(invoke_lrat_bundle_checker(d.path, true), 1);
        }
        {
            auto d = copy_bundle_to("bt_dos");
            std::string m = orig_manifest;
            auto pos = m.find("\"cnf_file\": \"");
            auto endq = m.find('"', pos + std::strlen("\"cnf_file\": \""));
            REQUIRE(pos != std::string::npos && endq != std::string::npos);
            m.replace(pos + std::strlen("\"cnf_file\": \""), endq - (pos + std::strlen("\"cnf_file\": \"")), "CON.cnf");
            write_file_str(d.path / "manifest.json", m);
            CHECK_EQ(invoke_lrat_bundle_checker(d.path, true), 1);
        }

        // (f) Schema & JSON attacks: empty entries, wrong format, trailing garbage, dup/unknown/missing keys, bad ints & hashes
        {
            const std::string zero64(64, '0');
            const std::string good_sha = "1234567890abcdef1234567890abcdef1234567890abcdef1234567890abcdef";
            const std::string upper_sha = "1234567890ABCDEF1234567890abcdef1234567890abcdef1234567890abcdef";
            auto check_bad_manifest = [&](const std::string& json) {
                ScopedTempDir dm("bt_m");
                write_file_str(dm.path / "manifest.json", json);
                CHECK_EQ(invoke_lrat_bundle_checker(dm.path, false), 1);
            };
            check_bad_manifest("{\"format\":\"brass-proof-bundle-v1\",\"entries\":[]}\n");
            check_bad_manifest("{\"format\":\"brass-proof-bundle-v2\",\"entries\":[]}\n");
            check_bad_manifest("{\"format\":\"brass-proof-bundle-v1\",\"format\":\"brass-proof-bundle-v1\",\"entries\":[]}\n");
            check_bad_manifest("{\"format\":\"brass-proof-bundle-v1\",\"extra\":1,\"entries\":[]}\n");
            // Duplicate key inside entry, unknown key, missing required key, negative/float/leading-zero ints
            const std::string base_cf =
                "\"stage\":\"s\",\"function\":\"f\",\"vc\":\"v\",\"cert_kind\":\"ConstantFalse\","
                "\"cnf_file\":\"\",\"lrat_file\":\"\",\"vc_smt2_sha256\":\"" + good_sha + "\","
                "\"cnf_sha256\":\"" + zero64 + "\",\"proof_steps\":0,\"proof_hints\":0";
            check_bad_manifest("{\"format\":\"brass-proof-bundle-v1\",\"entries\":[{" + base_cf + ",\"stage\":\"s\"}]}\n");
            check_bad_manifest("{\"format\":\"brass-proof-bundle-v1\",\"entries\":[{" + base_cf + ",\"rogue\":\"x\"}]}\n");
            check_bad_manifest("{\"format\":\"brass-proof-bundle-v1\",\"entries\":[{\"stage\":\"s\"}]}\n");
            for (const char* bad_num : {"-1", "1.5", "01"}) {
                std::string m = "{\"format\":\"brass-proof-bundle-v1\",\"entries\":[{" + base_cf + "}]}\n";
                auto p = m.find("\"proof_steps\":0");
                m.replace(p + std::strlen("\"proof_steps\":"), 1, bad_num);
                check_bad_manifest(m);
            }
            // All-zero / short / uppercase vc_smt2_sha256 & dirty ConstantFalse (non-empty cnf_file or non-zero cnf_sha256)
            for (const std::string& bad_vc : {zero64, std::string("abcd"), upper_sha}) {
                std::string m = "{\"format\":\"brass-proof-bundle-v1\",\"entries\":[{" + base_cf + "}]}\n";
                m.replace(m.find(good_sha), good_sha.size(), bad_vc);
                check_bad_manifest(m);
            }
            {
                std::string dirty_cf = "{\"format\":\"brass-proof-bundle-v1\",\"entries\":[{" + base_cf + "}]}\n";
                dirty_cf.replace(dirty_cf.find(zero64), zero64.size(), good_sha);
                check_bad_manifest(dirty_cf);
            }
            {
                auto d2 = copy_bundle_to("bt_trail");
                write_file_str(d2.path / "manifest.json", orig_manifest + " extra\n");
                CHECK_EQ(invoke_lrat_bundle_checker(d2.path, true), 1);
            }
        }

        // (g) Mixed bundle (valid LratSatProof + clean ConstantFalse): passes `--bundle`, REJECTED by `--require-lrat`!
        {
            auto dm = copy_bundle_to("bt_mixed");
            std::vector<ProofBundleEntry> mixed_entries = entries;
            ProofBundleEntry cf_e;
            cf_e.stage = "cf_downgrade"; cf_e.function_name = "f"; cf_e.vc_name = "v";
            cf_e.cert_kind = ProofCertificateKind::ConstantFalse;
            cf_e.vc_smt2_sha256 = sha256_string("(assert false)");
            mixed_entries.push_back(cf_e);
            REQUIRE(write_proof_bundle_manifest(dm.path.string(), mixed_entries, &err));
            CHECK_EQ(invoke_lrat_bundle_checker(dm.path, false), 0);
            CHECK_EQ(invoke_lrat_bundle_checker(dm.path, true), 1);
        }

        // (h) FIPS 180-4 SHA-256 padding boundary sizes (55, 56, 63, 64, 119, 120 bytes) via `--bundle --require-lrat`
        for (size_t target_len : {size_t{55}, size_t{56}, size_t{63}, size_t{64}, size_t{119}, size_t{120}}) {
            ScopedTempDir ds("bt_sha_pad");
            const std::string body = "p cnf 2 3\n1 2 0\n-1 0\n-2 0\n";
            REQUIRE(target_len >= body.size() + 3);
            std::string pad_line = "c " + std::string(target_len - body.size() - 3, 'x') + "\n";
            std::string cnf_txt = pad_line + body;
            REQUIRE_EQ(cnf_txt.size(), target_len);
            write_file_str(ds.path / "b.cnf", cnf_txt);
            write_file_str(ds.path / "b.lrat", "4 2 0 2 1 0\n5 0 3 4 0\n");
            ProofBundleEntry pe;
            pe.stage = "sha_pad"; pe.function_name = "f"; pe.vc_name = "v";
            pe.cert_kind = ProofCertificateKind::LratSatProof;
            pe.cnf_file = "b.cnf"; pe.lrat_file = "b.lrat";
            pe.vc_smt2_sha256 = sha256_string("vc");
            pe.cnf_sha256 = sha256_string(cnf_txt);
            pe.proof_steps = 2; pe.proof_hints = 4;
            REQUIRE(write_proof_bundle_manifest(ds.path.string(), {pe}, &err));
            CHECK_EQ(invoke_lrat_bundle_checker(ds.path, true), 0);
        }

        // (i) CLI argument parsing (exit 2 on bad options/counts; reversed `--require-lrat --bundle` works)
        auto run_raw_tcb = [&](const std::string& args) -> int {
            std::string inner = shell_quote(BRASS_LRAT_CHECK_PATH) + " " + args + null_redirect();
#if defined(_WIN32)
            return run_process_exit_code("\"" + inner + "\"");
#else
            return run_process_exit_code(inner);
#endif
        };
        CHECK_EQ(run_raw_tcb("--bundle --require-lrat"), 2);
        CHECK_EQ(run_raw_tcb("--bundle --unknown"), 2);
        CHECK_EQ(run_raw_tcb("--bundle --bundle " + shell_quote(tmp.path.string())), 2);
        CHECK_EQ(run_raw_tcb("--require-lrat a b"), 2);
        CHECK_EQ(run_raw_tcb("--require-lrat --bundle " + shell_quote(tmp.path.string())), 0);
    }

    // 4b) Verify `ConstantFalse` export hygiene and negative rejections in `export_certified_equiv_bundle`!
    {
        ScopedTempDir cf_dir("cf_and_reject");
        std::vector<ProofBundleEntry> cf_entries;
        CertifiedMirEquivResult cf_cert;
        cf_cert.equiv.status = EquivStatus::ProvenEquivalent;
        cf_cert.independently_verified = true;
        cf_cert.cert_kind = ProofCertificateKind::ConstantFalse;
        MirEquivVcRecord cf_vc;
        cf_vc.vc_name = "trivial_vc";
        cf_vc.cert_kind = ProofCertificateKind::ConstantFalse;
        cf_vc.independently_verified = true;
        cf_vc.vc_smt2_sha256 = sha256_string("(assert false)");
        cf_cert.vcs.push_back(cf_vc);
        CHECK(export_certified_equiv_bundle(cf_dir.path.string(), "cf_stage", "f", cf_cert, cf_entries, &err));
        REQUIRE_EQ(cf_entries.size(), size_t{1});
        CHECK(cf_entries[0].cnf_file.empty());
        CHECK(cf_entries[0].lrat_file.empty());
        CHECK(cf_entries[0].cnf_sha256.is_zero());
        CHECK_EQ(cf_entries[0].proof_steps, uint64_t{0});

        // ConstantFalse-only bundle passes `--bundle`, fails `--bundle --require-lrat`!
        REQUIRE(write_proof_bundle_manifest(cf_dir.path.string(), cf_entries, &err));
        CHECK_EQ(invoke_lrat_bundle_checker(cf_dir.path, false), 0);
        CHECK_EQ(invoke_lrat_bundle_checker(cf_dir.path, true), 1);

        // Negative bundle exporter checks:
        std::vector<ProofBundleEntry> rej_entries;
        // (a) ConstantFalse with non-zero cnf_sha256 must fail
        CertifiedMirEquivResult bad_cf = cf_cert;
        bad_cf.vcs[0].cnf_sha256 = sha256_string("bogus");
        CHECK(!export_certified_equiv_bundle(cf_dir.path.string(), "bad", "f", bad_cf, rej_entries, &err));
        CHECK(rej_entries.empty());

        // (b) LratSatProof with assumption_clauses must fail
        CertifiedMirEquivResult bad_assump = mir_cert;
        bad_assump.vcs[0].sat_proof.assumption_clauses.push_back(SatClause{999999, {1}});
        CHECK(!export_certified_equiv_bundle(cf_dir.path.string(), "bad", "f", bad_assump, rej_entries, &err));
        CHECK(rej_entries.empty());

        // (c) LratSatProof with zero cnf_sha256 must fail
        CertifiedMirEquivResult bad_zero_sha = mir_cert;
        bad_zero_sha.vcs[0].cnf_sha256 = Sha256Digest{};
        CHECK(!export_certified_equiv_bundle(cf_dir.path.string(), "bad", "f", bad_zero_sha, rej_entries, &err));
        CHECK(rej_entries.empty());

        // (d) LratSatProof with missing retained proof payload must fail
        CertifiedMirEquivResult bad_no_proof = mir_cert;
        bad_no_proof.vcs[0].sat_proof = SatProof{};
        CHECK(!export_certified_equiv_bundle(cf_dir.path.string(), "bad", "f", bad_no_proof, rej_entries, &err));
        CHECK(rej_entries.empty());

        // (e) Unverified result must fail
        CertifiedMirEquivResult bad_unver = mir_cert;
        bad_unver.independently_verified = false;
        CHECK(!export_certified_equiv_bundle(cf_dir.path.string(), "bad", "f", bad_unver, rej_entries, &err));
        CHECK(rej_entries.empty());
    }

    // 5) End-to-end CLI test: `brass-opt --gvn --sccp --emit-proof-bundle=<dir>` + `brass-lrat-check`!
    {
        std::filesystem::path mir_in = tmp.path / "cli_in.mir";
        std::filesystem::path cli_bundle = tmp.path / "cli_bundle";
        write_file_str(mir_in, R"(
module @cli_bundle_mod
func @f(%a: i64, %b: i64) -> i64 {
bb0:
  %z = iconst.i64 0
  %x = add.i64 %a, %z
  %s = add.i64 %x, %b
  ret %s
}
)");
        std::string cmd = shell_quote(BRASS_OPT_PATH) + " --gvn --sccp --emit-proof-bundle=" +
                          shell_quote(cli_bundle.string()) + " " + shell_quote(mir_in.string()) +
                          " -o " + shell_quote((tmp.path / "cli_out.mir").string()) + null_redirect();
#if defined(_WIN32)
        cmd = "\"" + cmd + "\"";
#endif
        CHECK_EQ(run_process_exit_code(cmd), 0);
        CHECK(std::filesystem::exists(cli_bundle / "manifest.json"));
        CHECK_EQ(invoke_lrat_bundle_checker(cli_bundle, true), 0);

        // Empty `--emit-proof-bundle=` must fail cleanly with non-zero exit
        std::string bad_cli = shell_quote(BRASS_OPT_PATH) + " --emit-proof-bundle= " +
                              shell_quote(mir_in.string()) + null_redirect();
#if defined(_WIN32)
        bad_cli = "\"" + bad_cli + "\"";
#endif
        CHECK_EQ(run_process_exit_code(bad_cli), 1);
    }

    // 6) Adversarial tamper tests against standalone C11 `brass-lrat-check` (assert exact exit code == 1):
    {
        auto cnf_p = tmp.path / "tiny.cnf";
        auto lrat_p = tmp.path / "tiny.lrat";
        write_file_str(cnf_p, "p cnf 2 3\n1 2 0\n-1 0\n-2 0\n");
        write_file_str(lrat_p, "4 2 0 2 1 0\n5 0 3 4 0\n");
        CHECK_EQ(invoke_lrat_checker(cnf_p, lrat_p), 0);

        // Tamper 1: missing empty clause derivation
        write_file_str(tmp.path / "t1.lrat", "4 2 0 2 1 0\n");
        CHECK_EQ(invoke_lrat_checker(cnf_p, tmp.path / "t1.lrat"), 1);

        // Tamper 2: already-satisfied hint + non-unit hint
        write_file_str(tmp.path / "t2.lrat", "4 2 0 3 1 0\n5 0 3 4 0\n");
        CHECK_EQ(invoke_lrat_checker(cnf_p, tmp.path / "t2.lrat"), 1);
        write_file_str(tmp.path / "t2b.cnf", "p cnf 3 3\n1 2 3 0\n-1 0\n-2 0\n");
        write_file_str(tmp.path / "t2b.lrat", "4 3 0 1 2 0\n");
        CHECK_EQ(invoke_lrat_checker(tmp.path / "t2b.cnf", tmp.path / "t2b.lrat"), 1);

        // Tamper 3: reference deleted clause as hint
        write_file_str(tmp.path / "t3.lrat", "3 d 2 0\n4 2 0 2 1 0\n5 0 3 4 0\n");
        CHECK_EQ(invoke_lrat_checker(cnf_p, tmp.path / "t3.lrat"), 1);

        // Tamper 4: tautological derived clause (1 -1)
        write_file_str(tmp.path / "t4.lrat", "4 1 -1 0 1 0\n5 0 2 3 0\n");
        CHECK_EQ(invoke_lrat_checker(cnf_p, tmp.path / "t4.lrat"), 1);

        // Tamper 5: duplicate literal in derived clause (2 2)
        write_file_str(tmp.path / "t5.lrat", "4 2 2 0 2 1 0\n5 0 3 4 0\n");
        CHECK_EQ(invoke_lrat_checker(cnf_p, tmp.path / "t5.lrat"), 1);

        // Tamper 6: negative hint (unsupported RAT)
        write_file_str(tmp.path / "t6.lrat", "4 2 0 -2 1 0\n5 0 3 4 0\n");
        CHECK_EQ(invoke_lrat_checker(cnf_p, tmp.path / "t6.lrat"), 1);

        // Tamper 7: variable > num_vars & INT32_MIN
        write_file_str(tmp.path / "t7.lrat", "4 99 0 2 1 0\n5 0 3 4 0\n");
        CHECK_EQ(invoke_lrat_checker(cnf_p, tmp.path / "t7.lrat"), 1);
        write_file_str(tmp.path / "t8.cnf", "p cnf 2 1\n-2147483648 0\n");
        CHECK_EQ(invoke_lrat_checker(tmp.path / "t8.cnf", lrat_p), 1);

        // Tamper 8: extra step after empty clause
        write_file_str(tmp.path / "t9.lrat", "4 2 0 2 1 0\n5 0 3 4 0\n5 d 1 0\n");
        CHECK_EQ(invoke_lrat_checker(cnf_p, tmp.path / "t9.lrat"), 1);

        // Tamper 9: malformed DIMACS header with trailing `0` on `p cnf` line & mid-line `c` comment
        write_file_str(tmp.path / "t10.cnf", "p cnf 1 1 0\n");
        write_file_str(tmp.path / "t10.lrat", "2 0 1 0\n");
        CHECK_EQ(invoke_lrat_checker(tmp.path / "t10.cnf", tmp.path / "t10.lrat"), 1);
        write_file_str(tmp.path / "t11.cnf", "p cnf 1 1 c inline comment\n1 0\n");
        CHECK_EQ(invoke_lrat_checker(tmp.path / "t11.cnf", tmp.path / "t10.lrat"), 1);

        // Tamper 10: corrupt a real exported CNF literal
        REQUIRE(!sample_cnf.empty());
        std::string bad_cnf = read_file_str(sample_cnf);
        size_t nl = bad_cnf.find('\n');
        REQUIRE(nl != std::string::npos && nl + 1 < bad_cnf.size());
        bad_cnf.insert(nl + 1, "1 ");
        write_file_str(tmp.path / "bad_real.cnf", bad_cnf);
        CHECK_EQ(invoke_lrat_checker(tmp.path / "bad_real.cnf", sample_lrat), 1);
    }
}

TEST_CASE("Formal Encoder Conformance - Symbolic MIR/x64/ARM64/MC/Bytecode vs Interpreters And Native JIT") {
    auto mod = parse_verified_mir(R"(
module @conformance_mod

func @alu_shift_cmp_i64(%a: i64, %b: i64) -> i64 {
bb0:
  %sum = add.i64 %a, %b
  %diff = sub.i64 %a, %b
  %prod = mul.i64 %sum, %b
  %sh1 = shl.i64 %diff, %b
  %sh2 = lshr.i64 %a, %b
  %sh3 = ashr.i64 %a, %b
  %m1 = xor.i64 %prod, %sh1
  %m2 = or.i64 %sh2, %sh3
  %lt = slt.i64 %a, %b
  %ult = ult.i64 %a, %b
  %br = xor.i32 %lt, %ult
  br_if %br, bb1, bb2
bb1:
  %r1 = add.i64 %m1, %m2
  br bb3(%r1)
bb2:
  %r2 = sub.i64 %m1, %m2
  br bb3(%r2)
bb3(%v: i64):
  ret %v
}

func @i32_sext_div(%x: i32, %y: i32) -> i64 {
bb0:
  %q = udiv.i32 %x, %y
  %m = umod.i32 %x, %y
  %s = add.i32 %q, %m
  %ext = sext.i64 %s
  %sh = ashr.i32 %x, %y
  %z = zext.i64 %sh
  %out = xor.i64 %ext, %z
  ret %out
}

func @sdiv_i64_trap(%a: i64, %b: i64) -> i64 {
bb0:
  %q = sdiv.i64 %a, %b
  %r = smod.i64 %a, %b
  %out = add.i64 %q, %r
  ret %out
}

func @stack_alloca_rw(%a: i64, %b: i64) -> i64 {
bb0:
  %s = alloca 16, 8
  store.i64 %s, 0, %a
  store.i64 %s, 8, %b
  %lt = slt.i64 %a, %b
  br_if %lt, bb1, bb2
bb1:
  %t = add.i64 %a, %b
  store.i64 %s, 0, %t
  br bb2
bb2:
  %l0 = load.i64 %s, 0
  %l1 = load.i64 %s, 8
  %res = xor.i64 %l0, %l1
  ret %res
}

func @fp_arith_bits(%a: f64, %b: f64) -> i64 {
bb0:
  %s = add.f64 %a, %b
  %d = sub.f64 %a, %b
  %p = mul.f64 %s, %d
  %bits = bitcast.i64.f64 %p
  ret %bits
}

func @fp_cmp_flag(%a: f64, %b: f64) -> i64 {
bb0:
  %lt = slt.f64 %a, %b
  %c1 = iconst.i64 1
  %c0 = iconst.i64 0
  %flag = select.i64 %lt, %c1, %c0
  ret %flag
}
)");

    Interpreter ref_interp;
    ref_interp.set_module(mod.get());
    FastInterpreter fast_interp;
    fast_interp.set_module(mod.get());

#if defined(__x86_64__) || defined(_M_X64)
    JitExecutionEngine jit(Target::host());
    REQUIRE(jit.compile_and_load(*mod));
#endif

    // Also formally chain all 6 conformance functions through certified x64 MC,
    // AArch64 MC, and Bytecode TV so every downstream encoder is transitively tied
    // to the concretely-tested MIR & LIR symbolic executors!
    CertifiedMirEquivOptions chain_opts;
    chain_opts.raw_no_rewrite = true;
    chain_opts.prefer_lrat_only = true;
    chain_opts.retain_sat_proof = true;
    chain_opts.equiv_opts.max_sat_conflicts = 50000;
    for (const char* fname : {"alu_shift_cmp_i64", "i32_sext_div", "sdiv_i64_trap",
                              "stack_alloca_rw", "fp_arith_bits", "fp_cmp_flag"}) {
        const Function* fn = mod->get_function(fname);
        REQUIRE(fn != nullptr);
        auto x64_lir = lower_and_regalloc_x64(*mod, *fn);
        auto arm_lir = lower_and_regalloc_arm64(*mod, *fn);
        auto rx = verify_x64_emit_certified(*fn, *x64_lir, Target::x64_linux(), chain_opts);
        if (!rx.is_equivalent()) std::cerr << "x64 emit fail on @" << fname << ": " << rx.equiv.diagnostic << "\n";
        CHECK(rx.is_equivalent());
        auto ra = verify_arm64_emit_certified(*fn, *arm_lir, Target::aarch64_macos(), chain_opts);
        if (!ra.is_equivalent()) std::cerr << "arm64 emit fail on @" << fname << ": " << ra.equiv.diagnostic << "\n";
        CHECK(ra.is_equivalent());
        auto rb = verify_bytecode_compile_certified(*fn, chain_opts);
        if (!rb.is_equivalent()) std::cerr << "bc compile fail on @" << fname << ": " << rb.equiv.diagnostic << "\n";
        CHECK(rb.is_equivalent());
    }

    const std::vector<int64_t> i64_vals = {
        0, 1, -1, 7, 31, 32, 63, 64, 127, -128,
        std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max(),
        std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max()
    };

    auto check_i64_i64_fn = [&](const char* fname, bool is_sdiv_fn) {
        const Function* fn = mod->get_function(fname);
        REQUIRE(fn != nullptr);
        auto x64_lir = lower_and_regalloc_x64(*mod, *fn);
        auto arm_lir = lower_and_regalloc_arm64(*mod, *fn);

        BVContext ctx(true);
        BVNodeId p0 = ctx.make_var("p0", 64, false);
        BVNodeId p1 = ctx.make_var("p1", 64, false);
        std::vector<BVNodeId> pvars = {p0, p1};
        std::vector<std::vector<BVNodeId>> pvecs(2);
        EquivOptions eopts;
        InitMemEnv m_mir, m_x64, m_arm;
        SymExecRegionConfig rcfg;
        rcfg.forbid_solver_rewrites = true;

        SymExecOutput s_mir = symbolically_execute_mir_region(ctx, *fn, pvars, m_mir, eopts, rcfg);
        X64LirExecResult s_x64 = symbolically_execute_x64_lir(ctx, *fn, *x64_lir, pvars, m_x64, eopts);
        Arm64LirExecResult s_arm = symbolically_execute_arm64_lir(ctx, *fn, *arm_lir, pvars, pvecs, m_arm, eopts);
        REQUIRE(s_mir.supported && s_x64.supported && s_arm.supported);

#if defined(__x86_64__) || defined(_M_X64)
        using FnPtr = int64_t(*)(int64_t, int64_t);
        FnPtr native_fn = jit.get_function_ptr<FnPtr>(fname);
        REQUIRE(native_fn != nullptr);
#endif

        for (int64_t a : i64_vals) {
            for (int64_t b : i64_vals) {
                std::vector<uint64_t> model(ctx.vars().size(), 0);
                model[ctx.nodes()[p0].imm] = static_cast<uint64_t>(a);
                model[ctx.nodes()[p1].imm] = static_cast<uint64_t>(b);

                const uint64_t mir_trap = ctx.eval_concrete(s_mir.trapped, model);
                const uint64_t x64_trap = ctx.eval_concrete(s_x64.trapped, model);
                const uint64_t arm_trap = ctx.eval_concrete(s_arm.trapped, model);
                const bool is_sdiv_ovf = is_sdiv_fn && (a == std::numeric_limits<int64_t>::min() && b == -1);
                if (is_sdiv_ovf) {
                    // All executable tiers (Interpreter, FastInterpreter, x64 idiv_wrapping, ARM64 sdiv)
                    // refine MIR INT64_MIN/-1 UB into wrapping (INT64_MIN + 0 == INT64_MIN) without trapping!
                    CHECK_EQ(mir_trap, uint64_t{1});
                    CHECK_EQ(x64_trap, uint64_t{0});
                    CHECK_EQ(arm_trap, uint64_t{0});
                    const uint64_t expected_wrap = static_cast<uint64_t>(std::numeric_limits<int64_t>::min());
                    CHECK_EQ(ctx.eval_concrete(s_x64.ret_val, model), expected_wrap);
                    CHECK_EQ(ctx.eval_concrete(s_arm.ret_val, model), expected_wrap);
                    CHECK_EQ(static_cast<uint64_t>(ref_interp.run(*fn, {RuntimeValue::from_i64(a), RuntimeValue::from_i64(b)}).as_i64()),
                             expected_wrap);
                    CHECK_EQ(static_cast<uint64_t>(fast_interp.run(*fn, {RuntimeValue::from_i64(a), RuntimeValue::from_i64(b)}).as_i64()),
                             expected_wrap);
#if defined(__x86_64__) || defined(_M_X64)
                    CHECK_EQ(static_cast<uint64_t>(native_fn(a, b)), expected_wrap);
#endif
                    continue;
                }
                CHECK_EQ(mir_trap, x64_trap);
                CHECK_EQ(mir_trap, arm_trap);

                if (mir_trap) {
                    bool ref_threw = false, fast_threw = false;
                    try { (void)ref_interp.run(*fn, {RuntimeValue::from_i64(a), RuntimeValue::from_i64(b)}); }
                    catch (...) { ref_threw = true; }
                    try { (void)fast_interp.run(*fn, {RuntimeValue::from_i64(a), RuntimeValue::from_i64(b)}); }
                    catch (...) { fast_threw = true; }
                    CHECK(ref_threw);
                    CHECK(fast_threw);
                    continue;
                }

                const uint64_t mir_v = ctx.eval_concrete(s_mir.ret_val, model);
                const uint64_t x64_v = ctx.eval_concrete(s_x64.ret_val, model);
                const uint64_t arm_v = ctx.eval_concrete(s_arm.ret_val, model);
                const uint64_t ref_v = static_cast<uint64_t>(
                    ref_interp.run(*fn, {RuntimeValue::from_i64(a), RuntimeValue::from_i64(b)}).as_i64());
                const uint64_t fast_v = static_cast<uint64_t>(
                    fast_interp.run(*fn, {RuntimeValue::from_i64(a), RuntimeValue::from_i64(b)}).as_i64());

                CHECK_EQ(mir_v, ref_v);
                CHECK_EQ(mir_v, fast_v);
                CHECK_EQ(mir_v, x64_v);
                CHECK_EQ(mir_v, arm_v);
#if defined(__x86_64__) || defined(_M_X64)
                CHECK_EQ(mir_v, static_cast<uint64_t>(native_fn(a, b)));
#endif
            }
        }
    };

    check_i64_i64_fn("alu_shift_cmp_i64", false);
    check_i64_i64_fn("sdiv_i64_trap", true);
    check_i64_i64_fn("stack_alloca_rw", false);

    // 32-bit unsigned division, arithmetic right shift >= 32, sext/zext conformance (including div-by-zero throws!)
    {
        const Function* fn = mod->get_function("i32_sext_div");
        REQUIRE(fn != nullptr);
        auto x64_lir = lower_and_regalloc_x64(*mod, *fn);
        auto arm_lir = lower_and_regalloc_arm64(*mod, *fn);
        BVContext ctx(true);
        BVNodeId p0 = ctx.make_var("x", 32, false), p1 = ctx.make_var("y", 32, false);
        std::vector<BVNodeId> pvars = {p0, p1};
        std::vector<std::vector<BVNodeId>> pvecs(2);
        EquivOptions eopts;
        InitMemEnv m_mir, m_x64, m_arm;
        SymExecRegionConfig rcfg;
        rcfg.forbid_solver_rewrites = true;
        SymExecOutput s_mir = symbolically_execute_mir_region(ctx, *fn, pvars, m_mir, eopts, rcfg);
        X64LirExecResult s_x64 = symbolically_execute_x64_lir(ctx, *fn, *x64_lir, pvars, m_x64, eopts);
        Arm64LirExecResult s_arm = symbolically_execute_arm64_lir(ctx, *fn, *arm_lir, pvars, pvecs, m_arm, eopts);
        REQUIRE(s_mir.supported && s_x64.supported && s_arm.supported);

#if defined(__x86_64__) || defined(_M_X64)
        using FnPtr = int64_t(*)(int32_t, int32_t);
        FnPtr native_fn = jit.get_function_ptr<FnPtr>("i32_sext_div");
        REQUIRE(native_fn != nullptr);
#endif

        const std::vector<int32_t> i32_vals = {
            0, 1, -1, 7, 31, 32, 63, -128,
            std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max()
        };
        for (int32_t x : i32_vals) {
            for (int32_t y : i32_vals) {
                std::vector<uint64_t> model(ctx.vars().size(), 0);
                model[ctx.nodes()[p0].imm] = static_cast<uint32_t>(x);
                model[ctx.nodes()[p1].imm] = static_cast<uint32_t>(y);
                const uint64_t trap = ctx.eval_concrete(s_mir.trapped, model);
                CHECK_EQ(trap, ctx.eval_concrete(s_x64.trapped, model));
                CHECK_EQ(trap, ctx.eval_concrete(s_arm.trapped, model));
                if (trap) {
                    bool ref_threw = false, fast_threw = false;
                    try { (void)ref_interp.run(*fn, {RuntimeValue::from_i32(x), RuntimeValue::from_i32(y)}); }
                    catch (...) { ref_threw = true; }
                    try { (void)fast_interp.run(*fn, {RuntimeValue::from_i32(x), RuntimeValue::from_i32(y)}); }
                    catch (...) { fast_threw = true; }
                    CHECK(ref_threw);
                    CHECK(fast_threw);
                    continue;
                }

                const uint64_t mir_v = ctx.eval_concrete(s_mir.ret_val, model);
                const uint64_t ref_v = static_cast<uint64_t>(
                    ref_interp.run(*fn, {RuntimeValue::from_i32(x), RuntimeValue::from_i32(y)}).as_i64());
                const uint64_t fast_v = static_cast<uint64_t>(
                    fast_interp.run(*fn, {RuntimeValue::from_i32(x), RuntimeValue::from_i32(y)}).as_i64());
                CHECK_EQ(mir_v, ref_v);
                CHECK_EQ(mir_v, fast_v);
                CHECK_EQ(mir_v, ctx.eval_concrete(s_x64.ret_val, model));
                CHECK_EQ(mir_v, ctx.eval_concrete(s_arm.ret_val, model));
#if defined(__x86_64__) || defined(_M_X64)
                CHECK_EQ(mir_v, static_cast<uint64_t>(native_fn(x, y)));
#endif
            }
        }
    }

    // IEEE-754 f64 arithmetic AND separate ordered comparison conformance (including -0.0, ±Inf, NaN)!
    const std::vector<double> fvals = {
        0.0, -0.0, 1.0, -1.0, 1.5, -3.25, 1e100,
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::quiet_NaN()
    };
    auto to_bits = [](double d) { uint64_t u = 0; std::memcpy(&u, &d, 8); return u; };
    auto is_nan_bits = [](uint64_t u) {
        return ((u & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) && ((u & 0x000FFFFFFFFFFFFFULL) != 0);
    };

    auto check_f64_fn = [&](const char* fname, bool allow_nan_payload_diff) {
        const Function* fn = mod->get_function(fname);
        REQUIRE(fn != nullptr);
        auto x64_lir = lower_and_regalloc_x64(*mod, *fn);
        auto arm_lir = lower_and_regalloc_arm64(*mod, *fn);
        BVContext ctx(true);
        BVNodeId p0 = ctx.make_var("fa", 64, true), p1 = ctx.make_var("fb", 64, true);
        std::vector<BVNodeId> pvars = {p0, p1};
        std::vector<std::vector<BVNodeId>> pvecs(2);
        EquivOptions eopts;
        InitMemEnv m_mir, m_x64, m_arm;
        SymExecRegionConfig rcfg;
        rcfg.forbid_solver_rewrites = true;
        SymExecOutput s_mir = symbolically_execute_mir_region(ctx, *fn, pvars, m_mir, eopts, rcfg);
        X64LirExecResult s_x64 = symbolically_execute_x64_lir(ctx, *fn, *x64_lir, pvars, m_x64, eopts);
        Arm64LirExecResult s_arm = symbolically_execute_arm64_lir(ctx, *fn, *arm_lir, pvars, pvecs, m_arm, eopts);
        REQUIRE(s_mir.supported && s_x64.supported && s_arm.supported);

#if defined(__x86_64__) || defined(_M_X64)
        using FnPtr = int64_t(*)(double, double);
        FnPtr native_fn = jit.get_function_ptr<FnPtr>(fname);
        REQUIRE(native_fn != nullptr);
#endif

        for (double a : fvals) {
            for (double b : fvals) {
                std::vector<uint64_t> model(ctx.vars().size(), 0);
                model[ctx.nodes()[p0].imm] = to_bits(a);
                model[ctx.nodes()[p1].imm] = to_bits(b);
                CHECK_EQ(ctx.eval_concrete(s_mir.trapped, model), uint64_t{0});
                CHECK_EQ(ctx.eval_concrete(s_x64.trapped, model), uint64_t{0});
                CHECK_EQ(ctx.eval_concrete(s_arm.trapped, model), uint64_t{0});

                const uint64_t mir_v = ctx.eval_concrete(s_mir.ret_val, model);
                const uint64_t x64_v = ctx.eval_concrete(s_x64.ret_val, model);
                const uint64_t arm_v = ctx.eval_concrete(s_arm.ret_val, model);
                const uint64_t ref_v = static_cast<uint64_t>(
                    ref_interp.run(*fn, {RuntimeValue::from_f64(a), RuntimeValue::from_f64(b)}).as_i64());
                const uint64_t fast_v = static_cast<uint64_t>(
                    fast_interp.run(*fn, {RuntimeValue::from_f64(a), RuntimeValue::from_f64(b)}).as_i64());
#if defined(__x86_64__) || defined(_M_X64)
                const uint64_t jit_v = static_cast<uint64_t>(native_fn(a, b));
#endif

                if (allow_nan_payload_diff && is_nan_bits(mir_v)) {
                    CHECK(is_nan_bits(ref_v));
                    CHECK(is_nan_bits(fast_v));
                    CHECK(is_nan_bits(x64_v));
                    CHECK(is_nan_bits(arm_v));
#if defined(__x86_64__) || defined(_M_X64)
                    CHECK(is_nan_bits(jit_v));
#endif
                } else {
                    CHECK_EQ(mir_v, ref_v);
                    CHECK_EQ(mir_v, fast_v);
                    CHECK_EQ(mir_v, x64_v);
                    CHECK_EQ(mir_v, arm_v);
#if defined(__x86_64__) || defined(_M_X64)
                    CHECK_EQ(mir_v, jit_v);
#endif
                }
            }
        }
    };

    check_f64_fn("fp_arith_bits", true);
    check_f64_fn("fp_cmp_flag", false);
}

#ifdef BRASS_STANDALONE_TEST
BRASS_TEST_MAIN()
#endif
