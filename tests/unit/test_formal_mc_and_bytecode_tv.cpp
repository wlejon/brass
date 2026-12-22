#include "test_framework.hpp"

#include <brass/codegen/emit_context.hpp>
#include <brass/codegen/linear_scan.hpp>
#include <brass/codegen/live_range.hpp>
#include <brass/mir/parser.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/target/aarch64/aarch64_emit.hpp>
#include <brass/target/aarch64/aarch64_isel.hpp>
#include <brass/target/calling_conv.hpp>
#include <brass/target/target.hpp>
#include <brass/target/x64/x64_isel.hpp>
#include <brass/verify/bytecode_equiv.hpp>
#include <brass/verify/mc_equiv.hpp>
#include <brass/vm/bytecode_compiler.hpp>
#include "verify/mc_decode_arm64.hpp"
#include "verify/mc_decode_x64.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace brass;
using namespace brass::codegen;
using namespace brass::verify;

namespace {

std::unique_ptr<Module> parse_verified_mir(std::string_view src) {
    DiagnosticReporter diag;
    auto mod = parse_module(src, &diag, "<mc_bc_tv_test>");
    REQUIRE(mod != nullptr);
    REQUIRE(!diag.has_errors());
    REQUIRE(verify_module(*mod, &diag));
    REQUIRE(!diag.has_errors());
    return mod;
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

constexpr std::string_view kMcCorpusMir = R"(
module @mc_corpus

func @id_i64(%a: i64) -> i64 {
bb0:
  ret %a
}

func @branch_mem_mix(%a: i64, %b: i64, %p: ptr) -> i64 {
bb0:
  %stk = alloca 8, 8
  store.i64 %stk, 0, %a
  %sum = add.i64 %a, %b
  %diff = sub.i64 %a, %b
  %lt = slt.i64 %a, %b
  br_if %lt, bb1, bb2
bb1:
  store.i64 %p, 0, %sum
  %s1 = shl.i64 %sum, %b
  br bb3(%s1)
bb2:
  store.i64 %p, 0, %diff
  %s2 = xor.i64 %diff, %a
  br bb3(%s2)
bb3(%v: i64):
  %ld = load.i64 %p, 0
  %sld = load.i64 %stk, 0
  %r0 = xor.i64 %v, %ld
  %r1 = add.i64 %r0, %sld
  ret %r1
}

func @div_and_i32(%x: i32, %y: i32) -> i32 {
bb0:
  %q = udiv.i32 %x, %y
  %m = umod.i32 %x, %y
  %r = add.i32 %q, %m
  ret %r
}

func @udiv_sdiv_sext_i64(%x: i64, %y: i64, %z: i32) -> i64 {
bb0:
  %q = udiv.i64 %x, %y
  %s = sext.i64 %z
  %r = add.i64 %q, %s
  ret %r
}

func @fp_math_mc(%f: f64, %g: f64, %n: i64) -> f64 {
bb0:
  %fn = sitofp.f64 %n
  %sum = add.f64 %f, %g
  %out = sub.f64 %sum, %fn
  ret %out
}

func @clz_and_fp(%a: i64, %f: f64, %g: f64) -> f64 {
bb0:
  %lz = clz.i64 %a
  %flz = sitofp.f64 %lz
  %sum = add.f64 %f, %g
  %out = add.f64 %sum, %flz
  ret %out
}
)";

std::string make_spill_and_pool_mir(const std::string& name, size_t n_vals) {
    std::ostringstream os;
    os << "module @mc_spill_mod\n"
       << "func @" << name << "(%a: i64, %b: i64) -> i64 {\n"
       << "bb0:\n";
    for (size_t i = 0; i < n_vals; ++i) {
        uint64_t big = 0x1020304050600000ULL + static_cast<uint64_t>(i) * 0x12345ULL;
        os << "  %k" << i << " = iconst.i64 " << static_cast<int64_t>(big) << "\n";
        os << "  %v" << i << " = xor.i64 " << ((i % 2 == 0) ? "%a" : "%b") << ", %k" << i << "\n";
    }
    os << "  %acc0 = add.i64 %v0, %v1\n";
    for (size_t i = 2; i < n_vals; ++i) {
        os << "  %acc" << (i - 1) << " = add.i64 %acc" << (i - 2) << ", %v" << i << "\n";
    }
    os << "  ret %acc" << (n_vals - 2) << "\n}\n";
    return os.str();
}

} // namespace

TEST_CASE("Formal MC TV - Certified x86-64 Emission (Branches, Memory, Div64, Spills) + Adversarial Regressions") {
    CertifiedMirEquivOptions copts;
    copts.raw_no_rewrite = true;
    copts.prefer_lrat_only = true;
    copts.retain_sat_proof = true;
    copts.equiv_opts.max_sat_conflicts = 50000;

    auto mod = parse_verified_mir(kMcCorpusMir);
    for (const char* fname : {"branch_mem_mix", "div_and_i32", "udiv_sdiv_sext_i64", "fp_math_mc"}) {
        const Function* fn = mod->get_function(fname);
        REQUIRE(fn != nullptr);
        auto post_ra = lower_and_regalloc_x64(*mod, *fn);

        // Exercise the one-shot `verify_x64_emit_certified` wrapper as well as explicit bytes.
        CertifiedMirEquivResult wcert = verify_x64_emit_certified(*fn, *post_ra, Target::x64_linux(), copts);
        if (!wcert.is_equivalent()) {
            std::cerr << "x64 MC TV failed on @" << fname << ": " << wcert.equiv.diagnostic << "\n";
        }
        CHECK(wcert.is_equivalent());
        CHECK(wcert.cert_kind == ProofCertificateKind::LratSatProof);
        CHECK(wcert.proof_steps_checked > 0);

        CompilationResult cr = compile_lir_to_x64(*post_ra, Target::x64_linux());
        std::string err;
        CHECK(verify_x64_mc_certificate(*fn, *post_ra, cr.code_buffer.bytes(), wcert, copts, &err));
        if (!err.empty()) std::cerr << "x64 MC cert err: " << err << "\n";
    }

    // Decoded-offset mutation 1: flip a decoded Jcc instruction's condition nibble -> Counterexample!
    {
        const Function* fn = mod->get_function("branch_mem_mix");
        auto post_ra = lower_and_regalloc_x64(*mod, *fn);
        CompilationResult cr = compile_lir_to_x64(*post_ra, Target::x64_linux());
        const std::vector<uint8_t>& good = cr.code_buffer.bytes();
        CertifiedMirEquivResult cert = verify_x64_mc_equivalence_certified(*fn, *post_ra, good, copts);
        REQUIRE(cert.is_equivalent());

        X64McCfg cfg;
        std::string derr;
        REQUIRE(build_x64_mc_cfg(good, cfg, derr));

        std::vector<uint8_t> bad = good;
        bool flipped_jcc = false;
        for (const auto& blk : cfg.blocks) {
            for (const auto& ins : blk.insns) {
                if (ins.is_cond_branch) {
                    size_t op_off = ins.start;
                    while (op_off < ins.end &&
                           (bad[op_off] == 0x66 || bad[op_off] == 0xF2 || bad[op_off] == 0xF3 ||
                            bad[op_off] == 0x2E || bad[op_off] == 0x3E || (bad[op_off] & 0xF0u) == 0x40u)) {
                        ++op_off;
                    }
                    if (bad[op_off] == 0x0F) ++op_off;
                    bad[op_off] ^= 0x01u;
                    flipped_jcc = true;
                    break;
                }
            }
            if (flipped_jcc) break;
        }
        REQUIRE(flipped_jcc);
        CHECK(verify_x64_mc_equivalence_certified(*fn, *post_ra, bad, copts).equiv.is_counterexample());

        std::string err;
        CHECK(!verify_x64_mc_certificate(*fn, *post_ra, bad, cert, copts, &err));
        CHECK(!err.empty());
    }

    // High-pressure spills + callee-saved push/pop + RIP-relative constant pool + decoded epilogue mutation!
    {
        auto smod = parse_verified_mir(make_spill_and_pool_mir("x64_spill_pool", 14));
        const Function* fn = smod->get_function("x64_spill_pool");
        REQUIRE(fn != nullptr);
        auto post_ra = lower_and_regalloc_x64(*smod, *fn);
        CHECK(post_ra->frame.num_spill_slots > 0);
        CHECK(post_ra->frame.saved_callee_gprs != 0);

        CompilationResult cr = compile_lir_to_x64(*post_ra, Target::x64_linux());
        const std::vector<uint8_t>& bytes = cr.code_buffer.bytes();
        CertifiedMirEquivResult cert = verify_x64_mc_equivalence_certified(*fn, *post_ra, bytes, copts);
        CHECK(cert.is_equivalent());
        std::string err;
        CHECK(verify_x64_mc_certificate(*fn, *post_ra, bytes, cert, copts, &err));

        X64McCfg cfg;
        std::string derr;
        REQUIRE(build_x64_mc_cfg(bytes, cfg, derr));
        std::vector<uint8_t> bad_epi = bytes;
        bool mutated_pop = false;
        for (const auto& blk : cfg.blocks) {
            if (blk.insns.empty() || !blk.insns.back().is_ret) continue;
            for (size_t k = blk.insns.size() - 1; k-- > 0;) {
                const auto& ins = blk.insns[k];
                if (!ins.is_vex && ins.esc == 0 && ins.op >= 0x58 && ins.op <= 0x5F) {
                    for (size_t p = ins.start; p < ins.end; ++p) bad_epi[p] = 0x90;
                    mutated_pop = true;
                    break;
                }
            }
            if (mutated_pop) break;
        }
        REQUIRE(mutated_pop);
        CHECK(verify_x64_mc_equivalence_certified(*fn, *post_ra, bad_epi, copts).equiv.is_counterexample());
    }

    // Adversarial regression (Finding 1): buggy MC writing into private stack / caller frame
    // MUST NOT make `valid_caller_mem` vacuous or hide caller-frame clobbers!
    {
        const Function* fn = mod->get_function("id_i64");
        auto post_ra = lower_and_regalloc_x64(*mod, *fn);
        // Buggy MC: mov [rsp + 16], rdi; mov rax, rdi; ret  (clobbers caller's stack frame!)
        std::vector<uint8_t> caller_clobber = {
            0x48, 0x89, 0x7C, 0x24, 0x10, // mov [rsp+16], rdi
            0x48, 0x89, 0xF8,             // mov rax, rdi
            0xC3                          // ret
        };
        CHECK(verify_x64_mc_equivalence_certified(*fn, *post_ra, caller_clobber, copts).equiv.is_counterexample());

        // Buggy MC: mov [rsp + rdi], rdi; mov rax, rdi; ret (symbolic-offset stack write!)
        std::vector<uint8_t> sym_stack_clobber = {
            0x48, 0x89, 0x3C, 0x3C,       // mov [rsp+rdi], rdi
            0x48, 0x89, 0xF8,             // mov rax, rdi
            0xC3                          // ret
        };
        CHECK(verify_x64_mc_equivalence_certified(*fn, *post_ra, sym_stack_clobber, copts).equiv.is_counterexample());

        // Buggy MC: writes to private address 0x7FFC000000008000 AND returns rdi + 1
        // (Previously adding MC addresses to valid_caller_mem would make valid_caller_mem == false!)
        std::vector<uint8_t> priv_addr_wrong_ret = {
            0x48, 0xB8, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00, 0xFC, 0x7F, // movabs rax, 0x7FFC000000008000
            0x48, 0x89, 0x38,             // mov [rax], rdi
            0x48, 0x8D, 0x47, 0x01,       // lea rax, [rdi+1]
            0xC3                          // ret
        };
        CHECK(verify_x64_mc_equivalence_certified(*fn, *post_ra, priv_addr_wrong_ret, copts).equiv.is_counterexample());
    }

    // Adversarial regression (Findings 6 & 7): 8-bit shift count >= 8 masks by 0x1F (not 7),
    // and 0x63 without REX.W does NOT sign-extend to 64 bits.
    {
        const Function* fn = mod->get_function("id_i64");
        auto post_ra = lower_and_regalloc_x64(*mod, *fn);
        // mov rax, rdi; shl al, 8 -> al becomes 0 (if mistakenly masked mod 8, shl al, 0 == identity!)
        std::vector<uint8_t> shl8_by_8 = {
            0x48, 0x89, 0xF8,       // mov rax, rdi
            0xC0, 0xE0, 0x08,       // shl al, 8  -> clears AL!
            0xC3                    // ret
        };
        CHECK(verify_x64_mc_equivalence_certified(*fn, *post_ra, shl8_by_8, copts).equiv.is_counterexample());

        // movsxd eax, edi (0x63 without REX.W) zeroes upper 32 bits, unlike movsxd rax, edi!
        std::vector<uint8_t> movsxd_no_rexw = {
            0x63, 0xC7,             // mov eax, edi (no REX.W -> 32-bit zero-extended)
            0xC3
        };
        CHECK(verify_x64_mc_equivalence_certified(*fn, *post_ra, movsxd_no_rexw, copts).equiv.is_counterexample());
    }
}

TEST_CASE("Formal MC TV - Certified AArch64 Emission (Branches, Memory, CLZ/FP, Spills) + Adversarial Regressions") {
    CertifiedMirEquivOptions copts;
    copts.raw_no_rewrite = true;
    copts.prefer_lrat_only = true;
    copts.retain_sat_proof = true;
    copts.equiv_opts.max_sat_conflicts = 50000;

    auto mod = parse_verified_mir(kMcCorpusMir);
    for (const char* fname : {"branch_mem_mix", "udiv_sdiv_sext_i64", "clz_and_fp"}) {
        const Function* fn = mod->get_function(fname);
        REQUIRE(fn != nullptr);
        auto post_ra = lower_and_regalloc_arm64(*mod, *fn);

        CertifiedMirEquivResult cert = verify_arm64_emit_certified(*fn, *post_ra, Target::aarch64_macos(), copts);
        if (!cert.is_equivalent()) {
            std::cerr << "ARM64 MC TV failed on @" << fname << ": " << cert.equiv.diagnostic << "\n";
        }
        CHECK(cert.is_equivalent());
        CHECK(cert.cert_kind == ProofCertificateKind::LratSatProof);
        CHECK(cert.proof_steps_checked > 0);

        aarch64::AArch64CompilationResult cr = aarch64::compile_lir_to_aarch64(*post_ra, Target::aarch64_macos());
        std::string err;
        CHECK(verify_arm64_mc_certificate(*fn, *post_ra, cr.code_buffer.bytes(), cert, copts, &err));
        if (!err.empty()) std::cerr << "ARM64 MC cert err: " << err << "\n";
    }

    // Decoded-offset mutation: invert B.cond in `@branch_mem_mix` -> Counterexample!
    {
        const Function* fn = mod->get_function("branch_mem_mix");
        auto post_ra = lower_and_regalloc_arm64(*mod, *fn);
        aarch64::AArch64CompilationResult cr = aarch64::compile_lir_to_aarch64(*post_ra, Target::aarch64_macos());
        const std::vector<uint8_t>& bytes = cr.code_buffer.bytes();
        CertifiedMirEquivResult cert = verify_arm64_mc_equivalence_certified(*fn, *post_ra, bytes, copts);
        REQUIRE(cert.is_equivalent());

        Arm64McCfg cfg;
        std::string derr;
        REQUIRE(build_arm64_mc_cfg(bytes, cfg, derr));

        std::vector<uint8_t> bad_br = bytes;
        bool flipped_bcond = false;
        for (const auto& blk : cfg.blocks) {
            for (const auto& wi : blk.insns) {
                if (wi.is_cond_branch && (wi.word & 0xFF000010u) == 0x54000000u) {
                    uint32_t mutated = wi.word ^ 1u;
                    std::memcpy(&bad_br[wi.pc], &mutated, 4);
                    flipped_bcond = true;
                    break;
                }
            }
            if (flipped_bcond) break;
        }
        REQUIRE(flipped_bcond);
        CHECK(verify_arm64_mc_equivalence_certified(*fn, *post_ra, bad_br, copts).equiv.is_counterexample());
        std::string err;
        CHECK(!verify_arm64_mc_certificate(*fn, *post_ra, bad_br, cert, copts, &err));
    }

    // High-pressure spills + callee-saved STP/LDP + literal pool LDR + decoded epilogue mutation!
    {
        auto smod = parse_verified_mir(make_spill_and_pool_mir("arm64_spill_pool", 30));
        const Function* fn = smod->get_function("arm64_spill_pool");
        REQUIRE(fn != nullptr);
        auto post_ra = lower_and_regalloc_arm64(*smod, *fn);
        CHECK(post_ra->frame.num_spill_slots > 0);
        CHECK(post_ra->frame.saved_callee_gprs != 0);

        aarch64::AArch64CompilationResult cr = aarch64::compile_lir_to_aarch64(*post_ra, Target::aarch64_macos());
        const std::vector<uint8_t>& bytes = cr.code_buffer.bytes();
        CertifiedMirEquivResult cert = verify_arm64_mc_equivalence_certified(*fn, *post_ra, bytes, copts);
        CHECK(cert.is_equivalent());
        std::string err;
        CHECK(verify_arm64_mc_certificate(*fn, *post_ra, bytes, cert, copts, &err));

        Arm64McCfg cfg;
        std::string derr;
        REQUIRE(build_arm64_mc_cfg(bytes, cfg, derr));
        std::vector<uint8_t> bad_epi = bytes;
        bool nopped_ldp = false;
        for (const auto& blk : cfg.blocks) {
            if (blk.insns.empty() || !blk.insns.back().is_ret) continue;
            for (size_t k = blk.insns.size() - 1; k-- > 0;) {
                uint32_t w = blk.insns[k].word;
                if ((w & 0x3A400000u) == 0x28400000u) {
                    uint32_t nop = 0xD503201Fu;
                    std::memcpy(&bad_epi[blk.insns[k].pc], &nop, 4);
                    nopped_ldp = true;
                    break;
                }
            }
            if (nopped_ldp) break;
        }
        REQUIRE(nopped_ldp);
        CHECK(verify_arm64_mc_equivalence_certified(*fn, *post_ra, bad_epi, copts).equiv.is_counterexample());
    }

    // Adversarial regression (Findings 1, 9): AArch64 caller-frame clobber (`STR X0, [SP, #16]`)
    // AND 64-bit `EXTR X0, X0, X0, #1` (N=1, sf=1) must be decoded & caught as non-identity!
    {
        const Function* fn = mod->get_function("id_i64");
        auto post_ra = lower_and_regalloc_arm64(*mod, *fn);

        auto pack_words = [](std::initializer_list<uint32_t> ws) {
            std::vector<uint8_t> out(ws.size() * 4);
            size_t i = 0;
            for (uint32_t w : ws) { std::memcpy(&out[i * 4], &w, 4); ++i; }
            return out;
        };
        // STR X0, [SP, #16] (0xF9000BE0); RET (0xD65F03C0) -> caller stack clobber!
        auto caller_clobber = pack_words({0xF9000BE0u, 0xD65F03C0u});
        CHECK(verify_arm64_mc_equivalence_certified(*fn, *post_ra, caller_clobber, copts).equiv.is_counterexample());

        // EXTR X0, X0, X0, #1 (sf=1, N=1, Rm=0, imms=1, Rn=0, Rd=0 -> 0x93C00400); RET -> Counterexample (NOT Unsupported)!
        auto extr64 = pack_words({0x93C00400u, 0xD65F03C0u});
        CHECK(verify_arm64_mc_equivalence_certified(*fn, *post_ra, extr64, copts).equiv.is_counterexample());
    }
}

TEST_CASE("Formal Bytecode TV - Certified MIR == FastInterpreter Bytecode + Switch/Loop/Adversarial Regressions") {
    auto mod = parse_verified_mir(R"(
module @bc_corpus

func @arith_branch_mem(%a: i64, %b: i64, %p: ptr) -> i64 {
bb0:
  %stk = alloca 8, 8
  store.i64 %stk, 0, %a
  %c1 = iconst.i64 42
  %s = add.i64 %a, %c1
  %lt = slt.i64 %a, %b
  br_if %lt, bb1, bb2
bb1:
  store.i64 %p, 0, %s
  %x = xor.i64 %s, %b
  br bb3(%x)
bb2:
  store.i64 %p, 0, %b
  %y = sub.i64 %a, %b
  br bb3(%y)
bb3(%v: i64):
  %ld = load.i64 %p, 0
  %sld = load.i64 %stk, 0
  %r = add.i64 %v, %ld
  %r2 = xor.i64 %r, %sld
  ret %r2
}

func @sdiv_and_select(%x: i32, %y: i32, %z: i32) -> i32 {
bb0:
  %q = sdiv.i32 %x, %y
  %ovf = sadd_overflow.i32 %q, %z
  %sel = select.i32 %ovf, %x, %q
  ret %sel
}

func @fp_math(%a: f64, %b: f64) -> f64 {
bb0:
  %s = add.f64 %a, %b
  %d = sub.f64 %a, %b
  %p = mul.f64 %s, %d
  ret %p
}

func @trap_path(%x: i64) -> i64 {
bb0:
  %z = iconst.i64 0
  %eq = eq.i64 %x, %z
  br_if %eq, bb1, bb2
bb1:
  unreachable
bb2:
  ret %x
}

func @switch_dispatch(%x: i32) -> i32 {
bb0:
  switch %x, default: bb_def, [1: bb1, 5: bb2, 9: bb3]
bb1:
  %c1 = iconst.i32 10
  ret %c1
bb2:
  %c2 = iconst.i32 20
  ret %c2
bb3:
  %c3 = iconst.i32 30
  ret %c3
bb_def:
  %c0 = iconst.i32 99
  ret %c0
}

func @loop_alloca(%n: i64, %v: i64) -> i64 {
bb0:
  %c0 = iconst.i64 0
  %c1 = iconst.i64 1
  %c2 = iconst.i64 2
  %bnd = and.i64 %n, %c1
  br bb1(%c0, %v)
bb1(%i: i64, %acc: i64):
  %lt = slt.i64 %i, %bnd
  br_if %lt, bb2, bb3
bb2:
  %slot = alloca 8, 8
  %nxt = add.i64 %acc, %c2
  store.i64 %slot, 0, %nxt
  %ld = load.i64 %slot, 0
  %ni = add.i64 %i, %c1
  br bb1(%ni, %ld)
bb3:
  ret %acc
}
)");

    CertifiedMirEquivOptions copts;
    copts.raw_no_rewrite = true;
    copts.prefer_lrat_only = true;
    copts.retain_sat_proof = true;
    copts.equiv_opts.loop_unroll_bound = 3;

    BytecodeCompiler compiler;
    for (const char* fname : {"arith_branch_mem", "sdiv_and_select", "fp_math",
                              "trap_path", "switch_dispatch", "loop_alloca"}) {
        const Function* fn = mod->get_function(fname);
        REQUIRE(fn != nullptr);

        // Exercise one-shot `verify_bytecode_compile_certified` wrapper!
        CertifiedMirEquivResult wcert = verify_bytecode_compile_certified(*fn, copts);
        if (!wcert.is_equivalent()) {
            std::cerr << "Bytecode TV failed on @" << fname << ": " << wcert.equiv.diagnostic << "\n";
        }
        CHECK(wcert.is_equivalent());
        CHECK(wcert.cert_kind == ProofCertificateKind::LratSatProof);
        CHECK(wcert.proof_steps_checked > 0);

        auto bfn = compiler.compile(*fn);
        REQUIRE(bfn != nullptr);
        std::string err;
        CHECK(verify_bytecode_certificate(*fn, *bfn, wcert, copts, &err));
        if (!err.empty()) std::cerr << "Bytecode cert err: " << err << "\n";
    }

    // Negative mutation 1: flip `add_i64` -> `sub_i64` -> Counterexample + forged cert rejected!
    {
        const Function* fn = mod->get_function("arith_branch_mem");
        auto bfn = compiler.compile(*fn);
        REQUIRE(bfn != nullptr);
        CertifiedMirEquivResult cert = verify_bytecode_equivalence_certified(*fn, *bfn, copts);
        REQUIRE(cert.is_equivalent());

        bool mutated = false;
        for (BytecodeWord& w : bfn->code) {
            if (decode_op(w) == BytecodeOp::add_i64) {
                w = (w & ~uint64_t(0xFF)) | static_cast<uint64_t>(BytecodeOp::sub_i64);
                mutated = true;
                break;
            }
        }
        REQUIRE(mutated);
        CHECK(verify_bytecode_equivalence_certified(*fn, *bfn, copts).equiv.is_counterexample());

        std::string err;
        CHECK(!verify_bytecode_certificate(*fn, *bfn, cert, copts, &err));
        CHECK(!err.empty());
    }

    // Adversarial regression (Finding 4): unsorted `SwitchTable::cases` breaks FastInterpreter binary search!
    {
        const Function* fn = mod->get_function("switch_dispatch");
        auto bfn = compiler.compile(*fn);
        REQUIRE(bfn != nullptr && !bfn->switch_tables.empty());
        std::reverse(bfn->switch_tables[0].cases.begin(), bfn->switch_tables[0].cases.end());
        CHECK(verify_bytecode_equivalence_certified(*fn, *bfn, copts).equiv.is_counterexample());
    }

    // Adversarial regression (Finding 2): untrusted bytecode executing `INT64_MIN / -1` on the
    // `unreachable` trap path MUST NOT silence MIR's `unreachable` trap!
    {
        const Function* fn = mod->get_function("trap_path");
        auto bfn = compiler.compile(*fn);
        REQUIRE(bfn != nullptr);
        // Build bytecode that instead of `unreachable` executes `sdiv_i64(INT64_MIN, -1)` and returns `%x`.
        BytecodeFunction forged("trap_path", Type::i64(), {Type::i64()});
        forged.num_registers = 4;
        uint32_t k_smin = forged.add_constant(0x8000000000000000ULL);
        uint32_t k_neg1 = forged.add_constant(~0ULL);
        forged.emit(encode_ai(BytecodeOp::load_const, 1, static_cast<int32_t>(k_smin)));
        forged.emit(encode_ai(BytecodeOp::load_const, 2, static_cast<int32_t>(k_neg1)));
        forged.emit(encode_abc(BytecodeOp::sdiv_i64, 3, 1, 2)); // wraps INT64_MIN / -1
        forged.emit(encode_abc(BytecodeOp::ret, 0, 0, 0));
        CHECK(verify_bytecode_equivalence_certified(*fn, forged, copts).equiv.is_counterexample());
    }

    // Adversarial regression (Finding 3): `ret_void` on non-void function + ABI signature mismatch!
    {
        const Function* fn = mod->get_function("trap_path");
        auto bfn = compiler.compile(*fn);
        REQUIRE(bfn != nullptr);
        bool mutated = false;
        for (BytecodeWord& w : bfn->code) {
            if (decode_op(w) == BytecodeOp::ret) {
                w = encode_abc(BytecodeOp::ret_void, 0, 0, 0);
                mutated = true;
                break;
            }
        }
        REQUIRE(mutated);
        CHECK(verify_bytecode_equivalence_certified(*fn, *bfn, copts).equiv.is_counterexample());

        auto bad_sig = compiler.compile(*fn);
        REQUIRE(bad_sig != nullptr);
        bad_sig->return_type = Type::i32();
        CHECK(verify_bytecode_equivalence_certified(*fn, *bad_sig, copts).equiv.is_counterexample());

        auto bad_regs = compiler.compile(*fn);
        REQUIRE(bad_regs != nullptr);
        bad_regs->num_registers = 0;
        CHECK(verify_bytecode_equivalence_certified(*fn, *bad_regs, copts).equiv.is_counterexample());
    }
}

#ifdef BRASS_STANDALONE_TEST
BRASS_TEST_MAIN()
#endif
