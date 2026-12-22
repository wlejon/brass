#include "test_framework.hpp"

#include <brass/codegen/linear_scan.hpp>
#include <brass/codegen/live_range.hpp>
#include <brass/codegen/peephole.hpp>
#include <brass/mir/parser.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/target/aarch64/aarch64_isel.hpp>
#include <brass/target/calling_conv.hpp>
#include <brass/target/target.hpp>
#include <brass/target/x64/x64_isel.hpp>
#include <brass/verify/arm64_lir_equiv.hpp>
#include <brass/verify/pipeline_tv.hpp>
#include <brass/verify/smt_equiv.hpp>

#include <cstdint>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>

using namespace brass;
using namespace brass::codegen;
using namespace brass::verify;

namespace {

std::unique_ptr<Module> parse_verified_mir(std::string_view src) {
    DiagnosticReporter diag;
    auto mod = parse_module(src, &diag, "<regalloc_arm64_tv_test>");
    REQUIRE(mod != nullptr);
    REQUIRE(!diag.has_errors());
    REQUIRE(verify_module(*mod, &diag));
    REQUIRE(!diag.has_errors());
    return mod;
}

std::unique_ptr<LirFunction> clone_lir(const LirFunction& fn) {
    auto copy = std::make_unique<LirFunction>();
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

    std::unordered_map<uint32_t, LirBlock*> id_map;
    for (const auto& blk : fn.blocks) {
        auto cloned = std::make_unique<LirBlock>(blk->id, blk->name);
        cloned->loop_depth = blk->loop_depth;
        cloned->is_landing_pad = blk->is_landing_pad;
        cloned->cold = blk->cold;
        cloned->rotated_loop_top = blk->rotated_loop_top;
        cloned->rotated_loop_test = blk->rotated_loop_test;
        for (const auto& inst : blk->instructions) {
            if (inst) cloned->append_inst(std::make_unique<LirInst>(*inst));
        }
        id_map[cloned->id] = cloned.get();
        copy->blocks.push_back(std::move(cloned));
    }
    for (size_t i = 0; i < fn.blocks.size(); ++i) {
        for (const LirBlock* succ : fn.blocks[i]->successors) {
            if (succ && id_map.count(succ->id)) link_blocks(*copy->blocks[i], *id_map[succ->id]);
        }
    }
    return copy;
}

// High-pressure MIR function with `n_live` simultaneously live values across a
// branch + LocalSlot alloca + heap store/load, forcing spills and parallel copies.
std::string make_high_pressure_mir(const std::string& fn_name, size_t n_live) {
    std::ostringstream os;
    os << "module @pressure_mod\n"
       << "func @" << fn_name << "(%a: i64, %b: i64, %p: ptr) -> i64 {\n"
       << "bb0:\n"
       << "  %stk = alloca 8, 8\n"
       << "  store.i64 %stk, 0, %a\n";
    for (size_t i = 0; i < n_live; ++i) {
        os << "  %k" << i << " = iconst.i64 " << (i * 7 + 3) << "\n";
        if (i % 3 == 0) {
            os << "  %v" << i << " = add.i64 %a, %k" << i << "\n";
        } else if (i % 3 == 1) {
            os << "  %v" << i << " = xor.i64 %b, %k" << i << "\n";
        } else {
            os << "  %v" << i << " = sub.i64 %a, %v" << (i - 1) << "\n";
        }
    }
    os << "  %cond = slt.i64 %a, %b\n"
       << "  br_if %cond, bb1, bb2\n"
       << "bb1:\n"
       << "  br bb3(%v1, %v0)\n"
       << "bb2:\n"
       << "  br bb3(%v3, %v2)\n"
       << "bb3(%acc0: i64, %sv: i64):\n"
       << "  %sld = load.i64 %stk, 0\n"
       << "  store.i64 %p, 0, %sv\n"
       << "  %sum0 = add.i64 %v0, %v1\n";
    for (size_t i = 2; i < n_live; ++i) {
        os << "  %sum" << (i - 1) << " = add.i64 %sum" << (i - 2) << ", %v" << i << "\n";
    }
    os << "  %tot = xor.i64 %sum" << (n_live - 2) << ", %acc0\n"
       << "  %ld = load.i64 %p, 0\n"
       << "  %mix = xor.i64 %tot, %ld\n"
       << "  %res = xor.i64 %mix, %sld\n"
       << "  ret %res\n"
       << "}\n";
    return os.str();
}

} // namespace

TEST_CASE("Formal Regalloc TV - Certified x64 Pre-RA == Post-RA Under Spill Pressure") {
    auto mod = parse_verified_mir(make_high_pressure_mir("spill_x64", 15));
    const Function* fn = mod->get_function("spill_x64");
    REQUIRE(fn != nullptr);

    x64::X64ISel isel(Target::x64_linux(), CallingConvention::sysv64());
    isel.set_callee_module(mod.get());
    auto post_ra = isel.lower(*fn);
    REQUIRE(post_ra != nullptr);
    post_ra->sort_blocks_rpo();
    auto pre_ra = clone_lir(*post_ra);

    LivenessAnalysis live(*post_ra);
    live.run();
    run_linear_scan_regalloc(*post_ra, live, CallingConvention::sysv64());
    CHECK(post_ra->frame.num_spill_slots > 0);

    CertifiedMirEquivOptions copts;
    copts.raw_no_rewrite = true;
    copts.prefer_lrat_only = true;
    copts.retain_sat_proof = true;
    copts.equiv_opts.max_sat_conflicts = 50000;

    CertifiedMirEquivResult cert = verify_x64_regalloc_equivalence_certified(*fn, *pre_ra, *post_ra, copts);
    if (!cert.is_equivalent()) std::cerr << "x64 regalloc TV failed: " << cert.equiv.diagnostic << "\n";
    CHECK(cert.is_equivalent());
    CHECK(cert.cert_kind == ProofCertificateKind::LratSatProof);
    CHECK(cert.proof_steps_checked > 0);

    std::string err;
    CHECK(verify_x64_regalloc_certificate(*fn, *pre_ra, *post_ra, cert, copts, &err));

    // Also prove MIR == Post-RA x64 LIR directly (closing the MIR -> Post-RA gap) with raw_no_rewrite=true!
    CertifiedMirEquivOptions direct_opts = copts;
    direct_opts.equiv_opts.max_sat_conflicts = 200000;
    CertifiedMirEquivResult direct = verify_x64_isel_equivalence_certified(*fn, *post_ra, direct_opts);
    if (!direct.is_equivalent()) {
        std::cerr << "x64 direct status=" << direct.equiv.status << " diag=" << direct.equiv.diagnostic << "\n";
    }
    CHECK(direct.is_equivalent());
    CHECK(direct.cert_kind == ProofCertificateKind::LratSatProof);
    CHECK(direct.proof_steps_checked > 0);
    CHECK(verify_x64_isel_certificate(*fn, *post_ra, direct, direct_opts, &err));

    // Negative mutation 1: corrupt a SpillSlot operand index -> Counterexample!
    auto bad_spill = clone_lir(*post_ra);
    bool mutated_spill = false;
    for (auto& blk : bad_spill->blocks) {
        for (auto& inst : blk->instructions) {
            for (auto& u : inst->uses) {
                if (u.is_spill_slot()) {
                    u.spill_slot = (u.spill_slot == 0) ? 1 : 0;
                    mutated_spill = true;
                    break;
                }
            }
            if (mutated_spill) break;
        }
        if (mutated_spill) break;
    }
    REQUIRE(mutated_spill);
    CHECK(verify_x64_regalloc_equivalence_certified(*fn, *pre_ra, *bad_spill, copts).equiv.is_counterexample());

    // Negative mutation 2: forged certificate against mutated post_ra must fail zero-SAT check!
    std::string forge_err;
    CHECK(!verify_x64_regalloc_certificate(*fn, *pre_ra, *bad_spill, cert, copts, &forge_err));
    CHECK(!forge_err.empty());

    // Negative mutation 3: strip callee-saved bit from frame.saved_callee_gprs -> Counterexample!
    auto bad_callee = clone_lir(*post_ra);
    REQUIRE(bad_callee->frame.saved_callee_gprs != 0);
    bad_callee->frame.saved_callee_gprs = 0;
    CHECK(verify_x64_regalloc_equivalence_certified(*fn, *pre_ra, *bad_callee, copts).equiv.is_counterexample());

    // Negative mutation 4: writing to a read-only pooled constant slot MUST trap/fail!
    auto bad_const_write = clone_lir(*post_ra);
    int32_t written_slot = -1;
    for (auto& blk : bad_const_write->blocks) {
        for (auto& inst : blk->instructions) {
            for (auto& d : inst->defs) {
                if (d.is_spill_slot()) { written_slot = d.spill_slot; break; }
            }
            if (written_slot >= 0) break;
        }
        if (written_slot >= 0) break;
    }
    REQUIRE(written_slot >= 0);
    bad_const_write->frame.constant_slots.emplace_back(written_slot, 0x123456789ABCDEF0LL);
    CHECK(verify_x64_regalloc_equivalence_certified(*fn, *pre_ra, *bad_const_write, copts).equiv.is_counterexample());
}

TEST_CASE("Formal Regalloc TV - x64 i32 Spills, Constant-Slot Pooling, And 128-Bit Slot Aliasing") {
    // 1) 32-bit i32 register pressure + large 64-bit constants that trigger constant-slot pooling.
    std::ostringstream os;
    os << "module @const_i32_mod\n"
       << "func @i32_and_consts(%x: i32, %y: i32) -> i64 {\n"
       << "bb0:\n";
    for (int i = 0; i < 16; ++i) {
        uint64_t big = 0x1122334455660000ULL + static_cast<uint64_t>(i) * 0x1001ULL;
        os << "  %c" << i << " = iconst.i64 " << static_cast<int64_t>(big) << "\n";
        os << "  %t" << i << " = add.i32 %x, %y\n";
    }
    os << "  %z0 = zext.i64 %t0\n"
       << "  %acc0 = xor.i64 %z0, %c0\n";
    for (int i = 1; i < 16; ++i) {
        os << "  %z" << i << " = zext.i64 %t" << i << "\n"
           << "  %m" << i << " = xor.i64 %z" << i << ", %c" << i << "\n"
           << "  %acc" << i << " = add.i64 %acc" << (i - 1) << ", %m" << i << "\n";
    }
    os << "  ret %acc15\n"
       << "}\n";

    auto mod = parse_verified_mir(os.str());
    const Function* fn = mod->get_function("i32_and_consts");
    REQUIRE(fn != nullptr);

    x64::X64ISel isel(Target::x64_linux(), CallingConvention::sysv64());
    isel.set_callee_module(mod.get());
    auto post_ra = isel.lower(*fn);
    REQUIRE(post_ra != nullptr);
    post_ra->sort_blocks_rpo();
    auto pre_ra = clone_lir(*post_ra);

    LivenessAnalysis live(*post_ra);
    live.run();
    run_linear_scan_regalloc(*post_ra, live, CallingConvention::sysv64());
    CHECK(post_ra->frame.num_spill_slots > 0);
    CHECK(!post_ra->frame.constant_slots.empty());

    CertifiedMirEquivOptions copts;
    copts.raw_no_rewrite = true;
    copts.prefer_lrat_only = true;
    copts.retain_sat_proof = true;
    CertifiedMirEquivResult cert = verify_x64_regalloc_equivalence_certified(*fn, *pre_ra, *post_ra, copts);
    if (!cert.is_equivalent()) std::cerr << "i32+const_slots x64 TV failed: " << cert.equiv.diagnostic << "\n";
    CHECK(cert.is_equivalent());
    std::string err;
    CHECK(verify_x64_regalloc_certificate(*fn, *pre_ra, *post_ra, cert, copts, &err));

    // Mutate a pooled constant slot's value -> Counterexample!
    auto bad_pool = clone_lir(*post_ra);
    bad_pool->frame.constant_slots[0].second ^= 1;
    CHECK(verify_x64_regalloc_equivalence_certified(*fn, *pre_ra, *bad_pool, copts).equiv.is_counterexample());

    // 2) Physical 128-bit spill-slot aliasing on x64 (`slot 1` 16B spans `{slot 1 (lo), slot 0 (hi)}`):
    //    If post_ra stores a 64-bit value to `slot 0` and then writes a 128-bit XMM to `slot 1`,
    //    `slot 0` is clobbered! Regalloc TV MUST catch this aliasing bug!
    auto alias_mod = parse_verified_mir(R"(
module @alias_x64
func @id(%a: i64, %b: f64) -> i64 {
bb0:
  ret %a
}
)");
    const Function* afn = alias_mod->get_function("id");
    REQUIRE(afn != nullptr);
    LirFunction pre_alias, post_alias;
    pre_alias.calling_conv = CallingConvention::sysv64();
    post_alias.calling_conv = CallingConvention::sysv64();
    pre_alias.return_type = post_alias.return_type = Type::i64();
    {
        LirBlock* b = pre_alias.create_block_with_id(0, "bb0");
        auto mv = std::make_unique<LirInst>(LirOpcode::Mov);
        mv->add_def(LirOperand::preg_gpr(x64::GPR::RAX));
        mv->add_use(LirOperand::preg_gpr(x64::GPR::RDI));
        b->append_inst(std::move(mv));
        b->append_inst(std::make_unique<LirInst>(LirOpcode::Ret));
    }
    {
        // post_alias: store rdi -> spill[0]; movaps spill[1] (clobbers spill[0]!), xmm0; reload rax <- spill[0]; ret
        LirBlock* b = post_alias.create_block_with_id(0, "bb0");
        auto st = std::make_unique<LirInst>(LirOpcode::Mov);
        st->add_def(LirOperand::slot(0, 8));
        st->add_use(LirOperand::preg_gpr(x64::GPR::RDI));
        b->append_inst(std::move(st));
        auto vst = std::make_unique<LirInst>(LirOpcode::Movaps);
        vst->add_def(LirOperand::slot(1, 16));
        vst->add_use(LirOperand::preg_xmm(x64::XMM::XMM0, 16));
        b->append_inst(std::move(vst));
        auto ld = std::make_unique<LirInst>(LirOpcode::Mov);
        ld->add_def(LirOperand::preg_gpr(x64::GPR::RAX));
        ld->add_use(LirOperand::slot(0, 8));
        b->append_inst(std::move(ld));
        b->append_inst(std::make_unique<LirInst>(LirOpcode::Ret));
    }
    CHECK(verify_x64_regalloc_equivalence_certified(*afn, pre_alias, post_alias, copts).equiv.is_counterexample());
}

TEST_CASE("Formal Regalloc TV - Certified AArch64 Pre-RA == Post-RA Under Spill Pressure") {
    auto mod = parse_verified_mir(make_high_pressure_mir("spill_arm64", 34));
    const Function* fn = mod->get_function("spill_arm64");
    REQUIRE(fn != nullptr);

    aarch64::AArch64ISel isel(Target::aarch64_macos(), CallingConvention::apple_aapcs64());
    isel.set_callee_module(mod.get());
    auto post_ra = isel.lower(*fn);
    REQUIRE(post_ra != nullptr);
    post_ra->sort_blocks_rpo();
    auto pre_ra = clone_lir(*post_ra);

    LivenessAnalysis live(*post_ra);
    live.run();
    run_linear_scan_regalloc(*post_ra, live, CallingConvention::apple_aapcs64());
    CHECK(post_ra->frame.num_spill_slots > 0);

    CertifiedMirEquivOptions copts;
    copts.raw_no_rewrite = true;
    copts.prefer_lrat_only = true;
    copts.retain_sat_proof = true;
    copts.equiv_opts.max_sat_conflicts = 50000;

    CertifiedMirEquivResult cert = verify_arm64_regalloc_equivalence_certified(*fn, *pre_ra, *post_ra, copts);
    if (!cert.is_equivalent()) std::cerr << "ARM64 regalloc TV failed: " << cert.equiv.diagnostic << "\n";
    CHECK(cert.is_equivalent());
    CHECK(cert.cert_kind == ProofCertificateKind::LratSatProof);
    CHECK(cert.proof_steps_checked > 0);

    std::string err;
    CHECK(verify_arm64_regalloc_certificate(*fn, *pre_ra, *post_ra, cert, copts, &err));

    // Direct MIR == Post-RA AArch64 LIR proof.
    CertifiedMirEquivResult direct = verify_arm64_isel_equivalence_certified(*fn, *post_ra, copts);
    if (!direct.is_equivalent()) {
        std::cerr << "arm64 direct status=" << direct.equiv.status << " diag=" << direct.equiv.diagnostic << "\n";
    }
    CHECK(direct.is_equivalent());
    CHECK(verify_arm64_isel_certificate(*fn, *post_ra, direct, copts, &err));

    // Negative mutation 1: corrupt SpillSlot index -> Counterexample!
    auto bad_spill = clone_lir(*post_ra);
    bool mutated_spill = false;
    for (auto& blk : bad_spill->blocks) {
        for (auto& inst : blk->instructions) {
            for (auto& u : inst->uses) {
                if (u.is_spill_slot()) {
                    u.spill_slot = (u.spill_slot == 0) ? 1 : 0;
                    mutated_spill = true;
                    break;
                }
            }
            if (mutated_spill) break;
        }
        if (mutated_spill) break;
    }
    REQUIRE(mutated_spill);
    CHECK(verify_arm64_regalloc_equivalence_certified(*fn, *pre_ra, *bad_spill, copts).equiv.is_counterexample());

    std::string forge_err;
    CHECK(!verify_arm64_regalloc_certificate(*fn, *pre_ra, *bad_spill, cert, copts, &forge_err));
    CHECK(!forge_err.empty());

    // Negative mutation 2: strip callee-saved bit from frame.saved_callee_gprs -> Counterexample!
    auto bad_callee = clone_lir(*post_ra);
    REQUIRE(bad_callee->frame.saved_callee_gprs != 0);
    bad_callee->frame.saved_callee_gprs = 0;
    CHECK(verify_arm64_regalloc_equivalence_certified(*fn, *pre_ra, *bad_callee, copts).equiv.is_counterexample());
}

TEST_CASE("Formal ARM64 LIR TV - Certified Block, Ret/SP/VecHi Soundness, Multi-Hop Flags, And Peephole") {
    CertifiedMirEquivOptions copts;
    copts.raw_no_rewrite = true;
    copts.prefer_lrat_only = true;
    copts.retain_sat_proof = true;

    // 1) Certified AArch64 block equivalence: `add x0, x1, x1` == `lsl x0, x1, #1`
    LirBlock before(0, "bb0");
    {
        auto inst = std::make_unique<LirInst>(LirOpcode::Add);
        inst->add_def(LirOperand::preg_aarch64_gpr(aarch64::GPR::X0));
        inst->add_use(LirOperand::preg_aarch64_gpr(aarch64::GPR::X1));
        inst->add_use(LirOperand::preg_aarch64_gpr(aarch64::GPR::X1));
        before.append_inst(std::move(inst));
    }
    LirBlock after(0, "bb0");
    {
        auto inst = std::make_unique<LirInst>(LirOpcode::Shl);
        inst->add_def(LirOperand::preg_aarch64_gpr(aarch64::GPR::X0));
        inst->add_use(LirOperand::preg_aarch64_gpr(aarch64::GPR::X1));
        inst->add_use(LirOperand::imm(1, 8));
        after.append_inst(std::move(inst));
    }

    CertifiedLirEquivResult blk_cert = verify_arm64_lir_block_equivalence_certified(
        before, after, kArm64AllGprsAndSpMask, kArm64AllVecMask, /*check_flags=*/true, UINT32_MAX, copts);
    CHECK(blk_cert.is_equivalent());
    CHECK(blk_cert.cert_kind == ProofCertificateKind::LratSatProof);
    CHECK(blk_cert.proof_steps_checked > 0);
    std::string err;
    CHECK(verify_arm64_lir_block_certificate(
        before, after, blk_cert, kArm64AllGprsAndSpMask, kArm64AllVecMask, true, UINT32_MAX, copts, &err));

    // 2) Negative: scalar `Movsd v0, v0` zeros `v0[127:64]`, so it is NOT equivalent to Nop!
    LirBlock nop_blk(0, "nop"), clobber_vhi(0, "nop");
    {
        auto inst = std::make_unique<LirInst>(LirOpcode::Movsd);
        inst->add_def(LirOperand::preg_aarch64_fpr(aarch64::FPR::V0));
        inst->add_use(LirOperand::preg_aarch64_fpr(aarch64::FPR::V0));
        clobber_vhi.append_inst(std::move(inst));
    }
    CHECK(verify_arm64_lir_block_equivalence_certified(
        nop_blk, clobber_vhi, kArm64AllGprsAndSpMask, kArm64AllVecMask, true, UINT32_MAX, copts).equiv.is_counterexample());

    // 3) Negative: corrupting SP in a function block MUST be caught!
    LirFunction sp_before, sp_after;
    sp_before.create_block_with_id(0, "bb0");
    {
        LirBlock* b = sp_after.create_block_with_id(0, "bb0");
        auto inst = std::make_unique<LirInst>(LirOpcode::Add);
        inst->add_def(LirOperand::preg_aarch64_gpr(aarch64::GPR::SP));
        inst->add_use(LirOperand::preg_aarch64_gpr(aarch64::GPR::SP));
        inst->add_use(LirOperand::imm(16, 8));
        b->append_inst(std::move(inst));
    }
    CHECK(verify_arm64_lir_function_equivalence_certified(sp_before, sp_after, copts).equiv.is_counterexample());

    // 4) Negative: deleting `Ret` in a non-final block MUST be caught (never treated as fallthrough)!
    LirFunction ret_before, ret_after;
    {
        LirBlock* b0 = ret_before.create_block_with_id(0, "bb0");
        b0->append_inst(std::make_unique<LirInst>(LirOpcode::Ret));
        LirBlock* b1 = ret_before.create_block_with_id(1, "bb1");
        b1->append_inst(std::make_unique<LirInst>(LirOpcode::Ret));
    }
    {
        ret_after.create_block_with_id(0, "bb0"); // Ret deleted -> falls through to bb1!
        LirBlock* b1 = ret_after.create_block_with_id(1, "bb1");
        b1->append_inst(std::make_unique<LirInst>(LirOpcode::Ret));
    }
    CHECK(verify_arm64_lir_function_equivalence_certified(ret_before, ret_after, copts).equiv.is_counterexample());

    // 5) Multi-hop transitive NZCV flag liveness (even with empty `successors` edges, via Jmp labels!):
    LirFunction fn_b, fn_a;
    auto build_multihop = [](LirFunction& f, bool include_cmp) {
        LirBlock* b0 = f.create_block_with_id(0, "bb0");
        LirBlock* b1 = f.create_block_with_id(1, "bb1");
        LirBlock* b2 = f.create_block_with_id(2, "bb2");
        if (include_cmp) {
            auto cmp = std::make_unique<LirInst>(LirOpcode::Cmp);
            cmp->add_use(LirOperand::preg_aarch64_gpr(aarch64::GPR::X0));
            cmp->add_use(LirOperand::preg_aarch64_gpr(aarch64::GPR::X1));
            b0->append_inst(std::move(cmp));
        }
        auto j1 = std::make_unique<LirInst>(LirOpcode::Jmp);
        j1->add_use(LirOperand::label(1));
        b0->append_inst(std::move(j1));
        auto mv = std::make_unique<LirInst>(LirOpcode::Mov);
        mv->add_def(LirOperand::preg_aarch64_gpr(aarch64::GPR::X2));
        mv->add_use(LirOperand::preg_aarch64_gpr(aarch64::GPR::X3));
        b1->append_inst(std::move(mv));
        auto j2 = std::make_unique<LirInst>(LirOpcode::Jmp);
        j2->add_use(LirOperand::label(2));
        b1->append_inst(std::move(j2));
        auto cset = std::make_unique<LirInst>(LirOpcode::Setcc);
        cset->condition = x64::Condition::E;
        cset->add_def(LirOperand::preg_aarch64_gpr(aarch64::GPR::X0));
        b2->append_inst(std::move(cset));
    };
    build_multihop(fn_b, true);
    build_multihop(fn_a, false);
    CHECK(verify_arm64_lir_function_equivalence_certified(fn_b, fn_a, copts).equiv.is_counterexample());

    // 6) Non-vacuous AArch64 peephole verification: construct LIR with redundant self-move & add #0
    //    that PeepholeOptimizer genuinely rewrites, verify LRAT proof > 0 steps & forgery rejection!
    LirFunction peep_fn;
    peep_fn.name = "arm64_peep_nonvacuous";
    peep_fn.calling_conv = CallingConvention::apple_aapcs64();
    peep_fn.return_type = Type::i64();
    {
        LirBlock* b0 = peep_fn.create_block_with_id(0, "bb0");
        auto self_mv = std::make_unique<LirInst>(LirOpcode::Mov);
        self_mv->add_def(LirOperand::preg_aarch64_gpr(aarch64::GPR::X0));
        self_mv->add_use(LirOperand::preg_aarch64_gpr(aarch64::GPR::X0));
        b0->append_inst(std::move(self_mv));
        auto add0 = std::make_unique<LirInst>(LirOpcode::Add);
        add0->add_def(LirOperand::preg_aarch64_gpr(aarch64::GPR::X0));
        add0->add_use(LirOperand::preg_aarch64_gpr(aarch64::GPR::X0));
        add0->add_use(LirOperand::imm(0, 8));
        b0->append_inst(std::move(add0));
        b0->append_inst(std::make_unique<LirInst>(LirOpcode::Ret));
    }
    auto peep_after = clone_lir(peep_fn);
    run_lir_peephole_optimizations(*peep_after);
    CHECK(peep_after->blocks[0]->instructions.size() < peep_fn.blocks[0]->instructions.size());

    CertifiedLirEquivResult peep_cert = verify_arm64_peephole_certified(peep_fn, copts);
    CHECK(peep_cert.is_equivalent());
    CHECK(peep_cert.cert_kind == ProofCertificateKind::LratSatProof);
    CHECK(peep_cert.proof_steps_checked > 0);
    CHECK(verify_arm64_peephole_certificate(peep_fn, peep_cert, copts, &err));

    // Forge certificate hash -> zero-SAT verifier must reject!
    CertifiedLirEquivResult forged = peep_cert;
    forged.query_smt2_sha256.bytes[0] ^= 0xFFu;
    std::string forge_err;
    CHECK(!verify_arm64_peephole_certificate(peep_fn, forged, copts, &forge_err));
    CHECK(!forge_err.empty());
}

TEST_CASE("Formal Pipeline TV - End-to-End ISel + Regalloc + Peephole Across x64 And AArch64") {
    auto mod = parse_verified_mir(R"(
module @full_backend_tv

func @compute(%a: i64, %b: i64, %c: i64) -> i64 {
bb0:
  %s = add.i64 %a, %b
  %d = sub.i64 %s, %c
  %k = slt.i64 %d, %a
  br_if %k, bb1, bb2
bb1:
  %x = xor.i64 %d, %b
  ret %x
bb2:
  %y = add.i64 %d, %c
  ret %y
}
)");

    PipelineTvOptions opts;
    opts.verify_certificates = true;
    opts.strict_require_proven = true;
    opts.verify_regalloc = true;
    opts.verify_x64_peephole = true;
    opts.verify_arm64_peephole = true;
    opts.cert_opts.raw_no_rewrite = true;

    PipelineTvReport report = verify_module_isel_certified(*mod, /*check_x64=*/true, /*check_arm64=*/true,
                                                           /*x64_avx=*/false, opts);
    if (!report.ok) std::cerr << report.format_summary() << "\n";
    CHECK(report.ok);
    CHECK_EQ(report.passes_checked, uint64_t(6));
    CHECK_EQ(report.proven_certified, uint64_t(6));
    CHECK_EQ(report.counterexamples, uint64_t(0));
    CHECK_EQ(report.certificate_failures, uint64_t(0));
    CHECK(report.total_proof_steps_checked > 0);
    for (const auto& rec : report.records) {
        CHECK(rec.certified);
        CHECK(rec.certificate_rechecked);
        CHECK(rec.proof_steps_checked > 0);
    }
}

#ifdef BRASS_STANDALONE_TEST
BRASS_TEST_MAIN()
#endif
