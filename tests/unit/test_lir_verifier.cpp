#include "test_framework.hpp"

#include <brass/codegen/instruction_scheduler.hpp>
#include <brass/codegen/linear_scan.hpp>
#include <brass/codegen/lir_verifier.hpp>
#include <brass/codegen/live_range.hpp>
#include <brass/codegen/peephole.hpp>
#include <brass/mir/parser.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/target/aarch64/aarch64_isel.hpp>
#include <brass/target/x64/x64_isel.hpp>

#include <memory>
#include <string>

using namespace brass;
using namespace brass::codegen;

namespace {

bool has_error_substr(const LirVerifyResult& r, std::string_view needle) {
    for (const std::string& e : r.errors) {
        if (e.find(needle) != std::string::npos) return true;
    }
    return false;
}

std::unique_ptr<LirFunction> make_x64_fn(std::string name) {
    auto fn = std::make_unique<LirFunction>();
    fn->name = std::move(name);
    fn->return_type = Type::i64();
    fn->calling_conv = CallingConvention::sysv64();
    return fn;
}

std::unique_ptr<LirFunction> make_a64_fn(std::string name) {
    auto fn = std::make_unique<LirFunction>();
    fn->name = std::move(name);
    fn->return_type = Type::i64();
    fn->calling_conv = CallingConvention::aapcs64();
    return fn;
}

} // namespace

TEST_CASE("LIR Verifier - rejects float/vector sharing of a GC-ref spill slot (d431343c class)") {
    // Direct vreg_table collision: a double VReg assigned to a GC-ref spill slot.
    auto fn = make_x64_fn("slot_clash");
    fn->frame.num_spill_slots = 2;
    fn->frame.spill_slot_is_gcref = {true, false};
    VReg f64_v = fn->allocate_vreg(RegClass::XMM, 8, /*is_gcref=*/false);
    fn->get_vreg_info(f64_v).is_spilled = true;
    fn->get_vreg_info(f64_v).assigned_spill_slot = 0;
    LirBlock* b0 = fn->create_block("b0");

    auto st = std::make_unique<LirInst>(LirOpcode::Addsd);
    st->add_def(LirOperand::preg_xmm(x64::XMM::XMM0, 8));
    st->add_use(LirOperand::preg_xmm(x64::XMM::XMM0, 8));
    st->add_use(LirOperand::slot(0, 8));
    b0->append_inst(std::move(st));

    auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
    ret->add_use(LirOperand::preg_gpr(x64::GPR::RAX, 8));
    b0->append_inst(std::move(ret));

    const LirVerifyResult r = verify_post_ra_lir(*fn, fn->calling_conv);
    CHECK(!r.ok);
    CHECK(has_error_substr(r, "shares GC-ref spill slot 0"));
    CHECK(has_error_substr(r, "XMM/FPR instruction accesses GC-ref spill slot 0"));

    // Raw 8-byte Movsd bitcast copy between XMM and a GC-ref spill slot is valid
    // (direct_slot_copy folds Movq_gx/Movq_xg for NaN-boxed tagged values).
    auto fn_ok = make_x64_fn("tagged_movsd_bitcast");
    fn_ok->frame.num_spill_slots = 1;
    fn_ok->frame.spill_slot_is_gcref = {true};
    VReg tag_v = fn_ok->allocate_vreg(RegClass::GPR, 8, /*is_gcref=*/true, /*is_tagged=*/true);
    fn_ok->get_vreg_info(tag_v).is_spilled = true;
    fn_ok->get_vreg_info(tag_v).assigned_spill_slot = 0;
    LirBlock* okb = fn_ok->create_block("b0");
    auto st0 = std::make_unique<LirInst>(LirOpcode::Mov);
    st0->add_def(LirOperand::slot(0, 8));
    st0->add_use(LirOperand::preg_gpr(x64::GPR::RDI, 8));
    okb->append_inst(std::move(st0));
    auto ld_f = std::make_unique<LirInst>(LirOpcode::Movsd);
    ld_f->add_def(LirOperand::preg_xmm(x64::XMM::XMM0, 8));
    ld_f->add_use(LirOperand::slot(0, 8));
    okb->append_inst(std::move(ld_f));
    auto ret_ok = std::make_unique<LirInst>(LirOpcode::Ret);
    ret_ok->add_use(LirOperand::preg_gpr(x64::GPR::RAX, 8));
    okb->append_inst(std::move(ret_ok));
    CHECK(verify_post_ra_lir(*fn_ok, fn_ok->calling_conv).ok);

    // Wide 16-byte vector slot overlapping GC-ref slot 0 (x64 slots grow downward: slot 1 covers {0, 1}).
    auto fn2 = make_x64_fn("wide_overlap");
    fn2->frame.num_spill_slots = 2;
    fn2->frame.spill_slot_is_gcref = {true, false};
    LirBlock* wb = fn2->create_block("b0");
    auto vst = std::make_unique<LirInst>(LirOpcode::Movaps);
    vst->add_def(LirOperand::slot(1, 16));
    vst->add_use(LirOperand::preg_xmm(x64::XMM::XMM0, 16));
    wb->append_inst(std::move(vst));
    wb->append_inst(std::make_unique<LirInst>(LirOpcode::Ret));

    const LirVerifyResult r2 = verify_post_ra_lir(*fn2, fn2->calling_conv);
    CHECK(!r2.ok);
    CHECK(has_error_substr(r2, "overlaps GC-ref spill slot 0"));
}

TEST_CASE("LIR Verifier - rejects missing GC root across call and caller-saved GC roots") {
    // Missing GC-ref spill slot in live_gcrefs across a collecting call.
    {
        auto fn = make_x64_fn("missing_root");
        fn->frame.num_spill_slots = 1;
        fn->frame.spill_slot_is_gcref = {true};
        fn->frame.has_calls = true;
        LirBlock* b0 = fn->create_block("b0");

        auto store = std::make_unique<LirInst>(LirOpcode::Mov);
        store->add_def(LirOperand::slot(0, 8));
        store->add_use(LirOperand::preg_gpr(x64::GPR::RDI, 8));
        b0->append_inst(std::move(store));

        auto call = std::make_unique<LirInst>(LirOpcode::Call);
        call->callee_symbol = "gc_fn";
        call->add_use(LirOperand::symbol("gc_fn"));
        call->clobbered_gprs = fn->calling_conv.caller_saved_gpr_mask();
        call->clobbered_xmms = fn->calling_conv.caller_saved_xmm_mask();
        b0->append_inst(std::move(call));

        auto load = std::make_unique<LirInst>(LirOpcode::Mov);
        load->add_def(LirOperand::preg_gpr(x64::GPR::RAX, 8));
        load->add_use(LirOperand::slot(0, 8));
        b0->append_inst(std::move(load));

        auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
        ret->add_use(LirOperand::preg_gpr(x64::GPR::RAX, 8));
        b0->append_inst(std::move(ret));

        const LirVerifyResult bad = verify_post_ra_lir(*fn, fn->calling_conv);
        CHECK(!bad.ok);
        CHECK(has_error_substr(bad, "live across GC point but missing from live_gcrefs"));

        // Adding the spilled GC-ref VReg to live_gcrefs makes it pass.
        VReg v = fn->allocate_vreg(RegClass::GPR, 8, /*is_gcref=*/true, /*is_tagged=*/true);
        fn->get_vreg_info(v).is_spilled = true;
        fn->get_vreg_info(v).assigned_spill_slot = 0;
        b0->instructions[1]->live_gcrefs.push_back(v);

        const LirVerifyResult good = verify_post_ra_lir(*fn, fn->calling_conv);
        CHECK(good.ok);
    }

    // Caller-saved GPR listed in live_gcrefs across a call -> rejected.
    {
        auto fn = make_x64_fn("caller_saved_root");
        fn->frame.has_calls = true;
        VReg v = fn->allocate_vreg(RegClass::GPR, 8, /*is_gcref=*/true);
        fn->get_vreg_info(v).is_spilled = false;
        fn->get_vreg_info(v).assigned_preg = PReg::gpr(x64::GPR::RDI); // caller-saved on SysV
        LirBlock* b0 = fn->create_block("b0");

        auto call = std::make_unique<LirInst>(LirOpcode::Call);
        call->callee_symbol = "gc_fn";
        call->add_use(LirOperand::symbol("gc_fn"));
        call->live_gcrefs.push_back(v);
        b0->append_inst(std::move(call));
        b0->append_inst(std::make_unique<LirInst>(LirOpcode::Ret));

        const LirVerifyResult r = verify_post_ra_lir(*fn, fn->calling_conv);
        CHECK(!r.ok);
        CHECK(has_error_substr(r, "non-callee-saved GPR"));
    }
}

TEST_CASE("LIR Verifier - rejects reads of clobbered registers and unwritten spill slots") {
    auto fn = make_x64_fn("clobbered_use");
    fn->frame.num_spill_slots = 1;
    fn->frame.spill_slot_is_gcref = {false};
    LirBlock* b0 = fn->create_block("b0");

    auto def = std::make_unique<LirInst>(LirOpcode::Mov);
    def->add_def(LirOperand::preg_gpr(x64::GPR::R11, 8));
    def->add_use(LirOperand::imm(42, 8));
    b0->append_inst(std::move(def));

    auto killer = std::make_unique<LirInst>(LirOpcode::Add);
    killer->add_def(LirOperand::preg_gpr(x64::GPR::RAX, 8));
    killer->add_use(LirOperand::preg_gpr(x64::GPR::RAX, 8));
    killer->add_use(LirOperand::imm(1, 8));
    killer->clobbered_gprs = x64::reg_mask(x64::GPR::R11);
    b0->append_inst(std::move(killer));

    auto bad_use = std::make_unique<LirInst>(LirOpcode::Add);
    bad_use->add_def(LirOperand::preg_gpr(x64::GPR::RAX, 8));
    bad_use->add_use(LirOperand::preg_gpr(x64::GPR::RAX, 8));
    bad_use->add_use(LirOperand::preg_gpr(x64::GPR::R11, 8));
    b0->append_inst(std::move(bad_use));

    auto bad_slot = std::make_unique<LirInst>(LirOpcode::Add);
    bad_slot->add_def(LirOperand::preg_gpr(x64::GPR::RAX, 8));
    bad_slot->add_use(LirOperand::preg_gpr(x64::GPR::RAX, 8));
    bad_slot->add_use(LirOperand::slot(0, 8));
    b0->append_inst(std::move(bad_slot));

    auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
    ret->add_use(LirOperand::preg_gpr(x64::GPR::RAX, 8));
    b0->append_inst(std::move(ret));

    const LirVerifyResult r = verify_post_ra_lir(*fn, fn->calling_conv);
    CHECK(!r.ok);
    CHECK(has_error_substr(r, "reads GPR 11 that was clobbered"));
    CHECK(has_error_substr(r, "reads spill slot 0 that has never been written"));
}

TEST_CASE("LIR Clobber Verifier - catches undeclared AArch64 X15 clobber (c2c20c09 class)") {
    // Case 1: Memory-to-memory Mov where both addresses use X16/X17, forcing
    // pick_mov_scratch in aarch64_emit_mov to spill the data through X15.
    {
        auto fn = make_a64_fn("a64_x15_mem_mov");
        LirBlock* b0 = fn->create_block("b0");

        LirMem dst_mem;
        dst_mem.base_preg = PReg::aarch64_gpr(aarch64::GPR::X0);
        dst_mem.index_preg = PReg::aarch64_gpr(aarch64::GPR::X1);
        dst_mem.scale = x64::Scale::Eight;
        dst_mem.disp = 16;

        LirMem src_mem;
        src_mem.base_preg = PReg::aarch64_gpr(aarch64::GPR::X2);
        src_mem.index_preg = PReg::aarch64_gpr(aarch64::GPR::X3);
        src_mem.scale = x64::Scale::Eight;
        src_mem.disp = 24;

        auto st = std::make_unique<LirInst>(LirOpcode::Mov);
        st->add_def(LirOperand::mem_custom(dst_mem, 8));
        st->add_use(LirOperand::mem_custom(src_mem, 8));
        b0->append_inst(std::move(st));

        auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
        ret->add_use(LirOperand::preg_aarch64_gpr(aarch64::GPR::X0, 8));
        b0->append_inst(std::move(ret));

        const LirVerifyResult bad = verify_aarch64_emitter_clobbers(*fn, Target::aarch64_linux());
        CHECK(!bad.ok);
        CHECK(has_error_substr(bad, "undeclared GPR X15"));

        b0->instructions[0]->clobbered_gprs |= aarch64::reg_mask(aarch64::GPR::X15);
        const LirVerifyResult good = verify_aarch64_emitter_clobbers(*fn, Target::aarch64_linux());
        CHECK(good.ok);
    }

    // Case 2: AArch64 AtomicLoad unconditionally uses X15 in aarch64_emit_alu.
    {
        auto fn = make_a64_fn("a64_x15_atomic");
        LirBlock* b0 = fn->create_block("b0");
        auto at = std::make_unique<LirInst>(LirOpcode::AtomicLoad);
        at->add_def(LirOperand::preg_aarch64_gpr(aarch64::GPR::X0, 8));
        at->add_use(LirOperand::preg_aarch64_gpr(aarch64::GPR::X1, 8));
        b0->append_inst(std::move(at));

        auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
        ret->add_use(LirOperand::preg_aarch64_gpr(aarch64::GPR::X0, 8));
        b0->append_inst(std::move(ret));

        const LirVerifyResult bad = verify_aarch64_emitter_clobbers(*fn, Target::aarch64_linux());
        CHECK(!bad.ok);
        CHECK(has_error_substr(bad, "undeclared GPR X15"));

        b0->instructions[0]->clobbered_gprs |= aarch64::reg_mask(aarch64::GPR::X15);
        const LirVerifyResult good = verify_aarch64_emitter_clobbers(*fn, Target::aarch64_linux());
        CHECK(good.ok);
    }
}

TEST_CASE("LIR Clobber Verifier - catches undeclared x64 R11 clobber on atomics") {
    auto fn = make_x64_fn("x64_r11_atomic");
    LirBlock* b0 = fn->create_block("b0");

    auto at = std::make_unique<LirInst>(LirOpcode::AtomicAdd32);
    at->add_def(LirOperand::preg_gpr(x64::GPR::RAX, 4));
    at->add_use(LirOperand::preg_gpr(x64::GPR::RDI, 8));
    at->add_use(LirOperand::preg_gpr(x64::GPR::RSI, 4));
    b0->append_inst(std::move(at));

    auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
    ret->add_use(LirOperand::preg_gpr(x64::GPR::RAX, 8));
    b0->append_inst(std::move(ret));

    const LirVerifyResult bad = verify_x64_emitter_clobbers(*fn, Target::x64_linux());
    CHECK(!bad.ok);
    CHECK(has_error_substr(bad, "undeclared GPR r11"));

    b0->instructions[0]->clobbered_gprs |= x64::reg_mask(x64::GPR::R10) | x64::reg_mask(x64::GPR::R11);
    const LirVerifyResult good = verify_x64_emitter_clobbers(*fn, Target::x64_linux());
    CHECK(good.ok);
}

TEST_CASE("LIR Verifier - full pipeline passes post-RA and emitter clobber checks on x64 and AArch64") {
    const char* src = R"(module @m
extern @gc_call

func @mix(%t: tagged, %p: ptr, %d: f64, %n: i64) -> i64 {
entry:
  %z = iconst.i64 0
  br loop(%z, %d)
loop(%i: i64, %acc: f64):
  %more = slt.i64 %i, %n
  br_if %more, body, done(%acc)
body:
  %old = atomic_add.i64 %p, %i
  call @gc_call(%t)
  %bits = bitcast.i64.tagged %t
  %v = load.f64 %bits, 8
  %acc2 = add.f64 %acc, %v
  %one = iconst.i64 1
  %i2 = add.i64 %i, %one
  br loop(%i2, %acc2)
done(%f: f64):
  %r = fptosi.i64 %f
  ret %r
}
)";
    DiagnosticReporter diag;
    auto mod = parse_module(src, &diag);
    REQUIRE(mod != nullptr);
    REQUIRE(verify_module(*mod, &diag));
    Function* fn = mod->get_function("mix");
    REQUIRE(fn != nullptr);
    fn->rebuild_cfg_predecessors();

    // x64 pipeline
    {
        const Target tgt = Target::x64_linux();
        const CallingConvention cc = CallingConvention::sysv64();
        x64::X64ISel isel(tgt, cc);
        auto lir = isel.lower(*fn);
        REQUIRE(lir != nullptr);
        LivenessAnalysis liveness(*lir);
        liveness.run();
        LinearScanAllocator ra(*lir, liveness, cc);
        ra.allocate();
        SchedOptions sched;
        sched.enable_post_ra = true;
        schedule_function(*lir, sched);
        run_lir_peephole_optimizations(*lir);

        const LirVerifyResult lv = verify_post_ra_lir(*lir, cc);
        CHECK(lv.ok);
        const LirVerifyResult cv = verify_x64_emitter_clobbers(*lir, tgt);
        CHECK(cv.ok);
    }

    // AArch64 pipeline
    {
        const Target tgt = Target::aarch64_linux();
        const CallingConvention cc = CallingConvention::aapcs64();
        aarch64::AArch64ISel isel(tgt, cc);
        auto lir = isel.lower(*fn);
        REQUIRE(lir != nullptr);
        LivenessAnalysis liveness(*lir);
        liveness.run();
        LinearScanAllocator ra(*lir, liveness, cc);
        ra.allocate();
        SchedOptions sched;
        sched.enable_post_ra = true;
        schedule_function(*lir, sched);
        run_lir_peephole_optimizations(*lir);

        const LirVerifyResult lv = verify_post_ra_lir(*lir, cc);
        CHECK(lv.ok);
        const LirVerifyResult cv = verify_aarch64_emitter_clobbers(*lir, tgt);
        CHECK(cv.ok);
    }
}
