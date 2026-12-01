#include "test_framework.hpp"
#include <brass/mir/module.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/target/x64/x64_isel.hpp>
#include <brass/target/target.hpp>
#include <brass/target/aarch64/aarch64_registers.hpp>
#include <brass/codegen/live_range.hpp>
#include <brass/codegen/linear_scan.hpp>
#include <brass/brass.hpp>

using namespace brass;
using namespace brass::codegen;
using namespace brass::x64;

TEST_CASE("Linear Scan - Liveness and Live Intervals") {
    Module mod;
    Function* fn = mod.create_function("test_liveness", Type::i64(), {Type::i64(), Type::i64()});

    Builder b(mod);
    b.set_function(fn);

    BasicBlock* entry = b.append_block("entry");
    Value* a = b.add_block_param(entry, Type::i64());
    Value* c = b.add_block_param(entry, Type::i64());
    Value* t1 = b.build_add(a, c);
    Value* t2 = b.build_sub(t1, a);
    Value* t3 = b.build_mul(t2, c);
    b.build_ret(t3);

    fn->rebuild_cfg_predecessors();
    CHECK(verify_function(*fn));

    X64ISel isel(Target::x64_windows(), CallingConvention::win64());
    auto lir = isel.lower(*fn);
    CHECK(lir != nullptr);

    LivenessAnalysis liveness(*lir);
    liveness.run();

    // Check monotonic instruction IDs (step by 2)
    uint32_t expected_id = 0;
    for (const auto& inst : lir->blocks[0]->instructions) {
        CHECK_EQ(inst->id, expected_id);
        expected_id += 2;
    }

    // Check intervals exist
    const auto& intervals = liveness.intervals();
    CHECK(!intervals.empty());

    for (const auto& interval : intervals) {
        if (interval.vreg.is_valid() && !interval.use_positions.empty()) {
            CHECK(interval.start_id <= interval.end_id);
            CHECK(!interval.segments.empty());
        }
    }
}

TEST_CASE("Linear Scan - Register Allocation without Spills") {
    Module mod;
    Function* fn = mod.create_function("simple_arith", Type::i64(), {Type::i64(), Type::i64()});

    Builder b(mod);
    b.set_function(fn);

    BasicBlock* entry = b.append_block("entry");
    Value* a = b.add_block_param(entry, Type::i64());
    Value* c = b.add_block_param(entry, Type::i64());
    Value* t1 = b.build_add(a, c);
    Value* t2 = b.build_mul(t1, c);
    b.build_ret(t2);

    fn->rebuild_cfg_predecessors();
    CHECK(verify_function(*fn));

    X64ISel isel(Target::x64_windows(), CallingConvention::win64());
    auto lir = isel.lower(*fn);

    LivenessAnalysis liveness(*lir);
    liveness.run();

    LinearScanAllocator regalloc(*lir, liveness, CallingConvention::win64());
    regalloc.allocate();

    // No spill slots needed for simple function
    CHECK_EQ(regalloc.num_spill_slots(), size_t(0));

    // Verify all rewritten operands have valid physical registers
    for (const auto& inst : lir->blocks[0]->instructions) {
        for (const auto& def_op : inst->defs) {
            if (def_op.is_reg()) {
                CHECK(def_op.is_preg());
                CHECK(def_op.preg_val.is_valid());
            }
        }
        for (const auto& use_op : inst->uses) {
            if (use_op.is_reg()) {
                CHECK(use_op.is_preg());
                CHECK(use_op.preg_val.is_valid());
            }
        }
    }
}

TEST_CASE("Linear Scan - High Register Pressure with Spills") {
    Module mod;
    Function* fn = mod.create_function("high_pressure", Type::i64(), {Type::i64()});

    Builder b(mod);
    b.set_function(fn);

    BasicBlock* entry = b.append_block("entry");
    Value* x = b.add_block_param(entry, Type::i64());
    std::vector<Value*> vars;
    for (int i = 0; i < 25; ++i) {
        Value* c = b.build_iconst_i64(i + 1);
        Value* v = b.build_add(x, c);
        vars.push_back(v);
    }

    // Now combine all 25 values so all are simultaneously live
    Value* sum = vars[0];
    for (size_t i = 1; i < vars.size(); ++i) {
        sum = b.build_add(sum, vars[i]);
    }
    b.build_ret(sum);

    fn->rebuild_cfg_predecessors();
    CHECK(verify_function(*fn));

    X64ISel isel(Target::x64_windows(), CallingConvention::win64());
    auto lir = isel.lower(*fn);

    LivenessAnalysis liveness(*lir);
    liveness.run();

    LinearScanAllocator regalloc(*lir, liveness, CallingConvention::win64());
    regalloc.allocate();

    // With 25 simultaneously live variables and ~14 allocatable GPRs, spills MUST occur
    CHECK(regalloc.num_spill_slots() > 0);
    CHECK(lir->frame.num_spill_slots > 0);
}

TEST_CASE("Linear Scan - GC Reference Tracking on Spill Slots") {
    Module mod;
    Function* fn = mod.create_function("gc_pressure", Type::gcref(), {Type::gcref()});

    Builder b(mod);
    b.set_function(fn);

    BasicBlock* entry = b.append_block("entry");
    Value* root = b.add_block_param(entry, Type::gcref());
    std::vector<Value*> gcrefs;
    for (int i = 0; i < 20; ++i) {
        Value* ref = b.build_load(Type::gcref(), root, i * 8);
        gcrefs.push_back(ref);
    }

    // Store all 20 gcrefs in reverse order so all are simultaneously live
    for (int i = 19; i >= 0; --i) {
        b.build_store(Type::gcref(), root, i * 8, gcrefs[i]);
    }
    b.build_ret(gcrefs[0]);

    fn->rebuild_cfg_predecessors();
    CHECK(verify_function(*fn));

    X64ISel isel(Target::x64_windows(), CallingConvention::win64());
    auto lir = isel.lower(*fn);

    LivenessAnalysis liveness(*lir);
    liveness.run();

    LinearScanAllocator regalloc(*lir, liveness, CallingConvention::win64());
    regalloc.allocate();

    CHECK(lir->frame.num_spill_slots > 0);
    bool found_gcref_spill = false;
    for (bool is_gc : lir->frame.spill_slot_is_gcref) {
        if (is_gc) found_gcref_spill = true;
    }
    CHECK(found_gcref_spill);
}

TEST_CASE("Linear Scan - Callee-Saved Register Selection Across Calls") {
    Module mod;
    Function* fn = mod.create_function("call_cross", Type::i64(), {Type::i64(), Type::i64()});

    Builder b(mod);
    b.set_function(fn);

    BasicBlock* entry = b.append_block("entry");
    Value* val1 = b.add_block_param(entry, Type::i64());
    Value* val2 = b.add_block_param(entry, Type::i64());

    Value* res = b.build_call("external_func", Type::i64());

    Value* sum1 = b.build_add(val1, res);
    Value* sum2 = b.build_add(sum1, val2);
    b.build_ret(sum2);

    fn->rebuild_cfg_predecessors();
    CHECK(verify_function(*fn));

    X64ISel isel(Target::x64_windows(), CallingConvention::win64());
    auto lir = isel.lower(*fn);

    LivenessAnalysis liveness(*lir);
    liveness.run();

    for (const auto& interval : liveness.intervals()) {
        if (interval.vreg.is_valid() && (interval.vreg.id == 0 || interval.vreg.id == 1)) {
            CHECK(interval.spans_call);
        }
    }

    LinearScanAllocator regalloc(*lir, liveness, CallingConvention::win64());
    regalloc.allocate();

    CHECK_NE(regalloc.used_callee_saved_gprs(), 0);
}

TEST_CASE("Linear Scan - AArch64 32 Register Pool Allocation") {
    LirFunction fn;
    fn.name = "test_aarch64_pool";
    fn.calling_conv = CallingConvention::for_target(Target::aarch64_linux());

    LirBlock* entry = fn.create_block("entry");

    // Allocate 22 virtual registers
    std::vector<VReg> vars;
    for (int i = 0; i < 22; ++i) {
        vars.push_back(fn.allocate_vreg(RegClass::GPR, 8));
    }

    // Initialize all 22 registers
    for (size_t i = 0; i < 22; ++i) {
        auto inst = std::make_unique<LirInst>(LirOpcode::Mov);
        inst->add_def(LirOperand::vreg(vars[i]));
        inst->add_use(LirOperand::imm(static_cast<int64_t>(i + 1)));
        entry->append_inst(std::move(inst));
    }

    // Accumulate all 22 registers so they have overlapping live ranges
    VReg acc = fn.allocate_vreg(RegClass::GPR, 8);
    auto init_acc = std::make_unique<LirInst>(LirOpcode::Mov);
    init_acc->add_def(LirOperand::vreg(acc));
    init_acc->add_use(LirOperand::vreg(vars[0]));
    entry->append_inst(std::move(init_acc));

    for (size_t i = 1; i < 22; ++i) {
        auto add_inst = std::make_unique<LirInst>(LirOpcode::Add);
        add_inst->add_def(LirOperand::vreg(acc));
        add_inst->add_use(LirOperand::vreg(acc));
        add_inst->add_use(LirOperand::vreg(vars[i]));
        entry->append_inst(std::move(add_inst));
    }

    auto ret_inst = std::make_unique<LirInst>(LirOpcode::Ret);
    ret_inst->add_use(LirOperand::vreg(acc));
    entry->append_inst(std::move(ret_inst));

    LivenessAnalysis liveness(fn);
    liveness.run();

    LinearScanAllocator regalloc(fn, liveness, fn.calling_conv);
    regalloc.allocate();

    // Verify > 16 registers are successfully allocated without spilling (demonstrating 32-reg pool works)
    CHECK_EQ(regalloc.num_spill_slots(), size_t(0));
    CHECK_EQ(fn.frame.num_spill_slots, size_t(0));

    size_t allocated_pregs = 0;
    for (const auto& vinfo : fn.vreg_table) {
        if (!vinfo.is_spilled && vinfo.assigned_preg.is_valid()) {
            allocated_pregs++;
        }
    }
    CHECK(allocated_pregs > 16);
    CHECK_EQ(allocated_pregs, size_t(23));

    // Verify all rewritten operands have valid physical registers
    for (const auto& inst : fn.blocks[0]->instructions) {
        for (const auto& def_op : inst->defs) {
            if (def_op.is_reg()) {
                CHECK(def_op.is_preg());
                CHECK(def_op.preg_val.is_valid());
            }
        }
        for (const auto& use_op : inst->uses) {
            if (use_op.is_reg()) {
                CHECK(use_op.is_preg());
                CHECK(use_op.preg_val.is_valid());
            }
        }
    }

    // Verify callee-saved registers (X19..X28) are tracked in fn.frame.saved_callee_gprs
    CHECK_NE(fn.frame.saved_callee_gprs, 0u);
    CHECK_NE(regalloc.used_callee_saved_gprs(), 0u);
    CHECK_EQ(fn.frame.saved_callee_gprs, regalloc.used_callee_saved_gprs());

    // Check that callee-saved registers X19..X28 were used (since 26 regs > 17 caller-saved)
    uint32_t callee_saved_range_mask = 0;
    for (int i = 19; i <= 28; ++i) {
        callee_saved_range_mask |= (1u << i);
    }
    CHECK_NE(fn.frame.saved_callee_gprs & callee_saved_range_mask, 0u);
}

TEST_CASE("Linear Scan - AArch64 FPR Pool Allocation") {
    LirFunction fn;
    fn.name = "test_aarch64_fpr_pool";
    fn.calling_conv = CallingConvention::for_target(Target::aarch64_linux());

    LirBlock* entry = fn.create_block("entry");

    // Allocate 25 virtual floating-point registers
    std::vector<VReg> vars;
    for (int i = 0; i < 25; ++i) {
        vars.push_back(fn.allocate_vreg(RegClass::XMM, 8));
    }

    // Initialize all 25 registers
    for (size_t i = 0; i < 25; ++i) {
        auto inst = std::make_unique<LirInst>(LirOpcode::Movsd);
        inst->add_def(LirOperand::vreg(vars[i]));
        inst->add_use(LirOperand::imm_f64(static_cast<double>(i + 1)));
        entry->append_inst(std::move(inst));
    }

    // Accumulate all 25 registers so they have overlapping live ranges
    VReg acc = fn.allocate_vreg(RegClass::XMM, 8);
    auto init_acc = std::make_unique<LirInst>(LirOpcode::Movsd);
    init_acc->add_def(LirOperand::vreg(acc));
    init_acc->add_use(LirOperand::vreg(vars[0]));
    entry->append_inst(std::move(init_acc));

    for (size_t i = 1; i < 25; ++i) {
        auto add_inst = std::make_unique<LirInst>(LirOpcode::Addsd);
        add_inst->add_def(LirOperand::vreg(acc));
        add_inst->add_use(LirOperand::vreg(acc));
        add_inst->add_use(LirOperand::vreg(vars[i]));
        entry->append_inst(std::move(add_inst));
    }

    auto ret_inst = std::make_unique<LirInst>(LirOpcode::Ret);
    ret_inst->add_use(LirOperand::vreg(acc));
    entry->append_inst(std::move(ret_inst));

    LivenessAnalysis liveness(fn);
    liveness.run();

    LinearScanAllocator regalloc(fn, liveness, fn.calling_conv);
    regalloc.allocate();

    // Verify > 16 registers are successfully allocated without spilling
    CHECK_EQ(regalloc.num_spill_slots(), size_t(0));
    CHECK_EQ(fn.frame.num_spill_slots, size_t(0));

    size_t allocated_pregs = 0;
    for (const auto& vinfo : fn.vreg_table) {
        if (!vinfo.is_spilled && vinfo.assigned_preg.is_valid()) {
            allocated_pregs++;
        }
    }
    CHECK(allocated_pregs > 16);
    CHECK_EQ(allocated_pregs, size_t(26));

    // Caller-saved FPRs are V0..V7 (8) + V16..V29 (14) = 22.
    // With 26 live registers, at least 4 callee-saved FPRs (V8..V15) must be used.
    CHECK_NE(fn.frame.saved_callee_xmms, 0u);
    CHECK_NE(regalloc.used_callee_saved_xmms(), 0u);
    CHECK_EQ(fn.frame.saved_callee_xmms, regalloc.used_callee_saved_xmms());

    uint32_t callee_saved_fpr_mask = 0;
    for (int i = 8; i <= 15; ++i) {
        callee_saved_fpr_mask |= (1u << i);
    }
    CHECK_NE(fn.frame.saved_callee_xmms & callee_saved_fpr_mask, 0u);
}

TEST_CASE("Linear Scan - AArch64 Callee-Saved Register Across Calls") {
    LirFunction fn;
    fn.name = "test_aarch64_call_cross";
    fn.calling_conv = CallingConvention::for_target(Target::aarch64_linux());

    LirBlock* entry = fn.create_block("entry");

    VReg live_across = fn.allocate_vreg(RegClass::GPR, 8);
    auto init_live = std::make_unique<LirInst>(LirOpcode::Mov);
    init_live->add_def(LirOperand::vreg(live_across));
    init_live->add_use(LirOperand::imm(42));
    entry->append_inst(std::move(init_live));

    // Call instruction clobbering caller-saved registers
    auto call_inst = std::make_unique<LirInst>(LirOpcode::Call);
    call_inst->clobbered_gprs = fn.calling_conv.aarch64_caller_saved_gpr_mask();
    call_inst->clobbered_xmms = fn.calling_conv.aarch64_caller_saved_fpr_mask();
    entry->append_inst(std::move(call_inst));

    // Use live_across after the call
    VReg res = fn.allocate_vreg(RegClass::GPR, 8);
    auto use_inst = std::make_unique<LirInst>(LirOpcode::Add);
    use_inst->add_def(LirOperand::vreg(res));
    use_inst->add_use(LirOperand::vreg(live_across));
    use_inst->add_use(LirOperand::imm(10));
    entry->append_inst(std::move(use_inst));

    auto ret_inst = std::make_unique<LirInst>(LirOpcode::Ret);
    ret_inst->add_use(LirOperand::vreg(res));
    entry->append_inst(std::move(ret_inst));

    LivenessAnalysis liveness(fn);
    liveness.run();

    LinearScanAllocator regalloc(fn, liveness, fn.calling_conv);
    regalloc.allocate();

    // live_across must be allocated to a callee-saved register without spilling
    const auto& info = fn.get_vreg_info(live_across);
    CHECK(!info.is_spilled);
    CHECK(info.assigned_preg.is_valid());
    CHECK(fn.calling_conv.is_callee_saved(info.assigned_preg.as_aarch64_gpr()));
    CHECK_NE(fn.frame.saved_callee_gprs & aarch64::reg_mask(info.assigned_preg.as_aarch64_gpr()), 0u);
}

TEST_CASE("Linear Scan - GPR 3 Spilled Operands Distinct Scratch Registers") {
    LirFunction fn;
    fn.name = "test_gpr_ternary_spill_reload";
    fn.calling_conv = CallingConvention::for_target(Target::x64_linux());

    LirBlock* entry = fn.create_block("entry");

    // Force register pressure with 20 live GPR vregs so spills are guaranteed
    std::vector<VReg> vars;
    for (int i = 0; i < 20; ++i) {
        vars.push_back(fn.allocate_vreg(RegClass::GPR, 8));
        auto inst = std::make_unique<LirInst>(LirOpcode::Mov);
        inst->add_def(LirOperand::vreg(vars.back()));
        inst->add_use(LirOperand::imm(i + 1));
        entry->append_inst(std::move(inst));
    }

    VReg res = fn.allocate_vreg(RegClass::GPR, 8);
    // Imul, not Add: an Add's last operand is one x64 reads from its slot in
    // place (slot_fold_width), which needs no scratch register at all.
    auto ternary_inst = std::make_unique<LirInst>(LirOpcode::Imul);
    ternary_inst->add_def(LirOperand::vreg(res));
    ternary_inst->add_use(LirOperand::vreg(vars[0]));
    ternary_inst->add_use(LirOperand::vreg(vars[1]));
    ternary_inst->add_use(LirOperand::vreg(vars[2]));
    entry->append_inst(std::move(ternary_inst));

    for (size_t i = 3; i < vars.size(); ++i) {
        auto dummy = std::make_unique<LirInst>(LirOpcode::Add);
        dummy->add_def(LirOperand::vreg(res));
        dummy->add_use(LirOperand::vreg(res));
        dummy->add_use(LirOperand::vreg(vars[i]));
        entry->append_inst(std::move(dummy));
    }

    auto ret_inst = std::make_unique<LirInst>(LirOpcode::Ret);
    ret_inst->add_use(LirOperand::vreg(res));
    entry->append_inst(std::move(ret_inst));

    LivenessAnalysis liveness(fn);
    liveness.run();

    LinearScanAllocator regalloc(fn, liveness, fn.calling_conv);
    regalloc.allocate();
    CHECK(regalloc.num_spill_slots() > 0);

    // Verify all 3 uses on the ternary instruction have distinct physical registers
    LirInst* rewritten_ternary = nullptr;
    for (const auto& inst : entry->instructions) {
        if (inst->opcode == LirOpcode::Imul && inst->uses.size() == 3) {
            rewritten_ternary = inst.get();
            break;
        }
    }
    REQUIRE(rewritten_ternary != nullptr);
    REQUIRE_EQ(rewritten_ternary->uses.size(), 3u);

    std::vector<PReg> used_pregs;
    for (const auto& use : rewritten_ternary->uses) {
        REQUIRE(use.is_preg());
        used_pregs.push_back(use.preg_val);
    }
    CHECK(used_pregs[0] != used_pregs[1]);
    CHECK(used_pregs[1] != used_pregs[2]);
    CHECK(used_pregs[0] != used_pregs[2]);
}

TEST_CASE("Linear Scan - XMM 3 Spilled Operands Distinct Scratch Registers") {
    LirFunction fn;
    fn.name = "test_xmm_ternary_spill_reload";
    fn.calling_conv = CallingConvention::for_target(Target::x64_linux());

    LirBlock* entry = fn.create_block("entry");

    // Force register pressure with 20 live XMM vregs (pool only has 12)
    std::vector<VReg> vars;
    for (int i = 0; i < 20; ++i) {
        vars.push_back(fn.allocate_vreg(RegClass::XMM, 8));
        auto inst = std::make_unique<LirInst>(LirOpcode::Movsd);
        inst->add_def(LirOperand::vreg(vars.back()));
        inst->add_use(LirOperand::slot(static_cast<int32_t>(i), 8));
        entry->append_inst(std::move(inst));
    }

    VReg res = fn.allocate_vreg(RegClass::XMM, 8);
    auto fma_inst = std::make_unique<LirInst>(LirOpcode::Vfmadd213sd);
    fma_inst->add_def(LirOperand::vreg(res));
    fma_inst->add_use(LirOperand::vreg(vars[0]));
    fma_inst->add_use(LirOperand::vreg(vars[1]));
    fma_inst->add_use(LirOperand::vreg(vars[2]));
    entry->append_inst(std::move(fma_inst));

    for (size_t i = 3; i < vars.size(); ++i) {
        auto dummy = std::make_unique<LirInst>(LirOpcode::Addsd);
        dummy->add_def(LirOperand::vreg(res));
        dummy->add_use(LirOperand::vreg(res));
        dummy->add_use(LirOperand::vreg(vars[i]));
        entry->append_inst(std::move(dummy));
    }

    auto ret_inst = std::make_unique<LirInst>(LirOpcode::Ret);
    ret_inst->add_use(LirOperand::vreg(res));
    entry->append_inst(std::move(ret_inst));

    LivenessAnalysis liveness(fn);
    liveness.run();

    LinearScanAllocator regalloc(fn, liveness, fn.calling_conv);
    regalloc.allocate();
    CHECK(regalloc.num_spill_slots() > 0);

    LirInst* rewritten_fma = nullptr;
    for (const auto& inst : entry->instructions) {
        if (inst->opcode == LirOpcode::Vfmadd213sd) {
            rewritten_fma = inst.get();
            break;
        }
    }
    REQUIRE(rewritten_fma != nullptr);
    REQUIRE_EQ(rewritten_fma->uses.size(), 3u);

    std::vector<PReg> used_pregs;
    for (const auto& use : rewritten_fma->uses) {
        REQUIRE(use.is_preg());
        used_pregs.push_back(use.preg_val);
    }
    CHECK(used_pregs[0] != used_pregs[1]);
    CHECK(used_pregs[1] != used_pregs[2]);
    CHECK(used_pregs[0] != used_pregs[2]);
}

// A physical register written by one instruction and read by a later one
// holds its value across the instructions between them (the pre-RA
// scheduler puts independent work there: a call result in RAX before the
// copy out of it, an argument in RCX before the call). No interval covering
// that gap may take the register.
TEST_CASE("Linear Scan - physical register held between its write and read") {
    for (GPR held : {GPR::RAX, GPR::RCX, GPR::RDX}) {
        LirFunction fn;
        fn.name = "test_held_preg";
        fn.calling_conv = CallingConvention::win64();
        LirBlock* entry = fn.create_block("entry");

        auto def_held = std::make_unique<LirInst>(LirOpcode::Mov);
        def_held->add_def(LirOperand::preg_gpr(held, 8), FixedConstraint::gpr(held));
        def_held->add_use(LirOperand::imm(1));
        entry->append_inst(std::move(def_held));

        VReg t = fn.allocate_vreg(RegClass::GPR, 8);
        auto mabs = std::make_unique<LirInst>(LirOpcode::Movabs);
        mabs->add_def(LirOperand::vreg(t));
        mabs->add_use(LirOperand::imm(int64_t{4617315517961601024}, 8));
        entry->append_inst(std::move(mabs));

        VReg u = fn.allocate_vreg(RegClass::GPR, 8);
        auto add = std::make_unique<LirInst>(LirOpcode::Add);
        add->add_def(LirOperand::vreg(u));
        add->add_use(LirOperand::vreg(t));
        add->add_use(LirOperand::imm(3));
        entry->append_inst(std::move(add));

        VReg v = fn.allocate_vreg(RegClass::GPR, 8);
        auto copy_out = std::make_unique<LirInst>(LirOpcode::Mov);
        copy_out->add_def(LirOperand::vreg(v));
        copy_out->add_use(LirOperand::preg_gpr(held, 8), FixedConstraint::gpr(held));
        entry->append_inst(std::move(copy_out));

        VReg w = fn.allocate_vreg(RegClass::GPR, 8);
        auto sum = std::make_unique<LirInst>(LirOpcode::Add);
        sum->add_def(LirOperand::vreg(w));
        sum->add_use(LirOperand::vreg(v));
        sum->add_use(LirOperand::vreg(u));
        entry->append_inst(std::move(sum));

        auto ret_inst = std::make_unique<LirInst>(LirOpcode::Ret);
        ret_inst->add_use(LirOperand::vreg(w));
        entry->append_inst(std::move(ret_inst));

        LivenessAnalysis liveness(fn);
        liveness.run();
        LinearScanAllocator regalloc(fn, liveness, fn.calling_conv);
        regalloc.allocate();

        for (VReg gap : {t, u}) {
            const PReg p = fn.get_vreg_info(gap).assigned_preg;
            REQUIRE(p.is_valid());
            CHECK(p != PReg::gpr(held));
        }
    }
}

// The emitter builds Fabs's mask in R11 and XMM15/XMM14. Unless the rewritten
// instruction records them as clobbers, the post-RA scheduler hoists a spill
// reload into R11 above it and the reload is lost (fuzz seed 2914).
TEST_CASE("Linear Scan - Fabs records the emitter's scratch registers as clobbers") {
    LirFunction fn;
    fn.name = "test_fabs_scratch";
    fn.calling_conv = CallingConvention::win64();
    LirBlock* entry = fn.create_block("entry");

    VReg x = fn.allocate_vreg(RegClass::XMM, 8);
    auto def = std::make_unique<LirInst>(LirOpcode::Xorpd);
    def->add_def(LirOperand::vreg(x));
    def->add_use(LirOperand::vreg(x));
    def->add_use(LirOperand::vreg(x));
    entry->append_inst(std::move(def));

    auto fabs = std::make_unique<LirInst>(LirOpcode::Fabs64);
    fabs->add_def(LirOperand::vreg(x));
    fabs->add_use(LirOperand::vreg(x));
    entry->append_inst(std::move(fabs));

    auto ret_inst = std::make_unique<LirInst>(LirOpcode::Ret);
    ret_inst->add_use(LirOperand::vreg(x));
    entry->append_inst(std::move(ret_inst));

    LivenessAnalysis liveness(fn);
    liveness.run();
    LinearScanAllocator regalloc(fn, liveness, fn.calling_conv);
    regalloc.allocate();

    const LirInst* rewritten = nullptr;
    for (const auto& inst : entry->instructions) {
        if (inst->opcode == LirOpcode::Fabs64) rewritten = inst.get();
    }
    REQUIRE(rewritten != nullptr);
    CHECK_NE(rewritten->clobbered_gprs & reg_mask(GPR::R11), 0u);
    CHECK_NE(rewritten->clobbered_xmms & reg_mask(XMM::XMM15), 0u);
    CHECK_NE(rewritten->clobbered_xmms & reg_mask(XMM::XMM14), 0u);
}

TEST_CASE("Linear Scan - a guard's state is live to its Jcc, not to its exit block at the end of the function") {
    // The exit block isel creates for a guard comes after every other block,
    // and it is entered only from the guard's Jcc: a state value read nowhere
    // else must die at the Jcc, or it holds a register (or a spill slot)
    // through the rest of the function.
    Module mod;
    Function* fn = mod.create_function("guarded", Type::i64(), {Type::i64(), Type::i64()});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* tail = b.append_block("tail");
    Value* a = b.add_block_param(entry, Type::i64());
    Value* c = b.add_block_param(entry, Type::i64());
    b.position_at_end(entry);
    Value* only_state = b.build_mul(a, c);
    Value* ok = b.build_slt(a, c);
    b.build_guard(ok, "exit_label", {a, c, only_state});
    Value* t1 = b.build_add(a, c);
    b.build_br(tail);
    b.position_at_end(tail);
    Value* t2 = b.build_mul(t1, c);
    Value* t3 = b.build_sub(t2, a);
    b.build_ret(t3);
    fn->rebuild_cfg_predecessors();
    REQUIRE(verify_function(*fn));

    X64ISel isel(Target::x64_windows(), CallingConvention::win64());
    auto lir = isel.lower(*fn);
    REQUIRE(lir != nullptr);
    LivenessAnalysis liveness(*lir);
    liveness.run();

    const LirInst* jcc = nullptr;
    const LirInst* exit = nullptr;
    uint32_t last_id = 0;
    for (const auto& blk : lir->blocks) {
        for (const auto& inst : blk->instructions) {
            last_id = std::max(last_id, inst->id);
            if (inst->opcode == LirOpcode::Jcc && !jcc) jcc = inst.get();
            if (inst->opcode == LirOpcode::GuardExit) exit = inst.get();
        }
    }
    REQUIRE(jcc != nullptr);
    REQUIRE(exit != nullptr);
    CHECK(exit->id > jcc->id);
    REQUIRE(exit->uses.size() == 3);
    // The product is read only by the exit: its interval ends at the Jcc.
    REQUIRE(exit->uses[2].is_vreg());
    const LiveInterval* prod = liveness.get_interval(exit->uses[2].vreg_val);
    REQUIRE(prod != nullptr);
    CHECK(prod->end_id <= jcc->id);
    // `a` is read after the guard too: it lives on past the Jcc, but not to
    // the exit block.
    REQUIRE(exit->uses[0].is_vreg());
    const LiveInterval* ai = liveness.get_interval(exit->uses[0].vreg_val);
    REQUIRE(ai != nullptr);
    CHECK(ai->end_id > jcc->id);
    CHECK(ai->end_id < exit->id);
    // The allocation still succeeds with the shortened intervals.
    run_linear_scan_regalloc(*lir, liveness, CallingConvention::win64());
}

TEST_CASE("Linear Scan - Self-Operand Squaring Coalesces Without Extra Move") {
    Module mod;
    Function* fn = mod.create_function("square_f64", Type::f64(), {Type::f64()});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    Value* x = b.add_block_param(entry, Type::f64());
    Value* sq = b.build_mul(x, x);
    b.build_ret(sq);
    fn->rebuild_cfg_predecessors();
    REQUIRE(verify_function(*fn));

    X64ISel isel(Target::x64_windows(), CallingConvention::win64());
    auto lir = isel.lower(*fn);
    REQUIRE(lir != nullptr);
    LivenessAnalysis liveness(*lir);
    liveness.run();
    run_linear_scan_regalloc(*lir, liveness, CallingConvention::win64());

    // After coalescing x and sq into XMM0, only mulsd xmm0, xmm0 and ret remain (no extra movsd).
    size_t movsd_count = 0;
    const LirInst* mulsd = nullptr;
    for (const auto& inst : lir->blocks[0]->instructions) {
        if (inst->opcode == LirOpcode::Movsd) movsd_count++;
        if (inst->opcode == LirOpcode::Mulsd) mulsd = inst.get();
    }
    CHECK_EQ(movsd_count, size_t(0));
    REQUIRE(mulsd != nullptr);
    CHECK(mulsd->defs[0].preg_val == PReg::xmm(XMM::XMM0));
    CHECK(mulsd->uses[0].preg_val == PReg::xmm(XMM::XMM0));
    CHECK(mulsd->uses[1].preg_val == PReg::xmm(XMM::XMM0));
}

TEST_CASE("Linear Scan - LEA Coalesce Hint Reuses Dead Input Register") {
    LirFunction fn;
    fn.name = "lea_coalesce";
    fn.calling_conv = CallingConvention::win64();
    LirBlock* entry = fn.create_block("entry");

    VReg x = fn.allocate_vreg(RegClass::GPR, 8);
    auto init_x = std::make_unique<LirInst>(LirOpcode::Mov);
    init_x->add_def(LirOperand::vreg(x, 8));
    init_x->add_use(LirOperand::preg_gpr(GPR::RCX, 8), FixedConstraint::gpr(GPR::RCX));
    entry->append_inst(std::move(init_x));

    VReg y = fn.allocate_vreg(RegClass::GPR, 8);
    auto lea = std::make_unique<LirInst>(LirOpcode::Lea);
    lea->add_def(LirOperand::vreg(y, 8));
    lea->add_use(LirOperand::mem(x, 1, 8));
    entry->append_inst(std::move(lea));

    // Force y out to RDX so y's only hint comes from x via Lea
    auto out = std::make_unique<LirInst>(LirOpcode::Mov);
    out->add_def(LirOperand::preg_gpr(GPR::RDX, 8), FixedConstraint::gpr(GPR::RDX));
    out->add_use(LirOperand::vreg(y, 8));
    entry->append_inst(std::move(out));

    auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
    ret->add_use(LirOperand::preg_gpr(GPR::RDX, 8), FixedConstraint::gpr(GPR::RDX));
    entry->append_inst(std::move(ret));

    LivenessAnalysis liveness(fn);
    liveness.run();
    LinearScanAllocator regalloc(fn, liveness, fn.calling_conv);
    regalloc.allocate();

    CHECK(fn.get_vreg_info(x).assigned_preg == PReg::gpr(GPR::RCX));
}

TEST_CASE("Linear Scan - Hint Preserves Same-VReg Home Across Cold Detour and Back Edge") {
    // When a vreg `v` is defined in R9, remains live across a cold block that briefly
    // forces high pressure, and re-enters the join block where R9 is free again,
    // the later piece in the join/use block should prefer its predecessor/earlier R9
    // home rather than picking another register and emitting an edge copy/xchg.
    LirFunction fn;
    fn.name = "pred_hint_keep_r9";
    fn.calling_conv = CallingConvention::win64();
    LirBlock* entry = fn.create_block("entry");
    LirBlock* cold = fn.create_block("cold");
    LirBlock* join = fn.create_block("join");
    entry->successors = {cold, join};
    cold->predecessors = {entry};
    cold->successors = {join};
    join->predecessors = {entry, cold};

    VReg v = fn.allocate_vreg(RegClass::GPR, 8);
    // Pin v to R9 at definition
    auto def_v = std::make_unique<LirInst>(LirOpcode::Mov);
    def_v->add_def(LirOperand::vreg(v, 8));
    def_v->add_use(LirOperand::preg_gpr(GPR::R9, 8), FixedConstraint::gpr(GPR::R9));
    entry->append_inst(std::move(def_v));

    auto cmp = std::make_unique<LirInst>(LirOpcode::Cmp);
    cmp->add_use(LirOperand::vreg(v, 8));
    cmp->add_use(LirOperand::imm(0, 8));
    entry->append_inst(std::move(cmp));

    auto br = std::make_unique<LirInst>(LirOpcode::Jcc);
    br->condition = Condition::E;
    br->add_use(LirOperand::label(cold->id));
    entry->append_inst(std::move(br));

    // In `cold`: hold a second register in R9 briefly across a dummy op so `v` splits or spills on cold path.
    VReg clog = fn.allocate_vreg(RegClass::GPR, 8);
    auto m_clog = std::make_unique<LirInst>(LirOpcode::Mov);
    m_clog->add_def(LirOperand::preg_gpr(GPR::R9, 8), FixedConstraint::gpr(GPR::R9));
    m_clog->add_use(LirOperand::imm(1, 8));
    cold->append_inst(std::move(m_clog));
    auto m_save = std::make_unique<LirInst>(LirOpcode::Mov);
    m_save->add_def(LirOperand::vreg(clog, 8));
    m_save->add_use(LirOperand::preg_gpr(GPR::R9, 8), FixedConstraint::gpr(GPR::R9));
    cold->append_inst(std::move(m_save));
    auto add_c = std::make_unique<LirInst>(LirOpcode::Add);
    add_c->add_def(LirOperand::vreg(clog, 8));
    add_c->add_use(LirOperand::vreg(clog, 8));
    add_c->add_use(LirOperand::imm(2, 8));
    cold->append_inst(std::move(add_c));
    auto j_join = std::make_unique<LirInst>(LirOpcode::Jmp);
    j_join->add_use(LirOperand::label(join->id));
    cold->append_inst(std::move(j_join));

    // In `join`: occupy RCX first (Win64 arg0 = RCX would otherwise come first in pool!), then use v.
    auto out = std::make_unique<LirInst>(LirOpcode::Mov);
    out->add_def(LirOperand::preg_gpr(GPR::RAX, 8), FixedConstraint::gpr(GPR::RAX));
    out->add_use(LirOperand::vreg(v, 8));
    join->append_inst(std::move(out));

    auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
    ret->add_use(LirOperand::preg_gpr(GPR::RAX, 8), FixedConstraint::gpr(GPR::RAX));
    join->append_inst(std::move(ret));

    LivenessAnalysis liveness(fn);
    liveness.run();
    LinearScanAllocator regalloc(fn, liveness, fn.calling_conv);
    regalloc.allocate();

    // Check entry->join edge has no ParallelCopy (v kept R9 across entry->join!)
    bool entry_has_pcopy = false;
    for (const auto& inst : entry->instructions) {
        if (inst->opcode == LirOpcode::ParallelCopy) entry_has_pcopy = true;
    }
    CHECK(!entry_has_pcopy);
}

TEST_CASE("Linear Scan - Spilled Entry Zero-Use Eviction And Multi-Pred Slot Still Holds") {
    // Diamond CFG where %v is defined in entry, spilled across 14-live-value
    // pressure in entry and both diamond arms (left, right), then enters join
    // where 14 more live values are computed before %v is used. Zero-use
    // spilled-entry eviction + multi-pred slot_still_holds ensure join neither
    // reloads nor redundantly stores %v back to its spill slot before use.
    std::string mir = "module @m\n\nfunc @diamond(%a: i64, %b: i64) -> i64 {\nentry:\n";
    mir += "  %z = iconst.i64 0\n";
    mir += "  %k7 = iconst.i64 7\n";
    mir += "  %v = add.i64 %a, %k7\n";
    mir += "  %cond = sgt.i64 %a, %z\n";
    mir += "  br_if %cond, left, right\n";
    auto emit_arm = [&](const char* name, int bias) {
        mir += std::string(name) + ":\n";
        for (int i = 0; i < 14; ++i) {
            const std::string id = std::string(name) + "_" + std::to_string(i);
            mir += "  %c_" + id + " = iconst.i64 " + std::to_string(bias + i + 1) + "\n";
            mir += "  %" + std::string(name) + "_x" + std::to_string(i) + " = add.i64 %b, %c_" + id + "\n";
        }
        mir += "  %" + std::string(name) + "_s0 = add.i64 %" + std::string(name) + "_x0, %" +
               std::string(name) + "_x1\n";
        for (int i = 2; i < 14; ++i) {
            mir += "  %" + std::string(name) + "_s" + std::to_string(i - 1) + " = add.i64 %" +
                   std::string(name) + "_s" + std::to_string(i - 2) + ", %" + std::string(name) +
                   "_x" + std::to_string(i) + "\n";
        }
        mir += "  br join(%" + std::string(name) + "_s12)\n";
    };
    emit_arm("left", 0);
    emit_arm("right", 10);
    mir += "join(%jsum: i64):\n";
    for (int i = 0; i < 14; ++i) {
        mir += "  %jc_" + std::to_string(i) + " = iconst.i64 " + std::to_string(i + 1) + "\n";
        mir += "  %j_x" + std::to_string(i) + " = add.i64 %jsum, %jc_" + std::to_string(i) + "\n";
    }
    mir += "  %j_s0 = add.i64 %j_x0, %j_x1\n";
    for (int i = 2; i < 14; ++i) {
        mir += "  %j_s" + std::to_string(i - 1) + " = add.i64 %j_s" + std::to_string(i - 2) +
               ", %j_x" + std::to_string(i) + "\n";
    }
    mir += "  %out = add.i64 %j_s12, %v\n";
    mir += "  ret %out\n}\n";

    auto mod = parse_module(mir);
    REQUIRE(mod != nullptr);
    Function* fn = mod->get_function("diamond");
    REQUIRE(fn != nullptr);
    fn->rebuild_cfg_predecessors();

    X64ISel isel(Target::x64_linux(), CallingConvention::sysv64());
    auto lir = isel.lower(*fn);
    REQUIRE(lir != nullptr);
    lir->sort_blocks_rpo();
    LivenessAnalysis liveness(*lir);
    liveness.run();
    LinearScanAllocator regalloc(*lir, liveness, CallingConvention::sysv64());
    regalloc.allocate();

    const LirBlock* entry_blk = lir->blocks.front().get();
    const LirBlock* join_blk = nullptr;
    for (const auto& blk : lir->blocks) {
        if (blk->name == "join") join_blk = blk.get();
    }
    REQUIRE(join_blk != nullptr);
    std::vector<int32_t> entry_slots;
    for (const auto& inst : entry_blk->instructions) {
        if (inst->opcode == LirOpcode::Mov && inst->defs.size() == 1 && inst->defs[0].is_spill_slot() &&
            inst->uses.size() == 1 && inst->uses[0].is_preg()) {
            entry_slots.push_back(inst->defs[0].spill_slot);
        }
    }
    int redundant_re_stores_in_join = 0;
    for (const auto& inst : join_blk->instructions) {
        if (inst->opcode == LirOpcode::Mov && inst->defs.size() == 1 && inst->defs[0].is_spill_slot() &&
            inst->uses.size() == 1 && inst->uses[0].is_preg()) {
            if (std::find(entry_slots.begin(), entry_slots.end(), inst->defs[0].spill_slot) != entry_slots.end()) {
                ++redundant_re_stores_in_join;
            }
        }
    }
    CHECK_EQ(redundant_re_stores_in_join, 0);

    JitExecutionEngine jit;
    REQUIRE(jit.compile_and_load(*mod));
    auto exec_fn = jit.get_function_ptr<int64_t (*)(int64_t, int64_t)>("diamond");
    REQUIRE(exec_fn != nullptr);
    // left: 14*b + sum(1..14)=105; join: 14*left + 105 + (a + 7)
    CHECK_EQ(exec_fn(5, 2), 14 * (14 * 2 + 105) + 105 + (5 + 7));
    // right: 14*b + sum(11..24)=245; join: 14*right + 105 + (a + 7)
    CHECK_EQ(exec_fn(-3, 4), 14 * (14 * 4 + 245) + 105 + (-3 + 7));
}

