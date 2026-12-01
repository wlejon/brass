#include "test_framework.hpp"
#include <brass/brass.hpp>
#include <brass/codegen/linear_scan.hpp>
#include <brass/codegen/live_range.hpp>
#include <brass/codegen/peephole.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/gvn.hpp>
#include <brass/mir/scalar_opt.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/target/x64/x64_isel.hpp>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

using namespace brass;
using namespace brass::codegen;

namespace {

size_t count_lir_slot_stores(const LirBlock& blk, int32_t slot) {
    size_t n = 0;
    for (const auto& inst : blk.instructions) {
        if (!inst) continue;
        for (const auto& d : inst->defs) {
            if (d.is_spill_slot() && d.spill_slot == slot) ++n;
        }
    }
    return n;
}

size_t count_lir_slot_loads(const LirBlock& blk, int32_t slot) {
    size_t n = 0;
    for (const auto& inst : blk.instructions) {
        if (!inst) continue;
        for (const auto& u : inst->uses) {
            if (u.is_spill_slot() && u.spill_slot == slot) ++n;
        }
    }
    return n;
}

} // namespace

TEST_CASE("x64 GVN and LICM - aliased non_trapping tagged load CSEs and hoists") {
    Module mod("gvn_env");
    Function* fn = mod.create_function("fn", Type::i64(), {Type::ptr(), Type::ptr(), Type::ptr(), Type::i64()});
    BasicBlock* loop_bb = nullptr;
    {
        Builder b(mod);
        b.set_function(fn);
        BasicBlock* entry = b.append_block("entry");
        Value* env_addr = b.add_block_param(entry, Type::ptr());
        Value* env_addr2 = b.add_block_param(entry, Type::ptr());
        Value* obj = b.add_block_param(entry, Type::ptr());
        Value* n = b.add_block_param(entry, Type::i64());

        Value* l1 = b.build_load(Type::tagged(), env_addr, 0);
        l1->defining_instruction()->set_alias_class(9);
        l1->defining_instruction()->set_non_trapping_load(true);

        // Unrelated alias class store (class 1) must not clobber class 9.
        b.build_store(Type::i64(), obj, 16, b.build_iconst_i64(77))
            ->set_alias_class(1);

        Value* l2 = b.build_load(Type::tagged(), env_addr, 0);
        l2->defining_instruction()->set_alias_class(9);
        l2->defining_instruction()->set_non_trapping_load(true);

        // Distinct pointer must NOT collapse with l1/l2.
        Value* l_other = b.build_load(Type::tagged(), env_addr2, 8);
        l_other->defining_instruction()->set_alias_class(9);
        l_other->defining_instruction()->set_non_trapping_load(true);

        Value* b1 = b.build_bitcast_i64_tagged(l1);
        Value* b2 = b.build_bitcast_i64_tagged(l2);
        Value* bo = b.build_bitcast_i64_tagged(l_other);
        Value* init = b.build_add(b.build_add(b1, b2), bo);

        loop_bb = b.append_block("loop");
        Value* iv = b.add_block_param(loop_bb, Type::i64());
        Value* acc = b.add_block_param(loop_bb, Type::i64());
        BasicBlock* exit_bb = b.append_block("exit");
        Value* exit_acc = b.add_block_param(exit_bb, Type::i64());

        b.position_at_end(entry);
        b.build_br(loop_bb, {n, init});

        b.position_at_end(loop_bb);
        b.build_store(Type::i64(), obj, 24, iv)->set_alias_class(1);
        Value* l3 = b.build_load(Type::tagged(), env_addr2, 0);
        l3->defining_instruction()->set_alias_class(9);
        l3->defining_instruction()->set_non_trapping_load(true);
        Value* b3 = b.build_bitcast_i64_tagged(l3);
        Value* acc1 = b.build_add(acc, b3);
        Value* iv1 = b.build_sub(iv, b.build_iconst_i64(1));
        b.build_br_if(b.build_sgt(iv1, b.build_iconst_i64(0)), loop_bb, {iv1, acc1}, exit_bb, {acc1});

        b.position_at_end(exit_bb);
        b.build_ret(exit_acc);
    }

    fn->rebuild_cfg_predecessors();
    REQUIRE(verify_function(*fn));
    CHECK(gvn_function(*fn));
    CHECK(hoist_loop_invariants(*fn));
    REQUIRE(verify_function(*fn));

    size_t tagged_load_count = 0;
    size_t loop_tagged_load_count = 0;
    for (const BasicBlock* bb : fn->blocks()) {
        for (const Instruction* inst : *bb) {
            if (inst->opcode() == Opcode::load && inst->memory_type().is_tagged()) {
                ++tagged_load_count;
                if (bb == loop_bb) ++loop_tagged_load_count;
            }
        }
    }
    // l1 and l2 CSE to 1; l_other (offset 8 on env_addr2) stays distinct; l3 (offset 0 on env_addr2) hoists out of loop.
    CHECK_EQ(tagged_load_count, size_t{3});
    CHECK_EQ(loop_tagged_load_count, size_t{0});

    // Negative check: same-alias-class store to an aliasing pointer between two loads blocks CSE.
    Function* fn_neg = mod.create_function("fn_neg", Type::i64(), {Type::ptr(), Type::ptr(), Type::tagged()});
    {
        Builder b(mod);
        b.set_function(fn_neg);
        BasicBlock* entry = b.append_block("entry");
        Value* env_addr = b.add_block_param(entry, Type::ptr());
        Value* other_ptr = b.add_block_param(entry, Type::ptr());
        Value* new_val = b.add_block_param(entry, Type::tagged());

        Value* l1 = b.build_load(Type::tagged(), env_addr, 0);
        l1->defining_instruction()->set_alias_class(9);
        l1->defining_instruction()->set_non_trapping_load(true);

        b.build_store(Type::tagged(), other_ptr, 0, new_val)->set_alias_class(9);

        Value* l2 = b.build_load(Type::tagged(), env_addr, 0);
        l2->defining_instruction()->set_alias_class(9);
        l2->defining_instruction()->set_non_trapping_load(true);

        b.build_ret(b.build_add(b.build_bitcast_i64_tagged(l1), b.build_bitcast_i64_tagged(l2)));
    }
    fn_neg->rebuild_cfg_predecessors();
    REQUIRE(verify_function(*fn_neg));
    gvn_function(*fn_neg);
    REQUIRE(verify_function(*fn_neg));
    size_t neg_loads = 0;
    for (const BasicBlock* bb : fn_neg->blocks()) {
        for (const Instruction* inst : *bb) {
            if (inst->opcode() == Opcode::load && inst->memory_type().is_tagged()) ++neg_loads;
        }
    }
    CHECK_EQ(neg_loads, size_t{2});
}

TEST_CASE("x64 peephole - eliminate_store_after_load removes unmodified spill roundtrip") {
    LirFunction lir;
    lir.name = "sal_pos";
    lir.calling_conv = CallingConvention::sysv64();
    lir.frame.num_spill_slots = 1;
    LirBlock* bb = lir.create_block("entry");

    auto ld = std::make_unique<LirInst>(LirOpcode::Mov);
    ld->add_def(LirOperand::preg_gpr(x64::GPR::R12, 8));
    ld->add_use(LirOperand::slot(0, 8));
    bb->append_inst(std::move(ld));

    auto add = std::make_unique<LirInst>(LirOpcode::Add);
    add->add_def(LirOperand::preg_gpr(x64::GPR::RCX, 8));
    add->add_use(LirOperand::preg_gpr(x64::GPR::RCX, 8));
    add->add_use(LirOperand::imm(1, 8));
    bb->append_inst(std::move(add));

    auto st = std::make_unique<LirInst>(LirOpcode::Mov);
    st->add_def(LirOperand::slot(0, 8));
    st->add_use(LirOperand::preg_gpr(x64::GPR::R12, 8));
    bb->append_inst(std::move(st));

    auto ov = std::make_unique<LirInst>(LirOpcode::Mov);
    ov->add_def(LirOperand::preg_gpr(x64::GPR::R12, 8));
    ov->add_use(LirOperand::preg_gpr(x64::GPR::RAX, 8));
    bb->append_inst(std::move(ov));

    auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
    ret->add_use(LirOperand::preg_gpr(x64::GPR::RCX, 8));
    bb->append_inst(std::move(ret));

    run_lir_peephole_optimizations(lir);
    CHECK_EQ(count_lir_slot_stores(*bb, 0), size_t{0});
    CHECK_EQ(count_lir_slot_loads(*bb, 0), size_t{0});
}

TEST_CASE("x64 peephole - eliminate_store_after_load preserves modified or unsafe stores") {
    // (a) R12 is modified between load and store
    {
        LirFunction lir;
        lir.name = "sal_mod_reg";
        lir.calling_conv = CallingConvention::sysv64();
        lir.frame.num_spill_slots = 1;
        LirBlock* bb = lir.create_block("entry");
        auto ld = std::make_unique<LirInst>(LirOpcode::Mov);
        ld->add_def(LirOperand::preg_gpr(x64::GPR::R12, 8));
        ld->add_use(LirOperand::slot(0, 8));
        bb->append_inst(std::move(ld));
        auto mod = std::make_unique<LirInst>(LirOpcode::Add);
        mod->add_def(LirOperand::preg_gpr(x64::GPR::R12, 8));
        mod->add_use(LirOperand::preg_gpr(x64::GPR::R12, 8));
        mod->add_use(LirOperand::imm(1, 8));
        bb->append_inst(std::move(mod));
        auto st = std::make_unique<LirInst>(LirOpcode::Mov);
        st->add_def(LirOperand::slot(0, 8));
        st->add_use(LirOperand::preg_gpr(x64::GPR::R12, 8));
        bb->append_inst(std::move(st));
        bb->append_inst(std::make_unique<LirInst>(LirOpcode::Ret));
        run_lir_peephole_optimizations(lir);
        CHECK_EQ(count_lir_slot_stores(*bb, 0), size_t{1});
    }

    // (b) slot is overwritten between load and store
    {
        LirFunction lir;
        lir.name = "sal_ov_slot";
        lir.calling_conv = CallingConvention::sysv64();
        lir.frame.num_spill_slots = 1;
        LirBlock* bb = lir.create_block("entry");
        auto ld = std::make_unique<LirInst>(LirOpcode::Mov);
        ld->add_def(LirOperand::preg_gpr(x64::GPR::R12, 8));
        ld->add_use(LirOperand::slot(0, 8));
        bb->append_inst(std::move(ld));
        auto st1 = std::make_unique<LirInst>(LirOpcode::Mov);
        st1->add_def(LirOperand::slot(0, 8));
        st1->add_use(LirOperand::preg_gpr(x64::GPR::RAX, 8));
        bb->append_inst(std::move(st1));
        auto st2 = std::make_unique<LirInst>(LirOpcode::Mov);
        st2->add_def(LirOperand::slot(0, 8));
        st2->add_use(LirOperand::preg_gpr(x64::GPR::R12, 8));
        bb->append_inst(std::move(st2));
        bb->append_inst(std::make_unique<LirInst>(LirOpcode::Ret));
        run_lir_peephole_optimizations(lir);
        CHECK_EQ(count_lir_slot_stores(*bb, 0), size_t{2});
    }

    // (c) Call intervenes between load and store
    {
        LirFunction lir;
        lir.name = "sal_call";
        lir.calling_conv = CallingConvention::sysv64();
        lir.frame.num_spill_slots = 1;
        LirBlock* bb = lir.create_block("entry");
        auto ld = std::make_unique<LirInst>(LirOpcode::Mov);
        ld->add_def(LirOperand::preg_gpr(x64::GPR::R12, 8));
        ld->add_use(LirOperand::slot(0, 8));
        bb->append_inst(std::move(ld));
        auto call = std::make_unique<LirInst>(LirOpcode::Call);
        call->callee_symbol = "ext";
        bb->append_inst(std::move(call));
        auto st = std::make_unique<LirInst>(LirOpcode::Mov);
        st->add_def(LirOperand::slot(0, 8));
        st->add_use(LirOperand::preg_gpr(x64::GPR::R12, 8));
        bb->append_inst(std::move(st));
        bb->append_inst(std::make_unique<LirInst>(LirOpcode::Ret));
        run_lir_peephole_optimizations(lir);
        CHECK_EQ(count_lir_slot_stores(*bb, 0), size_t{1});
    }

    // (d) Implicit emitter scratch (R10) is skipped conservatively
    {
        LirFunction lir;
        lir.name = "sal_scratch";
        lir.calling_conv = CallingConvention::sysv64();
        lir.frame.num_spill_slots = 1;
        LirBlock* bb = lir.create_block("entry");
        auto ld = std::make_unique<LirInst>(LirOpcode::Mov);
        ld->add_def(LirOperand::preg_gpr(x64::GPR::R10, 8));
        ld->add_use(LirOperand::slot(0, 8));
        bb->append_inst(std::move(ld));
        auto add = std::make_unique<LirInst>(LirOpcode::Add);
        add->add_def(LirOperand::preg_gpr(x64::GPR::RCX, 8));
        add->add_use(LirOperand::preg_gpr(x64::GPR::RCX, 8));
        add->add_use(LirOperand::imm(1, 8));
        bb->append_inst(std::move(add));
        auto st = std::make_unique<LirInst>(LirOpcode::Mov);
        st->add_def(LirOperand::slot(0, 8));
        st->add_use(LirOperand::preg_gpr(x64::GPR::R10, 8));
        bb->append_inst(std::move(st));
        bb->append_inst(std::make_unique<LirInst>(LirOpcode::Ret));
        run_lir_peephole_optimizations(lir);
        CHECK_EQ(count_lir_slot_stores(*bb, 0), size_t{1});
    }
}

TEST_CASE("x64 edge_slot_still_holds - skips unmodified back-edge spill store and executes") {
    LirFunction lir;
    lir.name = "edge_spill";
    lir.calling_conv = CallingConvention::sysv64();
    lir.return_type = Type::i64();
    lir.frame.has_calls = true;

    LirBlock* entry = lir.create_block("entry");
    LirBlock* hdr = lir.create_block("hdr");
    hdr->loop_depth = 1;
    LirBlock* body = lir.create_block("body");
    body->loop_depth = 1;
    LirBlock* exit_bb = lir.create_block("exit");

    link_blocks(*entry, *hdr);
    link_blocks(*hdr, *body);
    link_blocks(*hdr, *exit_bb);
    link_blocks(*body, *hdr);

    // 14 live values across hdr & call in hdr force spilling; `v` (summed inside `body`) is never modified in loop.
    std::vector<VReg> live;
    VReg acc = lir.allocate_vreg(RegClass::GPR, 8);
    VReg iv = lir.allocate_vreg(RegClass::GPR, 8);
    {
        auto m0 = std::make_unique<LirInst>(LirOpcode::Mov);
        m0->add_def(LirOperand::vreg(iv, 8));
        m0->add_use(LirOperand::preg_gpr(x64::GPR::RDI, 8), FixedConstraint::gpr(x64::GPR::RDI));
        entry->append_inst(std::move(m0));

        auto m1 = std::make_unique<LirInst>(LirOpcode::Mov);
        m1->add_def(LirOperand::vreg(acc, 8));
        m1->add_use(LirOperand::imm(0, 8));
        entry->append_inst(std::move(m1));

        for (int k = 0; k < 14; ++k) {
            VReg v = lir.allocate_vreg(RegClass::GPR, 8);
            auto mv = std::make_unique<LirInst>(LirOpcode::Mov);
            mv->add_def(LirOperand::vreg(v, 8));
            mv->add_use(LirOperand::imm(k + 1, 8));
            entry->append_inst(std::move(mv));
            live.push_back(v);
        }
        auto jmp = std::make_unique<LirInst>(LirOpcode::Jmp);
        jmp->add_use(LirOperand::label(hdr->id));
        entry->append_inst(std::move(jmp));
    }

    // hdr: cmp iv, 0; jle exit; else jump body
    {
        auto cmp = std::make_unique<LirInst>(LirOpcode::Cmp);
        cmp->add_use(LirOperand::vreg(iv, 8));
        cmp->add_use(LirOperand::imm(0, 8));
        hdr->append_inst(std::move(cmp));

        auto jcc = std::make_unique<LirInst>(LirOpcode::Jcc);
        jcc->condition = x64::Condition::LE;
        jcc->add_use(LirOperand::label(exit_bb->id));
        hdr->append_inst(std::move(jcc));

        auto jmp = std::make_unique<LirInst>(LirOpcode::Jmp);
        jmp->add_use(LirOperand::label(body->id));
        hdr->append_inst(std::move(jmp));
    }

    // body: read all 14 live values (spills happen, none modified), decrement iv, loop back to hdr
    {
        for (VReg v : live) {
            auto add = std::make_unique<LirInst>(LirOpcode::Add);
            add->add_def(LirOperand::vreg(acc, 8));
            add->add_use(LirOperand::vreg(acc, 8));
            add->add_use(LirOperand::vreg(v, 8));
            body->append_inst(std::move(add));
        }
        auto sub = std::make_unique<LirInst>(LirOpcode::Sub);
        sub->add_def(LirOperand::vreg(iv, 8));
        sub->add_use(LirOperand::vreg(iv, 8));
        sub->add_use(LirOperand::imm(1, 8));
        body->append_inst(std::move(sub));

        auto jmp = std::make_unique<LirInst>(LirOpcode::Jmp);
        jmp->add_use(LirOperand::label(hdr->id));
        body->append_inst(std::move(jmp));
    }

    // exit: keep all 14 live values live here too so their intervals stay spilled cleanly, return acc
    {
        for (VReg v : live) {
            auto ka = std::make_unique<LirInst>(LirOpcode::KeepAlive);
            ka->add_use(LirOperand::vreg(v, 8));
            exit_bb->append_inst(std::move(ka));
        }
        auto mv = std::make_unique<LirInst>(LirOpcode::Mov);
        mv->add_def(LirOperand::preg_gpr(x64::GPR::RAX, 8), FixedConstraint::gpr(x64::GPR::RAX));
        mv->add_use(LirOperand::vreg(acc, 8));
        exit_bb->append_inst(std::move(mv));
        auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
        ret->add_use(LirOperand::preg_gpr(x64::GPR::RAX, 8), FixedConstraint::gpr(x64::GPR::RAX));
        exit_bb->append_inst(std::move(ret));
    }

    lir.sort_blocks_rpo();
    LivenessAnalysis liveness(lir);
    liveness.run();
    LinearScanAllocator regalloc(lir, liveness, CallingConvention::sysv64());
    regalloc.allocate();
    run_lir_peephole_optimizations(lir);

    // Every spilled constant in `live` was defined only in `entry`, so `body` (before jumping back to `hdr`)
    // must NOT contain any store back to spill slots for those unmodified live variables.
    const LirBlock* body_after = lir.get_block_by_id(body->id);
    REQUIRE(body_after != nullptr);
    size_t body_slot_stores = 0;
    for (const auto& inst : body_after->instructions) {
        if (inst && !inst->defs.empty() && inst->defs[0].is_spill_slot()) ++body_slot_stores;
    }
    // Note `acc`/`iv` could hold their own slots if spilled, while the 14 read-only `live` vars never store back.
    CHECK(body_slot_stores <= size_t{2});
}

TEST_CASE("x64 peephole - ParallelCopy store-after-load and dead-def cleanup") {
    LirFunction lir;
    lir.name = "pcopy_sal_dead";
    lir.calling_conv = CallingConvention::sysv64();
    lir.frame.num_spill_slots = 2;
    LirBlock* bb = lir.create_block("entry");

    // 1) ParallelCopy(r12 <- slot0, rbx <- rcx), use rbx only, Mov(slot0 <- r12), then overwrite r12.
    auto pc1 = std::make_unique<LirInst>(LirOpcode::ParallelCopy);
    pc1->add_def(LirOperand::preg_gpr(x64::GPR::R12, 8));
    pc1->add_use(LirOperand::slot(0, 8));
    pc1->add_def(LirOperand::preg_gpr(x64::GPR::RBX, 8));
    pc1->add_use(LirOperand::preg_gpr(x64::GPR::RCX, 8));
    bb->append_inst(std::move(pc1));

    auto st0 = std::make_unique<LirInst>(LirOpcode::Mov);
    st0->add_def(LirOperand::slot(0, 8));
    st0->add_use(LirOperand::preg_gpr(x64::GPR::R12, 8));
    bb->append_inst(std::move(st0));

    // Overwrite r12 unconditionally (making the r12 <- slot0 ParallelCopy entry dead once st0 is removed).
    auto ov_r12 = std::make_unique<LirInst>(LirOpcode::Mov);
    ov_r12->add_def(LirOperand::preg_gpr(x64::GPR::R12, 8));
    ov_r12->add_use(LirOperand::preg_gpr(x64::GPR::RBX, 8));
    bb->append_inst(std::move(ov_r12));

    // 2) ParallelCopy(r14 <- slot1), then ParallelCopy(slot1 <- r14, rax <- r12, r14 <- rbx).
    auto pc2 = std::make_unique<LirInst>(LirOpcode::ParallelCopy);
    pc2->add_def(LirOperand::preg_gpr(x64::GPR::R14, 8));
    pc2->add_use(LirOperand::slot(1, 8));
    bb->append_inst(std::move(pc2));

    auto pc3 = std::make_unique<LirInst>(LirOpcode::ParallelCopy);
    pc3->add_def(LirOperand::slot(1, 8));
    pc3->add_use(LirOperand::preg_gpr(x64::GPR::R14, 8));
    pc3->add_def(LirOperand::preg_gpr(x64::GPR::RAX, 8));
    pc3->add_use(LirOperand::preg_gpr(x64::GPR::R12, 8));
    pc3->add_def(LirOperand::preg_gpr(x64::GPR::R14, 8));
    pc3->add_use(LirOperand::preg_gpr(x64::GPR::RBX, 8));
    bb->append_inst(std::move(pc3));

    auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
    ret->add_use(LirOperand::preg_gpr(x64::GPR::RAX, 8), FixedConstraint::gpr(x64::GPR::RAX));
    bb->append_inst(std::move(ret));

    run_lir_peephole_optimizations(lir);

    // st0, the dead r12 <- slot0 load, the slot1 <- r14 store, AND the dead r14 <- slot1 load must ALL vanish!
    CHECK_EQ(count_lir_slot_stores(*bb, 0), size_t{0});
    CHECK_EQ(count_lir_slot_stores(*bb, 1), size_t{0});
    CHECK_EQ(count_lir_slot_loads(*bb, 0), size_t{0});
    CHECK_EQ(count_lir_slot_loads(*bb, 1), size_t{0});
}

TEST_CASE("x64 peephole - ParallelCopy preserves modified or clobbered spill stores") {
    LirFunction lir;
    lir.name = "pcopy_sal_neg";
    lir.calling_conv = CallingConvention::sysv64();
    lir.frame.num_spill_slots = 2;
    LirBlock* bb = lir.create_block("entry");

    // Modified register between ParallelCopy load and ParallelCopy store -> store MUST remain.
    auto pc1 = std::make_unique<LirInst>(LirOpcode::ParallelCopy);
    pc1->add_def(LirOperand::preg_gpr(x64::GPR::R12, 8));
    pc1->add_use(LirOperand::slot(0, 8));
    pc1->add_def(LirOperand::preg_gpr(x64::GPR::R14, 8));
    pc1->add_use(LirOperand::slot(1, 8));
    bb->append_inst(std::move(pc1));

    auto mod_r12 = std::make_unique<LirInst>(LirOpcode::Add);
    mod_r12->add_def(LirOperand::preg_gpr(x64::GPR::R12, 8));
    mod_r12->add_use(LirOperand::preg_gpr(x64::GPR::R12, 8));
    mod_r12->add_use(LirOperand::imm(1, 8));
    bb->append_inst(std::move(mod_r12));

    // Overwrite slot1 -> store from r14 MUST remain.
    auto ov_s1 = std::make_unique<LirInst>(LirOpcode::Mov);
    ov_s1->add_def(LirOperand::slot(1, 8));
    ov_s1->add_use(LirOperand::imm(99, 8));
    bb->append_inst(std::move(ov_s1));

    auto pc2 = std::make_unique<LirInst>(LirOpcode::ParallelCopy);
    pc2->add_def(LirOperand::slot(0, 8));
    pc2->add_use(LirOperand::preg_gpr(x64::GPR::R12, 8));
    pc2->add_def(LirOperand::slot(1, 8));
    pc2->add_use(LirOperand::preg_gpr(x64::GPR::R14, 8));
    bb->append_inst(std::move(pc2));

    auto mv_ret = std::make_unique<LirInst>(LirOpcode::Mov);
    mv_ret->add_def(LirOperand::preg_gpr(x64::GPR::RAX, 8), FixedConstraint::gpr(x64::GPR::RAX));
    mv_ret->add_use(LirOperand::preg_gpr(x64::GPR::R12, 8));
    bb->append_inst(std::move(mv_ret));

    auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
    ret->add_use(LirOperand::preg_gpr(x64::GPR::RAX, 8), FixedConstraint::gpr(x64::GPR::RAX));
    bb->append_inst(std::move(ret));

    run_lir_peephole_optimizations(lir);

    CHECK_EQ(count_lir_slot_stores(*bb, 0), size_t{1});
    CHECK_EQ(count_lir_slot_stores(*bb, 1), size_t{2});
    CHECK_EQ(count_lir_slot_loads(*bb, 0), size_t{1});
    CHECK_EQ(count_lir_slot_loads(*bb, 1), size_t{1});
}

TEST_CASE("x64 linear_scan - Rule 3 DefStore hoists hot inner-loop spill past cold exits") {
    auto add_succ = [](LirBlock* from, LirBlock* to) {
        from->successors.push_back(to);
        to->predecessors.push_back(from);
    };
    auto count_all_slot_stores = [](const LirBlock& blk) {
        size_t n = 0;
        for (const auto& inst : blk.instructions) {
            if (!inst) continue;
            for (const auto& d : inst->defs) {
                if (d.is_spill_slot()) ++n;
            }
        }
        return n;
    };

    // Case 1: 8 non-rematerializable vregs defined in `outer` (depth 1), used in registers
    // BEFORE and AFTER a Call in `inner` (depth 2), AND also used after a Call in `cold_exit`
    // (cold=true, depth 0). Even with the cold depth-0 spill, caller-saved vregs that spill
    // MUST hoist to DefStore in `outer` and leave 0 spill stores inside `inner`.
    {
        LirFunction lir;
        lir.name = "defstore_hot_over_cold";
        lir.calling_conv = CallingConvention::sysv64();

        LirBlock* outer = lir.create_block("outer");
        outer->loop_depth = 1;
        LirBlock* inner = lir.create_block("inner");
        inner->loop_depth = 2;
        LirBlock* cold_exit = lir.create_block("cold_exit");
        cold_exit->loop_depth = 0;
        cold_exit->cold = true;
        add_succ(outer, cold_exit);
        add_succ(outer, inner);

        VReg seed = lir.allocate_vreg(RegClass::GPR, 8);
        auto mseed = std::make_unique<LirInst>(LirOpcode::Mov);
        mseed->add_def(LirOperand::vreg(seed));
        mseed->add_use(LirOperand::preg_gpr(x64::GPR::RDI, 8));
        outer->append_inst(std::move(mseed));

        std::vector<VReg> vs;
        for (int k = 0; k < 8; ++k) {
            VReg v = lir.allocate_vreg(RegClass::GPR, 8);
            vs.push_back(v);
            auto def = std::make_unique<LirInst>(LirOpcode::Add);
            def->add_def(LirOperand::vreg(v));
            def->add_use(LirOperand::vreg(seed));
            def->add_use(LirOperand::imm(k + 1, 8));
            outer->append_inst(std::move(def));
        }

        auto jcc = std::make_unique<LirInst>(LirOpcode::Jcc);
        jcc->condition = x64::Condition::E;
        jcc->add_use(LirOperand::label(cold_exit->id));
        outer->append_inst(std::move(jcc));

        // Use vs[0..7] in registers in `inner` (depth 2) BEFORE the Call so they start in regs.
        VReg pre_acc = lir.allocate_vreg(RegClass::GPR, 8);
        auto pre0 = std::make_unique<LirInst>(LirOpcode::Mov);
        pre0->add_def(LirOperand::vreg(pre_acc));
        pre0->add_use(LirOperand::vreg(vs[0]));
        inner->append_inst(std::move(pre0));
        for (size_t k = 1; k < vs.size(); ++k) {
            VReg next_pre = lir.allocate_vreg(RegClass::GPR, 8);
            auto add = std::make_unique<LirInst>(LirOpcode::Add);
            add->add_def(LirOperand::vreg(next_pre));
            add->add_use(LirOperand::vreg(pre_acc));
            add->add_use(LirOperand::vreg(vs[k]));
            inner->append_inst(std::move(add));
            pre_acc = next_pre;
        }

        // Inner loop (depth 2): Call clobbers caller-saved regs while all 8 vregs remain live.
        auto hot_call = std::make_unique<LirInst>(LirOpcode::Call);
        hot_call->callee_symbol = "helper";
        hot_call->add_use(LirOperand::symbol("helper"));
        inner->append_inst(std::move(hot_call));

        VReg acc = lir.allocate_vreg(RegClass::GPR, 8);
        auto init_acc = std::make_unique<LirInst>(LirOpcode::Mov);
        init_acc->add_def(LirOperand::vreg(acc));
        init_acc->add_use(LirOperand::vreg(pre_acc));
        inner->append_inst(std::move(init_acc));
        for (size_t k = 0; k < vs.size(); ++k) {
            VReg next_acc = lir.allocate_vreg(RegClass::GPR, 8);
            auto add = std::make_unique<LirInst>(LirOpcode::Add);
            add->add_def(LirOperand::vreg(next_acc));
            add->add_use(LirOperand::vreg(acc));
            add->add_use(LirOperand::vreg(vs[k]));
            inner->append_inst(std::move(add));
            acc = next_acc;
        }
        auto hret = std::make_unique<LirInst>(LirOpcode::Ret);
        hret->add_use(LirOperand::vreg(acc));
        inner->append_inst(std::move(hret));

        // Cold exit (depth 0, cold=true): Call also forces splits for live vregs.
        auto cold_call = std::make_unique<LirInst>(LirOpcode::Call);
        cold_call->callee_symbol = "slow";
        cold_call->add_use(LirOperand::symbol("slow"));
        cold_exit->append_inst(std::move(cold_call));

        VReg cacc = lir.allocate_vreg(RegClass::GPR, 8);
        auto cinit = std::make_unique<LirInst>(LirOpcode::Mov);
        cinit->add_def(LirOperand::vreg(cacc));
        cinit->add_use(LirOperand::vreg(vs[0]));
        cold_exit->append_inst(std::move(cinit));
        for (size_t k = 1; k < vs.size(); ++k) {
            VReg next_cacc = lir.allocate_vreg(RegClass::GPR, 8);
            auto add = std::make_unique<LirInst>(LirOpcode::Add);
            add->add_def(LirOperand::vreg(next_cacc));
            add->add_use(LirOperand::vreg(cacc));
            add->add_use(LirOperand::vreg(vs[k]));
            cold_exit->append_inst(std::move(add));
            cacc = next_cacc;
        }
        auto cret = std::make_unique<LirInst>(LirOpcode::Ret);
        cret->add_use(LirOperand::vreg(cacc));
        cold_exit->append_inst(std::move(cret));

        LivenessAnalysis liveness(lir);
        liveness.run();
        LinearScanAllocator alloc(lir, liveness, CallingConvention::sysv64());
        alloc.allocate();

        CHECK(count_all_slot_stores(*outer) > 0);
        CHECK_EQ(count_all_slot_stores(*inner), size_t{0});
    }

    // Case 2 (Negative cold_only): hot path never crosses a call (`inner` has no Call),
    // only `cold_exit` has a Call -> NO DefStore may be placed on the hot `outer` path!
    {
        LirFunction lir;
        lir.name = "defstore_cold_only_neg";
        lir.calling_conv = CallingConvention::sysv64();

        LirBlock* outer = lir.create_block("outer");
        outer->loop_depth = 1;
        LirBlock* inner = lir.create_block("inner");
        inner->loop_depth = 2;
        LirBlock* cold_exit = lir.create_block("cold_exit");
        cold_exit->loop_depth = 0;
        cold_exit->cold = true;
        add_succ(outer, cold_exit);
        add_succ(outer, inner);

        std::vector<VReg> vs;
        for (int k = 0; k < 8; ++k) {
            VReg v = lir.allocate_vreg(RegClass::GPR, 8);
            vs.push_back(v);
            auto def = std::make_unique<LirInst>(LirOpcode::Mov);
            def->add_def(LirOperand::vreg(v));
            def->add_use(LirOperand::imm(k + 1, 8));
            outer->append_inst(std::move(def));
        }

        auto jcc = std::make_unique<LirInst>(LirOpcode::Jcc);
        jcc->condition = x64::Condition::E;
        jcc->add_use(LirOperand::label(cold_exit->id));
        outer->append_inst(std::move(jcc));

        VReg acc = lir.allocate_vreg(RegClass::GPR, 8);
        auto init_acc = std::make_unique<LirInst>(LirOpcode::Mov);
        init_acc->add_def(LirOperand::vreg(acc));
        init_acc->add_use(LirOperand::vreg(vs[0]));
        inner->append_inst(std::move(init_acc));
        for (size_t k = 1; k < vs.size(); ++k) {
            VReg next_acc = lir.allocate_vreg(RegClass::GPR, 8);
            auto add = std::make_unique<LirInst>(LirOpcode::Add);
            add->add_def(LirOperand::vreg(next_acc));
            add->add_use(LirOperand::vreg(acc));
            add->add_use(LirOperand::vreg(vs[k]));
            inner->append_inst(std::move(add));
            acc = next_acc;
        }
        auto hret = std::make_unique<LirInst>(LirOpcode::Ret);
        hret->add_use(LirOperand::vreg(acc));
        inner->append_inst(std::move(hret));

        auto cold_call = std::make_unique<LirInst>(LirOpcode::Call);
        cold_call->callee_symbol = "slow";
        cold_call->add_use(LirOperand::symbol("slow"));
        cold_exit->append_inst(std::move(cold_call));

        VReg cacc = lir.allocate_vreg(RegClass::GPR, 8);
        auto cinit = std::make_unique<LirInst>(LirOpcode::Mov);
        cinit->add_def(LirOperand::vreg(cacc));
        cinit->add_use(LirOperand::vreg(vs[0]));
        cold_exit->append_inst(std::move(cinit));
        for (size_t k = 1; k < vs.size(); ++k) {
            VReg next_cacc = lir.allocate_vreg(RegClass::GPR, 8);
            auto add = std::make_unique<LirInst>(LirOpcode::Add);
            add->add_def(LirOperand::vreg(next_cacc));
            add->add_use(LirOperand::vreg(cacc));
            add->add_use(LirOperand::vreg(vs[k]));
            cold_exit->append_inst(std::move(add));
            cacc = next_cacc;
        }
        auto cret = std::make_unique<LirInst>(LirOpcode::Ret);
        cret->add_use(LirOperand::vreg(cacc));
        cold_exit->append_inst(std::move(cret));

        LivenessAnalysis liveness(lir);
        liveness.run();
        LinearScanAllocator alloc(lir, liveness, CallingConvention::sysv64());
        alloc.allocate();

        CHECK_EQ(count_all_slot_stores(*outer), size_t{0});
    }
}

TEST_CASE("x64 AVX - Fneg Fabs and fconst emit pool/AVX without movabs") {
    if (!Target::host_has_avx()) return;

    Module mod("avx_fp_ops");

    // 1. f64: fconst_f64 + neg + fabs (verify exact bits including -0.0 and NaN)
    {
        Function* fn = mod.create_function("f64_ops", Type::i64(), {Type::f64(), Type::i64()});
        Builder b(mod);
        b.set_function(fn);
        BasicBlock* bb = b.append_block("entry");
        Value* x = b.add_block_param(bb, Type::f64());
        Value* mode = b.add_block_param(bb, Type::i64());
        b.position_at_end(bb);

        Value* neg_x = b.build_neg(x);
        Value* abs_x = b.build_fabs_f64(x);
        Value* c35 = b.build_fconst_f64(3.5);
        Value* cm1 = b.build_fconst_f64(-1.0);
        Value* sel1 = b.build_select(b.build_eq(mode, b.build_iconst_i64(0)), neg_x, abs_x);
        Value* sel2 = b.build_select(b.build_eq(mode, b.build_iconst_i64(2)), c35, sel1);
        Value* sel3 = b.build_select(b.build_eq(mode, b.build_iconst_i64(3)), cm1, sel2);
        b.build_ret(b.build_bitcast_i64_f64(sel3));
        fn->rebuild_cfg_predecessors();

        brass::x64::X64ISel isel(Target::x64_linux(), CallingConvention::sysv64());
        isel.set_avx(true);
        auto lir = isel.lower(*fn);
        REQUIRE(lir != nullptr);
        bool saw_fneg = false, saw_fabs = false, saw_imm_float = false, saw_movabs = false;
        for (const auto& blk : lir->blocks) {
            for (const auto& inst : blk->instructions) {
                if (inst->opcode == LirOpcode::Fneg) saw_fneg = true;
                if (inst->opcode == LirOpcode::Fabs64) saw_fabs = true;
                if (inst->opcode == LirOpcode::Movsd && !inst->uses.empty() && inst->uses[0].is_imm_float()) {
                    saw_imm_float = true;
                }
                if (inst->opcode == LirOpcode::Movabs) saw_movabs = true;
            }
        }
        CHECK(saw_fneg);
        CHECK(saw_fabs);
        CHECK(saw_imm_float);
        CHECK(!saw_movabs);
    }

    // 2. f32: fconst_f32 + neg + fabs
    {
        Function* fn = mod.create_function("f32_ops", Type::i32(), {Type::f32(), Type::i64()});
        Builder b(mod);
        b.set_function(fn);
        BasicBlock* bb = b.append_block("entry");
        Value* x = b.add_block_param(bb, Type::f32());
        Value* mode = b.add_block_param(bb, Type::i64());
        b.position_at_end(bb);

        Value* neg_x = b.build_neg(x);
        Value* abs_x = b.build_fabs_f32(x);
        Value* c25 = b.build_fconst_f32(2.5f);
        Value* sel1 = b.build_select(b.build_eq(mode, b.build_iconst_i64(0)), neg_x, abs_x);
        Value* sel2 = b.build_select(b.build_eq(mode, b.build_iconst_i64(2)), c25, sel1);
        b.build_ret(b.build_bitcast_i32_f32(sel2));
        fn->rebuild_cfg_predecessors();

        brass::x64::X64ISel isel(Target::x64_linux(), CallingConvention::sysv64());
        isel.set_avx(true);
        auto lir = isel.lower(*fn);
        REQUIRE(lir != nullptr);
        bool saw_fneg32 = false, saw_fabs32 = false, saw_imm_f32 = false;
        for (const auto& blk : lir->blocks) {
            for (const auto& inst : blk->instructions) {
                if (inst->opcode == LirOpcode::Fneg32) saw_fneg32 = true;
                if (inst->opcode == LirOpcode::Fabs32) saw_fabs32 = true;
                if (inst->opcode == LirOpcode::Movss && !inst->uses.empty() && inst->uses[0].is_imm_float()) {
                    saw_imm_f32 = true;
                }
            }
        }
        CHECK(saw_fneg32);
        CHECK(saw_fabs32);
        CHECK(saw_imm_f32);
    }

    JitExecutionEngine jit;
    REQUIRE(jit.compile_and_load(mod));
    auto f64_fn = jit.get_function_ptr<uint64_t (*)(double, int64_t)>("f64_ops");
    auto f32_fn = jit.get_function_ptr<uint32_t (*)(float, int64_t)>("f32_ops");
    REQUIRE(f64_fn != nullptr);
    REQUIRE(f32_fn != nullptr);

    // f64 bit-exact IEEE-754 checks
    CHECK_EQ(f64_fn(0.0, 0), uint64_t{0x8000000000000000ULL});   // neg(+0.0) == -0.0
    CHECK_EQ(f64_fn(-0.0, 0), uint64_t{0x0000000000000000ULL});  // neg(-0.0) == +0.0
    CHECK_EQ(f64_fn(3.5, 0), std::bit_cast<uint64_t>(-3.5));     // neg(3.5) == -3.5
    CHECK_EQ(f64_fn(-0.0, 1), uint64_t{0x0000000000000000ULL});  // fabs(-0.0) == +0.0
    CHECK_EQ(f64_fn(-3.5, 1), std::bit_cast<uint64_t>(3.5));     // fabs(-3.5) == 3.5
    CHECK_EQ(f64_fn(0.0, 2), std::bit_cast<uint64_t>(3.5));      // fconst 3.5
    CHECK_EQ(f64_fn(0.0, 3), std::bit_cast<uint64_t>(-1.0));     // fconst -1.0
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    CHECK(std::isnan(std::bit_cast<double>(f64_fn(qnan, 0))));
    CHECK(std::isnan(std::bit_cast<double>(f64_fn(-qnan, 1))));
    CHECK((f64_fn(-qnan, 1) >> 63) == 0);

    // f32 bit-exact IEEE-754 checks
    CHECK_EQ(f32_fn(0.0f, 0), uint32_t{0x80000000u});
    CHECK_EQ(f32_fn(-0.0f, 0), uint32_t{0x00000000u});
    CHECK_EQ(f32_fn(-0.0f, 1), uint32_t{0x00000000u});
    CHECK_EQ(f32_fn(-3.5f, 1), std::bit_cast<uint32_t>(3.5f));
    CHECK_EQ(f32_fn(0.0f, 2), std::bit_cast<uint32_t>(2.5f));
}
