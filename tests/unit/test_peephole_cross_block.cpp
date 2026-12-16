#include "test_framework.hpp"
#include <brass/codegen/peephole.hpp>
#include <brass/codegen/lir.hpp>
#include <brass/target/x64/x64_registers.hpp>
#include <brass/target/aarch64/aarch64_registers.hpp>

using namespace brass;
using namespace brass::codegen;
using namespace brass::x64;

TEST_CASE("Peephole - Eliminate Store After Load Across Jcc") {
    // Positive: Mov rax, [slot 0]; Cmp rbx, 0; Jcc NE target; Mov [slot 0], rax; Ret rcx
    // Jcc only reads flags and jumps; on fallthrough rax still holds [slot 0], so
    // the store back to [slot 0] is redundant and should be eliminated.
    {
        LirFunction fn;
        LirBlock* bb = fn.create_block("entry");
        LirBlock* target = fn.create_block("target");

        auto load = std::make_unique<LirInst>(LirOpcode::Mov);
        load->add_def(LirOperand::preg_gpr(GPR::RAX, 8));
        load->add_use(LirOperand::slot(0, 8));
        bb->append_inst(std::move(load));

        auto cmp = std::make_unique<LirInst>(LirOpcode::Cmp);
        cmp->add_use(LirOperand::preg_gpr(GPR::RBX, 8));
        cmp->add_use(LirOperand::imm(0, 8));
        bb->append_inst(std::move(cmp));

        auto jcc = std::make_unique<LirInst>(LirOpcode::Jcc);
        jcc->condition = Condition::NE;
        jcc->add_use(LirOperand::label(target->id));
        bb->append_inst(std::move(jcc));

        auto store = std::make_unique<LirInst>(LirOpcode::Mov);
        store->add_def(LirOperand::slot(0, 8));
        store->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        bb->append_inst(std::move(store));

        auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
        ret->add_use(LirOperand::preg_gpr(GPR::RCX, 8));
        bb->append_inst(std::move(ret));

        auto tret = std::make_unique<LirInst>(LirOpcode::Ret);
        tret->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        target->append_inst(std::move(tret));

        PeepholeStats stats = run_lir_peephole_optimizations(fn);
        CHECK_EQ(stats.redundant_moves_eliminated, size_t(1));
        CHECK_EQ(bb->instructions.size(), size_t(4));
        CHECK(bb->instructions[0]->opcode == LirOpcode::Mov);
        CHECK(bb->instructions[0]->defs[0].is_preg());
        CHECK(bb->instructions[0]->uses[0].is_spill_slot());
    }

    // Negative 1: rax is modified after Jcc -> store must be kept.
    {
        LirFunction fn;
        LirBlock* bb = fn.create_block("entry");
        LirBlock* target = fn.create_block("target");

        auto load = std::make_unique<LirInst>(LirOpcode::Mov);
        load->add_def(LirOperand::preg_gpr(GPR::RAX, 8));
        load->add_use(LirOperand::slot(0, 8));
        bb->append_inst(std::move(load));

        auto jcc = std::make_unique<LirInst>(LirOpcode::Jcc);
        jcc->condition = Condition::NE;
        jcc->add_use(LirOperand::label(target->id));
        bb->append_inst(std::move(jcc));

        auto add = std::make_unique<LirInst>(LirOpcode::Add);
        add->add_def(LirOperand::preg_gpr(GPR::RAX, 8));
        add->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        add->add_use(LirOperand::imm(1, 8));
        bb->append_inst(std::move(add));

        auto store = std::make_unique<LirInst>(LirOpcode::Mov);
        store->add_def(LirOperand::slot(0, 8));
        store->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        bb->append_inst(std::move(store));

        auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
        ret->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        bb->append_inst(std::move(ret));

        auto tret = std::make_unique<LirInst>(LirOpcode::Ret);
        tret->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        target->append_inst(std::move(tret));

        PeepholeStats stats = run_lir_peephole_optimizations(fn);
        CHECK_EQ(stats.redundant_moves_eliminated, size_t(0));
        CHECK_EQ(bb->instructions.size(), size_t(5));
    }

    // Negative 2: slot 0 is overwritten after Jcc -> store must be kept.
    {
        LirFunction fn;
        LirBlock* bb = fn.create_block("entry");
        LirBlock* target = fn.create_block("target");

        auto load = std::make_unique<LirInst>(LirOpcode::Mov);
        load->add_def(LirOperand::preg_gpr(GPR::RAX, 8));
        load->add_use(LirOperand::slot(0, 8));
        bb->append_inst(std::move(load));

        auto jcc = std::make_unique<LirInst>(LirOpcode::Jcc);
        jcc->condition = Condition::NE;
        jcc->add_use(LirOperand::label(target->id));
        bb->append_inst(std::move(jcc));

        auto overwrite = std::make_unique<LirInst>(LirOpcode::Mov);
        overwrite->add_def(LirOperand::slot(0, 8));
        overwrite->add_use(LirOperand::preg_gpr(GPR::RCX, 8));
        bb->append_inst(std::move(overwrite));

        auto store = std::make_unique<LirInst>(LirOpcode::Mov);
        store->add_def(LirOperand::slot(0, 8));
        store->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        bb->append_inst(std::move(store));

        auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
        ret->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        bb->append_inst(std::move(ret));

        auto tret = std::make_unique<LirInst>(LirOpcode::Ret);
        tret->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        target->append_inst(std::move(tret));

        PeepholeStats stats = run_lir_peephole_optimizations(fn);
        CHECK_EQ(stats.redundant_moves_eliminated, size_t(0));
        CHECK_EQ(bb->instructions.size(), size_t(5));
    }

    // Negative 3: Call intervenes after Jcc -> store must be kept.
    {
        LirFunction fn;
        LirBlock* bb = fn.create_block("entry");
        LirBlock* target = fn.create_block("target");

        auto load = std::make_unique<LirInst>(LirOpcode::Mov);
        load->add_def(LirOperand::preg_gpr(GPR::RAX, 8));
        load->add_use(LirOperand::slot(0, 8));
        bb->append_inst(std::move(load));

        auto jcc = std::make_unique<LirInst>(LirOpcode::Jcc);
        jcc->condition = Condition::NE;
        jcc->add_use(LirOperand::label(target->id));
        bb->append_inst(std::move(jcc));

        auto call = std::make_unique<LirInst>(LirOpcode::Call);
        call->callee_symbol = "helper";
        call->add_use(LirOperand::symbol("helper"));
        bb->append_inst(std::move(call));

        auto store = std::make_unique<LirInst>(LirOpcode::Mov);
        store->add_def(LirOperand::slot(0, 8));
        store->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        bb->append_inst(std::move(store));

        auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
        ret->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        bb->append_inst(std::move(ret));

        auto tret = std::make_unique<LirInst>(LirOpcode::Ret);
        tret->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        target->append_inst(std::move(tret));

        PeepholeStats stats = run_lir_peephole_optimizations(fn);
        CHECK_EQ(stats.redundant_moves_eliminated, size_t(0));
        CHECK_EQ(bb->instructions.size(), size_t(5));
    }
}

TEST_CASE("x64 peephole - cross-block fallthrough_only eliminate_store_after_load") {
    auto add_succ = [](LirBlock* from, LirBlock* to) {
        from->successors.push_back(to);
        to->predecessors.push_back(from);
    };

    // Positive 1: load in `entry`, Jcc to `target`, redundant store in fallthrough `cont` -> eliminated.
    {
        LirFunction fn;
        fn.calling_conv = CallingConvention::sysv64();
        fn.frame.num_spill_slots = 1;
        LirBlock* entry = fn.create_block("entry");
        LirBlock* cont = fn.create_block("cont");
        LirBlock* target = fn.create_block("target");
        add_succ(entry, target);
        add_succ(entry, cont);

        auto load = std::make_unique<LirInst>(LirOpcode::Mov);
        load->add_def(LirOperand::preg_gpr(GPR::RAX, 8));
        load->add_use(LirOperand::slot(0, 8));
        entry->append_inst(std::move(load));

        auto jcc = std::make_unique<LirInst>(LirOpcode::Jcc);
        jcc->condition = Condition::NE;
        jcc->add_use(LirOperand::label(target->id));
        entry->append_inst(std::move(jcc));

        auto store = std::make_unique<LirInst>(LirOpcode::Mov);
        store->add_def(LirOperand::slot(0, 8));
        store->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        cont->append_inst(std::move(store));

        auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
        ret->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        cont->append_inst(std::move(ret));

        auto tret = std::make_unique<LirInst>(LirOpcode::Ret);
        tret->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        target->append_inst(std::move(tret));

        PeepholeStats stats = run_lir_peephole_optimizations(fn);
        CHECK_EQ(stats.redundant_moves_eliminated, size_t(1));
        CHECK_EQ(cont->instructions.size(), size_t(1));
        CHECK(cont->instructions[0]->opcode == LirOpcode::Ret);
    }

    // Positive 2: store in `entry`, Jcc to `target`, duplicate store in fallthrough `cont` -> eliminated.
    {
        LirFunction fn;
        fn.calling_conv = CallingConvention::sysv64();
        fn.frame.num_spill_slots = 1;
        LirBlock* entry = fn.create_block("entry");
        LirBlock* cont = fn.create_block("cont");
        LirBlock* target = fn.create_block("target");
        add_succ(entry, target);
        add_succ(entry, cont);

        auto st1 = std::make_unique<LirInst>(LirOpcode::Mov);
        st1->add_def(LirOperand::slot(0, 8));
        st1->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        entry->append_inst(std::move(st1));

        auto jcc = std::make_unique<LirInst>(LirOpcode::Jcc);
        jcc->condition = Condition::NE;
        jcc->add_use(LirOperand::label(target->id));
        entry->append_inst(std::move(jcc));

        auto st2 = std::make_unique<LirInst>(LirOpcode::Mov);
        st2->add_def(LirOperand::slot(0, 8));
        st2->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        cont->append_inst(std::move(st2));

        auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
        ret->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        cont->append_inst(std::move(ret));

        auto tret = std::make_unique<LirInst>(LirOpcode::Ret);
        tret->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        target->append_inst(std::move(tret));

        PeepholeStats stats = run_lir_peephole_optimizations(fn);
        CHECK_EQ(stats.redundant_moves_eliminated, size_t(1));
        CHECK_EQ(cont->instructions.size(), size_t(1));
        CHECK(cont->instructions[0]->opcode == LirOpcode::Ret);
    }

    // Negative 1: Join block (`cont` has two predecessors) -> store MUST be kept.
    {
        LirFunction fn;
        fn.calling_conv = CallingConvention::sysv64();
        fn.frame.num_spill_slots = 1;
        LirBlock* entry = fn.create_block("entry");
        LirBlock* cont = fn.create_block("cont");
        LirBlock* target = fn.create_block("target");
        add_succ(entry, target);
        add_succ(entry, cont);
        add_succ(target, cont);

        auto load = std::make_unique<LirInst>(LirOpcode::Mov);
        load->add_def(LirOperand::preg_gpr(GPR::RAX, 8));
        load->add_use(LirOperand::slot(0, 8));
        entry->append_inst(std::move(load));

        auto jcc = std::make_unique<LirInst>(LirOpcode::Jcc);
        jcc->condition = Condition::NE;
        jcc->add_use(LirOperand::label(target->id));
        entry->append_inst(std::move(jcc));

        auto store = std::make_unique<LirInst>(LirOpcode::Mov);
        store->add_def(LirOperand::slot(0, 8));
        store->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        cont->append_inst(std::move(store));

        auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
        ret->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        cont->append_inst(std::move(ret));

        auto tjmp = std::make_unique<LirInst>(LirOpcode::Jmp);
        tjmp->add_use(LirOperand::label(cont->id));
        target->append_inst(std::move(tjmp));

        PeepholeStats stats = run_lir_peephole_optimizations(fn);
        CHECK_EQ(stats.redundant_moves_eliminated, size_t(0));
        CHECK_EQ(cont->instructions.size(), size_t(2));
    }

    // Negative 2: Slot overwritten before Jcc -> store in `cont` MUST be kept.
    {
        LirFunction fn;
        fn.calling_conv = CallingConvention::sysv64();
        fn.frame.num_spill_slots = 1;
        LirBlock* entry = fn.create_block("entry");
        LirBlock* cont = fn.create_block("cont");
        LirBlock* target = fn.create_block("target");
        add_succ(entry, target);
        add_succ(entry, cont);

        auto load = std::make_unique<LirInst>(LirOpcode::Mov);
        load->add_def(LirOperand::preg_gpr(GPR::RAX, 8));
        load->add_use(LirOperand::slot(0, 8));
        entry->append_inst(std::move(load));

        auto ov = std::make_unique<LirInst>(LirOpcode::Mov);
        ov->add_def(LirOperand::slot(0, 8));
        ov->add_use(LirOperand::preg_gpr(GPR::RCX, 8));
        entry->append_inst(std::move(ov));

        auto jcc = std::make_unique<LirInst>(LirOpcode::Jcc);
        jcc->condition = Condition::NE;
        jcc->add_use(LirOperand::label(target->id));
        entry->append_inst(std::move(jcc));

        auto store = std::make_unique<LirInst>(LirOpcode::Mov);
        store->add_def(LirOperand::slot(0, 8));
        store->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        cont->append_inst(std::move(store));

        auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
        ret->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        cont->append_inst(std::move(ret));

        auto tret = std::make_unique<LirInst>(LirOpcode::Ret);
        tret->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        target->append_inst(std::move(tret));

        PeepholeStats stats = run_lir_peephole_optimizations(fn);
        CHECK_EQ(stats.redundant_moves_eliminated, size_t(0));
        CHECK_EQ(cont->instructions.size(), size_t(2));
    }

    // Negative 3: Register modified in `cont` before store -> store MUST be kept.
    {
        LirFunction fn;
        fn.calling_conv = CallingConvention::sysv64();
        fn.frame.num_spill_slots = 1;
        LirBlock* entry = fn.create_block("entry");
        LirBlock* cont = fn.create_block("cont");
        LirBlock* target = fn.create_block("target");
        add_succ(entry, target);
        add_succ(entry, cont);

        auto load = std::make_unique<LirInst>(LirOpcode::Mov);
        load->add_def(LirOperand::preg_gpr(GPR::RAX, 8));
        load->add_use(LirOperand::slot(0, 8));
        entry->append_inst(std::move(load));

        auto jcc = std::make_unique<LirInst>(LirOpcode::Jcc);
        jcc->condition = Condition::NE;
        jcc->add_use(LirOperand::label(target->id));
        entry->append_inst(std::move(jcc));

        auto mod = std::make_unique<LirInst>(LirOpcode::Add);
        mod->add_def(LirOperand::preg_gpr(GPR::RAX, 8));
        mod->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        mod->add_use(LirOperand::imm(1, 8));
        cont->append_inst(std::move(mod));

        auto store = std::make_unique<LirInst>(LirOpcode::Mov);
        store->add_def(LirOperand::slot(0, 8));
        store->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        cont->append_inst(std::move(store));

        auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
        ret->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        cont->append_inst(std::move(ret));

        auto tret = std::make_unique<LirInst>(LirOpcode::Ret);
        tret->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        target->append_inst(std::move(tret));

        PeepholeStats stats = run_lir_peephole_optimizations(fn);
        CHECK_EQ(stats.redundant_moves_eliminated, size_t(0));
        CHECK_EQ(cont->instructions.size(), size_t(3));
    }
}

TEST_CASE("Peephole - zext32 across Jcc, ALU-flag Test elimination, and spill-slot cmp aliasing") {
    auto add_succ = [](LirBlock* from, LirBlock* to) { from->successors.push_back(to); to->predecessors.push_back(from); };
    auto mk_alu = [](GPR dst, int64_t imm) {
        auto i = std::make_unique<LirInst>(LirOpcode::Add32);
        i->add_def(LirOperand::preg_gpr(dst, 4)); i->add_use(LirOperand::preg_gpr(dst, 4)); i->add_use(LirOperand::imm(imm, 4));
        return i;
    };
    auto mk_jcc = [](Condition c, LirBlock* t) {
        auto j = std::make_unique<LirInst>(LirOpcode::Jcc); j->condition = c; j->add_use(LirOperand::label(t->id)); return j;
    };
    auto mk_ret = [](GPR r) { auto rt = std::make_unique<LirInst>(LirOpcode::Ret); rt->add_use(LirOperand::preg_gpr(r, 8)); return rt; };
    auto mk_test32 = [](GPR r) {
        auto t = std::make_unique<LirInst>(LirOpcode::Test32); t->add_use(LirOperand::preg_gpr(r, 4)); t->add_use(LirOperand::preg_gpr(r, 4)); return t;
    };
    {
        LirFunction fn; fn.calling_conv = CallingConvention::sysv64();
        LirBlock *e = fn.create_block("e"), *c = fn.create_block("c"), *t = fn.create_block("t");
        add_succ(e, t); add_succ(e, c);
        e->append_inst(mk_alu(GPR::RAX, 1)); e->append_inst(mk_jcc(Condition::O, t));
        auto z = std::make_unique<LirInst>(LirOpcode::Mov32);
        z->add_def(LirOperand::preg_gpr(GPR::RAX, 4)); z->add_use(LirOperand::preg_gpr(GPR::RAX, 4));
        c->append_inst(std::move(z)); c->append_inst(mk_ret(GPR::RAX)); t->append_inst(mk_ret(GPR::RAX));
        CHECK(run_lir_peephole_optimizations(fn).redundant_moves_eliminated >= size_t(1)); CHECK_EQ(c->instructions.size(), size_t(1));
    }
    {
        LirFunction fn; fn.calling_conv = CallingConvention::sysv64();
        LirBlock *e = fn.create_block("e"), *c = fn.create_block("c"), *t = fn.create_block("t");
        add_succ(e, t); add_succ(e, c); add_succ(c, t);
        e->append_inst(mk_alu(GPR::RAX, -1)); e->append_inst(mk_jcc(Condition::O, t));
        c->append_inst(mk_test32(GPR::RAX)); c->append_inst(mk_jcc(Condition::E, t)); c->append_inst(mk_ret(GPR::RAX)); t->append_inst(mk_ret(GPR::RAX));
        CHECK(run_lir_peephole_optimizations(fn).arithmetic_simplified >= size_t(1)); CHECK_EQ(c->instructions.size(), size_t(2));
    }
    {
        LirFunction fn; fn.calling_conv = CallingConvention::sysv64();
        LirBlock *e = fn.create_block("e"), *t = fn.create_block("t"); add_succ(e, t);
        e->append_inst(mk_alu(GPR::RAX, -1)); e->append_inst(mk_test32(GPR::RAX));
        e->append_inst(mk_jcc(Condition::L, t)); e->append_inst(mk_ret(GPR::RAX)); t->append_inst(mk_ret(GPR::RAX));
        CHECK_EQ(run_lir_peephole_optimizations(fn).arithmetic_simplified, size_t(0)); CHECK_EQ(e->instructions.size(), size_t(4));
    }
    {
        LirFunction fn; fn.calling_conv = CallingConvention::sysv64(); fn.frame.num_spill_slots = 1;
        LirBlock *e = fn.create_block("e"), *t = fn.create_block("t"); add_succ(e, t);
        auto mk_cmp = [] { auto cp = std::make_unique<LirInst>(LirOpcode::Cmp); cp->add_use(LirOperand::slot(0, 8)); cp->add_use(LirOperand::preg_gpr(GPR::RSI, 8)); return cp; };
        auto st = std::make_unique<LirInst>(LirOpcode::Movsd);
        st->add_def(LirOperand::mem(PReg::gpr(GPR::R15), 24, 8)); st->add_use(LirOperand::preg_xmm(XMM::XMM0, 8));
        e->append_inst(mk_cmp()); e->append_inst(mk_jcc(Condition::NE, t)); e->append_inst(std::move(st));
        e->append_inst(mk_cmp()); e->append_inst(mk_jcc(Condition::E, t)); e->append_inst(mk_ret(GPR::RAX)); t->append_inst(mk_ret(GPR::RAX));
        CHECK(run_lir_peephole_optimizations(fn).arithmetic_simplified >= size_t(1)); CHECK_EQ(e->instructions.size(), size_t(5));
    }
}

TEST_CASE("Peephole - a compare repeated in a fallthrough block is kept on aarch64 (its first may become a cbz)") {
    auto add_succ = [](LirBlock* from, LirBlock* to) { from->successors.push_back(to); to->predecessors.push_back(from); };
    // cmp r, 0; b.eq t | cmp r, 0; b.lt t; ret -- the first pair is a cbz on
    // aarch64 (no flags set), so the second compare is what b.lt reads.
    for (const bool a64 : {true, false}) {
        LirFunction fn;
        fn.calling_conv = a64 ? CallingConvention::apple_aapcs64() : CallingConvention::sysv64();
        const PReg r = a64 ? PReg::aarch64_gpr(aarch64::GPR::X3) : PReg::gpr(GPR::RBX);
        LirBlock *e = fn.create_block("e"), *c = fn.create_block("c"), *t = fn.create_block("t");
        add_succ(e, t); add_succ(e, c); add_succ(c, t);
        auto mk_cmp = [&] {
            auto cp = std::make_unique<LirInst>(LirOpcode::Cmp);
            cp->add_use(LirOperand::preg(r, 8)); cp->add_use(LirOperand::imm(0, 8)); return cp;
        };
        auto mk_jcc = [](Condition cc, LirBlock* to) {
            auto j = std::make_unique<LirInst>(LirOpcode::Jcc); j->condition = cc; j->add_use(LirOperand::label(to->id)); return j;
        };
        auto mk_ret = [&] { auto rt = std::make_unique<LirInst>(LirOpcode::Ret); rt->add_use(LirOperand::preg(r, 8)); return rt; };
        e->append_inst(mk_cmp()); e->append_inst(mk_jcc(Condition::E, t));
        c->append_inst(mk_cmp()); c->append_inst(mk_jcc(Condition::L, t)); c->append_inst(mk_ret());
        t->append_inst(mk_ret());
        run_lir_peephole_optimizations(fn);
        CHECK_EQ(c->instructions.size(), a64 ? size_t(3) : size_t(2));
    }
}
