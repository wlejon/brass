#include "test_framework.hpp"
#include <brass/brass.hpp>
#include <brass/codegen/peephole.hpp>
#include <brass/target/x64/x64_isel.hpp>
#include <brass/target/x64/x64_registers.hpp>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

using namespace brass;
using namespace brass::codegen;
using namespace brass::x64;

namespace {

size_t count_op(const LirFunction& fn, LirOpcode op) {
    size_t n = 0;
    for (const auto& b : fn.blocks) {
        for (const auto& inst : b->instructions) n += inst && inst->opcode == op;
    }
    return n;
}

std::unique_ptr<LirFunction> lower(Module& mod, const char* name, bool avx) {
    Function* fn = mod.get_function(name);
    REQUIRE(fn != nullptr);
    fn->rebuild_cfg_predecessors();
    X64ISel isel(Target::x64_linux(), CallingConvention::sysv64());
    isel.set_avx(avx);
    return isel.lower(*fn);
}

const char* kModule = R"(module @fp_sel

func @min_slt64(%a: f64, %b: f64) -> f64 {
entry:
  %c = slt.f64 %a, %b
  %r = select.f64 %c, %a, %b
  ret %r
}

func @min_sgt64(%a: f64, %b: f64) -> f64 {
entry:
  %c = sgt.f64 %a, %b
  %r = select.f64 %c, %b, %a
  ret %r
}

func @max_sgt64(%a: f64, %b: f64) -> f64 {
entry:
  %c = sgt.f64 %a, %b
  %r = select.f64 %c, %a, %b
  ret %r
}

func @max_slt64(%a: f64, %b: f64) -> f64 {
entry:
  %c = slt.f64 %a, %b
  %r = select.f64 %c, %b, %a
  ret %r
}

func @min_slt32(%a: f32, %b: f32) -> f32 {
entry:
  %c = slt.f32 %a, %b
  %r = select.f32 %c, %a, %b
  ret %r
}

func @max_sgt32(%a: f32, %b: f32) -> f32 {
entry:
  %c = sgt.f32 %a, %b
  %r = select.f32 %c, %a, %b
  ret %r
}

func @sle_min64(%a: f64, %b: f64) -> f64 {
entry:
  %c = sle.f64 %a, %b
  %r = select.f64 %c, %a, %b
  ret %r
}

func @sge_max64(%a: f64, %b: f64) -> f64 {
entry:
  %c = sge.f64 %a, %b
  %r = select.f64 %c, %a, %b
  ret %r
}

func @eq_sel64(%a: f64, %b: f64, %t: f64, %f: f64) -> f64 {
entry:
  %c = eq.f64 %a, %b
  %r = select.f64 %c, %t, %f
  ret %r
}

func @ne_sel64(%a: f64, %b: f64, %t: f64, %f: f64) -> f64 {
entry:
  %c = ne.f64 %a, %b
  %r = select.f64 %c, %t, %f
  ret %r
}

func @slt_sel32(%a: f32, %b: f32, %t: f32, %f: f32) -> f32 {
entry:
  %c = slt.f32 %a, %b
  %r = select.f32 %c, %t, %f
  ret %r
}

func @remat_fp_cmp(%a: f64, %b: f64, %p: i64) -> f64 {
entry:
  %c = sgt.f64 %a, %b
  %t = iconst.i32 10
  %f = iconst.i32 20
  %k = select.i32 %c, %t, %f
  store.i32 %p, 0, %k
  %m = select.f64 %c, %a, %b
  ret %m
}

func @self_eq(%x: f64) -> i32 {
entry:
  %c = eq.f64 %x, %x
  ret %c
}

func @self_ne(%x: f64) -> i32 {
entry:
  %c = ne.f64 %x, %x
  ret %c
}
)";

}  // namespace

TEST_CASE("x64 FP select - min/max LIR stays in XMM for both AVX and SSE") {
    auto mod = parse_module(kModule);
    REQUIRE(mod != nullptr);

    for (bool avx : {false, true}) {
        for (const char* name : {"min_slt64", "min_sgt64"}) {
            auto lir = lower(*mod, name, avx);
            CHECK_EQ(count_op(*lir, LirOpcode::Minsd), 1u);
            CHECK_EQ(count_op(*lir, LirOpcode::Movq_gx), 0u);
            CHECK_EQ(count_op(*lir, LirOpcode::Movq_xg), 0u);
            CHECK_EQ(count_op(*lir, LirOpcode::Cmovcc), 0u);
        }
        for (const char* name : {"max_sgt64", "max_slt64"}) {
            auto lir = lower(*mod, name, avx);
            CHECK_EQ(count_op(*lir, LirOpcode::Maxsd), 1u);
            CHECK_EQ(count_op(*lir, LirOpcode::Movq_gx), 0u);
            CHECK_EQ(count_op(*lir, LirOpcode::Movq_xg), 0u);
            CHECK_EQ(count_op(*lir, LirOpcode::Cmovcc), 0u);
        }
        auto min32 = lower(*mod, "min_slt32", avx);
        CHECK_EQ(count_op(*min32, LirOpcode::Minss), 1u);
        CHECK_EQ(count_op(*min32, LirOpcode::Movd_gx), 0u);
        CHECK_EQ(count_op(*min32, LirOpcode::Cmovcc), 0u);

        auto max32 = lower(*mod, "max_sgt32", avx);
        CHECK_EQ(count_op(*max32, LirOpcode::Maxss), 1u);
        CHECK_EQ(count_op(*max32, LirOpcode::Movd_gx), 0u);
        CHECK_EQ(count_op(*max32, LirOpcode::Cmovcc), 0u);
    }

    for (const char* name : {"sle_min64", "sge_max64", "eq_sel64", "ne_sel64"}) {
        auto lir = lower(*mod, name, true);
        CHECK_EQ(count_op(*lir, LirOpcode::Vcmppd), 1u);
        CHECK_EQ(count_op(*lir, LirOpcode::Vblendvpd), 1u);
        CHECK_EQ(count_op(*lir, LirOpcode::Movq_gx), 0u);
        CHECK_EQ(count_op(*lir, LirOpcode::Cmovcc), 0u);
    }
    auto sel32 = lower(*mod, "slt_sel32", true);
    CHECK_EQ(count_op(*sel32, LirOpcode::Vcmpps), 1u);
    CHECK_EQ(count_op(*sel32, LirOpcode::Vblendvps), 1u);
    CHECK_EQ(count_op(*sel32, LirOpcode::Movd_gx), 0u);
    CHECK_EQ(count_op(*sel32, LirOpcode::Cmovcc), 0u);
}

TEST_CASE("x64 FP compare remat and self-NaN setnp/setp") {
    auto mod = parse_module(kModule);
    REQUIRE(mod != nullptr);

    auto remat = lower(*mod, "remat_fp_cmp", true);
    CHECK_EQ(count_op(*remat, LirOpcode::Setcc), 0u);
    CHECK_EQ(count_op(*remat, LirOpcode::Maxsd), 1u);
    CHECK_EQ(count_op(*remat, LirOpcode::Ucomisd), 1u);
    CHECK_EQ(count_op(*remat, LirOpcode::Cmovcc), 1u);

    for (const char* name : {"self_eq", "self_ne"}) {
        auto lir = lower(*mod, name, true);
        CHECK_EQ(count_op(*lir, LirOpcode::Setcc), 1u);
        CHECK_EQ(count_op(*lir, LirOpcode::And), 0u);
        CHECK_EQ(count_op(*lir, LirOpcode::And32), 0u);
        CHECK_EQ(count_op(*lir, LirOpcode::Or), 0u);
        CHECK_EQ(count_op(*lir, LirOpcode::Or32), 0u);
    }
}

TEST_CASE("x64 FP select, remat, self-NaN - JIT IEEE-754 edge cases (-0.0/+0.0, NaNs, payloads)") {
    JitExecutionEngine jit;
    auto mod = parse_module(kModule);
    REQUIRE(mod != nullptr);
    REQUIRE(jit.compile_and_load(*mod));

    auto min_slt64 = jit.get_function_ptr<double (*)(double, double)>("min_slt64");
    auto min_sgt64 = jit.get_function_ptr<double (*)(double, double)>("min_sgt64");
    auto max_sgt64 = jit.get_function_ptr<double (*)(double, double)>("max_sgt64");
    auto max_slt64 = jit.get_function_ptr<double (*)(double, double)>("max_slt64");
    auto min_slt32 = jit.get_function_ptr<float (*)(float, float)>("min_slt32");
    auto max_sgt32 = jit.get_function_ptr<float (*)(float, float)>("max_sgt32");
    auto sle_min64 = jit.get_function_ptr<double (*)(double, double)>("sle_min64");
    auto sge_max64 = jit.get_function_ptr<double (*)(double, double)>("sge_max64");
    auto eq_sel64 = jit.get_function_ptr<double (*)(double, double, double, double)>("eq_sel64");
    auto ne_sel64 = jit.get_function_ptr<double (*)(double, double, double, double)>("ne_sel64");
    auto slt_sel32 = jit.get_function_ptr<float (*)(float, float, float, float)>("slt_sel32");
    auto remat_fp = jit.get_function_ptr<double (*)(double, double, int32_t*)>("remat_fp_cmp");
    auto self_eq = jit.get_function_ptr<int32_t (*)(double)>("self_eq");
    auto self_ne = jit.get_function_ptr<int32_t (*)(double)>("self_ne");
    REQUIRE(min_slt64 && min_sgt64 && max_sgt64 && max_slt64 && min_slt32 && max_sgt32);
    REQUIRE(sle_min64 && sge_max64 && eq_sel64 && ne_sel64 && slt_sel32 && remat_fp && self_eq && self_ne);

    const double qnan1 = std::bit_cast<double>(uint64_t{0x7ff8000000000123ull});
    const double qnan2 = std::bit_cast<double>(uint64_t{0xfff8000000000456ull});
    const double inf = std::numeric_limits<double>::infinity();
    const double vals[] = {-inf, -3.5, -0.0, 0.0, 1.5, inf, qnan1, qnan2};
    for (double a : vals) {
        for (double b : vals) {
            CHECK_EQ(std::bit_cast<uint64_t>(min_slt64(a, b)), std::bit_cast<uint64_t>(a < b ? a : b));
            CHECK_EQ(std::bit_cast<uint64_t>(min_sgt64(a, b)), std::bit_cast<uint64_t>(a > b ? b : a));
            CHECK_EQ(std::bit_cast<uint64_t>(max_sgt64(a, b)), std::bit_cast<uint64_t>(a > b ? a : b));
            CHECK_EQ(std::bit_cast<uint64_t>(max_slt64(a, b)), std::bit_cast<uint64_t>(a < b ? b : a));
            CHECK_EQ(std::bit_cast<uint64_t>(sle_min64(a, b)), std::bit_cast<uint64_t>(a <= b ? a : b));
            CHECK_EQ(std::bit_cast<uint64_t>(sge_max64(a, b)), std::bit_cast<uint64_t>(a >= b ? a : b));
            CHECK_EQ(std::bit_cast<uint64_t>(eq_sel64(a, b, 11.0, 22.0)),
                     std::bit_cast<uint64_t>(a == b ? 11.0 : 22.0));
            CHECK_EQ(std::bit_cast<uint64_t>(ne_sel64(a, b, 11.0, 22.0)),
                     std::bit_cast<uint64_t>(a != b ? 11.0 : 22.0));

            int32_t out_i = 0;
            double out_d = remat_fp(a, b, &out_i);
            CHECK_EQ(out_i, a > b ? 10 : 20);
            CHECK_EQ(std::bit_cast<uint64_t>(out_d), std::bit_cast<uint64_t>(a > b ? a : b));
        }
        CHECK_EQ(self_eq(a), std::isnan(a) ? 0 : 1);
        CHECK_EQ(self_ne(a), std::isnan(a) ? 1 : 0);
    }

    const float qnan32 = std::bit_cast<float>(uint32_t{0x7fc00123u});
    const float f32s[] = {-2.5f, -0.0f, 0.0f, 3.25f, qnan32};
    for (float a : f32s) {
        for (float b : f32s) {
            CHECK_EQ(std::bit_cast<uint32_t>(min_slt32(a, b)), std::bit_cast<uint32_t>(a < b ? a : b));
            CHECK_EQ(std::bit_cast<uint32_t>(max_sgt32(a, b)), std::bit_cast<uint32_t>(a > b ? a : b));
            CHECK_EQ(std::bit_cast<uint32_t>(slt_sel32(a, b, -5.0f, 7.0f)),
                     std::bit_cast<uint32_t>(a < b ? -5.0f : 7.0f));
        }
    }
}

TEST_CASE("Peephole - Redundant compare elimination across flag-preserving ops") {
    const LirOperand guard_mem = LirOperand::mem(PReg::gpr(GPR::R13), -0x78, 8);
    // Positive: cmp r, [r13 - 0x78]; mov r2, r; cmovcc r2, r13; mov r3, [r2 + 0x18]; cmp r, [r13 - 0x78]; jcc
    {
        LirFunction fn;
        LirBlock* bb = fn.create_block("entry");

        auto cmp1 = std::make_unique<LirInst>(LirOpcode::Cmp);
        cmp1->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        cmp1->add_use(guard_mem);
        bb->append_inst(std::move(cmp1));

        auto mov_r2 = std::make_unique<LirInst>(LirOpcode::Mov);
        mov_r2->add_def(LirOperand::preg_gpr(GPR::RCX, 8));
        mov_r2->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        bb->append_inst(std::move(mov_r2));

        auto cmov = std::make_unique<LirInst>(LirOpcode::Cmovcc);
        cmov->condition = Condition::AE;
        cmov->add_def(LirOperand::preg_gpr(GPR::RCX, 8));
        cmov->add_use(LirOperand::preg_gpr(GPR::RCX, 8));
        cmov->add_use(LirOperand::preg_gpr(GPR::R13, 8));
        bb->append_inst(std::move(cmov));

        auto load_f = std::make_unique<LirInst>(LirOpcode::Mov);
        load_f->add_def(LirOperand::preg_gpr(GPR::RDX, 8));
        load_f->add_use(LirOperand::mem(PReg::gpr(GPR::RCX), 0x18, 8));
        bb->append_inst(std::move(load_f));

        auto cmp2 = std::make_unique<LirInst>(LirOpcode::Cmp);
        cmp2->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        cmp2->add_use(guard_mem);
        bb->append_inst(std::move(cmp2));

        auto jcc = std::make_unique<LirInst>(LirOpcode::Jcc);
        jcc->condition = Condition::AE;
        jcc->add_use(LirOperand::label(0));
        bb->append_inst(std::move(jcc));

        run_lir_peephole_optimizations(fn);
        CHECK_EQ(count_op(fn, LirOpcode::Cmp), 1u);
    }

    // Negative cases: intervening register def, intervening memory write, intervening flag-writing Add.
    for (int kind = 0; kind < 3; ++kind) {
        LirFunction fn;
        LirBlock* bb = fn.create_block("entry");

        auto cmp1 = std::make_unique<LirInst>(LirOpcode::Cmp);
        cmp1->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        cmp1->add_use(guard_mem);
        bb->append_inst(std::move(cmp1));

        if (kind == 0) {
            auto def_rax = std::make_unique<LirInst>(LirOpcode::Lea);
            def_rax->add_def(LirOperand::preg_gpr(GPR::RAX, 8));
            def_rax->add_use(LirOperand::mem(PReg::gpr(GPR::RBX), 8, 8));
            bb->append_inst(std::move(def_rax));
        } else if (kind == 1) {
            auto st = std::make_unique<LirInst>(LirOpcode::Mov);
            st->add_def(LirOperand::mem(PReg::gpr(GPR::RCX), 16, 8));
            st->add_use(LirOperand::preg_gpr(GPR::RDX, 8));
            bb->append_inst(std::move(st));
        } else {
            auto add = std::make_unique<LirInst>(LirOpcode::Add);
            add->add_def(LirOperand::preg_gpr(GPR::RBX, 8));
            add->add_use(LirOperand::preg_gpr(GPR::RBX, 8));
            add->add_use(LirOperand::imm(1, 8));
            bb->append_inst(std::move(add));
        }

        auto cmp2 = std::make_unique<LirInst>(LirOpcode::Cmp);
        cmp2->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        cmp2->add_use(guard_mem);
        bb->append_inst(std::move(cmp2));

        auto jcc = std::make_unique<LirInst>(LirOpcode::Jcc);
        jcc->condition = Condition::AE;
        jcc->add_use(LirOperand::label(0));
        bb->append_inst(std::move(jcc));

        run_lir_peephole_optimizations(fn);
        CHECK_EQ(count_op(fn, LirOpcode::Cmp), 2u);
    }
}

TEST_CASE("x64_lower_select_int64_min_equality_f64") {
    Module mod("sel_i64min");
    const Type params[2] = {Type::f64(), Type::f64()};
    Function* fn = mod.create_function("sel_neg_zero", Type::i64(), Span<const Type>(params, 2));
    Builder b(*fn);
    BasicBlock* entry = b.append_block("entry");
    Value* x = b.add_block_param(entry, Type::f64());
    Value* y = b.add_block_param(entry, Type::f64());
    b.position_at_end(entry);
    Value* is_neg_zero = b.build_eq(b.build_bitcast_i64_f64(x), b.build_iconst_i64(std::numeric_limits<int64_t>::min()));
    Value* chosen = b.build_select(is_neg_zero, x, y);
    b.build_ret(b.build_bitcast_i64_f64(chosen));

#if defined(__x86_64__) || defined(_M_X64)
    JitExecutionEngine jit(Target::host());
    REQUIRE(jit.compile_and_load(mod));
    using Fn = uint64_t (*)(double, double);
    auto f = reinterpret_cast<Fn>(jit.get_symbol_address("sel_neg_zero"));
    REQUIRE(f != nullptr);
    const double neg_zero = std::bit_cast<double>(uint64_t{1} << 63);
    const double pos_zero = 0.0;
    CHECK_EQ(f(neg_zero, pos_zero), uint64_t{1} << 63);
    CHECK_EQ(f(pos_zero, neg_zero), uint64_t{1} << 63);
    CHECK_EQ(f(pos_zero, 3.5), std::bit_cast<uint64_t>(3.5));
    CHECK_EQ(f(-1.5, 2.5), std::bit_cast<uint64_t>(2.5));
#endif
}

TEST_CASE("Peephole - Swapped Ucomisd elimination across trailing jp and je with IEEE-754 JIT check") {
    // Positive: ucomisd xmm0, xmm1; jp b1; je b2 | b1: ucomisd xmm1, xmm0; cmova ... | b2: mov eax, 0; ret
    {
        LirFunction fn;
        LirBlock* b0 = fn.create_block("b0");
        LirBlock* b1 = fn.create_block("b1");
        LirBlock* b2 = fn.create_block("b2");

        auto c1 = std::make_unique<LirInst>(LirOpcode::Ucomisd);
        c1->add_use(LirOperand::preg_xmm(XMM::XMM0, 8));
        c1->add_use(LirOperand::preg_xmm(XMM::XMM1, 8));
        b0->append_inst(std::move(c1));

        auto jp = std::make_unique<LirInst>(LirOpcode::Jcc);
        jp->condition = Condition::P;
        jp->add_use(LirOperand::label(b1->id));
        b0->append_inst(std::move(jp));

        auto je = std::make_unique<LirInst>(LirOpcode::Jcc);
        je->condition = Condition::E;
        je->add_use(LirOperand::label(b2->id));
        b0->append_inst(std::move(je));

        auto c2 = std::make_unique<LirInst>(LirOpcode::Ucomisd);
        c2->add_use(LirOperand::preg_xmm(XMM::XMM1, 8));
        c2->add_use(LirOperand::preg_xmm(XMM::XMM0, 8));
        b1->append_inst(std::move(c2));

        auto cmov = std::make_unique<LirInst>(LirOpcode::Cmovcc);
        cmov->condition = Condition::A;
        cmov->add_def(LirOperand::preg_gpr(GPR::RAX, 8));
        cmov->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        cmov->add_use(LirOperand::preg_gpr(GPR::RCX, 8));
        b1->append_inst(std::move(cmov));

        auto ret1 = std::make_unique<LirInst>(LirOpcode::Ret);
        ret1->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        b1->append_inst(std::move(ret1));

        auto ret2 = std::make_unique<LirInst>(LirOpcode::Ret);
        ret2->add_use(LirOperand::preg_gpr(GPR::RDX, 8));
        b2->append_inst(std::move(ret2));

        run_lir_peephole_optimizations(fn);
        CHECK_EQ(count_op(fn, LirOpcode::Ucomisd), 1u);
        CHECK(b0->instructions[0]->uses[0].preg_val.as_xmm() == XMM::XMM1);
        CHECK(b0->instructions[0]->uses[1].preg_val.as_xmm() == XMM::XMM0);
    }

    // Negative: taken target b2 reads flags (cmova) -> must NOT swap ucomisd.
    {
        LirFunction fn;
        LirBlock* b0 = fn.create_block("b0");
        LirBlock* b1 = fn.create_block("b1");
        LirBlock* b2 = fn.create_block("b2");

        auto c1 = std::make_unique<LirInst>(LirOpcode::Ucomisd);
        c1->add_use(LirOperand::preg_xmm(XMM::XMM0, 8));
        c1->add_use(LirOperand::preg_xmm(XMM::XMM1, 8));
        b0->append_inst(std::move(c1));

        auto je = std::make_unique<LirInst>(LirOpcode::Jcc);
        je->condition = Condition::E;
        je->add_use(LirOperand::label(b2->id));
        b0->append_inst(std::move(je));

        auto c2 = std::make_unique<LirInst>(LirOpcode::Ucomisd);
        c2->add_use(LirOperand::preg_xmm(XMM::XMM1, 8));
        c2->add_use(LirOperand::preg_xmm(XMM::XMM0, 8));
        b1->append_inst(std::move(c2));

        auto ret1 = std::make_unique<LirInst>(LirOpcode::Ret);
        ret1->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        b1->append_inst(std::move(ret1));

        auto bad_cmov = std::make_unique<LirInst>(LirOpcode::Cmovcc);
        bad_cmov->condition = Condition::A;
        bad_cmov->add_def(LirOperand::preg_gpr(GPR::RAX, 8));
        bad_cmov->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        bad_cmov->add_use(LirOperand::preg_gpr(GPR::RCX, 8));
        b2->append_inst(std::move(bad_cmov));

        auto ret2 = std::make_unique<LirInst>(LirOpcode::Ret);
        ret2->add_use(LirOperand::preg_gpr(GPR::RAX, 8));
        b2->append_inst(std::move(ret2));

        run_lir_peephole_optimizations(fn);
        CHECK_EQ(count_op(fn, LirOpcode::Ucomisd), 2u);
    }

#if defined(__x86_64__) || defined(_M_X64)
    // End-to-end BST compare pattern: if (a == b) return 0; return (a < b) ? -1 : 1;
    const char* kBstCmp = R"(module @bst_cmp
func @cmp3(%a: f64, %b: f64) -> i32 {
entry:
  %eq = eq.f64 %a, %b
  br_if %eq, equal, neq
equal:
  %z = iconst.i32 0
  ret %z
neq:
  %lt = slt.f64 %a, %b
  %m1 = iconst.i32 -1
  %p1 = iconst.i32 1
  %r = select.i32 %lt, %m1, %p1
  ret %r
}
)";
    auto mod = parse_module(kBstCmp);
    REQUIRE(mod != nullptr);
    JitExecutionEngine jit(Target::host());
    REQUIRE(jit.compile_and_load(*mod));
    auto cmp3 = jit.get_function_ptr<int32_t (*)(double, double)>("cmp3");
    REQUIRE(cmp3 != nullptr);

    const double qnan1 = std::bit_cast<double>(uint64_t{0x7ff8000000000123ull});
    const double qnan2 = std::bit_cast<double>(uint64_t{0xfff8000000000456ull});
    const double inf = std::numeric_limits<double>::infinity();
    const double vals[] = {-inf, -3.5, -0.0, 0.0, 1.5, inf, qnan1, qnan2};
    for (double a : vals) {
        for (double b : vals) {
            const int32_t want = (a == b) ? 0 : ((a < b) ? -1 : 1);
            CHECK_EQ(cmp3(a, b), want);
        }
    }
#endif
}
