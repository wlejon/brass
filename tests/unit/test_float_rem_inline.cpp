#include "test_framework.hpp"
#include <brass/brass.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/float_rem_inline.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/verify/bv_solver.hpp>
#include <brass/codegen/jit_exec.hpp>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>

using namespace brass;
using namespace brass::test;

namespace {

int host_calls = 0;
double host_fmod(double a, double b) {
    ++host_calls;
    return std::fmod(a, b);
}

uint64_t bits(double d) {
    uint64_t u;
    std::memcpy(&u, &d, sizeof u);
    return u;
}

// fmod's answer, bit for bit: the integer path must give -0 where fmod
// does, and a NaN only where fmod does (any NaN, which the bits would not
// compare equal).
bool same(double got, double want) {
    if (std::isnan(want)) return std::isnan(got);
    return bits(got) == bits(want);
}

// f(a, b) = frem(a, b) and g(a) = frem(a, `divisor`), expanded.
Module* build(Module& mod, double divisor) {
    mod.add_symbol_role("host_fmod", SymbolRole::FloatRem);
    Builder b(mod);
    Function* f = mod.create_function("f", Type::f64(), {Type::f64(), Type::f64()});
    b.set_function(f);
    BasicBlock* e = b.append_block("entry");
    Value* x = b.add_block_param(e, Type::f64());
    Value* y = b.add_block_param(e, Type::f64());
    b.build_ret(b.build_call("host_fmod", Type::f64(), {x, y}));
    f->rebuild_cfg_predecessors();

    Function* g = mod.create_function("g", Type::f64(), {Type::f64()});
    b.set_function(g);
    BasicBlock* ge = b.append_block("entry");
    Value* gx = b.add_block_param(ge, Type::f64());
    b.build_ret(b.build_call("host_fmod", Type::f64(), {gx, b.build_fconst_f64(divisor)}));
    g->rebuild_cfg_predecessors();
    return &mod;
}

} // namespace

TEST_CASE("Float rem inline - integer operands take the integer path, fmod's bits everywhere") {
    Module mod("frem_inline");
    build(mod, 10.0);
    CHECK_EQ(inline_float_rem(*mod.get_function("f")), 1u);
    CHECK_EQ(inline_float_rem(*mod.get_function("g")), 1u);
    DiagnosticReporter diag;
    REQUIRE(verify_function(*mod.get_function("f"), &diag));
    REQUIRE(verify_function(*mod.get_function("g"), &diag));

    codegen::JitExecutionEngine jit(Target::host());
    jit.register_external_symbol("host_fmod", reinterpret_cast<void*>(&host_fmod));
    REQUIRE(jit.compile_and_load(mod));
    auto f = jit.get_function_ptr<double (*)(double, double)>("f");
    auto g = jit.get_function_ptr<double (*)(double)>("g");
    REQUIRE(f != nullptr);
    REQUIRE(g != nullptr);

    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double big = 9223372036854775808.0;  // 2^63
    const double vals[] = {0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 7.0, -7.0, 10.0, -10.0,
                           2147483647.0, -2147483648.0, 2147483648.0, 9007199254740992.0, 1e18, -1e18,
                           big, -big, 1e300, 0.5, -2.5, 5e-324, inf, -inf, nan};
    int mismatches = 0;
    auto expect = [&](double got, double a, double d) {
        if (same(got, std::fmod(a, d))) return;
        ++mismatches;
        std::printf("frem mismatch: %.17g %% %.17g = %.17g, fmod %.17g\n", a, d, got, std::fmod(a, d));
    };
    for (double a : vals) {
        for (double d : vals) expect(f(a, d), a, d);
        expect(g(a), a, 10.0);
    }
    // About the divisor's multiples, where the way without a division ends.
    for (double d : {1.0, 3.0, 512.0, 513.0, 4503599627370497.0, 0x1p60, 0x1p61, 0x1p61 + 1024.0, 0x1p62}) {
        const double step = std::nextafter(4.0 * d, inf) - 4.0 * d > 1.0 ? std::nextafter(4.0 * d, inf) - 4.0 * d : 1.0;
        for (double m : {-2.0, -1.0, 0.0, 1.0, 2.0, 3.0}) {
            for (double e : {-step, 0.0, step}) {
                expect(f(m * d + e, d), m * d + e, d);
                expect(f(m * d + e, -d), m * d + e, -d);
            }
        }
    }
    CHECK_EQ(mismatches, 0);

    // Integer pairs never reach the helper; -0, a 0 or -1 divisor, a
    // fraction and an operand past 2^63 do.
    host_calls = 0;
    CHECK_EQ(f(-7.0, 3.0), -1.0);
    CHECK_EQ(bits(f(-6.0, 3.0)), bits(-0.0));
    CHECK_EQ(f(-big, 10.0), -8.0);
    CHECK_EQ(g(123456789.0), 9.0);
    CHECK_EQ(host_calls, 0);
    f(-0.0, 3.0);
    f(5.0, 0.0);
    f(5.0, -1.0);
    f(5.5, 2.0);
    f(big, 10.0);
    CHECK_EQ(host_calls, 5);
}

TEST_CASE("Float rem inline - a guard certificate whose witness follows the call moves to the tail block") {
    Module mod("frem_cert");
    mod.add_symbol_role("host_fmod", SymbolRole::FloatRem);
    Builder b(mod);
    Function* f = mod.create_function("f", Type::f64(), {Type::f64(), Type::f64()});
    b.set_function(f);
    BasicBlock* e = b.append_block("entry");
    Value* x = b.add_block_param(e, Type::f64());
    Value* y = b.add_block_param(e, Type::f64());
    Value* r = b.build_call("host_fmod", Type::f64(), {x, y});
    Value* cond = b.build_eq(b.build_bitcast_i64_f64(r), b.build_bitcast_i64_f64(r));
    b.build_guard(cond, "deopt");
    b.build_ret(r);
    f->rebuild_cfg_predecessors();

    // A second guard on `cond` was eliminated after the first, in the entry.
    GuardElimCert cert;
    cert.eliminated_resume_id = 5;
    cert.block_id = e->id();
    cert.reason = GuardElimCert::Reason::DominatedSameCond;
    cert.witness_inst_or_val_id = cond->id();
    f->add_guard_elim_cert(cert);

    DiagnosticReporter before;
    CHECK(verify_function(*f, &before));
    CHECK_EQ(inline_float_rem(*f), 1u);
    DiagnosticReporter after;
    CHECK(verify_function(*f, &after));
    CHECK(f->guard_elim_certs().front().block_id != e->id());
}

TEST_CASE("Float rem inline - a constant divisor the integer path never takes keeps the call") {
    for (double d : {0.0, -0.0, -1.0, 2.5}) {
        Module mod("frem_const");
        build(mod, d);
        CHECK_EQ(inline_float_rem(*mod.get_function("g")), 0u);
    }
}

TEST_CASE("Float rem inline - a constant dividend: integral ones take the path, the rest keep the call") {
    const double big = 9223372036854775808.0;  // 2^63
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double dividends[] = {-0.0, 7.0, -7.0, -big, 0.5, nan, big};
    const size_t expanded[] = {1, 1, 1, 1, 0, 0, 0};
    const double divisors[] = {3.0, -3.0, 1.0, 0.0, -0.0, -1.0, 2.5, 10.0, big, -big, nan};
    int mismatches = 0;
    for (size_t k = 0; k < sizeof dividends / sizeof dividends[0]; ++k) {
        Module mod("frem_const_dividend");
        mod.add_symbol_role("host_fmod", SymbolRole::FloatRem);
        Builder b(mod);
        Function* h = mod.create_function("h", Type::f64(), {Type::f64()});
        b.set_function(h);
        BasicBlock* e = b.append_block("entry");
        Value* d = b.add_block_param(e, Type::f64());
        b.build_ret(b.build_call("host_fmod", Type::f64(), {b.build_fconst_f64(dividends[k]), d}));
        h->rebuild_cfg_predecessors();
        CHECK_EQ(inline_float_rem(*h), expanded[k]);
        DiagnosticReporter diag;
        REQUIRE(verify_function(*h, &diag));
        codegen::JitExecutionEngine jit(Target::host());
        jit.register_external_symbol("host_fmod", reinterpret_cast<void*>(&host_fmod));
        REQUIRE(jit.compile_and_load(mod));
        auto fn = jit.get_function_ptr<double (*)(double)>("h");
        REQUIRE(fn != nullptr);
        for (double dv : divisors) {
            const double got = fn(dv);
            if (same(got, std::fmod(dividends[k], dv))) continue;
            ++mismatches;
            std::printf("frem mismatch: %.17g %% %.17g = %.17g\n", dividends[k], dv, got);
        }
    }
    CHECK_EQ(mismatches, 0);
}

TEST_CASE("Float rem inline - hoists loop-invariant divisor check once into preheader") {
    Module mod("frem_hoist");
    mod.add_symbol_role("host_fmod", SymbolRole::FloatRem);
    Builder b(mod);
    Function* fn = mod.create_function("loop_rem", Type::f64(), {Type::i64(), Type::f64()});
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    Value* n = b.add_block_param(entry, Type::i64());
    Value* d = b.add_block_param(entry, Type::f64());
    BasicBlock* header = b.append_block("header");
    Value* i = b.add_block_param(header, Type::i64());
    Value* acc = b.add_block_param(header, Type::f64());
    BasicBlock* body = b.append_block("body");
    BasicBlock* done = b.append_block("done");

    b.position_at_end(entry);
    b.build_br(header, {b.build_iconst_i64(0), b.build_fconst_f64(0.0)});

    b.position_at_end(header);
    b.build_br_if(b.build_slt(i, n), body, {}, done, {});

    b.position_at_end(body);
    Value* fi = b.build_sitofp_f64_i64(i);
    Value* r1 = b.build_call("host_fmod", Type::f64(), {fi, d});
    Value* r2 = b.build_call("host_fmod", Type::f64(), {b.build_fadd(fi, b.build_fconst_f64(1.0)), d});
    Value* next_acc = b.build_fadd(acc, b.build_fadd(r1, r2));
    Value* next_i = b.build_add(i, b.build_iconst_i64(1));
    b.build_br(header, {next_i, next_acc});

    b.position_at_end(done);
    b.build_ret(acc);
    fn->rebuild_cfg_predecessors();

    CHECK_EQ(inline_float_rem(*fn), 2u);
    DiagnosticReporter diag;
    REQUIRE(verify_function(*fn, &diag));

    // Entry (loop preheader) should hold exactly one hoisted fptosi_i64 and one ugt for `d`.
    size_t preheader_fptosi = 0, preheader_ugt = 0, body_ugt = 0;
    for (const Instruction* inst : *entry) {
        if (inst->opcode() == Opcode::fptosi_i64) ++preheader_fptosi;
        if (inst->opcode() == Opcode::ugt) ++preheader_ugt;
    }
    for (const BasicBlock* blk : fn->blocks()) {
        if (blk == entry) continue;
        for (const Instruction* inst : *blk) {
            if (inst->opcode() == Opcode::ugt) ++body_ugt;
        }
    }
    CHECK_EQ(preheader_fptosi, 1u);
    CHECK_EQ(preheader_ugt, 1u);
    CHECK_EQ(body_ugt, 0u);

    codegen::JitExecutionEngine jit(Target::host());
    jit.register_external_symbol("host_fmod", reinterpret_cast<void*>(&host_fmod));
    REQUIRE(jit.compile_and_load(mod));
    auto loop_rem = jit.get_function_ptr<double (*)(int64_t, double)>("loop_rem");
    REQUIRE(loop_rem != nullptr);

    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (double dv : {7.0, -3.0, 1.0, 0.0, -1.0, 2.5, nan}) {
        double want = 0.0;
        for (int64_t k = 0; k < 20; ++k) {
            want += std::fmod(static_cast<double>(k), dv) + std::fmod(static_cast<double>(k + 1), dv);
        }
        CHECK(same(loop_rem(20, dv), want));
    }
}

TEST_CASE("Float rem inline - below twice the divisor the remainder is the dividend or one divisor less") {
    using namespace brass::verify;
    BVContext ctx;
    const BVNodeId a = ctx.make_var("a", 64), d = ctx.make_var("d", 64);
    const auto k = [&](uint64_t v) { return ctx.make_const(v, 64); };
    const auto two = [&](BVOp op, BVNodeId x, BVNodeId y) { return ctx.make_binary(op, x, y, 64); };
    const auto is = [&](BVOp op, BVNodeId x, BVNodeId y) { return ctx.make_binary(op, x, y, 1); };
    const auto also = [&](BVNodeId x, BVNodeId y) { return ctx.make_binary(BVOp::And, x, y, 1); };
    // The test the pass emits, with the bound on the divisor and without.
    const BVNodeId near = is(BVOp::Ult, a, two(BVOp::Shl, d, k(1)));
    const BVNodeId small = is(BVOp::Ult, two(BVOp::Sub, d, k(1)), k(uint64_t{1} << 61));
    const BVNodeId rem = ctx.make_ite(is(BVOp::Uge, a, d), two(BVOp::Sub, a, d), a);
    // a = q*d + rem with q 0 or 1 by its making; it is the signed remainder
    // when a is no negative number and 0 <= rem < d.
    const auto wrong = [&](BVNodeId when) {
        const BVNodeId fits = also(also(is(BVOp::Sge, a, k(0)), is(BVOp::Sgt, d, k(0))),
                                   also(is(BVOp::Sge, rem, k(0)), is(BVOp::Slt, rem, d)));
        return also(when, ctx.make_unary(BVOp::Not, fits, 1));
    };
    CHECK_EQ(solve_nonzero(ctx, wrong(also(small, near)), 200000).status, SolveOutcome::Unsat);
    CHECK_EQ(solve_nonzero(ctx, wrong(near), 200000).status, SolveOutcome::Sat);
}
