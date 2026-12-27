// A frame in a hot loop runs the loop baseline-compiled while the optimized
// code is being made, and moves into that when it is done. The optimizer was
// waited for in the interpreter before, up to a second for a large function.
#include "test_framework.hpp"
#include <brass/brass.hpp>
#include <brass/runtime/compile_pool.hpp>
#include <brass/runtime/multi_tier_pipeline.hpp>
#include <brass/runtime/osr_coordinator.hpp>
#include <brass/vm/fast_interpreter.hpp>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <thread>

using namespace brass;
using namespace brass::runtime;

#if defined(__x86_64__) || defined(_M_X64) || defined(__aarch64__) || defined(_M_ARM64)

namespace {

// @ob_step(%x, %k) = %x * 3 + %k
// @ob_nest(%n, %m): for i < n { for j < m: acc += @ob_step(j, k), k (an i32)
//   counts up }; %half (an f64) grows by 0.5 a round; ret acc + k + int(half)
void build_program(Module& mod) {
    Function* step = mod.create_function("ob_step", Type::i64(), {Type::i64(), Type::i32()});
    {
        Builder b(*step);
        b.position_at_end(b.append_block("entry"));
        Value* x = b.add_param(Type::i64());
        Value* k = b.add_param(Type::i32());
        b.build_ret(b.build_add(b.build_mul(x, b.build_iconst_i64(3)), b.build_sext_i64(k)));
    }
    Function* nest = mod.create_function("ob_nest", Type::i64(), {Type::i64(), Type::i64()});
    Builder b(*nest);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* outer = b.append_block("outer");
    BasicBlock* inner = b.append_block("inner");
    BasicBlock* latch = b.append_block("latch");
    BasicBlock* done = b.append_block("done");
    b.position_at_end(entry);
    Value* n = b.add_param(Type::i64());
    Value* m = b.add_param(Type::i64());
    Value* zero = b.build_iconst_i64(0);
    b.build_br(outer, {zero, zero, b.build_iconst_i32(0), b.build_fconst_f64(0.0)});

    b.position_at_end(outer);
    Value* i = b.add_block_param(outer, Type::i64());
    Value* acc = b.add_block_param(outer, Type::i64());
    Value* k = b.add_block_param(outer, Type::i32());
    Value* half = b.add_block_param(outer, Type::f64());
    b.build_br(inner, {b.build_iconst_i64(0), acc, k});

    b.position_at_end(inner);
    Value* j = b.add_block_param(inner, Type::i64());
    Value* iacc = b.add_block_param(inner, Type::i64());
    Value* ik = b.add_block_param(inner, Type::i32());
    Value* acc2 = b.build_add(iacc, b.build_call("ob_step", Type::i64(), {j, ik}));
    Value* k2 = b.build_add(ik, b.build_iconst_i32(1));
    Value* j2 = b.build_add(j, b.build_iconst_i64(1));
    b.build_br_if(b.build_slt(j2, m), inner, {j2, acc2, k2}, latch, {acc2, k2});

    b.position_at_end(latch);
    Value* lacc = b.add_block_param(latch, Type::i64());
    Value* lk = b.add_block_param(latch, Type::i32());
    Value* half2 = b.build_fadd(half, b.build_fconst_f64(0.5));
    Value* i2 = b.build_add(i, b.build_iconst_i64(1));
    b.build_br_if(b.build_slt(i2, n), outer, {i2, lacc, lk, half2}, done, {lacc, lk, half2});

    b.position_at_end(done);
    Value* racc = b.add_block_param(done, Type::i64());
    Value* rk = b.add_block_param(done, Type::i32());
    Value* rhalf = b.add_block_param(done, Type::f64());
    b.build_ret(b.build_add(b.build_add(racc, b.build_sext_i64(rk)), b.build_fptosi_i64(rhalf)));
}

int64_t expected(int64_t n, int64_t m) {
    int64_t acc = 0;
    int32_t k = 0;
    double half = 0;
    for (int64_t i = 0; i < n; ++i, half += 0.5)
        for (int64_t j = 0; j < m; ++j, ++k) acc += j * 3 + k;
    return acc + k + static_cast<int64_t>(half);
}

struct Program {
    Module mod{"osr_bridge"};
    FunctionDispatchTable prog;
    FastInterpreter interp;

    Program() {
        build_program(mod);
        TieringConfig cfg;
        cfg.invocation_tier1_threshold = 1000000;
        cfg.invocation_tier2_threshold = 1000000;
        cfg.enable_background_compile = false;
        cfg.set_use_fast_interpreter(true);
        prog.pipeline().initialize(cfg);
        prog.osr().set_enabled(true);
        prog.osr().set_threshold(100);
        interp.set_dispatch_table(&prog);
        interp.set_module(&mod);
    }
    int64_t run(int64_t n, int64_t m) {
        return interp.run(*mod.get_function("ob_nest"), {RuntimeValue::from_i64(n), RuntimeValue::from_i64(m)}).as_i64();
    }
};

template <typename Pred>
bool wait_for(Pred pred) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (!pred()) {
        if (std::chrono::steady_clock::now() > until) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

} // namespace

TEST_CASE("OSR bridge - a loop runs in baseline code until its optimized code is made, then in that") {
    if (CompilePool::default_thread_count() < 2) return;  // the optimizer below holds a worker
    Program p;
    // The optimizer takes as long as it takes the frame to come to a bridge.
    std::atomic<bool> waited{true};
    p.prog.pipeline().set_tier2_front_pass([&](Module&) {
        if (!wait_for([&] { return p.prog.osr().total_osr_bridges() > 0; })) waited = false;
    });
    constexpr int64_t kN = 40000;
    constexpr int64_t kM = 300;
    CHECK_EQ(p.run(kN, kM), expected(kN, kM));
    CompilePool::shared().wait_owner(&p.prog.osr());
    CHECK(waited.load());
    CHECK(p.prog.osr().total_osr_bridges() > 0);
    // Out of the bridge again, and into the optimized code, in that one call.
    CHECK(p.prog.osr().total_osr_migrations() > 0);
    CHECK_EQ(p.run(1000, 7), expected(1000, 7));
}

TEST_CASE("OSR bridge - a loop whose optimized code cannot be made stays in baseline code") {
    Program p;
    p.prog.pipeline().set_tier2_front_pass([](Module&) { throw std::runtime_error("not to be had"); });
    constexpr int64_t kN = 40000;
    constexpr int64_t kM = 300;
    CHECK_EQ(p.run(kN, kM), expected(kN, kM));
    CompilePool::shared().wait_owner(&p.prog.osr());
    CHECK_EQ(p.run(kN, kM), expected(kN, kM));
    CHECK_EQ(p.prog.osr().total_osr_migrations(), 0u);
    CHECK(p.prog.osr().total_osr_bridges() > 0);
}

TEST_CASE("OSR bridge - not entered where another loop of the nest has its optimized code") {
    Program p;
    // The inner loop's entry, the first asked for, is made; the outer one's is not.
    std::atomic<int> asked{0};
    p.prog.pipeline().set_tier2_front_pass([&](Module&) {
        if (asked++ > 0) throw std::runtime_error("not to be had");
    });
    CHECK_EQ(p.run(1000, 300), expected(1000, 300));
    CompilePool::shared().wait_owner(&p.prog.osr());
    // With one round of the inner loop a time, every backedge is the outer
    // one's: that asks for its own entry, which fails, and for its bridge.
    for (int i = 0; i < 2; ++i) {
        CHECK_EQ(p.run(20000, 1), expected(20000, 1));
        CompilePool::shared().wait_owner(&p.prog.osr());
    }
    CHECK(asked.load() > 1);
    p.prog.osr().reset_stats();
    CHECK_EQ(p.run(20000, 1), expected(20000, 1));
    CHECK_EQ(p.prog.osr().total_osr_bridges(), 0u);
    CHECK_EQ(p.run(1000, 300), expected(1000, 300));
    CHECK(p.prog.osr().total_osr_migrations() > 0);
    CHECK_EQ(p.prog.osr().total_osr_bridges(), 0u);
}

#endif
