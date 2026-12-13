// Soundness, cross-tier parity, optimizer barrier, AArch64 codegen, and
// 8-thread contention tests for sequentially-consistent MIR CPU atomics.

#include "test_framework.hpp"
#include <brass/brass.hpp>
#include <brass/codegen/baseline_jit.hpp>
#include <brass/codegen/jit_exec.hpp>
#include <brass/interpreter/interpreter.hpp>
#include <brass/mir/loop_opt.hpp>
#include <brass/mir/parser.hpp>
#include <brass/mir/pass_manager.hpp>
#include <brass/object/object_writer.hpp>
#include <brass/vm/fast_interpreter.hpp>
#include <atomic>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

using namespace brass;

namespace {

std::unique_ptr<Module> parse_ok(std::string_view src) {
    DiagnosticReporter diag;
    auto mod = parse_module(src, &diag);
    if (!mod) {
        for (const auto& d : diag.diagnostics()) {
            std::cerr << "parse error: " << d.message << "\n";
        }
    }
    REQUIRE(mod != nullptr);
    REQUIRE(verify_module(*mod, &diag));
    return mod;
}

const char* kAllAtomicsMir = R"(
func @test_i32(%p: ptr) -> i32 {
entry:
  %c10 = iconst.i32 10
  atomic_store.i32 %p, %c10
  %l0 = atomic_load.i32 %p
  %c5 = iconst.i32 5
  %a0 = atomic_add.i32 %p, %c5
  %c3 = iconst.i32 3
  %s0 = atomic_sub.i32 %p, %c3
  %mask_or = iconst.i32 16
  %o0 = atomic_or.i32 %p, %mask_or
  %mask_and = iconst.i32 27
  %n0 = atomic_and.i32 %p, %mask_and
  %mask_xor = iconst.i32 7
  %x0 = atomic_xor.i32 %p, %mask_xor
  %c99 = iconst.i32 99
  %e0 = atomic_xchg.i32 %p, %c99
  %bad_exp = iconst.i32 42
  %c77 = iconst.i32 77
  %cm0 = atomic_cmpxchg.i32 %p, %bad_exp, %c77
  %c123 = iconst.i32 123
  %cm1 = atomic_cmpxchg.i32 %p, %c99, %c123
  %l1 = atomic_load.i32 %p
  %t0 = add.i32 %l0, %a0
  %t1 = add.i32 %t0, %s0
  %t2 = add.i32 %t1, %o0
  %t3 = add.i32 %t2, %n0
  %t4 = add.i32 %t3, %x0
  %t5 = add.i32 %t4, %e0
  %t6 = add.i32 %t5, %cm0
  %t7 = add.i32 %t6, %cm1
  %t8 = add.i32 %t7, %l1
  cpu_pause
  ret %t8
}

func @test_i64(%p: ptr) -> i64 {
entry:
  %c10 = iconst.i64 10000000000
  atomic_store.i64 %p, %c10
  %l0 = atomic_load.i64 %p
  %c5 = iconst.i64 5000000000
  %a0 = atomic_add.i64 %p, %c5
  %c3 = iconst.i64 3000000000
  %s0 = atomic_sub.i64 %p, %c3
  %mo = iconst.i64 15
  %o0 = atomic_or.i64 %p, %mo
  %ma = iconst.i64 -2
  %n0 = atomic_and.i64 %p, %ma
  %mx = iconst.i64 255
  %x0 = atomic_xor.i64 %p, %mx
  %c99 = iconst.i64 99999999999
  %e0 = atomic_xchg.i64 %p, %c99
  %bad = iconst.i64 1
  %c77 = iconst.i64 77
  %cm0 = atomic_cmpxchg.i64 %p, %bad, %c77
  %c123 = iconst.i64 1234567890123
  %cm1 = atomic_cmpxchg.i64 %p, %c99, %c123
  %l1 = atomic_load.i64 %p
  %t0 = xor.i64 %l0, %a0
  %t1 = xor.i64 %t0, %s0
  %t2 = xor.i64 %t1, %o0
  %t3 = xor.i64 %t2, %n0
  %t4 = xor.i64 %t3, %x0
  %t5 = xor.i64 %t4, %e0
  %t6 = xor.i64 %t5, %cm0
  %t7 = xor.i64 %t6, %cm1
  %t8 = xor.i64 %t7, %l1
  ret %t8
}
)";

int32_t expected_i32_trace(int32_t& final_mem) {
    int32_t m = 10;
    int32_t l0 = m;                       // 10
    int32_t a0 = m; m += 5;               // a0=10, m=15
    int32_t s0 = m; m -= 3;               // s0=15, m=12
    int32_t o0 = m; m |= 16;              // o0=12, m=28
    int32_t n0 = m; m &= 27;              // n0=28, m=24
    int32_t x0 = m; m ^= 7;               // x0=24, m=31
    int32_t e0 = m; m = 99;               // e0=31, m=99
    int32_t cm0 = m;                      // fail: cm0=99, m=99
    int32_t cm1 = m; m = 123;             // hit:  cm1=99, m=123
    int32_t l1 = m;                       // 123
    final_mem = m;
    return l0 + a0 + s0 + o0 + n0 + x0 + e0 + cm0 + cm1 + l1;
}

int64_t expected_i64_trace(int64_t& final_mem) {
    int64_t m = 10000000000LL;
    int64_t l0 = m;
    int64_t a0 = m; m += 5000000000LL;
    int64_t s0 = m; m -= 3000000000LL;
    int64_t o0 = m; m |= 15LL;
    int64_t n0 = m; m &= -2LL;
    int64_t x0 = m; m ^= 255LL;
    int64_t e0 = m; m = 99999999999LL;
    int64_t cm0 = m;
    int64_t cm1 = m; m = 1234567890123LL;
    int64_t l1 = m;
    final_mem = m;
    return l0 ^ a0 ^ s0 ^ o0 ^ n0 ^ x0 ^ e0 ^ cm0 ^ cm1 ^ l1;
}

} // namespace

TEST_CASE("CPU Atomics - MIR roundtrip and all-tier parity (i32 and i64)") {
    auto mod = parse_ok(kAllAtomicsMir);
    // Print -> parse roundtrip
    const std::string printed = to_string(*mod);
    auto mod2 = parse_ok(printed);
    CHECK_EQ(to_string(*mod2), printed);

    int32_t exp_m32 = 0;
    const int32_t exp_r32 = expected_i32_trace(exp_m32);
    int64_t exp_m64 = 0;
    const int64_t exp_r64 = expected_i64_trace(exp_m64);

    // 1. Reference MIR Interpreter
    {
        Interpreter interp;
        alignas(8) int32_t cell32 = 0;
        alignas(8) int64_t cell64 = 0;
        auto r32 = interp.run(*mod2->get_function("test_i32"), {RuntimeValue::from_ptr(reinterpret_cast<uintptr_t>(&cell32))});
        auto r64 = interp.run(*mod2->get_function("test_i64"), {RuntimeValue::from_ptr(reinterpret_cast<uintptr_t>(&cell64))});
        CHECK_EQ(r32.as_i32(), exp_r32);
        CHECK_EQ(cell32, exp_m32);
        CHECK_EQ(r64.as_i64(), exp_r64);
        CHECK_EQ(cell64, exp_m64);
    }

    // 2. Tier-0 FastInterpreter
    {
        FastInterpreter fi;
        fi.set_module(mod2.get());
        alignas(8) int32_t cell32 = 0;
        alignas(8) int64_t cell64 = 0;
        auto r32 = fi.run("test_i32", {RuntimeValue::from_ptr(reinterpret_cast<uintptr_t>(&cell32))});
        auto r64 = fi.run("test_i64", {RuntimeValue::from_ptr(reinterpret_cast<uintptr_t>(&cell64))});
        CHECK_EQ(r32.as_i32(), exp_r32);
        CHECK_EQ(cell32, exp_m32);
        CHECK_EQ(r64.as_i64(), exp_r64);
        CHECK_EQ(cell64, exp_m64);
    }

    // 3. Tier-1 Baseline JIT
    {
        codegen::BaselineJitCompiler baseline;
        auto c32 = baseline.compile(*mod2->get_function("test_i32"), Target::host());
        auto c64 = baseline.compile(*mod2->get_function("test_i64"), Target::host());
        REQUIRE(c32.is_valid() && c64.is_valid());
        auto fn32 = c32.get_function_ptr<int32_t (*)(int32_t*)>();
        auto fn64 = c64.get_function_ptr<int64_t (*)(int64_t*)>();
        alignas(8) int32_t cell32 = 0;
        alignas(8) int64_t cell64 = 0;
        CHECK_EQ(fn32(&cell32), exp_r32);
        CHECK_EQ(cell32, exp_m32);
        CHECK_EQ(fn64(&cell64), exp_r64);
        CHECK_EQ(cell64, exp_m64);
    }

    // 4. Tier-2 Optimizing JIT (with full MIR optimization pipeline)
    {
        optimize_module(*mod2);
        DiagnosticReporter diag;
        REQUIRE(verify_module(*mod2, &diag));

        codegen::JitExecutionEngine jit(Target::host());
        REQUIRE(jit.compile_and_load(*mod2));
        auto fn32 = jit.get_function_ptr<int32_t (*)(int32_t*)>("test_i32");
        auto fn64 = jit.get_function_ptr<int64_t (*)(int64_t*)>("test_i64");
        REQUIRE(fn32 && fn64);
        alignas(8) int32_t cell32 = 0;
        alignas(8) int64_t cell64 = 0;
        CHECK_EQ(fn32(&cell32), exp_r32);
        CHECK_EQ(cell32, exp_m32);
        CHECK_EQ(fn64(&cell64), exp_r64);
        CHECK_EQ(cell64, exp_m64);
    }

    // 5. AArch64 cross-compile smoke test
    {
        auto mod_a64 = parse_ok(kAllAtomicsMir);
        auto obj = object::compile_module_to_object(*mod_a64, Target::aarch64_linux());
        CHECK(!obj.functions.empty());
    }
}

TEST_CASE("CPU Atomics - 8-thread contention stress and spin-wait optimizer barrier") {
    const char* mir = R"(
func @stress_worker(%sum32: ptr, %sum64: ptr, %xor32: ptr, %lock: ptr, %guarded: ptr, %iters: i32) -> void {
entry:
  %zero = iconst.i32 0
  %one = iconst.i32 1
  %one64 = iconst.i64 1
  %xmask = iconst.i32 -559038737
  br loop(%zero)

loop(%i: i32):
  %c = slt.i32 %i, %iters
  br_if %c, body, done

body:
  %u0 = atomic_add.i32 %sum32, %one
  %u1 = atomic_add.i64 %sum64, %one64
  %u2 = atomic_xor.i32 %xor32, %xmask
  br spin

spin:
  %prev = atomic_cmpxchg.i32 %lock, %zero, %one
  %got = eq.i32 %prev, %zero
  br_if %got, crit, backoff

backoff:
  cpu_pause
  br spin

crit:
  %gv = load.i32 %guarded, 0
  %gv2 = add.i32 %gv, %one
  store.i32 %guarded, 0, %gv2
  atomic_store.i32 %lock, %zero
  %inext = add.i32 %i, %one
  br loop(%inext)

done:
  ret
}

func @spin_wait_load(%flag: ptr, %payload: ptr) -> i32 {
entry:
  %zero = iconst.i32 0
  br spin

spin:
  %f = atomic_load.i32 %flag
  %ready = ne.i32 %f, %zero
  br_if %ready, done, spin

done:
  %v = load.i32 %payload, 0
  ret %v
}
)";
    auto mod = parse_ok(mir);
    // Run full optimizer (LICM, GVN, DSE, SCCP): MUST NOT hoist atomic_load
    // out of @spin_wait_load or reorder load/store outside the spinlock!
    optimize_module(*mod);
    DiagnosticReporter diag;
    REQUIRE(verify_module(*mod, &diag));

    codegen::JitExecutionEngine jit(Target::host());
    REQUIRE(jit.compile_and_load(*mod));
    using WorkerFn = void (*)(int32_t*, int64_t*, int32_t*, int32_t*, int32_t*, int32_t);
    using WaitFn = int32_t (*)(int32_t*, int32_t*);
    auto worker = jit.get_function_ptr<WorkerFn>("stress_worker");
    auto wait_fn = jit.get_function_ptr<WaitFn>("spin_wait_load");
    REQUIRE(worker && wait_fn);

    // 8-thread contention test
    alignas(64) int32_t sum32 = 0;
    alignas(64) int64_t sum64 = 0;
    alignas(64) int32_t xor32 = 0;
    alignas(64) int32_t lock = 0;
    alignas(64) int32_t guarded = 0;
    constexpr int kThreads = 8;
    constexpr int32_t kIters = 25000;

    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&]() { worker(&sum32, &sum64, &xor32, &lock, &guarded, kIters); });
    }
    for (auto& th : threads) th.join();

    CHECK_EQ(sum32, kThreads * kIters);
    CHECK_EQ(sum64, static_cast<int64_t>(kThreads) * kIters);
    CHECK_EQ(xor32, 0); // even number of identical XORs cancels to 0
    CHECK_EQ(lock, 0);
    CHECK_EQ(guarded, kThreads * kIters);

    // Acquire/release spin-wait publish test (would hang forever if LICM hoisted atomic_load!)
    alignas(64) int32_t flag = 0;
    alignas(64) int32_t payload = 0;
    std::thread producer([&]() {
        payload = 0x5A5A1234;
        std::atomic_ref<int32_t>(flag).store(1, std::memory_order_seq_cst);
    });
    const int32_t got = wait_fn(&flag, &payload);
    producer.join();
    CHECK_EQ(got, 0x5A5A1234);
}
