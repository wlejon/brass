// Carrying a stored element to the next iteration's load of it
// (carry_stored_elements): the load reads a header parameter instead of
// memory, and the result is the loop's own, also when another back edge
// rewrites the element after the store.

#include "test_framework.hpp"
#include "../../src/mir/carry_stored_element.hpp"
#include <brass/brass.hpp>
#include <brass/codegen/jit_exec.hpp>
#include <brass/mir/parser.hpp>
#include <brass/mir/printer.hpp>
#include <brass/mir/verifier.hpp>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace brass;

namespace {

// c[j] = c[j - 1] + j for j in [1, n]; when j & every is zero the iteration
// leaves through a second latch that doubles c[j] after the store.
constexpr std::string_view kPrefix = R"(
func @f(%c: i64, %n: i64, %every: i64) -> i64 {
b0:
  %one = iconst.i64 1
  br b1(%one)

b1(%j: i64):
  %go = sle.i64 %j, %n
  br_if %go, b2, b_exit

b2:
  %jm1 = sub.i64 %j, %one
  %prev = load_indexed.i64 %c, %jm1, 8
  %v = add.i64 %prev, %j
  store_indexed.i64 %c, %j, 8, %v
  %j2 = add.i64 %j, %one
  %bits = and.i64 %j, %every
  %zero = iconst.i64 0
  %plain = ne.i64 %bits, %zero
  br_if %plain, b1(%j2), b_twice(%j2)

b_twice(%j3: i64):
  %w = load_indexed.i64 %c, %j, 8
  %w2 = add.i64 %w, %w
  store_indexed.i64 %c, %j, 8, %w2
  br b1(%j3)

b_exit:
  %r = load_indexed.i64 %c, %n, 8
  ret %r
}
)";

// The same row with c[0] stored before the loop (a row's `cur[0] = i`): the
// first iteration's element is that value, so the loop's load goes.
constexpr std::string_view kStoredFirst = R"(
func @g(%c: i64, %n: i64, %every: i64, %s: i64) -> i64 {
b0:
  %one = iconst.i64 1
  %z = iconst.i64 0
  store_indexed.i64 %c, %z, 8, %s
  br b1(%one)

b1(%j: i64):
  %go = sle.i64 %j, %n
  br_if %go, b2, b_exit

b2:
  %jm1 = sub.i64 %j, %one
  %prev = load_indexed.i64 %c, %jm1, 8
  %v = add.i64 %prev, %j
  store_indexed.i64 %c, %j, 8, %v
  %j2 = add.i64 %j, %one
  %bits = and.i64 %j, %every
  %zero = iconst.i64 0
  %plain = ne.i64 %bits, %zero
  br_if %plain, b1(%j2), b_twice(%j2)

b_twice(%j3: i64):
  %w = load_indexed.i64 %c, %j, 8
  %w2 = add.i64 %w, %w
  store_indexed.i64 %c, %j, 8, %w2
  br b1(%j3)

b_exit:
  %r = load_indexed.i64 %c, %n, 8
  ret %r
}
)";

size_t loads_in(const Function& fn) {
    size_t n = 0;
    for (const BasicBlock* bb : fn.blocks()) {
        for (const Instruction* inst : *bb) n += inst && inst->opcode() == Opcode::load_indexed;
    }
    return n;
}

} // namespace

TEST_CASE("carry stored element - a prefix row reads the stored value, a rewriting latch reloads it") {
    DiagnosticReporter diag;
    auto mod = parse_module(kPrefix, &diag);
    if (!mod) std::cerr << diag.format_all() << "\n";
    REQUIRE(mod != nullptr);
    Function& fn = *mod->get_function("f");
    const size_t before = loads_in(fn);
    REQUIRE(carry_stored_elements(fn));
    const bool verified = verify_module(*mod, &diag);
    if (!verified) std::cerr << diag.format_all() << "\n" << to_string(fn) << "\n";
    REQUIRE(verified);
    // The second latch loads the element it rewrote.
    CHECK_EQ(loads_in(fn), before + 1);

    codegen::JitExecutionEngine jit(Target::host());
    REQUIRE(jit.compile_and_load(*mod));
    auto f = jit.get_function_ptr<int64_t (*)(int64_t, int64_t, int64_t)>("f");
    REQUIRE(f != nullptr);
    for (int64_t every : {int64_t{0}, int64_t{1}, int64_t{3}, int64_t{-1}}) {
        for (int64_t n : {int64_t{0}, int64_t{1}, int64_t{2}, int64_t{9}, int64_t{40}}) {
            std::vector<int64_t> c(64, 0), want(64, 0);
            c[0] = want[0] = 5;
            for (int64_t j = 1; j <= n; ++j) {
                want[j] = want[j - 1] + j;
                if ((j & every) == 0) want[j] += want[j];
            }
            const auto p = static_cast<int64_t>(reinterpret_cast<intptr_t>(c.data()));
            CHECK_EQ(f(p, n, every), want[static_cast<size_t>(n)]);
        }
    }
}

TEST_CASE("carry stored element - an element stored before the loop is the first iteration's") {
    DiagnosticReporter diag;
    auto mod = parse_module(kStoredFirst, &diag);
    if (!mod) std::cerr << diag.format_all() << "\n";
    REQUIRE(mod != nullptr);
    Function& fn = *mod->get_function("g");
    const size_t before = loads_in(fn);
    REQUIRE(carry_stored_elements(fn));
    const bool verified = verify_module(*mod, &diag);
    if (!verified) std::cerr << diag.format_all() << "\n" << to_string(fn) << "\n";
    REQUIRE(verified);
    // The row's load is gone; the second latch loads the element it rewrote.
    CHECK_EQ(loads_in(fn), before);

    codegen::JitExecutionEngine jit(Target::host());
    REQUIRE(jit.compile_and_load(*mod));
    auto g = jit.get_function_ptr<int64_t (*)(int64_t, int64_t, int64_t, int64_t)>("g");
    REQUIRE(g != nullptr);
    for (int64_t every : {int64_t{0}, int64_t{1}, int64_t{3}, int64_t{-1}}) {
        for (int64_t n : {int64_t{0}, int64_t{1}, int64_t{2}, int64_t{9}, int64_t{40}}) {
            std::vector<int64_t> c(64, 0), want(64, 0);
            c[0] = 99;  // overwritten by the store before the loop
            want[0] = 7;
            for (int64_t j = 1; j <= n; ++j) {
                want[j] = want[j - 1] + j;
                if ((j & every) == 0) want[j] += want[j];
            }
            const auto p = static_cast<int64_t>(reinterpret_cast<intptr_t>(c.data()));
            CHECK_EQ(g(p, n, every, 7), want[static_cast<size_t>(n)]);
        }
    }
}

TEST_CASE("promote invariant elements - triangular strided accumulator and aliasing fallback") {
    const char* kTri = R"(
module @tri_promo

func @tri(%acc: i64, %mass: i64, %i: i32, %n: i32) -> f64 {
entry:
  %c1 = iconst.i32 1
  %c3 = iconst.i32 3
  %i3 = mul.i32 %i, %c3
  %i3_64 = zext.i64 %i3
  %i3p1 = add.i32 %i3, %c1
  %i3p1_64 = zext.i64 %i3p1
  %i_64 = zext.i64 %i
  %j0 = add.i32 %i, %c1
  %ok = slt.i32 %j0, %n
  br_if %ok, fast_ph, slow_hdr(%j0)

fast_ph:
  br fast_hdr(%j0)

fast_hdr(%j: i32):
  %cond = slt.i32 %j, %n
  br_if %cond, fast_body, done

fast_body:
  %j3 = mul.i32 %j, %c3
  %j3_64 = zext.i64 %j3
  %j_64 = zext.i64 %j
  %a0 = load_indexed.f64 %acc, %i3_64, 8
  %mj0 = load_indexed.f64 %mass, %j_64, 8
  %n0 = add.f64 %a0, %mj0
  store_indexed.f64 %acc, %i3_64, 8, %n0
  %a1 = load_indexed.f64 %acc, %i3p1_64, 8
  %mj1 = load_indexed.f64 %mass, %j_64, 8
  %n1 = add.f64 %a1, %mj1
  store_indexed.f64 %acc, %i3p1_64, 8, %n1
  %aj = load_indexed.f64 %acc, %j3_64, 8
  %mi = load_indexed.f64 %mass, %i_64, 8
  %nj = sub.f64 %aj, %mi
  store_indexed.f64 %acc, %j3_64, 8, %nj
  %jn = add.i32 %j, %c1
  br fast_hdr(%jn)

slow_hdr(%sj: i32) cold:
  %scond = slt.i32 %sj, %n
  br_if %scond, slow_body, done

slow_body cold:
  %sj3 = mul.i32 %sj, %c3
  %sj3_64 = zext.i64 %sj3
  %sj_64 = zext.i64 %sj
  %sa0 = load_indexed.f64 %acc, %i3_64, 8
  %smj0 = load_indexed.f64 %mass, %sj_64, 8
  %sn0 = add.f64 %sa0, %smj0
  store_indexed.f64 %acc, %i3_64, 8, %sn0
  %sa1 = load_indexed.f64 %acc, %i3p1_64, 8
  %smj1 = load_indexed.f64 %mass, %sj_64, 8
  %sn1 = add.f64 %sa1, %smj1
  store_indexed.f64 %acc, %i3p1_64, 8, %sn1
  %saj = load_indexed.f64 %acc, %sj3_64, 8
  %smi = load_indexed.f64 %mass, %i_64, 8
  %snj = sub.f64 %saj, %smi
  store_indexed.f64 %acc, %sj3_64, 8, %snj
  %sjn = add.i32 %sj, %c1
  br slow_hdr(%sjn)

done:
  %r0 = load_indexed.f64 %acc, %i3_64, 8
  %r1 = load_indexed.f64 %acc, %i3p1_64, 8
  %res = add.f64 %r0, %r1
  ret %res
}
)";
    DiagnosticReporter diag;
    auto mod = parse_module(kTri, &diag);
    if (!mod) std::cerr << diag.format_all() << "\n";
    REQUIRE(mod != nullptr);
    Function& fn = *mod->get_function("tri");
    REQUIRE(carry_stored_elements(fn));
    const bool verified = verify_module(*mod, &diag);
    if (!verified) std::cerr << diag.format_all() << "\n" << to_string(fn) << "\n";
    REQUIRE(verified);

    // Count loads/stores remaining inside fast_body: only mass[j] (1, CSE'd) + acc[j3] (1 load + 1 store).
    BasicBlock* fb = nullptr;
    for (BasicBlock* bb : fn.blocks()) {
        if (bb && bb->name() == "fast_body") fb = bb;
    }
    REQUIRE(fb != nullptr);
    size_t body_loads = 0, body_stores = 0;
    for (const Instruction* inst : *fb) {
        if (!inst) continue;
        if (inst->opcode() == Opcode::load_indexed) ++body_loads;
        if (inst->opcode() == Opcode::store_indexed) ++body_stores;
    }
    CHECK_EQ(body_loads, 2u);
    CHECK_EQ(body_stores, 1u);

    codegen::JitExecutionEngine jit(Target::host());
    REQUIRE(jit.compile_and_load(*mod));
    auto tri = jit.get_function_ptr<double (*)(int64_t, int64_t, int32_t, int32_t)>("tri");
    REQUIRE(tri != nullptr);

    auto run_ref = [](std::vector<double>& acc, const std::vector<double>& mass, int32_t i, int32_t n) {
        for (int32_t j = i + 1; j < n; ++j) {
            acc[static_cast<size_t>(i * 3)] += mass[static_cast<size_t>(j)];
            acc[static_cast<size_t>(i * 3 + 1)] += mass[static_cast<size_t>(j)];
            acc[static_cast<size_t>(j * 3)] -= mass[static_cast<size_t>(i)];
        }
        return acc[static_cast<size_t>(i * 3)] + acc[static_cast<size_t>(i * 3 + 1)];
    };

    // Disjoint buffers (takes promoted fast path).
    for (int32_t n : {1, 2, 5, 12}) {
        for (int32_t i = 0; i < n; ++i) {
            std::vector<double> acc(48, 1.5), ref(48, 1.5), mass(48);
            for (size_t k = 0; k < mass.size(); ++k) mass[k] = static_cast<double>(k + 1) * 0.25;
            const double want = run_ref(ref, mass, i, n);
            const double got = tri(static_cast<int64_t>(reinterpret_cast<intptr_t>(acc.data())),
                                   static_cast<int64_t>(reinterpret_cast<intptr_t>(mass.data())), i, n);
            CHECK_EQ(got, want);
            CHECK(acc == ref);
        }
    }

    // Aliased buffers (mass == acc): must take fallback and match reference bit-for-bit!
    {
        std::vector<double> buf(48), ref(48);
        for (size_t k = 0; k < buf.size(); ++k) buf[k] = ref[k] = static_cast<double>(k + 1);
        for (int32_t j = 1; j < 8; ++j) {
            ref[0] += ref[static_cast<size_t>(j)];
            ref[1] += ref[static_cast<size_t>(j)];
            ref[static_cast<size_t>(j * 3)] -= ref[0];
        }
        const double want = ref[0] + ref[1];
        const auto p = static_cast<int64_t>(reinterpret_cast<intptr_t>(buf.data()));
        const double got = tri(p, p, 0, 8);
        CHECK_EQ(got, want);
        CHECK(buf == ref);
    }
}
