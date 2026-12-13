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
