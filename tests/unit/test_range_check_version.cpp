// Range-check loop versioning (version_loops_on_range_checks, run by BCE): a
// counted loop whose checks the preheader decides from the first and last
// iteration runs a copy without them, and its result is the loop's own for
// every placement of the range against the array, in bounds or not.

#include "test_framework.hpp"
#include <brass/brass.hpp>
#include <brass/codegen/jit_exec.hpp>
#include <brass/mir/bounds_check_elim.hpp>
#include <brass/mir/parser.hpp>
#include <brass/mir/printer.hpp>
#include <brass/mir/verifier.hpp>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace brass;

namespace {

std::unique_ptr<Module> parse(std::string_view text) {
    DiagnosticReporter diag;
    auto mod = parse_module(text, &diag);
    if (!mod) std::cerr << diag.format_all() << "\n";
    REQUIRE(mod != nullptr);
    return mod;
}

bool has_block_named(const Function& fn, std::string_view part) {
    for (const BasicBlock* bb : fn.blocks()) {
        if (bb->name().find(part) != std::string_view::npos) return true;
    }
    return false;
}

void version(Module& mod, Function& fn) {
    REQUIRE(run_bounds_check_elimination(fn, mod));
    DiagnosticReporter diag;
    const bool verified = verify_module(mod, &diag);
    if (!verified) std::cerr << diag.format_all() << "\n" << to_string(fn) << "\n";
    REQUIRE(verified);
    CHECK(has_block_named(fn, "_rcv"));
    for (const BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        const std::string_view name = bb->name();
        if (name.find("_rcv") != std::string_view::npos || name == "b0" || name == "b_exit") {
            CHECK_FALSE(bb->is_cold());
        } else {
            // Original bounds-checked loop blocks are the slow fallback version.
            CHECK(bb->is_cold());
        }
    }
}

} // namespace

TEST_CASE("range check versioning - a checked read's sum is the loop's own wherever the range lies") {
    // s += idx in [0, len) ? p[idx] : 1000 for i in [lo, n), idx = i + off;
    // the sum leaves through the header, so the exit takes it from either copy.
    constexpr std::string_view kSum = R"(
func @f(%p: i64, %len: i64, %off: i64, %lo: i64, %n: i64) -> i64 {
b0:
  %z = iconst.i64 0
  br b1(%z, %lo)

b1(%s: i64, %i: i64):
  %c = slt.i64 %i, %n
  br_if %c, b2, b_exit

b2:
  %idx = add.i64 %i, %off
  %in = ult.i64 %idx, %len
  %miss = iconst.i64 1000
  br_if %in, b_load, b_latch(%miss)

b_load:
  %v = load_indexed.i64 %p, %idx, 8
  br b_latch(%v)

b_latch(%x: i64):
  %s2 = add.i64 %s, %x
  %one = iconst.i64 1
  %i2 = add.i64 %i, %one
  br b1(%s2, %i2)

b_exit:
  ret %s
}
)";
    auto mod = parse(kSum);
    version(*mod, *mod->get_function("f"));

    codegen::JitExecutionEngine jit(Target::host());
    REQUIRE(jit.compile_and_load(*mod));
    auto f = jit.get_function_ptr<int64_t (*)(int64_t, int64_t, int64_t, int64_t, int64_t)>("f");
    REQUIRE(f != nullptr);
    std::vector<int64_t> data(64);
    for (size_t k = 0; k < data.size(); ++k) data[k] = static_cast<int64_t>(k * 7 + 3);
    const auto p = static_cast<int64_t>(reinterpret_cast<intptr_t>(data.data()));
    auto expected = [&](int64_t len, int64_t off, int64_t lo, int64_t n) {
        int64_t s = 0;
        for (int64_t i = lo; i < n; ++i) {
            const int64_t idx = i + off;
            s += (static_cast<uint64_t>(idx) < static_cast<uint64_t>(len)) ? data[static_cast<size_t>(idx)] : 1000;
        }
        return s;
    };
    for (int64_t len : {int64_t{0}, int64_t{1}, int64_t{17}, int64_t{64}}) {
        for (int64_t off : {int64_t{-5}, int64_t{-1}, int64_t{0}, int64_t{3}, int64_t{60}}) {
            for (int64_t lo : {int64_t{0}, int64_t{2}, int64_t{-3}}) {
                for (int64_t n : {int64_t{-1}, int64_t{0}, int64_t{1}, int64_t{16}, int64_t{17}, int64_t{63}, int64_t{70}}) {
                    CHECK_EQ(f(p, len, off, lo, n), expected(len, off, lo, n));
                }
            }
        }
    }
    // Terms past the bound the preheader proves exact take the checked loop.
    CHECK_EQ(f(p, 64, int64_t{1} << 60, 0, 4), 4000);
    CHECK_EQ(f(p, 64, 0, -(int64_t{1} << 40), -(int64_t{1} << 40) + 3), 3000);
}

TEST_CASE("range check versioning - a column walk scaled by a run-time stride stores only in bounds") {
    // for k in [0, n): idx = k * stride + col; if idx in [0, len) q[idx] = k.
    constexpr std::string_view kColumn = R"(
func @f(%q: i64, %len: i64, %stride: i64, %col: i64, %n: i64) -> i64 {
b0:
  %z = iconst.i64 0
  br b1(%z)

b1(%k: i64):
  %c = slt.i64 %k, %n
  br_if %c, b2, b_exit

b2:
  %row = mul.i64 %k, %stride
  %idx = add.i64 %row, %col
  %in = ult.i64 %idx, %len
  br_if %in, b_store, b_latch

b_store:
  store_indexed.i64 %q, %idx, 8, %k
  br b_latch

b_latch:
  %one = iconst.i64 1
  %k2 = add.i64 %k, %one
  br b1(%k2)

b_exit:
  ret %z
}
)";
    auto mod = parse(kColumn);
    version(*mod, *mod->get_function("f"));

    codegen::JitExecutionEngine jit(Target::host());
    REQUIRE(jit.compile_and_load(*mod));
    auto f = jit.get_function_ptr<int64_t (*)(int64_t, int64_t, int64_t, int64_t, int64_t)>("f");
    REQUIRE(f != nullptr);
    for (int64_t len : {int64_t{0}, int64_t{30}, int64_t{48}}) {
        for (int64_t stride : {int64_t{-4}, int64_t{0}, int64_t{3}, int64_t{8}}) {
            for (int64_t col : {int64_t{-1}, int64_t{0}, int64_t{2}, int64_t{7}}) {
                for (int64_t n : {int64_t{0}, int64_t{1}, int64_t{5}, int64_t{6}, int64_t{12}}) {
                    std::vector<int64_t> got(64, -1), want(64, -1);
                    for (int64_t k = 0; k < n; ++k) {
                        const int64_t idx = k * stride + col;
                        if (static_cast<uint64_t>(idx) < static_cast<uint64_t>(len)) want[static_cast<size_t>(idx)] = k;
                    }
                    f(static_cast<int64_t>(reinterpret_cast<intptr_t>(got.data())), len, stride, col, n);
                    CHECK(got == want);
                }
            }
        }
    }
}

TEST_CASE("range check versioning - i32 counter with overflow and sge/slt checks") {
    constexpr std::string_view kI32Stencil = R"(
func @f(%src: i64, %len: i32, %len64: i64, %row: i32, %lim: i64) -> i64 {
b0:
  %init = iconst.i32 1
  %z64 = iconst.i64 0
  %one32 = iconst.i32 1
  %one64 = iconst.i64 1
  br b1(%init, %z64)

b1(%x: i32, %acc: i64):
  %x64 = sext.i64 %x
  %c = slt.i64 %x64, %lim
  br_if %c, b2, b_exit

b2:
  %ovf = sadd_overflow.i32 %row, %x
  %ovf1 = and.i32 %ovf, %one32
  br_if %ovf1, b_fail, b3

b3:
  %idx = add.i32 %row, %x
  %idx64 = sext.i64 %idx
  %ge0 = sge.i64 %idx64, %z64
  %idxp1 = add.i64 %idx64, %one64
  %ltlen = slt.i64 %idxp1, %len64
  %ok = and.i32 %ge0, %ltlen
  br_if %ok, b4, b_fail

b4:
  %ovf2 = ssub_overflow.i32 %idx, %one32
  %ovf2m = and.i32 %ovf2, %one32
  br_if %ovf2m, b_fail, b5

b5:
  %im1 = sub.i32 %idx, %one32
  %in = ult.i32 %im1, %len
  br_if %in, b6, b_fail

b6:
  %z0 = zext.i64 %idx
  %zm1 = zext.i64 %im1
  %v0 = load_indexed.i64 %src, %z0, 8
  %vm1 = load_indexed.i64 %src, %zm1, 8
  %s = add.i64 %v0, %vm1
  %acc2 = add.i64 %acc, %s
  %x2 = add.i32 %x, %one32
  br b1(%x2, %acc2)

b_fail cold:
  %neg = iconst.i64 -1
  ret %neg

b_exit:
  ret %acc
}
)";
    auto mod = parse(kI32Stencil);
    Function* fn = mod->get_function("f");
    REQUIRE(fn != nullptr);
    version(*mod, *fn);

    // Fast copy must exist and contain no overflow checks or ult bounds checks.
    bool saw_fast = false;
    for (const BasicBlock* bb : fn->blocks()) {
        if (!bb || bb->name().find("_rcv") == std::string_view::npos) continue;
        saw_fast = true;
        for (const Instruction* inst : *bb) {
            CHECK(inst->opcode() != Opcode::sadd_overflow);
            CHECK(inst->opcode() != Opcode::ssub_overflow);
            CHECK(inst->opcode() != Opcode::ult);
        }
    }
    CHECK(saw_fast);

    codegen::JitExecutionEngine jit(Target::host());
    REQUIRE(jit.compile_and_load(*mod));
    auto f = jit.get_function_ptr<int64_t (*)(int64_t, int32_t, int64_t, int32_t, int64_t)>("f");
    REQUIRE(f != nullptr);

    std::vector<int64_t> data(32);
    for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<int64_t>(i * 3 + 1);
    const auto p = static_cast<int64_t>(reinterpret_cast<intptr_t>(data.data()));

    // Fast path: row=4, lim=20 -> idx in [5, 23], idx-1 in [4, 22], idx+1 in [6, 24] < 32
    int64_t want = 0;
    for (int x = 1; x < 20; ++x) want += data[4 + x] + data[4 + x - 1];
    CHECK_EQ(f(p, 32, 32, 4, 20), want);
    // Fallback path: out-of-bounds idx+1 >= len
    CHECK_EQ(f(p, 16, 16, 4, 15), -1);
    // Fallback path: signed int32 overflow in row + x
    CHECK_EQ(f(p, 32, 32, INT32_MAX - 2, 5), -1);
    // Zero-trip loop: lim <= 1
    CHECK_EQ(f(p, 32, 32, 4, 1), 0);
}
