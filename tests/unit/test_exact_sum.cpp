// Exact f64 sums in an i64 (include/brass/mir/exact_sum.hpp): the loop with
// its guarded integer copy returns bit for bit what the loop as written does,
// for sums that stay exact, sums that leave the exact range on the way, and
// starts that are no integer at all.

#include "test_framework.hpp"
#include <brass/brass.hpp>
#include <brass/codegen/jit_exec.hpp>
#include <brass/mir/exact_sum.hpp>
#include <brass/mir/parser.hpp>
#include <brass/mir/printer.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/verify/smt_equiv.hpp>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

using namespace brass;

namespace {

// (data, n, start) -> sum
using SumFn = double (*)(const uint32_t*, int32_t, double);

constexpr const char* kPlain = R"(module @m
func @f(%p: ptr, %n: i32, %s0: f64) -> f64 {
entry:
  %z = iconst.i32 0
  br head(%s0, %z)
head(%s: f64, %i: i32):
  %more = slt.i32 %i, %n
  br_if %more, body, done
body:
  %ix = zext.i64 %i
  %v = load_indexed.i32 %p, %ix, 4
  %w = zext.i64 %v
  %x = sitofp.f64.i64 %w
  %t = add.f64 %s, %x
  %one = iconst.i32 1
  %j = add.i32 %i, %one
  br head(%t, %j)
done:
  ret %s
}
)";

// Filtered both ways a compiler writes it: the sum skipped on one arm, and a
// zero added; then signed values, and a product of small ones taken away.
constexpr const char* kSkip = R"(module @m
func @f(%p: ptr, %n: i32, %s0: f64) -> f64 {
entry:
  %z = iconst.i32 0
  br head(%s0, %z)
head(%s: f64, %i: i32):
  %more = slt.i32 %i, %n
  br_if %more, body, done
body:
  %ix = zext.i64 %i
  %v = load_indexed.i32 %p, %ix, 4
  %five = iconst.i32 5
  %b = and.i32 %v, %five
  %none = eq.i32 %b, %z
  br_if %none, next(%s), take
take:
  %w = zext.i64 %v
  %x = sitofp.f64.i64 %w
  %t = add.f64 %x, %s
  br next(%t)
next(%u: f64):
  %one = iconst.i32 1
  %j = add.i32 %i, %one
  br head(%u, %j)
done:
  ret %s
}
)";

constexpr const char* kZero = R"(module @m
func @f(%p: ptr, %n: i32, %s0: f64) -> f64 {
entry:
  %z = iconst.i32 0
  %fz = fconst.f64 0.0
  br head(%s0, %z)
head(%s: f64, %i: i32):
  %more = slt.i32 %i, %n
  br_if %more, body, done
body:
  %ix = zext.i64 %i
  %v = load_indexed.i32 %p, %ix, 4
  %five = iconst.i32 5
  %b = and.i32 %v, %five
  %none = eq.i32 %b, %z
  br_if %none, next(%fz), take
take:
  %x = sitofp.f64.i32 %v
  br next(%x)
next(%u: f64):
  %t = add.f64 %s, %u
  %one = iconst.i32 1
  %j = add.i32 %i, %one
  br head(%t, %j)
done:
  ret %s
}
)";

constexpr const char* kProduct = R"(module @m
func @f(%p: ptr, %n: i32, %s0: f64) -> f64 {
entry:
  %z = iconst.i32 0
  br head(%s0, %z)
head(%s: f64, %i: i32):
  %more = slt.i32 %i, %n
  br_if %more, body, done
body:
  %ix = zext.i64 %i
  %v = load_indexed.i32 %p, %ix, 4
  %m = iconst.i32 65535
  %a = and.i32 %v, %m
  %k = iconst.i32 16
  %b = ashr.i32 %v, %k
  %fa = sitofp.f64.i32 %a
  %fb = sitofp.f64.i32 %b
  %x = mul.f64 %fa, %fb
  %t = sub.f64 %s, %x
  %one = iconst.i32 1
  %j = add.i32 %i, %one
  br head(%t, %j)
done:
  ret %s
}
)";

struct Built {
    std::unique_ptr<Module> mod;
    std::unique_ptr<codegen::JitExecutionEngine> jit;
    SumFn fn = nullptr;
};

Built build(const char* text, bool pass) {
    Built r;
    DiagnosticReporter diag;
    r.mod = parse_module(text, &diag);
    REQUIRE(r.mod != nullptr);
    if (pass) {
        CHECK(exact_sum_pass(*r.mod->get_function("f")));
        REQUIRE(verify_module(*r.mod, &diag));
    }
    r.jit = std::make_unique<codegen::JitExecutionEngine>(Target::host());
    REQUIRE(r.jit->compile_and_load(*r.mod));
    r.fn = r.jit->get_function_ptr<SumFn>("f");
    REQUIRE(r.fn != nullptr);
    return r;
}

bool same_bits(double a, double b) {
    return std::bit_cast<uint64_t>(a) == std::bit_cast<uint64_t>(b);
}

} // namespace

TEST_CASE("Exact sum - the integer copy gives the f64 loop's bits") {
    std::vector<uint32_t> mixed(5000);
    uint32_t x = 1;
    for (uint32_t& v : mixed) v = x = x * 1664525u + 1013904223u;
    const std::vector<uint32_t> zeros(100, 0);
    const double e53 = 9007199254740992.0, e50 = 1125899906842624.0;
    const double starts[] = {0.0, -0.0, 1.0, -7.0, 0.5, -1.25, e53 - e50, e53 - e50 + 1, e50 - e53, e53 - 3, e53, -e53, e53 * 4,
                             1e300, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()};
    for (const char* text : {kPlain, kSkip, kZero, kProduct}) {
        const Built before = build(text, false);
        const Built after = build(text, true);
        for (const double s : starts) {
            for (const int32_t n : {-5, 0, 1, 15, 16, 17, 100}) {
                CHECK(same_bits(before.fn(mixed.data(), n, s), after.fn(mixed.data(), n, s)));
                CHECK(same_bits(before.fn(zeros.data(), n, s), after.fn(zeros.data(), n, s)));
            }
            CHECK(same_bits(before.fn(mixed.data(), 5000, s), after.fn(mixed.data(), 5000, s)));
        }
    }
}

TEST_CASE("Exact sum - each integer copy is proved equal to its loop for every trip count") {
    for (const char* text : {kPlain, kSkip, kZero, kProduct}) {
        const Built before = build(text, false);
        const Built after = build(text, true);
        const verify::EquivResult r = verify::verify_mir_loop_equivalence(*before.mod->get_function("f"), *after.mod->get_function("f"));
        if (!r.is_equivalent()) std::cerr << text << r.status << ": " << r.diagnostic << "\n";
        CHECK(r.is_equivalent());
    }
}

TEST_CASE("Exact sum - an integer copy that could round is not proved") {
    // Blocks of 2^22 elements of 32 bits pass 2^53 from the bound tested.
    const Built before = build(kPlain, false);
    std::string text = to_string(*build(kPlain, true).mod->get_function("f"));
    const std::string block = "iconst.i32 262144";
    size_t n = 0;
    for (size_t at; (at = text.find(block)) != std::string::npos; ++n) text.replace(at, block.size(), "iconst.i32 4194304");
    CHECK(n > 0);
    DiagnosticReporter diag;
    auto wrong = parse_module("module @m\n" + text, &diag);
    REQUIRE(wrong != nullptr);
    CHECK(!verify::verify_mir_loop_equivalence(*before.mod->get_function("f"), *wrong->get_function("f")).is_equivalent());
}

TEST_CASE("Exact sum - a sum that passes 2^53 rounds as the f64 loop rounds") {
    // 2^32 - 1 four million times passes 2^53 half way, and the rest rounds.
    std::vector<uint32_t> big(4 * 1024 * 1024 + 77, UINT32_MAX);
    big.back() = 7;
    const auto n = static_cast<int32_t>(big.size());
    for (const char* text : {kPlain, kSkip}) {
        const Built before = build(text, false);
        const Built after = build(text, true);
        const double want = before.fn(big.data(), n, 0.0);
        CHECK(want > 9007199254740992.0);
        CHECK(same_bits(want, after.fn(big.data(), n, 0.0)));
    }
}

TEST_CASE("Exact sum - what is not exact is left alone") {
    // A quarter is no integer, and the sum itself may not leak out of the
    // additions (here it is stored each time round).
    for (const char* change : {"quarter", "leak"}) {
        std::string text = kPlain;
        const std::string at = "  %t = add.f64 %s, %x\n";
        const size_t pos = text.find(at);
        REQUIRE(pos != std::string::npos);
        text.replace(pos, at.size(), std::string_view(change) == "quarter"
            ? "  %q = fconst.f64 0.25\n  %y = mul.f64 %x, %q\n  %t = add.f64 %s, %y\n"
            : "  %t = add.f64 %s, %x\n  store.f64 %p, 0, %t\n");
        DiagnosticReporter diag;
        auto mod = parse_module(text, &diag);
        REQUIRE(mod != nullptr);
        CHECK(!exact_sum_pass(*mod->get_function("f")));
    }
}
