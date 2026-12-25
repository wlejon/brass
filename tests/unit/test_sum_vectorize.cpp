// Integer sums in narrow lanes (include/brass/mir/sum_vectorize.hpp): the
// vector loop gives what the loop as written gives, at every trip count
// around the vector and block lengths, for terms that fill 32 bits either
// way, terms small enough to add up in them, branches, and several sums.

#include "test_framework.hpp"
#include <brass/brass.hpp>
#include <brass/codegen/jit_exec.hpp>
#include <brass/mir/parser.hpp>
#include <brass/mir/printer.hpp>
#include <brass/mir/sum_vectorize.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/verify/smt_equiv.hpp>
#include <brass/target/host_cpu.hpp>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

using namespace brass;

namespace {

// (data, first, n, start) -> sum
using SumFn = int64_t (*)(const uint32_t*, int32_t, int32_t, int64_t);

// `body` computes %t from %s, %v (the element) and %i, leaving in block
// `last`; the loop's counter starts at the function's second argument.
std::string loop_of(std::string_view body, std::string_view cmp = "slt.i32") {
    std::string s = R"(module @m
func @f(%p: ptr, %from: i32, %n: i32, %s0: i64) -> i64 {
entry:
  %z = iconst.i32 0
  %one = iconst.i32 1
  %zz = iconst.i64 0
  br head(%s0, %from)
head(%s: i64, %i: i32):
  %more = )";
    s += cmp;
    s += R"( %i, %n
  br_if %more, body, done
body:
  %ix = zext.i64 %i
  %v = load_indexed.i32 %p, %ix, 4
)";
    s += body;
    s += R"(  %j = add.i32 %i, %one
  br head(%t, %j)
done:
  ret %s
}
)";
    return s;
}

struct Case { const char* name; std::string text; };

std::vector<Case> cases() {
    std::vector<Case> c;
    c.push_back({"unsigned", loop_of("  %w = zext.i64 %v\n  %t = add.i64 %s, %w\n")});
    c.push_back({"signed", loop_of("  %w = sext.i64 %v\n  %t = add.i64 %w, %s\n")});
    c.push_back({"taken away", loop_of("  %w = sext.i64 %v\n  %t = sub.i64 %s, %w\n")});
    c.push_back({"unsigned taken away, unsigned counter", loop_of("  %w = zext.i64 %v\n  %t = sub.i64 %s, %w\n", "ult.i32")});
    c.push_back({"bytes", loop_of("  %m = iconst.i32 255\n  %b = and.i32 %v, %m\n  %w = zext.i64 %b\n  %t = add.i64 %s, %w\n")});
    c.push_back({"small signed", loop_of("  %k = iconst.i32 12\n  %b = ashr.i32 %v, %k\n  %w = sext.i64 %b\n  %t = add.i64 %s, %w\n")});
    c.push_back({"small taken away", loop_of("  %k = iconst.i32 20\n  %b = lshr.i32 %v, %k\n  %w = zext.i64 %b\n  %t = sub.i64 %s, %w\n")});
    c.push_back({"counted", loop_of("  %c = ugt.i32 %v, %n\n  %w = zext.i64 %c\n  %t = add.i64 %s, %w\n")});
    c.push_back({"product", loop_of("  %m = iconst.i32 65535\n  %k = iconst.i32 16\n  %a = and.i32 %v, %m\n  %b = lshr.i32 %v, %k\n"
                                    "  %aw = zext.i64 %a\n  %bw = zext.i64 %b\n  %w = mul.i64 %aw, %bw\n  %t = add.i64 %s, %w\n")});
    c.push_back({"skipped", loop_of("  %five = iconst.i32 5\n  %b = and.i32 %v, %five\n  %none = eq.i32 %b, %z\n"
                                    "  br_if %none, next(%s), take\ntake:\n  %w = zext.i64 %v\n  %u = add.i64 %s, %w\n  br next(%u)\nnext(%t: i64):\n")});
    c.push_back({"zero added", loop_of("  %five = iconst.i32 5\n  %b = and.i32 %v, %five\n  %none = eq.i32 %b, %z\n"
                                       "  br_if %none, next(%zz), take\ntake:\n  %w = sext.i64 %v\n  br next(%w)\nnext(%u: i64):\n  %t = add.i64 %s, %u\n")});
    c.push_back({"selected", loop_of("  %c = slt.i32 %v, %z\n  %w = zext.i64 %v\n  %u = add.i64 %s, %w\n  %t = select.i64 %c, %u, %s\n")});
    c.push_back({"three ways", loop_of("  %a = slt.i32 %v, %z\n  br_if %a, low, high\nlow:\n  %three = iconst.i32 3\n  %x = mul.i32 %v, %three\n  br join(%x)\n"
                                       "high:\n  %e = iconst.i32 1000000000\n  %bb = ult.i32 %v, %e\n  br_if %bb, join(%one), top\ntop:\n  %y = xor.i32 %v, %e\n  br join(%y)\n"
                                       "join(%u: i32):\n  %w = zext.i64 %u\n  %t = add.i64 %s, %w\n")});
    // Two sums, one of them 32 bits wide, put together on the way out.
    c.push_back({"two sums", R"(module @m
func @f(%p: ptr, %from: i32, %n: i32, %s0: i64) -> i64 {
entry:
  %one = iconst.i32 1
  %m = iconst.i32 1023
  br head(%s0, %from, %from)
head(%s: i64, %i: i32, %c: i32):
  %more = slt.i32 %i, %n
  br_if %more, body, done
body:
  %ix = zext.i64 %i
  %v = load_indexed.i32 %p, %ix, 4
  %w = zext.i64 %v
  %small = and.i32 %v, %m
  %sw = zext.i64 %small
  %t0 = add.i64 %s, %w
  %t = sub.i64 %t0, %sw
  %d = add.i32 %c, %v
  %j = add.i32 %i, %one
  br head(%t, %j, %d)
done:
  %cw = zext.i64 %c
  %r = xor.i64 %s, %cw
  ret %r
}
)"});
    return c;
}

struct Built {
    std::unique_ptr<Module> mod;
    std::unique_ptr<codegen::JitExecutionEngine> jit;
    SumFn fn = nullptr;
};

uint32_t host_lanes() {
#if defined(__aarch64__) || defined(_M_ARM64)
    return 4;
#else
    return host_has_avx2() ? 8 : 0;
#endif
}

Built build(const Case& c, bool pass) {
    Built r;
    DiagnosticReporter diag;
    r.mod = parse_module(c.text, &diag);
    if (!r.mod) std::cerr << c.name << "\n" << diag.format_all() << "\n";
    REQUIRE(r.mod != nullptr);
    if (pass) {
        SumVectorizeOptions o;
        o.lanes = host_lanes();
        const bool done = sum_vectorize_pass(*r.mod->get_function("f"), o);
        if (!done) std::cerr << "not vectorized: " << c.name << "\n";
        REQUIRE(done);
        const bool ok = verify_module(*r.mod, &diag);
        if (!ok) std::cerr << c.name << "\n" << diag.format_all() << "\n" << to_string(*r.mod->get_function("f")) << "\n";
        REQUIRE(ok);
    }
    r.jit = std::make_unique<codegen::JitExecutionEngine>(Target::host());
    REQUIRE(r.jit->compile_and_load(*r.mod));
    r.fn = r.jit->get_function_ptr<SumFn>("f");
    REQUIRE(r.fn != nullptr);
    return r;
}

} // namespace

TEST_CASE("Sum vectorize - narrow lanes give what the loop gives") {
    if (host_lanes() == 0) return;
    std::vector<uint32_t> mixed(70000);
    uint32_t x = 7;
    for (uint32_t& v : mixed) v = x = x * 1664525u + 1013904223u;
    const std::vector<uint32_t> ones(70000, UINT32_MAX), top(70000, 0x80000000u), under(70000, 0x7fffffffu);
    for (const Case& c : cases()) {
        const Built before = build(c, false);
        const Built after = build(c, true);
        for (const std::vector<uint32_t>* data : {static_cast<const std::vector<uint32_t>*>(&mixed), &ones, &top, &under}) {
            for (const int32_t from : {0, 1, 5}) {
                for (const int32_t n : {-3, 0, 1, 7, 8, 9, 15, 16, 17, 20, 21, 31, 32, 33, 100, 4096, 70000}) {
                    if (n < 0 && c.text.find("ult.i32") != std::string::npos) continue;  // four billion elements
                    const int64_t want = before.fn(data->data(), from, n, -12345);
                    const int64_t got = after.fn(data->data(), from, n, -12345);
                    if (want != got) std::cerr << c.name << " from " << from << " n " << n << ": " << want << " / " << got << "\n";
                    CHECK_EQ(want, got);
                }
            }
        }
    }
}

TEST_CASE("Sum vectorize - each vector loop is proved equal to its loop for every trip count") {
    if (host_lanes() == 0) return;
    for (const Case& c : cases()) {
        const Built before = build(c, false);
        const Built after = build(c, true);
        const verify::EquivResult r = verify::verify_mir_loop_equivalence(*before.mod->get_function("f"), *after.mod->get_function("f"));
        if (!r.is_equivalent()) std::cerr << c.name << ": " << r.status << ": " << r.diagnostic << "\n";
        CHECK(r.is_equivalent());
    }
}

TEST_CASE("Sum vectorize - a vector loop that is wrong is not proved") {
    if (host_lanes() == 0) return;
    // One constant or operation changed in a loop that was right: a lane
    // mask, a shift, the bias taken off, the block that fits the lanes, the
    // vectors stepped over, the start of the tail.
    struct Fault { const char* name; const char* find; const char* put; };
    const std::string wide = std::to_string(host_lanes());
    const std::string step = "iconst.i32 " + wide + "\n", bad_step = "iconst.i32 " + std::to_string(host_lanes() * 2) + "\n";
    const Fault faults[] = {{"signed", "iconst.i64 4294967295", "iconst.i64 2147483647"},
                            {"signed", "iconst.i64 32\n", "iconst.i64 31\n"},
                            {"signed", "iconst.i64 31\n", "iconst.i64 30\n"},
                            {"unsigned", step.c_str(), bad_step.c_str()},
                            {"unsigned", "vlshr", "vashr"},
                            {"small signed", "ugt.i32", "ult.i32"},
                            {"skipped", "vcmp_eq", "vcmp_ne"}};
    for (const Fault& f : faults) {
        for (const Case& c : cases()) {
            if (std::string_view(c.name) != f.name) continue;
            const Built before = build(c, false);
            std::string text = to_string(*build(c, true).mod->get_function("f"));
            const size_t at = text.find(f.find);
            if (at == std::string::npos) std::cerr << f.name << ": no " << f.find << " in\n" << text << "\n";
            REQUIRE(at != std::string::npos);
            text.replace(at, std::string_view(f.find).size(), f.put);
            DiagnosticReporter diag;
            auto wrong = parse_module("module @m\n" + text, &diag);
            if (!wrong) std::cerr << diag.format_all() << "\n";
            REQUIRE(wrong != nullptr);
            const auto r = verify::verify_mir_loop_equivalence(*before.mod->get_function("f"), *wrong->get_function("f"));
            if (r.is_equivalent()) std::cerr << "proved: " << f.name << " with " << f.put << "\n";
            CHECK(!r.is_equivalent());
        }
    }
}

TEST_CASE("Sum vectorize - a block of small terms is emptied before its lanes are full") {
    if (host_lanes() == 0) return;
    // Bytes of 255 need 2^24 vectors to fill a lane; terms of 24 bits, 2^7.
    std::vector<uint32_t> data(1 << 20, UINT32_MAX);
    const Case c{"24 bits", loop_of("  %k = iconst.i32 8\n  %b = lshr.i32 %v, %k\n  %w = zext.i64 %b\n  %t = add.i64 %s, %w\n")};
    const Built after = build(c, true);
    const std::string text = to_string(*after.mod->get_function("f"));
    CHECK(text.find("_vsum_empty") != std::string::npos);
    CHECK_EQ(after.fn(data.data(), 0, 1 << 20, 0), int64_t{0xffffff} << 20);
}

TEST_CASE("Sum vectorize - a sum whose terms may not fit 32 bits stays as it is") {
    SumVectorizeOptions o;
    for (const char* body : {"  %w = zext.i64 %v\n  %x = mul.i64 %w, %w\n  %t = add.i64 %s, %x\n",
                             "  %w = zext.i64 %v\n  %x = xor.i64 %s, %w\n  %t = add.i64 %x, %w\n",
                             "  %w = zext.i64 %v\n  %t = add.i64 %s, %w\n  store.i64 %p, 0, %t\n"}) {
        DiagnosticReporter diag;
        auto mod = parse_module(loop_of(body), &diag);
        REQUIRE(mod != nullptr);
        const std::string was = to_string(*mod->get_function("f"));
        CHECK(!sum_vectorize_pass(*mod->get_function("f"), o));
        CHECK_EQ(was, to_string(*mod->get_function("f")));
    }
}
