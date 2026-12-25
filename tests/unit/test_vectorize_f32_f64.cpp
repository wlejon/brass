// f32 memory computed on in f64 lanes (loop_vectorize.hpp
// enable_f32_through_f64): what JS does with a Float32Array.
#include "test_framework.hpp"
#include <brass/brass.hpp>
#include <brass/codegen/jit_exec.hpp>
#include <brass/mir/loop_vectorize.hpp>
#include <brass/mir/parser.hpp>
#include <brass/mir/printer.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/target/host_cpu.hpp>
#include <brass/verify/smt_equiv.hpp>

#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace brass;

namespace {

struct Shape {
    const char* name;
    const char* body;   // of `for (i = 0; i < n; i++)`, over %a, %b, %c and the f64 %k
    bool wide_a = false;  // a is an f64 array
};

const Shape kShapes[] = {
    {"scale", R"(  %x = load_indexed.f32 %b, %w, 4
  %dx = fpext.f64.f32 %x
  %m = mul.f64 %dx, %k
  %r = fptrunc.f32.f64 %m
  store_indexed.f32 %a, %w, 4, %r
)"},
    {"triad", R"(  %x = load_indexed.f32 %b, %w, 4
  %dx = fpext.f64.f32 %x
  %m = mul.f64 %dx, %k
  %y = load_indexed.f32 %c, %w, 4
  %dy = fpext.f64.f32 %y
  %s = add.f64 %m, %dy
  %r = fptrunc.f32.f64 %s
  store_indexed.f32 %a, %w, 4, %r
)"},
    {"in place", R"(  %x = load_indexed.f32 %a, %w, 4
  %dx = fpext.f64.f32 %x
  %y = load_indexed.f32 %b, %w, 4
  %dy = fpext.f64.f32 %y
  %d = sub.f64 %dy, %dx
  %m = mul.f64 %d, %k
  %s = add.f64 %dx, %m
  %r = fptrunc.f32.f64 %s
  store_indexed.f32 %a, %w, 4, %r
)"},
    {"to f64", R"(  %x = load_indexed.f32 %b, %w, 4
  %dx = fpext.f64.f32 %x
  %m = mul.f64 %dx, %k
  store_indexed.f64 %a, %w, 8, %m
)", true},
    {"root of size", R"(  %x = load_indexed.f32 %b, %w, 4
  %dx = fpext.f64.f32 %x
  %p = fabs.f64 %dx
  %q = sqrt.f64 %p
  %r = fptrunc.f32.f64 %q
  store_indexed.f32 %a, %w, 4, %r
)"},
};

std::unique_ptr<Module> build(const Shape& s, bool lanes) {
    const std::string text = std::string(R"(
module @m
func @f(%a: ptr, %b: ptr, %c: ptr, %k: f64, %n: i32) -> void {
entry:
  %z = iconst.i32 0
  %one = iconst.i32 1
  br head(%z)
head(%i: i32):
  %more = slt.i32 %i, %n
  br_if %more, body, done
body:
  %w = zext.i64 %i
)") + s.body + R"(  %j = add.i32 %i, %one
  br head(%j)
done:
  ret
}
)";
    DiagnosticReporter diag;
    auto mod = parse_module(text, &diag);
    if (!mod) std::cerr << s.name << ": " << diag.format_all() << "\n";
    REQUIRE(mod != nullptr);
    if (lanes) {
        Function& fn = *mod->get_function("f");
        LoopVectorizeOptions o;
        o.enable_f32_through_f64 = true;
        CHECK(loop_vectorize_pass(fn, DominatorTree(fn), o));
        CHECK(to_string(fn).find("vconvert") != std::string::npos);
        CHECK(verify_function(fn));
    }
    return mod;
}

} // namespace

TEST_CASE("Vectorize f32 through f64 - each loop is proved equal to its scalar loop") {
    for (const Shape& s : kShapes) {
        const auto before = build(s, false);
        const auto after = build(s, true);
        verify::EquivOptions o;
        o.assume_user_pointers = true;
        const auto r = verify::verify_mir_loop_equivalence(*before->get_function("f"), *after->get_function("f"), o);
        if (!r.is_equivalent()) std::cerr << s.name << ": " << r.status << ": " << r.diagnostic << "\n";
        CHECK(r.is_equivalent());
    }
}

TEST_CASE("Vectorize f32 through f64 - the bits are the scalar loop's, overlapping arrays too") {
#if !defined(__aarch64__) && !defined(_M_ARM64)
    if (!host_has_avx2()) return;
#endif
    constexpr int kRoom = 64;
    std::vector<float> in(2 * kRoom);
    const float odd[] = {0.0f, -0.0f, 1e-45f, std::numeric_limits<float>::max(), std::numeric_limits<float>::infinity(),
                         -std::numeric_limits<float>::infinity(), 16777217.0f, 0.1f, -3.7f, 1e-38f};
    for (size_t i = 0; i < in.size(); ++i) in[i] = i % 3 == 0 ? odd[(i / 3) % 10] : static_cast<float>(i) * 0.37f - 9.0f;
    using Fn = void (*)(void*, const void*, const void*, double, int32_t);
    for (const Shape& s : kShapes) {
        const auto before = build(s, false), after = build(s, true);
        codegen::JitExecutionEngine e0(Target::host()), e1(Target::host());
        REQUIRE(e0.compile_and_load(*before));
        REQUIRE(e1.compile_and_load(*after));
        const Fn f0 = e0.get_function_ptr<Fn>("f"), f1 = e1.get_function_ptr<Fn>("f");
        for (const int n : {0, 1, 3, 4, 5, 8, 31, 40}) {
            for (const int shift : {-1, 0, 1, 3, 7}) {  // where b starts in a; -1: apart from it
                std::vector<float> m0 = in, m1 = in, c0 = in;
                m0.resize(4 * kRoom), m1.resize(4 * kRoom);
                const int at = shift < 0 ? 2 * kRoom : shift;
                std::memcpy(m0.data() + at, in.data(), kRoom * sizeof(float));
                std::memcpy(m1.data() + at, in.data(), kRoom * sizeof(float));
                f0(m0.data(), m0.data() + at, c0.data(), 0.3, n);
                f1(m1.data(), m1.data() + at, c0.data(), 0.3, n);
                CHECK(std::memcmp(m0.data(), m1.data(), m0.size() * sizeof(float)) == 0);
            }
        }
    }
}

TEST_CASE("Vectorize f32 through f64 - a vector loop that is wrong is not proved") {
    // The overlap test turned round, the vectors stepped over, a value
    // stored where another belongs.
    struct Fault { const char* find; const char* put; };
    for (const Fault& w : {Fault{"ule.ptr", "uge.ptr"}, Fault{"iconst.i32 4\n", "iconst.i32 8\n"}, Fault{"vmul", "vadd"}}) {
        const Shape& s = kShapes[0];
        const auto before = build(s, false);
        std::string text = to_string(*build(s, true)->get_function("f"));
        const size_t at = text.find(w.find);
        if (at == std::string::npos) std::cerr << "no " << w.find << " in\n" << text;
        REQUIRE(at != std::string::npos);
        text.replace(at, std::strlen(w.find), w.put);
        DiagnosticReporter diag;
        const auto wrong = parse_module("module @m\n" + text, &diag);
        if (!wrong) std::cerr << diag.format_all() << "\n";
        REQUIRE(wrong != nullptr);
        verify::EquivOptions o;
        o.assume_user_pointers = true;
        const auto r = verify::verify_mir_loop_equivalence(*before->get_function("f"), *wrong->get_function("f"), o);
        if (r.is_equivalent()) std::cerr << "proved with " << w.put << "\n";
        CHECK(!r.is_equivalent());
    }
}
