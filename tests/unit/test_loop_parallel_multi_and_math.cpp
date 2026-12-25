// Soundness tests for multi-reduction auto-parallelization, pure scalar math
// calls in parallel DOALL loops (including impure/TLS/pointer rejection), and
// x64 ISel constant-zero vs 32-bit/INT64_MIN immediate comparison folding.

#include "soundness_helpers.hpp"
#include <brass/codegen/jit_exec.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/loop_parallel.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

using namespace soundness;

namespace {

size_t parallelize_all(Function& fn) {
    size_t n = 0;
    for (int round = 0; round < 8; ++round) {
        fn.rebuild_cfg_predecessors();
        DominatorTree dom(fn);
        ParallelLoopOptions o;
        o.parallel_threshold = 1;
        if (!auto_parallelize_function(fn, dom, o)) break;
        ++n;
    }
    return n;
}

bool calls_symbol(const Function& fn, std::string_view sym) {
    for (const BasicBlock* bb : fn.blocks()) {
        for (const Instruction* inst : *bb) {
            if (inst->opcode() == Opcode::call && inst->symbol() == sym) {
                return true;
            }
        }
    }
    return false;
}

RuntimeValue ptr_arg(void* p) {
    return RuntimeValue::from_ptr(reinterpret_cast<uintptr_t>(p));
}

double test_pure_poly(double x) {
    return std::sin(x) * std::cos(x * 0.5) + std::exp(-x * 0.1);
}

double test_impure_fn(double x) {
    return x + 1.0;
}

int64_t test_tls_like(int64_t x) {
    return x + 7;
}

int64_t test_ptr_pure(const int64_t* p) {
    return p ? *p : 0;
}

} // namespace

TEST_CASE("Soundness - parallel multi-reduction (sum, min, max, xor) and combined DOALL") {
    const char* mir = R"(
func @stats4(%a: ptr, %n: i32, %init_sum: i32, %init_min: i32, %init_max: i32, %init_xor: i32) -> i64 {
entry:
  %zero = iconst.i32 0
  %one = iconst.i32 1
  br hdr(%zero, %init_sum, %init_min, %init_max, %init_xor)

hdr(%i: i32, %s: i32, %mn: i32, %mx: i32, %xr: i32):
  %c = slt.i32 %i, %n
  br_if %c, body, exit(%s, %mn, %mx, %xr)

body:
  %i64 = zext.i64 %i
  %v = load_indexed.i32 %a, %i64, 4
  %s2 = add.i32 %s, %v
  %lt = slt.i32 %v, %mn
  %mn2 = select.i32 %lt, %v, %mn
  %gt = sgt.i32 %v, %mx
  %mx2 = select.i32 %gt, %v, %mx
  %xr2 = xor.i32 %xr, %v
  %i2 = add.i32 %i, %one
  br hdr(%i2, %s2, %mn2, %mx2, %xr2)

exit(%rs: i32, %rmn: i32, %rmx: i32, %rxr: i32):
  %t0 = xor.i32 %rs, %rmn
  %t1 = xor.i32 %t0, %rmx
  %t2 = xor.i32 %t1, %rxr
  %out = sext.i64 %t2
  ret %out
}

func @doall_and_stats(%a: ptr, %out: ptr, %n: i32) -> i64 {
entry:
  %zero = iconst.i32 0
  %one = iconst.i32 1
  %three = iconst.i32 3
  %imin = iconst.i32 2147483647
  %imax = iconst.i32 -2147483648
  br hdr(%zero, %zero, %imin, %imax, %zero)

hdr(%i: i32, %s: i32, %mn: i32, %mx: i32, %pos: i32):
  %c = slt.i32 %i, %n
  br_if %c, body, exit(%s, %mn, %mx, %pos)

body:
  %i64 = zext.i64 %i
  %v = load_indexed.i32 %a, %i64, 4
  %w = mul.i32 %v, %three
  store_indexed.i32 %out, %i64, 4, %w
  %s2 = add.i32 %s, %v
  %lt = slt.i32 %v, %mn
  %mn2 = select.i32 %lt, %v, %mn
  %gt = sgt.i32 %v, %mx
  %mx2 = select.i32 %gt, %v, %mx
  %ispos = sgt.i32 %v, %zero
  %pos_inc = add.i32 %pos, %one
  %pos2 = select.i32 %ispos, %pos_inc, %pos
  %i2 = add.i32 %i, %one
  br hdr(%i2, %s2, %mn2, %mx2, %pos2)

exit(%rs: i32, %rmn: i32, %rmx: i32, %rpos: i32):
  %t0 = xor.i32 %rs, %rmn
  %t1 = xor.i32 %t0, %rmx
  %t2 = xor.i32 %t1, %rpos
  %res = sext.i64 %t2
  ret %res
}
)";
    auto mod = parse(mir);
    Function* f_stats = find_fn(*mod, "stats4");
    Function* f_combo = find_fn(*mod, "doall_and_stats");
    CHECK_EQ(parallelize_all(*f_stats), size_t{1});
    CHECK_EQ(parallelize_all(*f_combo), size_t{1});
    CHECK(calls_symbol(*f_stats, "brass_parallel_for_multi"));
    CHECK(calls_symbol(*f_combo, "brass_parallel_for_multi"));
    CHECK(verifies(*mod));

    std::vector<int32_t> a(512);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = static_cast<int32_t>((i * 197 + 31) % 503) - 250;
    }

    // Interpreter + JIT equivalence against untransformed IR on stats4 (including n=0, n=1).
    check_transform_preserves(
        mir, "stats4",
        [](Module& m) { parallelize_all(*find_fn(m, "stats4")); },
        {{ptr_arg(a.data()), i32(512), i32(17), i32(999), i32(-999), i32(0x1357)},
         {ptr_arg(a.data()), i32(1), i32(17), i32(999), i32(-999), i32(0x1357)},
         {ptr_arg(a.data()), i32(0), i32(17), i32(999), i32(-999), i32(0x1357)}});

    // JIT execution of combined DOALL + 4-way reduction, both disjoint and aliased (out == a).
    codegen::JitExecutionEngine jit(Target::host());
    REQUIRE(jit.compile_and_load(*mod));
    using ComboFn = int64_t (*)(int32_t*, int32_t*, int32_t);
    auto fn_combo = jit.get_function_ptr<ComboFn>("doall_and_stats");
    REQUIRE(fn_combo != nullptr);

    std::vector<int32_t> out(a.size(), 0);
    int32_t exp_sum = 0, exp_min = INT32_MAX, exp_max = INT32_MIN, exp_pos = 0;
    for (int32_t v : a) {
        exp_sum += v;
        if (v < exp_min) exp_min = v;
        if (v > exp_max) exp_max = v;
        if (v > 0) ++exp_pos;
    }
    const int64_t exp_res = static_cast<int64_t>(exp_sum ^ exp_min ^ exp_max ^ exp_pos);

    CHECK_EQ(fn_combo(a.data(), out.data(), static_cast<int32_t>(a.size())), exp_res);
    for (size_t i = 0; i < a.size(); ++i) CHECK_EQ(out[i], a[i] * 3);

    // Empty loop keeps reduction inits without touching out.
    CHECK_EQ(fn_combo(a.data(), out.data(), 0), static_cast<int64_t>(0 ^ INT32_MAX ^ INT32_MIN ^ 0));

    // Aliased call (out == a): runtime alias guard falls back to sequential cleanly.
    std::vector<int32_t> aliased = a;
    CHECK_EQ(fn_combo(aliased.data(), aliased.data(), static_cast<int32_t>(aliased.size())), exp_res);
    for (size_t i = 0; i < a.size(); ++i) CHECK_EQ(aliased[i], a[i] * 3);
}

TEST_CASE("Soundness - pure scalar math calls parallelize while impure/TLS/pointer calls are refused") {
    const char* mir = R"(
func @trig_map(%a: ptr, %out: ptr, %n: i64) -> void {
entry:
  %zero = iconst.i64 0
  %one = iconst.i64 1
  br hdr(%zero)

hdr(%i: i64):
  %c = slt.i64 %i, %n
  br_if %c, body, exit

body:
  %x = load_indexed.f64 %a, %i, 8
  %y = call.f64 @test_pure_poly(%x)
  store_indexed.f64 %out, %i, 8, %y
  %i2 = add.i64 %i, %one
  br hdr(%i2)

exit:
  ret
}

func @impure_map(%a: ptr, %out: ptr, %n: i64) -> void {
entry:
  %zero = iconst.i64 0
  %one = iconst.i64 1
  br hdr(%zero)

hdr(%i: i64):
  %c = slt.i64 %i, %n
  br_if %c, body, exit

body:
  %x = load_indexed.f64 %a, %i, 8
  %y = call.f64 @test_impure_fn(%x)
  store_indexed.f64 %out, %i, 8, %y
  %i2 = add.i64 %i, %one
  br hdr(%i2)

exit:
  ret
}

func @tls_refused(%out: ptr, %n: i64) -> void {
entry:
  %zero = iconst.i64 0
  %one = iconst.i64 1
  br hdr(%zero)

hdr(%i: i64):
  %c = slt.i64 %i, %n
  br_if %c, body, exit

body:
  %y = call.i64 @test_tls_like(%i)
  store_indexed.i64 %out, %i, 8, %y
  %i2 = add.i64 %i, %one
  br hdr(%i2)

exit:
  ret
}

func @ptr_pure_refused(%a: ptr, %out: ptr, %n: i64) -> void {
entry:
  %zero = iconst.i64 0
  %one = iconst.i64 1
  br hdr(%zero)

hdr(%i: i64):
  %c = slt.i64 %i, %n
  br_if %c, body, exit

body:
  %y = call.i64 @test_ptr_pure(%a)
  store_indexed.i64 %out, %i, 8, %y
  %i2 = add.i64 %i, %one
  br hdr(%i2)

exit:
  ret
}
)";
    auto mod = parse(mir);
    mod->add_symbol_role("test_pure_poly", SymbolRole::Pure);
    mod->add_symbol_role("test_tls_like", SymbolRole::Pure);
    mod->add_symbol_role("test_ptr_pure", SymbolRole::Pure);
    // test_impure_fn intentionally has NO SymbolRole::Pure.

    CHECK_EQ(parallelize_all(*find_fn(*mod, "trig_map")), size_t{1});
    CHECK_EQ(parallelize_all(*find_fn(*mod, "impure_map")), size_t{0});
    CHECK_EQ(parallelize_all(*find_fn(*mod, "tls_refused")), size_t{0});
    CHECK_EQ(parallelize_all(*find_fn(*mod, "ptr_pure_refused")), size_t{0});
    CHECK(verifies(*mod));

    codegen::JitExecutionEngine jit(Target::host());
    jit.register_external_symbol("test_pure_poly", reinterpret_cast<void*>(&test_pure_poly));
    jit.register_external_symbol("test_impure_fn", reinterpret_cast<void*>(&test_impure_fn));
    jit.register_external_symbol("test_tls_like", reinterpret_cast<void*>(&test_tls_like));
    jit.register_external_symbol("test_ptr_pure", reinterpret_cast<void*>(&test_ptr_pure));
    REQUIRE(jit.compile_and_load(*mod));

    using MapFn = void (*)(double*, double*, int64_t);
    auto fn_map = jit.get_function_ptr<MapFn>("trig_map");
    REQUIRE(fn_map != nullptr);

    std::vector<double> a(512), out(512, 0.0);
    for (size_t i = 0; i < a.size(); ++i) a[i] = static_cast<double>(i) * 0.01;
    fn_map(a.data(), out.data(), static_cast<int64_t>(a.size()));
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK_EQ(out[i], test_pure_poly(a[i]));
    }

    // Aliased in-place call (out == a) must fall back to sequential and match bit-for-bit.
    std::vector<double> aliased = a;
    fn_map(aliased.data(), aliased.data(), static_cast<int64_t>(aliased.size()));
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK_EQ(aliased[i], test_pure_poly(a[i]));
    }
}

TEST_CASE("Soundness - x64 ISel compare of constant zero against 32-bit and INT64_MIN immediates") {
    // Regression for operand-fold priority mismatch between analyze_function
    // and lower_comparison / append_fused_compare / lower_select when lhs is 0
    // and rhs is a fits-i32 constant (e.g. sle.i64 0, 2147483647) or INT64_MIN.
    const char* mir = R"(
func @cmp_zero_vs_imm(%x: i64) -> i64 {
entry:
  %z0 = iconst.i64 0
  %max32 = iconst.i64 2147483647
  %five = iconst.i64 5
  %min64 = iconst.i64 -9223372036854775808
  %v1 = sle.i64 %z0, %max32
  %v2 = sge.i64 %z0, %max32
  %v3 = eq.i64 %z0, %five
  %v4 = ne.i64 %z0, %five
  %c_sel1 = sle.i64 %z0, %max32
  %ten = iconst.i64 10
  %twenty = iconst.i64 20
  %s1 = select.i64 %c_sel1, %ten, %twenty
  %c_sel2 = eq.i64 %z0, %min64
  %s2 = select.i64 %c_sel2, %ten, %twenty
  %c_sel3 = eq.i64 %min64, %z0
  %s3 = select.i64 %c_sel3, %ten, %twenty
  %c_br1 = sge.i64 %x, %z0
  %c_br2 = sle.i64 %z0, %max32
  %c_br3 = ne.i64 %z0, %min64
  %a1 = and.i32 %c_br1, %c_br2
  %a2 = and.i32 %a1, %c_br3
  br_if %a2, taken, not_taken

taken:
  %e1 = zext.i64 %v1
  %e2 = zext.i64 %v2
  %e3 = zext.i64 %v3
  %e4 = zext.i64 %v4
  %sum0 = add.i64 %e1, %e2
  %sum1 = add.i64 %sum0, %e3
  %sum2 = add.i64 %sum1, %e4
  %sum3 = add.i64 %sum2, %s1
  %sum4 = add.i64 %sum3, %s2
  %sum5 = add.i64 %sum4, %s3
  ret %sum5

not_taken:
  %neg = iconst.i64 -1
  ret %neg
}
)";
    auto mod = parse(mir);
    REQUIRE(verifies(*mod));

    codegen::JitExecutionEngine jit(Target::host());
    REQUIRE(jit.compile_and_load(*mod));
    auto fn = jit.get_function_ptr<int64_t (*)(int64_t)>("cmp_zero_vs_imm");
    REQUIRE(fn != nullptr);

    // v1=1, v2=0, v3=0, v4=1, s1=10, s2=20, s3=20 -> 52 when x >= 0; -1 when x < 0.
    CHECK_EQ(fn(0), int64_t{52});
    CHECK_EQ(fn(42), int64_t{52});
    CHECK_EQ(fn(-1), int64_t{-1});
}

TEST_CASE("Soundness - strict IEEE-754 float min and max parallel reductions") {
    const char* mir = R"(
func @min_f64(%a: ptr, %n: i64, %init: f64) -> f64 {
entry:
  %zero = iconst.i64 0
  %one = iconst.i64 1
  br hdr(%zero, %init)

hdr(%i: i64, %mn: f64):
  %c = slt.i64 %i, %n
  br_if %c, body, exit(%mn)

body:
  %v = load_indexed.f64 %a, %i, 8
  %lt = slt.f64 %v, %mn
  %mn2 = select.f64 %lt, %v, %mn
  %i2 = add.i64 %i, %one
  br hdr(%i2, %mn2)

exit(%res: f64):
  ret %res
}

func @max_f64(%a: ptr, %n: i64, %init: f64) -> f64 {
entry:
  %zero = iconst.i64 0
  %one = iconst.i64 1
  br hdr(%zero, %init)

hdr(%i: i64, %mx: f64):
  %c = slt.i64 %i, %n
  br_if %c, body, exit(%mx)

body:
  %v = load_indexed.f64 %a, %i, 8
  %gt = sgt.f64 %v, %mx
  %mx2 = select.f64 %gt, %v, %mx
  %i2 = add.i64 %i, %one
  br hdr(%i2, %mx2)

exit(%res: f64):
  ret %res
}

func @minmax_pair(%a: ptr, %n: i64, %init_min: f64, %init_max: f64) -> f64 {
entry:
  %zero = iconst.i64 0
  %one = iconst.i64 1
  br hdr(%zero, %init_min, %init_max)

hdr(%i: i64, %mn: f64, %mx: f64):
  %c = slt.i64 %i, %n
  br_if %c, body, exit(%mn, %mx)

body:
  %v = load_indexed.f64 %a, %i, 8
  %lt = slt.f64 %v, %mn
  %mn2 = select.f64 %lt, %v, %mn
  %gt = sgt.f64 %v, %mx
  %mx2 = select.f64 %gt, %v, %mx
  %i2 = add.i64 %i, %one
  br hdr(%i2, %mn2, %mx2)

exit(%rmn: f64, %rmx: f64):
  %span = sub.f64 %rmx, %rmn
  ret %span
}

func @fp_sum_refused(%a: ptr, %n: i64) -> f64 {
entry:
  %zero = iconst.i64 0
  %one = iconst.i64 1
  %z = fconst.f64 0.0
  br hdr(%zero, %z)

hdr(%i: i64, %s: f64):
  %c = slt.i64 %i, %n
  br_if %c, body, exit(%s)

body:
  %v = load_indexed.f64 %a, %i, 8
  %s2 = add.f64 %s, %v
  %i2 = add.i64 %i, %one
  br hdr(%i2, %s2)

exit(%res: f64):
  ret %res
}

func @fp_nan_prop_refused(%a: ptr, %n: i64, %init: f64) -> f64 {
entry:
  %zero = iconst.i64 0
  %one = iconst.i64 1
  br hdr(%zero, %init)

hdr(%i: i64, %mn: f64):
  %c = slt.i64 %i, %n
  br_if %c, body, exit(%mn)

body:
  %v = load_indexed.f64 %a, %i, 8
  %ge = sge.f64 %v, %mn
  %mn2 = select.f64 %ge, %mn, %v
  %i2 = add.i64 %i, %one
  br hdr(%i2, %mn2)

exit(%res: f64):
  ret %res
}
)";
    auto mod = parse(mir);
    // Strict IEEE-754 float min/max parallelize WITHOUT allow_fp_reassociation.
    CHECK_EQ(parallelize_all(*find_fn(*mod, "min_f64")), size_t{1});
    CHECK_EQ(parallelize_all(*find_fn(*mod, "max_f64")), size_t{1});
    CHECK_EQ(parallelize_all(*find_fn(*mod, "minmax_pair")), size_t{1});
    CHECK(calls_symbol(*find_fn(*mod, "minmax_pair"), "brass_parallel_for_multi"));
    // FP sum and NaN-propagating select(v >= mn, mn, v) MUST stay refused.
    CHECK_EQ(parallelize_all(*find_fn(*mod, "fp_sum_refused")), size_t{0});
    CHECK_EQ(parallelize_all(*find_fn(*mod, "fp_nan_prop_refused")), size_t{0});
    CHECK(verifies(*mod));

    auto bits = [](double d) -> uint64_t {
        uint64_t u = 0;
        std::memcpy(&u, &d, sizeof(u));
        return u;
    };

    codegen::JitExecutionEngine jit(Target::host());
    REQUIRE(jit.compile_and_load(*mod));
    using F1 = double (*)(double*, int64_t, double);
    using F2 = double (*)(double*, int64_t, double, double);
    auto fmin = jit.get_function_ptr<F1>("min_f64");
    auto fmax = jit.get_function_ptr<F1>("max_f64");
    auto fpair = jit.get_function_ptr<F2>("minmax_pair");
    REQUIRE(fmin && fmax && fpair);

    const double inf = std::numeric_limits<double>::infinity();
    const double qnan = std::numeric_limits<double>::quiet_NaN();

    std::vector<double> data(512);
    for (size_t i = 0; i < data.size(); ++i) data[i] = std::sin(static_cast<double>(i) * 0.1) * 50.0;
    data[77] = qnan;
    data[333] = qnan;
    double ref_min = inf, ref_max = -inf;
    for (double v : data) {
        if (v < ref_min) ref_min = v;
        if (v > ref_max) ref_max = v;
    }
    CHECK_EQ(bits(fmin(data.data(), 512, inf)), bits(ref_min));
    CHECK_EQ(bits(fmax(data.data(), 512, -inf)), bits(ref_max));
    CHECK_EQ(bits(fpair(data.data(), 512, inf, -inf)), bits(ref_max - ref_min));

    // NaN init stays NaN; empty loop preserves init verbatim.
    CHECK(std::isnan(fmin(data.data(), 512, qnan)));
    CHECK(std::isnan(fmax(data.data(), 512, qnan)));
    CHECK_EQ(bits(fmin(data.data(), 0, -0.0)), bits(-0.0));
    CHECK_EQ(bits(fmax(data.data(), 0, 12.25)), bits(12.25));

    // Sign-of-zero ordering: earliest zero must win across static contiguous slices.
    std::vector<double> pos_first(512, 1.0);
    pos_first[60] = +0.0;
    pos_first[440] = -0.0;
    std::vector<double> neg_first(512, 1.0);
    neg_first[60] = -0.0;
    neg_first[440] = +0.0;
    CHECK_EQ(bits(fmin(pos_first.data(), 512, inf)), bits(+0.0));
    CHECK_EQ(bits(fmin(neg_first.data(), 512, inf)), bits(-0.0));

    std::vector<double> max_pos_first(512, -1.0);
    max_pos_first[60] = +0.0;
    max_pos_first[440] = -0.0;
    std::vector<double> max_neg_first(512, -1.0);
    max_neg_first[60] = -0.0;
    max_neg_first[440] = +0.0;
    CHECK_EQ(bits(fmax(max_pos_first.data(), 512, -inf)), bits(+0.0));
    CHECK_EQ(bits(fmax(max_neg_first.data(), 512, -inf)), bits(-0.0));

    // Interpreter + JIT equivalence check on minmax_pair (including n=0, n=1).
    check_transform_preserves(
        mir, "minmax_pair",
        [](Module& m) { parallelize_all(*find_fn(m, "minmax_pair")); },
        {{ptr_arg(data.data()), i64(512), RuntimeValue::from_f64(inf), RuntimeValue::from_f64(-inf)},
         {ptr_arg(data.data()), i64(1), RuntimeValue::from_f64(inf), RuntimeValue::from_f64(-inf)},
         {ptr_arg(data.data()), i64(0), RuntimeValue::from_f64(5.0), RuntimeValue::from_f64(12.0)}});
}

TEST_CASE("Soundness - step-4 RGBA loop RCV + 2D interleaved RGBA auto-parallelization") {
    const char* mir = R"(
func @rgba_2d(%src: ptr, %dst: ptr, %w: i32, %h: i32) -> i32 {
entry:
  %c1 = iconst.i32 1
  %c2 = iconst.i32 2
  %c3 = iconst.i32 3
  %c4 = iconst.i32 4
  %c255 = iconst.i32 255
  %h1 = sub.i32 %h, %c1
  %w1 = sub.i32 %w, %c1
  br y_hdr(%c1)

y_hdr(%y: i32):
  %yc = slt.i32 %y, %h1
  br_if %yc, y_body, done

y_body:
  %yw = mul.i32 %y, %w
  br x_hdr(%c1)

x_hdr(%x: i32):
  %xc = slt.i32 %x, %w1
  br_if %xc, x_body, y_latch

x_body:
  %px = add.i32 %yw, %x
  %p = mul.i32 %px, %c4
  %p1 = add.i32 %p, %c1
  %p2 = add.i32 %p, %c2
  %p3 = add.i32 %p, %c3
  %p64 = zext.i64 %p
  %p164 = zext.i64 %p1
  %p264 = zext.i64 %p2
  %p364 = zext.i64 %p3
  %r8 = load_indexed.i8 %src, %p64, 1
  %g8 = load_indexed.i8 %src, %p164, 1
  %b8 = load_indexed.i8 %src, %p264, 1
  %r64 = zext.i64 %r8
  %g64 = zext.i64 %g8
  %b64 = zext.i64 %b8
  %r = trunc.i32 %r64
  %g = trunc.i32 %g64
  %b = trunc.i32 %b64
  %s0 = add.i32 %r, %g
  %s1 = add.i32 %s0, %b
  %avg = ashr.i32 %s1, %c2
  store_indexed.i8 %dst, %p64, 1, %avg
  store_indexed.i8 %dst, %p164, 1, %avg
  store_indexed.i8 %dst, %p264, 1, %avg
  store_indexed.i8 %dst, %p364, 1, %c255
  %xn = add.i32 %x, %c1
  br x_hdr(%xn)

y_latch:
  %yn = add.i32 %y, %c1
  br y_hdr(%yn)

done:
  %res8 = load.i8 %dst, 0
  %res64 = zext.i64 %res8
  %res = trunc.i32 %res64
  ret %res
}
)";
    auto mod = parse(mir);
    Function* fn = find_fn(*mod, "rgba_2d");
    REQUIRE(parallelize_all(*fn) >= 1);
    CHECK(calls_symbol(*fn, "brass_parallel_for"));
    DiagnosticReporter diag;
    if (!verify_module(*mod, &diag)) {
        for (const auto& d : diag.diagnostics()) std::cerr << "verify: " << d.message << "\n";
        REQUIRE(false);
    }

    constexpr int32_t W = 64, H = 64;
    std::vector<uint8_t> src(W * H * 4), dst(W * H * 4, 0), ref(W * H * 4, 0);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>((i * 37) & 255);
    for (int32_t y = 1; y < H - 1; ++y) {
        for (int32_t x = 1; x < W - 1; ++x) {
            int32_t p = (y * W + x) * 4;
            int32_t r = src[p];
            int32_t g = src[p + 1];
            int32_t b = src[p + 2];
            uint8_t avg = static_cast<uint8_t>((r + g + b) >> 2);
            ref[p] = ref[p + 1] = ref[p + 2] = avg;
            ref[p + 3] = 255;
        }
    }
    codegen::JitExecutionEngine jit(Target::host());
    REQUIRE(jit.compile_and_load(*mod));
    auto f = jit.get_function_ptr<int32_t (*)(uint8_t*, uint8_t*, int32_t, int32_t)>("rgba_2d");
    REQUIRE(f != nullptr);
    f(src.data(), dst.data(), W, H);
    CHECK(dst == ref);
}

// The address of an object's elements, made from its tagged value before the
// loop and used after it, stays good: nothing collects while the kernels run.
TEST_CASE("Soundness - an object's address outlives a parallelized loop") {
    const char* mir = R"(
func @fill_then_read(%obj: tagged, %n: i32, %v: i64) -> i64 {
entry:
  %zero = iconst.i32 0
  %one = iconst.i32 1
  %bits = bitcast.i64.tagged %obj
  %mask = iconst.i64 281474976710655
  %a = and.i64 %bits, %mask
  br hdr(%zero)

hdr(%i: i32):
  %c = slt.i32 %i, %n
  br_if %c, body, exit

body:
  store_indexed.i64 %a, %i, 8, %v
  %i2 = add.i32 %i, %one
  br hdr(%i2)

exit:
  %r = load.i64 %a, 0
  ret %r
}
)";
    auto mod = parse(mir);
    Function* fn = mod->get_function("fill_then_read");
    REQUIRE(fn);
    CHECK(verify_module(*mod, nullptr));
    CHECK(parallelize_all(*fn) == 1);
    CHECK(calls_symbol(*fn, "brass_parallel_for"));
    DiagnosticReporter diag;
    if (!verify_module(*mod, &diag)) std::cerr << diag.format_all() << "\n";
    CHECK(diag.format_all().empty());
}
