// Negative and shape tests for DOALL auto-parallelization and 2-D loop
// tiling. Each case is a shape the old transforms miscompiled (lost
// reduction inits, unmapped exit arguments, ignored body control flow, wrong
// step handling) or must refuse (carried dependences, an accumulator read
// outside its update). Every case also checks the answer on the interpreter
// and the JIT against the untransformed program.

#include "soundness_helpers.hpp"
#include <brass/mir/dominators.hpp>
#include <brass/mir/loop_opt.hpp>
#include <brass/mir/loop_parallel.hpp>
#include <brass/mir/loop_tile.hpp>
#include <brass/object/object_writer.hpp>
#include <brass/codegen/jit_exec.hpp>
#include <numeric>

using namespace soundness;

namespace {

// Runs the parallelizer until it stops finding loops (it takes one per call).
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

void parallelize_module(Module& m, std::string_view name) {
    parallelize_all(*find_fn(m, name));
}

bool tile(Function& fn) {
    fn.rebuild_cfg_predecessors();
    DominatorTree dom(fn);
    return loop_tile_pass(fn, dom);
}

RuntimeValue ptr_arg(void* p) {
    return RuntimeValue::from_ptr(reinterpret_cast<uintptr_t>(p));
}

} // namespace

// ---------------------------------------------------------------------------
// Auto-parallelization
// ---------------------------------------------------------------------------

// Fuzz seed 1's shape: a reduction with a non-zero start, a loop-invariant
// header parameter passed to the exit, and the final IV read after the loop.
TEST_CASE("Soundness - parallel reduction keeps its init, exit arguments and final IV") {
    const char* mir = R"(
func @p(%a: ptr, %n: i64, %k: i64) -> i64 {
entry:
  %zero = iconst.i64 0
  %init = iconst.i64 1000
  br hdr(%zero, %init, %k)

hdr(%i: i64, %s: i64, %inv: i64):
  %c = slt.i64 %i, %n
  br_if %c, body, exit(%s, %inv)

body:
  %v = load_indexed.i64 %a, %i, 8
  %s2 = add.i64 %s, %v
  %one = iconst.i64 1
  %i2 = add.i64 %i, %one
  br hdr(%i2, %s2, %inv)

exit(%r: i64, %q: i64):
  %m = mul.i64 %r, %q
  %t = add.i64 %m, %i
  ret %t
}
)";
    auto mod = parse(mir);
    CHECK_EQ(parallelize_all(*find_fn(*mod, "p")), size_t{1});
    CHECK(verifies(*mod));

    std::vector<int64_t> buf(64);
    std::iota(buf.begin(), buf.end(), int64_t{-20});
    check_transform_preserves(mir, "p", [](Module& m) { parallelize_module(m, "p"); },
                              {{ptr_arg(buf.data()), i64(64), i64(3)},
                               {ptr_arg(buf.data()), i64(7), i64(-5)},
                               {ptr_arg(buf.data()), i64(1), i64(2)},
                               {ptr_arg(buf.data()), i64(0), i64(9)},
                               {ptr_arg(buf.data()), i64(-4), i64(9)}});
}

// An i32 sum that wraps: the partial sums are combined in 64 bits by the
// runtime and must come back as the wrapped 32-bit answer.
TEST_CASE("Soundness - parallel i32 reduction wraps like the sequential loop") {
    const char* mir = R"(
func @p(%a: ptr, %n: i64) -> i64 {
entry:
  %zero = iconst.i64 0
  %init = iconst.i32 2147483000
  br hdr(%zero, %init)

hdr(%i: i64, %s: i32):
  %c = slt.i64 %i, %n
  br_if %c, body, exit

body:
  %v = load_indexed.i32 %a, %i, 4
  %s2 = add.i32 %s, %v
  %one = iconst.i64 1
  %i2 = add.i64 %i, %one
  br hdr(%i2, %s2)

exit:
  %r = sext.i64 %s
  ret %r
}
)";
    auto mod = parse(mir);
    CHECK_EQ(parallelize_all(*find_fn(*mod, "p")), size_t{1});
    CHECK(verifies(*mod));

    std::vector<int32_t> buf(100);
    for (size_t k = 0; k < buf.size(); ++k) buf[k] = static_cast<int32_t>(k * 7919 + 1000);
    check_transform_preserves(mir, "p", [](Module& m) { parallelize_module(m, "p"); },
                              {{ptr_arg(buf.data()), i64(100)},
                               {ptr_arg(buf.data()), i64(3)},
                               {ptr_arg(buf.data()), i64(0)}});
}

// A body with its own branches: every block of the body goes into the kernel.
TEST_CASE("Soundness - parallel loop with a branching body runs every path") {
    const char* mir = R"(
func @p(%a: ptr, %n: i64) -> i64 {
entry:
  %zero = iconst.i64 0
  %one = iconst.i64 1
  %three = iconst.i64 3
  br hdr(%zero)

hdr(%i: i64):
  %c = slt.i64 %i, %n
  br_if %c, body, sum_hdr(%zero, %zero)

body:
  %odd = and.i64 %i, %one
  %isodd = ne.i64 %odd, %zero
  br_if %isodd, odd_bb, even_bb

odd_bb:
  %x = mul.i64 %i, %three
  store_indexed.i64 %a, %i, 8, %x
  br latch

even_bb:
  %y = sub.i64 %zero, %i
  store_indexed.i64 %a, %i, 8, %y
  br latch

latch:
  %i2 = add.i64 %i, %one
  br hdr(%i2)

sum_hdr(%k: i64, %s: i64):
  %c2 = slt.i64 %k, %n
  br_if %c2, sum_body, done

sum_body:
  %v = load_indexed.i64 %a, %k, 8
  %w = mul.i64 %v, %k
  %s2 = add.i64 %s, %w
  %k2 = add.i64 %k, %one
  br sum_hdr(%k2, %s2)

done:
  ret %s
}
)";
    auto mod = parse(mir);
    Function* fn = find_fn(*mod, "p");
    CHECK_EQ(parallelize_all(*fn), size_t{2});
    CHECK_EQ(count_opcode(*fn, Opcode::store_indexed), size_t{0}); // both stores moved into a kernel
    CHECK(verifies(*mod));

    std::vector<int64_t> buf(50, 0);
    check_transform_preserves(mir, "p", [](Module& m) { parallelize_module(m, "p"); },
                              {{ptr_arg(buf.data()), i64(50)},
                               {ptr_arg(buf.data()), i64(9)},
                               {ptr_arg(buf.data()), i64(1)}});
}

// Step 3 against a limit known only at run time: iteration k is IV 3k, and
// the trip count is ceil(n / 3).
TEST_CASE("Soundness - parallel loop with a step above one visits the same indices") {
    const char* mir = R"(
func @p(%a: ptr, %n: i64) -> i64 {
entry:
  %zero = iconst.i64 0
  %one = iconst.i64 1
  %three = iconst.i64 3
  br hdr(%zero)

hdr(%i: i64):
  %c = slt.i64 %i, %n
  br_if %c, body, sum_hdr(%zero, %zero)

body:
  %x = add.i64 %i, %one
  store_indexed.i64 %a, %i, 8, %x
  %i2 = add.i64 %i, %three
  br hdr(%i2)

sum_hdr(%k: i64, %s: i64):
  %c2 = slt.i64 %k, %n
  br_if %c2, sum_body, done

sum_body:
  %v = load_indexed.i64 %a, %k, 8
  %w = mul.i64 %v, %k
  %s2 = add.i64 %s, %w
  %k2 = add.i64 %k, %one
  br sum_hdr(%k2, %s2)

done:
  ret %s
}
)";
    auto mod = parse(mir);
    Function* fn = find_fn(*mod, "p");
    // The limit is not known, so the parallel dispatch is guarded against IV
    // wrap-around and the sequential loop stays behind as the fallback. That
    // leaves the sum loop with two entries (no preheader); it stays serial.
    CHECK_EQ(parallelize_all(*fn), size_t{1});
    size_t kernel_stores = 0;
    for (Function* f : mod->functions()) {
        if (f != fn && f->name().find("_par_k_") != std::string_view::npos) {
            kernel_stores += count_opcode(*f, Opcode::store_indexed);
        }
    }
    CHECK_EQ(kernel_stores, size_t{1});
    CHECK(verifies(*mod));

    std::vector<int64_t> buf(64, 0);
    check_transform_preserves(mir, "p", [](Module& m) { parallelize_module(m, "p"); },
                              {{ptr_arg(buf.data()), i64(64)},
                               {ptr_arg(buf.data()), i64(10)},
                               {ptr_arg(buf.data()), i64(2)},
                               {ptr_arg(buf.data()), i64(0)}});
}

// a[i + 1] = a[i] + 1 carries a value from each iteration to the next.
TEST_CASE("Soundness - parallelization keeps a loop with a carried dependence") {
    const char* mir = R"(
func @p(%a: ptr, %n: i64) -> i64 {
entry:
  %zero = iconst.i64 0
  %one = iconst.i64 1
  br hdr(%zero)

hdr(%i: i64):
  %c = slt.i64 %i, %n
  br_if %c, body, done

body:
  %v = load_indexed.i64 %a, %i, 8
  %v1 = add.i64 %v, %one
  %i2 = add.i64 %i, %one
  store_indexed.i64 %a, %i2, 8, %v1
  br hdr(%i2)

done:
  %last = load_indexed.i64 %a, %n, 8
  ret %last
}
)";
    auto mod = parse(mir);
    CHECK_EQ(parallelize_all(*find_fn(*mod, "p")), size_t{0});

    std::vector<int64_t> buf(40, 5);
    check_transform_preserves(mir, "p", [](Module& m) { parallelize_module(m, "p"); },
                              {{ptr_arg(buf.data()), i64(30)}});
}

// The accumulator is stored every iteration (a prefix sum), so its
// per-iteration value matters and the loop is not a reduction.
TEST_CASE("Soundness - parallelization keeps a loop that reads its accumulator elsewhere") {
    const char* mir = R"(
func @p(%a: ptr, %n: i64) -> i64 {
entry:
  %zero = iconst.i64 0
  %one = iconst.i64 1
  br hdr(%zero, %zero)

hdr(%i: i64, %s: i64):
  %c = slt.i64 %i, %n
  br_if %c, body, done

body:
  %sq = mul.i64 %i, %i
  store_indexed.i64 %a, %i, 8, %s
  %s2 = add.i64 %s, %sq
  %i2 = add.i64 %i, %one
  br hdr(%i2, %s2)

done:
  %last = load_indexed.i64 %a, %zero, 8
  %r = add.i64 %s, %last
  ret %r
}
)";
    auto mod = parse(mir);
    CHECK_EQ(parallelize_all(*find_fn(*mod, "p")), size_t{0});

    std::vector<int64_t> buf(40, 0);
    check_transform_preserves(mir, "p", [](Module& m) { parallelize_module(m, "p"); },
                              {{ptr_arg(buf.data()), i64(40)}});
}

// ---------------------------------------------------------------------------
// 2-D tiling
// ---------------------------------------------------------------------------

// Row i reads row i - 1 one column to the right (a[i*n + j - (n - 1)]
// is a[i-1][j+1]): inside a tile, (i, j)
// would run before (i - 1, j + 1) when j + 1 falls in the next column tile.
TEST_CASE("Soundness - tiling keeps a nest that reads the previous row") {
    const char* mir = R"(
func @t(%a: ptr, %n: i64) -> i64 {
bb0:
  %zero = iconst.i64 0
  %one = iconst.i64 1
  %m = sub.i64 %n, %one
  br bb1(%one)

bb1(%i: i64):
  %c = slt.i64 %i, %n
  br_if %c, bb2, bb6(%zero, %zero)

bb2:
  br bb3(%zero)

bb3(%j: i64):
  %c2 = slt.i64 %j, %m
  br_if %c2, bb4, bb5

bb4:
  %row = mul.i64 %i, %n
  %dst = add.i64 %row, %j
  %src = sub.i64 %dst, %m
  %v = load_indexed.i64 %a, %src, 8
  %v1 = add.i64 %v, %one
  store_indexed.i64 %a, %dst, 8, %v1
  %jn = add.i64 %j, %one
  br bb3(%jn)

bb5:
  %in = add.i64 %i, %one
  br bb1(%in)

bb6(%k: i64, %sum: i64):
  %lim = mul.i64 %n, %n
  %c3 = slt.i64 %k, %lim
  br_if %c3, bb7, bb8

bb7:
  %x = load_indexed.i64 %a, %k, 8
  %w = mul.i64 %x, %k
  %s2 = add.i64 %sum, %w
  %kn = add.i64 %k, %one
  br bb6(%kn, %s2)

bb8:
  ret %sum
}
)";
    auto mod = parse(mir);
    CHECK(!tile(*find_fn(*mod, "t")));

    std::vector<int64_t> buf(40 * 40);
    for (size_t k = 0; k < buf.size(); ++k) buf[k] = static_cast<int64_t>(k * 7);
    check_transform_preserves(mir, "t", [](Module& m) { tile(*find_fn(m, "t")); },
                              {{ptr_arg(buf.data()), i64(40)}});
}

// The outer IV leaves the nest as an exit argument; after tiling it must
// still be the final row count, with partial tiles at both edges.
TEST_CASE("Soundness - tiling keeps the outer IV's final value and partial tiles") {
    const char* mir = R"(
func @t(%a: ptr, %n: i64) -> i64 {
bb0:
  %zero = iconst.i64 0
  %one = iconst.i64 1
  br bb1(%zero)

bb1(%i: i64):
  %c = slt.i64 %i, %n
  br_if %c, bb2, bb6(%zero, %i)

bb2:
  br bb3(%zero)

bb3(%j: i64):
  %c2 = slt.i64 %j, %n
  br_if %c2, bb4, bb5

bb4:
  %row = mul.i64 %i, %n
  %rm = add.i64 %row, %j
  %x = mul.i64 %i, %j
  %y = add.i64 %x, %i
  store_indexed.i64 %a, %rm, 8, %y
  %jn = add.i64 %j, %one
  br bb3(%jn)

bb5:
  %in = add.i64 %i, %one
  br bb1(%in)

bb6(%k: i64, %sum: i64):
  %lim = mul.i64 %n, %n
  %c3 = slt.i64 %k, %lim
  br_if %c3, bb7, bb8

bb7:
  %v = load_indexed.i64 %a, %k, 8
  %w = mul.i64 %v, %k
  %s2 = add.i64 %sum, %w
  %kn = add.i64 %k, %one
  br bb6(%kn, %s2)

bb8:
  ret %sum
}
)";
    auto mod = parse(mir);
    CHECK(tile(*find_fn(*mod, "t")));
    CHECK(verifies(*mod));

    std::vector<int64_t> buf(40 * 40, 0);
    check_transform_preserves(mir, "t", [](Module& m) { tile(*find_fn(m, "t")); },
                              {{ptr_arg(buf.data()), i64(40)},
                               {ptr_arg(buf.data()), i64(17)},
                               {ptr_arg(buf.data()), i64(1)},
                               {ptr_arg(buf.data()), i64(0)}});
}

// 2D row-disjoint stencil with runtime row-disjointness & non-aliasing guards:
// runs parallel on disjoint buffers and falls back cleanly to sequential when
// dst aliases or overlaps src (Gauss-Seidel order).
TEST_CASE("Soundness - 2D row-disjoint parallel loop guards aliasing and overlap") {
    const char* mir = R"(
func @stencil(%src: ptr, %dst: ptr, %w: i32, %h: i32) -> i64 {
entry:
  %one = iconst.i32 1
  %hm1 = sub.i32 %h, %one
  %wm1 = sub.i32 %w, %one
  br y_hdr(%one)

y_hdr(%y: i32):
  %yc = slt.i32 %y, %hm1
  br_if %yc, y_body, done

y_body:
  %row = mul.i32 %y, %w
  br x_hdr(%one)

x_hdr(%x: i32):
  %xc = slt.i32 %x, %wm1
  br_if %xc, x_body, y_latch

x_body:
  %idx = add.i32 %row, %x
  %up = sub.i32 %idx, %w
  %dn = add.i32 %idx, %w
  %idx64 = zext.i64 %idx
  %up64 = zext.i64 %up
  %dn64 = zext.i64 %dn
  %v0 = load_indexed.i64 %src, %idx64, 8
  %v1 = load_indexed.i64 %src, %up64, 8
  %v2 = load_indexed.i64 %src, %dn64, 8
  %s1 = add.i64 %v0, %v1
  %s2 = add.i64 %s1, %v2
  store_indexed.i64 %dst, %idx64, 8, %s2
  %xn = add.i32 %x, %one
  br x_hdr(%xn)

y_latch:
  %yn = add.i32 %y, %one
  br y_hdr(%yn)

done:
  %k0 = iconst.i64 0
  %z0 = iconst.i64 0
  %n64 = sext.i64 %w
  %h64 = sext.i64 %h
  %tot = mul.i64 %n64, %h64
  br sum_hdr(%k0, %z0)

sum_hdr(%k: i64, %acc: i64):
  %sc = slt.i64 %k, %tot
  br_if %sc, sum_body, fin

sum_body:
  %dv = load_indexed.i64 %dst, %k, 8
  %k1 = iconst.i64 1
  %kp = add.i64 %k, %k1
  %wt = mul.i64 %dv, %kp
  %acc2 = add.i64 %acc, %wt
  br sum_hdr(%kp, %acc2)

fin:
  ret %acc
}
)";
    auto mod = parse(mir);
    Function* fn = find_fn(*mod, "stencil");
    CHECK(parallelize_all(*fn) >= size_t{1});
    CHECK(verifies(*mod));

    bool found_kernel = false;
    for (Function* f : mod->functions()) {
        if (f && f->name().find("_par_k_") != std::string_view::npos) found_kernel = true;
    }
    CHECK(found_kernel);

    constexpr int32_t W = 24, H = 24;
    auto run_case = [&](bool same_buf, size_t overlap_shift) {
        std::vector<int64_t> backing(static_cast<size_t>(W * H * 2 + 8), 0);
        for (size_t i = 0; i < static_cast<size_t>(W * H); ++i) backing[i] = static_cast<int64_t>((i * 17 + 3) % 29);
        std::vector<int64_t> ref_backing = backing;

        int64_t* src_p = backing.data();
        int64_t* dst_p = same_buf ? backing.data()
                                  : (overlap_shift ? backing.data() + overlap_shift : backing.data() + W * H);
        int64_t* ref_src = ref_backing.data();
        int64_t* ref_dst = same_buf ? ref_backing.data()
                                    : (overlap_shift ? ref_backing.data() + overlap_shift : ref_backing.data() + W * H);

        // Reference sequential execution
        for (int32_t y = 1; y < H - 1; ++y) {
            for (int32_t x = 1; x < W - 1; ++x) {
                const int32_t idx = y * W + x;
                ref_dst[idx] = ref_src[idx] + ref_src[idx - W] + ref_src[idx + W];
            }
        }
        int64_t expected = 0;
        for (int64_t k = 0; k < static_cast<int64_t>(W * H); ++k) expected += ref_dst[k] * (k + 1);

        auto m2 = parse(mir);
        parallelize_module(*m2, "stencil");
        codegen::JitExecutionEngine jit(Target::host());
        REQUIRE(jit.compile_and_load(*m2));
        using Fn = int64_t (*)(int64_t*, int64_t*, int32_t, int32_t);
        auto compiled = jit.get_function_ptr<Fn>("stencil");
        REQUIRE(compiled != nullptr);
        CHECK_EQ(compiled(src_p, dst_p, W, H), expected);
    };

    run_case(/*same_buf=*/false, /*overlap_shift=*/0); // disjoint -> parallel
    run_case(/*same_buf=*/true, /*overlap_shift=*/0);  // dst == src -> seq fallback
    run_case(/*same_buf=*/false, /*overlap_shift=*/1); // shifted overlap -> seq fallback
}

// Parallel kernel outlined inside a module using pinned_tls_register +
// pinned_constants must execute cleanly on worker threads (which do not hold
// a host TLS block in R13/X28) and ModuleCompiler must emit its companion.
TEST_CASE("Soundness - parallel kernel is TLS-safe and emitted by ModuleCompiler mir_pipe") {
    const char* mir = R"(
func @fill(%a: ptr, %n: i64) -> i64 {
entry:
  %zero = iconst.i64 0
  %one = iconst.i64 1
  %k = iconst.i64 123456789012345
  br hdr(%zero)

hdr(%i: i64):
  %c = slt.i64 %i, %n
  br_if %c, body, done

body:
  %v = add.i64 %i, %k
  store_indexed.i64 %a, %i, 8, %v
  %i2 = add.i64 %i, %one
  br hdr(%i2)

done:
  ret %n
}
)";
    auto mod = parse(mir);
    mod->set_pinned_tls_register(true);
    mod->add_pinned_constant(123456789012345LL, 16);

    // 1. ModuleCompiler with mir_pipe emits both @fill and its @_par_k_ companion.
    LoopOptOptions lo;
    lo.enable_parallel_loops = true;
    lo.parallel_threshold = 1;
    Pipeline pipe = loop_pipeline(lo);
    object::ModuleCompiler mc(Target::host());
    mc.set_mir_pipeline(&pipe, "test_par");
    object::ObjectFile obj = mc.compile(*mod);
    bool saw_fill = false, saw_par_k = false;
    for (const auto& sym : obj.symbols) {
        if (sym.name == "fill") saw_fill = true;
        if (sym.name.find("fill_par_k_") != std::string::npos) saw_par_k = true;
    }
    CHECK(saw_fill);
    CHECK(saw_par_k);

    // 2. JIT execution on worker threads with zero TLS setup produces exact results.
    auto mod2 = parse(mir);
    mod2->set_pinned_tls_register(true);
    mod2->add_pinned_constant(123456789012345LL, 16);
    CHECK_EQ(parallelize_all(*find_fn(*mod2, "fill")), size_t{1});
    CHECK(verifies(*mod2));
    codegen::JitExecutionEngine jit(Target::host());
    REQUIRE(jit.compile_and_load(*mod2));
    using FillFn = int64_t (*)(int64_t*, int64_t);
    auto fn = jit.get_function_ptr<FillFn>("fill");
    REQUIRE(fn != nullptr);
    std::vector<int64_t> buf(256, 0);
    CHECK_EQ(fn(buf.data(), 256), int64_t{256});
    for (int64_t i = 0; i < 256; ++i) {
        CHECK_EQ(buf[static_cast<size_t>(i)], i + 123456789012345LL);
    }
}

// Nested 2D integer sum reduction with a bounded inner-loop addend:
// `range_check_version` eliminates `sadd_overflow.i32` on the overflow-free
// fast copy, and `auto_parallelize_function` parallelizes the outer loop as
// a nested SumI64 reduction while preserving exact answers across sizes.
TEST_CASE("Soundness - nested 2D integer sum reduction parallelizes with overflow guard") {
    const char* mir = R"(
func @nested_sum(%size: i32, %max_it: i32) -> i64 {
entry:
  %zero = iconst.i32 0
  %one = iconst.i32 1
  br y_hdr(%zero, %zero)

y_hdr(%acc: i32, %y: i32):
  %yc = slt.i32 %y, %size
  br_if %yc, y_body, done

y_body:
  br x_hdr(%acc, %zero)

x_hdr(%xacc: i32, %x: i32):
  %xc = slt.i32 %x, %size
  br_if %xc, x_body, y_latch

x_body:
  br it_hdr(%zero)

it_hdr(%it: i32):
  %ic = slt.i32 %it, %max_it
  br_if %ic, it_body, after_it

it_body:
  %sum_xy = add.i32 %x, %y
  %cut = add.i32 %sum_xy, %one
  %hit = sge.i32 %it, %cut
  br_if %hit, after_it, it_latch

it_latch:
  %it2 = add.i32 %it, %one
  br it_hdr(%it2)

after_it:
  %ovf = sadd_overflow.i32 %xacc, %it
  %ovf1 = and.i32 %ovf, %one
  br_if %ovf1, deopt_bb, x_latch

deopt_bb cold:
  unreachable

x_latch:
  %xacc2 = add.i32 %xacc, %it
  %x2 = add.i32 %x, %one
  br x_hdr(%xacc2, %x2)

y_latch:
  %y2 = add.i32 %y, %one
  br y_hdr(%xacc, %y2)

done:
  %res = sext.i64 %acc
  ret %res
}
)";
    auto mod = parse(mir);
    LoopOptOptions lo;
    lo.enable_bce = true;
    lo.enable_parallel_loops = true;
    lo.parallel_threshold = 1;
    Pipeline pipe = loop_pipeline(lo);
    PipelineRunOptions ro;
    ro.threads = 1;
    run_pipeline(*mod, pipe, {}, ro);
    CHECK(verifies(*mod));

    bool saw_par_k = false;
    for (Function* f : mod->functions()) {
        if (f && f->name().find("_par_k_") != std::string_view::npos) saw_par_k = true;
    }
    CHECK(saw_par_k);

    codegen::JitExecutionEngine jit(Target::host());
    REQUIRE(jit.compile_and_load(*mod));
    using SumFn = int64_t (*)(int32_t, int32_t);
    auto compiled = jit.get_function_ptr<SumFn>("nested_sum");
    REQUIRE(compiled != nullptr);

    auto ref_sum = [](int32_t size, int32_t max_it) -> int64_t {
        int32_t acc = 0;
        for (int32_t y = 0; y < size; ++y) {
            for (int32_t x = 0; x < size; ++x) {
                int32_t it = 0;
                while (it < max_it && it < x + y + 1) ++it;
                acc += it;
            }
        }
        return static_cast<int64_t>(acc);
    };

    CHECK_EQ(compiled(64, 50), ref_sum(64, 50));
    CHECK_EQ(compiled(17, 25), ref_sum(17, 25));
    CHECK_EQ(compiled(1, 10), ref_sum(1, 10));
    CHECK_EQ(compiled(0, 10), int64_t{0});
    CHECK_EQ(compiled(10, 0), int64_t{0});
    CHECK_EQ(compiled(-5, 10), int64_t{0});
}

// Signed integer min/max and bitwise and/or/xor reductions (including i32 with
// empty trip count n=0 where INT64_MAX/MIN must NOT leak via trunc_i32), plus
// inclusive `sle` bounds and conditional `if (cond) acc += 1` reductions.
TEST_CASE("Soundness - min/max/bitwise/conditional reductions and inclusive sle loops") {
    const char* mir = R"(
func @min_i32(%a: ptr, %n: i32, %init: i32) -> i64 {
entry:
  %zero = iconst.i32 0
  %one = iconst.i32 1
  br hdr(%zero, %init)
hdr(%i: i32, %acc: i32):
  %c = slt.i32 %i, %n
  br_if %c, body, done
body:
  %i64 = zext.i64 %i
  %v = load_indexed.i32 %a, %i64, 4
  %lt = slt.i32 %v, %acc
  %acc2 = select.i32 %lt, %v, %acc
  %in = add.i32 %i, %one
  br hdr(%in, %acc2)
done:
  %r = sext.i64 %acc
  ret %r
}

func @max_i32(%a: ptr, %n: i32, %init: i32) -> i64 {
entry:
  %zero = iconst.i32 0
  %one = iconst.i32 1
  br hdr(%zero, %init)
hdr(%i: i32, %acc: i32):
  %c = slt.i32 %i, %n
  br_if %c, body, done
body:
  %i64 = zext.i64 %i
  %v = load_indexed.i32 %a, %i64, 4
  %gt = sgt.i32 %v, %acc
  %acc2 = select.i32 %gt, %v, %acc
  %in = add.i32 %i, %one
  br hdr(%in, %acc2)
done:
  %r = sext.i64 %acc
  ret %r
}

func @bitxor_i32(%a: ptr, %n: i32, %init: i32) -> i64 {
entry:
  %zero = iconst.i32 0
  %one = iconst.i32 1
  br hdr(%zero, %init)
hdr(%i: i32, %acc: i32):
  %c = slt.i32 %i, %n
  br_if %c, body, done
body:
  %i64 = zext.i64 %i
  %v = load_indexed.i32 %a, %i64, 4
  %acc2 = xor.i32 %acc, %v
  %in = add.i32 %i, %one
  br hdr(%in, %acc2)
done:
  %r = sext.i64 %acc
  ret %r
}

func @bitand_i64(%a: ptr, %n: i64, %init: i64) -> i64 {
entry:
  %zero = iconst.i64 0
  %one = iconst.i64 1
  br hdr(%zero, %init)
hdr(%i: i64, %acc: i64):
  %c = slt.i64 %i, %n
  br_if %c, body, done
body:
  %v = load_indexed.i64 %a, %i, 8
  %acc2 = and.i64 %acc, %v
  %in = add.i64 %i, %one
  br hdr(%in, %acc2)
done:
  ret %acc
}

func @cond_count_sle(%a: ptr, %last: i32) -> i64 {
entry:
  %zero = iconst.i32 0
  %one = iconst.i32 1
  br hdr(%zero, %zero)
hdr(%i: i32, %cnt: i32):
  %c = sle.i32 %i, %last
  br_if %c, body, done(%cnt)
body:
  %i64 = zext.i64 %i
  %v = load_indexed.i32 %a, %i64, 4
  %nz = ne.i32 %v, %zero
  br_if %nz, inc_bb, skip_bb
inc_bb:
  %cnt2 = add.i32 %cnt, %one
  br join_bb(%cnt2)
skip_bb:
  br join_bb(%cnt)
join_bb(%cnt_j: i32):
  %in = add.i32 %i, %one
  br hdr(%in, %cnt_j)
done(%res: i32):
  %r = sext.i64 %res
  ret %r
}
)";
    auto mod = parse(mir);
    for (const char* name : {"min_i32", "max_i32", "bitxor_i32", "bitand_i64", "cond_count_sle"}) {
        CHECK_EQ(parallelize_all(*find_fn(*mod, name)), size_t{1});
    }
    CHECK(verifies(*mod));

    codegen::JitExecutionEngine jit(Target::host());
    REQUIRE(jit.compile_and_load(*mod));

    std::vector<int32_t> a32(256);
    for (size_t i = 0; i < a32.size(); ++i) a32[i] = static_cast<int32_t>((i * 73) % 199) - 100;
    std::vector<int64_t> a64(128);
    for (size_t i = 0; i < a64.size(); ++i) a64[i] = ~int64_t{0} ^ (int64_t{1} << (i % 5));

    using Fn32 = int64_t (*)(int32_t*, int32_t, int32_t);
    auto fmin = jit.get_function_ptr<Fn32>("min_i32");
    auto fmax = jit.get_function_ptr<Fn32>("max_i32");
    auto fxor = jit.get_function_ptr<Fn32>("bitxor_i32");
    using Fn64 = int64_t (*)(int64_t*, int64_t, int64_t);
    auto fand = jit.get_function_ptr<Fn64>("bitand_i64");
    using FnCnt = int64_t (*)(int32_t*, int32_t);
    auto fcnt = jit.get_function_ptr<FnCnt>("cond_count_sle");

    int32_t exp_min = 50, exp_max = -500, exp_xor = 0x123456;
    int32_t exp_cnt = 0;
    for (size_t i = 0; i < a32.size(); ++i) {
        if (a32[i] < exp_min) exp_min = a32[i];
        if (a32[i] > exp_max) exp_max = a32[i];
        exp_xor ^= a32[i];
        if (a32[i] != 0) ++exp_cnt;
    }
    CHECK_EQ(fmin(a32.data(), 256, 50), static_cast<int64_t>(exp_min));
    CHECK_EQ(fmin(a32.data(), 0, 10), int64_t{10}); // empty loop keeps init!
    CHECK_EQ(fmax(a32.data(), 256, -500), static_cast<int64_t>(exp_max));
    CHECK_EQ(fmax(a32.data(), 0, -5), int64_t{-5}); // empty loop keeps negative init!
    CHECK_EQ(fxor(a32.data(), 256, 0x123456), static_cast<int64_t>(exp_xor));
    CHECK_EQ(fxor(a32.data(), 0, 0x123456), int64_t{0x123456});

    int64_t exp_and = ~int64_t{0};
    for (int64_t v : a64) exp_and &= v;
    CHECK_EQ(fand(a64.data(), 128, ~int64_t{0}), exp_and);
    CHECK_EQ(fand(a64.data(), 0, 0x55AA), int64_t{0x55AA});

    CHECK_EQ(fcnt(a32.data(), 255), static_cast<int64_t>(exp_cnt));
    CHECK_EQ(fcnt(a32.data(), 0), static_cast<int64_t>(a32[0] != 0 ? 1 : 0));
    CHECK_EQ(fcnt(a32.data(), -1), int64_t{0});
}
