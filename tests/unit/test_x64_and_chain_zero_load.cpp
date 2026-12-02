#include "test_framework.hpp"
#include <brass/brass.hpp>
#include <brass/target/x64/x64_isel.hpp>
#include <cstdint>
#include <limits>

// An and-chain leaf that compares a loaded value with zero, relationally:
// `ult 0, len` is the bounds check of a constant index 0 (bronze emits it for
// `a[0]`), and `ugt len, 0` its mirror. append_fused_compare lowers any
// comparison with a zero side as a `test` of the other side's register, so
// the analysis must leave that side's load unfolded; it used to fold it for
// every comparison but eq / ne, and the leaf's test then named a register the
// load never got ("operand has no virtual register ... in block and_chain").

using namespace brass;
using namespace brass::codegen;
using namespace brass::x64;

namespace {

// (i < len) && (i != 7) && (0 <u len): the zero comparison is the chain's
// last leaf, where the failure was; g puts the zero on the right. Each zero
// comparison reads its own load, used once, as bronze's per-check length
// reads are: only a single-use load in the block is ever folded. The branch
// takes no block arguments, as a chain requires.
const char* kSrc = R"(module @m
func @f(%p: i64, %i: i32) -> i64 {
entry:
  %len = load.i32 %p, 0
  %lt = slt.i32 %i, %len
  %seven = iconst.i32 7
  %n7 = ne.i32 %i, %seven
  %zero = iconst.i32 0
  %len0 = load.i32 %p, 0
  %nz = ult.i32 %zero, %len0
  %a = and.i32 %lt, %n7
  %b = and.i32 %a, %nz
  br_if %b, yes, no
yes:
  %one = iconst.i64 1
  ret %one
no:
  %none = iconst.i64 0
  ret %none
}
func @g(%p: i64, %i: i32) -> i64 {
entry:
  %len = load.i32 %p, 0
  %zero = iconst.i32 0
  %len0 = load.i32 %p, 0
  %pos = ugt.i32 %len0, %zero
  %lt = slt.i32 %i, %len
  %b = and.i32 %lt, %pos
  br_if %b, yes, no
yes:
  %one = iconst.i64 1
  ret %one
no:
  %none = iconst.i64 0
  ret %none
}
)";

}  // namespace

TEST_CASE("x64 and-chain - a leaf comparing a loaded value with zero keeps its load") {
    auto mod = parse_module(kSrc);
    REQUIRE(mod != nullptr);
    for (Function* fn : mod->functions()) {
        fn->rebuild_cfg_predecessors();
        X64ISel isel(Target::x64_linux(), CallingConvention::sysv64());
        auto lir = isel.lower(*fn);
        REQUIRE(lir != nullptr);
        for (const auto& bb : lir->blocks) {
            for (const auto& inst : bb->instructions) {
                for (const auto& u : inst->uses) {
                    CHECK(!(u.is_vreg() && !u.vreg_val.is_valid()));
                }
            }
        }
    }
}

TEST_CASE("x64 and-chain - zero comparisons on a load answer through the JIT") {
    auto mod = parse_module(kSrc);
    REQUIRE(mod != nullptr);
    JitExecutionEngine jit;
    REQUIRE(jit.compile_and_load(*mod));
    auto f = jit.get_function_ptr<int64_t (*)(const int32_t*, int32_t)>("f");
    auto g = jit.get_function_ptr<int64_t (*)(const int32_t*, int32_t)>("g");
    REQUIRE(f != nullptr);
    REQUIRE(g != nullptr);
    const int32_t lens[] = {0, 1, 5, 9, -3};
    const int32_t idx[] = {-1, 0, 3, 7, 8};
    for (int32_t len : lens) {
        for (int32_t i : idx) {
            const bool nz = static_cast<uint32_t>(len) > 0u;
            CHECK_EQ(f(&len, i), (i < len && i != 7 && nz) ? 1 : 0);
            CHECK_EQ(g(&len, i), (i < len && nz) ? 1 : 0);
        }
    }
}

TEST_CASE("x64 guard and-chain - is.i32 pattern and 3-way int chain drop setcc/and/test") {
    const char* text = R"(module @guard_chain
func @g_twin(%id: i32, %slots: ptr) -> i64 resume_twin {
entry:
  %r = iconst.i64 -1
  ret %r
}
func @is_i32_guard(%f: f64) -> i64 {
entry:
  %w = fptosi.i64 %f
  %t = trunc.i32 %w
  %back = sitofp.f64.i32 %t
  %eq = eq.f64 %back, %f
  %bits = bitcast.i64.f64 %f
  %nz_mask = iconst.i64 -9223372036854775808
  %nz = ne.i64 %bits, %nz_mask
  %ok = and.i32 %eq, %nz
  guard %ok, @g_twin, [%f], id 1
  %res = sext.i64 %t
  ret %res
}
func @three_int_guard(%a: i64, %b: i64, %c: i64) -> i64 {
entry:
  %z = iconst.i64 0
  %c0 = sgt.i64 %a, %z
  %ten = iconst.i64 10
  %c1 = slt.i64 %b, %ten
  %c2 = ne.i64 %c, %a
  %a0 = and.i32 %c0, %c1
  %ok = and.i32 %a0, %c2
  guard %ok, @g_twin, [%a], id 2
  %sum = add.i64 %a, %b
  ret %sum
}
)";
    auto mod = parse_module(text);
    REQUIRE(mod != nullptr);

    auto count_ops = [](const LirFunction& lir, LirOpcode op) {
        size_t n = 0;
        for (const auto& b : lir.blocks) {
            for (const auto& inst : b->instructions) n += inst->opcode == op;
        }
        return n;
    };

    {
        Function* fn = mod->get_function("is_i32_guard");
        REQUIRE(fn != nullptr);
        fn->rebuild_cfg_predecessors();
        X64ISel isel(Target::x64_linux(), CallingConvention::sysv64());
        auto lir = isel.lower(*fn);
        REQUIRE(lir != nullptr);
        CHECK_EQ(count_ops(*lir, LirOpcode::Setcc), 0u);
        CHECK_EQ(count_ops(*lir, LirOpcode::And), 0u);
        CHECK_EQ(count_ops(*lir, LirOpcode::And32), 0u);
        CHECK_EQ(count_ops(*lir, LirOpcode::Test), 0u);
        CHECK_EQ(count_ops(*lir, LirOpcode::Test32), 0u);
        CHECK_EQ(count_ops(*lir, LirOpcode::Ucomisd), 1u);
        CHECK_EQ(count_ops(*lir, LirOpcode::Movabs), 0u);
        CHECK_EQ(count_ops(*lir, LirOpcode::Movq_gx), 1u);
        CHECK_EQ(count_ops(*lir, LirOpcode::Cmp), 1u);
        CHECK_EQ(count_ops(*lir, LirOpcode::Jcc), 3u);
    }
    {
        Function* fn = mod->get_function("three_int_guard");
        REQUIRE(fn != nullptr);
        fn->rebuild_cfg_predecessors();
        X64ISel isel(Target::x64_linux(), CallingConvention::sysv64());
        auto lir = isel.lower(*fn);
        REQUIRE(lir != nullptr);
        CHECK_EQ(count_ops(*lir, LirOpcode::Setcc), 0u);
        CHECK_EQ(count_ops(*lir, LirOpcode::And), 0u);
        CHECK_EQ(count_ops(*lir, LirOpcode::And32), 0u);
        CHECK_EQ(count_ops(*lir, LirOpcode::Jcc), 3u);
    }

    JitExecutionEngine jit;
    REQUIRE(jit.compile_and_load(*mod));
    auto is_i32_guard = jit.get_function_ptr<int64_t (*)(double)>("is_i32_guard");
    auto three_int_guard = jit.get_function_ptr<int64_t (*)(int64_t, int64_t, int64_t)>("three_int_guard");
    REQUIRE(is_i32_guard != nullptr);
    REQUIRE(three_int_guard != nullptr);
    CHECK_EQ(is_i32_guard(0.0), 0);
    CHECK_EQ(is_i32_guard(42.0), 42);
    CHECK_EQ(is_i32_guard(-2147483648.0), -2147483648LL);
    CHECK_EQ(is_i32_guard(-0.0), -1);
    CHECK_EQ(is_i32_guard(1.5), -1);
    CHECK_EQ(is_i32_guard(1e20), -1);
    CHECK_EQ(is_i32_guard(std::numeric_limits<double>::quiet_NaN()), -1);
    CHECK_EQ(three_int_guard(5, 3, 9), 8);
    CHECK_EQ(three_int_guard(0, 3, 9), -1);
    CHECK_EQ(three_int_guard(5, 10, 9), -1);
    CHECK_EQ(three_int_guard(5, 3, 5), -1);
}
