#include "test_framework.hpp"
#include <brass/brass.hpp>
#include <brass/codegen/codegen_stats.hpp>
#include <brass/mir/parser.hpp>
#include <brass/mir/printer.hpp>
#include <brass/object/object_writer.hpp>

using namespace brass;

namespace {

const char* kRoundTripMir = R"(module @stats_test

attributes pinned_tls_register pinned_constant 0x8000000000000000 -8

func @cold_fn(%x: i64) -> i64 cold allow_tail_calls {
entry:
  ret %x
}

func @hot_fn(%x: f64, %cond: i32) -> f64 {
entry:
  %zero = iconst.i32 0
  %nz = ne.i32 %cond, %zero
  br_if %nz, bb_hot, bb_cold

bb_hot:
  %neg = neg.f64 %x
  ret %neg

bb_cold cold:
  %c = iconst.i64 123456789012345
  %f = bitcast.f64.i64 %c
  ret %f
}

func @branch_relax(%a: i64, %b: i64) -> i64 {
entry:
  %k = eq.i64 %a, %b
  br_if %k, bb_then, bb_else

bb_then:
  %s0 = add.i64 %a, %b
  %s1 = add.i64 %s0, %a
  %s2 = add.i64 %s1, %b
  %s3 = add.i64 %s2, %a
  %s4 = add.i64 %s3, %b
  %s5 = add.i64 %s4, %a
  %s6 = add.i64 %s5, %b
  %s7 = add.i64 %s6, %a
  %s8 = add.i64 %s7, %b
  %s9 = add.i64 %s8, %a
  %s10 = add.i64 %s9, %b
  %s11 = add.i64 %s10, %a
  %s12 = add.i64 %s11, %b
  ret %s12

bb_else:
  ret %b
}
)";

} // namespace

TEST_CASE("MIR roundtrip - preserves function cold/allow_tail_calls and basic block cold") {
    DiagnosticReporter diag;
    auto mod = parse_module(kRoundTripMir, &diag);
    REQUIRE(mod != nullptr);
    REQUIRE(!diag.has_errors());
    const Function* cold_fn = mod->get_function("cold_fn");
    REQUIRE(cold_fn != nullptr);
    CHECK(cold_fn->is_cold());
    CHECK(cold_fn->allow_tail_calls());

    const Function* hot_fn = mod->get_function("hot_fn");
    REQUIRE(hot_fn != nullptr);
    CHECK(!hot_fn->is_cold());
    bool saw_cold_bb = false;
    for (const BasicBlock* bb : hot_fn->blocks()) {
        if (bb && bb->name() == "bb_cold") {
            CHECK(bb->is_cold());
            saw_cold_bb = true;
        } else if (bb) {
            CHECK(!bb->is_cold());
        }
    }
    CHECK(saw_cold_bb);

    const std::string printed = to_string(*mod);
    DiagnosticReporter diag2;
    auto mod2 = parse_module(printed, &diag2);
    REQUIRE(mod2 != nullptr);
    REQUIRE(!diag2.has_errors());
    CHECK(to_string(*mod2) == printed);
}

TEST_CASE("Brass CodegenStats and FunctionDumpOptions - accurate stats and deterministic dumps") {
    DiagnosticReporter diag;
    auto mod = parse_module(kRoundTripMir, &diag);
    REQUIRE(mod != nullptr);
    REQUIRE(!diag.has_errors());

    codegen::FunctionDumpOptions dopts;
    dopts.fn_filter = "hot_fn";
    dopts.dump_mir = true;
    dopts.dump_lir_isel = true;
    dopts.dump_lir_ra = true;
    dopts.dump_lir_final = true;
    dopts.dump_asm_hex = true;

    object::ModuleCompiler c1(Target::x64_linux());
    c1.set_x64_avx(true);
    c1.set_enable_mir_opts(false);
    c1.set_threads(1);
    c1.set_dump_options(dopts);
    object::ObjectFile obj1 = c1.compile(*mod);

    object::ModuleCompiler c4(Target::x64_linux());
    c4.set_x64_avx(true);
    c4.set_enable_mir_opts(false);
    c4.set_threads(4);
    c4.set_dump_options(dopts);
    object::ObjectFile obj4 = c4.compile(*mod);

    CHECK(!obj1.dump_output.empty());
    CHECK_EQ(obj1.dump_output, obj4.dump_output);
    CHECK(obj1.dump_output.find("Post-MIR: @hot_fn") != std::string::npos);
    CHECK(obj1.dump_output.find("Post-ISel LIR: @hot_fn") != std::string::npos);
    CHECK(obj1.dump_output.find("Post-RA LIR: @hot_fn") != std::string::npos);
    CHECK(obj1.dump_output.find("Post-Peephole LIR: @hot_fn") != std::string::npos);
    CHECK(obj1.dump_output.find("asm-hex @hot_fn") != std::string::npos);
    CHECK(obj1.dump_output.find("@cold_fn") == std::string::npos);

    const object::CompiledFunctionInfo* hot_info = nullptr;
    for (const auto& f : obj1.functions) {
        if (f.name == "hot_fn") hot_info = &f;
    }
    REQUIRE(hot_info != nullptr);
    CHECK(hot_info->codegen_stats.hot_bytes > 0u);
    CHECK(hot_info->codegen_stats.cold_bytes > 0u);
    CHECK_EQ(hot_info->codegen_stats.hot_rip_pool_loads, 1u);
    CHECK_EQ(hot_info->codegen_stats.cold_movabs, 1u);
    CHECK_EQ(hot_info->codegen_stats.hot_movabs, 0u);

    const std::string report = codegen::format_codegen_stats_report(obj1);
    CHECK(report.find("Brass Codegen Stats") != std::string::npos);
    CHECK(report.find("hot_fn") != std::string::npos);
}
