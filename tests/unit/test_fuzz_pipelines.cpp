// The differential fuzzer over a fixed seed range: structured random
// programs run on the interpreter, the unoptimized JIT, and the interpreter
// and JIT after each optimization pipeline, and all answers must agree.
// A failure prints each failure class (the step that broke verification or
// first changed the answer) with one seed to replay through
// `brass-fuzz --seed=N --iterations=1 --pipeline=...`.

#include "test_framework.hpp"
#include <brass/fuzz/program_generator.hpp>
#include <brass/fuzz/diff_fuzzer.hpp>
#include <brass/mir/parser.hpp>
#include <brass/mir/printer.hpp>
#include <brass/mir/verifier.hpp>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>

using namespace brass;
using namespace brass::fuzz;

namespace {

constexpr uint64_t kFirstSeed = 1;
constexpr uint32_t kPrograms = 150;

size_t run_seed_range(FuzzPipeline pipeline) {
    DiffFuzzerOptions opts;
    opts.pipeline = pipeline;
    opts.save_reproducers = false;
    // Generous: ctest runs many suites in parallel on the same machine.
    opts.timeout_ms = 3000;
    DiffFuzzer fuzzer(opts);

    std::map<std::string, std::pair<size_t, uint64_t>> classes;
    size_t failures = 0;
    for (uint64_t seed = kFirstSeed; seed < kFirstSeed + kPrograms; ++seed) {
        Module mod("fuzz_mod_" + std::to_string(seed));
        ProgramGenerator gen;
        Function* fn = gen.generate(mod, "fuzz_fn", seed);
        REQUIRE(fn != nullptr);
        const std::vector<RuntimeValue> args = {
            RuntimeValue::from_i64(static_cast<int64_t>(seed % 100)),
            RuntimeValue::from_i64(static_cast<int64_t>((seed >> 8) % 100)),
        };
        DiffResult r = fuzzer.run_test(mod, "fuzz_fn", args, seed);
        if (r.passed) continue;
        ++failures;
        auto& entry = classes[r.failure_class];
        if (entry.first++ == 0) entry.second = seed;
    }
    if (failures) {
        std::cerr << "pipeline " << pipeline_name(pipeline) << ": " << failures << " of " << kPrograms
                  << " programs failed\n";
        for (const auto& [name, info] : classes) {
            std::cerr << "  " << info.first << "  " << name << "  (e.g. seed " << info.second << ")\n";
        }
    }
    return failures;
}

} // namespace

namespace {

void check_generated_program(uint64_t seed, const ProgramGeneratorOptions& options = {}) {
    Module mod("fuzz_mod_" + std::to_string(seed));
    ProgramGenerator gen(options);
    REQUIRE(gen.generate(mod, "fuzz_fn", seed) != nullptr);
    DiagnosticReporter diag;
    const bool ok = verify_module(mod, &diag);
    if (!ok) std::cerr << "seed " << seed << ": " << diag.format_all() << "\n";
    REQUIRE(ok);

    std::ostringstream text;
    print_module(mod, text);
    DiagnosticReporter pdiag;
    auto back = parse_module(text.str(), &pdiag);
    if (!back) std::cerr << "seed " << seed << ": " << pdiag.format_all() << "\n";
    REQUIRE(back != nullptr);
    REQUIRE(verify_module(*back, &pdiag));

    std::ostringstream again;
    print_module(*back, again);
    CHECK(again.str() == text.str());
}

} // namespace

TEST_CASE("Fuzz - generated programs verify and survive the text round trip") {
    for (uint64_t seed = kFirstSeed; seed < kFirstSeed + kPrograms; ++seed) {
        check_generated_program(seed);
    }
    // Seed 2381: a block split whose result failed verification was rolled
    // back with its jump left in the middle of the block.
    check_generated_program(2381);
    ProgramGeneratorOptions small;
    small.max_statements = 10;
    check_generated_program(100336, small);
}

TEST_CASE("Fuzz - every optimization pass preserves the answer on a fixed seed range") {
    CHECK_EQ(run_seed_range(FuzzPipeline::AllPasses), size_t{0});
}

TEST_CASE("Fuzz - the production pipeline preserves the answer on a fixed seed range") {
    CHECK_EQ(run_seed_range(FuzzPipeline::Production), size_t{0});
}

// optimize_module's function pipeline (with GVN-PRE and WBE ahead of it).
// Its allocation sinking once broke seed 27 and 1 in 12 programs past it.
TEST_CASE("Fuzz - the legacy optimize_module pipeline preserves the answer on a fixed seed range") {
    CHECK_EQ(run_seed_range(FuzzPipeline::Legacy), size_t{0});
}

TEST_CASE("Fuzz - every pipeline step name is unique and skip names are checked") {
    for (FuzzPipeline p : {FuzzPipeline::AllPasses, FuzzPipeline::Production, FuzzPipeline::Legacy}) {
        const std::vector<std::string> names = fuzz_pipeline(p).names();
        CHECK(!names.empty());
        CHECK(unknown_skip_names(p, {"cfg_simplify", "no_such_pass"}) == std::vector<std::string>{"no_such_pass"});
    }
}

TEST_CASE("Fuzz - float comparison is bit-exact except for NaN payloads") {
    auto ok = [](const RuntimeValue& v) {
        TierResult r;
        r.status = ExecutionStatus::Success;
        r.value = v;
        return r;
    };

    // Tiny non-zero f64/f32 differences must NOT be masked by an absolute tolerance.
    CHECK(!tier_results_match(ok(RuntimeValue::from_f64(1e-9)), ok(RuntimeValue::from_f64(2e-9))));
    CHECK(!tier_results_match(ok(RuntimeValue::from_f32(1e-8f)), ok(RuntimeValue::from_f32(2e-8f))));
    CHECK(!tier_results_match(ok(RuntimeValue::from_f64(0.0)), ok(RuntimeValue::from_f64(-0.0))));
    CHECK(!tier_results_match(ok(RuntimeValue::from_f32(0.0f)), ok(RuntimeValue::from_f32(-0.0f))));
    CHECK(!tier_results_match(ok(RuntimeValue::from_f64(std::numeric_limits<double>::denorm_min())),
                              ok(RuntimeValue::from_f64(0.0))));
    CHECK(!tier_results_match(ok(RuntimeValue::from_f64(1.0)), ok(RuntimeValue::from_f32(1.0f))));

    // Exact matches (including signed zero and infinities).
    CHECK(tier_results_match(ok(RuntimeValue::from_f64(-0.0)), ok(RuntimeValue::from_f64(-0.0))));
    CHECK(tier_results_match(ok(RuntimeValue::from_f32(-0.0f)), ok(RuntimeValue::from_f32(-0.0f))));
    CHECK(tier_results_match(ok(RuntimeValue::from_f64(1e-9)), ok(RuntimeValue::from_f64(1e-9))));

    // NaNs match any NaN regardless of payload, never non-NaNs.
    const double qnan1 = std::bit_cast<double>(uint64_t{0x7FF8000000000001ULL});
    const double qnan2 = std::bit_cast<double>(uint64_t{0xFFF8000000000007ULL});
    CHECK(tier_results_match(ok(RuntimeValue::from_f64(qnan1)), ok(RuntimeValue::from_f64(qnan2))));
    CHECK(!tier_results_match(ok(RuntimeValue::from_f64(qnan1)), ok(RuntimeValue::from_f64(0.0))));

    const float fnan1 = std::bit_cast<float>(uint32_t{0x7FC00001u});
    const float fnan2 = std::bit_cast<float>(uint32_t{0xFFC00005u});
    CHECK(tier_results_match(ok(RuntimeValue::from_f32(fnan1)), ok(RuntimeValue::from_f32(fnan2))));
    CHECK(!tier_results_match(ok(RuntimeValue::from_f32(fnan1)), ok(RuntimeValue::from_f32(0.0f))));
}

TEST_CASE("Fuzz - smt_verify_passes records proven, unknown, and unsupported counts") {
    DiffFuzzerOptions opts;
    opts.pipeline = FuzzPipeline::Production;
    opts.smt_verify_passes = true;
    opts.save_reproducers = false;
    opts.tier1_jit_unopt = false;
    opts.tier2_jit_opt = false;
    opts.tier4_fast_interp = false;
    opts.tier5_fast_interp_opt = false;
    DiffFuzzer fuzzer(opts);

    // Pure arithmetic function: passes should produce proven checks.
    {
        DiagnosticReporter diag;
        auto mod = parse_module(R"(module @pure_m
func @fuzz_fn(%a: i64, %b: i64) -> i64 {
bb0:
  %c = add.i64 %a, %b
  %d = add.i64 %c, %a
  ret %d
}
)", &diag);
        REQUIRE(mod != nullptr);
        DiffResult res = fuzzer.run_test(*mod, "fuzz_fn",
                                         {RuntimeValue::from_i64(3), RuntimeValue::from_i64(4)}, 1);
        CHECK(res.passed);
        CHECK(res.smt_stats.total.proven > 0);
        CHECK_EQ(res.smt_stats.total.counterexample, uint64_t{0});
        uint64_t sum = 0;
        for (const auto& [name, st] : res.smt_stats.per_pass) sum += st.total();
        CHECK_EQ(sum, res.smt_stats.total.total());
    }

    // Function with a stateful/unknown call: SMT verifier reports unsupported instead of silently passing as proven.
    {
        DiagnosticReporter diag;
        auto mod = parse_module(R"(module @unsup_m
extern @opaque_ext
func @fuzz_fn(%a: i64) -> i64 {
bb0:
  %r = call.i64 @opaque_ext(%a)
  ret %r
}
)", &diag);
        REQUIRE(mod != nullptr);
        OptimizeOutcome opt = fuzzer.optimize(*mod);
        CHECK(opt.module != nullptr);
        CHECK(opt.smt_stats.total.unsupported > 0);
        CHECK_EQ(opt.smt_stats.total.proven, uint64_t{0});
        CHECK_EQ(opt.smt_stats.total.counterexample, uint64_t{0});
    }
}
