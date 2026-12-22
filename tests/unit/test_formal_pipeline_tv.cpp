#include "test_framework.hpp"

#include <brass/mir/builder.hpp>
#include <brass/mir/cfg_simplify.hpp>
#include <brass/mir/gvn.hpp>
#include <brass/mir/loop_opt.hpp>
#include <brass/mir/parser.hpp>
#include <brass/mir/pass_manager.hpp>
#include <brass/mir/pass_pipeline.hpp>
#include <brass/mir/scalar_opt.hpp>
#include <brass/mir/sccp.hpp>
#include <brass/mir/uses.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/verify/pipeline_tv.hpp>

#include <cstdint>
#include <cstdlib>
#include <string>

using namespace brass;
using namespace brass::verify;

namespace {

std::unique_ptr<Module> parse_verified_mir(std::string_view src) {
    DiagnosticReporter diag;
    auto mod = parse_module(src, &diag, "<tv_test>");
    REQUIRE(mod != nullptr);
    REQUIRE(!diag.has_errors());
    REQUIRE(verify_module(*mod, &diag));
    REQUIRE(!diag.has_errors());
    return mod;
}

constexpr std::string_view kTvCorpusMir = R"(
module @tv_corpus

func @redundant_arith(%x: i64, %y: i64) -> i64 {
bb0:
  %a = add.i64 %x, %y
  %b = add.i64 %x, %y
  %z = iconst.i64 0
  %c = add.i64 %a, %z
  %d = sub.i64 %b, %c
  %r = add.i64 %d, %a
  ret %r
}

func @const_branch(%x: i64) -> i64 {
bb0:
  %k1 = iconst.i64 7
  %k2 = iconst.i64 3
  %sum = add.i64 %k1, %k2
  %ten = iconst.i64 10
  %cond = eq.i64 %sum, %ten
  br_if %cond, bb1, bb2
bb1:
  %r1 = add.i64 %x, %k1
  ret %r1
bb2:
  %r2 = sub.i64 %x, %k2
  ret %r2
}

func @store_load_fwd(%p: ptr, %v: i64) -> i64 {
bb0:
  store.i64 %p, 0, %v
  %ld = load.i64 %p, 0
  %r = add.i64 %ld, %v
  ret %r
}

func @select_fold(%c: i32, %x: i64) -> i64 {
bb0:
  %a = add.i64 %x, %x
  %b = add.i64 %x, %x
  %s = select.i64 %c, %a, %b
  ret %s
}
)";

constexpr std::string_view kLoopTvMir = R"(
module @tv_loop

func @sum_unbounded(%n: i64) -> i64 {
bb0:
  %z = iconst.i64 0
  %one = iconst.i64 1
  br bb1(%z, %z)
bb1(%i: i64, %acc: i64):
  %cmp = slt.i64 %i, %n
  br_if %cmp, bb2, bb3
bb2:
  %acc0 = add.i64 %acc, %z
  %acc1 = add.i64 %acc0, %i
  %i1 = add.i64 %i, %one
  br bb1(%i1, %acc1)
bb3:
  ret %acc
}
)";

PassStep make_fn_step(std::string name, std::function<bool(Function&)> fn) {
    PassStep s;
    s.name = std::move(name);
    s.scope = PassScope::Function;
    s.filter = FunctionFilter::All;
    s.run_function = std::move(fn);
    return s;
}

PassStep make_mod_step(std::string name, std::function<bool(Module&, size_t)> fn) {
    PassStep s;
    s.name = std::move(name);
    s.scope = PassScope::Module;
    s.run_module = std::move(fn);
    return s;
}

} // namespace

TEST_CASE("Formal Pipeline TV - Certified Per-Pass Verification Across Real MIR Passes") {
    auto mod = parse_verified_mir(kTvCorpusMir);

    Pipeline pipe;
    pipe.add(make_fn_step("gvn", [](Function& fn) { return gvn_function(fn); }));
    pipe.add(make_fn_step("sccp", [](Function& fn) { return sccp_function(fn); }));
    pipe.add(make_fn_step("cfg_simplify", [](Function& fn) { return cfg_simplify_function(fn); }));
    pipe.add(make_fn_step("scalar_cleanup", [](Function& fn) { return scalar_cleanup(fn); }));

    PipelineTvOptions opts;
    opts.verify_certificates = true;
    opts.strict_require_proven = true;
    // raw_no_rewrite forces real SAT/LRAT proof obligations (no BVContext constant folding).
    opts.cert_opts.raw_no_rewrite = true;
    // Also verify prefer_lrat_only=false is safely upgraded when verify_certificates=true.
    opts.cert_opts.prefer_lrat_only = false;

    PipelineTvReport report = run_pipeline_with_certified_tv(*mod, pipe, opts);
    if (!report.ok) std::cerr << report.format_summary() << "\n";
    CHECK(report.ok);
    CHECK_EQ(report.passes_checked, uint64_t(4));
    CHECK(report.proven_certified >= 4);
    CHECK_EQ(report.counterexamples, uint64_t(0));
    CHECK_EQ(report.certificate_failures, uint64_t(0));
    CHECK(report.total_proof_steps_checked > 0);
    CHECK(report.format_summary().find("[certified-tv] PASS") != std::string::npos);
    bool saw_lrat = false;
    for (const auto& rec : report.records) {
        CHECK(rec.certified);
        CHECK(rec.certificate_rechecked);
        if (rec.cert_kind == ProofCertificateKind::LratSatProof) saw_lrat = true;
    }
    CHECK(saw_lrat);
}

TEST_CASE("Formal Pipeline TV - Pinpoints Exact Buggy Pass With Concrete Counterexample") {
    auto mod = parse_verified_mir(R"(
module @tv_bug

func @triple_val(%x: i64) -> i64 {
bb0:
  %three = iconst.i64 3
  %r = mul.i64 %x, %three
  ret %r
}
)");

    Pipeline pipe;
    pipe.add(make_fn_step("gvn", [](Function& fn) { return gvn_function(fn); }));
    // Deliberately broken pass: rewrites `mul %x, 3` into `add %x, %x` (2*x instead of 3*x)!
    pipe.add(make_fn_step("buggy_strength_reduce", [](Function& fn) -> bool {
        for (BasicBlock* bb : fn.blocks()) {
            for (Instruction* inst : *bb) {
                if (inst->opcode() == Opcode::mul && inst->operand_count() == 2) {
                    Builder b(fn);
                    b.position_before(inst);
                    Value* bad = b.build_add(inst->operand(0), inst->operand(0));
                    replace_all_uses(fn, inst->result(), bad);
                    bb->remove_instruction(inst);
                    return true;
                }
            }
        }
        return false;
    }));
    // Subsequent pass MUST NOT execute once `buggy_strength_reduce` fails TV!
    bool ran_after_bug = false;
    pipe.add(make_fn_step("after_bug_should_not_run", [&](Function&) -> bool {
        ran_after_bug = true;
        return false;
    }));

    PipelineTvOptions opts;
    opts.verify_certificates = true;
    opts.strict_require_proven = true;

    PipelineTvReport report = run_pipeline_with_certified_tv(*mod, pipe, opts);
    CHECK(!report.ok);
    CHECK(!ran_after_bug);
    CHECK_EQ(report.counterexamples, uint64_t(1));
    CHECK_EQ(report.first_failure_pass, std::string("buggy_strength_reduce"));
    CHECK_EQ(report.first_failure_function, std::string("triple_val"));
    CHECK(report.format_summary().find("buggy_strength_reduce") != std::string::npos);
    CHECK(report.format_summary().find("@triple_val") != std::string::npos);
    bool saw_witness = false;
    for (const auto& rec : report.records) {
        if (rec.pass_name == "buggy_strength_reduce" && rec.function_name == "triple_val") {
            REQUIRE_EQ(rec.counterexample_args.size(), size_t(1));
            const uint64_t x = rec.counterexample_args[0].second;
            CHECK(x * 3ULL != x + x);
            saw_witness = true;
        }
    }
    CHECK(saw_witness);
    CHECK(report.format_summary().find("[witness:") != std::string::npos);
}

TEST_CASE("Formal Pipeline TV - Catches Dropped Function And Inner Hook Rejection") {
    auto mod = parse_verified_mir(R"(
module @tv_drop

func @keep_me(%x: i64) -> i64 {
bb0:
  ret %x
}
)");

    // 1) A pass that silently drops a defined function must FAIL certified TV!
    Pipeline drop_pipe;
    drop_pipe.add(make_mod_step("evil_dropper", [](Module& m, size_t) -> bool {
        if (Function* fn = m.get_function("keep_me")) {
            m.remove_function(fn);
            return true;
        }
        return false;
    }));
    PipelineTvOptions opts;
    opts.strict_require_proven = false; // Even in non-strict mode, dropping a definition must fail!
    PipelineTvReport drop_rep = run_pipeline_with_certified_tv(*mod, drop_pipe, opts);
    CHECK(!drop_rep.ok);
    CHECK_EQ(drop_rep.counterexamples, uint64_t(1));
    CHECK_EQ(drop_rep.first_failure_pass, std::string("evil_dropper"));
    CHECK_EQ(drop_rep.first_failure_function, std::string("keep_me"));

    // 2) Inner after_pass hook rejection must halt pipeline and fail report.
    auto mod2 = parse_verified_mir(R"(
module @tv_hook

func @id(%x: i64) -> i64 {
bb0:
  ret %x
}
)");
    bool ran_second = false;
    Pipeline hook_pipe;
    hook_pipe.add(make_fn_step("pass1", [](Function&) { return false; }));
    hook_pipe.add(make_fn_step("pass2", [&](Function&) {
        ran_second = true;
        return false;
    }));
    PassPipelineHooks inner;
    inner.after_pass = [](std::string_view step) { return step != "pass1"; };
    PipelineTvReport hook_rep = run_pipeline_with_certified_tv(*mod2, hook_pipe, opts, inner);
    CHECK(!hook_rep.ok);
    CHECK(!ran_second);
    CHECK_EQ(hook_rep.first_failure_pass, std::string("pass1"));
}

TEST_CASE("Formal Pipeline TV - Strict vs Non-Strict Handling Of Unsupported Functions") {
    constexpr std::string_view kOpaqueCallMir = R"(
module @tv_unsupported
extern @opaque_ext

func @calls_ext(%x: i64) -> i64 {
bb0:
  %z = iconst.i64 0
  %y = add.i64 %x, %z
  %r = call.i64 @opaque_ext(%y)
  ret %r
}
)";

    // Non-strict mode: Unsupported outcome is counted but does NOT fail report.
    {
        auto mod = parse_verified_mir(kOpaqueCallMir);
        Pipeline pipe;
        pipe.add(make_fn_step("scalar_cleanup", [](Function& fn) { return scalar_cleanup(fn); }));
        PipelineTvOptions opts;
        opts.strict_require_proven = false;
        PipelineTvReport rep = run_pipeline_with_certified_tv(*mod, pipe, opts);
        if (!rep.ok) std::cerr << rep.format_summary() << "\n";
        CHECK(rep.ok);
        CHECK_EQ(rep.unsupported, uint64_t(1));
        CHECK_EQ(rep.counterexamples, uint64_t(0));
    }

    // Strict mode: Unsupported outcome MUST fail report with diagnostic.
    {
        auto mod = parse_verified_mir(kOpaqueCallMir);
        Pipeline pipe;
        pipe.add(make_fn_step("scalar_cleanup", [](Function& fn) { return scalar_cleanup(fn); }));
        PipelineTvOptions opts;
        opts.strict_require_proven = true;
        PipelineTvReport rep = run_pipeline_with_certified_tv(*mod, pipe, opts);
        CHECK(!rep.ok);
        CHECK_EQ(rep.unsupported, uint64_t(1));
        CHECK_EQ(rep.first_failure_pass, std::string("scalar_cleanup"));
        CHECK_EQ(rep.first_failure_function, std::string("calls_ext"));
        CHECK(!rep.first_failure_diagnostic.empty());
    }
}

TEST_CASE("Formal Pipeline TV - Unbounded Loop k-Induction Fallback With Zero-SAT Recheck") {
    auto mod = parse_verified_mir(kLoopTvMir);

    Pipeline pipe;
    pipe.add(make_fn_step("scalar_cleanup", [](Function& fn) { return scalar_cleanup(fn); }));

    PipelineTvOptions opts;
    opts.verify_certificates = true;
    opts.try_loop_induction = true;
    opts.strict_require_proven = true;
    opts.cert_opts.raw_no_rewrite = true;

    PipelineTvReport report = run_pipeline_with_certified_tv(*mod, pipe, opts);
    if (!report.ok) std::cerr << report.format_summary() << "\n";
    CHECK(report.ok);
    CHECK_EQ(report.proven_certified, uint64_t(1));
    CHECK_EQ(report.proven_loop_certified, uint64_t(1));
    CHECK_EQ(report.certificate_failures, uint64_t(0));
    CHECK(report.total_proof_steps_checked > 0);
    REQUIRE_EQ(report.records.size(), size_t(1));
    CHECK(report.records[0].certificate_rechecked);
}

TEST_CASE("Formal Pipeline TV - Certified x64, AVX, Peephole, And ARM64 ISel With Zero-SAT Recheck") {
    auto mod = parse_verified_mir(R"(
module @tv_isel

func @arith_mix(%a: i64, %b: i64) -> i64 {
bb0:
  %s = add.i64 %a, %b
  %d = sub.i64 %a, %b
  %x = xor.i64 %s, %d
  ret %x
}

func @branch_max(%a: i64, %b: i64) -> i64 {
bb0:
  %lt = slt.i64 %a, %b
  br_if %lt, bb1, bb2
bb1:
  ret %b
bb2:
  ret %a
}
)");

    PipelineTvOptions opts;
    opts.verify_certificates = true;
    opts.strict_require_proven = true;
    opts.verify_x64_peephole = true;

    // 1) Baseline x64 + x64 peephole + ARM64, every record independently zero-SAT rechecked.
    PipelineTvReport report = verify_module_isel_certified(*mod, /*check_x64=*/true, /*check_arm64=*/true,
                                                           /*x64_avx=*/false, opts);
    if (!report.ok) std::cerr << report.format_summary() << "\n";
    CHECK(report.ok);
    CHECK_EQ(report.counterexamples, uint64_t(0));
    CHECK_EQ(report.certificate_failures, uint64_t(0));
    CHECK_EQ(report.proven_certified, uint64_t(6));  // 2 fns x (x64_isel + x64_peephole + arm64_isel)
    CHECK(report.total_proof_steps_checked > 0);
    REQUIRE_EQ(report.records.size(), size_t(6));
    for (const auto& rec : report.records) {
        CHECK(rec.certified);
        CHECK(rec.certificate_rechecked);
    }

    // 2) AVX x64 ISel + peephole path.
    PipelineTvReport avx_report = verify_module_isel_certified(*mod, /*check_x64=*/true, /*check_arm64=*/false,
                                                               /*x64_avx=*/true, opts);
    if (!avx_report.ok) std::cerr << avx_report.format_summary() << "\n";
    CHECK(avx_report.ok);
    CHECK_EQ(avx_report.proven_certified, uint64_t(4));
    for (const auto& rec : avx_report.records) {
        CHECK(rec.certified);
        CHECK(rec.certificate_rechecked);
    }

    // 3) verify_certificates=false must NOT falsely report certificate_rechecked=true.
    PipelineTvOptions no_recheck = opts;
    no_recheck.verify_certificates = false;
    PipelineTvReport nr_report = verify_module_isel_certified(*mod, /*check_x64=*/true, /*check_arm64=*/false,
                                                              /*x64_avx=*/false, no_recheck);
    CHECK(nr_report.ok);
    for (const auto& rec : nr_report.records) {
        CHECK(rec.certified);
        CHECK(!rec.certificate_rechecked);
    }
}

#ifdef BRASS_STANDALONE_TEST
BRASS_TEST_MAIN()
#endif
