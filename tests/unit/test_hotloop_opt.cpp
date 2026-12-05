#include "test_framework.hpp"

#include <brass/mir/hotloop_opt.hpp>
#include <brass/mir/loop_opt.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/superopt/hotloop_actions.hpp>
#include <brass/superopt/hotloop_corpus.hpp>
#include <brass/superopt/hotloop_env.hpp>
#include <brass/superopt/hotloop_verifier_bench.hpp>
#include <brass/verify/smt_equiv.hpp>

using namespace brass;
using namespace brass::superopt;
using namespace brass::verify;

TEST_CASE("HotloopOpt - Production pass transforms are SMT-proven bit-exact") {
    auto corpus = build_default_hotloop_corpus();
    REQUIRE_EQ(corpus.size(), 12u);

    uint32_t total_maj = 0;
    uint32_t total_pow2 = 0;
    uint32_t total_const_div = 0;
    uint32_t total_swar = 0;

    for (const auto& spec : corpus) {
        const Function* base = spec.function();
        REQUIRE(base != nullptr);
        REQUIRE(verify_function(*base));

        auto feats = extract_hotloop_features(*base);
        CHECK_EQ(feats.size(), kHotloopFeatureDim);
        CHECK(feats[0] > 0.0f);

        Module opt_mod("hotloop_opt_test");
        Function* opt_fn = clone_function(*base, opt_mod, base->name());
        opt_fn->rebuild_cfg_predecessors();

        HotloopOptStats st;
        HotloopOptOptions oo;
        oo.stats = &st;
        bool changed = run_hotloop_opt(*opt_fn, opt_mod, oo);
        REQUIRE(verify_function(*opt_fn));

        total_maj += st.bitwise_maj_rewrites;
        total_pow2 += st.pow2_div_rewrites;
        total_const_div += st.const_div_rewrites;
        total_swar += st.swar_ascii_rewrites;

        if (changed) {
            EquivResult er = verify_mir_loop_equivalence(*base, *opt_fn);
            CHECK_EQ(er.status, EquivStatus::ProvenEquivalent);
        }
    }

    CHECK(total_maj >= 1u);
    CHECK(total_pow2 >= 1u);
    CHECK(total_const_div >= 1u);
    CHECK(total_swar >= 1u);
}

TEST_CASE("HotloopOpt - 4-Gate evaluator proves SWAR, Maj, UDiv, and Unroll4Jam wins on silicon") {
    auto corpus = build_default_hotloop_corpus();
    HotloopEvalConfig cfg;
    cfg.fuzz_cases = 8;
    cfg.timing_samples = 5;
    cfg.run_gate3_isel = true;
    cfg.run_gate3_arm64 = true;
    cfg.run_gate4_timing = true;

    auto verify_action_on = [&](std::string_view name, HotloopAction act) {
        const HotloopSpec* found = nullptr;
        for (const auto& sp : corpus) {
            if (sp.name == name) { found = &sp; break; }
        }
        REQUIRE(found != nullptr);
        const Function* base = found->function();
        Module cand_mod("cand");
        Function* cand = clone_function(*base, cand_mod, base->name());
        cand->rebuild_cfg_predecessors();
        REQUIRE(apply_hotloop_action(*cand, cand_mod, act));

        HotloopBaselineTiming bt = benchmark_hotloop_baseline(*base, found->abi, cfg);
        REQUIRE(bt.valid);
        std::vector<HotloopCegisCase> cegis;
        HotloopEvalResult ev = evaluate_hotloop_candidate(*base, *cand, found->abi, &bt, cegis, cfg);
        CHECK(ev.gate1_fuzz_passed);
        CHECK(ev.gate2_mir_smt_proven);
        CHECK(ev.gate3_x64_isel_ok);
        CHECK(ev.gate3_arm64_isel_ok);
        CHECK(ev.gate4_timed);
        CHECK(ev.fully_proven);
    };

    verify_action_on("utf8_ascii_prefix_scan", HotloopAction::SwarAsciiByteScan);
    verify_action_on("sha256_maj_ch_rounds", HotloopAction::BitwiseLogicCompress);
    verify_action_on("const_udiv7_index_map", HotloopAction::ConstOrPow2UdivStrengthReduce);
    verify_action_on("pow2_udiv_rem_rope_index", HotloopAction::ConstOrPow2UdivStrengthReduce);
    verify_action_on("i32_array_sum_reduction", HotloopAction::Unroll4ReductionJam);
}
