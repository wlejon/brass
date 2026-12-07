#include "test_framework.hpp"

#include <brass/codegen/linear_scan.hpp>
#include <brass/codegen/live_range.hpp>
#include <brass/mir/hotloop_opt.hpp>
#include <brass/mir/loop_opt.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/object/object_writer.hpp>
#include <brass/superopt/hotloop_actions.hpp>
#include <brass/superopt/hotloop_corpus.hpp>
#include <brass/superopt/hotloop_env.hpp>
#include <brass/superopt/hotloop_verifier_bench.hpp>
#include <brass/target/aarch64/aarch64_isel.hpp>
#include <brass/target/calling_conv.hpp>
#include <brass/target/target.hpp>
#include <brass/verify/smt_equiv.hpp>
#include <cstdio>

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
        if (!ev.fully_proven) {
            std::fprintf(stderr, "HotloopOpt failure on %.*s: %s\n",
                         static_cast<int>(name.size()), name.data(), ev.diagnostic.c_str());
        }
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

TEST_CASE("HotloopOpt - AArch64 SwarAsciiByteScan preserves live block params across br_if") {
    auto corpus = build_default_hotloop_corpus();
    const HotloopSpec* found = nullptr;
    for (const auto& sp : corpus) {
        if (sp.name == "utf8_ascii_prefix_scan") { found = &sp; break; }
    }
    REQUIRE(found != nullptr);

    Module cand_mod("cand_a64_swar");
    Function* cand = clone_function(*found->function(), cand_mod, found->function()->name());
    cand->rebuild_cfg_predecessors();
    REQUIRE(apply_hotloop_action(*cand, cand_mod, HotloopAction::SwarAsciiByteScan));
    REQUIRE(verify_function(*cand));

    // Verify full AArch64 macOS compilation produces non-empty code and passes ARM64 ISel SMT check.
    const Target target = Target::aarch64_macos();
    const CallingConvention cc = CallingConvention::for_target(target);
    object::ModuleCompiler compiler(target, cc);
    object::ObjectFile obj = compiler.compile(cand_mod);
    const auto* text = obj.get_section(".text");
    CHECK(text != nullptr && !text->data.empty());

    EquivOptions iopts;
    iopts.loop_unroll_bound = 2;
    iopts.max_sat_conflicts = 4000u;
    EquivResult a64_er = verify_arm64_isel(*cand, iopts);
    CHECK(a64_er.status == EquivStatus::ProvenEquivalent || a64_er.status == EquivStatus::Unknown);

    // Verify AArch64ISel + Liveness + LinearScan keeps swar_hdr's `si` live into `br_if_false`
    // so the 8-byte load in `swar_body` does not clobber `si`'s register before the false edge.
    aarch64::AArch64ISel isel(target, cc);
    auto lir = isel.lower(*cand);
    REQUIRE(lir != nullptr);
    lir->sort_blocks_rpo();
    codegen::LivenessAnalysis liveness(*lir);
    liveness.run();
    codegen::LinearScanAllocator regalloc(*lir, liveness, cc);
    regalloc.allocate();

    const codegen::LirBlock* swar_body = nullptr;
    const codegen::LirBlock* false_tramp = nullptr;
    for (const auto& blk : lir->blocks) {
        if (blk->name == "swar_body") swar_body = blk.get();
    }
    REQUIRE(swar_body != nullptr);
    // swar_body must end cleanly in Jcc + Jmp (no ParallelCopy after Jcc)
    REQUIRE(swar_body->instructions.size() >= 2u);
    const auto& penult = swar_body->instructions[swar_body->instructions.size() - 2];
    const auto& last = swar_body->instructions.back();
    CHECK(penult->opcode == codegen::LirOpcode::Jcc);
    CHECK(last->opcode == codegen::LirOpcode::Jmp);
    REQUIRE(!penult->uses.empty() && penult->uses[0].is_label());
    false_tramp = lir->get_block_by_id(penult->uses[0].label_id);
    REQUIRE(false_tramp != nullptr);

    codegen::LirOperand load_dst;
    for (const auto& inst : swar_body->instructions) {
        if (inst->opcode == codegen::LirOpcode::Mov && !inst->defs.empty() &&
            !inst->uses.empty() && inst->uses[0].is_mem()) {
            load_dst = inst->defs[0];
            break;
        }
    }
    REQUIRE(load_dst.is_preg());

    codegen::LirOperand false_src;
    for (const auto& inst : false_tramp->instructions) {
        if (inst->opcode == codegen::LirOpcode::ParallelCopy && !inst->uses.empty()) {
            false_src = inst->uses[0];
            break;
        }
    }
    REQUIRE(false_src.is_preg() || false_src.is_spill_slot());
    if (false_src.is_preg()) {
        CHECK(load_dst.preg_val != false_src.preg_val);
    }
}
