#pragma once

// Extended end-to-end proof-bundle tests included by `test_formal_pipeline_tv.cpp`:
//   1. Multi-function 8-tier + GC stack-map proof bundle (positive + atomic failure)
//   2. Inductive loop proof bundle (`try_loop_induction`, positive + negative + CLI)
//   3. SLP SIMD 5-tier proof bundle (SSE2 + AVX2 + ARM64 NEON + stack maps + negative + CLI)
//   4. Deopt/OSR guard proof bundle (`stage == "deopt_guard"`, positive + negative)
//   5. GC-root safepoint stack-map verification inside `export_full_pipeline_proof_bundle`

#include <brass/mir/builder.hpp>
#include <brass/mir/slp_vectorize.hpp>

TEST_CASE("Formal Pipeline TV - Multi-Function, Loop-Inductive, SLP SIMD, Deopt-Guard & Stack-Map Proof Bundles") {
    auto verify_bundle_c11 = [](const std::filesystem::path& bdir) {
#if defined(BRASS_LRAT_CHECK_PATH)
        std::string cmd = quote_arg(BRASS_LRAT_CHECK_PATH) + " --bundle --require-lrat " +
                          quote_arg(bdir.string()) + quiet_redir();
#if defined(_WIN32)
        cmd = "\"" + cmd + "\"";
#endif
        CHECK_EQ(run_proc_exit(cmd), 0);
#else
        (void)bdir;
#endif
    };

    auto count_bundle_files = [](const std::filesystem::path& dir) -> size_t {
        if (!std::filesystem::exists(dir)) return 0;
        size_t n = 0;
        for (const auto& entry : std::filesystem::directory_iterator(dir)) {
            const auto ext = entry.path().extension();
            if (ext == ".cnf" || ext == ".lrat") ++n;
        }
        return n;
    };

    // 1) Multi-function 8-tier + GC stack-map bundle (3 functions, 24 tiers, 12 stack-map checks, 48 LRAT VCs)
    {
        static const char* kMultiSrc = R"(
module @multi_bundle
func @arith_fold(%a: i64, %b: i64) -> i64 {
bb0:
  %c0 = iconst.i64 0
  %x0 = add.i64 %a, %c0
  %x1 = sub.i64 %x0, %b
  %x2 = add.i64 %x1, %b
  ret %x2
}
func @branch_opt(%a: i64, %b: i64) -> i64 {
bb0:
  %c0 = iconst.i64 0
  %x0 = add.i64 %a, %c0
  %x1 = add.i64 %a, %b
  %x2 = add.i64 %x0, %b
  %lt = slt.i64 %x1, %x2
  br_if %lt, bb1, bb2
bb1:
  %d = sub.i64 %x1, %b
  br bb3(%d)
bb2:
  %e = xor.i64 %x2, %a
  br bb3(%e)
bb3(%v: i64):
  ret %v
}
func @mem_rle(%p: ptr, %v: i64) -> i64 {
bb0:
  store.i64 %p, 0, %v
  %r1 = load.i64 %p, 0
  %r2 = add.i64 %r1, %v
  ret %r2
}
)";
        auto before_mod = parse_verified_mir(kMultiSrc);
        auto after_mod = clone_module(*before_mod);
        gvn_module(*after_mod);
        sccp_module(*after_mod);
        cfg_simplify_module(*after_mod);

        ScopedBundleTempDir tmp("multi_8tier");
        FullPipelineProofBundleOptions opts;
        auto rep = export_full_pipeline_proof_bundle(*before_mod, *after_mod, tmp.path.string(), opts);
        if (!rep.ok) std::cerr << "multi_8tier error: " << rep.error << "\n";
        REQUIRE(rep.ok);
        CHECK_EQ(rep.functions_certified, size_t{3});
        CHECK_EQ(rep.tiers_certified, size_t{24});
        CHECK_EQ(rep.stack_maps_verified, size_t{12});
        CHECK_EQ(rep.lrat_vcs_exported, size_t{48});
        verify_bundle_c11(tmp.path);

        // Negative: corrupt one function in the 3-function module -> atomic failure, stale manifest removed
        auto bad_after = clone_module(*after_mod);
        Function* bad_mem = bad_after->get_function("mem_rle");
        REQUIRE(bad_mem != nullptr);
        bool mutated = false;
        for (BasicBlock* bb : bad_mem->blocks()) {
            for (Instruction* inst = bb->head(); inst; inst = inst->next()) {
                if (inst->opcode() == Opcode::add) {
                    inst->set_opcode(Opcode::sub);
                    mutated = true;
                }
            }
        }
        REQUIRE(mutated);
        ScopedBundleTempDir tmp_bad("multi_8tier_bad");
        {
            std::ofstream f(tmp_bad.path / "manifest.json", std::ios::binary);
            f << "{\"format\":\"brass-proof-bundle-v1\",\"entries\":[]}\n";
        }
        auto rbad = export_full_pipeline_proof_bundle(*before_mod, *bad_after, tmp_bad.path.string(), opts);
        CHECK(!rbad.ok);
        CHECK(!std::filesystem::exists(tmp_bad.path / "manifest.json"));
        CHECK_EQ(count_bundle_files(tmp_bad.path), size_t{0});
    }

    // 2) Inductive loop proof bundle (`try_loop_induction` positive + disabled + buggy loop + CLI)
    {
        static const char* kLoopSrc = R"(
module @loop_bundle
func @sum_loop(%n: i64) -> i64 {
entry:
  %z = iconst.i64 0
  br header(%z, %z)
header(%i: i64, %acc: i64):
  %cond = slt.i64 %i, %n
  br_if %cond, body, exit
body:
  %c0 = iconst.i64 0
  %i0 = add.i64 %i, %c0
  %acc2 = add.i64 %acc, %i0
  %one = iconst.i64 1
  %i2 = add.i64 %i, %one
  br header(%i2, %acc2)
exit:
  ret %acc
}
)";
        auto before_mod = parse_verified_mir(kLoopSrc);
        auto after_mod = clone_module(*before_mod);
        gvn_module(*after_mod);
        sccp_module(*after_mod);
        cfg_simplify_module(*after_mod);

        FullPipelineProofBundleOptions lopts;
        lopts.include_mir_end_to_end = true;
        lopts.try_loop_induction = true;
        lopts.include_x64_isel = false;
        lopts.include_x64_regalloc = false;
        lopts.include_x64_emit = false;
        lopts.include_x64_stack_map = false;
        lopts.include_arm64_isel = false;
        lopts.include_arm64_regalloc = false;
        lopts.include_arm64_emit = false;
        lopts.include_arm64_stack_map = false;
        lopts.include_bytecode_emit = false;

        ScopedBundleTempDir tmp("loop_inductive");
        auto rep = export_full_pipeline_proof_bundle(*before_mod, *after_mod, tmp.path.string(), lopts);
        if (!rep.ok) std::cerr << "loop_inductive error: " << rep.error << "\n";
        REQUIRE(rep.ok);
        CHECK_EQ(rep.functions_certified, size_t{1});
        CHECK_EQ(rep.loop_inductive_certified, size_t{1});
        CHECK(rep.lrat_vcs_exported >= size_t{1});
        verify_bundle_c11(tmp.path);

        // Negative 2a: disabling `try_loop_induction` must reject the unbounded loop
        lopts.try_loop_induction = false;
        ScopedBundleTempDir tmp_no_ind("loop_no_ind");
        auto r_no_ind = export_full_pipeline_proof_bundle(*before_mod, *after_mod, tmp_no_ind.path.string(), lopts);
        CHECK(!r_no_ind.ok);
        CHECK(!std::filesystem::exists(tmp_no_ind.path / "manifest.json"));

        // Negative 2b: buggy loop step (+2 instead of +1) must fail even with `try_loop_induction = true`
        lopts.try_loop_induction = true;
        auto bad_loop = parse_verified_mir(R"(
module @loop_bundle_bad
func @sum_loop(%n: i64) -> i64 {
entry:
  %z = iconst.i64 0
  br header(%z, %z)
header(%i: i64, %acc: i64):
  %cond = slt.i64 %i, %n
  br_if %cond, body, exit
body:
  %acc2 = add.i64 %acc, %i
  %two = iconst.i64 2
  %i2 = add.i64 %i, %two
  br header(%i2, %acc2)
exit:
  ret %acc
}
)");
        ScopedBundleTempDir tmp_bad("loop_bad");
        auto r_bad = export_full_pipeline_proof_bundle(*before_mod, *bad_loop, tmp_bad.path.string(), lopts);
        CHECK(!r_bad.ok);
        CHECK(!std::filesystem::exists(tmp_bad.path / "manifest.json"));
        CHECK_EQ(count_bundle_files(tmp_bad.path), size_t{0});

#if defined(BRASS_OPT_PATH) && defined(BRASS_LRAT_CHECK_PATH)
        ScopedBundleTempDir tmp_cli("loop_cli");
        auto in_mir = tmp_cli.path / "loop.mir";
        auto bdir = tmp_cli.path / "bundle";
        {
            std::ofstream f(in_mir, std::ios::binary);
            REQUIRE(f.is_open());
            f << kLoopSrc;
        }
        std::string cmd = quote_arg(BRASS_OPT_PATH) +
                          " --gvn --sccp --cfg-simplify --emit-proof-bundle=" +
                          quote_arg(bdir.string()) + " " + quote_arg(in_mir.string()) +
                          " -o " + quote_arg((tmp_cli.path / "out.mir").string()) + quiet_redir();
#if defined(_WIN32)
        cmd = "\"" + cmd + "\"";
#endif
        CHECK_EQ(run_proc_exit(cmd), 0);
        verify_bundle_c11(bdir);
#endif
    }

    // 3) SLP SIMD 5-tier proof bundle (MIR + x64 SSE2/AVX2 ISel/RA + ARM64 NEON ISel/RA + GC stack maps)
    {
        static const char* kSlpSrc = R"(
module @slp_bundle
func @slp_add4(%a: ptr, %b: ptr, %out: ptr) -> i32 {
entry:
  %a0 = load.i32 %a, 0
  %a1 = load.i32 %a, 4
  %a2 = load.i32 %a, 8
  %a3 = load.i32 %a, 12
  %b0 = load.i32 %b, 0
  %b1 = load.i32 %b, 4
  %b2 = load.i32 %b, 8
  %b3 = load.i32 %b, 12
  %s0 = add.i32 %a0, %b0
  %s1 = add.i32 %a1, %b1
  %s2 = add.i32 %a2, %b2
  %s3 = add.i32 %a3, %b3
  store.i32 %out, 0, %s0
  store.i32 %out, 4, %s1
  store.i32 %out, 8, %s2
  store.i32 %out, 12, %s3
  %z = iconst.i32 0
  ret %z
}
)";
        auto before_mod = parse_verified_mir(kSlpSrc);
        auto after_mod = clone_module(*before_mod);
        Function* fa = after_mod->get_function("slp_add4");
        REQUIRE(fa != nullptr);
        SlpOptions slp_opts;
        REQUIRE(slp_vectorize_function(*fa, slp_opts));
        fa->rebuild_cfg_predecessors();
        gvn_module(*after_mod);

        FullPipelineProofBundleOptions sopts;
        sopts.include_mir_end_to_end = true;
        sopts.include_x64_isel = true;
        sopts.include_x64_regalloc = true;
        sopts.include_x64_emit = false;
        sopts.include_x64_stack_map = true;
        sopts.include_arm64_isel = true;
        sopts.include_arm64_regalloc = true;
        sopts.include_arm64_emit = false;
        sopts.include_arm64_stack_map = true;
        sopts.include_bytecode_emit = false;

        for (bool avx : {false, true}) {
            sopts.x64_avx = avx;
            ScopedBundleTempDir tmp(avx ? "slp_5tier_avx" : "slp_5tier_sse2");
            auto rep = export_full_pipeline_proof_bundle(*before_mod, *after_mod, tmp.path.string(), sopts);
            if (!rep.ok) std::cerr << "slp_5tier (avx=" << avx << ") error: " << rep.error << "\n";
            REQUIRE(rep.ok);
            CHECK_EQ(rep.functions_certified, size_t{1});
            CHECK_EQ(rep.tiers_certified, size_t{5});
            CHECK_EQ(rep.stack_maps_verified, size_t{4});
            CHECK_EQ(rep.lrat_vcs_exported, size_t{10});
            verify_bundle_c11(tmp.path);
        }

        // Negative: corrupt `vadd` -> `vsub` in SLP-vectorized MIR -> rejected atomically
        auto bad_slp = clone_module(*after_mod);
        bool mutated = false;
        for (BasicBlock* bb : bad_slp->get_function("slp_add4")->blocks()) {
            for (Instruction* inst = bb->head(); inst; inst = inst->next()) {
                if (inst->opcode() == Opcode::vadd) {
                    inst->set_opcode(Opcode::vsub);
                    mutated = true;
                }
            }
        }
        REQUIRE(mutated);
        ScopedBundleTempDir tmp_bad("slp_5tier_bad");
        auto rbad = export_full_pipeline_proof_bundle(*before_mod, *bad_slp, tmp_bad.path.string(), sopts);
        CHECK(!rbad.ok);
        CHECK(!std::filesystem::exists(tmp_bad.path / "manifest.json"));
        CHECK_EQ(count_bundle_files(tmp_bad.path), size_t{0});

#if defined(BRASS_OPT_PATH) && defined(BRASS_LRAT_CHECK_PATH)
        ScopedBundleTempDir tmp_cli("slp_cli");
        auto in_mir = tmp_cli.path / "slp.mir";
        auto bdir = tmp_cli.path / "bundle";
        {
            std::ofstream f(in_mir, std::ios::binary);
            REQUIRE(f.is_open());
            f << kSlpSrc;
        }
        auto run_sh = [](std::string inner) -> int {
#if defined(_WIN32)
            inner = "\"" + inner + "\"";
#endif
            return run_proc_exit(inner);
        };
        CHECK_EQ(run_sh(quote_arg(BRASS_OPT_PATH) +
                        " --slp --gvn --emit-isel-proof-bundle=" + quote_arg(bdir.string()) +
                        " " + quote_arg(in_mir.string()) +
                        " -o " + quote_arg((tmp_cli.path / "out.mir").string()) + quiet_redir()), 0);
        verify_bundle_c11(bdir);
        // Combining --emit-isel-proof-bundle with --emit-full-proof-bundle must fail cleanly.
        CHECK_EQ(run_sh(quote_arg(BRASS_OPT_PATH) +
                        " --emit-isel-proof-bundle=" + quote_arg(bdir.string()) +
                        " --emit-full-proof-bundle=" + quote_arg(bdir.string()) +
                        " " + quote_arg(in_mir.string()) + quiet_redir()), 1);
#endif
    }

    // 4) Deopt/OSR Guard proof bundle (`stage == "deopt_guard"`, positive + negative)
    {
        auto build_deopt_mods = [](bool buggy_state_map,
                                   std::unique_ptr<Module>& out_tier0_mod,
                                   std::unique_ptr<Module>& out_opt_mod) {
            out_tier0_mod = std::make_unique<Module>("deopt_tier0");
            {
                Function* fn = out_tier0_mod->create_function("deopt_fn", Type::i64(), {Type::i64(), Type::i64()});
                Builder b(*fn);
                BasicBlock* entry = b.append_block("entry");
                Value* pa = b.add_block_param(entry, Type::i64());
                Value* pb = b.add_block_param(entry, Type::i64());
                BasicBlock* res_bb = b.append_block("resume_1");
                fn->add_resume_point(1, res_bb);
                Value* ra = b.add_block_param(res_bb, Type::i64());
                Value* rs = b.add_block_param(res_bb, Type::i64());
                b.position_at_end(entry);
                Value* s = b.build_add(pa, pb);
                b.build_br(res_bb, {pa, s});
                b.position_at_end(res_bb);
                b.build_ret(b.build_sub(rs, ra));
                fn->rebuild_cfg_predecessors();
            }
            out_opt_mod = std::make_unique<Module>("deopt_opt");
            {
                Function* fn = out_opt_mod->create_function("deopt_fn", Type::i64(), {Type::i64(), Type::i64()});
                Builder b(*fn);
                BasicBlock* entry = b.append_block("entry");
                Value* pa = b.add_block_param(entry, Type::i64());
                Value* pb = b.add_block_param(entry, Type::i64());
                b.position_at_end(entry);
                Value* s = b.build_add(pa, pb);
                Value* zero = b.build_iconst_i64(0);
                Value* cond = b.build_sge(pa, zero);
                Instruction* g = buggy_state_map
                    ? b.build_guard(cond, "deopt_1", {s, pa})
                    : b.build_guard(cond, "deopt_1", {pa, s});
                g->set_resume_id(1);
                b.build_ret(pb);
                fn->rebuild_cfg_predecessors();
            }
            DiagnosticReporter diag;
            REQUIRE(verify_module(*out_tier0_mod, &diag));
            REQUIRE(verify_module(*out_opt_mod, &diag));
        };

        std::unique_ptr<Module> t0_mod, opt_mod;
        build_deopt_mods(/*buggy_state_map=*/false, t0_mod, opt_mod);

        FullPipelineProofBundleOptions dopts;
        dopts.include_mir_end_to_end = true;
        dopts.include_deopt_guard = true;
        dopts.include_x64_isel = false;
        dopts.include_x64_regalloc = false;
        dopts.include_x64_emit = false;
        dopts.include_x64_stack_map = false;
        dopts.include_arm64_isel = false;
        dopts.include_arm64_regalloc = false;
        dopts.include_arm64_emit = false;
        dopts.include_arm64_stack_map = false;
        dopts.include_bytecode_emit = false;

        ScopedBundleTempDir tmp("deopt_guard");
        auto rep = export_full_pipeline_proof_bundle(*t0_mod, *opt_mod, tmp.path.string(), dopts);
        if (!rep.ok) std::cerr << "deopt_guard error: " << rep.error << "\n";
        REQUIRE(rep.ok);
        CHECK_EQ(rep.functions_certified, size_t{1});
        CHECK_EQ(rep.deopt_guards_certified, size_t{1});
        CHECK(rep.lrat_vcs_exported >= size_t{1});
        bool saw_deopt_stage = false;
        for (const auto& e : rep.entries) {
            if (e.stage == "deopt_guard") saw_deopt_stage = true;
        }
        CHECK(saw_deopt_stage);
        verify_bundle_c11(tmp.path);

        // Negative: swapped guard state-map operands must fail certification atomically
        std::unique_ptr<Module> t0_bad, opt_bad;
        build_deopt_mods(/*buggy_state_map=*/true, t0_bad, opt_bad);
        ScopedBundleTempDir tmp_bad("deopt_guard_bad");
        auto rbad = export_full_pipeline_proof_bundle(*t0_bad, *opt_bad, tmp_bad.path.string(), dopts);
        CHECK(!rbad.ok);
        CHECK(!std::filesystem::exists(tmp_bad.path / "manifest.json"));
        CHECK_EQ(count_bundle_files(tmp_bad.path), size_t{0});

        // Negative 4b: include_deopt_guard=true with include_mir_end_to_end=false must NOT silently
        // skip doubly-guarded or unguarded functions!
        {
            FullPipelineProofBundleOptions deopt_only = dopts;
            deopt_only.include_mir_end_to_end = false;
            ScopedBundleTempDir tmp_dg("deopt_doubly_guarded");
            auto r_dg = export_full_pipeline_proof_bundle(*opt_mod, *opt_mod, tmp_dg.path.string(), deopt_only);
            CHECK(!r_dg.ok);
            CHECK(!std::filesystem::exists(tmp_dg.path / "manifest.json"));

            ScopedBundleTempDir tmp_ug("deopt_unguarded");
            auto r_ug = export_full_pipeline_proof_bundle(*t0_mod, *t0_mod, tmp_ug.path.string(), deopt_only);
            CHECK(!r_ug.ok);
            CHECK(!std::filesystem::exists(tmp_ug.path / "manifest.json"));
        }
    }

    // 5) GC-root safepoint stack-map verification inside `export_full_pipeline_proof_bundle` (x64 + ARM64)
    {
        auto gc_mod = std::make_unique<Module>("gc_safepoint_bundle");
        {
            Function* fn = gc_mod->create_function(
                "gc_root_fn", Type::gcref(), {Type::gcref(), Type::gcref(), Type::i64()});
            Builder b(*fn);
            BasicBlock* entry = b.append_block("entry");
            Value* r0 = b.add_block_param(entry, Type::gcref());
            (void)b.add_block_param(entry, Type::gcref());
            Value* n = b.add_block_param(entry, Type::i64());
            b.position_at_end(entry);
            Value* c0 = b.build_iconst_i64(0);
            Value* n0 = b.build_add(n, c0);
            (void)n0;
            b.build_safepoint();
            b.build_ret(r0);
            fn->rebuild_cfg_predecessors();
        }
        DiagnosticReporter diag;
        REQUIRE(verify_module(*gc_mod, &diag));
        auto gc_opt = clone_module(*gc_mod);
        gvn_module(*gc_opt);

        FullPipelineProofBundleOptions gopts;
        gopts.include_mir_end_to_end = true;
        gopts.include_x64_isel = false;
        gopts.include_x64_regalloc = false;
        gopts.include_x64_emit = false;
        gopts.include_x64_stack_map = true;
        gopts.include_arm64_isel = false;
        gopts.include_arm64_regalloc = false;
        gopts.include_arm64_emit = false;
        gopts.include_arm64_stack_map = true;
        gopts.include_bytecode_emit = false;

        ScopedBundleTempDir tmp("gc_stackmap_bundle");
        auto rep = export_full_pipeline_proof_bundle(*gc_mod, *gc_opt, tmp.path.string(), gopts);
        if (!rep.ok) std::cerr << "gc_stackmap_bundle error: " << rep.error << "\n";
        REQUIRE(rep.ok);
        CHECK_EQ(rep.functions_certified, size_t{1});
        CHECK_EQ(rep.stack_maps_verified, size_t{4}); // x64 liveness + x64 emit + arm64 liveness + arm64 emit
        CHECK(rep.lrat_vcs_exported >= size_t{1});
        verify_bundle_c11(tmp.path);

        // Negative 5b: corrupted GC function (returns wrong gcref %r1 instead of %r0) must fail atomically
        auto gc_bad = std::make_unique<Module>("gc_safepoint_bad");
        {
            Function* fn = gc_bad->create_function(
                "gc_root_fn", Type::gcref(), {Type::gcref(), Type::gcref(), Type::i64()});
            Builder b(*fn);
            BasicBlock* entry = b.append_block("entry");
            (void)b.add_block_param(entry, Type::gcref());
            Value* r1 = b.add_block_param(entry, Type::gcref());
            (void)b.add_block_param(entry, Type::i64());
            b.position_at_end(entry);
            b.build_safepoint();
            b.build_ret(r1);
            fn->rebuild_cfg_predecessors();
        }
        REQUIRE(verify_module(*gc_bad, &diag));
        ScopedBundleTempDir tmp_bad("gc_stackmap_bad");
        auto rbad = export_full_pipeline_proof_bundle(*gc_mod, *gc_bad, tmp_bad.path.string(), gopts);
        CHECK(!rbad.ok);
        CHECK(!std::filesystem::exists(tmp_bad.path / "manifest.json"));
        CHECK_EQ(count_bundle_files(tmp_bad.path), size_t{0});
    }
}
