#include <brass/mir/pass_pipeline.hpp>
#include <brass/mir/pass_catalog.hpp>
#include <brass/target/host_cpu.hpp>

namespace brass {

Pipeline pass_pipeline(const PassPipelineOptions& options) {
    Pipeline p;
    if (options.enable_sroa) p.add(passes::sroa());
    if (options.enable_inlining) {
        if (options.enable_speculative_inlining) p.add(passes::speculative_devirtualization());
        p.add(passes::inline_calls(options.inliner));
        // Inlined bodies bring their allocations into the caller.
        if (options.enable_sroa) p.add(passes::sroa("sroa 2"));
    }
    // Before GVN, so a rewritten `x / 2` and a written `x * 0.5` merge.
    if (options.enable_fdiv_pow2) p.add(passes::fdiv_pow2());
    if (options.enable_gvn) p.add(passes::gvn());
    if (options.enable_gvn_pre) p.add(passes::gvn_pre(options.pre_stats));
    if (options.enable_sccp) p.add(passes::sccp(options.enable_guard_elim));
    if (options.enable_cfg_simplify) p.add(passes::cfg_simplify());
    if (options.enable_loop_unswitch) p.add(passes::loop_unswitch(options.loop, false));
    if (options.enable_jump_threading) p.add(passes::jump_threading(options.loop, false));
    if ((options.enable_loop_unswitch || options.enable_jump_threading) && options.enable_cfg_simplify) {
        p.add(passes::cfg_simplify("cfg_simplify 2"));
    }
    if (options.enable_gvn && options.enable_sccp && options.enable_cfg_simplify) {
        p.add(passes::gvn_follow_up(options.enable_guard_elim));
    }
    if (options.enable_topology_opt) {
        p.add(passes::topology_opt());
    }
    if (options.enable_hotloop_opt) {
        p.add(passes::hotloop_opt());
    }
    // The early BCE run, before loop restructuring; the loop stage runs the
    // late one ("bce 2").
    if (options.enable_bce) {
        p.add(passes::bce("bce", options.dump_range_stats, options.range_stats, false));
    }
    LoopOptOptions loops = options.loop;
    loops.enable_sroa = false;
    if (options.enable_loop_unswitch && loops.enable_f64_demote) loops.enable_loop_unswitch = true;
    if (options.enable_jump_threading && loops.enable_f64_demote) loops.enable_jump_threading = true;
    p.append(loop_pipeline(loops));
    if (options.enable_topology_opt) {
        p.add(passes::topology_opt("topology_opt 2"));
    }
    if (options.enable_smt_guard_elim) {
        SmtGuardElimOptions smt_opts;
        smt_opts.max_sat_conflicts = options.superopt_max_sat_conflicts;
        p.add(passes::smt_guard_elim(smt_opts, options.smt_guard_max_func_insts));
    }
    if (options.enable_superopt) {
        SuperoptOptions so_opts;
        so_opts.max_sat_conflicts = options.superopt_max_sat_conflicts;
        p.add(passes::mir_superopt(so_opts, options.superopt_max_func_insts));
    }
    // After the loop stage, whose f64 demotion turns a proven-integral
    // `frem` into an `smod` the expansion would only get in the way of.
    if (options.enable_float_rem_inline) p.add(passes::float_rem_inline());
    // Late: GVN has merged equal operands and LICM moved invariant calls, and
    // the fused call, which writes its slot, is no pure call they could move.
    p.add(passes::sincos_fuse());
    if (options.enable_wbe) p.add(passes::write_barrier_elim(options.dump_wbe_stats));
    // Last: every pass that reads a block's computations where the front end
    // put them has run.
    p.add(passes::code_sinking());
    p.add(passes::untag_reuse());
    p.add(passes::fp_load());
    return p;
}

bool run_pass_pipeline(Module& mod, const PassPipelineOptions& options,
                       const PassPipelineHooks& hooks) {
    return run_pipeline(mod, pass_pipeline(options), hooks).completed;
}

PassPipelineOptions production_pass_pipeline_options() {
    PassPipelineOptions p;
    p.enable_sroa = true;
    p.enable_inlining = false;
    p.enable_speculative_inlining = false;
    p.inliner.only_inline_leaf_functions = true;
    p.enable_gvn = true;
    p.enable_gvn_pre = true;
    p.enable_sccp = true;
    p.enable_guard_elim = true;
    p.enable_cfg_simplify = true;
    p.enable_loop_unswitch = true;
    p.enable_jump_threading = true;
    p.enable_bce = true;
    p.enable_wbe = true;

    LoopOptOptions& l = p.loop;
    l.enable_fp_reassociation = false;
    l.enable_f64_demote = true;
    l.enable_vectorize = true;
    l.enable_slp = true;
    l.enable_loop_tile = true;
    l.tile_size_i = 16;
    l.tile_size_j = 16;
    l.enable_sroa = true;
    l.enable_gvn = true;
    l.enable_sccp = true;
    l.enable_guard_elim = true;
    l.enable_cfg_simplify = true;
    l.enable_loop_unswitch = true;
    l.enable_jump_threading = true;
    l.enable_trace_layout = true;
    l.enable_partial_escape = true;
    l.enable_allocation_sinking = true;
    l.enable_loop_fusion = true;
    l.enable_loop_distribution = true;
    l.enable_array_contraction = true;
    l.enable_parallel_loops = false;
    l.parallel_threshold = 1000;
    l.parallel_workers = 0;
    l.enable_bce = true;
    // The vector width follows what the CPU running it supports.
    if (host_has_avx2()) {
        l.enable_avx2 = true;
        l.vector_width = 256;
    }
    l.enable_fma = host_has_fma();
#if defined(__aarch64__) || defined(_M_ARM64)
    // NEON is 128 bits wide.
    l.vector_width = 128;
    l.enable_neon = true;
#endif
    return p;
}

} // namespace brass
