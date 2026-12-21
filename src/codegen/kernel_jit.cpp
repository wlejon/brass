#include <brass/codegen/kernel_jit.hpp>
#include <brass/target/target.hpp>
#include <brass/target/host_cpu.hpp>
#include <brass/mir/printer.hpp>
#include <iostream>
#include <brass/mir/loop_opt.hpp>
#include <brass/mir/pass_catalog.hpp>
#include <brass/mir/pass_pipeline.hpp>
#include <brass/mir/smt_guard_elim.hpp>
#include <brass/mir/superopt.hpp>
#include <brass/mir/scalar_opt.hpp>
#include <brass/mir/sroa.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <brass/runtime/parallel_runtime.hpp>
#include <brass/core/diagnostics.hpp>

#include <cmath>
#include <stdexcept>
#include <vector>
#include <algorithm>

namespace brass::codegen {

// ============================================================================
// KernelBuilder Implementation
// ============================================================================

KernelBuilder::KernelBuilder(Module& mod, Function* fn)
    : owned_builder_(std::make_unique<Builder>(mod)),
      b_(*owned_builder_) {
    if (fn) {
        b_.set_function(fn);
    }
}

Value* KernelBuilder::relu(Value* val) {
    if (!val) return nullptr;
    if (val->type().is_vector()) {
        Value* z = b_.build_vzero(val->type());
        return b_.build_vmax(val, z);
    }
    Value* zero = b_.build_fconst_f64(0.0);
    Value* cond = b_.build_sgt(val, zero);
    return b_.build_select(cond, val, zero);
}

Value* KernelBuilder::relu_bias(Value* val, Value* bias) {
    if (!val || !bias) return nullptr;
    Value* sum = val->type().is_vector() ? b_.build_vadd(val, bias) : b_.build_add(val, bias);
    return relu(sum);
}

// ============================================================================
// KernelJit Implementation
// ============================================================================

KernelJit::KernelJit(const KernelOptions& options, Target target)
    : options_(options), target_(target) {
    if (options_.parallel_workers > 0) {
        brass_set_parallel_workers(options_.parallel_workers);
    }
}

void KernelJit::set_parallel_workers(uint32_t workers) {
    options_.parallel_workers = workers;
    brass_set_parallel_workers(workers);
}

uint32_t KernelJit::get_parallel_workers() const {
    if (options_.parallel_workers > 0) {
        return options_.parallel_workers;
    }
    return brass_get_parallel_workers();
}

void KernelJit::register_external_symbol(std::string_view name, void* address) {
    external_symbols_[std::string(name)] = address;
}

void KernelJit::setup_default_symbols(codegen::JitExecutionEngine& engine) const {
    // Parallel Runtime Symbols
    engine.register_external_symbol("brass_parallel_for", reinterpret_cast<void*>(&brass::runtime::parallel_for_entry));
    engine.register_external_symbol("brass_parallel_for_multi", reinterpret_cast<void*>(&brass::runtime::parallel_for_multi_entry));
    engine.register_external_symbol("brass_set_parallel_workers", reinterpret_cast<void*>(&brass_set_parallel_workers));
    engine.register_external_symbol("brass_get_parallel_workers", reinterpret_cast<void*>(&brass_get_parallel_workers));
    engine.register_external_symbol("brass_parallel_reduce_i64", reinterpret_cast<void*>(&brass::runtime::parallel_reduce_i64));
    engine.register_external_symbol("brass_parallel_reduce_f64", reinterpret_cast<void*>(&brass::runtime::parallel_reduce_f64));
    engine.register_external_symbol("brass_parallel_reduce_slot_i64", reinterpret_cast<void*>(&brass::runtime::parallel_reduce_slot_i64));
    engine.register_external_symbol("brass_parallel_reduce_slot_f64", reinterpret_cast<void*>(&brass::runtime::parallel_reduce_slot_f64));
    engine.register_external_symbol("brass_parallel_alloc_context", reinterpret_cast<void*>(&brass::runtime::parallel_alloc_context));
    engine.register_external_symbol("brass_parallel_free_context", reinterpret_cast<void*>(&brass::runtime::parallel_free_context));

    static const auto rsqrt_f = +[](float x) -> float {
        return 1.0f / std::sqrt(x);
    };
    static const auto rsqrt_d = +[](double x) -> double { return 1.0 / std::sqrt(x); };
    static const auto i32_to_f32_f = +[](int32_t x) -> float { return static_cast<float>(x); };
    static const auto f32_to_i32_f = +[](float x) -> int32_t { return static_cast<int32_t>(x); };
    static const auto ptx_load_u8_f = +[](const uint8_t* ptr, int32_t off) -> int32_t {
        return static_cast<int32_t>(ptr[off]);
    };
    static const auto ptx_store_u8_f = +[](uint8_t* ptr, int32_t val, int32_t off) -> void {
        ptr[off] = static_cast<uint8_t>(val);
    };
    engine.register_external_symbol("sqrt", reinterpret_cast<void*>(static_cast<double(*)(double)>(&std::sqrt)));
    engine.register_external_symbol("sqrtf", reinterpret_cast<void*>(static_cast<float(*)(float)>(&std::sqrt)));
    engine.register_external_symbol("rsqrt", reinterpret_cast<void*>(rsqrt_d));
    engine.register_external_symbol("rsqrtf", reinterpret_cast<void*>(rsqrt_f));
    engine.register_external_symbol("i32_to_f32", reinterpret_cast<void*>(i32_to_f32_f));
    engine.register_external_symbol("f32_to_i32", reinterpret_cast<void*>(f32_to_i32_f));
    engine.register_external_symbol("ptx_f32_to_i32", reinterpret_cast<void*>(f32_to_i32_f));
    engine.register_external_symbol("ptx_i32_to_f32", reinterpret_cast<void*>(i32_to_f32_f));
    engine.register_external_symbol("ptx_load_u8", reinterpret_cast<void*>(ptx_load_u8_f));
    engine.register_external_symbol("ptx_store_u8", reinterpret_cast<void*>(ptx_store_u8_f));
    engine.register_external_symbol("floor", reinterpret_cast<void*>(static_cast<double(*)(double)>(&std::floor)));
    engine.register_external_symbol("floorf", reinterpret_cast<void*>(static_cast<float(*)(float)>(&std::floor)));
    engine.register_external_symbol("exp", reinterpret_cast<void*>(static_cast<double(*)(double)>(&std::exp)));
    engine.register_external_symbol("expf", reinterpret_cast<void*>(static_cast<float(*)(float)>(&std::exp)));
    engine.register_external_symbol("log", reinterpret_cast<void*>(static_cast<double(*)(double)>(&std::log)));
    engine.register_external_symbol("logf", reinterpret_cast<void*>(static_cast<float(*)(float)>(&std::log)));
    engine.register_external_symbol("fabs", reinterpret_cast<void*>(static_cast<double(*)(double)>(&std::fabs)));
    engine.register_external_symbol("fabsf", reinterpret_cast<void*>(static_cast<float(*)(float)>(&std::fabs)));
    engine.register_external_symbol("sin", reinterpret_cast<void*>(static_cast<double(*)(double)>(&std::sin)));
    engine.register_external_symbol("sinf", reinterpret_cast<void*>(static_cast<float(*)(float)>(&std::sin)));
    engine.register_external_symbol("cos", reinterpret_cast<void*>(static_cast<double(*)(double)>(&std::cos)));
    engine.register_external_symbol("cosf", reinterpret_cast<void*>(static_cast<float(*)(float)>(&std::cos)));
    engine.register_external_symbol("tanh", reinterpret_cast<void*>(static_cast<double(*)(double)>(&std::tanh)));
    engine.register_external_symbol("tanhf", reinterpret_cast<void*>(static_cast<float(*)(float)>(&std::tanh)));

    static const auto fmin_f = +[](float a, float b) -> float { return std::fmin(a, b); };
    static const auto fmax_f = +[](float a, float b) -> float { return std::fmax(a, b); };
    static const auto rcp_f = +[](float x) -> float { return 1.0f / x; };
    static const auto div_f = +[](float a, float b) -> float { return a / b; };
    static const auto clamp_f = +[](float x, float lo, float hi) -> float {
        return std::fmin(std::fmax(x, lo), hi);
    };
    static const auto mix_f = +[](float x, float y, float a) -> float {
        return x + (y - x) * a;
    };
    static const auto step_f = +[](float edge, float x) -> float {
        return x < edge ? 0.0f : 1.0f;
    };
    static const auto smoothstep_f = +[](float e0, float e1, float x) -> float {
        float t = std::fmin(std::fmax((x - e0) / (e1 - e0), 0.0f), 1.0f);
        return t * t * (3.0f - 2.0f * t);
    };
    static const auto fract_f = +[](float x) -> float { return x - std::floor(x); };
    static const auto sign_f = +[](float x) -> float {
        return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
    };
    engine.register_external_symbol("ptx_sin", reinterpret_cast<void*>(static_cast<float(*)(float)>(&std::sin)));
    engine.register_external_symbol("ptx_cos", reinterpret_cast<void*>(static_cast<float(*)(float)>(&std::cos)));
    engine.register_external_symbol("ptx_tanh", reinterpret_cast<void*>(static_cast<float(*)(float)>(&std::tanh)));
    engine.register_external_symbol("ptx_sqrt", reinterpret_cast<void*>(static_cast<float(*)(float)>(&std::sqrt)));
    engine.register_external_symbol("ptx_sqrt_rn", reinterpret_cast<void*>(static_cast<float(*)(float)>(&std::sqrt)));
    engine.register_external_symbol("ptx_rsqrt", reinterpret_cast<void*>(rsqrt_f));
    engine.register_external_symbol("ptx_fabs", reinterpret_cast<void*>(static_cast<float(*)(float)>(&std::fabs)));
    engine.register_external_symbol("ptx_fmin", reinterpret_cast<void*>(fmin_f));
    engine.register_external_symbol("ptx_fmax", reinterpret_cast<void*>(fmax_f));
    engine.register_external_symbol("ptx_ex2", reinterpret_cast<void*>(static_cast<float(*)(float)>(&std::exp2)));
    engine.register_external_symbol("ptx_lg2", reinterpret_cast<void*>(static_cast<float(*)(float)>(&std::log2)));
    engine.register_external_symbol("ptx_exp", reinterpret_cast<void*>(static_cast<float(*)(float)>(&std::exp)));
    engine.register_external_symbol("ptx_log", reinterpret_cast<void*>(static_cast<float(*)(float)>(&std::log)));
    engine.register_external_symbol("ptx_rcp", reinterpret_cast<void*>(rcp_f));
    engine.register_external_symbol("ptx_rcp_approx", reinterpret_cast<void*>(rcp_f));
    engine.register_external_symbol("ptx_div_approx", reinterpret_cast<void*>(div_f));
    engine.register_external_symbol("ptx_clamp", reinterpret_cast<void*>(clamp_f));
    engine.register_external_symbol("clampf", reinterpret_cast<void*>(clamp_f));
    engine.register_external_symbol("ptx_mix", reinterpret_cast<void*>(mix_f));
    engine.register_external_symbol("mixf", reinterpret_cast<void*>(mix_f));
    engine.register_external_symbol("ptx_step", reinterpret_cast<void*>(step_f));
    engine.register_external_symbol("stepf", reinterpret_cast<void*>(step_f));
    engine.register_external_symbol("ptx_smoothstep", reinterpret_cast<void*>(smoothstep_f));
    engine.register_external_symbol("smoothstepf", reinterpret_cast<void*>(smoothstep_f));
    engine.register_external_symbol("ptx_fract", reinterpret_cast<void*>(fract_f));
    engine.register_external_symbol("fractf", reinterpret_cast<void*>(fract_f));
    engine.register_external_symbol("ptx_sign", reinterpret_cast<void*>(sign_f));
    engine.register_external_symbol("signf", reinterpret_cast<void*>(sign_f));

    for (const auto& [name, addr] : external_symbols_) {
        engine.register_external_symbol(name, addr);
    }
}

std::vector<KernelLoopAnalysis> KernelJit::analyze_loops(Function& fn, const ParallelLoopOptions& options) const {
    fn.rebuild_cfg_predecessors();
    DominatorTree dom(fn);
    LoopAnalysis la(fn, dom);

    ParallelLoopOptions opts = options;
    if (opts.parallel_threshold == 1000 && options_.parallel_threshold != 1000) {
        opts.parallel_threshold = options_.parallel_threshold;
    }
    if (opts.parallel_workers == 0 && options_.parallel_workers != 0) {
        opts.parallel_workers = options_.parallel_workers;
    }
    if (!opts.allow_fp_reassociation && options_.enable_fp_reassociation) {
        opts.allow_fp_reassociation = true;
    }

    std::vector<KernelLoopAnalysis> results;
    for (LoopInfo* loop : la.post_order_loops()) {
        if (!loop || !loop->header()) continue;
        ParallelLoopInfo pli;
        analyze_parallel_loop(fn, *loop, dom, pli, opts);

        KernelLoopAnalysis kla;
        kla.is_parallelizable = pli.is_parallelizable();
        kla.is_doall = (pli.kind == LoopParallelKind::DOALL);
        kla.is_reduction = (pli.kind == LoopParallelKind::Reduction);
        kla.has_const_trip_count = pli.has_const_trip_count;
        kla.const_trip_count = pli.const_trip_count;
        kla.rejection_reason = pli.rejection_reason;

        for (const auto& dep : pli.dependences) {
            KernelDependenceInfo kdep;
            kdep.kind = dep.kind;
            kdep.dir = dep.dir;
            kdep.distance = dep.distance;
            kdep.has_distance = dep.has_distance;
            kdep.is_loop_carried = dep.is_loop_carried;
            kla.dependences.push_back(kdep);
        }

        results.push_back(std::move(kla));
    }
    return results;
}

bool KernelJit::auto_parallelize(Function& fn, const ParallelLoopOptions& options) const {
    fn.rebuild_cfg_predecessors();
    DominatorTree dom(fn);

    ParallelLoopOptions opts = options;
    if (opts.parallel_threshold == 1000 && options_.parallel_threshold != 1000) {
        opts.parallel_threshold = options_.parallel_threshold;
    }
    if (opts.parallel_workers == 0 && options_.parallel_workers != 0) {
        opts.parallel_workers = options_.parallel_workers;
    }
    if (!opts.allow_fp_reassociation && options_.enable_fp_reassociation) {
        opts.allow_fp_reassociation = true;
    }
    if (options_.parallel_stats && !opts.stats) {
        opts.stats = options_.parallel_stats;
    }

    return auto_parallelize_function(fn, dom, opts);
}

void KernelJit::run_kernel_optimizations(Module& mod) const {
    const bool is_host = (target_ == Target::host());
    const bool use_avx2 = options_.enable_avx2 && target_.is_x64() && (!is_host || host_has_avx2());
    const bool use_fma = options_.enable_fma && (!is_host || host_has_fma());

    // When MIR optimizations are off, still allow standalone auto-parallelization.
    if ((!options_.enable_optimizations || options_.opt_level < 1) && options_.enable_parallel) {
        std::vector<Function*> fns;
        for (Function* fn : mod.functions()) {
            if (fn) fns.push_back(fn);
        }
        for (Function* fn : fns) {
            fn->rebuild_cfg_predecessors();
            DominatorTree dom(*fn);
            ParallelLoopOptions par_opts;
            par_opts.parallel_threshold = options_.parallel_threshold;
            par_opts.parallel_workers = options_.parallel_workers;
            par_opts.allow_fp_reassociation =
                options_.enable_fp_reassociation || fn->allow_fp_reassociation() || mod.allow_fp_reassociation();
            par_opts.stats = options_.parallel_stats;
            auto_parallelize_function(*fn, dom, par_opts);
        }
        return;
    }

    // Production module pass pipeline (SROA, GVN, GVN-PRE, SCCP, unswitch,
    // jump threading, BCE, LICM, auto-parallelize after BCE/LICM, SLP,
    // vectorize, FMA, unroll, fdiv_pow2, topology_opt, hotloop_opt).
    if (options_.enable_optimizations && options_.opt_level >= 1) {
        const bool opt2 = options_.opt_level >= 2;
        PassPipelineOptions p_opts;
        p_opts.enable_sroa = options_.enable_sroa && opt2;
        p_opts.enable_inlining = false;
        p_opts.enable_speculative_inlining = false;
        p_opts.enable_gvn = true;
        p_opts.enable_gvn_pre = opt2;
        p_opts.enable_sccp = true;
        p_opts.enable_guard_elim = true;
        p_opts.enable_cfg_simplify = true;
        p_opts.enable_loop_unswitch = opt2;
        p_opts.enable_jump_threading = opt2;
        p_opts.enable_bce = options_.enable_bce && opt2;
        p_opts.enable_wbe = false; // numeric kernels have no GC write barriers
        p_opts.enable_float_rem_inline = true;
        p_opts.enable_fdiv_pow2 = true;
        p_opts.enable_topology_opt = opt2;
        p_opts.enable_hotloop_opt = opt2;
        p_opts.enable_smt_guard_elim = false;
        p_opts.enable_superopt = false;

        LoopOptOptions& loop_opts = p_opts.loop;
        loop_opts.enable_sroa = false; // already run at module level
        loop_opts.enable_bce = options_.enable_bce && opt2;
        loop_opts.enable_avx2 = use_avx2;
        loop_opts.enable_fma = use_fma;
        loop_opts.vector_width = use_avx2 ? 256u : 128u;
        loop_opts.enable_fp_reassociation = options_.enable_fp_reassociation || mod.allow_fp_reassociation();
        loop_opts.enable_vectorize = options_.enable_vectorize;
        loop_opts.enable_slp = options_.enable_slp;
        loop_opts.enable_unroll = options_.enable_unroll;
        loop_opts.unroll_factor = options_.unroll_factor;
        loop_opts.enable_f64_demote = false; // numerical kernels preserve explicit f64
        loop_opts.enable_parallel_loops = options_.enable_parallel;
        loop_opts.parallel_threshold = options_.parallel_threshold;
        loop_opts.parallel_workers = options_.parallel_workers;
        loop_opts.parallel_stats = options_.parallel_stats;

        run_pass_pipeline(mod, p_opts);

        if (opt2 && (options_.enable_smt_guard_elim || options_.enable_superopt)) {
            std::vector<Function*> fns;
            for (Function* fn : mod.functions()) {
                if (fn) fns.push_back(fn);
            }
            SmtGuardElimStats smt_stats;
            for (Function* fn : fns) {
                if (options_.enable_smt_guard_elim) {
                    SmtGuardElimOptions smt_opts;
                    smt_opts.stats = &smt_stats;
                    if (options_.opt_level < 3) {
                        // For the module: where the solver runs out it keeps running out. An audio
                        // loss kernel spent 7 s on 83 such queries to fold 6 comparisons.
                        smt_opts.max_exhausted_queries = 4;
                        smt_opts.max_function_insts = 4000;
                        smt_opts.max_total_queries = 96;
                        smt_opts.max_sat_conflicts = 1000;
                    }
                    run_smt_guard_elimination(*fn, mod, smt_opts);
                }
                bool superopt_changed = false;
                if (options_.enable_superopt) {
                    superopt_changed = run_mir_superopt(*fn, mod);
                }
                eliminate_dead_code(*fn);
                if (superopt_changed) {
                    Pipeline clean_p;
                    clean_p.add(passes::gvn(FunctionFilter::All));
                    LoopOptOptions c_opts;
                    c_opts.enable_licm = true;
                    c_opts.enable_dce = true;
                    c_opts.enable_gvn = false;
                    c_opts.enable_sccp = false;
                    c_opts.enable_unroll = false;
                    c_opts.enable_vectorize = false;
                    c_opts.enable_slp = false;
                    c_opts.enable_f64_demote = false;
                    c_opts.enable_diamond_select = false;
                    c_opts.enable_ivsr = false;
                    clean_p.add(passes::loop_cleanup(c_opts));
                    run_pipeline(*fn, clean_p);
                }
            }
        }
        mod.set_has_loop_optimizations(true);
    }
}

void KernelJit::prepare_module(Module& mod) const {
    mod.set_allow_fp_reassociation(mod.allow_fp_reassociation() || options_.enable_fp_reassociation);
    if (!mod.has_loop_optimizations()) {
        run_kernel_optimizations(mod);
        mod.set_has_loop_optimizations(true);
    }
    for (auto* fn : mod.functions()) {
        if (fn) {
            fn->rebuild_cfg_predecessors();
        }
    }
    DiagnosticReporter diag;
    if (!verify_module(mod, &diag)) {
        throw std::runtime_error("Kernel JIT verification failed: " + diag.format_all());
    }
}

void KernelJit::prepare_module(Module& mod, const KernelOptions& options) {
    KernelJit jit(options);
    jit.prepare_module(mod);
}

KernelFunction KernelJit::compile(Function& fn) {
    if (fn.parent()) {
        return compile(*fn.parent(), fn.name());
    }

    Module temp_mod("kernel_isolated_module");
    temp_mod.set_allow_fp_reassociation(fn.allow_fp_reassociation() || options_.enable_fp_reassociation);
    Function* cloned = clone_function(fn, temp_mod);
    return compile(temp_mod, cloned->name());
}

object::ObjectFile KernelJit::compile_object(Module& mod) const {
    Module working_mod(mod.name());
    working_mod.set_allow_fp_reassociation(mod.allow_fp_reassociation() || options_.enable_fp_reassociation);
    working_mod.set_has_loop_optimizations(mod.has_loop_optimizations());

    working_mod.copy_declarations_from(mod);
    for (const auto* fn : mod.functions()) {
        if (fn) {
            clone_function(*fn, working_mod);
        }
    }

    prepare_module(working_mod);

    object::ModuleCompiler compiler(target_);
    compiler.set_enable_mir_opts(false);
    compiler.set_emit_stack_map_symbol(false);
    compiler.set_threads(1);
    compiler.set_x64_avx(options_.enable_avx2 && target_.is_x64() && target_ == Target::host() && Target::host_has_avx());
    if (options_.enable_optimizations && options_.opt_level >= 2) {
        compiler.set_enable_trace_layout(options_.enable_trace_layout);
        codegen::SchedOptions sched_opts = compiler.sched_options();
        sched_opts.enable_pre_ra = options_.enable_pre_ra_schedule;
        sched_opts.enable_post_ra = options_.enable_post_ra_schedule;
        sched_opts.enable_software_pipelining = options_.enable_software_pipelining;
        sched_opts.enable_lir_superopt = options_.enable_superopt;
        compiler.set_sched_options(sched_opts);
    }
    return compiler.compile(working_mod);
}

KernelFunction KernelJit::compile(Module& mod, std::string_view entry_name) {
    Module working_mod(mod.name());
    working_mod.set_allow_fp_reassociation(mod.allow_fp_reassociation() || options_.enable_fp_reassociation);
    working_mod.set_has_loop_optimizations(mod.has_loop_optimizations());

    working_mod.copy_declarations_from(mod);

    for (const auto* fn : mod.functions()) {
        if (fn) {
            clone_function(*fn, working_mod);
        }
    }

    prepare_module(working_mod);

    auto engine = std::make_shared<codegen::JitExecutionEngine>(target_);
    setup_default_symbols(*engine);
    if (options_.enable_optimizations && options_.opt_level >= 2) {
        codegen::SchedOptions sched_opts = engine->sched_options();
        sched_opts.enable_pre_ra = options_.enable_pre_ra_schedule;
        sched_opts.enable_post_ra = options_.enable_post_ra_schedule;
        sched_opts.enable_software_pipelining = options_.enable_software_pipelining;
        sched_opts.enable_lir_superopt = options_.enable_superopt;
        engine->set_sched_options(sched_opts);
    }

    bool ok = engine->compile_and_load(working_mod);
    if (!ok) {
        throw std::runtime_error("Kernel JIT compile_and_load failed for module " + std::string(mod.name()));
    }

    void* entry_addr = engine->get_symbol_address(entry_name);
    if (!entry_addr) {
        throw std::runtime_error("Kernel JIT could not find entry point: " + std::string(entry_name));
    }

    return KernelFunction(std::string(entry_name), entry_addr, 0, engine);
}

} // namespace brass::codegen
