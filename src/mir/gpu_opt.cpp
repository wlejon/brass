#include <brass/mir/gpu_opt.hpp>
#include <brass/core/env.hpp>
#include <brass/mir/cfg_simplify.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/fdiv_pow2.hpp>
#include <brass/mir/fma_opt.hpp>
#include <brass/mir/gvn.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <brass/mir/scalar_opt.hpp>
#include <brass/mir/sccp.hpp>
#include <brass/mir/smt_guard_elim.hpp>
#include <brass/mir/superopt.hpp>
#include <brass/mir/uses.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <unordered_set>
#include <utility>
#include <vector>

namespace brass {

namespace {

// Pure, non-trapping MIR opcodes that are safe to speculatively hoist out of
// GPU loops into a dominating preheader without creating register pressure from
// re-materialized constants or risking faults/barrier/memory side effects.
bool is_pure_hoistable_gpu_op(Opcode op) noexcept {
    switch (op) {
        case Opcode::sext_i64:
        case Opcode::zext_i64:
        case Opcode::trunc_i32:
        case Opcode::trunc_i8:
        case Opcode::fptosi_i32:
        case Opcode::fptosi_i64:
        case Opcode::fptosi_i32_f32:
        case Opcode::fptosi_i64_f32:
        case Opcode::sitofp_f64_i32:
        case Opcode::sitofp_f64_i64:
        case Opcode::sitofp_f32_i32:
        case Opcode::sitofp_f32_i64:
        case Opcode::fptrunc_f32_f64:
        case Opcode::fpext_f64_f32:
        case Opcode::fptrunc_f16_f32:
        case Opcode::fpext_f32_f16:
        case Opcode::fptrunc_bf16_f32:
        case Opcode::fpext_f32_bf16:
        case Opcode::bitcast_i64_f64:
        case Opcode::bitcast_f64_i64:
        case Opcode::bitcast_i32_f32:
        case Opcode::bitcast_f32_i32:
        case Opcode::add:
        case Opcode::sub:
        case Opcode::mul:
        case Opcode::fma_f32:
        case Opcode::fma_f64:
        case Opcode::floor_f32:
        case Opcode::floor_f64:
        case Opcode::ceil_f32:
        case Opcode::ceil_f64:
        case Opcode::round_f32:
        case Opcode::round_f64:
        case Opcode::fabs_f32:
        case Opcode::fabs_f64:
        case Opcode::fmin_f32:
        case Opcode::fmin_f64:
        case Opcode::fmax_f32:
        case Opcode::fmax_f64:
        case Opcode::neg:
        case Opcode::and_:
        case Opcode::or_:
        case Opcode::xor_:
        case Opcode::shl:
        case Opcode::lshr:
        case Opcode::ashr:
        case Opcode::not_:
        case Opcode::clz:
        case Opcode::ctz:
        case Opcode::popcnt:
        case Opcode::eq:
        case Opcode::ne:
        case Opcode::slt:
        case Opcode::ult:
        case Opcode::sle:
        case Opcode::ule:
        case Opcode::sgt:
        case Opcode::ugt:
        case Opcode::sge:
        case Opcode::uge:
        case Opcode::select:
        case Opcode::vadd:
        case Opcode::vsub:
        case Opcode::vmul:
        case Opcode::vfma:
        case Opcode::vneg:
        case Opcode::vmin:
        case Opcode::vmax:
        case Opcode::vand:
        case Opcode::vor:
        case Opcode::vxor:
        case Opcode::vnot:
        case Opcode::vbroadcast:
        case Opcode::vextract_lane:
        case Opcode::vinsert_lane:
        case Opcode::vcmp_eq:
        case Opcode::vcmp_ne:
        case Opcode::vcmp_lt:
        case Opcode::vcmp_le:
        case Opcode::vcmp_gt:
        case Opcode::vcmp_ge:
        case Opcode::vselect:
        case Opcode::vshl:
        case Opcode::vlshr:
        case Opcode::vashr:
        case Opcode::vconvert:
        case Opcode::vbitcast:
        case Opcode::vfloor:
        case Opcode::vceil:
        case Opcode::vtrunc:
        case Opcode::vround:
            return true;
        default:
            return false;
    }
}

bool is_defined_outside_loop(const LoopInfo& loop, const Value* op) noexcept {
    if (!op) return true;
    if (op->is_block_param()) return !loop.contains(op->defining_block());
    if (op->is_instruction()) {
        const Instruction* def = op->defining_instruction();
        return !def || !loop.contains(def->parent());
    }
    return true;
}

bool hoist_pure_gpu_loop_invariants(Function& fn) {
    if (!fn.entry_block() || fn.blocks().size() < 2) return false;
    fn.rebuild_cfg_predecessors();
    DominatorTree dom(fn);
    LoopAnalysis la(fn, dom);
    std::vector<LoopInfo*> loops = la.post_order_loops();
    if (loops.empty()) return false;

    bool changed = false;
    DenseIdMap<Value, uint8_t> invariant_defs(fn.current_next_value_id());
    std::vector<std::pair<BasicBlock*, Instruction*>> to_hoist;
    std::vector<Instruction*> needed_consts;
    for (LoopInfo* loop : loops) {
        if (!loop) continue;
        to_hoist.clear();

        bool progress = true;
        while (progress) {
            progress = false;
            for (BasicBlock* bb : loop->blocks()) {
                if (!bb || bb == loop->preheader()) continue;
                for (Instruction* inst : *bb) {
                    if (!inst || !inst->produces_value() || !is_pure_hoistable_gpu_op(inst->opcode())) continue;
                    if (invariant_defs.contains(inst->result())) continue;
                    bool ops_invariant = true;
                    needed_consts.clear();
                    for (size_t i = 0; i < inst->operand_count(); ++i) {
                        const Value* op = inst->operand(i);
                        if (!op || is_defined_outside_loop(*loop, op) || invariant_defs.contains(op)) {
                            continue;
                        }
                        if (op->is_instruction()) {
                            Instruction* def = op->defining_instruction();
                            if (def && is_constant(def->opcode()) && def->parent() &&
                                loop->contains(def->parent())) {
                                needed_consts.push_back(def);
                                continue;
                            }
                        }
                        ops_invariant = false;
                        break;
                    }
                    if (ops_invariant) {
                        for (Instruction* cinst : needed_consts) {
                            if (cinst->result() && invariant_defs.insert(cinst->result(), 1)) {
                                to_hoist.push_back({cinst->parent(), cinst});
                            }
                        }
                        invariant_defs.insert(inst->result(), 1);
                        to_hoist.push_back({bb, inst});
                        progress = true;
                    }
                }
            }
        }

        if (to_hoist.empty()) continue;
        for (const auto& [bb_h, inst_h] : to_hoist) {
            if (inst_h->result()) invariant_defs.erase(inst_h->result());
        }
        BasicBlock* preheader = LoopAnalysis::ensure_preheader(fn, *loop);
        if (!preheader || !preheader->terminator()) continue;

        Instruction* ph_term = preheader->terminator();
        for (auto& [bb, inst] : to_hoist) {
            bb->remove_instruction(inst);
            preheader->insert_before(inst, ph_term);
            changed = true;
        }
    }

    if (changed) fn.rebuild_cfg_predecessors();
    return changed;
}

// The GPU math intrinsics SPIR-V and PTX lower to one GLSL.std.450 / PTX
// instruction: they read only their operands and never trap, so a call whose
// result nobody reads can go. DCE keeps every call (on the CPU these names are
// embedder externals), which left e.g. normalize's rsqrtf behind once the
// multiplies that read it had folded away.
bool is_pure_gpu_math_call(std::string_view sym) noexcept {
    static constexpr std::string_view kPure[] = {
        "rsqrtf", "rsqrt", "ptx_rsqrt", "sqrtf", "sqrt", "ptx_sqrt", "ptx_sqrt_rn",
        "sinf", "sin", "ptx_sin", "cosf", "cos", "ptx_cos", "tanf", "asinf", "acosf", "atanf",
        "atan2f", "sinhf", "coshf", "tanhf", "ptx_tanh", "ex2f", "ex2", "ptx_ex2", "expf", "exp",
        "ptx_exp", "lg2f", "ptx_lg2", "logf", "log", "ptx_log", "powf", "fabsf", "fabs", "ptx_fabs",
        "fminf", "fmin", "ptx_fmin", "fmaxf", "fmax", "ptx_fmax", "signf", "ptx_sign", "fractf",
        "ptx_fract", "stepf", "ptx_step", "clampf", "ptx_clamp", "mixf", "ptx_mix", "smoothstepf",
        "ptx_smoothstep",
    };
    for (std::string_view k : kPure) {
        if (sym == k) return true;
    }
    return false;
}

bool remove_dead_pure_gpu_math_calls(Function& fn) {
    bool changed = false;
    UseCounts uses = compute_use_counts(fn);
    bool progress = true;
    while (progress) {
        progress = false;
        const auto& blocks = fn.blocks();
        for (auto bit = blocks.rbegin(); bit != blocks.rend(); ++bit) {
            BasicBlock* bb = *bit;
            if (!bb) continue;
            for (Instruction* cur = bb->tail(); cur;) {
                Instruction* prev = cur->prev();
                if (cur->opcode() == Opcode::call && cur->result() && uses.value_or(cur->result(), 0) == 0 &&
                    is_pure_gpu_math_call(cur->symbol())) {
                    for_each_use(*cur, [&](const Value* v) {
                        if (uint32_t* n = uses.find(v); n && *n > 0) --*n;
                    });
                    bb->remove_instruction(cur);
                    progress = changed = true;
                }
                cur = prev;
            }
        }
    }
    return changed;
}

// BRASS_GPU_OPT_TIMING=1: one stderr line per optimize_gpu_function call with
// the milliseconds each pass took.
bool gpu_opt_timing_enabled() {
    static const bool on = [] {
        const std::string v = env_value("BRASS_GPU_OPT_TIMING");
        return !v.empty() && v != "0";
    }();
    return on;
}

struct PassTimes {
    bool on = gpu_opt_timing_enabled();
    char line[512] = {};
    size_t len = 0;
    template <class F>
    bool run(const char* name, F&& f) {
        if (!on) return f();
        const auto t = std::chrono::steady_clock::now();
        const bool r = f();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        if (len < sizeof(line)) {
            const int n = std::snprintf(line + len, sizeof(line) - len, " %s %.1f", name, ms);
            if (n > 0) len += static_cast<size_t>(n);
        }
        return r;
    }
};

} // namespace

bool optimize_gpu_function(Function& fn, Module& mod, const GpuOptOptions& opts) {
    if (opts.opt_level <= 0 || fn.blocks().empty()) return false;

    bool changed = false;
    PassTimes pt;
    fn.rebuild_cfg_predecessors();

    if (opts.enable_fold_constants) {
        // The constants a branch establishes (`x == C` on the edge into a
        // block), for fold to finish: nearly all of what the superoptimizer
        // rewrote in the engine's shaders was this.
        changed |= pt.run("breq", [&] { return propagate_branch_equalities(fn); });
        changed |= pt.run("fold", [&] { return fold_constants(fn); });
        // Constant-condition branch pruning & dead block removal (preserving
        // uniform barrier semantics: only fold branches when the condition is
        // statically constant).
        SccpOptions sccp_opts;
        sccp_opts.enable_guard_elim = false;
        sccp_opts.enable_branch_folding = true;
        if (pt.run("sccp", [&] { return sccp_function(fn, sccp_opts); })) {
            changed = true;
            fn.rebuild_cfg_predecessors();
            CfgSimplifyOptions cfg_opts;
            cfg_opts.enable_switch_formation = false;
            changed |= pt.run("cfgsimp", [&] { return cfg_simplify_function(fn, cfg_opts); });
            fn.rebuild_cfg_predecessors();
        }
    }
    // gvn_function performs dominator-tree pure-expression CSE (plus vector
    // commutativity, branch facts, and fixed-point iteration), so only run
    // standalone dominator_cse when GVN is disabled.
    if (opts.enable_cse && !opts.enable_gvn) {
        changed |= pt.run("cse", [&] { return dominator_cse(fn); });
    }
    if (opts.enable_gvn) {
        GvnOptions gvn_opts;
        gvn_opts.enable_cse = true;
        gvn_opts.enable_rle = opts.enable_gvn_rle;
        gvn_opts.enable_dse = opts.enable_gvn_dse;
        changed |= pt.run("gvn", [&] { return gvn_function(fn, gvn_opts); });
    }
    if (opts.enable_licm) {
        changed |= pt.run("licm", [&] { return hoist_pure_gpu_loop_invariants(fn); });
    }
    if (opts.enable_fdiv_pow2) {
        changed |= pt.run("fdiv", [&] { return rewrite_fdiv_pow2(fn) > 0; });
    }
    auto count_insts = [&]() -> size_t {
        size_t n = 0;
        for (const BasicBlock* bb : fn.blocks()) {
            if (bb) n += bb->instruction_count();
        }
        return n;
    };
    const auto within_heavy_budget = [&]() -> bool {
        return opts.max_heavy_solver_insts == 0 || count_insts() <= opts.max_heavy_solver_insts;
    };

    if (opts.opt_level >= 2 && opts.enable_proof_guided_opt && within_heavy_budget()) {
        changed |= pt.run("proof_opt", [&] { return run_proof_guided_gpu_opt(fn, mod, opts.contract, opts); });
    }
    if (opts.enable_small_loop_unroll) {
        if (pt.run("unroll", [&] { return unroll_small_gpu_loops(fn, opts.max_unroll_trip_count); })) {
            changed = true;
            changed |= pt.run("cleanup1", [&] { return scalar_cleanup(fn); });
        }
    }
    if (opts.enable_load_coalesce) {
        changed |= pt.run("coalesce", [&] {
            return coalesce_gpu_v4_accesses(fn, opts.assume_disjoint_buffers, opts.contract);
        });
    }
    if (opts.enable_fma) {
        FmaOptOptions fma_opts;
        fma_opts.enable_scalar = true;
        fma_opts.enable_vector = true;
        changed |= pt.run("fma", [&] { return fma_opt_pass(fn, fma_opts); });
    }
    if (opts.opt_level >= 2) {
        const bool heavy_ok = within_heavy_budget();
        if (opts.enable_smt_guard_elim && heavy_ok) {
            SmtGuardElimOptions ge_opts;
            ge_opts.fold_branches = opts.fold_branches;
            ge_opts.max_sat_conflicts = opts.max_sat_conflicts;
            changed |= pt.run("guard", [&] { return run_smt_guard_elimination(fn, mod, ge_opts); });
        }
        if (opts.enable_superopt || opts.enable_gpu_superopt) {
            SuperoptOptions sopt_opts;
            sopt_opts.max_sat_conflicts = opts.max_sat_conflicts;
            sopt_opts.enable_gpu_superopt = opts.enable_gpu_superopt;
            sopt_opts.gpu_max_ctaid = opts.gpu_max_ctaid;
            sopt_opts.gpu_max_global_tid = opts.gpu_max_global_tid;
            sopt_opts.gpu_subgroup_size = opts.gpu_subgroup_size;
            if (opts.enable_superopt && heavy_ok) {
                changed |= pt.run("superopt", [&] { return run_mir_superopt(fn, mod, sopt_opts); });
            } else if (opts.enable_gpu_superopt) {
                changed |= pt.run("gpu_superopt", [&] { return run_gpu_mir_superopt(fn, mod, sopt_opts); });
            }
        }
    }
    if (opts.enable_scalar_cleanup) {
        changed |= pt.run("cleanup", [&] { return scalar_cleanup(fn); });
        // After cleanup, whose folds are what usually orphan these calls.
        if (pt.run("deadmath", [&] { return remove_dead_pure_gpu_math_calls(fn); })) {
            changed = true;
            eliminate_dead_code(fn);
        }
    }

    fn.rebuild_cfg_predecessors();
    if (pt.on) {
        size_t insts = 0;
        for (auto& bb : fn.blocks()) insts += bb->instruction_count();
        std::fprintf(stderr, "brass gpu_opt: %s (%zu blocks, %zu insts):%s\n", std::string(fn.name()).c_str(),
                     fn.blocks().size(), insts, pt.line);
    }
    return changed;
}

} // namespace brass