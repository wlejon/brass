#pragma once

#include <brass/mir/function.hpp>
#include <brass/mir/module.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brass {

/// Differentiation mode for MIR automatic differentiation.
enum class AdMode : uint8_t {
    ForwardJVP,
    ReverseVJP,
};

/// Configuration for Brass MIR automatic differentiation (`build_jvp` / `build_vjp`).
struct AdConfig {
    /// Indices of primal parameters to differentiate. When empty and
    /// `differentiate_all_floats` is true, all floating-point and active pointer
    /// parameters are marked active automatically.
    std::vector<size_t> active_params;

    /// Indices of pointer parameters that serve as output buffers (written by the
    /// primal function, e.g. GPU compute kernels returning void). In ReverseVJP,
    /// their shadow pointer parameters supply incoming cotangent seeds (`dL/dout`).
    std::vector<size_t> output_ptr_params;

    /// Optional explicit name for the synthesized derivative function.
    /// Defaults to `<primal>__jvp` or `<primal>__vjp`.
    std::string output_name;

    /// When `active_params` is empty, automatically mark all scalar/vector float
    /// parameters active.
    bool differentiate_all_floats = true;

    /// In ReverseVJP with exactly one active scalar/vector float parameter and a
    /// float return value, return `dL/dp` directly instead of writing through an
    /// out-pointer. This makes `build_jvp(build_vjp(f))` directly composable for
    /// exact second-order derivatives / Hessian-vector products.
    bool return_single_grad = false;

    /// Maximum runtime iterations recorded per dynamic loop in stack-allocated
    /// loop tapes (bounds-clamped at runtime so dynamic loops never overflow).
    uint32_t max_loop_tape_iters = 1024;

    /// Online binomial (Revolve) checkpointing for dynamic loops.
    /// When `checkpoint_slots > 0` (e.g. 16) and a loop does not mutate external
    /// memory in-place, VJP uses O(checkpoint_slots + checkpoint_segment_len)
    /// stack storage instead of O(max_loop_tape_iters), supporting arbitrarily
    /// long dynamic loops (10,000+ iterations) with exact bitwise gradients.
    uint32_t checkpoint_slots = 0;

    /// Local replay segment window size `B` used when `checkpoint_slots > 0`.
    uint32_t checkpoint_segment_len = 16;

    /// When accumulating adjoints into pointer buffers (`load`/`load_indexed`),
    /// emit GPU `ptx_atom_add_f32` instead of non-atomic load-add-store.
    bool atomic_ptr_grads = false;

    /// When emitting GPU global atomic accumulations for loop- or thread-invariant
    /// scalars, perform a subgroup shuffle tree reduction before the global atomic.
    bool enable_subgroup_reduction = false;

    /// Guard non-smooth/singular derivative denominators (`sqrt`, `pow`, `asin`,
    /// `acos`, `abs`) with a `1e-12` floor to prevent NaN/Inf gradients.
    bool nan_safe_guards = true;

    /// Eliminate dead pure primal/ad instructions after AD synthesis.
    bool prune_dead_primal = true;

    /// Run `verify_module` on the synthesized function before returning.
    bool verify_output = true;
};

/// Result of SSA + memory activity analysis on a Brass MIR function.
struct ActivityReport {
    std::unordered_set<const Value*> active_values;
    std::unordered_set<const Instruction*> active_insts;
    std::unordered_set<const Value*> active_ptrs;
    std::unordered_set<const BasicBlock*> active_blocks;
    std::vector<size_t> resolved_active_params;
    bool return_is_active = false;

    bool is_active(const Value* v) const noexcept {
        return v && active_values.count(v) != 0;
    }
    bool is_active_ptr(const Value* v) const noexcept {
        return v && active_ptrs.count(v) != 0;
    }
    bool is_active(const Instruction* inst) const noexcept {
        return inst && active_insts.count(inst) != 0;
    }
};

/// Result returned by `build_jvp` / `build_vjp`.
struct AdResult {
    bool ok = false;
    std::string diagnostic;
    Function* diff_fn = nullptr;
    ActivityReport activity;
    size_t loop_count = 0;
    size_t revolve_loops_checkpointed = 0;
    size_t tape_alloca_bytes = 0;
    size_t shared_barriers_reversed = 0;
    size_t pruned_dead_insts = 0;
};

/// Returns true for MIR types that carry differentiable floating-point values
/// (scalar f16/bf16/f32/f64 and floating-point SIMD vectors).
bool is_differentiable_type(Type t) noexcept;

/// Computes forward + backward SSA and memory activity for `primal` under `cfg`.
ActivityReport analyze_activity(const Function& primal, const AdConfig& cfg = {});

/// Synthesizes a forward-mode Jacobian-vector product (JVP) MIR function in `mod`.
/// Signature:
///   - Non-void float return `R`: `fn__jvp(p0..p_{n-1}, dp_{i0}..dp_{ik}) -> R`
///     returning the tangent `dR` directly (composable for higher-order AD).
///   - Void return (buffer kernel): `fn__jvp(p0..p_{n-1}, dp_{i0}..dp_{ik}) -> void`
///     propagating tangents through shadow pointer buffers `dp_i`.
AdResult build_jvp(Module& mod, const Function& primal, const AdConfig& cfg = {});

/// Synthesizes a reverse-mode vector-Jacobian product (VJP) MIR function in `mod`.
/// Supports arbitrary reducible CFGs (branches, merges, dynamic `while`/`for`
/// loops with per-iteration tape stacks, local memory, buffer `load`/`store`,
/// and GPU `shared` memory + reversed `bar_sync` barriers).
/// Signature:
///   - If `cfg.return_single_grad` and 1 active scalar/vector float param + active float return:
///       `fn__vjp(p0..p_{n-1}, adj_ret) -> typeof(active_param)`
///   - General multi-param / buffer / void kernel:
///       `fn__vjp(p0..p_{n-1}, [adj_ret if active float return], grad_p_{i0}.., [grad_out_{j}..]) -> void`
///     where each `grad_p` is a `ptr` receiving accumulated gradients (`+= dL/dp`).
AdResult build_vjp(Module& mod, const Function& primal, const AdConfig& cfg = {});

/// Synthesizes an exact second-order Hessian-vector product (HVP) MIR function
/// by composing forward-mode `build_jvp` over reverse-mode `build_vjp`.
/// - Single active scalar/vector float param + active float return:
///     `fn__hvp(p0..p_{n-1}, adj_ret, dp, dadj_ret) -> typeof(p)`
/// - General multi-param / pointer-buffer function:
///     `fn__hvp(p0..p_{n-1}, [adj_ret], grad_p.., dp_i.., hvp_p..) -> void`
AdResult build_hvp(Module& mod, const Function& primal, const AdConfig& cfg = {});

/// Prunes dead pure instructions (primal values not needed by reverse pass or
/// return) from a synthesized AD MIR function. Returns number of removed insts.
size_t prune_dead_ad_code(Function& fn);

} // namespace brass
