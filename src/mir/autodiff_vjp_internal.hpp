#pragma once

#include "autodiff_internal.hpp"

#include <brass/mir/dominators.hpp>
#include <brass/mir/loop_analysis.hpp>

#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace brass::ad_detail {

using IncomingEdgeList = std::vector<std::pair<const BasicBlock*, std::vector<const Value*>>>;

/// Context shared between VJP CFG/loop synthesis (`autodiff_vjp.cpp`),
/// Revolve checkpointing (`autodiff_vjp_revolve.cpp`), and per-instruction
/// pullback emission (`autodiff_vjp_pullback.cpp`).
struct VjpEmitContext {
    Module& mod;
    const Function& primal;
    const AdConfig& cfg;
    const ActivityReport& act;
    Builder& b;

    /// Stack alloca slot storing the forward primal value for each active/needed value.
    std::unordered_map<const Value*, Value*> val_slot;
    /// Current-iteration loaded primal values (populated inside reverse loop bodies).
    std::unordered_map<const Value*, Value*> cur_val;
    /// Stack alloca slot storing the accumulated adjoint (`dL/dv`) for each active value.
    std::unordered_map<const Value*, Value*> adj_slot;
    /// Shadow pointer (`ptr`) for each active pointer parameter, `alloca`, or GPU shared alloc.
    std::unordered_map<const Value*, Value*> grad_ptr_map;
    /// Set of pointer roots that are output buffers (incoming cotangents).
    std::unordered_set<const Value*> output_ptr_roots;

    size_t shared_barriers_reversed = 0;
    std::string error;

    Value* load_primal(const Value* v) {
        if (!v) return nullptr;
        if (auto it = cur_val.find(v); it != cur_val.end()) return it->second;
        if (auto it = val_slot.find(v); it != val_slot.end()) {
            return b.build_load(v->type(), it->second, 0);
        }
        return nullptr;
    }

    Value* load_adj(const Value* v) {
        if (!v) return nullptr;
        auto it = adj_slot.find(v);
        if (it == adj_slot.end()) return build_fp_zero(b, v->type());
        return b.build_load(v->type(), it->second, 0);
    }

    void add_adj(const Value* v, Value* contrib) {
        if (!v || !contrib || !act.is_active(v)) return;
        auto it = adj_slot.find(v);
        if (it == adj_slot.end()) return;
        Value* cur = b.build_load(v->type(), it->second, 0);
        Value* sum = build_fp_add(b, cur, contrib);
        b.build_store(v->type(), it->second, 0, sum);
    }

    void zero_adj(const Value* v) {
        if (!v) return;
        auto it = adj_slot.find(v);
        if (it == adj_slot.end()) return;
        b.build_store(v->type(), it->second, 0, build_fp_zero(b, v->type()));
    }

    Value* grad_ptr_of(const Value* ptr) const {
        if (!ptr) return nullptr;
        if (auto it = grad_ptr_map.find(ptr); it != grad_ptr_map.end()) return it->second;
        const Value* root = root_pointer(ptr);
        if (auto it = grad_ptr_map.find(root); it != grad_ptr_map.end()) return it->second;
        return nullptr;
    }
};

/// Per-loop metadata for dynamic-loop taping, Revolve checkpointing, and reverse-loop synthesis.
struct LoopTapeInfo {
    const LoopInfo* loop = nullptr;
    const BasicBlock* header = nullptr;
    std::unordered_set<const BasicBlock*> blocks;
    std::vector<const BasicBlock*> rpo_blocks; // header first, then body in RPO
    std::unordered_set<const Value*> defined_values;
    std::vector<const Value*> active_defined_values;

    bool use_revolve = false;
    uint32_t tape_cap = 1;       // max_iters (linear) or seg_len B (revolve)
    uint32_t ckpt_slots = 0;     // S (revolve only)

    Value* iter_slot = nullptr;       // alloca(4): total header entries T
    Value* k_slot = nullptr;          // alloca(4): current reverse index k
    Value* has_carry_slot = nullptr;  // alloca(4): 0 on k=T-1, 1 afterwards

    IncomingEdgeList entry_edges;
    IncomingEdgeList latch_edges;

    Value* entry_pred_slot = nullptr; // alloca(4): which external edge entered header
    Value* latch_tape = nullptr;      // alloca(tape_cap * 4): which latch jumped at slot

    // Per-block execution flag & predecessor tapes inside this loop
    std::unordered_map<const BasicBlock*, Value*> ran_tape;
    std::unordered_map<const BasicBlock*, Value*> pred_tape;
    // Per-value taped storage inside this loop: val -> alloca(tape_cap * sizeof(T))
    std::unordered_map<const Value*, Value*> val_tape;
    // Header param carry adjoint slots (from iter k+1 back into latch iter k)
    std::unordered_map<const Value*, Value*> carry_adj;

    // Online Revolve checkpointing arrays (allocated only when `use_revolve == true`)
    Value* ckpt_iter = nullptr;       // alloca(S * 4): saved iteration number
    Value* ckpt_count = nullptr;      // alloca(4): number of active checkpoints
    Value* ckpt_stride = nullptr;     // alloca(4): current online doubling stride
    std::vector<Value*> ckpt_hdr;     // per header param i: alloca(S * sizeof(T_i))
};

inline uint8_t type_scale_bytes(Type t) noexcept {
    size_t sz = t.size_in_bytes();
    if (sz == 0) return 4;
    if (sz > 32) return 32;
    return static_cast<uint8_t>(sz);
}

inline uint32_t type_align_bytes(Type t) noexcept {
    size_t sz = t.size_in_bytes();
    if (sz <= 4) return 4;
    if (sz <= 8) return 8;
    if (sz <= 16) return 16;
    return 32;
}

/// Clones a non-terminator instruction from `primal` into `b` using `val_map`.
Value* clone_fwd_inst(Builder& b, const Instruction* inst,
                      const std::unordered_map<const Value*, Value*>& val_map);

/// Emits a GPU subgroup shuffle-down tree reduction of `val` (f32) across active
/// lanes and atomically adds the subgroup sum into `ptr` (lane 0 only).
void emit_subgroup_reduced_atomic_add_f32(Builder& b, Module& mod, Value* ptr, Value* val);

/// Emits the reverse-mode pullback for a single MIR instruction `inst`.
bool emit_inst_pullback(VjpEmitContext& ctx, const Instruction* inst);

/// Emits online Revolve checkpoint capture at the entry of `lti.header` during the forward pass.
void emit_revolve_forward_capture(Builder& b, const LoopTapeInfo& lti,
                                  Value* iter_val, const std::vector<Value*>& hdr_param_vals);

/// Emits the segmented Revolve replay + reverse pullback loop for `lti`.
bool emit_revolve_reverse_loop(
    VjpEmitContext& ctx,
    const LoopTapeInfo& lti,
    const std::unordered_map<const BasicBlock*, IncomingEdgeList>& block_in_edges,
    const std::unordered_map<const Value*, Value*>& outer_fwd_val_map,
    const std::function<bool(const BasicBlock*)>& emit_block_instructions_reverse,
    const std::function<void(const BasicBlock*, Value*, const IncomingEdgeList&)>& emit_block_param_pullback);

} // namespace brass::ad_detail
