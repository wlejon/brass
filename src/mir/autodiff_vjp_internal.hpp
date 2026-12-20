#pragma once

#include "autodiff_internal.hpp"

#include <brass/mir/dominators.hpp>
#include <brass/mir/loop_analysis.hpp>

#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brass::ad_detail {

/// Context shared between VJP CFG/loop synthesis (`autodiff_vjp.cpp`) and
/// per-instruction pullback emission (`autodiff_vjp_pullback.cpp`).
struct VjpEmitContext {
    Module& mod;
    const Function& primal;
    const AdConfig& cfg;
    const ActivityReport& act;
    Builder& b;

    /// Stack alloca slot storing the forward primal value for each active/needed value.
    /// For values defined inside a loop, `load_val(v)` reads the current iteration's
    /// taped value (pre-loaded into `cur_val` or read from `val_slot`).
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

/// Emits a GPU subgroup shuffle-down tree reduction of `val` (f32) across active
/// lanes and atomically adds the subgroup sum into `ptr` (lane 0 only).
void emit_subgroup_reduced_atomic_add_f32(Builder& b, Module& mod, Value* ptr, Value* val);

/// Emits the reverse-mode pullback for a single MIR instruction `inst`.
/// Returns false and sets `ctx.error` on an unsupported active instruction.
bool emit_inst_pullback(VjpEmitContext& ctx, const Instruction* inst);

} // namespace brass::ad_detail
