#include "autodiff_internal.hpp"

#include <algorithm>

namespace brass {

bool is_differentiable_type(Type t) noexcept {
    return ad_detail::is_fp_scalar(t) || ad_detail::is_fp_vector(t);
}

ActivityReport analyze_activity(const Function& primal, const AdConfig& cfg) {
    ActivityReport rep;
    const BasicBlock* entry = primal.entry_block();
    if (!entry) return rep;

    // 1. Resolve initial active parameter indices.
    std::unordered_set<size_t> output_ptrs(cfg.output_ptr_params.begin(), cfg.output_ptr_params.end());
    if (!cfg.active_params.empty()) {
        rep.resolved_active_params = cfg.active_params;
    } else if (cfg.differentiate_all_floats) {
        for (size_t i = 0; i < entry->param_count(); ++i) {
            const Value* p = entry->param(i);
            if (!p) continue;
            if (is_differentiable_type(p->type())) {
                rep.resolved_active_params.push_back(i);
            } else if (p->type().is_pointer() && !output_ptrs.count(i)) {
                rep.resolved_active_params.push_back(i);
            }
        }
    }

    for (size_t idx : rep.resolved_active_params) {
        if (idx >= entry->param_count()) continue;
        const Value* p = entry->param(idx);
        if (!p) continue;
        if (is_differentiable_type(p->type())) {
            rep.active_values.insert(p);
        } else if (p->type().is_pointer()) {
            rep.active_ptrs.insert(p);
        }
    }
    for (size_t idx : cfg.output_ptr_params) {
        if (idx < entry->param_count() && entry->param(idx)) {
            rep.active_ptrs.insert(entry->param(idx));
        }
    }

    auto mark_val = [&](const Value* v, bool& changed) {
        if (v && is_differentiable_type(v->type()) && rep.active_values.insert(v).second) {
            changed = true;
        }
    };
    auto mark_ptr = [&](const Value* p, bool& changed) {
        if (p && p->type().is_pointer() && rep.active_ptrs.insert(p).second) {
            changed = true;
        }
    };

    // 2. Fixed-point forward propagation across instructions, memory slots, and block parameters.
    bool changed = true;
    while (changed) {
        changed = false;
        for (const BasicBlock* bb : primal.blocks()) {
            for (const Instruction* inst : *bb) {
                const Opcode op = inst->opcode();

                // Pointer derivation keeps pointer activity.
                if ((op == Opcode::add || op == Opcode::sub) && inst->result() &&
                    inst->result()->type().is_pointer()) {
                    if (inst->operand_count() >= 1 && rep.is_active_ptr(inst->operand(0))) {
                        mark_ptr(inst->result(), changed);
                    }
                    continue;
                }

                // Memory loads from an active pointer produce an active differentiable value.
                if (op == Opcode::load || op == Opcode::load_indexed || op == Opcode::vload) {
                    const Value* base = inst->operand_count() >= 1 ? inst->operand(0) : nullptr;
                    const Value* root = ad_detail::root_pointer(base);
                    if (inst->result() && is_differentiable_type(inst->result()->type()) &&
                        (rep.is_active_ptr(base) || rep.is_active_ptr(root))) {
                        mark_val(inst->result(), changed);
                        if (rep.active_insts.insert(inst).second) changed = true;
                    }
                    continue;
                }

                // Memory stores of an active float mark the target alloca/buffer active.
                if (op == Opcode::store || op == Opcode::store_indexed || op == Opcode::vstore) {
                    const Value* base = inst->operand_count() >= 1 ? inst->operand(0) : nullptr;
                    const Value* val = (op == Opcode::store_indexed)
                                           ? (inst->operand_count() >= 3 ? inst->operand(2) : nullptr)
                                           : (inst->operand_count() >= 2 ? inst->operand(1) : nullptr);
                    const Value* root = ad_detail::root_pointer(base);
                    if (rep.is_active(val)) {
                        mark_ptr(base, changed);
                        mark_ptr(root, changed);
                        if (rep.active_insts.insert(inst).second) changed = true;
                    }
                    continue;
                }

                // GPU shared memory loads/stores propagate activity through shared handles.
                if (op == Opcode::call) {
                    const std::string_view sym = inst->symbol();
                    if (ad_detail::is_gpu_shared_load(sym)) {
                        const Value* sh = inst->operand_count() >= 1 ? inst->operand(0) : nullptr;
                        if (rep.is_active_ptr(sh) && inst->result()) {
                            mark_val(inst->result(), changed);
                            if (rep.active_insts.insert(inst).second) changed = true;
                        }
                        continue;
                    }
                    if (ad_detail::is_gpu_shared_store(sym)) {
                        const Value* sh = inst->operand_count() >= 1 ? inst->operand(0) : nullptr;
                        const Value* val = inst->operand_count() >= 2 ? inst->operand(inst->operand_count() - 1) : nullptr;
                        if (rep.is_active(val) && sh) {
                            if (rep.active_ptrs.insert(sh).second) changed = true;
                            if (rep.active_insts.insert(inst).second) changed = true;
                        }
                        continue;
                    }
                    if (ad_detail::is_gpu_barrier(sym)) {
                        // Barriers participate if any shared memory is active.
                        if (!rep.active_ptrs.empty() && rep.active_insts.insert(inst).second) {
                            changed = true;
                        }
                        continue;
                    }
                    // General call: propagate activity through pointer args even for void callees.
                    if (!inst->result() || !is_differentiable_type(inst->result()->type())) {
                        bool any_active_arg = false;
                        for (const Value* a : inst->operands()) {
                            if (rep.is_active(a) || rep.is_active_ptr(a)) {
                                any_active_arg = true;
                                break;
                            }
                        }
                        if (any_active_arg) {
                            for (const Value* a : inst->operands()) {
                                if (a && a->type().is_pointer()) mark_ptr(a, changed);
                            }
                            if (rep.active_insts.insert(inst).second) changed = true;
                        }
                        continue;
                    }
                    // Float-returning call with active pointer or active float args.
                    bool any_active_call_arg = false;
                    for (const Value* a : inst->operands()) {
                        if (rep.is_active(a) || rep.is_active_ptr(a)) {
                            any_active_call_arg = true;
                            break;
                        }
                    }
                    if (any_active_call_arg) {
                        mark_val(inst->result(), changed);
                        if (rep.active_insts.insert(inst).second) changed = true;
                    }
                    continue;
                }

                // Branch edges propagate activity into target block parameters.
                auto propagate_target = [&](const BranchTarget& tgt) {
                    if (!tgt.block) return;
                    const size_t n = std::min(tgt.args.size(), tgt.block->param_count());
                    for (size_t i = 0; i < n; ++i) {
                        const Value* arg = tgt.args[i];
                        const Value* param = tgt.block->param(i);
                        if (rep.is_active(arg)) mark_val(param, changed);
                        if (rep.is_active_ptr(arg)) mark_ptr(param, changed);
                    }
                };
                if (op == Opcode::br) {
                    propagate_target(inst->branch_target());
                    continue;
                }
                if (op == Opcode::br_if) {
                    propagate_target(inst->true_target());
                    propagate_target(inst->false_target());
                    continue;
                }
                if (op == Opcode::switch_) {
                    propagate_target(inst->default_target());
                    for (const auto& sc : inst->switch_cases()) propagate_target(sc.target);
                    continue;
                }
                if (op == Opcode::ret) {
                    if (inst->operand_count() >= 1 && rep.is_active(inst->operand(0))) {
                        if (!rep.return_is_active) {
                            rep.return_is_active = true;
                            changed = true;
                        }
                        if (rep.active_insts.insert(inst).second) changed = true;
                    }
                    continue;
                }

                // Non-differentiable result types (integers, comparisons, etc.) stop activity.
                if (!inst->result() || !is_differentiable_type(inst->result()->type())) {
                    continue;
                }
                // Floor/ceil/round/trunc have zero derivative almost everywhere.
                if (op == Opcode::floor_f32 || op == Opcode::floor_f64 ||
                    op == Opcode::ceil_f32 || op == Opcode::ceil_f64 ||
                    op == Opcode::round_f32 || op == Opcode::round_f64 ||
                    op == Opcode::vfloor || op == Opcode::vceil ||
                    op == Opcode::vtrunc || op == Opcode::vround ||
                    op == Opcode::fconst_f64 || op == Opcode::vzero ||
                    op == Opcode::sitofp_f32_i32 || op == Opcode::sitofp_f32_i64 ||
                    op == Opcode::sitofp_f64_i32 || op == Opcode::sitofp_f64_i64) {
                    continue;
                }

                // Select: only operands 1 and 2 carry differentiable values (operand 0 is bool cond).
                bool any_active_op = false;
                const size_t start_op = (op == Opcode::select || op == Opcode::vselect) ? 1 : 0;
                for (size_t i = start_op; i < inst->operand_count(); ++i) {
                    if (rep.is_active(inst->operand(i))) {
                        any_active_op = true;
                        break;
                    }
                }
                if (any_active_op) {
                    mark_val(inst->result(), changed);
                    if (rep.active_insts.insert(inst).second) changed = true;
                }
            }
        }
    }

    for (const BasicBlock* bb : primal.blocks()) {
        for (const Instruction* inst : *bb) {
            if (rep.is_active(inst)) {
                rep.active_blocks.insert(bb);
                break;
            }
        }
    }

    return rep;
}

} // namespace brass
