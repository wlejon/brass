#include "autodiff_internal.hpp"

#include <brass/mir/verifier.hpp>

#include <unordered_set>

namespace brass {

namespace {

bool is_pure_dead_eliminable(const Instruction* inst) noexcept {
    if (!inst || !inst->produces_value() || inst->is_terminator()) return false;
    if (inst->has_side_effects()) return false;
    switch (inst->opcode()) {
        case Opcode::call:
        case Opcode::call_indirect:
        case Opcode::alloca_:
        case Opcode::load:
        case Opcode::load_indexed:
        case Opcode::vload:
        case Opcode::store:
        case Opcode::store_indexed:
        case Opcode::vstore:
            return false;
        default:
            return true;
    }
}

} // namespace

size_t prune_dead_ad_code(Function& fn) {
    size_t total_removed = 0;
    bool changed = true;
    while (changed) {
        changed = false;
        std::unordered_set<const Value*> used;
        for (const BasicBlock* bb : fn.blocks()) {
            for (const Instruction* inst : *bb) {
                for (const Value* op : inst->operands()) {
                    if (op) used.insert(op);
                }
                const Opcode op = inst->opcode();
                if (op == Opcode::br) {
                    for (const Value* a : inst->branch_target().args) if (a) used.insert(a);
                } else if (op == Opcode::br_if) {
                    for (const Value* a : inst->true_target().args) if (a) used.insert(a);
                    for (const Value* a : inst->false_target().args) if (a) used.insert(a);
                } else if (op == Opcode::switch_) {
                    for (const Value* a : inst->default_target().args) if (a) used.insert(a);
                    for (const auto& sc : inst->switch_cases()) {
                        for (const Value* a : sc.target.args) if (a) used.insert(a);
                    }
                }
            }
        }
        for (BasicBlock* bb : fn.blocks()) {
            std::vector<Instruction*> to_erase;
            for (Instruction* inst : *bb) {
                if (is_pure_dead_eliminable(inst) && !used.count(inst->result())) {
                    to_erase.push_back(inst);
                }
            }
            for (Instruction* inst : to_erase) {
                bb->remove_instruction(inst);
                ++total_removed;
                changed = true;
            }
        }
    }
    return total_removed;
}

AdResult build_hvp(Module& mod, const Function& primal, const AdConfig& cfg) {
    AdResult out;
    AdConfig vjp_cfg = cfg;
    vjp_cfg.output_name = (cfg.output_name.empty() ? std::string(primal.name()) : cfg.output_name) + "__hvp_vjp";
    // Auto-enable single-grad return if 1 scalar/vector float param and float return so HVP returns directly.
    ActivityReport act = analyze_activity(primal, cfg);
    const bool single_scalar =
        !primal.return_type().is_void() && act.return_is_active &&
        is_differentiable_type(primal.return_type()) &&
        act.resolved_active_params.size() == 1 && cfg.output_ptr_params.empty() &&
        is_differentiable_type(primal.param_type(act.resolved_active_params[0]));
    vjp_cfg.return_single_grad = single_scalar;

    AdResult vjp_res = build_vjp(mod, primal, vjp_cfg);
    if (!vjp_res.ok) {
        out.diagnostic = "build_hvp: VJP stage failed: " + vjp_res.diagnostic;
        return out;
    }

    AdConfig jvp_cfg;
    jvp_cfg.differentiate_all_floats = false;
    jvp_cfg.nan_safe_guards = cfg.nan_safe_guards;
    jvp_cfg.prune_dead_primal = cfg.prune_dead_primal;
    jvp_cfg.verify_output = cfg.verify_output;
    jvp_cfg.output_name = cfg.output_name.empty() ? (std::string(primal.name()) + "__hvp") : cfg.output_name;
    // Differentiate VJP with respect to all primal active params (plus shadow grad_ptr params so tangents write to hvp_ptr).
    for (size_t idx : vjp_res.activity.resolved_active_params) {
        jvp_cfg.active_params.push_back(idx);
    }
    if (!single_scalar) {
        // Grad output pointers of VJP live at the tail of VJP's param list: mark them active pointers
        // so JVP creates shadow HVP output pointers for them!
        const size_t base_off = primal.param_count() + (vjp_res.activity.return_is_active ? 1 : 0);
        for (size_t i = base_off; i < vjp_res.diff_fn->param_count(); ++i) {
            jvp_cfg.active_params.push_back(i);
        }
    }

    AdResult jvp_res = build_jvp(mod, *vjp_res.diff_fn, jvp_cfg);
    if (!jvp_res.ok) {
        out.diagnostic = "build_hvp: JVP-over-VJP stage failed: " + jvp_res.diagnostic;
        return out;
    }

    out.ok = true;
    out.diff_fn = jvp_res.diff_fn;
    out.activity = std::move(vjp_res.activity);
    out.loop_count = vjp_res.loop_count;
    out.revolve_loops_checkpointed = vjp_res.revolve_loops_checkpointed;
    out.tape_alloca_bytes = vjp_res.tape_alloca_bytes;
    out.shared_barriers_reversed = vjp_res.shared_barriers_reversed;
    out.pruned_dead_insts = vjp_res.pruned_dead_insts + jvp_res.pruned_dead_insts;
    return out;
}

} // namespace brass
