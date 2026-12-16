#include <brass/verify/gpu_sandbox_instrument.hpp>
#include "gpu_sandbox_instrument_internal.hpp"

#include <brass/mir/block.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/gpu_portability.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/mir/uses.hpp>
#include <brass/target/gpu_intrinsics.hpp>

#include <algorithm>
#include <climits>
#include <unordered_set>
#include <vector>

namespace brass::verify {

using namespace gpu_sandbox_detail;

namespace {

bool is_barrier_call(const Instruction* inst) noexcept {
    if (!inst || inst->opcode() != Opcode::call) return false;
    const std::string_view sym = target::canonical_gpu_intrinsic(inst->symbol());
    return sym == "ptx_sync" || sym == "ptx_bar_sync" || sym == "ptx_subgroup_barrier" ||
           sym == "ptx_bar_sync_count";
}

bool try_detect_static_affine_bound(
    const LoopInfo& loop,
    uint32_t max_iters) noexcept {
    BasicBlock* header = loop.header();
    if (!header || !header->terminator()) return false;
    const Instruction* term = header->terminator();
    if (term->opcode() != Opcode::br_if || term->operand_count() < 1) return false;

    BasicBlock* t_bb = term->true_target().block;
    BasicBlock* f_bb = term->false_target().block;
    const bool t_in = loop.contains(t_bb);
    const bool f_in = loop.contains(f_bb);
    if (t_in == f_in) return false;

    const Instruction* cond = term->operand(0) && term->operand(0)->is_instruction()
        ? term->operand(0)->defining_instruction() : nullptr;
    if (!cond || cond->operand_count() != 2) return false;

    const Value* iv = cond->operand(0);
    int64_t bound = 0;
    if (!iv || !iv->is_block_param() || iv->defining_block() != header || !get_const_i64(cond->operand(1), bound)) {
        return false;
    }
    const size_t p_idx = iv->param_index();

    bool has_init = false;
    int64_t init_val = 0;
    bool has_step = false;
    int64_t step_val = 0;

    for (BasicBlock* pred : header->predecessors()) {
        if (!pred || !pred->terminator()) continue;
        const bool pred_in_loop = loop.contains(pred);
        for_each_edge(*pred->terminator(), [&](const BranchTarget& bt) {
            if (bt.block != header || p_idx >= bt.args.size()) return;
            const Value* arg = bt.args[p_idx];
            if (!pred_in_loop) {
                int64_t cv = 0;
                if (!get_const_i64(arg, cv) || (has_init && cv != init_val)) {
                    init_val = INT64_MIN;
                    has_init = false;
                    return;
                }
                init_val = cv;
                has_init = true;
            } else {
                const Instruction* step_inst = arg && arg->is_instruction() ? arg->defining_instruction() : nullptr;
                int64_t delta = 0;
                if (step_inst && step_inst->operand_count() == 2 && step_inst->operand(0) == iv &&
                    get_const_i64(step_inst->operand(1), delta) &&
                    (step_inst->opcode() == Opcode::add || step_inst->opcode() == Opcode::sub)) {
                    if (step_inst->opcode() == Opcode::sub) delta = -delta;
                    if (!has_step) {
                        step_val = delta;
                        has_step = true;
                    } else if (step_val != delta) {
                        step_val = 0;
                    }
                } else {
                    has_step = false;
                }
            }
        });
        if (!pred_in_loop && !has_init) return false;
    }

    if (!has_init || !has_step || step_val == 0) return false;

    const Opcode cmp = cond->opcode();
    // Stay condition is `cond` when t_in is true; otherwise `!cond`.
    if (t_in && step_val > 0 && (cmp == Opcode::slt || cmp == Opcode::ult || cmp == Opcode::sle || cmp == Opcode::ule)) {
        if (init_val > bound) return true; // 0 iterations
        const uint64_t span = static_cast<uint64_t>(bound - init_val) +
                              ((cmp == Opcode::sle || cmp == Opcode::ule) ? 1ULL : 0ULL);
        const uint64_t trips = (span + static_cast<uint64_t>(step_val) - 1ULL) / static_cast<uint64_t>(step_val);
        return trips <= max_iters;
    }
    if (!t_in && step_val > 0 && (cmp == Opcode::sge || cmp == Opcode::uge || cmp == Opcode::sgt || cmp == Opcode::ugt)) {
        if (init_val > bound) return true;
        const uint64_t span = static_cast<uint64_t>(bound - init_val) +
                              ((cmp == Opcode::sgt || cmp == Opcode::ugt) ? 1ULL : 0ULL);
        const uint64_t trips = (span + static_cast<uint64_t>(step_val) - 1ULL) / static_cast<uint64_t>(step_val);
        return trips <= max_iters;
    }
    return false;
}

void append_arg_to_edges_targeting(Instruction* term, const BasicBlock* target, Value* arg) {
    if (!term || !arg) return;
    for_each_edge(*term, [&](BranchTarget& bt) {
        if (bt.block == target) bt.args.push_back(arg);
    });
}

} // namespace

GpuLoopFuelResult instrument_gpu_loop_fuel(Function& fn, const GpuLoopFuelOptions& opts) {
    GpuLoopFuelResult res;
    if (!fn.parent() || !fn.entry_block()) {
        res.ok = false;
        res.violations.push_back("invalid function/module for GPU loop fuel");
        res.diagnostic = res.violations.back();
        return res;
    }

    fn.rebuild_cfg_predecessors();
    DominatorTree dom(fn);
    LoopAnalysis la(fn, dom);
    std::vector<LoopInfo*> loops = la.post_order_loops();
    if (loops.empty()) {
        res.diagnostic = "no loops present";
        return res;
    }

    GpuDivergenceAnalysis div(fn);
    Builder b(*fn.parent());
    b.set_function(&fn);

    for (LoopInfo* loop : loops) {
        if (!loop || !loop->header()) continue;
        if (try_detect_static_affine_bound(*loop, opts.max_loop_iterations)) {
            ++res.loops_statically_bounded;
            continue;
        }

        BasicBlock* header = loop->header();
        Instruction* header_term = header->terminator();
        if (!header_term) {
            res.ok = false;
            res.violations.push_back("loop header missing terminator");
            continue;
        }

        bool has_barrier = false;
        DebugLoc barrier_loc;
        for (BasicBlock* lbb : loop->blocks()) {
            if (!lbb) continue;
            for (const Instruction* inst : *lbb) {
                if (is_barrier_call(inst)) {
                    has_barrier = true;
                    barrier_loc = inst->loc();
                    break;
                }
            }
            if (has_barrier) break;
        }

        if (has_barrier && div.is_under_divergent_control(header) && opts.reject_unbounded_divergent_barrier_loops) {
            res.ok = false;
            res.violations.push_back(with_loc(opts.debug_ctx, barrier_loc,
                                              "unbounded loop with barrier under divergent control rejected"));
            continue;
        }

        std::vector<BasicBlock*> ext_exits;
        for (BasicBlock* lbb : loop->blocks()) {
            if (!lbb) continue;
            for (BasicBlock* s : lbb->successors()) {
                if (s && !loop->contains(s) && std::find(ext_exits.begin(), ext_exits.end(), s) == ext_exits.end()) {
                    ext_exits.push_back(s);
                }
            }
        }

        const bool header_controls_exit =
            (header_term->opcode() == Opcode::br_if) &&
            (loop->contains(header_term->true_target().block) != loop->contains(header_term->false_target().block));

        if (!header_controls_exit) {
            if (ext_exits.size() > 1 || (ext_exits.size() == 1 && ext_exits[0]->param_count() > 0) ||
                (ext_exits.empty() && !fn.return_type().is_void())) {
                res.ok = false;
                res.violations.push_back(with_loc(opts.debug_ctx, header_term->loc(),
                                                  "unbounded loop shape unsupported for structured fuel injection"));
                continue;
            }
        }

        // Without the header controlling the exit, the fuel check sits at the
        // top of the header and leaves the loop before any of its blocks runs,
        // so a loop exit reached that way is no longer dominated by them: when
        // a value defined in the loop is used outside it, a thread out of fuel
        // returns instead of leaving through the exit.
        bool loop_value_escapes = false;
        if (!header_controls_exit) {
            std::unordered_set<const Value*> loop_defs;
            for (BasicBlock* lbb : loop->blocks()) {
                if (!lbb) continue;
                for (const Instruction* inst : *lbb) {
                    if (inst && inst->produces_value()) loop_defs.insert(inst->result());
                }
            }
            for (BasicBlock* obb : fn.blocks()) {
                if (!obb || loop->contains(obb) || loop_value_escapes) continue;
                for (const Instruction* inst : *obb) {
                    for_each_use(*inst, [&](const Value* v) {
                        if (loop_defs.count(v)) loop_value_escapes = true;
                    });
                    if (loop_value_escapes) break;
                }
            }
            if (loop_value_escapes && !fn.return_type().is_void()) {
                res.ok = false;
                res.violations.push_back(with_loc(opts.debug_ctx, header_term->loc(),
                                                  "unbounded loop whose values are used after it, in a function "
                                                  "returning a value, unsupported for structured fuel injection"));
                continue;
            }
        }

        Value* fuel_param = b.add_block_param(header, Type::i32());

        // Pass initial fuel on every outside edge entering `header`.
        for (BasicBlock* pred : header->predecessors()) {
            if (!pred || !pred->terminator() || loop->contains(pred)) continue;
            Instruction* pterm = pred->terminator();
            b.position_before(pterm);
            Value* init_fuel = b.build_iconst_i32(static_cast<int32_t>(opts.max_loop_iterations));
            append_arg_to_edges_targeting(pterm, header, init_fuel);
        }

        // Collect all backedge instructions targeting `header`.
        std::vector<Instruction*> latch_terms;
        for (BasicBlock* pred : header->predecessors()) {
            if (pred && pred->terminator() && loop->contains(pred)) {
                latch_terms.push_back(pred->terminator());
            }
        }

        if (header_controls_exit) {
            b.position_before(header_term);
            b.set_current_loc(header_term->loc());
            Value* zero = b.build_iconst_i32(0);
            Value* one = b.build_iconst_i32(1);
            Value* next_fuel = b.build_sub(fuel_param, one);
            for (Instruction* lt : latch_terms) {
                append_arg_to_edges_targeting(lt, header, next_fuel);
            }
            const bool true_in_loop = loop->contains(header_term->true_target().block);
            const bool is_self_loop =
                (header_term->true_target().block == header) ||
                (header_term->false_target().block == header);
            Value* fuel_to_check = is_self_loop ? next_fuel : fuel_param;
            Value* orig_cond = header_term->operand(0);
            Value* new_cond = true_in_loop
                ? b.build_and(orig_cond, b.build_ugt(fuel_to_check, zero))
                : b.build_or(orig_cond, b.build_eq(fuel_to_check, zero));
            header_term->set_operand(0, new_cond);
        } else {
            BasicBlock* exit_bb = (ext_exits.empty() || loop_value_escapes) ? nullptr : ext_exits.front();
            if (!exit_bb) {
                exit_bb = b.append_block(std::string(header->name()) + ".fuel_exit");
                b.position_at_end(exit_bb);
                b.build_ret_void();
            }

            BasicBlock* body_cont = b.append_block(std::string(header->name()) + ".fuel_body");
            std::vector<Instruction*> moved;
            for (Instruction* inst : *header) {
                if (inst) moved.push_back(inst);
            }
            for (Instruction* inst : moved) {
                header->remove_instruction(inst);
                body_cont->append_instruction(inst);
            }

            b.position_at_end(header);
            Value* zero = b.build_iconst_i32(0);
            Value* has_fuel = b.build_ugt(fuel_param, zero);
            b.build_br_if(has_fuel, body_cont, {}, exit_bb, {});

            b.position_before(header_term);
            Value* next_fuel = b.build_sub(fuel_param, b.build_iconst_i32(1));
            for (Instruction* lt : latch_terms) {
                append_arg_to_edges_targeting(lt, header, next_fuel);
            }
        }

        ++res.loops_fuel_instrumented;
    }

    b.clear_current_loc();
    fn.rebuild_cfg_predecessors();
    if (res.ok && !verify_rewritten(fn, "instrument_gpu_loop_fuel produced invalid MIR", res.violations)) {
        res.ok = false;
    }
    res.diagnostic = res.violations.empty() ? "gpu loop fuel check completed" : join_messages(res.violations);
    return res;
}

} // namespace brass::verify
