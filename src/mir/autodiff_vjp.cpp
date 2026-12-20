#include "autodiff_vjp_internal.hpp"

#include <brass/mir/verifier.hpp>

#include <algorithm>
#include <functional>
#include <unordered_map>
#include <unordered_set>

namespace brass {

namespace ad_detail {

Value* clone_fwd_inst(Builder& b, const Instruction* inst,
                      const std::unordered_map<const Value*, Value*>& val_map) {
    auto map_op = [&](const Value* v) -> Value* {
        if (!v) return nullptr;
        auto it = val_map.find(v);
        return it != val_map.end() ? it->second : const_cast<Value*>(v);
    };

    Instruction* copy = b.arena().make<Instruction>(inst->opcode(), inst->type());
    copy->copy_attributes_from(*inst);
    if (!inst->symbol().empty()) {
        copy->set_symbol(b.current_module()->string_pool().intern(inst->symbol()));
    }
    if (!inst->extra_symbol().empty()) {
        copy->set_extra_symbol(b.current_module()->string_pool().intern(inst->extra_symbol()));
    }
    copy->set_loc(inst->loc());
    for (const Value* op : inst->operands()) {
        copy->add_operand(map_op(op));
    }
    Value* res = nullptr;
    if (inst->produces_value()) {
        res = b.create_value(inst->type());
        res->set_defining_instruction(copy);
        copy->set_result(res);
    }
    b.insert(copy);
    return res;
}

} // namespace ad_detail

namespace {

using namespace ad_detail;

/// Computes a reverse-postorder traversal of `blocks` within `scope` starting from `root`.
std::vector<const BasicBlock*> compute_rpo(const BasicBlock* root,
                                           const std::unordered_set<const BasicBlock*>& scope) {
    std::vector<const BasicBlock*> postorder;
    std::unordered_set<const BasicBlock*> visited;
    std::function<void(const BasicBlock*)> dfs = [&](const BasicBlock* bb) {
        if (!bb || !scope.count(bb) || !visited.insert(bb).second) return;
        for (BasicBlock* succ : bb->successors()) {
            dfs(succ);
        }
        postorder.push_back(bb);
    };
    dfs(root);
    std::reverse(postorder.begin(), postorder.end());
    return postorder;
}

bool loop_has_memory_writes(const LoopTapeInfo& lti) {
    for (const BasicBlock* bb : lti.rpo_blocks) {
        for (const Instruction* inst : *bb) {
            const Opcode op = inst->opcode();
            if (op == Opcode::store || op == Opcode::store_indexed || op == Opcode::vstore) return true;
            if (op == Opcode::call && (is_gpu_shared_store(inst->symbol()) || is_gpu_barrier(inst->symbol()))) {
                return true;
            }
        }
    }
    return false;
}

/// Collects all incoming edges `(pred_block, args)` targeting `target` in `primal`.
IncomingEdgeList collect_incoming_edges(const Function& primal, const BasicBlock* target) {
    std::vector<std::pair<const BasicBlock*, std::vector<const Value*>>> edges;
    for (const BasicBlock* bb : primal.blocks()) {
        const Instruction* term = bb->terminator();
        if (!term) continue;
        auto check = [&](const BranchTarget& bt) {
            if (bt.block == target) {
                std::vector<const Value*> args(bt.args.begin(), bt.args.end());
                edges.emplace_back(bb, std::move(args));
            }
        };
        if (term->opcode() == Opcode::br) {
            check(term->branch_target());
        } else if (term->opcode() == Opcode::br_if) {
            check(term->true_target());
            check(term->false_target());
        } else if (term->opcode() == Opcode::switch_) {
            check(term->default_target());
            for (const auto& sc : term->switch_cases()) check(sc.target);
        }
    }
    return edges;
}

} // namespace

AdResult build_vjp(Module& mod, const Function& primal, const AdConfig& cfg) {
    AdResult result;
    if (!primal.has_body() || !primal.entry_block()) {
        result.diagnostic = "build_vjp: primal function has no body";
        return result;
    }

    // Ensure predecessors are fresh before DominatorTree / LoopAnalysis.
    const_cast<Function&>(primal).rebuild_cfg_predecessors();

    result.activity = analyze_activity(primal, cfg);
    const ActivityReport& act = result.activity;

    const BasicBlock* primal_entry = primal.entry_block();
    const Type ret_type = primal.return_type();
    const bool has_active_ret = !ret_type.is_void() && act.return_is_active && is_differentiable_type(ret_type);

    // Check if we can use single-scalar return convention (composable with build_jvp for 2nd-order AD).
    const bool single_scalar_ret =
        cfg.return_single_grad && has_active_ret &&
        act.resolved_active_params.size() == 1 &&
        cfg.output_ptr_params.empty() &&
        is_differentiable_type(primal.param_type(act.resolved_active_params[0]));

    // Build VJP parameter list:
    //   [primal params...]
    //   [adj_ret if has_active_ret]
    //   [grad_p_i (ptr) for each active param (unless single_scalar_ret)]
    //   [grad_out_j (ptr) for each output_ptr_param not already in active_params]
    std::vector<Type> vjp_param_types = primal.param_types();
    if (has_active_ret) vjp_param_types.push_back(ret_type);

    std::vector<size_t> grad_out_param_indices;
    if (!single_scalar_ret) {
        grad_out_param_indices = act.resolved_active_params;
        for (size_t oi : cfg.output_ptr_params) {
            if (std::find(grad_out_param_indices.begin(), grad_out_param_indices.end(), oi) ==
                grad_out_param_indices.end()) {
                grad_out_param_indices.push_back(oi);
            }
        }
        for (size_t idx : grad_out_param_indices) {
            if (idx >= primal.param_count()) {
                result.diagnostic = "build_vjp: active_params index out of range";
                return result;
            }
            vjp_param_types.push_back(Type::ptr());
        }
    }

    const Type vjp_ret_type = single_scalar_ret
                                  ? primal.param_type(act.resolved_active_params[0])
                                  : Type::void_type();
    const std::string fn_name = cfg.output_name.empty()
                                    ? (std::string(primal.name()) + "__vjp")
                                    : cfg.output_name;
    Function* vjp = mod.create_function(fn_name, vjp_ret_type, vjp_param_types);
    vjp->set_allow_fp_reassociation(primal.allow_fp_reassociation());

    // Analyze dominators and natural loops on primal.
    DominatorTree dom(primal);
    LoopAnalysis loop_analysis(const_cast<Function&>(primal), dom);

    // Map blocks to their enclosing top-level loop (nested loops flattened under outer loop or rejected if >1 depth).
    std::vector<LoopTapeInfo> loops;
    std::unordered_map<const BasicBlock*, size_t> block_to_loop;
    for (const auto& up : loop_analysis.top_level_loops()) {
        if (!up->sub_loops().empty()) {
            result.diagnostic = "build_vjp: nested dynamic loops inside a single function require inner loop extraction or unrolling";
            mod.remove_function(vjp);
            return result;
        }
        LoopTapeInfo lti;
        lti.loop = up.get();
        lti.header = up->header();
        for (BasicBlock* bb : up->blocks()) {
            lti.blocks.insert(bb);
            block_to_loop[bb] = loops.size();
        }
        lti.rpo_blocks = compute_rpo(lti.header, lti.blocks);
        for (const BasicBlock* bb : lti.rpo_blocks) {
            for (const Value* p : bb->params()) {
                lti.defined_values.insert(p);
                if (act.is_active(p)) lti.active_defined_values.push_back(p);
            }
            for (const Instruction* inst : *bb) {
                if (inst->produces_value()) {
                    lti.defined_values.insert(inst->result());
                    if (act.is_active(inst->result())) lti.active_defined_values.push_back(inst->result());
                }
            }
        }
        auto all_hdr_edges = collect_incoming_edges(primal, lti.header);
        for (auto& edge : all_hdr_edges) {
            if (lti.blocks.count(edge.first)) lti.latch_edges.push_back(std::move(edge));
            else lti.entry_edges.push_back(std::move(edge));
        }
        const uint32_t max_iters_cfg = std::max<uint32_t>(cfg.max_loop_tape_iters, 1u);
        if (cfg.checkpoint_slots >= 2u && !loop_has_memory_writes(lti)) {
            lti.use_revolve = true;
            lti.ckpt_slots = cfg.checkpoint_slots;
            lti.tape_cap = std::max<uint32_t>(cfg.checkpoint_segment_len, 1u);
            ++result.revolve_loops_checkpointed;
        } else {
            lti.use_revolve = false;
            lti.tape_cap = max_iters_cfg;
        }
        loops.push_back(std::move(lti));
    }
    result.loop_count = loops.size();

    // Collect every primal value needed during reverse pullback (and outer operands for Revolve replay & interproc calls).
    std::unordered_set<const Value*> needed_values;
    for (const Value* v : act.active_values) needed_values.insert(v);
    for (const BasicBlock* bb : primal.blocks()) {
        for (const Instruction* inst : *bb) {
            if (!act.is_active(inst)) continue;
            const bool is_user_call = (inst->opcode() == Opcode::call && !is_gpu_shared_load(inst->symbol()) &&
                                       !is_gpu_shared_store(inst->symbol()) && !is_gpu_barrier(inst->symbol()));
            for (const Value* op : inst->operands()) {
                if (op && !op->type().is_void() && (!op->type().is_pointer() || is_user_call)) {
                    needed_values.insert(op);
                }
            }
            if (inst->produces_value() && !inst->type().is_pointer()) {
                needed_values.insert(inst->result());
            }
        }
    }
    for (const LoopTapeInfo& lti : loops) {
        if (!lti.use_revolve) continue;
        for (const BasicBlock* lbb : lti.rpo_blocks) {
            for (const Instruction* inst : *lbb) {
                auto mark_outer = [&](const Value* v) {
                    if (v && !v->type().is_void() && !lti.defined_values.count(v)) {
                        needed_values.insert(v);
                    }
                };
                for (const Value* op : inst->operands()) mark_outer(op);
                if (inst->opcode() == Opcode::br) {
                    for (const Value* a : inst->branch_target().args) mark_outer(a);
                } else if (inst->opcode() == Opcode::br_if) {
                    for (const Value* a : inst->true_target().args) mark_outer(a);
                    for (const Value* a : inst->false_target().args) mark_outer(a);
                } else if (inst->opcode() == Opcode::switch_) {
                    for (const Value* a : inst->default_target().args) mark_outer(a);
                    for (const auto& sc : inst->switch_cases()) {
                        for (const Value* a : sc.target.args) mark_outer(a);
                    }
                }
            }
        }
    }

    // Build top-level DAG ordering of blocks (treating each loop as a single supernode at its header).
    std::unordered_set<const BasicBlock*> all_reachable(dom.reachable_blocks().begin(), dom.reachable_blocks().end());
    std::vector<const BasicBlock*> global_rpo = compute_rpo(primal_entry, all_reachable);

    // Precompute incoming edges for all non-loop-header blocks with >1 predecessor.
    std::unordered_map<const BasicBlock*, std::vector<std::pair<const BasicBlock*, std::vector<const Value*>>>> block_in_edges;
    for (const BasicBlock* bb : global_rpo) {
        if (bb == primal_entry) continue;
        block_in_edges[bb] = collect_incoming_edges(primal, bb);
    }

    Builder b(mod);
    b.set_function(vjp);

    // Entry setup block allocates all value/adjoint/tape slots before jumping to cloned primal entry.
    BasicBlock* setup_bb = b.append_block("vjp_setup");
    std::vector<Value*> entry_primal_params;
    entry_primal_params.reserve(primal.param_count());
    for (size_t i = 0; i < primal.param_count(); ++i) {
        entry_primal_params.push_back(b.add_block_param(setup_bb, primal.param_type(i)));
    }
    Value* adj_ret_param = has_active_ret ? b.add_block_param(setup_bb, ret_type) : nullptr;
    std::unordered_map<size_t, Value*> grad_ptr_params;
    for (size_t idx : grad_out_param_indices) {
        grad_ptr_params[idx] = b.add_block_param(setup_bb, Type::ptr());
    }

    VjpEmitContext ctx{mod, primal, cfg, act, b, {}, {}, {}, {}, {}, 0, {}};
    for (size_t oi : cfg.output_ptr_params) {
        if (oi < primal_entry->param_count()) {
            ctx.output_ptr_roots.insert(primal_entry->param(oi));
        }
    }
    for (auto& [idx, gp] : grad_ptr_params) {
        if (idx < primal_entry->param_count() && primal.param_type(idx).is_pointer()) {
            ctx.grad_ptr_map[primal_entry->param(idx)] = gp;
        }
    }

    size_t total_tape_bytes = 0;

    // 1. Allocate scalar/vector value slots, adjoint slots, ran/pred flags, and loop tapes in setup_bb.
    b.position_at_end(setup_bb);
    std::unordered_map<const BasicBlock*, Value*> dag_ran_slot;
    std::unordered_map<const BasicBlock*, Value*> dag_pred_slot;

    auto is_in_loop = [&](const BasicBlock* bb) -> bool {
        return block_to_loop.find(bb) != block_to_loop.end();
    };
    auto def_loop_of = [&](const Value* v) -> int {
        if (!v) return -1;
        const BasicBlock* def_bb = v->is_block_param()
                                       ? v->defining_block()
                                       : (v->defining_instruction() ? v->defining_instruction()->parent() : nullptr);
        if (!def_bb) return -1;
        auto it = block_to_loop.find(def_bb);
        return it != block_to_loop.end() ? static_cast<int>(it->second) : -1;
    };

    // Adjoint slots for every active value (zero-initialized).
    for (const BasicBlock* bb : global_rpo) {
        auto alloc_adj = [&](const Value* v) {
            if (!v || !act.is_active(v) || ctx.adj_slot.count(v)) return;
            const uint32_t sz = std::max<uint32_t>(static_cast<uint32_t>(v->type().size_in_bytes()), 4u);
            Value* s = b.build_alloca(sz, type_align_bytes(v->type()));
            b.build_store(v->type(), s, 0, build_fp_zero(b, v->type()));
            ctx.adj_slot[v] = s;
            total_tape_bytes += sz;
        };
        for (const Value* p : bb->params()) alloc_adj(p);
        for (const Instruction* inst : *bb) {
            if (inst->produces_value()) alloc_adj(inst->result());
        }
    }

    // Value slots for needed values outside loops, and per-iteration tape arrays for values inside loops.
    // Loop-defined values that escape to post-loop blocks ALSO get a scalar `val_slot` holding their
    // final exit value so `rev_<exit_bb>` can load them cleanly before reversing the loop.
    std::unordered_set<const Value*> loop_escaped_vals;
    for (const BasicBlock* bb : primal.blocks()) {
        const int use_li = is_in_loop(bb) ? static_cast<int>(block_to_loop[bb]) : -1;
        for (const Instruction* inst : *bb) {
            if (!act.is_active(inst)) continue;
            for (const Value* op : inst->operands()) {
                const int dli = def_loop_of(op);
                if (dli >= 0 && dli != use_li) loop_escaped_vals.insert(op);
            }
        }
    }

    for (const Value* v : needed_values) {
        if (!v || v->type().is_void()) continue;
        const int li = def_loop_of(v);
        const uint32_t elem_sz = std::max<uint32_t>(static_cast<uint32_t>(v->type().size_in_bytes()), 4u);
        if (li < 0) {
            Value* s = b.build_alloca(elem_sz, type_align_bytes(v->type()));
            ctx.val_slot[v] = s;
            total_tape_bytes += elem_sz;
        } else {
            LoopTapeInfo& lti = loops[static_cast<size_t>(li)];
            const uint32_t bytes = elem_sz * lti.tape_cap;
            Value* arr = b.build_alloca(bytes, type_align_bytes(v->type()));
            lti.val_tape[v] = arr;
            total_tape_bytes += bytes;
            if (loop_escaped_vals.count(v)) {
                Value* esc = b.build_alloca(elem_sz, type_align_bytes(v->type()));
                ctx.val_slot[v] = esc;
                total_tape_bytes += elem_sz;
            }
        }
    }

    // DAG ran/pred slots.
    for (const BasicBlock* bb : global_rpo) {
        if (is_in_loop(bb)) continue;
        Value* rs = b.build_alloca(4, 4);
        b.build_store(Type::i32(), rs, 0, b.build_iconst_i32(0));
        dag_ran_slot[bb] = rs;
        total_tape_bytes += 4;
        if (bb != primal_entry && block_in_edges[bb].size() > 1) {
            Value* ps = b.build_alloca(4, 4);
            b.build_store(Type::i32(), ps, 0, b.build_iconst_i32(-1));
            dag_pred_slot[bb] = ps;
            total_tape_bytes += 4;
        }
    }

    // Loop tape slots.
    for (LoopTapeInfo& lti : loops) {
        lti.iter_slot = b.build_alloca(4, 4);
        b.build_store(Type::i32(), lti.iter_slot, 0, b.build_iconst_i32(0));
        lti.k_slot = b.build_alloca(4, 4);
        lti.has_carry_slot = b.build_alloca(4, 4);
        lti.entry_pred_slot = b.build_alloca(4, 4);
        b.build_store(Type::i32(), lti.entry_pred_slot, 0, b.build_iconst_i32(0));
        total_tape_bytes += 16;

        if (lti.latch_edges.size() > 1) {
            lti.latch_tape = b.build_alloca(lti.tape_cap * 4, 4);
            total_tape_bytes += lti.tape_cap * 4;
        }
        for (const BasicBlock* bb : lti.rpo_blocks) {
            if (bb != lti.header) {
                lti.ran_tape[bb] = b.build_alloca(lti.tape_cap * 4, 4);
                total_tape_bytes += lti.tape_cap * 4;
                if (block_in_edges[bb].size() > 1) {
                    lti.pred_tape[bb] = b.build_alloca(lti.tape_cap * 4, 4);
                    total_tape_bytes += lti.tape_cap * 4;
                }
            }
        }
        if (lti.use_revolve) {
            lti.ckpt_iter = b.build_alloca(lti.ckpt_slots * 4, 4);
            lti.ckpt_count = b.build_alloca(4, 4);
            lti.ckpt_stride = b.build_alloca(4, 4);
            b.build_store(Type::i32(), lti.ckpt_count, 0, b.build_iconst_i32(0));
            b.build_store(Type::i32(), lti.ckpt_stride, 0, b.build_iconst_i32(1));
            total_tape_bytes += lti.ckpt_slots * 4 + 8;
            lti.ckpt_hdr.reserve(lti.header->param_count());
            for (const Value* hp : lti.header->params()) {
                const uint32_t sz = std::max<uint32_t>(static_cast<uint32_t>(hp->type().size_in_bytes()), 4u);
                lti.ckpt_hdr.push_back(b.build_alloca(lti.ckpt_slots * sz, type_align_bytes(hp->type())));
                total_tape_bytes += lti.ckpt_slots * sz;
            }
        }
        for (const Value* hp : lti.header->params()) {
            if (!act.is_active(hp)) continue;
            const uint32_t sz = std::max<uint32_t>(static_cast<uint32_t>(hp->type().size_in_bytes()), 4u);
            Value* cs = b.build_alloca(sz, type_align_bytes(hp->type()));
            b.build_store(hp->type(), cs, 0, build_fp_zero(b, hp->type()));
            lti.carry_adj[hp] = cs;
            total_tape_bytes += sz;
        }
    }
    result.tape_alloca_bytes = total_tape_bytes;

    // 2. Create forward blocks and reverse entry block.
    std::unordered_map<const BasicBlock*, BasicBlock*> fwd_bb_map;
    std::unordered_map<const Value*, Value*> fwd_val_map;
    for (const BasicBlock* bb : global_rpo) {
        BasicBlock* fbb = b.append_block("fwd_" + std::string(bb->name()));
        fwd_bb_map[bb] = fbb;
        for (size_t i = 0; i < bb->param_count(); ++i) {
            const Value* p = bb->param(i);
            fwd_val_map[p] = b.add_block_param(fbb, p->type());
        }
    }
    BasicBlock* rev_entry_bb = b.append_block("rev_entry");

    // Jump from setup_bb to cloned primal entry passing primal params.
    b.position_at_end(setup_bb);
    b.build_br(fwd_bb_map[primal_entry], entry_primal_params);

    // Helper: save a forward value `orig_v` (holding `fwd_v`) into its scalar slot or loop tape.
    auto save_fwd_value = [&](const Value* orig_v, Value* fwd_v, Value* loop_idx) {
        if (!orig_v || !fwd_v || !needed_values.count(orig_v)) return;
        if (auto it = ctx.val_slot.find(orig_v); it != ctx.val_slot.end()) {
            b.build_store(orig_v->type(), it->second, 0, fwd_v);
        }
        const int li = def_loop_of(orig_v);
        if (li >= 0 && loop_idx) {
            auto& lti = loops[static_cast<size_t>(li)];
            if (auto it = lti.val_tape.find(orig_v); it != lti.val_tape.end()) {
                b.build_store_indexed(orig_v->type(), it->second, loop_idx, type_scale_bytes(orig_v->type()), 0, fwd_v);
            }
        }
    };

    // Helper: emit edge bookkeeping before jumping from `from_bb` to `to_bb`.
    auto emit_edge_record = [&](const BasicBlock* from_bb, const BasicBlock* to_bb, Value* cur_loop_idx) {
        auto to_lit = block_to_loop.find(to_bb);
        if (to_lit != block_to_loop.end()) {
            LoopTapeInfo& lti = loops[to_lit->second];
            if (to_bb == lti.header) {
                if (!lti.blocks.count(from_bb)) {
                    // External entry into loop header: reset iter_slot to 0 and record entry edge index.
                    b.build_store(Type::i32(), lti.iter_slot, 0, b.build_iconst_i32(0));
                    if (lti.use_revolve) {
                        b.build_store(Type::i32(), lti.ckpt_count, 0, b.build_iconst_i32(0));
                        b.build_store(Type::i32(), lti.ckpt_stride, 0, b.build_iconst_i32(1));
                    }
                    for (size_t ei = 0; ei < lti.entry_edges.size(); ++ei) {
                        if (lti.entry_edges[ei].first == from_bb) {
                            b.build_store(Type::i32(), lti.entry_pred_slot, 0, b.build_iconst_i32(static_cast<int32_t>(ei)));
                            break;
                        }
                    }
                } else if (!lti.use_revolve && lti.latch_tape && cur_loop_idx) {
                    for (size_t li = 0; li < lti.latch_edges.size(); ++li) {
                        if (lti.latch_edges[li].first == from_bb) {
                            b.build_store_indexed(Type::i32(), lti.latch_tape, cur_loop_idx, 4, 0,
                                                  b.build_iconst_i32(static_cast<int32_t>(li)));
                            break;
                        }
                    }
                }
                return;
            }
            // Non-header block inside loop.
            if (!lti.use_revolve) {
                if (auto pit = lti.pred_tape.find(to_bb); pit != lti.pred_tape.end() && cur_loop_idx) {
                    const auto& edges = block_in_edges[to_bb];
                    for (size_t ei = 0; ei < edges.size(); ++ei) {
                        if (edges[ei].first == from_bb) {
                            b.build_store_indexed(Type::i32(), pit->second, cur_loop_idx, 4, 0,
                                                  b.build_iconst_i32(static_cast<int32_t>(ei)));
                            break;
                        }
                    }
                }
            }
            return;
        }
        // DAG block target.
        if (auto pit = dag_pred_slot.find(to_bb); pit != dag_pred_slot.end()) {
            const auto& edges = block_in_edges[to_bb];
            for (size_t ei = 0; ei < edges.size(); ++ei) {
                if (edges[ei].first == from_bb) {
                    b.build_store(Type::i32(), pit->second, 0, b.build_iconst_i32(static_cast<int32_t>(ei)));
                    break;
                }
            }
        }
    };

    // 3. Emit forward pass blocks.
    for (const BasicBlock* bb : global_rpo) {
        b.position_at_end(fwd_bb_map[bb]);
        Value* cur_loop_idx = nullptr;

        if (auto lit = block_to_loop.find(bb); lit != block_to_loop.end()) {
            LoopTapeInfo& lti = loops[lit->second];
            if (lti.use_revolve) {
                if (bb == lti.header) {
                    Value* t = b.build_load(Type::i32(), lti.iter_slot, 0);
                    b.build_store(Type::i32(), lti.iter_slot, 0, b.build_add(t, b.build_iconst_i32(1)));
                    std::vector<Value*> hdr_vals;
                    hdr_vals.reserve(bb->param_count());
                    for (const Value* hp : bb->params()) hdr_vals.push_back(fwd_val_map[hp]);
                    emit_revolve_forward_capture(b, lti, t, hdr_vals);
                }
                // cur_loop_idx stays nullptr so forward pass does zero per-iteration taping!
            } else if (bb == lti.header) {
                Value* t = b.build_load(Type::i32(), lti.iter_slot, 0);
                Value* max_m1 = b.build_iconst_i32(static_cast<int32_t>(lti.tape_cap - 1));
                Value* in_range = b.build_slt(t, max_m1);
                cur_loop_idx = b.build_select(in_range, t, max_m1);
                b.build_store(Type::i32(), lti.iter_slot, 0, b.build_add(t, b.build_iconst_i32(1)));
                // Clear per-iteration ran flags for non-header blocks in this loop.
                for (const BasicBlock* lbb : lti.rpo_blocks) {
                    if (lbb != lti.header) {
                        b.build_store_indexed(Type::i32(), lti.ran_tape[lbb], cur_loop_idx, 4, 0, b.build_iconst_i32(0));
                    }
                }
            } else {
                // Current iteration index is (iter_slot - 1), clamped to [0, tape_cap - 1].
                Value* t_m1 = b.build_sub(b.build_load(Type::i32(), lti.iter_slot, 0), b.build_iconst_i32(1));
                Value* max_m1 = b.build_iconst_i32(static_cast<int32_t>(lti.tape_cap - 1));
                Value* clamped = b.build_select(b.build_slt(t_m1, max_m1), t_m1, max_m1);
                cur_loop_idx = b.build_select(b.build_slt(clamped, b.build_iconst_i32(0)), b.build_iconst_i32(0), clamped);
                b.build_store_indexed(Type::i32(), lti.ran_tape[bb], cur_loop_idx, 4, 0, b.build_iconst_i32(1));
            }
        } else {
            b.build_store(Type::i32(), dag_ran_slot[bb], 0, b.build_iconst_i32(1));
        }

        // Save block parameters.
        for (const Value* p : bb->params()) {
            save_fwd_value(p, fwd_val_map[p], cur_loop_idx);
        }

        auto map_args = [&](const std::vector<Value*>& orig_args) {
            std::vector<Value*> out;
            out.reserve(orig_args.size());
            for (const Value* a : orig_args) {
                auto it = fwd_val_map.find(a);
                out.push_back(it != fwd_val_map.end() ? it->second : const_cast<Value*>(a));
            }
            return out;
        };

        for (const Instruction* inst : *bb) {
            const Opcode op = inst->opcode();
            if (op == Opcode::br) {
                const auto& t = inst->branch_target();
                emit_edge_record(bb, t.block, cur_loop_idx);
                b.build_br(fwd_bb_map[t.block], map_args(t.args));
                continue;
            }
            if (op == Opcode::br_if) {
                const auto& tt = inst->true_target();
                const auto& ft = inst->false_target();
                // Split into tiny edge-record trampolines so edge pred/iter writes happen only on taken edge.
                BasicBlock* true_edge = make_block(b, "fwd_te");
                BasicBlock* false_edge = make_block(b, "fwd_fe");
                Value* cond = fwd_val_map[inst->operand(0)];
                b.build_br_if(cond, true_edge, false_edge);

                b.position_at_end(true_edge);
                emit_edge_record(bb, tt.block, cur_loop_idx);
                b.build_br(fwd_bb_map[tt.block], map_args(tt.args));

                b.position_at_end(false_edge);
                emit_edge_record(bb, ft.block, cur_loop_idx);
                b.build_br(fwd_bb_map[ft.block], map_args(ft.args));
                continue;
            }
            if (op == Opcode::switch_) {
                const auto& dt = inst->default_target();
                BasicBlock* def_edge = make_block(b, "fwd_sw_def");
                std::vector<SwitchCase> cases;
                cases.reserve(inst->switch_cases().size());
                std::vector<std::pair<BasicBlock*, BranchTarget>> trampolines;
                for (const auto& sc : inst->switch_cases()) {
                    BasicBlock* cbb = make_block(b, "fwd_sw_c");
                    cases.emplace_back(sc.value, cbb);
                    trampolines.emplace_back(cbb, sc.target);
                }
                b.build_switch(fwd_val_map[inst->operand(0)], def_edge, cases);

                b.position_at_end(def_edge);
                emit_edge_record(bb, dt.block, cur_loop_idx);
                b.build_br(fwd_bb_map[dt.block], map_args(dt.args));
                for (auto& [cbb, tgt] : trampolines) {
                    b.position_at_end(cbb);
                    emit_edge_record(bb, tgt.block, cur_loop_idx);
                    b.build_br(fwd_bb_map[tgt.block], map_args(tgt.args));
                }
                continue;
            }
            if (op == Opcode::ret) {
                if (has_active_ret && inst->operand_count() >= 1 && act.is_active(inst->operand(0))) {
                    ctx.add_adj(inst->operand(0), adj_ret_param);
                }
                b.build_br(rev_entry_bb);
                continue;
            }
            if (op == Opcode::unreachable) {
                b.build_unreachable();
                continue;
            }

            Value* fres = clone_fwd_inst(b, inst, fwd_val_map);
            if (inst->produces_value()) {
                fwd_val_map[inst->result()] = fres;
                save_fwd_value(inst->result(), fres, cur_loop_idx);
            }

            // Shadow local allocas & GPU shared allocations for active memory slots.
            if (op == Opcode::alloca_ && inst->result() && act.is_active_ptr(inst->result())) {
                const uint32_t sz = static_cast<uint32_t>(std::max<int32_t>(inst->imm_i32(), 4));
                const uint32_t al = static_cast<uint32_t>(std::max<int32_t>(inst->offset(), 4));
                Value* gslot = b.build_alloca(sz, al);
                for (uint32_t off = 0; off + 4 <= sz && off < 256; off += 4) {
                    b.build_store(Type::i32(), gslot, static_cast<int32_t>(off), b.build_iconst_i32(0));
                }
                ctx.grad_ptr_map[inst->result()] = gslot;
            } else if ((op == Opcode::add || op == Opcode::sub) && inst->result() &&
                       inst->result()->type().is_pointer() && act.is_active_ptr(inst->result())) {
                if (Value* base_gp = ctx.grad_ptr_of(inst->operand(0))) {
                    Value* off = fwd_val_map[inst->operand(1)];
                    ctx.grad_ptr_map[inst->result()] = (op == Opcode::add) ? b.build_add(base_gp, off) : b.build_sub(base_gp, off);
                }
            } else if (op == Opcode::call && is_gpu_shared_alloc(inst->symbol()) &&
                       inst->result() && act.is_active_ptr(inst->result())) {
                std::vector<Value*> cargs;
                for (const Value* a : inst->operands()) cargs.push_back(fwd_val_map[a]);
                ctx.grad_ptr_map[inst->result()] = b.build_call(inst->symbol(), inst->type(), cargs);
            }
        }
    }

    // Helper: propagate block parameter adjoints from `bb` back to incoming predecessor edges.
    auto emit_block_param_pullback = [&](const BasicBlock* bb, Value* pred_id_val,
                                         const std::vector<std::pair<const BasicBlock*, std::vector<const Value*>>>& edges) {
        if (edges.empty() || bb->param_count() == 0) return;
        bool any_active = false;
        for (const Value* p : bb->params()) {
            if (act.is_active(p)) { any_active = true; break; }
        }
        if (!any_active) return;

        if (edges.size() == 1) {
            const auto& args = edges[0].second;
            for (size_t pi = 0; pi < bb->param_count() && pi < args.size(); ++pi) {
                const Value* p = bb->param(pi);
                if (!act.is_active(p)) continue;
                ctx.add_adj(args[pi], ctx.load_adj(p));
            }
            return;
        }
        // Multiple incoming edges: guard each edge's accumulation on (pred_id_val == ei).
        for (size_t ei = 0; ei < edges.size(); ++ei) {
            const auto& args = edges[ei].second;
            Value* match = b.build_eq(pred_id_val, b.build_iconst_i32(static_cast<int32_t>(ei)));
            for (size_t pi = 0; pi < bb->param_count() && pi < args.size(); ++pi) {
                const Value* p = bb->param(pi);
                if (!act.is_active(p) || !act.is_active(args[pi])) continue;
                Value* g = ctx.load_adj(p);
                Value* contrib = b.build_select(match, g, build_fp_zero(b, p->type()));
                ctx.add_adj(args[pi], contrib);
            }
        }
    };

    // Helper: emit reverse instructions for a single basic block `bb`.
    auto emit_block_instructions_reverse = [&](const BasicBlock* bb) -> bool {
        std::vector<const Instruction*> insts;
        for (const Instruction* inst : *bb) {
            if (!inst->is_terminator()) insts.push_back(inst);
        }
        for (auto it = insts.rbegin(); it != insts.rend(); ++it) {
            if (!emit_inst_pullback(ctx, *it)) return false;
        }
        return true;
    };

    // Build top-level contracted DAG RPO so every loop supernode precedes all of its exit blocks.
    std::vector<const BasicBlock*> rev_dag_rpo;
    {
        std::vector<const BasicBlock*> post;
        std::unordered_set<const BasicBlock*> vis;
        auto canon = [&](const BasicBlock* bb) -> const BasicBlock* {
            auto it = block_to_loop.find(bb);
            return (it != block_to_loop.end()) ? loops[it->second].header : bb;
        };
        std::function<void(const BasicBlock*)> dfs = [&](const BasicBlock* node) {
            node = canon(node);
            if (!node || !all_reachable.count(node) || !vis.insert(node).second) return;
            auto lit = block_to_loop.find(node);
            if (lit != block_to_loop.end()) {
                for (const BasicBlock* lbb : loops[lit->second].rpo_blocks) {
                    for (BasicBlock* succ : lbb->successors()) {
                        if (!loops[lit->second].blocks.count(succ)) dfs(succ);
                    }
                }
            } else {
                for (BasicBlock* succ : node->successors()) dfs(succ);
            }
            post.push_back(node);
        };
        dfs(primal_entry);
        std::reverse(post.begin(), post.end());
        rev_dag_rpo = std::move(post);
    }

    // 4. Emit reverse pass in reverse contracted DAG RPO (guarantees all loop exits reverse before the loop!).
    b.position_at_end(rev_entry_bb);
    std::unordered_set<size_t> reversed_loops;

    for (auto rit = rev_dag_rpo.rbegin(); rit != rev_dag_rpo.rend(); ++rit) {
        const BasicBlock* bb = *rit;
        auto lit = block_to_loop.find(bb);
        if (lit != block_to_loop.end()) {
            const size_t loop_idx = lit->second;
            if (!reversed_loops.insert(loop_idx).second) continue;

            LoopTapeInfo& lti = loops[loop_idx];
            if (lti.use_revolve) {
                if (!emit_revolve_reverse_loop(ctx, lti, block_in_edges, fwd_val_map,
                                               emit_block_instructions_reverse, emit_block_param_pullback)) {
                    result.diagnostic = ctx.error;
                    mod.remove_function(vjp);
                    return result;
                }
                continue;
            }
            // Reverse loop header/body/latch for iterations k = min(T, tape_cap) - 1 down to 0.
            Value* total_t = b.build_load(Type::i32(), lti.iter_slot, 0);
            Value* cap_t = b.build_iconst_i32(static_cast<int32_t>(lti.tape_cap));
            Value* clamped_t = b.build_select(b.build_slt(total_t, cap_t), total_t, cap_t);
            Value* init_k = b.build_sub(clamped_t, b.build_iconst_i32(1));
            b.build_store(Type::i32(), lti.k_slot, 0, init_k);
            b.build_store(Type::i32(), lti.has_carry_slot, 0, b.build_iconst_i32(0));

            BasicBlock* rev_loop_hdr = make_block(b, "rev_lhdr_" + std::string(lti.header->name()));
            BasicBlock* rev_loop_body = make_block(b, "rev_lbody_" + std::string(lti.header->name()));
            BasicBlock* rev_loop_done = make_block(b, "rev_ldone_" + std::string(lti.header->name()));
            b.build_br(rev_loop_hdr);

            b.position_at_end(rev_loop_hdr);
            Value* k = b.build_load(Type::i32(), lti.k_slot, 0);
            Value* keep_going = b.build_sge(k, b.build_iconst_i32(0));
            b.build_br_if(keep_going, rev_loop_body, rev_loop_done);

            b.position_at_end(rev_loop_body);
            // If has_carry != 0 (i.e. k < T - 1), zero per-iteration adjoints and inject carry_adj into latch args!
            Value* has_carry = b.build_load(Type::i32(), lti.has_carry_slot, 0);
            BasicBlock* carry_bb = make_block(b, "rev_lcarry");
            BasicBlock* after_carry_bb = make_block(b, "rev_lafter_carry");
            b.build_br_if(b.build_ne(has_carry, b.build_iconst_i32(0)), carry_bb, after_carry_bb);

            b.position_at_end(carry_bb);
            for (const Value* v : lti.active_defined_values) ctx.zero_adj(v);
            Value* latch_id = lti.latch_tape ? b.build_load_indexed(Type::i32(), lti.latch_tape, k, 4, 0) : nullptr;
            for (size_t li = 0; li < lti.latch_edges.size(); ++li) {
                const auto& args = lti.latch_edges[li].second;
                Value* match = (lti.latch_edges.size() == 1)
                                   ? nullptr
                                   : b.build_eq(latch_id, b.build_iconst_i32(static_cast<int32_t>(li)));
                for (size_t pi = 0; pi < lti.header->param_count() && pi < args.size(); ++pi) {
                    const Value* hp = lti.header->param(pi);
                    if (!act.is_active(hp) || !act.is_active(args[pi])) continue;
                    Value* cval = b.build_load(hp->type(), lti.carry_adj[hp], 0);
                    if (match) cval = b.build_select(match, cval, build_fp_zero(b, hp->type()));
                    ctx.add_adj(args[pi], cval);
                }
            }
            b.build_br(after_carry_bb);

            b.position_at_end(after_carry_bb);
            // Load iteration-k primal values for all taped values in this loop.
            ctx.cur_val.clear();
            for (auto& [orig_v, tape_arr] : lti.val_tape) {
                ctx.cur_val[orig_v] = b.build_load_indexed(orig_v->type(), tape_arr, k, type_scale_bytes(orig_v->type()), 0);
            }

            // Reverse all blocks inside the loop in reverse RPO (body blocks first, then header).
            for (auto lrit = lti.rpo_blocks.rbegin(); lrit != lti.rpo_blocks.rend(); ++lrit) {
                const BasicBlock* lbb = *lrit;
                if (lbb != lti.header) {
                    Value* ran = b.build_load_indexed(Type::i32(), lti.ran_tape[lbb], k, 4, 0);
                    BasicBlock* run_bb = make_block(b, "rev_lb_" + std::string(lbb->name()));
                    BasicBlock* skip_bb = make_block(b, "rev_ls_" + std::string(lbb->name()));
                    b.build_br_if(b.build_ne(ran, b.build_iconst_i32(0)), run_bb, skip_bb);

                    b.position_at_end(run_bb);
                    if (!emit_block_instructions_reverse(lbb)) {
                        result.diagnostic = ctx.error;
                        mod.remove_function(vjp);
                        return result;
                    }
                    Value* pid = nullptr;
                    if (auto pit = lti.pred_tape.find(lbb); pit != lti.pred_tape.end()) {
                        pid = b.build_load_indexed(Type::i32(), pit->second, k, 4, 0);
                    }
                    emit_block_param_pullback(lbb, pid, block_in_edges[lbb]);
                    b.build_br(skip_bb);
                    b.position_at_end(skip_bb);
                } else {
                    if (!emit_block_instructions_reverse(lbb)) {
                        result.diagnostic = ctx.error;
                        mod.remove_function(vjp);
                        return result;
                    }
                }
            }
            ctx.cur_val.clear();

            // At top of header for iteration k: if k > 0 save carry_adj; if k == 0 propagate to entry edges.
            BasicBlock* save_carry_bb = make_block(b, "rev_lsave_carry");
            BasicBlock* prop_entry_bb = make_block(b, "rev_lprop_entry");
            BasicBlock* step_k_bb = make_block(b, "rev_lstep_k");
            b.build_br_if(b.build_sgt(k, b.build_iconst_i32(0)), save_carry_bb, prop_entry_bb);

            b.position_at_end(save_carry_bb);
            for (const Value* hp : lti.header->params()) {
                if (!act.is_active(hp)) continue;
                b.build_store(hp->type(), lti.carry_adj[hp], 0, ctx.load_adj(hp));
            }
            b.build_store(Type::i32(), lti.has_carry_slot, 0, b.build_iconst_i32(1));
            b.build_br(step_k_bb);

            b.position_at_end(prop_entry_bb);
            Value* entry_pid = b.build_load(Type::i32(), lti.entry_pred_slot, 0);
            emit_block_param_pullback(lti.header, entry_pid, lti.entry_edges);
            b.build_br(step_k_bb);

            b.position_at_end(step_k_bb);
            b.build_store(Type::i32(), lti.k_slot, 0, b.build_sub(k, b.build_iconst_i32(1)));
            b.build_br(rev_loop_hdr);

            b.position_at_end(rev_loop_done);
            continue;
        }

        // Acyclic DAG block reversal: guard on dag_ran_slot[bb] != 0.
        Value* ran = b.build_load(Type::i32(), dag_ran_slot[bb], 0);
        BasicBlock* run_bb = make_block(b, "rev_" + std::string(bb->name()));
        BasicBlock* skip_bb = make_block(b, "rev_skip_" + std::string(bb->name()));
        b.build_br_if(b.build_ne(ran, b.build_iconst_i32(0)), run_bb, skip_bb);

        b.position_at_end(run_bb);
        if (!emit_block_instructions_reverse(bb)) {
            result.diagnostic = ctx.error;
            mod.remove_function(vjp);
            return result;
        }
        if (bb != primal_entry) {
            Value* pid = nullptr;
            if (auto pit = dag_pred_slot.find(bb); pit != dag_pred_slot.end()) {
                pid = b.build_load(Type::i32(), pit->second, 0);
            }
            emit_block_param_pullback(bb, pid, block_in_edges[bb]);
        }
        b.build_br(skip_bb);
        b.position_at_end(skip_bb);
    }

    // 5. Write out final scalar/vector parameter gradients or return single grad.
    if (single_scalar_ret) {
        const Value* p = primal_entry->param(act.resolved_active_params[0]);
        b.build_ret(ctx.load_adj(p));
    } else {
        for (size_t idx : act.resolved_active_params) {
            const Value* p = primal_entry->param(idx);
            if (!is_differentiable_type(p->type())) continue;
            Value* gp = grad_ptr_params[idx];
            Value* g = ctx.load_adj(p);
            if (cfg.enable_subgroup_reduction && p->type() == Type::f32()) {
                emit_subgroup_reduced_atomic_add_f32(b, mod, gp, g);
            } else if (cfg.atomic_ptr_grads && p->type() == Type::f32()) {
                if (!mod.has_external_symbol("ptx_atom_add_f32")) mod.add_external_symbol("ptx_atom_add_f32");
                b.build_call("ptx_atom_add_f32", Type::f32(), {gp, g});
            } else if (is_fp_vector(p->type())) {
                Value* cur = b.build_vload(p->type(), gp, 0);
                b.build_vstore(p->type(), gp, 0, build_fp_add(b, cur, g));
            } else {
                Value* cur = b.build_load(p->type(), gp, 0);
                b.build_store(p->type(), gp, 0, build_fp_add(b, cur, g));
            }
        }
        b.build_ret_void();
    }

    vjp->rebuild_cfg_predecessors();
    result.shared_barriers_reversed = ctx.shared_barriers_reversed;
    if (cfg.prune_dead_primal) {
        result.pruned_dead_insts = prune_dead_ad_code(*vjp);
    }

    if (cfg.verify_output) {
        DiagnosticReporter diag;
        if (!verify_module(mod, &diag)) {
            result.diagnostic = "build_vjp: generated invalid MIR:\n" + diag.format_all();
            return result;
        }
    }

    result.ok = true;
    result.diff_fn = vjp;
    return result;
}

} // namespace brass
