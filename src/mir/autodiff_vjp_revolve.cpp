#include "autodiff_vjp_internal.hpp"

#include <algorithm>

namespace brass::ad_detail {

namespace {

Value* alloc_in_entry(Builder& b, uint32_t bytes, uint32_t align) {
    BasicBlock* cur = b.current_block();
    BasicBlock* entry = b.current_function()->entry_block();
    b.position_before(entry->terminator());
    Value* slot = b.build_alloca(bytes, align);
    b.position_at_end(cur);
    return slot;
}

} // namespace

void emit_revolve_forward_capture(Builder& b, const LoopTapeInfo& lti,
                                  Value* iter_val, const std::vector<Value*>& hdr_param_vals) {
    Value* stride = b.build_load(Type::i32(), lti.ckpt_stride, 0);
    Value* mask = b.build_sub(stride, b.build_iconst_i32(1));
    Value* rem = b.build_and(iter_val, mask);
    Value* should_save = b.build_eq(rem, b.build_iconst_i32(0));

    BasicBlock* save_bb = make_block(b, "rv_save_" + std::string(lti.header->name()));
    BasicBlock* done_bb = make_block(b, "rv_done_" + std::string(lti.header->name()));
    b.build_br_if(should_save, save_bb, done_bb);

    b.position_at_end(save_bb);
    Value* cnt = b.build_load(Type::i32(), lti.ckpt_count, 0);
    Value* cap = b.build_iconst_i32(static_cast<int32_t>(lti.ckpt_slots));
    Value* is_full = b.build_sge(cnt, cap);

    BasicBlock* thin_pre = make_block(b, "rv_thin_pre");
    BasicBlock* thin_hdr = make_block(b, "rv_thin_hdr");
    BasicBlock* thin_body = make_block(b, "rv_thin_body");
    BasicBlock* thin_done = make_block(b, "rv_thin_done");
    BasicBlock* store_bb = make_block(b, "rv_store");
    Value* j_slot = alloc_in_entry(b, 4, 4);

    b.build_br_if(is_full, thin_pre, store_bb);

    // Online thinning when S slots are full: keep even slots [0,2,4,...] -> [0,1,2,...], stride *= 2.
    const int32_t half_s = std::max<int32_t>(1, static_cast<int32_t>(lti.ckpt_slots / 2));
    b.position_at_end(thin_pre);
    b.build_store(Type::i32(), j_slot, 0, b.build_iconst_i32(0));
    b.build_br(thin_hdr);

    b.position_at_end(thin_hdr);
    Value* j = b.build_load(Type::i32(), j_slot, 0);
    b.build_br_if(b.build_slt(j, b.build_iconst_i32(half_s)), thin_body, thin_done);

    b.position_at_end(thin_body);
    Value* src_idx = b.build_mul(j, b.build_iconst_i32(2));
    Value* it_v = b.build_load_indexed(Type::i32(), lti.ckpt_iter, src_idx, 4, 0);
    b.build_store_indexed(Type::i32(), lti.ckpt_iter, j, 4, 0, it_v);
    for (size_t pi = 0; pi < lti.header->param_count(); ++pi) {
        const Type pt = lti.header->param(pi)->type();
        const uint8_t sc = type_scale_bytes(pt);
        Value* hv = b.build_load_indexed(pt, lti.ckpt_hdr[pi], src_idx, sc, 0);
        b.build_store_indexed(pt, lti.ckpt_hdr[pi], j, sc, 0, hv);
    }
    b.build_store(Type::i32(), j_slot, 0, b.build_add(j, b.build_iconst_i32(1)));
    b.build_br(thin_hdr);

    b.position_at_end(thin_done);
    b.build_store(Type::i32(), lti.ckpt_count, 0, b.build_iconst_i32(half_s));
    Value* new_stride = b.build_mul(b.build_load(Type::i32(), lti.ckpt_stride, 0), b.build_iconst_i32(2));
    b.build_store(Type::i32(), lti.ckpt_stride, 0, new_stride);
    // Re-check whether iter_val is aligned with the doubled power-of-2 stride; if not, skip saving this step.
    Value* rem2 = b.build_and(iter_val, b.build_sub(new_stride, b.build_iconst_i32(1)));
    b.build_br_if(b.build_eq(rem2, b.build_iconst_i32(0)), store_bb, done_bb);

    b.position_at_end(store_bb);
    Value* slot = b.build_load(Type::i32(), lti.ckpt_count, 0);
    b.build_store_indexed(Type::i32(), lti.ckpt_iter, slot, 4, 0, iter_val);
    for (size_t pi = 0; pi < lti.header->param_count() && pi < hdr_param_vals.size(); ++pi) {
        const Type pt = lti.header->param(pi)->type();
        b.build_store_indexed(pt, lti.ckpt_hdr[pi], slot, type_scale_bytes(pt), 0, hdr_param_vals[pi]);
    }
    b.build_store(Type::i32(), lti.ckpt_count, 0, b.build_add(slot, b.build_iconst_i32(1)));
    b.build_br(done_bb);

    b.position_at_end(done_bb);
}

bool emit_revolve_reverse_loop(
    VjpEmitContext& ctx,
    const LoopTapeInfo& lti,
    const std::unordered_map<const BasicBlock*, IncomingEdgeList>& block_in_edges,
    const std::unordered_map<const Value*, Value*>& /*outer_fwd_val_map*/,
    const std::function<bool(const BasicBlock*)>& emit_block_instructions_reverse,
    const std::function<void(const BasicBlock*, Value*, const IncomingEdgeList&)>& emit_block_param_pullback) {
    Builder& b = ctx.b;
    const ActivityReport& act = ctx.act;
    const int32_t seg_cap = static_cast<int32_t>(std::max<uint32_t>(lti.tape_cap, 1u));

    Value* seg_end_slot = alloc_in_entry(b, 4, 4);
    Value* seg_start_slot = alloc_in_entry(b, 4, 4);
    Value* cur_iter_slot = alloc_in_entry(b, 4, 4);
    Value* ckpt_idx_slot = alloc_in_entry(b, 4, 4);
    Value* local_k_slot = alloc_in_entry(b, 4, 4);

    // Initialize seg_end = total_T, has_carry = 0.
    Value* total_t = b.build_load(Type::i32(), lti.iter_slot, 0);
    b.build_store(Type::i32(), seg_end_slot, 0, total_t);
    b.build_store(Type::i32(), lti.has_carry_slot, 0, b.build_iconst_i32(0));

    BasicBlock* seg_hdr = make_block(b, "rv_seg_hdr_" + std::string(lti.header->name()));
    BasicBlock* seg_find_pre = make_block(b, "rv_find_pre");
    BasicBlock* seg_find_hdr = make_block(b, "rv_find_hdr");
    BasicBlock* seg_find_step = make_block(b, "rv_find_step");
    BasicBlock* seg_find_done = make_block(b, "rv_find_done");
    BasicBlock* bwd_init = make_block(b, "rv_bwd_init");
    BasicBlock* bwd_hdr = make_block(b, "rv_bwd_hdr");
    BasicBlock* bwd_body = make_block(b, "rv_bwd_body");
    BasicBlock* seg_next = make_block(b, "rv_seg_next");
    BasicBlock* rv_done = make_block(b, "rv_ldone_" + std::string(lti.header->name()));

    b.build_br(seg_hdr);

    // Outer segment loop: while seg_end > 0
    b.position_at_end(seg_hdr);
    Value* seg_end = b.build_load(Type::i32(), seg_end_slot, 0);
    b.build_br_if(b.build_sgt(seg_end, b.build_iconst_i32(0)), seg_find_pre, rv_done);

    // Compute seg_start = max(0, seg_end - B) and find highest checkpoint c with ckpt_iter[c] <= seg_start.
    b.position_at_end(seg_find_pre);
    Value* raw_start = b.build_sub(seg_end, b.build_iconst_i32(seg_cap));
    Value* seg_start_init = b.build_select(b.build_sgt(raw_start, b.build_iconst_i32(0)), raw_start, b.build_iconst_i32(0));
    b.build_store(Type::i32(), seg_start_slot, 0, seg_start_init);
    Value* c0 = b.build_sub(b.build_load(Type::i32(), lti.ckpt_count, 0), b.build_iconst_i32(1));
    Value* c0_clamped = b.build_select(b.build_sgt(c0, b.build_iconst_i32(0)), c0, b.build_iconst_i32(0));
    b.build_store(Type::i32(), ckpt_idx_slot, 0, c0_clamped);
    b.build_br(seg_find_hdr);

    b.position_at_end(seg_find_hdr);
    Value* c = b.build_load(Type::i32(), ckpt_idx_slot, 0);
    Value* c_it = b.build_load_indexed(Type::i32(), lti.ckpt_iter, c, 4, 0);
    Value* ss_find = b.build_load(Type::i32(), seg_start_slot, 0);
    Value* need_dec = b.build_and(b.build_sgt(c, b.build_iconst_i32(0)), b.build_sgt(c_it, ss_find));
    b.build_br_if(need_dec, seg_find_step, seg_find_done);

    b.position_at_end(seg_find_step);
    b.build_store(Type::i32(), ckpt_idx_slot, 0, b.build_sub(c, b.build_iconst_i32(1)));
    b.build_br(seg_find_hdr);

    // Create replay blocks for the loop body.
    std::unordered_map<const BasicBlock*, BasicBlock*> rp_bb_map;
    std::unordered_map<const Value*, Value*> rp_val_map;
    for (const BasicBlock* lbb : lti.rpo_blocks) {
        BasicBlock* rbb = make_block(b, "rp_" + std::string(lbb->name()));
        rp_bb_map[lbb] = rbb;
        for (size_t i = 0; i < lbb->param_count(); ++i) {
            const Value* p = lbb->param(i);
            rp_val_map[p] = b.add_block_param(rbb, p->type());
        }
    }

    // Load checkpoint c and jump into rp_bb_map[lti.header].
    b.position_at_end(seg_find_done);
    Value* chosen_c = b.build_load(Type::i32(), ckpt_idx_slot, 0);
    Value* start_iter = b.build_load_indexed(Type::i32(), lti.ckpt_iter, chosen_c, 4, 0);
    b.build_store(Type::i32(), cur_iter_slot, 0, start_iter);
    std::vector<Value*> init_hdr_args;
    init_hdr_args.reserve(lti.header->param_count());
    for (size_t pi = 0; pi < lti.header->param_count(); ++pi) {
        const Type pt = lti.header->param(pi)->type();
        init_hdr_args.push_back(b.build_load_indexed(pt, lti.ckpt_hdr[pi], chosen_c, type_scale_bytes(pt), 0));
    }
    b.build_br(rp_bb_map[lti.header], init_hdr_args);

    // Emit replay blocks: fast-forward for iter < seg_start, tape into [0..B-1] for seg_start <= iter < seg_end.
    auto resolve_rp_operand = [&](const Value* orig) -> Value* {
        if (!orig) return nullptr;
        if (auto it = rp_val_map.find(orig); it != rp_val_map.end()) return it->second;
        if (auto it = ctx.val_slot.find(orig); it != ctx.val_slot.end()) {
            return b.build_load(orig->type(), it->second, 0);
        }
        return const_cast<Value*>(orig);
    };

    for (const BasicBlock* lbb : lti.rpo_blocks) {
        b.position_at_end(rp_bb_map[lbb]);
        Value* ss = b.build_load(Type::i32(), seg_start_slot, 0);
        Value* se = b.build_load(Type::i32(), seg_end_slot, 0);
        Value* ci = nullptr;
        if (lbb == lti.header) {
            ci = b.build_load(Type::i32(), cur_iter_slot, 0);
            BasicBlock* rp_hdr_run = make_block(b, "rp_hrun");
            b.build_br_if(b.build_slt(ci, se), rp_hdr_run, bwd_init);
            b.position_at_end(rp_hdr_run);
            b.build_store(Type::i32(), cur_iter_slot, 0, b.build_add(ci, b.build_iconst_i32(1)));
        } else {
            ci = b.build_sub(b.build_load(Type::i32(), cur_iter_slot, 0), b.build_iconst_i32(1));
        }

        Value* in_win = b.build_sge(ci, ss);
        Value* local_idx_raw = b.build_sub(ci, ss);
        Value* max_slot = b.build_iconst_i32(seg_cap - 1);
        Value* local_clamped = b.build_select(b.build_slt(local_idx_raw, max_slot), local_idx_raw, max_slot);
        Value* local_idx = b.build_select(in_win, local_clamped, b.build_iconst_i32(0));

        // Guarded window bookkeeping at block entry.
        {
            BasicBlock* win_bb = make_block(b, "rp_win_ent");
            BasicBlock* cont_bb = make_block(b, "rp_cont_ent");
            b.build_br_if(in_win, win_bb, cont_bb);
            b.position_at_end(win_bb);
            if (lbb == lti.header) {
                for (const BasicBlock* ob : lti.rpo_blocks) {
                    if (ob != lti.header) {
                        b.build_store_indexed(Type::i32(), lti.ran_tape.at(ob), local_idx, 4, 0, b.build_iconst_i32(0));
                    }
                }
            } else {
                b.build_store_indexed(Type::i32(), lti.ran_tape.at(lbb), local_idx, 4, 0, b.build_iconst_i32(1));
            }
            for (const Value* p : lbb->params()) {
                if (auto vit = lti.val_tape.find(p); vit != lti.val_tape.end()) {
                    b.build_store_indexed(p->type(), vit->second, local_idx, type_scale_bytes(p->type()), 0, rp_val_map[p]);
                }
            }
            b.build_br(cont_bb);
            b.position_at_end(cont_bb);
        }

        auto emit_rp_edge = [&](const BasicBlock* to_bb, const std::vector<Value*>& orig_args) {
            if (!lti.blocks.count(to_bb)) {
                b.build_br(bwd_init);
                return;
            }
            std::vector<Value*> mapped;
            mapped.reserve(orig_args.size());
            for (const Value* a : orig_args) mapped.push_back(resolve_rp_operand(a));

            if (to_bb == lti.header && lti.latch_tape) {
                for (size_t li = 0; li < lti.latch_edges.size(); ++li) {
                    if (lti.latch_edges[li].first == lbb) {
                        BasicBlock* wt = make_block(b, "rp_wl");
                        BasicBlock* wd = make_block(b, "rp_wld");
                        b.build_br_if(in_win, wt, wd);
                        b.position_at_end(wt);
                        b.build_store_indexed(Type::i32(), lti.latch_tape, local_idx, 4, 0,
                                              b.build_iconst_i32(static_cast<int32_t>(li)));
                        b.build_br(wd);
                        b.position_at_end(wd);
                        break;
                    }
                }
            } else if (to_bb != lti.header) {
                if (auto pit = lti.pred_tape.find(to_bb); pit != lti.pred_tape.end()) {
                    const auto& edges = block_in_edges.at(to_bb);
                    for (size_t ei = 0; ei < edges.size(); ++ei) {
                        if (edges[ei].first == lbb) {
                            BasicBlock* wt = make_block(b, "rp_wp");
                            BasicBlock* wd = make_block(b, "rp_wpd");
                            b.build_br_if(in_win, wt, wd);
                            b.position_at_end(wt);
                            b.build_store_indexed(Type::i32(), pit->second, local_idx, 4, 0,
                                                  b.build_iconst_i32(static_cast<int32_t>(ei)));
                            b.build_br(wd);
                            b.position_at_end(wd);
                            break;
                        }
                    }
                }
            }
            b.build_br(rp_bb_map.at(to_bb), mapped);
        };

        for (const Instruction* inst : *lbb) {
            const Opcode op = inst->opcode();
            if (op == Opcode::br) {
                emit_rp_edge(inst->branch_target().block, inst->branch_target().args);
                continue;
            }
            if (op == Opcode::br_if) {
                BasicBlock* te = make_block(b, "rp_te");
                BasicBlock* fe = make_block(b, "rp_fe");
                b.build_br_if(resolve_rp_operand(inst->operand(0)), te, fe);
                b.position_at_end(te);
                emit_rp_edge(inst->true_target().block, inst->true_target().args);
                b.position_at_end(fe);
                emit_rp_edge(inst->false_target().block, inst->false_target().args);
                continue;
            }
            if (op == Opcode::switch_) {
                BasicBlock* de = make_block(b, "rp_swd");
                std::vector<SwitchCase> cases;
                std::vector<std::pair<BasicBlock*, BranchTarget>> tramps;
                for (const auto& sc : inst->switch_cases()) {
                    BasicBlock* cb = make_block(b, "rp_swc");
                    cases.emplace_back(sc.value, cb);
                    tramps.emplace_back(cb, sc.target);
                }
                b.build_switch(resolve_rp_operand(inst->operand(0)), de, cases);
                b.position_at_end(de);
                emit_rp_edge(inst->default_target().block, inst->default_target().args);
                for (auto& [cb, tgt] : tramps) {
                    b.position_at_end(cb);
                    emit_rp_edge(tgt.block, tgt.args);
                }
                continue;
            }
            if (op == Opcode::ret || op == Opcode::unreachable) {
                b.build_br(bwd_init);
                continue;
            }

            // Populate local map for outer operands before cloning.
            std::unordered_map<const Value*, Value*> inst_map = rp_val_map;
            for (const Value* a : inst->operands()) {
                if (a && !inst_map.count(a)) inst_map[a] = resolve_rp_operand(a);
            }
            Value* rres = clone_fwd_inst(b, inst, inst_map);
            if (inst->produces_value()) {
                rp_val_map[inst->result()] = rres;
                if (auto vit = lti.val_tape.find(inst->result()); vit != lti.val_tape.end()) {
                    BasicBlock* wt = make_block(b, "rp_wv");
                    BasicBlock* wd = make_block(b, "rp_wvd");
                    b.build_br_if(in_win, wt, wd);
                    b.position_at_end(wt);
                    b.build_store_indexed(inst->type(), vit->second, local_idx, type_scale_bytes(inst->type()), 0, rres);
                    b.build_br(wd);
                    b.position_at_end(wd);
                }
            }
        }
    }

    // Reverse pullback over the freshly taped segment [seg_start, seg_end).
    b.position_at_end(bwd_init);
    Value* se_bwd = b.build_load(Type::i32(), seg_end_slot, 0);
    Value* ss_bwd = b.build_load(Type::i32(), seg_start_slot, 0);
    Value* init_lk = b.build_sub(b.build_sub(se_bwd, ss_bwd), b.build_iconst_i32(1));
    b.build_store(Type::i32(), local_k_slot, 0, init_lk);
    b.build_br(bwd_hdr);

    b.position_at_end(bwd_hdr);
    Value* lk = b.build_load(Type::i32(), local_k_slot, 0);
    b.build_br_if(b.build_sge(lk, b.build_iconst_i32(0)), bwd_body, seg_next);

    b.position_at_end(bwd_body);
    Value* gk = b.build_add(b.build_load(Type::i32(), seg_start_slot, 0), lk);
    Value* has_carry = b.build_load(Type::i32(), lti.has_carry_slot, 0);
    BasicBlock* carry_bb = make_block(b, "rv_carry");
    BasicBlock* after_carry_bb = make_block(b, "rv_ac");
    b.build_br_if(b.build_ne(has_carry, b.build_iconst_i32(0)), carry_bb, after_carry_bb);

    b.position_at_end(carry_bb);
    for (const Value* v : lti.active_defined_values) ctx.zero_adj(v);
    Value* latch_id = lti.latch_tape ? b.build_load_indexed(Type::i32(), lti.latch_tape, lk, 4, 0) : nullptr;
    for (size_t li = 0; li < lti.latch_edges.size(); ++li) {
        const auto& args = lti.latch_edges[li].second;
        Value* match = (lti.latch_edges.size() == 1)
                           ? nullptr
                           : b.build_eq(latch_id, b.build_iconst_i32(static_cast<int32_t>(li)));
        for (size_t pi = 0; pi < lti.header->param_count() && pi < args.size(); ++pi) {
            const Value* hp = lti.header->param(pi);
            if (!act.is_active(hp) || !act.is_active(args[pi])) continue;
            Value* cval = b.build_load(hp->type(), lti.carry_adj.at(hp), 0);
            if (match) cval = b.build_select(match, cval, build_fp_zero(b, hp->type()));
            ctx.add_adj(args[pi], cval);
        }
    }
    b.build_br(after_carry_bb);

    b.position_at_end(after_carry_bb);
    ctx.cur_val.clear();
    for (const auto& [orig_v, tape_arr] : lti.val_tape) {
        ctx.cur_val[orig_v] = b.build_load_indexed(orig_v->type(), tape_arr, lk, type_scale_bytes(orig_v->type()), 0);
    }

    for (auto lrit = lti.rpo_blocks.rbegin(); lrit != lti.rpo_blocks.rend(); ++lrit) {
        const BasicBlock* lbb = *lrit;
        if (lbb != lti.header) {
            Value* ran = b.build_load_indexed(Type::i32(), lti.ran_tape.at(lbb), lk, 4, 0);
            BasicBlock* run_bb = make_block(b, "rv_lb_" + std::string(lbb->name()));
            BasicBlock* skip_bb = make_block(b, "rv_ls_" + std::string(lbb->name()));
            b.build_br_if(b.build_ne(ran, b.build_iconst_i32(0)), run_bb, skip_bb);
            b.position_at_end(run_bb);
            if (!emit_block_instructions_reverse(lbb)) return false;
            Value* pid = nullptr;
            if (auto pit = lti.pred_tape.find(lbb); pit != lti.pred_tape.end()) {
                pid = b.build_load_indexed(Type::i32(), pit->second, lk, 4, 0);
            }
            emit_block_param_pullback(lbb, pid, block_in_edges.at(lbb));
            b.build_br(skip_bb);
            b.position_at_end(skip_bb);
        } else {
            if (!emit_block_instructions_reverse(lbb)) return false;
        }
    }
    ctx.cur_val.clear();

    BasicBlock* save_carry_bb = make_block(b, "rv_sc");
    BasicBlock* prop_entry_bb = make_block(b, "rv_pe");
    BasicBlock* step_lk_bb = make_block(b, "rv_slk");
    b.build_br_if(b.build_sgt(gk, b.build_iconst_i32(0)), save_carry_bb, prop_entry_bb);

    b.position_at_end(save_carry_bb);
    for (const Value* hp : lti.header->params()) {
        if (!act.is_active(hp)) continue;
        b.build_store(hp->type(), lti.carry_adj.at(hp), 0, ctx.load_adj(hp));
    }
    b.build_store(Type::i32(), lti.has_carry_slot, 0, b.build_iconst_i32(1));
    b.build_br(step_lk_bb);

    b.position_at_end(prop_entry_bb);
    Value* entry_pid = b.build_load(Type::i32(), lti.entry_pred_slot, 0);
    emit_block_param_pullback(lti.header, entry_pid, lti.entry_edges);
    b.build_br(step_lk_bb);

    b.position_at_end(step_lk_bb);
    b.build_store(Type::i32(), local_k_slot, 0, b.build_sub(lk, b.build_iconst_i32(1)));
    b.build_br(bwd_hdr);

    // Advance outer segment: seg_end = seg_start
    b.position_at_end(seg_next);
    b.build_store(Type::i32(), seg_end_slot, 0, b.build_load(Type::i32(), seg_start_slot, 0));
    b.build_br(seg_hdr);

    b.position_at_end(rv_done);
    return true;
}

} // namespace brass::ad_detail
