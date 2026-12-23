#include "gpu_equiv_internal.hpp"
#include "gpu_equiv_rayquery.hpp"
#include "gpu_loop_invariant.hpp"
#include <brass/mir/block.hpp>
#include <brass/mir/instruction.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/target/gpu_intrinsics.hpp>
#include <algorithm>
#include <bit>
#include <cstring>
#include <unordered_map>

namespace brass::verify {

GpuExecTrace execute_gpu_mir(
    BVContext& ctx,
    const Function& fn,
    GpuSymEnv& env,
    const EquivOptions& opts) {
    GpuExecTrace trace;
    trace.completed = bv_true(ctx);
    trace.trapped = bv_false(ctx);
    trace.returned = bv_false(ctx);
    trace.domain_assumption = bv_true(ctx);
    trace.div_zero_safe = bv_true(ctx);

    if (fn.blocks().empty()) return trace;

    const auto& fn_blocks = fn.blocks();
    std::unordered_map<const BasicBlock*, size_t> bb_to_idx;
    for (size_t i = 0; i < fn_blocks.size(); ++i) {
        bb_to_idx[fn_blocks[i]] = i;
    }
    std::vector<std::vector<size_t>> cfg_succs(fn_blocks.size());
    for (size_t i = 0; i < fn_blocks.size(); ++i) {
        const Instruction* term = fn_blocks[i]->terminator();
        if (!term) continue;
        auto push_tgt = [&](const BasicBlock* b) {
            auto it = bb_to_idx.find(b);
            if (it != bb_to_idx.end()) cfg_succs[i].push_back(it->second);
        };
        if (term->opcode() == Opcode::br) push_tgt(term->branch_target().block);
        else if (term->opcode() == Opcode::br_if) {
            push_tgt(term->true_target().block);
            push_tgt(term->false_target().block);
        }
    }
    GpuCfgLoops cfg_loops = analyze_gpu_cfg_loops(cfg_succs);
    std::unordered_map<size_t, GpuActiveLoopCutset> active_cutsets;
    uint32_t cutset_seq = 0;
    std::unordered_map<uint64_t, uint32_t> desc_row_bytes;
    collect_mir_desc_buffer_row_bytes(fn, desc_row_bytes);
    GpuMirLocalCtx lctx;

    struct ActiveState {
        const BasicBlock* bb = nullptr;
        BVNodeId cond = 0;
        std::unordered_map<uint32_t, BVNodeId> vals;
        std::unordered_map<uint32_t, std::vector<BVNodeId>> composites;
        std::unordered_map<uint64_t, BVNodeId> local_slots;
        std::unordered_map<uint64_t, BVNodeId> rq_states;
    };
    std::vector<ActiveState> worklist;
    ActiveState init;
    init.bb = fn.entry_block();
    init.cond = bv_true(ctx);
    for (size_t i = 0; i < init.bb->param_count() && i < env.param_vars.size(); ++i) {
        if (init.bb->param(i)) {
            init.vals[init.bb->param(i)->id()] = env.param_vars[i];
        }
    }
    worklist.push_back(std::move(init));

    std::vector<uint32_t> total_visits(fn_blocks.size(), 0);
    std::vector<uint32_t> sym_visits(fn_blocks.size(), 0);
    std::vector<bool> is_loop_branch_block(fn_blocks.size(), false);
    for (size_t i = 0; i < fn_blocks.size(); ++i) {
        if (cfg_loops.by_header.count(i)) is_loop_branch_block[i] = true;
    }
    const uint32_t max_sym_visits = opts.loop_unroll_bound + 2u;
    const uint32_t max_const_visits = (opts.loop_unroll_bound >= 4u)
        ? std::max<uint32_t>(max_sym_visits, 264u)
        : std::max<uint32_t>(max_sym_visits, 16u);
    const uint32_t step_budget = std::max<uint32_t>(
        opts.max_paths * 32u,
        static_cast<uint32_t>(fn_blocks.size()) * (opts.loop_unroll_bound + 4u) * 8u);
    uint32_t total_steps = 0;
    uint32_t barrier_seq = 0;

    auto route_edge = [&](size_t from_idx, const BranchTarget& target, BVNodeId edge_cond,
                          const std::unordered_map<uint32_t, BVNodeId>& cur_vals,
                          const std::unordered_map<uint32_t, std::vector<BVNodeId>>& cur_comps,
                          const std::unordered_map<uint64_t, BVNodeId>& cur_lslots,
                          const std::unordered_map<uint64_t, BVNodeId>& cur_rqs) {
        if (bv_node(ctx, edge_cond).op == BVOp::Const && bv_node(ctx, edge_cond).imm == 0) return;
        if (!target.block) return;
        std::unordered_map<uint32_t, BVNodeId> next_vals = cur_vals;
        std::unordered_map<uint32_t, std::vector<BVNodeId>> next_comps = cur_comps;
        const auto& params = target.block->params();
        for (size_t i = 0; i < params.size() && i < target.args.size(); ++i) {
            if (params[i] && target.args[i]) {
                auto it = cur_vals.find(target.args[i]->id());
                if (it != cur_vals.end()) {
                    next_vals[params[i]->id()] = it->second;
                } else if (auto cit = cur_comps.find(target.args[i]->id()); cit != cur_comps.end()) {
                    next_comps[params[i]->id()] = cit->second;
                } else if (target.args[i]->is_instruction() && target.args[i]->defining_instruction()) {
                    const Instruction* d = target.args[i]->defining_instruction();
                    if (d->opcode() == Opcode::iconst_i32) {
                        next_vals[params[i]->id()] = bv_const(ctx, 32, static_cast<uint32_t>(d->imm_i32()));
                    } else if (d->opcode() == Opcode::iconst_i64) {
                        next_vals[params[i]->id()] = bv_const(ctx, 64, static_cast<uint64_t>(d->imm_i64()));
                    }
                }
            }
        }
        auto dit = bb_to_idx.find(target.block);
        if (dit != bb_to_idx.end() && !active_cutsets.empty()) {
            auto cit = active_cutsets.find(dit->second);
            if (cit != active_cutsets.end()) {
                auto niv = next_vals.find(static_cast<uint32_t>(cit->second.iv_key));
                BVNodeId next_iv = (niv != next_vals.end()) ? niv->second : bv_const(ctx, cit->second.iv_width, 0);
                if (record_backedge_loop_cutset(ctx, active_cutsets, from_idx, dit->second, edge_cond, next_iv, trace)) {
                    return;
                }
            }
        }
        for (auto& st : worklist) {
            if (st.bb == target.block) {
                BVNodeId merged_cond = gpu_merge_path_cond(ctx, st.cond, edge_cond);
                for (auto& [vid, vnode] : next_vals) {
                    auto it = st.vals.find(vid);
                    if (it == st.vals.end()) {
                        st.vals[vid] = vnode;
                    } else if (it->second != vnode && ctx.width(it->second) == ctx.width(vnode)) {
                        it->second = bv_ite(ctx, ctx.width(vnode), edge_cond, vnode, it->second);
                    }
                }
                for (auto& [cid, cvec] : next_comps) {
                    auto it = st.composites.find(cid);
                    if (it == st.composites.end() || it->second.size() != cvec.size()) {
                        st.composites[cid] = cvec;
                    } else {
                        for (size_t e = 0; e < cvec.size(); ++e) {
                            if (it->second[e] != cvec[e] && ctx.width(it->second[e]) == ctx.width(cvec[e])) {
                                it->second[e] = bv_ite(ctx, ctx.width(cvec[e]), edge_cond, cvec[e], it->second[e]);
                            }
                        }
                    }
                }
                merge_gpu_local_slots_sound(ctx, st.local_slots, cur_lslots, edge_cond, lctx.dirty_local_bases);
                for (const auto& [rid, rs] : cur_rqs) {
                    auto it = st.rq_states.find(rid);
                    if (it == st.rq_states.end()) st.rq_states[rid] = rs;
                    else if (it->second != rs) it->second = bv_ite(ctx, 64, edge_cond, rs, it->second);
                }
                st.cond = merged_cond;
                return;
            }
        }
        worklist.push_back({target.block, edge_cond, std::move(next_vals), std::move(next_comps), cur_lslots, cur_rqs});
    };

    while (!worklist.empty()) {
        if (++total_steps > step_budget) {
            trace.supported = false;
            trace.error_msg = "MIR GPU symbolic execution exceeded block step budget";
            return trace;
        }
        auto best_it = std::min_element(worklist.begin(), worklist.end(),
            [&](const ActiveState& a, const ActiveState& b) {
                size_t ia = bb_to_idx[a.bb], ib = bb_to_idx[b.bb];
                return cfg_loops.rpo_rank[ia] != cfg_loops.rpo_rank[ib]
                    ? cfg_loops.rpo_rank[ia] < cfg_loops.rpo_rank[ib] : ia < ib;
            });
        ActiveState cur = std::move(*best_it);
        worklist.erase(best_it);
        if (bv_node(ctx, cur.cond).op == BVOp::Const && bv_node(ctx, cur.cond).imm == 0) continue;

        const size_t cur_idx = bb_to_idx[cur.bb];
        for (auto ci = active_cutsets.begin(); ci != active_cutsets.end();) {
            bool alive = ci->second.loop->blocks.count(cur_idx) > 0;
            for (const auto& ws : worklist) {
                if (alive || ci->second.loop->blocks.count(bb_to_idx[ws.bb])) { alive = true; break; }
            }
            ci = alive ? std::next(ci) : active_cutsets.erase(ci);
        }
        if (env.inductive_loops && !active_cutsets.count(cur_idx)) {
            auto lit = cfg_loops.by_header.find(cur_idx);
            if (lit != cfg_loops.by_header.end() && lit->second.single_entry) {
                GpuActiveLoopCutset cutset;
                MirLoopFork fork;
                if (try_prepare_mir_loop_cutset(ctx, fn, env, trace, lit->second, bb_to_idx,
                                                cur.bb, cur.cond, cur.vals, cutset_seq, cutset, fork)) {
                    active_cutsets[cur_idx] = std::move(cutset);
                    route_edge(cur_idx, fork.body_target, fork.body_cond, fork.body_vals, cur.composites, cur.local_slots, cur.rq_states);
                    route_edge(cur_idx, fork.exit_target, fork.exit_cond, fork.exit_vals, cur.composites, cur.local_slots, cur.rq_states);
                    continue;
                }
            }
        }

        if (++total_visits[cur_idx] > max_const_visits ||
            sym_visits[cur_idx] >= max_sym_visits) {
            BVNodeId not_c = bv_un(ctx, BVOp::Not, 1, cur.cond);
            trace.completed = bv_bin(ctx, BVOp::And, 1, trace.completed, not_c);
            continue;
        }

        auto get_v = [&](const Value* v) -> BVNodeId {
            if (!v) return 0;
            auto it = cur.vals.find(v->id());
            if (it != cur.vals.end()) return it->second;
            if (v->is_instruction() && v->defining_instruction()) {
                const Instruction* d = v->defining_instruction();
                if (d->opcode() == Opcode::iconst_i32) {
                    return bv_const(ctx, 32, static_cast<uint32_t>(d->imm_i32()));
                }
                if (d->opcode() == Opcode::iconst_i64) {
                    return bv_const(ctx, 64, static_cast<uint64_t>(d->imm_i64()));
                }
                if (d->opcode() == Opcode::fconst_f64) {
                    if (d->type().kind() == TypeKind::F32) {
                        float f = static_cast<float>(d->imm_f64());
                        uint32_t bits = 0;
                        std::memcpy(&bits, &f, 4);
                        return bv_const(ctx, 32, bits);
                    }
                    double dv = d->imm_f64();
                    uint64_t bits = 0;
                    std::memcpy(&bits, &dv, 8);
                    return bv_const(ctx, 64, bits);
                }
            }
            uint32_t w = gpu_type_bv_width(v->type());
            return bv_const(ctx, w ? w : 32, 0);
        };

        auto as_cond1 = [&](const Value* v) -> BVNodeId {
            BVNodeId b = get_v(v);
            if (ctx.width(b) == 1) return b;
            const BVNode& bn = bv_node(ctx, b);
            if (bn.op == BVOp::ZExt && ctx.width(bn.a) == 1) return bn.a;
            if (bn.op == BVOp::Ite && ctx.width(bn.a) == 1 &&
                bv_node(ctx, bn.b).op == BVOp::Const && bv_node(ctx, bn.b).imm == 1 &&
                bv_node(ctx, bn.c).op == BVOp::Const && bv_node(ctx, bn.c).imm == 0) {
                return bn.a;
            }
            return bv_bin(ctx, BVOp::Ne, 1, b, bv_const(ctx, ctx.width(b), 0));
        };

        for (const Instruction* inst : *cur.bb) {
            if (gpu_term_budget_exceeded(ctx, opts)) {
                trace.supported = false;
                trace.error_msg = kGpuTermBudgetMsg;
                return trace;
            }
            Opcode op = inst->opcode();
            uint32_t rw = gpu_type_bv_width(inst->type());
            if (rw == 0) rw = 32;
            BVNodeId res = UINT32_MAX;

            switch (op) {
            case Opcode::iconst_i32:
                res = bv_const(ctx, 32, static_cast<uint32_t>(inst->imm_i32()));
                break;
            case Opcode::iconst_i64:
                res = bv_const(ctx, 64, static_cast<uint64_t>(inst->imm_i64()));
                break;
            case Opcode::fconst_f64:
                res = get_v(inst->result());
                break;
            case Opcode::add:
            case Opcode::sub:
            case Opcode::mul: {
                BVNodeId a = gpu_coerce_width(ctx, get_v(inst->operand(0)), rw);
                BVNodeId b = gpu_coerce_width(ctx, get_v(inst->operand(1)), rw);
                if (inst->type().is_float()) {
                    const char* fn_name = (op == Opcode::add) ? "fp_add" : (op == Opcode::sub) ? "fp_sub" : "fp_mul";
                    res = env.eval_uf(ctx, fn_name, {a, b}, rw, true);
                } else if (op == Opcode::add && rw == 64) {
                    res = gpu_add_addr64(ctx, a, b);
                } else if (op == Opcode::mul) {
                    res = gpu_mul_or_shl(ctx, rw, a, b);
                } else {
                    res = bv_bin(ctx, op == Opcode::add ? BVOp::Add : BVOp::Sub, rw, a, b);
                }
                break;
            }
            case Opcode::sdiv:
            case Opcode::udiv:
            case Opcode::smod:
            case Opcode::umod: {
                BVNodeId a = gpu_coerce_width(ctx, get_v(inst->operand(0)), rw);
                BVNodeId b = gpu_coerce_width(ctx, get_v(inst->operand(1)), rw);
                if (inst->type().is_float()) {
                    res = env.eval_uf(ctx, (op == Opcode::sdiv || op == Opcode::udiv) ? "fp_div" : "fp_rem", {a, b}, rw, true);
                } else {
                    BVNodeId b_nz = bv_bin(ctx, BVOp::Ne, 1, b, bv_const(ctx, rw, 0));
                    BVNodeId not_reach = bv_un(ctx, BVOp::Not, 1, cur.cond);
                    trace.div_zero_safe = bv_bin(
                        ctx, BVOp::And, 1, trace.div_zero_safe,
                        bv_bin(ctx, BVOp::Or, 1, not_reach, b_nz));
                    BVOp bv_op = (op == Opcode::sdiv) ? BVOp::SDiv
                               : (op == Opcode::udiv) ? BVOp::UDiv
                               : (op == Opcode::smod) ? BVOp::SRem : BVOp::URem;
                    if (!env.forbid_solver_rewrites && rw == 32 && (bv_op == BVOp::SDiv || bv_op == BVOp::SRem)) {
                        const BVNode& cb = bv_node(ctx, b);
                        if (cb.op == BVOp::Const) {
                            const uint32_t u_d = static_cast<uint32_t>(cb.imm & 0xFFFFFFFFULL);
                            const int32_t sd = static_cast<int32_t>(u_d);
                            if (sd > 1 && !std::has_single_bit(u_d)) {
                                BVNodeId neg_a = bv_bin(ctx, BVOp::Slt, 1, a, bv_const(ctx, 32, 0));
                                BVNodeId bad = bv_bin(ctx, BVOp::And, 1, cur.cond, neg_a);
                                if (solve_nonzero(ctx, bad, 500).status == SolveOutcome::Unsat) {
                                    bv_op = (bv_op == BVOp::SDiv) ? BVOp::UDiv : BVOp::URem;
                                }
                            }
                        }
                    }
                    res = bv_bin(ctx, bv_op, rw, a, b);
                }
                break;
            }
            case Opcode::fma_f32:
            case Opcode::fma_f64: {
                BVNodeId a = gpu_coerce_width(ctx, get_v(inst->operand(0)), rw);
                BVNodeId b = gpu_coerce_width(ctx, get_v(inst->operand(1)), rw);
                BVNodeId c = gpu_coerce_width(ctx, get_v(inst->operand(2)), rw);
                res = env.eval_uf(ctx, "fp_fma", {a, b, c}, rw, true);
                break;
            }
            case Opcode::neg: {
                BVNodeId a = gpu_coerce_width(ctx, get_v(inst->operand(0)), rw);
                if (inst->type().is_float()) {
                    res = bv_bin(ctx, BVOp::Xor, rw, a, bv_const(ctx, rw, 1ULL << (rw - 1)));
                } else {
                    res = bv_un(ctx, BVOp::Neg, rw, a);
                }
                break;
            }
            case Opcode::fabs_f32:
            case Opcode::fabs_f64: {
                BVNodeId a = gpu_coerce_width(ctx, get_v(inst->operand(0)), rw);
                res = bv_bin(ctx, BVOp::And, rw, a, bv_const(ctx, rw, ~(1ULL << (rw - 1))));
                break;
            }
            case Opcode::sqrt_f32:
            case Opcode::sqrt_f64:
                res = env.eval_uf(ctx, "gpu_sqrt", {gpu_coerce_width(ctx, get_v(inst->operand(0)), rw)}, rw, true);
                break;
            case Opcode::floor_f32:
            case Opcode::floor_f64:
                res = env.eval_uf(ctx, "gpu_floor", {gpu_coerce_width(ctx, get_v(inst->operand(0)), rw)}, rw, true);
                break;
            case Opcode::ceil_f32:
            case Opcode::ceil_f64:
                res = env.eval_uf(ctx, "gpu_ceil", {gpu_coerce_width(ctx, get_v(inst->operand(0)), rw)}, rw, true);
                break;
            case Opcode::round_f32:
            case Opcode::round_f64:
                res = env.eval_uf(ctx, "gpu_round", {gpu_coerce_width(ctx, get_v(inst->operand(0)), rw)}, rw, true);
                break;
            case Opcode::fmin_f32:
            case Opcode::fmin_f64:
                res = env.eval_uf(ctx, "gpu_fmin", {
                    gpu_coerce_width(ctx, get_v(inst->operand(0)), rw),
                    gpu_coerce_width(ctx, get_v(inst->operand(1)), rw)}, rw, true);
                break;
            case Opcode::fmax_f32:
            case Opcode::fmax_f64:
                res = env.eval_uf(ctx, "gpu_fmax", {
                    gpu_coerce_width(ctx, get_v(inst->operand(0)), rw),
                    gpu_coerce_width(ctx, get_v(inst->operand(1)), rw)}, rw, true);
                break;
            case Opcode::and_:
            case Opcode::or_:
            case Opcode::xor_: {
                BVNodeId a = gpu_coerce_width(ctx, get_v(inst->operand(0)), rw);
                BVNodeId b = gpu_coerce_width(ctx, get_v(inst->operand(1)), rw);
                BVOp bop = (op == Opcode::and_) ? BVOp::And : (op == Opcode::or_) ? BVOp::Or : BVOp::Xor;
                res = bv_bin(ctx, bop, rw, a, b);
                break;
            }
            case Opcode::not_:
                res = bv_un(ctx, BVOp::Not, rw, gpu_coerce_width(ctx, get_v(inst->operand(0)), rw));
                break;
            case Opcode::shl:
            case Opcode::lshr:
            case Opcode::ashr: {
                BVNodeId a = gpu_coerce_width(ctx, get_v(inst->operand(0)), rw);
                BVNodeId b = gpu_coerce_width(ctx, get_v(inst->operand(1)), rw);
                BVOp bop = (op == Opcode::shl) ? BVOp::Shl : (op == Opcode::lshr) ? BVOp::LShr : BVOp::AShr;
                res = bv_bin(ctx, bop, rw, a, b);
                break;
            }
            case Opcode::eq:
            case Opcode::ne:
            case Opcode::slt:
            case Opcode::sle:
            case Opcode::sgt:
            case Opcode::sge:
            case Opcode::ult:
            case Opcode::ule:
            case Opcode::ugt:
            case Opcode::uge: {
                uint32_t ow = gpu_type_bv_width(inst->operand(0)->type());
                if (ow == 0) ow = 32;
                BVNodeId a = gpu_coerce_width(ctx, get_v(inst->operand(0)), ow);
                BVNodeId b = gpu_coerce_width(ctx, get_v(inst->operand(1)), ow);
                BVNodeId cmp1 = 0;
                if (inst->operand(0)->type().is_float()) {
                    cmp1 = env.eval_uf(ctx, std::string("fp_cmp_") + std::string(opcode_name(op)), {a, b}, 1, false);
                } else {
                    BVOp cop = (op == Opcode::eq)  ? BVOp::Eq  : (op == Opcode::ne)  ? BVOp::Ne
                             : (op == Opcode::slt) ? BVOp::Slt : (op == Opcode::sle) ? BVOp::Sle
                             : (op == Opcode::sgt) ? BVOp::Sgt : (op == Opcode::sge) ? BVOp::Sge
                             : (op == Opcode::ult) ? BVOp::Ult : (op == Opcode::ule) ? BVOp::Ule
                             : (op == Opcode::ugt) ? BVOp::Ugt : BVOp::Uge;
                    cmp1 = bv_bin(ctx, cop, 1, a, b);
                }
                res = bv_ext(ctx, false, 32, cmp1);
                break;
            }
            case Opcode::select: {
                BVNodeId c1 = as_cond1(inst->operand(0));
                BVNodeId tv = gpu_coerce_width(ctx, get_v(inst->operand(1)), rw);
                BVNodeId fv = gpu_coerce_width(ctx, get_v(inst->operand(2)), rw);
                res = bv_ite(ctx, rw, c1, tv, fv);
                break;
            }
            case Opcode::sext_i64:
                res = gpu_coerce_width(ctx, get_v(inst->operand(0)), 64, true);
                break;
            case Opcode::zext_i64:
                res = gpu_coerce_width(ctx, get_v(inst->operand(0)), 64, false);
                break;
            case Opcode::trunc_i32:
                res = gpu_coerce_width(ctx, get_v(inst->operand(0)), 32, false);
                break;
            case Opcode::trunc_i8:
                res = gpu_coerce_width(ctx, get_v(inst->operand(0)), 8, false);
                break;
            case Opcode::bitcast_i32_f32:
            case Opcode::bitcast_f32_i32:
                res = gpu_coerce_width(ctx, get_v(inst->operand(0)), 32, false);
                break;
            case Opcode::bitcast_i64_f64:
            case Opcode::bitcast_f64_i64:
                res = gpu_coerce_width(ctx, get_v(inst->operand(0)), 64, false);
                break;
            case Opcode::sitofp_f32_i32:
            case Opcode::sitofp_f64_i32:
            case Opcode::sitofp_f32_i64:
            case Opcode::sitofp_f64_i64:
                res = env.eval_uf(ctx, "cvt_sitofp", {get_v(inst->operand(0))}, rw, true);
                break;
            case Opcode::fptosi_i32:
            case Opcode::fptosi_i32_f32:
            case Opcode::fptosi_i64:
            case Opcode::fptosi_i64_f32:
                res = env.eval_uf(ctx, "cvt_fptosi", {get_v(inst->operand(0))}, rw, false);
                break;
            case Opcode::fptrunc_f32_f64:
                res = env.eval_uf(ctx, "cvt_fptrunc", {get_v(inst->operand(0))}, 32, true);
                break;
            case Opcode::fpext_f64_f32:
                res = env.eval_uf(ctx, "cvt_fpext", {get_v(inst->operand(0))}, 64, true);
                break;
            case Opcode::fpext_f32_f16:
                res = env.eval_uf(ctx, "gpu_f16_to_f32", {gpu_coerce_width(ctx, get_v(inst->operand(0)), 32, false)}, 32, true);
                break;
            case Opcode::fptrunc_f16_f32:
                res = bv_extract(ctx, 15, 0,
                    env.eval_uf(ctx, "gpu_f32_to_f16", {gpu_coerce_width(ctx, get_v(inst->operand(0)), 32, false)}, 32, false));
                break;
            case Opcode::fpext_f32_bf16:
                res = bv_bin(ctx, BVOp::Shl, 32, gpu_coerce_width(ctx, get_v(inst->operand(0)), 32, false),
                             bv_const(ctx, 32, 16));
                break;
            case Opcode::fptrunc_bf16_f32: {
                BVNodeId u = gpu_coerce_width(ctx, get_v(inst->operand(0)), 32, false);
                BVNodeId hi = bv_bin(ctx, BVOp::LShr, 32, u, bv_const(ctx, 32, 16));
                BVNodeId lsb = bv_bin(ctx, BVOp::And, 32, hi, bv_const(ctx, 32, 1));
                BVNodeId biased = bv_bin(ctx, BVOp::Add, 32, u, bv_const(ctx, 32, 0x7FFFu));
                BVNodeId sum = bv_bin(ctx, BVOp::Add, 32, biased, lsb);
                BVNodeId rnd = bv_bin(ctx, BVOp::LShr, 32, sum, bv_const(ctx, 32, 16));
                BVNodeId exp_bits = bv_bin(ctx, BVOp::And, 32, u, bv_const(ctx, 32, 0x7F800000u));
                BVNodeId frac_bits = bv_bin(ctx, BVOp::And, 32, u, bv_const(ctx, 32, 0x007FFFFFu));
                BVNodeId is_inf_exp = bv_bin(ctx, BVOp::Eq, 1, exp_bits, bv_const(ctx, 32, 0x7F800000u));
                BVNodeId has_frac = bv_bin(ctx, BVOp::Ne, 1, frac_bits, bv_const(ctx, 32, 0));
                BVNodeId is_nan = bv_bin(ctx, BVOp::And, 1, is_inf_exp, has_frac);
                BVNodeId quiet = bv_bin(ctx, BVOp::Or, 32, hi, bv_const(ctx, 32, 0x40u));
                res = bv_extract(ctx, 15, 0, bv_ite(ctx, 32, is_nan, quiet, rnd));
                break;
            }
            case Opcode::alloca_: {
                const int32_t bsz = inst->imm_i32();
                if (bsz <= 0 || static_cast<uint64_t>(bsz) > kGpuSharedWindowHalf) {
                    trace.supported = false;
                    trace.error_msg = "Invalid alloca size in GPU MIR tracer";
                    return trace;
                }
                res = lctx.alloc_local(ctx, static_cast<uint32_t>(bsz));
                break;
            }
            case Opcode::load:
            case Opcode::load_indexed: {
                if (inst->type().is_vector()) {
                    trace.supported = false;
                    trace.error_msg = "Vector-typed load unsupported in GPU MIR tracer";
                    return trace;
                }
                BVNodeId base = gpu_coerce_width(ctx, get_v(inst->operand(0)), 64, false);
                BVNodeId extra_off = 0;
                if (op == Opcode::load_indexed) {
                    BVNodeId idx = gpu_coerce_width(ctx, get_v(inst->operand(1)), 64, true);
                    extra_off = (inst->scale() > 1)
                        ? gpu_mul_or_shl(ctx, 64, idx, bv_const(ctx, 64, inst->scale())) : idx;
                }
                if (inst->offset() != 0) {
                    BVNodeId c_off = bv_const(ctx, 64, static_cast<uint64_t>(inst->offset()));
                    extra_off = extra_off ? gpu_add_addr64(ctx, extra_off, c_off) : c_off;
                }
                uint32_t nbytes = rw / 8;
                if (!lctx.try_local_load(ctx, env, trace, cur.cond, base, extra_off, nbytes, inst, cur.local_slots, res)) {
                    BVNodeId addr = extra_off ? gpu_add_addr64(ctx, base, extra_off) : base;
                    record_global_access(ctx, trace, env, cur.cond, false, addr, nbytes, 0, inst);
                    res = env.read_mem(ctx, false, trace.global_stores, addr, nbytes);
                }
                break;
            }
            case Opcode::store:
            case Opcode::store_indexed: {
                BVNodeId base = gpu_coerce_width(ctx, get_v(inst->operand(0)), 64, false);
                const Value* val_op = (op == Opcode::store_indexed) ? inst->operand(2) : inst->operand(1);
                if (!val_op || val_op->type().is_vector()) {
                    trace.supported = false;
                    trace.error_msg = "Vector-typed store unsupported in GPU MIR tracer";
                    return trace;
                }
                BVNodeId extra_off = 0;
                if (op == Opcode::store_indexed) {
                    BVNodeId idx = gpu_coerce_width(ctx, get_v(inst->operand(1)), 64, true);
                    extra_off = (inst->scale() > 1)
                        ? gpu_mul_or_shl(ctx, 64, idx, bv_const(ctx, 64, inst->scale())) : idx;
                }
                if (inst->offset() != 0) {
                    BVNodeId c_off = bv_const(ctx, 64, static_cast<uint64_t>(inst->offset()));
                    extra_off = extra_off ? gpu_add_addr64(ctx, extra_off, c_off) : c_off;
                }
                uint32_t vw = gpu_type_bv_width(val_op->type());
                if (vw == 0) vw = 32;
                BVNodeId val = gpu_coerce_width(ctx, get_v(val_op), vw, false);
                uint32_t nbytes = vw / 8;
                if (!lctx.try_local_store(ctx, trace, cur.cond, base, extra_off, nbytes, val, inst, cur.local_slots)) {
                    BVNodeId addr = extra_off ? gpu_add_addr64(ctx, base, extra_off) : base;
                    record_global_access(ctx, trace, env, cur.cond, true, addr, nbytes, 0, inst);
                    trace.global_stores.push_back({cur.cond, addr, nbytes, val});
                }
                break;
            }
            case Opcode::call: {
                std::string_view sym = target::canonical_gpu_intrinsic(inst->symbol());
                if (sym == "ptx_tid_x") res = env.tid[0];
                else if (sym == "ptx_tid_y") res = env.tid[1];
                else if (sym == "ptx_tid_z") res = env.tid[2];
                else if (sym == "ptx_ntid_x") res = env.ntid[0];
                else if (sym == "ptx_ntid_y") res = env.ntid[1];
                else if (sym == "ptx_ntid_z") res = env.ntid[2];
                else if (sym == "ptx_ctaid_x") res = env.ctaid[0];
                else if (sym == "ptx_ctaid_y") res = env.ctaid[1];
                else if (sym == "ptx_ctaid_z") res = env.ctaid[2];
                else if (sym == "ptx_nctaid_x") res = env.nctaid[0];
                else if (sym == "ptx_nctaid_y") res = env.nctaid[1];
                else if (sym == "ptx_nctaid_z") res = env.nctaid[2];
                else if (sym == "ptx_laneid" || sym == "ptx_lane_id") res = env.laneid;
                else if (sym == "ptx_global_tid_x" || sym == "ptx_global_id_x") res = env.global_tid[0];
                else if (sym == "ptx_mul_hi_u32") {
                    BVNodeId a64 = bv_ext(ctx, false, 64, gpu_coerce_width(ctx, get_v(inst->operand(0)), 32));
                    BVNodeId b64 = bv_ext(ctx, false, 64, gpu_coerce_width(ctx, get_v(inst->operand(1)), 32));
                    res = bv_extract(ctx, 63, 32, bv_bin(ctx, BVOp::Mul, 64, a64, b64));
                } else if (sym == "ptx_mul_wide_u32" || sym == "ptx_mul_wide_s32") {
                    bool is_s = (sym == "ptx_mul_wide_s32");
                    BVNodeId a64 = bv_ext(ctx, is_s, 64, gpu_coerce_width(ctx, get_v(inst->operand(0)), 32));
                    BVNodeId b64 = bv_ext(ctx, is_s, 64, gpu_coerce_width(ctx, get_v(inst->operand(1)), 32));
                    res = gpu_mul_or_shl(ctx, 64, a64, b64);
                } else if (sym == "ptx_mad_lo_u32") {
                    BVNodeId a = gpu_coerce_width(ctx, get_v(inst->operand(0)), 32);
                    BVNodeId b = gpu_coerce_width(ctx, get_v(inst->operand(1)), 32);
                    BVNodeId c = gpu_coerce_width(ctx, get_v(inst->operand(2)), 32);
                    res = bv_bin(ctx, BVOp::Add, 32, gpu_mul_or_shl(ctx, 32, a, b), c);
                } else if (sym.starts_with("ptx_shared_alloc_")) {
                    uint32_t arr_idx = static_cast<uint32_t>(trace.shared_allocs.size());
                    uint32_t ebytes = (sym.ends_with("f64") || sym.ends_with("i64")) ? 8 : 4;
                    BVNodeId cnt_node = get_v(inst->operand(0));
                    // 0: the length is not a constant, so no access to it is proven.
                    uint32_t cnt = (bv_node(ctx, cnt_node).op == BVOp::Const)
                        ? static_cast<uint32_t>(bv_node(ctx, cnt_node).imm) : 0u;
                    uint64_t sym_base = kGpuSharedBase0 + static_cast<uint64_t>(arr_idx) * kGpuSharedStride;
                    trace.shared_allocs.push_back({arr_idx, cnt, ebytes, sym_base});
                    res = bv_const(ctx, 64, sym_base);
                } else if (sym.starts_with("ptx_shared_load_")) {
                    bool indexed = sym.ends_with("_indexed");
                    uint32_t ebytes = (sym.find("64") != std::string_view::npos) ? 8 : 4;
                    uint32_t shift = shift_for_elem_bytes(ebytes);
                    BVNodeId ptr = gpu_coerce_width(ctx, get_v(inst->operand(0)), 64);
                    uint32_t arr_idx = 0;
                    BVNodeId base_byte_off = 0, base_elem_idx = 0;
                    if (!resolve_shared_address(ctx, ptr, trace.shared_allocs, arr_idx, base_byte_off, base_elem_idx)) {
                        trace.supported = false;
                        trace.error_msg = "Unresolved shared memory pointer in GPU MIR load";
                        return trace;
                    }
                    BVNodeId byte_off = base_byte_off;
                    BVNodeId elem_idx = base_elem_idx;
                    if (inst->operand_count() > 1 && inst->operand(1)) {
                        BVNodeId ex = get_v(inst->operand(1));
                        BVNodeId ex_bytes = indexed
                            ? gpu_mul_or_shl(ctx, 64, gpu_coerce_width(ctx, ex, 64, false), bv_const(ctx, 64, ebytes))
                            : gpu_coerce_width(ctx, ex, 64, true);
                        byte_off = gpu_add_addr64(ctx, base_byte_off, ex_bytes);
                        BVNodeId ex_idx = indexed
                            ? gpu_coerce_width(ctx, ex, 32, false)
                            : extract_shared_elem_index_32(ctx, ex, shift);
                        elem_idx = (bv_node(ctx, base_elem_idx).op == BVOp::Const && bv_node(ctx, base_elem_idx).imm == 0)
                            ? ex_idx
                            : bv_bin(ctx, BVOp::Add, 32, base_elem_idx, ex_idx);
                    }
                    record_shared_access(ctx, trace, cur.cond, false, arr_idx, elem_idx, ebytes, byte_off, inst);
                    BVNodeId caddr = make_shared_canonical_addr(ctx, arr_idx, elem_idx, ebytes);
                    res = env.read_mem(ctx, true, trace.shared_stores, caddr, ebytes);
                } else if (sym.starts_with("ptx_shared_store_")) {
                    bool indexed = sym.ends_with("_indexed");
                    uint32_t ebytes = (sym.find("64") != std::string_view::npos) ? 8 : 4;
                    uint32_t shift = shift_for_elem_bytes(ebytes);
                    BVNodeId ptr = gpu_coerce_width(ctx, get_v(inst->operand(0)), 64);
                    const Value* val_op = indexed ? inst->operand(2) : inst->operand(1);
                    const Value* ex_op = indexed ? inst->operand(1) : (inst->operand_count() > 2 ? inst->operand(2) : nullptr);
                    uint32_t arr_idx = 0;
                    BVNodeId base_byte_off = 0, base_elem_idx = 0;
                    if (!resolve_shared_address(ctx, ptr, trace.shared_allocs, arr_idx, base_byte_off, base_elem_idx)) {
                        trace.supported = false;
                        trace.error_msg = "Unresolved shared memory pointer in GPU MIR store";
                        return trace;
                    }
                    BVNodeId byte_off = base_byte_off;
                    BVNodeId elem_idx = base_elem_idx;
                    if (ex_op) {
                        BVNodeId ex = get_v(ex_op);
                        BVNodeId ex_bytes = indexed
                            ? gpu_mul_or_shl(ctx, 64, gpu_coerce_width(ctx, ex, 64, false), bv_const(ctx, 64, ebytes))
                            : gpu_coerce_width(ctx, ex, 64, true);
                        byte_off = gpu_add_addr64(ctx, base_byte_off, ex_bytes);
                        BVNodeId ex_idx = indexed
                            ? gpu_coerce_width(ctx, ex, 32, false)
                            : extract_shared_elem_index_32(ctx, ex, shift);
                        elem_idx = (bv_node(ctx, base_elem_idx).op == BVOp::Const && bv_node(ctx, base_elem_idx).imm == 0)
                            ? ex_idx
                            : bv_bin(ctx, BVOp::Add, 32, base_elem_idx, ex_idx);
                    }
                    record_shared_access(ctx, trace, cur.cond, true, arr_idx, elem_idx, ebytes, byte_off, inst);
                    BVNodeId caddr = make_shared_canonical_addr(ctx, arr_idx, elem_idx, ebytes);
                    BVNodeId sval = gpu_coerce_width(ctx, get_v(val_op), ebytes * 8);
                    trace.shared_stores.push_back({cur.cond, caddr, ebytes, sval});
                } else if (sym == "bar.sync" || sym == "ptx_sync" || sym == "ptx_bar_sync" || sym == "ptx_bar_sync_count") {
                    BVNodeId bid = (inst->operand_count() > 0 && inst->operand(0))
                        ? gpu_coerce_width(ctx, get_v(inst->operand(0)), 32)
                        : bv_const(ctx, 32, 0);
                    trace.barriers.push_back({cur.cond, bid, false, barrier_seq++});
                } else if (sym.starts_with("ptx_shfl_") || sym == "shfl_down_sync_f32") {
                    bool has_mask = (sym == "ptx_shfl_down_sync_f32" || sym == "shfl_down_sync_f32");
                    BVNodeId v32 = get_v(inst->operand(has_mask ? 1 : 0));
                    BVNodeId d32 = get_v(inst->operand(has_mask ? 2 : 1));
                    uint32_t mode = (sym.find("_up_") != std::string_view::npos) ? 1
                                  : (sym.find("_bfly_") != std::string_view::npos || sym.find("_xor_") != std::string_view::npos) ? 2
                                  : (sym.find("_idx_") != std::string_view::npos) ? 3 : 0;
                    trace.barriers.push_back({cur.cond, bv_const(ctx, 32, mode), true, barrier_seq++});
                    res = env.eval_shuffle_mode(ctx, mode, v32, d32);
                } else if (sym.starts_with("ptx_load_u") || sym.starts_with("ptx_load_s")) {
                    bool is_s = sym.starts_with("ptx_load_s");
                    uint32_t nb = sym.ends_with("16") ? 2 : 1;
                    BVNodeId addr = gpu_coerce_width(ctx, get_v(inst->operand(0)), 64);
                    if (inst->operand_count() > 1 && inst->operand(1)) {
                        addr = gpu_add_addr64(ctx, addr, gpu_coerce_width(ctx, get_v(inst->operand(1)), 64, true));
                    }
                    record_global_access(ctx, trace, env, cur.cond, false, addr, nb, 0, inst);
                    BVNodeId raw = env.read_mem(ctx, false, trace.global_stores, addr, nb);
                    res = bv_ext(ctx, is_s, 32, raw);
                } else if (sym == "ptx_store_u8" || sym == "ptx_store_u16") {
                    uint32_t nb = sym.ends_with("16") ? 2 : 1;
                    BVNodeId addr = gpu_coerce_width(ctx, get_v(inst->operand(0)), 64);
                    if (inst->operand_count() > 2 && inst->operand(2)) {
                        addr = gpu_add_addr64(ctx, addr, gpu_coerce_width(ctx, get_v(inst->operand(2)), 64, true));
                    }
                    BVNodeId val = gpu_coerce_width(ctx, get_v(inst->operand(1)), nb * 8);
                    record_global_access(ctx, trace, env, cur.cond, true, addr, nb, 0, inst);
                    trace.global_stores.push_back({cur.cond, addr, nb, val});
                } else if (sym.starts_with("ptx_atom_")) {
                    const bool is_sh = sym.find("_shared_") != std::string_view::npos;
                    const bool is_cas = sym.find("_cas_") != std::string_view::npos;
                    if (inst->operand_count() < (is_cas ? 3u : 2u)) {
                        trace.supported = false;
                        trace.error_msg = "Malformed ptx_atom_* operand count in GPU MIR tracer";
                        return trace;
                    }
                    BVNodeId ptr = gpu_coerce_width(ctx, get_v(inst->operand(0)), 64);
                    // Note: MIR ptx_atom_*_cas_* operand order is (ptr, cmp, val).
                    BVNodeId cmp = is_cas ? gpu_coerce_width(ctx, get_v(inst->operand(1)), rw) : 0;
                    BVNodeId arg = gpu_coerce_width(ctx, get_v(inst->operand(is_cas ? 2 : 1)), rw);
                    const uint32_t nb = rw / 8u;
                    BVNodeId caddr = ptr;
                    if (is_sh) {
                        uint32_t arr_idx = 0;
                        BVNodeId boff = 0, eidx = 0;
                        if (!resolve_shared_address(ctx, ptr, trace.shared_allocs, arr_idx, boff, eidx)) {
                            trace.supported = false;
                            trace.error_msg = "Unresolved shared memory pointer in GPU MIR atomic";
                            return trace;
                        }
                        record_shared_access(ctx, trace, cur.cond, false, arr_idx, eidx, nb, boff, inst);
                        record_shared_access(ctx, trace, cur.cond, true, arr_idx, eidx, nb, boff, inst);
                        caddr = make_shared_canonical_addr(ctx, arr_idx, eidx, nb);
                    } else {
                        record_global_access(ctx, trace, env, cur.cond, false, caddr, nb, 0, inst);
                        record_global_access(ctx, trace, env, cur.cond, true, caddr, nb, 0, inst);
                    }
                    auto& st_vec = is_sh ? trace.shared_stores : trace.global_stores;
                    BVNodeId old_v = env.read_mem(ctx, is_sh, st_vec, caddr, nb);
                    BVNodeId new_v = arg;
                    uint32_t op_tag = 0;
                    const bool is_u = sym.ends_with("u32") || sym.ends_with("u64");
                    if (sym.find("_add_") != std::string_view::npos) {
                        if (sym.ends_with("f32")) {
                            op_tag = 11u;
                            new_v = env.eval_uf(ctx, "fp_add", {old_v, arg}, rw, true);
                        } else if (sym.ends_with("i32") || sym.ends_with("u32") ||
                                   sym.ends_with("i64") || sym.ends_with("u64")) {
                            op_tag = 1u;
                            new_v = bv_bin(ctx, BVOp::Add, rw, old_v, arg);
                        } else {
                            trace.supported = false;
                            trace.error_msg = "Unsupported ptx_atom_*_add_* suffix in GPU MIR tracer: " + std::string(sym);
                            return trace;
                        }
                    } else if (sym.find("_min_") != std::string_view::npos) {
                        op_tag = is_u ? 3u : 2u;
                        BVOp cop = is_u ? BVOp::Ult : BVOp::Slt;
                        new_v = bv_ite(ctx, rw, bv_bin(ctx, cop, 1, old_v, arg), old_v, arg);
                    } else if (sym.find("_max_") != std::string_view::npos) {
                        op_tag = is_u ? 5u : 4u;
                        BVOp cop = is_u ? BVOp::Ugt : BVOp::Sgt;
                        new_v = bv_ite(ctx, rw, bv_bin(ctx, cop, 1, old_v, arg), old_v, arg);
                    } else if (sym.find("_exch_") != std::string_view::npos) {
                        op_tag = 6u;
                        new_v = arg;
                    } else if (sym.find("_and_") != std::string_view::npos) {
                        op_tag = 7u;
                        new_v = bv_bin(ctx, BVOp::And, rw, old_v, arg);
                    } else if (sym.find("_or_") != std::string_view::npos) {
                        op_tag = 8u;
                        new_v = bv_bin(ctx, BVOp::Or, rw, old_v, arg);
                    } else if (sym.find("_xor_") != std::string_view::npos) {
                        op_tag = 9u;
                        new_v = bv_bin(ctx, BVOp::Xor, rw, old_v, arg);
                    } else if (is_cas) {
                        op_tag = 10u;
                        new_v = bv_ite(ctx, rw, bv_bin(ctx, BVOp::Eq, 1, old_v, cmp), arg, old_v);
                    } else {
                        trace.supported = false;
                        trace.error_msg = "Unsupported ptx_atom_* intrinsic in GPU MIR tracer: " + std::string(sym);
                        return trace;
                    }
                    st_vec.push_back({cur.cond, caddr, nb, new_v});
                    if (is_sh && env.record_shared_atomics) {
                        constexpr uint32_t kScopeWorkgroup = 2u;
                        trace.atomics.push_back({cur.cond, caddr, nb, op_tag, kScopeWorkgroup, 0ULL, arg, cmp});
                    }
                    res = old_v;
                } else if (sym == "ptx_rcp" || sym == "ptx_rcp_approx") {
                    res = env.eval_uf(ctx, "fp_div", {bv_const(ctx, 32, 0x3F800000u), gpu_coerce_width(ctx, get_v(inst->operand(0)), 32)}, 32, true);
                } else if (sym == "ptx_div_approx") {
                    res = env.eval_uf(ctx, "fp_div", {gpu_coerce_width(ctx, get_v(inst->operand(0)), 32), gpu_coerce_width(ctx, get_v(inst->operand(1)), 32)}, 32, true);
                } else if (sym == "rsqrtf" || sym == "rsqrt" || sym == "ptx_rsqrt") {
                    res = env.eval_uf(ctx, "gpu_rsqrt", {gpu_coerce_width(ctx, get_v(inst->operand(0)), rw)}, rw, true);
                } else if (sym == "sqrtf" || sym == "sqrt" || sym == "ptx_sqrt" || sym == "ptx_sqrt_rn") {
                    res = env.eval_uf(ctx, "gpu_sqrt", {gpu_coerce_width(ctx, get_v(inst->operand(0)), rw)}, rw, true);
                } else if (sym == "sinf" || sym == "sin" || sym == "ptx_sin") {
                    res = env.eval_uf(ctx, "gpu_sin", {gpu_coerce_width(ctx, get_v(inst->operand(0)), rw)}, rw, true);
                } else if (sym == "cosf" || sym == "cos" || sym == "ptx_cos") {
                    res = env.eval_uf(ctx, "gpu_cos", {gpu_coerce_width(ctx, get_v(inst->operand(0)), rw)}, rw, true);
                } else if (sym == "ex2f" || sym == "ex2" || sym == "ptx_ex2") {
                    res = env.eval_uf(ctx, "gpu_ex2", {gpu_coerce_width(ctx, get_v(inst->operand(0)), rw)}, rw, true);
                } else if (sym == "lg2f" || sym == "ptx_lg2") {
                    res = env.eval_uf(ctx, "gpu_lg2", {gpu_coerce_width(ctx, get_v(inst->operand(0)), rw)}, rw, true);
                } else if (sym == "expf" || sym == "exp" || sym == "ptx_exp") {
                    res = env.eval_uf(ctx, "gpu_exp", {gpu_coerce_width(ctx, get_v(inst->operand(0)), rw)}, rw, true);
                } else if (sym == "logf" || sym == "log" || sym == "ptx_log") {
                    res = env.eval_uf(ctx, "gpu_log", {gpu_coerce_width(ctx, get_v(inst->operand(0)), rw)}, rw, true);
                } else if (sym == "fabsf" || sym == "fabs" || sym == "ptx_fabs") {
                    BVNodeId a = gpu_coerce_width(ctx, get_v(inst->operand(0)), rw);
                    res = bv_bin(ctx, BVOp::And, rw, a, bv_const(ctx, rw, ~(1ULL << (rw - 1))));
                } else if (sym == "fminf" || sym == "fmin" || sym == "ptx_fmin") {
                    res = env.eval_uf(ctx, "gpu_fmin", {gpu_coerce_width(ctx, get_v(inst->operand(0)), rw), gpu_coerce_width(ctx, get_v(inst->operand(1)), rw)}, rw, true);
                } else if (sym == "fmaxf" || sym == "fmax" || sym == "ptx_fmax") {
                    res = env.eval_uf(ctx, "gpu_fmax", {gpu_coerce_width(ctx, get_v(inst->operand(0)), rw), gpu_coerce_width(ctx, get_v(inst->operand(1)), rw)}, rw, true);
                } else if (sym == "i32_to_f32" || sym == "ptx_i32_to_f32" || sym == "ptx_i64_to_f32") {
                    res = env.eval_uf(ctx, "cvt_sitofp", {get_v(inst->operand(0))}, 32, true);
                } else if (sym == "ptx_u32_to_f32" || sym == "ptx_u64_to_f32") {
                    res = env.eval_uf(ctx, "cvt_uitofp", {get_v(inst->operand(0))}, 32, true);
                } else if (sym == "ptx_f32_to_i32") {
                    res = env.eval_uf(ctx, "cvt_fptosi", {get_v(inst->operand(0))}, 32, false);
                } else if (sym == "ptx_f32_to_u32") {
                    res = env.eval_uf(ctx, "cvt_fptoui", {get_v(inst->operand(0))}, 32, false);
                } else if (sym == "ptx_f32_to_f64") {
                    res = env.eval_uf(ctx, "cvt_fpext", {get_v(inst->operand(0))}, 64, true);
                } else if (sym == "ptx_f64_to_f32") {
                    res = env.eval_uf(ctx, "cvt_fptrunc", {get_v(inst->operand(0))}, 32, true);
                } else if (sym == "ptx_f16_to_f32") {
                    res = env.eval_uf(ctx, "gpu_f16_to_f32", {gpu_coerce_width(ctx, get_v(inst->operand(0)), 32)}, 32, true);
                } else if (sym == "ptx_f32_to_f16") {
                    res = env.eval_uf(ctx, "gpu_f32_to_f16", {gpu_coerce_width(ctx, get_v(inst->operand(0)), 32)}, 32, false);
                } else if (sym == "ptx_f32_to_bf16") {
                    BVNodeId u = gpu_coerce_width(ctx, get_v(inst->operand(0)), 32);
                    BVNodeId hi = bv_bin(ctx, BVOp::LShr, 32, u, bv_const(ctx, 32, 16));
                    BVNodeId lsb = bv_bin(ctx, BVOp::And, 32, hi, bv_const(ctx, 32, 1));
                    BVNodeId biased = bv_bin(ctx, BVOp::Add, 32, u, bv_const(ctx, 32, 0x7FFFu));
                    BVNodeId sum = bv_bin(ctx, BVOp::Add, 32, biased, lsb);
                    BVNodeId rnd = bv_bin(ctx, BVOp::LShr, 32, sum, bv_const(ctx, 32, 16));
                    BVNodeId exp_bits = bv_bin(ctx, BVOp::And, 32, u, bv_const(ctx, 32, 0x7F800000u));
                    BVNodeId frac_bits = bv_bin(ctx, BVOp::And, 32, u, bv_const(ctx, 32, 0x007FFFFFu));
                    BVNodeId is_inf_exp = bv_bin(ctx, BVOp::Eq, 1, exp_bits, bv_const(ctx, 32, 0x7F800000u));
                    BVNodeId has_frac = bv_bin(ctx, BVOp::Ne, 1, frac_bits, bv_const(ctx, 32, 0));
                    BVNodeId is_nan = bv_bin(ctx, BVOp::And, 1, is_inf_exp, has_frac);
                    BVNodeId quiet = bv_bin(ctx, BVOp::Or, 32, hi, bv_const(ctx, 32, 0x40u));
                    res = bv_ite(ctx, 32, is_nan, quiet, rnd);
                } else if (sym == "ptx_bf16_to_f32") {
                    res = bv_bin(ctx, BVOp::Shl, 32, gpu_coerce_width(ctx, get_v(inst->operand(0)), 32),
                                 bv_const(ctx, 32, 16));
                } else if (sym == "clampf" || sym == "ptx_clamp") {
                    res = env.eval_uf(ctx, "gpu_clamp", {
                        gpu_coerce_width(ctx, get_v(inst->operand(0)), rw),
                        gpu_coerce_width(ctx, get_v(inst->operand(1)), rw),
                        gpu_coerce_width(ctx, get_v(inst->operand(2)), rw)}, rw, true);
                } else if (sym == "mixf" || sym == "ptx_mix") {
                    res = env.eval_uf(ctx, "gpu_mix", {
                        gpu_coerce_width(ctx, get_v(inst->operand(0)), rw),
                        gpu_coerce_width(ctx, get_v(inst->operand(1)), rw),
                        gpu_coerce_width(ctx, get_v(inst->operand(2)), rw)}, rw, true);
                } else if (sym == "smoothstepf" || sym == "ptx_smoothstep") {
                    res = env.eval_uf(ctx, "gpu_smoothstep", {
                        gpu_coerce_width(ctx, get_v(inst->operand(0)), rw),
                        gpu_coerce_width(ctx, get_v(inst->operand(1)), rw),
                        gpu_coerce_width(ctx, get_v(inst->operand(2)), rw)}, rw, true);
                } else if (sym == "stepf" || sym == "ptx_step") {
                    res = env.eval_uf(ctx, "gpu_step", {
                        gpu_coerce_width(ctx, get_v(inst->operand(0)), rw),
                        gpu_coerce_width(ctx, get_v(inst->operand(1)), rw)}, rw, true);
                } else if (sym == "fractf" || sym == "ptx_fract") {
                    res = env.eval_uf(ctx, "gpu_fract", {gpu_coerce_width(ctx, get_v(inst->operand(0)), rw)}, rw, true);
                } else if (sym == "signf" || sym == "ptx_sign") {
                    res = env.eval_uf(ctx, "gpu_sign", {gpu_coerce_width(ctx, get_v(inst->operand(0)), rw)}, rw, true);
                } else if (sym == "tanhf" || sym == "ptx_tanh") {
                    res = env.eval_uf(ctx, "gpu_tanh", {gpu_coerce_width(ctx, get_v(inst->operand(0)), rw)}, rw, true);
                } else if (sym == "spirv_vertex_index") {
                    res = env.eval_uf(ctx, "spirv_vertex_index", {}, 32, false);
                } else if (sym == "spirv_instance_index") {
                    res = env.eval_uf(ctx, "spirv_instance_index", {}, 32, false);
                } else if (sym == "spirv_frag_coord_x" || sym == "spirv_frag_coord_y" ||
                           sym == "spirv_frag_coord_z" || sym == "spirv_frag_coord_w") {
                    uint32_t c = sym.ends_with("_x") ? 0u : sym.ends_with("_y") ? 1u : sym.ends_with("_z") ? 2u : 3u;
                    res = env.eval_uf(ctx, "spirv_frag_coord", {bv_const(ctx, 32, c)}, 32, true);
                } else if (sym == "spirv_stage_in") {
                    res = env.eval_uf(ctx, "spirv_stage_in", {
                        gpu_coerce_width(ctx, get_v(inst->operand(0)), 32),
                        gpu_coerce_width(ctx, get_v(inst->operand(2)), 32)}, 32, inst->type().is_float());
                } else if (sym == "spirv_set_vertex_position" && inst->operand_count() == 4) {
                    for (uint32_t c = 0; c < 4; ++c) {
                        BVNodeId cv = gpu_coerce_width(ctx, get_v(inst->operand(c)), 32);
                        trace.global_stores.push_back({cur.cond, bv_const(ctx, 64, 0x6000000000000000ULL + c * 4), 4, cv});
                    }
                } else if (sym == "spirv_stage_out" && inst->operand_count() >= 3) {
                    BVNodeId loc_n = get_v(inst->operand(0));
                    uint64_t loc = (bv_node(ctx, loc_n).op == BVOp::Const) ? bv_node(ctx, loc_n).imm : 0;
                    for (uint32_t c = 0; c + 2 < inst->operand_count(); ++c) {
                        BVNodeId cv = gpu_coerce_width(ctx, get_v(inst->operand(2 + c)), 32);
                        trace.global_stores.push_back({cur.cond, bv_const(ctx, 64, 0x6000000000001000ULL + loc * 16 + c * 4), 4, cv});
                    }
                } else if (handle_mir_extra_math_call(ctx, env, inst, sym, rw, get_v, res)) {
                } else if (handle_mir_ray_query_call(
                               ctx, env, trace, lctx, inst, sym, cur.cond,
                               cur.rq_states, cur.composites, get_v, res)) {
                    if (!trace.supported) return trace;
                } else if (handle_mir_desc_and_image_call(
                               ctx, env, trace, inst, sym, cur.cond, desc_row_bytes,
                               cur.composites, get_v, res)) {
                    if (!trace.supported) return trace;
                } else {
                    std::vector<BVNodeId> args;
                    for (size_t i = 0; i < inst->operand_count(); ++i) args.push_back(get_v(inst->operand(i)));
                    if (!inst->type().is_void()) res = env.eval_uf(ctx, sym, args, rw, inst->type().is_float());
                }
                break;
            }
            case Opcode::vbroadcast: {
                if (inst->result() && inst->operand_count() >= 1 && inst->type().is_vector()) {
                    const uint32_t lanes = std::max(1u, inst->type().vector_lanes());
                    const uint32_t ew = gpu_type_bv_width(inst->type().element_type());
                    BVNodeId sv = gpu_coerce_width(ctx, get_v(inst->operand(0)), ew ? ew : 32u);
                    cur.composites[inst->result()->id()] = std::vector<BVNodeId>(lanes, sv);
                } else {
                    trace.supported = false;
                    trace.error_msg = "Malformed vbroadcast in GPU tracer";
                    return trace;
                }
                break;
            }
            case Opcode::vinsert_lane: {
                if (inst->result() && inst->operand_count() >= 2) {
                    const Value* vec_op = inst->operand(0);
                    auto vit = vec_op ? cur.composites.find(vec_op->id()) : cur.composites.end();
                    const uint32_t lane = inst->lane();
                    if (vit == cur.composites.end() || lane >= vit->second.size()) {
                        trace.supported = false;
                        trace.error_msg = "vinsert_lane operand missing composite vector or out-of-range lane in GPU tracer";
                        return trace;
                    }
                    std::vector<BVNodeId> elems = vit->second;
                    const uint32_t ew = inst->type().is_vector() ? gpu_type_bv_width(inst->type().element_type()) : 32u;
                    elems[lane] = gpu_coerce_width(ctx, get_v(inst->operand(1)), ew ? ew : 32u);
                    cur.composites[inst->result()->id()] = std::move(elems);
                } else {
                    trace.supported = false;
                    trace.error_msg = "Malformed vinsert_lane in GPU tracer";
                    return trace;
                }
                break;
            }
            case Opcode::vextract_lane: {
                if (inst->operand_count() >= 1) {
                    const Value* vec_op = inst->operand(0);
                    const uint32_t lane = inst->lane();
                    auto vit = vec_op ? cur.composites.find(vec_op->id()) : cur.composites.end();
                    if (vit != cur.composites.end() && lane < vit->second.size()) {
                        res = gpu_coerce_width(ctx, vit->second[lane], rw, false);
                    } else {
                        trace.supported = false;
                        trace.error_msg = "vextract_lane operand missing composite vector in GPU tracer";
                        return trace;
                    }
                } else {
                    trace.supported = false;
                    trace.error_msg = "Malformed vextract_lane in GPU tracer";
                    return trace;
                }
                break;
            }
            case Opcode::br:
                route_edge(cur_idx, inst->branch_target(), cur.cond, cur.vals, cur.composites, cur.local_slots, cur.rq_states);
                break;
            case Opcode::br_if: {
                BVNodeId c1 = as_cond1(inst->operand(0));
                BVNodeId t_cond = bv_bin(ctx, BVOp::And, 1, cur.cond, c1);
                BVNodeId f_cond = bv_bin(ctx, BVOp::And, 1, cur.cond, bv_un(ctx, BVOp::Not, 1, c1));
                const bool t_zero = (bv_node(ctx, t_cond).op == BVOp::Const && bv_node(ctx, t_cond).imm == 0);
                const bool f_zero = (bv_node(ctx, f_cond).op == BVOp::Const && bv_node(ctx, f_cond).imm == 0);
                if (!t_zero && !f_zero && is_loop_branch_block[cur_idx]) {
                    ++sym_visits[cur_idx];
                }
                route_edge(cur_idx, inst->true_target(), t_cond, cur.vals, cur.composites, cur.local_slots, cur.rq_states);
                route_edge(cur_idx, inst->false_target(), f_cond, cur.vals, cur.composites, cur.local_slots, cur.rq_states);
                break;
            }
            case Opcode::ret:
                trace.returned = bv_bin(ctx, BVOp::Or, 1, trace.returned, cur.cond);
                break;
            case Opcode::unreachable:
                trace.trapped = bv_bin(ctx, BVOp::Or, 1, trace.trapped, cur.cond);
                break;
            case Opcode::keep_alive:
            case Opcode::safepoint:
            case Opcode::resume_point:
                break;
            default:
                trace.supported = false;
                trace.error_msg = "Unsupported MIR opcode in GPU tracer: " + std::string(opcode_name(op));
                return trace;
            }
            if (inst->result() && res != UINT32_MAX) {
                cur.vals[inst->result()->id()] = res;
            }
        }
    }
    return trace;
}

} // namespace brass::verify
