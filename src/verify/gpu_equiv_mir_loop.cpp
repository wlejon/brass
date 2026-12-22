#include "gpu_loop_invariant.hpp"
#include <brass/mir/block.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/target/gpu_intrinsics.hpp>
#include <algorithm>
#include <string>

namespace brass::verify {

namespace {

bool is_mir_pure_hdr_op(Opcode op) noexcept {
    switch (op) {
    case Opcode::iconst_i32:
    case Opcode::iconst_i64:
    case Opcode::add:
    case Opcode::sub:
    case Opcode::mul:
    case Opcode::neg:
    case Opcode::and_:
    case Opcode::or_:
    case Opcode::xor_:
    case Opcode::not_:
    case Opcode::shl:
    case Opcode::lshr:
    case Opcode::ashr:
    case Opcode::eq:
    case Opcode::ne:
    case Opcode::slt:
    case Opcode::sle:
    case Opcode::sgt:
    case Opcode::sge:
    case Opcode::ult:
    case Opcode::ule:
    case Opcode::ugt:
    case Opcode::uge:
    case Opcode::select:
    case Opcode::sext_i64:
    case Opcode::zext_i64:
    case Opcode::trunc_i32:
    case Opcode::trunc_i8:
    case Opcode::br_if:
        return true;
    default:
        return false;
    }
}

bool is_mir_float_value_type(Type t, uint32_t& ew, uint32_t& lanes) noexcept {
    if (t.is_float()) {
        ew = gpu_type_bv_width(t);
        lanes = 1;
        return ew != 0;
    }
    if (t.is_vector()) {
        Type et = t.element_type();
        if (et.is_float()) {
            ew = gpu_type_bv_width(et);
            lanes = std::max<uint32_t>(1u, static_cast<uint32_t>(t.vector_lanes()));
            return ew != 0;
        }
    }
    return false;
}

bool eval_mir_pure_hdr_block(
    BVContext& ctx,
    const BasicBlock& bb,
    std::unordered_map<uint32_t, BVNodeId>& vals,
    BVNodeId& out_cond1) {
    auto get_v = [&](const Value* v) -> BVNodeId {
        if (!v) return bv_const(ctx, 32, 0);
        auto it = vals.find(v->id());
        if (it != vals.end()) return it->second;
        if (v->is_instruction() && v->defining_instruction()) {
            const Instruction* d = v->defining_instruction();
            if (d->opcode() == Opcode::iconst_i32) return bv_const(ctx, 32, static_cast<uint32_t>(d->imm_i32()));
            if (d->opcode() == Opcode::iconst_i64) return bv_const(ctx, 64, static_cast<uint64_t>(d->imm_i64()));
        }
        uint32_t w = gpu_type_bv_width(v->type());
        return bv_const(ctx, w ? w : 32, 0);
    };
    auto as_c1 = [&](const Value* v) -> BVNodeId {
        BVNodeId b = get_v(v);
        return (ctx.width(b) == 1) ? b : bv_bin(ctx, BVOp::Ne, 1, b, bv_const(ctx, ctx.width(b), 0));
    };

    for (const Instruction* inst : bb) {
        Opcode op = inst->opcode();
        if (op == Opcode::br_if) {
            out_cond1 = as_c1(inst->operand(0));
            return true;
        }
        if (inst->type().is_float() || inst->type().is_vector()) return false;
        uint32_t rw = gpu_type_bv_width(inst->type());
        if (rw == 0) rw = 32;
        BVNodeId res = UINT32_MAX;
        switch (op) {
        case Opcode::iconst_i32: res = bv_const(ctx, 32, static_cast<uint32_t>(inst->imm_i32())); break;
        case Opcode::iconst_i64: res = bv_const(ctx, 64, static_cast<uint64_t>(inst->imm_i64())); break;
        case Opcode::add:
        case Opcode::sub:
        case Opcode::mul: {
            BVNodeId a = gpu_coerce_width(ctx, get_v(inst->operand(0)), rw);
            BVNodeId b = gpu_coerce_width(ctx, get_v(inst->operand(1)), rw);
            res = (op == Opcode::add && rw == 64) ? gpu_add_addr64(ctx, a, b)
                : (op == Opcode::mul) ? gpu_mul_or_shl(ctx, rw, a, b)
                : bv_bin(ctx, op == Opcode::add ? BVOp::Add : BVOp::Sub, rw, a, b);
            break;
        }
        case Opcode::neg: res = bv_un(ctx, BVOp::Neg, rw, gpu_coerce_width(ctx, get_v(inst->operand(0)), rw)); break;
        case Opcode::and_:
        case Opcode::or_:
        case Opcode::xor_: {
            BVOp bop = (op == Opcode::and_) ? BVOp::And : (op == Opcode::or_) ? BVOp::Or : BVOp::Xor;
            res = bv_bin(ctx, bop, rw, gpu_coerce_width(ctx, get_v(inst->operand(0)), rw),
                         gpu_coerce_width(ctx, get_v(inst->operand(1)), rw));
            break;
        }
        case Opcode::not_: res = bv_un(ctx, BVOp::Not, rw, gpu_coerce_width(ctx, get_v(inst->operand(0)), rw)); break;
        case Opcode::shl:
        case Opcode::lshr:
        case Opcode::ashr: {
            BVOp bop = (op == Opcode::shl) ? BVOp::Shl : (op == Opcode::lshr) ? BVOp::LShr : BVOp::AShr;
            res = bv_bin(ctx, bop, rw, gpu_coerce_width(ctx, get_v(inst->operand(0)), rw),
                         gpu_coerce_width(ctx, get_v(inst->operand(1)), rw));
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
            if (inst->operand(0)->type().is_float()) return false;
            uint32_t ow = gpu_type_bv_width(inst->operand(0)->type());
            if (ow == 0) ow = 32;
            BVOp cop = (op == Opcode::eq)  ? BVOp::Eq  : (op == Opcode::ne)  ? BVOp::Ne
                     : (op == Opcode::slt) ? BVOp::Slt : (op == Opcode::sle) ? BVOp::Sle
                     : (op == Opcode::sgt) ? BVOp::Sgt : (op == Opcode::sge) ? BVOp::Sge
                     : (op == Opcode::ult) ? BVOp::Ult : (op == Opcode::ule) ? BVOp::Ule
                     : (op == Opcode::ugt) ? BVOp::Ugt : BVOp::Uge;
            res = bv_ext(ctx, false, 32, bv_bin(ctx, cop, 1,
                gpu_coerce_width(ctx, get_v(inst->operand(0)), ow),
                gpu_coerce_width(ctx, get_v(inst->operand(1)), ow)));
            break;
        }
        case Opcode::select:
            res = bv_ite(ctx, rw, as_c1(inst->operand(0)),
                         gpu_coerce_width(ctx, get_v(inst->operand(1)), rw),
                         gpu_coerce_width(ctx, get_v(inst->operand(2)), rw));
            break;
        case Opcode::sext_i64: res = gpu_coerce_width(ctx, get_v(inst->operand(0)), 64, true); break;
        case Opcode::zext_i64: res = gpu_coerce_width(ctx, get_v(inst->operand(0)), 64, false); break;
        case Opcode::trunc_i32: res = gpu_coerce_width(ctx, get_v(inst->operand(0)), 32, false); break;
        case Opcode::trunc_i8: res = gpu_coerce_width(ctx, get_v(inst->operand(0)), 8, false); break;
        default: return false;
        }
        if (inst->result() && res != UINT32_MAX) vals[inst->result()->id()] = res;
    }
    return false;
}

} // namespace

bool try_prepare_mir_loop_cutset(
    BVContext& ctx,
    const Function& fn,
    GpuSymEnv& env,
    GpuExecTrace& trace,
    const GpuNaturalLoop& loop,
    const std::unordered_map<const BasicBlock*, size_t>& bb_to_idx,
    const BasicBlock* bb,
    BVNodeId cur_cond,
    const std::unordered_map<uint32_t, BVNodeId>& cur_vals,
    uint32_t& cutset_seq,
    GpuActiveLoopCutset& out_cutset,
    MirLoopFork& out_fork) {
    if (!bb || bb->param_count() == 0) return false;
    const Instruction* term = bb->terminator();
    if (!term || term->opcode() != Opcode::br_if) return false;
    auto tit = bb_to_idx.find(term->true_target().block);
    auto fit = bb_to_idx.find(term->false_target().block);
    if (tit == bb_to_idx.end() || fit == bb_to_idx.end()) return false;
    const bool t_in = loop.blocks.count(tit->second) > 0;
    const bool f_in = loop.blocks.count(fit->second) > 0;
    if (t_in == f_in) return false;
    const bool body_is_true = t_in;
    out_fork.body_target = body_is_true ? term->true_target() : term->false_target();
    out_fork.exit_target = body_is_true ? term->false_target() : term->true_target();

    for (const Instruction* inst : *bb) {
        if (!is_mir_pure_hdr_op(inst->opcode())) return false;
    }

    bool writes_shared = false;
    bool writes_global = false;
    std::unordered_set<uint32_t> invariant_params;
    for (const Value* p : bb->params()) invariant_params.insert(p->id());
    std::unordered_map<size_t, std::vector<size_t>> in_loop_succs;
    const size_t hdr_idx = bb_to_idx.at(bb);
    const size_t exit_idx = bb_to_idx.at(out_fork.exit_target.block);

    for (size_t bi : loop.blocks) {
        const BasicBlock* lbb = fn.blocks()[bi];
        for (const Instruction* inst : *lbb) {
            Opcode op = inst->opcode();
            if (op == Opcode::store || op == Opcode::store_indexed) writes_global = true;
            if (op == Opcode::call) {
                std::string_view sym = target::canonical_gpu_intrinsic(inst->symbol());
                if (env.exact_loop_exit_reachability &&
                    (sym == "ptx_syncthreads" || sym == "ptx_bar_sync" ||
                     sym.starts_with("ptx_shfl_") || sym.starts_with("ptx_vote_") ||
                     sym.starts_with("ptx_mma_") || sym.starts_with("spirv_barrier") ||
                     sym.starts_with("spirv_subgroup_") || sym.starts_with("spirv_coop_"))) {
                    return false;
                }
                if (sym.starts_with("spirv_buffer_atomic_")) {
                    return false;
                }
                if (sym.starts_with("ptx_shared_store_") ||
                    (sym.starts_with("ptx_atom_") && sym.find("_shared_") != std::string_view::npos)) {
                    writes_shared = true;
                } else if (sym == "ptx_store_u8" || sym == "ptx_store_u16" ||
                           sym.starts_with("ptx_atom_") || sym == "spirv_set_vertex_position" ||
                           sym == "spirv_stage_out" || sym == "spirv_buffer_store" ||
                           sym == "spirv_buffer_store_i64" || sym == "spirv_img_store") {
                    writes_global = true;
                } else if (sym.starts_with("ptx_shared_alloc_")) {
                    return false;
                }
            }
            if (op == Opcode::br || op == Opcode::br_if) {
                auto chk_tgt = [&](const BranchTarget& tgt) -> bool {
                    if (env.exact_loop_exit_reachability) {
                        auto it = bb_to_idx.find(tgt.block);
                        if (it == bb_to_idx.end()) return false;
                        if (loop.blocks.count(it->second)) {
                            in_loop_succs[bi].push_back(it->second);
                        } else if (bi != hdr_idx || it->second != exit_idx) {
                            return false;
                        }
                    }
                    if (tgt.block != bb) return true;
                    const auto& bparams = bb->params();
                    for (size_t k = 0; k < bparams.size() && k < tgt.args.size(); ++k) {
                        if (!tgt.args[k] || tgt.args[k]->id() != bparams[k]->id()) {
                            invariant_params.erase(bparams[k]->id());
                        }
                    }
                    return true;
                };
                if (op == Opcode::br) {
                    if (!chk_tgt(inst->branch_target())) return false;
                } else {
                    if (!chk_tgt(inst->true_target()) || !chk_tgt(inst->false_target())) return false;
                }
            }
        }
        if (env.exact_loop_exit_reachability) {
            const Instruction* lterm = lbb->terminator();
            if (!lterm || (lterm->opcode() != Opcode::br && lterm->opcode() != Opcode::br_if)) {
                return false;
            }
        }
    }
    if (env.exact_loop_exit_reachability && !gpu_loop_body_is_acyclic(loop, in_loop_succs)) {
        return false;
    }

    int iv_idx = -1;
    GpuParsedLoopGuard matched;
    BVNodeId init_val = 0;
    uint32_t iv_w = 32;
    for (size_t i = 0; i < bb->param_count(); ++i) {
        const Value* p = bb->param(i);
        if (!p || !cur_vals.count(p->id())) continue;
        Type pt = p->type();
        uint32_t few = 0, flanes = 0;
        if (is_mir_float_value_type(pt, few, flanes) || pt.is_vector()) continue;
        uint32_t pw = gpu_type_bv_width(pt);
        if (pw != 32 && pw != 64) continue;

        bool others_ok = true;
        for (size_t j = 0; j < bb->param_count(); ++j) {
            if (j == i) continue;
            const Value* op = bb->param(j);
            if (!op) continue;
            uint32_t ew = 0, ln = 0;
            if (!is_mir_float_value_type(op->type(), ew, ln) && !invariant_params.count(op->id())) {
                others_ok = false;
                break;
            }
        }
        if (!others_ok) continue;

        BVNodeId p1 = ctx.make_var("gpu_mir_probe1", pw);
        BVNodeId p2 = ctx.make_var("gpu_mir_probe2", pw);
        auto v1 = cur_vals; v1[p->id()] = p1;
        auto v2 = cur_vals; v2[p->id()] = p2;
        BVNodeId c1 = 0, c2 = 0;
        if (!eval_mir_pure_hdr_block(ctx, *bb, v1, c1) || !eval_mir_pure_hdr_block(ctx, *bb, v2, c2)) continue;
        BVNodeId bc1 = body_is_true ? c1 : bv_un(ctx, BVOp::Not, 1, c1);
        BVNodeId bc2 = body_is_true ? c2 : bv_un(ctx, BVOp::Not, 1, c2);
        GpuParsedLoopGuard m1 = match_loop_guard_bv(ctx, bc1, p1);
        GpuParsedLoopGuard m2 = match_loop_guard_bv(ctx, bc2, p2);
        if (m1.valid && m2.valid && m1.dir == m2.dir && m1.strict == m2.strict &&
            m1.bound_node == m2.bound_node) {
            iv_idx = static_cast<int>(i);
            iv_w = pw;
            matched = m1;
            init_val = gpu_coerce_width(ctx, cur_vals.at(p->id()), pw,
                m1.dir == GpuLoopDir::SignedAsc || m1.dir == GpuLoopDir::SignedDesc);
            break;
        }
    }
    if (iv_idx < 0) return false;

    if (writes_shared) {
        ++env.shared_bar_epoch;
        trace.shared_stores.clear();
    }
    if (writes_global) {
        ++env.global_loop_epoch;
        trace.global_stores.clear();
    }

    const Value* iv_param = bb->param(static_cast<size_t>(iv_idx));
    uint64_t stride_align = 0;
    uint64_t min_al = UINT64_MAX;
    auto resolve_mir_step = [&](const Value* sv, int depth, auto& self) -> BVNodeId {
        if (!sv || depth > 8) return 0;
        if (cur_vals.count(sv->id())) return cur_vals.at(sv->id());
        if (sv->is_instruction() && sv->defining_instruction()) {
            const Instruction* d = sv->defining_instruction();
            if (d->opcode() == Opcode::iconst_i32) return bv_const(ctx, 32, static_cast<uint32_t>(d->imm_i32()));
            if (d->opcode() == Opcode::iconst_i64) return bv_const(ctx, 64, static_cast<uint64_t>(d->imm_i64()));
            if ((d->opcode() == Opcode::mul || d->opcode() == Opcode::shl) && d->operand_count() >= 2) {
                BVNodeId a = self(d->operand(0), depth + 1, self);
                BVNodeId b = self(d->operand(1), depth + 1, self);
                if (a && b) {
                    return (d->opcode() == Opcode::shl)
                        ? bv_bin(ctx, BVOp::Shl, iv_w, gpu_coerce_width(ctx, a, iv_w), gpu_coerce_width(ctx, b, iv_w, false))
                        : gpu_mul_or_shl(ctx, iv_w, gpu_coerce_width(ctx, a, iv_w), gpu_coerce_width(ctx, b, iv_w));
                }
            }
        }
        return 0;
    };
    for (size_t bi : loop.blocks) {
        const BasicBlock* lbb = fn.blocks()[bi];
        for (const Instruction* inst : *lbb) {
            if (inst->opcode() != Opcode::br && inst->opcode() != Opcode::br_if) continue;
            auto chk_back = [&](const BranchTarget& tgt) {
                if (tgt.block != bb) return;
                if (static_cast<size_t>(iv_idx) >= tgt.args.size() || !tgt.args[static_cast<size_t>(iv_idx)]) { min_al = 1; return; }
                const Value* nv = tgt.args[static_cast<size_t>(iv_idx)];
                if (nv->is_instruction() && nv->defining_instruction()) {
                    const Instruction* ui = nv->defining_instruction();
                    if ((ui->opcode() == Opcode::add || ui->opcode() == Opcode::sub) && ui->operand_count() >= 2) {
                        const Value* s0 = ui->operand(0);
                        const Value* s1 = ui->operand(1);
                        BVNodeId snode = 0;
                        if (s0 == iv_param) snode = resolve_mir_step(s1, 0, resolve_mir_step);
                        else if (ui->opcode() == Opcode::add && s1 == iv_param) snode = resolve_mir_step(s0, 0, resolve_mir_step);
                        if (snode) { min_al = std::min(min_al, infer_bv_pow2_align(ctx, snode)); return; }
                    }
                }
                min_al = 1;
            };
            if (inst->opcode() == Opcode::br) chk_back(inst->branch_target());
            else { chk_back(inst->true_target()); chk_back(inst->false_target()); }
        }
    }
    if (min_al > 1 && min_al != UINT64_MAX) stride_align = min_al;

    const uint32_t seq = cutset_seq++;
    BVNodeId iv_body = ctx.make_var("gpu_mir_loop_iv_" + std::to_string(seq), iv_w);
    BVNodeId iv_exit = ctx.make_var("gpu_mir_loop_exit_" + std::to_string(seq), iv_w);

    out_fork.body_vals = cur_vals;
    out_fork.exit_vals = cur_vals;
    out_fork.body_vals[iv_param->id()] = iv_body;
    out_fork.exit_vals[iv_param->id()] = iv_exit;
    for (const Value* p : bb->params()) {
        uint32_t ew = 0, ln = 0;
        if (!p || !is_mir_float_value_type(p->type(), ew, ln)) continue;
        uint32_t fw = ew * ln;
        out_fork.body_vals[p->id()] = ctx.make_var("gpu_mir_lfb_" + std::to_string(seq) + "_" + std::to_string(p->id()), fw);
        out_fork.exit_vals[p->id()] = ctx.make_var("gpu_mir_lfe_" + std::to_string(seq) + "_" + std::to_string(p->id()), fw);
    }

    BVNodeId bc_raw = 0, ec_raw = 0;
    if (!eval_mir_pure_hdr_block(ctx, *bb, out_fork.body_vals, bc_raw) ||
        !eval_mir_pure_hdr_block(ctx, *bb, out_fork.exit_vals, ec_raw)) {
        return false;
    }
    BVNodeId guard_body = body_is_true ? bc_raw : bv_un(ctx, BVOp::Not, 1, bc_raw);
    BVNodeId guard_exit = body_is_true ? bv_un(ctx, BVOp::Not, 1, ec_raw) : ec_raw;
    BVNodeId inv_body = build_loop_iv_invariant(ctx, matched.dir, init_val, iv_body, stride_align);
    BVNodeId inv_exit = build_loop_iv_invariant(ctx, matched.dir, init_val, iv_exit, stride_align);

    out_fork.body_cond = bv_bin(ctx, BVOp::And, 1, cur_cond, bv_bin(ctx, BVOp::And, 1, inv_body, guard_body));
    if (env.exact_loop_exit_reachability) {
        BVNodeId exit_dom = bv_bin(ctx, BVOp::Or, 1, bv_un(ctx, BVOp::Not, 1, cur_cond),
                                   bv_bin(ctx, BVOp::And, 1, inv_exit, guard_exit));
        trace.domain_assumption = bv_bin(ctx, BVOp::And, 1, trace.domain_assumption, exit_dom);
        out_fork.exit_cond = cur_cond;
    } else {
        out_fork.exit_cond = bv_bin(ctx, BVOp::And, 1, cur_cond, bv_bin(ctx, BVOp::And, 1, inv_exit, guard_exit));
    }
    out_cutset.loop = &loop;
    out_cutset.iv_key = iv_param->id();
    out_cutset.iv_width = iv_w;
    out_cutset.dir = matched.dir;
    out_cutset.init_val = init_val;
    out_cutset.body_iv = iv_body;
    out_cutset.entry_cond = cur_cond;
    out_cutset.stride_align = stride_align;
    out_cutset.require_termination = env.exact_loop_exit_reachability;
    out_cutset.label = std::string(fn.name()) + "@" + std::string(bb->name());
    return true;
}

} // namespace brass::verify
