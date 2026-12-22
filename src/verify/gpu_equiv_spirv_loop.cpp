#include "gpu_equiv_spirv_internal.hpp"
#include <algorithm>
#include <limits>
#include <string>

namespace brass::verify::spirv_detail {

namespace {

bool is_spirv_pure_hdr_op(spv::Op op) noexcept {
    switch (op) {
    case spv::OpPhi: case spv::OpLoopMerge: case spv::OpSelectionMerge: case spv::OpBranch:
    case spv::OpBranchConditional: case spv::OpNop: case spv::OpIAdd: case spv::OpISub:
    case spv::OpIMul: case spv::OpSNegate: case spv::OpBitwiseAnd: case spv::OpBitwiseOr:
    case spv::OpBitwiseXor: case spv::OpLogicalAnd: case spv::OpLogicalOr: case spv::OpNot:
    case spv::OpLogicalNot: case spv::OpShiftLeftLogical: case spv::OpShiftRightLogical:
    case spv::OpShiftRightArithmetic: case spv::OpIEqual: case spv::OpINotEqual:
    case spv::OpLogicalEqual: case spv::OpLogicalNotEqual: case spv::OpSLessThan:
    case spv::OpSLessThanEqual: case spv::OpSGreaterThan: case spv::OpSGreaterThanEqual:
    case spv::OpULessThan: case spv::OpULessThanEqual: case spv::OpUGreaterThan:
    case spv::OpUGreaterThanEqual: case spv::OpSConvert: case spv::OpUConvert: case spv::OpSelect:
        return true;
    default: return false;
    }
}

bool eval_spirv_pure_hdr_inst(
    BVContext& ctx,
    const spirv::Module& mod,
    const spirv::Inst& inst,
    std::unordered_map<spirv::Id, BVNodeId>& vals) {
    if (!inst.result || !inst.type) return true;
    bool is_fl = false;
    const spirv::TypeInfo* rti = mod.type_info(inst.type);
    if (rti && rti->op == spv::OpTypeVector) return false;
    uint32_t rw = spirv_type_width(mod, inst.type, &is_fl);
    if (is_fl) return false;
    auto get_v = [&](spirv::Id id) -> BVNodeId {
        auto it = vals.find(id);
        return it != vals.end() ? it->second : bv_const(ctx, 32, 0);
    };
    BVNodeId res = UINT32_MAX;
    switch (inst.op) {
    case spv::OpIAdd:
    case spv::OpISub:
    case spv::OpIMul: {
        BVNodeId a = gpu_coerce_width(ctx, get_v(inst.operands[0].value), rw);
        BVNodeId b = gpu_coerce_width(ctx, get_v(inst.operands[1].value), rw);
        res = (inst.op == spv::OpIAdd && rw == 64) ? gpu_add_addr64(ctx, a, b)
            : (inst.op == spv::OpIMul) ? gpu_mul_or_shl(ctx, rw, a, b)
            : bv_bin(ctx, inst.op == spv::OpIAdd ? BVOp::Add : BVOp::Sub, rw, a, b);
        break;
    }
    case spv::OpSNegate:
        res = bv_un(ctx, BVOp::Neg, rw, gpu_coerce_width(ctx, get_v(inst.operands[0].value), rw));
        break;
    case spv::OpBitwiseAnd:
    case spv::OpBitwiseOr:
    case spv::OpBitwiseXor:
    case spv::OpLogicalAnd:
    case spv::OpLogicalOr: {
        BVNodeId a = gpu_coerce_width(ctx, get_v(inst.operands[0].value), rw);
        BVNodeId b = gpu_coerce_width(ctx, get_v(inst.operands[1].value), rw);
        BVOp bop = (inst.op == spv::OpBitwiseAnd || inst.op == spv::OpLogicalAnd) ? BVOp::And
                 : (inst.op == spv::OpBitwiseOr || inst.op == spv::OpLogicalOr) ? BVOp::Or : BVOp::Xor;
        res = bv_bin(ctx, bop, rw, a, b);
        break;
    }
    case spv::OpNot:
    case spv::OpLogicalNot:
        res = bv_un(ctx, BVOp::Not, rw, gpu_coerce_width(ctx, get_v(inst.operands[0].value), rw));
        break;
    case spv::OpShiftLeftLogical:
    case spv::OpShiftRightLogical:
    case spv::OpShiftRightArithmetic: {
        BVNodeId a = gpu_coerce_width(ctx, get_v(inst.operands[0].value), rw);
        BVNodeId b = gpu_coerce_width(ctx, get_v(inst.operands[1].value), rw, false);
        BVOp bop = (inst.op == spv::OpShiftLeftLogical) ? BVOp::Shl
                 : (inst.op == spv::OpShiftRightLogical) ? BVOp::LShr : BVOp::AShr;
        res = bv_bin(ctx, bop, rw, a, b);
        break;
    }
    case spv::OpIEqual:
    case spv::OpINotEqual:
    case spv::OpLogicalEqual:
    case spv::OpLogicalNotEqual:
    case spv::OpSLessThan:
    case spv::OpSLessThanEqual:
    case spv::OpSGreaterThan:
    case spv::OpSGreaterThanEqual:
    case spv::OpULessThan:
    case spv::OpULessThanEqual:
    case spv::OpUGreaterThan:
    case spv::OpUGreaterThanEqual: {
        BVNodeId a = get_v(inst.operands[0].value);
        BVNodeId b = gpu_coerce_width(ctx, get_v(inst.operands[1].value), ctx.width(a));
        BVOp cop = (inst.op == spv::OpIEqual || inst.op == spv::OpLogicalEqual) ? BVOp::Eq
                 : (inst.op == spv::OpINotEqual || inst.op == spv::OpLogicalNotEqual) ? BVOp::Ne
                 : (inst.op == spv::OpSLessThan) ? BVOp::Slt : (inst.op == spv::OpSLessThanEqual) ? BVOp::Sle
                 : (inst.op == spv::OpSGreaterThan) ? BVOp::Sgt : (inst.op == spv::OpSGreaterThanEqual) ? BVOp::Sge
                 : (inst.op == spv::OpULessThan) ? BVOp::Ult : (inst.op == spv::OpULessThanEqual) ? BVOp::Ule
                 : (inst.op == spv::OpUGreaterThan) ? BVOp::Ugt : BVOp::Uge;
        res = bv_bin(ctx, cop, 1, a, b);
        break;
    }
    case spv::OpSelect: {
        BVNodeId c = gpu_coerce_width(ctx, get_v(inst.operands[0].value), 1);
        BVNodeId tv = gpu_coerce_width(ctx, get_v(inst.operands[1].value), rw);
        BVNodeId fv = gpu_coerce_width(ctx, get_v(inst.operands[2].value), rw);
        res = bv_ite(ctx, rw, c, tv, fv);
        break;
    }
    case spv::OpSConvert:
        res = gpu_coerce_width(ctx, get_v(inst.operands[0].value), rw, true);
        break;
    case spv::OpUConvert:
        res = gpu_coerce_width(ctx, get_v(inst.operands[0].value), rw, false);
        break;
    default:
        return true;
    }
    if (res != UINT32_MAX) vals[inst.result] = res;
    return true;
}

bool eval_spirv_hdr_cond(
    BVContext& ctx,
    const spirv::Module& mod,
    const spirv::Block& hdr_bb,
    const spirv::Block* cond_bb,
    spirv::Id cond_id,
    std::unordered_map<spirv::Id, BVNodeId>& vals,
    BVNodeId& out_cond1) {
    auto run_bb = [&](const spirv::Block& b) -> bool {
        for (const auto& inst : b.insts) {
            if (inst.op == spv::OpPhi || inst.op == spv::OpLoopMerge || inst.op == spv::OpSelectionMerge ||
                inst.op == spv::OpBranch || inst.op == spv::OpBranchConditional) continue;
            if (!eval_spirv_pure_hdr_inst(ctx, mod, inst, vals)) return false;
        }
        return true;
    };
    if (!run_bb(hdr_bb)) return false;
    if (cond_bb) {
        for (const auto& inst : cond_bb->insts) {
            if (inst.op != spv::OpPhi) break;
            for (size_t k = 0; k + 1 < inst.operands.size(); k += 2) {
                if (inst.operands[k + 1].value == hdr_bb.label && vals.count(inst.operands[k].value)) {
                    vals[inst.result] = vals[inst.operands[k].value];
                    break;
                }
            }
        }
        if (!run_bb(*cond_bb)) return false;
    }
    auto it = vals.find(cond_id);
    if (it == vals.end()) return false;
    out_cond1 = gpu_coerce_width(ctx, it->second, 1);
    return true;
}

bool is_spirv_float_value_type(const spirv::Module& mod, spirv::Id ty_id, uint32_t& elem_w, uint32_t& lanes) {
    const spirv::TypeInfo* ti = mod.type_info(ty_id);
    if (!ti) return false;
    if (ti->op == spv::OpTypeFloat) {
        elem_w = ti->width ? ti->width : 32;
        lanes = 1;
        return true;
    }
    if (ti->op == spv::OpTypeVector) {
        const spirv::TypeInfo* eti = mod.type_info(ti->elem);
        if (eti && eti->op == spv::OpTypeFloat) {
            elem_w = eti->width ? eti->width : 32;
            lanes = std::max(1u, ti->width);
            return true;
        }
    }
    return false;
}

bool is_spirv_int_scalar_type(const spirv::Module& mod, spirv::Id ty_id, uint32_t& width) {
    const spirv::TypeInfo* ti = mod.type_info(ty_id);
    if (!ti || ti->op != spv::OpTypeInt) return false;
    width = ti->width ? ti->width : 32;
    return width == 32 || width == 64;
}

uint64_t infer_spirv_iv_stride_align(
    BVContext& ctx,
    const spirv::Function& fn,
    const GpuNaturalLoop& loop,
    const std::unordered_map<spirv::Id, size_t>& label_to_idx,
    const std::unordered_map<spirv::Id, BVNodeId>& pre_vals,
    const spirv::Block& hdr_bb,
    const spirv::Block* cond_bb,
    spirv::Id iv_phi_id,
    uint32_t iv_w) {
    std::unordered_map<spirv::Id, const spirv::Inst*> defs;
    std::unordered_set<spirv::Id> iv_aliases{iv_phi_id};
    const spirv::Inst* iv_phi_inst = nullptr;
    for (size_t bi : loop.blocks) {
        for (const auto& inst : fn.blocks[bi].insts) {
            if (inst.result) defs[inst.result] = &inst;
            if (&fn.blocks[bi] == &hdr_bb && inst.op == spv::OpPhi && inst.result == iv_phi_id) {
                iv_phi_inst = &inst;
            }
        }
    }
    if (!iv_phi_inst) return 0;
    if (cond_bb) {
        for (const auto& inst : cond_bb->insts) {
            if (inst.op != spv::OpPhi) break;
            if (inst.operands.size() == 2 && inst.operands[0].value == iv_phi_id) {
                iv_aliases.insert(inst.result);
            }
        }
    }

    auto resolve_step = [&](spirv::Id sid, int depth, auto& self) -> BVNodeId {
        if (depth > 8) return 0;
        if (pre_vals.count(sid)) return pre_vals.at(sid);
        auto dit = defs.find(sid);
        if (dit == defs.end() || dit->second->operands.size() < 2) return 0;
        const spirv::Inst* di = dit->second;
        if (di->op == spv::OpIMul || di->op == spv::OpShiftLeftLogical) {
            BVNodeId a = self(di->operands[0].value, depth + 1, self);
            BVNodeId b = self(di->operands[1].value, depth + 1, self);
            if (!a || !b) return 0;
            return (di->op == spv::OpShiftLeftLogical)
                ? bv_bin(ctx, BVOp::Shl, iv_w, gpu_coerce_width(ctx, a, iv_w), gpu_coerce_width(ctx, b, iv_w, false))
                : gpu_mul_or_shl(ctx, iv_w, gpu_coerce_width(ctx, a, iv_w), gpu_coerce_width(ctx, b, iv_w));
        }
        return 0;
    };

    uint64_t min_al = UINT64_MAX;
    auto check_back_val = [&](spirv::Id vid, int depth, auto& self) -> void {
        if (depth > 8 || min_al == 1) { min_al = 1; return; }
        auto dit = defs.find(vid);
        if (dit == defs.end()) { min_al = 1; return; }
        const spirv::Inst* ui = dit->second;
        if (ui->op == spv::OpPhi) {
            if (ui->operands.empty()) { min_al = 1; return; }
            for (size_t k = 0; k + 1 < ui->operands.size(); k += 2) {
                self(ui->operands[k].value, depth + 1, self);
            }
            return;
        }
        if ((ui->op == spv::OpIAdd || ui->op == spv::OpISub) && ui->operands.size() >= 2) {
            spirv::Id op0 = ui->operands[0].value;
            spirv::Id op1 = ui->operands[1].value;
            BVNodeId step_node = 0;
            if (iv_aliases.count(op0)) step_node = resolve_step(op1, 0, resolve_step);
            else if (ui->op == spv::OpIAdd && iv_aliases.count(op1)) step_node = resolve_step(op0, 0, resolve_step);
            if (step_node) {
                min_al = std::min(min_al, infer_bv_pow2_align(ctx, step_node));
                return;
            }
        }
        min_al = 1;
    };

    for (size_t k = 0; k + 1 < iv_phi_inst->operands.size(); k += 2) {
        auto pit = label_to_idx.find(iv_phi_inst->operands[k + 1].value);
        if (pit != label_to_idx.end() && loop.blocks.count(pit->second) > 0) {
            check_back_val(iv_phi_inst->operands[k].value, 0, check_back_val);
        }
    }
    return (min_al > 1 && min_al != UINT64_MAX) ? min_al : 0;
}

} // namespace

bool try_prepare_spirv_loop_cutset(
    SpirvExecContext& sc,
    const spirv::Function& fn,
    const SpirvExecState& cur,
    const GpuNaturalLoop& loop,
    const std::unordered_map<spirv::Id, size_t>& label_to_idx,
    uint32_t& cutset_seq,
    GpuActiveLoopCutset& out_cutset,
    SpirvLoopFork& out_fork) {
    const spirv::Block& bb = fn.blocks[cur.block_idx];
    if (bb.insts.empty()) return false;
    for (const auto& inst : bb.insts) {
        if (!is_spirv_pure_hdr_op(inst.op)) return false;
    }
    const spirv::Block* cond_bb = nullptr;
    const spirv::Block* term_bb = &bb;
    if (bb.insts.back().op == spv::OpBranch && !bb.insts.back().operands.empty()) {
        auto nit = label_to_idx.find(bb.insts.back().operands[0].value);
        if (nit == label_to_idx.end() || nit->second == cur.block_idx || !loop.blocks.count(nit->second)) {
            return false;
        }
        cond_bb = &fn.blocks[nit->second];
        if (cond_bb->insts.empty()) return false;
        for (const auto& inst : cond_bb->insts) {
            if (!is_spirv_pure_hdr_op(inst.op)) return false;
            if (inst.op == spv::OpPhi &&
                (inst.operands.size() != 2 || inst.operands[1].value != bb.label)) {
                return false;
            }
        }
        term_bb = cond_bb;
    }
    if (term_bb->insts.back().op != spv::OpBranchConditional) return false;
    const auto& br = term_bb->insts.back();
    if (br.operands.size() < 3) return false;
    const spirv::Id cond_id = br.operands[0].value;
    const spirv::Id t_lbl = br.operands[1].value;
    const spirv::Id f_lbl = br.operands[2].value;
    auto tit = label_to_idx.find(t_lbl);
    auto fit = label_to_idx.find(f_lbl);
    if (tit == label_to_idx.end() || fit == label_to_idx.end()) return false;
    const bool t_in = loop.blocks.count(tit->second) > 0;
    const bool f_in = loop.blocks.count(fit->second) > 0;
    if (t_in == f_in) return false;
    const bool body_is_true = t_in;
    out_fork.from_lbl = term_bb->label;
    out_fork.body_lbl = body_is_true ? t_lbl : f_lbl;
    out_fork.exit_lbl = body_is_true ? f_lbl : t_lbl;

    bool writes_shared = false;
    bool writes_global = false;
    std::unordered_map<spirv::Id, spirv::Id> ptr_root;
    std::unordered_set<spirv::Id> modified_float_locals;
    std::unordered_map<size_t, std::vector<size_t>> in_loop_succs;
    const size_t term_idx = label_to_idx.at(term_bb->label);
    const size_t exit_idx = label_to_idx.at(out_fork.exit_lbl);
    for (size_t bi : loop.blocks) {
        for (const auto& inst : fn.blocks[bi].insts) {
            if (sc.env.exact_loop_exit_reachability) {
                if (inst.op == spv::OpControlBarrier ||
                    (inst.op >= spv::OpGroupAsyncCopy && inst.op <= spv::OpGroupSMax) ||
                    (inst.op >= spv::OpGroupNonUniformElect && inst.op <= spv::OpGroupNonUniformQuadSwap) ||
                    inst.op == spv::OpReturn || inst.op == spv::OpReturnValue ||
                    inst.op == spv::OpKill || inst.op == spv::OpTerminateInvocation ||
                    inst.op == spv::OpUnreachable || inst.op == spv::OpSwitch) {
                    return false;
                }
            }
            if (inst.op == spv::OpAccessChain || inst.op == spv::OpInBoundsAccessChain) {
                if (!inst.operands.empty() && inst.result) {
                    spirv::Id bptr = inst.operands[0].value;
                    auto pit = ptr_root.find(bptr);
                    ptr_root[inst.result] = (pit != ptr_root.end()) ? pit->second : bptr;
                }
            } else if (inst.op == spv::OpFunctionCall) {
                return false;
            } else if (inst.op == spv::OpImageWrite) {
                writes_global = true;
            } else if (inst.op == spv::OpStore || inst.op == spv::OpAtomicFAddEXT ||
                       (inst.op >= spv::OpAtomicLoad && inst.op <= spv::OpAtomicXor)) {
                if (inst.op == spv::OpAtomicLoad || inst.operands.empty()) continue;
                spirv::Id ptr_id = inst.operands[0].value;
                spirv::Id root = ptr_root.count(ptr_id) ? ptr_root[ptr_id] : ptr_id;
                const bool is_desc = sc.minfo.desc_buf_vars.count(root) > 0 ||
                                     (cur.chains.count(ptr_id) && cur.chains.at(ptr_id).is_desc_buf) ||
                                     (cur.chains.count(root) && cur.chains.at(root).is_desc_buf);
                if (is_desc && inst.op != spv::OpStore) return false;
                bool is_wg = sc.minfo.workgroup_var_idx.count(root) > 0 ||
                             (cur.chains.count(ptr_id) && cur.chains.at(ptr_id).is_workgroup) ||
                             (cur.chains.count(root) && cur.chains.at(root).is_workgroup);
                if (is_wg) {
                    writes_shared = true;
                } else if (cur.local_vars.count(root)) {
                    uint32_t ew = 0, lanes = 0;
                    const auto& lvar = cur.local_vars.at(root);
                    if (!is_spirv_float_value_type(sc.mod, lvar.pointee_ty, ew, lanes)) return false;
                    modified_float_locals.insert(root);
                } else {
                    writes_global = true;
                }
            }
        }
        if (sc.env.exact_loop_exit_reachability) {
            if (fn.blocks[bi].insts.empty()) return false;
            const auto& term = fn.blocks[bi].insts.back();
            auto chk_edge = [&](spirv::Id lbl) -> bool {
                auto it = label_to_idx.find(lbl);
                if (it == label_to_idx.end()) return false;
                if (loop.blocks.count(it->second)) {
                    in_loop_succs[bi].push_back(it->second);
                    return true;
                }
                return bi == term_idx && it->second == exit_idx;
            };
            if (term.op == spv::OpBranch && !term.operands.empty()) {
                if (!chk_edge(term.operands[0].value)) return false;
            } else if (term.op == spv::OpBranchConditional && term.operands.size() >= 3) {
                if (!chk_edge(term.operands[1].value) || !chk_edge(term.operands[2].value)) return false;
            } else {
                return false;
            }
        }
    }
    if (sc.env.exact_loop_exit_reachability && !gpu_loop_body_is_acyclic(loop, in_loop_succs)) {
        return false;
    }

    struct PhiRec {
        spirv::Id id = 0;
        uint32_t w = 32;
        bool is_int = false;
        bool is_float = false;
        uint32_t lanes = 1;
        bool invariant = true;
    };
    std::vector<PhiRec> phis;
    for (const auto& inst : bb.insts) {
        if (inst.op != spv::OpPhi) break;
        PhiRec rec;
        rec.id = inst.result;
        uint32_t fw = 0, lanes = 1, iw = 0;
        if (is_spirv_float_value_type(sc.mod, inst.type, fw, lanes)) {
            rec.is_float = true;
            rec.w = fw;
            rec.lanes = lanes;
        } else if (is_spirv_int_scalar_type(sc.mod, inst.type, iw)) {
            rec.is_int = true;
            rec.w = iw;
        }
        spirv::Id pre_val = 0;
        bool has_pre = false;
        for (size_t k = 0; k + 1 < inst.operands.size(); k += 2) {
            spirv::Id vid = inst.operands[k].value;
            spirv::Id plbl = inst.operands[k + 1].value;
            auto pit = label_to_idx.find(plbl);
            bool from_loop = (pit != label_to_idx.end() && loop.blocks.count(pit->second) > 0);
            if (!from_loop) {
                if (!has_pre) { pre_val = vid; has_pre = true; }
                else if (pre_val != vid) rec.invariant = false;
            }
        }
        for (size_t k = 0; k + 1 < inst.operands.size(); k += 2) {
            spirv::Id vid = inst.operands[k].value;
            spirv::Id plbl = inst.operands[k + 1].value;
            auto pit = label_to_idx.find(plbl);
            bool from_loop = (pit != label_to_idx.end() && loop.blocks.count(pit->second) > 0);
            if (from_loop && vid != rec.id && (!has_pre || vid != pre_val)) {
                rec.invariant = false;
            }
        }
        if (!rec.is_int && !rec.is_float && !rec.invariant) return false;
        phis.push_back(rec);
    }

    BVContext& ctx = sc.ctx;
    int iv_idx = -1;
    GpuParsedLoopGuard matched;
    BVNodeId init_val = 0;
    for (int i = 0; i < static_cast<int>(phis.size()); ++i) {
        const auto& pr = phis[static_cast<size_t>(i)];
        if (!pr.is_int || !cur.vals.count(pr.id)) continue;
        bool others_ok = true;
        for (int j = 0; j < static_cast<int>(phis.size()); ++j) {
            if (j == i) continue;
            const auto& op = phis[static_cast<size_t>(j)];
            if (!op.is_float && !op.invariant) { others_ok = false; break; }
        }
        if (!others_ok) continue;

        BVNodeId p1 = ctx.make_var("gpu_spv_probe1", pr.w);
        BVNodeId p2 = ctx.make_var("gpu_spv_probe2", pr.w);
        auto test1 = cur.vals; test1[pr.id] = p1;
        auto test2 = cur.vals; test2[pr.id] = p2;
        BVNodeId c1 = 0, c2 = 0;
        if (!eval_spirv_hdr_cond(ctx, sc.mod, bb, cond_bb, cond_id, test1, c1) ||
            !eval_spirv_hdr_cond(ctx, sc.mod, bb, cond_bb, cond_id, test2, c2)) {
            continue;
        }
        BVNodeId bc1 = body_is_true ? c1 : bv_un(ctx, BVOp::Not, 1, c1);
        BVNodeId bc2 = body_is_true ? c2 : bv_un(ctx, BVOp::Not, 1, c2);
        GpuParsedLoopGuard g1 = match_loop_guard_bv(ctx, bc1, p1);
        GpuParsedLoopGuard g2 = match_loop_guard_bv(ctx, bc2, p2);
        if (g1.valid && g2.valid && g1.dir == g2.dir && g1.strict == g2.strict &&
            g1.bound_node == g2.bound_node) {
            iv_idx = i;
            matched = g1;
            init_val = gpu_coerce_width(ctx, cur.vals.at(pr.id), pr.w,
                g1.dir == GpuLoopDir::SignedAsc || g1.dir == GpuLoopDir::SignedDesc);
            break;
        }
    }
    if (iv_idx < 0) return false;

    if (writes_shared) {
        ++sc.env.shared_bar_epoch;
        sc.trace.shared_stores.clear();
    }
    if (writes_global) {
        ++sc.env.global_loop_epoch;
        sc.trace.global_stores.clear();
    }

    const PhiRec& iv_phi = phis[static_cast<size_t>(iv_idx)];
    const uint64_t stride_align = infer_spirv_iv_stride_align(
        ctx, fn, loop, label_to_idx, cur.vals, bb, cond_bb, iv_phi.id, iv_phi.w);
    const uint32_t seq = cutset_seq++;
    BVNodeId iv_body = ctx.make_var("gpu_spv_loop_iv_" + std::to_string(seq), iv_phi.w);
    BVNodeId iv_exit = ctx.make_var("gpu_spv_loop_exit_" + std::to_string(seq), iv_phi.w);

    out_fork.body_state = cur;
    out_fork.exit_state = cur;
    out_fork.body_state.vals[iv_phi.id] = iv_body;
    out_fork.exit_state.vals[iv_phi.id] = iv_exit;

    for (const auto& pr : phis) {
        if (!pr.is_float) continue;
        if (pr.lanes > 1) {
            std::vector<BVNodeId> bv_b, bv_e;
            for (uint32_t l = 0; l < pr.lanes; ++l) {
                bv_b.push_back(ctx.make_var("gpu_spv_lfv_b_" + std::to_string(seq) + "_" + std::to_string(pr.id) + "_" + std::to_string(l), pr.w));
                bv_e.push_back(ctx.make_var("gpu_spv_lfv_e_" + std::to_string(seq) + "_" + std::to_string(pr.id) + "_" + std::to_string(l), pr.w));
            }
            out_fork.body_state.composites[pr.id] = std::move(bv_b);
            out_fork.exit_state.composites[pr.id] = std::move(bv_e);
        } else {
            out_fork.body_state.vals[pr.id] = ctx.make_var("gpu_spv_lf_b_" + std::to_string(seq) + "_" + std::to_string(pr.id), pr.w);
            out_fork.exit_state.vals[pr.id] = ctx.make_var("gpu_spv_lf_e_" + std::to_string(seq) + "_" + std::to_string(pr.id), pr.w);
        }
    }
    for (spirv::Id lroot : modified_float_locals) {
        uint64_t lbase = cur.local_vars.at(lroot).base_addr;
        for (auto& [sk, sv] : out_fork.body_state.local_slots) {
            if (sk >= lbase && sk < lbase + 0x10000ULL) {
                sv = ctx.make_var("gpu_spv_lslot_b_" + std::to_string(seq) + "_" + std::to_string(sk), ctx.width(sv));
            }
        }
        for (auto& [sk, sv] : out_fork.exit_state.local_slots) {
            if (sk >= lbase && sk < lbase + 0x10000ULL) {
                sv = ctx.make_var("gpu_spv_lslot_e_" + std::to_string(seq) + "_" + std::to_string(sk), ctx.width(sv));
            }
        }
    }

    BVNodeId bc_raw = 0, ec_raw = 0;
    if (!eval_spirv_hdr_cond(ctx, sc.mod, bb, cond_bb, cond_id, out_fork.body_state.vals, bc_raw) ||
        !eval_spirv_hdr_cond(ctx, sc.mod, bb, cond_bb, cond_id, out_fork.exit_state.vals, ec_raw)) {
        return false;
    }
    BVNodeId guard_body = body_is_true ? bc_raw : bv_un(ctx, BVOp::Not, 1, bc_raw);
    BVNodeId guard_exit = body_is_true ? bv_un(ctx, BVOp::Not, 1, ec_raw) : ec_raw;
    BVNodeId inv_body = build_loop_iv_invariant(ctx, matched.dir, init_val, iv_body, stride_align);
    BVNodeId inv_exit = build_loop_iv_invariant(ctx, matched.dir, init_val, iv_exit, stride_align);

    out_fork.body_cond = bv_bin(ctx, BVOp::And, 1, cur.cond, bv_bin(ctx, BVOp::And, 1, inv_body, guard_body));
    if (sc.env.exact_loop_exit_reachability) {
        BVNodeId exit_dom = bv_bin(ctx, BVOp::Or, 1, bv_un(ctx, BVOp::Not, 1, cur.cond),
                                   bv_bin(ctx, BVOp::And, 1, inv_exit, guard_exit));
        sc.trace.domain_assumption = bv_bin(ctx, BVOp::And, 1, sc.trace.domain_assumption, exit_dom);
        out_fork.exit_cond = cur.cond;
    } else {
        out_fork.exit_cond = bv_bin(ctx, BVOp::And, 1, cur.cond, bv_bin(ctx, BVOp::And, 1, inv_exit, guard_exit));
    }
    out_cutset.loop = &loop;
    out_cutset.iv_key = iv_phi.id;
    out_cutset.iv_width = iv_phi.w;
    out_cutset.dir = matched.dir;
    out_cutset.init_val = init_val;
    out_cutset.body_iv = iv_body;
    out_cutset.entry_cond = cur.cond;
    out_cutset.stride_align = stride_align;
    out_cutset.require_termination = sc.env.exact_loop_exit_reachability;
    out_cutset.label = fn.name + "@bb" + std::to_string(cur.block_idx);
    return true;
}

} // namespace brass::verify::spirv_detail
