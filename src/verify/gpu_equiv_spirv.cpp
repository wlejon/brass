#include "gpu_equiv_spirv_internal.hpp"
#include "gpu_equiv_graphics.hpp"
#include <algorithm>
#include <unordered_map>

namespace brass::verify {

using namespace spirv_detail;

namespace spirv_detail {

bool execute_spirv_function_body(
    SpirvExecContext& sc,
    const spirv::Function& fn,
    SpirvExecState init_state,
    uint32_t call_depth,
    BVNodeId& out_ret_val,
    std::vector<BVNodeId>& out_ret_comp,
    std::unordered_map<uint64_t, BVNodeId>* out_local_slots,
    BVNodeId* out_demoted) {
    BVContext& ctx = sc.ctx;
    const spirv::Module& mod = sc.mod;
    GpuSymEnv& env = sc.env;
    GpuExecTrace& trace = sc.trace;
    SpirvModuleInfo& minfo = sc.minfo;

    if (fn.blocks.empty()) {
        trace.supported = false;
        trace.error_msg = "SPIR-V function has no basic blocks";
        return false;
    }

    std::unordered_map<spirv::Id, size_t> label_to_idx;
    for (size_t i = 0; i < fn.blocks.size(); ++i) {
        label_to_idx[fn.blocks[i].label] = i;
    }

    std::vector<std::vector<size_t>> cfg_succs(fn.blocks.size());
    for (size_t bi = 0; bi < fn.blocks.size(); ++bi) {
        auto check_target = [&](spirv::Id lbl) {
            auto tit = label_to_idx.find(lbl);
            if (tit != label_to_idx.end()) cfg_succs[bi].push_back(tit->second);
        };
        for (const auto& inst : fn.blocks[bi].insts) {
            if (inst.op == spv::OpBranch && !inst.operands.empty()) {
                check_target(inst.operands[0].value);
            } else if (inst.op == spv::OpBranchConditional && inst.operands.size() >= 3) {
                check_target(inst.operands[1].value);
                check_target(inst.operands[2].value);
            } else if (inst.op == spv::OpSwitch && inst.operands.size() >= 2) {
                check_target(inst.operands[1].value);
                for (size_t k = 2; k + 1 < inst.operands.size(); k += 2) {
                    check_target(inst.operands[k + 1].value);
                }
            }
        }
    }
    GpuCfgLoops cfg_loops = analyze_gpu_cfg_loops(cfg_succs);
    std::vector<bool> is_loop_branch_block(fn.blocks.size(), false);
    for (size_t bi = 0; bi < fn.blocks.size(); ++bi) {
        is_loop_branch_block[bi] = (cfg_loops.by_header.count(bi) > 0);
    }
    std::unordered_map<size_t, GpuActiveLoopCutset> active_cutsets;
    uint32_t cutset_seq = 0;

    std::vector<SpirvExecState> worklist;
    worklist.push_back(std::move(init_state));

    std::vector<uint32_t> sym_visits(fn.blocks.size(), 0);
    std::vector<uint32_t> total_visits(fn.blocks.size(), 0);
    const uint32_t max_sym_visits = sc.opts.loop_unroll_bound + 2u;
    const uint32_t max_const_visits = (sc.opts.loop_unroll_bound >= 4u)
        ? std::max<uint32_t>(max_sym_visits, 264u)
        : std::max<uint32_t>(max_sym_visits, 16u);

    auto route_edge = [&](spirv::Id from_label, spirv::Id to_label, BVNodeId edge_cond,
                          const SpirvExecState& cur_st) {
        if (bv_node(ctx, edge_cond).op == BVOp::Const && bv_node(ctx, edge_cond).imm == 0) return;
        auto bit = label_to_idx.find(to_label);
        if (bit == label_to_idx.end()) return;
        size_t dst_idx = bit->second;
        const spirv::Block& dst_bb = fn.blocks[dst_idx];

        auto next_vals = cur_st.vals;
        auto next_comps = cur_st.composites;
        for (const auto& inst : dst_bb.insts) {
            if (inst.op != spv::OpPhi) break;
            for (size_t i = 0; i + 1 < inst.operands.size(); i += 2) {
                if (inst.operands[i + 1].value == from_label) {
                    spirv::Id val_id = inst.operands[i].value;
                    if (auto vit = cur_st.vals.find(val_id); vit != cur_st.vals.end()) {
                        next_vals[inst.result] = vit->second;
                    }
                    if (auto cit = cur_st.composites.find(val_id); cit != cur_st.composites.end()) {
                        next_comps[inst.result] = cit->second;
                    }
                    break;
                }
            }
        }
        if (!active_cutsets.empty()) {
            auto cit = active_cutsets.find(dst_idx);
            auto fit = label_to_idx.find(from_label);
            if (cit != active_cutsets.end() && fit != label_to_idx.end()) {
                auto niv = next_vals.find(static_cast<spirv::Id>(cit->second.iv_key));
                BVNodeId next_iv = (niv != next_vals.end()) ? niv->second : bv_const(ctx, cit->second.iv_width, 0);
                if (record_backedge_loop_cutset(ctx, active_cutsets, fit->second, dst_idx, edge_cond, next_iv, trace)) {
                    return;
                }
            }
        }

        for (auto& st : worklist) {
            if (st.block_idx == dst_idx) {
                BVNodeId merged = gpu_merge_path_cond(ctx, st.cond, edge_cond);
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
                merge_gpu_local_slots_sound(ctx, st.local_slots, cur_st.local_slots, edge_cond, sc.dirty_local_bases);
                for (const auto& [aid, ainfo] : cur_st.chains) st.chains[aid] = ainfo;
                for (const auto& [iid, iinfo] : cur_st.img_refs) st.img_refs[iid] = iinfo;
                for (const auto& [sid, sinfo] : cur_st.sampler_refs) st.sampler_refs[sid] = sinfo;
                for (const auto& [asid, asinfo] : cur_st.as_refs) st.as_refs[asid] = asinfo;
                for (const auto& [lid, linfo] : cur_st.local_vars) st.local_vars[lid] = linfo;
                for (const auto& [rv, rid] : cur_st.rq_vars) st.rq_vars[rv] = rid;
                for (const auto& [rid, rs] : cur_st.rq_states) {
                    auto it = st.rq_states.find(rid);
                    if (it == st.rq_states.end()) st.rq_states[rid] = rs;
                    else if (it->second != rs) it->second = bv_ite(ctx, 64, edge_cond, rs, it->second);
                }
                for (const auto& [mid, minf] : cur_st.rq_mats) st.rq_mats[mid] = minf;
                if (st.demoted != cur_st.demoted) {
                    st.demoted = bv_ite(ctx, 1, edge_cond, cur_st.demoted, st.demoted);
                }
                st.cond = merged;
                return;
            }
        }
        SpirvExecState ns;
        ns.block_idx = dst_idx;
        ns.cond = edge_cond;
        ns.demoted = cur_st.demoted;
        ns.vals = std::move(next_vals);
        ns.composites = std::move(next_comps);
        ns.chains = cur_st.chains;
        ns.img_refs = cur_st.img_refs;
        ns.sampler_refs = cur_st.sampler_refs;
        ns.as_refs = cur_st.as_refs;
        ns.local_vars = cur_st.local_vars;
        ns.local_slots = cur_st.local_slots;
        ns.rq_vars = cur_st.rq_vars;
        ns.rq_states = cur_st.rq_states;
        ns.rq_mats = cur_st.rq_mats;
        worklist.push_back(std::move(ns));
    };

    out_ret_val = 0;
    out_ret_comp.clear();
    BVNodeId seen_ret = bv_false(ctx);

    while (!worklist.empty()) {
        if (++sc.total_steps > sc.step_budget) {
            trace.supported = false;
            trace.error_msg = "SPIR-V symbolic execution exceeded block step budget";
            return false;
        }
        auto min_it = std::min_element(worklist.begin(), worklist.end(),
                                       [&](const SpirvExecState& a, const SpirvExecState& b) {
                                           size_t ra = cfg_loops.rpo_rank[a.block_idx];
                                           size_t rb = cfg_loops.rpo_rank[b.block_idx];
                                           return ra != rb ? ra < rb : a.block_idx < b.block_idx;
                                       });
        SpirvExecState cur = std::move(*min_it);
        worklist.erase(min_it);
        if (bv_node(ctx, cur.cond).op == BVOp::Const && bv_node(ctx, cur.cond).imm == 0) continue;

        for (auto ci = active_cutsets.begin(); ci != active_cutsets.end();) {
            bool alive = ci->second.loop->blocks.count(cur.block_idx) > 0;
            for (const auto& ws : worklist) {
                if (alive || ci->second.loop->blocks.count(ws.block_idx)) { alive = true; break; }
            }
            ci = alive ? std::next(ci) : active_cutsets.erase(ci);
        }
        if (env.inductive_loops && call_depth == 0 && !active_cutsets.count(cur.block_idx)) {
            auto lit = cfg_loops.by_header.find(cur.block_idx);
            if (lit != cfg_loops.by_header.end() && lit->second.single_entry) {
                GpuActiveLoopCutset cutset;
                SpirvLoopFork fork;
                if (try_prepare_spirv_loop_cutset(sc, fn, cur, lit->second, label_to_idx,
                                                  cutset_seq, cutset, fork)) {
                    active_cutsets[cur.block_idx] = std::move(cutset);
                    route_edge(fork.from_lbl, fork.body_lbl, fork.body_cond, fork.body_state);
                    route_edge(fork.from_lbl, fork.exit_lbl, fork.exit_cond, fork.exit_state);
                    continue;
                }
            }
        }

        if (++total_visits[cur.block_idx] > max_const_visits ||
            sym_visits[cur.block_idx] >= max_sym_visits) {
            BVNodeId not_c = bv_un(ctx, BVOp::Not, 1, cur.cond);
            trace.completed = bv_bin(ctx, BVOp::And, 1, trace.completed, not_c);
            continue;
        }

        const spirv::Block& bb = fn.blocks[cur.block_idx];
        auto get_v = [&](spirv::Id id) -> BVNodeId {
            auto it = cur.vals.find(id);
            if (it != cur.vals.end()) return it->second;
            return bv_const(ctx, 32, 0);
        };

        for (const auto& inst : bb.insts) {
            if (gpu_term_budget_exceeded(ctx, sc.opts)) {
                trace.supported = false;
                trace.error_msg = kGpuTermBudgetMsg;
                return false;
            }
            if (inst.result && inst.type) minfo.value_types[inst.result] = inst.type;
            if (inst.op == spv::OpPhi || inst.op == spv::OpSelectionMerge || inst.op == spv::OpLoopMerge) {
                continue;
            }
            bool is_fl = false;
            uint32_t rw = inst.type ? spirv_type_width(mod, inst.type, &is_fl) : 32;
            const spirv::TypeInfo* rti = inst.type ? mod.type_info(inst.type) : nullptr;
            BVNodeId res = UINT32_MAX;

            switch (inst.op) {
            case spv::OpVariable: {
                if (!inst.operands.empty() && inst.operands[0].value == spv::StorageClassFunction) {
                    spirv::Id init_id = inst.operands.size() >= 2 ? inst.operands[1].value : 0u;
                    init_local_variable(sc, cur, inst.result, inst.type, init_id);
                }
                break;
            }
            case spv::OpUndef: {
                if (rti && rti->op == spv::OpTypeVector) {
                    uint32_t ew = spirv_type_width(mod, rti->elem);
                    cur.composites[inst.result] = std::vector<BVNodeId>(std::max(1u, rti->width), bv_const(ctx, ew, 0));
                } else {
                    res = bv_const(ctx, rw, 0);
                }
                break;
            }
            case spv::OpAccessChain:
            case spv::OpInBoundsAccessChain:
                handle_spirv_access_chain(sc, cur, inst, rti, res);
                if (!trace.supported) return false;
                break;
            case spv::OpConvertUToPtr:
                res = gpu_coerce_width(ctx, get_v(inst.operands[0].value), 64, false);
                break;
            case spv::OpConvertPtrToU:
                res = gpu_coerce_width(ctx, get_v(inst.operands[0].value), rw, false);
                break;
            case spv::OpLoad:
                handle_spirv_load(sc, cur, inst, rw, rti, res);
                if (!trace.supported) return false;
                break;
            case spv::OpStore:
                handle_spirv_store(sc, cur, inst);
                if (!trace.supported) return false;
                break;
            case spv::OpImageSampleExplicitLod:
                if (inst.operands.size() == 5) {
                    if (!handle_spirv_graphics_op(sc, cur, inst, rw, is_fl, rti, res)) return false;
                } else {
                    if (!handle_spirv_image_and_desc_op(sc, cur, inst, rw, is_fl, rti, res)) return false;
                }
                break;
            case spv::OpImageSampleImplicitLod:
            case spv::OpImageQuerySizeLod:
            case spv::OpImageQuerySize:
            case spv::OpImageQueryLevels:
            case spv::OpDemoteToHelperInvocation:
            case spv::OpIsHelperInvocationEXT:
            case spv::OpDPdx:
            case spv::OpDPdy:
            case spv::OpFwidth:
                if (!handle_spirv_graphics_op(sc, cur, inst, rw, is_fl, rti, res)) return false;
                break;
            case spv::OpImage:
            case spv::OpSampledImage:
            case spv::OpImageFetch:
            case spv::OpImageRead:
            case spv::OpImageWrite:
            case spv::OpArrayLength:
                if (!handle_spirv_image_and_desc_op(sc, cur, inst, rw, is_fl, rti, res)) return false;
                break;
            case spv::OpRayQueryInitializeKHR:
            case spv::OpRayQueryProceedKHR:
            case spv::OpRayQueryTerminateKHR:
            case spv::OpRayQueryConfirmIntersectionKHR:
            case spv::OpRayQueryGenerateIntersectionKHR:
            case spv::OpRayQueryGetIntersectionTypeKHR:
            case spv::OpRayQueryGetIntersectionTKHR:
            case spv::OpRayQueryGetIntersectionInstanceCustomIndexKHR:
            case spv::OpRayQueryGetIntersectionInstanceIdKHR:
            case spv::OpRayQueryGetIntersectionGeometryIndexKHR:
            case spv::OpRayQueryGetIntersectionPrimitiveIndexKHR:
            case spv::OpRayQueryGetIntersectionBarycentricsKHR:
            case spv::OpRayQueryGetIntersectionFrontFaceKHR:
            case spv::OpRayQueryGetIntersectionCandidateAABBOpaqueKHR:
            case spv::OpRayQueryGetIntersectionObjectRayOriginKHR:
            case spv::OpRayQueryGetIntersectionObjectRayDirectionKHR:
            case spv::OpRayQueryGetIntersectionObjectToWorldKHR:
            case spv::OpRayQueryGetIntersectionWorldToObjectKHR:
                if (!handle_spirv_ray_query_op(sc, cur, inst, rw, rti, res)) return false;
                break;
            case spv::OpCompositeExtract: {
                spirv::Id comp_id = inst.operands[0].value;
                uint32_t idx = inst.operands.size() >= 2 ? inst.operands[1].value : 0;
                if (auto mit = cur.rq_mats.find(comp_id); mit != cur.rq_mats.end()) {
                    if (idx > 3u || inst.operands.size() < 2 || inst.operands.size() > 3) {
                        trace.supported = false;
                        trace.error_msg = "Out-of-range or malformed OpCompositeExtract on RayQuery matrix";
                        return false;
                    }
                    const std::string pfx = mit->second.is_o2w ? "spirv_rq_o2w" : "spirv_rq_w2o";
                    BVNodeId col_node = bv_const(ctx, 32, idx);
                    if (inst.operands.size() == 3) {
                        const uint32_t row = inst.operands[2].value;
                        if (row > 2u) {
                            trace.supported = false;
                            trace.error_msg = "Out-of-range row in OpCompositeExtract on RayQuery matrix";
                            return false;
                        }
                        res = env.eval_uf(ctx, pfx + "_" + std::to_string(row),
                                          {mit->second.rq_state, mit->second.kind, col_node}, 32, true);
                    } else {
                        cur.composites[inst.result] = {
                            env.eval_uf(ctx, pfx + "_0", {mit->second.rq_state, mit->second.kind, col_node}, 32, true),
                            env.eval_uf(ctx, pfx + "_1", {mit->second.rq_state, mit->second.kind, col_node}, 32, true),
                            env.eval_uf(ctx, pfx + "_2", {mit->second.rq_state, mit->second.kind, col_node}, 32, true),
                        };
                    }
                } else if (cur.composites.count(comp_id) && idx < cur.composites[comp_id].size()) {
                    res = cur.composites[comp_id][idx];
                }
                break;
            }
            case spv::OpCompositeConstruct: {
                std::vector<BVNodeId> elems;
                for (const auto& op : inst.operands) elems.push_back(get_v(op.value));
                cur.composites[inst.result] = std::move(elems);
                break;
            }
            case spv::OpCompositeInsert: {
                if (inst.operands.size() >= 3) {
                    std::vector<BVNodeId> elems = cur.composites.count(inst.operands[1].value)
                        ? cur.composites[inst.operands[1].value] : std::vector<BVNodeId>{};
                    uint32_t idx = inst.operands[2].value;
                    if (idx >= elems.size()) elems.resize(idx + 1, bv_const(ctx, 32, 0));
                    elems[idx] = get_v(inst.operands[0].value);
                    cur.composites[inst.result] = std::move(elems);
                }
                break;
            }
            case spv::OpVectorShuffle: {
                if (inst.operands.size() >= 2) {
                    const auto empty = std::vector<BVNodeId>{};
                    const auto& v0 = cur.composites.count(inst.operands[0].value) ? cur.composites[inst.operands[0].value] : empty;
                    const auto& v1 = cur.composites.count(inst.operands[1].value) ? cur.composites[inst.operands[1].value] : empty;
                    std::vector<BVNodeId> out_v;
                    for (size_t k = 2; k < inst.operands.size(); ++k) {
                        uint32_t sel = inst.operands[k].value;
                        if (sel < v0.size()) out_v.push_back(v0[sel]);
                        else if (sel != UINT32_MAX && sel - v0.size() < v1.size()) out_v.push_back(v1[sel - v0.size()]);
                        else out_v.push_back(bv_const(ctx, 32, 0));
                    }
                    cur.composites[inst.result] = std::move(out_v);
                }
                break;
            }
            case spv::OpVectorTimesScalar: {
                if (inst.operands.size() >= 2 && cur.composites.count(inst.operands[0].value)) {
                    const auto& v = cur.composites[inst.operands[0].value];
                    BVNodeId s = get_v(inst.operands[1].value);
                    uint32_t ew = v.empty() ? 32u : ctx.width(v[0]);
                    s = gpu_coerce_width(ctx, s, ew);
                    std::vector<BVNodeId> out_v;
                    out_v.reserve(v.size());
                    for (BVNodeId ev : v) out_v.push_back(env.eval_uf(ctx, "fp_mul", {ev, s}, ew, true));
                    cur.composites[inst.result] = std::move(out_v);
                }
                break;
            }
            case spv::OpDot: {
                if (inst.operands.size() >= 2 && cur.composites.count(inst.operands[0].value) &&
                    cur.composites.count(inst.operands[1].value)) {
                    const auto& va = cur.composites[inst.operands[0].value];
                    const auto& vb = cur.composites[inst.operands[1].value];
                    std::vector<BVNodeId> args;
                    for (size_t k = 0; k < va.size() && k < vb.size(); ++k) {
                        args.push_back(va[k]);
                        args.push_back(vb[k]);
                    }
                    res = env.eval_uf(ctx, "gpu_dot", args, rw, true);
                } else {
                    res = env.eval_uf(ctx, "gpu_dot", {}, rw, true);
                }
                break;
            }
            case spv::OpIAdd:
            case spv::OpISub:
            case spv::OpIMul: {
                BVNodeId a = gpu_coerce_width(ctx, get_v(inst.operands[0].value), rw);
                BVNodeId b = gpu_coerce_width(ctx, get_v(inst.operands[1].value), rw);
                if (inst.op == spv::OpIAdd && rw == 64) {
                    res = gpu_add_addr64(ctx, a, b);
                } else if (inst.op == spv::OpIMul) {
                    res = gpu_mul_or_shl(ctx, rw, a, b);
                } else if (!env.forbid_solver_rewrites && inst.op == spv::OpISub && sc.safe_div_orig.count(b)) {
                    res = bv_bin(ctx, BVOp::SRem, rw, a, sc.safe_div_orig[b]);
                } else {
                    res = bv_bin(ctx, inst.op == spv::OpIAdd ? BVOp::Add : BVOp::Sub, rw, a, b);
                }
                if (!env.forbid_solver_rewrites && inst.op == spv::OpIMul && sc.safe_div_orig.count(a)) {
                    sc.safe_div_orig[res] = sc.safe_div_orig[a];
                }
                break;
            }
            case spv::OpUDiv:
            case spv::OpSDiv:
            case spv::OpUMod:
            case spv::OpSRem:
            case spv::OpSMod: {
                BVNodeId a = gpu_coerce_width(ctx, get_v(inst.operands[0].value), rw);
                BVNodeId b = gpu_coerce_width(ctx, get_v(inst.operands[1].value), rw);
                BVNodeId orig_d = b;
                if (!env.forbid_solver_rewrites && (inst.op == spv::OpSDiv || inst.op == spv::OpSRem || inst.op == spv::OpSMod)) {
                    const BVNode& bn = bv_node(ctx, b);
                    if (bn.op == BVOp::Ite && bv_node(ctx, bn.b).op == BVOp::Const && bv_node(ctx, bn.b).imm == 1) {
                        const BVNode& cn = bv_node(ctx, bn.a);
                        const uint64_t m1 = width_mask(rw);
                        const bool is_m1_guard =
                            cn.op == BVOp::Eq &&
                            ((cn.a == bn.c && bv_node(ctx, cn.b).op == BVOp::Const && bv_node(ctx, cn.b).imm == m1) ||
                             (cn.b == bn.c && bv_node(ctx, cn.a).op == BVOp::Const && bv_node(ctx, cn.a).imm == m1));
                        if (is_m1_guard) orig_d = bn.c;
                    }
                }
                BVNodeId d_nz = bv_bin(ctx, BVOp::Ne, 1, orig_d, bv_const(ctx, rw, 0));
                trace.div_zero_safe = bv_bin(ctx, BVOp::And, 1, trace.div_zero_safe,
                    bv_bin(ctx, BVOp::Or, 1, bv_un(ctx, BVOp::Not, 1, cur.cond), d_nz));
                BVOp bop = (inst.op == spv::OpUDiv) ? BVOp::UDiv
                         : (inst.op == spv::OpSDiv) ? BVOp::SDiv
                         : (inst.op == spv::OpUMod) ? BVOp::URem : BVOp::SRem;
                res = bv_bin(ctx, bop, rw, a, orig_d);
                if (orig_d != b) sc.safe_div_orig[res] = orig_d;
                break;
            }
            case spv::OpUMulExtended: {
                BVNodeId a64 = bv_ext(ctx, false, 64, gpu_coerce_width(ctx, get_v(inst.operands[0].value), 32));
                BVNodeId b64 = bv_ext(ctx, false, 64, gpu_coerce_width(ctx, get_v(inst.operands[1].value), 32));
                BVNodeId prod = bv_bin(ctx, BVOp::Mul, 64, a64, b64);
                cur.composites[inst.result] = {bv_extract(ctx, 31, 0, prod), bv_extract(ctx, 63, 32, prod)};
                break;
            }
            case spv::OpSNegate:
                res = bv_un(ctx, BVOp::Neg, rw, gpu_coerce_width(ctx, get_v(inst.operands[0].value), rw));
                break;
            case spv::OpFNegate: {
                BVNodeId a = gpu_coerce_width(ctx, get_v(inst.operands[0].value), rw);
                res = bv_bin(ctx, BVOp::Xor, rw, a, bv_const(ctx, rw, 1ULL << (rw - 1)));
                break;
            }
            case spv::OpFAdd:
            case spv::OpFSub:
            case spv::OpFMul:
            case spv::OpFDiv:
            case spv::OpFRem: {
                if (rti && rti->op == spv::OpTypeVector &&
                    cur.composites.count(inst.operands[0].value) && cur.composites.count(inst.operands[1].value)) {
                    const auto& va = cur.composites[inst.operands[0].value];
                    const auto& vb = cur.composites[inst.operands[1].value];
                    const char* uf = (inst.op == spv::OpFAdd) ? "fp_add" : (inst.op == spv::OpFSub) ? "fp_sub"
                                   : (inst.op == spv::OpFMul) ? "fp_mul" : (inst.op == spv::OpFDiv) ? "fp_div" : "fp_rem";
                    uint32_t ew = va.empty() ? 32u : ctx.width(va[0]);
                    std::vector<BVNodeId> ov;
                    for (size_t k = 0; k < va.size() && k < vb.size(); ++k) {
                        ov.push_back(env.eval_uf(ctx, uf, {va[k], vb[k]}, ew, true));
                    }
                    cur.composites[inst.result] = std::move(ov);
                } else {
                    BVNodeId a = gpu_coerce_width(ctx, get_v(inst.operands[0].value), rw);
                    BVNodeId b = gpu_coerce_width(ctx, get_v(inst.operands[1].value), rw);
                    const char* uf = (inst.op == spv::OpFAdd) ? "fp_add" : (inst.op == spv::OpFSub) ? "fp_sub"
                                   : (inst.op == spv::OpFMul) ? "fp_mul" : (inst.op == spv::OpFDiv) ? "fp_div" : "fp_rem";
                    res = env.eval_uf(ctx, uf, {a, b}, rw, true);
                }
                break;
            }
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
                uint32_t ow = ctx.width(a);
                BVNodeId b = gpu_coerce_width(ctx, get_v(inst.operands[1].value), ow);
                BVOp cop = (inst.op == spv::OpIEqual || inst.op == spv::OpLogicalEqual) ? BVOp::Eq
                         : (inst.op == spv::OpINotEqual || inst.op == spv::OpLogicalNotEqual) ? BVOp::Ne
                         : (inst.op == spv::OpSLessThan) ? BVOp::Slt : (inst.op == spv::OpSLessThanEqual) ? BVOp::Sle
                         : (inst.op == spv::OpSGreaterThan) ? BVOp::Sgt : (inst.op == spv::OpSGreaterThanEqual) ? BVOp::Sge
                         : (inst.op == spv::OpULessThan) ? BVOp::Ult : (inst.op == spv::OpULessThanEqual) ? BVOp::Ule
                         : (inst.op == spv::OpUGreaterThan) ? BVOp::Ugt : BVOp::Uge;
                res = bv_bin(ctx, cop, 1, a, b);
                break;
            }
            case spv::OpIsNan:
            case spv::OpIsInf:
                res = env.eval_uf(ctx, inst.op == spv::OpIsNan ? "fp_isnan" : "fp_isinf",
                                  {get_v(inst.operands[0].value)}, 1, false);
                break;
            case spv::OpOrdered:
            case spv::OpUnordered:
            case spv::OpFOrdEqual:
            case spv::OpFUnordEqual:
            case spv::OpFUnordNotEqual:
            case spv::OpFOrdNotEqual:
            case spv::OpFOrdLessThan:
            case spv::OpFUnordLessThan:
            case spv::OpFOrdLessThanEqual:
            case spv::OpFUnordLessThanEqual:
            case spv::OpFOrdGreaterThan:
            case spv::OpFUnordGreaterThan:
            case spv::OpFOrdGreaterThanEqual:
            case spv::OpFUnordGreaterThanEqual: {
                BVNodeId a = get_v(inst.operands[0].value);
                BVNodeId b = gpu_coerce_width(ctx, get_v(inst.operands[1].value), ctx.width(a));
                const char* cname = (inst.op == spv::OpFOrdEqual || inst.op == spv::OpFUnordEqual) ? "fp_cmp_eq"
                                  : (inst.op == spv::OpFUnordNotEqual || inst.op == spv::OpFOrdNotEqual) ? "fp_cmp_ne"
                                  : (inst.op == spv::OpFOrdLessThan || inst.op == spv::OpFUnordLessThan) ? "fp_cmp_slt"
                                  : (inst.op == spv::OpFOrdLessThanEqual || inst.op == spv::OpFUnordLessThanEqual) ? "fp_cmp_sle"
                                  : (inst.op == spv::OpFOrdGreaterThan || inst.op == spv::OpFUnordGreaterThan) ? "fp_cmp_sgt"
                                  : (inst.op == spv::OpOrdered || inst.op == spv::OpUnordered) ? "fp_cmp_ord" : "fp_cmp_sge";
                res = env.eval_uf(ctx, cname, {a, b}, 1, false);
                break;
            }
            case spv::OpSelect: {
                BVNodeId c = gpu_coerce_width(ctx, get_v(inst.operands[0].value), 1);
                if (rti && rti->op == spv::OpTypeVector &&
                    cur.composites.count(inst.operands[1].value) && cur.composites.count(inst.operands[2].value)) {
                    const auto& tv = cur.composites[inst.operands[1].value];
                    const auto& fv = cur.composites[inst.operands[2].value];
                    std::vector<BVNodeId> ov;
                    for (size_t k = 0; k < tv.size() && k < fv.size(); ++k) {
                        ov.push_back(bv_ite(ctx, ctx.width(tv[k]), c, tv[k], fv[k]));
                    }
                    cur.composites[inst.result] = std::move(ov);
                } else {
                    BVNodeId tv = gpu_coerce_width(ctx, get_v(inst.operands[1].value), rw);
                    BVNodeId fv = gpu_coerce_width(ctx, get_v(inst.operands[2].value), rw);
                    if (!env.forbid_solver_rewrites &&
                        (bv_node(ctx, fv).op == BVOp::SDiv || bv_node(ctx, fv).op == BVOp::SRem)) {
                        const BVNode& fn = bv_node(ctx, fv);
                        const BVNode& cn = bv_node(ctx, c);
                        const uint64_t m1 = width_mask(rw);
                        const bool cond_is_d_m1 =
                            cn.op == BVOp::Eq &&
                            ((cn.a == fn.b && bv_node(ctx, cn.b).op == BVOp::Const && bv_node(ctx, cn.b).imm == m1) ||
                             (cn.b == fn.b && bv_node(ctx, cn.a).op == BVOp::Const && bv_node(ctx, cn.a).imm == m1));
                        const bool tv_matches = (fn.op == BVOp::SRem)
                            ? (bv_node(ctx, tv).op == BVOp::Const && bv_node(ctx, tv).imm == 0)
                            : ((bv_node(ctx, tv).op == BVOp::Neg && bv_node(ctx, tv).a == fn.a) ||
                               (bv_node(ctx, tv).op == BVOp::Sub && bv_node(ctx, bv_node(ctx, tv).a).op == BVOp::Const &&
                                bv_node(ctx, bv_node(ctx, tv).a).imm == 0 && bv_node(ctx, tv).b == fn.a));
                        if (cond_is_d_m1 && tv_matches) {
                            res = fv;
                            break;
                        }
                    }
                    if (rw > 1 && bv_node(ctx, tv).op == BVOp::Const && bv_node(ctx, fv).op == BVOp::Const &&
                        bv_node(ctx, tv).imm == 1 && bv_node(ctx, fv).imm == 0) {
                        res = bv_ext(ctx, false, rw, c);
                    } else {
                        res = bv_ite(ctx, rw, c, tv, fv);
                    }
                }
                break;
            }
            case spv::OpSConvert:
                res = gpu_coerce_width(ctx, get_v(inst.operands[0].value), rw, true);
                break;
            case spv::OpUConvert:
                res = gpu_coerce_width(ctx, get_v(inst.operands[0].value), rw, false);
                break;
            case spv::OpBitcast: {
                spirv::Id src_id = inst.operands[0].value;
                if (rti && rti->op == spv::OpTypeVector) {
                    auto cit = cur.composites.find(src_id);
                    const uint32_t dst_ew = spirv_type_width(mod, rti->elem);
                    bool lanes_ok = (cit != cur.composites.end() && cit->second.size() == rti->width);
                    if (lanes_ok) {
                        for (BVNodeId el : cit->second) {
                            if (ctx.width(el) != dst_ew) { lanes_ok = false; break; }
                        }
                    }
                    if (lanes_ok) {
                        cur.composites[inst.result] = cit->second;
                    } else {
                        trace.supported = false;
                        trace.error_msg = "Unsupported vector OpBitcast lane layout in SPIR-V tracer";
                        return false;
                    }
                } else if ((!rti || rti->op != spv::OpTypeVector) && rw == 32 &&
                    cur.composites.count(src_id) && cur.composites[src_id].size() == 2) {
                    const auto& sv = cur.composites[src_id];
                    BVNodeId lo = gpu_coerce_width(ctx, sv[0], 32);
                    BVNodeId hi = gpu_coerce_width(ctx, sv[1], 32);
                    if (bv_node(ctx, hi).op == BVOp::Const && bv_node(ctx, hi).imm == 0) {
                        res = lo;
                    } else {
                        BVNodeId lo16 = bv_bin(ctx, BVOp::And, 32, lo, bv_const(ctx, 32, 0xFFFFu));
                        BVNodeId hi16 = bv_bin(ctx, BVOp::Shl, 32,
                                               bv_bin(ctx, BVOp::And, 32, hi, bv_const(ctx, 32, 0xFFFFu)),
                                               bv_const(ctx, 32, 16));
                        res = bv_bin(ctx, BVOp::Or, 32, lo16, hi16);
                    }
                } else {
                    res = gpu_coerce_width(ctx, get_v(src_id), rw, false);
                }
                break;
            }
            case spv::OpConvertSToF:
                res = env.eval_uf(ctx, "cvt_sitofp", {get_v(inst.operands[0].value)}, rw, true);
                break;
            case spv::OpConvertUToF:
                res = env.eval_uf(ctx, "cvt_uitofp", {get_v(inst.operands[0].value)}, rw, true);
                break;
            case spv::OpConvertFToS:
                res = env.eval_uf(ctx, "cvt_fptosi", {get_v(inst.operands[0].value)}, rw, false);
                break;
            case spv::OpConvertFToU:
                res = env.eval_uf(ctx, "cvt_fptoui", {get_v(inst.operands[0].value)}, rw, false);
                break;
            case spv::OpFConvert:
                if (rti && rti->op == spv::OpTypeVector &&
                    spirv_type_width(sc.mod, rti->elem, nullptr) == 16 &&
                    cur.composites.count(inst.operands[0].value)) {
                    const auto& sv = cur.composites[inst.operands[0].value];
                    std::vector<BVNodeId> ov;
                    ov.reserve(sv.size());
                    for (BVNodeId el : sv) {
                        if (bv_node(ctx, el).op == BVOp::Const && bv_node(ctx, el).imm == 0) {
                            ov.push_back(bv_const(ctx, 32, 0));
                        } else {
                            ov.push_back(env.eval_uf(ctx, "gpu_f32_to_f16",
                                                     {gpu_coerce_width(ctx, el, 32)}, 32, false));
                        }
                    }
                    cur.composites[inst.result] = std::move(ov);
                } else {
                    res = env.eval_uf(ctx, rw == 64 ? "cvt_fpext" : "cvt_fptrunc",
                                      {get_v(inst.operands[0].value)}, rw, true);
                }
                break;
            case spv::OpExtInst:
                if (!handle_glsl_ext_inst(sc, cur, inst, rw, res)) {
                    trace.supported = false;
                    trace.error_msg = "Unsupported GLSL.std.450 ext inst in GPU SPIR-V tracer";
                    return false;
                }
                break;
            case spv::OpControlBarrier: {
                // C4: Validate execution scope, memory scope, and memory semantics rather than
                // treating any OpControlBarrier as a synchronizing workgroup barrier.
                if (inst.operands.size() < 3) {
                    trace.supported = false;
                    trace.error_msg = "Malformed OpControlBarrier with fewer than 3 operands";
                    return false;
                }
                const BVNode& es = bv_node(ctx, get_v(inst.operands[0].value));
                const BVNode& ms_scope = bv_node(ctx, get_v(inst.operands[1].value));
                const BVNode& ms = bv_node(ctx, get_v(inst.operands[2].value));
                if (es.op != BVOp::Const || ms_scope.op != BVOp::Const || ms.op != BVOp::Const) {
                    trace.supported = false;
                    trace.error_msg = "Non-constant OpControlBarrier scope or memory semantics";
                    return false;
                }
                const uint32_t exec_scope = static_cast<uint32_t>(es.imm);
                const uint32_t mem_scope = static_cast<uint32_t>(ms_scope.imm);
                const uint32_t mem_sem = static_cast<uint32_t>(ms.imm);
                const bool has_sync_sem =
                    (mem_sem & (spv::MemorySemanticsAcquireReleaseMask |
                                spv::MemorySemanticsSequentiallyConsistentMask)) != 0;
                const bool has_wg_mem = (mem_sem & spv::MemorySemanticsWorkgroupMemoryMask) != 0;
                const bool mem_scope_wg_or_wider =
                    mem_scope == static_cast<uint32_t>(spv::ScopeWorkgroup) ||
                    mem_scope == static_cast<uint32_t>(spv::ScopeDevice) ||
                    mem_scope == static_cast<uint32_t>(spv::ScopeCrossDevice);
                const bool mem_scope_sg_or_wider =
                    mem_scope_wg_or_wider ||
                    mem_scope == static_cast<uint32_t>(spv::ScopeSubgroup);
                if ((exec_scope == static_cast<uint32_t>(spv::ScopeWorkgroup) ||
                     exec_scope == static_cast<uint32_t>(spv::ScopeDevice)) &&
                    mem_scope_wg_or_wider && has_sync_sem && has_wg_mem) {
                    trace.barriers.push_back({cur.cond, bv_const(ctx, 32, 0), false, sc.barrier_seq++});
                } else if (exec_scope == static_cast<uint32_t>(spv::ScopeSubgroup) &&
                           mem_scope_sg_or_wider && has_sync_sem) {
                    trace.barriers.push_back({cur.cond, bv_const(ctx, 32, 0), true, sc.barrier_seq++});
                } else if (env.forbid_solver_rewrites) {
                    trace.supported = false;
                    trace.error_msg = "Weak or insufficiently scoped OpControlBarrier in certified SPIR-V bundle";
                    return false;
                }
                break;
            }
            case spv::OpMemoryBarrier:
                // OpMemoryBarrier is a memory fence only, never a workgroup execution barrier.
                break;
            case spv::OpGroupNonUniformShuffle: {
                BVNodeId val32 = gpu_coerce_width(ctx, get_v(inst.operands[1].value), 32);
                BVNodeId src_lane = gpu_coerce_width(ctx, get_v(inst.operands[2].value), 32);
                trace.barriers.push_back({cur.cond, bv_const(ctx, 32, 0), true, sc.barrier_seq++});
                res = env.eval_uf(ctx, "gpu_shfl", {val32, src_lane}, 32, false);
                break;
            }
            case spv::OpGroupNonUniformElect:
                trace.barriers.push_back({cur.cond, bv_const(ctx, 32, 0), true, sc.barrier_seq++});
                res = env.eval_uf(ctx, "gpu_sg_elect", {env.raw_subgroup_lane}, 1, false);
                break;
            case spv::OpGroupNonUniformIAdd:
            case spv::OpGroupNonUniformFAdd:
            case spv::OpGroupNonUniformSMin:
            case spv::OpGroupNonUniformUMin:
            case spv::OpGroupNonUniformFMin:
            case spv::OpGroupNonUniformSMax:
            case spv::OpGroupNonUniformUMax:
            case spv::OpGroupNonUniformFMax: {
                trace.barriers.push_back({cur.cond, bv_const(ctx, 32, 0), true, sc.barrier_seq++});
                BVNodeId val = inst.operands.size() >= 3
                    ? gpu_coerce_width(ctx, get_v(inst.operands[2].value), rw)
                    : bv_const(ctx, rw, 0);
                res = env.eval_uf(ctx, "gpu_sg_red_" + std::to_string(inst.op), {val}, rw, is_fl);
                break;
            }
            case spv::OpAtomicIAdd:
            case spv::OpAtomicFAddEXT:
            case spv::OpAtomicSMin:
            case spv::OpAtomicUMin:
            case spv::OpAtomicSMax:
            case spv::OpAtomicUMax:
            case spv::OpAtomicExchange:
            case spv::OpAtomicAnd:
            case spv::OpAtomicOr:
            case spv::OpAtomicXor:
            case spv::OpAtomicCompareExchange:
                if (!handle_spirv_atomic(sc, cur, inst, rw, rti, res)) return false;
                break;
            case spv::OpFunctionCall:
                if (!handle_spirv_function_call(sc, cur, inst, call_depth, rw, is_fl, rti, res)) return false;
                break;
            case spv::OpBranch:
                route_edge(bb.label, inst.operands[0].value, cur.cond, cur);
                break;
            case spv::OpBranchConditional: {
                BVNodeId c1 = gpu_coerce_width(ctx, get_v(inst.operands[0].value), 1);
                BVNodeId t_cond = bv_bin(ctx, BVOp::And, 1, cur.cond, c1);
                BVNodeId f_cond = bv_bin(ctx, BVOp::And, 1, cur.cond, bv_un(ctx, BVOp::Not, 1, c1));
                const bool t_zero = (bv_node(ctx, t_cond).op == BVOp::Const && bv_node(ctx, t_cond).imm == 0);
                const bool f_zero = (bv_node(ctx, f_cond).op == BVOp::Const && bv_node(ctx, f_cond).imm == 0);
                if (!t_zero && !f_zero && is_loop_branch_block[cur.block_idx]) {
                    ++sym_visits[cur.block_idx];
                }
                route_edge(bb.label, inst.operands[1].value, t_cond, cur);
                route_edge(bb.label, inst.operands[2].value, f_cond, cur);
                break;
            }
            case spv::OpSwitch: {
                if (inst.operands.size() >= 2) {
                    BVNodeId sel = get_v(inst.operands[0].value);
                    uint32_t sw = ctx.width(sel);
                    spirv::Id def_lbl = inst.operands[1].value;
                    BVNodeId rem_cond = cur.cond;
                    for (size_t k = 2; k + 1 < inst.operands.size(); k += 2) {
                        uint32_t case_lit = inst.operands[k].value;
                        spirv::Id case_lbl = inst.operands[k + 1].value;
                        BVNodeId eq_c = bv_bin(ctx, BVOp::Eq, 1, sel, bv_const(ctx, sw, case_lit));
                        BVNodeId take = bv_bin(ctx, BVOp::And, 1, rem_cond, eq_c);
                        rem_cond = bv_bin(ctx, BVOp::And, 1, rem_cond, bv_un(ctx, BVOp::Not, 1, eq_c));
                        route_edge(bb.label, case_lbl, take, cur);
                    }
                    route_edge(bb.label, def_lbl, rem_cond, cur);
                }
                break;
            }
            case spv::OpReturn:
                if (call_depth == 0) {
                    trace.returned = bv_bin(ctx, BVOp::Or, 1, trace.returned, cur.cond);
                }
                if (out_local_slots) {
                    if (bv_node(ctx, seen_ret).op == BVOp::Const && bv_node(ctx, seen_ret).imm == 0) {
                        *out_local_slots = cur.local_slots;
                    } else {
                        merge_gpu_local_slots_sound(ctx, *out_local_slots, cur.local_slots, cur.cond, sc.dirty_local_bases);
                    }
                }
                if (out_demoted) {
                    if (bv_node(ctx, seen_ret).op == BVOp::Const && bv_node(ctx, seen_ret).imm == 0) {
                        *out_demoted = cur.demoted;
                    } else if (*out_demoted != cur.demoted) {
                        *out_demoted = bv_ite(ctx, 1, cur.cond, cur.demoted, *out_demoted);
                    }
                }
                seen_ret = bv_bin(ctx, BVOp::Or, 1, seen_ret, cur.cond);
                break;
            case spv::OpReturnValue:
                if (call_depth == 0) {
                    trace.returned = bv_bin(ctx, BVOp::Or, 1, trace.returned, cur.cond);
                }
                if (out_local_slots) {
                    if (bv_node(ctx, seen_ret).op == BVOp::Const && bv_node(ctx, seen_ret).imm == 0) {
                        *out_local_slots = cur.local_slots;
                    } else {
                        merge_gpu_local_slots_sound(ctx, *out_local_slots, cur.local_slots, cur.cond, sc.dirty_local_bases);
                    }
                }
                if (out_demoted) {
                    if (bv_node(ctx, seen_ret).op == BVOp::Const && bv_node(ctx, seen_ret).imm == 0) {
                        *out_demoted = cur.demoted;
                    } else if (*out_demoted != cur.demoted) {
                        *out_demoted = bv_ite(ctx, 1, cur.cond, cur.demoted, *out_demoted);
                    }
                }
                if (!inst.operands.empty()) {
                    spirv::Id rvid = inst.operands[0].value;
                    if (cur.composites.count(rvid)) {
                        const auto& rc = cur.composites[rvid];
                        if (out_ret_comp.empty()) out_ret_comp = rc;
                        else {
                            for (size_t c = 0; c < rc.size() && c < out_ret_comp.size(); ++c) {
                                out_ret_comp[c] = bv_ite(ctx, ctx.width(rc[c]), cur.cond, rc[c], out_ret_comp[c]);
                            }
                        }
                    } else {
                        BVNodeId rv = get_v(rvid);
                        out_ret_val = (out_ret_val == 0)
                            ? rv : bv_ite(ctx, ctx.width(rv), cur.cond, rv, out_ret_val);
                    }
                }
                seen_ret = bv_bin(ctx, BVOp::Or, 1, seen_ret, cur.cond);
                break;
            case spv::OpUnreachable:
                trace.trapped = bv_bin(ctx, BVOp::Or, 1, trace.trapped, cur.cond);
                break;
            case spv::OpNop:
            case spv::OpFunctionEnd:
                break;
            default:
                trace.supported = false;
                trace.error_msg = "Unsupported SPIR-V opcode in GPU tracer: " + std::to_string(inst.op);
                return false;
            }
            if (inst.result && res != UINT32_MAX) {
                cur.vals[inst.result] = res;
            }
        }
    }
    return true;
}

} // namespace spirv_detail

GpuExecTrace execute_gpu_spirv(
    BVContext& ctx,
    const spirv::Module& mod,
    GpuSymEnv& env,
    const EquivOptions& opts) {
    GpuExecTrace trace;
    trace.completed = bv_true(ctx);
    trace.trapped = bv_false(ctx);
    trace.returned = bv_false(ctx);
    trace.domain_assumption = bv_true(ctx);
    trace.div_zero_safe = bv_true(ctx);

    const spirv::Function* entry_fn = find_spirv_entry_function(mod);
    if (!entry_fn || entry_fn->blocks.empty()) {
        trace.supported = false;
        trace.error_msg = "SPIR-V module has no entry function or blocks";
        return trace;
    }

    SpirvModuleInfo minfo;
    collect_spirv_module_info(ctx, mod, env, trace, minfo);
    if (!trace.supported) return trace;

    SpirvExecState init;
    init.block_idx = 0;
    init.cond = bv_true(ctx);
    init.demoted = bv_false(ctx);
    init.vals = minfo.global_vals;
    init.composites = minfo.global_composites;

    SpirvExecContext sc{ctx, mod, env, opts, minfo, trace, {}, {}, {}, 0u, 0u, 0u};
    sc.step_budget = std::max<uint32_t>(
        opts.max_paths * 32u,
        static_cast<uint32_t>(entry_fn->blocks.size()) * (opts.loop_unroll_bound + 4u) * 8u);

    BVNodeId dummy_ret = 0;
    std::vector<BVNodeId> dummy_comp;
    execute_spirv_function_body(sc, *entry_fn, std::move(init), 0u, dummy_ret, dummy_comp);
    return trace;
}

} // namespace brass::verify
