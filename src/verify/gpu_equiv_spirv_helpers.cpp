#include "gpu_equiv_spirv_internal.hpp"
#include <algorithm>
#include <cstring>

namespace brass::verify::spirv_detail {

uint32_t spirv_type_width(const spirv::Module& mod, spirv::Id type_id, bool* out_is_float) {
    if (out_is_float) *out_is_float = false;
    const spirv::TypeInfo* ti = mod.type_info(type_id);
    if (!ti) return 32;
    if (ti->op == spv::OpTypeBool) return 1;
    if (ti->op == spv::OpTypeInt) return ti->width ? ti->width : 32;
    if (ti->op == spv::OpTypeFloat) {
        if (out_is_float) *out_is_float = true;
        return ti->width ? ti->width : 32;
    }
    if (ti->op == spv::OpTypeVector) {
        uint32_t ew = spirv_type_width(mod, ti->elem, out_is_float);
        return ew * std::max(1u, ti->width);
    }
    if (ti->op == spv::OpTypePointer) return 64;
    return 32;
}

uint32_t spirv_leaf_elem_bytes(const spirv::Module& mod, spirv::Id type_id) {
    spirv::Id cur = type_id;
    for (int d = 0; d < 8 && cur != 0; ++d) {
        const spirv::TypeInfo* ti = mod.type_info(cur);
        if (!ti) break;
        if (ti->op == spv::OpTypeArray || ti->op == spv::OpTypeRuntimeArray) {
            cur = ti->elem;
            continue;
        }
        if (ti->op == spv::OpTypeVector) {
            uint32_t bw = spirv_type_width(mod, ti->elem, nullptr) * std::max(1u, ti->width);
            return std::max(1u, bw / 8u);
        }
        break;
    }
    return std::max(1u, spirv_type_width(mod, cur, nullptr) / 8u);
}

uint32_t SpirvModuleInfo::resolve_array_dim(BVContext& ctx, spirv::Id ty_id, const spirv::TypeInfo* ati) const {
    if (!ati) return 1u;
    if (ati->width > 0) return ati->width;
    auto alit = array_len_id.find(ty_id);
    if (alit != array_len_id.end()) {
        auto gvit = global_vals.find(alit->second);
        if (gvit != global_vals.end() && bv_node(ctx, gvit->second).op == BVOp::Const) {
            return static_cast<uint32_t>(bv_node(ctx, gvit->second).imm);
        }
    }
    return 256u;
}

const spirv::Function* find_spirv_entry_function(const spirv::Module& mod) {
    if (mod.functions.empty()) return nullptr;
    for (const auto& ep : mod.entry_points) {
        if (ep.model == spv::ExecutionModelGLCompute) {
            for (const auto& fn : mod.functions) {
                if (fn.id == ep.function && !fn.blocks.empty()) return &fn;
            }
        }
    }
    if (!mod.entry_points.empty()) {
        spirv::Id first_ep = mod.entry_points[0].function;
        for (const auto& fn : mod.functions) {
            if (fn.id == first_ep && !fn.blocks.empty()) return &fn;
        }
    }
    for (const auto& fn : mod.functions) {
        if (!fn.blocks.empty()) return &fn;
    }
    return &mod.functions[0];
}

void collect_spirv_module_info(
    BVContext& ctx,
    const spirv::Module& mod,
    GpuSymEnv& env,
    GpuExecTrace& trace,
    SpirvModuleInfo& out) {
    for (const auto& fn : mod.functions) {
        if (fn.id != 0) out.fn_by_id[fn.id] = &fn;
    }
    for (const auto& ann : mod.annotations) {
        if (ann.op == spv::OpDecorate && ann.operands.size() >= 3) {
            spirv::Id target = ann.operands[0].value;
            uint32_t dec = ann.operands[1].value;
            uint32_t val = ann.operands[2].value;
            if (dec == spv::DecorationBuiltIn) out.builtin_map[target] = val;
            else if (dec == spv::DecorationSpecId) out.spec_id_map[target] = val;
            else if (dec == spv::DecorationLocation) out.location_map[target] = val;
            else if (dec == spv::DecorationArrayStride) out.array_strides[target] = val;
        } else if (ann.op == spv::OpMemberDecorate && ann.operands.size() >= 4 &&
                   ann.operands[2].value == spv::DecorationOffset) {
            uint64_t key = (static_cast<uint64_t>(ann.operands[0].value) << 32) | ann.operands[1].value;
            out.member_offsets[key] = ann.operands[3].value;
        }
    }

    for (const auto& g : mod.globals) {
        if (g.result && g.type) out.value_types[g.result] = g.type;
        if (g.op == spv::OpTypeStruct) {
            std::vector<spirv::Id> mems;
            for (const auto& op : g.operands) mems.push_back(op.value);
            out.struct_members[g.result] = std::move(mems);
        } else if (g.op == spv::OpVariable && !g.operands.empty() &&
                   g.operands[0].value == spv::StorageClassPushConstant) {
            const spirv::TypeInfo* pti = mod.type_info(g.type);
            if (pti && pti->op == spv::OpTypePointer) out.pc_struct_id = pti->elem;
        } else if (g.op == spv::OpTypeArray && g.operands.size() >= 2) {
            out.array_len_id[g.result] = g.operands[1].value;
        } else if (g.op == spv::OpSpecConstantComposite) {
            auto bit = out.builtin_map.find(g.result);
            if (bit != out.builtin_map.end() && bit->second == spv::BuiltInWorkgroupSize) {
                for (uint32_t axis = 0; axis < 3 && axis < g.operands.size(); ++axis) {
                    out.wg_size_spec_axis[g.operands[axis].value] = axis;
                }
            }
        }
    }

    if (env.param_vars.empty()) {
        std::vector<Type> inferred;
        if (out.pc_struct_id && out.struct_members.count(out.pc_struct_id)) {
            for (spirv::Id mt : out.struct_members[out.pc_struct_id]) {
                bool is_fl = false;
                uint32_t w = spirv_type_width(mod, mt, &is_fl);
                if (is_fl) inferred.push_back(w == 64 ? Type::f64() : Type::f32());
                else inferred.push_back(w == 64 ? Type::ptr() : Type::i32());
            }
        }
        if (env.coord_bounds == 0) {
            init_gpu_sym_env(ctx, env, inferred);
        } else {
            for (size_t i = 0; i < inferred.size(); ++i) {
                uint32_t w = gpu_type_bv_width(inferred[i]);
                env.param_vars.push_back(ctx.make_var("gpu_param_" + std::to_string(i), w ? w : 64));
            }
            env.param_types = inferred;
        }
    }

    for (const auto& g : mod.globals) {
        switch (g.op) {
        case spv::OpConstant: {
            uint32_t w = spirv_type_width(mod, g.type);
            uint64_t bits = g.operands.empty() ? 0ULL : g.operands[0].value;
            if (w == 64 && g.operands.size() >= 2) {
                bits |= (static_cast<uint64_t>(g.operands[1].value) << 32);
            }
            out.global_vals[g.result] = bv_const(ctx, w, bits);
            break;
        }
        case spv::OpConstantTrue:
        case spv::OpSpecConstantTrue:
            out.global_vals[g.result] = bv_true(ctx);
            break;
        case spv::OpConstantFalse:
        case spv::OpSpecConstantFalse:
            out.global_vals[g.result] = bv_false(ctx);
            break;
        case spv::OpConstantNull:
        case spv::OpUndef: {
            const spirv::TypeInfo* gti = g.type ? mod.type_info(g.type) : nullptr;
            if (gti && gti->op == spv::OpTypeVector) {
                uint32_t ew = spirv_type_width(mod, gti->elem);
                out.global_composites[g.result] = std::vector<BVNodeId>(std::max(1u, gti->width), bv_const(ctx, ew, 0));
            } else {
                out.global_vals[g.result] = bv_const(ctx, spirv_type_width(mod, g.type), 0);
            }
            break;
        }
        case spv::OpSpecConstant: {
            auto axis_it = out.wg_size_spec_axis.find(g.result);
            if (axis_it != out.wg_size_spec_axis.end() && axis_it->second < 3) {
                out.global_vals[g.result] = env.ntid[axis_it->second];
            } else {
                uint32_t w = spirv_type_width(mod, g.type);
                uint64_t bits = g.operands.empty() ? 0ULL : g.operands[0].value;
                if (w == 64 && g.operands.size() >= 2) {
                    bits |= (static_cast<uint64_t>(g.operands[1].value) << 32);
                }
                out.global_vals[g.result] = bv_const(ctx, w, bits);
            }
            break;
        }
        case spv::OpSpecConstantOp: {
            if (!g.operands.empty()) {
                auto inner = static_cast<spv::Op>(g.operands[0].value);
                uint32_t rw = spirv_type_width(mod, g.type);
                auto gv = [&](size_t idx, uint32_t fallback_w = 32) -> BVNodeId {
                    if (idx < g.operands.size()) {
                        auto it = out.global_vals.find(g.operands[idx].value);
                        if (it != out.global_vals.end()) return it->second;
                    }
                    return bv_const(ctx, fallback_w, 0);
                };
                if (inner == spv::OpLogicalNot) {
                    out.global_vals[g.result] = bv_un(ctx, BVOp::Not, 1, gpu_coerce_width(ctx, gv(1, 1), 1));
                } else if (inner == spv::OpLogicalAnd || inner == spv::OpLogicalOr) {
                    BVNodeId a = gpu_coerce_width(ctx, gv(1, 1), 1);
                    BVNodeId b = gpu_coerce_width(ctx, gv(2, 1), 1);
                    out.global_vals[g.result] = bv_bin(ctx, inner == spv::OpLogicalAnd ? BVOp::And : BVOp::Or, 1, a, b);
                } else if (inner == spv::OpSelect) {
                    BVNodeId c = gpu_coerce_width(ctx, gv(1, 1), 1);
                    BVNodeId tv = gpu_coerce_width(ctx, gv(2, rw), rw);
                    BVNodeId fv = gpu_coerce_width(ctx, gv(3, rw), rw);
                    out.global_vals[g.result] = bv_ite(ctx, rw, c, tv, fv);
                } else if (inner == spv::OpIEqual || inner == spv::OpINotEqual ||
                           inner == spv::OpULessThan || inner == spv::OpUGreaterThan ||
                           inner == spv::OpULessThanEqual || inner == spv::OpUGreaterThanEqual ||
                           inner == spv::OpSLessThan || inner == spv::OpSGreaterThan ||
                           inner == spv::OpSLessThanEqual || inner == spv::OpSGreaterThanEqual) {
                    BVNodeId a = gv(1);
                    BVNodeId b = gpu_coerce_width(ctx, gv(2, ctx.width(a)), ctx.width(a));
                    BVOp cop = (inner == spv::OpIEqual) ? BVOp::Eq : (inner == spv::OpINotEqual) ? BVOp::Ne
                             : (inner == spv::OpSLessThan) ? BVOp::Slt : (inner == spv::OpSLessThanEqual) ? BVOp::Sle
                             : (inner == spv::OpSGreaterThan) ? BVOp::Sgt : (inner == spv::OpSGreaterThanEqual) ? BVOp::Sge
                             : (inner == spv::OpULessThan) ? BVOp::Ult : (inner == spv::OpULessThanEqual) ? BVOp::Ule
                             : (inner == spv::OpUGreaterThan) ? BVOp::Ugt : BVOp::Uge;
                    out.global_vals[g.result] = bv_bin(ctx, cop, 1, a, b);
                } else if (inner == spv::OpIAdd || inner == spv::OpISub || inner == spv::OpIMul ||
                           inner == spv::OpUDiv || inner == spv::OpUMod ||
                           inner == spv::OpShiftLeftLogical || inner == spv::OpShiftRightLogical) {
                    BVNodeId a = gpu_coerce_width(ctx, gv(1, rw), rw);
                    BVNodeId b = gpu_coerce_width(ctx, gv(2, rw), rw);
                    BVOp bop = (inner == spv::OpIAdd) ? BVOp::Add : (inner == spv::OpISub) ? BVOp::Sub
                             : (inner == spv::OpIMul) ? BVOp::Mul : (inner == spv::OpUDiv) ? BVOp::UDiv
                             : (inner == spv::OpUMod) ? BVOp::URem : (inner == spv::OpShiftLeftLogical) ? BVOp::Shl
                             : BVOp::LShr;
                    out.global_vals[g.result] = bv_bin(ctx, bop, rw, a, b);
                } else {
                    out.global_vals[g.result] = bv_const(ctx, rw, 0);
                }
            }
            break;
        }
        case spv::OpConstantComposite:
        case spv::OpSpecConstantComposite: {
            auto bit = out.builtin_map.find(g.result);
            if (bit != out.builtin_map.end() && bit->second == spv::BuiltInWorkgroupSize) {
                out.global_composites[g.result] = {env.ntid[0], env.ntid[1], env.ntid[2]};
            } else {
                std::vector<BVNodeId> parts;
                for (const auto& op : g.operands) {
                    parts.push_back(out.global_vals.count(op.value) ? out.global_vals[op.value] : bv_const(ctx, 32, 0));
                }
                out.global_composites[g.result] = std::move(parts);
            }
            break;
        }
        case spv::OpVariable: {
            uint32_t sc = g.operands.empty() ? 0 : g.operands[0].value;
            if (sc == spv::StorageClassInput) {
                uint32_t bi = out.builtin_map.count(g.result) ? out.builtin_map[g.result] : UINT32_MAX;
                if (bi == spv::BuiltInLocalInvocationId) {
                    out.var_composites[g.result] = {env.tid[0], env.tid[1], env.tid[2]};
                } else if (bi == spv::BuiltInWorkgroupId) {
                    out.var_composites[g.result] = {env.ctaid[0], env.ctaid[1], env.ctaid[2]};
                } else if (bi == spv::BuiltInNumWorkgroups) {
                    out.var_composites[g.result] = {env.nctaid[0], env.nctaid[1], env.nctaid[2]};
                } else if (bi == spv::BuiltInGlobalInvocationId) {
                    out.var_composites[g.result] = {env.global_tid[0], env.global_tid[1], env.global_tid[2]};
                } else if (bi == spv::BuiltInWorkgroupSize) {
                    out.var_composites[g.result] = {env.ntid[0], env.ntid[1], env.ntid[2]};
                } else if (bi == spv::BuiltInSubgroupLocalInvocationId) {
                    out.var_scalars[g.result] = env.raw_subgroup_lane;
                } else if (bi == spv::BuiltInSubgroupId) {
                    out.var_scalars[g.result] = bv_bin(ctx, BVOp::LShr, 32, env.tid[0], bv_const(ctx, 32, 5));
                } else if (bi == spv::BuiltInNumSubgroups) {
                    out.var_scalars[g.result] = bv_bin(
                        ctx, BVOp::LShr, 32,
                        bv_bin(ctx, BVOp::Add, 32, env.ntid[0], bv_const(ctx, 32, 31)),
                        bv_const(ctx, 32, 5));
                } else if (bi == spv::BuiltInVertexIndex) {
                    out.var_scalars[g.result] = env.eval_uf(ctx, "spirv_vertex_index", {}, 32, false);
                } else if (bi == spv::BuiltInInstanceIndex) {
                    out.var_scalars[g.result] = env.eval_uf(ctx, "spirv_instance_index", {}, 32, false);
                } else if (bi == spv::BuiltInFragCoord) {
                    out.var_composites[g.result] = {
                        env.eval_uf(ctx, "spirv_frag_coord", {bv_const(ctx, 32, 0)}, 32, true),
                        env.eval_uf(ctx, "spirv_frag_coord", {bv_const(ctx, 32, 1)}, 32, true),
                        env.eval_uf(ctx, "spirv_frag_coord", {bv_const(ctx, 32, 2)}, 32, true),
                        env.eval_uf(ctx, "spirv_frag_coord", {bv_const(ctx, 32, 3)}, 32, true)};
                } else if (out.location_map.count(g.result)) {
                    uint32_t loc = out.location_map[g.result];
                    out.var_composites[g.result] = {
                        env.eval_uf(ctx, "spirv_stage_in", {bv_const(ctx, 32, loc), bv_const(ctx, 32, 0)}, 32, true),
                        env.eval_uf(ctx, "spirv_stage_in", {bv_const(ctx, 32, loc), bv_const(ctx, 32, 1)}, 32, true),
                        env.eval_uf(ctx, "spirv_stage_in", {bv_const(ctx, 32, loc), bv_const(ctx, 32, 2)}, 32, true),
                        env.eval_uf(ctx, "spirv_stage_in", {bv_const(ctx, 32, loc), bv_const(ctx, 32, 3)}, 32, true)};
                }
            } else if (sc == spv::StorageClassOutput) {
                uint32_t bi = out.builtin_map.count(g.result) ? out.builtin_map[g.result] : UINT32_MAX;
                if (bi == spv::BuiltInPosition) {
                    out.stage_out_base[g.result] = 0x6000000000000000ULL;
                } else if (out.location_map.count(g.result)) {
                    out.stage_out_base[g.result] =
                        0x6000000000001000ULL + static_cast<uint64_t>(out.location_map[g.result]) * 16ULL;
                }
            } else if (sc == spv::StorageClassPushConstant) {
                out.push_const_var = g.result;
            } else if (sc == spv::StorageClassWorkgroup) {
                uint32_t arr_idx = static_cast<uint32_t>(trace.shared_allocs.size());
                uint64_t total_cnt = 1;
                bool saw_array = false;
                uint32_t ebytes = 4;
                const spirv::TypeInfo* pti = mod.type_info(g.type);
                if (pti && pti->op == spv::OpTypePointer) {
                    out.workgroup_var_type[g.result] = pti->elem;
                    spirv::Id cur_ty = pti->elem;
                    for (int depth = 0; depth < 8 && cur_ty != 0; ++depth) {
                        const spirv::TypeInfo* ati = mod.type_info(cur_ty);
                        if (!ati || ati->op != spv::OpTypeArray) break;
                        saw_array = true;
                        uint32_t dim = std::max(1u, out.resolve_array_dim(ctx, cur_ty, ati));
                        total_cnt *= dim;
                        if (total_cnt > 0x0FFFFFFFULL) total_cnt = 0x0FFFFFFFULL;
                        cur_ty = ati->elem;
                    }
                    if (saw_array && cur_ty != 0) {
                        ebytes = std::max(1u, spirv_type_width(mod, cur_ty) / 8u);
                    }
                }
                uint32_t cnt = saw_array ? static_cast<uint32_t>(total_cnt) : 256u;
                uint64_t sym_base = kGpuSharedBase0 + static_cast<uint64_t>(arr_idx) * kGpuSharedStride;
                trace.shared_allocs.push_back({arr_idx, cnt, ebytes, sym_base});
                out.workgroup_var_idx[g.result] = arr_idx;
            } else if (sc == spv::StorageClassPrivate) {
                const spirv::TypeInfo* pti = mod.type_info(g.type);
                spirv::Id pointee = (pti && pti->op == spv::OpTypePointer) ? pti->elem : 0;
                uint64_t lbase = kGpuLocalBase0 + (out.next_local_id++ * kGpuSharedStride);
                out.private_vars[g.result] = {lbase, pointee, spirv_leaf_elem_bytes(mod, pointee)};
            }
            break;
        }
        default:
            break;
        }
    }
}

bool callee_is_pure_scalar(
    const spirv::Module& mod,
    const spirv::Function& fn,
    const SpirvModuleInfo& minfo,
    std::unordered_set<spirv::Id>& visiting) {
    if (!visiting.insert(fn.id).second) return false;
    for (const auto& inst : fn.params) {
        const spirv::TypeInfo* pti = inst.type ? mod.type_info(inst.type) : nullptr;
        if (pti && pti->op == spv::OpTypePointer) {
            visiting.erase(fn.id);
            return false;
        }
    }
    for (const auto& bb : fn.blocks) {
        for (const auto& inst : bb.insts) {
            if (inst.op == spv::OpControlBarrier || inst.op == spv::OpMemoryBarrier ||
                inst.op == spv::OpAtomicIAdd || inst.op == spv::OpAtomicFAddEXT ||
                inst.op == spv::OpAtomicSMin || inst.op == spv::OpAtomicUMin ||
                inst.op == spv::OpAtomicSMax || inst.op == spv::OpAtomicUMax ||
                inst.op == spv::OpAtomicExchange || inst.op == spv::OpConvertUToPtr ||
                inst.op == spv::OpCooperativeMatrixLoadKHR || inst.op == spv::OpCooperativeMatrixStoreKHR) {
                visiting.erase(fn.id);
                return false;
            }
            uint32_t opv = static_cast<uint32_t>(inst.op);
            if (opv >= static_cast<uint32_t>(spv::OpGroupNonUniformElect) &&
                opv <= static_cast<uint32_t>(spv::OpGroupNonUniformQuadSwap)) {
                visiting.erase(fn.id);
                return false;
            }
            if ((inst.op == spv::OpAccessChain || inst.op == spv::OpInBoundsAccessChain) &&
                !inst.operands.empty()) {
                spirv::Id base = inst.operands[0].value;
                if (minfo.workgroup_var_idx.count(base) || minfo.stage_out_base.count(base)) {
                    visiting.erase(fn.id);
                    return false;
                }
                const spirv::TypeInfo* rti = inst.type ? mod.type_info(inst.type) : nullptr;
                if (rti && rti->op == spv::OpTypePointer &&
                    (rti->storage == spv::StorageClassPhysicalStorageBuffer ||
                     rti->storage == spv::StorageClassStorageBuffer ||
                     rti->storage == spv::StorageClassWorkgroup)) {
                    visiting.erase(fn.id);
                    return false;
                }
            }
            if (inst.op == spv::OpFunctionCall && !inst.operands.empty()) {
                auto fit = minfo.fn_by_id.find(inst.operands[0].value);
                if (fit == minfo.fn_by_id.end() ||
                    !callee_is_pure_scalar(mod, *fit->second, minfo, visiting)) {
                    visiting.erase(fn.id);
                    return false;
                }
            }
        }
    }
    visiting.erase(fn.id);
    return true;
}

void init_local_variable(
    SpirvExecContext& sc,
    SpirvExecState& cur,
    spirv::Id var_id,
    spirv::Id ptr_ty_id,
    spirv::Id init_id) {
    const spirv::TypeInfo* pti = sc.mod.type_info(ptr_ty_id);
    spirv::Id pointee = (pti && pti->op == spv::OpTypePointer) ? pti->elem : 0;
    uint32_t ebytes = spirv_leaf_elem_bytes(sc.mod, pointee);
    uint64_t lbase = kGpuLocalBase0 + (sc.minfo.next_local_id++ * kGpuSharedStride);
    cur.local_vars[var_id] = {lbase, pointee, ebytes};
    if (init_id == 0) return;
    if (auto cit = cur.composites.find(init_id); cit != cur.composites.end()) {
        for (size_t k = 0; k < cit->second.size(); ++k) {
            cur.local_slots[lbase + static_cast<uint64_t>(k) * ebytes] = cit->second[k];
        }
    } else if (auto vit = cur.vals.find(init_id); vit != cur.vals.end()) {
        cur.local_slots[lbase] = vit->second;
    }
}

bool handle_glsl_ext_inst(
    SpirvExecContext& sc,
    SpirvExecState& cur,
    const spirv::Inst& inst,
    uint32_t rw,
    BVNodeId& out_res) {
    if (inst.operands.size() < 3) return false;
    BVContext& ctx = sc.ctx;
    GpuSymEnv& env = sc.env;
    auto get_v = [&](spirv::Id id) -> BVNodeId {
        auto it = cur.vals.find(id);
        return (it != cur.vals.end()) ? it->second : bv_const(ctx, 32, 0);
    };
    uint32_t glsl_op = inst.operands[1].value;
    spirv::Id arg0_id = inst.operands[2].value;
    BVNodeId a0 = get_v(arg0_id);

    switch (glsl_op) {
    case GLSLstd450Fma:
        out_res = env.eval_uf(ctx, "fp_fma", {
            gpu_coerce_width(ctx, a0, rw),
            gpu_coerce_width(ctx, get_v(inst.operands[3].value), rw),
            gpu_coerce_width(ctx, get_v(inst.operands[4].value), rw)}, rw, true);
        return true;
    case GLSLstd450Sqrt:       out_res = env.eval_uf(ctx, "gpu_sqrt", {gpu_coerce_width(ctx, a0, rw)}, rw, true); return true;
    case GLSLstd450InverseSqrt: out_res = env.eval_uf(ctx, "gpu_rsqrt", {gpu_coerce_width(ctx, a0, rw)}, rw, true); return true;
    case GLSLstd450Floor:      out_res = env.eval_uf(ctx, "gpu_floor", {gpu_coerce_width(ctx, a0, rw)}, rw, true); return true;
    case GLSLstd450Ceil:       out_res = env.eval_uf(ctx, "gpu_ceil", {gpu_coerce_width(ctx, a0, rw)}, rw, true); return true;
    case GLSLstd450Round:
    case GLSLstd450RoundEven:  out_res = env.eval_uf(ctx, "gpu_round", {gpu_coerce_width(ctx, a0, rw)}, rw, true); return true;
    case GLSLstd450Trunc:      out_res = env.eval_uf(ctx, "gpu_trunc", {gpu_coerce_width(ctx, a0, rw)}, rw, true); return true;
    case GLSLstd450FAbs:
        out_res = bv_bin(ctx, BVOp::And, rw, gpu_coerce_width(ctx, a0, rw), bv_const(ctx, rw, ~(1ULL << (rw - 1))));
        return true;
    case GLSLstd450SAbs: {
        BVNodeId x = gpu_coerce_width(ctx, a0, rw, true);
        BVNodeId neg = bv_un(ctx, BVOp::Neg, rw, x);
        BVNodeId is_neg = bv_bin(ctx, BVOp::Slt, 1, x, bv_const(ctx, rw, 0));
        out_res = bv_ite(ctx, rw, is_neg, neg, x);
        return true;
    }
    case GLSLstd450SMin:
    case GLSLstd450SMax:
    case GLSLstd450UMin:
    case GLSLstd450UMax: {
        bool is_signed = (glsl_op == GLSLstd450SMin || glsl_op == GLSLstd450SMax);
        bool is_min = (glsl_op == GLSLstd450SMin || glsl_op == GLSLstd450UMin);
        BVNodeId a = gpu_coerce_width(ctx, a0, rw, is_signed);
        BVNodeId b = gpu_coerce_width(ctx, get_v(inst.operands[3].value), rw, is_signed);
        BVOp cmp = is_min ? (is_signed ? BVOp::Slt : BVOp::Ult) : (is_signed ? BVOp::Sgt : BVOp::Ugt);
        out_res = bv_ite(ctx, rw, bv_bin(ctx, cmp, 1, a, b), a, b);
        return true;
    }
    case GLSLstd450SClamp:
    case GLSLstd450UClamp: {
        if (inst.operands.size() < 5) return false;
        bool is_signed = (glsl_op == GLSLstd450SClamp);
        BVNodeId x = gpu_coerce_width(ctx, a0, rw, is_signed);
        BVNodeId lo = gpu_coerce_width(ctx, get_v(inst.operands[3].value), rw, is_signed);
        BVNodeId hi = gpu_coerce_width(ctx, get_v(inst.operands[4].value), rw, is_signed);
        BVOp gt_op = is_signed ? BVOp::Sgt : BVOp::Ugt;
        BVOp lt_op = is_signed ? BVOp::Slt : BVOp::Ult;
        BVNodeId max_lo = bv_ite(ctx, rw, bv_bin(ctx, gt_op, 1, x, lo), x, lo);
        out_res = bv_ite(ctx, rw, bv_bin(ctx, lt_op, 1, max_lo, hi), max_lo, hi);
        return true;
    }
    case GLSLstd450NMin:
    case GLSLstd450FMin:
        out_res = env.eval_uf(ctx, "gpu_fmin", {gpu_coerce_width(ctx, a0, rw), gpu_coerce_width(ctx, get_v(inst.operands[3].value), rw)}, rw, true);
        return true;
    case GLSLstd450NMax:
    case GLSLstd450FMax:
        out_res = env.eval_uf(ctx, "gpu_fmax", {gpu_coerce_width(ctx, a0, rw), gpu_coerce_width(ctx, get_v(inst.operands[3].value), rw)}, rw, true);
        return true;
    case GLSLstd450Sin:  out_res = env.eval_uf(ctx, "gpu_sin", {gpu_coerce_width(ctx, a0, rw)}, rw, true); return true;
    case GLSLstd450Cos:  out_res = env.eval_uf(ctx, "gpu_cos", {gpu_coerce_width(ctx, a0, rw)}, rw, true); return true;
    case GLSLstd450Exp2: out_res = env.eval_uf(ctx, "gpu_ex2", {gpu_coerce_width(ctx, a0, rw)}, rw, true); return true;
    case GLSLstd450Log2: out_res = env.eval_uf(ctx, "gpu_lg2", {gpu_coerce_width(ctx, a0, rw)}, rw, true); return true;
    case GLSLstd450Exp:  out_res = env.eval_uf(ctx, "gpu_exp", {gpu_coerce_width(ctx, a0, rw)}, rw, true); return true;
    case GLSLstd450Log:  out_res = env.eval_uf(ctx, "gpu_log", {gpu_coerce_width(ctx, a0, rw)}, rw, true); return true;
    case GLSLstd450Tanh: out_res = env.eval_uf(ctx, "gpu_tanh", {gpu_coerce_width(ctx, a0, rw)}, rw, true); return true;
    case GLSLstd450FSign: out_res = env.eval_uf(ctx, "gpu_sign", {gpu_coerce_width(ctx, a0, rw)}, rw, true); return true;
    case GLSLstd450Fract: out_res = env.eval_uf(ctx, "gpu_fract", {gpu_coerce_width(ctx, a0, rw)}, rw, true); return true;
    case GLSLstd450Pow:
        out_res = env.eval_uf(ctx, "gpu_pow", {gpu_coerce_width(ctx, a0, rw), gpu_coerce_width(ctx, get_v(inst.operands[3].value), rw)}, rw, true);
        return true;
    case GLSLstd450Ldexp:
        out_res = env.eval_uf(ctx, "gpu_ldexp", {gpu_coerce_width(ctx, a0, rw), gpu_coerce_width(ctx, get_v(inst.operands[3].value), 32, true)}, rw, true);
        return true;
    case GLSLstd450FrexpStruct: {
        BVNodeId sig = env.eval_uf(ctx, "gpu_frexp_sig", {gpu_coerce_width(ctx, a0, 32)}, 32, true);
        BVNodeId exp_v = env.eval_uf(ctx, "gpu_frexp_exp", {gpu_coerce_width(ctx, a0, 32)}, 32, false);
        cur.composites[inst.result] = {sig, exp_v};
        return true;
    }
    case GLSLstd450Step:
        out_res = env.eval_uf(ctx, "gpu_step", {
            gpu_coerce_width(ctx, a0, rw),
            gpu_coerce_width(ctx, get_v(inst.operands[3].value), rw)}, rw, true);
        return true;
    case GLSLstd450FClamp:
    case GLSLstd450NClamp:
        out_res = env.eval_uf(ctx, "gpu_clamp", {
            gpu_coerce_width(ctx, a0, rw),
            gpu_coerce_width(ctx, get_v(inst.operands[3].value), rw),
            gpu_coerce_width(ctx, get_v(inst.operands[4].value), rw)}, rw, true);
        return true;
    case GLSLstd450FMix:
        out_res = env.eval_uf(ctx, "gpu_mix", {
            gpu_coerce_width(ctx, a0, rw),
            gpu_coerce_width(ctx, get_v(inst.operands[3].value), rw),
            gpu_coerce_width(ctx, get_v(inst.operands[4].value), rw)}, rw, true);
        return true;
    case GLSLstd450SmoothStep:
        out_res = env.eval_uf(ctx, "gpu_smoothstep", {
            gpu_coerce_width(ctx, a0, rw),
            gpu_coerce_width(ctx, get_v(inst.operands[3].value), rw),
            gpu_coerce_width(ctx, get_v(inst.operands[4].value), rw)}, rw, true);
        return true;
    case GLSLstd450UnpackHalf2x16: {
        BVNodeId lo = env.eval_uf(ctx, "gpu_f16_to_f32", {gpu_coerce_width(ctx, a0, 32)}, 32, true);
        cur.composites[inst.result] = {lo, bv_const(ctx, 32, 0)};
        return true;
    }
    case GLSLstd450PackHalf2x16: {
        BVNodeId elem0 = cur.composites.count(arg0_id) && !cur.composites[arg0_id].empty()
            ? cur.composites[arg0_id][0] : a0;
        out_res = env.eval_uf(ctx, "gpu_f32_to_f16", {gpu_coerce_width(ctx, elem0, 32)}, 32, false);
        return true;
    }
    default:
        return false;
    }
}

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
    for (size_t bi : loop.blocks) {
        for (const auto& inst : fn.blocks[bi].insts) {
            if (inst.op == spv::OpAccessChain || inst.op == spv::OpInBoundsAccessChain) {
                if (!inst.operands.empty() && inst.result) {
                    spirv::Id bptr = inst.operands[0].value;
                    auto pit = ptr_root.find(bptr);
                    ptr_root[inst.result] = (pit != ptr_root.end()) ? pit->second : bptr;
                }
            } else if (inst.op == spv::OpFunctionCall) {
                return false;
            } else if (inst.op == spv::OpStore ||
                       (inst.op >= spv::OpAtomicLoad && inst.op <= spv::OpAtomicXor)) {
                if (inst.op == spv::OpAtomicLoad || inst.operands.empty()) continue;
                spirv::Id ptr_id = inst.operands[0].value;
                spirv::Id root = ptr_root.count(ptr_id) ? ptr_root[ptr_id] : ptr_id;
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
    BVNodeId inv_body = build_loop_iv_invariant(ctx, matched.dir, init_val, iv_body);
    BVNodeId inv_exit = build_loop_iv_invariant(ctx, matched.dir, init_val, iv_exit);

    out_fork.body_cond = bv_bin(ctx, BVOp::And, 1, cur.cond, bv_bin(ctx, BVOp::And, 1, inv_body, guard_body));
    out_fork.exit_cond = bv_bin(ctx, BVOp::And, 1, cur.cond, bv_bin(ctx, BVOp::And, 1, inv_exit, guard_exit));
    out_cutset.loop = &loop;
    out_cutset.iv_key = iv_phi.id;
    out_cutset.iv_width = iv_phi.w;
    out_cutset.dir = matched.dir;
    out_cutset.init_val = init_val;
    out_cutset.entry_cond = cur.cond;
    out_cutset.label = fn.name + "@bb" + std::to_string(cur.block_idx);
    return true;
}

} // namespace brass::verify::spirv_detail
