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
    if (!ati) return 0u;
    if (ati->width > 0) return ati->width;
    auto alit = array_len_id.find(ty_id);
    if (alit != array_len_id.end()) {
        auto gvit = global_vals.find(alit->second);
        if (gvit != global_vals.end() && bv_node(ctx, gvit->second).op == BVOp::Const) {
            const uint64_t v = bv_node(ctx, gvit->second).imm;
            if (v <= 0x0FFFFFFFULL) return static_cast<uint32_t>(v);
        }
    }
    return 0u;
}

const spirv::Function* find_spirv_entry_function(const spirv::Module& mod) {
    if (mod.functions.empty()) return nullptr;
    for (const auto& ep : mod.entry_points) {
        if (ep.model == spv::ExecutionModelGLCompute ||
            ep.model == spv::ExecutionModelVertex ||
            ep.model == spv::ExecutionModelFragment) {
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
        if (ann.op == spv::OpDecorate && ann.operands.size() >= 2) {
            spirv::Id target = ann.operands[0].value;
            uint32_t dec = ann.operands[1].value;
            if (dec == spv::DecorationBlock) {
                out.block_structs.insert(target);
            } else if (dec == spv::DecorationFlat) {
                out.flat_vars.insert(target);
            } else if (dec == spv::DecorationNoPerspective) {
                out.nopersp_vars.insert(target);
            } else if (ann.operands.size() >= 3) {
                uint32_t val = ann.operands[2].value;
                if (dec == spv::DecorationBuiltIn) out.builtin_map[target] = val;
                else if (dec == spv::DecorationSpecId) out.spec_id_map[target] = val;
                else if (dec == spv::DecorationLocation) out.location_map[target] = val;
                else if (dec == spv::DecorationArrayStride) out.array_strides[target] = val;
                else if (dec == spv::DecorationDescriptorSet) out.desc_set_map[target] = val;
                else if (dec == spv::DecorationBinding) out.desc_binding_map[target] = val;
            }
        } else if (ann.op == spv::OpMemberDecorate && ann.operands.size() >= 4 &&
                   ann.operands[2].value == spv::DecorationOffset) {
            uint64_t key = (static_cast<uint64_t>(ann.operands[0].value) << 32) | ann.operands[1].value;
            out.member_offsets[key] = ann.operands[3].value;
        }
    }

    for (const auto& g : mod.globals) {
        if (g.result && g.type) out.value_types[g.result] = g.type;
        if (g.op == spv::OpTypeInt && g.operands.size() >= 2 &&
            g.operands[0].value == 32u && g.operands[1].value == 1u) {
            out.signed_i32_types.insert(g.result);
        }
        if (g.op == spv::OpTypeStruct) {
            std::vector<spirv::Id> mems;
            for (const auto& op : g.operands) mems.push_back(op.value);
            out.struct_members[g.result] = std::move(mems);
        } else if (g.op == spv::OpTypeImage && g.operands.size() >= 7) {
            const spirv::Id sampled_ty = g.operands[0].value;
            const uint32_t dim_raw = g.operands[1].value;
            const uint32_t depth = g.operands[2].value;
            const uint32_t arrayed = g.operands[3].value;
            const uint32_t ms = g.operands[4].value;
            const uint32_t sampled = g.operands[5].value;
            const uint32_t fmt = g.operands[6].value;
            uint32_t dim_bits = UINT32_MAX;
            if (dim_raw == static_cast<uint32_t>(spv::Dim1D)) dim_bits = 0u;
            else if (dim_raw == static_cast<uint32_t>(spv::Dim2D)) dim_bits = 1u;
            else if (dim_raw == static_cast<uint32_t>(spv::Dim3D)) dim_bits = 2u;
            else if (dim_raw == static_cast<uint32_t>(spv::DimCube)) dim_bits = 3u;
            bool is_fl = false;
            const uint32_t sw = spirv_type_width(mod, sampled_ty, &is_fl);
            const spirv::TypeInfo* sti = mod.type_info(sampled_ty);
            const bool valid_scalar = sti && ((sti->op == spv::OpTypeFloat && sw == 32u) ||
                                              (sti->op == spv::OpTypeInt && sw == 32u));
            if (dim_bits <= 3u && (sampled == 1u || sampled == 2u) && valid_scalar &&
                depth <= 1u && arrayed <= 1u && ms <= 1u && fmt <= 0xFFu) {
                const uint32_t scalar_bits = is_fl ? 0u : 1u;
                const uint32_t dsig = dim_bits |
                                      (arrayed ? 4u : 0u) |
                                      (depth ? 8u : 0u) |
                                      (scalar_bits << 4) |
                                      (ms ? 64u : 0u) |
                                      (sampled == 2u ? (fmt << 8) : 0u) |
                                      (sampled << 16);
                const uint32_t ncoords = ((dim_bits == 0u) ? 1u : (dim_bits == 1u ? 2u : 3u)) + arrayed;
                out.img_type_info[g.result] = {0u, 0u, dsig, ncoords, sampled};
            }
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
            out.const_ids.insert(g.result);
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
            out.const_ids.insert(g.result);
            [[fallthrough]];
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
            out.const_ids.insert(g.result);
            [[fallthrough]];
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
                } else if (bi == spv::BuiltInVertexIndex || bi == spv::BuiltInInstanceIndex) {
                    const spirv::TypeInfo* pti = mod.type_info(g.type);
                    const spirv::TypeInfo* eti = (pti && pti->op == spv::OpTypePointer) ? mod.type_info(pti->elem) : nullptr;
                    if (!eti || eti->op != spv::OpTypeInt || eti->width != 32u) {
                        trace.supported = false;
                        trace.error_msg = "BuiltInVertexIndex/InstanceIndex must be 32-bit int";
                        return;
                    }
                    out.var_scalars[g.result] = env.eval_uf(
                        ctx, bi == spv::BuiltInVertexIndex ? "spirv_vertex_index" : "spirv_instance_index", {}, 32, false);
                } else if (bi == spv::BuiltInFragCoord) {
                    const spirv::TypeInfo* pti = mod.type_info(g.type);
                    const spirv::TypeInfo* eti = (pti && pti->op == spv::OpTypePointer) ? mod.type_info(pti->elem) : nullptr;
                    const spirv::TypeInfo* cti = (eti && eti->op == spv::OpTypeVector) ? mod.type_info(eti->elem) : nullptr;
                    if (!eti || eti->op != spv::OpTypeVector || eti->width != 4u ||
                        !cti || cti->op != spv::OpTypeFloat || cti->width != 32u) {
                        trace.supported = false;
                        trace.error_msg = "BuiltInFragCoord must be vec4<f32>";
                        return;
                    }
                    out.var_composites[g.result] = {
                        env.eval_uf(ctx, "spirv_frag_coord", {bv_const(ctx, 32, 0)}, 32, true),
                        env.eval_uf(ctx, "spirv_frag_coord", {bv_const(ctx, 32, 1)}, 32, true),
                        env.eval_uf(ctx, "spirv_frag_coord", {bv_const(ctx, 32, 2)}, 32, true),
                        env.eval_uf(ctx, "spirv_frag_coord", {bv_const(ctx, 32, 3)}, 32, true)};
                } else if (bi == spv::BuiltInFrontFacing) {
                    const spirv::TypeInfo* pti = mod.type_info(g.type);
                    const spirv::TypeInfo* eti = (pti && pti->op == spv::OpTypePointer) ? mod.type_info(pti->elem) : nullptr;
                    if (!eti || eti->op != spv::OpTypeBool) {
                        trace.supported = false;
                        trace.error_msg = "BuiltInFrontFacing must be bool";
                        return;
                    }
                    out.var_scalars[g.result] = env.eval_uf(ctx, "spirv_front_facing", {}, 1, false);
                } else if (out.location_map.count(g.result)) {
                    const uint32_t loc = out.location_map[g.result];
                    if (loc > 1023u) {
                        trace.supported = false;
                        trace.error_msg = "Stage input Location exceeds 1023 in SPIR-V tracer";
                        return;
                    }
                    const bool is_flat = out.flat_vars.count(g.result) != 0;
                    const bool is_nopersp = out.nopersp_vars.count(g.result) != 0;
                    if (is_flat && is_nopersp) {
                        trace.supported = false;
                        trace.error_msg = "Conflicting Flat and NoPerspective decorations on stage input";
                        return;
                    }
                    uint32_t interp = 0u;
                    if (env.stage == GpuShaderStage::Fragment) {
                        if (is_flat) interp = 1u;
                        else if (is_nopersp) interp = 2u;
                    }
                    const spirv::TypeInfo* pti = mod.type_info(g.type);
                    const spirv::Id pointee = (pti && pti->op == spv::OpTypePointer) ? pti->elem : 0;
                    const spirv::TypeInfo* eti = pointee ? mod.type_info(pointee) : nullptr;
                    auto is_valid_32 = [](const spirv::TypeInfo* t, bool& out_int) -> bool {
                        if (!t) return false;
                        if (t->op == spv::OpTypeInt && t->width == 32u) { out_int = true; return true; }
                        if (t->op == spv::OpTypeFloat && t->width == 32u) { out_int = false; return true; }
                        return false;
                    };
                    if (eti && eti->op == spv::OpTypeVector) {
                        bool elem_int = false;
                        if (eti->width < 2u || eti->width > 4u || !is_valid_32(mod.type_info(eti->elem), elem_int)) {
                            trace.supported = false;
                            trace.error_msg = "Unsupported stage input vector element type or width";
                            return;
                        }
                        std::vector<BVNodeId> lanes;
                        lanes.reserve(eti->width);
                        for (uint32_t c = 0; c < eti->width; ++c) {
                            lanes.push_back(env.eval_uf(
                                ctx, "spirv_stage_in",
                                {bv_const(ctx, 32, loc), bv_const(ctx, 32, c), bv_const(ctx, 32, interp),
                                 bv_const(ctx, 32, elem_int ? 1u : 0u), bv_const(ctx, 32, eti->width)},
                                32, !elem_int));
                        }
                        out.var_composites[g.result] = std::move(lanes);
                    } else {
                        bool scalar_int = false;
                        if (!is_valid_32(eti, scalar_int)) {
                            trace.supported = false;
                            trace.error_msg = "Unsupported stage input scalar type in SPIR-V tracer";
                            return;
                        }
                        out.var_scalars[g.result] = env.eval_uf(
                            ctx, "spirv_stage_in",
                            {bv_const(ctx, 32, loc), bv_const(ctx, 32, 0), bv_const(ctx, 32, interp),
                             bv_const(ctx, 32, scalar_int ? 1u : 0u), bv_const(ctx, 32, 1u)},
                            32, !scalar_int);
                    }
                }
            } else if (sc == spv::StorageClassOutput) {
                uint32_t bi = out.builtin_map.count(g.result) ? out.builtin_map[g.result] : UINT32_MAX;
                const spirv::TypeInfo* pti = mod.type_info(g.type);
                const spirv::Id pointee = (pti && pti->op == spv::OpTypePointer) ? pti->elem : 0;
                const spirv::TypeInfo* eti = pointee ? mod.type_info(pointee) : nullptr;
                if (bi == spv::BuiltInPosition) {
                    const spirv::TypeInfo* cti = (eti && eti->op == spv::OpTypeVector) ? mod.type_info(eti->elem) : nullptr;
                    if (!eti || eti->op != spv::OpTypeVector || eti->width != 4u ||
                        !cti || cti->op != spv::OpTypeFloat || cti->width != 32u) {
                        trace.supported = false;
                        trace.error_msg = "BuiltInPosition must be vec4<f32>";
                        return;
                    }
                    out.stage_out_base[g.result] = {0x6000000000000000ULL, 4u};
                } else if (bi == spv::BuiltInFragDepth) {
                    if (!eti || eti->op != spv::OpTypeFloat || eti->width != 32u) {
                        trace.supported = false;
                        trace.error_msg = "BuiltInFragDepth must be f32";
                        return;
                    }
                    out.stage_out_base[g.result] = {0x6000000000000010ULL, 1u};
                } else if (out.location_map.count(g.result)) {
                    const uint32_t loc = out.location_map[g.result];
                    if (loc > 1023u) {
                        trace.supported = false;
                        trace.error_msg = "Stage output Location exceeds 1023 in SPIR-V tracer";
                        return;
                    }
                    bool is_int = false;
                    uint32_t lanes = 1u;
                    if (eti && eti->op == spv::OpTypeVector) {
                        const spirv::TypeInfo* cti = mod.type_info(eti->elem);
                        if (eti->width < 2u || eti->width > 4u || !cti || cti->width != 32u ||
                            (cti->op != spv::OpTypeInt && cti->op != spv::OpTypeFloat)) {
                            trace.supported = false;
                            trace.error_msg = "Unsupported stage output vector type in SPIR-V tracer";
                            return;
                        }
                        lanes = eti->width;
                        is_int = (cti->op == spv::OpTypeInt);
                    } else if (eti && eti->width == 32u &&
                               (eti->op == spv::OpTypeInt || eti->op == spv::OpTypeFloat)) {
                        lanes = 1u;
                        is_int = (eti->op == spv::OpTypeInt);
                    } else {
                        trace.supported = false;
                        trace.error_msg = "Unsupported stage output scalar type in SPIR-V tracer";
                        return;
                    }
                    const uint64_t addr = 0x6000000000001000ULL +
                                          (static_cast<uint64_t>(loc) << 8) +
                                          (static_cast<uint64_t>(lanes & 7u) << 5) +
                                          (is_int ? 16ULL : 0ULL);
                    out.stage_out_base[g.result] = {addr, lanes};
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
            } else if (sc == spv::StorageClassStorageBuffer || sc == spv::StorageClassUniform) {
                const bool is_storage = (sc == spv::StorageClassStorageBuffer);
                auto sit_d = out.desc_set_map.find(g.result);
                auto bit_d = out.desc_binding_map.find(g.result);
                if (sit_d != out.desc_set_map.end() && bit_d != out.desc_binding_map.end() &&
                    sit_d->second <= 1023u && bit_d->second <= 1023u) {
                    const spirv::TypeInfo* pti = mod.type_info(g.type);
                    if (pti && pti->op == spv::OpTypePointer && out.block_structs.count(pti->elem)) {
                        const spirv::Id st_id = pti->elem;
                        auto sit = out.struct_members.find(st_id);
                        auto moit = out.member_offsets.find((static_cast<uint64_t>(st_id) << 32) | 0u);
                        if (sit != out.struct_members.end() && sit->second.size() == 1 &&
                            moit != out.member_offsets.end() && moit->second == 0u) {
                            const spirv::Id arr_ty = sit->second[0];
                            const spirv::TypeInfo* mti = mod.type_info(arr_ty);
                            const bool valid_arr = mti && (is_storage ? (mti->op == spv::OpTypeRuntimeArray)
                                                                      : (mti->op == spv::OpTypeArray));
                            if (valid_arr) {
                                uint32_t row_bytes = 0u;
                                const spirv::TypeInfo* eti = mod.type_info(mti->elem);
                                if (eti && (eti->op == spv::OpTypeInt || eti->op == spv::OpTypeFloat)) {
                                    if (eti->width == 32u) row_bytes = 4u;
                                    else if (eti->width == 64u) row_bytes = 8u;
                                } else if (eti && eti->op == spv::OpTypeVector && eti->width == 4u) {
                                    const spirv::TypeInfo* cti = mod.type_info(eti->elem);
                                    if (cti && (cti->op == spv::OpTypeInt || cti->op == spv::OpTypeFloat) &&
                                        cti->width == 32u) {
                                        row_bytes = 16u;
                                    }
                                }
                                auto asit = out.array_strides.find(arr_ty);
                                if (row_bytes != 0u && asit != out.array_strides.end() && asit->second == row_bytes) {
                                    out.desc_buf_vars[g.result] = {sit_d->second, bit_d->second, row_bytes, is_storage};
                                }
                            }
                        }
                    }
                }
            } else if (sc == spv::StorageClassUniformConstant) {
                auto sit_d = out.desc_set_map.find(g.result);
                auto bit_d = out.desc_binding_map.find(g.result);
                if (sit_d != out.desc_set_map.end() && bit_d != out.desc_binding_map.end() &&
                    sit_d->second <= 1023u && bit_d->second <= 1023u) {
                    const spirv::TypeInfo* pti = mod.type_info(g.type);
                    if (pti && pti->op == spv::OpTypePointer) {
                        spirv::Id img_ty = pti->elem;
                        const spirv::TypeInfo* eti = mod.type_info(img_ty);
                        if (eti && eti->op == spv::OpTypeSampler) {
                            out.desc_sampler_vars[g.result] = {sit_d->second, bit_d->second};
                        } else if (eti && eti->op == spv::OpTypeAccelerationStructureKHR) {
                            out.desc_as_vars[g.result] = {sit_d->second, bit_d->second};
                        } else {
                            const bool is_sampled_img = (eti && eti->op == spv::OpTypeSampledImage);
                            if (is_sampled_img) img_ty = eti->elem;
                            auto it = out.img_type_info.find(img_ty);
                            if (it != out.img_type_info.end() &&
                                (!is_sampled_img || it->second.sampled == 1u)) {
                                SpirvDescImgInfo info = it->second;
                                info.set = sit_d->second;
                                info.binding = bit_d->second;
                                info.is_combined = is_sampled_img;
                                info.from_combined = is_sampled_img;
                                info.sampler_set = is_sampled_img ? -1 : -2;
                                info.sampler_binding = is_sampled_img ? -1 : -2;
                                out.desc_img_vars[g.result] = info;
                            }
                        }
                    }
                }
            } else if (sc == spv::StorageClassPrivate) {
                const spirv::TypeInfo* pti = mod.type_info(g.type);
                spirv::Id pointee = (pti && pti->op == spv::OpTypePointer) ? pti->elem : 0;
                uint32_t ebytes = spirv_leaf_elem_bytes(mod, pointee);
                uint32_t bsz = ebytes;
                if (const spirv::TypeInfo* pte = mod.type_info(pointee); pte && pte->op == spv::OpTypeArray) {
                    const uint64_t dim = out.resolve_array_dim(ctx, pointee, pte);
                    const uint64_t prod = dim * static_cast<uint64_t>(ebytes);
                    bsz = (dim > 0u && prod <= kGpuSharedWindowHalf) ? static_cast<uint32_t>(prod) : 0u;
                }
                uint64_t lbase = kGpuLocalBase0 + (out.next_local_id++ * kGpuSharedStride);
                out.private_vars[g.result] = {lbase, pointee, ebytes, bsz};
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
                inst.op == spv::OpAtomicExchange || inst.op == spv::OpAtomicAnd ||
                inst.op == spv::OpAtomicOr || inst.op == spv::OpAtomicXor ||
                inst.op == spv::OpAtomicCompareExchange || inst.op == spv::OpImageRead ||
                inst.op == spv::OpImageWrite || inst.op == spv::OpConvertUToPtr ||
                inst.op == spv::OpCooperativeMatrixLoadKHR || inst.op == spv::OpCooperativeMatrixStoreKHR ||
                inst.op == spv::OpRayQueryInitializeKHR || inst.op == spv::OpRayQueryProceedKHR ||
                inst.op == spv::OpRayQueryTerminateKHR || inst.op == spv::OpRayQueryConfirmIntersectionKHR ||
                inst.op == spv::OpRayQueryGenerateIntersectionKHR ||
                inst.op == spv::OpDemoteToHelperInvocation || inst.op == spv::OpIsHelperInvocationEXT ||
                inst.op == spv::OpKill || inst.op == spv::OpTerminateInvocation) {
                visiting.erase(fn.id);
                return false;
            }
            if (inst.op == spv::OpStore && !inst.operands.empty()) {
                const spirv::Id dst = inst.operands[0].value;
                if (minfo.stage_out_base.count(dst) || minfo.workgroup_var_idx.count(dst) ||
                    minfo.private_vars.count(dst)) {
                    visiting.erase(fn.id);
                    return false;
                }
                auto tit = minfo.value_types.find(dst);
                const spirv::TypeInfo* pti = (tit != minfo.value_types.end()) ? mod.type_info(tit->second) : nullptr;
                if (!pti || pti->op != spv::OpTypePointer || pti->storage != spv::StorageClassFunction) {
                    visiting.erase(fn.id);
                    return false;
                }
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
    const spirv::TypeInfo* pte = sc.mod.type_info(pointee);
    if (pte && pte->op == spv::OpTypeRayQueryKHR) {
        const uint64_t rid = sc.minfo.next_local_id++;
        cur.rq_vars[var_id] = rid;
        cur.rq_states[rid] = bv_const(sc.ctx, 64, 0);
        return;
    }
    uint32_t ebytes = spirv_leaf_elem_bytes(sc.mod, pointee);
    uint32_t bsz = ebytes;
    if (pte && pte->op == spv::OpTypeArray) {
        const uint64_t dim = sc.minfo.resolve_array_dim(sc.ctx, pointee, pte);
        const uint64_t prod = dim * static_cast<uint64_t>(ebytes);
        bsz = (dim > 0u && prod <= kGpuSharedWindowHalf) ? static_cast<uint32_t>(prod) : 0u;
    } else if (pte && pte->op == spv::OpTypeVector) {
        bsz = std::max(1u, pte->width) * ebytes;
    }
    uint64_t lbase = kGpuLocalBase0 + (sc.minfo.next_local_id++ * kGpuSharedStride);
    cur.local_vars[var_id] = {lbase, pointee, ebytes, bsz};
    if (init_id == 0) return;
    if (auto cit = cur.composites.find(init_id); cit != cur.composites.end()) {
        for (size_t k = 0; k < cit->second.size(); ++k) {
            const uint64_t skey = lbase + static_cast<uint64_t>(k) * ebytes;
            cur.local_slots[skey] = cit->second[k];
            sc.sym_local_stores.push_back({cur.cond, bv_const(sc.ctx, 64, skey), ebytes, cit->second[k]});
        }
    } else if (auto vit = cur.vals.find(init_id); vit != cur.vals.end()) {
        cur.local_slots[lbase] = vit->second;
        sc.sym_local_stores.push_back({cur.cond, bv_const(sc.ctx, 64, lbase), ebytes, vit->second});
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
    case GLSLstd450Tan:  out_res = env.eval_uf(ctx, "gpu_tan", {gpu_coerce_width(ctx, a0, rw)}, rw, true); return true;
    case GLSLstd450Asin: out_res = env.eval_uf(ctx, "gpu_asin", {gpu_coerce_width(ctx, a0, rw)}, rw, true); return true;
    case GLSLstd450Acos: out_res = env.eval_uf(ctx, "gpu_acos", {gpu_coerce_width(ctx, a0, rw)}, rw, true); return true;
    case GLSLstd450Atan: out_res = env.eval_uf(ctx, "gpu_atan", {gpu_coerce_width(ctx, a0, rw)}, rw, true); return true;
    case GLSLstd450Sinh: out_res = env.eval_uf(ctx, "gpu_sinh", {gpu_coerce_width(ctx, a0, rw)}, rw, true); return true;
    case GLSLstd450Cosh: out_res = env.eval_uf(ctx, "gpu_cosh", {gpu_coerce_width(ctx, a0, rw)}, rw, true); return true;
    case GLSLstd450Atan2:
        out_res = env.eval_uf(ctx, "gpu_atan2", {gpu_coerce_width(ctx, a0, rw), gpu_coerce_width(ctx, get_v(inst.operands[3].value), rw)}, rw, true);
        return true;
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

bool handle_spirv_atomic(
    SpirvExecContext& sc,
    SpirvExecState& cur,
    const spirv::Inst& inst,
    uint32_t rw,
    const spirv::TypeInfo* rti,
    BVNodeId& out_res) {
    BVContext& ctx = sc.ctx;
    const spirv::Module& mod = sc.mod;
    GpuSymEnv& env = sc.env;
    SpirvModuleInfo& minfo = sc.minfo;
    GpuExecTrace& trace = sc.trace;
    auto get_v = [&](spirv::Id id) -> BVNodeId {
        auto it = cur.vals.find(id);
        return (it != cur.vals.end()) ? it->second : bv_const(ctx, 32, 0);
    };
    const bool is_cas = (inst.op == spv::OpAtomicCompareExchange);
    if (inst.operands.size() != (is_cas ? 6u : 4u)) {
        trace.supported = false;
        trace.error_msg = "Malformed SPIR-V OpAtomic operand count";
        return false;
    }
    const spirv::Id ptr_id = inst.operands[0].value;
    auto lookup_scalar = [&](spirv::Id id, uint32_t expect_w, BVNodeId& out_v) -> bool {
        auto it = cur.vals.find(id);
        if (it == cur.vals.end() || ctx.width(it->second) != expect_w) return false;
        out_v = it->second;
        return true;
    };
    BVNodeId arg = 0;
    BVNodeId cmp = 0;
    const uint32_t nb = std::max(1u, rw / 8u);
    const bool is_sh = cur.chains.count(ptr_id) && cur.chains[ptr_id].is_workgroup;
    const bool is_desc = cur.chains.count(ptr_id) && cur.chains[ptr_id].is_desc_buf;
    if (is_desc || (is_sh && env.record_shared_atomics)) {
        if (!lookup_scalar(inst.operands[is_cas ? 4 : 3].value, rw, arg) ||
            (is_cas && !lookup_scalar(inst.operands[5].value, rw, cmp))) {
            trace.supported = false;
            trace.error_msg = "Unresolved or mismatched-width operand in SPIR-V OpAtomic";
            return false;
        }
    } else {
        arg = gpu_coerce_width(ctx, get_v(inst.operands[is_cas ? 4 : 3].value), rw);
        cmp = is_cas ? gpu_coerce_width(ctx, get_v(inst.operands[5].value), rw) : 0;
    }
    BVNodeId caddr = 0;
    if (is_sh) {
        const auto& ch = cur.chains[ptr_id];
        record_shared_access(ctx, trace, cur.cond, false, ch.index, ch.elem_idx, nb);
        record_shared_access(ctx, trace, cur.cond, true, ch.index, ch.elem_idx, nb);
        caddr = make_shared_canonical_addr(ctx, ch.index, ch.elem_idx, nb);
    } else if (is_desc) {
        const auto& ch = cur.chains[ptr_id];
        if (!ch.desc_buf_is_storage || ch.desc_buf_elem_bytes != nb || (nb != 4u && nb != 8u) ||
            !rti || rti->op != spv::OpTypeInt || (rw != 32u && rw != 64u)) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpAtomic on read-only Uniform or mismatched descriptor buffer element";
            return false;
        }
        caddr = ch.direct_val;
    } else {
        auto ptit = minfo.value_types.find(ptr_id);
        const spirv::TypeInfo* pti = (ptit != minfo.value_types.end()) ? mod.type_info(ptit->second) : nullptr;
        if (!pti || pti->op != spv::OpTypePointer ||
            pti->storage != spv::StorageClassPhysicalStorageBuffer) {
            trace.supported = false;
            trace.error_msg = "Unresolved non-physical pointer in SPIR-V OpAtomic";
            return false;
        }
        caddr = gpu_coerce_width(ctx, get_v(ptr_id), 64);
        record_global_access(ctx, trace, env, cur.cond, false, caddr, nb);
        record_global_access(ctx, trace, env, cur.cond, true, caddr, nb);
    }
    auto& st_vec = is_sh ? trace.shared_stores : trace.global_stores;
    BVNodeId old_v = env.read_mem(ctx, is_sh, st_vec, caddr, nb);
    BVNodeId new_v = arg;
    uint32_t op_tag = 0;
    if (inst.op == spv::OpAtomicIAdd) { op_tag = 1u; new_v = bv_bin(ctx, BVOp::Add, rw, old_v, arg); }
    else if (inst.op == spv::OpAtomicFAddEXT) { op_tag = 11u; new_v = env.eval_uf(ctx, "fp_add", {old_v, arg}, rw, true); }
    else if (inst.op == spv::OpAtomicSMin) { op_tag = 2u; new_v = bv_ite(ctx, rw, bv_bin(ctx, BVOp::Slt, 1, old_v, arg), old_v, arg); }
    else if (inst.op == spv::OpAtomicUMin) { op_tag = 3u; new_v = bv_ite(ctx, rw, bv_bin(ctx, BVOp::Ult, 1, old_v, arg), old_v, arg); }
    else if (inst.op == spv::OpAtomicSMax) { op_tag = 4u; new_v = bv_ite(ctx, rw, bv_bin(ctx, BVOp::Sgt, 1, old_v, arg), old_v, arg); }
    else if (inst.op == spv::OpAtomicUMax) { op_tag = 5u; new_v = bv_ite(ctx, rw, bv_bin(ctx, BVOp::Ugt, 1, old_v, arg), old_v, arg); }
    else if (inst.op == spv::OpAtomicExchange) { op_tag = 6u; }
    else if (inst.op == spv::OpAtomicAnd) { op_tag = 7u; new_v = bv_bin(ctx, BVOp::And, rw, old_v, arg); }
    else if (inst.op == spv::OpAtomicOr) { op_tag = 8u; new_v = bv_bin(ctx, BVOp::Or, rw, old_v, arg); }
    else if (inst.op == spv::OpAtomicXor) { op_tag = 9u; new_v = bv_bin(ctx, BVOp::Xor, rw, old_v, arg); }
    else if (is_cas) { op_tag = 10u; new_v = bv_ite(ctx, rw, bv_bin(ctx, BVOp::Eq, 1, old_v, cmp), arg, old_v); }
    const BVNodeId eff_cond = is_sh ? cur.cond : gpu_effective_write_cond(ctx, cur.cond, cur.demoted);
    st_vec.push_back({eff_cond, caddr, nb, new_v});
    if (is_desc || (is_sh && env.record_shared_atomics)) {
        BVNodeId sc_id = 0, sem_id = 0, nsem_id = 0;
        if (op_tag == 0u ||
            !lookup_scalar(inst.operands[1].value, 32u, sc_id) ||
            !lookup_scalar(inst.operands[2].value, 32u, sem_id) ||
            (is_cas && !lookup_scalar(inst.operands[3].value, 32u, nsem_id))) {
            trace.supported = false;
            trace.error_msg = "Unresolved or non-32-bit scope/semantics in SPIR-V OpAtomic";
            return false;
        }
        const BVNode sc_n = bv_node(ctx, sc_id);
        const BVNode sem_n = bv_node(ctx, sem_id);
        const BVNode nsem_n = is_cas ? bv_node(ctx, nsem_id) : BVNode{};
        if (sc_n.op != BVOp::Const || sem_n.op != BVOp::Const ||
            (is_cas && nsem_n.op != BVOp::Const)) {
            trace.supported = false;
            trace.error_msg = "Non-constant scope/semantics in SPIR-V OpAtomic";
            return false;
        }
        const uint32_t scope_c = static_cast<uint32_t>(sc_n.imm);
        const uint64_t sem_c = static_cast<uint64_t>(static_cast<uint32_t>(sem_n.imm)) |
                               (is_cas ? (static_cast<uint64_t>(static_cast<uint32_t>(nsem_n.imm)) << 32) : 0ULL);
        trace.atomics.push_back({eff_cond, caddr, nb, op_tag, scope_c, sem_c, arg, cmp});
    }
    out_res = old_v;
    return true;
}

} // namespace brass::verify::spirv_detail
