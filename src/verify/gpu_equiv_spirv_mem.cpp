#include "gpu_equiv_spirv_internal.hpp"
#include <algorithm>

namespace brass::verify::spirv_detail {

namespace {

bool resolve_local_chain(
    const spirv::Module& mod,
    const SpirvExecState& cur,
    const SpirvModuleInfo& minfo,
    spirv::Id base_id,
    bool& out_is_root,
    uint64_t& out_base,
    spirv::Id& out_ty,
    BVNodeId& out_elem_idx,
    uint32_t& out_elem_bytes) {
    (void)mod;
    if (auto it = cur.local_vars.find(base_id); it != cur.local_vars.end()) {
        out_is_root = true;
        out_base = it->second.base_addr;
        out_ty = it->second.pointee_ty;
        out_elem_idx = 0;
        out_elem_bytes = it->second.elem_bytes;
        return true;
    }
    if (auto it = minfo.private_vars.find(base_id); it != minfo.private_vars.end()) {
        out_is_root = true;
        out_base = it->second.base_addr;
        out_ty = it->second.pointee_ty;
        out_elem_idx = 0;
        out_elem_bytes = it->second.elem_bytes;
        return true;
    }
    if (auto cit = cur.chains.find(base_id); cit != cur.chains.end() && cit->second.is_local) {
        out_is_root = false;
        out_base = cit->second.local_base;
        out_ty = cit->second.local_cur_ty;
        out_elem_idx = cit->second.elem_idx;
        out_elem_bytes = cit->second.local_elem_bytes;
        return true;
    }
    return false;
}

uint32_t container_dim(const SpirvModuleInfo& minfo, BVContext& ctx, spirv::Id ty_id, const spirv::TypeInfo* ti) {
    if (!ti) return 1u;
    if (ti->op == spv::OpTypeArray) return std::max(1u, minfo.resolve_array_dim(ctx, ty_id, ti));
    if (ti->op == spv::OpTypeVector || ti->op == spv::OpTypeMatrix) return std::max(1u, ti->width);
    return 1u;
}

} // namespace

void handle_spirv_access_chain(
    SpirvExecContext& sc,
    SpirvExecState& cur,
    const spirv::Inst& inst,
    const spirv::TypeInfo* rti,
    BVNodeId& out_res) {
    if (inst.operands.size() < 2) return;
    BVContext& ctx = sc.ctx;
    const spirv::Module& mod = sc.mod;
    SpirvModuleInfo& minfo = sc.minfo;
    auto get_v = [&](spirv::Id id) -> BVNodeId {
        auto it = cur.vals.find(id);
        return (it != cur.vals.end()) ? it->second : bv_const(ctx, 32, 0);
    };

    spirv::Id base_id = inst.operands[0].value;
    spirv::Id idx_id = inst.operands[1].value;
    bool is_root = false;
    uint64_t loc_base = 0;
    spirv::Id loc_ty = 0;
    BVNodeId loc_idx = 0;
    uint32_t loc_eb = 4;

    if (base_id == minfo.push_const_var) {
        BVNodeId idx_v = get_v(idx_id);
        uint32_t pidx = (bv_node(ctx, idx_v).op == BVOp::Const)
            ? static_cast<uint32_t>(bv_node(ctx, idx_v).imm) : 0;
        SpirvAccessChainInfo info;
        info.is_push_const = true;
        info.index = pidx;
        cur.chains[inst.result] = info;
    } else if (minfo.workgroup_var_idx.count(base_id) ||
               (cur.chains.count(base_id) && cur.chains[base_id].is_workgroup)) {
        const bool wg_root = minfo.workgroup_var_idx.count(base_id) > 0;
        uint32_t wg_idx = wg_root ? minfo.workgroup_var_idx[base_id] : cur.chains[base_id].index;
        spirv::Id cur_ty = wg_root
            ? (minfo.workgroup_var_type.count(base_id) ? minfo.workgroup_var_type[base_id] : 0)
            : cur.chains[base_id].wg_cur_ty;
        BVNodeId flat_idx = wg_root ? 0 : cur.chains[base_id].elem_idx;
        bool first = wg_root;
        for (size_t k = 1; k < inst.operands.size(); ++k) {
            BVNodeId idx32 = gpu_coerce_width(ctx, get_v(inst.operands[k].value), 32, false);
            const spirv::TypeInfo* cur_ti = cur_ty ? mod.type_info(cur_ty) : nullptr;
            if (first) {
                flat_idx = idx32;
                first = false;
            } else {
                uint32_t dim = container_dim(minfo, ctx, cur_ty, cur_ti);
                flat_idx = bv_bin(ctx, BVOp::Add, 32,
                    gpu_mul_or_shl(ctx, 32, flat_idx, bv_const(ctx, 32, dim)), idx32);
            }
            cur_ty = (cur_ti && cur_ti->op == spv::OpTypeArray) ? cur_ti->elem : 0;
        }
        SpirvAccessChainInfo info;
        info.is_workgroup = true;
        info.index = wg_idx;
        info.elem_idx = flat_idx;
        info.wg_cur_ty = cur_ty;
        cur.chains[inst.result] = info;
    } else if (resolve_local_chain(mod, cur, minfo, base_id, is_root, loc_base, loc_ty, loc_idx, loc_eb)) {
        spirv::Id cur_ty = loc_ty;
        BVNodeId flat_idx = loc_idx;
        bool first = is_root;
        for (size_t k = 1; k < inst.operands.size(); ++k) {
            BVNodeId idx32 = gpu_coerce_width(ctx, get_v(inst.operands[k].value), 32, false);
            const spirv::TypeInfo* cur_ti = cur_ty ? mod.type_info(cur_ty) : nullptr;
            if (first) {
                flat_idx = idx32;
                first = false;
            } else {
                uint32_t dim = container_dim(minfo, ctx, cur_ty, cur_ti);
                flat_idx = bv_bin(ctx, BVOp::Add, 32,
                    gpu_mul_or_shl(ctx, 32, flat_idx, bv_const(ctx, 32, dim)), idx32);
            }
            cur_ty = (cur_ti && (cur_ti->op == spv::OpTypeArray || cur_ti->op == spv::OpTypeVector ||
                                 cur_ti->op == spv::OpTypeMatrix))
                ? cur_ti->elem : 0;
        }
        SpirvAccessChainInfo info;
        info.is_local = true;
        info.local_base = loc_base;
        info.local_elem_bytes = loc_eb;
        info.elem_idx = flat_idx;
        info.local_cur_ty = cur_ty;
        cur.chains[inst.result] = info;
    } else if (minfo.desc_buf_vars.count(base_id)) {
        const auto& db = minfo.desc_buf_vars[base_id];
        BVNodeId mem_idx = get_v(inst.operands[1].value);
        if (inst.operands.size() < 3 || bv_node(ctx, mem_idx).op != BVOp::Const || bv_node(ctx, mem_idx).imm != 0) {
            sc.trace.supported = false;
            sc.trace.error_msg = "Unsupported descriptor buffer OpAccessChain shape in SPIR-V tracer";
            return;
        }
        // Non-overlapping injective 64-bit address encoding matching gpu_equiv_mir_desc.cpp:
        // bits 56..63: tag 0x63 (StorageBuffer) or 0x64 (Uniform),
        // bits 46..55: set (10b), bits 36..45: binding (10b),
        // bits 0..35: full 64-bit byte offset (no 32-bit shift truncation).
        const uint64_t tag = db.is_storage ? 0x6300000000000000ULL : 0x6400000000000000ULL;
        const uint64_t base64 = tag |
                                (static_cast<uint64_t>(db.set) << 46) |
                                (static_cast<uint64_t>(db.binding) << 36);
        BVNodeId byte_off64 = bv_const(ctx, 64, 0);
        uint32_t elem_bytes = (db.row_bytes == 8u) ? 8u : 4u;
        if (db.row_bytes == 16u && inst.operands.size() == 4) {
            BVNodeId row32 = gpu_coerce_width(ctx, get_v(inst.operands[2].value), 32, false);
            BVNodeId lane32 = gpu_coerce_width(ctx, get_v(inst.operands[3].value), 32, false);
            BVNodeId lane_oob = bv_bin(ctx, BVOp::Uge, 1, lane32, bv_const(ctx, 32, 4));
            sc.trace.trapped = bv_bin(ctx, BVOp::Or, 1, sc.trace.trapped,
                                      bv_bin(ctx, BVOp::And, 1, cur.cond, lane_oob));
            BVNodeId row64 = bv_bin(ctx, BVOp::Shl, 64, gpu_coerce_width(ctx, row32, 64, false), bv_const(ctx, 64, 4));
            BVNodeId lane64 = bv_bin(ctx, BVOp::Shl, 64, gpu_coerce_width(ctx, lane32, 64, false), bv_const(ctx, 64, 2));
            byte_off64 = gpu_add_addr64(ctx, row64, lane64);
        } else if (db.row_bytes == 16u && inst.operands.size() == 3) {
            BVNodeId row32 = gpu_coerce_width(ctx, get_v(inst.operands[2].value), 32, false);
            byte_off64 = bv_bin(ctx, BVOp::Shl, 64, gpu_coerce_width(ctx, row32, 64, false), bv_const(ctx, 64, 4));
            elem_bytes = 16u;
        } else if ((db.row_bytes == 4u || db.row_bytes == 8u) && inst.operands.size() == 3) {
            BVNodeId idx32 = gpu_coerce_width(ctx, get_v(inst.operands[2].value), 32, false);
            const uint32_t sh = (db.row_bytes == 8u) ? 3u : 2u;
            byte_off64 = bv_bin(ctx, BVOp::Shl, 64, gpu_coerce_width(ctx, idx32, 64, false), bv_const(ctx, 64, sh));
        } else {
            sc.trace.supported = false;
            sc.trace.error_msg = "Unsupported descriptor buffer OpAccessChain depth in SPIR-V tracer";
            return;
        }
        BVNodeId addr64 = gpu_add_addr64(ctx, bv_const(ctx, 64, base64), byte_off64);
        SpirvAccessChainInfo info;
        info.is_desc_buf = true;
        info.direct_val = addr64;
        info.desc_buf_elem_bytes = elem_bytes;
        info.desc_buf_is_storage = db.is_storage;
        cur.chains[inst.result] = info;
    } else if (minfo.stage_out_base.count(base_id)) {
        BVNodeId idx_v = get_v(idx_id);
        uint64_t cidx = (bv_node(ctx, idx_v).op == BVOp::Const) ? bv_node(ctx, idx_v).imm : 0;
        minfo.stage_out_base[inst.result] = minfo.stage_out_base[base_id] + cidx * 4ULL;
    } else if (minfo.var_composites.count(base_id)) {
        BVNodeId idx_v = get_v(idx_id);
        uint64_t cidx = (bv_node(ctx, idx_v).op == BVOp::Const) ? bv_node(ctx, idx_v).imm : UINT64_MAX;
        const auto& comp = minfo.var_composites[base_id];
        if (cidx < comp.size()) {
            SpirvAccessChainInfo info;
            info.is_direct = true;
            info.direct_val = comp[static_cast<size_t>(cidx)];
            cur.chains[inst.result] = info;
        }
    } else if (rti && rti->op == spv::OpTypePointer &&
               (rti->storage == spv::StorageClassStorageBuffer || rti->storage == spv::StorageClassUniform)) {
        sc.trace.supported = false;
        sc.trace.error_msg = "Unresolved descriptor buffer variable in SPIR-V OpAccessChain";
        return;
    } else if (rti && rti->op == spv::OpTypePointer &&
               rti->storage == spv::StorageClassPhysicalStorageBuffer) {
        BVNodeId addr = gpu_coerce_width(ctx, get_v(base_id), 64, false);
        spirv::Id base_ty = minfo.value_types.count(base_id) ? minfo.value_types[base_id] : 0;
        const spirv::TypeInfo* bti = base_ty ? mod.type_info(base_ty) : nullptr;
        spirv::Id cur_ty = (bti && bti->op == spv::OpTypePointer) ? bti->elem : 0;
        for (size_t k = 1; k < inst.operands.size(); ++k) {
            const spirv::TypeInfo* cur_ti = cur_ty ? mod.type_info(cur_ty) : nullptr;
            BVNodeId iv = get_v(inst.operands[k].value);
            if (cur_ti && cur_ti->op == spv::OpTypeStruct) {
                uint32_t m = (bv_node(ctx, iv).op == BVOp::Const)
                    ? static_cast<uint32_t>(bv_node(ctx, iv).imm) : 0u;
                auto mit = minfo.member_offsets.find((static_cast<uint64_t>(cur_ty) << 32) | m);
                if (mit != minfo.member_offsets.end() && mit->second != 0) {
                    addr = gpu_add_addr64(ctx, addr, bv_const(ctx, 64, mit->second));
                }
                auto sit = minfo.struct_members.find(cur_ty);
                cur_ty = (sit != minfo.struct_members.end() && m < sit->second.size())
                    ? sit->second[m] : 0;
            } else if (cur_ti && (cur_ti->op == spv::OpTypeRuntimeArray ||
                                  cur_ti->op == spv::OpTypeArray)) {
                auto ait = minfo.array_strides.find(cur_ty);
                uint32_t stride = (ait != minfo.array_strides.end() && ait->second != 0)
                    ? ait->second
                    : std::max(1u, spirv_type_width(mod, cur_ti->elem) / 8u);
                BVNodeId idx64 = gpu_coerce_width(ctx, iv, 64, false);
                addr = gpu_add_addr64(ctx, addr,
                    gpu_mul_or_shl(ctx, 64, idx64, bv_const(ctx, 64, stride)));
                cur_ty = cur_ti->elem;
            } else if (k + 1 == inst.operands.size()) {
                uint32_t stride = std::max(1u, spirv_type_width(mod, rti->elem) / 8u);
                BVNodeId idx64 = gpu_coerce_width(ctx, iv, 64, false);
                addr = gpu_add_addr64(ctx, addr,
                    gpu_mul_or_shl(ctx, 64, idx64, bv_const(ctx, 64, stride)));
            }
        }
        out_res = addr;
    }
}

void handle_spirv_load(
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

    spirv::Id ptr_id = inst.operands[0].value;
    bool is_loc_root = false;
    uint64_t lbase = 0;
    spirv::Id lty = 0;
    BVNodeId lidx = 0;
    uint32_t leb = 4;

    if (minfo.desc_img_vars.count(ptr_id)) {
        cur.img_refs[inst.result] = minfo.desc_img_vars[ptr_id];
    } else if (minfo.desc_sampler_vars.count(ptr_id)) {
        cur.sampler_refs[inst.result] = minfo.desc_sampler_vars[ptr_id];
    } else if (rti && (rti->op == spv::OpTypeImage || rti->op == spv::OpTypeSampledImage ||
                       rti->op == spv::OpTypeSampler)) {
        trace.supported = false;
        trace.error_msg = "Unresolved image/sampler descriptor variable in SPIR-V OpLoad";
        return;
    } else if (minfo.var_composites.count(ptr_id)) {
        cur.composites[inst.result] = minfo.var_composites[ptr_id];
    } else if (minfo.var_scalars.count(ptr_id)) {
        out_res = minfo.var_scalars[ptr_id];
    } else if (resolve_local_chain(mod, cur, minfo, ptr_id, is_loc_root, lbase, lty, lidx, leb)) {
        uint32_t nb = std::max(1u, rw / 8u);
        const bool const_idx = is_loc_root || (lidx != 0 && bv_node(ctx, lidx).op == BVOp::Const);
        if (const_idx && !sc.dirty_local_bases.count(lbase)) {
            uint64_t elem_off = is_loc_root ? 0ULL : bv_node(ctx, lidx).imm;
            uint64_t skey = lbase + elem_off * leb;
            auto lsit = cur.local_slots.find(skey);
            BVNodeId lv = (lsit != cur.local_slots.end()) ? lsit->second : bv_const(ctx, rw, 0);
            if (rti && rti->op == spv::OpTypeVector) {
                uint32_t ew = spirv_type_width(mod, rti->elem);
                std::vector<BVNodeId> elems;
                for (uint32_t c = 0; c < std::max(1u, rti->width); ++c) {
                    auto eit = cur.local_slots.find(lbase + (elem_off + c) * std::max(1u, ew / 8u));
                    elems.push_back(eit != cur.local_slots.end() ? eit->second : bv_const(ctx, ew, 0));
                }
                cur.composites[inst.result] = std::move(elems);
            } else {
                out_res = gpu_coerce_width(ctx, lv, rw, false);
            }
        } else {
            BVNodeId eff_idx = is_loc_root ? bv_const(ctx, 64, 0) : gpu_coerce_width(ctx, lidx, 64, false);
            BVNodeId byte_off = gpu_mul_or_shl(ctx, 64, eff_idx, bv_const(ctx, 64, leb));
            BVNodeId addr64 = gpu_add_addr64(ctx, bv_const(ctx, 64, lbase), byte_off);
            out_res = env.read_mem(ctx, true, sc.sym_local_stores, addr64, nb);
        }
    } else if (cur.chains.count(ptr_id)) {
        const auto& ch = cur.chains[ptr_id];
        if (ch.is_push_const) {
            out_res = (ch.index < env.param_vars.size())
                ? gpu_coerce_width(ctx, env.param_vars[ch.index], rw)
                : bv_const(ctx, rw, 0);
        } else if (ch.is_workgroup) {
            uint32_t nb = std::max(1u, rw / 8u);
            record_shared_access(ctx, trace, cur.cond, false, ch.index, ch.elem_idx, nb);
            BVNodeId caddr = make_shared_canonical_addr(ctx, ch.index, ch.elem_idx, nb);
            out_res = env.read_mem(ctx, true, trace.shared_stores, caddr, nb);
        } else if (ch.is_desc_buf) {
            if (ch.desc_buf_elem_bytes == 16u) {
                if (!rti || rti->op != spv::OpTypeVector || rti->width != 4 ||
                    spirv_type_width(mod, rti->elem) != 32u) {
                    trace.supported = false;
                    trace.error_msg = "16-byte descriptor buffer OpLoad must load a 4x32-bit vector";
                    return;
                }
                std::vector<BVNodeId> lanes;
                lanes.reserve(4);
                for (uint32_t c = 0; c < 4; ++c) {
                    BVNodeId la = (c == 0) ? ch.direct_val
                                           : gpu_add_addr64(ctx, ch.direct_val, bv_const(ctx, 64, c * 4ULL));
                    lanes.push_back(env.read_mem(ctx, false, trace.global_stores, la, 4));
                }
                cur.composites[inst.result] = std::move(lanes);
            } else {
                if (!rti || rti->op == spv::OpTypeVector || rw != ch.desc_buf_elem_bytes * 8u) {
                    trace.supported = false;
                    trace.error_msg = "Descriptor buffer OpLoad type width does not match element size";
                    return;
                }
                out_res = env.read_mem(ctx, false, trace.global_stores, ch.direct_val, ch.desc_buf_elem_bytes);
            }
        } else if (ch.is_direct) {
            out_res = gpu_coerce_width(ctx, ch.direct_val, rw);
        }
    } else {
        BVNodeId addr = gpu_coerce_width(ctx, get_v(ptr_id), 64);
        uint32_t nb = std::max(1u, rw / 8u);
        uint32_t align = (inst.operands.size() >= 3 && (inst.operands[1].value & spv::MemoryAccessAlignedMask))
            ? inst.operands[2].value : nb;
        record_global_access(ctx, trace, env, cur.cond, false, addr, nb, align);
        out_res = env.read_mem(ctx, false, trace.global_stores, addr, nb);
        if (rti && rti->op == spv::OpTypeVector && rti->width > 0) {
            uint32_t ew = spirv_type_width(mod, rti->elem);
            std::vector<BVNodeId> elems;
            elems.reserve(rti->width);
            for (uint32_t c = 0; c < rti->width; ++c) {
                elems.push_back(bv_extract(ctx, (c + 1) * ew - 1, c * ew, out_res));
            }
            cur.composites[inst.result] = std::move(elems);
        }
    }
}

void handle_spirv_store(
    SpirvExecContext& sc,
    SpirvExecState& cur,
    const spirv::Inst& inst) {
    BVContext& ctx = sc.ctx;
    const spirv::Module& mod = sc.mod;
    GpuSymEnv& env = sc.env;
    SpirvModuleInfo& minfo = sc.minfo;
    GpuExecTrace& trace = sc.trace;
    auto get_v = [&](spirv::Id id) -> BVNodeId {
        auto it = cur.vals.find(id);
        return (it != cur.vals.end()) ? it->second : bv_const(ctx, 32, 0);
    };

    spirv::Id ptr_id = inst.operands[0].value;
    spirv::Id val_id = inst.operands[1].value;
    BVNodeId val = get_v(val_id);
    uint32_t nb = std::max(1u, ctx.width(val) / 8u);
    if (cur.composites.count(val_id) && !cur.composites[val_id].empty()) {
        const auto& comp = cur.composites[val_id];
        uint32_t total_b = 0;
        for (BVNodeId cv : comp) total_b += std::max(1u, ctx.width(cv) / 8u);
        nb = std::max(1u, total_b);
        BVNodeId packed = comp[0];
        for (size_t c = 1; c < comp.size(); ++c) {
            packed = ctx.make_concat(comp[c], packed);
        }
        val = packed;
    }

    bool is_loc_root = false;
    uint64_t lbase = 0;
    spirv::Id lty = 0;
    BVNodeId lidx = 0;
    uint32_t leb = 4;

    if (minfo.stage_out_base.count(ptr_id)) {
        uint64_t base_addr = minfo.stage_out_base[ptr_id];
        if (cur.composites.count(val_id)) {
            const auto& comp = cur.composites[val_id];
            for (size_t c = 0; c < comp.size(); ++c) {
                BVNodeId cv = gpu_coerce_width(ctx, comp[c], 32);
                trace.global_stores.push_back({cur.cond, bv_const(ctx, 64, base_addr + c * 4), 4, cv});
            }
        } else {
            BVNodeId cv = gpu_coerce_width(ctx, val, 32);
            trace.global_stores.push_back({cur.cond, bv_const(ctx, 64, base_addr), 4, cv});
        }
    } else if (resolve_local_chain(mod, cur, minfo, ptr_id, is_loc_root, lbase, lty, lidx, leb)) {
        if (is_loc_root || (lidx != 0 && bv_node(ctx, lidx).op == BVOp::Const)) {
            uint64_t elem_off = is_loc_root ? 0ULL : bv_node(ctx, lidx).imm;
            if (cur.composites.count(val_id) && !cur.composites[val_id].empty()) {
                const auto& comp = cur.composites[val_id];
                uint32_t eb = std::max(1u, ctx.width(comp[0]) / 8u);
                for (size_t c = 0; c < comp.size(); ++c) {
                    uint64_t skey = lbase + (elem_off + c) * eb;
                    cur.local_slots[skey] = comp[c];
                    sc.sym_local_stores.push_back({cur.cond, bv_const(ctx, 64, skey), eb, comp[c]});
                }
            } else {
                uint64_t skey = lbase + elem_off * leb;
                cur.local_slots[skey] = val;
                sc.sym_local_stores.push_back({cur.cond, bv_const(ctx, 64, skey), nb, val});
            }
        } else {
            sc.dirty_local_bases.insert(lbase);
            BVNodeId byte_off = gpu_mul_or_shl(
                ctx, 64, gpu_coerce_width(ctx, lidx, 64, false), bv_const(ctx, 64, leb));
            BVNodeId addr64 = gpu_add_addr64(ctx, bv_const(ctx, 64, lbase), byte_off);
            sc.sym_local_stores.push_back({cur.cond, addr64, nb, val});
        }
    } else if (cur.chains.count(ptr_id) && cur.chains[ptr_id].is_desc_buf) {
        const auto& ch = cur.chains[ptr_id];
        if (!ch.desc_buf_is_storage) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpStore to read-only Uniform buffer";
            return;
        }
        if (ch.desc_buf_elem_bytes == 16u) {
            if (!cur.composites.count(val_id) || cur.composites[val_id].size() != 4) {
                trace.supported = false;
                trace.error_msg = "16-byte descriptor buffer OpStore requires a 4-lane vector";
                return;
            }
            const auto& comp = cur.composites[val_id];
            for (uint32_t c = 0; c < 4; ++c) {
                BVNodeId la = (c == 0) ? ch.direct_val
                                       : gpu_add_addr64(ctx, ch.direct_val, bv_const(ctx, 64, c * 4ULL));
                trace.global_stores.push_back({cur.cond, la, 4, gpu_coerce_width(ctx, comp[c], 32)});
            }
        } else {
            if (cur.composites.count(val_id) || ctx.width(val) != ch.desc_buf_elem_bytes * 8u) {
                trace.supported = false;
                trace.error_msg = "Descriptor buffer OpStore value width does not match element size";
                return;
            }
            trace.global_stores.push_back({cur.cond, ch.direct_val, ch.desc_buf_elem_bytes, val});
        }
    } else if (cur.chains.count(ptr_id) && cur.chains[ptr_id].is_workgroup) {
        const auto& ch = cur.chains[ptr_id];
        record_shared_access(ctx, trace, cur.cond, true, ch.index, ch.elem_idx, nb);
        BVNodeId caddr = make_shared_canonical_addr(ctx, ch.index, ch.elem_idx, nb);
        trace.shared_stores.push_back({cur.cond, caddr, nb, val});
    } else {
        BVNodeId addr = gpu_coerce_width(ctx, get_v(ptr_id), 64);
        uint32_t align = (inst.operands.size() >= 4 && (inst.operands[2].value & spv::MemoryAccessAlignedMask))
            ? inst.operands[3].value : nb;
        record_global_access(ctx, trace, env, cur.cond, true, addr, nb, align);
        trace.global_stores.push_back({cur.cond, addr, nb, val});
    }
}

bool handle_spirv_function_call(
    SpirvExecContext& sc,
    SpirvExecState& cur,
    const spirv::Inst& inst,
    uint32_t call_depth,
    uint32_t rw,
    bool is_fl,
    const spirv::TypeInfo* rti,
    BVNodeId& out_res) {
    if (inst.operands.empty()) return true;
    BVContext& ctx = sc.ctx;
    const spirv::Module& mod = sc.mod;
    GpuSymEnv& env = sc.env;
    SpirvModuleInfo& minfo = sc.minfo;
    auto get_v = [&](spirv::Id id) -> BVNodeId {
        auto it = cur.vals.find(id);
        return (it != cur.vals.end()) ? it->second : bv_const(ctx, 32, 0);
    };

    spirv::Id cid = inst.operands[0].value;
    auto fit = minfo.fn_by_id.find(cid);
    if (fit == minfo.fn_by_id.end() || !fit->second) {
        sc.trace.supported = false;
        sc.trace.error_msg = "Unresolved callee %" + std::to_string(cid) + " in SPIR-V OpFunctionCall";
        return false;
    }
    const spirv::Function& callee = *fit->second;
    std::unordered_set<spirv::Id> vis;
    size_t callee_insts = 0;
    for (const auto& cb : callee.blocks) callee_insts += cb.insts.size();
    const bool pure_scalar = callee_is_pure_scalar(mod, callee, minfo, vis);
    const bool should_abstract_as_uf =
        callee.blocks.empty() ||
        (pure_scalar && (call_depth >= 3 || callee.blocks.size() > 8 || callee_insts > 128));
    if (should_abstract_as_uf) {
        std::vector<BVNodeId> call_args;
        for (size_t k = 1; k < inst.operands.size(); ++k) {
            spirv::Id aid = inst.operands[k].value;
            if (cur.composites.count(aid)) {
                for (BVNodeId cv : cur.composites[aid]) call_args.push_back(cv);
            } else {
                call_args.push_back(get_v(aid));
            }
        }
        if (rti && rti->op == spv::OpTypeVector && rti->width > 0) {
            bool ef = false;
            uint32_t ew = spirv_type_width(mod, rti->elem, &ef);
            std::vector<BVNodeId> rets;
            for (uint32_t c = 0; c < rti->width; ++c) {
                rets.push_back(env.eval_uf(
                    ctx, "spv_call_" + std::to_string(cid) + "_" + std::to_string(c), call_args, ew, ef));
            }
            cur.composites[inst.result] = std::move(rets);
        } else if (rti && rti->op != spv::OpTypeVoid) {
            out_res = env.eval_uf(ctx, "spv_call_" + std::to_string(cid), call_args, rw, is_fl);
        }
        return true;
    }
    if (call_depth >= 3) {
        sc.trace.supported = false;
        sc.trace.error_msg = "Exceeded SPIR-V OpFunctionCall inlining depth for impure callee";
        return false;
    }

    SpirvExecState sub_st;
    sub_st.block_idx = 0;
    sub_st.cond = cur.cond;
    sub_st.vals = minfo.global_vals;
    sub_st.composites = minfo.global_composites;
    sub_st.img_refs = cur.img_refs;
    sub_st.sampler_refs = cur.sampler_refs;
    sub_st.local_vars = cur.local_vars;
    sub_st.local_slots = cur.local_slots;
    for (size_t k = 0; k < callee.params.size() && (k + 1) < inst.operands.size(); ++k) {
        spirv::Id pid = callee.params[k].result;
        spirv::Id aid = inst.operands[k + 1].value;
        if (auto vit = cur.vals.find(aid); vit != cur.vals.end()) sub_st.vals[pid] = vit->second;
        if (auto cit = cur.composites.find(aid); cit != cur.composites.end()) sub_st.composites[pid] = cit->second;
        if (auto xit = cur.chains.find(aid); xit != cur.chains.end()) sub_st.chains[pid] = xit->second;
        if (auto lit = cur.local_vars.find(aid); lit != cur.local_vars.end()) sub_st.local_vars[pid] = lit->second;
    }
    BVNodeId c_ret = 0;
    std::vector<BVNodeId> c_comp;
    std::unordered_map<uint64_t, BVNodeId> out_slots;
    if (!execute_spirv_function_body(sc, callee, std::move(sub_st), call_depth + 1, c_ret, c_comp, &out_slots)) {
        return false;
    }
    for (const auto& [sk, sv] : out_slots) cur.local_slots[sk] = sv;
    if (!c_comp.empty()) cur.composites[inst.result] = std::move(c_comp);
    else if (c_ret != 0 && rti && rti->op != spv::OpTypeVoid) out_res = c_ret;
    return true;
}

bool handle_spirv_image_and_desc_op(
    SpirvExecContext& sc,
    SpirvExecState& cur,
    const spirv::Inst& inst,
    uint32_t rw,
    bool is_fl,
    const spirv::TypeInfo* rti,
    BVNodeId& out_res) {
    (void)rw;
    BVContext& ctx = sc.ctx;
    const spirv::Module& mod = sc.mod;
    GpuSymEnv& env = sc.env;
    SpirvModuleInfo& minfo = sc.minfo;
    GpuExecTrace& trace = sc.trace;
    auto get_v = [&](spirv::Id id) -> BVNodeId {
        auto it = cur.vals.find(id);
        return (it != cur.vals.end()) ? it->second : bv_const(ctx, 32, 0);
    };
    auto collect_coords = [&](spirv::Id cid, std::vector<BVNodeId>& args) {
        if (auto cit = cur.composites.find(cid); cit != cur.composites.end() && !cit->second.empty()) {
            for (BVNodeId cv : cit->second) args.push_back(gpu_coerce_width(ctx, cv, 32));
        } else {
            args.push_back(gpu_coerce_width(ctx, get_v(cid), 32));
        }
    };

    if (inst.op == spv::OpImage) {
        if (inst.operands.size() != 1 || !cur.img_refs.count(inst.operands[0].value)) {
            trace.supported = false;
            trace.error_msg = "Unresolved image descriptor in SPIR-V OpImage";
            return false;
        }
        SpirvDescImgInfo info = cur.img_refs[inst.operands[0].value];
        if (!info.is_combined || info.sampled != 1u) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpImage requires a combined OpTypeSampledImage operand";
            return false;
        }
        info.is_combined = false;
        info.sampler_set = -2;
        info.sampler_binding = -2;
        cur.img_refs[inst.result] = info;
        return true;
    }
    if (inst.op == spv::OpSampledImage) {
        if (inst.operands.size() != 2 || !cur.img_refs.count(inst.operands[0].value) ||
            !cur.sampler_refs.count(inst.operands[1].value)) {
            trace.supported = false;
            trace.error_msg = "Unresolved image or sampler descriptor in SPIR-V OpSampledImage";
            return false;
        }
        SpirvDescImgInfo info = cur.img_refs[inst.operands[0].value];
        if (info.sampled != 1u || info.is_combined) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpSampledImage requires a separate sampled OpTypeImage";
            return false;
        }
        const auto [sset, sbind] = cur.sampler_refs[inst.operands[1].value];
        info.sampler_set = static_cast<int32_t>(sset);
        info.sampler_binding = static_cast<int32_t>(sbind);
        info.is_combined = true;
        cur.img_refs[inst.result] = info;
        return true;
    }
    if (inst.op == spv::OpImageSampleExplicitLod) {
        if (inst.operands.size() != 4 || !cur.img_refs.count(inst.operands[0].value) ||
            inst.operands[2].value != static_cast<uint32_t>(spv::ImageOperandsLodMask)) {
            trace.supported = false;
            trace.error_msg = "Unsupported or unresolved SPIR-V OpImageSampleExplicitLod";
            return false;
        }
        if (!rti || rti->op != spv::OpTypeVector || rti->width != 4 || spirv_type_width(mod, rti->elem) != 32u) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpImageSampleExplicitLod result must be a 4x32-bit vector";
            return false;
        }
        const auto& img = cur.img_refs[inst.operands[0].value];
        if (img.sampled != 1u || !img.is_combined || (img.desc_sig & 8u) != 0u || (img.desc_sig & 64u) != 0u) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpImageSampleExplicitLod requires a non-depth/non-MS sampled image with sampler";
            return false;
        }
        const spirv::Id coord_id = inst.operands[1].value;
        const spirv::Id lod_id = inst.operands[3].value;
        auto is_f32_scalar_or_vec = [&](spirv::Id vid, bool allow_vec) -> bool {
            auto tit = minfo.value_types.find(vid);
            if (tit == minfo.value_types.end()) return false;
            const spirv::TypeInfo* vti = mod.type_info(tit->second);
            if (!vti) return false;
            if (vti->op == spv::OpTypeFloat && vti->width == 32u) return true;
            if (allow_vec && vti->op == spv::OpTypeVector) {
                const spirv::TypeInfo* eti = mod.type_info(vti->elem);
                return eti && eti->op == spv::OpTypeFloat && eti->width == 32u;
            }
            return false;
        };
        auto lod_it = cur.vals.find(lod_id);
        if (lod_it == cur.vals.end() || !is_f32_scalar_or_vec(lod_id, false) ||
            !is_f32_scalar_or_vec(coord_id, true) ||
            (!cur.composites.count(coord_id) && !cur.vals.count(coord_id))) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpImageSampleExplicitLod requires resolved f32 coord and f32 lod";
            return false;
        }
        std::vector<BVNodeId> coords;
        collect_coords(coord_id, coords);
        if (coords.size() != img.n_coords) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpImageSampleExplicitLod coordinate count mismatches image dimension";
            return false;
        }
        bool elem_fl = is_fl;
        spirv_type_width(mod, rti->elem, &elem_fl);
        if (elem_fl != ((img.desc_sig & 0x30u) == 0u)) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpImageSampleExplicitLod result scalar kind mismatches image type";
            return false;
        }
        std::vector<BVNodeId> args = {
            bv_const(ctx, 32, img.set), bv_const(ctx, 32, img.binding), bv_const(ctx, 32, img.desc_sig),
            bv_const(ctx, 32, static_cast<uint32_t>(img.sampler_set)),
            bv_const(ctx, 32, static_cast<uint32_t>(img.sampler_binding))
        };
        for (BVNodeId c : coords) args.push_back(c);
        args.push_back(gpu_coerce_width(ctx, lod_it->second, 32));
        std::vector<BVNodeId> lanes;
        lanes.reserve(4);
        for (uint32_t c = 0; c < 4; ++c) {
            lanes.push_back(env.eval_uf(ctx, "spirv_tex_sample_lod_" + std::to_string(c), args, 32, elem_fl));
        }
        cur.composites[inst.result] = std::move(lanes);
        return true;
    }
    auto build_img_slot_base = [&](const SpirvDescImgInfo& img, const std::vector<BVNodeId>& coords) -> BVNodeId {
        std::vector<BVNodeId> args;
        args.reserve(3 + coords.size());
        args.push_back(bv_const(ctx, 32, img.set));
        args.push_back(bv_const(ctx, 32, img.binding));
        args.push_back(bv_const(ctx, 32, img.desc_sig));
        for (BVNodeId c : coords) args.push_back(c);
        BVNodeId coord_key = env.eval_uf(ctx, "spirv_img_coord", args, 32, false);
        const uint64_t base64 = 0x6200000000000000ULL |
                                (static_cast<uint64_t>(img.set) << 46) |
                                (static_cast<uint64_t>(img.binding) << 36);
        return gpu_add_addr64(
            ctx, bv_const(ctx, 64, base64),
            bv_bin(ctx, BVOp::Shl, 64, gpu_coerce_width(ctx, coord_key, 64, false), bv_const(ctx, 64, 4)));
    };
    if (inst.op == spv::OpImageFetch) {
        if (inst.operands.size() != 4 || !cur.img_refs.count(inst.operands[0].value) ||
            inst.operands[2].value != static_cast<uint32_t>(spv::ImageOperandsLodMask)) {
            trace.supported = false;
            trace.error_msg = "Unsupported or unresolved SPIR-V OpImageFetch";
            return false;
        }
        if (!rti || rti->op != spv::OpTypeVector || rti->width != 4 || spirv_type_width(mod, rti->elem) != 32u) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpImageFetch result must be a 4x32-bit vector";
            return false;
        }
        const auto& img = cur.img_refs[inst.operands[0].value];
        if (img.sampled != 1u || img.is_combined || (img.desc_sig & 64u) != 0u) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpImageFetch requires an unwrapped non-MS sampled image (Sampled=1)";
            return false;
        }
        std::vector<BVNodeId> coords;
        collect_coords(inst.operands[1].value, coords);
        if (coords.size() != img.n_coords) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpImageFetch coordinate count mismatches image dimension";
            return false;
        }
        std::vector<BVNodeId> args = {bv_const(ctx, 32, img.set), bv_const(ctx, 32, img.binding),
                                      bv_const(ctx, 32, img.desc_sig)};
        for (BVNodeId c : coords) args.push_back(c);
        args.push_back(gpu_coerce_width(ctx, get_v(inst.operands[3].value), 32));
        bool elem_fl = is_fl;
        spirv_type_width(mod, rti->elem, &elem_fl);
        std::vector<BVNodeId> lanes;
        lanes.reserve(4);
        for (uint32_t c = 0; c < 4; ++c) {
            lanes.push_back(env.eval_uf(ctx, "spirv_tex_fetch_" + std::to_string(c), args, 32, elem_fl));
        }
        cur.composites[inst.result] = std::move(lanes);
        return true;
    }
    if (inst.op == spv::OpImageRead) {
        if (inst.operands.size() < 2 || inst.operands.size() > 3 ||
            (inst.operands.size() == 3 && inst.operands[2].value != 0u) ||
            !cur.img_refs.count(inst.operands[0].value)) {
            trace.supported = false;
            trace.error_msg = "Unsupported or unresolved SPIR-V OpImageRead";
            return false;
        }
        if (!rti || rti->op != spv::OpTypeVector || rti->width != 4 || spirv_type_width(mod, rti->elem) != 32u) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpImageRead result must be a 4x32-bit vector";
            return false;
        }
        const auto& img = cur.img_refs[inst.operands[0].value];
        if (img.sampled != 2u) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpImageRead requires a storage image (Sampled=2)";
            return false;
        }
        std::vector<BVNodeId> coords;
        collect_coords(inst.operands[1].value, coords);
        if (coords.size() != img.n_coords) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpImageRead coordinate count mismatches image dimension";
            return false;
        }
        BVNodeId slot_base = build_img_slot_base(img, coords);
        std::vector<BVNodeId> lanes;
        lanes.reserve(4);
        for (uint32_t c = 0; c < 4; ++c) {
            BVNodeId lane_addr = gpu_add_addr64(ctx, slot_base, bv_const(ctx, 64, static_cast<uint64_t>(c) * 4ULL));
            lanes.push_back(env.read_mem(ctx, false, trace.global_stores, lane_addr, 4));
        }
        cur.composites[inst.result] = std::move(lanes);
        return true;
    }
    if (inst.op == spv::OpImageWrite) {
        if (inst.operands.size() < 3 || inst.operands.size() > 4 ||
            (inst.operands.size() == 4 && inst.operands[3].value != 0u) ||
            !cur.img_refs.count(inst.operands[0].value)) {
            trace.supported = false;
            trace.error_msg = "Unsupported or unresolved SPIR-V OpImageWrite";
            return false;
        }
        const auto& img = cur.img_refs[inst.operands[0].value];
        if (img.sampled != 2u) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpImageWrite requires a storage image (Sampled=2)";
            return false;
        }
        std::vector<BVNodeId> coords;
        collect_coords(inst.operands[1].value, coords);
        if (coords.size() != img.n_coords) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpImageWrite coordinate count mismatches image dimension";
            return false;
        }
        BVNodeId slot_base = build_img_slot_base(img, coords);
        spirv::Id texel_id = inst.operands[2].value;
        auto tit = cur.composites.find(texel_id);
        if (tit == cur.composites.end() || tit->second.size() != 4) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpImageWrite texel must be a 4-lane vector";
            return false;
        }
        for (size_t c = 0; c < 4; ++c) {
            BVNodeId lane_addr = gpu_add_addr64(ctx, slot_base, bv_const(ctx, 64, static_cast<uint64_t>(c) * 4ULL));
            trace.global_stores.push_back({cur.cond, lane_addr, 4, gpu_coerce_width(ctx, tit->second[c], 32)});
        }
        return true;
    }
    if (inst.op == spv::OpArrayLength) {
        if (inst.operands.size() < 2 || inst.operands[1].value != 0u ||
            !minfo.desc_buf_vars.count(inst.operands[0].value)) {
            trace.supported = false;
            trace.error_msg = "Unresolved storage buffer or non-zero member in SPIR-V OpArrayLength";
            return false;
        }
        const auto& db = minfo.desc_buf_vars[inst.operands[0].value];
        if (!db.is_storage) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpArrayLength requires a StorageBuffer variable";
            return false;
        }
        out_res = env.eval_uf(
            ctx, "spirv_array_length",
            {bv_const(ctx, 32, db.set), bv_const(ctx, 32, db.binding), bv_const(ctx, 32, db.row_bytes)},
            32, false);
        return true;
    }
    return false;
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
    st_vec.push_back({cur.cond, caddr, nb, new_v});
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
        trace.atomics.push_back({cur.cond, caddr, nb, op_tag, scope_c, sem_c, arg, cmp});
    }
    out_res = old_v;
    return true;
}

} // namespace brass::verify::spirv_detail
