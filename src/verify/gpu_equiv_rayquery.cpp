#include "gpu_equiv_rayquery.hpp"
#include "gpu_equiv_spirv_internal.hpp"
#include <brass/mir/instruction.hpp>
#include <spirv/unified1/spirv.hpp>
#include <algorithm>
#include <string>

namespace brass::verify {

namespace {

// Returns a sound upper bound on the unsigned value of `id`, or UINT64_MAX if unbounded.
uint64_t bv_max_u64(const BVContext& ctx, BVNodeId id, uint32_t depth = 0) noexcept {
    if (depth > 6u || id >= ctx.nodes().size()) return UINT64_MAX;
    const BVNode n = ctx.nodes()[id];
    if (n.op == BVOp::Const) return n.imm;
    if (n.op == BVOp::ZExt) {
        const uint32_t sw = ctx.width(n.a);
        return (sw > 0u && sw < 63u) ? ((1ULL << sw) - 1ULL) : UINT64_MAX;
    }
    if (n.op == BVOp::Shl) {
        const BVNode sh = ctx.nodes()[n.b];
        if (sh.op == BVOp::Const && sh.imm < 60u) {
            const uint64_t am = bv_max_u64(ctx, n.a, depth + 1);
            if (am == UINT64_MAX || am > (UINT64_MAX >> sh.imm)) return UINT64_MAX;
            return am << sh.imm;
        }
        return UINT64_MAX;
    }
    if (n.op == BVOp::Add) {
        const uint64_t am = bv_max_u64(ctx, n.a, depth + 1);
        const uint64_t bm = bv_max_u64(ctx, n.b, depth + 1);
        if (am == UINT64_MAX || bm == UINT64_MAX || am > UINT64_MAX - bm) return UINT64_MAX;
        return am + bm;
    }
    return UINT64_MAX;
}

bool extract_desc_space_key_impl(
    const BVContext& ctx,
    BVNodeId addr,
    uint64_t& out_key,
    uint64_t& out_max_low36,
    uint32_t depth) noexcept {
    constexpr uint64_t kLow36Cap = (1ULL << 36);
    if (depth > 6u || addr >= ctx.nodes().size()) return false;
    const BVNode n = ctx.nodes()[addr];
    auto is_desc_tag = [](uint64_t c) noexcept {
        const uint64_t tag = c >> 56;
        return tag == 0x60ULL || tag == 0x62ULL || tag == 0x63ULL || tag == 0x64ULL;
    };
    if (n.op == BVOp::Const && is_desc_tag(n.imm)) {
        out_key = n.imm >> 36;
        out_max_low36 = n.imm & (kLow36Cap - 1ULL);
        return true;
    }
    if (n.op == BVOp::Add) {
        uint64_t k = 0, ml = 0;
        if (extract_desc_space_key_impl(ctx, n.a, k, ml, depth + 1)) {
            const uint64_t dm = bv_max_u64(ctx, n.b);
            if (dm < kLow36Cap && ml <= kLow36Cap - 1ULL - dm) {
                out_key = k;
                out_max_low36 = ml + dm;
                return true;
            }
        }
        if (extract_desc_space_key_impl(ctx, n.b, k, ml, depth + 1)) {
            const uint64_t dm = bv_max_u64(ctx, n.a);
            if (dm < kLow36Cap && ml <= kLow36Cap - 1ULL - dm) {
                out_key = k;
                out_max_low36 = ml + dm;
                return true;
            }
        }
    }
    return false;
}

uint64_t local_base_of_slot(uint64_t sk) noexcept {
    if (sk < kGpuLocalBase0) return kGpuLocalBase0;
    return kGpuLocalBase0 + ((sk - kGpuLocalBase0) / kGpuSharedStride) * kGpuSharedStride;
}

} // namespace

bool extract_gpu_desc_space_key(
    const BVContext& ctx,
    BVNodeId addr,
    uint64_t& out_key,
    uint64_t& out_max_low36) noexcept {
    return extract_desc_space_key_impl(ctx, addr, out_key, out_max_low36, 0u);
}

void merge_gpu_local_slots_sound(
    BVContext& ctx,
    std::unordered_map<uint64_t, BVNodeId>& dst_slots,
    const std::unordered_map<uint64_t, BVNodeId>& src_slots,
    BVNodeId edge_cond,
    std::unordered_set<uint64_t>& dirty_bases) {
    // Any slot present only on one side or with mismatched widths cannot be
    // merged unconditionally without dropping path guards; invalidate its base
    // so reads fall back to byte-accurate guarded sym_local_stores.
    for (auto it = dst_slots.begin(); it != dst_slots.end(); ) {
        auto sit = src_slots.find(it->first);
        if (sit == src_slots.end() || ctx.width(it->second) != ctx.width(sit->second)) {
            dirty_bases.insert(local_base_of_slot(it->first));
            it = dst_slots.erase(it);
        } else {
            if (it->second != sit->second) {
                it->second = bv_ite(ctx, ctx.width(sit->second), edge_cond, sit->second, it->second);
            }
            ++it;
        }
    }
    for (const auto& [sk, sv] : src_slots) {
        if (!dst_slots.count(sk)) {
            dirty_bases.insert(local_base_of_slot(sk));
        }
    }
}

void record_local_access(
    BVContext& ctx,
    GpuExecTrace& trace,
    BVNodeId guard,
    bool is_store,
    uint32_t local_idx,
    BVNodeId byte_offset_64,
    uint32_t access_bytes,
    uint32_t local_byte_size,
    const Instruction* source_inst) {
    GpuSymAccess acc;
    acc.guard = guard;
    acc.is_shared = false;
    acc.is_local = true;
    acc.is_store = is_store;
    acc.addr_resolved = (local_byte_size > 0u);
    acc.region_index = local_idx;
    acc.byte_offset_64 = byte_offset_64 ? byte_offset_64 : bv_const(ctx, 64, 0);
    acc.access_bytes = access_bytes;
    acc.required_align = 1u;
    acc.local_byte_size = local_byte_size;
    acc.source_inst = source_inst;
    trace.accesses.push_back(acc);
}

BVNodeId GpuMirLocalCtx::alloc_local(BVContext& ctx, uint32_t byte_size) {
    const uint32_t idx = static_cast<uint32_t>(local_allocs.size());
    const uint64_t base = kGpuLocalBase0 + static_cast<uint64_t>(idx) * kGpuSharedStride;
    local_allocs.push_back({idx, byte_size, base});
    return bv_const(ctx, 64, base);
}

bool GpuMirLocalCtx::resolve_local_addr(
    BVContext& ctx,
    BVNodeId addr_64,
    uint32_t& out_alloc_idx,
    uint64_t& out_base_addr,
    uint32_t& out_byte_size,
    BVNodeId& out_byte_off_64) const {
    if (local_allocs.empty()) return false;
    auto match_const = [&](uint64_t c, uint32_t& idx, uint64_t& base, uint32_t& bsz, int64_t& off) -> bool {
        for (const auto& a : local_allocs) {
            int64_t d = static_cast<int64_t>(c - a.sym_base_addr);
            if (d >= -static_cast<int64_t>(kGpuSharedWindowHalf) &&
                d < static_cast<int64_t>(kGpuSharedWindowHalf)) {
                idx = a.alloc_idx;
                base = a.sym_base_addr;
                bsz = a.byte_size;
                off = d;
                return true;
            }
        }
        return false;
    };

    const BVNode n = bv_node(ctx, addr_64);
    if (n.op == BVOp::Const) {
        int64_t off = 0;
        if (!match_const(n.imm, out_alloc_idx, out_base_addr, out_byte_size, off)) return false;
        out_byte_off_64 = bv_const(ctx, 64, static_cast<uint64_t>(off));
        return true;
    }

    // Recursively inspect Add/Sub trees to locate a local base constant.
    struct Res {
        bool found = false;
        uint32_t idx = 0;
        uint64_t base = 0;
        uint32_t bsz = 0;
        BVNodeId off = 0;
    };
    auto walk = [&](auto& self, BVNodeId id, uint32_t depth) -> Res {
        if (depth > 12u) return {};
        const BVNode cur = bv_node(ctx, id);
        if (cur.op == BVOp::Const) {
            uint32_t idx = 0, bsz = 0;
            uint64_t base = 0;
            int64_t off = 0;
            if (match_const(cur.imm, idx, base, bsz, off)) {
                return {true, idx, base, bsz, bv_const(ctx, 64, static_cast<uint64_t>(off))};
            }
            return {};
        }
        if (cur.op == BVOp::Add) {
            Res l = self(self, cur.a, depth + 1);
            if (l.found) {
                return {true, l.idx, l.base, l.bsz, gpu_add_addr64(ctx, l.off, cur.b)};
            }
            Res r = self(self, cur.b, depth + 1);
            if (r.found) {
                return {true, r.idx, r.base, r.bsz, gpu_add_addr64(ctx, r.off, cur.a)};
            }
        } else if (cur.op == BVOp::Sub) {
            Res l = self(self, cur.a, depth + 1);
            if (l.found) {
                return {true, l.idx, l.base, l.bsz, bv_bin(ctx, BVOp::Sub, 64, l.off, cur.b)};
            }
        }
        return {};
    };
    Res r = walk(walk, addr_64, 0);
    if (!r.found) return false;
    out_alloc_idx = r.idx;
    out_base_addr = r.base;
    out_byte_size = r.bsz;
    out_byte_off_64 = r.off;
    return true;
}

bool GpuMirLocalCtx::try_local_load(
    BVContext& ctx,
    GpuSymEnv& env,
    GpuExecTrace& trace,
    BVNodeId cond,
    BVNodeId base_64,
    BVNodeId extra_off_64,
    uint32_t nbytes,
    const Instruction* inst,
    const std::unordered_map<uint64_t, BVNodeId>& local_slots,
    BVNodeId& out_val) {
    uint32_t alloc_idx = 0, byte_size = 0;
    uint64_t base_addr = 0;
    BVNodeId byte_off = 0;
    if (!resolve_local_addr(ctx, base_64, alloc_idx, base_addr, byte_size, byte_off)) {
        return false;
    }
    if (extra_off_64 != 0) {
        byte_off = gpu_add_addr64(ctx, byte_off, extra_off_64);
    }
    record_local_access(ctx, trace, cond, false, alloc_idx, byte_off, nbytes, byte_size, inst);
    const BVNode off_n = bv_node(ctx, byte_off);
    if (off_n.op == BVOp::Const && !dirty_local_bases.count(base_addr)) {
        const uint64_t skey = base_addr + off_n.imm;
        auto it = local_slots.find(skey);
        if (it != local_slots.end() && ctx.width(it->second) == nbytes * 8u) {
            out_val = it->second;
            return true;
        }
    }
    BVNodeId canon = gpu_add_addr64(ctx, bv_const(ctx, 64, base_addr), byte_off);
    out_val = env.read_mem(ctx, true, sym_local_stores, canon, nbytes);
    return true;
}

bool GpuMirLocalCtx::try_local_store(
    BVContext& ctx,
    GpuExecTrace& trace,
    BVNodeId cond,
    BVNodeId base_64,
    BVNodeId extra_off_64,
    uint32_t nbytes,
    BVNodeId val,
    const Instruction* inst,
    std::unordered_map<uint64_t, BVNodeId>& local_slots) {
    uint32_t alloc_idx = 0, byte_size = 0;
    uint64_t base_addr = 0;
    BVNodeId byte_off = 0;
    if (!resolve_local_addr(ctx, base_64, alloc_idx, base_addr, byte_size, byte_off)) {
        return false;
    }
    if (extra_off_64 != 0) {
        byte_off = gpu_add_addr64(ctx, byte_off, extra_off_64);
    }
    record_local_access(ctx, trace, cond, true, alloc_idx, byte_off, nbytes, byte_size, inst);
    const BVNode off_n = bv_node(ctx, byte_off);
    BVNodeId canon = gpu_add_addr64(ctx, bv_const(ctx, 64, base_addr), byte_off);
    if (off_n.op == BVOp::Const && off_n.imm < kGpuSharedStride) {
        const uint64_t skey = base_addr + off_n.imm;
        const uint64_t send = skey + nbytes;
        bool overlapped = false;
        for (auto it = local_slots.begin(); it != local_slots.end(); ) {
            const uint64_t k = it->first;
            const uint64_t kend = k + std::max<uint64_t>(1ULL, ctx.width(it->second) / 8u);
            const bool exact = (k == skey && kend == send);
            if (!exact && k < send && skey < kend) {
                overlapped = true;
                it = local_slots.erase(it);
            } else {
                ++it;
            }
        }
        if (overlapped) {
            dirty_local_bases.insert(base_addr);
        } else {
            local_slots[skey] = val;
        }
        sym_local_stores.push_back({cond, bv_const(ctx, 64, skey), nbytes, val});
    } else {
        dirty_local_bases.insert(base_addr);
        sym_local_stores.push_back({cond, canon, nbytes, val});
    }
    return true;
}

namespace {

bool extract_rq_handle_id(const BVContext& ctx, BVNodeId v, uint64_t& out_id) {
    const BVNode n = bv_node(ctx, v);
    if (n.op != BVOp::Const || (n.imm >> 48) != 0x5251ULL) return false;
    out_id = n.imm & 0xFFFFFFFFFFFFULL;
    return true;
}

std::vector<BVNodeId> pad_lanes_to_4(const std::vector<BVNodeId>& elems) {
    std::vector<BVNodeId> out;
    out.reserve(4);
    for (uint32_t i = 0; i < 4; ++i) {
        out.push_back(i < elems.size() ? elems[i] : elems[0]);
    }
    return out;
}

} // namespace

bool handle_mir_ray_query_call(
    BVContext& ctx,
    GpuSymEnv& env,
    GpuExecTrace& trace,
    GpuMirLocalCtx& lctx,
    const Instruction* inst,
    std::string_view sym,
    BVNodeId reach_cond,
    std::unordered_map<uint64_t, BVNodeId>& rq_states,
    std::unordered_map<uint32_t, std::vector<BVNodeId>>& composites,
    const std::function<BVNodeId(const Value*)>& get_v,
    BVNodeId& out_res) {
    if (!sym.starts_with("spirv_rq_")) return false;
    auto fail_rq = [&](std::string msg) -> bool {
        trace.supported = false;
        trace.error_msg = std::move(msg);
        return true;
    };
    if (sym == "spirv_rq_alloc") {
        const uint64_t rid = lctx.next_rq_id++;
        rq_states[rid] = bv_const(ctx, 64, 0);
        out_res = bv_const(ctx, 64, (0x5251ULL << 48) | rid);
        return true;
    }
    if (inst->operand_count() < 1) return fail_rq("Malformed spirv_rq_* call missing handle operand");
    uint64_t rid = 0;
    if (!extract_rq_handle_id(ctx, get_v(inst->operand(0)), rid) || !rq_states.count(rid)) {
        return fail_rq("Unresolved ray_query handle in GPU MIR tracer");
    }
    BVNodeId cur_st = rq_states[rid];

    auto get_const_kind = [&](size_t op_idx, uint32_t& out_spv_kind) -> bool {
        if (op_idx >= inst->operand_count()) return false;
        const BVNode kn = bv_node(ctx, get_v(inst->operand(op_idx)));
        if (kn.op != BVOp::Const || (kn.imm != 0 && kn.imm != 1)) return false;
        out_spv_kind = kn.imm
            ? static_cast<uint32_t>(spv::RayQueryIntersectionRayQueryCommittedIntersectionKHR)
            : static_cast<uint32_t>(spv::RayQueryIntersectionRayQueryCandidateIntersectionKHR);
        return true;
    };

    if (sym == "spirv_rq_init") {
        if (inst->operand_count() < 13) return fail_rq("spirv_rq_init requires 13 operands");
        const BVNode sn = bv_node(ctx, get_v(inst->operand(1)));
        const BVNode bn = bv_node(ctx, get_v(inst->operand(2)));
        if (sn.op != BVOp::Const || bn.op != BVOp::Const || sn.imm > 1023ULL || bn.imm > 1023ULL) {
            return fail_rq("spirv_rq_init requires constant descriptor set/binding");
        }
        std::vector<BVNodeId> args = {
            bv_const(ctx, 32, sn.imm), bv_const(ctx, 32, bn.imm),
            gpu_coerce_width(ctx, get_v(inst->operand(3)), 32),
            gpu_coerce_width(ctx, get_v(inst->operand(4)), 32),
            gpu_coerce_width(ctx, get_v(inst->operand(5)), 32),
            gpu_coerce_width(ctx, get_v(inst->operand(6)), 32),
            gpu_coerce_width(ctx, get_v(inst->operand(7)), 32),
            gpu_coerce_width(ctx, get_v(inst->operand(8)), 32),
            gpu_coerce_width(ctx, get_v(inst->operand(9)), 32),
            gpu_coerce_width(ctx, get_v(inst->operand(10)), 32),
            gpu_coerce_width(ctx, get_v(inst->operand(11)), 32),
            gpu_coerce_width(ctx, get_v(inst->operand(12)), 32),
        };
        BVNodeId nxt = env.eval_uf(ctx, "spirv_rq_init_state", args, 64, false);
        rq_states[rid] = bv_ite(ctx, 64, reach_cond, nxt, cur_st);
        return true;
    }
    if (sym == "spirv_rq_proceed") {
        BVNodeId b1 = env.eval_uf(ctx, "spirv_rq_proceed_ret", {cur_st}, 1, false);
        BVNodeId nxt = env.eval_uf(ctx, "spirv_rq_proceed_state", {cur_st}, 64, false);
        rq_states[rid] = bv_ite(ctx, 64, reach_cond, nxt, cur_st);
        out_res = bv_ite(ctx, 32, b1, bv_const(ctx, 32, 1), bv_const(ctx, 32, 0));
        return true;
    }
    if (sym == "spirv_rq_terminate") {
        BVNodeId nxt = env.eval_uf(ctx, "spirv_rq_terminate_state", {cur_st}, 64, false);
        rq_states[rid] = bv_ite(ctx, 64, reach_cond, nxt, cur_st);
        return true;
    }
    if (sym == "spirv_rq_confirm") {
        BVNodeId nxt = env.eval_uf(ctx, "spirv_rq_confirm_state", {cur_st}, 64, false);
        rq_states[rid] = bv_ite(ctx, 64, reach_cond, nxt, cur_st);
        return true;
    }
    if (sym == "spirv_rq_generate") {
        if (inst->operand_count() < 2) return fail_rq("spirv_rq_generate requires 2 operands");
        BVNodeId hit_t = gpu_coerce_width(ctx, get_v(inst->operand(1)), 32);
        BVNodeId nxt = env.eval_uf(ctx, "spirv_rq_generate_state", {cur_st, hit_t}, 64, false);
        rq_states[rid] = bv_ite(ctx, 64, reach_cond, nxt, cur_st);
        return true;
    }
    if (sym == "spirv_rq_candidate_aabb_opaque") {
        BVNodeId b1 = env.eval_uf(ctx, "spirv_rq_candidate_aabb_opaque", {cur_st}, 1, false);
        out_res = bv_ite(ctx, 32, b1, bv_const(ctx, 32, 1), bv_const(ctx, 32, 0));
        return true;
    }

    uint32_t kind = 0;
    if (!get_const_kind(1, kind)) return fail_rq("ray_query getter requires constant committed flag (0 or 1)");
    BVNodeId k_node = bv_const(ctx, 32, kind);

    if (sym == "spirv_rq_type" || sym == "spirv_rq_instance_custom_index" ||
        sym == "spirv_rq_instance_id" || sym == "spirv_rq_geometry_index" ||
        sym == "spirv_rq_primitive_index") {
        out_res = env.eval_uf(ctx, sym, {cur_st, k_node}, 32, false);
        return true;
    }
    if (sym == "spirv_rq_t") {
        out_res = env.eval_uf(ctx, "spirv_rq_t", {cur_st, k_node}, 32, true);
        return true;
    }
    if (sym == "spirv_rq_front_face") {
        BVNodeId b1 = env.eval_uf(ctx, "spirv_rq_front_face", {cur_st, k_node}, 1, false);
        out_res = bv_ite(ctx, 32, b1, bv_const(ctx, 32, 1), bv_const(ctx, 32, 0));
        return true;
    }
    if (sym == "spirv_rq_barycentrics") {
        std::vector<BVNodeId> lanes = {
            env.eval_uf(ctx, "spirv_rq_bary_0", {cur_st, k_node}, 32, true),
            env.eval_uf(ctx, "spirv_rq_bary_1", {cur_st, k_node}, 32, true),
        };
        if (inst->result()) composites[inst->result()->id()] = pad_lanes_to_4(lanes);
        return true;
    }
    if (sym == "spirv_rq_object_ray_origin" || sym == "spirv_rq_object_ray_direction") {
        std::vector<BVNodeId> lanes = {
            env.eval_uf(ctx, std::string(sym) + "_0", {cur_st, k_node}, 32, true),
            env.eval_uf(ctx, std::string(sym) + "_1", {cur_st, k_node}, 32, true),
            env.eval_uf(ctx, std::string(sym) + "_2", {cur_st, k_node}, 32, true),
        };
        if (inst->result()) composites[inst->result()->id()] = pad_lanes_to_4(lanes);
        return true;
    }
    if (sym == "spirv_rq_object_to_world_col" || sym == "spirv_rq_world_to_object_col") {
        if (inst->operand_count() < 3) return fail_rq("ray_query matrix getter requires 3 operands");
        const BVNode cn = bv_node(ctx, get_v(inst->operand(2)));
        if (cn.op != BVOp::Const || cn.imm > 3ULL) {
            return fail_rq("ray_query matrix getter requires constant column 0..3");
        }
        BVNodeId col_node = bv_const(ctx, 32, cn.imm);
        const std::string pfx = (sym == "spirv_rq_object_to_world_col") ? "spirv_rq_o2w" : "spirv_rq_w2o";
        std::vector<BVNodeId> lanes = {
            env.eval_uf(ctx, pfx + "_0", {cur_st, k_node, col_node}, 32, true),
            env.eval_uf(ctx, pfx + "_1", {cur_st, k_node, col_node}, 32, true),
            env.eval_uf(ctx, pfx + "_2", {cur_st, k_node, col_node}, 32, true),
        };
        if (inst->result()) composites[inst->result()->id()] = pad_lanes_to_4(lanes);
        return true;
    }
    return fail_rq("Unsupported MIR ray_query intrinsic: " + std::string(sym));
}

namespace spirv_detail {

bool handle_spirv_ray_query_op(
    SpirvExecContext& sc,
    SpirvExecState& cur,
    const spirv::Inst& inst,
    uint32_t /*rw*/,
    const spirv::TypeInfo* /*rti*/,
    BVNodeId& out_res) {
    BVContext& ctx = sc.ctx;
    GpuSymEnv& env = sc.env;
    auto fail_spv_rq = [&](std::string msg) -> bool {
        sc.trace.supported = false;
        sc.trace.error_msg = std::move(msg);
        return false;
    };
    auto get_v_strict = [&](spirv::Id id, BVNodeId& out) -> bool {
        auto it = cur.vals.find(id);
        if (it == cur.vals.end()) return false;
        out = it->second;
        return true;
    };

    if (inst.operands.empty()) return fail_spv_rq("Malformed OpRayQuery* instruction missing rq operand");
    const spirv::Id rq_var_id = inst.operands[0].value;
    auto rq_it = cur.rq_vars.find(rq_var_id);
    if (rq_it == cur.rq_vars.end() || !cur.rq_states.count(rq_it->second)) {
        return fail_spv_rq("Unresolved OpTypeRayQueryKHR handle in SPIR-V tracer");
    }
    const uint64_t rid = rq_it->second;
    const BVNodeId cur_st = cur.rq_states[rid];

    auto get_kind = [&](size_t op_idx, BVNodeId& out_kind) -> bool {
        if (op_idx >= inst.operands.size()) return false;
        BVNodeId raw_k = 0;
        if (!get_v_strict(inst.operands[op_idx].value, raw_k)) return false;
        BVNodeId kv = gpu_coerce_width(ctx, raw_k, 32);
        const BVNode kn = bv_node(ctx, kv);
        if (kn.op != BVOp::Const ||
            (kn.imm != static_cast<uint64_t>(spv::RayQueryIntersectionRayQueryCandidateIntersectionKHR) &&
             kn.imm != static_cast<uint64_t>(spv::RayQueryIntersectionRayQueryCommittedIntersectionKHR))) {
            return false;
        }
        out_kind = bv_const(ctx, 32, kn.imm);
        return true;
    };

    switch (inst.op) {
    case spv::OpRayQueryInitializeKHR: {
        if (inst.operands.size() != 8) return fail_spv_rq("Malformed OpRayQueryInitializeKHR");
        const spirv::Id as_id = inst.operands[1].value;
        auto ait = cur.as_refs.find(as_id);
        if (ait == cur.as_refs.end()) {
            return fail_spv_rq("Unresolved OpTypeAccelerationStructureKHR in OpRayQueryInitializeKHR");
        }
        BVNodeId v_flags = 0, v_mask = 0, v_tmin = 0, v_tmax = 0;
        if (!get_v_strict(inst.operands[2].value, v_flags) ||
            !get_v_strict(inst.operands[3].value, v_mask) ||
            !get_v_strict(inst.operands[5].value, v_tmin) ||
            !get_v_strict(inst.operands[7].value, v_tmax)) {
            return fail_spv_rq("Unresolved scalar operand in OpRayQueryInitializeKHR");
        }
        const spirv::Id orig_id = inst.operands[4].value;
        const spirv::Id dir_id = inst.operands[6].value;
        auto oit = cur.composites.find(orig_id);
        auto dit = cur.composites.find(dir_id);
        if (oit == cur.composites.end() || oit->second.size() != 3 ||
            dit == cur.composites.end() || dit->second.size() != 3) {
            return fail_spv_rq("OpRayQueryInitializeKHR origin/direction must be vec3");
        }
        std::vector<BVNodeId> args = {
            bv_const(ctx, 32, ait->second.first), bv_const(ctx, 32, ait->second.second),
            gpu_coerce_width(ctx, v_flags, 32),
            gpu_coerce_width(ctx, v_mask, 32),
            gpu_coerce_width(ctx, oit->second[0], 32),
            gpu_coerce_width(ctx, oit->second[1], 32),
            gpu_coerce_width(ctx, oit->second[2], 32),
            gpu_coerce_width(ctx, v_tmin, 32),
            gpu_coerce_width(ctx, dit->second[0], 32),
            gpu_coerce_width(ctx, dit->second[1], 32),
            gpu_coerce_width(ctx, dit->second[2], 32),
            gpu_coerce_width(ctx, v_tmax, 32),
        };
        BVNodeId nxt = env.eval_uf(ctx, "spirv_rq_init_state", args, 64, false);
        cur.rq_states[rid] = bv_ite(ctx, 64, cur.cond, nxt, cur_st);
        return true;
    }
    case spv::OpRayQueryProceedKHR: {
        out_res = env.eval_uf(ctx, "spirv_rq_proceed_ret", {cur_st}, 1, false);
        BVNodeId nxt = env.eval_uf(ctx, "spirv_rq_proceed_state", {cur_st}, 64, false);
        cur.rq_states[rid] = bv_ite(ctx, 64, cur.cond, nxt, cur_st);
        return true;
    }
    case spv::OpRayQueryTerminateKHR: {
        BVNodeId nxt = env.eval_uf(ctx, "spirv_rq_terminate_state", {cur_st}, 64, false);
        cur.rq_states[rid] = bv_ite(ctx, 64, cur.cond, nxt, cur_st);
        return true;
    }
    case spv::OpRayQueryConfirmIntersectionKHR: {
        BVNodeId nxt = env.eval_uf(ctx, "spirv_rq_confirm_state", {cur_st}, 64, false);
        cur.rq_states[rid] = bv_ite(ctx, 64, cur.cond, nxt, cur_st);
        return true;
    }
    case spv::OpRayQueryGenerateIntersectionKHR: {
        if (inst.operands.size() != 2) return fail_spv_rq("Malformed OpRayQueryGenerateIntersectionKHR");
        BVNodeId raw_t = 0;
        if (!get_v_strict(inst.operands[1].value, raw_t)) return fail_spv_rq("Unresolved hit_t in OpRayQueryGenerateIntersectionKHR");
        BVNodeId hit_t = gpu_coerce_width(ctx, raw_t, 32);
        BVNodeId nxt = env.eval_uf(ctx, "spirv_rq_generate_state", {cur_st, hit_t}, 64, false);
        cur.rq_states[rid] = bv_ite(ctx, 64, cur.cond, nxt, cur_st);
        return true;
    }
    case spv::OpRayQueryGetIntersectionCandidateAABBOpaqueKHR:
        out_res = env.eval_uf(ctx, "spirv_rq_candidate_aabb_opaque", {cur_st}, 1, false);
        return true;
    case spv::OpRayQueryGetIntersectionTypeKHR:
    case spv::OpRayQueryGetIntersectionInstanceCustomIndexKHR:
    case spv::OpRayQueryGetIntersectionInstanceIdKHR:
    case spv::OpRayQueryGetIntersectionGeometryIndexKHR:
    case spv::OpRayQueryGetIntersectionPrimitiveIndexKHR: {
        BVNodeId k_node = 0;
        if (!get_kind(1, k_node)) return fail_spv_rq("OpRayQuery getter requires constant intersection kind");
        const char* nm = (inst.op == spv::OpRayQueryGetIntersectionTypeKHR) ? "spirv_rq_type"
                       : (inst.op == spv::OpRayQueryGetIntersectionInstanceCustomIndexKHR) ? "spirv_rq_instance_custom_index"
                       : (inst.op == spv::OpRayQueryGetIntersectionInstanceIdKHR) ? "spirv_rq_instance_id"
                       : (inst.op == spv::OpRayQueryGetIntersectionGeometryIndexKHR) ? "spirv_rq_geometry_index"
                       : "spirv_rq_primitive_index";
        out_res = env.eval_uf(ctx, nm, {cur_st, k_node}, 32, false);
        return true;
    }
    case spv::OpRayQueryGetIntersectionTKHR: {
        BVNodeId k_node = 0;
        if (!get_kind(1, k_node)) return fail_spv_rq("OpRayQueryGetIntersectionTKHR requires constant intersection kind");
        out_res = env.eval_uf(ctx, "spirv_rq_t", {cur_st, k_node}, 32, true);
        return true;
    }
    case spv::OpRayQueryGetIntersectionFrontFaceKHR: {
        BVNodeId k_node = 0;
        if (!get_kind(1, k_node)) return fail_spv_rq("OpRayQueryGetIntersectionFrontFaceKHR requires constant kind");
        out_res = env.eval_uf(ctx, "spirv_rq_front_face", {cur_st, k_node}, 1, false);
        return true;
    }
    case spv::OpRayQueryGetIntersectionBarycentricsKHR: {
        BVNodeId k_node = 0;
        if (!get_kind(1, k_node)) return fail_spv_rq("OpRayQueryGetIntersectionBarycentricsKHR requires constant kind");
        cur.composites[inst.result] = {
            env.eval_uf(ctx, "spirv_rq_bary_0", {cur_st, k_node}, 32, true),
            env.eval_uf(ctx, "spirv_rq_bary_1", {cur_st, k_node}, 32, true),
        };
        return true;
    }
    case spv::OpRayQueryGetIntersectionObjectRayOriginKHR:
    case spv::OpRayQueryGetIntersectionObjectRayDirectionKHR: {
        BVNodeId k_node = 0;
        if (!get_kind(1, k_node)) return fail_spv_rq("OpRayQuery vec3 getter requires constant kind");
        const std::string pfx = (inst.op == spv::OpRayQueryGetIntersectionObjectRayOriginKHR)
            ? "spirv_rq_object_ray_origin" : "spirv_rq_object_ray_direction";
        cur.composites[inst.result] = {
            env.eval_uf(ctx, pfx + "_0", {cur_st, k_node}, 32, true),
            env.eval_uf(ctx, pfx + "_1", {cur_st, k_node}, 32, true),
            env.eval_uf(ctx, pfx + "_2", {cur_st, k_node}, 32, true),
        };
        return true;
    }
    case spv::OpRayQueryGetIntersectionObjectToWorldKHR:
    case spv::OpRayQueryGetIntersectionWorldToObjectKHR: {
        BVNodeId k_node = 0;
        if (!get_kind(1, k_node)) return fail_spv_rq("OpRayQuery matrix getter requires constant kind");
        cur.rq_mats[inst.result] = {inst.op == spv::OpRayQueryGetIntersectionObjectToWorldKHR, cur_st, k_node};
        return true;
    }
    default:
        return fail_spv_rq("Unsupported SPIR-V RayQuery opcode: " + std::to_string(inst.op));
    }
}

} // namespace spirv_detail

} // namespace brass::verify
