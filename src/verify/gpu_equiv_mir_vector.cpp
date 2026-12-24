// Loads and stores of a vector in the GPU MIR tracer: one access of the whole
// width (what bounds and alignment are proven of), its value a lane at a time.

#include "gpu_equiv_internal.hpp"
#include "gpu_equiv_rayquery.hpp"

namespace brass::verify {
namespace {

// `base` moved on by lane `l` of `eb` bytes; 0 for no offset at all.
BVNodeId lane_offset(BVContext& ctx, BVNodeId off, uint32_t l, uint32_t eb) {
    if (l == 0) return off;
    const BVNodeId by = bv_const(ctx, 64, uint64_t(l) * eb);
    return off ? gpu_add_addr64(ctx, off, by) : by;
}

bool lane_width(const Type& t, uint32_t& ew) {
    ew = gpu_type_bv_width(t.element_type());
    return ew >= 8 && ew <= 64;
}

} // namespace

bool trace_vector_load(BVContext& ctx, GpuSymEnv& env, GpuExecTrace& trace, GpuMirLocalCtx& locals, BVNodeId cond,
                       BVNodeId base, BVNodeId off, const Instruction* inst,
                       const std::unordered_map<uint64_t, BVNodeId>& local_slots, std::vector<BVNodeId>& lanes) {
    uint32_t ew = 0;
    const uint32_t count = inst->type().vector_lanes();
    if (!inst->result() || count == 0 || !lane_width(inst->type(), ew)) return false;
    const uint32_t eb = ew / 8;
    const BVNodeId addr = off ? gpu_add_addr64(ctx, base, off) : base;
    lanes.assign(count, 0);
    bool local = false;
    for (uint32_t l = 0; l < count; ++l) {
        if (l == 0 || local) {
            local = locals.try_local_load(ctx, env, trace, cond, base, lane_offset(ctx, off, l, eb), eb, inst, local_slots, lanes[l]);
            if (l != 0 && !local) return false;
        }
        if (l == 0 && !local) record_global_access(ctx, trace, env, cond, false, addr, count * eb, 0, inst);
        if (!local) lanes[l] = env.read_mem(ctx, false, trace.global_stores, lane_offset(ctx, addr, l, eb), eb);
    }
    return true;
}

bool trace_vector_store(BVContext& ctx, GpuSymEnv& env, GpuExecTrace& trace, GpuMirLocalCtx& locals, BVNodeId cond,
                        BVNodeId demoted, BVNodeId base, BVNodeId off, const Type& type, const Instruction* inst,
                        std::unordered_map<uint64_t, BVNodeId>& local_slots, const std::vector<BVNodeId>& lanes) {
    uint32_t ew = 0;
    if (lanes.empty() || lanes.size() != type.vector_lanes() || !lane_width(type, ew)) return false;
    const uint32_t eb = ew / 8;
    const uint32_t count = static_cast<uint32_t>(lanes.size());
    const BVNodeId addr = off ? gpu_add_addr64(ctx, base, off) : base;
    const BVNodeId wcond = gpu_effective_write_cond(ctx, cond, demoted);
    bool local = false;
    for (uint32_t l = 0; l < count; ++l) {
        const BVNodeId val = gpu_coerce_width(ctx, lanes[l], ew, false);
        if (l == 0 || local) {
            local = locals.try_local_store(ctx, trace, cond, base, lane_offset(ctx, off, l, eb), eb, val, inst, local_slots);
            if (l != 0 && !local) return false;
        }
        if (l == 0 && !local) record_global_access(ctx, trace, env, cond, true, addr, count * eb, 0, inst);
        if (!local) trace.global_stores.push_back({wcond, lane_offset(ctx, addr, l, eb), eb, val});
    }
    return true;
}

} // namespace brass::verify
