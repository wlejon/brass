#pragma once

#include "gpu_equiv_internal.hpp"
#include <cstdint>
#include <functional>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brass::verify {

struct GpuMirLocalCtx {
    std::vector<GpuLocalAllocInfo> local_allocs;
    std::vector<GpuSymStore> sym_local_stores;
    std::unordered_set<uint64_t> dirty_local_bases;
    uint64_t next_rq_id = 0;

    BVNodeId alloc_local(BVContext& ctx, uint32_t byte_size);

    bool resolve_local_addr(
        BVContext& ctx,
        BVNodeId addr_64,
        uint32_t& out_alloc_idx,
        uint64_t& out_base_addr,
        uint32_t& out_byte_size,
        BVNodeId& out_byte_off_64) const;

    bool try_local_load(
        BVContext& ctx,
        GpuSymEnv& env,
        GpuExecTrace& trace,
        BVNodeId cond,
        BVNodeId base_64,
        BVNodeId extra_off_64,
        uint32_t nbytes,
        const Instruction* inst,
        const std::unordered_map<uint64_t, BVNodeId>& local_slots,
        BVNodeId& out_val);

    bool try_local_store(
        BVContext& ctx,
        GpuExecTrace& trace,
        BVNodeId cond,
        BVNodeId base_64,
        BVNodeId extra_off_64,
        uint32_t nbytes,
        BVNodeId val,
        const Instruction* inst,
        std::unordered_map<uint64_t, BVNodeId>& local_slots);
};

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
    BVNodeId& out_res);

// A vector's load and store (gpu_equiv_mir_vector.cpp): false for one whose
// lanes have no value here, or that is only partly in the function's own memory.
bool trace_vector_load(BVContext& ctx, GpuSymEnv& env, GpuExecTrace& trace, GpuMirLocalCtx& locals, BVNodeId cond,
                       BVNodeId base, BVNodeId off, const Instruction* inst,
                       const std::unordered_map<uint64_t, BVNodeId>& local_slots, std::vector<BVNodeId>& lanes);
bool trace_vector_store(BVContext& ctx, GpuSymEnv& env, GpuExecTrace& trace, GpuMirLocalCtx& locals, BVNodeId cond,
                        BVNodeId demoted, BVNodeId base, BVNodeId off, const Type& type, const Instruction* inst,
                        std::unordered_map<uint64_t, BVNodeId>& local_slots, const std::vector<BVNodeId>& lanes);

} // namespace brass::verify
