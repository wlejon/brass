#pragma once

#include "gpu_equiv_internal.hpp"
#include "gpu_equiv_spirv_internal.hpp"
#include <functional>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace brass::verify {

bool handle_mir_graphics_call(
    BVContext& ctx,
    GpuSymEnv& env,
    GpuExecTrace& trace,
    const Instruction* inst,
    std::string_view sym,
    BVNodeId reach_cond,
    BVNodeId& demoted,
    std::unordered_map<uint32_t, std::vector<BVNodeId>>& composites,
    const std::function<BVNodeId(const Value*)>& get_v,
    BVNodeId& out_res);

namespace spirv_detail {

bool handle_spirv_graphics_op(
    SpirvExecContext& sc,
    SpirvExecState& cur,
    const spirv::Inst& inst,
    uint32_t rw,
    bool is_fl,
    const spirv::TypeInfo* rti,
    BVNodeId& out_res);

} // namespace spirv_detail

} // namespace brass::verify
