#pragma once

#include "gpu_equiv_internal.hpp"
#include "gpu_loop_invariant.hpp"
#include <spirv/unified1/GLSL.std.450.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brass::verify::spirv_detail {

struct SpirvAccessChainInfo {
    bool is_push_const = false;
    bool is_workgroup = false;
    bool is_local = false;
    bool is_desc_buf = false;
    bool is_stage_out = false;
    uint32_t index = 0;       // push-constant member index or workgroup array index
    BVNodeId elem_idx = 0;
    bool is_direct = false;
    BVNodeId direct_val = 0;
    uint64_t stage_out_addr = 0;
    spirv::Id wg_cur_ty = 0;
    uint64_t local_base = 0;
    uint32_t local_elem_bytes = 4;
    spirv::Id local_cur_ty = 0;
    uint32_t desc_buf_elem_bytes = 4;
    bool desc_buf_is_storage = false;
};

struct SpirvDescBufInfo {
    uint32_t set = 0;
    uint32_t binding = 0;
    uint32_t row_bytes = 4;
    bool is_storage = false;
};

struct SpirvDescImgInfo {
    uint32_t set = 0;
    uint32_t binding = 0;
    uint32_t desc_sig = 0;
    uint32_t n_coords = 2;
    uint32_t sampled = 0;
    int32_t sampler_set = -1;
    int32_t sampler_binding = -1;
    bool is_combined = false;
    bool from_combined = false;
};

struct SpirvStageOutInfo {
    uint64_t base_addr = 0;
    uint32_t lanes = 1;
};

struct SpirvLocalVarInfo {
    uint64_t base_addr = 0;
    spirv::Id pointee_ty = 0;
    uint32_t elem_bytes = 4;
    uint32_t byte_size = 0;
};

struct SpirvRqMatInfo {
    bool is_o2w = true;
    BVNodeId rq_state = 0;
    BVNodeId kind = 0;
};

struct SpirvModuleInfo {
    std::unordered_map<spirv::Id, uint32_t> builtin_map;
    std::unordered_map<spirv::Id, uint32_t> spec_id_map;
    std::unordered_map<spirv::Id, uint32_t> location_map;
    std::unordered_set<spirv::Id> flat_vars;
    std::unordered_set<spirv::Id> nopersp_vars;
    std::unordered_map<spirv::Id, uint32_t> desc_set_map;
    std::unordered_map<spirv::Id, uint32_t> desc_binding_map;
    std::unordered_set<spirv::Id> block_structs;
    std::unordered_map<spirv::Id, SpirvDescImgInfo> img_type_info;
    std::unordered_map<spirv::Id, SpirvDescBufInfo> desc_buf_vars;
    std::unordered_map<spirv::Id, SpirvDescImgInfo> desc_img_vars;
    std::unordered_map<spirv::Id, std::pair<uint32_t, uint32_t>> desc_sampler_vars;
    std::unordered_map<spirv::Id, std::pair<uint32_t, uint32_t>> desc_as_vars;
    std::unordered_map<spirv::Id, uint32_t> array_strides;
    std::unordered_map<uint64_t, uint32_t> member_offsets;
    std::unordered_map<spirv::Id, std::vector<spirv::Id>> struct_members;
    std::unordered_map<spirv::Id, spirv::Id> value_types;
    spirv::Id pc_struct_id = 0;
    spirv::Id push_const_var = 0;

    std::unordered_map<spirv::Id, BVNodeId> global_vals;
    std::unordered_map<spirv::Id, std::vector<BVNodeId>> global_composites;
    std::unordered_map<spirv::Id, std::vector<BVNodeId>> var_composites;
    std::unordered_map<spirv::Id, BVNodeId> var_scalars;
    std::unordered_map<spirv::Id, uint32_t> workgroup_var_idx;
    std::unordered_map<spirv::Id, spirv::Id> workgroup_var_type;
    std::unordered_map<spirv::Id, SpirvLocalVarInfo> private_vars;
    std::unordered_map<spirv::Id, spirv::Id> array_len_id;
    std::unordered_map<spirv::Id, uint32_t> wg_size_spec_axis;
    std::unordered_map<spirv::Id, SpirvStageOutInfo> stage_out_base;
    std::unordered_set<spirv::Id> const_ids;
    std::unordered_set<spirv::Id> signed_i32_types;
    std::unordered_map<spirv::Id, const spirv::Function*> fn_by_id;
    uint64_t next_local_id = 0;

    uint32_t resolve_array_dim(BVContext& ctx, spirv::Id ty_id, const spirv::TypeInfo* ati) const;
};

struct SpirvExecState {
    size_t block_idx = 0;
    BVNodeId cond = 0;
    BVNodeId demoted = 0;
    std::unordered_map<spirv::Id, BVNodeId> vals = {};
    std::unordered_map<spirv::Id, std::vector<BVNodeId>> composites = {};
    std::unordered_map<spirv::Id, SpirvAccessChainInfo> chains = {};
    std::unordered_map<spirv::Id, SpirvDescImgInfo> img_refs = {};
    std::unordered_map<spirv::Id, std::pair<uint32_t, uint32_t>> sampler_refs = {};
    std::unordered_map<spirv::Id, std::pair<uint32_t, uint32_t>> as_refs = {};
    std::unordered_map<spirv::Id, SpirvLocalVarInfo> local_vars = {};
    std::unordered_map<uint64_t, BVNodeId> local_slots = {};
    std::unordered_map<spirv::Id, uint64_t> rq_vars = {};
    std::unordered_map<uint64_t, BVNodeId> rq_states = {};
    std::unordered_map<spirv::Id, SpirvRqMatInfo> rq_mats = {};
};

struct SpirvExecContext {
    BVContext& ctx;
    const spirv::Module& mod;
    GpuSymEnv& env;
    const EquivOptions& opts;
    SpirvModuleInfo& minfo;
    GpuExecTrace& trace;
    std::unordered_map<BVNodeId, BVNodeId> safe_div_orig;
    std::vector<GpuSymStore> sym_local_stores;
    std::unordered_set<uint64_t> dirty_local_bases;
    uint32_t barrier_seq = 0;
    uint32_t total_steps = 0;
    uint32_t step_budget = 512;
};

uint32_t spirv_type_width(const spirv::Module& mod, spirv::Id type_id, bool* out_is_float = nullptr);
uint32_t spirv_leaf_elem_bytes(const spirv::Module& mod, spirv::Id type_id);
const spirv::Function* find_spirv_entry_function(const spirv::Module& mod);

void collect_spirv_module_info(
    BVContext& ctx,
    const spirv::Module& mod,
    GpuSymEnv& env,
    GpuExecTrace& trace,
    SpirvModuleInfo& out);

bool callee_is_pure_scalar(
    const spirv::Module& mod,
    const spirv::Function& fn,
    const SpirvModuleInfo& minfo,
    std::unordered_set<spirv::Id>& visiting);

void init_local_variable(
    SpirvExecContext& sc,
    SpirvExecState& cur,
    spirv::Id var_id,
    spirv::Id ptr_ty_id,
    spirv::Id init_id);

bool handle_glsl_ext_inst(
    SpirvExecContext& sc,
    SpirvExecState& cur,
    const spirv::Inst& inst,
    uint32_t rw,
    BVNodeId& out_res);

bool execute_spirv_function_body(
    SpirvExecContext& sc,
    const spirv::Function& fn,
    SpirvExecState init_state,
    uint32_t call_depth,
    BVNodeId& out_ret_val,
    std::vector<BVNodeId>& out_ret_comp,
    std::unordered_map<uint64_t, BVNodeId>* out_local_slots = nullptr,
    BVNodeId* out_demoted = nullptr);

void handle_spirv_access_chain(
    SpirvExecContext& sc,
    SpirvExecState& cur,
    const spirv::Inst& inst,
    const spirv::TypeInfo* rti,
    BVNodeId& out_res);

void handle_spirv_load(
    SpirvExecContext& sc,
    SpirvExecState& cur,
    const spirv::Inst& inst,
    uint32_t rw,
    const spirv::TypeInfo* rti,
    BVNodeId& out_res);

void handle_spirv_store(
    SpirvExecContext& sc,
    SpirvExecState& cur,
    const spirv::Inst& inst);

bool handle_spirv_image_and_desc_op(
    SpirvExecContext& sc,
    SpirvExecState& cur,
    const spirv::Inst& inst,
    uint32_t rw,
    bool is_fl,
    const spirv::TypeInfo* rti,
    BVNodeId& out_res);

bool handle_spirv_ray_query_op(
    SpirvExecContext& sc,
    SpirvExecState& cur,
    const spirv::Inst& inst,
    uint32_t rw,
    const spirv::TypeInfo* rti,
    BVNodeId& out_res);

bool handle_spirv_graphics_op(
    SpirvExecContext& sc,
    SpirvExecState& cur,
    const spirv::Inst& inst,
    uint32_t rw,
    bool is_fl,
    const spirv::TypeInfo* rti,
    BVNodeId& out_res);

bool handle_spirv_atomic(
    SpirvExecContext& sc,
    SpirvExecState& cur,
    const spirv::Inst& inst,
    uint32_t rw,
    const spirv::TypeInfo* rti,
    BVNodeId& out_res);

bool handle_spirv_function_call(
    SpirvExecContext& sc,
    SpirvExecState& cur,
    const spirv::Inst& inst,
    uint32_t call_depth,
    uint32_t rw,
    bool is_fl,
    const spirv::TypeInfo* rti,
    BVNodeId& out_res);

struct SpirvLoopFork {
    spirv::Id from_lbl = 0;
    spirv::Id body_lbl = 0;
    spirv::Id exit_lbl = 0;
    BVNodeId body_cond = 0;
    BVNodeId exit_cond = 0;
    SpirvExecState body_state;
    SpirvExecState exit_state;
};

bool try_prepare_spirv_loop_cutset(
    SpirvExecContext& sc,
    const spirv::Function& fn,
    const SpirvExecState& cur,
    const GpuNaturalLoop& loop,
    const std::unordered_map<spirv::Id, size_t>& label_to_idx,
    uint32_t& cutset_seq,
    GpuActiveLoopCutset& out_cutset,
    SpirvLoopFork& out_fork);

} // namespace brass::verify::spirv_detail
