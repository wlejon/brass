#pragma once

#include "bv_solver.hpp"
#include <brass/verify/gpu_equiv.hpp>
#include <brass/verify/gpu_kernel_prover.hpp>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace brass::verify {

constexpr uint64_t kGpuSharedBase0 = 0x3000000000000000ULL;
constexpr uint64_t kGpuLocalBase0 = 0x5000000000000000ULL;
constexpr uint64_t kGpuSharedStride = 0x10000000ULL;
constexpr uint64_t kGpuSharedWindowHalf = 0x08000000ULL;

struct GpuLocalAllocInfo {
    uint32_t alloc_idx = 0;
    uint32_t byte_size = 0;
    uint64_t sym_base_addr = 0;
};

struct GpuSharedAllocInfo {
    uint32_t array_idx = 0;
    uint32_t elem_count = 0;
    uint32_t elem_bytes = 4;
    uint64_t sym_base_addr = 0;
};

struct GpuSymStore {
    BVNodeId guard = 0;
    BVNodeId addr = 0;
    uint32_t num_bytes = 0;
    BVNodeId val = 0;
};

struct GpuSymAccess {
    BVNodeId guard = 0;
    bool is_shared = false;
    bool is_local = false;
    bool is_store = false;
    bool addr_resolved = false;
    uint32_t region_index = UINT32_MAX;
    BVNodeId elem_index_32 = 0;
    BVNodeId byte_offset_64 = 0;
    BVNodeId full_addr_64 = 0;
    uint32_t access_bytes = 4;
    uint32_t required_align = 4;
    uint32_t shared_elem_count = 0;
    uint32_t shared_elem_bytes = 4;
    uint32_t local_byte_size = 0;
    const Instruction* source_inst = nullptr;
};

struct GpuSymBarrier {
    BVNodeId reach_cond = 0;
    BVNodeId barrier_id = 0;
    bool is_subgroup_collective = false;
    uint32_t inst_index = 0;
};

struct GpuLoopObligation {
    BVNodeId entry_cond = 0;
    BVNodeId base_check = 0;
    BVNodeId step_cond = 0;
    BVNodeId step_check = 0;
    std::string label;
};

struct GpuSymAtomic {
    BVNodeId reach_cond = 0;
    BVNodeId addr = 0;
    uint32_t num_bytes = 0;
    uint32_t op_tag = 0;      // 1=add,2=smin,3=umin,4=smax,5=umax,6=exch,7=and,8=or,9=xor,10=cas,11=fadd
    uint32_t scope = 0;
    uint64_t semantics = 0;   // low 32b: main/equal semantics; high 32b: unequal semantics (CAS)
    BVNodeId arg = 0;
    BVNodeId cmp = 0;         // non-zero only for CAS
};

struct GpuExecTrace {
    bool supported = true;
    std::string error_msg;
    BVNodeId completed = 0;
    BVNodeId trapped = 0;
    BVNodeId returned = 0;
    BVNodeId domain_assumption = 0; // Inductive loop-exit assumptions (exit_dom)
    BVNodeId div_zero_safe = 0;     // Proof obligation: every reachable int div/rem has divisor != 0
    std::vector<GpuSharedAllocInfo> shared_allocs;
    std::vector<GpuSymStore> global_stores;
    std::vector<GpuSymStore> shared_stores;
    std::vector<GpuSymAtomic> atomics;
    std::vector<GpuSymAccess> accesses;
    std::vector<GpuSymBarrier> barriers;
    std::vector<GpuLoopObligation> loop_obligations;
};

struct GpuSymEnv {
    std::vector<BVNodeId> param_vars;
    std::vector<Type> param_types;
    BVNodeId tid[3] = {0, 0, 0};
    BVNodeId ntid[3] = {0, 0, 0};
    BVNodeId ctaid[3] = {0, 0, 0};
    BVNodeId nctaid[3] = {0, 0, 0};
    BVNodeId raw_subgroup_lane = 0;
    BVNodeId laneid = 0;
    BVNodeId lanebase = 0;
    BVNodeId global_tid[3] = {0, 0, 0};
    BVNodeId coord_bounds = 0;

    struct ByteEntry {
        BVNodeId addr = 0;
        BVNodeId val = 0;
    };
    std::vector<ByteEntry> global_init_bytes;
    std::vector<ByteEntry> shared_init_bytes;

    struct UfEntry {
        std::string sym;
        std::vector<BVNodeId> args;
        BVNodeId ret_val = 0;
    };
    struct UfKey {
        std::string sym;
        uint32_t ret_width = 0;
        std::vector<BVNodeId> args;
        bool operator==(const UfKey& o) const noexcept {
            return ret_width == o.ret_width && sym == o.sym && args == o.args;
        }
    };
    struct UfKeyHash {
        size_t operator()(const UfKey& k) const noexcept {
            size_t h = std::hash<std::string>{}(k.sym) ^ (size_t{k.ret_width} * 0x9e3779b97f4a7c15ULL);
            for (BVNodeId a : k.args) h ^= std::hash<uint32_t>{}(a) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };
    std::vector<UfEntry> uf_calls;
    std::unordered_map<UfKey, size_t, UfKeyHash> uf_exact_cache;
    std::unordered_map<std::string, std::vector<size_t>> uf_by_sym;
    std::unordered_map<std::string, std::vector<size_t>> uf_phase1_seq;
    std::unordered_map<std::string, size_t> uf_phase2_seen;
    bool uf_in_phase2 = false;
    // Optional certified congruence-lemma hook (used by MIR<->SPIR-V proof bundles):
    // given a candidate `args_ne` (1-bit), returns true iff it proved and recorded
    // `domain & args_ne` as an explicit LRAT-certified lemma VC in the bundle.
    std::function<bool(BVNodeId)> uf_certify_args_eq;
    void begin_uf_phase2() {
        uf_phase2_seen.clear();
        uf_in_phase2 = true;
    }
    void copy_uf_state_from(const GpuSymEnv& src) {
        uf_calls = src.uf_calls;
        uf_exact_cache = src.uf_exact_cache;
        uf_by_sym = src.uf_by_sym;
    }
    bool abstract_uf = false;
    bool reset_shared_at_barrier = false;
    uint32_t shared_bar_epoch = 0;
    BVNodeId subgroup_id = 0;
    uint32_t subgroup_size = 32;
    bool inductive_loops = false;
    bool exact_loop_exit_reachability = false;
    bool forbid_solver_rewrites = false;
    bool record_shared_atomics = false;
    GpuShaderStage stage = GpuShaderStage::Compute;
    uint32_t global_loop_epoch = 0;

    BVNodeId read_init_byte(BVContext& ctx, std::vector<ByteEntry>& table, std::string_view prefix, BVNodeId byte_addr);
    BVNodeId read_mem(BVContext& ctx, bool is_shared, const std::vector<GpuSymStore>& stores, BVNodeId addr, uint32_t num_bytes);
    BVNodeId eval_uf(BVContext& ctx, std::string_view sym, const std::vector<BVNodeId>& args, uint32_t ret_width, bool is_float = false);
    BVNodeId eval_shuffle_mode(BVContext& ctx, uint32_t mode, BVNodeId val32, BVNodeId delta32);
};

uint32_t gpu_type_bv_width(Type t) noexcept;
BVNodeId gpu_coerce_width(BVContext& ctx, BVNodeId node, uint32_t target_w, bool sign_ext = false);
uint32_t shift_for_elem_bytes(uint32_t elem_bytes) noexcept;
BVNodeId extract_shared_elem_index_32(BVContext& ctx, BVNodeId byte_off_64, uint32_t shift);
BVNodeId gpu_add_addr64(BVContext& ctx, BVNodeId a, BVNodeId b);
BVNodeId gpu_mul_or_shl(BVContext& ctx, uint32_t w, BVNodeId a, BVNodeId b);
BVNodeId gpu_merge_path_cond(BVContext& ctx, BVNodeId a, BVNodeId b);

// A copy, not a reference into the node table: callers hold it across calls
// that add nodes, and a reference dies when the table grows.
inline BVNode bv_node(const BVContext& ctx, BVNodeId id) noexcept { return ctx.nodes()[id]; }
inline BVNodeId bv_true(BVContext& ctx) { return ctx.make_const(1, 1); }
inline BVNodeId bv_false(BVContext& ctx) { return ctx.make_const(0, 1); }
inline BVNodeId bv_const(BVContext& ctx, uint32_t w, uint64_t v) { return ctx.make_const(v, w); }
// A tracer checks this before each instruction and gives the trace up when it
// holds (EquivOptions::max_term_nodes).
inline bool gpu_term_budget_exceeded(const BVContext& ctx, const EquivOptions& opts) noexcept {
    return opts.max_term_nodes != 0 && ctx.nodes().size() > opts.max_term_nodes;
}
inline constexpr const char* kGpuTermBudgetMsg = "GPU symbolic execution exceeded its term-node budget";
inline BVNodeId bv_bin(BVContext& ctx, BVOp op, uint32_t w, BVNodeId a, BVNodeId b) { return ctx.make_binary(op, a, b, w); }
inline BVNodeId bv_un(BVContext& ctx, BVOp op, uint32_t w, BVNodeId a) { return ctx.make_unary(op, a, w); }
inline BVNodeId bv_ite(BVContext& ctx, uint32_t /*w*/, BVNodeId c, BVNodeId t, BVNodeId f) { return ctx.make_ite(c, t, f); }
inline BVNodeId bv_ext(BVContext& ctx, bool is_signed, uint32_t target_w, BVNodeId a) {
    uint32_t cw = ctx.width(a);
    if (cw >= target_w) return a;
    return is_signed ? ctx.make_sext(a, target_w - cw) : ctx.make_zext(a, target_w - cw);
}
inline BVNodeId bv_extract(BVContext& ctx, uint32_t hi, uint32_t lo, BVNodeId a) { return ctx.make_extract(a, hi, lo); }

inline BVNodeId gpu_effective_write_cond(BVContext& ctx, BVNodeId cond, BVNodeId demoted) {
    if (demoted == 0) return cond;
    const BVNode dn = bv_node(ctx, demoted);
    if (dn.op == BVOp::Const && dn.imm == 0) return cond;
    if (dn.op == BVOp::Const && dn.imm == 1) return bv_false(ctx);
    return bv_bin(ctx, BVOp::And, 1, cond, bv_un(ctx, BVOp::Not, 1, demoted));
}

void record_global_access(
    BVContext& ctx,
    GpuExecTrace& trace,
    const GpuSymEnv& env,
    BVNodeId guard,
    bool is_store,
    BVNodeId full_addr,
    uint32_t access_bytes,
    uint32_t required_align = 0,
    const Instruction* source_inst = nullptr);

void record_shared_access(
    BVContext& ctx,
    GpuExecTrace& trace,
    BVNodeId guard,
    bool is_store,
    uint32_t array_idx,
    BVNodeId elem_idx_32,
    uint32_t access_bytes,
    BVNodeId raw_byte_off_64 = 0,
    const Instruction* source_inst = nullptr);

void record_local_access(
    BVContext& ctx,
    GpuExecTrace& trace,
    BVNodeId guard,
    bool is_store,
    uint32_t local_idx,
    BVNodeId byte_offset_64,
    uint32_t access_bytes,
    uint32_t local_byte_size,
    const Instruction* source_inst = nullptr);

bool extract_gpu_desc_space_key(
    const BVContext& ctx,
    BVNodeId addr,
    uint64_t& out_key,
    uint64_t& out_max_low36) noexcept;

void merge_gpu_local_slots_sound(
    BVContext& ctx,
    std::unordered_map<uint64_t, BVNodeId>& dst_slots,
    const std::unordered_map<uint64_t, BVNodeId>& src_slots,
    BVNodeId edge_cond,
    std::unordered_set<uint64_t>& dirty_bases);

void init_gpu_sym_env(
    BVContext& ctx,
    GpuSymEnv& env,
    const std::vector<Type>& param_types,
    std::string_view thread_suffix = "",
    const uint32_t* fixed_ntid = nullptr,
    const uint32_t* max_tid_bounds = nullptr,
    const uint32_t* max_ctaid_bounds = nullptr);

bool resolve_shared_address(
    BVContext& ctx,
    BVNodeId addr_64,
    const std::vector<GpuSharedAllocInfo>& shared_allocs,
    uint32_t& out_array_idx,
    BVNodeId& out_byte_offset_64,
    BVNodeId& out_elem_index_32);

bool resolve_global_address(
    BVContext& ctx,
    BVNodeId addr_64,
    const GpuSymEnv& env,
    uint32_t& out_param_idx,
    BVNodeId& out_byte_offset_64);

BVNodeId make_shared_canonical_addr(
    BVContext& ctx,
    uint32_t array_idx,
    BVNodeId elem_index_32,
    uint32_t elem_bytes);

void collect_mir_desc_buffer_row_bytes(
    const Function& fn,
    std::unordered_map<uint64_t, uint32_t>& out_row_bytes);

bool handle_mir_desc_and_image_call(
    BVContext& ctx,
    GpuSymEnv& env,
    GpuExecTrace& trace,
    const Instruction* inst,
    std::string_view sym,
    BVNodeId reach_cond,
    const std::unordered_map<uint64_t, uint32_t>& desc_row_bytes,
    std::unordered_map<uint32_t, std::vector<BVNodeId>>& composites,
    const std::function<BVNodeId(const Value*)>& get_v,
    BVNodeId& out_res);

bool handle_mir_extra_math_call(
    BVContext& ctx,
    GpuSymEnv& env,
    const Instruction* inst,
    std::string_view sym,
    uint32_t rw,
    const std::function<BVNodeId(const Value*)>& get_v,
    BVNodeId& out_res);

GpuExecTrace execute_gpu_mir(
    BVContext& ctx,
    const Function& fn,
    GpuSymEnv& env,
    const EquivOptions& opts);

GpuExecTrace execute_gpu_spirv(
    BVContext& ctx,
    const spirv::Module& mod,
    GpuSymEnv& env,
    const EquivOptions& opts);

GpuExecTrace execute_gpu_ptx(
    BVContext& ctx,
    const ptx::Function& fn,
    GpuSymEnv& env,
    const EquivOptions& opts);

BVNodeId build_gpu_atomics_diff(
    BVContext& ctx,
    const std::vector<GpuSymAtomic>& a,
    const std::vector<GpuSymAtomic>& b);

EquivResult compare_gpu_traces(
    BVContext& ctx,
    GpuSymEnv& env,
    const GpuExecTrace& trace_a,
    const GpuExecTrace& trace_b,
    std::string_view label_a,
    std::string_view label_b,
    std::string* err_out,
    const EquivOptions& opts);

GpuMemorySafetyResult check_trace_memory_safety(
    BVContext& ctx,
    const GpuSymEnv& env,
    const GpuExecTrace& trace,
    const GpuProverOptions& opts,
    bool has_static_shared = true);

} // namespace brass::verify
