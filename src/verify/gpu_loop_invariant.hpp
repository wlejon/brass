#pragma once

#include "gpu_equiv_internal.hpp"
#include <brass/mir/instruction.hpp>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brass::verify {

enum class GpuLoopDir : uint8_t {
    SignedAsc,
    UnsignedAsc,
    SignedDesc,
    UnsignedDesc,
};

struct GpuNaturalLoop {
    size_t header = 0;
    std::vector<size_t> latches;
    std::unordered_set<size_t> blocks;
    bool single_entry = true;
};

struct GpuCfgLoops {
    std::vector<size_t> rpo_rank;
    std::vector<size_t> rpo_order;
    std::unordered_map<size_t, GpuNaturalLoop> by_header;
};

struct GpuParsedLoopGuard {
    bool valid = false;
    GpuLoopDir dir = GpuLoopDir::SignedAsc;
    bool strict = true;
    BVNodeId iv_node = 0;
    BVNodeId bound_node = 0;
};

struct GpuActiveLoopCutset {
    const GpuNaturalLoop* loop = nullptr;
    uint64_t iv_key = 0;
    uint32_t iv_width = 32;
    GpuLoopDir dir = GpuLoopDir::SignedAsc;
    BVNodeId init_val = 0;
    BVNodeId body_iv = 0;
    BVNodeId entry_cond = 0;
    uint64_t stride_align = 0;
    bool require_termination = false;
    std::string label;
};

/// Returns true iff `loop.blocks` has no cycles once edges targeting `loop.header`
/// are removed (i.e., `loop` contains no nested inner loops).
bool gpu_loop_body_is_acyclic(
    const GpuNaturalLoop& loop,
    const std::unordered_map<size_t, std::vector<size_t>>& in_loop_succs);

/// Infers the largest guaranteed power-of-two factor (up to 1024) of `step_node`.
uint64_t infer_bv_pow2_align(const BVContext& ctx, BVNodeId step_node, int depth = 0) noexcept;

/// Computes CFG reverse-postorder (prioritizing loop body blocks before loop exits)
/// and extracts single/multi-latch natural loops keyed by loop header block index.
GpuCfgLoops analyze_gpu_cfg_loops(const std::vector<std::vector<size_t>>& succs);

/// Recognizes an integer comparison guarding entry to a loop body where one operand
/// matches `candidate_iv`. Returns the canonical monotonic direction and bound node.
GpuParsedLoopGuard match_loop_guard_bv(
    const BVContext& ctx,
    BVNodeId cond_for_body,
    BVNodeId candidate_iv);

/// Builds `init <= iv` (ascending) or `iv <= init` (descending), optionally
/// conjoining constant power-of-two stride alignment when `pow2_stride_align > 1`.
BVNodeId build_loop_iv_invariant(
    BVContext& ctx,
    GpuLoopDir dir,
    BVNodeId init_val,
    BVNodeId iv_val,
    uint64_t pow2_stride_align = 0);

/// Checks base and inductive step obligations under `domain` using `solve_nonzero`.
bool verify_loop_obligations(
    BVContext& ctx,
    BVNodeId domain,
    const std::vector<GpuLoopObligation>& obligations,
    uint32_t max_conflicts,
    std::string& out_diag);

/// Records the inductive step obligation if `from_idx -> dst_idx` is a back-edge of an active cutset.
bool record_backedge_loop_cutset(
    BVContext& ctx,
    const std::unordered_map<size_t, GpuActiveLoopCutset>& cutsets,
    size_t from_idx,
    size_t dst_idx,
    BVNodeId back_cond,
    BVNodeId next_iv,
    GpuExecTrace& trace);

struct PtxLoopFork {
    size_t body_idx = 0;
    size_t exit_idx = 0;
    BVNodeId body_cond = 0;
    BVNodeId exit_cond = 0;
    std::unordered_map<uint64_t, BVNodeId> body_regs;
    std::unordered_map<uint64_t, BVNodeId> exit_regs;
};

bool try_prepare_ptx_loop_cutset(
    BVContext& ctx,
    const ptx::Function& fn,
    GpuSymEnv& env,
    GpuExecTrace& trace,
    const GpuNaturalLoop& loop,
    size_t hdr_idx,
    BVNodeId cur_cond,
    const std::unordered_map<uint64_t, BVNodeId>& cur_regs,
    const std::unordered_map<std::string, size_t>& label_to_idx,
    const std::unordered_map<std::string, size_t>& param_map,
    uint32_t& cutset_seq,
    GpuActiveLoopCutset& out_cutset,
    PtxLoopFork& out_fork);

struct MirLoopFork {
    BranchTarget body_target;
    BranchTarget exit_target;
    BVNodeId body_cond = 0;
    BVNodeId exit_cond = 0;
    std::unordered_map<uint32_t, BVNodeId> body_vals;
    std::unordered_map<uint32_t, BVNodeId> exit_vals;
};

bool try_prepare_mir_loop_cutset(
    BVContext& ctx,
    const Function& fn,
    GpuSymEnv& env,
    GpuExecTrace& trace,
    const GpuNaturalLoop& loop,
    const std::unordered_map<const BasicBlock*, size_t>& bb_to_idx,
    const BasicBlock* bb,
    BVNodeId cur_cond,
    const std::unordered_map<uint32_t, BVNodeId>& cur_vals,
    uint32_t& cutset_seq,
    GpuActiveLoopCutset& out_cutset,
    MirLoopFork& out_fork);

} // namespace brass::verify
