#pragma once
#include <brass/verify/smt_equiv.hpp>
#include "bv_solver.hpp"
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brass::verify {

uint32_t type_bv_width(Type t) noexcept;

struct SymStore {
    BVNodeId guard = 0, addr = 0;
    uint32_t num_bytes = 0;
    BVNodeId val = 0;
    bool is_local_alloca = false;
    bool is_synthetic_stack_arg = false;
};

// The symbolic executor places a frame's allocas one after another from here,
// in a 4 GiB region no other address of the model reaches.
constexpr uint64_t kSymAllocaRegionBase = 0x7FFF000000000000ULL;
constexpr uint64_t kSymAllocaRegionBytes = 1ULL << 32;

// Evaluate a BV node to a concrete u64 when all its leaves are constants
// (works even under `raw_no_rewrite = true`, e.g. ZExt(Const(0, 32), 32) or
// Add(Const(base, 64), Const(off, 64))).
inline bool try_eval_const_u64(const BVContext& ctx, BVNodeId n, uint64_t& out, int depth = 16) {
    if (depth < 0 || n >= ctx.nodes().size()) return false;
    const BVNode& node = ctx.nodes()[n];
    const auto mask_w = [](uint64_t v, uint32_t w) -> uint64_t {
        return (w >= 64) ? v : (v & ((uint64_t{1} << w) - 1ULL));
    };
    if (node.width > 64) return false;
    switch (node.op) {
        case BVOp::Const:
            out = mask_w(node.imm, node.width);
            return true;
        case BVOp::ZExt: {
            uint64_t a = 0;
            if (!try_eval_const_u64(ctx, node.a, a, depth - 1)) return false;
            out = mask_w(a, node.width);
            return true;
        }
        case BVOp::SExt: {
            uint64_t a = 0;
            if (!try_eval_const_u64(ctx, node.a, a, depth - 1)) return false;
            uint32_t sw = ctx.width(node.a);
            if (sw > 0 && sw < 64 && ((a >> (sw - 1)) & 1ULL)) a |= ~((uint64_t{1} << sw) - 1ULL);
            out = mask_w(a, node.width);
            return true;
        }
        case BVOp::Extract: {
            uint64_t a = 0;
            if (!try_eval_const_u64(ctx, node.a, a, depth - 1)) return false;
            out = mask_w(a >> node.extra, node.width);
            return true;
        }
        case BVOp::Add: case BVOp::Sub: case BVOp::And: case BVOp::Or: case BVOp::Xor: {
            uint64_t a = 0, b = 0;
            if (!try_eval_const_u64(ctx, node.a, a, depth - 1) ||
                !try_eval_const_u64(ctx, node.b, b, depth - 1)) return false;
            uint64_t r = (node.op == BVOp::Add) ? (a + b)
                       : (node.op == BVOp::Sub) ? (a - b)
                       : (node.op == BVOp::And) ? (a & b)
                       : (node.op == BVOp::Or)  ? (a | b) : (a ^ b);
            out = mask_w(r, node.width);
            return true;
        }
        default:
            return false;
    }
}

// Whether a store's base address is an alloca of this frame: the alloca's own
// address, or one reached from it by pointer arithmetic (`add.ptr %slot, %off`
// executes as Add(base, off), and the context folds a constant offset into
// the address, so a constant inside the alloca region counts too). Such a
// store is frame-private and never observable past the return; counting it
// would report a pass that only reorders stores into a local array (loop
// fusion) as a miscompile.
inline bool is_alloca_address(const BVContext& ctx, BVNodeId n,
                              const std::unordered_set<uint64_t>& alloca_bases, int depth = 8,
                              uint64_t frame_lo = kSymAllocaRegionBase,
                              uint64_t frame_hi = kSymAllocaRegionBase + kSymAllocaRegionBytes) {
    const BVNode& node = ctx.nodes()[n];
    if (node.op == BVOp::Const)
        return !alloca_bases.empty() && node.imm >= frame_lo && node.imm < frame_hi;
    if (depth == 0) return false;
    // Or: the context writes an Add whose operands share no set bit (an
    // aligned slot plus a small shifted index) as an Or.
    if (node.op == BVOp::Add || node.op == BVOp::Or)
        return is_alloca_address(ctx, node.a, alloca_bases, depth - 1, frame_lo, frame_hi) ||
               is_alloca_address(ctx, node.b, alloca_bases, depth - 1, frame_lo, frame_hi);
    if (node.op == BVOp::Sub) return is_alloca_address(ctx, node.a, alloca_bases, depth - 1, frame_lo, frame_hi);
    return false;
}

struct SymGuardExit {
    BVNodeId fail_cond = 0;
    uint32_t resume_id = 0;
    std::string exit_symbol;
    std::vector<Type> state_types;
    std::vector<BVNodeId> state_vals;
    std::vector<SymStore> pre_stores;
};

struct LinearAddrKey {
    std::vector<std::pair<BVNodeId, uint64_t>> terms; // sorted by BVNodeId, non-zero coeff mod 2^64
    uint64_t offset = 0;

    bool same_base(const LinearAddrKey& o) const noexcept { return terms == o.terms; }
    bool operator==(const LinearAddrKey& o) const noexcept {
        return offset == o.offset && terms == o.terms;
    }
};

struct InitMemEnv {
    struct ByteEntry { BVNodeId addr, raw_val, val; LinearAddrKey key; };
    std::vector<ByteEntry> bytes;
    struct CallEntry { std::string sym; std::vector<BVNodeId> args; BVNodeId raw_val, ret_val; };
    std::vector<CallEntry> calls;
    std::unordered_map<std::string, BVNodeId> patchable_consts;

    BVNodeId read_init_byte(BVContext& ctx, BVNodeId byte_addr);
    BVNodeId eval_uninterpreted_call(BVContext& ctx, std::string_view sym,
                                     const std::vector<BVNodeId>& args, Type ret_type);
    BVNodeId get_patchable_const(BVContext& ctx, std::string_view sym, uint32_t width);
};

using SymVecMap = std::unordered_map<const Value*, std::vector<BVNodeId>>;

struct SymCapturedEdge {
    const BasicBlock* target = nullptr;
    BVNodeId cond = 0;
    std::vector<BVNodeId> args;
    std::vector<std::vector<BVNodeId>> vec_args;
    std::unordered_map<const Value*, BVNodeId> vals;
    SymVecMap vec_vals;
};

// One executed instruction, as SymExecRegionConfig::on_instruction sees it:
// `cond` is the path condition it ran under, `vals` / `vec_vals` the values
// so far, its own result included (which the observer may replace).
struct SymInstEvent {
    const Instruction* inst = nullptr;
    BVNodeId cond = 0;
    std::unordered_map<const Value*, BVNodeId>* vals = nullptr;
    SymVecMap* vec_vals = nullptr;
};

struct SymExecRegionConfig {
    const BasicBlock* start_block = nullptr;
    const BasicBlock* capture_block = nullptr;
    std::unordered_set<const BasicBlock*> capture_blocks;
    bool capture_on_first_visit = false;
    // Backedge depth at which `capture_block` is captured when
    // `capture_on_first_visit` is false (default 1 = single iteration; U > 1
    // composes U symbolic loop iterations before capturing).
    uint32_t capture_at_level = 1;
    // Carry only the values live into a block along its edges (not every
    // value computed before it): what a large function needs to execute in
    // time. Captured edges then hold only live values too.
    bool prune_dead_values = false;
    // When true, forbid internal uncertified solver/interval rewrites during
    // symbolic execution (required by certified equivalence & zero-SAT-search
    // certificate verification).
    bool forbid_solver_rewrites = false;
    std::unordered_map<const Value*, BVNodeId> initial_vals;
    SymVecMap initial_vec_vals;
    std::vector<SymStore> initial_stores;
    uint64_t initial_alloca_addr = kSymAllocaRegionBase;
    std::vector<std::vector<BVNodeId>> param_vec_vars;
    // Called after every instruction runs (an instruction in an unrolled loop
    // once per unrolled visit); it may replace the instruction's result.
    std::function<void(SymInstEvent&)> on_instruction;
    // True for a load whose value `on_instruction` gives: its result is then any
    // value at all until it does, with no term made of what memory holds there,
    // which after some stores is a large one.
    std::function<bool(const Instruction* load, BVNodeId base)> value_given;
    // Gives the value of a call before the executor's own handling: true when
    // it modelled the call, with the result in `scalar` (a scalar result) or
    // `lanes` (a vector result). Calls it declines go to the executor, which
    // refuses calls it cannot show are pure.
    std::function<bool(const Instruction* call, const std::vector<BVNodeId>& args, BVNodeId cond,
                       BVNodeId& scalar, std::vector<BVNodeId>& lanes)> model_call;
    // Optional stateful call model receiving the live path condition `cond`
    // (narrowable when a callee traps or fails to complete) and live store log
    // `stores` so inlined callees observe prior stores and append new stores.
    std::function<bool(const Instruction* call, const std::vector<BVNodeId>& args, BVNodeId& cond,
                       std::vector<SymStore>& stores, BVNodeId& scalar, std::vector<BVNodeId>& lanes)>
        model_call_with_mem;
    // With this, `invoke`, `landing_pad` and `throw` are executed too. Asked of
    // an invoke once model_call_with_mem has modelled its call: under which
    // condition the callee throws, and what. That way goes to the unwind
    // target, whose landing pad has the value; the others go on. A `throw`, and
    // no plain call, adds to SymExecOutput::thrown: of a callee that throws
    // out of the function the model keeps its own account.
    std::function<void(const Instruction* invoke, BVNodeId& throws, BVNodeId& thrown)> model_throw;
};

struct SymExecOutput {
    bool supported = true;
    bool has_type_error = false;
    bool hit_truncation = false;
    std::string error_msg;
    BVNodeId completed = 0;
    BVNodeId guard_failed = 0;
    BVNodeId trapped = 0;
    BVNodeId div_ub_trapped = 0;
    BVNodeId sdiv_ovf_trapped = 0;
    BVNodeId returned = 0;
    BVNodeId ret_val = 0;
    // Where the function ends in a `throw` of its own, and what it throws.
    BVNodeId thrown = 0;
    BVNodeId thrown_val = 0;
    std::vector<BVNodeId> ret_vec;
    std::vector<SymStore> stores;
    std::vector<SymGuardExit> guard_exits;
    std::vector<SymCapturedEdge> captured_edges;
    uint64_t next_alloca_addr = kSymAllocaRegionBase;
};

BVNodeId coerce_width(BVContext& ctx, BVNodeId node, uint32_t target_w, bool sign_ext = false);

bool symbolically_execute_vec_inst(
    BVContext& ctx,
    InitMemEnv& init_mem,
    SymExecOutput& out,
    BVNodeId cur_cond,
    const Instruction* inst,
    std::unordered_map<const Value*, BVNodeId>& vals,
    SymVecMap& vec_vals,
    const std::unordered_set<uint64_t>& alloca_bases);

struct SymScalarExecState {
    BVContext& ctx;
    const Function& fn;
    InitMemEnv& init_mem;
    const EquivOptions& opts;
    const SymExecRegionConfig& region_cfg;
    SymExecOutput& out;
    const std::vector<const BasicBlock*>& rpo;
    size_t bi = 0;
    uint32_t level = 0;
    uint32_t ret_w = 0;
    BVNodeId& cur_cond;
    std::unordered_map<const Value*, BVNodeId>& vals;
    SymVecMap& vec_vals;
    uint64_t& next_alloca_addr;
    std::unordered_set<uint64_t>& alloca_bases;
    BVNodeId& tls_reg_val;
    BVNodeId& sp_reg_val;
    std::function<void(size_t, uint32_t, BVNodeId, const BranchTarget&,
                       const std::unordered_map<const Value*, BVNodeId>&,
                       const SymVecMap&)> route_branch;
};

// Executes one MIR instruction in `st`. Returns false only when `out.supported`
// became false (caller must return `out` immediately).
bool symbolically_execute_scalar_inst(SymScalarExecState& st, const Instruction* inst);

BVNodeId make_byte_addr_offset(BVContext& ctx, BVNodeId base, int64_t off);

BVNodeId read_byte_at(BVContext& ctx, InitMemEnv& init_mem,
                      const std::vector<SymStore>& stores, BVNodeId byte_addr);

BVNodeId read_memory_bv(BVContext& ctx, InitMemEnv& init_mem,
                        const std::vector<SymStore>& stores, BVNodeId addr, uint32_t num_bytes);

BVNodeId read_memory_bv_offset(BVContext& ctx, InitMemEnv& init_mem,
                               const std::vector<SymStore>& stores,
                               BVNodeId base, int64_t base_off, uint32_t num_bytes);

void push_store_bytes_offset(BVContext& ctx, std::vector<SymStore>& stores,
                             BVNodeId guard, BVNodeId base, int64_t base_off,
                             uint32_t num_bytes, BVNodeId val, bool is_local);

SymExecOutput symbolically_execute_mir(
    BVContext& ctx,
    const Function& fn,
    const std::vector<BVNodeId>& param_vars,
    InitMemEnv& init_mem,
    const EquivOptions& opts);

SymExecOutput symbolically_execute_mir_region(
    BVContext& ctx,
    const Function& fn,
    const std::vector<BVNodeId>& param_vars,
    InitMemEnv& init_mem,
    const EquivOptions& opts,
    const SymExecRegionConfig& region_cfg);

} // namespace brass::verify
