#pragma once

#include <brass/codegen/lir.hpp>
#include <brass/mir/function.hpp>
#include <brass/verify/smt_equiv.hpp>
#include "mir_sym_exec.hpp"

#include <array>
#include <string>
#include <vector>

namespace brass::verify {

/// Shared initial architectural register & EFLAGS state at function entry so
/// pre-RA and post-RA executions observe identical entry registers (pinned TLS
/// reg, callee-saved regs, etc.) while keeping vregs and spill slots isolated.
struct X64EntryInitEnv {
    std::array<BVNodeId, 16> gprs{};
    std::array<BVNodeId, 16> xmms{};
    std::array<BVNodeId, 16> xmm_q2{};
    std::array<BVNodeId, 16> xmm_q3{};
    BVNodeId zf = 0, cf = 0, sf = 0, of = 0, pf = 0;
    bool initialized = false;

    void ensure_init(BVContext& ctx);
};

struct X64LirExecResult {
    bool supported = true;
    bool hit_truncation = false;
    std::string error_msg;
    BVNodeId completed = 0;
    BVNodeId trapped = 0;
    BVNodeId returned = 0;
    BVNodeId ret_val = 0;
    std::vector<BVNodeId> ret_vec;
    std::array<BVNodeId, 16> ret_gprs{};
    std::array<BVNodeId, 16> ret_xmms{};
    std::vector<SymStore> stores;
    // `{path_cond, addr}` for every non-local caller-memory load or store executed by LIR.
    std::vector<std::pair<BVNodeId, BVNodeId>> caller_mem_accesses;
};

uint32_t x64_mir_type_width(Type t);

/// Symbolically execute a full x64 `LirFunction` (either pre-RA with VRegs or
/// post-RA with PRegs, SpillSlots, and pooled `frame.constant_slots`) under its
/// calling convention `lir_fn.calling_conv`.
X64LirExecResult symbolically_execute_x64_lir(
    BVContext& ctx,
    const Function& mir_fn,
    const codegen::LirFunction& lir_fn,
    const std::vector<BVNodeId>& param_vars,
    InitMemEnv& init_mem,
    const EquivOptions& opts,
    X64EntryInitEnv* shared_entry_env = nullptr,
    const std::vector<std::vector<BVNodeId>>& param_vec_vars = {}
);

} // namespace brass::verify
