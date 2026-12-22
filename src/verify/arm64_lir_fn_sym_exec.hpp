#pragma once

#include <brass/codegen/lir.hpp>
#include <brass/mir/function.hpp>
#include <brass/verify/smt_equiv.hpp>
#include "mir_sym_exec.hpp"

#include <array>
#include <string>
#include <vector>

namespace brass::verify {

/// Shared initial architectural register & NZCV state at function entry so
/// pre-RA and post-RA executions observe identical entry registers (pinned TLS
/// reg, callee-saved regs, etc.) while keeping vregs and spill slots isolated.
struct Arm64EntryInitEnv {
    std::array<BVNodeId, 32> gprs{};
    std::array<BVNodeId, 32> vec_lo{};
    std::array<BVNodeId, 32> vec_hi{};
    BVNodeId nzcv_n = 0, nzcv_z = 0, nzcv_c = 0, nzcv_v = 0;
    bool initialized = false;

    void ensure_init(BVContext& ctx);
};

struct Arm64LirExecResult {
    bool supported = true;
    bool hit_truncation = false;
    std::string error_msg;
    BVNodeId completed = 0;
    BVNodeId trapped = 0;
    BVNodeId returned = 0;
    BVNodeId ret_val = 0;
    std::vector<BVNodeId> ret_vec;
    std::array<BVNodeId, 32> ret_gprs{};
    std::array<BVNodeId, 32> ret_vec_lo{};
    std::vector<SymStore> stores;
    // `{path_cond, addr}` for every non-local caller-memory load or store executed by LIR.
    std::vector<std::pair<BVNodeId, BVNodeId>> caller_mem_accesses;
};

/// Symbolically execute a full AArch64 `LirFunction` (either pre-RA with VRegs or
/// post-RA with PRegs, SpillSlots, and pooled `frame.constant_slots`) under its
/// calling convention `lir_fn.calling_conv`.
Arm64LirExecResult symbolically_execute_arm64_lir(
    BVContext& ctx,
    const Function& mir_fn,
    const codegen::LirFunction& lir_fn,
    const std::vector<BVNodeId>& param_vars,
    const std::vector<std::vector<BVNodeId>>& param_vec_vars,
    InitMemEnv& init_mem,
    const EquivOptions& opts,
    Arm64EntryInitEnv* shared_entry_env = nullptr
);

} // namespace brass::verify
