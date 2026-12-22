#pragma once

#include <brass/verify/bv_solver.hpp>
#include <brass/vm/bytecode.hpp>
#include "mir_sym_exec.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace brass::verify {

enum class BcVecStatus : uint8_t {
    NotHandled,
    Handled,
    Unsupported,
};

struct BcVecCallbacks {
    BVContext& ctx;
    const BytecodeFunction& bc_fn;
    InitMemEnv& init_mem;
    std::vector<BVNodeId>& regs;
    std::vector<std::vector<BVNodeId>>& vec_regs;
    std::vector<SymStore>& stores;
    BVNodeId cur_cond;
    std::function<bool(BVNodeId, uint32_t)> is_local_alloca_store;
    std::string* error_msg = nullptr;
};

BcVecStatus try_exec_bytecode_vec(size_t pc, BcVecCallbacks& cb);

} // namespace brass::verify
