#pragma once

#include <brass/verify/bv_solver.hpp>
#include "mir_sym_exec.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <string>

namespace brass::verify {

enum class Arm64McVecStatus : uint8_t {
    NotHandled,
    Handled,
    Unsupported,
};

struct Arm64McVecCallbacks {
    BVContext& ctx;
    InitMemEnv& init_mem;
    std::array<BVNodeId, 32>& vec_lo;
    std::array<BVNodeId, 32>& vec_hi;
    std::function<BVNodeId(uint32_t, uint32_t, bool)> rd_x;
    std::function<void(uint32_t, BVNodeId, uint32_t, bool)> wr_x;
    std::string* error_msg = nullptr;
};

Arm64McVecStatus try_exec_arm64_mc_vec(uint32_t w, Arm64McVecCallbacks& cb);

} // namespace brass::verify
