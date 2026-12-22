#pragma once

#include <brass/codegen/lir.hpp>
#include <brass/mir/types.hpp>
#include <brass/verify/bv_solver.hpp>
#include "mir_sym_exec.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace brass::verify {

/// Little-endian 256-bit SIMD register value stored as four 64-bit BV words
/// (q[0]=bits[0..63], q[1]=bits[64..127], q[2]=bits[128..191], q[3]=bits[192..255]).
/// 128-bit XMM values occupy q[0..1] with q[2..3] = 0.
struct X64Vec256 {
    std::array<BVNodeId, 4> q{};
};

X64Vec256 x64_zero_vec256(BVContext& ctx);

/// Pack MIR vector lanes (`v128` or `v256`) into an `X64Vec256`.
X64Vec256 x64_pack_vec_lanes(BVContext& ctx, Type t, const std::vector<BVNodeId>& lanes);

/// Unpack an `X64Vec256` into MIR vector lanes for vector type `t`.
std::vector<BVNodeId> x64_unpack_vec_lanes(BVContext& ctx, Type t, const X64Vec256& v);

struct X64VecExecCallbacks {
    BVContext& ctx;
    InitMemEnv& init_mem;
    std::function<X64Vec256(const codegen::LirOperand&, uint32_t nbytes)> read_vec;
    std::function<void(const codegen::LirOperand&, const X64Vec256&, uint32_t nbytes, bool zero_upper_128)> write_vec;
    std::function<BVNodeId(const codegen::LirOperand&, uint32_t bits)> read_scalar;
    std::function<void(const codegen::LirOperand&, BVNodeId, bool zero_upper_gpr, bool zero_upper_128)> write_scalar;
    bool vex_mode = false;
    std::string* error_msg = nullptr;
    bool* supported = nullptr;
};

/// Execute an x64 SSE2/SSE4.1/AVX/AVX2/FMA3 vector LIR instruction.
/// Returns true if `inst.opcode` was handled as a vector instruction (even if
/// `supported` was cleared to false on an unsupported sub-form), or false if
/// the opcode is not a vector instruction.
bool symbolically_execute_x64_vec_inst(const codegen::LirInst& inst, X64VecExecCallbacks& cb);

} // namespace brass::verify
