#pragma once

#include <brass/verify/bv_solver.hpp>
#include "mc_decode_x64.hpp"
#include "mir_sym_exec.hpp"
#include "x64_lir_sym_exec_vec.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <string>

namespace brass::verify {

enum class X64McVecStatus : uint8_t {
    NotHandled,
    Handled,
    Unsupported,
};

struct X64McVecCallbacks {
    BVContext& ctx;
    InitMemEnv& init_mem;
    std::array<BVNodeId, 16>& xmm_lo;
    std::array<BVNodeId, 16>& xmm_hi;
    std::array<BVNodeId, 16>& xmm_q2;
    std::array<BVNodeId, 16>& xmm_q3;
    std::function<BVNodeId(const DecodedX64Insn&, uint32_t)> read_rm_gpr;
    std::function<void(const DecodedX64Insn&, uint8_t, BVNodeId, uint32_t)> write_gpr;
    std::function<void(const DecodedX64Insn&, BVNodeId, uint32_t)> write_rm_gpr;
    std::function<X64Vec256(const DecodedX64Insn&, uint32_t)> read_rm_vec;
    std::function<void(const DecodedX64Insn&, const X64Vec256&, uint32_t, bool)> write_rm_vec;
    std::function<void(uint8_t, const X64Vec256&, uint32_t, bool)> write_reg_vec;
    std::function<void(uint8_t, BVNodeId, uint32_t, bool)> write_reg_scalar;
    std::function<BVNodeId(const DecodedX64Insn&, uint32_t)> read_rm_scalar;
    std::function<void(const DecodedX64Insn&, BVNodeId, uint32_t)> write_rm_scalar;
    std::function<void(const DecodedX64Insn&, BVNodeId, BVNodeId, uint32_t)> set_ucomi_flags;
    std::string* error_msg = nullptr;
};

struct X64McFlags {
    BVNodeId zf = 0, cf = 0, sf = 0, of = 0, pf = 0;
};

BVNodeId x64_mc_eval_cc(BVContext& ctx, const X64McFlags& fl, uint8_t cc);
void x64_mc_set_add_f(BVContext& ctx, X64McFlags& fl, BVNodeId a, BVNodeId b, BVNodeId r, uint32_t w, bool keep_cf = false);
void x64_mc_set_sub_f(BVContext& ctx, X64McFlags& fl, BVNodeId a, BVNodeId b, BVNodeId r, uint32_t w, bool keep_cf = false);
void x64_mc_set_logic_f(BVContext& ctx, X64McFlags& fl, BVNodeId r, uint32_t w);

X64McVecStatus try_exec_x64_mc_vec(const DecodedX64Insn& ins, X64McVecCallbacks& cb);

} // namespace brass::verify
