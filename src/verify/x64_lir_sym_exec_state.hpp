#pragma once

#include "x64_lir_fn_sym_exec.hpp"
#include <unordered_map>
#include <vector>

namespace brass::verify::x64_sym_detail {

constexpr uint64_t kLirLocalSlotBase = 0x7FFF000000000000ULL;
constexpr uint64_t kLirCanonicalRbp  = 0x7FFD000000000000ULL;

BVNodeId fit_width(BVContext& ctx, BVNodeId n, uint32_t w, bool sext = false);
BVNodeId parity_low8(BVContext& ctx, BVNodeId v);
bool is_local_stack_addr(const BVContext& ctx, BVNodeId addr);
bool same_reg_operand(const codegen::LirOperand& a, const codegen::LirOperand& b) noexcept;

struct X64SymInitSlots {
    std::unordered_map<uint32_t, BVNodeId> vregs;
    std::unordered_map<uint32_t, BVNodeId> vreg_q2;
    std::unordered_map<uint32_t, BVNodeId> vreg_q3;
    std::unordered_map<int32_t, BVNodeId> spills;
    uint32_t undef_flag_counter = 0;

    BVNodeId get_vreg(BVContext& ctx, uint32_t id, uint32_t w = 64);
    BVNodeId get_vreg_q2(BVContext& ctx, uint32_t id);
    BVNodeId get_vreg_q3(BVContext& ctx, uint32_t id);
    BVNodeId get_spill(BVContext& ctx, int32_t slot);
    BVNodeId fresh_undef_flag(BVContext& ctx);
};

struct LirExecState {
    std::array<BVNodeId, 16> gprs{};
    std::array<BVNodeId, 16> xmm_lo{}, xmm_hi{}, xmm_q2{}, xmm_q3{};
    std::unordered_map<uint32_t, BVNodeId> vregs;
    std::unordered_map<uint32_t, BVNodeId> vreg_q2, vreg_q3;
    std::unordered_map<int32_t, BVNodeId> spills;
    BVNodeId zf = 0, cf = 0, sf = 0, of = 0, pf = 0;
    BVNodeId cond = 0;
    BVNodeId cqo_rax = UINT32_MAX, cqo_rdx = UINT32_MAX;
    BVNodeId cdq_eax = UINT32_MAX, cdq_edx = UINT32_MAX;

    static void merge_into(BVContext& ctx, X64SymInitSlots& init_slots,
                           LirExecState& dst, BVNodeId ec, const LirExecState& src);
};

BVNodeId eval_cond(BVContext& ctx, const LirExecState& st, x64::Condition cc);
void compute_lir_rpo(const codegen::LirFunction& fn,
                     const std::unordered_map<uint32_t, size_t>& id_to_idx,
                     size_t bi, std::vector<uint8_t>& visited, std::vector<size_t>& postorder);
void set_sub_flags(BVContext& ctx, LirExecState& st, BVNodeId a, BVNodeId b, BVNodeId res, uint32_t w);
void set_add_flags(BVContext& ctx, LirExecState& st, BVNodeId a, BVNodeId b, BVNodeId res, uint32_t w);
void set_logic_flags(BVContext& ctx, LirExecState& st, BVNodeId res, uint32_t w);
void clobber_all_flags(BVContext& ctx, X64SymInitSlots& init_slots, LirExecState& st);

} // namespace brass::verify::x64_sym_detail
