#include "x64_lir_sym_exec_state.hpp"

#include <algorithm>

namespace brass::verify::x64_sym_detail {

using codegen::LirBlock;
using codegen::LirFunction;
using codegen::LirOpcode;
using x64::Condition;

namespace {

template <typename KeyT, typename GetInitFn>
void merge_keyed_map(BVContext& ctx, std::unordered_map<KeyT, BVNodeId>& dst,
                     BVNodeId ec, const std::unordered_map<KeyT, BVNodeId>& src,
                     GetInitFn&& get_init) {
    std::vector<KeyT> keys;
    keys.reserve(dst.size() + src.size());
    for (const auto& [k, _] : dst) keys.push_back(k);
    for (const auto& [k, _] : src) {
        if (!dst.count(k)) keys.push_back(k);
    }
    std::sort(keys.begin(), keys.end());
    for (KeyT k : keys) {
        auto dit = dst.find(k);
        auto sit = src.find(k);
        uint32_t hint_w = (dit != dst.end()) ? ctx.width(dit->second)
                        : (sit != src.end()) ? ctx.width(sit->second) : 64u;
        BVNodeId dv = (dit != dst.end()) ? dit->second : get_init(k, hint_w);
        BVNodeId sv = (sit != src.end()) ? sit->second : get_init(k, hint_w);
        if (dv != sv) {
            uint32_t w = std::max(ctx.width(dv), ctx.width(sv));
            dst[k] = ctx.make_ite(ec, fit_width(ctx, sv, w), fit_width(ctx, dv, w));
        } else {
            dst[k] = dv;
        }
    }
}

} // namespace

BVNodeId fit_width(BVContext& ctx, BVNodeId n, uint32_t w, bool sext) {
    uint32_t cur = ctx.width(n);
    if (cur == w) return n;
    if (cur > w) return ctx.make_extract(n, w - 1, 0);
    return sext ? ctx.make_sext(n, w - cur) : ctx.make_zext(n, w - cur);
}

BVNodeId parity_low8(BVContext& ctx, BVNodeId v) {
    BVNodeId p = ctx.make_extract(v, 0, 0);
    for (uint32_t bit = 1; bit < 8; ++bit) {
        p = ctx.make_binary(BVOp::Xor, p, ctx.make_extract(v, bit, bit), 1);
    }
    return ctx.make_unary(BVOp::Not, p, 1);
}

bool is_local_stack_addr(const BVContext& ctx, BVNodeId addr) {
    uint64_t c = 0;
    if (try_eval_const_u64(ctx, addr, c)) {
        const bool in_local = (c >= (kLirLocalSlotBase - 0x1000000ULL) && c < (kLirLocalSlotBase + 0x1000000ULL));
        const bool in_rbp   = (c >= (kLirCanonicalRbp  - 0x1000000ULL) && c < (kLirCanonicalRbp  + 0x1000000ULL));
        return in_local || in_rbp;
    }
    if (addr < ctx.nodes().size()) {
        const auto& node = ctx.nodes()[addr];
        if (node.op == BVOp::Add) return is_local_stack_addr(ctx, node.a) || is_local_stack_addr(ctx, node.b);
        if (node.op == BVOp::Sub) return is_local_stack_addr(ctx, node.a);
    }
    return false;
}

bool same_reg_operand(const codegen::LirOperand& a, const codegen::LirOperand& b) noexcept {
    if (a.is_vreg() && b.is_vreg()) return a.vreg_val == b.vreg_val;
    if (a.is_preg() && b.is_preg()) return a.preg_val == b.preg_val;
    return false;
}

BVNodeId X64SymInitSlots::get_vreg(BVContext& ctx, uint32_t id, uint32_t w) {
    auto [it, ins] = vregs.try_emplace(id, 0);
    if (ins) {
        it->second = ctx.make_var("x64_init_vreg_" + std::to_string(id), w > 64 ? 128 : 64, false);
    } else if (w > 64 && ctx.width(it->second) <= 64) {
        BVNodeId hi64 = ctx.make_var("x64_init_vreg_hi_" + std::to_string(id), 64, false);
        it->second = ctx.make_concat(hi64, fit_width(ctx, it->second, 64, false));
    }
    return fit_width(ctx, it->second, w, false);
}

BVNodeId X64SymInitSlots::get_vreg_q2(BVContext& ctx, uint32_t id) {
    auto [it, ins] = vreg_q2.try_emplace(id, 0);
    if (ins) it->second = ctx.make_var("x64_init_vreg_q2_" + std::to_string(id), 64, false);
    return it->second;
}

BVNodeId X64SymInitSlots::get_vreg_q3(BVContext& ctx, uint32_t id) {
    auto [it, ins] = vreg_q3.try_emplace(id, 0);
    if (ins) it->second = ctx.make_var("x64_init_vreg_q3_" + std::to_string(id), 64, false);
    return it->second;
}

BVNodeId X64SymInitSlots::get_spill(BVContext& ctx, int32_t slot) {
    auto [it, ins] = spills.try_emplace(slot, 0);
    if (ins) it->second = ctx.make_var("x64_init_spill_" + std::to_string(slot), 64, false);
    return it->second;
}

BVNodeId X64SymInitSlots::fresh_undef_flag(BVContext& ctx) {
    return ctx.make_var("x64_uflag_" + std::to_string(undef_flag_counter++), 1, false);
}

void LirExecState::merge_into(BVContext& ctx, X64SymInitSlots& init_slots,
                              LirExecState& dst, BVNodeId ec, const LirExecState& src) {
    dst.cond = ctx.make_binary(BVOp::Or, dst.cond, ec, 1);
    for (size_t i = 0; i < 16; ++i) {
        if (dst.gprs[i] != src.gprs[i]) dst.gprs[i] = ctx.make_ite(ec, src.gprs[i], dst.gprs[i]);
        if (dst.xmm_lo[i] != src.xmm_lo[i]) dst.xmm_lo[i] = ctx.make_ite(ec, src.xmm_lo[i], dst.xmm_lo[i]);
        if (dst.xmm_hi[i] != src.xmm_hi[i]) dst.xmm_hi[i] = ctx.make_ite(ec, src.xmm_hi[i], dst.xmm_hi[i]);
        if (dst.xmm_q2[i] != src.xmm_q2[i]) dst.xmm_q2[i] = ctx.make_ite(ec, src.xmm_q2[i], dst.xmm_q2[i]);
        if (dst.xmm_q3[i] != src.xmm_q3[i]) dst.xmm_q3[i] = ctx.make_ite(ec, src.xmm_q3[i], dst.xmm_q3[i]);
    }
    merge_keyed_map(ctx, dst.vregs, ec, src.vregs,
                    [&](uint32_t id, uint32_t hint_w) { return init_slots.get_vreg(ctx, id, hint_w); });
    merge_keyed_map(ctx, dst.vreg_q2, ec, src.vreg_q2,
                    [&](uint32_t id, uint32_t) { return init_slots.get_vreg_q2(ctx, id); });
    merge_keyed_map(ctx, dst.vreg_q3, ec, src.vreg_q3,
                    [&](uint32_t id, uint32_t) { return init_slots.get_vreg_q3(ctx, id); });
    merge_keyed_map(ctx, dst.spills, ec, src.spills,
                    [&](int32_t s, uint32_t) { return init_slots.get_spill(ctx, s); });
    auto mb = [&](BVNodeId& d, BVNodeId s) { if (d != s) d = ctx.make_ite(ec, s, d); };
    mb(dst.zf, src.zf); mb(dst.cf, src.cf); mb(dst.sf, src.sf); mb(dst.of, src.of); mb(dst.pf, src.pf);
    if (dst.cqo_rax != src.cqo_rax || dst.cqo_rdx != src.cqo_rdx) { dst.cqo_rax = dst.cqo_rdx = UINT32_MAX; }
    if (dst.cdq_eax != src.cdq_eax || dst.cdq_edx != src.cdq_edx) { dst.cdq_eax = dst.cdq_edx = UINT32_MAX; }
}

BVNodeId eval_cond(BVContext& ctx, const LirExecState& st, Condition cc) {
    switch (cc) {
        case Condition::O:   return st.of;
        case Condition::NO:  return ctx.make_unary(BVOp::Not, st.of, 1);
        case Condition::B:   return st.cf;
        case Condition::AE:  return ctx.make_unary(BVOp::Not, st.cf, 1);
        case Condition::E:   return st.zf;
        case Condition::NE:  return ctx.make_unary(BVOp::Not, st.zf, 1);
        case Condition::BE:  return ctx.make_binary(BVOp::Or, st.cf, st.zf, 1);
        case Condition::A:   return ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::Or, st.cf, st.zf, 1), 1);
        case Condition::S:   return st.sf;
        case Condition::NS:  return ctx.make_unary(BVOp::Not, st.sf, 1);
        case Condition::P:   return st.pf;
        case Condition::NP:  return ctx.make_unary(BVOp::Not, st.pf, 1);
        case Condition::L:   return ctx.make_binary(BVOp::Xor, st.sf, st.of, 1);
        case Condition::GE:  return ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::Xor, st.sf, st.of, 1), 1);
        case Condition::LE:  return ctx.make_binary(BVOp::Or, st.zf, ctx.make_binary(BVOp::Xor, st.sf, st.of, 1), 1);
        case Condition::G:   return ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::Or, st.zf, ctx.make_binary(BVOp::Xor, st.sf, st.of, 1), 1), 1);
        default:             return ctx.make_const(0, 1);
    }
}

void compute_lir_rpo(const LirFunction& fn, const std::unordered_map<uint32_t, size_t>& id_to_idx,
                     size_t bi, std::vector<uint8_t>& visited, std::vector<size_t>& postorder) {
    if (bi >= fn.blocks.size() || visited[bi]) return;
    visited[bi] = 1;
    const LirBlock* bb = fn.blocks[bi].get();
    bool has_uncond_end = false;
    for (const auto& inst : bb->instructions) {
        if (inst->opcode == LirOpcode::Jmp) {
            if (!inst->uses.empty() && inst->uses[0].is_label()) {
                auto it = id_to_idx.find(inst->uses[0].label_id);
                if (it != id_to_idx.end()) compute_lir_rpo(fn, id_to_idx, it->second, visited, postorder);
            }
            has_uncond_end = true;
        } else if (inst->opcode == LirOpcode::Jcc) {
            if (!inst->uses.empty() && inst->uses[0].is_label()) {
                auto it = id_to_idx.find(inst->uses[0].label_id);
                if (it != id_to_idx.end()) compute_lir_rpo(fn, id_to_idx, it->second, visited, postorder);
            }
        } else if (inst->opcode == LirOpcode::Ret || inst->opcode == LirOpcode::Trap) {
            has_uncond_end = true;
        }
    }
    if (!has_uncond_end && bi + 1 < fn.blocks.size()) compute_lir_rpo(fn, id_to_idx, bi + 1, visited, postorder);
    postorder.push_back(bi);
}

void set_sub_flags(BVContext& ctx, LirExecState& st, BVNodeId a, BVNodeId b, BVNodeId res, uint32_t w) {
    st.zf = ctx.make_binary(BVOp::Eq, res, ctx.make_const(0, w), 1);
    st.sf = ctx.make_extract(res, w - 1, w - 1);
    st.cf = ctx.make_binary(BVOp::Ult, a, b, 1);
    BVNodeId ma = ctx.make_extract(a, w - 1, w - 1);
    BVNodeId mb = ctx.make_extract(b, w - 1, w - 1);
    BVNodeId mr = ctx.make_extract(res, w - 1, w - 1);
    st.of = ctx.make_binary(BVOp::And, ctx.make_binary(BVOp::Xor, ma, mb, 1),
                            ctx.make_binary(BVOp::Xor, ma, mr, 1), 1);
    st.pf = parity_low8(ctx, res);
}

void set_add_flags(BVContext& ctx, LirExecState& st, BVNodeId a, BVNodeId b, BVNodeId res, uint32_t w) {
    st.zf = ctx.make_binary(BVOp::Eq, res, ctx.make_const(0, w), 1);
    st.sf = ctx.make_extract(res, w - 1, w - 1);
    st.cf = ctx.make_binary(BVOp::Ult, res, a, 1);
    BVNodeId ma = ctx.make_extract(a, w - 1, w - 1);
    BVNodeId mb = ctx.make_extract(b, w - 1, w - 1);
    BVNodeId mr = ctx.make_extract(res, w - 1, w - 1);
    st.of = ctx.make_binary(BVOp::And,
                            ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::Xor, ma, mb, 1), 1),
                            ctx.make_binary(BVOp::Xor, ma, mr, 1), 1);
    st.pf = parity_low8(ctx, res);
}

void set_logic_flags(BVContext& ctx, LirExecState& st, BVNodeId res, uint32_t w) {
    st.zf = ctx.make_binary(BVOp::Eq, res, ctx.make_const(0, w), 1);
    st.sf = ctx.make_extract(res, w - 1, w - 1);
    st.cf = ctx.make_const(0, 1);
    st.of = ctx.make_const(0, 1);
    st.pf = parity_low8(ctx, res);
}

void clobber_all_flags(BVContext& ctx, X64SymInitSlots& init_slots, LirExecState& st) {
    st.zf = init_slots.fresh_undef_flag(ctx);
    st.cf = init_slots.fresh_undef_flag(ctx);
    st.sf = init_slots.fresh_undef_flag(ctx);
    st.of = init_slots.fresh_undef_flag(ctx);
    st.pf = init_slots.fresh_undef_flag(ctx);
}

} // namespace brass::verify::x64_sym_detail
