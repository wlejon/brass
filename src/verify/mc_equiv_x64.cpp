#include <brass/verify/mc_equiv.hpp>
#include <brass/codegen/emit_context.hpp>
#include "certified_vc_internal.hpp"
#include "mc_decode_x64.hpp"
#include "mir_sym_exec.hpp"
#include "x64_lir_fn_sym_exec.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <sstream>
#include <vector>

namespace brass::verify {

using codegen::LirFunction;
using x64::GPR;

namespace {

constexpr uint64_t kMcCanonicalRsp    = 0x7FFC000000010000ULL;
constexpr uint64_t kMcStackLow        = 0x7FFC000000000000ULL;
constexpr uint64_t kMcStackHigh       = 0x7FFC000000020000ULL;
constexpr uint64_t kMcRetAddrSentinel = 0xDEAD0000BEEF0001ULL;
constexpr uint64_t kLirLocalLow       = 0x7FFF000000000000ULL;
constexpr uint64_t kLirLocalHigh      = 0x7FFF000001000000ULL;
constexpr uint64_t kLirRbpLow         = 0x7FFCFFFF00000000ULL;
constexpr uint64_t kLirRbpHigh        = 0x7FFD000001000000ULL;

BVNodeId fit_w(BVContext& ctx, BVNodeId n, uint32_t w, bool sext = false) {
    uint32_t cur = ctx.width(n);
    if (cur == w) return n;
    if (cur > w) return ctx.make_extract(n, w - 1, 0);
    return sext ? ctx.make_sext(n, w - cur) : ctx.make_zext(n, w - cur);
}

BVNodeId parity8(BVContext& ctx, BVNodeId v) {
    BVNodeId p = ctx.make_extract(v, 0, 0);
    for (uint32_t b = 1; b < 8; ++b) p = ctx.make_binary(BVOp::Xor, p, ctx.make_extract(v, b, b), 1);
    return ctx.make_unary(BVOp::Not, p, 1);
}

// Only constant addresses strictly inside the callee's own private stack frame
// `[kMcStackLow, kMcCanonicalRsp)` are frame-private; writes to the caller's
// stack (`>= kMcCanonicalRsp`), below `kMcStackLow`, or with symbolic offsets
// (e.g. `[rsp + rdi]`) are treated as observable memory writes.
bool is_mc_callee_frame_store(const BVContext& ctx, BVNodeId addr, uint32_t nb) {
    uint64_t c = 0;
    if (!try_eval_const_u64(ctx, addr, c)) return false;
    return c >= kMcStackLow && c < kMcCanonicalRsp && nb <= (kMcCanonicalRsp - c);
}

uint64_t read_u64_le(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    return v;
}

// CompCert-style stack/heap separation predicate: caller memory accesses must
// not alias the callee's private native stack frame or abstract LIR local frame.
BVNodeId addr_outside_private_frames(BVContext& ctx, BVNodeId a) {
    auto not_in = [&](uint64_t lo, uint64_t hi) {
        BVNodeId ge_lo = ctx.make_binary(BVOp::Uge, a, ctx.make_const(lo, 64), 1);
        BVNodeId lt_hi = ctx.make_binary(BVOp::Ult, a, ctx.make_const(hi, 64), 1);
        return ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::And, ge_lo, lt_hi, 1), 1);
    };
    BVNodeId ok1 = not_in(kMcStackLow - 16ULL, kMcStackHigh);
    BVNodeId ok2 = not_in(kLirLocalLow - 16ULL, kLirLocalHigh);
    BVNodeId ok3 = not_in(kLirRbpLow, kLirRbpHigh);
    return ctx.make_binary(BVOp::And, ok1, ctx.make_binary(BVOp::And, ok2, ok3, 1), 1);
}

struct X64McState {
    std::array<BVNodeId, 16> gprs{};
    std::array<BVNodeId, 16> xmm_lo{}, xmm_hi{};
    BVNodeId zf = 0, cf = 0, sf = 0, of = 0, pf = 0;
    BVNodeId cond = 0;
    BVNodeId cqo_rax = UINT32_MAX, cqo_rdx = UINT32_MAX;
    BVNodeId cdq_eax = UINT32_MAX, cdq_edx = UINT32_MAX;

    static void merge_into(BVContext& ctx, X64McState& dst, BVNodeId ec, const X64McState& src) {
        dst.cond = ctx.make_binary(BVOp::Or, dst.cond, ec, 1);
        for (size_t i = 0; i < 16; ++i) {
            if (dst.gprs[i] != src.gprs[i]) dst.gprs[i] = ctx.make_ite(ec, src.gprs[i], dst.gprs[i]);
            if (dst.xmm_lo[i] != src.xmm_lo[i]) dst.xmm_lo[i] = ctx.make_ite(ec, src.xmm_lo[i], dst.xmm_lo[i]);
            if (dst.xmm_hi[i] != src.xmm_hi[i]) dst.xmm_hi[i] = ctx.make_ite(ec, src.xmm_hi[i], dst.xmm_hi[i]);
        }
        auto mb = [&](BVNodeId& d, BVNodeId s) { if (d != s) d = ctx.make_ite(ec, s, d); };
        mb(dst.zf, src.zf); mb(dst.cf, src.cf); mb(dst.sf, src.sf); mb(dst.of, src.of); mb(dst.pf, src.pf);
        if (dst.cqo_rax != src.cqo_rax || dst.cqo_rdx != src.cqo_rdx) { dst.cqo_rax = dst.cqo_rdx = UINT32_MAX; }
        if (dst.cdq_eax != src.cdq_eax || dst.cdq_edx != src.cdq_edx) { dst.cdq_eax = dst.cdq_edx = UINT32_MAX; }
    }
};

struct X64McExecResult {
    bool supported = true;
    bool hit_truncation = false;
    std::string error_msg;
    BVNodeId completed = 0;
    BVNodeId trapped = 0;
    BVNodeId returned = 0;
    BVNodeId ret_val = 0;
    BVNodeId ret_addr = 0;
    std::array<BVNodeId, 16> ret_gprs{};
    std::array<BVNodeId, 16> ret_xmms{};
    std::vector<SymStore> stores;
};

BVNodeId eval_cc(BVContext& ctx, const X64McState& st, uint8_t cc) {
    switch (cc & 0xFu) {
        case 0x0: return st.of;
        case 0x1: return ctx.make_unary(BVOp::Not, st.of, 1);
        case 0x2: return st.cf;
        case 0x3: return ctx.make_unary(BVOp::Not, st.cf, 1);
        case 0x4: return st.zf;
        case 0x5: return ctx.make_unary(BVOp::Not, st.zf, 1);
        case 0x6: return ctx.make_binary(BVOp::Or, st.cf, st.zf, 1);
        case 0x7: return ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::Or, st.cf, st.zf, 1), 1);
        case 0x8: return st.sf;
        case 0x9: return ctx.make_unary(BVOp::Not, st.sf, 1);
        case 0xA: return st.pf;
        case 0xB: return ctx.make_unary(BVOp::Not, st.pf, 1);
        case 0xC: return ctx.make_binary(BVOp::Xor, st.sf, st.of, 1);
        case 0xD: return ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::Xor, st.sf, st.of, 1), 1);
        case 0xE: return ctx.make_binary(BVOp::Or, st.zf, ctx.make_binary(BVOp::Xor, st.sf, st.of, 1), 1);
        case 0xF: return ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::Or, st.zf, ctx.make_binary(BVOp::Xor, st.sf, st.of, 1), 1), 1);
        default:  return ctx.make_const(0, 1);
    }
}

void set_add_f(BVContext& ctx, X64McState& st, BVNodeId a, BVNodeId b, BVNodeId r, uint32_t w, bool keep_cf = false) {
    st.zf = ctx.make_binary(BVOp::Eq, r, ctx.make_const(0, w), 1);
    st.sf = ctx.make_extract(r, w - 1, w - 1);
    if (!keep_cf) st.cf = ctx.make_binary(BVOp::Ult, r, a, 1);
    BVNodeId ma = ctx.make_extract(a, w - 1, w - 1), mb = ctx.make_extract(b, w - 1, w - 1), mr = ctx.make_extract(r, w - 1, w - 1);
    st.of = ctx.make_binary(BVOp::And, ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::Xor, ma, mb, 1), 1),
                            ctx.make_binary(BVOp::Xor, ma, mr, 1), 1);
    st.pf = parity8(ctx, r);
}

void set_sub_f(BVContext& ctx, X64McState& st, BVNodeId a, BVNodeId b, BVNodeId r, uint32_t w, bool keep_cf = false) {
    st.zf = ctx.make_binary(BVOp::Eq, r, ctx.make_const(0, w), 1);
    st.sf = ctx.make_extract(r, w - 1, w - 1);
    if (!keep_cf) st.cf = ctx.make_binary(BVOp::Ult, a, b, 1);
    BVNodeId ma = ctx.make_extract(a, w - 1, w - 1), mb = ctx.make_extract(b, w - 1, w - 1), mr = ctx.make_extract(r, w - 1, w - 1);
    st.of = ctx.make_binary(BVOp::And, ctx.make_binary(BVOp::Xor, ma, mb, 1),
                            ctx.make_binary(BVOp::Xor, ma, mr, 1), 1);
    st.pf = parity8(ctx, r);
}

void set_logic_f(BVContext& ctx, X64McState& st, BVNodeId r, uint32_t w) {
    st.zf = ctx.make_binary(BVOp::Eq, r, ctx.make_const(0, w), 1);
    st.sf = ctx.make_extract(r, w - 1, w - 1);
    st.cf = ctx.make_const(0, 1);
    st.of = ctx.make_const(0, 1);
    st.pf = parity8(ctx, r);
}

X64McExecResult symbolically_execute_x64_mc(
    BVContext& ctx, const Function& mir_fn, const CallingConvention& cc,
    const std::vector<uint8_t>& code_bytes, const std::vector<BVNodeId>& param_vars,
    InitMemEnv& init_mem, X64EntryInitEnv& entry_env, const EquivOptions& opts) {

    X64McExecResult out;
    out.completed = ctx.make_const(0, 1);
    out.trapped = ctx.make_const(0, 1);
    out.returned = ctx.make_const(0, 1);
    uint32_t ret_w = x64_mir_type_width(mir_fn.return_type());
    out.ret_val = ret_w > 0 ? ctx.make_const(0, ret_w) : 0;
    out.ret_addr = ctx.make_const(kMcRetAddrSentinel, 64);

    X64McCfg cfg;
    if (!build_x64_mc_cfg(code_bytes, cfg, out.error_msg)) {
        out.supported = false;
        return out;
    }

    X64McState seed;
    seed.cond = ctx.make_const(1, 1);
    seed.gprs = entry_env.gprs;
    for (size_t i = 0; i < 16; ++i) {
        seed.xmm_lo[i] = ctx.make_extract(entry_env.xmms[i], 63, 0);
        seed.xmm_hi[i] = ctx.make_extract(entry_env.xmms[i], 127, 64);
    }
    seed.gprs[static_cast<size_t>(GPR::RSP)] = ctx.make_const(kMcCanonicalRsp, 64);
    seed.zf = entry_env.zf; seed.cf = entry_env.cf; seed.sf = entry_env.sf;
    seed.of = entry_env.of; seed.pf = entry_env.pf;
    out.ret_gprs = seed.gprs;
    out.ret_xmms = entry_env.xmms;

    out.stores.push_back({ctx.make_const(1, 1), ctx.make_const(kMcCanonicalRsp, 64), 8,
                          ctx.make_const(kMcRetAddrSentinel, 64), true, true});

    size_t gpr_idx = 0, xmm_idx = 0;
    for (size_t i = 0; i < mir_fn.param_count(); ++i) {
        Type pt = mir_fn.param_type(i);
        if (pt.is_vector()) { out.supported = false; out.error_msg = "Vector params unsupported in x64 MC"; return out; }
        BVNodeId pv = fit_w(ctx, param_vars[i], 64, false);
        auto place_stack_arg = [&](int32_t disp_from_rsp) {
            BVNodeId saddr = ctx.make_const(kMcCanonicalRsp + static_cast<uint64_t>(static_cast<int64_t>(disp_from_rsp)), 64);
            out.stores.push_back({ctx.make_const(1, 1), saddr, 8, pv, true, true});
        };
        if (cc.kind() == CallingConvKind::Win64) {
            if (i < 4) { if (pt.is_float()) { seed.xmm_lo[i] = pv; seed.xmm_hi[i] = ctx.make_const(0, 64); } else seed.gprs[static_cast<size_t>(cc.arg_gpr(i))] = pv; }
            else place_stack_arg(static_cast<int32_t>(40 + (i - 4) * 8));
        } else if (pt.is_float()) {
            if (xmm_idx < cc.num_arg_xmms()) { size_t xi = static_cast<size_t>(cc.arg_xmm(xmm_idx++)); seed.xmm_lo[xi] = pv; seed.xmm_hi[xi] = ctx.make_const(0, 64); }
            else {
                size_t si = (xmm_idx - cc.num_arg_xmms()) + (gpr_idx > cc.num_arg_gprs() ? (gpr_idx - cc.num_arg_gprs()) : 0);
                place_stack_arg(static_cast<int32_t>(8 + si * 8));
                xmm_idx++;
            }
        } else {
            if (gpr_idx < cc.num_arg_gprs()) seed.gprs[static_cast<size_t>(cc.arg_gpr(gpr_idx++))] = pv;
            else {
                size_t si = (gpr_idx - cc.num_arg_gprs()) + (xmm_idx > cc.num_arg_xmms() ? (xmm_idx - cc.num_arg_xmms()) : 0);
                place_stack_arg(static_cast<int32_t>(8 + si * 8));
                gpr_idx++;
            }
        }
    }

    uint32_t uflag_cnt = 0;
    auto fresh_uflag = [&]() { return ctx.make_var("mc_uflag_" + std::to_string(uflag_cnt++), 1, false); };
    auto clobber_flags = [&](X64McState& st) {
        st.zf = fresh_uflag(); st.cf = fresh_uflag(); st.sf = fresh_uflag();
        st.of = fresh_uflag(); st.pf = fresh_uflag();
    };

    const uint32_t max_level = opts.loop_unroll_bound;
    std::vector<std::vector<std::vector<X64McState>>> incoming(
        max_level + 1, std::vector<std::vector<X64McState>>(cfg.rpo_order.size()));
    incoming[0][0].push_back(std::move(seed));

    auto route_pc = [&](size_t src_rpo, uint32_t level, BVNodeId edge_cond, size_t target_pc, const X64McState& st) {
        if (ctx.nodes()[edge_cond].op == BVOp::Const && ctx.nodes()[edge_cond].imm == 0) return;
        auto it = cfg.leader_to_idx.find(target_pc);
        if (it == cfg.leader_to_idx.end() || cfg.rpo_pos[it->second] == SIZE_MAX) {
            out.supported = false;
            out.error_msg = "x64 MC branch to unknown block offset " + std::to_string(target_pc);
            return;
        }
        size_t dst_rpo = cfg.rpo_pos[it->second];
        uint32_t dst_level = (dst_rpo <= src_rpo) ? (level + 1) : level;
        if (dst_level > max_level) { out.hit_truncation = true; return; }
        X64McState nxt = st;
        nxt.cond = edge_cond;
        incoming[dst_level][dst_rpo].push_back(std::move(nxt));
    };

    for (uint32_t level = 0; level <= max_level; ++level) {
        for (size_t ri = 0; ri < cfg.rpo_order.size(); ++ri) {
            auto& edges = incoming[level][ri];
            if (edges.empty()) continue;

            X64McState st = edges[0];
            for (size_t ei = 1; ei < edges.size(); ++ei) X64McState::merge_into(ctx, st, edges[ei].cond, edges[ei]);
            BVNodeId cur_cond = st.cond;

            auto emit_trap = [&](BVNodeId trap_c) {
                BVNodeId tn = ctx.make_binary(BVOp::And, cur_cond, trap_c, 1);
                out.trapped = ctx.make_binary(BVOp::Or, out.trapped, tn, 1);
                out.completed = ctx.make_binary(BVOp::Or, out.completed, tn, 1);
                cur_cond = ctx.make_binary(BVOp::And, cur_cond, ctx.make_unary(BVOp::Not, trap_c, 1), 1);
            };
            auto eval_ea = [&](const DecodedX64Insn& ins) -> BVNodeId {
                const auto& m = ins.modrm;
                BVNodeId addr = ctx.make_const(0, 64);
                bool has = false;
                if (m.has_base) { addr = st.gprs[m.base_reg & 15u]; has = true; }
                if (m.has_index) {
                    BVNodeId iv = st.gprs[m.index_reg & 15u];
                    if (m.scale > 1) iv = ctx.make_binary(BVOp::Mul, iv, ctx.make_const(m.scale, 64), 64);
                    addr = has ? ctx.make_binary(BVOp::Add, addr, iv, 64) : iv;
                    has = true;
                }
                if (m.disp != 0 || !has) {
                    BVNodeId dv = ctx.make_const(static_cast<uint64_t>(static_cast<int64_t>(m.disp)), 64);
                    addr = has ? ctx.make_binary(BVOp::Add, addr, dv, 64) : dv;
                }
                return addr;
            };
            auto read_rip_const = [&](const DecodedX64Insn& ins, uint32_t nb) -> BVNodeId {
                int64_t off = static_cast<int64_t>(ins.end) + static_cast<int64_t>(ins.modrm.disp);
                if (off < 0 || static_cast<size_t>(off) + nb > code_bytes.size()) {
                    out.supported = false; out.error_msg = "RIP-relative read out of bounds"; return ctx.make_const(0, nb * 8);
                }
                if (nb <= 8) {
                    uint64_t v = 0; std::memcpy(&v, &code_bytes[static_cast<size_t>(off)], nb);
                    return ctx.make_const(v, nb * 8);
                }
                return ctx.make_concat(ctx.make_const(read_u64_le(&code_bytes[static_cast<size_t>(off) + 8]), 64),
                                       ctx.make_const(read_u64_le(&code_bytes[static_cast<size_t>(off)]), 64));
            };
            auto check_r8 = [&](const DecodedX64Insn& ins, uint8_t r) -> bool {
                if (!ins.has_rex && r >= 4u && r <= 7u) {
                    out.supported = false; out.error_msg = "Legacy high-byte register unsupported in x64 MC"; return false;
                }
                return true;
            };
            auto read_gpr = [&](const DecodedX64Insn& ins, uint8_t r, uint32_t w) -> BVNodeId {
                if (w == 8 && !check_r8(ins, r)) return ctx.make_const(0, 8);
                return fit_w(ctx, st.gprs[r & 15u], w, false);
            };
            auto write_gpr = [&](const DecodedX64Insn& ins, uint8_t r, BVNodeId v, uint32_t w) {
                if (w == 8 && !check_r8(ins, r)) return;
                size_t idx = r & 15u;
                BVNodeId val = fit_w(ctx, v, w, false);
                if (w == 64 || w == 32) st.gprs[idx] = fit_w(ctx, val, 64, false);
                else st.gprs[idx] = ctx.make_concat(ctx.make_extract(st.gprs[idx], 63, w), val);
            };
            auto read_rm_gpr = [&](const DecodedX64Insn& ins, uint32_t w) -> BVNodeId {
                if (ins.modrm.is_reg) return read_gpr(ins, ins.modrm.rm_reg, w);
                if (ins.modrm.rip_rel) return read_rip_const(ins, w / 8);
                BVNodeId addr = eval_ea(ins);
                return read_memory_bv(ctx, init_mem, out.stores, addr, w / 8);
            };
            auto write_rm_gpr = [&](const DecodedX64Insn& ins, BVNodeId v, uint32_t w) {
                if (ins.modrm.is_reg) { write_gpr(ins, ins.modrm.rm_reg, v, w); return; }
                if (ins.modrm.rip_rel) { out.supported = false; out.error_msg = "Write to RIP-relative address unsupported"; return; }
                BVNodeId addr = eval_ea(ins);
                out.stores.push_back({cur_cond, addr, w / 8, fit_w(ctx, v, w, false),
                                      is_mc_callee_frame_store(ctx, addr, w / 8), false});
            };
            auto read_xmm_reg = [&](uint8_t r, uint32_t w) -> BVNodeId {
                size_t idx = r & 15u;
                return (w <= 64) ? fit_w(ctx, st.xmm_lo[idx], w, false)
                                 : fit_w(ctx, ctx.make_concat(st.xmm_hi[idx], st.xmm_lo[idx]), w, false);
            };
            auto read_rm_xmm = [&](const DecodedX64Insn& ins, uint32_t w) -> BVNodeId {
                if (ins.modrm.is_reg) return read_xmm_reg(ins.modrm.rm_reg, w);
                if (ins.modrm.rip_rel) return read_rip_const(ins, w / 8);
                BVNodeId addr = eval_ea(ins);
                return read_memory_bv(ctx, init_mem, out.stores, addr, w / 8);
            };
            auto write_xmm_scalar = [&](uint8_t r, BVNodeId v, uint32_t w, bool zero_upper) {
                size_t idx = r & 15u;
                BVNodeId val = fit_w(ctx, v, w, false);
                if (w == 128) { st.xmm_lo[idx] = ctx.make_extract(val, 63, 0); st.xmm_hi[idx] = ctx.make_extract(val, 127, 64); }
                else if (w == 64) { st.xmm_lo[idx] = val; if (zero_upper) st.xmm_hi[idx] = ctx.make_const(0, 64); }
                else if (zero_upper) { st.xmm_lo[idx] = fit_w(ctx, val, 64, false); st.xmm_hi[idx] = ctx.make_const(0, 64); }
                else { st.xmm_lo[idx] = ctx.make_concat(ctx.make_extract(st.xmm_lo[idx], 63, w), val); }
            };
            auto write_rm_xmm = [&](const DecodedX64Insn& ins, BVNodeId v, uint32_t w, bool zero_upper) {
                if (ins.modrm.is_reg) { write_xmm_scalar(ins.modrm.rm_reg, v, w, zero_upper); return; }
                if (ins.modrm.rip_rel) { out.supported = false; out.error_msg = "Write to RIP-relative XMM unsupported"; return; }
                BVNodeId addr = eval_ea(ins);
                out.stores.push_back({cur_cond, addr, w / 8, fit_w(ctx, v, w, false),
                                      is_mc_callee_frame_store(ctx, addr, w / 8), false});
            };

            const X64McBlock& blk = cfg.blocks[cfg.rpo_order[ri]];
            bool terminated = false;
            for (const DecodedX64Insn& ins : blk.insns) {
                const uint32_t gw = ins.rex_w ? 64u : (ins.has_66 ? 16u : 32u);
                if (ins.is_vex) {
                    if (ins.vex_map == 1 && ins.op == 0x77 && ins.vex_pp == 0) {
                        if (ins.vex_l == 1u) {
                            for (size_t i = 0; i < 16; ++i) { st.xmm_lo[i] = ctx.make_const(0, 64); st.xmm_hi[i] = ctx.make_const(0, 64); }
                        }
                        continue;
                    }
                    if (ins.vex_map == 1 && (ins.vex_pp == 2 || ins.vex_pp == 3)) {
                        const uint32_t fw = (ins.vex_pp == 2) ? 32u : 64u;
                        auto write_vex_merge = [&](uint8_t dst_r, uint8_t vsrc_r, BVNodeId low_v) {
                            size_t d = dst_r & 15u, v = vsrc_r & 15u;
                            st.xmm_hi[d] = st.xmm_hi[v];
                            st.xmm_lo[d] = (fw == 64) ? low_v : ctx.make_concat(ctx.make_extract(st.xmm_lo[v], 63, fw), low_v);
                        };
                        if (ins.op == 0x10) {
                            BVNodeId rhs = read_rm_xmm(ins, fw);
                            if (ins.modrm.is_reg) write_vex_merge(ins.reg, ins.vex_vvvv, rhs);
                            else write_xmm_scalar(ins.reg, rhs, fw, true);
                            continue;
                        }
                        if (ins.op == 0x11) {
                            BVNodeId src = read_xmm_reg(ins.reg, fw);
                            if (ins.modrm.is_reg) write_vex_merge(ins.modrm.rm_reg, ins.vex_vvvv, src);
                            else write_rm_xmm(ins, src, fw, false);
                            continue;
                        }
                        BVOp fop = BVOp::FAdd;
                        bool is_fbin = true;
                        if (ins.op == 0x58) fop = BVOp::FAdd;
                        else if (ins.op == 0x5C) fop = BVOp::FSub;
                        else if (ins.op == 0x59) fop = BVOp::FMul;
                        else if (ins.op == 0x5E) fop = BVOp::FDiv;
                        else if (ins.op == 0x5D) fop = BVOp::FMin;
                        else if (ins.op == 0x5F) fop = BVOp::FMax;
                        else is_fbin = false;
                        if (is_fbin) {
                            BVNodeId r = ctx.make_binary(fop, read_xmm_reg(ins.vex_vvvv, fw), read_rm_xmm(ins, fw), fw);
                            write_vex_merge(ins.reg, ins.vex_vvvv, r);
                            continue;
                        }
                    }
                    out.supported = false; out.error_msg = "Unsupported VEX opcode in x64 MC"; return out;
                }

                if (ins.esc == 1) {
                    const uint8_t op2 = ins.op;
                    if (op2 == 0x0B) { emit_trap(ctx.make_const(1, 1)); terminated = true; break; }
                    if (op2 == 0x1F) continue;
                    if (op2 >= 0x80 && op2 <= 0x8F) {
                        BVNodeId taken = eval_cc(ctx, st, ins.cc);
                        route_pc(ri, level, ctx.make_binary(BVOp::And, cur_cond, taken, 1), ins.branch_target, st);
                        cur_cond = ctx.make_binary(BVOp::And, cur_cond, ctx.make_unary(BVOp::Not, taken, 1), 1);
                        continue;
                    }
                    if (op2 >= 0x90 && op2 <= 0x9F) { write_rm_gpr(ins, ctx.make_zext(eval_cc(ctx, st, static_cast<uint8_t>(op2 & 0xFu)), 7), 8); continue; }
                    if (op2 >= 0x40 && op2 <= 0x4F) {
                        BVNodeId bit = eval_cc(ctx, st, static_cast<uint8_t>(op2 & 0xFu));
                        write_gpr(ins, ins.reg, ctx.make_ite(bit, read_rm_gpr(ins, gw), read_gpr(ins, ins.reg, gw)), gw);
                        continue;
                    }
                    if (op2 == 0xAF) {
                        BVNodeId a = read_gpr(ins, ins.reg, gw), b = read_rm_gpr(ins, gw);
                        write_gpr(ins, ins.reg, ctx.make_binary(BVOp::Mul, a, b, gw), gw);
                        st.of = st.cf = ctx.make_binary(BVOp::SMulOvf, a, b, 1);
                        st.zf = fresh_uflag(); st.sf = fresh_uflag(); st.pf = fresh_uflag();
                        continue;
                    }
                    if (op2 == 0xB6 || op2 == 0xB7 || op2 == 0xBE || op2 == 0xBF) {
                        uint32_t sw = (op2 == 0xB6 || op2 == 0xBE) ? 8u : 16u;
                        bool sx = (op2 == 0xBE || op2 == 0xBF);
                        BVNodeId sv = read_rm_gpr(ins, sw);
                        write_gpr(ins, ins.reg, sx ? ctx.make_sext(sv, gw - sw) : ctx.make_zext(sv, gw - sw), gw);
                        continue;
                    }
                    if (ins.has_f3 && (op2 == 0xB8 || op2 == 0xBC || op2 == 0xBD)) {
                        BVOp uop = (op2 == 0xB8) ? BVOp::Popcnt : (op2 == 0xBD) ? BVOp::Clz : BVOp::Ctz;
                        write_gpr(ins, ins.reg, ctx.make_unary(uop, read_rm_gpr(ins, gw), gw), gw);
                        clobber_flags(st);
                        continue;
                    }
                    if (op2 == 0xAC || op2 == 0xAD) {
                        if (gw == 16u) { out.supported = false; out.error_msg = "16-bit SHRD unsupported in x64 MC"; return out; }
                        BVNodeId lo = read_rm_gpr(ins, gw), hi = read_gpr(ins, ins.reg, gw);
                        BVNodeId raw_c = (op2 == 0xAC) ? ctx.make_const(ins.imm & 0xFFu, gw) : fit_w(ctx, st.gprs[1], gw);
                        BVNodeId cnt = ctx.make_binary(BVOp::And, raw_c, ctx.make_const(gw - 1, gw), gw);
                        BVNodeId rot = ctx.make_binary(BVOp::Or, ctx.make_binary(BVOp::LShr, lo, cnt, gw),
                            ctx.make_binary(BVOp::Shl, hi, ctx.make_binary(BVOp::Sub, ctx.make_const(gw, gw), cnt, gw), gw), gw);
                        write_rm_gpr(ins, ctx.make_ite(ctx.make_binary(BVOp::Ne, cnt, ctx.make_const(0, gw), 1), rot, lo), gw);
                        clobber_flags(st);
                        continue;
                    }
                    if ((ins.has_f2 || ins.has_f3) && (op2 == 0x10 || op2 == 0x11)) {
                        uint32_t fw = ins.has_f3 ? 32u : 64u;
                        if (op2 == 0x10) write_xmm_scalar(ins.reg, read_rm_xmm(ins, fw), fw, !ins.modrm.is_reg);
                        else             write_rm_xmm(ins, read_xmm_reg(ins.reg, fw), fw, false);
                        continue;
                    }
                    if (!ins.has_f2 && !ins.has_f3 && (op2 == 0x28 || op2 == 0x29 || op2 == 0x10 || op2 == 0x11)) {
                        const bool is_load = (op2 == 0x28 || op2 == 0x10);
                        if (ins.modrm.is_reg) {
                            size_t d = is_load ? (ins.reg & 15u) : (ins.modrm.rm_reg & 15u);
                            size_t s = is_load ? (ins.modrm.rm_reg & 15u) : (ins.reg & 15u);
                            st.xmm_lo[d] = st.xmm_lo[s];
                            st.xmm_hi[d] = st.xmm_hi[s];
                        } else if (is_load) {
                            write_xmm_scalar(ins.reg, read_rm_xmm(ins, 128), 128, true);
                        } else {
                            write_rm_xmm(ins, read_xmm_reg(ins.reg, 128), 128, true);
                        }
                        continue;
                    }
                    if (ins.has_66 && op2 == 0x6E) { write_xmm_scalar(ins.reg, read_rm_gpr(ins, ins.rex_w ? 64u : 32u), ins.rex_w ? 64u : 32u, true); continue; }
                    if (ins.has_66 && op2 == 0x7E) { uint32_t w = ins.rex_w ? 64u : 32u; write_rm_gpr(ins, read_xmm_reg(ins.reg, w), w); continue; }
                    if (ins.has_f3 && op2 == 0x7E) { write_xmm_scalar(ins.reg, read_rm_xmm(ins, 64), 64, true); continue; }
                    if ((ins.has_f2 || ins.has_f3) &&
                        (op2 == 0x58 || op2 == 0x5C || op2 == 0x59 || op2 == 0x5E || op2 == 0x5D || op2 == 0x5F || op2 == 0x51)) {
                        uint32_t fw = ins.has_f3 ? 32u : 64u;
                        BVNodeId rhs = read_rm_xmm(ins, fw);
                        BVNodeId res = (op2 == 0x51) ? ctx.make_unary(BVOp::FSqrt, rhs, fw)
                            : ctx.make_binary((op2 == 0x58) ? BVOp::FAdd : (op2 == 0x5C) ? BVOp::FSub
                                            : (op2 == 0x59) ? BVOp::FMul : (op2 == 0x5E) ? BVOp::FDiv
                                            : (op2 == 0x5D) ? BVOp::FMin : BVOp::FMax,
                                              read_xmm_reg(ins.reg, fw), rhs, fw);
                        write_xmm_scalar(ins.reg, res, fw, false);
                        continue;
                    }
                    if ((ins.has_f2 || ins.has_f3) && op2 == 0x2A) {
                        uint32_t sw = ins.rex_w ? 64u : 32u, dw = ins.has_f3 ? 32u : 64u;
                        write_xmm_scalar(ins.reg, ctx.make_unary(BVOp::SiToFp, read_rm_gpr(ins, sw), dw), dw, false);
                        continue;
                    }
                    if ((ins.has_f2 || ins.has_f3) && op2 == 0x2C) {
                        uint32_t sw = ins.has_f3 ? 32u : 64u, dw = ins.rex_w ? 64u : 32u;
                        write_gpr(ins, ins.reg, ctx.make_unary(BVOp::FpToSi, read_rm_xmm(ins, sw), dw), dw);
                        continue;
                    }
                    if ((ins.has_f2 || ins.has_f3) && op2 == 0x5A) {
                        uint32_t sw = ins.has_f3 ? 32u : 64u, dw = ins.has_f3 ? 64u : 32u;
                        write_xmm_scalar(ins.reg, ctx.make_unary(ins.has_f3 ? BVOp::FpExt : BVOp::FpTrunc, read_rm_xmm(ins, sw), dw), dw, false);
                        continue;
                    }
                    if (op2 == 0x2E) {
                        uint32_t fw = ins.has_66 ? 64u : 32u;
                        BVNodeId a = read_xmm_reg(ins.reg, fw), b = read_rm_xmm(ins, fw);
                        BVNodeId unord = ctx.make_binary(BVOp::Or,
                            ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::FEq, a, a, 1), 1),
                            ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::FEq, b, b, 1), 1), 1);
                        st.zf = ctx.make_binary(BVOp::Or, unord, ctx.make_binary(BVOp::FEq, a, b, 1), 1);
                        st.cf = ctx.make_binary(BVOp::Or, unord, ctx.make_binary(BVOp::FLt, a, b, 1), 1);
                        st.pf = unord; st.sf = st.of = ctx.make_const(0, 1);
                        continue;
                    }
                    if (op2 == 0x57 || (ins.has_66 && op2 == 0xEF)) {
                        if (ins.modrm.is_reg && (ins.reg & 15u) == (ins.modrm.rm_reg & 15u)) {
                            st.xmm_lo[ins.reg & 15u] = ctx.make_const(0, 64);
                            st.xmm_hi[ins.reg & 15u] = ctx.make_const(0, 64);
                        } else {
                            write_xmm_scalar(ins.reg, ctx.make_binary(BVOp::Xor, read_xmm_reg(ins.reg, 128), read_rm_xmm(ins, 128), 128), 128, true);
                        }
                        continue;
                    }
                    out.supported = false; out.error_msg = "Unsupported 0F opcode in x64 MC"; return out;
                }

                const uint8_t op = ins.op;
                if (op == 0x90) continue;
                if (op == 0xCC) { emit_trap(ctx.make_const(1, 1)); terminated = true; break; }
                if (op == 0xEB || op == 0xE9) { route_pc(ri, level, cur_cond, ins.branch_target, st); terminated = true; break; }
                if (op >= 0x70 && op <= 0x7F) {
                    BVNodeId taken = eval_cc(ctx, st, ins.cc);
                    route_pc(ri, level, ctx.make_binary(BVOp::And, cur_cond, taken, 1), ins.branch_target, st);
                    cur_cond = ctx.make_binary(BVOp::And, cur_cond, ctx.make_unary(BVOp::Not, taken, 1), 1);
                    continue;
                }
                if (op >= 0x50 && op <= 0x57) {
                    if (ins.has_66 && !ins.rex_w) { out.supported = false; out.error_msg = "16-bit PUSH unsupported"; return out; }
                    uint8_t r = static_cast<uint8_t>((op - 0x50u) | (ins.rex_b << 3));
                    BVNodeId val = st.gprs[r & 15u];
                    st.gprs[4] = ctx.make_binary(BVOp::Sub, st.gprs[4], ctx.make_const(8, 64), 64);
                    out.stores.push_back({cur_cond, st.gprs[4], 8, val,
                                          is_mc_callee_frame_store(ctx, st.gprs[4], 8), false});
                    continue;
                }
                if (op >= 0x58 && op <= 0x5F) {
                    if (ins.has_66 && !ins.rex_w) { out.supported = false; out.error_msg = "16-bit POP unsupported"; return out; }
                    uint8_t r = static_cast<uint8_t>((op - 0x58u) | (ins.rex_b << 3));
                    BVNodeId val = read_memory_bv(ctx, init_mem, out.stores, st.gprs[4], 8);
                    st.gprs[4] = ctx.make_binary(BVOp::Add, st.gprs[4], ctx.make_const(8, 64), 64);
                    st.gprs[r & 15u] = val;
                    continue;
                }
                if (op == 0xC9) {
                    if (ins.has_66 && !ins.rex_w) { out.supported = false; out.error_msg = "16-bit LEAVE unsupported"; return out; }
                    st.gprs[4] = st.gprs[5];
                    BVNodeId old_rbp = read_memory_bv(ctx, init_mem, out.stores, st.gprs[4], 8);
                    st.gprs[4] = ctx.make_binary(BVOp::Add, st.gprs[4], ctx.make_const(8, 64), 64);
                    st.gprs[5] = old_rbp;
                    continue;
                }
                if (op == 0xC3) {
                    BVNodeId ra = read_memory_bv(ctx, init_mem, out.stores, st.gprs[4], 8);
                    st.gprs[4] = ctx.make_binary(BVOp::Add, st.gprs[4], ctx.make_const(8, 64), 64);
                    bool first_ret = (ctx.nodes()[out.returned].op == BVOp::Const && ctx.nodes()[out.returned].imm == 0);
                    out.returned = ctx.make_binary(BVOp::Or, out.returned, cur_cond, 1);
                    out.completed = ctx.make_binary(BVOp::Or, out.completed, cur_cond, 1);
                    out.ret_addr = first_ret ? ra : ctx.make_ite(cur_cond, ra, out.ret_addr);
                    for (size_t i = 0; i < 16; ++i) {
                        out.ret_gprs[i] = first_ret ? st.gprs[i] : ctx.make_ite(cur_cond, st.gprs[i], out.ret_gprs[i]);
                        BVNodeId x128 = ctx.make_concat(st.xmm_hi[i], st.xmm_lo[i]);
                        out.ret_xmms[i] = first_ret ? x128 : ctx.make_ite(cur_cond, x128, out.ret_xmms[i]);
                    }
                    if (!mir_fn.return_type().is_void()) {
                        BVNodeId rv = mir_fn.return_type().is_float() ? fit_w(ctx, st.xmm_lo[0], ret_w, false)
                                                                      : fit_w(ctx, st.gprs[0], ret_w, false);
                        out.ret_val = first_ret ? rv : ctx.make_ite(cur_cond, rv, out.ret_val);
                    }
                    terminated = true;
                    break;
                }
                if (op == 0x98) {
                    if (ins.has_66 && !ins.rex_w) { out.supported = false; out.error_msg = "16-bit CBW unsupported"; return out; }
                    st.gprs[0] = ins.rex_w ? ctx.make_sext(fit_w(ctx, st.gprs[0], 32), 32)
                                           : ctx.make_zext(ctx.make_sext(fit_w(ctx, st.gprs[0], 16), 16), 32);
                    continue;
                }
                if (op == 0x99) {
                    if (ins.has_66 && !ins.rex_w) { out.supported = false; out.error_msg = "16-bit CWD unsupported"; return out; }
                    if (ins.rex_w) {
                        BVNodeId rax = st.gprs[0];
                        BVNodeId rdx = ctx.make_ite(ctx.make_extract(rax, 63, 63), ctx.make_const(~0ULL, 64), ctx.make_const(0ULL, 64));
                        st.gprs[2] = rdx; st.cqo_rax = rax; st.cqo_rdx = rdx;
                    } else {
                        BVNodeId eax = fit_w(ctx, st.gprs[0], 32);
                        BVNodeId edx = ctx.make_zext(ctx.make_ite(ctx.make_extract(eax, 31, 31), ctx.make_const(0xFFFFFFFFu, 32), ctx.make_const(0, 32)), 32);
                        st.gprs[2] = edx; st.cdq_eax = eax; st.cdq_edx = edx;
                    }
                    continue;
                }
                if (op >= 0xB8 && op <= 0xBF) { write_gpr(ins, static_cast<uint8_t>((op - 0xB8u) | (ins.rex_b << 3)), ctx.make_const(ins.imm, gw), gw); continue; }
                if (op >= 0xB0 && op <= 0xB7) { write_gpr(ins, static_cast<uint8_t>((op - 0xB0u) | (ins.rex_b << 3)), ctx.make_const(ins.imm & 0xFFu, 8), 8); continue; }
                if (op == 0x88 || op == 0x89) { uint32_t w = (op == 0x88) ? 8u : gw; write_rm_gpr(ins, read_gpr(ins, ins.reg, w), w); continue; }
                if (op == 0x8A || op == 0x8B) { uint32_t w = (op == 0x8A) ? 8u : gw; write_gpr(ins, ins.reg, read_rm_gpr(ins, w), w); continue; }
                if (op == 0xC6 || op == 0xC7) {
                    if ((ins.reg & 7u) != 0u) { out.supported = false; out.error_msg = "Unsupported C6/C7 reg extension"; return out; }
                    uint32_t w = (op == 0xC6) ? 8u : gw; write_rm_gpr(ins, ctx.make_const(ins.imm, w), w); continue;
                }
                if (op == 0x63) {
                    if (ins.rex_w) write_gpr(ins, ins.reg, ctx.make_sext(read_rm_gpr(ins, 32), 32), 64);
                    else           write_gpr(ins, ins.reg, read_rm_gpr(ins, gw), gw);
                    continue;
                }
                if (op == 0x8D) {
                    if (ins.modrm.is_reg || ins.modrm.rip_rel) { out.supported = false; out.error_msg = "Unsupported LEA form in x64 MC"; return out; }
                    write_gpr(ins, ins.reg, fit_w(ctx, eval_ea(ins), gw), gw);
                    continue;
                }
                if (op == 0x87) { BVNodeId a = read_rm_gpr(ins, gw), b = read_gpr(ins, ins.reg, gw); write_rm_gpr(ins, b, gw); write_gpr(ins, ins.reg, a, gw); continue; }
                if (op == 0x69 || op == 0x6B) {
                    BVNodeId a = read_rm_gpr(ins, gw), b = ctx.make_const(ins.imm, gw);
                    write_gpr(ins, ins.reg, ctx.make_binary(BVOp::Mul, a, b, gw), gw);
                    st.of = st.cf = ctx.make_binary(BVOp::SMulOvf, a, b, 1);
                    st.zf = fresh_uflag(); st.sf = fresh_uflag(); st.pf = fresh_uflag();
                    continue;
                }
                if (op == 0x84 || op == 0x85 || op == 0xA8 || op == 0xA9) {
                    uint32_t w = (op == 0x84 || op == 0xA8) ? 8u : gw;
                    BVNodeId a = (op == 0xA8 || op == 0xA9) ? read_gpr(ins, 0, w) : read_rm_gpr(ins, w);
                    BVNodeId b = (op == 0xA8 || op == 0xA9) ? ctx.make_const(ins.imm, w) : read_gpr(ins, ins.reg, w);
                    set_logic_f(ctx, st, ctx.make_binary(BVOp::And, a, b, w), w);
                    continue;
                }
                auto exec_alu = [&](uint8_t grp, BVNodeId a, BVNodeId b, uint32_t w, bool wr_rm, bool wr_reg, bool wr_rax) -> bool {
                    BVNodeId r = 0;
                    switch (grp) {
                        case 0: r = ctx.make_binary(BVOp::Add, a, b, w); set_add_f(ctx, st, a, b, r, w); break;
                        case 1: r = ctx.make_binary(BVOp::Or,  a, b, w); set_logic_f(ctx, st, r, w); break;
                        case 4: r = ctx.make_binary(BVOp::And, a, b, w); set_logic_f(ctx, st, r, w); break;
                        case 5: r = ctx.make_binary(BVOp::Sub, a, b, w); set_sub_f(ctx, st, a, b, r, w); break;
                        case 6: r = ctx.make_binary(BVOp::Xor, a, b, w); set_logic_f(ctx, st, r, w); break;
                        case 7: r = ctx.make_binary(BVOp::Sub, a, b, w); set_sub_f(ctx, st, a, b, r, w); return true;
                        default: out.supported = false; out.error_msg = "Unsupported ALU group in x64 MC"; return false;
                    }
                    if (wr_rm) write_rm_gpr(ins, r, w);
                    else if (wr_reg) write_gpr(ins, ins.reg, r, w);
                    else if (wr_rax) write_gpr(ins, 0, r, w);
                    return true;
                };
                if (op <= 0x3D) {
                    uint8_t grp = op >> 3, low = op & 7u;
                    uint32_t w = (low == 0 || low == 2 || low == 4) ? 8u : gw;
                    if (low == 0 || low == 1) {
                        if (grp == 6 && ins.modrm.is_reg && ins.modrm.rm_reg == ins.reg) {
                            BVNodeId z = ctx.make_const(0, w); write_gpr(ins, ins.reg, z, w); set_logic_f(ctx, st, z, w);
                        } else if (!exec_alu(grp, read_rm_gpr(ins, w), read_gpr(ins, ins.reg, w), w, true, false, false)) return out;
                    } else if (low == 2 || low == 3) {
                        if (grp == 6 && ins.modrm.is_reg && ins.modrm.rm_reg == ins.reg) {
                            BVNodeId z = ctx.make_const(0, w); write_gpr(ins, ins.reg, z, w); set_logic_f(ctx, st, z, w);
                        } else if (!exec_alu(grp, read_gpr(ins, ins.reg, w), read_rm_gpr(ins, w), w, false, true, false)) return out;
                    } else if (low == 4 || low == 5) {
                        if (!exec_alu(grp, read_gpr(ins, 0, w), ctx.make_const(ins.imm, w), w, false, false, true)) return out;
                    }
                    continue;
                }
                if (op == 0x80 || op == 0x81 || op == 0x83) {
                    if (!exec_alu(ins.reg & 7u, read_rm_gpr(ins, (op == 0x80) ? 8u : gw), ctx.make_const(ins.imm, (op == 0x80) ? 8u : gw),
                                  (op == 0x80) ? 8u : gw, true, false, false)) return out;
                    continue;
                }
                if (op == 0xC0 || op == 0xC1 || op == 0xD0 || op == 0xD1 || op == 0xD2 || op == 0xD3) {
                    uint32_t w = (op == 0xC0 || op == 0xD0 || op == 0xD2) ? 8u : gw;
                    BVNodeId a = read_rm_gpr(ins, w);
                    BVNodeId raw_c = (op == 0xC0 || op == 0xC1) ? ctx.make_const(ins.imm & 0xFFu, w)
                                   : (op == 0xD0 || op == 0xD1) ? ctx.make_const(1, w) : fit_w(ctx, st.gprs[1], w);
                    uint8_t sub = ins.reg & 7u;
                    BVNodeId r = 0;
                    if (sub == 4 || sub == 5 || sub == 7) {
                        BVOp sop = (sub == 4) ? BVOp::Shl : (sub == 5) ? BVOp::LShr : BVOp::AShr;
                        if (w < 32u) {
                            // x86-64 masks 8/16-bit shift counts by 0x1F (31), NOT (w - 1).
                            BVNodeId cnt32 = ctx.make_zext(fit_w(ctx, raw_c, 5), 27);
                            BVNodeId a32 = fit_w(ctx, a, 32, sub == 7);
                            r = fit_w(ctx, ctx.make_binary(sop, a32, cnt32, 32), w);
                        } else {
                            r = ctx.make_binary(sop, a, raw_c, w);
                        }
                    } else if (sub == 1) {
                        BVNodeId cnt = ctx.make_binary(BVOp::And, raw_c, ctx.make_const(w - 1, w), w);
                        BVNodeId rot = ctx.make_binary(BVOp::Or, ctx.make_binary(BVOp::LShr, a, cnt, w),
                            ctx.make_binary(BVOp::Shl, a, ctx.make_binary(BVOp::Sub, ctx.make_const(w, w), cnt, w), w), w);
                        r = ctx.make_ite(ctx.make_binary(BVOp::Ne, cnt, ctx.make_const(0, w), 1), rot, a);
                    } else { out.supported = false; out.error_msg = "Unsupported shift/rotate subop"; return out; }
                    write_rm_gpr(ins, r, w);
                    clobber_flags(st);
                    continue;
                }
                if (op == 0xF6 || op == 0xF7) {
                    uint32_t w = (op == 0xF6) ? 8u : gw;
                    uint8_t sub = ins.reg & 7u;
                    BVNodeId a = read_rm_gpr(ins, w);
                    if (sub == 0 || sub == 1) { set_logic_f(ctx, st, ctx.make_binary(BVOp::And, a, ctx.make_const(ins.imm, w), w), w); continue; }
                    if (sub == 2) { write_rm_gpr(ins, ctx.make_unary(BVOp::Not, a, w), w); continue; }
                    if (sub == 3) { BVNodeId r = ctx.make_unary(BVOp::Neg, a, w); write_rm_gpr(ins, r, w); set_sub_f(ctx, st, ctx.make_const(0, w), a, r, w); continue; }
                    if ((sub == 6 || sub == 7) && (w == 32 || w == 64)) {
                        clobber_flags(st);
                        const bool is_s = (sub == 7);
                        if (w == 64) {
                            BVNodeId rax = st.gprs[0], rdx = st.gprs[2];
                            if (is_s) {
                                if (rax != st.cqo_rax || rdx != st.cqo_rdx) { out.supported = false; out.error_msg = "64-bit idiv without cqo"; return out; }
                                BVNodeId ovf = ctx.make_binary(BVOp::And, ctx.make_binary(BVOp::Eq, rax, ctx.make_const(0x8000000000000000ULL, 64), 1),
                                                               ctx.make_binary(BVOp::Eq, a, ctx.make_const(~0ULL, 64), 1), 1);
                                emit_trap(ctx.make_binary(BVOp::Or, ctx.make_binary(BVOp::Eq, a, ctx.make_const(0, 64), 1), ovf, 1));
                                st.gprs[0] = ctx.make_binary(BVOp::SDiv, rax, a, 64);
                                st.gprs[2] = ctx.make_binary(BVOp::SRem, rax, a, 64);
                            } else {
                                uint64_t rdx_c = 1;
                                if (!try_eval_const_u64(ctx, rdx, rdx_c) || rdx_c != 0) { out.supported = false; out.error_msg = "64-bit div with non-zero RDX"; return out; }
                                emit_trap(ctx.make_binary(BVOp::Eq, a, ctx.make_const(0, 64), 1));
                                st.gprs[0] = ctx.make_binary(BVOp::UDiv, rax, a, 64);
                                st.gprs[2] = ctx.make_binary(BVOp::URem, rax, a, 64);
                            }
                        } else {
                            BVNodeId r32 = fit_w(ctx, st.gprs[0], 32), d32_f = st.gprs[2], d32 = fit_w(ctx, d32_f, 32);
                            uint64_t rdx_c = 1;
                            if (is_s && r32 == st.cdq_eax && d32_f == st.cdq_edx) {
                                BVNodeId ovf = ctx.make_binary(BVOp::And, ctx.make_binary(BVOp::Eq, r32, ctx.make_const(0x80000000ULL, 32), 1),
                                                               ctx.make_binary(BVOp::Eq, a, ctx.make_const(0xFFFFFFFFULL, 32), 1), 1);
                                emit_trap(ctx.make_binary(BVOp::Or, ctx.make_binary(BVOp::Eq, a, ctx.make_const(0, 32), 1), ovf, 1));
                                st.gprs[0] = ctx.make_zext(ctx.make_binary(BVOp::SDiv, r32, a, 32), 32);
                                st.gprs[2] = ctx.make_zext(ctx.make_binary(BVOp::SRem, r32, a, 32), 32);
                            } else if (!is_s && try_eval_const_u64(ctx, d32_f, rdx_c) && (rdx_c & 0xFFFFFFFFULL) == 0) {
                                emit_trap(ctx.make_binary(BVOp::Eq, a, ctx.make_const(0, 32), 1));
                                st.gprs[0] = ctx.make_zext(ctx.make_binary(BVOp::UDiv, r32, a, 32), 32);
                                st.gprs[2] = ctx.make_zext(ctx.make_binary(BVOp::URem, r32, a, 32), 32);
                            } else {
                                BVNodeId num64 = ctx.make_concat(d32, r32);
                                BVNodeId dv64 = is_s ? ctx.make_sext(a, 32) : ctx.make_zext(a, 32);
                                BVNodeId q64 = ctx.make_binary(is_s ? BVOp::SDiv : BVOp::UDiv, num64, dv64, 64);
                                BVNodeId r64 = ctx.make_binary(is_s ? BVOp::SRem : BVOp::URem, num64, dv64, 64);
                                BVNodeId q32 = ctx.make_extract(q64, 31, 0);
                                BVNodeId ovf = is_s ? ctx.make_binary(BVOp::Ne, ctx.make_sext(q32, 32), q64, 1)
                                                    : ctx.make_binary(BVOp::Ne, ctx.make_extract(q64, 63, 32), ctx.make_const(0, 32), 1);
                                emit_trap(ctx.make_binary(BVOp::Or, ctx.make_binary(BVOp::Eq, a, ctx.make_const(0, 32), 1), ovf, 1));
                                st.gprs[0] = ctx.make_zext(q32, 32);
                                st.gprs[2] = ctx.make_zext(ctx.make_extract(r64, 31, 0), 32);
                            }
                        }
                        continue;
                    }
                    out.supported = false; out.error_msg = "Unsupported F6/F7 subop in x64 MC"; return out;
                }
                if (op == 0xFF && ((ins.reg & 7u) == 0u || (ins.reg & 7u) == 1u)) {
                    BVNodeId a = read_rm_gpr(ins, gw), one = ctx.make_const(1, gw);
                    if ((ins.reg & 7u) == 0u) { BVNodeId r = ctx.make_binary(BVOp::Add, a, one, gw); write_rm_gpr(ins, r, gw); set_add_f(ctx, st, a, one, r, gw, true); }
                    else                      { BVNodeId r = ctx.make_binary(BVOp::Sub, a, one, gw); write_rm_gpr(ins, r, gw); set_sub_f(ctx, st, a, one, r, gw, true); }
                    continue;
                }
                out.supported = false;
                out.error_msg = "Unsupported x64 opcode in MC executor: 0x" + std::to_string(op);
                return out;
            }
            if (!out.supported) return out;
            if (!terminated && !blk.insns.empty()) route_pc(ri, level, cur_cond, blk.insns.back().end, st);
            if (!out.supported) return out;
        }
    }
    return out;
}

struct BuiltX64McQuery {
    explicit BuiltX64McQuery(bool raw_no_rewrite = false) : ctx(raw_no_rewrite) {}
    BVContext ctx;
    X64LirExecResult out_lir;
    X64McExecResult out_mc;
    BVNodeId trap_diff = 0, ret_diff = 0, mem_diff = 0, abi_diff = 0, mismatch = 0;
    EquivStatus early_status = EquivStatus::ProvenEquivalent;
    std::string early_diag;
};

BuiltX64McQuery build_x64_mc_query(
    const Function& mir_fn, const LirFunction& post_ra,
    const std::vector<uint8_t>& code_bytes, const EquivOptions& opts, bool raw_no_rewrite) {

    BuiltX64McQuery q(raw_no_rewrite);
    std::vector<BVNodeId> param_vars;
    for (size_t i = 0; i < mir_fn.param_count(); ++i) {
        Type pt = mir_fn.param_type(i);
        uint32_t w = x64_mir_type_width(pt);
        if (w == 0) { q.early_status = EquivStatus::Unsupported; q.early_diag = "Unsupported param type in x64 MC"; return q; }
        param_vars.push_back(q.ctx.make_var("arg" + std::to_string(i), w, pt.is_float()));
    }
    if (!mir_fn.return_type().is_void() && x64_mir_type_width(mir_fn.return_type()) == 0) {
        q.early_status = EquivStatus::Unsupported; q.early_diag = "Unsupported return type in x64 MC"; return q;
    }

    InitMemEnv init_mem;
    X64EntryInitEnv shared_entry;
    shared_entry.ensure_init(q.ctx);

    q.out_lir = symbolically_execute_x64_lir(q.ctx, mir_fn, post_ra, param_vars, init_mem, opts, &shared_entry);
    if (!q.out_lir.supported) { q.early_status = EquivStatus::Unsupported; q.early_diag = "post-RA x64 LIR: " + q.out_lir.error_msg; return q; }
    q.out_mc = symbolically_execute_x64_mc(q.ctx, mir_fn, post_ra.calling_conv, code_bytes, param_vars, init_mem, shared_entry, opts);
    if (!q.out_mc.supported) { q.early_status = EquivStatus::Unsupported; q.early_diag = "x64 MC: " + q.out_mc.error_msg; return q; }

    // CompCert stack/heap separation precondition: constrain ONLY trusted source
    // (post-RA LIR) caller-memory addresses guarded by their path condition so
    // untrusted machine code can never make `valid_caller_mem` vacuous.
    BVNodeId valid_caller_mem = q.ctx.make_const(1, 1);
    for (const auto& [pc, a] : q.out_lir.caller_mem_accesses) {
        BVNodeId impl = q.ctx.make_binary(
            BVOp::Or, q.ctx.make_unary(BVOp::Not, pc, 1), addr_outside_private_frames(q.ctx, a), 1);
        valid_caller_mem = q.ctx.make_binary(BVOp::And, valid_caller_mem, impl, 1);
    }

    q.trap_diff = q.ctx.make_binary(BVOp::Xor, q.out_lir.trapped, q.out_mc.trapped, 1);
    BVNodeId no_trap = q.ctx.make_binary(
        BVOp::And, q.ctx.make_unary(BVOp::Not, q.out_lir.trapped, 1),
        q.ctx.make_unary(BVOp::Not, q.out_mc.trapped, 1), 1);
    BVNodeId both_ret = q.ctx.make_binary(BVOp::And, q.out_lir.returned, q.out_mc.returned, 1);
    BVNodeId can_cmp_ret = q.ctx.make_binary(BVOp::And, no_trap, both_ret, 1);

    q.ret_diff = q.ctx.make_binary(
        BVOp::And, no_trap, q.ctx.make_binary(BVOp::Xor, q.out_lir.returned, q.out_mc.returned, 1), 1);
    if (!mir_fn.return_type().is_void()) {
        q.ret_diff = q.ctx.make_binary(
            BVOp::Or, q.ret_diff,
            q.ctx.make_binary(BVOp::And, can_cmp_ret,
                              q.ctx.make_binary(BVOp::Ne, q.out_lir.ret_val, q.out_mc.ret_val, 1), 1), 1);
    }

    q.abi_diff = q.ctx.make_binary(
        BVOp::And, can_cmp_ret,
        q.ctx.make_binary(BVOp::Ne, q.out_mc.ret_addr, q.ctx.make_const(kMcRetAddrSentinel, 64), 1), 1);
    q.abi_diff = q.ctx.make_binary(
        BVOp::Or, q.abi_diff,
        q.ctx.make_binary(BVOp::And, can_cmp_ret,
                          q.ctx.make_binary(BVOp::Ne, q.out_mc.ret_gprs[4], q.ctx.make_const(kMcCanonicalRsp + 8, 64), 1), 1), 1);
    const uint32_t must_restore_gprs =
        ((uint32_t{1} << static_cast<uint8_t>(GPR::RBP)) |
         post_ra.calling_conv.callee_saved_gpr_mask() |
         post_ra.reserved_gprs) &
        ~(uint32_t{1} << static_cast<uint8_t>(GPR::RSP));
    const uint32_t must_restore_xmms = post_ra.calling_conv.callee_saved_xmm_mask();
    for (uint8_t r = 0; r < 16; ++r) {
        if (must_restore_gprs & (uint32_t{1} << r)) {
            BVNodeId ne = q.ctx.make_binary(BVOp::Ne, q.out_mc.ret_gprs[r], shared_entry.gprs[r], 1);
            q.abi_diff = q.ctx.make_binary(BVOp::Or, q.abi_diff, q.ctx.make_binary(BVOp::And, can_cmp_ret, ne, 1), 1);
        }
        if (must_restore_xmms & (uint32_t{1} << r)) {
            BVNodeId ne = q.ctx.make_binary(BVOp::Ne, q.out_mc.ret_xmms[r], shared_entry.xmms[r], 1);
            q.abi_diff = q.ctx.make_binary(BVOp::Or, q.abi_diff, q.ctx.make_binary(BVOp::And, can_cmp_ret, ne, 1), 1);
        }
    }

    q.mem_diff = q.ctx.make_const(0, 1);
    if (opts.check_memory) {
        std::vector<BVNodeId> addrs;
        for (const auto* sl : {&q.out_lir.stores, &q.out_mc.stores}) {
            for (const auto& s : *sl) {
                if (s.is_synthetic_stack_arg || s.is_local_alloca) continue;
                for (uint32_t b = 0; b < s.num_bytes; ++b) {
                    BVNodeId ba = (b == 0) ? s.addr : q.ctx.make_binary(BVOp::Add, s.addr, q.ctx.make_const(b, 64), 64);
                    if (std::find(addrs.begin(), addrs.end(), ba) == addrs.end()) addrs.push_back(ba);
                }
            }
        }
        for (BVNodeId ba : addrs) {
            BVNodeId ne = q.ctx.make_binary(
                BVOp::Ne, read_byte_at(q.ctx, init_mem, q.out_lir.stores, ba),
                read_byte_at(q.ctx, init_mem, q.out_mc.stores, ba), 1);
            q.mem_diff = q.ctx.make_binary(BVOp::Or, q.mem_diff, q.ctx.make_binary(BVOp::And, no_trap, ne, 1), 1);
        }
    }
    BVNodeId raw_mismatch = q.ctx.make_binary(
        BVOp::Or, q.trap_diff,
        q.ctx.make_binary(BVOp::Or, q.ret_diff, q.ctx.make_binary(BVOp::Or, q.mem_diff, q.abi_diff, 1), 1), 1);
    q.mismatch = q.ctx.make_binary(BVOp::And, valid_caller_mem, raw_mismatch, 1);
    return q;
}

std::string format_x64_mc_cex(const Function& mir_fn, const BuiltX64McQuery& q, const std::vector<uint64_t>& model) {
    std::ostringstream d;
    d << "Post-RA x64 LIR != Decoded x86-64 Machine Bytes counterexample in @" << mir_fn.name()
      << " (trap_diff=" << q.ctx.eval_concrete(q.trap_diff, model)
      << ", ret_diff=" << q.ctx.eval_concrete(q.ret_diff, model)
      << ", mem_diff=" << q.ctx.eval_concrete(q.mem_diff, model)
      << ", abi_diff=" << q.ctx.eval_concrete(q.abi_diff, model);
    if (q.out_lir.ret_val != 0 && q.out_mc.ret_val != 0) {
        d << ", lir_ret=0x" << std::hex << q.ctx.eval_concrete(q.out_lir.ret_val, model)
          << ", mc_ret=0x" << q.ctx.eval_concrete(q.out_mc.ret_val, model);
    }
    d << ")";
    return d.str();
}

std::vector<certified_vc_detail::ExpectedVcItem> build_x64_mc_vcs(BuiltX64McQuery& q) {
    std::vector<certified_vc_detail::ExpectedVcItem> vcs = {{"x64_mc_mismatch", q.mismatch}};
    const bool l_done = q.ctx.nodes()[q.out_lir.completed].op == BVOp::Const && q.ctx.nodes()[q.out_lir.completed].imm == 1;
    const bool m_done = q.ctx.nodes()[q.out_mc.completed].op == BVOp::Const && q.ctx.nodes()[q.out_mc.completed].imm == 1;
    if (!l_done || !m_done) {
        BVNodeId both = q.ctx.make_binary(BVOp::And, q.out_lir.completed, q.out_mc.completed, 1);
        vcs.push_back({"x64_mc_no_truncation", q.ctx.make_unary(BVOp::Not, both, 1)});
    }
    return vcs;
}

} // namespace

CertifiedMirEquivResult verify_x64_mc_equivalence_certified(
    const Function& mir_fn, const LirFunction& post_ra,
    const std::vector<uint8_t>& code_bytes, const CertifiedMirEquivOptions& opts) {
    using namespace certified_vc_detail;
    BuiltX64McQuery q = build_x64_mc_query(mir_fn, post_ra, code_bytes, opts.equiv_opts, opts.raw_no_rewrite);
    if (q.early_status != EquivStatus::ProvenEquivalent) {
        CertifiedMirEquivResult out;
        out.constructed_without_rewrites = opts.raw_no_rewrite;
        out.equiv = EquivResult{q.early_status, {}, q.early_diag};
        return out;
    }
    return solve_vc_list_certified_result(
        q.ctx, build_x64_mc_vcs(q),
        "Post-RA x64 LIR == x86-64 Machine Bytes certified query for @" + std::string(mir_fn.name()), opts,
        [&](const std::vector<uint64_t>& model) { return format_x64_mc_cex(mir_fn, q, model); });
}

bool verify_x64_mc_certificate(
    const Function& mir_fn, const LirFunction& post_ra,
    const std::vector<uint8_t>& code_bytes, const CertifiedMirEquivResult& cert,
    const CertifiedMirEquivOptions& opts, std::string* err_out) {
    using namespace certified_vc_detail;
    BuiltX64McQuery q = build_x64_mc_query(mir_fn, post_ra, code_bytes, opts.equiv_opts, opts.raw_no_rewrite);
    if (q.early_status != EquivStatus::ProvenEquivalent) {
        return fail_cert(err_out, "re-derived x64 MC query failed: " + q.early_diag);
    }
    return verify_vc_list_result_zero_sat(
        q.ctx, build_x64_mc_vcs(q),
        "Post-RA x64 LIR == x86-64 Machine Bytes certified query for @" + std::string(mir_fn.name()),
        cert, opts, err_out);
}

CertifiedMirEquivResult verify_x64_emit_certified(
    const Function& mir_fn, const LirFunction& post_ra,
    const Target& target, const CertifiedMirEquivOptions& opts) {
    codegen::CompilationResult cr = codegen::compile_lir_to_x64(post_ra, target);
    return verify_x64_mc_equivalence_certified(mir_fn, post_ra, cr.code_buffer.bytes(), opts);
}

} // namespace brass::verify
