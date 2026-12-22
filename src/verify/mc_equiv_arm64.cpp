#include <brass/verify/mc_equiv.hpp>
#include <brass/target/aarch64/aarch64_emit.hpp>
#include "arm64_lir_fn_sym_exec.hpp"
#include "certified_vc_internal.hpp"
#include "lir_sym_exec_arm64.hpp"
#include "mc_decode_arm64.hpp"
#include "mc_equiv_arm64_vec.hpp"
#include "mir_sym_exec.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <sstream>
#include <vector>

namespace brass::verify {

using aarch64::GPR;
using codegen::LirFunction;

namespace {

constexpr uint64_t kArm64McCanonicalSp = 0x7FFC000000010000ULL;
constexpr uint64_t kArm64McStackLow    = 0x7FFC000000000000ULL;
constexpr uint64_t kArm64McStackHigh   = 0x7FFC000000020000ULL;
constexpr uint64_t kArm64LirLocalLow   = 0x7FFF000000000000ULL;
constexpr uint64_t kArm64LirLocalHigh  = 0x7FFF000001000000ULL;
constexpr uint64_t kArm64LirFpLow      = 0x7FFCFFFF00000000ULL;
constexpr uint64_t kArm64LirFpHigh     = 0x7FFD000001000000ULL;

BVNodeId fit_w(BVContext& ctx, BVNodeId n, uint32_t w, bool sext = false) {
    uint32_t cur = ctx.width(n);
    if (cur == w) return n;
    if (cur > w) return ctx.make_extract(n, w - 1, 0);
    return sext ? ctx.make_sext(n, w - cur) : ctx.make_zext(n, w - cur);
}

// Only constant addresses strictly inside the callee's own private stack frame
// `[kArm64McStackLow, kArm64McCanonicalSp)` are frame-private; caller-frame
// clobbers, stack underflows, and symbolic-offset stack writes remain observable.
bool is_arm64_mc_callee_frame_store(const BVContext& ctx, BVNodeId addr, uint32_t nb) {
    uint64_t c = 0;
    if (!try_eval_const_u64(ctx, addr, c)) return false;
    return c >= kArm64McStackLow && c < kArm64McCanonicalSp && nb <= (kArm64McCanonicalSp - c);
}

BVNodeId arm64_addr_outside_private_frames(BVContext& ctx, BVNodeId a) {
    auto not_in = [&](uint64_t lo, uint64_t hi) {
        BVNodeId ge_lo = ctx.make_binary(BVOp::Uge, a, ctx.make_const(lo, 64), 1);
        BVNodeId lt_hi = ctx.make_binary(BVOp::Ult, a, ctx.make_const(hi, 64), 1);
        return ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::And, ge_lo, lt_hi, 1), 1);
    };
    BVNodeId ok1 = not_in(kArm64McStackLow - 16ULL, kArm64McStackHigh);
    BVNodeId ok2 = not_in(kArm64LirLocalLow - 16ULL, kArm64LirLocalHigh);
    BVNodeId ok3 = not_in(kArm64LirFpLow, kArm64LirFpHigh);
    return ctx.make_binary(BVOp::And, ok1, ctx.make_binary(BVOp::And, ok2, ok3, 1), 1);
}

struct Arm64McState {
    std::array<BVNodeId, 32> gprs{};
    std::array<BVNodeId, 32> vec_lo{};
    std::array<BVNodeId, 32> vec_hi{};
    Arm64NzcvState nzcv{};
    BVNodeId cond = 0;

    static void merge_into(BVContext& ctx, Arm64McState& dst, BVNodeId ec, const Arm64McState& src) {
        dst.cond = ctx.make_binary(BVOp::Or, dst.cond, ec, 1);
        for (size_t i = 0; i < 32; ++i) {
            if (dst.gprs[i] != src.gprs[i]) dst.gprs[i] = ctx.make_ite(ec, src.gprs[i], dst.gprs[i]);
            if (dst.vec_lo[i] != src.vec_lo[i]) dst.vec_lo[i] = ctx.make_ite(ec, src.vec_lo[i], dst.vec_lo[i]);
            if (dst.vec_hi[i] != src.vec_hi[i]) dst.vec_hi[i] = ctx.make_ite(ec, src.vec_hi[i], dst.vec_hi[i]);
        }
        auto mb = [&](BVNodeId& d, BVNodeId s) {
            if (d != s) { d = ctx.make_ite(ec, s, d); dst.nzcv.from_subs = false; }
        };
        mb(dst.nzcv.n, src.nzcv.n); mb(dst.nzcv.z, src.nzcv.z);
        mb(dst.nzcv.c, src.nzcv.c); mb(dst.nzcv.v, src.nzcv.v);
    }
};

struct Arm64McExecResult {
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
};

std::pair<BVNodeId, BVNodeId> pack_arm64_v128(BVContext& ctx, Type t, const std::vector<BVNodeId>& lanes) {
    const uint32_t ew = type_bv_width(t.element_type());
    const uint32_t half = static_cast<uint32_t>(lanes.size()) / 2u;
    BVNodeId lo = fit_w(ctx, lanes[half - 1u], ew);
    BVNodeId hi = fit_w(ctx, lanes[lanes.size() - 1u], ew);
    for (uint32_t k = half - 1u; k-- > 0;) {
        lo = ctx.make_concat(lo, fit_w(ctx, lanes[k], ew));
        hi = ctx.make_concat(hi, fit_w(ctx, lanes[half + k], ew));
    }
    return {lo, hi};
}

std::vector<BVNodeId> unpack_arm64_v128(BVContext& ctx, Type t, BVNodeId lo, BVNodeId hi) {
    const uint32_t ew = type_bv_width(t.element_type());
    const uint32_t nlanes = t.vector_lanes();
    const uint32_t half = nlanes / 2u;
    std::vector<BVNodeId> out(nlanes);
    for (uint32_t i = 0; i < half; ++i) {
        const uint32_t bi = i * ew;
        out[i] = (ew == 64u) ? fit_w(ctx, lo, 64u) : ctx.make_extract(lo, bi + ew - 1u, bi);
        out[half + i] = (ew == 64u) ? fit_w(ctx, hi, 64u) : ctx.make_extract(hi, bi + ew - 1u, bi);
    }
    return out;
}

Arm64McExecResult symbolically_execute_arm64_mc(
    BVContext& ctx, const Function& mir_fn, const CallingConvention& cc,
    const std::vector<uint8_t>& code_bytes, const std::vector<BVNodeId>& param_vars,
    const std::vector<std::vector<BVNodeId>>& param_vec_vars,
    InitMemEnv& init_mem, Arm64EntryInitEnv& entry_env, const EquivOptions& opts) {

    Arm64McExecResult out;
    out.completed = ctx.make_const(0, 1);
    out.trapped = ctx.make_const(0, 1);
    out.returned = ctx.make_const(0, 1);
    const Type ret_ty = mir_fn.return_type();
    uint32_t ret_w = type_bv_width(ret_ty);
    out.ret_val = ret_w > 0 ? ctx.make_const(0, ret_w) : 0;
    if (ret_ty.is_v128()) {
        uint32_t ew = type_bv_width(ret_ty.element_type());
        out.ret_vec.assign(ret_ty.vector_lanes(), ctx.make_const(0, ew ? ew : 32));
    }

    Arm64McCfg cfg;
    if (!build_arm64_mc_cfg(code_bytes, cfg, out.error_msg)) {
        out.supported = false;
        return out;
    }

    Arm64McState seed;
    seed.cond = ctx.make_const(1, 1);
    seed.gprs = entry_env.gprs;
    seed.vec_lo = entry_env.vec_lo;
    seed.vec_hi = entry_env.vec_hi;
    seed.gprs[31] = ctx.make_const(kArm64McCanonicalSp, 64);
    seed.nzcv.n = entry_env.nzcv_n; seed.nzcv.z = entry_env.nzcv_z;
    seed.nzcv.c = entry_env.nzcv_c; seed.nzcv.v = entry_env.nzcv_v;
    out.ret_gprs = seed.gprs;
    out.ret_vec_lo = seed.vec_lo;

    size_t gpr_idx = 0, fpr_idx = 0, stack_bytes = 0;
    const bool is_apple = (cc.kind() == CallingConvKind::AppleAAPCS64);
    for (size_t i = 0; i < mir_fn.param_count(); ++i) {
        Type pt = mir_fn.param_type(i);
        if (pt.is_vector()) {
            if (!pt.is_v128() || i >= param_vec_vars.size() || param_vec_vars[i].size() != pt.vector_lanes() || fpr_idx >= 8) {
                out.supported = false;
                out.error_msg = "Unsupported or stack-passed vector param in AArch64 MC";
                return out;
            }
            auto [vlo, vhi] = pack_arm64_v128(ctx, pt, param_vec_vars[i]);
            seed.vec_lo[fpr_idx] = vlo;
            seed.vec_hi[fpr_idx++] = vhi;
            continue;
        }
        uint8_t sz = static_cast<uint8_t>(pt.size_in_bytes());
        if (sz == 0) sz = 8;
        auto alloc_off = [&]() -> int32_t {
            size_t align = is_apple ? ((sz >= 16) ? 16 : (sz >= 8 ? 8 : (sz >= 4 ? 4 : (sz >= 2 ? 2 : 1))))
                                    : ((sz >= 16) ? 16 : 8);
            stack_bytes = (stack_bytes + align - 1) & ~(align - 1);
            int32_t off = static_cast<int32_t>(stack_bytes);
            stack_bytes += is_apple ? sz : ((sz >= 16) ? 16 : 8);
            return off;
        };
        if (pt.is_float()) {
            if (fpr_idx < 8) { seed.vec_lo[fpr_idx] = fit_w(ctx, param_vars[i], 64, false); seed.vec_hi[fpr_idx++] = ctx.make_const(0, 64); }
            else {
                BVNodeId a = ctx.make_const(kArm64McCanonicalSp + static_cast<uint64_t>(alloc_off()), 64);
                out.stores.push_back({ctx.make_const(1, 1), a, sz, fit_w(ctx, param_vars[i], sz * 8u, false), true, true});
            }
        } else {
            if (gpr_idx < 8) seed.gprs[gpr_idx++] = fit_w(ctx, param_vars[i], 64, false);
            else {
                BVNodeId a = ctx.make_const(kArm64McCanonicalSp + static_cast<uint64_t>(alloc_off()), 64);
                out.stores.push_back({ctx.make_const(1, 1), a, sz, fit_w(ctx, param_vars[i], sz * 8u, false), true, true});
            }
        }
    }

    const uint32_t max_level = opts.loop_unroll_bound;
    std::vector<std::vector<std::vector<Arm64McState>>> incoming(
        max_level + 1, std::vector<std::vector<Arm64McState>>(cfg.rpo_order.size()));
    incoming[0][0].push_back(std::move(seed));

    auto route_pc = [&](size_t src_rpo, uint32_t level, BVNodeId edge_cond, size_t target_pc, const Arm64McState& st) {
        if (ctx.nodes()[edge_cond].op == BVOp::Const && ctx.nodes()[edge_cond].imm == 0) return;
        auto it = cfg.leader_to_idx.find(target_pc);
        if (it == cfg.leader_to_idx.end() || cfg.rpo_pos[it->second] == SIZE_MAX) {
            out.supported = false; out.error_msg = "AArch64 MC branch to unknown block offset"; return;
        }
        size_t dst_rpo = cfg.rpo_pos[it->second];
        uint32_t dst_level = (dst_rpo <= src_rpo) ? (level + 1) : level;
        if (dst_level > max_level) { out.hit_truncation = true; return; }
        Arm64McState nxt = st;
        nxt.cond = edge_cond;
        incoming[dst_level][dst_rpo].push_back(std::move(nxt));
    };

    for (uint32_t level = 0; level <= max_level; ++level) {
        for (size_t ri = 0; ri < cfg.rpo_order.size(); ++ri) {
            auto& edges = incoming[level][ri];
            if (edges.empty()) continue;

            Arm64McState st = edges[0];
            for (size_t ei = 1; ei < edges.size(); ++ei) Arm64McState::merge_into(ctx, st, edges[ei].cond, edges[ei]);
            BVNodeId cur_cond = st.cond;

            auto emit_trap = [&](BVNodeId trap_c) {
                BVNodeId tn = ctx.make_binary(BVOp::And, cur_cond, trap_c, 1);
                out.trapped = ctx.make_binary(BVOp::Or, out.trapped, tn, 1);
                out.completed = ctx.make_binary(BVOp::Or, out.completed, tn, 1);
                cur_cond = ctx.make_binary(BVOp::And, cur_cond, ctx.make_unary(BVOp::Not, trap_c, 1), 1);
            };
            auto rd_x = [&](uint32_t r, uint32_t w, bool r31_is_sp) -> BVNodeId {
                if (r == 31u && !r31_is_sp) return ctx.make_const(0, w);
                return fit_w(ctx, st.gprs[r & 31u], w, false);
            };
            auto wr_x = [&](uint32_t r, BVNodeId v, uint32_t w, bool r31_is_sp) {
                if (r == 31u && !r31_is_sp) return;
                st.gprs[r & 31u] = fit_w(ctx, fit_w(ctx, v, w, false), 64, false);
            };
            auto apply_shift = [&](BVNodeId v, uint32_t stype, uint32_t amt, uint32_t w) -> BVNodeId {
                if (amt == 0) return v;
                BVNodeId sa = ctx.make_const(amt, w);
                if (stype == 0) return ctx.make_binary(BVOp::Shl, v, sa, w);
                if (stype == 1) return ctx.make_binary(BVOp::LShr, v, sa, w);
                if (stype == 2) return ctx.make_binary(BVOp::AShr, v, sa, w);
                return ctx.make_binary(BVOp::Or, ctx.make_binary(BVOp::LShr, v, sa, w),
                                       ctx.make_binary(BVOp::Shl, v, ctx.make_const(w - amt, w), w), w);
            };
            auto mem_load = [&](BVNodeId addr, uint32_t nb) -> BVNodeId {
                return read_memory_bv(ctx, init_mem, out.stores, addr, nb);
            };
            auto mem_store = [&](BVNodeId addr, uint32_t nb, BVNodeId val) {
                out.stores.push_back({cur_cond, addr, nb, fit_w(ctx, val, nb * 8, false),
                                      is_arm64_mc_callee_frame_store(ctx, addr, nb), false});
            };

            const Arm64McBlock& blk = cfg.blocks[cfg.rpo_order[ri]];
            bool terminated = false;
            for (const Arm64WordInfo& wi : blk.insns) {
                const uint32_t w = wi.word;
                const uint32_t sf = (w >> 31) & 1u, bw = sf ? 64u : 32u;
                const uint32_t rd = w & 31u, rn = (w >> 5) & 31u, rm = (w >> 16) & 31u;

                if (w == 0xD503201Fu) continue;
                if (wi.is_ret) {
                    bool first_ret = (ctx.nodes()[out.returned].op == BVOp::Const && ctx.nodes()[out.returned].imm == 0);
                    out.returned = ctx.make_binary(BVOp::Or, out.returned, cur_cond, 1);
                    out.completed = ctx.make_binary(BVOp::Or, out.completed, cur_cond, 1);
                    for (size_t i = 0; i < 32; ++i) {
                        out.ret_gprs[i] = first_ret ? st.gprs[i] : ctx.make_ite(cur_cond, st.gprs[i], out.ret_gprs[i]);
                        out.ret_vec_lo[i] = first_ret ? st.vec_lo[i] : ctx.make_ite(cur_cond, st.vec_lo[i], out.ret_vec_lo[i]);
                    }
                    if (ret_ty.is_v128()) {
                        std::vector<BVNodeId> lanes = unpack_arm64_v128(ctx, ret_ty, st.vec_lo[0], st.vec_hi[0]);
                        for (size_t li = 0; li < lanes.size(); ++li) {
                            out.ret_vec[li] = first_ret ? lanes[li] : ctx.make_ite(cur_cond, lanes[li], out.ret_vec[li]);
                        }
                    } else if (!ret_ty.is_void()) {
                        BVNodeId rv = ret_ty.is_float() ? fit_w(ctx, st.vec_lo[0], ret_w, false)
                                                        : fit_w(ctx, st.gprs[0], ret_w, false);
                        out.ret_val = first_ret ? rv : ctx.make_ite(cur_cond, rv, out.ret_val);
                    }
                    terminated = true;
                    break;
                }
                if (wi.is_trap) { emit_trap(ctx.make_const(1, 1)); terminated = true; break; }
                if (wi.is_branch && !wi.is_cond_branch) { route_pc(ri, level, cur_cond, wi.branch_target, st); terminated = true; break; }
                if (wi.is_cond_branch) {
                    BVNodeId taken = 0;
                    if ((w & 0xFF000010u) == 0x54000000u) {
                        taken = eval_arm64_cond(ctx, st.nzcv, static_cast<aarch64::Condition>(w & 0xFu));
                    } else if ((w & 0x7E000000u) == 0x34000000u) {
                        bool nz = ((w >> 24) & 1u) != 0;
                        taken = ctx.make_binary(nz ? BVOp::Ne : BVOp::Eq, rd_x(rd, bw, false), ctx.make_const(0, bw), 1);
                    } else {
                        bool nz = ((w >> 24) & 1u) != 0;
                        uint32_t bit = (((w >> 31) & 1u) << 5) | ((w >> 19) & 0x1Fu);
                        BVNodeId b = ctx.make_extract(rd_x(rd, 64, false), bit, bit);
                        taken = nz ? b : ctx.make_unary(BVOp::Not, b, 1);
                    }
                    route_pc(ri, level, ctx.make_binary(BVOp::And, cur_cond, taken, 1), wi.branch_target, st);
                    cur_cond = ctx.make_binary(BVOp::And, cur_cond, ctx.make_unary(BVOp::Not, taken, 1), 1);
                    continue;
                }

                // Move wide immediate (MOVN/MOVZ/MOVK)
                if ((w & 0x1F800000u) == 0x12800000u) {
                    uint32_t opc = (w >> 29) & 3u, hw = (w >> 21) & 3u, sh = hw * 16u;
                    uint64_t imm16 = (w >> 5) & 0xFFFFu;
                    if (sh >= bw) { out.supported = false; out.error_msg = "Invalid MOV wide shift"; return out; }
                    if (opc == 2u) wr_x(rd, ctx.make_const(imm16 << sh, bw), bw, false);
                    else if (opc == 0u) wr_x(rd, ctx.make_const(~(imm16 << sh), bw), bw, false);
                    else if (opc == 3u) {
                        BVNodeId kept = ctx.make_binary(BVOp::And, rd_x(rd, bw, false), ctx.make_const(~(0xFFFFULL << sh), bw), bw);
                        wr_x(rd, ctx.make_binary(BVOp::Or, kept, ctx.make_const(imm16 << sh, bw), bw), bw, false);
                    } else { out.supported = false; out.error_msg = "Invalid MOV wide opc"; return out; }
                    continue;
                }
                // Add/Sub immediate
                if ((w & 0x1F800000u) == 0x11000000u) {
                    bool is_sub = ((w >> 30) & 1u) != 0, set_f = ((w >> 29) & 1u) != 0;
                    uint64_t imm = static_cast<uint64_t>((w >> 10) & 0xFFFu) << (((w >> 22) & 1u) ? 12u : 0u);
                    BVNodeId a = rd_x(rn, bw, true), b = ctx.make_const(imm, bw);
                    BVNodeId r = ctx.make_binary(is_sub ? BVOp::Sub : BVOp::Add, a, b, bw);
                    wr_x(rd, r, bw, !set_f);
                    if (set_f) { if (is_sub) set_arm64_subs_flags(ctx, st.nzcv, a, b, r, bw); else set_arm64_adds_flags(ctx, st.nzcv, a, b, r, bw); }
                    continue;
                }
                // Logical immediate
                if ((w & 0x1F800000u) == 0x12000000u) {
                    uint32_t opc = (w >> 29) & 3u;
                    uint64_t imm = 0;
                    if (!decode_arm64_logical_imm(sf, (w >> 22) & 1u, (w >> 16) & 0x3Fu, (w >> 10) & 0x3Fu, imm)) {
                        out.supported = false; out.error_msg = "Invalid AArch64 logical imm"; return out;
                    }
                    BVNodeId r = ctx.make_binary((opc == 0 || opc == 3) ? BVOp::And : (opc == 1) ? BVOp::Or : BVOp::Xor,
                                                 rd_x(rn, bw, false), ctx.make_const(imm, bw), bw);
                    wr_x(rd, r, bw, opc != 3u);
                    if (opc == 3u) set_arm64_ands_flags(ctx, st.nzcv, r, bw);
                    continue;
                }
                // Bitfield (SBFM/UBFM)
                if ((w & 0x1F800000u) == 0x13000000u) {
                    uint32_t opc = (w >> 29) & 3u, n_bit = (w >> 22) & 1u;
                    uint32_t immr = (w >> 16) & 0x3Fu, imms = (w >> 10) & 0x3Fu;
                    if (n_bit != sf || immr >= bw || imms >= bw) {
                        out.supported = false; out.error_msg = "Invalid AArch64 BFM N/immr/imms"; return out;
                    }
                    BVNodeId src = rd_x(rn, bw, false);
                    if (opc == 2u) {
                        if (imms + 1u == immr) wr_x(rd, ctx.make_binary(BVOp::Shl, src, ctx.make_const(bw - immr, bw), bw), bw, false);
                        else if (imms == bw - 1u) wr_x(rd, ctx.make_binary(BVOp::LShr, src, ctx.make_const(immr, bw), bw), bw, false);
                        else if (imms >= immr) wr_x(rd, fit_w(ctx, ctx.make_extract(src, imms, immr), bw, false), bw, false);
                        else wr_x(rd, ctx.make_binary(BVOp::Shl, fit_w(ctx, ctx.make_extract(src, imms, 0), bw, false), ctx.make_const(bw - immr, bw), bw), bw, false);
                        continue;
                    }
                    if (opc == 0u) {
                        if (imms == bw - 1u) wr_x(rd, ctx.make_binary(BVOp::AShr, src, ctx.make_const(immr, bw), bw), bw, false);
                        else if (imms >= immr) wr_x(rd, fit_w(ctx, ctx.make_extract(src, imms, immr), bw, true), bw, false);
                        else { out.supported = false; out.error_msg = "Unsupported SBFM form"; return out; }
                        continue;
                    }
                    out.supported = false; out.error_msg = "Unsupported BFM opcode"; return out;
                }
                // EXTR (bits [30:23]=00100111, bit 21=0; N=bit22 must match sf, imms < bw)
                if ((w & 0x7FA00000u) == 0x13800000u) {
                    uint32_t n_bit = (w >> 22) & 1u, lsb = (w >> 10) & 0x3Fu;
                    if (n_bit != sf || lsb >= bw) { out.supported = false; out.error_msg = "Invalid AArch64 EXTR encoding"; return out; }
                    BVNodeId hi = rd_x(rn, bw, false), lo = rd_x(rm, bw, false);
                    wr_x(rd, lsb == 0 ? lo : ctx.make_binary(BVOp::Or, ctx.make_binary(BVOp::LShr, lo, ctx.make_const(lsb, bw), bw),
                                                             ctx.make_binary(BVOp::Shl, hi, ctx.make_const(bw - lsb, bw), bw), bw), bw, false);
                    continue;
                }
                // Add/Sub shifted register
                if ((w & 0x1F200000u) == 0x0B000000u) {
                    bool is_sub = ((w >> 30) & 1u) != 0, set_f = ((w >> 29) & 1u) != 0;
                    uint32_t stype = (w >> 22) & 3u, amt = (w >> 10) & 0x3Fu;
                    if (stype == 3u || amt >= bw) { out.supported = false; out.error_msg = "Invalid AArch64 add/sub shift"; return out; }
                    BVNodeId a = rd_x(rn, bw, false), b = apply_shift(rd_x(rm, bw, false), stype, amt, bw);
                    BVNodeId r = ctx.make_binary(is_sub ? BVOp::Sub : BVOp::Add, a, b, bw);
                    wr_x(rd, r, bw, false);
                    if (set_f) { if (is_sub) set_arm64_subs_flags(ctx, st.nzcv, a, b, r, bw); else set_arm64_adds_flags(ctx, st.nzcv, a, b, r, bw); }
                    continue;
                }
                // Add/Sub extended register
                if ((w & 0x1FE00000u) == 0x0B200000u) {
                    bool is_sub = ((w >> 30) & 1u) != 0, set_f = ((w >> 29) & 1u) != 0;
                    uint32_t opt = (w >> 13) & 7u, amt = (w >> 10) & 7u;
                    if (amt > 4u) { out.supported = false; out.error_msg = "Invalid AArch64 extended shift > 4"; return out; }
                    uint32_t ext_w = ((opt & 3u) == 0) ? 8u : ((opt & 3u) == 1) ? 16u : ((opt & 3u) == 2) ? 32u : 64u;
                    BVNodeId a = rd_x(rn, bw, true);
                    BVNodeId b = fit_w(ctx, rd_x(rm, std::min(ext_w, bw), false), bw, (opt & 4u) != 0);
                    if (amt > 0) b = ctx.make_binary(BVOp::Shl, b, ctx.make_const(amt, bw), bw);
                    BVNodeId r = ctx.make_binary(is_sub ? BVOp::Sub : BVOp::Add, a, b, bw);
                    wr_x(rd, r, bw, !set_f);
                    if (set_f) { if (is_sub) set_arm64_subs_flags(ctx, st.nzcv, a, b, r, bw); else set_arm64_adds_flags(ctx, st.nzcv, a, b, r, bw); }
                    continue;
                }
                // Logical shifted register
                if ((w & 0x1F000000u) == 0x0A000000u) {
                    uint32_t opc = (w >> 29) & 3u, stype = (w >> 22) & 3u, amt = (w >> 10) & 0x3Fu;
                    if (amt >= bw) { out.supported = false; out.error_msg = "Invalid AArch64 logical shift"; return out; }
                    BVNodeId a = rd_x(rn, bw, false), b = apply_shift(rd_x(rm, bw, false), stype, amt, bw);
                    if ((w >> 21) & 1u) b = ctx.make_unary(BVOp::Not, b, bw);
                    BVNodeId r = ctx.make_binary((opc == 0 || opc == 3) ? BVOp::And : (opc == 1) ? BVOp::Or : BVOp::Xor, a, b, bw);
                    wr_x(rd, r, bw, false);
                    if (opc == 3u) set_arm64_ands_flags(ctx, st.nzcv, r, bw);
                    continue;
                }
                // Conditional select (CSEL/CSINC/CSINV/CSNEG; S=bit29 must be 0)
                if ((w & 0x3FE00800u) == 0x1A800000u) {
                    bool op_b = ((w >> 30) & 1u) != 0, o2 = ((w >> 10) & 1u) != 0;
                    BVNodeId cbit = eval_arm64_cond(ctx, st.nzcv, static_cast<aarch64::Condition>((w >> 12) & 0xFu));
                    BVNodeId t_v = rd_x(rn, bw, false), f_v = rd_x(rm, bw, false);
                    if (op_b && o2) f_v = ctx.make_unary(BVOp::Neg, f_v, bw);
                    else if (op_b)  f_v = ctx.make_unary(BVOp::Not, f_v, bw);
                    else if (o2)    f_v = ctx.make_binary(BVOp::Add, f_v, ctx.make_const(1, bw), bw);
                    wr_x(rd, ctx.make_ite(cbit, t_v, f_v), bw, false);
                    continue;
                }
                // 2-source (UDIV/SDIV/LSLV/LSRV/ASRV/RORV; bit30=0, S=bit29=0)
                if ((w & 0x7FE00000u) == 0x1AC00000u) {
                    uint32_t op2 = (w >> 10) & 0x3Fu;
                    BVNodeId a = rd_x(rn, bw, false), b = rd_x(rm, bw, false);
                    if (op2 == 2u || op2 == 3u) {
                        BVNodeId z = ctx.make_const(0, bw), is_z = ctx.make_binary(BVOp::Eq, b, z, 1);
                        BVNodeId q = ctx.make_binary(op2 == 3u ? BVOp::SDiv : BVOp::UDiv, a, b, bw);
                        if (op2 == 3u) {
                            uint64_t smin = sf ? 0x8000000000000000ULL : 0x80000000ULL;
                            uint64_t neg1 = sf ? ~0ULL : 0xFFFFFFFFULL;
                            BVNodeId ovf = ctx.make_binary(BVOp::And, ctx.make_binary(BVOp::Eq, a, ctx.make_const(smin, bw), 1),
                                                           ctx.make_binary(BVOp::Eq, b, ctx.make_const(neg1, bw), 1), 1);
                            q = ctx.make_ite(ovf, ctx.make_const(smin, bw), q);
                        }
                        wr_x(rd, ctx.make_ite(is_z, z, q), bw, false);
                        continue;
                    }
                    if (op2 == 8u || op2 == 9u || op2 == 10u) {
                        wr_x(rd, ctx.make_binary((op2 == 8u) ? BVOp::Shl : (op2 == 9u) ? BVOp::LShr : BVOp::AShr, a, b, bw), bw, false);
                        continue;
                    }
                    if (op2 == 11u) {
                        BVNodeId cnt = ctx.make_binary(BVOp::And, b, ctx.make_const(bw - 1, bw), bw);
                        BVNodeId rot = ctx.make_binary(BVOp::Or, ctx.make_binary(BVOp::LShr, a, cnt, bw),
                            ctx.make_binary(BVOp::Shl, a, ctx.make_binary(BVOp::Sub, ctx.make_const(bw, bw), cnt, bw), bw), bw);
                        wr_x(rd, ctx.make_ite(ctx.make_binary(BVOp::Ne, cnt, ctx.make_const(0, bw), 1), rot, a), bw, false);
                        continue;
                    }
                    out.supported = false; out.error_msg = "Unsupported AArch64 2-src op"; return out;
                }
                // 1-source (CLZ/RBIT; bit30=1, S=bit29=0, bits[28:16]=11010110_00000)
                if ((w & 0x7FFF0000u) == 0x5AC00000u) {
                    uint32_t op2 = (w >> 10) & 0x3Fu;
                    if (op2 == 4u) { wr_x(rd, ctx.make_unary(BVOp::Clz, rd_x(rn, bw, false), bw), bw, false); continue; }
                    if (op2 == 0u) {
                        BVNodeId s = rd_x(rn, bw, false), rev = ctx.make_extract(s, 0, 0);
                        for (uint32_t b = 1; b < bw; ++b) rev = ctx.make_concat(rev, ctx.make_extract(s, b, b));
                        wr_x(rd, rev, bw, false);
                        continue;
                    }
                    out.supported = false; out.error_msg = "Unsupported AArch64 1-src op"; return out;
                }
                // 3-source (MADD/MSUB)
                if ((w & 0x7FE00000u) == 0x1B000000u) {
                    bool is_sub = ((w >> 15) & 1u) != 0;
                    BVNodeId prod = ctx.make_binary(BVOp::Mul, rd_x(rn, bw, false), rd_x(rm, bw, false), bw);
                    wr_x(rd, ctx.make_binary(is_sub ? BVOp::Sub : BVOp::Add, rd_x((w >> 10) & 31u, bw, false), prod, bw), bw, false);
                    continue;
                }
                // PC-relative literal pool LDR
                if ((w & 0x3B000000u) == 0x18000000u) {
                    bool is_v = ((w >> 26) & 1u) != 0;
                    uint32_t opc = (w >> 30) & 3u;
                    if (opc == 3u) { out.supported = false; out.error_msg = "Unsupported AArch64 literal PRFM/opc=3"; return out; }
                    int64_t addr_off = static_cast<int64_t>(wi.pc) + arm64_sign_extend((w >> 5) & 0x7FFFFu, 19) * 4;
                    uint32_t nb = (opc == 0u) ? 4u : (opc == 1u) ? 8u : (is_v ? 16u : 4u);
                    if (addr_off < 0 || static_cast<size_t>(addr_off) + nb > code_bytes.size()) {
                        out.supported = false; out.error_msg = "AArch64 literal pool LDR out of bounds"; return out;
                    }
                    if (!is_v) {
                        uint64_t val = 0; std::memcpy(&val, &code_bytes[static_cast<size_t>(addr_off)], nb);
                        BVNodeId v = ctx.make_const(val, nb * 8);
                        if (opc == 2u) v = ctx.make_sext(v, 32);
                        wr_x(rd, v, opc == 0u ? 32u : 64u, false);
                    } else if (nb <= 8u) {
                        uint64_t val = 0; std::memcpy(&val, &code_bytes[static_cast<size_t>(addr_off)], nb);
                        st.vec_lo[rd] = ctx.make_const(val, 64); st.vec_hi[rd] = ctx.make_const(0, 64);
                    } else {
                        uint64_t lo = 0, hi = 0;
                        std::memcpy(&lo, &code_bytes[static_cast<size_t>(addr_off)], 8);
                        std::memcpy(&hi, &code_bytes[static_cast<size_t>(addr_off) + 8], 8);
                        st.vec_lo[rd] = ctx.make_const(lo, 64); st.vec_hi[rd] = ctx.make_const(hi, 64);
                    }
                    continue;
                }
                // Load/Store Pair (STP/LDP/LDPSW)
                if ((w & 0x3A000000u) == 0x28000000u) {
                    uint32_t opc = (w >> 30) & 3u, mode = (w >> 23) & 3u, rt2 = (w >> 10) & 31u;
                    bool is_v = ((w >> 26) & 1u) != 0, is_load = ((w >> 22) & 1u) != 0;
                    if (opc == 3u || (!is_v && opc == 1u && !is_load)) {
                        out.supported = false; out.error_msg = "Unallocated AArch64 LDP/STP opc"; return out;
                    }
                    const bool is_ldpsw = (!is_v && opc == 1u && is_load);
                    uint32_t nb = is_v ? (4u << opc) : ((opc == 2u) ? 8u : 4u);
                    if (nb > 16u) { out.supported = false; out.error_msg = "Unsupported LDP/STP width"; return out; }
                    int64_t off = arm64_sign_extend((w >> 15) & 0x7Fu, 7) * static_cast<int64_t>(nb);
                    BVNodeId base = rd_x(rn, 64, true), off_n = ctx.make_const(static_cast<uint64_t>(off), 64);
                    BVNodeId ea = (mode == 1u) ? base : ctx.make_binary(BVOp::Add, base, off_n, 64);
                    BVNodeId ea2 = make_byte_addr_offset(ctx, ea, static_cast<int64_t>(nb));
                    if (is_v && nb == 16u) {
                        BVNodeId ea_hi = make_byte_addr_offset(ctx, ea, 8);
                        BVNodeId ea2_hi = make_byte_addr_offset(ctx, ea2, 8);
                        if (is_load) {
                            st.vec_lo[rd] = read_memory_bv_offset(ctx, init_mem, out.stores, ea, 0, 8);
                            st.vec_hi[rd] = read_memory_bv_offset(ctx, init_mem, out.stores, ea, 8, 8);
                            st.vec_lo[rt2] = read_memory_bv_offset(ctx, init_mem, out.stores, ea2, 0, 8);
                            st.vec_hi[rt2] = read_memory_bv_offset(ctx, init_mem, out.stores, ea2, 8, 8);
                        } else {
                            push_store_bytes_offset(ctx, out.stores, cur_cond, ea, 0, 8, st.vec_lo[rd], is_arm64_mc_callee_frame_store(ctx, ea, 8));
                            push_store_bytes_offset(ctx, out.stores, cur_cond, ea, 8, 8, st.vec_hi[rd], is_arm64_mc_callee_frame_store(ctx, ea_hi, 8));
                            push_store_bytes_offset(ctx, out.stores, cur_cond, ea2, 0, 8, st.vec_lo[rt2], is_arm64_mc_callee_frame_store(ctx, ea2, 8));
                            push_store_bytes_offset(ctx, out.stores, cur_cond, ea2, 8, 8, st.vec_hi[rt2], is_arm64_mc_callee_frame_store(ctx, ea2_hi, 8));
                        }
                    } else if (is_load) {
                        BVNodeId v1 = mem_load(ea, nb), v2 = mem_load(ea2, nb);
                        if (is_v) {
                            st.vec_lo[rd] = fit_w(ctx, v1, 64, false); st.vec_hi[rd] = ctx.make_const(0, 64);
                            st.vec_lo[rt2] = fit_w(ctx, v2, 64, false); st.vec_hi[rt2] = ctx.make_const(0, 64);
                        } else if (is_ldpsw) {
                            wr_x(rd, fit_w(ctx, v1, 64, true), 64, false);
                            wr_x(rt2, fit_w(ctx, v2, 64, true), 64, false);
                        } else { wr_x(rd, v1, nb * 8, false); wr_x(rt2, v2, nb * 8, false); }
                    } else {
                        mem_store(ea, nb, is_v ? fit_w(ctx, st.vec_lo[rd], nb * 8) : rd_x(rd, nb * 8, false));
                        mem_store(ea2, nb, is_v ? fit_w(ctx, st.vec_lo[rt2], nb * 8) : rd_x(rt2, nb * 8, false));
                    }
                    if (mode == 1u || mode == 3u) wr_x(rn, ctx.make_binary(BVOp::Add, base, off_n, 64), 64, true);
                    continue;
                }
                // Load/Store Register
                if ((w & 0x3A000000u) == 0x38000000u) {
                    uint32_t size_f = (w >> 30) & 3u, opc = (w >> 22) & 3u;
                    bool is_v = ((w >> 26) & 1u) != 0;
                    if (is_v && opc >= 2u && size_f != 0u) {
                        out.supported = false; out.error_msg = "Unallocated AArch64 SIMD LD/ST encoding"; return out;
                    }
                    if (!is_v && ((size_f == 3u && opc == 2u) || (size_f >= 2u && opc == 3u))) {
                        out.supported = false; out.error_msg = "Unsupported AArch64 PRFM/unallocated LD/ST"; return out;
                    }
                    uint32_t scale_shift = (is_v && opc >= 2u) ? 4u : size_f;
                    uint32_t nb = 1u << scale_shift;
                    bool is_load = is_v ? ((opc & 1u) != 0) : (opc != 0u);
                    bool sign_ext_load = !is_v && (opc >= 2u);
                    uint32_t dst_w = (!is_v && opc == 2u) ? 64u : (!is_v && opc == 3u) ? 32u : (size_f == 3u ? 64u : 32u);

                    BVNodeId base = rd_x(rn, 64, true), ea = 0, wb_val = 0;
                    bool wb = false;
                    if (((w >> 24) & 1u) != 0) {
                        uint64_t uoff = static_cast<uint64_t>((w >> 10) & 0xFFFu) * nb;
                        ea = uoff ? ctx.make_binary(BVOp::Add, base, ctx.make_const(uoff, 64), 64) : base;
                    } else if (((w >> 21) & 1u) == 0u) {
                        uint32_t idx_m = (w >> 10) & 3u;
                        BVNodeId off_n = ctx.make_const(static_cast<uint64_t>(arm64_sign_extend((w >> 12) & 0x1FFu, 9)), 64);
                        if (idx_m == 0u) ea = ctx.make_binary(BVOp::Add, base, off_n, 64);
                        else if (idx_m == 1u) { ea = base; wb = true; wb_val = ctx.make_binary(BVOp::Add, base, off_n, 64); }
                        else if (idx_m == 3u) { ea = ctx.make_binary(BVOp::Add, base, off_n, 64); wb = true; wb_val = ea; }
                        else { out.supported = false; out.error_msg = "Unsupported unscaled LD/ST mode"; return out; }
                    } else if (((w >> 10) & 3u) == 2u) {
                        uint32_t opt = (w >> 13) & 7u;
                        if (opt != 2u && opt != 3u && opt != 6u && opt != 7u) {
                            out.supported = false; out.error_msg = "Unallocated AArch64 reg-offset option"; return out;
                        }
                        BVNodeId idx = rd_x(rm, 64, false);
                        if (opt == 2u) idx = ctx.make_zext(fit_w(ctx, idx, 32), 32);
                        else if (opt == 6u) idx = ctx.make_sext(fit_w(ctx, idx, 32), 32);
                        if (((w >> 12) & 1u) && scale_shift > 0) idx = ctx.make_binary(BVOp::Shl, idx, ctx.make_const(scale_shift, 64), 64);
                        ea = ctx.make_binary(BVOp::Add, base, idx, 64);
                    } else { out.supported = false; out.error_msg = "Unsupported AArch64 LD/ST addressing"; return out; }

                    if (is_v && nb == 16u) {
                        BVNodeId ea_hi = make_byte_addr_offset(ctx, ea, 8);
                        if (is_load) {
                            st.vec_lo[rd] = read_memory_bv_offset(ctx, init_mem, out.stores, ea, 0, 8);
                            st.vec_hi[rd] = read_memory_bv_offset(ctx, init_mem, out.stores, ea, 8, 8);
                        } else {
                            push_store_bytes_offset(ctx, out.stores, cur_cond, ea, 0, 8, st.vec_lo[rd], is_arm64_mc_callee_frame_store(ctx, ea, 8));
                            push_store_bytes_offset(ctx, out.stores, cur_cond, ea, 8, 8, st.vec_hi[rd], is_arm64_mc_callee_frame_store(ctx, ea_hi, 8));
                        }
                    } else if (is_load) {
                        BVNodeId v = mem_load(ea, nb);
                        if (is_v) { st.vec_lo[rd] = fit_w(ctx, v, 64, false); st.vec_hi[rd] = ctx.make_const(0, 64); }
                        else      { wr_x(rd, fit_w(ctx, v, dst_w, sign_ext_load), dst_w, false); }
                    } else {
                        mem_store(ea, nb, is_v ? fit_w(ctx, st.vec_lo[rd], nb * 8) : rd_x(rd, nb * 8, false));
                    }
                    if (wb) wr_x(rn, wb_val, 64, true);
                    continue;
                }
                // Scalar FP ops (bit30=0, S=bit29=0, ftype in {0=f32, 1=f64})
                if ((w & 0x7F200000u) == 0x1E200000u) {
                    uint32_t ftype = (w >> 22) & 3u;
                    if (ftype >= 2u) { out.supported = false; out.error_msg = "Unsupported AArch64 FP ftype"; return out; }
                    uint32_t fw = (ftype == 0u) ? 32u : 64u;
                    if ((w & 0xFF20FC00u) == 0x1E202000u && (w & 7u) == 0u) {
                        BVNodeId b = ((w >> 3) & 1u) ? ctx.make_const(0, fw) : fit_w(ctx, st.vec_lo[rm], fw);
                        set_arm64_fcmp_flags(ctx, st.nzcv, fit_w(ctx, st.vec_lo[rn], fw), b);
                        continue;
                    }
                    if ((w & 0xFF200C00u) == 0x1E200800u) {
                        uint32_t fop = (w >> 12) & 0xFu;
                        BVOp bop = (fop == 0u) ? BVOp::FMul : (fop == 1u) ? BVOp::FDiv : (fop == 2u) ? BVOp::FAdd : BVOp::FSub;
                        if (fop > 3u) { out.supported = false; out.error_msg = "Unsupported FP 2-src op"; return out; }
                        st.vec_lo[rd] = fit_w(ctx, ctx.make_binary(bop, fit_w(ctx, st.vec_lo[rn], fw), fit_w(ctx, st.vec_lo[rm], fw), fw), 64, false);
                        st.vec_hi[rd] = ctx.make_const(0, 64);
                        continue;
                    }
                    if ((w & 0xFF207C00u) == 0x1E204000u) {
                        uint32_t op1 = (w >> 15) & 0x3Fu;
                        BVNodeId a = fit_w(ctx, st.vec_lo[rn], fw), r = 0;
                        if (op1 == 0u) r = a;
                        else if (op1 == 1u) r = ctx.make_unary(BVOp::FAbs, a, fw);
                        else if (op1 == 2u) r = ctx.make_unary(BVOp::FNeg, a, fw);
                        else if (op1 == 3u) r = ctx.make_unary(BVOp::FSqrt, a, fw);
                        else if (op1 == 4u && ftype == 1u) r = ctx.make_unary(BVOp::FpTrunc, a, 32);
                        else if (op1 == 5u && ftype == 0u) r = ctx.make_unary(BVOp::FpExt, a, 64);
                        else { out.supported = false; out.error_msg = "Unsupported FP 1-src op"; return out; }
                        st.vec_lo[rd] = fit_w(ctx, r, 64, false); st.vec_hi[rd] = ctx.make_const(0, 64);
                        continue;
                    }
                    if ((w & 0x7F20FC00u) == 0x1E200000u) {
                        uint32_t rmode = (w >> 19) & 3u, op3 = (w >> 16) & 7u;
                        if (rmode == 0u && op3 == 2u) { st.vec_lo[rd] = fit_w(ctx, ctx.make_unary(BVOp::SiToFp, rd_x(rn, bw, false), fw), 64, false); st.vec_hi[rd] = ctx.make_const(0, 64); continue; }
                        if (rmode == 3u && op3 == 0u) { wr_x(rd, ctx.make_unary(BVOp::FpToSi, fit_w(ctx, st.vec_lo[rn], fw), bw), bw, false); continue; }
                        if (rmode == 0u && op3 == 6u && sf == ftype) { wr_x(rd, fit_w(ctx, st.vec_lo[rn], bw), bw, false); continue; }
                        if (rmode == 0u && op3 == 7u && sf == ftype) { st.vec_lo[rd] = fit_w(ctx, rd_x(rn, bw, false), 64, false); st.vec_hi[rd] = ctx.make_const(0, 64); continue; }
                    }
                }

                // Advanced SIMD (NEON) vector instructions
                {
                    Arm64McVecCallbacks vcb{ctx, init_mem, st.vec_lo, st.vec_hi, rd_x, wr_x, &out.error_msg};
                    Arm64McVecStatus vs = try_exec_arm64_mc_vec(w, vcb);
                    if (vs == Arm64McVecStatus::Handled) continue;
                    if (vs == Arm64McVecStatus::Unsupported) { out.supported = false; return out; }
                }

                std::ostringstream oss;
                oss << "Unsupported AArch64 machine word 0x" << std::hex << w << " at offset " << std::dec << wi.pc;
                out.supported = false; out.error_msg = oss.str(); return out;
            }
            if (!out.supported) return out;
            if (!terminated && !blk.insns.empty()) route_pc(ri, level, cur_cond, blk.insns.back().pc + 4, st);
            if (!out.supported) return out;
        }
    }
    return out;
}

struct BuiltArm64McQuery {
    explicit BuiltArm64McQuery(bool raw_no_rewrite = false) : ctx(raw_no_rewrite) {}
    BVContext ctx;
    Arm64LirExecResult out_lir;
    Arm64McExecResult out_mc;
    BVNodeId trap_diff = 0, ret_diff = 0, mem_diff = 0, abi_diff = 0, core_mismatch = 0, mismatch = 0;
    std::vector<BVNodeId> mem_byte_vcs;
    EquivStatus early_status = EquivStatus::ProvenEquivalent;
    std::string early_diag;
};

BuiltArm64McQuery build_arm64_mc_query(
    const Function& mir_fn, const LirFunction& post_ra,
    const std::vector<uint8_t>& code_bytes, const EquivOptions& opts, bool raw_no_rewrite) {

    BuiltArm64McQuery q(raw_no_rewrite);
    std::vector<BVNodeId> param_vars(mir_fn.param_count(), 0);
    std::vector<std::vector<BVNodeId>> param_vec_vars(mir_fn.param_count());
    for (size_t i = 0; i < mir_fn.param_count(); ++i) {
        Type pt = mir_fn.param_type(i);
        if (pt.is_v128()) {
            uint32_t ew = type_bv_width(pt.element_type());
            if (ew == 0) { q.early_status = EquivStatus::Unsupported; q.early_diag = "Unsupported vector param element in AArch64 MC"; return q; }
            bool is_f = pt.element_type().is_float();
            param_vec_vars[i].reserve(pt.vector_lanes());
            for (uint32_t li = 0; li < pt.vector_lanes(); ++li) {
                param_vec_vars[i].push_back(q.ctx.make_var("arg" + std::to_string(i) + "_l" + std::to_string(li), ew, is_f));
            }
            continue;
        }
        uint32_t w = type_bv_width(pt);
        if (pt.is_vector() || w == 0) { q.early_status = EquivStatus::Unsupported; q.early_diag = "Unsupported param type in AArch64 MC"; return q; }
        param_vars[i] = q.ctx.make_var("arg" + std::to_string(i), w, pt.is_float());
    }
    const Type ret_ty = mir_fn.return_type();
    if (!ret_ty.is_void() && !ret_ty.is_v128() && (ret_ty.is_vector() || type_bv_width(ret_ty) == 0)) {
        q.early_status = EquivStatus::Unsupported; q.early_diag = "Unsupported return type in AArch64 MC"; return q;
    }

    InitMemEnv init_mem;
    Arm64EntryInitEnv shared_entry;
    shared_entry.ensure_init(q.ctx);

    q.out_lir = symbolically_execute_arm64_lir(
        q.ctx, mir_fn, post_ra, param_vars, param_vec_vars, init_mem, opts, &shared_entry);
    if (!q.out_lir.supported) { q.early_status = EquivStatus::Unsupported; q.early_diag = "post-RA AArch64 LIR: " + q.out_lir.error_msg; return q; }
    q.out_mc = symbolically_execute_arm64_mc(
        q.ctx, mir_fn, post_ra.calling_conv, code_bytes, param_vars, param_vec_vars, init_mem, shared_entry, opts);
    if (!q.out_mc.supported) { q.early_status = EquivStatus::Unsupported; q.early_diag = "AArch64 MC: " + q.out_mc.error_msg; return q; }

    // CompCert stack/heap separation precondition: constrain ONLY trusted source
    // (post-RA AArch64 LIR) caller-memory addresses guarded by their path condition.
    BVNodeId valid_caller_mem = q.ctx.make_const(1, 1);
    for (const auto& [pc, a] : q.out_lir.caller_mem_accesses) {
        BVNodeId impl = q.ctx.make_binary(
            BVOp::Or, q.ctx.make_unary(BVOp::Not, pc, 1), arm64_addr_outside_private_frames(q.ctx, a), 1);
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
    if (ret_ty.is_v128()) {
        for (size_t li = 0; li < q.out_lir.ret_vec.size() && li < q.out_mc.ret_vec.size(); ++li) {
            BVNodeId lne = q.ctx.make_binary(BVOp::Ne, q.out_lir.ret_vec[li], q.out_mc.ret_vec[li], 1);
            q.ret_diff = q.ctx.make_binary(BVOp::Or, q.ret_diff, q.ctx.make_binary(BVOp::And, can_cmp_ret, lne, 1), 1);
        }
    } else if (!ret_ty.is_void()) {
        q.ret_diff = q.ctx.make_binary(
            BVOp::Or, q.ret_diff,
            q.ctx.make_binary(BVOp::And, can_cmp_ret,
                              q.ctx.make_binary(BVOp::Ne, q.out_lir.ret_val, q.out_mc.ret_val, 1), 1), 1);
    }

    q.abi_diff = q.ctx.make_binary(
        BVOp::And, can_cmp_ret,
        q.ctx.make_binary(BVOp::Ne, q.out_mc.ret_gprs[31], q.ctx.make_const(kArm64McCanonicalSp, 64), 1), 1);
    const uint32_t must_restore_gprs =
        (uint32_t{1} << static_cast<uint8_t>(GPR::FP)) |
        (uint32_t{1} << static_cast<uint8_t>(GPR::LR)) |
        post_ra.calling_conv.aarch64_callee_saved_gpr_mask() |
        post_ra.reserved_gprs;
    const uint32_t must_restore_fprs = post_ra.calling_conv.aarch64_callee_saved_fpr_mask();
    for (uint8_t r = 0; r < 31; ++r) {
        if (must_restore_gprs & (uint32_t{1} << r)) {
            BVNodeId ne = q.ctx.make_binary(BVOp::Ne, q.out_mc.ret_gprs[r], shared_entry.gprs[r], 1);
            q.abi_diff = q.ctx.make_binary(BVOp::Or, q.abi_diff, q.ctx.make_binary(BVOp::And, can_cmp_ret, ne, 1), 1);
        }
    }
    for (uint8_t r = 0; r < 32; ++r) {
        if (must_restore_fprs & (uint32_t{1} << r)) {
            BVNodeId ne = q.ctx.make_binary(BVOp::Ne, q.out_mc.ret_vec_lo[r], shared_entry.vec_lo[r], 1);
            q.abi_diff = q.ctx.make_binary(BVOp::Or, q.abi_diff, q.ctx.make_binary(BVOp::And, can_cmp_ret, ne, 1), 1);
        }
    }

    q.mem_diff = q.ctx.make_const(0, 1);
    if (opts.check_memory) {
        auto addr_key = [&](BVNodeId base, uint32_t b) -> std::pair<BVNodeId, uint64_t> {
            const BVNode& n = q.ctx.nodes()[base];
            if (n.op == BVOp::Add && n.b < q.ctx.nodes().size() && q.ctx.nodes()[n.b].op == BVOp::Const) {
                return {n.a, q.ctx.nodes()[n.b].imm + b};
            }
            return {base, b};
        };
        std::vector<std::pair<BVNodeId, uint64_t>> seen_keys;
        std::vector<BVNodeId> addrs;
        for (const auto* sl : {&q.out_lir.stores, &q.out_mc.stores}) {
            for (const auto& s : *sl) {
                if (s.is_synthetic_stack_arg || s.is_local_alloca) continue;
                for (uint32_t b = 0; b < s.num_bytes; ++b) {
                    auto k = addr_key(s.addr, b);
                    if (std::find(seen_keys.begin(), seen_keys.end(), k) != seen_keys.end()) continue;
                    seen_keys.push_back(k);
                    addrs.push_back(make_byte_addr_offset(q.ctx, s.addr, static_cast<int64_t>(b)));
                }
            }
        }
        for (BVNodeId ba : addrs) {
            BVNodeId ne = q.ctx.make_binary(
                BVOp::Ne, read_byte_at(q.ctx, init_mem, q.out_lir.stores, ba),
                read_byte_at(q.ctx, init_mem, q.out_mc.stores, ba), 1);
            BVNodeId bdiff = q.ctx.make_binary(BVOp::And, no_trap, ne, 1);
            q.mem_byte_vcs.push_back(q.ctx.make_binary(BVOp::And, valid_caller_mem, bdiff, 1));
            q.mem_diff = q.ctx.make_binary(BVOp::Or, q.mem_diff, bdiff, 1);
        }
    }
    BVNodeId raw_core = q.ctx.make_binary(
        BVOp::Or, q.trap_diff, q.ctx.make_binary(BVOp::Or, q.ret_diff, q.abi_diff, 1), 1);
    q.core_mismatch = q.ctx.make_binary(BVOp::And, valid_caller_mem, raw_core, 1);
    BVNodeId raw_mismatch = q.ctx.make_binary(BVOp::Or, raw_core, q.mem_diff, 1);
    q.mismatch = q.ctx.make_binary(BVOp::And, valid_caller_mem, raw_mismatch, 1);
    return q;
}

std::string format_arm64_mc_cex(const Function& mir_fn, const BuiltArm64McQuery& q, const std::vector<uint64_t>& model) {
    std::ostringstream d;
    d << "Post-RA AArch64 LIR != Decoded AArch64 Machine Words counterexample in @" << mir_fn.name()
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

std::vector<certified_vc_detail::ExpectedVcItem> build_arm64_mc_vcs(BuiltArm64McQuery& q) {
    std::vector<certified_vc_detail::ExpectedVcItem> vcs;
    if (q.mem_byte_vcs.size() > 8) {
        vcs.push_back({"arm64_mc_core_mismatch", q.core_mismatch, true});
        for (size_t i = 0; i < q.mem_byte_vcs.size(); ++i) {
            vcs.push_back({"arm64_mc_mem_b" + std::to_string(i), q.mem_byte_vcs[i], true});
        }
    } else {
        vcs.push_back({"arm64_mc_mismatch", q.mismatch, true});
    }
    const bool l_done = q.ctx.nodes()[q.out_lir.completed].op == BVOp::Const && q.ctx.nodes()[q.out_lir.completed].imm == 1;
    const bool m_done = q.ctx.nodes()[q.out_mc.completed].op == BVOp::Const && q.ctx.nodes()[q.out_mc.completed].imm == 1;
    if (!l_done || !m_done) {
        BVNodeId both = q.ctx.make_binary(BVOp::And, q.out_lir.completed, q.out_mc.completed, 1);
        vcs.push_back({"arm64_mc_no_truncation", q.ctx.make_unary(BVOp::Not, both, 1)});
    }
    return vcs;
}

} // namespace

CertifiedMirEquivResult verify_arm64_mc_equivalence_certified(
    const Function& mir_fn, const LirFunction& post_ra,
    const std::vector<uint8_t>& code_bytes, const CertifiedMirEquivOptions& opts) {
    using namespace certified_vc_detail;
    BuiltArm64McQuery q = build_arm64_mc_query(mir_fn, post_ra, code_bytes, opts.equiv_opts, opts.raw_no_rewrite);
    if (q.early_status != EquivStatus::ProvenEquivalent) {
        CertifiedMirEquivResult out;
        out.constructed_without_rewrites = opts.raw_no_rewrite;
        out.equiv = EquivResult{q.early_status, {}, q.early_diag};
        return out;
    }
    return solve_vc_list_certified_result(
        q.ctx, build_arm64_mc_vcs(q),
        "Post-RA AArch64 LIR == AArch64 Machine Words certified query for @" + std::string(mir_fn.name()), opts,
        [&](const std::vector<uint64_t>& model) { return format_arm64_mc_cex(mir_fn, q, model); });
}

bool verify_arm64_mc_certificate(
    const Function& mir_fn, const LirFunction& post_ra,
    const std::vector<uint8_t>& code_bytes, const CertifiedMirEquivResult& cert,
    const CertifiedMirEquivOptions& opts, std::string* err_out) {
    using namespace certified_vc_detail;
    BuiltArm64McQuery q = build_arm64_mc_query(mir_fn, post_ra, code_bytes, opts.equiv_opts, opts.raw_no_rewrite);
    if (q.early_status != EquivStatus::ProvenEquivalent) {
        return fail_cert(err_out, "re-derived AArch64 MC query failed: " + q.early_diag);
    }
    return verify_vc_list_result_zero_sat(
        q.ctx, build_arm64_mc_vcs(q),
        "Post-RA AArch64 LIR == AArch64 Machine Words certified query for @" + std::string(mir_fn.name()),
        cert, opts, err_out);
}

CertifiedMirEquivResult verify_arm64_emit_certified(
    const Function& mir_fn, const LirFunction& post_ra,
    const Target& target, const CertifiedMirEquivOptions& opts) {
    aarch64::AArch64CompilationResult cr = aarch64::compile_lir_to_aarch64(post_ra, target);
    return verify_arm64_mc_equivalence_certified(mir_fn, post_ra, cr.code_buffer.bytes(), opts);
}

} // namespace brass::verify
