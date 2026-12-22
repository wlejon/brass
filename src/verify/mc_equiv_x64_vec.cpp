#include "mc_equiv_x64_vec.hpp"

#include <algorithm>
#include <vector>

namespace brass::verify {

namespace {

BVNodeId fit_w(BVContext& ctx, BVNodeId n, uint32_t w, bool sext = false) {
    const uint32_t cur = ctx.width(n);
    if (cur == w) return n;
    if (cur > w) return ctx.make_extract(n, w - 1, 0);
    return sext ? ctx.make_sext(n, w - cur) : ctx.make_zext(n, w - cur);
}

X64Vec256 read_reg_v(const X64McVecCallbacks& cb, uint8_t r, uint32_t nbytes) {
    X64Vec256 v = x64_zero_vec256(cb.ctx);
    const size_t idx = r & 15u;
    v.q[0] = cb.xmm_lo[idx];
    v.q[1] = cb.xmm_hi[idx];
    if (nbytes > 16u) {
        v.q[2] = cb.xmm_q2[idx];
        v.q[3] = cb.xmm_q3[idx];
    }
    return v;
}

std::vector<BVNodeId> unpack_v(BVContext& ctx, const X64Vec256& v, uint32_t ew, uint32_t nlanes) {
    std::vector<BVNodeId> out(nlanes);
    const uint32_t per64 = 64u / ew;
    for (uint32_t i = 0; i < nlanes; ++i) {
        const uint32_t qi = i / per64;
        const uint32_t bi = (i % per64) * ew;
        out[i] = (ew == 64u) ? fit_w(ctx, v.q[qi], 64u) : ctx.make_extract(v.q[qi], bi + ew - 1u, bi);
    }
    return out;
}

X64Vec256 pack_v(BVContext& ctx, const std::vector<BVNodeId>& lanes, uint32_t ew) {
    X64Vec256 v = x64_zero_vec256(ctx);
    const uint32_t per64 = 64u / ew;
    const uint32_t nq = std::min<uint32_t>(4u, (static_cast<uint32_t>(lanes.size()) + per64 - 1u) / per64);
    for (uint32_t qi = 0; qi < nq; ++qi) {
        const uint32_t base = qi * per64;
        const uint32_t cnt = std::min<uint32_t>(per64, static_cast<uint32_t>(lanes.size()) - base);
        BVNodeId w = fit_w(ctx, lanes[base + cnt - 1u], ew);
        for (uint32_t k = cnt - 1u; k-- > 0;) {
            w = ctx.make_concat(w, fit_w(ctx, lanes[base + k], ew));
        }
        v.q[qi] = (cnt < per64) ? ctx.make_zext(w, 64u - cnt * ew) : w;
    }
    return v;
}

BVNodeId saturate_signed(BVContext& ctx, BVNodeId x, uint32_t dst_w) {
    const uint32_t src_w = ctx.width(x);
    const int64_t lo = -(int64_t{1} << (dst_w - 1u));
    const int64_t hi = (int64_t{1} << (dst_w - 1u)) - 1;
    BVNodeId lo_s = ctx.make_const(static_cast<uint64_t>(lo), src_w);
    BVNodeId hi_s = ctx.make_const(static_cast<uint64_t>(hi), src_w);
    BVNodeId lo_d = ctx.make_const(static_cast<uint64_t>(lo), dst_w);
    BVNodeId hi_d = ctx.make_const(static_cast<uint64_t>(hi), dst_w);
    return ctx.make_ite(ctx.make_binary(BVOp::Sgt, x, hi_s, 1), hi_d,
                        ctx.make_ite(ctx.make_binary(BVOp::Slt, x, lo_s, 1), lo_d,
                                     ctx.make_extract(x, dst_w - 1u, 0)));
}

BVNodeId apply_round_lane(BVContext& ctx, InitMemEnv& init_mem, uint8_t imm, BVNodeId x, uint32_t ew) {
    const uint8_t mode = imm & 3u;
    if (mode == 3u) {
        return init_mem.eval_uninterpreted_call(ctx, ew == 64u ? "trunc" : "truncf", {x},
                                                ew == 64u ? Type::f64() : Type::f32());
    }
    const BVOp rop = (mode == 1u) ? BVOp::FFloor : (mode == 2u) ? BVOp::FCeil : BVOp::FNearbyInt;
    return ctx.make_unary(rop, x, ew);
}

bool fp_cmp_pred_to_cond(BVContext& ctx, bool is_vex, uint8_t pred, BVNodeId a, BVNodeId b, BVNodeId& cond) {
    const uint8_t p = is_vex ? static_cast<uint8_t>(pred & 0x1Fu) : static_cast<uint8_t>(pred & 7u);
    switch (p) {
        case 0x00: cond = ctx.make_binary(BVOp::FEq, a, b, 1); return true;
        case 0x04: cond = ctx.make_binary(BVOp::FNe, a, b, 1); return true;
        case 0x01:
        case 0x11: cond = ctx.make_binary(BVOp::FLt, a, b, 1); return true;
        case 0x02:
        case 0x12: cond = ctx.make_binary(BVOp::FLe, a, b, 1); return true;
        case 0x05: cond = ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::FLt, a, b, 1), 1); return true; // NLT_US
        case 0x06: cond = ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::FLe, a, b, 1), 1); return true; // NLE_US
        case 0x0E:
        case 0x1E: cond = ctx.make_binary(BVOp::FGt, a, b, 1); return true;
        case 0x0D:
        case 0x1D: cond = ctx.make_binary(BVOp::FGe, a, b, 1); return true;
        default:   return false;
    }
}

X64McVecStatus unsup(X64McVecCallbacks& cb, const std::string& msg) {
    if (cb.error_msg) *cb.error_msg = msg;
    return X64McVecStatus::Unsupported;
}

BVNodeId parity8(BVContext& ctx, BVNodeId v) {
    BVNodeId p = ctx.make_extract(v, 0, 0);
    for (uint32_t b = 1; b < 8; ++b) p = ctx.make_binary(BVOp::Xor, p, ctx.make_extract(v, b, b), 1);
    return ctx.make_unary(BVOp::Not, p, 1);
}

} // namespace

BVNodeId x64_mc_eval_cc(BVContext& ctx, const X64McFlags& fl, uint8_t cc) {
    switch (cc & 0xFu) {
        case 0x0: return fl.of;
        case 0x1: return ctx.make_unary(BVOp::Not, fl.of, 1);
        case 0x2: return fl.cf;
        case 0x3: return ctx.make_unary(BVOp::Not, fl.cf, 1);
        case 0x4: return fl.zf;
        case 0x5: return ctx.make_unary(BVOp::Not, fl.zf, 1);
        case 0x6: return ctx.make_binary(BVOp::Or, fl.cf, fl.zf, 1);
        case 0x7: return ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::Or, fl.cf, fl.zf, 1), 1);
        case 0x8: return fl.sf;
        case 0x9: return ctx.make_unary(BVOp::Not, fl.sf, 1);
        case 0xA: return fl.pf;
        case 0xB: return ctx.make_unary(BVOp::Not, fl.pf, 1);
        case 0xC: return ctx.make_binary(BVOp::Xor, fl.sf, fl.of, 1);
        case 0xD: return ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::Xor, fl.sf, fl.of, 1), 1);
        case 0xE: return ctx.make_binary(BVOp::Or, fl.zf, ctx.make_binary(BVOp::Xor, fl.sf, fl.of, 1), 1);
        case 0xF: return ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::Or, fl.zf, ctx.make_binary(BVOp::Xor, fl.sf, fl.of, 1), 1), 1);
        default:  return ctx.make_const(0, 1);
    }
}

void x64_mc_set_add_f(BVContext& ctx, X64McFlags& fl, BVNodeId a, BVNodeId b, BVNodeId r, uint32_t w, bool keep_cf) {
    fl.zf = ctx.make_binary(BVOp::Eq, r, ctx.make_const(0, w), 1);
    fl.sf = ctx.make_extract(r, w - 1, w - 1);
    if (!keep_cf) fl.cf = ctx.make_binary(BVOp::Ult, r, a, 1);
    BVNodeId ma = ctx.make_extract(a, w - 1, w - 1), mb = ctx.make_extract(b, w - 1, w - 1), mr = ctx.make_extract(r, w - 1, w - 1);
    fl.of = ctx.make_binary(BVOp::And, ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::Xor, ma, mb, 1), 1),
                            ctx.make_binary(BVOp::Xor, ma, mr, 1), 1);
    fl.pf = parity8(ctx, r);
}

void x64_mc_set_sub_f(BVContext& ctx, X64McFlags& fl, BVNodeId a, BVNodeId b, BVNodeId r, uint32_t w, bool keep_cf) {
    fl.zf = ctx.make_binary(BVOp::Eq, r, ctx.make_const(0, w), 1);
    fl.sf = ctx.make_extract(r, w - 1, w - 1);
    if (!keep_cf) fl.cf = ctx.make_binary(BVOp::Ult, a, b, 1);
    BVNodeId ma = ctx.make_extract(a, w - 1, w - 1), mb = ctx.make_extract(b, w - 1, w - 1), mr = ctx.make_extract(r, w - 1, w - 1);
    fl.of = ctx.make_binary(BVOp::And, ctx.make_binary(BVOp::Xor, ma, mb, 1),
                            ctx.make_binary(BVOp::Xor, ma, mr, 1), 1);
    fl.pf = parity8(ctx, r);
}

void x64_mc_set_logic_f(BVContext& ctx, X64McFlags& fl, BVNodeId r, uint32_t w) {
    fl.zf = ctx.make_binary(BVOp::Eq, r, ctx.make_const(0, w), 1);
    fl.sf = ctx.make_extract(r, w - 1, w - 1);
    fl.cf = ctx.make_const(0, 1);
    fl.of = ctx.make_const(0, 1);
    fl.pf = parity8(ctx, r);
}

X64McVecStatus try_exec_x64_mc_vec(const DecodedX64Insn& ins, X64McVecCallbacks& cb) {
    BVContext& ctx = cb.ctx;
    if (!ins.is_vex && ins.esc == 0) return X64McVecStatus::NotHandled;

    // Normalize prefix/map across VEX and legacy 0F/0F38/0F3A encodings:
    // map: 1 = 0F, 2 = 0F38, 3 = 0F3A; pp: 0 = NP, 1 = 66, 2 = F3, 3 = F2.
    const bool is_vex = ins.is_vex;
    uint8_t map = is_vex ? ins.vex_map : ins.esc;
    uint8_t pp = 0;
    if (is_vex) {
        pp = ins.vex_pp;
    } else {
        if (ins.has_f2) pp = 3;
        else if (ins.has_f3) pp = 2;
        else if (ins.has_66) pp = 1;
    }
    const uint8_t op = ins.op;
    const uint32_t vbytes = (is_vex && ins.vex_l) ? 32u : 16u;
    const uint32_t nq = vbytes / 8u;
    const uint8_t src1_reg = is_vex ? ins.vex_vvvv : ins.reg;

    // Strict #UD guard helpers for VEX fields that hardware requires to be 0.
    auto bad_vex_vvvv = [&]() { return is_vex && ins.vex_vvvv != 0u; };
    auto bad_vex_l1 = [&]() { return is_vex && ins.vex_l != 0u; };

    // ------------------------------------------------------------------
    // VZEROUPPER (L=0) / VZEROALL (L=1)
    // ------------------------------------------------------------------
    if (is_vex && map == 1 && pp == 0 && op == 0x77) {
        if (bad_vex_vvvv()) return unsup(cb, "VZEROUPPER/VZEROALL with non-zero VEX.vvvv (#UD)");
        BVNodeId z = ctx.make_const(0, 64);
        for (size_t i = 0; i < 16; ++i) {
            if (ins.vex_l) { cb.xmm_lo[i] = z; cb.xmm_hi[i] = z; }
            cb.xmm_q2[i] = z;
            cb.xmm_q3[i] = z;
        }
        return X64McVecStatus::Handled;
    }

    // ------------------------------------------------------------------
    // Legacy & VEX scalar FP ops (pp = F3(2) / F2(3), map = 1)
    // ------------------------------------------------------------------
    if (map == 1 && (pp == 2 || pp == 3)) {
        const uint32_t fw = (pp == 2) ? 32u : 64u;
        auto write_scalar_fp = [&](uint8_t dst_r, uint8_t vsrc_r, BVNodeId low_v, uint32_t w_out) {
            size_t d = dst_r & 15u, v = vsrc_r & 15u;
            if (is_vex) {
                cb.xmm_hi[d] = cb.xmm_hi[v];
                cb.xmm_lo[d] = (w_out == 64u) ? low_v : ctx.make_concat(ctx.make_extract(cb.xmm_lo[v], 63, w_out), low_v);
                cb.xmm_q2[d] = ctx.make_const(0, 64);
                cb.xmm_q3[d] = ctx.make_const(0, 64);
            } else {
                cb.write_reg_scalar(dst_r, low_v, w_out, false);
            }
        };
        if (op == 0x10) {
            if (bad_vex_l1() || (!ins.modrm.is_reg && bad_vex_vvvv())) return unsup(cb, "Invalid VEX L/vvvv on VMOVSS/SD (#UD)");
            BVNodeId rhs = cb.read_rm_scalar(ins, fw);
            if (ins.modrm.is_reg) write_scalar_fp(ins.reg, src1_reg, rhs, fw);
            else {
                cb.write_reg_scalar(ins.reg, rhs, fw, true);
                if (is_vex) { cb.xmm_q2[ins.reg & 15u] = ctx.make_const(0, 64); cb.xmm_q3[ins.reg & 15u] = ctx.make_const(0, 64); }
            }
            return X64McVecStatus::Handled;
        }
        if (op == 0x11) {
            if (bad_vex_l1() || (!ins.modrm.is_reg && bad_vex_vvvv())) return unsup(cb, "Invalid VEX L/vvvv on VMOVSS/SD store (#UD)");
            BVNodeId src = fit_w(ctx, cb.xmm_lo[ins.reg & 15u], fw);
            if (ins.modrm.is_reg) write_scalar_fp(ins.modrm.rm_reg, is_vex ? ins.vex_vvvv : ins.modrm.rm_reg, src, fw);
            else cb.write_rm_scalar(ins, src, fw);
            return X64McVecStatus::Handled;
        }
        if (op == 0x51) {
            if (bad_vex_l1()) return unsup(cb, "VSQRTSS/SD with VEX.L=1 (#UD)");
            BVNodeId rhs = cb.read_rm_scalar(ins, fw);
            write_scalar_fp(ins.reg, src1_reg, ctx.make_unary(BVOp::FSqrt, rhs, fw), fw);
            return X64McVecStatus::Handled;
        }
        if (op == 0x58 || op == 0x5C || op == 0x59 || op == 0x5E || op == 0x5D || op == 0x5F) {
            if (bad_vex_l1()) return unsup(cb, "Scalar VEX FP binop with VEX.L=1 (#UD)");
            BVOp fop = (op == 0x58) ? BVOp::FAdd : (op == 0x5C) ? BVOp::FSub
                     : (op == 0x59) ? BVOp::FMul : (op == 0x5E) ? BVOp::FDiv
                     : (op == 0x5D) ? BVOp::FMin : BVOp::FMax;
            BVNodeId lhs = fit_w(ctx, cb.xmm_lo[src1_reg & 15u], fw);
            BVNodeId rhs = cb.read_rm_scalar(ins, fw);
            write_scalar_fp(ins.reg, src1_reg, ctx.make_binary(fop, lhs, rhs, fw), fw);
            return X64McVecStatus::Handled;
        }
        if (op == 0x2A) {
            if (bad_vex_l1()) return unsup(cb, "VCVTSI2SS/SD with VEX.L=1 (#UD)");
            uint32_t sw = ins.rex_w ? 64u : 32u;
            BVNodeId res = ctx.make_unary(BVOp::SiToFp, cb.read_rm_gpr(ins, sw), fw);
            write_scalar_fp(ins.reg, src1_reg, res, fw);
            return X64McVecStatus::Handled;
        }
        if (op == 0x2C) {
            if (bad_vex_l1() || bad_vex_vvvv()) return unsup(cb, "VCVTTSS/SD2SI with VEX.L=1 or vvvv!=0 (#UD)");
            uint32_t dw = ins.rex_w ? 64u : 32u;
            cb.write_gpr(ins, ins.reg, ctx.make_unary(BVOp::FpToSi, cb.read_rm_scalar(ins, fw), dw), dw);
            return X64McVecStatus::Handled;
        }
        if (op == 0x5A) {
            if (bad_vex_l1()) return unsup(cb, "VCVTSS2SD/SD2SS with VEX.L=1 (#UD)");
            uint32_t dw = (pp == 2) ? 64u : 32u;
            BVNodeId res = ctx.make_unary((pp == 2) ? BVOp::FpExt : BVOp::FpTrunc, cb.read_rm_scalar(ins, fw), dw);
            write_scalar_fp(ins.reg, src1_reg, res, dw);
            return X64McVecStatus::Handled;
        }
        if (pp == 3 && op == 0x12) { // (V)MOVDDUP (m64 for 128-bit, m256 for 256-bit)
            if (bad_vex_vvvv()) return unsup(cb, "VMOVDDUP with non-zero VEX.vvvv (#UD)");
            X64Vec256 src = cb.read_rm_vec(ins, (vbytes == 16u && !ins.modrm.is_reg) ? 8u : vbytes);
            X64Vec256 res = x64_zero_vec256(ctx);
            res.q[0] = src.q[0]; res.q[1] = src.q[0];
            if (vbytes == 32u) { res.q[2] = src.q[2]; res.q[3] = src.q[2]; }
            cb.write_reg_vec(ins.reg, res, vbytes, is_vex);
            return X64McVecStatus::Handled;
        }
        if (pp == 2 && op == 0x7E) { // (V)MOVQ xmm, xmm/m64
            if (bad_vex_l1() || bad_vex_vvvv()) return unsup(cb, "VMOVQ with VEX.L=1 or vvvv!=0 (#UD)");
            cb.write_reg_scalar(ins.reg, cb.read_rm_scalar(ins, 64u), 64u, true);
            if (is_vex) { cb.xmm_q2[ins.reg & 15u] = ctx.make_const(0, 64); cb.xmm_q3[ins.reg & 15u] = ctx.make_const(0, 64); }
            return X64McVecStatus::Handled;
        }
        if (pp == 2 && op == 0x5B) { // (V)CVTTPS2DQ
            if (bad_vex_vvvv()) return unsup(cb, "VCVTTPS2DQ with non-zero VEX.vvvv (#UD)");
            const uint32_t lanes = vbytes / 4u;
            auto a = unpack_v(ctx, cb.read_rm_vec(ins, vbytes), 32u, lanes);
            std::vector<BVNodeId> r(lanes);
            for (uint32_t i = 0; i < lanes; ++i) r[i] = ctx.make_unary(BVOp::FpToSi, a[i], 32u);
            cb.write_reg_vec(ins.reg, pack_v(ctx, r, 32u), vbytes, is_vex);
            return X64McVecStatus::Handled;
        }
        if (pp == 2 && op == 0xE6) { // (V)CVTDQ2PD (m64 for 128-bit, m128 for 256-bit)
            if (bad_vex_vvvv()) return unsup(cb, "VCVTDQ2PD with non-zero VEX.vvvv (#UD)");
            const uint32_t lanes = (is_vex && ins.vex_l) ? 4u : 2u;
            auto a = unpack_v(ctx, cb.read_rm_vec(ins, lanes * 4u), 32u, lanes);
            std::vector<BVNodeId> r(lanes);
            for (uint32_t i = 0; i < lanes; ++i) r[i] = ctx.make_unary(BVOp::SiToFp, a[i], 64u);
            cb.write_reg_vec(ins.reg, pack_v(ctx, r, 64u), vbytes, is_vex);
            return X64McVecStatus::Handled;
        }
        if (pp == 3 && op == 0x70) { // (V)PSHUFLW
            if (bad_vex_vvvv()) return unsup(cb, "VPSHUFLW with non-zero VEX.vvvv (#UD)");
            const uint8_t imm = static_cast<uint8_t>(ins.imm & 0xFFu);
            const uint32_t lanes = vbytes / 2u;
            auto a = unpack_v(ctx, cb.read_rm_vec(ins, vbytes), 16u, lanes);
            auto r = a;
            for (uint32_t half = 0; half < lanes; half += 8u) {
                for (uint32_t k = 0; k < 4u; ++k) r[half + k] = a[half + ((imm >> (k * 2u)) & 3u)];
            }
            cb.write_reg_vec(ins.reg, pack_v(ctx, r, 16u), vbytes, is_vex);
            return X64McVecStatus::Handled;
        }
        return is_vex ? unsup(cb, "Unsupported VEX F2/F3 opcode in x64 MC") : X64McVecStatus::NotHandled;
    }

    // ------------------------------------------------------------------
    // Map 1 (0F): VUCOMISS/VUCOMISD (VEX only; legacy handled in mc_equiv_x64)
    // ------------------------------------------------------------------
    if (is_vex && map == 1 && (pp == 0 || pp == 1) && op == 0x2E) {
        if (bad_vex_l1() || bad_vex_vvvv()) return unsup(cb, "VUCOMISS/SD with VEX.L=1 or vvvv!=0 (#UD)");
        const uint32_t fw = (pp == 1) ? 64u : 32u;
        cb.set_ucomi_flags(ins, fit_w(ctx, cb.xmm_lo[ins.reg & 15u], fw), cb.read_rm_scalar(ins, fw), fw);
        return X64McVecStatus::Handled;
    }

    // ------------------------------------------------------------------
    // Map 1 (0F): Moves (MOVAPS/MOVUPS/VMOVAPS/VMOVUPS/MOVD/MOVQ/MOVDDUP)
    // ------------------------------------------------------------------
    if (map == 1 && (pp == 0 || pp == 1) && (op == 0x10 || op == 0x11 || op == 0x28 || op == 0x29)) {
        if (bad_vex_vvvv()) return unsup(cb, "VMOVAPS/UPS with non-zero VEX.vvvv (#UD)");
        const bool is_load = (op == 0x10 || op == 0x28);
        if (is_load) {
            cb.write_reg_vec(ins.reg, cb.read_rm_vec(ins, vbytes), vbytes, is_vex);
        } else {
            cb.write_rm_vec(ins, read_reg_v(cb, ins.reg, vbytes), vbytes, is_vex);
        }
        return X64McVecStatus::Handled;
    }
    if (map == 1 && pp == 1 && op == 0x6E) { // (V)MOVD/(V)MOVQ xmm, r/m
        if (bad_vex_l1() || bad_vex_vvvv()) return unsup(cb, "VMOVD/Q with VEX.L=1 or vvvv!=0 (#UD)");
        uint32_t w = ins.rex_w ? 64u : 32u;
        cb.write_reg_scalar(ins.reg, cb.read_rm_gpr(ins, w), w, true);
        if (is_vex) { cb.xmm_q2[ins.reg & 15u] = ctx.make_const(0, 64); cb.xmm_q3[ins.reg & 15u] = ctx.make_const(0, 64); }
        return X64McVecStatus::Handled;
    }
    if (map == 1 && pp == 1 && op == 0x7E) { // (V)MOVD/(V)MOVQ r/m, xmm
        if (bad_vex_l1() || bad_vex_vvvv()) return unsup(cb, "VMOVD/Q store with VEX.L=1 or vvvv!=0 (#UD)");
        uint32_t w = ins.rex_w ? 64u : 32u;
        cb.write_rm_gpr(ins, fit_w(ctx, cb.xmm_lo[ins.reg & 15u], w), w);
        return X64McVecStatus::Handled;
    }
    if (map == 1 && pp == 1 && op == 0xD6) { // (V)MOVQ m64/xmm, xmm
        if (bad_vex_l1() || bad_vex_vvvv()) return unsup(cb, "VMOVQ m64 with VEX.L=1 or vvvv!=0 (#UD)");
        if (ins.modrm.is_reg) {
            cb.write_reg_scalar(ins.modrm.rm_reg, cb.xmm_lo[ins.reg & 15u], 64u, true);
            if (is_vex) { cb.xmm_q2[ins.modrm.rm_reg & 15u] = ctx.make_const(0, 64); cb.xmm_q3[ins.modrm.rm_reg & 15u] = ctx.make_const(0, 64); }
        } else {
            cb.write_rm_scalar(ins, cb.xmm_lo[ins.reg & 15u], 64u);
        }
        return X64McVecStatus::Handled;
    }

    // ------------------------------------------------------------------
    // Map 1 (0F): Bitwise (AND/OR/XOR/ANDN for PS/PD/P)
    // ------------------------------------------------------------------
    if (map == 1 &&
        (((pp == 0 || pp == 1) && (op == 0x54 || op == 0x56 || op == 0x57)) ||
         (pp == 1 && (op == 0xDB || op == 0xDF || op == 0xEB || op == 0xEF)))) {
        const bool is_xor = (op == 0x57 || op == 0xEF);
        const bool is_andn = (op == 0xDF);
        const bool is_and = (op == 0x54 || op == 0xDB);
        if (is_xor && ins.modrm.is_reg && (src1_reg & 15u) == (ins.modrm.rm_reg & 15u)) {
            cb.write_reg_vec(ins.reg, x64_zero_vec256(ctx), vbytes, is_vex);
            return X64McVecStatus::Handled;
        }
        X64Vec256 a = read_reg_v(cb, src1_reg, vbytes);
        X64Vec256 b = cb.read_rm_vec(ins, vbytes);
        X64Vec256 r = x64_zero_vec256(ctx);
        for (uint32_t qi = 0; qi < nq; ++qi) {
            if (is_andn) r.q[qi] = ctx.make_binary(BVOp::And, ctx.make_unary(BVOp::Not, a.q[qi], 64), b.q[qi], 64);
            else if (is_and) r.q[qi] = ctx.make_binary(BVOp::And, a.q[qi], b.q[qi], 64);
            else if (is_xor) r.q[qi] = ctx.make_binary(BVOp::Xor, a.q[qi], b.q[qi], 64);
            else r.q[qi] = ctx.make_binary(BVOp::Or, a.q[qi], b.q[qi], 64);
        }
        cb.write_reg_vec(ins.reg, r, vbytes, is_vex);
        return X64McVecStatus::Handled;
    }

    // ------------------------------------------------------------------
    // Map 1 (0F): Packed FP arithmetic (ADD/SUB/MUL/DIV/MIN/MAX/SQRT PS/PD)
    // ------------------------------------------------------------------
    if (map == 1 && (pp == 0 || pp == 1) &&
        (op == 0x51 || op == 0x58 || op == 0x59 || op == 0x5C || op == 0x5D || op == 0x5E || op == 0x5F)) {
        const uint32_t ew = (pp == 1) ? 64u : 32u;
        const uint32_t lanes = (vbytes * 8u) / ew;
        if (op == 0x51) {
            if (bad_vex_vvvv()) return unsup(cb, "VSQRTPS/PD with non-zero VEX.vvvv (#UD)");
            auto a = unpack_v(ctx, cb.read_rm_vec(ins, vbytes), ew, lanes);
            std::vector<BVNodeId> r(lanes);
            for (uint32_t i = 0; i < lanes; ++i) r[i] = ctx.make_unary(BVOp::FSqrt, a[i], ew);
            cb.write_reg_vec(ins.reg, pack_v(ctx, r, ew), vbytes, is_vex);
            return X64McVecStatus::Handled;
        }
        BVOp fop = (op == 0x58) ? BVOp::FAdd : (op == 0x5C) ? BVOp::FSub
                 : (op == 0x59) ? BVOp::FMul : (op == 0x5E) ? BVOp::FDiv
                 : (op == 0x5D) ? BVOp::FMin : BVOp::FMax;
        auto a = unpack_v(ctx, read_reg_v(cb, src1_reg, vbytes), ew, lanes);
        auto b = unpack_v(ctx, cb.read_rm_vec(ins, vbytes), ew, lanes);
        std::vector<BVNodeId> r(lanes);
        for (uint32_t i = 0; i < lanes; ++i) r[i] = ctx.make_binary(fop, a[i], b[i], ew);
        cb.write_reg_vec(ins.reg, pack_v(ctx, r, ew), vbytes, is_vex);
        return X64McVecStatus::Handled;
    }

    // ------------------------------------------------------------------
    // Map 1 (0F): Packed integer binary arithmetic & compares (pp = 66)
    // ------------------------------------------------------------------
    if (map == 1 && pp == 1) {
        auto run_int_bin = [&](uint32_t ew, auto fn) -> X64McVecStatus {
            const uint32_t lanes = (vbytes * 8u) / ew;
            auto a = unpack_v(ctx, read_reg_v(cb, src1_reg, vbytes), ew, lanes);
            auto b = unpack_v(ctx, cb.read_rm_vec(ins, vbytes), ew, lanes);
            std::vector<BVNodeId> r(lanes);
            for (uint32_t i = 0; i < lanes; ++i) r[i] = fn(a[i], b[i], ew);
            cb.write_reg_vec(ins.reg, pack_v(ctx, r, ew), vbytes, is_vex);
            return X64McVecStatus::Handled;
        };
        if (op == 0xFC) return run_int_bin(8u,  [&](BVNodeId a, BVNodeId b, uint32_t w) { return ctx.make_binary(BVOp::Add, a, b, w); });
        if (op == 0xF8) return run_int_bin(8u,  [&](BVNodeId a, BVNodeId b, uint32_t w) { return ctx.make_binary(BVOp::Sub, a, b, w); });
        if (op == 0xFD) return run_int_bin(16u, [&](BVNodeId a, BVNodeId b, uint32_t w) { return ctx.make_binary(BVOp::Add, a, b, w); });
        if (op == 0xF9) return run_int_bin(16u, [&](BVNodeId a, BVNodeId b, uint32_t w) { return ctx.make_binary(BVOp::Sub, a, b, w); });
        if (op == 0xD5) return run_int_bin(16u, [&](BVNodeId a, BVNodeId b, uint32_t w) { return ctx.make_binary(BVOp::Mul, a, b, w); });
        if (op == 0xEA) return run_int_bin(16u, [&](BVNodeId a, BVNodeId b, uint32_t w) { return ctx.make_ite(ctx.make_binary(BVOp::Slt, a, b, 1), a, b); });
        if (op == 0xEE) return run_int_bin(16u, [&](BVNodeId a, BVNodeId b, uint32_t w) { return ctx.make_ite(ctx.make_binary(BVOp::Sgt, a, b, 1), a, b); });
        if (op == 0xFE) return run_int_bin(32u, [&](BVNodeId a, BVNodeId b, uint32_t w) { return ctx.make_binary(BVOp::Add, a, b, w); });
        if (op == 0xFA) return run_int_bin(32u, [&](BVNodeId a, BVNodeId b, uint32_t w) { return ctx.make_binary(BVOp::Sub, a, b, w); });
        if (op == 0xD4) return run_int_bin(64u, [&](BVNodeId a, BVNodeId b, uint32_t w) { return ctx.make_binary(BVOp::Add, a, b, w); });
        if (op == 0xFB) return run_int_bin(64u, [&](BVNodeId a, BVNodeId b, uint32_t w) { return ctx.make_binary(BVOp::Sub, a, b, w); });
        if (op == 0x74) return run_int_bin(8u,  [&](BVNodeId a, BVNodeId b, uint32_t w) { return ctx.make_sext(ctx.make_binary(BVOp::Eq, a, b, 1), w - 1u); });
        if (op == 0x75) return run_int_bin(16u, [&](BVNodeId a, BVNodeId b, uint32_t w) { return ctx.make_sext(ctx.make_binary(BVOp::Eq, a, b, 1), w - 1u); });
        if (op == 0x76) return run_int_bin(32u, [&](BVNodeId a, BVNodeId b, uint32_t w) { return ctx.make_sext(ctx.make_binary(BVOp::Eq, a, b, 1), w - 1u); });
        if (op == 0x64) return run_int_bin(8u,  [&](BVNodeId a, BVNodeId b, uint32_t w) { return ctx.make_sext(ctx.make_binary(BVOp::Sgt, a, b, 1), w - 1u); });
        if (op == 0x65) return run_int_bin(16u, [&](BVNodeId a, BVNodeId b, uint32_t w) { return ctx.make_sext(ctx.make_binary(BVOp::Sgt, a, b, 1), w - 1u); });
        if (op == 0x66) return run_int_bin(32u, [&](BVNodeId a, BVNodeId b, uint32_t w) { return ctx.make_sext(ctx.make_binary(BVOp::Sgt, a, b, 1), w - 1u); });

        // Immediate packed shifts: 0x71 (16b), 0x72 (32b), 0x73 (64b); ext in ModRM.reg.
        if ((op == 0x71 || op == 0x72 || op == 0x73) && ins.modrm.is_reg) {
            const uint32_t ew = (op == 0x71) ? 16u : (op == 0x72) ? 32u : 64u;
            const uint8_t sub = ins.reg & 7u;
            if (sub != 2 && sub != 4 && sub != 6) return unsup(cb, "Unsupported packed shift subop in x64 MC");
            if (op == 0x73 && sub == 4) return unsup(cb, "PSRAQ does not exist in x64");
            const uint8_t dst_r = is_vex ? ins.vex_vvvv : ins.modrm.rm_reg;
            const uint32_t lanes = (vbytes * 8u) / ew;
            const uint32_t sh = static_cast<uint32_t>(ins.imm & 0xFFu);
            auto a = unpack_v(ctx, read_reg_v(cb, ins.modrm.rm_reg, vbytes), ew, lanes);
            std::vector<BVNodeId> r(lanes);
            for (uint32_t i = 0; i < lanes; ++i) {
                if (sh >= ew) {
                    r[i] = (sub == 4) ? ctx.make_binary(BVOp::AShr, a[i], ctx.make_const(ew - 1u, ew), ew)
                                      : ctx.make_const(0, ew);
                } else {
                    BVOp sop = (sub == 6) ? BVOp::Shl : (sub == 2) ? BVOp::LShr : BVOp::AShr;
                    r[i] = ctx.make_binary(sop, a[i], ctx.make_const(sh, ew), ew);
                }
            }
            cb.write_reg_vec(dst_r, pack_v(ctx, r, ew), vbytes, is_vex);
            return X64McVecStatus::Handled;
        }
        // PUNPCKLBW
        if (op == 0x60) {
            const uint32_t nlanes = vbytes;
            auto a = unpack_v(ctx, read_reg_v(cb, src1_reg, vbytes), 8u, nlanes);
            auto b = unpack_v(ctx, cb.read_rm_vec(ins, vbytes), 8u, nlanes);
            std::vector<BVNodeId> r(nlanes);
            for (uint32_t h = 0; h < nlanes; h += 16u) {
                for (uint32_t k = 0; k < 8u; ++k) {
                    r[h + 2u * k] = a[h + k];
                    r[h + 2u * k + 1u] = b[h + k];
                }
            }
            cb.write_reg_vec(ins.reg, pack_v(ctx, r, 8u), vbytes, is_vex);
            return X64McVecStatus::Handled;
        }
        // PSHUFD
        if (op == 0x70) {
            if (bad_vex_vvvv()) return unsup(cb, "VPSHUFD with non-zero VEX.vvvv (#UD)");
            const uint8_t imm = static_cast<uint8_t>(ins.imm & 0xFFu);
            const uint32_t lanes = vbytes / 4u;
            auto a = unpack_v(ctx, cb.read_rm_vec(ins, vbytes), 32u, lanes);
            std::vector<BVNodeId> r(lanes);
            for (uint32_t h = 0; h < lanes; h += 4u) {
                for (uint32_t k = 0; k < 4u; ++k) r[h + k] = a[h + ((imm >> (k * 2u)) & 3u)];
            }
            cb.write_reg_vec(ins.reg, pack_v(ctx, r, 32u), vbytes, is_vex);
            return X64McVecStatus::Handled;
        }
        // PACKSSDW (0x6B) / PACKSSWB (0x63)
        if (op == 0x6B || op == 0x63) {
            const uint32_t sw = (op == 0x6B) ? 32u : 16u;
            const uint32_t dw = sw / 2u;
            const uint32_t slanes = (vbytes * 8u) / sw;
            const uint32_t dlanes = (vbytes * 8u) / dw;
            auto a = unpack_v(ctx, read_reg_v(cb, src1_reg, vbytes), sw, slanes);
            auto b = unpack_v(ctx, cb.read_rm_vec(ins, vbytes), sw, slanes);
            std::vector<BVNodeId> r(dlanes);
            const uint32_t shalf = 128u / sw;
            const uint32_t dhalf = 128u / dw;
            for (uint32_t lane128 = 0; lane128 < vbytes / 16u; ++lane128) {
                for (uint32_t k = 0; k < shalf; ++k) {
                    r[lane128 * dhalf + k] = saturate_signed(ctx, a[lane128 * shalf + k], dw);
                    r[lane128 * dhalf + shalf + k] = saturate_signed(ctx, b[lane128 * shalf + k], dw);
                }
            }
            cb.write_reg_vec(ins.reg, pack_v(ctx, r, dw), vbytes, is_vex);
            return X64McVecStatus::Handled;
        }
        // PINSRW (0xC4) / PEXTRW (0xC5)
        if (op == 0xC4) {
            if (bad_vex_l1()) return unsup(cb, "VPINSRW with VEX.L=1 (#UD)");
            auto a = unpack_v(ctx, read_reg_v(cb, src1_reg, 16u), 16u, 8u);
            a[static_cast<uint32_t>(ins.imm) & 7u] = ins.modrm.is_reg
                ? fit_w(ctx, cb.read_rm_gpr(ins, 32u), 16u) : cb.read_rm_gpr(ins, 16u);
            cb.write_reg_vec(ins.reg, pack_v(ctx, a, 16u), 16u, is_vex);
            return X64McVecStatus::Handled;
        }
        if (op == 0xC5 && ins.modrm.is_reg) {
            if (bad_vex_l1() || bad_vex_vvvv()) return unsup(cb, "VPEXTRW with VEX.L=1 or vvvv!=0 (#UD)");
            auto a = unpack_v(ctx, read_reg_v(cb, ins.modrm.rm_reg, 16u), 16u, 8u);
            cb.write_gpr(ins, ins.reg, ctx.make_zext(a[static_cast<uint32_t>(ins.imm) & 7u], 16u), 32u);
            return X64McVecStatus::Handled;
        }
        // PMOVMSKB (0xD7)
        if (op == 0xD7 && ins.modrm.is_reg) {
            if (bad_vex_vvvv()) return unsup(cb, "VPMOVMSKB with non-zero VEX.vvvv (#UD)");
            auto a = unpack_v(ctx, read_reg_v(cb, ins.modrm.rm_reg, vbytes), 8u, vbytes);
            BVNodeId m = ctx.make_extract(a[vbytes - 1u], 7u, 7u);
            for (uint32_t i = vbytes - 1u; i-- > 0;) m = ctx.make_concat(m, ctx.make_extract(a[i], 7u, 7u));
            cb.write_gpr(ins, ins.reg, fit_w(ctx, m, 32u), 32u);
            return X64McVecStatus::Handled;
        }
        // (V)CVTTPD2DQ (0xE6)
        if (op == 0xE6) {
            if (bad_vex_vvvv()) return unsup(cb, "VCVTTPD2DQ with non-zero VEX.vvvv (#UD)");
            const uint32_t lanes = vbytes / 8u;
            auto a = unpack_v(ctx, cb.read_rm_vec(ins, vbytes), 64u, lanes);
            std::vector<BVNodeId> r(4u, ctx.make_const(0, 32));
            for (uint32_t i = 0; i < lanes; ++i) r[i] = ctx.make_unary(BVOp::FpToSi, a[i], 32u);
            cb.write_reg_vec(ins.reg, pack_v(ctx, r, 32u), 16u, is_vex);
            return X64McVecStatus::Handled;
        }
        // (V)CVTPD2PS (0x5A)
        if (op == 0x5A) {
            if (bad_vex_vvvv()) return unsup(cb, "VCVTPD2PS with non-zero VEX.vvvv (#UD)");
            const uint32_t lanes = vbytes / 8u;
            auto a = unpack_v(ctx, cb.read_rm_vec(ins, vbytes), 64u, lanes);
            std::vector<BVNodeId> r(4u, ctx.make_const(0, 32));
            for (uint32_t i = 0; i < lanes; ++i) r[i] = ctx.make_unary(BVOp::FpTrunc, a[i], 32u);
            cb.write_reg_vec(ins.reg, pack_v(ctx, r, 32u), 16u, is_vex);
            return X64McVecStatus::Handled;
        }
    }

    // ------------------------------------------------------------------
    // Map 1 (0F): SHUFPS/SHUFPD (0xC6), CMPPS/CMPPD (0xC2), MOVMSKPS/PD (0x50),
    //             CVTDQ2PS (NP 0x5B), CVTPS2PD (NP 0x5A)
    // ------------------------------------------------------------------
    if (map == 1 && (pp == 0 || pp == 1) && op == 0xC6) {
        const uint8_t imm = static_cast<uint8_t>(ins.imm & 0xFFu);
        if (pp == 0) { // SHUFPS / VSHUFPS
            const uint32_t lanes = vbytes / 4u;
            auto a = unpack_v(ctx, read_reg_v(cb, src1_reg, vbytes), 32u, lanes);
            auto b = unpack_v(ctx, cb.read_rm_vec(ins, vbytes), 32u, lanes);
            std::vector<BVNodeId> r(lanes);
            for (uint32_t h = 0; h < lanes; h += 4u) {
                r[h + 0u] = a[h + ((imm >> 0u) & 3u)];
                r[h + 1u] = a[h + ((imm >> 2u) & 3u)];
                r[h + 2u] = b[h + ((imm >> 4u) & 3u)];
                r[h + 3u] = b[h + ((imm >> 6u) & 3u)];
            }
            cb.write_reg_vec(ins.reg, pack_v(ctx, r, 32u), vbytes, is_vex);
            return X64McVecStatus::Handled;
        } else { // SHUFPD / VSHUFPD
            const uint32_t lanes = vbytes / 8u;
            auto a = unpack_v(ctx, read_reg_v(cb, src1_reg, vbytes), 64u, lanes);
            auto b = unpack_v(ctx, cb.read_rm_vec(ins, vbytes), 64u, lanes);
            std::vector<BVNodeId> r(lanes);
            for (uint32_t h = 0; h < lanes; h += 2u) {
                uint32_t sh = h;
                r[h + 0u] = a[h + ((imm >> sh) & 1u)];
                r[h + 1u] = b[h + ((imm >> (sh + 1u)) & 1u)];
            }
            cb.write_reg_vec(ins.reg, pack_v(ctx, r, 64u), vbytes, is_vex);
            return X64McVecStatus::Handled;
        }
    }
    if (map == 1 && (pp == 0 || pp == 1) && op == 0xC2) { // (V)CMPPS / (V)CMPPD
        const uint32_t ew = (pp == 1) ? 64u : 32u;
        const uint32_t lanes = (vbytes * 8u) / ew;
        const uint8_t pred = static_cast<uint8_t>(ins.imm & 0xFFu);
        auto a = unpack_v(ctx, read_reg_v(cb, src1_reg, vbytes), ew, lanes);
        auto b = unpack_v(ctx, cb.read_rm_vec(ins, vbytes), ew, lanes);
        std::vector<BVNodeId> r(lanes);
        for (uint32_t i = 0; i < lanes; ++i) {
            BVNodeId cond = 0;
            if (!fp_cmp_pred_to_cond(ctx, is_vex, pred, a[i], b[i], cond)) {
                return unsup(cb, "Unsupported (V)CMPPS/(V)CMPPD predicate in x64 MC");
            }
            r[i] = ctx.make_sext(cond, ew - 1u);
        }
        cb.write_reg_vec(ins.reg, pack_v(ctx, r, ew), vbytes, is_vex);
        return X64McVecStatus::Handled;
    }
    if (map == 1 && (pp == 0 || pp == 1) && op == 0x50 && ins.modrm.is_reg) { // (V)MOVMSKPS/PD
        if (bad_vex_vvvv()) return unsup(cb, "VMOVMSKPS/PD with non-zero VEX.vvvv (#UD)");
        const uint32_t ew = (pp == 1) ? 64u : 32u;
        const uint32_t lanes = (vbytes * 8u) / ew;
        auto a = unpack_v(ctx, read_reg_v(cb, ins.modrm.rm_reg, vbytes), ew, lanes);
        BVNodeId m = ctx.make_extract(a[lanes - 1u], ew - 1u, ew - 1u);
        for (uint32_t i = lanes - 1u; i-- > 0;) m = ctx.make_concat(m, ctx.make_extract(a[i], ew - 1u, ew - 1u));
        cb.write_gpr(ins, ins.reg, fit_w(ctx, m, 32u), 32u);
        return X64McVecStatus::Handled;
    }
    if (map == 1 && pp == 0 && op == 0x5B) { // (V)CVTDQ2PS
        if (bad_vex_vvvv()) return unsup(cb, "VCVTDQ2PS with non-zero VEX.vvvv (#UD)");
        const uint32_t lanes = vbytes / 4u;
        auto a = unpack_v(ctx, cb.read_rm_vec(ins, vbytes), 32u, lanes);
        std::vector<BVNodeId> r(lanes);
        for (uint32_t i = 0; i < lanes; ++i) r[i] = ctx.make_unary(BVOp::SiToFp, a[i], 32u);
        cb.write_reg_vec(ins.reg, pack_v(ctx, r, 32u), vbytes, is_vex);
        return X64McVecStatus::Handled;
    }
    if (map == 1 && pp == 0 && op == 0x5A) { // (V)CVTPS2PD (m64 for 128-bit, m128 for 256-bit)
        if (bad_vex_vvvv()) return unsup(cb, "VCVTPS2PD with non-zero VEX.vvvv (#UD)");
        const uint32_t lanes = (is_vex && ins.vex_l) ? 4u : 2u;
        auto a = unpack_v(ctx, cb.read_rm_vec(ins, lanes * 4u), 32u, lanes);
        std::vector<BVNodeId> r(lanes);
        for (uint32_t i = 0; i < lanes; ++i) r[i] = ctx.make_unary(BVOp::FpExt, a[i], 64u);
        cb.write_reg_vec(ins.reg, pack_v(ctx, r, 64u), vbytes, is_vex);
        return X64McVecStatus::Handled;
    }

    // ------------------------------------------------------------------
    // Map 2 (0F38): SSE4.1 / AVX2 / FMA3 (pp = 66)
    // ------------------------------------------------------------------
    if (map == 2 && pp == 1) {
        if (op == 0x38 || op == 0x3C || op == 0x39 || op == 0x3D || op == 0x40 || op == 0x29 || op == 0x37) {
            const uint32_t ew = (op == 0x38 || op == 0x3C) ? 8u : (op == 0x29 || op == 0x37) ? 64u : 32u;
            const uint32_t lanes = (vbytes * 8u) / ew;
            auto a = unpack_v(ctx, read_reg_v(cb, src1_reg, vbytes), ew, lanes);
            auto b = unpack_v(ctx, cb.read_rm_vec(ins, vbytes), ew, lanes);
            std::vector<BVNodeId> r(lanes);
            for (uint32_t i = 0; i < lanes; ++i) {
                if (op == 0x40) r[i] = ctx.make_binary(BVOp::Mul, a[i], b[i], ew);
                else if (op == 0x38 || op == 0x39) r[i] = ctx.make_ite(ctx.make_binary(BVOp::Slt, a[i], b[i], 1), a[i], b[i]);
                else if (op == 0x3C || op == 0x3D) r[i] = ctx.make_ite(ctx.make_binary(BVOp::Sgt, a[i], b[i], 1), a[i], b[i]);
                else if (op == 0x29) r[i] = ctx.make_sext(ctx.make_binary(BVOp::Eq, a[i], b[i], 1), ew - 1u);
                else r[i] = ctx.make_sext(ctx.make_binary(BVOp::Sgt, a[i], b[i], 1), ew - 1u);
            }
            cb.write_reg_vec(ins.reg, pack_v(ctx, r, ew), vbytes, is_vex);
            return X64McVecStatus::Handled;
        }
        // Broadcasts: VBROADCASTSS (0x18), VBROADCASTSD (0x19), VPBROADCASTD (0x58), VPBROADCASTQ (0x59)
        if (is_vex && (op == 0x18 || op == 0x19 || op == 0x58 || op == 0x59)) {
            if (bad_vex_vvvv() || ins.rex_w != 0u || (op == 0x19 && ins.vex_l == 0u)) {
                return unsup(cb, "Invalid VEX fields on VBROADCAST/VPBROADCAST (#UD)");
            }
            const uint32_t ew = (op == 0x19 || op == 0x59) ? 64u : 32u;
            const uint32_t lanes = (vbytes * 8u) / ew;
            BVNodeId lane0 = cb.read_rm_scalar(ins, ew);
            cb.write_reg_vec(ins.reg, pack_v(ctx, std::vector<BVNodeId>(lanes, lane0), ew), vbytes, true);
            return X64McVecStatus::Handled;
        }
        // Variable shifts: VPSLLVD/Q (0x47), VPSRLVD/Q (0x45), VPSRAVD (0x46)
        if (is_vex && (op == 0x45 || op == 0x46 || op == 0x47)) {
            if (op == 0x46 && ins.rex_w != 0u) return unsup(cb, "VPSRAVD with VEX.W=1 (#UD)");
            const uint32_t ew = (op != 0x46 && ins.rex_w) ? 64u : 32u;
            const uint32_t lanes = (vbytes * 8u) / ew;
            auto a = unpack_v(ctx, read_reg_v(cb, src1_reg, vbytes), ew, lanes);
            auto b = unpack_v(ctx, cb.read_rm_vec(ins, vbytes), ew, lanes);
            std::vector<BVNodeId> r(lanes);
            BVOp sop = (op == 0x47) ? BVOp::Shl : (op == 0x45) ? BVOp::LShr : BVOp::AShr;
            for (uint32_t i = 0; i < lanes; ++i) {
                BVNodeId oob = ctx.make_binary(BVOp::Uge, b[i], ctx.make_const(ew, ew), 1);
                BVNodeId fallback = (op == 0x46)
                    ? ctx.make_binary(BVOp::AShr, a[i], ctx.make_const(ew - 1u, ew), ew)
                    : ctx.make_const(0, ew);
                r[i] = ctx.make_ite(oob, fallback, ctx.make_binary(sop, a[i], b[i], ew));
            }
            cb.write_reg_vec(ins.reg, pack_v(ctx, r, ew), vbytes, true);
            return X64McVecStatus::Handled;
        }
        // Sign/zero extensions: VPMOVSXBD (0x21), VPMOVSXWD (0x23), VPMOVSXDQ (0x25),
        //                       VPMOVZXBD (0x31), VPMOVZXWD (0x33)
        if (op == 0x21 || op == 0x23 || op == 0x25 || op == 0x31 || op == 0x33) {
            if (bad_vex_vvvv()) return unsup(cb, "VPMOVSX/ZX with non-zero VEX.vvvv (#UD)");
            const bool sx = (op < 0x30);
            const uint32_t sw = (op == 0x21 || op == 0x31) ? 8u : (op == 0x23 || op == 0x33) ? 16u : 32u;
            const uint32_t dw = (op == 0x25) ? 64u : 32u;
            const uint32_t lanes = (vbytes * 8u) / dw;
            const uint32_t src_bytes = (lanes * sw) / 8u;
            auto a = unpack_v(ctx, cb.read_rm_vec(ins, src_bytes), sw, lanes);
            std::vector<BVNodeId> r(lanes);
            for (uint32_t i = 0; i < lanes; ++i) r[i] = sx ? ctx.make_sext(a[i], dw - sw) : ctx.make_zext(a[i], dw - sw);
            cb.write_reg_vec(ins.reg, pack_v(ctx, r, dw), vbytes, is_vex);
            return X64McVecStatus::Handled;
        }
        // FMA3 packed & scalar: VFMADD213PS/PD (0xA8), VFMADD231PS/PD (0xB8),
        //                       VFMADD213SS/SD (0xA9), VFMADD231SS/SD (0xB9)
        if (is_vex && (op == 0xA8 || op == 0xB8 || op == 0xA9 || op == 0xB9)) {
            const uint32_t ew = ins.rex_w ? 64u : 32u;
            const bool is_213 = (op == 0xA8 || op == 0xA9);
            const bool is_scalar = (op == 0xA9 || op == 0xB9);
            const char* fn_name = (ew == 64u) ? "fma" : "fmaf";
            const Type et = (ew == 64u) ? Type::f64() : Type::f32();
            if (is_scalar) {
                if (bad_vex_l1()) return unsup(cb, "Scalar VFMADD with VEX.L=1 (#UD)");
                BVNodeId s1 = fit_w(ctx, cb.xmm_lo[ins.reg & 15u], ew);
                BVNodeId s2 = fit_w(ctx, cb.xmm_lo[ins.vex_vvvv & 15u], ew);
                BVNodeId s3 = cb.read_rm_scalar(ins, ew);
                BVNodeId fa = is_213 ? s1 : s2;
                BVNodeId fb = is_213 ? s2 : s3;
                BVNodeId fc = is_213 ? s3 : s1;
                BVNodeId res = cb.init_mem.eval_uninterpreted_call(ctx, fn_name, {fa, fb, fc}, et);
                size_t d = ins.reg & 15u;
                cb.xmm_lo[d] = (ew == 64u) ? res : ctx.make_concat(ctx.make_extract(cb.xmm_lo[d], 63, 32), res);
                cb.xmm_q2[d] = ctx.make_const(0, 64);
                cb.xmm_q3[d] = ctx.make_const(0, 64);
                return X64McVecStatus::Handled;
            }
            const uint32_t lanes = (vbytes * 8u) / ew;
            auto v1 = unpack_v(ctx, read_reg_v(cb, ins.reg, vbytes), ew, lanes);
            auto v2 = unpack_v(ctx, read_reg_v(cb, ins.vex_vvvv, vbytes), ew, lanes);
            auto v3 = unpack_v(ctx, cb.read_rm_vec(ins, vbytes), ew, lanes);
            std::vector<BVNodeId> r(lanes);
            for (uint32_t i = 0; i < lanes; ++i) {
                BVNodeId fa = is_213 ? v1[i] : v2[i];
                BVNodeId fb = is_213 ? v2[i] : v3[i];
                BVNodeId fc = is_213 ? v3[i] : v1[i];
                r[i] = cb.init_mem.eval_uninterpreted_call(ctx, fn_name, {fa, fb, fc}, et);
            }
            cb.write_reg_vec(ins.reg, pack_v(ctx, r, ew), vbytes, true);
            return X64McVecStatus::Handled;
        }
    }

    // ------------------------------------------------------------------
    // Map 3 (0F3A): SSE4.1 / AVX / AVX2 (pp = 66, always has imm8)
    // ------------------------------------------------------------------
    if (map == 3 && pp == 1) {
        const uint8_t imm = static_cast<uint8_t>(ins.imm & 0xFFu);
        // (V)ROUNDPS (0x08) / (V)ROUNDPD (0x09)
        if (op == 0x08 || op == 0x09) {
            if (bad_vex_vvvv()) return unsup(cb, "VROUNDPS/PD with non-zero VEX.vvvv (#UD)");
            if (imm & 4u) return unsup(cb, "(V)ROUNDPS/PD dynamic MXCSR rounding unsupported");
            const uint32_t ew = (op == 0x09) ? 64u : 32u;
            const uint32_t lanes = (vbytes * 8u) / ew;
            auto a = unpack_v(ctx, cb.read_rm_vec(ins, vbytes), ew, lanes);
            std::vector<BVNodeId> r(lanes);
            for (uint32_t i = 0; i < lanes; ++i) r[i] = apply_round_lane(ctx, cb.init_mem, imm, a[i], ew);
            cb.write_reg_vec(ins.reg, pack_v(ctx, r, ew), vbytes, is_vex);
            return X64McVecStatus::Handled;
        }
        // (V)ROUNDSS (0x0A) / (V)ROUNDSD (0x0B)
        if (op == 0x0A || op == 0x0B) {
            if (bad_vex_l1()) return unsup(cb, "VROUNDSS/SD with VEX.L=1 (#UD)");
            if (imm & 4u) return unsup(cb, "(V)ROUNDSS/SD dynamic MXCSR rounding unsupported");
            const uint32_t fw = (op == 0x0B) ? 64u : 32u;
            BVNodeId res = apply_round_lane(ctx, cb.init_mem, imm, cb.read_rm_scalar(ins, fw), fw);
            size_t d = ins.reg & 15u, v = src1_reg & 15u;
            cb.xmm_hi[d] = cb.xmm_hi[v];
            cb.xmm_lo[d] = (fw == 64u) ? res : ctx.make_concat(ctx.make_extract(cb.xmm_lo[v], 63, 32), res);
            if (is_vex) { cb.xmm_q2[d] = ctx.make_const(0, 64); cb.xmm_q3[d] = ctx.make_const(0, 64); }
            return X64McVecStatus::Handled;
        }
        // VINSERTF128 (0x18) / VEXTRACTF128 (0x19)
        if (is_vex && op == 0x18) {
            if (ins.vex_l == 0u || ins.rex_w != 0u) return unsup(cb, "VINSERTF128 requires VEX.L=1, W=0 (#UD)");
            X64Vec256 base = read_reg_v(cb, ins.vex_vvvv, 32u);
            X64Vec256 ins128 = cb.read_rm_vec(ins, 16u);
            if ((imm & 1u) == 0u) { base.q[0] = ins128.q[0]; base.q[1] = ins128.q[1]; }
            else                  { base.q[2] = ins128.q[0]; base.q[3] = ins128.q[1]; }
            cb.write_reg_vec(ins.reg, base, 32u, true);
            return X64McVecStatus::Handled;
        }
        if (is_vex && op == 0x19) {
            if (ins.vex_l == 0u || ins.rex_w != 0u || bad_vex_vvvv()) {
                return unsup(cb, "VEXTRACTF128 requires VEX.L=1, W=0, vvvv=0 (#UD)");
            }
            X64Vec256 src = read_reg_v(cb, ins.reg, 32u);
            X64Vec256 out128 = x64_zero_vec256(ctx);
            if ((imm & 1u) == 0u) { out128.q[0] = src.q[0]; out128.q[1] = src.q[1]; }
            else                  { out128.q[0] = src.q[2]; out128.q[1] = src.q[3]; }
            cb.write_rm_vec(ins, out128, 16u, true);
            return X64McVecStatus::Handled;
        }
        // (V)PINSRB (0x20), (V)PINSRD/Q (0x22), (V)INSERTPS (0x21)
        if (op == 0x20) {
            if (bad_vex_l1()) return unsup(cb, "VPINSRB with VEX.L=1 (#UD)");
            auto a = unpack_v(ctx, read_reg_v(cb, src1_reg, 16u), 8u, 16u);
            // Intel SDM: register form reads r32 low 8 bits (no high-byte reg restriction), mem form reads m8.
            a[imm & 15u] = ins.modrm.is_reg ? fit_w(ctx, cb.read_rm_gpr(ins, 32u), 8u) : cb.read_rm_gpr(ins, 8u);
            cb.write_reg_vec(ins.reg, pack_v(ctx, a, 8u), 16u, is_vex);
            return X64McVecStatus::Handled;
        }
        if (op == 0x22) {
            if (bad_vex_l1()) return unsup(cb, "VPINSRD/Q with VEX.L=1 (#UD)");
            const uint32_t ew = ins.rex_w ? 64u : 32u;
            const uint32_t lanes = 128u / ew;
            auto a = unpack_v(ctx, read_reg_v(cb, src1_reg, 16u), ew, lanes);
            a[imm & (lanes - 1u)] = cb.read_rm_gpr(ins, ew);
            cb.write_reg_vec(ins.reg, pack_v(ctx, a, ew), 16u, is_vex);
            return X64McVecStatus::Handled;
        }
        if (op == 0x21) {
            if (bad_vex_l1()) return unsup(cb, "VINSERTPS with VEX.L=1 (#UD)");
            auto dst_l = unpack_v(ctx, read_reg_v(cb, src1_reg, 16u), 32u, 4u);
            BVNodeId val = ins.modrm.is_reg
                ? unpack_v(ctx, read_reg_v(cb, ins.modrm.rm_reg, 16u), 32u, 4u)[(imm >> 6u) & 3u]
                : cb.read_rm_scalar(ins, 32u);
            dst_l[(imm >> 4u) & 3u] = val;
            for (uint32_t i = 0; i < 4u; ++i) if (imm & (1u << i)) dst_l[i] = ctx.make_const(0, 32);
            cb.write_reg_vec(ins.reg, pack_v(ctx, dst_l, 32u), 16u, is_vex);
            return X64McVecStatus::Handled;
        }
        // (V)PEXTRB (0x14), (V)PEXTRD/Q (0x16), (V)EXTRACTPS (0x17)
        if (op == 0x14) {
            if (bad_vex_l1() || bad_vex_vvvv()) return unsup(cb, "VPEXTRB with VEX.L=1 or vvvv!=0 (#UD)");
            auto a = unpack_v(ctx, read_reg_v(cb, ins.reg, 16u), 8u, 16u);
            if (ins.modrm.is_reg) cb.write_gpr(ins, ins.modrm.rm_reg, ctx.make_zext(a[imm & 15u], 24u), 32u);
            else cb.write_rm_gpr(ins, a[imm & 15u], 8u);
            return X64McVecStatus::Handled;
        }
        if (op == 0x16 || op == 0x17) {
            if (bad_vex_l1() || bad_vex_vvvv()) return unsup(cb, "VPEXTRD/Q/EXTRACTPS with VEX.L=1 or vvvv!=0 (#UD)");
            const uint32_t ew = (op == 0x16 && ins.rex_w) ? 64u : 32u;
            const uint32_t lanes = 128u / ew;
            auto a = unpack_v(ctx, read_reg_v(cb, ins.reg, 16u), ew, lanes);
            cb.write_rm_gpr(ins, a[imm & (lanes - 1u)], ew);
            return X64McVecStatus::Handled;
        }
        // VBLENDVPS (0x4A), VBLENDVPD (0x4B), VPBLENDVB (0x4C)
        if (is_vex && (op == 0x4A || op == 0x4B || op == 0x4C)) {
            if (ins.rex_w != 0u) return unsup(cb, "VBLENDV*/VPBLENDVB with VEX.W=1 (#UD)");
            const uint32_t ew = (op == 0x4B) ? 64u : (op == 0x4A) ? 32u : 8u;
            const uint32_t lanes = (vbytes * 8u) / ew;
            const uint8_t mask_reg = (imm >> 4u) & 0xFu;
            auto a = unpack_v(ctx, read_reg_v(cb, ins.vex_vvvv, vbytes), ew, lanes);
            auto b = unpack_v(ctx, cb.read_rm_vec(ins, vbytes), ew, lanes);
            auto m = unpack_v(ctx, read_reg_v(cb, mask_reg, vbytes), ew, lanes);
            std::vector<BVNodeId> r(lanes);
            for (uint32_t i = 0; i < lanes; ++i) {
                r[i] = ctx.make_ite(ctx.make_extract(m[i], ew - 1u, ew - 1u), b[i], a[i]);
            }
            cb.write_reg_vec(ins.reg, pack_v(ctx, r, ew), vbytes, true);
            return X64McVecStatus::Handled;
        }
    }

    return is_vex ? unsup(cb, "Unsupported VEX opcode in x64 MC") : X64McVecStatus::NotHandled;
}

} // namespace brass::verify
