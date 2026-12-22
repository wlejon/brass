#include "x64_lir_sym_exec_vec.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace brass::verify {

using codegen::LirInst;
using codegen::LirOpcode;
using codegen::LirOperand;

namespace {

BVNodeId coerce_bv(BVContext& ctx, BVNodeId n, uint32_t w, bool sext = false) {
    const uint32_t cur = ctx.width(n);
    if (cur == w) return n;
    if (cur > w) return ctx.make_extract(n, w - 1, 0);
    return sext ? ctx.make_sext(n, w - cur) : ctx.make_zext(n, w - cur);
}

bool same_vec_reg(const LirOperand& a, const LirOperand& b) noexcept {
    if (a.is_vreg() && b.is_vreg()) return a.vreg_val == b.vreg_val;
    if (a.is_preg() && b.is_preg()) return a.preg_val == b.preg_val;
    return false;
}

std::vector<BVNodeId> unpack_lanes_raw(BVContext& ctx, const X64Vec256& v, uint32_t ew, uint32_t nlanes) {
    std::vector<BVNodeId> out(nlanes);
    const uint32_t per64 = 64u / ew;
    for (uint32_t i = 0; i < nlanes; ++i) {
        const uint32_t qi = i / per64;
        const uint32_t bi = (i % per64) * ew;
        out[i] = (ew == 64) ? coerce_bv(ctx, v.q[qi], 64) : ctx.make_extract(v.q[qi], bi + ew - 1, bi);
    }
    return out;
}

X64Vec256 pack_lanes_raw(BVContext& ctx, const std::vector<BVNodeId>& lanes, uint32_t ew) {
    X64Vec256 v = x64_zero_vec256(ctx);
    const uint32_t per64 = 64u / ew;
    const uint32_t nq = std::min<uint32_t>(4u, (static_cast<uint32_t>(lanes.size()) + per64 - 1u) / per64);
    for (uint32_t qi = 0; qi < nq; ++qi) {
        const uint32_t base = qi * per64;
        const uint32_t cnt = std::min<uint32_t>(per64, static_cast<uint32_t>(lanes.size()) - base);
        BVNodeId w = coerce_bv(ctx, lanes[base + cnt - 1], ew);
        for (uint32_t k = cnt - 1; k-- > 0;) {
            w = ctx.make_concat(w, coerce_bv(ctx, lanes[base + k], ew));
        }
        v.q[qi] = (cnt < per64) ? ctx.make_zext(w, 64u - cnt * ew) : w;
    }
    return v;
}

BVNodeId saturate_signed(BVContext& ctx, BVNodeId x, uint32_t dst_w) {
    const uint32_t src_w = ctx.width(x);
    const int64_t lo = -(int64_t{1} << (dst_w - 1));
    const int64_t hi = (int64_t{1} << (dst_w - 1)) - 1;
    BVNodeId lo_s = ctx.make_const(static_cast<uint64_t>(lo), src_w);
    BVNodeId hi_s = ctx.make_const(static_cast<uint64_t>(hi), src_w);
    BVNodeId lo_d = ctx.make_const(static_cast<uint64_t>(lo), dst_w);
    BVNodeId hi_d = ctx.make_const(static_cast<uint64_t>(hi), dst_w);
    BVNodeId clamped = ctx.make_ite(ctx.make_binary(BVOp::Sgt, x, hi_s, 1), hi_d,
                                    ctx.make_ite(ctx.make_binary(BVOp::Slt, x, lo_s, 1), lo_d,
                                                 ctx.make_extract(x, dst_w - 1, 0)));
    return clamped;
}

bool fail_vec(X64VecExecCallbacks& cb, const std::string& msg) {
    if (cb.supported) *cb.supported = false;
    if (cb.error_msg) *cb.error_msg = msg;
    return true;
}

} // namespace

X64Vec256 x64_zero_vec256(BVContext& ctx) {
    BVNodeId z = ctx.make_const(0, 64);
    return {{z, z, z, z}};
}

X64Vec256 x64_pack_vec_lanes(BVContext& ctx, Type t, const std::vector<BVNodeId>& lanes) {
    const uint32_t ew = type_bv_width(t.element_type());
    return pack_lanes_raw(ctx, lanes, ew);
}

std::vector<BVNodeId> x64_unpack_vec_lanes(BVContext& ctx, Type t, const X64Vec256& v) {
    const uint32_t ew = type_bv_width(t.element_type());
    return unpack_lanes_raw(ctx, v, ew, t.vector_lanes());
}

bool symbolically_execute_x64_vec_inst(const LirInst& inst, X64VecExecCallbacks& cb) {
    BVContext& ctx = cb.ctx;
    const LirOpcode op = inst.opcode;

    // Width rule matching emit_vec_lanes.cpp: VEX.256 iff any def or use has size == 32.
    auto any_op_32 = [&]() -> bool {
        for (const auto& d : inst.defs) if (d.size == 32) return true;
        for (const auto& u : inst.uses) if (u.size == 32) return true;
        return false;
    };
    auto vex_lanes_bytes = [&]() -> uint32_t { return any_op_32() ? 32u : 16u; };

    auto read_bin_pair = [&](uint32_t sz, X64Vec256& a, X64Vec256& b) {
        if (inst.uses.size() >= 2) {
            a = cb.read_vec(inst.uses[0], sz);
            b = cb.read_vec(inst.uses[1], sz);
        } else {
            a = cb.read_vec(inst.defs[0], sz);
            b = cb.read_vec(inst.uses[0], sz);
        }
    };

    switch (op) {
        // emit_vec.cpp always encodes Movaps/Movups as 128-bit (vmovaps128/movaps).
        case LirOpcode::Movaps:
        case LirOpcode::Movups: {
            cb.write_vec(inst.defs[0], cb.read_vec(inst.uses[0], 16u), 16u, cb.vex_mode);
            return true;
        }
        // emit_vec.cpp always encodes Vmovaps/Vmovups as 256-bit VEX.256.
        case LirOpcode::Vmovaps:
        case LirOpcode::Vmovups: {
            cb.write_vec(inst.defs[0], cb.read_vec(inst.uses[0], 32u), 32u, true);
            return true;
        }
        case LirOpcode::Movddup: {
            BVNodeId lo = cb.read_scalar(inst.uses.back(), 64);
            X64Vec256 res = x64_zero_vec256(ctx);
            res.q[0] = lo;
            res.q[1] = lo;
            cb.write_vec(inst.defs[0], res, 16u, cb.vex_mode);
            return true;
        }

        // Bitwise: legacy SSE (128-bit) and emit_vec.cpp AVX2 VEX.256 (always 256-bit)
        case LirOpcode::Pand:
        case LirOpcode::Por:
        case LirOpcode::Pxor:
        case LirOpcode::Xorps:
        case LirOpcode::Xorpd:
        case LirOpcode::Vpand:
        case LirOpcode::Vpor:
        case LirOpcode::Vpxor:
        case LirOpcode::Vandps:
        case LirOpcode::Vorps:
        case LirOpcode::Vxorps:
        case LirOpcode::Vandpd:
        case LirOpcode::Vorpd:
        case LirOpcode::Vxorpd: {
            const bool is_vex = (op == LirOpcode::Vpand || op == LirOpcode::Vpor || op == LirOpcode::Vpxor ||
                                 op == LirOpcode::Vandps || op == LirOpcode::Vorps || op == LirOpcode::Vxorps ||
                                 op == LirOpcode::Vandpd || op == LirOpcode::Vorpd || op == LirOpcode::Vxorpd);
            const uint32_t sz = is_vex ? 32u : 16u;
            const bool is_xor = (op == LirOpcode::Pxor || op == LirOpcode::Xorps || op == LirOpcode::Xorpd ||
                                 op == LirOpcode::Vpxor || op == LirOpcode::Vxorps || op == LirOpcode::Vxorpd);
            if (is_xor && inst.uses.size() >= 2 && same_vec_reg(inst.uses[0], inst.uses[1])) {
                cb.write_vec(inst.defs[0], x64_zero_vec256(ctx), sz, is_vex || cb.vex_mode);
                return true;
            }
            X64Vec256 a, b;
            read_bin_pair(sz, a, b);
            const BVOp bop = (op == LirOpcode::Pand || op == LirOpcode::Vpand ||
                              op == LirOpcode::Vandps || op == LirOpcode::Vandpd) ? BVOp::And
                           : (op == LirOpcode::Por || op == LirOpcode::Vpor ||
                              op == LirOpcode::Vorps || op == LirOpcode::Vorpd)   ? BVOp::Or : BVOp::Xor;
            X64Vec256 r = x64_zero_vec256(ctx);
            const uint32_t nq = sz / 8u;
            for (uint32_t i = 0; i < nq; ++i) r.q[i] = ctx.make_binary(bop, a.q[i], b.q[i], 64);
            cb.write_vec(inst.defs[0], r, sz, is_vex || cb.vex_mode);
            return true;
        }

        // Packed float binary ops: legacy SSE (128-bit) and emit_vec.cpp AVX2 VEX.256 (always 256-bit)
        case LirOpcode::Addps: case LirOpcode::Addpd: case LirOpcode::Vaddps: case LirOpcode::Vaddpd:
        case LirOpcode::Subps: case LirOpcode::Subpd: case LirOpcode::Vsubps: case LirOpcode::Vsubpd:
        case LirOpcode::Mulps: case LirOpcode::Mulpd: case LirOpcode::Vmulps: case LirOpcode::Vmulpd:
        case LirOpcode::Divps: case LirOpcode::Divpd: case LirOpcode::Vdivps: case LirOpcode::Vdivpd:
        case LirOpcode::Minps: case LirOpcode::Minpd: case LirOpcode::Vminps: case LirOpcode::Vminpd:
        case LirOpcode::Maxps: case LirOpcode::Maxpd: case LirOpcode::Vmaxps: case LirOpcode::Vmaxpd: {
            const bool is_f64 = (op == LirOpcode::Addpd || op == LirOpcode::Vaddpd ||
                                 op == LirOpcode::Subpd || op == LirOpcode::Vsubpd ||
                                 op == LirOpcode::Mulpd || op == LirOpcode::Vmulpd ||
                                 op == LirOpcode::Divpd || op == LirOpcode::Vdivpd ||
                                 op == LirOpcode::Minpd || op == LirOpcode::Vminpd ||
                                 op == LirOpcode::Maxpd || op == LirOpcode::Vmaxpd);
            const bool is_vex = (op == LirOpcode::Vaddps || op == LirOpcode::Vaddpd ||
                                 op == LirOpcode::Vsubps || op == LirOpcode::Vsubpd ||
                                 op == LirOpcode::Vmulps || op == LirOpcode::Vmulpd ||
                                 op == LirOpcode::Vdivps || op == LirOpcode::Vdivpd ||
                                 op == LirOpcode::Vminps || op == LirOpcode::Vminpd ||
                                 op == LirOpcode::Vmaxps || op == LirOpcode::Vmaxpd);
            const uint32_t sz = is_vex ? 32u : 16u;
            const uint32_t ew = is_f64 ? 64u : 32u;
            const uint32_t nl = (sz * 8u) / ew;
            const BVOp bop = (op == LirOpcode::Addps || op == LirOpcode::Addpd || op == LirOpcode::Vaddps || op == LirOpcode::Vaddpd) ? BVOp::FAdd
                           : (op == LirOpcode::Subps || op == LirOpcode::Subpd || op == LirOpcode::Vsubps || op == LirOpcode::Vsubpd) ? BVOp::FSub
                           : (op == LirOpcode::Mulps || op == LirOpcode::Mulpd || op == LirOpcode::Vmulps || op == LirOpcode::Vmulpd) ? BVOp::FMul
                           : (op == LirOpcode::Divps || op == LirOpcode::Divpd || op == LirOpcode::Vdivps || op == LirOpcode::Vdivpd) ? BVOp::FDiv
                           : (op == LirOpcode::Minps || op == LirOpcode::Minpd || op == LirOpcode::Vminps || op == LirOpcode::Vminpd) ? BVOp::FMin : BVOp::FMax;
            X64Vec256 a, b;
            read_bin_pair(sz, a, b);
            auto la = unpack_lanes_raw(ctx, a, ew, nl);
            auto lb = unpack_lanes_raw(ctx, b, ew, nl);
            std::vector<BVNodeId> lr(nl);
            for (uint32_t i = 0; i < nl; ++i) lr[i] = ctx.make_binary(bop, la[i], lb[i], ew);
            cb.write_vec(inst.defs[0], pack_lanes_raw(ctx, lr, ew), sz, is_vex || cb.vex_mode);
            return true;
        }

        case LirOpcode::Sqrtps: case LirOpcode::Sqrtpd: case LirOpcode::Vsqrtps: case LirOpcode::Vsqrtpd: {
            const bool is_f64 = (op == LirOpcode::Sqrtpd || op == LirOpcode::Vsqrtpd);
            const bool is_vex = (op == LirOpcode::Vsqrtps || op == LirOpcode::Vsqrtpd);
            const uint32_t sz = is_vex ? 32u : 16u;
            const uint32_t ew = is_f64 ? 64u : 32u;
            const uint32_t nl = (sz * 8u) / ew;
            auto la = unpack_lanes_raw(ctx, cb.read_vec(inst.uses.back(), sz), ew, nl);
            std::vector<BVNodeId> lr(nl);
            for (uint32_t i = 0; i < nl; ++i) lr[i] = ctx.make_unary(BVOp::FSqrt, la[i], ew);
            cb.write_vec(inst.defs[0], pack_lanes_raw(ctx, lr, ew), sz, is_vex || cb.vex_mode);
            return true;
        }

        // Packed integer binary ops (legacy SSE=16, emit_vec.cpp Vp*=32, emit_vec_lanes.cpp Vpminsd/Vpmaxsd=any_op_32)
        case LirOpcode::Paddb: case LirOpcode::Paddw: case LirOpcode::Paddd: case LirOpcode::Paddq:
        case LirOpcode::Vpaddd: case LirOpcode::Vpaddq:
        case LirOpcode::Psubb: case LirOpcode::Psubw: case LirOpcode::Psubd: case LirOpcode::Psubq:
        case LirOpcode::Vpsubd: case LirOpcode::Vpsubq:
        case LirOpcode::Pmullw: case LirOpcode::Pmulld: case LirOpcode::Vpmulld:
        case LirOpcode::Pminsb: case LirOpcode::Pminsw: case LirOpcode::Pminsd: case LirOpcode::Vpminsd:
        case LirOpcode::Pmaxsb: case LirOpcode::Pmaxsw: case LirOpcode::Pmaxsd: case LirOpcode::Vpmaxsd: {
            const bool is_vex_256 = (op == LirOpcode::Vpaddd || op == LirOpcode::Vpaddq ||
                                     op == LirOpcode::Vpsubd || op == LirOpcode::Vpsubq ||
                                     op == LirOpcode::Vpmulld);
            const bool is_vex_poly = (op == LirOpcode::Vpminsd || op == LirOpcode::Vpmaxsd);
            const bool is_vex = is_vex_256 || is_vex_poly;
            const uint32_t sz = is_vex_256 ? 32u : (is_vex_poly ? vex_lanes_bytes() : 16u);
            const uint32_t ew = (op == LirOpcode::Paddb || op == LirOpcode::Psubb || op == LirOpcode::Pminsb || op == LirOpcode::Pmaxsb) ? 8u
                              : (op == LirOpcode::Paddw || op == LirOpcode::Psubw || op == LirOpcode::Pmullw ||
                                 op == LirOpcode::Pminsw || op == LirOpcode::Pmaxsw) ? 16u
                              : (op == LirOpcode::Paddq || op == LirOpcode::Vpaddq || op == LirOpcode::Psubq || op == LirOpcode::Vpsubq) ? 64u : 32u;
            const uint32_t nl = (sz * 8u) / ew;
            X64Vec256 a, b;
            read_bin_pair(sz, a, b);
            auto la = unpack_lanes_raw(ctx, a, ew, nl);
            auto lb = unpack_lanes_raw(ctx, b, ew, nl);
            std::vector<BVNodeId> lr(nl);
            const bool is_min = (op == LirOpcode::Pminsb || op == LirOpcode::Pminsw || op == LirOpcode::Pminsd || op == LirOpcode::Vpminsd);
            const bool is_max = (op == LirOpcode::Pmaxsb || op == LirOpcode::Pmaxsw || op == LirOpcode::Pmaxsd || op == LirOpcode::Vpmaxsd);
            const BVOp bop = (op == LirOpcode::Paddb || op == LirOpcode::Paddw || op == LirOpcode::Paddd ||
                              op == LirOpcode::Paddq || op == LirOpcode::Vpaddd || op == LirOpcode::Vpaddq) ? BVOp::Add
                           : (op == LirOpcode::Psubb || op == LirOpcode::Psubw || op == LirOpcode::Psubd ||
                              op == LirOpcode::Psubq || op == LirOpcode::Vpsubd || op == LirOpcode::Vpsubq) ? BVOp::Sub : BVOp::Mul;
            for (uint32_t i = 0; i < nl; ++i) {
                if (is_min || is_max) {
                    BVNodeId c = ctx.make_binary(is_min ? BVOp::Slt : BVOp::Sgt, la[i], lb[i], 1);
                    lr[i] = ctx.make_ite(c, la[i], lb[i]);
                } else {
                    lr[i] = ctx.make_binary(bop, la[i], lb[i], ew);
                }
            }
            cb.write_vec(inst.defs[0], pack_lanes_raw(ctx, lr, ew), sz, is_vex || cb.vex_mode);
            return true;
        }

        // Packed integer compares (legacy Pcmpeqd=16; emit_vec_lanes.cpp Vp*=any_op_32)
        case LirOpcode::Pcmpeqd:
        case LirOpcode::Vpcmpeqb: case LirOpcode::Vpcmpeqw: case LirOpcode::Vpcmpeqd: case LirOpcode::Vpcmpeqq:
        case LirOpcode::Vpcmpgtb: case LirOpcode::Vpcmpgtw: case LirOpcode::Vpcmpgtd: case LirOpcode::Vpcmpgtq: {
            const bool is_vex = (op != LirOpcode::Pcmpeqd);
            const uint32_t sz = is_vex ? vex_lanes_bytes() : 16u;
            const bool is_eq = (op == LirOpcode::Pcmpeqd || op == LirOpcode::Vpcmpeqb ||
                                op == LirOpcode::Vpcmpeqw || op == LirOpcode::Vpcmpeqd || op == LirOpcode::Vpcmpeqq);
            if (inst.uses.size() >= 2 && same_vec_reg(inst.uses[0], inst.uses[1])) {
                X64Vec256 r = x64_zero_vec256(ctx);
                BVNodeId fill = ctx.make_const(is_eq ? UINT64_MAX : 0ULL, 64);
                for (uint32_t i = 0; i < sz / 8u; ++i) r.q[i] = fill;
                cb.write_vec(inst.defs[0], r, sz, is_vex || cb.vex_mode);
                return true;
            }
            const uint32_t ew = (op == LirOpcode::Vpcmpeqb || op == LirOpcode::Vpcmpgtb) ? 8u
                              : (op == LirOpcode::Vpcmpeqw || op == LirOpcode::Vpcmpgtw) ? 16u
                              : (op == LirOpcode::Vpcmpeqq || op == LirOpcode::Vpcmpgtq) ? 64u : 32u;
            const uint32_t nl = (sz * 8u) / ew;
            X64Vec256 a, b;
            read_bin_pair(sz, a, b);
            auto la = unpack_lanes_raw(ctx, a, ew, nl);
            auto lb = unpack_lanes_raw(ctx, b, ew, nl);
            BVNodeId ones = ctx.make_const(width_mask(ew), ew);
            BVNodeId zeros = ctx.make_const(0, ew);
            std::vector<BVNodeId> lr(nl);
            for (uint32_t i = 0; i < nl; ++i) {
                BVNodeId c = ctx.make_binary(is_eq ? BVOp::Eq : BVOp::Sgt, la[i], lb[i], 1);
                lr[i] = ctx.make_ite(c, ones, zeros);
            }
            cb.write_vec(inst.defs[0], pack_lanes_raw(ctx, lr, ew), sz, is_vex || cb.vex_mode);
            return true;
        }

        // Packed float compares (emit_vec_lanes.cpp Vcmpps / Vcmppd)
        case LirOpcode::Vcmpps:
        case LirOpcode::Vcmppd: {
            if (inst.uses.size() < 3 || !inst.uses[2].is_imm_int()) {
                return fail_vec(cb, "Vcmpps/Vcmppd missing immediate predicate");
            }
            const int pred = static_cast<int>(inst.uses[2].imm_int & 0x1F);
            BVOp cmp_op = BVOp::FEq;
            switch (pred) {
                case 0x00: cmp_op = BVOp::FEq; break; // EQ_OQ
                case 0x04: cmp_op = BVOp::FNe; break; // NEQ_UQ
                case 0x11: cmp_op = BVOp::FLt; break; // LT_OQ
                case 0x12: cmp_op = BVOp::FLe; break; // LE_OQ
                case 0x1E: cmp_op = BVOp::FGt; break; // GT_OQ
                case 0x1D: cmp_op = BVOp::FGe; break; // GE_OQ
                default: return fail_vec(cb, "Unsupported Vcmpps/Vcmppd predicate: " + std::to_string(pred));
            }
            const uint32_t sz = vex_lanes_bytes();
            const uint32_t ew = (op == LirOpcode::Vcmppd) ? 64u : 32u;
            const uint32_t nl = (sz * 8u) / ew;
            auto la = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[0], sz), ew, nl);
            auto lb = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[1], sz), ew, nl);
            BVNodeId ones = ctx.make_const(width_mask(ew), ew);
            BVNodeId zeros = ctx.make_const(0, ew);
            std::vector<BVNodeId> lr(nl);
            for (uint32_t i = 0; i < nl; ++i) {
                lr[i] = ctx.make_ite(ctx.make_binary(cmp_op, la[i], lb[i], 1), ones, zeros);
            }
            cb.write_vec(inst.defs[0], pack_lanes_raw(ctx, lr, ew), sz, true);
            return true;
        }

        // Variable-mask blends (emit_vec_lanes.cpp: uses[0]=false_val, uses[1]=true_val, uses[2]=mask)
        case LirOpcode::Vblendvps:
        case LirOpcode::Vblendvpd:
        case LirOpcode::Vpblendvb: {
            if (inst.uses.size() < 3) return fail_vec(cb, "Blend missing operands");
            const uint32_t sz = vex_lanes_bytes();
            const uint32_t ew = (op == LirOpcode::Vpblendvb) ? 8u : (op == LirOpcode::Vblendvpd ? 64u : 32u);
            const uint32_t nl = (sz * 8u) / ew;
            auto lf = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[0], sz), ew, nl);
            auto lt = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[1], sz), ew, nl);
            auto lm = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[2], sz), ew, nl);
            std::vector<BVNodeId> lr(nl);
            for (uint32_t i = 0; i < nl; ++i) {
                BVNodeId msb = ctx.make_extract(lm[i], ew - 1, ew - 1);
                lr[i] = ctx.make_ite(msb, lt[i], lf[i]);
            }
            cb.write_vec(inst.defs[0], pack_lanes_raw(ctx, lr, ew), sz, true);
            return true;
        }

        // Immediate packed shifts (legacy 128-bit)
        case LirOpcode::Psllw: case LirOpcode::Pslld: case LirOpcode::Psllq:
        case LirOpcode::Psrlw: case LirOpcode::Psraw: case LirOpcode::Psrad: {
            if (inst.uses.size() < 2 || !inst.uses.back().is_imm_int()) {
                return fail_vec(cb, "Packed shift requires immediate count");
            }
            const uint32_t ew = (op == LirOpcode::Psllw || op == LirOpcode::Psrlw || op == LirOpcode::Psraw) ? 16u
                              : (op == LirOpcode::Psllq) ? 64u : 32u;
            const uint32_t nl = 128u / ew;
            const uint64_t imm = static_cast<uint64_t>(inst.uses.back().imm_int) & 0xFFULL;
            auto la = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[0], 16), ew, nl);
            std::vector<BVNodeId> lr(nl);
            const bool is_arith = (op == LirOpcode::Psraw || op == LirOpcode::Psrad);
            const BVOp sop = is_arith ? BVOp::AShr : (op == LirOpcode::Psrlw ? BVOp::LShr : BVOp::Shl);
            for (uint32_t i = 0; i < nl; ++i) {
                if (imm >= ew) {
                    lr[i] = is_arith ? ctx.make_binary(BVOp::AShr, la[i], ctx.make_const(ew - 1, ew), ew)
                                     : ctx.make_const(0, ew);
                } else {
                    lr[i] = ctx.make_binary(sop, la[i], ctx.make_const(imm, ew), ew);
                }
            }
            cb.write_vec(inst.defs[0], pack_lanes_raw(ctx, lr, ew), 16, cb.vex_mode);
            return true;
        }

        // AVX2 per-lane variable shifts (emit_vec_lanes.cpp: 128-bit or 256-bit)
        case LirOpcode::Vpsllvd: case LirOpcode::Vpsrlvd: case LirOpcode::Vpsravd:
        case LirOpcode::Vpsllvq: case LirOpcode::Vpsrlvq: {
            const uint32_t sz = vex_lanes_bytes();
            const uint32_t ew = (op == LirOpcode::Vpsllvq || op == LirOpcode::Vpsrlvq) ? 64u : 32u;
            const uint32_t nl = (sz * 8u) / ew;
            auto la = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[0], sz), ew, nl);
            auto ls = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[1], sz), ew, nl);
            BVNodeId wc = ctx.make_const(ew, ew);
            BVNodeId wm1 = ctx.make_const(ew - 1, ew);
            BVNodeId zc = ctx.make_const(0, ew);
            const bool is_arith = (op == LirOpcode::Vpsravd);
            const BVOp sop = is_arith ? BVOp::AShr
                           : ((op == LirOpcode::Vpsllvd || op == LirOpcode::Vpsllvq) ? BVOp::Shl : BVOp::LShr);
            std::vector<BVNodeId> lr(nl);
            for (uint32_t i = 0; i < nl; ++i) {
                BVNodeId past = ctx.make_binary(BVOp::Uge, ls[i], wc, 1);
                if (is_arith) {
                    lr[i] = ctx.make_binary(BVOp::AShr, la[i], ctx.make_ite(past, wm1, ls[i]), ew);
                } else {
                    lr[i] = ctx.make_ite(past, zc, ctx.make_binary(sop, la[i], ls[i], ew));
                }
            }
            cb.write_vec(inst.defs[0], pack_lanes_raw(ctx, lr, ew), sz, true);
            return true;
        }

        // Broadcasts (emit_vec.cpp always encodes VEX.256) & AVX 128-bit lane insert/extract
        case LirOpcode::Vbroadcastss: case LirOpcode::Vbroadcastsd:
        case LirOpcode::Vpbroadcastd: case LirOpcode::Vpbroadcastq: {
            const uint32_t ew = (op == LirOpcode::Vbroadcastsd || op == LirOpcode::Vpbroadcastq) ? 64u : 32u;
            const uint32_t nl = 256u / ew;
            BVNodeId elem = cb.read_scalar(inst.uses[0], ew);
            cb.write_vec(inst.defs[0], pack_lanes_raw(ctx, std::vector<BVNodeId>(nl, elem), ew), 32u, true);
            return true;
        }
        case LirOpcode::Vextractf128: {
            if (inst.uses.size() < 2 || !inst.uses.back().is_imm_int()) return fail_vec(cb, "Vextractf128 missing imm");
            X64Vec256 src = cb.read_vec(inst.uses[0], 32);
            X64Vec256 r = x64_zero_vec256(ctx);
            const uint32_t half = static_cast<uint32_t>(inst.uses.back().imm_int & 1);
            r.q[0] = src.q[half * 2];
            r.q[1] = src.q[half * 2 + 1];
            cb.write_vec(inst.defs[0], r, 16, true);
            return true;
        }
        case LirOpcode::Vinsertf128: {
            if (inst.uses.size() < 3 || !inst.uses.back().is_imm_int()) return fail_vec(cb, "Vinsertf128 missing imm");
            X64Vec256 dst = cb.read_vec(inst.uses[0], 32);
            X64Vec256 ins = cb.read_vec(inst.uses[1], 16);
            const uint32_t half = static_cast<uint32_t>(inst.uses.back().imm_int & 1);
            dst.q[half * 2] = ins.q[0];
            dst.q[half * 2 + 1] = ins.q[1];
            cb.write_vec(inst.defs[0], dst, 32, true);
            return true;
        }

        // Shuffles & unpacks (Pshufd/Pshuflw read uses[1] per emit_vec.cpp:357-368 when 3 uses)
        case LirOpcode::Pshufd: {
            if (inst.uses.size() < 2 || !inst.uses.back().is_imm_int()) return fail_vec(cb, "Pshufd missing src/imm");
            const uint32_t imm = static_cast<uint32_t>(inst.uses.back().imm_int & 0xFF);
            const auto& src_op = inst.uses[inst.uses.size() >= 3 ? 1 : 0];
            auto la = unpack_lanes_raw(ctx, cb.read_vec(src_op, 16), 32, 4);
            std::vector<BVNodeId> lr(4);
            for (uint32_t i = 0; i < 4; ++i) lr[i] = la[(imm >> (2 * i)) & 3u];
            cb.write_vec(inst.defs[0], pack_lanes_raw(ctx, lr, 32), 16, cb.vex_mode);
            return true;
        }
        case LirOpcode::Pshuflw: {
            if (inst.uses.size() < 2 || !inst.uses.back().is_imm_int()) return fail_vec(cb, "Pshuflw missing src/imm");
            const uint32_t imm = static_cast<uint32_t>(inst.uses.back().imm_int & 0xFF);
            const auto& src_op = inst.uses[inst.uses.size() >= 3 ? 1 : 0];
            auto la = unpack_lanes_raw(ctx, cb.read_vec(src_op, 16), 16, 8);
            std::vector<BVNodeId> lr = la;
            for (uint32_t i = 0; i < 4; ++i) lr[i] = la[(imm >> (2 * i)) & 3u];
            cb.write_vec(inst.defs[0], pack_lanes_raw(ctx, lr, 16), 16, cb.vex_mode);
            return true;
        }
        case LirOpcode::Punpcklbw: {
            X64Vec256 a, b;
            read_bin_pair(16, a, b);
            auto la = unpack_lanes_raw(ctx, a, 8, 16);
            auto lb = unpack_lanes_raw(ctx, b, 8, 16);
            std::vector<BVNodeId> lr(16);
            for (uint32_t i = 0; i < 8; ++i) {
                lr[2 * i] = la[i];
                lr[2 * i + 1] = lb[i];
            }
            cb.write_vec(inst.defs[0], pack_lanes_raw(ctx, lr, 8), 16, cb.vex_mode);
            return true;
        }
        case LirOpcode::Shufps:
        case LirOpcode::Vshufps: {
            if (inst.uses.size() < 3 || !inst.uses.back().is_imm_int()) return fail_vec(cb, "Shufps missing imm");
            const bool is_vex = (op == LirOpcode::Vshufps);
            const uint32_t sz = is_vex ? vex_lanes_bytes() : 16u;
            const uint32_t nl = sz / 4u;
            const uint32_t imm = static_cast<uint32_t>(inst.uses.back().imm_int & 0xFF);
            auto la = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[0], sz), 32, nl);
            auto lb = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[1], sz), 32, nl);
            std::vector<BVNodeId> lr(nl);
            for (uint32_t h = 0; h < nl / 4u; ++h) {
                lr[4 * h + 0] = la[4 * h + ((imm >> 0) & 3u)];
                lr[4 * h + 1] = la[4 * h + ((imm >> 2) & 3u)];
                lr[4 * h + 2] = lb[4 * h + ((imm >> 4) & 3u)];
                lr[4 * h + 3] = lb[4 * h + ((imm >> 6) & 3u)];
            }
            cb.write_vec(inst.defs[0], pack_lanes_raw(ctx, lr, 32), sz, is_vex || cb.vex_mode);
            return true;
        }
        case LirOpcode::Shufpd: {
            if (inst.uses.size() < 3 || !inst.uses.back().is_imm_int()) return fail_vec(cb, "Shufpd missing imm");
            const uint32_t imm = static_cast<uint32_t>(inst.uses.back().imm_int & 0x3);
            X64Vec256 a = cb.read_vec(inst.uses[0], 16);
            X64Vec256 b = cb.read_vec(inst.uses[1], 16);
            X64Vec256 r = x64_zero_vec256(ctx);
            r.q[0] = a.q[imm & 1u];
            r.q[1] = b.q[(imm >> 1) & 1u];
            cb.write_vec(inst.defs[0], r, 16, cb.vex_mode);
            return true;
        }
        case LirOpcode::Insertps: {
            if (inst.uses.size() < 3 || !inst.uses.back().is_imm_int()) return fail_vec(cb, "Insertps missing imm");
            const uint32_t imm = static_cast<uint32_t>(inst.uses.back().imm_int & 0xFF);
            const uint32_t src_lane = (imm >> 6) & 3u;
            const uint32_t dst_lane = (imm >> 4) & 3u;
            const uint32_t zmask = imm & 0xFu;
            auto la = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[0], 16), 32, 4);
            auto lb = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[1], 16), 32, 4);
            la[dst_lane] = lb[src_lane];
            for (uint32_t i = 0; i < 4; ++i) {
                if ((zmask >> i) & 1u) la[i] = ctx.make_const(0, 32);
            }
            cb.write_vec(inst.defs[0], pack_lanes_raw(ctx, la, 32), 16, cb.vex_mode);
            return true;
        }

        // Lane extract / insert
        case LirOpcode::Pextrb: case LirOpcode::Pextrw: case LirOpcode::Pextrd: case LirOpcode::Pextrq: {
            if (inst.uses.size() < 2 || !inst.uses[1].is_imm_int()) return fail_vec(cb, "Pextr missing lane imm");
            const uint32_t ew = (op == LirOpcode::Pextrb) ? 8u : (op == LirOpcode::Pextrw) ? 16u
                              : (op == LirOpcode::Pextrd) ? 32u : 64u;
            const uint32_t nl = 128u / ew;
            const uint32_t lane = static_cast<uint32_t>(inst.uses[1].imm_int) & (nl - 1u);
            auto la = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[0], 16), ew, nl);
            BVNodeId val = (ew < 32) ? ctx.make_zext(la[lane], 32u - ew) : la[lane];
            cb.write_scalar(inst.defs[0], val, true, false);
            return true;
        }
        case LirOpcode::Pinsrb: case LirOpcode::Pinsrw: case LirOpcode::Pinsrd: case LirOpcode::Pinsrq: {
            if (inst.uses.size() < 3 || !inst.uses[2].is_imm_int()) return fail_vec(cb, "Pinsr missing lane imm");
            const uint32_t ew = (op == LirOpcode::Pinsrb) ? 8u : (op == LirOpcode::Pinsrw) ? 16u
                              : (op == LirOpcode::Pinsrd) ? 32u : 64u;
            const uint32_t nl = 128u / ew;
            const uint32_t lane = static_cast<uint32_t>(inst.uses[2].imm_int) & (nl - 1u);
            auto la = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[0], 16), ew, nl);
            la[lane] = coerce_bv(ctx, cb.read_scalar(inst.uses[1], ew < 32 ? 32 : ew), ew);
            cb.write_vec(inst.defs[0], pack_lanes_raw(ctx, la, ew), 16, cb.vex_mode);
            return true;
        }

        // Vector conversions, widening, and saturating packs (emit_vec_lanes.cpp)
        case LirOpcode::Vcvtdq2ps: case LirOpcode::Vcvttps2dq: {
            const uint32_t sz = vex_lanes_bytes();
            const uint32_t nl = sz / 4u;
            auto la = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[0], sz), 32, nl);
            const BVOp cop = (op == LirOpcode::Vcvtdq2ps) ? BVOp::SiToFp : BVOp::FpToSi;
            std::vector<BVNodeId> lr(nl);
            for (uint32_t i = 0; i < nl; ++i) lr[i] = ctx.make_unary(cop, la[i], 32);
            cb.write_vec(inst.defs[0], pack_lanes_raw(ctx, lr, 32), sz, true);
            return true;
        }
        case LirOpcode::Vcvtdq2pd: case LirOpcode::Vcvtps2pd: case LirOpcode::Vpmovsxdq: {
            const uint32_t dsz = vex_lanes_bytes();
            const uint32_t nl = dsz / 8u; // 2 (xmm->xmm) or 4 (xmm->ymm)
            auto la = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[0], 16), 32, nl);
            std::vector<BVNodeId> lr(nl);
            for (uint32_t i = 0; i < nl; ++i) {
                lr[i] = (op == LirOpcode::Vcvtdq2pd) ? ctx.make_unary(BVOp::SiToFp, la[i], 64)
                      : (op == LirOpcode::Vcvtps2pd) ? ctx.make_unary(BVOp::FpExt, la[i], 64)
                                                     : ctx.make_sext(la[i], 32);
            }
            cb.write_vec(inst.defs[0], pack_lanes_raw(ctx, lr, 64), dsz, true);
            return true;
        }
        case LirOpcode::Vcvttpd2dq: case LirOpcode::Vcvtpd2ps: {
            const uint32_t ssz = vex_lanes_bytes();
            const uint32_t nl = ssz / 8u; // 2 or 4
            auto la = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[0], ssz), 64, nl);
            std::vector<BVNodeId> lr(4, ctx.make_const(0, 32));
            const BVOp cop = (op == LirOpcode::Vcvttpd2dq) ? BVOp::FpToSi : BVOp::FpTrunc;
            for (uint32_t i = 0; i < nl; ++i) lr[i] = ctx.make_unary(cop, la[i], 32);
            cb.write_vec(inst.defs[0], pack_lanes_raw(ctx, lr, 32), 16, true);
            return true;
        }
        case LirOpcode::Vpmovsxwd: case LirOpcode::Vpmovzxwd:
        case LirOpcode::Vpmovsxbd: case LirOpcode::Vpmovzxbd: {
            if (any_op_32()) return fail_vec(cb, "256-bit Vpmov{s,z}x{w,b}d unsupported");
            const bool is_byte = (op == LirOpcode::Vpmovsxbd || op == LirOpcode::Vpmovzxbd);
            const bool is_sext = (op == LirOpcode::Vpmovsxwd || op == LirOpcode::Vpmovsxbd);
            const uint32_t sw = is_byte ? 8u : 16u;
            auto la = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[0], 16), sw, 4);
            std::vector<BVNodeId> lr(4);
            for (uint32_t i = 0; i < 4; ++i) {
                lr[i] = is_sext ? ctx.make_sext(la[i], 32u - sw) : ctx.make_zext(la[i], 32u - sw);
            }
            cb.write_vec(inst.defs[0], pack_lanes_raw(ctx, lr, 32), 16, true);
            return true;
        }
        case LirOpcode::Vpackssdw: case LirOpcode::Vpacksswb: {
            if (any_op_32()) return fail_vec(cb, "256-bit Vpackssdw/Vpacksswb unsupported");
            const uint32_t sw = (op == LirOpcode::Vpackssdw) ? 32u : 16u;
            const uint32_t dw = sw / 2u;
            const uint32_t half = 128u / sw;
            auto la = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[0], 16), sw, half);
            auto lb = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[1], 16), sw, half);
            std::vector<BVNodeId> lr(2 * half);
            for (uint32_t i = 0; i < half; ++i) {
                lr[i] = saturate_signed(ctx, la[i], dw);
                lr[half + i] = saturate_signed(ctx, lb[i], dw);
            }
            cb.write_vec(inst.defs[0], pack_lanes_raw(ctx, lr, dw), 16, true);
            return true;
        }

        // Vector rounding (emit_vec_lanes.cpp Vroundps / Vroundpd)
        case LirOpcode::Vroundps: case LirOpcode::Vroundpd: {
            if (inst.uses.size() < 2 || !inst.uses[1].is_imm_int()) return fail_vec(cb, "Vround missing mode imm");
            if (inst.uses[1].imm_int & 0x4) return fail_vec(cb, "Vround dynamic MXCSR rounding unsupported");
            const int mode = static_cast<int>(inst.uses[1].imm_int & 0x3);
            const uint32_t sz = vex_lanes_bytes();
            const bool is_f64 = (op == LirOpcode::Vroundpd);
            const uint32_t ew = is_f64 ? 64u : 32u;
            const uint32_t nl = (sz * 8u) / ew;
            auto la = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[0], sz), ew, nl);
            std::vector<BVNodeId> lr(nl);
            for (uint32_t i = 0; i < nl; ++i) {
                if (mode == 3) { // trunc toward zero
                    lr[i] = cb.init_mem.eval_uninterpreted_call(
                        ctx, is_f64 ? "trunc" : "truncf", {la[i]}, is_f64 ? Type::f64() : Type::f32());
                } else {
                    const BVOp rop = (mode == 1) ? BVOp::FFloor : (mode == 2) ? BVOp::FCeil : BVOp::FNearbyInt;
                    lr[i] = ctx.make_unary(rop, la[i], ew);
                }
            }
            cb.write_vec(inst.defs[0], pack_lanes_raw(ctx, lr, ew), sz, true);
            return true;
        }

        // FMA3 scalar & vector (emit_vec.cpp:260 uses defs[0].size == 32 for 256-bit)
        case LirOpcode::Vfmadd213ss: case LirOpcode::Vfmadd213sd:
        case LirOpcode::Vfmadd231ss: case LirOpcode::Vfmadd231sd:
        case LirOpcode::Vfmadd213ps: case LirOpcode::Vfmadd213pd:
        case LirOpcode::Vfmadd231ps: case LirOpcode::Vfmadd231pd: {
            if (inst.uses.size() < 3) return fail_vec(cb, "Vfmadd missing 3 operands");
            const bool is_231 = (op == LirOpcode::Vfmadd231ss || op == LirOpcode::Vfmadd231sd ||
                                 op == LirOpcode::Vfmadd231ps || op == LirOpcode::Vfmadd231pd);
            const bool is_f64 = (op == LirOpcode::Vfmadd213sd || op == LirOpcode::Vfmadd231sd ||
                                 op == LirOpcode::Vfmadd213pd || op == LirOpcode::Vfmadd231pd);
            const bool is_scalar = (op == LirOpcode::Vfmadd213ss || op == LirOpcode::Vfmadd213sd ||
                                    op == LirOpcode::Vfmadd231ss || op == LirOpcode::Vfmadd231sd);
            const uint32_t ew = is_f64 ? 64u : 32u;
            const char* fn_name = is_f64 ? "fma" : "fmaf";
            const Type et = is_f64 ? Type::f64() : Type::f32();
            if (is_scalar) {
                BVNodeId u0 = cb.read_scalar(inst.uses[0], ew);
                BVNodeId u1 = cb.read_scalar(inst.uses[1], ew);
                BVNodeId u2 = cb.read_scalar(inst.uses[2], ew);
                BVNodeId a = is_231 ? u1 : u0;
                BVNodeId b = is_231 ? u2 : u1;
                BVNodeId c = is_231 ? u0 : u2;
                cb.write_scalar(inst.defs[0], cb.init_mem.eval_uninterpreted_call(ctx, fn_name, {a, b, c}, et), true, true);
                return true;
            }
            const uint32_t sz = (!inst.defs.empty() && inst.defs[0].size == 32) ? 32u : 16u;
            const uint32_t nl = (sz * 8u) / ew;
            auto l0 = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[0], sz), ew, nl);
            auto l1 = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[1], sz), ew, nl);
            auto l2 = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[2], sz), ew, nl);
            std::vector<BVNodeId> lr(nl);
            for (uint32_t i = 0; i < nl; ++i) {
                BVNodeId a = is_231 ? l1[i] : l0[i];
                BVNodeId b = is_231 ? l2[i] : l1[i];
                BVNodeId c = is_231 ? l0[i] : l2[i];
                lr[i] = cb.init_mem.eval_uninterpreted_call(ctx, fn_name, {a, b, c}, et);
            }
            cb.write_vec(inst.defs[0], pack_lanes_raw(ctx, lr, ew), sz, true);
            return true;
        }

        // Movemask (emit_vec_lanes.cpp Vmovmskps / Vmovmskpd / Vpmovmskb)
        case LirOpcode::Vmovmskps: case LirOpcode::Vmovmskpd: case LirOpcode::Vpmovmskb: {
            const uint32_t sz = vex_lanes_bytes();
            const uint32_t ew = (op == LirOpcode::Vpmovmskb) ? 8u : (op == LirOpcode::Vmovmskpd ? 64u : 32u);
            const uint32_t nl = (sz * 8u) / ew;
            auto la = unpack_lanes_raw(ctx, cb.read_vec(inst.uses[0], sz), ew, nl);
            BVNodeId acc = ctx.make_extract(la[nl - 1], ew - 1, ew - 1);
            for (uint32_t i = nl - 1; i-- > 0;) {
                acc = ctx.make_concat(acc, ctx.make_extract(la[i], ew - 1, ew - 1));
            }
            BVNodeId m32 = (nl < 32) ? ctx.make_zext(acc, 32u - nl) : acc;
            cb.write_scalar(inst.defs[0], m32, true, false);
            return true;
        }

        default:
            return false;
    }
}

} // namespace brass::verify
