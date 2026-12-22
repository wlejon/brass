#include "mc_equiv_arm64_vec.hpp"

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

std::vector<BVNodeId> unpack_128(BVContext& ctx, BVNodeId lo, BVNodeId hi, uint32_t ew) {
    const uint32_t nlanes = 128u / ew;
    const uint32_t half = nlanes / 2u;
    std::vector<BVNodeId> out(nlanes);
    for (uint32_t i = 0; i < half; ++i) {
        const uint32_t bi = i * ew;
        out[i] = (ew == 64u) ? fit_w(ctx, lo, 64u) : ctx.make_extract(lo, bi + ew - 1u, bi);
        out[half + i] = (ew == 64u) ? fit_w(ctx, hi, 64u) : ctx.make_extract(hi, bi + ew - 1u, bi);
    }
    return out;
}

std::pair<BVNodeId, BVNodeId> pack_128(BVContext& ctx, const std::vector<BVNodeId>& lanes, uint32_t ew) {
    const uint32_t half = static_cast<uint32_t>(lanes.size()) / 2u;
    BVNodeId lo = fit_w(ctx, lanes[half - 1u], ew);
    BVNodeId hi = fit_w(ctx, lanes[lanes.size() - 1u], ew);
    for (uint32_t k = half - 1u; k-- > 0;) {
        lo = ctx.make_concat(lo, fit_w(ctx, lanes[k], ew));
        hi = ctx.make_concat(hi, fit_w(ctx, lanes[half + k], ew));
    }
    return {lo, hi};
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

} // namespace

Arm64McVecStatus try_exec_arm64_mc_vec(uint32_t w, Arm64McVecCallbacks& cb) {
    BVContext& ctx = cb.ctx;
    const uint32_t rd = w & 31u;
    const uint32_t rn = (w >> 5) & 31u;
    const uint32_t rm = (w >> 16) & 31u;
    const uint32_t mask_3r = w & 0xFFE0FC00u;
    const uint32_t mask_2r = w & 0xFFFFFC00u;

    auto set_v = [&](uint32_t r, BVNodeId lo, BVNodeId hi) {
        cb.vec_lo[r] = fit_w(ctx, lo, 64u);
        cb.vec_hi[r] = fit_w(ctx, hi, 64u);
    };
    auto bin_lanes = [&](uint32_t ew, auto fn) -> Arm64McVecStatus {
        auto a = unpack_128(ctx, cb.vec_lo[rn], cb.vec_hi[rn], ew);
        auto b = unpack_128(ctx, cb.vec_lo[rm], cb.vec_hi[rm], ew);
        std::vector<BVNodeId> r(a.size());
        for (size_t i = 0; i < a.size(); ++i) r[i] = fn(a[i], b[i], ew);
        auto [lo, hi] = pack_128(ctx, r, ew);
        set_v(rd, lo, hi);
        return Arm64McVecStatus::Handled;
    };
    auto un_lanes = [&](uint32_t ew, auto fn) -> Arm64McVecStatus {
        auto a = unpack_128(ctx, cb.vec_lo[rn], cb.vec_hi[rn], ew);
        std::vector<BVNodeId> r(a.size());
        for (size_t i = 0; i < a.size(); ++i) r[i] = fn(a[i], ew);
        auto [lo, hi] = pack_128(ctx, r, ew);
        set_v(rd, lo, hi);
        return Arm64McVecStatus::Handled;
    };

    // ------------------------------------------------------------------
    // 1. 128-bit Bitwise Three-Same (AND, ORR, EOR, BSL, BIF) & Two-Reg (NOT)
    // ------------------------------------------------------------------
    if (mask_3r == 0x4E201C00u) { // AND.16B
        set_v(rd, ctx.make_binary(BVOp::And, cb.vec_lo[rn], cb.vec_lo[rm], 64),
                  ctx.make_binary(BVOp::And, cb.vec_hi[rn], cb.vec_hi[rm], 64));
        return Arm64McVecStatus::Handled;
    }
    if (mask_3r == 0x4EA01C00u) { // ORR.16B (also MOV Vd.16B, Vn.16B when rn == rm)
        if (rn == rm) set_v(rd, cb.vec_lo[rn], cb.vec_hi[rn]);
        else set_v(rd, ctx.make_binary(BVOp::Or, cb.vec_lo[rn], cb.vec_lo[rm], 64),
                       ctx.make_binary(BVOp::Or, cb.vec_hi[rn], cb.vec_hi[rm], 64));
        return Arm64McVecStatus::Handled;
    }
    if (mask_3r == 0x6E201C00u) { // EOR.16B
        if (rn == rm) set_v(rd, ctx.make_const(0, 64), ctx.make_const(0, 64));
        else set_v(rd, ctx.make_binary(BVOp::Xor, cb.vec_lo[rn], cb.vec_lo[rm], 64),
                       ctx.make_binary(BVOp::Xor, cb.vec_hi[rn], cb.vec_hi[rm], 64));
        return Arm64McVecStatus::Handled;
    }
    if (mask_3r == 0x6E601C00u) { // BSL.16B: dst = (dst & rn) | (~dst & rm)
        BVNodeId lo = ctx.make_binary(BVOp::Or,
            ctx.make_binary(BVOp::And, cb.vec_lo[rd], cb.vec_lo[rn], 64),
            ctx.make_binary(BVOp::And, ctx.make_unary(BVOp::Not, cb.vec_lo[rd], 64), cb.vec_lo[rm], 64), 64);
        BVNodeId hi = ctx.make_binary(BVOp::Or,
            ctx.make_binary(BVOp::And, cb.vec_hi[rd], cb.vec_hi[rn], 64),
            ctx.make_binary(BVOp::And, ctx.make_unary(BVOp::Not, cb.vec_hi[rd], 64), cb.vec_hi[rm], 64), 64);
        set_v(rd, lo, hi);
        return Arm64McVecStatus::Handled;
    }
    if (mask_3r == 0x6EE01C00u) { // BIF.16B: dst = (dst & rm) | (rn & ~rm)
        BVNodeId lo = ctx.make_binary(BVOp::Or,
            ctx.make_binary(BVOp::And, cb.vec_lo[rd], cb.vec_lo[rm], 64),
            ctx.make_binary(BVOp::And, cb.vec_lo[rn], ctx.make_unary(BVOp::Not, cb.vec_lo[rm], 64), 64), 64);
        BVNodeId hi = ctx.make_binary(BVOp::Or,
            ctx.make_binary(BVOp::And, cb.vec_hi[rd], cb.vec_hi[rm], 64),
            ctx.make_binary(BVOp::And, cb.vec_hi[rn], ctx.make_unary(BVOp::Not, cb.vec_hi[rm], 64), 64), 64);
        set_v(rd, lo, hi);
        return Arm64McVecStatus::Handled;
    }
    if (mask_2r == 0x6E205800u) { // NOT.16B
        set_v(rd, ctx.make_unary(BVOp::Not, cb.vec_lo[rn], 64),
                  ctx.make_unary(BVOp::Not, cb.vec_hi[rn], 64));
        return Arm64McVecStatus::Handled;
    }

    // ------------------------------------------------------------------
    // 2. 128-bit Float Three-Same (4S & 2D)
    // ------------------------------------------------------------------
    if (mask_3r == 0x4E20D400u) return bin_lanes(32u, [&](BVNodeId a, BVNodeId b, uint32_t ew) { return ctx.make_binary(BVOp::FAdd, a, b, ew); });
    if (mask_3r == 0x4E60D400u) return bin_lanes(64u, [&](BVNodeId a, BVNodeId b, uint32_t ew) { return ctx.make_binary(BVOp::FAdd, a, b, ew); });
    if (mask_3r == 0x4EA0D400u) return bin_lanes(32u, [&](BVNodeId a, BVNodeId b, uint32_t ew) { return ctx.make_binary(BVOp::FSub, a, b, ew); });
    if (mask_3r == 0x4EE0D400u) return bin_lanes(64u, [&](BVNodeId a, BVNodeId b, uint32_t ew) { return ctx.make_binary(BVOp::FSub, a, b, ew); });
    if (mask_3r == 0x6E20DC00u) return bin_lanes(32u, [&](BVNodeId a, BVNodeId b, uint32_t ew) { return ctx.make_binary(BVOp::FMul, a, b, ew); });
    if (mask_3r == 0x6E60DC00u) return bin_lanes(64u, [&](BVNodeId a, BVNodeId b, uint32_t ew) { return ctx.make_binary(BVOp::FMul, a, b, ew); });
    if (mask_3r == 0x6E20FC00u) return bin_lanes(32u, [&](BVNodeId a, BVNodeId b, uint32_t ew) { return ctx.make_binary(BVOp::FDiv, a, b, ew); });
    if (mask_3r == 0x6E60FC00u) return bin_lanes(64u, [&](BVNodeId a, BVNodeId b, uint32_t ew) { return ctx.make_binary(BVOp::FDiv, a, b, ew); });
    if (mask_3r == 0x4EA0F400u) return bin_lanes(32u, [&](BVNodeId a, BVNodeId b, uint32_t ew) { return ctx.make_binary(BVOp::FMin, a, b, ew); });
    if (mask_3r == 0x4EE0F400u) return bin_lanes(64u, [&](BVNodeId a, BVNodeId b, uint32_t ew) { return ctx.make_binary(BVOp::FMin, a, b, ew); });
    if (mask_3r == 0x4E20F400u) return bin_lanes(32u, [&](BVNodeId a, BVNodeId b, uint32_t ew) { return ctx.make_binary(BVOp::FMax, a, b, ew); });
    if (mask_3r == 0x4E60F400u) return bin_lanes(64u, [&](BVNodeId a, BVNodeId b, uint32_t ew) { return ctx.make_binary(BVOp::FMax, a, b, ew); });
    if (mask_3r == 0x4E20CC00u || mask_3r == 0x4E60CC00u) { // FMLA 4S / 2D: dst = fma(rn, rm, dst)
        const uint32_t ew = (mask_3r == 0x4E60CC00u) ? 64u : 32u;
        const char* fn_name = (ew == 64u) ? "fma" : "fmaf";
        const Type et = (ew == 64u) ? Type::f64() : Type::f32();
        auto acc = unpack_128(ctx, cb.vec_lo[rd], cb.vec_hi[rd], ew);
        auto a = unpack_128(ctx, cb.vec_lo[rn], cb.vec_hi[rn], ew);
        auto b = unpack_128(ctx, cb.vec_lo[rm], cb.vec_hi[rm], ew);
        std::vector<BVNodeId> r(acc.size());
        for (size_t i = 0; i < acc.size(); ++i) {
            r[i] = cb.init_mem.eval_uninterpreted_call(ctx, fn_name, {a[i], b[i], acc[i]}, et);
        }
        auto [lo, hi] = pack_128(ctx, r, ew);
        set_v(rd, lo, hi);
        return Arm64McVecStatus::Handled;
    }
    // Float compares: FCMEQ, FCMGE, FCMGT (4S & 2D)
    if (mask_3r == 0x4E20E400u) return bin_lanes(32u, [&](BVNodeId a, BVNodeId b, uint32_t ew) { return ctx.make_sext(ctx.make_binary(BVOp::FEq, a, b, 1), ew - 1u); });
    if (mask_3r == 0x4E60E400u) return bin_lanes(64u, [&](BVNodeId a, BVNodeId b, uint32_t ew) { return ctx.make_sext(ctx.make_binary(BVOp::FEq, a, b, 1), ew - 1u); });
    if (mask_3r == 0x6E20E400u) return bin_lanes(32u, [&](BVNodeId a, BVNodeId b, uint32_t ew) { return ctx.make_sext(ctx.make_binary(BVOp::FGe, a, b, 1), ew - 1u); });
    if (mask_3r == 0x6E60E400u) return bin_lanes(64u, [&](BVNodeId a, BVNodeId b, uint32_t ew) { return ctx.make_sext(ctx.make_binary(BVOp::FGe, a, b, 1), ew - 1u); });
    if (mask_3r == 0x6EA0E400u) return bin_lanes(32u, [&](BVNodeId a, BVNodeId b, uint32_t ew) { return ctx.make_sext(ctx.make_binary(BVOp::FGt, a, b, 1), ew - 1u); });
    if (mask_3r == 0x6EE0E400u) return bin_lanes(64u, [&](BVNodeId a, BVNodeId b, uint32_t ew) { return ctx.make_sext(ctx.make_binary(BVOp::FGt, a, b, 1), ew - 1u); });

    // ------------------------------------------------------------------
    // 3. 128-bit Float Two-Reg (FNEG, FSQRT, FRINT*, FCVTZS, SCVTF, UCVTF)
    // ------------------------------------------------------------------
    if (mask_2r == 0x6EA0F800u) return un_lanes(32u, [&](BVNodeId a, uint32_t ew) { return ctx.make_unary(BVOp::FNeg, a, ew); });
    if (mask_2r == 0x6EE0F800u) return un_lanes(64u, [&](BVNodeId a, uint32_t ew) { return ctx.make_unary(BVOp::FNeg, a, ew); });
    if (mask_2r == 0x6EA1F800u) return un_lanes(32u, [&](BVNodeId a, uint32_t ew) { return ctx.make_unary(BVOp::FSqrt, a, ew); });
    if (mask_2r == 0x6EE1F800u) return un_lanes(64u, [&](BVNodeId a, uint32_t ew) { return ctx.make_unary(BVOp::FSqrt, a, ew); });
    if (mask_2r == 0x4E218800u) return un_lanes(32u, [&](BVNodeId a, uint32_t ew) { return ctx.make_unary(BVOp::FNearbyInt, a, ew); });
    if (mask_2r == 0x4E618800u) return un_lanes(64u, [&](BVNodeId a, uint32_t ew) { return ctx.make_unary(BVOp::FNearbyInt, a, ew); });
    if (mask_2r == 0x4E219800u) return un_lanes(32u, [&](BVNodeId a, uint32_t ew) { return ctx.make_unary(BVOp::FFloor, a, ew); });
    if (mask_2r == 0x4E619800u) return un_lanes(64u, [&](BVNodeId a, uint32_t ew) { return ctx.make_unary(BVOp::FFloor, a, ew); });
    if (mask_2r == 0x4EA18800u) return un_lanes(32u, [&](BVNodeId a, uint32_t ew) { return ctx.make_unary(BVOp::FCeil, a, ew); });
    if (mask_2r == 0x4EE18800u) return un_lanes(64u, [&](BVNodeId a, uint32_t ew) { return ctx.make_unary(BVOp::FCeil, a, ew); });
    if (mask_2r == 0x4EA19800u) return un_lanes(32u, [&](BVNodeId a, uint32_t) { return cb.init_mem.eval_uninterpreted_call(ctx, "truncf", {a}, Type::f32()); });
    if (mask_2r == 0x4EE19800u) return un_lanes(64u, [&](BVNodeId a, uint32_t) { return cb.init_mem.eval_uninterpreted_call(ctx, "trunc", {a}, Type::f64()); });
    if (mask_2r == 0x4EA1B800u) return un_lanes(32u, [&](BVNodeId a, uint32_t ew) { return ctx.make_unary(BVOp::FpToSi, a, ew); });
    if (mask_2r == 0x4EE1B800u) return un_lanes(64u, [&](BVNodeId a, uint32_t ew) { return ctx.make_unary(BVOp::FpToSi, a, ew); });
    if (mask_2r == 0x4E21D800u) return un_lanes(32u, [&](BVNodeId a, uint32_t ew) { return ctx.make_unary(BVOp::SiToFp, a, ew); });
    if (mask_2r == 0x4E61D800u) return un_lanes(64u, [&](BVNodeId a, uint32_t ew) { return ctx.make_unary(BVOp::SiToFp, a, ew); });

    // ------------------------------------------------------------------
    // 4. 128-bit Integer Three-Same (16B/8H/4S/2D): ADD, SUB, MUL, SMIN/SMAX/UMIN,
    //    CMEQ, CMGT, CMGE, CMHI, CMHS, USHL, SSHL
    // ------------------------------------------------------------------
    if ((w & 0xDF20FC00u) == 0x4E208400u) { // ADD (U=0) / SUB (U=1)
        const uint32_t sz = (w >> 22) & 3u;
        const uint32_t ew = 8u << sz;
        const bool is_sub = ((w >> 29) & 1u) != 0;
        return bin_lanes(ew, [&](BVNodeId a, BVNodeId b, uint32_t width) {
            return ctx.make_binary(is_sub ? BVOp::Sub : BVOp::Add, a, b, width);
        });
    }
    if ((w & 0xFF20FC00u) == 0x4E209C00u && ((w >> 22) & 3u) < 3u) { // MUL (16B/8H/4S)
        const uint32_t ew = 8u << ((w >> 22) & 3u);
        return bin_lanes(ew, [&](BVNodeId a, BVNodeId b, uint32_t width) { return ctx.make_binary(BVOp::Mul, a, b, width); });
    }
    if ((w & 0xDF20F400u) == 0x4E206400u && ((w >> 22) & 3u) < 3u) { // SMAX/SMIN/UMAX/UMIN
        const uint32_t ew = 8u << ((w >> 22) & 3u);
        const bool is_u = ((w >> 29) & 1u) != 0;
        const bool is_min = ((w >> 11) & 1u) != 0;
        BVOp cmp = is_min ? (is_u ? BVOp::Ult : BVOp::Slt) : (is_u ? BVOp::Ugt : BVOp::Sgt);
        return bin_lanes(ew, [&](BVNodeId a, BVNodeId b, uint32_t) { return ctx.make_ite(ctx.make_binary(cmp, a, b, 1), a, b); });
    }
    if ((w & 0xFF20FC00u) == 0x6E208C00u) { // CMEQ (16B/8H/4S/2D)
        const uint32_t ew = 8u << ((w >> 22) & 3u);
        return bin_lanes(ew, [&](BVNodeId a, BVNodeId b, uint32_t width) {
            return ctx.make_sext(ctx.make_binary(BVOp::Eq, a, b, 1), width - 1u);
        });
    }
    if ((w & 0xDF20F400u) == 0x4E203400u) { // CMGT (U=0,o=0), CMGE (U=0,o=1), CMHI (U=1,o=0), CMHS (U=1,o=1)
        const uint32_t ew = 8u << ((w >> 22) & 3u);
        const bool is_u = ((w >> 29) & 1u) != 0;
        const bool is_eq = ((w >> 11) & 1u) != 0;
        BVOp cmp = is_u ? (is_eq ? BVOp::Uge : BVOp::Ugt) : (is_eq ? BVOp::Sge : BVOp::Sgt);
        return bin_lanes(ew, [&](BVNodeId a, BVNodeId b, uint32_t width) {
            return ctx.make_sext(ctx.make_binary(cmp, a, b, 1), width - 1u);
        });
    }
    if ((w & 0xDF20FC00u) == 0x4E204400u) { // SSHL (U=0) / USHL (U=1): shift by signed byte in rm
        const uint32_t ew = 8u << ((w >> 22) & 3u);
        const bool is_u = ((w >> 29) & 1u) != 0;
        return bin_lanes(ew, [&](BVNodeId a, BVNodeId b, uint32_t width) {
            BVNodeId sb = fit_w(ctx, fit_w(ctx, b, 8u), width, true);
            BVNodeId neg_sh = ctx.make_binary(BVOp::Slt, sb, ctx.make_const(0, width), 1);
            BVNodeId r_amt = ctx.make_unary(BVOp::Neg, sb, width);
            BVNodeId l_oob = ctx.make_binary(BVOp::Uge, sb, ctx.make_const(width, width), 1);
            BVNodeId r_oob = ctx.make_binary(BVOp::Uge, r_amt, ctx.make_const(width, width), 1);
            BVNodeId shl_v = ctx.make_ite(l_oob, ctx.make_const(0, width), ctx.make_binary(BVOp::Shl, a, sb, width));
            BVNodeId r_fall = is_u ? ctx.make_const(0, width)
                                   : ctx.make_binary(BVOp::AShr, a, ctx.make_const(width - 1u, width), width);
            BVNodeId shr_v = ctx.make_ite(r_oob, r_fall,
                                          ctx.make_binary(is_u ? BVOp::LShr : BVOp::AShr, a, r_amt, width));
            return ctx.make_ite(neg_sh, shr_v, shl_v);
        });
    }

    // ------------------------------------------------------------------
    // 5. 128-bit Integer Two-Reg (NEG, CMLT #0, UMAXV, CNT, UADDLV)
    // ------------------------------------------------------------------
    if ((w & 0xFF3FFC00u) == 0x6E20B800u) { // NEG (16B/8H/4S/2D)
        const uint32_t ew = 8u << ((w >> 22) & 3u);
        return un_lanes(ew, [&](BVNodeId a, uint32_t width) { return ctx.make_unary(BVOp::Neg, a, width); });
    }
    if ((w & 0xFF3FFC00u) == 0x4E20A800u) { // CMLT #0 (16B/8H/4S/2D)
        const uint32_t ew = 8u << ((w >> 22) & 3u);
        return un_lanes(ew, [&](BVNodeId a, uint32_t width) {
            return ctx.make_sext(ctx.make_binary(BVOp::Slt, a, ctx.make_const(0, width), 1), width - 1u);
        });
    }
    if ((w & 0xFF3FFC00u) == 0x6E30A800u && ((w >> 22) & 3u) < 3u) { // UMAXV (16B/8H/4S) -> scalar in vec_lo
        const uint32_t ew = 8u << ((w >> 22) & 3u);
        auto a = unpack_128(ctx, cb.vec_lo[rn], cb.vec_hi[rn], ew);
        BVNodeId acc = a[0];
        for (size_t i = 1; i < a.size(); ++i) {
            acc = ctx.make_ite(ctx.make_binary(BVOp::Ugt, a[i], acc, 1), a[i], acc);
        }
        set_v(rd, fit_w(ctx, acc, 64u, false), ctx.make_const(0, 64));
        return Arm64McVecStatus::Handled;
    }
    if (mask_2r == 0x0E205800u) { // CNT Vd.8B, Vn.8B
        BVNodeId lo = cb.vec_lo[rn];
        std::vector<BVNodeId> bytes(8);
        for (uint32_t i = 0; i < 8u; ++i) {
            bytes[i] = ctx.make_unary(BVOp::Popcnt, ctx.make_extract(lo, i * 8u + 7u, i * 8u), 8u);
        }
        BVNodeId res = bytes[7];
        for (uint32_t k = 7u; k-- > 0;) res = ctx.make_concat(res, bytes[k]);
        set_v(rd, res, ctx.make_const(0, 64));
        return Arm64McVecStatus::Handled;
    }
    if (mask_2r == 0x2E303800u) { // UADDLV Hd, Vn.8B
        BVNodeId lo = cb.vec_lo[rn];
        BVNodeId sum = ctx.make_zext(ctx.make_extract(lo, 7, 0), 8u);
        for (uint32_t i = 1; i < 8u; ++i) {
            sum = ctx.make_binary(BVOp::Add, sum, ctx.make_zext(ctx.make_extract(lo, i * 8u + 7u, i * 8u), 8u), 16u);
        }
        set_v(rd, fit_w(ctx, sum, 64u, false), ctx.make_const(0, 64));
        return Arm64McVecStatus::Handled;
    }

    // ------------------------------------------------------------------
    // 6. Shift by immediate (SHL, SSHR, USHR) & SXTL/SXTL2
    // ------------------------------------------------------------------
    if ((w & 0xFF80FC00u) == 0x4F005400u || (w & 0xDF80FC00u) == 0x4F000400u) {
        const uint32_t immh = (w >> 19) & 0xFu;
        const uint32_t immb = (w >> 16) & 0x7u;
        if (immh != 0u) {
            uint32_t ew = (immh & 8u) ? 64u : (immh & 4u) ? 32u : (immh & 2u) ? 16u : 8u;
            const uint32_t immhb = (immh << 3) | immb;
            const bool is_shl = ((w & 0xFF80FC00u) == 0x4F005400u);
            if (is_shl) {
                const uint32_t sh = immhb - ew;
                return un_lanes(ew, [&](BVNodeId a, uint32_t width) {
                    return ctx.make_binary(BVOp::Shl, a, ctx.make_const(sh, width), width);
                });
            }
            const bool is_u = ((w >> 29) & 1u) != 0;
            const uint32_t sh = (2u * ew) - immhb;
            return un_lanes(ew, [&](BVNodeId a, uint32_t width) {
                if (sh >= width) {
                    return is_u ? ctx.make_const(0, width)
                                : ctx.make_binary(BVOp::AShr, a, ctx.make_const(width - 1u, width), width);
                }
                return ctx.make_binary(is_u ? BVOp::LShr : BVOp::AShr, a, ctx.make_const(sh, width), width);
            });
        }
    }
    if (mask_2r == 0x0F20A400u || mask_2r == 0x4F20A400u) { // SXTL / SXTL2 2D <- 2S/4S
        auto a = unpack_128(ctx, cb.vec_lo[rn], cb.vec_hi[rn], 32u);
        const size_t off = (mask_2r == 0x4F20A400u) ? 2u : 0u;
        set_v(rd, ctx.make_sext(a[off], 32u), ctx.make_sext(a[off + 1u], 32u));
        return Arm64McVecStatus::Handled;
    }

    // ------------------------------------------------------------------
    // 7. Widening/Narrowing Converts (FCVTL/2, FCVTN/2, XTN/2, SQXTN/2)
    // ------------------------------------------------------------------
    if (mask_2r == 0x0E617800u || mask_2r == 0x4E617800u) { // FCVTL / FCVTL2 2D <- 2S/4S
        auto a = unpack_128(ctx, cb.vec_lo[rn], cb.vec_hi[rn], 32u);
        const size_t off = (mask_2r == 0x4E617800u) ? 2u : 0u;
        set_v(rd, ctx.make_unary(BVOp::FpExt, a[off], 64u), ctx.make_unary(BVOp::FpExt, a[off + 1u], 64u));
        return Arm64McVecStatus::Handled;
    }
    if (mask_2r == 0x0E616800u || mask_2r == 0x4E616800u) { // FCVTN / FCVTN2 2S/4S <- 2D
        BVNodeId s0 = ctx.make_unary(BVOp::FpTrunc, cb.vec_lo[rn], 32u);
        BVNodeId s1 = ctx.make_unary(BVOp::FpTrunc, cb.vec_hi[rn], 32u);
        BVNodeId packed = ctx.make_concat(s1, s0);
        if (mask_2r == 0x4E616800u) set_v(rd, cb.vec_lo[rd], packed);
        else set_v(rd, packed, ctx.make_const(0, 64));
        return Arm64McVecStatus::Handled;
    }
    if (mask_2r == 0x0EA12800u || mask_2r == 0x4EA12800u ||
        mask_2r == 0x0EA14800u || mask_2r == 0x4EA14800u) { // XTN/2, SQXTN/2 2S/4S <- 2D
        const bool is_sq = (mask_2r == 0x0EA14800u || mask_2r == 0x4EA14800u);
        const bool is_hi = ((w >> 30) & 1u) != 0;
        BVNodeId s0 = is_sq ? saturate_signed(ctx, cb.vec_lo[rn], 32u) : ctx.make_extract(cb.vec_lo[rn], 31, 0);
        BVNodeId s1 = is_sq ? saturate_signed(ctx, cb.vec_hi[rn], 32u) : ctx.make_extract(cb.vec_hi[rn], 31, 0);
        BVNodeId packed = ctx.make_concat(s1, s0);
        if (is_hi) set_v(rd, cb.vec_lo[rd], packed);
        else set_v(rd, packed, ctx.make_const(0, 64));
        return Arm64McVecStatus::Handled;
    }

    // ------------------------------------------------------------------
    // 8. DUP (general / element), INS (general / element), UMOV, MOVI
    // ------------------------------------------------------------------
    if ((w & 0xFFE0FC00u) == 0x4E000C00u) { // DUP Vd.<T>, Rn
        const uint32_t imm5 = (w >> 16) & 0x1Fu;
        uint32_t ew = (imm5 == 1u) ? 8u : (imm5 == 2u) ? 16u : (imm5 == 4u) ? 32u : (imm5 == 8u) ? 64u : 0u;
        if (ew != 0u) {
            BVNodeId v = fit_w(ctx, cb.rd_x(rn, (ew == 64u) ? 64u : 32u, false), ew);
            auto [lo, hi] = pack_128(ctx, std::vector<BVNodeId>(128u / ew, v), ew);
            set_v(rd, lo, hi);
            return Arm64McVecStatus::Handled;
        }
    }
    if ((w & 0xFFE0FC00u) == 0x4E001C00u) { // INS Vd.<Ts>[idx], Rn
        const uint32_t imm5 = (w >> 16) & 0x1Fu;
        uint32_t ew = 0, idx = 0;
        if (imm5 & 1u) { ew = 8u; idx = (imm5 >> 1) & 15u; }
        else if (imm5 & 2u) { ew = 16u; idx = (imm5 >> 2) & 7u; }
        else if (imm5 & 4u) { ew = 32u; idx = (imm5 >> 3) & 3u; }
        else if (imm5 & 8u) { ew = 64u; idx = (imm5 >> 4) & 1u; }
        if (ew != 0u) {
            auto lanes = unpack_128(ctx, cb.vec_lo[rd], cb.vec_hi[rd], ew);
            lanes[idx] = fit_w(ctx, cb.rd_x(rn, (ew == 64u) ? 64u : 32u, false), ew);
            auto [lo, hi] = pack_128(ctx, lanes, ew);
            set_v(rd, lo, hi);
            return Arm64McVecStatus::Handled;
        }
    }
    if ((w & 0xBFE0FC00u) == 0x0E003C00u) { // UMOV Wd/Xd, Vn.<Ts>[idx]
        const uint32_t imm5 = (w >> 16) & 0x1Fu;
        const bool is_64 = ((w >> 30) & 1u) != 0;
        uint32_t ew = 0, idx = 0;
        if (imm5 & 1u) { ew = 8u; idx = (imm5 >> 1) & 15u; }
        else if (imm5 & 2u) { ew = 16u; idx = (imm5 >> 2) & 7u; }
        else if (imm5 & 4u) { ew = 32u; idx = (imm5 >> 3) & 3u; }
        else if (imm5 & 8u) { ew = 64u; idx = (imm5 >> 4) & 1u; }
        if (ew != 0u && is_64 == (ew == 64u)) {
            auto lanes = unpack_128(ctx, cb.vec_lo[rn], cb.vec_hi[rn], ew);
            uint32_t dst_w = is_64 ? 64u : 32u;
            cb.wr_x(rd, fit_w(ctx, lanes[idx], dst_w, false), dst_w, false);
            return Arm64McVecStatus::Handled;
        }
    }
    if (mask_2r == 0x5E180400u) { // DUP Dd, Vn.D[1]
        set_v(rd, cb.vec_hi[rn], ctx.make_const(0, 64));
        return Arm64McVecStatus::Handled;
    }
    if ((w & 0xBFE0FC00u) == 0x0E000400u) { // DUP Vd.<T>, Vn.<Ts>[idx] (vector element broadcast)
        const bool q = ((w >> 30) & 1u) != 0;
        const uint32_t imm5 = (w >> 16) & 0x1Fu;
        uint32_t ew = 0, idx = 0;
        if (imm5 & 1u) { ew = 8u; idx = (imm5 >> 1) & 15u; }
        else if (imm5 & 2u) { ew = 16u; idx = (imm5 >> 2) & 7u; }
        else if (imm5 & 4u) { ew = 32u; idx = (imm5 >> 3) & 3u; }
        else if (imm5 & 8u) { ew = 64u; idx = (imm5 >> 4) & 1u; }
        if (ew != 0u && (q || ew < 64u)) {
            auto src_l = unpack_128(ctx, cb.vec_lo[rn], cb.vec_hi[rn], ew);
            auto [lo, hi] = pack_128(ctx, std::vector<BVNodeId>(128u / ew, src_l[idx]), ew);
            set_v(rd, lo, q ? hi : ctx.make_const(0, 64));
            return Arm64McVecStatus::Handled;
        }
    }
    if ((w & 0xFFE08400u) == 0x6E000400u) { // INS Vd.<Ts>[dst], Vn.<Ts>[src]
        const uint32_t imm5 = (w >> 16) & 0x1Fu;
        const uint32_t imm4 = (w >> 11) & 0xFu;
        uint32_t ew = 0, dst_i = 0, src_i = 0;
        if (imm5 & 1u) { ew = 8u; dst_i = (imm5 >> 1) & 15u; src_i = imm4 & 15u; }
        else if (imm5 & 2u) { ew = 16u; dst_i = (imm5 >> 2) & 7u; src_i = (imm4 >> 1) & 7u; }
        else if (imm5 & 4u) { ew = 32u; dst_i = (imm5 >> 3) & 3u; src_i = (imm4 >> 2) & 3u; }
        else if (imm5 & 8u) { ew = 64u; dst_i = (imm5 >> 4) & 1u; src_i = (imm4 >> 3) & 1u; }
        if (ew != 0u) {
            auto dst_l = unpack_128(ctx, cb.vec_lo[rd], cb.vec_hi[rd], ew);
            auto src_l = unpack_128(ctx, cb.vec_lo[rn], cb.vec_hi[rn], ew);
            dst_l[dst_i] = src_l[src_i];
            auto [lo, hi] = pack_128(ctx, dst_l, ew);
            set_v(rd, lo, hi);
            return Arm64McVecStatus::Handled;
        }
    }
    if ((w & 0xBFF80C00u) == 0x0F000400u && ((w >> 29) & 1u) == 0u) { // MOVI 16B/8H/4S/2D (Q=1/0, op=0)
        const bool q = ((w >> 30) & 1u) != 0;
        const uint32_t cmode = (w >> 12) & 0xFu;
        const uint64_t imm8 = (((w >> 16) & 7u) << 5) | ((w >> 5) & 0x1Fu);
        if (cmode == 0xEu) { // MOVI 16B / 8B
            uint64_t rep = imm8 * 0x0101010101010101ULL;
            set_v(rd, ctx.make_const(rep, 64), ctx.make_const(q ? rep : 0ULL, 64));
            return Arm64McVecStatus::Handled;
        }
        if ((cmode & 0x9u) == 0x0u && cmode <= 6u) { // MOVI 4S / 2S LSL (cmode/2)*8
            uint32_t lsl = (cmode >> 1) * 8u;
            uint64_t w32 = (imm8 << lsl) & 0xFFFFFFFFULL;
            uint64_t rep = (w32 << 32) | w32;
            set_v(rd, ctx.make_const(rep, 64), ctx.make_const(q ? rep : 0ULL, 64));
            return Arm64McVecStatus::Handled;
        }
        if ((cmode & 0xDu) == 0x8u) { // MOVI 8H / 4H LSL ((cmode&2)/2)*8
            uint32_t lsl = ((cmode >> 1) & 1u) * 8u;
            uint64_t h16 = (imm8 << lsl) & 0xFFFFULL;
            uint64_t rep = (h16 << 48) | (h16 << 32) | (h16 << 16) | h16;
            set_v(rd, ctx.make_const(rep, 64), ctx.make_const(q ? rep : 0ULL, 64));
            return Arm64McVecStatus::Handled;
        }
    }
    if ((w & 0xBFF8FC00u) == 0x2F00E400u) { // MOVI Dd / Vd.2D, #imm64 (op=1, cmode=1110)
        const bool q = ((w >> 30) & 1u) != 0;
        const uint32_t imm8 = (((w >> 16) & 7u) << 5) | ((w >> 5) & 0x1Fu);
        uint64_t val = 0;
        for (uint32_t b = 0; b < 8u; ++b) if (imm8 & (1u << b)) val |= (0xFFULL << (b * 8u));
        set_v(rd, ctx.make_const(val, 64), ctx.make_const(q ? val : 0ULL, 64));
        return Arm64McVecStatus::Handled;
    }

    return Arm64McVecStatus::NotHandled;
}

} // namespace brass::verify
