#include "bv_blast_fp.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace brass::verify {

namespace {

using Lit = CDCLSolver::Lit;

uint32_t fp_mant_bits(uint32_t w) noexcept {
    return (w == 32) ? 23u : 52u;
}

Lit is_exp_all_ones(CDCLSolver& sat, const std::vector<Lit>& b, uint32_t w) {
    uint32_t mb = fp_mant_bits(w);
    Lit acc = sat.true_lit();
    for (uint32_t i = mb; i + 1 < w; ++i) {
        acc = sat.mk_and(acc, b[i]);
    }
    return acc;
}

Lit is_exp_all_zeros(CDCLSolver& sat, const std::vector<Lit>& b, uint32_t w) {
    uint32_t mb = fp_mant_bits(w);
    Lit acc = sat.true_lit();
    for (uint32_t i = mb; i + 1 < w; ++i) {
        acc = sat.mk_and(acc, CDCLSolver::neg(b[i]));
    }
    return acc;
}

Lit is_exp_max_minus_one(CDCLSolver& sat, const std::vector<Lit>& b, uint32_t w) {
    uint32_t mb = fp_mant_bits(w);
    Lit acc = CDCLSolver::neg(b[mb]);
    for (uint32_t i = mb + 1; i + 1 < w; ++i) {
        acc = sat.mk_and(acc, b[i]);
    }
    return acc;
}

Lit is_mant_nonzero(CDCLSolver& sat, const std::vector<Lit>& b, uint32_t w) {
    uint32_t mb = fp_mant_bits(w);
    Lit acc = sat.false_lit();
    for (uint32_t i = 0; i < mb; ++i) {
        acc = sat.mk_or(acc, b[i]);
    }
    return acc;
}

Lit is_nan(CDCLSolver& sat, const std::vector<Lit>& b, uint32_t w) {
    return sat.mk_and(is_exp_all_ones(sat, b, w), is_mant_nonzero(sat, b, w));
}

Lit is_zero(CDCLSolver& sat, const std::vector<Lit>& b, uint32_t w) {
    Lit acc = sat.true_lit();
    for (uint32_t i = 0; i + 1 < w; ++i) {
        acc = sat.mk_and(acc, CDCLSolver::neg(b[i]));
    }
    return acc;
}

Lit blast_mag_eq(CDCLSolver& sat, const std::vector<Lit>& a, const std::vector<Lit>& b, uint32_t w) {
    Lit acc = sat.true_lit();
    for (uint32_t i = 0; i + 1 < w; ++i) {
        Lit eq_i = CDCLSolver::neg(sat.mk_xor(a[i], b[i]));
        acc = sat.mk_and(acc, eq_i);
    }
    return acc;
}

Lit blast_mag_ult(CDCLSolver& sat, const std::vector<Lit>& a, const std::vector<Lit>& b, uint32_t w) {
    Lit carry = sat.true_lit();
    for (uint32_t i = 0; i + 1 < w; ++i) {
        Lit ai = a[i];
        Lit nbi = CDCLSolver::neg(b[i]);
        Lit axb = sat.mk_xor(ai, nbi);
        Lit ab = sat.mk_and(ai, nbi);
        Lit c_axb = sat.mk_and(carry, axb);
        carry = sat.mk_or(ab, c_axb);
    }
    return CDCLSolver::neg(carry);
}

Lit blast_fp_lt(CDCLSolver& sat, const std::vector<Lit>& a, const std::vector<Lit>& b,
                uint32_t w, Lit any_nan, Lit both_zero) {
    Lit sign_a = a[w - 1];
    Lit sign_b = b[w - 1];
    Lit mag_lt_ab = blast_mag_ult(sat, a, b, w);
    Lit mag_lt_ba = blast_mag_ult(sat, b, a, w);
    Lit neg_pos = sat.mk_and(sign_a, CDCLSolver::neg(sign_b));
    Lit both_pos = sat.mk_and(CDCLSolver::neg(sign_a), CDCLSolver::neg(sign_b));
    Lit both_neg = sat.mk_and(sign_a, sign_b);
    Lit raw_lt = sat.mk_or(neg_pos,
                           sat.mk_or(sat.mk_and(both_pos, mag_lt_ab),
                                     sat.mk_and(both_neg, mag_lt_ba)));
    return sat.mk_and(CDCLSolver::neg(any_nan),
                      sat.mk_and(CDCLSolver::neg(both_zero), raw_lt));
}

void blast_quiet_copy(CDCLSolver& sat, const std::vector<Lit>& bx, uint32_t w, Lit nan_x, std::vector<Lit>& out) {
    uint32_t qbit = fp_mant_bits(w) - 1;
    for (uint32_t i = 0; i < w; ++i) {
        out[i] = (i == qbit) ? sat.mk_or(bx[i], nan_x) : bx[i];
    }
}

void blast_scale_two(CDCLSolver& sat, const std::vector<Lit>& bx, uint32_t w, std::vector<Lit>& out) {
    uint32_t mb = fp_mant_bits(w);
    Lit exp_ones = is_exp_all_ones(sat, bx, w);
    Lit exp_zeros = is_exp_all_zeros(sat, bx, w);
    Lit exp_ovf = is_exp_max_minus_one(sat, bx, w);
    Lit nan_x = is_nan(sat, bx, w);

    std::vector<Lit> norm_bits(w, sat.false_lit());
    for (uint32_t i = 0; i < mb; ++i) norm_bits[i] = bx[i];
    Lit carry = sat.true_lit();
    for (uint32_t i = mb; i + 1 < w; ++i) {
        norm_bits[i] = sat.mk_xor(bx[i], carry);
        carry = sat.mk_and(bx[i], carry);
    }

    std::vector<Lit> sub_bits(w, sat.false_lit());
    for (uint32_t i = 1; i + 1 < w; ++i) {
        sub_bits[i] = bx[i - 1];
    }

    std::vector<Lit> inf_nan_bits(w, sat.false_lit());
    for (uint32_t i = 0; i < mb; ++i) {
        Lit m_bit = (i == mb - 1) ? sat.mk_or(bx[i], nan_x) : bx[i];
        inf_nan_bits[i] = sat.mk_and(exp_ones, m_bit);
    }
    for (uint32_t i = mb; i + 1 < w; ++i) {
        inf_nan_bits[i] = sat.true_lit();
    }

    Lit use_inf_nan = sat.mk_or(exp_ones, exp_ovf);
    for (uint32_t i = 0; i + 1 < w; ++i) {
        out[i] = sat.mk_ite(use_inf_nan, inf_nan_bits[i],
                            sat.mk_ite(exp_zeros, sub_bits[i], norm_bits[i]));
    }
    out[w - 1] = bx[w - 1];
}

constexpr bool is_const_pos_zero(const BVNode& n) noexcept {
    return n.op == BVOp::Const && (n.width == 32 || n.width == 64) && n.imm == 0;
}

constexpr bool is_const_neg_zero(const BVNode& n) noexcept {
    return n.op == BVOp::Const &&
           ((n.width == 32 && n.imm == 0x80000000ULL) ||
            (n.width == 64 && n.imm == 0x8000000000000000ULL));
}

constexpr bool is_const_pos_one(const BVNode& n) noexcept {
    return n.op == BVOp::Const &&
           ((n.width == 32 && n.imm == 0x3F800000ULL) ||
            (n.width == 64 && n.imm == 0x3FF0000000000000ULL));
}

constexpr bool is_const_neg_one(const BVNode& n) noexcept {
    return n.op == BVOp::Const &&
           ((n.width == 32 && n.imm == 0xBF800000ULL) ||
            (n.width == 64 && n.imm == 0xBFF0000000000000ULL));
}

constexpr bool is_const_pos_two(const BVNode& n) noexcept {
    return n.op == BVOp::Const &&
           ((n.width == 32 && n.imm == 0x40000000ULL) ||
            (n.width == 64 && n.imm == 0x4000000000000000ULL));
}

void blast_twos_neg(CDCLSolver& sat, const std::vector<Lit>& a, std::vector<Lit>& out) {
    const size_t n = a.size();
    out.resize(n);
    Lit carry = sat.true_lit();
    for (size_t i = 0; i < n; ++i) {
        Lit inv = CDCLSolver::neg(a[i]);
        out[i] = sat.mk_xor(inv, carry);
        carry = sat.mk_and(inv, carry);
    }
}

Lit blast_eq_const_bits(CDCLSolver& sat, const std::vector<Lit>& b, size_t lo, size_t len, uint64_t val) {
    Lit acc = sat.true_lit();
    for (size_t i = 0; i < len; ++i) {
        Lit bit = b[lo + i];
        acc = sat.mk_and(acc, ((val >> i) & 1ULL) ? bit : CDCLSolver::neg(bit));
    }
    return acc;
}

Lit blast_ult_const_bits(CDCLSolver& sat, const std::vector<Lit>& b, size_t lo, size_t len, uint64_t c) {
    // Unsigned b[lo..lo+len-1] < c: compute borrow out of (b - c).
    Lit carry = sat.true_lit();
    for (size_t i = 0; i < len; ++i) {
        Lit ai = b[lo + i];
        Lit nbi = ((c >> i) & 1ULL) ? sat.false_lit() : sat.true_lit();
        Lit axb = sat.mk_xor(ai, nbi);
        Lit ab = sat.mk_and(ai, nbi);
        Lit c_axb = sat.mk_and(carry, axb);
        carry = sat.mk_or(ab, c_axb);
    }
    return CDCLSolver::neg(carry);
}

// Exact IEEE-754 double conversion from a <=52-bit signed two's-complement integer.
// Every <=52-bit signed integer has magnitude <= 2^51, which fits in f64's 52-bit
// mantissa with zero rounding and exact +0.0 for zero.
void blast_sitofp_signed_to_f64(CDCLSolver& sat, const std::vector<Lit>& ba, uint32_t eff_w, std::vector<Lit>& out) {
    const uint32_t nw = eff_w;
    std::vector<Lit> x(nw);
    for (uint32_t i = 0; i < nw; ++i) x[i] = ba[i];
    Lit sign = x[nw - 1];
    std::vector<Lit> neg_x;
    blast_twos_neg(sat, x, neg_x);
    std::vector<Lit> mag(nw);
    for (uint32_t i = 0; i < nw; ++i) {
        mag[i] = sat.mk_ite(sign, neg_x[i], x[i]);
    }

    // Mutually exclusive MSB one-hot indicators `is_msb[k]` for k = nw-1 down to 0.
    std::vector<Lit> is_msb(nw, sat.false_lit());
    Lit higher_any = sat.false_lit();
    for (int k = static_cast<int>(nw) - 1; k >= 0; --k) {
        const size_t ku = static_cast<size_t>(k);
        is_msb[ku] = sat.mk_and(mag[ku], CDCLSolver::neg(higher_any));
        higher_any = sat.mk_or(higher_any, mag[ku]);
    }

    out.assign(64, sat.false_lit());
    out[63] = sign; // For mag == 0, x == 0 so sign == 0 (+0.0).
    for (uint32_t k = 0; k < nw; ++k) {
        const uint32_t exp_val = 1023u + k;
        Lit mk = is_msb[k];
        for (uint32_t eb = 0; eb < 11; ++eb) {
            if ((exp_val >> eb) & 1u) {
                out[52u + eb] = sat.mk_or(out[52u + eb], mk);
            }
        }
        // Place mag[k-1 .. 0] into out[51 .. 52-k] (valid for all k <= 51).
        for (uint32_t b = 0; b < k; ++b) {
            const uint32_t dst = 52u - k + b;
            out[dst] = sat.mk_or(out[dst], sat.mk_and(mk, mag[b]));
        }
    }
}

void blast_ripple_add_sub(CDCLSolver& sat, const std::vector<Lit>& a, const std::vector<Lit>& b,
                          bool is_sub, std::vector<Lit>& out) {
    const size_t n = a.size();
    out.resize(n);
    Lit carry = is_sub ? sat.true_lit() : sat.false_lit();
    for (size_t i = 0; i < n; ++i) {
        Lit bi = is_sub ? CDCLSolver::neg(b[i]) : b[i];
        Lit axb = sat.mk_xor(a[i], bi);
        out[i] = sat.mk_xor(axb, carry);
        carry = sat.mk_or(sat.mk_and(a[i], bi), sat.mk_and(carry, axb));
    }
}

// Extract an exact signed integer bit-vector (width <= 51) from an f64 BVNode
// when it is guaranteed to represent an exact integer in [-2^50, 2^50] (never NaN,
// never -0.0). Also peels NaN-canonicalization ITEs `ite(f != f, qNaN, x)` and
// `ite(f == f, x, qNaN)` because exact finite integers are never NaN.
bool try_extract_exact_int_from_f64(
    CDCLSolver& sat,
    const std::vector<BVNode>& nodes,
    const std::vector<std::vector<Lit>>& bits,
    BVNodeId id,
    std::vector<Lit>& out_bits,
    int depth = 10,
    bool allow_neg_zero = false
) {
    if (depth < 0 || id >= nodes.size()) return false;
    const BVNode& n = nodes[id];
    if (n.width != 64) return false;
    auto sext_to = [](const std::vector<Lit>& src, size_t w) {
        std::vector<Lit> r(w);
        for (size_t i = 0; i < w; ++i) r[i] = (i < src.size()) ? src[i] : src.back();
        return r;
    };
    if (n.op == BVOp::Ite && n.a < nodes.size() && !bits[n.a].empty()) {
        // Peel box_f64_bits: ite(FNe(x, x), _, x) or ite(FEq(x, x), x, _).
        const BVNode& cn = nodes[n.a];
        if (cn.op == BVOp::FNe && cn.a == cn.b && cn.a == n.c) {
            return try_extract_exact_int_from_f64(sat, nodes, bits, n.c, out_bits, depth - 1, allow_neg_zero);
        }
        if (cn.op == BVOp::FEq && cn.a == cn.b && cn.a == n.b) {
            return try_extract_exact_int_from_f64(sat, nodes, bits, n.b, out_bits, depth - 1, allow_neg_zero);
        }
        std::vector<Lit> tb, tc;
        if (try_extract_exact_int_from_f64(sat, nodes, bits, n.b, tb, depth - 1, allow_neg_zero) &&
            try_extract_exact_int_from_f64(sat, nodes, bits, n.c, tc, depth - 1, allow_neg_zero)) {
            const size_t mw = std::max(tb.size(), tc.size());
            tb = sext_to(tb, mw);
            tc = sext_to(tc, mw);
            Lit cond = sat.false_lit();
            for (Lit l : bits[n.a]) cond = sat.mk_or(cond, l);
            out_bits.resize(mw);
            for (size_t i = 0; i < mw; ++i) out_bits[i] = sat.mk_ite(cond, tb[i], tc[i]);
            return true;
        }
        return false;
    }
    if (n.op == BVOp::Const) {
        if (n.imm == 0x8000000000000000ULL) return false; // Exclude -0.0!
        double d = 0.0;
        std::memcpy(&d, &n.imm, sizeof(double));
        if (!std::isfinite(d) || std::trunc(d) != d || d < -2147483648.0 || d > 2147483647.0) {
            return false;
        }
        const uint32_t u = static_cast<uint32_t>(static_cast<int32_t>(d));
        out_bits.resize(32);
        for (uint32_t i = 0; i < 32; ++i) {
            out_bits[i] = ((u >> i) & 1u) ? sat.true_lit() : sat.false_lit();
        }
        return true;
    }
    if (n.op == BVOp::SiToFp && n.a < nodes.size()) {
        const auto& ba = bits[n.a];
        if (!ba.empty() && ba.size() <= 50) {
            out_bits = ba;
            return true;
        }
        const BVNode& ch = nodes[n.a];
        if (ba.size() == 64 && ch.op == BVOp::SExt &&
            ch.a < nodes.size() && nodes[ch.a].width > 0 && nodes[ch.a].width <= 50) {
            out_bits.assign(ba.begin(), ba.begin() + nodes[ch.a].width);
            return true;
        }
        if (ba.size() == 64 && ch.op == BVOp::ZExt &&
            ch.a < nodes.size() && nodes[ch.a].width > 0 && nodes[ch.a].width <= 49) {
            out_bits.assign(ba.begin(), ba.begin() + nodes[ch.a].width);
            out_bits.push_back(sat.false_lit());
            return true;
        }
        return false;
    }
    if (allow_neg_zero && n.op == BVOp::FNeg && n.a < nodes.size()) {
        std::vector<Lit> ta;
        if (try_extract_exact_int_from_f64(sat, nodes, bits, n.a, ta, depth - 1, true) && ta.size() <= 50) {
            ta = sext_to(ta, ta.size() + 1);
            std::vector<Lit> zero(ta.size(), sat.false_lit());
            blast_ripple_add_sub(sat, zero, ta, /*is_sub=*/true, out_bits);
            return true;
        }
        return false;
    }
    if (n.op == BVOp::FAdd || n.op == BVOp::FSub) {
        std::vector<Lit> ta, tb;
        if (try_extract_exact_int_from_f64(sat, nodes, bits, n.a, ta, depth - 1, allow_neg_zero) &&
            try_extract_exact_int_from_f64(sat, nodes, bits, n.b, tb, depth - 1, allow_neg_zero)) {
            const size_t rw = std::max(ta.size(), tb.size()) + 1;
            if (rw <= 51) {
                ta = sext_to(ta, rw);
                tb = sext_to(tb, rw);
                blast_ripple_add_sub(sat, ta, tb, n.op == BVOp::FSub, out_bits);
                return true;
            }
        }
    }
    return false;
}

// Exact IEEE-754 f64 -> signed i32/i64 truncation matching BVContext::eval_concrete:
// NaN/Inf -> 0; |d| < 1.0 -> 0; d <= INT_MIN -> INT_MIN; d >= INT_MAX -> INT_MAX.
void blast_fptosi_f64(CDCLSolver& sat, const std::vector<Lit>& ba, uint32_t w, std::vector<Lit>& out) {
    Lit sign = ba[63];
    Lit exp_all_ones = is_exp_all_ones(sat, ba, 64);
    const uint32_t max_exp = (w == 32) ? 1054u : 1086u;
    Lit exp_ge_max = CDCLSolver::neg(blast_ult_const_bits(sat, ba, 52, 11, max_exp));

    std::vector<Lit> sig(53);
    for (uint32_t i = 0; i < 52; ++i) sig[i] = ba[i];
    sig[52] = sat.true_lit();

    std::vector<Lit> mag(w, sat.false_lit());
    for (uint32_t e = 1023u; e < max_exp; ++e) {
        Lit is_e = blast_eq_const_bits(sat, ba, 52, 11, e);
        if (e <= 1075u) {
            const uint32_t rsh = 1075u - e;
            for (uint32_t j = 0; j < w && (j + rsh) < 53u; ++j) {
                mag[j] = sat.mk_or(mag[j], sat.mk_and(is_e, sig[j + rsh]));
            }
        } else {
            const uint32_t lsh = e - 1075u;
            for (uint32_t j = lsh; j < w && (j - lsh) < 53u; ++j) {
                mag[j] = sat.mk_or(mag[j], sat.mk_and(is_e, sig[j - lsh]));
            }
        }
    }

    std::vector<Lit> neg_mag;
    blast_twos_neg(sat, mag, neg_mag);

    out.resize(w);
    for (uint32_t j = 0; j < w; ++j) {
        Lit signed_j = sat.mk_ite(sign, neg_mag[j], mag[j]);
        Lit sat_j = (j + 1 == w) ? sign : CDCLSolver::neg(sign);
        Lit finite_j = sat.mk_ite(exp_ge_max, sat_j, signed_j);
        out[j] = sat.mk_and(CDCLSolver::neg(exp_all_ones), finite_j);
    }
}

} // namespace

bool blast_fp_node(
    CDCLSolver& sat,
    const BVContext& ctx,
    const BVNode& n,
    const std::vector<std::vector<CDCLSolver::Lit>>& bits,
    std::vector<CDCLSolver::Lit>& out
) {
    const auto& nodes = ctx.nodes();
    const uint32_t w = n.width;

    switch (n.op) {
        case BVOp::FAbs: {
            if (w != 32 && w != 64) return false;
            const auto& ba = bits[n.a];
            if (ba.size() != w) return false;
            for (uint32_t i = 0; i + 1 < w; ++i) out[i] = ba[i];
            out[w - 1] = sat.false_lit();
            return true;
        }

        case BVOp::FNeg: {
            if (w != 32 && w != 64) return false;
            const auto& ba = bits[n.a];
            if (ba.size() != w) return false;
            for (uint32_t i = 0; i + 1 < w; ++i) out[i] = ba[i];
            out[w - 1] = CDCLSolver::neg(ba[w - 1]);
            return true;
        }

        case BVOp::FEq:
        case BVOp::FNe:
        case BVOp::FLt:
        case BVOp::FLe:
        case BVOp::FGt:
        case BVOp::FGe: {
            const auto& ba = bits[n.a];
            const auto& bb = bits[n.b];
            const uint32_t aw = static_cast<uint32_t>(ba.size());
            if ((aw != 32 && aw != 64) || bb.size() != aw) return false;

            Lit nan_a = is_nan(sat, ba, aw);
            Lit nan_b = is_nan(sat, bb, aw);
            Lit any_nan = sat.mk_or(nan_a, nan_b);
            Lit both_zero = sat.mk_and(is_zero(sat, ba, aw), is_zero(sat, bb, aw));
            Lit same_sign = CDCLSolver::neg(sat.mk_xor(ba[aw - 1], bb[aw - 1]));
            Lit mag_eq = blast_mag_eq(sat, ba, bb, aw);
            Lit full_eq = sat.mk_or(both_zero, sat.mk_and(same_sign, mag_eq));

            if (n.op == BVOp::FEq) {
                out[0] = sat.mk_and(CDCLSolver::neg(any_nan), full_eq);
            } else if (n.op == BVOp::FNe) {
                out[0] = sat.mk_or(any_nan, CDCLSolver::neg(full_eq));
            } else if (n.op == BVOp::FLt) {
                out[0] = blast_fp_lt(sat, ba, bb, aw, any_nan, both_zero);
            } else if (n.op == BVOp::FLe) {
                Lit lt = blast_fp_lt(sat, ba, bb, aw, any_nan, both_zero);
                out[0] = sat.mk_and(CDCLSolver::neg(any_nan), sat.mk_or(lt, full_eq));
            } else if (n.op == BVOp::FGt) {
                out[0] = blast_fp_lt(sat, bb, ba, aw, any_nan, both_zero);
            } else {
                Lit gt = blast_fp_lt(sat, bb, ba, aw, any_nan, both_zero);
                out[0] = sat.mk_and(CDCLSolver::neg(any_nan), sat.mk_or(gt, full_eq));
            }
            return true;
        }

        case BVOp::FMin:
        case BVOp::FMax: {
            if (w != 32 && w != 64) return false;
            const auto& ba = bits[n.a];
            const auto& bb = bits[n.b];
            if (ba.size() != w || bb.size() != w) return false;

            Lit nan_a = is_nan(sat, ba, w);
            Lit nan_b = is_nan(sat, bb, w);
            Lit any_nan = sat.mk_or(nan_a, nan_b);
            Lit both_nan = sat.mk_and(nan_a, nan_b);
            Lit both_zero = sat.mk_and(is_zero(sat, ba, w), is_zero(sat, bb, w));
            Lit pick_a = (n.op == BVOp::FMin)
                ? blast_fp_lt(sat, ba, bb, w, any_nan, both_zero)
                : blast_fp_lt(sat, bb, ba, w, any_nan, both_zero);

            uint32_t qbit = fp_mant_bits(w) - 1;
            for (uint32_t i = 0; i < w; ++i) {
                Lit ord_i = sat.mk_ite(pick_a, ba[i], bb[i]);
                Lit zero_i = sat.false_lit();
                if (i == w - 1) {
                    zero_i = (n.op == BVOp::FMin)
                        ? sat.mk_or(ba[w - 1], bb[w - 1])
                        : sat.mk_and(ba[w - 1], bb[w - 1]);
                }
                Lit non_nan_i = sat.mk_ite(both_zero, zero_i, ord_i);
                Lit qa_i = (i == qbit) ? sat.true_lit() : ba[i];
                out[i] = sat.mk_ite(both_nan, qa_i,
                                    sat.mk_ite(nan_a, bb[i],
                                               sat.mk_ite(nan_b, ba[i], non_nan_i)));
            }
            return true;
        }

        case BVOp::FpExt: {
            const auto& ba = bits[n.a];
            if (ba.size() != 32 || w != 64) return false;
            Lit exp_ones = is_exp_all_ones(sat, ba, 32);
            Lit exp_zeros = is_exp_all_zeros(sat, ba, 32);
            Lit nan_a = is_nan(sat, ba, 32);

            std::vector<Lit> norm_bits(64, sat.false_lit());
            for (uint32_t i = 0; i < 23; ++i) norm_bits[29 + i] = ba[i];
            for (uint32_t i = 0; i < 7; ++i) norm_bits[52 + i] = ba[23 + i];
            Lit e7 = ba[30];
            norm_bits[59] = CDCLSolver::neg(e7);
            norm_bits[60] = CDCLSolver::neg(e7);
            norm_bits[61] = CDCLSolver::neg(e7);
            norm_bits[62] = e7;

            std::vector<Lit> inf_nan_bits(64, sat.false_lit());
            for (uint32_t i = 0; i < 22; ++i) inf_nan_bits[29 + i] = ba[i];
            inf_nan_bits[51] = sat.mk_or(ba[22], nan_a);
            for (uint32_t i = 52; i < 63; ++i) inf_nan_bits[i] = sat.true_lit();

            std::vector<Lit> sub_bits(64, sat.false_lit());
            for (uint32_t bit = 0; bit < 23; ++bit) {
                Lit b_lit = ba[bit];
                if (b_lit == sat.false_lit()) continue;
                uint64_t exp11 = 874ULL + bit;
                for (uint32_t j = 0; j < 63; ++j) {
                    Lit cand_j = sat.false_lit();
                    if (j >= 52) {
                        cand_j = ((exp11 >> (j - 52)) & 1ULL) ? sat.true_lit() : sat.false_lit();
                    } else if (j >= 52 - bit) {
                        cand_j = ba[j - (52 - bit)];
                    }
                    sub_bits[j] = sat.mk_ite(b_lit, cand_j, sub_bits[j]);
                }
            }

            for (uint32_t j = 0; j < 63; ++j) {
                out[j] = sat.mk_ite(exp_ones, inf_nan_bits[j],
                                    sat.mk_ite(exp_zeros, sub_bits[j], norm_bits[j]));
            }
            out[63] = ba[31];
            return true;
        }

        case BVOp::FAdd: {
            if (w != 32 && w != 64) return false;
            if (bits[n.a].size() != w || bits[n.b].size() != w) return false;
            const BVNode& na = nodes[n.a];
            const BVNode& nb = nodes[n.b];
            if (n.a == n.b) {
                blast_scale_two(sat, bits[n.a], w, out);
                return true;
            }
            if (is_const_pos_zero(nb) || is_const_pos_zero(na)) {
                const auto& bx = is_const_pos_zero(nb) ? bits[n.a] : bits[n.b];
                Lit nan_x = is_nan(sat, bx, w);
                Lit zero_x = is_zero(sat, bx, w);
                blast_quiet_copy(sat, bx, w, nan_x, out);
                out[w - 1] = sat.mk_and(CDCLSolver::neg(zero_x), bx[w - 1]);
                return true;
            }
            if (is_const_neg_zero(nb) || is_const_neg_zero(na)) {
                const auto& bx = is_const_neg_zero(nb) ? bits[n.a] : bits[n.b];
                Lit nan_x = is_nan(sat, bx, w);
                blast_quiet_copy(sat, bx, w, nan_x, out);
                return true;
            }
            if (w == 64) {
                std::vector<Lit> ia, ib;
                if (try_extract_exact_int_from_f64(sat, nodes, bits, n.a, ia) &&
                    try_extract_exact_int_from_f64(sat, nodes, bits, n.b, ib)) {
                    const size_t rw = std::max(ia.size(), ib.size()) + 1;
                    if (rw <= 52) {
                        std::vector<Lit> a_ext(rw), b_ext(rw), sum_w;
                        for (size_t i = 0; i < rw; ++i) {
                            a_ext[i] = (i < ia.size()) ? ia[i] : ia.back();
                            b_ext[i] = (i < ib.size()) ? ib[i] : ib.back();
                        }
                        blast_ripple_add_sub(sat, a_ext, b_ext, /*is_sub=*/false, sum_w);
                        blast_sitofp_signed_to_f64(sat, sum_w, static_cast<uint32_t>(rw), out);
                        return true;
                    }
                }
            }
            return false;
        }

        case BVOp::FSub: {
            if (w != 32 && w != 64) return false;
            if (bits[n.a].size() != w || bits[n.b].size() != w) return false;
            const BVNode& na = nodes[n.a];
            const BVNode& nb = nodes[n.b];
            if (is_const_pos_zero(nb)) {
                const auto& bx = bits[n.a];
                Lit nan_x = is_nan(sat, bx, w);
                blast_quiet_copy(sat, bx, w, nan_x, out);
                return true;
            }
            if (is_const_neg_zero(nb)) {
                const auto& bx = bits[n.a];
                Lit nan_x = is_nan(sat, bx, w);
                Lit zero_x = is_zero(sat, bx, w);
                blast_quiet_copy(sat, bx, w, nan_x, out);
                out[w - 1] = sat.mk_and(CDCLSolver::neg(zero_x), bx[w - 1]);
                return true;
            }
            if (is_const_neg_zero(na)) {
                const auto& bx = bits[n.b];
                Lit nan_x = is_nan(sat, bx, w);
                blast_quiet_copy(sat, bx, w, nan_x, out);
                out[w - 1] = sat.mk_ite(nan_x, bx[w - 1], CDCLSolver::neg(bx[w - 1]));
                return true;
            }
            if (is_const_pos_zero(na)) {
                const auto& bx = bits[n.b];
                Lit nan_x = is_nan(sat, bx, w);
                Lit zero_x = is_zero(sat, bx, w);
                blast_quiet_copy(sat, bx, w, nan_x, out);
                out[w - 1] = sat.mk_ite(nan_x, bx[w - 1],
                                        sat.mk_and(CDCLSolver::neg(zero_x), CDCLSolver::neg(bx[w - 1])));
                return true;
            }
            if (w == 64) {
                std::vector<Lit> ia, ib;
                if (try_extract_exact_int_from_f64(sat, nodes, bits, n.a, ia) &&
                    try_extract_exact_int_from_f64(sat, nodes, bits, n.b, ib)) {
                    const size_t rw = std::max(ia.size(), ib.size()) + 1;
                    if (rw <= 52) {
                        std::vector<Lit> a_ext(rw), b_ext(rw), diff_w;
                        for (size_t i = 0; i < rw; ++i) {
                            a_ext[i] = (i < ia.size()) ? ia[i] : ia.back();
                            b_ext[i] = (i < ib.size()) ? ib[i] : ib.back();
                        }
                        blast_ripple_add_sub(sat, a_ext, b_ext, /*is_sub=*/true, diff_w);
                        blast_sitofp_signed_to_f64(sat, diff_w, static_cast<uint32_t>(rw), out);
                        return true;
                    }
                }
            }
            return false;
        }

        case BVOp::FMul: {
            if (w != 32 && w != 64) return false;
            if (bits[n.a].size() != w || bits[n.b].size() != w) return false;
            const BVNode& na = nodes[n.a];
            const BVNode& nb = nodes[n.b];
            if (is_const_pos_one(nb) || is_const_pos_one(na)) {
                const auto& bx = is_const_pos_one(nb) ? bits[n.a] : bits[n.b];
                Lit nan_x = is_nan(sat, bx, w);
                blast_quiet_copy(sat, bx, w, nan_x, out);
                return true;
            }
            if (is_const_neg_one(nb) || is_const_neg_one(na)) {
                const auto& bx = is_const_neg_one(nb) ? bits[n.a] : bits[n.b];
                Lit nan_x = is_nan(sat, bx, w);
                blast_quiet_copy(sat, bx, w, nan_x, out);
                out[w - 1] = sat.mk_ite(nan_x, bx[w - 1], CDCLSolver::neg(bx[w - 1]));
                return true;
            }
            if (is_const_pos_two(nb) || is_const_pos_two(na)) {
                const auto& bx = is_const_pos_two(nb) ? bits[n.a] : bits[n.b];
                blast_scale_two(sat, bx, w, out);
                return true;
            }
            return false;
        }

        case BVOp::SiToFp: {
            if (w != 64) return false;
            const auto& ba = bits[n.a];
            if (ba.empty()) return false;
            if (ba.size() <= 52) {
                blast_sitofp_signed_to_f64(sat, ba, static_cast<uint32_t>(ba.size()), out);
                return true;
            }
            const BVNode& child = nodes[n.a];
            if (ba.size() == 64 && child.op == BVOp::SExt &&
                child.a < nodes.size() && nodes[child.a].width > 0 && nodes[child.a].width <= 52) {
                blast_sitofp_signed_to_f64(sat, ba, nodes[child.a].width, out);
                return true;
            }
            if (ba.size() == 64 && child.op == BVOp::ZExt &&
                child.a < nodes.size() && nodes[child.a].width > 0 && nodes[child.a].width <= 51) {
                std::vector<Lit> zbits(ba.begin(), ba.begin() + nodes[child.a].width);
                zbits.push_back(sat.false_lit());
                blast_sitofp_signed_to_f64(sat, zbits, nodes[child.a].width + 1u, out);
                return true;
            }
            return false;
        }

        case BVOp::FpToSi: {
            if (w != 32 && w != 64) return false;
            const auto& ba = bits[n.a];
            if (ba.size() != 64) return false;
            // Exact fast-path: FpToSi of any exact signed integer f64 (width <= 51)
            // fits cleanly in i64 (or clamps to [INT32_MIN, INT32_MAX] when w == 32).
            std::vector<Lit> iv;
            if (try_extract_exact_int_from_f64(sat, nodes, bits, n.a, iv, 12, /*allow_neg_zero=*/true)) {
                out.resize(w);
                if (w == 64 || iv.size() <= 32) {
                    for (uint32_t i = 0; i < w; ++i) {
                        out[i] = (i < iv.size()) ? iv[i] : iv.back();
                    }
                } else {
                    Lit sign = iv.back();
                    Lit any_hi = sat.false_lit();
                    Lit any_not_hi = sat.false_lit();
                    for (size_t i = 31; i + 1 < iv.size(); ++i) {
                        any_hi = sat.mk_or(any_hi, iv[i]);
                        any_not_hi = sat.mk_or(any_not_hi, CDCLSolver::neg(iv[i]));
                    }
                    Lit too_hi = sat.mk_and(CDCLSolver::neg(sign), any_hi);
                    Lit too_lo = sat.mk_and(sign, any_not_hi);
                    for (uint32_t i = 0; i < 32; ++i) {
                        Lit hi_bit = (i == 31) ? sat.false_lit() : sat.true_lit();
                        Lit lo_bit = (i == 31) ? sat.true_lit() : sat.false_lit();
                        out[i] = sat.mk_ite(too_hi, hi_bit, sat.mk_ite(too_lo, lo_bit, iv[i]));
                    }
                }
                return true;
            }
            blast_fptosi_f64(sat, ba, w, out);
            return true;
        }

        default:
            return false;
    }
}

} // namespace brass::verify
