#include "bv_blast_fp.hpp"
#include "bv_blast_fp_int.hpp"
#include <algorithm>

namespace brass::verify {

namespace {

using Lit = CDCLSolver::Lit;
using namespace fp_blast_detail;

FpSpec spec_for_width(uint32_t w) noexcept {
    return (w == 32) ? kFp32Spec : kFp64Spec;
}

Lit is_exp_all_ones(CDCLSolver& sat, const std::vector<Lit>& b, FpSpec spec) {
    Lit acc = sat.true_lit();
    for (uint32_t i = spec.mant_bits; i + 1 < spec.width; ++i) {
        acc = sat.mk_and(acc, b[i]);
    }
    return acc;
}

Lit is_exp_all_zeros(CDCLSolver& sat, const std::vector<Lit>& b, FpSpec spec) {
    Lit acc = sat.true_lit();
    for (uint32_t i = spec.mant_bits; i + 1 < spec.width; ++i) {
        acc = sat.mk_and(acc, CDCLSolver::neg(b[i]));
    }
    return acc;
}

Lit is_exp_one(CDCLSolver& sat, const std::vector<Lit>& b, FpSpec spec) {
    Lit acc = b[spec.mant_bits];
    for (uint32_t i = spec.mant_bits + 1; i + 1 < spec.width; ++i) {
        acc = sat.mk_and(acc, CDCLSolver::neg(b[i]));
    }
    return acc;
}

Lit is_exp_max_minus_one(CDCLSolver& sat, const std::vector<Lit>& b, FpSpec spec) {
    Lit acc = CDCLSolver::neg(b[spec.mant_bits]);
    for (uint32_t i = spec.mant_bits + 1; i + 1 < spec.width; ++i) {
        acc = sat.mk_and(acc, b[i]);
    }
    return acc;
}

Lit is_mant_nonzero(CDCLSolver& sat, const std::vector<Lit>& b, FpSpec spec) {
    Lit acc = sat.false_lit();
    for (uint32_t i = 0; i < spec.mant_bits; ++i) {
        acc = sat.mk_or(acc, b[i]);
    }
    return acc;
}

Lit is_nan(CDCLSolver& sat, const std::vector<Lit>& b, FpSpec spec) {
    return sat.mk_and(is_exp_all_ones(sat, b, spec), is_mant_nonzero(sat, b, spec));
}

Lit is_zero(CDCLSolver& sat, const std::vector<Lit>& b, FpSpec spec) {
    Lit acc = sat.true_lit();
    for (uint32_t i = 0; i + 1 < spec.width; ++i) {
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

Lit blast_fp_lt_impl(CDCLSolver& sat, const std::vector<Lit>& a, const std::vector<Lit>& b,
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

void blast_quiet_copy(CDCLSolver& sat, const std::vector<Lit>& bx, FpSpec spec, Lit nan_x, std::vector<Lit>& out) {
    const uint32_t qbit = spec.mant_bits - 1;
    out.resize(spec.width);
    for (uint32_t i = 0; i < spec.width; ++i) {
        out[i] = (i == qbit) ? sat.mk_or(bx[i], nan_x) : bx[i];
    }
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

constexpr bool is_const_neg_two(const BVNode& n) noexcept {
    return n.op == BVOp::Const &&
           ((n.width == 32 && n.imm == 0xC0000000ULL) ||
            (n.width == 64 && n.imm == 0xC000000000000000ULL));
}

constexpr bool is_const_pos_half(const BVNode& n) noexcept {
    return n.op == BVOp::Const &&
           ((n.width == 32 && n.imm == 0x3F000000ULL) ||
            (n.width == 64 && n.imm == 0x3FE0000000000000ULL));
}

constexpr bool is_const_neg_half(const BVNode& n) noexcept {
    return n.op == BVOp::Const &&
           ((n.width == 32 && n.imm == 0xBF000000ULL) ||
            (n.width == 64 && n.imm == 0xBFE0000000000000ULL));
}

} // namespace

void blast_fp_scale_two(
    CDCLSolver& sat,
    const std::vector<Lit>& bx,
    FpSpec spec,
    bool negate_sign,
    std::vector<Lit>& out
) {
    const uint32_t w = spec.width;
    const uint32_t mb = spec.mant_bits;
    out.resize(w);

    Lit exp_ones = is_exp_all_ones(sat, bx, spec);
    Lit exp_zeros = is_exp_all_zeros(sat, bx, spec);
    Lit exp_ovf = is_exp_max_minus_one(sat, bx, spec);
    Lit nan_x = is_nan(sat, bx, spec);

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
    out[w - 1] = negate_sign ? sat.mk_ite(nan_x, bx[w - 1], CDCLSolver::neg(bx[w - 1])) : bx[w - 1];
}

void blast_fp_scale_half(
    CDCLSolver& sat,
    const std::vector<Lit>& bx,
    FpSpec spec,
    bool negate_sign,
    std::vector<Lit>& out
) {
    const uint32_t w = spec.width;
    const uint32_t mb = spec.mant_bits;
    out.resize(w);

    Lit exp_ones = is_exp_all_ones(sat, bx, spec);
    Lit exp_zeros = is_exp_all_zeros(sat, bx, spec);
    Lit exp_one = is_exp_one(sat, bx, spec);
    Lit nan_x = is_nan(sat, bx, spec);

    // Case 1: Inf or NaN -> quiet copy.
    std::vector<Lit> inf_nan_bits(w, sat.false_lit());
    for (uint32_t i = 0; i < mb; ++i) {
        inf_nan_bits[i] = (i == mb - 1) ? sat.mk_or(bx[i], nan_x) : bx[i];
    }
    for (uint32_t i = mb; i + 1 < w; ++i) inf_nan_bits[i] = sat.true_lit();

    // Case 2: Normal with exp >= 2 -> decrement exponent by 1, exact mantissa.
    std::vector<Lit> norm_bits(w, sat.false_lit());
    for (uint32_t i = 0; i < mb; ++i) norm_bits[i] = bx[i];
    Lit borrow = sat.true_lit();
    for (uint32_t i = mb; i + 1 < w; ++i) {
        norm_bits[i] = sat.mk_xor(bx[i], borrow);
        borrow = sat.mk_and(CDCLSolver::neg(bx[i]), borrow);
    }

    // Round-to-nearest-even carry when shifting right by 1 bit: tie (bx[0]==1, sticky==0)
    // rounds up iff the new LSB (bx[1]) is 1.
    Lit round_up = sat.mk_and(bx[0], bx[1]);

    // Case 3: Smallest normal (exp == 1) -> subnormal 0.1(m>>1) + round_up (may carry into exp[0]).
    std::vector<Lit> exp1_bits(w, sat.false_lit());
    {
        Lit carry = round_up;
        for (uint32_t i = 0; i < mb; ++i) {
            Lit shifted = (i + 1 < mb) ? bx[i + 1] : sat.true_lit();
            exp1_bits[i] = sat.mk_xor(shifted, carry);
            carry = sat.mk_and(shifted, carry);
        }
        exp1_bits[mb] = carry; // If mantissa was all-ones, rounds back up to exp=1, mant=0.
    }

    // Case 4: Subnormal or zero (exp == 0) -> (m >> 1) + round_up (never overflows mantissa).
    std::vector<Lit> sub_bits(w, sat.false_lit());
    {
        Lit carry = round_up;
        for (uint32_t i = 0; i < mb; ++i) {
            Lit shifted = (i + 1 < mb) ? bx[i + 1] : sat.false_lit();
            sub_bits[i] = sat.mk_xor(shifted, carry);
            carry = sat.mk_and(shifted, carry);
        }
    }

    for (uint32_t i = 0; i + 1 < w; ++i) {
        out[i] = sat.mk_ite(exp_ones, inf_nan_bits[i],
                            sat.mk_ite(exp_zeros, sub_bits[i],
                                       sat.mk_ite(exp_one, exp1_bits[i], norm_bits[i])));
    }
    out[w - 1] = negate_sign ? sat.mk_ite(nan_x, bx[w - 1], CDCLSolver::neg(bx[w - 1])) : bx[w - 1];
}

void blast_fp_sign_mag_to_fp(
    CDCLSolver& sat,
    Lit sign,
    const std::vector<Lit>& mag,
    FpSpec spec,
    std::vector<Lit>& out
) {
    const uint32_t nw = static_cast<uint32_t>(mag.size());
    const uint32_t mb = spec.mant_bits;
    const uint32_t eb = spec.width - 1u - mb;

    std::vector<Lit> is_msb(nw, sat.false_lit());
    Lit higher_any = sat.false_lit();
    for (int k = static_cast<int>(nw) - 1; k >= 0; --k) {
        const size_t ku = static_cast<size_t>(k);
        is_msb[ku] = sat.mk_and(mag[ku], CDCLSolver::neg(higher_any));
        higher_any = sat.mk_or(higher_any, mag[ku]);
    }

    out.assign(spec.width, sat.false_lit());
    out[spec.width - 1] = sign;
    for (uint32_t k = 0; k < nw; ++k) {
        const uint32_t exp_val = spec.exp_bias + k;
        Lit mk = is_msb[k];
        for (uint32_t i = 0; i < eb; ++i) {
            if ((exp_val >> i) & 1u) {
                out[mb + i] = sat.mk_or(out[mb + i], mk);
            }
        }
        // Place mag[k-1 .. 0] into out[mb-1 .. mb-k] (requires nw <= mb + 1, so k <= mb).
        for (uint32_t b = 0; b < k; ++b) {
            const uint32_t dst = mb - k + b;
            out[dst] = sat.mk_or(out[dst], sat.mk_and(mk, mag[b]));
        }
    }
}

void blast_fp_floor_ceil(
    CDCLSolver& sat,
    const std::vector<Lit>& ba,
    FpSpec spec,
    bool is_ceil,
    std::vector<Lit>& out
) {
    const uint32_t w = spec.width;
    const uint32_t m = spec.mant_bits;
    const uint32_t exp_bits = w - 1u - m;
    const uint32_t bias = spec.exp_bias;
    out.resize(w);

    auto exp_ult_const = [&](uint32_t c) -> Lit {
        // Unsigned compare: exp < c iff (exp + ~c + 1) produces carry_out == 0.
        Lit carry = sat.true_lit();
        for (uint32_t j = 0; j < exp_bits; ++j) {
            Lit ai = ba[m + j];
            Lit nci = (((c >> j) & 1u) != 0u) ? sat.false_lit() : sat.true_lit();
            Lit axb = sat.mk_xor(ai, nci);
            Lit ab = sat.mk_and(ai, nci);
            carry = sat.mk_or(ab, sat.mk_and(carry, axb));
        }
        return CDCLSolver::neg(carry);
    };
    auto exp_eq_const = [&](uint32_t c) -> Lit {
        Lit acc = sat.true_lit();
        for (uint32_t j = 0; j < exp_bits; ++j) {
            Lit ai = ba[m + j];
            Lit match = (((c >> j) & 1u) != 0u) ? ai : CDCLSolver::neg(ai);
            acc = sat.mk_and(acc, match);
        }
        return acc;
    };

    const Lit sign = ba[w - 1u];
    const Lit nan_a = is_nan(sat, ba, spec);
    const Lit zero_a = is_zero(sat, ba, spec);
    const Lit exp_lt_bias = exp_ult_const(bias);
    const Lit exp_ge_int = CDCLSolver::neg(exp_ult_const(bias + m));
    const Lit passthrough = sat.mk_or(zero_a, exp_ge_int);

    // 1. Mid-range (bias <= exp < bias + m): clear fractional bits and conditionally
    //    increment at the integer LSB position k = (bias + m) - exp.
    Lit any_frac = sat.false_lit();
    std::vector<Lit> trunc_m(m);
    std::vector<Lit> exp_eq_thresh(m);
    for (uint32_t i = 0; i < m; ++i) {
        const uint32_t thresh = bias + m - i;
        Lit is_frac = exp_ult_const(thresh);
        any_frac = sat.mk_or(any_frac, sat.mk_and(is_frac, ba[i]));
        trunc_m[i] = sat.mk_and(CDCLSolver::neg(is_frac), ba[i]);
        exp_eq_thresh[i] = exp_eq_const(thresh);
    }
    const Lit dir_round = is_ceil ? CDCLSolver::neg(sign) : sign;
    const Lit inc = sat.mk_and(any_frac, dir_round);

    std::vector<Lit> mid(w);
    Lit carry = sat.false_lit();
    for (uint32_t i = 0; i < m; ++i) {
        Lit add_bit = sat.mk_and(inc, exp_eq_thresh[i]);
        Lit axb = sat.mk_xor(trunc_m[i], add_bit);
        mid[i] = sat.mk_xor(axb, carry);
        carry = sat.mk_or(sat.mk_and(trunc_m[i], add_bit), sat.mk_and(carry, axb));
    }
    const Lit exp_eq_bias = exp_eq_const(bias);
    for (uint32_t j = 0; j < exp_bits; ++j) {
        Lit ai = ba[m + j];
        Lit add_bit = (j == 0u) ? sat.mk_and(inc, exp_eq_bias) : sat.false_lit();
        Lit axb = sat.mk_xor(ai, add_bit);
        mid[m + j] = sat.mk_xor(axb, carry);
        carry = sat.mk_or(sat.mk_and(ai, add_bit), sat.mk_and(carry, axb));
    }
    mid[w - 1u] = sign;

    // 2. Sub-unit (0 < |x| < 1): floor -> sign ? -1.0 : +0.0; ceil -> sign ? -0.0 : +1.0.
    //    In all 4 cases sign is preserved, mantissa is 0, and exp = dir_round ? bias : 0.
    const uint32_t qbit = m - 1u;
    for (uint32_t i = 0; i < w; ++i) {
        Lit sub_i = sat.false_lit();
        if (i == w - 1u) {
            sub_i = sign;
        } else if (i >= m) {
            const uint32_t j = i - m;
            sub_i = (((bias >> j) & 1u) != 0u) ? dir_round : sat.false_lit();
        }
        Lit non_nan = sat.mk_ite(passthrough, ba[i], sat.mk_ite(exp_lt_bias, sub_i, mid[i]));
        Lit qnan_i = (i == qbit) ? sat.true_lit() : ba[i];
        out[i] = sat.mk_ite(nan_a, qnan_i, non_nan);
    }
}

void blast_fp_trunc(
    CDCLSolver& sat,
    const std::vector<Lit>& ba,
    FpSpec spec,
    std::vector<Lit>& out
) {
    const uint32_t w = spec.width;
    const uint32_t m = spec.mant_bits;
    const uint32_t exp_bits = w - 1u - m;
    const uint32_t bias = spec.exp_bias;
    out.resize(w);

    auto exp_ult_const = [&](uint32_t c) -> Lit {
        Lit carry = sat.true_lit();
        for (uint32_t j = 0; j < exp_bits; ++j) {
            Lit ai = ba[m + j];
            Lit nci = (((c >> j) & 1u) != 0u) ? sat.false_lit() : sat.true_lit();
            Lit axb = sat.mk_xor(ai, nci);
            Lit ab = sat.mk_and(ai, nci);
            carry = sat.mk_or(ab, sat.mk_and(carry, axb));
        }
        return CDCLSolver::neg(carry);
    };

    const Lit sign = ba[w - 1u];
    const Lit nan_a = is_nan(sat, ba, spec);
    const Lit zero_a = is_zero(sat, ba, spec);
    const Lit exp_lt_bias = exp_ult_const(bias);
    const Lit exp_ge_int = CDCLSolver::neg(exp_ult_const(bias + m));
    const Lit passthrough = sat.mk_or(zero_a, exp_ge_int);

    const uint32_t qbit = m - 1u;
    for (uint32_t i = 0; i < w; ++i) {
        Lit mid_i = ba[i];
        if (i < m) {
            Lit is_frac = exp_ult_const(bias + m - i);
            mid_i = sat.mk_and(CDCLSolver::neg(is_frac), ba[i]);
        }
        Lit sub_i = (i == w - 1u) ? sign : sat.false_lit();
        Lit non_nan = sat.mk_ite(passthrough, ba[i], sat.mk_ite(exp_lt_bias, sub_i, mid_i));
        Lit qnan_i = (i == qbit) ? sat.true_lit() : ba[i];
        out[i] = sat.mk_ite(nan_a, qnan_i, non_nan);
    }
}

void blast_fp_round(
    CDCLSolver& sat,
    const std::vector<Lit>& ba,
    FpSpec spec,
    std::vector<Lit>& out
) {
    const uint32_t w = spec.width;
    const uint32_t m = spec.mant_bits;
    const uint32_t exp_bits = w - 1u - m;
    const uint32_t bias = spec.exp_bias;
    out.resize(w);

    auto exp_ult_const = [&](uint32_t c) -> Lit {
        Lit carry = sat.true_lit();
        for (uint32_t j = 0; j < exp_bits; ++j) {
            Lit ai = ba[m + j];
            Lit nci = (((c >> j) & 1u) != 0u) ? sat.false_lit() : sat.true_lit();
            Lit axb = sat.mk_xor(ai, nci);
            Lit ab = sat.mk_and(ai, nci);
            carry = sat.mk_or(ab, sat.mk_and(carry, axb));
        }
        return CDCLSolver::neg(carry);
    };
    auto exp_eq_const = [&](uint32_t c) -> Lit {
        Lit acc = sat.true_lit();
        for (uint32_t j = 0; j < exp_bits; ++j) {
            Lit ai = ba[m + j];
            Lit match = (((c >> j) & 1u) != 0u) ? ai : CDCLSolver::neg(ai);
            acc = sat.mk_and(acc, match);
        }
        return acc;
    };

    const Lit sign = ba[w - 1u];
    const Lit nan_a = is_nan(sat, ba, spec);
    const Lit zero_a = is_zero(sat, ba, spec);
    const Lit exp_lt_half = exp_ult_const(bias - 1u);
    const Lit exp_eq_half = exp_eq_const(bias - 1u);
    const Lit exp_ge_int = CDCLSolver::neg(exp_ult_const(bias + m));
    const Lit passthrough = sat.mk_or(zero_a, exp_ge_int);

    // Mid-range (bias <= exp < bias + m): round away from zero iff the half-ULP
    // bit at index k - 1 = (bias + m - 1) - exp is 1.
    Lit inc = sat.false_lit();
    std::vector<Lit> trunc_m(m);
    std::vector<Lit> exp_eq_thresh(m);
    for (uint32_t i = 0; i < m; ++i) {
        const uint32_t thresh = bias + m - i;
        Lit is_frac = exp_ult_const(thresh);
        trunc_m[i] = sat.mk_and(CDCLSolver::neg(is_frac), ba[i]);
        exp_eq_thresh[i] = exp_eq_const(thresh);
        Lit is_half_bit = exp_eq_const(thresh - 1u);
        inc = sat.mk_or(inc, sat.mk_and(is_half_bit, ba[i]));
    }

    std::vector<Lit> mid(w);
    Lit carry = sat.false_lit();
    for (uint32_t i = 0; i < m; ++i) {
        Lit add_bit = sat.mk_and(inc, exp_eq_thresh[i]);
        Lit axb = sat.mk_xor(trunc_m[i], add_bit);
        mid[i] = sat.mk_xor(axb, carry);
        carry = sat.mk_or(sat.mk_and(trunc_m[i], add_bit), sat.mk_and(carry, axb));
    }
    const Lit exp_eq_bias = exp_eq_const(bias);
    for (uint32_t j = 0; j < exp_bits; ++j) {
        Lit ai = ba[m + j];
        Lit add_bit = (j == 0u) ? sat.mk_and(inc, exp_eq_bias) : sat.false_lit();
        Lit axb = sat.mk_xor(ai, add_bit);
        mid[m + j] = sat.mk_xor(axb, carry);
        carry = sat.mk_or(sat.mk_and(ai, add_bit), sat.mk_and(carry, axb));
    }
    mid[w - 1u] = sign;

    const uint32_t qbit = m - 1u;
    for (uint32_t i = 0; i < w; ++i) {
        Lit sub_zero_i = (i == w - 1u) ? sign : sat.false_lit();
        Lit sub_one_i = sat.false_lit();
        if (i == w - 1u) {
            sub_one_i = sign;
        } else if (i >= m) {
            const uint32_t j = i - m;
            sub_one_i = (((bias >> j) & 1u) != 0u) ? sat.true_lit() : sat.false_lit();
        }
        Lit sub_or_mid = sat.mk_ite(exp_lt_half, sub_zero_i, sat.mk_ite(exp_eq_half, sub_one_i, mid[i]));
        Lit non_nan = sat.mk_ite(passthrough, ba[i], sub_or_mid);
        Lit qnan_i = (i == qbit) ? sat.true_lit() : ba[i];
        out[i] = sat.mk_ite(nan_a, qnan_i, non_nan);
    }
}

Lit blast_fp_compare_lt(
    CDCLSolver& sat,
    const std::vector<Lit>& a,
    const std::vector<Lit>& b,
    FpSpec spec
) {
    Lit any_nan = sat.mk_or(is_nan(sat, a, spec), is_nan(sat, b, spec));
    Lit both_zero = sat.mk_and(is_zero(sat, a, spec), is_zero(sat, b, spec));
    return blast_fp_lt_impl(sat, a, b, spec.width, any_nan, both_zero);
}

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

        case BVOp::FFloor:
        case BVOp::FCeil: {
            if (w != 32 && w != 64) return false;
            const auto& ba = bits[n.a];
            if (ba.size() != w) return false;
            blast_fp_floor_ceil(sat, ba, spec_for_width(w), n.op == BVOp::FCeil, out);
            return true;
        }

        case BVOp::FTrunc: {
            if (w != 32 && w != 64) return false;
            const auto& ba = bits[n.a];
            if (ba.size() != w) return false;
            blast_fp_trunc(sat, ba, spec_for_width(w), out);
            return true;
        }

        case BVOp::FRound: {
            if (w != 32 && w != 64) return false;
            const auto& ba = bits[n.a];
            if (ba.size() != w) return false;
            blast_fp_round(sat, ba, spec_for_width(w), out);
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
            const FpSpec spec = spec_for_width(aw);

            Lit nan_a = is_nan(sat, ba, spec);
            Lit nan_b = is_nan(sat, bb, spec);
            Lit any_nan = sat.mk_or(nan_a, nan_b);
            Lit both_zero = sat.mk_and(is_zero(sat, ba, spec), is_zero(sat, bb, spec));
            Lit same_sign = CDCLSolver::neg(sat.mk_xor(ba[aw - 1], bb[aw - 1]));
            Lit mag_eq = blast_mag_eq(sat, ba, bb, aw);
            Lit full_eq = sat.mk_or(both_zero, sat.mk_and(same_sign, mag_eq));

            if (n.op == BVOp::FEq) {
                out[0] = sat.mk_and(CDCLSolver::neg(any_nan), full_eq);
            } else if (n.op == BVOp::FNe) {
                out[0] = sat.mk_or(any_nan, CDCLSolver::neg(full_eq));
            } else if (n.op == BVOp::FLt) {
                out[0] = blast_fp_lt_impl(sat, ba, bb, aw, any_nan, both_zero);
            } else if (n.op == BVOp::FLe) {
                Lit lt = blast_fp_lt_impl(sat, ba, bb, aw, any_nan, both_zero);
                out[0] = sat.mk_and(CDCLSolver::neg(any_nan), sat.mk_or(lt, full_eq));
            } else if (n.op == BVOp::FGt) {
                out[0] = blast_fp_lt_impl(sat, bb, ba, aw, any_nan, both_zero);
            } else {
                Lit gt = blast_fp_lt_impl(sat, bb, ba, aw, any_nan, both_zero);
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
            const FpSpec spec = spec_for_width(w);

            Lit nan_a = is_nan(sat, ba, spec);
            Lit nan_b = is_nan(sat, bb, spec);
            Lit any_nan = sat.mk_or(nan_a, nan_b);
            Lit both_nan = sat.mk_and(nan_a, nan_b);
            Lit both_zero = sat.mk_and(is_zero(sat, ba, spec), is_zero(sat, bb, spec));
            Lit pick_a = (n.op == BVOp::FMin)
                ? blast_fp_lt_impl(sat, ba, bb, w, any_nan, both_zero)
                : blast_fp_lt_impl(sat, bb, ba, w, any_nan, both_zero);

            const uint32_t qbit = spec.mant_bits - 1;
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
            Lit exp_ones = is_exp_all_ones(sat, ba, kFp32Spec);
            Lit exp_zeros = is_exp_all_zeros(sat, ba, kFp32Spec);
            Lit nan_a = is_nan(sat, ba, kFp32Spec);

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

        case BVOp::FAdd:
        case BVOp::FSub: {
            if (w != 32 && w != 64) return false;
            if (bits[n.a].size() != w || bits[n.b].size() != w) return false;
            const FpSpec spec = spec_for_width(w);
            const BVNode& na = nodes[n.a];
            const BVNode& nb = nodes[n.b];

            if (n.op == BVOp::FAdd) {
                if (n.a == n.b) {
                    blast_fp_scale_two(sat, bits[n.a], spec, /*negate_sign=*/false, out);
                    return true;
                }
                if (is_const_pos_zero(nb) || is_const_pos_zero(na)) {
                    const auto& bx = is_const_pos_zero(nb) ? bits[n.a] : bits[n.b];
                    Lit nan_x = is_nan(sat, bx, spec);
                    Lit zero_x = is_zero(sat, bx, spec);
                    blast_quiet_copy(sat, bx, spec, nan_x, out);
                    out[w - 1] = sat.mk_and(CDCLSolver::neg(zero_x), bx[w - 1]);
                    return true;
                }
                if (is_const_neg_zero(nb) || is_const_neg_zero(na)) {
                    const auto& bx = is_const_neg_zero(nb) ? bits[n.a] : bits[n.b];
                    Lit nan_x = is_nan(sat, bx, spec);
                    blast_quiet_copy(sat, bx, spec, nan_x, out);
                    return true;
                }
            } else {
                if (is_const_pos_zero(nb)) {
                    const auto& bx = bits[n.a];
                    Lit nan_x = is_nan(sat, bx, spec);
                    blast_quiet_copy(sat, bx, spec, nan_x, out);
                    return true;
                }
                if (is_const_neg_zero(nb)) {
                    const auto& bx = bits[n.a];
                    Lit nan_x = is_nan(sat, bx, spec);
                    Lit zero_x = is_zero(sat, bx, spec);
                    blast_quiet_copy(sat, bx, spec, nan_x, out);
                    out[w - 1] = sat.mk_and(CDCLSolver::neg(zero_x), bx[w - 1]);
                    return true;
                }
                if (is_const_neg_zero(na)) {
                    const auto& bx = bits[n.b];
                    Lit nan_x = is_nan(sat, bx, spec);
                    blast_quiet_copy(sat, bx, spec, nan_x, out);
                    out[w - 1] = sat.mk_ite(nan_x, bx[w - 1], CDCLSolver::neg(bx[w - 1]));
                    return true;
                }
                if (is_const_pos_zero(na)) {
                    const auto& bx = bits[n.b];
                    Lit nan_x = is_nan(sat, bx, spec);
                    Lit zero_x = is_zero(sat, bx, spec);
                    blast_quiet_copy(sat, bx, spec, nan_x, out);
                    out[w - 1] = sat.mk_ite(nan_x, bx[w - 1],
                                            sat.mk_and(CDCLSolver::neg(zero_x), CDCLSolver::neg(bx[w - 1])));
                    return true;
                }
            }

            if (w == 64) {
                ExtractedExactInt ea, eb;
                if (try_extract_exact_int_from_f64(sat, nodes, bits, n.a, ea) &&
                    try_extract_exact_int_from_f64(sat, nodes, bits, n.b, eb)) {
                    const size_t rw = std::max(ea.bits.size(), eb.bits.size()) + 1;
                    if (rw <= 53) {
                        std::vector<Lit> ax(rw), bx(rw), res, neg_res;
                        for (size_t i = 0; i < rw; ++i) {
                            ax[i] = (i < ea.bits.size()) ? ea.bits[i] : ea.bits.back();
                            bx[i] = (i < eb.bits.size()) ? eb.bits[i] : eb.bits.back();
                        }
                        blast_ripple_add_sub(sat, ax, bx, n.op == BVOp::FSub, res);
                        blast_twos_neg(sat, res, neg_res);
                        std::vector<Lit> mag(rw);
                        for (size_t i = 0; i < rw; ++i) mag[i] = sat.mk_ite(res.back(), neg_res[i], res[i]);
                        Lit az = is_all_zero_lits(sat, ea.bits);
                        Lit bz = is_all_zero_lits(sat, eb.bits);
                        Lit b_eff_sign = (n.op == BVOp::FSub) ? CDCLSolver::neg(eb.sign) : eb.sign;
                        Lit neg_zero = sat.mk_and(sat.mk_and(az, ea.sign), sat.mk_and(bz, b_eff_sign));
                        Lit out_sign = sat.mk_or(res.back(), neg_zero);
                        blast_fp_sign_mag_to_fp(sat, out_sign, mag, kFp64Spec, out);
                        return true;
                    }
                }
            }
            // A finite constant on one side: the whole sum.
            const bool sub = n.op == BVOp::FSub;
            const auto finite = [&](const BVNode& c) {
                const uint64_t inf = w == 64 ? 0x7FF0000000000000ULL : 0x7F800000ULL;
                return c.op == BVOp::Const && (c.imm & inf) != inf;
            };
            const auto flipped = [&](std::vector<Lit> v, bool flip) {
                if (flip) v[w - 1] = CDCLSolver::neg(v[w - 1]);
                return v;
            };
            if (finite(nb)) {
                blast_fp_add_finite(sat, bits[n.a], flipped(bits[n.b], sub), spec, out);
                return true;
            }
            if (finite(na)) {
                // c - x is -x + c, but for the sign of a NaN, which stays.
                blast_fp_add_finite(sat, flipped(bits[n.b], sub), bits[n.a], spec, out);
                if (sub) out[w - 1] = sat.mk_ite(is_nan(sat, bits[n.b], spec), bits[n.b][w - 1], out[w - 1]);
                return true;
            }
            return false;
        }

        case BVOp::FMul: {
            if (w != 32 && w != 64) return false;
            if (bits[n.a].size() != w || bits[n.b].size() != w) return false;
            const FpSpec spec = spec_for_width(w);
            const BVNode& na = nodes[n.a];
            const BVNode& nb = nodes[n.b];
            if (is_const_pos_one(nb) || is_const_pos_one(na)) {
                const auto& bx = is_const_pos_one(nb) ? bits[n.a] : bits[n.b];
                Lit nan_x = is_nan(sat, bx, spec);
                blast_quiet_copy(sat, bx, spec, nan_x, out);
                return true;
            }
            if (is_const_neg_one(nb) || is_const_neg_one(na)) {
                const auto& bx = is_const_neg_one(nb) ? bits[n.a] : bits[n.b];
                Lit nan_x = is_nan(sat, bx, spec);
                blast_quiet_copy(sat, bx, spec, nan_x, out);
                out[w - 1] = sat.mk_ite(nan_x, bx[w - 1], CDCLSolver::neg(bx[w - 1]));
                return true;
            }
            if (is_const_pos_two(nb) || is_const_pos_two(na)) {
                const auto& bx = is_const_pos_two(nb) ? bits[n.a] : bits[n.b];
                blast_fp_scale_two(sat, bx, spec, /*negate_sign=*/false, out);
                return true;
            }
            if (is_const_neg_two(nb) || is_const_neg_two(na)) {
                const auto& bx = is_const_neg_two(nb) ? bits[n.a] : bits[n.b];
                blast_fp_scale_two(sat, bx, spec, /*negate_sign=*/true, out);
                return true;
            }
            if (is_const_pos_half(nb) || is_const_pos_half(na)) {
                const auto& bx = is_const_pos_half(nb) ? bits[n.a] : bits[n.b];
                blast_fp_scale_half(sat, bx, spec, /*negate_sign=*/false, out);
                return true;
            }
            if (is_const_neg_half(nb) || is_const_neg_half(na)) {
                const auto& bx = is_const_neg_half(nb) ? bits[n.a] : bits[n.b];
                blast_fp_scale_half(sat, bx, spec, /*negate_sign=*/true, out);
                return true;
            }
            // Exact IEEE-754 bounded-integer multiplication into f64:
            // For signed operands of width wa, wb with wa + wb <= 54, |a * b| <= 2^52 < 2^53,
            // so the product fits in f64 with zero rounding and exact sign `ea.sign XOR eb.sign`.
            if (w == 64) {
                ExtractedExactInt ea, eb;
                if (try_extract_exact_int_from_f64(sat, nodes, bits, n.a, ea) &&
                    try_extract_exact_int_from_f64(sat, nodes, bits, n.b, eb)) {
                    const size_t wa = ea.bits.size();
                    const size_t wb = eb.bits.size();
                    if (wa + wb <= 54) {
                        std::vector<Lit> neg_a, neg_b;
                        blast_twos_neg(sat, ea.bits, neg_a);
                        blast_twos_neg(sat, eb.bits, neg_b);
                        std::vector<Lit> mag_a(wa), mag_b(wb);
                        for (size_t i = 0; i < wa; ++i) mag_a[i] = sat.mk_ite(ea.bits.back(), neg_a[i], ea.bits[i]);
                        for (size_t i = 0; i < wb; ++i) mag_b[i] = sat.mk_ite(eb.bits.back(), neg_b[i], eb.bits[i]);
                        std::vector<Lit> mag_prod;
                        blast_umul_wallace(sat, mag_a, mag_b, wa + wb - 1, mag_prod);
                        Lit prod_sign = sat.mk_xor(ea.sign, eb.sign);
                        blast_fp_sign_mag_to_fp(sat, prod_sign, mag_prod, kFp64Spec, out);
                        return true;
                    }
                }
            }
            return false;
        }

        case BVOp::SiToFp: {
            if (w != 32 && w != 64) return false;
            const auto& ba = bits[n.a];
            if (ba.empty()) return false;
            const FpSpec spec = spec_for_width(w);
            auto nar = narrow_signed_lits(ba);
            if (nar.size() <= spec.mant_bits + 1u) {
                blast_sitofp_signed_to_fp(sat, nar, static_cast<uint32_t>(nar.size()), spec, out);
                return true;
            }
            return false;
        }

        case BVOp::FpToSi: {
            if (w != 32 && w != 64) return false;
            const auto& ba = bits[n.a];
            if (ba.size() != 64) return false;
            ExtractedExactInt ei;
            if (try_extract_exact_int_from_f64(sat, nodes, bits, n.a, ei, 12)) {
                const auto& iv = ei.bits;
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
