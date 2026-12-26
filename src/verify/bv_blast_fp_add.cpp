#include "bv_blast_fp.hpp"

#include <algorithm>
#include <utility>

// IEEE-754 addition as a circuit: the smaller magnitude is shifted to the
// larger one's exponent with a sticky bit, the two are added or subtracted,
// and the result is normalized and rounded to nearest, ties to even.

namespace brass::verify {

namespace {

using Lit = CDCLSolver::Lit;
using Bits = std::vector<Lit>;   // least significant first

Lit no(Lit l) { return CDCLSolver::neg(l); }

Lit any_of(CDCLSolver& sat, const Bits& v, size_t from, size_t to) {
    Lit r = sat.false_lit();
    for (size_t i = from; i < to; ++i) r = sat.mk_or(r, v[i]);
    return r;
}

Bits pick(CDCLSolver& sat, Lit c, const Bits& t, const Bits& f) {
    Bits r(t.size());
    for (size_t i = 0; i < r.size(); ++i) r[i] = sat.mk_ite(c, t[i], f[i]);
    return r;
}

// a + b + carry, as wide as `a`; the carry out in `carry`.
Bits add(CDCLSolver& sat, const Bits& a, const Bits& b, Lit& carry) {
    Bits r(a.size());
    for (size_t i = 0; i < r.size(); ++i) {
        const Lit x = sat.mk_xor(a[i], b[i]);
        r[i] = sat.mk_xor(x, carry);
        carry = sat.mk_or(sat.mk_and(a[i], b[i]), sat.mk_and(carry, x));
    }
    return r;
}

Bits inverted(const Bits& v) {
    Bits r(v.size());
    std::transform(v.begin(), v.end(), r.begin(), no);
    return r;
}

// a - b, for a >= b; `less` says a < b.
Bits subtract(CDCLSolver& sat, const Bits& a, const Bits& b, Lit* less = nullptr) {
    Lit carry = sat.true_lit();
    Bits r = add(sat, a, inverted(b), carry);
    if (less) *less = no(carry);
    return r;
}

}  // namespace

void blast_fp_add_finite(CDCLSolver& sat, const Bits& x, const Bits& c, FpSpec spec, Bits& out) {
    const uint32_t w = spec.width, m = spec.mant_bits, e = w - 1 - m;
    const Lit zero = sat.false_lit();

    // The larger magnitude and the smaller.
    const Bits mag_x(x.begin(), x.end() - 1), mag_c(c.begin(), c.end() - 1);
    Lit swap = zero;
    subtract(sat, mag_x, mag_c, &swap);
    const Bits large = pick(sat, swap, mag_c, mag_x), small = pick(sat, swap, mag_x, mag_c);
    const Lit sign = sat.mk_ite(swap, c[w - 1], x[w - 1]);
    const Lit opposite = sat.mk_xor(x[w - 1], c[w - 1]);

    // Exponents (a subnormal's is 1) and significands with the hidden bit,
    // over three bits for what the alignment shifts out.
    const auto exponent = [&](const Bits& v) {
        Bits r(v.begin() + m, v.end());
        r[0] = sat.mk_or(r[0], no(any_of(sat, v, m, w - 1)));
        return r;
    };
    const auto significand = [&](const Bits& v) {
        Bits r(3, zero);
        r.insert(r.end(), v.begin(), v.begin() + m);
        r.push_back(any_of(sat, v, m, w - 1));
        r.push_back(zero);   // the sum's carry
        return r;
    };
    Bits ex = exponent(large);
    const Bits apart = subtract(sat, ex, exponent(small));
    const Bits a = significand(large);
    Bits b = significand(small);
    const size_t n = b.size();
    for (uint32_t k = 0; k < e; ++k) {
        const size_t by = std::min<size_t>(n, size_t{1} << k);
        Bits shifted(n, zero);
        for (size_t i = by; i < n; ++i) shifted[i - by] = b[i];
        shifted[0] = sat.mk_or(shifted[0], any_of(sat, b, 0, by));
        b = pick(sat, apart[k], shifted, b);
    }

    Lit carry = opposite;
    Bits sum = add(sat, a, pick(sat, opposite, inverted(b), b), carry);

    // Normalized: one to the right after a carry, or left as far as the
    // leading one or the smallest exponent.
    const Lit over = sum[n - 1];
    Bits right(sum.begin() + 1, sum.end());
    right.push_back(zero);
    right[0] = sat.mk_or(right[0], sum[0]);
    Bits ex_up = ex;
    Lit up = over;
    for (Lit& bit : ex_up) {
        const Lit was = bit;
        bit = sat.mk_xor(was, up);
        up = sat.mk_and(was, up);
    }
    Bits left = sum, ex_down = ex;
    const size_t top = n - 1;   // the hidden bit is below it
    uint32_t stages = 0;
    while ((size_t{1} << stages) < top) ++stages;
    for (uint32_t k = stages; k-- > 0;) {
        const size_t by = size_t{1} << k;
        // ex_down > by: what is left of it is at least 1.
        Bits amount(e, zero);
        amount[k] = sat.true_lit();
        Lit less = zero;
        const Bits rest = subtract(sat, ex_down, amount, &less);
        const Lit room = sat.mk_and(no(less), any_of(sat, rest, 0, e));
        const Lit go = sat.mk_and(room, no(any_of(sat, left, top - by, top)));
        Bits shifted(n, zero);
        for (size_t i = by; i < top; ++i) shifted[i] = left[i - by];
        left = pick(sat, go, shifted, left);
        ex_down = pick(sat, go, rest, ex_down);
    }
    const Bits norm = pick(sat, over, right, left);
    ex = pick(sat, over, ex_up, ex_down);

    // Rounded: a carry out of the significand goes on into the exponent.
    const Lit hidden = norm[m + 3];
    Bits packed(norm.begin() + 3, norm.begin() + 3 + m);
    for (const Lit bit : ex) packed.push_back(sat.mk_and(bit, hidden));
    Lit round = sat.mk_and(norm[2], sat.mk_or(norm[3], sat.mk_or(norm[1], norm[0])));
    packed = add(sat, packed, Bits(packed.size(), zero), round);

    Lit huge = sat.true_lit(), inf_or_nan = sat.true_lit();
    for (uint32_t i = 0; i < e; ++i) {
        huge = sat.mk_and(huge, packed[m + i]);
        inf_or_nan = sat.mk_and(inf_or_nan, x[m + i]);
    }
    const Lit nan = sat.mk_and(inf_or_nan, any_of(sat, x, 0, m));
    // Nothing left of two opposite numbers is +0.
    const Lit nothing = sat.mk_and(opposite, no(any_of(sat, sum, 0, n)));
    out.assign(w, zero);
    for (uint32_t i = 0; i + 1 < w; ++i) {
        const Lit number = i < m ? sat.mk_and(packed[i], no(huge)) : packed[i];
        const Lit same = i == m - 1 ? sat.mk_or(x[i], nan) : x[i];
        out[i] = sat.mk_ite(inf_or_nan, same, number);
    }
    out[w - 1] = sat.mk_ite(inf_or_nan, x[w - 1], sat.mk_and(sign, no(nothing)));
}

}  // namespace brass::verify
