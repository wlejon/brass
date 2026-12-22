#pragma once

#include <brass/verify/bv_simplex.hpp>
#include <algorithm>
#include <cstdint>

namespace brass::verify::simplex_detail {

// Cap numerator and denominator at 2^62 so a.num * b.den in rat_cmp() stays
// strictly within signed i128 (2^124 < 2^127 - 1) without signed overflow UB.
inline constexpr i128 kMaxRatMag = (static_cast<i128>(1) << 62);
inline constexpr i128 kMinRatMag = -kMaxRatMag;

// Overflow-safe magnitude check that never calls unary minus on INT128_MIN.
inline constexpr bool in_mag_bound(i128 x, i128 bound = kMaxRatMag) noexcept {
    return x >= -bound && x <= bound;
}

// Caller must ensure x != INT128_MIN (e.g. via in_mag_bound).
inline constexpr i128 abs128_safe(i128 x) noexcept {
    return x < 0 ? -x : x;
}

// Overflow-safe gcd on values already validated to be != INT128_MIN.
inline i128 gcd128_safe(i128 a, i128 b) noexcept {
    a = abs128_safe(a);
    b = abs128_safe(b);
    while (b != 0) {
        i128 t = a % b;
        a = b;
        b = t;
    }
    return a == 0 ? 1 : a;
}

inline bool rat_norm(ExactRational& r, i128 n, i128 d) noexcept {
    if (d == 0) return false;
    // Reject INT128_MIN before negation (checked against generous 2^125 cap so
    // intermediate products up to 2^124 can still be reduced by gcd cleanly).
    constexpr i128 kSafeNegCap = (static_cast<i128>(1) << 125);
    if (!in_mag_bound(n, kSafeNegCap) || !in_mag_bound(d, kSafeNegCap)) return false;
    if (d < 0) {
        n = -n;
        d = -d;
    }
    if (n == 0) {
        r.num = 0;
        r.den = 1;
        return true;
    }
    i128 g = gcd128_safe(n, d);
    n /= g;
    d /= g;
    if (!in_mag_bound(n, kMaxRatMag) || d <= 0 || d > kMaxRatMag) return false;
    r.num = n;
    r.den = d;
    return true;
}

inline bool rat_add(const ExactRational& a, const ExactRational& b, ExactRational& out) noexcept {
    if (a.den <= 0 || b.den <= 0 || a.den > kMaxRatMag || b.den > kMaxRatMag) return false;
    if (!in_mag_bound(a.num, kMaxRatMag) || !in_mag_bound(b.num, kMaxRatMag)) return false;
    if (a.num == 0) { out = b; return true; }
    if (b.num == 0) { out = a; return true; }
    i128 g = gcd128_safe(a.den, b.den);
    i128 ad = a.den / g;
    i128 bd = b.den / g;
    if (abs128_safe(a.num) > kMaxRatMag / std::max<i128>(1, bd) ||
        abs128_safe(b.num) > kMaxRatMag / std::max<i128>(1, ad) ||
        ad > kMaxRatMag / std::max<i128>(1, b.den)) {
        return false;
    }
    return rat_norm(out, a.num * bd + b.num * ad, ad * b.den);
}

inline bool rat_sub(const ExactRational& a, const ExactRational& b, ExactRational& out) noexcept {
    if (!in_mag_bound(b.num, kMaxRatMag)) return false;
    ExactRational nb{-b.num, b.den};
    return rat_add(a, nb, out);
}

inline bool rat_mul(const ExactRational& a, const ExactRational& b, ExactRational& out) noexcept {
    if (a.den <= 0 || b.den <= 0 || a.den > kMaxRatMag || b.den > kMaxRatMag) return false;
    if (!in_mag_bound(a.num, kMaxRatMag) || !in_mag_bound(b.num, kMaxRatMag)) return false;
    if (a.num == 0 || b.num == 0) { out = {0, 1}; return true; }
    i128 g1 = gcd128_safe(a.num, b.den);
    i128 g2 = gcd128_safe(b.num, a.den);
    i128 na = a.num / g1;
    i128 db = b.den / g1;
    i128 nb = b.num / g2;
    i128 da = a.den / g2;
    if (abs128_safe(na) > kMaxRatMag / std::max<i128>(1, abs128_safe(nb)) ||
        da > kMaxRatMag / std::max<i128>(1, db)) {
        return false;
    }
    return rat_norm(out, na * nb, da * db);
}

inline bool rat_div(const ExactRational& a, const ExactRational& b, ExactRational& out) noexcept {
    if (b.num == 0 || !in_mag_bound(b.num, kMaxRatMag) || b.den <= 0 || b.den > kMaxRatMag) return false;
    ExactRational inv;
    if (!rat_norm(inv, b.den, b.num)) return false;
    return rat_mul(a, inv, out);
}

inline int rat_cmp(const ExactRational& a, const ExactRational& b) noexcept {
    if (a.num == b.num && a.den == b.den) return 0;
    i128 lhs = a.num * b.den;
    i128 rhs = b.num * a.den;
    if (lhs < rhs) return -1;
    if (lhs > rhs) return 1;
    return 0;
}

inline i128 rat_floor(const ExactRational& a) noexcept {
    if (a.den == 1) return a.num;
    i128 q = a.num / a.den;
    i128 r = a.num % a.den;
    if (r < 0) q -= 1;
    return q;
}

} // namespace brass::verify::simplex_detail
