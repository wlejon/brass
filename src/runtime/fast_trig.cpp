// Contraction off: an FMA rounds once where fdlibm's expressions round twice,
// so a contracted kernel would not give V8's bits.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

// sin, cos and tan: fdlibm's kernels and argument reduction, as V8 runs them
// (ieee754::sin/cos/tan), so Math.sin, Math.cos and Math.tan agree with V8's
// bit for bit.
// glibc's sin/cos save, set and restore the rounding mode on every call
// (stmxcsr, then a load of what it stored, which stalls) and a sine and a
// cosine of one angle are two calls; these touch no FP state and sincos_f64
// answers both from one reduction.
//
// fdlibm branches on the data past the reduction: on the quadrant, on the
// sign, on |x| < 3pi/4, and in kernel_cos on |y0| < 0.3. Over arguments that
// do not move in step (an angle per instance) each is a coin toss, resolved
// only once the reduction's chain is done, so a miss throws that chain away.
// Here the medium reduction serves |x| < 3pi/4 too (fn = 1 multiplies
// exactly, so y0, y1 and n are fdlibm's +-1 step's), signs are applied by the
// bits (|x| is reduced and sin's sign applied once at the end: fdlibm's
// kernels are odd and even bit for bit), qx is chosen in the integer
// registers, and the quadrant's parity
// indexes a two-row table of the shared degree-4 Horner coefficients in z =
// y0^2 so sin_f64 and cos_f64 evaluate one polynomial chain and select the
// sin/cos reconstruction in XMM registers without branching on n. sincos_f64
// interleaves both polynomials on one z and swaps/signs the pair by the bits.
// Every expression is fdlibm's, so the results are its bits. What the fast
// path cannot give the same bits for (fdlibm's cancellation steps, which its
// quick check against the multiples' high words decides, and |x| > 2^19 *
// pi/2) takes fdlibm_rem_pio2 whole, on a branch taken about never. On
// x86-64 the three entry points have an AVX body beside the plain one, picked
// on the first call (see the entry points at the end of this file).

#include <brass/runtime/fast_trig.hpp>
#include <bit>
#include <cmath>
#include <cstdint>

namespace brass::math {

namespace {

constexpr uint64_t kSignMask = 0x8000000000000000ULL;
constexpr uint64_t kCanonicalNaNBits = 0x7ff8000000000000ULL;

constexpr uint64_t to_bits(double x) noexcept { return std::bit_cast<uint64_t>(x); }
constexpr double from_bits(uint64_t u) noexcept { return std::bit_cast<double>(u); }
inline int32_t high_word(double x) noexcept { return static_cast<int32_t>(to_bits(x) >> 32); }
inline double abs_f64(double x) noexcept { return from_bits(to_bits(x) & ~kSignMask); }
inline double qnan() noexcept { return from_bits(kCanonicalNaNBits); }

// Signs and selections applied by the bits, not by a branch on the data. On
// x86-64, baseline SSE2 lacks a scalar FP blend or cmov, so a C++ ternary on
// doubles compiles to a conditional jump; GCC uses %v/%d0 inline asm for
// xorpd/andpd on the XMM registers the doubles are already in, without zeroing
// upper lanes or round-tripping through general registers, while Clang rejects
// those GCC-internal print modifiers and lowers bit_cast bitwise ops directly
// to SSE2/VEX instructions.
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
inline double bit_xor(double a, double m) noexcept {
    asm("%vxorpd %1, %d0" : "+x"(a) : "x"(m));
    return a;
}
inline double bit_and(double a, double m) noexcept {
    asm("%vandpd %1, %d0" : "+x"(a) : "x"(m));
    return a;
}
inline double select_f64(uint32_t choose_b, double a, double b) noexcept {
    const double m = from_bits(0ULL - static_cast<uint64_t>(choose_b));
    return bit_xor(a, bit_and(bit_xor(a, b), m));
}
#elif defined(__clang__) && defined(__x86_64__)
inline double bit_xor(double a, double m) noexcept { return from_bits(to_bits(a) ^ to_bits(m)); }
inline double bit_and(double a, double m) noexcept { return from_bits(to_bits(a) & to_bits(m)); }
inline double select_f64(uint32_t choose_b, double a, double b) noexcept {
    const double m = from_bits(0ULL - static_cast<uint64_t>(choose_b));
    return bit_xor(a, bit_and(bit_xor(a, b), m));
}
#else
inline double bit_xor(double a, double m) noexcept { return from_bits(to_bits(a) ^ to_bits(m)); }
inline double select_f64(uint32_t choose_b, double a, double b) noexcept { return choose_b ? b : a; }
#endif
inline uint64_t mask_if(bool c) noexcept { return 0 - static_cast<uint64_t>(c); }

// ---- The reduction of |x| > 2^19 * pi/2 -------------------------------------
//
// fdlibm's __kernel_rem_pio2 (Payne-Hanek in 24-bit digits of 2/pi), called
// as V8's __ieee754_rem_pio2 calls it: x as three 24-bit digits, two words of
// result.

// 2/pi in 24-bit digits, 2/pi = sum kTwoOverPi24[i] * 2^(-24 (i + 1)): 1584
// bits, enough to reduce any double (fdlibm's ipio2).
constexpr int32_t kTwoOverPi24[66] = {
    0xA2F983, 0x6E4E44, 0x1529FC, 0x2757D1, 0xF534DD, 0xC0DB62, 0x95993C, 0x439041, 0xFE5163, 0xABDEBB, 0xC561B7,
    0x246E3A, 0x424DD2, 0xE00649, 0x2EEA09, 0xD1921C, 0xFE1DEB, 0x1CB129, 0xA73EE8, 0x8235F5, 0x2EBB44, 0x84E99C,
    0x7026B4, 0x5F7E41, 0x3991D6, 0x398353, 0x39F49C, 0x845F8B, 0xBDF928, 0x3B1FF8, 0x97FFDE, 0x05980F, 0xEF2F11,
    0x8B5A0A, 0x6D1F6D, 0x367ECF, 0x27CB09, 0xB74F46, 0x3F669E, 0x5FEA2D, 0x7527BA, 0xC7EBE5, 0xF17B3D, 0x0739F7,
    0x8A5292, 0xEA6BFB, 0x5FB11F, 0x8D5D08, 0x560330, 0x46FC7B, 0x6BABF0, 0xCFBC20, 0x9AF436, 0x1DA9E3, 0x91615E,
    0xE61B08, 0x659985, 0x5F14A0, 0x68408D, 0xFFD880, 0x4D7327, 0x310606, 0x1556CA, 0x73A8C9, 0x60E27B, 0xC08C6B,
};

// pi/2 in pieces of 24 bits or fewer (fdlibm's PIo2).
constexpr double kPiO2Pieces[8] = {
    from_bits(0x3FF921FB40000000ULL), from_bits(0x3E74442D00000000ULL), from_bits(0x3CF8469880000000ULL),
    from_bits(0x3B78CC5160000000ULL), from_bits(0x39F01B8380000000ULL), from_bits(0x387A252040000000ULL),
    from_bits(0x36E3822280000000ULL), from_bits(0x3569F31D00000000ULL),
};

constexpr double two24 = 1.67772160000000000000e+07;
constexpr double twon24 = 5.96046447753906250000e-08;

// x * 2^n, exact for the normal results here.
inline double scalbn_f64(double x, int n) noexcept { return std::ldexp(x, n); }

// fdlibm's __kernel_rem_pio2 for prec = 2 (jk = 4): x[0..nx) are the 24-bit
// digits of the argument scaled by 2^-e0, y[0] + y[1] the remainder, and the
// result the quadrant mod 8.
int kernel_rem_pio2(const double* x, double* y, int e0, int nx) noexcept {
    constexpr int jk = 4;
    constexpr int jp = jk;
    int32_t iq[20];
    double f[20], fq[20], q[20];

    const int jx = nx - 1;
    int jv = (e0 - 3) / 24;
    if (jv < 0) jv = 0;
    int q0 = e0 - 24 * (jv + 1);

    // f[0..jx+jk], f[jx+jk] = ipio2[jv+jk].
    int j = jv - jx;
    const int m = jx + jk;
    for (int i = 0; i <= m; i++, j++) f[i] = (j < 0) ? 0.0 : static_cast<double>(kTwoOverPi24[j]);

    // q[0..jk].
    for (int i = 0; i <= jk; i++) {
        double fw = 0.0;
        for (j = 0; j <= jx; j++) fw += x[j] * f[jx + i - j];
        q[i] = fw;
    }

    int jz = jk;
    int n;
    int ih;
    double z;
    for (;;) {
        // Distill q[] into iq[], reversed.
        int i = 0;
        z = q[jz];
        for (j = jz; j > 0; i++, j--) {
            const double fw = static_cast<double>(static_cast<int32_t>(twon24 * z));
            iq[i] = static_cast<int32_t>(z - two24 * fw);
            z = q[j - 1] + fw;
        }

        z = scalbn_f64(z, q0);           // the value of z
        z -= 8.0 * std::floor(z * 0.125); // trim off the integer >= 8
        n = static_cast<int32_t>(z);
        z -= static_cast<double>(n);
        ih = 0;
        if (q0 > 0) { // iq[jz-1] decides n
            i = (iq[jz - 1] >> (24 - q0));
            n += i;
            iq[jz - 1] -= i << (24 - q0);
            ih = iq[jz - 1] >> (23 - q0);
        } else if (q0 == 0) {
            ih = iq[jz - 1] >> 23;
        } else if (z >= 0.5) {
            ih = 2;
        }

        if (ih > 0) { // q > 0.5: take 1 - q
            n += 1;
            int32_t carry = 0;
            for (i = 0; i < jz; i++) {
                j = iq[i];
                if (carry == 0) {
                    if (j != 0) {
                        carry = 1;
                        iq[i] = 0x1000000 - j;
                    }
                } else {
                    iq[i] = 0xffffff - j;
                }
            }
            if (q0 > 0) {
                switch (q0) {
                    case 1: iq[jz - 1] &= 0x7fffff; break;
                    case 2: iq[jz - 1] &= 0x3fffff; break;
                }
            }
            if (ih == 2) {
                z = 1.0 - z;
                if (carry != 0) z -= scalbn_f64(1.0, q0);
            }
        }

        // Recompute with more digits when the fraction cancelled to zero.
        if (z == 0.0) {
            j = 0;
            for (i = jz - 1; i >= jk; i--) j |= iq[i];
            if (j == 0) {
                int k = 1;
                while (jk >= k && iq[jk - k] == 0) k++; // k = the terms needed
                for (i = jz + 1; i <= jz + k; i++) {
                    f[jx + i] = kTwoOverPi24[jv + i];
                    double fw = 0.0;
                    for (j = 0; j <= jx; j++) fw += x[j] * f[jx + i - j];
                    q[i] = fw;
                }
                jz += k;
                continue;
            }
        }
        break;
    }

    // Chop off zero terms, or break z into 24-bit digits.
    if (z == 0.0) {
        jz -= 1;
        q0 -= 24;
        while (iq[jz] == 0) {
            jz--;
            q0 -= 24;
        }
    } else {
        z = scalbn_f64(z, -q0);
        if (z >= two24) {
            const double fw = static_cast<double>(static_cast<int32_t>(twon24 * z));
            iq[jz] = static_cast<int32_t>(z - two24 * fw);
            jz += 1;
            q0 += 24;
            iq[jz] = static_cast<int32_t>(fw);
        } else {
            iq[jz] = static_cast<int32_t>(z);
        }
    }

    // The digits as doubles.
    double fw = scalbn_f64(1.0, q0);
    for (int i = jz; i >= 0; i--) {
        q[i] = fw * iq[i];
        fw *= twon24;
    }

    // PIo2[0..jp] * q[jz..0].
    for (int i = jz; i >= 0; i--) {
        fw = 0.0;
        for (int k = 0; k <= jp && k <= jz - i; k++) fw += kPiO2Pieces[k] * q[i + k];
        fq[jz - i] = fw;
    }

    // fq[] compressed into y[0] + y[1].
    fw = 0.0;
    for (int i = jz; i >= 0; i--) fw += fq[i];
    y[0] = (ih == 0) ? fw : -fw;
    fw = fq[0] - fw;
    for (int i = 1; i <= jz; i++) fw += fq[i];
    y[1] = (ih == 0) ? fw : -fw;
    return n & 7;
}

// x (|x| > 2^19 * pi/2, finite) reduced by pi/2 into y0 + y1, y1 the tail of
// y0, returning the multiple of pi/2 taken: __ieee754_rem_pio2's large case.
int reduce_pio2_huge(double x, double& y0, double& y1) noexcept {
    const int32_t hx = high_word(x);
    const int32_t ix = hx & 0x7fffffff;
    // z = |x| scaled by 2^-e0 into [2^23, 2^24), e0 = ilogb(x) - 23.
    const int e0 = (ix >> 20) - 1046;
    double z = from_bits((static_cast<uint64_t>(static_cast<uint32_t>(ix - (e0 << 20))) << 32) |
                         (to_bits(x) & 0xffffffffULL));
    double tx[3];
    for (int i = 0; i < 2; i++) {
        tx[i] = static_cast<double>(static_cast<int32_t>(z));
        z = (z - tx[i]) * two24;
    }
    tx[2] = z;
    int nx = 3;
    while (tx[nx - 1] == 0.0) nx--; // skip zero terms
    double y[2];
    const int n = kernel_rem_pio2(tx, y, e0, nx);
    if (hx < 0) {
        y0 = -y[0];
        y1 = -y[1];
        return -n;
    }
    y0 = y[0];
    y1 = y[1];
    return n;
}

// ---- fdlibm's kernels and medium reduction ----------------------------------

constexpr double S1 = -1.66666666666666324348e-01;
constexpr double S2 = 8.33333333332248946124e-03;
constexpr double S3 = -1.98412698298579493134e-04;
constexpr double S4 = 2.75573137070700676789e-06;
constexpr double S5 = -2.50507602534068634195e-08;
constexpr double S6 = 1.58969099521155010221e-10;

constexpr double C1 = 4.16666666666666019037e-02;
constexpr double C2 = -1.38888888888741095749e-03;
constexpr double C3 = 2.48015872894767294178e-05;
constexpr double C4 = -2.75573143513906633035e-07;
constexpr double C5 = 2.08757232129817482790e-09;
constexpr double C6 = -1.13596475577881948265e-11;

// Row 0 is kernel_sin's S2..S6, row 1 is kernel_cos's C2..C6: both evaluate
// the same degree-4 Horner chain in z = y0^2, so indexing by the quadrant's
// parity evaluates one polynomial instead of branching on n & 1.
alignas(64) constexpr double kPoly[2][5] = {
    {S2, S3, S4, S5, S6},
    {C2, C3, C4, C5, C6},
};

#if defined(__GNUC__) || defined(__clang__)
using v2df = double __attribute__((vector_size(16)));
constexpr v2df kSC6 = {S6, C6};
constexpr v2df kSC5 = {S5, C5};
constexpr v2df kSC4 = {S4, C4};
constexpr v2df kSC3 = {S3, C3};
constexpr v2df kSC2 = {S2, C2};
constexpr v2df kSC1 = {S1, C1};
#endif

// sin(x) for 2^-27 <= |x| <= pi/4: kernel_sin with no tail (iy = 0).
inline double kernel_sin_small(double x) noexcept {
    const double z = x * x;
    const double v = z * x;
    const double r = S2 + z * (S3 + z * (S4 + z * (S5 + z * S6)));
    return x + v * (S1 + z * r);
}

// sin(x + y) for 2^-27 <= |x + y| <= pi/4, y the tail of x (iy = 1).
inline double kernel_sin(double x, double y) noexcept {
    const double z = x * x;
    const double v = z * x;
    const double r = S2 + z * (S3 + z * (S4 + z * (S5 + z * S6)));
    return x - ((z * (0.5 * y - v * r) - y) - v * S1);
}

// cos(x + y) for 2^-27 <= |x + y| <= pi/4. qx is x/4 with its low word cleared,
// 0.28125 above 0.78125, and 0 below 0.3, where a = 1.0 - 0 and hz = 0.5 * z - 0
// make the last line fdlibm's 1.0 - (0.5 * z - (z * r - x * y)) exactly. It is
// chosen by masks in the integer registers, off the polynomial's chain.
inline double cos_qx(double x) noexcept {
    const uint32_t ix = static_cast<uint32_t>(high_word(x)) & 0x7fffffffu;
    uint64_t q = static_cast<uint64_t>(ix - 0x00200000u) << 32;
    q ^= (q ^ 0x3fd2000000000000ULL) & mask_if(ix > 0x3fe90000u); // 0.28125
    q &= ~mask_if(ix < 0x3fd33333u);
    return from_bits(q);
}

inline double kernel_cos(double x, double y) noexcept {
    const double qx = cos_qx(x);
    const double z = x * x;
    const double r = z * (C1 + z * (C2 + z * (C3 + z * (C4 + z * (C5 + z * C6)))));
    const double hz = 0.5 * z - qx;
    const double a = 1.0 - qx;
    return a - (hz - (z * r - x * y));
}

// The high words of n * pi/2 for n = 1..32 (fdlibm's npio2_hw).
constexpr int32_t kNPiO2Hw[32] = {
    0x3FF921FB, 0x400921FB, 0x4012D97C, 0x401921FB, 0x401F6A7A, 0x4022D97C, 0x4025FDBB, 0x402921FB,
    0x402C463A, 0x402F6A7A, 0x4031475C, 0x4032D97C, 0x40346B9C, 0x4035FDBB, 0x40378FDB, 0x403921FB,
    0x403AB41B, 0x403C463A, 0x403DD85A, 0x403F6A7A, 0x40407E4C, 0x4041475C, 0x4042106C, 0x4042D97C,
    0x4043A28C, 0x40446B9C, 0x404534AC, 0x4045FDBB, 0x4046C6CB, 0x40478FDB, 0x404858EB, 0x404921FB,
};

// fdlibm's test for a first reduction step good enough (n >= 1): below 32
// multiples, x's high word is not n * pi/2's; past them, y0 lost at most 16
// bits of x's exponent (i).
inline bool no_cancellation(int32_t n, int32_t ix, int32_t i) noexcept {
    return n < 32 ? ix != kNPiO2Hw[n - 1] : i <= 16;
}

// x reduced by pi/2 into y0 + y1 (|y0 + y1| <= pi/4), returning the multiple
// of pi/2 taken. fdlibm's __ieee754_rem_pio2 below 2^19 * pi/2; above,
// reduce_pio2_huge.
int fdlibm_rem_pio2(double x, double& y0, double& y1) noexcept {
    constexpr double invpio2 = 6.36619772367581382433e-01;
    constexpr double pio2_1 = 1.57079632673412561417e+00;
    constexpr double pio2_1t = 6.07710050650619224932e-11;
    constexpr double pio2_2 = 6.07710050630396597660e-11;
    constexpr double pio2_2t = 2.02226624879595063154e-21;
    constexpr double pio2_3 = 2.02226624871116645580e-21;
    constexpr double pio2_3t = 8.47842766036889956997e-32;
    const int32_t hx = high_word(x);
    const int32_t ix = hx & 0x7fffffff;
    if (ix < 0x4002d97c) { // |x| < 3pi/4: n = +-1
        if (hx > 0) {
            double z = x - pio2_1;
            if (ix != 0x3ff921fb) {
                y0 = z - pio2_1t;
                y1 = (z - y0) - pio2_1t;
            } else { // near pi/2: 33+33+53 bits of pi
                z -= pio2_2;
                y0 = z - pio2_2t;
                y1 = (z - y0) - pio2_2t;
            }
            return 1;
        }
        double z = x + pio2_1;
        if (ix != 0x3ff921fb) {
            y0 = z + pio2_1t;
            y1 = (z - y0) + pio2_1t;
        } else {
            z += pio2_2;
            y0 = z + pio2_2t;
            y1 = (z - y0) + pio2_2t;
        }
        return -1;
    }
    if (ix <= 0x413921fb) { // |x| <= 2^19 * pi/2
        const double t = abs_f64(x);
        const int32_t n = static_cast<int32_t>(t * invpio2 + 0.5);
        const double fn = static_cast<double>(n);
        double r = t - fn * pio2_1;
        double w = fn * pio2_1t; // good to 85 bits
        y0 = r - w;
        // Cancellation is only possible where x's high word is a multiple's
        // (fdlibm's quick check, past 32 multiples the exponents compared).
        const int32_t j = ix >> 20;
        int32_t i = j - ((high_word(y0) >> 20) & 0x7ff);
        if (!no_cancellation(n, ix, i)) { // a second step, good to 118 bits
            double u = r;
            w = fn * pio2_2;
            r = u - w;
            w = fn * pio2_2t - ((u - r) - w);
            y0 = r - w;
            i = j - ((high_word(y0) >> 20) & 0x7ff);
            if (i > 49) { // a third, 151 bits
                u = r;
                w = fn * pio2_3;
                r = u - w;
                w = fn * pio2_3t - ((u - r) - w);
                y0 = r - w;
            }
        }
        y1 = (r - y0) - w;
        if (hx < 0) {
            y0 = -y0;
            y1 = -y1;
            return -n;
        }
        return n;
    }
    return reduce_pio2_huge(x, y0, y1);
}

// fdlibm_rem_pio2 for pi/4 < |x| <= 2^19 * pi/2 with no data-dependent branch:
// the medium step, its sign applied by the bits. False where fdlibm's answer
// differs: a cancellation step is due, or x is by pi/2 (its +-1 step's
// 33+33+53-bit split, ix == 0x3ff921fb).
inline bool reduce_medium(double x, int32_t ix, double& y0, double& y1, uint32_t& m) noexcept {
    constexpr double invpio2 = 6.36619772367581382433e-01;
    constexpr double pio2_1 = 1.57079632673412561417e+00;
    constexpr double pio2_1t = 6.07710050650619224932e-11;
    const double t = abs_f64(x);
    m = static_cast<uint32_t>(static_cast<int32_t>(t * invpio2 + 0.5));
    const double fn = static_cast<double>(static_cast<int32_t>(m));
    const double r = t - fn * pio2_1;
    const double w = fn * pio2_1t;
    y0 = r - w;
    y1 = (r - y0) - w;
    if (m < 32) return ix != kNPiO2Hw[m - 1];
    return (ix >> 20) - ((high_word(y0) >> 20) & 0x7ff) <= 16;
}

// True when pi/4 < |x| <= 2^19 * pi/2 (ix = |x|'s high word): one compare.
inline bool medium(int32_t ix) noexcept {
    return static_cast<uint32_t>(ix - 0x3fe921fc) <= static_cast<uint32_t>(0x413921fb - 0x3fe921fc);
}

// The sign bit of x, flipped where bit 1 of m is set, as a double's bits.
inline double sin_sign(double x, uint32_t m) noexcept {
    return from_bits((to_bits(x) ^ (static_cast<uint64_t>(m) << 62)) & kSignMask);
}

// v negated where bit 1 of flip is set: flip = n for sin, whose quadrants
// give s, c, -s, -c, and n + 1 for cos, whose give c, -s, -c, s.
inline double sign_by(double v, uint32_t flip) noexcept {
    return bit_xor(v, from_bits(static_cast<uint64_t>(flip & 2u) << 62));
}

// Evaluates kernel_sin(y0, y1) when use_cos == 0 or kernel_cos(y0, y1) when
// use_cos == 1 without branching on use_cos: one degree-4 Horner chain runs on
// kPoly[use_cos], both short tail reconstructions finish in parallel, and the
// result is selected and signed in XMM registers.
inline double eval_quadrant(double y0, double y1, uint32_t use_cos) noexcept {
    const double* K = kPoly[use_cos];
    const double qx = cos_qx(y0);
    const double z = y0 * y0;
    const double v = z * y0;
    const double p = K[0] + z * (K[1] + z * (K[2] + z * (K[3] + z * K[4])));
    const double sin_val = y0 - ((z * (0.5 * y1 - v * p) - y1) - v * S1);
    const double rc = z * (C1 + z * p);
    const double hz = 0.5 * z - qx;
    const double a = 1.0 - qx;
    const double cos_val = a - (hz - (z * rc - y0 * y1));
    return select_f64(use_cos, sin_val, cos_val);
}

// Out of line, so the fast path takes no local's address: one would give it
// a stack canary, a dozen instructions on every call.
#if defined(_MSC_VER)
#define BRASS_TRIG_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define BRASS_TRIG_NOINLINE __attribute__((noinline))
#else
#define BRASS_TRIG_NOINLINE
#endif

// fdlibm's kernels answer y0 itself for sin and 1 for cos below 2^-27; y0
// is that small only after a cancellation step.
inline bool tiny(double y0) noexcept { return (high_word(y0) & 0x7fffffff) < 0x3e400000; }

BRASS_TRIG_NOINLINE double sin_slow(double x) noexcept {
    double y0, y1;
    const uint32_t un = static_cast<uint32_t>(fdlibm_rem_pio2(x, y0, y1));
    if (tiny(y0)) return sign_by((un & 1u) ? 1.0 : y0, un);
    return sign_by((un & 1u) ? kernel_cos(y0, y1) : kernel_sin(y0, y1), un);
}

BRASS_TRIG_NOINLINE double cos_slow(double x) noexcept {
    double y0, y1;
    const uint32_t un = static_cast<uint32_t>(fdlibm_rem_pio2(x, y0, y1));
    if (tiny(y0)) return sign_by((un & 1u) ? y0 : 1.0, un + 1u);
    return sign_by((un & 1u) ? kernel_sin(y0, y1) : kernel_cos(y0, y1), un + 1u);
}

// fdlibm's __kernel_tan as V8 runs it: tan(x + y) for |x + y| <= pi/4 when
// iy is 1, -1 / tan(x + y) when iy is -1.
double kernel_tan(double x, double y, int32_t iy) noexcept {
    constexpr double T[13] = {
        3.33333333333334091986e-01, 1.33333333333201242699e-01,  5.39682539762260521377e-02,
        2.18694882948595424599e-02, 8.86323982359930005737e-03,  3.59207910759131235356e-03,
        1.45620945432529025516e-03, 5.88041240820264096874e-04,  2.46463134818469906812e-04,
        7.81794442939557092300e-05, 7.14072491382608190305e-05,  -1.85586374855275456654e-05,
        2.59073051863633712884e-05,
    };
    constexpr double pio4 = 7.85398163397448278999e-01;
    constexpr double pio4lo = 3.06161699786838301793e-17;
    // -1 / (x + r), computed carefully: its high half t, then the correction.
    auto negInverse = [](double x, double r, double w) {
        const double z = from_bits(to_bits(w) & 0xffffffff00000000ULL);
        const double v = r - (z - x);  // z + v = r + x
        const double a = -1.0 / w;
        const double t = from_bits(to_bits(a) & 0xffffffff00000000ULL);
        const double s = 1.0 + t * z;
        return t + a * (s + t * v);
    };
    const int32_t hx = high_word(x);
    const int32_t ix = hx & 0x7fffffff;
    if (ix < 0x3e300000) {  // |x| < 2^-28
        const uint32_t low = static_cast<uint32_t>(to_bits(x));
        if ((static_cast<uint32_t>(ix) | low | static_cast<uint32_t>(iy + 1)) == 0) return 1.0 / abs_f64(x);
        if (iy == 1) return x;
        return negInverse(x, y, x + y);
    }
    const bool big = ix >= 0x3fe59428;  // |x| >= 0.6744
    if (big) {
        if (hx < 0) {
            x = -x;
            y = -y;
        }
        const double z = pio4 - x;
        const double w = pio4lo - y;
        x = z + w;
        y = 0.0;
    }
    const double z = x * x;
    double w = z * z;
    // x^5 (T1 + x^4 T3 + ... + x^20 T11) + x^5 (x^2 (T2 + x^4 T4 + ... + x^20 T12))
    double r = T[1] + w * (T[3] + w * (T[5] + w * (T[7] + w * (T[9] + w * T[11]))));
    double v = z * (T[2] + w * (T[4] + w * (T[6] + w * (T[8] + w * (T[10] + w * T[12])))));
    const double s = z * x;
    r = y + z * (s * (r + v) + y);
    r += T[0] * s;
    w = x + r;
    if (big) {
        v = static_cast<double>(iy);
        return static_cast<double>(1 - ((hx >> 30) & 2)) * (v - 2.0 * (x - (w * w / (w + v) - r)));
    }
    if (iy == 1) return w;
    return negInverse(x, r, w);
}

} // namespace

double tan_f64(double x) noexcept {
    const int32_t ix = high_word(x) & 0x7fffffff;
    if (ix <= 0x3fe921fb) return kernel_tan(x, 0.0, 1);  // |x| <= pi/4
    if (ix >= 0x7ff00000) return qnan();
    double y0, y1;
    const int32_t n = fdlibm_rem_pio2(x, y0, y1);
    return kernel_tan(y0, y1, 1 - ((n & 1) << 1));
}

inline double sin_impl(double x) noexcept {
    const int32_t ix = high_word(x) & 0x7fffffff;
    double y0, y1;
    uint32_t m;
    if (medium(ix) && reduce_medium(x, ix, y0, y1, m))
        return bit_xor(eval_quadrant(y0, y1, m & 1u), sin_sign(x, m));
    if (ix <= 0x3fe921fb) return ix < 0x3e400000 ? x : kernel_sin_small(x); // |x| <= pi/4
    if (ix >= 0x7ff00000) return qnan();
    return sin_slow(x);
}

inline double cos_impl(double x) noexcept {
    const int32_t ix = high_word(x) & 0x7fffffff;
    double y0, y1;
    uint32_t m;
    if (medium(ix) && reduce_medium(x, ix, y0, y1, m)) return sign_by(eval_quadrant(y0, y1, (m ^ 1u) & 1u), m + 1u);
    if (ix <= 0x3fe921fb) return ix < 0x3e400000 ? 1.0 : kernel_cos(x, 0.0); // |x| <= pi/4
    if (ix >= 0x7ff00000) return qnan();
    return cos_slow(x);
}

// sin_f64(x) and cos_f64(x) from one reduction: each branch below is the two
// functions' own for that range, so the results are their bits.
inline void sincos_impl(double x, double* out) noexcept {
    const int32_t ix = high_word(x) & 0x7fffffff;
    if (ix <= 0x3fe921fb) { // |x| <= pi/4
        if (ix < 0x3e400000) [[unlikely]] {
            out[0] = x;
            out[1] = 1.0;
            return;
        }
#if defined(__GNUC__) || defined(__clang__)
        const double qx = cos_qx(x);
        const double z = x * x;
        const v2df vz = {z, z};
        v2df p = kSC5 + vz * kSC6;
        p = kSC4 + vz * p;
        p = kSC3 + vz * p;
        p = kSC2 + vz * p;
        p = kSC1 + vz * p;
        const v2df pv = v2df{z * x, z} * p;
        const double ks = x + pv[0];
        const double rc = pv[1];
        const double hz = 0.5 * z - qx;
        const double a = 1.0 - qx;
        out[0] = ks;
        out[1] = a - (hz - z * rc);
#else
        out[0] = kernel_sin_small(x);
        out[1] = kernel_cos(x, 0.0);
#endif
        return;
    }
    double y0, y1;
    uint32_t m;
    if (ix <= 0x413921fb && reduce_medium(x, ix, y0, y1, m)) [[likely]] {
        const double qx = cos_qx(y0);
        const double z = y0 * y0;
        const double v = z * y0;
#if defined(__GNUC__) || defined(__clang__)
        const v2df vz = {z, z};
        v2df p = kSC5 + vz * kSC6;
        p = kSC4 + vz * p;
        p = kSC3 + vz * p;
        p = kSC2 + vz * p;
        const double ps = p[0];
        const double pc = p[1];
#else
        double ps = S5 + z * S6;
        double pc = C5 + z * C6;
        ps = S4 + z * ps;
        pc = C4 + z * pc;
        ps = S3 + z * ps;
        pc = C3 + z * pc;
        ps = S2 + z * ps;
        pc = C2 + z * pc;
#endif
        const double rc = z * (C1 + z * pc);
        const double ks = y0 - ((z * (0.5 * y1 - v * ps) - y1) - v * S1);
        const double hz = 0.5 * z - qx;
        const double a = 1.0 - qx;
        const double kc = a - (hz - (z * rc - y0 * y1));
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
        const double swap = bit_and(bit_xor(ks, kc), from_bits(0ULL - static_cast<uint64_t>(m & 1u)));
        out[0] = bit_xor(bit_xor(ks, swap), sin_sign(x, m));
        out[1] = sign_by(bit_xor(kc, swap), m + 1u);
#else
        const uint32_t odd = m & 1u;
        out[0] = bit_xor(odd ? kc : ks, sin_sign(x, m));
        out[1] = sign_by(odd ? ks : kc, m + 1u);
#endif
        return;
    }
    if (ix >= 0x7ff00000) {
        out[0] = qnan();
        out[1] = qnan();
        return;
    }
    out[0] = sin_slow(x);
    out[1] = cos_slow(x);
}

double sin_f64(double x) noexcept { return brass_sin_f64(x); }
double cos_f64(double x) noexcept { return brass_cos_f64(x); }
void sincos_f64(double x, double* out) noexcept { brass_sincos_f64(x, out); }

} // namespace brass::math

// The C entry points, the symbols compiled code calls. On x86-64 with GCC or
// clang each has two bodies, one compiled for AVX (the VEX forms take no
// register copies), and jumps through a pointer that the first call sets
// from the CPU. Not target_clones: that makes the symbol an ifunc, and the
// loader refuses a shared library's reference to an ifunc when an executable
// that links brass statically defines the symbol too ("unsatisfied circular
// dependency"), which is how bro's test executables are linked.
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#define BRASS_TRIG_BASE __attribute__((flatten))
#define BRASS_TRIG_AVX __attribute__((flatten, target("avx")))

namespace {

BRASS_TRIG_BASE double sin_base(double x) { return brass::math::sin_impl(x); }
BRASS_TRIG_BASE double cos_base(double x) { return brass::math::cos_impl(x); }
BRASS_TRIG_BASE void sincos_base(double x, double* out) { brass::math::sincos_impl(x, out); }
BRASS_TRIG_AVX double sin_avx(double x) { return brass::math::sin_impl(x); }
BRASS_TRIG_AVX double cos_avx(double x) { return brass::math::cos_impl(x); }
BRASS_TRIG_AVX void sincos_avx(double x, double* out) { brass::math::sincos_impl(x, out); }

double sin_first(double x);
double cos_first(double x);
void sincos_first(double x, double* out);

// Plain words written with the same values by any thread that gets there
// first: a race on them is between equal stores.
double (*g_sin)(double) = sin_first;
double (*g_cos)(double) = cos_first;
void (*g_sincos)(double, double*) = sincos_first;

void choose() {
    const bool avx = __builtin_cpu_supports("avx");
    g_sin = avx ? sin_avx : sin_base;
    g_cos = avx ? cos_avx : cos_base;
    g_sincos = avx ? sincos_avx : sincos_base;
}

double sin_first(double x) {
    choose();
    return g_sin(x);
}
double cos_first(double x) {
    choose();
    return g_cos(x);
}
void sincos_first(double x, double* out) {
    choose();
    g_sincos(x, out);
}

} // namespace

extern "C" {

double brass_sin_f64(double x) { return g_sin(x); }
double brass_cos_f64(double x) { return g_cos(x); }
void brass_sincos_f64(double x, double* out) { g_sincos(x, out); }

} // extern "C"
#else
extern "C" {

double brass_sin_f64(double x) { return brass::math::sin_impl(x); }
double brass_cos_f64(double x) { return brass::math::cos_impl(x); }
void brass_sincos_f64(double x, double* out) { brass::math::sincos_impl(x, out); }

} // extern "C"
#endif
