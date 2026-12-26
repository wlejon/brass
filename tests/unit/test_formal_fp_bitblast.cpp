#include "test_framework.hpp"

#include "verify/bv_blast_fp.hpp"
#include "verify/bv_cdcl_solver.hpp"
#include <brass/mir/builder.hpp>
#include <brass/mir/module.hpp>
#include <brass/verify/bv_solver.hpp>
#include <brass/verify/sat_proof.hpp>
#include <brass/verify/smt_equiv.hpp>
#include <brass/verify/verify_sha256.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace brass::verify;

namespace {

using Lit = CDCLSolver::Lit;

double f16_bits_to_double(uint16_t h) noexcept {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    if (exp == 0x1Fu) {
        if (mant == 0) return sign ? -INFINITY : INFINITY;
        return NAN;
    }
    double val = (exp == 0)
        ? std::ldexp(static_cast<double>(mant), -24)
        : std::ldexp(static_cast<double>(1024u + mant), static_cast<int>(exp) - 25);
    return sign ? -val : val;
}

uint16_t f16_ref_scale_two(uint16_t h, bool negate_sign) noexcept {
    const uint16_t sign = static_cast<uint16_t>((h >> 15) & 1u);
    const uint16_t exp = static_cast<uint16_t>((h >> 10) & 0x1Fu);
    const uint16_t mant = static_cast<uint16_t>(h & 0x3FFu);
    if (exp == 0x1Fu && mant != 0) {
        // NaN: quiet bit set, payload and sign preserved.
        return static_cast<uint16_t>(h | 0x0200u);
    }
    const uint16_t out_sign = negate_sign ? static_cast<uint16_t>(sign ^ 1u) : sign;
    if (exp == 0x1Fu || exp == 0x1Eu) {
        return static_cast<uint16_t>((out_sign << 15) | (0x1Fu << 10));
    }
    if (exp == 0) {
        const uint16_t shifted = static_cast<uint16_t>(mant << 1);
        return static_cast<uint16_t>((out_sign << 15) | shifted);
    }
    return static_cast<uint16_t>((out_sign << 15) | ((exp + 1u) << 10) | mant);
}

uint16_t f16_ref_scale_half(uint16_t h, bool negate_sign) noexcept {
    const uint16_t sign = static_cast<uint16_t>((h >> 15) & 1u);
    const uint16_t exp = static_cast<uint16_t>((h >> 10) & 0x1Fu);
    const uint16_t mant = static_cast<uint16_t>(h & 0x3FFu);
    if (exp == 0x1Fu && mant != 0) {
        return static_cast<uint16_t>(h | 0x0200u);
    }
    const uint16_t out_sign = negate_sign ? static_cast<uint16_t>(sign ^ 1u) : sign;
    if (exp == 0x1Fu) {
        return static_cast<uint16_t>((out_sign << 15) | (0x1Fu << 10));
    }
    if (exp >= 2u) {
        return static_cast<uint16_t>((out_sign << 15) | ((exp - 1u) << 10) | mant);
    }
    // exp == 1 (smallest normal) or exp == 0 (subnormal): exact IEEE-754 RNE right-shift by 1.
    const uint32_t sig = (exp == 1u ? 0x400u : 0u) | mant;
    const uint32_t dropped = sig & 1u;
    const uint32_t shifted = sig >> 1;
    const uint32_t round_up = (dropped && (shifted & 1u)) ? 1u : 0u;
    const uint32_t rounded = shifted + round_up;
    return static_cast<uint16_t>((out_sign << 15) | rounded);
}

uint16_t f16_ref_from_sign_mag(bool sign, uint16_t mag) noexcept {
    if (mag == 0) return sign ? 0x8000u : 0x0000u;
    uint32_t k = 15;
    while (k > 0 && ((mag >> k) & 1u) == 0) --k;
    const uint32_t exp = 15u + k;
    const uint32_t mant = (static_cast<uint32_t>(mag) << (10u - k)) & 0x3FFu;
    return static_cast<uint16_t>((sign ? 0x8000u : 0u) | (exp << 10) | mant);
}

uint16_t eval_sat_u16(CDCLSolver& sat, const std::vector<Lit>& in_bits,
                      const std::vector<Lit>& out_bits, uint16_t val) {
    Lit assumps[16];
    for (uint32_t i = 0; i < 16; ++i) {
        assumps[i] = ((val >> i) & 1u) ? in_bits[i] : CDCLSolver::neg(in_bits[i]);
    }
    auto st = sat.solve_assuming(std::span<const Lit>(assumps, 16), 10000);
    REQUIRE(st == SolveOutcome::Sat);
    uint16_t res = 0;
    for (uint32_t i = 0; i < 16; ++i) {
        if (sat.value_lit(out_bits[i]) == 1) res = static_cast<uint16_t>(res | (1u << i));
    }
    return res;
}

uint64_t f64_bits(double d) noexcept {
    uint64_t u = 0;
    std::memcpy(&u, &d, sizeof(double));
    return u;
}

uint32_t f32_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(float));
    return u;
}

} // namespace

TEST_CASE("FormalFpBitblast: Exhaustive All-65536 f16 Conformance And Symbolic Roundtrip LRAT Proofs") {
    // 1) Exhaustively test blast_fp_scale_two (+2.0, -2.0) and blast_fp_scale_half (+0.5, -0.5)
    //    over ALL 65,536 binary16 inputs through the actual symbolic Tseitin SAT clauses!
    for (bool neg_s : {false, true}) {
        CDCLSolver sat_two;
        std::vector<Lit> x_two(16), out_two;
        for (uint32_t i = 0; i < 16; ++i) x_two[i] = sat_two.mk_lit(sat_two.new_var());
        blast_fp_scale_two(sat_two, x_two, kFp16Spec, neg_s, out_two);
        REQUIRE_EQ(out_two.size(), size_t{16});

        CDCLSolver sat_half;
        std::vector<Lit> x_half(16), out_half;
        for (uint32_t i = 0; i < 16; ++i) x_half[i] = sat_half.mk_lit(sat_half.new_var());
        blast_fp_scale_half(sat_half, x_half, kFp16Spec, neg_s, out_half);
        REQUIRE_EQ(out_half.size(), size_t{16});

        for (uint32_t h = 0; h < 65536u; ++h) {
            const uint16_t hu = static_cast<uint16_t>(h);
            const uint16_t got_two = eval_sat_u16(sat_two, x_two, out_two, hu);
            const uint16_t exp_two = f16_ref_scale_two(hu, neg_s);
            if (got_two != exp_two) {
                std::cerr << "f16 scale_two mismatch neg=" << neg_s << " in=0x" << std::hex << hu
                          << " got=0x" << got_two << " exp=0x" << exp_two << std::dec << "\n";
                REQUIRE_EQ(got_two, exp_two);
            }
            const uint16_t got_half = eval_sat_u16(sat_half, x_half, out_half, hu);
            const uint16_t exp_half = f16_ref_scale_half(hu, neg_s);
            if (got_half != exp_half) {
                std::cerr << "f16 scale_half mismatch neg=" << neg_s << " in=0x" << std::hex << hu
                          << " got=0x" << got_half << " exp=0x" << exp_half << std::dec << "\n";
                REQUIRE_EQ(got_half, exp_half);
            }
        }
    }

    // 2) Exhaustively verify blast_fp_sign_mag_to_fp over ALL (sign in {0,1}, mag in [0, 2047])!
    {
        CDCLSolver sat;
        Lit sign_var = sat.mk_lit(sat.new_var());
        std::vector<Lit> mag_vars(11), out;
        for (uint32_t i = 0; i < 11; ++i) mag_vars[i] = sat.mk_lit(sat.new_var());
        blast_fp_sign_mag_to_fp(sat, sign_var, mag_vars, kFp16Spec, out);
        REQUIRE_EQ(out.size(), size_t{16});

        for (uint32_t s = 0; s < 2; ++s) {
            for (uint32_t m = 0; m < 2048u; ++m) {
                Lit assumps[12];
                assumps[0] = s ? sign_var : CDCLSolver::neg(sign_var);
                for (uint32_t i = 0; i < 11; ++i) {
                    assumps[1 + i] = ((m >> i) & 1u) ? mag_vars[i] : CDCLSolver::neg(mag_vars[i]);
                }
                REQUIRE(sat.solve_assuming(std::span<const Lit>(assumps, 12), 10000) == SolveOutcome::Sat);
                uint16_t got = 0;
                for (uint32_t i = 0; i < 16; ++i) {
                    if (sat.value_lit(out[i]) == 1) got = static_cast<uint16_t>(got | (1u << i));
                }
                const uint16_t exp = f16_ref_from_sign_mag(s != 0, static_cast<uint16_t>(m));
                REQUIRE_EQ(got, exp);
            }
        }
    }

    // 3) Cross-product f16 blast_fp_compare_lt conformance across all special classes.
    {
        const uint16_t samples[] = {
            0x0000u, 0x8000u, // +0, -0
            0x0001u, 0x8001u, // +/- min subnormal
            0x03FFu, 0x83FFu, // +/- max subnormal
            0x0400u, 0x8400u, // +/- min normal
            0x3C00u, 0xBC00u, // +1, -1
            0x7BFFu, 0xFBFFu, // +/- max finite
            0x7C00u, 0xFC00u, // +Inf, -Inf
            0x7C01u, 0xFC01u, // +/- sNaN
            0x7E00u, 0xFE00u, // +/- qNaN
        };
        CDCLSolver sat;
        std::vector<Lit> a(16), b(16);
        for (uint32_t i = 0; i < 16; ++i) {
            a[i] = sat.mk_lit(sat.new_var());
            b[i] = sat.mk_lit(sat.new_var());
        }
        Lit lt_lit = blast_fp_compare_lt(sat, a, b, kFp16Spec);
        for (uint16_t av : samples) {
            for (uint16_t bv : samples) {
                Lit assumps[32];
                for (uint32_t i = 0; i < 16; ++i) {
                    assumps[i] = ((av >> i) & 1u) ? a[i] : CDCLSolver::neg(a[i]);
                    assumps[16 + i] = ((bv >> i) & 1u) ? b[i] : CDCLSolver::neg(b[i]);
                }
                REQUIRE(sat.solve_assuming(std::span<const Lit>(assumps, 32), 10000) == SolveOutcome::Sat);
                const bool got = (sat.value_lit(lt_lit) == 1);
                const double da = f16_bits_to_double(av);
                const double db = f16_bits_to_double(bv);
                const bool exp = (!std::isnan(da) && !std::isnan(db) && da < db);
                REQUIRE_EQ(got, exp);
            }
        }
    }

    // 4) Symbolic LRAT-checked f16 proof: for all finite normals with exp in [2, 29],
    //    scale_half(scale_two(x)) == x AND scale_two(scale_half(x)) == x!
    {
        CDCLSolver sat;
        sat.enable_proof_recording();
        std::vector<Lit> x(16), two_x, half_two_x, half_x, two_half_x;
        for (uint32_t i = 0; i < 16; ++i) x[i] = sat.mk_lit(sat.new_var());
        blast_fp_scale_two(sat, x, kFp16Spec, false, two_x);
        blast_fp_scale_half(sat, two_x, kFp16Spec, false, half_two_x);
        blast_fp_scale_half(sat, x, kFp16Spec, false, half_x);
        blast_fp_scale_two(sat, half_x, kFp16Spec, false, two_half_x);

        // Guard: exp >= 2 (not 0 and not 1) AND exp <= 29 (not 30 and not 31).
        Lit e0 = x[10], e1 = x[11], e2 = x[12], e3 = x[13], e4 = x[14];
        Lit hi_zero = sat.mk_and(CDCLSolver::neg(e1),
                                 sat.mk_and(CDCLSolver::neg(e2),
                                            sat.mk_and(CDCLSolver::neg(e3), CDCLSolver::neg(e4))));
        Lit hi_ones = sat.mk_and(e1, sat.mk_and(e2, sat.mk_and(e3, e4)));
        Lit in_safe_range = sat.mk_and(CDCLSolver::neg(hi_zero), CDCLSolver::neg(hi_ones));

        Lit diff = sat.false_lit();
        for (uint32_t i = 0; i < 16; ++i) {
            diff = sat.mk_or(diff, sat.mk_xor(half_two_x[i], x[i]));
            diff = sat.mk_or(diff, sat.mk_xor(two_half_x[i], x[i]));
        }
        Lit bad = sat.mk_and(in_safe_range, diff);
        sat.add_clause(bad);
        CHECK(sat.solve(50000) == SolveOutcome::Unsat);
        auto p = sat.extract_proof();
        SatProofCheckResult chk = verify_lrat_proof(p);
        CHECK(chk.valid);
        CHECK(chk.steps_checked > 0);
        (void)e0;
    }
}

TEST_CASE("FormalFpBitblast: Special-Class f32/f64 FMul (+-1, +-2, +-0.5) And SiToFp(f32) Certified Proofs") {
    CertifiedSolveOptions copts;
    copts.max_sat_conflicts = 50000;
    copts.require_checked_proof = true;
    copts.prefer_lrat_only = true;
    copts.retain_sat_proof = true;

    // 1) FMul(x, 2.0) == FAdd(x, x) for ALL f32 and ALL f64 bit patterns (including NaN/Inf/subnormal/-0)!
    for (uint32_t w : {32u, 64u}) {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId x = ctx.make_var("x", w, /*is_fp=*/true);
        BVNodeId c2 = ctx.make_const(w == 32 ? f32_bits(2.0f) : f64_bits(2.0), w);
        BVNodeId m2 = ctx.make_binary(BVOp::FMul, x, c2, w);
        BVNodeId a2 = ctx.make_binary(BVOp::FAdd, x, x, w);
        BVNodeId diff = ctx.make_binary(BVOp::Ne, m2, a2, 1);
        auto res = solve_nonzero_certified(ctx, diff, copts);
        CHECK(res.status == SolveOutcome::Unsat);
        CHECK(res.independently_verified);
        CHECK(res.cert_kind == ProofCertificateKind::LratSatProof);
    }

    // 2) FMul(x, -2.0) == FNeg(FMul(x, 2.0)) on all non-NaN f32/f64, AND differs on sNaN (sign preserved)!
    for (uint32_t w : {32u, 64u}) {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId x = ctx.make_var("x", w, /*is_fp=*/true);
        BVNodeId c2 = ctx.make_const(w == 32 ? f32_bits(2.0f) : f64_bits(2.0), w);
        BVNodeId cn2 = ctx.make_const(w == 32 ? f32_bits(-2.0f) : f64_bits(-2.0), w);
        BVNodeId mn2 = ctx.make_binary(BVOp::FMul, x, cn2, w);
        BVNodeId neg_m2 = ctx.make_unary(BVOp::FNeg, ctx.make_binary(BVOp::FMul, x, c2, w), w);
        BVNodeId not_nan = ctx.make_binary(BVOp::FEq, x, x, 1);
        BVNodeId bad = ctx.make_binary(BVOp::And, not_nan, ctx.make_binary(BVOp::Ne, mn2, neg_m2, 1), 1);
        auto res = solve_nonzero_certified(ctx, bad, copts);
        CHECK(res.status == SolveOutcome::Unsat);
        CHECK(res.independently_verified);
        CHECK(res.cert_kind == ProofCertificateKind::LratSatProof);

        // Negative: without `not_nan`, NaN preserves sign under `* -2.0` but flips under `FNeg`, so SAT!
        BVNodeId unguarded = ctx.make_binary(BVOp::Ne, mn2, neg_m2, 1);
        auto cex = solve_nonzero_certified(ctx, unguarded, copts);
        CHECK(cex.status == SolveOutcome::Sat);
        CHECK(cex.independently_verified);
    }

    // 3) FMul(FMul(x, -0.5), -2.0) == x on all normal f32/f64 (exp in [2, max-1]),
    //    AND FMul(x, 0.5) edge-case conformance vs eval_concrete on RNE tie-to-even subnormals!
    for (uint32_t w : {32u, 64u}) {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId x = ctx.make_var("x", w, /*is_fp=*/true);
        BVNodeId ch = ctx.make_const(w == 32 ? f32_bits(-0.5f) : f64_bits(-0.5), w);
        BVNodeId c2 = ctx.make_const(w == 32 ? f32_bits(-2.0f) : f64_bits(-2.0), w);
        BVNodeId rt = ctx.make_binary(BVOp::FMul, ctx.make_binary(BVOp::FMul, x, ch, w), c2, w);
        BVNodeId exp = (w == 32) ? ctx.make_extract(x, 30, 23) : ctx.make_extract(x, 62, 52);
        const uint32_t ew = (w == 32) ? 8u : 11u;
        const uint64_t emax = (w == 32) ? 0xFEULL : 0x7FEULL;
        BVNodeId ok_exp = ctx.make_binary(
            BVOp::And,
            ctx.make_binary(BVOp::Uge, exp, ctx.make_const(2, ew), 1),
            ctx.make_binary(BVOp::Ule, exp, ctx.make_const(emax, ew), 1), 1);
        BVNodeId bad = ctx.make_binary(BVOp::And, ok_exp, ctx.make_binary(BVOp::Ne, rt, x, 1), 1);
        auto res = solve_nonzero_certified(ctx, bad, copts);
        CHECK(res.status == SolveOutcome::Unsat);
        CHECK(res.independently_verified);
        CHECK(res.cert_kind == ProofCertificateKind::LratSatProof);

        // Negative: when exp == 1 and LSB is 1, `* 0.5` rounds subnormal so `* 2.0` != x -> SAT!
        BVNodeId exp_is_1 = ctx.make_binary(BVOp::Eq, exp, ctx.make_const(1, ew), 1);
        BVNodeId bad_e1 = ctx.make_binary(BVOp::And, exp_is_1, ctx.make_binary(BVOp::Ne, rt, x, 1), 1);
        auto cex = solve_nonzero_certified(ctx, bad_e1, copts);
        CHECK(cex.status == SolveOutcome::Sat);
        CHECK(cex.independently_verified);
    }

    // 4) Subnormal & exp==1 RNE tie-to-even boundary conformance for f32 and f64 `* ±0.5` vs eval_concrete.
    {
        const uint32_t f32_edges[] = {
            0x00000000u, 0x80000000u, 0x00000001u, 0x00000002u, 0x00000003u,
            0x007FFFFFu, 0x00800000u, 0x00800001u, 0x00800003u, 0x00FFFFFFu,
            0x80FFFFFFu, 0x7F800000u, 0xFF800000u, 0x7F800001u, 0xFFC00005u
        };
        for (uint32_t bits : f32_edges) {
            for (float scale : {0.5f, -0.5f, 2.0f, -2.0f}) {
                BVContext ctx(/*raw_no_rewrite=*/true);
                BVNodeId x = ctx.make_var("x", 32, /*is_fp=*/true);
                BVNodeId y = ctx.make_binary(BVOp::FMul, x, ctx.make_const(f32_bits(scale), 32), 32);
                const uint64_t expected = ctx.eval_concrete(y, {bits});
                BVNodeId bad = ctx.make_binary(
                    BVOp::And,
                    ctx.make_binary(BVOp::Eq, x, ctx.make_const(bits, 32), 1),
                    ctx.make_binary(BVOp::Ne, y, ctx.make_const(expected, 32), 1), 1);
                auto res = solve_nonzero_certified(ctx, bad, copts);
                CHECK(res.status == SolveOutcome::Unsat);
                CHECK(res.independently_verified);
            }
        }
        const uint64_t f64_edges[] = {
            0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000001ULL, 0x0000000000000003ULL,
            0x000FFFFFFFFFFFFFULL, 0x0010000000000000ULL, 0x0010000000000001ULL, 0x0010000000000003ULL,
            0x001FFFFFFFFFFFFFULL, 0x801FFFFFFFFFFFFFULL, 0x7FF0000000000000ULL, 0x7FF0000000000001ULL
        };
        for (uint64_t bits : f64_edges) {
            for (double scale : {0.5, -0.5, 2.0, -2.0}) {
                BVContext ctx(/*raw_no_rewrite=*/true);
                BVNodeId x = ctx.make_var("x", 64, /*is_fp=*/true);
                BVNodeId y = ctx.make_binary(BVOp::FMul, x, ctx.make_const(f64_bits(scale), 64), 64);
                const uint64_t expected = ctx.eval_concrete(y, {bits});
                BVNodeId bad = ctx.make_binary(
                    BVOp::And,
                    ctx.make_binary(BVOp::Eq, x, ctx.make_const(bits, 64), 1),
                    ctx.make_binary(BVOp::Ne, y, ctx.make_const(expected, 64), 1), 1);
                auto res = solve_nonzero_certified(ctx, bad, copts);
                CHECK(res.status == SolveOutcome::Unsat);
                CHECK(res.independently_verified);
            }
        }
    }

    // 5) Exact SiToFp(i16 -> f32) -> FpExt(f32 -> f64) == SiToFp(i16 -> f64) for ALL i16!
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId x16 = ctx.make_var("x16", 16);
        BVNodeId f32v = ctx.make_unary(BVOp::SiToFp, x16, 32);
        BVNodeId f64_via_32 = ctx.make_unary(BVOp::FpExt, f32v, 64);
        BVNodeId f64_direct = ctx.make_unary(BVOp::SiToFp, x16, 64);
        BVNodeId bad = ctx.make_binary(BVOp::Ne, f64_via_32, f64_direct, 1);
        auto res = solve_nonzero_certified(ctx, bad, copts);
        CHECK(res.status == SolveOutcome::Unsat);
        CHECK(res.independently_verified);
        CHECK(res.cert_kind == ProofCertificateKind::LratSatProof);
    }
}

TEST_CASE("FormalFpBitblast: Exact Bounded-Integer FMul (<=26-bit & i32*const) And IEEE-754 -0.0 Soundness") {
    CertifiedSolveOptions copts;
    copts.max_sat_conflicts = 100000;
    copts.require_checked_proof = true;
    copts.prefer_lrat_only = true;
    copts.retain_sat_proof = true;

    // 1) Masked u16 * u16 in f64 matches exact 64-bit integer product (raw_no_rewrite=true + LRAT)!
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId a32 = ctx.make_var("a", 32);
        BVNodeId b32 = ctx.make_var("b", 32);
        BVNodeId ax = ctx.make_binary(BVOp::And, a32, ctx.make_const(0xFFFF, 32), 32);
        BVNodeId bx = ctx.make_binary(BVOp::And, b32, ctx.make_const(0xFFFF, 32), 32);
        BVNodeId fa = ctx.make_unary(BVOp::SiToFp, ctx.make_sext(ax, 32), 64);
        BVNodeId fb = ctx.make_unary(BVOp::SiToFp, ctx.make_sext(bx, 32), 64);
        BVNodeId fprod = ctx.make_binary(BVOp::FMul, fa, fb, 64);
        BVNodeId back64 = ctx.make_unary(BVOp::FpToSi, fprod, 64);
        BVNodeId iprod = ctx.make_binary(BVOp::Mul, ctx.make_zext(ax, 32), ctx.make_zext(bx, 32), 64);
        BVNodeId bad = ctx.make_binary(BVOp::Ne, back64, iprod, 1);
        auto res = solve_nonzero_certified(ctx, bad, copts);
        CHECK(res.status == SolveOutcome::Unsat);
        CHECK(res.independently_verified);
        CHECK(res.cert_kind == ProofCertificateKind::LratSatProof);
    }

    // 2) Full 26-bit signed * 26-bit signed via AShr narrowing -> exact f64 product!
    //    Check both exact round-trip to i64 AND commutativity FMul(a, b) == FMul(b, a).
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId a = ctx.make_var("a", 32);
        BVNodeId b = ctx.make_var("b", 32);
        BVNodeId a26 = ctx.make_binary(BVOp::AShr, a, ctx.make_const(6, 32), 32);
        BVNodeId b26 = ctx.make_binary(BVOp::AShr, b, ctx.make_const(6, 32), 32);
        BVNodeId fa = ctx.make_unary(BVOp::SiToFp, ctx.make_sext(a26, 32), 64);
        BVNodeId fb = ctx.make_unary(BVOp::SiToFp, ctx.make_sext(b26, 32), 64);
        BVNodeId p_ab = ctx.make_binary(BVOp::FMul, fa, fb, 64);
        BVNodeId p_ba = ctx.make_binary(BVOp::FMul, fb, fa, 64);
        BVNodeId bad_comm = ctx.make_binary(BVOp::Ne, p_ab, p_ba, 1);
        auto rcomm = solve_nonzero_certified(ctx, bad_comm, copts);
        CHECK(rcomm.status == SolveOutcome::Unsat);
        CHECK(rcomm.independently_verified);
        CHECK(rcomm.cert_kind == ProofCertificateKind::LratSatProof);

        // Verify exact value at extreme 26-bit boundary (-2^25 * -2^25 = +2^50, -2^25 * +2^25-1, etc.)
        BVNodeId back64 = ctx.make_unary(BVOp::FpToSi, p_ab, 64);
        BVNodeId is_min = ctx.make_binary(
            BVOp::And,
            ctx.make_binary(BVOp::Eq, a26, ctx.make_const(static_cast<uint32_t>(-(1 << 25)), 32), 1),
            ctx.make_binary(BVOp::Eq, b26, ctx.make_const(static_cast<uint32_t>(-(1 << 25)), 32), 1), 1);
        BVNodeId bad_min = ctx.make_binary(
            BVOp::And, is_min,
            ctx.make_binary(BVOp::Ne, back64, ctx.make_const(1ULL << 50, 64), 1), 1);
        auto rmin = solve_nonzero_certified(ctx, bad_min, copts);
        CHECK(rmin.status == SolveOutcome::Unsat);
        CHECK(rmin.independently_verified);
    }

    // 3) Full 32-bit signed i32 * constant 1000000.0 (wa=32, wb=21 -> wa+wb=53 <= 54) matches exact i64 mul!
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId a32 = ctx.make_var("a", 32);
        BVNodeId a64 = ctx.make_sext(a32, 32);
        BVNodeId fa = ctx.make_unary(BVOp::SiToFp, a64, 64);
        BVNodeId fprod = ctx.make_binary(BVOp::FMul, fa, ctx.make_const(f64_bits(1000000.0), 64), 64);
        BVNodeId back64 = ctx.make_unary(BVOp::FpToSi, fprod, 64);
        BVNodeId exact64 = ctx.make_binary(BVOp::Mul, a64, ctx.make_const(1000000ULL, 64), 64);
        BVNodeId bad = ctx.make_binary(BVOp::Ne, back64, exact64, 1);
        auto res = solve_nonzero_certified(ctx, bad, copts);
        CHECK(res.status == SolveOutcome::Unsat);
        CHECK(res.independently_verified);
        CHECK(res.cert_kind == ProofCertificateKind::LratSatProof);
    }

    // 4) Strict IEEE-754 -0.0 sign-of-zero preservation across FMul, FAdd, FSub, FNeg, FAbs!
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId a32 = ctx.make_var("a", 32);
        BVNodeId fa = ctx.make_unary(BVOp::SiToFp, ctx.make_sext(a32, 32), 64);
        BVNodeId fz = ctx.make_unary(BVOp::SiToFp, ctx.make_const(0, 32), 64);
        BVNodeId prod_zero = ctx.make_binary(BVOp::FMul, fa, fz, 64);
        BVNodeId expected_sign = ctx.make_extract(a32, 31, 31);
        BVNodeId got_sign = ctx.make_extract(prod_zero, 63, 63);
        BVNodeId got_mag = ctx.make_extract(prod_zero, 62, 0);

        // For ALL i32 a: a * +0.0 has magnitude 0 and sign bit (a < 0)!
        BVNodeId bad_sign_zero = ctx.make_binary(
            BVOp::Or,
            ctx.make_binary(BVOp::Ne, got_sign, expected_sign, 1),
            ctx.make_binary(BVOp::Ne, got_mag, ctx.make_const(0, 63), 1), 1);
        auto r1 = solve_nonzero_certified(ctx, bad_sign_zero, copts);
        CHECK(r1.status == SolveOutcome::Unsat);
        CHECK(r1.independently_verified);
        CHECK(r1.cert_kind == ProofCertificateKind::LratSatProof);

        // Negative: claiming `a * +0.0 == +0.0` (bit-equal) MUST be SAT (counterexample a < 0)!
        BVNodeId claim_pos = ctx.make_binary(BVOp::Ne, prod_zero, ctx.make_const(0, 64), 1);
        auto cex = solve_nonzero_certified(ctx, claim_pos, copts);
        CHECK(cex.status == SolveOutcome::Sat);
        CHECK(cex.independently_verified);

        // Verify chained -0.0 arithmetic:
        //   neg_zero = (-5.0) * (+0.0)
        //   neg_zero + (-0.0) == -0.0
        //   neg_zero + (+0.0) == +0.0
        //   neg_zero - (+0.0) == -0.0
        //   neg_zero - (-0.0) == +0.0
        //   FAbs(neg_zero)    == +0.0
        //   FNeg(neg_zero)    == +0.0
        BVNodeId nz = ctx.make_binary(
            BVOp::FMul,
            ctx.make_unary(BVOp::SiToFp, ctx.make_const(static_cast<uint32_t>(-5), 32), 64),
            fz, 64);
        BVNodeId c_nz = ctx.make_const(0x8000000000000000ULL, 64);
        BVNodeId c_pz = ctx.make_const(0x0000000000000000ULL, 64);

        BVNodeId b1 = ctx.make_binary(BVOp::Ne, ctx.make_binary(BVOp::FAdd, nz, c_nz, 64), c_nz, 1);
        BVNodeId b2 = ctx.make_binary(BVOp::Ne, ctx.make_binary(BVOp::FAdd, nz, c_pz, 64), c_pz, 1);
        BVNodeId b3 = ctx.make_binary(BVOp::Ne, ctx.make_binary(BVOp::FSub, nz, c_pz, 64), c_nz, 1);
        BVNodeId b4 = ctx.make_binary(BVOp::Ne, ctx.make_binary(BVOp::FSub, nz, c_nz, 64), c_pz, 1);
        BVNodeId b5 = ctx.make_binary(BVOp::Ne, ctx.make_unary(BVOp::FAbs, nz, 64), c_pz, 1);
        BVNodeId b6 = ctx.make_binary(BVOp::Ne, ctx.make_unary(BVOp::FNeg, nz, 64), c_pz, 1);
        BVNodeId any_bad = ctx.make_binary(
            BVOp::Or, ctx.make_binary(BVOp::Or, b1, b2, 1),
            ctx.make_binary(BVOp::Or, ctx.make_binary(BVOp::Or, b3, b4, 1),
                            ctx.make_binary(BVOp::Or, b5, b6, 1), 1), 1);
        auto r2 = solve_nonzero_certified(ctx, any_bad, copts);
        CHECK(r2.status == SolveOutcome::Unsat);
        CHECK(r2.independently_verified);
    }

    // 5) Fail-closed width bound check: full i32 * i32 can exceed 2^53 (e.g. 2^30 * 2^30 = 2^60,
    //    or (2^27 + 1) * (2^27 + 1) rounds in f64!), so MUST NOT spuriously return Unsat!
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId a32 = ctx.make_var("a", 32);
        BVNodeId b32 = ctx.make_var("b", 32);
        BVNodeId fa = ctx.make_unary(BVOp::SiToFp, ctx.make_sext(a32, 32), 64);
        BVNodeId fb = ctx.make_unary(BVOp::SiToFp, ctx.make_sext(b32, 32), 64);
        BVNodeId fp = ctx.make_binary(BVOp::FMul, fa, fb, 64);
        BVNodeId ip = ctx.make_binary(BVOp::Mul, ctx.make_sext(a32, 32), ctx.make_sext(b32, 32), 64);
        BVNodeId bad = ctx.make_binary(BVOp::Ne, ctx.make_unary(BVOp::FpToSi, fp, 64), ip, 1);
        auto res = solve_nonzero_certified(ctx, bad, copts);
        CHECK(res.status != SolveOutcome::Unsat);
    }

    // 6) Exact boundary checks:
    //    (a) FMul wa+wb == 54 (27-bit * 27-bit: (-2^26)*(-2^26) == +2^52 via FpToSi fallback) vs wa+wb == 55 fail-closed
    //    (b) SiToFp(f32) eff_w == 24 (-2^23, +2^23-1) exact vs eff_w == 25 fail-closed
    //    (c) Const boundaries -2^52 and +2^52 - 1 exact vs +2^52 fail-closed
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId a = ctx.make_var("a", 32);
        BVNodeId b = ctx.make_var("b", 32);
        BVNodeId a27 = ctx.make_binary(BVOp::AShr, a, ctx.make_const(5, 32), 32);
        BVNodeId b27 = ctx.make_binary(BVOp::AShr, b, ctx.make_const(5, 32), 32);
        BVNodeId fp27 = ctx.make_binary(
            BVOp::FMul,
            ctx.make_unary(BVOp::SiToFp, ctx.make_sext(a27, 32), 64),
            ctx.make_unary(BVOp::SiToFp, ctx.make_sext(b27, 32), 64), 64);
        BVNodeId is_min27 = ctx.make_binary(
            BVOp::And,
            ctx.make_binary(BVOp::Eq, a27, ctx.make_const(static_cast<uint32_t>(-(1 << 26)), 32), 1),
            ctx.make_binary(BVOp::Eq, b27, ctx.make_const(static_cast<uint32_t>(-(1 << 26)), 32), 1), 1);
        BVNodeId bad27 = ctx.make_binary(
            BVOp::And, is_min27,
            ctx.make_binary(BVOp::Ne, ctx.make_unary(BVOp::FpToSi, fp27, 64), ctx.make_const(1ULL << 52, 64), 1), 1);
        auto r27 = solve_nonzero_certified(ctx, bad27, copts);
        CHECK(r27.status == SolveOutcome::Unsat);
        CHECK(r27.independently_verified);

        // wa+wb == 55 (28-bit * 27-bit) must fail closed (never Unsat on false claim).
        BVNodeId a28 = ctx.make_binary(BVOp::AShr, a, ctx.make_const(4, 32), 32);
        BVNodeId fp55 = ctx.make_binary(
            BVOp::FMul,
            ctx.make_unary(BVOp::SiToFp, ctx.make_sext(a28, 32), 64),
            ctx.make_unary(BVOp::SiToFp, ctx.make_sext(b27, 32), 64), 64);
        BVNodeId bad55 = ctx.make_binary(
            BVOp::Ne, ctx.make_unary(BVOp::FpToSi, fp55, 64),
            ctx.make_binary(BVOp::Mul, ctx.make_sext(a28, 32), ctx.make_sext(b27, 32), 64), 1);
        CHECK(solve_nonzero_certified(ctx, bad55, copts).status != SolveOutcome::Unsat);

        // SiToFp(f32): eff_w == 24 exact, eff_w == 25 fail-closed.
        BVNodeId x24 = ctx.make_binary(BVOp::AShr, a, ctx.make_const(8, 32), 32);
        BVNodeId f32_24 = ctx.make_unary(BVOp::SiToFp, x24, 32);
        BVNodeId bad24 = ctx.make_binary(
            BVOp::Ne, ctx.make_unary(BVOp::FpExt, f32_24, 64), ctx.make_unary(BVOp::SiToFp, x24, 64), 1);
        auto r24 = solve_nonzero_certified(ctx, bad24, copts);
        CHECK(r24.status == SolveOutcome::Unsat);
        CHECK(r24.independently_verified);

        BVNodeId x25 = ctx.make_binary(BVOp::AShr, a, ctx.make_const(7, 32), 32);
        BVNodeId f32_25 = ctx.make_unary(BVOp::SiToFp, x25, 32);
        BVNodeId bad25 = ctx.make_binary(
            BVOp::Ne, ctx.make_unary(BVOp::FpExt, f32_25, 64), ctx.make_unary(BVOp::SiToFp, x25, 64), 1);
        CHECK(solve_nonzero_certified(ctx, bad25, copts).status != SolveOutcome::Unsat);

        // Const exact boundaries: -2^52 and +2^52 - 1 succeed via FpToSi, +2^52 fails closed in FAdd.
        BVNodeId c_lo = ctx.make_const(f64_bits(-4503599627370496.0), 64);
        BVNodeId c_hi = ctx.make_const(f64_bits(4503599627370495.0), 64);
        BVNodeId bad_c = ctx.make_binary(
            BVOp::Or,
            ctx.make_binary(BVOp::Ne, ctx.make_unary(BVOp::FpToSi, c_lo, 64),
                            ctx.make_const(static_cast<uint64_t>(-(1LL << 52)), 64), 1),
            ctx.make_binary(BVOp::Ne, ctx.make_unary(BVOp::FpToSi, c_hi, 64),
                            ctx.make_const((1ULL << 52) - 1ULL, 64), 1), 1);
        auto rc = solve_nonzero_certified(ctx, bad_c, copts);
        CHECK(rc.status == SolveOutcome::Unsat);
        CHECK(rc.independently_verified);

        BVNodeId c_oob = ctx.make_const(f64_bits(4503599627370496.0), 64);
        BVNodeId sum_oob = ctx.make_binary(BVOp::FAdd, c_oob, ctx.make_const(f64_bits(1.0), 64), 64);
        BVNodeId false_claim = ctx.make_binary(BVOp::Ne, sum_oob, c_oob, 1);
        CHECK(solve_nonzero_certified(ctx, false_claim, copts).status != SolveOutcome::Unsat);
    }

    // 7. Exhaustive all-65,536 f16 IEEE-754 verification of blast_fp_floor_ceil (floor & ceil)
    //    plus symbolic f32/f64 LRAT identities (`floor(-x) == -ceil(x)`, `-0.0` preservation,
    //    integral fixed-point, NaN/Inf, and negative counterexample check).
    {
        auto encode_f16_exact_double = [](double d, bool orig_sign) -> uint16_t {
            if (d == 0.0) return orig_sign ? 0x8000u : 0x0000u;
            const bool neg = std::signbit(d);
            const double ad = std::fabs(d);
            if (std::isinf(ad)) return static_cast<uint16_t>((neg ? 0x8000u : 0x0000u) | 0x7C00u);
            int e = 0;
            const double m = std::frexp(ad, &e);  // ad = m * 2^e, m in [0.5, 1.0)
            const uint32_t exp_biased = static_cast<uint32_t>(e - 1 + 15);
            const uint32_t mant = static_cast<uint32_t>(std::llround((m * 2.0 - 1.0) * 1024.0)) & 0x3FFu;
            return static_cast<uint16_t>((neg ? 0x8000u : 0x0000u) | (exp_biased << 10) | mant);
        };
        for (bool is_ceil : {false, true}) {
            CDCLSolver sat;
            std::vector<Lit> x_fc(16), out_fc;
            for (uint32_t i = 0; i < 16; ++i) x_fc[i] = sat.mk_lit(sat.new_var());
            blast_fp_floor_ceil(sat, x_fc, kFp16Spec, is_ceil, out_fc);
            REQUIRE_EQ(out_fc.size(), size_t{16});

            uint32_t mismatches = 0;
            for (uint32_t raw = 0; raw < 65536u; ++raw) {
                const uint16_t h = static_cast<uint16_t>(raw);
                const uint16_t exp = static_cast<uint16_t>((h >> 10) & 0x1Fu);
                const uint16_t mant = static_cast<uint16_t>(h & 0x3FFu);
                uint16_t expected = 0;
                if (exp == 0x1Fu && mant != 0) {
                    expected = static_cast<uint16_t>(h | 0x0200u);
                } else {
                    const double dv = f16_bits_to_double(h);
                    const double rv = is_ceil ? std::ceil(dv) : std::floor(dv);
                    expected = encode_f16_exact_double(rv, ((h >> 15) & 1u) != 0);
                }
                const uint16_t got = eval_sat_u16(sat, x_fc, out_fc, h);
                if (got != expected) ++mismatches;
            }
            CHECK(mismatches == 0u);
        }

        // Symbolic f32 and f64 LRAT identities: floor(-x) == -ceil(x) (exact bit-for-bit incl. -0.0 & NaNs!).
        for (uint32_t fw : {32u, 64u}) {
            BVContext ctx;
            BVNodeId x = ctx.make_var("x_fc", fw, false);
            BVNodeId lhs = ctx.make_unary(BVOp::FFloor, ctx.make_unary(BVOp::FNeg, x, fw), fw);
            BVNodeId rhs = ctx.make_unary(BVOp::FNeg, ctx.make_unary(BVOp::FCeil, x, fw), fw);
            BVNodeId bad = ctx.make_binary(BVOp::Ne, lhs, rhs, 1);
            auto r = solve_nonzero_certified(ctx, bad, copts);
            CHECK(r.status == SolveOutcome::Unsat);
            CHECK(r.independently_verified);

            // Idempotence: floor(floor(x)) == floor(x) and ceil(ceil(x)) == ceil(x) (exact bits for non-NaN).
            BVNodeId not_nan = ctx.make_binary(BVOp::FEq, x, x, 1);
            BVNodeId fl = ctx.make_unary(BVOp::FFloor, x, fw);
            BVNodeId cl = ctx.make_unary(BVOp::FCeil, x, fw);
            BVNodeId bad_idem = ctx.make_binary(
                BVOp::And, not_nan,
                ctx.make_binary(BVOp::Or,
                    ctx.make_binary(BVOp::Ne, ctx.make_unary(BVOp::FFloor, fl, fw), fl, 1),
                    ctx.make_binary(BVOp::Ne, ctx.make_unary(BVOp::FCeil, cl, fw), cl, 1), 1), 1);
            auto r2 = solve_nonzero_certified(ctx, bad_idem, copts);
            CHECK(r2.status == SolveOutcome::Unsat);
            CHECK(r2.independently_verified);

            // Negative check: floor(x) != ceil(x) is SAT (e.g. fractional x = 0.5).
            BVNodeId diff_fc = ctx.make_binary(BVOp::And, not_nan, ctx.make_binary(BVOp::Ne, fl, cl, 1), 1);
            CHECK(solve_nonzero_certified(ctx, diff_fc, copts).status == SolveOutcome::Sat);
        }

        // 8. Exhaustive all-65,536 f16 IEEE-754 verification of blast_fp_trunc and blast_fp_round
        //    plus symbolic f32/f64 LRAT identities (`FTrunc(x) == Ite(sign(x), FCeil(x), FFloor(x))`,
        //    odd symmetry, idempotence, and negative counterexample checks).
        for (bool is_round : {false, true}) {
            CDCLSolver sat;
            std::vector<Lit> x_tr(16), out_tr;
            for (uint32_t i = 0; i < 16; ++i) x_tr[i] = sat.mk_lit(sat.new_var());
            if (is_round) blast_fp_round(sat, x_tr, kFp16Spec, out_tr);
            else blast_fp_trunc(sat, x_tr, kFp16Spec, out_tr);
            REQUIRE_EQ(out_tr.size(), size_t{16});

            uint32_t mismatches = 0;
            for (uint32_t raw = 0; raw < 65536u; ++raw) {
                const uint16_t h = static_cast<uint16_t>(raw);
                const uint16_t exp = static_cast<uint16_t>((h >> 10) & 0x1Fu);
                const uint16_t mant = static_cast<uint16_t>(h & 0x3FFu);
                uint16_t expected = 0;
                if (exp == 0x1Fu && mant != 0) {
                    expected = static_cast<uint16_t>(h | 0x0200u);
                } else {
                    const double dv = f16_bits_to_double(h);
                    const double rv = is_round ? std::round(dv) : std::trunc(dv);
                    expected = encode_f16_exact_double(rv, ((h >> 15) & 1u) != 0);
                }
                const uint16_t got = eval_sat_u16(sat, x_tr, out_tr, h);
                if (got != expected) ++mismatches;
            }
            CHECK(mismatches == 0u);
        }

        for (uint32_t fw : {32u, 64u}) {
            BVContext ctx;
            BVNodeId x = ctx.make_var("x_tr", fw, false);
            BVNodeId sign = ctx.make_extract(x, fw - 1u, fw - 1u);
            BVNodeId tr = ctx.make_unary(BVOp::FTrunc, x, fw);
            BVNodeId rd = ctx.make_unary(BVOp::FRound, x, fw);
            BVNodeId fl = ctx.make_unary(BVOp::FFloor, x, fw);
            BVNodeId cl = ctx.make_unary(BVOp::FCeil, x, fw);
            BVNodeId not_nan = ctx.make_binary(BVOp::FEq, x, x, 1);

            // Exact equivalence: FTrunc(x) == Ite(sign(x), FCeil(x), FFloor(x)) for ALL bit patterns!
            BVNodeId tr_via_fc = ctx.make_ite(sign, cl, fl);
            auto r_eq = solve_nonzero_certified(ctx, ctx.make_binary(BVOp::Ne, tr, tr_via_fc, 1), copts);
            CHECK(r_eq.status == SolveOutcome::Unsat);
            CHECK(r_eq.independently_verified);

            // Odd symmetry: FTrunc(-x) == -FTrunc(x) and FRound(-x) == -FRound(x) (exact bits, incl. -0.0 & NaNs!).
            BVNodeId neg_x = ctx.make_unary(BVOp::FNeg, x, fw);
            BVNodeId bad_odd = ctx.make_binary(
                BVOp::Or,
                ctx.make_binary(BVOp::Ne, ctx.make_unary(BVOp::FTrunc, neg_x, fw), ctx.make_unary(BVOp::FNeg, tr, fw), 1),
                ctx.make_binary(BVOp::Ne, ctx.make_unary(BVOp::FRound, neg_x, fw), ctx.make_unary(BVOp::FNeg, rd, fw), 1), 1);
            auto r_odd = solve_nonzero_certified(ctx, bad_odd, copts);
            CHECK(r_odd.status == SolveOutcome::Unsat);
            CHECK(r_odd.independently_verified);

            // Idempotence: FTrunc(FTrunc(x)) == FTrunc(x) and FRound(FRound(x)) == FRound(x).
            BVNodeId bad_id = ctx.make_binary(
                BVOp::And, not_nan,
                ctx.make_binary(BVOp::Or,
                    ctx.make_binary(BVOp::Ne, ctx.make_unary(BVOp::FTrunc, tr, fw), tr, 1),
                    ctx.make_binary(BVOp::Ne, ctx.make_unary(BVOp::FRound, rd, fw), rd, 1), 1), 1);
            auto r_id = solve_nonzero_certified(ctx, bad_id, copts);
            CHECK(r_id.status == SolveOutcome::Unsat);
            CHECK(r_id.independently_verified);

            // Negative checks: FTrunc(x) != FFloor(x) (SAT on -0.5) and FRound(x) != FTrunc(x) (SAT on 0.5).
            CHECK(solve_nonzero_certified(ctx, ctx.make_binary(BVOp::And, not_nan, ctx.make_binary(BVOp::Ne, tr, fl, 1), 1), copts).status == SolveOutcome::Sat);
            CHECK(solve_nonzero_certified(ctx, ctx.make_binary(BVOp::And, not_nan, ctx.make_binary(BVOp::Ne, rd, tr, 1), 1), copts).status == SolveOutcome::Sat);
        }
    }
}

TEST_CASE("FormalFpBitblast: Sums Sharing An Operand Are Compared By Their Other Operands") {
    // x + min(a, k) against x + (a < k ? a : k), x any i32: found by search
    // through two whole adders this outlasts 50,000 conflicts. The operands
    // are shown equal instead, within a tenth of that.
    for (const BVOp op : {BVOp::FAdd, BVOp::FSub}) {
        for (const bool same : {true, false}) {
            BVContext ctx;
            const BVNodeId x = ctx.make_unary(BVOp::SiToFp, ctx.make_var("x", 32), 64);
            const BVNodeId ai = ctx.make_var("a", 32);
            const BVNodeId a = ctx.make_unary(BVOp::SiToFp, ai, 64);
            const BVNodeId k = ctx.make_const(0x4059000000000000ULL, 64); // 100.0
            const BVNodeId other = same ? k : ctx.make_const(0x4059400000000000ULL, 64); // 101.0
            const BVNodeId picked = ctx.make_ite(ctx.make_binary(BVOp::FLt, a, k, 1), a, other);
            const BVNodeId lhs = ctx.make_binary(op, x, ctx.make_binary(BVOp::FMin, a, k, 64), 64);
            const BVNodeId rhs = ctx.make_binary(op, x, picked, 64);
            // Beside another disjunct, as a mismatch of a boxed result is.
            const BVNodeId bad = ctx.make_binary(
                BVOp::Or, ctx.make_binary(BVOp::Ne, lhs, rhs, 1), ctx.make_binary(BVOp::FNe, lhs, lhs, 1), 1);

            CertifiedSolveOptions opts;
            opts.max_sat_conflicts = 5000;
            opts.prefer_lrat_only = true;
            opts.retain_sat_proof = true;
            const CertifiedSolveOutcome res = solve_nonzero_certified(ctx, bad, opts);
            CHECK(res.status == (same ? SolveOutcome::Unsat : SolveOutcome::Sat));
            CHECK(res.independently_verified);
            if (same) {
                CHECK(res.cert_kind == ProofCertificateKind::LratSatProof);
                CHECK(verify_lrat_proof(res.sat_proof).valid);
                // The clauses the proof starts from are those derived anew.
                CHECK(sha256_string(export_dimacs_cnf(canonicalize_sat_proof(res.sat_proof))) ==
                      compute_certified_vc_cnf_sha256(ctx, bad));
            }
        }
    }
}

#ifdef BRASS_STANDALONE_TEST
BRASS_TEST_MAIN()
#endif

namespace {

// The circuit's sum of two known numbers: every gate folds to a constant.
template <typename F, typename U>
U summed_by_gates(U x, U c, FpSpec spec) {
    CDCLSolver sat;
    std::vector<Lit> a(spec.width), b(spec.width), out;
    for (uint32_t i = 0; i < spec.width; ++i) {
        a[i] = ((x >> i) & 1u) != 0 ? sat.true_lit() : sat.false_lit();
        b[i] = ((c >> i) & 1u) != 0 ? sat.true_lit() : sat.false_lit();
    }
    blast_fp_add_finite(sat, a, b, spec, out);
    U r = 0;
    for (uint32_t i = 0; i < spec.width; ++i) {
        CHECK((out[i] == sat.true_lit() || out[i] == sat.false_lit()));
        if (out[i] == sat.true_lit()) r |= U{1} << i;
    }
    return r;
}

template <typename F, typename U>
size_t wrong_sums(FpSpec spec, uint64_t seed) {
    const uint32_t m = spec.mant_bits, e = spec.width - 1 - m;
    const U ones = (U{1} << e) - 1, frac = (U{1} << m) - 1;
    const auto next = [&] {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return seed;
    };
    // Fractions with long runs of the same bit, where rounding is decided.
    const auto fraction = [&]() -> U {
        const U any = static_cast<U>(next()) & frac;
        switch (next() % 5) {
            case 0: return 0;
            case 1: return frac;
            case 2: return U{1} << (next() % m);
            case 3: return (frac << (next() % m)) & frac;
            default: return any;
        }
    };
    size_t wrong = 0;
    for (int i = 0; i < 6000; ++i) {
        const U ec = next() % 4 == 0 ? next() % 3 : next() % 4 == 0 ? ones - 1 - next() % 2 : next() % ones;
        const uint64_t off = next() % (2 * (m + 4));
        const U ex = next() % 16 == 0 ? static_cast<U>(ones)
                                      : static_cast<U>(std::min<uint64_t>(ones - 1, ec + off > m + 4 ? ec + off - (m + 4) : 0));
        const U x = (static_cast<U>(next() & 1) << (spec.width - 1)) | (ex << m) | fraction();
        U c = (static_cast<U>(next() & 1) << (spec.width - 1)) | (ec << m) | fraction();
        if (next() % 40 == 0) c = x ^ (U{1} << (spec.width - 1));
        if (((c >> m) & ones) == ones) continue;
        F fx, fc;
        std::memcpy(&fx, &x, sizeof fx);
        std::memcpy(&fc, &c, sizeof fc);
        const volatile F sum = fx + fc;
        const F got = sum;
        U want;
        std::memcpy(&want, &got, sizeof want);
        if (std::isnan(fx)) want = x | (U{1} << (m - 1));
        const U have = summed_by_gates<F, U>(x, c, spec);
        if (have != want && wrong++ < 3) {
            std::cerr << std::hex << +x << " + " << +c << " = " << +want << ", the gates say " << +have << std::dec << "\n";
        }
    }
    return wrong;
}

}  // namespace

TEST_CASE("FormalBitblast: a sum with a finite constant is the machine's own, bit for bit") {
    CHECK_EQ((wrong_sums<float, uint32_t>(kFp32Spec, 0x9E3779B97F4A7C15ULL)), size_t{0});
    CHECK_EQ((wrong_sums<double, uint64_t>(kFp64Spec, 0xD1B54A32D192ED03ULL)), size_t{0});

    // And in a question: x + 1 < x has no answer, x + 1 == x has.
    BVContext ctx;
    const BVNodeId x = ctx.make_var("x", 64, true);
    const BVNodeId one = ctx.make_const(0x3FF0000000000000ULL, 64);
    const BVNodeId next = ctx.make_binary(BVOp::FAdd, x, one, 64);
    CHECK_EQ(solve_nonzero(ctx, ctx.make_binary(BVOp::FLt, next, x, 1)).status, SolveOutcome::Unsat);
    CHECK_EQ(solve_nonzero(ctx, ctx.make_binary(BVOp::FEq, next, x, 1)).status, SolveOutcome::Sat);
}

TEST_CASE("Formal MIR Equiv: float smod/udiv/umod are unsupported rather than modeled as FSub") {
    using namespace brass;
    auto build_fp_bin = [](Module& mod, const char* name, Opcode op) -> Function* {
        Function* fn = mod.create_function(name, Type::f64(), {Type::f64(), Type::f64()});
        Builder b(*fn);
        BasicBlock* e = b.append_block("entry");
        b.position_at_end(e);
        Value* a = b.add_block_param(e, Type::f64());
        Value* c = b.add_block_param(e, Type::f64());
        Value* r = nullptr;
        switch (op) {
            case Opcode::sub:  r = b.build_sub(a, c); break;
            case Opcode::sdiv: r = b.build_sdiv(a, c); break;
            case Opcode::udiv: r = b.build_udiv(a, c); break;
            case Opcode::smod: r = b.build_smod(a, c); break;
            case Opcode::umod: r = b.build_umod(a, c); break;
            default: break;
        }
        b.build_ret(r);
        fn->rebuild_cfg_predecessors();
        return fn;
    };

    Module m_sub;
    Function* f_sub = build_fp_bin(m_sub, "fp_sub", Opcode::sub);

    for (Opcode unsupported : {Opcode::smod, Opcode::udiv, Opcode::umod}) {
        Module m_op;
        Function* f_op = build_fp_bin(m_op, "fp_op", unsupported);
        EquivResult res = verify_mir_equivalence(*f_op, *f_sub);
        CHECK_EQ(res.status, EquivStatus::Unsupported);
        CHECK(!res.is_equivalent());
    }

    Module m_div1, m_div2;
    Function* f_div1 = build_fp_bin(m_div1, "fp_div1", Opcode::sdiv);
    Function* f_div2 = build_fp_bin(m_div2, "fp_div2", Opcode::sdiv);
    CHECK(verify_mir_equivalence(*f_div1, *f_div2).is_equivalent());
}
