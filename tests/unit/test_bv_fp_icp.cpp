#include "test_framework.hpp"
#include <brass/verify/bv_fp_deriv.hpp>
#include <brass/verify/bv_icp_float.hpp>
#include <brass/verify/bv_incremental.hpp>
#include <brass/verify/bv_solver.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

using namespace brass::verify;

namespace {

BVNodeId make_f64_const(BVContext& ctx, double v) {
    uint64_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return ctx.make_const(b, 64);
}

double bits_f64(uint64_t b) {
    double v = 0.0;
    std::memcpy(&v, &b, sizeof(v));
    return v;
}

} // namespace

TEST_CASE("Float ICP - Nonlinear Circle, Sqrt, Equality Secant, Bounded UNSAT, and Soundness") {
    // 1. Circle + Half-plane: x*x + y*y <= 25.0 && x + y >= 6.0 on [-10, 10]
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 64, true);
        BVNodeId y = ctx.make_var("y", 64, true);
        BVNodeId c1 = ctx.make_binary(BVOp::FLe,
            ctx.make_binary(BVOp::FAdd, ctx.make_binary(BVOp::FMul, x, x, 64),
                            ctx.make_binary(BVOp::FMul, y, y, 64), 64),
            make_f64_const(ctx, 25.0), 1);
        BVNodeId c2 = ctx.make_binary(BVOp::FGe,
            ctx.make_binary(BVOp::FAdd, x, y, 64), make_f64_const(ctx, 6.0), 1);
        BVNodeId b1 = ctx.make_binary(BVOp::And,
            ctx.make_binary(BVOp::FGe, x, make_f64_const(ctx, -10.0), 1),
            ctx.make_binary(BVOp::FLe, x, make_f64_const(ctx, 10.0), 1), 1);
        BVNodeId b2 = ctx.make_binary(BVOp::And,
            ctx.make_binary(BVOp::FGe, y, make_f64_const(ctx, -10.0), 1),
            ctx.make_binary(BVOp::FLe, y, make_f64_const(ctx, 10.0), 1), 1);
        BVNodeId cond = ctx.make_binary(BVOp::And, ctx.make_binary(BVOp::And, c1, c2, 1),
                                        ctx.make_binary(BVOp::And, b1, b2, 1), 1);
        SolveOutcome r = solve_fp_icp(ctx, cond);
        CHECK_EQ(r.status, SolveOutcome::Sat);
        CHECK_EQ(ctx.eval_concrete(cond, r.model), 1ULL);
        double vx = bits_f64(r.model[0]);
        double vy = bits_f64(r.model[1]);
        CHECK(vx * vx + vy * vy <= 25.0);
        CHECK(vx + vy >= 6.0);
    }

    // 2. Sqrt constraint: sqrt(x) + y >= 4.0 && x >= 0.0 && x <= 4.0 && y <= 2.5
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 64, true);
        BVNodeId y = ctx.make_var("y", 64, true);
        BVNodeId sx = ctx.make_unary(BVOp::FSqrt, x, 64);
        BVNodeId c1 = ctx.make_binary(BVOp::FGe, ctx.make_binary(BVOp::FAdd, sx, y, 64), make_f64_const(ctx, 4.0), 1);
        BVNodeId bx = ctx.make_binary(BVOp::And,
            ctx.make_binary(BVOp::FGe, x, make_f64_const(ctx, 0.0), 1),
            ctx.make_binary(BVOp::FLe, x, make_f64_const(ctx, 4.0), 1), 1);
        BVNodeId by = ctx.make_binary(BVOp::And,
            ctx.make_binary(BVOp::FGe, y, make_f64_const(ctx, -10.0), 1),
            ctx.make_binary(BVOp::FLe, y, make_f64_const(ctx, 2.5), 1), 1);
        BVNodeId cond = ctx.make_binary(BVOp::And, c1, ctx.make_binary(BVOp::And, bx, by, 1), 1);
        SolveOutcome r = solve_fp_icp(ctx, cond);
        CHECK_EQ(r.status, SolveOutcome::Sat);
        CHECK_EQ(ctx.eval_concrete(cond, r.model), 1ULL);
    }

    // 3. Equality solving via secant local search: x * x == 9.0 && x >= 0.0 && x <= 10.0
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 64, true);
        BVNodeId cond = ctx.make_binary(BVOp::And,
            ctx.make_binary(BVOp::FEq, ctx.make_binary(BVOp::FMul, x, x, 64), make_f64_const(ctx, 9.0), 1),
            ctx.make_binary(BVOp::And,
                ctx.make_binary(BVOp::FGe, x, make_f64_const(ctx, 0.0), 1),
                ctx.make_binary(BVOp::FLe, x, make_f64_const(ctx, 10.0), 1), 1), 1);
        SolveOutcome r = solve_fp_icp(ctx, cond);
        CHECK_EQ(r.status, SolveOutcome::Sat);
        CHECK(std::fabs(bits_f64(r.model[0]) - 3.0) < 1e-12);
    }

    // 4. Bounded provably UNSAT: x*x + 1.0 < 0.0 && x >= -1e6 && x <= 1e6
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 64, true);
        BVNodeId expr = ctx.make_binary(BVOp::FAdd, ctx.make_binary(BVOp::FMul, x, x, 64), make_f64_const(ctx, 1.0), 64);
        BVNodeId cond = ctx.make_binary(BVOp::And,
            ctx.make_binary(BVOp::FLt, expr, make_f64_const(ctx, 0.0), 1),
            ctx.make_binary(BVOp::And,
                ctx.make_binary(BVOp::FGe, x, make_f64_const(ctx, -1e6), 1),
                ctx.make_binary(BVOp::FLe, x, make_f64_const(ctx, 1e6), 1), 1), 1);
        SolveOutcome r = solve_fp_icp(ctx, cond);
        CHECK_EQ(r.status, SolveOutcome::Unsat);
    }

    // 5. Soundness: Unbounded satisfiable FAdd(x, y) == 3.0 never returns Unsat
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 64, true);
        BVNodeId y = ctx.make_var("y", 64, true);
        BVNodeId cond = ctx.make_binary(BVOp::FEq,
            ctx.make_binary(BVOp::FAdd, x, y, 64), make_f64_const(ctx, 3.0), 1);
        SolveOutcome r = solve_nonzero(ctx, cond, 10000);
        CHECK(r.status != SolveOutcome::Unsat);
    }

    // 6. Nonlinear equality regression: x*x + y*y == 2.25 && x > 0.5 && y == 0 on [0,4]x[-1,1]
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 64, true);
        BVNodeId y = ctx.make_var("y", 64, true);
        BVNodeId sqsum = ctx.make_binary(BVOp::FAdd,
            ctx.make_binary(BVOp::FMul, x, x, 64),
            ctx.make_binary(BVOp::FMul, y, y, 64), 64);
        BVNodeId c1 = ctx.make_binary(BVOp::FEq, sqsum, make_f64_const(ctx, 2.25), 1);
        BVNodeId c2 = ctx.make_binary(BVOp::FGt, x, make_f64_const(ctx, 0.5), 1);
        BVNodeId c3 = ctx.make_binary(BVOp::FEq, y, make_f64_const(ctx, 0.0), 1);
        BVNodeId bx = ctx.make_binary(BVOp::And,
            ctx.make_binary(BVOp::FGe, x, make_f64_const(ctx, 0.0), 1),
            ctx.make_binary(BVOp::FLe, x, make_f64_const(ctx, 4.0), 1), 1);
        BVNodeId by = ctx.make_binary(BVOp::And,
            ctx.make_binary(BVOp::FGe, y, make_f64_const(ctx, -1.0), 1),
            ctx.make_binary(BVOp::FLe, y, make_f64_const(ctx, 1.0), 1), 1);
        BVNodeId cond = ctx.make_binary(BVOp::And,
            ctx.make_binary(BVOp::And, c1, ctx.make_binary(BVOp::And, c2, c3, 1), 1),
            ctx.make_binary(BVOp::And, bx, by, 1), 1);
        SolveOutcome r = solve_fp_icp(ctx, cond);
        CHECK_EQ(r.status, SolveOutcome::Sat);
        CHECK(std::fabs(bits_f64(r.model[0]) - 1.5) < 1e-12);
        CHECK(std::fabs(bits_f64(r.model[1])) < 1e-12);
    }

    // 7. Relational float UNSAT: FMin(x, x + w) > FMax(x, x + w) and (w >= 0 && x > x + w)
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 64, true);
        BVNodeId w = ctx.make_var("w", 64, true);
        BVNodeId xw = ctx.make_binary(BVOp::FAdd, x, w, 64);
        BVNodeId mn = ctx.make_binary(BVOp::FMin, x, xw, 64);
        BVNodeId mx = ctx.make_binary(BVOp::FMax, x, xw, 64);
        CHECK_EQ(solve_fp_icp(ctx, ctx.make_binary(BVOp::FGt, mn, mx, 1)).status, SolveOutcome::Unsat);

        BVNodeId wge0 = ctx.make_binary(BVOp::FGe, w, make_f64_const(ctx, 0.0), 1);
        BVNodeId xgtxw = ctx.make_binary(BVOp::FGt, x, xw, 1);
        FloatIcpOptions fopts;
        fopts.default_lo = -100.0;
        fopts.default_hi = 100.0;
        CHECK_EQ(solve_fp_icp(ctx, ctx.make_binary(BVOp::And, wge0, xgtxw, 1), fopts).status,
                 SolveOutcome::Unsat);
    }

    // 8. Transcendental Math.sin/Math.cos UF Pythagorean UNSAT: sin(t)^2 + cos(t)^2 - 1 > 1e-9
    {
        BVContext ctx;
        BVNodeId t = ctx.make_var("t", 64, true);
        BVNodeId s = ctx.make_uf("Math.sin", {t}, 64);
        BVNodeId c = ctx.make_uf("Math.cos", {t}, 64);
        BVNodeId pyth = ctx.make_binary(BVOp::FAdd, ctx.make_binary(BVOp::FMul, s, s, 64),
                                        ctx.make_binary(BVOp::FMul, c, c, 64), 64);
        BVNodeId err = ctx.make_binary(BVOp::FSub, pyth, make_f64_const(ctx, 1.0), 64);
        BVNodeId bad = ctx.make_binary(BVOp::Or,
            ctx.make_binary(BVOp::FLt, err, make_f64_const(ctx, -1e-9), 1),
            ctx.make_binary(BVOp::FGt, err, make_f64_const(ctx, 1e-9), 1), 1);
        BVNodeId bnds = ctx.make_binary(BVOp::And,
            ctx.make_binary(BVOp::FGe, t, make_f64_const(ctx, -1.0), 1),
            ctx.make_binary(BVOp::FLe, t, make_f64_const(ctx, 1.0), 1), 1);
        CHECK_EQ(solve_fp_icp(ctx, ctx.make_binary(BVOp::And, bad, bnds, 1)).status, SolveOutcome::Unsat);
    }
}

TEST_CASE("64-Bit Bitvector Boundaries & Signed/Unsigned Optimization") {
    // 1. Signed 64-bit optimization including negative INT64_MIN-adjacent values
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 64);
        BVNodeId lo = ctx.make_const(static_cast<uint64_t>(INT64_MIN + 10), 64);
        BVNodeId hi = ctx.make_const(static_cast<uint64_t>(INT64_MAX - 10), 64);
        BVIncrementalSolver inc(ctx);
        inc.assert_true(ctx.make_binary(BVOp::Sge, x, lo, 1));
        inc.assert_true(ctx.make_binary(BVOp::Sle, x, hi, 1));

        int64_t min_v = 0, max_v = 0;
        auto rmin = inc.optimize(x, true, true, 10000, 0, &min_v);
        CHECK_EQ(rmin.status, SolveOutcome::Sat);
        CHECK(rmin.optimal);
        CHECK_EQ(min_v, INT64_MIN + 10);

        auto rmax = inc.optimize(x, false, true, 10000, 0, &max_v);
        CHECK_EQ(rmax.status, SolveOutcome::Sat);
        CHECK(rmax.optimal);
        CHECK_EQ(max_v, INT64_MAX - 10);
    }

    // 2. Unsigned 64-bit optimization near UINT64_MAX
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 64);
        BVNodeId lo = ctx.make_const(1ULL << 60, 64);
        BVNodeId hi = ctx.make_const(UINT64_MAX - 5ULL, 64);
        BVIncrementalSolver inc(ctx);
        inc.assert_true(ctx.make_binary(BVOp::Uge, x, lo, 1));
        inc.assert_true(ctx.make_binary(BVOp::Ule, x, hi, 1));

        int64_t max_u = 0;
        auto rmax = inc.optimize(x, false, false, 10000, 0, &max_u);
        CHECK_EQ(rmax.status, SolveOutcome::Sat);
        CHECK(rmax.optimal);
        CHECK_EQ(static_cast<uint64_t>(max_u), UINT64_MAX - 5ULL);
    }

    // 3. 48-bit SMulOvf concrete check
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 48);
        BVNodeId y = ctx.make_var("y", 48);
        BVNodeId ovf = ctx.make_binary(BVOp::SMulOvf, x, y, 1);
        std::vector<uint64_t> m = {1ULL << 30, 1ULL << 20};
        CHECK_EQ(ctx.eval_concrete(ovf, m), 1ULL);
        std::vector<uint64_t> m_ok = {1ULL << 20, 1ULL << 20};
        CHECK_EQ(ctx.eval_concrete(ovf, m_ok), 0ULL);
    }

    // 4. Diamond-encoded DOMRectReadOnly (w>=0 ? x : x+w) <= (w>=0 ? x+w : x)
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 64, true);
        BVNodeId w = ctx.make_var("w", 64, true);
        BVNodeId z = make_f64_const(ctx, 0.0);
        BVNodeId one = make_f64_const(ctx, 1.0);
        BVNodeId y = ctx.make_binary(BVOp::FAdd, x, w);
        BVNodeId g1 = ctx.make_binary(BVOp::FLe, z, w, 1);
        BVNodeId g2 = ctx.make_binary(BVOp::FLt, w, z, 1);
        BVNodeId left = ctx.make_ite(g1, x, y);
        BVNodeId right = ctx.make_ite(g1, y, x);
        BVNodeId ok = ctx.make_binary(BVOp::FLe, left, right, 1);
        BVNodeId r1 = ctx.make_ite(g1, ctx.make_ite(ok, one, z), ctx.make_ite(g1, one, z));
        BVNodeId r2 = ctx.make_ite(g2, ctx.make_ite(ok, one, z), ctx.make_ite(g2, one, z));
        auto toBool = [&](BVNodeId r) {
            return ctx.make_binary(BVOp::And, ctx.make_binary(BVOp::FEq, r, r, 1),
                                   ctx.make_binary(BVOp::FNe, r, z, 1), 1);
        };
        BVNodeId bad = ctx.make_binary(BVOp::And,
                                       ctx.make_unary(BVOp::Not, toBool(r1), 1),
                                       ctx.make_unary(BVOp::Not, toBool(r2), 1), 1);
        CHECK(check_float_relational_unsat(ctx, bad, true));
        BVNodeId lo = make_f64_const(ctx, -100.0);
        BVNodeId hi = make_f64_const(ctx, 100.0);
        BVNodeId bx = ctx.make_binary(BVOp::And, ctx.make_binary(BVOp::FGe, x, lo, 1), ctx.make_binary(BVOp::FLe, x, hi, 1), 1);
        BVNodeId bw = ctx.make_binary(BVOp::And, ctx.make_binary(BVOp::FGe, w, lo, 1), ctx.make_binary(BVOp::FLe, w, hi, 1), 1);
        CHECK_EQ(solve_fp_icp(ctx, ctx.make_binary(BVOp::And, bad, ctx.make_binary(BVOp::And, bx, bw, 1), 1)).status, SolveOutcome::Unsat);
    }

    // 5. Soundness regression: finite + always-NaN sub-expression must NEVER collapse
    //    to unreachable during ICP backward contraction (NaN is absorbing for FAdd/FMul/FSub/FDiv).
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 32, true);
        BVNodeId y = ctx.make_var("y", 32, true);
        BVNodeId loX = ctx.make_const(0xBFC00000ULL, 32); // -1.5f
        BVNodeId hiX = ctx.make_const(0xBE4CCCCDULL, 32); // -0.2f
        BVNodeId loY = ctx.make_const(0xBF800000ULL, 32); // -1.0f
        BVNodeId hiY = ctx.make_const(0x3F800000ULL, 32); //  1.0f
        BVNodeId zero = ctx.make_const(0x00000000ULL, 32);
        BVNodeId qnan = ctx.make_const(0x7FC00000ULL, 32);
        BVNodeId dom = ctx.make_binary(
            BVOp::And,
            ctx.make_binary(BVOp::And, ctx.make_binary(BVOp::FGe, x, loX, 1), ctx.make_binary(BVOp::FLe, x, hiX, 1), 1),
            ctx.make_binary(BVOp::And, ctx.make_binary(BVOp::FGe, y, loY, 1), ctx.make_binary(BVOp::FLe, y, hiY, 1), 1),
            1);
        // Simulate log(x) over strictly negative x: ite(x < 0, NaN, x) + y
        BVNodeId logNeg = ctx.make_ite(ctx.make_binary(BVOp::FLt, x, zero, 1), qnan, x);
        BVNodeId sum = ctx.make_binary(BVOp::FAdd, y, logNeg, 32);
        FpRange fr = enclose_fp(ctx, sum, dom);
        CHECK(fr.reachable);
        CHECK(fr.may_be_nan);

        // 6. Soundness regression: fmax(sqrt(x), -2.0) / fmin(-sqrt(x), 2.0) over strictly
        //    negative x must stay reachable across ICP sweeps (sweep 0 has sqrt(x) in [0,+inf]U{NaN};
        //    fmax(NaN, -2.0) = -2.0 must be included so sweep 1's [-2,-2] doesn't intersect to empty).
        BVNodeId neg2 = ctx.make_const(0xC0000000ULL, 32); // -2.0f
        BVNodeId pos2 = ctx.make_const(0x40000000ULL, 32); //  2.0f
        BVNodeId sq = ctx.make_unary(BVOp::FSqrt, x, 32);
        BVNodeId clamped = ctx.make_binary(BVOp::FMin, ctx.make_binary(BVOp::FMax, sq, neg2, 32), pos2, 32);
        BVNodeId comb = ctx.make_binary(BVOp::FAdd, y, clamped, 32);
        auto ranges = enclose_fp(ctx, std::vector<BVNodeId>{sq, clamped, comb}, dom);
        CHECK(ranges[0].reachable);
        CHECK(ranges[0].may_be_nan);
        CHECK(ranges[1].reachable);
        CHECK(!ranges[1].may_be_nan);
        CHECK(ranges[1].lo <= -2.0 && ranges[1].hi >= -2.0);
        CHECK(ranges[2].reachable);
        CHECK(ranges[2].lo <= -3.0 && ranges[2].hi >= -1.0);

        // 7. Regression: FNe(x, x) (is_nan) on a finite non-point interval must evaluate
        //    to definitively false so safe math calls (sin/exp/log) don't spuriously may_be_nan.
        BVNodeId nan_y = ctx.make_binary(BVOp::FNe, y, y, 1);
        BVNodeId safe_ite = ctx.make_ite(nan_y, qnan, y);
        FpRange fr_safe = enclose_fp(ctx, safe_ite, dom);
        CHECK(fr_safe.reachable);
        CHECK(!fr_safe.may_be_nan);
        CHECK(fr_safe.lo >= -1.01 && fr_safe.hi <= 1.01);
    }
}

// Random f32 formulas over a box: where solve_fp_icp says no point of the box meets the
// goal (a NaN, or a result past a threshold), no sampled point does. Under BRASS_Z3_ORACLE
// each refutation also goes to Z3, which is where most of the oracle's "icp" queries are from.
TEST_CASE("Float ICP - Random formulas: a refutation holds at every sampled point") {
    uint64_t state = 0x1CB0C5ULL;
    auto next = [&] {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    auto unit = [&] { return static_cast<float>(next() >> 40) / 16777216.0f; };
    auto f32 = [](float v) {
        uint32_t b = 0;
        std::memcpy(&b, &v, sizeof(b));
        return static_cast<uint64_t>(b);
    };

    int unsat = 0;
    int sat = 0;
    for (int round = 0; round < 300; ++round) {
        BVContext ctx;
        const BVNodeId v[2] = {ctx.make_var("x", 32, true), ctx.make_var("y", 32, true)};
        float lo[2];
        float hi[2];
        BVNodeId box = ctx.make_const(1, 1);
        for (int i = 0; i < 2; ++i) {
            lo[i] = unit() * 6.0f - 4.0f;
            hi[i] = lo[i] + unit() * 3.0f;
            box = ctx.make_binary(BVOp::And, box, ctx.make_binary(BVOp::FGe, v[i], ctx.make_const(f32(lo[i]), 32), 1), 1);
            box = ctx.make_binary(BVOp::And, box, ctx.make_binary(BVOp::FLe, v[i], ctx.make_const(f32(hi[i]), 32), 1), 1);
        }
        BVNodeId e = v[next() % 2];
        for (int step = 0; step < 3; ++step) {
            const BVNodeId o = (next() % 3) ? v[next() % 2] : ctx.make_const(f32(unit() * 4.0f - 2.0f), 32);
            switch (next() % 8) {
                case 0: e = ctx.make_binary(BVOp::FAdd, e, o, 32); break;
                case 1: e = ctx.make_binary(BVOp::FSub, o, e, 32); break;
                case 2: e = ctx.make_binary(BVOp::FMul, e, o, 32); break;
                case 3: e = ctx.make_binary(BVOp::FDiv, e, o, 32); break;
                case 4: e = ctx.make_unary(BVOp::FSqrt, e, 32); break;
                case 5: e = ctx.make_binary(BVOp::FMin, e, o, 32); break;
                case 6: e = ctx.make_binary(BVOp::FMax, e, o, 32); break;
                default: e = ctx.make_unary(BVOp::FAbs, e, 32); break;
            }
        }
        const BVNodeId goal = (round % 2)
            ? ctx.make_binary(BVOp::FNe, e, e, 1)
            : ctx.make_binary(BVOp::FGt, e, ctx.make_const(f32(unit() * 12.0f - 2.0f), 32), 1);
        const BVNodeId cond = ctx.make_binary(BVOp::And, box, goal, 1);

        FloatIcpOptions opts;
        opts.max_boxes = 256;
        const SolveOutcome r = solve_fp_icp(ctx, cond, opts);
        if (r.status == SolveOutcome::Sat) {
            ++sat;
            CHECK_EQ(ctx.eval_concrete(cond, r.model), 1ULL);
        }
        if (r.status != SolveOutcome::Unsat) continue;
        ++unsat;
        for (int s = 0; s < 200; ++s) {
            std::vector<uint64_t> m(ctx.vars().size(), 0);
            for (size_t i = 0; i < 2; ++i) {
                const uint64_t pick = next() % 8;
                float p = lo[i] + unit() * (hi[i] - lo[i]);
                if (pick == 0 || p < lo[i]) p = lo[i];
                if (pick == 1 || p > hi[i]) p = hi[i];
                if (pick == 2 && lo[i] <= 0.0f && hi[i] >= 0.0f) p = 0.0f;
                m[i] = f32(p);
            }
            CHECK_EQ(ctx.eval_concrete(cond, m), 0ULL);
        }
    }
    CHECK(unsat >= 50);
    CHECK(sat >= 50);
}

#ifdef BRASS_STANDALONE_TEST
BRASS_TEST_MAIN()
#endif
