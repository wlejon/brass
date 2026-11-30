#include "test_framework.hpp"
#include <brass/verify/bv_algebra.hpp>
#include <brass/verify/bv_egraph.hpp>
#include <brass/verify/bv_fp_deriv.hpp>
#include <brass/verify/bv_icp_float.hpp>
#include <brass/verify/bv_incremental.hpp>
#include <brass/verify/bv_simplex.hpp>
#include <brass/verify/bv_solver.hpp>
#include <brass/verify/bv_theories.hpp>

#include <cstring>

#include <cstdint>
#include <string>
#include <vector>

using namespace brass::verify;

TEST_CASE("Theory of Arrays (McCarthy Select/Store) & EUF Congruence Closure") {
    // 1. Read-over-write hit: i == j => select(store(a, i, 42), j) == 42
    {
        BVContext ctx;
        BVNodeId a = ctx.make_array_var("a", 32, 32);
        BVNodeId i = ctx.make_var("i", 32);
        BVNodeId j = ctx.make_var("j", 32);
        BVNodeId st = ctx.make_store(a, i, ctx.make_const(42, 32));
        BVNodeId sel = ctx.make_select(st, j);
        BVNodeId bad = ctx.make_binary(BVOp::And,
            ctx.make_binary(BVOp::Eq, i, j, 1),
            ctx.make_binary(BVOp::Ne, sel, ctx.make_const(42, 32), 1), 1);
        SolveOutcome res = solve_nonzero(ctx, bad, 10000);
        CHECK_EQ(res.status, SolveOutcome::Unsat);

        std::string smt2 = ctx.export_smt2(bad, "array_row");
        CHECK(smt2.find("QF_AUFBV") != std::string::npos);
        CHECK(smt2.find("(select ") != std::string::npos);
    }

    // 2. Read-over-write miss: select(store(a, i, 10), j) == 20 && select(a, j) == 20 => i != j
    {
        BVContext ctx;
        BVNodeId a = ctx.make_array_var("a", 32, 32);
        BVNodeId i = ctx.make_var("i", 32);
        BVNodeId j = ctx.make_var("j", 32);
        BVNodeId st = ctx.make_store(a, i, ctx.make_const(10, 32));
        BVNodeId s1 = ctx.make_select(st, j);
        BVNodeId s2 = ctx.make_select(a, j);
        BVNodeId cond = ctx.make_binary(BVOp::And,
            ctx.make_binary(BVOp::Eq, s1, ctx.make_const(20, 32), 1),
            ctx.make_binary(BVOp::Eq, s2, ctx.make_const(20, 32), 1), 1);
        SolveOutcome res = solve_nonzero(ctx, cond, 10000);
        CHECK_EQ(res.status, SolveOutcome::Sat);
        CHECK(res.model[0] != res.model[1]);
    }

    // 3. EUF congruence closure: f(x + y) == f(y + x), and nested f(g(a)) == f(g(b))
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 64);
        BVNodeId y = ctx.make_var("y", 64);
        BVNodeId f1 = ctx.make_uf("sin", {ctx.make_binary(BVOp::Add, x, y, 64)}, 64);
        BVNodeId f2 = ctx.make_uf("sin", {ctx.make_binary(BVOp::Add, y, x, 64)}, 64);
        BVNodeId bad1 = ctx.make_binary(BVOp::Ne, f1, f2, 1);
        CHECK_EQ(solve_nonzero(ctx, bad1, 10000).status, SolveOutcome::Unsat);

        BVNodeId g_x = ctx.make_uf("g", {x}, 64);
        BVNodeId g_y = ctx.make_uf("g", {y}, 64);
        BVNodeId fg_x = ctx.make_uf("f", {g_x}, 64);
        BVNodeId fg_y = ctx.make_uf("f", {g_y}, 64);
        BVNodeId bad2 = ctx.make_binary(BVOp::And,
            ctx.make_binary(BVOp::Eq, x, y, 1),
            ctx.make_binary(BVOp::Ne, fg_x, fg_y, 1), 1);
        CHECK_EQ(solve_nonzero(ctx, bad2, 10000).status, SolveOutcome::Unsat);
    }

    // 4. Multi-arg UF (arity 4) discriminability & incremental tracked core
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 32);
        BVNodeId y = ctx.make_var("y", 32);
        BVNodeId z = ctx.make_var("z", 32);
        BVNodeId w = ctx.make_var("w", 32);
        BVNodeId h1 = ctx.make_uf("h", {x, y, z, w}, 32);
        BVNodeId h2 = ctx.make_uf("h", {y, x, z, w}, 32);

        BVIncrementalSolver inc(ctx);
        inc.push();
        inc.add_tracked_assertion(ctx.make_binary(BVOp::Eq, h1, ctx.make_const(100, 32), 1), 10);
        inc.add_tracked_assertion(ctx.make_binary(BVOp::Eq, h2, ctx.make_const(200, 32), 1), 20);
        inc.add_tracked_assertion(ctx.make_binary(BVOp::Eq, z, ctx.make_const(7, 32), 1), 30);
        auto sat_r = inc.solve_tracked({10, 20, 30});
        CHECK_EQ(sat_r.status, SolveOutcome::Sat);
        CHECK(sat_r.model[0] != sat_r.model[1]);

        inc.add_tracked_assertion(ctx.make_binary(BVOp::Eq, x, y, 1), 40);
        auto unsat_r = inc.solve_tracked({10, 20, 30, 40});
        CHECK_EQ(unsat_r.status, SolveOutcome::Unsat);
        CHECK(!unsat_r.unsat_core_tags.empty());
        inc.pop();
    }
}

TEST_CASE("Equality Saturation (E-Graph) Equivalence & Cost Extraction") {
    // 1. Distributivity & Hacker's Delight identities (64-bit)
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 64);
        BVNodeId y = ctx.make_var("y", 64);
        BVNodeId z = ctx.make_var("z", 64);

        BVNodeId lhs = ctx.make_binary(BVOp::Add,
            ctx.make_binary(BVOp::Mul, x, y, 64),
            ctx.make_binary(BVOp::Mul, x, z, 64), 64);
        BVNodeId rhs = ctx.make_binary(BVOp::Mul, x, ctx.make_binary(BVOp::Add, y, z, 64), 64);
        CHECK(egraph_prove_equiv(ctx, lhs, rhs));
        CHECK_EQ(solve_nonzero(ctx, ctx.make_binary(BVOp::Ne, lhs, rhs, 1), 0).status, SolveOutcome::Unsat);

        BVNodeId hd1 = ctx.make_binary(BVOp::Sub,
            ctx.make_binary(BVOp::Or, x, y, 64),
            ctx.make_binary(BVOp::And, x, y, 64), 64);
        BVNodeId xoy = ctx.make_binary(BVOp::Xor, x, y, 64);
        CHECK(egraph_prove_equiv(ctx, hd1, xoy));

        BVNodeId hd2 = ctx.make_binary(BVOp::Add,
            ctx.make_binary(BVOp::Xor, x, y, 64),
            ctx.make_binary(BVOp::Shl, ctx.make_binary(BVOp::And, x, y, 64), ctx.make_const(1, 64), 64), 64);
        BVNodeId xpy = ctx.make_binary(BVOp::Add, x, y, 64);
        CHECK(egraph_prove_equiv(ctx, hd2, xpy));
    }

    // 2. Cost-guided extraction simplifies redundant algebra cleanly
    {
        BVContext ctx;
        BVNodeId a = ctx.make_var("a", 32);
        BVNodeId b = ctx.make_var("b", 32);
        BVNodeId complex = ctx.make_binary(BVOp::Add,
            ctx.make_binary(BVOp::Mul, a, ctx.make_const(8, 32), 32),
            ctx.make_binary(BVOp::Sub,
                ctx.make_binary(BVOp::Xor, b, b, 32),
                ctx.make_const(0, 32), 32), 32);
        BVNodeId opt = egraph_optimize(ctx, complex);
        // Should extract (a << 3) (no Mul, no Xor, no Add zero)
        CHECK(ctx.nodes()[opt].op != BVOp::Mul);
        BVNodeId neq = ctx.make_binary(BVOp::Ne, complex, opt, 1);
        CHECK_EQ(solve_nonzero(ctx, neq, 10000).status, SolveOutcome::Unsat);
    }
}

TEST_CASE("Dual-Simplex LRA/LIA & Overflow-Guarded BV Linear Solver") {
    // 1. Direct LRA SAT vs LIA UNSAT (2x + 2y == 1 has real solution 0.5, 0, no integer solution)
    {
        LraSimplex lra;
        uint32_t x = lra.add_var(false, -100, true, 100, true);
        uint32_t y = lra.add_var(false, -100, true, 100, true);
        CHECK(lra.add_linear_eq({{x, 2}, {y, 2}}, 1));
        CHECK(lra.check_lra() == SimplexStatus::Sat);

        LraSimplex lia_gcd;
        uint32_t xi = lia_gcd.add_var(true, -100, true, 100, true);
        uint32_t yi = lia_gcd.add_var(true, -100, true, 100, true);
        CHECK(lia_gcd.add_linear_eq({{xi, 2}, {yi, 2}}, 1));
        CHECK(lia_gcd.check_lia(256) == SimplexStatus::Unsat);

        // Non-GCD branch-and-bound UNSAT: 1 <= 2x + 3y <= 1 fails while LRA finds x=0.5, y=0;
        // use x in [0,1], y in [0,1], 2x + 2y == 2 => wait: 3x + 3y == 2 fails GCD, use
        // 2x + 2y <= 3 && 2x + 2y >= 2? SAT(1,0). Use 2x + 3y == 1 with x in [0,1], y in [0,1] (x=0.5, y=0 LRA!)
        LraSimplex lia_bb;
        uint32_t xb = lia_bb.add_var(true, 0, true, 1, true);
        uint32_t yb = lia_bb.add_var(true, 0, true, 1, true);
        CHECK(lia_bb.add_linear_eq({{xb, 2}, {yb, 3}}, 1));
        CHECK(lia_bb.check_lra() == SimplexStatus::Sat);
        CHECK(lia_bb.check_lia(256) == SimplexStatus::Unsat);
    }

    // 2. Direct multi-variable LIA system
    {
        LraSimplex lia;
        uint32_t x = lia.add_var(true, 0, true, 50, true);
        uint32_t y = lia.add_var(true, 0, true, 50, true);
        uint32_t z = lia.add_var(true, 0, true, 50, true);
        CHECK(lia.add_linear_ge({{x, 2}, {y, 3}, {z, -1}}, 18));
        CHECK(lia.add_linear_le({{x, 1}, {y, 1}}, 8));
        CHECK(lia.add_linear_le({{z, 1}}, 2));
        CHECK(lia.check_lia(512) == SimplexStatus::Sat);
        int64_t vx = lia.get_int_value(x);
        int64_t vy = lia.get_int_value(y);
        int64_t vz = lia.get_int_value(z);
        CHECK(2 * vx + 3 * vy - vz >= 18);
        CHECK(vx + vy <= 8);
        CHECK(vz <= 2);
    }

    // 3. BV affine solver via Dual-Simplex on 32-bit sign-extended variables (conflict budget = 0)
    {
        BVContext ctx;
        BVNodeId rx = ctx.make_var("x", 32);
        BVNodeId ry = ctx.make_var("y", 32);
        BVNodeId rz = ctx.make_var("z", 32);
        BVNodeId x = ctx.make_sext(rx, 32);
        BVNodeId y = ctx.make_sext(ry, 32);
        BVNodeId z = ctx.make_sext(rz, 32);

        BVNodeId lin = ctx.make_binary(BVOp::Sub,
            ctx.make_binary(BVOp::Add,
                ctx.make_binary(BVOp::Mul, x, ctx.make_const(2, 64), 64),
                ctx.make_binary(BVOp::Mul, y, ctx.make_const(3, 64), 64), 64),
            z, 64);

        BVNodeId c1 = ctx.make_binary(BVOp::Sle, lin, ctx.make_const(10, 64), 1);
        BVNodeId c2 = ctx.make_binary(BVOp::Sge, x, ctx.make_const(3, 64), 1);
        BVNodeId c3 = ctx.make_binary(BVOp::Sge, y, ctx.make_const(2, 64), 1);
        BVNodeId c4 = ctx.make_binary(BVOp::Sge, z, ctx.make_const(1, 64), 1);
        BVNodeId sat_cond = ctx.make_binary(BVOp::And,
            ctx.make_binary(BVOp::And, c1, c2, 1),
            ctx.make_binary(BVOp::And, c3, c4, 1), 1);

        SolveOutcome rs = solve_linear_bv_simplex(ctx, sat_cond);
        CHECK_EQ(rs.status, SolveOutcome::Sat);
        CHECK_EQ(ctx.eval_concrete(sat_cond, rs.model), 1ULL);

        // Make it infeasible: 2x + 3y - z >= 20 && x <= 3 && y <= 4 && z >= 0 (max 2*3 + 3*4 - 0 = 18 < 20)
        BVNodeId u1 = ctx.make_binary(BVOp::Sge, lin, ctx.make_const(20, 64), 1);
        BVNodeId u2 = ctx.make_binary(BVOp::Sle, x, ctx.make_const(3, 64), 1);
        BVNodeId u3 = ctx.make_binary(BVOp::Sle, y, ctx.make_const(4, 64), 1);
        BVNodeId u4 = ctx.make_binary(BVOp::Sge, z, ctx.make_const(0, 64), 1);
        BVNodeId unsat_cond = ctx.make_binary(BVOp::And,
            ctx.make_binary(BVOp::And, u1, u2, 1),
            ctx.make_binary(BVOp::And, u3, u4, 1), 1);
        CHECK_EQ(solve_linear_bv_simplex(ctx, unsat_cond).status, SolveOutcome::Unsat);
    }
}

TEST_CASE("Algebraic Disjunctive Refuter, Const SRem LIA, Separable Sum & MVF Float ICP") {
    // 1. Disjunctive Ring refutation: Or(Ne(a*b + c, c + b*a), Ne(x*y, y*x))
    {
        BVContext ctx;
        BVNodeId a = ctx.make_var("a", 64);
        BVNodeId b = ctx.make_var("b", 64);
        BVNodeId c = ctx.make_var("c", 64);
        BVNodeId l1 = ctx.make_binary(BVOp::Add, ctx.make_binary(BVOp::Mul, a, b, 64), c, 64);
        BVNodeId r1 = ctx.make_binary(BVOp::Add, c, ctx.make_binary(BVOp::Mul, b, a, 64), 64);
        BVNodeId d1 = ctx.make_binary(BVOp::Ne, l1, r1, 1);
        BVNodeId d2 = ctx.make_binary(BVOp::Ne, ctx.make_binary(BVOp::Mul, a, c, 64),
                                                ctx.make_binary(BVOp::Mul, c, a, 64), 1);
        BVNodeId disj = ctx.make_binary(BVOp::Or, d1, d2, 1);
        CHECK_EQ(solve_nonzero(ctx, disj, 0).status, SolveOutcome::Unsat);
    }

    // 2. Constant-divisor SRem shift invariance via LIA: ((n + 7) % 7 + 7) % 7 != ((n % 7) + 7) % 7
    {
        BVContext ctx;
        BVNodeId n = ctx.make_var("n", 64);
        BVNodeId c7 = ctx.make_const(7, 64);
        BVNodeId c100 = ctx.make_const(100, 64);
        BVNodeId cm100 = ctx.make_const(static_cast<uint64_t>(-100LL), 64);
        auto euc = [&](BVNodeId v) {
            BVNodeId r1 = ctx.make_binary(BVOp::SRem, v, c7, 64);
            BVNodeId s1 = ctx.make_binary(BVOp::Add, r1, c7, 64);
            return ctx.make_binary(BVOp::SRem, s1, c7, 64);
        };
        BVNodeId bnd = ctx.make_binary(BVOp::And,
            ctx.make_binary(BVOp::Sge, n, cm100, 1),
            ctx.make_binary(BVOp::Sle, n, c100, 1), 1);
        BVNodeId cond = ctx.make_binary(BVOp::And, bnd,
            ctx.make_binary(BVOp::Ne, euc(ctx.make_binary(BVOp::Add, n, c7, 64)), euc(n), 1), 1);
        CHECK_EQ(solve_nonzero(ctx, cond, 0).status, SolveOutcome::Unsat);
    }

    // 3. Separable Monotonic-Sum (Box3.clampPoint 2D/3D): (clamp(a,b,p)-p)^2 > (q-p)^2 for a<=q<=b
    {
        BVContext ctx;
        auto mk_bnd = [&](BVNodeId v, int64_t lo, int64_t hi) {
            return ctx.make_binary(BVOp::And,
                ctx.make_binary(BVOp::Sge, v, ctx.make_const(static_cast<uint64_t>(lo), 64), 1),
                ctx.make_binary(BVOp::Sle, v, ctx.make_const(static_cast<uint64_t>(hi), 64), 1), 1);
        };
        BVNodeId ax0 = ctx.make_var("ax0", 64), ax1 = ctx.make_var("ax1", 64);
        BVNodeId ay0 = ctx.make_var("ay0", 64), ay1 = ctx.make_var("ay1", 64);
        BVNodeId px = ctx.make_var("px", 64), py = ctx.make_var("py", 64);
        BVNodeId qx = ctx.make_var("qx", 64), qy = ctx.make_var("qy", 64);
        BVNodeId assump = mk_bnd(ax0, -20, 20);
        for (BVNodeId v : {ax1, ay0, ay1, px, py, qx, qy}) {
            assump = ctx.make_binary(BVOp::And, assump, mk_bnd(v, -20, 20), 1);
        }
        auto add_rel = [&](BVNodeId r) { assump = ctx.make_binary(BVOp::And, assump, r, 1); };
        add_rel(ctx.make_binary(BVOp::Sle, ax0, ax1, 1));
        add_rel(ctx.make_binary(BVOp::Sle, ay0, ay1, 1));
        add_rel(ctx.make_binary(BVOp::Sge, qx, ax0, 1));
        add_rel(ctx.make_binary(BVOp::Sle, qx, ax1, 1));
        add_rel(ctx.make_binary(BVOp::Sge, qy, ay0, 1));
        add_rel(ctx.make_binary(BVOp::Sle, qy, ay1, 1));
        auto clamp_n = [&](BVNodeId a, BVNodeId b, BVNodeId p) {
            BVNodeId mn = ctx.make_ite(ctx.make_binary(BVOp::Slt, b, p, 1), b, p);
            return ctx.make_ite(ctx.make_binary(BVOp::Sgt, a, mn, 1), a, mn);
        };
        auto sq_diff = [&](BVNodeId u, BVNodeId v) {
            BVNodeId d = ctx.make_binary(BVOp::Sub, u, v, 64);
            return ctx.make_binary(BVOp::Mul, d, d, 64);
        };
        BVNodeId dC = ctx.make_binary(BVOp::Add, sq_diff(clamp_n(ax0, ax1, px), px),
                                                 sq_diff(clamp_n(ay0, ay1, py), py), 64);
        BVNodeId dQ = ctx.make_binary(BVOp::Add, sq_diff(qx, px), sq_diff(qy, py), 64);
        BVNodeId bad = ctx.make_binary(BVOp::And, assump, ctx.make_binary(BVOp::Sgt, dC, dQ, 1), 1);
        CHECK_EQ(solve_nonzero(ctx, bad, 0).status, SolveOutcome::Unsat);
    }

    // 4. MVF + Derivative FP-ICP: smootherstep on [0,1] catches > 1.0 (Sat) & proves <= 1 + 1e-11 (Unsat)
    {
        auto fconst = [&](BVContext& c, double d) {
            uint64_t b = 0;
            std::memcpy(&b, &d, sizeof(b));
            return c.make_const(b, 64);
        };
        BVContext ctx;
        BVNodeId t = ctx.make_var("t", 64, true);
        BVNodeId z = fconst(ctx, 0.0), one = fconst(ctx, 1.0);
        BVNodeId c6 = fconst(ctx, 6.0), c15 = fconst(ctx, 15.0), c10 = fconst(ctx, 10.0);
        BVNodeId t3 = ctx.make_binary(BVOp::FMul, ctx.make_binary(BVOp::FMul, t, t, 64), t, 64);
        BVNodeId poly = ctx.make_binary(BVOp::FMul, t3,
            ctx.make_binary(BVOp::FAdd,
                ctx.make_binary(BVOp::FMul, t,
                    ctx.make_binary(BVOp::FSub, ctx.make_binary(BVOp::FMul, t, c6, 64), c15, 64), 64),
                c10, 64), 64);
        BVNodeId dom = ctx.make_binary(BVOp::And,
            ctx.make_binary(BVOp::FGe, t, z, 1),
            ctx.make_binary(BVOp::FLe, t, one, 1), 1);

        // Exact > 1.0 finds real IEEE-754 overshoot near t = 0.9999999999999999!
        BVNodeId bad_exact = ctx.make_binary(BVOp::And, dom,
            ctx.make_binary(BVOp::FGt, poly, one, 1), 1);
        FloatIcpOptions fopts;
        fopts.allow_special_values = false;
        SolveOutcome sat_ov = solve_fp_icp(ctx, bad_exact, fopts);
        CHECK_EQ(sat_ov.status, SolveOutcome::Sat);
        CHECK_EQ(ctx.eval_concrete(bad_exact, sat_ov.model), 1ULL);

        // Tolerance bound [-1e-12, 1 + 1e-11] proves Unsat cleanly via derivative monotonicity!
        BVNodeId bad_tol = ctx.make_binary(BVOp::And, dom,
            ctx.make_binary(BVOp::Or,
                ctx.make_binary(BVOp::FLt, poly, fconst(ctx, -1e-12), 1),
                ctx.make_binary(BVOp::FGt, poly, fconst(ctx, 1.0 + 1e-11), 1), 1), 1);
        CHECK_EQ(solve_fp_icp(ctx, bad_tol, fopts).status, SolveOutcome::Unsat);
    }
}

#ifdef BRASS_STANDALONE_TEST
BRASS_TEST_MAIN()
#endif
