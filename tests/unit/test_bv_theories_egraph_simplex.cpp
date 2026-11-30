#include "test_framework.hpp"
#include <brass/verify/bv_egraph.hpp>
#include <brass/verify/bv_incremental.hpp>
#include <brass/verify/bv_simplex.hpp>
#include <brass/verify/bv_solver.hpp>
#include <brass/verify/bv_theories.hpp>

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

#ifdef BRASS_STANDALONE_TEST
BRASS_TEST_MAIN()
#endif
