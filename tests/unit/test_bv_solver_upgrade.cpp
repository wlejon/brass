#include "test_framework.hpp"
#include <brass/core/env.hpp>
#include <brass/verify/bv_incremental.hpp>
#include <brass/verify/bv_maxsmt.hpp>
#include <brass/verify/bv_preprocess.hpp>
#include <brass/verify/bv_solver.hpp>
#include "verify/bv_cdcl_solver.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#ifdef _WIN32
#define popen _popen
#define pclose _pclose
#endif

using namespace brass::verify;

namespace {

// The z3 to run: BRASS_Z3_BIN (as the solver's oracle takes it), else z3 on PATH.
std::string z3_command() {
    std::string bin = brass::env_value("BRASS_Z3_BIN");
    return bin.empty() ? std::string("z3") : bin;
}

int run_z3_smt2(const std::string& smt2, std::string& out_status) {
    static int counter = 0;
    std::filesystem::path tmp = std::filesystem::temp_directory_path() /
        ("brass_bv_upgrade_" + std::to_string(counter++) + ".smt2");
    {
        std::ofstream ofs(tmp);
        ofs << smt2 << "\n(get-info :reason-unknown)\n";
    }
    std::string cmd = z3_command() + " -T:5 " + tmp.string() + " 2>/dev/null";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) {
        std::filesystem::remove(tmp);
        return -1;
    }
    char buf[256];
    std::string output;
    while (fgets(buf, sizeof(buf), pipe)) output += buf;
    int rc = pclose(pipe);
    std::filesystem::remove(tmp);
    if (output.rfind("sat", 0) == 0) out_status = "sat";
    else if (output.rfind("unsat", 0) == 0) out_status = "unsat";
    else out_status = "unknown";
    return rc;
}

bool z3_available() {
    static const bool available = [] {
        std::string out;
        FILE* pipe = popen((z3_command() + " -version 2>/dev/null").c_str(), "r");
        if (!pipe) return false;
        char buf[128];
        while (fgets(buf, sizeof(buf), pipe)) out += buf;
        return pclose(pipe) == 0 && out.rfind("Z3", 0) == 0;
    }();
    return available;
}

} // namespace

TEST_CASE("CDCLSolver - Pigeonhole PHP(5,4) UNSAT, Random 3-SAT, and Multi-Assumption Unsat Core") {
    // 1. PHP(5, 4): 5 pigeons, 4 holes -> UNSAT (exercises clause minimization & LBD reduction)
    {
        CDCLSolver sat;
        const size_t P = 5, H = 4;
        std::vector<std::vector<CDCLSolver::Lit>> x(P, std::vector<CDCLSolver::Lit>(H));
        for (size_t p = 0; p < P; ++p) {
            std::vector<CDCLSolver::Lit> at_least_one;
            for (size_t h = 0; h < H; ++h) {
                x[p][h] = CDCLSolver::mk_lit(sat.new_var());
                at_least_one.push_back(x[p][h]);
            }
            CHECK(sat.add_clause(std::move(at_least_one)));
        }
        for (size_t h = 0; h < H; ++h) {
            for (size_t p1 = 0; p1 < P; ++p1) {
                for (size_t p2 = p1 + 1; p2 < P; ++p2) {
                    CHECK(sat.add_clause(CDCLSolver::neg(x[p1][h]), CDCLSolver::neg(x[p2][h])));
                }
            }
        }
        CHECK_EQ(sat.solve(100000), SolveOutcome::Unsat);
    }

    // 2. Multi-assumption unsat core extraction
    {
        CDCLSolver sat;
        auto a0 = CDCLSolver::mk_lit(sat.new_var());
        auto a1 = CDCLSolver::mk_lit(sat.new_var());
        auto a2 = CDCLSolver::mk_lit(sat.new_var());
        auto a3 = CDCLSolver::mk_lit(sat.new_var());
        auto u = CDCLSolver::mk_lit(sat.new_var());
        auto v = CDCLSolver::mk_lit(sat.new_var());

        // a1 -> u, a2 -> (u -> v), a3 -> !v; a0 is unrelated
        sat.add_clause(CDCLSolver::neg(a1), u);
        sat.add_clause(CDCLSolver::neg(a2), CDCLSolver::neg(u), v);
        sat.add_clause(CDCLSolver::neg(a3), CDCLSolver::neg(v));

        std::vector<CDCLSolver::Lit> assumps = {a0, a1, a2, a3};
        CHECK_EQ(sat.solve_assuming(assumps, 1000), SolveOutcome::Unsat);
        const auto& core = sat.unsat_core();
        CHECK(!core.empty());
        // Core must be UNSAT on its own and must NOT contain unrelated a0
        CHECK(std::find(core.begin(), core.end(), a0) == core.end());
        CHECK_EQ(sat.solve_assuming(core, 1000), SolveOutcome::Unsat);
        // Dropping a3 must make remaining assumptions SAT
        std::vector<CDCLSolver::Lit> without_a3 = {a0, a1, a2};
        CHECK_EQ(sat.solve_assuming(without_a3, 1000), SolveOutcome::Sat);
    }
}

TEST_CASE("Wallace Multiplier & Squaring Exhaustive + Z3 Differential Oracle") {
    set_strict_solver_check(true);

    // Exhaustive 4-bit squaring & multiplication vs naive shift-add check
    for (uint32_t a = 0; a < 16; ++a) {
        for (uint32_t b = 0; b < 16; ++b) {
            BVContext ctx;
            BVNodeId va = ctx.make_var("a", 4);
            BVNodeId vb = ctx.make_var("b", 4);
            BVNodeId sq_a = ctx.make_binary(BVOp::Mul, va, va, 4);
            BVNodeId prod = ctx.make_binary(BVOp::Mul, va, vb, 4);
            BVNodeId c1 = ctx.make_binary(BVOp::Eq, va, ctx.make_const(a, 4), 1);
            BVNodeId c2 = ctx.make_binary(BVOp::Eq, vb, ctx.make_const(b, 4), 1);
            BVNodeId c3 = ctx.make_binary(BVOp::Eq, prod, ctx.make_const((a * b) & 0xFu, 4), 1);
            BVNodeId c4 = ctx.make_binary(BVOp::Eq, sq_a, ctx.make_const((a * a) & 0xFu, 4), 1);
            BVNodeId q = ctx.make_binary(BVOp::And, ctx.make_binary(BVOp::And, c1, c2, 1),
                                         ctx.make_binary(BVOp::And, c3, c4, 1), 1);
            SolveOutcome r = solve_nonzero(ctx, q, 1000);
            CHECK_EQ(r.status, SolveOutcome::Sat);
        }
    }

    // Bounded 64-bit multiplication via domain narrowing (SExt(x) * SExt(y) == 143)
    {
        BVContext ctx;
        BVNodeId x32 = ctx.make_var("x", 32);
        BVNodeId y32 = ctx.make_var("y", 32);
        BVNodeId x = ctx.make_sext(x32, 32);
        BVNodeId y = ctx.make_sext(y32, 32);
        BVNodeId prod = ctx.make_binary(BVOp::Mul, x, y, 64);
        BVNodeId cond = ctx.make_binary(BVOp::Eq, prod, ctx.make_const(143, 64), 1);
        cond = ctx.make_binary(BVOp::And, cond, ctx.make_binary(BVOp::Sge, x, ctx.make_const(2, 64), 1), 1);
        cond = ctx.make_binary(BVOp::And, cond, ctx.make_binary(BVOp::Sle, x, ctx.make_const(50, 64), 1), 1);
        cond = ctx.make_binary(BVOp::And, cond, ctx.make_binary(BVOp::Sge, y, ctx.make_const(2, 64), 1), 1);
        cond = ctx.make_binary(BVOp::And, cond, ctx.make_binary(BVOp::Sle, y, ctx.make_const(50, 64), 1), 1);

        SolveOutcome r = solve_nonzero(ctx, cond, 10000);
        CHECK_EQ(r.status, SolveOutcome::Sat);
        CHECK_EQ(ctx.eval_concrete(cond, r.model), 1ULL);
    }

    // Randomized differential tests against Z3 across widths 8, 16, 32
    if (z3_available()) {
        std::mt19937 rng(20261129u);
        for (int trial = 0; trial < 30; ++trial) {
            uint32_t w = (trial % 3 == 0) ? 8u : ((trial % 3 == 1) ? 16u : 32u);
            uint64_t mask = width_mask(w);
            BVContext ctx;
            BVNodeId x = ctx.make_var("x", w);
            BVNodeId y = ctx.make_var("y", w);
            uint64_t lo = rng() % 15u;
            uint64_t hi = lo + 1u + (rng() % 15u);
            BVNodeId b1 = ctx.make_binary(BVOp::Uge, x, ctx.make_const(lo, w), 1);
            BVNodeId b2 = ctx.make_binary(BVOp::Ule, x, ctx.make_const(hi, w), 1);
            BVNodeId b3 = ctx.make_binary(BVOp::Uge, y, ctx.make_const(lo, w), 1);
            BVNodeId b4 = ctx.make_binary(BVOp::Ule, y, ctx.make_const(hi, w), 1);
            BVNodeId prod = (trial % 2 == 0)
                ? ctx.make_binary(BVOp::Mul, x, y, w)
                : ctx.make_binary(BVOp::Mul, x, x, w);
            uint64_t target = (rng() % 300u) & mask;
            BVNodeId eq = ctx.make_binary(BVOp::Eq, prod, ctx.make_const(target, w), 1);
            BVNodeId cond = ctx.make_binary(BVOp::And,
                ctx.make_binary(BVOp::And, b1, b2, 1),
                ctx.make_binary(BVOp::And, ctx.make_binary(BVOp::And, b3, b4, 1), eq, 1), 1);

            SolveOutcome res = solve_nonzero(ctx, cond, 20000);
            if (res.status != SolveOutcome::Unknown) {
                std::string z3_st;
                run_z3_smt2(ctx.export_smt2(cond, "wallace_diff"), z3_st);
                if (z3_st == "sat") CHECK_EQ(res.status, SolveOutcome::Sat);
                else if (z3_st == "unsat") CHECK_EQ(res.status, SolveOutcome::Unsat);
            }
        }
    }
}

TEST_CASE("BVIncrementalSolver - Block Model Enumeration, Push/Pop, Tracked Unsat Core, and Optimize") {
    // 1. Enumerate all solutions of x + y == 5, x in [0, 5], y in [0, 5]
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 16);
        BVNodeId y = ctx.make_var("y", 16);
        BVNodeId cond = ctx.make_binary(BVOp::Eq, ctx.make_binary(BVOp::Add, x, y, 16), ctx.make_const(5, 16), 1);
        cond = ctx.make_binary(BVOp::And, cond, ctx.make_binary(BVOp::Sge, x, ctx.make_const(0, 16), 1), 1);
        cond = ctx.make_binary(BVOp::And, cond, ctx.make_binary(BVOp::Sge, y, ctx.make_const(0, 16), 1), 1);
        cond = ctx.make_binary(BVOp::And, cond, ctx.make_binary(BVOp::Sle, x, ctx.make_const(5, 16), 1), 1);
        cond = ctx.make_binary(BVOp::And, cond, ctx.make_binary(BVOp::Sle, y, ctx.make_const(5, 16), 1), 1);

        BVIncrementalSolver inc(ctx);
        CHECK(inc.assert_true(cond));
        int count = 0;
        while (true) {
            auto r = inc.solve();
            if (r.status == SolveOutcome::Unsat) break;
            CHECK_EQ(r.status, SolveOutcome::Sat);
            CHECK_EQ(r.model[0] + r.model[1], 5ULL);
            ++count;
            CHECK(count <= 6);
            inc.block_model({0, 1}, r.model);
        }
        CHECK_EQ(count, 6);
    }

    // 2. Push/pop scopes
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 16);
        BVIncrementalSolver inc(ctx);
        CHECK(inc.assert_true(ctx.make_binary(BVOp::Sge, x, ctx.make_const(10, 16), 1)));
        inc.push();
        CHECK(inc.assert_true(ctx.make_binary(BVOp::Slt, x, ctx.make_const(5, 16), 1)));
        CHECK_EQ(inc.solve().status, SolveOutcome::Unsat);
        inc.pop();
        auto r = inc.solve();
        CHECK_EQ(r.status, SolveOutcome::Sat);
        CHECK(sign_extend_bits(r.model[0], 16) >= 10);
    }

    // 3. Tracked assertions & minimal unsat core
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 32);
        BVNodeId y = ctx.make_var("y", 32);
        BVIncrementalSolver inc(ctx);
        inc.add_tracked_assertion(ctx.make_binary(BVOp::Sgt, x, ctx.make_const(10, 32), 1), 100);
        inc.add_tracked_assertion(ctx.make_binary(BVOp::Sgt, y, ctx.make_const(0, 32), 1), 101);
        inc.add_tracked_assertion(ctx.make_binary(BVOp::Slt, x, ctx.make_const(5, 32), 1), 102);

        auto r = inc.solve_tracked({100, 101, 102});
        CHECK_EQ(r.status, SolveOutcome::Unsat);
        CHECK(!r.unsat_core_tags.empty());
        CHECK(std::find(r.unsat_core_tags.begin(), r.unsat_core_tags.end(), 101u) == r.unsat_core_tags.end());
        CHECK_EQ(inc.solve_tracked(r.unsat_core_tags).status, SolveOutcome::Unsat);
    }

    // 4. Optimize signed and unsigned objective
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 32);
        BVNodeId y = ctx.make_var("y", 32);
        BVNodeId sum = ctx.make_binary(BVOp::Add, x, y, 32);
        BVIncrementalSolver inc(ctx);
        inc.assert_true(ctx.make_binary(BVOp::Sge, x, ctx.make_const(static_cast<uint64_t>(-10), 32), 1));
        inc.assert_true(ctx.make_binary(BVOp::Sle, x, ctx.make_const(20, 32), 1));
        inc.assert_true(ctx.make_binary(BVOp::Sge, y, ctx.make_const(static_cast<uint64_t>(-5), 32), 1));
        inc.assert_true(ctx.make_binary(BVOp::Sle, y, ctx.make_const(30, 32), 1));
        inc.assert_true(ctx.make_binary(BVOp::Sgt, sum, ctx.make_const(static_cast<uint64_t>(-7), 32), 1));

        int64_t min_val = 0;
        auto rmin = inc.optimize(sum, /*minimize=*/true, /*is_signed=*/true, 10000, 0, &min_val);
        CHECK_EQ(rmin.status, SolveOutcome::Sat);
        CHECK(rmin.optimal);
        CHECK_EQ(min_val, -6);

        int64_t max_val = 0;
        auto rmax = inc.optimize(sum, /*minimize=*/false, /*is_signed=*/true, 10000, 0, &max_val);
        CHECK_EQ(rmax.status, SolveOutcome::Sat);
        CHECK(rmax.optimal);
        CHECK_EQ(max_val, 50);
    }
}

TEST_CASE("Word-Level Preprocessor - Difference Logic, Negative Cycles, and Equality Substitution") {
    // 1. 60-variable difference-logic chain (feasible) & negative cycle (unsat)
    {
        BVContext ctx;
        std::vector<BVNodeId> x(60);
        for (size_t i = 0; i < 60; ++i) {
            x[i] = ctx.make_var("v" + std::to_string(i), 32);
        }
        BVNodeId cond = ctx.make_const(1, 1);
        for (size_t i = 0; i < 60; ++i) {
            cond = ctx.make_binary(BVOp::And, cond,
                ctx.make_binary(BVOp::Sge, x[i], ctx.make_const(0, 32), 1), 1);
            cond = ctx.make_binary(BVOp::And, cond,
                ctx.make_binary(BVOp::Sle, x[i], ctx.make_const(10000, 32), 1), 1);
        }
        for (size_t i = 0; i + 1 < 60; ++i) {
            // x[i] + 5 <= x[i+1]
            BVNodeId lhs = ctx.make_binary(BVOp::Add, x[i], ctx.make_const(5, 32), 32);
            cond = ctx.make_binary(BVOp::And, cond, ctx.make_binary(BVOp::Sle, lhs, x[i + 1], 1), 1);
        }
        SolveOutcome r = solve_nonzero(ctx, cond, 0); // 0 conflicts -> cheap tiers only!
        CHECK_EQ(r.status, SolveOutcome::Sat);
        CHECK_EQ(ctx.eval_concrete(cond, r.model), 1ULL);

        // Add negative cycle: x[59] + 1 <= x[0]
        BVNodeId bad = ctx.make_binary(BVOp::And, cond,
            ctx.make_binary(BVOp::Sle, ctx.make_binary(BVOp::Add, x[59], ctx.make_const(1, 32), 32), x[0], 1), 1);
        SolveOutcome r_unsat = solve_nonzero(ctx, bad, 0);
        CHECK_EQ(r_unsat.status, SolveOutcome::Unsat);
    }

    // 2. Acyclic equality substitution chain + cyclic equality edge case
    {
        BVContext ctx;
        BVNodeId a = ctx.make_var("a", 32);
        BVNodeId b = ctx.make_var("b", 32);
        BVNodeId c = ctx.make_var("c", 32);
        // a == b + 3, b == c * 2, c + a == 15 => 3*c + 3 == 15 => c == 4, b == 8, a == 11
        BVNodeId e1 = ctx.make_binary(BVOp::Eq, a, ctx.make_binary(BVOp::Add, b, ctx.make_const(3, 32), 32), 1);
        BVNodeId e2 = ctx.make_binary(BVOp::Eq, b, ctx.make_binary(BVOp::Mul, c, ctx.make_const(2, 32), 32), 1);
        BVNodeId e3 = ctx.make_binary(BVOp::Eq, ctx.make_binary(BVOp::Add, c, a, 32), ctx.make_const(15, 32), 1);
        BVNodeId dom = ctx.make_binary(BVOp::And,
            ctx.make_binary(BVOp::Sge, c, ctx.make_const(0, 32), 1),
            ctx.make_binary(BVOp::Sle, c, ctx.make_const(100, 32), 1), 1);
        BVNodeId cond = ctx.make_binary(BVOp::And, ctx.make_binary(BVOp::And, e1, e2, 1),
                                        ctx.make_binary(BVOp::And, e3, dom, 1), 1);
        SolveOutcome r = solve_nonzero(ctx, cond, 10000);
        CHECK_EQ(r.status, SolveOutcome::Sat);
        CHECK_EQ(ctx.eval_concrete(cond, r.model), 1ULL);
        CHECK_EQ(r.model[2], 4ULL);
        CHECK_EQ(r.model[1], 8ULL);
        CHECK_EQ(r.model[0], 11ULL);
    }

    // Cyclic equality a == b && b == a && a != b must be Unsat
    {
        BVContext ctx;
        BVNodeId a = ctx.make_var("a", 16);
        BVNodeId b = ctx.make_var("b", 16);
        BVNodeId cond = ctx.make_binary(BVOp::And,
            ctx.make_binary(BVOp::Eq, a, b, 1),
            ctx.make_binary(BVOp::And, ctx.make_binary(BVOp::Eq, b, a, 1),
                            ctx.make_binary(BVOp::Ne, a, b, 1), 1), 1);
        CHECK_EQ(solve_nonzero(ctx, cond, 1000).status, SolveOutcome::Unsat);
    }
}

TEST_CASE("MaxSMT - Weighted Core-Guided Solving, Hard Unsat Core, and Exhaustive Oracle") {
    // 1. Classic weighted trade-off: a0 (w=5) conflicts with a1 (w=3) and a2 (w=3)
    //    Optimal: violate a0 -> cost = 5 (rather than violating a1 + a2 -> cost = 6)
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 8);
        BVNodeId y = ctx.make_var("y", 8);
        BVNodeId z = ctx.make_var("z", 8);
        // Hard: x, y, z in {0, 1}
        std::vector<std::pair<BVNodeId, uint32_t>> hard;
        for (auto [v, tag] : std::vector<std::pair<BVNodeId, uint32_t>>{{x, 1}, {y, 2}, {z, 3}}) {
            hard.push_back({ctx.make_binary(BVOp::Ule, v, ctx.make_const(1, 8), 1), tag});
        }
        // Hard: !(x == 1 && y == 1) and !(x == 1 && z == 1)
        hard.push_back({ctx.make_unary(BVOp::Not,
            ctx.make_binary(BVOp::And,
                ctx.make_binary(BVOp::Eq, x, ctx.make_const(1, 8), 1),
                ctx.make_binary(BVOp::Eq, y, ctx.make_const(1, 8), 1), 1), 1), 4});
        hard.push_back({ctx.make_unary(BVOp::Not,
            ctx.make_binary(BVOp::And,
                ctx.make_binary(BVOp::Eq, x, ctx.make_const(1, 8), 1),
                ctx.make_binary(BVOp::Eq, z, ctx.make_const(1, 8), 1), 1), 1), 5});

        std::vector<SoftConstraint> soft = {
            {ctx.make_binary(BVOp::Eq, x, ctx.make_const(1, 8), 1), 5, 10},
            {ctx.make_binary(BVOp::Eq, y, ctx.make_const(1, 8), 1), 3, 11},
            {ctx.make_binary(BVOp::Eq, z, ctx.make_const(1, 8), 1), 3, 12},
        };
        MaxSmtResult r = solve_maxsmt(ctx, hard, soft);
        CHECK_EQ(r.status, SolveOutcome::Sat);
        CHECK(r.optimal);
        CHECK_EQ(r.total_cost, 5ULL);
        CHECK_EQ(r.model[0], 0ULL);
        CHECK_EQ(r.model[1], 1ULL);
        CHECK_EQ(r.model[2], 1ULL);
    }

    // 2. Hard UNSAT reports hard_unsat_core
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 16);
        BVNodeId y = ctx.make_var("y", 16);
        std::vector<std::pair<BVNodeId, uint32_t>> hard = {
            {ctx.make_binary(BVOp::Sgt, x, ctx.make_const(10, 16), 1), 1},
            {ctx.make_binary(BVOp::Sgt, y, ctx.make_const(0, 16), 1), 2},
            {ctx.make_binary(BVOp::Slt, x, ctx.make_const(5, 16), 1), 3},
        };
        std::vector<SoftConstraint> soft = {
            {ctx.make_binary(BVOp::Eq, y, ctx.make_const(7, 16), 1), 10, 99}
        };
        MaxSmtResult r = solve_maxsmt(ctx, hard, soft);
        CHECK_EQ(r.status, SolveOutcome::Unsat);
        CHECK(!r.hard_unsat_core.empty());
        CHECK(std::find(r.hard_unsat_core.begin(), r.hard_unsat_core.end(), 2u) == r.hard_unsat_core.end());
    }

    // 3. Randomized 20-instance exhaustive brute-force oracle check on 4-bit vars
    std::mt19937 rng(424242u);
    for (int trial = 0; trial < 20; ++trial) {
        BVContext ctx;
        BVNodeId a = ctx.make_var("a", 4);
        BVNodeId b = ctx.make_var("b", 4);
        BVNodeId c = ctx.make_var("c", 4);
        std::vector<std::pair<BVNodeId, uint32_t>> hard;
        // a + b <= 10 (unsigned), c < 8
        hard.push_back({ctx.make_binary(BVOp::Ule, a, ctx.make_const(7, 4), 1), 1});
        hard.push_back({ctx.make_binary(BVOp::Ule, b, ctx.make_const(7, 4), 1), 2});
        hard.push_back({ctx.make_binary(BVOp::Ule, c, ctx.make_const(7, 4), 1), 3});
        hard.push_back({ctx.make_binary(BVOp::Ule,
            ctx.make_binary(BVOp::Add, a, b, 4), ctx.make_const(8 + (rng() % 5), 4), 1), 4});

        std::vector<SoftConstraint> soft;
        for (int s = 0; s < 5; ++s) {
            uint32_t tgt = rng() % 8;
            BVNodeId v = (s % 3 == 0) ? a : ((s % 3 == 1) ? b : c);
            BVNodeId cond = (s % 2 == 0)
                ? ctx.make_binary(BVOp::Uge, v, ctx.make_const(tgt, 4), 1)
                : ctx.make_binary(BVOp::Eq, ctx.make_binary(BVOp::Add, a, c, 4), ctx.make_const(tgt, 4), 1);
            soft.push_back({cond, 1ULL + (rng() % 7ULL), static_cast<uint32_t>(100 + s)});
        }

        uint64_t brute_best = UINT64_MAX;
        for (uint64_t va = 0; va < 16; ++va) {
            for (uint64_t vb = 0; vb < 16; ++vb) {
                for (uint64_t vc = 0; vc < 16; ++vc) {
                    std::vector<uint64_t> m = {va, vb, vc};
                    bool h_ok = true;
                    for (const auto& [hc, t] : hard) {
                        (void)t;
                        if (ctx.eval_concrete(hc, m) == 0) { h_ok = false; break; }
                    }
                    if (!h_ok) continue;
                    uint64_t cost = 0;
                    for (const auto& sc : soft) {
                        if (ctx.eval_concrete(sc.cond, m) == 0) cost += sc.weight;
                    }
                    brute_best = std::min(brute_best, cost);
                }
            }
        }

        MaxSmtResult r = solve_maxsmt(ctx, hard, soft);
        CHECK_EQ(r.status, SolveOutcome::Sat);
        CHECK(r.optimal);
        CHECK_EQ(r.total_cost, brute_best);
    }
}

TEST_CASE("CDCLSolver - Exact LRAT Proof Recording Across PHP, Tseitin, ReduceDB, and Assumptions") {
    // 1. PHP(5, 4) and PHP(6, 5) (exercises 1-UIP, minimization, restarts, reduce_db deletions)
    for (size_t holes : {3u, 4u, 5u}) {
        const size_t pigeons = holes + 1;
        CDCLSolver sat(/*record_proof=*/true);
        std::vector<std::vector<CDCLSolver::Lit>> x(pigeons, std::vector<CDCLSolver::Lit>(holes));
        for (size_t p = 0; p < pigeons; ++p) {
            std::vector<CDCLSolver::Lit> row;
            for (size_t h = 0; h < holes; ++h) {
                x[p][h] = CDCLSolver::mk_lit(sat.new_var());
                row.push_back(x[p][h]);
            }
            CHECK(sat.add_clause(std::move(row)));
        }
        for (size_t h = 0; h < holes; ++h) {
            for (size_t p1 = 0; p1 < pigeons; ++p1) {
                for (size_t p2 = p1 + 1; p2 < pigeons; ++p2) {
                    CHECK(sat.add_clause(CDCLSolver::neg(x[p1][h]), CDCLSolver::neg(x[p2][h])));
                }
            }
        }
        CHECK_EQ(sat.solve(200000), SolveOutcome::Unsat);
        SatProof proof = sat.extract_proof();
        SatProofCheckResult lrat = verify_lrat_proof(proof);
        CHECK(lrat.valid);
        CHECK(lrat.steps_checked > 0u);
        if (holes <= 4u) {
            CHECK(verify_rup_proof(proof).valid);
        }
    }

    // 2. Tseitin XOR-chain parity UNSAT via mk_xor / mk_and / mk_ite gates
    {
        CDCLSolver sat(/*record_proof=*/true);
        std::vector<CDCLSolver::Lit> v(10);
        for (size_t i = 0; i < v.size(); ++i) v[i] = CDCLSolver::mk_lit(sat.new_var());
        CDCLSolver::Lit acc1 = v[0];
        for (size_t i = 1; i < v.size(); ++i) acc1 = sat.mk_xor(acc1, v[i]);
        CDCLSolver::Lit acc2 = v[v.size() - 1];
        for (size_t i = v.size() - 1; i-- > 0;) acc2 = sat.mk_xor(acc2, v[i]);
        CHECK(sat.add_clause(sat.mk_xor(acc1, acc2)));
        CHECK_EQ(sat.solve(50000), SolveOutcome::Unsat);
        SatProof proof = sat.extract_proof();
        CHECK(verify_lrat_proof(proof).valid);
        CHECK(verify_rup_proof(proof).valid);
    }

    // 3. Multi-assumption solve_assuming UNSAT core & direct complementary assumptions
    {
        CDCLSolver sat(/*record_proof=*/true);
        auto a0 = CDCLSolver::mk_lit(sat.new_var());
        auto a1 = CDCLSolver::mk_lit(sat.new_var());
        auto a2 = CDCLSolver::mk_lit(sat.new_var());
        auto m  = CDCLSolver::mk_lit(sat.new_var());
        // a0 -> m, m -> !a2
        CHECK(sat.add_clause(CDCLSolver::neg(a0), m));
        CHECK(sat.add_clause(CDCLSolver::neg(m), CDCLSolver::neg(a2)));
        CDCLSolver::Lit assumps[3] = {a0, a1, a2};
        CHECK_EQ(sat.solve_assuming(assumps, 10000), SolveOutcome::Unsat);
        SatProof aproof = sat.extract_assumption_proof(assumps);
        CHECK(verify_lrat_proof(aproof).valid);
        CHECK(verify_rup_proof(aproof).valid);

        // Complementary assumptions: [a1, !a1]
        CDCLSolver::Lit comp[2] = {a1, CDCLSolver::neg(a1)};
        CHECK_EQ(sat.solve_assuming(comp, 10000), SolveOutcome::Unsat);
        SatProof cproof = sat.extract_assumption_proof(comp);
        CHECK(verify_lrat_proof(cproof).valid);
    }

    // 4. Sequential solve_assuming + assert_derived_unit closing a disjunction clause
    {
        CDCLSolver sat(/*record_proof=*/true);
        auto x = CDCLSolver::mk_lit(sat.new_var());
        auto y = CDCLSolver::mk_lit(sat.new_var());
        auto d0 = sat.mk_xor(x, x); // false
        auto d1 = sat.mk_xor(y, sat.mk_and(y, y)); // false via CNF
        // Force x == y, and try to prove (x^y) | (y^x) is impossible
        auto z = CDCLSolver::mk_lit(sat.new_var());
        CHECK(sat.add_clause(CDCLSolver::neg(x), z));
        CHECK(sat.add_clause(x, CDCLSolver::neg(z)));
        auto diff0 = sat.mk_xor(x, z);
        auto diff1 = sat.mk_xor(z, x);
        (void)d0;
        (void)d1;
        CHECK(sat.add_clause(std::vector<CDCLSolver::Lit>{diff0, diff1}));
        CHECK_EQ(sat.solve_assuming(diff0, 10000), SolveOutcome::Unsat);
        if (sat.is_ok()) {
            CHECK(sat.assert_derived_unit(CDCLSolver::neg(diff0), sat.last_core_proof_id()) == false ||
                  sat.solve_assuming(diff1, 10000) == SolveOutcome::Unsat);
            if (sat.is_ok()) {
                sat.assert_derived_unit(CDCLSolver::neg(diff1), sat.last_core_proof_id());
            }
        }
        CHECK(!sat.is_ok());
        SatProof proof = sat.extract_proof();
        CHECK(verify_lrat_proof(proof).valid);
        CHECK(verify_rup_proof(proof).valid);
        CHECK(verify_lrat_proof(canonicalize_sat_proof(proof)).valid);
    }

    // 5. enable_proof_recording() refuses to corrupt state after clauses are added
    {
        CDCLSolver sat(/*record_proof=*/false);
        auto a = CDCLSolver::mk_lit(sat.new_var());
        CHECK(sat.add_clause(a));
        CHECK(!sat.enable_proof_recording());
    }
}

#ifdef BRASS_STANDALONE_TEST
BRASS_TEST_MAIN()
#endif
