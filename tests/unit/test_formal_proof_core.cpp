#include "test_framework.hpp"

#include <brass/brass.hpp>
#include <brass/interpreter/interpreter.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/gvn.hpp>
#include <brass/mir/sccp.hpp>
#include <brass/verify/bv_simplex.hpp>
#include <brass/verify/bv_solver.hpp>
#include <brass/verify/gpu_proof_receipt.hpp>
#include <brass/verify/sat_proof.hpp>
#include <brass/verify/smt_equiv.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace brass;
using namespace brass::verify;

namespace {

uint32_t f32_to_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

float bits_to_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Helper: build a small valid LRAT proof of UNSAT for:
//   (1) (x1 | x2)
//   (2) (x1 | -x2)
//   (3) (-x1 | x2)
//   (4) (-x1 | -x2)
SatProof make_valid_2var_lrat_proof() {
    SatProof p;
    p.num_vars = 2;
    p.original_clauses = {
        {1, {1, 2}},
        {2, {1, -2}},
        {3, {-1, 2}},
        {4, {-1, -2}},
    };
    // Step 5: derive (x1) with hints [1, 2] (assume -1: (1) forces +2, (2) conflicts)
    p.steps.push_back({SatProofStep::Kind::Add, 5, {1}, {1, 2}});
    // Step 6: derive (-x1) with hints [3, 4] (assume +1: (3) forces +2, (4) conflicts)
    p.steps.push_back({SatProofStep::Kind::Add, 6, {-1}, {3, 4}});
    // Step 7: derive empty clause with hints [5, 6]
    p.steps.push_back({SatProofStep::Kind::Add, 7, {}, {5, 6}});
    return p;
}

} // namespace

TEST_CASE("Formal Core - Standalone LRAT and RUP Proof Checker Soundness and Tamper Rejection") {
    const SatProof valid = make_valid_2var_lrat_proof();
    {
        SatProofCheckResult r = verify_lrat_proof(valid);
        CHECK(r.valid);
        CHECK_EQ(r.steps_checked, 3u);
        CHECK_EQ(r.hints_checked, 6u);

        SatProofCheckResult rup = verify_rup_proof(valid);
        CHECK(rup.valid);
        CHECK_EQ(rup.steps_checked, 3u);

        // Export formats must be non-empty and well-formed
        const std::string cnf = export_dimacs_cnf(valid);
        const std::string lrat = export_lrat(valid);
        const std::string drat = export_drat(valid);
        CHECK(cnf.find("p cnf 2 4") != std::string::npos);
        CHECK(lrat.find("5 1 0 1 2 0") != std::string::npos);
        CHECK(lrat.find("7 0 5 6 0") != std::string::npos);
        CHECK(drat.find("1 0\n-1 0\n0\n") != std::string::npos);
    }

    // 1. Empty proof rejected
    {
        SatProof p;
        p.num_vars = 1;
        CHECK(!verify_lrat_proof(p).valid);
        CHECK(!verify_rup_proof(p).valid);
    }

    // 2. Missing empty clause derivation rejected
    {
        SatProof p = valid;
        p.steps.pop_back();
        CHECK(!verify_lrat_proof(p).valid);
        CHECK(!verify_rup_proof(p).valid);
    }

    // 3. Missing LRAT hints rejected
    {
        SatProof p = valid;
        p.steps[0].hints.clear();
        CHECK(!verify_lrat_proof(p).valid);
    }

    // 4. Non-unit hint (wrong clause id) rejected
    {
        SatProof p = valid;
        p.steps[0].hints = {3, 2}; // under -1, clause 3 (-1 | 2) is already satisfied!
        CHECK(!verify_lrat_proof(p).valid);
    }

    // 5. Trailing unused hint after conflict rejected
    {
        SatProof p = valid;
        p.steps[0].hints = {1, 2, 3};
        CHECK(!verify_lrat_proof(p).valid);
    }

    // 6. Use-after-delete rejected (delete clause 1 before step 5 needs it)
    {
        SatProof p = valid;
        p.steps.insert(p.steps.begin(), SatProofStep{SatProofStep::Kind::Delete, 0, {}, {1}});
        CHECK(!verify_lrat_proof(p).valid);
        CHECK(!verify_rup_proof(p).valid);
    }

    // 7. Duplicate clause ID rejected
    {
        SatProof p = valid;
        p.steps[1].id = 5;
        CHECK(!verify_lrat_proof(p).valid);
    }

    // 8. Out-of-range variable / literal 0 rejected
    {
        SatProof p = valid;
        p.steps[0].lits = {99};
        CHECK(!verify_lrat_proof(p).valid);

        SatProof p0 = valid;
        p0.original_clauses[0].lits.push_back(0);
        CHECK(!verify_lrat_proof(p0).valid);
    }

    // 9. Tautological or duplicate-literal derived clause rejected
    {
        SatProof p = valid;
        p.steps.insert(p.steps.begin(), SatProofStep{SatProofStep::Kind::Add, 10, {1, -1}, {1}});
        CHECK(!verify_lrat_proof(p).valid);

        SatProof pdup = valid;
        pdup.steps[0].lits = {1, 1};
        CHECK(!verify_lrat_proof(pdup).valid);
    }

    // 10. Non-unit assumption clause rejected
    {
        SatProof p = valid;
        p.assumption_clauses.push_back({99, {1, 2}});
        CHECK(!verify_lrat_proof(p).valid);
    }

    // 11. Extra step after empty clause rejected
    {
        SatProof p = valid;
        p.steps.push_back({SatProofStep::Kind::Add, 8, {}, {5, 6}});
        CHECK(!verify_lrat_proof(p).valid);
    }

    // 12. Hash sensitivity
    {
        const auto h1 = hash_sat_proof(valid);
        SatProof p2 = valid;
        p2.steps[0].hints = {2, 1};
        const auto h2 = hash_sat_proof(p2);
        CHECK(h1 != h2);
    }

    // 13. Adversarial INT32_MIN literal & num_vars > INT32_MAX rejected without UB
    {
        SatProof p = valid;
        p.num_vars = 0x80000000u;
        p.steps[0].lits = {std::numeric_limits<int32_t>::min()};
        CHECK(!verify_lrat_proof(p).valid);
        CHECK(!verify_rup_proof(p).valid);
    }

    // 14. Empty delete, delete after empty clause, invalid Kind, and RUP duplicate lit rejected
    {
        SatProof p_ed = valid;
        p_ed.steps.insert(p_ed.steps.begin(), SatProofStep{SatProofStep::Kind::Delete, 0, {}, {}});
        CHECK(!verify_lrat_proof(p_ed).valid);
        CHECK(!verify_rup_proof(p_ed).valid);

        SatProof p_da = valid;
        p_da.steps.push_back(SatProofStep{SatProofStep::Kind::Delete, 0, {}, {1}});
        CHECK(!verify_lrat_proof(p_da).valid);
        CHECK(!verify_rup_proof(p_da).valid);

        SatProof p_kind = valid;
        p_kind.steps[0].kind = static_cast<SatProofStep::Kind>(99);
        CHECK(!verify_lrat_proof(p_kind).valid);
        CHECK(!verify_rup_proof(p_kind).valid);

        SatProof p_dup = valid;
        p_dup.steps[0].lits = {1, 1};
        CHECK(!verify_rup_proof(p_dup).valid);
    }

    // 15. Canonicalization maps interleaved original/step/assumption IDs sequentially for external LRAT
    {
        SatProof interleaved;
        interleaved.num_vars = 2;
        // Original clause IDs 1, 2, 5 (gap from intermediate step 4) + assumption ID 9
        interleaved.original_clauses = {{1, {1, 2}}, {2, {1, -2}}, {5, {-1}}};
        interleaved.steps.push_back({SatProofStep::Kind::Add, 4, {1}, {1, 2}});
        interleaved.steps.push_back({SatProofStep::Kind::Add, 7, {}, {4, 5}});
        CHECK(verify_lrat_proof(interleaved).valid);

        SatProof canon = canonicalize_sat_proof(interleaved);
        CHECK_EQ(canon.original_clauses[0].id, 1u);
        CHECK_EQ(canon.original_clauses[1].id, 2u);
        CHECK_EQ(canon.original_clauses[2].id, 3u);
        CHECK_EQ(canon.steps[0].id, 4u);
        CHECK_EQ(canon.steps[1].id, 5u);
        CHECK(verify_lrat_proof(canon).valid);
        const std::string lrat = export_lrat(interleaved);
        CHECK(lrat.find("4 1 0 1 2 0") != std::string::npos);
        CHECK(lrat.find("5 0 4 3 0") != std::string::npos);
    }
}

TEST_CASE("Formal Core - Farkas and LIA Branch-and-Bound Proof Certificates") {
    // 1. Multi-row LRA simplex contradiction requiring pivots
    {
        LraSimplex s;
        uint32_t x = s.add_var(false, 2, true, 100, true);
        uint32_t y = s.add_var(false, 3, true, 100, true);
        CHECK(s.add_linear_le({{x, 1}, {y, 1}}, 4)); // x + y <= 4, but x >= 2 and y >= 3 => x + y >= 5
        LiaProofNode proof;
        CHECK(s.check_lra_certified(proof) == SimplexStatus::Unsat);
        CHECK(proof.kind == LiaProofNode::Kind::Farkas);

        LiaProofCheckResult chk = verify_lia_proof(s.problem_spec(), proof);
        CHECK(chk.valid);
        CHECK_EQ(chk.leaves_checked, 1u);

        // Tamper with multiplier: negate it -> must be rejected
        FarkasCertificate bad_neg = proof.farkas;
        bad_neg.multipliers[0].second.num = -bad_neg.multipliers[0].second.num;
        CHECK(!verify_farkas_certificate(s.problem_spec(), bad_neg).valid);

        // Tamper with multiplier: double one entry -> variable cancellation fails
        FarkasCertificate bad_cancel = proof.farkas;
        bad_cancel.multipliers[0].second.num *= 2;
        CHECK(!verify_farkas_certificate(s.problem_spec(), bad_cancel).valid);
    }

    // 2. Integer GCD equality contradiction: 2x + 4y == 3
    {
        LraSimplex s;
        uint32_t x = s.add_var(true, -100, true, 100, true);
        uint32_t y = s.add_var(true, -100, true, 100, true);
        CHECK(s.add_linear_eq({{x, 2}, {y, 4}}, 3));
        LiaProofNode proof;
        CHECK(s.check_lia_certified(proof) == SimplexStatus::Unsat);
        CHECK(proof.kind == LiaProofNode::Kind::GcdEq);
        LiaProofCheckResult chk = verify_lia_proof(s.problem_spec(), proof);
        CHECK(chk.valid);
    }

    // 3. Integer GCD inequality tightening: 2x + 2y <= 3 and x + y >= 2
    {
        LraSimplex s;
        uint32_t x = s.add_var(true, -50, true, 50, true);
        uint32_t y = s.add_var(true, -50, true, 50, true);
        CHECK(s.add_linear_le({{x, 2}, {y, 2}}, 3));
        CHECK(s.add_linear_ge({{x, 1}, {y, 1}}, 2));
        LiaProofNode proof;
        CHECK(s.check_lia_certified(proof) == SimplexStatus::Unsat);
        LiaProofCheckResult chk = verify_lia_proof(s.problem_spec(), proof);
        CHECK(chk.valid);
    }

    // 4. LRA-feasible, LIA-infeasible diamond requiring Branch-and-Bound tree proof:
    //    2x + 2y >= 1, 2x + 2y <= 3, 2x - 2y >= -1, 2x - 2y <= 1
    //    Wait: (0.5, 0.5) satisfies: x+y=1 (in [0.5, 1.5]), x-y=0 (in [-0.5, 0.5]).
    //    For integers: x+y=1 and x-y=0 => 2x=1 (impossible!).
    {
        LraSimplex s;
        uint32_t x = s.add_var(true, -10, true, 10, true);
        uint32_t y = s.add_var(true, -10, true, 10, true);
        CHECK(s.add_linear_eq({{x, 1}, {y, 1}}, 1));
        CHECK(s.add_linear_le({{x, 1}, {y, -1}}, 0));
        CHECK(s.add_linear_ge({{x, 1}, {y, -1}}, 0));
        // LRA is SAT at (0.5, 0.5), LIA is UNSAT!
        LiaProofNode proof;
        CHECK(s.check_lia_certified(proof, 64) == SimplexStatus::Unsat);
        CHECK(proof.kind == LiaProofNode::Kind::Branch);
        LiaProofCheckResult chk = verify_lia_proof(s.problem_spec(), proof);
        CHECK(chk.valid);
        CHECK(chk.branches_checked >= 1u);
        CHECK(chk.leaves_checked >= 2u);

        // Tamper: dropping right child must fail verification
        proof.right.reset();
        CHECK(!verify_lia_proof(s.problem_spec(), proof).valid);
    }

    // 5. Adversarial INT128_MIN / INT128_MAX overflow & out-of-range bounds rejected cleanly
    {
        LinearProblemSpec spec;
        spec.is_int = {true};
        LinearInequality li;
        li.terms = {{0, 1}};
        li.rhs = static_cast<i128>(1) << 126; // exceeds kMaxRatMag
        spec.inequalities.push_back(li);

        FarkasCertificate bad_lam;
        bad_lam.multipliers = {{0, ExactRational{static_cast<i128>(1) << 100, 1}}};
        CHECK(!verify_farkas_certificate(spec, bad_lam).valid);

        // Extreme split_floor = INT128_MAX must be rejected without UB
        LiaProofNode bad_branch;
        bad_branch.kind = LiaProofNode::Kind::Branch;
        bad_branch.split_var = 0;
        const i128 half_max = (static_cast<i128>(1) << 126) - 1;
        bad_branch.split_floor = half_max + half_max + 1;
        bad_branch.left = std::make_unique<LiaProofNode>();
        bad_branch.right = std::make_unique<LiaProofNode>();
        CHECK(!verify_lia_proof(spec, bad_branch).valid);

        // Bounds exceeding kMaxRatMag in LraSimplex::add_var return Unknown (not unverifiable Unsat)
        LraSimplex ovf;
        ovf.add_var(true, INT64_MAX, true, 0, true);
        LiaProofNode ovf_proof;
        CHECK(ovf.check_lra_certified(ovf_proof) == SimplexStatus::Unknown);
    }
}

TEST_CASE("Formal Core - Proof-Carrying solve_nonzero_certified Across BV, Arrays, and FP") {
    CertifiedSolveOptions opts;
    opts.max_sat_conflicts = 50000;
    opts.require_checked_proof = true;
    opts.retain_sat_proof = true;

    // 1. Constant false
    {
        BVContext ctx;
        BVNodeId f = ctx.make_const(0, 1);
        CertifiedSolveOutcome r = solve_nonzero_certified(ctx, f, opts);
        CHECK_EQ(r.status, SolveOutcome::Unsat);
        CHECK(r.cert_kind == ProofCertificateKind::ConstantFalse);
        CHECK(r.independently_verified);
    }

    // 2. Linear integer BV UNSAT (widened to 32-bit so x+y cannot wrap) -> certified Farkas/LIA proof
    {
        BVContext ctx;
        BVNodeId x16 = ctx.make_var("x", 16);
        BVNodeId y16 = ctx.make_var("y", 16);
        BVNodeId x = ctx.make_sext(x16, 16);
        BVNodeId y = ctx.make_sext(y16, 16);
        BVNodeId c10 = ctx.make_const(10, 32);
        BVNodeId c20 = ctx.make_const(20, 32);
        BVNodeId c25 = ctx.make_const(25, 32);
        BVNodeId cond = ctx.make_binary(
            BVOp::And,
            ctx.make_binary(BVOp::And, ctx.make_binary(BVOp::Sge, x, c10, 1),
                            ctx.make_binary(BVOp::Sge, y, c20, 1), 1),
            ctx.make_binary(BVOp::Sle, ctx.make_binary(BVOp::Add, x, y, 32), c25, 1), 1);
        CertifiedSolveOutcome r = solve_nonzero_certified(ctx, cond, opts);
        CHECK_EQ(r.status, SolveOutcome::Unsat);
        CHECK(r.cert_kind == ProofCertificateKind::SimplexFarkasProof);
        CHECK(r.independently_verified);
        CHECK(r.proof_hash != std::make_pair(uint64_t{0}, uint64_t{0}));
    }

    // 2b. Regression: width > 64 constant (zext(x61, 4) <s (2^64-1) in 65-bit) is SAT, NOT Unsat
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 61);
        BVNodeId z = ctx.make_zext(x, 4);
        BVNodeId c = ctx.make_const(UINT64_MAX, 65);
        BVNodeId bad = ctx.make_binary(BVOp::Slt, z, c, 1);
        LiaProofCheckResult lia_chk;
        SolveOutcome simp = solve_linear_bv_simplex_certified(ctx, bad, &lia_chk);
        CHECK(simp.status != SolveOutcome::Unsat);
    }

    // 3. Non-linear BV equivalence (bit-adder identity): (x ^ y) + 2*(x & y) == x + y (8-bit)
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 8);
        BVNodeId y = ctx.make_var("y", 8);
        BVNodeId lhs = ctx.make_binary(
            BVOp::Add,
            ctx.make_binary(BVOp::Xor, x, y, 8),
            ctx.make_binary(BVOp::Shl, ctx.make_binary(BVOp::And, x, y, 8), ctx.make_const(1, 8), 8),
            8);
        BVNodeId rhs = ctx.make_binary(BVOp::Add, x, y, 8);
        BVNodeId bad = ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::Eq, lhs, rhs, 1), 1);
        CertifiedSolveOutcome r = solve_nonzero_certified(ctx, bad, opts);
        CHECK_EQ(r.status, SolveOutcome::Unsat);
        CHECK(r.cert_kind == ProofCertificateKind::LratSatProof);
        CHECK(r.independently_verified);
        CHECK(r.proof_steps_checked > 0u);
        CHECK(verify_lrat_proof(r.sat_proof).valid);
        CHECK(verify_rup_proof(r.sat_proof).valid);
    }

    // 4. Signed division overflow property: sdiv(INT8_MIN, -1) == INT8_MIN
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 8);
        BVNodeId y = ctx.make_var("y", 8);
        BVNodeId min8 = ctx.make_const(0x80, 8);
        BVNodeId neg1 = ctx.make_const(0xFF, 8);
        BVNodeId pre = ctx.make_binary(
            BVOp::And,
            ctx.make_binary(BVOp::Eq, x, min8, 1),
            ctx.make_binary(BVOp::Eq, y, neg1, 1), 1);
        BVNodeId q = ctx.make_binary(BVOp::SDiv, x, y, 8);
        BVNodeId bad = ctx.make_binary(
            BVOp::And, pre, ctx.make_binary(BVOp::Ne, q, min8, 1), 1);
        CertifiedSolveOutcome r = solve_nonzero_certified(ctx, bad, opts);
        CHECK_EQ(r.status, SolveOutcome::Unsat);
        CHECK(r.cert_kind == ProofCertificateKind::LratSatProof);
        CHECK(r.independently_verified);
        CHECK(verify_lrat_proof(r.sat_proof).valid);
    }

    // 5. Theory of Arrays (McCarthy read-over-write): i == j => select(store(A, i, v), j) == v
    {
        BVContext ctx;
        BVNodeId arr = ctx.make_array_var("A", 8, 8);
        BVNodeId i = ctx.make_var("i", 8);
        BVNodeId j = ctx.make_var("j", 8);
        BVNodeId v = ctx.make_var("v", 8);
        BVNodeId st = ctx.make_store(arr, i, v);
        BVNodeId sel = ctx.make_select(st, j);
        BVNodeId bad = ctx.make_binary(
            BVOp::And,
            ctx.make_binary(BVOp::Eq, i, j, 1),
            ctx.make_binary(BVOp::Ne, sel, v, 1), 1);
        CertifiedSolveOutcome r = solve_nonzero_certified(ctx, bad, opts);
        CHECK_EQ(r.status, SolveOutcome::Unsat);
        CHECK(r.independently_verified);
        CHECK(r.used_theory_lowering);
        CHECK(r.cert_kind == ProofCertificateKind::LratSatProof ||
              r.cert_kind == ProofCertificateKind::SimplexFarkasProof);
    }

    // 6. IEEE-754 f32 bit-exact double negation: fneg(fneg(x)) == x (for all bit patterns incl. NaN, -0.0)
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 32, /*is_float=*/true);
        BVNodeId nn = ctx.make_unary(BVOp::FNeg, ctx.make_unary(BVOp::FNeg, x, 32), 32);
        BVNodeId bad = ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::Eq, nn, x, 1), 1);
        CertifiedSolveOutcome r = solve_nonzero_certified(ctx, bad, opts);
        CHECK_EQ(r.status, SolveOutcome::Unsat);
        CHECK(r.independently_verified);
        if (r.cert_kind == ProofCertificateKind::LratSatProof) {
            CHECK(verify_lrat_proof(r.sat_proof).valid);
        }
    }

    // 7. SAT case must return concretely verified model
    {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", 8);
        BVNodeId y = ctx.make_var("y", 8);
        BVNodeId bad = ctx.make_binary(
            BVOp::Eq, ctx.make_binary(BVOp::Mul, x, y, 8), ctx.make_const(77, 8), 1);
        CertifiedSolveOutcome r = solve_nonzero_certified(ctx, bad, opts);
        CHECK_EQ(r.status, SolveOutcome::Sat);
        CHECK(r.cert_kind == ProofCertificateKind::SatModelVerified);
        CHECK(r.independently_verified);
        CHECK(ctx.eval_concrete(bad, r.model) != 0);
    }
}

TEST_CASE("Formal Core - Proof-Carrying GPU Receipt Bundle (Schema v2)") {
    // Produce a real LRAT proof from a non-linear 2D GPU tile bounds query:
    // tid < 16 && bid < 16 && (tid * bid) >= 226 => UNSAT (max 15*15 = 225)
    BVContext ctx;
    BVNodeId tid = ctx.make_var("tid", 16);
    BVNodeId bid = ctx.make_var("bid", 16);
    BVNodeId prod = ctx.make_binary(BVOp::Mul, tid, bid, 16);
    BVNodeId in_wg = ctx.make_binary(
        BVOp::And,
        ctx.make_binary(BVOp::Ult, tid, ctx.make_const(16, 16), 1),
        ctx.make_binary(BVOp::Ult, bid, ctx.make_const(16, 16), 1), 1);
    BVNodeId oob = ctx.make_binary(BVOp::Uge, prod, ctx.make_const(226, 16), 1);
    BVNodeId bad = ctx.make_binary(BVOp::And, in_wg, oob, 1);

    CertifiedSolveOptions opts;
    opts.require_checked_proof = true;
    opts.retain_sat_proof = true;
    CertifiedSolveOutcome cso = solve_nonzero_certified(ctx, bad, opts);
    REQUIRE(cso.status == SolveOutcome::Unsat);
    REQUIRE(cso.cert_kind == ProofCertificateKind::LratSatProof);
    REQUIRE(cso.independently_verified);
    REQUIRE(!cso.sat_proof.steps.empty());

    const std::vector<uint32_t> spv_words = {0x07230203u, 0x00010500u, 0u, 8u, 0u};
    GpuKernelContract contract;
    contract.local_size_x = 256;
    contract.buffers.push_back(GpuBufferSpec{0, 1024, -1, 4, 16});

    GpuMemorySafetyResult mem;
    mem.status = EquivStatus::ProvenEquivalent;
    mem.global_accesses_proven = 1;
    BarrierUniformityResult bar;
    bar.status = EquivStatus::ProvenEquivalent;
    bar.barriers_proven = 0;

    GpuProofBundle bundle = issue_gpu_proof_bundle(
        spv_words, contract, mem, bar, {cso.sat_proof}, HardeningTier::PureSmtZeroOverhead, 0);
    CHECK_EQ(bundle.receipt.schema_version, 2u);
    CHECK(bundle.receipt.has_proof_bundle());

    std::string err;
    CHECK(verify_gpu_proof_bundle(bundle, spv_words, contract, &err, true));

    // Serialize/deserialize schema v2 receipt roundtrip
    std::vector<uint8_t> bytes = serialize_gpu_proof_receipt(bundle.receipt);
    CHECK_EQ(bytes.size(), 95u);
    GpuProofReceipt decoded;
    CHECK(deserialize_gpu_proof_receipt(bytes, decoded));
    CHECK_EQ(decoded.schema_version, 2u);
    CHECK_EQ(decoded.proof_bundle_hash_lo, bundle.receipt.proof_bundle_hash_lo);
    CHECK_EQ(decoded.proof_bundle_hash_hi, bundle.receipt.proof_bundle_hash_hi);
    CHECK_EQ(decoded.proof_count, 1u);
    CHECK_EQ(decoded.checked_proof_steps, bundle.receipt.checked_proof_steps);

    // Tamper with LRAT proof even after re-hashing -> verify_gpu_proof_bundle must reject!
    GpuProofBundle forged = bundle;
    forged.sat_proofs[0].steps.back().hints.clear();
    const auto [flo, fhi] = hash_gpu_proof_bundle(forged.sat_proofs);
    forged.receipt.proof_bundle_hash_lo = flo;
    forged.receipt.proof_bundle_hash_hi = fhi;
    CHECK(!verify_gpu_proof_bundle(forged, spv_words, contract, &err, true));

    // Tamper with digest -> rejected
    GpuProofBundle bad_hash = bundle;
    bad_hash.receipt.proof_bundle_hash_lo ^= 1ULL;
    CHECK(!verify_gpu_proof_bundle(bad_hash, spv_words, contract, &err, true));

    // Schema v2 receipt with zero proof_count must be rejected by verify_gpu_proof_receipt
    GpuProofReceipt empty_v2 = bundle.receipt;
    empty_v2.proof_count = 0;
    CHECK(!verify_gpu_proof_receipt(empty_v2, spv_words, contract, &err, false));
}

TEST_CASE("Formal Core - Executable MIR Cross-Semantics Conformance and Live LRAT Proofs") {
    const bool prev_verify = verify_sat_proofs_enabled();
    set_verify_sat_proofs(true);
    const uint64_t before_count = sat_proofs_verified_count();

    // 1. Cross-check Reference MIR Interpreter vs. BVContext::eval_concrete across key ops
    auto check_i32_binop = [](Opcode op, BVOp bvop, const std::vector<std::pair<int32_t, int32_t>>& cases) {
        Module mod("conf");
        Builder b(mod);
        Function* fn = mod.create_function("f", Type::i32(), {Type::i32(), Type::i32()});
        b.set_function(fn);
        BasicBlock* entry = b.append_block("entry");
        Value* a = b.add_block_param(entry, Type::i32());
        Value* c = b.add_block_param(entry, Type::i32());
        b.position_at_end(entry);
        Value* r = nullptr;
        switch (op) {
            case Opcode::add:  r = b.build_add(a, c); break;
            case Opcode::sub:  r = b.build_sub(a, c); break;
            case Opcode::mul:  r = b.build_mul(a, c); break;
            case Opcode::sdiv: r = b.build_sdiv(a, c); break;
            case Opcode::smod: r = b.build_smod(a, c); break;
            case Opcode::udiv: r = b.build_udiv(a, c); break;
            case Opcode::umod: r = b.build_umod(a, c); break;
            default: break;
        }
        CHECK(r != nullptr);
        b.build_ret(r);
        fn->rebuild_cfg_predecessors();

        Interpreter interp;
        BVContext bv;
        BVNodeId ba = bv.make_var("a", 32);
        BVNodeId bc = bv.make_var("c", 32);
        BVNodeId br = bv.make_binary(bvop, ba, bc, 32);

        for (auto [x, y] : cases) {
            RuntimeValue iv = interp.run(*fn, {RuntimeValue::from_i32(x), RuntimeValue::from_i32(y)});
            uint64_t bv_val = bv.eval_concrete(br, {
                static_cast<uint64_t>(static_cast<uint32_t>(x)),
                static_cast<uint64_t>(static_cast<uint32_t>(y))
            });
            CHECK_EQ(static_cast<uint32_t>(iv.as_i32()), static_cast<uint32_t>(bv_val));
        }
    };

    const std::vector<std::pair<int32_t, int32_t>> arith_cases = {
        {0, 1}, {1, 1}, {-1, -1}, {INT32_MIN, -1}, {INT32_MAX, 1},
        {INT32_MIN, 2}, {INT32_MAX, -3}, {-17, 5}, {17, -5}, {-17, -5},
        {0x12345678, 0x0F0F0F0F}
    };
    check_i32_binop(Opcode::add, BVOp::Add, arith_cases);
    check_i32_binop(Opcode::sub, BVOp::Sub, arith_cases);
    check_i32_binop(Opcode::mul, BVOp::Mul, arith_cases);
    check_i32_binop(Opcode::sdiv, BVOp::SDiv, arith_cases);
    check_i32_binop(Opcode::smod, BVOp::SRem, arith_cases);
    check_i32_binop(Opcode::udiv, BVOp::UDiv, arith_cases);
    check_i32_binop(Opcode::umod, BVOp::URem, arith_cases);

    // 2. Cross-check IEEE-754 f32 arithmetic (including -0.0, Inf, NaN)
    {
        Module mod("conf_fp");
        Builder b(mod);
        Function* fn = mod.create_function("fadd", Type::f32(), {Type::f32(), Type::f32()});
        b.set_function(fn);
        BasicBlock* entry = b.append_block("entry");
        Value* a = b.add_block_param(entry, Type::f32());
        Value* c = b.add_block_param(entry, Type::f32());
        b.position_at_end(entry);
        b.build_ret(b.build_add(a, c));
        fn->rebuild_cfg_predecessors();

        Interpreter interp;
        BVContext bv;
        BVNodeId ba = bv.make_var("a", 32, true);
        BVNodeId bc = bv.make_var("c", 32, true);
        BVNodeId br = bv.make_binary(BVOp::FAdd, ba, bc, 32);

        const std::vector<std::pair<uint32_t, uint32_t>> fp_cases = {
            {f32_to_bits(0.0f), f32_to_bits(-0.0f)},
            {f32_to_bits(-0.0f), f32_to_bits(-0.0f)},
            {f32_to_bits(1.5f), f32_to_bits(-2.25f)},
            {f32_to_bits(std::numeric_limits<float>::infinity()), f32_to_bits(1.0f)},
            {f32_to_bits(std::numeric_limits<float>::infinity()), f32_to_bits(-std::numeric_limits<float>::infinity())},
            {0x7FC01234u, f32_to_bits(1.0f)},
        };
        for (auto [xa, xc] : fp_cases) {
            RuntimeValue iv = interp.run(*fn, {
                RuntimeValue::from_f32(bits_to_f32(xa)),
                RuntimeValue::from_f32(bits_to_f32(xc))
            });
            const uint32_t ibits = f32_to_bits(iv.as_f32());
            const uint32_t bbits = static_cast<uint32_t>(bv.eval_concrete(br, {xa, xc}));
            if (std::isnan(bits_to_f32(ibits))) {
                CHECK(std::isnan(bits_to_f32(bbits)));
            } else {
                CHECK_EQ(ibits, bbits);
            }
        }
    }

    // 3. Real MIR equivalence proof with live LRAT verification enabled:
    //    For non-negative i32 x: sdiv(x, 4) == ashr(x, 2) (exercises bit-blasted CDCL + LRAT)
    {
        Module m1("m1"), m2("m2");
        Builder b1(m1), b2(m2);
        Function* f1 = m1.create_function("f", Type::i32(), {Type::i32()});
        b1.set_function(f1);
        BasicBlock* e1 = b1.append_block("entry");
        Value* x1 = b1.add_block_param(e1, Type::i32());
        b1.position_at_end(e1);
        b1.build_guard(b1.build_sge(x1, b1.build_iconst_i32(0)), "deopt");
        b1.build_ret(b1.build_sdiv(x1, b1.build_iconst_i32(4)));
        f1->rebuild_cfg_predecessors();

        Function* f2 = m2.create_function("f", Type::i32(), {Type::i32()});
        b2.set_function(f2);
        BasicBlock* e2 = b2.append_block("entry");
        Value* x2 = b2.add_block_param(e2, Type::i32());
        b2.position_at_end(e2);
        b2.build_guard(b2.build_sge(x2, b2.build_iconst_i32(0)), "deopt");
        b2.build_ret(b2.build_ashr(x2, b2.build_iconst_i32(2)));
        f2->rebuild_cfg_predecessors();

        EquivResult eq = verify_mir_equivalence(*f1, *f2);
        CHECK_EQ(eq.status, EquivStatus::ProvenEquivalent);
        CHECK(sat_proofs_verified_count() > before_count);
    }

    set_verify_sat_proofs(prev_verify);
}

#ifdef BRASS_STANDALONE_TEST
BRASS_TEST_MAIN()
#endif
