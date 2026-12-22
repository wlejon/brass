#include "test_framework.hpp"

#include "../../src/verify/bv_bitblast.hpp"

#include <brass/verify/bv_simplex.hpp>
#include <brass/verify/bv_solver.hpp>
#include <brass/verify/bv_theories.hpp>
#include <brass/verify/sat_proof.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace brass::verify;

namespace {

// Direct BitBlaster + CDCLSolver CNF check (zero try_concrete_search bypass):
// verifies BOTH that a satisfiable formula produces a valid CNF model (replayed
// through eval_concrete) and that an unsatisfiable formula yields a valid LRAT proof.
enum class DirectCnfStatus { Sat, UnsatVerified, FailedBlast, FailedProof, InvalidSatModel, Unknown };

DirectCnfStatus solve_direct_cnf(const BVContext& ctx, BVNodeId cond,
                                 uint32_t max_conflicts = 50000,
                                 bool verify_sat_model = true) {
    BitBlaster blaster(ctx);
    blaster.sat.enable_proof_recording();
    blaster.blast_cone(cond);
    if (blaster.has_unsupported_op || blaster.local_unsat ||
        cond >= blaster.bits.size() || blaster.bits[cond].empty()) {
        return DirectCnfStatus::FailedBlast;
    }
    const auto& root_bits = blaster.bits[cond];
    const bool ok = (root_bits.size() == 1)
                        ? blaster.sat.add_clause(root_bits[0])
                        : blaster.sat.add_clause(root_bits);
    if (!ok) {
        SatProof proof = blaster.sat.extract_proof();
        SatProofCheckResult chk = verify_lrat_proof(proof);
        return chk.valid ? DirectCnfStatus::UnsatVerified : DirectCnfStatus::FailedProof;
    }
    SolveOutcome::Status st = blaster.sat.solve(max_conflicts);
    if (st == SolveOutcome::Sat) {
        if (verify_sat_model) {
            std::vector<uint64_t> model = blaster.extract_model();
            if (ctx.eval_concrete(cond, model) == 0) {
                return DirectCnfStatus::InvalidSatModel;
            }
        }
        return DirectCnfStatus::Sat;
    }
    if (st == SolveOutcome::Unsat) {
        SatProof proof = blaster.sat.extract_proof();
        SatProofCheckResult chk = verify_lrat_proof(proof);
        return chk.valid ? DirectCnfStatus::UnsatVerified : DirectCnfStatus::FailedProof;
    }
    return DirectCnfStatus::Unknown;
}

// Helper: assert `cond` is UNSAT via solve_nonzero_certified (LRAT-only, verified).
void require_lrat_unsat(const BVContext& ctx, BVNodeId cond) {
    CertifiedSolveOptions opts;
    opts.require_checked_proof = true;
    opts.prefer_lrat_only = true;
    opts.retain_sat_proof = true;
    opts.max_sat_conflicts = 100000;
    CertifiedSolveOutcome out = solve_nonzero_certified(ctx, cond, opts);
    CHECK(out.status == SolveOutcome::Unsat);
    CHECK(out.independently_verified);
    CHECK(out.cert_kind == ProofCertificateKind::LratSatProof);
    CHECK(verify_lrat_proof(out.sat_proof).valid);
}

// Independent textbook IEEE-754 bit-level reference for f32 / f64 ops supported
// by bv_blast_fp.cpp (no calls into BVContext::eval_concrete).
struct FpTraits {
    uint32_t w;
    uint32_t mb;
    uint64_t exp_mask;
    uint64_t mant_mask;
    uint64_t sign_bit;
    uint64_t qbit;
};

constexpr FpTraits kF32{32, 23, 0xFFULL, (1ULL << 23) - 1ULL, 1ULL << 31, 1ULL << 22};
constexpr FpTraits kF64{64, 52, 0x7FFULL, (1ULL << 52) - 1ULL, 1ULL << 63, 1ULL << 51};

bool ref_fp_is_nan(uint64_t b, const FpTraits& t) noexcept {
    return (((b >> t.mb) & t.exp_mask) == t.exp_mask) && ((b & t.mant_mask) != 0);
}

bool ref_fp_is_zero(uint64_t b, const FpTraits& t) noexcept {
    return (b & ~t.sign_bit) == 0;
}

bool ref_fp_lt(uint64_t a, uint64_t b, const FpTraits& t) noexcept {
    if (ref_fp_is_nan(a, t) || ref_fp_is_nan(b, t)) return false;
    if (ref_fp_is_zero(a, t) && ref_fp_is_zero(b, t)) return false;
    const bool sa = (a & t.sign_bit) != 0;
    const bool sb = (b & t.sign_bit) != 0;
    if (sa != sb) return sa;
    const uint64_t ma = a & ~t.sign_bit;
    const uint64_t mb = b & ~t.sign_bit;
    return sa ? (ma > mb) : (ma < mb);
}

bool ref_fp_eq(uint64_t a, uint64_t b, const FpTraits& t) noexcept {
    if (ref_fp_is_nan(a, t) || ref_fp_is_nan(b, t)) return false;
    if (ref_fp_is_zero(a, t) && ref_fp_is_zero(b, t)) return true;
    return a == b;
}

uint64_t ref_fp_min_max(uint64_t a, uint64_t b, const FpTraits& t, bool is_max) noexcept {
    const bool na = ref_fp_is_nan(a, t);
    const bool nb = ref_fp_is_nan(b, t);
    if (na && nb) return a | t.qbit;
    if (na) return b;
    if (nb) return a;
    if (ref_fp_is_zero(a, t) && ref_fp_is_zero(b, t)) {
        return is_max ? (a & b) : (a | b);
    }
    const bool pick_a = is_max ? ref_fp_lt(b, a, t) : ref_fp_lt(a, b, t);
    return pick_a ? a : b;
}

uint64_t ref_fp_scale_two(uint64_t x, const FpTraits& t) noexcept {
    const uint64_t sign = x & t.sign_bit;
    const uint64_t exp = (x >> t.mb) & t.exp_mask;
    const uint64_t mant = x & t.mant_mask;
    if (exp == t.exp_mask) {
        return (mant != 0) ? (x | t.qbit) : x;
    }
    if (exp == t.exp_mask - 1) {
        return sign | (t.exp_mask << t.mb);
    }
    if (exp == 0) {
        return sign | ((mant << 1) & ~t.sign_bit);
    }
    return sign | ((exp + 1) << t.mb) | mant;
}

uint64_t ref_fp_ext32_to_64(uint32_t x) noexcept {
    const uint64_t sign = static_cast<uint64_t>(x >> 31) << 63;
    const uint32_t exp = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) {
        uint64_t m64 = static_cast<uint64_t>(mant) << 29;
        if (mant != 0) m64 |= (1ULL << 51);
        return sign | (0x7FFULL << 52) | m64;
    }
    if (exp == 0u) {
        if (mant == 0u) return sign;
        int msb = 22;
        while (msb > 0 && ((mant >> msb) & 1u) == 0u) --msb;
        const uint64_t exp64 = 874ULL + static_cast<uint64_t>(msb);
        const uint64_t frac = static_cast<uint64_t>(mant & ((1u << msb) - 1u)) << (52 - msb);
        return sign | (exp64 << 52) | frac;
    }
    const uint64_t exp64 = static_cast<uint64_t>(exp) + 896ULL;
    const uint64_t frac = static_cast<uint64_t>(mant) << 29;
    return sign | (exp64 << 52) | frac;
}

uint64_t ref_fp_quiet(uint64_t x, const FpTraits& t) noexcept {
    return ref_fp_is_nan(x, t) ? (x | t.qbit) : x;
}

uint64_t ref_fp_add_pos_zero(uint64_t x, const FpTraits& t) noexcept {
    uint64_t q = ref_fp_quiet(x, t);
    return ref_fp_is_zero(q, t) ? 0ULL : q;
}

uint64_t ref_fp_sub_from_pos_zero(uint64_t x, const FpTraits& t) noexcept {
    if (ref_fp_is_nan(x, t)) return x | t.qbit;
    if (ref_fp_is_zero(x, t)) return 0ULL;
    return x ^ t.sign_bit;
}

uint64_t ref_fp_sub_from_neg_zero(uint64_t x, const FpTraits& t) noexcept {
    if (ref_fp_is_nan(x, t)) return x | t.qbit;
    return x ^ t.sign_bit;
}

uint64_t ref_fp_mul_neg_one(uint64_t x, const FpTraits& t) noexcept {
    if (ref_fp_is_nan(x, t)) return x | t.qbit;
    return x ^ t.sign_bit;
}

void check_fp_unary_bitblast(BVOp op, uint32_t in_w, uint32_t out_w, uint64_t in_bits, uint64_t expected_bits) {
    BVContext ctx(/*raw_no_rewrite=*/true);
    BVNodeId x = ctx.make_var("x", in_w, true);
    BVNodeId res = ctx.make_unary(op, x, out_w);
    BVNodeId pin_x = ctx.make_binary(BVOp::Eq, x, ctx.make_const(in_bits, in_w), 1);
    BVNodeId eq_exp = ctx.make_binary(BVOp::Eq, res, ctx.make_const(expected_bits, out_w), 1);
    BVNodeId ne_exp = ctx.make_binary(BVOp::Ne, res, ctx.make_const(expected_bits, out_w), 1);

    // 1. Direct BitBlaster CNF completeness: x == in_bits && res == expected MUST be SAT in CNF!
    CHECK(solve_direct_cnf(ctx, ctx.make_binary(BVOp::And, pin_x, eq_exp, 1)) == DirectCnfStatus::Sat);
    // 2. Direct BitBlaster CNF soundness: x == in_bits && res != expected MUST be LRAT UNSAT!
    CHECK(solve_direct_cnf(ctx, ctx.make_binary(BVOp::And, pin_x, ne_exp, 1)) == DirectCnfStatus::UnsatVerified);
    // 3. eval_concrete cross-check!
    CHECK_EQ(ctx.eval_concrete(res, {in_bits}), expected_bits);
}

void check_fp_binary_bitblast(BVOp op, uint32_t w, uint32_t out_w,
                              uint64_t a_bits, uint64_t b_bits, uint64_t expected_bits,
                              bool const_rhs = false, bool const_lhs = false) {
    BVContext ctx(/*raw_no_rewrite=*/true);
    BVNodeId va = const_lhs ? ctx.make_const(a_bits, w) : ctx.make_var("a", w, true);
    BVNodeId vb = const_rhs ? ctx.make_const(b_bits, w) : ctx.make_var("b", w, true);
    BVNodeId res = ctx.make_binary(op, va, vb, out_w);

    BVNodeId pin = ctx.make_const(1, 1);
    std::vector<uint64_t> model;
    if (!const_lhs) {
        pin = ctx.make_binary(BVOp::And, pin, ctx.make_binary(BVOp::Eq, va, ctx.make_const(a_bits, w), 1), 1);
        model.push_back(a_bits);
    }
    if (!const_rhs) {
        pin = ctx.make_binary(BVOp::And, pin, ctx.make_binary(BVOp::Eq, vb, ctx.make_const(b_bits, w), 1), 1);
        model.push_back(b_bits);
    }

    BVNodeId eq_exp = ctx.make_binary(BVOp::Eq, res, ctx.make_const(expected_bits, out_w), 1);
    BVNodeId ne_exp = ctx.make_binary(BVOp::Ne, res, ctx.make_const(expected_bits, out_w), 1);

    CHECK(solve_direct_cnf(ctx, ctx.make_binary(BVOp::And, pin, eq_exp, 1)) == DirectCnfStatus::Sat);
    CHECK(solve_direct_cnf(ctx, ctx.make_binary(BVOp::And, pin, ne_exp, 1)) == DirectCnfStatus::UnsatVerified);
    CHECK_EQ(ctx.eval_concrete(res, model), expected_bits);
}

} // namespace

TEST_CASE("formal_lowering_array_theory_soundness_and_completeness") {
    // 1. McCarthy Read-Over-Write in raw no-rewrite mode (4-bit indices & values)
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId arr = ctx.make_array_var("A", 4, 4);
        BVNodeId i = ctx.make_var("i", 4);
        BVNodeId j = ctx.make_var("j", 4);
        BVNodeId v = ctx.make_var("v", 4);

        BVNodeId stored = ctx.make_store(arr, i, v);
        BVNodeId sel_stored = ctx.make_select(stored, j);
        BVNodeId sel_orig = ctx.make_select(arr, j);
        BVNodeId expected = ctx.make_ite(ctx.make_binary(BVOp::Eq, i, j, 1), v, sel_orig);
        BVNodeId bad = ctx.make_binary(BVOp::Ne, sel_stored, expected, 1);

        CHECK(cone_has_arrays_or_uf(ctx, bad));
        require_lrat_unsat(ctx, bad);

        // Lower directly and verify CNF completeness for concrete assignments:
        BVContext lowered(/*raw_no_rewrite=*/true);
        BVNodeId lroot = 0;
        std::vector<uint32_t> vmap;
        BVNodeId good = ctx.make_binary(BVOp::Eq, sel_stored, expected, 1);
        CHECK(eliminate_arrays_and_uf(ctx, good, lowered, lroot, vmap));
        CHECK(!cone_has_arrays_or_uf(lowered, lroot));
        CHECK(solve_direct_cnf(lowered, lroot) == DirectCnfStatus::Sat);
    }

    // 2. Double-store overwrite: Select(Store(Store(A, i, v1), i, v2), j) == Select(Store(A, i, v2), j)
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId arr = ctx.make_array_var("A", 4, 4);
        BVNodeId i = ctx.make_var("i", 4);
        BVNodeId j = ctx.make_var("j", 4);
        BVNodeId v1 = ctx.make_var("v1", 4);
        BVNodeId v2 = ctx.make_var("v2", 4);

        BVNodeId s1 = ctx.make_store(ctx.make_store(arr, i, v1), i, v2);
        BVNodeId s2 = ctx.make_store(arr, i, v2);
        BVNodeId bad = ctx.make_binary(BVOp::Ne, ctx.make_select(s1, j), ctx.make_select(s2, j), 1);
        require_lrat_unsat(ctx, bad);
    }

    // 3. Commutativity on distinct indices: i != j => Store(Store(A, i, v1), j, v2)[k] == Store(Store(A, j, v2), i, v1)[k]
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId arr = ctx.make_array_var("A", 4, 4);
        BVNodeId i = ctx.make_var("i", 4);
        BVNodeId j = ctx.make_var("j", 4);
        BVNodeId k = ctx.make_var("k", 4);
        BVNodeId v1 = ctx.make_var("v1", 4);
        BVNodeId v2 = ctx.make_var("v2", 4);

        BVNodeId ij = ctx.make_store(ctx.make_store(arr, i, v1), j, v2);
        BVNodeId ji = ctx.make_store(ctx.make_store(arr, j, v2), i, v1);
        BVNodeId ne_ij = ctx.make_binary(BVOp::Ne, i, j, 1);
        BVNodeId ne_val = ctx.make_binary(BVOp::Ne, ctx.make_select(ij, k), ctx.make_select(ji, k), 1);
        require_lrat_unsat(ctx, ctx.make_binary(BVOp::And, ne_ij, ne_val, 1));
    }

    // 4. Array Ite distribution over Store AND two distinct ArrayVars + Store(Ite(c, A, B), i, v)
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId a = ctx.make_array_var("A", 4, 4);
        BVNodeId b = ctx.make_array_var("B", 4, 4);
        BVNodeId c = ctx.make_var("c", 1);
        BVNodeId i = ctx.make_var("i", 4);
        BVNodeId j = ctx.make_var("j", 4);
        BVNodeId v1 = ctx.make_var("v1", 4);
        BVNodeId v2 = ctx.make_var("v2", 4);

        BVNodeId ite_arr = ctx.make_ite(c, ctx.make_store(a, i, v1), ctx.make_store(a, i, v2));
        require_lrat_unsat(ctx, ctx.make_binary(BVOp::Ne, ctx.make_select(ite_arr, i), ctx.make_ite(c, v1, v2), 1));

        // Select(Ite(c, A, B), i) == Ite(c, Select(A, i), Select(B, i))
        BVNodeId ite_ab = ctx.make_ite(c, a, b);
        require_lrat_unsat(ctx, ctx.make_binary(
            BVOp::Ne, ctx.make_select(ite_ab, i),
            ctx.make_ite(c, ctx.make_select(a, i), ctx.make_select(b, i)), 1));

        // Select(Store(Ite(c, A, B), i, v1), j) == Ite(i == j, v1, Ite(c, A[j], B[j]))
        BVNodeId st_ite = ctx.make_store(ite_ab, i, v1);
        BVNodeId exp = ctx.make_ite(
            ctx.make_binary(BVOp::Eq, i, j, 1), v1,
            ctx.make_ite(c, ctx.make_select(a, j), ctx.make_select(b, j)));
        require_lrat_unsat(ctx, ctx.make_binary(BVOp::Ne, ctx.make_select(st_ite, j), exp, 1));

        // Top-level Select congruence closure: Eq(i, j) && Select(A, i) != Select(A, j) -> UNSAT
        require_lrat_unsat(ctx, ctx.make_binary(
            BVOp::And, ctx.make_binary(BVOp::Eq, i, j, 1),
            ctx.make_binary(BVOp::Ne, ctx.make_select(a, i), ctx.make_select(a, j), 1), 1));
    }

    // 4b. Non-1-bit in_root lowering (bv_theories.cpp emits Ne(lowered, 0) && axioms)
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId a = ctx.make_array_var("A", 4, 4);
        BVNodeId i = ctx.make_var("i", 4);
        BVNodeId v = ctx.make_var("v", 4);
        BVNodeId diff = ctx.make_binary(BVOp::Xor, ctx.make_select(ctx.make_store(a, i, v), i), v, 4);
        require_lrat_unsat(ctx, diff);
    }

    // 5. SAT counterexample when i != j: Select(Store(A, i, v), j) != v MUST be SAT!
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId arr = ctx.make_array_var("A", 4, 4);
        BVNodeId i = ctx.make_var("i", 4);
        BVNodeId j = ctx.make_var("j", 4);
        BVNodeId v = ctx.make_var("v", 4);
        BVNodeId cond = ctx.make_binary(BVOp::Ne, ctx.make_select(ctx.make_store(arr, i, v), j), v, 1);

        BVContext lowered(/*raw_no_rewrite=*/true);
        BVNodeId lroot = 0;
        std::vector<uint32_t> vmap;
        CHECK(eliminate_arrays_and_uf(ctx, cond, lowered, lroot, vmap));
        CHECK(solve_direct_cnf(lowered, lroot) == DirectCnfStatus::Sat);

        CertifiedSolveOptions opts;
        opts.require_checked_proof = true;
        opts.prefer_lrat_only = true;
        CertifiedSolveOutcome out = solve_nonzero_certified(ctx, cond, opts);
        CHECK(out.status == SolveOutcome::Sat);
        CHECK(out.used_theory_lowering);
        CHECK(out.constructed_without_rewrites);
        CHECK(out.model.size() == 3);
        CHECK(out.model[0] != out.model[1]);  // i != j
    }

    // 6. Fail-closed on unsupported array Eq/Ne, single-read index width mismatch, and max_ackermann_pairs
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId a = ctx.make_array_var("A", 4, 4);
        BVNodeId b = ctx.make_array_var("B", 4, 4);
        BVContext lowered(/*raw_no_rewrite=*/true);
        BVNodeId lroot = 0;
        std::vector<uint32_t> vmap;
        CHECK(!eliminate_arrays_and_uf(ctx, ctx.make_binary(BVOp::Eq, a, b, 1), lowered, lroot, vmap));
        CHECK(!eliminate_arrays_and_uf(ctx, ctx.make_binary(BVOp::Ne, a, b, 1), lowered, lroot, vmap));
    }
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId a = ctx.make_array_var("A", 4, 4);
        BVNodeId j8 = ctx.make_var("j8", 8);
        // Even a SINGLE Select with mismatched index width (8 != 4) MUST fail closed!
        BVNodeId single = ctx.make_binary(BVOp::Ne, ctx.make_select(a, j8), ctx.make_const(0, 4), 1);
        BVContext lowered(/*raw_no_rewrite=*/true);
        BVNodeId lroot = 0;
        std::vector<uint32_t> vmap;
        CHECK(!eliminate_arrays_and_uf(ctx, single, lowered, lroot, vmap));
    }
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId a = ctx.make_array_var("A", 4, 4);
        BVNodeId i0 = ctx.make_var("i0", 4), i1 = ctx.make_var("i1", 4), i2 = ctx.make_var("i2", 4);
        BVNodeId q = ctx.make_binary(BVOp::Eq,
            ctx.make_binary(BVOp::Add, ctx.make_select(a, i0), ctx.make_select(a, i1), 4),
            ctx.make_select(a, i2), 1);
        BVContext lowered(/*raw_no_rewrite=*/true);
        BVNodeId lroot = 0;
        std::vector<uint32_t> vmap;
        // 3 distinct reads => 3 Ackermann pairs; max_ackermann_pairs = 2 MUST fail closed!
        CHECK(!eliminate_arrays_and_uf(ctx, q, lowered, lroot, vmap, /*max_ackermann_pairs=*/2));
    }
}

TEST_CASE("formal_lowering_euf_congruence_soundness_and_completeness") {
    // 1. Unary, transitive, nested, and multi-arg EUF congruence in raw no-rewrite mode
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId x = ctx.make_var("x", 4);
        BVNodeId y = ctx.make_var("y", 4);
        BVNodeId z = ctx.make_var("z", 4);
        BVNodeId fx = ctx.make_uf("f", {x}, 4);
        BVNodeId fz = ctx.make_uf("f", {z}, 4);
        BVNodeId eq_xy = ctx.make_binary(BVOp::Eq, x, y, 1);
        BVNodeId eq_yz = ctx.make_binary(BVOp::Eq, y, z, 1);
        BVNodeId ne_f = ctx.make_binary(BVOp::Ne, fx, fz, 1);
        BVNodeId bad = ctx.make_binary(BVOp::And, ctx.make_binary(BVOp::And, eq_xy, eq_yz, 1), ne_f, 1);
        require_lrat_unsat(ctx, bad);
    }

    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId x = ctx.make_var("x", 4);
        BVNodeId y = ctx.make_var("y", 4);
        BVNodeId z = ctx.make_var("z", 4);
        BVNodeId fx = ctx.make_uf("f", {x}, 4);
        BVNodeId fy = ctx.make_uf("f", {y}, 4);
        BVNodeId fz = ctx.make_uf("f", {z}, 4);
        BVNodeId ffz = ctx.make_uf("f", {fz}, 4);
        // f(x) == y && x == z && f(f(z)) != f(y) -> UNSAT
        BVNodeId h1 = ctx.make_binary(BVOp::Eq, fx, y, 1);
        BVNodeId h2 = ctx.make_binary(BVOp::Eq, x, z, 1);
        BVNodeId bad = ctx.make_binary(
            BVOp::And, ctx.make_binary(BVOp::And, h1, h2, 1),
            ctx.make_binary(BVOp::Ne, ffz, fy, 1), 1);
        require_lrat_unsat(ctx, bad);
    }

    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId a = ctx.make_var("a", 4);
        BVNodeId b = ctx.make_var("b", 4);
        BVNodeId c = ctx.make_var("c", 4);
        BVNodeId d = ctx.make_var("d", 4);
        BVNodeId gab = ctx.make_uf("g", {a, b}, 4);
        BVNodeId gcd = ctx.make_uf("g", {c, d}, 4);
        BVNodeId eq_ac = ctx.make_binary(BVOp::Eq, a, c, 1);
        BVNodeId eq_bd = ctx.make_binary(BVOp::Eq, b, d, 1);
        BVNodeId bad = ctx.make_binary(
            BVOp::And, ctx.make_binary(BVOp::And, eq_ac, eq_bd, 1),
            ctx.make_binary(BVOp::Ne, gab, gcd, 1), 1);
        require_lrat_unsat(ctx, bad);

        // SAT when a == c && b != d && g(a, b) != g(c, d): direct CNF SAT completeness!
        BVNodeId sat_q = ctx.make_binary(
            BVOp::And, ctx.make_binary(BVOp::And, eq_ac, ctx.make_binary(BVOp::Ne, b, d, 1), 1),
            ctx.make_binary(BVOp::Ne, gab, gcd, 1), 1);
        BVContext lowered(/*raw_no_rewrite=*/true);
        BVNodeId lroot = 0;
        std::vector<uint32_t> vmap;
        CHECK(eliminate_arrays_and_uf(ctx, sat_q, lowered, lroot, vmap));
        CHECK(solve_direct_cnf(lowered, lroot) == DirectCnfStatus::Sat);
    }

    // 2. Mismatched UF argument widths must fail closed!
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId x4 = ctx.make_var("x4", 4);
        BVNodeId y8 = ctx.make_var("y8", 8);
        BVNodeId f1 = ctx.make_uf("h", {x4}, 4);
        BVNodeId f2 = ctx.make_uf("h", {y8}, 4);
        BVNodeId cond = ctx.make_binary(BVOp::Ne, f1, f2, 1);
        BVContext lowered(/*raw_no_rewrite=*/true);
        BVNodeId lroot = 0;
        std::vector<uint32_t> vmap;
        CHECK(!eliminate_arrays_and_uf(ctx, cond, lowered, lroot, vmap));
    }
}

TEST_CASE("formal_lowering_bv_to_lia_simplex_differential_and_zext_regression") {
    // 1. REAL 0-bit ZExt node regression (constructed via make_unary so make_zext's
    //    ext_bits==0 shortcut does not erase the ZExt node!):
    //    `Slt(ZExt(x4, 4), 0)` is SAT at x4 = 8; Simplex MUST NOT prove Unsat!
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId x = ctx.make_var("x", 4);
        BVNodeId zx = ctx.make_unary(BVOp::ZExt, x, 4);
        CHECK(ctx.nodes()[zx].op == BVOp::ZExt);
        CHECK_EQ(ctx.width(zx), 4u);
        BVNodeId cond = ctx.make_binary(BVOp::Slt, zx, ctx.make_const(0, 4), 1);

        LiaProofCheckResult chk;
        std::pair<uint64_t, uint64_t> h{0, 0};
        SolveOutcome simp = solve_linear_bv_simplex_certified(ctx, cond, &chk, &h);
        CHECK(simp.status != SolveOutcome::Unsat);

        CertifiedSolveOptions opts;
        opts.require_checked_proof = true;
        CertifiedSolveOutcome out = solve_nonzero_certified(ctx, cond, opts);
        CHECK(out.status == SolveOutcome::Sat);
        CHECK(out.independently_verified);
        CHECK_EQ(ctx.eval_concrete(cond, out.model), 1ULL);
    }

    // 2. Operand/result width-mismatch regressions (Reviewer VIII CRITICAL #1):
    //    Add/Neg/Mul/Shl with 8-bit operand into 16-bit result zero-pad x8 to [0, 255]
    //    in BitBlaster/eval_concrete, so Simplex MUST NOT treat x8 as signed [-128, 127]!
    {
        auto check_width_mismatch_not_unsat = [](std::function<BVNodeId(BVContext&, BVNodeId)> mk) {
            BVContext ctx(/*raw_no_rewrite=*/true);
            BVNodeId x8 = ctx.make_var("x8", 8);
            BVNodeId cond = mk(ctx, x8);
            LiaProofCheckResult chk;
            CHECK(solve_linear_bv_simplex_certified(ctx, cond, &chk).status != SolveOutcome::Unsat);
            CertifiedSolveOptions opts;
            opts.require_checked_proof = true;
            CertifiedSolveOutcome out = solve_nonzero_certified(ctx, cond, opts);
            CHECK(out.status == SolveOutcome::Sat);
            CHECK_EQ(ctx.eval_concrete(cond, out.model), 1ULL);
        };
        check_width_mismatch_not_unsat([](BVContext& c, BVNodeId x8) {
            return c.make_binary(BVOp::Eq, c.make_binary(BVOp::Add, x8, c.make_const(0, 8), 16), c.make_const(200, 16), 1);
        });
        check_width_mismatch_not_unsat([](BVContext& c, BVNodeId x8) {
            return c.make_binary(BVOp::Eq, c.make_unary(BVOp::Neg, x8, 16), c.make_const(static_cast<uint64_t>(-200) & 0xFFFFu, 16), 1);
        });
        check_width_mismatch_not_unsat([](BVContext& c, BVNodeId x8) {
            return c.make_binary(BVOp::Eq, c.make_binary(BVOp::Mul, x8, c.make_const(1, 8), 16), c.make_const(200, 16), 1);
        });
        check_width_mismatch_not_unsat([](BVContext& c, BVNodeId x8) {
            return c.make_binary(BVOp::Eq, c.make_binary(BVOp::Shl, x8, c.make_const(1, 8), 16), c.make_const(400, 16), 1);
        });
    }

    // 3. Genuine Branch-and-Bound split proof (unit-GCD rows with fractional LP optimum
    //    x = y = 0.5: x + y <= 1 && x + y >= 1 && x - y <= 0 && x - y >= 0 -> branches_checked > 0!)
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId x = ctx.make_var("x", 5), y = ctx.make_var("y", 5);
        BVNodeId sx = ctx.make_sext(x, 3), sy = ctx.make_sext(y, 3);  // 8-bit, no overflow
        BVNodeId sum = ctx.make_binary(BVOp::Add, sx, sy, 8);
        BVNodeId diff = ctx.make_binary(BVOp::Sub, sx, sy, 8);
        BVNodeId c1 = ctx.make_binary(BVOp::Sle, sum, ctx.make_const(1, 8), 1);
        BVNodeId c2 = ctx.make_binary(BVOp::Sge, sum, ctx.make_const(1, 8), 1);
        BVNodeId c3 = ctx.make_binary(BVOp::Sle, diff, ctx.make_const(0, 8), 1);
        BVNodeId c4 = ctx.make_binary(BVOp::Sge, diff, ctx.make_const(0, 8), 1);
        BVNodeId q = ctx.make_binary(BVOp::And,
            ctx.make_binary(BVOp::And, c1, c2, 1), ctx.make_binary(BVOp::And, c3, c4, 1), 1);

        LiaProofCheckResult chk;
        std::pair<uint64_t, uint64_t> hash{0, 0};
        SolveOutcome simp = solve_linear_bv_simplex_certified(ctx, q, &chk, &hash);
        CHECK(simp.status == SolveOutcome::Unsat);
        CHECK(chk.valid);
        CHECK(chk.branches_checked > 0);
        CHECK(hash.first != 0 || hash.second != 0);
        require_lrat_unsat(ctx, q);
    }

    // 4. Width boundaries (1-bit, 5-bit non-power-of-two, 61/62/63/64-bit), SExt(ZExt), & negated cmps
    {
        // 1-bit signed var x in [-1, 0]: Slt(x, -1) is UNSAT; Slt(x, 0) is SAT at x = 1.
        BVContext ctx1(/*raw_no_rewrite=*/true);
        BVNodeId b1 = ctx1.make_var("b1", 1);
        BVNodeId s1 = ctx1.make_sext(b1, 3);
        LiaProofCheckResult chk1;
        CHECK(solve_linear_bv_simplex_certified(ctx1, ctx1.make_binary(BVOp::Slt, s1, ctx1.make_const(static_cast<uint64_t>(-1) & 0xFu, 4), 1), &chk1).status == SolveOutcome::Unsat);
        CHECK(chk1.valid);

        // 5-bit SExt(ZExt(x5, 1)) -> 6-bit -> 8-bit: range [0, 31], negated cmps Not(Slt/Sle/Sgt/Sge/Ne)
        BVContext ctx5(/*raw_no_rewrite=*/true);
        BVNodeId x5 = ctx5.make_var("x5", 5);
        BVNodeId sz = ctx5.make_sext(ctx5.make_zext(x5, 1), 2);  // 5 -> 6 -> 8
        BVNodeId n_sle = ctx5.make_unary(BVOp::Not, ctx5.make_binary(BVOp::Sle, sz, ctx5.make_const(31, 8), 1), 1);
        LiaProofCheckResult chk5;
        CHECK(solve_linear_bv_simplex_certified(ctx5, n_sle, &chk5).status == SolveOutcome::Unsat);
        CHECK(chk5.valid);
        BVNodeId n_sge = ctx5.make_unary(BVOp::Not, ctx5.make_binary(BVOp::Sge, sz, ctx5.make_const(0, 8), 1), 1);
        CHECK(solve_linear_bv_simplex_certified(ctx5, n_sge, &chk5).status == SolveOutcome::Unsat);
        CHECK(chk5.valid);
        BVNodeId n_ne = ctx5.make_unary(BVOp::Not, ctx5.make_binary(BVOp::Ne, sz, ctx5.make_const(32, 8), 1), 1);
        CHECK(solve_linear_bv_simplex_certified(ctx5, n_ne, &chk5).status == SolveOutcome::Unsat);
        CHECK(chk5.valid);

        // 61-bit ZExt into 62-bit (valid); 63/64-bit direct Var (must safely bail to Unknown!)
        BVContext ctx64(/*raw_no_rewrite=*/true);
        BVNodeId u61 = ctx64.make_var("u61", 61);
        BVNodeId z62 = ctx64.make_zext(u61, 1);
        LiaProofCheckResult chk62;
        CHECK(solve_linear_bv_simplex_certified(ctx64, ctx64.make_binary(BVOp::Slt, z62, ctx64.make_const(0, 62), 1), &chk62).status == SolveOutcome::Unsat);
        CHECK(chk62.valid);

        BVNodeId v63 = ctx64.make_var("v63", 63);
        CHECK(solve_linear_bv_simplex_certified(ctx64, ctx64.make_binary(BVOp::Slt, v63, ctx64.make_const(0, 63), 1)).status == SolveOutcome::Unknown);
        BVNodeId v64 = ctx64.make_var("v64", 64);
        CHECK(solve_linear_bv_simplex_certified(ctx64, ctx64.make_binary(BVOp::Slt, v64, ctx64.make_const(0, 64), 1)).status == SolveOutcome::Unknown);
    }

    // 3. Exhaustive 4-bit differential conformance across widened linear systems,
    //    B&B parity contradictions, and modular wraparound traps!
    struct CaseSpec {
        const char* name;
        bool expect_simplex_unsat;
        bool expect_truth_sat;
        std::function<BVNodeId(BVContext&, BVNodeId, BVNodeId)> build;
    };

    const std::vector<CaseSpec> cases = {
        // Widened no-overflow Farkas UNSAT: sext8(x4) + sext8(y4) > 14 (max is 7 + 7 = 14)
        {"sext_sum_over_max", true, false, [](BVContext& c, BVNodeId x, BVNodeId y) {
            BVNodeId sx = c.make_sext(x, 4), sy = c.make_sext(y, 4);
            return c.make_binary(BVOp::Sgt, c.make_binary(BVOp::Add, sx, sy, 8), c.make_const(14, 8), 1);
        }},
        // Widened unsigned ZExt Farkas UNSAT: zext8(x4) + zext8(y4) > 30 (max is 15 + 15 = 30)
        {"zext_sum_over_max", true, false, [](BVContext& c, BVNodeId x, BVNodeId y) {
            BVNodeId zx = c.make_zext(x, 4), zy = c.make_zext(y, 4);
            return c.make_binary(BVOp::Sgt, c.make_binary(BVOp::Add, zx, zy, 8), c.make_const(30, 8), 1);
        }},
        // Widened integer B&B UNSAT (parity): 2 * sext8(x4) == 1
        {"parity_bnb_unsat", true, false, [](BVContext& c, BVNodeId x, BVNodeId) {
            BVNodeId sx = c.make_sext(x, 4);
            BVNodeId two_x = c.make_binary(BVOp::Shl, sx, c.make_const(1, 8), 8);
            return c.make_binary(BVOp::Eq, two_x, c.make_const(1, 8), 1);
        }},
        // Widened Neg + Sub Farkas UNSAT: x - y >= 5 && y - x >= -4
        {"neg_sub_unsat", true, false, [](BVContext& c, BVNodeId x, BVNodeId y) {
            BVNodeId sx = c.make_sext(x, 4), sy = c.make_sext(y, 4);
            BVNodeId c1 = c.make_binary(BVOp::Sge, c.make_binary(BVOp::Sub, sx, sy, 8), c.make_const(5, 8), 1);
            BVNodeId c2 = c.make_binary(BVOp::Sge, c.make_binary(BVOp::Sub, sy, sx, 8), c.make_const(static_cast<uint64_t>(-4) & 0xFFu, 8), 1);
            return c.make_binary(BVOp::And, c1, c2, 1);
        }},
        // Widened Mul by -3 + bounds SAT: -3 * sext8(x4) + sext8(y4) == 11
        {"mul_neg3_sat", false, true, [](BVContext& c, BVNodeId x, BVNodeId y) {
            BVNodeId sx = c.make_sext(x, 4), sy = c.make_sext(y, 4);
            BVNodeId m = c.make_binary(BVOp::Mul, sx, c.make_const(static_cast<uint64_t>(-3) & 0xFFu, 8), 8);
            return c.make_binary(BVOp::Eq, c.make_binary(BVOp::Add, m, sy, 8), c.make_const(11, 8), 1);
        }},
        // Modular wraparound trap 1 (4-bit): x + 1 <s x is SAT at x = 7 (7 + 1 = -8 < 7)!
        // Simplex MUST NOT prove Unsat!
        {"wrap_add1_slt", false, true, [](BVContext& c, BVNodeId x, BVNodeId) {
            return c.make_binary(BVOp::Slt, c.make_binary(BVOp::Add, x, c.make_const(1, 4), 4), x, 1);
        }},
        // Modular wraparound trap 2 (4-bit): Neg(x) == x && x != 0 is SAT at x = -8 (0b1000)!
        {"wrap_neg_min", false, true, [](BVContext& c, BVNodeId x, BVNodeId) {
            BVNodeId eq = c.make_binary(BVOp::Eq, c.make_unary(BVOp::Neg, x, 4), x, 1);
            BVNodeId nz = c.make_unary(BVOp::Not, c.make_binary(BVOp::Eq, x, c.make_const(0, 4), 1), 1);
            return c.make_binary(BVOp::And, eq, nz, 1);
        }},
        // Modular wraparound trap 3 (4-bit): (x << 1) == 0 && x != 0 is SAT at x = -8!
        {"wrap_shl1_zero", false, true, [](BVContext& c, BVNodeId x, BVNodeId) {
            BVNodeId eq = c.make_binary(BVOp::Eq, c.make_binary(BVOp::Shl, x, c.make_const(1, 4), 4), c.make_const(0, 4), 1);
            BVNodeId nz = c.make_unary(BVOp::Not, c.make_binary(BVOp::Eq, x, c.make_const(0, 4), 1), 1);
            return c.make_binary(BVOp::And, eq, nz, 1);
        }},
        // Modular wraparound trap 4 (4-bit): x * 2 <s 0 && x >s 0 is SAT at x = 4 (4 * 2 = -8 < 0)!
        {"wrap_mul2_neg", false, true, [](BVContext& c, BVNodeId x, BVNodeId) {
            BVNodeId m = c.make_binary(BVOp::Mul, x, c.make_const(2, 4), 4);
            BVNodeId c1 = c.make_binary(BVOp::Slt, m, c.make_const(0, 4), 1);
            BVNodeId c2 = c.make_binary(BVOp::Sgt, x, c.make_const(0, 4), 1);
            return c.make_binary(BVOp::And, c1, c2, 1);
        }},
        // Mixed signed + unsigned use of same variable x: Simplex must bail to Unknown (never unsound!)
        {"mixed_sign_x", false, true, [](BVContext& c, BVNodeId x, BVNodeId) {
            BVNodeId c1 = c.make_binary(BVOp::Slt, x, c.make_const(0, 4), 1);
            BVNodeId c2 = c.make_binary(BVOp::Sgt, c.make_zext(x, 4), c.make_const(7, 8), 1);
            return c.make_binary(BVOp::And, c1, c2, 1);
        }},
    };

    for (const auto& cs : cases) {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId x = ctx.make_var("x", 4);
        BVNodeId y = ctx.make_var("y", 4);
        BVNodeId cond = cs.build(ctx, x, y);

        // Exhaustive 4-bit x 4-bit ground truth (256 states)
        bool truth_sat = false;
        for (uint64_t xv = 0; xv < 16 && !truth_sat; ++xv) {
            for (uint64_t yv = 0; yv < 16; ++yv) {
                if (ctx.eval_concrete(cond, {xv, yv}) != 0) {
                    truth_sat = true;
                    break;
                }
            }
        }
        CHECK_EQ(truth_sat, cs.expect_truth_sat);

        LiaProofCheckResult chk;
        std::pair<uint64_t, uint64_t> hash{0, 0};
        SolveOutcome simp = solve_linear_bv_simplex_certified(ctx, cond, &chk, &hash);
        if (cs.expect_simplex_unsat) {
            CHECK(simp.status == SolveOutcome::Unsat);
            CHECK(chk.valid);
            CHECK(hash.first != 0 || hash.second != 0);
            CHECK(!truth_sat);
            // Cross-check with LRAT BitBlaster!
            require_lrat_unsat(ctx, cond);
        } else {
            CHECK(simp.status != SolveOutcome::Unsat);
            if (simp.status == SolveOutcome::Sat) {
                CHECK(truth_sat);
                CHECK_EQ(ctx.eval_concrete(cond, simp.model), 1ULL);
            }
        }

        // Certified solver must ALWAYS agree with exhaustive ground truth!
        CertifiedSolveOptions opts;
        opts.require_checked_proof = true;
        CertifiedSolveOutcome full = solve_nonzero_certified(ctx, cond, opts);
        if (truth_sat) {
            CHECK(full.status == SolveOutcome::Sat);
            CHECK(full.independently_verified);
            CHECK_EQ(ctx.eval_concrete(cond, full.model), 1ULL);
        } else {
            CHECK(full.status == SolveOutcome::Unsat);
            CHECK(full.independently_verified);
        }
    }
}

TEST_CASE("formal_lowering_fp32_bitblast_conformance_all_special_classes") {
    // Representative set covering every IEEE-754 f32 special class:
    // ±0, ±min_subnorm, +max_subnorm, +min_norm, ±1.0, +2.5, ±FLT_MAX, ±Inf,
    // canonical ±qNaN, payloaded qNaN, and ±sNaN.
    static constexpr std::array<uint32_t, 18> kF32Vals = {
        0x00000000u,  // +0.0f
        0x80000000u,  // -0.0f
        0x00000001u,  // +min_subnorm
        0x80000001u,  // -min_subnorm
        0x007FFFFFu,  // +max_subnorm
        0x00800000u,  // +min_norm
        0x3F800000u,  // +1.0f
        0xBF800000u,  // -1.0f
        0x40200000u,  // +2.5f
        0x7F7FFFFFu,  // +FLT_MAX
        0xFF7FFFFFu,  // -FLT_MAX
        0x7F800000u,  // +Inf
        0xFF800000u,  // -Inf
        0x7FC00000u,  // +qNaN
        0xFFC00000u,  // -qNaN
        0x7FC12345u,  // payloaded qNaN
        0x7F800001u,  // +sNaN
        0xFF800001u,  // -sNaN
    };

    // 1. Unary & identity FP ops across all 18 classes (direct BitBlaster CNF SAT + LRAT UNSAT + eval_concrete)
    for (uint32_t x : kF32Vals) {
        check_fp_unary_bitblast(BVOp::FAbs, 32, 32, x, x & 0x7FFFFFFFu);
        check_fp_unary_bitblast(BVOp::FNeg, 32, 32, x, x ^ 0x80000000u);
        check_fp_unary_bitblast(BVOp::FpExt, 32, 64, x, ref_fp_ext32_to_64(x));

        // FAdd(x, x) == scale_two(x)
        {
            BVContext ctx(/*raw_no_rewrite=*/true);
            BVNodeId vx = ctx.make_var("x", 32, true);
            BVNodeId res = ctx.make_binary(BVOp::FAdd, vx, vx, 32);
            const uint64_t exp = ref_fp_scale_two(x, kF32);
            BVNodeId pin = ctx.make_binary(BVOp::Eq, vx, ctx.make_const(x, 32), 1);
            CHECK(solve_direct_cnf(ctx, ctx.make_binary(BVOp::And, pin, ctx.make_binary(BVOp::Eq, res, ctx.make_const(exp, 32), 1), 1)) ==
                  DirectCnfStatus::Sat);
            CHECK(solve_direct_cnf(ctx, ctx.make_binary(BVOp::And, pin, ctx.make_binary(BVOp::Ne, res, ctx.make_const(exp, 32), 1), 1)) ==
                  DirectCnfStatus::UnsatVerified);
            CHECK_EQ(ctx.eval_concrete(res, {x}), exp);
        }

        // Identity ops with constant RHS & LHS: ±0.0, ±1.0, +2.0 (both sides!)
        check_fp_binary_bitblast(BVOp::FAdd, 32, 32, x, 0x00000000u, ref_fp_add_pos_zero(x, kF32), true, false);
        check_fp_binary_bitblast(BVOp::FAdd, 32, 32, 0x00000000u, x, ref_fp_add_pos_zero(x, kF32), false, true);
        check_fp_binary_bitblast(BVOp::FAdd, 32, 32, x, 0x80000000u, ref_fp_quiet(x, kF32), true, false);
        check_fp_binary_bitblast(BVOp::FAdd, 32, 32, 0x80000000u, x, ref_fp_quiet(x, kF32), false, true);
        check_fp_binary_bitblast(BVOp::FSub, 32, 32, x, 0x00000000u, ref_fp_quiet(x, kF32), true, false);
        check_fp_binary_bitblast(BVOp::FSub, 32, 32, x, 0x80000000u, ref_fp_add_pos_zero(x, kF32), true, false);
        check_fp_binary_bitblast(BVOp::FSub, 32, 32, 0x00000000u, x, ref_fp_sub_from_pos_zero(x, kF32), false, true);
        check_fp_binary_bitblast(BVOp::FSub, 32, 32, 0x80000000u, x, ref_fp_sub_from_neg_zero(x, kF32), false, true);
        check_fp_binary_bitblast(BVOp::FMul, 32, 32, x, 0x3F800000u, ref_fp_quiet(x, kF32), true, false);
        check_fp_binary_bitblast(BVOp::FMul, 32, 32, 0x3F800000u, x, ref_fp_quiet(x, kF32), false, true);
        check_fp_binary_bitblast(BVOp::FMul, 32, 32, x, 0xBF800000u, ref_fp_mul_neg_one(x, kF32), true, false);
        check_fp_binary_bitblast(BVOp::FMul, 32, 32, 0xBF800000u, x, ref_fp_mul_neg_one(x, kF32), false, true);
        check_fp_binary_bitblast(BVOp::FMul, 32, 32, x, 0x40000000u, ref_fp_scale_two(x, kF32), true, false);
        check_fp_binary_bitblast(BVOp::FMul, 32, 32, 0x40000000u, x, ref_fp_scale_two(x, kF32), false, true);
    }

    // 2. Binary comparisons (FEq..FGe) and FMin/FMax across all 10x10 core special-class pairs
    static constexpr std::array<uint32_t, 10> kF32Pairs = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
        0x3F800000u, 0xBF800000u, 0x7F800000u, 0xFF800000u,
        0x7FC00000u, 0x7F800001u,
    };
    for (uint32_t a : kF32Pairs) {
        for (uint32_t b : kF32Pairs) {
            const uint64_t eq = ref_fp_eq(a, b, kF32) ? 1ULL : 0ULL;
            const uint64_t lt = ref_fp_lt(a, b, kF32) ? 1ULL : 0ULL;
            const uint64_t gt = ref_fp_lt(b, a, kF32) ? 1ULL : 0ULL;
            check_fp_binary_bitblast(BVOp::FEq, 32, 1, a, b, eq);
            check_fp_binary_bitblast(BVOp::FNe, 32, 1, a, b, 1ULL - eq);
            check_fp_binary_bitblast(BVOp::FLt, 32, 1, a, b, lt);
            check_fp_binary_bitblast(BVOp::FLe, 32, 1, a, b, (lt || eq) ? 1ULL : 0ULL);
            check_fp_binary_bitblast(BVOp::FGt, 32, 1, a, b, gt);
            check_fp_binary_bitblast(BVOp::FGe, 32, 1, a, b, (gt || eq) ? 1ULL : 0ULL);
            check_fp_binary_bitblast(BVOp::FMin, 32, 32, a, b, ref_fp_min_max(a, b, kF32, false));
            check_fp_binary_bitblast(BVOp::FMax, 32, 32, a, b, ref_fp_min_max(a, b, kF32, true));
        }
    }

    // 3. Universal symbolic f32 LRAT proofs across ALL 2^32 / 2^64 bit patterns in BVContext(true)!
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId x = ctx.make_var("x", 32, true);
        BVNodeId y = ctx.make_var("y", 32, true);
        // FAbs(FNeg(x)) == FAbs(x)
        require_lrat_unsat(ctx, ctx.make_binary(BVOp::Ne,
            ctx.make_unary(BVOp::FAbs, ctx.make_unary(BVOp::FNeg, x, 32), 32),
            ctx.make_unary(BVOp::FAbs, x, 32), 1));
        // FNeg(FNeg(x)) == x
        require_lrat_unsat(ctx, ctx.make_binary(BVOp::Ne,
            ctx.make_unary(BVOp::FNeg, ctx.make_unary(BVOp::FNeg, x, 32), 32), x, 1));
        // FAdd(x, x) == FMul(x, 2.0f) bit-for-bit across all 2^32 floats!
        require_lrat_unsat(ctx, ctx.make_binary(BVOp::Ne,
            ctx.make_binary(BVOp::FAdd, x, x, 32),
            ctx.make_binary(BVOp::FMul, x, ctx.make_const(0x40000000u, 32), 32), 1));
        // FLe(x, y) <=> (FLt(x, y) || FEq(x, y)) across all 2^64 float pairs!
        BVNodeId fle = ctx.make_binary(BVOp::FLe, x, y, 1);
        BVNodeId flt_or_feq = ctx.make_binary(BVOp::Or,
            ctx.make_binary(BVOp::FLt, x, y, 1), ctx.make_binary(BVOp::FEq, x, y, 1), 1);
        require_lrat_unsat(ctx, ctx.make_binary(BVOp::Ne, fle, flt_or_feq, 1));
    }
}

TEST_CASE("formal_lowering_fp64_bitblast_conformance_and_unfolded_safety") {
    static constexpr std::array<uint64_t, 16> kF64Vals = {
        0x0000000000000000ULL,  // +0.0
        0x8000000000000000ULL,  // -0.0
        0x0000000000000001ULL,  // +min_subnorm
        0x8000000000000001ULL,  // -min_subnorm
        0x000FFFFFFFFFFFFFULL,  // +max_subnorm
        0x0010000000000000ULL,  // +min_norm
        0x3FF0000000000000ULL,  // +1.0
        0xBFF0000000000000ULL,  // -1.0
        0x7FEFFFFFFFFFFFFFULL,  // +DBL_MAX
        0xFFEFFFFFFFFFFFFFULL,  // -DBL_MAX
        0x7FF0000000000000ULL,  // +Inf
        0xFFF0000000000000ULL,  // -Inf
        0x7FF8000000000000ULL,  // +qNaN
        0xFFF8000012345678ULL,  // -payloaded qNaN
        0x7FF0000000000001ULL,  // +sNaN
        0xFFF0000000000001ULL,  // -sNaN
    };

    for (uint64_t x : kF64Vals) {
        check_fp_unary_bitblast(BVOp::FAbs, 64, 64, x, x & 0x7FFFFFFFFFFFFFFFULL);
        check_fp_unary_bitblast(BVOp::FNeg, 64, 64, x, x ^ 0x8000000000000000ULL);
        // FAdd(x, x) == scale_two(x)
        {
            BVContext ctx(/*raw_no_rewrite=*/true);
            BVNodeId vx = ctx.make_var("x", 64, true);
            BVNodeId res = ctx.make_binary(BVOp::FAdd, vx, vx, 64);
            const uint64_t exp = ref_fp_scale_two(x, kF64);
            BVNodeId pin = ctx.make_binary(BVOp::Eq, vx, ctx.make_const(x, 64), 1);
            CHECK(solve_direct_cnf(ctx, ctx.make_binary(BVOp::And, pin, ctx.make_binary(BVOp::Eq, res, ctx.make_const(exp, 64), 1), 1)) == DirectCnfStatus::Sat);
            CHECK(solve_direct_cnf(ctx, ctx.make_binary(BVOp::And, pin, ctx.make_binary(BVOp::Ne, res, ctx.make_const(exp, 64), 1), 1)) == DirectCnfStatus::UnsatVerified);
            CHECK_EQ(ctx.eval_concrete(res, {x}), exp);
        }
        check_fp_binary_bitblast(BVOp::FAdd, 64, 64, x, 0x0000000000000000ULL, ref_fp_add_pos_zero(x, kF64), true, false);
        check_fp_binary_bitblast(BVOp::FAdd, 64, 64, 0x0000000000000000ULL, x, ref_fp_add_pos_zero(x, kF64), false, true);
        check_fp_binary_bitblast(BVOp::FAdd, 64, 64, x, 0x8000000000000000ULL, ref_fp_quiet(x, kF64), true, false);
        check_fp_binary_bitblast(BVOp::FAdd, 64, 64, 0x8000000000000000ULL, x, ref_fp_quiet(x, kF64), false, true);
        check_fp_binary_bitblast(BVOp::FSub, 64, 64, x, 0x0000000000000000ULL, ref_fp_quiet(x, kF64), true, false);
        check_fp_binary_bitblast(BVOp::FSub, 64, 64, x, 0x8000000000000000ULL, ref_fp_add_pos_zero(x, kF64), true, false);
        check_fp_binary_bitblast(BVOp::FSub, 64, 64, 0x0000000000000000ULL, x, ref_fp_sub_from_pos_zero(x, kF64), false, true);
        check_fp_binary_bitblast(BVOp::FSub, 64, 64, 0x8000000000000000ULL, x, ref_fp_sub_from_neg_zero(x, kF64), false, true);
        check_fp_binary_bitblast(BVOp::FMul, 64, 64, x, 0x3FF0000000000000ULL, ref_fp_quiet(x, kF64), true, false);
        check_fp_binary_bitblast(BVOp::FMul, 64, 64, 0x3FF0000000000000ULL, x, ref_fp_quiet(x, kF64), false, true);
        check_fp_binary_bitblast(BVOp::FMul, 64, 64, x, 0xBFF0000000000000ULL, ref_fp_mul_neg_one(x, kF64), true, false);
        check_fp_binary_bitblast(BVOp::FMul, 64, 64, 0xBFF0000000000000ULL, x, ref_fp_mul_neg_one(x, kF64), false, true);
        check_fp_binary_bitblast(BVOp::FMul, 64, 64, x, 0x4000000000000000ULL, ref_fp_scale_two(x, kF64), true, false);
        check_fp_binary_bitblast(BVOp::FMul, 64, 64, 0x4000000000000000ULL, x, ref_fp_scale_two(x, kF64), false, true);
    }

    static constexpr std::array<uint64_t, 6> kF64Pairs = {
        0x0000000000000000ULL, 0x8000000000000000ULL,
        0x3FF0000000000000ULL, 0xBFF0000000000000ULL,
        0x7FF0000000000000ULL, 0x7FF0000000000001ULL,
    };
    for (uint64_t a : kF64Pairs) {
        for (uint64_t b : kF64Pairs) {
            const uint64_t eq = ref_fp_eq(a, b, kF64) ? 1ULL : 0ULL;
            const uint64_t lt = ref_fp_lt(a, b, kF64) ? 1ULL : 0ULL;
            const uint64_t gt = ref_fp_lt(b, a, kF64) ? 1ULL : 0ULL;
            check_fp_binary_bitblast(BVOp::FEq, 64, 1, a, b, eq);
            check_fp_binary_bitblast(BVOp::FNe, 64, 1, a, b, 1ULL - eq);
            check_fp_binary_bitblast(BVOp::FLt, 64, 1, a, b, lt);
            check_fp_binary_bitblast(BVOp::FLe, 64, 1, a, b, (lt || eq) ? 1ULL : 0ULL);
            check_fp_binary_bitblast(BVOp::FGt, 64, 1, a, b, gt);
            check_fp_binary_bitblast(BVOp::FGe, 64, 1, a, b, (gt || eq) ? 1ULL : 0ULL);
            check_fp_binary_bitblast(BVOp::FMin, 64, 64, a, b, ref_fp_min_max(a, b, kF64, false));
            check_fp_binary_bitblast(BVOp::FMax, 64, 64, a, b, ref_fp_min_max(a, b, kF64, true));
        }
    }

    // Operand-width mismatch on FAbs/FAdd must fail blast cleanly (no OOB read!)
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId x32 = ctx.make_var("x32", 32, true);
        BVNodeId bad_abs = ctx.make_unary(BVOp::FAbs, x32, 64);
        CHECK(solve_direct_cnf(ctx, ctx.make_binary(BVOp::Eq, bad_abs, ctx.make_const(0, 64), 1)) == DirectCnfStatus::FailedBlast);
        BVNodeId bad_add = ctx.make_binary(BVOp::FAdd, x32, ctx.make_const(0, 64), 64);
        CHECK(solve_direct_cnf(ctx, ctx.make_binary(BVOp::Eq, bad_add, ctx.make_const(0, 64), 1)) == DirectCnfStatus::FailedBlast);
    }

    // Universal symbolic f64 LRAT proof: FAdd(x, x) == FMul(x, 2.0) across all 2^64 doubles!
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId x = ctx.make_var("x", 64, true);
        require_lrat_unsat(ctx, ctx.make_binary(BVOp::Ne,
            ctx.make_binary(BVOp::FAdd, x, x, 64),
            ctx.make_binary(BVOp::FMul, x, ctx.make_const(0x4000000000000000ULL, 64), 64), 1));
    }

    // Conservative fail-closed & sound over-approximation check for general unfolded
    // symbolic FP arithmetic (FAdd(x, y), FSub(x, y), FMul(x, y), FDiv(x, y),
    // FSqrt(x), FFma(x, y, z)) in BVContext(true):
    //   1. BitBlaster sets has_unsupported_op = true and abstracts the op as fresh
    //      unconstrained bits (sound over-approximation).
    //   2. A structural contradiction (`expr == 1.0 && expr == 2.0`) is STILL
    //      soundly UNSAT with a valid LRAT proof under the over-approximation!
    //   3. A semantic contradiction (`x == 1.0 && y == 2.0 && expr == 4.0`) has a
    //      spurious CNF model in the over-approximation (`eval_concrete == 0`), so
    //      `solve_nonzero_certified` MUST reject the spurious model and return Unknown
    //      (NEVER returning a false Sat or an unverified Unsat!).
    {
        for (BVOp op : {BVOp::FAdd, BVOp::FSub, BVOp::FMul, BVOp::FDiv}) {
            BVContext ctx(/*raw_no_rewrite=*/true);
            BVNodeId x = ctx.make_var("x", 32, true);
            BVNodeId y = ctx.make_var("y", 32, true);
            BVNodeId expr = ctx.make_binary(op, x, y, 32);

            // Structural contradiction: sound LRAT UNSAT under over-approximation
            BVNodeId struct_q = ctx.make_binary(BVOp::And,
                ctx.make_binary(BVOp::Eq, expr, ctx.make_const(0x3F800000u, 32), 1),
                ctx.make_binary(BVOp::Eq, expr, ctx.make_const(0x40000000u, 32), 1), 1);
            CHECK(solve_direct_cnf(ctx, struct_q) == DirectCnfStatus::FailedBlast);
            require_lrat_unsat(ctx, struct_q);

            // Semantic contradiction (1.0 op 2.0 == 7.0 is false for +, -, *, /):
            // abstraction finds spurious SAT, eval_concrete rejects it -> MUST return Unknown!
            BVNodeId px = ctx.make_binary(BVOp::Eq, x, ctx.make_const(0x3F800000u, 32), 1);
            BVNodeId py = ctx.make_binary(BVOp::Eq, y, ctx.make_const(0x40000000u, 32), 1);
            BVNodeId pe = ctx.make_binary(BVOp::Eq, expr, ctx.make_const(0x40E00000u, 32), 1); // 7.0f
            BVNodeId sem_q = ctx.make_binary(BVOp::And, ctx.make_binary(BVOp::And, px, py, 1), pe, 1);
            CHECK(solve_direct_cnf(ctx, sem_q) == DirectCnfStatus::FailedBlast);
            CertifiedSolveOptions opts;
            opts.require_checked_proof = true;
            opts.prefer_lrat_only = true;
            CHECK(solve_nonzero_certified(ctx, sem_q, opts).status == SolveOutcome::Unknown);
        }
        {
            BVContext ctx(/*raw_no_rewrite=*/true);
            BVNodeId x = ctx.make_var("x", 32, true);
            BVNodeId s = ctx.make_unary(BVOp::FSqrt, x, 32);
            BVNodeId sem_q = ctx.make_binary(BVOp::And,
                ctx.make_binary(BVOp::Eq, x, ctx.make_const(0x40800000u, 32), 1),  // 4.0f
                ctx.make_binary(BVOp::Eq, s, ctx.make_const(0x40E00000u, 32), 1), 1);  // 7.0f
            CHECK(solve_direct_cnf(ctx, sem_q) == DirectCnfStatus::FailedBlast);
            CertifiedSolveOptions opts;
            opts.require_checked_proof = true;
            opts.prefer_lrat_only = true;
            CHECK(solve_nonzero_certified(ctx, sem_q, opts).status == SolveOutcome::Unknown);
        }
        {
            BVContext ctx(/*raw_no_rewrite=*/true);
            BVNodeId x = ctx.make_var("x", 32, true);
            BVNodeId y = ctx.make_var("y", 32, true);
            BVNodeId z = ctx.make_var("z", 32, true);
            BVNodeId f = ctx.make_ternary(BVOp::FFma, x, y, z, 32);
            BVNodeId pxy = ctx.make_binary(BVOp::And,
                ctx.make_binary(BVOp::Eq, x, ctx.make_const(0x3F800000u, 32), 1),
                ctx.make_binary(BVOp::Eq, y, ctx.make_const(0x40000000u, 32), 1), 1);
            BVNodeId pz = ctx.make_binary(BVOp::Eq, z, ctx.make_const(0x3F800000u, 32), 1);
            BVNodeId sem_q = ctx.make_binary(BVOp::And,
                ctx.make_binary(BVOp::And, pxy, pz, 1),
                ctx.make_binary(BVOp::Eq, f, ctx.make_const(0x40E00000u, 32), 1), 1);
            CHECK(solve_direct_cnf(ctx, sem_q) == DirectCnfStatus::FailedBlast);
            CertifiedSolveOptions opts;
            opts.require_checked_proof = true;
            opts.prefer_lrat_only = true;
            CHECK(solve_nonzero_certified(ctx, sem_q, opts).status == SolveOutcome::Unknown);
        }
    }
}

#ifdef BRASS_STANDALONE_TEST
BRASS_TEST_MAIN()
#endif
