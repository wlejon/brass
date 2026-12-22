#include "test_framework.hpp"

#include "../../src/verify/bv_bitblast.hpp"

#include <brass/mir/builder.hpp>
#include <brass/mir/gvn.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/pass_pipeline.hpp>
#include <brass/mir/scalar_opt.hpp>
#include <brass/mir/sccp.hpp>
#include <brass/verify/bv_solver.hpp>
#include <brass/verify/sat_proof.hpp>
#include <brass/verify/smt_equiv.hpp>
#include <brass/verify/verify_sha256.hpp>

#include <bit>
#include <cstdint>
#include <string>
#include <vector>

using namespace brass;
using namespace brass::verify;

namespace {

// Independent textbook reference semantics for small-width bitvectors (no calls
// into BVContext::eval_concrete so we catch bugs in BOTH BitBlaster AND eval_concrete).
uint64_t ref_mask(uint32_t w) noexcept {
    return (w >= 64) ? ~0ULL : ((1ULL << w) - 1ULL);
}

int64_t ref_sext(uint64_t v, uint32_t w) noexcept {
    const uint64_t m = ref_mask(w);
    v &= m;
    if (w > 0 && w < 64 && (v & (1ULL << (w - 1)))) {
        v |= ~m;
    }
    return static_cast<int64_t>(v);
}

uint32_t ref_shift_mask(uint32_t w) noexcept {
    if (w <= 1) return 0;
    uint32_t p = 1;
    while ((p << 1) < w) p <<= 1;
    return (p << 1) - 1u;
}

uint64_t ref_unary(BVOp op, uint64_t a, uint32_t w) noexcept {
    const uint64_t m = ref_mask(w);
    a &= m;
    switch (op) {
        case BVOp::Not:    return (~a) & m;
        case BVOp::Neg:    return (~a + 1ULL) & m;
        case BVOp::Clz: {
            if (a == 0) return w & m;
            uint32_t lz = 0;
            for (int i = static_cast<int>(w) - 1; i >= 0; --i) {
                if ((a >> i) & 1ULL) break;
                ++lz;
            }
            return lz & m;
        }
        case BVOp::Ctz: {
            if (a == 0) return w & m;
            uint32_t tz = 0;
            for (uint32_t i = 0; i < w; ++i) {
                if ((a >> i) & 1ULL) break;
                ++tz;
            }
            return tz & m;
        }
        case BVOp::Popcnt: {
            uint32_t cnt = 0;
            for (uint32_t i = 0; i < w; ++i) cnt += static_cast<uint32_t>((a >> i) & 1ULL);
            return cnt & m;
        }
        default: return 0;
    }
}

uint64_t ref_binary(BVOp op, uint64_t a, uint64_t b, uint32_t w) noexcept {
    const uint64_t m = ref_mask(w);
    a &= m;
    b &= m;
    const int64_t sa = ref_sext(a, w);
    const int64_t sb = ref_sext(b, w);
    const int64_t smin = -(1LL << (w - 1));
    const int64_t smax = (1LL << (w - 1)) - 1LL;
    switch (op) {
        case BVOp::And:  return (a & b) & m;
        case BVOp::Or:   return (a | b) & m;
        case BVOp::Xor:  return (a ^ b) & m;
        case BVOp::Add:  return (a + b) & m;
        case BVOp::Sub:  return (a - b) & m;
        case BVOp::Mul:  return (a * b) & m;
        case BVOp::UDiv: return (b == 0) ? 0ULL : ((a / b) & m);
        case BVOp::URem: return (b == 0) ? 0ULL : ((a % b) & m);
        case BVOp::SDiv: {
            if (b == 0) return 0ULL;
            if (sa == smin && sb == -1) return static_cast<uint64_t>(smin) & m;
            return static_cast<uint64_t>(sa / sb) & m;
        }
        case BVOp::SRem: {
            if (b == 0) return 0ULL;
            if (sa == smin && sb == -1) return 0ULL;
            return static_cast<uint64_t>(sa % sb) & m;
        }
        case BVOp::Shl:  return (a << (b & ref_shift_mask(w))) & m;
        case BVOp::LShr: return (a >> (b & ref_shift_mask(w))) & m;
        case BVOp::AShr: return static_cast<uint64_t>(sa >> (b & ref_shift_mask(w))) & m;
        case BVOp::Eq:   return (a == b) ? 1ULL : 0ULL;
        case BVOp::Ne:   return (a != b) ? 1ULL : 0ULL;
        case BVOp::Ult:  return (a < b) ? 1ULL : 0ULL;
        case BVOp::Ule:  return (a <= b) ? 1ULL : 0ULL;
        case BVOp::Ugt:  return (a > b) ? 1ULL : 0ULL;
        case BVOp::Uge:  return (a >= b) ? 1ULL : 0ULL;
        case BVOp::Slt:  return (sa < sb) ? 1ULL : 0ULL;
        case BVOp::Sle:  return (sa <= sb) ? 1ULL : 0ULL;
        case BVOp::Sgt:  return (sa > sb) ? 1ULL : 0ULL;
        case BVOp::Sge:  return (sa >= sb) ? 1ULL : 0ULL;
        case BVOp::UAddOvf: return (a + b > m) ? 1ULL : 0ULL;
        case BVOp::USubOvf: return (a < b) ? 1ULL : 0ULL;
        case BVOp::UMulOvf: return (a * b > m) ? 1ULL : 0ULL;
        case BVOp::SAddOvf: {
            const int64_t s = sa + sb;
            return (s < smin || s > smax) ? 1ULL : 0ULL;
        }
        case BVOp::SSubOvf: {
            const int64_t d = sa - sb;
            return (d < smin || d > smax) ? 1ULL : 0ULL;
        }
        case BVOp::SMulOvf: {
            const int64_t p = sa * sb;
            return (p < smin || p > smax) ? 1ULL : 0ULL;
        }
        default: return 0;
    }
}

uint32_t op_result_width(BVOp op, uint32_t w) noexcept {
    switch (op) {
        case BVOp::Eq: case BVOp::Ne:
        case BVOp::Ult: case BVOp::Ule: case BVOp::Ugt: case BVOp::Uge:
        case BVOp::Slt: case BVOp::Sle: case BVOp::Sgt: case BVOp::Sge:
        case BVOp::UAddOvf: case BVOp::USubOvf: case BVOp::UMulOvf:
        case BVOp::SAddOvf: case BVOp::SSubOvf: case BVOp::SMulOvf:
            return 1u;
        default:
            return w;
    }
}

// Helper: pin a blasted bitvector node to a concrete value via CDCL assumptions
// (verifies ACTUAL BitBlaster CNF satisfiability with ZERO try_concrete_search bypass!).
void append_pin_assumptions(
    const BitBlaster& bb,
    BVNodeId node,
    uint64_t val,
    uint32_t w,
    std::vector<CDCLSolver::Lit>& out
) {
    const auto& bits = bb.bits[node];
    for (uint32_t i = 0; i < w; ++i) {
        const bool bit = ((val >> i) & 1ULL) != 0;
        CDCLSolver::Lit l = bb.bit_at(bits, i);
        out.push_back(bit ? l : CDCLSolver::neg(l));
    }
}

uint64_t read_blasted_val(const BitBlaster& bb, BVNodeId node, uint32_t w) {
    uint64_t v = 0;
    const auto& bits = bb.bits[node];
    for (uint32_t i = 0; i < w; ++i) {
        const int8_t lv = bb.sat.value_lit(bb.bit_at(bits, i));
        CHECK(lv == 0 || lv == 1);
        if (lv == 1) v |= (1ULL << i);
    }
    return v;
}

CertifiedSolveOptions lrat_opts(uint32_t conflicts = 50000) {
    CertifiedSolveOptions copt;
    copt.require_checked_proof = true;
    copt.prefer_lrat_only = true;
    copt.retain_sat_proof = true;
    copt.max_sat_conflicts = conflicts;
    return copt;
}

void assert_lrat_unsat(const BVContext& ctx, BVNodeId bad, uint32_t conflicts = 50000) {
    CertifiedSolveOutcome res = solve_nonzero_certified(ctx, bad, lrat_opts(conflicts));
    CHECK(res.status == SolveOutcome::Unsat);
    CHECK(res.independently_verified);
    CHECK(res.constructed_without_rewrites == ctx.is_raw_no_rewrite());
    CHECK(res.cert_kind == ProofCertificateKind::LratSatProof);
    CHECK(verify_lrat_proof(res.sat_proof).valid);
}

// Check that default rewriting BVContext(false) agrees with independent reference on
// constant folding AND symbolic rewrites (op(x, 0), op(x, 1), op(x, all1), op(x, x)).
void verify_binary_default_rewrites(BVOp op, uint32_t w) {
    const uint32_t rw = op_result_width(op, w);
    const uint64_t smin_u = 1ULL << (w - 1);
    const uint64_t smax_u = smin_u - 1ULL;
    const uint64_t all1 = ref_mask(w);
    const uint64_t corners[] = {0ULL, 1ULL, smax_u, smin_u, all1};

    // 1) Const op Const folding (including upper-bit masking in make_const).
    BVContext folded(/*raw_no_rewrite=*/false);
    for (uint64_t a : corners) {
        for (uint64_t b : corners) {
            const uint64_t dirty_a = a | (~all1); // upper bits beyond w must be masked
            BVNodeId c_res = folded.make_binary(op, folded.make_const(dirty_a, w), folded.make_const(b, w), rw);
            CHECK(folded.nodes()[c_res].op == BVOp::Const);
            CHECK_EQ(folded.nodes()[c_res].imm, ref_binary(op, a, b, w));
        }
    }

    // 2) Symbolic rewrites in BVContext(false) verified exhaustively on all 2^w inputs!
    const uint64_t domain = 1ULL << w;
    BVNodeId fx = folded.make_var("x", w);
    for (uint64_t k : corners) {
        BVNodeId sym_r = folded.make_binary(op, fx, folded.make_const(k, w), rw);
        BVNodeId sym_l = folded.make_binary(op, folded.make_const(k, w), fx, rw);
        for (uint64_t a = 0; a < domain; ++a) {
            CHECK_EQ(folded.eval_concrete(sym_r, {a}), ref_binary(op, a, k, w));
            CHECK_EQ(folded.eval_concrete(sym_l, {a}), ref_binary(op, k, a, w));
        }
    }
    BVNodeId sym_self = folded.make_binary(op, fx, fx, rw);
    for (uint64_t a = 0; a < domain; ++a) {
        CHECK_EQ(folded.eval_concrete(sym_self, {a}), ref_binary(op, a, a, w));
    }
}

// Exhaustive functional bijection check for a binary BVOp at width `w`:
//  1) 100% eval_concrete cross-check against independent textbook reference
//  2) Single exhaustive LRAT soundness proof over all 2^(2w) inputs simultaneously
//  3) 100% BitBlaster CNF completeness (SAT witness on EVERY (a, b) via CDCLSolver,
//     zero try_concrete_search bypass!)
//  4) Default BVContext(false) constant-folding & symbolic rewrite checks
void verify_binary_op_exhaustive_lrat(BVOp op, uint32_t w) {
    const uint32_t rw = op_result_width(op, w);
    const uint64_t domain = 1ULL << w;

    BVContext raw(/*raw_no_rewrite=*/true);
    BVNodeId x = raw.make_var("x", w);
    BVNodeId y = raw.make_var("y", w);
    BVNodeId expr = raw.make_binary(op, x, y, rw);

    BVNodeId table = raw.make_const(0, rw);
    for (uint64_t a = 0; a < domain; ++a) {
        BVNodeId x_eq = raw.make_binary(BVOp::Eq, x, raw.make_const(a, w), 1);
        BVNodeId row = raw.make_const(0, rw);
        for (uint64_t b = 0; b < domain; ++b) {
            const uint64_t expected = ref_binary(op, a, b, w);
            CHECK_EQ(raw.eval_concrete(expr, {a, b}), expected);
            BVNodeId y_eq = raw.make_binary(BVOp::Eq, y, raw.make_const(b, w), 1);
            row = raw.make_ite(y_eq, raw.make_const(expected, rw), row);
        }
        table = raw.make_ite(x_eq, row, table);
    }

    assert_lrat_unsat(raw, raw.make_binary(BVOp::Ne, expr, table, 1));

    // Actual BitBlaster CNF completeness across 100% of ALL 2^(2w) input pairs!
    BitBlaster bb(raw);
    bb.blast_cone(expr);
    CHECK(!bb.has_unsupported_op);
    std::vector<CDCLSolver::Lit> assumps;
    assumps.reserve(2 * w + rw);
    for (uint64_t a = 0; a < domain; ++a) {
        for (uint64_t b = 0; b < domain; ++b) {
            const uint64_t expected = ref_binary(op, a, b, w);
            assumps.clear();
            append_pin_assumptions(bb, x, a, w, assumps);
            append_pin_assumptions(bb, y, b, w, assumps);
            append_pin_assumptions(bb, expr, expected, rw, assumps);
            CHECK(bb.sat.solve_assuming(assumps, 10000) == SolveOutcome::Sat);
            CHECK_EQ(read_blasted_val(bb, expr, rw), expected);
        }
    }

    verify_binary_default_rewrites(op, w);
}

void verify_unary_op_exhaustive_lrat(BVOp op, uint32_t w) {
    const uint64_t domain = 1ULL << w;
    BVContext raw(/*raw_no_rewrite=*/true);
    BVNodeId x = raw.make_var("x", w);
    BVNodeId expr = raw.make_unary(op, x, w);
    BVNodeId table = raw.make_const(0, w);
    for (uint64_t a = 0; a < domain; ++a) {
        const uint64_t expected = ref_unary(op, a, w);
        CHECK_EQ(raw.eval_concrete(expr, {a}), expected);
        BVNodeId x_eq = raw.make_binary(BVOp::Eq, x, raw.make_const(a, w), 1);
        table = raw.make_ite(x_eq, raw.make_const(expected, w), table);
    }

    assert_lrat_unsat(raw, raw.make_binary(BVOp::Ne, expr, table, 1));

    // 100% BitBlaster CNF completeness on every input in [0, 2^w).
    BitBlaster bb(raw);
    bb.blast_cone(expr);
    CHECK(!bb.has_unsupported_op);
    std::vector<CDCLSolver::Lit> assumps;
    for (uint64_t a = 0; a < domain; ++a) {
        const uint64_t expected = ref_unary(op, a, w);
        assumps.clear();
        append_pin_assumptions(bb, x, a, w, assumps);
        append_pin_assumptions(bb, expr, expected, w, assumps);
        CHECK(bb.sat.solve_assuming(assumps, 10000) == SolveOutcome::Sat);
        CHECK_EQ(read_blasted_val(bb, expr, w), expected);
    }

    // Default BVContext(false) constant folding + double-application rewrites.
    BVContext folded(/*raw_no_rewrite=*/false);
    BVNodeId fx = folded.make_var("x", w);
    BVNodeId sym = folded.make_unary(op, fx, w);
    BVNodeId sym2 = folded.make_unary(op, sym, w);
    for (uint64_t a = 0; a < domain; ++a) {
        const uint64_t expected = ref_unary(op, a, w);
        BVNodeId c_res = folded.make_unary(op, folded.make_const(a | ~ref_mask(w), w), w);
        CHECK(folded.nodes()[c_res].op == BVOp::Const);
        CHECK_EQ(folded.nodes()[c_res].imm, expected);
        CHECK_EQ(folded.eval_concrete(sym, {a}), expected);
        CHECK_EQ(folded.eval_concrete(sym2, {a}), ref_unary(op, expected, w));
    }
}

// Exhaustively verify `is_square` Wallace-tree squaring path (`bv_blast_arith.cpp:47-84`)
// where both operands are the exact same BVNodeId (`op(x, x)`).
void verify_square_op_exhaustive_lrat(BVOp op, uint32_t w) {
    const uint32_t rw = op_result_width(op, w);
    const uint64_t domain = 1ULL << w;

    BVContext raw(/*raw_no_rewrite=*/true);
    BVNodeId x = raw.make_var("x", w);
    BVNodeId expr = raw.make_binary(op, x, x, rw); // same node -> triggers is_square!
    BVNodeId table = raw.make_const(0, rw);
    for (uint64_t a = 0; a < domain; ++a) {
        const uint64_t expected = ref_binary(op, a, a, w);
        CHECK_EQ(raw.eval_concrete(expr, {a}), expected);
        BVNodeId x_eq = raw.make_binary(BVOp::Eq, x, raw.make_const(a, w), 1);
        table = raw.make_ite(x_eq, raw.make_const(expected, rw), table);
    }

    assert_lrat_unsat(raw, raw.make_binary(BVOp::Ne, expr, table, 1));

    BitBlaster bb(raw);
    bb.blast_cone(expr);
    CHECK(!bb.has_unsupported_op);
    std::vector<CDCLSolver::Lit> assumps;
    for (uint64_t a = 0; a < domain; ++a) {
        const uint64_t expected = ref_binary(op, a, a, w);
        assumps.clear();
        append_pin_assumptions(bb, x, a, w, assumps);
        append_pin_assumptions(bb, expr, expected, rw, assumps);
        CHECK(bb.sat.solve_assuming(assumps, 10000) == SolveOutcome::Sat);
        CHECK_EQ(read_blasted_val(bb, expr, rw), expected);
    }
}

// Exhaustive non-circular reference verification for Extract, Concat, ZExt, SExt
// at width `w` (tested at 4-bit and 5-bit).
void verify_structural_ops_exhaustive_lrat(uint32_t w) {
    const uint64_t dom_x = 1ULL << w;
    const uint32_t lo_w = 3;
    const uint64_t dom_y = 1ULL << lo_w;
    const uint32_t ext_w = w + lo_w;

    // 1) Concat(x:w, y:3) == (x << 3) | y
    {
        BVContext raw(/*raw_no_rewrite=*/true);
        BVNodeId x = raw.make_var("x", w);
        BVNodeId y = raw.make_var("y", lo_w);
        BVNodeId cat = raw.make_concat(x, y);
        BVNodeId table = raw.make_const(0, ext_w);
        for (uint64_t a = 0; a < dom_x; ++a) {
            BVNodeId row = raw.make_const(0, ext_w);
            for (uint64_t b = 0; b < dom_y; ++b) {
                const uint64_t exp = ((a << lo_w) | b) & ref_mask(ext_w);
                CHECK_EQ(raw.eval_concrete(cat, {a, b}), exp);
                row = raw.make_ite(raw.make_binary(BVOp::Eq, y, raw.make_const(b, lo_w), 1),
                                   raw.make_const(exp, ext_w), row);
            }
            table = raw.make_ite(raw.make_binary(BVOp::Eq, x, raw.make_const(a, w), 1), row, table);
        }
        assert_lrat_unsat(raw, raw.make_binary(BVOp::Ne, cat, table, 1));

        BitBlaster bb(raw);
        bb.blast_cone(cat);
        std::vector<CDCLSolver::Lit> assumps;
        for (uint64_t a = 0; a < dom_x; ++a) {
            for (uint64_t b = 0; b < dom_y; ++b) {
                const uint64_t exp = ((a << lo_w) | b) & ref_mask(ext_w);
                assumps.clear();
                append_pin_assumptions(bb, x, a, w, assumps);
                append_pin_assumptions(bb, y, b, lo_w, assumps);
                append_pin_assumptions(bb, cat, exp, ext_w, assumps);
                CHECK(bb.sat.solve_assuming(assumps, 10000) == SolveOutcome::Sat);
                CHECK_EQ(read_blasted_val(bb, cat, ext_w), exp);
            }
        }

        BVContext folded(/*raw_no_rewrite=*/false);
        const uint64_t a_vals[] = {0ULL, 1ULL, ref_mask(w)};
        const uint64_t b_vals[] = {0ULL, 3ULL, ref_mask(lo_w)};
        for (uint64_t a : a_vals) {
            for (uint64_t b : b_vals) {
                BVNodeId c = folded.make_concat(folded.make_const(a, w), folded.make_const(b, lo_w));
                CHECK(folded.nodes()[c].op == BVOp::Const);
                CHECK_EQ(folded.nodes()[c].imm, ((a << lo_w) | b) & ref_mask(ext_w));
            }
        }
    }

    // 2) Extract(x:w, hi, lo) == (x >> lo) & mask(hi-lo+1) for non-trivial slices
    for (auto [hi, lo] : {std::pair{w - 1, 1u}, std::pair{w - 2, 0u}, std::pair{w - 1, w - 1}}) {
        const uint32_t sw = hi - lo + 1u;
        BVContext raw(/*raw_no_rewrite=*/true);
        BVNodeId x = raw.make_var("x", w);
        BVNodeId ex = raw.make_extract(x, hi, lo);
        BVNodeId table = raw.make_const(0, sw);
        for (uint64_t a = 0; a < dom_x; ++a) {
            const uint64_t exp = (a >> lo) & ref_mask(sw);
            CHECK_EQ(raw.eval_concrete(ex, {a}), exp);
            table = raw.make_ite(raw.make_binary(BVOp::Eq, x, raw.make_const(a, w), 1),
                                 raw.make_const(exp, sw), table);
        }
        assert_lrat_unsat(raw, raw.make_binary(BVOp::Ne, ex, table, 1));

        BitBlaster bb(raw);
        bb.blast_cone(ex);
        std::vector<CDCLSolver::Lit> assumps;
        for (uint64_t a = 0; a < dom_x; ++a) {
            const uint64_t exp = (a >> lo) & ref_mask(sw);
            assumps.clear();
            append_pin_assumptions(bb, x, a, w, assumps);
            append_pin_assumptions(bb, ex, exp, sw, assumps);
            CHECK(bb.sat.solve_assuming(assumps, 10000) == SolveOutcome::Sat);
            CHECK_EQ(read_blasted_val(bb, ex, sw), exp);
        }

        BVContext folded(/*raw_no_rewrite=*/false);
        for (uint64_t a = 0; a < dom_x; ++a) {
            BVNodeId c = folded.make_extract(folded.make_const(a, w), hi, lo);
            CHECK(folded.nodes()[c].op == BVOp::Const);
            CHECK_EQ(folded.nodes()[c].imm, (a >> lo) & ref_mask(sw));
        }
    }

    // 3) ZExt & SExt by lo_w bits against independent textbook reference
    for (bool is_signed : {false, true}) {
        BVContext raw(/*raw_no_rewrite=*/true);
        BVNodeId x = raw.make_var("x", w);
        BVNodeId ext = is_signed ? raw.make_sext(x, lo_w) : raw.make_zext(x, lo_w);
        BVNodeId table = raw.make_const(0, ext_w);
        for (uint64_t a = 0; a < dom_x; ++a) {
            const uint64_t exp = is_signed
                ? (static_cast<uint64_t>(ref_sext(a, w)) & ref_mask(ext_w))
                : (a & ref_mask(ext_w));
            CHECK_EQ(raw.eval_concrete(ext, {a}), exp);
            table = raw.make_ite(raw.make_binary(BVOp::Eq, x, raw.make_const(a, w), 1),
                                 raw.make_const(exp, ext_w), table);
        }
        assert_lrat_unsat(raw, raw.make_binary(BVOp::Ne, ext, table, 1));

        BitBlaster bb(raw);
        bb.blast_cone(ext);
        std::vector<CDCLSolver::Lit> assumps;
        for (uint64_t a = 0; a < dom_x; ++a) {
            const uint64_t exp = is_signed
                ? (static_cast<uint64_t>(ref_sext(a, w)) & ref_mask(ext_w))
                : (a & ref_mask(ext_w));
            assumps.clear();
            append_pin_assumptions(bb, x, a, w, assumps);
            append_pin_assumptions(bb, ext, exp, ext_w, assumps);
            CHECK(bb.sat.solve_assuming(assumps, 10000) == SolveOutcome::Sat);
            CHECK_EQ(read_blasted_val(bb, ext, ext_w), exp);
        }

        BVContext folded(/*raw_no_rewrite=*/false);
        for (uint64_t a = 0; a < dom_x; ++a) {
            const uint64_t exp = is_signed
                ? (static_cast<uint64_t>(ref_sext(a, w)) & ref_mask(ext_w))
                : (a & ref_mask(ext_w));
            BVNodeId c = is_signed ? folded.make_sext(folded.make_const(a, w), lo_w)
                                   : folded.make_zext(folded.make_const(a, w), lo_w);
            CHECK(folded.nodes()[c].op == BVOp::Const);
            CHECK_EQ(folded.nodes()[c].imm, exp);
        }
    }
}

void verify_multibit_ite_exhaustive_lrat(uint32_t w) {
    BVContext raw(/*raw_no_rewrite=*/true);
    BVNodeId cond = raw.make_var("c", w);
    BVNodeId t = raw.make_var("t", w);
    BVNodeId f = raw.make_var("f", w);
    BVNodeId ite_node = raw.make_ite(cond, t, f);
    BVNodeId is_nz = raw.make_binary(BVOp::Ne, cond, raw.make_const(0, w), 1);
    BVNodeId ref = raw.make_ite(is_nz, t, f);

    assert_lrat_unsat(raw, raw.make_binary(BVOp::Ne, ite_node, ref, 1));

    // BitBlaster CNF completeness + eval_concrete + default folding on cond=0,
    // EVERY single-bit cond (1<<k), and all-ones cond!
    BitBlaster bb(raw);
    bb.blast_cone(ite_node);
    const uint64_t tv = 0b1010 & ref_mask(w);
    const uint64_t fv = 0b0101 & ref_mask(w);
    std::vector<uint64_t> cond_vals = {0ULL, ref_mask(w)};
    for (uint32_t bit = 0; bit < w; ++bit) cond_vals.push_back(1ULL << bit);

    std::vector<CDCLSolver::Lit> assumps;
    BVContext folded(/*raw_no_rewrite=*/false);
    for (uint64_t cv : cond_vals) {
        const uint64_t exp = (cv != 0) ? tv : fv;
        CHECK_EQ(raw.eval_concrete(ite_node, {cv, tv, fv}), exp);

        assumps.clear();
        append_pin_assumptions(bb, cond, cv, w, assumps);
        append_pin_assumptions(bb, t, tv, w, assumps);
        append_pin_assumptions(bb, f, fv, w, assumps);
        append_pin_assumptions(bb, ite_node, exp, w, assumps);
        CHECK(bb.sat.solve_assuming(assumps, 10000) == SolveOutcome::Sat);
        CHECK_EQ(read_blasted_val(bb, ite_node, w), exp);

        BVNodeId cf = folded.make_ite(
            folded.make_const(cv, w), folded.make_const(tv, w), folded.make_const(fv, w));
        CHECK(folded.nodes()[cf].op == BVOp::Const);
        CHECK_EQ(folded.nodes()[cf].imm, exp);
    }
}

Function* build_arith_branch_fn(Module& mod, const char* name) {
    Function* fn = mod.create_function(name, Type::i32(), {Type::i32(), Type::i32()});
    Builder b(*fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* then_bb = b.append_block("then");
    BasicBlock* else_bb = b.append_block("else");
    BasicBlock* merge = b.append_block("merge");

    b.position_at_end(entry);
    Value* x = b.add_block_param(entry, Type::i32());
    Value* y = b.add_block_param(entry, Type::i32());
    Value* c0 = b.build_iconst_i32(0);
    Value* c1 = b.build_iconst_i32(1);
    Value* c7 = b.build_iconst_i32(7);
    Value* x_plus_0 = b.build_add(x, c0);
    Value* sum1 = b.build_add(x_plus_0, y);
    Value* sum2 = b.build_add(x, y);
    Value* prod_dead = b.build_mul(sum1, c7);
    (void)prod_dead;
    Value* cond = b.build_slt(sum1, c7);
    b.build_br_if(cond, then_bb, {}, else_bb, {});

    b.position_at_end(then_bb);
    Value* t_mul = b.build_mul(sum2, c1);
    Value* t_val = b.build_xor(t_mul, c7);
    b.build_br(merge, {t_val});

    b.position_at_end(else_bb);
    Value* e_sub = b.build_sub(sum1, sum2);
    Value* e_val = b.build_add(x, e_sub);
    b.build_br(merge, {e_val});

    b.position_at_end(merge);
    Value* res = b.add_block_param(merge, Type::i32());
    b.build_ret(res);
    fn->rebuild_cfg_predecessors();
    return fn;
}

Function* build_bounded_loop_fn(Module& mod, const char* name, bool unrolled) {
    Function* fn = mod.create_function(name, Type::i32(), {Type::i32()});
    Builder b(*fn);
    BasicBlock* entry = b.append_block("entry");
    b.position_at_end(entry);
    Value* x = b.add_block_param(entry, Type::i32());

    if (unrolled) {
        Value* c3 = b.build_iconst_i32(3);
        Value* a0 = b.build_add(x, c3);
        Value* a1 = b.build_add(a0, c3);
        Value* a2 = b.build_add(a1, c3);
        b.build_ret(a2);
        fn->rebuild_cfg_predecessors();
        return fn;
    }

    BasicBlock* hdr = b.append_block("hdr");
    BasicBlock* body = b.append_block("body");
    BasicBlock* exit_bb = b.append_block("exit");
    b.position_at_end(entry);
    Value* c0 = b.build_iconst_i32(0);
    Value* c1 = b.build_iconst_i32(1);
    Value* c3 = b.build_iconst_i32(3);
    b.build_br(hdr, {c0, x});

    b.position_at_end(hdr);
    Value* i = b.add_block_param(hdr, Type::i32());
    Value* acc = b.add_block_param(hdr, Type::i32());
    Value* cmp = b.build_slt(i, c3);
    b.build_br_if(cmp, body, {}, exit_bb, {});

    b.position_at_end(body);
    Value* next_i = b.build_add(i, c1);
    Value* next_acc = b.build_add(acc, c3);
    b.build_br(hdr, {next_i, next_acc});

    b.position_at_end(exit_bb);
    b.build_ret(acc);
    fn->rebuild_cfg_predecessors();
    return fn;
}

Function* build_mem_guard_fn(Module& mod, const char* name, bool buggy) {
    Function* fn = mod.create_function(name, Type::i32(), {Type::ptr(), Type::i32()});
    Builder b(*fn);
    BasicBlock* entry = b.append_block("entry");
    b.position_at_end(entry);
    Value* p = b.add_block_param(entry, Type::ptr());
    Value* x = b.add_block_param(entry, Type::i32());
    Value* c0 = b.build_iconst_i32(0);
    Value* cond = b.build_sge(x, c0);
    b.build_guard(cond, "deopt_42", {x});
    Value* v = b.build_load(Type::i32(), p);
    Value* sum = buggy ? b.build_sub(v, x) : b.build_add(v, x);
    b.build_store(Type::i32(), p, sum);
    b.build_ret(sum);
    fn->rebuild_cfg_predecessors();
    return fn;
}

SatProof make_dummy_unsat_proof() {
    SatProof dummy;
    dummy.num_vars = 1;
    dummy.original_clauses = {{1, {1}}, {2, {-1}}};
    dummy.steps.push_back({SatProofStep::Kind::Add, 3, {}, {1, 2}});
    return dummy;
}

} // namespace

// ============================================================================
// 1. Exhaustive LRAT + Actual BitBlaster CNF Completeness Conformance
// ============================================================================

TEST_CASE("Formal BitBlaster - Exhaustive 4-bit and 5-bit Unary Ops (LRAT + CNF SAT)") {
    const BVOp ops[] = {BVOp::Not, BVOp::Neg, BVOp::Clz, BVOp::Ctz, BVOp::Popcnt};
    for (BVOp op : ops) {
        verify_unary_op_exhaustive_lrat(op, 4);
        verify_unary_op_exhaustive_lrat(op, 5);
    }
}

TEST_CASE("Formal BitBlaster - Exhaustive 4-bit All Binary Integer BV Ops (LRAT + CNF SAT)") {
    const BVOp ops[] = {
        BVOp::And, BVOp::Or, BVOp::Xor,
        BVOp::Add, BVOp::Sub, BVOp::Mul,
        BVOp::UDiv, BVOp::URem, BVOp::SDiv, BVOp::SRem,
        BVOp::Shl, BVOp::LShr, BVOp::AShr,
        BVOp::Eq, BVOp::Ne,
        BVOp::Ult, BVOp::Ule, BVOp::Ugt, BVOp::Uge,
        BVOp::Slt, BVOp::Sle, BVOp::Sgt, BVOp::Sge,
        BVOp::UAddOvf, BVOp::USubOvf, BVOp::UMulOvf,
        BVOp::SAddOvf, BVOp::SSubOvf, BVOp::SMulOvf,
    };
    for (BVOp op : ops) {
        verify_binary_op_exhaustive_lrat(op, 4);
    }
}

TEST_CASE("Formal BitBlaster - Exhaustive 5-bit All Binary Integer BV Ops (LRAT + CNF SAT)") {
    const BVOp ops[] = {
        BVOp::And, BVOp::Or, BVOp::Xor,
        BVOp::Add, BVOp::Sub, BVOp::Mul,
        BVOp::UDiv, BVOp::URem, BVOp::SDiv, BVOp::SRem,
        BVOp::Shl, BVOp::LShr, BVOp::AShr,
        BVOp::Eq, BVOp::Ne,
        BVOp::Ult, BVOp::Ule, BVOp::Ugt, BVOp::Uge,
        BVOp::Slt, BVOp::Sle, BVOp::Sgt, BVOp::Sge,
        BVOp::UAddOvf, BVOp::USubOvf, BVOp::UMulOvf,
        BVOp::SAddOvf, BVOp::SSubOvf, BVOp::SMulOvf,
    };
    for (BVOp op : ops) {
        verify_binary_op_exhaustive_lrat(op, 5);
    }
}

TEST_CASE("Formal BitBlaster - Wallace-Tree Squaring Path (is_square) 4-bit and 5-bit") {
    for (BVOp op : {BVOp::Mul, BVOp::UMulOvf, BVOp::SMulOvf}) {
        verify_square_op_exhaustive_lrat(op, 4);
        verify_square_op_exhaustive_lrat(op, 5);
    }
}

TEST_CASE("Formal BitBlaster - Structural Ops and Multi-Bit Ite 4-bit and 5-bit") {
    verify_structural_ops_exhaustive_lrat(4);
    verify_structural_ops_exhaustive_lrat(5);
    verify_multibit_ite_exhaustive_lrat(4);
    verify_multibit_ite_exhaustive_lrat(5);
}

// ============================================================================
// 2. Proof-Carrying MIR<->MIR Translation Validation & Zero-SAT-Search Checker
// ============================================================================

TEST_CASE("Formal MIR Equiv - Certified Pass Translation Validation (Default and Raw LRAT)") {
    Module mod_before;
    Function* fn_before = build_arith_branch_fn(mod_before, "arith_opt");

    Module mod_after;
    Function* fn_after = build_arith_branch_fn(mod_after, "arith_opt");
    (void)scalar_cleanup(*fn_after);
    (void)gvn_function(*fn_after);
    (void)sccp_function(*fn_after);
    PassPipelineOptions popts;
    popts.enable_sroa = false;
    popts.enable_inlining = false;
    popts.enable_superopt = false;
    (void)run_pass_pipeline(mod_after, popts);

    // A) Default CertifiedMirEquivOptions round-trips directly into offline verification.
    {
        CertifiedMirEquivOptions opts;
        CertifiedMirEquivResult cert = verify_mir_equivalence_certified(*fn_before, *fn_after, opts);
        CHECK(cert.is_equivalent());
        CHECK(cert.independently_verified);
        CHECK(!cert.constructed_without_rewrites);
        CHECK(!cert.vcs.empty());

        std::string err;
        CHECK(verify_mir_equivalence_certificate(*fn_before, *fn_after, cert, opts, &err));
        CHECK(err.empty());
    }

    // B) Raw no-rewrite mode (BVContext(true), zero construction-time folding) + LRAT!
    {
        CertifiedMirEquivOptions opts;
        opts.raw_no_rewrite = true;
        CertifiedMirEquivResult cert = verify_mir_equivalence_certified(*fn_before, *fn_after, opts);
        CHECK(cert.is_equivalent());
        CHECK(cert.independently_verified);
        CHECK(cert.constructed_without_rewrites);
        CHECK(cert.cert_kind == ProofCertificateKind::LratSatProof);
        CHECK(cert.proof_steps_checked > 0u);
        CHECK_EQ(cert.vcs.size(), 2u);
        CHECK_EQ(cert.vcs[0].vc_name, std::string("mismatch"));
        CHECK_EQ(cert.vcs[1].vc_name, std::string("no_truncation"));

        std::string err;
        CHECK(verify_mir_equivalence_certificate(*fn_before, *fn_after, cert, opts, &err));
        CHECK(err.empty());
    }
}

TEST_CASE("Formal MIR Equiv - Bounded Loop Certification and Truncation Soundness") {
    Module mod_loop, mod_unrolled;
    Function* fn_loop = build_bounded_loop_fn(mod_loop, "loop3", false);
    Function* fn_unrolled = build_bounded_loop_fn(mod_unrolled, "loop3", true);

    {
        CertifiedMirEquivOptions opts;
        opts.equiv_opts.loop_unroll_bound = 4;
        opts.raw_no_rewrite = true;
        CertifiedMirEquivResult cert = verify_mir_equivalence_certified(*fn_loop, *fn_unrolled, opts);
        CHECK(cert.is_equivalent());
        CHECK(cert.cert_kind == ProofCertificateKind::LratSatProof);
        CHECK_EQ(cert.vcs.size(), 2u);

        std::string err;
        CHECK(verify_mir_equivalence_certificate(*fn_loop, *fn_unrolled, cert, opts, &err));
    }

    // Insufficient unroll bound (1 < 3): must NOT claim ProvenEquivalent.
    {
        CertifiedMirEquivOptions opts;
        opts.equiv_opts.loop_unroll_bound = 1;
        opts.raw_no_rewrite = true;
        CertifiedMirEquivResult cert = verify_mir_equivalence_certified(*fn_loop, *fn_unrolled, opts);
        CHECK_EQ(cert.equiv.status, EquivStatus::Unknown);
        CHECK(!cert.independently_verified);
        CHECK(!cert.is_equivalent());
    }
}

TEST_CASE("Formal MIR Equiv - Memory, Guard, Alloca-Alias Soundness, and Counterexample") {
    Module mod_ok, mod_ok2, mod_bad;
    Function* fn_ok = build_mem_guard_fn(mod_ok, "mem_g", false);
    Function* fn_ok2 = build_mem_guard_fn(mod_ok2, "mem_g", false);
    Function* fn_bad = build_mem_guard_fn(mod_bad, "mem_g", true);

    CertifiedMirEquivOptions opts;
    opts.raw_no_rewrite = true;

    CertifiedMirEquivResult ok_cert = verify_mir_equivalence_certified(*fn_ok, *fn_ok2, opts);
    CHECK(ok_cert.is_equivalent());
    CHECK(ok_cert.cert_kind == ProofCertificateKind::LratSatProof);
    std::string err;
    CHECK(verify_mir_equivalence_certificate(*fn_ok, *fn_ok2, ok_cert, opts, &err));

    CertifiedMirEquivResult bad_cert = verify_mir_equivalence_certified(*fn_ok, *fn_bad, opts);
    CHECK_EQ(bad_cert.equiv.status, EquivStatus::Counterexample);
    CHECK(!bad_cert.is_equivalent());
    CHECK(bad_cert.cert_kind == ProofCertificateKind::SatModelVerified);
    CHECK(bad_cert.independently_verified);
    CHECK_EQ(bad_cert.equiv.counterexample.size(), 2u);

    // Regression: certified mode must NOT skip stores via the heuristic `is_local_alloca`
    // tag (e.g. store to `alloca + unconstrained_offset` differing between before & after).
    auto build_alloca_off_fn = [](Module& mod, int32_t stored_val) -> Function* {
        Function* fn = mod.create_function("alloca_off", Type::void_type(), {Type::i64()});
        Builder b(*fn);
        BasicBlock* entry = b.append_block("entry");
        b.position_at_end(entry);
        Value* off = b.add_block_param(entry, Type::i64());
        Value* slot = b.build_alloca(8, 8);
        Value* addr = b.build_add(slot, off);
        b.build_store(Type::i32(), addr, b.build_iconst_i32(stored_val));
        b.build_ret_void();
        fn->rebuild_cfg_predecessors();
        return fn;
    };
    Module ma1, ma2;
    Function* fa1 = build_alloca_off_fn(ma1, 1);
    Function* fa2 = build_alloca_off_fn(ma2, 2);
    CertifiedMirEquivResult alloca_res = verify_mir_equivalence_certified(*fa1, *fa2, opts);
    CHECK_EQ(alloca_res.equiv.status, EquivStatus::Counterexample);
    CHECK(!alloca_res.is_equivalent());
}

TEST_CASE("Formal MIR Equiv - Zero-SAT-Search Verifier Rejects All Forgeries") {
    Module mod_before, mod_after, mod_bad;
    Function* fn_before = build_arith_branch_fn(mod_before, "arith_forge");
    Function* fn_after = build_arith_branch_fn(mod_after, "arith_forge");
    (void)scalar_cleanup(*fn_after);
    (void)gvn_function(*fn_after);
    Function* fn_bad = build_mem_guard_fn(mod_bad, "arith_forge", true);

    CertifiedMirEquivOptions opts;
    opts.raw_no_rewrite = true;
    CertifiedMirEquivResult valid = verify_mir_equivalence_certified(*fn_before, *fn_after, opts);
    REQUIRE(valid.is_equivalent());
    CHECK(valid.cert_kind == ProofCertificateKind::LratSatProof);

    std::string err;
    CHECK(verify_mir_equivalence_certificate(*fn_before, *fn_after, valid, opts, &err));

    // 1) Swapped target function rejected.
    CHECK(!verify_mir_equivalence_certificate(*fn_before, *fn_bad, valid, opts, &err));

    // 2) Mismatched raw_no_rewrite option rejected.
    {
        CertifiedMirEquivOptions flipped = opts;
        flipped.raw_no_rewrite = false;
        CHECK(!verify_mir_equivalence_certificate(*fn_before, *fn_after, valid, flipped, &err));
    }

    // 3) Tampered query_smt2_sha256 rejected.
    {
        CertifiedMirEquivResult tampered = valid;
        tampered.query_smt2_sha256.bytes[0] ^= 0xFFu;
        CHECK(!verify_mir_equivalence_certificate(*fn_before, *fn_after, tampered, opts, &err));
    }

    // 4) Forged ConstantFalse on a non-constant raw VC rejected.
    {
        CertifiedMirEquivResult forged = valid;
        forged.vcs[0].cert_kind = ProofCertificateKind::ConstantFalse;
        forged.vcs[0].proof_steps_checked = 0;
        forged.vcs[0].proof_hints_checked = 0;
        forged.vcs[0].cnf_sha256 = Sha256Digest{};
        forged.vcs[0].sat_proof = SatProof{};
        CHECK(!verify_mir_equivalence_certificate(*fn_before, *fn_after, forged, opts, &err));
    }

    // 5) Dummy valid LRAT proof for unrelated trivial CNF (x && !x) rejected!
    {
        SatProof dummy = make_dummy_unsat_proof();
        CHECK(verify_lrat_proof(dummy).valid);

        CertifiedMirEquivResult forged = valid;
        forged.vcs[0].sat_proof = dummy;
        forged.vcs[0].proof_steps_checked = 1;
        forged.vcs[0].proof_hints_checked = 2;
        CHECK(!verify_mir_equivalence_certificate(*fn_before, *fn_after, forged, opts, &err));

        forged.vcs[0].cnf_sha256 = sha256_string(export_dimacs_cnf(dummy));
        CHECK(!verify_mir_equivalence_certificate(*fn_before, *fn_after, forged, opts, &err));
    }

    // 6) Smuggled assumption clause rejected.
    {
        CertifiedMirEquivResult forged = valid;
        forged.vcs[0].sat_proof.assumption_clauses.push_back({999999999ULL, {1}});
        CHECK(!verify_mir_equivalence_certificate(*fn_before, *fn_after, forged, opts, &err));
    }

    // 7) Dropping "no_truncation" VC rejected.
    {
        CertifiedMirEquivResult forged = valid;
        forged.vcs.pop_back();
        CHECK(!verify_mir_equivalence_certificate(*fn_before, *fn_after, forged, opts, &err));
    }

    // 8) Spoofed proof_steps_checked count rejected.
    {
        CertifiedMirEquivResult forged = valid;
        forged.proof_steps_checked += 1;
        CHECK(!verify_mir_equivalence_certificate(*fn_before, *fn_after, forged, opts, &err));
    }

    // 9) Omitting retain_sat_proof cannot pass zero-SAT-search offline verification.
    {
        CertifiedMirEquivOptions no_retain = opts;
        no_retain.retain_sat_proof = false;
        CertifiedMirEquivResult stripped = verify_mir_equivalence_certified(*fn_before, *fn_after, no_retain);
        CHECK(stripped.is_equivalent());
        CHECK(!verify_mir_equivalence_certificate(*fn_before, *fn_after, stripped, no_retain, &err));
    }

    // 10) Genuine ConstantFalse VC with stray SAT/CNF payload rejected.
    {
        Module m_id1, m_id2;
        auto build_id = [](Module& m) {
            Function* f = m.create_function("id", Type::i32(), {Type::i32()});
            Builder b(*f);
            BasicBlock* e = b.append_block("entry");
            b.position_at_end(e);
            Value* x = b.add_block_param(e, Type::i32());
            b.build_ret(x);
            f->rebuild_cfg_predecessors();
            return f;
        };
        Function* fi1 = build_id(m_id1);
        Function* fi2 = build_id(m_id2);
        CertifiedMirEquivOptions def_opts; // raw_no_rewrite = false -> ConstantFalse
        CertifiedMirEquivResult c_id = verify_mir_equivalence_certified(*fi1, *fi2, def_opts);
        REQUIRE(c_id.is_equivalent());
        REQUIRE(c_id.cert_kind == ProofCertificateKind::ConstantFalse);
        CHECK(verify_mir_equivalence_certificate(*fi1, *fi2, c_id, def_opts, &err));

        CertifiedMirEquivResult dirty = c_id;
        dirty.vcs[0].sat_proof = make_dummy_unsat_proof();
        CHECK(!verify_mir_equivalence_certificate(*fi1, *fi2, dirty, def_opts, &err));
    }
}

TEST_CASE("Formal MIR Equiv - Division Trap and Power-of-Two Rewrite Under forbid_solver_rewrites") {
    auto build_div_fn = [](Module& mod, bool use_shift) -> Function* {
        Function* fn = mod.create_function("div_pow2", Type::i32(), {Type::i32()});
        Builder b(*fn);
        BasicBlock* entry = b.append_block("entry");
        b.position_at_end(entry);
        Value* x = b.add_block_param(entry, Type::i32());
        Value* res = use_shift
            ? b.build_lshr(x, b.build_iconst_i32(2))
            : b.build_udiv(x, b.build_iconst_i32(4));
        b.build_ret(res);
        fn->rebuild_cfg_predecessors();
        return fn;
    };

    Module m1, m2;
    Function* f_div = build_div_fn(m1, false);
    Function* f_shr = build_div_fn(m2, true);

    CertifiedMirEquivOptions opts;
    opts.raw_no_rewrite = true;
    CertifiedMirEquivResult cert = verify_mir_equivalence_certified(*f_div, *f_shr, opts);
    CHECK(cert.is_equivalent());
    CHECK(cert.constructed_without_rewrites);
    CHECK(cert.cert_kind == ProofCertificateKind::LratSatProof);
    std::string err;
    CHECK(verify_mir_equivalence_certificate(*f_div, *f_shr, cert, opts, &err));
}

#ifdef BRASS_STANDALONE_TEST
BRASS_TEST_MAIN()
#endif
