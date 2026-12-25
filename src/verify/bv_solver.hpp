#pragma once

#include <brass/verify/bv_icp_float.hpp>
#include <brass/verify/bv_solver.hpp>
#include <cstdint>
#include <vector>

namespace brass::verify {

inline constexpr uint32_t shift_mask(uint32_t w) noexcept {
    if (w <= 1) return 0;
    uint32_t p = 1;
    while (p < w) p <<= 1;
    return p - 1;
}

bool try_concrete_search(
    const BVContext& ctx,
    BVNodeId bad_cond,
    std::vector<uint64_t>& out_model
);

// True when a and b normalize to the same polynomial over Z / 2^w (bv_ring.cpp):
// equal for every input. False says nothing.
bool ring_proves_equal(const BVContext& ctx, BVNodeId a, BVNodeId b);

// `|name|`, with any `|` or `\` replaced: a symbol SMT-LIB accepts.
std::string smt2_symbol(std::string_view name);
// Variable vi's symbol in export_smt2: its name, with its index added when
// an earlier variable has the same name.
std::string smt2_var_symbol(const BVContext& ctx, uint32_t vi);

// The Z3 differential check (bv_z3_oracle.cpp): a no-op unless
// BRASS_Z3_ORACLE names a log file.
// `theory` names the log's theory column; null: from the query's ops.
void z3_oracle_check(const BVContext& ctx, BVNodeId bad_cond, const SolveOutcome& out,
                     const char* theory = nullptr);
// The same for a solve_fp_icp refutation, with the integer bounds it assumed
// put in the query. Theory "icp".
void z3_oracle_check_icp(const BVContext& ctx, BVNodeId bad_cond, const FloatIcpOptions& opts,
                         const SolveOutcome& out);

// solve_fp_icp without the oracle, for solve_nonzero, whose own answer is checked.
SolveOutcome solve_fp_icp_unchecked(const BVContext& ctx, BVNodeId bad_cond, const FloatIcpOptions& opts);

void debug_verify_unsat_samples(
    const BVContext& ctx,
    BVNodeId bad_cond
);

SolveOutcome solve_nonzero_internal(
    const BVContext& ctx,
    BVNodeId bad_cond,
    uint32_t max_sat_conflicts,
    bool allow_substitution
);

SolveOutcome solve_bitblasted_cdcl(
    const BVContext& ctx,
    BVNodeId bad_cond,
    uint32_t max_sat_conflicts,
    bool record_and_verify_proof,
    bool allow_bound_narrowing,
    bool allow_fp_icp_fallback,
    CertifiedSolveOutcome* cert_out = nullptr
);

inline bool bv_is_eq_const(const BVContext& ctx, BVNodeId nid, BVNodeId tgt, uint64_t val) noexcept {
    const auto& ns = ctx.nodes();
    const BVNode& en = ns[nid];
    return en.op == BVOp::Eq &&
           ((en.a == tgt && ns[en.b].op == BVOp::Const && ns[en.b].imm == val) ||
            (en.b == tgt && ns[en.a].op == BVOp::Const && ns[en.a].imm == val));
}

inline BVNodeId simplify_sub_div_mul_bv(BVContext& ctx, BVNodeId a, BVNodeId div_id, BVNodeId fac, uint32_t w) {
    const auto& ns = ctx.nodes();
    BVNodeId cur = div_id;
    if (ns[cur].op == BVOp::Ite && ns[ns[cur].b].op == BVOp::Const &&
        ns[ns[cur].b].imm == 0 && bv_is_eq_const(ctx, ns[cur].a, fac, 0)) {
        cur = ns[cur].c;
    }
    if (ns[cur].op == BVOp::Ite && ns[ns[cur].c].op == BVOp::SDiv) {
        const uint64_t smin = (w == 64) ? 0x8000000000000000ULL : (uint64_t{1} << (w - 1));
        const uint64_t neg1 = (w == 64) ? ~0ULL : ((uint64_t{1} << w) - 1ULL);
        const BVNode& cc = ns[ns[cur].a];
        if (ns[ns[cur].b].op == BVOp::Const && ns[ns[cur].b].imm == smin && cc.op == BVOp::And &&
            ((bv_is_eq_const(ctx, cc.a, a, smin) && bv_is_eq_const(ctx, cc.b, fac, neg1)) ||
             (bv_is_eq_const(ctx, cc.b, a, smin) && bv_is_eq_const(ctx, cc.a, fac, neg1)))) {
            cur = ns[cur].c;
        }
    }
    const BVNode dn = ns[cur];  // a copy: the makes below grow the nodes
    if ((dn.op == BVOp::UDiv || dn.op == BVOp::SDiv) && dn.width == w && dn.a == a && dn.b == fac) {
        return ctx.make_ite(ctx.make_binary(BVOp::Eq, fac, ctx.make_const(0, w), 1), a,
                            ctx.make_binary(dn.op == BVOp::UDiv ? BVOp::URem : BVOp::SRem, a, fac, w));
    }
    return UINT32_MAX;
}

inline BVNodeId simplify_sdiv_neg1_ite_bv(const BVContext& ctx, BVNodeId cond,
                                          BVNodeId t_val, BVNodeId f_val, uint32_t w) noexcept {
    const auto& ns = ctx.nodes();
    if (w <= 1 || (ns[f_val].op != BVOp::SDiv && ns[f_val].op != BVOp::SRem)) return UINT32_MAX;
    const uint64_t neg1 = (w >= 64) ? ~0ULL : ((uint64_t{1} << w) - 1ULL);
    const BVNode& nf = ns[f_val];
    if (!bv_is_eq_const(ctx, cond, nf.b, neg1)) return UINT32_MAX;
    const BVNode& nt = ns[t_val];
    const bool is_neg_a = (nt.op == BVOp::Neg && nt.a == nf.a) ||
                          (nt.op == BVOp::Sub && ns[nt.a].op == BVOp::Const && ns[nt.a].imm == 0 && nt.b == nf.a);
    if (nf.op == BVOp::SDiv && is_neg_a) return f_val;
    if (nf.op == BVOp::SRem && nt.op == BVOp::Const && nt.imm == 0) return f_val;
    return UINT32_MAX;
}

} // namespace brass::verify
