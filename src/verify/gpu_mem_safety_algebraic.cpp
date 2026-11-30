#include "gpu_mem_safety_internal.hpp"
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brass::verify {

namespace {

struct AlgebraicCtx {
    BVNodeId light_domain = 0;
    BVNodeId guard_domain = 0;
    BVNodeId active = 0;
    const std::unordered_map<BVNodeId, uint64_t>* umin_map = nullptr;
    const std::unordered_map<BVNodeId, uint64_t>* umax_map = nullptr;
    const std::vector<DivConstraint>* div_pairs = nullptr;
    uint32_t max_conflicts = 4000;
};

bool solve_unsat_staged(
    BVContext& ctx,
    const AlgebraicCtx& ac,
    BVNodeId bad_pred) {
    if (bv_node(ctx, bad_pred).op == BVOp::Const && bv_node(ctx, bad_pred).imm == 0) {
        return true;
    }
    SolveOutcome o = solve_nonzero(
        ctx, bv_bin(ctx, BVOp::And, 1, ac.light_domain, bad_pred), ac.max_conflicts);
    if (o.status == SolveOutcome::Unsat) return true;
    if (o.status == SolveOutcome::Sat && ac.guard_domain != ac.light_domain) {
        o = solve_nonzero(
            ctx, bv_bin(ctx, BVOp::And, 1, ac.guard_domain, bad_pred), ac.max_conflicts);
        if (o.status == SolveOutcome::Unsat) return true;
    }
    if (o.status == SolveOutcome::Sat && ac.active != ac.guard_domain) {
        o = solve_nonzero(
            ctx, bv_bin(ctx, BVOp::And, 1, ac.active, bad_pred), ac.max_conflicts);
        if (o.status == SolveOutcome::Unsat) return true;
    }
    return false;
}

bool contains_div_or_rem(const BVContext& ctx, BVNodeId node, int depth = 0) {
    if (depth > 8 || node >= ctx.nodes().size()) return false;
    const BVNode& n = bv_node(ctx, node);
    if (n.op == BVOp::UDiv || n.op == BVOp::URem || n.op == BVOp::SDiv || n.op == BVOp::SRem) {
        return true;
    }
    if (contains_div_or_rem(ctx, n.a, depth + 1)) return true;
    if (n.op == BVOp::ZExt || n.op == BVOp::SExt || n.op == BVOp::Extract ||
        n.op == BVOp::Not || n.op == BVOp::Neg) {
        return false;
    }
    if (contains_div_or_rem(ctx, n.b, depth + 1)) return true;
    return n.op == BVOp::Ite && contains_div_or_rem(ctx, n.c, depth + 1);
}

bool is_proven_nonzero_32(BVContext& ctx, const AlgebraicCtx& ac, BVNodeId f) {
    if (ac.umin_map && ac.umax_map &&
        eval_umin_32(ctx, f, *ac.umin_map, *ac.umax_map) > 0) {
        return true;
    }
    BVNodeId eq0 = bv_bin(ctx, BVOp::Eq, 1, f, bv_const(ctx, 32, 0));
    return solve_unsat_staged(ctx, ac, eq0);
}

bool is_proven_nonneg_32(BVContext& ctx, const AlgebraicCtx& ac, BVNodeId v) {
    if (ac.umax_map && eval_umax_32(ctx, v, *ac.umax_map) < 0x80000000ULL) {
        return true;
    }
    if (!contains_div_or_rem(ctx, v)) {
        BVNodeId neg = bv_bin(ctx, BVOp::Slt, 1, v, bv_const(ctx, 32, 0));
        return solve_unsat_staged(ctx, ac, neg);
    }
    return false;
}

bool prove_all_nonzero(BVContext& ctx, const AlgebraicCtx& ac, const std::vector<BVNodeId>& factors) {
    for (BVNodeId f : factors) {
        if (!is_proven_nonzero_32(ctx, ac, f)) return false;
    }
    return true;
}

bool match_add_terms_multiset(
    const BVContext& ctx,
    BVNodeId lhs,
    const std::vector<BVNodeId>& terms) {
    if (terms.size() == 1 && lhs == terms[0]) return true;
    std::vector<BVNodeId> lhs_terms;
    flatten_add32_into(ctx, lhs, lhs_terms);
    if (lhs_terms.size() != terms.size()) return false;
    std::vector<BVNodeId> rem = lhs_terms;
    for (BVNodeId t : terms) {
        auto it = std::find(rem.begin(), rem.end(), t);
        if (it == rem.end()) return false;
        rem.erase(it);
    }
    return true;
}

bool guard_implies_terms_lt_factors(
    BVContext& ctx,
    const AlgebraicCtx& ac,
    const std::vector<BVNodeId>& terms,
    bool from_add64,
    const std::vector<BVNodeId>& factors) {
    if (terms.empty()) return false;
    std::unordered_map<BVNodeId, uint64_t> local_ub;
    const auto& umax_map = ac.umax_map ? *ac.umax_map : local_ub;

    uint64_t terms_sum_ub = 0;
    bool terms_ub_known = true;
    for (BVNodeId t : terms) {
        uint64_t tub = eval_umax_32(ctx, t, umax_map);
        if (terms_sum_ub > 0xFFFFFFFFULL - tub) {
            terms_ub_known = false;
            break;
        }
        terms_sum_ub += tub;
    }
    if (from_add64 && terms.size() > 1 && !terms_ub_known) {
        return false;
    }

    uint64_t prod_ub = 1;
    for (BVNodeId f : factors) {
        uint64_t fub = eval_umax_32(ctx, f, umax_map);
        if (fub > 0 && prod_ub > 0xFFFFFFFFULL / fub) return false;
        prod_ub *= std::max<uint64_t>(1, fub);
    }
    BVNodeId sum32 = (terms.size() == 1) ? terms[0] : sum_terms_32(ctx, terms);
    const bool terms_nonneg = (terms_ub_known && terms_sum_ub < 0x80000000ULL) ||
        is_proven_nonneg_32(ctx, ac, sum32);
    const bool allow_signed = (prod_ub < 0x80000000ULL) && terms_nonneg;

    std::vector<BVNodeId> work = {ac.guard_domain};
    std::unordered_set<BVNodeId> seen;
    while (!work.empty() && seen.size() < 1024) {
        BVNodeId cur = work.back();
        work.pop_back();
        if (cur >= ctx.nodes().size() || !seen.insert(cur).second) continue;
        const BVNode& n = bv_node(ctx, cur);
        if (n.op == BVOp::And) {
            work.push_back(n.a);
            work.push_back(n.b);
        } else if ((n.op == BVOp::Ult && match_add_terms_multiset(ctx, n.a, terms) && match_factors_multiset(ctx, n.b, factors)) ||
                   (n.op == BVOp::Ugt && match_add_terms_multiset(ctx, n.b, terms) && match_factors_multiset(ctx, n.a, factors))) {
            return true;
        } else if (allow_signed &&
                   ((n.op == BVOp::Slt && match_add_terms_multiset(ctx, n.a, terms) && match_factors_multiset(ctx, n.b, factors)) ||
                    (n.op == BVOp::Sgt && match_add_terms_multiset(ctx, n.b, terms) && match_factors_multiset(ctx, n.a, factors)))) {
            return true;
        } else if (n.op == BVOp::Not && n.a < ctx.nodes().size()) {
            const BVNode& in = bv_node(ctx, n.a);
            if ((in.op == BVOp::Uge && match_add_terms_multiset(ctx, in.a, terms) && match_factors_multiset(ctx, in.b, factors)) ||
                (in.op == BVOp::Ule && match_add_terms_multiset(ctx, in.b, terms) && match_factors_multiset(ctx, in.a, factors))) {
                return true;
            }
            if (allow_signed &&
                ((in.op == BVOp::Sge && match_add_terms_multiset(ctx, in.a, terms) && match_factors_multiset(ctx, in.b, factors)) ||
                 (in.op == BVOp::Sle && match_add_terms_multiset(ctx, in.b, terms) && match_factors_multiset(ctx, in.a, factors)))) {
                return true;
            }
        }
    }
    return false;
}

BVNodeId build_factors_prod_64(BVContext& ctx, const std::vector<BVNodeId>& factors) {
    if (factors.empty()) return bv_const(ctx, 64, 1);
    BVNodeId acc = bv_ext(ctx, false, 64, factors[0]);
    for (size_t i = 1; i < factors.size(); ++i) {
        acc = gpu_mul_or_shl(ctx, 64, acc, bv_ext(ctx, false, 64, factors[i]));
    }
    return acc;
}

bool match_euclid_rem_32(BVContext& ctx, const AlgebraicCtx& ac, BVNodeId expr, BVNodeId& out_denom) {
    if (expr >= ctx.nodes().size()) return false;
    const BVNode& en = bv_node(ctx, expr);
    if (en.op == BVOp::URem) {
        out_denom = en.b;
        return true;
    }
    if (en.op == BVOp::SRem) {
        out_denom = en.b;
        return is_proven_nonneg_32(ctx, ac, en.a) && is_proven_nonneg_32(ctx, ac, en.b);
    }
    if (en.op == BVOp::Ite && en.a < ctx.nodes().size() && en.c < ctx.nodes().size() &&
        bv_node(ctx, en.a).op == BVOp::Eq) {
        const BVNode& eqn = bv_node(ctx, en.a);
        BVNodeId inner_d = 0;
        if (match_euclid_rem_32(ctx, ac, en.c, inner_d)) {
            const bool zero_g =
                (eqn.a == inner_d && bv_node(ctx, eqn.b).op == BVOp::Const && bv_node(ctx, eqn.b).imm == 0) ||
                (eqn.b == inner_d && bv_node(ctx, eqn.a).op == BVOp::Const && bv_node(ctx, eqn.a).imm == 0);
            if (zero_g) {
                out_denom = inner_d;
                return true;
            }
        }
    }

    BVNodeId a = 0;
    BVNodeId p = 0;
    if (en.op == BVOp::Sub) {
        a = en.a;
        p = en.b;
    } else if (en.op == BVOp::Add) {
        if (bv_node(ctx, en.b).op == BVOp::Neg) {
            a = en.a;
            p = bv_node(ctx, en.b).a;
        } else if (bv_node(ctx, en.a).op == BVOp::Neg) {
            a = en.b;
            p = bv_node(ctx, en.a).a;
        } else {
            return false;
        }
    } else {
        return false;
    }

    const BVNode& pn = bv_node(ctx, p);
    BVNodeId q = 0;
    BVNodeId d = 0;
    auto check_qd = [&](BVNodeId cand_q, BVNodeId cand_d) -> bool {
        if (cand_q >= ctx.nodes().size()) return false;
        const BVNode& qn = bv_node(ctx, cand_q);
        if (qn.op == BVOp::UDiv && qn.a == a && qn.b == cand_d) {
            q = cand_q;
            d = cand_d;
            return true;
        }
        if (qn.op == BVOp::SDiv && qn.a == a && qn.b == cand_d &&
            is_proven_nonneg_32(ctx, ac, a) && is_proven_nonneg_32(ctx, ac, cand_d)) {
            q = cand_q;
            d = cand_d;
            return true;
        }
        if (qn.op == BVOp::LShr && qn.a == a && qn.b < ctx.nodes().size() &&
            bv_node(ctx, qn.b).op == BVOp::Const && bv_node(ctx, qn.b).imm > 0 &&
            bv_node(ctx, qn.b).imm < 31 && bv_node(ctx, cand_d).op == BVOp::Const &&
            bv_node(ctx, cand_d).imm == (1ULL << bv_node(ctx, qn.b).imm)) {
            q = cand_q;
            d = cand_d;
            return true;
        }
        return false;
    };

    if (pn.op == BVOp::Mul) {
        if (check_qd(pn.a, pn.b) || check_qd(pn.b, pn.a)) {
            out_denom = d;
            return true;
        }
    } else if (pn.op == BVOp::Shl && pn.b < ctx.nodes().size() &&
               bv_node(ctx, pn.b).op == BVOp::Const && bv_node(ctx, pn.b).imm > 0 &&
               bv_node(ctx, pn.b).imm < 31) {
        uint64_t sh = bv_node(ctx, pn.b).imm;
        BVNodeId qn_id = pn.a;
        const BVNode& qn = bv_node(ctx, qn_id);
        if (qn.op == BVOp::LShr && qn.a == a && qn.b < ctx.nodes().size() &&
            bv_node(ctx, qn.b).op == BVOp::Const && bv_node(ctx, qn.b).imm == sh) {
            out_denom = bv_const(ctx, 32, 1ULL << sh);
            return true;
        }
    }
    return false;
}

bool unpack_signed_cmp(const BVContext& ctx, BVNodeId cond, BVOp& out_op, BVNodeId& out_a, BVNodeId& out_b) {
    if (cond >= ctx.nodes().size()) return false;
    const BVNode& cn = bv_node(ctx, cond);
    auto flip_op = [](BVOp op) -> BVOp {
        switch (op) {
        case BVOp::Slt: return BVOp::Sge;
        case BVOp::Sle: return BVOp::Sgt;
        case BVOp::Sgt: return BVOp::Sle;
        case BVOp::Sge: return BVOp::Slt;
        default: return op;
        }
    };
    if (cn.op == BVOp::Slt || cn.op == BVOp::Sle || cn.op == BVOp::Sgt || cn.op == BVOp::Sge) {
        out_op = cn.op;
        out_a = cn.a;
        out_b = cn.b;
        return true;
    }
    if (cn.op == BVOp::Not && cn.a < ctx.nodes().size()) {
        const BVNode& in = bv_node(ctx, cn.a);
        if (in.op == BVOp::Slt || in.op == BVOp::Sle || in.op == BVOp::Sgt || in.op == BVOp::Sge) {
            out_op = flip_op(in.op);
            out_a = in.a;
            out_b = in.b;
            return true;
        }
    }
    return false;
}

bool match_smin_pair(const BVContext& ctx, BVNodeId node, BVNodeId& out_x, BVNodeId& out_y) {
    if (node >= ctx.nodes().size()) return false;
    const BVNode& n = bv_node(ctx, node);
    if (n.op != BVOp::Ite) return false;
    BVOp op{};
    BVNodeId a = 0, b = 0;
    if (!unpack_signed_cmp(ctx, n.a, op, a, b)) return false;
    const BVNodeId t = n.b;
    const BVNodeId f = n.c;
    if ((op == BVOp::Slt || op == BVOp::Sle) &&
        ((a == t && b == f) || false)) {
        out_x = t;
        out_y = f;
        return true;
    }
    if ((op == BVOp::Sgt || op == BVOp::Sge) && (a == f && b == t)) {
        out_x = t;
        out_y = f;
        return true;
    }
    return false;
}

bool match_smax_pair(const BVContext& ctx, BVNodeId node, BVNodeId& out_x, BVNodeId& out_y) {
    if (node >= ctx.nodes().size()) return false;
    const BVNode& n = bv_node(ctx, node);
    if (n.op != BVOp::Ite) return false;
    BVOp op{};
    BVNodeId a = 0, b = 0;
    if (!unpack_signed_cmp(ctx, n.a, op, a, b)) return false;
    const BVNodeId t = n.b;
    const BVNodeId f = n.c;
    if ((op == BVOp::Slt || op == BVOp::Sle) && (a == f && b == t)) {
        out_x = t;
        out_y = f;
        return true;
    }
    if ((op == BVOp::Sgt || op == BVOp::Sge) && (a == t && b == f)) {
        out_x = t;
        out_y = f;
        return true;
    }
    return false;
}

bool is_nonneg_const_32(const BVContext& ctx, BVNodeId id) {
    if (id >= ctx.nodes().size()) return false;
    const BVNode& n = bv_node(ctx, id);
    return n.op == BVOp::Const && static_cast<int32_t>(static_cast<uint32_t>(n.imm)) >= 0;
}

bool is_smax_nonneg_32(BVContext& ctx, const AlgebraicCtx& ac, BVNodeId expr) {
    if (is_proven_nonneg_32(ctx, ac, expr)) return true;
    BVNodeId a = 0, b = 0;
    return match_smax_pair(ctx, expr, a, b) && (is_nonneg_const_32(ctx, a) || is_nonneg_const_32(ctx, b));
}

bool try_prove_signed_clamp_lt(BVContext& ctx, const AlgebraicCtx& ac, BVNodeId expr, BVNodeId D) {
    auto check_hi = [&](BVNodeId hi) -> bool {
        if (contains_div_or_rem(ctx, hi)) return false;
        BVNodeId neg_hi = bv_bin(ctx, BVOp::Slt, 1, hi, bv_const(ctx, 32, 0));
        if (!solve_unsat_staged(ctx, ac, neg_hi)) return false;
        return solve_unsat_staged(ctx, ac, bv_bin(ctx, BVOp::Uge, 1, hi, D));
    };

    BVNodeId x = 0, y = 0;
    if (match_smin_pair(ctx, expr, x, y)) {
        if (is_smax_nonneg_32(ctx, ac, x) && check_hi(y)) return true;
        if (is_smax_nonneg_32(ctx, ac, y) && check_hi(x)) return true;
    }
    if (match_smax_pair(ctx, expr, x, y)) {
        auto check_smax_smin = [&](BVNodeId inner, BVNodeId lo) -> bool {
            if (!is_nonneg_const_32(ctx, lo)) return false;
            BVNodeId sx = 0, sy = 0;
            if (!match_smin_pair(ctx, inner, sx, sy)) return false;
            return check_hi(sy) || check_hi(sx);
        };
        if (check_smax_smin(x, y) || check_smax_smin(y, x)) return true;
    }
    return false;
}

bool prove_via_rem_ub(
    BVContext& ctx,
    const AlgebraicCtx& ac,
    const std::vector<BVNodeId>& terms,
    const std::vector<BVNodeId>& factors) {
    bool saw_urem = false;
    std::vector<BVNodeId> ub_terms64;
    ub_terms64.reserve(terms.size());
    for (BVNodeId t : terms) {
        Monomial tm;
        flatten_monomial(ctx, t, tm);
        BVNodeId rem_denom = 0;
        std::vector<BVNodeId> other_syms;
        bool bad_mult_rem = false;
        for (BVNodeId sf : tm.sym_factors) {
            BVNodeId matched_d = 0;
            if (match_euclid_rem_32(ctx, ac, sf, matched_d)) {
                if (rem_denom != 0) { bad_mult_rem = true; break; }
                rem_denom = matched_d;
            } else {
                other_syms.push_back(sf);
            }
        }
        if (bad_mult_rem) return false;
        if (rem_denom == 0) {
            if (contains_div_or_rem(ctx, t)) return false;
            ub_terms64.push_back(bv_ext(ctx, false, 64, t));
        } else {
            saw_urem = true;
            if (!is_proven_nonzero_32(ctx, ac, rem_denom)) return false;
            BVNodeId d_minus_1 = bv_bin(ctx, BVOp::Sub, 64, bv_ext(ctx, false, 64, rem_denom), bv_const(ctx, 64, 1));
            BVNodeId acc = gpu_mul_or_shl(ctx, 64, d_minus_1, bv_const(ctx, 64, tm.const_mul));
            for (BVNodeId os : other_syms) {
                acc = bv_bin(ctx, BVOp::Mul, 64, acc, bv_ext(ctx, false, 64, os));
            }
            ub_terms64.push_back(acc);
        }
    }
    if (!saw_urem) return false;
    BVNodeId sum64 = ub_terms64.empty() ? bv_const(ctx, 64, 0) : ub_terms64[0];
    for (size_t i = 1; i < ub_terms64.size(); ++i) sum64 = bv_bin(ctx, BVOp::Add, 64, sum64, ub_terms64[i]);
    BVNodeId prod64 = build_factors_prod_64(ctx, factors);
    return solve_unsat_staged(ctx, ac, bv_bin(ctx, BVOp::Uge, 1, sum64, prod64));
}

bool try_prove_terms_lt_product(
    BVContext& ctx,
    const AlgebraicCtx& ac,
    const std::vector<BVNodeId>& in_terms,
    BVNodeId single_e32,
    bool from_add64,
    bool saw_sext,
    const std::vector<BVNodeId>& factors,
    int depth) {
    if (depth > 7 || factors.empty()) return false;

    const std::vector<BVNodeId> norm_terms =
        (!from_add64 && !saw_sext && in_terms.size() >= 2)
            ? cancel_add_sub_terms_32(ctx, in_terms)
            : in_terms;
    const std::vector<BVNodeId>& terms = norm_terms;

    if (terms.empty()) {
        return prove_all_nonzero(ctx, ac, factors);
    }

    if (factors.size() == 1) {
        BVNodeId D = factors[0];
        if (from_add64 && terms.size() > 1) {
            if (saw_sext) return false;
            BVNodeId sum64 = sum_terms_64(ctx, terms);
            BVNodeId d64 = bv_ext(ctx, false, 64, D);
            if (!contains_div_or_rem(ctx, sum64) &&
                solve_unsat_staged(ctx, ac, bv_bin(ctx, BVOp::Uge, 1, sum64, d64))) {
                return true;
            }
        }
        BVNodeId expr = (terms.size() == 1) ? terms[0]
            : ((single_e32 && terms.size() == in_terms.size()) ? single_e32 : sum_terms_32(ctx, terms));
        if (terms.size() == 1 && try_prove_signed_clamp_lt(ctx, ac, expr, D)) {
            return true;
        }
        BVNodeId rem_denom = 0;
        if (match_euclid_rem_32(ctx, ac, expr, rem_denom)) {
            if (rem_denom == D && is_proven_nonzero_32(ctx, ac, rem_denom)) {
                return true;
            }
            BVNodeId bad_mod = bv_bin(ctx, BVOp::Or, 1,
                bv_bin(ctx, BVOp::Eq, 1, rem_denom, bv_const(ctx, 32, 0)),
                bv_bin(ctx, BVOp::Ugt, 1, rem_denom, D));
            if (solve_unsat_staged(ctx, ac, bad_mod)) {
                return true;
            }
        }
        if (prove_via_rem_ub(ctx, ac, terms, factors)) return true;
        if (!contains_div_or_rem(ctx, expr)) {
            if (ac.umax_map && ac.umin_map &&
                eval_umax_32(ctx, expr, *ac.umax_map) < eval_umin_32(ctx, D, *ac.umin_map, *ac.umax_map)) {
                return true;
            }
            if (solve_unsat_staged(ctx, ac, bv_bin(ctx, BVOp::Uge, 1, expr, D))) return true;
        }
    }

    if (terms.size() == 1 && bv_node(ctx, terms[0]).op == BVOp::Ite) {
        const BVNode in = bv_node(ctx, terms[0]);
        auto check_arm = [&](BVNodeId arm_cond, BVNodeId arm_val) -> bool {
            if (solve_unsat_staged(ctx, ac, arm_cond)) return true; // arm unreachable
            std::unordered_map<BVNodeId, uint64_t> sub_umin =
                ac.umin_map ? *ac.umin_map : std::unordered_map<BVNodeId, uint64_t>{};
            std::unordered_map<BVNodeId, uint64_t> sub_umax =
                ac.umax_map ? *ac.umax_map : std::unordered_map<BVNodeId, uint64_t>{};
            collect_active_bounds(ctx, arm_cond, sub_umin, sub_umax);
            AlgebraicCtx sub_ac = ac;
            sub_ac.guard_domain = bv_bin(ctx, BVOp::And, 1, ac.guard_domain, arm_cond);
            sub_ac.active = bv_bin(ctx, BVOp::And, 1, ac.active, arm_cond);
            sub_ac.umin_map = &sub_umin;
            sub_ac.umax_map = &sub_umax;
            std::vector<BVNodeId> arm_terms;
            flatten_add32_into(ctx, arm_val, arm_terms);
            return try_prove_terms_lt_product(
                ctx, sub_ac, arm_terms, arm_val, false, saw_sext, factors, depth + 1);
        };
        if (check_arm(in.a, in.b) && check_arm(bv_un(ctx, BVOp::Not, 1, in.a), in.c)) {
            return true;
        }
    }

    // Fast Euclidean UDiv/SDiv(nonneg) reduction: (x / denom) < prod(F) <==> x < denom * prod(F)
    if (terms.size() == 1) {
        const BVNode& dn = bv_node(ctx, terms[0]);
        const bool is_udiv = (dn.op == BVOp::UDiv);
        const bool is_sdiv_nn = (dn.op == BVOp::SDiv) &&
            is_proven_nonneg_32(ctx, ac, dn.a) && is_proven_nonneg_32(ctx, ac, dn.b);
        const bool is_lshr_const = (dn.op == BVOp::LShr && dn.b < ctx.nodes().size() &&
            bv_node(ctx, dn.b).op == BVOp::Const && bv_node(ctx, dn.b).imm > 0 && bv_node(ctx, dn.b).imm < 31);
        if (is_udiv || is_sdiv_nn || is_lshr_const) {
            BVNodeId x = dn.a;
            uint32_t sh = is_lshr_const ? static_cast<uint32_t>(bv_node(ctx, dn.b).imm) : 0u;
            BVNodeId denom = is_lshr_const ? bv_const(ctx, 32, 1ULL << sh) : dn.b;
            if (is_lshr_const || is_proven_nonzero_32(ctx, ac, denom)) {
                std::vector<BVNodeId> next_factors = factors;
                bool combined = false;
                for (size_t i = 0; i < next_factors.size(); ++i) {
                    const BVNode& fn = bv_node(ctx, next_factors[i]);
                    const bool match_div = ((fn.op == BVOp::UDiv || fn.op == BVOp::SDiv) && fn.b == denom);
                    const bool match_lshr = (is_lshr_const && fn.op == BVOp::LShr && fn.b < ctx.nodes().size() &&
                        bv_node(ctx, fn.b).op == BVOp::Const && bv_node(ctx, fn.b).imm == sh);
                    if ((match_div || match_lshr) && ac.div_pairs) {
                        for (const auto& dc : *ac.div_pairs) {
                            if (dc.dividend == fn.a && dc.divisor == denom) {
                                next_factors[i] = dc.dividend;
                                combined = true;
                                break;
                            }
                        }
                        if (combined) break;
                    }
                }
                if (!combined) next_factors.push_back(denom);
                std::vector<BVNodeId> x_terms;
                flatten_add32_into(ctx, x, x_terms);
                if (try_prove_terms_lt_product(
                        ctx, ac, x_terms, x, false, false, next_factors, depth + 1)) {
                    return true;
                }
            }
        }
    }

    BVNodeId check_expr = (terms.size() == 1) ? terms[0]
        : ((single_e32 && terms.size() == in_terms.size()) ? single_e32 : 0);
    if (factors.size() >= 2 && guard_implies_terms_lt_factors(ctx, ac, terms, from_add64, factors)) {
        return true;
    }

    // Inductive case: match any subset of factors F_lo
    auto try_partition = [&](const std::vector<BVNodeId>& F_lo, const std::vector<BVNodeId>& F_hi) -> bool {
        if (F_lo.empty() || F_hi.empty()) return false;
        std::vector<BVNodeId> q_parts;
        std::vector<BVNodeId> rem_terms;
        for (BVNodeId t : terms) {
            BVNodeId q = 0;
            if (match_monomial_div(ctx, t, F_lo, q)) {
                flatten_add32_into(ctx, q, q_parts);
            } else {
                rem_terms.push_back(t);
            }
        }
        if (q_parts.empty()) return false;
        if (from_add64 && saw_sext) return false;
        const bool q_add64 = from_add64 || (q_parts.size() > 1);
        if (!try_prove_terms_lt_product(
                ctx, ac, q_parts, 0, q_add64, false, F_hi, depth + 1)) {
            return false;
        }
        return try_prove_terms_lt_product(
            ctx, ac, rem_terms, 0, from_add64, saw_sext, F_lo, depth + 1);
    };

    if (factors.size() >= 3) {
        for (size_t i = 0; i < factors.size(); ++i) {
            for (size_t j = i + 1; j < factors.size(); ++j) {
                std::vector<BVNodeId> F_lo = {factors[i], factors[j]};
                std::vector<BVNodeId> F_hi;
                for (size_t k = 0; k < factors.size(); ++k) {
                    if (k != i && k != j) F_hi.push_back(factors[k]);
                }
                if (try_partition(F_lo, F_hi)) return true;
            }
        }
    }

    for (size_t i = 0; i < factors.size(); ++i) {
        std::vector<BVNodeId> F_lo = {factors[i]};
        std::vector<BVNodeId> F_hi;
        for (size_t k = 0; k < factors.size(); ++k) {
            if (k != i) F_hi.push_back(factors[k]);
        }
        if (try_partition(F_lo, F_hi)) return true;
    }

    if (factors.size() >= 2 && prove_via_rem_ub(ctx, ac, terms, factors)) {
        return true;
    }

    // Fallback when leading index is 0 (e.g. inner loop r = 0 simplifies r * cols + c -> c < rows * cols)
    for (size_t i = 0; i < factors.size(); ++i) {
        if (!is_proven_nonzero_32(ctx, ac, factors[i])) {
            continue;
        }
        std::vector<BVNodeId> F_lo;
        for (size_t k = 0; k < factors.size(); ++k) {
            if (k != i) F_lo.push_back(factors[k]);
        }
        if (try_prove_terms_lt_product(
                ctx, ac, terms, check_expr, from_add64, saw_sext, F_lo, depth + 1)) {
            return true;
        }
    }

    // Divisibility factor split: when domain guarantees P % D == 0 and D > 0, split P into {P / D, D}
    if (depth == 0 && ac.div_pairs && !ac.div_pairs->empty()) {
        for (size_t i = 0; i < factors.size(); ++i) {
            for (const auto& dc : *ac.div_pairs) {
                if (dc.dividend == factors[i] && is_proven_nonzero_32(ctx, ac, dc.divisor)) {
                    std::vector<BVNodeId> split_factors;
                    split_factors.reserve(factors.size() + 1);
                    for (size_t k = 0; k < factors.size(); ++k) {
                        if (k == i) {
                            split_factors.push_back(bv_bin(ctx, BVOp::UDiv, 32, dc.dividend, dc.divisor));
                            split_factors.push_back(dc.divisor);
                        } else {
                            split_factors.push_back(factors[k]);
                        }
                    }
                    if (try_prove_terms_lt_product(
                            ctx, ac, terms, check_expr, from_add64, saw_sext, split_factors, depth + 1)) {
                        return true;
                    }
                }
            }
        }
    }

    return false;
}

} // namespace

std::vector<uint32_t> collect_buffer_dim_params(const GpuBufferSpec& bspec, const GpuSymEnv& env) {
    std::vector<uint32_t> dims;
    const int32_t raw[3] = {bspec.length_param_index, bspec.length_param_index2, bspec.length_param_index3};
    for (int32_t idx : raw) {
        if (idx >= 0 && static_cast<size_t>(idx) < env.param_vars.size()) {
            dims.push_back(static_cast<uint32_t>(idx));
        }
    }
    return dims;
}

bool try_prove_global_access_algebraic(
    BVContext& ctx,
    BVNodeId light_domain,
    BVNodeId guard_domain,
    BVNodeId active,
    BVNodeId byte_off,
    uint32_t access_bytes,
    const GpuBufferSpec* bspec,
    const GpuSymEnv& env,
    const std::vector<DivConstraint>& div_pairs,
    uint32_t max_conflicts) {
    if (!bspec || bspec->static_byte_size > 0 || bspec->elem_offset > 0 ||
        bspec->elem_bytes == 0 || access_bytes == 0 || (access_bytes % bspec->elem_bytes) != 0) {
        return false;
    }
    std::vector<uint32_t> dims = collect_buffer_dim_params(*bspec, env);
    if (dims.empty()) return false;

    const uint32_t ratio = access_bytes / bspec->elem_bytes;
    std::vector<BVNodeId> cap_factors;
    cap_factors.reserve(dims.size() + 1);
    for (uint32_t idx : dims) {
        cap_factors.push_back(gpu_coerce_width(ctx, env.param_vars[idx], 32, false));
    }
    bool scaled_down = (ratio == 1);
    if (!scaled_down && bspec->elem_scale > 1 && (bspec->elem_scale % ratio) == 0) {
        uint32_t rem_scale = bspec->elem_scale / ratio;
        if (rem_scale > 1) cap_factors.push_back(bv_const(ctx, 32, rem_scale));
        scaled_down = true;
    } else if (bspec->elem_scale > 1) {
        cap_factors.push_back(bv_const(ctx, 32, bspec->elem_scale));
    }
    if (!scaled_down) {
        BVNodeId rconst = bv_const(ctx, 32, ratio);
        for (size_t i = 0; i < cap_factors.size() && !scaled_down; ++i) {
            const BVNode& fn = bv_node(ctx, cap_factors[i]);
            if (fn.op == BVOp::Const && (fn.imm % ratio) == 0) {
                cap_factors[i] = bv_const(ctx, 32, fn.imm / ratio);
                scaled_down = true;
            } else {
                for (const auto& dc : div_pairs) {
                    if (dc.dividend == cap_factors[i] && dc.divisor == rconst) {
                        cap_factors[i] = bv_bin(ctx, BVOp::UDiv, 32, dc.dividend, rconst);
                        scaled_down = true;
                        break;
                    }
                }
            }
        }
        if (!scaled_down) return false;
    }

    std::unordered_map<BVNodeId, uint64_t> umin_map;
    std::unordered_map<BVNodeId, uint64_t> umax_map;
    collect_active_bounds(ctx, guard_domain, umin_map, umax_map);

    std::vector<BVNodeId> terms32;
    BVNodeId single32 = 0;
    bool from_add64 = false;
    bool saw_sext = false;
    if (!peel_byte_offset_64(ctx, byte_off, access_bytes, umax_map, terms32, single32, from_add64, saw_sext)) {
        return false;
    }

    AlgebraicCtx ac{light_domain, guard_domain, active, &umin_map, &umax_map, &div_pairs, max_conflicts};
    return try_prove_terms_lt_product(
        ctx, ac, terms32, single32, from_add64, saw_sext, cap_factors, 0);
}

BVNodeId build_buffer_capacity_64(BVContext& ctx, const GpuBufferSpec& bspec, const GpuSymEnv& env) {
    if (bspec.static_byte_size > 0) {
        return bv_const(ctx, 64, bspec.static_byte_size);
    }
    std::vector<uint32_t> dims = collect_buffer_dim_params(bspec, env);
    if (dims.empty()) return 0;

    BVNodeId cap = bv_const(ctx, 64, std::max(1u, bspec.elem_scale));
    for (uint32_t idx : dims) {
        BVNodeId l64 = gpu_coerce_width(ctx, env.param_vars[idx], 64, false);
        cap = (bv_node(ctx, cap).op == BVOp::Const && bv_node(ctx, cap).imm == 1)
            ? l64
            : bv_bin(ctx, BVOp::Mul, 64, cap, l64);
    }
    if (bspec.elem_offset > 0) {
        cap = bv_bin(ctx, BVOp::Add, 64, cap, bv_const(ctx, 64, bspec.elem_offset));
    }
    return gpu_mul_or_shl(ctx, 64, cap, bv_const(ctx, 64, std::max(1u, bspec.elem_bytes)));
}

} // namespace brass::verify
