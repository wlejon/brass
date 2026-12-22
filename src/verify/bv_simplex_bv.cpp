#include "bv_simplex_internal.hpp"
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace brass::verify {

using namespace simplex_detail;

namespace {

struct AffineExpr {
    i128 constant = 0;
    std::vector<std::pair<uint32_t, i128>> coeffs; // var_idx -> coeff
    i128 smin = 0;
    i128 smax = 0;
};

bool add_affine(const AffineExpr& a, const AffineExpr& b, bool sub, AffineExpr& out) {
    out.constant = sub ? (a.constant - b.constant) : (a.constant + b.constant);
    if (!in_mag_bound(out.constant, kMaxRatMag / 8)) return false;
    out.coeffs = a.coeffs;
    for (auto [v, c] : b.coeffs) {
        i128 sc = sub ? -c : c;
        bool merged = false;
        for (auto& kv : out.coeffs) {
            if (kv.first == v) {
                kv.second += sc;
                if (!in_mag_bound(kv.second, kMaxRatMag / 8)) return false;
                merged = true;
                break;
            }
        }
        if (!merged) out.coeffs.push_back({v, sc});
    }
    out.coeffs.erase(std::remove_if(out.coeffs.begin(), out.coeffs.end(),
                                    [](const auto& kv) { return kv.second == 0; }),
                     out.coeffs.end());
    out.smin = sub ? (a.smin - b.smax) : (a.smin + b.smin);
    out.smax = sub ? (a.smax - b.smin) : (a.smax + b.smax);
    return true;
}

bool bv_bounds_for_width(uint32_t w, bool is_unsigned, i128& out_lo, i128& out_hi) noexcept {
    if (w == 0 || w > 62) return false;
    if (is_unsigned) {
        out_lo = 0;
        out_hi = (static_cast<i128>(1) << w) - 1;
    } else {
        out_lo = -(static_cast<i128>(1) << (w - 1));
        out_hi = (static_cast<i128>(1) << (w - 1)) - 1;
    }
    return true;
}

SolveOutcome solve_linear_bv_simplex_impl(
    const BVContext& ctx,
    BVNodeId bad_cond,
    bool verify_cert,
    LiaProofCheckResult* out_check,
    std::pair<uint64_t, uint64_t>* out_proof_hash
) {
    SolveOutcome out;
    const auto& nodes = ctx.nodes();
    if (bad_cond >= nodes.size() || nodes[bad_cond].width != 1) return out;
    if (ctx.vars().empty()) return out;

    for (const auto& v : ctx.vars()) {
        if (v.is_float || v.width == 0) return out;
    }

    std::vector<bool> var_seen(ctx.vars().size(), false);
    std::vector<bool> var_unsigned(ctx.vars().size(), false);
    std::vector<bool> var_signed(ctx.vars().size(), false);
    std::vector<uint32_t> var_width(ctx.vars().size(), 0);

    std::unordered_map<BVNodeId, AffineExpr> memo;
    auto extract_affine = [&](auto& self, BVNodeId id, AffineExpr& out_af) -> bool {
        if (id >= nodes.size()) return false;
        auto it = memo.find(id);
        if (it != memo.end()) { out_af = it->second; return true; }

        const BVNode& n = nodes[id];
        if (n.width == 0 || n.width > 64) return false;

        if (n.op == BVOp::Var) {
            uint32_t vi = static_cast<uint32_t>(n.imm);
            if (n.width > 62) return false;
            var_seen[vi] = true;
            var_signed[vi] = true;
            var_width[vi] = n.width;
            i128 smin_w = -(static_cast<i128>(1) << (n.width - 1));
            i128 smax_w = (static_cast<i128>(1) << (n.width - 1)) - 1;
            out_af = {0, {{vi, 1}}, smin_w, smax_w};
            memo.emplace(id, out_af);
            return true;
        }
        if (n.op == BVOp::Const) {
            int64_t sv = (n.width == 64) ? static_cast<int64_t>(n.imm)
                                         : sign_extend_bits(n.imm, n.width);
            if (sv < -(1LL << 61) || sv > (1LL << 61)) return false;
            out_af = {sv, {}, sv, sv};
            memo.emplace(id, out_af);
            return true;
        }
        if (n.op == BVOp::SExt) {
            if (n.a >= nodes.size() || n.width < nodes[n.a].width) return false;
            if (!self(self, n.a, out_af)) return false;
            if (nodes[n.a].op == BVOp::Var) {
                var_signed[static_cast<size_t>(nodes[n.a].imm)] = true;
            }
            memo.emplace(id, out_af);
            return true;
        }
        if (n.op == BVOp::ZExt) {
            if (n.a >= nodes.size()) return false;
            if (nodes[n.a].op == BVOp::Var) {
                uint32_t vi = static_cast<uint32_t>(nodes[n.a].imm);
                // Strictly widen by >= 1 bit so the zero-extended unsigned range
                // [0, 2^a_width - 1] fits inside signed n.width-bit arithmetic
                // [-2^(n.width - 1), 2^(n.width - 1) - 1] without sign wraparound!
                if (nodes[n.a].width == 0 || nodes[n.a].width > 61 ||
                    n.width <= nodes[n.a].width) {
                    return false;
                }
                var_seen[vi] = true;
                var_unsigned[vi] = true;
                var_width[vi] = nodes[n.a].width;
                i128 uhi = (static_cast<i128>(1) << nodes[n.a].width) - 1;
                out_af = {0, {{vi, 1}}, 0, uhi};
                memo.emplace(id, out_af);
                return true;
            }
            return false;
        }
        if (n.op == BVOp::Neg) {
            if (n.a >= nodes.size() || nodes[n.a].width != n.width) return false;
            AffineExpr a;
            if (!self(self, n.a, a)) return false;
            AffineExpr zero{0, {}, 0, 0};
            if (!add_affine(zero, a, true, out_af)) return false;
            if (n.width >= 64) {
                i128 lim = static_cast<i128>(1) << 62;
                if (out_af.smin < -lim || out_af.smax > lim) return false;
            } else {
                i128 wlo = -(static_cast<i128>(1) << (n.width - 1));
                i128 whi = (static_cast<i128>(1) << (n.width - 1)) - 1;
                if (out_af.smin < wlo || out_af.smax > whi) return false;
            }
            memo.emplace(id, out_af);
            return true;
        }
        if (n.op == BVOp::Add || n.op == BVOp::Sub) {
            if (n.a >= nodes.size() || n.b >= nodes.size() ||
                nodes[n.a].width != n.width || nodes[n.b].width != n.width) {
                return false;
            }
            AffineExpr a, b;
            if (!self(self, n.a, a) || !self(self, n.b, b)) return false;
            if (!add_affine(a, b, n.op == BVOp::Sub, out_af)) return false;
            if (n.width >= 64) {
                i128 lim = static_cast<i128>(1) << 62;
                if (out_af.smin < -lim || out_af.smax > lim) return false;
            } else {
                i128 wlo = -(static_cast<i128>(1) << (n.width - 1));
                i128 whi = (static_cast<i128>(1) << (n.width - 1)) - 1;
                if (out_af.smin < wlo || out_af.smax > whi) return false;
            }
            memo.emplace(id, out_af);
            return true;
        }
        if (n.op == BVOp::Mul) {
            if (n.a >= nodes.size() || n.b >= nodes.size() ||
                nodes[n.a].width != n.width || nodes[n.b].width != n.width) {
                return false;
            }
            AffineExpr a, b;
            if (!self(self, n.a, a) || !self(self, n.b, b)) return false;
            if (!a.coeffs.empty() && !b.coeffs.empty()) return false;
            const AffineExpr& cst = a.coeffs.empty() ? a : b;
            const AffineExpr& lin = a.coeffs.empty() ? b : a;
            i128 k = cst.constant;
            out_af.constant = lin.constant * k;
            if (!in_mag_bound(out_af.constant, kMaxRatMag / 8)) return false;
            if (k != 0) {
                for (auto [v, c] : lin.coeffs) {
                    i128 nc = c * k;
                    if (!in_mag_bound(nc, kMaxRatMag / 8)) return false;
                    out_af.coeffs.push_back({v, nc});
                }
            }
            if (k >= 0) {
                out_af.smin = lin.smin * k;
                out_af.smax = lin.smax * k;
            } else {
                out_af.smin = lin.smax * k;
                out_af.smax = lin.smin * k;
            }
            if (n.width >= 64) {
                i128 lim = static_cast<i128>(1) << 62;
                if (out_af.smin < -lim || out_af.smax > lim) return false;
            } else {
                i128 wlo = -(static_cast<i128>(1) << (n.width - 1));
                i128 whi = (static_cast<i128>(1) << (n.width - 1)) - 1;
                if (out_af.smin < wlo || out_af.smax > whi) return false;
            }
            memo.emplace(id, out_af);
            return true;
        }
        if (n.op == BVOp::Shl && n.a < nodes.size() && n.b < nodes.size() &&
            nodes[n.a].width == n.width && nodes[n.b].op == BVOp::Const) {
            uint64_t sh = nodes[n.b].imm;
            if (sh < 32 && sh < n.width) {
                AffineExpr a;
                if (!self(self, n.a, a)) return false;
                i128 k = static_cast<i128>(1) << sh;
                out_af.constant = a.constant * k;
                if (!in_mag_bound(out_af.constant, kMaxRatMag / 8)) return false;
                for (auto [v, c] : a.coeffs) {
                    i128 nc = c * k;
                    if (!in_mag_bound(nc, kMaxRatMag / 8)) return false;
                    out_af.coeffs.push_back({v, nc});
                }
                out_af.smin = a.smin * k;
                out_af.smax = a.smax * k;
                if (n.width >= 64) {
                    i128 lim = static_cast<i128>(1) << 62;
                    if (out_af.smin < -lim || out_af.smax > lim) return false;
                } else {
                    i128 wlo = -(static_cast<i128>(1) << (n.width - 1));
                    i128 whi = (static_cast<i128>(1) << (n.width - 1)) - 1;
                    if (out_af.smin < wlo || out_af.smax > whi) return false;
                }
                memo.emplace(id, out_af);
                return true;
            }
            return false;
        }
        return false;
    };

    struct LinearConstraint {
        bool is_eq = false;
        std::vector<std::pair<uint32_t, int64_t>> terms; // <= rhs
        int64_t rhs = 0;
    };
    std::vector<LinearConstraint> lcs;

    std::vector<BVNodeId> stk = {bad_cond};
    while (!stk.empty()) {
        BVNodeId u = stk.back();
        stk.pop_back();
        const BVNode& n = nodes[u];
        if (n.op == BVOp::And && n.width == 1) {
            if (n.a >= nodes.size() || n.b >= nodes.size() ||
                nodes[n.a].width != 1 || nodes[n.b].width != 1) {
                return out;
            }
            stk.push_back(n.a);
            stk.push_back(n.b);
            continue;
        }

        BVOp cmp_op = n.op;
        BVNodeId lhs_id = n.a, rhs_id = n.b;
        bool negated = false;
        if (n.op == BVOp::Not && n.width == 1 && n.a < nodes.size() && nodes[n.a].width == 1) {
            const BVNode& inner = nodes[n.a];
            if (inner.op == BVOp::Eq || inner.op == BVOp::Ne ||
                inner.op == BVOp::Slt || inner.op == BVOp::Sle ||
                inner.op == BVOp::Sgt || inner.op == BVOp::Sge) {
                negated = true;
                cmp_op = inner.op;
                lhs_id = inner.a;
                rhs_id = inner.b;
            } else {
                return out;
            }
        }
        if (negated) {
            switch (cmp_op) {
                case BVOp::Ne: cmp_op = BVOp::Eq; break;
                case BVOp::Slt: cmp_op = BVOp::Sge; break;
                case BVOp::Sle: cmp_op = BVOp::Sgt; break;
                case BVOp::Sgt: cmp_op = BVOp::Sle; break;
                case BVOp::Sge: cmp_op = BVOp::Slt; break;
                default: return out;
            }
        }

        if (cmp_op != BVOp::Eq && cmp_op != BVOp::Slt && cmp_op != BVOp::Sle &&
            cmp_op != BVOp::Sgt && cmp_op != BVOp::Sge) {
            return out;
        }

        if (lhs_id >= nodes.size() || rhs_id >= nodes.size() ||
            nodes[lhs_id].width != nodes[rhs_id].width) {
            return out;
        }

        AffineExpr la, ra, diff;
        if (!extract_affine(extract_affine, lhs_id, la) ||
            !extract_affine(extract_affine, rhs_id, ra) ||
            !add_affine(la, ra, true, diff)) {
            return out;
        }

        LinearConstraint lc;
        auto to_i64 = [](i128 x, int64_t& dst) {
            if (!in_mag_bound(x, kMaxRatMag)) return false;
            dst = static_cast<int64_t>(x);
            return true;
        };
        if (cmp_op == BVOp::Eq) {
            lc.is_eq = true;
            if (!to_i64(-diff.constant, lc.rhs)) return out;
            for (auto [v, c] : diff.coeffs) {
                int64_t ic = 0;
                if (!to_i64(c, ic)) return out;
                lc.terms.push_back({v, ic});
            }
        } else if (cmp_op == BVOp::Sle || cmp_op == BVOp::Slt) {
            i128 r = -diff.constant - (cmp_op == BVOp::Slt ? 1 : 0);
            if (!to_i64(r, lc.rhs)) return out;
            for (auto [v, c] : diff.coeffs) {
                int64_t ic = 0;
                if (!to_i64(c, ic)) return out;
                lc.terms.push_back({v, ic});
            }
        } else {
            i128 r = diff.constant - (cmp_op == BVOp::Sgt ? 1 : 0);
            if (!to_i64(r, lc.rhs)) return out;
            for (auto [v, c] : diff.coeffs) {
                int64_t ic = 0;
                if (!to_i64(-c, ic)) return out;
                lc.terms.push_back({v, ic});
            }
        }
        lcs.push_back(std::move(lc));
    }

    if (lcs.empty()) return out;

    LraSimplex simp;
    std::vector<uint32_t> svars(ctx.vars().size(), UINT32_MAX);
    for (size_t vi = 0; vi < ctx.vars().size(); ++vi) {
        if (!var_seen[vi]) continue;
        if (var_unsigned[vi] && var_signed[vi]) return out;
        i128 vlo = 0, vhi = 0;
        if (!bv_bounds_for_width(var_width[vi], var_unsigned[vi], vlo, vhi)) return out;
        if (!in_mag_bound(vlo, kMaxRatMag) || !in_mag_bound(vhi, kMaxRatMag)) return out;
        svars[vi] = simp.add_var(true, static_cast<int64_t>(vlo), true, static_cast<int64_t>(vhi), true);
    }

    for (const auto& lc : lcs) {
        std::vector<std::pair<uint32_t, int64_t>> mapped;
        mapped.reserve(lc.terms.size());
        for (auto [v, c] : lc.terms) mapped.push_back({svars[v], c});
        bool ok = lc.is_eq ? simp.add_linear_eq(mapped, lc.rhs) : simp.add_linear_le(mapped, lc.rhs);
        if (!ok) return out;
    }

    if (verify_cert) {
        LiaProofNode proof;
        SimplexStatus st = simp.check_lia_certified(proof, 512);
        if (st == SimplexStatus::Unsat) {
            LiaProofCheckResult chk = verify_lia_proof(simp.problem_spec(), proof);
            if (out_check) *out_check = chk;
            if (chk.valid) {
                if (out_proof_hash) *out_proof_hash = hash_lia_proof(simp.problem_spec(), proof);
                out.status = SolveOutcome::Unsat;
            }
            return out;
        }
        if (st == SimplexStatus::Sat) {
            std::vector<uint64_t> model(ctx.vars().size(), 0);
            for (size_t vi = 0; vi < ctx.vars().size(); ++vi) {
                if (svars[vi] == UINT32_MAX) continue;
                model[vi] = static_cast<uint64_t>(simp.get_int_value(svars[vi])) &
                            width_mask(ctx.vars()[vi].width);
            }
            if (ctx.eval_concrete(bad_cond, model) != 0) {
                out.status = SolveOutcome::Sat;
                out.model = std::move(model);
                return out;
            }
        }
        return out;
    }

    SimplexStatus st = simp.check_lia(512);
    if (st == SimplexStatus::Unsat) {
        out.status = SolveOutcome::Unsat;
        return out;
    }
    if (st == SimplexStatus::Sat) {
        std::vector<uint64_t> model(ctx.vars().size(), 0);
        for (size_t vi = 0; vi < ctx.vars().size(); ++vi) {
            if (svars[vi] == UINT32_MAX) continue;
            model[vi] = static_cast<uint64_t>(simp.get_int_value(svars[vi])) &
                        width_mask(ctx.vars()[vi].width);
        }
        if (ctx.eval_concrete(bad_cond, model) != 0) {
            out.status = SolveOutcome::Sat;
            out.model = std::move(model);
            return out;
        }
    }
    return out;
}

} // namespace

SolveOutcome solve_linear_bv_simplex(const BVContext& ctx, BVNodeId bad_cond) {
    return solve_linear_bv_simplex_impl(ctx, bad_cond, false, nullptr, nullptr);
}

SolveOutcome solve_linear_bv_simplex_certified(
    const BVContext& ctx,
    BVNodeId bad_cond,
    LiaProofCheckResult* out_check,
    std::pair<uint64_t, uint64_t>* out_proof_hash
) {
    return solve_linear_bv_simplex_impl(ctx, bad_cond, true, out_check, out_proof_hash);
}

} // namespace brass::verify
