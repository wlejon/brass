#include "bv_algebra_internal.hpp"
#include <brass/verify/bv_simplex.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace brass::verify::alg_detail {
namespace {

constexpr __int128 kSafeArithLim = (static_cast<__int128>(1) << 52);
__int128 abs128(__int128 x) noexcept { return x < 0 ? -x : x; }
bool to_i64_safe(__int128 x, int64_t& out) noexcept {
    if (x < INT64_MIN + 4 || x > INT64_MAX - 4) return false;
    out = static_cast<int64_t>(x);
    return true;
}

struct AffineLin {
    __int128 c = 0;
    std::vector<std::pair<uint32_t, __int128>> terms; // LraSimplex var -> coeff
};

bool add_lin(const AffineLin& a, const AffineLin& b, bool sub, AffineLin& out) {
    out.c = sub ? (a.c - b.c) : (a.c + b.c);
    if (abs128(out.c) > kSafeArithLim) return false;
    out.terms = a.terms;
    for (auto [v, k] : b.terms) {
        __int128 sk = sub ? -k : k;
        bool merged = false;
        for (auto& kv : out.terms) {
            if (kv.first == v) {
                kv.second += sk;
                if (abs128(kv.second) > kSafeArithLim) return false;
                merged = true;
                break;
            }
        }
        if (!merged) out.terms.push_back({v, sk});
    }
    out.terms.erase(std::remove_if(out.terms.begin(), out.terms.end(),
                                   [](const auto& kv) { return kv.second == 0; }),
                    out.terms.end());
    return true;
}

// ---------------------------------------------------------------------------
// (b) Constant-Divisor SRem + Value-Ite LIA Decomposition via Dual-Simplex
// ---------------------------------------------------------------------------

} // namespace

bool branch_uses_srem_or_value_ite(const BVContext& ctx, const std::vector<SignedAtom>& branch) {
    const auto& nodes = ctx.nodes();
    std::vector<uint8_t> vis(nodes.size(), 0);
    std::vector<BVNodeId> stk;
    for (const auto& at : branch) {
        stk.push_back(at.a);
        stk.push_back(at.b);
    }
    while (!stk.empty()) {
        BVNodeId u = stk.back();
        stk.pop_back();
        if (u >= nodes.size() || vis[u]) continue;
        vis[u] = 1;
        const BVNode& n = nodes[u];
        if (n.op == BVOp::SRem || n.op == BVOp::Ite) return true;
        for (BVNodeId ch : {n.a, n.b, n.c}) {
            if (ch < nodes.size() && !vis[ch]) stk.push_back(ch);
        }
    }
    return false;
}

// Tracked aux constraint emitted during expression lowering
struct AuxChoice {
    uint32_t kind = 0; // 0 = SRem, 1 = value Ite
    BVNodeId expr_id = 0;
    BVNodeId cond_id = 0; // for Ite
    uint32_t rem_var = 0;
    uint32_t quot_var = 0;
    AffineLin arg_lin;
    int64_t div_const = 0;
};

SolveOutcome solve_srem_ite_branch_lia(
    const BVContext& ctx,
    BVNodeId bad_cond,
    const std::vector<SignedAtom>& atoms
) {
    SolveOutcome out;
    const auto& nodes = ctx.nodes();
    for (const auto& v : ctx.vars()) {
        if (v.is_float || v.width == 0) return out;
    }

    // Collect conservative explicit var bounds from `atoms` so width==64 JS inputs stay non-wrapping
    std::vector<__int128> v_lo(ctx.vars().size()), v_hi(ctx.vars().size());
    for (size_t i = 0; i < ctx.vars().size(); ++i) {
        if (!width_signed_range(ctx.vars()[i].width, v_lo[i], v_hi[i])) return out;
    }
    for (const auto& at : atoms) {
        auto update_var_bound = [&](BVNodeId vid, BVNodeId cid, BVOp op) {
            if (vid >= nodes.size() || cid >= nodes.size()) return;
            if (nodes[vid].op == BVOp::SExt || nodes[vid].op == BVOp::ZExt) {
                if (nodes[vid].op == BVOp::ZExt) return;
                vid = nodes[vid].a;
            }
            if (nodes[vid].op != BVOp::Var || nodes[cid].op != BVOp::Const) return;
            uint32_t vi = static_cast<uint32_t>(nodes[vid].imm);
            int64_t c = sign_extend_bits(nodes[cid].imm, nodes[cid].width);
            if (op == BVOp::Eq) {
                v_lo[vi] = std::max<__int128>(v_lo[vi], c);
                v_hi[vi] = std::min<__int128>(v_hi[vi], c);
            } else if (op == BVOp::Sle) {
                v_hi[vi] = std::min<__int128>(v_hi[vi], c);
            } else if (op == BVOp::Slt) {
                v_hi[vi] = std::min<__int128>(v_hi[vi], static_cast<__int128>(c) - 1);
            } else if (op == BVOp::Sge) {
                v_lo[vi] = std::max<__int128>(v_lo[vi], c);
            } else if (op == BVOp::Sgt) {
                v_lo[vi] = std::max<__int128>(v_lo[vi], static_cast<__int128>(c) + 1);
            }
        };
        update_var_bound(at.a, at.b, at.cmp);
        BVOp rev = at.cmp;
        if (at.cmp == BVOp::Slt) rev = BVOp::Sgt;
        else if (at.cmp == BVOp::Sle) rev = BVOp::Sge;
        else if (at.cmp == BVOp::Sgt) rev = BVOp::Slt;
        else if (at.cmp == BVOp::Sge) rev = BVOp::Sle;
        update_var_bound(at.b, at.a, rev);
    }

    // Build baseline Simplex with original vars bounded tightly enough to avoid wrapping
    LraSimplex base_simp;
    std::vector<uint32_t> orig_svar(ctx.vars().size(), UINT32_MAX);
    std::vector<bool> var_used(ctx.vars().size(), false);
    {
        std::vector<uint8_t> vis(nodes.size(), 0);
        std::vector<BVNodeId> stk;
        for (const auto& at : atoms) { stk.push_back(at.a); stk.push_back(at.b); }
        while (!stk.empty()) {
            BVNodeId u = stk.back(); stk.pop_back();
            if (u >= nodes.size() || vis[u]) continue;
            vis[u] = 1;
            const BVNode& n = nodes[u];
            if (n.op == BVOp::Var) var_used[static_cast<size_t>(n.imm)] = true;
            for (BVNodeId ch : {n.a, n.b, n.c}) {
                if (ch < nodes.size() && !vis[ch]) stk.push_back(ch);
            }
        }
    }
    for (size_t vi = 0; vi < ctx.vars().size(); ++vi) {
        if (!var_used[vi]) continue;
        if (v_lo[vi] > v_hi[vi]) {
            out.status = SolveOutcome::Unsat;
            return out;
        }
        // Must have bounded non-wrapping signed range (<= 2^40)
        if (v_lo[vi] < -(static_cast<__int128>(1) << 40) ||
            v_hi[vi] > (static_cast<__int128>(1) << 40)) {
            return out;
        }
        if (ctx.vars()[vi].width <= 32 &&
            (v_lo[vi] < -(static_cast<__int128>(1) << (ctx.vars()[vi].width - 2)) ||
             v_hi[vi] > (static_cast<__int128>(1) << (ctx.vars()[vi].width - 2)) - 1)) {
            // 16-bit/32-bit needs headroom so intermediate sums like x + 2*L don't wrap bitwidth
            return out;
        }
        orig_svar[vi] = base_simp.add_var(true, static_cast<int64_t>(v_lo[vi]), true,
                                         static_cast<int64_t>(v_hi[vi]), true);
    }

    // Lower atoms + split Ne & AuxChoices (SRem signs / Ite values)
    struct LinConstraint { bool is_eq = false; AffineLin le; }; // le <= 0 or == 0
    struct WorkBranch {
        std::vector<LinConstraint> csts;
        uint32_t next_atom = 0;
    };

    // Shared auxiliary table across branches via lazy on-demand map per branch?
    // Even simpler: collect all unique SRem and value-Ite nodes and eagerly add them before branching.
    struct NodeAux {
        BVNodeId id = 0;
        BVOp op = BVOp::Const;
        uint32_t aux_svar = UINT32_MAX;  // represents value of node
        uint32_t aux_qvar = UINT32_MAX;  // quotient var if SRem
        int64_t div_c = 0;
        BVNodeId inner_a = 0, inner_b = 0, inner_c = 0;
    };
    std::unordered_map<BVNodeId, NodeAux> aux_map;
    std::vector<NodeAux> aux_list;

    // Topological scan of atoms
    {
        std::vector<uint8_t> vis(nodes.size(), 0);
        std::vector<BVNodeId> post;
        auto dfs = [&](auto& self, BVNodeId u) -> void {
            if (u >= nodes.size() || vis[u]) return;
            vis[u] = 1;
            const BVNode& n = nodes[u];
            for (BVNodeId ch : {n.a, n.b, n.c}) {
                if (ch < nodes.size()) self(self, ch);
            }
            post.push_back(u);
        };
        for (const auto& at : atoms) { dfs(dfs, at.a); dfs(dfs, at.b); }
        for (BVNodeId u : post) {
            const BVNode& n = nodes[u];
            if (n.op == BVOp::SRem && n.b < nodes.size() && nodes[n.b].op == BVOp::Const) {
                int64_t dc = sign_extend_bits(nodes[n.b].imm, nodes[n.b].width);
                if (dc == 0 || dc == INT64_MIN || std::llabs(dc) > 1000000) return out;
                int64_t abs_d = std::llabs(dc);
                uint32_t qv = base_simp.add_var(true, -(1LL << 42), true, (1LL << 42), true);
                uint32_t rv = base_simp.add_var(true, -(abs_d - 1), true, abs_d - 1, true);
                NodeAux ax{u, BVOp::SRem, rv, qv, dc, n.a, n.b, 0};
                aux_map.emplace(u, ax);
                aux_list.push_back(ax);
            } else if (n.op == BVOp::Ite && n.width > 1) {
                uint32_t vv = base_simp.add_var(true, -(1LL << 42), true, (1LL << 42), true);
                NodeAux ax{u, BVOp::Ite, vv, UINT32_MAX, 0, n.a, n.b, n.c};
                aux_map.emplace(u, ax);
                aux_list.push_back(ax);
            }
        }
    }

    if (aux_list.size() > 6) return out; // keep branch splitting <= 64 branches

    std::unordered_map<BVNodeId, AffineLin> lin_memo;
    auto build_lin = [&](auto& self, BVNodeId id, AffineLin& dst) -> bool {
        if (id >= nodes.size()) return false;
        if (auto mit = lin_memo.find(id); mit != lin_memo.end()) { dst = mit->second; return true; }
        if (auto ait = aux_map.find(id); ait != aux_map.end()) {
            dst = {0, {{ait->second.aux_svar, 1}}};
            lin_memo.emplace(id, dst);
            return true;
        }
        const BVNode& n = nodes[id];
        if (n.op == BVOp::Var) {
            uint32_t vi = static_cast<uint32_t>(n.imm);
            if (orig_svar[vi] == UINT32_MAX) return false;
            dst = {0, {{orig_svar[vi], 1}}};
            lin_memo.emplace(id, dst);
            return true;
        }
        if (n.op == BVOp::Const) {
            int64_t sv = sign_extend_bits(n.imm, n.width);
            if (std::llabs(sv) > (1LL << 42)) return false;
            dst = {sv, {}};
            lin_memo.emplace(id, dst);
            return true;
        }
        if (n.op == BVOp::SExt) {
            if (!self(self, n.a, dst)) return false;
            lin_memo.emplace(id, dst);
            return true;
        }
        if (n.op == BVOp::Neg) {
            AffineLin a;
            if (!self(self, n.a, a)) return false;
            if (!add_lin(AffineLin{}, a, true, dst)) return false;
            lin_memo.emplace(id, dst);
            return true;
        }
        if (n.op == BVOp::Add || n.op == BVOp::Sub) {
            AffineLin a, b;
            if (!self(self, n.a, a) || !self(self, n.b, b)) return false;
            if (!add_lin(a, b, n.op == BVOp::Sub, dst)) return false;
            lin_memo.emplace(id, dst);
            return true;
        }
        if (n.op == BVOp::Mul) {
            AffineLin a, b;
            if (!self(self, n.a, a) || !self(self, n.b, b)) return false;
            if (!a.terms.empty() && !b.terms.empty()) return false;
            const AffineLin& cst = a.terms.empty() ? a : b;
            const AffineLin& lin = a.terms.empty() ? b : a;
            if (abs128(cst.c) > (1LL << 30)) return false;
            dst.c = lin.c * cst.c;
            for (auto [v, k] : lin.terms) {
                __int128 nk = k * cst.c;
                if (abs128(nk) > kSafeArithLim) return false;
                dst.terms.push_back({v, nk});
            }
            lin_memo.emplace(id, dst);
            return true;
        }
        if (n.op == BVOp::Shl && nodes[n.b].op == BVOp::Const && nodes[n.b].imm < 20) {
            AffineLin a;
            if (!self(self, n.a, a)) return false;
            __int128 mul_k = static_cast<__int128>(1) << nodes[n.b].imm;
            dst.c = a.c * mul_k;
            for (auto [v, k] : a.terms) dst.terms.push_back({v, k * mul_k});
            lin_memo.emplace(id, dst);
            return true;
        }
        return false;
    };

    auto lin_cmp_le = [&](BVNodeId lhs, BVNodeId rhs, BVOp op, AffineLin& out_le) -> bool {
        AffineLin la, ra, diff;
        if (!build_lin(build_lin, lhs, la) || !build_lin(build_lin, rhs, ra)) return false;
        if (op == BVOp::Sle || op == BVOp::Slt || op == BVOp::Eq) {
            if (!add_lin(la, ra, true, diff)) return false;
            if (op == BVOp::Slt) diff.c += 1;
            out_le = std::move(diff);
            return true;
        }
        // Sge: ra - la <= 0 ; Sgt: ra - la + 1 <= 0
        if (!add_lin(ra, la, true, diff)) return false;
        if (op == BVOp::Sgt) diff.c += 1;
        out_le = std::move(diff);
        return true;
    };

    // Recursively branch over aux_list decisions + any Ne atoms and solve each leaf via LraSimplex
    std::vector<LinConstraint> base_csts;
    std::vector<std::pair<BVNodeId, BVNodeId>> ne_atoms;
    for (const auto& at : atoms) {
        if (at.cmp == BVOp::Ne) {
            // Check both expressions lower cleanly
            AffineLin la, ra;
            if (!build_lin(build_lin, at.a, la) || !build_lin(build_lin, at.b, ra)) return out;
            ne_atoms.push_back({at.a, at.b});
        } else {
            AffineLin le;
            if (!lin_cmp_le(at.a, at.b, at.cmp, le)) return out;
            base_csts.push_back({at.cmp == BVOp::Eq, std::move(le)});
        }
    }
    if (ne_atoms.size() > 4) return out;

    // Pre-build linear components for each aux entry
    struct PreparedAux {
        NodeAux meta;
        AffineLin srem_arg;
        BVOp ite_cond_op = BVOp::Const;
        AffineLin ite_c1, ite_c2; // cond_true_le, cond_false_le
        AffineLin ite_t, ite_f;
    };
    std::vector<PreparedAux> p_aux;
    for (const auto& ax : aux_list) {
        PreparedAux pa;
        pa.meta = ax;
        if (ax.op == BVOp::SRem) {
            if (!build_lin(build_lin, ax.inner_a, pa.srem_arg)) return out;
        } else {
            BVNodeId cid = unwrap_bool_id(ctx, ax.inner_a);
            const BVNode& cn = nodes[cid];
            if (cn.op != BVOp::Slt && cn.op != BVOp::Sle && cn.op != BVOp::Sgt && cn.op != BVOp::Sge) {
                return out;
            }
            BVOp neg_op = BVOp::Const;
            switch (cn.op) {
                case BVOp::Slt: neg_op = BVOp::Sge; break;
                case BVOp::Sle: neg_op = BVOp::Sgt; break;
                case BVOp::Sgt: neg_op = BVOp::Sle; break;
                case BVOp::Sge: neg_op = BVOp::Slt; break;
                default: break;
            }
            if (!lin_cmp_le(cn.a, cn.b, cn.op, pa.ite_c1) ||
                !lin_cmp_le(cn.a, cn.b, neg_op, pa.ite_c2) ||
                !build_lin(build_lin, ax.inner_b, pa.ite_t) ||
                !build_lin(build_lin, ax.inner_c, pa.ite_f)) {
                return out;
            }
            pa.ite_cond_op = cn.op;
        }
        p_aux.push_back(std::move(pa));
    }

    auto push_lin_cst = [&](LraSimplex& s, const LinConstraint& lc) -> bool {
        int64_t rhs = 0;
        if (!to_i64_safe(-lc.le.c, rhs)) return false;
        std::vector<std::pair<uint32_t, int64_t>> mapped;
        mapped.reserve(lc.le.terms.size());
        for (auto [v, k] : lc.le.terms) {
            int64_t ik = 0;
            if (!to_i64_safe(k, ik)) return false;
            mapped.push_back({v, ik});
        }
        return lc.is_eq ? s.add_linear_eq(mapped, rhs) : s.add_linear_le(mapped, rhs);
    };

    auto solve_leaf = [&](const std::vector<LinConstraint>& extra) -> SolveOutcome {
        LraSimplex simp = base_simp;
        for (const auto& lc : base_csts) {
            if (!push_lin_cst(simp, lc)) return {};
        }
        for (const auto& lc : extra) {
            if (!push_lin_cst(simp, lc)) return {};
        }
        SimplexStatus st = simp.check_lia(256);
        SolveOutcome r;
        if (st == SimplexStatus::Unsat) {
            r.status = SolveOutcome::Unsat;
            return r;
        }
        if (st == SimplexStatus::Sat) {
            std::vector<uint64_t> model(ctx.vars().size(), 0);
            for (size_t vi = 0; vi < ctx.vars().size(); ++vi) {
                if (orig_svar[vi] == UINT32_MAX) continue;
                model[vi] = static_cast<uint64_t>(simp.get_int_value(orig_svar[vi])) &
                            width_mask(ctx.vars()[vi].width);
            }
            if (ctx.eval_concrete(bad_cond, model) != 0) {
                r.status = SolveOutcome::Sat;
                r.model = std::move(model);
                return r;
            }
        }
        return r;
    };

    uint32_t leaf_budget = 64;
    std::vector<LinConstraint> extra;
    auto explore = [&](auto& self, size_t aux_i, size_t ne_i) -> SolveOutcome {
        if (aux_i < p_aux.size()) {
            const auto& pa = p_aux[aux_i];
            if (pa.meta.op == BVOp::SRem) {
                int64_t abs_d = std::llabs(pa.meta.div_c);
                // Eq: arg - div_c * q - r == 0  => arg - div_c*q - r == 0
                AffineLin eq = pa.srem_arg;
                AffineLin qr{0, {{pa.meta.aux_qvar, pa.meta.div_c}, {pa.meta.aux_svar, 1}}};
                AffineLin eq_diff;
                if (!add_lin(eq, qr, true, eq_diff)) return {};

                size_t saved = extra.size();
                // Case 1: arg >= 0  (-arg <= 0) and r in [0, abs_d - 1]
                AffineLin neg_arg;
                if (!add_lin(AffineLin{}, pa.srem_arg, true, neg_arg)) return {};
                extra.push_back({true, eq_diff});
                extra.push_back({false, neg_arg}); // -arg <= 0
                extra.push_back({false, AffineLin{0, {{pa.meta.aux_svar, -1}}}}); // -r <= 0 (r >= 0)
                extra.push_back({false, AffineLin{-(abs_d - 1), {{pa.meta.aux_svar, 1}}}}); // r <= d-1
                SolveOutcome r1 = self(self, aux_i + 1, ne_i);
                extra.resize(saved);
                if (r1.status != SolveOutcome::Unsat) return r1;

                // Case 2: arg <= -1 (arg + 1 <= 0) and r in [-(abs_d - 1), 0]
                AffineLin arg_le_m1 = pa.srem_arg;
                arg_le_m1.c += 1;
                extra.push_back({true, eq_diff});
                extra.push_back({false, arg_le_m1});
                extra.push_back({false, AffineLin{0, {{pa.meta.aux_svar, 1}}}}); // r <= 0
                extra.push_back({false, AffineLin{-(abs_d - 1), {{pa.meta.aux_svar, -1}}}}); // -r <= d-1
                SolveOutcome r2 = self(self, aux_i + 1, ne_i);
                extra.resize(saved);
                return r2;
            } else {
                // Value ITE: (cond && aux == t) OR (!cond && aux == f)
                AffineLin vv{0, {{pa.meta.aux_svar, 1}}};
                AffineLin eq_t, eq_f;
                if (!add_lin(vv, pa.ite_t, true, eq_t) || !add_lin(vv, pa.ite_f, true, eq_f)) {
                    return {};
                }
                size_t saved = extra.size();
                extra.push_back({false, pa.ite_c1});
                extra.push_back({true, eq_t});
                SolveOutcome r1 = self(self, aux_i + 1, ne_i);
                extra.resize(saved);
                if (r1.status != SolveOutcome::Unsat) return r1;

                extra.push_back({false, pa.ite_c2});
                extra.push_back({true, eq_f});
                SolveOutcome r2 = self(self, aux_i + 1, ne_i);
                extra.resize(saved);
                return r2;
            }
        }
        if (ne_i < ne_atoms.size()) {
            AffineLin lt_le, gt_le;
            if (!lin_cmp_le(ne_atoms[ne_i].first, ne_atoms[ne_i].second, BVOp::Slt, lt_le) ||
                !lin_cmp_le(ne_atoms[ne_i].first, ne_atoms[ne_i].second, BVOp::Sgt, gt_le)) {
                return {};
            }
            size_t saved = extra.size();
            extra.push_back({false, lt_le});
            SolveOutcome r1 = self(self, aux_i, ne_i + 1);
            extra.resize(saved);
            if (r1.status != SolveOutcome::Unsat) return r1;

            extra.push_back({false, gt_le});
            SolveOutcome r2 = self(self, aux_i, ne_i + 1);
            extra.resize(saved);
            return r2;
        }
        if (leaf_budget == 0) return {};
        --leaf_budget;
        return solve_leaf(extra);
    };

    return explore(explore, 0, 0);
}

} // namespace brass::verify::alg_detail
