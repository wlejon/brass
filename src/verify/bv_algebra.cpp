#include <brass/verify/bv_algebra.hpp>
#include "bv_algebra_internal.hpp"

#include <brass/verify/bv_egraph.hpp>
#include <brass/verify/bv_simplex.hpp>
#include <brass/verify/bv_theories.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace brass::verify {

// Declared in bv_ring.cpp / linked into brass
bool ring_proves_equal(const BVContext& ctx, BVNodeId a, BVNodeId b);

namespace alg_detail {

bool width_signed_range(uint32_t w, i128& lo, i128& hi) noexcept {
    if (w == 0) return false;
    if (w >= 63) {
        lo = -(static_cast<i128>(1) << 62);
        hi = (static_cast<i128>(1) << 62) - 1;
        return true;
    }
    lo = -(static_cast<i128>(1) << (w - 1));
    hi = (static_cast<i128>(1) << (w - 1)) - 1;
    return true;
}

BVNodeId unwrap_bool_id(const BVContext& ctx, BVNodeId id, int depth) {
    const auto& nodes = ctx.nodes();
    while (depth++ < 16 && id < nodes.size()) {
        const BVNode& n = nodes[id];
        if (n.op == BVOp::Not && n.width == 1 && nodes[n.a].op == BVOp::Not && nodes[n.a].width == 1) {
            id = nodes[n.a].a;
            continue;
        }
        if ((n.op == BVOp::Ne || n.op == BVOp::Not) && n.op == BVOp::Ne) {
            const BVNode& a = nodes[n.a];
            const BVNode& b = nodes[n.b];
            if (b.op == BVOp::Const && b.imm == 0 && (a.op == BVOp::ZExt || a.op == BVOp::SExt) &&
                nodes[a.a].width == 1) {
                id = a.a;
                continue;
            }
            if (a.op == BVOp::Const && a.imm == 0 && (b.op == BVOp::ZExt || b.op == BVOp::SExt) &&
                nodes[b.a].width == 1) {
                id = b.a;
                continue;
            }
        }
        if (n.op == BVOp::Eq) {
            const BVNode& a = nodes[n.a];
            const BVNode& b = nodes[n.b];
            if (b.op == BVOp::Const && b.imm == 1 && (a.op == BVOp::ZExt || a.op == BVOp::SExt) &&
                nodes[a.a].width == 1) {
                id = a.a;
                continue;
            }
            if (a.op == BVOp::Const && a.imm == 1 && (b.op == BVOp::ZExt || b.op == BVOp::SExt) &&
                nodes[b.a].width == 1) {
                id = b.a;
                continue;
            }
        }
        if (n.op == BVOp::Ite && n.width == 1) {
            const BVNode& t = nodes[n.b];
            const BVNode& f = nodes[n.c];
            if (t.op == BVOp::Const && t.imm != 0 && f.op == BVOp::Const && f.imm == 0) {
                id = n.a;
                continue;
            }
        }
        break;
    }
    return id;
}


} // namespace alg_detail

namespace {

using alg_detail::width_signed_range;
using alg_detail::unwrap_bool_id;

bool prove_eq_pair(const BVContext& ctx, BVNodeId x, BVNodeId y, uint32_t* egraph_budget = nullptr) {
    if (x == y) return true;
    const auto& nodes = ctx.nodes();
    if (x >= nodes.size() || y >= nodes.size()) return false;
    auto check_pair = [&](BVNodeId a, BVNodeId b) {
        if (a == b) return true;
        if (!cone_has_arrays_or_uf(ctx, a) && !cone_has_arrays_or_uf(ctx, b) &&
            ring_proves_equal(ctx, a, b)) {
            return true;
        }
        if (egraph_budget) {
            if (*egraph_budget == 0) return false;
            --(*egraph_budget);
            return egraph_prove_equiv(ctx, a, b, EGraphOptions{512, 5});
        }
        return egraph_prove_equiv(ctx, a, b);
    };
    if (check_pair(x, y)) return true;
    // Strip matching ZExt/SExt wrappers
    const BVNode& nx = nodes[x];
    const BVNode& ny = nodes[y];
    if (nx.op == ny.op && (nx.op == BVOp::SExt || nx.op == BVOp::ZExt) &&
        nodes[nx.a].width == nodes[ny.a].width) {
        if (check_pair(nx.a, ny.a)) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// (a) Disjunctive & ITE-unwrapped Ring / E-Graph Refutation
// ---------------------------------------------------------------------------

struct BoolBranchRefuter {
    const BVContext& ctx;
    uint32_t branch_budget = 32;
    uint32_t egraph_budget = 4;

    bool check_disjunctive_unsat(const std::vector<BVNodeId>& pending,
                                 std::vector<BVNodeId>& pos_lits,
                                 std::vector<BVNodeId>& neg_lits,
                                 uint32_t depth) {
        if (depth > 20 || branch_budget == 0) return false;
        const auto& nodes = ctx.nodes();
        std::vector<BVNodeId> work = pending;
        std::vector<BVNodeId> branch_pts;

        while (!work.empty()) {
            BVNodeId raw = work.back();
            work.pop_back();
            BVNodeId u = unwrap_bool_id(ctx, raw);
            const BVNode& n = nodes[u];

            if (n.op == BVOp::Const) {
                if (n.imm == 0) return true;
                continue;
            }
            if (n.op == BVOp::And && n.width == 1) {
                work.push_back(n.a);
                work.push_back(n.b);
                continue;
            }
            if (n.op == BVOp::Not && n.width == 1) {
                BVNodeId inner_id = unwrap_bool_id(ctx, n.a);
                const BVNode& inner = nodes[inner_id];
                if (inner.op == BVOp::Or && inner.width == 1) {
                    // Not(a || b) === !a && !b
                    neg_lits.push_back(inner_id);
                    if (nodes[inner.a].op == BVOp::Eq &&
                        prove_eq_pair(ctx, nodes[inner.a].a, nodes[inner.a].b, &egraph_budget)) {
                        return true;
                    }
                    if (nodes[inner.b].op == BVOp::Eq &&
                        prove_eq_pair(ctx, nodes[inner.b].a, nodes[inner.b].b, &egraph_budget)) {
                        return true;
                    }
                    continue;
                }
                if (inner.op == BVOp::Eq && prove_eq_pair(ctx, inner.a, inner.b, &egraph_budget)) {
                    return true;
                }
                if (std::find(pos_lits.begin(), pos_lits.end(), inner_id) != pos_lits.end()) {
                    return true;
                }
                neg_lits.push_back(inner_id);
                continue;
            }
            if (n.op == BVOp::Ne && prove_eq_pair(ctx, n.a, n.b, &egraph_budget)) {
                return true;
            }
            if (std::find(neg_lits.begin(), neg_lits.end(), u) != neg_lits.end()) {
                return true;
            }
            if ((n.op == BVOp::Or || n.op == BVOp::Ite) && n.width == 1) {
                branch_pts.push_back(u);
                continue;
            }
            pos_lits.push_back(u);
        }

        if (branch_pts.empty()) return false;
        BVNodeId bnode = branch_pts.back();
        branch_pts.pop_back();
        const BVNode& bn = nodes[bnode];

        if (bn.op == BVOp::Or) {
            if (branch_budget < 2) return false;
            branch_budget -= 1;
            auto p1 = pos_lits, n1 = neg_lits;
            std::vector<BVNodeId> w1 = branch_pts;
            w1.push_back(bn.a);
            if (!check_disjunctive_unsat(w1, p1, n1, depth + 1)) return false;

            auto p2 = pos_lits, n2 = neg_lits;
            std::vector<BVNodeId> w2 = branch_pts;
            w2.push_back(bn.b);
            return check_disjunctive_unsat(w2, p2, n2, depth + 1);
        }
        if (bn.op == BVOp::Ite) {
            if (branch_budget < 2) return false;
            branch_budget -= 1;
            // Branch 1: cond == true => c_u and bn.b must hold
            auto p1 = pos_lits, n1 = neg_lits;
            BVNodeId c_u = unwrap_bool_id(ctx, bn.a);
            std::vector<BVNodeId> w1 = branch_pts;
            w1.push_back(c_u);
            w1.push_back(bn.b);
            if (!check_disjunctive_unsat(w1, p1, n1, depth + 1)) return false;

            // Branch 2: cond == false => !c_u and bn.c must hold
            auto p2 = pos_lits, n2 = neg_lits;
            if (std::find(p2.begin(), p2.end(), c_u) != p2.end()) return true;
            std::vector<BVNodeId> w2 = branch_pts;
            const BVNode& cu_n = nodes[c_u];
            if (cu_n.op == BVOp::Not && cu_n.width == 1) {
                w2.push_back(cu_n.a);
            } else if (cu_n.op == BVOp::Ne && prove_eq_pair(ctx, cu_n.a, cu_n.b)) {
                // !Ne(x, y) === Eq(x, y), consistent; keep going on bn.c
                n2.push_back(c_u);
            } else {
                n2.push_back(c_u);
            }
            w2.push_back(bn.c);
            return check_disjunctive_unsat(w2, p2, n2, depth + 1);
        }
        return false;
    }
};

// ---------------------------------------------------------------------------
// Shared Literal Collection & Affine/SRem/Ite Decomposition into Dual-Simplex
// ---------------------------------------------------------------------------

using alg_detail::SignedAtom;

bool collect_dnf_branches(
    const BVContext& ctx,
    const std::vector<BVNodeId>& pending,
    std::vector<SignedAtom>& atoms,
    std::vector<std::vector<SignedAtom>>& out_branches,
    size_t max_branches,
    uint32_t depth = 0
) {
    if (out_branches.size() >= max_branches || depth > 24) return false;
    const auto& nodes = ctx.nodes();
    std::vector<BVNodeId> work = pending;
    std::vector<BVNodeId> disj;

    auto push_negated_atom = [&](BVNodeId id, bool neg) -> int {
        // returns: 1 = handled atom, 0 = false literal (branch dead/unsat), 2 = skip/disj, -1 = unsupported
        id = unwrap_bool_id(ctx, id);
        const BVNode& n = nodes[id];
        if (n.op == BVOp::Const) {
            bool is_true = (n.imm != 0) ^ neg;
            return is_true ? 1 : 0;
        }
        if (!neg && n.op == BVOp::And && n.width == 1) {
            work.push_back(n.a);
            work.push_back(n.b);
            return 1;
        }
        if (neg && n.op == BVOp::Or && n.width == 1) {
            // !(a || b) == !a && !b; queue negative wrappers aren't BVNodeIds, handle disj below
            disj.push_back(id);
            return 2;
        }
        if (n.op == BVOp::Not && n.width == 1) {
            // flip polarity cleanly
            const BVNode& in = nodes[unwrap_bool_id(ctx, n.a)];
            if (!neg && (in.op == BVOp::Or || in.op == BVOp::Eq || in.op == BVOp::Ne ||
                         in.op == BVOp::Slt || in.op == BVOp::Sle ||
                         in.op == BVOp::Sgt || in.op == BVOp::Sge)) {
                // handled below using neg = !neg
            }
            if (in.op == BVOp::Const) {
                bool is_true = (in.imm != 0) ^ (!neg);
                return is_true ? 1 : 0;
            }
            BVNodeId sub = unwrap_bool_id(ctx, n.a);
            const BVNode& sn = nodes[sub];
            if (neg) {
                work.push_back(sub);
                return 1;
            }
            if (sn.op == BVOp::Or && sn.width == 1) {
                // !Or(a,b) -> recurse with both negated via disj helper using Not(Eq) etc isn't arbitrary,
                // split Or negation by pushing pseudo-disj
                disj.push_back(id);
                return 2;
            }
            BVOp flipped = sn.op;
            switch (sn.op) {
                case BVOp::Eq: flipped = BVOp::Ne; break;
                case BVOp::Ne: flipped = BVOp::Eq; break;
                case BVOp::Slt: flipped = BVOp::Sge; break;
                case BVOp::Sle: flipped = BVOp::Sgt; break;
                case BVOp::Sgt: flipped = BVOp::Sle; break;
                case BVOp::Sge: flipped = BVOp::Slt; break;
                default: return -1;
            }
            if (flipped == BVOp::Ne &&
                ((nodes[sn.b].op == BVOp::Const && nodes[sn.b].imm == 0) ||
                 (nodes[sn.a].op == BVOp::Const && nodes[sn.a].imm == 0))) {
                BVNodeId val = (nodes[sn.b].op == BVOp::Const && nodes[sn.b].imm == 0) ? sn.a : sn.b;
                if ((nodes[val].op == BVOp::ZExt || nodes[val].op == BVOp::SExt) &&
                    nodes[nodes[val].a].width == 1) {
                    work.push_back(nodes[val].a);
                    return 1;
                }
                if (nodes[val].op == BVOp::Ite) {
                    disj.push_back(id);
                    return 2;
                }
            }
            atoms.push_back({flipped, sn.a, sn.b});
            return 1;
        }
        if (neg) {
            BVOp flipped = n.op;
            switch (n.op) {
                case BVOp::Eq: flipped = BVOp::Ne; break;
                case BVOp::Ne: flipped = BVOp::Eq; break;
                case BVOp::Slt: flipped = BVOp::Sge; break;
                case BVOp::Sle: flipped = BVOp::Sgt; break;
                case BVOp::Sgt: flipped = BVOp::Sle; break;
                case BVOp::Sge: flipped = BVOp::Slt; break;
                default: return -1;
            }
            atoms.push_back({flipped, n.a, n.b});
            return 1;
        }
        if (n.op == BVOp::Eq || n.op == BVOp::Ne || n.op == BVOp::Slt ||
            n.op == BVOp::Sle || n.op == BVOp::Sgt || n.op == BVOp::Sge) {
            // Unwrap value-level ITE / ZExt compared against 0 (common in early-return JS predicates)
            bool is_ne0 = (n.op == BVOp::Ne) &&
                          ((nodes[n.b].op == BVOp::Const && nodes[n.b].imm == 0) ||
                           (nodes[n.a].op == BVOp::Const && nodes[n.a].imm == 0));
            if (is_ne0 && !neg) {
                BVNodeId val = (nodes[n.b].op == BVOp::Const && nodes[n.b].imm == 0) ? n.a : n.b;
                if (nodes[val].op == BVOp::ZExt || nodes[val].op == BVOp::SExt) {
                    if (nodes[nodes[val].a].width == 1) {
                        work.push_back(nodes[val].a);
                        return 1;
                    }
                }
                if (nodes[val].op == BVOp::Ite) {
                    disj.push_back(id);
                    return 2;
                }
            }
            atoms.push_back({n.op, n.a, n.b});
            return 1;
        }
        if ((n.op == BVOp::Or || n.op == BVOp::Ite) && n.width == 1) {
            disj.push_back(id);
            return 2;
        }
        return -1;
    };

    while (!work.empty()) {
        BVNodeId u = work.back();
        work.pop_back();
        int r = push_negated_atom(u, false);
        if (r == 0) return true; // dead branch (already unsat)
        if (r < 0) return false;
    }

    if (disj.empty()) {
        out_branches.push_back(std::move(atoms));
        return out_branches.size() <= max_branches;
    }

    BVNodeId d = disj.back();
    disj.pop_back();
    const BVNode& dn = nodes[d];

    if (dn.op == BVOp::Or) {
        auto a1 = atoms;
        std::vector<BVNodeId> w1 = disj;
        w1.push_back(dn.a);
        if (!collect_dnf_branches(ctx, w1, a1, out_branches, max_branches, depth + 1)) return false;

        auto a2 = atoms;
        std::vector<BVNodeId> w2 = disj;
        w2.push_back(dn.b);
        return collect_dnf_branches(ctx, w2, a2, out_branches, max_branches, depth + 1);
    }
    if (dn.op == BVOp::Not && nodes[unwrap_bool_id(ctx, dn.a)].op == BVOp::Or) {
        // !(x || y) == !x && !y: split each atom cleanly if direct comparison
        const BVNode& inner_or = nodes[unwrap_bool_id(ctx, dn.a)];
        auto negate_into = [&](BVNodeId lit, std::vector<SignedAtom>& dst, std::vector<BVNodeId>& next_w) -> int {
            lit = unwrap_bool_id(ctx, lit);
            const BVNode& ln = nodes[lit];
            if (ln.op == BVOp::Not && ln.width == 1) {
                next_w.push_back(ln.a);
                return 1;
            }
            if (ln.op == BVOp::Eq) { dst.push_back({BVOp::Ne, ln.a, ln.b}); return 1; }
            if (ln.op == BVOp::Ne) { dst.push_back({BVOp::Eq, ln.a, ln.b}); return 1; }
            if (ln.op == BVOp::Slt) { dst.push_back({BVOp::Sge, ln.a, ln.b}); return 1; }
            if (ln.op == BVOp::Sle) { dst.push_back({BVOp::Sgt, ln.a, ln.b}); return 1; }
            if (ln.op == BVOp::Sgt) { dst.push_back({BVOp::Sle, ln.a, ln.b}); return 1; }
            if (ln.op == BVOp::Sge) { dst.push_back({BVOp::Slt, ln.a, ln.b}); return 1; }
            if (ln.op == BVOp::Const) return (ln.imm == 0) ? 1 : 0;
            return -1;
        };
        std::vector<BVNodeId> nw = disj;
        int r1 = negate_into(inner_or.a, atoms, nw);
        if (r1 == 0) return true;
        int r2 = negate_into(inner_or.b, atoms, nw);
        if (r2 == 0) return true;
        if (r1 < 0 || r2 < 0) return false;
        return collect_dnf_branches(ctx, nw, atoms, out_branches, max_branches, depth + 1);
    }
    if ((dn.op == BVOp::Ne && (nodes[dn.a].op == BVOp::Ite || nodes[dn.b].op == BVOp::Ite)) ||
        (dn.op == BVOp::Not && nodes[unwrap_bool_id(ctx, dn.a)].op == BVOp::Eq)) {
        const BVNode& inner_eq = (dn.op == BVOp::Ne) ? dn : nodes[unwrap_bool_id(ctx, dn.a)];
        BVNodeId val = (nodes[inner_eq.b].op == BVOp::Const && nodes[inner_eq.b].imm == 0)
                           ? inner_eq.a : inner_eq.b;
        const BVNode& iten = nodes[val];
        if (iten.op == BVOp::Ite) {
            auto branch_ite_val = [&](BVNodeId v, bool take_then) -> bool {
                auto a_br = atoms;
                std::vector<BVNodeId> w_br = disj;
                if (take_then) {
                    w_br.push_back(iten.a);
                } else {
                    const BVNode& cn = nodes[unwrap_bool_id(ctx, iten.a)];
                    if (cn.op == BVOp::Not && cn.width == 1) {
                        w_br.push_back(cn.a);
                    } else {
                        BVOp neg_op = BVOp::Const;
                        switch (cn.op) {
                            case BVOp::Eq: neg_op = BVOp::Ne; break;
                            case BVOp::Ne: neg_op = BVOp::Eq; break;
                            case BVOp::Slt: neg_op = BVOp::Sge; break;
                            case BVOp::Sle: neg_op = BVOp::Sgt; break;
                            case BVOp::Sgt: neg_op = BVOp::Sle; break;
                            case BVOp::Sge: neg_op = BVOp::Slt; break;
                            default: return false;
                        }
                        a_br.push_back({neg_op, cn.a, cn.b});
                    }
                }
                if (nodes[v].op == BVOp::Const) {
                    if (nodes[v].imm == 0) return true; // dead (returns false)
                } else if ((nodes[v].op == BVOp::ZExt || nodes[v].op == BVOp::SExt) &&
                           nodes[nodes[v].a].width == 1) {
                    w_br.push_back(nodes[v].a);
                } else if (nodes[v].op == BVOp::Ite) {
                    // Wrap as synthetic Ne(v, 0) isn't needed if handled by recursion:
                    // wait — check 1-level child ITE directly if non-zero!
                    return false;
                } else {
                    return false;
                }
                return collect_dnf_branches(ctx, w_br, a_br, out_branches, max_branches, depth + 1);
            };
            // Quick recursive helper for nested Ite(cond, 0, Ite(...)) chains without depth limit issues
            auto expand_val_nonzero = [&](auto& self, BVNodeId v, std::vector<SignedAtom>& br_atoms,
                                          std::vector<BVNodeId>& br_work, uint32_t d) -> bool {
                if (d > 24 || out_branches.size() >= max_branches) return false;
                if (nodes[v].op == BVOp::Const) return (nodes[v].imm == 0); // 0 => dead branch (unsat), !=0 needs collect
                if ((nodes[v].op == BVOp::ZExt || nodes[v].op == BVOp::SExt) &&
                    nodes[nodes[v].a].width == 1) {
                    br_work.push_back(nodes[v].a);
                    return collect_dnf_branches(ctx, br_work, br_atoms, out_branches, max_branches, depth + 1);
                }
                if (nodes[v].op != BVOp::Ite) return false;
                const BVNode& iv = nodes[v];
                // Branch 1: iv.a && iv.b != 0
                if (!(nodes[iv.b].op == BVOp::Const && nodes[iv.b].imm == 0)) {
                    auto a1 = br_atoms;
                    auto w1 = br_work;
                    w1.push_back(iv.a);
                    if (nodes[iv.b].op == BVOp::Const) {
                        if (!collect_dnf_branches(ctx, w1, a1, out_branches, max_branches, depth + 1)) return false;
                    } else if (!self(self, iv.b, a1, w1, d + 1)) {
                        return false;
                    }
                }
                // Branch 2: !iv.a && iv.c != 0
                if (nodes[iv.c].op == BVOp::Const && nodes[iv.c].imm == 0) return true;
                const BVNode& cn = nodes[unwrap_bool_id(ctx, iv.a)];
                if (cn.op == BVOp::Not && cn.width == 1) {
                    br_work.push_back(cn.a);
                } else {
                    BVOp neg_op = BVOp::Const;
                    switch (cn.op) {
                        case BVOp::Eq: neg_op = BVOp::Ne; break;
                        case BVOp::Ne: neg_op = BVOp::Eq; break;
                        case BVOp::Slt: neg_op = BVOp::Sge; break;
                        case BVOp::Sle: neg_op = BVOp::Sgt; break;
                        case BVOp::Sgt: neg_op = BVOp::Sle; break;
                        case BVOp::Sge: neg_op = BVOp::Slt; break;
                        default: return false;
                    }
                    br_atoms.push_back({neg_op, cn.a, cn.b});
                }
                if (nodes[iv.c].op == BVOp::Const) {
                    return collect_dnf_branches(ctx, br_work, br_atoms, out_branches, max_branches, depth + 1);
                }
                return self(self, iv.c, br_atoms, br_work, d + 1);
            };
            (void)branch_ite_val;
            return expand_val_nonzero(expand_val_nonzero, val, atoms, disj, depth);
        }
    }
    if (dn.op == BVOp::Ite && dn.width == 1) {
        // Branch 1: cond && then
        auto a1 = atoms;
        std::vector<BVNodeId> w1 = disj;
        w1.push_back(dn.a);
        w1.push_back(dn.b);
        if (!collect_dnf_branches(ctx, w1, a1, out_branches, max_branches, depth + 1)) return false;

        // Branch 2: !cond && else (use simple negation when cond is a relation or Not)
        const BVNode& cn = nodes[unwrap_bool_id(ctx, dn.a)];
        auto a2 = atoms;
        std::vector<BVNodeId> w2 = disj;
        w2.push_back(dn.c);
        if (cn.op == BVOp::Not && cn.width == 1) {
            w2.push_back(cn.a);
            return collect_dnf_branches(ctx, w2, a2, out_branches, max_branches, depth + 1);
        }
        BVOp neg_op = BVOp::Const;
        switch (cn.op) {
            case BVOp::Eq: neg_op = BVOp::Ne; break;
            case BVOp::Ne: neg_op = BVOp::Eq; break;
            case BVOp::Slt: neg_op = BVOp::Sge; break;
            case BVOp::Sle: neg_op = BVOp::Sgt; break;
            case BVOp::Sgt: neg_op = BVOp::Sle; break;
            case BVOp::Sge: neg_op = BVOp::Slt; break;
            default: return false;
        }
        a2.push_back({neg_op, cn.a, cn.b});
        return collect_dnf_branches(ctx, w2, a2, out_branches, max_branches, depth + 1);
    }
    return false;
}


// ---------------------------------------------------------------------------
// (c) Separable Monotonic-Sum & Axis-Interval Dominance Refutation
// ---------------------------------------------------------------------------

// Small difference-logic matrix over BVNodeIds for relational assumptions (u <= v + c)
struct DiffRelGraph {
    std::vector<BVNodeId> ids;
    std::vector<std::vector<i128>> dist; // u - v <= dist[idx(u)][idx(v)]
    std::vector<bool> valid;                 // shortest path computed

    int intern(BVNodeId id) {
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == id) return static_cast<int>(i);
        }
        int idx = static_cast<int>(ids.size());
        ids.push_back(id);
        return idx;
    }

    void add_edge(BVNodeId u, BVNodeId v, i128 c) {
        int ui = intern(u);
        int vi = intern(v);
        edges_.push_back({ui, vi, c});
    }

    void solve_closure() {
        const size_t n = ids.size();
        const i128 kInf = (static_cast<i128>(1) << 110);
        dist.assign(n, std::vector<i128>(n, kInf));
        for (size_t i = 0; i < n; ++i) dist[i][i] = 0;
        for (const auto& e : edges_) {
            if (e.c < dist[e.u][e.v]) dist[e.u][e.v] = e.c;
        }
        for (size_t k = 0; k < n; ++k) {
            for (size_t i = 0; i < n; ++i) {
                if (dist[i][k] >= kInf / 2) continue;
                for (size_t j = 0; j < n; ++j) {
                    if (dist[k][j] >= kInf / 2) continue;
                    i128 nd = dist[i][k] + dist[k][j];
                    if (nd < dist[i][j]) dist[i][j] = nd;
                }
            }
        }
    }

    bool has_neg_cycle() const noexcept {
        for (size_t i = 0; i < dist.size(); ++i) {
            if (dist[i][i] < 0) return true;
        }
        return false;
    }

    bool le(BVNodeId u, BVNodeId v) const noexcept {
        if (u == v) return true;
        int ui = find(u), vi = find(v);
        if (ui < 0 || vi < 0) return false;
        return dist[ui][vi] <= 0;
    }

    struct Edge { int u, v; i128 c; };
    std::vector<Edge> edges_;

    int find(BVNodeId id) const noexcept {
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == id) return static_cast<int>(i);
        }
        return -1;
    }
};

bool is_min_max_node(const BVContext& ctx, BVNodeId id, bool& is_max, BVNodeId& a, BVNodeId& b) {
    const auto& nodes = ctx.nodes();
    if (id >= nodes.size()) return false;
    const BVNode& n = nodes[id];
    if (n.op != BVOp::Ite) return false;
    auto strip_sext = [&](BVNodeId x) {
        while (x < nodes.size() && nodes[x].op == BVOp::SExt) x = nodes[x].a;
        return x;
    };
    BVNodeId cond_id = unwrap_bool_id(ctx, n.a);
    BVOp cmp_op = nodes[cond_id].op;
    BVNodeId ca = nodes[cond_id].a, cb = nodes[cond_id].b;
    if (cmp_op == BVOp::Not && nodes[cond_id].width == 1) {
        BVNodeId inner_id = unwrap_bool_id(ctx, ca);
        const BVNode& in = nodes[inner_id];
        ca = in.a; cb = in.b;
        switch (in.op) {
            case BVOp::Slt: cmp_op = BVOp::Sge; break;
            case BVOp::Sle: cmp_op = BVOp::Sgt; break;
            case BVOp::Sgt: cmp_op = BVOp::Sle; break;
            case BVOp::Sge: cmp_op = BVOp::Slt; break;
            default: return false;
        }
    }
    BVNodeId sca = strip_sext(ca), scb = strip_sext(cb);
    BVNodeId snb = strip_sext(n.b), snc = strip_sext(n.c);
    // max(x, y): (x > y) ? x : y  OR (x >= y) ? x : y OR (x < y) ? y : x OR (x <= y) ? y : x
    if ((cmp_op == BVOp::Sgt || cmp_op == BVOp::Sge) && sca == snb && scb == snc) {
        is_max = true; a = n.b; b = n.c; return true;
    }
    if ((cmp_op == BVOp::Slt || cmp_op == BVOp::Sle) && sca == snb && scb == snc) {
        is_max = false; a = n.b; b = n.c; return true;
    }
    if ((cmp_op == BVOp::Sgt || cmp_op == BVOp::Sge) && sca == snc && scb == snb) {
        is_max = false; a = n.b; b = n.c; return true;
    }
    if ((cmp_op == BVOp::Slt || cmp_op == BVOp::Sle) && sca == snc && scb == snb) {
        is_max = true; a = n.b; b = n.c; return true;
    }
    return false;
}

bool match_clamp_node(const BVContext& ctx, BVNodeId id, BVNodeId& lo, BVNodeId& hi, BVNodeId& x) {
    // Matches Math.max(lo, Math.min(hi, x)) or Math.min(hi, Math.max(lo, x)) in any arg order
    bool is_max = false;
    BVNodeId a = 0, b = 0;
    if (!is_min_max_node(ctx, id, is_max, a, b)) return false;
    if (is_max) {
        for (int swap_outer = 0; swap_outer < 2; ++swap_outer) {
            BVNodeId outer_lo = swap_outer ? b : a;
            BVNodeId inner = swap_outer ? a : b;
            bool in_max = false;
            BVNodeId ia = 0, ib = 0;
            if (is_min_max_node(ctx, inner, in_max, ia, ib) && !in_max) {
                lo = outer_lo;
                // can't distinguish hi vs x statically without checking caller context; try caller match
                hi = ia;
                x = ib;
                return true;
            }
        }
    } else {
        for (int swap_outer = 0; swap_outer < 2; ++swap_outer) {
            BVNodeId outer_hi = swap_outer ? b : a;
            BVNodeId inner = swap_outer ? a : b;
            bool in_max = false;
            BVNodeId ia = 0, ib = 0;
            if (is_min_max_node(ctx, inner, in_max, ia, ib) && in_max) {
                hi = outer_hi;
                lo = ia;
                x = ib;
                return true;
            }
        }
    }
    return false;
}

bool is_square_sub(const BVContext& ctx, BVNodeId id, BVNodeId& lhs, BVNodeId& rhs) {
    const auto& nodes = ctx.nodes();
    if (id >= nodes.size()) return false;
    const BVNode& n = nodes[id];
    if (n.op != BVOp::Mul || n.a != n.b) return false;
    const BVNode& sub = nodes[n.a];
    if (sub.op != BVOp::Sub) return false;
    lhs = sub.a;
    rhs = sub.b;
    return true;
}

bool is_prod(const BVContext& ctx, BVNodeId id, BVNodeId& u, BVNodeId& v) {
    const auto& nodes = ctx.nodes();
    if (id >= nodes.size()) return false;
    const BVNode& n = nodes[id];
    if (n.op != BVOp::Mul) return false;
    u = n.a; v = n.b;
    return true;
}

void flatten_add(const BVContext& ctx, BVNodeId id, std::vector<BVNodeId>& out) {
    const auto& nodes = ctx.nodes();
    if (id < nodes.size() && nodes[id].op == BVOp::Add) {
        flatten_add(ctx, nodes[id].a, out);
        flatten_add(ctx, nodes[id].b, out);
    } else {
        out.push_back(id);
    }
}

bool check_branch_separable_unsat(const BVContext& ctx, const std::vector<SignedAtom>& atoms) {
    const auto& nodes = ctx.nodes();
    // 1. Check all vars have tight bounded signed ranges (<= 2^20) so products/sums cannot overflow 64-bit
    std::vector<i128> v_lo(ctx.vars().size()), v_hi(ctx.vars().size());
    for (size_t i = 0; i < ctx.vars().size(); ++i) {
        if (!width_signed_range(ctx.vars()[i].width, v_lo[i], v_hi[i])) return false;
    }
    auto canon_rel = [&](BVNodeId id) -> BVNodeId {
        while (id < nodes.size() && nodes[id].op == BVOp::SExt) id = nodes[id].a;
        return id;
    };
    DiffRelGraph rel;
    for (const auto& at : atoms) {
        BVNodeId ca = canon_rel(at.a), cb = canon_rel(at.b);
        if (at.cmp == BVOp::Sle) rel.add_edge(ca, cb, 0);
        else if (at.cmp == BVOp::Slt) rel.add_edge(ca, cb, -1);
        else if (at.cmp == BVOp::Sge) rel.add_edge(cb, ca, 0);
        else if (at.cmp == BVOp::Sgt) rel.add_edge(cb, ca, -1);
        else if (at.cmp == BVOp::Eq) { rel.add_edge(ca, cb, 0); rel.add_edge(cb, ca, 0); }

        auto upd = [&](BVNodeId vid, BVNodeId cid, BVOp op) {
            if (vid >= nodes.size() || cid >= nodes.size()) return;
            if (nodes[vid].op == BVOp::SExt) vid = nodes[vid].a;
            if (nodes[vid].op != BVOp::Var || nodes[cid].op != BVOp::Const) return;
            uint32_t vi = static_cast<uint32_t>(nodes[vid].imm);
            int64_t c = sign_extend_bits(nodes[cid].imm, nodes[cid].width);
            if (op == BVOp::Eq) {
                v_lo[vi] = std::max<i128>(v_lo[vi], c);
                v_hi[vi] = std::min<i128>(v_hi[vi], c);
            } else if (op == BVOp::Sle) v_hi[vi] = std::min<i128>(v_hi[vi], c);
            else if (op == BVOp::Slt) v_hi[vi] = std::min<i128>(v_hi[vi], static_cast<i128>(c) - 1);
            else if (op == BVOp::Sge) v_lo[vi] = std::max<i128>(v_lo[vi], c);
            else if (op == BVOp::Sgt) v_lo[vi] = std::max<i128>(v_lo[vi], static_cast<i128>(c) + 1);
        };
        upd(at.a, at.b, at.cmp);
        BVOp rev = at.cmp;
        if (at.cmp == BVOp::Slt) rev = BVOp::Sgt;
        else if (at.cmp == BVOp::Sle) rev = BVOp::Sge;
        else if (at.cmp == BVOp::Sgt) rev = BVOp::Slt;
        else if (at.cmp == BVOp::Sge) rev = BVOp::Sle;
        upd(at.b, at.a, rev);
    }

    for (size_t vi = 0; vi < ctx.vars().size(); ++vi) {
        if (v_lo[vi] > v_hi[vi]) return true;
        // Require products/squares of 3 terms to fit comfortably without BV wrap
        i128 safe_lim = (ctx.vars()[vi].width <= 32) ? (1LL << 13) : (1LL << 20);
        if (ctx.vars()[vi].width <= 16) safe_lim = 100;
        if (v_lo[vi] < -safe_lim || v_hi[vi] > safe_lim) return false;
    }

    rel.solve_closure();
    if (rel.has_neg_cycle()) return true;

    // 2. Match Sum_k L_k > Sum_k R_k where each L_k <= R_k provably (Box3.clampPoint 3D!)
    for (const auto& at : atoms) {
        if (at.cmp != BVOp::Sgt && at.cmp != BVOp::Slt) continue;
        BVNodeId lhs = (at.cmp == BVOp::Sgt) ? at.a : at.b;
        BVNodeId rhs = (at.cmp == BVOp::Sgt) ? at.b : at.a;
        std::vector<BVNodeId> lterms, rterms;
        flatten_add(ctx, lhs, lterms);
        flatten_add(ctx, rhs, rterms);
        if (lterms.size() >= 2 && lterms.size() == rterms.size()) {
            bool all_ok = true;
            for (size_t k = 0; k < lterms.size(); ++k) {
                BVNodeId ll = 0, lr = 0, rl = 0, rr = 0;
                if (!is_square_sub(ctx, lterms[k], ll, lr) ||
                    !is_square_sub(ctx, rterms[k], rl, rr)) {
                    all_ok = false;
                    break;
                }
                // Check clamp(lo, hi, p) - p  vs  q - p  (or p - ...)
                auto check_sq = [&](BVNodeId c_node, BVNodeId p1, BVNodeId q_node, BVNodeId p2) -> bool {
                    if (p1 != p2) return false;
                    BVNodeId clo = 0, chi = 0, cx = 0;
                    if (!match_clamp_node(ctx, c_node, clo, chi, cx)) return false;
                    // inner pair (chi, cx) might be swapped if min(x, hi)
                    bool matched_outer = false;
                    if (rel.le(canon_rel(cx), canon_rel(p1)) && rel.le(canon_rel(p1), canon_rel(cx)) &&
                        rel.le(canon_rel(clo), canon_rel(chi)) &&
                        rel.le(canon_rel(clo), canon_rel(q_node)) && rel.le(canon_rel(q_node), canon_rel(chi))) {
                        matched_outer = true;
                    } else if (rel.le(canon_rel(chi), canon_rel(p1)) && rel.le(canon_rel(p1), canon_rel(chi)) &&
                               rel.le(canon_rel(clo), canon_rel(cx)) &&
                               rel.le(canon_rel(clo), canon_rel(q_node)) && rel.le(canon_rel(q_node), canon_rel(cx))) {
                        matched_outer = true;
                    }
                    return matched_outer;
                };
                if (!(check_sq(ll, lr, rl, rr) || check_sq(lr, ll, rr, rl) ||
                      check_sq(ll, lr, rr, rl) || check_sq(lr, ll, rl, rr))) {
                    all_ok = false;
                    break;
                }
            }
            if (all_ok) return true;
        }
    }

    // 3. Match sum_k n_k * p_k + c == 0 paired with minD > -c OR maxD < -c (Box3.intersectsPlane!)
    for (const auto& eq_at : atoms) {
        if (eq_at.cmp != BVOp::Eq) continue;
        BVNodeId sum_node = 0, zero_node = 0;
        if (nodes[eq_at.b].op == BVOp::Const && nodes[eq_at.b].imm == 0) {
            sum_node = eq_at.a; zero_node = eq_at.b;
        } else if (nodes[eq_at.a].op == BVOp::Const && nodes[eq_at.a].imm == 0) {
            sum_node = eq_at.b; zero_node = eq_at.a;
        } else {
            continue;
        }
        (void)zero_node;
        std::vector<BVNodeId> eq_terms;
        flatten_add(ctx, sum_node, eq_terms);
        if (eq_terms.size() < 2) continue;

        // Last or one term is c (non-product), others are products n_k * p_k
        BVNodeId c_term = UINT32_MAX;
        std::vector<std::pair<BVNodeId, BVNodeId>> np_pairs;
        for (BVNodeId t : eq_terms) {
            BVNodeId u = 0, v = 0;
            if (is_prod(ctx, t, u, v)) {
                np_pairs.push_back({u, v});
            } else if (c_term == UINT32_MAX) {
                c_term = t;
            } else {
                np_pairs.clear();
                break;
            }
        }
        if (np_pairs.size() < 2 || c_term == UINT32_MAX) continue;

        // Look for any atom comparing minD > neg_c (Sgt(minD, -c) or Slt(-c, minD)) or maxD < neg_c
        for (const auto& cmp_at : atoms) {
            for (int flip = 0; flip < 2; ++flip) {
                bool check_min_gt = false;
                BVNodeId d_node = 0, rhs_neg_c = 0;
                if (cmp_at.cmp == BVOp::Sgt) {
                    check_min_gt = (flip == 0);
                    d_node = flip ? cmp_at.b : cmp_at.a;
                    rhs_neg_c = flip ? cmp_at.a : cmp_at.b;
                } else if (cmp_at.cmp == BVOp::Slt) {
                    check_min_gt = (flip != 0);
                    d_node = flip ? cmp_at.b : cmp_at.a;
                    rhs_neg_c = flip ? cmp_at.a : cmp_at.b;
                } else {
                    break;
                }
                bool is_neg_c = (nodes[rhs_neg_c].op == BVOp::Neg && nodes[rhs_neg_c].a == c_term) ||
                                (nodes[rhs_neg_c].op == BVOp::Sub &&
                                 nodes[rhs_neg_c].a < nodes.size() &&
                                 nodes[nodes[rhs_neg_c].a].op == BVOp::Const &&
                                 nodes[nodes[rhs_neg_c].a].imm == 0 &&
                                 nodes[rhs_neg_c].b == c_term);
                if (!is_neg_c) continue;

                std::vector<BVNodeId> d_terms;
                flatten_add(ctx, d_node, d_terms);
                if (d_terms.size() != np_pairs.size()) continue;

                bool matched_all = true;
                for (size_t k = 0; k < np_pairs.size(); ++k) {
                    bool is_max = false;
                    BVNodeId mm1 = 0, mm2 = 0;
                    if (!is_min_max_node(ctx, d_terms[k], is_max, mm1, mm2) || is_max == check_min_gt) {
                        matched_all = false;
                        break;
                    }
                    BVNodeId u1 = 0, v1 = 0, u2 = 0, v2 = 0;
                    if (!is_prod(ctx, mm1, u1, v1) || !is_prod(ctx, mm2, u2, v2)) {
                        matched_all = false;
                        break;
                    }
                    auto [nk, pk] = np_pairs[k];
                    auto match_axis = [&](BVNodeId n_cand, BVNodeId p_cand) -> bool {
                        BVNodeId ak = 0, bk = 0;
                        if (u1 == n_cand && u2 == n_cand) { ak = v1; bk = v2; }
                        else if (v1 == n_cand && v2 == n_cand) { ak = u1; bk = u2; }
                        else if (u1 == n_cand && v2 == n_cand) { ak = v1; bk = u2; }
                        else if (v1 == n_cand && u2 == n_cand) { ak = u1; bk = v2; }
                        else return false;
                        return (rel.le(canon_rel(ak), canon_rel(p_cand)) &&
                                rel.le(canon_rel(p_cand), canon_rel(bk))) ||
                               (rel.le(canon_rel(bk), canon_rel(p_cand)) &&
                                rel.le(canon_rel(p_cand), canon_rel(ak)));
                    };
                    if (!match_axis(nk, pk) && !match_axis(pk, nk)) {
                        matched_all = false;
                        break;
                    }
                }
                if (matched_all) return true;
            }
        }
    }

    return false;
}

} // namespace

SolveOutcome try_algebraic_refute(const BVContext& ctx, BVNodeId bad_cond) {
    SolveOutcome out;
    const auto& nodes = ctx.nodes();
    if (bad_cond >= nodes.size() || nodes[bad_cond].width != 1) return out;

    // 1. Disjunctive & ITE-unwrapped Ring / E-Graph refutation
    {
        BoolBranchRefuter ref{ctx};
        std::vector<BVNodeId> pos_lits, neg_lits;
        if (ref.check_disjunctive_unsat({bad_cond}, pos_lits, neg_lits, 0)) {
            out.status = SolveOutcome::Unsat;
            return out;
        }
    }

    // Only proceed on DNF integer decomposition if vars are non-float
    for (const auto& v : ctx.vars()) {
        if (v.is_float) return out;
    }

    std::vector<std::vector<SignedAtom>> dnf;
    std::vector<SignedAtom> init_atoms;
    if (!collect_dnf_branches(ctx, {bad_cond}, init_atoms, dnf, 32)) {
        return out;
    }
    if (dnf.empty()) {
        out.status = SolveOutcome::Unsat;
        return out;
    }

    bool all_unsat = true;
    for (const auto& br : dnf) {
        if (check_branch_separable_unsat(ctx, br)) {
            continue;
        }
        if (alg_detail::branch_uses_srem_or_value_ite(ctx, br)) {
            SolveOutcome s = alg_detail::solve_srem_ite_branch_lia(ctx, bad_cond, br);
            if (s.status == SolveOutcome::Sat) return s;
            if (s.status == SolveOutcome::Unsat) continue;
        }
        all_unsat = false;
        break;
    }

    if (all_unsat) {
        out.status = SolveOutcome::Unsat;
        return out;
    }
    return out;
}

} // namespace brass::verify
