#include <brass/verify/bv_preprocess.hpp>
#include "bv_solver.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace brass::verify {

namespace {

constexpr bool safe_add_i64(int64_t a, int64_t b, int64_t& out) noexcept {
    if (b > 0 && a > INT64_MAX - b) return false;
    if (b < 0 && a < INT64_MIN - b) return false;
    out = a + b;
    return true;
}

constexpr bool safe_sub_i64(int64_t a, int64_t b, int64_t& out) noexcept {
    if (b == INT64_MIN) return false;
    return safe_add_i64(a, -b, out);
}

constexpr int64_t min_signed_w(uint32_t w) noexcept {
    return (w >= 64) ? INT64_MIN : -(1LL << (w - 1));
}

constexpr int64_t max_signed_w(uint32_t w) noexcept {
    return (w >= 64) ? INT64_MAX : ((1LL << (w - 1)) - 1LL);
}

bool sync_iv(BVInterval& iv, uint32_t w) noexcept {
    if (w == 0) return true;
    const uint64_t m = width_mask(w);
    iv.known_zeros |= ~m;
    iv.known_ones &= m;
    if ((iv.known_zeros & iv.known_ones) != 0) return false;
    iv.umin = std::max(iv.umin, iv.known_ones);
    iv.umax = std::min(iv.umax, m & ~iv.known_zeros);
    if (iv.umin > iv.umax || iv.smin > iv.smax) return false;

    if (iv.smin >= 0) {
        iv.umin = std::max(iv.umin, static_cast<uint64_t>(iv.smin));
        iv.umax = std::min(iv.umax, static_cast<uint64_t>(iv.smax));
    } else if (iv.smax < 0) {
        iv.umin = std::max(iv.umin, static_cast<uint64_t>(iv.smin) & m);
        iv.umax = std::min(iv.umax, static_cast<uint64_t>(iv.smax) & m);
    }
    if (iv.umin > iv.umax) return false;

    const uint64_t sign_bit = 1ULL << (w - 1);
    if ((iv.umax & sign_bit) == 0) {
        iv.smin = std::max(iv.smin, static_cast<int64_t>(iv.umin));
        iv.smax = std::min(iv.smax, static_cast<int64_t>(iv.umax));
    } else if ((iv.umin & sign_bit) != 0) {
        iv.smin = std::max(iv.smin, sign_extend_bits(iv.umin, w));
        iv.smax = std::min(iv.smax, sign_extend_bits(iv.umax, w));
    }
    if (iv.smin > iv.smax) return false;

    const uint64_t diff = iv.umin ^ iv.umax;
    const uint32_t db = (diff == 0) ? 0u : static_cast<uint32_t>(64 - std::countl_zero(diff));
    if (db < 64) {
        const uint64_t fixed_hi = (~width_mask(db)) & m;
        iv.known_zeros |= fixed_hi & ~iv.umin;
        iv.known_ones |= fixed_hi & iv.umin;
    }
    if ((iv.known_zeros & iv.known_ones) != 0) return false;
    iv.umin = std::max(iv.umin, iv.known_ones);
    iv.umax = std::min(iv.umax, m & ~iv.known_zeros);
    return iv.umin <= iv.umax && iv.smin <= iv.smax;
}

BVOp invert_cmp(BVOp op) noexcept {
    switch (op) {
        case BVOp::Eq:  return BVOp::Ne;
        case BVOp::Ne:  return BVOp::Eq;
        case BVOp::Ult: return BVOp::Uge;
        case BVOp::Ule: return BVOp::Ugt;
        case BVOp::Ugt: return BVOp::Ule;
        case BVOp::Uge: return BVOp::Ult;
        case BVOp::Slt: return BVOp::Sge;
        case BVOp::Sle: return BVOp::Sgt;
        case BVOp::Sgt: return BVOp::Sle;
        case BVOp::Sge: return BVOp::Slt;
        default: return op;
    }
}

BVOp flip_cmp(BVOp op) noexcept {
    switch (op) {
        case BVOp::Ult: return BVOp::Ugt;
        case BVOp::Ule: return BVOp::Uge;
        case BVOp::Ugt: return BVOp::Ult;
        case BVOp::Uge: return BVOp::Ule;
        case BVOp::Slt: return BVOp::Sgt;
        case BVOp::Sle: return BVOp::Sge;
        case BVOp::Sgt: return BVOp::Slt;
        case BVOp::Sge: return BVOp::Sle;
        default: return op;
    }
}

void collect_conjuncts(const BVContext& ctx, BVNodeId root, std::vector<BVNodeId>& out) {
    const auto& nodes = ctx.nodes();
    std::vector<BVNodeId> stack = {root};
    while (!stack.empty()) {
        BVNodeId u = stack.back();
        stack.pop_back();
        const BVNode& n = nodes[u];
        if (n.op == BVOp::And && n.width == 1) {
            stack.push_back(n.b);
            stack.push_back(n.a);
        } else {
            out.push_back(u);
        }
    }
}

// Match `node` as `var_idx + offset` where `var_idx` is a non-float BVOp::Var
// (possibly wrapped in SExt) and the addition is guaranteed not to overflow `w`.
struct AffineVar {
    bool ok = false;
    uint32_t var_idx = UINT32_MAX;
    int64_t offset = 0;
};

AffineVar match_nonoverflowing_affine(
    const BVContext& ctx,
    const std::vector<BVInterval>& ivs,
    BVNodeId id,
    uint32_t outer_w
) noexcept {
    const auto& nodes = ctx.nodes();
    const BVNode& n = nodes[id];
    if (n.op == BVOp::Var) {
        if (n.imm < ctx.vars().size() && !ctx.vars()[n.imm].is_float) {
            return {true, static_cast<uint32_t>(n.imm), 0};
        }
        return {};
    }
    if (n.op == BVOp::SExt) {
        return match_nonoverflowing_affine(ctx, ivs, n.a, outer_w);
    }
    if (n.op == BVOp::Add || n.op == BVOp::Sub) {
        BVNodeId lhs = n.a;
        BVNodeId rhs = n.b;
        int64_t c = 0;
        BVNodeId inner = UINT32_MAX;
        if (nodes[rhs].op == BVOp::Const) {
            c = sign_extend_bits(nodes[rhs].imm, n.width);
            if (n.op == BVOp::Sub) {
                if (c == INT64_MIN) return {};
                c = -c;
            }
            inner = lhs;
        } else if (n.op == BVOp::Add && nodes[lhs].op == BVOp::Const) {
            c = sign_extend_bits(nodes[lhs].imm, n.width);
            inner = rhs;
        }
        if (inner == UINT32_MAX) return {};
        AffineVar av = match_nonoverflowing_affine(ctx, ivs, inner, n.width);
        if (!av.ok) return {};
        int64_t total_off = 0;
        if (!safe_add_i64(av.offset, c, total_off)) return {};
        // Verify inner + c cannot wrap mod 2^(n.width)
        const BVNodeId var_nid = ctx.vars()[av.var_idx].node_id;
        const BVInterval& viv = ivs[var_nid];
        int64_t lo = 0, hi = 0;
        if (!safe_add_i64(viv.smin, total_off, lo) || !safe_add_i64(viv.smax, total_off, hi)) {
            return {};
        }
        if (lo < min_signed_w(n.width) || hi > max_signed_w(n.width)) return {};
        // If outer_w > n.width, non-wrapping inside n.width guarantees SExt preservation.
        (void)outer_w;
        return {true, av.var_idx, total_off};
    }
    return {};
}

bool propagate_bounds(
    const BVContext& ctx,
    const std::vector<BVNodeId>& conjuncts,
    std::vector<BVInterval>& ivs
) {
    const auto& nodes = ctx.nodes();

    auto tighten_target = [&](auto&& self, BVNodeId target, BVOp op, uint64_t uc, int64_t sc, uint32_t w) -> bool {
        const BVNode& tn = nodes[target];
        const uint32_t tw = tn.width;
        if (tn.op == BVOp::Var) {
            BVInterval& iv = ivs[target];
            switch (op) {
                case BVOp::Eq:
                    iv.umin = std::max(iv.umin, uc & width_mask(tw));
                    iv.umax = std::min(iv.umax, uc & width_mask(tw));
                    iv.smin = std::max(iv.smin, sc);
                    iv.smax = std::min(iv.smax, sc);
                    return sync_iv(iv, tw);
                case BVOp::Ne:
                    if (iv.smin == iv.smax && iv.smin == sc) return false;
                    if (iv.umin == iv.umax && iv.umin == (uc & width_mask(tw))) return false;
                    if (iv.smin == sc && sc < max_signed_w(tw)) iv.smin = sc + 1;
                    else if (iv.smax == sc && sc > min_signed_w(tw)) iv.smax = sc - 1;
                    return sync_iv(iv, tw);
                case BVOp::Ule: iv.umax = std::min(iv.umax, uc); return sync_iv(iv, tw);
                case BVOp::Ult: return uc > 0 && (iv.umax = std::min(iv.umax, uc - 1), sync_iv(iv, tw));
                case BVOp::Uge: iv.umin = std::max(iv.umin, uc); return sync_iv(iv, tw);
                case BVOp::Ugt: return uc < width_mask(w) && (iv.umin = std::max(iv.umin, uc + 1), sync_iv(iv, tw));
                case BVOp::Sle: iv.smax = std::min(iv.smax, sc); return sync_iv(iv, tw);
                case BVOp::Slt: return sc > min_signed_w(w) && (iv.smax = std::min(iv.smax, sc - 1), sync_iv(iv, tw));
                case BVOp::Sge: iv.smin = std::max(iv.smin, sc); return sync_iv(iv, tw);
                case BVOp::Sgt: return sc < max_signed_w(w) && (iv.smin = std::max(iv.smin, sc + 1), sync_iv(iv, tw));
                default: return true;
            }
        }
        if (tn.op == BVOp::SExt) {
            uint32_t aw = nodes[tn.a].width;
            int64_t amin = min_signed_w(aw);
            int64_t amax = max_signed_w(aw);
            if (op == BVOp::Eq) {
                if (sc < amin || sc > amax) return false;
                return self(self, tn.a, BVOp::Eq, static_cast<uint64_t>(sc) & width_mask(aw), sc, aw);
            }
            if (op == BVOp::Sle || op == BVOp::Slt) {
                if (op == BVOp::Slt && sc == INT64_MIN) return false;
                int64_t lim = (op == BVOp::Slt) ? (sc - 1) : sc;
                if (lim < amin) return false;
                return self(self, tn.a, BVOp::Sle, 0, std::min(lim, amax), aw);
            }
            if (op == BVOp::Sge || op == BVOp::Sgt) {
                if (op == BVOp::Sgt && sc == INT64_MAX) return false;
                int64_t lim = (op == BVOp::Sgt) ? (sc + 1) : sc;
                if (lim > amax) return false;
                return self(self, tn.a, BVOp::Sge, 0, std::max(lim, amin), aw);
            }
        }
        if (tn.op == BVOp::ZExt) {
            uint32_t aw = nodes[tn.a].width;
            uint64_t amax = width_mask(aw);
            if (op == BVOp::Eq) {
                if (uc > amax) return false;
                return self(self, tn.a, BVOp::Eq, uc, sign_extend_bits(uc, aw), aw);
            }
            if (op == BVOp::Ule || op == BVOp::Ult) {
                if (op == BVOp::Ult && uc == 0) return false;
                uint64_t lim = (op == BVOp::Ult) ? (uc - 1) : uc;
                return self(self, tn.a, BVOp::Ule, std::min(lim, amax), 0, aw);
            }
            if (op == BVOp::Uge || op == BVOp::Ugt) {
                if (op == BVOp::Ugt && uc >= amax) return false;
                uint64_t lim = (op == BVOp::Ugt) ? (uc + 1) : uc;
                if (lim > amax) return false;
                return self(self, tn.a, BVOp::Uge, lim, 0, aw);
            }
        }
        return true;
    };

    for (int iter = 0; iter < 6; ++iter) {
        for (BVNodeId c : conjuncts) {
            const BVNode& n = nodes[c];
            if (n.op == BVOp::Const && n.imm == 0) return false;
            BVOp op = n.op;
            BVNodeId a = n.a;
            BVNodeId b = n.b;
            if (op == BVOp::Not && n.width == 1) {
                BVOp inv = invert_cmp(nodes[n.a].op);
                if (inv == nodes[n.a].op) continue;
                op = inv;
                a = nodes[n.a].a;
                b = nodes[n.a].b;
            }
            switch (op) {
                case BVOp::Eq: case BVOp::Ne:
                case BVOp::Ult: case BVOp::Ule: case BVOp::Ugt: case BVOp::Uge:
                case BVOp::Slt: case BVOp::Sle: case BVOp::Sgt: case BVOp::Sge: {
                    const BVNode& na = nodes[a];
                    const BVNode& nb = nodes[b];
                    if (nb.op == BVOp::Const) {
                        uint64_t uc = nb.imm & width_mask(nb.width);
                        int64_t sc = sign_extend_bits(uc, nb.width);
                        if (!tighten_target(tighten_target, a, op, uc, sc, nb.width)) return false;
                    } else if (na.op == BVOp::Const) {
                        uint64_t uc = na.imm & width_mask(na.width);
                        int64_t sc = sign_extend_bits(uc, na.width);
                        if (!tighten_target(tighten_target, b, flip_cmp(op), uc, sc, na.width)) return false;
                    }
                    break;
                }
                default:
                    break;
            }
        }
    }
    return true;
}

struct DiffEdge {
    uint32_t from; // u
    uint32_t to;   // v
    int64_t w;     // dist[to] - dist[from] <= w
};

// Returns Unsat if negative cycle found, Sat if all conjuncts are pure difference
// constraints and Bellman-Ford yields a verified concrete model, else Unresolved.
PreprocessOutcome try_difference_logic(
    const BVContext& ctx,
    BVNodeId bad_cond,
    const std::vector<BVNodeId>& conjuncts,
    const std::vector<BVInterval>& ivs
) {
    PreprocessOutcome out;
    const uint32_t nvars = static_cast<uint32_t>(ctx.vars().size());
    if (nvars == 0 || nvars > 256) return out;
    for (const auto& v : ctx.vars()) {
        if (v.is_float) return out;
    }

    const uint32_t zero_node = nvars;
    std::vector<DiffEdge> edges;
    edges.reserve(nvars * 2 + conjuncts.size() * 2);

    // Encode box bounds: x_i - x_zero <= smax_i, x_zero - x_i <= -smin_i
    for (uint32_t i = 0; i < nvars; ++i) {
        const BVInterval& viv = ivs[ctx.vars()[i].node_id];
        if (viv.smax < INT64_MAX) {
            edges.push_back({zero_node, i, viv.smax});
        }
        if (viv.smin > INT64_MIN) {
            edges.push_back({i, zero_node, -viv.smin});
        }
    }

    const auto& nodes = ctx.nodes();
    bool all_diff = true;
    for (BVNodeId c : conjuncts) {
        const BVNode& n = nodes[c];
        if (n.op == BVOp::Const) {
            if (n.imm == 0) {
                out.kind = PreprocessOutcome::Unsat;
                return out;
            }
            continue;
        }
        BVOp op = n.op;
        BVNodeId a = n.a;
        BVNodeId b = n.b;
        if (op == BVOp::Not && n.width == 1) {
            BVOp inv = invert_cmp(nodes[n.a].op);
            if (inv != nodes[n.a].op) {
                op = inv;
                a = nodes[n.a].a;
                b = nodes[n.a].b;
            }
        }
        if (op == BVOp::Sgt || op == BVOp::Sge) {
            op = flip_cmp(op);
            std::swap(a, b);
        }

        auto add_ineq = [&](BVNodeId lhs, BVNodeId rhs, bool strict) -> bool {
            uint32_t cw = nodes[lhs].width;
            int64_t strict_adj = strict ? -1 : 0;
            if (nodes[rhs].op == BVOp::Const) {
                AffineVar av = match_nonoverflowing_affine(ctx, ivs, lhs, cw);
                if (!av.ok) return false;
                int64_t rc = sign_extend_bits(nodes[rhs].imm, cw);
                int64_t bound = 0;
                if (!safe_sub_i64(rc, av.offset, bound) || !safe_add_i64(bound, strict_adj, bound)) {
                    return false;
                }
                edges.push_back({zero_node, av.var_idx, bound});
                return true;
            }
            if (nodes[lhs].op == BVOp::Const) {
                AffineVar bv = match_nonoverflowing_affine(ctx, ivs, rhs, cw);
                if (!bv.ok) return false;
                int64_t lc = sign_extend_bits(nodes[lhs].imm, cw);
                int64_t bound = 0;
                if (!safe_sub_i64(bv.offset, lc, bound) || !safe_add_i64(bound, strict_adj, bound)) {
                    return false;
                }
                edges.push_back({bv.var_idx, zero_node, bound});
                return true;
            }
            AffineVar av = match_nonoverflowing_affine(ctx, ivs, lhs, cw);
            AffineVar bv = match_nonoverflowing_affine(ctx, ivs, rhs, cw);
            if (!av.ok || !bv.ok) return false;
            int64_t bound = 0;
            if (!safe_sub_i64(bv.offset, av.offset, bound) || !safe_add_i64(bound, strict_adj, bound)) {
                return false;
            }
            edges.push_back({bv.var_idx, av.var_idx, bound});
            return true;
        };

        bool handled = false;
        if (op == BVOp::Sle || op == BVOp::Slt) {
            handled = add_ineq(a, b, op == BVOp::Slt);
        } else if (op == BVOp::Eq) {
            handled = add_ineq(a, b, false) && add_ineq(b, a, false);
        }
        if (!handled) {
            all_diff = false;
        }
    }

    if (edges.empty()) return out;

    const uint32_t V = nvars + 1;
    std::vector<int64_t> dist(V, 0);
    for (uint32_t iter = 0; iter < V; ++iter) {
        bool changed = false;
        for (const auto& e : edges) {
            int64_t cand = 0;
            if (safe_add_i64(dist[e.from], e.w, cand) && cand < dist[e.to]) {
                dist[e.to] = cand;
                changed = true;
            }
        }
        if (!changed) {
            if (!all_diff) return out;
            std::vector<uint64_t> model(nvars, 0);
            for (uint32_t i = 0; i < nvars; ++i) {
                int64_t shifted = 0;
                if (!safe_sub_i64(dist[i], dist[zero_node], shifted)) return out;
                model[i] = static_cast<uint64_t>(shifted) & width_mask(ctx.vars()[i].width);
            }
            if (ctx.eval_concrete(bad_cond, model) != 0) {
                out.kind = PreprocessOutcome::Sat;
                out.model = std::move(model);
            }
            return out;
        }
    }

    // Check one more pass for negative cycle (only guaranteed sound if safe_add succeeded)
    for (const auto& e : edges) {
        int64_t cand = 0;
        if (safe_add_i64(dist[e.from], e.w, cand) && cand < dist[e.to]) {
            out.kind = PreprocessOutcome::Unsat;
            return out;
        }
    }
    return out;
}

bool cone_uses_var(const BVContext& ctx, BVNodeId root, uint32_t var_idx) {
    const auto& nodes = ctx.nodes();
    std::vector<uint8_t> vis(nodes.size(), 0);
    std::vector<BVNodeId> stack = {root};
    vis[root] = 1;
    while (!stack.empty()) {
        BVNodeId u = stack.back();
        stack.pop_back();
        const BVNode& n = nodes[u];
        if (n.op == BVOp::Var && n.imm == var_idx) return true;
        for (BVNodeId ch : {n.a, n.b, n.c}) {
            if (ch < nodes.size() && !vis[ch]) {
                vis[ch] = 1;
                stack.push_back(ch);
            }
        }
    }
    return false;
}

BVNodeId clone_with_subst(
    const BVContext& old_ctx,
    BVNodeId root,
    BVContext& new_ctx,
    const std::unordered_map<uint32_t, BVNodeId>& var_to_new,
    std::unordered_map<BVNodeId, BVNodeId>& memo
) {
    if (auto it = memo.find(root); it != memo.end()) return it->second;
    const BVNode& n = old_ctx.nodes()[root];
    BVNodeId res = 0;
    switch (n.op) {
        case BVOp::Const:
            res = new_ctx.make_const(n.imm, n.width);
            break;
        case BVOp::Var: {
            auto vit = var_to_new.find(static_cast<uint32_t>(n.imm));
            res = (vit != var_to_new.end()) ? vit->second : new_ctx.make_const(0, n.width);
            break;
        }
        default:
            break;
    }
    if (n.op == BVOp::Extract) {
        res = new_ctx.make_extract(
            clone_with_subst(old_ctx, n.a, new_ctx, var_to_new, memo),
            static_cast<uint32_t>(n.imm), n.extra);
    } else if (n.op == BVOp::Concat) {
        res = new_ctx.make_concat(
            clone_with_subst(old_ctx, n.a, new_ctx, var_to_new, memo),
            clone_with_subst(old_ctx, n.b, new_ctx, var_to_new, memo));
    } else if (n.op == BVOp::ZExt) {
        res = new_ctx.make_zext(clone_with_subst(old_ctx, n.a, new_ctx, var_to_new, memo), n.extra);
    } else if (n.op == BVOp::SExt) {
        res = new_ctx.make_sext(clone_with_subst(old_ctx, n.a, new_ctx, var_to_new, memo), n.extra);
    } else if (n.op == BVOp::Ite) {
        res = new_ctx.make_ite(
            clone_with_subst(old_ctx, n.a, new_ctx, var_to_new, memo),
            clone_with_subst(old_ctx, n.b, new_ctx, var_to_new, memo),
            clone_with_subst(old_ctx, n.c, new_ctx, var_to_new, memo));
    } else if (n.op == BVOp::FFma) {
        res = new_ctx.make_ternary(n.op,
            clone_with_subst(old_ctx, n.a, new_ctx, var_to_new, memo),
            clone_with_subst(old_ctx, n.b, new_ctx, var_to_new, memo),
            clone_with_subst(old_ctx, n.c, new_ctx, var_to_new, memo), n.width);
    } else if (n.op == BVOp::Not || n.op == BVOp::Neg || n.op == BVOp::Clz ||
               n.op == BVOp::Ctz || n.op == BVOp::Popcnt || n.op == BVOp::FSqrt ||
               n.op == BVOp::FAbs || n.op == BVOp::FNeg || n.op == BVOp::FFloor ||
               n.op == BVOp::FCeil || n.op == BVOp::FRound || n.op == BVOp::SiToFp ||
               n.op == BVOp::FpToSi || n.op == BVOp::FpExt || n.op == BVOp::FpTrunc ||
               n.op == BVOp::FTrunc || n.op == BVOp::FNearbyInt) {
        res = new_ctx.make_unary(n.op, clone_with_subst(old_ctx, n.a, new_ctx, var_to_new, memo), n.width);
    } else if (n.op != BVOp::Const && n.op != BVOp::Var) {
        res = new_ctx.make_binary(n.op,
            clone_with_subst(old_ctx, n.a, new_ctx, var_to_new, memo),
            clone_with_subst(old_ctx, n.b, new_ctx, var_to_new, memo), n.width);
    }
    memo[root] = res;
    return res;
}

} // namespace

PreprocessOutcome preprocess_and_solve(
    const BVContext& ctx,
    BVNodeId bad_cond,
    uint32_t max_sat_conflicts,
    bool allow_substitution
) {
    PreprocessOutcome out;
    if (bad_cond >= ctx.nodes().size()) return out;
    if (ctx.nodes()[bad_cond].width != 1) return out;

    std::vector<BVNodeId> conjuncts;
    collect_conjuncts(ctx, bad_cond, conjuncts);
    if (conjuncts.empty()) return out;

    std::vector<BVInterval> ivs(ctx.nodes().size());
    for (size_t i = 0; i < ctx.nodes().size(); ++i) {
        ivs[i] = ctx.interval(static_cast<BVNodeId>(i));
    }

    if (!propagate_bounds(ctx, conjuncts, ivs)) {
        out.kind = PreprocessOutcome::Unsat;
        return out;
    }

    PreprocessOutcome diff_res = try_difference_logic(ctx, bad_cond, conjuncts, ivs);
    if (diff_res.kind != PreprocessOutcome::Unresolved) {
        return diff_res;
    }

    if (!allow_substitution || conjuncts.size() < 2 || ctx.vars().size() < 2) {
        return out;
    }

    // Look for acyclic top-level `var == expr` equalities (without SExt ambiguity).
    const auto& nodes = ctx.nodes();
    std::vector<uint8_t> is_subst(ctx.vars().size(), 0);
    std::vector<std::pair<uint32_t, BVNodeId>> subst_order;
    std::vector<uint8_t> dropped_conj(conjuncts.size(), 0);

    for (size_t ci = 0; ci < conjuncts.size(); ++ci) {
        const BVNode& n = nodes[conjuncts[ci]];
        if (n.op != BVOp::Eq) continue;
        BVNodeId va = n.a;
        BVNodeId vb = n.b;
        uint32_t target_v = UINT32_MAX;
        BVNodeId rhs_expr = UINT32_MAX;
        if (nodes[va].op == BVOp::Var && !ctx.vars()[nodes[va].imm].is_float && !is_subst[nodes[va].imm]) {
            target_v = static_cast<uint32_t>(nodes[va].imm);
            rhs_expr = vb;
        } else if (nodes[vb].op == BVOp::Var && !ctx.vars()[nodes[vb].imm].is_float && !is_subst[nodes[vb].imm]) {
            target_v = static_cast<uint32_t>(nodes[vb].imm);
            rhs_expr = va;
        }
        if (target_v == UINT32_MAX) continue;
        if (cone_uses_var(ctx, rhs_expr, target_v)) continue;
        // Avoid cycles with previously substituted variables.
        bool depends_on_earlier_cycle = false;
        for (const auto& [sv, sexpr] : subst_order) {
            if (cone_uses_var(ctx, sexpr, target_v) && cone_uses_var(ctx, rhs_expr, sv)) {
                depends_on_earlier_cycle = true;
                break;
            }
        }
        if (depends_on_earlier_cycle) continue;
        is_subst[target_v] = 1;
        subst_order.push_back({target_v, rhs_expr});
        dropped_conj[ci] = 1;
    }

    if (subst_order.empty()) return out;

    // Build reduced BVContext with remaining conjuncts.
    BVContext sub_ctx;
    std::unordered_map<uint32_t, BVNodeId> var_map;
    std::vector<uint32_t> orig_var_for_sub;
    for (uint32_t vi = 0; vi < ctx.vars().size(); ++vi) {
        if (!is_subst[vi]) {
            const auto& v = ctx.vars()[vi];
            BVNodeId nv = sub_ctx.make_var(v.name, v.width, v.is_float);
            var_map[vi] = nv;
            orig_var_for_sub.push_back(vi);
        }
    }

    std::unordered_map<BVNodeId, BVNodeId> memo;
    // Clone substituted expressions in dependency order so transitive refs resolve cleanly.
    std::vector<uint8_t> mapped(subst_order.size(), 0);
    std::vector<size_t> topo_order;
    topo_order.reserve(subst_order.size());
    for (size_t pass = 0; pass < subst_order.size(); ++pass) {
        for (size_t si = 0; si < subst_order.size(); ++si) {
            if (mapped[si]) continue;
            auto [sv, sexpr] = subst_order[si];
            bool ready = true;
            for (size_t sj = 0; sj < subst_order.size(); ++sj) {
                if (!mapped[sj] && sj != si && cone_uses_var(ctx, sexpr, subst_order[sj].first)) {
                    ready = false;
                    break;
                }
            }
            if (!ready) continue;
            var_map[sv] = clone_with_subst(ctx, sexpr, sub_ctx, var_map, memo);
            mapped[si] = 1;
            topo_order.push_back(si);
        }
    }
    if (topo_order.size() != subst_order.size()) return out; // cycle detected; bail safely

    BVNodeId sub_bad = sub_ctx.make_const(1, 1);
    for (size_t ci = 0; ci < conjuncts.size(); ++ci) {
        if (dropped_conj[ci]) continue;
        BVNodeId c_new = clone_with_subst(ctx, conjuncts[ci], sub_ctx, var_map, memo);
        sub_bad = sub_ctx.make_binary(BVOp::And, sub_bad, c_new, 1);
    }

    // Solve simplified formula via concrete + bit-blast (avoid re-entering substitution).
    PreprocessOutcome sub_pp = preprocess_and_solve(sub_ctx, sub_bad, max_sat_conflicts, false);
    SolveOutcome sub_res;
    if (sub_pp.kind == PreprocessOutcome::Sat) {
        sub_res.status = SolveOutcome::Sat;
        sub_res.model = std::move(sub_pp.model);
    } else if (sub_pp.kind == PreprocessOutcome::Unsat) {
        sub_res.status = SolveOutcome::Unsat;
    } else {
        // Call internal solver directly if sub_ctx strictly shrank variable count!
        if (orig_var_for_sub.size() >= ctx.vars().size()) return out;
        sub_res = solve_nonzero_internal(sub_ctx, sub_bad, max_sat_conflicts, false);
    }

    if (sub_res.status == SolveOutcome::Unsat) {
        out.kind = PreprocessOutcome::Unsat;
        return out;
    }
    if (sub_res.status == SolveOutcome::Sat) {
        std::vector<uint64_t> orig_model(ctx.vars().size(), 0);
        for (size_t svi = 0; svi < orig_var_for_sub.size(); ++svi) {
            orig_model[orig_var_for_sub[svi]] = (svi < sub_res.model.size()) ? sub_res.model[svi] : 0ULL;
        }
        // Reconstruct substituted vars in topological dependency order
        for (size_t si : topo_order) {
            auto [sv, sexpr] = subst_order[si];
            orig_model[sv] = ctx.eval_concrete(sexpr, orig_model) & width_mask(ctx.vars()[sv].width);
        }
        if (ctx.eval_concrete(bad_cond, orig_model) != 0) {
            out.kind = PreprocessOutcome::Sat;
            out.model = std::move(orig_model);
        }
    }
    return out;
}

} // namespace brass::verify
