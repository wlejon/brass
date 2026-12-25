#include "mir_loop_equiv_internal.hpp"
#include <brass/mir/block.hpp>
#include <brass/mir/function.hpp>
#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brass::verify::detail {

bool is_const_zero(const BVContext& ctx, BVNodeId id) {
    return ctx.nodes()[id].op == BVOp::Const && ctx.nodes()[id].imm == 0;
}

bool is_const_one(const BVContext& ctx, BVNodeId id) {
    return ctx.nodes()[id].op == BVOp::Const && ctx.nodes()[id].imm == 1;
}

BVNodeId bv_and(BVContext& ctx, BVNodeId a, BVNodeId b) {
    if (is_const_zero(ctx, a) || is_const_zero(ctx, b)) return ctx.make_const(0, 1);
    if (is_const_one(ctx, a)) return b;
    if (is_const_one(ctx, b)) return a;
    return ctx.make_binary(BVOp::And, a, b, 1);
}

BVNodeId bv_or(BVContext& ctx, BVNodeId a, BVNodeId b) {
    if (is_const_one(ctx, a) || is_const_one(ctx, b)) return ctx.make_const(1, 1);
    if (is_const_zero(ctx, a)) return b;
    if (is_const_zero(ctx, b)) return a;
    return ctx.make_binary(BVOp::Or, a, b, 1);
}

namespace {

void flatten_and_conjuncts(const BVContext& ctx, BVNodeId n, std::vector<BVNodeId>& out) {
    const BVNode& nd = ctx.nodes()[n];
    if (nd.op == BVOp::And && nd.width == 1) {
        flatten_and_conjuncts(ctx, nd.a, out);
        flatten_and_conjuncts(ctx, nd.b, out);
        return;
    }
    if (!is_const_one(ctx, n)) out.push_back(n);
}

int bv_op_arity(BVOp op) {
    switch (op) {
        case BVOp::Const:
        case BVOp::Var:
        case BVOp::ArrayVar:
        case BVOp::UF:
            return 0;
        case BVOp::Extract:
        case BVOp::ZExt:
        case BVOp::SExt:
        case BVOp::Not:
        case BVOp::Neg:
        case BVOp::Clz:
        case BVOp::Ctz:
        case BVOp::Popcnt:
        case BVOp::FSqrt:
        case BVOp::FAbs:
        case BVOp::FNeg:
        case BVOp::FFloor:
        case BVOp::FCeil:
        case BVOp::FRound:
        case BVOp::SiToFp:
        case BVOp::FpToSi:
        case BVOp::FpExt:
        case BVOp::FpTrunc:
        case BVOp::FTrunc:
        case BVOp::FNearbyInt:
            return 1;
        case BVOp::Ite:
        case BVOp::FFma:
        case BVOp::Store:
            return 3;
        default:
            return 2;
    }
}

void collect_vars_in_cone(const BVContext& ctx, BVNodeId root, std::unordered_set<uint32_t>& vars) {
    std::vector<BVNodeId> stk = {root};
    std::unordered_set<BVNodeId> seen;
    const auto& nodes = ctx.nodes();
    while (!stk.empty()) {
        BVNodeId id = stk.back();
        stk.pop_back();
        if (id >= nodes.size() || !seen.insert(id).second) continue;
        const BVNode& nd = nodes[id];
        if (nd.op == BVOp::Var) {
            vars.insert(static_cast<uint32_t>(nd.imm));
            continue;
        }
        if (nd.op == BVOp::UF) {
            for (BVNodeId arg : ctx.uf_args(id)) stk.push_back(arg);
            continue;
        }
        int ar = bv_op_arity(nd.op);
        if (ar >= 1) stk.push_back(nd.a);
        if (ar >= 2) stk.push_back(nd.b);
        if (ar >= 3) stk.push_back(nd.c);
    }
}

BVNodeId find_value_ite_in_cone(const BVContext& ctx, BVNodeId root) {
    std::vector<BVNodeId> stk = {root};
    std::unordered_set<BVNodeId> seen;
    const auto& nodes = ctx.nodes();
    while (!stk.empty()) {
        BVNodeId id = stk.back();
        stk.pop_back();
        if (id >= nodes.size() || !seen.insert(id).second) continue;
        const BVNode& nd = nodes[id];
        if (nd.op == BVOp::Ite && nd.width > 1) return id;
        if (nd.op == BVOp::UF) {
            for (BVNodeId arg : ctx.uf_args(id)) stk.push_back(arg);
            continue;
        }
        int ar = bv_op_arity(nd.op);
        if (ar >= 1) stk.push_back(nd.a);
        if (ar >= 2) stk.push_back(nd.b);
        if (ar >= 3) stk.push_back(nd.c);
    }
    return UINT32_MAX;
}

} // namespace

BVNodeId substitute_node(BVContext& ctx, BVNodeId root, BVNodeId target, BVNodeId replacement,
                         std::unordered_map<BVNodeId, BVNodeId>& memo) {
    if (root == target) return replacement;
    if (auto it = memo.find(root); it != memo.end()) return it->second;
    const BVNode nd = ctx.nodes()[root];
    if (nd.op == BVOp::Const || nd.op == BVOp::Var || nd.op == BVOp::ArrayVar) {
        return memo[root] = root;
    }
    if (nd.op == BVOp::UF) {
        const auto old_args = ctx.uf_args(root);
        std::vector<BVNodeId> new_args;
        new_args.reserve(old_args.size());
        bool changed = false;
        for (BVNodeId arg : old_args) {
            BVNodeId na = substitute_node(ctx, arg, target, replacement, memo);
            changed = changed || (na != arg);
            new_args.push_back(na);
        }
        if (!changed) return memo[root] = root;
        return memo[root] = ctx.make_uf(ctx.uf_symbol_name(nd.imm), new_args, nd.width);
    }
    int ar = bv_op_arity(nd.op);
    BVNodeId na = (ar >= 1) ? substitute_node(ctx, nd.a, target, replacement, memo) : nd.a;
    BVNodeId nb = (ar >= 2) ? substitute_node(ctx, nd.b, target, replacement, memo) : nd.b;
    BVNodeId nc = (ar >= 3) ? substitute_node(ctx, nd.c, target, replacement, memo) : nd.c;
    if (na == nd.a && nb == nd.b && nc == nd.c) {
        return memo[root] = root;
    }
    BVNodeId rebuilt = root;
    if (nd.op == BVOp::Ite) {
        rebuilt = ctx.make_ite(na, nb, nc);
    } else if (nd.op == BVOp::Extract) {
        rebuilt = ctx.make_extract(na, static_cast<uint32_t>(nd.imm), nd.extra);
    } else if (nd.op == BVOp::ZExt) {
        rebuilt = ctx.make_zext(na, nd.width - ctx.width(na));
    } else if (nd.op == BVOp::SExt) {
        rebuilt = ctx.make_sext(na, nd.width - ctx.width(na));
    } else if (nd.op == BVOp::Concat) {
        rebuilt = ctx.make_concat(na, nb);
    } else if (nd.op == BVOp::Select) {
        rebuilt = ctx.make_select(na, nb);
    } else if (nd.op == BVOp::Store) {
        rebuilt = ctx.make_store(na, nb, nc);
    } else if (ar == 1) {
        rebuilt = ctx.make_unary(nd.op, na, nd.width);
    } else if (ar == 2) {
        rebuilt = ctx.make_binary(nd.op, na, nb, nd.width);
    } else if (ar == 3) {
        rebuilt = ctx.make_ternary(nd.op, na, nb, nc, nd.width);
    }
    return memo[root] = rebuilt;
}

namespace {

bool solve_leaf_unsat(BVContext& ctx, BVNodeId query, uint32_t max_conflicts, int ite_depth) {
    if (is_const_zero(ctx, query)) return true;
    SolveOutcome so = solve_nonzero(ctx, query, max_conflicts);
    if (so.status == SolveOutcome::Unsat) return true;
    if (so.status == SolveOutcome::Sat || ite_depth <= 0) return false;

    // Shannon cofactoring on a single value ITE (e.g. `select(n < MIN+3, MIN+3, n)`):
    // query[ite(c,t,f)] is UNSAT iff (c && query[t]) and (!c && query[f]) are both UNSAT.
    BVNodeId ite_id = find_value_ite_in_cone(ctx, query);
    if (ite_id == UINT32_MAX) return false;
    const BVNode ite_nd = ctx.nodes()[ite_id];
    BVNodeId cond_c = ite_nd.a;
    BVNodeId then_v = ite_nd.b;
    BVNodeId else_v = ite_nd.c;

    std::unordered_map<BVNodeId, BVNodeId> memo_t;
    BVNodeId qt = bv_and(ctx, cond_c, substitute_node(ctx, query, ite_id, then_v, memo_t));
    if (!solve_leaf_unsat(ctx, qt, max_conflicts, ite_depth - 1)) return false;

    std::unordered_map<BVNodeId, BVNodeId> memo_f;
    BVNodeId qf = bv_and(ctx, ctx.make_unary(BVOp::Not, cond_c, 1),
                         substitute_node(ctx, query, ite_id, else_v, memo_f));
    return solve_leaf_unsat(ctx, qf, max_conflicts, ite_depth - 1);
}

void collect_or_leaves(BVContext& ctx, BVNodeId bad, std::vector<BVNodeId>& leaves, size_t max_leaves) {
    if (leaves.size() >= max_leaves) {
        leaves.push_back(bad);
        return;
    }
    if (is_const_zero(ctx, bad)) return;
    const BVNode nd = ctx.nodes()[bad];
    if (nd.op == BVOp::Or && nd.width == 1) {
        collect_or_leaves(ctx, nd.a, leaves, max_leaves);
        collect_or_leaves(ctx, nd.b, leaves, max_leaves);
        return;
    }
    if (nd.op == BVOp::Not && nd.width == 1) {
        const BVNode inner = ctx.nodes()[nd.a];
        if (inner.op == BVOp::Not && inner.width == 1) {
            collect_or_leaves(ctx, inner.a, leaves, max_leaves);
            return;
        }
        if (inner.op == BVOp::And && inner.width == 1) {
            BVNodeId na = ctx.make_unary(BVOp::Not, inner.a, 1);
            BVNodeId nb = ctx.make_unary(BVOp::Not, inner.b, 1);
            collect_or_leaves(ctx, na, leaves, max_leaves);
            collect_or_leaves(ctx, nb, leaves, max_leaves);
            return;
        }
    }
    if (nd.op == BVOp::And && nd.width == 1) {
        // Distribute `And(a, Or(b1, b2))` if either side is a top-level Or.
        if (ctx.nodes()[nd.b].op == BVOp::Or && ctx.nodes()[nd.b].width == 1) {
            BVNodeId b1 = ctx.nodes()[nd.b].a;
            BVNodeId b2 = ctx.nodes()[nd.b].b;
            collect_or_leaves(ctx, bv_and(ctx, nd.a, b1), leaves, max_leaves);
            collect_or_leaves(ctx, bv_and(ctx, nd.a, b2), leaves, max_leaves);
            return;
        }
        if (ctx.nodes()[nd.a].op == BVOp::Or && ctx.nodes()[nd.a].width == 1) {
            BVNodeId a1 = ctx.nodes()[nd.a].a;
            BVNodeId a2 = ctx.nodes()[nd.a].b;
            collect_or_leaves(ctx, bv_and(ctx, a1, nd.b), leaves, max_leaves);
            collect_or_leaves(ctx, bv_and(ctx, a2, nd.b), leaves, max_leaves);
            return;
        }
    }
    leaves.push_back(bad);
}

} // namespace

bool is_unsat_decomposed(BVContext& ctx, BVNodeId dom, BVNodeId bad, uint32_t max_conflicts) {
    if (is_const_zero(ctx, dom) || is_const_zero(ctx, bad)) return true;

    std::vector<BVNodeId> dom_conj;
    flatten_and_conjuncts(ctx, dom, dom_conj);
    std::vector<std::unordered_set<uint32_t>> dom_vars(dom_conj.size());
    for (size_t i = 0; i < dom_conj.size(); ++i) {
        collect_vars_in_cone(ctx, dom_conj[i], dom_vars[i]);
    }

    std::vector<BVNodeId> leaves;
    collect_or_leaves(ctx, bad, leaves, 48);
    if (leaves.empty()) return true;

    for (BVNodeId leaf : leaves) {
        if (is_const_zero(ctx, leaf)) continue;
        // Slice domain to conjuncts sharing variables transitively with `leaf`.
        // Dropping disjoint conjuncts only weakens the assumptions, so UNSAT
        // on the slice implies UNSAT on the full conjunction.
        std::unordered_set<uint32_t> active_vars;
        collect_vars_in_cone(ctx, leaf, active_vars);
        std::vector<bool> keep(dom_conj.size(), false);
        for (int pass = 0; pass < 3; ++pass) {
            bool added = false;
            for (size_t i = 0; i < dom_conj.size(); ++i) {
                if (keep[i]) continue;
                bool touches = dom_vars[i].empty();
                for (uint32_t v : dom_vars[i]) {
                    if (active_vars.count(v)) { touches = true; break; }
                }
                if (touches) {
                    keep[i] = true;
                    active_vars.insert(dom_vars[i].begin(), dom_vars[i].end());
                    added = true;
                }
            }
            if (!added) break;
        }
        BVNodeId sliced_dom = ctx.make_const(1, 1);
        for (size_t i = 0; i < dom_conj.size(); ++i) {
            if (keep[i]) sliced_dom = bv_and(ctx, sliced_dom, dom_conj[i]);
        }
        BVNodeId q_sliced = bv_and(ctx, sliced_dom, leaf);
        if (solve_leaf_unsat(ctx, q_sliced, max_conflicts, 2)) continue;
        // If slice was insufficient (rare cross-variable link), retry with full `dom`.
        BVNodeId q_full = bv_and(ctx, dom, leaf);
        if (q_full != q_sliced && solve_leaf_unsat(ctx, q_full, max_conflicts, 2)) continue;
        return false;
    }
    return true;
}

StepProbe probe_single_step(
    BVContext& ctx,
    const Function& fn,
    const BasicBlock* hdr,
    const std::vector<BVNodeId>& param_vars,
    const std::vector<std::vector<BVNodeId>>& param_vec_vars,
    const MergedCapture& init_mc,
    const std::unordered_set<const BasicBlock*>& extra_captures,
    const EquivOptions& opts,
    const std::string& tag) {

    StepProbe sp;
    size_t np = hdr->param_count();
    sp.sym_args.assign(np, UINT32_MAX);
    sp.sym_vec_args.resize(np);

    std::unordered_map<const Value*, BVNodeId> vals = init_mc.vals;
    SymVecMap vecs = init_mc.vec_vals;
    for (size_t k = 0; k < np; ++k) {
        Type pt = hdr->param(k)->type();
        if (pt.is_vector()) {
            uint32_t lanes = pt.vector_lanes();
            uint32_t ew = type_bv_width(pt.element_type());
            if (lanes == 0 || ew == 0) return sp;
            sp.sym_vec_args[k].resize(lanes);
            for (uint32_t l = 0; l < lanes; ++l) {
                sp.sym_vec_args[k][l] = ctx.make_var(
                    tag + "_h" + std::to_string(k) + "_l" + std::to_string(l),
                    ew, pt.element_type().is_float());
            }
            vecs[hdr->param(k)] = sp.sym_vec_args[k];
        } else {
            uint32_t w = type_bv_width(pt);
            if (w == 0) return sp;
            sp.sym_args[k] = ctx.make_var(tag + "_h" + std::to_string(k), w, pt.is_float());
            vals[hdr->param(k)] = sp.sym_args[k];
        }
    }

    InitMemEnv mem;
    EquivOptions ro = opts;
    ro.loop_unroll_bound = 0;
    SymExecRegionConfig cfg;
    cfg.start_block = hdr;
    cfg.capture_block = hdr;
    cfg.capture_blocks = extra_captures;
    cfg.capture_on_first_visit = false;
    cfg.capture_at_level = 1;
    cfg.param_vec_vars = param_vec_vars;
    cfg.initial_vals = std::move(vals);
    cfg.initial_vec_vals = std::move(vecs);

    sp.out = symbolically_execute_mir_region(ctx, fn, param_vars, mem, ro, cfg);
    if (!sp.out.supported) return sp;
    sp.self_next = merge_captured_edges_for_block(ctx, hdr, sp.out.captured_edges);
    sp.supported = true;
    return sp;
}

uint32_t detect_const_iv_step(
    BVContext& ctx,
    const BasicBlock* hdr,
    const StepProbe& sp,
    size_t idx,
    BVNodeId domain_cond,
    uint32_t max_conflicts) {
    Type pt = hdr->param(idx)->type();
    if (!pt.is_integer() || pt.is_vector()) return 0;
    uint32_t w = type_bv_width(pt);
    BVNodeId active = bv_and(ctx, domain_cond, sp.self_next.cond);
    if (is_const_zero(ctx, active)) return 0;
    static constexpr uint32_t kSteps[] = {1, 2, 4, 8};
    for (uint32_t s : kSteps) {
        BVNodeId expected = ctx.make_binary(BVOp::Add, sp.sym_args[idx], ctx.make_const(s, w), w);
        BVNodeId ne = ctx.make_binary(BVOp::Ne, sp.self_next.args[idx], expected, 1);
        if (is_unsat_decomposed(ctx, active, ne, std::min(max_conflicts, 1500u))) {
            return s;
        }
    }
    return 0;
}

AffineLink detect_affine_param(
    BVContext& ctx,
    const BasicBlock* hdr,
    const StepProbe& sp,
    const std::vector<BVNodeId>& param_vars,
    size_t iv_idx,
    uint32_t iv_step,
    size_t p_idx,
    BVNodeId domain_cond,
    uint32_t max_conflicts) {
    AffineLink link;
    Type pt = hdr->param(p_idx)->type();
    if (pt.is_vector() || pt.is_float()) return link;
    uint32_t w = type_bv_width(pt);
    if (w != 32 && w != 64) return link;
    BVNodeId active = bv_and(ctx, domain_cond, sp.self_next.cond);
    if (is_const_zero(ctx, active)) return link;

    std::vector<BVNodeId> stride_cands;
    static constexpr int64_t kConstStrides[] = {1, 2, 4, 8, 16, 32, -1, -4, -8};
    for (int64_t cs : kConstStrides) {
        stride_cands.push_back(ctx.make_const(static_cast<uint64_t>(cs), w));
    }
    for (BVNodeId pv : param_vars) {
        if (pv == UINT32_MAX) continue;
        BVNodeId p_coerced = coerce_width(ctx, pv, w, true);
        stride_cands.push_back(p_coerced);
        stride_cands.push_back(ctx.make_binary(BVOp::Shl, p_coerced, ctx.make_const(2, w), w));
        stride_cands.push_back(ctx.make_binary(BVOp::Shl, p_coerced, ctx.make_const(3, w), w));
    }

    for (BVNodeId sc : stride_cands) {
        BVNodeId delta = (iv_step == 1)
            ? sc
            : ctx.make_binary(BVOp::Mul, sc, ctx.make_const(iv_step, w), w);
        BVNodeId expected = ctx.make_binary(BVOp::Add, sp.sym_args[p_idx], delta, w);
        BVNodeId ne = ctx.make_binary(BVOp::Ne, sp.self_next.args[p_idx], expected, 1);
        if (is_unsat_decomposed(ctx, active, ne, std::min(max_conflicts, 1000u))) {
            link.valid = true;
            link.iv_idx_a = iv_idx;
            link.stride = sc;
            link.width = w;
            return link;
        }
    }
    return link;
}

BVNodeId compute_affine_value(
    BVContext& ctx,
    BVNodeId init_p,
    BVNodeId sym_iv,
    BVNodeId init_iv,
    const AffineLink& link) {
    BVNodeId iv_diff = ctx.make_binary(
        BVOp::Sub,
        coerce_width(ctx, sym_iv, link.width, true),
        coerce_width(ctx, init_iv, link.width, true),
        link.width);
    BVNodeId off = ctx.make_binary(BVOp::Mul, iv_diff, link.stride, link.width);
    return ctx.make_binary(BVOp::Add, coerce_width(ctx, init_p, link.width, false), off, link.width);
}

BVNodeId infer_iv_nonneg_invariant(
    BVContext& ctx,
    const BasicBlock* hdr,
    const MergedCapture& init_mc,
    const StepProbe& sp,
    size_t iv_idx,
    BVNodeId enter_cond,
    uint32_t max_conflicts) {
    Type pt = hdr->param(iv_idx)->type();
    if (!pt.is_integer() || pt.is_vector()) return ctx.make_const(1, 1);
    uint32_t w = type_bv_width(pt);
    BVNodeId init_ge0 = ctx.make_binary(BVOp::Sge, init_mc.args[iv_idx], ctx.make_const(0, w), 1);
    if (!is_unsat_decomposed(ctx, enter_cond, ctx.make_unary(BVOp::Not, init_ge0, 1),
                             std::min(max_conflicts, 1000u))) {
        return ctx.make_const(1, 1);
    }

    BVNodeId sym_ge_init = ctx.make_binary(BVOp::Sge, sp.sym_args[iv_idx], init_mc.args[iv_idx], 1);
    BVNodeId nxt_ge_init = ctx.make_binary(BVOp::Sge, sp.self_next.args[iv_idx], init_mc.args[iv_idx], 1);
    BVNodeId step_dom = bv_and(ctx, bv_and(ctx, enter_cond, sp.self_next.cond), sym_ge_init);
    if (!is_unsat_decomposed(ctx, step_dom, ctx.make_unary(BVOp::Not, nxt_ge_init, 1),
                             std::min(max_conflicts, 1500u))) {
        return ctx.make_const(1, 1);
    }
    return sym_ge_init;
}

EquivResult verify_single_header_affine_coupled(
    const Function& before,
    const Function& after,
    const BasicBlock* hb,
    const BasicBlock* ha,
    const EquivOptions& opts) {
    EquivResult res;
    res.status = EquivStatus::Unknown;

    BVContext ctx;
    std::vector<BVNodeId> param_vars;
    std::vector<std::vector<BVNodeId>> param_vec_vars;
    if (!init_fn_sym_params(ctx, before, param_vars, param_vec_vars)) {
        res.status = EquivStatus::Unsupported;
        return res;
    }

    EquivOptions ro = opts;
    ro.loop_unroll_bound = 0;

    InitMemEnv pre_mem;
    SymExecRegionConfig pre_cfg_b;
    pre_cfg_b.start_block = before.entry_block();
    pre_cfg_b.capture_block = hb;
    pre_cfg_b.capture_on_first_visit = true;
    pre_cfg_b.param_vec_vars = param_vec_vars;
    SymExecOutput pre_b = symbolically_execute_mir_region(ctx, before, param_vars, pre_mem, ro, pre_cfg_b);
    if (!pre_b.supported) { res.status = EquivStatus::Unsupported; return res; }

    SymExecRegionConfig pre_cfg_a;
    pre_cfg_a.start_block = after.entry_block();
    pre_cfg_a.capture_block = ha;
    pre_cfg_a.capture_on_first_visit = true;
    pre_cfg_a.param_vec_vars = param_vec_vars;
    SymExecOutput pre_a = symbolically_execute_mir_region(ctx, after, param_vars, pre_mem, ro, pre_cfg_a);
    if (!pre_a.supported) { res.status = EquivStatus::Unsupported; return res; }

    MergedCapture init_b = merge_captured_edges_for_block(ctx, hb, pre_b.captured_edges);
    MergedCapture init_a = merge_captured_edges_for_block(ctx, ha, pre_a.captured_edges);

    BVNodeId base_diff = build_region_obs_diff(ctx, ctx.make_const(1, 1), pre_mem, pre_b, pre_a,
                                               before.return_type(), opts);
    BVNodeId pre_no_abort = bv_and(ctx,
        bv_and(ctx, ctx.make_unary(BVOp::Not, pre_b.guard_failed, 1),
                    ctx.make_unary(BVOp::Not, pre_a.guard_failed, 1)),
        bv_and(ctx, ctx.make_unary(BVOp::Not, pre_b.trapped, 1),
                    ctx.make_unary(BVOp::Not, pre_a.trapped, 1)));
    BVNodeId cond_ne = ctx.make_binary(BVOp::Xor, init_b.cond, init_a.cond, 1);
    base_diff = bv_or(ctx, base_diff, bv_and(ctx, pre_no_abort, cond_ne));
    if (!is_unsat_decomposed(ctx, ctx.make_const(1, 1), base_diff, opts.max_sat_conflicts)) return res;

    BVNodeId enter_ok = bv_and(ctx, pre_no_abort, bv_and(ctx, init_b.cond, init_a.cond));

    const size_t nb = hb->param_count();
    const size_t na = ha->param_count();
    std::vector<size_t> map_b_to_a(nb, SIZE_MAX);
    std::vector<bool> used_a(na, false);
    for (size_t k = 0; k < nb; ++k) {
        Type tb = hb->param(k)->type();
        for (size_t j = 0; j < na; ++j) {
            if (used_a[j] || ha->param(j)->type() != tb) continue;
            BVNodeId ne = compare_captured_arg(ctx, tb, init_b.args[k], init_a.args[j],
                                               init_b.vec_args[k], init_a.vec_args[j]);
            if (is_unsat_decomposed(ctx, enter_ok, ne, std::min(opts.max_sat_conflicts, 1000u))) {
                map_b_to_a[k] = j;
                used_a[j] = true;
                break;
            }
        }
        if (map_b_to_a[k] == SIZE_MAX) return res;
    }

    StepProbe sp_a = probe_single_step(ctx, after, ha, param_vars, param_vec_vars, init_a, {}, opts, "aff_a");
    if (!sp_a.supported) return res;

    size_t iv_b = SIZE_MAX;
    size_t iv_a = SIZE_MAX;
    for (size_t k = 0; k < nb; ++k) {
        if (detect_const_iv_step(ctx, ha, sp_a, map_b_to_a[k], enter_ok, opts.max_sat_conflicts) == 1) {
            iv_b = k;
            iv_a = map_b_to_a[k];
            break;
        }
    }

    std::vector<AffineLink> affine_a(na);
    for (size_t j = 0; j < na; ++j) {
        if (used_a[j]) continue;
        if (iv_a == SIZE_MAX) return res;
        affine_a[j] = detect_affine_param(ctx, ha, sp_a, param_vars, iv_a, 1, j, enter_ok, opts.max_sat_conflicts);
        if (!affine_a[j].valid) return res;
    }

    std::vector<BVNodeId> sym_b(nb, UINT32_MAX);
    std::vector<std::vector<BVNodeId>> sym_b_vec(nb);
    std::unordered_map<const Value*, BVNodeId> vals_b = init_b.vals;
    std::unordered_map<const Value*, BVNodeId> vals_a = init_a.vals;
    SymVecMap vecs_b = init_b.vec_vals;
    SymVecMap vecs_a = init_a.vec_vals;

    for (size_t k = 0; k < nb; ++k) {
        Type pt = hb->param(k)->type();
        if (pt.is_vector()) {
            uint32_t lanes = pt.vector_lanes();
            uint32_t ew = type_bv_width(pt.element_type());
            sym_b_vec[k].resize(lanes);
            for (uint32_t l = 0; l < lanes; ++l) {
                sym_b_vec[k][l] = ctx.make_var("cb_h" + std::to_string(k) + "_l" + std::to_string(l),
                                               ew, pt.element_type().is_float());
            }
            vecs_b[hb->param(k)] = sym_b_vec[k];
            vecs_a[ha->param(map_b_to_a[k])] = sym_b_vec[k];
        } else {
            uint32_t w = type_bv_width(pt);
            sym_b[k] = ctx.make_var("cb_h" + std::to_string(k), w, pt.is_float());
            vals_b[hb->param(k)] = sym_b[k];
            vals_a[ha->param(map_b_to_a[k])] = sym_b[k];
        }
    }
    for (size_t j = 0; j < na; ++j) {
        if (used_a[j]) continue;
        vals_a[ha->param(j)] = compute_affine_value(ctx, init_a.args[j], sym_b[iv_b], init_b.args[iv_b], affine_a[j]);
    }

    InitMemEnv step_mem;
    SymExecRegionConfig cfg_b;
    cfg_b.start_block = hb;
    cfg_b.capture_block = hb;
    cfg_b.param_vec_vars = param_vec_vars;
    cfg_b.initial_vals = std::move(vals_b);
    cfg_b.initial_vec_vals = std::move(vecs_b);

    SymExecRegionConfig cfg_a;
    cfg_a.start_block = ha;
    cfg_a.capture_block = ha;
    cfg_a.param_vec_vars = param_vec_vars;
    cfg_a.initial_vals = std::move(vals_a);
    cfg_a.initial_vec_vals = std::move(vecs_a);

    SymExecOutput out_b = symbolically_execute_mir_region(ctx, before, param_vars, step_mem, ro, cfg_b);
    SymExecOutput out_a = symbolically_execute_mir_region(ctx, after, param_vars, step_mem, ro, cfg_a);
    if (!out_b.supported || !out_a.supported) { res.status = EquivStatus::Unsupported; return res; }

    MergedCapture nxt_b = merge_captured_edges_for_block(ctx, hb, out_b.captured_edges);
    MergedCapture nxt_a = merge_captured_edges_for_block(ctx, ha, out_a.captured_edges);

    BVNodeId step_inv = (pre_b.stores.empty() && pre_a.stores.empty() && pre_mem.bytes.empty())
        ? enter_ok
        : ctx.make_const(1, 1);

    BVNodeId obs_diff = build_region_obs_diff(ctx, step_inv, step_mem, out_b, out_a, before.return_type(), opts);
    if (!is_unsat_decomposed(ctx, step_inv, obs_diff, opts.max_sat_conflicts)) return res;

    BVNodeId step_no_abort = bv_and(ctx, step_inv,
        bv_and(ctx, bv_and(ctx, ctx.make_unary(BVOp::Not, out_b.guard_failed, 1),
                                ctx.make_unary(BVOp::Not, out_a.guard_failed, 1)),
                    bv_and(ctx, ctx.make_unary(BVOp::Not, out_b.trapped, 1),
                                ctx.make_unary(BVOp::Not, out_a.trapped, 1))));
    if (!is_unsat_decomposed(ctx, step_no_abort, ctx.make_binary(BVOp::Xor, nxt_b.cond, nxt_a.cond, 1),
                             opts.max_sat_conflicts)) {
        return res;
    }

    BVNodeId both_cont = bv_and(ctx, step_no_abort, bv_and(ctx, nxt_b.cond, nxt_a.cond));
    for (size_t k = 0; k < nb; ++k) {
        BVNodeId kne = compare_captured_arg(ctx, hb->param(k)->type(),
                                            nxt_b.args[k], nxt_a.args[map_b_to_a[k]],
                                            nxt_b.vec_args[k], nxt_a.vec_args[map_b_to_a[k]]);
        if (!is_unsat_decomposed(ctx, both_cont, kne, opts.max_sat_conflicts)) return res;
    }
    for (size_t j = 0; j < na; ++j) {
        if (used_a[j]) continue;
        BVNodeId exp_j = compute_affine_value(ctx, init_a.args[j], nxt_b.args[iv_b], init_b.args[iv_b], affine_a[j]);
        BVNodeId jne = ctx.make_binary(BVOp::Ne, nxt_a.args[j], exp_j, 1);
        if (!is_unsat_decomposed(ctx, both_cont, jne, opts.max_sat_conflicts)) return res;
    }

    res.status = EquivStatus::ProvenEquivalent;
    return res;
}

} // namespace brass::verify::detail
