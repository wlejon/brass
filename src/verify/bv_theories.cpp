#include <brass/verify/bv_theories.hpp>
#include <algorithm>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace brass::verify {

namespace {

bool is_array_expr(const BVContext& ctx, BVNodeId id) noexcept {
    if (id >= ctx.nodes().size()) return false;
    const auto& n = ctx.nodes()[id];
    if (n.op == BVOp::ArrayVar || n.op == BVOp::Store) return true;
    if (n.op == BVOp::Ite) {
        return is_array_expr(ctx, n.b) || is_array_expr(ctx, n.c);
    }
    return false;
}

} // namespace

bool cone_has_arrays_or_uf(const BVContext& ctx, BVNodeId root) {
    const auto& nodes = ctx.nodes();
    if (root >= nodes.size()) return false;
    std::vector<uint8_t> vis(nodes.size(), 0);
    std::vector<BVNodeId> stk = {root};
    vis[root] = 1;
    while (!stk.empty()) {
        BVNodeId u = stk.back();
        stk.pop_back();
        const BVNode& n = nodes[u];
        if (n.op == BVOp::ArrayVar || n.op == BVOp::Select ||
            n.op == BVOp::Store || n.op == BVOp::UF) {
            return true;
        }
        for (BVNodeId ch : {n.a, n.b, n.c}) {
            if (ch < nodes.size() && !vis[ch]) { vis[ch] = 1; stk.push_back(ch); }
        }
    }
    return false;
}

bool eliminate_arrays_and_uf(
    const BVContext& in_ctx,
    BVNodeId in_root,
    BVContext& out_ctx,
    BVNodeId& out_root,
    std::vector<uint32_t>& orig_to_out_var,
    uint32_t max_ackermann_pairs
) {
    const auto& in_nodes = in_ctx.nodes();
    if (in_root >= in_nodes.size()) return false;

    // Collect topological cone of in_root and verify no unsupported array comparisons exist
    std::vector<BVNodeId> cone_nodes;
    std::vector<uint32_t> cone_vars;
    in_ctx.compute_cone(in_root, cone_nodes, cone_vars);
    (void)cone_vars;

    for (BVNodeId id : cone_nodes) {
        const BVNode& n = in_nodes[id];
        if (n.op == BVOp::Eq || n.op == BVOp::Ne) {
            if (is_array_expr(in_ctx, n.a) || is_array_expr(in_ctx, n.b)) {
                return false;
            }
        }
    }

    // Populate scalar vars preserving indices
    orig_to_out_var.assign(in_ctx.vars().size(), UINT32_MAX);
    std::vector<BVNodeId> in_to_out(in_nodes.size(), UINT32_MAX);

    for (size_t vi = 0; vi < in_ctx.vars().size(); ++vi) {
        const auto& v = in_ctx.vars()[vi];
        BVNodeId ov = out_ctx.make_var(v.name, v.width, v.is_float);
        orig_to_out_var[vi] = static_cast<uint32_t>(out_ctx.vars().size() - 1);
        if (v.node_id < in_nodes.size()) {
            in_to_out[v.node_id] = ov;
        }
    }

    // Congruence-closure union-find over top-level Eq conjuncts in `in_root`
    std::vector<BVNodeId> uf_parent(in_nodes.size());
    std::iota(uf_parent.begin(), uf_parent.end(), 0u);
    auto uf_find = [&](auto& self, BVNodeId x) -> BVNodeId {
        if (uf_parent[x] == x) return x;
        return uf_parent[x] = self(self, uf_parent[x]);
    };
    auto uf_merge = [&](BVNodeId a, BVNodeId b) {
        BVNodeId ra = uf_find(uf_find, a);
        BVNodeId rb = uf_find(uf_find, b);
        if (ra != rb) {
            if (rb < ra) std::swap(ra, rb);
            uf_parent[rb] = ra;
        }
    };

    if (in_nodes[in_root].width == 1) {
        std::vector<BVNodeId> stk = {in_root};
        while (!stk.empty()) {
            BVNodeId u = stk.back();
            stk.pop_back();
            const BVNode& n = in_nodes[u];
            if (n.op == BVOp::And && n.width == 1) {
                stk.push_back(n.a);
                stk.push_back(n.b);
            } else if (n.op == BVOp::Eq && n.a < in_nodes.size() && n.b < in_nodes.size() &&
                       in_nodes[n.a].width == in_nodes[n.b].width) {
                uf_merge(n.a, n.b);
            }
        }
        // Propagate congruence across UF and Select nodes in the cone
        bool changed = true;
        for (int pass = 0; pass < 8 && changed; ++pass) {
            changed = false;
            std::vector<BVNodeId> uf_nodes;
            std::vector<BVNodeId> sel_nodes;
            for (BVNodeId id : cone_nodes) {
                if (in_nodes[id].op == BVOp::UF) uf_nodes.push_back(id);
                else if (in_nodes[id].op == BVOp::Select) sel_nodes.push_back(id);
            }
            for (size_t i = 0; i < uf_nodes.size(); ++i) {
                for (size_t j = i + 1; j < uf_nodes.size(); ++j) {
                    BVNodeId ni = uf_nodes[i], nj = uf_nodes[j];
                    if (uf_find(uf_find, ni) == uf_find(uf_find, nj)) continue;
                    const BVNode& a = in_nodes[ni];
                    const BVNode& b = in_nodes[nj];
                    if (a.imm != b.imm || a.width != b.width) continue;
                    const auto& aa = in_ctx.uf_args(ni);
                    const auto& bb = in_ctx.uf_args(nj);
                    if (aa.size() != bb.size()) continue;
                    bool same = true;
                    for (size_t k = 0; k < aa.size(); ++k) {
                        if (uf_find(uf_find, aa[k]) != uf_find(uf_find, bb[k])) {
                            same = false;
                            break;
                        }
                    }
                    if (same) { uf_merge(ni, nj); changed = true; }
                }
            }
            for (size_t i = 0; i < sel_nodes.size(); ++i) {
                for (size_t j = i + 1; j < sel_nodes.size(); ++j) {
                    BVNodeId ni = sel_nodes[i], nj = sel_nodes[j];
                    if (uf_find(uf_find, ni) == uf_find(uf_find, nj)) continue;
                    const BVNode& a = in_nodes[ni];
                    const BVNode& b = in_nodes[nj];
                    if (uf_find(uf_find, a.a) == uf_find(uf_find, b.a) &&
                        uf_find(uf_find, a.b) == uf_find(uf_find, b.b)) {
                        uf_merge(ni, nj);
                        changed = true;
                    }
                }
            }
        }
    }

    struct ArrReadRecord {
        BVNodeId out_idx = 0;
        BVNodeId bv_var = 0;
    };
    struct UfCallRecord {
        uint32_t width = 0;
        std::vector<BVNodeId> out_args;
        BVNodeId bv_var = 0;
    };

    std::unordered_map<uint32_t, std::vector<ArrReadRecord>> arr_reads;
    std::unordered_map<uint64_t, std::vector<UfCallRecord>> uf_calls;
    std::unordered_map<uint64_t, BVNodeId> select_memo;
    uint32_t fresh_arr_var_cnt = 0;
    uint32_t fresh_uf_var_cnt = 0;

    auto translate_node = [&](auto& self, BVNodeId id) -> BVNodeId {
        if (id >= in_nodes.size()) return UINT32_MAX;
        if (in_to_out[id] != UINT32_MAX) return in_to_out[id];

        const BVNode& n = in_nodes[id];
        BVNodeId res = UINT32_MAX;

        auto lower_select = [&](auto& lself, BVNodeId in_arr, BVNodeId out_idx) -> BVNodeId {
            if (in_arr >= in_nodes.size()) return UINT32_MAX;
            uint64_t key = (static_cast<uint64_t>(in_arr) << 32) | static_cast<uint64_t>(out_idx);
            auto mit = select_memo.find(key);
            if (mit != select_memo.end()) return mit->second;

            const BVNode& an = in_nodes[in_arr];
            BVNodeId ans = UINT32_MAX;
            if (an.op == BVOp::Store) {
                BVNodeId st_idx = self(self, an.b);
                BVNodeId st_val = self(self, an.c);
                if (st_idx == UINT32_MAX || st_val == UINT32_MAX) return UINT32_MAX;
                if (out_ctx.width(st_idx) != out_ctx.width(out_idx)) return UINT32_MAX;
                if (out_ctx.width(st_val) != an.width) return UINT32_MAX;
                BVNodeId rest = lself(lself, an.a, out_idx);
                if (rest == UINT32_MAX || out_ctx.width(rest) != out_ctx.width(st_val)) return UINT32_MAX;
                if (st_idx == out_idx) {
                    ans = st_val;
                } else {
                    BVNodeId eq = out_ctx.make_binary(BVOp::Eq, st_idx, out_idx, 1);
                    ans = out_ctx.make_ite(eq, st_val, rest);
                }
            } else if (an.op == BVOp::Ite) {
                BVNodeId cond = self(self, an.a);
                BVNodeId vt = lself(lself, an.b, out_idx);
                BVNodeId vf = lself(lself, an.c, out_idx);
                if (cond == UINT32_MAX || vt == UINT32_MAX || vf == UINT32_MAX) return UINT32_MAX;
                if (out_ctx.width(vt) != out_ctx.width(vf)) return UINT32_MAX;
                ans = out_ctx.make_ite(cond, vt, vf);
            } else if (an.op == BVOp::ArrayVar) {
                if (out_ctx.width(out_idx) != an.extra) return UINT32_MAX;
                uint32_t arr_id = static_cast<uint32_t>(an.imm);
                auto& reads = arr_reads[arr_id];
                for (const auto& rec : reads) {
                    if (rec.out_idx == out_idx) {
                        ans = rec.bv_var;
                        break;
                    }
                }
                if (ans == UINT32_MAX) {
                    std::string vname = "__arr_" + std::to_string(arr_id) + "_sel_" +
                                        std::to_string(fresh_arr_var_cnt++);
                    ans = out_ctx.make_var(std::move(vname), an.width, false);
                    reads.push_back(ArrReadRecord{out_idx, ans});
                }
            }
            if (ans != UINT32_MAX) {
                select_memo.emplace(key, ans);
            }
            return ans;
        };

        switch (n.op) {
            case BVOp::Const:
                res = out_ctx.make_const(n.imm, n.width);
                break;
            case BVOp::Var:
                res = out_ctx.vars()[orig_to_out_var[static_cast<size_t>(n.imm)]].node_id;
                break;
            case BVOp::Extract: {
                BVNodeId oa = self(self, n.a);
                if (oa == UINT32_MAX) return UINT32_MAX;
                res = out_ctx.make_extract(oa, static_cast<uint32_t>(n.imm), n.extra);
                break;
            }
            case BVOp::Concat: {
                BVNodeId oa = self(self, n.a);
                BVNodeId ob = self(self, n.b);
                if (oa == UINT32_MAX || ob == UINT32_MAX) return UINT32_MAX;
                res = out_ctx.make_concat(oa, ob);
                break;
            }
            case BVOp::ZExt: {
                BVNodeId oa = self(self, n.a);
                if (oa == UINT32_MAX) return UINT32_MAX;
                res = out_ctx.make_zext(oa, n.extra);
                break;
            }
            case BVOp::SExt: {
                BVNodeId oa = self(self, n.a);
                if (oa == UINT32_MAX) return UINT32_MAX;
                res = out_ctx.make_sext(oa, n.extra);
                break;
            }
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
            case BVOp::FNearbyInt: {
                BVNodeId oa = self(self, n.a);
                if (oa == UINT32_MAX) return UINT32_MAX;
                res = out_ctx.make_unary(n.op, oa, n.width);
                break;
            }
            case BVOp::Ite: {
                BVNodeId oa = self(self, n.a);
                BVNodeId ob = self(self, n.b);
                BVNodeId oc = self(self, n.c);
                if (oa == UINT32_MAX || ob == UINT32_MAX || oc == UINT32_MAX) return UINT32_MAX;
                res = out_ctx.make_ite(oa, ob, oc);
                break;
            }
            case BVOp::FFma: {
                BVNodeId oa = self(self, n.a);
                BVNodeId ob = self(self, n.b);
                BVNodeId oc = self(self, n.c);
                if (oa == UINT32_MAX || ob == UINT32_MAX || oc == UINT32_MAX) return UINT32_MAX;
                res = out_ctx.make_ternary(n.op, oa, ob, oc, n.width);
                break;
            }
            case BVOp::ArrayVar:
            case BVOp::Store:
                return UINT32_MAX;
            case BVOp::Select: {
                BVNodeId out_idx = self(self, n.b);
                if (out_idx == UINT32_MAX) return UINT32_MAX;
                res = lower_select(lower_select, n.a, out_idx);
                break;
            }
            case BVOp::UF: {
                const auto& orig_args = in_ctx.uf_args(id);
                std::vector<BVNodeId> out_args;
                out_args.reserve(orig_args.size());
                for (BVNodeId a : orig_args) {
                    BVNodeId oa = self(self, a);
                    if (oa == UINT32_MAX) return UINT32_MAX;
                    out_args.push_back(oa);
                }
                auto& calls = uf_calls[n.imm];
                for (const auto& rec : calls) {
                    if (rec.width == n.width && rec.out_args == out_args) {
                        res = rec.bv_var;
                        break;
                    }
                }
                if (res == UINT32_MAX) {
                    std::string vname = "__uf_" + std::string(in_ctx.uf_symbol_name(n.imm)) +
                                        "_" + std::to_string(fresh_uf_var_cnt++);
                    res = out_ctx.make_var(std::move(vname), n.width, false);
                    calls.push_back(UfCallRecord{n.width, std::move(out_args), res});
                }
                break;
            }
            default: {
                BVNodeId oa = self(self, n.a);
                BVNodeId ob = self(self, n.b);
                if (oa == UINT32_MAX || ob == UINT32_MAX) return UINT32_MAX;
                res = out_ctx.make_binary(n.op, oa, ob, n.width);
                break;
            }
        }
        in_to_out[id] = res;
        return res;
    };

    BVNodeId lowered_root = translate_node(translate_node, in_root);
    if (lowered_root == UINT32_MAX) return false;

    // Emit Ackermann congruence axioms and equivalence shortcuts
    uint32_t pairs = 0;
    BVNodeId axioms = out_ctx.make_const(1, 1);
    auto append_axiom = [&](BVNodeId ax) {
        axioms = out_ctx.make_binary(BVOp::And, axioms, ax, 1);
    };

    for (const auto& [arr_id, reads] : arr_reads) {
        (void)arr_id;
        for (size_t i = 0; i < reads.size(); ++i) {
            for (size_t j = i + 1; j < reads.size(); ++j) {
                if (out_ctx.width(reads[i].out_idx) != out_ctx.width(reads[j].out_idx)) {
                    return false;
                }
                if (++pairs > max_ackermann_pairs) return false;
                BVNodeId idx_eq = out_ctx.make_binary(BVOp::Eq, reads[i].out_idx, reads[j].out_idx, 1);
                BVNodeId val_eq = out_ctx.make_binary(BVOp::Eq, reads[i].bv_var, reads[j].bv_var, 1);
                BVNodeId impl = out_ctx.make_binary(BVOp::Or, out_ctx.make_unary(BVOp::Not, idx_eq, 1), val_eq, 1);
                append_axiom(impl);
            }
        }
    }

    for (const auto& [sym_id, calls] : uf_calls) {
        (void)sym_id;
        for (size_t i = 0; i < calls.size(); ++i) {
            for (size_t j = i + 1; j < calls.size(); ++j) {
                // Distinct return widths or arities (e.g. variadic JS host calls
                // `host.api.reg(a)` vs `host.api.reg(a, b)`) represent distinct
                // uninterpreted signatures with no congruence axiom between them.
                if (calls[i].width != calls[j].width ||
                    calls[i].out_args.size() != calls[j].out_args.size()) {
                    continue;
                }
                bool widths_match = true;
                for (size_t k = 0; k < calls[i].out_args.size(); ++k) {
                    if (out_ctx.width(calls[i].out_args[k]) != out_ctx.width(calls[j].out_args[k])) {
                        widths_match = false;
                        break;
                    }
                }
                if (!widths_match) return false;
                if (++pairs > max_ackermann_pairs) return false;
                BVNodeId args_eq = out_ctx.make_const(1, 1);
                for (size_t k = 0; k < calls[i].out_args.size(); ++k) {
                    BVNodeId eqk = out_ctx.make_binary(
                        BVOp::Eq, calls[i].out_args[k], calls[j].out_args[k], 1);
                    args_eq = out_ctx.make_binary(BVOp::And, args_eq, eqk, 1);
                }
                BVNodeId val_eq = out_ctx.make_binary(BVOp::Eq, calls[i].bv_var, calls[j].bv_var, 1);
                BVNodeId impl = out_ctx.make_binary(
                    BVOp::Or, out_ctx.make_unary(BVOp::Not, args_eq, 1), val_eq, 1);
                append_axiom(impl);
            }
        }
    }

    // Propagate top-level congruence merges across UF/Select nodes (sound because all top-level Eq hold)
    for (BVNodeId id : cone_nodes) {
        if (in_nodes[id].op != BVOp::UF && in_nodes[id].op != BVOp::Select) continue;
        BVNodeId rep = uf_find(uf_find, id);
        if (rep != id && in_to_out[id] != UINT32_MAX && in_to_out[rep] != UINT32_MAX &&
            out_ctx.width(in_to_out[id]) == out_ctx.width(in_to_out[rep])) {
            append_axiom(out_ctx.make_binary(BVOp::Eq, in_to_out[id], in_to_out[rep], 1));
        }
    }

    uint32_t rw = out_ctx.width(lowered_root);
    if (rw == 1) {
        out_root = out_ctx.make_binary(BVOp::And, lowered_root, axioms, 1);
    } else {
        BVNodeId nz = out_ctx.make_binary(BVOp::Ne, lowered_root, out_ctx.make_const(0, rw), 1);
        out_root = out_ctx.make_binary(BVOp::And, nz, axioms, 1);
    }
    return true;
}

} // namespace brass::verify
