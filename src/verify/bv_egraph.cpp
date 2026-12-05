#include <brass/verify/bv_egraph.hpp>
#include "bv_solver.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace brass::verify {

namespace {

using EClassId = uint32_t;

struct ENode {
    BVOp op = BVOp::Const;
    uint32_t width = 64;
    uint64_t imm = 0;
    uint32_t extra = 0;
    std::vector<EClassId> ch;

    bool operator==(const ENode& o) const noexcept {
        return op == o.op && width == o.width && imm == o.imm &&
               extra == o.extra && ch == o.ch;
    }
};

struct ENodeHash {
    size_t operator()(const ENode& n) const noexcept {
        size_t h = static_cast<size_t>(n.op) * 1099511628211ULL;
        auto mix = [&](size_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
        mix(n.width);
        mix(n.imm);
        mix(n.extra);
        for (EClassId c : n.ch) mix(c);
        return h;
    }
};

uint32_t op_base_cost(BVOp op) noexcept {
    switch (op) {
        case BVOp::Const:
        case BVOp::Var:
        case BVOp::ArrayVar:
        case BVOp::ZExt:
        case BVOp::SExt:
        case BVOp::Extract:
        case BVOp::Concat:
            return 1;
        case BVOp::Not:
        case BVOp::Neg:
        case BVOp::And:
        case BVOp::Or:
        case BVOp::Xor:
        case BVOp::Add:
        case BVOp::Sub:
            return 1;
        case BVOp::Shl:
        case BVOp::LShr:
        case BVOp::AShr:
        case BVOp::Eq:
        case BVOp::Ne:
        case BVOp::Ult:
        case BVOp::Ule:
        case BVOp::Ugt:
        case BVOp::Uge:
        case BVOp::Slt:
        case BVOp::Sle:
        case BVOp::Sgt:
        case BVOp::Sge:
            return 2;
        case BVOp::Ite:
            return 3;
        case BVOp::Mul:
            return 6;
        case BVOp::UDiv:
        case BVOp::SDiv:
        case BVOp::URem:
        case BVOp::SRem:
            return 16;
        default:
            return 4;
    }
}

bool is_const_op(BVOp op) noexcept {
    switch (op) {
        case BVOp::Not: case BVOp::Neg: case BVOp::And: case BVOp::Or: case BVOp::Xor:
        case BVOp::Add: case BVOp::Sub: case BVOp::Mul:
        case BVOp::Shl: case BVOp::LShr: case BVOp::AShr:
        case BVOp::Eq: case BVOp::Ne: case BVOp::Ult: case BVOp::Ule:
        case BVOp::Ugt: case BVOp::Uge: case BVOp::Slt: case BVOp::Sle:
        case BVOp::Sgt: case BVOp::Sge:
            return true;
        default:
            return false;
    }
}

std::optional<uint64_t> eval_const_unary_or_bin(
    BVOp op, uint32_t w, uint32_t arg_w, uint64_t va, uint64_t vb
) noexcept {
    if (!is_const_op(op) || w == 0 || w > 64 || arg_w == 0 || arg_w > 64) return std::nullopt;
    uint64_t m = width_mask(w);
    uint64_t am = width_mask(arg_w);
    va &= am;
    vb &= am;
    // Shift amounts as eval_concrete takes them: masked to the next power of
    // two above the width, so a 24-bit shift by 25 is 0, not a shift by 1.
    const uint64_t sm = shift_mask(w);
    switch (op) {
        case BVOp::Not: return (~va) & m;
        case BVOp::Neg: return (0ULL - va) & m;
        case BVOp::And: return (va & vb) & m;
        case BVOp::Or:  return (va | vb) & m;
        case BVOp::Xor: return (va ^ vb) & m;
        case BVOp::Add: return (va + vb) & m;
        case BVOp::Sub: return (va - vb) & m;
        case BVOp::Mul: return (va * vb) & m;
        case BVOp::Shl: {
            const uint64_t sh = vb & sm;
            return (sh >= w) ? 0ULL : ((va << sh) & m);
        }
        case BVOp::LShr: {
            const uint64_t sh = vb & sm;
            return (sh >= w) ? 0ULL : ((va >> sh) & m);
        }
        case BVOp::AShr: {
            const uint64_t sh = vb & sm;
            int64_t sa = sign_extend_bits(va, w);
            return (sh >= w) ? ((sa < 0) ? m : 0ULL) : (static_cast<uint64_t>(sa >> sh) & m);
        }
        case BVOp::Eq:  return (va == vb) ? 1ULL : 0ULL;
        case BVOp::Ne:  return (va != vb) ? 1ULL : 0ULL;
        case BVOp::Ult: return (va < vb) ? 1ULL : 0ULL;
        case BVOp::Ule: return (va <= vb) ? 1ULL : 0ULL;
        case BVOp::Ugt: return (va > vb) ? 1ULL : 0ULL;
        case BVOp::Uge: return (va >= vb) ? 1ULL : 0ULL;
        case BVOp::Slt: return (sign_extend_bits(va, arg_w) < sign_extend_bits(vb, arg_w)) ? 1ULL : 0ULL;
        case BVOp::Sle: return (sign_extend_bits(va, arg_w) <= sign_extend_bits(vb, arg_w)) ? 1ULL : 0ULL;
        case BVOp::Sgt: return (sign_extend_bits(va, arg_w) > sign_extend_bits(vb, arg_w)) ? 1ULL : 0ULL;
        case BVOp::Sge: return (sign_extend_bits(va, arg_w) >= sign_extend_bits(vb, arg_w)) ? 1ULL : 0ULL;
        default: return std::nullopt;
    }
}

class EGraph {
public:
    explicit EGraph(uint32_t max_nodes)
        : max_nodes_(max_nodes), max_add_ops_(std::max(max_nodes * 6u, 512u)) {}

    struct EClass {
        std::vector<ENode> nodes;
        std::vector<std::pair<ENode, EClassId>> parents;
        std::optional<uint64_t> const_val;
        uint32_t width = 64;
    };

    EClassId find(EClassId id) {
        if (id >= uf_.size()) return UINT32_MAX;
        while (uf_[id] != id) {
            uf_[id] = uf_[uf_[id]];
            id = uf_[id];
        }
        return id;
    }

    EClassId add(ENode n) {
        if (add_ops_ >= max_add_ops_) return UINT32_MAX;
        ++add_ops_;
        for (EClassId c : n.ch) {
            if (c >= uf_.size()) return UINT32_MAX;
        }
        canonicalize(n);
        auto it = hashcons_.find(n);
        if (it != hashcons_.end()) return find(it->second);
        if (total_nodes_ >= max_nodes_) {
            // Do not create unbounded nodes; reuse first compatible class or allocate minimal placeholder
            return UINT32_MAX;
        }
        EClassId cid = static_cast<EClassId>(classes_.size());
        uf_.push_back(cid);
        EClass ec;
        ec.width = n.width;
        if (n.op == BVOp::Const) ec.const_val = n.imm & width_mask(n.width);
        ec.nodes.push_back(n);
        classes_.push_back(std::move(ec));
        hashcons_.emplace(n, cid);
        ++total_nodes_;
        for (EClassId c : n.ch) {
            classes_[c].parents.emplace_back(n, cid);
        }
        return cid;
    }

    EClassId make_const(uint64_t v, uint32_t w) {
        return add(ENode{BVOp::Const, w, v & width_mask(w), 0, {}});
    }

    EClassId make_un(BVOp op, uint32_t w, EClassId a) {
        return add(ENode{op, w, 0, 0, {a}});
    }

    EClassId make_bin(BVOp op, uint32_t w, EClassId a, EClassId b) {
        return add(ENode{op, w, 0, 0, {a, b}});
    }

    bool merge(EClassId a, EClassId b) {
        if (a == UINT32_MAX || b == UINT32_MAX) return false;
        a = find(a);
        b = find(b);
        if (a == b) return false;
        if (classes_[a].nodes.size() + classes_[a].parents.size() <
            classes_[b].nodes.size() + classes_[b].parents.size()) {
            std::swap(a, b);
        }
        uf_[b] = a;
        if (!classes_[a].const_val.has_value() && classes_[b].const_val.has_value()) {
            classes_[a].const_val = classes_[b].const_val;
        }
        for (const auto& nd : classes_[b].nodes) classes_[a].nodes.push_back(nd);
        for (const auto& p : classes_[b].parents) classes_[a].parents.push_back(p);
        classes_[b].nodes.clear();
        classes_[b].parents.clear();
        worklist_.push_back(a);
        return true;
    }

    void rebuild() {
        while (!worklist_.empty()) {
            std::vector<EClassId> todo;
            todo.swap(worklist_);
            for (EClassId& c : todo) c = find(c);
            std::sort(todo.begin(), todo.end());
            todo.erase(std::unique(todo.begin(), todo.end()), todo.end());
            for (EClassId c : todo) repair(c);
        }
    }

    EClassId import_bv_cone(const BVContext& ctx, BVNodeId root, std::vector<EClassId>& map_out) {
        const auto& nodes = ctx.nodes();
        if (map_out.size() < nodes.size()) map_out.resize(nodes.size(), UINT32_MAX);
        std::vector<BVNodeId> cone;
        std::vector<uint32_t> vars;
        ctx.compute_cone(root, cone, vars);
        (void)vars;
        for (BVNodeId id : cone) {
            if (map_out[id] != UINT32_MAX) continue;
            const BVNode& n = nodes[id];
            ENode en;
            en.op = n.op;
            en.width = n.width;
            en.imm = n.imm;
            en.extra = n.extra;
            switch (n.op) {
                case BVOp::Const:
                case BVOp::Var:
                case BVOp::ArrayVar:
                    break;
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
                    en.ch = {find(map_out[n.a])};
                    break;
                case BVOp::Ite:
                case BVOp::Store:
                case BVOp::FFma:
                    en.ch = {find(map_out[n.a]), find(map_out[n.b]), find(map_out[n.c])};
                    break;
                case BVOp::UF:
                    en.extra = 0; // children are represented structurally in en.ch
                    for (BVNodeId a : ctx.uf_args(id)) en.ch.push_back(find(map_out[a]));
                    break;
                default:
                    en.ch = {find(map_out[n.a]), find(map_out[n.b])};
                    break;
            }
            map_out[id] = add(std::move(en));
        }
        return find(map_out[root]);
    }

    void saturate(uint32_t max_iters, EClassId watch_a = UINT32_MAX, EClassId watch_b = UINT32_MAX) {
        struct PendingUnion {
            EClassId lhs;
            EClassId rhs;
        };
        for (uint32_t iter = 0; iter < max_iters; ++iter) {
            if (watch_a != UINT32_MAX && watch_b != UINT32_MAX && find(watch_a) == find(watch_b)) {
                return;
            }
            std::vector<PendingUnion> unions;
            const size_t ncls = classes_.size();
            for (EClassId cid = 0; cid < static_cast<EClassId>(ncls); ++cid) {
                if (total_nodes_ >= max_nodes_ || add_ops_ >= max_add_ops_) break;
                if (uf_[cid] != cid) continue;
                const auto nodes_copy = classes_[cid].nodes;
                for (const ENode& n : nodes_copy) {
                    if (total_nodes_ >= max_nodes_ || add_ops_ >= max_add_ops_) break;
                    apply_rules(cid, n, unions);
                }
            }
            bool any = false;
            for (const auto& u : unions) {
                if (merge(u.lhs, u.rhs)) any = true;
            }
            rebuild();
            if (!any) break;
        }
    }

    BVNodeId extract(BVContext& ctx, EClassId root) {
        root = find(root);
        const size_t ncls = classes_.size();
        std::vector<uint64_t> best_cost(ncls, UINT64_MAX / 4);
        std::vector<const ENode*> best_node(ncls, nullptr);
        std::vector<ENode> canonical_nodes;

        for (EClassId cid = 0; cid < static_cast<EClassId>(ncls); ++cid) {
            if (uf_[cid] != cid) continue;
            for (auto& nd : classes_[cid].nodes) canonicalize(nd);
        }

        // Bellman-Ford / bottom-up finite cost relaxation guarantees acyclic extraction:
        // only update best_cost strictly downward, which prevents any cyclic self-use!
        for (uint32_t pass = 0; pass < 64; ++pass) {
            bool changed = false;
            for (EClassId cid = 0; cid < static_cast<EClassId>(ncls); ++cid) {
                if (uf_[cid] != cid) continue;
                for (const ENode& nd : classes_[cid].nodes) {
                    uint64_t cost = op_base_cost(nd.op);
                    bool ok = true;
                    for (EClassId c : nd.ch) {
                        EClassId fc = find(c);
                        if (best_cost[fc] >= UINT64_MAX / 8) { ok = false; break; }
                        cost += best_cost[fc];
                    }
                    if (ok && cost < best_cost[cid]) {
                        best_cost[cid] = cost;
                        best_node[cid] = &nd;
                        changed = true;
                    }
                }
            }
            if (!changed) break;
        }

        std::vector<BVNodeId> memo(ncls, UINT32_MAX);
        std::vector<uint8_t> active(ncls, 0);
        auto build = [&](auto& self, EClassId cid) -> BVNodeId {
            cid = find(cid);
            if (memo[cid] != UINT32_MAX) return memo[cid];
            const ENode* nd = best_node[cid];
            if (!nd || active[cid]) {
                // Fallback to first leaf/smaller node in e-class
                for (const ENode& cand : classes_[cid].nodes) {
                    if (cand.ch.empty()) { nd = &cand; break; }
                }
                if (!nd) return UINT32_MAX;
            }
            active[cid] = 1;
            BVNodeId out = UINT32_MAX;
            switch (nd->op) {
                case BVOp::Const:
                    out = ctx.make_const(nd->imm, nd->width);
                    break;
                case BVOp::Var:
                    out = (nd->imm < ctx.vars().size()) ? ctx.vars()[static_cast<size_t>(nd->imm)].node_id : UINT32_MAX;
                    break;
                case BVOp::ArrayVar:
                    out = (nd->imm < ctx.array_vars().size()) ? ctx.array_vars()[static_cast<size_t>(nd->imm)].node_id : UINT32_MAX;
                    break;
                case BVOp::Extract:
                    out = ctx.make_extract(self(self, nd->ch[0]), static_cast<uint32_t>(nd->imm), nd->extra);
                    break;
                case BVOp::ZExt:
                    out = ctx.make_zext(self(self, nd->ch[0]), nd->extra);
                    break;
                case BVOp::SExt:
                    out = ctx.make_sext(self(self, nd->ch[0]), nd->extra);
                    break;
                case BVOp::Concat:
                    out = ctx.make_concat(self(self, nd->ch[0]), self(self, nd->ch[1]));
                    break;
                case BVOp::Select:
                    out = ctx.make_select(self(self, nd->ch[0]), self(self, nd->ch[1]));
                    break;
                case BVOp::Store:
                    out = ctx.make_store(self(self, nd->ch[0]), self(self, nd->ch[1]), self(self, nd->ch[2]));
                    break;
                case BVOp::Ite:
                    out = ctx.make_ite(self(self, nd->ch[0]), self(self, nd->ch[1]), self(self, nd->ch[2]));
                    break;
                case BVOp::FFma:
                    out = ctx.make_ternary(BVOp::FFma, self(self, nd->ch[0]), self(self, nd->ch[1]), self(self, nd->ch[2]), nd->width);
                    break;
                case BVOp::UF: {
                    std::vector<BVNodeId> args;
                    args.reserve(nd->ch.size());
                    for (EClassId c : nd->ch) args.push_back(self(self, c));
                    out = ctx.make_uf(ctx.uf_symbol_name(nd->imm), args, nd->width);
                    break;
                }
                default:
                    if (nd->ch.size() == 1) {
                        out = ctx.make_unary(nd->op, self(self, nd->ch[0]), nd->width);
                    } else if (nd->ch.size() == 2) {
                        out = ctx.make_binary(nd->op, self(self, nd->ch[0]), self(self, nd->ch[1]), nd->width);
                    }
                    break;
            }
            active[cid] = 0;
            memo[cid] = out;
            return out;
        };
        return build(build, root);
    }

private:
    void canonicalize(ENode& n) {
        for (EClassId& c : n.ch) c = find(c);
    }

    void repair(EClassId cid) {
        // Canonicalize & deduplicate e-nodes in this class so AC merges cannot
        // accumulate duplicate entries and trigger cubic apply_rules scans.
        if (classes_[cid].nodes.size() > 1) {
            std::unordered_set<ENode, ENodeHash> uniq;
            uniq.reserve(classes_[cid].nodes.size());
            std::vector<ENode> dedup;
            dedup.reserve(classes_[cid].nodes.size());
            for (ENode nd : classes_[cid].nodes) {
                canonicalize(nd);
                if (uniq.insert(nd).second) dedup.push_back(std::move(nd));
            }
            classes_[cid].nodes = std::move(dedup);
        }
        auto parents = std::move(classes_[cid].parents);
        classes_[cid].parents.clear();
        std::unordered_map<ENode, EClassId, ENodeHash> seen;
        for (auto& [pnode, pcls] : parents) {
            hashcons_.erase(pnode);
            canonicalize(pnode);
            pcls = find(pcls);
        }
        for (auto& [pnode, pcls] : parents) {
            canonicalize(pnode);
            pcls = find(pcls);
            auto it = seen.find(pnode);
            if (it != seen.end()) {
                merge(it->second, pcls);
                hashcons_[pnode] = find(it->second);
            } else {
                seen.emplace(pnode, pcls);
                hashcons_[pnode] = pcls;
                classes_[cid].parents.emplace_back(pnode, pcls);
            }
        }
    }

    template <typename Vec>
    void apply_rules(EClassId cid, const ENode& n, Vec& unions) {
        if (total_nodes_ >= max_nodes_ || add_ops_ >= max_add_ops_) return;
        constexpr size_t kMaxClassScan = 32;
        const uint32_t w = n.width;
        const uint64_t m = width_mask(w);
        auto emit = [&](EClassId target) {
            if (target != UINT32_MAX && find(target) != find(cid)) {
                unions.push_back({cid, target});
            }
        };

        // Constant evaluation
        if (n.ch.size() == 1 && classes_[find(n.ch[0])].const_val.has_value()) {
            uint32_t aw = classes_[find(n.ch[0])].width;
            if (auto cv = eval_const_unary_or_bin(n.op, w, aw, *classes_[find(n.ch[0])].const_val, 0)) {
                emit(make_const(*cv, w));
            }
        } else if (n.ch.size() == 2 &&
                   classes_[find(n.ch[0])].const_val.has_value() &&
                   classes_[find(n.ch[1])].const_val.has_value()) {
            uint32_t aw = classes_[find(n.ch[0])].width;
            if (auto cv = eval_const_unary_or_bin(
                    n.op, w, aw,
                    *classes_[find(n.ch[0])].const_val,
                    *classes_[find(n.ch[1])].const_val)) {
                emit(make_const(*cv, w));
            }
        }

        // Unary algebraic laws
        if (n.ch.size() == 1) {
            EClassId a = find(n.ch[0]);
            if (n.op == BVOp::Not) {
                for (const auto& an : classes_[a].nodes) {
                    if (an.op == BVOp::Not) emit(an.ch[0]); // ~~x -> x
                    if (an.op == BVOp::And && an.ch.size() == 2) {
                        emit(make_bin(BVOp::Or, w, make_un(BVOp::Not, w, an.ch[0]), make_un(BVOp::Not, w, an.ch[1])));
                    }
                    if (an.op == BVOp::Or && an.ch.size() == 2) {
                        emit(make_bin(BVOp::And, w, make_un(BVOp::Not, w, an.ch[0]), make_un(BVOp::Not, w, an.ch[1])));
                    }
                }
            } else if (n.op == BVOp::Neg) {
                emit(make_bin(BVOp::Add, w, make_un(BVOp::Not, w, a), make_const(1, w))); // -x -> ~x + 1
                for (const auto& an : classes_[a].nodes) {
                    if (an.op == BVOp::Neg) emit(an.ch[0]); // -(-x) -> x
                    if (an.op == BVOp::Sub && an.ch.size() == 2) {
                        emit(make_bin(BVOp::Sub, w, an.ch[1], an.ch[0])); // -(x-y) -> y-x
                    }
                }
            }
            return;
        }

        if (n.op == BVOp::Ite && n.ch.size() == 3) {
            EClassId c = find(n.ch[0]), t = find(n.ch[1]), f = find(n.ch[2]);
            if (t == f) emit(t);
            if (auto cv = classes_[c].const_val) {
                emit(*cv ? t : f);
            }
            return;
        }

        if (n.op == BVOp::Select && n.ch.size() == 2) {
            EClassId arr = find(n.ch[0]), idx = find(n.ch[1]);
            for (const auto& an : classes_[arr].nodes) {
                if (an.op == BVOp::Store && an.ch.size() == 3 && find(an.ch[1]) == idx) {
                    emit(an.ch[2]);
                }
            }
            return;
        }

        if (n.ch.size() != 2) return;
        EClassId a = find(n.ch[0]), b = find(n.ch[1]);
        auto ca = classes_[a].const_val;
        auto cb = classes_[b].const_val;

        // Commutativity. FAdd/FMul commute in bits too: given two different
        // NaNs the result is the canonical NaN (eval_concrete's two_different_nans),
        // and given one NaN it is that NaN quieted, whichever side it is on.
        // No FAdd/FMul associativity.
        if (n.op == BVOp::Add || n.op == BVOp::Mul || n.op == BVOp::And ||
            n.op == BVOp::Or || n.op == BVOp::Xor || n.op == BVOp::Eq || n.op == BVOp::Ne ||
            n.op == BVOp::FAdd || n.op == BVOp::FMul || n.op == BVOp::FEq || n.op == BVOp::FNe) {
            emit(make_bin(n.op, w, b, a));
        }
        if (n.op == BVOp::FAdd && a == b && (w == 32 || w == 64)) {
            uint64_t two_bits = (w == 64) ? 0x4000000000000000ULL : 0x40000000ULL;
            emit(make_bin(BVOp::FMul, w, make_const(two_bits, w), a));
        }
        if (n.op == BVOp::FMul && (w == 32 || w == 64)) {
            uint64_t two_bits = (w == 64) ? 0x4000000000000000ULL : 0x40000000ULL;
            if (ca && *ca == two_bits) emit(make_bin(BVOp::FAdd, w, b, b));
            if (cb && *cb == two_bits) emit(make_bin(BVOp::FAdd, w, a, a));
        }

        // Associativity + absorption + identities
        if (n.op == BVOp::Add || n.op == BVOp::Mul || n.op == BVOp::And ||
            n.op == BVOp::Or || n.op == BVOp::Xor) {
            const size_t lim_a = std::min(classes_[a].nodes.size(), kMaxClassScan);
            for (size_t ia = 0; ia < lim_a && add_ops_ < max_add_ops_; ++ia) {
                const auto& an = classes_[a].nodes[ia];
                if (an.op == n.op && an.ch.size() == 2) {
                    emit(make_bin(n.op, w, an.ch[0], make_bin(n.op, w, an.ch[1], b)));
                }
            }
            const size_t lim_b = std::min(classes_[b].nodes.size(), kMaxClassScan);
            for (size_t ib = 0; ib < lim_b && add_ops_ < max_add_ops_; ++ib) {
                const auto& bn = classes_[b].nodes[ib];
                if (bn.op == n.op && bn.ch.size() == 2) {
                    emit(make_bin(n.op, w, make_bin(n.op, w, a, bn.ch[0]), bn.ch[1]));
                }
            }
        }

        const size_t scan_a = std::min(classes_[a].nodes.size(), kMaxClassScan);
        const size_t scan_b = std::min(classes_[b].nodes.size(), kMaxClassScan);
        switch (n.op) {
            case BVOp::Add: {
                if (cb && *cb == 0) emit(a);
                if (a == b && w > 1) emit(make_bin(BVOp::Shl, w, a, make_const(1, w)));
                // (x * y) + (x * z) -> x * (y + z) and reverse factoring
                for (size_t ia = 0; ia < scan_a && add_ops_ < max_add_ops_; ++ia) {
                    const auto& an = classes_[a].nodes[ia];
                    if (an.op == BVOp::Not && an.ch[0] == b) {
                        emit(make_const(m, w)); // ~x + x == -1
                    }
                    if (cb && *cb == 1 && an.op == BVOp::Not) {
                        emit(make_un(BVOp::Neg, w, an.ch[0])); // ~x + 1 -> -x
                    }
                    if (an.op == BVOp::Sub && an.ch[1] == b) emit(an.ch[0]); // (x-b)+b -> x
                    if (an.op == BVOp::Mul) {
                        for (size_t ib = 0; ib < scan_b && add_ops_ < max_add_ops_; ++ib) {
                            const auto& bn = classes_[b].nodes[ib];
                            if (bn.op == BVOp::Mul && an.ch[0] == bn.ch[0]) {
                                emit(make_bin(BVOp::Mul, w, an.ch[0], make_bin(BVOp::Add, w, an.ch[1], bn.ch[1])));
                            }
                        }
                    }
                    if (an.op == BVOp::And) {
                        for (size_t ib = 0; ib < scan_b && add_ops_ < max_add_ops_; ++ib) {
                            const auto& bn = classes_[b].nodes[ib];
                            if (bn.op == BVOp::Or &&
                                ((an.ch[0] == bn.ch[0] && an.ch[1] == bn.ch[1]) ||
                                 (an.ch[0] == bn.ch[1] && an.ch[1] == bn.ch[0]))) {
                                emit(make_bin(BVOp::Add, w, an.ch[0], an.ch[1])); // (x&y)+(x|y) -> x+y
                            }
                        }
                    }
                    if (an.op == BVOp::Xor) {
                        for (size_t ib = 0; ib < scan_b && add_ops_ < max_add_ops_; ++ib) {
                            const auto& bn = classes_[b].nodes[ib];
                            if (bn.op == BVOp::Shl && classes_[find(bn.ch[1])].const_val == std::optional<uint64_t>{1}) {
                                const auto& sn_vec = classes_[find(bn.ch[0])].nodes;
                                const size_t scan_s = std::min(sn_vec.size(), kMaxClassScan);
                                for (size_t is = 0; is < scan_s && add_ops_ < max_add_ops_; ++is) {
                                    const auto& sn = sn_vec[is];
                                    if (sn.op == BVOp::And && sn.ch[0] == an.ch[0] && sn.ch[1] == an.ch[1]) {
                                        emit(make_bin(BVOp::Add, w, an.ch[0], an.ch[1])); // (x^y)+((x&y)<<1) -> x+y
                                    }
                                }
                            }
                        }
                    }
                }
                for (size_t ib = 0; ib < scan_b && add_ops_ < max_add_ops_; ++ib) {
                    const auto& bn = classes_[b].nodes[ib];
                    if (bn.op == BVOp::Neg) emit(make_bin(BVOp::Sub, w, a, bn.ch[0]));
                }
                break;
            }
            case BVOp::Sub: {
                if (cb && *cb == 0) emit(a);
                if (a == b) emit(make_const(0, w));
                if (ca && *ca == 0) emit(make_un(BVOp::Neg, w, b));
                for (const auto& an : classes_[a].nodes) {
                    if (an.op == BVOp::Add && an.ch[1] == b) emit(an.ch[0]); // (x+b)-b -> x
                    if (an.op == BVOp::Or) {
                        for (const auto& bn : classes_[b].nodes) {
                            if (bn.op == BVOp::And && an.ch[0] == bn.ch[0] && an.ch[1] == bn.ch[1]) {
                                emit(make_bin(BVOp::Xor, w, an.ch[0], an.ch[1])); // (x|y)-(x&y) -> x^y
                            }
                        }
                    }
                }
                for (const auto& bn : classes_[b].nodes) {
                    if (bn.op == BVOp::And && bn.ch[0] == a) {
                        emit(make_bin(BVOp::And, w, a, make_un(BVOp::Not, w, bn.ch[1]))); // x-(x&y) -> x&~y
                    }
                    if (bn.op == BVOp::Neg) emit(make_bin(BVOp::Add, w, a, bn.ch[0])); // x-(-y) -> x+y
                }
                emit(make_bin(BVOp::Add, w, a, make_un(BVOp::Neg, w, b)));
                break;
            }
            case BVOp::Mul: {
                if (cb && *cb == 0) emit(make_const(0, w));
                if (cb && *cb == 1) emit(a);
                if (cb && *cb > 1 && std::has_single_bit(*cb)) {
                    uint32_t sh = static_cast<uint32_t>(std::countr_zero(*cb));
                    if (sh < w) emit(make_bin(BVOp::Shl, w, a, make_const(sh, w)));
                }
                for (const auto& bn : classes_[b].nodes) {
                    if (bn.op == BVOp::Add) {
                        emit(make_bin(BVOp::Add, w, make_bin(BVOp::Mul, w, a, bn.ch[0]),
                                      make_bin(BVOp::Mul, w, a, bn.ch[1])));
                    } else if (bn.op == BVOp::Sub) {
                        emit(make_bin(BVOp::Sub, w, make_bin(BVOp::Mul, w, a, bn.ch[0]),
                                      make_bin(BVOp::Mul, w, a, bn.ch[1])));
                    }
                }
                break;
            }
            case BVOp::And: {
                if (cb && *cb == 0) emit(make_const(0, w));
                if (cb && *cb == m) emit(a);
                if (a == b) emit(a);
                for (const auto& bn : classes_[b].nodes) {
                    if (bn.op == BVOp::Not && bn.ch[0] == a) emit(make_const(0, w));
                    if (bn.op == BVOp::Or && (bn.ch[0] == a || bn.ch[1] == a)) emit(a); // a & (a | x) -> a
                    if (bn.op == BVOp::Or) {
                        emit(make_bin(BVOp::Or, w, make_bin(BVOp::And, w, a, bn.ch[0]),
                                      make_bin(BVOp::And, w, a, bn.ch[1])));
                    }
                }
                break;
            }
            case BVOp::Or: {
                if (cb && *cb == 0) emit(a);
                if (cb && *cb == m) emit(make_const(m, w));
                if (a == b) emit(a);
                for (const auto& an : classes_[a].nodes) {
                    if (an.op == BVOp::And) {
                        for (const auto& bn : classes_[b].nodes) {
                            if (bn.op == BVOp::And && an.ch[0] == bn.ch[0]) {
                                emit(make_bin(BVOp::And, w, an.ch[0], make_bin(BVOp::Or, w, an.ch[1], bn.ch[1])));
                            }
                        }
                    }
                }
                for (const auto& bn : classes_[b].nodes) {
                    if (bn.op == BVOp::Not && bn.ch[0] == a) emit(make_const(m, w));
                    if (bn.op == BVOp::And && (bn.ch[0] == a || bn.ch[1] == a)) emit(a); // a | (a & x) -> a
                }
                break;
            }
            case BVOp::Xor: {
                if (cb && *cb == 0) emit(a);
                if (cb && *cb == m) emit(make_un(BVOp::Not, w, a));
                if (a == b) emit(make_const(0, w));
                for (const auto& an : classes_[a].nodes) {
                    if (an.op == BVOp::Xor && an.ch[1] == b) emit(an.ch[0]); // (x^y)^y -> x
                }
                break;
            }
            case BVOp::Shl: {
                if (cb && *cb == 0) emit(a);
                if (cb && *cb > 0 && *cb < w && *cb < 63) {
                    uint64_t powk = (1ULL << *cb) & m;
                    emit(make_bin(BVOp::Mul, w, a, make_const(powk, w)));
                }
                break;
            }
            case BVOp::Eq: {
                if (a == b) emit(make_const(1, 1));
                break;
            }
            case BVOp::Ne: {
                if (a == b) emit(make_const(0, 1));
                break;
            }
            default:
                break;
        }
    }

    uint32_t max_nodes_;
    uint32_t max_add_ops_;
    uint32_t total_nodes_ = 0;
    uint32_t add_ops_ = 0;
    std::vector<EClassId> uf_;
    std::vector<EClass> classes_;
    std::unordered_map<ENode, EClassId, ENodeHash> hashcons_;
    std::vector<EClassId> worklist_;
};

} // namespace

bool egraph_prove_equiv(
    const BVContext& ctx,
    BVNodeId a,
    BVNodeId b,
    const EGraphOptions& opts
) {
    if (a == b) return true;
    if (a >= ctx.nodes().size() || b >= ctx.nodes().size()) return false;
    if (ctx.width(a) != ctx.width(b)) return false;

    EGraph eg(opts.max_nodes);
    std::vector<EClassId> map_out;
    EClassId ca = eg.import_bv_cone(ctx, a, map_out);
    EClassId cb = eg.import_bv_cone(ctx, b, map_out);
    if (ca == UINT32_MAX || cb == UINT32_MAX) return false;
    if (eg.find(ca) == eg.find(cb)) return true;

    eg.saturate(opts.max_iters, ca, cb);
    return eg.find(ca) == eg.find(cb);
}

BVNodeId egraph_optimize(
    BVContext& ctx,
    BVNodeId root,
    const EGraphOptions& opts
) {
    if (root >= ctx.nodes().size()) return root;
    EGraph eg(opts.max_nodes);
    std::vector<EClassId> map_out;
    EClassId croot = eg.import_bv_cone(ctx, root, map_out);
    if (croot == UINT32_MAX) return root;
    eg.saturate(opts.max_iters);
    BVNodeId out = eg.extract(ctx, croot);
    return (out < ctx.nodes().size()) ? out : root;
}

} // namespace brass::verify
