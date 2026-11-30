#include "gpu_mem_safety_internal.hpp"
#include <algorithm>
#include <climits>
#include <cstdint>
#include <unordered_set>

namespace brass::verify {

namespace {

constexpr int64_t sign_ext32_i64(uint64_t imm) noexcept {
    return static_cast<int32_t>(static_cast<uint32_t>(imm));
}

bool match_sub_of_term(BVContext& ctx, BVNodeId expr, BVNodeId target, BVNodeId& out_lhs) {
    const BVNode& n = bv_node(ctx, expr);
    if (n.op == BVOp::Sub && n.b == target) {
        out_lhs = n.a;
        return true;
    }
    if (n.op == BVOp::Add) {
        const BVNode& na = bv_node(ctx, n.a);
        const BVNode& nb = bv_node(ctx, n.b);
        if (nb.op == BVOp::Neg && nb.a == target) {
            out_lhs = n.a;
            return true;
        }
        if (na.op == BVOp::Neg && na.a == target) {
            out_lhs = n.b;
            return true;
        }
    }
    return false;
}

bool peel_elem_index_64(
    BVContext& ctx,
    BVNodeId idx64,
    const std::unordered_map<BVNodeId, uint64_t>& umax_map,
    std::vector<BVNodeId>& out_terms32,
    bool& out_from_add64,
    bool& out_saw_sext,
    int depth) {
    if (depth > 12 || idx64 >= ctx.nodes().size()) return false;
    const BVNode& n = bv_node(ctx, idx64);
    if (n.op == BVOp::Const) {
        if (n.imm == 0) return true;
        if (n.imm <= 0xFFFFFFFFULL) {
            out_terms32.push_back(bv_const(ctx, 32, n.imm));
            return true;
        }
        return false;
    }
    if ((n.op == BVOp::ZExt || n.op == BVOp::SExt) && ctx.width(n.a) == 32) {
        if (n.op == BVOp::SExt) out_saw_sext = true;
        flatten_add32_into(ctx, n.a, out_terms32);
        return true;
    }
    if (is_disjoint_add_like_bv(ctx, n)) {
        if (!peel_elem_index_64(ctx, n.a, umax_map, out_terms32, out_from_add64, out_saw_sext, depth + 1) ||
            !peel_elem_index_64(ctx, n.b, umax_map, out_terms32, out_from_add64, out_saw_sext, depth + 1)) {
            return false;
        }
        out_from_add64 = true;
        return true;
    }
    if (n.op == BVOp::Shl && n.b < ctx.nodes().size() &&
        bv_node(ctx, n.b).op == BVOp::Const && bv_node(ctx, n.b).imm < 31) {
        if (out_saw_sext) return false;
        const uint64_t sh = bv_node(ctx, n.b).imm;
        std::vector<BVNodeId> sub_terms;
        bool sub_add64 = false;
        bool sub_sext = false;
        if (!peel_elem_index_64(ctx, n.a, umax_map, sub_terms, sub_add64, sub_sext, depth + 1) || sub_sext) {
            return false;
        }
        if (sub_terms.size() > 8) return false;
        const uint64_t scale = 1ULL << sh;
        for (BVNodeId t : sub_terms) {
            const uint64_t ua = eval_umax_32(ctx, t, umax_map);
            if (ua > (0xFFFFFFFFULL >> sh)) return false;
            BVNodeId prod = (sh == 0) ? t : bv_bin(ctx, BVOp::Mul, 32, t, bv_const(ctx, 32, scale));
            out_terms32.push_back(prod);
        }
        if (sub_add64 || sub_terms.size() > 1) out_from_add64 = true;
        return true;
    }
    if (n.op == BVOp::Mul) {
        if (out_saw_sext) return false;
        std::vector<BVNodeId> a_terms, b_terms;
        bool a_add64 = false, b_add64 = false;
        bool a_sext = false, b_sext = false;
        if (!peel_elem_index_64(ctx, n.a, umax_map, a_terms, a_add64, a_sext, depth + 1) ||
            !peel_elem_index_64(ctx, n.b, umax_map, b_terms, b_add64, b_sext, depth + 1) ||
            a_sext || b_sext) {
            return false;
        }
        if (a_terms.empty() || b_terms.empty()) return true;
        if (a_terms.size() * b_terms.size() > 8) return false;
        for (BVNodeId ta : a_terms) {
            const uint64_t ua = eval_umax_32(ctx, ta, umax_map);
            const BVNode& na = bv_node(ctx, ta);
            for (BVNodeId tb : b_terms) {
                const uint64_t ub = eval_umax_32(ctx, tb, umax_map);
                if (ua > 0 && ub > (0xFFFFFFFFULL / ua)) return false;
                const BVNode& nb = bv_node(ctx, tb);
                if (na.op == BVOp::Const && na.imm == 1) {
                    out_terms32.push_back(tb);
                } else if (nb.op == BVOp::Const && nb.imm == 1) {
                    out_terms32.push_back(ta);
                } else {
                    out_terms32.push_back(bv_bin(ctx, BVOp::Mul, 32, ta, tb));
                }
            }
        }
        if (a_add64 || b_add64 || (a_terms.size() * b_terms.size() > 1)) {
            out_from_add64 = true;
        }
        return true;
    }
    return false;
}

} // namespace

bool is_disjoint_add_like_bv(const BVContext& ctx, const BVNode& n) noexcept {
    if (n.op == BVOp::Add) return true;
    if (n.op == BVOp::Or) {
        const uint64_t m = width_mask(n.width);
        return ((ctx.interval(n.a).known_zeros | ctx.interval(n.b).known_zeros) & m) == m;
    }
    return false;
}

void flatten_monomial(const BVContext& ctx, BVNodeId node, Monomial& out, int depth) {
    if (depth > 16) {
        out.sym_factors.push_back(node);
        return;
    }
    const BVNode& n = bv_node(ctx, node);
    if (n.op == BVOp::Const) {
        out.const_mul *= n.imm;
        return;
    }
    if (n.op == BVOp::Mul) {
        flatten_monomial(ctx, n.a, out, depth + 1);
        flatten_monomial(ctx, n.b, out, depth + 1);
        return;
    }
    if (n.op == BVOp::Shl && bv_node(ctx, n.b).op == BVOp::Const && bv_node(ctx, n.b).imm < 30) {
        flatten_monomial(ctx, n.a, out, depth + 1);
        out.const_mul <<= bv_node(ctx, n.b).imm;
        return;
    }
    out.sym_factors.push_back(node);
}

BVNodeId build_product_32(BVContext& ctx, const Monomial& m) {
    if (m.sym_factors.empty()) {
        return bv_const(ctx, 32, m.const_mul);
    }
    BVNodeId acc = m.sym_factors[0];
    for (size_t i = 1; i < m.sym_factors.size(); ++i) {
        acc = bv_bin(ctx, BVOp::Mul, 32, acc, m.sym_factors[i]);
    }
    if (m.const_mul != 1) {
        acc = bv_bin(ctx, BVOp::Mul, 32, acc, bv_const(ctx, 32, m.const_mul));
    }
    return acc;
}

bool match_monomial_div(
    BVContext& ctx,
    BVNodeId term,
    const std::vector<BVNodeId>& div_factors,
    BVNodeId& out_q) {
    if (div_factors.empty()) return false;
    Monomial tm;
    flatten_monomial(ctx, term, tm);
    if (tm.const_mul == 0) return false;

    uint64_t need_const = 1;
    std::vector<BVNodeId> need_syms;
    for (BVNodeId f : div_factors) {
        Monomial fm;
        flatten_monomial(ctx, f, fm);
        if (fm.const_mul == 0) return false;
        if (need_const > 0x100000000ULL / std::max<uint64_t>(1, fm.const_mul)) return false;
        need_const *= fm.const_mul;
        need_syms.insert(need_syms.end(), fm.sym_factors.begin(), fm.sym_factors.end());
    }
    if (need_const == 0 || (tm.const_mul % need_const) != 0) return false;

    std::vector<BVNodeId> rem_syms = tm.sym_factors;
    for (BVNodeId nf : need_syms) {
        auto it = std::find(rem_syms.begin(), rem_syms.end(), nf);
        if (it == rem_syms.end()) return false;
        rem_syms.erase(it);
    }
    Monomial rem;
    rem.const_mul = tm.const_mul / need_const;
    rem.sym_factors = std::move(rem_syms);
    out_q = build_product_32(ctx, rem);
    return true;
}

bool match_factors_multiset(
    BVContext& ctx,
    BVNodeId rhs,
    const std::vector<BVNodeId>& factors) {
    Monomial rm;
    flatten_monomial(ctx, rhs, rm);
    Monomial fm;
    for (BVNodeId f : factors) flatten_monomial(ctx, f, fm);
    if (rm.const_mul != fm.const_mul || rm.sym_factors.size() != fm.sym_factors.size()) return false;
    std::vector<BVNodeId> rem = rm.sym_factors;
    for (BVNodeId f : fm.sym_factors) {
        auto it = std::find(rem.begin(), rem.end(), f);
        if (it == rem.end()) return false;
        rem.erase(it);
    }
    return true;
}

void flatten_add32_into(const BVContext& ctx, BVNodeId expr32, std::vector<BVNodeId>& out) {
    const BVNode& n = bv_node(ctx, expr32);
    if (is_disjoint_add_like_bv(ctx, n)) {
        flatten_add32_into(ctx, n.a, out);
        flatten_add32_into(ctx, n.b, out);
        return;
    }
    if (n.op == BVOp::Const && n.imm == 0) {
        return;
    }
    out.push_back(expr32);
}

BVNodeId sum_terms_32(BVContext& ctx, const std::vector<BVNodeId>& terms) {
    if (terms.empty()) return bv_const(ctx, 32, 0);
    BVNodeId acc = terms[0];
    for (size_t i = 1; i < terms.size(); ++i) {
        acc = bv_bin(ctx, BVOp::Add, 32, acc, terms[i]);
    }
    return acc;
}

BVNodeId sum_terms_64(BVContext& ctx, const std::vector<BVNodeId>& terms) {
    if (terms.empty()) return bv_const(ctx, 64, 0);
    BVNodeId acc = bv_ext(ctx, false, 64, terms[0]);
    for (size_t i = 1; i < terms.size(); ++i) {
        acc = bv_bin(ctx, BVOp::Add, 64, acc, bv_ext(ctx, false, 64, terms[i]));
    }
    return acc;
}

std::vector<BVNodeId> cancel_add_sub_terms_32(BVContext& ctx, const std::vector<BVNodeId>& terms) {
    std::vector<BVNodeId> cur = terms;
    bool changed = true;
    int passes = 0;
    while (changed && passes < 4) {
        changed = false;
        ++passes;
        for (size_t i = 0; i < cur.size() && !changed; ++i) {
            for (size_t j = 0; j < cur.size(); ++j) {
                if (i == j) continue;
                BVNodeId lhs = 0;
                if (match_sub_of_term(ctx, cur[i], cur[j], lhs)) {
                    std::vector<BVNodeId> next;
                    next.reserve(cur.size());
                    for (size_t k = 0; k < cur.size(); ++k) {
                        if (k == i) flatten_add32_into(ctx, lhs, next);
                        else if (k != j) next.push_back(cur[k]);
                    }
                    cur = std::move(next);
                    changed = true;
                    break;
                }
            }
        }
    }
    return cur;
}

void collect_active_bounds(
    const BVContext& ctx,
    BVNodeId root,
    std::unordered_map<BVNodeId, uint64_t>& umin_map,
    std::unordered_map<BVNodeId, uint64_t>& umax_map) {
    std::unordered_map<BVNodeId, int64_t> smin_map;
    std::unordered_map<BVNodeId, int64_t> smax_map;

    auto record_ub = [&](BVNodeId v, uint64_t ub) {
        auto it = umax_map.find(v);
        if (it == umax_map.end() || ub < it->second) umax_map[v] = ub;
    };
    auto record_lb = [&](BVNodeId v, uint64_t lb) {
        auto it = umin_map.find(v);
        if (it == umin_map.end() || lb > it->second) umin_map[v] = lb;
    };
    auto record_sub = [&](BVNodeId v, int64_t sb) {
        auto it = smax_map.find(v);
        if (it == smax_map.end() || sb < it->second) smax_map[v] = sb;
    };
    auto record_slb = [&](BVNodeId v, int64_t sa) {
        auto it = smin_map.find(v);
        if (it == smin_map.end() || sa > it->second) smin_map[v] = sa;
    };
    auto apply_signed_cmp = [&](BVOp op, BVNodeId a, BVNodeId b) {
        if (a >= ctx.nodes().size() || b >= ctx.nodes().size() || ctx.width(a) != 32) return;
        const bool a_const = bv_node(ctx, a).op == BVOp::Const;
        const bool b_const = bv_node(ctx, b).op == BVOp::Const;
        if (op == BVOp::Slt) {
            if (b_const) {
                int64_t c = sign_ext32_i64(bv_node(ctx, b).imm);
                if (c > INT32_MIN) record_sub(a, c - 1);
            }
            if (a_const) {
                int64_t c = sign_ext32_i64(bv_node(ctx, a).imm);
                if (c < INT32_MAX) record_slb(b, c + 1);
            }
        } else if (op == BVOp::Sle) {
            if (b_const) record_sub(a, sign_ext32_i64(bv_node(ctx, b).imm));
            if (a_const) record_slb(b, sign_ext32_i64(bv_node(ctx, a).imm));
        } else if (op == BVOp::Sge) {
            if (b_const) record_slb(a, sign_ext32_i64(bv_node(ctx, b).imm));
            if (a_const) record_sub(b, sign_ext32_i64(bv_node(ctx, a).imm));
        } else if (op == BVOp::Sgt) {
            if (b_const) {
                int64_t c = sign_ext32_i64(bv_node(ctx, b).imm);
                if (c < INT32_MAX) record_slb(a, c + 1);
            }
            if (a_const) {
                int64_t c = sign_ext32_i64(bv_node(ctx, a).imm);
                if (c > INT32_MIN) record_sub(b, c - 1);
            }
        }
    };

    std::vector<BVNodeId> work = {root};
    std::unordered_set<BVNodeId> seen;
    while (!work.empty() && seen.size() < 2048) {
        BVNodeId node = work.back();
        work.pop_back();
        if (node >= ctx.nodes().size() || !seen.insert(node).second) continue;
        const BVNode& n = bv_node(ctx, node);
        if (n.op == BVOp::And) {
            work.push_back(n.a);
            work.push_back(n.b);
            continue;
        }
        if (n.op == BVOp::Ult) {
            if (n.b < ctx.nodes().size() && bv_node(ctx, n.b).op == BVOp::Const &&
                bv_node(ctx, n.b).imm > 0) {
                record_ub(n.a, bv_node(ctx, n.b).imm - 1);
            }
            if (n.a < ctx.nodes().size() && bv_node(ctx, n.a).op == BVOp::Const) {
                uint64_t c = bv_node(ctx, n.a).imm;
                if (c < UINT64_MAX) record_lb(n.b, c + 1);
            }
        } else if (n.op == BVOp::Ule && n.b < ctx.nodes().size() &&
                   bv_node(ctx, n.b).op == BVOp::Const) {
            record_ub(n.a, bv_node(ctx, n.b).imm);
        } else if (n.op == BVOp::Uge && n.b < ctx.nodes().size() &&
                   bv_node(ctx, n.b).op == BVOp::Const) {
            record_lb(n.a, bv_node(ctx, n.b).imm);
        } else if (n.op == BVOp::Ugt && n.b < ctx.nodes().size() &&
                   bv_node(ctx, n.b).op == BVOp::Const) {
            uint64_t c = bv_node(ctx, n.b).imm;
            if (c < UINT64_MAX) record_lb(n.a, c + 1);
        } else if (n.op == BVOp::Slt || n.op == BVOp::Sle || n.op == BVOp::Sge || n.op == BVOp::Sgt) {
            apply_signed_cmp(n.op, n.a, n.b);
        } else if (n.op == BVOp::Eq) {
            if (n.b < ctx.nodes().size() && bv_node(ctx, n.b).op == BVOp::Const) {
                uint64_t c = bv_node(ctx, n.b).imm;
                record_ub(n.a, c);
                record_lb(n.a, c);
            } else if (n.a < ctx.nodes().size() && bv_node(ctx, n.a).op == BVOp::Const) {
                uint64_t c = bv_node(ctx, n.a).imm;
                record_ub(n.b, c);
                record_lb(n.b, c);
            }
        } else if (n.op == BVOp::Not && n.a < ctx.nodes().size()) {
            const BVNode& in = bv_node(ctx, n.a);
            if (in.op == BVOp::Ult) {
                if (in.a < ctx.nodes().size() && bv_node(ctx, in.a).op == BVOp::Const) {
                    record_ub(in.b, bv_node(ctx, in.a).imm);
                }
                if (in.b < ctx.nodes().size() && bv_node(ctx, in.b).op == BVOp::Const) {
                    record_lb(in.a, bv_node(ctx, in.b).imm);
                }
            } else if (in.op == BVOp::Slt) {
                apply_signed_cmp(BVOp::Sge, in.a, in.b);
            } else if (in.op == BVOp::Sle) {
                apply_signed_cmp(BVOp::Sgt, in.a, in.b);
            } else if (in.op == BVOp::Sge) {
                apply_signed_cmp(BVOp::Slt, in.a, in.b);
            } else if (in.op == BVOp::Sgt) {
                apply_signed_cmp(BVOp::Sle, in.a, in.b);
            } else if (in.op == BVOp::Eq) {
                if (in.b < ctx.nodes().size() && bv_node(ctx, in.b).op == BVOp::Const &&
                    bv_node(ctx, in.b).imm == 0) {
                    record_lb(in.a, 1);
                } else if (in.a < ctx.nodes().size() && bv_node(ctx, in.a).op == BVOp::Const &&
                           bv_node(ctx, in.a).imm == 0) {
                    record_lb(in.b, 1);
                }
            }
        }
    }

    // Two's complement: smin >= 0 guarantees bit 31 is 0 (0 <=_u v <= 0x7FFFFFFF).
    for (const auto& [v, sa] : smin_map) {
        if (sa >= 0) {
            record_lb(v, static_cast<uint64_t>(sa));
            record_ub(v, 0x7FFFFFFFULL);
        }
    }
    // Only merge signed upper bounds into unsigned umax when non-negativity is proven.
    for (const auto& [v, sb] : smax_map) {
        if (sb < 0) continue;
        const bool nonneg_smin = smin_map.count(v) && smin_map[v] >= 0;
        const bool nonneg_iv = (ctx.interval(v).umax & 0xFFFFFFFFULL) < 0x80000000ULL;
        const bool nonneg_ub = umax_map.count(v) && (umax_map[v] & 0xFFFFFFFFULL) < 0x80000000ULL;
        if (nonneg_smin || nonneg_iv || nonneg_ub) {
            record_ub(v, static_cast<uint64_t>(sb));
        }
    }
}

uint64_t eval_umax_32(
    const BVContext& ctx,
    BVNodeId node,
    const std::unordered_map<BVNodeId, uint64_t>& umax_map,
    int depth) {
    if (depth > 8 || node >= ctx.nodes().size()) return 0xFFFFFFFFULL;
    uint64_t ub = ctx.interval(node).umax & 0xFFFFFFFFULL;
    if (auto it = umax_map.find(node); it != umax_map.end()) {
        ub = std::min<uint64_t>(ub, it->second & 0xFFFFFFFFULL);
    }
    const BVNode& n = bv_node(ctx, node);
    if (n.op == BVOp::Const) return n.imm & 0xFFFFFFFFULL;
    if ((n.op == BVOp::ZExt || n.op == BVOp::Extract) && ctx.width(n.a) >= 32) {
        uint64_t sub = eval_umax_32(ctx, n.a, umax_map, depth + 1);
        if (n.op == BVOp::Extract && n.imm >= n.extra && (n.imm - n.extra + 1) < 32) {
            uint64_t wbits = n.imm - n.extra + 1;
            uint64_t mask = (1ULL << wbits) - 1ULL;
            if (n.extra == 0) return std::min<uint64_t>({ub, sub, mask});
            if (ctx.width(n.a) <= 32) return std::min<uint64_t>({ub, sub >> n.extra, mask});
            return std::min<uint64_t>(ub, mask);
        }
        return std::min<uint64_t>(ub, sub);
    }
    if (n.op == BVOp::LShr && n.b < ctx.nodes().size() &&
        bv_node(ctx, n.b).op == BVOp::Const && bv_node(ctx, n.b).imm < 32) {
        return std::min<uint64_t>(ub, eval_umax_32(ctx, n.a, umax_map, depth + 1) >> bv_node(ctx, n.b).imm);
    }
    if (n.op == BVOp::Shl && n.b < ctx.nodes().size() &&
        bv_node(ctx, n.b).op == BVOp::Const && bv_node(ctx, n.b).imm < 31 && ctx.width(node) <= 32) {
        uint64_t sh = bv_node(ctx, n.b).imm;
        uint64_t a = eval_umax_32(ctx, n.a, umax_map, depth + 1);
        if (a <= (0xFFFFFFFFULL >> sh)) return std::min<uint64_t>(ub, a << sh);
    }
    if (n.op == BVOp::UDiv && n.b < ctx.nodes().size() && bv_node(ctx, n.b).op == BVOp::Const &&
        bv_node(ctx, n.b).imm > 0) {
        return std::min<uint64_t>(ub, eval_umax_32(ctx, n.a, umax_map, depth + 1) / bv_node(ctx, n.b).imm);
    }
    if (n.op == BVOp::And && n.b < ctx.nodes().size() && bv_node(ctx, n.b).op == BVOp::Const) {
        return std::min<uint64_t>({ub, eval_umax_32(ctx, n.a, umax_map, depth + 1), bv_node(ctx, n.b).imm});
    }
    if (n.op == BVOp::Add && ctx.width(node) <= 32) {
        uint64_t a = eval_umax_32(ctx, n.a, umax_map, depth + 1);
        uint64_t b = eval_umax_32(ctx, n.b, umax_map, depth + 1);
        if (a <= 0xFFFFFFFFULL - b) return std::min<uint64_t>(ub, a + b);
    }
    if (n.op == BVOp::Mul) {
        uint64_t a = eval_umax_32(ctx, n.a, umax_map, depth + 1);
        uint64_t b = eval_umax_32(ctx, n.b, umax_map, depth + 1);
        if (b == 0) return 0ULL;
        if (a <= 0xFFFFFFFFULL / b) return std::min<uint64_t>(ub, a * b);
    }
    return ub;
}

uint64_t eval_umin_32(
    const BVContext& ctx,
    BVNodeId node,
    const std::unordered_map<BVNodeId, uint64_t>& umin_map,
    const std::unordered_map<BVNodeId, uint64_t>& umax_map,
    int depth) {
    if (depth > 8 || node >= ctx.nodes().size()) return 0ULL;
    uint64_t lb = ctx.interval(node).umin & 0xFFFFFFFFULL;
    if (auto it = umin_map.find(node); it != umin_map.end()) {
        lb = std::max<uint64_t>(lb, it->second & 0xFFFFFFFFULL);
    }
    const BVNode& n = bv_node(ctx, node);
    if (n.op == BVOp::Const) return n.imm & 0xFFFFFFFFULL;
    if (n.op == BVOp::ZExt && ctx.width(n.a) <= 32) {
        lb = std::max(lb, eval_umin_32(ctx, n.a, umin_map, umax_map, depth + 1));
    } else if (n.op == BVOp::LShr && n.b < ctx.nodes().size() &&
               bv_node(ctx, n.b).op == BVOp::Const && bv_node(ctx, n.b).imm < 32) {
        uint64_t sub = eval_umin_32(ctx, n.a, umin_map, umax_map, depth + 1);
        lb = std::max(lb, sub >> bv_node(ctx, n.b).imm);
    } else if (n.op == BVOp::Shl && n.b < ctx.nodes().size() &&
               bv_node(ctx, n.b).op == BVOp::Const && bv_node(ctx, n.b).imm < 31 && ctx.width(node) <= 32) {
        uint64_t sh = bv_node(ctx, n.b).imm;
        uint64_t ua = eval_umax_32(ctx, n.a, umax_map, depth + 1);
        if (ua <= (0xFFFFFFFFULL >> sh)) {
            lb = std::max(lb, eval_umin_32(ctx, n.a, umin_map, umax_map, depth + 1) << sh);
        }
    } else if (n.op == BVOp::UDiv && n.b < ctx.nodes().size() &&
               bv_node(ctx, n.b).op == BVOp::Const && bv_node(ctx, n.b).imm > 0) {
        uint64_t sub = eval_umin_32(ctx, n.a, umin_map, umax_map, depth + 1);
        lb = std::max(lb, sub / bv_node(ctx, n.b).imm);
    } else if (n.op == BVOp::Add && ctx.width(node) <= 32) {
        uint64_t ua = eval_umax_32(ctx, n.a, umax_map, depth + 1);
        uint64_t ub = eval_umax_32(ctx, n.b, umax_map, depth + 1);
        if (ua + ub <= 0xFFFFFFFFULL) {
            uint64_t la = eval_umin_32(ctx, n.a, umin_map, umax_map, depth + 1);
            uint64_t lb2 = eval_umin_32(ctx, n.b, umin_map, umax_map, depth + 1);
            lb = std::max(lb, la + lb2);
        }
    } else if (n.op == BVOp::Mul && ctx.width(node) <= 32) {
        uint64_t ua = eval_umax_32(ctx, n.a, umax_map, depth + 1);
        uint64_t ub = eval_umax_32(ctx, n.b, umax_map, depth + 1);
        if (ua == 0 || ub <= 0xFFFFFFFFULL / ua) {
            uint64_t la = eval_umin_32(ctx, n.a, umin_map, umax_map, depth + 1);
            uint64_t lb2 = eval_umin_32(ctx, n.b, umin_map, umax_map, depth + 1);
            lb = std::max(lb, la * lb2);
        }
    }
    return lb;
}

bool peel_byte_offset_64(
    BVContext& ctx,
    BVNodeId node64,
    uint32_t elem_bytes,
    const std::unordered_map<BVNodeId, uint64_t>& umax_map,
    std::vector<BVNodeId>& out_terms32,
    BVNodeId& out_single32,
    bool& out_from_add64,
    bool& out_saw_sext,
    int depth) {
    if (depth > 12 || elem_bytes == 0 || node64 >= ctx.nodes().size()) return false;
    const BVNode& n = bv_node(ctx, node64);

    if (n.op == BVOp::Const) {
        if (n.imm == 0) {
            if (out_single32 == 0) out_single32 = bv_const(ctx, 32, 0);
            return true;
        }
        if ((n.imm % elem_bytes) == 0 && (n.imm / elem_bytes) <= 0xFFFFFFFFULL) {
            BVNodeId e32 = bv_const(ctx, 32, n.imm / elem_bytes);
            out_terms32.push_back(e32);
            if (out_single32 == 0) out_single32 = e32;
            else {
                out_from_add64 = true;
                out_single32 = 0;
            }
            return true;
        }
        return false;
    }

    BVNodeId idx64 = 0;
    if (elem_bytes == 1) {
        idx64 = node64;
    } else if (n.op == BVOp::Shl && n.b < ctx.nodes().size() && bv_node(ctx, n.b).op == BVOp::Const) {
        uint64_t sh = bv_node(ctx, n.b).imm;
        if (sh < 31 && (1ULL << sh) == elem_bytes) idx64 = n.a;
    } else if (n.op == BVOp::Mul) {
        if (bv_node(ctx, n.b).op == BVOp::Const && bv_node(ctx, n.b).imm == elem_bytes) idx64 = n.a;
        else if (bv_node(ctx, n.a).op == BVOp::Const && bv_node(ctx, n.a).imm == elem_bytes) idx64 = n.b;
    }

    if (idx64 != 0) {
        std::vector<BVNodeId> sub_terms;
        bool sub_add64 = false;
        bool sub_sext = false;
        if (peel_elem_index_64(ctx, idx64, umax_map, sub_terms, sub_add64, sub_sext, 0)) {
            if (sub_sext) out_saw_sext = true;
            if (sub_add64) out_from_add64 = true;
            if (sub_terms.empty()) {
                if (out_single32 == 0) out_single32 = bv_const(ctx, 32, 0);
                return true;
            }
            const BVNode& idxn = bv_node(ctx, idx64);
            const bool direct_ext32 = (idxn.op == BVOp::ZExt || idxn.op == BVOp::SExt) && ctx.width(idxn.a) == 32;
            out_terms32.insert(out_terms32.end(), sub_terms.begin(), sub_terms.end());
            if (!sub_add64 && out_single32 == 0 && direct_ext32) {
                out_single32 = idxn.a;
            } else if (!sub_add64 && out_single32 == 0 && sub_terms.size() == 1) {
                out_single32 = sub_terms[0];
            } else {
                out_from_add64 = true;
                out_single32 = 0;
            }
            return true;
        }
    }

    if (is_disjoint_add_like_bv(ctx, n)) {
        std::vector<BVNodeId> lhs_terms, rhs_terms;
        BVNodeId lhs_single = 0, rhs_single = 0;
        bool lhs_add64 = false, rhs_add64 = false;
        if (!peel_byte_offset_64(ctx, n.a, elem_bytes, umax_map, lhs_terms, lhs_single, lhs_add64, out_saw_sext, depth + 1) ||
            !peel_byte_offset_64(ctx, n.b, elem_bytes, umax_map, rhs_terms, rhs_single, rhs_add64, out_saw_sext, depth + 1)) {
            return false;
        }
        out_terms32.insert(out_terms32.end(), lhs_terms.begin(), lhs_terms.end());
        out_terms32.insert(out_terms32.end(), rhs_terms.begin(), rhs_terms.end());
        if (lhs_terms.empty() && !rhs_add64 && rhs_single != 0) {
            out_single32 = rhs_single;
            return true;
        }
        if (rhs_terms.empty() && !lhs_add64 && lhs_single != 0) {
            out_single32 = lhs_single;
            return true;
        }
        out_from_add64 = true;
        out_single32 = 0;
        return true;
    }
    return false;
}

} // namespace brass::verify
