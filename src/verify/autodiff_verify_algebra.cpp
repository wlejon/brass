#include "autodiff_verify_algebra.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <unordered_set>

namespace brass::verify::ad_verify_detail {

uint64_t fp_const_bits(double v, uint32_t w) noexcept {
    if (w == 32) {
        float f = static_cast<float>(v);
        return static_cast<uint64_t>(std::bit_cast<uint32_t>(f));
    }
    return std::bit_cast<uint64_t>(v);
}

double bits_to_double(uint64_t bits, uint32_t w) noexcept {
    if (w == 32) {
        return static_cast<double>(std::bit_cast<float>(static_cast<uint32_t>(bits)));
    }
    return std::bit_cast<double>(bits);
}

namespace {

// The interval and algebra provers try every outcome of the comparisons they find:
// 2^n passes. Past this many they decline, rather than run for minutes.
constexpr size_t kMaxCaseSplitCmps = 12;

void flatten_concat(const BVContext& ctx, BVNodeId id, std::vector<BVNodeId>& chunks) {
    const BVNode& n = ctx.nodes()[id];
    if (n.op == BVOp::Concat) {
        flatten_concat(ctx, n.a, chunks);
        flatten_concat(ctx, n.b, chunks);
    } else {
        chunks.push_back(id);
    }
}

BVNodeId unwrap_byte_concat(BVContext& ctx, BVNodeId id, int depth = 0) {
    if (depth > 24) return id;
    const BVNode& n = ctx.nodes()[id];
    if (n.op != BVOp::Concat) return id;
    std::vector<BVNodeId> chunks;
    flatten_concat(ctx, id, chunks);
    if (chunks.size() < 2) return id;

    bool all_const = true;
    uint64_t val = 0;
    for (BVNodeId c : chunks) {
        const BVNode& cn = ctx.nodes()[c];
        if (cn.op != BVOp::Const) { all_const = false; break; }
        val = (val << cn.width) | (cn.imm & width_mask(cn.width));
    }
    if (all_const) return ctx.make_const(val, n.width);

    if (ctx.nodes()[chunks[0]].op == BVOp::Extract) {
        BVNodeId src = ctx.nodes()[chunks[0]].a;
        uint32_t expected_hi = n.width - 1;
        bool same_src = (ctx.width(src) == n.width);
        for (BVNodeId c : chunks) {
            const BVNode& cn = ctx.nodes()[c];
            if (cn.op != BVOp::Extract || cn.a != src || cn.imm != expected_hi) {
                same_src = false;
                break;
            }
            expected_hi = (cn.extra == 0) ? UINT32_MAX : (cn.extra - 1);
        }
        if (same_src && expected_hi == UINT32_MAX) {
            return unwrap_byte_concat(ctx, src, depth + 1);
        }
    }

    if (ctx.nodes()[chunks[0]].op == BVOp::Ite) {
        BVNodeId g = ctx.nodes()[chunks[0]].a;
        bool same_g = true;
        for (BVNodeId c : chunks) {
            if (ctx.nodes()[c].op != BVOp::Ite || ctx.nodes()[c].a != g) { same_g = false; break; }
        }
        if (same_g) {
            BVNodeId tc = ctx.nodes()[chunks[0]].b;
            BVNodeId fc = ctx.nodes()[chunks[0]].c;
            for (size_t i = 1; i < chunks.size(); ++i) {
                tc = ctx.make_concat(tc, ctx.nodes()[chunks[i]].b);
                fc = ctx.make_concat(fc, ctx.nodes()[chunks[i]].c);
            }
            return ctx.make_ite(g, unwrap_byte_concat(ctx, tc, depth + 1),
                                unwrap_byte_concat(ctx, fc, depth + 1));
        }
    }
    return id;
}

struct PolyExpr {
    bool valid = false;
    std::map<std::vector<BVNodeId>, double> terms;
    static PolyExpr constant(double c) {
        PolyExpr p; p.valid = true;
        if (c != 0.0) p.terms[{}] = c;
        return p;
    }
    static PolyExpr atom(BVNodeId id) {
        PolyExpr p; p.valid = true; p.terms[{id}] = 1.0;
        return p;
    }
};

PolyExpr poly_add(const PolyExpr& a, const PolyExpr& b, double sign = 1.0) {
    if (!a.valid || !b.valid) return {};
    PolyExpr out = a;
    for (const auto& [m, c] : b.terms) {
        double nv = out.terms[m] + sign * c;
        if (std::abs(nv) <= 1e-12) out.terms.erase(m);
        else out.terms[m] = nv;
    }
    return out;
}

PolyExpr poly_mul(const PolyExpr& a, const PolyExpr& b) {
    if (!a.valid || !b.valid || a.terms.size() * b.terms.size() > 512) return {};
    PolyExpr out; out.valid = true;
    for (const auto& [ma, ca] : a.terms) {
        for (const auto& [mb, cb] : b.terms) {
            std::vector<BVNodeId> m;
            m.reserve(ma.size() + mb.size());
            std::merge(ma.begin(), ma.end(), mb.begin(), mb.end(), std::back_inserter(m));
            double nv = out.terms[m] + ca * cb;
            if (std::abs(nv) <= 1e-12) out.terms.erase(m);
            else out.terms[m] = nv;
        }
    }
    return out;
}

int eval_guard_under_env(const BVContext& ctx, BVNodeId id,
                         const std::unordered_map<BVNodeId, bool>& cmp_env,
                         std::unordered_map<BVNodeId, int>& memo, int depth = 0) {
    if (depth > 32) return -1;
    if (auto it = cmp_env.find(id); it != cmp_env.end()) return it->second ? 1 : 0;
    if (auto it = memo.find(id); it != memo.end()) return it->second;
    const BVNode& n = ctx.nodes()[id];
    int res = -1;
    switch (n.op) {
        case BVOp::Const:
            res = (n.imm != 0) ? 1 : 0;
            break;
        case BVOp::Not: {
            int a = eval_guard_under_env(ctx, n.a, cmp_env, memo, depth + 1);
            if (a >= 0) res = a ? 0 : 1;
            break;
        }
        case BVOp::And: {
            int a = eval_guard_under_env(ctx, n.a, cmp_env, memo, depth + 1);
            int b = eval_guard_under_env(ctx, n.b, cmp_env, memo, depth + 1);
            if (a == 0 || b == 0) res = 0;
            else if (a == 1 && b == 1) res = 1;
            break;
        }
        case BVOp::Or: {
            int a = eval_guard_under_env(ctx, n.a, cmp_env, memo, depth + 1);
            int b = eval_guard_under_env(ctx, n.b, cmp_env, memo, depth + 1);
            if (a == 1 || b == 1) res = 1;
            else if (a == 0 && b == 0) res = 0;
            break;
        }
        case BVOp::ZExt:
        case BVOp::SExt:
            res = eval_guard_under_env(ctx, n.a, cmp_env, memo, depth + 1);
            break;
        case BVOp::Eq:
        case BVOp::Ne: {
            auto eval_int = [&](BVNodeId nid, int64_t& out) -> bool {
                const BVNode& nd = ctx.nodes()[nid];
                if (nd.op == BVOp::Const) { out = static_cast<int64_t>(nd.imm); return true; }
                if (nd.op == BVOp::Ite) {
                    int c = eval_guard_under_env(ctx, nd.a, cmp_env, memo, depth + 1);
                    if (c == 1 && ctx.nodes()[nd.b].op == BVOp::Const) { out = static_cast<int64_t>(ctx.nodes()[nd.b].imm); return true; }
                    if (c == 0 && ctx.nodes()[nd.c].op == BVOp::Const) { out = static_cast<int64_t>(ctx.nodes()[nd.c].imm); return true; }
                }
                int bv = eval_guard_under_env(ctx, nid, cmp_env, memo, depth + 1);
                if (bv >= 0) { out = bv; return true; }
                return false;
            };
            int64_t va = 0, vb = 0;
            if (eval_int(n.a, va) && eval_int(n.b, vb)) {
                res = (n.op == BVOp::Eq) ? (va == vb ? 1 : 0) : (va != vb ? 1 : 0);
            }
            break;
        }
        case BVOp::Ite: {
            int c = eval_guard_under_env(ctx, n.a, cmp_env, memo, depth + 1);
            if (c == 1) res = eval_guard_under_env(ctx, n.b, cmp_env, memo, depth + 1);
            else if (c == 0) res = eval_guard_under_env(ctx, n.c, cmp_env, memo, depth + 1);
            break;
        }
        default:
            break;
    }
    memo[id] = res;
    return res;
}

void collect_fp_cmps(const BVContext& ctx, BVNodeId id, std::unordered_set<BVNodeId>& visited,
                     std::vector<BVNodeId>& cmps) {
    if (!visited.insert(id).second || cmps.size() >= 6) return;
    const BVNode& n = ctx.nodes()[id];
    if (n.op == BVOp::FLt || n.op == BVOp::FLe || n.op == BVOp::FGt ||
        n.op == BVOp::FGe || n.op == BVOp::FEq || n.op == BVOp::FNe) {
        cmps.push_back(id);
        return;
    }
    if (n.op == BVOp::Const || n.op == BVOp::Var) return;
    if (n.a < ctx.nodes().size() && n.a != id) collect_fp_cmps(ctx, n.a, visited, cmps);
    if (n.b < ctx.nodes().size() && n.b != id && n.op != BVOp::Not && n.op != BVOp::FNeg &&
        n.op != BVOp::FAbs && n.op != BVOp::FSqrt && n.op != BVOp::ZExt && n.op != BVOp::SExt &&
        n.op != BVOp::Extract) {
        collect_fp_cmps(ctx, n.b, visited, cmps);
    }
    if (n.op == BVOp::Ite || n.op == BVOp::FFma) collect_fp_cmps(ctx, n.c, visited, cmps);
}

PolyExpr extract_real_poly_under(const BVContext& ctx, BVNodeId id,
                                 const std::unordered_map<BVNodeId, bool>& cmp_env,
                                 std::unordered_map<BVNodeId, int>& gmemo,
                                 std::unordered_map<BVNodeId, PolyExpr>& memo, int depth = 0) {
    if (depth > 48) return {};
    if (auto it = memo.find(id); it != memo.end()) return it->second;
    const BVNode& n = ctx.nodes()[id];
    PolyExpr res;
    switch (n.op) {
        case BVOp::Const: {
            double v = bits_to_double(n.imm, n.width);
            if (std::isfinite(v)) res = PolyExpr::constant(v);
            break;
        }
        case BVOp::Var: res = PolyExpr::atom(id); break;
        case BVOp::FpTrunc:
        case BVOp::FpExt:
            res = extract_real_poly_under(ctx, n.a, cmp_env, gmemo, memo, depth + 1);
            break;
        case BVOp::FNeg:
            res = poly_mul(PolyExpr::constant(-1.0),
                           extract_real_poly_under(ctx, n.a, cmp_env, gmemo, memo, depth + 1));
            break;
        case BVOp::FAdd:
            res = poly_add(extract_real_poly_under(ctx, n.a, cmp_env, gmemo, memo, depth + 1),
                           extract_real_poly_under(ctx, n.b, cmp_env, gmemo, memo, depth + 1), +1.0);
            break;
        case BVOp::FSub:
            res = poly_add(extract_real_poly_under(ctx, n.a, cmp_env, gmemo, memo, depth + 1),
                           extract_real_poly_under(ctx, n.b, cmp_env, gmemo, memo, depth + 1), -1.0);
            break;
        case BVOp::FMul:
            res = poly_mul(extract_real_poly_under(ctx, n.a, cmp_env, gmemo, memo, depth + 1),
                           extract_real_poly_under(ctx, n.b, cmp_env, gmemo, memo, depth + 1));
            break;
        case BVOp::FFma: {
            PolyExpr ab = poly_mul(extract_real_poly_under(ctx, n.a, cmp_env, gmemo, memo, depth + 1),
                                   extract_real_poly_under(ctx, n.b, cmp_env, gmemo, memo, depth + 1));
            res = poly_add(ab, extract_real_poly_under(ctx, n.c, cmp_env, gmemo, memo, depth + 1), +1.0);
            break;
        }
        case BVOp::Ite: {
            int c = eval_guard_under_env(ctx, n.a, cmp_env, gmemo);
            if (c == 1) res = extract_real_poly_under(ctx, n.b, cmp_env, gmemo, memo, depth + 1);
            else if (c == 0) res = extract_real_poly_under(ctx, n.c, cmp_env, gmemo, memo, depth + 1);
            else {
                PolyExpr t = extract_real_poly_under(ctx, n.b, cmp_env, gmemo, memo, depth + 1);
                PolyExpr f = extract_real_poly_under(ctx, n.c, cmp_env, gmemo, memo, depth + 1);
                if (t.valid && f.valid && poly_add(t, f, -1.0).terms.empty()) res = t;
                else res = PolyExpr::atom(id);
            }
            break;
        }
        default: res = PolyExpr::atom(id); break;
    }
    memo[id] = res;
    return res;
}

struct SoundInterval {
    double lo = -INFINITY;
    double hi = +INFINITY;
    bool may_be_nan = true;
    bool finite_non_nan() const noexcept {
        return !may_be_nan && std::isfinite(lo) && std::isfinite(hi) && lo <= hi;
    }
};

SoundInterval eval_sound_fp_interval(const BVContext& ctx, BVNodeId id,
                                     const std::unordered_map<BVNodeId, SoundInterval>& var_boxes,
                                     const std::unordered_map<BVNodeId, bool>& cmp_env,
                                     std::unordered_map<BVNodeId, int>& gmemo,
                                     std::unordered_map<BVNodeId, SoundInterval>& memo, int depth = 0) {
    if (depth > 64) return {};
    if (auto it = memo.find(id); it != memo.end()) return it->second;
    if (auto it = var_boxes.find(id); it != var_boxes.end()) return it->second;
    const BVNode& n = ctx.nodes()[id];
    SoundInterval out;
    auto join = [](const SoundInterval& a, const SoundInterval& b) -> SoundInterval {
        return {std::min(a.lo, b.lo), std::max(a.hi, b.hi), a.may_be_nan || b.may_be_nan};
    };
    // Bounds are computed in double and widened by one double ulp, which covers one
    // double rounding. `fit` then rounds them outward to the node's own precision, so an
    // f32 result covers f32 rounding, and a bound past that precision's largest finite
    // value becomes infinite (the operation may overflow). Other widths are not modelled.
    auto pad_lo = [](double v) { return std::isfinite(v) ? std::nextafter(v, -INFINITY) : v; };
    auto pad_hi = [](double v) { return std::isfinite(v) ? std::nextafter(v, +INFINITY) : v; };
    auto fit = [&](SoundInterval iv) -> SoundInterval {
        if (!iv.finite_non_nan()) return iv;
        if (n.width == 64) return iv;
        if (n.width != 32) return {};
        // (static: read only inside the lambdas below, a plain constexpr local is never captured, and MSVC calls it unused.)
        static constexpr double kMax = static_cast<double>(std::numeric_limits<float>::max());
        auto down = [&](double v) -> double {
            if (v < -kMax) return -INFINITY;
            if (v > kMax) return kMax;
            float f = static_cast<float>(v);
            if (static_cast<double>(f) > v) f = std::nextafter(f, -std::numeric_limits<float>::infinity());
            return std::isfinite(f) ? static_cast<double>(f) : -INFINITY;
        };
        auto up = [&](double v) -> double {
            if (v > kMax) return +INFINITY;
            if (v < -kMax) return -kMax;
            float f = static_cast<float>(v);
            if (static_cast<double>(f) < v) f = std::nextafter(f, std::numeric_limits<float>::infinity());
            return std::isfinite(f) ? static_cast<double>(f) : +INFINITY;
        };
        return {down(iv.lo), up(iv.hi), false};
    };

    switch (n.op) {
        case BVOp::Const: {
            double v = bits_to_double(n.imm, n.width);
            out = {v, v, std::isnan(v)};
            break;
        }
        case BVOp::FpTrunc:
        case BVOp::FpExt: {
            auto a = eval_sound_fp_interval(ctx, n.a, var_boxes, cmp_env, gmemo, memo, depth + 1);
            if (a.finite_non_nan()) out = {pad_lo(a.lo), pad_hi(a.hi), false};
            break;
        }
        case BVOp::FNeg: {
            auto a = eval_sound_fp_interval(ctx, n.a, var_boxes, cmp_env, gmemo, memo, depth + 1);
            out = {-a.hi, -a.lo, a.may_be_nan};
            break;
        }
        case BVOp::FAbs: {
            auto a = eval_sound_fp_interval(ctx, n.a, var_boxes, cmp_env, gmemo, memo, depth + 1);
            double lo = (a.lo <= 0.0 && a.hi >= 0.0) ? 0.0 : std::min(std::abs(a.lo), std::abs(a.hi));
            out = {lo, std::max(std::abs(a.lo), std::abs(a.hi)), a.may_be_nan};
            break;
        }
        case BVOp::FAdd: {
            auto a = eval_sound_fp_interval(ctx, n.a, var_boxes, cmp_env, gmemo, memo, depth + 1);
            auto b = eval_sound_fp_interval(ctx, n.b, var_boxes, cmp_env, gmemo, memo, depth + 1);
            if (a.finite_non_nan() && b.finite_non_nan()) out = {pad_lo(a.lo + b.lo), pad_hi(a.hi + b.hi), false};
            break;
        }
        case BVOp::FSub: {
            auto a = eval_sound_fp_interval(ctx, n.a, var_boxes, cmp_env, gmemo, memo, depth + 1);
            auto b = eval_sound_fp_interval(ctx, n.b, var_boxes, cmp_env, gmemo, memo, depth + 1);
            if (a.finite_non_nan() && b.finite_non_nan()) out = {pad_lo(a.lo - b.hi), pad_hi(a.hi - b.lo), false};
            break;
        }
        case BVOp::FMul: {
            auto a = eval_sound_fp_interval(ctx, n.a, var_boxes, cmp_env, gmemo, memo, depth + 1);
            if (n.a == n.b && a.finite_non_nan()) {
                double lo = (a.lo <= 0.0 && a.hi >= 0.0) ? 0.0 : std::min(a.lo * a.lo, a.hi * a.hi);
                out = {std::max(0.0, pad_lo(lo)), pad_hi(std::max(a.lo * a.lo, a.hi * a.hi)), false};
            } else {
                auto b = eval_sound_fp_interval(ctx, n.b, var_boxes, cmp_env, gmemo, memo, depth + 1);
                if (a.finite_non_nan() && b.finite_non_nan()) {
                    double p1 = a.lo * b.lo, p2 = a.lo * b.hi, p3 = a.hi * b.lo, p4 = a.hi * b.hi;
                    out = {pad_lo(std::min({p1, p2, p3, p4})), pad_hi(std::max({p1, p2, p3, p4})), false};
                }
            }
            break;
        }
        case BVOp::FFma: {
            auto a = eval_sound_fp_interval(ctx, n.a, var_boxes, cmp_env, gmemo, memo, depth + 1);
            auto b = eval_sound_fp_interval(ctx, n.b, var_boxes, cmp_env, gmemo, memo, depth + 1);
            auto c = eval_sound_fp_interval(ctx, n.c, var_boxes, cmp_env, gmemo, memo, depth + 1);
            if (a.finite_non_nan() && b.finite_non_nan() && c.finite_non_nan()) {
                // The product is widened before the sum: when the sum cancels most of it,
                // the product's rounding is larger than one ulp of the sum.
                double p1 = a.lo * b.lo, p2 = a.lo * b.hi, p3 = a.hi * b.lo, p4 = a.hi * b.hi;
                out = {pad_lo(pad_lo(std::min({p1, p2, p3, p4})) + c.lo),
                       pad_hi(pad_hi(std::max({p1, p2, p3, p4})) + c.hi), false};
            }
            break;
        }
        case BVOp::FDiv: {
            auto a = eval_sound_fp_interval(ctx, n.a, var_boxes, cmp_env, gmemo, memo, depth + 1);
            auto b = eval_sound_fp_interval(ctx, n.b, var_boxes, cmp_env, gmemo, memo, depth + 1);
            if (a.finite_non_nan() && b.finite_non_nan() && (b.lo > 0.0 || b.hi < 0.0)) {
                double q1 = a.lo / b.lo, q2 = a.lo / b.hi, q3 = a.hi / b.lo, q4 = a.hi / b.hi;
                out = {pad_lo(std::min({q1, q2, q3, q4})), pad_hi(std::max({q1, q2, q3, q4})), false};
            }
            break;
        }
        case BVOp::FSqrt: {
            auto a = eval_sound_fp_interval(ctx, n.a, var_boxes, cmp_env, gmemo, memo, depth + 1);
            if (a.finite_non_nan() && a.lo >= 0.0) {
                out = {std::max(0.0, pad_lo(std::sqrt(a.lo))), pad_hi(std::sqrt(a.hi)), false};
            }
            break;
        }
        case BVOp::FMax: {
            auto a = eval_sound_fp_interval(ctx, n.a, var_boxes, cmp_env, gmemo, memo, depth + 1);
            auto b = eval_sound_fp_interval(ctx, n.b, var_boxes, cmp_env, gmemo, memo, depth + 1);
            if (a.finite_non_nan() && b.finite_non_nan()) out = {std::max(a.lo, b.lo), std::max(a.hi, b.hi), false};
            break;
        }
        case BVOp::FMin: {
            auto a = eval_sound_fp_interval(ctx, n.a, var_boxes, cmp_env, gmemo, memo, depth + 1);
            auto b = eval_sound_fp_interval(ctx, n.b, var_boxes, cmp_env, gmemo, memo, depth + 1);
            if (a.finite_non_nan() && b.finite_non_nan()) out = {std::min(a.lo, b.lo), std::min(a.hi, b.hi), false};
            break;
        }
        case BVOp::Ite: {
            int c = eval_guard_under_env(ctx, n.a, cmp_env, gmemo);
            if (c == 1) out = eval_sound_fp_interval(ctx, n.b, var_boxes, cmp_env, gmemo, memo, depth + 1);
            else if (c == 0) out = eval_sound_fp_interval(ctx, n.c, var_boxes, cmp_env, gmemo, memo, depth + 1);
            else out = join(eval_sound_fp_interval(ctx, n.b, var_boxes, cmp_env, gmemo, memo, depth + 1),
                            eval_sound_fp_interval(ctx, n.c, var_boxes, cmp_env, gmemo, memo, depth + 1));
            break;
        }
        default:
            break;
    }
    switch (n.op) {
        case BVOp::FpTrunc: case BVOp::FpExt: case BVOp::FAdd: case BVOp::FSub:
        case BVOp::FMul: case BVOp::FFma: case BVOp::FDiv: case BVOp::FSqrt:
            out = fit(out);
            break;
        default:
            break;
    }
    memo[id] = out;
    return out;
}

} // namespace

BVNodeId normalize_mem_nodes(BVContext& ctx, BVNodeId id,
                             std::unordered_map<BVNodeId, BVNodeId>& memo, int depth) {
    if (depth > 80) return id;
    if (auto it = memo.find(id); it != memo.end()) return it->second;
    BVNodeId unwrapped = unwrap_byte_concat(ctx, id);
    if (unwrapped != id) {
        BVNodeId res = normalize_mem_nodes(ctx, unwrapped, memo, depth + 1);
        memo[id] = res;
        return res;
    }
    const BVNode n = ctx.nodes()[id];
    BVNodeId res = id;
    switch (n.op) {
        case BVOp::Const: case BVOp::Var: case BVOp::ArrayVar: break;
        case BVOp::Not: case BVOp::Neg: case BVOp::FNeg: case BVOp::FAbs:
        case BVOp::FSqrt: case BVOp::FFloor: case BVOp::FCeil: case BVOp::FRound:
        case BVOp::FpTrunc: case BVOp::FpExt:
            res = ctx.make_unary(n.op, normalize_mem_nodes(ctx, n.a, memo, depth + 1), n.width);
            break;
        case BVOp::ZExt: res = ctx.make_zext(normalize_mem_nodes(ctx, n.a, memo, depth + 1), n.extra); break;
        case BVOp::SExt: res = ctx.make_sext(normalize_mem_nodes(ctx, n.a, memo, depth + 1), n.extra); break;
        case BVOp::Extract:
            res = ctx.make_extract(normalize_mem_nodes(ctx, n.a, memo, depth + 1),
                                   static_cast<uint32_t>(n.imm), n.extra);
            break;
        case BVOp::Ite: {
            BVNodeId ca = normalize_mem_nodes(ctx, n.a, memo, depth + 1);
            BVNodeId cb = normalize_mem_nodes(ctx, n.b, memo, depth + 1);
            BVNodeId cc = normalize_mem_nodes(ctx, n.c, memo, depth + 1);
            res = ctx.make_ite(ca, cb, cc);
            break;
        }
        case BVOp::FFma: {
            BVNodeId ca = normalize_mem_nodes(ctx, n.a, memo, depth + 1);
            BVNodeId cb = normalize_mem_nodes(ctx, n.b, memo, depth + 1);
            BVNodeId cc = normalize_mem_nodes(ctx, n.c, memo, depth + 1);
            res = ctx.make_ternary(n.op, ca, cb, cc, n.width);
            break;
        }
        case BVOp::Concat: {
            BVNodeId ca = normalize_mem_nodes(ctx, n.a, memo, depth + 1);
            BVNodeId cb = normalize_mem_nodes(ctx, n.b, memo, depth + 1);
            res = unwrap_byte_concat(ctx, ctx.make_concat(ca, cb));
            break;
        }
        case BVOp::And: case BVOp::Or: case BVOp::Xor:
        case BVOp::Add: case BVOp::Sub: case BVOp::Mul:
        case BVOp::Eq: case BVOp::Ne:
        case BVOp::Slt: case BVOp::Sle: case BVOp::Sgt: case BVOp::Sge:
        case BVOp::Ult: case BVOp::Ule: case BVOp::Ugt: case BVOp::Uge:
        case BVOp::FAdd: case BVOp::FSub: case BVOp::FMul: case BVOp::FDiv:
        case BVOp::FMin: case BVOp::FMax:
        case BVOp::FEq: case BVOp::FNe: case BVOp::FLt: case BVOp::FLe: case BVOp::FGt: case BVOp::FGe: {
            BVNodeId ca = normalize_mem_nodes(ctx, n.a, memo, depth + 1);
            BVNodeId cb = normalize_mem_nodes(ctx, n.b, memo, depth + 1);
            res = ctx.make_binary(n.op, ca, cb, n.width);
            break;
        }
        default: break;
    }
    memo[id] = res;
    return res;
}

bool prove_real_algebra_equal(const BVContext& ctx, BVNodeId lhs, BVNodeId rhs) {
    if (lhs == rhs) return true;
    std::unordered_set<BVNodeId> visited;
    std::vector<BVNodeId> cmps;
    collect_fp_cmps(ctx, lhs, visited, cmps);
    collect_fp_cmps(ctx, rhs, visited, cmps);
    if (cmps.size() > kMaxCaseSplitCmps) return false;  // not proven here; the SMT check decides
    const size_t n_cases = size_t{1} << cmps.size();
    for (size_t mask = 0; mask < n_cases; ++mask) {
        std::unordered_map<BVNodeId, bool> cmp_env;
        for (size_t i = 0; i < cmps.size(); ++i) cmp_env[cmps[i]] = ((mask >> i) & 1ULL) != 0;
        std::unordered_map<BVNodeId, int> gmemo;
        std::unordered_map<BVNodeId, PolyExpr> memo;
        PolyExpr pl = extract_real_poly_under(ctx, lhs, cmp_env, gmemo, memo);
        PolyExpr pr = extract_real_poly_under(ctx, rhs, cmp_env, gmemo, memo);
        if (!pl.valid || !pr.valid) return false;
        PolyExpr diff = poly_add(pl, pr, -1.0);
        if (!diff.valid || !diff.terms.empty()) return false;
    }
    return true;
}

bool prove_all_grads_interval_non_nan(const BVContext& ctx,
                                      const std::vector<BVNodeId>& grad_nodes,
                                      const std::vector<BVNodeId>& x_vars,
                                      BVNodeId u_var,
                                      const AdVerifyOptions& opts) {
    std::unordered_map<BVNodeId, SoundInterval> var_boxes;
    SoundInterval box{opts.input_lo, opts.input_hi, false};
    for (BVNodeId xv : x_vars) var_boxes[xv] = box;
    if (u_var != 0) var_boxes[u_var] = box;

    std::unordered_set<BVNodeId> visited;
    std::vector<BVNodeId> cmps;
    for (BVNodeId gn : grad_nodes) collect_fp_cmps(ctx, gn, visited, cmps);

    if (cmps.size() > kMaxCaseSplitCmps) return false;  // not proven here; the SMT check decides
    const size_t n_cases = size_t{1} << cmps.size();
    for (size_t mask = 0; mask < n_cases; ++mask) {
        std::unordered_map<BVNodeId, bool> cmp_env;
        for (size_t i = 0; i < cmps.size(); ++i) cmp_env[cmps[i]] = ((mask >> i) & 1ULL) != 0;
        std::unordered_map<BVNodeId, int> gmemo;
        std::unordered_map<BVNodeId, SoundInterval> memo;
        for (BVNodeId gn : grad_nodes) {
            SoundInterval iv = eval_sound_fp_interval(ctx, gn, var_boxes, cmp_env, gmemo, memo);
            if (!iv.finite_non_nan()) return false;
        }
    }
    return true;
}

} // namespace brass::verify::ad_verify_detail
