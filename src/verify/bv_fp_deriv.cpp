#include <brass/verify/bv_fp_deriv.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace brass::verify {
namespace {

constexpr size_t kMaxAdVars = 8;
constexpr size_t kMaxPolyDeg = 6;

double bits_to_double(uint64_t bits, uint32_t w) noexcept {
    if (w == 32) {
        uint32_t b32 = static_cast<uint32_t>(bits);
        float f = 0.0f;
        std::memcpy(&f, &b32, sizeof(f));
        return static_cast<double>(f);
    }
    double d = 0.0;
    std::memcpy(&d, &bits, sizeof(d));
    return d;
}

double rdown(double x, uint32_t w) noexcept {
    if (std::isnan(x)) return -INFINITY;
    if (w == 32) {
        float f = static_cast<float>(x);
        if (f == -std::numeric_limits<float>::infinity()) return -INFINITY;
        return static_cast<double>(std::nextafterf(f, -std::numeric_limits<float>::infinity()));
    }
    if (x == -INFINITY) return -INFINITY;
    return std::nextafter(x, -INFINITY);
}

double rup(double x, uint32_t w) noexcept {
    if (std::isnan(x)) return +INFINITY;
    if (w == 32) {
        float f = static_cast<float>(x);
        if (f == std::numeric_limits<float>::infinity()) return +INFINITY;
        return static_cast<double>(std::nextafterf(f, std::numeric_limits<float>::infinity()));
    }
    if (x == +INFINITY) return +INFINITY;
    return std::nextafter(x, +INFINITY);
}

// Conservative positive machine ULP bound at magnitude |x|: at most 2 * (nextafter(|x|, inf) - |x|)
double ulp_bound(double mag, uint32_t w) noexcept {
    if (!std::isfinite(mag)) return +INFINITY;
    double a = std::fabs(mag);
    if (w == 32) {
        float fa = static_cast<float>(a);
        float nxt = std::nextafterf(fa, std::numeric_limits<float>::infinity());
        double u = static_cast<double>(nxt) - static_cast<double>(fa);
        return std::isfinite(u) ? u : +INFINITY;
    }
    double nxt = std::nextafter(a, +INFINITY);
    double u = nxt - a;
    return std::isfinite(u) ? u : +INFINITY;
}

struct Iv {
    double lo = -INFINITY;
    double hi = +INFINITY;
    bool finite() const noexcept { return std::isfinite(lo) && std::isfinite(hi) && lo <= hi; }
    double max_abs() const noexcept { return std::max(std::fabs(lo), std::fabs(hi)); }
    double min_abs() const noexcept {
        if (lo <= 0.0 && hi >= 0.0) return 0.0;
        return std::min(std::fabs(lo), std::fabs(hi));
    }
};

Iv iv_add(Iv a, Iv b, uint32_t w) noexcept {
    if (!a.finite() || !b.finite()) return {-INFINITY, +INFINITY};
    return {rdown(a.lo + b.lo, w), rup(a.hi + b.hi, w)};
}

Iv iv_sub(Iv a, Iv b, uint32_t w) noexcept {
    return iv_add(a, {-b.hi, -b.lo}, w);
}

Iv iv_mul(Iv a, Iv b, uint32_t w) noexcept {
    if (!a.finite() || !b.finite()) return {-INFINITY, +INFINITY};
    double p[4] = {a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi};
    for (double v : p) {
        if (!std::isfinite(v)) return {-INFINITY, +INFINITY};
    }
    return {rdown(std::min({p[0], p[1], p[2], p[3]}), w),
            rup(std::max({p[0], p[1], p[2], p[3]}), w)};
}

Iv iv_div(Iv a, Iv b, uint32_t w) noexcept {
    if (!a.finite() || !b.finite() || (b.lo <= 0.0 && b.hi >= 0.0)) return {-INFINITY, +INFINITY};
    double q[4] = {a.lo / b.lo, a.lo / b.hi, a.hi / b.lo, a.hi / b.hi};
    for (double v : q) {
        if (!std::isfinite(v)) return {-INFINITY, +INFINITY};
    }
    return {rdown(std::min({q[0], q[1], q[2], q[3]}), w),
            rup(std::max({q[0], q[1], q[2], q[3]}), w)};
}

Iv iv_sqrt(Iv a, uint32_t w) noexcept {
    if (!a.finite() || a.lo < 0.0) return {-INFINITY, +INFINITY};
    return {a.lo == 0.0 ? 0.0 : rdown(std::sqrt(a.lo), w), rup(std::sqrt(a.hi), w)};
}

struct Poly1D {
    bool valid = false;
    int deg = 0;
    double c[kMaxPolyDeg + 1]{}; // real/exact representation when small integers or finite doubles
    bool all_exact_small = true;
};

Poly1D poly_add(const Poly1D& a, const Poly1D& b, double sign) noexcept {
    Poly1D r;
    if (!a.valid || !b.valid) return r;
    r.valid = true;
    r.deg = std::max(a.deg, b.deg);
    r.all_exact_small = a.all_exact_small && b.all_exact_small;
    for (int i = 0; i <= r.deg; ++i) {
        double v = a.c[i] + sign * b.c[i];
        if (!std::isfinite(v)) return Poly1D{};
        if (std::fabs(v) > 1e12 || std::floor(v) != v) r.all_exact_small = false;
        r.c[i] = v;
    }
    while (r.deg > 0 && r.c[r.deg] == 0.0) --r.deg;
    return r;
}

Poly1D poly_mul(const Poly1D& a, const Poly1D& b) noexcept {
    Poly1D r;
    if (!a.valid || !b.valid || a.deg + b.deg > static_cast<int>(kMaxPolyDeg)) return r;
    r.valid = true;
    r.deg = a.deg + b.deg;
    r.all_exact_small = a.all_exact_small && b.all_exact_small;
    for (int i = 0; i <= a.deg; ++i) {
        for (int j = 0; j <= b.deg; ++j) {
            r.c[i + j] += a.c[i] * b.c[j];
        }
    }
    for (int i = 0; i <= r.deg; ++i) {
        if (!std::isfinite(r.c[i])) return Poly1D{};
        if (std::fabs(r.c[i]) > 1e12 || std::floor(r.c[i]) != r.c[i]) r.all_exact_small = false;
    }
    while (r.deg > 0 && r.c[r.deg] == 0.0) --r.deg;
    return r;
}

Iv eval_poly_horner_iv(const Poly1D& p, Iv x, uint32_t w) noexcept {
    if (!p.valid || !x.finite()) return {-INFINITY, +INFINITY};
    Iv acc{p.c[p.deg], p.c[p.deg]};
    for (int i = p.deg - 1; i >= 0; --i) {
        acc = iv_add(iv_mul(acc, x, w), Iv{p.c[i], p.c[i]}, w);
    }
    return acc;
}

// Check if derivative poly dp(x) has proven constant sign on x = [lo, hi] (with factored (1-x) check)
int check_deriv_sign(const Poly1D& p, Iv x, uint32_t w) noexcept {
    if (!p.valid || p.deg == 0) return p.valid ? 1 : 0;
    Poly1D dp;
    dp.valid = true;
    dp.deg = p.deg - 1;
    dp.all_exact_small = p.all_exact_small;
    for (int i = 1; i <= p.deg; ++i) dp.c[i - 1] = i * p.c[i];
    while (dp.deg > 0 && dp.c[dp.deg] == 0.0) --dp.deg;

    // 1. Direct Horner interval evaluation
    Iv d_iv = eval_poly_horner_iv(dp, x, w);
    if (d_iv.finite()) {
        if (d_iv.lo >= 0.0) return 1;
        if (d_iv.hi <= 0.0) return -1;
    }

    // 2. Factored Bernstein/root-factor check on [0, 1] or subintervals:
    // Factor out (1 - x) when dp(1) == 0 (catches smoothstep 6x(1-x) and smootherstep 30x^2(1-x)^2!)
    if (dp.all_exact_small && dp.deg >= 1 && x.lo >= 0.0 && x.hi <= 1.0) {
        double sum1 = 0.0;
        for (int i = 0; i <= dp.deg; ++i) sum1 += dp.c[i];
        if (sum1 == 0.0) {
            // Divide dp(x) by (1 - x): quotient q(x), dp(x) = (1 - x) * q(x)
            Poly1D q;
            q.valid = true;
            q.deg = dp.deg - 1;
            double rem = 0.0;
            // Synthetic division by (x - 1), then negate because (1 - x) = -(x - 1)
            std::vector<double> tmp(dp.deg + 1, 0.0);
            tmp[dp.deg] = dp.c[dp.deg];
            for (int i = dp.deg - 1; i >= 0; --i) tmp[i] = dp.c[i] + tmp[i + 1];
            rem = tmp[0];
            if (rem == 0.0) {
                for (int i = 0; i <= q.deg; ++i) q.c[i] = -tmp[i + 1];
                // Strip leading zero powers x^k (nonnegative on [0, 1]) and second factor of (1 - x)
                int lead0 = 0;
                while (lead0 < q.deg && q.c[lead0] == 0.0) ++lead0;
                Poly1D q2;
                q2.valid = true;
                q2.deg = q.deg - lead0;
                for (int i = 0; i <= q2.deg; ++i) q2.c[i] = q.c[i + lead0];
                double q2_at1 = 0.0;
                for (int i = 0; i <= q2.deg; ++i) q2_at1 += q2.c[i];
                if (q2.deg >= 1 && q2_at1 == 0.0) {
                    std::vector<double> t2(q2.deg + 1, 0.0);
                    t2[q2.deg] = q2.c[q2.deg];
                    for (int i = q2.deg - 1; i >= 0; --i) t2[i] = q2.c[i] + t2[i + 1];
                    if (t2[0] == 0.0) {
                        Poly1D q3;
                        q3.valid = true;
                        q3.deg = q2.deg - 1;
                        for (int i = 0; i <= q3.deg; ++i) q3.c[i] = -t2[i + 1];
                        Iv q3_iv = eval_poly_horner_iv(q3, x, w);
                        if (q3_iv.finite()) {
                            if (q3_iv.lo >= 0.0) return 1;
                            if (q3_iv.hi <= 0.0) return -1;
                        }
                    }
                }
                Iv q2_iv = eval_poly_horner_iv(q2, x, w);
                if (q2_iv.finite()) {
                    if (q2_iv.lo >= 0.0) return 1;
                    if (q2_iv.hi <= 0.0) return -1;
                }
            }
        }
    }
    return 0;
}

} // namespace

bool tighten_fp_box_mvf(
    const BVContext& ctx,
    const std::vector<BVNodeId>& order,
    const std::vector<uint32_t>& float_vars,
    const std::vector<FpDerivInterval>& var_ivs,
    std::vector<FpDerivInterval>& node_ivs,
    std::vector<uint8_t>* bdom_can_true,
    std::vector<uint8_t>* bdom_can_false
) {
    const size_t k = float_vars.size();
    if (k == 0 || k > kMaxAdVars) return true;
    const auto& nodes = ctx.nodes();
    const size_t n_nodes = nodes.size();

    for (size_t i = 0; i < k; ++i) {
        if (!std::isfinite(var_ivs[i].lo) || !std::isfinite(var_ivs[i].hi) ||
            var_ivs[i].lo > var_ivs[i].hi || var_ivs[i].may_be_nan) {
            return true; // only refine finite non-NaN boxes
        }
    }

    std::vector<int> var_to_idx(ctx.vars().size(), -1);
    for (size_t i = 0; i < k; ++i) var_to_idx[float_vars[i]] = static_cast<int>(i);

    std::vector<Iv> rval(n_nodes);    // real value over box (with rounding-free ideal ops expanded below)
    std::vector<Iv> cval(n_nodes);    // real value at box midpoint c
    std::vector<double> err(n_nodes, +INFINITY); // max |fp(x) - real(x)| on box
    std::vector<std::vector<Iv>> grad(n_nodes, std::vector<Iv>(k, {0.0, 0.0}));
    std::vector<Poly1D> poly(n_nodes);
    std::vector<bool> valid_node(n_nodes, false);

    std::vector<double> center(k);
    std::vector<Iv> delta(k);
    for (size_t i = 0; i < k; ++i) {
        double c = 0.5 * (var_ivs[i].lo + var_ivs[i].hi);
        center[i] = c;
        delta[i] = {rdown(var_ivs[i].lo - c, 64), rup(var_ivs[i].hi - c, 64)};
    }

    for (BVNodeId u : order) {
        if (u >= n_nodes) continue;
        const BVNode& n = nodes[u];
        uint32_t w = n.width;
        if (w != 32 && w != 64) w = 64;

        switch (n.op) {
            case BVOp::Const: {
                if (node_ivs[u].may_be_nan || !std::isfinite(node_ivs[u].lo) || !std::isfinite(node_ivs[u].hi)) {
                    break;
                }
                double dv = bits_to_double(n.imm, w);
                if (!std::isfinite(dv)) break;
                rval[u] = {dv, dv};
                cval[u] = {dv, dv};
                err[u] = 0.0;
                valid_node[u] = true;
                if (k == 1) {
                    poly[u].valid = true;
                    poly[u].deg = 0;
                    poly[u].c[0] = dv;
                    poly[u].all_exact_small = (std::fabs(dv) <= 1e6 && std::floor(dv) == dv);
                }
                break;
            }
            case BVOp::Var: {
                uint32_t vi = static_cast<uint32_t>(n.imm);
                int idx = (vi < var_to_idx.size()) ? var_to_idx[vi] : -1;
                if (idx < 0) break;
                rval[u] = {var_ivs[idx].lo, var_ivs[idx].hi};
                cval[u] = {center[idx], center[idx]};
                err[u] = 0.0;
                grad[u][idx] = {1.0, 1.0};
                valid_node[u] = true;
                if (k == 1) {
                    poly[u].valid = true;
                    poly[u].deg = 1;
                    poly[u].c[0] = 0.0;
                    poly[u].c[1] = 1.0;
                    poly[u].all_exact_small = true;
                }
                break;
            }
            case BVOp::FNeg: {
                if (!valid_node[n.a]) break;
                rval[u] = {-rval[n.a].hi, -rval[n.a].lo};
                cval[u] = {-cval[n.a].hi, -cval[n.a].lo};
                err[u] = err[n.a];
                for (size_t i = 0; i < k; ++i) grad[u][i] = {-grad[n.a][i].hi, -grad[n.a][i].lo};
                valid_node[u] = rval[u].finite();
                if (k == 1 && poly[n.a].valid) {
                    Poly1D z; z.valid = true;
                    poly[u] = poly_add(z, poly[n.a], -1.0);
                }
                break;
            }
            case BVOp::FAdd:
            case BVOp::FSub: {
                if (!valid_node[n.a] || !valid_node[n.b]) break;
                bool sub = (n.op == BVOp::FSub);
                rval[u] = sub ? iv_sub(rval[n.a], rval[n.b], 64) : iv_add(rval[n.a], rval[n.b], 64);
                cval[u] = sub ? iv_sub(cval[n.a], cval[n.b], 64) : iv_add(cval[n.a], cval[n.b], 64);
                if (!rval[u].finite() || !cval[u].finite()) break;
                for (size_t i = 0; i < k; ++i) {
                    grad[u][i] = sub ? iv_sub(grad[n.a][i], grad[n.b][i], 64)
                                     : iv_add(grad[n.a][i], grad[n.b][i], 64);
                }
                double fp_mag = rup(rval[u].max_abs() + err[n.a] + err[n.b], w);
                double u_bnd = ulp_bound(fp_mag, w) + (w == 32 ? 1e-37 : 1e-307);
                err[u] = std::nextafter(err[n.a] + err[n.b] + u_bnd, +INFINITY);
                valid_node[u] = std::isfinite(err[u]);
                if (k == 1) poly[u] = poly_add(poly[n.a], poly[n.b], sub ? -1.0 : 1.0);
                break;
            }
            case BVOp::FMul: {
                if (!valid_node[n.a] || !valid_node[n.b]) break;
                rval[u] = iv_mul(rval[n.a], rval[n.b], 64);
                cval[u] = iv_mul(cval[n.a], cval[n.b], 64);
                if (!rval[u].finite() || !cval[u].finite()) break;
                for (size_t i = 0; i < k; ++i) {
                    grad[u][i] = iv_add(iv_mul(grad[n.a][i], rval[n.b], 64),
                                        iv_mul(rval[n.a], grad[n.b][i], 64), 64);
                }
                double ma = rval[n.a].max_abs(), mb = rval[n.b].max_abs();
                double fp_mag = rup((ma + err[n.a]) * (mb + err[n.b]), w);
                double u_bnd = ulp_bound(fp_mag, w) + (w == 32 ? 1e-37 : 1e-307);
                double e_mul = err[n.a] * mb + err[n.b] * ma + err[n.a] * err[n.b] + u_bnd;
                err[u] = std::nextafter(e_mul, +INFINITY);
                valid_node[u] = std::isfinite(err[u]);
                if (k == 1) poly[u] = poly_mul(poly[n.a], poly[n.b]);
                break;
            }
            case BVOp::FDiv: {
                if (!valid_node[n.a] || !valid_node[n.b]) break;
                if (rval[n.b].lo <= 0.0 && rval[n.b].hi >= 0.0) break;
                double b_min_fp = rval[n.b].min_abs() - err[n.b];
                if (b_min_fp <= 0.0) break;
                rval[u] = iv_div(rval[n.a], rval[n.b], 64);
                cval[u] = iv_div(cval[n.a], cval[n.b], 64);
                if (!rval[u].finite() || !cval[u].finite()) break;
                Iv b2 = iv_mul(rval[n.b], rval[n.b], 64);
                for (size_t i = 0; i < k; ++i) {
                    Iv num = iv_sub(iv_mul(grad[n.a][i], rval[n.b], 64),
                                    iv_mul(rval[n.a], grad[n.b][i], 64), 64);
                    grad[u][i] = iv_div(num, b2, 64);
                }
                double num_err = err[n.a] * rval[n.b].max_abs() + err[n.b] * rval[n.a].max_abs();
                double prop_err = num_err / (rval[n.b].min_abs() * b_min_fp);
                double fp_mag = rup(rval[u].max_abs() + prop_err, w);
                double u_bnd = ulp_bound(fp_mag, w) + (w == 32 ? 1e-37 : 1e-307);
                err[u] = std::nextafter(prop_err + u_bnd, +INFINITY);
                valid_node[u] = std::isfinite(err[u]);
                break;
            }
            case BVOp::FSqrt: {
                if (!valid_node[n.a] || rval[n.a].lo <= 0.0) break;
                rval[u] = iv_sqrt(rval[n.a], 64);
                cval[u] = iv_sqrt(cval[n.a], 64);
                if (!rval[u].finite() || !cval[u].finite()) break;
                Iv denom = iv_mul({2.0, 2.0}, rval[u], 64);
                for (size_t i = 0; i < k; ++i) {
                    grad[u][i] = iv_div(grad[n.a][i], denom, 64);
                }
                double a_min_fp = rval[n.a].lo - err[n.a];
                if (a_min_fp <= 0.0) break;
                double prop_err = err[n.a] / (2.0 * std::sqrt(a_min_fp));
                double fp_mag = rup(rval[u].max_abs() + prop_err, w);
                err[u] = std::nextafter(prop_err + ulp_bound(fp_mag, w) + (w == 32 ? 1e-37 : 1e-307), +INFINITY);
                valid_node[u] = std::isfinite(err[u]);
                break;
            }
            case BVOp::FLt:
            case BVOp::FLe:
            case BVOp::FGt:
            case BVOp::FGe: {
                if (!bdom_can_true || !bdom_can_false) break;
                if (!valid_node[n.a] || !valid_node[n.b]) break;
                Iv diff = iv_sub(cval[n.a], cval[n.b], 64);
                bool d_ok = diff.finite();
                for (size_t i = 0; i < k && d_ok; ++i) {
                    Iv dg = iv_sub(grad[n.a][i], grad[n.b][i], 64);
                    if (!dg.finite()) { d_ok = false; break; }
                    diff = iv_add(diff, iv_mul(dg, delta[i], 64), 64);
                    if (!diff.finite()) d_ok = false;
                }
                if (!d_ok) break;
                double tot_err = rup(err[n.a] + err[n.b], 64);
                if (!std::isfinite(tot_err)) break;
                if (n.op == BVOp::FLt) {
                    if (diff.lo >= tot_err) (*bdom_can_true)[u] = 0;
                    if (diff.hi < -tot_err) (*bdom_can_false)[u] = 0;
                } else if (n.op == BVOp::FLe) {
                    if (diff.lo > tot_err) (*bdom_can_true)[u] = 0;
                    if (diff.hi <= -tot_err) (*bdom_can_false)[u] = 0;
                } else if (n.op == BVOp::FGt) {
                    if (diff.hi <= -tot_err) (*bdom_can_true)[u] = 0;
                    if (diff.lo > tot_err) (*bdom_can_false)[u] = 0;
                } else if (n.op == BVOp::FGe) {
                    if (diff.hi < -tot_err) (*bdom_can_true)[u] = 0;
                    if (diff.lo >= tot_err) (*bdom_can_false)[u] = 0;
                }
                if (!(*bdom_can_true)[u] && !(*bdom_can_false)[u]) return false;
                break;
            }
            default:
                break;
        }

        if (!valid_node[u]) continue;

        // 1. Tighten real enclosure `rval[u]` using Mean-Value Form around box center
        Iv mvf = cval[u];
        bool grad_ok = true;
        for (size_t i = 0; i < k; ++i) {
            if (!grad[u][i].finite()) { grad_ok = false; break; }
            mvf = iv_add(mvf, iv_mul(grad[u][i], delta[i], 64), 64);
        }
        if (grad_ok && mvf.finite()) {
            rval[u].lo = std::max(rval[u].lo, mvf.lo);
            rval[u].hi = std::min(rval[u].hi, mvf.hi);
        }

        // 2. For 1D exact-coeff polynomial nodes with monotonic derivative sign, compute exact endpoint enclosure!
        if (k == 1 && poly[u].valid && poly[u].all_exact_small) {
            Iv x_iv{var_ivs[0].lo, var_ivs[0].hi};
            int sgn = check_deriv_sign(poly[u], x_iv, 64);
            if (sgn != 0) {
                Iv fa = eval_poly_horner_iv(poly[u], {var_ivs[0].lo, var_ivs[0].lo}, 64);
                Iv fb = eval_poly_horner_iv(poly[u], {var_ivs[0].hi, var_ivs[0].hi}, 64);
                if (fa.finite() && fb.finite()) {
                    double mn = (sgn > 0) ? fa.lo : fb.lo;
                    double mx = (sgn > 0) ? fb.hi : fa.hi;
                    rval[u].lo = std::max(rval[u].lo, mn);
                    rval[u].hi = std::min(rval[u].hi, mx);
                }
            }
        }

        if (rval[u].lo > rval[u].hi) return false;

        // Intersect sound IEEE-754 enclosure [rval.lo - err, rval.hi + err] into `node_ivs[u]`
        double fp_lo = rdown(rval[u].lo - err[u], w);
        double fp_hi = rup(rval[u].hi + err[u], w);
        node_ivs[u].lo = std::max(node_ivs[u].lo, fp_lo);
        node_ivs[u].hi = std::min(node_ivs[u].hi, fp_hi);
        node_ivs[u].may_be_nan = false; // all subterms finite & non-div0
        if (node_ivs[u].lo > node_ivs[u].hi) return false;
    }

    return true;
}

} // namespace brass::verify
