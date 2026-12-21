#include "bv_icp_float_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace brass::verify::icp_detail {

namespace {

double round_down(double x, uint32_t w) noexcept {
    if (std::isnan(x)) return -INFINITY;
    if (w == 32) {
        float f = static_cast<float>(x);
        if (f == -std::numeric_limits<float>::infinity()) return -INFINITY;
        return static_cast<double>(std::nextafterf(f, -std::numeric_limits<float>::infinity()));
    }
    if (x == -INFINITY) return -INFINITY;
    return std::nextafter(x, -INFINITY);
}

double round_up(double x, uint32_t w) noexcept {
    if (std::isnan(x)) return +INFINITY;
    if (w == 32) {
        float f = static_cast<float>(x);
        if (f == std::numeric_limits<float>::infinity()) return +INFINITY;
        return static_cast<double>(std::nextafterf(f, std::numeric_limits<float>::infinity()));
    }
    if (x == +INFINITY) return +INFINITY;
    return std::nextafter(x, +INFINITY);
}

FInterval iv_intersect(const FInterval& a, const FInterval& b) noexcept {
    FInterval r;
    r.lo = std::max(a.lo, b.lo);
    r.hi = std::min(a.hi, b.hi);
    r.may_be_nan = a.may_be_nan && b.may_be_nan;
    return r;
}

// An f32 sum or product of f32 values is exact in double: when the double is
// also an f32, the f32 operation returns it unrounded.
double round_down_exact(double x, uint32_t w) noexcept {
    if (w == 32 && std::isfinite(x) && static_cast<double>(static_cast<float>(x)) == x) return x;
    return round_down(x, w);
}
double round_up_exact(double x, uint32_t w) noexcept {
    if (w == 32 && std::isfinite(x) && static_cast<double>(static_cast<float>(x)) == x) return x;
    return round_up(x, w);
}

FInterval iv_add(const FInterval& a, const FInterval& b, uint32_t w) noexcept {
    if (a.empty() || b.empty()) return iv_empty();
    bool nan = a.may_be_nan || b.may_be_nan;
    if (a.real_empty() || b.real_empty()) return {1.0, -1.0, nan};
    if ((a.lo == -INFINITY && b.hi == +INFINITY) || (a.hi == +INFINITY && b.lo == -INFINITY)) {
        return iv_all();
    }
    double lo = (a.lo == -INFINITY || b.lo == -INFINITY) ? -INFINITY : round_down_exact(a.lo + b.lo, w);
    double hi = (a.hi == +INFINITY || b.hi == +INFINITY) ? +INFINITY : round_up_exact(a.hi + b.hi, w);
    if (std::isnan(lo) || std::isnan(hi)) return iv_all();
    return {lo, hi, nan};
}

FInterval iv_sub(const FInterval& a, const FInterval& b, uint32_t w) noexcept {
    FInterval nb{-b.hi, -b.lo, b.may_be_nan};
    return iv_add(a, nb, w);
}

FInterval iv_mul(const FInterval& a, const FInterval& b, uint32_t w) noexcept {
    if (a.empty() || b.empty()) return iv_empty();
    bool nan = a.may_be_nan || b.may_be_nan;
    if (a.real_empty() || b.real_empty()) return {1.0, -1.0, nan};
    if ((std::isinf(a.lo) || std::isinf(a.hi)) && (b.lo <= 0.0 && b.hi >= 0.0)) return iv_all();
    if ((std::isinf(b.lo) || std::isinf(b.hi)) && (a.lo <= 0.0 && a.hi >= 0.0)) return iv_all();
    double p[4] = {a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi};
    for (double v : p) {
        if (std::isnan(v)) return iv_all();
    }
    double mn = std::min({p[0], p[1], p[2], p[3]});
    double mx = std::max({p[0], p[1], p[2], p[3]});
    return {round_down_exact(mn, w), round_up_exact(mx, w), nan};
}

// x * x: never negative.
FInterval iv_square(const FInterval& a, uint32_t w) noexcept {
    if (a.empty()) return iv_empty();
    if (a.real_empty()) return {1.0, -1.0, a.may_be_nan};
    const double lo2 = a.lo * a.lo, hi2 = a.hi * a.hi;
    const double mx = std::max(lo2, hi2);
    const double mn = (a.lo <= 0.0 && a.hi >= 0.0) ? 0.0 : std::min(lo2, hi2);
    return {mn == 0.0 ? 0.0 : round_down_exact(mn, w), round_up_exact(mx, w), a.may_be_nan};
}

FInterval iv_div(const FInterval& a, const FInterval& b, uint32_t w) noexcept {
    if (a.empty() || b.empty()) return iv_empty();
    bool nan = a.may_be_nan || b.may_be_nan;
    if (a.real_empty() || b.real_empty()) return {1.0, -1.0, nan};
    if (b.lo <= 0.0 && b.hi >= 0.0) {
        return {-INFINITY, +INFINITY, nan || (a.lo <= 0.0 && a.hi >= 0.0)};
    }
    if ((std::isinf(a.lo) || std::isinf(a.hi)) && (std::isinf(b.lo) || std::isinf(b.hi))) {
        return iv_all();
    }
    double q[4] = {a.lo / b.lo, a.lo / b.hi, a.hi / b.lo, a.hi / b.hi};
    for (double v : q) {
        if (std::isnan(v)) return iv_all();
    }
    double mn = std::min({q[0], q[1], q[2], q[3]});
    double mx = std::max({q[0], q[1], q[2], q[3]});
    return {round_down(mn, w), round_up(mx, w), nan};
}

FInterval iv_sqrt(const FInterval& a, uint32_t w) noexcept {
    if (a.empty()) return iv_empty();
    bool nan = a.may_be_nan || (a.lo < 0.0);
    if (a.real_empty() || a.hi < 0.0) return {1.0, -1.0, nan};
    double slo = (a.lo <= 0.0) ? 0.0 : round_down(std::sqrt(a.lo), w);
    double shi = (a.hi == +INFINITY) ? +INFINITY : round_up(std::sqrt(a.hi), w);
    return {slo, shi, nan};
}

FInterval iv_abs(const FInterval& a) noexcept {
    if (a.empty()) return iv_empty();
    if (a.real_empty()) return {1.0, -1.0, a.may_be_nan};
    if (a.lo >= 0.0) return a;
    if (a.hi <= 0.0) return {-a.hi, -a.lo, a.may_be_nan};
    return {0.0, std::max(-a.lo, a.hi), a.may_be_nan};
}

bool is_float_op(BVOp op) noexcept {
    switch (op) {
        case BVOp::FAdd: case BVOp::FSub: case BVOp::FMul: case BVOp::FDiv: case BVOp::FSqrt:
        case BVOp::FAbs: case BVOp::FNeg: case BVOp::FFloor: case BVOp::FCeil: case BVOp::FRound:
        case BVOp::FMin: case BVOp::FMax: case BVOp::SiToFp: case BVOp::FpExt: case BVOp::FpTrunc:
        case BVOp::FFma: case BVOp::FTrunc: case BVOp::FNearbyInt:
            return true;
        default:
            return false;
    }
}

bool is_const_zero(const BVNode& n) noexcept { return n.op == BVOp::Const && n.imm == 0; }

// A 0/1 integer the comparison `node == 0` / `node != 0` reads, or UINT32_MAX.
BVNodeId zero_test_operand(const BVContext& ctx, const IntFacts& ints, const BVNode& n) {
    if (n.op != BVOp::Eq && n.op != BVOp::Ne) return UINT32_MAX;
    const auto& nodes = ctx.nodes();
    if (is_const_zero(nodes[n.b]) && ints.boolish[n.a]) return n.a;
    if (is_const_zero(nodes[n.a]) && ints.boolish[n.b]) return n.b;
    return UINT32_MAX;
}

// The floats a node's bits can spell, for a node made by integer operations
// (a hash's mantissa or'd under an exponent, a bitcast load): its unsigned
// range, when the sign is known and the range stays below the infinities,
// read as a float range. Positive floats order like their bits.
FInterval bit_pattern_interval(const BVContext& ctx, BVNodeId id, const IRange& ir, uint32_t w) {
    const BVInterval& civ = ctx.interval(id);
    uint64_t umin = civ.umin | civ.known_ones;
    uint64_t umax = civ.umax & ~civ.known_zeros & width_mask(w);
    if (ir.lo >= 0) {
        umin = std::max<uint64_t>(umin, static_cast<uint64_t>(ir.lo));
        umax = std::min<uint64_t>(umax, static_cast<uint64_t>(ir.hi));
    }
    const uint64_t sign = w == 32 ? 0x80000000ULL : 0x8000000000000000ULL;
    const uint64_t inf = w == 32 ? 0x7F800000ULL : 0x7FF0000000000000ULL;
    if (umin > umax) return iv_all();
    if (umax < inf) return {bits_to_double(umin, w), bits_to_double(umax, w), false};
    if (umin >= sign && (umax & ~sign) < inf && (umin & ~sign) <= (umax & ~sign)) {
        return {-bits_to_double(umax & ~sign, w), -bits_to_double(umin & ~sign, w), false};
    }
    return iv_all();
}

// Forward-evaluate the cone into `fiv` and `bdom`.
void forward_eval(
    const BVContext& ctx,
    const std::vector<BVNodeId>& order,
    const IntFacts& ints,
    std::vector<FInterval>& fiv,
    std::vector<BoolDom>& bdom
) {
    const auto& nodes = ctx.nodes();
    for (BVNodeId id : order) {
        const BVNode& n = nodes[id];
        const uint32_t w = n.width;
        const FInterval prev = fiv[id];
        const BoolDom prevb = bdom[id];
        // A 0/1 integer: which it can be, from what it is made of.
        if (w > 1 && ints.boolish[id]) {
            BoolDom d = bdom[id];
            switch (n.op) {
                case BVOp::Const: d = {n.imm == 1, n.imm == 0}; break;
                case BVOp::ZExt: d = bdom[n.a]; break;
                case BVOp::And:
                    d = {bdom[n.a].can_true && bdom[n.b].can_true, bdom[n.a].can_false || bdom[n.b].can_false};
                    break;
                case BVOp::Or:
                    d = {bdom[n.a].can_true || bdom[n.b].can_true, bdom[n.a].can_false && bdom[n.b].can_false};
                    break;
                case BVOp::Xor:
                    d = {(bdom[n.a].can_true && bdom[n.b].can_false) || (bdom[n.a].can_false && bdom[n.b].can_true),
                         (bdom[n.a].can_true && bdom[n.b].can_true) || (bdom[n.a].can_false && bdom[n.b].can_false)};
                    break;
                case BVOp::Ite: {
                    const BoolDom& c = bdom[n.a];
                    d = {(c.can_true && bdom[n.b].can_true) || (c.can_false && bdom[n.c].can_true),
                         (c.can_true && bdom[n.b].can_false) || (c.can_false && bdom[n.c].can_false)};
                    break;
                }
                default: break;
            }
            bdom[id] = {bdom[id].can_true && d.can_true, bdom[id].can_false && d.can_false};
        }
        if (w == 1) {
            const BVNodeId x = zero_test_operand(ctx, ints, n);
            if (x != UINT32_MAX) {
                const BoolDom& d = bdom[x];
                BoolDom t = n.op == BVOp::Ne ? d : BoolDom{d.can_false, d.can_true};
                bdom[id] = {bdom[id].can_true && t.can_true, bdom[id].can_false && t.can_false};
                continue;
            }
        }
        switch (n.op) {
            case BVOp::Const: {
                if (w == 1) {
                    bdom[id] = {(n.imm & 1ULL) != 0, (n.imm & 1ULL) == 0};
                }
                if (w == 32 || w == 64) {
                    double dv = bits_to_double(n.imm, w);
                    if (std::isnan(dv)) fiv[id] = {1.0, -1.0, true};
                    else fiv[id] = {dv, dv, false};
                }
                break;
            }
            case BVOp::Var:
                // Already seeded in fiv[id] / bdom[id]
                break;
            case BVOp::FAdd:
                fiv[id] = iv_add(fiv[n.a], fiv[n.b], w);
                tighten_fp_pythagorean(ctx, id, fiv);
                break;
            case BVOp::UF:
                fiv[id] = eval_fp_uf_interval(ctx, id, fiv);
                break;
            case BVOp::FSub: fiv[id] = iv_sub(fiv[n.a], fiv[n.b], w); break;
            case BVOp::FMul:
                fiv[id] = n.a == n.b ? iv_square(fiv[n.a], w) : iv_mul(fiv[n.a], fiv[n.b], w);
                break;
            case BVOp::FDiv: fiv[id] = iv_div(fiv[n.a], fiv[n.b], w); break;
            case BVOp::FSqrt: fiv[id] = iv_sqrt(fiv[n.a], w); break;
            case BVOp::FAbs: fiv[id] = iv_abs(fiv[n.a]); break;
            case BVOp::FNeg: fiv[id] = {-fiv[n.a].hi, -fiv[n.a].lo, fiv[n.a].may_be_nan}; break;
            case BVOp::FFloor:
                if (fiv[n.a].real_empty()) fiv[id] = {1.0, -1.0, fiv[n.a].may_be_nan};
                else fiv[id] = {std::floor(fiv[n.a].lo), std::floor(fiv[n.a].hi), fiv[n.a].may_be_nan};
                break;
            case BVOp::FCeil:
                if (fiv[n.a].real_empty()) fiv[id] = {1.0, -1.0, fiv[n.a].may_be_nan};
                else fiv[id] = {std::ceil(fiv[n.a].lo), std::ceil(fiv[n.a].hi), fiv[n.a].may_be_nan};
                break;
            case BVOp::FTrunc:
                if (fiv[n.a].real_empty()) fiv[id] = {1.0, -1.0, fiv[n.a].may_be_nan};
                else fiv[id] = {std::trunc(fiv[n.a].lo), std::trunc(fiv[n.a].hi), fiv[n.a].may_be_nan};
                break;
            case BVOp::FRound:
                if (fiv[n.a].real_empty()) fiv[id] = {1.0, -1.0, fiv[n.a].may_be_nan};
                else fiv[id] = {std::round(fiv[n.a].lo), std::round(fiv[n.a].hi), fiv[n.a].may_be_nan};
                break;
            case BVOp::FMin:
            case BVOp::FMax: {
                const auto& a = fiv[n.a];
                const auto& b = fiv[n.b];
                if (a.empty() || b.empty()) {
                    fiv[id] = iv_empty();
                } else {
                    FInterval r = iv_empty();
                    if (!a.real_empty() && !b.real_empty()) {
                        r = (n.op == BVOp::FMin)
                            ? FInterval{std::min(a.lo, b.lo), std::min(a.hi, b.hi), false}
                            : FInterval{std::max(a.lo, b.lo), std::max(a.hi, b.hi), false};
                    }
                    // IEEE-754 minNum/maxNum: if either operand may be NaN, the other
                    // operand's real values are reachable results (e.g. fmax(sqrt(x), -2.0) = -2.0).
                    if (a.may_be_nan && !b.real_empty()) r = iv_join(r, {b.lo, b.hi, false});
                    if (b.may_be_nan && !a.real_empty()) r = iv_join(r, {a.lo, a.hi, false});
                    r.may_be_nan = a.may_be_nan && b.may_be_nan;
                    fiv[id] = r;
                }
                break;
            }
            case BVOp::FFma: {
                FInterval prod = iv_mul(fiv[n.a], fiv[n.b], 64);
                fiv[id] = iv_add(prod, fiv[n.c], w);
                break;
            }
            case BVOp::FpExt:
            case BVOp::FpTrunc:
                fiv[id] = fiv[n.a];
                if (n.op == BVOp::FpTrunc && !fiv[id].real_empty()) {
                    fiv[id].lo = round_down(fiv[id].lo, 32);
                    fiv[id].hi = round_up(fiv[id].hi, 32);
                }
                break;
            case BVOp::SiToFp: {
                const IRange& ir = ints.ranges[n.a];
                fiv[id] = {round_down(static_cast<double>(ir.lo), w),
                           round_up(static_cast<double>(ir.hi), w), false};
                break;
            }
            case BVOp::FLt: {
                const auto& a = fiv[n.a];
                if (n.a == n.b) {
                    bdom[id].can_true = false;
                    bdom[id].can_false = true;
                    break;
                }
                const auto& b = fiv[n.b];
                bdom[id].can_true = !a.real_empty() && !b.real_empty() && (a.lo < b.hi);
                bdom[id].can_false = a.may_be_nan || b.may_be_nan || a.real_empty() || b.real_empty() || (a.hi >= b.lo);
                break;
            }
            case BVOp::FLe: {
                const auto& a = fiv[n.a];
                if (n.a == n.b) {
                    bdom[id].can_true = !a.real_empty();
                    bdom[id].can_false = a.may_be_nan;
                    break;
                }
                const auto& b = fiv[n.b];
                bdom[id].can_true = !a.real_empty() && !b.real_empty() && (a.lo <= b.hi);
                bdom[id].can_false = a.may_be_nan || b.may_be_nan || a.real_empty() || b.real_empty() || (a.hi > b.lo);
                break;
            }
            case BVOp::FGt: {
                const auto& a = fiv[n.a];
                if (n.a == n.b) {
                    bdom[id].can_true = false;
                    bdom[id].can_false = true;
                    break;
                }
                const auto& b = fiv[n.b];
                bdom[id].can_true = !a.real_empty() && !b.real_empty() && (a.hi > b.lo);
                bdom[id].can_false = a.may_be_nan || b.may_be_nan || a.real_empty() || b.real_empty() || (a.lo <= b.hi);
                break;
            }
            case BVOp::FGe: {
                const auto& a = fiv[n.a];
                if (n.a == n.b) {
                    bdom[id].can_true = !a.real_empty();
                    bdom[id].can_false = a.may_be_nan;
                    break;
                }
                const auto& b = fiv[n.b];
                bdom[id].can_true = !a.real_empty() && !b.real_empty() && (a.hi >= b.lo);
                bdom[id].can_false = a.may_be_nan || b.may_be_nan || a.real_empty() || b.real_empty() || (a.lo < b.hi);
                break;
            }
            case BVOp::FEq: {
                const auto& a = fiv[n.a];
                if (n.a == n.b) {
                    bdom[id].can_true = !a.real_empty();
                    bdom[id].can_false = a.may_be_nan;
                    break;
                }
                const auto& b = fiv[n.b];
                bool overlap = !a.real_empty() && !b.real_empty() && std::max(a.lo, b.lo) <= std::min(a.hi, b.hi);
                bdom[id].can_true = overlap;
                bdom[id].can_false = a.may_be_nan || b.may_be_nan || !overlap || (a.lo != a.hi) || (b.lo != b.hi);
                break;
            }
            case BVOp::FNe: {
                const auto& a = fiv[n.a];
                if (n.a == n.b) {
                    bdom[id].can_true = a.may_be_nan;
                    bdom[id].can_false = !a.real_empty();
                    break;
                }
                const auto& b = fiv[n.b];
                bool overlap = !a.real_empty() && !b.real_empty() && std::max(a.lo, b.lo) <= std::min(a.hi, b.hi);
                bdom[id].can_false = overlap;
                bdom[id].can_true = a.may_be_nan || b.may_be_nan || !overlap || (a.lo != a.hi) || (b.lo != b.hi);
                break;
            }
            case BVOp::Not:
                if (w == 1) bdom[id] = {bdom[n.a].can_false, bdom[n.a].can_true};
                break;
            case BVOp::And:
                if (w == 1) {
                    bdom[id].can_true = bdom[n.a].can_true && bdom[n.b].can_true;
                    bdom[id].can_false = bdom[n.a].can_false || bdom[n.b].can_false;
                }
                break;
            case BVOp::Or:
                if (w == 1) {
                    bdom[id].can_true = bdom[n.a].can_true || bdom[n.b].can_true;
                    bdom[id].can_false = bdom[n.a].can_false && bdom[n.b].can_false;
                }
                break;
            case BVOp::Ite: {
                const auto& cd = bdom[n.a];
                if (w == 1) {
                    bdom[id].can_true = (cd.can_true && bdom[n.b].can_true) || (cd.can_false && bdom[n.c].can_true);
                    bdom[id].can_false = (cd.can_true && bdom[n.b].can_false) || (cd.can_false && bdom[n.c].can_false);
                }
                if (w == 32 || w == 64) {
                    if (cd.can_true && !cd.can_false) fiv[id] = fiv[n.b];
                    else if (!cd.can_true && cd.can_false) fiv[id] = fiv[n.c];
                    else fiv[id] = iv_join(fiv[n.b], fiv[n.c]);
                }
                break;
            }
            default:
                if ((w == 32 || w == 64) && !is_float_op(n.op)) {
                    fiv[id] = iv_intersect(fiv[id], bit_pattern_interval(ctx, id, ints.ranges[id], w));
                }
                break;
        }
        // What a backward pass has already narrowed the value to still holds:
        // a guard `l > 0.001` keeps the divisor `l` away from zero even though
        // `sqrt(x*x + y*y)` alone reaches it.
        if ((w == 32 || w == 64) && (is_float_op(n.op) || n.op == BVOp::Ite)) {
            fiv[id] = iv_intersect(fiv[id], prev);
        }
        // Likewise a condition decided by contraction or assumed by a case
        // split stays decided.
        if (w == 1) bdom[id] = {bdom[id].can_true && prevb.can_true, bdom[id].can_false && prevb.can_false};
    }
}

// Backward HC4Revise contraction. Returns false if contradiction detected.
bool backward_contract(
    const BVContext& ctx,
    const std::vector<BVNodeId>& order,
    const IntFacts& ints,
    BVNodeId root,
    std::vector<FInterval>& fiv,
    std::vector<BoolDom>& bdom
) {
    const auto& nodes = ctx.nodes();
    if (nodes[root].width == 1) {
        bdom[root].can_false = false;
        if (bdom[root].empty()) return false;
    }
    auto restrict = [&](BVNodeId x, bool can_true, bool can_false) {
        bdom[x].can_true = bdom[x].can_true && can_true;
        bdom[x].can_false = bdom[x].can_false && can_false;
        return !bdom[x].empty();
    };

    for (size_t ri = order.size(); ri > 0; --ri) {
        BVNodeId id = order[ri - 1];
        const BVNode& n = nodes[id];
        const uint32_t w = n.width;
        if (w == 1 && bdom[id].empty()) return false;
        // A float value that can be nothing (no real, not NaN): the
        // constraints above it contradict each other.
        if (is_float_op(n.op) && fiv[id].empty()) return false;
        if (w == 1) {
            switch (n.op) {
                case BVOp::FEq: case BVOp::FNe: case BVOp::FLt:
                case BVOp::FLe: case BVOp::FGt: case BVOp::FGe:
                    if (fiv[n.a].empty() || fiv[n.b].empty()) return false;
                    break;
                default: break;
            }
        }

        // A decided zero test or 0/1 integer passes its value to its parts.
        const BoolDom bd0 = bdom[id];
        const bool forced = bd0.can_true != bd0.can_false;
        if (forced && w == 1) {
            const BVNodeId x = zero_test_operand(ctx, ints, n);
            if (x != UINT32_MAX) {
                const bool nonzero = (n.op == BVOp::Ne) == bd0.can_true;
                if (!restrict(x, nonzero, !nonzero)) return false;
                continue;
            }
        }
        if (forced && w > 1 && ints.boolish[id]) {
            const bool v = bd0.can_true;
            switch (n.op) {
                case BVOp::ZExt:
                    if (!restrict(n.a, v, !v)) return false;
                    break;
                case BVOp::And:
                    if (v) {
                        if (!restrict(n.a, true, false) || !restrict(n.b, true, false)) return false;
                    } else if (!bdom[n.a].can_false && !restrict(n.b, false, true)) {
                        return false;
                    } else if (!bdom[n.b].can_false && !restrict(n.a, false, true)) {
                        return false;
                    }
                    break;
                case BVOp::Or:
                    if (!v) {
                        if (!restrict(n.a, false, true) || !restrict(n.b, false, true)) return false;
                    } else if (!bdom[n.a].can_true && !restrict(n.b, true, false)) {
                        return false;
                    } else if (!bdom[n.b].can_true && !restrict(n.a, true, false)) {
                        return false;
                    }
                    break;
                case BVOp::Ite: {
                    // The arm that cannot be v is not taken.
                    const bool then_can = v ? bdom[n.b].can_true : bdom[n.b].can_false;
                    const bool else_can = v ? bdom[n.c].can_true : bdom[n.c].can_false;
                    if (!then_can && !restrict(n.a, false, true)) return false;
                    if (!else_can && !restrict(n.a, true, false)) return false;
                    if (then_can && !else_can && !restrict(n.b, v, !v)) return false;
                    if (else_can && !then_can && !restrict(n.c, v, !v)) return false;
                    break;
                }
                default:
                    break;
            }
            continue;
        }

        if (w == 1) {
            const BoolDom bd = bdom[id];
            if (bd.can_true && !bd.can_false) {
                switch (n.op) {
                    case BVOp::Not: bdom[n.a].can_true = false; break;
                    case BVOp::And: bdom[n.a].can_false = false; bdom[n.b].can_false = false; break;
                    case BVOp::Or:
                        if (!bdom[n.a].can_true) bdom[n.b].can_false = false;
                        if (!bdom[n.b].can_true) bdom[n.a].can_false = false;
                        break;
                    case BVOp::FLt:
                    case BVOp::FLe: {
                        fiv[n.a].may_be_nan = false;
                        fiv[n.b].may_be_nan = false;
                        double bhi = fiv[n.b].hi;
                        double alo = fiv[n.a].lo;
                        if (n.op == BVOp::FLt) {
                            bhi = std::isinf(bhi) && bhi > 0 ? std::numeric_limits<double>::max() : round_down(bhi, nodes[n.a].width);
                            alo = std::isinf(alo) && alo < 0 ? -std::numeric_limits<double>::max() : round_up(alo, nodes[n.b].width);
                        }
                        fiv[n.a].hi = std::min(fiv[n.a].hi, bhi);
                        fiv[n.b].lo = std::max(fiv[n.b].lo, alo);
                        break;
                    }
                    case BVOp::FGt:
                    case BVOp::FGe: {
                        fiv[n.a].may_be_nan = false;
                        fiv[n.b].may_be_nan = false;
                        double blo = fiv[n.b].lo;
                        double ahi = fiv[n.a].hi;
                        if (n.op == BVOp::FGt) {
                            blo = std::isinf(blo) && blo < 0 ? -std::numeric_limits<double>::max() : round_up(blo, nodes[n.a].width);
                            ahi = std::isinf(ahi) && ahi > 0 ? std::numeric_limits<double>::max() : round_down(ahi, nodes[n.b].width);
                        }
                        fiv[n.a].lo = std::max(fiv[n.a].lo, blo);
                        fiv[n.b].hi = std::min(fiv[n.b].hi, ahi);
                        break;
                    }
                    case BVOp::FEq: {
                        fiv[n.a].may_be_nan = false;
                        fiv[n.b].may_be_nan = false;
                        FInterval inter = iv_intersect(fiv[n.a], fiv[n.b]);
                        fiv[n.a] = inter;
                        fiv[n.b] = inter;
                        break;
                    }
                    case BVOp::FNe: {
                        // When `Ite(c, t, f) != point` (e.g. `Ite(c, 1.0, 0.0) != 0.0` from JS bools),
                        // prune any branch that can only equal `point`.
                        auto check_ite_ne = [&](BVNodeId ite_id, const FInterval& pt_iv) {
                            if (pt_iv.may_be_nan || pt_iv.real_empty() || pt_iv.lo != pt_iv.hi) return;
                            const BVNode& iten = nodes[ite_id];
                            if (iten.op != BVOp::Ite) return;
                            const auto& tiv = fiv[iten.b];
                            const auto& fiv_br = fiv[iten.c];
                            if (!tiv.may_be_nan && !tiv.real_empty() && tiv.lo == pt_iv.lo && tiv.hi == pt_iv.hi) {
                                bdom[iten.a].can_true = false;
                            }
                            if (!fiv_br.may_be_nan && !fiv_br.real_empty() && fiv_br.lo == pt_iv.lo && fiv_br.hi == pt_iv.hi) {
                                bdom[iten.a].can_false = false;
                            }
                        };
                        check_ite_ne(n.a, fiv[n.b]);
                        check_ite_ne(n.b, fiv[n.a]);
                        break;
                    }
                    case BVOp::Ite:
                        if (!bdom[n.b].can_true) bdom[n.a].can_true = false;
                        if (!bdom[n.c].can_true) bdom[n.a].can_false = false;
                        if (bdom[n.a].can_true && !bdom[n.a].can_false) bdom[n.b].can_false = false;
                        if (!bdom[n.a].can_true && bdom[n.a].can_false) bdom[n.c].can_false = false;
                        break;
                    default: break;
                }
            } else if (!bd.can_true && bd.can_false) {
                switch (n.op) {
                    case BVOp::Not: bdom[n.a].can_false = false; break;
                    case BVOp::Or: bdom[n.a].can_true = false; bdom[n.b].can_true = false; break;
                    case BVOp::And:
                        if (!bdom[n.a].can_false) bdom[n.b].can_true = false;
                        if (!bdom[n.b].can_false) bdom[n.a].can_true = false;
                        break;
                    case BVOp::FLt:
                        if (!fiv[n.a].may_be_nan && !fiv[n.b].may_be_nan) {
                            fiv[n.a].lo = std::max(fiv[n.a].lo, fiv[n.b].lo);
                            fiv[n.b].hi = std::min(fiv[n.b].hi, fiv[n.a].hi);
                        }
                        break;
                    case BVOp::FGt:
                        if (!fiv[n.a].may_be_nan && !fiv[n.b].may_be_nan) {
                            fiv[n.a].hi = std::min(fiv[n.a].hi, fiv[n.b].hi);
                            fiv[n.b].lo = std::max(fiv[n.b].lo, fiv[n.a].lo);
                        }
                        break;
                    case BVOp::FNe:
                        fiv[n.a].may_be_nan = false;
                        fiv[n.b].may_be_nan = false;
                        {
                            FInterval inter = iv_intersect(fiv[n.a], fiv[n.b]);
                            fiv[n.a] = inter;
                            fiv[n.b] = inter;
                        }
                        break;
                    default: break;
                }
            }
        }

        const FInterval& z = fiv[id];
        switch (n.op) {
            case BVOp::FAdd:
                // When z may be NaN, an absorbing NaN operand (e.g. a + NaN = NaN) leaves
                // the other operand unconstrained; inverting a = z - b is only sound when !z.may_be_nan.
                if (!z.may_be_nan) {
                    fiv[n.a] = iv_intersect(fiv[n.a], iv_sub(z, fiv[n.b], w));
                    fiv[n.b] = iv_intersect(fiv[n.b], iv_sub(z, fiv[n.a], w));
                    if (fiv[n.a].empty() || fiv[n.b].empty()) return false;
                }
                break;
            case BVOp::FSub:
                if (!z.may_be_nan) {
                    fiv[n.a] = iv_intersect(fiv[n.a], iv_add(z, fiv[n.b], w));
                    fiv[n.b] = iv_intersect(fiv[n.b], iv_sub(fiv[n.a], z, w));
                    if (fiv[n.a].empty() || fiv[n.b].empty()) return false;
                }
                break;
            case BVOp::FMul:
                if (n.a == n.b) {
                    if (!z.may_be_nan && z.hi < 0.0) return false;
                    if (!z.may_be_nan && !z.real_empty() && z.hi >= 0.0) {
                        double r_hi = std::isinf(z.hi) ? +INFINITY : round_up(std::sqrt(z.hi), w);
                        double r_lo = (z.lo <= 0.0) ? 0.0 : round_down(std::sqrt(z.lo), w);
                        fiv[n.a] = iv_intersect(fiv[n.a], {-r_hi, r_hi, false});
                        if (!fiv[n.a].real_empty()) {
                            if (fiv[n.a].lo > -r_lo) fiv[n.a].lo = std::max(fiv[n.a].lo, r_lo);
                            if (fiv[n.a].hi < r_lo) fiv[n.a].hi = std::min(fiv[n.a].hi, -r_lo);
                        }
                        if (fiv[n.a].empty()) return false;
                    }
                } else if (!z.may_be_nan) {
                    if (fiv[n.b].lo > 0.0 || fiv[n.b].hi < 0.0) {
                        fiv[n.a] = iv_intersect(fiv[n.a], iv_div(z, fiv[n.b], w));
                    }
                    if (fiv[n.a].lo > 0.0 || fiv[n.a].hi < 0.0) {
                        fiv[n.b] = iv_intersect(fiv[n.b], iv_div(z, fiv[n.a], w));
                    }
                    if (fiv[n.a].empty() || fiv[n.b].empty()) return false;
                }
                break;
            case BVOp::FDiv:
                if (!z.may_be_nan) {
                    if (!fiv[n.b].may_be_nan && (fiv[n.b].lo > 0.0 || fiv[n.b].hi < 0.0) &&
                        std::isfinite(fiv[n.b].lo) && std::isfinite(fiv[n.b].hi)) {
                        fiv[n.a] = iv_intersect(fiv[n.a], iv_mul(z, fiv[n.b], w));
                    }
                    if ((z.lo > 0.0 || z.hi < 0.0) &&
                        !fiv[n.a].may_be_nan && std::isfinite(fiv[n.a].lo) && std::isfinite(fiv[n.a].hi)) {
                        fiv[n.b] = iv_intersect(fiv[n.b], iv_div(fiv[n.a], z, w));
                    }
                    if (fiv[n.a].empty() || fiv[n.b].empty()) return false;
                }
                break;
            case BVOp::FSqrt:
                if (!z.may_be_nan && !z.real_empty() && z.lo >= 0.0) {
                    FInterval sq{round_down(z.lo * z.lo, w),
                                 std::isinf(z.hi) ? +INFINITY : round_up(z.hi * z.hi, w), false};
                    fiv[n.a] = iv_intersect(fiv[n.a], sq);
                }
                if (fiv[n.a].empty()) return false;
                break;
            case BVOp::FAbs:
                if (!z.real_empty()) {
                    fiv[n.a].lo = std::max(fiv[n.a].lo, -z.hi);
                    fiv[n.a].hi = std::min(fiv[n.a].hi, z.hi);
                    if (!z.may_be_nan) fiv[n.a].may_be_nan = false;
                    if (fiv[n.a].lo > -z.lo) fiv[n.a].lo = std::max(fiv[n.a].lo, z.lo);
                    if (fiv[n.a].hi < z.lo) fiv[n.a].hi = std::min(fiv[n.a].hi, -z.lo);
                    if (fiv[n.a].empty()) return false;
                }
                break;
            case BVOp::FNeg:
                fiv[n.a] = iv_intersect(fiv[n.a], {-z.hi, -z.lo, z.may_be_nan});
                if (fiv[n.a].empty()) return false;
                break;
            case BVOp::Ite: {
                auto is_disjoint = [](const FInterval& x, const FInterval& y) noexcept {
                    if (x.may_be_nan && y.may_be_nan) return false;
                    if (x.real_empty() || y.real_empty()) return !x.may_be_nan && !y.may_be_nan;
                    return x.hi < y.lo || y.hi < x.lo;
                };
                if (!z.may_be_nan && is_disjoint(z, fiv[n.c])) bdom[n.a].can_false = false;
                if (!z.may_be_nan && is_disjoint(z, fiv[n.b])) bdom[n.a].can_true = false;
                if (bdom[n.a].empty()) return false;
                if (bdom[n.a].can_true && !bdom[n.a].can_false) {
                    fiv[n.b] = iv_intersect(fiv[n.b], z);
                    if (fiv[n.b].empty()) return false;
                } else if (!bdom[n.a].can_true && bdom[n.a].can_false) {
                    fiv[n.c] = iv_intersect(fiv[n.c], z);
                    if (fiv[n.c].empty()) return false;
                }
                break;
            }
            default:
                break;
        }
    }
    return true;
}

bool apply_mvf_refinement(
    const BVContext& ctx,
    const std::vector<BVNodeId>& order,
    const std::vector<uint32_t>& float_vars,
    std::vector<FInterval>& fiv,
    std::vector<BoolDom>& bdom
) {
    if (float_vars.empty() || float_vars.size() > 8) return true;
    std::vector<FpDerivInterval> var_ivs(float_vars.size());
    for (size_t fi = 0; fi < float_vars.size(); ++fi) {
        const auto& iv = fiv[ctx.vars()[float_vars[fi]].node_id];
        if (!std::isfinite(iv.lo) || !std::isfinite(iv.hi) || iv.lo > iv.hi || iv.may_be_nan) {
            return true;
        }
        var_ivs[fi] = {iv.lo, iv.hi, iv.may_be_nan};
    }
    // Only the cone's entries are read (and written) by the refinement.
    thread_local std::vector<uint8_t> c_true, c_false;
    if (c_true.size() < bdom.size()) {
        c_true.resize(bdom.size());
        c_false.resize(bdom.size());
    }
    for (BVNodeId id : order) {
        c_true[id] = bdom[id].can_true ? 1 : 0;
        c_false[id] = bdom[id].can_false ? 1 : 0;
    }
    if (!tighten_fp_box_mvf(ctx, order, float_vars, var_ivs, fiv, &c_true, &c_false)) {
        return false;
    }
    const auto& nodes = ctx.nodes();
    for (BVNodeId id : order) {
        const BVNode& n = nodes[id];
        if (fiv[id].empty()) return false;
        if (n.op == BVOp::FLt || n.op == BVOp::FLe || n.op == BVOp::FGt || n.op == BVOp::FGe) {
            bdom[id].can_true = bdom[id].can_true && (c_true[id] != 0);
            bdom[id].can_false = bdom[id].can_false && (c_false[id] != 0);
            if (bdom[id].empty()) return false;
        } else if (n.width == 1 && (n.op == BVOp::Not || n.op == BVOp::And || n.op == BVOp::Or || n.op == BVOp::Ite)) {
            // Recomputed from the refined comparisons, narrowing what is
            // already known (a case split's assumption stays).
            BoolDom d;
            if (n.op == BVOp::Not) {
                d = {bdom[n.a].can_false, bdom[n.a].can_true};
            } else if (n.op == BVOp::And) {
                d = {bdom[n.a].can_true && bdom[n.b].can_true, bdom[n.a].can_false || bdom[n.b].can_false};
            } else if (n.op == BVOp::Or) {
                d = {bdom[n.a].can_true || bdom[n.b].can_true, bdom[n.a].can_false && bdom[n.b].can_false};
            } else {
                const auto& cd = bdom[n.a];
                d = {(cd.can_true && bdom[n.b].can_true) || (cd.can_false && bdom[n.c].can_true),
                     (cd.can_true && bdom[n.b].can_false) || (cd.can_false && bdom[n.c].can_false)};
            }
            bdom[id] = {bdom[id].can_true && d.can_true, bdom[id].can_false && d.can_false};
            if (bdom[id].empty()) return false;
        }
    }
    return true;
}

} // namespace

bool contract_box(
    const BVContext& ctx,
    const std::vector<BVNodeId>& order,
    const std::vector<uint32_t>& float_vars,
    const IntFacts& ints,
    BVNodeId root,
    std::vector<FInterval>& fiv,
    std::vector<BoolDom>& bdom
) {
    for (int sweep = 0; sweep < 4; ++sweep) {
        forward_eval(ctx, order, ints, fiv, bdom);
        if (!apply_mvf_refinement(ctx, order, float_vars, fiv, bdom)) return false;
        if (ctx.nodes()[root].width == 1 && !bdom[root].can_true) return false;
        if (!backward_contract(ctx, order, ints, root, fiv, bdom)) return false;
    }
    forward_eval(ctx, order, ints, fiv, bdom);
    if (!apply_mvf_refinement(ctx, order, float_vars, fiv, bdom)) return false;
    if (ctx.nodes()[root].width == 1 && !bdom[root].can_true) return false;
    for (uint32_t vi : float_vars) {
        if (fiv[ctx.vars()[vi].node_id].empty()) return false;
    }
    return true;
}

} // namespace brass::verify::icp_detail
