#include <brass/verify/bv_fp_deriv.hpp>
#include <brass/verify/bv_icp_float.hpp>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <queue>
#include <unordered_map>
#include <vector>

namespace brass::verify {

namespace {

using FInterval = FpDerivInterval;

struct BoolDom {
    bool can_true = true;
    bool can_false = true;
    bool empty() const noexcept { return !can_true && !can_false; }
};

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

uint64_t double_to_bits(double v, uint32_t w) noexcept {
    if (w == 32) {
        float f = static_cast<float>(v);
        uint32_t b32 = 0;
        std::memcpy(&b32, &f, sizeof(b32));
        return static_cast<uint64_t>(b32);
    }
    uint64_t b64 = 0;
    std::memcpy(&b64, &v, sizeof(b64));
    return b64;
}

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

FInterval iv_empty() noexcept { return {1.0, -1.0, false}; }
FInterval iv_all() noexcept { return {-INFINITY, +INFINITY, true}; }

FInterval iv_intersect(const FInterval& a, const FInterval& b) noexcept {
    FInterval r;
    r.lo = std::max(a.lo, b.lo);
    r.hi = std::min(a.hi, b.hi);
    r.may_be_nan = a.may_be_nan && b.may_be_nan;
    return r;
}

FInterval iv_join(const FInterval& a, const FInterval& b) noexcept {
    if (a.real_empty() && b.real_empty()) return {1.0, -1.0, a.may_be_nan || b.may_be_nan};
    if (a.real_empty()) return {b.lo, b.hi, a.may_be_nan || b.may_be_nan};
    if (b.real_empty()) return {a.lo, a.hi, a.may_be_nan || b.may_be_nan};
    return {std::min(a.lo, b.lo), std::max(a.hi, b.hi), a.may_be_nan || b.may_be_nan};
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

// A signed range of an integer node, in its own width.
struct IRange {
    int64_t lo = INT64_MIN;
    int64_t hi = INT64_MAX;
};

int64_t smin_of(uint32_t w) noexcept { return w >= 64 ? INT64_MIN : -(int64_t{1} << (w - 1)); }
int64_t smax_of(uint32_t w) noexcept { return w >= 64 ? INT64_MAX : (int64_t{1} << (w - 1)) - 1; }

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

// What the integer nodes of a cone are known to be, for every box.
struct IntFacts {
    // Signed ranges: the bounds given for integer variables, carried through
    // the arithmetic whose result fits the width, and the context's own
    // interval for everything else. Integer variables are never split by the
    // branch-and-bound, so these hold for every box.
    std::vector<IRange> ranges;
    // Integers that are 0 or 1 by construction: a zero-extended comparison
    // (how MIR spells a bool), and / or / xor / ite of those, 0 and 1. Their
    // BoolDom says which they can be, so a branch on `zext(x < y) != 0`
    // constrains x and y.
    std::vector<uint8_t> boolish;
};

// The per-node state of a query lives in vectors indexed by node id, reused
// across queries (a context grows to hundreds of thousands of nodes; a query
// reads only its cone), so only the cone's entries are reset.
template <class T>
void reset_cone(std::vector<T>& v, size_t n, const std::vector<BVNodeId>& order, const T& value) {
    if (v.size() < n) v.resize(n, value);
    for (BVNodeId id : order) v[id] = value;
    if (!v.empty()) v[0] = value;
}

// Fills `facts` (its entries for the cone of `order`).
void integer_ranges(
    const BVContext& ctx,
    const std::vector<BVNodeId>& order,
    const std::unordered_map<uint32_t, std::pair<int64_t, int64_t>>& var_bounds,
    IntFacts& facts
) {
    const auto& nodes = ctx.nodes();
    reset_cone(facts.boolish, nodes.size(), order, uint8_t{0});
    reset_cone(facts.ranges, nodes.size(), order, IRange{});
    for (BVNodeId id : order) {
        const BVNode& n = nodes[id];
        if (n.width < 2 || n.width > 64) continue;
        switch (n.op) {
            case BVOp::Const: facts.boolish[id] = n.imm <= 1; break;
            case BVOp::ZExt: facts.boolish[id] = nodes[n.a].width == 1; break;
            case BVOp::And: case BVOp::Or: case BVOp::Xor:
                facts.boolish[id] = facts.boolish[n.a] && facts.boolish[n.b];
                break;
            case BVOp::Ite: facts.boolish[id] = facts.boolish[n.b] && facts.boolish[n.c]; break;
            default: break;
        }
    }
    std::vector<IRange>& r = facts.ranges;
    for (BVNodeId id : order) {
        const BVNode& n = nodes[id];
        const uint32_t w = n.width;
        if (w < 2 || w > 64) continue;
        const BVInterval& civ = ctx.interval(id);
        const int64_t wmin = smin_of(w), wmax = smax_of(w);
        IRange out{std::max(wmin, civ.smin), std::min(wmax, civ.smax)};
        if (out.lo > out.hi) out = {wmin, wmax};
        auto fits = [&](int64_t lo, int64_t hi) { return lo >= wmin && hi <= wmax; };
        auto set = [&](int64_t lo, int64_t hi) {
            if (lo <= hi && fits(lo, hi)) {
                out.lo = std::max(out.lo, lo);
                out.hi = std::min(out.hi, hi);
            }
        };
        // Exact int64 arithmetic, false on overflow.
        auto add = [](int64_t x, int64_t y, int64_t& z) {
            if ((y > 0 && x > INT64_MAX - y) || (y < 0 && x < INT64_MIN - y)) return false;
            z = x + y;
            return true;
        };
        auto mul = [](int64_t x, int64_t y, int64_t& z) {
            if (x == 0 || y == 0) { z = 0; return true; }
            if (std::fabs(static_cast<double>(x)) * std::fabs(static_cast<double>(y)) >= 9.0e18) return false;
            z = x * y;
            return true;
        };
        const IRange a = n.a < nodes.size() ? r[n.a] : IRange{};
        const IRange b = n.b < nodes.size() ? r[n.b] : IRange{};
        switch (n.op) {
            case BVOp::Const: {
                int64_t v = sign_extend_bits(n.imm, w);
                out = {v, v};
                break;
            }
            case BVOp::Var: {
                if (!ctx.vars()[n.imm].is_float) {
                    auto it = var_bounds.find(static_cast<uint32_t>(n.imm));
                    if (it != var_bounds.end()) set(it->second.first, it->second.second);
                }
                break;
            }
            case BVOp::SExt:
                set(a.lo, a.hi);
                break;
            case BVOp::ZExt:
                if (a.lo >= 0) set(a.lo, a.hi);
                break;
            case BVOp::Extract:
                if (n.extra == 0 && fits(a.lo, a.hi)) set(a.lo, a.hi);
                break;
            case BVOp::Add: {
                int64_t lo = 0, hi = 0;
                if (add(a.lo, b.lo, lo) && add(a.hi, b.hi, hi)) set(lo, hi);
                break;
            }
            case BVOp::Sub: {
                int64_t lo = 0, hi = 0;
                if (b.hi != INT64_MIN && b.lo != INT64_MIN && add(a.lo, -b.hi, lo) && add(a.hi, -b.lo, hi)) set(lo, hi);
                break;
            }
            case BVOp::Mul: {
                int64_t p[4];
                if (mul(a.lo, b.lo, p[0]) && mul(a.lo, b.hi, p[1]) && mul(a.hi, b.lo, p[2]) && mul(a.hi, b.hi, p[3])) {
                    set(std::min({p[0], p[1], p[2], p[3]}), std::max({p[0], p[1], p[2], p[3]}));
                }
                break;
            }
            case BVOp::And:
                if (a.lo >= 0 && b.lo >= 0) set(0, std::min(a.hi, b.hi));
                else if (a.lo >= 0) set(0, a.hi);
                else if (b.lo >= 0) set(0, b.hi);
                break;
            case BVOp::Shl:
                // A non-negative value shifted by a known span of amounts,
                // while what it shifts to still fits.
                if (a.lo >= 0 && b.lo >= 0 && b.hi < static_cast<int64_t>(w) - 1 && b.hi < 62 &&
                    a.hi <= (smax_of(w) >> b.hi)) {
                    set(a.lo << b.lo, a.hi << b.hi);
                }
                break;
            case BVOp::LShr:
                if (nodes[n.b].op == BVOp::Const && nodes[n.b].imm < w && a.lo >= 0) {
                    set(a.lo >> nodes[n.b].imm, a.hi >> nodes[n.b].imm);
                }
                break;
            case BVOp::AShr:
                if (nodes[n.b].op == BVOp::Const && nodes[n.b].imm < w) {
                    set(a.lo >> nodes[n.b].imm, a.hi >> nodes[n.b].imm);
                }
                break;
            case BVOp::SDiv:
                if (nodes[n.b].op == BVOp::Const) {
                    int64_t d = sign_extend_bits(nodes[n.b].imm, w);
                    if (d > 0) set(a.lo / d, a.hi / d);
                }
                break;
            case BVOp::Ite:
                if (nodes[n.b].width == w && nodes[n.c].width == w) {
                    set(std::min(b.lo, r[n.c].lo), std::max(b.hi, r[n.c].hi));
                }
                break;
            default:
                break;
        }
        r[id] = out;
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
            case BVOp::FMin: {
                const auto& a = fiv[n.a];
                const auto& b = fiv[n.b];
                if (a.real_empty() && b.real_empty()) fiv[id] = {1.0, -1.0, a.may_be_nan || b.may_be_nan};
                else if (a.real_empty()) fiv[id] = b;
                else if (b.real_empty()) fiv[id] = a;
                else fiv[id] = {std::min(a.lo, b.lo), std::min(a.hi, b.hi), a.may_be_nan && b.may_be_nan};
                break;
            }
            case BVOp::FMax: {
                const auto& a = fiv[n.a];
                const auto& b = fiv[n.b];
                if (a.real_empty() && b.real_empty()) fiv[id] = {1.0, -1.0, a.may_be_nan || b.may_be_nan};
                else if (a.real_empty()) fiv[id] = b;
                else if (b.real_empty()) fiv[id] = a;
                else fiv[id] = {std::max(a.lo, b.lo), std::max(a.hi, b.hi), a.may_be_nan && b.may_be_nan};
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
                const auto& b = fiv[n.b];
                bdom[id].can_true = !a.real_empty() && !b.real_empty() && (a.lo < b.hi);
                bdom[id].can_false = a.may_be_nan || b.may_be_nan || a.real_empty() || b.real_empty() || (a.hi >= b.lo);
                break;
            }
            case BVOp::FLe: {
                const auto& a = fiv[n.a];
                const auto& b = fiv[n.b];
                bdom[id].can_true = !a.real_empty() && !b.real_empty() && (a.lo <= b.hi);
                bdom[id].can_false = a.may_be_nan || b.may_be_nan || a.real_empty() || b.real_empty() || (a.hi > b.lo);
                break;
            }
            case BVOp::FGt: {
                const auto& a = fiv[n.a];
                const auto& b = fiv[n.b];
                bdom[id].can_true = !a.real_empty() && !b.real_empty() && (a.hi > b.lo);
                bdom[id].can_false = a.may_be_nan || b.may_be_nan || a.real_empty() || b.real_empty() || (a.lo <= b.hi);
                break;
            }
            case BVOp::FGe: {
                const auto& a = fiv[n.a];
                const auto& b = fiv[n.b];
                bdom[id].can_true = !a.real_empty() && !b.real_empty() && (a.hi >= b.lo);
                bdom[id].can_false = a.may_be_nan || b.may_be_nan || a.real_empty() || b.real_empty() || (a.lo < b.hi);
                break;
            }
            case BVOp::FEq: {
                const auto& a = fiv[n.a];
                const auto& b = fiv[n.b];
                bool overlap = !a.real_empty() && !b.real_empty() && std::max(a.lo, b.lo) <= std::min(a.hi, b.hi);
                bdom[id].can_true = overlap;
                bdom[id].can_false = a.may_be_nan || b.may_be_nan || !overlap || (a.lo != a.hi) || (b.lo != b.hi);
                break;
            }
            case BVOp::FNe: {
                const auto& a = fiv[n.a];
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
                fiv[n.a] = iv_intersect(fiv[n.a], iv_sub(z, fiv[n.b], w));
                fiv[n.b] = iv_intersect(fiv[n.b], iv_sub(z, fiv[n.a], w));
                if (fiv[n.a].empty() || fiv[n.b].empty()) return false;
                break;
            case BVOp::FSub:
                fiv[n.a] = iv_intersect(fiv[n.a], iv_add(z, fiv[n.b], w));
                fiv[n.b] = iv_intersect(fiv[n.b], iv_sub(fiv[n.a], z, w));
                if (fiv[n.a].empty() || fiv[n.b].empty()) return false;
                break;
            case BVOp::FMul:
                if (n.a == n.b) {
                    if (!z.may_be_nan && z.hi < 0.0) return false;
                    if (!z.real_empty() && z.hi >= 0.0) {
                        double r_hi = std::isinf(z.hi) ? +INFINITY : round_up(std::sqrt(z.hi), w);
                        double r_lo = (z.lo <= 0.0) ? 0.0 : round_down(std::sqrt(z.lo), w);
                        fiv[n.a] = iv_intersect(fiv[n.a], {-r_hi, r_hi, z.may_be_nan});
                        if (!fiv[n.a].real_empty()) {
                            if (fiv[n.a].lo > -r_lo) fiv[n.a].lo = std::max(fiv[n.a].lo, r_lo);
                            if (fiv[n.a].hi < r_lo) fiv[n.a].hi = std::min(fiv[n.a].hi, -r_lo);
                        }
                        if (fiv[n.a].empty()) return false;
                    }
                } else {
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
                if (!fiv[n.b].may_be_nan && (fiv[n.b].lo > 0.0 || fiv[n.b].hi < 0.0) &&
                    std::isfinite(fiv[n.b].lo) && std::isfinite(fiv[n.b].hi)) {
                    fiv[n.a] = iv_intersect(fiv[n.a], iv_mul(z, fiv[n.b], w));
                }
                if (!z.may_be_nan && (z.lo > 0.0 || z.hi < 0.0) &&
                    !fiv[n.a].may_be_nan && std::isfinite(fiv[n.a].lo) && std::isfinite(fiv[n.a].hi)) {
                    fiv[n.b] = iv_intersect(fiv[n.b], iv_div(fiv[n.a], z, w));
                }
                if (fiv[n.a].empty() || fiv[n.b].empty()) return false;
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

// The cone of `roots`, children first, and the float variables in it.
void cone_of(const BVContext& ctx, const std::vector<BVNodeId>& roots,
             std::vector<BVNodeId>& order, std::vector<uint32_t>& float_vars) {
    const auto& nodes = ctx.nodes();
    // Visit marks reused across calls; every node marked is in `order` or
    // on the way to it, and is cleared again below.
    thread_local std::vector<uint8_t> vis;
    if (vis.size() < nodes.size()) vis.resize(nodes.size(), 0);
    std::vector<BVNodeId> stack(roots.begin(), roots.end());
    while (!stack.empty()) {
        BVNodeId u = stack.back();
        if (u >= nodes.size()) { stack.pop_back(); continue; }
        if (vis[u]) {
            stack.pop_back();
            if (vis[u] == 1) {
                vis[u] = 2;
                order.push_back(u);
            }
            continue;
        }
        vis[u] = 1;
        const BVNode& n = nodes[u];
        if (n.op == BVOp::UF) {
            for (BVNodeId ch : ctx.uf_args(u)) {
                if (ch < nodes.size() && !vis[ch]) stack.push_back(ch);
            }
        } else {
            for (BVNodeId ch : {n.a, n.b, n.c}) {
                if (ch < nodes.size() && !vis[ch]) stack.push_back(ch);
            }
        }
    }
    for (BVNodeId id : order) {
        const BVNode& n = nodes[id];
        if (n.op == BVOp::Var && n.imm < ctx.vars().size() && ctx.vars()[n.imm].is_float &&
            ctx.vars()[n.imm].node_id == id) {
            float_vars.push_back(static_cast<uint32_t>(n.imm));
        }
    }
    std::sort(float_vars.begin(), float_vars.end());
    for (BVNodeId id : order) vis[id] = 0;
}

} // namespace

FpRange enclose_fp(
    const BVContext& ctx,
    BVNodeId value,
    BVNodeId cond,
    const FloatIcpOptions& opts
) {
    return enclose_fp(ctx, std::vector<BVNodeId>{value}, cond, opts)[0];
}

std::vector<FpRange> enclose_fp(
    const BVContext& ctx,
    const std::vector<BVNodeId>& values,
    BVNodeId cond,
    const FloatIcpOptions& opts
) {
    std::vector<FpRange> outs(values.size());
    const auto& nodes = ctx.nodes();
    if (cond >= nodes.size()) return outs;
    for (BVNodeId v : values) {
        if (v >= nodes.size()) return outs;
    }
    auto set_unreachable = [&]() {
        for (auto& o : outs) {
            o.reachable = false;
            o.lo = o.hi = 0.0;
            o.may_be_nan = false;
        }
        return outs;
    };
    // `per_value[i]` is the interval of values[i].
    auto set_from = [&](const std::vector<FInterval>& per_value) {
        for (size_t i = 0; i < values.size(); ++i) {
            const FInterval& v = per_value[i];
            outs[i].lo = v.real_empty() ? 0.0 : v.lo;
            outs[i].hi = v.real_empty() ? 0.0 : v.hi;
            outs[i].may_be_nan = v.may_be_nan;
        }
        return outs;
    };

    std::vector<BVNodeId> roots = values;
    roots.push_back(cond);
    std::vector<BVNodeId> order;
    std::vector<uint32_t> float_vars;
    cone_of(ctx, roots, order, float_vars);
    thread_local IntFacts ints;
    integer_ranges(ctx, order, opts.int_var_bounds, ints);

    thread_local std::vector<FInterval> fiv;
    thread_local std::vector<BoolDom> bdom;
    reset_cone(fiv, nodes.size(), order, iv_all());
    reset_cone(bdom, nodes.size(), order, BoolDom{true, true});
    if (!contract_box(ctx, order, float_vars, ints, cond, fiv, bdom)) return set_unreachable();

    // Boxes over the float variables, split widest-first while the budget
    // lasts; the range is the join of what is left.
    std::deque<std::vector<FInterval>> boxes;
    {
        std::vector<FInterval> root(float_vars.size());
        bool bounded = true;
        for (size_t fi = 0; fi < float_vars.size(); ++fi) {
            root[fi] = fiv[ctx.vars()[float_vars[fi]].node_id];
            if (root[fi].may_be_nan || !std::isfinite(root[fi].lo) || !std::isfinite(root[fi].hi)) bounded = false;
        }
        if (!bounded) {
            std::vector<FInterval> per_value(values.size());
            for (size_t i = 0; i < values.size(); ++i) per_value[i] = fiv[values[i]];
            return set_from(per_value);
        }
        boxes.push_back(std::move(root));
    }

    auto width_of = [](const std::vector<FInterval>& b) {
        double w = 0.0;
        for (const auto& iv : b) w = std::max(w, iv.hi - iv.lo);
        return w;
    };
    std::vector<FInterval> joined(values.size(), iv_empty());
    bool any_leaf = false;
    uint32_t processed = 0;
    // Best first: the box whose values are widest is split next, so the
    // budget goes where the enclosure is loose. A box is split on the
    // condition of a select its values pass through while one is undecided
    // (each arm then contracts under its own guard: `l > 0.001 ? x / l : 0`
    // is bounded only once the arms are apart), else across its widest
    // variable.
    struct Leaf {
        double score = 0.0;
        std::vector<FInterval> box;
        std::vector<FInterval> vals;
        std::vector<std::pair<BVNodeId, bool>> assumed;
        BVNodeId split_on = UINT32_MAX;
        bool operator<(const Leaf& o) const noexcept { return score < o.score; }
    };
    auto eval = [&](std::vector<FInterval> box, std::vector<std::pair<BVNodeId, bool>> assumed, Leaf& leaf) {
        reset_cone(fiv, nodes.size(), order, iv_all());
        reset_cone(bdom, nodes.size(), order, BoolDom{true, true});
        for (size_t fi = 0; fi < float_vars.size(); ++fi) fiv[ctx.vars()[float_vars[fi]].node_id] = box[fi];
        for (const auto& [c, v] : assumed) bdom[c] = {v, !v};
        ++processed;
        if (!contract_box(ctx, order, float_vars, ints, cond, fiv, bdom)) return false;
        for (size_t fi = 0; fi < float_vars.size(); ++fi) box[fi] = fiv[ctx.vars()[float_vars[fi]].node_id];
        leaf.box = std::move(box);
        leaf.assumed = std::move(assumed);
        leaf.vals.resize(values.size());
        leaf.score = 0.0;
        for (size_t i = 0; i < values.size(); ++i) {
            const FInterval& v = fiv[values[i]];
            leaf.vals[i] = v;
            const double wv = v.may_be_nan ? INFINITY : v.real_empty() ? 0.0 : v.hi - v.lo;
            leaf.score = std::max(leaf.score, std::isnan(wv) ? INFINITY : wv);
        }
        // The outermost undecided float select (the cone is children first).
        leaf.split_on = UINT32_MAX;
        for (size_t ri = order.size(); ri > 0; --ri) {
            const BVNode& n = nodes[order[ri - 1]];
            if (n.op == BVOp::Ite && (n.width == 32 || n.width == 64) && bdom[n.a].can_true && bdom[n.a].can_false) {
                leaf.split_on = n.a;
                break;
            }
        }
        return true;
    };
    std::priority_queue<Leaf> open;
    std::vector<Leaf> done;
    {
        Leaf root;
        if (eval(std::move(boxes.front()), {}, root)) open.push(std::move(root));
        boxes.clear();
    }
    auto t0 = std::chrono::steady_clock::now();
    while (!open.empty()) {
        const bool timed_out = opts.timeout_ms > 0 &&
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() >=
                static_cast<int64_t>(opts.timeout_ms);
        if (timed_out || processed + 2 > opts.max_boxes) break;
        Leaf top = open.top();
        open.pop();
        if (top.score > 0.0 && top.split_on != UINT32_MAX) {
            for (const bool v : {true, false}) {
                auto assumed = top.assumed;
                assumed.push_back({top.split_on, v});
                Leaf arm;
                if (eval(top.box, std::move(assumed), arm)) open.push(std::move(arm));
            }
            continue;
        }
        if (top.score == 0.0 || float_vars.empty() || width_of(top.box) <= opts.epsilon) {
            done.push_back(std::move(top));
            continue;
        }
        size_t d = 0;
        for (size_t fi = 1; fi < top.box.size(); ++fi) {
            if (top.box[fi].hi - top.box[fi].lo > top.box[d].hi - top.box[d].lo) d = fi;
        }
        const double mid = top.box[d].lo + 0.5 * (top.box[d].hi - top.box[d].lo);
        if (!(mid > top.box[d].lo && mid < top.box[d].hi)) {
            done.push_back(std::move(top));
            continue;
        }
        std::vector<FInterval> left = top.box, right = top.box;
        left[d].hi = mid;
        right[d].lo = mid;
        Leaf a, b;
        if (eval(std::move(left), top.assumed, a)) open.push(std::move(a));
        if (eval(std::move(right), top.assumed, b)) open.push(std::move(b));
    }
    while (!open.empty()) {
        done.push_back(open.top());
        open.pop();
    }
    for (const Leaf& leaf : done) {
        any_leaf = true;
        for (size_t i = 0; i < values.size(); ++i) joined[i] = iv_join(joined[i], leaf.vals[i]);
    }

    if (!any_leaf) return set_unreachable();
    return set_from(joined);
}

SolveOutcome solve_fp_icp(
    const BVContext& ctx,
    BVNodeId bad_cond,
    const FloatIcpOptions& opts
) {
    SolveOutcome out;
    const auto& nodes = ctx.nodes();
    if (bad_cond >= nodes.size()) return out;

    std::vector<BVNodeId> order;
    std::vector<uint32_t> float_vars;
    cone_of(ctx, {bad_cond}, order, float_vars);
    // Integer nodes are over-approximated (their ranges, never split), so an
    // integer variable in the cone does not stand in the way of a refutation.
    thread_local IntFacts ints;
    integer_ranges(ctx, order, opts.int_var_bounds, ints);

    // Seed root box from full range and tighten with initial contraction
    thread_local std::vector<FInterval> root_fiv;
    thread_local std::vector<BoolDom> root_bdom;
    reset_cone(root_fiv, nodes.size(), order, iv_all());
    reset_cone(root_bdom, nodes.size(), order, BoolDom{true, true});

    if (!contract_box(ctx, order, float_vars, ints, bad_cond, root_fiv, root_bdom) ||
        check_float_relational_unsat(ctx, bad_cond, false)) {
        // Soundly refuted over [-inf, +inf] + NaN!
        out.status = SolveOutcome::Unsat;
        return out;
    }

    bool all_finitely_bounded = !opts.allow_special_values;
    for (uint32_t vi : float_vars) {
        const FInterval& fv = root_fiv[ctx.vars()[vi].node_id];
        if (fv.may_be_nan || !std::isfinite(fv.lo) || !std::isfinite(fv.hi)) {
            all_finitely_bounded = false;
        }
    }

    // Clip unbounded dimensions to [default_lo, default_hi] for search
    struct Box {
        std::vector<FInterval> var_ivs;
        double max_width = 0.0;
    };

    auto measure_width = [&](const std::vector<FInterval>& v_ivs) -> double {
        double mw = 0.0;
        for (const auto& iv : v_ivs) {
            if (!iv.real_empty() && std::isfinite(iv.lo) && std::isfinite(iv.hi)) {
                mw = std::max(mw, iv.hi - iv.lo);
            }
        }
        return mw;
    };

    Box root_box;
    root_box.var_ivs.resize(float_vars.size());
    for (size_t fi = 0; fi < float_vars.size(); ++fi) {
        FInterval fv = root_fiv[ctx.vars()[float_vars[fi]].node_id];
        fv.lo = std::max(fv.lo, opts.default_lo);
        fv.hi = std::min(fv.hi, opts.default_hi);
        fv.may_be_nan = false;
        if (fv.real_empty()) {
            // Only NaN/outside default box remained -> cannot claim Unsat if unbounded
            return out;
        }
        root_box.var_ivs[fi] = fv;
    }
    root_box.max_width = measure_width(root_box.var_ivs);
    bool finite_no_nan_box = !opts.allow_special_values && std::isfinite(opts.default_lo) && std::isfinite(opts.default_hi);
    for (uint32_t vi = 0; vi < ctx.vars().size(); ++vi) {
        if (!ctx.vars()[vi].is_float) finite_no_nan_box = false;
    }
    if (check_float_relational_unsat(ctx, bad_cond, finite_no_nan_box)) {
        out.status = SolveOutcome::Unsat;
        return out;
    }

    // Collect top-level FEq nodes for residual-guided local search
    std::vector<std::pair<BVNodeId, BVNodeId>> eq_pairs;
    {
        std::vector<BVNodeId> stk = {bad_cond};
        while (!stk.empty()) {
            BVNodeId u = stk.back();
            stk.pop_back();
            const BVNode& n = nodes[u];
            if (n.op == BVOp::And && n.width == 1) {
                stk.push_back(n.a);
                stk.push_back(n.b);
            } else if (n.op == BVOp::FEq) {
                eq_pairs.push_back({n.a, n.b});
            }
        }
    }

    // Integer variables take a value inside their bounds (0 when it is).
    // Integers are never split, so the one assignment taken must meet the
    // conjuncts that hold no float: of opts.int_seed, 0 clamped into the
    // bounds, every integer at its upper bound and every one at its lower, the first that
    // does (`x * 4 + 1 < width` fails with width 0, holds with it at its top).
    std::vector<uint64_t> base_model(ctx.vars().size(), 0);
    {
        std::vector<BVNodeId> int_conjuncts;
        std::vector<BVNodeId> stk = {bad_cond};
        while (!stk.empty()) {
            const BVNodeId u = stk.back();
            stk.pop_back();
            const BVNode& n = nodes[u];
            if (n.op == BVOp::And && n.width == 1) {
                stk.push_back(n.a);
                stk.push_back(n.b);
                continue;
            }
            bool has_float = false;
            std::vector<BVNodeId> s2 = {u};
            std::vector<uint8_t> seen(nodes.size(), 0);
            while (!s2.empty() && !has_float) {
                const BVNodeId v = s2.back();
                s2.pop_back();
                if (v >= nodes.size() || seen[v]) continue;
                seen[v] = 1;
                const BVNode& m = nodes[v];
                if (m.op == BVOp::Var) {
                    has_float = ctx.vars()[static_cast<uint32_t>(m.imm)].is_float;
                    continue;
                }
                if (m.op == BVOp::Const) continue;
                s2.push_back(m.a);
                s2.push_back(m.b);
                s2.push_back(m.c);
            }
            if (!has_float) int_conjuncts.push_back(u);
        }
        std::vector<uint64_t> cand(ctx.vars().size(), 0);
        for (int pick = 0; pick < 4; ++pick) {
            std::fill(cand.begin(), cand.end(), 0);
            for (const auto& [vi, b] : opts.int_var_bounds) {
                if (vi >= cand.size()) continue;
                const int64_t v = pick <= 1 ? std::clamp<int64_t>(0, b.first, b.second) : pick == 2 ? b.second : b.first;
                cand[vi] = static_cast<uint64_t>(v) & width_mask(ctx.vars()[vi].width);
            }
            if (pick == 0) {
                if (opts.int_seed.empty()) continue;
                for (const auto& [vi, bits] : opts.int_seed) {
                    if (vi < cand.size() && !ctx.vars()[vi].is_float) cand[vi] = bits & width_mask(ctx.vars()[vi].width);
                }
            }
            bool ok = true;
            for (BVNodeId c : int_conjuncts) {
                if (ctx.eval_concrete(c, cand) == 0) { ok = false; break; }
            }
            if (pick == 1 || ok) base_model = cand;
            if (ok) break;
        }
    }
    auto test_point = [&](const std::vector<double>& pt, std::vector<uint64_t>& model_out) -> bool {
        model_out = base_model;
        for (size_t fi = 0; fi < float_vars.size(); ++fi) {
            uint32_t vi = float_vars[fi];
            model_out[vi] = double_to_bits(pt[fi], ctx.vars()[vi].width);
        }
        return ctx.eval_concrete(bad_cond, model_out) != 0;
    };

    auto try_sample_box = [&](const Box& bx, std::vector<uint64_t>& model_out) -> bool {
        const size_t k = float_vars.size();
        std::vector<double> pt(k, 0.0);
        // 1. Midpoint
        for (size_t i = 0; i < k; ++i) {
            pt[i] = 0.5 * (bx.var_ivs[i].lo + bx.var_ivs[i].hi);
        }
        if (test_point(pt, model_out)) return true;

        // 2. Zero clamped to box
        for (size_t i = 0; i < k; ++i) {
            pt[i] = std::clamp(0.0, bx.var_ivs[i].lo, bx.var_ivs[i].hi);
        }
        if (test_point(pt, model_out)) return true;

        // 3. Lower and upper corners
        for (size_t i = 0; i < k; ++i) pt[i] = bx.var_ivs[i].lo;
        if (test_point(pt, model_out)) return true;
        for (size_t i = 0; i < k; ++i) pt[i] = bx.var_ivs[i].hi;
        if (test_point(pt, model_out)) return true;

        // 3b. Single-ULP interior neighbors & NaN / IEEE-754 diagonal rounding probes
        for (size_t i = 0; i < k; ++i) {
            double orig = pt[i];
            if (bx.var_ivs[i].lo < bx.var_ivs[i].hi) {
                pt[i] = std::nextafter(bx.var_ivs[i].hi, bx.var_ivs[i].lo);
                if (test_point(pt, model_out)) return true;
                pt[i] = std::nextafter(bx.var_ivs[i].lo, bx.var_ivs[i].hi);
                if (test_point(pt, model_out)) return true;
            }
            if (bx.var_ivs[i].may_be_nan) {
                pt[i] = std::numeric_limits<double>::quiet_NaN();
                if (test_point(pt, model_out)) return true;
            }
            pt[i] = orig;
        }
        if (k >= 2 && k <= 4) {
            constexpr double kDiagVals[4] = {0.1, 0.3, 1.1, 3.0};
            constexpr double kFracVals[4] = {0.01, 0.08, 0.18, 0.3};
            for (double dval : kDiagVals) {
                for (double tval : kFracVals) {
                    for (size_t i = 0; i + 1 < k; ++i) {
                        pt[i] = std::clamp(dval, bx.var_ivs[i].lo, bx.var_ivs[i].hi);
                    }
                    pt[k - 1] = std::clamp(tval, bx.var_ivs[k - 1].lo, bx.var_ivs[k - 1].hi);
                    if (test_point(pt, model_out)) return true;
                }
            }
        }

        // 4. Residual-guided signed secant + ULP neighborhood search if there are FEq constraints
        if (!eq_pairs.empty() && k > 0) {
            for (size_t i = 0; i < k; ++i) pt[i] = 0.5 * (bx.var_ivs[i].lo + bx.var_ivs[i].hi);
            std::vector<uint64_t> tmp_model = base_model;
            std::vector<uint64_t> node_vals;
            auto eval_node_vals = [&](const std::vector<double>& p) {
                for (size_t i = 0; i < k; ++i) {
                    tmp_model[float_vars[i]] = double_to_bits(p[i], ctx.vars()[float_vars[i]].width);
                }
                ctx.evaluate_all(tmp_model, node_vals);
            };
            auto eval_total_abs = [&](const std::vector<double>& p) -> double {
                eval_node_vals(p);
                double sum = 0.0;
                for (auto [ea, eb] : eq_pairs) {
                    double da = bits_to_double(node_vals[ea], nodes[ea].width);
                    double db = bits_to_double(node_vals[eb], nodes[eb].width);
                    if (!std::isfinite(da) || !std::isfinite(db)) return 1e300;
                    sum += std::fabs(da - db);
                }
                return sum;
            };
            auto eval_signed_pair = [&](const std::vector<double>& p, size_t pair_idx, double& out_diff) -> bool {
                eval_node_vals(p);
                auto [ea, eb] = eq_pairs[pair_idx];
                double da = bits_to_double(node_vals[ea], nodes[ea].width);
                double db = bits_to_double(node_vals[eb], nodes[eb].width);
                if (!std::isfinite(da) || !std::isfinite(db)) return false;
                out_diff = da - db;
                return true;
            };
            double cur_res = eval_total_abs(pt);
            for (int iter = 0; iter < 10 && cur_res > 0.0; ++iter) {
                bool improved = false;
                for (size_t i = 0; i < k; ++i) {
                    double lo = bx.var_ivs[i].lo, hi = bx.var_ivs[i].hi;
                    if (!(lo < hi)) continue;
                    for (size_t pi = 0; pi < eq_pairs.size(); ++pi) {
                        double f0 = 0.0;
                        if (!eval_signed_pair(pt, pi, f0)) continue;
                        if (std::fabs(f0) == 0.0) continue;
                        double orig = pt[i];
                        double h = std::max(std::max(1.0, std::fabs(orig)) * 1e-8, (hi - lo) * 1e-6);
                        double x1 = std::clamp(orig + h, lo, hi);
                        if (x1 == orig) x1 = std::clamp(orig - h, lo, hi);
                        double dx = x1 - orig;
                        if (dx == 0.0) continue;
                        pt[i] = x1;
                        double f1 = 0.0;
                        bool ok1 = eval_signed_pair(pt, pi, f1);
                        pt[i] = orig;
                        if (!ok1) continue;
                        double slope = (f1 - f0) / dx;
                        if (std::fabs(slope) > 1e-30) {
                            double step = std::clamp(orig - f0 / slope, lo, hi);
                            pt[i] = step;
                            double r_step = eval_total_abs(pt);
                            if (r_step < cur_res) {
                                cur_res = r_step;
                                improved = true;
                                if (test_point(pt, model_out)) return true;
                                continue;
                            }
                            pt[i] = orig;
                        }
                    }
                }
                if (!improved) break;
            }
            for (size_t i = 0; i < k; ++i) {
                double lo = bx.var_ivs[i].lo, hi = bx.var_ivs[i].hi;
                if (!(lo < hi)) continue;
                double orig = pt[i];
                double up1 = std::min(hi, std::nextafter(orig, +INFINITY));
                double up2 = std::min(hi, std::nextafter(up1, +INFINITY));
                double dn1 = std::max(lo, std::nextafter(orig, -INFINITY));
                double dn2 = std::max(lo, std::nextafter(dn1, -INFINITY));
                for (double cand : {dn2, dn1, up1, up2}) {
                    pt[i] = cand;
                    if (test_point(pt, model_out)) return true;
                }
                pt[i] = orig;
            }
        }
        return false;
    };

    auto t0 = std::chrono::steady_clock::now();
    auto cmp_box = [](const Box& a, const Box& b) { return a.max_width < b.max_width; };
    std::priority_queue<Box, std::vector<Box>, decltype(cmp_box)> pq(cmp_box);
    pq.push(std::move(root_box));

    uint32_t processed = 0;
    bool has_unresolved = false;

    thread_local std::vector<FInterval> fiv;
    thread_local std::vector<BoolDom> bdom;

    while (!pq.empty()) {
        if (processed >= opts.max_boxes) {
            has_unresolved = true;
            break;
        }
        if (opts.timeout_ms > 0) {
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            if (elapsed >= static_cast<int64_t>(opts.timeout_ms)) {
                has_unresolved = true;
                break;
            }
        }

        Box cur = pq.top();
        pq.pop();
        ++processed;

        reset_cone(fiv, nodes.size(), order, iv_all());
        reset_cone(bdom, nodes.size(), order, BoolDom{true, true});
        for (size_t fi = 0; fi < float_vars.size(); ++fi) {
            fiv[ctx.vars()[float_vars[fi]].node_id] = cur.var_ivs[fi];
        }

        if (!contract_box(ctx, order, float_vars, ints, bad_cond, fiv, bdom)) {
            continue;
        }

        Box contracted;
        contracted.var_ivs.resize(float_vars.size());
        for (size_t fi = 0; fi < float_vars.size(); ++fi) {
            contracted.var_ivs[fi] = fiv[ctx.vars()[float_vars[fi]].node_id];
        }
        contracted.max_width = measure_width(contracted.var_ivs);

        if (try_sample_box(contracted, out.model)) {
            out.status = SolveOutcome::Sat;
            return out;
        }

        if (contracted.max_width <= opts.epsilon || float_vars.empty()) {
            has_unresolved = true;
            continue;
        }

        // Split widest float dimension
        size_t split_dim = 0;
        double best_w = -1.0;
        for (size_t fi = 0; fi < float_vars.size(); ++fi) {
            double w_d = contracted.var_ivs[fi].hi - contracted.var_ivs[fi].lo;
            if (w_d > best_w) {
                best_w = w_d;
                split_dim = fi;
            }
        }
        double lo = contracted.var_ivs[split_dim].lo;
        double hi = contracted.var_ivs[split_dim].hi;
        double mid = lo + 0.5 * (hi - lo);
        if (!(mid > lo && mid < hi)) {
            has_unresolved = true;
            continue;
        }

        Box left_b = contracted;
        left_b.var_ivs[split_dim].hi = mid;
        left_b.max_width = measure_width(left_b.var_ivs);
        Box right_b = contracted;
        right_b.var_ivs[split_dim].lo = mid;
        right_b.max_width = measure_width(right_b.var_ivs);
        pq.push(std::move(left_b));
        pq.push(std::move(right_b));
    }

    if (!has_unresolved && all_finitely_bounded) {
        out.status = SolveOutcome::Unsat;
    } else {
        out.status = SolveOutcome::Unknown;
    }
    return out;
}

} // namespace brass::verify
