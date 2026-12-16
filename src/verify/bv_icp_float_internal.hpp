#pragma once

#include <brass/verify/bv_fp_deriv.hpp>
#include <brass/verify/bv_icp_float.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace brass::verify::icp_detail {

using FInterval = FpDerivInterval;

struct BoolDom {
    bool can_true = true;
    bool can_false = true;
    bool empty() const noexcept { return !can_true && !can_false; }
};

// A signed range of an integer node, in its own width.
struct IRange {
    int64_t lo = INT64_MIN;
    int64_t hi = INT64_MAX;
};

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

inline double bits_to_double(uint64_t bits, uint32_t w) noexcept {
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

inline uint64_t double_to_bits(double v, uint32_t w) noexcept {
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

inline FInterval iv_empty() noexcept { return {1.0, -1.0, false}; }
inline FInterval iv_all() noexcept { return {-INFINITY, +INFINITY, true}; }

inline FInterval iv_join(const FInterval& a, const FInterval& b) noexcept {
    if (a.real_empty() && b.real_empty()) return {1.0, -1.0, a.may_be_nan || b.may_be_nan};
    if (a.real_empty()) return {b.lo, b.hi, a.may_be_nan || b.may_be_nan};
    if (b.real_empty()) return {a.lo, a.hi, a.may_be_nan || b.may_be_nan};
    return {std::min(a.lo, b.lo), std::max(a.hi, b.hi), a.may_be_nan || b.may_be_nan};
}

// The per-node state of a query lives in vectors indexed by node id, reused
// across queries (a context grows to hundreds of thousands of nodes; a query
// reads only its cone), so only the cone's entries are reset.
template <class T>
inline void reset_cone(std::vector<T>& v, size_t n, const std::vector<BVNodeId>& order, const T& value) {
    if (v.size() < n) v.resize(n, value);
    for (BVNodeId id : order) v[id] = value;
    if (!v.empty()) v[0] = value;
}

bool contract_box(
    const BVContext& ctx,
    const std::vector<BVNodeId>& order,
    const std::vector<uint32_t>& float_vars,
    const IntFacts& ints,
    BVNodeId root,
    std::vector<FInterval>& fiv,
    std::vector<BoolDom>& bdom
);

} // namespace brass::verify::icp_detail
