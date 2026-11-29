// Ring normalization: proves a == b for terms equal as polynomials over
// Z / 2^w. Fixed-width +, -, *, negation, bitwise not (-x - 1) and shifts left
// by a constant (x * 2^k) are the operations of that commutative ring, so two
// terms built from them over the same leaves (any other node, compared by its
// interned id) are equal for every input exactly when their normal forms
// match. Distributivity and reassociation identities, which a bit-blasted
// multiplier circuit cannot prove inside a conflict budget, normalize here in
// microseconds. Only ever proves; a mismatch says nothing (leaves may still
// be related).

#include "bv_solver.hpp"

#include <algorithm>
#include <iterator>
#include <map>
#include <unordered_map>
#include <vector>

namespace brass::verify {

namespace {

using Monomial = std::vector<BVNodeId>;  // sorted leaf ids, with repeats
using Poly = std::map<Monomial, uint64_t>;

constexpr size_t kMaxTerms = 256;
constexpr size_t kMaxDegree = 8;

struct RingNormalizer {
    const BVContext& ctx;
    uint32_t w;
    uint64_t mask;
    std::unordered_map<BVNodeId, Poly> memo;
    bool overflow = false;

    void add_term(Poly& p, const Monomial& m, uint64_t c) {
        c &= mask;
        if (c == 0) return;
        auto [it, inserted] = p.emplace(m, c);
        if (!inserted) {
            it->second = (it->second + c) & mask;
            if (it->second == 0) p.erase(it);
        }
        if (p.size() > kMaxTerms) overflow = true;
    }

    Poly leaf(BVNodeId id) {
        Poly p;
        p.emplace(Monomial{id}, 1);
        return p;
    }

    Poly scale(const Poly& p, uint64_t k) {
        Poly r;
        for (const auto& [m, c] : p) add_term(r, m, c * k);
        return r;
    }

    Poly mul(const Poly& a, const Poly& b) {
        Poly r;
        if (a.size() * b.size() > kMaxTerms * 4) {
            overflow = true;
            return r;
        }
        for (const auto& [ma, ca] : a) {
            for (const auto& [mb, cb] : b) {
                if (ma.size() + mb.size() > kMaxDegree) {
                    overflow = true;
                    return r;
                }
                Monomial m;
                m.reserve(ma.size() + mb.size());
                std::merge(ma.begin(), ma.end(), mb.begin(), mb.end(), std::back_inserter(m));
                add_term(r, m, ca * cb);
                if (overflow) return r;
            }
        }
        return r;
    }

    const Poly& norm(BVNodeId id) {
        if (auto it = memo.find(id); it != memo.end()) return it->second;
        Poly p = build(id);
        return memo.emplace(id, std::move(p)).first->second;
    }

    Poly build(BVNodeId id) {
        if (overflow) return {};
        const BVNode& n = ctx.nodes()[id];
        if (n.width != w) return leaf(id);
        auto same_width = [&](BVNodeId c) { return ctx.nodes()[c].width == w; };
        switch (n.op) {
        case BVOp::Const: {
            Poly p;
            add_term(p, {}, n.imm);
            return p;
        }
        case BVOp::Add:
        case BVOp::Sub: {
            if (!same_width(n.a) || !same_width(n.b)) return leaf(id);
            Poly p = norm(n.a);
            const uint64_t sign = n.op == BVOp::Add ? 1 : mask;  // mask == -1 mod 2^w
            for (const auto& [m, c] : norm(n.b)) add_term(p, m, c * sign);
            return p;
        }
        case BVOp::Neg:
            if (!same_width(n.a)) return leaf(id);
            return scale(norm(n.a), mask);
        case BVOp::Not: {
            if (!same_width(n.a)) return leaf(id);
            Poly p = scale(norm(n.a), mask);
            add_term(p, {}, mask);
            return p;
        }
        case BVOp::Mul:
            if (!same_width(n.a) || !same_width(n.b)) return leaf(id);
            return mul(norm(n.a), norm(n.b));
        case BVOp::Shl: {
            const BVNode& k = ctx.nodes()[n.b];
            if (!same_width(n.a) || k.op != BVOp::Const) return leaf(id);
            if (k.imm >= w) return {};
            return scale(norm(n.a), 1ULL << k.imm);
        }
        default:
            return leaf(id);
        }
    }
};

}  // namespace

bool ring_proves_equal(const BVContext& ctx, BVNodeId a, BVNodeId b) {
    if (a == b) return true;
    const uint32_t w = ctx.width(a);
    if (w == 0 || w > 64 || ctx.width(b) != w) return false;
    RingNormalizer rn{ctx, w, width_mask(w), {}, false};
    Poly diff = rn.norm(a);
    if (rn.overflow) return false;
    for (const auto& [m, c] : rn.norm(b)) rn.add_term(diff, m, c * rn.mask);
    return !rn.overflow && diff.empty();
}

}  // namespace brass::verify
