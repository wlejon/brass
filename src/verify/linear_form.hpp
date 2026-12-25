#pragma once

#include "mir_loop_equiv_internal.hpp"
#include <cstdint>
#include <map>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

// A normal form for the sums a loop rewrite rearranges, in which two terms
// that add up the same things in another order, another grouping, or lanes of
// another width are the same term, without a SAT search over their adders.
//
// A term of width w is written as a sum modulo 2^w of coefficient * atom *
// [guards], each guard a condition that is 1 or 0. Choices, masks (all ones
// where a condition holds), sign flips and both extensions become arithmetic
// over these. A step that holds only under the domain (an extension of a sum
// that does not wrap) is taken after asking the solver.
namespace brass::verify::detail {

class LinearForm {
public:
    struct Mono {
        std::vector<BVNodeId> guards;  // sorted, each once
        BVNodeId atom = UINT32_MAX;    // UINT32_MAX: the number one
        bool operator<(const Mono& o) const { return atom != o.atom ? atom < o.atom : guards < o.guards; }
    };
    using Sum = std::map<Mono, uint64_t>;

    LinearForm(BVContext& ctx, BVNodeId domain, uint32_t max_conflicts)
        : ctx_(ctx), domain_(domain), max_conflicts_(max_conflicts) {}

    // Whether `a` and `b` are the same bits wherever the domain holds. An f64
    // that is a sum of integers no partial sum of which passes 2^53 is
    // compared as that integer.
    bool equal(BVNodeId a, BVNodeId b);

    // Whether `cond` holds wherever the domain does.
    bool holds(BVNodeId cond);

private:
    std::optional<Sum> sum(BVNodeId n);
    std::optional<Sum> compute(BVNodeId n);
    std::optional<Sum> extended(BVNodeId n, bool is_signed, uint32_t width);
    std::optional<Sum> condition(BVNodeId n);
    std::optional<Sum> mask(BVNodeId n);
    std::optional<Sum> choose(BVNodeId c, const std::optional<Sum>& t, const std::optional<Sum>& f, uint32_t width);
    std::optional<Sum> product(const Sum& a, const Sum& b, uint32_t width) const;
    Sum atom(BVNodeId n) const { return {{Mono{{}, n}, 1}}; }
    static Sum number(uint64_t c, uint32_t width);
    static void add(Sum& to, const Sum& from, uint64_t times, uint32_t width);
    BVNodeId node_of(const Sum& s, uint32_t width);
    BVNodeId ext(BVNodeId n, bool is_signed, uint32_t width);
    bool equal_ints(BVNodeId a, BVNodeId b);

    // The integer (64 bits) an f64 term is, exactly. `addend` admits -0 for
    // 0, which is the same thing to add to a sum that is not -0.
    std::optional<BVNodeId> integer(BVNodeId n, bool addend);
    bool within_exact(BVNodeId n);
    std::vector<BVNodeId> products(BVNodeId n) const;
    int bits(BVNodeId x);

    BVContext& ctx_;
    BVNodeId domain_;
    uint32_t max_conflicts_;
    std::unordered_map<BVNodeId, std::optional<Sum>> sums_;
    std::unordered_map<BVNodeId, std::optional<Sum>> conds_;
    std::unordered_map<BVNodeId, bool> holds_;
    std::unordered_map<BVNodeId, int> bits_;
};

} // namespace brass::verify::detail
