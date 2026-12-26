#include "linear_form.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <iterator>

namespace brass::verify::detail {

namespace {

constexpr size_t kMaxMonos = 2048;
constexpr int64_t kExact = int64_t{1} << 53;

} // namespace

LinearForm::Sum LinearForm::number(uint64_t c, uint32_t width) {
    c &= width_mask(width);
    return c ? Sum{{Mono{}, c}} : Sum{};
}

void LinearForm::add(Sum& to, const Sum& from, uint64_t times, uint32_t width) {
    for (const auto& [m, c] : from) {
        uint64_t& slot = to[m];
        slot = (slot + c * times) & width_mask(width);
        if (slot == 0) to.erase(m);
    }
}

// One side of each pair of monomials must be guards alone.
std::optional<LinearForm::Sum> LinearForm::product(const Sum& a, const Sum& b, uint32_t width) const {
    if (a.size() * b.size() > kMaxMonos) return std::nullopt;
    Sum out;
    for (const auto& [ma, ca] : a) {
        for (const auto& [mb, cb] : b) {
            if (ma.atom != UINT32_MAX && mb.atom != UINT32_MAX) return std::nullopt;
            Mono m;
            m.atom = ma.atom != UINT32_MAX ? ma.atom : mb.atom;
            std::set_union(ma.guards.begin(), ma.guards.end(), mb.guards.begin(), mb.guards.end(), std::back_inserter(m.guards));
            add(out, Sum{{std::move(m), 1}}, ca * cb, width);
        }
    }
    return out;
}

bool LinearForm::holds(BVNodeId cond) {
    if (is_const_one(ctx_, cond)) return true;
    if (auto it = holds_.find(cond); it != holds_.end()) return it->second;
    // A product of two terms is hard for the solver and seldom matters but
    // for its size: first with a number of that size in its place.
    bool r = false;
    BVNodeId easier = cond;
    BVNodeId sized = domain_;
    for (const BVNodeId m : products(cond)) {
        const int k = bits(ctx_.nodes()[m].a) + bits(ctx_.nodes()[m].b);
        if (k > 62) continue;
        const BVNodeId q = ctx_.make_var("product", 64, false);
        const BVNodeId most = ctx_.make_const(uint64_t{1} << k, 64);
        std::unordered_map<BVNodeId, BVNodeId> memo;
        easier = substitute_node(ctx_, easier, m, q, memo);
        sized = bv_and(ctx_, sized, ctx_.make_binary(BVOp::Sle, q, most, 1));
        sized = bv_and(ctx_, sized, ctx_.make_binary(BVOp::Sge, q, ctx_.make_unary(BVOp::Neg, most, 64), 1));
    }
    if (easier != cond) r = is_unsat_decomposed(ctx_, sized, ctx_.make_unary(BVOp::Not, easier, 1), max_conflicts_);
    if (!r) r = is_unsat_decomposed(ctx_, domain_, ctx_.make_unary(BVOp::Not, cond, 1), max_conflicts_);
    holds_[cond] = r;
    return r;
}

// The 64-bit products of two unknowns in a term.
std::vector<BVNodeId> LinearForm::products(BVNodeId n) const {
    std::vector<BVNodeId> nodes, out;
    std::vector<uint32_t> vars;
    ctx_.compute_cone(n, nodes, vars);
    for (const BVNodeId x : nodes) {
        const BVNode& d = ctx_.nodes()[x];
        if (d.op == BVOp::Mul && d.width == 64 && ctx_.nodes()[d.a].op != BVOp::Const && ctx_.nodes()[d.b].op != BVOp::Const) out.push_back(x);
    }
    return out;
}

// A k with |x| <= 2^k, or 64.
int LinearForm::bits(BVNodeId x) {
    if (auto it = bits_.find(x); it != bits_.end()) return it->second;
    auto fits = [&](int k) {
        const BVInterval& i = ctx_.interval(x);
        const int64_t m = int64_t{1} << k;
        return (i.smin >= -m && i.smax <= m) ||
               is_unsat_decomposed(ctx_, domain_, bv_or(ctx_, ctx_.make_binary(BVOp::Slt, x, ctx_.make_const(static_cast<uint64_t>(-m), 64), 1),
                                                        ctx_.make_binary(BVOp::Sgt, x, ctx_.make_const(static_cast<uint64_t>(m), 64), 1)),
                                   std::min(max_conflicts_, 2000u));
    };
    int r = 64;
    if (fits(53)) {
        int lo = 0;
        for (r = 53; lo < r;) {
            const int mid = (lo + r) / 2;
            if (fits(mid)) r = mid;
            else lo = mid + 1;
        }
    }
    bits_[x] = r;
    return r;
}

BVNodeId LinearForm::ext(BVNodeId n, bool is_signed, uint32_t width) {
    const uint32_t by = width - ctx_.width(n);
    return is_signed ? ctx_.make_sext(n, by) : ctx_.make_zext(n, by);
}

std::optional<LinearForm::Sum> LinearForm::choose(BVNodeId c, const std::optional<Sum>& t, const std::optional<Sum>& f,
                                                  uint32_t width) {
    const auto p = condition(c);
    if (!p || !t || !f) return std::nullopt;
    Sum diff = *t;
    add(diff, *f, ~uint64_t{0}, width);
    auto r = product(*p, diff, width);
    if (r) add(*r, *f, 1, width);
    return r;
}

// A condition as a polynomial in the comparisons it is made of, over numbers
// of 64 bits (so of any width below).
std::optional<LinearForm::Sum> LinearForm::condition(BVNodeId n) {
    if (auto it = conds_.find(n); it != conds_.end()) return it->second;
    const BVNode d = ctx_.nodes()[n];
    std::optional<Sum> r;
    auto one_minus = [&](const std::optional<Sum>& x) -> std::optional<Sum> {
        if (!x) return std::nullopt;
        Sum s = number(1, 64);
        add(s, *x, ~uint64_t{0}, 64);
        return s;
    };
    auto guard = [&](BVNodeId c) -> std::optional<Sum> {
        if (ctx_.nodes()[c].op == BVOp::Const) return number(ctx_.nodes()[c].imm, 64);
        return Sum{{Mono{{c}, UINT32_MAX}, 1}};
    };
    auto two = [&](uint64_t both) -> std::optional<Sum> {  // a + b + both * ab
        const auto a = condition(d.a), b = condition(d.b);
        if (!a || !b) return std::nullopt;
        auto ab = product(*a, *b, 64);
        if (!ab) return std::nullopt;
        Sum s = *a;
        add(s, *b, 1, 64);
        add(s, *ab, both, 64);
        return s;
    };
    // a < b; with the sign bits of both flipped, a signed compare is the
    // unsigned one.
    auto less = [&](BVNodeId a, BVNodeId b, bool is_signed) {
        const uint32_t w = ctx_.width(a);
        const uint64_t top = uint64_t{1} << (w - 1);
        auto is_flipped = [&](BVNodeId x) {
            const BVNode& xn = ctx_.nodes()[x];
            return xn.op == BVOp::Xor && ((ctx_.nodes()[xn.b].op == BVOp::Const && ctx_.nodes()[xn.b].imm == top) ||
                                          (ctx_.nodes()[xn.a].op == BVOp::Const && ctx_.nodes()[xn.a].imm == top));
        };
        if (is_flipped(a) || is_flipped(b)) {
            const BVNodeId t = ctx_.make_const(top, w);
            a = ctx_.make_binary(BVOp::Xor, a, t, w);
            b = ctx_.make_binary(BVOp::Xor, b, t, w);
            is_signed = !is_signed;
        }
        return guard(ctx_.make_binary(is_signed ? BVOp::Slt : BVOp::Ult, a, b, 1));
    };
    switch (d.op) {
        case BVOp::Const: r = number(d.imm, 64); break;
        case BVOp::Not: r = one_minus(condition(d.a)); break;
        case BVOp::And: {
            const auto a = condition(d.a), b = condition(d.b);
            if (a && b) r = product(*a, *b, 64);
            break;
        }
        case BVOp::Or: r = two(~uint64_t{0}); break;
        case BVOp::Xor: r = two(~uint64_t{1}); break;
        case BVOp::Ite: r = choose(d.a, condition(d.b), condition(d.c), 64); break;
        case BVOp::Extract: r = mask(d.a); break;  // any bit of a mask is its condition
        case BVOp::Eq: r = guard(n); break;
        case BVOp::Ne: r = one_minus(guard(ctx_.make_binary(BVOp::Eq, d.a, d.b, 1))); break;
        case BVOp::Slt: r = less(d.a, d.b, true); break;
        case BVOp::Sgt: r = less(d.b, d.a, true); break;
        case BVOp::Sge: r = one_minus(less(d.a, d.b, true)); break;
        case BVOp::Sle: r = one_minus(less(d.b, d.a, true)); break;
        case BVOp::Ult: r = less(d.a, d.b, false); break;
        case BVOp::Ugt: r = less(d.b, d.a, false); break;
        case BVOp::Uge: r = one_minus(less(d.a, d.b, false)); break;
        case BVOp::Ule: r = one_minus(less(d.b, d.a, false)); break;
        default: break;
    }
    if (!r) r = guard(n);
    conds_[n] = r;
    return r;
}

// The condition under which `n` is all ones, when it is all ones or zero.
std::optional<LinearForm::Sum> LinearForm::mask(BVNodeId n) {
    const BVNode d = ctx_.nodes()[n];
    if (d.width == 1) return condition(n);
    switch (d.op) {
        case BVOp::Const:
            if (d.imm == 0) return Sum{};
            if (d.imm == width_mask(d.width)) return number(1, 64);
            return std::nullopt;
        case BVOp::SExt: return mask(d.a);
        case BVOp::Ite: {
            const auto t = mask(d.b);
            const auto f = t ? mask(d.c) : std::nullopt;
            return f ? choose(d.a, t, f, 64) : std::nullopt;
        }
        case BVOp::Not: {
            const auto a = mask(d.a);
            if (!a) return std::nullopt;
            Sum s = number(1, 64);
            add(s, *a, ~uint64_t{0}, 64);
            return s;
        }
        case BVOp::And: case BVOp::Or: case BVOp::Xor: {
            const auto a = mask(d.a);
            const auto b = a ? mask(d.b) : std::nullopt;
            auto ab = b ? product(*a, *b, 64) : std::nullopt;
            if (!ab || d.op == BVOp::And) return ab;
            Sum s = *a;
            add(s, *b, 1, 64);
            add(s, *ab, d.op == BVOp::Or ? ~uint64_t{0} : ~uint64_t{1}, 64);
            return s;
        }
        default: return std::nullopt;
    }
}

std::optional<LinearForm::Sum> LinearForm::extended(BVNodeId n, bool is_signed, uint32_t width) {
    const BVNode d = ctx_.nodes()[n];
    const uint32_t w = d.width;
    if (w == width) return sum(n);
    if (w == 1) {
        auto c = condition(n);
        if (!c) return std::nullopt;
        Sum s;
        add(s, *c, is_signed ? ~uint64_t{0} : 1, width);
        return s;
    }
    const uint64_t top = uint64_t{1} << (w - 1);
    switch (d.op) {
        case BVOp::Const:
            return number(is_signed ? static_cast<uint64_t>(sign_extend_bits(d.imm, w)) : d.imm, width);
        case BVOp::ZExt: return extended(d.a, false, width);
        case BVOp::SExt:
            if (is_signed) return extended(d.a, true, width);
            break;
        case BVOp::Ite: return choose(d.a, extended(d.b, is_signed, width), extended(d.c, is_signed, width), width);
        case BVOp::And:
            for (const auto& [m, x] : {std::pair{d.a, d.b}, std::pair{d.b, d.a}}) {
                const auto c = mask(m);
                const auto v = c ? extended(x, is_signed, width) : std::nullopt;
                if (v) return product(*c, *v, width);
            }
            break;
        case BVOp::Xor:
            for (const auto& [m, x] : {std::pair{d.a, d.b}, std::pair{d.b, d.a}}) {
                if (ctx_.nodes()[m].op != BVOp::Const || ctx_.nodes()[m].imm != top) continue;
                auto v = extended(x, !is_signed, width);
                if (v) add(*v, number(top, width), is_signed ? ~uint64_t{0} : 1, width);
                return v;
            }
            break;
        case BVOp::Add:
        case BVOp::Sub: {
            const BVNodeId whole = ext(n, is_signed, width);
            // Either operand of an unsigned one may be a negative number.
            for (const auto& [first, second] : {std::pair{is_signed, is_signed}, std::pair{is_signed, true}, std::pair{true, true}}) {
                if (is_signed && !(first == is_signed && second == is_signed)) break;
                const BVNodeId parts = ctx_.make_binary(d.op, ext(d.a, first, width), ext(d.b, second, width), width);
                if (whole != parts && !holds(ctx_.make_binary(BVOp::Eq, whole, parts, 1))) continue;
                auto a = extended(d.a, first, width);
                const auto b = a ? extended(d.b, second, width) : std::nullopt;
                if (!b) return std::nullopt;
                add(*a, *b, d.op == BVOp::Add ? 1 : ~uint64_t{0}, width);
                return a;
            }
            break;
        }
        case BVOp::Extract:  // the low half of a number that fits in it
            if (ctx_.width(d.a) == width && ctx_.make_extract(d.a, w - 1, 0) == n &&
                holds(ctx_.make_binary(BVOp::Eq, ext(n, is_signed, width), d.a, 1))) {
                return sum(d.a);
            }
            break;
        default: break;
    }
    if (is_signed && holds(ctx_.make_binary(BVOp::Sge, n, ctx_.make_const(0, w), 1))) is_signed = false;
    const BVNodeId e = ext(n, is_signed, width);
    const BVOp op = ctx_.nodes()[e].op;
    // The context may have moved the extension inwards.
    return op == BVOp::ZExt || op == BVOp::SExt || op == BVOp::And ? atom(e) : sum(e);
}

std::optional<LinearForm::Sum> LinearForm::sum(BVNodeId n) {
    if (auto it = sums_.find(n); it != sums_.end()) return it->second;
    sums_[n] = atom(n);  // what a term met again inside itself is
    auto r = compute(n);
    if (r && r->size() > kMaxMonos) r.reset();
    sums_[n] = r;
    return r;
}

std::optional<LinearForm::Sum> LinearForm::compute(BVNodeId n) {
    const BVNode d = ctx_.nodes()[n];
    const uint32_t w = d.width;
    auto constant = [&](BVNodeId x) { return ctx_.nodes()[x].op == BVOp::Const; };
    switch (d.op) {
        case BVOp::Const: return number(d.imm, w);
        case BVOp::Add:
        case BVOp::Sub: {
            auto a = sum(d.a);
            const auto b = sum(d.b);
            if (!a || !b) return std::nullopt;
            add(*a, *b, d.op == BVOp::Add ? 1 : ~uint64_t{0}, w);
            return a;
        }
        case BVOp::Neg: {
            const auto a = sum(d.a);
            if (!a) return std::nullopt;
            Sum s;
            add(s, *a, ~uint64_t{0}, w);
            return s;
        }
        case BVOp::Mul:
        case BVOp::Shl: {
            if (!constant(d.b) && !(d.op == BVOp::Mul && constant(d.a))) break;
            const BVNodeId by = constant(d.b) ? d.b : d.a;
            const uint64_t c = ctx_.nodes()[by].imm;
            if (d.op == BVOp::Shl && c >= w) break;
            const auto a = sum(by == d.b ? d.a : d.b);
            if (!a) return std::nullopt;
            Sum s;
            add(s, *a, d.op == BVOp::Shl ? uint64_t{1} << c : c, w);
            return s;
        }
        case BVOp::Ite: return choose(d.a, sum(d.b), sum(d.c), w);
        case BVOp::ZExt: return extended(d.a, false, w);
        case BVOp::SExt: return extended(d.a, true, w);
        case BVOp::And:
            for (const auto& [m, x] : {std::pair{d.a, d.b}, std::pair{d.b, d.a}}) {
                const auto c = mask(m);
                const auto v = c ? sum(x) : std::nullopt;
                if (v) return product(*c, *v, w);
            }
            break;
        case BVOp::LShr:
        case BVOp::AShr:
            if (w == 64 && constant(d.b) && ctx_.nodes()[d.b].imm == 32) {
                const BVNode up = ctx_.nodes()[d.a];
                const bool back = up.op == BVOp::Shl && constant(up.b) && ctx_.nodes()[up.b].imm == 32;
                return extended(back ? ctx_.make_extract(up.a, 31, 0) : ctx_.make_extract(d.a, 63, 32), d.op == BVOp::AShr, 64);
            }
            break;
        case BVOp::Concat: {
            const uint32_t lw = ctx_.width(d.b);
            auto lo = w <= 64 ? extended(d.b, false, w) : std::nullopt;
            const auto hi = lo ? extended(d.a, false, w) : std::nullopt;
            if (!hi) break;
            add(*lo, *hi, uint64_t{1} << lw, w);
            return lo;
        }
        default: break;
    }
    // A 64-bit term that is one of its halves extended.
    if (w == 64 && d.op != BVOp::Var) {
        const BVNodeId lo = ctx_.make_extract(n, 31, 0);
        const BVNodeId hi = ctx_.make_extract(n, 63, 32);
        if (is_const_zero(ctx_, hi)) {
            const auto r = ctx_.make_zext(lo, 32);
            if (r != n || ctx_.nodes()[lo].op != BVOp::Extract) return extended(lo, false, 64);
        }
    }
    return atom(n);
}

BVNodeId LinearForm::node_of(const Sum& s, uint32_t width) {
    BVNodeId out = ctx_.make_const(0, width);
    for (const auto& [m, c] : s) {
        BVNodeId v = ctx_.make_const(c, width);
        if (m.atom != UINT32_MAX) v = c == 1 ? m.atom : ctx_.make_binary(BVOp::Mul, m.atom, v, width);
        for (BVNodeId g : m.guards) v = ctx_.make_ite(g, v, ctx_.make_const(0, width));
        out = ctx_.make_binary(BVOp::Add, out, v, width);
    }
    return out;
}

bool LinearForm::equal_ints(BVNodeId a, BVNodeId b) {
    const uint32_t w = ctx_.width(a);
    const auto sa = sum(a), sb = sum(b);
    if (!sa || !sb) return holds(ctx_.make_binary(BVOp::Eq, a, b, 1));
    Sum diff = *sa;
    add(diff, *sb, ~uint64_t{0}, w);
    // The domain may settle conditions one side does not ask about.
    for (size_t round = 0; round < 32; ++round) {
        BVNodeId settled = UINT32_MAX;
        bool is_true = false;
        for (const auto& [m, c] : diff) {
            for (BVNodeId g : m.guards) {
                is_true = holds(g);
                if (is_true || holds(ctx_.make_unary(BVOp::Not, g, 1))) { settled = g; break; }
            }
            if (settled != UINT32_MAX) break;
        }
        if (settled == UINT32_MAX) break;
        Sum rest;
        for (const auto& [m, c] : diff) {
            Mono n = m;
            const auto at = std::find(n.guards.begin(), n.guards.end(), settled);
            if (at != n.guards.end()) {
                if (!is_true) continue;
                n.guards.erase(at);
            }
            add(rest, Sum{{std::move(n), 1}}, c, w);
        }
        diff = std::move(rest);
    }
    if (diff.size() == 1 && diff.begin()->first.atom == UINT32_MAX && diff.begin()->first.guards.empty()) return false;
    // What is the same on both sides is gone; the solver sees only the rest.
    return diff.empty() || holds(ctx_.make_binary(BVOp::Eq, node_of(diff, w), ctx_.make_const(0, w), 1));
}

bool LinearForm::within_exact(BVNodeId n) {
    const BVInterval& iv = ctx_.interval(n);
    if (iv.smin >= -kExact && iv.smax <= kExact) return true;
    const BVNodeId lo = ctx_.make_const(static_cast<uint64_t>(-kExact), 64);
    const BVNodeId hi = ctx_.make_const(static_cast<uint64_t>(kExact), 64);
    return holds(bv_and(ctx_, ctx_.make_binary(BVOp::Sge, n, lo, 1), ctx_.make_binary(BVOp::Sle, n, hi, 1)));
}

// Every integer of magnitude at most 2^53 is an f64, so a sum, difference or
// product of two such is exact when it is one too, and IEEE rounding returns
// it: +0 for a sum that cancels, and -0 only from a product or a negation,
// which `addend` is there for.
std::optional<BVNodeId> LinearForm::integer(BVNodeId n, bool addend) {
    const BVNode d = ctx_.nodes()[n];
    if (d.width != 64) return std::nullopt;
    auto exact = [&](BVNodeId x) -> std::optional<BVNodeId> {
        return within_exact(x) ? std::optional(x) : std::nullopt;
    };
    switch (d.op) {
        case BVOp::Const: {
            const double v = std::bit_cast<double>(d.imm);
            if (!std::isfinite(v) || v != std::trunc(v) || std::fabs(v) > static_cast<double>(kExact)) return std::nullopt;
            if (v == 0 && std::signbit(v) && !addend) return std::nullopt;
            return ctx_.make_const(static_cast<uint64_t>(static_cast<int64_t>(v)), 64);
        }
        case BVOp::SiToFp:
            return exact(ctx_.width(d.a) == 64 ? d.a : ctx_.make_sext(d.a, 64 - ctx_.width(d.a)));
        case BVOp::Ite: {
            const auto t = integer(d.b, addend);
            const auto f = t ? integer(d.c, addend) : std::nullopt;
            return f ? std::optional(ctx_.make_ite(d.a, *t, *f)) : std::nullopt;
        }
        case BVOp::FAdd:
        case BVOp::FSub: {
            auto a = integer(d.a, addend);
            auto b = a ? integer(d.b, true) : std::nullopt;
            if (!b && d.op == BVOp::FAdd) {
                b = integer(d.b, false);
                a = b ? integer(d.a, true) : std::nullopt;
            }
            if (!a || !b) return std::nullopt;
            return exact(ctx_.make_binary(d.op == BVOp::FAdd ? BVOp::Add : BVOp::Sub, *a, *b, 64));
        }
        case BVOp::FNeg: {
            const auto a = addend ? integer(d.a, true) : std::nullopt;
            return a ? std::optional(ctx_.make_unary(BVOp::Neg, *a, 64)) : std::nullopt;
        }
        case BVOp::FMul: {
            const auto a = addend ? integer(d.a, true) : std::nullopt;
            const auto b = a ? integer(d.b, true) : std::nullopt;
            if (!b) return std::nullopt;
            if (bits(*a) + bits(*b) > 53) return std::nullopt;
            return ctx_.make_binary(BVOp::Mul, *a, *b, 64);
        }
        default: return std::nullopt;
    }
}

bool LinearForm::equal(BVNodeId a, BVNodeId b) {
    if (a == b) return true;
    if (ctx_.width(a) != ctx_.width(b)) return false;
    auto is_fp = [&](BVNodeId n) {
        switch (ctx_.nodes()[n].op) {
            case BVOp::SiToFp: case BVOp::FAdd: case BVOp::FSub: case BVOp::FMul: case BVOp::FNeg: return true;
            default: return false;
        }
    };
    std::vector<BVNodeId> look = {a, b};
    bool fp = false;
    for (size_t i = 0; i < look.size() && i < 64; ++i) {
        const BVNode d = ctx_.nodes()[look[i]];
        if (is_fp(look[i])) fp = true;
        else if (d.op == BVOp::Ite) { look.push_back(d.b); look.push_back(d.c); }
    }
    if (fp) {
        // The domain may say it outright.
        std::vector<BVNodeId> conj = {domain_};
        while (!conj.empty()) {
            const BVNode d = ctx_.nodes()[conj.back()];
            conj.pop_back();
            if (d.op == BVOp::And) { conj.push_back(d.a); conj.push_back(d.b); }
            else if (d.op == BVOp::Eq && ((d.a == a && d.b == b) || (d.a == b && d.b == a))) return true;
        }
        const auto x = integer(a, false);
        const auto y = x ? integer(b, false) : std::nullopt;
        if (y) return equal_ints(*x, *y);
        return holds(ctx_.make_binary(BVOp::Eq, a, b, 1));
    }
    const uint32_t w = ctx_.width(a);
    if (w != 32 && w != 64) return holds(ctx_.make_binary(BVOp::Eq, a, b, 1));
    return equal_ints(a, b);
}

} // namespace brass::verify::detail
