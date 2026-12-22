#include "bv_blast_fp_int.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace brass::verify::fp_blast_detail {

namespace {

std::vector<Lit> sext_lits(const std::vector<Lit>& src, size_t w) {
    std::vector<Lit> r(w);
    for (size_t i = 0; i < w; ++i) r[i] = (i < src.size()) ? src[i] : src.back();
    return r;
}

Lit blast_eq_const_bits(CDCLSolver& sat, const std::vector<Lit>& b, size_t lo, size_t len, uint64_t val) {
    Lit acc = sat.true_lit();
    for (size_t i = 0; i < len; ++i) {
        Lit bit = b[lo + i];
        acc = sat.mk_and(acc, ((val >> i) & 1ULL) ? bit : CDCLSolver::neg(bit));
    }
    return acc;
}

Lit blast_ult_const_bits(CDCLSolver& sat, const std::vector<Lit>& b, size_t lo, size_t len, uint64_t c) {
    Lit carry = sat.true_lit();
    for (size_t i = 0; i < len; ++i) {
        Lit ai = b[lo + i];
        Lit nbi = ((c >> i) & 1ULL) ? sat.false_lit() : sat.true_lit();
        Lit axb = sat.mk_xor(ai, nbi);
        Lit ab = sat.mk_and(ai, nbi);
        Lit c_axb = sat.mk_and(carry, axb);
        carry = sat.mk_or(ab, c_axb);
    }
    return CDCLSolver::neg(carry);
}

Lit is_f64_exp_all_ones(CDCLSolver& sat, const std::vector<Lit>& b) {
    Lit acc = sat.true_lit();
    for (uint32_t i = 52; i < 63; ++i) acc = sat.mk_and(acc, b[i]);
    return acc;
}

} // namespace

std::vector<Lit> narrow_signed_lits(const std::vector<Lit>& v) {
    if (v.size() <= 2) return v;
    size_t top = v.size() - 1;
    const Lit sign = v[top];
    while (top > 0 && v[top - 1] == sign) --top;
    const size_t eff_w = std::min(v.size(), std::max<size_t>(top + 1, 2));
    return std::vector<Lit>(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(eff_w));
}

Lit is_all_zero_lits(CDCLSolver& sat, const std::vector<Lit>& v) {
    Lit any = sat.false_lit();
    for (Lit l : v) any = sat.mk_or(any, l);
    return CDCLSolver::neg(any);
}

void blast_twos_neg(CDCLSolver& sat, const std::vector<Lit>& a, std::vector<Lit>& out) {
    const size_t n = a.size();
    out.resize(n);
    Lit carry = sat.true_lit();
    for (size_t i = 0; i < n; ++i) {
        Lit inv = CDCLSolver::neg(a[i]);
        out[i] = sat.mk_xor(inv, carry);
        carry = sat.mk_and(inv, carry);
    }
}

void blast_ripple_add_sub(CDCLSolver& sat, const std::vector<Lit>& a, const std::vector<Lit>& b,
                          bool is_sub, std::vector<Lit>& out) {
    const size_t n = a.size();
    out.resize(n);
    Lit carry = is_sub ? sat.true_lit() : sat.false_lit();
    for (size_t i = 0; i < n; ++i) {
        Lit bi = is_sub ? CDCLSolver::neg(b[i]) : b[i];
        Lit axb = sat.mk_xor(a[i], bi);
        out[i] = sat.mk_xor(axb, carry);
        carry = sat.mk_or(sat.mk_and(a[i], bi), sat.mk_and(carry, axb));
    }
}

void blast_umul_wallace(CDCLSolver& sat, const std::vector<Lit>& a, const std::vector<Lit>& b,
                        size_t out_w, std::vector<Lit>& out) {
    out.assign(out_w, sat.false_lit());
    if (out_w == 0 || a.empty() || b.empty()) return;

    std::vector<std::vector<Lit>> cols(out_w);
    for (size_t i = 0; i < b.size(); ++i) {
        if (b[i] == sat.false_lit()) continue;
        for (size_t j = 0; j < a.size() && (i + j) < out_w; ++j) {
            if (a[j] == sat.false_lit()) continue;
            Lit p = sat.mk_and(a[j], b[i]);
            if (p != sat.false_lit()) cols[i + j].push_back(p);
        }
    }

    while (true) {
        bool any_gt2 = false;
        for (size_t c = 0; c < out_w; ++c) {
            std::sort(cols[c].begin(), cols[c].end());
            if (cols[c].size() > 2) {
                any_gt2 = true;
            }
        }
        if (!any_gt2) break;
        std::vector<std::vector<Lit>> next_cols(out_w);
        for (size_t c = 0; c < out_w; ++c) {
            const auto& col = cols[c];
            size_t idx = 0;
            while (idx + 3 <= col.size()) {
                Lit x = col[idx], y = col[idx + 1], z = col[idx + 2];
                Lit xy = sat.mk_xor(x, y);
                Lit s = sat.mk_xor(xy, z);
                Lit cout = sat.mk_or(sat.mk_and(x, y), sat.mk_and(z, xy));
                next_cols[c].push_back(s);
                if (c + 1 < out_w) next_cols[c + 1].push_back(cout);
                idx += 3;
            }
            while (idx < col.size()) next_cols[c].push_back(col[idx++]);
        }
        cols = std::move(next_cols);
    }

    std::vector<Lit> row0(out_w, sat.false_lit());
    std::vector<Lit> row1(out_w, sat.false_lit());
    for (size_t c = 0; c < out_w; ++c) {
        if (!cols[c].empty()) row0[c] = cols[c][0];
        if (cols[c].size() >= 2) row1[c] = cols[c][1];
    }
    blast_ripple_add_sub(sat, row0, row1, /*is_sub=*/false, out);
}

void blast_sitofp_signed_to_fp(
    CDCLSolver& sat,
    const std::vector<Lit>& ba,
    uint32_t eff_w,
    FpSpec spec,
    std::vector<Lit>& out
) {
    std::vector<Lit> x(eff_w);
    for (uint32_t i = 0; i < eff_w; ++i) x[i] = ba[i];
    Lit sign = x.back();
    std::vector<Lit> neg_x;
    blast_twos_neg(sat, x, neg_x);
    std::vector<Lit> mag(eff_w);
    for (uint32_t i = 0; i < eff_w; ++i) {
        mag[i] = sat.mk_ite(sign, neg_x[i], x[i]);
    }
    // For x == 0, sign == 0, so zero always encodes as +0.0.
    blast_fp_sign_mag_to_fp(sat, sign, mag, spec, out);
}

bool is_known_false_nan_pred(const std::vector<BVNode>& nodes, BVNodeId id, int depth);
bool is_known_finite_f64(const std::vector<BVNode>& nodes, BVNodeId id, int depth);

struct FiniteTrichotomyMatch {
    BVNodeId c1 = UINT32_MAX;
    BVNodeId c2 = UINT32_MAX;
    BVNodeId t1 = UINT32_MAX;
    BVNodeId t2 = UINT32_MAX;
    BVNodeId t3 = UINT32_MAX;
};

// Matches IEEE-754 trichotomy for lowered Math.min/max:
//   ite(c1, t1, ite(c2, t2, ite(c3, t3, _)))
// where c1 is bare FLt(x,y) or FGt(x,y), c2 is opp(x,y) optionally conjoined
// ONLY with Not(c1), c3 is FEq(x,y) optionally conjoined ONLY with
// Not(c1)/Not(c2)/Not(opp), and both x and y are known finite f64 values.
// Inside each else-arm those Not(...) conjuncts hold automatically, so
// c1 || c2 || c3 <=> FLt(x,y) || FGt(x,y) || FEq(x,y), which is tautological
// on finite f64 inputs (making the innermost fallback arm unreachable).
bool match_finite_trichotomy_ite(const std::vector<BVNode>& nodes, const BVNode& n, int depth,
                                 FiniteTrichotomyMatch& out) {
    if (depth <= 1 || n.op != BVOp::Ite || n.a >= nodes.size() || n.b >= nodes.size() ||
        n.c >= nodes.size()) {
        return false;
    }
    auto isKnownTrueInElse = [&](BVNodeId id, BVNodeId negA, BVNodeId negB, BVNodeId negC,
                                 auto& self, int d) -> bool {
        if (d <= 0 || id >= nodes.size()) return false;
        const BVNode& nd = nodes[id];
        if (nd.op == BVOp::Const) return nd.imm != 0;
        if (nd.op == BVOp::Not) {
            return nd.a == negA || (negB != UINT32_MAX && nd.a == negB) ||
                   (negC != UINT32_MAX && nd.a == negC);
        }
        if (nd.op == BVOp::And) {
            return self(nd.a, negA, negB, negC, self, d - 1) &&
                   self(nd.b, negA, negB, negC, self, d - 1);
        }
        return false;
    };
    auto matchCmpWithGuard = [&](BVNodeId cid, BVOp wantOp, BVNodeId x, BVNodeId y,
                                 BVNodeId negA, BVNodeId negB, BVNodeId negC,
                                 BVNodeId& outBareCmp, int d) -> bool {
        while (d-- > 0 && cid < nodes.size()) {
            const BVNode& nd = nodes[cid];
            if (nd.op == wantOp && nd.a == x && nd.b == y) {
                outBareCmp = cid;
                return true;
            }
            if (nd.op == BVOp::And) {
                if (isKnownTrueInElse(nd.a, negA, negB, negC, isKnownTrueInElse, 4)) {
                    cid = nd.b;
                    continue;
                }
                if (isKnownTrueInElse(nd.b, negA, negB, negC, isKnownTrueInElse, 4)) {
                    cid = nd.a;
                    continue;
                }
            }
            break;
        }
        return false;
    };
    const BVNode& c1 = nodes[n.a];
    const BVNode& inner1 = nodes[n.c];
    if ((c1.op != BVOp::FLt && c1.op != BVOp::FGt) || inner1.op != BVOp::Ite ||
        inner1.a >= nodes.size() || inner1.b >= nodes.size() || inner1.c >= nodes.size()) {
        return false;
    }
    const BVOp wantOp2 = (c1.op == BVOp::FLt) ? BVOp::FGt : BVOp::FLt;
    BVNodeId bareC2 = UINT32_MAX;
    BVNodeId bareC3 = UINT32_MAX;
    const BVNode& inner2 = nodes[inner1.c];
    if (!matchCmpWithGuard(inner1.a, wantOp2, c1.a, c1.b, n.a, UINT32_MAX, UINT32_MAX, bareC2, 4) ||
        inner2.op != BVOp::Ite || inner2.a >= nodes.size() || inner2.b >= nodes.size() ||
        !matchCmpWithGuard(inner2.a, BVOp::FEq, c1.a, c1.b, n.a, inner1.a, bareC2, bareC3, 4)) {
        return false;
    }
    if (!is_known_finite_f64(nodes, c1.a, depth - 1) ||
        !is_known_finite_f64(nodes, c1.b, depth - 1)) {
        return false;
    }
    out.c1 = n.a;
    out.c2 = inner1.a;
    out.t1 = n.b;
    out.t2 = inner1.b;
    out.t3 = inner2.b;
    return true;
}

bool is_known_finite_f64(const std::vector<BVNode>& nodes, BVNodeId id, int depth) {
    if (depth <= 0 || id >= nodes.size()) return false;
    const BVNode& n = nodes[id];
    if (n.width != 64) return false;
    if (n.op == BVOp::Const) {
        const uint64_t exp = (n.imm >> 52) & 0x7FFULL;
        return exp != 0x7FFULL;
    }
    if (n.op == BVOp::SiToFp) return true;
    if (n.op == BVOp::FNeg || n.op == BVOp::FAbs || n.op == BVOp::FFloor || n.op == BVOp::FCeil) {
        return is_known_finite_f64(nodes, n.a, depth - 1);
    }
    if (n.op == BVOp::FMin || n.op == BVOp::FMax) {
        return is_known_finite_f64(nodes, n.a, depth - 1) &&
               is_known_finite_f64(nodes, n.b, depth - 1);
    }
    if (n.op == BVOp::Ite) {
        if (is_known_false_nan_pred(nodes, n.a, depth - 1)) {
            return is_known_finite_f64(nodes, n.c, depth - 1);
        }
        FiniteTrichotomyMatch tri;
        if (match_finite_trichotomy_ite(nodes, n, depth, tri)) {
            return is_known_finite_f64(nodes, tri.t1, depth - 1) &&
                   is_known_finite_f64(nodes, tri.t2, depth - 1) &&
                   is_known_finite_f64(nodes, tri.t3, depth - 1);
        }
        return is_known_finite_f64(nodes, n.b, depth - 1) &&
               is_known_finite_f64(nodes, n.c, depth - 1);
    }
    return false;
}

bool is_known_false_nan_pred(const std::vector<BVNode>& nodes, BVNodeId id, int depth) {
    if (depth <= 0 || id >= nodes.size()) return false;
    const BVNode& n = nodes[id];
    if (n.width != 1) return false;
    if (n.op == BVOp::Const) return n.imm == 0;
    if (n.op == BVOp::FNe && n.a == n.b) return is_known_finite_f64(nodes, n.a, depth - 1);
    if (n.op == BVOp::Not && n.a < nodes.size()) {
        const BVNode& inner = nodes[n.a];
        if (inner.op == BVOp::FEq && inner.a == inner.b) return is_known_finite_f64(nodes, inner.a, depth - 1);
    }
    if (n.op == BVOp::Or) {
        return is_known_false_nan_pred(nodes, n.a, depth - 1) &&
               is_known_false_nan_pred(nodes, n.b, depth - 1);
    }
    if (n.op == BVOp::And) {
        if (is_known_false_nan_pred(nodes, n.a, depth - 1) ||
            is_known_false_nan_pred(nodes, n.b, depth - 1)) {
            return true;
        }
        // Check IEEE-754 finite trichotomy contradiction across flattened And conjuncts:
        // Not(FLt(x,y)) && Not(FGt(x,y)) && Not(FEq(x,y)) is identically false when x, y are finite.
        std::vector<BVNodeId> stack = {id};
        struct TriMask { BVNodeId x; BVNodeId y; uint8_t mask; }; // bit0=notLt, bit1=notGt, bit2=notEq
        std::vector<TriMask> seen;
        int limit = 32;
        while (!stack.empty() && limit-- > 0) {
            BVNodeId cur = stack.back();
            stack.pop_back();
            if (cur >= nodes.size()) continue;
            const BVNode& cn = nodes[cur];
            if (cn.op == BVOp::And) {
                stack.push_back(cn.a);
                stack.push_back(cn.b);
                continue;
            }
            if (cn.op == BVOp::Not && cn.a < nodes.size()) {
                const BVNode& inner = nodes[cn.a];
                uint8_t bit = 0;
                BVNodeId cx = inner.a, cy = inner.b;
                if (inner.op == BVOp::FLt) bit = 1;
                else if (inner.op == BVOp::FGt) bit = 2;
                else if (inner.op == BVOp::FEq) bit = 4;
                if (bit != 0) {
                    // Canonicalize pair ordering so (y, x) merges with (x, y).
                    if (cx > cy) {
                        std::swap(cx, cy);
                        if (bit == 1) bit = 2;
                        else if (bit == 2) bit = 1;
                    }
                    bool found = false;
                    for (auto& e : seen) {
                        if (e.x == cx && e.y == cy) {
                            e.mask |= bit;
                            if (e.mask == 7 &&
                                is_known_finite_f64(nodes, cx, depth - 1) &&
                                is_known_finite_f64(nodes, cy, depth - 1)) {
                                return true;
                            }
                            found = true;
                            break;
                        }
                    }
                    if (!found) seen.push_back({cx, cy, bit});
                }
            }
        }
        return false;
    }
    return false;
}

Lit blast_signed_lt(CDCLSolver& sat, const std::vector<Lit>& a, const std::vector<Lit>& b) {
    // Signed a < b on equal-width two's complement bitvectors:
    // flip MSB of both and perform unsigned less-than (a_u < b_u iff carry_out == 0 on a_u + ~b_u + 1).
    const size_t w = a.size();
    Lit carry = sat.true_lit();
    for (size_t i = 0; i < w; ++i) {
        Lit ai = (i + 1 == w) ? CDCLSolver::neg(a[i]) : a[i];
        Lit bi = (i + 1 == w) ? CDCLSolver::neg(b[i]) : b[i];
        Lit nbi = CDCLSolver::neg(bi);
        Lit axb = sat.mk_xor(ai, nbi);
        Lit ab = sat.mk_and(ai, nbi);
        carry = sat.mk_or(ab, sat.mk_and(carry, axb));
    }
    return CDCLSolver::neg(carry);
}

bool try_extract_exact_int_from_f64(
    CDCLSolver& sat,
    const std::vector<BVNode>& nodes,
    const std::vector<std::vector<Lit>>& bits,
    BVNodeId id,
    ExtractedExactInt& out,
    int depth
) {
    if (depth < 0 || id >= nodes.size()) return false;
    const BVNode& n = nodes[id];
    if (n.width != 64) return false;

    if (n.op == BVOp::Ite && n.a < nodes.size() && n.b < nodes.size() && n.c < nodes.size() &&
        !bits[n.a].empty()) {
        // Peel box_f64_bits NaN-canonicalization: exact finite integers are never NaN.
        const BVNode& cn = nodes[n.a];
        if (cn.op == BVOp::FNe && cn.a == cn.b && cn.a == n.c) {
            return try_extract_exact_int_from_f64(sat, nodes, bits, n.c, out, depth - 1);
        }
        if (cn.op == BVOp::FEq && cn.a == cn.b && cn.a == n.b) {
            return try_extract_exact_int_from_f64(sat, nodes, bits, n.b, out, depth - 1);
        }
        // Sound NaN-guard elision: when `c` is provably false (NaN check on finite floats),
        // `ite(c, nan, f)` equals `f` identically.
        if (is_known_false_nan_pred(nodes, n.a, depth - 1)) {
            return try_extract_exact_int_from_f64(sat, nodes, bits, n.c, out, depth - 1);
        }
        FiniteTrichotomyMatch tri;
        if (match_finite_trichotomy_ite(nodes, n, depth, tri) &&
            !bits[tri.c1].empty() && !bits[tri.c2].empty()) {
            ExtractedExactInt e1, e2, e3;
            if (try_extract_exact_int_from_f64(sat, nodes, bits, tri.t1, e1, depth - 1) &&
                try_extract_exact_int_from_f64(sat, nodes, bits, tri.t2, e2, depth - 1) &&
                try_extract_exact_int_from_f64(sat, nodes, bits, tri.t3, e3, depth - 1)) {
                const size_t rw = std::max({e1.bits.size(), e2.bits.size(), e3.bits.size()});
                if (rw <= 53) {
                    auto v1 = sext_lits(e1.bits, rw);
                    auto v2 = sext_lits(e2.bits, rw);
                    auto v3 = sext_lits(e3.bits, rw);
                    Lit p1 = sat.false_lit();
                    for (Lit l : bits[tri.c1]) p1 = sat.mk_or(p1, l);
                    Lit p2 = sat.false_lit();
                    for (Lit l : bits[tri.c2]) p2 = sat.mk_or(p2, l);
                    std::vector<Lit> res(rw);
                    for (size_t i = 0; i < rw; ++i) {
                        res[i] = sat.mk_ite(p1, v1[i], sat.mk_ite(p2, v2[i], v3[i]));
                    }
                    out.bits = narrow_signed_lits(res);
                    out.sign = sat.mk_ite(p1, e1.sign, sat.mk_ite(p2, e2.sign, e3.sign));
                    return true;
                }
            }
        }
        ExtractedExactInt tb, tc;
        if (try_extract_exact_int_from_f64(sat, nodes, bits, n.b, tb, depth - 1) &&
            try_extract_exact_int_from_f64(sat, nodes, bits, n.c, tc, depth - 1)) {
            const size_t mw = std::max(tb.bits.size(), tc.bits.size());
            auto eb = sext_lits(tb.bits, mw);
            auto ec = sext_lits(tc.bits, mw);
            Lit cond = sat.false_lit();
            for (Lit l : bits[n.a]) cond = sat.mk_or(cond, l);
            std::vector<Lit> merged(mw);
            for (size_t i = 0; i < mw; ++i) merged[i] = sat.mk_ite(cond, eb[i], ec[i]);
            out.bits = narrow_signed_lits(merged);
            out.sign = sat.mk_ite(cond, tb.sign, tc.sign);
            return true;
        }
        return false;
    }

    if (n.op == BVOp::Const) {
        if (n.imm == 0x8000000000000000ULL) {
            out.bits = {sat.false_lit(), sat.false_lit()};
            out.sign = sat.true_lit();
            return true;
        }
        double d = 0.0;
        std::memcpy(&d, &n.imm, sizeof(double));
        if (!std::isfinite(d) || std::trunc(d) != d ||
            d < -4503599627370496.0 || d > 4503599627370495.0) {
            return false;
        }
        const int64_t iv = static_cast<int64_t>(d);
        const uint64_t uv = static_cast<uint64_t>(iv);
        std::vector<Lit> raw(53);
        for (uint32_t i = 0; i < 53; ++i) {
            raw[i] = ((uv >> i) & 1ULL) ? sat.true_lit() : sat.false_lit();
        }
        out.bits = narrow_signed_lits(raw);
        out.sign = (iv < 0) ? sat.true_lit() : sat.false_lit();
        return true;
    }

    if (n.op == BVOp::SiToFp && n.a < nodes.size()) {
        const auto& ba = bits[n.a];
        if (ba.empty()) return false;
        auto nar = narrow_signed_lits(ba);
        if (nar.size() <= 53) {
            out.sign = nar.back(); // SiToFp(0) = +0.0 (sign bit 0)
            out.bits = std::move(nar);
            return true;
        }
        return false;
    }

    if (n.op == BVOp::FNeg && n.a < nodes.size()) {
        ExtractedExactInt ea;
        if (try_extract_exact_int_from_f64(sat, nodes, bits, n.a, ea, depth - 1) &&
            ea.bits.size() + 1 <= 53) {
            auto ext = sext_lits(ea.bits, ea.bits.size() + 1);
            std::vector<Lit> neg_v;
            blast_twos_neg(sat, ext, neg_v);
            out.bits = narrow_signed_lits(neg_v);
            out.sign = CDCLSolver::neg(ea.sign);
            return true;
        }
        return false;
    }

    if (n.op == BVOp::FAbs && n.a < nodes.size()) {
        ExtractedExactInt ea;
        if (try_extract_exact_int_from_f64(sat, nodes, bits, n.a, ea, depth - 1) &&
            ea.bits.size() + 1 <= 53) {
            auto ext = sext_lits(ea.bits, ea.bits.size() + 1);
            std::vector<Lit> neg_v;
            blast_twos_neg(sat, ext, neg_v);
            std::vector<Lit> abs_v(ext.size());
            Lit neg_cond = ext.back();
            for (size_t i = 0; i < ext.size(); ++i) abs_v[i] = sat.mk_ite(neg_cond, neg_v[i], ext[i]);
            out.bits = narrow_signed_lits(abs_v);
            out.sign = sat.false_lit();
            return true;
        }
        return false;
    }

    if (n.op == BVOp::FAdd || n.op == BVOp::FSub) {
        ExtractedExactInt ea, eb;
        if (try_extract_exact_int_from_f64(sat, nodes, bits, n.a, ea, depth - 1) &&
            try_extract_exact_int_from_f64(sat, nodes, bits, n.b, eb, depth - 1)) {
            const size_t rw = std::max(ea.bits.size(), eb.bits.size()) + 1;
            if (rw <= 53) {
                auto ax = sext_lits(ea.bits, rw);
                auto bx = sext_lits(eb.bits, rw);
                std::vector<Lit> res;
                blast_ripple_add_sub(sat, ax, bx, n.op == BVOp::FSub, res);
                Lit az = is_all_zero_lits(sat, ea.bits);
                Lit bz = is_all_zero_lits(sat, eb.bits);
                Lit b_eff_sign = (n.op == BVOp::FSub) ? CDCLSolver::neg(eb.sign) : eb.sign;
                Lit neg_zero = sat.mk_and(sat.mk_and(az, ea.sign), sat.mk_and(bz, b_eff_sign));
                out.sign = sat.mk_or(res.back(), neg_zero);
                out.bits = narrow_signed_lits(res);
                return true;
            }
        }
        return false;
    }

    if (n.op == BVOp::FMin || n.op == BVOp::FMax) {
        ExtractedExactInt ea, eb;
        if (try_extract_exact_int_from_f64(sat, nodes, bits, n.a, ea, depth - 1) &&
            try_extract_exact_int_from_f64(sat, nodes, bits, n.b, eb, depth - 1)) {
            const size_t rw = std::max(ea.bits.size(), eb.bits.size());
            if (rw <= 53) {
                auto ax = sext_lits(ea.bits, rw);
                auto bx = sext_lits(eb.bits, rw);
                Lit pick_a = (n.op == BVOp::FMin) ? blast_signed_lt(sat, ax, bx)
                                                  : blast_signed_lt(sat, bx, ax);
                Lit az = is_all_zero_lits(sat, ea.bits);
                Lit bz = is_all_zero_lits(sat, eb.bits);
                Lit both_zero = sat.mk_and(az, bz);
                Lit zero_sign = (n.op == BVOp::FMin) ? sat.mk_or(ea.sign, eb.sign)
                                                     : sat.mk_and(ea.sign, eb.sign);
                std::vector<Lit> res(rw);
                for (size_t i = 0; i < rw; ++i) res[i] = sat.mk_ite(pick_a, ax[i], bx[i]);
                out.bits = narrow_signed_lits(res);
                out.sign = sat.mk_ite(both_zero, zero_sign, sat.mk_ite(pick_a, ea.sign, eb.sign));
                return true;
            }
        }
        return false;
    }

    if (n.op == BVOp::FMul) {
        ExtractedExactInt ea, eb;
        if (try_extract_exact_int_from_f64(sat, nodes, bits, n.a, ea, depth - 1) &&
            try_extract_exact_int_from_f64(sat, nodes, bits, n.b, eb, depth - 1)) {
            const size_t rw = ea.bits.size() + eb.bits.size();
            if (rw <= 53) {
                // Since |A * B| <= 2^(rw - 2) < 2^(rw - 1), exact signed A * B equals
                // (sext(A, rw) * sext(B, rw)) mod 2^rw in two's complement, matching
                // BitBlaster::blast_umul directly for constant and variable factors.
                auto ax = sext_lits(ea.bits, rw);
                auto bx = sext_lits(eb.bits, rw);
                std::vector<Lit> signed_prod;
                blast_umul_wallace(sat, ax, bx, rw, signed_prod);
                out.bits = narrow_signed_lits(signed_prod);
                out.sign = sat.mk_xor(ea.sign, eb.sign);
                return true;
            }
        }
        return false;
    }

    return false;
}

void blast_fptosi_f64(CDCLSolver& sat, const std::vector<Lit>& ba, uint32_t w, std::vector<Lit>& out) {
    Lit sign = ba[63];
    Lit exp_all_ones = is_f64_exp_all_ones(sat, ba);
    const uint32_t max_exp = (w == 32) ? 1054u : 1086u;
    Lit exp_ge_max = CDCLSolver::neg(blast_ult_const_bits(sat, ba, 52, 11, max_exp));

    std::vector<Lit> sig(53);
    for (uint32_t i = 0; i < 52; ++i) sig[i] = ba[i];
    sig[52] = sat.true_lit();

    std::vector<Lit> mag(w, sat.false_lit());
    for (uint32_t e = 1023u; e < max_exp; ++e) {
        Lit is_e = blast_eq_const_bits(sat, ba, 52, 11, e);
        if (e <= 1075u) {
            const uint32_t rsh = 1075u - e;
            for (uint32_t j = 0; j < w && (j + rsh) < 53u; ++j) {
                mag[j] = sat.mk_or(mag[j], sat.mk_and(is_e, sig[j + rsh]));
            }
        } else {
            const uint32_t lsh = e - 1075u;
            for (uint32_t j = lsh; j < w && (j - lsh) < 53u; ++j) {
                mag[j] = sat.mk_or(mag[j], sat.mk_and(is_e, sig[j - lsh]));
            }
        }
    }

    std::vector<Lit> neg_mag;
    blast_twos_neg(sat, mag, neg_mag);

    out.resize(w);
    for (uint32_t j = 0; j < w; ++j) {
        Lit signed_j = sat.mk_ite(sign, neg_mag[j], mag[j]);
        Lit sat_j = (j + 1 == w) ? sign : CDCLSolver::neg(sign);
        Lit finite_j = sat.mk_ite(exp_ge_max, sat_j, signed_j);
        out[j] = sat.mk_and(CDCLSolver::neg(exp_all_ones), finite_j);
    }
}

} // namespace brass::verify::fp_blast_detail
