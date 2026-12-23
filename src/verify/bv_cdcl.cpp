#include "bv_solver.hpp"
#include "bv_bitblast.hpp"
#include "bv_blast_fp.hpp"
#include <brass/verify/bv_algebra.hpp>
#include <brass/verify/bv_egraph.hpp>
#include <brass/verify/bv_icp_float.hpp>
#include <brass/verify/bv_preprocess.hpp>
#include <brass/verify/bv_simplex.hpp>
#include <brass/verify/bv_theories.hpp>
#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace brass::verify {

BitBlaster::BitBlaster(const BVContext& c) : ctx(c) {
    sync_nodes();
}

void BitBlaster::sync_nodes() {
    const size_t n = ctx.nodes().size();
    if (bits.size() < n) {
        size_t old_n = bits.size();
        bits.resize(n);
        blasted.resize(n, 0);
        local_iv.resize(n);
        for (size_t i = old_n; i < n; ++i) {
            local_iv[i] = ctx.interval(static_cast<BVNodeId>(i));
        }
    }
}

namespace {

bool sync_interval_consistency(BVInterval& iv, uint32_t w) noexcept {
    if (w == 0) return true;
    const uint64_t m = width_mask(w);
    iv.known_zeros |= ~m;
    iv.known_ones &= m;
    if ((iv.known_zeros & iv.known_ones) != 0) return false;

    iv.umin = std::max(iv.umin, iv.known_ones);
    iv.umax = std::min(iv.umax, m & ~iv.known_zeros);
    if (iv.umin > iv.umax || iv.smin > iv.smax) return false;

    if (iv.smin >= 0) {
        iv.umin = std::max(iv.umin, static_cast<uint64_t>(iv.smin));
        iv.umax = std::min(iv.umax, static_cast<uint64_t>(iv.smax));
    } else if (iv.smax < 0) {
        iv.umin = std::max(iv.umin, static_cast<uint64_t>(iv.smin) & m);
        iv.umax = std::min(iv.umax, static_cast<uint64_t>(iv.smax) & m);
    }
    if (iv.umin > iv.umax) return false;

    if (w == 0 || w > 64) return true;
    const uint64_t sign_bit = 1ULL << (w - 1);
    if ((iv.umax & sign_bit) == 0) {
        iv.smin = std::max(iv.smin, static_cast<int64_t>(iv.umin));
        iv.smax = std::min(iv.smax, static_cast<int64_t>(iv.umax));
    } else if ((iv.umin & sign_bit) != 0) {
        iv.smin = std::max(iv.smin, sign_extend_bits(iv.umin, w));
        iv.smax = std::min(iv.smax, sign_extend_bits(iv.umax, w));
    }
    if (iv.smin > iv.smax) return false;

    const uint64_t diff = iv.umin ^ iv.umax;
    const uint32_t diff_bits = (diff == 0) ? 0u : static_cast<uint32_t>(64 - std::countl_zero(diff));
    if (diff_bits < 64) {
        const uint64_t fixed_hi = (~width_mask(diff_bits)) & m;
        iv.known_zeros |= fixed_hi & ~iv.umin;
        iv.known_ones |= fixed_hi & iv.umin;
    }
    if ((iv.known_zeros & iv.known_ones) != 0) return false;

    iv.umin = std::max(iv.umin, iv.known_ones);
    iv.umax = std::min(iv.umax, m & ~iv.known_zeros);
    return iv.umin <= iv.umax && iv.smin <= iv.smax;
}

bool tighten_signed_le(BVInterval& iv, uint32_t w, int64_t hi) noexcept {
    iv.smax = std::min(iv.smax, hi);
    return sync_interval_consistency(iv, w);
}

bool tighten_signed_ge(BVInterval& iv, uint32_t w, int64_t lo) noexcept {
    iv.smin = std::max(iv.smin, lo);
    return sync_interval_consistency(iv, w);
}

bool tighten_unsigned_le(BVInterval& iv, uint32_t w, uint64_t hi) noexcept {
    iv.umax = std::min(iv.umax, hi);
    return sync_interval_consistency(iv, w);
}

bool tighten_unsigned_ge(BVInterval& iv, uint32_t w, uint64_t lo) noexcept {
    iv.umin = std::max(iv.umin, lo);
    return sync_interval_consistency(iv, w);
}

bool apply_cmp_const(
    const BVContext& ctx,
    std::vector<BVInterval>& ivs,
    const std::vector<uint8_t>& blasted,
    BVOp op,
    BVNodeId lhs,
    uint64_t cval,
    uint32_t w
) noexcept {
    const uint64_t m = width_mask(w);
    const uint64_t uc = cval & m;
    const int64_t sc = sign_extend_bits(uc, w);
    const int64_t s_lo = (w >= 64) ? INT64_MIN : -(1LL << (w - 1));
    const int64_t s_hi = (w >= 64) ? INT64_MAX : ((1LL << (w - 1)) - 1LL);

    // Unwrap SExt/ZExt chains while preserving semantics.
    auto tighten_node = [&](auto&& self, BVNodeId target, BVOp cop, uint64_t ubound, int64_t sbound, uint32_t cw) -> bool {
        if (target < blasted.size() && blasted[target]) return true;
        const BVNode& tn = ctx.nodes()[target];
        const uint32_t tw = tn.width;
        if (tn.op == BVOp::Var) {
            BVInterval& iv = ivs[target];
            switch (cop) {
                case BVOp::Eq:
                    iv.umin = std::max(iv.umin, ubound & width_mask(tw));
                    iv.umax = std::min(iv.umax, ubound & width_mask(tw));
                    iv.smin = std::max(iv.smin, sbound);
                    iv.smax = std::min(iv.smax, sbound);
                    return sync_interval_consistency(iv, tw);
                case BVOp::Ule: return tighten_unsigned_le(iv, tw, ubound);
                case BVOp::Ult: return ubound > 0 && tighten_unsigned_le(iv, tw, ubound - 1);
                case BVOp::Uge: return tighten_unsigned_ge(iv, tw, ubound);
                case BVOp::Ugt: return ubound < width_mask(cw) && tighten_unsigned_ge(iv, tw, ubound + 1);
                case BVOp::Sle: return tighten_signed_le(iv, tw, sbound);
                case BVOp::Slt: return sbound > s_lo && tighten_signed_le(iv, tw, sbound - 1);
                case BVOp::Sge: return tighten_signed_ge(iv, tw, sbound);
                case BVOp::Sgt: return sbound < s_hi && tighten_signed_ge(iv, tw, sbound + 1);
                default: return true;
            }
        }
        if (tn.op == BVOp::SExt) {
            uint32_t aw = ctx.nodes()[tn.a].width;
            int64_t amin = (aw >= 64) ? INT64_MIN : -(1LL << (aw - 1));
            int64_t amax = (aw >= 64) ? INT64_MAX : ((1LL << (aw - 1)) - 1LL);
            if (cop == BVOp::Eq) {
                if (sbound < amin || sbound > amax) return false;
                return self(self, tn.a, BVOp::Eq, static_cast<uint64_t>(sbound) & width_mask(aw), sbound, aw);
            }
            if (cop == BVOp::Sle || cop == BVOp::Slt) {
                int64_t lim = (cop == BVOp::Slt) ? (sbound == INT64_MIN ? INT64_MIN : sbound - 1) : sbound;
                if (cop == BVOp::Slt && sbound == INT64_MIN) return false;
                if (lim < amin) return false;
                return self(self, tn.a, BVOp::Sle, 0, std::min(lim, amax), aw);
            }
            if (cop == BVOp::Sge || cop == BVOp::Sgt) {
                int64_t lim = (cop == BVOp::Sgt) ? (sbound == INT64_MAX ? INT64_MAX : sbound + 1) : sbound;
                if (cop == BVOp::Sgt && sbound == INT64_MAX) return false;
                if (lim > amax) return false;
                return self(self, tn.a, BVOp::Sge, 0, std::max(lim, amin), aw);
            }
        }
        if (tn.op == BVOp::ZExt) {
            uint32_t aw = ctx.nodes()[tn.a].width;
            uint64_t amax = width_mask(aw);
            if (cop == BVOp::Eq) {
                if (ubound > amax) return false;
                return self(self, tn.a, BVOp::Eq, ubound, sign_extend_bits(ubound, aw), aw);
            }
            if (cop == BVOp::Ule || cop == BVOp::Ult) {
                if (cop == BVOp::Ult && ubound == 0) return false;
                uint64_t lim = (cop == BVOp::Ult) ? (ubound - 1) : ubound;
                return self(self, tn.a, BVOp::Ule, std::min(lim, amax), 0, aw);
            }
            if (cop == BVOp::Uge || cop == BVOp::Ugt) {
                if (cop == BVOp::Ugt && ubound >= amax) return false;
                uint64_t lim = (cop == BVOp::Ugt) ? (ubound + 1) : ubound;
                if (lim > amax) return false;
                return self(self, tn.a, BVOp::Uge, lim, 0, aw);
            }
        }
        if (tn.op == BVOp::And && cop == BVOp::Eq) {
            const BVNode& ka = ctx.nodes()[tn.a];
            const BVNode& kb = ctx.nodes()[tn.b];
            BVNodeId inner = UINT32_MAX;
            uint64_t mask = 0;
            if (kb.op == BVOp::Const) { inner = tn.a; mask = kb.imm & width_mask(tw); }
            else if (ka.op == BVOp::Const) { inner = tn.b; mask = ka.imm & width_mask(tw); }
            if (inner != UINT32_MAX && inner < blasted.size() && !blasted[inner] &&
                ctx.nodes()[inner].op == BVOp::Var) {
                if ((ubound & ~mask) != 0) return false;
                BVInterval& iv = ivs[inner];
                iv.known_zeros |= (mask & ~ubound);
                iv.known_ones |= (mask & ubound);
                return sync_interval_consistency(iv, ctx.nodes()[inner].width);
            }
        }
        return true;
    };

    return tighten_node(tighten_node, lhs, op, uc, sc, w);
}

BVOp flip_cmp_op(BVOp op) noexcept {
    switch (op) {
        case BVOp::Ult: return BVOp::Ugt;
        case BVOp::Ule: return BVOp::Uge;
        case BVOp::Ugt: return BVOp::Ult;
        case BVOp::Uge: return BVOp::Ule;
        case BVOp::Slt: return BVOp::Sgt;
        case BVOp::Sle: return BVOp::Sge;
        case BVOp::Sgt: return BVOp::Slt;
        case BVOp::Sge: return BVOp::Sle;
        default: return op;
    }
}

BVOp invert_cmp_op(BVOp op) noexcept {
    switch (op) {
        case BVOp::Eq:  return BVOp::Ne;
        case BVOp::Ne:  return BVOp::Eq;
        case BVOp::Ult: return BVOp::Uge;
        case BVOp::Ule: return BVOp::Ugt;
        case BVOp::Ugt: return BVOp::Ule;
        case BVOp::Uge: return BVOp::Ult;
        case BVOp::Slt: return BVOp::Sge;
        case BVOp::Sle: return BVOp::Sgt;
        case BVOp::Sgt: return BVOp::Sle;
        case BVOp::Sge: return BVOp::Slt;
        default: return op;
    }
}

} // namespace

bool BitBlaster::propagate_conjunct_bounds(BVNodeId cond) {
    sync_nodes();
    const auto& nodes = ctx.nodes();
    if (cond >= nodes.size()) return true;

    std::vector<BVNodeId> stack = {cond};
    while (!stack.empty()) {
        BVNodeId u = stack.back();
        stack.pop_back();
        const BVNode& n = nodes[u];
        if (n.op == BVOp::Const && n.imm == 0) {
            local_unsat = true;
            return false;
        }
        if (n.op == BVOp::And && n.width == 1) {
            stack.push_back(n.a);
            stack.push_back(n.b);
            continue;
        }
        BVOp op = n.op;
        BVNodeId a = n.a;
        BVNodeId b = n.b;
        if (op == BVOp::Not && n.width == 1) {
            const BVNode& inner = nodes[n.a];
            BVOp inv = invert_cmp_op(inner.op);
            if (inv == inner.op) continue;
            op = inv;
            a = inner.a;
            b = inner.b;
        }
        switch (op) {
            case BVOp::Eq:
            case BVOp::Ult: case BVOp::Ule: case BVOp::Ugt: case BVOp::Uge:
            case BVOp::Slt: case BVOp::Sle: case BVOp::Sgt: case BVOp::Sge: {
                const BVNode& na = nodes[a];
                const BVNode& nb = nodes[b];
                if (nb.op == BVOp::Const) {
                    if (!apply_cmp_const(ctx, local_iv, blasted, op, a, nb.imm, nb.width)) {
                        local_unsat = true;
                        return false;
                    }
                } else if (na.op == BVOp::Const) {
                    if (!apply_cmp_const(ctx, local_iv, blasted, flip_cmp_op(op), b, na.imm, na.width)) {
                        local_unsat = true;
                        return false;
                    }
                }
                break;
            }
            default:
                break;
        }
    }
    return true;
}

std::vector<uint64_t> BitBlaster::extract_model() const {
    std::vector<uint64_t> model(ctx.vars().size(), 0);
    for (size_t vi = 0; vi < ctx.vars().size(); ++vi) {
        BVNodeId vid = ctx.vars()[vi].node_id;
        uint64_t val = 0;
        const auto& vbits = bits[vid];
        const size_t lim = std::min<size_t>(vbits.size(), 64u);
        for (size_t bi = 0; bi < lim; ++bi) {
            if (sat.value_lit(vbits[bi]) == 1) val |= (1ULL << bi);
        }
        model[vi] = val;
    }
    return model;
}

std::vector<std::vector<uint64_t>> BitBlaster::extract_wide_model() const {
    std::vector<std::vector<uint64_t>> model(ctx.vars().size());
    for (size_t vi = 0; vi < ctx.vars().size(); ++vi) {
        BVNodeId vid = ctx.vars()[vi].node_id;
        const auto& vbits = bits[vid];
        const size_t nlimbs = std::max<size_t>(1u, (vbits.size() + 63u) / 64u);
        model[vi].assign(nlimbs, 0ULL);
        for (size_t bi = 0; bi < vbits.size(); ++bi) {
            if (sat.value_lit(vbits[bi]) == 1) model[vi][bi / 64u] |= (1ULL << (bi % 64u));
        }
    }
    return model;
}

void BitBlaster::blast_node(size_t id) {
    if (blasted[id]) return;
    blasted[id] = 1;

    const BVNode& n = ctx.nodes()[id];
    const uint32_t w = n.width;
    auto& out = bits[id];
    out.resize(w, sat.false_lit());

    switch (n.op) {
        case BVOp::Const:
            for (uint32_t i = 0; i < w; ++i) {
                out[i] = (i < 64u && ((n.imm >> i) & 1ULL)) ? sat.true_lit() : sat.false_lit();
            }
            break;

        case BVOp::Var: {
            const BVInterval& iv = local_iv[id];
            const bool is_fp = (n.imm < ctx.vars().size()) && ctx.vars()[n.imm].is_float;
            uint32_t sig_hi = (w > 0) ? (w - 1u) : 0u;
            if (!is_fp && w > 1 && w <= 64u) {
                for (uint32_t k = 0; k < w - 1u && k < 63u; ++k) {
                    int64_t lo = -(1LL << k);
                    int64_t hi = (1LL << k) - 1LL;
                    if (iv.smin >= lo && iv.smax <= hi) {
                        sig_hi = k;
                        break;
                    }
                }
            }
            for (uint32_t i = 0; i <= sig_hi && i < w; ++i) {
                if (w <= 64u && i < 64u && ((iv.known_zeros >> i) & 1ULL)) {
                    out[i] = sat.false_lit();
                } else if (w <= 64u && i < 64u && ((iv.known_ones >> i) & 1ULL)) {
                    out[i] = sat.true_lit();
                } else {
                    out[i] = CDCLSolver::mk_lit(sat.new_var());
                }
            }
            for (uint32_t i = sig_hi + 1u; i < w; ++i) {
                out[i] = out[sig_hi];
            }
            break;
        }

        case BVOp::Extract: {
            const auto& ba = bits[n.a];
            for (uint32_t i = 0; i < w; ++i) {
                out[i] = bit_at(ba, n.extra + i);
            }
            break;
        }

        case BVOp::Concat: {
            const auto& bhi = bits[n.a];
            const auto& blo = bits[n.b];
            uint32_t lo_w = static_cast<uint32_t>(blo.size());
            for (uint32_t i = 0; i < lo_w && i < w; ++i) out[i] = blo[i];
            for (uint32_t i = 0; i < bhi.size() && lo_w + i < w; ++i) out[lo_w + i] = bhi[i];
            break;
        }

        case BVOp::ZExt: {
            const auto& ba = bits[n.a];
            for (size_t i = 0; i < ba.size() && i < w; ++i) out[i] = ba[i];
            for (size_t i = ba.size(); i < w; ++i) out[i] = sat.false_lit();
            break;
        }

        case BVOp::SExt: {
            const auto& ba = bits[n.a];
            Lit sign_b = ba.empty() ? sat.false_lit() : ba.back();
            for (size_t i = 0; i < ba.size() && i < w; ++i) out[i] = ba[i];
            for (size_t i = ba.size(); i < w; ++i) out[i] = sign_b;
            break;
        }

        case BVOp::Not: {
            for (uint32_t i = 0; i < w; ++i) out[i] = CDCLSolver::neg(bit_at(bits[n.a], i));
            break;
        }

        case BVOp::Neg: {
            if (bits[n.a].size() == w) {
                blast_cond_neg(bits[n.a], sat.true_lit(), out);
            } else {
                std::vector<Lit> pa(w, sat.false_lit());
                for (uint32_t i = 0; i < w && i < bits[n.a].size(); ++i) pa[i] = bits[n.a][i];
                blast_cond_neg(pa, sat.true_lit(), out);
            }
            break;
        }

        case BVOp::And: {
            for (uint32_t i = 0; i < w; ++i) out[i] = sat.mk_and(bit_at(bits[n.a], i), bit_at(bits[n.b], i));
            break;
        }

        case BVOp::Or: {
            for (uint32_t i = 0; i < w; ++i) out[i] = sat.mk_or(bit_at(bits[n.a], i), bit_at(bits[n.b], i));
            break;
        }

        case BVOp::Xor: {
            for (uint32_t i = 0; i < w; ++i) out[i] = sat.mk_xor(bit_at(bits[n.a], i), bit_at(bits[n.b], i));
            break;
        }

        case BVOp::Add: {
            if (bits[n.a].size() == w && bits[n.b].size() == w) {
                add_adder(bits[n.a], bits[n.b], sat.false_lit(), out);
            } else {
                std::vector<Lit> pa(w, sat.false_lit()), pb(w, sat.false_lit());
                for (uint32_t i = 0; i < w && i < bits[n.a].size(); ++i) pa[i] = bits[n.a][i];
                for (uint32_t i = 0; i < w && i < bits[n.b].size(); ++i) pb[i] = bits[n.b][i];
                add_adder(pa, pb, sat.false_lit(), out);
            }
            break;
        }

        case BVOp::Sub: {
            std::vector<Lit> nb(w);
            for (uint32_t i = 0; i < w; ++i) nb[i] = CDCLSolver::neg(bit_at(bits[n.b], i));
            if (bits[n.a].size() == w) {
                add_adder(bits[n.a], nb, sat.true_lit(), out);
            } else {
                std::vector<Lit> pa(w, sat.false_lit());
                for (uint32_t i = 0; i < w && i < bits[n.a].size(); ++i) pa[i] = bits[n.a][i];
                add_adder(pa, nb, sat.true_lit(), out);
            }
            break;
        }

        case BVOp::Mul: {
            if (bits[n.a].size() == w && bits[n.b].size() == w) {
                blast_umul(bits[n.a], bits[n.b], out);
            } else {
                std::vector<Lit> pa(w, sat.false_lit()), pb(w, sat.false_lit());
                for (uint32_t i = 0; i < w && i < bits[n.a].size(); ++i) pa[i] = bits[n.a][i];
                for (uint32_t i = 0; i < w && i < bits[n.b].size(); ++i) pb[i] = bits[n.b][i];
                blast_umul(pa, pb, out);
            }
            break;
        }

        case BVOp::UDiv:
        case BVOp::URem: {
            std::vector<Lit> quot, rem;
            blast_udiv_urem(bits[n.a], bits[n.b], quot, rem);
            out = (n.op == BVOp::UDiv) ? std::move(quot) : std::move(rem);
            break;
        }

        case BVOp::SDiv:
        case BVOp::SRem: {
            const auto& ba = bits[n.a];
            const auto& bb = bits[n.b];
            Lit sign_a = bit_at(ba, w - 1);
            Lit sign_b = bit_at(bb, w - 1);
            std::vector<Lit> abs_a, abs_b, uq, ur;
            blast_cond_neg(ba, sign_a, abs_a);
            blast_cond_neg(bb, sign_b, abs_b);
            blast_udiv_urem(abs_a, abs_b, uq, ur);
            if (n.op == BVOp::SDiv) {
                blast_cond_neg(uq, sat.mk_xor(sign_a, sign_b), out);
            } else {
                blast_cond_neg(ur, sign_a, out);
            }
            break;
        }

        case BVOp::Shl:
        case BVOp::LShr:
        case BVOp::AShr: {
            std::vector<Lit> cur(w, sat.false_lit());
            for (uint32_t i = 0; i < w; ++i) cur[i] = bit_at(bits[n.a], i);
            const auto& sh = bits[n.b];
            uint32_t sh_mask = shift_mask(w);
            for (uint32_t s = 0; s < 6 && s < sh.size(); ++s) {
                uint32_t step = 1u << s;
                if ((sh_mask & step) == 0u) continue;
                Lit sel = sh[s];
                if (sel == sat.false_lit()) continue;
                std::vector<Lit> next(w);
                Lit fill = (n.op == BVOp::AShr) ? bit_at(cur, w - 1) : sat.false_lit();
                for (uint32_t i = 0; i < w; ++i) {
                    Lit shifted = sat.false_lit();
                    if (n.op == BVOp::Shl) {
                        shifted = (i >= step) ? cur[i - step] : sat.false_lit();
                    } else {
                        shifted = (i + step < w) ? cur[i + step] : fill;
                    }
                    next[i] = sat.mk_ite(sel, shifted, cur[i]);
                }
                cur = std::move(next);
            }
            out = std::move(cur);
            break;
        }

        case BVOp::Eq:  out[0] = blast_eq(bits[n.a], bits[n.b]); break;
        case BVOp::Ne:  out[0] = CDCLSolver::neg(blast_eq(bits[n.a], bits[n.b])); break;
        case BVOp::Ult: out[0] = blast_ult(bits[n.a], bits[n.b]); break;
        case BVOp::Ule: out[0] = CDCLSolver::neg(blast_ult(bits[n.b], bits[n.a])); break;
        case BVOp::Ugt: out[0] = blast_ult(bits[n.b], bits[n.a]); break;
        case BVOp::Uge: out[0] = CDCLSolver::neg(blast_ult(bits[n.a], bits[n.b])); break;
        case BVOp::Slt: out[0] = blast_slt(bits[n.a], bits[n.b]); break;
        case BVOp::Sle: out[0] = CDCLSolver::neg(blast_slt(bits[n.b], bits[n.a])); break;
        case BVOp::Sgt: out[0] = blast_slt(bits[n.b], bits[n.a]); break;
        case BVOp::Sge: out[0] = CDCLSolver::neg(blast_slt(bits[n.a], bits[n.b])); break;

        case BVOp::Ite: {
            const auto& bc = bits[n.a];
            Lit c = sat.false_lit();
            for (Lit b : bc) c = sat.mk_or(c, b);
            const auto& bt = bits[n.b];
            const auto& bf = bits[n.c];
            for (uint32_t i = 0; i < w; ++i) {
                out[i] = sat.mk_ite(c, bit_at(bt, i), bit_at(bf, i));
            }
            break;
        }

        case BVOp::Clz: {
            const auto& ba = bits[n.a];
            std::vector<Lit> cur(w);
            for (uint32_t j = 0; j < w; ++j) {
                cur[j] = (j < 64u && ((static_cast<uint64_t>(w) >> j) & 1ULL)) ? sat.true_lit() : sat.false_lit();
            }
            for (uint32_t bit = 0; bit < w; ++bit) {
                uint64_t lz = static_cast<uint64_t>(w - 1u - bit);
                Lit b_lit = bit_at(ba, bit);
                for (uint32_t j = 0; j < w; ++j) {
                    Lit lz_j = (j < 64u && ((lz >> j) & 1ULL)) ? sat.true_lit() : sat.false_lit();
                    cur[j] = sat.mk_ite(b_lit, lz_j, cur[j]);
                }
            }
            out = std::move(cur);
            break;
        }

        case BVOp::Ctz: {
            const auto& ba = bits[n.a];
            std::vector<Lit> cur(w);
            for (uint32_t j = 0; j < w; ++j) {
                cur[j] = (j < 64u && ((static_cast<uint64_t>(w) >> j) & 1ULL)) ? sat.true_lit() : sat.false_lit();
            }
            for (uint32_t rev = 0; rev < w; ++rev) {
                uint64_t bit = static_cast<uint64_t>(w - 1u - rev);
                Lit b_lit = bit_at(ba, static_cast<size_t>(bit));
                for (uint32_t j = 0; j < w; ++j) {
                    Lit tz_j = (j < 64u && ((bit >> j) & 1ULL)) ? sat.true_lit() : sat.false_lit();
                    cur[j] = sat.mk_ite(b_lit, tz_j, cur[j]);
                }
            }
            out = std::move(cur);
            break;
        }

        case BVOp::Popcnt: {
            const auto& ba = bits[n.a];
            std::vector<Lit> acc(w, sat.false_lit());
            for (uint32_t bit = 0; bit < w; ++bit) {
                std::vector<Lit> one_bit(w, sat.false_lit());
                one_bit[0] = bit_at(ba, bit);
                std::vector<Lit> next_acc;
                add_adder(acc, one_bit, sat.false_lit(), next_acc);
                acc = std::move(next_acc);
            }
            out = std::move(acc);
            break;
        }

        case BVOp::UAddOvf: {
            std::vector<Lit> sum;
            Lit cout = sat.false_lit();
            add_adder(bits[n.a], bits[n.b], sat.false_lit(), sum, &cout, nullptr);
            out[0] = cout;
            break;
        }

        case BVOp::USubOvf:
            out[0] = blast_ult(bits[n.a], bits[n.b]);
            break;

        case BVOp::UMulOvf: {
            std::vector<Lit> prod;
            blast_umul(bits[n.a], bits[n.b], prod, &out[0]);
            break;
        }

        case BVOp::SAddOvf: {
            std::vector<Lit> sum;
            Lit cout = sat.false_lit();
            Lit cin_msb = sat.false_lit();
            add_adder(bits[n.a], bits[n.b], sat.false_lit(), sum, &cout, &cin_msb);
            out[0] = sat.mk_xor(cout, cin_msb);
            break;
        }

        case BVOp::SSubOvf: {
            const auto& ba = bits[n.a];
            const auto& bb = bits[n.b];
            const size_t aw = std::max(ba.size(), bb.size());
            std::vector<Lit> nb(aw);
            for (size_t i = 0; i < aw; ++i) nb[i] = CDCLSolver::neg(bit_at(bb, i));
            std::vector<Lit> sum;
            Lit cout = sat.false_lit();
            Lit cin_msb = sat.false_lit();
            add_adder(ba, nb, sat.true_lit(), sum, &cout, &cin_msb);
            out[0] = sat.mk_xor(cout, cin_msb);
            break;
        }

        case BVOp::SMulOvf: {
            const auto& ba = bits[n.a];
            const auto& bb = bits[n.b];
            const size_t aw = std::max<size_t>(1, std::max(ba.size(), bb.size()));
            Lit sign_a = bit_at(ba, aw - 1);
            Lit sign_b = bit_at(bb, aw - 1);
            std::vector<Lit> pa(aw), pb(aw);
            for (size_t i = 0; i < aw; ++i) {
                pa[i] = bit_at(ba, i);
                pb[i] = bit_at(bb, i);
            }
            std::vector<Lit> abs_a, abs_b, u_prod;
            blast_cond_neg(pa, sign_a, abs_a);
            blast_cond_neg(pb, sign_b, abs_b);
            Lit umul_ovf = sat.false_lit();
            blast_umul(abs_a, abs_b, u_prod, &umul_ovf);
            Lit same_sign = CDCLSolver::neg(sat.mk_xor(sign_a, sign_b));
            Lit low_nz = sat.false_lit();
            for (size_t i = 0; i + 1 < aw; ++i) {
                low_nz = sat.mk_or(low_nz, bit_at(u_prod, i));
            }
            Lit msb_bad = sat.mk_and(bit_at(u_prod, aw - 1), sat.mk_or(same_sign, low_nz));
            out[0] = sat.mk_or(umul_ovf, msb_bad);
            break;
        }

        default: {
            if (!blast_fp_node(sat, ctx, n, bits, out)) {
                has_unsupported_op = true;
                for (uint32_t i = 0; i < w; ++i) {
                    out[i] = CDCLSolver::mk_lit(sat.new_var());
                }
                // Sound functional congruence for pure uninterpreted FP ops:
                // (a1 == a2 [&& b1 == b2]) => (op(a1, b1) == op(a2, b2)).
                const bool is_unary_fp = (n.op == BVOp::FSqrt || n.op == BVOp::FFloor || n.op == BVOp::FCeil ||
                                          n.op == BVOp::FRound || n.op == BVOp::FTrunc || n.op == BVOp::FNearbyInt ||
                                          n.op == BVOp::SiToFp || n.op == BVOp::FpToSi || n.op == BVOp::FpExt ||
                                          n.op == BVOp::FpTrunc);
                const bool is_binary_fp = (n.op == BVOp::FAdd || n.op == BVOp::FSub || n.op == BVOp::FMul ||
                                           n.op == BVOp::FDiv || n.op == BVOp::FMin || n.op == BVOp::FMax);
                if (is_unary_fp || is_binary_fp) {
                    const auto& all_nodes = ctx.nodes();
                    const uint32_t aw = (n.a < all_nodes.size()) ? static_cast<uint32_t>(bits[n.a].size()) : 0u;
                    const uint32_t bw = (is_binary_fp && n.b < all_nodes.size()) ? static_cast<uint32_t>(bits[n.b].size()) : 0u;
                    const uint64_t key = (static_cast<uint64_t>(n.op) << 40) | (static_cast<uint64_t>(w) << 24) |
                                         (static_cast<uint64_t>(aw) << 12) | static_cast<uint64_t>(bw);
                    auto& bucket = uninterp_fp_apps[key];
                    if (bucket.size() < 64) {
                        const std::vector<Lit> empty_lits;
                        const auto& ab = (n.a < all_nodes.size()) ? bits[n.a] : empty_lits;
                        const auto& bb = (is_binary_fp && n.b < all_nodes.size()) ? bits[n.b] : empty_lits;
                        for (const auto& prev : bucket) {
                            Lit eq = blast_eq(ab, prev.a_bits);
                            if (is_binary_fp) eq = sat.mk_and(eq, blast_eq(bb, prev.b_bits));
                            Lit neq = CDCLSolver::neg(eq);
                            for (uint32_t i = 0; i < w; ++i) {
                                sat.add_clause(neq, CDCLSolver::neg(out[i]), prev.out_bits[i]);
                                sat.add_clause(neq, out[i], CDCLSolver::neg(prev.out_bits[i]));
                            }
                        }
                        bucket.push_back(UninterpFpApp{ab, bb, out});
                    }
                    // IEEE-754 hardware NaN-payload preservation axiom for 64-bit FP arithmetic/rounding:
                    // if no operand has an all-ones exponent with high payload bits [50..48] set,
                    // the result cannot either (holds on x86-64/ARM64 hardware IEEE-754 double ops;
                    // explicitly exported as an SMT-LIB2 assert in bv_smt2_export.cpp).
                    const bool preserves_nan_tag =
                        (w == 64 && aw == 64 && (!is_binary_fp || bw == 64)) &&
                        (n.op == BVOp::FAdd || n.op == BVOp::FSub || n.op == BVOp::FMul ||
                         n.op == BVOp::FDiv || n.op == BVOp::FSqrt || n.op == BVOp::FMin ||
                         n.op == BVOp::FMax || n.op == BVOp::FFloor || n.op == BVOp::FCeil ||
                         n.op == BVOp::FRound || n.op == BVOp::FTrunc || n.op == BVOp::FNearbyInt);
                    if (preserves_nan_tag) {
                        auto has_hi_nan_payload = [&](const std::vector<Lit>& v) -> Lit {
                            Lit exp_all1 = sat.true_lit();
                            for (uint32_t bit = 52; bit < 63; ++bit) exp_all1 = sat.mk_and(exp_all1, v[bit]);
                            Lit hi_pay = sat.mk_or(v[50], sat.mk_or(v[49], v[48]));
                            return sat.mk_and(exp_all1, hi_pay);
                        };
                        Lit bad_in = has_hi_nan_payload(bits[n.a]);
                        if (is_binary_fp) bad_in = sat.mk_or(bad_in, has_hi_nan_payload(bits[n.b]));
                        sat.add_clause(bad_in, CDCLSolver::neg(has_hi_nan_payload(out)));
                    }
                }
            } else if (n.op == BVOp::FAdd || n.op == BVOp::FSub || n.op == BVOp::FMul) {
                // Two exactly encoded operations that share an operand: the
                // same congruence, which spares the search from finding that
                // two whole adders agree. It has only to show that the other
                // operands do (`fp_operand_eqs`).
                size_t linked = 0;
                for (auto prev = exact_fp_apps.rbegin(); prev != exact_fp_apps.rend() && linked < 8; ++prev) {
                    if (prev->op != n.op || prev->out_bits.size() != w) continue;
                    if ((prev->a == n.a) == (prev->b == n.b)) continue;
                    const Lit eq = prev->a == n.a ? blast_eq(bits[n.b], bits[prev->b])
                                                  : blast_eq(bits[n.a], bits[prev->a]);
                    ++linked;
                    if (eq == sat.false_lit()) continue;
                    const Lit neq = CDCLSolver::neg(eq);
                    for (uint32_t i = 0; i < w; ++i) {
                        sat.add_clause(neq, CDCLSolver::neg(out[i]), prev->out_bits[i]);
                        sat.add_clause(neq, out[i], CDCLSolver::neg(prev->out_bits[i]));
                    }
                    fp_operand_eqs.push_back(eq);
                }
                exact_fp_apps.push_back(ExactFpApp{n.op, n.a, n.b, out});
            }
            break;
        }
    }
}

void BitBlaster::blast_cone(BVNodeId root) {
    sync_nodes();
    const auto& nodes = ctx.nodes();
    if (root >= nodes.size() || blasted[root]) return;

    std::vector<BVNodeId> order;
    std::vector<uint8_t> visited(nodes.size(), 0);
    std::vector<BVNodeId> stack = {root};
    while (!stack.empty()) {
        BVNodeId u = stack.back();
        if (blasted[u]) {
            stack.pop_back();
            continue;
        }
        if (visited[u]) {
            stack.pop_back();
            if (visited[u] == 1) {
                visited[u] = 2;
                order.push_back(u);
            }
            continue;
        }
        visited[u] = 1;
        const BVNode& n = nodes[u];
        for (BVNodeId ch : {n.a, n.b, n.c}) {
            if (ch < nodes.size() && !blasted[ch] && !visited[ch]) {
                stack.push_back(ch);
            }
        }
    }

    for (BVNodeId id : order) {
        blast_node(id);
    }
}

void BitBlaster::blast_all(BVNodeId root) {
    propagate_conjunct_bounds(root);
    blast_cone(root);
}

namespace {

SolveOutcome solve_nonzero_impl(
    const BVContext& ctx,
    BVNodeId bad_cond,
    uint32_t max_sat_conflicts,
    bool allow_substitution
) {
    SolveOutcome out;
    const auto& nodes = ctx.nodes();
    const auto& root = nodes[bad_cond];
    if (root.op == BVOp::Const) {
        if (root.imm == 0) {
            out.status = SolveOutcome::Unsat;
        } else {
            out.status = SolveOutcome::Sat;
            out.model.assign(ctx.vars().size(), 0);
        }
        return out;
    }

    // Fast level-0 structural contradiction check & algebraic congruence check
    // (runs before Array/UF Ackermann lowering so EGraph preserves UF/Select congruence directly)
    std::vector<std::pair<BVNodeId, BVNodeId>> deferred_egraph_pairs;
    if (root.width == 1) {
        std::vector<BVNodeId> stack = {bad_cond};
        std::vector<BVNodeId> pos_lits;
        std::vector<BVNodeId> neg_lits;
        while (!stack.empty()) {
            BVNodeId u = stack.back();
            stack.pop_back();
            const BVNode& n = nodes[u];
            if (n.op == BVOp::Const && n.imm == 0) {
                out.status = SolveOutcome::Unsat;
                return out;
            }
            if (n.op == BVOp::And && n.width == 1) {
                stack.push_back(n.a);
                stack.push_back(n.b);
                continue;
            }
            if (n.op == BVOp::Not && n.width == 1) {
                neg_lits.push_back(n.a);
            } else {
                pos_lits.push_back(u);
            }
            BVNodeId x = UINT32_MAX, y = UINT32_MAX;
            if (n.op == BVOp::Ne) {
                x = n.a; y = n.b;
            } else if (n.op == BVOp::Not && nodes[n.a].op == BVOp::Eq) {
                x = nodes[n.a].a; y = nodes[n.a].b;
            } else if (n.op == BVOp::Not && nodes[n.a].op == BVOp::Or) {
                const BVNode& inner_or = nodes[n.a];
                if (nodes[inner_or.b].op == BVOp::Eq) {
                    x = nodes[inner_or.b].a; y = nodes[inner_or.b].b;
                } else if (nodes[inner_or.a].op == BVOp::Eq) {
                    x = nodes[inner_or.a].a; y = nodes[inner_or.a].b;
                }
            }
            if (x != UINT32_MAX) {
                const bool arr_uf = cone_has_arrays_or_uf(ctx, x) || cone_has_arrays_or_uf(ctx, y);
                if ((!arr_uf && ring_proves_equal(ctx, x, y)) || (arr_uf && egraph_prove_equiv(ctx, x, y))) {
                    out.status = SolveOutcome::Unsat;
                    return out;
                }
                if (!arr_uf) deferred_egraph_pairs.emplace_back(x, y);
            }
        }
        for (BVNodeId p : pos_lits) {
            if (std::find(neg_lits.begin(), neg_lits.end(), p) != neg_lits.end()) {
                out.status = SolveOutcome::Unsat;
                return out;
            }
        }
    }

    // Theory lowering for Arrays (Select/Store) & Uninterpreted Functions (EUF)
    if (cone_has_arrays_or_uf(ctx, bad_cond)) {
        BVContext lowered_ctx(ctx.is_raw_no_rewrite());
        BVNodeId lowered_root = 0;
        std::vector<uint32_t> orig_to_out;
        if (!eliminate_arrays_and_uf(ctx, bad_cond, lowered_ctx, lowered_root, orig_to_out)) {
            out.status = SolveOutcome::Unknown;
            return out;
        }
        SolveOutcome sub = solve_nonzero_impl(lowered_ctx, lowered_root, max_sat_conflicts, allow_substitution);
        out.status = sub.status;
        if (sub.status == SolveOutcome::Sat) {
            out.model.assign(ctx.vars().size(), 0);
            for (size_t vi = 0; vi < ctx.vars().size(); ++vi) {
                uint32_t ov = orig_to_out[vi];
                if (ov < sub.model.size()) out.model[vi] = sub.model[ov];
            }
        }
        return out;
    }

    // Stage 1: Fast concrete boundary & algebraic constant search (refutes unequal
    // candidates in microseconds before invoking full equality saturation).
    if (try_concrete_search(ctx, bad_cond, out.model)) {
        out.status = SolveOutcome::Sat;
        return out;
    }

    // Stage 1.25: Equality saturation on surviving top-level equality targets.
    for (const auto& [ex, ey] : deferred_egraph_pairs) {
        if (egraph_prove_equiv(ctx, ex, ey)) {
            out.status = SolveOutcome::Unsat;
            return out;
        }
    }

    // Stage 1.5: Word-level bound propagation, difference logic, and equality substitution
    if (allow_substitution && !ctx.vars().empty()) {
        PreprocessOutcome pp = preprocess_and_solve(
            ctx, bad_cond, max_sat_conflicts, max_sat_conflicts > 0);
        if (pp.kind == PreprocessOutcome::Sat) {
            out.status = SolveOutcome::Sat;
            out.model = std::move(pp.model);
            return out;
        }
        if (pp.kind == PreprocessOutcome::Unsat) {
            out.status = SolveOutcome::Unsat;
            return out;
        }
    }

    // Stage 1.75: Exact Dual-Simplex Linear Integer Arithmetic
    {
        SolveOutcome simp = verify_sat_proofs_enabled()
            ? solve_linear_bv_simplex_certified(ctx, bad_cond)
            : solve_linear_bv_simplex(ctx, bad_cond);
        if (simp.status != SolveOutcome::Unknown) return simp;
    }

    // Stage 1.85: Disjunctive Ring/E-Graph, Constant-Divisor LIA, & Monotonic-Sum Refutation
    {
        SolveOutcome alg = try_algebraic_refute(ctx, bad_cond);
        if (alg.status != SolveOutcome::Unknown) return alg;
    }

    // A zero conflict budget asks for the cheap tiers only.
    if (max_sat_conflicts == 0) {
        out.status = SolveOutcome::Unknown;
        return out;
    }

    // Stage 2: Exact Bit-Blasted CDCL SAT with domain narrowing (and optional live LRAT check)
    return solve_bitblasted_cdcl(
        ctx, bad_cond, max_sat_conflicts,
        /*record_and_verify_proof=*/verify_sat_proofs_enabled(),
        /*allow_bound_narrowing=*/true,
        /*allow_fp_icp_fallback=*/true,
        nullptr);
}

} // namespace

SolveOutcome solve_nonzero_internal(
    const BVContext& ctx,
    BVNodeId bad_cond,
    uint32_t max_sat_conflicts,
    bool allow_substitution
) {
    return solve_nonzero_impl(ctx, bad_cond, max_sat_conflicts, allow_substitution);
}

SolveOutcome solve_nonzero(
    const BVContext& ctx,
    BVNodeId bad_cond,
    uint32_t max_sat_conflicts
) {
    SolveOutcome out = solve_nonzero_impl(ctx, bad_cond, max_sat_conflicts, true);
    z3_oracle_check(ctx, bad_cond, out);
    if (out.status == SolveOutcome::Unsat) {
        if (!cone_has_arrays_or_uf(ctx, bad_cond)) {
            debug_verify_unsat_samples(ctx, bad_cond);
        }
    } else if (out.status == SolveOutcome::Sat && !out.model.empty()) {
        auto& recent = ctx.scratch_cone().recent_models;
        constexpr size_t kRecentModels = 4;
        auto same = std::find(recent.begin(), recent.end(), out.model);
        if (same != recent.end()) recent.erase(same);
        recent.insert(recent.begin(), out.model);
        if (recent.size() > kRecentModels) recent.pop_back();
    }
    return out;
}

} // namespace brass::verify
