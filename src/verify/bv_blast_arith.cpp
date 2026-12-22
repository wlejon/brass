#include "bv_bitblast.hpp"
#include <algorithm>

namespace brass::verify {

void BitBlaster::add_adder(const std::vector<Lit>& a, const std::vector<Lit>& b,
                           Lit cin, std::vector<Lit>& sum,
                           Lit* cout_last, Lit* cin_last) {
    const size_t w = std::max(a.size(), b.size());
    sum.resize(w);
    Lit carry = cin;
    for (size_t i = 0; i < w; ++i) {
        Lit ai = bit_at(a, i);
        Lit bi = bit_at(b, i);
        if (i + 1 == w && cin_last) *cin_last = carry;
        Lit axb = sat.mk_xor(ai, bi);
        sum[i] = sat.mk_xor(axb, carry);
        if (i + 1 < w || cout_last) {
            Lit ab = sat.mk_and(ai, bi);
            Lit c_axb = sat.mk_and(carry, axb);
            carry = sat.mk_or(ab, c_axb);
        }
    }
    if (cout_last) *cout_last = carry;
}

void BitBlaster::blast_cond_neg(const std::vector<Lit>& a, Lit cond, std::vector<Lit>& out) {
    const size_t w = a.size();
    std::vector<Lit> flipped(w);
    std::vector<Lit> zero(w, sat.false_lit());
    for (size_t i = 0; i < w; ++i) {
        flipped[i] = sat.mk_xor(a[i], cond);
    }
    add_adder(flipped, zero, cond, out);
}

void BitBlaster::blast_umul(const std::vector<Lit>& ba, const std::vector<Lit>& bb,
                            std::vector<Lit>& out, Lit* out_ovf) {
    const size_t w = std::max(ba.size(), bb.size());
    if (w == 0) {
        out.clear();
        if (out_ovf) *out_ovf = sat.false_lit();
        return;
    }

    bool is_square = (ba.size() == bb.size());
    if (is_square) {
        for (size_t i = 0; i < w; ++i) {
            if (bit_at(ba, i) != bit_at(bb, i)) {
                is_square = false;
                break;
            }
        }
    }

    std::vector<std::vector<Lit>> cols(w);
    Lit ovf = sat.false_lit();

    if (is_square) {
        for (size_t i = 0; i < w; ++i) {
            Lit ai = bit_at(ba, i);
            if (ai == sat.false_lit()) continue;
            size_t diag_pos = 2 * i;
            if (diag_pos < w) {
                cols[diag_pos].push_back(ai);
            } else if (out_ovf) {
                ovf = sat.mk_or(ovf, ai);
            }
            for (size_t j = i + 1; j < w; ++j) {
                Lit aj = bit_at(ba, j);
                if (aj == sat.false_lit()) continue;
                Lit p = sat.mk_and(ai, aj);
                if (p == sat.false_lit()) continue;
                size_t pos = i + j + 1;
                if (pos < w) {
                    cols[pos].push_back(p);
                } else if (out_ovf) {
                    ovf = sat.mk_or(ovf, p);
                }
            }
        }
    } else {
        for (size_t i = 0; i < w; ++i) {
            Lit bi = bit_at(bb, i);
            if (bi == sat.false_lit()) continue;
            for (size_t j = 0; j < w; ++j) {
                Lit aj = bit_at(ba, j);
                if (aj == sat.false_lit()) continue;
                Lit p = sat.mk_and(aj, bi);
                if (p == sat.false_lit()) continue;
                if (i + j < w) {
                    cols[i + j].push_back(p);
                } else if (out_ovf) {
                    ovf = sat.mk_or(ovf, p);
                }
            }
        }
    }

    // Wallace carry-save tree reduction down to <= 2 rows per column.
    // Canonicalize each column by literal ID so `a * b` and `b * a` (and exact
    // FP bounded-integer multiplication) share identical Tseitin sub-circuits.
    while (true) {
        bool any_gt2 = false;
        for (size_t c = 0; c < w; ++c) {
            std::sort(cols[c].begin(), cols[c].end());
            if (cols[c].size() > 2) {
                any_gt2 = true;
            }
        }
        if (!any_gt2) break;

        std::vector<std::vector<Lit>> next_cols(w);
        for (size_t c = 0; c < w; ++c) {
            const auto& col = cols[c];
            size_t idx = 0;
            while (idx + 3 <= col.size()) {
                Lit x = col[idx];
                Lit y = col[idx + 1];
                Lit z = col[idx + 2];
                Lit xy = sat.mk_xor(x, y);
                Lit s = sat.mk_xor(xy, z);
                Lit cout = sat.mk_or(sat.mk_and(x, y), sat.mk_and(z, xy));
                next_cols[c].push_back(s);
                if (c + 1 < w) {
                    next_cols[c + 1].push_back(cout);
                } else if (out_ovf) {
                    ovf = sat.mk_or(ovf, cout);
                }
                idx += 3;
            }
            while (idx < col.size()) {
                next_cols[c].push_back(col[idx++]);
            }
        }
        cols = std::move(next_cols);
    }

    std::vector<Lit> row0(w, sat.false_lit());
    std::vector<Lit> row1(w, sat.false_lit());
    for (size_t c = 0; c < w; ++c) {
        if (!cols[c].empty()) row0[c] = cols[c][0];
        if (cols[c].size() >= 2) row1[c] = cols[c][1];
    }

    Lit final_cout = sat.false_lit();
    add_adder(row0, row1, sat.false_lit(), out, out_ovf ? &final_cout : nullptr, nullptr);
    if (out_ovf) *out_ovf = sat.mk_or(ovf, final_cout);
}

void BitBlaster::blast_udiv_urem(const std::vector<Lit>& ba, const std::vector<Lit>& bb,
                                 std::vector<Lit>& quot, std::vector<Lit>& rem) {
    const size_t w = std::max(ba.size(), bb.size());
    quot.assign(w, sat.false_lit());
    rem.assign(w, sat.false_lit());
    if (w == 0) return;

    Lit b_nz = sat.false_lit();
    for (size_t j = 0; j < w; ++j) b_nz = sat.mk_or(b_nz, bit_at(bb, j));

    std::vector<Lit> nb_ext(w + 1);
    for (size_t j = 0; j < w; ++j) nb_ext[j] = CDCLSolver::neg(bit_at(bb, j));
    nb_ext[w] = sat.true_lit();

    for (size_t step = 0; step < w; ++step) {
        size_t i = w - 1 - step;
        std::vector<Lit> r_sh(w + 1);
        r_sh[0] = bit_at(ba, i);
        for (size_t j = 0; j < w; ++j) r_sh[j + 1] = rem[j];

        std::vector<Lit> diff;
        Lit cout = sat.false_lit();
        add_adder(r_sh, nb_ext, sat.true_lit(), diff, &cout, nullptr);

        quot[i] = sat.mk_and(b_nz, cout);
        for (size_t j = 0; j < w; ++j) {
            rem[j] = sat.mk_ite(cout, diff[j], r_sh[j]);
        }
    }
    for (size_t j = 0; j < w; ++j) {
        rem[j] = sat.mk_and(b_nz, rem[j]);
    }
}

CDCLSolver::Lit BitBlaster::blast_ult(const std::vector<Lit>& a, const std::vector<Lit>& b) {
    const size_t w = std::max(a.size(), b.size());
    std::vector<Lit> nb(w);
    for (size_t i = 0; i < w; ++i) nb[i] = CDCLSolver::neg(bit_at(b, i));
    std::vector<Lit> diff;
    Lit cout = sat.false_lit();
    add_adder(a, nb, sat.true_lit(), diff, &cout, nullptr);
    return CDCLSolver::neg(cout);
}

CDCLSolver::Lit BitBlaster::blast_slt(const std::vector<Lit>& a, const std::vector<Lit>& b) {
    const size_t w = std::max(a.size(), b.size());
    if (w == 0) return sat.false_lit();
    std::vector<Lit> sa(w), sb(w);
    for (size_t i = 0; i < w; ++i) {
        sa[i] = bit_at(a, i);
        sb[i] = bit_at(b, i);
    }
    sa[w - 1] = CDCLSolver::neg(sa[w - 1]);
    sb[w - 1] = CDCLSolver::neg(sb[w - 1]);
    return blast_ult(sa, sb);
}

CDCLSolver::Lit BitBlaster::blast_eq(const std::vector<Lit>& a, const std::vector<Lit>& b) {
    const size_t w = std::max(a.size(), b.size());
    Lit acc = sat.true_lit();
    for (size_t i = 0; i < w; ++i) {
        Lit eq_i = CDCLSolver::neg(sat.mk_xor(bit_at(a, i), bit_at(b, i)));
        acc = sat.mk_and(acc, eq_i);
    }
    return acc;
}

} // namespace brass::verify
