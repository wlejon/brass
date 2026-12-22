#include "bv_simplex_internal.hpp"
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace brass::verify {

using namespace simplex_detail;

uint32_t LraSimplex::add_var(bool is_int, int64_t lo, bool has_lo, int64_t hi, bool has_hi) {
    uint32_t id = static_cast<uint32_t>(state_.is_int.size());
    state_.is_int.push_back(is_int);
    state_.is_basic.push_back(false);
    state_.is_slack.push_back(false);
    spec_.is_int.push_back(is_int);

    if ((has_lo && !in_mag_bound(static_cast<i128>(lo), kMaxRatMag)) ||
        (has_hi && !in_mag_bound(static_cast<i128>(hi), kMaxRatMag))) {
        state_.overflow = true;
    }

    Bound lo_b{false, {lo, 1}, UINT32_MAX, {1, 1}};
    Bound hi_b{false, {hi, 1}, UINT32_MAX, {1, 1}};
    if (has_lo) {
        uint32_t idx = static_cast<uint32_t>(spec_.inequalities.size());
        LinearInequality li;
        li.terms.push_back({id, -1});
        li.rhs = -static_cast<i128>(lo);
        spec_.inequalities.push_back(std::move(li));
        lo_b = Bound{true, {lo, 1}, idx, {1, 1}};
    }
    if (has_hi) {
        uint32_t idx = static_cast<uint32_t>(spec_.inequalities.size());
        LinearInequality li;
        li.terms.push_back({id, 1});
        li.rhs = static_cast<i128>(hi);
        spec_.inequalities.push_back(std::move(li));
        hi_b = Bound{true, {hi, 1}, idx, {1, 1}};
    }
    state_.lo.push_back(lo_b);
    state_.hi.push_back(hi_b);

    Rational init{0, 1};
    if (!state_.overflow && has_lo && has_hi && lo > hi && !state_.trivial_unsat) {
        state_.trivial_unsat = true;
        state_.trivial_kind = LiaProofNode::Kind::Farkas;
        state_.trivial_ineq_a = hi_b.ineq_idx;
        state_.trivial_scale_a = {1, 1};
        state_.trivial_ineq_b = lo_b.ineq_idx;
        state_.trivial_scale_b = {1, 1};
    }
    if (has_lo && init.num < lo) init = {lo, 1};
    if (has_hi && rat_cmp(init, Rational{hi, 1}) > 0) init = {hi, 1};
    state_.val.push_back(init);
    return id;
}

bool LraSimplex::add_linear_le(const std::vector<std::pair<uint32_t, int64_t>>& terms, int64_t rhs) {
    if (!in_mag_bound(static_cast<i128>(rhs), kMaxRatMag)) {
        state_.overflow = true;
        return false;
    }
    std::vector<std::pair<uint32_t, i128>> comb;
    for (auto [v, c] : terms) {
        if (v >= state_.is_int.size()) return false;
        if (c == 0) continue;
        bool merged = false;
        for (auto& kv : comb) {
            if (kv.first == v) {
                kv.second += static_cast<i128>(c);
                merged = true;
                break;
            }
        }
        if (!merged) comb.push_back({v, static_cast<i128>(c)});
    }
    comb.erase(std::remove_if(comb.begin(), comb.end(),
                              [](const auto& kv) { return kv.second == 0; }),
               comb.end());

    for (const auto& [v, c] : comb) {
        (void)v;
        if (!in_mag_bound(c, kMaxRatMag)) {
            state_.overflow = true;
            return false;
        }
    }

    // GCD tightening for pure integer rows: sum((c_i/g) * x_i) <= floor(rhs / g)
    bool all_int = !comb.empty();
    i128 row_gcd = 0;
    for (const auto& [v, c] : comb) {
        if (!state_.is_int[v]) { all_int = false; break; }
        row_gcd = (row_gcd == 0) ? abs128_safe(c) : gcd128_safe(row_gcd, c);
    }
    const i128 applied_gcd = (all_int && row_gcd > 1) ? row_gcd : 1;

    const uint32_t ineq_idx = static_cast<uint32_t>(spec_.inequalities.size());
    {
        LinearInequality li;
        li.terms = comb;
        li.rhs = rhs;
        li.gcd_divisor = applied_gcd;
        spec_.inequalities.push_back(std::move(li));
    }

    if (comb.empty()) {
        if (0 > rhs && !state_.trivial_unsat) {
            state_.trivial_unsat = true;
            state_.trivial_kind = LiaProofNode::Kind::Farkas;
            state_.trivial_ineq_a = ineq_idx;
            state_.trivial_scale_a = {1, 1};
            state_.trivial_ineq_b = UINT32_MAX;
        }
        return true;
    }

    i128 eff_rhs = rhs;
    if (applied_gcd > 1) {
        for (auto& kv : comb) kv.second /= applied_gcd;
        eff_rhs = rat_floor(Rational{rhs, applied_gcd});
    }
    if (!in_mag_bound(eff_rhs, kMaxRatMag)) {
        state_.overflow = true;
        return false;
    }

    if (comb.size() == 1) {
        uint32_t v = comb[0].first;
        i128 c = comb[0].second;
        Rational bnd;
        if (!rat_norm(bnd, eff_rhs, c)) {
            state_.overflow = true;
            return false;
        }
        Rational scale;
        if (!rat_norm(scale, 1, abs128_safe(c))) {
            state_.overflow = true;
            return false;
        }
        if (c > 0) {
            if (!state_.hi[v].has || rat_cmp(bnd, state_.hi[v].val) < 0) {
                state_.hi[v] = {true, bnd, ineq_idx, scale};
                if (!state_.is_basic[v] && rat_cmp(state_.val[v], bnd) > 0) state_.val[v] = bnd;
            }
        } else {
            if (!state_.lo[v].has || rat_cmp(bnd, state_.lo[v].val) > 0) {
                state_.lo[v] = {true, bnd, ineq_idx, scale};
                if (!state_.is_basic[v] && rat_cmp(state_.val[v], bnd) < 0) state_.val[v] = bnd;
            }
        }
        if (state_.lo[v].has && state_.hi[v].has &&
            rat_cmp(state_.lo[v].val, state_.hi[v].val) > 0 && !state_.trivial_unsat) {
            state_.trivial_unsat = true;
            state_.trivial_kind = LiaProofNode::Kind::Farkas;
            state_.trivial_ineq_a = state_.hi[v].ineq_idx;
            state_.trivial_scale_a = state_.hi[v].scale;
            state_.trivial_ineq_b = state_.lo[v].ineq_idx;
            state_.trivial_scale_b = state_.lo[v].scale;
        }
        return true;
    }

    // Create slack var s = sum(c_i * x_i), bound s <= eff_rhs
    uint32_t s = static_cast<uint32_t>(state_.is_int.size());
    state_.is_int.push_back(false);
    state_.is_basic.push_back(true);
    state_.is_slack.push_back(true);
    state_.lo.push_back(Bound{false, {0, 1}, UINT32_MAX, {1, 1}});
    state_.hi.push_back(Bound{true, {eff_rhs, 1}, ineq_idx, {1, 1}});

    // Expand basic variables in comb in terms of non-basic variables
    std::unordered_map<uint32_t, Rational> row_map;
    for (auto [v, c] : comb) {
        Rational rc{c, 1};
        if (!state_.is_basic[v]) {
            Rational cur = row_map.count(v) ? row_map[v] : Rational{0, 1};
            if (!rat_add(cur, rc, cur)) { state_.overflow = true; return false; }
            row_map[v] = cur;
        } else {
            for (const auto& r : state_.rows) {
                if (r.basic_var != v) continue;
                for (const auto& [nb, rcoeff] : r.coeffs) {
                    Rational term;
                    if (!rat_mul(rc, rcoeff, term)) { state_.overflow = true; return false; }
                    Rational cur = row_map.count(nb) ? row_map[nb] : Rational{0, 1};
                    if (!rat_add(cur, term, cur)) { state_.overflow = true; return false; }
                    row_map[nb] = cur;
                }
                break;
            }
        }
    }

    Row nr;
    nr.basic_var = s;
    Rational sval{0, 1};
    for (const auto& [nb, coeff] : row_map) {
        if (coeff.num != 0) {
            nr.coeffs.push_back({nb, coeff});
            Rational prod;
            if (!rat_mul(coeff, state_.val[nb], prod) || !rat_add(sval, prod, sval)) {
                state_.overflow = true;
                return false;
            }
        }
    }
    std::sort(nr.coeffs.begin(), nr.coeffs.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    state_.val.push_back(sval);
    state_.rows.push_back(std::move(nr));
    return true;
}

bool LraSimplex::add_linear_ge(const std::vector<std::pair<uint32_t, int64_t>>& terms, int64_t rhs) {
    if (rhs == INT64_MIN) { state_.overflow = true; return false; }
    std::vector<std::pair<uint32_t, int64_t>> neg;
    neg.reserve(terms.size());
    for (auto [v, c] : terms) {
        if (c == INT64_MIN) { state_.overflow = true; return false; }
        neg.push_back({v, -c});
    }
    return add_linear_le(neg, -rhs);
}

bool LraSimplex::add_linear_eq(const std::vector<std::pair<uint32_t, int64_t>>& terms, int64_t rhs) {
    if (!in_mag_bound(static_cast<i128>(rhs), kMaxRatMag)) {
        state_.overflow = true;
        return false;
    }
    std::vector<std::pair<uint32_t, i128>> comb;
    for (auto [v, c] : terms) {
        if (v >= state_.is_int.size()) return false;
        if (c == 0) continue;
        bool merged = false;
        for (auto& kv : comb) {
            if (kv.first == v) { kv.second += static_cast<i128>(c); merged = true; break; }
        }
        if (!merged) comb.push_back({v, static_cast<i128>(c)});
    }
    comb.erase(std::remove_if(comb.begin(), comb.end(),
                              [](const auto& kv) { return kv.second == 0; }),
               comb.end());

    for (const auto& [v, c] : comb) {
        (void)v;
        if (!in_mag_bound(c, kMaxRatMag)) {
            state_.overflow = true;
            return false;
        }
    }

    bool all_int = !comb.empty();
    i128 g = 0;
    for (const auto& [v, c] : comb) {
        if (!state_.is_int[v]) { all_int = false; break; }
        g = (g == 0) ? abs128_safe(c) : gcd128_safe(g, c);
    }
    if (all_int && g > 1 && (abs128_safe(rhs) % g) != 0) {
        const uint32_t eq_idx = static_cast<uint32_t>(spec_.inequalities.size());
        LinearInequality eq_li;
        eq_li.terms = std::move(comb);
        eq_li.rhs = rhs;
        eq_li.gcd_divisor = 1;
        eq_li.is_equality = true;
        spec_.inequalities.push_back(std::move(eq_li));
        if (!state_.trivial_unsat) {
            state_.trivial_unsat = true;
            state_.trivial_kind = LiaProofNode::Kind::GcdEq;
            state_.trivial_ineq_a = eq_idx;
        }
        return true;
    }
    return add_linear_le(terms, rhs) && add_linear_ge(terms, rhs);
}

SimplexStatus LraSimplex::solve_lra_state(State& st, uint32_t max_pivots, LiaProofNode* out_proof) {
    if (st.overflow) return SimplexStatus::Unknown;
    if (st.trivial_unsat) {
        if (out_proof) {
            out_proof->kind = st.trivial_kind;
            if (st.trivial_kind == LiaProofNode::Kind::GcdEq) {
                out_proof->gcd_ineq_index = st.trivial_ineq_a;
            } else if (st.trivial_kind == LiaProofNode::Kind::Farkas) {
                out_proof->farkas.multipliers.clear();
                if (st.trivial_ineq_a != UINT32_MAX) {
                    out_proof->farkas.multipliers.push_back({st.trivial_ineq_a, st.trivial_scale_a});
                }
                if (st.trivial_ineq_b != UINT32_MAX) {
                    out_proof->farkas.multipliers.push_back({st.trivial_ineq_b, st.trivial_scale_b});
                }
            }
        }
        return SimplexStatus::Unsat;
    }

    const size_t nvars = st.is_int.size();
    for (size_t v = 0; v < nvars; ++v) {
        if (st.lo[v].has && st.hi[v].has && rat_cmp(st.lo[v].val, st.hi[v].val) > 0) {
            if (out_proof) {
                out_proof->kind = LiaProofNode::Kind::Farkas;
                out_proof->farkas.multipliers.clear();
                out_proof->farkas.multipliers.push_back({st.hi[v].ineq_idx, st.hi[v].scale});
                out_proof->farkas.multipliers.push_back({st.lo[v].ineq_idx, st.lo[v].scale});
            }
            return SimplexStatus::Unsat;
        }
        if (!st.is_basic[v]) {
            if (st.lo[v].has && rat_cmp(st.val[v], st.lo[v].val) < 0) st.val[v] = st.lo[v].val;
            if (st.hi[v].has && rat_cmp(st.val[v], st.hi[v].val) > 0) st.val[v] = st.hi[v].val;
        }
    }

    auto recompute_basic_vals = [&]() -> bool {
        for (const auto& r : st.rows) {
            Rational s{0, 1};
            for (const auto& [nb, c] : r.coeffs) {
                Rational prod;
                if (!rat_mul(c, st.val[nb], prod) || !rat_add(s, prod, s)) {
                    st.overflow = true;
                    return false;
                }
            }
            st.val[r.basic_var] = s;
        }
        return true;
    };

    if (!recompute_basic_vals()) return SimplexStatus::Unknown;

    for (uint32_t iter = 0; iter < max_pivots; ++iter) {
        size_t best_row = SIZE_MAX;
        uint32_t best_bvar = UINT32_MAX;
        bool need_up = false;

        for (size_t ri = 0; ri < st.rows.size(); ++ri) {
            uint32_t bv = st.rows[ri].basic_var;
            bool viol_lo = st.lo[bv].has && rat_cmp(st.val[bv], st.lo[bv].val) < 0;
            bool viol_hi = st.hi[bv].has && rat_cmp(st.val[bv], st.hi[bv].val) > 0;
            if ((viol_lo || viol_hi) && bv < best_bvar) {
                best_bvar = bv;
                best_row = ri;
                need_up = viol_lo;
            }
        }

        if (best_row == SIZE_MAX) {
            return SimplexStatus::Sat;
        }

        uint32_t enter_var = UINT32_MAX;
        Rational enter_coeff{0, 1};
        for (const auto& [nb, coeff] : st.rows[best_row].coeffs) {
            if (coeff.num == 0) continue;
            bool pos = coeff.num > 0;
            bool can_inc = !st.hi[nb].has || rat_cmp(st.val[nb], st.hi[nb].val) < 0;
            bool can_dec = !st.lo[nb].has || rat_cmp(st.val[nb], st.lo[nb].val) > 0;
            bool eligible = need_up ? (pos ? can_inc : can_dec) : (pos ? can_dec : can_inc);
            if (eligible && nb < enter_var) {
                enter_var = nb;
                enter_coeff = coeff;
            }
        }

        if (enter_var == UINT32_MAX) {
            if (out_proof) {
                std::unordered_map<uint32_t, Rational> mults;
                auto add_var_term = [&](uint32_t v, const Rational& alpha) -> bool {
                    if (alpha.num == 0) return true;
                    const Bound& bnd = (alpha.num > 0) ? st.hi[v] : st.lo[v];
                    if (!bnd.has || bnd.ineq_idx == UINT32_MAX) return false;
                    if (!in_mag_bound(alpha.num, kMaxRatMag)) return false;
                    Rational mag{abs128_safe(alpha.num), alpha.den};
                    Rational lam;
                    if (!rat_mul(mag, bnd.scale, lam)) return false;
                    auto it = mults.find(bnd.ineq_idx);
                    if (it == mults.end()) {
                        mults.emplace(bnd.ineq_idx, lam);
                    } else {
                        Rational sum;
                        if (!rat_add(it->second, lam, sum)) return false;
                        it->second = sum;
                    }
                    return true;
                };

                bool cert_ok = add_var_term(best_bvar, need_up ? Rational{-1, 1} : Rational{1, 1});
                for (const auto& [nb, coeff] : st.rows[best_row].coeffs) {
                    if (!cert_ok) break;
                    if (!in_mag_bound(coeff.num, kMaxRatMag)) { cert_ok = false; break; }
                    Rational alpha = need_up ? coeff : Rational{-coeff.num, coeff.den};
                    cert_ok = add_var_term(nb, alpha);
                }
                if (!cert_ok) return SimplexStatus::Unknown;

                out_proof->kind = LiaProofNode::Kind::Farkas;
                out_proof->farkas.multipliers.clear();
                out_proof->farkas.multipliers.reserve(mults.size());
                for (const auto& [idx, lam] : mults) {
                    out_proof->farkas.multipliers.push_back({idx, lam});
                }
                std::sort(out_proof->farkas.multipliers.begin(), out_proof->farkas.multipliers.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
            }
            return SimplexStatus::Unsat;
        }

        Rational target_bval = need_up ? st.lo[best_bvar].val : st.hi[best_bvar].val;
        Rational delta_b;
        if (!rat_sub(target_bval, st.val[best_bvar], delta_b)) return SimplexStatus::Unknown;
        Rational theta;
        if (!rat_div(delta_b, enter_coeff, theta)) return SimplexStatus::Unknown;
        Rational new_enter_val;
        if (!rat_add(st.val[enter_var], theta, new_enter_val)) return SimplexStatus::Unknown;

        std::vector<std::pair<uint32_t, Rational>> new_pivot_coeffs;
        Rational inv_ec;
        if (!rat_div(Rational{1, 1}, enter_coeff, inv_ec)) return SimplexStatus::Unknown;
        new_pivot_coeffs.push_back({best_bvar, inv_ec});
        for (const auto& [nb, c] : st.rows[best_row].coeffs) {
            if (nb == enter_var) continue;
            Rational q;
            if (!rat_div(c, enter_coeff, q)) return SimplexStatus::Unknown;
            q.num = -q.num;
            if (q.num != 0) new_pivot_coeffs.push_back({nb, q});
        }
        std::sort(new_pivot_coeffs.begin(), new_pivot_coeffs.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        for (size_t ri = 0; ri < st.rows.size(); ++ri) {
            if (ri == best_row) continue;
            auto& rc = st.rows[ri].coeffs;
            Rational c_enter{0, 1};
            bool found = false;
            for (const auto& kv : rc) {
                if (kv.first == enter_var) {
                    c_enter = kv.second;
                    found = true;
                    break;
                }
            }
            if (!found || c_enter.num == 0) continue;

            std::unordered_map<uint32_t, Rational> m;
            for (const auto& [k, v] : rc) {
                if (k != enter_var) m[k] = v;
            }
            for (const auto& [k, piv_v] : new_pivot_coeffs) {
                Rational add_term;
                if (!rat_mul(c_enter, piv_v, add_term)) return SimplexStatus::Unknown;
                Rational cur = m.count(k) ? m[k] : Rational{0, 1};
                if (!rat_add(cur, add_term, cur)) return SimplexStatus::Unknown;
                m[k] = cur;
            }
            rc.clear();
            for (const auto& [k, v] : m) {
                if (v.num != 0) rc.push_back({k, v});
            }
            std::sort(rc.begin(), rc.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
        }

        st.rows[best_row].basic_var = enter_var;
        st.rows[best_row].coeffs = std::move(new_pivot_coeffs);
        st.is_basic[best_bvar] = false;
        st.is_basic[enter_var] = true;
        st.val[best_bvar] = target_bval;
        st.val[enter_var] = new_enter_val;
        if (!recompute_basic_vals()) return SimplexStatus::Unknown;
    }

    return SimplexStatus::Unknown;
}

SimplexStatus LraSimplex::solve_lia_state(
    State& st,
    uint32_t max_bb_nodes,
    uint32_t base_ineq_count,
    LiaProofNode* out_proof
) {
    struct Frame {
        State st;
        uint32_t ineq_count = 0;
        LiaProofNode* proof_dst = nullptr;
    };
    std::vector<Frame> stack;
    stack.push_back(Frame{st, base_ineq_count, out_proof});
    uint32_t explored = 0;
    bool saw_unknown = false;

    while (!stack.empty()) {
        if (explored >= max_bb_nodes) {
            saw_unknown = true;
            break;
        }
        Frame frame = std::move(stack.back());
        stack.pop_back();
        State cur = std::move(frame.st);
        ++explored;

        SimplexStatus lra = solve_lra_state(cur, 4096, frame.proof_dst);
        if (lra == SimplexStatus::Unsat) continue;
        if (lra == SimplexStatus::Unknown) {
            saw_unknown = true;
            continue;
        }

        uint32_t frac_var = UINT32_MAX;
        for (uint32_t v = 0; v < static_cast<uint32_t>(cur.is_int.size()); ++v) {
            if (!cur.is_int[v]) continue;
            if (cur.val[v].den != 1) {
                frac_var = v;
                break;
            }
        }
        if (frac_var == UINT32_MAX) {
            st = std::move(cur);
            return SimplexStatus::Sat;
        }

        i128 fl = rat_floor(cur.val[frac_var]);
        if (!in_mag_bound(fl, kMaxRatMag / 2)) {
            saw_unknown = true;
            continue;
        }

        const uint32_t split_ineq_idx = frame.ineq_count;
        LiaProofNode* left_dst = nullptr;
        LiaProofNode* right_dst = nullptr;
        if (frame.proof_dst) {
            frame.proof_dst->kind = LiaProofNode::Kind::Branch;
            frame.proof_dst->split_var = frac_var;
            frame.proof_dst->split_floor = fl;
            frame.proof_dst->left = std::make_unique<LiaProofNode>();
            frame.proof_dst->right = std::make_unique<LiaProofNode>();
            left_dst = frame.proof_dst->left.get();
            right_dst = frame.proof_dst->right.get();
        }

        State left_st = cur;
        Rational fl_r{fl, 1};
        if (!left_st.hi[frac_var].has || rat_cmp(fl_r, left_st.hi[frac_var].val) < 0) {
            left_st.hi[frac_var] = {true, fl_r, split_ineq_idx, {1, 1}};
            if (!left_st.is_basic[frac_var]) left_st.val[frac_var] = fl_r;
        }

        State right_st = std::move(cur);
        Rational cl_r{fl + 1, 1};
        if (!right_st.lo[frac_var].has || rat_cmp(cl_r, right_st.lo[frac_var].val) > 0) {
            right_st.lo[frac_var] = {true, cl_r, split_ineq_idx, {1, 1}};
            if (!right_st.is_basic[frac_var]) right_st.val[frac_var] = cl_r;
        }

        stack.push_back(Frame{std::move(right_st), split_ineq_idx + 1u, right_dst});
        stack.push_back(Frame{std::move(left_st), split_ineq_idx + 1u, left_dst});
    }

    return saw_unknown ? SimplexStatus::Unknown : SimplexStatus::Unsat;
}

SimplexStatus LraSimplex::check_lra() {
    return solve_lra_state(state_, 4096, nullptr);
}

SimplexStatus LraSimplex::check_lia(uint32_t max_bb_nodes) {
    return solve_lia_state(state_, max_bb_nodes, static_cast<uint32_t>(spec_.inequalities.size()), nullptr);
}

SimplexStatus LraSimplex::check_lra_certified(LiaProofNode& out_proof) {
    out_proof = LiaProofNode{};
    return solve_lra_state(state_, 4096, &out_proof);
}

SimplexStatus LraSimplex::check_lia_certified(LiaProofNode& out_proof, uint32_t max_bb_nodes) {
    out_proof = LiaProofNode{};
    return solve_lia_state(state_, max_bb_nodes, static_cast<uint32_t>(spec_.inequalities.size()), &out_proof);
}

int64_t LraSimplex::get_int_value(uint32_t var) const noexcept {
    if (var >= state_.val.size()) return 0;
    const auto& r = state_.val[var];
    i128 q = r.num / r.den;
    if (q < INT64_MIN) return INT64_MIN;
    if (q > INT64_MAX) return INT64_MAX;
    return static_cast<int64_t>(q);
}

double LraSimplex::get_double_value(uint32_t var) const noexcept {
    if (var >= state_.val.size()) return 0.0;
    const auto& r = state_.val[var];
    return i128_to_double(r.num) / i128_to_double(r.den);
}

} // namespace brass::verify
