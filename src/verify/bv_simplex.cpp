#include <brass/verify/bv_simplex.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace brass::verify {

namespace {

constexpr __int128 kMaxRatMag = (static_cast<__int128>(1) << 100);

__int128 abs128(__int128 x) noexcept { return x < 0 ? -x : x; }

__int128 gcd128(__int128 a, __int128 b) noexcept {
    a = abs128(a);
    b = abs128(b);
    while (b != 0) {
        __int128 t = a % b;
        a = b;
        b = t;
    }
    return a == 0 ? 1 : a;
}

template <typename Rat>
bool rat_norm(Rat& r, __int128 n, __int128 d) noexcept {
    if (d == 0) return false;
    if (d < 0) {
        n = -n;
        d = -d;
    }
    if (n == 0) {
        r.num = 0;
        r.den = 1;
        return true;
    }
    __int128 g = gcd128(n, d);
    n /= g;
    d /= g;
    if (abs128(n) > kMaxRatMag || d > kMaxRatMag) return false;
    r.num = n;
    r.den = d;
    return true;
}

template <typename Rat>
bool rat_add(const Rat& a, const Rat& b, Rat& out) noexcept {
    if (a.num == 0) { out = b; return true; }
    if (b.num == 0) { out = a; return true; }
    __int128 g = gcd128(a.den, b.den);
    __int128 ad = a.den / g;
    __int128 bd = b.den / g;
    if (abs128(a.num) > kMaxRatMag / std::max<__int128>(1, bd) ||
        abs128(b.num) > kMaxRatMag / std::max<__int128>(1, ad) ||
        ad > kMaxRatMag / std::max<__int128>(1, b.den)) {
        return false;
    }
    return rat_norm(out, a.num * bd + b.num * ad, ad * b.den);
}

template <typename Rat>
bool rat_sub(const Rat& a, const Rat& b, Rat& out) noexcept {
    Rat nb{-b.num, b.den};
    return rat_add(a, nb, out);
}

template <typename Rat>
bool rat_mul(const Rat& a, const Rat& b, Rat& out) noexcept {
    if (a.num == 0 || b.num == 0) { out = {0, 1}; return true; }
    __int128 g1 = gcd128(a.num, b.den);
    __int128 g2 = gcd128(b.num, a.den);
    __int128 na = a.num / g1;
    __int128 db = b.den / g1;
    __int128 nb = b.num / g2;
    __int128 da = a.den / g2;
    if (abs128(na) > kMaxRatMag / std::max<__int128>(1, abs128(nb)) ||
        da > kMaxRatMag / std::max<__int128>(1, db)) {
        return false;
    }
    return rat_norm(out, na * nb, da * db);
}

template <typename Rat>
bool rat_div(const Rat& a, const Rat& b, Rat& out) noexcept {
    if (b.num == 0) return false;
    Rat inv{b.den, b.num};
    return rat_mul(a, inv, out);
}

template <typename Rat>
int rat_cmp(const Rat& a, const Rat& b) noexcept {
    if (a.num == b.num && a.den == b.den) return 0;
    // Both den > 0
    __int128 lhs = a.num * b.den;
    __int128 rhs = b.num * a.den;
    if (lhs < rhs) return -1;
    if (lhs > rhs) return 1;
    return 0;
}

template <typename Rat>
__int128 rat_floor(const Rat& a) noexcept {
    if (a.den == 1) return a.num;
    __int128 q = a.num / a.den;
    __int128 r = a.num % a.den;
    if (r < 0) q -= 1;
    return q;
}

} // namespace

uint32_t LraSimplex::add_var(bool is_int, int64_t lo, bool has_lo, int64_t hi, bool has_hi) {
    uint32_t id = static_cast<uint32_t>(state_.is_int.size());
    state_.is_int.push_back(is_int);
    state_.is_basic.push_back(false);
    state_.lo.push_back(Bound{has_lo, {lo, 1}});
    state_.hi.push_back(Bound{has_hi, {hi, 1}});
    Rational init{0, 1};
    if (has_lo && has_hi && lo > hi) state_.trivial_unsat = true;
    if (has_lo && init.num < lo) init = {lo, 1};
    if (has_hi && rat_cmp(init, Rational{hi, 1}) > 0) init = {hi, 1};
    state_.val.push_back(init);
    return id;
}

bool LraSimplex::add_linear_le(const std::vector<std::pair<uint32_t, int64_t>>& terms, int64_t rhs) {
    std::vector<std::pair<uint32_t, __int128>> comb;
    for (auto [v, c] : terms) {
        if (v >= state_.is_int.size()) return false;
        if (c == 0) continue;
        bool merged = false;
        for (auto& kv : comb) {
            if (kv.first == v) {
                kv.second += c;
                merged = true;
                break;
            }
        }
        if (!merged) comb.push_back({v, c});
    }
    comb.erase(std::remove_if(comb.begin(), comb.end(),
                              [](const auto& kv) { return kv.second == 0; }),
               comb.end());

    if (comb.empty()) {
        if (0 > rhs) state_.trivial_unsat = true;
        return true;
    }

    // GCD tightening for pure integer rows: sum((c_i/g) * x_i) <= floor(rhs / g)
    bool all_int = true;
    __int128 row_gcd = 0;
    for (const auto& [v, c] : comb) {
        if (!state_.is_int[v]) { all_int = false; break; }
        row_gcd = (row_gcd == 0) ? abs128(c) : gcd128(row_gcd, c);
    }
    __int128 eff_rhs = rhs;
    if (all_int && row_gcd > 1) {
        for (auto& kv : comb) kv.second /= row_gcd;
        eff_rhs = rat_floor(Rational{rhs, row_gcd});
    }

    if (comb.size() == 1) {
        uint32_t v = comb[0].first;
        __int128 c = comb[0].second;
        Rational bnd;
        if (!rat_norm(bnd, eff_rhs, c)) {
            state_.overflow = true;
            return false;
        }
        if (c > 0) {
            if (!state_.hi[v].has || rat_cmp(bnd, state_.hi[v].val) < 0) {
                state_.hi[v] = {true, bnd};
                if (!state_.is_basic[v] && rat_cmp(state_.val[v], bnd) > 0) state_.val[v] = bnd;
            }
        } else {
            if (!state_.lo[v].has || rat_cmp(bnd, state_.lo[v].val) > 0) {
                state_.lo[v] = {true, bnd};
                if (!state_.is_basic[v] && rat_cmp(state_.val[v], bnd) < 0) state_.val[v] = bnd;
            }
        }
        if (state_.lo[v].has && state_.hi[v].has && rat_cmp(state_.lo[v].val, state_.hi[v].val) > 0) {
            state_.trivial_unsat = true;
        }
        return true;
    }

    // Create slack var s = sum(c_i * x_i), bound s <= eff_rhs
    uint32_t s = static_cast<uint32_t>(state_.is_int.size());
    state_.is_int.push_back(false);
    state_.is_basic.push_back(true);
    state_.lo.push_back(Bound{false, {0, 1}});
    state_.hi.push_back(Bound{true, {eff_rhs, 1}});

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
    bool all_int = !terms.empty();
    __int128 g = 0;
    for (auto [v, c] : terms) {
        if (v < state_.is_int.size() && !state_.is_int[v]) { all_int = false; break; }
        if (c != 0) g = (g == 0) ? abs128(c) : gcd128(g, c);
    }
    if (all_int && g > 1 && (abs128(rhs) % g) != 0) {
        state_.trivial_unsat = true;
        return true;
    }
    return add_linear_le(terms, rhs) && add_linear_ge(terms, rhs);
}

SimplexStatus LraSimplex::solve_lra_state(State& st, uint32_t max_pivots) {
    if (st.overflow) return SimplexStatus::Unknown;
    if (st.trivial_unsat) return SimplexStatus::Unsat;

    const size_t nvars = st.is_int.size();
    for (size_t v = 0; v < nvars; ++v) {
        if (st.lo[v].has && st.hi[v].has && rat_cmp(st.lo[v].val, st.hi[v].val) > 0) {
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
        // Bland's rule: pick smallest basic_var index whose value violates its bounds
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

        // Pick smallest non-basic variable j in row that can move in needed direction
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
            return SimplexStatus::Unsat;
        }

        // Pivot: swap basic_var (best_bvar) and enter_var
        Rational target_bval = need_up ? st.lo[best_bvar].val : st.hi[best_bvar].val;
        Rational delta_b;
        if (!rat_sub(target_bval, st.val[best_bvar], delta_b)) return SimplexStatus::Unknown;
        Rational theta;
        if (!rat_div(delta_b, enter_coeff, theta)) return SimplexStatus::Unknown;
        Rational new_enter_val;
        if (!rat_add(st.val[enter_var], theta, new_enter_val)) return SimplexStatus::Unknown;

        // Update row best_row: enter_var = (1/enter_coeff) * best_bvar - sum_{k != enter} (c_k / enter_coeff) * x_k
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

        // Substitute enter_var out of every other row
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

SimplexStatus LraSimplex::solve_lia_state(State& st, uint32_t max_bb_nodes) {
    struct Frame {
        State st;
    };
    std::vector<Frame> stack;
    stack.push_back(Frame{st});
    uint32_t explored = 0;
    bool saw_unknown = false;

    while (!stack.empty()) {
        if (explored >= max_bb_nodes) {
            saw_unknown = true;
            break;
        }
        State cur = std::move(stack.back().st);
        stack.pop_back();
        ++explored;

        SimplexStatus lra = solve_lra_state(cur);
        if (lra == SimplexStatus::Unsat) continue;
        if (lra == SimplexStatus::Unknown) {
            saw_unknown = true;
            continue;
        }

        // Tighten integer variable bounds and pick first non-integer variable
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

        __int128 fl = rat_floor(cur.val[frac_var]);
        if (abs128(fl) > kMaxRatMag / 2) {
            saw_unknown = true;
            continue;
        }
        State left_st = cur;
        Rational fl_r{fl, 1};
        if (!left_st.hi[frac_var].has || rat_cmp(fl_r, left_st.hi[frac_var].val) < 0) {
            left_st.hi[frac_var] = {true, fl_r};
            if (!left_st.is_basic[frac_var]) left_st.val[frac_var] = fl_r;
        }

        State right_st = std::move(cur);
        Rational cl_r{fl + 1, 1};
        if (!right_st.lo[frac_var].has || rat_cmp(cl_r, right_st.lo[frac_var].val) > 0) {
            right_st.lo[frac_var] = {true, cl_r};
            if (!right_st.is_basic[frac_var]) right_st.val[frac_var] = cl_r;
        }

        stack.push_back(Frame{std::move(right_st)});
        stack.push_back(Frame{std::move(left_st)});
    }

    return saw_unknown ? SimplexStatus::Unknown : SimplexStatus::Unsat;
}

SimplexStatus LraSimplex::check_lra() {
    return solve_lra_state(state_);
}

SimplexStatus LraSimplex::check_lia(uint32_t max_bb_nodes) {
    return solve_lia_state(state_, max_bb_nodes);
}

int64_t LraSimplex::get_int_value(uint32_t var) const noexcept {
    if (var >= state_.val.size()) return 0;
    const auto& r = state_.val[var];
    __int128 q = r.num / r.den;
    if (q < INT64_MIN) return INT64_MIN;
    if (q > INT64_MAX) return INT64_MAX;
    return static_cast<int64_t>(q);
}

double LraSimplex::get_double_value(uint32_t var) const noexcept {
    if (var >= state_.val.size()) return 0.0;
    const auto& r = state_.val[var];
    return static_cast<double>(r.num) / static_cast<double>(r.den);
}

namespace {

struct AffineExpr {
    __int128 constant = 0;
    std::vector<std::pair<uint32_t, __int128>> coeffs; // var_idx -> coeff
    __int128 smin = 0;
    __int128 smax = 0;
};

bool add_affine(const AffineExpr& a, const AffineExpr& b, bool sub, AffineExpr& out) {
    out.constant = sub ? (a.constant - b.constant) : (a.constant + b.constant);
    if (abs128(out.constant) > kMaxRatMag / 8) return false;
    out.coeffs = a.coeffs;
    for (auto [v, c] : b.coeffs) {
        __int128 sc = sub ? -c : c;
        bool merged = false;
        for (auto& kv : out.coeffs) {
            if (kv.first == v) {
                kv.second += sc;
                if (abs128(kv.second) > kMaxRatMag / 8) return false;
                merged = true;
                break;
            }
        }
        if (!merged) out.coeffs.push_back({v, sc});
    }
    out.coeffs.erase(std::remove_if(out.coeffs.begin(), out.coeffs.end(),
                                    [](const auto& kv) { return kv.second == 0; }),
                     out.coeffs.end());
    out.smin = sub ? (a.smin - b.smax) : (a.smin + b.smin);
    out.smax = sub ? (a.smax - b.smin) : (a.smax + b.smax);
    return true;
}

bool bv_bounds_for_width(uint32_t w, bool is_unsigned, __int128& out_lo, __int128& out_hi) noexcept {
    if (w == 0 || w > 62) return false; // leave 63/64-bit full wraparound to CDCL unless proven bounded
    if (is_unsigned) {
        out_lo = 0;
        out_hi = (static_cast<__int128>(1) << w) - 1;
    } else {
        out_lo = -(static_cast<__int128>(1) << (w - 1));
        out_hi = (static_cast<__int128>(1) << (w - 1)) - 1;
    }
    return true;
}

} // namespace

SolveOutcome solve_linear_bv_simplex(const BVContext& ctx, BVNodeId bad_cond) {
    SolveOutcome out;
    const auto& nodes = ctx.nodes();
    if (bad_cond >= nodes.size() || nodes[bad_cond].width != 1) return out;
    if (ctx.vars().empty()) return out;

    for (const auto& v : ctx.vars()) {
        if (v.is_float || v.width == 0) return out;
    }

    // Track per-var representation mode (signed if extended via SExt, unsigned if ZExt or U*-compared)
    // Require consistent bounds and <= 62-bit arithmetic range so Add/Sub never wraps silently.
    std::vector<bool> var_seen(ctx.vars().size(), false);
    std::vector<bool> var_unsigned(ctx.vars().size(), false);
    std::vector<bool> var_signed(ctx.vars().size(), false);
    std::vector<uint32_t> var_width(ctx.vars().size(), 0);

    std::unordered_map<BVNodeId, AffineExpr> memo;
    auto extract_affine = [&](auto& self, BVNodeId id, AffineExpr& out_af) -> bool {
        if (id >= nodes.size()) return false;
        auto it = memo.find(id);
        if (it != memo.end()) { out_af = it->second; return true; }

        const BVNode& n = nodes[id];
        if (n.op == BVOp::Var) {
            uint32_t vi = static_cast<uint32_t>(n.imm);
            if (n.width > 62) return false;
            var_seen[vi] = true;
            var_signed[vi] = true;
            var_width[vi] = n.width;
            __int128 smin_w = -(static_cast<__int128>(1) << (n.width - 1));
            __int128 smax_w = (static_cast<__int128>(1) << (n.width - 1)) - 1;
            out_af = {0, {{vi, 1}}, smin_w, smax_w};
            memo.emplace(id, out_af);
            return true;
        }
        if (n.op == BVOp::Const) {
            if (n.width > 62) {
                int64_t sv = static_cast<int64_t>(n.imm);
                if (sv < -(1LL << 61) || sv > (1LL << 61)) return false;
                out_af = {sv, {}, sv, sv};
            } else {
                int64_t sv = sign_extend_bits(n.imm, n.width);
                out_af = {sv, {}, sv, sv};
            }
            memo.emplace(id, out_af);
            return true;
        }
        if (n.op == BVOp::SExt) {
            if (!self(self, n.a, out_af)) return false;
            if (nodes[n.a].op == BVOp::Var) {
                var_signed[static_cast<size_t>(nodes[n.a].imm)] = true;
            }
            memo.emplace(id, out_af);
            return true;
        }
        if (n.op == BVOp::ZExt) {
            if (nodes[n.a].op == BVOp::Var) {
                uint32_t vi = static_cast<uint32_t>(nodes[n.a].imm);
                if (nodes[n.a].width > 61) return false;
                var_seen[vi] = true;
                var_unsigned[vi] = true;
                var_width[vi] = nodes[n.a].width;
                __int128 uhi = (static_cast<__int128>(1) << nodes[n.a].width) - 1;
                out_af = {0, {{vi, 1}}, 0, uhi};
                memo.emplace(id, out_af);
                return true;
            }
            return false;
        }
        if (n.op == BVOp::Neg) {
            AffineExpr a;
            if (!self(self, n.a, a)) return false;
            __int128 wlo = -(static_cast<__int128>(1) << (std::min<uint32_t>(n.width, 63) - 1));
            if (a.smin <= wlo) return false; // INT_MIN negation wraps
            AffineExpr zero{0, {}, 0, 0};
            if (!add_affine(zero, a, true, out_af)) return false;
            memo.emplace(id, out_af);
            return true;
        }
        if (n.op == BVOp::Add || n.op == BVOp::Sub) {
            AffineExpr a, b;
            if (!self(self, n.a, a) || !self(self, n.b, b)) return false;
            if (!add_affine(a, b, n.op == BVOp::Sub, out_af)) return false;
            if (n.width >= 64) {
                __int128 lim = static_cast<__int128>(1) << 62;
                if (out_af.smin < -lim || out_af.smax > lim) return false;
            } else {
                __int128 wlo = -(static_cast<__int128>(1) << (n.width - 1));
                __int128 whi = (static_cast<__int128>(1) << (n.width - 1)) - 1;
                if (out_af.smin < wlo || out_af.smax > whi) return false;
            }
            memo.emplace(id, out_af);
            return true;
        }
        if (n.op == BVOp::Mul) {
            AffineExpr a, b;
            if (!self(self, n.a, a) || !self(self, n.b, b)) return false;
            if (!a.coeffs.empty() && !b.coeffs.empty()) return false;
            const AffineExpr& cst = a.coeffs.empty() ? a : b;
            const AffineExpr& lin = a.coeffs.empty() ? b : a;
            __int128 k = cst.constant;
            out_af.constant = lin.constant * k;
            if (abs128(out_af.constant) > kMaxRatMag / 8) return false;
            for (auto [v, c] : lin.coeffs) {
                __int128 nc = c * k;
                if (abs128(nc) > kMaxRatMag / 8) return false;
                out_af.coeffs.push_back({v, nc});
            }
            if (k >= 0) {
                out_af.smin = lin.smin * k;
                out_af.smax = lin.smax * k;
            } else {
                out_af.smin = lin.smax * k;
                out_af.smax = lin.smin * k;
            }
            if (n.width >= 64) {
                __int128 lim = static_cast<__int128>(1) << 62;
                if (out_af.smin < -lim || out_af.smax > lim) return false;
            } else {
                __int128 wlo = -(static_cast<__int128>(1) << (n.width - 1));
                __int128 whi = (static_cast<__int128>(1) << (n.width - 1)) - 1;
                if (out_af.smin < wlo || out_af.smax > whi) return false;
            }
            memo.emplace(id, out_af);
            return true;
        }
        if (n.op == BVOp::Shl && nodes[n.b].op == BVOp::Const) {
            uint64_t sh = nodes[n.b].imm;
            if (sh < 32 && sh < n.width) {
                AffineExpr a;
                if (!self(self, n.a, a)) return false;
                __int128 k = static_cast<__int128>(1) << sh;
                out_af.constant = a.constant * k;
                if (abs128(out_af.constant) > kMaxRatMag / 8) return false;
                for (auto [v, c] : a.coeffs) {
                    __int128 nc = c * k;
                    if (abs128(nc) > kMaxRatMag / 8) return false;
                    out_af.coeffs.push_back({v, nc});
                }
                out_af.smin = a.smin * k;
                out_af.smax = a.smax * k;
                if (n.width >= 64) {
                    __int128 lim = static_cast<__int128>(1) << 62;
                    if (out_af.smin < -lim || out_af.smax > lim) return false;
                } else {
                    __int128 wlo = -(static_cast<__int128>(1) << (n.width - 1));
                    __int128 whi = (static_cast<__int128>(1) << (n.width - 1)) - 1;
                    if (out_af.smin < wlo || out_af.smax > whi) return false;
                }
                memo.emplace(id, out_af);
                return true;
            }
            return false;
        }
        return false;
    };

    struct LinearConstraint {
        bool is_eq = false;
        std::vector<std::pair<uint32_t, int64_t>> terms; // <= rhs
        int64_t rhs = 0;
    };
    std::vector<LinearConstraint> lcs;

    std::vector<BVNodeId> stk = {bad_cond};
    while (!stk.empty()) {
        BVNodeId u = stk.back();
        stk.pop_back();
        const BVNode& n = nodes[u];
        if (n.op == BVOp::And && n.width == 1) {
            stk.push_back(n.a);
            stk.push_back(n.b);
            continue;
        }

        BVOp cmp_op = n.op;
        BVNodeId lhs_id = n.a, rhs_id = n.b;
        bool negated = false;
        if (n.op == BVOp::Not && nodes[n.a].width == 1) {
            const BVNode& inner = nodes[n.a];
            if (inner.op == BVOp::Eq || inner.op == BVOp::Ne ||
                inner.op == BVOp::Slt || inner.op == BVOp::Sle ||
                inner.op == BVOp::Sgt || inner.op == BVOp::Sge) {
                negated = true;
                cmp_op = inner.op;
                lhs_id = inner.a;
                rhs_id = inner.b;
            } else {
                return out;
            }
        }
        if (negated) {
            switch (cmp_op) {
                case BVOp::Ne: cmp_op = BVOp::Eq; break;
                case BVOp::Slt: cmp_op = BVOp::Sge; break;
                case BVOp::Sle: cmp_op = BVOp::Sgt; break;
                case BVOp::Sgt: cmp_op = BVOp::Sle; break;
                case BVOp::Sge: cmp_op = BVOp::Slt; break;
                default: return out; // Not(Eq) = Ne is disjunctive
            }
        }

        if (cmp_op != BVOp::Eq && cmp_op != BVOp::Slt && cmp_op != BVOp::Sle &&
            cmp_op != BVOp::Sgt && cmp_op != BVOp::Sge) {
            return out;
        }

        AffineExpr la, ra, diff;
        if (!extract_affine(extract_affine, lhs_id, la) ||
            !extract_affine(extract_affine, rhs_id, ra) ||
            !add_affine(la, ra, true, diff)) {
            return out;
        }

        // Reject if any var was forced both signed and unsigned inconsistently
        LinearConstraint lc;
        auto to_i64 = [](__int128 x, int64_t& dst) {
            if (x < INT64_MIN + 2 || x > INT64_MAX - 2) return false;
            dst = static_cast<int64_t>(x);
            return true;
        };
        if (cmp_op == BVOp::Eq) {
            lc.is_eq = true;
            if (!to_i64(-diff.constant, lc.rhs)) return out;
            for (auto [v, c] : diff.coeffs) {
                int64_t ic = 0;
                if (!to_i64(c, ic)) return out;
                lc.terms.push_back({v, ic});
            }
        } else if (cmp_op == BVOp::Sle || cmp_op == BVOp::Slt) {
            __int128 r = -diff.constant - (cmp_op == BVOp::Slt ? 1 : 0);
            if (!to_i64(r, lc.rhs)) return out;
            for (auto [v, c] : diff.coeffs) {
                int64_t ic = 0;
                if (!to_i64(c, ic)) return out;
                lc.terms.push_back({v, ic});
            }
        } else {
            // lhs >= rhs  <=> rhs - lhs <= 0 ; lhs > rhs <=> rhs - lhs <= -1
            __int128 r = diff.constant - (cmp_op == BVOp::Sgt ? 1 : 0);
            if (!to_i64(r, lc.rhs)) return out;
            for (auto [v, c] : diff.coeffs) {
                int64_t ic = 0;
                if (!to_i64(-c, ic)) return out;
                lc.terms.push_back({v, ic});
            }
        }
        lcs.push_back(std::move(lc));
    }

    if (lcs.empty()) return out;

    LraSimplex simp;
    std::vector<uint32_t> svars(ctx.vars().size(), UINT32_MAX);
    for (size_t vi = 0; vi < ctx.vars().size(); ++vi) {
        if (!var_seen[vi]) continue;
        if (var_unsigned[vi] && var_signed[vi]) return out;
        __int128 vlo = 0, vhi = 0;
        if (!bv_bounds_for_width(var_width[vi], var_unsigned[vi], vlo, vhi)) return out;
        if (vlo < INT64_MIN + 2 || vhi > INT64_MAX - 2) return out;
        svars[vi] = simp.add_var(true, static_cast<int64_t>(vlo), true, static_cast<int64_t>(vhi), true);
    }

    for (const auto& lc : lcs) {
        std::vector<std::pair<uint32_t, int64_t>> mapped;
        mapped.reserve(lc.terms.size());
        for (auto [v, c] : lc.terms) mapped.push_back({svars[v], c});
        bool ok = lc.is_eq ? simp.add_linear_eq(mapped, lc.rhs) : simp.add_linear_le(mapped, lc.rhs);
        if (!ok) return out;
    }

    SimplexStatus st = simp.check_lia(512);
    if (st == SimplexStatus::Unsat) {
        out.status = SolveOutcome::Unsat;
        return out;
    }
    if (st == SimplexStatus::Sat) {
        std::vector<uint64_t> model(ctx.vars().size(), 0);
        for (size_t vi = 0; vi < ctx.vars().size(); ++vi) {
            if (svars[vi] == UINT32_MAX) continue;
            model[vi] = static_cast<uint64_t>(simp.get_int_value(svars[vi])) &
                        width_mask(ctx.vars()[vi].width);
        }
        if (ctx.eval_concrete(bad_cond, model) != 0) {
            out.status = SolveOutcome::Sat;
            out.model = std::move(model);
            return out;
        }
    }
    return out;
}

} // namespace brass::verify
