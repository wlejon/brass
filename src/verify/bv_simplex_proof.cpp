#include "bv_simplex_internal.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace brass::verify {

using namespace simplex_detail;

namespace {

constexpr uint32_t kMaxLiaProofDepth = 256;

bool verify_farkas_against_list(
    const std::vector<bool>& is_int,
    const std::vector<LinearInequality>& ineqs,
    const FarkasCertificate& cert,
    std::string& diag
) {
    if (cert.multipliers.empty()) {
        diag = "Farkas certificate has no multipliers";
        return false;
    }

    std::vector<ExactRational> col_sums(is_int.size(), ExactRational{0, 1});
    ExactRational rhs_sum{0, 1};

    for (const auto& [idx, lam] : cert.multipliers) {
        if (idx >= ineqs.size()) {
            diag = "Farkas multiplier references out-of-range inequality index " + std::to_string(idx);
            return false;
        }
        if (lam.den <= 0 || lam.den > kMaxRatMag || lam.num <= 0 || lam.num > kMaxRatMag) {
            diag = "Farkas multiplier must be strictly positive and within rational bounds";
            return false;
        }
        const LinearInequality& ineq = ineqs[idx];
        if (!in_mag_bound(ineq.rhs, kMaxRatMag)) {
            diag = "inequality rhs exceeds exact rational bound";
            return false;
        }
        const i128 div = ineq.gcd_divisor;
        if (div <= 0 || div > kMaxRatMag) {
            diag = "inequality has invalid gcd_divisor";
            return false;
        }
        if (div > 1) {
            if (ineq.terms.empty()) {
                diag = "GCD tightening applied to empty inequality";
                return false;
            }
            for (const auto& [v, c] : ineq.terms) {
                if (v >= is_int.size() || !is_int[v]) {
                    diag = "GCD tightening applied to non-integer variable";
                    return false;
                }
                if (!in_mag_bound(c, kMaxRatMag)) {
                    diag = "inequality coefficient exceeds exact rational bound";
                    return false;
                }
                if ((c % div) != 0) {
                    diag = "GCD divisor does not divide term coefficient";
                    return false;
                }
            }
        }
        const i128 eff_rhs = (div > 1) ? rat_floor(ExactRational{ineq.rhs, div}) : ineq.rhs;
        if (!in_mag_bound(eff_rhs, kMaxRatMag)) {
            diag = "effective inequality rhs exceeds exact rational bound";
            return false;
        }
        ExactRational rhs_term;
        if (!rat_mul(lam, ExactRational{eff_rhs, 1}, rhs_term) ||
            !rat_add(rhs_sum, rhs_term, rhs_sum)) {
            diag = "exact rational overflow while summing Farkas RHS";
            return false;
        }

        for (const auto& [v, c] : ineq.terms) {
            if (v >= is_int.size()) {
                diag = "inequality references out-of-range variable";
                return false;
            }
            if (!in_mag_bound(c, kMaxRatMag)) {
                diag = "inequality coefficient exceeds exact rational bound";
                return false;
            }
            const i128 eff_c = (div > 1) ? (c / div) : c;
            ExactRational term;
            if (!rat_mul(lam, ExactRational{eff_c, 1}, term) ||
                !rat_add(col_sums[v], term, col_sums[v])) {
                diag = "exact rational overflow while summing Farkas variable column";
                return false;
            }
        }
    }

    for (size_t v = 0; v < col_sums.size(); ++v) {
        if (col_sums[v].num != 0) {
            diag = "Farkas linear combination failed to cancel variable " + std::to_string(v);
            return false;
        }
    }
    if (rhs_sum.num >= 0) {
        diag = "Farkas linear combination RHS is non-negative (no contradiction)";
        return false;
    }
    return true;
}

bool verify_lia_node_rec(
    const std::vector<bool>& is_int,
    std::vector<LinearInequality>& ineqs,
    const LiaProofNode& node,
    uint32_t depth,
    LiaProofCheckResult& res
) {
    if (depth > kMaxLiaProofDepth) {
        res.diagnostic = "LIA proof tree exceeds maximum nesting depth";
        return false;
    }

    switch (node.kind) {
        case LiaProofNode::Kind::Farkas: {
            if (!verify_farkas_against_list(is_int, ineqs, node.farkas, res.diagnostic)) {
                return false;
            }
            ++res.leaves_checked;
            return true;
        }
        case LiaProofNode::Kind::GcdEq: {
            if (node.gcd_ineq_index >= ineqs.size()) {
                res.diagnostic = "GcdEq leaf references out-of-range inequality";
                return false;
            }
            const LinearInequality& eq = ineqs[node.gcd_ineq_index];
            if (!eq.is_equality || eq.terms.empty()) {
                res.diagnostic = "GcdEq leaf references non-equality or empty constraint";
                return false;
            }
            if (!in_mag_bound(eq.rhs, kMaxRatMag)) {
                res.diagnostic = "GcdEq rhs exceeds exact rational bound";
                return false;
            }
            i128 g = 0;
            for (const auto& [v, c] : eq.terms) {
                if (v >= is_int.size() || !is_int[v]) {
                    res.diagnostic = "GcdEq leaf involves non-integer variable";
                    return false;
                }
                if (!in_mag_bound(c, kMaxRatMag)) {
                    res.diagnostic = "GcdEq coefficient exceeds exact rational bound";
                    return false;
                }
                if (c != 0) g = (g == 0) ? abs128_safe(c) : gcd128_safe(g, c);
            }
            if (g <= 1 || (abs128_safe(eq.rhs) % g) == 0) {
                res.diagnostic = "GcdEq leaf has no integer divisibility contradiction";
                return false;
            }
            ++res.leaves_checked;
            return true;
        }
        case LiaProofNode::Kind::Branch: {
            if (node.split_var >= is_int.size() || !is_int[node.split_var]) {
                res.diagnostic = "Branch node splits non-integer or out-of-range variable";
                return false;
            }
            if (!in_mag_bound(node.split_floor, kMaxRatMag / 2)) {
                res.diagnostic = "Branch split_floor exceeds safe exact bound";
                return false;
            }
            if (!node.left || !node.right) {
                res.diagnostic = "Branch node missing left or right child proof";
                return false;
            }
            ++res.branches_checked;

            // Left branch: x_v <= split_floor
            LinearInequality left_ineq;
            left_ineq.terms.push_back({node.split_var, 1});
            left_ineq.rhs = node.split_floor;
            ineqs.push_back(std::move(left_ineq));
            bool ok_left = verify_lia_node_rec(is_int, ineqs, *node.left, depth + 1u, res);
            ineqs.pop_back();
            if (!ok_left) return false;

            // Right branch: -x_v <= -(split_floor + 1)  (i.e. x_v >= split_floor + 1)
            LinearInequality right_ineq;
            right_ineq.terms.push_back({node.split_var, -1});
            right_ineq.rhs = -(node.split_floor + 1);
            ineqs.push_back(std::move(right_ineq));
            bool ok_right = verify_lia_node_rec(is_int, ineqs, *node.right, depth + 1u, res);
            ineqs.pop_back();
            return ok_right;
        }
        case LiaProofNode::Kind::None:
        default:
            res.diagnostic = "LIA proof node has Kind::None";
            return false;
    }
}

uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

class LiaHash128 {
public:
    void mix(uint64_t v) noexcept {
        lo_ ^= splitmix64(v);
        lo_ *= 0x9E3779B97F4A7C15ULL;
        hi_ ^= splitmix64(v ^ 0xBF58476D1CE4E5B9ULL);
        hi_ = (hi_ << 27) | (hi_ >> 37);
        hi_ *= 0x94D049BB133111EBULL;
    }
    void mix_i128(i128 v) noexcept {
        mix(static_cast<uint64_t>(v));
        mix(static_cast<uint64_t>(v >> 64));
    }
    std::pair<uint64_t, uint64_t> finish() const noexcept {
        return {splitmix64(lo_ ^ hi_), splitmix64(hi_ ^ (lo_ + 0x517CC1B727220A95ULL))};
    }

private:
    uint64_t lo_ = 0xCBF29CE484222325ULL;
    uint64_t hi_ = 0x100000001B3ULL;
};

void hash_lia_node_rec(LiaHash128& h, const LiaProofNode& node, uint32_t depth) noexcept {
    h.mix(static_cast<uint64_t>(node.kind));
    if (depth > kMaxLiaProofDepth) return;
    switch (node.kind) {
        case LiaProofNode::Kind::Farkas:
            h.mix(node.farkas.multipliers.size());
            for (const auto& [idx, r] : node.farkas.multipliers) {
                h.mix(idx);
                h.mix_i128(r.num);
                h.mix_i128(r.den);
            }
            break;
        case LiaProofNode::Kind::GcdEq:
            h.mix(node.gcd_ineq_index);
            break;
        case LiaProofNode::Kind::Branch:
            h.mix(node.split_var);
            h.mix_i128(node.split_floor);
            if (node.left) hash_lia_node_rec(h, *node.left, depth + 1u);
            if (node.right) hash_lia_node_rec(h, *node.right, depth + 1u);
            break;
        case LiaProofNode::Kind::None:
        default:
            break;
    }
}

} // namespace

LiaProofCheckResult verify_farkas_certificate(
    const LinearProblemSpec& spec,
    const FarkasCertificate& cert
) {
    LiaProofCheckResult res;
    if (verify_farkas_against_list(spec.is_int, spec.inequalities, cert, res.diagnostic)) {
        res.valid = true;
        res.leaves_checked = 1;
    }
    return res;
}

LiaProofCheckResult verify_lia_proof(
    const LinearProblemSpec& spec,
    const LiaProofNode& root
) {
    LiaProofCheckResult res;
    std::vector<LinearInequality> active = spec.inequalities;
    if (verify_lia_node_rec(spec.is_int, active, root, 0u, res)) {
        res.valid = true;
    }
    return res;
}

std::pair<uint64_t, uint64_t> hash_lia_proof(
    const LinearProblemSpec& spec,
    const LiaProofNode& root
) noexcept {
    LiaHash128 h;
    h.mix(0x4C494150524F4F46ULL); // "LIAPROOF"
    h.mix(spec.is_int.size());
    for (bool b : spec.is_int) h.mix(b ? 1u : 0u);
    h.mix(spec.inequalities.size());
    for (const LinearInequality& li : spec.inequalities) {
        h.mix(li.terms.size());
        for (const auto& [v, c] : li.terms) {
            h.mix(v);
            h.mix_i128(c);
        }
        h.mix_i128(li.rhs);
        h.mix_i128(li.gcd_divisor);
        h.mix(li.is_equality ? 1u : 0u);
    }
    hash_lia_node_rec(h, root, 0u);
    return h.finish();
}

} // namespace brass::verify
