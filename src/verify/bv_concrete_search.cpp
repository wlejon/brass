#include "bv_solver.hpp"
#include <brass/core/env.hpp>
#include <brass/interpreter/float_arith.hpp>
#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace brass::verify {

namespace {

bool default_strict_solver_check() noexcept {
#if !defined(NDEBUG) || defined(BRASS_VERIFY_UNSAT_SAMPLES)
    return true;
#else
    const std::string env = env_value("BRASS_VERIFY_UNSAT_SAMPLES");
    return !env.empty() && env[0] != '0';
#endif
}

std::atomic<bool> g_strict_solver_check{default_strict_solver_check()};
std::atomic<uint64_t> g_unsat_sample_checks{0};

uint64_t f32_to_bits(float f) noexcept { uint32_t u = 0; std::memcpy(&u, &f, sizeof(float)); return u; }
float bits_to_f32(uint64_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b & 0xFFFFFFFFULL);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}
uint64_t f64_to_bits(double d) noexcept { uint64_t u = 0; std::memcpy(&u, &d, sizeof(double)); return u; }
double bits_to_f64(uint64_t b) noexcept { double d = 0.0; std::memcpy(&d, &b, sizeof(double)); return d; }

// True when va and vb are both NaNs with different bits; sets `out` to the
// canonical quiet NaN (positive, quiet bit only) of width w (32, else 64).
bool two_different_nans(uint64_t va, uint64_t vb, uint32_t w, uint64_t& out) noexcept {
    if (va == vb) return false;
    if (w == 32) {
        if (!std::isnan(bits_to_f32(va)) || !std::isnan(bits_to_f32(vb))) return false;
        out = 0x7FC00000ULL;
        return true;
    }
    if (!std::isnan(bits_to_f64(va)) || !std::isnan(bits_to_f64(vb))) return false;
    out = 0x7FF8000000000000ULL;
    return true;
}

uint64_t eval_ieee_fmin_fmax(uint64_t va, uint64_t vb, uint32_t w, bool is_max) noexcept {
    const uint32_t mant_bits = (w == 32) ? 23u : 52u;
    const uint64_t exp_mask = (w == 32) ? 0xFFULL : 0x7FFULL;
    const uint64_t mant_mask = (1ULL << mant_bits) - 1ULL;
    const uint64_t sign_mask = 1ULL << (w - 1);
    const uint64_t m = width_mask(w);
    va &= m;
    vb &= m;
    const bool nan_a = (((va >> mant_bits) & exp_mask) == exp_mask) && ((va & mant_mask) != 0);
    const bool nan_b = (((vb >> mant_bits) & exp_mask) == exp_mask) && ((vb & mant_mask) != 0);
    if (nan_a && nan_b) return va | (1ULL << (mant_bits - 1));
    if (nan_a) return vb;
    if (nan_b) return va;
    const bool zero_a = ((va & ~sign_mask) == 0);
    const bool zero_b = ((vb & ~sign_mask) == 0);
    if (zero_a && zero_b) return is_max ? (va & vb) : (va | vb);
    if (w == 32) {
        float fa = bits_to_f32(va), fb = bits_to_f32(vb);
        return is_max ? ((fa > fb) ? va : vb) : ((fa < fb) ? va : vb);
    }
    double da = bits_to_f64(va), db = bits_to_f64(vb);
    return is_max ? ((da > db) ? va : vb) : ((da < db) ? va : vb);
}

bool mul_u64_overflow(uint64_t a, uint64_t b) noexcept {
    return a != 0 && b != 0 && ((a * b) / a) != b;
}

bool mul_s64_overflow(int64_t a, int64_t b) noexcept {
    if (a == 0 || b == 0) return false;
    if ((a == -1 && b == INT64_MIN) || (b == -1 && a == INT64_MIN)) return true;
    if (a > 0) return b > 0 ? (a > INT64_MAX / b) : (b < INT64_MIN / a);
    return b > 0 ? (a < INT64_MIN / b) : (a < INT64_MAX / b);
}

// Signed bounds on a var, read off the condition's top-level conjuncts.
struct VarBounds {
    int64_t lo = INT64_MIN;
    int64_t hi = INT64_MAX;
    bool bounded() const noexcept { return lo != INT64_MIN || hi != INT64_MAX; }
};

int64_t as_signed(uint64_t v, uint32_t w) noexcept {
    if (w >= 64) return static_cast<int64_t>(v);
    const uint64_t sign = 1ULL << (w - 1);
    v &= width_mask(w);
    return static_cast<int64_t>((v ^ sign) - sign);
}

// Conjuncts `var op const` (and the negations) narrow `bounds[var index]`.
// Path conditions are mostly these: range facts (`!(v < lo)`, `!(hi < v)`)
// and guards (`v < n`), often pinning a var to one value (a shift amount, a
// lane count). Drawing such vars inside their range is what lets a random
// model meet the condition at all; anything not recognised is just left to
// evaluation.
void collect_var_bounds(const BVContext& ctx, BVNodeId root, std::vector<VarBounds>& bounds) {
    const auto& nodes = ctx.nodes();
    std::vector<BVNodeId> stack = {root};
    while (!stack.empty()) {
        const BVNode& n = nodes[stack.back()];
        stack.pop_back();
        if (n.op == BVOp::And && n.width == 1) {
            stack.push_back(n.a);
            stack.push_back(n.b);
            continue;
        }
        bool neg = false;
        const BVNode* p = &n;
        if (n.op == BVOp::Not && n.width == 1) {
            neg = true;
            p = &nodes[n.a];
        }
        if (p->op != BVOp::Slt && p->op != BVOp::Ult && p->op != BVOp::Eq) continue;
        const BVNode& a = nodes[p->a];
        const BVNode& b = nodes[p->b];
        const bool var_left = a.op == BVOp::Var && b.op == BVOp::Const;
        const bool var_right = b.op == BVOp::Var && a.op == BVOp::Const;
        if (!var_left && !var_right) continue;
        const BVNode& var = var_left ? a : b;
        const uint32_t w = var.width;
        if (w == 0 || w > 64 || var.imm >= bounds.size()) continue;
        VarBounds& vb = bounds[var.imm];
        const uint64_t cu = (var_left ? b : a).imm & width_mask(w);
        const int64_t smin = w >= 64 ? INT64_MIN : -(int64_t{1} << (w - 1));
        const int64_t smax = w >= 64 ? INT64_MAX : (int64_t{1} << (w - 1)) - 1;
        auto narrow = [&](int64_t lo, int64_t hi) {
            vb.lo = std::max(vb.lo, lo);
            vb.hi = std::min(vb.hi, hi);
        };
        if (p->op == BVOp::Eq) {
            if (!neg) narrow(as_signed(cu, w), as_signed(cu, w));
            continue;
        }
        if (p->op == BVOp::Slt) {
            const int64_t c = as_signed(cu, w);
            // var < c | c < var | !(var < c) = var >= c | !(c < var) = var <= c
            if (var_left && !neg && c > smin) narrow(smin, c - 1);
            else if (var_right && !neg && c < smax) narrow(c + 1, smax);
            else if (var_left && neg) narrow(c, smax);
            else if (var_right && neg) narrow(smin, c);
            continue;
        }
        // Unsigned bounds that stay inside the non-negative signed range.
        const uint64_t half = w >= 64 ? static_cast<uint64_t>(INT64_MAX) : (1ULL << (w - 1)) - 1;
        if (var_left && !neg && cu > 0 && cu - 1 <= half) narrow(0, static_cast<int64_t>(cu - 1));
        else if (var_right && neg && cu <= half) narrow(0, static_cast<int64_t>(cu));
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Stage 1: Boundary + Constant-Guided Concrete Counterexample Search
// ---------------------------------------------------------------------------
bool try_concrete_search(const BVContext& ctx, BVNodeId bad_cond, std::vector<uint64_t>& out_model) {
    const auto& vars = ctx.vars();
    const auto& nodes = ctx.nodes();
    const size_t total_vars = vars.size();

    BVCone& sc = ctx.scratch_cone();
    ctx.compute_cone(bad_cond, sc.nodes, sc.vars);
    const auto& cone_nodes = sc.nodes;
    const auto& cone_vars = sc.vars;
    const size_t nvars = cone_vars.size();

    sc.model.assign(total_vars, 0);
    sc.node_vals.resize(nodes.size(), 0);
    auto& model = sc.model;
    auto& node_vals = sc.node_vals;

    bool eval_exact = true;
    auto check = [&](const std::vector<uint64_t>& m) -> bool {
        bool root_nz = false;
        if (!ctx.evaluate_cone_exact(cone_nodes, m, node_vals, bad_cond, &root_nz)) {
            eval_exact = false;
            return false;
        }
        if (root_nz) {
            out_model = m;
            return true;
        }
        return false;
    };

    if (check(model)) return true;
    if (!eval_exact || nvars == 0) return false;

    // Models of earlier Sat answers on this context (see BVCone::recent_models):
    // vars made since read 0.
    for (const auto& prev : sc.recent_models) {
        for (uint32_t vi : cone_vars) model[vi] = vi < prev.size() ? prev[vi] & width_mask(vars[vi].width) : 0;
        if (check(model)) return true;
    }
    std::fill(model.begin(), model.end(), 0);

    // Vars the condition bounds, drawn inside their bounds (collect_var_bounds);
    // the rest small or anything.
    {
        std::vector<VarBounds> bounds(total_vars);
        collect_var_bounds(ctx, bad_cond, bounds);
        bool any = false;
        for (uint32_t vi : cone_vars) any |= bounds[vi].bounded();
        if (any) {
            uint64_t s = 0xD1B54A32D192ED03ULL ^ (static_cast<uint64_t>(bad_cond) * 0x9E3779B97F4A7C15ULL);
            auto rnd = [&]() {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                return s * 0x2545F4914F6CDD1DULL;
            };
            auto draw_bounded = [&](const VarBounds& b, uint64_t r) -> int64_t {
                // Endpoints a quarter of the time each way, else uniform.
                const int64_t lo = b.lo == INT64_MIN
                    ? (b.hi < 0 ? (b.hi < INT64_MIN + 0xFFFF ? INT64_MIN : b.hi - 0xFFFF) : 0)
                    : b.lo;
                const int64_t hi = b.hi == INT64_MAX
                    ? (lo > INT64_MAX - 0xFFFFF ? INT64_MAX : lo + 0xFFFFF)
                    : b.hi;
                if (hi <= lo) return lo;
                switch (r & 7) {
                case 0: return lo;
                case 1: return hi;
                default: {
                    const uint64_t span = static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo);
                    const uint64_t off = span == ~0ULL ? (r >> 3) : (r >> 3) % (span + 1);
                    return static_cast<int64_t>(static_cast<uint64_t>(lo) + off);
                }
                }
            };
            for (uint32_t iter = 0; iter < 64; ++iter) {
                for (uint32_t vi : cone_vars) {
                    const uint64_t r = rnd();
                    const uint32_t w = vars[vi].width;
                    uint64_t v;
                    if (bounds[vi].bounded() && bounds[vi].lo <= bounds[vi].hi) {
                        v = static_cast<uint64_t>(draw_bounded(bounds[vi], r));
                    } else if (iter == 0) {
                        v = 0;
                    } else {
                        switch (r & 3) {
                        case 0: v = (r >> 8) & 0xFFF; break;
                        case 1: v = (r >> 8) & 0xFFFFF; break;
                        case 2: v = static_cast<uint64_t>(-static_cast<int64_t>((r >> 8) & 0xFF)); break;
                        default: v = rnd(); break;
                        }
                    }
                    model[vi] = v & width_mask(w);
                }
                if (check(model)) return true;
            }
            std::fill(model.begin(), model.end(), 0);
        }
    }

    std::vector<uint64_t> cands = {
        0ULL, 1ULL, 2ULL, 3ULL, 4ULL, 7ULL, 8ULL, 15ULL, 16ULL, 31ULL, 32ULL, 63ULL, 64ULL,
        127ULL, 128ULL, 255ULL, 256ULL,
        0x7FFFFFFFULL, 0x80000000ULL, 0xFFFFFFFFULL,
        0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL, 0xFFFFFFFFFFFFFFFFULL,
        static_cast<uint64_t>(-1LL), static_cast<uint64_t>(-2LL), static_cast<uint64_t>(-8LL)
    };

    bool has_fp_var = false;
    for (uint32_t vi : cone_vars) {
        if (vars[vi].is_float) { has_fp_var = true; break; }
    }
    if (has_fp_var) {
        const double fp_interesting[] = {0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1.5, -1.5, 2.0, -2.0,
                                         2.5, -2.5, 3.5, -3.5,
                                         std::numeric_limits<double>::infinity(),
                                         -std::numeric_limits<double>::infinity(),
                                         std::numeric_limits<double>::quiet_NaN()};
        for (double d : fp_interesting) {
            uint64_t b64 = 0;
            std::memcpy(&b64, &d, 8);
            cands.push_back(b64);
            float f = static_cast<float>(d);
            uint32_t b32 = 0;
            std::memcpy(&b32, &f, 4);
            cands.push_back(b32);
        }
        // Values near 1.0 where fused multiply-add differs from separate mul + add
        cands.push_back(0x3f800800ULL);         // float32: 1.0f + 2^-13
        cands.push_back(0x3ff0000002000000ULL); // float64: 1.0 + 2^-27
    }

    for (BVNodeId id : cone_nodes) {
        if (cands.size() >= 48) break;
        const auto& n = nodes[id];
        if (n.op == BVOp::Const && n.width > 1) {
            cands.push_back(n.imm);
            cands.push_back(n.imm + 1ULL);
            cands.push_back(n.imm - 1ULL);
            cands.push_back(~n.imm);
            const uint64_t sv = static_cast<uint64_t>(sign_extend_bits(n.imm, n.width));
            cands.push_back(sv);
            cands.push_back(sv - 1ULL);
            cands.push_back(sv + 1ULL);
        }
    }

    std::sort(cands.begin(), cands.end());
    cands.erase(std::unique(cands.begin(), cands.end()), cands.end());

    for (uint64_t c : cands) {
        for (uint32_t vi : cone_vars) model[vi] = c & width_mask(vars[vi].width);
        if (check(model)) return true;
    }

    const size_t sweep_vars = std::min<size_t>(nvars, 6), sweep_cands = std::min<size_t>(cands.size(), 24);
    for (uint64_t bg : {0ULL, ~0ULL, 1ULL}) {
        for (uint32_t vi : cone_vars) model[vi] = bg & width_mask(vars[vi].width);
        for (size_t i = 0; i < sweep_vars; ++i) {
            uint32_t vi = cone_vars[i];
            uint64_t orig = model[vi];
            for (size_t ci = 0; ci < sweep_cands; ++ci) {
                model[vi] = cands[ci] & width_mask(vars[vi].width);
                if (check(model)) return true;
            }
            model[vi] = orig;
        }
    }

    if (has_fp_var) {
        const uint64_t fp_bgs[] = {0xBF800000ULL, 0xBFF0000000000000ULL, 0x3F800000ULL, 0x3FF0000000000000ULL};
        const uint64_t fp_probes[] = {0x3f800800ULL, 0x3ff0000002000000ULL, 0x3fc00000ULL, 0x3ff8000000000000ULL};
        for (uint64_t p : fp_probes) {
            for (uint64_t bg : fp_bgs) {
                for (uint32_t vi : cone_vars) model[vi] = p & width_mask(vars[vi].width);
                for (size_t i = 0; i < sweep_vars; ++i) {
                    uint32_t vi = cone_vars[i];
                    uint64_t orig = model[vi];
                    model[vi] = bg & width_mask(vars[vi].width);
                    if (check(model)) return true;
                    model[vi] = orig;
                }
            }
        }
    }

    if (cone_nodes.size() <= 32 && nvars <= 4) {
        const size_t pair_vars = std::min<size_t>(nvars, 3), pair_cands = std::min<size_t>(cands.size(), 16);
        for (uint32_t vi : cone_vars) model[vi] = 0ULL;
        for (size_t i = 0; i < pair_vars; ++i) {
            for (size_t j = i + 1; j < pair_vars; ++j) {
                uint32_t vi = cone_vars[i], vj = cone_vars[j];
                for (size_t ci = 0; ci < pair_cands; ++ci) {
                    model[vi] = cands[ci] & width_mask(vars[vi].width);
                    for (size_t cj = 0; cj < pair_cands; ++cj) {
                        model[vj] = cands[cj] & width_mask(vars[vj].width);
                        if (check(model)) return true;
                    }
                }
                model[vi] = 0;
                model[vj] = 0;
            }
        }
    }

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto next_rng = [&]() {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 0x2545F4914F6CDD1DULL;
    };
    // Each var drawn independently: an interesting constant, a small value
    // (GPU indices and counts live there, so guards like tid < n hold), or
    // any value. A path condition that needs several vars to differ at once
    // is out of reach of the one-var sweeps above. An evaluation costs about
    // a microsecond against milliseconds for the bit-blast this saves.
    const uint32_t prng_iters = (cone_nodes.size() <= 32) ? 64u : (cone_nodes.size() <= 256 ? 48u : 16u);
    for (uint32_t iter = 0; iter < prng_iters; ++iter) {
        for (uint32_t vi : cone_vars) {
            uint64_t r = next_rng();
            uint64_t v;
            switch (r & 3ULL) {
            case 0:
            case 1:
                v = cands.empty() ? 0 : cands[static_cast<size_t>((r >> 8) % cands.size())];
                break;
            case 2: v = (r >> 8) & ((iter & 1) ? 0xFFFULL : 0xFFFFFULL); break;
            default: v = next_rng(); break;
            }
            model[vi] = v & width_mask(vars[vi].width);
        }
        if (check(model)) return true;
    }

    return false;
}

void set_strict_solver_check(bool enabled) noexcept {
    g_strict_solver_check.store(enabled, std::memory_order_relaxed);
}

bool strict_solver_check_enabled() noexcept {
    return g_strict_solver_check.load(std::memory_order_relaxed);
}

uint64_t unsat_sample_checks_performed() noexcept {
    return g_unsat_sample_checks.load(std::memory_order_relaxed);
}

void debug_verify_unsat_samples(const BVContext& ctx, BVNodeId bad_cond) {
    if (!strict_solver_check_enabled()) return;
    const auto& vars = ctx.vars();
    const auto& nodes = ctx.nodes();
    if (bad_cond >= nodes.size()) return;
    g_unsat_sample_checks.fetch_add(1, std::memory_order_relaxed);

    BVCone& sc = ctx.scratch_cone();
    ctx.compute_cone(bad_cond, sc.nodes, sc.vars);
    const auto& cone_nodes = sc.nodes;
    const auto& cone_vars = sc.vars;
    sc.model.assign(vars.size(), 0);
    sc.node_vals.resize(nodes.size(), 0);
    auto& model = sc.model;
    auto& node_vals = sc.node_vals;

    bool eval_exact = true;
    auto check_unsat = [&]() {
        bool root_nz = false;
        if (!ctx.evaluate_cone_exact(cone_nodes, model, node_vals, bad_cond, &root_nz)) {
            eval_exact = false;
            return;
        }
        if (root_nz) {
            assert(false && "Unsat soundness check failed: concrete sample satisfied bad_cond!");
            std::abort();
        }
    };

    check_unsat();
    if (!eval_exact || cone_vars.empty()) return;

    static constexpr uint64_t kSamples[] = {
        0ULL, 1ULL, 2ULL, 3ULL, 4ULL, 7ULL, 8ULL, 15ULL, 16ULL, 31ULL, 32ULL, 63ULL, 64ULL,
        127ULL, 128ULL, 255ULL, 0x7FFFFFFFULL, 0x80000000ULL, 0xFFFFFFFFULL,
        0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL, ~0ULL
    };
    uint64_t rng = 0xD1B54A32D192ED03ULL ^ (static_cast<uint64_t>(bad_cond) * 0x9E3779B97F4A7C15ULL);
    auto next_rng = [&]() {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 0x2545F4914F6CDD1DULL;
    };
    constexpr size_t kNumSamples = sizeof(kSamples) / sizeof(kSamples[0]);
    // A float variable's edge cases, by kind; the NaNs have distinct payloads
    // and signs, since where two NaNs meet is where the semantics are subtle.
    static constexpr uint32_t kF32Specials[] = {
        0x00000000u, 0x80000000u, 0x7F800000u, 0xFF800000u, 0x7FC00000u, 0x7FC00001u,
        0xFFC00002u, 0x7F800003u, 0x00000001u, 0x007FFFFFu, 0x7F7FFFFFu, 0x3F800000u, 0xBF800000u};
    static constexpr uint64_t kF64Specials[] = {
        0x0000000000000000ULL, 0x8000000000000000ULL, 0x7FF0000000000000ULL, 0xFFF0000000000000ULL,
        0x7FF8000000000000ULL, 0x7FF8000000000001ULL, 0xFFF8000000000002ULL, 0x7FF0000000000003ULL,
        0x0000000000000001ULL, 0x000FFFFFFFFFFFFFULL, 0x7FEFFFFFFFFFFFFFULL, 0x3FF0000000000000ULL,
        0xBFF0000000000000ULL};
    constexpr size_t kNumSpecials = sizeof(kF32Specials) / sizeof(kF32Specials[0]);
    static_assert(kNumSpecials == sizeof(kF64Specials) / sizeof(kF64Specials[0]));
    auto special = [](uint32_t w, size_t i) -> uint64_t {
        return (w == 32) ? kF32Specials[i % kNumSpecials] : kF64Specials[i % kNumSpecials];
    };
    auto is_fp = [&](uint32_t vi) { return vars[vi].is_float && (vars[vi].width == 32 || vars[vi].width == 64); };
    // First the patterned rounds: every float a different NaN, then signed
    // zeros alternating, then infinities alternating.
    for (uint32_t round = 0; round < 3; ++round) {
        bool any = false;
        for (size_t k = 0; k < cone_vars.size(); ++k) {
            const uint32_t vi = cone_vars[k];
            if (!is_fp(vi)) continue;
            any = true;
            const uint32_t w = vars[vi].width;
            uint64_t v = 0;
            if (round == 0) v = (w == 32) ? (0x7FC00000u | (k + 1)) : (0x7FF8000000000000ULL | (k + 1));
            else if (round == 1) v = special(w, k & 1);
            else v = special(w, 2 + (k & 1));
            model[vi] = v;
        }
        if (!any) break;
        check_unsat();
    }
    for (uint32_t iter = 0; iter < 32; ++iter) {
        for (uint32_t vi : cone_vars) {
            uint64_t r = next_rng();
            uint64_t val = 0;
            if (is_fp(vi) && (r & 2ULL) != 0) {
                val = special(vars[vi].width, static_cast<size_t>((r >> 8) % kNumSpecials));
            } else {
                val = ((r & 1ULL) != 0) ? kSamples[static_cast<size_t>((r >> 8) % kNumSamples)] : next_rng();
            }
            model[vi] = val & width_mask(vars[vi].width);
        }
        check_unsat();
    }
}

uint64_t BVContext::eval_node_concrete(const BVNode& n, uint64_t va, uint64_t vb, uint64_t vc) const noexcept {
    const uint32_t w = n.width;
    const uint64_t m = width_mask(w);
    const uint32_t aw = (n.a < nodes_.size()) ? nodes_[n.a].width : w;
    const uint64_t am = width_mask(aw);
    va &= am;
    vb &= (n.b < nodes_.size()) ? width_mask(nodes_[n.b].width) : m;
    vc &= (n.c < nodes_.size()) ? width_mask(nodes_[n.c].width) : m;

    switch (n.op) {
        case BVOp::Const:   return n.imm & m;
        case BVOp::Var:     return va & m;
        case BVOp::Extract: return (n.extra < 64) ? ((va >> n.extra) & m) : 0ULL;
        case BVOp::Concat: {
            uint32_t lo_w = nodes_[n.b].width;
            uint64_t hi = (lo_w < 64) ? (va << lo_w) : 0ULL;
            return (hi | (vb & width_mask(lo_w))) & m;
        }
        case BVOp::ZExt:    return va & m;
        case BVOp::SExt:    return static_cast<uint64_t>(sign_extend_bits(va, aw)) & m;
        case BVOp::Not:     return (~va) & m;
        case BVOp::Neg:     return (~va + 1ULL) & m;
        case BVOp::And:     return (va & vb) & m;
        case BVOp::Or:      return (va | vb) & m;
        case BVOp::Xor:     return (va ^ vb) & m;
        case BVOp::Add:     return (va + vb) & m;
        case BVOp::Sub:     return (va - vb) & m;
        case BVOp::Mul:     return (va * vb) & m;
        case BVOp::UDiv:    return (vb == 0) ? 0 : ((va / vb) & m);
        case BVOp::URem:    return (vb == 0) ? 0 : ((va % vb) & m);
        case BVOp::SDiv: {
            if (vb == 0) return 0;
            int64_t sa = sign_extend_bits(va, w);
            int64_t sb = sign_extend_bits(vb, w);
            int64_t min_s = (w >= 64) ? INT64_MIN : -(1LL << (w - 1));
            if (sa == min_s && sb == -1) return static_cast<uint64_t>(min_s) & m;
            return static_cast<uint64_t>(sa / sb) & m;
        }
        case BVOp::SRem: {
            if (vb == 0) return 0;
            int64_t sa = sign_extend_bits(va, w);
            int64_t sb = sign_extend_bits(vb, w);
            int64_t min_s = (w >= 64) ? INT64_MIN : -(1LL << (w - 1));
            if (sa == min_s && sb == -1) return 0;
            return static_cast<uint64_t>(sa % sb) & m;
        }
        case BVOp::Shl: {
            uint32_t sh = static_cast<uint32_t>(vb & shift_mask(w));
            return (va << sh) & m;
        }
        case BVOp::LShr: {
            uint32_t sh = static_cast<uint32_t>(vb & shift_mask(w));
            return (va >> sh) & m;
        }
        case BVOp::AShr: {
            uint32_t sh = static_cast<uint32_t>(vb & shift_mask(w));
            int64_t sa = sign_extend_bits(va, w);
            return static_cast<uint64_t>(sa >> sh) & m;
        }
        case BVOp::Eq:  return (va == vb) ? 1 : 0;
        case BVOp::Ne:  return (va != vb) ? 1 : 0;
        case BVOp::Ult: return (va < vb) ? 1 : 0;
        case BVOp::Ule: return (va <= vb) ? 1 : 0;
        case BVOp::Ugt: return (va > vb) ? 1 : 0;
        case BVOp::Uge: return (va >= vb) ? 1 : 0;
        case BVOp::Slt: return (sign_extend_bits(va, aw) < sign_extend_bits(vb, aw)) ? 1 : 0;
        case BVOp::Sle: return (sign_extend_bits(va, aw) <= sign_extend_bits(vb, aw)) ? 1 : 0;
        case BVOp::Sgt: return (sign_extend_bits(va, aw) > sign_extend_bits(vb, aw)) ? 1 : 0;
        case BVOp::Sge: return (sign_extend_bits(va, aw) >= sign_extend_bits(vb, aw)) ? 1 : 0;
        case BVOp::Ite: return (va != 0) ? (vb & m) : (vc & m);
        case BVOp::Clz: return ((va == 0) ? w : static_cast<uint64_t>(std::countl_zero(va) - (64 - w))) & m;
        case BVOp::Ctz: return ((va == 0) ? w : static_cast<uint64_t>(std::countr_zero(va))) & m;
        case BVOp::Popcnt: return static_cast<uint64_t>(std::popcount(va & m)) & m;
        case BVOp::UAddOvf: return (((va + vb) & am) < va) ? 1 : 0;
        case BVOp::USubOvf: return (va < vb) ? 1 : 0;
        case BVOp::UMulOvf: return (aw <= 32) ? (((va * vb) > am) ? 1 : 0) : (mul_u64_overflow(va, vb) ? 1 : 0);
        case BVOp::SAddOvf: {
            int64_t sa = sign_extend_bits(va, aw), sb = sign_extend_bits(vb, aw), sr = sign_extend_bits(va + vb, aw);
            return (((sa >= 0 && sb >= 0 && sr < 0) || (sa < 0 && sb < 0 && sr >= 0))) ? 1 : 0;
        }
        case BVOp::SSubOvf: {
            int64_t sa = sign_extend_bits(va, aw), sb = sign_extend_bits(vb, aw), sr = sign_extend_bits(va - vb, aw);
            return (((sa >= 0 && sb < 0 && sr < 0) || (sa < 0 && sb >= 0 && sr >= 0))) ? 1 : 0;
        }
        case BVOp::SMulOvf: {
            int64_t sa = sign_extend_bits(va, aw), sb = sign_extend_bits(vb, aw);
            if (mul_s64_overflow(sa, sb)) return 1;
            if (aw < 64) {
                int64_t p = sa * sb;
                int64_t min_s = -(1LL << (aw - 1)), max_s = (1LL << (aw - 1)) - 1LL;
                return (p < min_s || p > max_s) ? 1 : 0;
            }
            return 0;
        }
        case BVOp::FAdd:
        case BVOp::FSub:
        case BVOp::FMul:
        case BVOp::FDiv: {
            // Two different NaNs in: which NaN comes out is unspecified (the
            // host keeps the first, a GPU what it likes), and the solver holds
            // it to the canonical quiet NaN, so x + y and y + x are one value.
            // One NaN, or the same NaN twice, comes out quieted as the host has it.
            uint64_t canonical = 0;
            if (two_different_nans(va, vb, w, canonical)) return canonical;
            if (n.op == BVOp::FAdd) return (w == 32) ? f32_to_bits(fparith::add(bits_to_f32(va), bits_to_f32(vb))) : f64_to_bits(fparith::add(bits_to_f64(va), bits_to_f64(vb)));
            if (n.op == BVOp::FSub) return (w == 32) ? f32_to_bits(fparith::sub(bits_to_f32(va), bits_to_f32(vb))) : f64_to_bits(fparith::sub(bits_to_f64(va), bits_to_f64(vb)));
            if (n.op == BVOp::FMul) return (w == 32) ? f32_to_bits(fparith::mul(bits_to_f32(va), bits_to_f32(vb))) : f64_to_bits(fparith::mul(bits_to_f64(va), bits_to_f64(vb)));
            return (w == 32) ? f32_to_bits(fparith::div(bits_to_f32(va), bits_to_f32(vb))) : f64_to_bits(fparith::div(bits_to_f64(va), bits_to_f64(vb)));
        }
        case BVOp::FSqrt: return (w == 32) ? f32_to_bits(std::sqrt(bits_to_f32(va))) : f64_to_bits(std::sqrt(bits_to_f64(va)));
        case BVOp::FAbs:  return (w == 32) ? f32_to_bits(std::fabs(bits_to_f32(va))) : f64_to_bits(std::fabs(bits_to_f64(va)));
        case BVOp::FNeg:  return (w == 32) ? f32_to_bits(-bits_to_f32(va)) : f64_to_bits(-bits_to_f64(va));
        case BVOp::FFloor: return (w == 32) ? f32_to_bits(std::floor(bits_to_f32(va))) : f64_to_bits(std::floor(bits_to_f64(va)));
        case BVOp::FCeil:  return (w == 32) ? f32_to_bits(std::ceil(bits_to_f32(va)))  : f64_to_bits(std::ceil(bits_to_f64(va)));
        case BVOp::FRound: return (w == 32) ? f32_to_bits(std::round(bits_to_f32(va))) : f64_to_bits(std::round(bits_to_f64(va)));
        case BVOp::FTrunc: return (w == 32) ? f32_to_bits(std::trunc(bits_to_f32(va))) : f64_to_bits(std::trunc(bits_to_f64(va)));
        case BVOp::FNearbyInt: return (w == 32) ? f32_to_bits(std::nearbyint(bits_to_f32(va))) : f64_to_bits(std::nearbyint(bits_to_f64(va)));
        case BVOp::FFma:   return (w == 32) ? f32_to_bits(std::fma(bits_to_f32(va), bits_to_f32(vb), bits_to_f32(vc)))
                                            : f64_to_bits(std::fma(bits_to_f64(va), bits_to_f64(vb), bits_to_f64(vc)));
        case BVOp::FMin:   return eval_ieee_fmin_fmax(va, vb, w, false);
        case BVOp::FMax:   return eval_ieee_fmin_fmax(va, vb, w, true);
        case BVOp::FEq:    return (aw == 32) ? (bits_to_f32(va) == bits_to_f32(vb) ? 1 : 0) : (bits_to_f64(va) == bits_to_f64(vb) ? 1 : 0);
        case BVOp::FNe:    return (aw == 32) ? (bits_to_f32(va) != bits_to_f32(vb) ? 1 : 0) : (bits_to_f64(va) != bits_to_f64(vb) ? 1 : 0);
        case BVOp::FLt:    return (aw == 32) ? (bits_to_f32(va) < bits_to_f32(vb) ? 1 : 0)  : (bits_to_f64(va) < bits_to_f64(vb) ? 1 : 0);
        case BVOp::FLe:    return (aw == 32) ? (bits_to_f32(va) <= bits_to_f32(vb) ? 1 : 0) : (bits_to_f64(va) <= bits_to_f64(vb) ? 1 : 0);
        case BVOp::FGt:    return (aw == 32) ? (bits_to_f32(va) > bits_to_f32(vb) ? 1 : 0)  : (bits_to_f64(va) > bits_to_f64(vb) ? 1 : 0);
        case BVOp::FGe:    return (aw == 32) ? (bits_to_f32(va) >= bits_to_f32(vb) ? 1 : 0) : (bits_to_f64(va) >= bits_to_f64(vb) ? 1 : 0);
        case BVOp::SiToFp: {
            int64_t sv = sign_extend_bits(va, aw);
            return (w == 32) ? f32_to_bits(static_cast<float>(sv)) : f64_to_bits(static_cast<double>(sv));
        }
        case BVOp::FpToSi: {
            double d = (aw == 32) ? static_cast<double>(bits_to_f32(va)) : bits_to_f64(va);
            if (!std::isfinite(d)) return 0;
            if (w == 32) {
                if (d <= static_cast<double>(INT32_MIN)) return static_cast<uint32_t>(INT32_MIN);
                if (d >= static_cast<double>(INT32_MAX)) return static_cast<uint32_t>(INT32_MAX);
                return static_cast<uint32_t>(static_cast<int32_t>(d));
            }
            if (d <= -9223372036854775808.0) return static_cast<uint64_t>(INT64_MIN);
            if (d >= 9223372036854775807.0) return static_cast<uint64_t>(INT64_MAX);
            return static_cast<uint64_t>(static_cast<int64_t>(d)) & m;
        }
        case BVOp::FpExt:   return f64_to_bits(static_cast<double>(bits_to_f32(va)));
        case BVOp::FpTrunc: return f32_to_bits(static_cast<float>(bits_to_f64(va)));
        case BVOp::ArrayVar:
        case BVOp::Select:
        case BVOp::Store:
        case BVOp::UF:
            return 0;
    }
    return 0;
}

void BVContext::compute_cone(BVNodeId root, std::vector<BVNodeId>& out_nodes, std::vector<uint32_t>& out_vars) const {
    out_nodes.clear();
    out_vars.clear();
    if (root >= nodes_.size()) return;
    auto& reachable = scratch_cone_.reachable;
    auto& stack = scratch_cone_.stack;
    if (reachable.size() < nodes_.size()) reachable.resize(nodes_.size(), 0);
    stack.assign(1, root);
    reachable[root] = 1;
    for (size_t idx = 0; idx < stack.size(); ++idx) {
        const BVNode& n = nodes_[stack[idx]];
        if (n.op == BVOp::UF) {
            for (BVNodeId ch : uf_args(stack[idx])) {
                if (ch < nodes_.size() && !reachable[ch]) { reachable[ch] = 1; stack.push_back(ch); }
            }
        } else {
            for (BVNodeId ch : {n.a, n.b, n.c}) {
                if (ch < nodes_.size() && !reachable[ch]) { reachable[ch] = 1; stack.push_back(ch); }
            }
        }
    }
    std::sort(stack.begin(), stack.end());
    for (BVNodeId id : stack) {
        reachable[id] = 0;
        out_nodes.push_back(id);
        if (nodes_[id].op == BVOp::Var) out_vars.push_back(static_cast<uint32_t>(nodes_[id].imm));
    }
}

namespace {
uint64_t eval_math_uf_node(const BVContext& ctx, BVNodeId id, const std::vector<uint64_t>& node_vals, bool* exact_out = nullptr) {
    const BVNode& n = ctx.nodes()[id];
    if (n.width != 64) { if (exact_out) *exact_out = false; return 0; }
    std::string_view sym = ctx.uf_symbol_name(n.imm);
    const auto& args = ctx.uf_args(id);
    for (BVNodeId a : args) {
        if (a < ctx.nodes().size() && ctx.nodes()[a].width != 64) { if (exact_out) *exact_out = false; return 0; }
    }
    auto arg_d = [&](size_t i) -> double {
        if (i >= args.size() || args[i] >= node_vals.size()) return 0.0;
        double d = 0.0;
        std::memcpy(&d, &node_vals[args[i]], sizeof(d));
        return d;
    };
    auto d2b = [](double d) -> uint64_t {
        uint64_t b = 0;
        std::memcpy(&b, &d, sizeof(b));
        return b;
    };
    if (sym == "Math.sin" && !args.empty()) return d2b(std::sin(arg_d(0)));
    if (sym == "Math.cos" && !args.empty()) return d2b(std::cos(arg_d(0)));
    if (sym == "Math.tan" && !args.empty()) return d2b(std::tan(arg_d(0)));
    if (sym == "Math.exp" && !args.empty()) return d2b(std::exp(arg_d(0)));
    if (sym == "Math.log" && !args.empty()) return d2b(std::log(arg_d(0)));
    if (sym == "Math.hypot" && args.size() >= 2) return d2b(std::hypot(arg_d(0), arg_d(1)));
    if (sym == "Math.atan2" && args.size() >= 2) return d2b(std::atan2(arg_d(0), arg_d(1)));
    if (exact_out) *exact_out = false;
    return 0;
}

struct WideBits {
    uint32_t width = 0;
    std::vector<uint64_t> limbs;

    static WideBits from_u64(uint64_t v, uint32_t w) {
        WideBits r; r.width = w;
        r.limbs.assign(std::max<size_t>(1u, (w + 63u) / 64u), 0ULL);
        r.limbs[0] = v & width_mask(std::min<uint32_t>(w, 64u));
        return r;
    }
    static WideBits from_limbs(const std::vector<uint64_t>& src, uint32_t w) {
        WideBits r; r.width = w;
        const size_t n = std::max<size_t>(1u, (w + 63u) / 64u);
        r.limbs.assign(n, 0ULL);
        for (size_t i = 0; i < std::min(n, src.size()); ++i) r.limbs[i] = src[i];
        r.mask_top();
        return r;
    }
    uint64_t low64() const noexcept { return limbs.empty() ? 0ULL : limbs[0]; }
    bool is_nonzero() const noexcept {
        for (uint64_t l : limbs) if (l != 0ULL) return true;
        return false;
    }
    bool get_bit(uint32_t bit) const noexcept {
        const size_t li = bit / 64u;
        return li < limbs.size() && ((limbs[li] >> (bit % 64u)) & 1ULL) != 0ULL;
    }
    void set_bit(uint32_t bit, bool v) noexcept {
        const size_t li = bit / 64u;
        if (v && li < limbs.size()) limbs[li] |= (1ULL << (bit % 64u));
    }
    void mask_top() noexcept {
        const uint32_t rem = width % 64u;
        if (!limbs.empty() && rem != 0) limbs.back() &= (1ULL << rem) - 1ULL;
    }
};

bool eval_wide_op(const BVNode& n, const std::vector<BVNode>& nodes,
                  const std::vector<WideBits>& wide_vals, WideBits& out) {
    const uint32_t w = n.width;
    out = WideBits::from_u64(0ULL, w);
    switch (n.op) {
        case BVOp::Extract: {
            const WideBits& a = wide_vals[n.a];
            for (uint32_t i = 0; i < w; ++i) out.set_bit(i, a.get_bit(n.extra + i));
            return true;
        }
        case BVOp::Concat: {
            const WideBits& hi = wide_vals[n.a];
            const WideBits& lo = wide_vals[n.b];
            const uint32_t lo_w = nodes[n.b].width;
            for (uint32_t i = 0; i < lo_w && i < w; ++i) out.set_bit(i, lo.get_bit(i));
            for (uint32_t i = 0; lo_w + i < w; ++i) out.set_bit(lo_w + i, hi.get_bit(i));
            return true;
        }
        case BVOp::ZExt: {
            const WideBits& a = wide_vals[n.a];
            for (uint32_t i = 0; i < a.width && i < w; ++i) out.set_bit(i, a.get_bit(i));
            return true;
        }
        case BVOp::SExt: {
            const WideBits& a = wide_vals[n.a];
            const bool sb = a.width > 0 && a.get_bit(a.width - 1u);
            for (uint32_t i = 0; i < a.width && i < w; ++i) out.set_bit(i, a.get_bit(i));
            for (uint32_t i = a.width; i < w; ++i) out.set_bit(i, sb);
            return true;
        }
        case BVOp::Not: {
            const WideBits& a = wide_vals[n.a];
            for (size_t i = 0; i < out.limbs.size(); ++i) out.limbs[i] = ~(i < a.limbs.size() ? a.limbs[i] : 0ULL);
            out.mask_top();
            return true;
        }
        case BVOp::And: case BVOp::Or: case BVOp::Xor: {
            const WideBits& a = wide_vals[n.a];
            const WideBits& b = wide_vals[n.b];
            for (size_t i = 0; i < out.limbs.size(); ++i) {
                const uint64_t la = i < a.limbs.size() ? a.limbs[i] : 0ULL;
                const uint64_t lb = i < b.limbs.size() ? b.limbs[i] : 0ULL;
                out.limbs[i] = (n.op == BVOp::And) ? (la & lb) : (n.op == BVOp::Or ? (la | lb) : (la ^ lb));
            }
            out.mask_top();
            return true;
        }
        case BVOp::Ite: {
            const WideBits& src = wide_vals[n.a].is_nonzero() ? wide_vals[n.b] : wide_vals[n.c];
            out = WideBits::from_limbs(src.limbs, w);
            return true;
        }
        case BVOp::Eq: case BVOp::Ne: {
            const WideBits& a = wide_vals[n.a];
            const WideBits& b = wide_vals[n.b];
            const size_t nlimbs = std::max(a.limbs.size(), b.limbs.size());
            bool eq = true;
            for (size_t i = 0; i < nlimbs; ++i) {
                if ((i < a.limbs.size() ? a.limbs[i] : 0ULL) != (i < b.limbs.size() ? b.limbs[i] : 0ULL)) { eq = false; break; }
            }
            out.limbs[0] = ((n.op == BVOp::Eq) ? eq : !eq) ? 1ULL : 0ULL;
            return true;
        }
        default: return false;
    }
}

bool node_needs_wide(const BVNode& n, const std::vector<BVNode>& nodes) noexcept {
    if (n.width > 64) return true;
    const auto wide = [&](BVNodeId id) { return id < nodes.size() && nodes[id].width > 64; };
    switch (n.op) {
        case BVOp::Const: case BVOp::Var: case BVOp::UF:
        case BVOp::ArrayVar: case BVOp::Select: case BVOp::Store: return false;
        case BVOp::Extract: case BVOp::ZExt: case BVOp::SExt: case BVOp::Not: case BVOp::Neg:
        case BVOp::Clz: case BVOp::Ctz: case BVOp::Popcnt:
        case BVOp::FSqrt: case BVOp::FAbs: case BVOp::FNeg: case BVOp::FFloor: case BVOp::FCeil:
        case BVOp::FRound: case BVOp::FTrunc: case BVOp::FNearbyInt:
        case BVOp::SiToFp: case BVOp::FpToSi: case BVOp::FpExt: case BVOp::FpTrunc: return wide(n.a);
        case BVOp::Ite: case BVOp::FFma: return wide(n.a) || wide(n.b) || wide(n.c);
        default: return wide(n.a) || wide(n.b);
    }
}

template <typename EvalNarrowFn>
bool eval_nodes_wide_impl(
    const BVContext& ctx, const std::vector<BVNodeId>* subset,
    const std::vector<uint64_t>* var_u64, const std::vector<std::vector<uint64_t>>* var_wide,
    std::vector<uint64_t>& node_vals, EvalNarrowFn&& eval_narrow,
    BVNodeId check_root = UINT32_MAX, bool* out_root_nonzero = nullptr
) {
    const auto& nodes = ctx.nodes();
    std::vector<WideBits> wide_vals(nodes.size());
    bool exact = true;
    auto eval_one = [&](BVNodeId id) {
        const BVNode& n = nodes[id];
        if (n.op == BVOp::Var) {
            const size_t vi = static_cast<size_t>(n.imm);
            if (var_wide && vi < var_wide->size()) wide_vals[id] = WideBits::from_limbs((*var_wide)[vi], n.width);
            else wide_vals[id] = WideBits::from_u64((var_u64 && vi < var_u64->size()) ? (*var_u64)[vi] : 0ULL, n.width);
        } else if (n.op == BVOp::Const) {
            wide_vals[id] = WideBits::from_u64(n.imm, n.width);
        } else if (n.op == BVOp::UF) {
            wide_vals[id] = WideBits::from_u64(eval_math_uf_node(ctx, id, node_vals, &exact), n.width);
        } else if (n.op == BVOp::ArrayVar || n.op == BVOp::Select || n.op == BVOp::Store) {
            exact = false;
            wide_vals[id] = WideBits::from_u64(0ULL, n.width);
        } else if (!node_needs_wide(n, nodes)) {
            wide_vals[id] = WideBits::from_u64(eval_narrow(n, node_vals[n.a], node_vals[n.b], node_vals[n.c]), n.width);
        } else if (!eval_wide_op(n, nodes, wide_vals, wide_vals[id])) {
            exact = false;
            wide_vals[id] = WideBits::from_u64(0ULL, n.width);
        }
        node_vals[id] = wide_vals[id].low64();
    };
    if (subset) for (BVNodeId id : *subset) eval_one(id);
    else for (size_t i = 0; i < nodes.size(); ++i) eval_one(static_cast<BVNodeId>(i));
    if (out_root_nonzero && check_root < wide_vals.size()) *out_root_nonzero = wide_vals[check_root].is_nonzero();
    return exact;
}
} // namespace

bool BVContext::evaluate_cone_exact(
    const std::vector<BVNodeId>& cone_nodes, const std::vector<uint64_t>& var_values,
    std::vector<uint64_t>& node_vals, BVNodeId root, bool* out_root_nonzero
) const {
    if (node_vals.size() < nodes_.size()) node_vals.resize(nodes_.size(), 0);
    bool any_wide = false;
    for (BVNodeId id : cone_nodes) if (nodes_[id].width > 64) { any_wide = true; break; }
    if (!any_wide) {
        bool exact = true;
        for (BVNodeId id : cone_nodes) {
            const BVNode& n = nodes_[id];
            if (n.op == BVOp::Var) {
                node_vals[id] = ((n.imm < var_values.size()) ? var_values[static_cast<size_t>(n.imm)] : 0) & width_mask(n.width);
            } else if (n.op == BVOp::Const) {
                node_vals[id] = n.imm & width_mask(n.width);
            } else if (n.op == BVOp::UF) {
                node_vals[id] = eval_math_uf_node(*this, id, node_vals, &exact);
            } else if (n.op == BVOp::ArrayVar || n.op == BVOp::Select || n.op == BVOp::Store) {
                exact = false; node_vals[id] = 0;
            } else {
                node_vals[id] = eval_node_concrete(n, node_vals[n.a], node_vals[n.b], node_vals[n.c]);
            }
        }
        if (out_root_nonzero && root < node_vals.size()) *out_root_nonzero = (node_vals[root] != 0ULL);
        return exact;
    }
    return eval_nodes_wide_impl(
        *this, &cone_nodes, &var_values, nullptr, node_vals,
        [this](const BVNode& n, uint64_t a, uint64_t b, uint64_t c) { return eval_node_concrete(n, a, b, c); },
        root, out_root_nonzero);
}

void BVContext::evaluate_cone(const std::vector<BVNodeId>& cone_nodes, const std::vector<uint64_t>& var_values, std::vector<uint64_t>& node_vals) const {
    (void)evaluate_cone_exact(cone_nodes, var_values, node_vals);
}

void BVContext::evaluate_all(const std::vector<uint64_t>& var_values, std::vector<uint64_t>& node_vals) const {
    node_vals.resize(nodes_.size(), 0);
    bool any_wide = false;
    for (const auto& n : nodes_) if (n.width > 64) { any_wide = true; break; }
    if (!any_wide) {
        for (size_t i = 0; i < nodes_.size(); ++i) {
            const BVNode& n = nodes_[i];
            if (n.op == BVOp::Var) node_vals[i] = ((n.imm < var_values.size()) ? var_values[static_cast<size_t>(n.imm)] : 0) & width_mask(n.width);
            else if (n.op == BVOp::Const) node_vals[i] = n.imm & width_mask(n.width);
            else if (n.op == BVOp::UF) node_vals[i] = eval_math_uf_node(*this, static_cast<BVNodeId>(i), node_vals);
            else node_vals[i] = eval_node_concrete(n, node_vals[n.a], node_vals[n.b], node_vals[n.c]);
        }
        return;
    }
    (void)eval_nodes_wide_impl(
        *this, nullptr, &var_values, nullptr, node_vals,
        [this](const BVNode& n, uint64_t a, uint64_t b, uint64_t c) { return eval_node_concrete(n, a, b, c); });
}

uint64_t BVContext::eval_concrete(BVNodeId root, const std::vector<uint64_t>& var_values) const {
    std::vector<uint64_t> node_vals;
    evaluate_all(var_values, node_vals);
    return (root < node_vals.size()) ? node_vals[root] : 0;
}

bool BVContext::eval_concrete_nonzero_exact(
    BVNodeId root, const std::vector<uint64_t>& var_values, bool& out_nonzero
) const {
    if (root >= nodes_.size()) { out_nonzero = false; return false; }
    BVCone& sc = scratch_cone();
    compute_cone(root, sc.nodes, sc.vars);
    std::vector<uint64_t> node_vals(nodes_.size(), 0);
    return evaluate_cone_exact(sc.nodes, var_values, node_vals, root, &out_nonzero);
}

bool BVContext::eval_concrete_wide(
    BVNodeId root, const std::vector<std::vector<uint64_t>>& wide_var_values,
    uint64_t& out_val, bool* out_nonzero
) const {
    if (root >= nodes_.size()) { out_val = 0; if (out_nonzero) *out_nonzero = false; return false; }
    BVCone& sc = scratch_cone();
    compute_cone(root, sc.nodes, sc.vars);
    std::vector<uint64_t> node_vals(nodes_.size(), 0);
    const bool exact = eval_nodes_wide_impl(
        *this, &sc.nodes, nullptr, &wide_var_values, node_vals,
        [this](const BVNode& n, uint64_t a, uint64_t b, uint64_t c) { return eval_node_concrete(n, a, b, c); },
        root, out_nonzero);
    out_val = node_vals[root];
    return exact;
}

} // namespace brass::verify
