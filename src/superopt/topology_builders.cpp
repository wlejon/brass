#include <brass/superopt/topology_builders.hpp>

#include <algorithm>
#include <array>
#include <climits>
#include <numeric>
#include <unordered_map>

namespace brass::superopt {

namespace {

Value* build_int_const(Builder& b, Type ty, int64_t v) {
    if (ty == Type::i32()) {
        return b.build_iconst_i32(static_cast<int32_t>(v));
    }
    return b.build_iconst_i64(v);
}

uint32_t popcount64(uint64_t v) noexcept {
    return static_cast<uint32_t>(__builtin_popcountll(v));
}

uint32_t ctz64(uint64_t v) noexcept {
    return v == 0 ? 64u : static_cast<uint32_t>(__builtin_ctzll(v));
}

bool compute_affine_encoding(Type val_type, const std::vector<int64_t>& vals,
                             uint64_t max_code, int64_t& out_base, uint64_t& out_scale) {
    if (vals.empty()) return false;
    std::vector<int64_t> norm;
    norm.reserve(vals.size());
    for (int64_t v : vals) norm.push_back(normalize_const(val_type, v));
    int64_t min_v = *std::min_element(norm.begin(), norm.end());
    uint64_t g = 0;
    for (int64_t v : norm) {
        uint64_t d = static_cast<uint64_t>(v) - static_cast<uint64_t>(min_v);
        if (d != 0) g = (g == 0) ? d : std::gcd(g, d);
    }
    if (g == 0) g = 1;
    uint64_t max_q = 0;
    for (int64_t v : norm) {
        uint64_t d = static_cast<uint64_t>(v) - static_cast<uint64_t>(min_v);
        uint64_t q = d / g;
        if (q > max_code) return false;
        if (q > max_q) max_q = q;
    }
    out_base = min_v;
    out_scale = g;
    return true;
}

Value* decode_affine_value(Builder& b, Value* q64, Type val_type, int64_t base, uint64_t scale) {
    Value* scaled = q64;
    if (scale > 1) {
        if ((scale & (scale - 1)) == 0) {
            scaled = b.build_shl(q64, b.build_iconst_i64(static_cast<int64_t>(ctz64(scale))));
        } else {
            scaled = b.build_mul(q64, b.build_iconst_i64(static_cast<int64_t>(scale)));
        }
    }
    if (val_type == Type::i32()) {
        Value* v32 = b.build_trunc_i32(scaled);
        if (base != 0) {
            v32 = b.build_add(v32, b.build_iconst_i32(static_cast<int32_t>(base)));
        }
        return v32;
    }
    if (base != 0) {
        return b.build_add(scaled, b.build_iconst_i64(base));
    }
    return scaled;
}

uint64_t next_odd_multiplier(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return z | 1ULL;
}

Value* build_balanced_or(Builder& b, const std::vector<Value*>& leaves, size_t lo, size_t hi) {
    if (hi - lo == 1) return leaves[lo];
    const size_t mid = lo + (hi - lo) / 2;
    Value* l = build_balanced_or(b, leaves, lo, mid);
    Value* r = build_balanced_or(b, leaves, mid, hi);
    return b.build_or(l, r);
}

void emit_bst_blocks(Builder& b, Value* x, Type key_type, Type val_type,
                     const std::vector<std::pair<int64_t, int64_t>>& sorted_cases,
                     size_t lo, size_t hi, BasicBlock* cur_bb, BasicBlock* merge_bb,
                     int64_t default_val) {
    b.position_at_end(cur_bb);
    if (lo >= hi) {
        b.build_br(merge_bb, {build_int_const(b, val_type, default_val)});
        return;
    }
    if (hi - lo == 1) {
        BasicBlock* hit_bb = b.append_block("bst_hit");
        BasicBlock* miss_bb = b.append_block("bst_miss");
        b.position_at_end(cur_bb);
        Value* eq = b.build_eq(x, build_int_const(b, key_type, sorted_cases[lo].first));
        b.build_br_if(eq, hit_bb, {}, miss_bb, {});
        b.position_at_end(hit_bb);
        b.build_br(merge_bb, {build_int_const(b, val_type, sorted_cases[lo].second)});
        b.position_at_end(miss_bb);
        b.build_br(merge_bb, {build_int_const(b, val_type, default_val)});
        return;
    }
    const size_t mid = lo + (hi - lo) / 2;
    BasicBlock* eq_bb = b.append_block("bst_eq");
    BasicBlock* ne_bb = b.append_block("bst_ne");
    BasicBlock* left_bb = b.append_block("bst_lt");
    BasicBlock* right_bb = b.append_block("bst_gt");

    b.position_at_end(cur_bb);
    Value* pivot = build_int_const(b, key_type, sorted_cases[mid].first);
    Value* is_eq = b.build_eq(x, pivot);
    b.build_br_if(is_eq, eq_bb, {}, ne_bb, {});

    b.position_at_end(eq_bb);
    b.build_br(merge_bb, {build_int_const(b, val_type, sorted_cases[mid].second)});

    b.position_at_end(ne_bb);
    Value* is_lt = b.build_slt(x, pivot);
    b.build_br_if(is_lt, left_bb, {}, right_bb, {});

    emit_bst_blocks(b, x, key_type, val_type, sorted_cases, lo, mid, left_bb, merge_bb, default_val);
    emit_bst_blocks(b, x, key_type, val_type, sorted_cases, mid + 1, hi, right_bb, merge_bb, default_val);
}

} // namespace

const char* to_string(PredicateTopologyKind kind) noexcept {
    switch (kind) {
        case PredicateTopologyKind::LinearOrChain:    return "LinearOrChain";
        case PredicateTopologyKind::BalancedOrTree:   return "BalancedOrTree";
        case PredicateTopologyKind::ContiguousRange:  return "ContiguousRange";
        case PredicateTopologyKind::SingleBitMaskEq:  return "SingleBitMaskEq";
        case PredicateTopologyKind::StridedRangeMask: return "StridedRangeMask";
        case PredicateTopologyKind::BitmaskSet64:     return "BitmaskSet64";
        case PredicateTopologyKind::EvolvedBvDag:     return "EvolvedBvDag";
    }
    return "Unknown";
}

const char* to_string(SwitchTopologyKind kind) noexcept {
    switch (kind) {
        case SwitchTopologyKind::SwitchBaseline:       return "SwitchBaseline";
        case SwitchTopologyKind::LinearSelectChain:    return "LinearSelectChain";
        case SwitchTopologyKind::BalancedBranchBST:    return "BalancedBranchBST";
        case SwitchTopologyKind::BitPackedLookup64:    return "BitPackedLookup64";
        case SwitchTopologyKind::PerfectHashRegLookup: return "PerfectHashRegLookup";
    }
    return "Unknown";
}

int64_t normalize_const(Type ty, int64_t v) noexcept {
    if (ty == Type::i32()) {
        return static_cast<int64_t>(static_cast<int32_t>(v));
    }
    return v;
}

PredicateAnalysis analyze_predicate_set(Type key_type, const std::vector<int64_t>& constants) {
    PredicateAnalysis pa;
    pa.sorted_unique.reserve(constants.size());
    for (int64_t c : constants) pa.sorted_unique.push_back(normalize_const(key_type, c));
    std::sort(pa.sorted_unique.begin(), pa.sorted_unique.end());
    pa.sorted_unique.erase(std::unique(pa.sorted_unique.begin(), pa.sorted_unique.end()),
                           pa.sorted_unique.end());
    if (pa.sorted_unique.empty()) return pa;

    const size_t k = pa.sorted_unique.size();
    pa.lo = pa.sorted_unique.front();
    pa.hi = pa.sorted_unique.back();
    pa.span = static_cast<uint64_t>(pa.hi) - static_cast<uint64_t>(pa.lo);

    if (k >= 2 && pa.span == static_cast<uint64_t>(k - 1)) {
        pa.contiguous = true;
    }

    // Hypercube / SingleBitMaskEq: k = 2^m and exactly m bits vary across all elements.
    if (k >= 2 && (k & (k - 1)) == 0) {
        const uint64_t type_mask = (key_type == Type::i32()) ? 0xFFFFFFFFULL : ~0ULL;
        uint64_t all_or = 0;
        uint64_t all_and = type_mask;
        for (int64_t c : pa.sorted_unique) {
            uint64_t u = static_cast<uint64_t>(c) & type_mask;
            all_or |= u;
            all_and &= u;
        }
        uint64_t diff = (all_or ^ all_and) & type_mask;
        uint32_t m = ctz64(static_cast<uint64_t>(k));
        if (popcount64(diff) == m) {
            pa.single_bit_mask = true;
            pa.fixed_mask = (~diff) & type_mask;
            pa.fixed_value = all_and & pa.fixed_mask;
        }
    }

    // Strided arithmetic progression with power-of-two stride 2^s (s >= 1).
    if (k >= 3 && !pa.contiguous) {
        uint64_t step = static_cast<uint64_t>(pa.sorted_unique[1]) - static_cast<uint64_t>(pa.sorted_unique[0]);
        if (step >= 2 && (step & (step - 1)) == 0) {
            bool ok = true;
            for (size_t i = 2; i < k; ++i) {
                uint64_t d = static_cast<uint64_t>(pa.sorted_unique[i]) -
                             static_cast<uint64_t>(pa.sorted_unique[i - 1]);
                if (d != step) {
                    ok = false;
                    break;
                }
            }
            if (ok && pa.span == step * static_cast<uint64_t>(k - 1)) {
                pa.strided_pow2 = true;
                pa.stride_shift = ctz64(step);
            }
        }
    }

    // 64-bit bitmask set: unsigned span < 64.
    if (k >= 2 && pa.span < 64ULL) {
        uint64_t mask = 0;
        for (int64_t c : pa.sorted_unique) {
            uint64_t bit = static_cast<uint64_t>(c) - static_cast<uint64_t>(pa.lo);
            mask |= (1ULL << bit);
        }
        pa.fits_bitmask64 = true;
        pa.bitmask64 = mask;
    }

    return pa;
}

std::optional<BitPackedPlan> try_plan_bitpacked_lookup(
    Type key_type, Type val_type,
    const std::vector<std::pair<int64_t, int64_t>>& cases,
    int64_t default_val
) {
    if (cases.empty()) return std::nullopt;
    std::vector<std::pair<int64_t, int64_t>> norm;
    norm.reserve(cases.size());
    for (const auto& [k, v] : cases) {
        norm.emplace_back(normalize_const(key_type, k), normalize_const(val_type, v));
    }
    std::sort(norm.begin(), norm.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (size_t i = 1; i < norm.size(); ++i) {
        if (norm[i].first == norm[i - 1].first) return std::nullopt;
    }

    const int64_t min_k = norm.front().first;
    const int64_t max_k = norm.back().first;
    const uint64_t span = static_cast<uint64_t>(max_k) - static_cast<uint64_t>(min_k);
    if (span >= 64ULL) return std::nullopt;

    std::vector<int64_t> all_vals;
    all_vals.reserve(norm.size() + 1);
    const int64_t norm_def = normalize_const(val_type, default_val);
    all_vals.push_back(norm_def);
    for (const auto& [k, v] : norm) all_vals.push_back(v);

    static constexpr std::array<uint32_t, 5> kBits = {1, 2, 4, 8, 16};
    for (uint32_t idx = 0; idx < kBits.size(); ++idx) {
        const uint32_t b = kBits[idx];
        if ((span + 1ULL) * static_cast<uint64_t>(b) > 64ULL) continue;
        const uint64_t max_code = (1ULL << b) - 1ULL;
        int64_t base = 0;
        uint64_t scale = 1;
        if (!compute_affine_encoding(val_type, all_vals, max_code, base, scale)) continue;

        auto encode = [&](int64_t v) -> uint64_t {
            return (static_cast<uint64_t>(v) - static_cast<uint64_t>(base)) / scale;
        };
        uint64_t packed = 0;
        const uint64_t def_code = encode(norm_def);
        for (uint64_t slot = 0; slot <= span; ++slot) {
            packed |= (def_code << (slot * b));
        }
        for (const auto& [k, v] : norm) {
            const uint64_t slot = static_cast<uint64_t>(k) - static_cast<uint64_t>(min_k);
            const uint64_t clear_mask = ~(max_code << (slot * b));
            packed = (packed & clear_mask) | (encode(v) << (slot * b));
        }
        BitPackedPlan plan;
        plan.min_key = min_k;
        plan.span = span;
        plan.entry_bits = b;
        plan.shift_log2 = idx;
        plan.packed_vals = packed;
        plan.val_base = base;
        plan.val_scale = scale;
        plan.default_val = norm_def;
        return plan;
    }
    return std::nullopt;
}

std::optional<PerfectHashPlan> try_plan_perfect_hash_lookup(
    Type key_type, Type val_type,
    const std::vector<std::pair<int64_t, int64_t>>& cases,
    int64_t default_val,
    uint32_t max_trials
) {
    if (cases.size() < 2 || cases.size() > 8) return std::nullopt;
    std::vector<std::pair<int64_t, int64_t>> norm;
    norm.reserve(cases.size());
    for (const auto& [k, v] : cases) {
        norm.emplace_back(normalize_const(key_type, k), normalize_const(val_type, v));
    }
    std::sort(norm.begin(), norm.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (size_t i = 1; i < norm.size(); ++i) {
        if (norm[i].first == norm[i - 1].first) return std::nullopt;
    }

    const int64_t min_k = norm.front().first;
    const int64_t max_k = norm.back().first;
    const uint64_t span = static_cast<uint64_t>(max_k) - static_cast<uint64_t>(min_k);

    uint32_t lg_slots = 0;
    uint32_t entry_bits = 0;
    uint32_t entry_shift = 0;
    uint64_t sentinel = 0;
    if (span < 255ULL) {
        lg_slots = 3;
        entry_bits = 8;
        entry_shift = 3;
        sentinel = 0xFFULL;
    } else if (norm.size() <= 4 && span < 65535ULL) {
        lg_slots = 2;
        entry_bits = 16;
        entry_shift = 4;
        sentinel = 0xFFFFULL;
    } else {
        return std::nullopt;
    }

    std::vector<int64_t> case_vals;
    case_vals.reserve(norm.size());
    for (const auto& [k, v] : norm) case_vals.push_back(v);
    int64_t base = 0;
    uint64_t scale = 1;
    if (!compute_affine_encoding(val_type, case_vals, sentinel, base, scale)) {
        return std::nullopt;
    }

    const uint32_t num_slots = 1u << lg_slots;
    const uint32_t hash_shift = 64u - lg_slots;
    std::vector<uint64_t> deltas;
    deltas.reserve(norm.size());
    for (const auto& [k, v] : norm) {
        deltas.push_back(static_cast<uint64_t>(k) - static_cast<uint64_t>(min_k));
    }

    // Deterministic odd multiplier search (golden ratio first, then splitmix64 odd probes).
    static constexpr uint64_t kSeedMultipliers[] = {
        0x9E3779B97F4A7C15ULL,
        0xBF58476D1CE4E5B9ULL,
        0x94D049BB133111EBULL,
        0xD6E8FEB86659FD93ULL,
        0xA0761D6478BD642FULL,
        0xE7037ED1A0B428DBULL,
    };
    uint64_t rng = 0x123456789ABCDEF1ULL ^ (span * 0x9E3779B97F4A7C15ULL);
    for (uint32_t trial = 0; trial < max_trials; ++trial) {
        uint64_t mult = (trial < 6) ? kSeedMultipliers[trial] : next_odd_multiplier(rng);
        uint32_t used_mask = 0;
        bool collision = false;
        uint64_t key_table = 0;
        for (uint32_t s = 0; s < num_slots; ++s) {
            key_table |= (sentinel << (s * entry_bits));
        }
        uint64_t val_table = 0;
        for (size_t i = 0; i < norm.size(); ++i) {
            uint32_t slot = static_cast<uint32_t>((deltas[i] * mult) >> hash_shift);
            if (used_mask & (1u << slot)) {
                collision = true;
                break;
            }
            used_mask |= (1u << slot);
            const uint64_t clear_mask = ~(sentinel << (slot * entry_bits));
            key_table = (key_table & clear_mask) | (deltas[i] << (slot * entry_bits));
            uint64_t q = (static_cast<uint64_t>(norm[i].second) - static_cast<uint64_t>(base)) / scale;
            val_table |= (q << (slot * entry_bits));
        }
        if (!collision) {
            PerfectHashPlan plan;
            plan.min_key = min_k;
            plan.lg_slots = lg_slots;
            plan.entry_bits = entry_bits;
            plan.entry_shift = entry_shift;
            plan.sentinel = sentinel;
            plan.multiplier = mult;
            plan.key_table = key_table;
            plan.val_table = val_table;
            plan.val_base = base;
            plan.val_scale = scale;
            plan.default_val = normalize_const(val_type, default_val);
            return plan;
        }
    }
    return std::nullopt;
}

Value* emit_predicate_expr(Builder& b, Value* x, const PredicateAnalysis& pa,
                           PredicateTopologyKind kind, bool negated) {
    if (pa.sorted_unique.empty()) {
        return b.build_iconst_i32(negated ? 1 : 0);
    }
    const Type key_type = x->type();
    Value* res = nullptr;

    if (pa.sorted_unique.size() == 1) {
        Value* c = build_int_const(b, key_type, pa.sorted_unique[0]);
        return negated ? b.build_ne(x, c) : b.build_eq(x, c);
    }

    switch (kind) {
        case PredicateTopologyKind::ContiguousRange: {
            if (!pa.contiguous) return nullptr;
            Value* delta = (pa.lo == 0) ? x : b.build_sub(x, build_int_const(b, key_type, pa.lo));
            res = b.build_ule(delta, build_int_const(b, key_type, static_cast<int64_t>(pa.span)));
            break;
        }
        case PredicateTopologyKind::SingleBitMaskEq: {
            if (!pa.single_bit_mask) return nullptr;
            Value* masked = b.build_and(x, build_int_const(b, key_type, static_cast<int64_t>(pa.fixed_mask)));
            res = b.build_eq(masked, build_int_const(b, key_type, static_cast<int64_t>(pa.fixed_value)));
            break;
        }
        case PredicateTopologyKind::StridedRangeMask: {
            if (!pa.strided_pow2) return nullptr;
            Value* delta = (pa.lo == 0) ? x : b.build_sub(x, build_int_const(b, key_type, pa.lo));
            Value* in_range = b.build_ule(delta, build_int_const(b, key_type, static_cast<int64_t>(pa.span)));
            const uint64_t stride_mask = (1ULL << pa.stride_shift) - 1ULL;
            Value* aligned = b.build_eq(
                b.build_and(delta, build_int_const(b, key_type, static_cast<int64_t>(stride_mask))),
                build_int_const(b, key_type, 0));
            res = b.build_and(in_range, aligned);
            break;
        }
        case PredicateTopologyKind::BitmaskSet64: {
            if (!pa.fits_bitmask64) return nullptr;
            Value* delta = (pa.lo == 0) ? x : b.build_sub(x, build_int_const(b, key_type, pa.lo));
            Value* in_range = b.build_ule(delta, build_int_const(b, key_type, static_cast<int64_t>(pa.span)));
            Value* d64 = (key_type == Type::i32()) ? b.build_zext_i64(delta) : delta;
            Value* safe_sh = b.build_and(d64, b.build_iconst_i64(63));
            Value* shifted = b.build_lshr(b.build_iconst_i64(static_cast<int64_t>(pa.bitmask64)), safe_sh);
            Value* bit = b.build_trunc_i32(b.build_and(shifted, b.build_iconst_i64(1)));
            res = b.build_and(in_range, bit);
            break;
        }
        case PredicateTopologyKind::BalancedOrTree: {
            std::vector<Value*> leaves;
            leaves.reserve(pa.sorted_unique.size());
            for (int64_t c : pa.sorted_unique) {
                leaves.push_back(b.build_eq(x, build_int_const(b, key_type, c)));
            }
            res = build_balanced_or(b, leaves, 0, leaves.size());
            break;
        }
        case PredicateTopologyKind::LinearOrChain:
        case PredicateTopologyKind::EvolvedBvDag: {
            res = b.build_eq(x, build_int_const(b, key_type, pa.sorted_unique[0]));
            for (size_t i = 1; i < pa.sorted_unique.size(); ++i) {
                Value* cmp = b.build_eq(x, build_int_const(b, key_type, pa.sorted_unique[i]));
                res = b.build_or(res, cmp);
            }
            break;
        }
    }
    if (res && negated) {
        res = b.build_xor(res, b.build_iconst_i32(1));
    }
    return res;
}

Value* emit_bitpacked_lookup_expr(Builder& b, Value* x, Type val_type, const BitPackedPlan& plan) {
    const Type key_type = x->type();
    Value* delta = (plan.min_key == 0) ? x : b.build_sub(x, build_int_const(b, key_type, plan.min_key));
    Value* in_range = b.build_ule(delta, build_int_const(b, key_type, static_cast<int64_t>(plan.span)));
    Value* d64 = (key_type == Type::i32()) ? b.build_zext_i64(delta) : delta;
    Value* idx64 = b.build_and(d64, b.build_iconst_i64(63));
    Value* shift64 = (plan.shift_log2 == 0)
                         ? idx64
                         : b.build_and(b.build_shl(idx64, b.build_iconst_i64(plan.shift_log2)),
                                       b.build_iconst_i64(63));
    const uint64_t entry_mask = (1ULL << plan.entry_bits) - 1ULL;
    Value* q64 = b.build_and(
        b.build_lshr(b.build_iconst_i64(static_cast<int64_t>(plan.packed_vals)), shift64),
        b.build_iconst_i64(static_cast<int64_t>(entry_mask)));
    Value* mapped = decode_affine_value(b, q64, val_type, plan.val_base, plan.val_scale);
    return b.build_select(in_range, mapped, build_int_const(b, val_type, plan.default_val));
}

Value* emit_perfect_hash_lookup_expr(Builder& b, Value* x, Type val_type, const PerfectHashPlan& plan) {
    const Type key_type = x->type();
    Value* delta = (plan.min_key == 0) ? x : b.build_sub(x, build_int_const(b, key_type, plan.min_key));
    Value* in_span = b.build_ult(delta, build_int_const(b, key_type, static_cast<int64_t>(plan.sentinel)));
    Value* d64 = (key_type == Type::i32()) ? b.build_zext_i64(delta) : delta;
    Value* prod = b.build_mul(d64, b.build_iconst_i64(static_cast<int64_t>(plan.multiplier)));
    Value* slot = b.build_lshr(prod, b.build_iconst_i64(static_cast<int64_t>(64u - plan.lg_slots)));
    Value* bit_pos = b.build_shl(slot, b.build_iconst_i64(static_cast<int64_t>(plan.entry_shift)));
    Value* mask_c = b.build_iconst_i64(static_cast<int64_t>(plan.sentinel));
    Value* exp_d = b.build_and(
        b.build_lshr(b.build_iconst_i64(static_cast<int64_t>(plan.key_table)), bit_pos), mask_c);
    Value* key_ok = b.build_eq(b.build_and(d64, mask_c), exp_d);
    Value* hit = b.build_and(in_span, key_ok);
    Value* q64 = b.build_and(
        b.build_lshr(b.build_iconst_i64(static_cast<int64_t>(plan.val_table)), bit_pos), mask_c);
    Value* mapped = decode_affine_value(b, q64, val_type, plan.val_base, plan.val_scale);
    return b.build_select(hit, mapped, build_int_const(b, val_type, plan.default_val));
}

Value* emit_linear_select_chain_expr(Builder& b, Value* x, Type val_type,
                                     const std::vector<std::pair<int64_t, int64_t>>& cases,
                                     int64_t default_val) {
    const Type key_type = x->type();
    Value* acc = build_int_const(b, val_type, normalize_const(val_type, default_val));
    for (const auto& [k, v] : cases) {
        Value* cmp = b.build_eq(x, build_int_const(b, key_type, normalize_const(key_type, k)));
        acc = b.build_select(cmp, build_int_const(b, val_type, normalize_const(val_type, v)), acc);
    }
    return acc;
}

Function* build_predicate_candidate(Module& mod, const std::string& fn_name,
                                    const PredicateSetSpec& spec, PredicateTopologyKind kind) {
    PredicateAnalysis pa = analyze_predicate_set(spec.key_type, spec.constants);
    Function* fn = mod.create_function(fn_name, Type::i32(), {spec.key_type});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    Value* x = b.add_block_param(entry, spec.key_type);
    b.position_at_end(entry);
    Value* res = emit_predicate_expr(b, x, pa, kind, spec.negated);
    if (!res) {
        mod.remove_function(fn);
        return nullptr;
    }
    b.build_ret(res);
    fn->rebuild_cfg_predecessors();
    return fn;
}

Function* build_switch_candidate(Module& mod, const std::string& fn_name,
                                 const ConstMapSwitchSpec& spec, SwitchTopologyKind kind) {
    if (spec.cases.empty()) return nullptr;
    Function* fn = mod.create_function(fn_name, spec.val_type, {spec.key_type});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    Value* x = b.add_block_param(entry, spec.key_type);
    b.position_at_end(entry);

    switch (kind) {
        case SwitchTopologyKind::SwitchBaseline: {
            BasicBlock* merge = b.append_block("merge");
            Value* ret_p = b.add_block_param(merge, spec.val_type);
            BasicBlock* def_bb = b.append_block("sw_def");
            std::vector<SwitchCase> sw_cases;
            sw_cases.reserve(spec.cases.size());
            for (size_t i = 0; i < spec.cases.size(); ++i) {
                BasicBlock* cbb = b.append_block("sw_c" + std::to_string(i));
                sw_cases.push_back(SwitchCase{
                    normalize_const(spec.key_type, spec.cases[i].first),
                    BranchTarget{cbb, {}}
                });
                b.position_at_end(cbb);
                b.build_br(merge, {build_int_const(b, spec.val_type, normalize_const(spec.val_type, spec.cases[i].second))});
            }
            b.position_at_end(def_bb);
            b.build_br(merge, {build_int_const(b, spec.val_type, normalize_const(spec.val_type, spec.default_val))});
            b.position_at_end(entry);
            b.build_switch(x, def_bb, Span<const SwitchCase>(sw_cases.data(), sw_cases.size()));
            b.position_at_end(merge);
            b.build_ret(ret_p);
            break;
        }
        case SwitchTopologyKind::LinearSelectChain: {
            Value* res = emit_linear_select_chain_expr(b, x, spec.val_type, spec.cases, spec.default_val);
            b.build_ret(res);
            break;
        }
        case SwitchTopologyKind::BalancedBranchBST: {
            std::vector<std::pair<int64_t, int64_t>> sorted;
            sorted.reserve(spec.cases.size());
            for (const auto& [k, v] : spec.cases) {
                sorted.emplace_back(normalize_const(spec.key_type, k), normalize_const(spec.val_type, v));
            }
            std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            BasicBlock* merge = b.append_block("bst_merge");
            Value* ret_p = b.add_block_param(merge, spec.val_type);
            emit_bst_blocks(b, x, spec.key_type, spec.val_type, sorted, 0, sorted.size(),
                            entry, merge, normalize_const(spec.val_type, spec.default_val));
            b.position_at_end(merge);
            b.build_ret(ret_p);
            break;
        }
        case SwitchTopologyKind::BitPackedLookup64: {
            auto plan = try_plan_bitpacked_lookup(spec.key_type, spec.val_type, spec.cases, spec.default_val);
            if (!plan) {
                mod.remove_function(fn);
                return nullptr;
            }
            b.build_ret(emit_bitpacked_lookup_expr(b, x, spec.val_type, *plan));
            break;
        }
        case SwitchTopologyKind::PerfectHashRegLookup: {
            auto plan = try_plan_perfect_hash_lookup(spec.key_type, spec.val_type, spec.cases, spec.default_val);
            if (!plan) {
                mod.remove_function(fn);
                return nullptr;
            }
            b.build_ret(emit_perfect_hash_lookup_expr(b, x, spec.val_type, *plan));
            break;
        }
    }

    fn->rebuild_cfg_predecessors();
    return fn;
}

} // namespace brass::superopt
