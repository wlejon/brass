#pragma once

#include <brass/mir/builder.hpp>
#include <brass/mir/function.hpp>
#include <brass/mir/module.hpp>
#include <brass/superopt/topology_search.hpp>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace brass::superopt {

struct PredicateAnalysis {
    std::vector<int64_t> sorted_unique;
    int64_t lo = 0;
    int64_t hi = 0;
    uint64_t span = 0;
    bool contiguous = false;
    bool single_bit_mask = false;
    uint64_t fixed_mask = 0;
    uint64_t fixed_value = 0;
    bool strided_pow2 = false;
    uint32_t stride_shift = 0;
    bool fits_bitmask64 = false;
    uint64_t bitmask64 = 0;
};

struct BitPackedPlan {
    int64_t min_key = 0;
    uint64_t span = 0;
    uint32_t entry_bits = 0;   // 1, 2, 4, 8, or 16
    uint32_t shift_log2 = 0;   // 0, 1, 2, 3, or 4
    uint64_t packed_vals = 0;
    int64_t val_base = 0;
    uint64_t val_scale = 1;
    int64_t default_val = 0;
};

struct PerfectHashPlan {
    int64_t min_key = 0;
    uint32_t lg_slots = 0;       // 2 (4 slots x 16-bit) or 3 (8 slots x 8-bit)
    uint32_t entry_bits = 0;     // 16 or 8
    uint32_t entry_shift = 0;    // 4 or 3
    uint64_t sentinel = 0;       // 0xFFFF or 0xFF
    uint64_t multiplier = 0;
    uint64_t key_table = 0;
    uint64_t val_table = 0;
    int64_t val_base = 0;
    uint64_t val_scale = 1;
    int64_t default_val = 0;
};

int64_t normalize_const(Type ty, int64_t v) noexcept;

PredicateAnalysis analyze_predicate_set(Type key_type, const std::vector<int64_t>& constants);

std::optional<BitPackedPlan> try_plan_bitpacked_lookup(
    Type key_type, Type val_type,
    const std::vector<std::pair<int64_t, int64_t>>& cases,
    int64_t default_val
);

std::optional<PerfectHashPlan> try_plan_perfect_hash_lookup(
    Type key_type, Type val_type,
    const std::vector<std::pair<int64_t, int64_t>>& cases,
    int64_t default_val,
    uint32_t max_trials = 256
);

// Emit straight-line MIR expression into `b` at current insertion point.
// Predicate emitters return Type::i32() (0 or 1).
Value* emit_predicate_expr(Builder& b, Value* x, const PredicateAnalysis& pa,
                           PredicateTopologyKind kind, bool negated = false);

// Lookup emitters return `val_type` (Type::i32() or Type::i64()).
Value* emit_bitpacked_lookup_expr(Builder& b, Value* x, Type val_type, const BitPackedPlan& plan);
Value* emit_perfect_hash_lookup_expr(Builder& b, Value* x, Type val_type, const PerfectHashPlan& plan);
Value* emit_linear_select_chain_expr(Builder& b, Value* x, Type val_type,
                                     const std::vector<std::pair<int64_t, int64_t>>& cases,
                                     int64_t default_val);

} // namespace brass::superopt
