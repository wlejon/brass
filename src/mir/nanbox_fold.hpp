#pragma once

#include <brass/mir/instruction.hpp>
#include <optional>

namespace brass::nanbox_fold {

// Deterministic algebraic folds for NaN-boxed representation predicates:
//   - `ne/eq(bitcast_i64_f64(sitofp_f64_i32(x)), 0x8000000000000000)` (-0.0)
//   - `ult(xor(or(payload, TAG1<<48), TAG2<<48), 1<<48)` when `payload` has
//     proven zero upper 16 bits.
// Returns `0` or `1` when `cur` folds to a constant boolean, else nullopt.
std::optional<int32_t> try_fold(const Instruction* cur) noexcept;

} // namespace brass::nanbox_fold
