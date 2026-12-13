#pragma once

#include <brass/mir/function.hpp>

namespace brass::detail {

// Versions counted loops (1D or 2D nested) whose loop-carried i32 sum
// accumulator carries an `sadd_overflow.i32` guard with a provably bounded
// non-negative addend (constant, boolean/masked integer, or counted inner loop
// IV with optional early breaks). When the preheader proves that
//   init + trips * max_delta <= INT32_MAX
// without 64-bit overflow, execution enters a guard-free fast copy; otherwise
// it runs the original guarded loop so real int32 overflows still deopt
// with exact semantics.
bool version_bounded_sum_overflow_loops(Function& fn);

// Matches `eq.i64(ashr.i64(shl.i64(x, k), k), x)` (either operand order,
// 1 <= k <= 62), e.g. inline tagged integer range checks like Int47 (k = 16).
// Returns `x` and sets `bound_out = (1LL << (63 - k)) - 1` so `|x| <= bound_out`
// implies the check passes.
Value* match_signed_shift_fits_i64(const Instruction* cmp, int64_t& bound_out);

} // namespace brass::detail
