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

} // namespace brass::detail
