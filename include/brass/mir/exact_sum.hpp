#pragma once

#include <brass/mir/function.hpp>
#include <cstddef>

namespace brass {

// EXACT SUMS: a loop that adds integers up in an f64 (what a JS sum is) adds
// them up in an i64 instead, for as long as the f64 sum could not round.
//
// Every integer of magnitude at most 2^53 is an f64, so while the running sum
// and what is added to it are integers and the sum stays inside that range,
// the f64 additions are exact, and the i64 additions give the same number.
// Range analysis bounds what one iteration adds by M; a block of K iterations
// with K * M <= 2^50, entered with a sum of magnitude at most 2^53 - 2^50,
// cannot leave the range. So
//
//   guard:  sum is such an integer (and not -0), and 16 iterations are left?
//             yes: run up to K iterations in the i64 copy of the loop, turn
//                  its sum back into an f64, and (when the trip count can
//                  pass K) come back to the guard
//             no:  the loop as it was, from the iteration reached
//
// The i64 copy may be reordered, which the f64 loop may not: the vectorizers
// take it from there. A loop whose values leave the range runs its rest in
// the original loop, and rounds as it always did.
//
// Taken: an innermost loop leaving only at its header by `i < limit`, i + 1
// each time round, where one or more f64 header parameters are only added to
// (on any path of the body), by converted integers, integral constants, and
// sums, products and choices of those that stay exact.
struct ExactSumOptions {
    size_t max_loop_instructions = 400;
};

bool exact_sum_pass(Function& fn, const ExactSumOptions& options = {});

} // namespace brass
