#pragma once

#include <brass/mir/function.hpp>
#include <cstddef>
#include <cstdint>

namespace brass {

// INTEGER SUMS IN NARROW LANES: a loop that adds integers up, with branches
// in its body, run eight (or on NEON four) elements at a time.
//
//  - The body's branches become masks: a value a branch chooses is a lane
//    select, and what a sum skips on one path adds 0 there.
//  - A 64-bit sum takes terms computed in 32-bit lanes wherever range
//    analysis shows the term fits them; 64-bit arithmetic on the way to such
//    a term is done modulo 2^32, which leaves its low half right.
//  - Where the terms are small enough for many of them to fit 32 bits
//    together, the sum itself runs in 32-bit lanes, in blocks no longer than
//    the proved bound allows, and is emptied into 64-bit lanes after each.
//    Otherwise each vector of terms is split into its even and odd lanes,
//    zero-extended (a signed term first moved up by 2^31, taken off at the
//    end), and added in 64-bit lanes.
//
// The loop as written stays behind it for the last few elements, and for a
// trip count under two vectors.
//
// Taken: an innermost loop leaving only at its header by `i < limit`, i + 1
// each time round, without stores, calls or guards, whose changing header
// parameters are i and integer sums, and whose loads are 32-bit elements at
// base[i] on every path.
struct SumVectorizeOptions {
    uint32_t lanes = 8;  // 32-bit lanes per vector: 8 (AVX2) or 4 (NEON)
    size_t max_loop_instructions = 200;
};

bool sum_vectorize_pass(Function& fn, const SumVectorizeOptions& options);

} // namespace brass
