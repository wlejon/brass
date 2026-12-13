#pragma once

#include <brass/mir/alias_analysis.hpp>
#include <brass/mir/function.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <brass/mir/loop_parallel.hpp>

namespace brass::detail {

// Returns true if `next` is guaranteed equal to outer header parameter `param`
// at the outer latch (either directly `next == param`, or passed unchanged
// through nested sub-loop headers and single-predecessor pass-through blocks).
bool is_unchanged_outer_param(const LoopInfo& loop, const Value* param, Value* next);

// Structured 1D / 2D row-disjoint and runtime non-aliasing memory analysis
// used when static affine dependence analysis cannot rule out conflicts
// (e.g. 2D row-indexed buffers `c[i*n + j]`, stencil reads `src[(y±1)*w + x]`,
// `zext.i64(i32)` indices, or function-parameter pointers whose aliasing is
// checked in the preheader).
bool analyze_structured_parallel_memory(
    const Function& fn,
    const LoopInfo& loop,
    const AliasAnalysis& aa,
    ParallelLoopInfo& pli
);

} // namespace brass::detail
