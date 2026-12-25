#pragma once

#include <brass/mir/function.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <brass/mir/dominators.hpp>

namespace brass {

struct LoopVectorizeOptions {
    bool enable_f32x4 = true;
    bool enable_i32x4 = true;
    bool enable_f64x2 = true;
    bool enable_avx2 = false;
    // f32 memory computed on in f64, as JS does with a Float32Array: four f64
    // lanes, widened at the loads and narrowed at the stores. For targets that
    // convert f32x4 <-> f64x4 (AVX2, NEON). The same ones choose by lane, so
    // with it compares, selects and branches that only choose have lanes too.
    bool enable_f32_through_f64 = false;
    bool allow_fp_reassociation = false;
    bool enable_runtime_alias_checks = true;
    uint32_t vector_width = 4;
};

// Vectorize a single loop
bool vectorize_loop(
    Function& fn,
    LoopInfo& loop,
    const DominatorTree& dom,
    const LoopVectorizeOptions& options
);
bool vectorize_loop(
    Function& fn,
    LoopInfo& loop,
    const DominatorTree& dom
);

// Pass over all loops in a function
bool loop_vectorize_pass(
    Function& fn,
    const DominatorTree& dom,
    const LoopVectorizeOptions& options
);
bool loop_vectorize_pass(
    Function& fn,
    const DominatorTree& dom
);

} // namespace brass