#pragma once

#include <brass/verify/bv_solver.hpp>
#include <cstdint>
#include <vector>

namespace brass::verify {

struct PreprocessOutcome {
    enum Kind : uint8_t {
        Unresolved = 0, // Fall back to concrete search / bit-blasting
        Sat = 1,        // Solved directly with verified concrete model
        Unsat = 2,      // Proven unsatisfiable at word level
        Simplified = 3  // Reduced context/root available; caller can solve simplified form
    };

    Kind kind = Unresolved;
    std::vector<uint64_t> model;
};

// Word-level preprocessor before bit-blasting:
// 1. Forward/backward interval & known-bits propagation over top-level conjuncts
// 2. Overflow-guarded difference-logic (Bellman-Ford) feasibility / negative-cycle detection
// 3. Acyclic top-level equality substitution (`v == expr`) with model reconstruction
//
// `solve_fn` is called only on simplified contexts (if any substitutions succeed)
// to avoid unbounded recursion.
PreprocessOutcome preprocess_and_solve(
    const BVContext& ctx,
    BVNodeId bad_cond,
    uint32_t max_sat_conflicts,
    bool allow_substitution = true);

} // namespace brass::verify
