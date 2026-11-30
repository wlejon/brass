#pragma once

#include <brass/verify/bv_solver.hpp>
#include <cstdint>

namespace brass::verify {

struct EGraphOptions {
    uint32_t max_nodes = 4096;
    uint32_t max_iters = 12;
};

// Saturates algebraic/bitwise/array identities on `a` and `b` in an E-Graph.
// Returns true iff `a` and `b` become congruent in the same e-class.
bool egraph_prove_equiv(
    const BVContext& ctx,
    BVNodeId a,
    BVNodeId b,
    const EGraphOptions& opts = {}
);

// Saturates `root` and extracts a minimum-cost DAG back into `ctx`.
BVNodeId egraph_optimize(
    BVContext& ctx,
    BVNodeId root,
    const EGraphOptions& opts = {}
);

} // namespace brass::verify
