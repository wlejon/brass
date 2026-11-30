#pragma once

#include <brass/verify/bv_solver.hpp>
#include <cstdint>
#include <vector>

namespace brass::verify {

// Returns true if the cone of `root` contains ArrayVar, Select, Store, or UF nodes.
bool cone_has_arrays_or_uf(const BVContext& ctx, BVNodeId root);

// Lowers Arrays (McCarthy read-over-write) and Uninterpreted Functions (EUF via
// congruence closure + Ackermann reduction) into a pure bitvector `out_ctx`.
// Returns false if unsupported array-valued constructs (e.g. array equality or
// axiom budget overflow) prevent sound complete elimination.
bool eliminate_arrays_and_uf(
    const BVContext& in_ctx,
    BVNodeId in_root,
    BVContext& out_ctx,
    BVNodeId& out_root,
    std::vector<uint32_t>& orig_to_out_var,
    uint32_t max_ackermann_pairs = 2048
);

} // namespace brass::verify
