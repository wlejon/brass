#pragma once

#include <brass/verify/bv_solver.hpp>

namespace brass::verify {

/// Attempts fast, sound algebraic, disjunctive Ring/E-Graph, constant-divisor LIA
/// (via Dual-Simplex), and separable monotonic-sum dominance refutations before
/// falling back to bit-blasted CDCL. Never claims Unsat without proof, and
/// verifies every candidate Sat witness via `ctx.eval_concrete`.
SolveOutcome try_algebraic_refute(const BVContext& ctx, BVNodeId bad_cond);

} // namespace brass::verify
