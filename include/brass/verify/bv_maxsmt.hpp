#pragma once

#include <brass/verify/bv_solver.hpp>
#include <cstdint>
#include <utility>
#include <vector>

namespace brass::verify {

struct SoftConstraint {
    BVNodeId cond = 0;       // desired condition (cond != 0)
    uint64_t weight = 1;     // penalty if violated (must be >= 1 to contribute)
    uint32_t tag = 0;        // caller-supplied identifier
};

struct MaxSmtResult {
    SolveOutcome::Status status = SolveOutcome::Unknown;
    bool optimal = false;
    std::vector<uint64_t> model;
    uint64_t total_cost = 0;
    std::vector<uint32_t> satisfied_tags;
    std::vector<uint32_t> violated_tags;
    std::vector<uint32_t> hard_unsat_core;
    uint32_t conflicts = 0;
};

// Core-guided stratified weighted MaxSMT (Fu-Malik with sequential AtMost1 ladder)
// built on CDCLSolver multi-assumption unsat cores.
MaxSmtResult solve_maxsmt(
    BVContext& ctx,
    const std::vector<std::pair<BVNodeId, uint32_t>>& hard_constraints,
    const std::vector<SoftConstraint>& soft_constraints,
    uint32_t max_conflicts = 10000,
    uint64_t timeout_ms = 0);

} // namespace brass::verify
