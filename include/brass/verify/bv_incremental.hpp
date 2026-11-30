#pragma once

#include <brass/verify/bv_solver.hpp>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace brass::verify {

struct IncrementalSolveResult {
    SolveOutcome::Status status = SolveOutcome::Unknown;
    bool optimal = false;
    std::vector<uint64_t> model;
    std::vector<uint32_t> unsat_core_tags;
    uint32_t conflicts = 0;
};

class BVIncrementalSolver {
public:
    explicit BVIncrementalSolver(BVContext& ctx);
    ~BVIncrementalSolver();

    BVIncrementalSolver(const BVIncrementalSolver&) = delete;
    BVIncrementalSolver& operator=(const BVIncrementalSolver&) = delete;
    BVIncrementalSolver(BVIncrementalSolver&&) noexcept;
    BVIncrementalSolver& operator=(BVIncrementalSolver&&) noexcept;

    // Permanently assert `cond != 0` (if inside a push() scope, scoped until matching pop()).
    bool assert_true(BVNodeId cond);

    // Register a tracked assertion `cond != 0` associated with `tag`.
    // Only enforced when `tag` is passed to solve_tracked().
    void add_tracked_assertion(BVNodeId cond, uint32_t tag);

    // Solve permanent (+ scoped) assertions together with optional ephemeral `assumptions` (each != 0).
    IncrementalSolveResult solve(
        const std::vector<BVNodeId>& assumptions = {},
        uint32_t max_conflicts = 10000,
        uint64_t timeout_ms = 0);

    // Solve permanent (+ scoped) assertions together with tracked `active_tags`.
    // On Unsat, `unsat_core_tags` contains the conflicting subset of `active_tags`.
    IncrementalSolveResult solve_tracked(
        const std::vector<uint32_t>& active_tags,
        uint32_t max_conflicts = 10000,
        uint64_t timeout_ms = 0);

    // Permanently block the given variable assignment (for enumerating distinct solutions).
    bool block_model(const std::vector<uint32_t>& var_indices, const std::vector<uint64_t>& model);

    void push();
    void pop();

    // Find a satisfying model that minimizes or maximizes `objective` (as signed or unsigned).
    IncrementalSolveResult optimize(
        BVNodeId objective,
        bool minimize,
        bool is_signed,
        uint32_t max_conflicts = 10000,
        uint64_t timeout_ms = 0,
        int64_t* out_opt_val = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace brass::verify
