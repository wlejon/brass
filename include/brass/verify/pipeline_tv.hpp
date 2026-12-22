#pragma once

#include <brass/mir/module.hpp>
#include <brass/mir/pass_manager.hpp>
#include <brass/verify/smt_equiv.hpp>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace brass::verify {

/// Options controlling per-pass and ISel certified translation validation.
struct PipelineTvOptions {
    CertifiedMirEquivOptions cert_opts{};
    /// Independently re-verify every emitted certificate with ZERO SAT search.
    bool verify_certificates = true;
    /// Fall back to certified unbounded loop k-induction when bounded MIR TV truncates.
    bool try_loop_induction = true;
    /// When true, Unknown/Unsupported outcomes fail the report (for pure-BV/certified suites).
    /// When false, only Counterexample and invalid-certificate outcomes fail the report.
    bool strict_require_proven = false;
    /// Also verify x64 post-regalloc peephole optimization during `verify_module_isel_certified`.
    bool verify_x64_peephole = true;
    /// Also verify AArch64 post-regalloc peephole optimization during `verify_module_isel_certified`.
    bool verify_arm64_peephole = false;
    /// Also verify certified `Pre-RA LIR == Post-RA LIR` register allocation equivalence
    /// during `verify_module_isel_certified` for each enabled target.
    bool verify_regalloc = false;
    /// Also verify linear-scan invariants, independent backward CFG GC-root liveness,
    /// and emitted `FunctionStackMap` accuracy during `verify_module_isel_certified`.
    bool verify_stack_maps = false;

    PipelineTvOptions() {
        cert_opts.prefer_lrat_only = true;
        cert_opts.retain_sat_proof = true;
        cert_opts.equiv_opts.max_sat_conflicts = 25000;
    }
};

struct PassTvRecord {
    std::string pass_name;
    std::string function_name;
    EquivStatus status = EquivStatus::Unsupported;
    bool certified = false;
    bool certificate_rechecked = false;
    ProofCertificateKind cert_kind = ProofCertificateKind::None;
    uint64_t proof_steps_checked = 0;
    std::string diagnostic;
    std::vector<std::pair<std::string, uint64_t>> counterexample_args;
};

struct PipelineTvReport {
    bool ok = true;
    uint64_t passes_checked = 0;
    uint64_t functions_checked = 0;
    uint64_t proven_certified = 0;
    uint64_t proven_loop_certified = 0;
    uint64_t skipped_unchanged = 0;
    uint64_t counterexamples = 0;
    uint64_t certificate_failures = 0;
    uint64_t unknowns = 0;
    uint64_t unsupported = 0;
    uint64_t total_proof_steps_checked = 0;
    std::string first_failure_pass;
    std::string first_failure_function;
    std::string first_failure_diagnostic;
    std::vector<PassTvRecord> records;

    /// Concise, machine-actionable summary naming exact breaking pass/function/witness on failure.
    std::string format_summary() const;
};

/// Returns true when `BRASS_VERIFY_TV=1` (or `true`/`yes`) is set in the environment.
bool env_verify_tv_enabled();

/// Certified translation validation between two MIR modules (`before` and `after`)
/// under a named pass/stage (`pass_name`), skipping textually identical functions
/// and re-checking every emitted proof certificate with zero SAT search.
bool verify_mir_module_equivalence_certified(
    const Module& before,
    const Module& after,
    std::string_view pass_name,
    const PipelineTvOptions& opts,
    PipelineTvReport& report
);

/// Run `pipeline` on `mod` with per-pass certified translation validation:
/// snapshots the module before each step, verifies every changed function after
/// the step (stopping immediately on any counterexample or certificate failure),
/// and returns a full `PipelineTvReport`.
PipelineTvReport run_pipeline_with_certified_tv(
    Module& mod,
    const Pipeline& pipeline,
    const PipelineTvOptions& opts = {},
    const PassPipelineHooks& inner_hooks = {},
    const PipelineRunOptions& run_opts = {}
);

/// Certified backend ISel (x64 and/or AArch64) and optional x64 peephole
/// translation validation across all defined functions in `mod`, with zero-SAT-search
/// certificate re-verification on every emitted ISel proof.
PipelineTvReport verify_module_isel_certified(
    const Module& mod,
    bool check_x64 = true,
    bool check_arm64 = true,
    bool x64_avx = false,
    const PipelineTvOptions& opts = {}
);

} // namespace brass::verify
