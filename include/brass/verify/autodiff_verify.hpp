#pragma once

#include <brass/mir/autodiff.hpp>
#include <brass/verify/smt_equiv.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace brass::verify {

enum class AdCheckStatus : uint8_t {
    Proven,
    Counterexample,
    /// Applicable but not decided: outside what the checker models (see the method
    /// string for why), or past its budget.
    Unknown,
    /// Not applicable: the function the check needs was not given, or (race freedom)
    /// the function has no shared-memory operations.
    Skipped,
};

struct AdVerifyOptions {
    /// Finite domain box [input_lo, input_hi] for primal & tangent/cotangent inputs.
    double input_lo = -4.0;
    double input_hi = 4.0;
    /// Relative tolerance for IEEE-754 duality check |<Jv,u> - <v,J^Tu>| <= tol*(1+|lhs|+|rhs|).
    double duality_rel_tol = 1e-4;
    /// SMT solver conflict budget per query.
    uint32_t max_sat_conflicts = 20000;
    /// Loop unroll bound for symbolic execution.
    uint32_t loop_unroll_bound = 4;
    /// Export the duality SMT-LIB2 formula into `certificate.smt2_duality`.
    bool export_smt2 = false;
};

struct AdCounterexample {
    std::string property;
    std::vector<double> primal_inputs;
    std::vector<double> tangent_inputs;
    double cotangent_seed = 0.0;
    double observed_lhs = 0.0;
    double observed_rhs = 0.0;
    std::string detail;
};

struct AdVerificationCertificate {
    AdCheckStatus duality = AdCheckStatus::Skipped;
    AdCheckStatus nan_safe = AdCheckStatus::Skipped;
    AdCheckStatus race_free = AdCheckStatus::Skipped;

    std::string duality_method;
    std::string nan_method;
    std::string race_detail;
    std::string smt2_duality;
    std::vector<AdCounterexample> counterexamples;
    uint32_t queries_proven = 0;
    bool smt_certified = false;
    ProofCertificateKind smt_cert_kind = ProofCertificateKind::None;
    uint64_t proof_steps_checked = 0;

    /// Every applicable check was proven, and at least one was.
    bool all_proven() const noexcept {
        auto ok = [](AdCheckStatus s) { return s == AdCheckStatus::Proven || s == AdCheckStatus::Skipped; };
        return ok(duality) && ok(nan_safe) && ok(race_free) && queries_proven > 0;
    }
    bool has_counterexample() const noexcept {
        return duality == AdCheckStatus::Counterexample ||
               nan_safe == AdCheckStatus::Counterexample ||
               race_free == AdCheckStatus::Counterexample;
    }
};

/// Checks synthesized JVP and/or VJP MIR functions for:
///   1. Adjoint duality: <J(x)v, u> == <v, J^T(x)u> (symbolic real algebra, then the SMT
///      BV/FP solver within `duality_rel_tol`). This shows the JVP and the VJP are
///      transposes of each other; it does not compare either with the primal, so an
///      error both share passes. Needs both functions.
///   2. NaN/domain safety: inputs in [input_lo, input_hi] never give a NaN or infinite
///      gradient (concrete probes, then a precision-aware interval bound, then SMT).
///   3. GPU shared-memory race freedom (see verify_gpu_shared_race_freedom).
/// Duality and NaN safety model functions returning one floating-point scalar, without
/// loops longer than `loop_unroll_bound`; anything else leaves them Unknown.
/// Either `jvp_fn` or `vjp_fn` may be nullptr (the applicable checks will run).
AdVerificationCertificate verify_autodiff(
    const Function& primal,
    const Function* jvp_fn,
    const Function* vjp_fn,
    const AdConfig& cfg = {},
    const AdVerifyOptions& opts = {});

/// Shared-memory race check for any MIR kernel, epoch by epoch between workgroup
/// barriers. Proven when, in every epoch, each shared buffer is read-only,
/// atomic-only, or reached through one index injective in tid.x (assuming a
/// one-dimensional workgroup); Counterexample when atomics and plain accesses mix;
/// Unknown for any other store; Skipped when there are no shared-memory operations.
AdCheckStatus verify_gpu_shared_race_freedom(
    const Function& fn,
    std::string* out_diagnostic = nullptr);

} // namespace brass::verify
