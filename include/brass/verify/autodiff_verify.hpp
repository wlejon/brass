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
    Unknown,
    Skipped,
};

struct AdVerifyOptions {
    /// Finite domain box [input_lo, input_hi] for primal & tangent/cotangent inputs.
    double input_lo = -4.0;
    double input_hi = 4.0;
    /// Allow exact 0.0 and negative inputs in the NaN-safety domain.
    bool include_singular_zero = true;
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

/// Formally verifies synthesized JVP and/or VJP MIR functions against:
///   1. Adjoint duality: <J(x)v, u> == <v, J^T(x)u> (symbolic real algebra + SMT BV/FP solver),
///   2. NaN/domain safety: finite inputs (including singular 0.0) never produce NaN adjoints,
///   3. GPU shared-memory & barrier race freedom across barrier epochs.
/// Either `jvp_fn` or `vjp_fn` may be nullptr (the applicable checks will run).
AdVerificationCertificate verify_autodiff(
    const Function& primal,
    const Function* jvp_fn,
    const Function* vjp_fn,
    const AdConfig& cfg = {},
    const AdVerifyOptions& opts = {});

/// Standalone GPU shared-memory barrier-epoch race verifier for any MIR kernel.
AdCheckStatus verify_gpu_shared_race_freedom(
    const Function& fn,
    std::string* out_diagnostic = nullptr);

} // namespace brass::verify
