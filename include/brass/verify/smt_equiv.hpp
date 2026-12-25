#pragma once

#include <brass/mir/module.hpp>
#include <brass/mir/function.hpp>
#include <brass/interpreter/value.hpp>
#include <brass/codegen/lir.hpp>
#include <brass/verify/bv_solver.hpp>
#include <cstdint>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

namespace brass::x64 {
using LIRBasicBlock = ::brass::codegen::LirBlock;
using LirBlock = ::brass::codegen::LirBlock;
} // namespace brass::x64

namespace brass::codegen {
using LIRBasicBlock = ::brass::codegen::LirBlock;
} // namespace brass::codegen

namespace brass::verify {

enum class EquivStatus : uint8_t {
    ProvenEquivalent,
    Counterexample,
    Unknown,
    Unsupported,

    // Convenience aliases
    Equivalent = ProvenEquivalent,
    CounterexampleFound = Counterexample,
    BudgetExceeded = Unknown,
    SkippedUnsupported = Unsupported
};

inline std::ostream& operator<<(std::ostream& os, EquivStatus s) {
    switch (s) {
        case EquivStatus::ProvenEquivalent: return os << "ProvenEquivalent";
        case EquivStatus::Counterexample:   return os << "Counterexample";
        case EquivStatus::Unknown:          return os << "Unknown";
        case EquivStatus::Unsupported:      return os << "Unsupported";
    }
    return os << "Unknown";
}

struct EquivOptions {
    uint32_t loop_unroll_bound = 4;
    uint32_t max_paths = 64;
    uint32_t max_sat_conflicts = 10000;
    // Term nodes a GPU symbolic execution may grow its BVContext to before it
    // gives up (the trace unsupported, so the proof unknown); 0: no limit.
    uint32_t max_term_nodes = 2'000'000;
    bool check_guards = true;
    bool check_memory = true;
    bool assume_calls_pure = false;
    // The pointers a function is given lie in the lower half of a 48-bit
    // address space, where both targets keep a program's memory: an array does
    // not run past the end of the address space and on from its start. What a
    // run-time overlap test of two arrays means rests on it.
    bool assume_user_pointers = false;
};

struct EquivResult {
    EquivStatus status = EquivStatus::ProvenEquivalent;
    std::vector<RuntimeValue> counterexample;
    std::string diagnostic;

    constexpr bool is_equivalent() const noexcept {
        return status == EquivStatus::ProvenEquivalent;
    }
    constexpr bool is_counterexample() const noexcept {
        return status == EquivStatus::Counterexample;
    }
};

struct LirEquivResult {
    EquivStatus status = EquivStatus::ProvenEquivalent;
    std::string diagnostic;

    constexpr bool is_equivalent() const noexcept {
        return status == EquivStatus::ProvenEquivalent;
    }
    constexpr bool is_counterexample() const noexcept {
        return status == EquivStatus::Counterexample;
    }
};

/// Verify semantic equivalence between two MIR functions (`before` and `after`).
/// Checks return value equivalence, guard failure soundness, division/modulo trap soundness,
/// and observable memory store equivalence across all symbolic bitvector inputs.
EquivResult verify_mir_equivalence(
    const Function& before,
    const Function& after,
    const EquivOptions& opts = {}
);

struct MirEquivVcRecord {
    std::string vc_name; // "mismatch" or "no_truncation"
    ProofCertificateKind cert_kind = ProofCertificateKind::None;
    bool independently_verified = false;
    uint64_t proof_steps_checked = 0;
    uint64_t proof_hints_checked = 0;
    Sha256Digest vc_smt2_sha256{};
    Sha256Digest cnf_sha256{};
    SatProof sat_proof; // populated when cert_kind == LratSatProof && retain_sat_proof
};

struct CertifiedMirEquivOptions {
    EquivOptions equiv_opts{};
    /// Build symbolic equivalence VCs in BVContext(/*raw_no_rewrite=*/true)
    /// (zero construction-time algebraic, interval, FP, or array folding).
    bool raw_no_rewrite = false;
    /// Require LRAT SAT proofs (skip Simplex/Farkas) for non-constant VCs.
    /// Defaults to true so certificates round-trip directly into offline
    /// zero-SAT-search verification via `verify_mir_equivalence_certificate`.
    bool prefer_lrat_only = true;
    /// Retain full canonicalized SatProof objects in `vcs` for offline
    /// zero-SAT-search verification via `verify_mir_equivalence_certificate`.
    bool retain_sat_proof = true;
};

struct CertifiedMirEquivResult {
    EquivResult equiv;
    ProofCertificateKind cert_kind = ProofCertificateKind::None;
    bool independently_verified = false;
    bool constructed_without_rewrites = false;
    bool used_theory_lowering = false;
    uint64_t proof_steps_checked = 0;
    uint64_t proof_hints_checked = 0;
    Sha256Digest query_smt2_sha256{};
    std::vector<MirEquivVcRecord> vcs;

    constexpr bool is_equivalent() const noexcept {
        return equiv.is_equivalent() && independently_verified;
    }
};

/// Verify semantic equivalence between two MIR functions (`before` and `after`)
/// with independently verified proof certificates (no uncertified fast-path
/// solver rewrites or uncertified loop-induction shortcuts).
CertifiedMirEquivResult verify_mir_equivalence_certified(
    const Function& before,
    const Function& after,
    const CertifiedMirEquivOptions& opts = {}
);

/// Independently verify a `CertifiedMirEquivResult` against `(before, after, opts)`
/// with ZERO SAT search: re-derives every VC, verifies SMT-LIB2 and bit-blasted
/// DIMACS CNF SHA-256 bindings, rejects forged `ConstantFalse` or non-empty
/// assumptions, and runs `verify_lrat_proof` on every LRAT certificate.
bool verify_mir_equivalence_certificate(
    const Function& before,
    const Function& after,
    const CertifiedMirEquivResult& cert,
    const CertifiedMirEquivOptions& opts = {},
    std::string* err_out = nullptr
);

struct CertifiedLirEquivResult {
    LirEquivResult equiv;
    ProofCertificateKind cert_kind = ProofCertificateKind::None;
    bool independently_verified = false;
    bool constructed_without_rewrites = false;
    bool used_theory_lowering = false;
    uint64_t proof_steps_checked = 0;
    uint64_t proof_hints_checked = 0;
    Sha256Digest query_smt2_sha256{};
    std::vector<MirEquivVcRecord> vcs;

    constexpr bool is_equivalent() const noexcept {
        return equiv.is_equivalent() && independently_verified;
    }
};

/// Prove equivalence of two single-loop MIR functions for unbounded trip counts via
/// relational k-induction over the loop header block parameters (induction variables & accumulators).
EquivResult verify_mir_loop_equivalence(
    const Function& before,
    const Function& after,
    const EquivOptions& opts = {}
);

/// Certified unbounded loop k-induction equivalence: discharges every inductive
/// invariant assumption and the base+step relational VC via `solve_nonzero_certified`
/// with no uncertified solver rewrites or heuristic fallbacks.
CertifiedMirEquivResult verify_mir_loop_equivalence_certified(
    const Function& before,
    const Function& after,
    const CertifiedMirEquivOptions& opts = {}
);

/// Independently verify a `CertifiedMirEquivResult` produced by
/// `verify_mir_loop_equivalence_certified` with ZERO SAT search.
bool verify_mir_loop_equivalence_certificate(
    const Function& before,
    const Function& after,
    const CertifiedMirEquivResult& cert,
    const CertifiedMirEquivOptions& opts = {},
    std::string* err_out = nullptr
);

/// Verify semantic equivalence across all matching functions in two MIR modules.
EquivResult verify_mir_module_equivalence(
    const Module& before,
    const Module& after,
    const EquivOptions& opts = {}
);

/// Export a self-contained SMT-LIB2 (`QF_BV`) equivalence query for two MIR functions.
std::string export_mir_equivalence_smt2(
    const Function& before,
    const Function& after,
    const EquivOptions& opts = {}
);

/// Verify semantic equivalence between two x64 LIR basic blocks (`before` and `after`),
/// modeling all 16 GPRs (including 32-bit zero-extension to 64 bits), 16 XMM registers,
/// spill slots, memory reads/writes, RFLAGS (ZF, SF, OF, CF), and branch targets.
LirEquivResult verify_x64_lir_block_equivalence(
    const codegen::LirBlock& before,
    const codegen::LirBlock& after,
    uint16_t live_out_gpr_mask = 0xFFFF,
    uint16_t live_out_xmm_mask = 0xFFFF,
    bool check_flags = true,
    uint32_t fallthrough_block_id = UINT32_MAX
);

/// Proof-carrying x64 LIR block equivalence with independently verified LRAT/Farkas certificate.
CertifiedLirEquivResult verify_x64_lir_block_equivalence_certified(
    const codegen::LirBlock& before,
    const codegen::LirBlock& after,
    uint16_t live_out_gpr_mask = 0xFFFF,
    uint16_t live_out_xmm_mask = 0xFFFF,
    bool check_flags = true,
    uint32_t fallthrough_block_id = UINT32_MAX,
    const CertifiedMirEquivOptions& opts = {}
);

/// Independently verify a `CertifiedLirEquivResult` for an x64 LIR block pair with ZERO SAT search.
bool verify_x64_lir_block_certificate(
    const codegen::LirBlock& before,
    const codegen::LirBlock& after,
    const CertifiedLirEquivResult& cert,
    uint16_t live_out_gpr_mask = 0xFFFF,
    uint16_t live_out_xmm_mask = 0xFFFF,
    bool check_flags = true,
    uint32_t fallthrough_block_id = UINT32_MAX,
    const CertifiedMirEquivOptions& opts = {},
    std::string* err_out = nullptr
);

/// Verify semantic equivalence across all basic blocks of two x64 LIR functions.
LirEquivResult verify_x64_lir_function_equivalence(
    const codegen::LirFunction& before,
    const codegen::LirFunction& after
);

/// Proof-carrying equivalence across all basic blocks of two x64 LIR functions.
CertifiedLirEquivResult verify_x64_lir_function_equivalence_certified(
    const codegen::LirFunction& before,
    const codegen::LirFunction& after,
    const CertifiedMirEquivOptions& opts = {}
);

/// Independently verify a `CertifiedLirEquivResult` across all blocks of two
/// x64 LIR functions with ZERO SAT search.
bool verify_x64_lir_function_certificate(
    const codegen::LirFunction& before,
    const codegen::LirFunction& after,
    const CertifiedLirEquivResult& cert,
    const CertifiedMirEquivOptions& opts = {},
    std::string* err_out = nullptr
);

/// Clone an x64 LIR function, run PeepholeOptimizer on the clone, and verify equivalence.
LirEquivResult verify_x64_peephole(
    const codegen::LirFunction& fn
);

/// Clone an x64 LIR function, run PeepholeOptimizer on the clone, and return a certified proof.
CertifiedLirEquivResult verify_x64_peephole_certified(
    const codegen::LirFunction& fn,
    const CertifiedMirEquivOptions& opts = {}
);

/// Independently verify a `CertifiedLirEquivResult` produced by
/// `verify_x64_peephole_certified` with ZERO SAT search.
bool verify_x64_peephole_certificate(
    const codegen::LirFunction& fn,
    const CertifiedLirEquivResult& cert,
    const CertifiedMirEquivOptions& opts = {},
    std::string* err_out = nullptr
);

/// Prove symbolic equivalence between a MIR function and its lowered x64 LIR
/// function (prior to register allocation), checking return value, traps, and
/// observable memory stores under calling convention `lir_fn.calling_conv`.
EquivResult verify_x64_isel_equivalence(
    const Function& mir_fn,
    const codegen::LirFunction& lir_fn,
    const EquivOptions& opts = {}
);

/// Proof-carrying MIR == x64 LIR equivalence via `solve_nonzero_certified`.
CertifiedMirEquivResult verify_x64_isel_equivalence_certified(
    const Function& mir_fn,
    const codegen::LirFunction& lir_fn,
    const CertifiedMirEquivOptions& opts = {}
);

/// Independently verify a `CertifiedMirEquivResult` for MIR == x64 LIR with ZERO SAT search.
bool verify_x64_isel_certificate(
    const Function& mir_fn,
    const codegen::LirFunction& lir_fn,
    const CertifiedMirEquivResult& cert,
    const CertifiedMirEquivOptions& opts = {},
    std::string* err_out = nullptr
);

/// Lower `mir_fn` through X64ISel (`Target::x64_linux()`, `avx`) and prove
/// MIR == x64 LIR equivalence symbolically.
EquivResult verify_x64_isel(
    const Function& mir_fn,
    bool avx = false,
    const EquivOptions& opts = {}
);

/// Lower `mir_fn` through X64ISel and return a proof-carrying certificate.
CertifiedMirEquivResult verify_x64_isel_certified(
    const Function& mir_fn,
    bool avx = false,
    const CertifiedMirEquivOptions& opts = {}
);

/// Prove symbolic equivalence between a MIR function and its lowered AArch64 LIR
/// function (prior to register allocation), checking return value, traps, and
/// observable memory stores under calling convention `lir_fn.calling_conv`.
EquivResult verify_arm64_isel_equivalence(
    const Function& mir_fn,
    const codegen::LirFunction& lir_fn,
    const EquivOptions& opts = {}
);

/// Proof-carrying MIR == AArch64 LIR equivalence via `solve_nonzero_certified`.
CertifiedMirEquivResult verify_arm64_isel_equivalence_certified(
    const Function& mir_fn,
    const codegen::LirFunction& lir_fn,
    const CertifiedMirEquivOptions& opts = {}
);

/// Independently verify a `CertifiedMirEquivResult` for MIR == AArch64 LIR with ZERO SAT search.
bool verify_arm64_isel_certificate(
    const Function& mir_fn,
    const codegen::LirFunction& lir_fn,
    const CertifiedMirEquivResult& cert,
    const CertifiedMirEquivOptions& opts = {},
    std::string* err_out = nullptr
);

/// Lower `mir_fn` through AArch64ISel (`Target::aarch64_macos()`, Apple AAPCS64)
/// and prove MIR == AArch64 LIR equivalence symbolically.
EquivResult verify_arm64_isel(
    const Function& mir_fn,
    const EquivOptions& opts = {}
);

/// Lower `mir_fn` through AArch64ISel and return a proof-carrying certificate.
CertifiedMirEquivResult verify_arm64_isel_certified(
    const Function& mir_fn,
    const CertifiedMirEquivOptions& opts = {}
);

/// Proof-carrying semantic equivalence between pre-regalloc and post-regalloc
/// x64 LIR functions (`pre_ra == post_ra`), verifying bit-exact return value,
/// trap conditions, and observable memory stores across spills, reloads,
/// interval splits, constant-slot pooling, and parallel copies.
CertifiedMirEquivResult verify_x64_regalloc_equivalence_certified(
    const Function& mir_fn,
    const codegen::LirFunction& pre_ra,
    const codegen::LirFunction& post_ra,
    const CertifiedMirEquivOptions& opts = {}
);

/// Independently verify a `CertifiedMirEquivResult` for `pre_ra == post_ra`
/// x64 register allocation with ZERO SAT search.
bool verify_x64_regalloc_certificate(
    const Function& mir_fn,
    const codegen::LirFunction& pre_ra,
    const codegen::LirFunction& post_ra,
    const CertifiedMirEquivResult& cert,
    const CertifiedMirEquivOptions& opts = {},
    std::string* err_out = nullptr
);

/// Proof-carrying semantic equivalence between pre-regalloc and post-regalloc
/// AArch64 LIR functions (`pre_ra == post_ra`), verifying bit-exact return value,
/// vector lanes, trap conditions, and observable memory stores.
CertifiedMirEquivResult verify_arm64_regalloc_equivalence_certified(
    const Function& mir_fn,
    const codegen::LirFunction& pre_ra,
    const codegen::LirFunction& post_ra,
    const CertifiedMirEquivOptions& opts = {}
);

/// Independently verify a `CertifiedMirEquivResult` for `pre_ra == post_ra`
/// AArch64 register allocation with ZERO SAT search.
bool verify_arm64_regalloc_certificate(
    const Function& mir_fn,
    const codegen::LirFunction& pre_ra,
    const codegen::LirFunction& post_ra,
    const CertifiedMirEquivResult& cert,
    const CertifiedMirEquivOptions& opts = {},
    std::string* err_out = nullptr
);

inline LirEquivResult verify_lir_equivalence(
    const codegen::LirBlock& before,
    const codegen::LirBlock& after,
    bool check_flags = true
) {
    return verify_x64_lir_block_equivalence(before, after, 0xFFFF, 0xFFFF, check_flags);
}

} // namespace brass::verify

namespace brass {
using verify::CertifiedLirEquivResult;
using verify::CertifiedMirEquivOptions;
using verify::CertifiedMirEquivResult;
using verify::EquivOptions;
using verify::EquivResult;
using verify::EquivStatus;
using verify::LirEquivResult;
using verify::MirEquivVcRecord;
using verify::export_mir_equivalence_smt2;
using verify::verify_lir_equivalence;
using verify::verify_mir_equivalence;
using verify::verify_mir_equivalence_certificate;
using verify::verify_mir_equivalence_certified;
using verify::verify_mir_loop_equivalence;
using verify::verify_mir_loop_equivalence_certificate;
using verify::verify_mir_loop_equivalence_certified;
using verify::verify_mir_module_equivalence;
using verify::verify_x64_lir_block_certificate;
using verify::verify_x64_lir_block_equivalence;
using verify::verify_x64_lir_block_equivalence_certified;
using verify::verify_x64_lir_function_certificate;
using verify::verify_x64_lir_function_equivalence;
using verify::verify_x64_lir_function_equivalence_certified;
using verify::verify_x64_peephole;
using verify::verify_x64_peephole_certificate;
using verify::verify_x64_peephole_certified;
using verify::verify_x64_isel_certificate;
using verify::verify_x64_isel_equivalence;
using verify::verify_x64_isel_equivalence_certified;
using verify::verify_x64_isel;
using verify::verify_x64_isel_certified;
using verify::verify_arm64_isel_certificate;
using verify::verify_arm64_isel_equivalence;
using verify::verify_arm64_isel_equivalence_certified;
using verify::verify_arm64_isel;
using verify::verify_arm64_isel_certified;
using verify::verify_x64_regalloc_equivalence_certified;
using verify::verify_x64_regalloc_certificate;
using verify::verify_arm64_regalloc_equivalence_certified;
using verify::verify_arm64_regalloc_certificate;
} // namespace brass

#include <brass/verify/gpu_equiv.hpp>
#include <brass/verify/gpu_kernel_prover.hpp>
