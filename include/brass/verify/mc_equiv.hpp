#pragma once

#include <brass/codegen/lir.hpp>
#include <brass/mir/function.hpp>
#include <brass/target/target.hpp>
#include <brass/verify/smt_equiv.hpp>
#include <cstdint>
#include <string>
#include <vector>

namespace brass::verify {

/// Proof-carrying machine-code emission translation validation for x86-64:
/// decodes raw emitted x86-64 machine bytes (`code_bytes`, starting at offset 0
/// including prologue, body, constant pool, and epilogue) into `BVContext` and
/// proves bit-exact equivalence against `post_ra` LIR (return value, traps,
/// observable heap memory, stack pointer & return-address integrity, and full
/// callee-saved register restoration by the actual emitted prologue/epilogue).
CertifiedMirEquivResult verify_x64_mc_equivalence_certified(
    const Function& mir_fn,
    const codegen::LirFunction& post_ra,
    const std::vector<uint8_t>& code_bytes,
    const CertifiedMirEquivOptions& opts = {}
);

/// Independently verify a `CertifiedMirEquivResult` for `Post-RA x64 LIR ==
/// Decoded x86-64 Machine Bytes` with ZERO SAT search.
bool verify_x64_mc_certificate(
    const Function& mir_fn,
    const codegen::LirFunction& post_ra,
    const std::vector<uint8_t>& code_bytes,
    const CertifiedMirEquivResult& cert,
    const CertifiedMirEquivOptions& opts = {},
    std::string* err_out = nullptr
);

/// Emit `post_ra` through `compile_lir_to_x64(post_ra, target)` and return a
/// proof-carrying certificate that the emitted bytes match `post_ra`.
CertifiedMirEquivResult verify_x64_emit_certified(
    const Function& mir_fn,
    const codegen::LirFunction& post_ra,
    const Target& target = Target::x64_linux(),
    const CertifiedMirEquivOptions& opts = {}
);

/// Proof-carrying machine-code emission translation validation for AArch64:
/// decodes raw emitted 32-bit AArch64 machine words (`code_bytes`, starting at
/// offset 0 including prologue, body, literal pool, and epilogue) into
/// `BVContext` and proves bit-exact equivalence against `post_ra` LIR (return
/// value, traps, observable heap memory, SP/FP/LR integrity, and full
/// callee-saved register restoration by the actual emitted prologue/epilogue).
CertifiedMirEquivResult verify_arm64_mc_equivalence_certified(
    const Function& mir_fn,
    const codegen::LirFunction& post_ra,
    const std::vector<uint8_t>& code_bytes,
    const CertifiedMirEquivOptions& opts = {}
);

/// Independently verify a `CertifiedMirEquivResult` for `Post-RA AArch64 LIR ==
/// Decoded AArch64 Machine Bytes` with ZERO SAT search.
bool verify_arm64_mc_certificate(
    const Function& mir_fn,
    const codegen::LirFunction& post_ra,
    const std::vector<uint8_t>& code_bytes,
    const CertifiedMirEquivResult& cert,
    const CertifiedMirEquivOptions& opts = {},
    std::string* err_out = nullptr
);

/// Emit `post_ra` through `compile_lir_to_aarch64(post_ra, target)` and return
/// a proof-carrying certificate that the emitted bytes match `post_ra`.
CertifiedMirEquivResult verify_arm64_emit_certified(
    const Function& mir_fn,
    const codegen::LirFunction& post_ra,
    const Target& target = Target::aarch64_macos(),
    const CertifiedMirEquivOptions& opts = {}
);

} // namespace brass::verify

namespace brass {
using verify::verify_arm64_emit_certified;
using verify::verify_arm64_mc_certificate;
using verify::verify_arm64_mc_equivalence_certified;
using verify::verify_x64_emit_certified;
using verify::verify_x64_mc_certificate;
using verify::verify_x64_mc_equivalence_certified;
} // namespace brass
