#pragma once

#include <brass/mir/function.hpp>
#include <brass/verify/smt_equiv.hpp>
#include <brass/vm/bytecode.hpp>
#include <string>

namespace brass::verify {

/// Proof-carrying translation validation between a Brass MIR function (`mir_fn`)
/// and a compiled `FastInterpreter` `BytecodeFunction` (`bc_fn`).
/// Symbolically executes both in the same `BVContext`, proving bit-exact return
/// value, trap soundness (including sound `sdiv`/`smod` `INT_MIN / -1` wrapping
/// refinement), and byte-granular observable memory store equivalence with
/// independently verified LRAT proof certificates.
CertifiedMirEquivResult verify_bytecode_equivalence_certified(
    const Function& mir_fn,
    const BytecodeFunction& bc_fn,
    const CertifiedMirEquivOptions& opts = {}
);

/// Independently verify a `CertifiedMirEquivResult` for `MIR == BytecodeFunction`
/// with ZERO SAT search.
bool verify_bytecode_certificate(
    const Function& mir_fn,
    const BytecodeFunction& bc_fn,
    const CertifiedMirEquivResult& cert,
    const CertifiedMirEquivOptions& opts = {},
    std::string* err_out = nullptr
);

/// Compile `mir_fn` via `BytecodeCompiler` and return a proof-carrying
/// certificate that the emitted `BytecodeFunction` matches `mir_fn`.
CertifiedMirEquivResult verify_bytecode_compile_certified(
    const Function& mir_fn,
    const CertifiedMirEquivOptions& opts = {}
);

} // namespace brass::verify

namespace brass {
using verify::verify_bytecode_certificate;
using verify::verify_bytecode_compile_certified;
using verify::verify_bytecode_equivalence_certified;
} // namespace brass
