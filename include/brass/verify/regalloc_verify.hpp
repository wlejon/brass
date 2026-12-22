#pragma once

#include <brass/codegen/lir.hpp>
#include <brass/gc/stack_map.hpp>
#include <brass/mir/function.hpp>
#include <brass/target/calling_conv.hpp>
#include <cstdint>
#include <string>
#include <vector>

namespace brass::verify {

struct RegallocVerifyOptions {
    /// Also run machine-code instruction clobber verification via the target emitter.
    bool verify_emitter_clobbers = true;
    /// Also round-trip emitted stack maps through V3 binary encode/decode.
    bool verify_stack_map_roundtrip = true;
};

struct RegallocVerifyReport {
    bool ok = true;
    uint64_t vregs_checked = 0;
    uint64_t spill_pairs_checked = 0;
    uint64_t gc_points_checked = 0;
    uint64_t stack_map_records_checked = 0;
    uint64_t stack_map_roots_checked = 0;
    uint64_t deopt_guards_checked = 0;
    std::vector<std::string> errors;

    void add_error(std::string msg) {
        ok = false;
        errors.push_back(std::move(msg));
    }

    std::string format_summary() const;
};

/// Independently verifies post-register-allocation invariants on `post_ra`
/// against pre-regalloc liveness computed from `pre_ra` (x64 or AArch64):
///   - Structural consistency between `pre_ra` and `post_ra` VReg tables.
///   - Full `verify_post_ra_lir` structural, callee-saved, clobber dataflow,
///     and GC-slot liveness checks.
///   - Independent pairwise spill-slot interference verification across BOTH
///     `vreg_table` spilled VRegs AND split VRegs whose spill-slot operands
///     appear in rewritten `post_ra` instructions (including 16B/32B spans and
///     copy-coalescing across Mov/Movsd/Movss/Movaps/Vmovaps/Vmovups/ParallelCopy).
///   - Duplicate/invalid `live_gcrefs` and GC-point root location verification.
///   - Optional machine-code emitter clobber verification.
RegallocVerifyReport verify_linear_scan_invariants(
    codegen::LirFunction& pre_ra,
    const codegen::LirFunction& post_ra,
    const CallingConvention& cc,
    const RegallocVerifyOptions& opts = {}
);

/// Independently verifies an emitted `FunctionStackMap` against `post_ra` LIR
/// (for x64 or AArch64):
///   - Exact emitter-matched record count (non-tail Call/CallIndirect including
///     `no_gc_point`, Safepoint, and `GuardExit && twin_exit`), valid return-IP
///     offsets <= `code_size`, exact `slot_area_lo`/`slot_area_hi`, and matching
///     `frame_size`.
///   - Zero conflicting/duplicate roots at the same `(kind, offset, reg)`.
///   - Exact bidirectional set equality (`expected == actual`) of every
///     `live_gcref` FrameSlot & CalleeSavedReg root (including exact
///     `offset_from_rbp` and `StackMapValueKind`) plus every 8-byte word of
///     `frame.tagged_locals` — rejecting BOTH missing roots AND extra bogus roots.
///   - Optional V3 binary encode/decode round-trip bit-exact equality check.
RegallocVerifyReport verify_emitted_stack_map(
    const codegen::LirFunction& post_ra,
    const FunctionStackMap& stack_map,
    const CallingConvention& cc,
    const codegen::FrameInfo* emitted_frame = nullptr,
    const RegallocVerifyOptions& opts = {}
);

/// Verifies deoptimization & OSR/resume-target contracts between `optimized`
/// MIR, its `tier0` MIR target, and (optionally) its post-RA `LirFunction`:
///   - Calls `runtime::deopt_targets_valid(optimized, &tier0, why)`.
///   - Checks every `guard` has non-null state-map operands with matching types
///     and GC root preservation (`GCRef` / `Tagged`), plus resume-target block
///     parameter count & type compatibility when exiting without an exit stub.
///   - When `post_ra != nullptr`, verifies bidirectional MIR guard <-> LIR
///     `GuardExit` coverage, mandatory `deopt_kinds` / `state_convs` consistency,
///     symmetric `exit_symbol` match, exact `DeoptValueKind` compatibility
///     (including F16/BF16 -> Int32), valid operand encodings, and valid
///     `post_ra->resume_entries` block references.
RegallocVerifyReport verify_deopt_and_osr_contracts(
    const Function& optimized,
    const Function& tier0,
    const codegen::LirFunction* post_ra = nullptr
);

} // namespace brass::verify
