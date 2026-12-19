#pragma once

#include <brass/codegen/lir.hpp>
#include <brass/target/calling_conv.hpp>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace brass::codegen {

struct LirVerifyResult {
    bool ok = true;
    std::vector<std::string> errors;

    void add_error(std::string msg) {
        ok = false;
        errors.push_back(std::move(msg));
    }

    std::string format_errors() const;
};

// True when BRASS_VERIFY_LIR is set to a non-zero value in the environment.
bool lir_verification_enabled() noexcept;

// Independently verifies a post-register-allocation LirFunction (after RA,
// post-RA scheduling, block layout, and peepholes):
//   - No VReg operands remain; all PRegs, SpillSlots, and branch Labels are valid.
//   - Spill-slot class and GC-ref exclusivity: no GC-ref slot is accessed as an
//     XMM/FPR/vector operand or overlapped by a wide slot, and no constant slot
//     is written or marked as a GC root.
//   - Callee-saved GPRs/XMMs written or clobbered are recorded in frame save masks.
//   - Physical registers and spill slots are not read while clobbered/unwritten.
//   - Every GC point's live_gcrefs names valid rooted locations, and every
//     GC-ref spill slot live across a GC point is covered by live_gcrefs.
LirVerifyResult verify_post_ra_lir(const LirFunction& fn, const CallingConvention& cc);

// Decodes the raw AArch64 machine words emitted for a single post-RA LirInst
// and verifies that every written GPR (outside emitter scratches X16/X17, FP,
// LR, SP/XZR) and FPR (outside emitter scratches V30/V31) is declared in the
// instruction's defs, clobber masks, or ABI call clobbers.
void verify_aarch64_emitted_inst_clobbers(
    const LirInst& inst,
    const uint8_t* bytes,
    size_t len,
    const CallingConvention& cc,
    uint32_t reserved_gprs,
    std::string_view context,
    LirVerifyResult& out
);

// Decodes the raw x86-64 machine bytes emitted for a single post-RA LirInst
// and verifies that every written GPR (outside RSP/RBP) and XMM/YMM register
// is declared in the instruction's defs, clobber masks, or ABI call clobbers.
void verify_x64_emitted_inst_clobbers(
    const LirInst& inst,
    const uint8_t* bytes,
    size_t len,
    const CallingConvention& cc,
    uint32_t reserved_gprs,
    std::string_view context,
    LirVerifyResult& out
);

// Runs the AArch64 emitter with per-instruction machine-code clobber checking.
LirVerifyResult verify_aarch64_emitter_clobbers(const LirFunction& fn, const Target& target);

// Runs the x86-64 emitter with per-instruction machine-code clobber checking.
LirVerifyResult verify_x64_emitter_clobbers(const LirFunction& fn, const Target& target);

} // namespace brass::codegen
