#include <brass/codegen/lir_verifier.hpp>
#include <brass/codegen/emit_context.hpp>
#include <brass/target/aarch64/aarch64_emit.hpp>
#include <brass/target/aarch64/aarch64_registers.hpp>
#include <brass/target/x64/x64_registers.hpp>

#include <cstdint>
#include <cstring>
#include <string>

namespace brass::codegen {

namespace {

struct WrittenRegs {
    uint32_t gprs = 0;
    uint32_t xmms = 0;
};

// Decodes one 32-bit AArch64 machine word and records every GPR (0..30) and
// FPR/SIMD register (0..31) written by the instruction. SP/XZR (31) is omitted.
void decode_aarch64_word(uint32_t w, WrittenRegs& out) noexcept {
    auto mark_gpr = [&](uint32_t r) noexcept {
        if (r < 31) out.gprs |= (uint32_t{1} << r);
    };
    auto mark_fpr = [&](uint32_t r) noexcept {
        if (r < 32) out.xmms |= (uint32_t{1} << r);
    };

    const uint32_t op0 = (w >> 25) & 0xFu;
    const uint32_t rd = w & 31u;

    // 1. Data processing - Immediate (op0 = 100x)
    if ((op0 & 0xEu) == 0x8u) {
        const uint32_t op1 = (w >> 23) & 0x7u;
        // PC-rel addressing (ADR/ADRP): op1 = 00x
        if ((op1 & 0x6u) == 0x0u) {
            mark_gpr(rd);
            return;
        }
        // Add/Sub immediate (op1 = 01x): Rd=31 is SP (S=0) or XZR (S=1), ignored either way.
        if ((op1 & 0x6u) == 0x2u) {
            mark_gpr(rd);
            return;
        }
        // Logical immediate (op1 = 100), Move wide (101), Bitfield (110), Extract (111).
        mark_gpr(rd);
        return;
    }

    // 2. Branches, Exception Generating, System (op0 = 101x)
    if ((op0 & 0xEu) == 0xAu) {
        // BL: bits [31:26] = 100101
        if ((w >> 26) == 0x25u) {
            mark_gpr(30);
            return;
        }
        // BLR: 11010110 00111111 000000 Rn 00000
        if ((w & 0xFFFFFC1Fu) == 0xD63F0000u) {
            mark_gpr(30);
            return;
        }
        // MRS: 11010101 0011xxxx ... Rt
        if ((w & 0xFFF00000u) == 0xD5300000u) {
            mark_gpr(rd);
            return;
        }
        return;
    }

    // 3. Loads and Stores (op0 = x1x0)
    if ((op0 & 0x5u) == 0x4u) {
        const uint32_t v = (w >> 26) & 1u;

        // Load/Store Exclusive & Ordered (LDAR/STLR/LDAXR/STLXR): bits [29:24] = 001000
        if ((w & 0x3F000000u) == 0x08000000u) {
            const uint32_t l = (w >> 22) & 1u;
            const uint32_t o2 = (w >> 23) & 1u;
            if (l == 1u) {
                mark_gpr(rd); // LDAR / LDAXR / LDXR
            } else if (o2 == 0u) {
                mark_gpr((w >> 16) & 31u); // STLXR / STXR writes status Rs
            }
            return;
        }

        // Load Register (literal): bits [29:27]=011, [25:24]=00
        if ((w & 0x3B000000u) == 0x18000000u) {
            if (v) mark_fpr(rd);
            else mark_gpr(rd);
            return;
        }

        // Load/Store Pair: bits [29:27]=101, [25]=0
        if ((w & 0x3A000000u) == 0x28000000u) {
            const uint32_t l = (w >> 22) & 1u;
            const uint32_t mode = (w >> 23) & 3u;
            if (l == 1u) {
                const uint32_t rt2 = (w >> 10) & 31u;
                if (v) {
                    mark_fpr(rd);
                    mark_fpr(rt2);
                } else {
                    mark_gpr(rd);
                    mark_gpr(rt2);
                }
            }
            if (mode == 1u || mode == 3u) {
                mark_gpr((w >> 5) & 31u); // post/pre-index writeback to Rn
            }
            return;
        }

        // Load/Store Register (unsigned imm, unscaled, reg offset, pre/post-index):
        // bits [29:27]=111, [25]=0
        if ((w & 0x3A000000u) == 0x38000000u) {
            const uint32_t size = (w >> 30) & 3u;
            const uint32_t opc = (w >> 22) & 3u;
            const bool is_load = v ? ((opc & 1u) == 1u) : (opc != 0u && !(size == 3u && opc == 2u));
            if (is_load) {
                if (v) mark_fpr(rd);
                else mark_gpr(rd);
            }
            // Pre-index (bit 24=0, bit 21=0, bits [11:10]=11) or post-index ([11:10]=01).
            if (((w >> 24) & 1u) == 0u && ((w >> 21) & 1u) == 0u) {
                const uint32_t idx_bits = (w >> 10) & 3u;
                if (idx_bits == 1u || idx_bits == 3u) {
                    mark_gpr((w >> 5) & 31u);
                }
            }
            return;
        }

        // Advanced SIMD load/store single/multiple structures: bits [29:24] = 001100 / 001101
        if ((w & 0x3E000000u) == 0x0C000000u) {
            const uint32_t l = (w >> 22) & 1u;
            if (l == 1u) mark_fpr(rd);
            if (((w >> 23) & 1u) == 1u) mark_gpr((w >> 5) & 31u);
            return;
        }
        return;
    }

    // 4. Data processing - Register (op0 = x101)
    if ((op0 & 0x7u) == 0x5u) {
        // Conditional compare (CCMP/CCMN): bits [28:21] = 11010010 (0xD2), bit 10 = 0
        if ((w & 0x1FE00400u) == 0x1A400000u) {
            return; // writes NZCV flags only
        }
        mark_gpr(rd);
        return;
    }

    // 5. Data processing - Scalar FP and Advanced SIMD (op0 = x111)
    if ((op0 & 0x7u) == 0x7u) {
        // Scalar FP compare / conditional compare: writes flags only.
        if ((w & 0x5F203C00u) == 0x1E202000u || (w & 0x5F200C00u) == 0x1E200400u) {
            return;
        }
        // Scalar FP <-> integer conversion / FMOV GPR<->FPR:
        // bits [30]=0, [28:24]=11110, [21]=1, [15:10]=000000
        if ((w & 0x5F20FC00u) == 0x1E200000u) {
            const uint32_t rmode = (w >> 19) & 3u;
            const uint32_t opcode = (w >> 16) & 7u;
            // FP -> GPR: FCVT*S/U (opcode 0,1) or FMOV GPR, FPR (opcode 6, rmode 0/1)
            const bool to_gpr = (opcode == 0u || opcode == 1u) ||
                                (opcode == 6u && (rmode == 0u || rmode == 1u));
            if (to_gpr) mark_gpr(rd);
            else mark_fpr(rd);
            return;
        }
        // SIMD UMOV / SMOV (element -> GPR): bits [29:21]=001110000, [15:10]=001111 or 001011
        if ((w & 0x3FE0FC00u) == 0x0E003C00u || (w & 0x3FE0FC00u) == 0x0E002C00u) {
            mark_gpr(rd);
            return;
        }
        mark_fpr(rd);
        return;
    }
}

bool skip_clobber_check_opcode(LirOpcode op) noexcept {
    switch (op) {
        case LirOpcode::Nop:
        case LirOpcode::KeepAlive:
        case LirOpcode::Trap:
        case LirOpcode::Ret:
        case LirOpcode::Jmp:
        case LirOpcode::Jcc:
        case LirOpcode::GuardExit:
        case LirOpcode::ParallelCopy:
        case LirOpcode::Safepoint:
        case LirOpcode::WriteBarrier:
            return true;
        default:
            return false;
    }
}

// Compute the allowed GPR/XMM write mask declared by `inst` (plus ABI call
// clobbers if `inst.is_call()`).
WrittenRegs declared_writes(const LirInst& inst, const CallingConvention& cc) noexcept {
    WrittenRegs allow;
    allow.gprs = inst.clobbered_gprs;
    allow.xmms = inst.clobbered_xmms;
    if (inst.is_call()) {
        allow.gprs |= cc.caller_saved_gpr_mask();
        allow.xmms |= cc.caller_saved_xmm_mask();
    }
    for (const LirOperand& d : inst.defs) {
        if (d.is_preg() && d.preg_val.code < 32) {
            if (d.preg_val.is_gpr()) allow.gprs |= (uint32_t{1} << d.preg_val.code);
            else if (d.preg_val.is_xmm()) allow.xmms |= (uint32_t{1} << d.preg_val.code);
        }
    }
    return allow;
}

// Minimal, self-contained x86-64 decoder for the machine bytes emitted by X64Encoder.
// Extracts GPR (0..15) and XMM/YMM (0..15) registers written by each instruction.
// Returns false only if the stream ends truncated or hits an unrecognized opcode.
bool decode_x64_stream(const uint8_t* bytes, size_t len, WrittenRegs& out) noexcept {
    auto mark_gpr = [&](uint8_t r) noexcept {
        if (r < 16) out.gprs |= (uint32_t{1} << r);
    };
    auto mark_xmm = [&](uint8_t r) noexcept {
        if (r < 16) out.xmms |= (uint32_t{1} << r);
    };

    size_t pos = 0;
    while (pos < len) {
        bool has_66 = false;
        bool has_f3 = false;
        // Legacy prefixes (66, F2, F3, F0 LOCK, 2E/3E/64/65/67)
        while (pos < len) {
            const uint8_t b = bytes[pos];
            if (b == 0x66) { has_66 = true; ++pos; }
            else if (b == 0xF3) { has_f3 = true; ++pos; }
            else if (b == 0xF2 || b == 0xF0 || b == 0x2E || b == 0x3E || b == 0x64 || b == 0x65 || b == 0x67) { ++pos; }
            else break;
        }
        if (pos >= len) return false;

        bool is_vex = false;
        uint8_t vex_map = 0;
        uint8_t vex_pp = 0;
        uint8_t rex_w = 0, rex_r = 0, rex_b = 0;

        const uint8_t p = bytes[pos];
        if (p == 0xC5) {
            if (pos + 2 >= len) return false;
            is_vex = true;
            const uint8_t v1 = bytes[pos + 1];
            rex_r = (~(v1 >> 7)) & 1u;
            vex_map = 1;
            vex_pp = v1 & 3u;
            pos += 2;
        } else if (p == 0xC4) {
            if (pos + 3 >= len) return false;
            is_vex = true;
            const uint8_t v1 = bytes[pos + 1];
            const uint8_t v2 = bytes[pos + 2];
            rex_r = (~(v1 >> 7)) & 1u;
            rex_b = (~(v1 >> 5)) & 1u;
            vex_map = v1 & 0x1Fu;
            rex_w = (v2 >> 7) & 1u;
            vex_pp = v2 & 3u;
            pos += 3;
        } else if ((p & 0xF0u) == 0x40u) {
            rex_w = (p >> 3) & 1u;
            rex_r = (p >> 2) & 1u;
            rex_b = p & 1u;
            ++pos;
        }
        if (pos >= len) return false;

        // Helper to consume ModRM (+ SIB + disp) and return reg/rm fields.
        auto consume_modrm = [&](uint8_t& reg_out, uint8_t& rm_out, bool& rm_is_reg) -> bool {
            if (pos >= len) return false;
            const uint8_t modrm = bytes[pos++];
            const uint8_t mod = (modrm >> 6) & 3u;
            const uint8_t reg = static_cast<uint8_t>(((modrm >> 3) & 7u) | (rex_r << 3));
            const uint8_t rm_low = modrm & 7u;
            reg_out = reg;
            rm_out = static_cast<uint8_t>(rm_low | (rex_b << 3));
            rm_is_reg = (mod == 3u);
            if (mod == 3u) return true;
            if (rm_low == 4u) {
                if (pos >= len) return false;
                const uint8_t sib = bytes[pos++];
                const uint8_t base = sib & 7u;
                if (mod == 0u && base == 5u) {
                    if (pos + 4 > len) return false;
                    pos += 4;
                }
            } else if (mod == 0u && rm_low == 5u) {
                if (pos + 4 > len) return false;
                pos += 4;
            }
            if (mod == 1u) {
                if (pos + 1 > len) return false;
                pos += 1;
            } else if (mod == 2u) {
                if (pos + 4 > len) return false;
                pos += 4;
            }
            return true;
        };

        if (is_vex) {
            const uint8_t op = bytes[pos++];
            if (vex_map == 1 && op == 0x77) {
                // VZEROUPPER: preserves low 128 bits of all XMMs (does not clobber scalar/128-bit values).
                continue;
            }
            uint8_t reg = 0, rm = 0;
            bool rm_is_reg = false;
            if (!consume_modrm(reg, rm, rm_is_reg)) return false;
            // Store forms: VMOVAPS/VMOVUPS/VMOVSD/VMOVSS/VMOVD/VMOVQ to r/m
            const bool is_store = (vex_map == 1 && (op == 0x11 || op == 0x29 || op == 0x7E || op == 0xD6)) ||
                                  (vex_map == 3 && (op == 0x17 || op == 0x19));
            const bool is_cmp_only = (vex_map == 1 && (op == 0x2E || op == 0x2F)); // VUCOMISD/SS
            const bool dst_is_gpr = (vex_map == 1 && (op == 0x2C || op == 0x2D || op == 0x50 || op == 0xD7)) ||
                                    (vex_map == 1 && op == 0x7E && vex_pp == 1) || // VMOVD/Q r/m, xmm
                                    (vex_map == 3 && (op == 0x14 || op == 0x16));  // VPEXTRB/D/Q
            const bool has_imm8 = (vex_map == 1 && (op == 0x70 || op == 0x71 || op == 0x72 || op == 0x73 ||
                                                    op == 0xC2 || op == 0xC6)) ||
                                  (vex_map == 3);
            if (has_imm8) {
                if (pos + 1 > len) return false;
                pos += 1;
            }
            if (is_cmp_only) continue;
            if (is_store) {
                if (rm_is_reg) {
                    if (dst_is_gpr) mark_gpr(rm);
                    else mark_xmm(rm);
                }
            } else if (dst_is_gpr) {
                mark_gpr(reg);
            } else {
                mark_xmm(reg);
            }
            continue;
        }

        const uint8_t op = bytes[pos++];
        // 2-byte escape 0x0F
        if (op == 0x0F) {
            if (pos >= len) return false;
            const uint8_t op2 = bytes[pos++];
            // 3-byte escapes 0F 38 / 0F 3A
            if (op2 == 0x38 || op2 == 0x3A) {
                if (pos >= len) return false;
                const uint8_t op3 = bytes[pos++];
                uint8_t reg = 0, rm = 0;
                bool rm_is_reg = false;
                if (!consume_modrm(reg, rm, rm_is_reg)) return false;
                if (op2 == 0x3A) {
                    if (pos + 1 > len) return false;
                    pos += 1;
                }
                const bool to_gpr = (op2 == 0x3A && (op3 == 0x14 || op3 == 0x16)) ||
                                    (op2 == 0x38 && (op3 == 0xF0 || op3 == 0xF1));
                if (to_gpr) {
                    if (op2 == 0x3A) { if (rm_is_reg) mark_gpr(rm); }
                    else mark_gpr(reg);
                } else {
                    mark_xmm(reg);
                }
                continue;
            }
            // Jcc rel32 (0F 80..8F)
            if (op2 >= 0x80 && op2 <= 0x8F) {
                if (pos + 4 > len) return false;
                pos += 4;
                continue;
            }
            // UD2 (0F 0B), MFENCE/LFENCE/SFENCE (0F AE /5../7)
            if (op2 == 0x0B) continue;
            if (op2 == 0xAE) {
                uint8_t reg = 0, rm = 0;
                bool rm_is_reg = false;
                if (!consume_modrm(reg, rm, rm_is_reg)) return false;
                continue;
            }
            // NOP r/m (0F 1F)
            if (op2 == 0x1F) {
                uint8_t reg = 0, rm = 0;
                bool rm_is_reg = false;
                if (!consume_modrm(reg, rm, rm_is_reg)) return false;
                continue;
            }
            // SETcc r/m8 (0F 90..9F)
            if (op2 >= 0x90 && op2 <= 0x9F) {
                uint8_t reg = 0, rm = 0;
                bool rm_is_reg = false;
                if (!consume_modrm(reg, rm, rm_is_reg)) return false;
                if (rm_is_reg) mark_gpr(rm);
                continue;
            }
            // CMOVcc (0F 40..4F), IMUL (0F AF), MOVZX/MOVSX (0F B6/B7/BE/BF),
            // BSF/BSR/TZCNT/LZCNT/POPCNT (0F BC/BD/B8)
            if ((op2 >= 0x40 && op2 <= 0x4F) || op2 == 0xAF || op2 == 0xB6 || op2 == 0xB7 ||
                op2 == 0xB8 || op2 == 0xBC || op2 == 0xBD || op2 == 0xBE || op2 == 0xBF) {
                uint8_t reg = 0, rm = 0;
                bool rm_is_reg = false;
                if (!consume_modrm(reg, rm, rm_is_reg)) return false;
                mark_gpr(reg);
                continue;
            }
            // CMPXCHG (0F B0/B1): writes RAX (always) and r/m
            if (op2 == 0xB0 || op2 == 0xB1) {
                uint8_t reg = 0, rm = 0;
                bool rm_is_reg = false;
                if (!consume_modrm(reg, rm, rm_is_reg)) return false;
                mark_gpr(0); // RAX
                if (rm_is_reg) mark_gpr(rm);
                continue;
            }
            // XADD (0F C0/C1): writes both reg and r/m
            if (op2 == 0xC0 || op2 == 0xC1) {
                uint8_t reg = 0, rm = 0;
                bool rm_is_reg = false;
                if (!consume_modrm(reg, rm, rm_is_reg)) return false;
                mark_gpr(reg);
                if (rm_is_reg) mark_gpr(rm);
                continue;
            }
            // SHRD/SHLD (0F AC/AD/A4/A5)
            if (op2 == 0xA4 || op2 == 0xA5 || op2 == 0xAC || op2 == 0xAD) {
                uint8_t reg = 0, rm = 0;
                bool rm_is_reg = false;
                if (!consume_modrm(reg, rm, rm_is_reg)) return false;
                if (op2 == 0xA4 || op2 == 0xAC) {
                    if (pos + 1 > len) return false;
                    pos += 1;
                }
                if (rm_is_reg) mark_gpr(rm);
                continue;
            }
            // BSWAP r (0F C8..CF)
            if (op2 >= 0xC8 && op2 <= 0xCF) {
                mark_gpr(static_cast<uint8_t>((op2 - 0xC8u) | (rex_b << 3)));
                continue;
            }
            // SSE/SSE2 instructions with ModRM
            uint8_t reg = 0, rm = 0;
            bool rm_is_reg = false;
            if (!consume_modrm(reg, rm, rm_is_reg)) return false;
            const bool has_imm8 = (op2 == 0x70 || op2 == 0x71 || op2 == 0x72 || op2 == 0x73 ||
                                   op2 == 0xC2 || op2 == 0xC4 || op2 == 0xC5 || op2 == 0xC6);
            if (has_imm8) {
                if (pos + 1 > len) return false;
                pos += 1;
            }
            if (op2 == 0x2E || op2 == 0x2F) {
                continue; // UCOMISD/UCOMISS/COMISD/COMISS: flags only
            }
            if (op2 == 0x11 || op2 == 0x29 || op2 == 0xD6) {
                // MOVSD/MOVSS/MOVUPS/MOVAPS/MOVQ store to r/m
                if (rm_is_reg) mark_xmm(rm);
                continue;
            }
            if (op2 == 0x7E) {
                if (has_f3) mark_xmm(reg); // MOVQ xmm, xmm/m64
                else if (rm_is_reg) mark_gpr(rm); // 66 0F 7E: MOVD/MOVQ r/m, xmm
                continue;
            }
            if (op2 == 0x71 || op2 == 0x72 || op2 == 0x73) {
                if (rm_is_reg) mark_xmm(rm); // PSLL/PSRL/PSRA imm8
                continue;
            }
            if (op2 == 0x2C || op2 == 0x2D || op2 == 0x50 || op2 == 0xC5 || op2 == 0xD7) {
                mark_gpr(reg); // CVTTSD2SI/CVTTSS2SI/MOVMSKPS/PEXTRW/PMOVMSKB -> GPR
                continue;
            }
            mark_xmm(reg);
            continue;
        }

        // Single-byte x86-64 opcodes
        if (op == 0x90 || op == 0xC3 || op == 0xCC || op == 0xF4) continue; // NOP/RET/INT3/HLT
        if (op == 0x99) { mark_gpr(2); continue; } // CDQ/CQO writes RDX
        if (op == 0x98) { mark_gpr(0); continue; } // CWDE/CDQE writes RAX
        if (op >= 0x50 && op <= 0x57) continue;    // PUSH r64 (writes RSP only)
        if (op >= 0x58 && op <= 0x5F) {            // POP r64
            mark_gpr(static_cast<uint8_t>((op - 0x58u) | (rex_b << 3)));
            continue;
        }
        if ((op >= 0x70 && op <= 0x7F) || op == 0xEB) { // Jcc rel8 / JMP rel8
            if (pos + 1 > len) return false;
            pos += 1;
            continue;
        }
        if (op == 0xE8 || op == 0xE9) { // CALL rel32 / JMP rel32
            if (pos + 4 > len) return false;
            pos += 4;
            continue;
        }
        // MOV r, imm32/imm64 (B8..BF)
        if (op >= 0xB8 && op <= 0xBF) {
            const size_t imm_sz = rex_w ? 8u : (has_66 ? 2u : 4u);
            if (pos + imm_sz > len) return false;
            pos += imm_sz;
            mark_gpr(static_cast<uint8_t>((op - 0xB8u) | (rex_b << 3)));
            continue;
        }
        if (op >= 0xB0 && op <= 0xB7) { // MOV r8, imm8
            if (pos + 1 > len) return false;
            pos += 1;
            mark_gpr(static_cast<uint8_t>((op - 0xB0u) | (rex_b << 3)));
            continue;
        }
        // ALU r/m, r and ALU r, r/m (00..3B)
        if (op <= 0x3B && (op & 7u) <= 3u) {
            uint8_t reg = 0, rm = 0;
            bool rm_is_reg = false;
            if (!consume_modrm(reg, rm, rm_is_reg)) return false;
            const uint8_t grp = op >> 3;
            if (grp == 7u) continue; // CMP writes flags only
            if ((op & 2u) == 0u) {
                if (rm_is_reg) mark_gpr(rm);
            } else {
                mark_gpr(reg);
            }
            continue;
        }
        // ALU AL/RAX, imm (04/05, 0C/0D, ..., 3C/3D)
        if (op <= 0x3D && ((op & 7u) == 4u || (op & 7u) == 5u)) {
            const size_t imm_sz = ((op & 1u) == 0u) ? 1u : (has_66 ? 2u : 4u);
            if (pos + imm_sz > len) return false;
            pos += imm_sz;
            if ((op >> 3) != 7u) mark_gpr(0); // RAX (except CMP)
            continue;
        }
        // MOVSXD (63), IMUL r, r/m, imm (69/6B), LEA (8D), MOV r, r/m (8A/8B), MOV r/m, r (88/89)
        if (op == 0x63 || op == 0x69 || op == 0x6B || op == 0x88 || op == 0x89 ||
            op == 0x8A || op == 0x8B || op == 0x8D) {
            uint8_t reg = 0, rm = 0;
            bool rm_is_reg = false;
            if (!consume_modrm(reg, rm, rm_is_reg)) return false;
            if (op == 0x69) { if (pos + 4 > len) return false; pos += 4; }
            else if (op == 0x6B) { if (pos + 1 > len) return false; pos += 1; }
            if (op == 0x88 || op == 0x89) {
                if (rm_is_reg) mark_gpr(rm);
            } else {
                mark_gpr(reg);
            }
            continue;
        }
        // TEST r/m, r (84/85)
        if (op == 0x84 || op == 0x85) {
            uint8_t reg = 0, rm = 0;
            bool rm_is_reg = false;
            if (!consume_modrm(reg, rm, rm_is_reg)) return false;
            continue;
        }
        // XCHG r/m, r (86/87)
        if (op == 0x86 || op == 0x87) {
            uint8_t reg = 0, rm = 0;
            bool rm_is_reg = false;
            if (!consume_modrm(reg, rm, rm_is_reg)) return false;
            mark_gpr(reg);
            if (rm_is_reg) mark_gpr(rm);
            continue;
        }
        // Grp1 ALU r/m, imm (80/81/83)
        if (op == 0x80 || op == 0x81 || op == 0x83) {
            uint8_t reg = 0, rm = 0;
            bool rm_is_reg = false;
            if (!consume_modrm(reg, rm, rm_is_reg)) return false;
            const size_t imm_sz = (op == 0x81) ? (has_66 ? 2u : 4u) : 1u;
            if (pos + imm_sz > len) return false;
            pos += imm_sz;
            if ((reg & 7u) != 7u && rm_is_reg) mark_gpr(rm); // /7 is CMP
            continue;
        }
        // MOV r/m, imm (C6/C7)
        if (op == 0xC6 || op == 0xC7) {
            uint8_t reg = 0, rm = 0;
            bool rm_is_reg = false;
            if (!consume_modrm(reg, rm, rm_is_reg)) return false;
            const size_t imm_sz = (op == 0xC6) ? 1u : (has_66 ? 2u : 4u);
            if (pos + imm_sz > len) return false;
            pos += imm_sz;
            if (rm_is_reg) mark_gpr(rm);
            continue;
        }
        // Shifts/rotates r/m (C0/C1 imm8, D0/D1 by 1, D2/D3 by CL)
        if (op == 0xC0 || op == 0xC1 || op == 0xD0 || op == 0xD1 || op == 0xD2 || op == 0xD3) {
            uint8_t reg = 0, rm = 0;
            bool rm_is_reg = false;
            if (!consume_modrm(reg, rm, rm_is_reg)) return false;
            if (op == 0xC0 || op == 0xC1) {
                if (pos + 1 > len) return false;
                pos += 1;
            }
            if (rm_is_reg) mark_gpr(rm);
            continue;
        }
        // Grp3 TEST/NOT/NEG/MUL/IMUL/DIV/IDIV (F6/F7)
        if (op == 0xF6 || op == 0xF7) {
            uint8_t reg = 0, rm = 0;
            bool rm_is_reg = false;
            if (!consume_modrm(reg, rm, rm_is_reg)) return false;
            const uint8_t sub = reg & 7u;
            if (sub == 0u || sub == 1u) {
                const size_t imm_sz = (op == 0xF6) ? 1u : (has_66 ? 2u : 4u);
                if (pos + imm_sz > len) return false;
                pos += imm_sz;
            } else if (sub == 2u || sub == 3u) {
                if (rm_is_reg) mark_gpr(rm); // NOT/NEG
            } else {
                mark_gpr(0); // RAX
                mark_gpr(2); // RDX (MUL/IMUL/DIV/IDIV)
            }
            continue;
        }
        // Grp4/5 INC/DEC/CALL/JMP/PUSH (FE/FF)
        if (op == 0xFE || op == 0xFF) {
            uint8_t reg = 0, rm = 0;
            bool rm_is_reg = false;
            if (!consume_modrm(reg, rm, rm_is_reg)) return false;
            const uint8_t sub = reg & 7u;
            if ((sub == 0u || sub == 1u) && rm_is_reg) mark_gpr(rm);
            continue;
        }
        return false;
    }
    return true;
}

} // namespace

void verify_aarch64_emitted_inst_clobbers(
    const LirInst& inst,
    const uint8_t* bytes,
    size_t len,
    const CallingConvention& cc,
    uint32_t reserved_gprs,
    std::string_view context,
    LirVerifyResult& out
) {
    if (skip_clobber_check_opcode(inst.opcode) || len == 0) return;
    if ((len & 3u) != 0) {
        out.add_error(std::string(context) + ": AArch64 emitted byte length " + std::to_string(len) +
                      " is not a multiple of 4.");
        return;
    }

    WrittenRegs written;
    for (size_t off = 0; off + 4 <= len; off += 4) {
        uint32_t w = 0;
        std::memcpy(&w, bytes + off, sizeof(uint32_t));
        decode_aarch64_word(w, written);
    }

    WrittenRegs allowed = declared_writes(inst, cc);
    // Emitter-only scratches (never allocated or used for reloads): X16, X17; V30, V31.
    // Plus architectural frame/link/SP regs (X29, X30) and reserved regs for PinnedTlsWrite.
    allowed.gprs |= (uint32_t{1} << static_cast<uint8_t>(aarch64::GPR::X16)) |
                    (uint32_t{1} << static_cast<uint8_t>(aarch64::GPR::X17)) |
                    (uint32_t{1} << static_cast<uint8_t>(aarch64::GPR::X29)) |
                    (uint32_t{1} << static_cast<uint8_t>(aarch64::GPR::X30));
    (void)reserved_gprs;
    allowed.xmms |= (uint32_t{1} << static_cast<uint8_t>(aarch64::FPR::V30)) |
                    (uint32_t{1} << static_cast<uint8_t>(aarch64::FPR::V31));

    const uint32_t bad_gprs = written.gprs & ~allowed.gprs;
    const uint32_t bad_xmms = written.xmms & ~allowed.xmms;
    for (uint32_t r = 0; r < 31; ++r) {
        if (bad_gprs & (uint32_t{1} << r)) {
            out.add_error(std::string(context) + " (" + to_string(inst) +
                          "): AArch64 emitter wrote undeclared GPR X" + std::to_string(r) + ".");
        }
    }
    for (uint32_t r = 0; r < 32; ++r) {
        if (bad_xmms & (uint32_t{1} << r)) {
            out.add_error(std::string(context) + " (" + to_string(inst) +
                          "): AArch64 emitter wrote undeclared FPR V" + std::to_string(r) + ".");
        }
    }
}

void verify_x64_emitted_inst_clobbers(
    const LirInst& inst,
    const uint8_t* bytes,
    size_t len,
    const CallingConvention& cc,
    uint32_t reserved_gprs,
    std::string_view context,
    LirVerifyResult& out
) {
    if (skip_clobber_check_opcode(inst.opcode) || len == 0) return;

    WrittenRegs written;
    if (!decode_x64_stream(bytes, len, written)) {
        out.add_error(std::string(context) + " (" + to_string(inst) +
                      "): x64 clobber checker could not decode emitted bytes (len=" + std::to_string(len) + ").");
        return;
    }

    WrittenRegs allowed = declared_writes(inst, cc);
    allowed.gprs |= (uint32_t{1} << static_cast<uint8_t>(x64::GPR::RSP)) |
                    (uint32_t{1} << static_cast<uint8_t>(x64::GPR::RBP));
    (void)reserved_gprs;

    const uint32_t bad_gprs = written.gprs & ~allowed.gprs;
    const uint32_t bad_xmms = written.xmms & ~allowed.xmms;
    static constexpr const char* kX64GprNames[16] = {
        "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
        "r8",  "r9",  "r10", "r11", "r12", "r13", "r14", "r15",
    };
    for (uint32_t r = 0; r < 16; ++r) {
        if (bad_gprs & (uint32_t{1} << r)) {
            out.add_error(std::string(context) + " (" + to_string(inst) +
                          "): x64 emitter wrote undeclared GPR " + kX64GprNames[r] + ".");
        }
    }
    for (uint32_t r = 0; r < 16; ++r) {
        if (bad_xmms & (uint32_t{1} << r)) {
            out.add_error(std::string(context) + " (" + to_string(inst) +
                          "): x64 emitter wrote undeclared XMM" + std::to_string(r) + ".");
        }
    }
}

LirVerifyResult verify_aarch64_emitter_clobbers(const LirFunction& fn, const Target& target) {
    LirVerifyResult res;
    aarch64::AArch64EmitContext ctx(fn, target);
    ctx.set_clobber_verify(&res);
    (void)ctx.compile();
    return res;
}

LirVerifyResult verify_x64_emitter_clobbers(const LirFunction& fn, const Target& target) {
    LirVerifyResult res;
    EmitContext ctx(fn, target);
    ctx.set_clobber_verify(&res);
    (void)ctx.compile();
    return res;
}

} // namespace brass::codegen
