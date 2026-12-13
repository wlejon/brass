#include <brass/target/aarch64/aarch64_emit.hpp>

namespace brass::aarch64 {

using namespace brass::codegen;

namespace {

bool is_single_add_sub_imm(uint64_t u) noexcept {
    return u <= 4095u || ((u & 0xFFFu) == 0 && (u >> 12) <= 4095u);
}

} // namespace

void AArch64EmitContext::emit_alu_instruction(const LirInst& inst) {
    switch (inst.opcode) {
        case LirOpcode::Add: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            if (src2.is_preg()) {
                enc_.add(dst, src1, to_gpr(src2));
            } else if (src2.is_imm_int()) {
                const uint64_t u64 = static_cast<uint64_t>(src2.imm_int);
                const uint64_t n64 = 0ULL - u64;
                if (src2.imm_int >= 0 && u64 <= 0xFFFFFFu) {
                    enc_.add(dst, src1, static_cast<uint32_t>(u64));
                } else if (src2.imm_int < 0 && n64 <= 0xFFFFFFu) {
                    enc_.sub(dst, src1, static_cast<uint32_t>(n64));
                } else {
                    enc_.mov(GPR::X16, u64);
                    enc_.add(dst, src1, GPR::X16);
                }
            } else {
                enc_.ldr(GPR::X16, ensure_accessible_mem(to_mem_address(src2)));
                enc_.add(dst, src1, GPR::X16);
            }
            break;
        }

        case LirOpcode::Add32: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            if (src2.is_preg()) {
                enc_.add32(dst, src1, to_gpr(src2));
            } else if (src2.is_imm_int()) {
                const uint32_t u32 = static_cast<uint32_t>(src2.imm_int);
                const uint32_t n32 = 0u - u32;
                if (u32 <= 0xFFFFFFu) {
                    enc_.add32(dst, src1, u32);
                } else if (n32 <= 0xFFFFFFu) {
                    enc_.sub32(dst, src1, n32);
                } else {
                    enc_.mov32(GPR::X16, u32);
                    enc_.add32(dst, src1, GPR::X16);
                }
            } else {
                enc_.ldr32(GPR::X16, ensure_accessible_mem(to_mem_address(src2)));
                enc_.add32(dst, src1, GPR::X16);
            }
            break;
        }

        case LirOpcode::Sub: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            if (src2.is_preg()) {
                enc_.sub(dst, src1, to_gpr(src2));
            } else if (src2.is_imm_int()) {
                const uint64_t u64 = static_cast<uint64_t>(src2.imm_int);
                const uint64_t n64 = 0ULL - u64;
                if (src2.imm_int >= 0 && u64 <= 0xFFFFFFu) {
                    enc_.sub(dst, src1, static_cast<uint32_t>(u64));
                } else if (src2.imm_int < 0 && n64 <= 0xFFFFFFu) {
                    enc_.add(dst, src1, static_cast<uint32_t>(n64));
                } else {
                    enc_.mov(GPR::X16, u64);
                    enc_.sub(dst, src1, GPR::X16);
                }
            } else {
                enc_.ldr(GPR::X16, ensure_accessible_mem(to_mem_address(src2)));
                enc_.sub(dst, src1, GPR::X16);
            }
            break;
        }

        case LirOpcode::Sub32: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            if (src2.is_preg()) {
                enc_.sub32(dst, src1, to_gpr(src2));
            } else if (src2.is_imm_int()) {
                const uint32_t u32 = static_cast<uint32_t>(src2.imm_int);
                const uint32_t n32 = 0u - u32;
                if (u32 <= 0xFFFFFFu) {
                    enc_.sub32(dst, src1, u32);
                } else if (n32 <= 0xFFFFFFu) {
                    enc_.add32(dst, src1, n32);
                } else {
                    enc_.mov32(GPR::X16, u32);
                    enc_.sub32(dst, src1, GPR::X16);
                }
            } else {
                enc_.ldr32(GPR::X16, ensure_accessible_mem(to_mem_address(src2)));
                enc_.sub32(dst, src1, GPR::X16);
            }
            break;
        }

        case LirOpcode::AddShifted:
        case LirOpcode::Add32Shifted:
        case LirOpcode::SubShifted:
        case LirOpcode::Sub32Shifted: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR rn = to_gpr(inst.uses[0]);
            GPR rm = to_gpr(inst.uses[1]);
            const uint64_t imm = static_cast<uint64_t>(inst.uses[2].imm_int);
            const ShiftType st = static_cast<ShiftType>((imm >> 8) & 3u);
            const uint8_t amt = static_cast<uint8_t>(imm & 0x3Fu);
            switch (inst.opcode) {
                case LirOpcode::AddShifted:   enc_.add_shifted(dst, rn, rm, st, amt); break;
                case LirOpcode::Add32Shifted: enc_.add32_shifted(dst, rn, rm, st, amt); break;
                case LirOpcode::SubShifted:   enc_.sub_shifted(dst, rn, rm, st, amt); break;
                case LirOpcode::Sub32Shifted: enc_.sub32_shifted(dst, rn, rm, st, amt); break;
                default: break;
            }
            break;
        }

        case LirOpcode::Adds: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            if (src2.is_preg()) {
                enc_.adds(dst, src1, to_gpr(src2));
            } else if (src2.is_imm_int()) {
                const uint64_t u64 = static_cast<uint64_t>(src2.imm_int);
                const uint64_t n64 = 0ULL - u64;
                if (src2.imm_int >= 0 && is_single_add_sub_imm(u64)) {
                    enc_.adds(dst, src1, static_cast<uint32_t>(u64));
                } else if (src2.imm_int < 0 && is_single_add_sub_imm(n64)) {
                    enc_.subs(dst, src1, static_cast<uint32_t>(n64));
                } else {
                    enc_.mov(GPR::X16, u64);
                    enc_.adds(dst, src1, GPR::X16);
                }
            } else {
                enc_.ldr(GPR::X16, ensure_accessible_mem(to_mem_address(src2)));
                enc_.adds(dst, src1, GPR::X16);
            }
            break;
        }

        case LirOpcode::Adds32: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            if (src2.is_preg()) {
                enc_.adds32(dst, src1, to_gpr(src2));
            } else if (src2.is_imm_int()) {
                const uint32_t u32 = static_cast<uint32_t>(src2.imm_int);
                const uint32_t n32 = 0u - u32;
                const int32_t s32 = static_cast<int32_t>(u32);
                if (s32 >= 0 && is_single_add_sub_imm(u32)) {
                    enc_.adds32(dst, src1, u32);
                } else if (s32 < 0 && is_single_add_sub_imm(n32)) {
                    enc_.subs32(dst, src1, n32);
                } else {
                    enc_.mov32(GPR::X16, u32);
                    enc_.adds32(dst, src1, GPR::X16);
                }
            } else {
                enc_.ldr32(GPR::X16, ensure_accessible_mem(to_mem_address(src2)));
                enc_.adds32(dst, src1, GPR::X16);
            }
            break;
        }

        case LirOpcode::Subs: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            if (src2.is_preg()) {
                enc_.subs(dst, src1, to_gpr(src2));
            } else if (src2.is_imm_int()) {
                const uint64_t u64 = static_cast<uint64_t>(src2.imm_int);
                const uint64_t n64 = 0ULL - u64;
                if (src2.imm_int >= 0 && is_single_add_sub_imm(u64)) {
                    enc_.subs(dst, src1, static_cast<uint32_t>(u64));
                } else if (src2.imm_int < 0 && is_single_add_sub_imm(n64)) {
                    enc_.adds(dst, src1, static_cast<uint32_t>(n64));
                } else {
                    enc_.mov(GPR::X16, u64);
                    enc_.subs(dst, src1, GPR::X16);
                }
            } else {
                enc_.ldr(GPR::X16, ensure_accessible_mem(to_mem_address(src2)));
                enc_.subs(dst, src1, GPR::X16);
            }
            break;
        }

        case LirOpcode::Subs32: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            if (src2.is_preg()) {
                enc_.subs32(dst, src1, to_gpr(src2));
            } else if (src2.is_imm_int()) {
                const uint32_t u32 = static_cast<uint32_t>(src2.imm_int);
                const uint32_t n32 = 0u - u32;
                const int32_t s32 = static_cast<int32_t>(u32);
                if (s32 >= 0 && is_single_add_sub_imm(u32)) {
                    enc_.subs32(dst, src1, u32);
                } else if (s32 < 0 && is_single_add_sub_imm(n32)) {
                    enc_.adds32(dst, src1, n32);
                } else {
                    enc_.mov32(GPR::X16, u32);
                    enc_.subs32(dst, src1, GPR::X16);
                }
            } else {
                enc_.ldr32(GPR::X16, ensure_accessible_mem(to_mem_address(src2)));
                enc_.subs32(dst, src1, GPR::X16);
            }
            break;
        }

        case LirOpcode::Imul: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            if (src2.is_preg()) {
                enc_.mul(dst, src1, to_gpr(src2));
            } else if (src2.is_imm_int()) {
                enc_.mov(GPR::X16, static_cast<uint64_t>(src2.imm_int));
                enc_.mul(dst, src1, GPR::X16);
            } else {
                enc_.ldr(GPR::X16, ensure_accessible_mem(to_mem_address(src2)));
                enc_.mul(dst, src1, GPR::X16);
            }
            break;
        }

        case LirOpcode::Imul32: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            if (src2.is_preg()) {
                enc_.mul32(dst, src1, to_gpr(src2));
            } else if (src2.is_imm_int()) {
                enc_.mov32(GPR::X16, static_cast<uint32_t>(src2.imm_int));
                enc_.mul32(dst, src1, GPR::X16);
            } else {
                enc_.ldr32(GPR::X16, ensure_accessible_mem(to_mem_address(src2)));
                enc_.mul32(dst, src1, GPR::X16);
            }
            break;
        }

        case LirOpcode::Smulh: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            if (src2.is_preg()) {
                enc_.smulh(dst, src1, to_gpr(src2));
            } else {
                enc_.ldr(GPR::X16, ensure_accessible_mem(to_mem_address(src2)));
                enc_.smulh(dst, src1, GPR::X16);
            }
            break;
        }

        case LirOpcode::Umulh: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            if (src2.is_preg()) {
                enc_.umulh(dst, src1, to_gpr(src2));
            } else {
                enc_.ldr(GPR::X16, ensure_accessible_mem(to_mem_address(src2)));
                enc_.umulh(dst, src1, GPR::X16);
            }
            break;
        }

        // MIR semantics: a zero divisor is a program error (trap, as x64's
        // #DE), and signed MIN / -1 wraps to MIN, which sdiv already does
        // (and msub then gives MIN % -1 == 0).
        case LirOpcode::Idiv:
        case LirOpcode::Idiv32:
        case LirOpcode::Div:
        case LirOpcode::Div32: {
            const bool wide = inst.opcode == LirOpcode::Idiv || inst.opcode == LirOpcode::Div;
            const bool is_signed = inst.opcode == LirOpcode::Idiv || inst.opcode == LirOpcode::Idiv32;
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            GPR divisor = GPR::X16;
            if (src2.is_preg()) {
                divisor = to_gpr(src2);
            } else if (wide) {
                enc_.ldr(GPR::X16, ensure_accessible_mem(to_mem_address(src2)));
            } else {
                enc_.ldr32(GPR::X16, ensure_accessible_mem(to_mem_address(src2)));
            }
            enc_.brk_if_zero(divisor, wide, kBrkIntegerDivideByZero);
            if (is_signed) {
                if (wide) enc_.sdiv(dst, src1, divisor);
                else enc_.sdiv32(dst, src1, divisor);
            } else {
                if (wide) enc_.udiv(dst, src1, divisor);
                else enc_.udiv32(dst, src1, divisor);
            }
            break;
        }

        case LirOpcode::Cdq:
        case LirOpcode::Cqo:
            // No-op in AArch64 (no DX:AX pair)
            break;

        case LirOpcode::And: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            if (src2.is_preg()) {
                enc_.and_(dst, src1, to_gpr(src2));
            } else if (src2.is_imm_int()) {
                uint32_t n, immr, imms;
                if (AArch64Encoder::encode_logical_immediate(static_cast<uint64_t>(src2.imm_int), true, n, immr, imms)) {
                    enc_.and_imm(dst, src1, static_cast<uint64_t>(src2.imm_int));
                } else {
                    enc_.mov(GPR::X16, static_cast<uint64_t>(src2.imm_int));
                    enc_.and_(dst, src1, GPR::X16);
                }
            } else {
                enc_.ldr(GPR::X16, ensure_accessible_mem(to_mem_address(src2)));
                enc_.and_(dst, src1, GPR::X16);
            }
            break;
        }

        case LirOpcode::And32: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            if (src2.is_preg()) {
                enc_.and32(dst, src1, to_gpr(src2));
            } else if (src2.is_imm_int()) {
                uint32_t n, immr, imms;
                if (AArch64Encoder::encode_logical_immediate(static_cast<uint32_t>(src2.imm_int), false, n, immr, imms)) {
                    enc_.and32_imm(dst, src1, static_cast<uint32_t>(src2.imm_int));
                } else {
                    enc_.mov32(GPR::X16, static_cast<uint32_t>(src2.imm_int));
                    enc_.and32(dst, src1, GPR::X16);
                }
            } else {
                enc_.ldr32(GPR::X16, ensure_accessible_mem(to_mem_address(src2)));
                enc_.and32(dst, src1, GPR::X16);
            }
            break;
        }

        case LirOpcode::Or: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            if (src2.is_preg()) {
                enc_.orr(dst, src1, to_gpr(src2));
            } else if (src2.is_imm_int()) {
                uint32_t n, immr, imms;
                if (AArch64Encoder::encode_logical_immediate(static_cast<uint64_t>(src2.imm_int), true, n, immr, imms)) {
                    enc_.orr_imm(dst, src1, static_cast<uint64_t>(src2.imm_int));
                } else {
                    enc_.mov(GPR::X16, static_cast<uint64_t>(src2.imm_int));
                    enc_.orr(dst, src1, GPR::X16);
                }
            } else {
                enc_.ldr(GPR::X16, ensure_accessible_mem(to_mem_address(src2)));
                enc_.orr(dst, src1, GPR::X16);
            }
            break;
        }

        case LirOpcode::Or32: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            if (src2.is_preg()) {
                enc_.orr32(dst, src1, to_gpr(src2));
            } else if (src2.is_imm_int()) {
                uint32_t n, immr, imms;
                if (AArch64Encoder::encode_logical_immediate(static_cast<uint32_t>(src2.imm_int), false, n, immr, imms)) {
                    enc_.orr32_imm(dst, src1, static_cast<uint32_t>(src2.imm_int));
                } else {
                    enc_.mov32(GPR::X16, static_cast<uint32_t>(src2.imm_int));
                    enc_.orr32(dst, src1, GPR::X16);
                }
            } else {
                enc_.ldr32(GPR::X16, ensure_accessible_mem(to_mem_address(src2)));
                enc_.orr32(dst, src1, GPR::X16);
            }
            break;
        }

        case LirOpcode::Xor: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            if (src2.is_preg()) {
                GPR s2 = to_gpr(src2);
                if (dst == src1 && src1 == s2) enc_.mov(dst, GPR::XZR);
                else enc_.eor(dst, src1, s2);
            } else if (src2.is_imm_int()) {
                uint32_t n, immr, imms;
                if (AArch64Encoder::encode_logical_immediate(static_cast<uint64_t>(src2.imm_int), true, n, immr, imms)) {
                    enc_.eor_imm(dst, src1, static_cast<uint64_t>(src2.imm_int));
                } else {
                    enc_.mov(GPR::X16, static_cast<uint64_t>(src2.imm_int));
                    enc_.eor(dst, src1, GPR::X16);
                }
            } else {
                enc_.ldr(GPR::X16, ensure_accessible_mem(to_mem_address(src2)));
                enc_.eor(dst, src1, GPR::X16);
            }
            break;
        }

        case LirOpcode::Xor32: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            if (src2.is_preg()) {
                GPR s2 = to_gpr(src2);
                if (dst == src1 && src1 == s2) enc_.mov32(dst, GPR::XZR);
                else enc_.eor32(dst, src1, s2);
            } else if (src2.is_imm_int()) {
                uint32_t n, immr, imms;
                if (AArch64Encoder::encode_logical_immediate(static_cast<uint32_t>(src2.imm_int), false, n, immr, imms)) {
                    enc_.eor32_imm(dst, src1, static_cast<uint32_t>(src2.imm_int));
                } else {
                    enc_.mov32(GPR::X16, static_cast<uint32_t>(src2.imm_int));
                    enc_.eor32(dst, src1, GPR::X16);
                }
            } else {
                enc_.ldr32(GPR::X16, ensure_accessible_mem(to_mem_address(src2)));
                enc_.eor32(dst, src1, GPR::X16);
            }
            break;
        }

        case LirOpcode::Not: enc_.mvn(to_gpr(inst.defs[0]), to_gpr(inst.uses[0])); break;
        case LirOpcode::Not32: enc_.mvn32(to_gpr(inst.defs[0]), to_gpr(inst.uses[0])); break;
        case LirOpcode::Neg: {
            if (to_fpr(inst.defs[0]) != FPR::None) {
                FPR src = (inst.uses.empty() || to_fpr(inst.uses[0]) == FPR::None) ? to_fpr(inst.defs[0]) : to_fpr(inst.uses[0]);
                enc_.fneg(to_fpr(inst.defs[0]), src);
            } else {
                GPR src = (inst.uses.empty() || to_gpr(inst.uses[0]) == GPR::None) ? to_gpr(inst.defs[0]) : to_gpr(inst.uses[0]);
                enc_.neg(to_gpr(inst.defs[0]), src);
            }
            break;
        }
        case LirOpcode::Neg32: {
            if (to_fpr(inst.defs[0]) != FPR::None) {
                FPR src = (inst.uses.empty() || to_fpr(inst.uses[0]) == FPR::None) ? to_fpr(inst.defs[0]) : to_fpr(inst.uses[0]);
                enc_.fneg_s(to_fpr(inst.defs[0]), src);
            } else {
                GPR src = (inst.uses.empty() || to_gpr(inst.uses[0]) == GPR::None) ? to_gpr(inst.defs[0]) : to_gpr(inst.uses[0]);
                enc_.neg32(to_gpr(inst.defs[0]), src);
            }
            break;
        }

        case LirOpcode::Shl: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            if (src2.is_imm_int()) enc_.lsl(dst, src1, static_cast<uint8_t>(src2.imm_int & 63));
            else enc_.lsl(dst, src1, to_gpr(src2));
            break;
        }

        case LirOpcode::Shl32: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            if (src2.is_imm_int()) enc_.lsl32(dst, src1, static_cast<uint8_t>(src2.imm_int & 31));
            else enc_.lsl32(dst, src1, to_gpr(src2));
            break;
        }

        case LirOpcode::Shr: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            if (src2.is_imm_int()) enc_.lsr(dst, src1, static_cast<uint8_t>(src2.imm_int & 63));
            else enc_.lsr(dst, src1, to_gpr(src2));
            break;
        }

        case LirOpcode::Shr32: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            if (src2.is_imm_int()) enc_.lsr32(dst, src1, static_cast<uint8_t>(src2.imm_int & 31));
            else enc_.lsr32(dst, src1, to_gpr(src2));
            break;
        }

        case LirOpcode::Sar: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            if (src2.is_imm_int()) enc_.asr(dst, src1, static_cast<uint8_t>(src2.imm_int & 63));
            else enc_.asr(dst, src1, to_gpr(src2));
            break;
        }

        case LirOpcode::Sar32: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src1 = (inst.uses.size() >= 2) ? to_gpr(inst.uses[0]) : dst;
            const auto& src2 = inst.uses.back();
            if (src2.is_imm_int()) enc_.asr32(dst, src1, static_cast<uint8_t>(src2.imm_int & 31));
            else enc_.asr32(dst, src1, to_gpr(src2));
            break;
        }

        case LirOpcode::Lzcnt: enc_.clz(to_gpr(inst.defs[0]), to_gpr(inst.uses[0])); break;
        case LirOpcode::Lzcnt32: enc_.clz32(to_gpr(inst.defs[0]), to_gpr(inst.uses[0])); break;

        case LirOpcode::Tzcnt: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src = to_gpr(inst.uses[0]);
            enc_.rbit(dst, src);
            enc_.clz(dst, dst);
            break;
        }

        case LirOpcode::Tzcnt32: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src = to_gpr(inst.uses[0]);
            enc_.rbit32(dst, src);
            enc_.clz32(dst, dst);
            break;
        }

        case LirOpcode::Bsr: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src = to_gpr(inst.uses[0]);
            enc_.clz(GPR::X16, src);
            enc_.mov(dst, 63);
            enc_.sub(dst, dst, GPR::X16);
            break;
        }

        case LirOpcode::Bsr32: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src = to_gpr(inst.uses[0]);
            enc_.clz32(GPR::X16, src);
            enc_.mov32(dst, 31);
            enc_.sub32(dst, dst, GPR::X16);
            break;
        }

        case LirOpcode::Bsf: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src = to_gpr(inst.uses[0]);
            enc_.rbit(GPR::X16, src);
            enc_.clz(dst, GPR::X16);
            break;
        }

        case LirOpcode::Bsf32: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src = to_gpr(inst.uses[0]);
            enc_.rbit32(GPR::X16, src);
            enc_.clz32(dst, GPR::X16);
            break;
        }

        case LirOpcode::Popcnt: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src = to_gpr(inst.uses[0]);
            enc_.fmov_from_gpr(FPR::V31, src);
            buffer_.emit_inst(0x0E205800u | (31 << 5) | 31); // cnt v31.8b, v31.8b
            buffer_.emit_inst(0x2E303800u | (31 << 5) | 31); // uaddlv h31, v31.8b
            enc_.fmov_to_gpr(dst, FPR::V31);
            break;
        }

        case LirOpcode::Popcnt32: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR src = to_gpr(inst.uses[0]);
            enc_.fmov_from_gpr32(FPR::V31, src);
            buffer_.emit_inst(0x0E205800u | (31 << 5) | 31); // cnt v31.8b, v31.8b
            buffer_.emit_inst(0x2E303800u | (31 << 5) | 31); // uaddlv h31, v31.8b
            enc_.fmov_to_gpr32(dst, FPR::V31);
            break;
        }

        case LirOpcode::Cmp: {
            GPR op0 = to_gpr(inst.uses[0]);
            const auto& op1 = inst.uses[1];
            if (op1.is_preg()) {
                enc_.cmp(op0, to_gpr(op1));
            } else if (op1.is_imm_int()) {
                const uint64_t u64 = static_cast<uint64_t>(op1.imm_int);
                const uint64_t n64 = 0ULL - u64;
                if (op1.imm_int >= 0 && is_single_add_sub_imm(u64)) {
                    enc_.cmp(op0, static_cast<uint32_t>(u64));
                } else if (op1.imm_int < 0 && is_single_add_sub_imm(n64)) {
                    enc_.cmn(op0, static_cast<uint32_t>(n64));
                } else {
                    enc_.mov(GPR::X16, u64);
                    enc_.cmp(op0, GPR::X16);
                }
            } else {
                enc_.ldr(GPR::X16, ensure_accessible_mem(to_mem_address(op1)));
                enc_.cmp(op0, GPR::X16);
            }
            break;
        }

        case LirOpcode::Cmp32: {
            GPR op0 = to_gpr(inst.uses[0]);
            const auto& op1 = inst.uses[1];
            if (op1.is_preg()) {
                enc_.cmp32(op0, to_gpr(op1));
            } else if (op1.is_imm_int()) {
                const uint32_t u32 = static_cast<uint32_t>(op1.imm_int);
                const uint32_t n32 = 0u - u32;
                const int32_t s32 = static_cast<int32_t>(u32);
                if (s32 >= 0 && is_single_add_sub_imm(u32)) {
                    enc_.cmp32(op0, u32);
                } else if (s32 < 0 && is_single_add_sub_imm(n32)) {
                    enc_.cmn32(op0, n32);
                } else {
                    enc_.mov32(GPR::X16, u32);
                    enc_.cmp32(op0, GPR::X16);
                }
            } else {
                enc_.ldr32(GPR::X16, ensure_accessible_mem(to_mem_address(op1)));
                enc_.cmp32(op0, GPR::X16);
            }
            break;
        }

        case LirOpcode::Test: {
            GPR op0 = to_gpr(inst.uses[0]);
            const auto& op1 = inst.uses[1];
            if (op1.is_preg()) {
                enc_.tst(op0, to_gpr(op1));
            } else if (op1.is_imm_int()) {
                uint32_t n, immr, imms;
                if (AArch64Encoder::encode_logical_immediate(static_cast<uint64_t>(op1.imm_int), true, n, immr, imms)) {
                    enc_.tst_imm(op0, static_cast<uint64_t>(op1.imm_int));
                } else {
                    enc_.mov(GPR::X16, static_cast<uint64_t>(op1.imm_int));
                    enc_.tst(op0, GPR::X16);
                }
            } else {
                enc_.ldr(GPR::X16, ensure_accessible_mem(to_mem_address(op1)));
                enc_.tst(op0, GPR::X16);
            }
            break;
        }

        case LirOpcode::Test32: {
            GPR op0 = to_gpr(inst.uses[0]);
            const auto& op1 = inst.uses[1];
            if (op1.is_preg()) {
                enc_.tst32(op0, to_gpr(op1));
            } else if (op1.is_imm_int()) {
                uint32_t n, immr, imms;
                if (AArch64Encoder::encode_logical_immediate(static_cast<uint32_t>(op1.imm_int), false, n, immr, imms)) {
                    enc_.tst32_imm(op0, static_cast<uint32_t>(op1.imm_int));
                } else {
                    enc_.mov32(GPR::X16, static_cast<uint32_t>(op1.imm_int));
                    enc_.tst32(op0, GPR::X16);
                }
            } else {
                enc_.ldr32(GPR::X16, ensure_accessible_mem(to_mem_address(op1)));
                enc_.tst32(op0, GPR::X16);
            }
            break;
        }

        case LirOpcode::Setcc:
            enc_.cset(to_gpr(inst.defs[0]), to_aarch64_cond(inst.condition));
            break;

        case LirOpcode::Madd:
        case LirOpcode::Madd32:
        case LirOpcode::Msub:
        case LirOpcode::Msub32: {
            GPR dst = to_gpr(inst.defs[0]);
            GPR s1 = to_gpr(inst.uses[0]);
            GPR s2 = to_gpr(inst.uses[1]);
            GPR acc = to_gpr(inst.uses[2]);
            switch (inst.opcode) {
                case LirOpcode::Madd:   enc_.madd(dst, s1, s2, acc); break;
                case LirOpcode::Madd32: enc_.madd32(dst, s1, s2, acc); break;
                case LirOpcode::Msub:   enc_.msub(dst, s1, s2, acc); break;
                case LirOpcode::Msub32: enc_.msub32(dst, s1, s2, acc); break;
                default: break;
            }
            break;
        }

        case LirOpcode::Csinc:
        case LirOpcode::Csneg:
        case LirOpcode::Csinv: {
            auto to_gpr_or_zero = [&](const LirOperand& op) -> GPR {
                return (op.is_imm_int() && op.imm_int == 0) ? GPR::XZR : to_gpr(op);
            };
            const Condition cond = to_aarch64_cond(inst.condition);
            const GPR dst = to_gpr(inst.defs[0]);
            const GPR true_src = to_gpr_or_zero(inst.uses[1]);
            const GPR false_src = to_gpr_or_zero(inst.uses[0]);
            const bool is32 = (inst.defs[0].size == 4);
            if (inst.opcode == LirOpcode::Csinc) {
                if (is32) enc_.csinc32(dst, true_src, false_src, cond);
                else enc_.csinc(dst, true_src, false_src, cond);
            } else if (inst.opcode == LirOpcode::Csneg) {
                if (is32) enc_.csneg32(dst, true_src, false_src, cond);
                else enc_.csneg(dst, true_src, false_src, cond);
            } else {
                if (is32) enc_.csinv32(dst, true_src, false_src, cond);
                else enc_.csinv(dst, true_src, false_src, cond);
            }
            break;
        }

        case LirOpcode::Cmovcc: {
            Condition cond = to_aarch64_cond(inst.condition);
            if (inst.defs[0].is_preg() && inst.defs[0].preg_val.is_xmm()) {
                FPR dst = to_fpr(inst.defs[0]);
                FPR false_src = (inst.uses.size() >= 2) ? to_fpr(inst.uses[0]) : dst;
                FPR src = to_fpr(inst.uses.back());
                if (inst.defs[0].size == 4) {
                    enc_.fcsel_s(dst, src, false_src, cond);
                } else {
                    enc_.fcsel(dst, src, false_src, cond);
                }
                break;
            }
            auto to_gpr_or_zero = [&](const LirOperand& op) -> GPR {
                return (op.is_imm_int() && op.imm_int == 0) ? GPR::XZR : to_gpr(op);
            };
            GPR dst = to_gpr(inst.defs[0]);
            GPR false_src = (inst.uses.size() >= 2) ? to_gpr_or_zero(inst.uses[0]) : dst;
            GPR src = to_gpr_or_zero(inst.uses.back());
            if (inst.defs[0].size == 4) {
                enc_.csel32(dst, src, false_src, cond);
            } else {
                enc_.csel(dst, src, false_src, cond);
            }
            break;
        }
        case LirOpcode::AtomicLoad:
        case LirOpcode::AtomicLoad32:
        case LirOpcode::AtomicStore:
        case LirOpcode::AtomicStore32:
        case LirOpcode::AtomicAdd:
        case LirOpcode::AtomicAdd32:
        case LirOpcode::AtomicSub:
        case LirOpcode::AtomicSub32:
        case LirOpcode::AtomicAnd:
        case LirOpcode::AtomicAnd32:
        case LirOpcode::AtomicOr:
        case LirOpcode::AtomicOr32:
        case LirOpcode::AtomicXor:
        case LirOpcode::AtomicXor32:
        case LirOpcode::AtomicXchg:
        case LirOpcode::AtomicXchg32:
        case LirOpcode::AtomicCmpxchg:
        case LirOpcode::AtomicCmpxchg32:
        case LirOpcode::CpuPause: {
            const LirOpcode op = inst.opcode;
            if (op == LirOpcode::CpuPause) {
                enc_.isb();
                return;
            }
            const bool is64 = (op == LirOpcode::AtomicLoad || op == LirOpcode::AtomicStore ||
                               op == LirOpcode::AtomicAdd || op == LirOpcode::AtomicSub ||
                               op == LirOpcode::AtomicAnd || op == LirOpcode::AtomicOr ||
                               op == LirOpcode::AtomicXor || op == LirOpcode::AtomicXchg ||
                               op == LirOpcode::AtomicCmpxchg);
            auto load_op = [&](const LirOperand& operand, GPR scratch, bool wide) -> GPR {
                if (operand.is_preg()) return to_gpr(operand);
                if (wide) enc_.ldr(scratch, ensure_accessible_mem(to_mem_address(operand)));
                else enc_.ldr32(scratch, ensure_accessible_mem(to_mem_address(operand)));
                return scratch;
            };
            auto store_dst = [&](const LirOperand& dst, GPR val, bool wide) {
                if (dst.is_preg()) {
                    GPR d = to_gpr(dst);
                    if (d != val) { if (wide) enc_.mov(d, val); else enc_.mov32(d, val); }
                } else {
                    if (wide) enc_.str(val, ensure_accessible_mem(to_mem_address(dst)));
                    else enc_.str32(val, ensure_accessible_mem(to_mem_address(dst)));
                }
            };
            const bool has_rmw_x9 =
                (op == LirOpcode::AtomicAdd || op == LirOpcode::AtomicAdd32 ||
                 op == LirOpcode::AtomicSub || op == LirOpcode::AtomicSub32 ||
                 op == LirOpcode::AtomicAnd || op == LirOpcode::AtomicAnd32 ||
                 op == LirOpcode::AtomicOr  || op == LirOpcode::AtomicOr32  ||
                 op == LirOpcode::AtomicXor || op == LirOpcode::AtomicXor32 ||
                 op == LirOpcode::AtomicXchg || op == LirOpcode::AtomicXchg32);
            const size_t ptr_idx = has_rmw_x9 ? 1u : 0u;
            GPR addr = load_op(inst.uses[ptr_idx], GPR::X16, true);
            if (addr != GPR::X16) { enc_.mov(GPR::X16, addr); addr = GPR::X16; }

            if (op == LirOpcode::AtomicLoad || op == LirOpcode::AtomicLoad32) {
                if (is64) enc_.ldar(GPR::X15, addr); else enc_.ldar32(GPR::X15, addr);
                store_dst(inst.defs[0], GPR::X15, is64);
                break;
            }
            if (op == LirOpcode::AtomicStore || op == LirOpcode::AtomicStore32) {
                GPR v = load_op(inst.uses[1], GPR::X15, is64);
                if (is64) enc_.stlr(v, addr); else enc_.stlr32(v, addr);
                break;
            }
            if (op == LirOpcode::AtomicCmpxchg || op == LirOpcode::AtomicCmpxchg32) {
                Label loop = buffer_.create_label();
                Label done = buffer_.create_label();
                buffer_.bind(loop);
                if (is64) enc_.ldaxr(GPR::X15, addr); else enc_.ldaxr32(GPR::X15, addr);
                GPR exp_r = load_op(inst.uses[1], GPR::X17, is64);
                if (is64) enc_.cmp(GPR::X15, exp_r); else enc_.cmp32(GPR::X15, exp_r);
                enc_.b(Condition::NE, done);
                if (inst.uses[2].is_preg()) {
                    GPR des_r = to_gpr(inst.uses[2]);
                    if (is64) enc_.stlxr(GPR::X17, des_r, addr);
                    else enc_.stlxr32(GPR::X17, des_r, addr);
                    enc_.cbnz32(GPR::X17, loop);
                } else {
                    if (is64) enc_.ldr(GPR::X15, ensure_accessible_mem(to_mem_address(inst.uses[2])));
                    else enc_.ldr32(GPR::X15, ensure_accessible_mem(to_mem_address(inst.uses[2])));
                    if (is64) enc_.stlxr(GPR::X17, GPR::X15, addr);
                    else enc_.stlxr32(GPR::X17, GPR::X15, addr);
                    enc_.cbnz32(GPR::X17, loop);
                    GPR e2 = load_op(inst.uses[1], GPR::X15, is64);
                    if (e2 != GPR::X15) { if (is64) enc_.mov(GPR::X15, e2); else enc_.mov32(GPR::X15, e2); }
                }
                buffer_.bind(done);
                store_dst(inst.defs[0], GPR::X15, is64);
                break;
            }
            // Add / Sub / And / Or / Xor / Xchg via LL/SC loop:
            // X16 = addr, X15 = old, X9 = new (reserved by ISel), X17 = status / rhs spill.
            Label loop = buffer_.create_label();
            buffer_.bind(loop);
            if (is64) enc_.ldaxr(GPR::X15, addr); else enc_.ldaxr32(GPR::X15, addr);
            GPR rhs = load_op(inst.uses[ptr_idx + 1], GPR::X17, is64);
            if (op == LirOpcode::AtomicAdd || op == LirOpcode::AtomicAdd32) {
                if (is64) enc_.add(GPR::X9, GPR::X15, rhs); else enc_.add32(GPR::X9, GPR::X15, rhs);
            } else if (op == LirOpcode::AtomicSub || op == LirOpcode::AtomicSub32) {
                if (is64) enc_.sub(GPR::X9, GPR::X15, rhs); else enc_.sub32(GPR::X9, GPR::X15, rhs);
            } else if (op == LirOpcode::AtomicAnd || op == LirOpcode::AtomicAnd32) {
                if (is64) enc_.and_(GPR::X9, GPR::X15, rhs); else enc_.and32(GPR::X9, GPR::X15, rhs);
            } else if (op == LirOpcode::AtomicOr || op == LirOpcode::AtomicOr32) {
                if (is64) enc_.orr(GPR::X9, GPR::X15, rhs); else enc_.orr32(GPR::X9, GPR::X15, rhs);
            } else if (op == LirOpcode::AtomicXor || op == LirOpcode::AtomicXor32) {
                if (is64) enc_.eor(GPR::X9, GPR::X15, rhs); else enc_.eor32(GPR::X9, GPR::X15, rhs);
            } else {
                if (is64) enc_.mov(GPR::X9, rhs); else enc_.mov32(GPR::X9, rhs);
            }
            if (is64) enc_.stlxr(GPR::X17, GPR::X9, addr); else enc_.stlxr32(GPR::X17, GPR::X9, addr);
            enc_.cbnz32(GPR::X17, loop);
            store_dst(inst.defs[0], GPR::X15, is64);
            break;
        }

        default:
            throw_unsupported("aarch64 emit (alu)", to_string(inst.opcode));
    }
}


} // namespace brass::aarch64
