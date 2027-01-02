#include <brass/codegen/emit_context.hpp>
#include <brass/codegen/unsupported_operation.hpp>
#include <stdexcept>

namespace brass::codegen {

using namespace brass::x64;

void EmitContext::emit_mov_instruction(const LirInst& inst) {
    switch (inst.opcode) {
        case LirOpcode::Mov: {
            const auto& dst = inst.defs[0];
            const auto& src = inst.uses[0];

            if (dst.is_preg() && src.is_preg() && dst.preg_val == src.preg_val) {
                return; // Skip self-moves
            }

            if (dst.is_preg()) {
                GPR dst_gpr = dst.preg_val.as_gpr();
                if (src.is_preg()) {
                    enc_.mov(dst_gpr, src.preg_val.as_gpr());
                } else if (src.is_imm_int()) {
                    if (!mov_pinned_constant(dst_gpr, src.imm_int)) {
                        if (src.imm_int < INT32_MIN || src.imm_int > static_cast<int64_t>(UINT32_MAX)) {
                            if (emitting_cold_) stats_.cold_movabs++;
                            else stats_.hot_movabs++;
                        }
                        enc_.mov(dst_gpr, src.imm_int);
                    }
                } else {
                    enc_.mov(dst_gpr, to_mem_address(src));
                }
            } else if (dst.is_mem() && (dst.size == 1 || dst.size == 2)) {
                // An i8 / i16 store writes exactly its width (never the
                // register's full 8 bytes over the neighbouring bytes).
                MemAddress dst_mem = to_mem_address(dst);
                GPR s = GPR::R11;
                if (src.is_preg()) {
                    s = src.preg_val.as_gpr();
                } else if (src.is_imm_int()) {
                    if (dst.size == 1) enc_.mov8(dst_mem, static_cast<uint8_t>(src.imm_int));
                    else enc_.mov16(dst_mem, static_cast<uint16_t>(src.imm_int));
                    break;
                } else {
                    enc_.mov(GPR::R11, to_mem_address(src));
                }
                if (dst.size == 1) enc_.mov8(dst_mem, s);
                else enc_.mov16(dst_mem, s);
            } else {
                MemAddress dst_mem = to_mem_address(dst);
                if (src.is_preg()) {
                    enc_.mov(dst_mem, src.preg_val.as_gpr());
                } else if (src.is_imm_int()) {
                    enc_.mov(dst_mem, static_cast<int32_t>(src.imm_int));
                } else {
                    enc_.mov(GPR::R11, to_mem_address(src));
                    enc_.mov(dst_mem, GPR::R11);
                }
            }
            break;
        }
        case LirOpcode::Mov32: {
            const auto& dst = inst.defs[0];
            const auto& src = inst.uses[0];

            // A self mov32 is kept: it zeroes the register's upper half.

            if (inst.is_patchable && dst.is_preg() && src.is_imm_int()) {
                GPR dst_gpr = dst.preg_val.as_gpr();
                size_t imm_off = (static_cast<uint8_t>(dst_gpr) >= 8) ? 2 : 1;
                size_t pad = runtime::compute_cache_line_padding(buffer_.size(), imm_off, 4);
                if (pad > 0) {
                    buffer_.emit_nops(pad);
                }
                size_t site_start = buffer_.size();
                enc_.mov32(dst_gpr, static_cast<uint32_t>(src.imm_int));
                patch_sites_.emplace_back(
                    inst.patch_symbol,
                    runtime::PatchKind::Const32,
                    site_start,
                    imm_off,
                    buffer_.size() - site_start,
                    src.imm_int
                );
                break;
            }

            if (dst.is_preg()) {
                GPR dst_gpr = dst.preg_val.as_gpr();
                if (src.is_preg()) {
                    enc_.mov32(dst_gpr, src.preg_val.as_gpr());
                } else if (src.is_imm_int()) {
                    enc_.mov32(dst_gpr, static_cast<uint32_t>(src.imm_int));
                } else {
                    enc_.mov32(dst_gpr, to_mem_address(src));
                }
            } else {
                if (dst.is_mem() && (dst.size == 1 || dst.size == 2)) {
                    throw std::logic_error("x64 emission: mov32 into a " + std::to_string(dst.size) +
                                           "-byte memory operand in " + fn_.name);
                }
                MemAddress dst_mem = to_mem_address(dst);
                if (src.is_preg()) {
                    enc_.mov32(dst_mem, src.preg_val.as_gpr());
                } else if (src.is_imm_int()) {
                    enc_.mov32(dst_mem, static_cast<int32_t>(src.imm_int));
                } else {
                    enc_.mov32(GPR::R11, to_mem_address(src));
                    enc_.mov32(dst_mem, GPR::R11);
                }
            }
            break;
        }
        case LirOpcode::Movabs: {
            GPR dst_gpr = inst.defs[0].preg_val.as_gpr();
            if (inst.uses[0].is_symbol()) {
                // A symbol's address is never an absolute word in the code:
                // a `movabs` would be a relocation inside .text, which
                // dyld refuses and ld.so takes only under DT_TEXTREL. The
                // GOT load is position independent for every symbol;
                // whether the symbol is defined in this module (an
                // embedder may define its data symbols after brass has
                // emitted the code that names them) is settled where the object is
                // placed, which relaxes the defined ones to a `lea`.
                enc_.mov_got(dst_gpr, std::string(inst.uses[0].symbol_name));
            } else if (inst.is_patchable) {
                size_t imm_off = 2;
                size_t pad = runtime::compute_cache_line_padding(buffer_.size(), imm_off, 8);
                if (pad > 0) {
                    buffer_.emit_nops(pad);
                }
                size_t site_start = buffer_.size();
                if (emitting_cold_) stats_.cold_movabs++;
                else stats_.hot_movabs++;
                enc_.movabs(dst_gpr, static_cast<uint64_t>(inst.uses[0].imm_int));
                patch_sites_.emplace_back(
                    inst.patch_symbol,
                    runtime::PatchKind::Const64,
                    site_start,
                    imm_off,
                    buffer_.size() - site_start,
                    inst.uses[0].imm_int
                );
            } else {
                // Its shortest encoding: a 32-bit or sign-extended move where
                // the value has one (`0xffffffff` was a 10-byte movabs), else
                // a read of the copy the host keeps at the pinned register.
                if (!mov_pinned_constant(dst_gpr, inst.uses[0].imm_int)) {
                    if (inst.uses[0].imm_int < INT32_MIN ||
                        inst.uses[0].imm_int > static_cast<int64_t>(UINT32_MAX)) {
                        if (emitting_cold_) stats_.cold_movabs++;
                        else stats_.hot_movabs++;
                    }
                    enc_.mov(dst_gpr, inst.uses[0].imm_int);
                }
            }
            break;
        }
        case LirOpcode::Movsxd: {
            GPR dst_gpr = inst.defs[0].preg_val.as_gpr();
            if (inst.uses[0].is_preg()) {
                enc_.movsxd(dst_gpr, inst.uses[0].preg_val.as_gpr());
            } else {
                enc_.movsxd(dst_gpr, to_mem_address(inst.uses[0]));
            }
            break;
        }
        case LirOpcode::Movzx8: {
            GPR dst_gpr = inst.defs[0].preg_val.as_gpr();
            if (inst.uses[0].is_preg()) {
                enc_.movzx8(dst_gpr, inst.uses[0].preg_val.as_gpr());
            } else {
                enc_.movzx8(dst_gpr, to_mem_address(inst.uses[0]));
            }
            break;
        }
        case LirOpcode::Movzx16: {
            GPR dst_gpr = inst.defs[0].preg_val.as_gpr();
            if (inst.uses[0].is_preg()) {
                enc_.movzx16(dst_gpr, inst.uses[0].preg_val.as_gpr());
            } else {
                enc_.movzx16(dst_gpr, to_mem_address(inst.uses[0]));
            }
            break;
        }
        case LirOpcode::Movsx8: {
            GPR dst_gpr = inst.defs[0].preg_val.as_gpr();
            if (inst.uses[0].is_preg()) {
                enc_.movsx8(dst_gpr, inst.uses[0].preg_val.as_gpr());
            } else {
                enc_.movsx8(dst_gpr, to_mem_address(inst.uses[0]));
            }
            break;
        }
        case LirOpcode::Movsx16: {
            GPR dst_gpr = inst.defs[0].preg_val.as_gpr();
            if (inst.uses[0].is_preg()) {
                enc_.movsx16(dst_gpr, inst.uses[0].preg_val.as_gpr());
            } else {
                enc_.movsx16(dst_gpr, to_mem_address(inst.uses[0]));
            }
            break;
        }
        default:
            throw_unsupported("x64 emit (mov)", to_string(inst.opcode));
    }
}

void EmitContext::emit_alu_instruction(const LirInst& inst) {
    switch (inst.opcode) {
        case LirOpcode::Add: {
            GPR dst = to_gpr(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_preg()) enc_.add(dst, to_gpr(src));
            else if (src.is_imm_int()) enc_.add(dst, static_cast<int32_t>(src.imm_int));
            else enc_.add(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Add32: {
            GPR dst = to_gpr(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_preg()) enc_.add32(dst, to_gpr(src));
            else if (src.is_imm_int()) enc_.add32(dst, static_cast<int32_t>(src.imm_int));
            else enc_.add32(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Sub: {
            GPR dst = to_gpr(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_preg()) enc_.sub(dst, to_gpr(src));
            else if (src.is_imm_int()) enc_.sub(dst, static_cast<int32_t>(src.imm_int));
            else enc_.sub(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Sub32: {
            GPR dst = to_gpr(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_preg()) enc_.sub32(dst, to_gpr(src));
            else if (src.is_imm_int()) enc_.sub32(dst, static_cast<int32_t>(src.imm_int));
            else enc_.sub32(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Imul: {
            GPR dst = to_gpr(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_preg()) enc_.imul(dst, to_gpr(src));
            else if (src.is_imm_int()) {
                if (inst.uses.size() >= 2 && inst.uses[0].is_preg() && inst.uses[0].preg_val != inst.defs[0].preg_val) {
                    enc_.imul(dst, to_gpr(inst.uses[0]), static_cast<int32_t>(src.imm_int));
                } else {
                    enc_.imul(dst, static_cast<int32_t>(src.imm_int));
                }
            } else enc_.imul(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Imul32: {
            GPR dst = to_gpr(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_preg()) enc_.imul32(dst, to_gpr(src));
            else if (src.is_imm_int()) {
                if (inst.uses.size() >= 2 && inst.uses[0].is_preg() && inst.uses[0].preg_val != inst.defs[0].preg_val) {
                    enc_.imul32(dst, to_gpr(inst.uses[0]), static_cast<int32_t>(src.imm_int));
                } else {
                    enc_.imul32(dst, static_cast<int32_t>(src.imm_int));
                }
            } else enc_.imul32(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Smulh:
        case LirOpcode::Umulh: {
            // One-operand imul / mul: RDX:RAX = RAX * src (x64_isel_shift_div.cpp
            // fixes RAX / RDX as the operands and both defs). Any other
            // shape, such as AArch64's three-register smulh/umulh, has no x64
            // encoding: a compile error, not a wrong multiply.
            if (inst.defs.size() != 2 || inst.uses.size() != 2 || !inst.defs[0].is_preg() ||
                !inst.defs[1].is_preg() || !inst.uses[0].is_preg() || to_gpr(inst.defs[0]) != GPR::RAX ||
                to_gpr(inst.defs[1]) != GPR::RDX || to_gpr(inst.uses[0]) != GPR::RAX) {
                throw_unsupported("x64 emit", to_string(inst.opcode));
            }
            const auto& src = inst.uses.back();
            if (inst.opcode == LirOpcode::Smulh) {
                if (src.is_preg()) enc_.imul(to_gpr(src));
                else enc_.imul(to_mem_address(src));
            } else {
                if (src.is_preg()) enc_.mul(to_gpr(src));
                else enc_.mul(to_mem_address(src));
            }
            break;
        }
        case LirOpcode::Idiv:
            if (inst.uses.back().is_preg()) enc_.idiv_wrapping(to_gpr(inst.uses.back()));
            else enc_.idiv_wrapping(to_mem_address(inst.uses.back()));
            break;
        case LirOpcode::Idiv32:
            if (inst.uses.back().is_preg()) enc_.idiv32_wrapping(to_gpr(inst.uses.back()));
            else enc_.idiv32_wrapping(to_mem_address(inst.uses.back()));
            break;
        case LirOpcode::Div:
            if (inst.uses.back().is_preg()) enc_.div(to_gpr(inst.uses.back()));
            else enc_.div(to_mem_address(inst.uses.back()));
            break;
        case LirOpcode::Div32:
            if (inst.uses.back().is_preg()) enc_.div32(to_gpr(inst.uses.back()));
            else enc_.div32(to_mem_address(inst.uses.back()));
            break;
        case LirOpcode::Cdq: enc_.cdq(); break;
        case LirOpcode::Cqo: enc_.cqo(); break;
        case LirOpcode::And: {
            GPR dst = to_gpr(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_preg()) enc_.and_(dst, to_gpr(src));
            else if (src.is_imm_int()) enc_.and_(dst, static_cast<int32_t>(src.imm_int));
            else enc_.and_(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::And32: {
            GPR dst = to_gpr(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_preg()) enc_.and32(dst, to_gpr(src));
            else if (src.is_imm_int()) enc_.and32(dst, static_cast<int32_t>(src.imm_int));
            else enc_.and32(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Or: {
            GPR dst = to_gpr(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_preg()) enc_.or_(dst, to_gpr(src));
            else if (src.is_imm_int()) enc_.or_(dst, static_cast<int32_t>(src.imm_int));
            else enc_.or_(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Or32: {
            GPR dst = to_gpr(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_preg()) enc_.or32(dst, to_gpr(src));
            else if (src.is_imm_int()) enc_.or32(dst, static_cast<int32_t>(src.imm_int));
            else enc_.or32(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Xor: {
            GPR dst = to_gpr(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_preg()) enc_.xor_(dst, to_gpr(src));
            else if (src.is_imm_int()) enc_.xor_(dst, static_cast<int32_t>(src.imm_int));
            else enc_.xor_(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Xor32: {
            GPR dst = to_gpr(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_preg()) enc_.xor32(dst, to_gpr(src));
            else if (src.is_imm_int()) enc_.xor32(dst, static_cast<int32_t>(src.imm_int));
            else enc_.xor32(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Not: enc_.not_(to_gpr(inst.defs[0])); break;
        case LirOpcode::Not32: enc_.not32(to_gpr(inst.defs[0])); break;
        case LirOpcode::Neg: enc_.neg(to_gpr(inst.defs[0])); break;
        case LirOpcode::Neg32: enc_.neg32(to_gpr(inst.defs[0])); break;
        case LirOpcode::Shl: {
            GPR dst = to_gpr(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_imm_int()) enc_.shl(dst, static_cast<uint8_t>(src.imm_int));
            else enc_.shl(dst);
            break;
        }
        case LirOpcode::Shl32: {
            GPR dst = to_gpr(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_imm_int()) enc_.shl32(dst, static_cast<uint8_t>(src.imm_int));
            else enc_.shl32(dst);
            break;
        }
        case LirOpcode::Shr: {
            GPR dst = to_gpr(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_imm_int()) enc_.shr(dst, static_cast<uint8_t>(src.imm_int));
            else enc_.shr(dst);
            break;
        }
        case LirOpcode::Shr32: {
            GPR dst = to_gpr(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_imm_int()) enc_.shr32(dst, static_cast<uint8_t>(src.imm_int));
            else enc_.shr32(dst);
            break;
        }
        case LirOpcode::Sar: {
            GPR dst = to_gpr(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_imm_int()) enc_.sar(dst, static_cast<uint8_t>(src.imm_int));
            else enc_.sar(dst);
            break;
        }
        case LirOpcode::Sar32: {
            GPR dst = to_gpr(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_imm_int()) enc_.sar32(dst, static_cast<uint8_t>(src.imm_int));
            else enc_.sar32(dst);
            break;
        }
        case LirOpcode::Ror: {
            GPR dst = to_gpr(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_imm_int()) enc_.ror(dst, static_cast<uint8_t>(src.imm_int));
            else enc_.ror(dst);
            break;
        }
        case LirOpcode::Ror32: {
            GPR dst = to_gpr(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_imm_int()) enc_.ror32(dst, static_cast<uint8_t>(src.imm_int));
            else enc_.ror32(dst);
            break;
        }
        case LirOpcode::Shrd:
            enc_.shrd(to_gpr(inst.defs[0]), to_gpr(inst.uses[1]), static_cast<uint8_t>(inst.uses[2].imm_int));
            break;
        case LirOpcode::Shrd32:
            enc_.shrd32(to_gpr(inst.defs[0]), to_gpr(inst.uses[1]), static_cast<uint8_t>(inst.uses[2].imm_int));
            break;
        case LirOpcode::Popcnt: enc_.popcnt(to_gpr(inst.defs[0]), to_gpr(inst.uses[0])); break;
        case LirOpcode::Popcnt32: enc_.popcnt32(to_gpr(inst.defs[0]), to_gpr(inst.uses[0])); break;
        case LirOpcode::Lzcnt: enc_.lzcnt(to_gpr(inst.defs[0]), to_gpr(inst.uses[0])); break;
        case LirOpcode::Lzcnt32: enc_.lzcnt32(to_gpr(inst.defs[0]), to_gpr(inst.uses[0])); break;
        case LirOpcode::Tzcnt: enc_.tzcnt(to_gpr(inst.defs[0]), to_gpr(inst.uses[0])); break;
        case LirOpcode::Tzcnt32: enc_.tzcnt32(to_gpr(inst.defs[0]), to_gpr(inst.uses[0])); break;
        case LirOpcode::Bsr: enc_.bsr(to_gpr(inst.defs[0]), to_gpr(inst.uses[0])); break;
        case LirOpcode::Bsr32: enc_.bsr32(to_gpr(inst.defs[0]), to_gpr(inst.uses[0])); break;
        case LirOpcode::Bsf: enc_.bsf(to_gpr(inst.defs[0]), to_gpr(inst.uses[0])); break;
        case LirOpcode::Bsf32: enc_.bsf32(to_gpr(inst.defs[0]), to_gpr(inst.uses[0])); break;
        case LirOpcode::Cmp: {
            if (inst.uses[0].is_mem()) {
                enc_.cmp(to_mem_address(inst.uses[0]), static_cast<int32_t>(inst.uses[1].imm_int));
                break;
            }
            GPR op0 = to_gpr(inst.uses[0]);
            const auto& op1 = inst.uses[1];
            if (op1.is_preg()) enc_.cmp(op0, to_gpr(op1));
            else if (op1.is_imm_int()) enc_.cmp(op0, static_cast<int32_t>(op1.imm_int));
            else enc_.cmp(op0, to_mem_address(op1));
            break;
        }
        case LirOpcode::Cmp32: {
            if (inst.uses[0].is_mem()) {
                enc_.cmp32(to_mem_address(inst.uses[0]), static_cast<int32_t>(inst.uses[1].imm_int));
                break;
            }
            GPR op0 = to_gpr(inst.uses[0]);
            const auto& op1 = inst.uses[1];
            if (op1.is_preg()) enc_.cmp32(op0, to_gpr(op1));
            else if (op1.is_imm_int()) enc_.cmp32(op0, static_cast<int32_t>(op1.imm_int));
            else enc_.cmp32(op0, to_mem_address(op1));
            break;
        }
        case LirOpcode::Test: {
            GPR op0 = to_gpr(inst.uses[0]);
            const auto& op1 = inst.uses[1];
            if (op1.is_preg()) enc_.test(op0, to_gpr(op1));
            else if (op1.is_imm_int()) enc_.test(op0, static_cast<int32_t>(op1.imm_int));
            break;
        }
        case LirOpcode::Test32: {
            GPR op0 = to_gpr(inst.uses[0]);
            const auto& op1 = inst.uses[1];
            if (op1.is_preg()) enc_.test32(op0, to_gpr(op1));
            else if (op1.is_imm_int()) enc_.test32(op0, static_cast<int32_t>(op1.imm_int));
            break;
        }
        case LirOpcode::Setcc:
            enc_.setcc(inst.condition, to_gpr(inst.defs[0]));
            break;
        case LirOpcode::Cmovcc: {
            GPR dst = to_gpr(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (inst.defs[0].size == 4) {
                if (src.is_preg()) enc_.cmovcc32(inst.condition, dst, to_gpr(src));
                else enc_.cmovcc32(inst.condition, dst, to_mem_address(src));
            } else if (src.is_preg()) {
                enc_.cmovcc(inst.condition, dst, to_gpr(src));
            } else {
                enc_.cmovcc(inst.condition, dst, to_mem_address(src));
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
                enc_.pause();
                return;
            }
            const bool is64 = (op == LirOpcode::AtomicLoad || op == LirOpcode::AtomicStore ||
                               op == LirOpcode::AtomicAdd || op == LirOpcode::AtomicSub ||
                               op == LirOpcode::AtomicAnd || op == LirOpcode::AtomicOr ||
                               op == LirOpcode::AtomicXor || op == LirOpcode::AtomicXchg ||
                               op == LirOpcode::AtomicCmpxchg);
            auto load_to = [&](const LirOperand& operand, GPR scratch, bool wide) -> GPR {
                if (operand.is_preg()) return to_gpr(operand);
                if (wide) enc_.mov(scratch, to_mem_address(operand));
                else enc_.mov32(scratch, to_mem_address(operand));
                return scratch;
            };
            auto move_into = [&](GPR dst, const LirOperand& src, bool wide) {
                if (src.is_preg()) {
                    GPR s = to_gpr(src);
                    if (s != dst) { if (wide) enc_.mov(dst, s); else enc_.mov32(dst, s); }
                } else {
                    if (wide) enc_.mov(dst, to_mem_address(src));
                    else enc_.mov32(dst, to_mem_address(src));
                }
            };
            auto store_from = [&](const LirOperand& dst, GPR src, bool wide) {
                if (dst.is_preg()) {
                    GPR d = to_gpr(dst);
                    if (d != src) { if (wide) enc_.mov(d, src); else enc_.mov32(d, src); }
                } else {
                    if (wide) enc_.mov(to_mem_address(dst), src);
                    else enc_.mov32(to_mem_address(dst), src);
                }
            };
            if (op == LirOpcode::AtomicLoad || op == LirOpcode::AtomicLoad32) {
                GPR p = load_to(inst.uses[0], GPR::R10, true);
                MemAddress m = MemAddress::base_disp(p, 0);
                if (inst.defs[0].is_preg()) {
                    if (is64) enc_.mov(to_gpr(inst.defs[0]), m);
                    else enc_.mov32(to_gpr(inst.defs[0]), m);
                } else {
                    if (is64) enc_.mov(GPR::R11, m); else enc_.mov32(GPR::R11, m);
                    store_from(inst.defs[0], GPR::R11, is64);
                }
                break;
            }
            if (op == LirOpcode::AtomicStore || op == LirOpcode::AtomicStore32) {
                GPR p = load_to(inst.uses[0], GPR::R10, true);
                move_into(GPR::R11, inst.uses[1], is64);
                if (is64) enc_.xchg(MemAddress::base_disp(p, 0), GPR::R11);
                else enc_.xchg32(MemAddress::base_disp(p, 0), GPR::R11);
                break;
            }
            if (op == LirOpcode::AtomicAdd || op == LirOpcode::AtomicAdd32 ||
                op == LirOpcode::AtomicSub || op == LirOpcode::AtomicSub32 ||
                op == LirOpcode::AtomicXchg || op == LirOpcode::AtomicXchg32) {
                GPR p = load_to(inst.uses[0], GPR::R10, true);
                move_into(GPR::R11, inst.uses[1], is64);
                if (op == LirOpcode::AtomicSub || op == LirOpcode::AtomicSub32) {
                    if (is64) enc_.neg(GPR::R11); else enc_.neg32(GPR::R11);
                }
                MemAddress m = MemAddress::base_disp(p, 0);
                if (op == LirOpcode::AtomicXchg || op == LirOpcode::AtomicXchg32) {
                    if (is64) enc_.xchg(m, GPR::R11); else enc_.xchg32(m, GPR::R11);
                } else {
                    if (is64) enc_.lock_xadd(m, GPR::R11); else enc_.lock_xadd32(m, GPR::R11);
                }
                store_from(inst.defs[0], GPR::R11, is64);
                break;
            }
            if (op == LirOpcode::AtomicCmpxchg || op == LirOpcode::AtomicCmpxchg32) {
                GPR p = load_to(inst.uses[1], GPR::R10, true);
                GPR d = load_to(inst.uses[2], GPR::R11, is64);
                MemAddress m = MemAddress::base_disp(p, 0);
                if (is64) enc_.lock_cmpxchg(m, d); else enc_.lock_cmpxchg32(m, d);
                break;
            }
            // AtomicAnd / AtomicOr / AtomicXor: CAS loop with old value in RAX.
            GPR p = load_to(inst.uses[1], GPR::R10, true);
            MemAddress m = MemAddress::base_disp(p, 0);
            if (is64) enc_.mov(GPR::RAX, m); else enc_.mov32(GPR::RAX, m);
            Label loop = buffer_.create_label();
            buffer_.bind(loop);
            if (is64) enc_.mov(GPR::R11, GPR::RAX); else enc_.mov32(GPR::R11, GPR::RAX);
            const auto& rhs = inst.uses[2];
            const bool is_and = (op == LirOpcode::AtomicAnd || op == LirOpcode::AtomicAnd32);
            const bool is_or  = (op == LirOpcode::AtomicOr  || op == LirOpcode::AtomicOr32);
            if (rhs.is_preg()) {
                GPR r = to_gpr(rhs);
                if (is_and) { if (is64) enc_.and_(GPR::R11, r); else enc_.and32(GPR::R11, r); }
                else if (is_or) { if (is64) enc_.or_(GPR::R11, r); else enc_.or32(GPR::R11, r); }
                else { if (is64) enc_.xor_(GPR::R11, r); else enc_.xor32(GPR::R11, r); }
            } else {
                MemAddress rm = to_mem_address(rhs);
                if (is_and) { if (is64) enc_.and_(GPR::R11, rm); else enc_.and32(GPR::R11, rm); }
                else if (is_or) { if (is64) enc_.or_(GPR::R11, rm); else enc_.or32(GPR::R11, rm); }
                else { if (is64) enc_.xor_(GPR::R11, rm); else enc_.xor32(GPR::R11, rm); }
            }
            if (is64) enc_.lock_cmpxchg(m, GPR::R11); else enc_.lock_cmpxchg32(m, GPR::R11);
            enc_.jne_short(loop);
            break;
        }
        default:
            throw_unsupported("x64 emit (alu)", to_string(inst.opcode));
    }
}

} // namespace brass::codegen
