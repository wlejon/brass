#include <brass/codegen/emit_context.hpp>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>

namespace brass::codegen {

using namespace brass::x64;

// The first source of a scalar Addsd-family instruction when it is not the
// destination: the three-operand form the isel emits under
// LirFunction::x64_avx. Anything else (the first use is the def, or there is
// no separate first use) is two-address and goes out as legacy SSE. A
// register first use other than the def without x64_avx is a lowering bug:
// legacy SSE would compute def op src, silently dropping that operand.
std::optional<XMM> EmitContext::three_operand_src1(const LirInst& inst) const {
    if (inst.uses.size() < 2) return std::nullopt;
    const LirOperand& a = inst.uses[0];
    const LirOperand& d = inst.defs[0];
    if (!a.is_preg()) {
        throw std::logic_error("x64 emit: the first source of `" + to_string(inst) + "` is not a register");
    }
    if (d.is_preg() && a.preg_val == d.preg_val) return std::nullopt;
    if (!fn_.x64_avx) {
        throw std::logic_error("x64 emit: `" + to_string(inst) + "` names a first source other than its "
                               "destination in a function compiled without AVX");
    }
    return a.preg_val.as_xmm();
}

void EmitContext::emit_sse_instruction(const LirInst& inst) {
    switch (inst.opcode) {
        case LirOpcode::Movsd: {
            const auto& dst = inst.defs[0];
            const auto& src = inst.uses[0];
            if (dst.is_preg() && src.is_preg() && dst.preg_val == src.preg_val) {
                return; // Skip self-moves
            }
            if (src.is_imm_float()) {
                uint64_t bits = 0;
                std::memcpy(&bits, &src.imm_float, sizeof(bits));
                if (dst.is_preg()) {
                    enc_.movsd(dst.preg_val.as_xmm(), pool_u64(bits));
                } else {
                    enc_.movsd(XMM::XMM15, pool_u64(bits));
                    enc_.movsd(to_mem_address(dst), XMM::XMM15);
                }
                break;
            }
            if (dst.is_preg()) {
                XMM dst_x = dst.preg_val.as_xmm();
                // A scalar copy (one use) goes out as movaps: movsd xmm, xmm
                // merges into dst's upper lane, so it waits on dst's last
                // writer and is not eliminated at rename, a cycle added to
                // every loop-carried f64 moved between registers. The merge
                // form (lane-0 insert) names dst as a second use and keeps
                // movsd.
                if (src.is_preg() && inst.uses.size() == 1) enc_.movaps(dst_x, src.preg_val.as_xmm());
                else if (src.is_preg()) enc_.movsd(dst_x, src.preg_val.as_xmm());
                else enc_.movsd(dst_x, to_mem_address(src));
            } else {
                MemAddress dst_mem = to_mem_address(dst);
                if (src.is_preg()) enc_.movsd(dst_mem, src.preg_val.as_xmm());
                else {
                    enc_.movsd(XMM::XMM15, to_mem_address(src));
                    enc_.movsd(dst_mem, XMM::XMM15);
                }
            }
            break;
        }
        case LirOpcode::Movss: {
            const auto& dst = inst.defs[0];
            const auto& src = inst.uses[0];
            if (dst.is_preg() && src.is_preg() && dst.preg_val == src.preg_val) {
                return; // Skip self-moves
            }
            if (src.is_imm_float()) {
                float fval = static_cast<float>(src.imm_float);
                uint32_t bits = 0;
                std::memcpy(&bits, &fval, sizeof(bits));
                if (dst.is_preg()) {
                    enc_.movss(dst.preg_val.as_xmm(), pool_u32(bits));
                } else {
                    enc_.movss(XMM::XMM15, pool_u32(bits));
                    enc_.movss(to_mem_address(dst), XMM::XMM15);
                }
                break;
            }
            if (dst.is_preg()) {
                XMM dst_x = dst.preg_val.as_xmm();
                // As for Movsd: a scalar copy is a full-register movaps.
                if (src.is_preg() && inst.uses.size() == 1) enc_.movaps(dst_x, src.preg_val.as_xmm());
                else if (src.is_preg()) enc_.movss(dst_x, src.preg_val.as_xmm());
                else enc_.movss(dst_x, to_mem_address(src));
            } else {
                MemAddress dst_mem = to_mem_address(dst);
                if (src.is_preg()) enc_.movss(dst_mem, src.preg_val.as_xmm());
                else {
                    enc_.movss(XMM::XMM15, to_mem_address(src));
                    enc_.movss(dst_mem, XMM::XMM15);
                }
            }
            break;
        }
        case LirOpcode::Movq_xg: enc_.movq(to_xmm(inst.defs[0]), to_gpr(inst.uses[0])); break;
        case LirOpcode::Movq_gx: enc_.movq(to_gpr(inst.defs[0]), to_xmm(inst.uses[0])); break;
        case LirOpcode::Addsd: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (const auto src1 = three_operand_src1(inst)) {
                if (src.is_preg()) enc_.vaddsd(dst, *src1, to_xmm(src));
                else enc_.vaddsd(dst, *src1, to_mem_address(src));
            } else if (src.is_preg()) enc_.addsd(dst, to_xmm(src));
            else enc_.addsd(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Addss: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (const auto src1 = three_operand_src1(inst)) {
                if (src.is_preg()) enc_.vaddss(dst, *src1, to_xmm(src));
                else enc_.vaddss(dst, *src1, to_mem_address(src));
            } else if (src.is_preg()) enc_.addss(dst, to_xmm(src));
            else enc_.addss(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Subsd: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (const auto src1 = three_operand_src1(inst)) {
                if (src.is_preg()) enc_.vsubsd(dst, *src1, to_xmm(src));
                else enc_.vsubsd(dst, *src1, to_mem_address(src));
            } else if (src.is_preg()) enc_.subsd(dst, to_xmm(src));
            else enc_.subsd(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Subss: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (const auto src1 = three_operand_src1(inst)) {
                if (src.is_preg()) enc_.vsubss(dst, *src1, to_xmm(src));
                else enc_.vsubss(dst, *src1, to_mem_address(src));
            } else if (src.is_preg()) enc_.subss(dst, to_xmm(src));
            else enc_.subss(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Mulsd: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (const auto src1 = three_operand_src1(inst)) {
                if (src.is_preg()) enc_.vmulsd(dst, *src1, to_xmm(src));
                else enc_.vmulsd(dst, *src1, to_mem_address(src));
            } else if (src.is_preg()) enc_.mulsd(dst, to_xmm(src));
            else enc_.mulsd(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Mulss: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (const auto src1 = three_operand_src1(inst)) {
                if (src.is_preg()) enc_.vmulss(dst, *src1, to_xmm(src));
                else enc_.vmulss(dst, *src1, to_mem_address(src));
            } else if (src.is_preg()) enc_.mulss(dst, to_xmm(src));
            else enc_.mulss(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Divsd: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (const auto src1 = three_operand_src1(inst)) {
                if (src.is_preg()) enc_.vdivsd(dst, *src1, to_xmm(src));
                else enc_.vdivsd(dst, *src1, to_mem_address(src));
            } else if (src.is_preg()) enc_.divsd(dst, to_xmm(src));
            else enc_.divsd(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Divss: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (const auto src1 = three_operand_src1(inst)) {
                if (src.is_preg()) enc_.vdivss(dst, *src1, to_xmm(src));
                else enc_.vdivss(dst, *src1, to_mem_address(src));
            } else if (src.is_preg()) enc_.divss(dst, to_xmm(src));
            else enc_.divss(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Sqrtsd: {
            const auto& src = inst.uses.back();
            if (src.is_preg()) enc_.sqrtsd(to_xmm(inst.defs[0]), to_xmm(src));
            else enc_.sqrtsd(to_xmm(inst.defs[0]), to_mem_address(src));
            break;
        }
        case LirOpcode::Sqrtss: {
            const auto& src = inst.uses.back();
            if (src.is_preg()) enc_.sqrtss(to_xmm(inst.defs[0]), to_xmm(src));
            else enc_.sqrtss(to_xmm(inst.defs[0]), to_mem_address(src));
            break;
        }
        case LirOpcode::Ucomisd:
            if (inst.uses[1].is_mem() || inst.uses[1].is_spill_slot()) enc_.ucomisd(to_xmm(inst.uses[0]), to_mem_address(inst.uses[1]));
            else enc_.ucomisd(to_xmm(inst.uses[0]), to_xmm(inst.uses[1]));
            break;
        case LirOpcode::Ucomiss:
            if (inst.uses[1].is_mem() || inst.uses[1].is_spill_slot()) enc_.ucomiss(to_xmm(inst.uses[0]), to_mem_address(inst.uses[1]));
            else enc_.ucomiss(to_xmm(inst.uses[0]), to_xmm(inst.uses[1]));
            break;
        case LirOpcode::Xorpd: enc_.xorpd(to_xmm(inst.defs[0]), to_xmm(inst.uses.back())); break;
        case LirOpcode::Cvtsi2sd: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses[0];
            enc_.xorpd(dst, dst);
            if (src.is_preg()) enc_.cvtsi2sd(dst, to_gpr(src));
            else enc_.cvtsi2sd(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Cvtsi2sd32: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses[0];
            enc_.xorpd(dst, dst);
            if (src.is_preg()) enc_.cvtsi2sd32(dst, to_gpr(src));
            else enc_.cvtsi2sd32(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Cvttsd2si: {
            const auto& src = inst.uses[0];
            if (src.is_preg()) enc_.cvttsd2si(to_gpr(inst.defs[0]), to_xmm(src));
            else enc_.cvttsd2si(to_gpr(inst.defs[0]), to_mem_address(src));
            break;
        }
        case LirOpcode::Cvttsd2si32: {
            const auto& src = inst.uses[0];
            if (src.is_preg()) enc_.cvttsd2si32(to_gpr(inst.defs[0]), to_xmm(src));
            else enc_.cvttsd2si32(to_gpr(inst.defs[0]), to_mem_address(src));
            break;
        }
        case LirOpcode::Cvtsi2ss: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses[0];
            enc_.xorpd(dst, dst);
            if (src.is_preg()) enc_.cvtsi2ss(dst, to_gpr(src));
            else enc_.cvtsi2ss(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Cvtsi2ss32: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses[0];
            enc_.xorpd(dst, dst);
            if (src.is_preg()) enc_.cvtsi2ss32(dst, to_gpr(src));
            else enc_.cvtsi2ss32(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Cvttss2si: {
            const auto& src = inst.uses[0];
            if (src.is_preg()) enc_.cvttss2si(to_gpr(inst.defs[0]), to_xmm(src));
            else enc_.cvttss2si(to_gpr(inst.defs[0]), to_mem_address(src));
            break;
        }
        case LirOpcode::Cvttss2si32: {
            const auto& src = inst.uses[0];
            if (src.is_preg()) enc_.cvttss2si32(to_gpr(inst.defs[0]), to_xmm(src));
            else enc_.cvttss2si32(to_gpr(inst.defs[0]), to_mem_address(src));
            break;
        }
        case LirOpcode::Cvtsd2ss: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses[0];
            if (src.is_preg()) {
                XMM s = to_xmm(src);
                if (dst != s) enc_.xorpd(dst, dst);
                enc_.cvtsd2ss(dst, s);
            } else {
                enc_.xorpd(dst, dst);
                enc_.cvtsd2ss(dst, to_mem_address(src));
            }
            break;
        }
        case LirOpcode::Cvtss2sd: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses[0];
            if (src.is_preg()) {
                XMM s = to_xmm(src);
                if (dst != s) enc_.xorpd(dst, dst);
                enc_.cvtss2sd(dst, s);
            } else {
                enc_.xorpd(dst, dst);
                enc_.cvtss2sd(dst, to_mem_address(src));
            }
            break;
        }
        case LirOpcode::Cvth2ss: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses[0];
            if (src.is_preg()) {
                enc_.vcvtph2ps(dst, to_xmm(src));
            } else {
                enc_.movss(dst, to_mem_address(src));
                enc_.vcvtph2ps(dst, dst);
            }
            break;
        }
        case LirOpcode::Cvtss2h: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses[0];
            if (src.is_preg()) {
                enc_.vcvtps2ph(dst, to_xmm(src), 0);
            } else {
                enc_.movss(dst, to_mem_address(src));
                enc_.vcvtps2ph(dst, dst, 0);
            }
            break;
        }
        case LirOpcode::Floor32: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_preg()) enc_.roundss(dst, to_xmm(src), 0x01);
            else enc_.roundss(dst, to_mem_address(src), 0x01);
            break;
        }
        case LirOpcode::Floor64: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_preg()) enc_.roundsd(dst, to_xmm(src), 0x01);
            else enc_.roundsd(dst, to_mem_address(src), 0x01);
            break;
        }
        case LirOpcode::Ceil32: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_preg()) enc_.roundss(dst, to_xmm(src), 0x02);
            else enc_.roundss(dst, to_mem_address(src), 0x02);
            break;
        }
        case LirOpcode::Ceil64: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_preg()) enc_.roundsd(dst, to_xmm(src), 0x02);
            else enc_.roundsd(dst, to_mem_address(src), 0x02);
            break;
        }
        case LirOpcode::Round32: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_preg()) enc_.roundss(dst, to_xmm(src), 0x00);
            else enc_.roundss(dst, to_mem_address(src), 0x00);
            break;
        }
        case LirOpcode::Round64: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_preg()) enc_.roundsd(dst, to_xmm(src), 0x00);
            else enc_.roundsd(dst, to_mem_address(src), 0x00);
            break;
        }
        case LirOpcode::Fabs32:
        case LirOpcode::Fabs64: {
            XMM dst = to_xmm(inst.defs[0]);
            XMM src = to_xmm(inst.uses[0]);
            if (fn_.x64_avx) {
                if (inst.opcode == LirOpcode::Fabs32) enc_.vandps128(dst, src, pool_u128(0x7FFFFFFFULL, 0));
                else enc_.vandpd128(dst, src, pool_u128(0x7FFFFFFFFFFFFFFFULL, 0));
                break;
            }
            if (dst != src) enc_.movaps(dst, src);
            // XMM15 is also the register allocator's scratch for a spilled
            // definition: when the result is spilled, dst *is* XMM15, and
            // building the mask there made `andpd xmm15, xmm15` return the
            // mask itself (Linux x64 fuzz seeds 1103 and 2195). Fabs has no
            // other operand, so XMM14, a use scratch, is free here.
            const XMM mask = dst == XMM::XMM15 ? XMM::XMM14 : XMM::XMM15;
            if (inst.opcode == LirOpcode::Fabs32) enc_.mov32(GPR::R11, 0x7FFFFFFF);
            else enc_.mov64(GPR::R11, 0x7FFFFFFFFFFFFFFFULL);
            enc_.movq(mask, GPR::R11);
            enc_.andpd(dst, mask);
            break;
        }
        case LirOpcode::Fneg32:
        case LirOpcode::Fneg: {
            XMM dst = to_xmm(inst.defs[0]);
            XMM src = to_xmm(inst.uses[0]);
            if (fn_.x64_avx) {
                if (inst.opcode == LirOpcode::Fneg32) enc_.vxorps128(dst, src, pool_u128(0x80000000ULL, 0));
                else enc_.vxorpd128(dst, src, pool_u128(0x8000000000000000ULL, 0));
                break;
            }
            if (dst != src) enc_.movaps(dst, src);
            const XMM mask = dst == XMM::XMM15 ? XMM::XMM14 : XMM::XMM15;
            if (inst.opcode == LirOpcode::Fneg32) enc_.mov32(GPR::R11, 0x80000000ULL);
            else enc_.mov64(GPR::R11, 0x8000000000000000ULL);
            enc_.movq(mask, GPR::R11);
            if (inst.opcode == LirOpcode::Fneg32) enc_.xorps(dst, mask);
            else enc_.xorpd(dst, mask);
            break;
        }
        case LirOpcode::Minss: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (const auto src1 = three_operand_src1(inst)) {
                if (src.is_preg()) enc_.vminss(dst, *src1, to_xmm(src));
                else enc_.vminss(dst, *src1, to_mem_address(src));
            } else if (src.is_preg()) enc_.minss(dst, to_xmm(src));
            else enc_.minss(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Minsd: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (const auto src1 = three_operand_src1(inst)) {
                if (src.is_preg()) enc_.vminsd(dst, *src1, to_xmm(src));
                else enc_.vminsd(dst, *src1, to_mem_address(src));
            } else if (src.is_preg()) enc_.minsd(dst, to_xmm(src));
            else enc_.minsd(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Maxss: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (const auto src1 = three_operand_src1(inst)) {
                if (src.is_preg()) enc_.vmaxss(dst, *src1, to_xmm(src));
                else enc_.vmaxss(dst, *src1, to_mem_address(src));
            } else if (src.is_preg()) enc_.maxss(dst, to_xmm(src));
            else enc_.maxss(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Maxsd: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (const auto src1 = three_operand_src1(inst)) {
                if (src.is_preg()) enc_.vmaxsd(dst, *src1, to_xmm(src));
                else enc_.vmaxsd(dst, *src1, to_mem_address(src));
            } else if (src.is_preg()) enc_.maxsd(dst, to_xmm(src));
            else enc_.maxsd(dst, to_mem_address(src));
            break;
        }
        default:
            throw_unsupported("x64 emit (sse)", to_string(inst.opcode));
    }
}

} // namespace brass::codegen
