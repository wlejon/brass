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
    const bool avx = fn_.x64_avx;
    auto emit_bin_sd = [&](auto vex_fn, auto sse_fn) {
        XMM dst = to_xmm(inst.defs[0]);
        const auto& src = inst.uses.back();
        const auto src1 = three_operand_src1(inst);
        if (avx) {
            const XMM s1 = src1.value_or(dst);
            if (src.is_preg()) vex_fn(dst, s1, to_xmm(src));
            else vex_fn(dst, s1, to_mem_address(src));
        } else if (src.is_preg()) {
            sse_fn(dst, to_xmm(src));
        } else {
            sse_fn(dst, to_mem_address(src));
        }
    };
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
                const MemAddress c = pool_u64(bits);
                if (dst.is_preg()) {
                    if (avx) enc_.vmovsd(dst.preg_val.as_xmm(), c);
                    else enc_.movsd(dst.preg_val.as_xmm(), c);
                } else {
                    if (avx) {
                        enc_.vmovsd(XMM::XMM15, c);
                        enc_.vmovsd(to_mem_address(dst), XMM::XMM15);
                    } else {
                        enc_.movsd(XMM::XMM15, c);
                        enc_.movsd(to_mem_address(dst), XMM::XMM15);
                    }
                }
                break;
            }
            if (dst.is_preg()) {
                XMM dst_x = dst.preg_val.as_xmm();
                // A scalar copy (one use) goes out as (v)movaps: movsd xmm, xmm
                // merges into dst's upper lane, so it waits on dst's last
                // writer and is not eliminated at rename, a cycle added to
                // every loop-carried f64 moved between registers. The merge
                // form (lane-0 insert) names dst as a second use and keeps
                // (v)movsd.
                if (src.is_preg() && inst.uses.size() == 1) {
                    if (avx) enc_.vmovaps128(dst_x, src.preg_val.as_xmm());
                    else enc_.movaps(dst_x, src.preg_val.as_xmm());
                } else if (src.is_preg()) {
                    if (avx) enc_.vmovsd(dst_x, dst_x, src.preg_val.as_xmm());
                    else enc_.movsd(dst_x, src.preg_val.as_xmm());
                } else {
                    if (avx) enc_.vmovsd(dst_x, to_mem_address(src));
                    else enc_.movsd(dst_x, to_mem_address(src));
                }
            } else {
                MemAddress dst_mem = to_mem_address(dst);
                if (src.is_preg()) {
                    if (avx) enc_.vmovsd(dst_mem, src.preg_val.as_xmm());
                    else enc_.movsd(dst_mem, src.preg_val.as_xmm());
                } else if (avx) {
                    enc_.vmovsd(XMM::XMM15, to_mem_address(src));
                    enc_.vmovsd(dst_mem, XMM::XMM15);
                } else {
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
                const MemAddress c = pool_u32(bits);
                if (dst.is_preg()) {
                    if (avx) enc_.vmovss(dst.preg_val.as_xmm(), c);
                    else enc_.movss(dst.preg_val.as_xmm(), c);
                } else if (avx) {
                    enc_.vmovss(XMM::XMM15, c);
                    enc_.vmovss(to_mem_address(dst), XMM::XMM15);
                } else {
                    enc_.movss(XMM::XMM15, c);
                    enc_.movss(to_mem_address(dst), XMM::XMM15);
                }
                break;
            }
            if (dst.is_preg()) {
                XMM dst_x = dst.preg_val.as_xmm();
                // As for Movsd: a scalar copy is a full-register (v)movaps.
                if (src.is_preg() && inst.uses.size() == 1) {
                    if (avx) enc_.vmovaps128(dst_x, src.preg_val.as_xmm());
                    else enc_.movaps(dst_x, src.preg_val.as_xmm());
                } else if (src.is_preg()) {
                    if (avx) enc_.vmovss(dst_x, dst_x, src.preg_val.as_xmm());
                    else enc_.movss(dst_x, src.preg_val.as_xmm());
                } else {
                    if (avx) enc_.vmovss(dst_x, to_mem_address(src));
                    else enc_.movss(dst_x, to_mem_address(src));
                }
            } else {
                MemAddress dst_mem = to_mem_address(dst);
                if (src.is_preg()) {
                    if (avx) enc_.vmovss(dst_mem, src.preg_val.as_xmm());
                    else enc_.movss(dst_mem, src.preg_val.as_xmm());
                } else if (avx) {
                    enc_.vmovss(XMM::XMM15, to_mem_address(src));
                    enc_.vmovss(dst_mem, XMM::XMM15);
                } else {
                    enc_.movss(XMM::XMM15, to_mem_address(src));
                    enc_.movss(dst_mem, XMM::XMM15);
                }
            }
            break;
        }
        case LirOpcode::Movq_xg:
            if (avx) enc_.vmovq(to_xmm(inst.defs[0]), to_gpr(inst.uses[0]));
            else enc_.movq(to_xmm(inst.defs[0]), to_gpr(inst.uses[0]));
            break;
        case LirOpcode::Movq_gx:
            if (avx) enc_.vmovq(to_gpr(inst.defs[0]), to_xmm(inst.uses[0]));
            else enc_.movq(to_gpr(inst.defs[0]), to_xmm(inst.uses[0]));
            break;
        case LirOpcode::Addsd:
            emit_bin_sd([&](XMM d, XMM s1, auto&& s2) { enc_.vaddsd(d, s1, s2); },
                        [&](XMM d, auto&& s2) { enc_.addsd(d, s2); });
            break;
        case LirOpcode::Addss:
            emit_bin_sd([&](XMM d, XMM s1, auto&& s2) { enc_.vaddss(d, s1, s2); },
                        [&](XMM d, auto&& s2) { enc_.addss(d, s2); });
            break;
        case LirOpcode::Subsd:
            emit_bin_sd([&](XMM d, XMM s1, auto&& s2) { enc_.vsubsd(d, s1, s2); },
                        [&](XMM d, auto&& s2) { enc_.subsd(d, s2); });
            break;
        case LirOpcode::Subss:
            emit_bin_sd([&](XMM d, XMM s1, auto&& s2) { enc_.vsubss(d, s1, s2); },
                        [&](XMM d, auto&& s2) { enc_.subss(d, s2); });
            break;
        case LirOpcode::Mulsd:
            emit_bin_sd([&](XMM d, XMM s1, auto&& s2) { enc_.vmulsd(d, s1, s2); },
                        [&](XMM d, auto&& s2) { enc_.mulsd(d, s2); });
            break;
        case LirOpcode::Mulss:
            emit_bin_sd([&](XMM d, XMM s1, auto&& s2) { enc_.vmulss(d, s1, s2); },
                        [&](XMM d, auto&& s2) { enc_.mulss(d, s2); });
            break;
        case LirOpcode::Divsd:
            emit_bin_sd([&](XMM d, XMM s1, auto&& s2) { enc_.vdivsd(d, s1, s2); },
                        [&](XMM d, auto&& s2) { enc_.divsd(d, s2); });
            break;
        case LirOpcode::Divss:
            emit_bin_sd([&](XMM d, XMM s1, auto&& s2) { enc_.vdivss(d, s1, s2); },
                        [&](XMM d, auto&& s2) { enc_.divss(d, s2); });
            break;
        case LirOpcode::Sqrtsd: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (avx) {
                if (src.is_preg()) {
                    XMM s = to_xmm(src);
                    enc_.vsqrtsd(dst, s, s);
                } else {
                    enc_.vxorpd128(dst, dst, dst);
                    enc_.vsqrtsd(dst, dst, to_mem_address(src));
                }
            } else if (src.is_preg()) {
                enc_.sqrtsd(dst, to_xmm(src));
            } else {
                enc_.sqrtsd(dst, to_mem_address(src));
            }
            break;
        }
        case LirOpcode::Sqrtss: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (avx) {
                if (src.is_preg()) {
                    XMM s = to_xmm(src);
                    enc_.vsqrtss(dst, s, s);
                } else {
                    enc_.vxorps128(dst, dst, dst);
                    enc_.vsqrtss(dst, dst, to_mem_address(src));
                }
            } else if (src.is_preg()) {
                enc_.sqrtss(dst, to_xmm(src));
            } else {
                enc_.sqrtss(dst, to_mem_address(src));
            }
            break;
        }
        case LirOpcode::Ucomisd:
            if (inst.uses[1].is_mem() || inst.uses[1].is_spill_slot()) {
                if (avx) enc_.vucomisd(to_xmm(inst.uses[0]), to_mem_address(inst.uses[1]));
                else enc_.ucomisd(to_xmm(inst.uses[0]), to_mem_address(inst.uses[1]));
            } else {
                if (avx) enc_.vucomisd(to_xmm(inst.uses[0]), to_xmm(inst.uses[1]));
                else enc_.ucomisd(to_xmm(inst.uses[0]), to_xmm(inst.uses[1]));
            }
            break;
        case LirOpcode::Ucomiss:
            if (inst.uses[1].is_mem() || inst.uses[1].is_spill_slot()) {
                if (avx) enc_.vucomiss(to_xmm(inst.uses[0]), to_mem_address(inst.uses[1]));
                else enc_.ucomiss(to_xmm(inst.uses[0]), to_mem_address(inst.uses[1]));
            } else {
                if (avx) enc_.vucomiss(to_xmm(inst.uses[0]), to_xmm(inst.uses[1]));
                else enc_.ucomiss(to_xmm(inst.uses[0]), to_xmm(inst.uses[1]));
            }
            break;
        case LirOpcode::Xorpd: {
            XMM dst = to_xmm(inst.defs[0]);
            XMM rhs = to_xmm(inst.uses.back());
            if (avx) enc_.vxorpd128(dst, dst, rhs);
            else enc_.xorpd(dst, rhs);
            break;
        }
        case LirOpcode::Cvtsi2sd: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses[0];
            if (avx) {
                enc_.vxorpd128(dst, dst, dst);
                if (src.is_preg()) enc_.vcvtsi2sd(dst, dst, to_gpr(src));
                else enc_.vcvtsi2sd(dst, dst, to_mem_address(src));
            } else {
                enc_.xorpd(dst, dst);
                if (src.is_preg()) enc_.cvtsi2sd(dst, to_gpr(src));
                else enc_.cvtsi2sd(dst, to_mem_address(src));
            }
            break;
        }
        case LirOpcode::Cvtsi2sd32: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses[0];
            if (avx) {
                enc_.vxorpd128(dst, dst, dst);
                if (src.is_preg()) enc_.vcvtsi2sd32(dst, dst, to_gpr(src));
                else enc_.vcvtsi2sd32(dst, dst, to_mem_address(src));
            } else {
                enc_.xorpd(dst, dst);
                if (src.is_preg()) enc_.cvtsi2sd32(dst, to_gpr(src));
                else enc_.cvtsi2sd32(dst, to_mem_address(src));
            }
            break;
        }
        case LirOpcode::Cvttsd2si: {
            const auto& src = inst.uses[0];
            if (avx) {
                if (src.is_preg()) enc_.vcvttsd2si(to_gpr(inst.defs[0]), to_xmm(src));
                else enc_.vcvttsd2si(to_gpr(inst.defs[0]), to_mem_address(src));
            } else if (src.is_preg()) {
                enc_.cvttsd2si(to_gpr(inst.defs[0]), to_xmm(src));
            } else {
                enc_.cvttsd2si(to_gpr(inst.defs[0]), to_mem_address(src));
            }
            break;
        }
        case LirOpcode::Cvttsd2si32: {
            const auto& src = inst.uses[0];
            if (avx) {
                if (src.is_preg()) enc_.vcvttsd2si32(to_gpr(inst.defs[0]), to_xmm(src));
                else enc_.vcvttsd2si32(to_gpr(inst.defs[0]), to_mem_address(src));
            } else if (src.is_preg()) {
                enc_.cvttsd2si32(to_gpr(inst.defs[0]), to_xmm(src));
            } else {
                enc_.cvttsd2si32(to_gpr(inst.defs[0]), to_mem_address(src));
            }
            break;
        }
        case LirOpcode::Cvtsi2ss: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses[0];
            if (avx) {
                enc_.vxorps128(dst, dst, dst);
                if (src.is_preg()) enc_.vcvtsi2ss(dst, dst, to_gpr(src));
                else enc_.vcvtsi2ss(dst, dst, to_mem_address(src));
            } else {
                enc_.xorpd(dst, dst);
                if (src.is_preg()) enc_.cvtsi2ss(dst, to_gpr(src));
                else enc_.cvtsi2ss(dst, to_mem_address(src));
            }
            break;
        }
        case LirOpcode::Cvtsi2ss32: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses[0];
            if (avx) {
                enc_.vxorps128(dst, dst, dst);
                if (src.is_preg()) enc_.vcvtsi2ss32(dst, dst, to_gpr(src));
                else enc_.vcvtsi2ss32(dst, dst, to_mem_address(src));
            } else {
                enc_.xorpd(dst, dst);
                if (src.is_preg()) enc_.cvtsi2ss32(dst, to_gpr(src));
                else enc_.cvtsi2ss32(dst, to_mem_address(src));
            }
            break;
        }
        case LirOpcode::Cvttss2si: {
            const auto& src = inst.uses[0];
            if (avx) {
                if (src.is_preg()) enc_.vcvttss2si(to_gpr(inst.defs[0]), to_xmm(src));
                else enc_.vcvttss2si(to_gpr(inst.defs[0]), to_mem_address(src));
            } else if (src.is_preg()) {
                enc_.cvttss2si(to_gpr(inst.defs[0]), to_xmm(src));
            } else {
                enc_.cvttss2si(to_gpr(inst.defs[0]), to_mem_address(src));
            }
            break;
        }
        case LirOpcode::Cvttss2si32: {
            const auto& src = inst.uses[0];
            if (avx) {
                if (src.is_preg()) enc_.vcvttss2si32(to_gpr(inst.defs[0]), to_xmm(src));
                else enc_.vcvttss2si32(to_gpr(inst.defs[0]), to_mem_address(src));
            } else if (src.is_preg()) {
                enc_.cvttss2si32(to_gpr(inst.defs[0]), to_xmm(src));
            } else {
                enc_.cvttss2si32(to_gpr(inst.defs[0]), to_mem_address(src));
            }
            break;
        }
        case LirOpcode::Cvtsd2ss: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses[0];
            if (avx) {
                if (src.is_preg()) {
                    XMM s = to_xmm(src);
                    enc_.vcvtsd2ss(dst, s, s);
                } else {
                    enc_.vxorps128(dst, dst, dst);
                    enc_.vcvtsd2ss(dst, dst, to_mem_address(src));
                }
            } else if (src.is_preg()) {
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
            if (avx) {
                if (src.is_preg()) {
                    XMM s = to_xmm(src);
                    enc_.vcvtss2sd(dst, s, s);
                } else {
                    enc_.vxorpd128(dst, dst, dst);
                    enc_.vcvtss2sd(dst, dst, to_mem_address(src));
                }
            } else if (src.is_preg()) {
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
                if (avx) enc_.vmovss(dst, to_mem_address(src));
                else enc_.movss(dst, to_mem_address(src));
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
                if (avx) enc_.vmovss(dst, to_mem_address(src));
                else enc_.movss(dst, to_mem_address(src));
                enc_.vcvtps2ph(dst, dst, 0);
            }
            break;
        }
        case LirOpcode::Floor32:
        case LirOpcode::Ceil32:
        case LirOpcode::Round32: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            const uint8_t mode = inst.opcode == LirOpcode::Floor32 ? 0x01
                               : inst.opcode == LirOpcode::Ceil32  ? 0x02 : 0x00;
            if (avx) {
                if (src.is_preg()) {
                    XMM s = to_xmm(src);
                    enc_.vroundss(dst, s, s, mode);
                } else {
                    enc_.vxorps128(dst, dst, dst);
                    enc_.vroundss(dst, dst, to_mem_address(src), mode);
                }
            } else if (src.is_preg()) {
                enc_.roundss(dst, to_xmm(src), mode);
            } else {
                enc_.roundss(dst, to_mem_address(src), mode);
            }
            break;
        }
        case LirOpcode::Floor64:
        case LirOpcode::Ceil64:
        case LirOpcode::Round64: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            const uint8_t mode = inst.opcode == LirOpcode::Floor64 ? 0x01
                               : inst.opcode == LirOpcode::Ceil64  ? 0x02 : 0x00;
            if (avx) {
                if (src.is_preg()) {
                    XMM s = to_xmm(src);
                    enc_.vroundsd(dst, s, s, mode);
                } else {
                    enc_.vxorpd128(dst, dst, dst);
                    enc_.vroundsd(dst, dst, to_mem_address(src), mode);
                }
            } else if (src.is_preg()) {
                enc_.roundsd(dst, to_xmm(src), mode);
            } else {
                enc_.roundsd(dst, to_mem_address(src), mode);
            }
            break;
        }
        case LirOpcode::Fabs32:
        case LirOpcode::Fabs64: {
            XMM dst = to_xmm(inst.defs[0]);
            XMM src = to_xmm(inst.uses[0]);
            if (avx) {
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
            if (avx) {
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
        case LirOpcode::Minss:
            emit_bin_sd([&](XMM d, XMM s1, auto&& s2) { enc_.vminss(d, s1, s2); },
                        [&](XMM d, auto&& s2) { enc_.minss(d, s2); });
            break;
        case LirOpcode::Minsd:
            emit_bin_sd([&](XMM d, XMM s1, auto&& s2) { enc_.vminsd(d, s1, s2); },
                        [&](XMM d, auto&& s2) { enc_.minsd(d, s2); });
            break;
        case LirOpcode::Maxss:
            emit_bin_sd([&](XMM d, XMM s1, auto&& s2) { enc_.vmaxss(d, s1, s2); },
                        [&](XMM d, auto&& s2) { enc_.maxss(d, s2); });
            break;
        case LirOpcode::Maxsd:
            emit_bin_sd([&](XMM d, XMM s1, auto&& s2) { enc_.vmaxsd(d, s1, s2); },
                        [&](XMM d, auto&& s2) { enc_.maxsd(d, s2); });
            break;
        default:
            throw_unsupported("x64 emit (sse)", to_string(inst.opcode));
    }
}

} // namespace brass::codegen
