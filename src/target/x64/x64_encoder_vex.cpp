#include <brass/target/x64/x64_encoder.hpp>

namespace brass::x64 {

// =========================================================================
// LOW-LEVEL VEX PREFIX EMISSION
// =========================================================================

void X64Encoder::emit_vex2(bool r, uint8_t vvvv, bool l, uint8_t pp) {
    uint8_t inv_r = r ? 0 : 1;
    uint8_t inv_vvvv = (~vvvv) & 0x0F;
    uint8_t l_bit = l ? 1 : 0;
    wrote_256_ |= l;
    buffer_.emit8(0xC5);
    buffer_.emit8(static_cast<uint8_t>((inv_r << 7) | (inv_vvvv << 3) | (l_bit << 2) | (pp & 0x03)));
}

void X64Encoder::emit_vex3(bool w, bool r, bool x, bool b, uint8_t mmmmm, uint8_t vvvv, bool l, uint8_t pp) {
    uint8_t inv_r = r ? 0 : 1;
    uint8_t inv_x = x ? 0 : 1;
    uint8_t inv_b = b ? 0 : 1;
    uint8_t inv_vvvv = (~vvvv) & 0x0F;
    uint8_t l_bit = l ? 1 : 0;
    wrote_256_ |= l;
    buffer_.emit8(0xC4);
    buffer_.emit8(static_cast<uint8_t>((inv_r << 7) | (inv_x << 6) | (inv_b << 5) | (mmmmm & 0x1F)));
    buffer_.emit8(static_cast<uint8_t>((w ? 0x80 : 0x00) | (inv_vvvv << 3) | (l_bit << 2) | (pp & 0x03)));
}

void X64Encoder::emit_vex(bool w, uint8_t mmmmm, uint8_t pp, bool l, bool r, bool x, bool b, uint8_t vvvv) {
    if (mmmmm == 1 && !w && !x && !b) {
        emit_vex2(r, vvvv, l, pp);
    } else {
        emit_vex3(w, r, x, b, mmmmm, vvvv, l, pp);
    }
}

void X64Encoder::vzeroupper() {
    emit_vex2(false, 0, false, 0);   // C5 F8
    buffer_.emit8(0x77);
}

void X64Encoder::vex_rr(uint8_t opcode, uint8_t mmmmm, uint8_t pp, bool w, bool l,
                        uint8_t reg, uint8_t vvvv, uint8_t rm, int imm) {
    emit_vex(w, mmmmm, pp, l, (reg & 8) != 0, false, (rm & 8) != 0, vvvv & 0x0F);
    buffer_.emit8(opcode);
    emit_modrm(3, reg & 7, rm & 7);
    if (imm >= 0) buffer_.emit8(static_cast<uint8_t>(imm));
}

// =========================================================================
// 256-BIT AVX / AVX2 MOVES
// =========================================================================

void X64Encoder::vmovaps(XMM dst, XMM src) {
    emit_vex(false, 1, 0, true, is_extended(dst), false, is_extended(src), 0);
    buffer_.emit8(0x28);
    emit_modrm(3, reg_code(dst), reg_code(src));
}

void X64Encoder::vmovaps(XMM dst, const MemAddress& src) {
    emit_vex(false, 1, 0, true, is_extended(dst), is_extended(src.index), is_extended(src.base), 0);
    buffer_.emit8(0x28);
    emit_mem_operand(reg_code(dst), src);
}

void X64Encoder::vmovaps(const MemAddress& dst, XMM src) {
    emit_vex(false, 1, 0, true, is_extended(src), is_extended(dst.index), is_extended(dst.base), 0);
    buffer_.emit8(0x29);
    emit_mem_operand(reg_code(src), dst);
}

void X64Encoder::vmovups(XMM dst, XMM src) {
    emit_vex(false, 1, 0, true, is_extended(dst), false, is_extended(src), 0);
    buffer_.emit8(0x10);
    emit_modrm(3, reg_code(dst), reg_code(src));
}

void X64Encoder::vmovups(XMM dst, const MemAddress& src) {
    emit_vex(false, 1, 0, true, is_extended(dst), is_extended(src.index), is_extended(src.base), 0);
    buffer_.emit8(0x10);
    emit_mem_operand(reg_code(dst), src);
}

void X64Encoder::vmovups(const MemAddress& dst, XMM src) {
    emit_vex(false, 1, 0, true, is_extended(src), is_extended(dst.index), is_extended(dst.base), 0);
    buffer_.emit8(0x11);
    emit_mem_operand(reg_code(src), dst);
}

// =========================================================================
// SCALAR THREE-OPERAND OPS (VEX.128.F2/F3.0F, L = 0)
// =========================================================================

#define DEFINE_VEX_SCALAR(name, opcode, pp_val)                                              \
    void X64Encoder::name(XMM dst, XMM src1, XMM src2) {                                     \
        emit_vex(false, 1, pp_val, false, is_extended(dst), false,                          \
                 is_extended(src2), reg_id(src1));                                          \
        buffer_.emit8(opcode);                                                               \
        emit_modrm(3, reg_code(dst), reg_code(src2));                                        \
    }                                                                                        \
    void X64Encoder::name(XMM dst, XMM src1, const MemAddress& src2) {                       \
        emit_vex(false, 1, pp_val, false, is_extended(dst),                                  \
                 is_extended(src2.index), is_extended(src2.base), reg_id(src1));             \
        buffer_.emit8(opcode);                                                               \
        emit_mem_operand(reg_code(dst), src2);                                               \
    }

DEFINE_VEX_SCALAR(vaddsd, 0x58, 3)
DEFINE_VEX_SCALAR(vsubsd, 0x5C, 3)
DEFINE_VEX_SCALAR(vmulsd, 0x59, 3)
DEFINE_VEX_SCALAR(vdivsd, 0x5E, 3)
DEFINE_VEX_SCALAR(vaddss, 0x58, 2)
DEFINE_VEX_SCALAR(vsubss, 0x5C, 2)
DEFINE_VEX_SCALAR(vmulss, 0x59, 2)
DEFINE_VEX_SCALAR(vdivss, 0x5E, 2)
DEFINE_VEX_SCALAR(vminsd, 0x5D, 3)
DEFINE_VEX_SCALAR(vmaxsd, 0x5F, 3)
DEFINE_VEX_SCALAR(vminss, 0x5D, 2)
DEFINE_VEX_SCALAR(vmaxss, 0x5F, 2)
DEFINE_VEX_SCALAR(vandps128, 0x54, 0)
DEFINE_VEX_SCALAR(vandpd128, 0x54, 1)
DEFINE_VEX_SCALAR(vxorps128, 0x57, 0)
DEFINE_VEX_SCALAR(vxorpd128, 0x57, 1)
DEFINE_VEX_SCALAR(vsqrtsd, 0x51, 3)
DEFINE_VEX_SCALAR(vsqrtss, 0x51, 2)
DEFINE_VEX_SCALAR(vcvtsd2ss, 0x5A, 3)
DEFINE_VEX_SCALAR(vcvtss2sd, 0x5A, 2)

#undef DEFINE_VEX_SCALAR

void X64Encoder::vmovaps128(XMM dst, XMM src) {
    emit_vex(false, 1, 0, false, is_extended(dst), false, is_extended(src), 0);
    buffer_.emit8(0x28);
    emit_modrm(3, reg_code(dst), reg_code(src));
}

void X64Encoder::vmovups128(XMM dst, const MemAddress& src) {
    emit_vex(false, 1, 0, false, is_extended(dst), is_extended(src.index), is_extended(src.base), 0);
    buffer_.emit8(0x10);
    emit_mem_operand(reg_code(dst), src);
}

void X64Encoder::vmovups128(const MemAddress& dst, XMM src) {
    emit_vex(false, 1, 0, false, is_extended(src), is_extended(dst.index), is_extended(dst.base), 0);
    buffer_.emit8(0x11);
    emit_mem_operand(reg_code(src), dst);
}

void X64Encoder::vmovsd(XMM dst, XMM src1, XMM src2) {
    emit_vex(false, 1, 3, false, is_extended(dst), false, is_extended(src2), reg_id(src1));
    buffer_.emit8(0x10);
    emit_modrm(3, reg_code(dst), reg_code(src2));
}

void X64Encoder::vmovsd(XMM dst, const MemAddress& src) {
    emit_vex(false, 1, 3, false, is_extended(dst), is_extended(src.index), is_extended(src.base), 0);
    buffer_.emit8(0x10);
    emit_mem_operand(reg_code(dst), src);
}

void X64Encoder::vmovsd(const MemAddress& dst, XMM src) {
    emit_vex(false, 1, 3, false, is_extended(src), is_extended(dst.index), is_extended(dst.base), 0);
    buffer_.emit8(0x11);
    emit_mem_operand(reg_code(src), dst);
}

void X64Encoder::vmovss(XMM dst, XMM src1, XMM src2) {
    emit_vex(false, 1, 2, false, is_extended(dst), false, is_extended(src2), reg_id(src1));
    buffer_.emit8(0x10);
    emit_modrm(3, reg_code(dst), reg_code(src2));
}

void X64Encoder::vmovss(XMM dst, const MemAddress& src) {
    emit_vex(false, 1, 2, false, is_extended(dst), is_extended(src.index), is_extended(src.base), 0);
    buffer_.emit8(0x10);
    emit_mem_operand(reg_code(dst), src);
}

void X64Encoder::vmovss(const MemAddress& dst, XMM src) {
    emit_vex(false, 1, 2, false, is_extended(src), is_extended(dst.index), is_extended(dst.base), 0);
    buffer_.emit8(0x11);
    emit_mem_operand(reg_code(src), dst);
}

void X64Encoder::vmovq(XMM dst, GPR src) {
    emit_vex(true, 1, 1, false, is_extended(dst), false, is_extended(src), 0);
    buffer_.emit8(0x6E);
    emit_modrm(3, reg_code(dst), reg_code(src));
}

void X64Encoder::vmovq(GPR dst, XMM src) {
    emit_vex(true, 1, 1, false, is_extended(src), false, is_extended(dst), 0);
    buffer_.emit8(0x7E);
    emit_modrm(3, reg_code(src), reg_code(dst));
}

void X64Encoder::vucomisd(XMM lhs, XMM rhs) {
    emit_vex(false, 1, 1, false, is_extended(lhs), false, is_extended(rhs), 0);
    buffer_.emit8(0x2E);
    emit_modrm(3, reg_code(lhs), reg_code(rhs));
}

void X64Encoder::vucomisd(XMM lhs, const MemAddress& rhs) {
    emit_vex(false, 1, 1, false, is_extended(lhs), is_extended(rhs.index), is_extended(rhs.base), 0);
    buffer_.emit8(0x2E);
    emit_mem_operand(reg_code(lhs), rhs);
}

void X64Encoder::vucomiss(XMM lhs, XMM rhs) {
    emit_vex(false, 1, 0, false, is_extended(lhs), false, is_extended(rhs), 0);
    buffer_.emit8(0x2E);
    emit_modrm(3, reg_code(lhs), reg_code(rhs));
}

void X64Encoder::vucomiss(XMM lhs, const MemAddress& rhs) {
    emit_vex(false, 1, 0, false, is_extended(lhs), is_extended(rhs.index), is_extended(rhs.base), 0);
    buffer_.emit8(0x2E);
    emit_mem_operand(reg_code(lhs), rhs);
}

#define DEFINE_VEX_CVT_I2F(name, pp_val, w_val)                                              \
    void X64Encoder::name(XMM dst, XMM src1, GPR src2) {                                     \
        emit_vex(w_val, 1, pp_val, false, is_extended(dst), false,                           \
                 is_extended(src2), reg_id(src1));                                           \
        buffer_.emit8(0x2A);                                                                 \
        emit_modrm(3, reg_code(dst), reg_code(src2));                                        \
    }                                                                                        \
    void X64Encoder::name(XMM dst, XMM src1, const MemAddress& src2) {                       \
        emit_vex(w_val, 1, pp_val, false, is_extended(dst),                                  \
                 is_extended(src2.index), is_extended(src2.base), reg_id(src1));             \
        buffer_.emit8(0x2A);                                                                 \
        emit_mem_operand(reg_code(dst), src2);                                               \
    }

DEFINE_VEX_CVT_I2F(vcvtsi2sd, 3, true)
DEFINE_VEX_CVT_I2F(vcvtsi2sd32, 3, false)
DEFINE_VEX_CVT_I2F(vcvtsi2ss, 2, true)
DEFINE_VEX_CVT_I2F(vcvtsi2ss32, 2, false)
#undef DEFINE_VEX_CVT_I2F

#define DEFINE_VEX_CVT_F2I(name, pp_val, w_val)                                              \
    void X64Encoder::name(GPR dst, XMM src) {                                                \
        emit_vex(w_val, 1, pp_val, false, is_extended(dst), false, is_extended(src), 0);     \
        buffer_.emit8(0x2C);                                                                 \
        emit_modrm(3, reg_code(dst), reg_code(src));                                         \
    }                                                                                        \
    void X64Encoder::name(GPR dst, const MemAddress& src) {                                  \
        emit_vex(w_val, 1, pp_val, false, is_extended(dst),                                  \
                 is_extended(src.index), is_extended(src.base), 0);                          \
        buffer_.emit8(0x2C);                                                                 \
        emit_mem_operand(reg_code(dst), src);                                                \
    }

DEFINE_VEX_CVT_F2I(vcvttsd2si, 3, true)
DEFINE_VEX_CVT_F2I(vcvttsd2si32, 3, false)
DEFINE_VEX_CVT_F2I(vcvttss2si, 2, true)
DEFINE_VEX_CVT_F2I(vcvttss2si32, 2, false)
#undef DEFINE_VEX_CVT_F2I

void X64Encoder::vroundsd(XMM dst, XMM src1, XMM src2, uint8_t mode) {
    emit_vex(false, 3, 1, false, is_extended(dst), false, is_extended(src2), reg_id(src1));
    buffer_.emit8(0x0B);
    emit_modrm(3, reg_code(dst), reg_code(src2));
    buffer_.emit8(mode);
}

void X64Encoder::vroundsd(XMM dst, XMM src1, const MemAddress& src2, uint8_t mode) {
    emit_vex(false, 3, 1, false, is_extended(dst), is_extended(src2.index), is_extended(src2.base), reg_id(src1));
    buffer_.emit8(0x0B);
    emit_mem_operand(reg_code(dst), src2);
    buffer_.emit8(mode);
}

void X64Encoder::vroundss(XMM dst, XMM src1, XMM src2, uint8_t mode) {
    emit_vex(false, 3, 1, false, is_extended(dst), false, is_extended(src2), reg_id(src1));
    buffer_.emit8(0x0A);
    emit_modrm(3, reg_code(dst), reg_code(src2));
    buffer_.emit8(mode);
}

void X64Encoder::vroundss(XMM dst, XMM src1, const MemAddress& src2, uint8_t mode) {
    emit_vex(false, 3, 1, false, is_extended(dst), is_extended(src2.index), is_extended(src2.base), reg_id(src1));
    buffer_.emit8(0x0A);
    emit_mem_operand(reg_code(dst), src2);
    buffer_.emit8(mode);
}

// =========================================================================
// 256-BIT THREE-OPERAND VECTOR OPS
// =========================================================================

#define DEFINE_VEX_OP(name, opcode, mmmmm_val, pp_val, w_val)                                \
    void X64Encoder::name(XMM dst, XMM src1, XMM src2) {                                     \
        emit_vex(w_val, mmmmm_val, pp_val, true, is_extended(dst), false,                   \
                 is_extended(src2), reg_id(src1));                                          \
        buffer_.emit8(opcode);                                                               \
        emit_modrm(3, reg_code(dst), reg_code(src2));                                        \
    }                                                                                        \
    void X64Encoder::name(XMM dst, XMM src1, const MemAddress& src2) {                       \
        emit_vex(w_val, mmmmm_val, pp_val, true, is_extended(dst),                           \
                 is_extended(src2.index), is_extended(src2.base), reg_id(src1));             \
        buffer_.emit8(opcode);                                                               \
        emit_mem_operand(reg_code(dst), src2);                                               \
    }

// Float arithmetic (f32x8)
DEFINE_VEX_OP(vaddps, 0x58, 1, 0, false)
DEFINE_VEX_OP(vsubps, 0x5C, 1, 0, false)
DEFINE_VEX_OP(vmulps, 0x59, 1, 0, false)
DEFINE_VEX_OP(vdivps, 0x5E, 1, 0, false)
DEFINE_VEX_OP(vminps, 0x5D, 1, 0, false)
DEFINE_VEX_OP(vmaxps, 0x5F, 1, 0, false)

// Double arithmetic (f64x4)
DEFINE_VEX_OP(vaddpd, 0x58, 1, 1, false)
DEFINE_VEX_OP(vsubpd, 0x5C, 1, 1, false)
DEFINE_VEX_OP(vmulpd, 0x59, 1, 1, false)
DEFINE_VEX_OP(vdivpd, 0x5E, 1, 1, false)
DEFINE_VEX_OP(vminpd, 0x5D, 1, 1, false)
DEFINE_VEX_OP(vmaxpd, 0x5F, 1, 1, false)

// VEX.256.66.0F3A.W0 19 /r ib: the ymm source is ModRM.reg, the xmm
// destination ModRM.rm.
void X64Encoder::vextractf128(XMM dst, XMM src, uint8_t imm) {
    emit_vex(false, 3, 1, true, is_extended(src), false, is_extended(dst), 0);
    buffer_.emit8(0x19);
    emit_modrm(3, reg_code(src), reg_code(dst));
    buffer_.emit8(static_cast<uint8_t>(imm & 1));
}

// VEX.256.66.0F3A.W0 18 /r ib: ymm1 (reg), ymm2 (vvvv), xmm3 (rm).
void X64Encoder::vinsertf128(XMM dst, XMM src1, XMM src2, uint8_t imm) {
    emit_vex(false, 3, 1, true, is_extended(dst), false, is_extended(src2), reg_id(src1));
    buffer_.emit8(0x18);
    emit_modrm(3, reg_code(dst), reg_code(src2));
    buffer_.emit8(static_cast<uint8_t>(imm & 1));
}

// VEX.128.66.0F38.W0 13 /r: xmm dst, xmm src.
void X64Encoder::vcvtph2ps(XMM dst, XMM src) {
    emit_vex(false, 2, 1, false, is_extended(dst), false, is_extended(src), 0);
    buffer_.emit8(0x13);
    emit_modrm(3, reg_code(dst), reg_code(src));
}

// VEX.128.66.0F3A.W0 1D /r ib: xmm dst (ModRM.rm), xmm src (ModRM.reg), imm8.
void X64Encoder::vcvtps2ph(XMM dst, XMM src, uint8_t imm8) {
    emit_vex(false, 3, 1, false, is_extended(src), false, is_extended(dst), 0);
    buffer_.emit8(0x1D);
    emit_modrm(3, reg_code(src), reg_code(dst));
    buffer_.emit8(static_cast<uint8_t>(imm8 & 0x0F));
}

// Unary 256-bit square roots: VEX.256.0F(.66) 51 /r, vvvv unused (1111).
void X64Encoder::vsqrtps(XMM dst, XMM src) {
    emit_vex(false, 1, 0, true, is_extended(dst), false, is_extended(src), 0);
    buffer_.emit8(0x51);
    emit_modrm(3, reg_code(dst), reg_code(src));
}

void X64Encoder::vsqrtps(XMM dst, const MemAddress& src) {
    emit_vex(false, 1, 0, true, is_extended(dst), is_extended(src.index), is_extended(src.base), 0);
    buffer_.emit8(0x51);
    emit_mem_operand(reg_code(dst), src);
}

void X64Encoder::vsqrtpd(XMM dst, XMM src) {
    emit_vex(false, 1, 1, true, is_extended(dst), false, is_extended(src), 0);
    buffer_.emit8(0x51);
    emit_modrm(3, reg_code(dst), reg_code(src));
}

void X64Encoder::vsqrtpd(XMM dst, const MemAddress& src) {
    emit_vex(false, 1, 1, true, is_extended(dst), is_extended(src.index), is_extended(src.base), 0);
    buffer_.emit8(0x51);
    emit_mem_operand(reg_code(dst), src);
}

// Integer arithmetic (i32x8 & i64x4)
DEFINE_VEX_OP(vpaddd, 0xFE, 1, 1, false)
DEFINE_VEX_OP(vpsubd, 0xFA, 1, 1, false)
DEFINE_VEX_OP(vpmulld, 0x40, 2, 1, false)
DEFINE_VEX_OP(vpaddq, 0xD4, 1, 1, false)
DEFINE_VEX_OP(vpsubq, 0xFB, 1, 1, false)

// Bitwise operations
DEFINE_VEX_OP(vandps, 0x54, 1, 0, false)
DEFINE_VEX_OP(vorps,  0x56, 1, 0, false)
DEFINE_VEX_OP(vxorps, 0x57, 1, 0, false)
DEFINE_VEX_OP(vandpd, 0x54, 1, 1, false)
DEFINE_VEX_OP(vorpd,  0x56, 1, 1, false)
DEFINE_VEX_OP(vxorpd, 0x57, 1, 1, false)
DEFINE_VEX_OP(vpand,  0xDB, 1, 1, false)
DEFINE_VEX_OP(vpor,   0xEB, 1, 1, false)
DEFINE_VEX_OP(vpxor,  0xEF, 1, 1, false)

#undef DEFINE_VEX_OP

// =========================================================================
// BROADCAST INTO 256-BIT REGISTERS
// =========================================================================

void X64Encoder::vbroadcastss(XMM dst, XMM src) {
    emit_vex(false, 2, 1, true, is_extended(dst), false, is_extended(src), 0);
    buffer_.emit8(0x18);
    emit_modrm(3, reg_code(dst), reg_code(src));
}

void X64Encoder::vbroadcastss(XMM dst, const MemAddress& src) {
    emit_vex(false, 2, 1, true, is_extended(dst), is_extended(src.index), is_extended(src.base), 0);
    buffer_.emit8(0x18);
    emit_mem_operand(reg_code(dst), src);
}

void X64Encoder::vbroadcastsd(XMM dst, XMM src) {
    emit_vex(false, 2, 1, true, is_extended(dst), false, is_extended(src), 0);
    buffer_.emit8(0x19);
    emit_modrm(3, reg_code(dst), reg_code(src));
}

void X64Encoder::vbroadcastsd(XMM dst, const MemAddress& src) {
    emit_vex(false, 2, 1, true, is_extended(dst), is_extended(src.index), is_extended(src.base), 0);
    buffer_.emit8(0x19);
    emit_mem_operand(reg_code(dst), src);
}

void X64Encoder::vpbroadcastd(XMM dst, XMM src) {
    emit_vex(false, 2, 1, true, is_extended(dst), false, is_extended(src), 0);
    buffer_.emit8(0x58);
    emit_modrm(3, reg_code(dst), reg_code(src));
}

void X64Encoder::vpbroadcastd(XMM dst, const MemAddress& src) {
    emit_vex(false, 2, 1, true, is_extended(dst), is_extended(src.index), is_extended(src.base), 0);
    buffer_.emit8(0x58);
    emit_mem_operand(reg_code(dst), src);
}

void X64Encoder::vpbroadcastq(XMM dst, XMM src) {
    emit_vex(false, 2, 1, true, is_extended(dst), false, is_extended(src), 0);
    buffer_.emit8(0x59);
    emit_modrm(3, reg_code(dst), reg_code(src));
}

void X64Encoder::vpbroadcastq(XMM dst, const MemAddress& src) {
    emit_vex(false, 2, 1, true, is_extended(dst), is_extended(src.index), is_extended(src.base), 0);
    buffer_.emit8(0x59);
    emit_mem_operand(reg_code(dst), src);
}

// =========================================================================
// FMA3 INSTRUCTION SET
// =========================================================================

#define DEFINE_FMA_VEC(name, opcode, w_val)                                                  \
    void X64Encoder::name(XMM dst, XMM src2, XMM src3, bool is_256) {                         \
        emit_vex(w_val, 2, 1, is_256, is_extended(dst), false,                              \
                 is_extended(src3), reg_id(src2));                                          \
        buffer_.emit8(opcode);                                                               \
        emit_modrm(3, reg_code(dst), reg_code(src3));                                        \
    }                                                                                        \
    void X64Encoder::name(XMM dst, XMM src2, const MemAddress& src3, bool is_256) {          \
        emit_vex(w_val, 2, 1, is_256, is_extended(dst),                                      \
                 is_extended(src3.index), is_extended(src3.base), reg_id(src2));             \
        buffer_.emit8(opcode);                                                               \
        emit_mem_operand(reg_code(dst), src3);                                               \
    }

DEFINE_FMA_VEC(vfmadd213ps, 0xA8, false)
DEFINE_FMA_VEC(vfmadd231ps, 0xB8, false)
DEFINE_FMA_VEC(vfmadd213pd, 0xA8, true)
DEFINE_FMA_VEC(vfmadd231pd, 0xB8, true)

#undef DEFINE_FMA_VEC

#define DEFINE_FMA_SCALAR(name, opcode, w_val)                                               \
    void X64Encoder::name(XMM dst, XMM src2, XMM src3) {                                     \
        emit_vex(w_val, 2, 1, false, is_extended(dst), false,                                \
                 is_extended(src3), reg_id(src2));                                          \
        buffer_.emit8(opcode);                                                               \
        emit_modrm(3, reg_code(dst), reg_code(src3));                                        \
    }                                                                                        \
    void X64Encoder::name(XMM dst, XMM src2, const MemAddress& src3) {                        \
        emit_vex(w_val, 2, 1, false, is_extended(dst),                                       \
                 is_extended(src3.index), is_extended(src3.base), reg_id(src2));             \
        buffer_.emit8(opcode);                                                               \
        emit_mem_operand(reg_code(dst), src3);                                               \
    }

DEFINE_FMA_SCALAR(vfmadd213ss, 0xA9, false)
DEFINE_FMA_SCALAR(vfmadd231ss, 0xB9, false)
DEFINE_FMA_SCALAR(vfmadd213sd, 0xA9, true)
DEFINE_FMA_SCALAR(vfmadd231sd, 0xB9, true)

#undef DEFINE_FMA_SCALAR

} // namespace brass::x64
