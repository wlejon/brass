#include <brass/target/x64/x64_encoder.hpp>

namespace brass::x64 {

// =========================================================================
// 128-BIT SIMD VECTOR INSTRUCTIONS (SSE / SSE2 / SSE4.1, or their VEX.128 form)
//
// set_vex(true) is a function compiled for AVX: every instruction here then
// goes out VEX-encoded, with the destination as its first source where the
// two-address form reads it. A function holding a 256-bit value may not mix in
// legacy SSE: on Intel each legacy instruction met with a register's upper
// half in use costs on the order of 100 cycles, and so does the next VEX one
// (a kernel with movd, pinsrd and pextrd in its 256-bit loop ran 20 times
// slower on a Xeon than on an EPYC).
// =========================================================================

namespace {

// The prefix (VEX.pp) and opcode map (VEX.mmmmm) of an instruction.
constexpr uint8_t kNP = 0, k66 = 1, kF3 = 2, kF2 = 3;
constexpr uint8_t k0F = 1, k0F38 = 2, k0F3A = 3;

} // namespace

void X64Encoder::emit_simd_opcode(uint8_t pp, uint8_t map, uint8_t opcode, bool w, bool r, bool x, bool b, uint8_t vvvv) {
    if (vex_) {
        emit_vex(w, map, pp, false, r, x, b, vvvv);
    } else {
        if (pp == k66) buffer_.emit8(0x66);
        else if (pp == kF3) buffer_.emit8(0xF3);
        else if (pp == kF2) buffer_.emit8(0xF2);
        emit_rex(w, r, x, b);
        buffer_.emit8(0x0F);
        if (map == k0F38) buffer_.emit8(0x38);
        else if (map == k0F3A) buffer_.emit8(0x3A);
    }
    buffer_.emit8(opcode);
}

void X64Encoder::emit_simd(uint8_t pp, uint8_t map, uint8_t opcode, bool w, uint8_t reg, uint8_t rm, uint8_t vvvv, int imm) {
    emit_simd_opcode(pp, map, opcode, w, (reg & 8) != 0, false, (rm & 8) != 0, vvvv);
    emit_modrm(3, reg & 7, rm & 7);
    if (imm >= 0) buffer_.emit8(static_cast<uint8_t>(imm));
}

void X64Encoder::emit_simd(uint8_t pp, uint8_t map, uint8_t opcode, bool w, uint8_t reg, const MemAddress& rm, uint8_t vvvv) {
    emit_simd_opcode(pp, map, opcode, w, (reg & 8) != 0, is_extended(rm.index), is_extended(rm.base), vvvv);
    emit_mem_operand(reg & 7, rm);
}

namespace {

constexpr uint8_t num(XMM r) { return static_cast<uint8_t>(r); }
constexpr uint8_t num(GPR r) { return static_cast<uint8_t>(r); }

} // namespace

// -------------------------------------------------------------------------
// Moves
// -------------------------------------------------------------------------

void X64Encoder::movaps(XMM dst, XMM src) { emit_simd(kNP, k0F, 0x28, false, num(dst), num(src)); }
void X64Encoder::movaps(XMM dst, const MemAddress& src) { emit_simd(kNP, k0F, 0x28, false, num(dst), src); }
void X64Encoder::movaps(const MemAddress& dst, XMM src) { emit_simd(kNP, k0F, 0x29, false, num(src), dst); }
void X64Encoder::movups(XMM dst, XMM src) { emit_simd(kNP, k0F, 0x10, false, num(dst), num(src)); }

void X64Encoder::movd(XMM dst, GPR src) { emit_simd(k66, k0F, 0x6E, false, num(dst), num(src)); }
void X64Encoder::movd(GPR dst, XMM src) { emit_simd(k66, k0F, 0x7E, false, num(src), num(dst)); }
void X64Encoder::movd(XMM dst, const MemAddress& src) { emit_simd(k66, k0F, 0x6E, false, num(dst), src); }
void X64Encoder::movd(const MemAddress& dst, XMM src) { emit_simd(k66, k0F, 0x7E, false, num(src), dst); }

void X64Encoder::movq(XMM dst, GPR src) { emit_simd(k66, k0F, 0x6E, true, num(dst), num(src)); }
void X64Encoder::movq(GPR dst, XMM src) { emit_simd(k66, k0F, 0x7E, true, num(src), num(dst)); }
void X64Encoder::movq(XMM dst, const MemAddress& src) { emit_simd(kF3, k0F, 0x7E, false, num(dst), src); }
void X64Encoder::movq(const MemAddress& dst, XMM src) { emit_simd(k66, k0F, 0xD6, false, num(src), dst); }
void X64Encoder::movq(XMM dst, XMM src) { emit_simd(kF3, k0F, 0x7E, false, num(dst), num(src)); }

// -------------------------------------------------------------------------
// dst = dst op src
// -------------------------------------------------------------------------

#define DEFINE_BINOP(name, pp, map, opcode)                                  \
    void X64Encoder::name(XMM dst, XMM src) {                                \
        emit_simd(pp, map, opcode, false, num(dst), num(src), num(dst));     \
    }                                                                         \
    void X64Encoder::name(XMM dst, const MemAddress& src) {                  \
        emit_simd(pp, map, opcode, false, num(dst), src, num(dst));          \
    }

// Float vectors (f32x4)
DEFINE_BINOP(addps, kNP, k0F, 0x58)
DEFINE_BINOP(subps, kNP, k0F, 0x5C)
DEFINE_BINOP(mulps, kNP, k0F, 0x59)
DEFINE_BINOP(divps, kNP, k0F, 0x5E)
DEFINE_BINOP(minps, kNP, k0F, 0x5D)
DEFINE_BINOP(maxps, kNP, k0F, 0x5F)
DEFINE_BINOP(xorps, kNP, k0F, 0x57)

// Double vectors (f64x2)
DEFINE_BINOP(addpd, k66, k0F, 0x58)
DEFINE_BINOP(subpd, k66, k0F, 0x5C)
DEFINE_BINOP(mulpd, k66, k0F, 0x59)
DEFINE_BINOP(divpd, k66, k0F, 0x5E)
DEFINE_BINOP(minpd, k66, k0F, 0x5D)
DEFINE_BINOP(maxpd, k66, k0F, 0x5F)

// Integer vectors (i8x16, i16x8, i32x4 & i64x2)
DEFINE_BINOP(paddb, k66, k0F, 0xFC)
DEFINE_BINOP(psubb, k66, k0F, 0xF8)
DEFINE_BINOP(paddw, k66, k0F, 0xFD)
DEFINE_BINOP(psubw, k66, k0F, 0xF9)
DEFINE_BINOP(pmullw, k66, k0F, 0xD5)
DEFINE_BINOP(pminsw, k66, k0F, 0xEA)
DEFINE_BINOP(pmaxsw, k66, k0F, 0xEE)
DEFINE_BINOP(punpcklbw, k66, k0F, 0x60)
DEFINE_BINOP(paddd, k66, k0F, 0xFE)
DEFINE_BINOP(psubd, k66, k0F, 0xFA)
DEFINE_BINOP(paddq, k66, k0F, 0xD4)
DEFINE_BINOP(psubq, k66, k0F, 0xFB)
DEFINE_BINOP(pcmpeqd, k66, k0F, 0x76)
DEFINE_BINOP(pminsb, k66, k0F38, 0x38)
DEFINE_BINOP(pmaxsb, k66, k0F38, 0x3C)
DEFINE_BINOP(pmulld, k66, k0F38, 0x40)
DEFINE_BINOP(pminsd, k66, k0F38, 0x39)
DEFINE_BINOP(pmaxsd, k66, k0F38, 0x3D)

// Bitwise vectors
DEFINE_BINOP(pand, k66, k0F, 0xDB)
DEFINE_BINOP(por, k66, k0F, 0xEB)
DEFINE_BINOP(pxor, k66, k0F, 0xEF)
DEFINE_BINOP(pandn, k66, k0F, 0xDF)

#undef DEFINE_BINOP

// Square roots read only their source.
void X64Encoder::sqrtps(XMM dst, XMM src) { emit_simd(kNP, k0F, 0x51, false, num(dst), num(src)); }
void X64Encoder::sqrtps(XMM dst, const MemAddress& src) { emit_simd(kNP, k0F, 0x51, false, num(dst), src); }
void X64Encoder::sqrtpd(XMM dst, XMM src) { emit_simd(k66, k0F, 0x51, false, num(dst), num(src)); }
void X64Encoder::sqrtpd(XMM dst, const MemAddress& src) { emit_simd(k66, k0F, 0x51, false, num(dst), src); }

// -------------------------------------------------------------------------
// Shifts by an immediate: the opcode extension is in ModRM.reg, and VEX.vvvv
// is the destination.
// -------------------------------------------------------------------------

void X64Encoder::psrlw(XMM dst, uint8_t imm) { emit_simd(k66, k0F, 0x71, false, 2, num(dst), num(dst), imm); }
void X64Encoder::psraw(XMM dst, uint8_t imm) { emit_simd(k66, k0F, 0x71, false, 4, num(dst), num(dst), imm); }
void X64Encoder::psllw(XMM dst, uint8_t imm) { emit_simd(k66, k0F, 0x71, false, 6, num(dst), num(dst), imm); }
void X64Encoder::psrad(XMM dst, uint8_t imm) { emit_simd(k66, k0F, 0x72, false, 4, num(dst), num(dst), imm); }
void X64Encoder::pslld(XMM dst, uint8_t imm) { emit_simd(k66, k0F, 0x72, false, 6, num(dst), num(dst), imm); }
void X64Encoder::psllq(XMM dst, uint8_t imm) { emit_simd(k66, k0F, 0x73, false, 6, num(dst), num(dst), imm); }

// -------------------------------------------------------------------------
// Shuffles & broadcast
// -------------------------------------------------------------------------

void X64Encoder::shufps(XMM dst, XMM src, uint8_t imm) { emit_simd(kNP, k0F, 0xC6, false, num(dst), num(src), num(dst), imm); }
void X64Encoder::shufpd(XMM dst, XMM src, uint8_t imm) { emit_simd(k66, k0F, 0xC6, false, num(dst), num(src), num(dst), imm); }
void X64Encoder::pshufd(XMM dst, XMM src, uint8_t imm) { emit_simd(k66, k0F, 0x70, false, num(dst), num(src), 0, imm); }
void X64Encoder::pshuflw(XMM dst, XMM src, uint8_t imm) { emit_simd(kF2, k0F, 0x70, false, num(dst), num(src), 0, imm); }
void X64Encoder::movddup(XMM dst, XMM src) { emit_simd(kF2, k0F, 0x12, false, num(dst), num(src)); }

// -------------------------------------------------------------------------
// Lane insert & extract
// -------------------------------------------------------------------------

void X64Encoder::pinsrb(XMM dst, GPR src, uint8_t lane) { emit_simd(k66, k0F3A, 0x20, false, num(dst), num(src), num(dst), lane); }
void X64Encoder::pinsrw(XMM dst, GPR src, uint8_t lane) { emit_simd(k66, k0F, 0xC4, false, num(dst), num(src), num(dst), lane); }
void X64Encoder::pinsrd(XMM dst, GPR src, uint8_t lane) { emit_simd(k66, k0F3A, 0x22, false, num(dst), num(src), num(dst), lane); }
void X64Encoder::pinsrq(XMM dst, GPR src, uint8_t lane) { emit_simd(k66, k0F3A, 0x22, true, num(dst), num(src), num(dst), lane); }
void X64Encoder::insertps(XMM dst, XMM src, uint8_t imm) { emit_simd(k66, k0F3A, 0x21, false, num(dst), num(src), num(dst), imm); }

void X64Encoder::pextrb(GPR dst, XMM src, uint8_t lane) { emit_simd(k66, k0F3A, 0x14, false, num(src), num(dst), 0, lane); }
void X64Encoder::pextrw(GPR dst, XMM src, uint8_t lane) { emit_simd(k66, k0F, 0xC5, false, num(dst), num(src), 0, lane); }
void X64Encoder::pextrd(GPR dst, XMM src, uint8_t lane) { emit_simd(k66, k0F3A, 0x16, false, num(src), num(dst), 0, lane); }
void X64Encoder::pextrq(GPR dst, XMM src, uint8_t lane) { emit_simd(k66, k0F3A, 0x16, true, num(src), num(dst), 0, lane); }
void X64Encoder::extractps(GPR dst, XMM src, uint8_t lane) { emit_simd(k66, k0F3A, 0x17, false, num(src), num(dst), 0, lane); }

} // namespace brass::x64
