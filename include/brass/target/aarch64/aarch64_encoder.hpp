#pragma once

#include <brass/target/aarch64/aarch64_registers.hpp>
#include <brass/target/aarch64/aarch64_operands.hpp>
#include <brass/target/aarch64/code_buffer.hpp>
#include <brass/target/aarch64/aarch64_logical_imm.hpp>
#include <cstdint>
#include <cstddef>
#include <string>

namespace brass::aarch64 {

// brk immediates for the program errors the backend detects itself.
inline constexpr uint16_t kBrkIntegerDivideByZero = 0x0D0;

class AArch64Encoder {
public:
    explicit AArch64Encoder(CodeBuffer& buffer) noexcept : buffer_(buffer) {}

    CodeBuffer& buffer() noexcept { return buffer_; }
    const CodeBuffer& buffer() const noexcept { return buffer_; }

    // =========================================================================
    // ALU: ADD, ADDS, SUB, SUBS, CMP, CMN, NEG, NEGS
    // =========================================================================

    // ADD (64-bit & 32-bit)
    void add(GPR dst, GPR src1, GPR src2);
    void add32(GPR dst, GPR src1, GPR src2);
    void add(GPR dst, GPR src, uint32_t imm);
    void add32(GPR dst, GPR src, uint32_t imm);
    void add_shifted(GPR dst, GPR src1, GPR src2, ShiftType shift, uint8_t amount);
    void add32_shifted(GPR dst, GPR src1, GPR src2, ShiftType shift, uint8_t amount);
    void add_lsl(GPR dst, GPR src1, GPR src2, uint8_t amount);

    // ADDS (with flags)
    void adds(GPR dst, GPR src1, GPR src2);
    void adds32(GPR dst, GPR src1, GPR src2);
    void adds(GPR dst, GPR src, uint32_t imm);
    void adds32(GPR dst, GPR src, uint32_t imm);

    // SUB (64-bit & 32-bit)
    void sub(GPR dst, GPR src1, GPR src2);
    void sub32(GPR dst, GPR src1, GPR src2);
    void sub(GPR dst, GPR src, uint32_t imm);
    void sub32(GPR dst, GPR src, uint32_t imm);
    void sub_shifted(GPR dst, GPR src1, GPR src2, ShiftType shift, uint8_t amount);
    void sub32_shifted(GPR dst, GPR src1, GPR src2, ShiftType shift, uint8_t amount);

    // SUBS (with flags)
    void subs(GPR dst, GPR src1, GPR src2);
    void subs32(GPR dst, GPR src1, GPR src2);
    void subs(GPR dst, GPR src, uint32_t imm);
    void subs32(GPR dst, GPR src, uint32_t imm);

    // CMP (alias for SUBS XZR/WZR, src1, src2/imm)
    void cmp(GPR src1, GPR src2);
    void cmp32(GPR src1, GPR src2);
    void cmp(GPR src, uint32_t imm);
    void cmp32(GPR src, uint32_t imm);

    // CMN (alias for ADDS XZR/WZR, src1, src2/imm)
    void cmn(GPR src1, GPR src2);
    void cmn32(GPR src1, GPR src2);
    void cmn(GPR src, uint32_t imm);
    void cmn32(GPR src, uint32_t imm);

    // NEG (alias for SUB dst, XZR, src)
    void neg(GPR dst, GPR src);
    void neg32(GPR dst, GPR src);
    void negs(GPR dst, GPR src);
    void negs32(GPR dst, GPR src);

    // =========================================================================
    // Logical: AND, BIC, ORR, ORN, EOR, EON, TST, MVN
    // =========================================================================

    void and_(GPR dst, GPR src1, GPR src2);
    void and32(GPR dst, GPR src1, GPR src2);
    void bic(GPR dst, GPR src1, GPR src2);
    void bic32(GPR dst, GPR src1, GPR src2);
    void orr(GPR dst, GPR src1, GPR src2);
    void orr32(GPR dst, GPR src1, GPR src2);
    void orn(GPR dst, GPR src1, GPR src2);
    void orn32(GPR dst, GPR src1, GPR src2);
    void eor(GPR dst, GPR src1, GPR src2);
    void eor32(GPR dst, GPR src1, GPR src2);
    void eon(GPR dst, GPR src1, GPR src2);
    void eon32(GPR dst, GPR src1, GPR src2);

    // TST (alias for ANDS XZR/WZR, src1, src2)
    void tst(GPR src1, GPR src2);
    void tst32(GPR src1, GPR src2);

    // MVN (alias for ORN dst, XZR, src)
    void mvn(GPR dst, GPR src);
    void mvn32(GPR dst, GPR src);

    // Sequentially-consistent atomics (ARMv8.0 base: LDAR/STLR/LDAXR/STLXR)
    void ldar(GPR rt, GPR rn);
    void ldar32(GPR rt, GPR rn);
    void stlr(GPR rt, GPR rn);
    void stlr32(GPR rt, GPR rn);
    void ldaxr(GPR rt, GPR rn);
    void ldaxr32(GPR rt, GPR rn);
    void stlxr(GPR rs, GPR rt, GPR rn);
    void stlxr32(GPR rs, GPR rt, GPR rn);
    void isb();

    // Logical Immediates (ARMv8 Bitmask)
    static bool encode_logical_immediate(uint64_t val, bool is_64bit, uint32_t& n, uint32_t& immr, uint32_t& imms) noexcept {
        return ::brass::aarch64::encode_logical_immediate(val, is_64bit, n, immr, imms);
    }

    void and_imm(GPR dst, GPR src, uint64_t imm);
    void and32_imm(GPR dst, GPR src, uint32_t imm);
    void orr_imm(GPR dst, GPR src, uint64_t imm);
    void orr32_imm(GPR dst, GPR src, uint32_t imm);
    void eor_imm(GPR dst, GPR src, uint64_t imm);
    void eor32_imm(GPR dst, GPR src, uint32_t imm);
    void ands_imm(GPR dst, GPR src, uint64_t imm);
    void ands32_imm(GPR dst, GPR src, uint32_t imm);
    void tst_imm(GPR src, uint64_t imm);
    void tst32_imm(GPR src, uint32_t imm);

    // =========================================================================
    // Multiply & Divide
    // =========================================================================

    void mul(GPR dst, GPR src1, GPR src2);
    void mul32(GPR dst, GPR src1, GPR src2);
    void madd(GPR dst, GPR src1, GPR src2, GPR acc);
    void madd32(GPR dst, GPR src1, GPR src2, GPR acc);
    void msub(GPR dst, GPR src1, GPR src2, GPR acc);
    void msub32(GPR dst, GPR src1, GPR src2, GPR acc);
    void smulh(GPR dst, GPR src1, GPR src2);
    void umulh(GPR dst, GPR src1, GPR src2);
    void sdiv(GPR dst, GPR src1, GPR src2);
    void sdiv32(GPR dst, GPR src1, GPR src2);
    void udiv(GPR dst, GPR src1, GPR src2);
    void udiv32(GPR dst, GPR src1, GPR src2);

    // =========================================================================
    // Shifts and Bit Manipulation
    // =========================================================================

    void lsl(GPR dst, GPR src1, GPR src2);
    void lsl32(GPR dst, GPR src1, GPR src2);
    void lsl(GPR dst, GPR src, uint8_t shift);
    void lsl32(GPR dst, GPR src, uint8_t shift);

    void lsr(GPR dst, GPR src1, GPR src2);
    void lsr32(GPR dst, GPR src1, GPR src2);
    void lsr(GPR dst, GPR src, uint8_t shift);
    void lsr32(GPR dst, GPR src, uint8_t shift);

    void asr(GPR dst, GPR src1, GPR src2);
    void asr32(GPR dst, GPR src1, GPR src2);
    void asr(GPR dst, GPR src, uint8_t shift);
    void asr32(GPR dst, GPR src, uint8_t shift);

    void ror(GPR dst, GPR src1, GPR src2);
    void ror32(GPR dst, GPR src1, GPR src2);

    void clz(GPR dst, GPR src);
    void clz32(GPR dst, GPR src);
    void rbit(GPR dst, GPR src);
    void rbit32(GPR dst, GPR src);
    void rev(GPR dst, GPR src);
    void rev32(GPR dst, GPR src);
    void rev16(GPR dst, GPR src);

    // Sign/zero extend
    void sxtb(GPR dst, GPR src);
    void sxth(GPR dst, GPR src);
    void sxtw(GPR dst, GPR src);
    void uxtb(GPR dst, GPR src);
    void uxth(GPR dst, GPR src);

    // =========================================================================
    // Move & Constant Loading
    // =========================================================================

    void mov(GPR dst, GPR src);
    void mov32(GPR dst, GPR src);

    void movz(GPR dst, uint16_t imm, uint8_t hw_shift = 0);
    void movz32(GPR dst, uint16_t imm, uint8_t hw_shift = 0);
    void movk(GPR dst, uint16_t imm, uint8_t hw_shift = 0);
    void movk32(GPR dst, uint16_t imm, uint8_t hw_shift = 0);
    void movn(GPR dst, uint16_t imm, uint8_t hw_shift = 0);
    void movn32(GPR dst, uint16_t imm, uint8_t hw_shift = 0);

    // Full 64-bit/32-bit constant materialization
    static bool single_inst_mov_imm(uint64_t imm) noexcept;
    void mov(GPR dst, uint64_t imm);
    void mov32(GPR dst, uint32_t imm);

    // =========================================================================
    // Conditional Selection & Set
    // =========================================================================

    void csel(GPR dst, GPR src1, GPR src2, Condition cond);
    void csel32(GPR dst, GPR src1, GPR src2, Condition cond);
    void fcsel(FPR dst, FPR src1, FPR src2, Condition cond);
    void fcsel_s(FPR dst, FPR src1, FPR src2, Condition cond);
    void csinc(GPR dst, GPR src1, GPR src2, Condition cond);
    void csinc32(GPR dst, GPR src1, GPR src2, Condition cond);
    void csinv(GPR dst, GPR src1, GPR src2, Condition cond);
    void csinv32(GPR dst, GPR src1, GPR src2, Condition cond);
    void csneg(GPR dst, GPR src1, GPR src2, Condition cond);
    void csneg32(GPR dst, GPR src1, GPR src2, Condition cond);

    void cset(GPR dst, Condition cond);
    void cset32(GPR dst, Condition cond);
    void csetm(GPR dst, Condition cond);
    void csetm32(GPR dst, Condition cond);

    // =========================================================================
    // Control Flow: Branches, Calls, Returns
    // =========================================================================

    void b(Label target);
    void b(Condition cond, Label target);
    void b(const std::string& symbol);
    void bl(Label target);
    void bl(const std::string& symbol);
    void blr(GPR target);
    void br(GPR target);
    void ret(GPR target = GPR::LR);

    void cbz(GPR reg, Label target);
    void cbz32(GPR reg, Label target);
    void cbnz(GPR reg, Label target);
    // Test bit `bit` (0..63) of `reg` and branch if zero / non-zero (+-32 KB).
    void tbz(GPR reg, unsigned bit, Label target);
    void tbnz(GPR reg, unsigned bit, Label target);
    void cbnz32(GPR reg, Label target);

    // =========================================================================
    // Memory: Load & Store (GPR)
    // =========================================================================

    void ldr(GPR dst, const MemAddress& mem);
    void ldr32(GPR dst, const MemAddress& mem);
    void ldrb(GPR dst, const MemAddress& mem);
    void ldrh(GPR dst, const MemAddress& mem);
    void ldrsb(GPR dst, const MemAddress& mem);
    void ldrsh(GPR dst, const MemAddress& mem);
    void ldrsw(GPR dst, const MemAddress& mem);

    void str(GPR src, const MemAddress& mem);
    void str32(GPR src, const MemAddress& mem);
    void strb(GPR src, const MemAddress& mem);
    void strh(GPR src, const MemAddress& mem);

    void ldp(GPR dst1, GPR dst2, const MemAddress& mem);
    void ldp32(GPR dst1, GPR dst2, const MemAddress& mem);
    void stp(GPR src1, GPR src2, const MemAddress& mem);
    void stp32(GPR src1, GPR src2, const MemAddress& mem);

    // =========================================================================
    // Floating-Point & SIMD: Arithmetic, Conversions, Loads/Stores
    // =========================================================================

    // Double precision
    void fadd(FPR dst, FPR src1, FPR src2);
    void fsub(FPR dst, FPR src1, FPR src2);
    void fmul(FPR dst, FPR src1, FPR src2);
    void fdiv(FPR dst, FPR src1, FPR src2);
    void fmadd_d(FPR dst, FPR src1, FPR src2, FPR addend);
    void fsqrt(FPR dst, FPR src);
    void fabs(FPR dst, FPR src);
    void fneg(FPR dst, FPR src);
    void fmin(FPR dst, FPR src1, FPR src2);
    void fmax(FPR dst, FPR src1, FPR src2);
    void frintm(FPR dst, FPR src);
    void frintp(FPR dst, FPR src);
    void frinta(FPR dst, FPR src);
    void fcmp(FPR src1, FPR src2);
    void fcmp_zero(FPR src);

    // Single precision
    void fadd_s(FPR dst, FPR src1, FPR src2);
    void fsub_s(FPR dst, FPR src1, FPR src2);
    void fmul_s(FPR dst, FPR src1, FPR src2);
    void fdiv_s(FPR dst, FPR src1, FPR src2);
    void fmadd_s(FPR dst, FPR src1, FPR src2, FPR addend);
    void fsqrt_s(FPR dst, FPR src);
    void fabs_s(FPR dst, FPR src);
    void fneg_s(FPR dst, FPR src);
    void fmin_s(FPR dst, FPR src1, FPR src2);
    void fmax_s(FPR dst, FPR src1, FPR src2);
    void frintm_s(FPR dst, FPR src);
    void frintp_s(FPR dst, FPR src);
    void frinta_s(FPR dst, FPR src);
    void fcmp_s(FPR src1, FPR src2);
    void fcmp_zero_s(FPR src);

    // Moves & Conversions
    static bool encode_fp64_imm8(uint64_t bits, uint8_t& out_imm8) noexcept;
    static bool encode_fp32_imm8(uint32_t bits, uint8_t& out_imm8) noexcept;
    void fmov(FPR dst, FPR src);
    void fmov_s(FPR dst, FPR src);
    void fmov_imm(FPR dst, uint8_t imm8);
    void fmov_imm_s(FPR dst, uint8_t imm8);
    void movi_zero(FPR dst);
    void fmov_to_gpr(GPR dst, FPR src);
    void fmov_from_gpr(FPR dst, GPR src);
    void fmov_to_gpr32(GPR dst, FPR src);
    void fmov_from_gpr32(FPR dst, GPR src);

    void fcvt_d_s(FPR dst, FPR src); // f32 -> f64
    void fcvt_s_d(FPR dst, FPR src); // f64 -> f32
    void fcvt_s_h(FPR dst, FPR src); // f16 -> f32
    void fcvt_h_s(FPR dst, FPR src); // f32 -> f16

    void scvtf_d(FPR dst, GPR src);  // i64 -> f64
    void scvtf_s(FPR dst, GPR src);  // i64 -> f32
    void scvtf_d32(FPR dst, GPR src);// i32 -> f64
    void scvtf_s32(FPR dst, GPR src);// i32 -> f32

    void fcvtzs_d(GPR dst, FPR src); // f64 -> i64
    void fcvtzs_d32(GPR dst, FPR src);// f64 -> i32
    void fcvtzs_s(GPR dst, FPR src); // f32 -> i64
    void fcvtzs_s32(GPR dst, FPR src);// f32 -> i32

    // FP Memory
    void ldr(FPR dst, const MemAddress& mem);    // 64-bit Dd
    void ldr_s(FPR dst, const MemAddress& mem);  // 32-bit Sd
    void ldr_q(FPR dst, const MemAddress& mem);  // 128-bit Qd
    void ldr_literal(GPR dst, Label target, uint64_t fallback_imm);
    void ldr_literal(FPR dst, Label target, uint64_t fallback_imm);
    void ldr_literal_s(FPR dst, Label target, uint32_t fallback_imm);
    void str(FPR src, const MemAddress& mem);    // 64-bit Dd
    void str_s(FPR src, const MemAddress& mem);  // 32-bit Sd
    void str_q(FPR src, const MemAddress& mem);  // 128-bit Qd

    void ldp(FPR dst1, FPR dst2, const MemAddress& mem);   // Dd pair
    void stp(FPR src1, FPR src2, const MemAddress& mem);   // Dd pair
    void ldp_s(FPR dst1, FPR dst2, const MemAddress& mem); // Sd pair
    void stp_s(FPR src1, FPR src2, const MemAddress& mem); // Sd pair
    void ldp_q(FPR dst1, FPR dst2, const MemAddress& mem); // Qd pair
    void stp_q(FPR src1, FPR src2, const MemAddress& mem); // Qd pair

    // 128-bit SIMD Vector (Float)
    void vec_fadd_4s(FPR dst, FPR src1, FPR src2);
    void vec_fsub_4s(FPR dst, FPR src1, FPR src2);
    void vec_fmul_4s(FPR dst, FPR src1, FPR src2);
    void vec_fdiv_4s(FPR dst, FPR src1, FPR src2);
    void vec_fmla_4s(FPR dst, FPR src1, FPR src2);
    void vec_fmin_4s(FPR dst, FPR src1, FPR src2);
    void vec_fmax_4s(FPR dst, FPR src1, FPR src2);
    void vec_fneg_4s(FPR dst, FPR src);
    void vec_fsqrt_4s(FPR dst, FPR src);

    void vec_fadd_2d(FPR dst, FPR src1, FPR src2);
    void vec_fsub_2d(FPR dst, FPR src1, FPR src2);
    void vec_fmul_2d(FPR dst, FPR src1, FPR src2);
    void vec_fdiv_2d(FPR dst, FPR src1, FPR src2);
    void vec_fmla_2d(FPR dst, FPR src1, FPR src2);
    void vec_fmin_2d(FPR dst, FPR src1, FPR src2);
    void vec_fmax_2d(FPR dst, FPR src1, FPR src2);
    void vec_fneg_2d(FPR dst, FPR src);
    void vec_fsqrt_2d(FPR dst, FPR src);

    // 128-bit SIMD Vector (Integer & Bitwise)
    void vec_add_16b(FPR dst, FPR src1, FPR src2);
    void vec_add_8h(FPR dst, FPR src1, FPR src2);
    void vec_sub_16b(FPR dst, FPR src1, FPR src2);
    void vec_sub_8h(FPR dst, FPR src1, FPR src2);
    void vec_mul_16b(FPR dst, FPR src1, FPR src2);
    void vec_mul_8h(FPR dst, FPR src1, FPR src2);
    void vec_smin_16b(FPR dst, FPR src1, FPR src2);
    void vec_smin_8h(FPR dst, FPR src1, FPR src2);
    void vec_smax_16b(FPR dst, FPR src1, FPR src2);
    void vec_smax_8h(FPR dst, FPR src1, FPR src2);
    void vec_umin_16b(FPR dst, FPR src1, FPR src2);
    void vec_umin_8h(FPR dst, FPR src1, FPR src2);
    void vec_neg_16b(FPR dst, FPR src);
    void vec_neg_8h(FPR dst, FPR src);
    void vec_dup_16b(FPR dst, GPR src);
    void vec_dup_8h(FPR dst, GPR src);
    void vec_ins_b(FPR dst, GPR src, uint8_t lane);
    void vec_ins_h(FPR dst, GPR src, uint8_t lane);
    void vec_umov_b(GPR dst, FPR src, uint8_t lane);
    void vec_umov_h(GPR dst, FPR src, uint8_t lane);
    void vec_add_4s(FPR dst, FPR src1, FPR src2);
    void vec_sub_4s(FPR dst, FPR src1, FPR src2);
    void vec_mul_4s(FPR dst, FPR src1, FPR src2);
    void vec_smin_4s(FPR dst, FPR src1, FPR src2);
    void vec_smax_4s(FPR dst, FPR src1, FPR src2);
    void vec_add_2d(FPR dst, FPR src1, FPR src2);
    void vec_sub_2d(FPR dst, FPR src1, FPR src2);
    void vec_and(FPR dst, FPR src1, FPR src2);
    void vec_orr(FPR dst, FPR src1, FPR src2);
    void vec_eor(FPR dst, FPR src1, FPR src2);
    void cnt_8b(FPR dst, FPR src);
    void uaddlv_h(FPR dst, FPR src);

    // Lane masks and selection: FCMGT / CMGT set a lane to all ones where
    // src1 > src2 (signed for CMGT, false for an unordered pair for FCMGT);
    // BSL keeps dst's lane mask and takes src1 where it is set, src2 where
    // it is clear.
    void vec_fcmgt_4s(FPR dst, FPR src1, FPR src2);
    void vec_fcmgt_2d(FPR dst, FPR src1, FPR src2);
    void vec_cmgt_4s(FPR dst, FPR src1, FPR src2);
    void vec_cmgt_2d(FPR dst, FPR src1, FPR src2);
    void vec_bsl(FPR dst, FPR src1, FPR src2);
    void vec_not(FPR dst, FPR src);
    void vec_neg_4s(FPR dst, FPR src);
    void vec_neg_2d(FPR dst, FPR src);
    // DUP Vd.4S, Wn / DUP Vd.2D, Xn: every lane a copy of the GPR's bits.
    void vec_dup_4s(FPR dst, GPR src);
    void vec_dup_2d(FPR dst, GPR src);

    // Floating-point vector rounding (FRINTN/FRINTM/FRINTP/FRINTZ .4S/.2D).
    void vec_frintn_4s(FPR dst, FPR src);
    void vec_frintn_2d(FPR dst, FPR src);
    void vec_frintm_4s(FPR dst, FPR src);
    void vec_frintm_2d(FPR dst, FPR src);
    void vec_frintp_4s(FPR dst, FPR src);
    void vec_frintp_2d(FPR dst, FPR src);
    void vec_frintz_4s(FPR dst, FPR src);
    void vec_frintz_2d(FPR dst, FPR src);

    // Vector conversions & narrowing/widening.
    void vec_fcvtzs_4s(FPR dst, FPR src);
    void vec_fcvtzs_2d(FPR dst, FPR src);
    void vec_scvtf_4s(FPR dst, FPR src);
    void vec_scvtf_2d(FPR dst, FPR src);
    void vec_ucvtf_4s(FPR dst, FPR src);
    void vec_ucvtf_2d(FPR dst, FPR src);
    void vec_fcvtl_2d(FPR dst, FPR src);
    void vec_fcvtl2_2d(FPR dst, FPR src);
    void vec_fcvtn_2s(FPR dst, FPR src);
    void vec_fcvtn2_4s(FPR dst, FPR src);
    void vec_sxtl_2d(FPR dst, FPR src);
    void vec_sxtl2_2d(FPR dst, FPR src);
    void vec_xtn_2s(FPR dst, FPR src);
    void vec_xtn2_4s(FPR dst, FPR src);
    void vec_sqxtn_2s(FPR dst, FPR src);
    void vec_sqxtn2_4s(FPR dst, FPR src);

    // Vector register & immediate shifts.
    void vec_ushl_16b(FPR dst, FPR src1, FPR src2);
    void vec_ushl_8h(FPR dst, FPR src1, FPR src2);
    void vec_ushl_4s(FPR dst, FPR src1, FPR src2);
    void vec_ushl_2d(FPR dst, FPR src1, FPR src2);
    void vec_sshl_16b(FPR dst, FPR src1, FPR src2);
    void vec_sshl_8h(FPR dst, FPR src1, FPR src2);
    void vec_sshl_4s(FPR dst, FPR src1, FPR src2);
    void vec_sshl_2d(FPR dst, FPR src1, FPR src2);
    void vec_shl_imm_16b(FPR dst, FPR src, uint8_t shift);
    void vec_shl_imm_8h(FPR dst, FPR src, uint8_t shift);
    void vec_shl_imm_4s(FPR dst, FPR src, uint8_t shift);
    void vec_shl_imm_2d(FPR dst, FPR src, uint8_t shift);
    void vec_ushr_imm_16b(FPR dst, FPR src, uint8_t shift);
    void vec_ushr_imm_8h(FPR dst, FPR src, uint8_t shift);
    void vec_ushr_imm_4s(FPR dst, FPR src, uint8_t shift);
    void vec_ushr_imm_2d(FPR dst, FPR src, uint8_t shift);
    void vec_sshr_imm_16b(FPR dst, FPR src, uint8_t shift);
    void vec_sshr_imm_8h(FPR dst, FPR src, uint8_t shift);
    void vec_sshr_imm_4s(FPR dst, FPR src, uint8_t shift);
    void vec_sshr_imm_2d(FPR dst, FPR src, uint8_t shift);

    // Vector compares, bitwise insert-if-false, clamping & lane helpers.
    void vec_cmeq_16b(FPR dst, FPR src1, FPR src2);
    void vec_cmeq_8h(FPR dst, FPR src1, FPR src2);
    void vec_cmeq_4s(FPR dst, FPR src1, FPR src2);
    void vec_cmeq_2d(FPR dst, FPR src1, FPR src2);
    void vec_cmgt_16b(FPR dst, FPR src1, FPR src2);
    void vec_cmgt_8h(FPR dst, FPR src1, FPR src2);
    void vec_cmge_16b(FPR dst, FPR src1, FPR src2);
    void vec_cmge_8h(FPR dst, FPR src1, FPR src2);
    void vec_cmge_4s(FPR dst, FPR src1, FPR src2);
    void vec_cmge_2d(FPR dst, FPR src1, FPR src2);
    void vec_cmhi_4s(FPR dst, FPR src1, FPR src2);
    void vec_cmhi_2d(FPR dst, FPR src1, FPR src2);
    void vec_cmhs_4s(FPR dst, FPR src1, FPR src2);
    void vec_cmhs_2d(FPR dst, FPR src1, FPR src2);
    void vec_fcmeq_4s(FPR dst, FPR src1, FPR src2);
    void vec_fcmeq_2d(FPR dst, FPR src1, FPR src2);
    void vec_fcmge_4s(FPR dst, FPR src1, FPR src2);
    void vec_fcmge_2d(FPR dst, FPR src1, FPR src2);
    void vec_cmlt_zero_16b(FPR dst, FPR src);
    void vec_cmlt_zero_8h(FPR dst, FPR src);
    void vec_cmlt_zero_4s(FPR dst, FPR src);
    void vec_cmlt_zero_2d(FPR dst, FPR src);
    void vec_bif(FPR dst, FPR src1, FPR src2);
    void vec_umin_4s(FPR dst, FPR src1, FPR src2);
    void vec_umaxv_16b(FPR dst, FPR src);
    void vec_umaxv_8h(FPR dst, FPR src);
    void vec_umaxv_4s(FPR dst, FPR src);
    void vec_dup_d1(FPR dst, FPR src);
    void vec_ins_d1(FPR dst, FPR src);
    void vec_movi_16b(FPR dst, uint8_t imm8);
    void vec_movi_8h(FPR dst, uint8_t imm8, uint8_t lsl_bits = 0);
    void vec_movi_4s(FPR dst, uint8_t imm8, uint8_t lsl_bits = 0);

    // =========================================================================
    // System & Miscellaneous
    // =========================================================================

    void nop();
    void brk(uint16_t imm = 0);
    // cbnz reg, ok; brk #imm; ok: -- the guard in front of every integer
    // division (sdiv/udiv return 0 for a zero divisor, where MIR defines
    // division by zero as a program error, like the x64 #DE fault).
    void brk_if_zero(GPR reg, bool is_64bit, uint16_t imm);
    void adr(GPR dst, Label target);

    // The address of `symbol`, through its GOT slot:
    //   adrp dst, :got:symbol            (GotPage21)
    //   ldr  dst, [dst, :got_lo12:symbol] (GotLo12)
    // An image writer relaxes the pair to adrp + add for a symbol the image
    // defines; an import is read from the slot the loader binds.
    void load_symbol_address(GPR dst, const std::string& symbol);

    // Load a 64-bit word stored directly at `symbol` (e.g. an indirect call entry cell):
    //   adrp dst, symbol@PAGE
    //   ldr  dst, [dst, symbol@PAGEOFF]
    void load_symbol_u64(GPR dst, const std::string& symbol);

private:
    CodeBuffer& buffer_;

    // B.cond / CBZ / CBNZ / TBZ / TBNZ to a label, relaxed to the long form
    // (inverted short branch over `b target`) when the label is, or on an
    // earlier emission pass turned out to be, out of the short range.
    void emit_short_branch(uint32_t inst, FixupKind kind, Label target);

    void emit_add_sub_imm(bool is_64, bool is_sub, bool set_flags, GPR dst, GPR src, uint32_t imm);
    void emit_logical_imm(uint32_t opc, bool is_64, GPR dst, GPR src, uint64_t imm);
    void emit_load_store_imm(bool is_load, uint8_t size_bytes, bool is_signed, GPR reg, const MemAddress& mem);
    void emit_load_store_pair(bool is_load, bool is_64, GPR reg1, GPR reg2, const MemAddress& mem);
};

} // namespace brass::aarch64
