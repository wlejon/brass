#pragma once

#include <brass/core/scratch_alloc.hpp>

#include <brass/target/x64/x64_registers.hpp>
#include <brass/target/x64/x64_operands.hpp>
#include <brass/target/x64/code_buffer.hpp>
#include <brass/target/aarch64/aarch64_registers.hpp>
#include <brass/target/calling_conv.hpp>
#include <brass/mir/types.hpp>
#include <brass/mir/instruction.hpp>
#include <cstdint>
#include <cstddef>
#include <deque>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>
#include <memory>
#include <unordered_map>
#include <iosfwd>

namespace brass::codegen {

enum class RegClass : uint8_t {
    GPR,
    XMM
};

std::string_view to_string(RegClass rc) noexcept;

struct VReg {
    static constexpr uint32_t kInvalid = UINT32_MAX;

    uint32_t id = kInvalid;
    RegClass reg_class = RegClass::GPR;
    uint8_t size = 8; // in bytes: 4 or 8
    // A GC root while live: a gcref, or a tagged value (then is_tagged too).
    // Both are rooted the same way; the stack map records which it is.
    bool is_gcref = false;
    bool is_tagged = false;

    constexpr bool is_valid() const noexcept { return id != kInvalid; }
    constexpr bool is_gpr() const noexcept { return reg_class == RegClass::GPR; }
    constexpr bool is_xmm() const noexcept { return reg_class == RegClass::XMM; }
    constexpr bool is_32() const noexcept { return size == 4; }
    constexpr bool is_64() const noexcept { return size == 8; }
    constexpr bool is_128() const noexcept { return size == 16; }
    constexpr bool is_256() const noexcept { return size == 32; }

    constexpr bool operator==(const VReg& other) const noexcept = default;
    constexpr bool operator!=(const VReg& other) const noexcept = default;
};

struct PReg {
    static constexpr uint8_t kInvalid = 0xFF;

    RegClass reg_class = RegClass::GPR;
    uint8_t code = kInvalid; // 0..31

    constexpr bool is_valid() const noexcept { return code != kInvalid; }
    constexpr bool is_gpr() const noexcept { return reg_class == RegClass::GPR && is_valid(); }
    constexpr bool is_xmm() const noexcept { return reg_class == RegClass::XMM && is_valid(); }

    constexpr x64::GPR as_gpr() const noexcept {
        return is_gpr() ? static_cast<x64::GPR>(code) : x64::GPR::None;
    }
    constexpr x64::XMM as_xmm() const noexcept {
        return is_xmm() ? static_cast<x64::XMM>(code) : x64::XMM::None;
    }

    constexpr aarch64::GPR as_aarch64_gpr() const noexcept {
        return is_gpr() ? static_cast<aarch64::GPR>(code) : aarch64::GPR::None;
    }
    constexpr aarch64::FPR as_aarch64_fpr() const noexcept {
        return is_xmm() ? static_cast<aarch64::FPR>(code) : aarch64::FPR::None;
    }

    static constexpr PReg gpr(x64::GPR r) noexcept {
        PReg p;
        p.reg_class = RegClass::GPR;
        p.code = static_cast<uint8_t>(r);
        return p;
    }

    static constexpr PReg xmm(x64::XMM r) noexcept {
        PReg p;
        p.reg_class = RegClass::XMM;
        p.code = static_cast<uint8_t>(r);
        return p;
    }

    static constexpr PReg aarch64_gpr(aarch64::GPR r) noexcept {
        PReg p;
        p.reg_class = RegClass::GPR;
        p.code = static_cast<uint8_t>(r);
        return p;
    }

    static constexpr PReg aarch64_fpr(aarch64::FPR r) noexcept {
        PReg p;
        p.reg_class = RegClass::XMM; // XMM represents vector/floating-point register class
        p.code = static_cast<uint8_t>(r);
        return p;
    }

    constexpr bool operator==(const PReg& other) const noexcept = default;
    constexpr bool operator!=(const PReg& other) const noexcept = default;
};

enum class LirOperandKind : uint8_t {
    None,
    VReg,
    PReg,
    ImmInt,
    ImmFloat,
    Mem,
    SpillSlot,
    LocalSlot,
    Label,
    Symbol,
    Condition
};

std::string_view to_string(LirOperandKind kind) noexcept;

struct LirMem {
    VReg base_vreg;
    VReg index_vreg;
    int32_t disp = 0;
    PReg base_preg;
    PReg index_preg;
    x64::Scale scale = x64::Scale::One;
    std::string_view rip_symbol;

    bool has_base() const noexcept { return base_vreg.is_valid() || base_preg.is_valid(); }
    bool has_index() const noexcept { return index_vreg.is_valid() || index_preg.is_valid(); }
    bool operator==(const LirMem& other) const noexcept = default;
};

struct LirOperand {
    LirOperandKind kind = LirOperandKind::None;
    uint8_t size = 8; // operand size in bytes
    union {
        uint64_t raw_zero_ = 0;
        VReg vreg_val;
        PReg preg_val;
        int64_t imm_int;
        double imm_float;
        LirMem mem_val;
        int32_t spill_slot;
        int32_t local_offset;
        uint32_t label_id;
        std::string_view symbol_name;
        x64::Condition cond;
    };

    constexpr LirOperand() noexcept = default;

    static inline LirOperand vreg(VReg v, uint8_t sz = 8) noexcept {
        LirOperand op;
        op.kind = LirOperandKind::VReg;
        op.size = sz;
        op.vreg_val = v;
        return op;
    }
    static inline LirOperand preg(PReg p, uint8_t sz = 8) noexcept {
        LirOperand op;
        op.kind = LirOperandKind::PReg;
        op.size = sz;
        op.preg_val = p;
        return op;
    }
    static inline LirOperand preg_gpr(x64::GPR g, uint8_t sz = 8) noexcept {
        return preg(PReg::gpr(g), sz);
    }
    static inline LirOperand preg_xmm(x64::XMM x, uint8_t sz = 8) noexcept {
        return preg(PReg::xmm(x), sz);
    }
    static inline LirOperand preg_aarch64_gpr(aarch64::GPR g, uint8_t sz = 8) noexcept {
        return preg(PReg::aarch64_gpr(g), sz);
    }
    static inline LirOperand preg_aarch64_fpr(aarch64::FPR f, uint8_t sz = 8) noexcept {
        return preg(PReg::aarch64_fpr(f), sz);
    }
    static inline LirOperand imm(int64_t v, uint8_t sz = 8) noexcept {
        LirOperand op;
        op.kind = LirOperandKind::ImmInt;
        op.size = sz;
        op.imm_int = v;
        return op;
    }
    static inline LirOperand imm32(int32_t v) noexcept { return imm(v, 4); }
    static inline LirOperand imm_f64(double v) noexcept {
        LirOperand op;
        op.kind = LirOperandKind::ImmFloat;
        op.size = 8;
        op.imm_float = v;
        return op;
    }
    static inline LirOperand mem(VReg base, int32_t disp = 0, uint8_t sz = 8) noexcept {
        LirOperand op;
        op.kind = LirOperandKind::Mem;
        op.size = sz;
        op.mem_val = LirMem{};
        op.mem_val.base_vreg = base;
        op.mem_val.disp = disp;
        return op;
    }
    static inline LirOperand mem(PReg base, int32_t disp = 0, uint8_t sz = 8) noexcept {
        LirOperand op;
        op.kind = LirOperandKind::Mem;
        op.size = sz;
        op.mem_val = LirMem{};
        op.mem_val.base_preg = base;
        op.mem_val.disp = disp;
        return op;
    }
    static inline LirOperand mem(VReg base, VReg index, x64::Scale scale = x64::Scale::One, int32_t disp = 0, uint8_t sz = 8) noexcept {
        LirOperand op;
        op.kind = LirOperandKind::Mem;
        op.size = sz;
        op.mem_val = LirMem{};
        op.mem_val.base_vreg = base;
        op.mem_val.index_vreg = index;
        op.mem_val.scale = scale;
        op.mem_val.disp = disp;
        return op;
    }
    static inline LirOperand mem(PReg base, PReg index, x64::Scale scale = x64::Scale::One, int32_t disp = 0, uint8_t sz = 8) noexcept {
        LirOperand op;
        op.kind = LirOperandKind::Mem;
        op.size = sz;
        op.mem_val = LirMem{};
        op.mem_val.base_preg = base;
        op.mem_val.index_preg = index;
        op.mem_val.scale = scale;
        op.mem_val.disp = disp;
        return op;
    }
    static inline LirOperand mem_custom(const LirMem& m, uint8_t sz = 8) noexcept {
        LirOperand op;
        op.kind = LirOperandKind::Mem;
        op.size = sz;
        op.mem_val = m;
        return op;
    }
    static inline LirOperand rip_mem(std::string_view sym, int32_t disp = 0, uint8_t sz = 8) noexcept {
        LirOperand op;
        op.kind = LirOperandKind::Mem;
        op.size = sz;
        op.mem_val = LirMem{};
        op.mem_val.disp = disp;
        op.mem_val.rip_symbol = sym;
        return op;
    }
    static inline LirOperand rip_mem(const char* sym, int32_t disp = 0, uint8_t sz = 8) noexcept {
        return rip_mem(sym ? std::string_view(sym) : std::string_view{}, disp, sz);
    }
    static LirOperand rip_mem(std::string&&, int32_t = 0, uint8_t = 8) = delete;
    static LirOperand rip_mem(const std::string&, int32_t = 0, uint8_t = 8) = delete;
    static inline LirOperand slot(int32_t slot_idx, uint8_t sz = 8) noexcept {
        LirOperand op;
        op.kind = LirOperandKind::SpillSlot;
        op.size = sz;
        op.spill_slot = slot_idx;
        return op;
    }
    static inline LirOperand local_slot(int32_t offset, uint8_t sz = 8) noexcept {
        LirOperand op;
        op.kind = LirOperandKind::LocalSlot;
        op.size = sz;
        op.local_offset = offset;
        return op;
    }
    static inline LirOperand label(uint32_t id) noexcept {
        LirOperand op;
        op.kind = LirOperandKind::Label;
        op.size = 8;
        op.label_id = id;
        return op;
    }
    static inline LirOperand symbol(std::string_view name) noexcept {
        LirOperand op;
        op.kind = LirOperandKind::Symbol;
        op.size = 8;
        op.symbol_name = name;
        return op;
    }
    static inline LirOperand symbol(const char* name) noexcept {
        return symbol(name ? std::string_view(name) : std::string_view{});
    }
    static LirOperand symbol(std::string&&) = delete;
    static LirOperand symbol(const std::string&) = delete;
    static inline LirOperand condition(x64::Condition c) noexcept {
        LirOperand op;
        op.kind = LirOperandKind::Condition;
        op.size = 8;
        op.cond = c;
        return op;
    }

    bool is_none() const noexcept { return kind == LirOperandKind::None; }
    bool is_vreg() const noexcept { return kind == LirOperandKind::VReg; }
    bool is_preg() const noexcept { return kind == LirOperandKind::PReg; }
    bool is_imm_int() const noexcept { return kind == LirOperandKind::ImmInt; }
    bool is_imm_float() const noexcept { return kind == LirOperandKind::ImmFloat; }
    bool is_mem() const noexcept { return kind == LirOperandKind::Mem; }
    bool is_spill_slot() const noexcept { return kind == LirOperandKind::SpillSlot; }
    bool is_local_slot() const noexcept { return kind == LirOperandKind::LocalSlot; }
    bool is_label() const noexcept { return kind == LirOperandKind::Label; }
    bool is_symbol() const noexcept { return kind == LirOperandKind::Symbol; }
    bool is_condition() const noexcept { return kind == LirOperandKind::Condition; }

    bool is_reg() const noexcept { return is_vreg() || is_preg(); }
};
static_assert(std::is_trivially_copyable_v<LirOperand>);
static_assert(sizeof(LirOperand) <= 56);

std::string to_string(const LirOperand& op);

// What a GuardExit does to a state value once it has the value's bits in its
// 8-byte slot (LirInst::state_convs): the boxing a NaN-boxing front end does
// only for its exits, done there instead of on the guarded path.
enum class GuardStateConv : uint8_t {
    None = 0,
    // An f64 written as its bits, a NaN as the use's constant
    // (`select(ne f, f, K, bitcast_i64_f64 f)`).
    CanonF64Bits = 1,
    // An i32 written as the bits of the f64 it converts to
    // (`bitcast_i64_f64(sitofp_f64_i32 x)`).
    I32ToF64Bits = 2,
    // A 0/1 written as bit 0 of the word, ORed with the use's constant (a
    // Boolean's box: `or (zext_i64 (and x, 1)), K`, or of a compare's 0/1).
    BoolTag = 3,
};

enum class LirOpcode : uint16_t {
    Nop,
    // MIR keep_alive: uses its operand and emits nothing.
    KeepAlive,
    // Moves
    Mov,
    Mov32,
    Movabs,
    Movsx8,
    Movsx16,
    Movsxd,
    Movzx8,
    Movzx16,
    // ALU 64 & 32
    Add,
    Add32,
    Adds,
    Adds32,
    AddShifted,
    Add32Shifted,
    Sub,
    Sub32,
    Subs,
    Subs32,
    SubShifted,
    Sub32Shifted,
    Imul,
    Imul32,
    Madd,
    Madd32,
    Msub,
    Msub32,
    Smulh,
    Umulh,
    Idiv,
    Idiv32,
    Div,
    Div32,
    Cdq,
    Cqo,
    And,
    And32,
    Or,
    Or32,
    Xor,
    Xor32,
    Not,
    Not32,
    Neg,
    Neg32,
    Shl,
    Shl32,
    Shr,
    Shr32,
    Sar,
    Sar32,
    Ror,
    Ror32,
    Shrd,
    Shrd32,
    Popcnt,
    Popcnt32,
    Lzcnt,
    Lzcnt32,
    Tzcnt,
    Tzcnt32,
    Bsr,
    Bsr32,
    Bsf,
    Bsf32,
    // Compare & Test
    Cmp,
    Cmp32,
    Test,
    Test32,
    Setcc,
    Cmovcc,
    Csinc,
    Csneg,
    Csinv,
    // SSE
    Movsd,
    Movss,
    Movq_gx,  // GPR -> XMM
    Movq_xg,  // XMM -> GPR
    Addsd,
    Addss,
    Subsd,
    Subss,
    Mulsd,
    Mulss,
    Divsd,
    Divss,
    Sqrtsd,
    Sqrtss,
    Ucomisd,
    Ucomiss,
    Xorpd,
    Fneg,
    Fneg32,
    Cvtsi2sd,
    Cvtsi2sd32,
    Cvttsd2si,
    Cvttsd2si32,
    Cvtsi2ss,
    Cvtsi2ss32,
    Cvttss2si,
    Cvttss2si32,
    Cvtsd2ss,
    Cvtss2sd,
    Cvth2ss,        // XMM (low u16 f16 bits) -> XMM (f32)
    Cvtss2h,        // XMM (f32) -> XMM (low u16 f16 bits)
    Floor32,
    Floor64,
    Ceil32,
    Ceil64,
    Round32,
    Round64,
    Fabs32,
    Fabs64,
    Minss,
    Minsd,
    Maxss,
    Maxsd,
    // 128-bit SIMD Vector
    Movaps,
    Movups,
    Movd_xg,
    Movd_gx,
    Addps,
    Subps,
    Mulps,
    Divps,
    Minps,
    Maxps,
    Sqrtps,
    Addpd,
    Subpd,
    Mulpd,
    Divpd,
    Minpd,
    Maxpd,
    Sqrtpd,
    Fneg4s,
    Fneg2d,
    Paddb,
    Psubb,
    Pmulb,
    Pminsb,
    Pmaxsb,
    Paddw,
    Psubw,
    Pmullw,
    Pminsw,
    Pmaxsw,
    Paddd,
    Psubd,
    Pmulld,
    Pminsd,
    Pmaxsd,
    Paddq,
    Psubq,
    Pand,
    Por,
    Pxor,
    Pandn,
    Pnot,
    Pcmpeqd,
    Psllb,
    Psrlb,
    Psrab,
    Psllw,
    Psrlw,
    Psraw,
    Pslld,
    Psllq,
    Psrld,
    Psrlq,
    Psrad,
    Psraq,
    Shufps,
    Shufpd,
    Pshufd,
    Pshuflw,
    Punpcklbw,
    Movddup,
    Pinsrb,
    Pextrb,
    Pinsrw,
    Pextrw,
    Pinsrd,
    Pextrd,
    Pinsrq,
    Pextrq,
    Insertps,
    Extractps,
    Xorps,
    // 256-bit AVX/AVX2 Vector & FMA
    Vmovaps,
    Vmovups,
    Vaddps,
    Vsubps,
    Vmulps,
    Vdivps,
    Vminps,
    Vmaxps,
    Vaddpd,
    Vsubpd,
    Vmulpd,
    Vdivpd,
    Vminpd,
    Vmaxpd,
    Vsqrtps,
    Vsqrtpd,
    Vextractf128,   // def xmm, uses: ymm, imm (half)
    Vinsertf128,    // def ymm, uses: ymm, xmm, imm (half)
    Vpaddd,
    Vpsubd,
    Vpmulld,
    Vpaddq,
    Vpsubq,
    Vandps,
    Vorps,
    Vxorps,
    Vandpd,
    Vorpd,
    Vxorpd,
    Vpand,
    Vpor,
    Vpxor,
    Vbroadcastss,
    Vbroadcastsd,
    Vpbroadcastb,
    Vpbroadcastw,
    Vpbroadcastd,
    Vpbroadcastq,
    Vfmadd213ps,
    Vfmadd231ps,
    Vfmadd213pd,
    Vfmadd231pd,
    Vfmadd213ss,
    Vfmadd231ss,
    Vfmadd213sd,
    Vfmadd231sd,
    // VEX vector ops at either width: VEX.256 when any operand is 32 bytes,
    // else VEX.128 (emit_vec_lanes.cpp). defs[0] is the destination; the
    // uses are the sources in Intel order (the vvvv source first when there
    // is one), then an imm.
    Vcmpps,         // uses: a, b, imm predicate
    Vcmppd,
    Vpcmpeqb,
    Vpcmpgtb,
    Vpcmpeqw,
    Vpcmpgtw,
    Vpcmpeqd,       // uses: a, b
    Vpcmpgtd,
    Vpcmpeqq,
    Vpcmpgtq,
    Vpminsd,
    Vpmaxsd,
    Vpsllvb,
    Vpsrlvb,
    Vpsravb,
    Vpsllvw,
    Vpsrlvw,
    Vpsravw,
    Vpsllvd,        // uses: value, per-lane amounts
    Vpsllvq,
    Vpsrlvd,
    Vpsrlvq,
    Vpsravd,
    Vpsravq,
    Vshufps,        // uses: a, b, imm
    Vpblendvb,      // uses: b, a, mask (MSB per byte)
    Vblendvw,       // AArch64 16-bit lane select
    Vblendvps,      // uses: b (lanes where the mask is clear), a, mask
    Vblendvpd,
    Vcvtdq2ps,      // uses: src
    Vcvttps2dq,
    Vcvtdq2pd,      // ymm from xmm
    Vcvttpd2dq,     // xmm from ymm
    Vcvtps2pd,      // ymm from xmm
    Vcvtpd2ps,      // xmm from ymm
    Vpmovsxdq,      // ymm from xmm
    Vpmovsxwd,
    Vpmovzxwd,
    Vpmovsxbd,
    Vpmovzxbd,
    Vpackssdw,
    Vpacksswb,
    Vroundps,       // uses: src, imm mode
    Vroundpd,
    Vpmovmskb,      // def gpr; uses: src
    Vany8,          // AArch64 vany i8x16: def gpr; uses: src
    Vany16,         // AArch64 vany i16x8: def gpr; uses: src
    Vmovmskps,      // def gpr; uses: src
    Vmovmskpd,
    // Branches & Calls
    Jmp,
    Jcc,
    Call,
    CallIndirect,
    Ret,
    Push,
    Pop,
    Lea,
    // Parallel Copy & Runtime
    ParallelCopy,
    Safepoint,
    WriteBarrier,
    // Sequentially-consistent CPU atomics
    AtomicLoad,
    AtomicLoad32,
    AtomicStore,
    AtomicStore32,
    AtomicAdd,
    AtomicAdd32,
    AtomicSub,
    AtomicSub32,
    AtomicAnd,
    AtomicAnd32,
    AtomicOr,
    AtomicOr32,
    AtomicXor,
    AtomicXor32,
    AtomicXchg,
    AtomicXchg32,
    AtomicCmpxchg,
    AtomicCmpxchg32,
    CpuPause,
    GuardExit,
    Trap,
    Ud2 = Trap
};

constexpr bool is_atomic_lir(LirOpcode op) noexcept {
    switch (op) {
        case LirOpcode::AtomicLoad: case LirOpcode::AtomicLoad32:
        case LirOpcode::AtomicStore: case LirOpcode::AtomicStore32:
        case LirOpcode::AtomicAdd: case LirOpcode::AtomicAdd32:
        case LirOpcode::AtomicSub: case LirOpcode::AtomicSub32:
        case LirOpcode::AtomicAnd: case LirOpcode::AtomicAnd32:
        case LirOpcode::AtomicOr: case LirOpcode::AtomicOr32:
        case LirOpcode::AtomicXor: case LirOpcode::AtomicXor32:
        case LirOpcode::AtomicXchg: case LirOpcode::AtomicXchg32:
        case LirOpcode::AtomicCmpxchg: case LirOpcode::AtomicCmpxchg32:
        case LirOpcode::CpuPause:
            return true;
        default:
            return false;
    }
}

std::string_view to_string(LirOpcode op) noexcept;

struct FixedConstraint {
    bool has_fixed_preg = false;
    PReg fixed_preg;

    static constexpr FixedConstraint none() noexcept {
        return FixedConstraint{false, PReg{}};
    }
    static constexpr FixedConstraint preg(PReg p) noexcept {
        return FixedConstraint{true, p};
    }
    static constexpr FixedConstraint gpr(x64::GPR g) noexcept {
        return FixedConstraint{true, PReg::gpr(g)};
    }
    static constexpr FixedConstraint xmm(x64::XMM x) noexcept {
        return FixedConstraint{true, PReg::xmm(x)};
    }
    static constexpr FixedConstraint aarch64_gpr(aarch64::GPR g) noexcept {
        return FixedConstraint{true, PReg::aarch64_gpr(g)};
    }
    static constexpr FixedConstraint aarch64_fpr(aarch64::FPR f) noexcept {
        return FixedConstraint{true, PReg::aarch64_fpr(f)};
    }
};

// LirInst::shuffle's low four bits: what put a data move into the code.
enum class ShuffleCause : uint8_t {
    None = 0,
    IselCopy,      // a copy between two values instruction selection made (Mov v, v)
    IselToPreg,    // into a fixed register: a call's argument, a return value
    IselFromPreg,  // out of one: a call's result, an incoming parameter
    BlockArgs,     // a block's arguments (ParallelCopy before allocation)
    SplitMove,     // between two pieces of a value inside a block
    EdgeMove,      // between two pieces on a forward control-flow edge
    BackEdgeMove,  // the same on a loop's back edge
    DefStore,      // a value defined once, stored to its slot after its definition
    Reload,        // a spilled operand loaded into a scratch register
    SpillDef,      // a spilled definition stored from its scratch register
    ScratchSave,   // a value saved around an instruction taking its register as a scratch
    CrossClass,    // a value's bits moved between a general and a vector register (movq / movd)
};
// LirInst::shuffle's high four bits: the moved value's standing.
enum class ShuffleClass : uint8_t {
    Split = 0,       // split freely
    GcAtCalls = 1,   // a GC reference live across calls, in its slot at each
    GcWhole = 2,     // the same, unsplittable: in its slot for its whole life
    CallsWhole = 3,  // live across calls of the hot path, unsplittable
    Whole = 4,       // unsplittable for another reason (landing pad, shared exit)
};

// Whether LirInst::shuffle is filled in and each instruction's code offset
// recorded: the BRASS_BLOCK_MAP diagnostic is on.
bool shuffle_marks_wanted();

// An instruction and its operand lists come from the compiling thread's
// scratch pool (brass/core/scratch_alloc.hpp): a function's LIR is made and
// dropped inside one compile, and the instruction plus four vectors each
// was most of the backend's allocations.
class LirInst {
public:
    static void* operator new(size_t bytes) { return ScratchPool::allocate_owned(bytes); }
    static void operator delete(void* p, size_t bytes) noexcept { ScratchPool::deallocate_owned(p, bytes); }

    uint32_t id = 0;
    uint32_t clobbered_gprs = 0;
    uint32_t clobbered_xmms = 0;
    uint32_t safepoint_id = 0;
    uint32_t resume_id = 0;
    uint32_t deopt_reason = 0;
    uint32_t unwind_block_id = UINT32_MAX;
    LirOpcode opcode = LirOpcode::Nop;
    x64::Condition condition = x64::Condition::None;
    // GuardExit: exit_symbol is a resume twin, called as
    // twin(resume_id, &state) with no runtime in between.
    bool twin_exit = false;
    bool is_patchable = false;
    bool is_invoke = false;
    // A call whose callee never reaches a GC point (SymbolRole::Pure or
    // NoCollect, or the write barrier): no collection scans the frame while
    // it runs, so it is not where dead slots are cleared.
    bool no_gc_point = false;
    bool elidable = false;
    // Diagnostic only (BRASS_BLOCK_MAP): why this instruction moves data
    // rather than computing, a ShuffleCause in the low bits and the moved
    // value's ShuffleClass in the high ones. Nothing reads it to decide.
    uint8_t shuffle = 0;
    SmallScratchVector<LirOperand, 1> defs;
    SmallScratchVector<LirOperand, 2> uses;
    SmallScratchVector<FixedConstraint, 0> def_constraints;
    SmallScratchVector<FixedConstraint, 0> use_constraints;
    const Instruction* mir_origin = nullptr;
    DebugLoc loc;
    std::string exit_symbol;
    // GuardExit: one runtime::DeoptValueKind per use, in use order.
    std::vector<uint8_t> deopt_kinds;
    // GuardExit: per use (empty when none has one), work the exit does to a
    // state value after reading it, which isel took out of the guarded code
    // because only exits read its result (GuardStateConv).
    std::vector<uint8_t> state_convs;
    // GuardExit: per use when state_convs is not empty, the conversion's
    // constant (CanonF64Bits: the bits a NaN is written as; BoolTag: the tag
    // bits).
    std::vector<int64_t> state_conv_imms;
    std::string patch_symbol;
    std::string callee_symbol;
    // Call: local/same-image word the call goes through (`call [rip + entry_cell]`
    // on x64, `adrp+ldr` Page21+LdSt64Lo12 on AArch64), from the MIR call's
    // entry cell; must stay within ±4 GB of the code section. `callee_symbol`
    // still names what is called for everything that asks about the callee.
    std::string entry_cell;
    std::vector<VReg> live_gcrefs;

    LirInst() = default;
    explicit LirInst(LirOpcode op) : opcode(op) {}

    bool is_terminator() const noexcept;
    bool is_branch() const noexcept;
    bool is_call() const noexcept;
    // Whether `uses` are named only for the two-address encoding and their
    // prior value is not read (`xor r, r` zeroing a register, `pcmpeqd x, x`
    // filling one with ones).
    bool ignores_uses() const noexcept;

    void add_def(LirOperand op, FixedConstraint constraint = FixedConstraint::none()) {
        defs.push_back(op);
        if (constraint.has_fixed_preg || !def_constraints.empty()) {
            if (def_constraints.size() + 1 < defs.size()) {
                def_constraints.resize(defs.size() - 1, FixedConstraint::none());
            }
            def_constraints.push_back(constraint);
        }
    }

    void add_use(LirOperand op, FixedConstraint constraint = FixedConstraint::none()) {
        uses.push_back(op);
        if (constraint.has_fixed_preg || !use_constraints.empty()) {
            if (use_constraints.size() + 1 < uses.size()) {
                use_constraints.resize(uses.size() - 1, FixedConstraint::none());
            }
            use_constraints.push_back(constraint);
        }
    }
};
#if defined(_LIBCPP_VERSION)
static_assert(sizeof(LirInst) <= 496);
#endif

std::string to_string(const LirInst& inst);

class LirBlock {
public:
    uint32_t id = 0;
    std::string name;
    std::vector<std::unique_ptr<LirInst>> instructions;
    std::vector<LirBlock*> predecessors;
    std::vector<LirBlock*> successors;
    uint32_t loop_depth = 0;
    x64::Label x64_label;
    bool is_landing_pad = false;
    // Rarely run (the MIR block's is_cold, a block its front end named
    // `cold`, an edge block leading only into such a block, or a block
    // reached only from such blocks): ordered after the hot blocks of its
    // loop before register allocation, so the scan's positions after its
    // calls are not the hot path's, and placed at the end by the block layout.
    bool cold = false;
    // Set by the block layout's loop rotation: the top of a rotated loop's
    // body, which the moved exit test branches back to (aligned as a loop's
    // head), and the moved test itself, which the latch falls into (not
    // aligned: the padding would run every iteration).
    bool rotated_loop_top = false;
    bool rotated_loop_test = false;

    LirBlock() = default;
    LirBlock(uint32_t id, std::string name) : id(id), name(std::move(name)) {}

    void append_inst(std::unique_ptr<LirInst> inst) {
        instructions.push_back(std::move(inst));
    }
};

std::string to_string(const LirBlock& block);

// Records the CFG edge from -> to (once). Liveness runs over these edges, so
// every block instruction selection creates (an edge trampoline carrying
// block arguments, a deopt exit) must be linked to the blocks it connects,
// or the values it reads are not live on the way there.
void link_blocks(LirBlock& from, LirBlock& to);

struct VRegInfo {
    VReg vreg;
    PReg assigned_preg;
    int32_t assigned_spill_slot = -1;
    bool is_spilled = false;
};

struct FrameInfo {
    size_t num_spill_slots = 0;
    size_t local_frame_bytes = 0;
    // The `alloca.tagged` buffers in the local area, as (offset, bytes): each
    // word is zeroed in the prologue and is a root at every GC point.
    std::vector<std::pair<uint32_t, uint32_t>> tagged_locals;
    std::vector<bool> spill_slot_is_gcref;
    // x64: (slot, value) for spill slots that hold one constant and are never
    // stored: the emitter reads them from the function's constant pool, after
    // its code, as rip-relative operands (LinearScanAllocator::pool_constant_slots).
    std::vector<std::pair<int32_t, int64_t>> constant_slots;
    uint32_t saved_callee_gprs = 0;
    uint32_t saved_callee_xmms = 0;
    size_t outgoing_arg_space = 0;
    size_t total_frame_size = 0;
    bool has_calls = false;
    bool has_stack_args = false;
    bool is_leaf = false;

    int32_t spill_slot_offset(int32_t slot_idx) const noexcept;
};

class LirFunction {
public:
    std::string name;
    Type return_type = Type::void_type();
    CallingConvention calling_conv;
    std::vector<std::unique_ptr<LirBlock>> blocks;
    std::vector<VRegInfo> vreg_table;
    FrameInfo frame;
    std::vector<std::pair<uint32_t, uint32_t>> resume_entries;
    // Registers the allocator must never hand out (Module::pinned_tls_register),
    // and registers the prologue must save even though no vreg lives in them:
    // a pinned register the function writes (the module entry) is the caller's
    // to get back. Both are x64 GPR masks on x64 and aarch64 GPR masks on aarch64.
    uint32_t reserved_gprs = 0;
    uint32_t forced_saved_gprs = 0;
    // x64: Module::pinned_constants, (value, offset from the pinned TLS
    // register), for a function of a module with a pinned register. The
    // emitter reads these constants there unless the function writes the
    // register (forced_saved_gprs names it).
    std::vector<std::pair<uint64_t, int32_t>> pinned_constants;
    // Whether the allocator zeroes the registers and spill slots dead at each
    // call (clear_dead_callee_gprs_at_calls). The isel turns it off for a
    // module with Module::precise_stack_roots, whose host takes what a dead
    // word keeps alive in the conservative stack scan.
    bool clear_dead_roots_at_calls = true;
    // Set once liveness has given every block its loop depth (zero outside
    // any loop), so a function whose depths are all zero is known loop-free
    // rather than unanalysed.
    bool loop_depths_computed = false;
    // x64: the function may encode scalar float arithmetic in the three-
    // operand VEX form, so an Addsd-family instruction whose first use is a
    // register other than its def (the isel emits that only when this is
    // set) is `vaddsd def, use0, use1`. Off, every such instruction is two-
    // address (def == use0) and legacy SSE.
    bool x64_avx = false;
    bool allow_tail_calls = false;

    LirFunction() = default;

    // Interns a symbol name so LirOperand::symbol / LirOperand::rip_mem hold a
    // non-owning std::string_view valid for the lifetime of this LirFunction.
    std::string_view intern_symbol(std::string_view s) {
        if (s.empty()) return {};
        interned_symbols_.emplace_back(s);
        return interned_symbols_.back();
    }

    VReg allocate_vreg(RegClass rc, uint8_t size, bool is_gcref = false, bool is_tagged = false);
    LirBlock* create_block(std::string name = "");
    LirBlock* create_block_with_id(uint32_t id, std::string name = "");
    LirBlock* entry_block() const { return blocks.empty() ? nullptr : blocks.front().get(); }
    LirBlock* get_block_by_id(uint32_t id) const;
    void sort_blocks_rpo();

    const VRegInfo& get_vreg_info(VReg v) const;
    VRegInfo& get_vreg_info(VReg v);

private:
    uint32_t next_block_id_ = 0;
    size_t next_id_scanned_ = 0;
    // Block id -> position in `blocks`, for ids that are not their own
    // position. `blocks` is public and reordered freely, so an entry is
    // trusted only after checking the block at that position, and the whole
    // index is rebuilt when one is stale.
    mutable std::unordered_map<uint32_t, size_t> block_index_;
    mutable size_t block_index_size_ = 0;
    mutable bool block_index_valid_ = false;
    std::deque<std::string> interned_symbols_;
};

std::string to_string(const LirFunction& fn);

} // namespace brass::codegen
