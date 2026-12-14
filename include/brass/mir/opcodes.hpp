#pragma once

#include <cstdint>
#include <string_view>
#include <iosfwd>

namespace brass {

enum class Opcode : uint16_t {
    // Constants
    iconst_i32,
    iconst_i64,
    fconst_f64,
    patchable_const_i32,
    patchable_const_i64,

    // Conversions
    sext_i64,
    zext_i64,
    trunc_i32,
    trunc_i8,
    fptosi_i32,
    fptosi_i64,
    fptosi_i32_f32,
    fptosi_i64_f32,
    sitofp_f64_i32,
    sitofp_f64_i64,
    sitofp_f32_i32,
    sitofp_f32_i64,
    fptrunc_f32_f64,
    fpext_f64_f32,
    fptrunc_f16_f32,
    fpext_f32_f16,
    fptrunc_bf16_f32,
    fpext_f32_bf16,
    bitcast_i64_f64,
    bitcast_f64_i64,
    // The 32-bit pair: an f32's bits as an i32, and an f32 from bits.
    bitcast_i32_f32,
    bitcast_f32_i32,
    // The bits of a tagged value (tagged -> i64) and a tagged value from bits
    // (i64 -> tagged). The first reads a snapshot: when the value is a
    // reference, the bits name where the object was, so passes never move it
    // earlier, merge it with another, or hoist it across a GC point
    // (gc_refs.hpp).
    bitcast_i64_tagged,
    bitcast_tagged_i64,

    // Arithmetic / Logic
    add,
    sub,
    mul,
    fma_f32,
    fma_f64,
    sqrt_f32,
    sqrt_f64,
    floor_f32,
    floor_f64,
    ceil_f32,
    ceil_f64,
    round_f32,
    round_f64,
    fabs_f32,
    fabs_f64,
    fmin_f32,
    fmin_f64,
    fmax_f32,
    fmax_f64,
    sdiv,
    udiv,
    smod,
    umod,
    neg,
    and_,
    or_,
    xor_,
    shl,
    lshr,
    ashr,
    not_,
    clz,
    ctz,
    popcnt,

    // Comparison
    eq,
    ne,
    slt,
    ult,
    sle,
    ule,
    sgt,
    ugt,
    sge,
    uge,

    // Overflow-checked Arithmetic
    sadd_overflow,
    ssub_overflow,
    smul_overflow,
    uadd_overflow,
    usub_overflow,
    umul_overflow,

    // Selection
    select,

    // Memory
    alloca_,
    load,
    store,
    load_indexed,
    store_indexed,
    write_barrier,

    // Sequentially-consistent CPU atomics (i32 and i64).
    // All act as full memory barriers and carry side effects.
    atomic_load,
    atomic_store,
    atomic_add,
    atomic_sub,
    atomic_and,
    atomic_or,
    atomic_xor,
    atomic_xchg,
    atomic_cmpxchg,
    cpu_pause,

    // Pinned-register reads and writes. `pinned_tls_read` yields the address
    // held in the register the module pins for its thread-local block (x64:
    // R13, aarch64: X28), `pinned_tls_write` stores one into it — only the
    // module entry does that, after fetching the block from the runtime —
    // and `read_sp` yields the stack pointer after the prologue, for the
    // stack-limit check. See Module::pinned_tls_register().
    pinned_tls_read,
    pinned_tls_write,
    read_sp,

    // Calls & Safepoints
    call,
    call_indirect,
    patchable_call,
    safepoint,
    // keep_alive %v: a use of %v that does nothing. It keeps %v live, and so
    // rooted if it is a gcref or tagged value, up to this point.
    keep_alive,
    func_addr,

    // Speculation
    guard,
    resume_point,

    // Terminators
    br,
    br_if,
    switch_,
    ret,
    unreachable,

    // Exceptions & Unwinding
    throw_,
    invoke,
    landing_pad,
    resume,

    // Vector Opcodes
    vadd,
    vsub,
    vmul,
    vdiv,
    vfma,
    vneg,
    vmin,
    vmax,
    vsqrt,
    vand,
    vor,
    vxor,
    vnot,
    vload,
    vstore,
    vbroadcast,
    vextract_lane,
    vinsert_lane,
    vshuffle,
    vzero,
    // Lane compares: each lane all ones where the relation holds, else zero,
    // in the integer vector of the operands' lane width (f32x8 -> i32x8,
    // f64x4 -> i64x4). Floats compare ordered (a NaN lane is false), except
    // vcmp_ne, which is true for a NaN lane; integers compare signed.
    vcmp_eq,
    vcmp_ne,
    vcmp_lt,
    vcmp_le,
    vcmp_gt,
    vcmp_ge,
    // vselect mask, a, b: a's lane where the mask lane is all ones, else b's
    // (the mask an integer vector of a's lane width, each lane 0 or all ones).
    vselect,
    // Per-lane integer shifts by the second operand's lanes (an amount at or
    // past the lane width gives 0, or the sign for vashr).
    vshl,
    vlshr,
    vashr,
    // A lane-wise conversion, chosen by the operand and result types:
    // i32xN <-> f32xN, i32x4 <-> f64x4, f32x4 <-> f64x4, i32x4 <-> i64x4
    // (float to integer truncates; i64 to i32 keeps the low half; i32 to i64
    // sign-extends). A float lane past the integer's range gives its minimum.
    vconvert,
    // The bits of a vector as another vector type of the same size.
    vbitcast,
    // Lane-wise rounding of a float vector: toward -inf, +inf, zero, and to
    // nearest (ties to even).
    vfloor,
    vceil,
    vtrunc,
    vround,
    // vany mask: an i32, 1 if any lane of the integer vector has its sign bit
    // set, else 0.
    vany,

    // Coroutines
    coro_create,
    coro_suspend,
    coro_resume,
    coro_destroy
};

std::string_view opcode_name(Opcode op) noexcept;
inline constexpr bool is_terminator(Opcode op) noexcept {
    switch (op) {
        case Opcode::br:
        case Opcode::br_if:
        case Opcode::switch_:
        case Opcode::ret:
        case Opcode::unreachable:
        case Opcode::throw_:
        case Opcode::invoke:
        case Opcode::resume:
            return true;
        default:
            return false;
    }
}
inline constexpr bool is_branch(Opcode op) noexcept {
    return op == Opcode::br || op == Opcode::br_if || op == Opcode::switch_ || op == Opcode::invoke;
}
inline constexpr bool is_call(Opcode op) noexcept {
    return op == Opcode::call || op == Opcode::call_indirect || op == Opcode::patchable_call || op == Opcode::invoke;
}
inline constexpr bool is_constant(Opcode op) noexcept {
    switch (op) {
        case Opcode::iconst_i32:
        case Opcode::iconst_i64:
        case Opcode::fconst_f64:
        case Opcode::patchable_const_i32:
        case Opcode::patchable_const_i64:
            return true;
        default:
            return false;
    }
}
bool is_conversion(Opcode op) noexcept;
bool is_arithmetic(Opcode op) noexcept;
bool is_bitwise(Opcode op) noexcept;
bool is_comparison(Opcode op) noexcept;
bool is_memory(Opcode op) noexcept;
bool is_atomic(Opcode op) noexcept;
bool is_write_barrier(Opcode op) noexcept;
bool is_select(Opcode op) noexcept;
bool is_vector_op(Opcode op) noexcept;
inline constexpr bool is_coro_op(Opcode op) noexcept {
    return op == Opcode::coro_create || op == Opcode::coro_suspend ||
           op == Opcode::coro_resume || op == Opcode::coro_destroy;
}
inline constexpr bool is_coro_suspend(Opcode op) noexcept { return op == Opcode::coro_suspend; }
inline constexpr bool is_coro_resume(Opcode op) noexcept { return op == Opcode::coro_resume; }
inline constexpr bool has_side_effects(Opcode op) noexcept {
    switch (op) {
        case Opcode::br:
        case Opcode::br_if:
        case Opcode::switch_:
        case Opcode::ret:
        case Opcode::unreachable:
        case Opcode::throw_:
        case Opcode::invoke:
        case Opcode::resume:
        case Opcode::call:
        case Opcode::call_indirect:
        case Opcode::patchable_call:
        case Opcode::coro_create:
        case Opcode::coro_suspend:
        case Opcode::coro_resume:
        case Opcode::coro_destroy:
        case Opcode::atomic_load:
        case Opcode::atomic_store:
        case Opcode::atomic_add:
        case Opcode::atomic_sub:
        case Opcode::atomic_and:
        case Opcode::atomic_or:
        case Opcode::atomic_xor:
        case Opcode::atomic_xchg:
        case Opcode::atomic_cmpxchg:
        case Opcode::cpu_pause:
        case Opcode::alloca_:
        case Opcode::store:
        case Opcode::store_indexed:
        case Opcode::vstore:
        case Opcode::write_barrier:
        case Opcode::pinned_tls_read:
        case Opcode::pinned_tls_write:
        case Opcode::read_sp:
        case Opcode::safepoint:
        case Opcode::keep_alive:
        case Opcode::guard:
        case Opcode::resume_point:
        case Opcode::landing_pad:
            return true;
        default:
            return false;
    }
}

std::ostream& operator<<(std::ostream& os, Opcode op);

} // namespace brass
