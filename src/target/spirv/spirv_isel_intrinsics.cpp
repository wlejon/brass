// SpirvISel: builtin calls. A `call` whose callee is in the table below is
// lowered inline; a PTX intrinsic with no SPIR-V meaning throws with the
// reason from the unsupported list; any other callee throws (a compute
// entry point calls nothing).
//
// Adding an intrinsic: a rule in SpirvISel::Intrinsics
// (spirv_isel_intrinsics.hpp), one row per name below, a row in the
// signature table of tests/unit/test_spirv_intrinsics.cpp (its coverage
// check fails for names it does not know) and a line in the mapping table of
// docs/spirv_backend_design.md.

#include "spirv_isel_intrinsics.hpp"
#include <brass/target/gpu_intrinsics.hpp>

#include <spirv/unified1/GLSL.std.450.h>

#include <algorithm>
#include <string>

namespace brass::spirv {

// ---------------------------------------------------------------------------
// Builtins
// ---------------------------------------------------------------------------

Id SpirvISel::Intrinsics::raw_subgroup_lane(SpirvISel& isel) {
    isel.m_.add_capability(spv::CapabilityGroupNonUniform);
    return isel.builtin_scalar(spv::BuiltInSubgroupLocalInvocationId);
}

// PTX %laneid is 0..31. The subgroup lane modulo 32 keeps that meaning on a
// 64-wide subgroup too (and the shuffles below work on 32-lane segments), so
// warp-level code is correct for subgroup sizes 32 and 64.
Id SpirvISel::Intrinsics::lane_id(SpirvISel& isel) {
    Id raw = raw_subgroup_lane(isel);
    return isel.prologue_value("laneid", [&] {
        const Id u32 = isel.t_u32();
        return isel.op(spv::OpBitwiseAnd, u32, {raw, isel.m_.c_u32(31)});
    });
}

void SpirvISel::Intrinsics::laneid(SpirvISel& isel, const brass::Instruction& inst) {
    isel.define(inst.result(), lane_id(isel));
}

void SpirvISel::Intrinsics::subgroup_id(SpirvISel& isel, const brass::Instruction& inst) {
    isel.m_.add_capability(spv::CapabilityGroupNonUniform);
    isel.define(inst.result(), isel.builtin_scalar(spv::BuiltInSubgroupId));
}

void SpirvISel::Intrinsics::global_tid_x(SpirvISel& isel, const brass::Instruction& inst) {
    isel.define(inst.result(), isel.builtin_component(spv::BuiltInGlobalInvocationId, 0));
}

// %clock / %clock64: the subgroup-scope shader clock (SPV_KHR_shader_clock,
// VK_KHR_shader_clock), read at every use like the PTX registers.
template <bool Wide>
void SpirvISel::Intrinsics::clock(SpirvISel& isel, const brass::Instruction& inst) {
    isel.m_.add_capability(spv::CapabilityShaderClockKHR);
    isel.m_.add_extension("SPV_KHR_shader_clock");
    const Id u64 = isel.t_u64();
    Id t = isel.op(spv::OpReadClockKHR, u64, {isel.m_.c_u32(spv::ScopeSubgroup)});
    isel.define(inst.result(), Wide ? t : isel.op(spv::OpUConvert, isel.t_u32(), {t}));
}

// ---------------------------------------------------------------------------
// Math
// ---------------------------------------------------------------------------

template <uint32_t Glsl>
void SpirvISel::Intrinsics::glsl_unary(SpirvISel& isel, const brass::Instruction& inst) {
    const Value* a = inst.operand(0);
    if (!a || !a->type().is_float()) isel.malformed(inst, "argument 0 must be f32 or f64");
    const Id ty = isel.scalar_type(a->type());
    isel.define(inst.result(), isel.ext(Glsl, ty, {isel.id_of(a, "argument 0")}));
}

template <uint32_t Glsl>
void SpirvISel::Intrinsics::glsl_binary(SpirvISel& isel, const brass::Instruction& inst) {
    const Value* a = inst.operand(0);
    if (!a || !a->type().is_float()) isel.malformed(inst, "argument 0 must be f32 or f64");
    const Id ty = isel.scalar_type(a->type());
    isel.define(inst.result(), isel.ext(Glsl, ty,
                                        {isel.id_of(a, "argument 0"), isel.id_of(inst.operand(1), "argument 1")}));
}

template <uint32_t Glsl>
void SpirvISel::Intrinsics::glsl_ternary(SpirvISel& isel, const brass::Instruction& inst) {
    const Value* a = inst.operand(0);
    if (!a || !a->type().is_float()) isel.malformed(inst, "argument 0 must be f32 or f64");
    const Id ty = isel.scalar_type(a->type());
    isel.define(inst.result(), isel.ext(Glsl, ty,
                                        {isel.id_of(a, "argument 0"),
                                         isel.id_of(inst.operand(1), "argument 1"),
                                         isel.id_of(inst.operand(2), "argument 2")}));
}

void SpirvISel::Intrinsics::rcp(SpirvISel& isel, const brass::Instruction& inst) {
    const Id f32 = isel.t_f32();
    isel.define(inst.result(), isel.op(spv::OpFDiv, f32, {isel.m_.c_f32(1.0f), isel.id_of(inst.operand(0), "argument 0")}));
}

void SpirvISel::Intrinsics::fdiv(SpirvISel& isel, const brass::Instruction& inst) {
    const Id f32 = isel.t_f32();
    isel.define(inst.result(), isel.op(spv::OpFDiv, f32,
                                       {isel.id_of(inst.operand(0), "argument 0"), isel.id_of(inst.operand(1), "argument 1")}));
}

// ---------------------------------------------------------------------------
// Conversions
// ---------------------------------------------------------------------------

template <spv::Op O, uint32_t Bits, bool Float>
void SpirvISel::Intrinsics::convert(SpirvISel& isel, const brass::Instruction& inst) {
    Id t = Float ? isel.m_.t_float(Bits) : isel.m_.t_int(Bits);
    isel.define(inst.result(), isel.op(O, t, {isel.id_of(inst.operand(0), "argument 0")}));
}

// The low 16 bits of the i32 as an IEEE half (UnpackHalf2x16, component 0).
void SpirvISel::Intrinsics::f16_to_f32(SpirvISel& isel, const brass::Instruction& inst) {
    const Id f32v2 = isel.m_.t_vector(isel.t_f32(), 2);
    Id v2 = isel.ext(GLSLstd450UnpackHalf2x16, f32v2, {isel.id_of(inst.operand(0), "argument 0")});
    Id r = isel.m_.new_id();
    isel.emit(Inst(spv::OpCompositeExtract, isel.t_f32(), r).id(v2).lit(0));
    isel.define(inst.result(), r);
}

// The high 16 bits of the i32 as an IEEE half (UnpackHalf2x16, component 1).
void SpirvISel::Intrinsics::f16_hi_to_f32(SpirvISel& isel, const brass::Instruction& inst) {
    const Id f32v2 = isel.m_.t_vector(isel.t_f32(), 2);
    Id v2 = isel.ext(GLSLstd450UnpackHalf2x16, f32v2, {isel.id_of(inst.operand(0), "argument 0")});
    Id r = isel.m_.new_id();
    isel.emit(Inst(spv::OpCompositeExtract, isel.t_f32(), r).id(v2).lit(1));
    isel.define(inst.result(), r);
}

// The half in the low 16 bits, zeros above: OpFConvert vec2<f32> -> vec2<f16>
// rounds to nearest even (IEEE), unlike GLSL PackHalf2x16 which uses RTZ on RADV.
void SpirvISel::Intrinsics::f32_to_f16(SpirvISel& isel, const brass::Instruction& inst) {
    Id f16v2 = isel.m_.t_vector(isel.m_.t_float(16), 2);
    const Id f32v2 = isel.m_.t_vector(isel.t_f32(), 2);
    Id v2 = isel.op(spv::OpCompositeConstruct, f32v2,
                    {isel.id_of(inst.operand(0), "argument 0"), isel.m_.c_f32(0.0f)});
    Id h2 = isel.op(spv::OpFConvert, f16v2, {v2});
    isel.define(inst.result(), isel.op(spv::OpBitcast, isel.t_u32(), {h2}));
}

void SpirvISel::Intrinsics::pack_f16x2(SpirvISel& isel, const brass::Instruction& inst) {
    Id f16v2 = isel.m_.t_vector(isel.m_.t_float(16), 2);
    const Id f32v2 = isel.m_.t_vector(isel.t_f32(), 2);
    Id v2 = isel.op(spv::OpCompositeConstruct, f32v2,
                    {isel.id_of(inst.operand(0), "lo"), isel.id_of(inst.operand(1), "hi")});
    Id h2 = isel.op(spv::OpFConvert, f16v2, {v2});
    isel.define(inst.result(), isel.op(spv::OpBitcast, isel.t_u32(), {h2}));
}

void SpirvISel::Intrinsics::ldexp_f32(SpirvISel& isel, const brass::Instruction& inst) {
    const Id f32 = isel.t_f32();
    isel.define(inst.result(), isel.ext(GLSLstd450Ldexp, f32,
                                        {isel.id_of(inst.operand(0), "x"), isel.as_u32(inst.operand(1), "exp")}));
}

void SpirvISel::Intrinsics::sdot4(SpirvISel& isel, const brass::Instruction& inst) {
    Module& m = isel.m_;
    m.add_capability(spv::CapabilityDotProductKHR);
    m.add_capability(spv::CapabilityDotProductInput4x8BitPackedKHR);
    m.add_extension("SPV_KHR_integer_dot_product");
    Id d = m.new_id();
    isel.emit(Inst(spv::OpSDotKHR, isel.t_u32(), d)
                  .id(isel.as_u32(inst.operand(0), "a"))
                  .id(isel.as_u32(inst.operand(1), "b"))
                  .lit(spv::PackedVectorFormatPackedVectorFormat4x8BitKHR));
    const Id u32 = isel.t_u32();
    isel.define(inst.result(), isel.op(spv::OpIAdd, u32, {d, isel.as_u32(inst.operand(2), "acc")}));
}

// Round-to-nearest-even + quiet-NaN f32 -> bf16 bits in low 16 bits of u32.
void SpirvISel::Intrinsics::f32_to_bf16(SpirvISel& isel, const brass::Instruction& inst) {
    Id u32 = isel.t_u32();
    Id tb  = isel.t_bool();
    auto& m = isel.m_;
    Id u   = isel.op(spv::OpBitcast, u32, {isel.id_of(inst.operand(0), "argument 0")});
    Id hi  = isel.op(spv::OpShiftRightLogical, u32, {u, m.c_u32(16)});
    Id lsb = isel.op(spv::OpBitwiseAnd, u32, {hi, m.c_u32(1)});
    Id t0  = isel.op(spv::OpIAdd, u32, {u, m.c_u32(0x7FFF)});
    Id t1  = isel.op(spv::OpIAdd, u32, {t0, lsb});
    Id rnd = isel.op(spv::OpShiftRightLogical, u32, {t1, m.c_u32(16)});
    Id exp = isel.op(spv::OpBitwiseAnd, u32, {u, m.c_u32(0x7F800000)});
    Id man = isel.op(spv::OpBitwiseAnd, u32, {u, m.c_u32(0x007FFFFF)});
    Id pe  = isel.op(spv::OpIEqual, tb, {exp, m.c_u32(0x7F800000)});
    Id pm  = isel.op(spv::OpINotEqual, tb, {man, m.c_u32(0)});
    Id pnan = isel.op(spv::OpLogicalAnd, tb, {pe, pm});
    Id quiet = isel.op(spv::OpBitwiseOr, u32, {hi, m.c_u32(0x40)});
    isel.define(inst.result(), isel.op(spv::OpSelect, u32, {pnan, quiet, rnd}));
}

void SpirvISel::Intrinsics::bf16_to_f32(SpirvISel& isel, const brass::Instruction& inst) {
    Id u = isel.as_u32(inst.operand(0), "argument 0");
    const Id u32 = isel.t_u32();
    Id shifted = isel.op(spv::OpShiftLeftLogical, u32, {u, isel.m_.c_u32(16)});
    isel.define(inst.result(), isel.op(spv::OpBitcast, isel.t_f32(), {shifted}));
}

// ---------------------------------------------------------------------------
// The table
// ---------------------------------------------------------------------------

const SpirvISel::Intrinsics::Table& SpirvISel::Intrinsics::table() {
    static const Table kIntrinsics = {
        // Indices                                                       -> i32
        { "ptx_tid_x",        &builtin<spv::BuiltInLocalInvocationId, 0> },
        { "ptx_tid_y",        &builtin<spv::BuiltInLocalInvocationId, 1> },
        { "ptx_tid_z",        &builtin<spv::BuiltInLocalInvocationId, 2> },
        { "ptx_ctaid_x",      &builtin<spv::BuiltInWorkgroupId, 0> },
        { "ptx_ctaid_y",      &builtin<spv::BuiltInWorkgroupId, 1> },
        { "ptx_ctaid_z",      &builtin<spv::BuiltInWorkgroupId, 2> },
        { "ptx_nctaid_x",     &builtin<spv::BuiltInNumWorkgroups, 0> },
        { "ptx_nctaid_y",     &builtin<spv::BuiltInNumWorkgroups, 1> },
        { "ptx_nctaid_z",     &builtin<spv::BuiltInNumWorkgroups, 2> },
        { "ptx_ntid_x",       &ntid<0> },
        { "ptx_ntid_y",       &ntid<1> },
        { "ptx_ntid_z",       &ntid<2> },
        { "ptx_laneid",       &laneid },
        { "ptx_lane_id",      &laneid },
        { "ptx_subgroup_id",  &subgroup_id },
        { "ptx_global_tid_x", &global_tid_x },
        { "ptx_global_id_x",  &global_tid_x },
        { "ptx_clock",        &clock<false> },
        { "ptx_clock64",      &clock<true> },                         // -> i64

        // Math                                                   (f32) -> f32
        { "rsqrtf",         &glsl_unary<GLSLstd450InverseSqrt> },
        { "rsqrt",          &glsl_unary<GLSLstd450InverseSqrt> },
        { "ptx_rsqrt",      &glsl_unary<GLSLstd450InverseSqrt> },
        { "sqrtf",          &glsl_unary<GLSLstd450Sqrt> },
        { "sqrt",           &glsl_unary<GLSLstd450Sqrt> },
        { "ptx_sqrt",       &glsl_unary<GLSLstd450Sqrt> },
        { "sinf",           &glsl_unary<GLSLstd450Sin> },
        { "sin",            &glsl_unary<GLSLstd450Sin> },
        { "ptx_sin",        &glsl_unary<GLSLstd450Sin> },
        { "cosf",           &glsl_unary<GLSLstd450Cos> },
        { "cos",            &glsl_unary<GLSLstd450Cos> },
        { "ptx_cos",        &glsl_unary<GLSLstd450Cos> },
        { "ex2f",           &glsl_unary<GLSLstd450Exp2> },
        { "ex2",            &glsl_unary<GLSLstd450Exp2> },
        { "ptx_ex2",        &glsl_unary<GLSLstd450Exp2> },
        { "lg2f",           &glsl_unary<GLSLstd450Log2> },
        { "ptx_lg2",        &glsl_unary<GLSLstd450Log2> },
        { "expf",           &glsl_unary<GLSLstd450Exp> },
        { "exp",            &glsl_unary<GLSLstd450Exp> },
        { "ptx_exp",        &glsl_unary<GLSLstd450Exp> },
        { "logf",           &glsl_unary<GLSLstd450Log> },
        { "log",            &glsl_unary<GLSLstd450Log> },
        { "ptx_log",        &glsl_unary<GLSLstd450Log> },
        { "ptx_rcp",        &rcp },
        { "ptx_rcp_approx", &rcp },
        { "ptx_div_approx", &fdiv },                                   // (f32, f32) -> f32
        // (f32|f64) -> same
        { "ptx_sqrt_rn",    &glsl_unary<GLSLstd450Sqrt> },
        { "fabsf",          &glsl_unary<GLSLstd450FAbs> },
        { "fabs",           &glsl_unary<GLSLstd450FAbs> },
        { "ptx_fabs",       &glsl_unary<GLSLstd450FAbs> },
        { "fminf",          &glsl_binary<GLSLstd450NMin> },
        { "fmin",           &glsl_binary<GLSLstd450NMin> },
        { "ptx_fmin",       &glsl_binary<GLSLstd450NMin> },
        { "fmaxf",          &glsl_binary<GLSLstd450NMax> },
        { "fmax",           &glsl_binary<GLSLstd450NMax> },
        { "ptx_fmax",       &glsl_binary<GLSLstd450NMax> },
        { "tanf",           &glsl_unary<GLSLstd450Tan> },
        { "tan",            &glsl_unary<GLSLstd450Tan> },
        { "ptx_tan",        &glsl_unary<GLSLstd450Tan> },
        { "asinf",          &glsl_unary<GLSLstd450Asin> },
        { "acosf",          &glsl_unary<GLSLstd450Acos> },
        { "atanf",          &glsl_unary<GLSLstd450Atan> },
        { "sinhf",          &glsl_unary<GLSLstd450Sinh> },
        { "coshf",          &glsl_unary<GLSLstd450Cosh> },
        { "atan2f",         &glsl_binary<GLSLstd450Atan2> },
        { "powf",           &glsl_binary<GLSLstd450Pow> },
        { "tanhf",          &glsl_unary<GLSLstd450Tanh> },
        { "ptx_tanh",       &glsl_unary<GLSLstd450Tanh> },
        { "signf",          &glsl_unary<GLSLstd450FSign> },
        { "ptx_sign",       &glsl_unary<GLSLstd450FSign> },
        { "fractf",         &glsl_unary<GLSLstd450Fract> },
        { "ptx_fract",      &glsl_unary<GLSLstd450Fract> },
        { "stepf",          &glsl_binary<GLSLstd450Step> },
        { "ptx_step",       &glsl_binary<GLSLstd450Step> },
        { "clampf",         &glsl_ternary<GLSLstd450FClamp> },
        { "ptx_clamp",      &glsl_ternary<GLSLstd450FClamp> },
        { "mixf",           &glsl_ternary<GLSLstd450FMix> },
        { "ptx_mix",        &glsl_ternary<GLSLstd450FMix> },
        { "smoothstepf",    &glsl_ternary<GLSLstd450SmoothStep> },
        { "ptx_smoothstep", &glsl_ternary<GLSLstd450SmoothStep> },

        // Conversions
        { "i32_to_f32",     &convert<spv::OpConvertSToF, 32, true> },
        { "ptx_i32_to_f32", &convert<spv::OpConvertSToF, 32, true> },
        { "ptx_u32_to_f32", &convert<spv::OpConvertUToF, 32, true> },
        { "ptx_u64_to_f32", &convert<spv::OpConvertUToF, 32, true> },
        { "ptx_i64_to_f32", &convert<spv::OpConvertSToF, 32, true> },
        { "ptx_f32_to_i32", &convert<spv::OpConvertFToS, 32, false> },
        { "ptx_f32_to_u32", &convert<spv::OpConvertFToU, 32, false> },
        { "ptx_f32_to_f64", &convert<spv::OpFConvert, 64, true> },
        { "ptx_f64_to_f32", &convert<spv::OpFConvert, 32, true> },
        { "ptx_f16_to_f32",    &f16_to_f32 },
        { "ptx_f16_hi_to_f32", &f16_hi_to_f32 },
        { "ptx_f32_to_f16",    &f32_to_f16 },
        { "ptx_pack_f16x2",    &pack_f16x2 },
        { "ptx_f32_to_bf16",   &f32_to_bf16 },
        { "ptx_bf16_to_f32",   &bf16_to_f32 },
        { "ptx_ldexp_f32",     &ldexp_f32 },
        { "ptx_sdot4",         &sdot4 },

        // Barriers                                                     -> void
        { "bar.sync",             &bar_sync },
        { "ptx_sync",             &bar_sync },
        { "ptx_bar_sync",         &bar_sync_id },
        { "ptx_subgroup_barrier", &subgroup_barrier },

        // Shuffles (32-lane segments of the subgroup)
        { "ptx_shfl_down_sync_f32", &shfl_down_sync_f32 },
        { "shfl_down_sync_f32",     &shfl_down_sync_f32 },
        { "ptx_shfl_down_f32",  &shfl<Shfl::down> },
        { "ptx_shfl_up_f32",    &shfl<Shfl::up> },
        { "ptx_shfl_bfly_f32",  &shfl<Shfl::bfly> },
        { "ptx_shfl_xor_f32",   &shfl<Shfl::bfly> },
        { "ptx_shfl_idx_f32",   &shfl<Shfl::idx> },
        { "ptx_shfl_down_i32",  &shfl<Shfl::down> },
        { "ptx_shfl_up_i32",    &shfl<Shfl::up> },
        { "ptx_shfl_bfly_i32",  &shfl<Shfl::bfly> },
        { "ptx_shfl_xor_i32",   &shfl<Shfl::bfly> },
        { "ptx_shfl_idx_i32",   &shfl<Shfl::idx> },

        // Atomics (ptr, value) -> old value
        { "ptx_atom_add_f32",        &atom<Atom::add, false> },
        { "ptx_atom_add_i32",        &atom<Atom::add, false> },
        { "ptx_atom_add_u32",        &atom<Atom::add, false> },
        { "ptx_atom_add_i64",        &atom<Atom::add, false> },
        { "ptx_atom_min_i32",        &atom<Atom::min, false> },
        { "ptx_atom_min_u32",        &atom<Atom::umin, false> },
        { "ptx_atom_max_i32",        &atom<Atom::max, false> },
        { "ptx_atom_max_u32",        &atom<Atom::umax, false> },
        { "ptx_atom_exch_i32",       &atom<Atom::exch, false> },
        { "ptx_atom_exch_u32",       &atom<Atom::exch, false> },
        { "ptx_atom_exch_f32",       &atom<Atom::exch, false> },
        { "ptx_atom_and_i32",        &atom<Atom::and_, false> },
        { "ptx_atom_and_u32",        &atom<Atom::and_, false> },
        { "ptx_atom_or_i32",         &atom<Atom::or_, false> },
        { "ptx_atom_or_u32",         &atom<Atom::or_, false> },
        { "ptx_atom_xor_i32",        &atom<Atom::xor_, false> },
        { "ptx_atom_xor_u32",        &atom<Atom::xor_, false> },
        { "ptx_atom_cas_i32",        &atom<Atom::cas, false> },
        { "ptx_atom_cas_u32",        &atom<Atom::cas, false> },
        { "ptx_atom_min_i64",        &atom<Atom::min, false> },
        { "ptx_atom_min_u64",        &atom<Atom::umin, false> },
        { "ptx_atom_max_i64",        &atom<Atom::max, false> },
        { "ptx_atom_max_u64",        &atom<Atom::umax, false> },
        { "ptx_atom_exch_i64",       &atom<Atom::exch, false> },
        { "ptx_atom_and_i64",        &atom<Atom::and_, false> },
        { "ptx_atom_or_i64",         &atom<Atom::or_, false> },
        { "ptx_atom_xor_i64",        &atom<Atom::xor_, false> },
        { "ptx_atom_cas_i64",        &atom<Atom::cas, false> },
        { "ptx_atom_shared_add_f32",  &atom<Atom::add, true> },
        { "ptx_atom_shared_add_i32",  &atom<Atom::add, true> },
        { "ptx_atom_shared_add_u32",  &atom<Atom::add, true> },
        { "ptx_atom_shared_min_i32",  &atom<Atom::min, true> },
        { "ptx_atom_shared_min_u32",  &atom<Atom::umin, true> },
        { "ptx_atom_shared_max_i32",  &atom<Atom::max, true> },
        { "ptx_atom_shared_max_u32",  &atom<Atom::umax, true> },
        { "ptx_atom_shared_exch_i32", &atom<Atom::exch, true> },
        { "ptx_atom_shared_exch_u32", &atom<Atom::exch, true> },
        { "ptx_atom_shared_exch_f32", &atom<Atom::exch, true> },
        { "ptx_atom_shared_and_i32",  &atom<Atom::and_, true> },
        { "ptx_atom_shared_and_u32",  &atom<Atom::and_, true> },
        { "ptx_atom_shared_or_i32",   &atom<Atom::or_, true> },
        { "ptx_atom_shared_or_u32",   &atom<Atom::or_, true> },
        { "ptx_atom_shared_xor_i32",  &atom<Atom::xor_, true> },
        { "ptx_atom_shared_xor_u32",  &atom<Atom::xor_, true> },
        { "ptx_atom_shared_cas_i32",  &atom<Atom::cas, true> },
        { "ptx_atom_shared_cas_u32",  &atom<Atom::cas, true> },

        // Wide / fused integer multiplies
        { "ptx_mul_wide_u32", &mul_wide<false> },
        { "ptx_mul_wide_s32", &mul_wide<true> },
        { "ptx_mul_hi_u32",   &mul_hi_u32 },
        { "ptx_mad_lo_u32",   &mad_lo_u32 },

        // Shared memory
        { "ptx_shared_alloc_f32", &shared_alloc<TypeKind::F32> },
        { "ptx_shared_alloc_i32", &shared_alloc<TypeKind::I32> },
        { "ptx_shared_alloc_f64", &shared_alloc<TypeKind::F64> },
        { "ptx_shared_alloc_i64", &shared_alloc<TypeKind::I64> },
        { "ptx_shared_alloc_i32x4", &shared_alloc<TypeKind::I32x4> },
        { "ptx_shared_alloc_u16",   &shared_alloc<TypeKind::I16> },
        { "ptx_shared_load_f32",  &shared_load<TypeKind::F32, false> },
        { "ptx_shared_load_i32",  &shared_load<TypeKind::I32, false> },
        { "ptx_shared_load_f64",  &shared_load<TypeKind::F64, false> },
        { "ptx_shared_load_i64",  &shared_load<TypeKind::I64, false> },
        { "ptx_shared_load_f32_indexed", &shared_load<TypeKind::F32, true> },
        { "ptx_shared_load_i32_indexed", &shared_load<TypeKind::I32, true> },
        { "ptx_shared_load_f64_indexed", &shared_load<TypeKind::F64, true> },
        { "ptx_shared_load_i64_indexed", &shared_load<TypeKind::I64, true> },
        { "ptx_shared_load_i32x4_indexed", &shared_load<TypeKind::I32x4, true> },
        { "ptx_shared_load_u16_indexed",   &shared_load<TypeKind::I16, true> },
        { "ptx_shared_load_f32_from_v4",   &shared_load_f32_from_v4 },
        { "ptx_shared_store_f32", &shared_store<TypeKind::F32, false> },
        { "ptx_shared_store_i32", &shared_store<TypeKind::I32, false> },
        { "ptx_shared_store_f64", &shared_store<TypeKind::F64, false> },
        { "ptx_shared_store_i64", &shared_store<TypeKind::I64, false> },
        { "ptx_shared_store_f32_indexed", &shared_store<TypeKind::F32, true> },
        { "ptx_shared_store_i32_indexed", &shared_store<TypeKind::I32, true> },
        { "ptx_shared_store_f64_indexed", &shared_store<TypeKind::F64, true> },
        { "ptx_shared_store_i64_indexed", &shared_store<TypeKind::I64, true> },
        { "ptx_shared_store_i32x4_indexed", &shared_store<TypeKind::I32x4, true> },
        { "ptx_shared_store_u16_indexed",   &shared_store<TypeKind::I16, true> },

        // Cooperative matrix 16x16x16 (SPV_KHR_cooperative_matrix)
        { "ptx_coop_alloc_a",   &coop_alloc<spv::CooperativeMatrixUseMatrixAKHR> },
        { "ptx_coop_alloc_b",   &coop_alloc<spv::CooperativeMatrixUseMatrixBKHR> },
        { "ptx_coop_alloc_acc", &coop_alloc<spv::CooperativeMatrixUseMatrixAccumulatorKHR> },
        { "ptx_coop_fill_acc",  &coop_fill_acc },
        { "ptx_coop_load_a",    &coop_load<spv::CooperativeMatrixUseMatrixAKHR> },
        { "ptx_coop_load_b",    &coop_load<spv::CooperativeMatrixUseMatrixBKHR> },
        { "ptx_coop_load_acc",  &coop_load<spv::CooperativeMatrixUseMatrixAccumulatorKHR> },
        { "ptx_coop_mma",       &coop_mma },
        { "ptx_coop_store_acc", &coop_store_acc },
        { "ptx_coop_scale_acc", &coop_scale_acc },
        { "ptx_coop_add_acc",   &coop_add_acc },
        { "ptx_coop_acc_len",   &coop_acc_len },
        { "ptx_coop_get_acc",   &coop_get_acc },
        { "ptx_coop_set_acc",   &coop_set_acc },

        // Narrow global access (8/16-bit storage)
        { "ptx_load_u8",   &load_narrow<8, false> },
        { "ptx_load_s8",   &load_narrow<8, true> },
        { "ptx_load_u16",  &load_narrow<16, false> },
        { "ptx_load_s16",  &load_narrow<16, true> },
        { "ptx_store_u8",  &store_narrow<8> },
        { "ptx_store_u16", &store_narrow<16> },
        { "ptx_ldg_f32",   &ldg_global },
        { "ptx_ldg_i32",   &ldg_global },
        { "ptx_ldg_i64",   &ldg_global },
        { "ptx_ldg_f32x4", &ldg_global },
        { "ptx_ldg_i32x4", &ldg_global },

        // Descriptor-bound 2D/3D storage images & sampled textures
        { "spirv_tex_sample",                 &tex_sample<0> },
        { "spirv_tex_sample_lod",             &tex_sample<1> },
        { "spirv_tex_sample_grad",            &tex_sample<2> },
        { "spirv_tex_sample_offset",          &tex_sample<0 | kOffsetBit> },
        { "spirv_tex_sample_lod_offset",      &tex_sample<1 | kOffsetBit> },
        { "spirv_tex_sample_grad_offset",     &tex_sample<2 | kOffsetBit> },
        { "spirv_tex_sample_compare",         &tex_sample<0 | kDrefBit> },
        { "spirv_tex_sample_compare_lod",     &tex_sample<1 | kDrefBit> },
        { "spirv_tex_fetch",                  &tex_fetch },
        { "spirv_tex_gather",                 &tex_gather },
        { "spirv_tex_size",                   &tex_size<false> },
        { "spirv_tex_levels",                 &tex_levels },
        { "spirv_img_load",                   &img_load },
        { "spirv_img_store",                  &img_store },
        { "spirv_img_size",                   &tex_size<true> },

        // Graphics rendering stages (Vertex & Fragment)
        { "spirv_vertex_index",        &builtin_scalar_in<spv::BuiltInVertexIndex> },
        { "spirv_instance_index",      &builtin_scalar_in<spv::BuiltInInstanceIndex> },
        { "spirv_frag_coord_x",        &frag_coord_comp<0> },
        { "spirv_frag_coord_y",        &frag_coord_comp<1> },
        { "spirv_frag_coord_z",        &frag_coord_comp<2> },
        { "spirv_frag_coord_w",        &frag_coord_comp<3> },
        { "spirv_frag_coord_vec4",     &frag_coord_vec4 },
        { "spirv_stage_in",            &stage_in },
        { "spirv_stage_out",           &stage_out },
        { "spirv_set_frag_depth",      &set_frag_depth },
        { "spirv_set_frag_depth_less", &set_frag_depth_less },
        { "spirv_buffer_load",         &buffer_load },
        { "spirv_buffer_store",        &buffer_store },
        { "spirv_buffer_length",       &buffer_length },
        { "spirv_buffer_atomic_add_i32",  &buffer_atomic<Atom::add> },
        { "spirv_buffer_atomic_add_u32",  &buffer_atomic<Atom::add> },
        { "spirv_buffer_atomic_min_i32",  &buffer_atomic<Atom::min> },
        { "spirv_buffer_atomic_min_u32",  &buffer_atomic<Atom::umin> },
        { "spirv_buffer_atomic_max_i32",  &buffer_atomic<Atom::max> },
        { "spirv_buffer_atomic_max_u32",  &buffer_atomic<Atom::umax> },
        { "spirv_buffer_atomic_exch_i32", &buffer_atomic<Atom::exch> },
        { "spirv_buffer_atomic_exch_u32", &buffer_atomic<Atom::exch> },
        { "spirv_buffer_atomic_exch_f32", &buffer_atomic<Atom::exch> },
        { "spirv_buffer_atomic_and_i32",  &buffer_atomic<Atom::and_> },
        { "spirv_buffer_atomic_and_u32",  &buffer_atomic<Atom::and_> },
        { "spirv_buffer_atomic_or_i32",   &buffer_atomic<Atom::or_> },
        { "spirv_buffer_atomic_or_u32",   &buffer_atomic<Atom::or_> },
        { "spirv_buffer_atomic_xor_i32",  &buffer_atomic<Atom::xor_> },
        { "spirv_buffer_atomic_xor_u32",  &buffer_atomic<Atom::xor_> },
        { "spirv_buffer_atomic_cas_i32",  &buffer_atomic<Atom::cas> },
        { "spirv_buffer_atomic_add_i64",  &buffer_atomic<Atom::add> },
        { "spirv_buffer_atomic_min_i64",  &buffer_atomic<Atom::min> },
        { "spirv_buffer_atomic_min_u64",  &buffer_atomic<Atom::umin> },
        { "spirv_buffer_atomic_max_i64",  &buffer_atomic<Atom::max> },
        { "spirv_buffer_atomic_max_u64",  &buffer_atomic<Atom::umax> },
        { "spirv_buffer_atomic_exch_i64", &buffer_atomic<Atom::exch> },
        { "spirv_buffer_atomic_and_i64",  &buffer_atomic<Atom::and_> },
        { "spirv_buffer_atomic_or_i64",   &buffer_atomic<Atom::or_> },
        { "spirv_buffer_atomic_xor_i64",  &buffer_atomic<Atom::xor_> },
        { "spirv_buffer_atomic_cas_i64",  &buffer_atomic<Atom::cas> },
        { "spirv_buffer_atomic_cas_u32",  &buffer_atomic<Atom::cas> },
        { "spirv_set_vertex_position", &set_vertex_position },
        { "spirv_front_facing",        &front_facing },
        { "spirv_is_helper_invocation", &is_helper_invocation },
        { "spirv_demote_to_helper",    &demote_to_helper },
        { "spirv_dpdx_f32",            &derivative<spv::OpDPdx> },
        { "spirv_dpdy_f32",            &derivative<spv::OpDPdy> },
        { "spirv_fwidth_f32",          &derivative<spv::OpFwidth> },
        { "spirv_matrix_times_vector", &matrix_times_vector },
        { "spirv_vector_times_matrix", &vector_times_matrix },
        { "spirv_matrix_times_matrix", &matrix_times_matrix },

        // Subgroup operations (the whole subgroup)
        { "spirv_subgroup_add_f32",             &subgroup_reduce<Group::add> },
        { "spirv_subgroup_add_i32",             &subgroup_reduce<Group::add> },
        { "spirv_subgroup_min_f32",             &subgroup_reduce<Group::min> },
        { "spirv_subgroup_min_i32",             &subgroup_reduce<Group::min> },
        { "spirv_subgroup_max_f32",             &subgroup_reduce<Group::max> },
        { "spirv_subgroup_max_i32",             &subgroup_reduce<Group::max> },
        { "spirv_subgroup_broadcast_first_f32", &subgroup_broadcast_first },
        { "spirv_subgroup_broadcast_first_i32", &subgroup_broadcast_first },
        { "spirv_subgroup_all",                 &subgroup_vote<true> },
        { "spirv_subgroup_any",                 &subgroup_vote<false> },
        { "spirv_subgroup_size",                &subgroup_size },
        { "spirv_subgroup_local_id",            &subgroup_local_id },

        // Ray queries (SPV_KHR_ray_query)
        { "spirv_rq_alloc",                     &rq_alloc },
        { "spirv_rq_init",                      &rq_init },
        { "spirv_rq_proceed",                   &rq_proceed },
        { "spirv_rq_terminate",                 &rq_terminate },
        { "spirv_rq_confirm",                   &rq_confirm },
        { "spirv_rq_generate",                  &rq_generate },
        { "spirv_rq_type",                      &rq_get_u32<spv::OpRayQueryGetIntersectionTypeKHR> },
        { "spirv_rq_t",                         &rq_get_t },
        { "spirv_rq_instance_custom_index",     &rq_get_u32<spv::OpRayQueryGetIntersectionInstanceCustomIndexKHR> },
        { "spirv_rq_instance_id",               &rq_get_u32<spv::OpRayQueryGetIntersectionInstanceIdKHR> },
        { "spirv_rq_geometry_index",            &rq_get_u32<spv::OpRayQueryGetIntersectionGeometryIndexKHR> },
        { "spirv_rq_primitive_index",           &rq_get_u32<spv::OpRayQueryGetIntersectionPrimitiveIndexKHR> },
        { "spirv_rq_barycentrics",              &rq_get_barycentrics },
        { "spirv_rq_front_face",                &rq_get_front_face },
        { "spirv_rq_candidate_aabb_opaque",     &rq_get_candidate_aabb_opaque },
        { "spirv_rq_object_ray_origin",         &rq_get_vec3<spv::OpRayQueryGetIntersectionObjectRayOriginKHR> },
        { "spirv_rq_object_ray_direction",      &rq_get_vec3<spv::OpRayQueryGetIntersectionObjectRayDirectionKHR> },
        { "spirv_rq_object_to_world_col",       &rq_get_mat4x3_col<spv::OpRayQueryGetIntersectionObjectToWorldKHR> },
        { "spirv_rq_world_to_object_col",       &rq_get_mat4x3_col<spv::OpRayQueryGetIntersectionWorldToObjectKHR> },
    };
    return kIntrinsics;
}

// PTX intrinsics with no honest SPIR-V lowering.
const std::unordered_map<std::string_view, const char*>& SpirvISel::Intrinsics::unsupported() {
    static const std::unordered_map<std::string_view, const char*> kUnsupported = {
        { "ptx_warpid",  "%warpid is the warp's hardware scheduler slot, which Vulkan does not expose "
                         "(KernelBuilder::warp_id(), tid.x >> 5, is the warp index within the block)" },
        { "ptx_warp_id", "%warpid is the warp's hardware scheduler slot, which Vulkan does not expose "
                         "(KernelBuilder::warp_id(), tid.x >> 5, is the warp index within the block)" },
        { "ptx_nwarpid", "%nwarpid (warp slots per SM) has no SPIR-V equivalent" },
        { "ptx_smid",    "%smid (the SM a thread runs on) has no core SPIR-V equivalent" },
        { "ptx_nsmid",   "%nsmid (the number of SMs) has no core SPIR-V equivalent" },
        { "ptx_globaltimer", "%globaltimer is a nanosecond clock; SPIR-V's device-scope OpReadClockKHR counts "
                             "ticks of an unspecified frequency" },
        { "ptx_bar_sync_count", "bar.sync with a thread count synchronizes a subset of the block; "
                                "OpControlBarrier always waits for the whole workgroup" },
        { "ptx_cvta_to_shared_u32", "SPIR-V uses logical Workgroup storage pointers rather than numeric 32-bit generic-to-shared offsets" },
        { "ptx_cvta_to_shared_u64", "SPIR-V uses logical Workgroup storage pointers rather than numeric 64-bit generic-to-shared offsets" },
        { "ptx_cp_async_cg_16", "PTX cp.async asynchronous global-to-shared copy has no core SPIR-V equivalent" },
        { "ptx_cp_async_ca_4", "PTX cp.async asynchronous global-to-shared copy has no core SPIR-V equivalent" },
        { "ptx_cp_async_ca_8", "PTX cp.async asynchronous global-to-shared copy has no core SPIR-V equivalent" },
        { "ptx_cp_async_ca_16", "PTX cp.async asynchronous global-to-shared copy has no core SPIR-V equivalent" },
        { "ptx_cp_async_commit", "PTX cp.async asynchronous copy groups have no core SPIR-V equivalent" },
        { "ptx_cp_async_wait_group", "PTX cp.async asynchronous copy groups have no core SPIR-V equivalent" },
        { "ptx_cp_async_wait_all", "PTX cp.async asynchronous copy groups have no core SPIR-V equivalent" },
        { "ptx_ldmatrix_x1", "PTX warp-level ldmatrix has no direct core SPIR-V equivalent (use ptx_coop_*)" },
        { "ptx_ldmatrix_x1_trans", "PTX warp-level ldmatrix has no direct core SPIR-V equivalent (use ptx_coop_*)" },
        { "ptx_ldmatrix_x2", "PTX warp-level ldmatrix has no direct core SPIR-V equivalent (use ptx_coop_*)" },
        { "ptx_ldmatrix_x2_trans", "PTX warp-level ldmatrix has no direct core SPIR-V equivalent (use ptx_coop_*)" },
        { "ptx_ldmatrix_x4", "PTX warp-level ldmatrix has no direct core SPIR-V equivalent (use ptx_coop_*)" },
        { "ptx_ldmatrix_x4_trans", "PTX warp-level ldmatrix has no direct core SPIR-V equivalent (use ptx_coop_*)" },
        { "ptx_mma_m16n8k16_f16_f32", "PTX warp-level mma.sync fragment instruction has no direct core SPIR-V equivalent (use ptx_coop_*)" },
        { "ptx_mma_m16n8k16_bf16_f32", "PTX warp-level mma.sync fragment instruction has no direct core SPIR-V equivalent (use ptx_coop_*)" },
        { "ptx_mma_m16n8k16_f16_f16", "PTX warp-level mma.sync fragment instruction has no direct core SPIR-V equivalent (use ptx_coop_*)" },
        { "ptx_shared_dynamic", "PTX .extern .shared dynamic shared memory has no direct core SPIR-V equivalent (use static ptx_shared_alloc_*)" },
        { "ptx_l2_evict_first_policy", "PTX L2 cache eviction policy (createpolicy.fractional.L2::evict_first) has no core SPIR-V equivalent" },
        { "ptx_membar_gl", "a grid barrier needs every workgroup resident at once, which Vulkan dispatch does not promise" },
    };
    return kUnsupported;
}

SpirvISel::IntrinsicLowering SpirvISel::find_intrinsic(std::string_view callee) noexcept {
    const auto& table = Intrinsics::table();
    auto it = table.find(target::canonical_gpu_intrinsic(callee));
    return it == table.end() ? nullptr : it->second;
}

const char* SpirvISel::unsupported_reason(std::string_view callee) noexcept {
    const auto& u = Intrinsics::unsupported();
    auto it = u.find(target::canonical_gpu_intrinsic(callee));
    return it == u.end() ? nullptr : it->second;
}

std::vector<std::string_view> SpirvISel::intrinsic_names() {
    std::vector<std::string_view> names;
    for (const auto& e : Intrinsics::table()) names.push_back(e.first);
    std::sort(names.begin(), names.end());
    return names;
}

std::vector<std::string_view> SpirvISel::unsupported_names() {
    std::vector<std::string_view> names;
    for (const auto& e : Intrinsics::unsupported()) names.push_back(e.first);
    std::sort(names.begin(), names.end());
    return names;
}

void SpirvISel::lower_call(const brass::Instruction& inst) {
    std::string_view callee = inst.symbol();
    if (IntrinsicLowering rule = find_intrinsic(callee)) {
        rule(*this, inst);
        return;
    }
    if (const char* reason = unsupported_reason(callee)) {
        fail("intrinsic '" + std::string(callee) + "' has no SPIR-V lowering: " + reason);
    }
    fail("call to '@" + std::string(callee) +
         "': a SPIR-V compute kernel cannot call functions; only the GPU intrinsics are lowered");
}

} // namespace brass::spirv
