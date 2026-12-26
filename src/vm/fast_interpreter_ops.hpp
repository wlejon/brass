#pragma once

// Every opcode FastInterpreter::execute_frame has a handler for: X(name) each.
// The table of the handlers' addresses (GCC, Clang) and the switch that
// reaches them (MSVC) are made from it.
#define BRASS_VM_OPS(X) \
    X(nop) X(unreachable) X(iconst32) X(load_const) \
    X(patchable_const32) X(patchable_const64) \
    X(mov) X(mov_imm) X(sext64) X(zext64) \
    X(trunc32) X(trunc8) X(trunc16) X(sext8) X(sext16) \
    X(fptosi32) X(fptosi64) \
    X(fptosi32_f32) X(fptosi64_f32) X(sitofp_f64) \
    X(sitofp_f32) X(sitofp_f64_i64) X(sitofp_f32_i64) \
    X(fptrunc_f32) X(fpext_f64) \
    X(fptrunc_f16) X(fpext_f32_f16) \
    X(fptrunc_bf16) X(fpext_f32_bf16) \
    X(bitcast_i64_f64) X(bitcast_f64_i64) \
    X(add_i32) X(add_i64) X(sub_i32) X(sub_i64) \
    X(mul_i32) X(mul_i64) X(sdiv_i32) X(sdiv_i64) \
    X(udiv_i32) X(udiv_i64) X(smod_i32) X(smod_i64) \
    X(umod_i32) X(umod_i64) X(neg_i32) X(neg_i64) \
    X(add_f32) X(add_f64) X(sub_f32) X(sub_f64) \
    X(mul_f32) X(mul_f64) X(fdiv_f32) X(fdiv_f64) \
    X(neg_f32) X(neg_f64) X(fma_f32) X(fma_f64) \
    X(sqrt_f32) X(sqrt_f64) X(fabs_f32) X(fabs_f64) \
    X(floor_f32) X(floor_f64) X(ceil_f32) X(ceil_f64) \
    X(round_f32) X(round_f64) X(fmin_f32) X(fmin_f64) \
    X(fmax_f32) X(fmax_f64) \
    X(sadd_overflow_i32) X(sadd_overflow_i64) \
    X(ssub_overflow_i32) X(ssub_overflow_i64) \
    X(smul_overflow_i32) X(smul_overflow_i64) \
    X(uadd_overflow_i32) X(uadd_overflow_i64) \
    X(usub_overflow_i32) X(usub_overflow_i64) \
    X(umul_overflow_i32) X(umul_overflow_i64) \
    X(and_i32) X(and_i64) X(or_i32) X(or_i64) \
    X(xor_i32) X(xor_i64) X(shl_i32) X(shl_i64) \
    X(lshr_i32) X(lshr_i64) X(ashr_i32) X(ashr_i64) \
    X(not_i32) X(not_i64) X(clz_i32) X(clz_i64) \
    X(ctz_i32) X(ctz_i64) X(popcnt_i32) X(popcnt_i64) \
    X(eq_i32) X(eq_i64) X(eq_f32) X(eq_f64) \
    X(ne_i32) X(ne_i64) X(ne_f32) X(ne_f64) \
    X(slt_i32) X(slt_i64) X(ult_i32) X(ult_i64) \
    X(lt_f32) X(lt_f64) X(sle_i32) X(sle_i64) \
    X(ule_i32) X(ule_i64) X(le_f32) X(le_f64) \
    X(sgt_i32) X(sgt_i64) X(ugt_i32) X(ugt_i64) \
    X(gt_f32) X(gt_f64) X(sge_i32) X(sge_i64) \
    X(uge_i32) X(uge_i64) X(ge_f32) X(ge_f64) \
    X(select) X(load8) X(load16) X(load32) X(load64) \
    X(store8) X(store16) X(store32) X(store64) X(alloca_) \
    X(jump) X(jump_if) X(jump_if_not) \
    X(ret) X(ret_void) X(switch_) \
    X(call) X(call_indirect) X(patchable_call) X(func_addr) \
    X(safepoint) X(write_barrier) X(guard) X(resume_point) \
    X(pinned_tls_read) X(pinned_tls_write) X(read_sp) \
    X(throw_) X(invoke) X(landing_pad) X(resume) \
    X(coro_create) X(coro_suspend) X(coro_resume) X(coro_destroy) \
    X(vadd) X(vsub) X(vmul) X(vdiv) X(vfma) X(vneg) \
    X(vmin) X(vmax) X(vsqrt) X(vand) X(vor) X(vxor) \
    X(vnot) X(vload) X(vstore) X(vbroadcast) \
    X(vextract_lane) X(vinsert_lane) X(vshuffle) X(vzero) \
    X(vmov) X(index_addr) \
    X(br_eq_i32) X(br_ne_i32) X(br_slt_i32) X(br_sle_i32) \
    X(br_ult_i32) X(br_ule_i32) X(br_eq_i64) X(br_ne_i64) \
    X(br_slt_i64) X(br_sle_i64) X(br_ult_i64) X(br_ule_i64) \
    X(br_eq_f32) X(br_ne_f32) X(br_lt_f32) X(br_le_f32) \
    X(br_not_lt_f32) X(br_not_le_f32) \
    X(br_eq_f64) X(br_ne_f64) X(br_lt_f64) X(br_le_f64) \
    X(br_not_lt_f64) X(br_not_le_f64) \
    X(add_imm_i32) X(add_imm_i64) \
    X(load8_indexed) X(load16_indexed) X(load32_indexed) X(load64_indexed) \
    X(store8_indexed) X(store16_indexed) X(store32_indexed) X(store64_indexed) \
    X(atomic_op)

// The opcodes a hot handler goes straight to on MSVC (DISPATCH_FROM_HOT); the
// rest it reaches through the shared switch. What is listed changes speed
// only. MSVC's time on the file grows with the square of the list: 21 take
// about 15 s, 80 took four minutes for little more speed.
#define BRASS_VM_HOT_OPS(X) \
    X(mov) X(iconst32) X(mov_imm) \
    X(add_i32) X(add_i64) X(add_imm_i32) X(add_imm_i64) X(mul_i64) X(and_i64) X(add_f64) X(mul_f64) \
    X(load64) X(load64_indexed) X(store64) X(store64_indexed) \
    X(jump) X(br_eq_i64) X(br_ne_i64) X(br_slt_i64) X(br_sle_i64) X(call)
