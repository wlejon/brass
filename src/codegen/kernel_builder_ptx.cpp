// KernelBuilder GPU helpers: thin MIR wrappers over the `ptx_*` builtins that
// PtxISel lowers (src/target/ptx/ptx_isel_intrinsics*.cpp). Kernels written
// with these read like CUDA; none of them knows PTX syntax. The builtin
// signatures and the helper contracts are documented in
// docs/ptx_kernel_authoring.md.

#include <brass/codegen/kernel_jit.hpp>

#include <stdexcept>

namespace brass::codegen {

namespace {

constexpr float kLog2E = 1.44269504f;
constexpr float kLn2 = 0.69314718f;

} // namespace

// ---------------------------------------------------------------------------
// Indices
// ---------------------------------------------------------------------------

Value* KernelBuilder::tid_x()    { return b_.build_call("ptx_tid_x", Type::i32()); }
Value* KernelBuilder::tid_y()    { return b_.build_call("ptx_tid_y", Type::i32()); }
Value* KernelBuilder::tid_z()    { return b_.build_call("ptx_tid_z", Type::i32()); }
Value* KernelBuilder::ctaid_x()  { return b_.build_call("ptx_ctaid_x", Type::i32()); }
Value* KernelBuilder::ctaid_y()  { return b_.build_call("ptx_ctaid_y", Type::i32()); }
Value* KernelBuilder::ctaid_z()  { return b_.build_call("ptx_ctaid_z", Type::i32()); }
Value* KernelBuilder::ntid_x()   { return b_.build_call("ptx_ntid_x", Type::i32()); }
Value* KernelBuilder::ntid_y()   { return b_.build_call("ptx_ntid_y", Type::i32()); }
Value* KernelBuilder::ntid_z()   { return b_.build_call("ptx_ntid_z", Type::i32()); }
Value* KernelBuilder::nctaid_x() { return b_.build_call("ptx_nctaid_x", Type::i32()); }
Value* KernelBuilder::nctaid_y() { return b_.build_call("ptx_nctaid_y", Type::i32()); }
Value* KernelBuilder::nctaid_z() { return b_.build_call("ptx_nctaid_z", Type::i32()); }
Value* KernelBuilder::lane_id()  { return b_.build_call("ptx_laneid", Type::i32()); }
Value* KernelBuilder::warp_id()  { return b_.build_lshr(tid_x(), const_i32(5)); }
Value* KernelBuilder::subgroup_id() { return b_.build_call("ptx_subgroup_id", Type::i32()); }
Value* KernelBuilder::global_tid_x() { return b_.build_call("ptx_global_tid_x", Type::i32()); }

// ---------------------------------------------------------------------------
// Barriers and shuffles
// ---------------------------------------------------------------------------

Instruction* KernelBuilder::sync() {
    b_.build_call("ptx_sync", Type::void_type());
    return b_.current_block()->tail();
}

Instruction* KernelBuilder::bar_sync(uint32_t id) {
    b_.build_call("ptx_bar_sync", Type::void_type(), {const_i32(static_cast<int32_t>(id))});
    return b_.current_block()->tail();
}

Instruction* KernelBuilder::subgroup_barrier() {
    b_.build_call("ptx_subgroup_barrier", Type::void_type());
    return b_.current_block()->tail();
}

Value* KernelBuilder::shfl_down_f32(Value* v, uint32_t delta) { return shfl_down_f32(v, const_i32(static_cast<int32_t>(delta))); }
Value* KernelBuilder::shfl_down_f32(Value* v, Value* delta)   { return b_.build_call("ptx_shfl_down_f32", Type::f32(), {v, delta}); }
Value* KernelBuilder::shfl_up_f32(Value* v, uint32_t delta)   { return b_.build_call("ptx_shfl_up_f32", Type::f32(), {v, const_i32(static_cast<int32_t>(delta))}); }
Value* KernelBuilder::shfl_bfly_f32(Value* v, uint32_t mask)  { return b_.build_call("ptx_shfl_bfly_f32", Type::f32(), {v, const_i32(static_cast<int32_t>(mask))}); }
Value* KernelBuilder::shfl_idx_f32(Value* v, uint32_t lane)   { return shfl_idx_f32(v, const_i32(static_cast<int32_t>(lane))); }
Value* KernelBuilder::shfl_idx_f32(Value* v, Value* lane)     { return b_.build_call("ptx_shfl_idx_f32", Type::f32(), {v, lane}); }
Value* KernelBuilder::shfl_down_i32(Value* v, uint32_t delta) { return b_.build_call("ptx_shfl_down_i32", Type::i32(), {v, const_i32(static_cast<int32_t>(delta))}); }
Value* KernelBuilder::shfl_bfly_i32(Value* v, uint32_t mask)  { return b_.build_call("ptx_shfl_bfly_i32", Type::i32(), {v, const_i32(static_cast<int32_t>(mask))}); }
Value* KernelBuilder::shfl_idx_i32(Value* v, uint32_t lane)   { return b_.build_call("ptx_shfl_idx_i32", Type::i32(), {v, const_i32(static_cast<int32_t>(lane))}); }

// ---------------------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------------------

// The 5-step shfl.down butterfly: after it, lane 0 holds the sum of all 32.
Value* KernelBuilder::warp_reduce_sum_f32(Value* v) {
    for (uint32_t delta = 16; delta >= 1; delta >>= 1) {
        v = b_.build_add(v, shfl_down_f32(v, delta));
    }
    return v;
}

Value* KernelBuilder::warp_reduce_max_f32(Value* v) {
    for (uint32_t delta = 16; delta >= 1; delta >>= 1) {
        v = fmax(v, shfl_down_f32(v, delta));
    }
    return v;
}

// warp reduce -> lane 0 of each warp writes scratch[warp] -> bar.sync ->
// every warp reduces scratch[0..nwarps) redundantly and broadcasts lane 0
// with shfl.idx, so all threads leave with the block total -> bar.sync so
// the scratch can be reused immediately.
Value* KernelBuilder::block_reduce_sum_f32(Value* v, Value* shared_scratch) {
    Value* lane = lane_id();
    Value* warp = warp_id();
    Value* partial = warp_reduce_sum_f32(v);

    Value* is_lane0 = b_.build_eq(lane, const_i32(0));
    if_then(is_lane0, [&] { shared_store_f32_indexed(shared_scratch, warp, partial); });
    sync();

    Value* nwarps = b_.build_lshr(b_.build_add(ntid_x(), const_i32(31)), const_i32(5));
    Value* in_range = b_.build_ult(lane, nwarps);
    Value* loaded = shared_load_f32_indexed(shared_scratch, lane); // in bounds: scratch has >= 32 entries
    Value* mine = b_.build_select(in_range, loaded, const_f32(0.0f));
    Value* total = shfl_idx_f32(warp_reduce_sum_f32(mine), 0u);
    sync();
    return total;
}

// ---------------------------------------------------------------------------
// Shared memory
// ---------------------------------------------------------------------------

Value* KernelBuilder::shared_alloc_f32(uint32_t count) {
    return b_.build_call("ptx_shared_alloc_f32", Type::ptr(), {const_i32(static_cast<int32_t>(count))});
}
Value* KernelBuilder::shared_alloc_i32(uint32_t count) {
    return b_.build_call("ptx_shared_alloc_i32", Type::ptr(), {const_i32(static_cast<int32_t>(count))});
}
Value* KernelBuilder::shared_load_f32(Value* smem, int32_t byte_offset) {
    return b_.build_call("ptx_shared_load_f32", Type::f32(), {smem, const_i32(byte_offset)});
}
Value* KernelBuilder::shared_load_f32_indexed(Value* smem, Value* index) {
    return b_.build_call("ptx_shared_load_f32_indexed", Type::f32(), {smem, index});
}
Instruction* KernelBuilder::shared_store_f32(Value* smem, Value* val, int32_t byte_offset) {
    b_.build_call("ptx_shared_store_f32", Type::void_type(), {smem, val, const_i32(byte_offset)});
    return b_.current_block()->tail();
}
Instruction* KernelBuilder::shared_store_f32_indexed(Value* smem, Value* index, Value* val) {
    b_.build_call("ptx_shared_store_f32_indexed", Type::void_type(), {smem, index, val});
    return b_.current_block()->tail();
}
Value* KernelBuilder::shared_load_i32(Value* smem, int32_t byte_offset) {
    return b_.build_call("ptx_shared_load_i32", Type::i32(), {smem, const_i32(byte_offset)});
}
Value* KernelBuilder::shared_load_i32_indexed(Value* smem, Value* index) {
    return b_.build_call("ptx_shared_load_i32_indexed", Type::i32(), {smem, index});
}
Instruction* KernelBuilder::shared_store_i32(Value* smem, Value* val, int32_t byte_offset) {
    b_.build_call("ptx_shared_store_i32", Type::void_type(), {smem, val, const_i32(byte_offset)});
    return b_.current_block()->tail();
}
Instruction* KernelBuilder::shared_store_i32_indexed(Value* smem, Value* index, Value* val) {
    b_.build_call("ptx_shared_store_i32_indexed", Type::void_type(), {smem, index, val});
    return b_.current_block()->tail();
}
Value* KernelBuilder::shared_alloc_i32x4(uint32_t count) {
    return b_.build_call("ptx_shared_alloc_i32x4", Type::ptr(), {const_i32(static_cast<int32_t>(count))});
}
Value* KernelBuilder::shared_load_i32x4_indexed(Value* smem, Value* index) {
    return b_.build_call("ptx_shared_load_i32x4_indexed", Type::i32x4(), {smem, index});
}
Instruction* KernelBuilder::shared_store_i32x4_indexed(Value* smem, Value* index, Value* val) {
    b_.build_call("ptx_shared_store_i32x4_indexed", Type::void_type(), {smem, index, val});
    return b_.current_block()->tail();
}
Value* KernelBuilder::shared_load_f32_from_v4(Value* smem, Value* f32_index) {
    return b_.build_call("ptx_shared_load_f32_from_v4", Type::f32(), {smem, f32_index});
}
Value* KernelBuilder::shared_alloc_u16(uint32_t count) {
    return b_.build_call("ptx_shared_alloc_u16", Type::ptr(), {const_i32(static_cast<int32_t>(count))});
}
Value* KernelBuilder::shared_load_u16_indexed(Value* smem, Value* index) {
    return b_.build_call("ptx_shared_load_u16_indexed", Type::i32(), {smem, index});
}
Instruction* KernelBuilder::shared_store_u16_indexed(Value* smem, Value* index, Value* val) {
    b_.build_call("ptx_shared_store_u16_indexed", Type::void_type(), {smem, index, val});
    return b_.current_block()->tail();
}

// ---------------------------------------------------------------------------
// Fast math and conversions
// ---------------------------------------------------------------------------

Value* KernelBuilder::rcp_approx(Value* x)          { return b_.build_call("ptx_rcp_approx", Type::f32(), {x}); }
Value* KernelBuilder::div_approx(Value* a, Value* b) { return b_.build_call("ptx_div_approx", Type::f32(), {a, b}); }
Value* KernelBuilder::ex2_approx(Value* x)          { return b_.build_call("ptx_ex2", Type::f32(), {x}); }
Value* KernelBuilder::lg2_approx(Value* x)          { return b_.build_call("ptx_lg2", Type::f32(), {x}); }
Value* KernelBuilder::exp_fast(Value* x)            { return ex2_approx(b_.build_mul(x, const_f32(kLog2E))); }
Value* KernelBuilder::log_fast(Value* x)            { return b_.build_mul(lg2_approx(x), const_f32(kLn2)); }
Value* KernelBuilder::rsqrt_approx(Value* x)        { return b_.build_call("ptx_rsqrt", Type::f32(), {x}); }
Value* KernelBuilder::sqrt_approx(Value* x)         { return b_.build_call("ptx_sqrt", Type::f32(), {x}); }
Value* KernelBuilder::fabs(Value* x)                { return b_.build_call("ptx_fabs", x->type(), {x}); }
Value* KernelBuilder::fmin(Value* a, Value* b)      { return b_.build_call("ptx_fmin", a->type(), {a, b}); }
Value* KernelBuilder::fmax(Value* a, Value* b)      { return b_.build_call("ptx_fmax", a->type(), {a, b}); }
Value* KernelBuilder::sin_approx(Value* x)          { return b_.build_call("ptx_sin", Type::f32(), {x}); }
Value* KernelBuilder::cos_approx(Value* x)          { return b_.build_call("ptx_cos", Type::f32(), {x}); }
Value* KernelBuilder::tanh_approx(Value* x)         { return b_.build_call("ptx_tanh", Type::f32(), {x}); }
Value* KernelBuilder::clamp_f32(Value* x, Value* lo, Value* hi) {
    return b_.build_call("ptx_clamp", x->type(), {x, lo, hi});
}
Value* KernelBuilder::mix_f32(Value* x, Value* y, Value* a) {
    return b_.build_call("ptx_mix", x->type(), {x, y, a});
}
Value* KernelBuilder::smoothstep_f32(Value* edge0, Value* edge1, Value* x) {
    return b_.build_call("ptx_smoothstep", x->type(), {edge0, edge1, x});
}
Value* KernelBuilder::step_f32(Value* edge, Value* x) {
    return b_.build_call("ptx_step", x->type(), {edge, x});
}

Value* KernelBuilder::f16_to_f32(Value* bits) { return b_.build_call("ptx_f16_to_f32", Type::f32(), {bits}); }
Value* KernelBuilder::f32_to_f16(Value* x)    { return b_.build_call("ptx_f32_to_f16", Type::i32(), {x}); }
Value* KernelBuilder::bf16_to_f32(Value* bits) {
    return b_.build_bitcast_f32_i32(b_.build_shl(bits, b_.build_iconst_i32(16)));
}
Value* KernelBuilder::f32_to_bf16(Value* x)   { return b_.build_call("ptx_f32_to_bf16", Type::i32(), {x}); }
Value* KernelBuilder::mul_hi_u32(Value* a, Value* b) {
    return b_.build_call("ptx_mul_hi_u32", Type::i32(), {a, b});
}
Value* KernelBuilder::u32_to_f32(Value* x)    { return b_.build_call("ptx_u32_to_f32", Type::f32(), {x}); }
Value* KernelBuilder::i32_to_f32(Value* x)    { return b_.build_call("ptx_i32_to_f32", Type::f32(), {x}); }
Value* KernelBuilder::f32_to_u32(Value* x)    { return b_.build_call("ptx_f32_to_u32", Type::i32(), {x}); }
Value* KernelBuilder::f32_to_i32(Value* x)    { return b_.build_call("ptx_f32_to_i32", Type::i32(), {x}); }
Value* KernelBuilder::sdot4(Value* a, Value* b, Value* acc) {
    return b_.build_call("ptx_sdot4", Type::i32(), {a, b, acc});
}
Value* KernelBuilder::pack_f16x2(Value* lo, Value* hi) {
    return b_.build_call("ptx_pack_f16x2", Type::i32(), {lo, hi});
}
Value* KernelBuilder::f16_hi_to_f32(Value* bits) {
    return b_.build_call("ptx_f16_hi_to_f32", Type::f32(), {bits});
}
Value* KernelBuilder::ldexp_f32(Value* x, Value* exp) {
    return b_.build_call("ptx_ldexp_f32", Type::f32(), {x, exp});
}

Value* KernelBuilder::coop_alloc_a()   { return b_.build_call("ptx_coop_alloc_a", Type::ptr()); }
Value* KernelBuilder::coop_alloc_b()   { return b_.build_call("ptx_coop_alloc_b", Type::ptr()); }
Value* KernelBuilder::coop_alloc_acc() { return b_.build_call("ptx_coop_alloc_acc", Type::ptr()); }

Instruction* KernelBuilder::coop_fill_acc(Value* acc, Value* val_f32) {
    b_.build_call("ptx_coop_fill_acc", Type::void_type(), {acc, val_f32});
    return b_.current_block()->tail();
}

Instruction* KernelBuilder::coop_load_a(Value* a, Value* ptr, Value* stride_elems, bool col_major) {
    b_.build_call("ptx_coop_load_a", Type::void_type(), {a, ptr, stride_elems, const_i32(col_major ? 1 : 0)});
    return b_.current_block()->tail();
}

Instruction* KernelBuilder::coop_load_b(Value* b, Value* ptr, Value* stride_elems, bool col_major) {
    b_.build_call("ptx_coop_load_b", Type::void_type(), {b, ptr, stride_elems, const_i32(col_major ? 1 : 0)});
    return b_.current_block()->tail();
}

Instruction* KernelBuilder::coop_load_acc(Value* acc, Value* ptr, Value* stride_elems, bool col_major, bool src_is_f16) {
    b_.build_call("ptx_coop_load_acc", Type::void_type(),
                  {acc, ptr, stride_elems, const_i32(col_major ? 1 : 0), const_i32(src_is_f16 ? 1 : 0)});
    return b_.current_block()->tail();
}

Instruction* KernelBuilder::coop_mma(Value* acc, Value* a, Value* b) {
    b_.build_call("ptx_coop_mma", Type::void_type(), {acc, a, b});
    return b_.current_block()->tail();
}

Instruction* KernelBuilder::coop_store_acc(Value* acc, Value* ptr, Value* stride_elems, bool col_major, bool dst_is_f16) {
    b_.build_call("ptx_coop_store_acc", Type::void_type(),
                  {acc, ptr, stride_elems, const_i32(col_major ? 1 : 0), const_i32(dst_is_f16 ? 1 : 0)});
    return b_.current_block()->tail();
}

Instruction* KernelBuilder::coop_scale_acc(Value* acc, Value* scalar_f32) {
    b_.build_call("ptx_coop_scale_acc", Type::void_type(), {acc, scalar_f32});
    return b_.current_block()->tail();
}

Instruction* KernelBuilder::coop_add_acc(Value* dst_acc, Value* rhs_acc) {
    b_.build_call("ptx_coop_add_acc", Type::void_type(), {dst_acc, rhs_acc});
    return b_.current_block()->tail();
}

Value* KernelBuilder::coop_acc_len(Value* acc) {
    return b_.build_call("ptx_coop_acc_len", Type::i32(), {acc});
}

Value* KernelBuilder::coop_get_acc(Value* acc, Value* idx) {
    return b_.build_call("ptx_coop_get_acc", Type::f32(), {acc, idx});
}

Instruction* KernelBuilder::coop_set_acc(Value* acc, Value* idx, Value* val_f32) {
    b_.build_call("ptx_coop_set_acc", Type::void_type(), {acc, idx, val_f32});
    return b_.current_block()->tail();
}

// ---------------------------------------------------------------------------
// Narrow loads/stores and atomics
// ---------------------------------------------------------------------------

Value* KernelBuilder::load_u8(Value* ptr, int32_t off)  { return b_.build_call("ptx_load_u8", Type::i32(), {ptr, const_i32(off)}); }
Value* KernelBuilder::load_s8(Value* ptr, int32_t off)  { return b_.build_call("ptx_load_s8", Type::i32(), {ptr, const_i32(off)}); }
Value* KernelBuilder::load_u16(Value* ptr, int32_t off) { return b_.build_call("ptx_load_u16", Type::i32(), {ptr, const_i32(off)}); }
Value* KernelBuilder::load_s16(Value* ptr, int32_t off) { return b_.build_call("ptx_load_s16", Type::i32(), {ptr, const_i32(off)}); }
Instruction* KernelBuilder::store_u8(Value* ptr, Value* val, int32_t off) {
    b_.build_call("ptx_store_u8", Type::void_type(), {ptr, val, const_i32(off)});
    return b_.current_block()->tail();
}
Instruction* KernelBuilder::store_u16(Value* ptr, Value* val, int32_t off) {
    b_.build_call("ptx_store_u16", Type::void_type(), {ptr, val, const_i32(off)});
    return b_.current_block()->tail();
}

Value* KernelBuilder::atom_add_f32(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_add_f32", Type::f32(), {ptr, val}); }
Value* KernelBuilder::atom_add_i32(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_add_i32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_add_u32(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_add_u32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_min_i32(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_min_i32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_min_u32(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_min_u32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_max_i32(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_max_i32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_max_u32(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_max_u32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_exch_i32(Value* ptr, Value* val) { return b_.build_call("ptx_atom_exch_i32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_exch_u32(Value* ptr, Value* val) { return b_.build_call("ptx_atom_exch_u32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_exch_f32(Value* ptr, Value* val) { return b_.build_call("ptx_atom_exch_f32", Type::f32(), {ptr, val}); }
Value* KernelBuilder::atom_and_i32(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_and_i32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_and_u32(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_and_u32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_or_i32(Value* ptr, Value* val)   { return b_.build_call("ptx_atom_or_i32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_or_u32(Value* ptr, Value* val)   { return b_.build_call("ptx_atom_or_u32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_xor_i32(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_xor_i32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_xor_u32(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_xor_u32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_cas_i32(Value* ptr, Value* cmp, Value* val) { return b_.build_call("ptx_atom_cas_i32", Type::i32(), {ptr, cmp, val}); }
Value* KernelBuilder::atom_cas_u32(Value* ptr, Value* cmp, Value* val) { return b_.build_call("ptx_atom_cas_u32", Type::i32(), {ptr, cmp, val}); }
Value* KernelBuilder::atom_add_i64(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_add_i64", Type::i64(), {ptr, val}); }
Value* KernelBuilder::atom_min_i64(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_min_i64", Type::i64(), {ptr, val}); }
Value* KernelBuilder::atom_min_u64(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_min_u64", Type::i64(), {ptr, val}); }
Value* KernelBuilder::atom_max_i64(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_max_i64", Type::i64(), {ptr, val}); }
Value* KernelBuilder::atom_max_u64(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_max_u64", Type::i64(), {ptr, val}); }
Value* KernelBuilder::atom_exch_i64(Value* ptr, Value* val) { return b_.build_call("ptx_atom_exch_i64", Type::i64(), {ptr, val}); }
Value* KernelBuilder::atom_and_i64(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_and_i64", Type::i64(), {ptr, val}); }
Value* KernelBuilder::atom_or_i64(Value* ptr, Value* val)   { return b_.build_call("ptx_atom_or_i64", Type::i64(), {ptr, val}); }
Value* KernelBuilder::atom_xor_i64(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_xor_i64", Type::i64(), {ptr, val}); }
Value* KernelBuilder::atom_cas_i64(Value* ptr, Value* cmp, Value* val) { return b_.build_call("ptx_atom_cas_i64", Type::i64(), {ptr, cmp, val}); }

Value* KernelBuilder::atom_shared_add_f32(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_shared_add_f32", Type::f32(), {ptr, val}); }
Value* KernelBuilder::atom_shared_add_i32(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_shared_add_i32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_shared_add_u32(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_shared_add_u32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_shared_min_i32(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_shared_min_i32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_shared_min_u32(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_shared_min_u32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_shared_max_i32(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_shared_max_i32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_shared_max_u32(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_shared_max_u32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_shared_exch_i32(Value* ptr, Value* val) { return b_.build_call("ptx_atom_shared_exch_i32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_shared_exch_u32(Value* ptr, Value* val) { return b_.build_call("ptx_atom_shared_exch_u32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_shared_exch_f32(Value* ptr, Value* val) { return b_.build_call("ptx_atom_shared_exch_f32", Type::f32(), {ptr, val}); }
Value* KernelBuilder::atom_shared_and_i32(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_shared_and_i32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_shared_and_u32(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_shared_and_u32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_shared_or_i32(Value* ptr, Value* val)   { return b_.build_call("ptx_atom_shared_or_i32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_shared_or_u32(Value* ptr, Value* val)   { return b_.build_call("ptx_atom_shared_or_u32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_shared_xor_i32(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_shared_xor_i32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_shared_xor_u32(Value* ptr, Value* val)  { return b_.build_call("ptx_atom_shared_xor_u32", Type::i32(), {ptr, val}); }
Value* KernelBuilder::atom_shared_cas_i32(Value* ptr, Value* cmp, Value* val) { return b_.build_call("ptx_atom_shared_cas_i32", Type::i32(), {ptr, cmp, val}); }
Value* KernelBuilder::atom_shared_cas_u32(Value* ptr, Value* cmp, Value* val) { return b_.build_call("ptx_atom_shared_cas_u32", Type::i32(), {ptr, cmp, val}); }

// ---------------------------------------------------------------------------
// SPIR-V descriptor-bound images & samplers
// ---------------------------------------------------------------------------

namespace {

// A call's leading operands: the image's set, binding and packed
// description, then its sampler's set and binding (spirv_isel_graphics.cpp
// image_call reads them back).
std::vector<Value*> image_operands(KernelBuilder& kb, const KernelBuilder::ImageRef& img) {
    int32_t desc = static_cast<int32_t>(img.dim) | (img.arrayed ? 4 : 0) | (img.depth ? 8 : 0) |
                   (static_cast<int32_t>(img.scalar) << 4) | (img.multisampled ? 64 : 0) |
                   static_cast<int32_t>((img.format & 0xff) << 8);
    return {kb.const_i32(static_cast<int32_t>(img.set)), kb.const_i32(static_cast<int32_t>(img.binding)),
            kb.const_i32(desc), kb.const_i32(img.sampler_set), kb.const_i32(img.sampler_binding)};
}

Type texel_type(const KernelBuilder::ImageRef& img) {
    return img.scalar == target::SpirvImageScalar::F32 ? Type::f32x4() : Type::i32x4();
}

void append(std::vector<Value*>& ops, const std::vector<Value*>& more) { ops.insert(ops.end(), more.begin(), more.end()); }

} // namespace

Value* KernelBuilder::texture_sample(const ImageRef& img, const std::vector<Value*>& coords,
                                     const std::vector<Value*>& offset) {
    auto ops = image_operands(*this, img);
    append(ops, coords);
    append(ops, offset);
    return b_.build_call(offset.empty() ? "spirv_tex_sample" : "spirv_tex_sample_offset", texel_type(img), ops);
}

Value* KernelBuilder::texture_sample_lod(const ImageRef& img, const std::vector<Value*>& coords, Value* lod,
                                         const std::vector<Value*>& offset) {
    auto ops = image_operands(*this, img);
    append(ops, coords);
    ops.push_back(lod);
    append(ops, offset);
    return b_.build_call(offset.empty() ? "spirv_tex_sample_lod" : "spirv_tex_sample_lod_offset", texel_type(img), ops);
}

Value* KernelBuilder::texture_sample_grad(const ImageRef& img, const std::vector<Value*>& coords,
                                          const std::vector<Value*>& dx, const std::vector<Value*>& dy,
                                          const std::vector<Value*>& offset) {
    auto ops = image_operands(*this, img);
    append(ops, coords);
    append(ops, dx);
    append(ops, dy);
    append(ops, offset);
    return b_.build_call(offset.empty() ? "spirv_tex_sample_grad" : "spirv_tex_sample_grad_offset", texel_type(img), ops);
}

Value* KernelBuilder::texture_compare(const ImageRef& img, const std::vector<Value*>& coords, Value* ref, Value* lod) {
    auto ops = image_operands(*this, img);
    append(ops, coords);
    ops.push_back(ref);
    if (lod) ops.push_back(lod);
    return b_.build_call(lod ? "spirv_tex_sample_compare_lod" : "spirv_tex_sample_compare", Type::f32(), ops);
}

Value* KernelBuilder::texture_fetch(const ImageRef& img, const std::vector<Value*>& coords, Value* lod) {
    auto ops = image_operands(*this, img);
    append(ops, coords);
    ops.push_back(lod);
    return b_.build_call("spirv_tex_fetch", texel_type(img), ops);
}

Value* KernelBuilder::texture_gather(const ImageRef& img, const std::vector<Value*>& coords, Value* component_or_ref) {
    auto ops = image_operands(*this, img);
    append(ops, coords);
    ops.push_back(component_or_ref);
    return b_.build_call("spirv_tex_gather", texel_type(img), ops);
}

Value* KernelBuilder::texture_size(const ImageRef& img, Value* lod) {
    auto ops = image_operands(*this, img);
    ops.push_back(lod);
    return b_.build_call("spirv_tex_size", Type::i32x4(), ops);
}

Value* KernelBuilder::texture_levels(const ImageRef& img) {
    return b_.build_call("spirv_tex_levels", Type::i32(), image_operands(*this, img));
}

Value* KernelBuilder::image_load(const ImageRef& img, const std::vector<Value*>& coords) {
    auto ops = image_operands(*this, img);
    append(ops, coords);
    return b_.build_call("spirv_img_load", texel_type(img), ops);
}

Instruction* KernelBuilder::image_store(const ImageRef& img, const std::vector<Value*>& coords, Value* texel) {
    auto ops = image_operands(*this, img);
    append(ops, coords);
    ops.push_back(texel);
    b_.build_call("spirv_img_store", Type::void_type(), ops);
    return b_.current_block()->tail();
}

Value* KernelBuilder::image_size(const ImageRef& img) {
    return b_.build_call("spirv_img_size", Type::i32x4(), image_operands(*this, img));
}

// ---------------------------------------------------------------------------
// SPIR-V graphics rendering stages (Vertex & Fragment)
// ---------------------------------------------------------------------------

Value* KernelBuilder::vertex_index()   { return b_.build_call("spirv_vertex_index", Type::i32()); }
Value* KernelBuilder::instance_index() { return b_.build_call("spirv_instance_index", Type::i32()); }
Value* KernelBuilder::frag_coord_x()   { return b_.build_call("spirv_frag_coord_x", Type::f32()); }
Value* KernelBuilder::frag_coord_y()   { return b_.build_call("spirv_frag_coord_y", Type::f32()); }
Value* KernelBuilder::frag_coord_z()   { return b_.build_call("spirv_frag_coord_z", Type::f32()); }
Value* KernelBuilder::frag_coord_w()   { return b_.build_call("spirv_frag_coord_w", Type::f32()); }
Value* KernelBuilder::frag_coord_vec4() { return b_.build_call("spirv_frag_coord_vec4", Type::f32x4()); }

Value* KernelBuilder::stage_input(uint32_t location, uint32_t lanes, uint32_t lane, bool integer, uint32_t interp) {
    uint32_t desc = lanes | interp | (integer ? target::kSpirvStageInt : 0u);
    return b_.build_call("spirv_stage_in", integer ? Type::i32() : Type::f32(),
                         {const_i32(static_cast<int32_t>(location)), const_i32(static_cast<int32_t>(desc)),
                          const_i32(static_cast<int32_t>(lane))});
}

Instruction* KernelBuilder::stage_output(uint32_t location, const std::vector<Value*>& lanes) {
    bool integer = !lanes.empty() && lanes[0]->type() == Type::i32();
    uint32_t desc = static_cast<uint32_t>(lanes.size()) | (integer ? target::kSpirvStageInt : 0u);
    std::vector<Value*> ops {const_i32(static_cast<int32_t>(location)), const_i32(static_cast<int32_t>(desc))};
    ops.insert(ops.end(), lanes.begin(), lanes.end());
    b_.build_call("spirv_stage_out", Type::void_type(), ops);
    return b_.current_block()->tail();
}

Instruction* KernelBuilder::set_frag_color_vec4(uint32_t location, Value* rgba) {
    std::vector<Value*> lanes;
    for (uint32_t i = 0; i < 4; ++i) lanes.push_back(b_.build_vextract_lane(rgba, i));
    return stage_output(location, lanes);
}

Instruction* KernelBuilder::set_frag_depth(Value* depth) {
    b_.build_call("spirv_set_frag_depth", Type::void_type(), {depth});
    return b_.current_block()->tail();
}

Instruction* KernelBuilder::set_frag_depth_less(Value* depth) {
    b_.build_call("spirv_set_frag_depth_less", Type::void_type(), {depth});
    return b_.current_block()->tail();
}

Value* KernelBuilder::buffer_load(uint32_t set, uint32_t binding, uint32_t uniform_bytes, Value* offset, Type type) {
    int32_t desc = uniform_bytes ? static_cast<int32_t>(((uniform_bytes + 15) / 16) << 1) : 1;
    return b_.build_call("spirv_buffer_load", type,
                         {const_i32(static_cast<int32_t>(set)), const_i32(static_cast<int32_t>(binding)),
                          const_i32(desc), offset});
}

Instruction* KernelBuilder::buffer_store(uint32_t set, uint32_t binding, Value* offset, Value* value) {
    b_.build_call("spirv_buffer_store", Type::void_type(),
                  {const_i32(static_cast<int32_t>(set)), const_i32(static_cast<int32_t>(binding)), const_i32(1),
                   offset, value});
    return b_.current_block()->tail();
}

Value* KernelBuilder::buffer_length(uint32_t set, uint32_t binding) {
    return b_.build_call("spirv_buffer_length", Type::i32(),
                         {const_i32(static_cast<int32_t>(set)), const_i32(static_cast<int32_t>(binding)), const_i32(1)});
}

#define BRASS_KB_BUF_ATOMIC(fn, sym, ret)                                                                             \
    Value* KernelBuilder::fn(uint32_t set, uint32_t binding, Value* offset, Value* value) {                           \
        return b_.build_call(sym, ret,                                                                                \
                             {const_i32(static_cast<int32_t>(set)), const_i32(static_cast<int32_t>(binding)),         \
                              const_i32(1), offset, value});                                                          \
    }
BRASS_KB_BUF_ATOMIC(buffer_atomic_add_i32,  "spirv_buffer_atomic_add_i32",  Type::i32())
BRASS_KB_BUF_ATOMIC(buffer_atomic_add_u32,  "spirv_buffer_atomic_add_u32",  Type::i32())
BRASS_KB_BUF_ATOMIC(buffer_atomic_min_i32,  "spirv_buffer_atomic_min_i32",  Type::i32())
BRASS_KB_BUF_ATOMIC(buffer_atomic_min_u32,  "spirv_buffer_atomic_min_u32",  Type::i32())
BRASS_KB_BUF_ATOMIC(buffer_atomic_max_i32,  "spirv_buffer_atomic_max_i32",  Type::i32())
BRASS_KB_BUF_ATOMIC(buffer_atomic_max_u32,  "spirv_buffer_atomic_max_u32",  Type::i32())
BRASS_KB_BUF_ATOMIC(buffer_atomic_exch_i32, "spirv_buffer_atomic_exch_i32", Type::i32())
BRASS_KB_BUF_ATOMIC(buffer_atomic_exch_u32, "spirv_buffer_atomic_exch_u32", Type::i32())
BRASS_KB_BUF_ATOMIC(buffer_atomic_exch_f32, "spirv_buffer_atomic_exch_f32", Type::f32())
BRASS_KB_BUF_ATOMIC(buffer_atomic_and_i32,  "spirv_buffer_atomic_and_i32",  Type::i32())
BRASS_KB_BUF_ATOMIC(buffer_atomic_and_u32,  "spirv_buffer_atomic_and_u32",  Type::i32())
BRASS_KB_BUF_ATOMIC(buffer_atomic_or_i32,   "spirv_buffer_atomic_or_i32",   Type::i32())
BRASS_KB_BUF_ATOMIC(buffer_atomic_or_u32,   "spirv_buffer_atomic_or_u32",   Type::i32())
BRASS_KB_BUF_ATOMIC(buffer_atomic_xor_i32,  "spirv_buffer_atomic_xor_i32",  Type::i32())
BRASS_KB_BUF_ATOMIC(buffer_atomic_xor_u32,  "spirv_buffer_atomic_xor_u32",  Type::i32())
BRASS_KB_BUF_ATOMIC(buffer_atomic_add_i64,  "spirv_buffer_atomic_add_i64",  Type::i64())
BRASS_KB_BUF_ATOMIC(buffer_atomic_min_i64,  "spirv_buffer_atomic_min_i64",  Type::i64())
BRASS_KB_BUF_ATOMIC(buffer_atomic_min_u64,  "spirv_buffer_atomic_min_u64",  Type::i64())
BRASS_KB_BUF_ATOMIC(buffer_atomic_max_i64,  "spirv_buffer_atomic_max_i64",  Type::i64())
BRASS_KB_BUF_ATOMIC(buffer_atomic_max_u64,  "spirv_buffer_atomic_max_u64",  Type::i64())
BRASS_KB_BUF_ATOMIC(buffer_atomic_exch_i64, "spirv_buffer_atomic_exch_i64", Type::i64())
BRASS_KB_BUF_ATOMIC(buffer_atomic_and_i64,  "spirv_buffer_atomic_and_i64",  Type::i64())
BRASS_KB_BUF_ATOMIC(buffer_atomic_or_i64,   "spirv_buffer_atomic_or_i64",   Type::i64())
BRASS_KB_BUF_ATOMIC(buffer_atomic_xor_i64,  "spirv_buffer_atomic_xor_i64",  Type::i64())
#undef BRASS_KB_BUF_ATOMIC

Value* KernelBuilder::buffer_atomic_cas_i64(uint32_t set, uint32_t binding, Value* offset, Value* cmp, Value* value) {
    return b_.build_call("spirv_buffer_atomic_cas_i64", Type::i64(),
                         {const_i32(static_cast<int32_t>(set)), const_i32(static_cast<int32_t>(binding)), const_i32(1),
                          offset, cmp, value});
}

Value* KernelBuilder::buffer_atomic_cas_i32(uint32_t set, uint32_t binding, Value* offset, Value* cmp, Value* value) {
    return b_.build_call("spirv_buffer_atomic_cas_i32", Type::i32(),
                         {const_i32(static_cast<int32_t>(set)), const_i32(static_cast<int32_t>(binding)), const_i32(1),
                          offset, cmp, value});
}

Value* KernelBuilder::buffer_atomic_cas_u32(uint32_t set, uint32_t binding, Value* offset, Value* cmp, Value* value) {
    return b_.build_call("spirv_buffer_atomic_cas_u32", Type::i32(),
                         {const_i32(static_cast<int32_t>(set)), const_i32(static_cast<int32_t>(binding)), const_i32(1),
                          offset, cmp, value});
}

Instruction* KernelBuilder::set_vertex_position(Value* x, Value* y, Value* z, Value* w) {
    b_.build_call("spirv_set_vertex_position", Type::void_type(), {x, y, z, w});
    return b_.current_block()->tail();
}

Instruction* KernelBuilder::set_vertex_position_vec4(Value* xyzw) {
    b_.build_call("spirv_set_vertex_position", Type::void_type(), {xyzw});
    return b_.current_block()->tail();
}

// ---------------------------------------------------------------------------
// SPIR-V hardware ray queries (SPV_KHR_ray_query)
// ---------------------------------------------------------------------------

Value* KernelBuilder::rq_alloc() {
    return b_.build_call("spirv_rq_alloc", Type::ptr());
}

Instruction* KernelBuilder::rq_init(Value* rq, uint32_t set, uint32_t binding, Value* flags, Value* mask,
                                    Value* ox, Value* oy, Value* oz, Value* tmin,
                                    Value* dx, Value* dy, Value* dz, Value* tmax) {
    b_.build_call("spirv_rq_init", Type::void_type(), {
        rq, const_i32(static_cast<int32_t>(set)), const_i32(static_cast<int32_t>(binding)),
        flags, mask, ox, oy, oz, tmin, dx, dy, dz, tmax
    });
    return b_.current_block()->tail();
}

Value* KernelBuilder::rq_proceed(Value* rq) {
    return b_.build_call("spirv_rq_proceed", Type::i32(), {rq});
}

Instruction* KernelBuilder::rq_terminate(Value* rq) {
    b_.build_call("spirv_rq_terminate", Type::void_type(), {rq});
    return b_.current_block()->tail();
}

Instruction* KernelBuilder::rq_confirm(Value* rq) {
    b_.build_call("spirv_rq_confirm", Type::void_type(), {rq});
    return b_.current_block()->tail();
}

Instruction* KernelBuilder::rq_generate(Value* rq, Value* hit_t) {
    b_.build_call("spirv_rq_generate", Type::void_type(), {rq, hit_t});
    return b_.current_block()->tail();
}

Value* KernelBuilder::rq_type(Value* rq, bool committed) {
    return b_.build_call("spirv_rq_type", Type::i32(), {rq, const_i32(committed ? 1 : 0)});
}

Value* KernelBuilder::rq_t(Value* rq, bool committed) {
    return b_.build_call("spirv_rq_t", Type::f32(), {rq, const_i32(committed ? 1 : 0)});
}

Value* KernelBuilder::rq_instance_custom_index(Value* rq, bool committed) {
    return b_.build_call("spirv_rq_instance_custom_index", Type::i32(), {rq, const_i32(committed ? 1 : 0)});
}

Value* KernelBuilder::rq_instance_id(Value* rq, bool committed) {
    return b_.build_call("spirv_rq_instance_id", Type::i32(), {rq, const_i32(committed ? 1 : 0)});
}

Value* KernelBuilder::rq_geometry_index(Value* rq, bool committed) {
    return b_.build_call("spirv_rq_geometry_index", Type::i32(), {rq, const_i32(committed ? 1 : 0)});
}

Value* KernelBuilder::rq_primitive_index(Value* rq, bool committed) {
    return b_.build_call("spirv_rq_primitive_index", Type::i32(), {rq, const_i32(committed ? 1 : 0)});
}

Value* KernelBuilder::rq_barycentrics(Value* rq, bool committed) {
    return b_.build_call("spirv_rq_barycentrics", Type::f32x4(), {rq, const_i32(committed ? 1 : 0)});
}

Value* KernelBuilder::rq_front_face(Value* rq, bool committed) {
    return b_.build_call("spirv_rq_front_face", Type::i32(), {rq, const_i32(committed ? 1 : 0)});
}

Value* KernelBuilder::rq_candidate_aabb_opaque(Value* rq) {
    return b_.build_call("spirv_rq_candidate_aabb_opaque", Type::i32(), {rq});
}

Value* KernelBuilder::rq_object_ray_origin(Value* rq, bool committed) {
    return b_.build_call("spirv_rq_object_ray_origin", Type::f32x4(), {rq, const_i32(committed ? 1 : 0)});
}

Value* KernelBuilder::rq_object_ray_direction(Value* rq, bool committed) {
    return b_.build_call("spirv_rq_object_ray_direction", Type::f32x4(), {rq, const_i32(committed ? 1 : 0)});
}

Value* KernelBuilder::rq_object_to_world_col(Value* rq, bool committed, uint32_t col) {
    return b_.build_call("spirv_rq_object_to_world_col", Type::f32x4(),
                         {rq, const_i32(committed ? 1 : 0), const_i32(static_cast<int32_t>(col))});
}

Value* KernelBuilder::rq_world_to_object_col(Value* rq, bool committed, uint32_t col) {
    return b_.build_call("spirv_rq_world_to_object_col", Type::f32x4(),
                         {rq, const_i32(committed ? 1 : 0), const_i32(static_cast<int32_t>(col))});
}

// ---------------------------------------------------------------------------
// Structured control flow
// ---------------------------------------------------------------------------

void KernelBuilder::if_then(Value* cond, const std::function<void()>& body) {
    BasicBlock* from = b_.current_block();
    BasicBlock* then_bb = b_.append_block("if_then");
    BasicBlock* join = b_.append_block("if_join");

    b_.position_at_end(from);
    b_.build_br_if(cond, then_bb, join);

    b_.position_at_end(then_bb);
    body();
    if (!b_.current_block()->terminator()) b_.build_br(join);

    b_.position_at_end(join);
}

// The one loop shape every for_range* variant is made of:
//
//   from:     span = step * (copies - 1); stride = step * copies   (copies > 1)
//             br head(start, inits...)
//   head(i, a...):  if (i + span < end) -> body else exit      (i < end when copies == 1)
//   body:     a' = body(i, a); a'' = body(i + step, a'); ... (copies times)
//             br head(i + stride, a''...)
//   exit:
//
// The results are head's `a...` parameters (and `i`), which are valid in the
// exit block because the head dominates it; no copies into the exit block
// are needed. With copies == 1 a body that ends in its own terminator simply
// has no back-edge; with copies > 1 that is an error because the next copy
// would land after the terminator.
std::vector<Value*> KernelBuilder::emit_loop(Value* start, Value* end, Value* step, const std::vector<Value*>& inits,
                                             const LoopBodyN& body, unsigned copies, Value** final_i) {
    if (copies == 0) throw std::invalid_argument("KernelBuilder: loop unroll factor must be >= 1");
    BasicBlock* from = b_.current_block();
    BasicBlock* head = b_.append_block("for_head");
    BasicBlock* body_bb = b_.append_block("for_body");
    BasicBlock* exit = b_.append_block("for_exit");
    Value* i = b_.add_block_param(head, start->type());
    std::vector<Value*> accs;
    for (Value* init : inits) accs.push_back(b_.add_block_param(head, init->type()));

    b_.position_at_end(from);
    auto count = [&](unsigned c) -> Value* {
        return start->type().is_i64() ? b_.build_iconst_i64(static_cast<int64_t>(c)) : b_.build_iconst_i32(static_cast<int32_t>(c));
    };
    Value* span = nullptr;                       // step * (copies - 1), loop-invariant
    Value* stride = step;                        // step * copies
    if (copies > 1) {
        span = copies == 2 ? step : b_.build_mul(step, count(copies - 1));
        stride = b_.build_mul(step, count(copies));
    }
    std::vector<Value*> entry_args = {start};
    entry_args.insert(entry_args.end(), inits.begin(), inits.end());
    b_.build_br(head, entry_args);

    b_.position_at_end(head);
    Value* last = span ? b_.build_add(i, span) : i;
    b_.build_br_if(b_.build_slt(last, end), body_bb, exit);

    b_.position_at_end(body_bb);
    Value* ic = i;
    std::vector<Value*> cur = accs;
    for (unsigned c = 0; c < copies; ++c) {
        if (c > 0) {
            if (b_.current_block()->terminator()) {
                throw std::invalid_argument("KernelBuilder: an unrolled loop body must not end in its own terminator");
            }
            ic = b_.build_add(ic, step);
        }
        cur = body(ic, cur);
        if (cur.size() != inits.size()) throw std::invalid_argument("KernelBuilder::for_range_reduce_n: body returned the wrong number of values");
    }
    if (!b_.current_block()->terminator()) {
        std::vector<Value*> back_args = {b_.build_add(i, stride)};
        back_args.insert(back_args.end(), cur.begin(), cur.end());
        b_.build_br(head, back_args);
    } else if (copies > 1) {
        throw std::invalid_argument("KernelBuilder: an unrolled loop body must not end in its own terminator");
    }

    b_.position_at_end(exit);
    if (final_i) *final_i = i;
    return accs;
}

// for (i = start; i < end; i += step) body(i)
void KernelBuilder::for_range(Value* start, Value* end, Value* step, const std::function<void(Value*)>& body,
                              unsigned unroll) {
    for_range_reduce_n(start, end, step, {}, [&](Value* i, const std::vector<Value*>&) {
        body(i);
        return std::vector<Value*>{};
    }, unroll);
}

// for (i = start; i < end; i += step) acc = body(i, acc)
Value* KernelBuilder::for_range_reduce(Value* start, Value* end, Value* step, Value* init,
                                       const std::function<Value*(Value*, Value*)>& body, unsigned unroll) {
    std::vector<Value*> out = for_range_reduce_n(start, end, step, {init}, [&](Value* i, const std::vector<Value*>& accs) {
        return std::vector<Value*>{body(i, accs[0])};
    }, unroll);
    return out[0];
}

// for (i = start; i < end; i += step) a... = body(i, a...). Unrolled: the
// main loop runs `unroll` bodies per iteration while a full group is left,
// then the remainder loop (one body per iteration) picks up where it stopped,
// carrying the main loop's accumulators.
std::vector<Value*> KernelBuilder::for_range_reduce_n(Value* start, Value* end, Value* step, const std::vector<Value*>& inits,
                                                      const LoopBodyN& body, unsigned unroll) {
    if (unroll <= 1) return emit_loop(start, end, step, inits, body, 1, nullptr);
    Value* rest = nullptr;
    std::vector<Value*> accs = emit_loop(start, end, step, inits, body, unroll, &rest);
    return emit_loop(rest, end, step, accs, body, 1, nullptr);
}

} // namespace brass::codegen
