#pragma once

#include <brass/target/target.hpp>
#include <brass/target/spirv_target.hpp>
#include <brass/object/object_writer.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/function.hpp>
#include <brass/mir/block.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/types.hpp>
#include <brass/mir/loop_parallel.hpp>
#include <brass/runtime/parallel_runtime.hpp>
#include <brass/codegen/jit_exec.hpp>

#include <functional>
#include <string>
#include <string_view>
#include <vector>
#include <memory>
#include <unordered_map>
#include <cstdint>
#include <cstddef>

namespace brass::codegen {

struct KernelOptions {
    int opt_level = 2;
    bool enable_optimizations = true;
    bool enable_sroa = true;
    bool enable_bce = true;
    bool enable_smt_guard_elim = true;
    bool enable_superopt = true;
    bool enable_avx2 = true;
    bool enable_fma = true;
    bool enable_fp_reassociation = true;
    bool enable_vectorize = true;
    bool enable_slp = true;
    bool enable_unroll = true;
    size_t unroll_factor = 4;
    bool enable_trace_layout = true;
    bool enable_pre_ra_schedule = false;
    bool enable_post_ra_schedule = true;
    bool enable_software_pipelining = true;
    bool enable_parallel = false;
    uint64_t parallel_threshold = 1000;
    uint32_t parallel_workers = 0; // 0 = hardware concurrency
    ParallelLoopStats* parallel_stats = nullptr;
    bool enable_ftz_daz = true;

    static KernelOptions audio_realtime() {
        KernelOptions opts;
        opts.opt_level = 2;
        opts.enable_optimizations = true;
        opts.enable_sroa = true;
        opts.enable_bce = true;
        opts.enable_smt_guard_elim = true;
        opts.enable_superopt = true;
        opts.enable_avx2 = true;
        opts.enable_fma = true;
        opts.enable_fp_reassociation = true;
        opts.enable_vectorize = false; // loops explicitly structured via AudioKernelBuilder
        opts.enable_slp = false;
        opts.enable_unroll = true;
        opts.unroll_factor = 2;
        opts.enable_parallel = false;
        opts.enable_ftz_daz = true;
        return opts;
    }
};

using KernelJitOptions = KernelOptions;

// Convenience helper to dispatch [start, end) iterations across brass's persistent DOALL worker pool.
template <typename BodyFn>
inline void parallel_for(int64_t start, int64_t end, BodyFn&& fn, uint64_t grain_size = 0) {
    if (end <= start) return;
    using FnType = std::remove_reference_t<BodyFn>;
    struct Context {
        int64_t base;
        FnType* body;
    } ctx{start, &fn};
    uint64_t trip_count = static_cast<uint64_t>(end - start);
    ::brass::runtime::parallel_for_entry(
        trip_count,
        grain_size,
        +[](uint64_t chunk_start, uint64_t chunk_end, void* raw_ctx) {
            auto* c = static_cast<Context*>(raw_ctx);
            (*c->body)(c->base + static_cast<int64_t>(chunk_start),
                       c->base + static_cast<int64_t>(chunk_end));
        },
        &ctx,
        runtime::ReductionKind::None,
        nullptr
    );
}

inline void brass_parallel_for(int64_t start, int64_t end, void (*fn)(int64_t, void*), void* user_ctx) {
    if (end <= start || !fn) return;
    struct Context {
        int64_t base;
        void (*fn)(int64_t, void*);
        void* user_ctx;
    } ctx{start, fn, user_ctx};
    uint64_t trip_count = static_cast<uint64_t>(end - start);
    ::brass::runtime::parallel_for_entry(
        trip_count,
        0,
        +[](uint64_t chunk_start, uint64_t chunk_end, void* raw_ctx) {
            auto* c = static_cast<Context*>(raw_ctx);
            for (uint64_t i = chunk_start; i < chunk_end; ++i) {
                c->fn(c->base + static_cast<int64_t>(i), c->user_ctx);
            }
        },
        &ctx,
        runtime::ReductionKind::None,
        nullptr
    );
}

inline void brass_parallel_for_range(int64_t start, int64_t end, void (*fn)(int64_t, int64_t, void*), void* user_ctx, uint64_t grain_size = 0) {
    if (end <= start || !fn) return;
    struct Context {
        int64_t base;
        void (*fn)(int64_t, int64_t, void*);
        void* user_ctx;
    } ctx{start, fn, user_ctx};
    uint64_t trip_count = static_cast<uint64_t>(end - start);
    ::brass::runtime::parallel_for_entry(
        trip_count,
        grain_size,
        +[](uint64_t chunk_start, uint64_t chunk_end, void* raw_ctx) {
            auto* c = static_cast<Context*>(raw_ctx);
            c->fn(c->base + static_cast<int64_t>(chunk_start),
                  c->base + static_cast<int64_t>(chunk_end),
                  c->user_ctx);
        },
        &ctx,
        runtime::ReductionKind::None,
        nullptr
    );
}

struct KernelDependenceInfo {
    DependenceKind kind = DependenceKind::None;
    DependenceDir dir = DependenceDir::Equal;
    int64_t distance = 0;
    bool has_distance = false;
    bool is_loop_carried = false;
};

struct KernelLoopAnalysis {
    bool is_parallelizable = false;
    bool is_doall = false;
    bool is_reduction = false;
    bool has_const_trip_count = false;
    uint64_t const_trip_count = 0;
    std::string rejection_reason;
    std::vector<KernelDependenceInfo> dependences;
};

class KernelFunction {
public:
    KernelFunction() = default;
    KernelFunction(
        std::string name,
        void* entry_point,
        size_t code_size,
        std::shared_ptr<JitExecutionEngine> engine
    ) : name_(std::move(name)),
        entry_point_(entry_point),
        code_size_(code_size),
        engine_(std::move(engine)) {}

    /// Wrap a symbol entry point kept alive by an arbitrary owner (e.g. a
    /// cached NativeModule from brass::cache::NativeModuleCache).
    static KernelFunction from_owner(
        std::string name,
        void* entry_point,
        size_t code_size,
        std::shared_ptr<const void> owner
    ) {
        KernelFunction kf;
        kf.name_ = std::move(name);
        kf.entry_point_ = entry_point;
        kf.code_size_ = code_size;
        kf.owner_ = std::move(owner);
        return kf;
    }

    bool is_valid() const noexcept { return entry_point_ != nullptr; }
    explicit operator bool() const noexcept { return is_valid(); }

    std::string_view name() const noexcept { return name_; }
    void* entry_point() const noexcept { return entry_point_; }
    size_t code_size() const noexcept { return code_size_; }

    template <typename FuncPtr>
    FuncPtr get_function_pointer() const noexcept {
        return reinterpret_cast<FuncPtr>(entry_point_);
    }

    template <typename FuncPtr>
    FuncPtr as() const noexcept {
        return get_function_pointer<FuncPtr>();
    }

    std::shared_ptr<JitExecutionEngine> engine() const noexcept { return engine_; }

private:
    std::string name_;
    void* entry_point_ = nullptr;
    size_t code_size_ = 0;
    std::shared_ptr<JitExecutionEngine> engine_;
    std::shared_ptr<const void> owner_;
};

class KernelBuilder {
public:
    explicit KernelBuilder(Builder& b) noexcept : b_(b) {}
    KernelBuilder(Module& mod, Function* fn = nullptr);

    Builder& builder() noexcept { return b_; }
    const Builder& builder() const noexcept { return b_; }

    void position_at_end(BasicBlock* bb) noexcept { b_.position_at_end(bb); }

    // Raw typed pointer loads & stores (no GC overhead)
    Value* load_f32(Value* ptr, int32_t offset = 0) { return b_.build_load(Type::f32(), ptr, offset); }
    Value* load_f64(Value* ptr, int32_t offset = 0) { return b_.build_load(Type::f64(), ptr, offset); }
    Value* load_i32(Value* ptr, int32_t offset = 0) { return b_.build_load(Type::i32(), ptr, offset); }
    Value* load_i64(Value* ptr, int32_t offset = 0) { return b_.build_load(Type::i64(), ptr, offset); }

    Value* load_f32_indexed(Value* ptr, Value* index, uint8_t scale = 4, int32_t offset = 0) {
        return b_.build_load_indexed(Type::f32(), ptr, index, scale, offset);
    }
    Value* load_f64_indexed(Value* ptr, Value* index, uint8_t scale = 8, int32_t offset = 0) {
        return b_.build_load_indexed(Type::f64(), ptr, index, scale, offset);
    }
    Value* load_i32_indexed(Value* ptr, Value* index, uint8_t scale = 4, int32_t offset = 0) {
        return b_.build_load_indexed(Type::i32(), ptr, index, scale, offset);
    }
    Value* load_i64_indexed(Value* ptr, Value* index, uint8_t scale = 8, int32_t offset = 0) {
        return b_.build_load_indexed(Type::i64(), ptr, index, scale, offset);
    }

    Instruction* store_f32(Value* ptr, Value* val, int32_t offset = 0) {
        return b_.build_store(Type::f32(), ptr, offset, val);
    }
    Instruction* store_f64(Value* ptr, Value* val, int32_t offset = 0) {
        return b_.build_store(Type::f64(), ptr, offset, val);
    }
    Instruction* store_i32(Value* ptr, Value* val, int32_t offset = 0) {
        return b_.build_store(Type::i32(), ptr, offset, val);
    }
    Instruction* store_i64(Value* ptr, Value* val, int32_t offset = 0) {
        return b_.build_store(Type::i64(), ptr, offset, val);
    }

    Instruction* store_f32_indexed(Value* ptr, Value* index, Value* val, uint8_t scale = 4, int32_t offset = 0) {
        return b_.build_store_indexed(Type::f32(), ptr, index, scale, offset, val);
    }
    Instruction* store_f64_indexed(Value* ptr, Value* index, Value* val, uint8_t scale = 8, int32_t offset = 0) {
        return b_.build_store_indexed(Type::f64(), ptr, index, scale, offset, val);
    }
    Instruction* store_i32_indexed(Value* ptr, Value* index, Value* val, uint8_t scale = 4, int32_t offset = 0) {
        return b_.build_store_indexed(Type::i32(), ptr, index, scale, offset, val);
    }
    Instruction* store_i64_indexed(Value* ptr, Value* index, Value* val, uint8_t scale = 8, int32_t offset = 0) {
        return b_.build_store_indexed(Type::i64(), ptr, index, scale, offset, val);
    }

    // Vector operations
    Value* vload(Type type, Value* ptr, int32_t offset = 0) { return b_.build_vload(type, ptr, offset); }
    Instruction* vstore(Type type, Value* ptr, int32_t offset, Value* val) { return b_.build_vstore(type, ptr, offset, val); }
    Instruction* vstore(Type type, Value* ptr, Value* val) { return b_.build_vstore(type, ptr, 0, val); }

    Value* vload_f32x4(Value* ptr, int32_t offset = 0) { return b_.build_vload(Type::f32x4(), ptr, offset); }
    Value* vload_f64x2(Value* ptr, int32_t offset = 0) { return b_.build_vload(Type::f64x2(), ptr, offset); }
    Value* vload_f32x8(Value* ptr, int32_t offset = 0) { return b_.build_vload(Type::f32x8(), ptr, offset); }
    Value* vload_f64x4(Value* ptr, int32_t offset = 0) { return b_.build_vload(Type::f64x4(), ptr, offset); }

    Instruction* vstore_f32x4(Value* ptr, Value* val, int32_t offset = 0) { return b_.build_vstore(Type::f32x4(), ptr, offset, val); }
    Instruction* vstore_f64x2(Value* ptr, Value* val, int32_t offset = 0) { return b_.build_vstore(Type::f64x2(), ptr, offset, val); }
    Instruction* vstore_f32x8(Value* ptr, Value* val, int32_t offset = 0) { return b_.build_vstore(Type::f32x8(), ptr, offset, val); }
    Instruction* vstore_f64x4(Value* ptr, Value* val, int32_t offset = 0) { return b_.build_vstore(Type::f64x4(), ptr, offset, val); }

    // Arithmetic & FMA
    Value* add(Value* lhs, Value* rhs) { return b_.build_add(lhs, rhs); }
    Value* sub(Value* lhs, Value* rhs) { return b_.build_sub(lhs, rhs); }
    Value* mul(Value* lhs, Value* rhs) { return b_.build_mul(lhs, rhs); }
    Value* div(Value* lhs, Value* rhs) { return b_.build_sdiv(lhs, rhs); }
    Value* fma(Value* a, Value* b, Value* c) { return b_.build_fma(a, b, c); }
    Value* vfma(Value* a, Value* b, Value* c) { return b_.build_vfma(a, b, c); }

    Value* vadd(Value* lhs, Value* rhs) { return b_.build_vadd(lhs, rhs); }
    Value* vsub(Value* lhs, Value* rhs) { return b_.build_vsub(lhs, rhs); }
    Value* vmul(Value* lhs, Value* rhs) { return b_.build_vmul(lhs, rhs); }
    Value* vdiv(Value* lhs, Value* rhs) { return b_.build_vdiv(lhs, rhs); }
    Value* vmin(Value* lhs, Value* rhs) { return b_.build_vmin(lhs, rhs); }
    Value* vmax(Value* lhs, Value* rhs) { return b_.build_vmax(lhs, rhs); }
    Value* vbroadcast(Type vec_type, Value* scalar_val) { return b_.build_vbroadcast(vec_type, scalar_val); }
    Value* vzero(Type vec_type) { return b_.build_vzero(vec_type); }
    Value* vshuffle(Value* a, Value* b, uint32_t mask) { return b_.build_vshuffle(a, b, mask); }
    Value* vextract_lane(Value* vec_val, uint32_t lane) { return b_.build_vextract_lane(vec_val, lane); }

    // Scratch-free pure-register horizontal sum of an F32x8 vector:
    // folds within each 128-bit half via per-half shuffles (0xB1, 0x4E) then
    // adds lane 0 and lane 4 without touching memory.
    Value* vreduce_add_f32x8(Value* v) {
        Value* s1 = b_.build_vshuffle(v, v, 0xB1);
        Value* sum2 = b_.build_vadd(v, s1);
        Value* s2 = b_.build_vshuffle(sum2, sum2, 0x4E);
        Value* sum4 = b_.build_vadd(sum2, s2);
        return b_.build_add(b_.build_vextract_lane(sum4, 0), b_.build_vextract_lane(sum4, 4));
    }

    // Activation helpers
    Value* relu(Value* val);
    Value* relu_bias(Value* val, Value* bias);

    // ------------------------------------------------------------------
    // GPU (PTX) kernel helpers. Each is a few lines of MIR around a
    // `ptx_*` builtin call (lowered by PtxISel, see
    // docs/ptx_kernel_authoring.md); nothing here knows PTX syntax.
    // Implemented in src/codegen/kernel_builder_ptx.cpp.
    // ------------------------------------------------------------------

    // Constants
    Value* const_i32(int32_t v) { return b_.build_iconst_i32(v); }
    Value* const_i64(int64_t v) { return b_.build_iconst_i64(v); }
    Value* const_f32(float v) { return b_.build_fconst_f32(v); }

    // Thread / block / grid indices (all i32)
    Value* tid_x();     Value* tid_y();     Value* tid_z();
    Value* ctaid_x();   Value* ctaid_y();   Value* ctaid_z();
    Value* ntid_x();    Value* ntid_y();    Value* ntid_z();
    Value* nctaid_x();  Value* nctaid_y();  Value* nctaid_z();
    Value* lane_id();
    Value* warp_id();        // tid_x >> 5 (the warp index within the block, not %warpid)
    Value* global_tid_x();   // ctaid_x * ntid_x + tid_x

    // Barriers
    Instruction* sync();                 // bar.sync 0
    Instruction* bar_sync(uint32_t id);  // bar.sync <id>
    Instruction* subgroup_barrier();     // bar.warp.sync / subgroupBarrier

    Value* subgroup_id();                // subgroup index within workgroup / tid_x >> 5

    // Warp shuffles: 32-bit values (f32 or i32); delta/lane may be a constant.
    Value* shfl_down_f32(Value* v, uint32_t delta);
    Value* shfl_down_f32(Value* v, Value* delta);
    Value* shfl_up_f32(Value* v, uint32_t delta);
    Value* shfl_bfly_f32(Value* v, uint32_t lane_mask);
    Value* shfl_idx_f32(Value* v, uint32_t src_lane);
    Value* shfl_idx_f32(Value* v, Value* src_lane);
    Value* shfl_down_i32(Value* v, uint32_t delta);
    Value* shfl_bfly_i32(Value* v, uint32_t lane_mask);
    Value* shfl_idx_i32(Value* v, uint32_t src_lane);

    // Reductions. warp_reduce_* leave the full-warp result in lane 0 (the
    // other lanes hold partial sums). block_reduce_sum_f32 leaves the block
    // total in *every* thread; `shared_scratch` must be a shared_alloc_f32 of
    // at least 32 elements, the block size must be a multiple of 32 (up to
    // 1024) and every thread of the block must reach the call. It contains
    // two bar.sync and may be called repeatedly with the same scratch. The
    // builder is left positioned in a new block that the call created.
    Value* warp_reduce_sum_f32(Value* v);
    Value* warp_reduce_max_f32(Value* v);
    Value* block_reduce_sum_f32(Value* v, Value* shared_scratch);

    // Shared memory (per-kernel .shared arrays; count is a compile-time constant)
    Value* shared_alloc_f32(uint32_t count);
    Value* shared_alloc_i32(uint32_t count);
    Value* shared_load_f32(Value* smem, int32_t byte_offset = 0);
    Value* shared_load_f32_indexed(Value* smem, Value* index);
    Instruction* shared_store_f32(Value* smem, Value* val, int32_t byte_offset = 0);
    Instruction* shared_store_f32_indexed(Value* smem, Value* index, Value* val);
    Value* shared_load_i32(Value* smem, int32_t byte_offset = 0);
    Value* shared_load_i32_indexed(Value* smem, Value* index);
    Instruction* shared_store_i32(Value* smem, Value* val, int32_t byte_offset = 0);
    Instruction* shared_store_i32_indexed(Value* smem, Value* index, Value* val);
    Value* shared_alloc_i32x4(uint32_t count);
    Value* shared_load_i32x4_indexed(Value* smem, Value* index);
    Instruction* shared_store_i32x4_indexed(Value* smem, Value* index, Value* val);
    Value* shared_load_f32_from_v4(Value* smem, Value* f32_index);
    Value* shared_alloc_u16(uint32_t count);
    Value* shared_load_u16_indexed(Value* smem, Value* index);
    Instruction* shared_store_u16_indexed(Value* smem, Value* index, Value* val);

    // Fast math (f32)
    Value* rcp_approx(Value* x);
    Value* div_approx(Value* a, Value* b);
    Value* ex2_approx(Value* x);
    Value* lg2_approx(Value* x);
    Value* exp_fast(Value* x);      // ex2(x * log2 e)
    Value* log_fast(Value* x);      // lg2(x) * ln 2
    Value* rsqrt_approx(Value* x);
    Value* sqrt_approx(Value* x);
    Value* fabs(Value* x);          // f32 or f64
    Value* fmin(Value* a, Value* b);
    Value* fmax(Value* a, Value* b);
    Value* sin_approx(Value* x);
    Value* cos_approx(Value* x);
    Value* tanh_approx(Value* x);
    Value* clamp_f32(Value* x, Value* lo, Value* hi);
    Value* mix_f32(Value* x, Value* y, Value* a);
    Value* smoothstep_f32(Value* edge0, Value* edge1, Value* x);
    Value* step_f32(Value* edge, Value* x);

    // Conversions
    Value* f16_to_f32(Value* bits_i32);
    Value* f32_to_f16(Value* x);     // i32 holding the f16 bits
    Value* bf16_to_f32(Value* bits_i32);
    Value* f32_to_bf16(Value* x);    // i32 holding the bf16 bits (RNE + qNaN)
    Value* mul_hi_u32(Value* a, Value* b);
    Value* u32_to_f32(Value* x);
    Value* i32_to_f32(Value* x);
    Value* f32_to_u32(Value* x);
    Value* f32_to_i32(Value* x);
    Value* sdot4(Value* a_i32, Value* b_i32, Value* acc_i32);
    Value* pack_f16x2(Value* lo_f32, Value* hi_f32);
    Value* f16_hi_to_f32(Value* bits_i32);
    Value* ldexp_f32(Value* x_f32, Value* exp_i32);

    // 16x16x16 subgroup cooperative matrix / tensor-core fragments (FP16 inputs, FP32 acc)
    Value* coop_alloc_a();
    Value* coop_alloc_b();
    Value* coop_alloc_acc();
    Instruction* coop_fill_acc(Value* acc, Value* val_f32);
    Instruction* coop_load_a(Value* a, Value* ptr, Value* stride_elems, bool col_major);
    Instruction* coop_load_b(Value* b, Value* ptr, Value* stride_elems, bool col_major);
    Instruction* coop_load_acc(Value* acc, Value* ptr, Value* stride_elems, bool col_major, bool src_is_f16 = false);
    Instruction* coop_mma(Value* acc, Value* a, Value* b);
    Instruction* coop_store_acc(Value* acc, Value* ptr, Value* stride_elems, bool col_major, bool dst_is_f16 = false);
    Instruction* coop_scale_acc(Value* acc, Value* scalar_f32);
    Instruction* coop_add_acc(Value* dst_acc, Value* rhs_acc);
    Value* coop_acc_len(Value* acc);
    Value* coop_get_acc(Value* acc, Value* idx);
    Instruction* coop_set_acc(Value* acc, Value* idx, Value* val_f32);

    // Narrow global loads/stores (result/value in i32, zero- or sign-extended)
    Value* load_u8(Value* ptr, int32_t byte_offset = 0);
    Value* load_s8(Value* ptr, int32_t byte_offset = 0);
    Value* load_u16(Value* ptr, int32_t byte_offset = 0);
    Value* load_s16(Value* ptr, int32_t byte_offset = 0);
    Instruction* store_u8(Value* ptr, Value* val, int32_t byte_offset = 0);
    Instruction* store_u16(Value* ptr, Value* val, int32_t byte_offset = 0);

    // Atomics (global memory; return the previous value)
    Value* atom_add_f32(Value* ptr, Value* val);
    Value* atom_add_i32(Value* ptr, Value* val);
    Value* atom_add_u32(Value* ptr, Value* val);
    Value* atom_min_i32(Value* ptr, Value* val);
    Value* atom_min_u32(Value* ptr, Value* val);
    Value* atom_max_i32(Value* ptr, Value* val);
    Value* atom_max_u32(Value* ptr, Value* val);
    Value* atom_exch_i32(Value* ptr, Value* val);
    Value* atom_exch_u32(Value* ptr, Value* val);
    Value* atom_exch_f32(Value* ptr, Value* val);
    Value* atom_and_i32(Value* ptr, Value* val);
    Value* atom_and_u32(Value* ptr, Value* val);
    Value* atom_or_i32(Value* ptr, Value* val);
    Value* atom_or_u32(Value* ptr, Value* val);
    Value* atom_xor_i32(Value* ptr, Value* val);
    Value* atom_xor_u32(Value* ptr, Value* val);
    Value* atom_cas_i32(Value* ptr, Value* cmp, Value* val);
    Value* atom_cas_u32(Value* ptr, Value* cmp, Value* val);
    // ... of 64 bits (i64 values; u64 where the order is unsigned)
    Value* atom_add_i64(Value* ptr, Value* val);
    Value* atom_min_i64(Value* ptr, Value* val);
    Value* atom_min_u64(Value* ptr, Value* val);
    Value* atom_max_i64(Value* ptr, Value* val);
    Value* atom_max_u64(Value* ptr, Value* val);
    Value* atom_exch_i64(Value* ptr, Value* val);
    Value* atom_and_i64(Value* ptr, Value* val);
    Value* atom_or_i64(Value* ptr, Value* val);
    Value* atom_xor_i64(Value* ptr, Value* val);
    Value* atom_cas_i64(Value* ptr, Value* cmp, Value* val);

    // Atomics (shared memory; return the previous value)
    Value* atom_shared_add_f32(Value* ptr, Value* val);
    Value* atom_shared_add_i32(Value* ptr, Value* val);
    Value* atom_shared_add_u32(Value* ptr, Value* val);
    Value* atom_shared_min_i32(Value* ptr, Value* val);
    Value* atom_shared_min_u32(Value* ptr, Value* val);
    Value* atom_shared_max_i32(Value* ptr, Value* val);
    Value* atom_shared_max_u32(Value* ptr, Value* val);
    Value* atom_shared_exch_i32(Value* ptr, Value* val);
    Value* atom_shared_exch_u32(Value* ptr, Value* val);
    Value* atom_shared_exch_f32(Value* ptr, Value* val);
    Value* atom_shared_and_i32(Value* ptr, Value* val);
    Value* atom_shared_and_u32(Value* ptr, Value* val);
    Value* atom_shared_or_i32(Value* ptr, Value* val);
    Value* atom_shared_or_u32(Value* ptr, Value* val);
    Value* atom_shared_xor_i32(Value* ptr, Value* val);
    Value* atom_shared_xor_u32(Value* ptr, Value* val);
    Value* atom_shared_cas_i32(Value* ptr, Value* cmp, Value* val);
    Value* atom_shared_cas_u32(Value* ptr, Value* cmp, Value* val);

    // ------------------------------------------------------------------
    // SPIR-V descriptor-bound textures and storage images
    // ------------------------------------------------------------------
    // The image a call reads or writes: its descriptor, shape and texel
    // scalar, a storage image's spv::ImageFormat, and for a texture read
    // through a separate sampler, that sampler's descriptor (sampler_set -1:
    // the image is a combined image sampler; -2: a sampled image read without
    // a sampler, by a fetch or a size or level query). Coordinates are the image's
    // dimensions (a cube's: a direction, three), then the layer when arrayed;
    // f32 for a sample, i32 for a fetch or a storage image. A texel is an
    // f32x4, or an i32x4 holding u32 lanes for a U32 image.
    struct ImageRef {
        uint32_t set = 0, binding = 0;
        target::SpirvImageDim dim = target::SpirvImageDim::D2;
        bool arrayed = false;
        bool depth = false;   // a depth image: sampled by comparison
        // Several samples a texel (2D only): fetched, its `lod` the sample.
        bool multisampled = false;
        target::SpirvImageScalar scalar = target::SpirvImageScalar::F32;
        uint32_t format = 0;
        int32_t sampler_set = -1, sampler_binding = -1;
    };
    // Filtered: at the implicit LOD (a fragment stage), at `lod`, or with
    // gradients (`dx`, `dy`: a value each of the image's dimensions, no
    // layer); `offset`, if any, constant texels each of its dimensions.
    Value* texture_sample(const ImageRef& img, const std::vector<Value*>& coords,
                          const std::vector<Value*>& offset = {});
    Value* texture_sample_lod(const ImageRef& img, const std::vector<Value*>& coords, Value* lod,
                              const std::vector<Value*>& offset = {});
    Value* texture_sample_grad(const ImageRef& img, const std::vector<Value*>& coords, const std::vector<Value*>& dx,
                               const std::vector<Value*>& dy, const std::vector<Value*>& offset = {});
    // A depth image compared against `ref` (an f32: the share of the
    // filter's texels that pass); `lod` null for the implicit LOD.
    Value* texture_compare(const ImageRef& img, const std::vector<Value*>& coords, Value* ref, Value* lod = nullptr);
    Value* texture_fetch(const ImageRef& img, const std::vector<Value*>& coords, Value* lod);
    // Component 0..3 of the four texels a bilinear sample blends (a depth
    // image: `ref` compared, in place of the component).
    Value* texture_gather(const ImageRef& img, const std::vector<Value*>& coords, Value* component_or_ref);
    // Size at a mip level, an i32x4 with lanes past the coordinate count 0;
    // the mip count.
    Value* texture_size(const ImageRef& img, Value* lod);
    Value* texture_levels(const ImageRef& img);
    Value* image_load(const ImageRef& img, const std::vector<Value*>& coords);
    Instruction* image_store(const ImageRef& img, const std::vector<Value*>& coords, Value* texel);
    Value* image_size(const ImageRef& img);

    // ------------------------------------------------------------------
    // SPIR-V graphics rendering stages (Vertex & Fragment)
    // ------------------------------------------------------------------
    Value* vertex_index();
    Value* instance_index();
    Value* frag_coord_x();
    Value* frag_coord_y();
    Value* frag_coord_z();
    Value* frag_coord_w();
    Value* frag_coord_vec4();

    // A stage input's lane, and a stage output's lanes, at a location: `lanes`
    // f32 or i32 (`integer`) of a scalar or vector variable, a fragment
    // input interpolated as `interp` (target::kSpirvStageFlat /
    // NoPerspective; an integer input is flat).
    Value* stage_input(uint32_t location, uint32_t lanes, uint32_t lane, bool integer = false, uint32_t interp = 0);
    Instruction* stage_output(uint32_t location, const std::vector<Value*>& lanes);
    Instruction* set_vertex_position(Value* x, Value* y, Value* z, Value* w);
    Instruction* set_vertex_position_vec4(Value* xyzw);
    Instruction* set_frag_color(uint32_t location, Value* r, Value* g, Value* b, Value* a) {
        return stage_output(location, {r, g, b, a});
    }
    Instruction* set_frag_color_vec4(uint32_t location, Value* rgba);
    Instruction* set_frag_depth(Value* depth);   // BuiltIn FragDepth
    // FragDepth, promised never above the rasterized depth (DepthLess), so
    // early depth tests still run.
    Instruction* set_frag_depth_less(Value* depth);

    // A 32-bit word (`type` f32 or i32) of a buffer at a descriptor, at a
    // byte offset its layout gives: a uniform buffer (std140) of `uniform_bytes`,
    // or a storage buffer (std430) when that is 0.
    Value* buffer_load(uint32_t set, uint32_t binding, uint32_t uniform_bytes, Value* offset, Type type);
    Instruction* buffer_store(uint32_t set, uint32_t binding, Value* offset, Value* value);   // a storage buffer
    Value* buffer_length(uint32_t set, uint32_t binding);   // a storage buffer's 32-bit words (i32)
    Value* buffer_atomic_add_i32(uint32_t set, uint32_t binding, Value* offset, Value* value);
    Value* buffer_atomic_add_u32(uint32_t set, uint32_t binding, Value* offset, Value* value);
    Value* buffer_atomic_min_i32(uint32_t set, uint32_t binding, Value* offset, Value* value);
    Value* buffer_atomic_min_u32(uint32_t set, uint32_t binding, Value* offset, Value* value);
    Value* buffer_atomic_max_i32(uint32_t set, uint32_t binding, Value* offset, Value* value);
    Value* buffer_atomic_max_u32(uint32_t set, uint32_t binding, Value* offset, Value* value);
    Value* buffer_atomic_exch_i32(uint32_t set, uint32_t binding, Value* offset, Value* value);
    Value* buffer_atomic_exch_u32(uint32_t set, uint32_t binding, Value* offset, Value* value);
    Value* buffer_atomic_exch_f32(uint32_t set, uint32_t binding, Value* offset, Value* value);
    Value* buffer_atomic_and_i32(uint32_t set, uint32_t binding, Value* offset, Value* value);
    Value* buffer_atomic_and_u32(uint32_t set, uint32_t binding, Value* offset, Value* value);
    Value* buffer_atomic_or_i32(uint32_t set, uint32_t binding, Value* offset, Value* value);
    Value* buffer_atomic_or_u32(uint32_t set, uint32_t binding, Value* offset, Value* value);
    Value* buffer_atomic_xor_i32(uint32_t set, uint32_t binding, Value* offset, Value* value);
    Value* buffer_atomic_xor_u32(uint32_t set, uint32_t binding, Value* offset, Value* value);
    Value* buffer_atomic_cas_i32(uint32_t set, uint32_t binding, Value* offset, Value* cmp, Value* value);
    Value* buffer_atomic_cas_u32(uint32_t set, uint32_t binding, Value* offset, Value* cmp, Value* value);
    // ... of 64 bits. A buffer loaded from, stored to or atomically changed by
    // the i64 is an array of them: every access to it is of 64 bits.
    Value* buffer_atomic_add_i64(uint32_t set, uint32_t binding, Value* offset, Value* value);
    Value* buffer_atomic_min_i64(uint32_t set, uint32_t binding, Value* offset, Value* value);
    Value* buffer_atomic_min_u64(uint32_t set, uint32_t binding, Value* offset, Value* value);
    Value* buffer_atomic_max_i64(uint32_t set, uint32_t binding, Value* offset, Value* value);
    Value* buffer_atomic_max_u64(uint32_t set, uint32_t binding, Value* offset, Value* value);
    Value* buffer_atomic_exch_i64(uint32_t set, uint32_t binding, Value* offset, Value* value);
    Value* buffer_atomic_and_i64(uint32_t set, uint32_t binding, Value* offset, Value* value);
    Value* buffer_atomic_or_i64(uint32_t set, uint32_t binding, Value* offset, Value* value);
    Value* buffer_atomic_xor_i64(uint32_t set, uint32_t binding, Value* offset, Value* value);
    Value* buffer_atomic_cas_i64(uint32_t set, uint32_t binding, Value* offset, Value* cmp, Value* value);

    // ------------------------------------------------------------------
    // SPIR-V hardware ray queries (SPV_KHR_ray_query)
    // ------------------------------------------------------------------
    Value* rq_alloc();
    Instruction* rq_init(Value* rq, uint32_t set, uint32_t binding, Value* flags, Value* mask,
                         Value* ox, Value* oy, Value* oz, Value* tmin,
                         Value* dx, Value* dy, Value* dz, Value* tmax);
    Value* rq_proceed(Value* rq);
    Instruction* rq_terminate(Value* rq);
    Instruction* rq_confirm(Value* rq);
    Instruction* rq_generate(Value* rq, Value* hit_t);
    Value* rq_type(Value* rq, bool committed);
    Value* rq_t(Value* rq, bool committed);
    Value* rq_instance_custom_index(Value* rq, bool committed);
    Value* rq_instance_id(Value* rq, bool committed);
    Value* rq_geometry_index(Value* rq, bool committed);
    Value* rq_primitive_index(Value* rq, bool committed);
    Value* rq_barycentrics(Value* rq, bool committed);
    Value* rq_front_face(Value* rq, bool committed);
    Value* rq_candidate_aabb_opaque(Value* rq);
    Value* rq_object_ray_origin(Value* rq, bool committed);
    Value* rq_object_ray_direction(Value* rq, bool committed);
    Value* rq_object_to_world_col(Value* rq, bool committed, uint32_t col);
    Value* rq_world_to_object_col(Value* rq, bool committed, uint32_t col);

    // Structured control flow. All leave the builder positioned in the
    // join/exit block they create. `body` receives the induction variable
    // (same type as `start`, i32 or i64); the loop runs while i < end (signed).
    //
    // `unroll` > 1 emits `unroll` copies of the body per iteration: a main
    // loop over i while i + step * (unroll - 1) < end, stepping by
    // step * unroll and calling body(i), body(i + step), ..., then a
    // remainder loop with the plain step for the elements that are left.
    // Element order per thread is unchanged. An unrolled body must not end
    // in its own terminator (the copies are concatenated in one block).
    void if_then(Value* cond, const std::function<void()>& body);
    // for (i = start; i < end; i += step) body(i). With unroll == 1 the body
    // may end in its own terminator (e.g. a `ret`).
    void for_range(Value* start, Value* end, Value* step, const std::function<void(Value*)>& body,
                   unsigned unroll = 1);
    // for (i = start; i < end; i += step) acc = body(i, acc); returns the
    // final acc (a loop-carried block argument: `body` must return the new
    // value and must not end in its own terminator).
    Value* for_range_reduce(Value* start, Value* end, Value* step, Value* init,
                            const std::function<Value*(Value*, Value*)>& body, unsigned unroll = 1);
    // Same with several loop-carried values (one block argument each): `body`
    // returns the new values in the order of `inits` (same count and types).
    using LoopBodyN = std::function<std::vector<Value*>(Value*, const std::vector<Value*>&)>;
    std::vector<Value*> for_range_reduce_n(Value* start, Value* end, Value* step, const std::vector<Value*>& inits,
                                           const LoopBodyN& body, unsigned unroll = 1);

private:
    std::unique_ptr<Builder> owned_builder_;
    Builder& b_;

    // One counted loop with `copies` body copies per iteration; see
    // kernel_builder_ptx.cpp. Returns the final accumulators; `final_i`
    // receives the induction variable's value in the exit block.
    std::vector<Value*> emit_loop(Value* start, Value* end, Value* step, const std::vector<Value*>& inits,
                                  const LoopBodyN& body, unsigned copies, Value** final_i);
};

class KernelJit {
public:
    explicit KernelJit(const KernelOptions& options = KernelOptions(), Target target = Target::host());
    ~KernelJit() = default;

    KernelJit(const KernelJit&) = delete;
    KernelJit& operator=(const KernelJit&) = delete;
    KernelJit(KernelJit&&) noexcept = default;
    KernelJit& operator=(KernelJit&&) noexcept = default;

    const KernelOptions& options() const noexcept { return options_; }
    KernelOptions& options() noexcept { return options_; }
    void set_options(const KernelOptions& options) { options_ = options; }

    const Target& target() const noexcept { return target_; }

    void set_parallel_workers(uint32_t workers);
    uint32_t get_parallel_workers() const;

    void set_parallel_threshold(uint64_t threshold) noexcept { options_.parallel_threshold = threshold; }
    uint64_t get_parallel_threshold() const noexcept { return options_.parallel_threshold; }

    void set_enable_parallel(bool enable) noexcept { options_.enable_parallel = enable; }
    bool is_parallel_enabled() const noexcept { return options_.enable_parallel; }

    void register_external_symbol(std::string_view name, void* address);

    // Polyhedral loop dependence analysis and parallelization
    std::vector<KernelLoopAnalysis> analyze_loops(Function& fn, const ParallelLoopOptions& options = {}) const;
    bool auto_parallelize(Function& fn, const ParallelLoopOptions& options = {}) const;

    // Kernel compilation
    KernelFunction compile(Function& fn);
    KernelFunction compile(Module& mod, std::string_view entry_name);
    object::ObjectFile compile_object(Module& mod) const;

    // Optimize and verify a MIR module in place using this JIT's KernelOptions.
    void prepare_module(Module& mod) const;
    static void prepare_module(Module& mod, const KernelOptions& options);

private:
    KernelOptions options_;
    Target target_;
    std::unordered_map<std::string, void*> external_symbols_;

    void setup_default_symbols(codegen::JitExecutionEngine& engine) const;
    void run_kernel_optimizations(Module& mod) const;
};

} // namespace brass::codegen

using brass::codegen::brass_parallel_for;
using brass::codegen::brass_parallel_for_range;
