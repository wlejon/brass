#pragma once

#include <brass/mir/module.hpp>
#include <brass/mir/function.hpp>
#include <brass/mir/block.hpp>
#include <brass/mir/instruction.hpp>
#include <brass/core/span.hpp>
#include <string_view>
#include <vector>
#include <initializer_list>
#include <cstdint>

namespace brass {

class Builder {
public:
    Builder() noexcept = default;
    explicit Builder(Module& module) noexcept;
    explicit Builder(Function& fn) noexcept;

    void set_module(Module* m) noexcept { module_ = m; }
    void set_function(Function* fn) noexcept;
    void position_at_end(BasicBlock* bb) noexcept;
    void position_before(Instruction* inst) noexcept;
    void position_after(Instruction* inst) noexcept;

    Module* current_module() const noexcept { return module_; }
    Function* current_function() const noexcept { return function_; }
    BasicBlock* current_block() const noexcept { return block_; }

    void set_current_loc(DebugLoc loc) noexcept { current_loc_ = loc; }
    void set_current_loc(uint32_t file_id, uint32_t line, uint32_t col = 0) noexcept {
        current_loc_ = DebugLoc(file_id, line, col);
    }
    DebugLoc current_loc() const noexcept { return current_loc_; }
    void clear_current_loc() noexcept { current_loc_ = DebugLoc(); }

    BasicBlock* create_block();
    BasicBlock* create_block(std::string_view name);
    BasicBlock* append_block();
    BasicBlock* append_block(std::string_view name);
    Value* add_block_param(BasicBlock* block, Type type);
    Value* add_param(Type type);

    // Constants
    //
    // With constant reuse on, an integer constant built while appending to the
    // end of a block returns the same constant built earlier in that block, if
    // the builder has stayed in the block since. A front end that spells every
    // tag and offset inline says each one once per block instead of once per
    // use. Off by default: a pass that edits a constant in place must not have
    // it shared behind its back.
    void set_const_reuse(bool on) noexcept {
        const_reuse_ = on;
        clear_const_cache();
    }
    bool const_reuse() const noexcept { return const_reuse_; }
    Value* build_iconst_i32(int32_t val);
    Value* build_iconst_i64(int64_t val);
    Value* build_fconst_f32(float val);
    Value* build_fconst_f64(double val);
    Value* build_patchable_const_i32(std::string_view symbol, int32_t initial_val);
    Value* build_patchable_const_i64(std::string_view symbol, int64_t initial_val);

    // Conversions
    Value* build_sext_i64(Value* val);
    Value* build_zext_i64(Value* val);
    Value* build_trunc_i32(Value* val);
    Value* build_trunc_i8(Value* val);
    Value* build_fptosi_i32(Value* val);
    Value* build_fptosi_i64(Value* val);
    Value* build_fptosi_i32_f32(Value* val);
    Value* build_fptosi_i64_f32(Value* val);
    Value* build_sitofp_f64_i32(Value* val);
    Value* build_sitofp_f64_i64(Value* val);
    Value* build_sitofp_f32_i32(Value* val);
    Value* build_sitofp_f32_i64(Value* val);
    Value* build_fptrunc_f32_f64(Value* val);
    Value* build_fpext_f64_f32(Value* val);
    Value* build_fptrunc_f16_f32(Value* val);
    Value* build_fpext_f32_f16(Value* val);
    Value* build_fptrunc_bf16_f32(Value* val);
    Value* build_fpext_f32_bf16(Value* val);
    Value* build_bitcast_i64_f64(Value* val);
    Value* build_bitcast_f64_i64(Value* val);
    Value* build_bitcast_i32_f32(Value* val);
    Value* build_bitcast_f32_i32(Value* val);
    // The bits of a tagged value, and a tagged value from bits.
    Value* build_bitcast_i64_tagged(Value* val);
    Value* build_bitcast_tagged_i64(Value* val);

    // Arithmetic / Logic
    Value* build_add(Value* lhs, Value* rhs);
    Value* build_fadd(Value* lhs, Value* rhs);
    Value* build_sub(Value* lhs, Value* rhs);
    Value* build_mul(Value* lhs, Value* rhs);
    Value* build_fma(Value* a, Value* b, Value* c);
    Value* build_fma_f32(Value* a, Value* b, Value* c);
    Value* build_fma_f64(Value* a, Value* b, Value* c);
    Value* build_sqrt(Value* val);
    Value* build_sqrt_f32(Value* val);
    Value* build_sqrt_f64(Value* val);
    Value* build_floor(Value* val);
    Value* build_floor_f32(Value* val);
    Value* build_floor_f64(Value* val);
    Value* build_ceil(Value* val);
    Value* build_ceil_f32(Value* val);
    Value* build_ceil_f64(Value* val);
    Value* build_round(Value* val);
    Value* build_round_f32(Value* val);
    Value* build_round_f64(Value* val);
    Value* build_fabs(Value* val);
    Value* build_fabs_f32(Value* val);
    Value* build_fabs_f64(Value* val);
    Value* build_fmin(Value* lhs, Value* rhs);
    Value* build_fmin_f32(Value* lhs, Value* rhs);
    Value* build_fmin_f64(Value* lhs, Value* rhs);
    Value* build_fmax(Value* lhs, Value* rhs);
    Value* build_fmax_f32(Value* lhs, Value* rhs);
    Value* build_fmax_f64(Value* lhs, Value* rhs);
    Value* build_sdiv(Value* lhs, Value* rhs);
    Value* build_udiv(Value* lhs, Value* rhs);
    Value* build_smod(Value* lhs, Value* rhs);
    Value* build_umod(Value* lhs, Value* rhs);
    Value* build_neg(Value* val);
    Value* build_and(Value* lhs, Value* rhs);
    Value* build_or(Value* lhs, Value* rhs);
    Value* build_xor(Value* lhs, Value* rhs);
    Value* build_shl(Value* lhs, Value* rhs);
    Value* build_lshr(Value* lhs, Value* rhs);
    Value* build_ashr(Value* lhs, Value* rhs);
    Value* build_not(Value* val);
    Value* build_clz(Value* val);
    Value* build_ctz(Value* val);
    Value* build_popcnt(Value* val);

    // Comparison
    Value* build_eq(Value* lhs, Value* rhs);
    Value* build_ne(Value* lhs, Value* rhs);
    Value* build_slt(Value* lhs, Value* rhs);
    Value* build_ult(Value* lhs, Value* rhs);
    Value* build_sle(Value* lhs, Value* rhs);
    Value* build_ule(Value* lhs, Value* rhs);
    Value* build_sgt(Value* lhs, Value* rhs);
    Value* build_ugt(Value* lhs, Value* rhs);
    Value* build_sge(Value* lhs, Value* rhs);
    Value* build_uge(Value* lhs, Value* rhs);

    // Overflow-checked Arithmetic
    Value* build_sadd_overflow(Value* lhs, Value* rhs);
    Value* build_ssub_overflow(Value* lhs, Value* rhs);
    Value* build_smul_overflow(Value* lhs, Value* rhs);
    Value* build_uadd_overflow(Value* lhs, Value* rhs);
    Value* build_usub_overflow(Value* lhs, Value* rhs);
    Value* build_umul_overflow(Value* lhs, Value* rhs);

    // Selection
    Value* build_select(Value* cond, Value* true_val, Value* false_val);

    // Pinned registers (see Opcode::pinned_tls_read). Both reads yield i64.
    Value* build_pinned_tls_read();
    Instruction* build_pinned_tls_write(Value* addr);
    Value* build_read_sp();

    // Memory
    Value* build_alloca(uint32_t size, uint32_t align = 8);
    // A frame buffer of `words` tagged words, each a GC root at every GC
    // point of the function and zero until the function stores into it.
    Value* build_alloca_tagged(uint32_t words);
    Value* build_load(Type type, Value* base);
    Value* build_load(Type type, Value* base, int32_t offset);
    Instruction* build_store(Type type, Value* base, int32_t offset, Value* val);
    Instruction* build_store(Type type, Value* base, Value* val);
    Value* build_load_indexed(Type type, Value* base, Value* index, uint8_t scale);
    Value* build_load_indexed(Type type, Value* base, Value* index, uint8_t scale, int32_t offset);
    Instruction* build_store_indexed(Type type, Value* base, Value* index, uint8_t scale, int32_t offset, Value* val);
    Instruction* build_store_indexed(Type type, Value* base, Value* index, uint8_t scale, Value* val);
    Instruction* build_write_barrier(Value* obj, Value* val);

    // Sequentially-consistent CPU atomics (i32 and i64)
    Value* build_atomic_load(Type type, Value* ptr);
    Instruction* build_atomic_store(Type type, Value* ptr, Value* val);
    Value* build_atomic_rmw(Opcode op, Type type, Value* ptr, Value* val);
    Value* build_atomic_add(Type type, Value* ptr, Value* val);
    Value* build_atomic_sub(Type type, Value* ptr, Value* val);
    Value* build_atomic_and(Type type, Value* ptr, Value* val);
    Value* build_atomic_or(Type type, Value* ptr, Value* val);
    Value* build_atomic_xor(Type type, Value* ptr, Value* val);
    Value* build_atomic_xchg(Type type, Value* ptr, Value* val);
    Value* build_atomic_cmpxchg(Type type, Value* ptr, Value* expected, Value* desired);
    Instruction* build_cpu_pause();

    // Vector Arithmetic & Logic
    Value* build_vadd(Value* lhs, Value* rhs);
    Value* build_vsub(Value* lhs, Value* rhs);
    Value* build_vmul(Value* lhs, Value* rhs);
    Value* build_vfma(Value* a, Value* b, Value* c);
    Value* build_vdiv(Value* lhs, Value* rhs);
    Value* build_vneg(Value* val);
    Value* build_vmin(Value* lhs, Value* rhs);
    Value* build_vmax(Value* lhs, Value* rhs);
    Value* build_vsqrt(Value* val);
    Value* build_vand(Value* lhs, Value* rhs);
    Value* build_vor(Value* lhs, Value* rhs);
    Value* build_vxor(Value* lhs, Value* rhs);
    Value* build_vnot(Value* val);

    // Vector Memory
    Value* build_vload(Type type, Value* base);
    Value* build_vload(Type type, Value* base, int32_t offset);
    Instruction* build_vstore(Type type, Value* base, Value* val);
    Instruction* build_vstore(Type type, Value* base, int32_t offset, Value* val);

    // Vector Construction & Swizzle
    Value* build_vbroadcast(Type vec_type, Value* scalar_val);
    Value* build_vextract_lane(Value* vec_val, uint32_t lane);
    Value* build_vinsert_lane(Value* vec_val, Value* scalar_val, uint32_t lane);
    Value* build_vshuffle(Value* v1, Value* v2, uint32_t mask);
    Value* build_vzero(Type vec_type);

    // Vector Compare, Select, Shift, Convert & Round (opcodes.hpp)
    Value* build_vcmp(Opcode cmp, Value* lhs, Value* rhs);   // cmp: vcmp_eq .. vcmp_ge
    Value* build_vselect(Value* mask, Value* a, Value* b);
    Value* build_vshl(Value* val, Value* amount);
    Value* build_vlshr(Value* val, Value* amount);
    Value* build_vashr(Value* val, Value* amount);
    Value* build_vconvert(Type to, Value* val);
    Value* build_vbitcast(Type to, Value* val);
    Value* build_vfloor(Value* val);
    Value* build_vceil(Value* val);
    Value* build_vtrunc(Value* val);
    Value* build_vround(Value* val);
    Value* build_vany(Value* mask);

    // Calls & Safepoints
    Value* build_call(std::string_view callee, Type return_type, Span<Value* const> args);
    Value* build_call(std::string_view callee, Type return_type, std::initializer_list<Value*> args);
    Value* build_call(std::string_view callee, Type return_type);
    Value* build_call_indirect(Value* callee_ptr, Type return_type, Span<Value* const> args);
    Value* build_call_indirect(Value* callee_ptr, Type return_type, std::initializer_list<Value*> args);
    Value* build_call_indirect(Value* callee_ptr, Type return_type);
    Value* build_patchable_call(std::string_view patch_symbol, std::string_view callee, Type return_type, Span<Value* const> args);
    Value* build_patchable_call(std::string_view patch_symbol, std::string_view callee, Type return_type, std::initializer_list<Value*> args);
    Value* build_patchable_call(std::string_view patch_symbol, std::string_view callee, Type return_type);
    Value* build_func_addr(std::string_view name);
    Instruction* build_safepoint();
    // Keeps `val` live (and, for a gcref or tagged value, rooted) up to here.
    Instruction* build_keep_alive(Value* val);

    // Speculation
    Instruction* build_guard(Value* cond, std::string_view exit_label, Span<Value* const> state_values);
    Instruction* build_guard(Value* cond, std::string_view exit_label, std::initializer_list<Value*> state_values);
    Instruction* build_guard(Value* cond, std::string_view exit_label);
    Instruction* build_resume_point(uint32_t resume_id);

    // Terminators
    Instruction* build_br(BasicBlock* target);
    Instruction* build_br(BasicBlock* target, Span<Value* const> args);
    Instruction* build_br(BasicBlock* target, std::initializer_list<Value*> args);
    Instruction* build_br_if(Value* cond, BasicBlock* true_target, BasicBlock* false_target);
    Instruction* build_br_if(Value* cond, BasicBlock* true_target, Span<Value* const> true_args, BasicBlock* false_target, Span<Value* const> false_args);
    Instruction* build_br_if(Value* cond, BasicBlock* true_target, std::initializer_list<Value*> true_args, BasicBlock* false_target, std::initializer_list<Value*> false_args);
    Instruction* build_switch(Value* val, BasicBlock* default_target, Span<const SwitchCase> cases);
    Instruction* build_switch(Value* val, BasicBlock* default_target, std::initializer_list<SwitchCase> cases);
    Instruction* build_switch(Value* val, BasicBlock* default_target, Span<Value* const> default_args, Span<const SwitchCase> cases);
    Instruction* build_switch(Value* val, BasicBlock* default_target, std::initializer_list<Value*> default_args, std::initializer_list<SwitchCase> cases);
    Instruction* build_ret(Value* val);
    Instruction* build_ret_void();
    Instruction* build_unreachable();

    // Exceptions & Unwinding
    Instruction* build_throw(Value* val);
    Instruction* build_resume(Value* val = nullptr);
    Value* build_landing_pad(Type type = Type::i64());
    Instruction* build_invoke(std::string_view callee, Type return_type, Span<Value* const> args, BasicBlock* normal_target, BasicBlock* unwind_target);
    Instruction* build_invoke(std::string_view callee, Type return_type, std::initializer_list<Value*> args, BasicBlock* normal_target, BasicBlock* unwind_target);
    Instruction* build_invoke(std::string_view callee, Type return_type, Span<Value* const> args, BasicBlock* normal_target, Span<Value* const> normal_args, BasicBlock* unwind_target, Span<Value* const> unwind_args = {});
    Instruction* build_invoke(std::string_view callee, Type return_type, std::initializer_list<Value*> args, BasicBlock* normal_target, std::initializer_list<Value*> normal_args, BasicBlock* unwind_target, std::initializer_list<Value*> unwind_args = {});

    // Coroutines
    Value* build_coro_create(std::string_view callee, Span<Value* const> args = {});
    Value* build_coro_create(std::string_view callee, std::initializer_list<Value*> args);
    Value* build_coro_suspend(Value* yield_val, uint32_t state_id = 0, Type return_type = Type::i64());
    Value* build_coro_resume(Value* coro_val, Value* input_val = nullptr, Type return_type = Type::i64());
    // A resume passing a mode (an i32: CoroResumeMode, or the producer's
    // own) with the value; a null input resumes with 0.
    Value* build_coro_resume(Value* coro_val, Value* input_val, Value* mode, Type return_type);
    // In a coroutine body with a leading frame parameter `frame`, after a
    // suspend: the mode the resume passed (a load of the frame header's
    // resume_mode, which CoroTransformPass keeps with the resume).
    Value* build_coro_resume_mode(Value* frame);
    Instruction* build_coro_destroy(Value* coro_val);

    Instruction* insert(Instruction* inst);
    Value* create_value(Type type);
    Arena& arena() { return get_arena(); }

private:
    Arena& get_arena();
    StringPool& get_string_pool();
    Value* reuse_const(Opcode op, int64_t val) const noexcept;
    void remember_const(Instruction* inst) noexcept;
    void clear_const_cache() noexcept {
        const_count_ = 0;
        const_next_ = 0;
    }

    static constexpr uint32_t kConstCache = 16;
    Instruction* const_cache_[kConstCache] = {};
    uint32_t const_count_ = 0;
    uint32_t const_next_ = 0;
    bool const_reuse_ = false;

    Module* module_ = nullptr;
    Function* function_ = nullptr;
    BasicBlock* block_ = nullptr;
    Instruction* insert_before_ = nullptr;
    DebugLoc current_loc_;
};

} // namespace brass
