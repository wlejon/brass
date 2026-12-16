// The FastInterpreter dispatch loop: direct threading (computed goto) on
// GCC/Clang, a switch elsewhere. Instructions are 64-bit words (see
// bytecode.hpp); each handler decodes its fields straight from the word.
// Calls, exceptions, coroutines and vectors leave the loop through the
// helpers in the other fast_interpreter_*.cpp files.

#include "fast_interpreter_impl.hpp"
#include <brass/interpreter/float_arith.hpp>
#include <brass/mir/half_float.hpp>
#include <brass/interpreter/twin_exit.hpp>
#include <brass/runtime/osr_coordinator.hpp>
#include <brass/runtime/code_installer.hpp>
#include <brass/runtime/deopt_stress.hpp>
#include <brass/runtime/host_symbols.hpp>
#include <atomic>
#include <cstring>
#include <mutex>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#endif

namespace brass {

namespace {

// What a frame of a module with no interrupt poll compares its backedges
// against: no frame address is below zero, so the poll never fires.
uint64_t kNoInterruptWord = 0;

// Deopt stress (runtime/deopt_stress.hpp): whether this evaluation of a
// passing guard must fail. Only a guard the guard op can exit without a
// handler counts: an exit stub of `module`, or a resume point.
// The resume point is checked first: it is precomputed, where the stub is a
// module lookup by name, and a guard with a resume point can exit either way.
bool stress_fails_guard(const GuardInfo& g, const Module* module, bool has_handler) {
    if (has_handler) return false;
    const bool can_exit =
        g.resume_index >= 0 || (module && !g.exit_stub.empty() && module->get_function(g.exit_stub));
    return can_exit && runtime::deopt_stress_should_fail(g.resume_id);
}

template <typename T>
inline uint64_t load_unaligned(uintptr_t addr) noexcept {
    if constexpr (sizeof(T) == 4 || sizeof(T) == 8) {
        if ((addr & (alignof(T) - 1)) == 0) {
            return static_cast<uint64_t>(
                std::atomic_ref<T>(*reinterpret_cast<T*>(addr)).load(std::memory_order_relaxed));
        }
    }
    T v;
    std::memcpy(&v, reinterpret_cast<const void*>(addr), sizeof(T));
    return static_cast<uint64_t>(v);
}

template <typename T>
inline void store_unaligned(uintptr_t addr, uint64_t raw) noexcept {
    const T v = static_cast<T>(raw);
    std::memcpy(reinterpret_cast<void*>(addr), &v, sizeof(T));
}

#if defined(_MSC_VER)
#define BRASS_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define BRASS_NOINLINE __attribute__((noinline))
#else
#define BRASS_NOINLINE
#endif

[[noreturn]] BRASS_NOINLINE void throw_interp_msg(const char* msg) {
    throw InterpreterException(msg);
}

[[noreturn]] BRASS_NOINLINE void throw_invalid_opcode(BytecodeOp op, const std::string& fn_name) {
    throw InterpreterException("Invalid opcode " + std::to_string(static_cast<int>(op)) +
                               " in bytecode function " + fn_name);
}

[[noreturn]] BRASS_NOINLINE void throw_deopt(const DeoptResult& state) {
    throw DeoptException(state);
}

BRASS_NOINLINE void record_thread_deopt_frame(const GuardInfo& g, const FastFrame& frame,
                                              DeoptResult& last_deopt) {
    last_deopt.deoptimized = true;
    last_deopt.exit_stub = g.exit_stub;
    last_deopt.resume_id = g.resume_id;
    last_deopt.state_map.clear();
    last_deopt.state_map.reserve(g.state_regs.size());
    runtime::DeoptFrame df;
    df.resume_id = g.resume_id;
    df.exit_symbol = g.exit_stub;
    df.reason = runtime::DeoptReason::Generic;
    for (BcReg sreg : g.state_regs) {
        RuntimeValue rv = fast_reg_value(frame, sreg);
        last_deopt.state_map.push_back(rv);
        df.push_value(frame.registers[sreg], runtime::DeoptValue::from_runtime_value(rv).kind);
    }
    runtime::set_thread_deopt_frame(&df);
}

} // namespace

BRASS_NOINLINE void FastInterpreter::throw_instruction_limit() const {
    throw InterpreterException("Maximum instruction execution count exceeded (" + std::to_string(max_instructions_) + ")");
}

RuntimeValue FastInterpreter::execute_frame(FastFrame& frame) {
    const BytecodeFunction& fn = *frame.bfn;
    const BytecodeWord* const code_base = fn.code.data();
    if (code_base == nullptr || fn.code.empty()) {
        return RuntimeValue::from_void();
    }
    if (!frame.info) frame.info = &fn_info(fn, frame.mir_fn);
    if (!frame.mir_fn) frame.mir_fn = frame.info->mir_fn;

    const BytecodeWord* pc = code_base + frame.pc;
    uint64_t* const registers = frame.registers;
    BytecodeWord inst = *pc;

    // Loop bookkeeping happens at backward branches only: the instruction
    // budget is charged by the loop's length, and the function's backedge
    // counter (or the OSR coordinator, when the program's loops can OSR) is
    // told.
    const uint64_t insn_limit = max_instructions_ > 0 ? max_instructions_ : ~uint64_t{0};
    const runtime::OsrCoordinator& osr = dispatch_table().osr();
    const bool osr_on = frame.mir_fn != nullptr && osr.is_enabled() && osr.runs_program();
    runtime::TieringFeedback* const feedback = &frame.info->tiering(dispatch_table_);
    RuntimeValue osr_res_;
    // The module's interrupt poll (Module::interrupt_poll): at each backward
    // branch, this frame's address (what read_sp gives the program) against
    // the word at [TLS block + offset]. Both are found once per frame, so a
    // backedge pays one load and one compare, and a module with no poll
    // compares against a word that never fires.
    const uint64_t* poll_word = &kNoInterruptWord;
    if (const Module* poll_mod = frame.mir_fn ? frame.mir_fn->parent() : nullptr;
        poll_mod && poll_mod->pinned_tls_register() && poll_mod->interrupt_poll()) {
        if (tls_block_ == 0) tls_block_ = reinterpret_cast<uint64_t>(runtime::host_pinned_tls_block());
        if (tls_block_ != 0) {
            poll_word = reinterpret_cast<const uint64_t*>(tls_block_ + poll_mod->interrupt_poll().tls_offset);
        }
    }
    const uint64_t poll_sp = reinterpret_cast<uint64_t>(&osr_res_);

#define RA registers[decode_a(inst)]
#define RB registers[decode_b(inst)]
#define RC registers[decode_c(inst)]

#define BACKEDGE(off)                                                                         \
    do {                                                                                      \
        total_instructions_executed_ += static_cast<uint64_t>(-static_cast<int64_t>(off)) + 1; \
        if (BRASS_UNLIKELY(total_instructions_executed_ > insn_limit)) throw_instruction_limit(); \
        if (BRASS_UNLIKELY(poll_sp < std::atomic_ref<uint64_t>(*const_cast<uint64_t*>(poll_word)).load(std::memory_order_relaxed))) { \
            run_interrupt_handler(frame, static_cast<uint32_t>(pc - code_base));              \
        }                                                                                     \
        if (BRASS_UNLIKELY(osr_on)) {                                                         \
            const uint32_t target_pc_ = static_cast<uint32_t>((pc - code_base) + (off));      \
            if (handle_osr_backedge(frame, target_pc_, osr_res_)) return osr_res_;            \
            if (BRASS_UNLIKELY(frame.osr_resume_pc != FastFrame::kNoResumePc)) {              \
                pc = code_base + frame.osr_resume_pc;                                         \
                frame.osr_resume_pc = FastFrame::kNoResumePc;                                 \
                DISPATCH();                                                                   \
            }                                                                                 \
        } else {                                                                              \
            feedback->count_backedge_fast();                                                  \
        }                                                                                     \
    } while (0)

#if defined(__GNUC__) || defined(__clang__)
#define BRASS_DIRECT_THREADED 1
    // Shared by every thread, and filled exactly once under a lock: filled
    // unguarded, a second thread's first call re-wrote every entry to
    // do_invalid_op while the first thread was already dispatching through
    // it ("Invalid opcode 7" on two threads entering at once). It is filled
    // in place rather than built in a local array and copied, because a
    // local array of 256 pointers is 2 KB in every interpreter frame — every
    // JS call at tier 0 — and GCC keeps it there for the frame's lifetime,
    // which cost Linux 40% of its recursion depth (tiers_06_ackermann).
    static void* dispatch_table[256];
    static std::mutex table_mutex;
    static std::atomic<bool> table_inited{false};
    if (BRASS_UNLIKELY(!table_inited.load(std::memory_order_acquire))) {
        std::lock_guard<std::mutex> table_lock(table_mutex);
        if (!table_inited.load(std::memory_order_relaxed)) {
        for (size_t i = 0; i < 256; ++i) dispatch_table[i] = &&do_invalid_op;
#define TENTRY(op) dispatch_table[static_cast<size_t>(BytecodeOp::op)] = &&do_##op
        TENTRY(nop); TENTRY(unreachable); TENTRY(iconst32); TENTRY(load_const);
        TENTRY(patchable_const32); TENTRY(patchable_const64);
        TENTRY(mov); TENTRY(mov_imm); TENTRY(sext64); TENTRY(zext64);
        TENTRY(trunc32); TENTRY(trunc8); TENTRY(trunc16); TENTRY(sext8); TENTRY(sext16);
        TENTRY(fptosi32); TENTRY(fptosi64);
        TENTRY(fptosi32_f32); TENTRY(fptosi64_f32); TENTRY(sitofp_f64);
        TENTRY(sitofp_f32); TENTRY(sitofp_f64_i64); TENTRY(sitofp_f32_i64);
        TENTRY(fptrunc_f32); TENTRY(fpext_f64);
        TENTRY(fptrunc_f16); TENTRY(fpext_f32_f16);
        TENTRY(fptrunc_bf16); TENTRY(fpext_f32_bf16);
        TENTRY(bitcast_i64_f64); TENTRY(bitcast_f64_i64);
        TENTRY(add_i32); TENTRY(add_i64); TENTRY(sub_i32); TENTRY(sub_i64);
        TENTRY(mul_i32); TENTRY(mul_i64); TENTRY(sdiv_i32); TENTRY(sdiv_i64);
        TENTRY(udiv_i32); TENTRY(udiv_i64); TENTRY(smod_i32); TENTRY(smod_i64);
        TENTRY(umod_i32); TENTRY(umod_i64); TENTRY(neg_i32); TENTRY(neg_i64);
        TENTRY(add_f32); TENTRY(add_f64); TENTRY(sub_f32); TENTRY(sub_f64);
        TENTRY(mul_f32); TENTRY(mul_f64); TENTRY(fdiv_f32); TENTRY(fdiv_f64);
        TENTRY(neg_f32); TENTRY(neg_f64); TENTRY(fma_f32); TENTRY(fma_f64);
        TENTRY(sqrt_f32); TENTRY(sqrt_f64); TENTRY(fabs_f32); TENTRY(fabs_f64);
        TENTRY(floor_f32); TENTRY(floor_f64); TENTRY(ceil_f32); TENTRY(ceil_f64);
        TENTRY(round_f32); TENTRY(round_f64); TENTRY(fmin_f32); TENTRY(fmin_f64);
        TENTRY(fmax_f32); TENTRY(fmax_f64);
        TENTRY(sadd_overflow_i32); TENTRY(sadd_overflow_i64);
        TENTRY(ssub_overflow_i32); TENTRY(ssub_overflow_i64);
        TENTRY(smul_overflow_i32); TENTRY(smul_overflow_i64);
        TENTRY(uadd_overflow_i32); TENTRY(uadd_overflow_i64);
        TENTRY(usub_overflow_i32); TENTRY(usub_overflow_i64);
        TENTRY(umul_overflow_i32); TENTRY(umul_overflow_i64);
        TENTRY(and_i32); TENTRY(and_i64); TENTRY(or_i32); TENTRY(or_i64);
        TENTRY(xor_i32); TENTRY(xor_i64); TENTRY(shl_i32); TENTRY(shl_i64);
        TENTRY(lshr_i32); TENTRY(lshr_i64); TENTRY(ashr_i32); TENTRY(ashr_i64);
        TENTRY(not_i32); TENTRY(not_i64); TENTRY(clz_i32); TENTRY(clz_i64);
        TENTRY(ctz_i32); TENTRY(ctz_i64); TENTRY(popcnt_i32); TENTRY(popcnt_i64);
        TENTRY(eq_i32); TENTRY(eq_i64); TENTRY(eq_f32); TENTRY(eq_f64);
        TENTRY(ne_i32); TENTRY(ne_i64); TENTRY(ne_f32); TENTRY(ne_f64);
        TENTRY(slt_i32); TENTRY(slt_i64); TENTRY(ult_i32); TENTRY(ult_i64);
        TENTRY(lt_f32); TENTRY(lt_f64); TENTRY(sle_i32); TENTRY(sle_i64);
        TENTRY(ule_i32); TENTRY(ule_i64); TENTRY(le_f32); TENTRY(le_f64);
        TENTRY(sgt_i32); TENTRY(sgt_i64); TENTRY(ugt_i32); TENTRY(ugt_i64);
        TENTRY(gt_f32); TENTRY(gt_f64); TENTRY(sge_i32); TENTRY(sge_i64);
        TENTRY(uge_i32); TENTRY(uge_i64); TENTRY(ge_f32); TENTRY(ge_f64);
        TENTRY(select); TENTRY(load8); TENTRY(load16); TENTRY(load32); TENTRY(load64);
        TENTRY(store8); TENTRY(store16); TENTRY(store32); TENTRY(store64); TENTRY(alloca_);
        TENTRY(jump); TENTRY(jump_if); TENTRY(jump_if_not);
        TENTRY(ret); TENTRY(ret_void); TENTRY(switch_);
        TENTRY(call); TENTRY(call_indirect); TENTRY(patchable_call); TENTRY(func_addr);
        TENTRY(safepoint); TENTRY(write_barrier); TENTRY(guard); TENTRY(resume_point);
        TENTRY(pinned_tls_read); TENTRY(pinned_tls_write); TENTRY(read_sp);
        TENTRY(throw_); TENTRY(invoke); TENTRY(landing_pad); TENTRY(resume);
        TENTRY(coro_create); TENTRY(coro_suspend); TENTRY(coro_resume); TENTRY(coro_destroy);
        TENTRY(vadd); TENTRY(vsub); TENTRY(vmul); TENTRY(vdiv); TENTRY(vfma); TENTRY(vneg);
        TENTRY(vmin); TENTRY(vmax); TENTRY(vsqrt); TENTRY(vand); TENTRY(vor); TENTRY(vxor);
        TENTRY(vnot); TENTRY(vload); TENTRY(vstore); TENTRY(vbroadcast);
        TENTRY(vextract_lane); TENTRY(vinsert_lane); TENTRY(vshuffle); TENTRY(vzero);
        TENTRY(vmov); TENTRY(index_addr);
        TENTRY(br_eq_i32); TENTRY(br_ne_i32); TENTRY(br_slt_i32); TENTRY(br_sle_i32);
        TENTRY(br_ult_i32); TENTRY(br_ule_i32); TENTRY(br_eq_i64); TENTRY(br_ne_i64);
        TENTRY(br_slt_i64); TENTRY(br_sle_i64); TENTRY(br_ult_i64); TENTRY(br_ule_i64);
        TENTRY(br_eq_f32); TENTRY(br_ne_f32); TENTRY(br_lt_f32); TENTRY(br_le_f32);
        TENTRY(br_not_lt_f32); TENTRY(br_not_le_f32);
        TENTRY(br_eq_f64); TENTRY(br_ne_f64); TENTRY(br_lt_f64); TENTRY(br_le_f64);
        TENTRY(br_not_lt_f64); TENTRY(br_not_le_f64);
        TENTRY(add_imm_i32); TENTRY(add_imm_i64);
        TENTRY(load8_indexed); TENTRY(load16_indexed); TENTRY(load32_indexed); TENTRY(load64_indexed);
        TENTRY(store8_indexed); TENTRY(store16_indexed); TENTRY(store32_indexed); TENTRY(store64_indexed);
        TENTRY(atomic_op);
#undef TENTRY
        table_inited.store(true, std::memory_order_release);
        }
    }

#define OP_CASE(name) do_##name:
#define DISPATCH() do { inst = *pc; goto *dispatch_table[inst & 0xFF]; } while (0)
    DISPATCH();
#else
#define BRASS_DIRECT_THREADED 0
#define OP_CASE(name) case BytecodeOp::name:
#define DISPATCH() do { inst = *pc; goto loop_start; } while (0)

    inst = *pc;
loop_start:
    switch (decode_op(inst))
#endif
    {
#define NEXT() do { ++pc; DISPATCH(); } while (0)
#define JUMP_BY(off) do { const int32_t o_ = (off); if (o_ <= 0) BACKEDGE(o_); pc += o_; DISPATCH(); } while (0)
#define UN(name, expr) OP_CASE(name) { const uint64_t x = RB; RA = (expr); NEXT(); }
#define BIN(name, T, expr) OP_CASE(name) { const T a = static_cast<T>(RB); const T b = static_cast<T>(RC); RA = (expr); NEXT(); }
#define BIN_F32(name, expr) OP_CASE(name) { const float a = get_f32(RB); const float b = get_f32(RC); RA = put_f32(expr); NEXT(); }
#define BIN_F64(name, expr) OP_CASE(name) { const double a = get_f64(RB); const double b = get_f64(RC); RA = put_f64(expr); NEXT(); }
#define CMP(name, T, op) OP_CASE(name) { RA = (static_cast<T>(RB) op static_cast<T>(RC)) ? 1 : 0; NEXT(); }
#define CMP_F32(name, op) OP_CASE(name) { RA = (get_f32(RB) op get_f32(RC)) ? 1 : 0; NEXT(); }
#define CMP_F64(name, op) OP_CASE(name) { RA = (get_f64(RB) op get_f64(RC)) ? 1 : 0; NEXT(); }
#define BRANCH(name, T, op) OP_CASE(name) { if (static_cast<T>(RA) op static_cast<T>(RB)) JUMP_BY(decode_imm24(inst)); NEXT(); }
#define BRANCH_F32(name, op) OP_CASE(name) { if (get_f32(RA) op get_f32(RB)) JUMP_BY(decode_imm24(inst)); NEXT(); }
#define BRANCH_NOT_F32(name, op) OP_CASE(name) { if (!(get_f32(RA) op get_f32(RB))) JUMP_BY(decode_imm24(inst)); NEXT(); }
#define BRANCH_F64(name, op) OP_CASE(name) { if (get_f64(RA) op get_f64(RB)) JUMP_BY(decode_imm24(inst)); NEXT(); }
#define BRANCH_NOT_F64(name, op) OP_CASE(name) { if (!(get_f64(RA) op get_f64(RB))) JUMP_BY(decode_imm24(inst)); NEXT(); }
#define LOAD(name, T) OP_CASE(name) { RA = load_unaligned<T>(static_cast<uintptr_t>(RB + static_cast<int64_t>(decode_imm24(inst)))); NEXT(); }
#define STORE(name, T) OP_CASE(name) { store_unaligned<T>(static_cast<uintptr_t>(RB + static_cast<int64_t>(decode_imm24(inst))), RA); NEXT(); }
#define LOAD_INDEXED(name, T) OP_CASE(name) { RA = load_unaligned<T>(static_cast<uintptr_t>(RB + RC * decode_d(inst))); NEXT(); }
#define STORE_INDEXED(name, T) OP_CASE(name) { store_unaligned<T>(static_cast<uintptr_t>(RB + RC * decode_d(inst)), RA); NEXT(); }

        OP_CASE(nop) { NEXT(); }
        OP_CASE(unreachable) { throw_interp_msg("Execution reached unreachable instruction"); }

        OP_CASE(iconst32) { RA = decode_uimm32(inst); NEXT(); }
        OP_CASE(load_const) { RA = fn.constants[decode_uimm32(inst)]; NEXT(); }
        OP_CASE(patchable_const32) {
            const PatchConstSite& site = fn.patch_consts[decode_uimm32(inst)];
            RA = static_cast<uint32_t>(get_patched_const(site.symbol, site.default_value));
            NEXT();
        }
        OP_CASE(patchable_const64) {
            const PatchConstSite& site = fn.patch_consts[decode_uimm32(inst)];
            RA = static_cast<uint64_t>(get_patched_const(site.symbol, site.default_value));
            NEXT();
        }

        OP_CASE(mov) { RA = RB; NEXT(); }
        OP_CASE(vmov) {
            RA = RB;
            if (frame.vector_regs) {
                std::memcpy(frame.vector_regs + static_cast<size_t>(decode_a(inst)) * kFastVecBytes,
                            frame.vector_regs + static_cast<size_t>(decode_b(inst)) * kFastVecBytes, kFastVecBytes);
            }
            NEXT();
        }
        OP_CASE(mov_imm) { RA = static_cast<uint64_t>(static_cast<int64_t>(decode_imm32(inst))); NEXT(); }

        UN(sext64, static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(x))))
        UN(zext64, static_cast<uint32_t>(x))
        UN(trunc32, static_cast<uint32_t>(x))
        UN(trunc8, static_cast<uint8_t>(x))
        UN(trunc16, static_cast<uint16_t>(x))
        UN(sext8, static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(x))))
        UN(sext16, static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(x))))
        UN(fptosi32, static_cast<uint32_t>(static_cast<int32_t>(get_f64(x))))
        UN(fptosi64, static_cast<uint64_t>(fptosi_i64_value(get_f64(x))))
        UN(fptosi32_f32, static_cast<uint32_t>(static_cast<int32_t>(get_f32(x))))
        UN(fptosi64_f32, static_cast<uint64_t>(static_cast<int64_t>(get_f32(x))))
        UN(sitofp_f64, put_f64(static_cast<double>(static_cast<int32_t>(x))))
        UN(sitofp_f32, put_f32(static_cast<float>(static_cast<int32_t>(x))))
        UN(sitofp_f64_i64, put_f64(static_cast<double>(static_cast<int64_t>(x))))
        UN(sitofp_f32_i64, put_f32(static_cast<float>(static_cast<int64_t>(x))))
        UN(fptrunc_f32, put_f32(static_cast<float>(get_f64(x))))
        UN(fpext_f64, put_f64(static_cast<double>(get_f32(x))))
        UN(fptrunc_f16, static_cast<uint64_t>(f32_to_f16_bits(get_f32(x))))
        UN(fpext_f32_f16, put_f32(f16_bits_to_f32(static_cast<uint16_t>(x))))
        UN(fptrunc_bf16, static_cast<uint64_t>(f32_to_bf16_bits(get_f32(x))))
        UN(fpext_f32_bf16, put_f32(bf16_bits_to_f32(static_cast<uint16_t>(x))))
        UN(bitcast_i64_f64, x)
        UN(bitcast_f64_i64, x)

        BIN(add_i32, uint32_t, static_cast<uint32_t>(a + b))
        BIN(add_i64, uint64_t, a + b)
        BIN(sub_i32, uint32_t, static_cast<uint32_t>(a - b))
        BIN(sub_i64, uint64_t, a - b)
        BIN(mul_i32, uint32_t, static_cast<uint32_t>(a * b))
        BIN(mul_i64, uint64_t, a * b)
        OP_CASE(add_imm_i32) { RA = static_cast<uint32_t>(static_cast<uint32_t>(RB) + static_cast<uint32_t>(decode_imm24(inst))); NEXT(); }
        OP_CASE(add_imm_i64) { RA = RB + static_cast<uint64_t>(static_cast<int64_t>(decode_imm24(inst))); NEXT(); }
        OP_CASE(index_addr) { RA = RB + RC * decode_d(inst); NEXT(); }

        OP_CASE(sdiv_i32) {
            const int32_t b = static_cast<int32_t>(RC);
            if (BRASS_UNLIKELY(b == 0)) throw_interp_msg("Division by zero");
            const int32_t a = static_cast<int32_t>(RB);
            RA = (BRASS_UNLIKELY(a == std::numeric_limits<int32_t>::min() && b == -1)) ? static_cast<uint32_t>(a) : static_cast<uint32_t>(a / b);
            NEXT();
        }
        OP_CASE(sdiv_i64) {
            const int64_t b = static_cast<int64_t>(RC);
            if (BRASS_UNLIKELY(b == 0)) throw_interp_msg("Division by zero");
            const int64_t a = static_cast<int64_t>(RB);
            RA = (BRASS_UNLIKELY(a == std::numeric_limits<int64_t>::min() && b == -1)) ? static_cast<uint64_t>(a) : static_cast<uint64_t>(a / b);
            NEXT();
        }
        OP_CASE(udiv_i32) {
            const uint32_t b = static_cast<uint32_t>(RC);
            if (BRASS_UNLIKELY(b == 0)) throw_interp_msg("Division by zero");
            RA = static_cast<uint32_t>(RB) / b;
            NEXT();
        }
        OP_CASE(udiv_i64) {
            const uint64_t b = RC;
            if (BRASS_UNLIKELY(b == 0)) throw_interp_msg("Division by zero");
            RA = RB / b;
            NEXT();
        }
        OP_CASE(smod_i32) {
            const int32_t b = static_cast<int32_t>(RC);
            if (BRASS_UNLIKELY(b == 0)) throw_interp_msg("Modulo by zero");
            const int32_t a = static_cast<int32_t>(RB);
            RA = (BRASS_UNLIKELY(a == std::numeric_limits<int32_t>::min() && b == -1)) ? 0 : static_cast<uint32_t>(a % b);
            NEXT();
        }
        OP_CASE(smod_i64) {
            const int64_t b = static_cast<int64_t>(RC);
            if (BRASS_UNLIKELY(b == 0)) throw_interp_msg("Modulo by zero");
            const int64_t a = static_cast<int64_t>(RB);
            RA = (BRASS_UNLIKELY(a == std::numeric_limits<int64_t>::min() && b == -1)) ? 0 : static_cast<uint64_t>(a % b);
            NEXT();
        }
        OP_CASE(umod_i32) {
            const uint32_t b = static_cast<uint32_t>(RC);
            if (BRASS_UNLIKELY(b == 0)) throw_interp_msg("Modulo by zero");
            RA = static_cast<uint32_t>(RB) % b;
            NEXT();
        }
        OP_CASE(umod_i64) {
            const uint64_t b = RC;
            if (BRASS_UNLIKELY(b == 0)) throw_interp_msg("Modulo by zero");
            RA = RB % b;
            NEXT();
        }

        UN(neg_i32, static_cast<uint32_t>(0u - static_cast<uint32_t>(x)))
        UN(neg_i64, 0ull - x)

        // fparith pins the NaN operand every tier returns (float_arith.hpp).
        BIN_F32(add_f32, fparith::add(a, b))
        BIN_F64(add_f64, fparith::add(a, b))
        BIN_F32(sub_f32, fparith::sub(a, b))
        BIN_F64(sub_f64, fparith::sub(a, b))
        BIN_F32(mul_f32, fparith::mul(a, b))
        BIN_F64(mul_f64, fparith::mul(a, b))
        BIN_F32(fdiv_f32, fparith::div(a, b))
        BIN_F64(fdiv_f64, fparith::div(a, b))
        UN(neg_f32, put_f32(-get_f32(x)))
        UN(neg_f64, put_f64(-get_f64(x)))
        // dst already holds the addend.
        OP_CASE(fma_f32) { RA = put_f32(std::fma(get_f32(RB), get_f32(RC), get_f32(RA))); NEXT(); }
        OP_CASE(fma_f64) { RA = put_f64(std::fma(get_f64(RB), get_f64(RC), get_f64(RA))); NEXT(); }
        UN(sqrt_f32, put_f32(std::sqrt(get_f32(x))))
        UN(sqrt_f64, put_f64(std::sqrt(get_f64(x))))
        UN(fabs_f32, put_f32(std::fabs(get_f32(x))))
        UN(fabs_f64, put_f64(std::fabs(get_f64(x))))
        UN(floor_f32, put_f32(std::floor(get_f32(x))))
        UN(floor_f64, put_f64(std::floor(get_f64(x))))
        UN(ceil_f32, put_f32(std::ceil(get_f32(x))))
        UN(ceil_f64, put_f64(std::ceil(get_f64(x))))
        UN(round_f32, put_f32(std::round(get_f32(x))))
        UN(round_f64, put_f64(std::round(get_f64(x))))
        BIN_F32(fmin_f32, std::fmin(a, b))
        BIN_F64(fmin_f64, std::fmin(a, b))
        BIN_F32(fmax_f32, std::fmax(a, b))
        BIN_F64(fmax_f64, std::fmax(a, b))

        BIN(sadd_overflow_i32, int32_t, (static_cast<int64_t>(a) + b < INT32_MIN || static_cast<int64_t>(a) + b > INT32_MAX) ? 1 : 0)
        BIN(ssub_overflow_i32, int32_t, (static_cast<int64_t>(a) - b < INT32_MIN || static_cast<int64_t>(a) - b > INT32_MAX) ? 1 : 0)
        BIN(smul_overflow_i32, int32_t, (static_cast<int64_t>(a) * b < INT32_MIN || static_cast<int64_t>(a) * b > INT32_MAX) ? 1 : 0)
        BIN(sadd_overflow_i64, int64_t, ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) ? 1 : 0)
        BIN(ssub_overflow_i64, int64_t, ((b < 0 && a > INT64_MAX + b) || (b > 0 && a < INT64_MIN + b)) ? 1 : 0)
        OP_CASE(smul_overflow_i64) {
            int64_t res = 0;
            RA = mul_overflows(static_cast<int64_t>(RB), static_cast<int64_t>(RC), res) ? 1 : 0;
            NEXT();
        }
        BIN(uadd_overflow_i32, uint32_t, static_cast<uint32_t>(a + b) < a ? 1 : 0)
        BIN(uadd_overflow_i64, uint64_t, a + b < a ? 1 : 0)
        BIN(usub_overflow_i32, uint32_t, a < b ? 1 : 0)
        BIN(usub_overflow_i64, uint64_t, a < b ? 1 : 0)
        BIN(umul_overflow_i32, uint64_t, (static_cast<uint32_t>(a) * static_cast<uint64_t>(static_cast<uint32_t>(b))) > UINT32_MAX ? 1 : 0)
        OP_CASE(umul_overflow_i64) {
            uint64_t res = 0;
            RA = mul_overflows(RB, RC, res) ? 1 : 0;
            NEXT();
        }

        BIN(and_i32, uint64_t, static_cast<uint32_t>(a & b))
        BIN(and_i64, uint64_t, a & b)
        BIN(or_i32, uint64_t, static_cast<uint32_t>(a | b))
        BIN(or_i64, uint64_t, a | b)
        BIN(xor_i32, uint64_t, static_cast<uint32_t>(a ^ b))
        BIN(xor_i64, uint64_t, a ^ b)
        BIN(shl_i32, uint32_t, static_cast<uint32_t>(a << (b & 31)))
        BIN(shl_i64, uint64_t, a << (b & 63))
        BIN(lshr_i32, uint32_t, a >> (b & 31))
        BIN(lshr_i64, uint64_t, a >> (b & 63))
        BIN(ashr_i32, uint32_t, static_cast<uint32_t>(static_cast<int32_t>(a) >> (b & 31)))
        BIN(ashr_i64, uint64_t, static_cast<uint64_t>(static_cast<int64_t>(a) >> (b & 63)))
        UN(not_i32, static_cast<uint32_t>(~static_cast<uint32_t>(x)))
        UN(not_i64, ~x)
        UN(clz_i32, static_cast<uint64_t>(std::countl_zero(static_cast<uint32_t>(x))))
        UN(clz_i64, static_cast<uint64_t>(std::countl_zero(x)))
        UN(ctz_i32, static_cast<uint64_t>(std::countr_zero(static_cast<uint32_t>(x))))
        UN(ctz_i64, static_cast<uint64_t>(std::countr_zero(x)))
        UN(popcnt_i32, static_cast<uint64_t>(std::popcount(static_cast<uint32_t>(x))))
        UN(popcnt_i64, static_cast<uint64_t>(std::popcount(x)))

        CMP(eq_i32, uint32_t, ==) CMP(eq_i64, uint64_t, ==) CMP_F32(eq_f32, ==) CMP_F64(eq_f64, ==)
        CMP(ne_i32, uint32_t, !=) CMP(ne_i64, uint64_t, !=) CMP_F32(ne_f32, !=) CMP_F64(ne_f64, !=)
        CMP(slt_i32, int32_t, <) CMP(slt_i64, int64_t, <) CMP(ult_i32, uint32_t, <) CMP(ult_i64, uint64_t, <)
        CMP_F32(lt_f32, <) CMP_F64(lt_f64, <)
        CMP(sle_i32, int32_t, <=) CMP(sle_i64, int64_t, <=) CMP(ule_i32, uint32_t, <=) CMP(ule_i64, uint64_t, <=)
        CMP_F32(le_f32, <=) CMP_F64(le_f64, <=)
        CMP(sgt_i32, int32_t, >) CMP(sgt_i64, int64_t, >) CMP(ugt_i32, uint32_t, >) CMP(ugt_i64, uint64_t, >)
        CMP_F32(gt_f32, >) CMP_F64(gt_f64, >)
        CMP(sge_i32, int32_t, >=) CMP(sge_i64, int64_t, >=) CMP(uge_i32, uint32_t, >=) CMP(uge_i64, uint64_t, >=)
        CMP_F32(ge_f32, >=) CMP_F64(ge_f64, >=)

        // dst already holds the false value; d = 1 moves vector state too.
        OP_CASE(select) {
            if (RB != 0) {
                RA = RC;
                if (decode_d(inst) != 0 && frame.vector_regs) {
                    std::memcpy(frame.vector_regs + static_cast<size_t>(decode_a(inst)) * kFastVecBytes,
                                frame.vector_regs + static_cast<size_t>(decode_c(inst)) * kFastVecBytes, kFastVecBytes);
                }
            }
            NEXT();
        }

        LOAD(load8, uint8_t)
        LOAD(load16, uint16_t)
        LOAD(load32, uint32_t)
        LOAD(load64, uint64_t)
        STORE(store8, uint8_t)
        STORE(store16, uint16_t)
        STORE(store32, uint32_t)
        // A word store may make an old object name a young one: the heap's
        // barrier remembers it, whether or not the MIR carries a
        // write_barrier for it.
        OP_CASE(store64) {
            const uint64_t v_ = RA;
            const uintptr_t at_ = static_cast<uintptr_t>(RB + static_cast<int64_t>(decode_imm24(inst)));
            store_unaligned<uint64_t>(at_, v_);
            heap_->write_barrier_interior(at_, v_);
            NEXT();
        }
        LOAD_INDEXED(load8_indexed, uint8_t)
        LOAD_INDEXED(load16_indexed, uint16_t)
        LOAD_INDEXED(load32_indexed, uint32_t)
        LOAD_INDEXED(load64_indexed, uint64_t)
        STORE_INDEXED(store8_indexed, uint8_t)
        STORE_INDEXED(store16_indexed, uint16_t)
        STORE_INDEXED(store32_indexed, uint32_t)
        OP_CASE(store64_indexed) {
            const uint64_t v_ = RA;
            const uintptr_t at_ = static_cast<uintptr_t>(RB + RC * decode_d(inst));
            store_unaligned<uint64_t>(at_, v_);
            heap_->write_barrier_interior(at_, v_);
            NEXT();
        }

        OP_CASE(alloca_) {
            // The size is the next code word; the alignment is d.
            const size_t size = static_cast<size_t>(pc[1]);
            void* buf = alloca_arena_->allocate(size, decode_d(inst));
            if (decode_b(inst) != 0) {
                tagged_allocas_.push_back({static_cast<uint64_t*>(buf), static_cast<uint32_t>(size / 8)});
            }
            RA = reinterpret_cast<uintptr_t>(buf);
            pc += 2;
            DISPATCH();
        }

        OP_CASE(jump) { JUMP_BY(decode_imm32(inst)); }
        OP_CASE(jump_if) { if (RA != 0) JUMP_BY(decode_imm32(inst)); NEXT(); }
        OP_CASE(jump_if_not) { if (RA == 0) JUMP_BY(decode_imm32(inst)); NEXT(); }

        BRANCH(br_eq_i32, uint32_t, ==) BRANCH(br_ne_i32, uint32_t, !=)
        BRANCH(br_slt_i32, int32_t, <) BRANCH(br_sle_i32, int32_t, <=)
        BRANCH(br_ult_i32, uint32_t, <) BRANCH(br_ule_i32, uint32_t, <=)
        BRANCH(br_eq_i64, uint64_t, ==) BRANCH(br_ne_i64, uint64_t, !=)
        BRANCH(br_slt_i64, int64_t, <) BRANCH(br_sle_i64, int64_t, <=)
        BRANCH(br_ult_i64, uint64_t, <) BRANCH(br_ule_i64, uint64_t, <=)
        BRANCH_F32(br_eq_f32, ==) BRANCH_F32(br_ne_f32, !=)
        BRANCH_F32(br_lt_f32, <) BRANCH_F32(br_le_f32, <=)
        BRANCH_NOT_F32(br_not_lt_f32, <) BRANCH_NOT_F32(br_not_le_f32, <=)
        BRANCH_F64(br_eq_f64, ==) BRANCH_F64(br_ne_f64, !=)
        BRANCH_F64(br_lt_f64, <) BRANCH_F64(br_le_f64, <=)
        BRANCH_NOT_F64(br_not_lt_f64, <) BRANCH_NOT_F64(br_not_le_f64, <=)

        OP_CASE(ret) {
            const uint32_t r = decode_a(inst);
            return marshal_return_value(fn, registers[r], frame.vector_regs, r);
        }
        OP_CASE(ret_void) { return RuntimeValue::from_void(); }

        OP_CASE(switch_) {
            const SwitchTable& table = fn.switch_tables[decode_uimm32(inst)];
            const int64_t val = table.is_i32 ? static_cast<int64_t>(static_cast<int32_t>(RA)) : static_cast<int64_t>(RA);
            int32_t target_pc = table.default_offset;
            // Cases are sorted by value; the first of equal values wins.
            auto it = std::lower_bound(table.cases.begin(), table.cases.end(), val,
                                       [](const std::pair<int64_t, int32_t>& c, int64_t v) { return c.first < v; });
            if (it != table.cases.end() && it->first == val) target_pc = it->second;
            JUMP_BY(target_pc - static_cast<int32_t>(pc - code_base));
        }

        // Every call records where the frame is (FastFrame::pc): what a
        // stack walk run by the callee reports for this frame.
        OP_CASE(call)
        OP_CASE(patchable_call) {
            frame.pc = static_cast<uint32_t>(pc - code_base);
            execute_call(frame, decode_uimm32(inst));
            NEXT();
        }
        OP_CASE(call_indirect) {
            frame.pc = static_cast<uint32_t>(pc - code_base);
            execute_call_indirect(frame, decode_uimm32(inst));
            NEXT();
        }

        OP_CASE(func_addr) {
            const uint32_t sym_idx = decode_uimm32(inst);
            FastFnInfo& finfo = *frame.info;
            if (BRASS_LIKELY(finfo.func_addr_epoch == resolve_epoch_ && sym_idx < finfo.func_addrs.size() &&
                             finfo.func_addrs[sym_idx] != 0 &&
                             finfo.func_addr_gen == runtime::registry_generation())) {
                RA = finfo.func_addrs[sym_idx];
                NEXT();
            }
            const std::string& sym = fn.string_pool[sym_idx];
            const Function* target_fn = module_ ? module_->get_function(sym) : nullptr;
            uintptr_t fn_ptr = reinterpret_cast<uintptr_t>(target_fn);
            if (target_fn) {
                fn_ptr = function_address(*target_fn);
            } else if (const BytecodeFunction* bfn = bytecode_module_ ? bytecode_module_->get_function(sym) : nullptr) {
                fn_ptr = reinterpret_cast<uintptr_t>(bfn);
                register_function_pointer(fn_ptr, bfn);
            } else if (void* ext_sym = find_external_symbol(sym)) {
                fn_ptr = reinterpret_cast<uintptr_t>(ext_sym);
            }
            // Resolving may have moved the epoch (a newly registered
            // pointer): the cache is keyed on the epoch after it.
            const uint64_t gen_now = runtime::registry_generation();
            if (finfo.func_addr_epoch != resolve_epoch_ || finfo.func_addr_gen != gen_now) {
                finfo.func_addrs.assign(fn.string_pool.size(), 0);
                finfo.func_addr_epoch = resolve_epoch_;
                finfo.func_addr_gen = gen_now;
            } else if (finfo.func_addrs.size() < fn.string_pool.size()) {
                finfo.func_addrs.resize(fn.string_pool.size(), 0);
            }
            finfo.func_addrs[sym_idx] = fn_ptr;
            RA = fn_ptr;
            NEXT();
        }

        OP_CASE(safepoint) {
            frame.pc = static_cast<uint32_t>(pc - code_base);
            handle_safepoint(frame);
            NEXT();
        }
        OP_CASE(write_barrier) { handle_write_barrier(frame, decode_b(inst), decode_c(inst)); NEXT(); }
        OP_CASE(atomic_op) { handle_atomic_op(frame, inst); NEXT(); }

        OP_CASE(guard) {
            if (BRASS_LIKELY(RA != 0) &&
                (BRASS_LIKELY(!runtime::deopt_stress_active()) ||
                 !stress_fails_guard(fn.guards[decode_uimm32(inst)], module_, static_cast<bool>(deopt_handler_)))) {
                NEXT();
            }
            frame.pc = static_cast<uint32_t>(pc - code_base);
            const GuardInfo& g = fn.guards[decode_uimm32(inst)];
            record_thread_deopt_frame(g, frame, last_deopt_);
            if (deopt_handler_) {
                return deopt_handler_(*this, last_deopt_);
            }
            if (module_ && !g.exit_stub.empty()) {
                if (const Function* stub_fn = module_->get_function(g.exit_stub)) {
                    if (stub_fn->is_resume_twin()) {
                        const TwinExitArgs twin(g.resume_id, last_deopt_.state_map);
                        return run(*stub_fn, twin.args);
                    }
                    return run(*stub_fn, last_deopt_.state_map);
                }
            }
            if (g.resume_index >= 0) {
                const ResumePointEntry& rp = fn.resume_points[static_cast<size_t>(g.resume_index)];
                for (size_t i = 0; i < last_deopt_.state_map.size() && i < rp.param_regs.size(); ++i) {
                    fast_set_reg(frame, rp.param_regs[i], last_deopt_.state_map[i]);
                }
                JUMP_BY(static_cast<int32_t>(rp.target_pc) - static_cast<int32_t>(pc - code_base));
            }
            throw_deopt(last_deopt_);
        }

        OP_CASE(resume_point) { NEXT(); }

        OP_CASE(pinned_tls_write) { tls_block_ = RB; NEXT(); }
        OP_CASE(pinned_tls_read) {
            // Unwritten: the host's block for this thread, the one its
            // module entry would otherwise have loaded.
            if (tls_block_ == 0) {
                tls_block_ = reinterpret_cast<uint64_t>(runtime::host_pinned_tls_block());
            }
            RA = tls_block_;
            NEXT();
        }
        OP_CASE(read_sp) {
            RA = reinterpret_cast<uint64_t>(&osr_res_);
            NEXT();
        }

        OP_CASE(throw_) {
            frame.pc = static_cast<uint32_t>(pc - code_base);
            handle_throw(frame, decode_a(inst), pc, code_base);
            // A throw caught in this frame can loop without a backward
            // branch, so it is charged too.
            if (BRASS_UNLIKELY(++total_instructions_executed_ > insn_limit)) throw_instruction_limit();
            DISPATCH();
        }
        OP_CASE(invoke) {
            frame.pc = static_cast<uint32_t>(pc - code_base);
            handle_invoke(frame, decode_uimm32(inst), pc, code_base);
            DISPATCH();
        }
        OP_CASE(landing_pad) { RA = current_exception_.raw_bits(); NEXT(); }
        OP_CASE(resume) { handle_resume(frame, decode_a(inst)); NEXT(); }

        OP_CASE(coro_create) {
            frame.pc = static_cast<uint32_t>(pc - code_base);
            const CallSiteInfo& cs = fn.call_sites[decode_uimm32(inst)];
            RA = [this, &frame, &cs]() BRASS_NOINLINE -> uintptr_t {
                std::vector<RuntimeValue> args;
                args.reserve(cs.arg_regs.size());
                for (BcReg ar : cs.arg_regs) args.push_back(fast_reg_value(frame, ar));
                return coro_create(cs.callee, args);
            }();
            NEXT();
        }
        OP_CASE(coro_suspend) {
            // The resume id is the next code word.
            frame.pc = static_cast<uint32_t>(pc - code_base);
            coro_suspend(frame, decode_a(inst), decode_b(inst), static_cast<uint32_t>(pc[1]));
            pc += 2;
            DISPATCH();
        }
        OP_CASE(coro_resume) {
            frame.pc = static_cast<uint32_t>(pc - code_base);
            const uint32_t input_reg = decode_c(inst);
            const uint64_t input_val = input_reg != kNoReg ? registers[input_reg] : 0;
            // The resume-mode register is the next code word.
            const uint32_t mode_reg = static_cast<uint32_t>(pc[1]);
            const uint32_t mode = mode_reg != kNoReg ? static_cast<uint32_t>(registers[mode_reg]) : 0u;
            RA = coro_resume(static_cast<uintptr_t>(RB), input_val, mode);
            pc += 2;
            DISPATCH();
        }
        OP_CASE(coro_destroy) {
            frame.pc = static_cast<uint32_t>(pc - code_base);
            coro_destroy(static_cast<uintptr_t>(RB));
            NEXT();
        }

        OP_CASE(vadd) OP_CASE(vsub) OP_CASE(vmul) OP_CASE(vdiv) OP_CASE(vfma) OP_CASE(vneg)
        OP_CASE(vmin) OP_CASE(vmax) OP_CASE(vsqrt) OP_CASE(vand) OP_CASE(vor) OP_CASE(vxor)
        OP_CASE(vnot) OP_CASE(vload) OP_CASE(vstore) OP_CASE(vbroadcast)
        OP_CASE(vextract_lane) OP_CASE(vinsert_lane) OP_CASE(vzero) {
            execute_vector_op(frame, inst, pc);
            NEXT();
        }
        OP_CASE(vshuffle) {
            execute_vector_op(frame, inst, pc);
            pc += 2;
            DISPATCH();
        }

#if BRASS_DIRECT_THREADED
    do_invalid_op:
#else
        default:
#endif
            throw_invalid_opcode(decode_op(inst), fn.name);
    }
    // Unreachable: every handler dispatches onward, returns, or throws.

#undef NEXT
#undef JUMP_BY
#undef UN
#undef BIN
#undef BIN_F32
#undef BIN_F64
#undef CMP
#undef CMP_F32
#undef CMP_F64
#undef BRANCH
#undef BRANCH_F32
#undef BRANCH_NOT_F32
#undef BRANCH_F64
#undef BRANCH_NOT_F64
#undef LOAD
#undef STORE
#undef LOAD_INDEXED
#undef STORE_INDEXED
#undef OP_CASE
#undef DISPATCH
#undef BACKEDGE
#undef RA
#undef RB
#undef RC
}

} // namespace brass

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
