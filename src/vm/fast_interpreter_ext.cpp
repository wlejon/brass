#include <atomic>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include "fast_interpreter_impl.hpp"
#include <brass/runtime/parallel_runtime.hpp>
#include <brass/runtime/coroutine.hpp>
#include <brass/runtime/osr_coordinator.hpp>
#include <brass/runtime/code_installer.hpp>
#include <brass/runtime/fast_trig.hpp>
#include <brass/runtime/native_function.hpp>
#include <cmath>

namespace brass {

namespace {
thread_local void* s_fast_interp_red_target = nullptr;
thread_local runtime::ReductionKind s_fast_interp_red_kind = runtime::ReductionKind::None;
} // namespace

void FastInterpreter::register_builtin_host_functions() {
    register_external_function("brass_parallel_alloc_context", [](FastInterpreter&, const std::vector<RuntimeValue>& args) -> RuntimeValue {
        uint64_t bytes = args.empty() ? 64ULL : args[0].as_u64();
        void* ptr = runtime::parallel_alloc_context(bytes);
        return RuntimeValue::from_ptr(reinterpret_cast<uintptr_t>(ptr));
    });

    register_external_function("brass_parallel_free_context", [](FastInterpreter&, const std::vector<RuntimeValue>& args) -> RuntimeValue {
        if (!args.empty()) {
            runtime::parallel_free_context(reinterpret_cast<void*>(args[0].as_ptr()));
        }
        return RuntimeValue::from_void();
    });

    register_external_function("brass_parallel_reduce_i64", [](FastInterpreter&, const std::vector<RuntimeValue>& args) -> RuntimeValue {
        if (!args.empty()) {
            int64_t val = args[0].as_i64();
            if (s_fast_interp_red_target) {
                int64_t* ptr = reinterpret_cast<int64_t*>(s_fast_interp_red_target);
                *ptr = runtime::combine_reduction_i64(s_fast_interp_red_kind, *ptr, val);
            } else {
                runtime::parallel_reduce_i64(val);
            }
        }
        return RuntimeValue::from_void();
    });

    register_external_function("brass_parallel_reduce_f64", [](FastInterpreter&, const std::vector<RuntimeValue>& args) -> RuntimeValue {
        if (!args.empty()) {
            double val = args[0].as_f64();
            if (s_fast_interp_red_target) {
                double* ptr = reinterpret_cast<double*>(s_fast_interp_red_target);
                *ptr = runtime::combine_reduction_f64(s_fast_interp_red_kind, *ptr, val);
            } else {
                runtime::parallel_reduce_f64(val);
            }
        }
        return RuntimeValue::from_void();
    });

    register_external_function("brass_parallel_for", [](FastInterpreter& interp, const std::vector<RuntimeValue>& args) -> RuntimeValue {
        if (args.size() < 6) return RuntimeValue::from_void();
        uint64_t trip_count = args[0].as_u64();
        uint64_t grain_size = args[1].as_u64();
        uintptr_t kernel_ptr = args[2].as_ptr();
        uintptr_t ctx_ptr = args[3].as_ptr();
        auto red_kind = static_cast<runtime::ReductionKind>(args[4].as_u64());
        void* red_target = reinterpret_cast<void*>(args[5].as_ptr());

        const Function* target_fn = interp.find_function_by_pointer(kernel_ptr);
        if (target_fn) {
            void* prev_target = s_fast_interp_red_target;
            runtime::ReductionKind prev_kind = s_fast_interp_red_kind;
            s_fast_interp_red_target = red_target;
            s_fast_interp_red_kind = red_kind;

            std::vector<RuntimeValue> kargs = {
                RuntimeValue::from_u64(0),
                RuntimeValue::from_u64(trip_count),
                RuntimeValue::from_ptr(ctx_ptr)
            };
            interp.run(*target_fn, kargs);

            s_fast_interp_red_target = prev_target;
            s_fast_interp_red_kind = prev_kind;
        } else {
            auto kernel_fn = reinterpret_cast<runtime::ParallelKernelFn>(kernel_ptr);
            runtime::parallel_for_entry(trip_count, grain_size, kernel_fn, reinterpret_cast<void*>(ctx_ptr), red_kind, red_target);
        }
        return RuntimeValue::from_void();
    });

    register_external_function("brass_gc_alloc", [](FastInterpreter& interp, const std::vector<RuntimeValue>& args) -> RuntimeValue {
        if (args.empty()) {
            throw InterpreterException("brass_gc_alloc requires at least 1 argument (size)");
        }
        size_t size = static_cast<size_t>(args[0].is_i32() ? args[0].as_u32() : args[0].as_u64());
        uint64_t pointer_mask = (args.size() > 1) ? args[1].as_u64() : 0ULL;
        uint32_t type_tag = (args.size() > 2) ? args[2].as_u32() : 0U;
        uintptr_t addr = interp.allocate_gc(size, pointer_mask, type_tag);
        return RuntimeValue::from_gcref(addr);
    });

    register_external_function("brass_gc_collect", [](FastInterpreter& interp, const std::vector<RuntimeValue>&) -> RuntimeValue {
        interp.heap().collect(gc::CollectionKind::Full);
        return RuntimeValue::from_void();
    });

    // A coroutine frame's awaiter link (coroutine.hpp), as generated code
    // calls it.
    register_external_function("brass_coro_set_awaiter", [](FastInterpreter&, const std::vector<RuntimeValue>& args) -> RuntimeValue {
        if (args.size() != 2) throw InterpreterException("brass_coro_set_awaiter takes (frame, awaiter)");
        brass_coro_set_awaiter(static_cast<uintptr_t>(args[0].raw_bits()), static_cast<uintptr_t>(args[1].raw_bits()));
        return RuntimeValue::from_void();
    });
    register_external_function("brass_coro_awaiter", [](FastInterpreter&, const std::vector<RuntimeValue>& args) -> RuntimeValue {
        if (args.size() != 1) throw InterpreterException("brass_coro_awaiter takes (frame)");
        return RuntimeValue::from_gcref(brass_coro_awaiter(static_cast<uintptr_t>(args[0].raw_bits())));
    });

    register_external_function("sqrt", [](FastInterpreter&, const std::vector<RuntimeValue>& args) -> RuntimeValue {
        if (args.empty()) return RuntimeValue::from_f64(0.0);
        return RuntimeValue::from_f64(std::sqrt(args[0].as_f64()));
    });

    register_external_function("fabs", [](FastInterpreter&, const std::vector<RuntimeValue>& args) -> RuntimeValue {
        if (args.empty()) return RuntimeValue::from_f64(0.0);
        return RuntimeValue::from_f64(std::fabs(args[0].as_f64()));
    });

    register_external_function("floor", [](FastInterpreter&, const std::vector<RuntimeValue>& args) -> RuntimeValue {
        if (args.empty()) return RuntimeValue::from_f64(0.0);
        return RuntimeValue::from_f64(std::floor(args[0].as_f64()));
    });

    register_external_function("ceil", [](FastInterpreter&, const std::vector<RuntimeValue>& args) -> RuntimeValue {
        if (args.empty()) return RuntimeValue::from_f64(0.0);
        return RuntimeValue::from_f64(std::ceil(args[0].as_f64()));
    });

    // The trig runtime, the functions native code links (fast_trig.hpp).
    register_external_function("brass_sin_f64", FastHostFn(runtime::host_function<FastInterpreter>(&brass_sin_f64)));
    register_external_function("brass_cos_f64", FastHostFn(runtime::host_function<FastInterpreter>(&brass_cos_f64)));
    register_external_function("brass_sincos_f64",
                               FastHostFn(runtime::host_function<FastInterpreter>(&brass_sincos_f64)));
}

void FastInterpreter::handle_write_barrier(FastFrame& frame, uint32_t obj_reg, uint32_t val_reg) {
    // A host's own barrier when it registered one under the name compiled
    // code calls (gc_contract.md 3), else the heap's.
    if (BRASS_UNLIKELY(barrier_epoch_ != resolve_epoch_)) {
        barrier_epoch_ = resolve_epoch_;
        barrier_fn_ = reinterpret_cast<void (*)(uint64_t, uint64_t)>(find_external_symbol("brass_gc_write_barrier"));
        auto it = external_functions_.find("brass_gc_write_barrier");
        barrier_host_ = it != external_functions_.end() ? &it->second : nullptr;
    }
    const uint64_t obj = frame.registers[obj_reg];
    const uint64_t val = frame.registers[val_reg];
    if (barrier_fn_) {
        barrier_fn_(obj, val);
    } else if (barrier_host_) {
        (*barrier_host_)(*this, {RuntimeValue::from_bits(Type::i64(), obj), RuntimeValue::from_bits(Type::i64(), val)});
    } else {
        heap_->write_barrier_interior(static_cast<uintptr_t>(obj & gc::kAddressMask), val);
    }
}

void FastInterpreter::handle_safepoint(FastFrame& /*frame*/) {
    heap_->safepoint_at(0, 0);
}

void FastInterpreter::handle_atomic_op(FastFrame& frame, BytecodeWord inst) {
    const uint32_t a = decode_a(inst);
    const uint32_t b = decode_b(inst);
    const uint32_t c = decode_c(inst);
    const uint32_t d = decode_d(inst);
    const uint32_t sub = d & 0xFu;
    if (sub == 9u) {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#elif defined(__aarch64__)
        asm volatile("isb" ::: "memory");
#endif
        return;
    }
    const bool is64 = (d & 16u) != 0;
    const uintptr_t addr = static_cast<uintptr_t>(frame.registers[b]);
    auto run = [&](auto* ptr) {
        using U = std::remove_pointer_t<decltype(ptr)>;
        std::atomic_ref<U> ref(*ptr);
        const U v = static_cast<U>(frame.registers[c]);
        U old = 0;
        switch (sub) {
            case 0: old = ref.load(std::memory_order_seq_cst); break;
            case 1: ref.store(v, std::memory_order_seq_cst); return;
            case 2: old = ref.fetch_add(v, std::memory_order_seq_cst); break;
            case 3: old = ref.fetch_sub(v, std::memory_order_seq_cst); break;
            case 4: old = ref.fetch_and(v, std::memory_order_seq_cst); break;
            case 5: old = ref.fetch_or(v, std::memory_order_seq_cst); break;
            case 6: old = ref.fetch_xor(v, std::memory_order_seq_cst); break;
            case 7: old = ref.exchange(v, std::memory_order_seq_cst); break;
            case 8: {
                U exp = static_cast<U>(frame.registers[a]);
                ref.compare_exchange_strong(exp, v, std::memory_order_seq_cst);
                old = exp;
                break;
            }
            default: return;
        }
        frame.registers[a] = static_cast<uint64_t>(old);
    };
    if (is64) run(reinterpret_cast<uint64_t*>(addr));
    else run(reinterpret_cast<uint32_t*>(addr));
}

// Vector instructions run through the reference interpreter's value
// operations, typed by the registers' types, so every vector type (f32x4
// through i64x4) has the oracle's lane semantics.
void FastInterpreter::execute_vector_op(FastFrame& frame, BytecodeWord inst, const BytecodeWord* pc) {
    const BytecodeOp op = decode_op(inst);
    const uint32_t a = decode_a(inst);
    const uint32_t b = decode_b(inst);
    const uint32_t c = decode_c(inst);
    const auto& types = frame.bfn->register_types;
    auto type_of = [&](uint32_t r) {
        if (r >= types.size()) {
            throw InterpreterException("vector operand register " + std::to_string(r) + " out of range in " + frame.bfn->name);
        }
        return types[r];
    };
    auto val = [&](uint32_t r) { return fast_reg_value(frame, r); };

    RuntimeValue out;
    switch (op) {
        case BytecodeOp::vzero: out = val_vzero(type_of(a)); break;
        case BytecodeOp::vbroadcast: out = val_vbroadcast(type_of(a), val(b)); break;
        case BytecodeOp::vload:
            out = read_memory(*heap_, static_cast<uintptr_t>(frame.registers[b]), decode_imm24(inst), type_of(a));
            break;
        case BytecodeOp::vstore:
            write_memory(*heap_, static_cast<uintptr_t>(frame.registers[b]), decode_imm24(inst), type_of(a), val(a));
            return;
        case BytecodeOp::vadd: out = val_vadd(val(b), val(c)); break;
        case BytecodeOp::vsub: out = val_vsub(val(b), val(c)); break;
        case BytecodeOp::vmul: out = val_vmul(val(b), val(c)); break;
        case BytecodeOp::vdiv: out = val_vdiv(val(b), val(c)); break;
        case BytecodeOp::vmin: out = val_vmin(val(b), val(c)); break;
        case BytecodeOp::vmax: out = val_vmax(val(b), val(c)); break;
        case BytecodeOp::vand: out = val_vand(val(b), val(c)); break;
        case BytecodeOp::vor: out = val_vor(val(b), val(c)); break;
        case BytecodeOp::vxor: out = val_vxor(val(b), val(c)); break;
        // The destination already holds the addend.
        case BytecodeOp::vfma: out = val_vfma(val(b), val(c), val(a)); break;
        case BytecodeOp::vneg: out = val_vneg(val(b)); break;
        case BytecodeOp::vsqrt: out = val_vsqrt(val(b)); break;
        case BytecodeOp::vnot: out = val_vnot(val(b)); break;
        case BytecodeOp::vextract_lane: out = val_vextract_lane(val(b), decode_d(inst)); break;
        case BytecodeOp::vinsert_lane: out = val_vinsert_lane(val(b), val(c), decode_d(inst)); break;
        // The shuffle mask is the next code word.
        case BytecodeOp::vshuffle: out = val_vshuffle(val(b), val(c), static_cast<uint32_t>(pc[1])); break;
        default:
            throw InterpreterException("not a vector opcode: " + std::string(bytecode_op_name(op)));
    }
    fast_set_reg(frame, a, out);
}

bool FastInterpreter::handle_osr_backedge(FastFrame& frame, uint32_t target_pc, RuntimeValue& out_res) {
    runtime::TieringFeedback& fb = frame.info->tiering(dispatch_table_);
    auto& coordinator = dispatch_table().osr();
    const BytecodeFunction* bfn = frame.bfn;
    // Past the threshold, one backedge in 64 asks for the loop's OSR code
    // (compiled in the background) and enters it once it is ready. Two others
    // only show it what the loop's values are: a sum may be whole at every
    // 64th round, and at no odd one.
    fb.count_backedge_fast();
    const uint64_t n = fb.backedge_count();
    const bool asks = n >= coordinator.threshold() && (n & 63) == 0;
    const bool shows = n >= 64 && ((n & 63) == 21 || (n & 63) == 42);
    if (!frame.mir_fn || !bfn || !(asks || shows)) return false;
    const uint32_t target_id = bfn->block_at_pc(target_pc);
    if (target_id == BytecodeFunction::kNoBlock) return false;
    // The header by id, in the body as it is now (built again if it was
    // released). The coordinator keys its entries on the header and plans
    // from the body: a function whose loop gets this far keeps its body.
    BasicBlock* target = nullptr;
    {
        Module::BodyRead read(*frame.mir_fn);
        target = frame.mir_fn->get_block_by_id(target_id);
        if (!target) return false;
        frame.mir_fn->pin_body();
    }
    if (shows) {
        coordinator.watch(*frame.mir_fn, *target, frame);
        return false;
    }
    // The frame is at its loop's header while the OSR code finishes it.
    frame.pc = target_pc;
    return coordinator.try_osr_migration(*this, *frame.mir_fn, target, frame, out_res);
}

} // namespace brass
