// FastInterpreter construction, the per-thread current interpreter, the
// bytecode compile cache, and GC integration (allocation and root scanning).
// The dispatch loop lives in fast_interpreter.cpp.

#include "fast_interpreter_impl.hpp"
#include <brass/gc/fiber.hpp>
#include <brass/runtime/code_installer.hpp>
#include <brass/runtime/multi_tier_pipeline.hpp>
#include <atomic>

namespace brass {

namespace {
std::atomic<size_t> g_default_max_call_depth{10000};
} // namespace

void FastInterpreter::set_default_max_call_depth(size_t max_depth) noexcept {
    g_default_max_call_depth.store(max_depth, std::memory_order_relaxed);
}

size_t FastInterpreter::default_max_call_depth() noexcept {
    return g_default_max_call_depth.load(std::memory_order_relaxed);
}

FastInterpreter::FastInterpreter(gc::Heap* heap) : alloca_arena_(std::make_unique<FastAllocaArena>()) {
    use_heap(heap ? heap : gc::Heap::current());
    register_builtin_host_functions();
}

FastInterpreter::FastInterpreter(const gc::HeapConfig& config)
    : own_heap_(std::make_unique<gc::Heap>(config)), alloca_arena_(std::make_unique<FastAllocaArena>()) {
    attach_heap(own_heap_.get());
    register_builtin_host_functions();
}

FastInterpreter::~FastInterpreter() {
    // The host adapter shares this heap; it goes first.
    host_adapter_.reset();
    detach_heap();
}

namespace {
void visit_fast_interpreter_roots(gc::Tracer& tracer, void* context) {
    auto* interp = static_cast<FastInterpreter*>(context);
    std::vector<uintptr_t*> roots;
    std::vector<uintptr_t*> tagged;
    interp->collect_typed_roots(roots, tagged);
    // A gcref register keeps whatever its frame computed last, a derived
    // gcref included: it is kept as an offset into its object.
    for (uintptr_t* slot : roots) tracer.visit_derived(reinterpret_cast<uint64_t*>(slot));
    // A tagged register or `alloca.tagged` word is a reference exactly when
    // its tag says so.
    for (uintptr_t* slot : tagged) tracer.visit(reinterpret_cast<uint64_t*>(slot));
    // A register without a type may hold a reference (a value a host or
    // native callee returned untyped): kept when it names an object.
    roots.clear();
    interp->collect_untyped_registers(roots);
    for (uintptr_t* slot : roots) tracer.visit_conservative(reinterpret_cast<uint64_t*>(slot));
}
} // namespace

void FastInterpreter::attach_heap(gc::Heap* heap) {
    heap_ = heap;
    root_source_ = heap_->add_root_source(&visit_fast_interpreter_roots, this);
}

void FastInterpreter::detach_heap() noexcept {
    if (heap_) heap_->remove_root_source(root_source_);
    heap_ = nullptr;
    root_source_ = 0;
}

void FastInterpreter::park_heap() noexcept {
    if (own_heap_) return;
    // Values it still reports as roots would go stale while no collection
    // sees them.
    last_deopt_ = DeoptResult{};
    current_exception_ = RuntimeValue{};
    tagged_allocas_.clear();
    host_adapter_.reset();
    detach_heap();
}

bool FastInterpreter::is_parkable() const noexcept {
    return !own_heap_ && current_frame_ == nullptr && call_depth_ == 0 && active_coros_.empty();
}

void FastInterpreter::use_heap(gc::Heap* heap) {
    if (heap && heap == heap_) return;
    if (!heap && own_heap_ && heap_ == own_heap_.get()) return;
    detach_heap();
    if (heap) {
        own_heap_.reset();
        attach_heap(heap);
    } else {
        if (!own_heap_) own_heap_ = std::make_unique<gc::Heap>();
        attach_heap(own_heap_.get());
    }
    if (host_adapter_) host_adapter_->use_heap(heap_);
}

static thread_local FastInterpreter* s_current_fast_interp = nullptr;

FastInterpreter* FastInterpreter::current() noexcept {
    return s_current_fast_interp;
}

void FastInterpreter::set_current(FastInterpreter* interp) noexcept {
    s_current_fast_interp = interp;
}

static thread_local FastFrame* s_thread_frame_top = nullptr;

FastFrame*& FastInterpreter::thread_frame_top() noexcept {
    return s_thread_frame_top;
}

// Both are per STACK (gc::StackLocal): an interpreter's frames sit on one
// stack, so a fiber starts with no current interpreter and an empty frame
// chain, and a native-to-Tier-0 call on it takes an interpreter of its own
// (call_tier0_from_native) instead of one whose frames are suspended on
// another stack.
namespace {
[[maybe_unused]] const int k_current_interp_local = gc::register_stack_local(gc::StackLocal{
    [](void** slot) { *slot = s_current_fast_interp; },
    [](void** slot, bool fresh) {
        s_current_fast_interp = fresh ? nullptr : static_cast<FastInterpreter*>(*slot);
        *slot = nullptr;
    },
    nullptr});
[[maybe_unused]] const int k_frame_top_local = gc::register_stack_local(gc::StackLocal{
    [](void** slot) { *slot = s_thread_frame_top; },
    [](void** slot, bool fresh) {
        s_thread_frame_top = fresh ? nullptr : static_cast<FastFrame*>(*slot);
        *slot = nullptr;
    },
    nullptr});
} // namespace

void FastInterpreter::for_each_frame_on_thread(const std::function<bool(const InterpretedFrameInfo&)>& visit) {
    for (const FastFrame* f = s_thread_frame_top; f; f = f->thread_prev) {
        InterpretedFrameInfo info;
        info.frame_address = f;
        info.function = f->mir_fn;
        if (f->bfn) info.loc = f->bfn->get_line_info(f->pc);
        if (!visit(info)) return;
    }
}

DebugLoc FastInterpreter::SuspendedPosition::loc() const {
    return code ? code->get_line_info(pc) : DebugLoc{};
}

size_t FastInterpreter::read_suspended_frames(const FastFrame* top, const void** frame_addresses,
                                              const Function** functions, SuspendedPosition* positions,
                                              size_t cap) noexcept {
    size_t n = 0;
    for (const FastFrame* f = top; f && n < cap; f = f->thread_prev) {
        frame_addresses[n] = f;
        functions[n] = f->mir_fn;
        positions[n] = {f->bfn, f->pc};
        ++n;
    }
    return n;
}

void FastInterpreter::clear_compile_cache() noexcept {
    try {
        retire_caches();
        release_retired();
    } catch (...) {
        // Out of memory while retiring: nothing was freed, so running
        // frames stay valid; the caches are simply kept.
    }
}

const BytecodeFunction* FastInterpreter::get_or_compile(const Function& fn) {
    auto it = compiled_functions_.find(&fn);
    if (it != compiled_functions_.end()) {
        return it->second.get();
    }
    // Built ahead by the program's warmer, or, as a lazy function's body is
    // otherwise, here by its first call (BytecodeCompiler::compile).
    runtime::BytecodeWarmer& warmer = dispatch_table().pipeline().bytecode_warmer();
    std::shared_ptr<const BytecodeFunction> bfn;
    if (warmer.active()) bfn = warmer.take(fn);
    if (!bfn) bfn = compiler_.compile(fn);
    if (warmer.recording()) warmer.record(fn);
    const BytecodeFunction* ptr = bfn.get();
    compiled_functions_[&fn] = std::move(bfn);
    return ptr;
}

uintptr_t FastInterpreter::allocate_gc(size_t size, uint64_t pointer_mask, uint32_t type_tag) {
    return heap_->allocate_masked(size, pointer_mask, type_tag);
}

void FastInterpreter::collect_all_roots(std::vector<uintptr_t*>& roots) {
    collect_typed_roots(roots, roots);
}

namespace {
// Calls `fn` with each register of `f` that may hold a value read again: at
// a call or safepoint, those live there; anywhere else, every one.
//
// At a safepoint the other registers are dead, and they are cleared: a
// collection updates only the registers it visits, so a dead one would keep
// the address of an object it then moved or freed. A frame is also scanned
// stopped where no live set is recorded (at its loop header while OSR code
// runs the loop, at a backedge's interrupt poll, in a coroutine or deopt
// op), and there every register is visited: cleared, a dead one is nothing
// to trace. Dead is exact here (the register allocator's live sets are
// liveness, not intervals), so a cleared register is written before it is
// read again.
template <typename Fn>
void for_each_frame_register(FastFrame& f, Fn&& fn) {
    if (f.bfn) {
        if (const BytecodeFunction::GcSafepoint* sp = f.bfn->gc_safepoint_at(f.pc)) {
            // Sorted, the scratch registers (the highest) last.
            const BcReg* regs = f.bfn->gc_live_regs.data() + sp->first;
            uint32_t k = 0;
            for (uint32_t i = 0; i < f.num_registers; ++i) {
                while (k < sp->count && regs[k] < i) ++k;
                if (k < sp->count && regs[k] == i) fn(i);
                else f.registers[i] = 0;
            }
            return;
        }
    }
    for (uint32_t i = 0; i < f.num_registers; ++i) fn(i);
}
} // namespace

void FastInterpreter::collect_typed_roots(std::vector<uintptr_t*>& gcrefs, std::vector<uintptr_t*>& tagged) {
    auto add_slot = [&](uint64_t* slot, const Type& t) {
        if (t.is_gcref()) gcrefs.push_back(reinterpret_cast<uintptr_t*>(slot));
        else if (t.is_tagged()) tagged.push_back(reinterpret_cast<uintptr_t*>(slot));
    };
    for (FastFrame* f = current_frame_; f != nullptr; f = f->caller) {
        if (!f->bfn || (f->info && !f->info->has_gc_regs)) continue;
        const auto& rtypes = f->bfn->register_types;
        for_each_frame_register(*f, [&](uint32_t i) {
            if (i < rtypes.size() && f->registers[i] != 0) add_slot(&f->registers[i], rtypes[i]);
        });
    }
    for (auto& [handle, coro] : active_coros_) {
        if (!coro || coro->is_done || !coro->bfn) continue;
        const auto& rtypes = coro->bfn->register_types;
        const size_t lim = std::min(coro->registers.size(), rtypes.size());
        for (size_t i = 0; i < lim; ++i) {
            if (coro->registers[i] != 0) add_slot(&coro->registers[i], rtypes[i]);
        }
    }
    for (const auto& [words, count] : tagged_allocas_) {
        for (uint32_t i = 0; i < count; ++i) {
            if (words[i] != 0) tagged.push_back(reinterpret_cast<uintptr_t*>(&words[i]));
        }
    }

    auto add_value = [&](RuntimeValue& val) {
        if (val.is_null()) return;
        if (val.is_gcref()) gcrefs.push_back(reinterpret_cast<uintptr_t*>(&val.raw_bits_ref()));
        else if (val.is_tagged()) tagged.push_back(reinterpret_cast<uintptr_t*>(&val.raw_bits_ref()));
    };
    add_value(current_exception_);
    for (auto& val : last_deopt_.state_map) add_value(val);
}

void FastInterpreter::collect_untyped_registers(std::vector<uintptr_t*>& slots) {
    for_each_register([&slots](uint64_t* slot, RegisterRootKind kind) {
        if (kind == RegisterRootKind::None) slots.push_back(reinterpret_cast<uintptr_t*>(slot));
    });
}

template <typename Fn>
void FastInterpreter::for_each_register(Fn&& fn) {
    auto kind_of = [](const BytecodeFunction* bfn, size_t i) {
        if (!bfn || i >= bfn->register_types.size()) return RegisterRootKind::None;
        const Type t = bfn->register_types[i];
        if (t.is_gcref()) return RegisterRootKind::GcRef;
        if (t.is_tagged()) return RegisterRootKind::Tagged;
        return RegisterRootKind::None;
    };
    // The active frames on the call stack, then the suspended coroutines.
    for (FastFrame* f = current_frame_; f != nullptr; f = f->caller) {
        for_each_frame_register(*f, [&](uint32_t i) {
            if (f->registers[i] != 0) fn(&f->registers[i], kind_of(f->bfn, i));
        });
    }
    for (auto& [handle, coro] : active_coros_) {
        if (!coro || coro->is_done) continue;
        for (size_t i = 0; i < coro->registers.size(); ++i) {
            if (coro->registers[i] == 0) continue;
            fn(&coro->registers[i], kind_of(coro->bfn, i));
        }
    }
}

} // namespace brass
