#include "heap_collection.hpp"

#include <brass/gc/fiber.hpp>
#include <brass/gc/native_frames.hpp>
#include <brass/gc/runtime_gc.hpp>
#include <brass/gc/stack_map.hpp>
#include <brass/gc/stack_walker.hpp>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(__SANITIZE_ADDRESS__)
#define BRASS_ASAN_FIBER 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define BRASS_ASAN_FIBER 1
#endif
#endif
#if defined(BRASS_ASAN_FIBER)
#include <sanitizer/common_interface_defs.h>
#endif

#if defined(_MSC_VER)
#define BRASS_FIBER_NOINLINE __declspec(noinline)
#else
#define BRASS_FIBER_NOINLINE __attribute__((noinline))
#endif

// Windows on ARM64 switches with the system's fibers (no switch of brass's
// own there yet); everywhere else brass switches stacks itself.
#if defined(_WIN32) && !defined(_M_X64)
#define BRASS_FIBER_SYSTEM 1
#endif

#if !defined(BRASS_FIBER_SYSTEM)
extern "C" {
// fiber_switch.cpp, or gc_msvc_x64.asm on Windows. Saves the callee-saved
// registers on the running stack (and, on Windows, the TIB's stack bounds),
// stores its stack pointer through `save_sp`, and resumes the stack whose
// pointer is `load_sp` where its own switch left it.
void brass_fiber_swap(void** save_sp, void* load_sp);
// The first code a new stack runs: calls brass_fiber_main with the fiber,
// and marks the end of the stack for every unwinder.
void brass_fiber_start();
void brass_fiber_main(void* impl);
}
#endif

namespace brass::gc {

namespace {

[[noreturn]] void fiber_fatal(const char* what) {
    std::fprintf(stderr, "brass: fatal: %s\n", what);
    std::fflush(stderr);
    std::abort();
}

// One stack of a thread: a fiber's, or the thread's own. While another of
// the thread's stacks runs, this one is "switched out": it keeps the chains
// its frames made and where it switched away, and sits in the thread's list
// that collections walk.
struct StackRecord {
    StackChains chains;
    void* locals[kMaxStackLocals] = {};  // what each stack local saved here (StackLocal)
    bool entered = false;            // has run at least once (a fiber's first resume is fresh)
    StackRecord* resumer = nullptr;  // the stack this one returns to when it suspends
    StackRecord* prev = nullptr;     // the thread's switched-out list
    StackRecord* next = nullptr;
    bool switched_out = false;
    bool active = false;             // running, or waiting on a fiber it resumed
    Fiber* fiber = nullptr;          // null: the thread's own stack
#if defined(BRASS_FIBER_SYSTEM)
    void* handle = nullptr;          // the system fiber
    CONTEXT context;                 // captured where it switched away
    uintptr_t low = 0;               // its extent then (the TIB names only the running stack)
    uintptr_t high = 0;
#else
    void* saved_sp = nullptr;        // what brass_fiber_swap left on it
    uintptr_t top = 0;               // the stack's base (highest address); 0 for the thread's own
#if defined(BRASS_ASAN_FIBER)
    const void* asan_stack_bottom = nullptr;
    size_t asan_stack_size = 0;
#endif
#if defined(_WIN32)
    CONTEXT context;                 // made from the saved frame when a collection walks it
#endif
#endif
};

thread_local StackRecord t_own_stack;
thread_local StackRecord* t_running = nullptr;       // null: the thread's own stack
thread_local StackRecord* t_switched_out = nullptr;  // head of the list
#if defined(BRASS_ASAN_FIBER) && !defined(BRASS_FIBER_SYSTEM)
thread_local StackRecord* t_asan_prev = nullptr;
#endif

StackRecord* running_record() noexcept { return t_running ? t_running : &t_own_stack; }

// The base (highest address) of the thread's own stack, asked of the system
// the first time it is wanted while that stack runs (on Windows the TIB names
// the running stack's, which brass's x64 switch swaps), and kept: a thread's
// first switch, to a fiber, asks before it leaves. 0 if never asked.
thread_local uintptr_t t_own_stack_base = 0;

uintptr_t own_stack_base() noexcept {
    if (t_own_stack_base != 0 || t_running != nullptr) return t_own_stack_base;
#if defined(_WIN32)
    ULONG_PTR lo = 0, hi = 0;
    GetCurrentThreadStackLimits(&lo, &hi);
    t_own_stack_base = static_cast<uintptr_t>(hi);
#elif defined(__APPLE__)
    t_own_stack_base = reinterpret_cast<uintptr_t>(pthread_get_stackaddr_np(pthread_self()));
#else
    pthread_attr_t attr;
    if (pthread_getattr_np(pthread_self(), &attr) == 0) {
        void* addr = nullptr;
        size_t size = 0;
        if (pthread_attr_getstack(&attr, &addr, &size) == 0) {
            t_own_stack_base = reinterpret_cast<uintptr_t>(addr) + size;
        }
        pthread_attr_destroy(&attr);
    }
#endif
    return t_own_stack_base;
}

// The registered stack locals: written once per index before its count is
// published, read by every switch after.
StackLocal g_stack_locals[kMaxStackLocals];
std::atomic<int> g_stack_local_count{0};
std::mutex& stack_local_mutex() {
    static std::mutex m;
    return m;
}

void release_locals(StackRecord& r) noexcept {
    const int n = g_stack_local_count.load(std::memory_order_acquire);
    for (int i = 0; i < n; ++i) {
        if (r.locals[i] != nullptr && g_stack_locals[i].release) g_stack_locals[i].release(r.locals[i]);
        r.locals[i] = nullptr;
    }
}

void exchange_locals(StackRecord* from, StackRecord* to, bool from_stays) {
    const int n = g_stack_local_count.load(std::memory_order_acquire);
    if (n == 0) {
        to->entered = true;
        return;
    }
    for (int i = 0; i < n; ++i) {
        if (g_stack_locals[i].save) g_stack_locals[i].save(&from->locals[i]);
    }
    // The thread's own stack was running before any switch: never fresh.
    const bool fresh = !to->entered && to->fiber != nullptr;
    for (int i = 0; i < n; ++i) {
        if (g_stack_locals[i].restore) g_stack_locals[i].restore(&to->locals[i], fresh);
    }
    to->entered = true;
    if (!from_stays) release_locals(*from);
}

void link_switched_out(StackRecord* r) noexcept {
    r->prev = nullptr;
    r->next = t_switched_out;
    if (t_switched_out) t_switched_out->prev = r;
    t_switched_out = r;
    r->switched_out = true;
}

void unlink_switched_out(StackRecord* r) noexcept {
    if (!r->switched_out) return;
    if (r->prev) r->prev->next = r->next;
    else t_switched_out = r->next;
    if (r->next) r->next->prev = r->prev;
    r->prev = r->next = nullptr;
    r->switched_out = false;
}

// Where a switched-out stack's walk starts, as stack_walker.hpp takes it.
SwitchedStack position_of(StackRecord& r) noexcept {
    SwitchedStack s;
    s.entries = r.chains.entry_scopes;
#if defined(_WIN32) && defined(_M_X64)
    // gc_msvc_x64.asm's frame (see its layout): the context at the return
    // into brass_fiber_swap's caller, with the registers the caller kept,
    // which is what the unwind data needs to go on from there.
    const auto* base = static_cast<const unsigned char*>(r.saved_sp);
    const auto* w = static_cast<const uintptr_t*>(r.saved_sp);
    CONTEXT& c = r.context;
    std::memset(&c, 0, sizeof c);
    c.ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER | CONTEXT_FLOATING_POINT;
    std::memcpy(&c.Xmm6, base, 10 * sizeof(M128A));
    c.R15 = w[25];
    c.R14 = w[26];
    c.R13 = w[27];
    c.R12 = w[28];
    c.Rsi = w[29];
    c.Rdi = w[30];
    c.Rbx = w[31];
    c.Rbp = w[32];
    c.Rip = w[33];
    c.Rsp = reinterpret_cast<uintptr_t>(r.saved_sp) + 272;
    s.context = &c;
    s.low = w[23];   // StackLimit
    s.high = w[24];  // StackBase
#elif defined(BRASS_FIBER_SYSTEM)
    s.context = &r.context;
    s.low = r.low;
    s.high = r.high;
#if defined(_M_ARM64)
    s.fp = static_cast<uintptr_t>(r.context.Fp);
#endif
#elif defined(__x86_64__)
    // brass_fiber_swap's frame: mxcsr and x87 control word, r15, r14, r13,
    // r12, rbx, rbp, then the return address into its caller.
    const auto* w = static_cast<const uintptr_t*>(r.saved_sp);
    s.fp = w[6];
    s.ip = w[7];
    s.sp = reinterpret_cast<uintptr_t>(r.saved_sp) + 64;
#elif defined(__aarch64__)
    // x19..x28, then x29 (the frame pointer) and x30 (the return address),
    // the eight callee-saved vector halves and fpcr: 176 bytes.
    const auto* w = static_cast<const uintptr_t*>(r.saved_sp);
    s.fp = w[10];
    s.ip = w[11];
    s.sp = reinterpret_cast<uintptr_t>(r.saved_sp) + 176;
#else
#error "brass fibers: no stack switch for this architecture"
#endif
    return s;
}

// The machine switch from `from` (the running stack) to `to`. When `from`
// stays (it will be resumed again), what a collection needs to walk it is
// recorded first; a finished fiber's stack is never walked again.
BRASS_FIBER_NOINLINE void machine_switch(StackRecord* from, StackRecord* to, bool from_stays) {
#if defined(BRASS_FIBER_SYSTEM)
    if (from_stays) {
        // The context of this frame, which stays as it is until the switch
        // back returns here; the walk unwinds from it to this frame's callers.
        RtlCaptureContext(&from->context);
        PNT_TIB tib = reinterpret_cast<PNT_TIB>(NtCurrentTeb());
        from->low = reinterpret_cast<uintptr_t>(tib->StackLimit);
        from->high = reinterpret_cast<uintptr_t>(tib->StackBase);
    }
    SwitchToFiber(to->handle);
#else
    (void)from_stays;
#if defined(BRASS_ASAN_FIBER)
    void* fake_stack_save = nullptr;
    t_asan_prev = from;
    __sanitizer_start_switch_fiber(&fake_stack_save, to->asan_stack_bottom, to->asan_stack_size);
#endif
    brass_fiber_swap(&from->saved_sp, to->saved_sp);
#if defined(BRASS_ASAN_FIBER)
    const void* prev_bottom = nullptr;
    size_t prev_size = 0;
    __sanitizer_finish_switch_fiber(fake_stack_save, &prev_bottom, &prev_size);
    if (t_asan_prev && t_asan_prev->asan_stack_bottom == nullptr) {
        t_asan_prev->asan_stack_bottom = prev_bottom;
        t_asan_prev->asan_stack_size = prev_size;
    }
#endif
#endif
}

// Every switch: the chains are exchanged, the switched-out list updated and
// the running stack named before the machine switch, so whatever runs on
// `to` first (a collection included) sees the thread as it now is.
void switch_stacks(StackRecord* from, StackRecord* to, bool from_stays) {
    exchange_locals(from, to, from_stays);
    from->chains = brass_exchange_stack_chains(to->chains);
    to->chains = StackChains{};
    if (from_stays) link_switched_out(from);
    unlink_switched_out(to);
    t_running = to == &t_own_stack ? nullptr : to;
    machine_switch(from, to, from_stays);
}

} // namespace

struct Fiber::Impl {
    StackRecord rec;
    Entry entry = nullptr;
    void* arg = nullptr;
    size_t stack_bytes_rounded = 0;
    bool started = false;
    bool finished = false;
#if !defined(BRASS_FIBER_SYSTEM)
    void* mapping = nullptr;
    size_t mapping_bytes = 0;
#endif
};

namespace {

void release_stack(Fiber::Impl& impl) noexcept {
#if defined(BRASS_FIBER_SYSTEM)
    if (impl.rec.handle) DeleteFiber(impl.rec.handle);
#elif defined(_WIN32)
    if (impl.mapping) VirtualFree(impl.mapping, 0, MEM_RELEASE);
#else
    if (impl.mapping) munmap(impl.mapping, impl.mapping_bytes);
#endif
}

struct FiberPool {
    static constexpr size_t kMaxCached = 16;
    std::vector<std::unique_ptr<Fiber::Impl>> free_list;
    ~FiberPool() {
        for (auto& impl : free_list) {
            if (!impl) continue;
            release_stack(*impl);
        }
    }
};

thread_local FiberPool t_fiber_pool;

// The fiber's outermost frame. The entry may not throw (an exception that
// leaves it ends the process here, which is the only frame that could catch
// it); when it returns the fiber is finished and switches back. If pooled and
// reused by a subsequent Fiber::create, it resumes at the loop back-edge.
void fiber_main(Fiber::Impl* impl) noexcept {
#if defined(BRASS_ASAN_FIBER) && !defined(BRASS_FIBER_SYSTEM)
    {
        const void* prev_bottom = nullptr;
        size_t prev_size = 0;
        __sanitizer_finish_switch_fiber(nullptr, &prev_bottom, &prev_size);
        if (t_asan_prev && t_asan_prev->asan_stack_bottom == nullptr) {
            t_asan_prev->asan_stack_bottom = prev_bottom;
            t_asan_prev->asan_stack_size = prev_size;
        }
    }
#endif
    for (;;) {
        impl->entry(impl->arg);
        impl->finished = true;
        StackRecord* self = &impl->rec;
        StackRecord* to = self->resumer;
        self->resumer = nullptr;
        self->active = false;
        switch_stacks(self, to, false);
        if (impl->finished) {
            fiber_fatal("a finished fiber was resumed");
        }
    }
}

size_t page_size() {
#if defined(_WIN32)
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    return info.dwPageSize;
#else
    return static_cast<size_t>(sysconf(_SC_PAGESIZE));
#endif
}

#if defined(BRASS_FIBER_SYSTEM)
void WINAPI fiber_proc(void* impl) { fiber_main(static_cast<Fiber::Impl*>(impl)); }
#endif

} // namespace

} // namespace brass::gc

#if !defined(BRASS_FIBER_SYSTEM)
extern "C" void brass_fiber_main(void* impl) {
    brass::gc::fiber_main(static_cast<brass::gc::Fiber::Impl*>(impl));
}
#endif

namespace brass::gc {

Fiber::Fiber(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) { impl_->rec.fiber = this; }

std::unique_ptr<Fiber> Fiber::create(Entry entry, void* arg, size_t stack_bytes) {
    if (entry == nullptr) return nullptr;
    const size_t page = page_size();
    const size_t bytes = ((stack_bytes < 16 * 1024 ? 16 * 1024 : stack_bytes) + page - 1) / page * page;
    for (size_t i = t_fiber_pool.free_list.size(); i > 0; --i) {
        if (t_fiber_pool.free_list[i - 1]->stack_bytes_rounded == bytes) {
            std::unique_ptr<Impl> reused = std::move(t_fiber_pool.free_list[i - 1]);
            t_fiber_pool.free_list.erase(t_fiber_pool.free_list.begin() + static_cast<ptrdiff_t>(i - 1));
            reused->entry = entry;
            reused->arg = arg;
            reused->started = false;
            reused->finished = false;
            reused->rec.chains = StackChains{};
            reused->rec.resumer = nullptr;
            reused->rec.active = false;
            reused->rec.entered = false;
            release_locals(reused->rec);
            return std::unique_ptr<Fiber>(new Fiber(std::move(reused)));
        }
    }
    auto impl = std::make_unique<Impl>();
    impl->entry = entry;
    impl->arg = arg;
    impl->stack_bytes_rounded = bytes;
#if defined(BRASS_FIBER_SYSTEM)
    // The system reserves `bytes`, commits as the stack grows and keeps a
    // guard page below what is committed.
    impl->rec.handle = CreateFiberEx(64 * 1024, bytes, FIBER_FLAG_FLOAT_SWITCH, &fiber_proc, impl.get());
    if (impl->rec.handle == nullptr) return nullptr;
#elif defined(_WIN32)
    // `bytes` reserved over a page never committed, the top 64 KiB committed
    // and a guard page under them: the system grows the stack a page at a
    // time as it does a thread's, since the switch keeps the TIB's bounds
    // (DeallocationStack, StackLimit, StackBase) the running stack's.
    const size_t total = bytes + page;
    const size_t commit = bytes < 64 * 1024 ? bytes : 64 * 1024;
    void* mem = VirtualAlloc(nullptr, total, MEM_RESERVE, PAGE_READWRITE);
    if (mem == nullptr) return nullptr;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(mem);
    const uintptr_t base = lo + total;
    const uintptr_t limit = base - commit;
    if (VirtualAlloc(reinterpret_cast<void*>(limit), commit, MEM_COMMIT, PAGE_READWRITE) == nullptr ||
        VirtualAlloc(reinterpret_cast<void*>(limit - page), page, MEM_COMMIT, PAGE_READWRITE | PAGE_GUARD) == nullptr) {
        VirtualFree(mem, 0, MEM_RELEASE);
        return nullptr;
    }
    impl->mapping = mem;
    impl->mapping_bytes = total;
#if defined(BRASS_ASAN_FIBER)
    impl->rec.asan_stack_bottom = static_cast<const char*>(mem) + page;
    impl->rec.asan_stack_size = bytes;
#endif
    // The frame brass_fiber_swap pops the first time it switches here (its
    // layout in gc_msvc_x64.asm): the fiber in r12, a null rbp, the new
    // stack's TIB bounds, a return into brass_fiber_start with the stack
    // pointer 16-byte aligned, and a 0 there for its return address.
    auto* w = reinterpret_cast<uintptr_t*>(base - 288);
    std::memset(w, 0, 288);
    const uint32_t mxcsr = 0x1F80;  // the default: all exceptions masked, round to nearest
    const uint16_t fpucw = 0x027F;  // the Windows x64 default
    std::memcpy(reinterpret_cast<char*>(w) + 160, &mxcsr, sizeof mxcsr);
    std::memcpy(reinterpret_cast<char*>(w) + 164, &fpucw, sizeof fpucw);
    w[22] = lo;     // DeallocationStack
    w[23] = limit;  // StackLimit
    w[24] = base;   // StackBase
    w[28] = reinterpret_cast<uintptr_t>(impl.get());  // r12
    w[32] = 0;                                        // rbp
    w[33] = reinterpret_cast<uintptr_t>(&brass_fiber_start);
    impl->rec.saved_sp = w;
    impl->rec.top = base;
#else
    const size_t total = bytes + page;  // the guard page below the stack
    void* mem = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return nullptr;
    if (mprotect(mem, page, PROT_NONE) != 0) {
        munmap(mem, total);
        return nullptr;
    }
    impl->mapping = mem;
    impl->mapping_bytes = total;
#if defined(BRASS_ASAN_FIBER)
    impl->rec.asan_stack_bottom = static_cast<const char*>(mem) + page;
    impl->rec.asan_stack_size = bytes;
#endif
    // The frame brass_fiber_swap pops the first time it switches here: the
    // fiber in a callee-saved register, a null frame pointer, and a return
    // into brass_fiber_start, the stack pointer then 16-byte aligned.
    const uintptr_t top = (reinterpret_cast<uintptr_t>(mem) + total) & ~uintptr_t{15};
#if defined(__x86_64__)
    auto* w = reinterpret_cast<uintptr_t*>(top - 80);
    std::memset(w, 0, 80);
    const uint32_t mxcsr = 0x1F80;   // the default: all exceptions masked, round to nearest
    const uint16_t fpucw = 0x037F;
    std::memcpy(reinterpret_cast<char*>(w), &mxcsr, sizeof mxcsr);
    std::memcpy(reinterpret_cast<char*>(w) + 4, &fpucw, sizeof fpucw);
    w[4] = reinterpret_cast<uintptr_t>(impl.get());  // r12
    w[6] = 0;                                         // rbp
    w[7] = reinterpret_cast<uintptr_t>(&brass_fiber_start);
#elif defined(__aarch64__)
    auto* w = reinterpret_cast<uintptr_t*>(top - 176);
    std::memset(w, 0, 176);
    w[0] = reinterpret_cast<uintptr_t>(impl.get());  // x19
    w[10] = 0;                                        // x29
    w[11] = reinterpret_cast<uintptr_t>(&brass_fiber_start);
    uint64_t fpcr = 0;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    w[20] = static_cast<uintptr_t>(fpcr);
#endif
    impl->rec.saved_sp = w;
    impl->rec.top = reinterpret_cast<uintptr_t>(mem) + total;
#endif
    return std::unique_ptr<Fiber>(new Fiber(std::move(impl)));
}

Fiber::~Fiber() {
    if (impl_->rec.active) fiber_fatal("a fiber was destroyed while running or waiting on a fiber it resumed");
    unlink_switched_out(&impl_->rec);
    // A fiber destroyed while suspended never runs again: what its stack
    // saved goes now (a finished one released its own as it ended).
    release_locals(impl_->rec);
    if (impl_->finished && t_fiber_pool.free_list.size() < FiberPool::kMaxCached) {
        impl_->rec.fiber = nullptr;
        t_fiber_pool.free_list.push_back(std::move(impl_));
        return;
    }
    release_stack(*impl_);
}

void Fiber::resume() {
    if (impl_->finished) fiber_fatal("a finished fiber was resumed");
    if (impl_->rec.active) fiber_fatal("a fiber was resumed while running or waiting on a fiber it resumed");
    StackRecord* from = running_record();
    // The thread's own stack's base, while the system still names it.
    if (from == &t_own_stack) (void)own_stack_base();
#if defined(BRASS_FIBER_SYSTEM)
    if (from == &t_own_stack) {
        // The thread's own stack is a system fiber too, so it can be
        // switched back to; a thread a host already runs as fibers is
        // whichever of its fibers is resuming this one.
        if (!IsThreadAFiber()) {
            from->handle = ConvertThreadToFiberEx(nullptr, FIBER_FLAG_FLOAT_SWITCH);
            if (from->handle == nullptr) fiber_fatal("the thread could not be converted to a fiber");
        } else {
            from->handle = GetCurrentFiber();
        }
    }
#endif
    from->active = true;
    impl_->rec.resumer = from;
    impl_->rec.active = true;
    impl_->started = true;
    switch_stacks(from, &impl_->rec, true);
}

void Fiber::suspend() {
    StackRecord* self = t_running;
    if (self == nullptr) fiber_fatal("Fiber::suspend called on a thread's own stack");
    StackRecord* to = self->resumer;
    self->resumer = nullptr;
    self->active = false;
    switch_stacks(self, to, true);
}

Fiber* Fiber::current() noexcept { return t_running ? t_running->fiber : nullptr; }

void Fiber::for_each_stack_span(uintptr_t sp, void (*fn)(void* ctx, const StackSpan& span), void* ctx) {
    StackSpan running;
    running.low = sp;
    if (t_running != nullptr) {
#if defined(BRASS_FIBER_SYSTEM)
        running.high = reinterpret_cast<uintptr_t>(reinterpret_cast<PNT_TIB>(NtCurrentTeb())->StackBase);
#else
        running.high = t_running->top;
#endif
    }
    fn(ctx, running);
    for (StackRecord* r = t_switched_out; r != nullptr; r = r->next) {
        StackSpan s;
#if defined(BRASS_FIBER_SYSTEM)
        s.low = static_cast<uintptr_t>(r->context.Sp);
        s.high = r->fiber != nullptr ? r->high : 0;
        s.regs = &r->context;
        s.regs_end = &r->context + 1;
#else
        s.low = reinterpret_cast<uintptr_t>(r->saved_sp);
        s.high = r->top;
#endif
        fn(ctx, s);
    }
}

namespace detail {

void for_each_thread_stack(uintptr_t sp, void (*fn)(void* ctx, uintptr_t lo, uintptr_t hi), void* ctx) {
    // The running stack: a fiber's to its top, or the thread's own to its
    // base.
#if defined(BRASS_FIBER_SYSTEM)
    const uintptr_t running_high =
        t_running != nullptr ? reinterpret_cast<uintptr_t>(reinterpret_cast<PNT_TIB>(NtCurrentTeb())->StackBase)
                             : own_stack_base();
#else
    const uintptr_t running_high = t_running != nullptr ? t_running->top : own_stack_base();
#endif
    if (running_high > sp) fn(ctx, sp, running_high);
    // Each switched-out stack from where it switched away; brass's own switch
    // pushed the callee-saved registers there, the system's fibers keep them
    // in the context the switch captured.
    for (StackRecord* r = t_switched_out; r != nullptr; r = r->next) {
#if defined(BRASS_FIBER_SYSTEM)
        const auto low = static_cast<uintptr_t>(r->context.Sp);
        if (r->high > low) fn(ctx, low, r->high);
        fn(ctx, reinterpret_cast<uintptr_t>(&r->context), reinterpret_cast<uintptr_t>(&r->context + 1));
#else
        const auto low = reinterpret_cast<uintptr_t>(r->saved_sp);
        const uintptr_t high = r->fiber != nullptr ? r->top : own_stack_base();
        if (high > low) fn(ctx, low, high);
#endif
    }
}

} // namespace detail

void Fiber::stack_bounds(uintptr_t& low, uintptr_t& high) const noexcept {
    low = high = 0;
#if defined(BRASS_FIBER_SYSTEM)
    low = impl_->rec.low;
    high = impl_->rec.high;
    if (Fiber::current() == this) {
        PNT_TIB tib = reinterpret_cast<PNT_TIB>(NtCurrentTeb());
        // The reservation's base: the TIB's limit is only what is committed.
        ULONG_PTR lo = 0, hi = 0;
        GetCurrentThreadStackLimits(&lo, &hi);
        low = static_cast<uintptr_t>(lo);
        high = reinterpret_cast<uintptr_t>(tib->StackBase);
    }
#else
    // The page below the stack is never usable (the guard, or on Windows
    // the reservation's floor the guard page moves down to).
    const size_t page = page_size();
    low = reinterpret_cast<uintptr_t>(impl_->mapping) + page;
    high = reinterpret_cast<uintptr_t>(impl_->mapping) + impl_->mapping_bytes;
#endif
}

int register_stack_local(const StackLocal& local) {
    std::lock_guard<std::mutex> lock(stack_local_mutex());
    const int n = g_stack_local_count.load(std::memory_order_relaxed);
    if (n >= kMaxStackLocals) fiber_fatal("too many stack locals (kMaxStackLocals)");
    g_stack_locals[n] = local;
    g_stack_local_count.store(n + 1, std::memory_order_release);
    return n;
}

void for_each_switched_stack_local(int index, void (*fn)(void* ctx, void* value), void* ctx) {
    if (index < 0 || index >= kMaxStackLocals) return;
    for (StackRecord* r = t_switched_out; r != nullptr; r = r->next) {
        if (r->locals[index] != nullptr) fn(ctx, r->locals[index]);
    }
}

bool Fiber::started() const noexcept { return impl_->started; }
bool Fiber::finished() const noexcept { return impl_->finished; }

} // namespace brass::gc

namespace brass {

void brass_append_switched_stack_roots(std::vector<uintptr_t*>& roots) {
    if (gc::t_switched_out == nullptr) return;
    static const ModuleStackMap* const registry_only = [] {
        auto* m = new ModuleStackMap();
        m->set_indexed_by_code_registry(true);
        return m;
    }();
    const ModuleStackMap* installed = brass_get_active_stack_maps();
    const ModuleStackMap& maps = installed ? *installed : *registry_only;
    auto push = [](void** slot, void* user_data) {
        auto* vec = static_cast<std::vector<uintptr_t*>*>(user_data);
        if (slot != nullptr && *slot != nullptr) vec->push_back(reinterpret_cast<uintptr_t*>(slot));
    };
    for (gc::StackRecord* r = gc::t_switched_out; r != nullptr; r = r->next) {
        const SwitchedStack s = gc::position_of(*r);
        brass_stack_walk_switched(s, maps, push, &roots);
        brass_append_switched_native_frame_roots(r->chains, s, roots);
    }
}

} // namespace brass
