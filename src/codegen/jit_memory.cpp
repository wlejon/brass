// Executable memory for the JIT: W^X. A block is mapped read-write, the
// loader copies and relocates into it, and make_executable_read_only() then
// turns the code pages read-execute; nothing here maps a page writable and
// executable at once. (Apple Silicon is the exception the platform makes:
// code must live in a MAP_JIT mapping, whose write permission is switched
// per thread by pthread_jit_write_protect_np, so each thread still sees it as
// either writable or executable, never both.)
#include <brass/codegen/jit_exec.hpp>
#include <brass/gc/native_unwind.hpp>
#include <brass/codegen/jit_unwind_apple.hpp>
#include <brass/debug/jit_unwind_registry.hpp>
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <pthread.h>
#include <libkern/OSCacheControl.h>
#endif
// The unwinder's dynamic registration interface (libgcc, and libunwind on
// Apple platforms).
extern "C" void __register_frame(void*);
extern "C" void __deregister_frame(void*);
#endif

namespace brass::codegen {

std::mutex& eh_frame_registration_mutex() noexcept {
    static auto* m = new std::mutex();
    return *m;
}

namespace {
std::vector<std::pair<uintptr_t, uintptr_t>>& jit_ranges() {
    static auto* ranges = new std::vector<std::pair<uintptr_t, uintptr_t>>();
    return *ranges;
}

std::mutex& jit_ranges_mutex() {
    static auto* m = new std::mutex();
    return *m;
}

void register_jit_memory_range(void* ptr, size_t size) {
    if (!ptr || size == 0) return;
    std::lock_guard<std::mutex> lock(jit_ranges_mutex());
    jit_ranges().push_back({reinterpret_cast<uintptr_t>(ptr), reinterpret_cast<uintptr_t>(ptr) + size});
}

void unregister_jit_memory_range(void* ptr) {
    if (!ptr) return;
    std::lock_guard<std::mutex> lock(jit_ranges_mutex());
    uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    auto& ranges = jit_ranges();
    ranges.erase(
        std::remove_if(ranges.begin(), ranges.end(),
                       [p](const auto& range) { return range.first == p; }),
        ranges.end());
}

#if defined(__APPLE__) && defined(__aarch64__)
#define BRASS_JIT_PER_THREAD_WX 1
#endif

// The calling thread's open write windows (JitWriteScope).
thread_local int t_jit_write_depth = 0;

void open_write_window() noexcept {
#if defined(BRASS_JIT_PER_THREAD_WX)
    if (t_jit_write_depth++ == 0) pthread_jit_write_protect_np(0);
#endif
}

void close_write_window() noexcept {
#if defined(BRASS_JIT_PER_THREAD_WX)
    if (t_jit_write_depth > 0 && --t_jit_write_depth == 0) pthread_jit_write_protect_np(1);
#endif
}
} // namespace

JitWriteScope::JitWriteScope() noexcept { open_write_window(); }

JitWriteScope::~JitWriteScope() { close_write_window(); }

int jit_write_depth() noexcept { return t_jit_write_depth; }

size_t jit_system_page_size() noexcept {
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwPageSize;
#else
    long sz = sysconf(_SC_PAGESIZE);
    return (sz > 0) ? static_cast<size_t>(sz) : 4096;
#endif
}

bool is_jit_code_address(const void* addr) noexcept {
    if (!addr) return false;
    uintptr_t p = reinterpret_cast<uintptr_t>(addr);
    std::lock_guard<std::mutex> lock(jit_ranges_mutex());
    for (const auto& [start, end] : jit_ranges()) {
        if (p >= start && p < end) return true;
    }
    return false;
}

#if !defined(_WIN32) && !defined(__APPLE__)
namespace {

// libgcc's unwinder (every Linux target, x86-64 and AArch64 alike) skips an
// FDE whose pc_begin, cut to the width of its encoding, is zero: that is how
// it recognizes the FDE of a link-once function the linker discarded.
// Every FDE brass writes encodes pc_begin as pcrel | sdata4 (elf_cfi.cpp,
// baseline_unwind.cpp, aarch64_baseline_unwind.cpp), which libgcc decodes
// to the absolute address and masks to its low 32 bits, so a function that
// starts at a multiple of 4 GiB has no unwind information as far as libgcc
// is concerned: _Unwind_Find_FDE misses it, a C++ exception cannot get
// through its frame (std::terminate), and the raise walk
// (exception_raise_unwind.cpp) stops at it. No block may therefore hold
// such an address. A block lands on one more often than chance would have
// it: aligned reservations (malloc's 64 MiB thread heaps among them) leave
// gaps that start on large boundaries, and the kernel fills the highest gap
// that fits first. bronze's tiered runs met it about once in a thousand.
constexpr uintptr_t kUnwindBlindAlign = uintptr_t{1} << 32;

// More boundaries than a process could plausibly meet; each attempt retires
// a different one, so running out means mmap is not behaving as above.
constexpr int kMaxBlindBoundaries = 64;

#if defined(MAP_FIXED_NOREPLACE) && UINTPTR_MAX > 0xffffffffULL
// PR libgcc/119151 (unfixed in GCC 13.0-13.3 and 14.0-14.2, including stock
// Ubuntu 24.04 libgcc-s1 14.2.0): unwind-dw2-btree leaves stale separator
// fences S behind when __deregister_frame removes a leaf entry. Because
// JitExecutionEngine places code at non-page-aligned L1i cache colors
// (P + 64*m), Linux's top-down mmap immediately recycles freed page P to a
// later BaselineJitCompiler block starting at offset 0, letting [P, P + len)
// straddle S (P < S < P + len). btree_insert routes by base address only, so
// _Unwind_Find_FDE misses PCs >= S and C++ exceptions hit std::terminate.
//
// Serve unhinted code allocations from a monotonically advancing VA cursor
// stepping through fresh windows strictly below all previously used windows.
// Freed blocks are still unmapped immediately (zero RAM cost), cache coloring
// stays intact, and no new block ever straddles a historical separator.
constexpr uintptr_t kWindowSizes[] = {
    uintptr_t{16} << 30,
    uintptr_t{4} << 30,
    uintptr_t{1} << 30,
    uintptr_t{256} << 20,
};
constexpr uintptr_t kMinWindowFloor = uintptr_t{256} << 20;
constexpr uintptr_t kCollideSkipBytes = uintptr_t{64} << 20;

struct MonotonicVaState {
    std::mutex mu;
    uintptr_t probe_top = 0;
    uintptr_t window_base = 0;
    uintptr_t va_cursor = 0;
    uintptr_t va_limit = 0;
};

MonotonicVaState& monotonic_va_state() noexcept {
    static auto* s = new MonotonicVaState();
    return *s;
}

bool open_fresh_window_locked(MonotonicVaState& s, size_t bytes, size_t page_sz) noexcept {
    if (s.probe_top == 0) {
        void* p0 = mmap(nullptr, page_sz, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p0 == MAP_FAILED) return false;
        munmap(p0, page_sz);
        s.probe_top = reinterpret_cast<uintptr_t>(p0) & ~(page_sz - 1);
    }
    const uintptr_t base_ceiling = s.window_base ? s.window_base : s.probe_top;
    const uintptr_t min_span = bytes + 2 * page_sz;
    uintptr_t step_ceiling = base_ceiling;
    constexpr uintptr_t kFirstStepBack = uintptr_t{16} << 30;
    for (int step = 0; step < 10; ++step) {
        for (uintptr_t win_sz : kWindowSizes) {
            if (win_sz < min_span) continue;
            if (step_ceiling <= win_sz + kMinWindowFloor) continue;
            uintptr_t cand = (step_ceiling - win_sz) & ~(page_sz - 1);
            if ((cand & (kUnwindBlindAlign - 1)) == 0) {
                if (cand + page_sz >= step_ceiling || step_ceiling - (cand + page_sz) < bytes) continue;
                cand += page_sz;
            }
            errno = 0;
            void* probe = mmap(reinterpret_cast<void*>(cand), page_sz, PROT_NONE,
                               MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
            if (probe == MAP_FAILED) {
                if (errno == ENOMEM) return false;
                continue;
            }
            const bool exact = reinterpret_cast<uintptr_t>(probe) == cand;
            munmap(probe, page_sz);
            if (!exact) return false;
            s.window_base = cand;
            s.va_cursor = cand;
            s.va_limit = step_ceiling;
            return true;
        }
        // Step strictly downward past large reservations (e.g. ASan/TSan gaps or
        // huge weight-file mmaps) instead of wedging at the same ceiling.
        const uintptr_t step_back = kFirstStepBack << std::min(step, 8);
        if (step_ceiling <= step_back + kMinWindowFloor) return false;
        step_ceiling -= step_back;
    }
    return false;
}

uint8_t* map_code_monotonic(size_t bytes, size_t page_sz) noexcept {
    MonotonicVaState& s = monotonic_va_state();
    for (int attempt = 0; attempt < 16; ++attempt) {
        uintptr_t target = 0;
        {
            std::lock_guard<std::mutex> lock(s.mu);
            if (s.va_cursor == 0 || s.va_cursor > s.va_limit || bytes > s.va_limit - s.va_cursor) {
                if (!open_fresh_window_locked(s, bytes, page_sz)) return nullptr;
            }
            target = s.va_cursor;
            const uintptr_t rem = target & (kUnwindBlindAlign - 1);
            const uintptr_t to_blind = (rem == 0) ? 0 : (kUnwindBlindAlign - rem);
            if (to_blind < bytes) {
                // Skip past the 4 GiB blind boundary without straddling it.
                if (to_blind > UINTPTR_MAX - target || page_sz > UINTPTR_MAX - (target + to_blind)) {
                    s.va_cursor = s.va_limit;
                    continue;
                }
                target = target + to_blind + page_sz;
                if (target > s.va_limit || bytes > s.va_limit - target) {
                    s.va_cursor = s.va_limit;
                    continue;
                }
            }
            s.va_cursor = target + bytes;
        }
        errno = 0;
        void* p = mmap(reinterpret_cast<void*>(target), bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
        if (p != MAP_FAILED) {
            if (reinterpret_cast<uintptr_t>(p) == target) return static_cast<uint8_t*>(p);
            // Kernel ignored MAP_FIXED_NOREPLACE; fall back to standard loop.
            munmap(p, bytes);
            return nullptr;
        }
        if (errno == ENOMEM) return nullptr;
        const uintptr_t skip_step = kCollideSkipBytes << std::min(attempt, 8);
        std::lock_guard<std::mutex> lock(s.mu);
        if (target <= UINTPTR_MAX - skip_step) {
            const uintptr_t skip = target + skip_step;
            if (skip > s.va_cursor) s.va_cursor = (skip <= s.va_limit) ? skip : s.va_limit;
        } else {
            s.va_cursor = s.va_limit;
        }
    }
    return nullptr;
}
#endif

uint8_t* map_code_read_write(size_t bytes, const void* address_hint) noexcept {
    const size_t page_sz = jit_system_page_size();
    if (bytes == 0 || bytes > kUnwindBlindAlign - page_sz) return nullptr;
#if defined(MAP_FIXED_NOREPLACE) && UINTPTR_MAX > 0xffffffffULL
    if (!address_hint) {
        if (uint8_t* p = map_code_monotonic(bytes, page_sz)) return p;
    }
#endif
    void* hint = const_cast<void*>(address_hint);
    for (int boundaries = 0; boundaries < kMaxBlindBoundaries; ++boundaries) {
        void* p = mmap(hint, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return nullptr;
        const auto at = reinterpret_cast<uintptr_t>(p);
        const uintptr_t blind = (at + kUnwindBlindAlign - 1) & ~(kUnwindBlindAlign - 1);
        if (blind - at >= bytes) return static_cast<uint8_t*>(p);
        // The boundary's page stays mapped, inaccessible, for the life of
        // the process, so the kernel never offers it to a block again (this
        // retry or any later one); the rest is given back. One page per
        // boundary met, never touched, so it costs no memory.
        if (blind > at) munmap(p, blind - at);
        if (blind + page_sz < at + bytes) {
            munmap(reinterpret_cast<void*>(blind + page_sz), at + bytes - (blind + page_sz));
        }
        mprotect(reinterpret_cast<void*>(blind), page_sz, PROT_NONE);
        hint = nullptr;
    }
    return nullptr;
}

} // namespace
#endif

JitMemoryBlock::JitMemoryBlock(size_t size, const void* address_hint) {
    if (size == 0) return;
    size_t page_sz = jit_system_page_size();
    if (size > SIZE_MAX - (page_sz - 1)) return;
    size_t page_aligned = (size + page_sz - 1) & ~(page_sz - 1);
#if defined(_WIN32)
    ptr_ = static_cast<uint8_t*>(
        VirtualAlloc(const_cast<void*>(address_hint), page_aligned, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!ptr_ && address_hint) {
        ptr_ = static_cast<uint8_t*>(VirtualAlloc(nullptr, page_aligned, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    }
#elif defined(__APPLE__) && defined(__aarch64__)
    ptr_ = static_cast<uint8_t*>(mmap(const_cast<void*>(address_hint), page_aligned, PROT_READ | PROT_WRITE | PROT_EXEC,
                                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0));
    if (ptr_ == MAP_FAILED) {
        ptr_ = nullptr;
    } else {
        begin_write();
    }
#elif defined(__APPLE__)
    ptr_ = static_cast<uint8_t*>(
        mmap(const_cast<void*>(address_hint), page_aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (ptr_ == MAP_FAILED) ptr_ = nullptr;
#else
    ptr_ = map_code_read_write(page_aligned, address_hint);
#endif
    if (ptr_) size_ = page_aligned;
}

JitMemoryBlock::JitMemoryBlock(size_t code_size, size_t data_size) {
#if defined(__APPLE__) && defined(__aarch64__)
    // A MAP_JIT mapping is write-protected as a whole per thread once the
    // code is sealed, so data pages cannot be MAP_JIT themselves. They still
    // have to sit beside the code: .eh_frame's pc-relative FDE addresses are
    // 32-bit, and a separately placed data block can land further than 2 GB
    // from the code (it did, intermittently, in a GPU-heavy process). So the
    // whole range is mapped MAP_JIT and the data tail is then replaced, in
    // place, by an ordinary read-write mapping. If the kernel refuses the
    // replacement, the tail is released and only the code pages remain;
    // size() says so and the loader falls back to a separate data block.
    size_t page_sz = jit_system_page_size();
    size_t code_pages = (code_size + page_sz - 1) & ~(page_sz - 1);
    size_t data_pages = (data_size + page_sz - 1) & ~(page_sz - 1);
    *this = JitMemoryBlock(code_pages + data_pages);
    if (ptr_ && data_pages > 0) {
        void* tail = mmap(ptr_ + code_pages, data_pages, PROT_READ | PROT_WRITE,
                          MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (tail != static_cast<void*>(ptr_ + code_pages)) {
            if (tail == MAP_FAILED) munmap(ptr_ + code_pages, data_pages);
            size_ = code_pages;
        }
    }
#else
    size_t page_sz = jit_system_page_size();
    size_t code_pages = (code_size + page_sz - 1) & ~(page_sz - 1);
    size_t data_pages = (data_size + page_sz - 1) & ~(page_sz - 1);
    *this = JitMemoryBlock(code_pages + data_pages);
#endif
}

JitMemoryBlock::~JitMemoryBlock() {
    reset();
}

JitMemoryBlock::JitMemoryBlock(JitMemoryBlock&& other) noexcept
    : ptr_(other.ptr_), size_(other.size_), unwind_table_(other.unwind_table_),
      write_owner_(other.write_owner_) {
    other.ptr_ = nullptr;
    other.size_ = 0;
    other.unwind_table_ = nullptr;
    other.write_owner_ = nullptr;
}

JitMemoryBlock& JitMemoryBlock::operator=(JitMemoryBlock&& other) noexcept {
    if (this != &other) {
        reset();
        ptr_ = other.ptr_;
        size_ = other.size_;
        unwind_table_ = other.unwind_table_;
        write_owner_ = other.write_owner_;
        other.ptr_ = nullptr;
        other.size_ = 0;
        other.unwind_table_ = nullptr;
        other.write_owner_ = nullptr;
    }
    return *this;
}

bool JitMemoryBlock::register_unwind_info(size_t offset, uint32_t count) {
    if (!ptr_ || unwind_table_ || offset >= size_) return false;
    uint8_t* table = ptr_ + offset;
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__) || defined(_M_ARM64) || defined(__aarch64__))
    if (count == 0 || offset + size_t{count} * sizeof(RUNTIME_FUNCTION) > size_) return false;
    if (!RtlAddFunctionTable(reinterpret_cast<PRUNTIME_FUNCTION>(table), count,
                             static_cast<DWORD64>(reinterpret_cast<uintptr_t>(ptr_)))) {
        return false;
    }
    debug::register_jit_unwind_table(table, count, reinterpret_cast<uintptr_t>(ptr_));
    unwind_table_ = table;
    return true;
#elif !defined(_WIN32)
    (void)count;
#if defined(__APPLE__)
    if (has_apple_dynamic_unwind()) {
        if (register_apple_dynamic_unwind(ptr_, offset, table, size_ - offset)) {
            unwind_table_ = ptr_;
            return true;
        }
    }
    // Apple's libunwind registers a single FDE per call.
    uint8_t* p = table;
    for (;;) {
        uint32_t len = 0;
        std::memcpy(&len, p, 4);
        if (len == 0 || len == 0xFFFFFFFFu) break;
        uint32_t cie_id = 0;
        std::memcpy(&cie_id, p + 4, 4);
        if (cie_id != 0) {
            __register_frame(p);
            brass_note_unwind_info_changed();
        }
        p += 4 + len;
    }
#else
    {
        std::lock_guard<std::mutex> lock(eh_frame_registration_mutex());
        __register_frame(table);
        brass_note_unwind_info_changed();
    }
#endif
    unwind_table_ = table;
    return true;
#else
    (void)table;
    (void)count;
    return false;
#endif
}

void JitMemoryBlock::unregister_unwind_info() noexcept {
    if (!unwind_table_) return;
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__) || defined(_M_ARM64) || defined(__aarch64__))
    debug::unregister_jit_unwind_table(unwind_table_);
    RtlDeleteFunctionTable(reinterpret_cast<PRUNTIME_FUNCTION>(unwind_table_));
#elif !defined(_WIN32)
#if defined(__APPLE__)
    if (has_apple_dynamic_unwind()) {
        unregister_apple_dynamic_unwind(unwind_table_);
        unwind_table_ = nullptr;
        return;
    }
    uint8_t* p = static_cast<uint8_t*>(unwind_table_);
    for (;;) {
        uint32_t len = 0;
        std::memcpy(&len, p, 4);
        if (len == 0 || len == 0xFFFFFFFFu) break;
        uint32_t cie_id = 0;
        std::memcpy(&cie_id, p + 4, 4);
        if (cie_id != 0) {
            __deregister_frame(p);
            brass_note_unwind_info_changed();
        }
        p += 4 + len;
    }
#else
    {
        std::lock_guard<std::mutex> lock(eh_frame_registration_mutex());
        __deregister_frame(unwind_table_);
        brass_note_unwind_info_changed();
    }
#endif
#endif
    unwind_table_ = nullptr;
}

void JitMemoryBlock::begin_write() noexcept {
#if defined(BRASS_JIT_PER_THREAD_WX)
    if (write_owner_) return;
    open_write_window();
    write_owner_ = &t_jit_write_depth;
#endif
}

void JitMemoryBlock::end_write() noexcept {
    if (!write_owner_) return;
    // A block moved to another thread cannot close its opener's window from
    // here (the switch is per thread); the opener's own scope must.
    if (write_owner_ == &t_jit_write_depth) close_write_window();
    write_owner_ = nullptr;
}

void JitMemoryBlock::reset() {
    unregister_unwind_info();
    end_write();
    if (ptr_) {
        unregister_jit_memory_range(ptr_);
#if defined(_WIN32)
        VirtualFree(ptr_, 0, MEM_RELEASE);
#else
        munmap(ptr_, size_);
#endif
        ptr_ = nullptr;
        size_ = 0;
    }
}

bool JitMemoryBlock::make_executable_read_only(size_t code_size) {
    if (!ptr_) return false;
#if defined(BRASS_JIT_PER_THREAD_WX)
    // Only the code pages: a block from the two-size constructor carries
    // ordinary data pages after them.
    size_t page_sz = jit_system_page_size();
    size_t code_bytes = (code_size == 0) ? size_ : ((code_size + page_sz - 1) & ~(page_sz - 1));
    if (code_bytes > size_) code_bytes = size_;
    end_write();
    sys_dcache_flush(ptr_, code_bytes);
    sys_icache_invalidate(ptr_, code_bytes);
    register_jit_memory_range(ptr_, code_bytes);
    return true;
#else
    size_t page_sz = jit_system_page_size();
    size_t protect_size = (code_size == 0) ? size_ : ((code_size + page_sz - 1) & ~(page_sz - 1));
    if (protect_size > size_) protect_size = size_;
#if defined(_WIN32)
    DWORD old_protect;
    if (!VirtualProtect(ptr_, protect_size, PAGE_EXECUTE_READ, &old_protect)) return false;
    FlushInstructionCache(GetCurrentProcess(), ptr_, protect_size);
#else
    if (mprotect(ptr_, protect_size, PROT_READ | PROT_EXEC) != 0) return false;
    __builtin___clear_cache(reinterpret_cast<char*>(ptr_), reinterpret_cast<char*>(ptr_ + protect_size));
#endif
    register_jit_memory_range(ptr_, protect_size);
    return true;
#endif
}

bool JitMemoryBlock::make_read_write() {
    if (!ptr_) return false;
    unregister_jit_memory_range(ptr_);
#if defined(_WIN32)
    DWORD old_protect;
    return VirtualProtect(ptr_, size_, PAGE_READWRITE, &old_protect) != 0;
#elif defined(BRASS_JIT_PER_THREAD_WX)
    begin_write();
    return true;
#else
    return mprotect(ptr_, size_, PROT_READ | PROT_WRITE) == 0;
#endif
}

DataMemoryBlock::DataMemoryBlock(size_t size, void* address_hint) {
    if (size == 0) return;
    size_t page_sz = jit_system_page_size();
    if (size > SIZE_MAX - (page_sz - 1)) return;
    size_t page_aligned = (size + page_sz - 1) & ~(page_sz - 1);
#if defined(_WIN32)
    ptr_ = static_cast<uint8_t*>(VirtualAlloc(address_hint, page_aligned, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!ptr_ && address_hint) {
        ptr_ = static_cast<uint8_t*>(VirtualAlloc(nullptr, page_aligned, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    }
#else
    ptr_ = static_cast<uint8_t*>(mmap(address_hint, page_aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (ptr_ == MAP_FAILED) {
        ptr_ = nullptr;
    }
#endif
    if (ptr_) size_ = page_aligned;
}

DataMemoryBlock::~DataMemoryBlock() {
    reset();
}

DataMemoryBlock::DataMemoryBlock(DataMemoryBlock&& other) noexcept
    : ptr_(other.ptr_), size_(other.size_) {
    other.ptr_ = nullptr;
    other.size_ = 0;
}

DataMemoryBlock& DataMemoryBlock::operator=(DataMemoryBlock&& other) noexcept {
    if (this != &other) {
        reset();
        ptr_ = other.ptr_;
        size_ = other.size_;
        other.ptr_ = nullptr;
        other.size_ = 0;
    }
    return *this;
}

void DataMemoryBlock::reset() {
    if (ptr_) {
#if defined(_WIN32)
        VirtualFree(ptr_, 0, MEM_RELEASE);
#else
        munmap(ptr_, size_);
#endif
        ptr_ = nullptr;
        size_ = 0;
    }
}

} // namespace brass::codegen
