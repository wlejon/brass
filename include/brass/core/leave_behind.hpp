#pragma once

// What a build that was called off had made, left to the end of the process.
//
// A build is called off because the process ends. Taking its half-built
// program apart, millions of small objects, would take longer than everything
// else that is waited for then, and the system takes all of it back at once.
// It stays reachable, so that a leak checker has nothing to report.
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>
#include <utility>
#if defined(__GLIBC__)
#    include <malloc.h>
#elif defined(__APPLE__)
// Forward-declared instead of including <malloc/malloc.h>, which pulls in
// <mach/vm_prot.h> and its VM_PROT_* macros (clashing with macho_writer.hpp).
struct _malloc_zone_t;
extern "C" std::size_t malloc_zone_pressure_relief(struct _malloc_zone_t* zone, std::size_t goal);
#endif

namespace brass {

namespace detail {
struct LeftBehind {
    LeftBehind* next = nullptr;
};
inline std::atomic<LeftBehind*> left_behind{nullptr};
} // namespace detail

template <typename T>
void leave_behind(T&& value) {
    static_assert(!std::is_lvalue_reference_v<T>, "it is given away");
    struct Holder : detail::LeftBehind {
        explicit Holder(T&& v) : held(std::move(v)) {}
        T held;
    };
    auto* h = new Holder(std::move(value));
    h->next = detail::left_behind.load(std::memory_order_relaxed);
    while (!detail::left_behind.compare_exchange_weak(h->next, h, std::memory_order_release,
                                                      std::memory_order_relaxed)) {
    }
}

// Gives the system back what the C heap keeps of freed memory, at most every
// four seconds. A large build frees gigabytes in blocks that lie between live ones,
// which glibc never returns by itself (and macOS libmalloc keeps dirty in its
// magazines until pressure relief): the process would stay that large for the
// rest of its life.
inline void give_back_freed_memory(bool at_once = false) {
#if defined(__GLIBC__) || defined(__APPLE__)
    static std::atomic<int64_t> next{0};
    const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();
    int64_t due = next.load(std::memory_order_relaxed);
    if (!at_once && now < due) return;
    if (!next.compare_exchange_strong(due, now + 4000, std::memory_order_relaxed)) return;
#if defined(__GLIBC__)
    malloc_trim(0);
#else
    malloc_zone_pressure_relief(nullptr, 0);
#endif
#else
    (void)at_once;
#endif
}

} // namespace brass
