#pragma once

// Shared declarations between the parallel minor evacuation coordinator
// (heap_minor_parallel.cpp) and its tracer callbacks
// (heap_minor_parallel_trace.cpp).

#include <brass/core/atomic_ref.hpp>
#include "heap_collection.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#if defined(_MSC_VER)
#define BRASS_PAR_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define BRASS_PAR_NOINLINE __attribute__((noinline))
#else
#define BRASS_PAR_NOINLINE
#endif

namespace brass::gc::detail::par_minor {

inline constexpr size_t kBufferAlign = 64 * kGranuleBytes;  // one word of young start bits
inline constexpr size_t kBufferBytes = 16 * 1024;
inline constexpr size_t kChunk = 128;          // grey entries handed between threads at once
inline constexpr unsigned kShareEvery = 32;    // objects scanned between looks at whether a thread idles
inline constexpr size_t kCardsAtOnce = 16;     // card work pieces a thread takes at once
inline constexpr size_t kPretenuredAtOnce = 64;

// Lines apart: a thread writes its tracer's owner and its counters for every
// object, and two threads' workers allocated side by side would share a cache
// line otherwise (adjacent-line prefetch counted).
inline constexpr size_t kApart = 128;

struct ParMinor;

struct alignas(kApart) Worker {
    ParMinor& pm;
    Tracer tracer;
    // Cached read-only per-collection bounds/tags so par_visit's fast path
    // avoids chasing worker -> pm -> g -> heap -> ref_tags on every slot.
    const uint64_t* ref_tags = nullptr;
    uintptr_t eden_lo = 0;
    size_t eden_span = 0;
    uintptr_t from_lo = 0;
    size_t from_span = 0;
    uintptr_t to_lo = 0;
    size_t to_res_span = 0;
    uintptr_t young_lo = 0;
    size_t young_span = 0;
    bool shade = false;
    bool force_promote = false;
    std::vector<uintptr_t> stack;
    // Copies being scanned as they are made, and the bytes the object taken
    // from the stack may still copy so (kCopyBudget; heap_collect.cpp's
    // drain, minor_visit).
    unsigned copy_depth = 0;
    size_t copy_budget = 0;
    std::vector<WeakEntry> weak;
    std::vector<EphemeronEntry> ephemerons;
    // During a cycle: what this thread shaded, and old owners' weak slots and
    // ephemerons naming old targets, handed to the cycle afterwards.
    std::vector<uintptr_t> shaded;
    std::vector<WeakEntry> cycle_weak;
    std::vector<EphemeronEntry> cycle_ephemerons;
    uintptr_t buffer_cursor = 0;  // the survivor buffer
    uintptr_t buffer_limit = 0;
    BumpRegion small;   // the mature regions it promotes into
    BumpRegion medium;
    uint64_t copied_bytes = 0;
    uint64_t copied_objects = 0;
    uint64_t promoted_bytes = 0;
    uint64_t promoted_objects = 0;
    uint64_t tenured_bytes = 0;
    uintptr_t last_dirty_mature_card = UINTPTR_MAX;
    bool overflow = false;
    uint64_t cards_done_ns = 0;  // when it found the card work all taken (logging only)

    Worker(ParMinor& p, Heap& heap, uintptr_t lo, uintptr_t hi);

    [[nodiscard]] bool is_ref_tag(uint64_t word) const noexcept {
        if (!ref_tags) return true;
        const uint64_t tag = word >> kTagShift;
        return ((ref_tags[tag >> 6] >> (tag & 63)) & 1) != 0;
    }
    [[nodiscard]] bool in_from(uintptr_t a) const noexcept {
        return a - eden_lo < eden_span ||
               a - from_lo < from_span ||
               (a - to_lo < to_res_span &&
                (AtomicRef<uint8_t>(header_of(a)->gc_bits).load(std::memory_order_relaxed) & kGcResident) != 0);
    }
    [[nodiscard]] bool is_young(uintptr_t a) const noexcept { return a - young_lo < young_span; }
};

struct ParMinor {
    // Read by every thread, written only before they start.
    GcState& g;
    HeapState& s;
    std::vector<CardWork> cards;
    const std::vector<uintptr_t>* pretenured = nullptr;
    unsigned threads = 1;  // threads draining (the termination count)
    uintptr_t survivor_end = 0;
    size_t buffer_bytes = kBufferBytes;
    // Blocks and large-object pages that existed when the collection began:
    // an old address past them is an object this collection promoted.
    uint32_t block_bound = 0;
    uint32_t page_bound = 0;
    std::vector<std::unique_ptr<Worker>> workers;
    // Written while they run, each on lines of its own.
    alignas(kApart) std::atomic<size_t> card_next{0};
    alignas(kApart) std::atomic<size_t> pretenured_next{0};
    alignas(kApart) std::atomic<uintptr_t> survivor_top{0};
    // A to-space that residents split (GcState::to_frags) hands out its
    // buffers under a lock instead, fragment by fragment.
    bool fragmented = false;
    alignas(kApart) std::mutex frag_mutex;
    size_t frag_index = 0;
    uintptr_t frag_cursor = 0;  // in to_frags[frag_index]; 0: not yet taken from
    uintptr_t handed_hi = 0;    // the end of the highest buffer handed out
    alignas(kApart) std::atomic<size_t> pool_size{0};
    std::atomic<unsigned> idle{0};
    alignas(kApart) std::mutex pool_mutex;
    std::vector<std::vector<uintptr_t>> pool;
    // The old spaces' allocators, block lists and frontiers.
    alignas(kApart) std::mutex alloc_mutex;

    explicit ParMinor(GcState& state) : g(state), s(state.s) {}
};

inline Worker& worker_of(Tracer& t) noexcept { return *static_cast<Worker*>(t.state()); }

inline void prefetch_read(uintptr_t addr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(reinterpret_cast<const void*>(addr), 0, 3);
#else
    (void)addr;
#endif
}

void dirty(HeapState& s, uintptr_t a) noexcept;
void remember(HeapState& s, uintptr_t owner, const void* slot) noexcept;
void shade_old(Worker& w, uintptr_t a);
bool marked(const ParMinor& pm, uintptr_t a) noexcept;
uintptr_t forward(Worker& w, uintptr_t object, uint8_t b);
uintptr_t live_now(const GcState& g, uintptr_t a) noexcept;

void par_visit(Tracer& t, uint64_t* slot, uint64_t word);
void par_visit_run(Tracer& t, uint64_t* slots, size_t count) noexcept;
void par_weak(Tracer& t, uint64_t* slot, uint64_t cleared);
void par_ephemeron(Tracer& t, uint64_t* key, uint64_t* value, uint64_t cleared_key, uint64_t cleared_value);

} // namespace brass::gc::detail::par_minor
