// A full collection's marking of the old generation: the mark stacks and
// their draining. The cycle around it (roots, slices, the ephemeron fixpoint,
// finishing) is heap_mark_incremental.cpp.
//
// It traces the old generation only (young referents are the minor
// collections'), so marking moves nothing, allocates nothing and writes no
// slot: it sets mark bits (a
// mature object's in its block's side bitmap, a large object's in its header)
// and, as each marked object is scanned, the line marks the sweep reclaims
// by. That makes it safe to spread over several threads: a mark bit is
// claimed with an atomic or, so exactly one thread scans each object.
//
// Each thread keeps its own mark stack. A thread with plenty of work hands a
// chunk to a shared pool whenever another is idle; a thread that runs dry
// takes one; the drain ends when every thread is idle and the pool is empty,
// or when a slice's deadline passes, which leaves the stacks and the pool as
// they are for the next slice. Objects are scanned through a small ring of
// addresses whose headers were prefetched when they entered it, which hides
// most of the cache misses a mark loop otherwise waits on.

#include "heap_mark.hpp"
#include "heap_mark_threads.hpp"

#include <algorithm>
#include <brass/core/atomic_ref.hpp>
#include <cstdio>
#include <thread>

#if defined(_MSC_VER) && !defined(__clang__) && !defined(_M_ARM64)
#include <xmmintrin.h>
#endif

namespace brass::gc::detail {

namespace {

#if defined(_MSC_VER)
#define BRASS_MARK_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define BRASS_MARK_NOINLINE __attribute__((noinline))
#else
#define BRASS_MARK_NOINLINE
#endif

constexpr size_t kChunk = 256;   // mark-stack entries handed between threads at once
constexpr size_t kRing = 16;     // objects prefetched ahead of the one being scanned
constexpr unsigned kShareEvery = 64;
// Work between two looks at the clock in a slice with a deadline: a scanned
// object counts one, plus one per 256 bytes scanned, so a run of large-object
// slices looks about as often (in time) as a run of small objects. A few
// microseconds of marking either way; a look costs tens of nanoseconds.
constexpr size_t kClockEvery = 256;

inline void prefetch(const void* p) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
#if defined(_M_ARM64)
    __prefetch(p);
#else
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0);
#endif
#else
    __builtin_prefetch(p);
#endif
}

MarkWorker& worker_of(Tracer& t) noexcept { return *static_cast<MarkWorker*>(t.state()); }

[[noreturn]] void bad_reference(uintptr_t a) {
    char msg[160];
    std::snprintf(msg, sizeof msg, "a reference to %p names no block in use of the mature space",
                  reinterpret_cast<void*>(a));
    gc_fatal(msg);
}

// Sets `bit` in `word`; true when this call set it.
template <bool Parallel>
bool claim(uint64_t& word, uint64_t bit) noexcept {
    if constexpr (Parallel) {
        AtomicRef<uint64_t> w(word);
        if (w.load(std::memory_order_relaxed) & bit) return false;
        return (w.fetch_or(bit, std::memory_order_relaxed) & bit) == 0;
    } else {
        if (word & bit) return false;
        word |= bit;
        return true;
    }
}

template <bool Parallel>
bool claim_large(uint8_t& bits) noexcept {
    if constexpr (Parallel) {
        AtomicRef<uint8_t> b(bits);
        if (b.load(std::memory_order_relaxed) & kGcLargeMarked) return false;
        return (b.fetch_or(kGcLargeMarked, std::memory_order_relaxed) & kGcLargeMarked) == 0;
    } else {
        if (bits & kGcLargeMarked) return false;
        bits = static_cast<uint8_t>(bits | kGcLargeMarked);
        return true;
    }
}

template <bool Parallel>
void mark_visit(Tracer& t, uint64_t* slot, uint64_t word) {
    (void)slot;
    MarkWorker& w = worker_of(t);
    if (!w.sh.heap.is_reference_tag(word)) return;
    const uintptr_t a = static_cast<uintptr_t>(word & kAddressMask);
    HeapState& s = w.sh.s;
    if (s.in_mature(a)) {
        const uint32_t index = s.block_index(a);
        if (index >= s.blocks.size() || !s.blocks[index]->in_use) bad_reference(a);
        BlockMeta& meta = *s.blocks[index];
        const size_t granule = (a - s.block_base(index)) / kGranuleBytes;
        if (claim<Parallel>(meta.marks[granule >> 6], uint64_t{1} << (granule & 63))) w.stack.push_back(a);
    } else if (s.in_large(a)) {
        if (claim_large<Parallel>(header_of(a)->gc_bits)) w.stack.push_back(a);
    } else if (s.young_in_place) {
        // A cycle's in-place finish: the range covers the young generation
        // too (set_young_range), and a young object is marked in young_marks
        // and scanned like an old one. Nothing young reaches here otherwise.
        const size_t bit = s.young_bit(a);
        if (claim<Parallel>(s.young_marks[bit >> 6], uint64_t{1} << (bit & 63))) w.stack.push_back(a);
    }
}

template <bool Parallel>
inline void handle_mark_run_hit(MarkWorker& w, HeapState& s, const Heap& heap, uint64_t word, uintptr_t a,
                                bool young_in_place) noexcept {
    if (!heap.is_reference_tag(word)) return;
    if (s.in_mature(a)) {
        const uint32_t index = s.block_index(a);
        if (index >= s.blocks.size() || !s.blocks[index]->in_use) bad_reference(a);
        BlockMeta& meta = *s.blocks[index];
        const size_t granule = (a - s.block_base(index)) / kGranuleBytes;
        if (claim<Parallel>(meta.marks[granule >> 6], uint64_t{1} << (granule & 63))) w.stack.push_back(a);
    } else if (s.in_large(a)) {
        if (claim_large<Parallel>(header_of(a)->gc_bits)) w.stack.push_back(a);
    } else if (young_in_place) {
        const size_t bit = s.young_bit(a);
        if (claim<Parallel>(s.young_marks[bit >> 6], uint64_t{1} << (bit & 63))) w.stack.push_back(a);
    }
}

template <bool Parallel>
BRASS_MARK_NOINLINE void mark_visit_run_hit_and_rest(Tracer& t, uint64_t* slots, uint64_t* end,
                                                     uint64_t word, uintptr_t a) noexcept {
    MarkWorker& w = worker_of(t);
    HeapState& s = w.sh.s;
    const Heap& heap = w.sh.heap;
    const uintptr_t lo = t.range_lo();
    const uintptr_t span = t.range_span();
    const bool young_in_place = s.young_in_place;
    handle_mark_run_hit<Parallel>(w, s, heap, word, a, young_in_place);
    for (++slots; slots != end; ++slots) {
        const uint64_t next_word = *slots;
        const uintptr_t next_a = static_cast<uintptr_t>(next_word & kAddressMask);
        if (next_a - lo < span) [[unlikely]] {
            handle_mark_run_hit<Parallel>(w, s, heap, next_word, next_a, young_in_place);
        }
    }
}

template <bool Parallel>
BRASS_MARK_NOINLINE void mark_visit_run_large(Tracer& t, uint64_t* slots, size_t count) noexcept {
    MarkWorker& w = worker_of(t);
    HeapState& s = w.sh.s;
    const Heap& heap = w.sh.heap;
    const uintptr_t lo = t.range_lo();
    const uintptr_t span = t.range_span();
    const bool young_in_place = s.young_in_place;
    visit_run_loop(slots, count, lo, span, [&](uint64_t*, uint64_t word, uintptr_t a) {
        handle_mark_run_hit<Parallel>(w, s, heap, word, a, young_in_place);
    });
}

template <bool Parallel>
void mark_visit_run(Tracer& t, uint64_t* slots, size_t count) noexcept {
    if (count >= 32 && detail::run_filter_avx2) [[unlikely]] {
        mark_visit_run_large<Parallel>(t, slots, count);
        return;
    }
    const uintptr_t lo = t.range_lo();
    const uintptr_t span = t.range_span();
    for (uint64_t* const end = slots + count; slots != end; ++slots) {
        const uint64_t word = *slots;
        const uintptr_t a = static_cast<uintptr_t>(word & kAddressMask);
        if (a - lo < span) [[unlikely]] {
            mark_visit_run_hit_and_rest<Parallel>(t, slots, end, word, a);
            return;
        }
    }
}

void mark_weak(Tracer& t, uint64_t* slot, uint64_t cleared) {
    MarkWorker& w = worker_of(t);
    if (!w.sh.heap.is_reference_tag(*slot)) return;
    w.weak.push_back(WeakEntry{slot, cleared, t.owner(), t.owner_old()});
}

void mark_ephemeron(Tracer& t, uint64_t* key, uint64_t* value, uint64_t cleared_key, uint64_t cleared_value) {
    MarkWorker& w = worker_of(t);
    const uint64_t word = *key;
    const uintptr_t a = static_cast<uintptr_t>(word & kAddressMask);
    const Heap& heap = w.sh.heap;
    // A key that is no reference, or names no old object, cannot die here.
    // A young key counts as alive: the marker leaves the young generation to
    // the minor collections, and the finish's evacuation clears an entry
    // whose young key dies (its owner names a young object, so its card is
    // dirty). Its value is kept for this cycle at worst. At an in-place
    // finish a young key is decided like an old one, by its mark.
    if (a == 0 || !heap.contains(a) || !heap.is_reference_tag(word) || (heap.is_young(a) && !w.sh.s.young_in_place) ||
        is_marked(w.sh.s, a)) {
        t.visit(value);
        return;
    }
    w.ephemerons.push_back(EphemeronEntry{key, value, cleared_key, cleared_value, t.owner(), t.owner_old()});
}

// A scanned object's lines and bytes: recorded when it is scanned rather than
// when it is marked, since its header is in cache only then.
// A young object (an in-place finish) is no part of the old generation's
// live bytes, and has no lines.
template <bool Parallel>
void account(MarkWorker& w, uintptr_t object) noexcept {
    HeapState& s = w.sh.s;
    const bool mature = s.in_mature(object);
    if (!mature && !s.in_large(object)) return;
    const size_t total = kHeaderBytes + header_of(object)->size;
    w.marked_bytes += total;
    ++w.marked_objects;
    if (!mature) return;
    const uint32_t index = s.block_index(object);
    BlockMeta& meta = *s.blocks[index];
    const uintptr_t lo = s.block_base(index);
    const size_t first = (object - kHeaderBytes - lo) / kLineBytes;
    const size_t last = (object - kHeaderBytes + total - 1 - lo) / kLineBytes;
    for (size_t l = first; l <= last; ++l) {
        if constexpr (Parallel) AtomicRef<uint8_t>(meta.line_mark[l]).store(1, std::memory_order_relaxed);
        else meta.line_mark[l] = 1;
    }
}

// Hands part of this thread's stack to the pool when another thread idles. A
// deep stack gives a chunk off its top. A shallow one (a depth-first walk of
// a tree or a list keeps only a handful of entries) gives the bottom half:
// the entries pushed first, which head the largest unexplored subgraphs. It
// does so only while the pool is empty, so shallow stacks do not grind the
// pool's chunks into ever smaller ones.
void share(MarkWorker& w) {
    MarkShared& sh = w.sh;
    if (sh.idle.load(std::memory_order_relaxed) == 0 || w.stack.size() < 2) return;
    std::vector<uintptr_t> chunk;
    if (w.stack.size() >= 2 * kChunk) {
        chunk.assign(w.stack.end() - static_cast<std::ptrdiff_t>(kChunk), w.stack.end());
        w.stack.resize(w.stack.size() - kChunk);
    } else {
        if (sh.pool_size.load(std::memory_order_relaxed) != 0) return;
        const auto half = static_cast<std::ptrdiff_t>(w.stack.size() / 2);
        chunk.assign(w.stack.begin(), w.stack.begin() + half);
        w.stack.erase(w.stack.begin(), w.stack.begin() + half);
    }
    std::lock_guard<std::mutex> lock(sh.mutex);
    sh.pool.push_back(std::move(chunk));
    sh.pool_size.fetch_add(1);
}

bool take(MarkWorker& w) {
    MarkShared& sh = w.sh;
    std::lock_guard<std::mutex> lock(sh.mutex);
    if (sh.pool.empty()) return false;
    std::vector<uintptr_t>& chunk = sh.pool.back();
    w.stack.insert(w.stack.end(), chunk.begin(), chunk.end());
    sh.pool.pop_back();
    sh.pool_size.fetch_sub(1);
    return true;
}

// More work for an idle thread, or false once every thread is idle and the
// pool is empty (nothing can then produce more), or once the slice is out of
// time (what is left stays in the pool and the other stacks).
bool acquire(MarkWorker& w) {
    MarkShared& sh = w.sh;
    if (take(w)) return true;
    sh.idle.fetch_add(1);
    unsigned spins = 0;
    for (;;) {
        if (sh.pool_size.load() > 0) {
            sh.idle.fetch_sub(1);
            if (take(w)) return true;
            sh.idle.fetch_add(1);
            continue;
        }
        if (sh.idle.load() == sh.threads) return false;
        if (sh.stop.load(std::memory_order_relaxed)) return false;
        if (++spins < 64) continue;
        std::this_thread::yield();
    }
}

// A large object is scanned in slices, so its references are claimed by
// several threads rather than one, and a slice with a deadline looks at the
// clock between them: the slices past the first go on the mark stack as
// entries of their own, the object's address with the slice number in the
// top 16 bits (a plain entry's are zero), where sharing spreads them like any
// other work. Only a layout that can scan a byte range is sliced; a Custom
// layout's range function visits, in the slice holding offset 0, what a full
// trace visits outside the payload (object.hpp, TraceRangeFn).
constexpr size_t kSliceBytes = 16 * 1024;
constexpr unsigned kSliceShift = 48;
// An entry whose slice number is this is a dirty card's marked object at an
// in-place finish (push_card_rescans), scanned again although marked and not
// accounted: its first slice for a sliced large object, else all of it.
// A real slice number is at most 65534 (slice_bytes_for).
constexpr size_t kRescanSlice = 0xFFFF;
// A kRescanSlice entry with its low bit set (an object's address never has
// it) is no address but an index into MarkShared::rescan_ranges, shifted up
// one: the dirty range of a large object, scanned again on its own. A store
// into a large array dirties one 512-byte card; rescanning the marker's 16 KB
// slice around it instead made every finish rescan nearly all of an array the
// program writes a few hundred random slots of a frame (bigheap's 3 MB one:
// 394k slots, most of a 1 GB heap's finish).
constexpr uintptr_t kRangeEntry = 1;

size_t slice_bytes_for(size_t size) noexcept {
    // At most 65535 slices, however large the object.
    const size_t floor = (size + 0xFFFE) / 0xFFFF;
    return std::max(kSliceBytes, (floor + kGranuleBytes - 1) & ~(kGranuleBytes - 1));
}

bool sliceable(const LayoutDescriptor& d) noexcept {
    return d.kind == LayoutKind::Words || d.kind == LayoutKind::Mask ||
           (d.kind == LayoutKind::Custom && d.trace_range != nullptr);
}

// Scans one mark-stack entry; returns the payload bytes it scanned.
template <bool Parallel>
size_t scan_entry(MarkWorker& w, uintptr_t entry) {
    const uintptr_t o = entry & kAddressMask;
    const size_t slice = entry >> kSliceShift;
    if (slice == kRescanSlice && (o & kRangeEntry) != 0) {
        const CardWork& r = w.sh.rescan_ranges[o >> 1];
        scan_object_range(w.tracer, r.object, r.begin, r.end);
        return r.end - r.begin;
    }
    const size_t size = header_of(o)->size;
    if (slice != 0) {
        if (slice == kRescanSlice) {
            if (size <= kSliceBytes || !sliceable(layout_descriptor(header_of(o)->layout))) {
                scan_object(w.tracer, o, true);
                return size;
            }
            const size_t bytes = std::min(size, slice_bytes_for(size));
            scan_object_range(w.tracer, o, 0, bytes);
            return bytes;
        }
        const size_t bytes = slice_bytes_for(size);
        const size_t begin = slice * bytes;
        const size_t end = std::min(size, begin + bytes);
        scan_object_range(w.tracer, o, begin, end);
        return end - begin;
    }
    account<Parallel>(w, o);
    if (size <= kSliceBytes || !sliceable(layout_descriptor(header_of(o)->layout))) {
        // Young only at an in-place finish: a young owner then.
        scan_object(w.tracer, o, !w.sh.heap.is_young(o));
        return size;
    }
    const size_t bytes = slice_bytes_for(size);
    const size_t slices = (size + bytes - 1) / bytes;
    for (size_t i = slices - 1; i >= 1; --i) w.stack.push_back(o | (static_cast<uintptr_t>(i) << kSliceShift));
    scan_object_range(w.tracer, o, 0, bytes);
    return bytes;
}

// Timed: the slice has a deadline (a full collection's slice has none, and
// its loop carries no clock bookkeeping at all).
template <bool Parallel, bool Timed>
void drain(MarkWorker& w) {
    MarkShared& sh = w.sh;
    uintptr_t ring[kRing];
    size_t head = 0;
    size_t count = 0;
    unsigned since_share = 0;
    [[maybe_unused]] size_t work = 0;
    for (;;) {
        while (count < kRing && !w.stack.empty()) {
            const uintptr_t o = w.stack.back();
            w.stack.pop_back();
            if ((o & kRangeEntry) == 0) prefetch(reinterpret_cast<const void*>((o & kAddressMask) - kHeaderBytes));
            ring[(head + count) % kRing] = o;
            ++count;
        }
        if (count == 0) {
            if constexpr (Parallel) {
                if (acquire(w)) continue;
            }
            return;
        }
        const uintptr_t o = ring[head];
        head = (head + 1) % kRing;
        --count;
        [[maybe_unused]] const size_t scanned = scan_entry<Parallel>(w, o);
        if constexpr (Parallel) {
            if (++since_share >= kShareEvery) {
                since_share = 0;
                share(w);
            }
        }
        if constexpr (Timed) {
            work += 1 + scanned / 256;
            if (work >= kClockEvery) {
                work = 0;
                if (sh.stop.load(std::memory_order_relaxed) || gc_now_ns() >= sh.deadline) {
                    sh.stop.store(true, std::memory_order_relaxed);
                    // The prefetched entries are not scanned yet: back to the stack.
                    for (size_t i = 0; i < count; ++i) w.stack.push_back(ring[(head + i) % kRing]);
                    return;
                }
            }
        }
    }
}

// The whole of a stack, into the pool as one chunk.
void pool_stack(MarkShared& sh, MarkWorker& w) {
    if (w.stack.empty()) return;
    sh.pool.push_back(std::move(w.stack));
    sh.pool_size.fetch_add(1);
    w.stack = {};
}

bool grey_empty(const MarkShared& sh, const MarkWorkers& workers) noexcept {
    if (sh.pool_size.load() != 0) return false;
    for (const auto& w : workers) {
        if (!w->stack.empty()) return false;
    }
    return true;
}

} // namespace

bool is_marked(const HeapState& s, uintptr_t a) noexcept {
    if (s.in_mature(a)) {
        const uint32_t index = s.block_index(a);
        if (index >= s.blocks.size()) return true;
        BlockMeta& meta = *s.blocks[index];
        const size_t granule = (a - s.block_base(index)) / kGranuleBytes;
        const uint64_t word = AtomicRef<uint64_t>(meta.marks[granule >> 6]).load(std::memory_order_relaxed);
        return ((word >> (granule & 63)) & 1) != 0;
    }
    if (s.in_large(a)) {
        const uint8_t bits = AtomicRef<uint8_t>(header_of(a)->gc_bits).load(std::memory_order_relaxed);
        return (bits & kGcLargeMarked) != 0;
    }
    if (s.young_in_place && s.heap.is_young(a)) {
        const size_t bit = s.young_bit(a);
        const uint64_t word =
            AtomicRef<uint64_t>(const_cast<uint64_t&>(s.young_marks[bit >> 6])).load(std::memory_order_relaxed);
        return ((word >> (bit & 63)) & 1) != 0;
    }
    return true;
}

namespace {

struct HelperDrain {
    MarkWorkers* workers;
    bool timed;
};

void helper_drain(void* context, unsigned helper) {
    const HelperDrain& d = *static_cast<const HelperDrain*>(context);
    MarkWorker& w = *(*d.workers)[helper + 1];
    if (d.timed) drain<true, true>(w);
    else drain<true, false>(w);
}

// mark_drain on the heap's parked helpers (heap_mark_threads.hpp): worker i
// on helper i - 1, the first on the calling thread.
bool drain_on_helpers(MarkShared& sh, MarkWorkers& workers, bool timed) {
    MarkThreads& helpers = heap_helpers(sh.s);
    const unsigned wanted = static_cast<unsigned>(workers.size() - 1);
    const unsigned have = std::min(helpers.ensure(wanted), wanted);
    // A worker with no helper would not run; what an earlier slice left on
    // its stack goes to the pool for the others. The termination count is
    // set before any helper runs.
    for (size_t i = have + 1; i < workers.size(); ++i) pool_stack(sh, *workers[i]);
    sh.threads = have + 1;
    HelperDrain d{&workers, timed};
    helpers.run(have, &helper_drain, &d);
    if (timed) drain<true, true>(*workers[0]);
    else drain<true, false>(*workers[0]);
    helpers.wait();
    return grey_empty(sh, workers);
}

} // namespace

unsigned mark_thread_count(const HeapState& s) {
    if (s.heap.old_used_bytes() < s.config.parallel_mark_bytes) return 1;
    return std::max(configured_threads(s.config.mark_threads), 1u);
}

MarkWorkers make_mark_workers(MarkShared& sh, unsigned threads) {
    const bool parallel = threads > 1;
    const uintptr_t lo = sh.s.mature_lo;
    const uintptr_t hi = sh.s.large_lo + sh.s.large_reserve;
    MarkWorkers workers;
    for (unsigned i = 0; i < threads; ++i) {
        workers.push_back(std::make_unique<MarkWorker>(sh, sh.heap, lo, hi,
                                                       parallel ? &mark_visit<true> : &mark_visit<false>,
                                                       &mark_weak, &mark_ephemeron,
                                                       parallel ? &mark_visit_run<true> : &mark_visit_run<false>));
    }
    workers[0]->stack.reserve(4096);
    return workers;
}

void set_young_range(MarkShared& sh, MarkWorkers& workers, bool young) {
    const uintptr_t lo = young ? sh.s.base : sh.s.mature_lo;
    const uintptr_t hi = sh.s.large_lo + sh.s.large_reserve;
    for (auto& w : workers) w->tracer.set_range(lo, hi);
}

size_t grey_count(const MarkShared& sh, const MarkWorkers& workers) {
    size_t n = 0;
    for (const auto& w : workers) n += w->stack.size();
    for (const std::vector<uintptr_t>& chunk : sh.pool) n += chunk.size();
    return n;
}

size_t push_card_rescans(MarkWorkers& workers, const std::vector<CardWork>& work) {
    // Dealt out in runs, so each thread starts with work of its own and the
    // entries of one card stay together.
    constexpr size_t kRun = 64;
    size_t pushed = 0;
    auto push = [&](uintptr_t entry) {
        workers[(pushed++ / kRun) % workers.size()]->stack.push_back(entry);
    };
    const uintptr_t rescan = static_cast<uintptr_t>(kRescanSlice) << kSliceShift;
    // A large object's pieces follow one another (gather_card_work), so the
    // last entry pushed for it says what is already covered.
    uintptr_t last_object = 0;
    size_t last_slice = 0;
    // Only the marked owners. An unmarked one is dead, or the drain reaches
    // it later and scans all of it, with the young range in place: either
    // way a rescan adds nothing for it, and for a dead one it marked what its
    // slots name, which then floated a cycle (bronze's eval_gc_cycle_test
    // kept a dead dynamic module). A marked one may be black, scanned before
    // a young or unbarriered old value was stored behind the card, so it is
    // scanned again. Everything this cycle shaded, allocated old or promoted
    // is marked by now; the marks are this cycle's alone (the last sweep was
    // completed at its start).
    MarkShared& sh = workers[0]->sh;
    const HeapState& s = sh.s;
    sh.rescan_ranges.clear();
    for (const CardWork& c : work) {
        if (c.starts != 0) {
            uint64_t starts = c.starts;
            while (starts) {
                const unsigned bit = ctz64(starts);
                starts &= starts - 1;
                const uintptr_t object = c.object + bit * kGranuleBytes;
                if (is_marked(s, object)) push(object | rescan);
            }
            continue;
        }
        if (!is_marked(s, c.object)) continue;
        const size_t size = header_of(c.object)->size;
        const bool sliced = size > kSliceBytes && sliceable(layout_descriptor(header_of(c.object)->layout));
        if (sliced && !(c.begin == 0 && c.end == size)) {
            // Its dirty range alone (kRangeEntry). gather_card_work cut it
            // into pieces of at most kCardWorkSliceBytes, so the threads
            // share a long one; the whole of an object is still its slices.
            sh.rescan_ranges.push_back(c);
            push(rescan | ((sh.rescan_ranges.size() - 1) << 1) | kRangeEntry);
            continue;
        }
        if (!sliced) {
            // One entry scans all of it, whatever its dirty ranges.
            if (c.object != last_object) push(c.object | rescan);
            last_object = c.object;
            last_slice = SIZE_MAX;
            continue;
        }
        // All of it, as the marker's slices of it.
        const size_t bytes = slice_bytes_for(size);
        for (size_t i = c.begin / bytes; i * bytes < c.end; ++i) {
            if (c.object == last_object && i <= last_slice) continue;
            last_object = c.object;
            last_slice = i;
            push(i == 0 ? (c.object | rescan) : (c.object | (static_cast<uintptr_t>(i) << kSliceShift)));
        }
    }
    return pushed;
}

bool mark_drain(MarkShared& sh, MarkWorkers& workers, unsigned run) {
    sh.stop.store(false);
    sh.idle.store(0);
    const bool timed = sh.deadline != kNoDeadline;
    MarkWorker& main = *workers[0];
    if (run <= 1 || workers.size() == 1) {
        // One thread: the other stacks and the pool (a parallel slice's
        // leftovers) are drained through the first. Its claims stay atomic
        // when the workers were made for several threads, which is only
        // slower, and line marks need no atomics with no other thread.
        for (size_t i = 1; i < workers.size(); ++i) {
            std::vector<uintptr_t>& st = workers[i]->stack;
            main.stack.insert(main.stack.end(), st.begin(), st.end());
            st.clear();
        }
        for (std::vector<uintptr_t>& chunk : sh.pool) main.stack.insert(main.stack.end(), chunk.begin(), chunk.end());
        sh.pool.clear();
        sh.pool_size.store(0);
        sh.threads = 1;
        if (timed) drain<false, true>(main);
        else drain<false, false>(main);
        return grey_empty(sh, workers);
    }
    return drain_on_helpers(sh, workers, timed);
}

} // namespace brass::gc::detail
