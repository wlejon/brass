// Thread-count policy and evacuation-rate learning for parallel minor
// collections (heap_minor_parallel.cpp).

#include "heap_collection.hpp"
#include "heap_mark_threads.hpp"

#include <algorithm>

namespace brass::gc::detail {

namespace {

// Reserves the block table and the large pages' table so that what this
// collection can promote never moves them: at most every young byte, in
// blocks at least a quarter full (a medium object wastes at most 8 KB of
// one) and in pages one each at most beyond its bytes, plus each thread's
// two regions. False when the frontiers lack that room.
bool reserve_room(HeapState& s, uint64_t young, unsigned threads) {
    const size_t blocks = 2 * young / kBlockBytes + 2 * threads + 4;
    const size_t blocks_left = s.mature_reserve / kBlockBytes - s.blocks.size();
    const size_t pages = 2 * young / kPageBytes + 4;
    const size_t pages_left = s.large_reserve / kPageBytes - s.large_frontier;
    if (blocks_left < blocks || pages_left < pages) return false;
    s.blocks.reserve(s.blocks.size() + blocks);
    s.large_page_head.reserve(s.large_frontier + pages);
    s.large_page_committed.reserve(s.large_frontier + pages);
    return true;
}

// Whether a 32 KB region of the old generation has a dirty card, counted.
size_t dirty_regions(const HeapState& s) {
    const size_t mature = s.blocks.size();
    const size_t large = (static_cast<size_t>(s.large_frontier) * kPageBytes + (size_t{1} << kCardRegionShift) - 1) >>
                         kCardRegionShift;
    const uint8_t* large_regions = s.regions + ((s.large_lo - s.mature_lo) >> kCardRegionShift);
    size_t n = 0;
    for (size_t i = 0; i < mature; ++i) n += s.regions[i] != 0;
    for (size_t i = 0; i < large; ++i) n += large_regions[i] != 0;
    return n;
}

// A dirty region's card work, counted as this much copying: scanning the
// objects on a dirty card costs about what copying a few KB does.
constexpr uint64_t kDirtyRegionBytes = 4 * 1024;
// Pretenured objects created since the last minor collection are scanned (and
// their young referents promoted) in parallel alongside dirty cards.
constexpr uint64_t kPretenuredObjectBytes = 128;
// The pause goal: a minor collection expected to take at least this long on
// one thread copies on several.
constexpr double kParallelMinorMs = 1.0;
// A copy expected to be this large goes on large_minor_thread_count threads:
// long enough (a 16 MB eden two thirds of which survives) that the threads
// past minor_threads shorten it more than waking them costs.
constexpr double kLargeMinorCopyBytes = 4.0 * 1024 * 1024;
// How often a heap whose parallel collections have run slower per byte than
// its serial ones tries one again.
constexpr uint32_t kParallelMinorRetry = 16;
// ...and how much slower: the two rates are near each other on a few threads
// over small flat data, where a parallel collection is still the shorter
// pause on a loaded machine.
constexpr double kParallelMinorLoss = 2.0;

} // namespace

unsigned parallel_minor_threads(GcState& g) {
    HeapState& s = g.s;
    const HeapConfig& c = s.config;
    unsigned most = configured_threads(c.minor_threads);
    if (most <= 1) return 1;
    const uint64_t young = g.eden_used + (g.from_top - s.survivor_lo[g.from]);
    // A long copy on every core (large_minor_thread_count): a thread's
    // copying is bound by the misses on the objects it claims (eden was
    // written on the program's core), not by the others, so more threads cut
    // it about in proportion (bigheap 1 GB, 16 MB eden copying 6.7 MB: p50
    // 1.02 ms on 8 threads, 0.90 on 16). Judged by the copying alone: the
    // card work of a shrunk eden's small minor collections, thousands of
    // cards, is shared well by the usual threads.
    const uint64_t pretenured_bytes = kPretenuredObjectBytes * static_cast<uint64_t>(s.pretenured.size());
    if (static_cast<double>(young) * s.minor_survival + static_cast<double>(pretenured_bytes) >= kLargeMinorCopyBytes) {
        most = std::max(most, large_minor_thread_count(c));
    }
    if (c.parallel_minor == ParallelMinor::Auto) {
        // Parallel only when one thread would pass the pause goal. Shorter
        // collections gain less than parallel copying costs the program
        // after it (measured, the cause not pinned down: probably the
        // helpers' writes, forwarding words in eden and the copies, leave
        // the lines the program touches next in other cores' caches; and
        // their wake-up). bro's gc_pause probe ran 7-12% slower with its
        // 0.4-0.8 ms minors halved on 8 threads. The estimate: the copying
        // expected (the last minor collection's survival rate times what
        // this one collects), the card work, and pretenured promotions, at
        // what serial collections have cost per byte of that (note_serial_evacuation).
        const uint64_t expected = static_cast<uint64_t>(s.minor_survival * static_cast<double>(young));
        const uint64_t extra_work = kDirtyRegionBytes * dirty_regions(s) + pretenured_bytes;
        const uint64_t work = expected + extra_work;
        const double ms = static_cast<double>(work) * s.minor_ns_per_byte / 1e6;
        g.serial_card_bytes = extra_work;
        if (ms < kParallelMinorMs) return 1;
        // And not while the parallel ones have been clearly the slower per
        // byte.
        // Young data that is one long chain (a cache's linked list, a pool's
        // free list) gives the helpers nothing to take: one thread walks it
        // at the parallel path's cost while the rest look for work. pixi's
        // text scene copied 4.8 MB of a 16 MB eden in 3-7 ms on 16 threads,
        // 0.88 ms per MB against 0.36 on one, and its helpers ran as many
        // cycles as the program did. Both rates are measurements of this
        // heap; every kParallelMinorRetry'th such collection is parallel
        // again, to measure what the heap holds now.
        if (s.minor_ns_measured && s.parallel_minor_ns_per_byte > kParallelMinorLoss * s.minor_ns_per_byte &&
            ++s.parallel_minor_passed_over % kParallelMinorRetry != 0) {
            return 1;
        }
    }
    // All of them: a thread of the parallel path is ~25% slower than the
    // serial one (the claims, the gathering, the buffers) and misses more
    // besides, so two threads measured barely faster than one (synth 200 p50
    // 0.54 against 0.55 ms; four 0.37, eight 0.24).
    // The room is for everything this collection can promote: eden's
    // residents too (the objects an earlier evacuation pinned are promoted by
    // the first that does not find them named again), which eden_used leaves
    // out. eden_top covers them.
    const uint64_t promotable = (g.eden_top - s.eden_lo) + (g.from_top - s.survivor_lo[g.from]) +
                                s.gc_to_resident_span;
    if (!reserve_room(s, std::max(young, promotable), most)) return 1;
    return most;
}

void note_serial_evacuation(GcState& g, uint64_t ns) {
    // What it did, not what was expected: a misjudged survival rate is not
    // a cost. Small ones are mostly the roots, whatever their bytes.
    const uint64_t work = g.copied_bytes + g.serial_card_bytes;
    if (!g.learns_cost || work < (uint64_t{256} << 10)) return;
    const double sample = static_cast<double>(ns) / static_cast<double>(work);
    g.s.minor_ns_per_byte = 0.75 * g.s.minor_ns_per_byte + 0.25 * sample;
    g.s.minor_ns_measured = true;
}

void note_parallel_evacuation(GcState& g, uint64_t ns) {
    const uint64_t work = g.copied_bytes + g.serial_card_bytes;
    if (!g.learns_cost || work < (uint64_t{256} << 10)) return;
    const double sample = static_cast<double>(ns) / static_cast<double>(work);
    // The better of the last two: one collection the machine interrupted
    // does not send the next sixteen to one thread, and one good retry
    // brings the parallel ones back.
    HeapState& s = g.s;
    s.parallel_minor_ns_per_byte =
        s.parallel_minor_last_ns_per_byte == 0.0 ? 0.0 : std::min(s.parallel_minor_last_ns_per_byte, sample);
    s.parallel_minor_last_ns_per_byte = sample;
}

} // namespace brass::gc::detail
