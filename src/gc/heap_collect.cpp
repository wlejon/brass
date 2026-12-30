// The two collections.
//
// Minor: every young object reachable from the roots and from the dirty cards
// of the old generation is copied, into the other survivor space while it is
// younger than the tenure age and into the old generation after; the young
// spaces are then empty but for the survivors. Its cost is the roots, the
// dirty cards and the survivors, whatever the old generation's size. A large
// one runs on several threads (heap_minor_parallel.cpp), deciding the same.
//
// Full, in three phases. First the young generation is emptied: an
// evacuation exactly like a minor collection's, promoting every survivor
// (whatever a dirty card of a dead old object keeps alive is promoted too,
// and swept below with it). Then every reachable old object is marked in
// place (heap_mark.cpp: mature objects in the blocks' side bitmaps and their
// lines, large objects in their header), on several threads when the old
// generation is large, since nothing moves or is allocated while it runs.
// Last, weak slots, ephemerons and finalizers are settled, the hooks run, and
// the old generation is swept: unmarked objects' lines and pages are
// reclaimed without moving anything. The three run as a marking cycle
// (heap_mark_incremental.cpp: start, slices, finish), back to back here, or
// as separate calls through Heap::start_marking and the rest, with the
// mutator and minor collections running between them; then the young
// generation is not emptied at all but marked where it is at the finish, and
// while the cycle is open a minor collection shades every old object it reaches or
// promotes (GcState::shade).
//
// Every phase traces through a Tracer with a mode-specific slow path, and
// each settles weak slots, ephemerons and finalizers the same way
// (heap_weak.cpp).

#include "heap_collection.hpp"

#include <brass/core/atomic_ref.hpp>
#include <brass/gc/fiber.hpp>
#include <brass/gc/native_frames.hpp>
#include <brass/gc/runtime_gc.hpp>
#include <brass/runtime/coroutine.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <optional>

namespace brass::gc::detail {

namespace {

#if defined(_MSC_VER)
#define BRASS_COLLECT_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define BRASS_COLLECT_NOINLINE __attribute__((noinline))
#else
#define BRASS_COLLECT_NOINLINE
#endif

constexpr uint8_t kPoisonByte = 0xDB;

GcState& gc_state(Tracer& t) noexcept { return *static_cast<GcState*>(t.state()); }

inline void copy_small_aligned(void* dst, const void* src, size_t bytes) noexcept {
    if (bytes <= 128) [[likely]] {
        auto* d = static_cast<uint64_t*>(dst);
        const auto* s = static_cast<const uint64_t*>(src);
        for (size_t i = 0, n = bytes >> 3; i < n; ++i) d[i] = s[i];
        return;
    }
    std::memcpy(dst, src, bytes);
}

// ---- the young generation's evacuation (minor, and a full's first phase) ----

// `total` bytes of the to-space's fragments for a survivor copy, or 0 when
// they have no room left. One object that does not fit the fragment the
// copying is in moves it on to the next (the space is one fragment unless
// residents split it).
uintptr_t to_space_allocate(GcState& g, size_t total) {
    while (g.to_limit - g.to_cursor < total) {
        if (g.to_frag + 1 >= g.to_frags.size()) return 0;
        ++g.to_frag;
        g.to_cursor = g.to_frags[g.to_frag].lo;
        g.to_limit = g.to_frags[g.to_frag].hi;
    }
    const uintptr_t at = g.to_cursor;
    g.to_cursor += total;
    g.to_copied_hi = g.to_cursor;
    return at;
}

// Copies fresh young object `object` (not forwarded, not pinned) out of the
// evacuated space and leaves its forwarding address. The copy is not on the
// grey stack: the caller scans it at once or pushes it.
uintptr_t evacuate_young(GcState& g, uintptr_t object) {
    HeapState& s = g.s;
    ObjectHeader* h = header_of(object);
    const size_t total = kHeaderBytes + h->size;
    const unsigned age = std::min<unsigned>(h->age() + 1u, 7u);
    const bool young_enough = age < g.tenure_age;
    uint64_t* memento = nullptr;
    if (g.memento_layout != kNoMemento) [[unlikely]] {
        memento = memento_counter(g, g.memento_layout, object, total);
    }
    const size_t room = memento ? total + kMementoBytes : total;
    uintptr_t dest = young_enough ? to_space_allocate(g, room) : 0;
    bool promoted = false;
    if (dest == 0) {
        if (young_enough) g.survivor_overflow = true;
        dest = s.old_allocate(total);
        if (dest == 0) gc_fatal("the old generation's reservation is exhausted while promoting a young object");
        promoted = true;
    }
    copy_small_aligned(reinterpret_cast<void*>(dest), h, total);
    if (memento) [[unlikely]] {
        if (promoted) {
            AtomicRef<uint64_t>(*memento).fetch_add(1, std::memory_order_relaxed);
        } else {
            copy_small_aligned(reinterpret_cast<void*>(dest + total),
                               reinterpret_cast<const void*>(object - kHeaderBytes + total), kMementoBytes);
            reinterpret_cast<ObjectHeader*>(dest + total)->gc_bits = 0;
            s.set_young_start(dest + total + kHeaderBytes);
        }
    }
    auto* nh = reinterpret_cast<ObjectHeader*>(dest);
    uint8_t bits = static_cast<uint8_t>(h->gc_bits & ~(kGcForwarded | kGcAgeMask | kGcResident));
    if (!promoted) bits = static_cast<uint8_t>(bits | (age << kGcAgeShift));
    nh->gc_bits = bits;
    const uintptr_t moved = dest + kHeaderBytes;
    if (promoted) {
        // Promoted into the large-object space where a pending sweep has yet
        // to walk: marked, so the walk keeps it (HeapState::note_large_allocated).
        s.note_large_allocated(dest);
        // Promoted during a marking cycle: marked as it is copied, and grey,
        // not black. This collection's scan of it shades its old referents,
        // but through a Minor tracer, and a host's trace function may visit
        // more for a full collection's (a prototype held through an off-heap
        // shape): the marker scans it again as a full collection would.
        if (g.shade) shade(s, moved);
        g.promoted_bytes += total;
        ++g.promoted_objects;
        s.old_allocated_since_full += total;
        if (!s.in_eden(object)) g.tenured_bytes += total;
    } else {
        s.set_young_start(moved);
    }
    g.copied_bytes += total;
    ++g.copied_objects;
    h->gc_bits = static_cast<uint8_t>(h->gc_bits | kGcForwarded);
    *reinterpret_cast<uintptr_t*>(object) = moved;
    ++s.relocation_epoch;
    return moved;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void minor_evacuate_and_scan(Tracer& t, GcState& g, uint64_t* slot, uint64_t word, uintptr_t a) {
    const uintptr_t now = evacuate_young(g, a);
    *slot = (word & ~kAddressMask) | now;
    const ObjectHeader* nh = header_of(now);
    if (layout_descriptor(nh->layout).kind != LayoutKind::Leaf) {
        // A copy made just now is scanned at once, before the next slot
        // of the object that named it, instead of waiting on the grey
        // stack: what an object names is copied right after it, depth
        // first, so an object and the parts it was made with (an array's
        // elements, a slot block, small objects in its fields) stay
        // together, in the order a program walks them. Each object taken
        // from the grey stack may copy kCopyBudget bytes so (its copies
        // and theirs); past that, or deeper than kCopyDepth, copies wait
        // on the grey stack. Roots and cards have no budget. The bound
        // keeps the work a parallel copy cannot share (a scan in
        // progress) about one object's parts.
        const size_t total = kHeaderBytes + nh->size;
        if (total <= g.copy_budget && g.copy_depth < kCopyDepth) {
            const uintptr_t owner = t.owner();
            const bool owner_old = t.owner_old();
            g.copy_budget -= total;
            ++g.copy_depth;
            scan_object(t, now, g.heap.is_old(now));
            --g.copy_depth;
            t.set_owner(owner, owner_old);
        } else {
            g.gray.push_back(now);
        }
    }
    if (t.owner_old() && g.heap.is_young(now)) g.s.remember_slot(t.owner(), slot);
}

void minor_visit(Tracer& t, uint64_t* slot, uint64_t word) {
    GcState& g = gc_state(t);
    if (!g.heap.is_reference_tag(word)) return;
    const uintptr_t a = static_cast<uintptr_t>(word & kAddressMask);
    if (g.in_from(a)) {
        const ObjectHeader* h = header_of(a);
        if (h->forwarded()) {
            const uintptr_t now = *reinterpret_cast<const uintptr_t*>(a);
            *slot = (word & ~kAddressMask) | now;
            if (t.owner_old() && g.heap.is_young(now)) g.s.remember_slot(t.owner(), slot);
            return;
        }
        if ((h->gc_bits & kGcPinned) == 0) {
            minor_evacuate_and_scan(t, g, slot, word, a);
            return;
        }
        // Pinned by this evacuation (pin_stack_objects): it stays, and was
        // made grey when it was pinned.
        if (t.owner_old() && g.heap.is_young(a)) g.s.remember_slot(t.owner(), slot);
        return;
    }
    if (g.shade && !g.heap.is_young(a)) {
        // While a cycle is open the range is the heap, and an old object an
        // old one names is shaded: a dirty card's slot (an unbarriered store
        // into an object allocated in the cycle, or a bulk copy), which this
        // collection cleans and the finish then no longer sees, and a
        // promoted object's. What a root or a young object names is not:
        // the finish visits every root again and scans every live young
        // object, so it reaches what they still hold then. Shading it
        // here would keep alive what they held only for a moment (a
        // WeakRef's target on the kept-objects list until the job's end,
        // say), and with a cycle open most of the time, in every cycle.
        if (t.owner_old()) shade(g.s, a);
        return;
    }
    if (t.owner_old() && g.heap.is_young(a)) g.s.remember_slot(t.owner(), slot);
}

inline void handle_minor_run_hit(Tracer& t, GcState& g, const Heap& heap, uint64_t* slot, uint64_t word,
                                 uintptr_t a, uintptr_t owner, bool owner_old, bool shade_on) noexcept {
    if (!heap.is_reference_tag(word)) return;
    if (g.in_from(a)) {
        const ObjectHeader* h = header_of(a);
        if (h->forwarded()) {
            const uintptr_t now = *reinterpret_cast<const uintptr_t*>(a);
            *slot = (word & ~kAddressMask) | now;
            if (owner_old && heap.is_young(now)) g.s.remember_slot(owner, slot);
            return;
        }
        if ((h->gc_bits & kGcPinned) == 0) {
            minor_evacuate_and_scan(t, g, slot, word, a);
            return;
        }
        if (owner_old && heap.is_young(a)) g.s.remember_slot(owner, slot);
        return;
    }
    if (shade_on && !heap.is_young(a)) {
        if (owner_old) shade(g.s, a);
        return;
    }
    if (owner_old && heap.is_young(a)) g.s.remember_slot(owner, slot);
}

BRASS_COLLECT_NOINLINE void minor_visit_run_hit_and_rest(Tracer& t, uint64_t* slots, uint64_t* end,
                                                         uint64_t word, uintptr_t a) noexcept {
    GcState& g = gc_state(t);
    const uintptr_t lo = t.range_lo();
    const uintptr_t span = t.range_span();
    const bool owner_old = t.owner_old();
    const uintptr_t owner = t.owner();
    const bool shade_on = g.shade;
    const Heap& heap = g.heap;
    handle_minor_run_hit(t, g, heap, slots, word, a, owner, owner_old, shade_on);
    for (++slots; slots != end; ++slots) {
        const uint64_t next_word = *slots;
        const uintptr_t next_a = static_cast<uintptr_t>(next_word & kAddressMask);
        if (next_a - lo < span) [[unlikely]] {
            handle_minor_run_hit(t, g, heap, slots, next_word, next_a, owner, owner_old, shade_on);
        }
    }
}

BRASS_COLLECT_NOINLINE void minor_visit_run_large(Tracer& t, uint64_t* slots, size_t count) noexcept {
    GcState& g = gc_state(t);
    const uintptr_t lo = t.range_lo();
    const uintptr_t span = t.range_span();
    const bool owner_old = t.owner_old();
    const uintptr_t owner = t.owner();
    const bool shade_on = g.shade;
    const Heap& heap = g.heap;
    visit_run_loop(slots, count, lo, span, [&](uint64_t* slot, uint64_t word, uintptr_t a) {
        handle_minor_run_hit(t, g, heap, slot, word, a, owner, owner_old, shade_on);
    });
}

void minor_visit_run(Tracer& t, uint64_t* slots, size_t count) noexcept {
    if (count >= 32 && detail::run_filter_avx2) [[unlikely]] {
        minor_visit_run_large(t, slots, count);
        return;
    }
    const uintptr_t lo = t.range_lo();
    const uintptr_t span = t.range_span();
    for (uint64_t* const end = slots + count; slots != end; ++slots) {
        const uint64_t word = *slots;
        const uintptr_t a = static_cast<uintptr_t>(word & kAddressMask);
        if (a - lo < span) [[unlikely]] {
            minor_visit_run_hit_and_rest(t, slots, end, word, a);
            return;
        }
    }
}

void drain(Tracer& t, GcState& g) {
    while (!g.gray.empty()) {
        const uintptr_t object = g.gray.back();
        g.gray.pop_back();
        g.copy_budget = kCopyBudget;
        scan_object(t, object, g.heap.is_old(object));
    }
    g.copy_budget = 0;
}

// PRETENURING (docs/gc_contract.md 2.14, heap_pretenure.cpp): what the
// objects allocated old since the last collection hold is promoted without a
// stay in the survivor space, with what that holds in turn as far as one object's
// copy budget (kCopyBudget, kCopyDepth) reaches. A site is pretenured because
// its objects live long, and the parts one is made with (an array, its
// strings, a vector) mostly live as long as it does: aged through the
// survivor space, they would be copied twice to end up old anyway. Past the
// budget the copies wait on the grey stack (g.gray), and what they hold ages
// as any other (a long-lived object may hold a working set that turns over:
// promoted, that would be old garbage). Before the evacuation proper, on this
// thread; their cards are dirty, so the card scan sees the promoted slots
// again, and finds them old. Everything this pass copies is promoted: the
// grey copies, and the ephemerons it met (g.ephemerons), are the evacuation
// proper's first work, serial or parallel (evacuate_parallel), so that
// nothing is in the survivor space before it starts, where the parallel
// copying hands out the space from its start.
void promote_pretenured(GcState& young) {
    HeapState& s = young.s;
    if (s.pretenured.empty()) return;
    const uintptr_t lo = young.heap.young_base();
    const size_t span = young.heap.young_span();
    Tracer t(young.heap, Tracer::Purpose::Minor, lo, lo + span, &minor_visit, &weak_visit, &ephemeron_visit,
             &young, &minor_visit_run);
    if (young.shade) {
        t.enable_shade_split(lo, lo + span, young.heap.reservation_base(),
                             young.heap.reservation_base() + young.heap.reservation_bytes());
    }
    const unsigned age = young.tenure_age;
    young.tenure_age = 1;
    for (const uintptr_t object : s.pretenured) {
        young.copy_budget = kCopyBudget;
        scan_object(t, object, true);
    }
    young.tenure_age = age;
    young.copy_budget = 0;  // roots and cards have none
    s.pretenured.clear();
}

// Copies every young object the roots and the dirty cards reach, and settles
// the weak slots and ephemerons that name young objects. `young` is a Minor
// state; its phases are timed into `clock`'s collection.
void evacuate(GcState& young, PhaseClock& clock) {
    HeapState& s = young.s;
    // What the stacks name stays where it is, and is a root (its slots are
    // updated like any other's): before anything is copied, so no slot is
    // ever rewritten to a copy of it.
    pin_stack_objects(young);
    // Large enough to pay for the helpers: pretenuring and the evacuation run
    // on several threads (heap_minor_parallel.cpp).
    const unsigned threads = parallel_minor_threads(young);
    if (threads > 1) {
        evacuate_parallel(young, clock, threads);
        return;
    }
    const uint64_t began = gc_now_ns();
    promote_pretenured(young);
    // Shading, old references reach minor_visit too: the range is the heap.
    const uintptr_t lo = young.heap.young_base();
    const size_t span = young.heap.young_span();
    Tracer t(young.heap, Tracer::Purpose::Minor, lo, lo + span, &minor_visit, &weak_visit, &ephemeron_visit,
             &young, &minor_visit_run);
    if (young.shade) {
        t.enable_shade_split(lo, lo + span, young.heap.reservation_base(),
                             young.heap.reservation_base() + young.heap.reservation_bytes());
    }
    young.gray.insert(young.gray.end(), s.pinned.begin(), s.pinned.end());
    visit_roots(s, t);
    clock.lap(kPhaseRoots);
    scan_dirty_cards(t, young);
    clock.lap(kPhaseCards);
    trace_to_fixpoint(t, young);
    clock.lap(kPhaseTrace);
    settle_weakness(young);
    clock.lap(kPhaseWeak);
    note_serial_evacuation(young, gc_now_ns() - began);
}

void run_hooks(GcState& g) {
    HeapState& s = g.s;
    for (size_t i = 0; i < s.hooks.size(); ++i) s.hooks[i].hook(g.heap, g.kind);
}

void clean_all_cards(HeapState& s) {
    const size_t page = os_page_bytes();
    for (size_t p = 0; p < s.card_pages_committed.size(); ++p) {
        if (s.card_pages_committed[p]) std::memset(s.cards + p * page, kCardClean, page);
    }
    std::fill(s.region_bytes.begin(), s.region_bytes.end(), uint8_t{0});
}

// After an in-place finish's marking: the cards of every large object it
// left unmarked, which the sweep frees (every large object is marked or dead
// then: a pending sweep was completed at the cycle's start).
void clean_dead_large_cards(HeapState& s) {
    constexpr size_t kCardsPerPage = kPageBytes / kCardBytes;
    for (const auto& [head, pages] : s.large_objects) {
        const uintptr_t object = s.large_object_at(head);
        if (header_of(object)->gc_bits & kGcLargeMarked) continue;
        std::memset(s.card_of(object - kHeaderBytes), kCardClean, static_cast<size_t>(pages) * kCardsPerPage);
    }
}

// The start bits of the young objects in [lo, hi) after an in-place finish:
// the ones it marked, and no others. A dead one is named by nothing
// reachable, and a lookup by address (containing_object) must not find it,
// since its old referents may be swept. Every marked address is an object's
// start, so the marks are the start bits whether or not eden's were synced
// (HeapState::sync_eden_starts), and the dead objects above the sync point
// are never walked: eden counts as synced to the allocation top, `top`.
void drop_dead_young_starts(HeapState& s, uintptr_t lo, uintptr_t hi, uintptr_t top) {
    if (hi <= lo) return;
    const size_t first = s.young_bit(lo) >> 6;
    const size_t last = std::min((s.young_bit(hi) + 63) >> 6, s.young_starts.size());
    std::copy(s.young_marks.begin() + static_cast<std::ptrdiff_t>(first),
              s.young_marks.begin() + static_cast<std::ptrdiff_t>(last),
              s.young_starts.begin() + static_cast<std::ptrdiff_t>(first));
    if (s.in_eden(lo) && top > s.eden_synced) {
        s.eden_synced = top;
        s.eden_sync_frag = s.eden_frag;
    }
}

// The evacuated spaces' bytes but the pinned objects'.
void poison_evacuated(HeapState& s, const GcState& g) {
    if (!s.poison) return;
    auto poison = [&s](uintptr_t lo, uintptr_t hi) {
        uintptr_t at = lo;
        for (const uintptr_t p : s.pinned) {
            if (p < lo || p >= hi) continue;
            std::memset(reinterpret_cast<void*>(at), kPoisonByte, p - kHeaderBytes - at);
            at = p + header_of(p)->size;
        }
        if (hi > at) std::memset(reinterpret_cast<void*>(at), kPoisonByte, hi - at);
    };
    poison(s.eden_lo, g.eden_top);
    poison(s.survivor_lo[g.from], g.from_top);
}

} // namespace

void setup_to_space(GcState& g) {
    HeapState& s = g.s;
    const uintptr_t lo = s.survivor_lo[g.to];
    const uintptr_t end = lo + s.survivor_bytes;
    g.to_frags.clear();
    uintptr_t at = lo;
    for (const uintptr_t r : s.residents) {
        if (!s.in_survivor(g.to, r)) continue;
        if (r - kHeaderBytes > at) g.to_frags.push_back(YoungFragment{at, r - kHeaderBytes});
        at = r + header_of(r)->size;
    }
    if (at == lo && s.survivor_top[g.to] != lo) {
        gc_fatal("the to-space holds objects no evacuation left there");
    }
    if (end > at || g.to_frags.empty()) g.to_frags.push_back(YoungFragment{at, end});
    s.gc_to_resident_span = at - lo;
    g.to_frag = 0;
    g.to_cursor = g.to_frags[0].lo;
    g.to_limit = g.to_frags[0].hi;
    g.to_copied_hi = lo;
}

void reclaim_young(GcState& g) {
    HeapState& s = g.s;
    poison_evacuated(s, g);
    s.clear_young_starts(s.eden_lo, g.eden_top);
    s.clear_young_starts(s.survivor_lo[g.from], g.from_top);
    // The residents an earlier evacuation left in the to-space and this one
    // did not pin again were copied, or are dead: no longer objects there.
    for (const uintptr_t r : s.residents) {
        if (s.in_survivor(g.to, r) && (header_of(r)->gc_bits & kGcPinned) == 0) s.clear_young_start(r);
    }
    // The pinned objects are the residents from here: in place, with their
    // start bits, unpinned (kGcPinned on a young object is this evacuation's).
    s.residents.clear();
    uintptr_t from_hi = s.survivor_lo[g.from];
    uintptr_t to_hi = s.survivor_lo[g.to];
    for (const uintptr_t p : s.pinned) {
        ObjectHeader* h = header_of(p);
        h->gc_bits = static_cast<uint8_t>((h->gc_bits & ~kGcPinned) | kGcResident);
        s.set_young_start(p);
        s.residents.push_back(p);
        const uintptr_t end = p + h->size;
        if (s.in_eden(p)) continue;
        if (s.in_survivor(g.from, p)) from_hi = end;
        else to_hi = std::max(to_hi, end);
    }
    s.pinned.clear();
    s.build_eden_fragments();
    // The survivor spaces' tops cover their objects: the copies and the
    // residents in the to-space, the residents alone in the from-space. What
    // lies below a top and is no copy is slack the adaptive eden's survival
    // sample leaves out (a parallel collection's unused buffer ends, the
    // fragments' ends, the residents, which nobody copied).
    s.survivor_top[g.from] = from_hi;
    s.survivor_top[g.to] = std::max(g.to_copied_hi, to_hi);
    s.survivor_slack[g.from] = from_hi - s.survivor_lo[g.from];
    const uint64_t survivor_copies = g.copied_bytes - g.promoted_bytes;
    const uint64_t to_used = s.survivor_top[g.to] - s.survivor_lo[g.to];
    s.survivor_slack[g.to] = to_used > survivor_copies ? to_used - survivor_copies : 0;
    s.from_survivor = g.to;
    s.gc_to_resident_span = 0;
}

namespace {

void minor(GcState& g) {
    HeapState& s = g.s;
    PhaseClock clock(g);
    // While the adaptive eden is shrunk, survivors age through the survivor
    // space even after an overflow: how many of them live through a second
    // collection is what tells a build-up from a working set
    // (HeapState::adapt_eden_limit), and promote_all would tenure them unseen.
    const bool shrunk = s.eden_limit < s.eden_hi;
    g.tenure_age = s.promote_all && !shrunk ? 1u : s.config.tenure_age;
    g.shade = s.mark_phase == MarkPhase::Marking;
    // Mementos are found by eden's start bits (memento_counter).
    g.memento_layout = memento_layout();
    if (g.memento_layout != kNoMemento) s.sync_eden_starts();
    evacuate(g, clock);
    g.sites_refused = judge_probes(s);
    run_hooks(g);
    clock.lap(kPhaseHooks);

    // What the from-space held that was not slack (a parallel collection's
    // buffers' unused ends, residents nobody copied): survivors of the last
    // collection, aged.
    const uint64_t aged = g.from_top - s.survivor_lo[g.from] - s.survivor_slack[g.from];
    // Reclaim the evacuated spaces.
    s.eden_bytes_retired += g.eden_used;
    reclaim_young(g);
    const uint64_t young_collected = g.eden_used + aged;
    if (young_collected > 0) {
        s.minor_survival = static_cast<double>(g.copied_bytes) / static_cast<double>(young_collected);
    }
    MinorSample sample;
    sample.eden_collected = g.eden_used;
    sample.copied = g.copied_bytes;
    sample.aged = aged;
    sample.tenured = g.tenured_bytes;
    sample.tenure_age = g.tenure_age;
    sample.overflow = g.survivor_overflow;
    sample.at_whole_eden = g.eden_limit == s.eden_hi - s.eden_lo;
    s.adapt_eden_limit(sample);
    // Cleared first: a request shuts the window (update_fast_limit).
    s.minor_requested = false;
    s.reset_eden();
    if (s.old_allocated_since_full > s.growth_limit()) s.full_requested = true;
    // Promote everything next time while survival stays high: after an
    // overflow, and for as long as half or more of the young data survives
    // each promote-all collection. Short-lived data that merely happens to
    // be live at a collection (a batch being built) is a small fraction of
    // a full eden, so it leaves this mode at once rather than being tenured.
    const uint64_t collected = young_collected;
    s.promote_all = g.survivor_overflow || (s.promote_all && g.copied_bytes * 2 >= collected);
    clock.lap(kPhaseSweep);
}

} // namespace

// A full collection's young generation, emptied into the old one at its
// start when it runs back to back (heap_mark_incremental.cpp).
void full_evacuate(GcState& g, PhaseClock& clock) {
    HeapState& s = g.s;
    GcState young(s, g.heap, CollectionKind::Minor);
    young.from = g.from;
    young.to = g.to;
    young.eden_top = g.eden_top;
    young.from_top = g.from_top;
    young.tenure_age = 1;
    young.learns_cost = false;  // promoting everything: not a minor collection's cost
    setup_to_space(young);
    evacuate(young, clock);
    g.to_copied_hi = young.to_copied_hi;
    g.pinned_objects += young.pinned_objects;
    g.copied_bytes += young.copied_bytes;
    g.copied_objects += young.copied_objects;
    g.promoted_bytes += young.promoted_bytes;
    g.promoted_objects += young.promoted_objects;
    g.dirty_cards += young.dirty_cards;
    g.minor_threads = young.minor_threads;
}

// Phase 3: weakness, hooks, reclamation.
void full_reclaim(GcState& g, PhaseClock& clock) {
    HeapState& s = g.s;
    // A pretenured object this collection did not promote the young
    // referents of (it kept the young generation in place) may be swept, and
    // a probe was promoted or kept in place unjudged.
    s.pretenured.clear();
    s.probes.clear();
    settle_weakness(g);
    clock.lap(kPhaseWeak);
    run_hooks(g);
    clock.lap(kPhaseHooks);

    // Liveness is settled: the old generation's memory is freed by the lazy
    // sweep from here.
    if (s.young_in_place) {
        // The young generation stays (a cycle's in-place finish), and so do
        // the cards that remember it. A dirty card of a dead mature object is
        // harmless: the card scan reads an unswept block's starts through its
        // marks, and a swept one's dead starts are gone. A dead large object
        // has cards of its own, which the scan would read it through, so
        // they are cleaned; and a dead young object stops being an object,
        // so that nothing finds it again (a conservative root, verification).
        clean_dead_large_cards(s);
        s.begin_sweep(g.marked_bytes);
        const uintptr_t top = Collector::buffer(g.heap).top;
        drop_dead_young_starts(s, s.eden_lo, g.eden_top, top);
        drop_dead_young_starts(s, s.survivor_lo[g.from], g.from_top, top);
        // The other survivor space holds what an earlier evacuation pinned.
        drop_dead_young_starts(s, s.survivor_lo[g.to], s.survivor_top[g.to], top);
    } else if (!s.pinned.empty()) {
        // The evacuation left the objects the stacks named in place, young,
        // and the cards of the old objects that name them dirty: the cards
        // stay, as after an in-place finish (above), but for dead large
        // objects'.
        clean_dead_large_cards(s);
        s.begin_sweep(g.marked_bytes);
        s.eden_bytes_retired += g.eden_used;
        reclaim_young(g);
    } else {
        // A dead object's card may be dirty; cleaning every card here means
        // no card names a dead object afterwards, since nothing stores into
        // one.
        s.begin_sweep(g.marked_bytes);
        clean_all_cards(s);
        s.eden_bytes_retired += g.eden_used;
        reclaim_young(g);
    }
    // The adaptive eden goes back to the whole of it when most of what the
    // old generation gained since the last full collection is dead: the
    // program is not building data, so a shrunk eden may be promoting a
    // working set that the whole eden would let die young (reset_eden_limit).
    // While the live old data grows by half the growth or more, the build-up
    // that shrank eden goes on, and the whole eden would copy it in one go.
    // A cycle the program ran inside marked everything it allocated or
    // promoted meanwhile, live or not (grey from the start): that growth says
    // nothing about what lives, and a cycle that promotes fast (a shrunk eden
    // promotes several times what the whole one would) would always read as
    // a build-up, keep eden shrunk and so promote as fast through the next
    // one, each cycle longer than the last (bigheap 1 GB went 1.1, 1.8, 2.5
    // GB marked, its live data 0.8). So only the growth before the cycle's
    // start is judged, against what is marked but for the growth since
    // Back to back the two agree.
    uint64_t marked = g.marked_bytes;
    uint64_t growth = s.old_allocated_since_full;
    if (s.cycle_start_growth <= growth) {
        const uint64_t during = growth - s.cycle_start_growth;
        marked = marked > during ? marked - during : 0;
        growth = s.cycle_start_growth;
    }
    s.cycle_start_growth = 0;
    const uint64_t live_gained = marked > s.stats.old_live_bytes ? marked - s.stats.old_live_bytes : 0;
    // promote_all is otherwise left as the last minor collection set it: a
    // full collection says nothing about how much of the young data
    // survives, and a program still building long-lived data would refill
    // the survivor space only to promote it all again at the next overflow.
    // When the growth was dead, though, the program has stopped building,
    // and the minor collection at the whole eden must age its survivors to
    // measure whether they are kept, not promote them all.
    if (live_gained * 2 < growth) {
        s.reset_eden_limit();
        s.promote_all = false;
    }
    // Cleared first: a request shuts the window (update_fast_limit).
    s.full_requested = false;
    s.minor_requested = false;
    // Eden still holds the young objects an in-place finish kept.
    if (s.young_in_place) s.update_fast_limit();
    else s.reset_eden();

    const double grown = static_cast<double>(g.marked_bytes) * s.config.growth_factor;
    s.full_threshold = std::max<uint64_t>(s.config.min_full_threshold_bytes, static_cast<uint64_t>(grown));
    s.old_allocated_since_full = 0;
    s.stats.old_live_bytes = g.marked_bytes;
    clock.lap(kPhaseSweep);
}

void append_frame_roots(const HeapState& s, std::vector<uintptr_t*>& slots) {
    // The recorded runs of native frames cover the stack from the innermost
    // one that starts at a generated frame to the base; the walk from the
    // collection's own frame stops there rather than visit those frames
    // twice (a deep async recursion records a run per resumed frame).
    const uintptr_t covered_from = brass_native_frames_cover_start();
    if (s.mutator_fp != 0) {
        brass_append_generated_frame_roots(s.mutator_fp, s.mutator_ip, slots, covered_from);
    } else if (s.config.walk_stack_on_host_collection) {
        brass_append_stack_roots_from_here(slots, covered_from);
    }
    brass_append_native_frame_roots(slots);
    // The thread's other stacks (gc::Fiber): each suspended fiber, and each
    // stack waiting on a fiber it resumed, from where it switched away.
    brass_append_switched_stack_roots(slots);
}

void visit_roots(HeapState& s, Tracer& t) {
    // Gathered before any root is visited: append_active_coro_roots reads
    // each registered frame's is_done, and once a frame has been evacuated
    // its old copy holds the forwarding address there instead.
    std::vector<uintptr_t*> slots;
    append_frame_roots(s, slots);
    // The registry's slots hold raw frame addresses, references on any heap.
    std::vector<uintptr_t*> frame_slots;
    if (s.coro_frames) runtime::append_active_coro_roots(*s.coro_frames, frame_slots);

    t.set_owner(0, false);
    for (size_t i = 0; i < s.roots.size(); ++i) t.visit(s.roots[i]);
    for (size_t i = 0; i < s.sources.size(); ++i) {
        RootSourceEntry& source = s.sources[i];
        if (source.fn) source.fn(t, source.context);
        else source.callable(t);
        t.set_owner(0, false);
    }
    for (uintptr_t* slot : slots) t.visit_ref(slot);
    for (uintptr_t* slot : frame_slots) t.visit_address(slot);
    // The objects the thread's stacks name (gather_stack_objects), visited
    // through a copy of the reference: an evacuation pinned the young ones
    // and old ones never move, so the copy's value does not change, and the
    // stack words stay as they are; a marking pass (or a finish in place)
    // marks them.
    t.set_owner(0, false);
    for (const uintptr_t object : s.stack_objects) {
        uint64_t word = static_cast<uint64_t>(object) | s.heap.raw_address_tag();
        t.visit(&word);
    }
}

void scan_object_non_custom(Tracer& t, uintptr_t object, const ObjectHeader* h, const LayoutDescriptor& d) {
    auto* words = reinterpret_cast<uint64_t*>(object);
    const size_t count = h->size / kGranuleBytes;
    if (d.kind == LayoutKind::Words) return t.visit_run(words, count);
    const size_t low = std::min<size_t>(count, 63);
    uint64_t bits = d.mask & ((uint64_t{1} << low) - 1);
    while (bits) {
        const unsigned i = ctz64(bits);
        bits &= bits - 1;
        t.visit(words + i);
    }
    if ((d.mask >> 63) & 1) t.visit_run(words + 63, count > 63 ? count - 63 : 0);
}

uintptr_t live_address(const GcState& g, uintptr_t a) noexcept {
    const HeapState& s = g.s;
    if (g.heap.is_young(a)) {
        // A cycle's in-place finish moved nothing and marked what it reached.
        if (s.young_in_place) return s.young_marked(a) ? a : 0;
        if (!g.in_from(a)) return a;
        const ObjectHeader* h = header_of(a);
        // Pinned by this evacuation: alive, where it was.
        if (h->gc_bits & kGcPinned) return a;
        if (!h->forwarded()) return 0;
        a = *reinterpret_cast<const uintptr_t*>(a);
        // A full collection promoted it (at its start, or at a cycle's
        // finish); whether it lives is the mark of its old copy.
        if (g.kind == CollectionKind::Minor || g.heap.is_young(a)) return a;
    }
    if (g.kind == CollectionKind::Minor) return a;
    if (s.in_mature(a)) {
        const uint32_t index = s.block_index(a);
        if (index >= s.blocks.size()) return a;
        const BlockMeta& meta = *s.blocks[index];
        const size_t granule = (a - s.block_base(index)) / kGranuleBytes;
        return ((meta.marks[granule >> 6] >> (granule & 63)) & 1) ? a : 0;
    }
    if (s.in_large(a)) return (header_of(a)->gc_bits & kGcLargeMarked) ? a : 0;
    return a;
}

} // namespace brass::gc::detail

void brass::gc::Tracer::visit_derived(uint64_t* slot) noexcept {
    const uint64_t word = *slot;
    const uintptr_t a = static_cast<uintptr_t>(word & kAddressMask);
    Heap& h = heap();
    if (!h.contains(a) || !h.is_reference_tag(word)) return;
    const uintptr_t base = detail::containing_object(detail::Collector::state(h), a, true);
    if (base == 0) return;
    if (base == a) {
        visit(slot);
        return;
    }
    uint64_t moved = (word & ~kAddressMask) | base;
    visit(&moved);
    *slot = (word & ~kAddressMask) | ((moved & kAddressMask) + (a - base));
}

void brass::gc::Tracer::visit_address(uintptr_t* slot) noexcept {
    if (*slot == 0) return;
    uint64_t word = (static_cast<uint64_t>(*slot) & kAddressMask) | heap().raw_address_tag();
    visit(&word);
    *slot = static_cast<uintptr_t>(word & kAddressMask);
}

void brass::gc::Tracer::visit_conservative(uint64_t* slot) noexcept {
    const uint64_t word = *slot;
    const uintptr_t a = static_cast<uintptr_t>(word & kAddressMask);
    Heap& h = heap();
    if (!h.contains(a) || !h.is_reference_tag(word)) return;
    if (detail::containing_object(detail::Collector::state(h), a, true) == a) visit(slot);
}

namespace brass::gc::detail {

void trace_to_fixpoint(Tracer& t, GcState& g) {
    for (;;) {
        drain(t, g);
        if (g.ephemerons.empty()) return;
        bool progress = false;
        std::vector<EphemeronEntry> pending;
        pending.swap(g.ephemerons);
        for (const EphemeronEntry& e : pending) {
            const uint64_t word = *e.key;
            const uintptr_t live = live_address(g, static_cast<uintptr_t>(word & kAddressMask));
            if (!live) {
                g.ephemerons.push_back(e);
                continue;
            }
            *e.key = (word & ~kAddressMask) | live;
            t.set_owner(e.owner, e.owner_old);
            if (g.kind == CollectionKind::Minor && e.owner_old && g.heap.is_young(live)) {
                g.s.mark_card(e.owner, kCardDirty);
            }
            t.visit(e.value);
            progress = true;
        }
        if (!progress) return;
    }
}

void begin_collection(GcState& g) {
    HeapState& s = g.s;
    s.invalidate_remembered_cache();
    s.collecting = true;
    s.collecting_kind = g.kind;
    g.from = s.from_survivor;
    g.to = 1 - g.from;
    // Eden's objects end at its top, or past it at what the last evacuation
    // pinned there.
    g.eden_top = s.eden_end();
    g.from_top = s.survivor_top[g.from];
    g.eden_used = s.eden_allocated();
    g.eden_limit = s.eden_limit - s.eden_lo;
    s.gc_eden_top = g.eden_top;
    s.gc_from_top = g.from_top;
    setup_to_space(g);
}

void record_collection(const GcState& g, uint64_t pause_ns, uint64_t longest_ns) {
    HeapState& s = g.s;
    HeapStats& st = s.stats;
    st.last_pause_ns = longest_ns;
    st.promoted_bytes += g.promoted_bytes;
    st.last_survived_bytes = g.copied_bytes;
    st.last_pinned = g.pinned_objects;
    st.pinned_objects += g.pinned_objects;
    if (g.minor_threads > 1) ++st.parallel_evacuations;
    if (g.kind == CollectionKind::Minor) {
        ++st.minor_collections;
        st.minor_pause_ns_total += pause_ns;
        st.minor_pause_ns_max = std::max(st.minor_pause_ns_max, longest_ns);
    } else {
        ++st.full_collections;
        st.full_pause_ns_total += pause_ns;
        st.full_pause_ns_max = std::max(st.full_pause_ns_max, longest_ns);
    }
    if (s.log) log_collection(g, pause_ns);
    s.trigger = GcTrigger::Explicit;
}

void Collector::collect(Heap& heap, CollectionKind kind) {
    HeapState& s = state(heap);
    // A full collection asked for while a cycle is open finishes the cycle,
    // which is a full collection. What the cycle marked includes what died
    // since it started (floating garbage), so a caller that wants that gone
    // too (collect(Full), an exhausted reservation, stress) then gets a whole
    // collection; old-generation growth, which only asks for room, does not.
    if (kind == CollectionKind::Full && s.mark_phase == MarkPhase::Marking) {
        const GcTrigger why = s.trigger;
        finish_open_cycle(heap);
        if (why == GcTrigger::OldGrowth) return;
        s.trigger = why;
    }
    if (kind == CollectionKind::Full) {
        collect_full(heap);
        return;
    }
    const uint64_t t0 = gc_now_ns();
    std::optional<runtime::CoroRootsLock> coro_lock;
    if (s.coro_frames) coro_lock.emplace(*s.coro_frames);
    if (s.verify) verify_heap(heap, "before a collection");
    gather_stack_objects(s, StackObjects::YoungOnly);

    GcState g(s, heap, kind);
    begin_collection(g);
    minor(g);
    s.collecting = false;
    s.stack_objects.clear();
    s.old_critical = s.old_in_reserve_swept();

    if (s.verify) verify_heap(heap, "after a collection");
    coro_lock.reset();

    const uint64_t pause = gc_now_ns() - t0;
    record_collection(g, pause, pause);
}

} // namespace brass::gc::detail
