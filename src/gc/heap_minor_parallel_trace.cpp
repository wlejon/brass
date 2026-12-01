// Parallel minor collection tracer callbacks (heap_minor_parallel.cpp).
//
// `par_visit_run` is split so the common case on small objects (`count < 32`
// with no slot in `[range_lo, range_lo + range_span)`) executes in caller-saved
// registers with zero stack spills and zero Worker dereferences, tail-calling
// into the out-of-line slow paths only on a hit or an AVX2-sized array run.

#include "heap_minor_parallel_internal.hpp"

#include <brass/core/atomic_ref.hpp>

namespace brass::gc::detail::par_minor {

namespace {

BRASS_PAR_NOINLINE void par_remember_slow(Worker& w, uintptr_t owner, const void* slot) noexcept {
    if (!w.pm.s.in_large(owner)) {
        dirty(w.pm.s, owner);
        w.last_dirty_mature_card = owner >> kCardShift;
        return;
    }
    remember(w.pm.s, owner, slot);
}

BRASS_PAR_NOINLINE void par_shade_old_slow(Worker& w, uintptr_t a) {
    shade_old(w, a);
}

// Evacuation and bounded depth-first scan outlined from par_visit so the
// common already-forwarded / non-reference / pinned paths stay leaf-like.
BRASS_PAR_NOINLINE void par_evacuate_and_scan(Tracer& t, Worker& w, uint64_t* slot, uint64_t word,
                                              uintptr_t a, uint8_t b) {
    const size_t grey = w.stack.size();
    const uintptr_t now = forward(w, a, b);
    *slot = (word & ~kAddressMask) | now;
    // Copied by this thread just now: scanned at once, as the serial
    // evacuation does (minor_visit), so its parts follow it in this
    // thread's buffers. Never while the roots or a card are visited
    // (no budget then): the threads share what those copy.
    if (w.stack.size() > grey) {
        const size_t total = kHeaderBytes + header_of(now)->size;
        if (total <= w.copy_budget && w.copy_depth < kCopyDepth) {
            const uintptr_t owner = t.owner();
            const bool owner_old = t.owner_old();
            w.copy_budget -= total;
            w.stack.pop_back();
            ++w.copy_depth;
            scan_object(t, now, w.pm.g.heap.is_old(now));
            --w.copy_depth;
            t.set_owner(owner, owner_old);
        }
    }
    if (t.owner_old() && w.is_young(now) && (t.owner() >> kCardShift) != w.last_dirty_mature_card) {
        par_remember_slow(w, t.owner(), slot);
    }
}

inline void handle_run_hit(Tracer& t, Worker& w, uint64_t* slot, uint64_t word, uintptr_t a,
                           uintptr_t owner, uintptr_t owner_card, bool owner_old, const uint64_t* ref_tags,
                           uintptr_t eden_lo, size_t eden_span, uintptr_t from_lo, size_t from_span,
                           uintptr_t to_lo, size_t to_res_span, uintptr_t young_lo, size_t young_span,
                           bool shade_on) noexcept {
    if (ref_tags && ((ref_tags[(word >> kTagShift) >> 6] >> ((word >> kTagShift) & 63)) & 1) == 0) return;
    const auto is_young = [young_lo, young_span](uintptr_t addr) noexcept {
        return addr - young_lo < young_span;
    };
    const bool from_hit = a - eden_lo < eden_span || a - from_lo < from_span ||
                          (a - to_lo < to_res_span && (header_of(a)->gc_bits & kGcResident) != 0);
    if (from_hit) {
        const uint8_t b = AtomicRef<uint8_t>(header_of(a)->gc_bits).load(std::memory_order_acquire);
        if (b & kGcForwarded) {
            const uintptr_t now = *reinterpret_cast<const uintptr_t*>(a);
            *slot = (word & ~kAddressMask) | now;
            if (owner_old && is_young(now) && owner_card != w.last_dirty_mature_card) par_remember_slow(w, owner, slot);
            return;
        }
        if (b & kGcPinned) {
            if (owner_old && is_young(a) && owner_card != w.last_dirty_mature_card) par_remember_slow(w, owner, slot);
            return;
        }
        par_evacuate_and_scan(t, w, slot, word, a, b);
        return;
    }
    if (shade_on && !is_young(a)) {
        if (owner_old) par_shade_old_slow(w, a);
        return;
    }
    if (owner_old && is_young(a) && owner_card != w.last_dirty_mature_card) par_remember_slow(w, owner, slot);
}

BRASS_PAR_NOINLINE void par_visit_run_hit_and_rest(Tracer& t, uint64_t* slots, uint64_t* end,
                                                   uint64_t word, uintptr_t a) noexcept {
    Worker& w = worker_of(t);
    const uintptr_t lo = t.range_lo();
    const uintptr_t span = t.range_span();
    const bool owner_old = t.owner_old();
    const uintptr_t owner = t.owner();
    const uintptr_t owner_card = owner >> kCardShift;
    const uint64_t* const ref_tags = w.ref_tags;
    const uintptr_t eden_lo = w.eden_lo;
    const size_t eden_span = w.eden_span;
    const uintptr_t from_lo = w.from_lo;
    const size_t from_span = w.from_span;
    const uintptr_t to_lo = w.to_lo;
    const size_t to_res_span = w.to_res_span;
    const uintptr_t young_lo = w.young_lo;
    const size_t young_span = w.young_span;
    const bool shade_on = w.shade;
    handle_run_hit(t, w, slots, word, a, owner, owner_card, owner_old, ref_tags, eden_lo, eden_span,
                   from_lo, from_span, to_lo, to_res_span, young_lo, young_span, shade_on);
    for (++slots; slots != end; ++slots) {
        const uint64_t next_word = *slots;
        const uintptr_t next_a = static_cast<uintptr_t>(next_word & kAddressMask);
        if (next_a - lo < span) [[unlikely]] {
            handle_run_hit(t, w, slots, next_word, next_a, owner, owner_card, owner_old, ref_tags, eden_lo, eden_span,
                           from_lo, from_span, to_lo, to_res_span, young_lo, young_span, shade_on);
        }
    }
}

BRASS_PAR_NOINLINE void par_visit_run_large(Tracer& t, uint64_t* slots, size_t count) noexcept {
    Worker& w = worker_of(t);
    const uintptr_t lo = t.range_lo();
    const uintptr_t span = t.range_span();
    const bool owner_old = t.owner_old();
    const uintptr_t owner = t.owner();
    const uintptr_t owner_card = owner >> kCardShift;
    const uint64_t* const ref_tags = w.ref_tags;
    const uintptr_t eden_lo = w.eden_lo;
    const size_t eden_span = w.eden_span;
    const uintptr_t from_lo = w.from_lo;
    const size_t from_span = w.from_span;
    const uintptr_t to_lo = w.to_lo;
    const size_t to_res_span = w.to_res_span;
    const uintptr_t young_lo = w.young_lo;
    const size_t young_span = w.young_span;
    const bool shade_on = w.shade;
    visit_run_loop(slots, count, lo, span, [&](uint64_t* slot, uint64_t word, uintptr_t a) {
        handle_run_hit(t, w, slot, word, a, owner, owner_card, owner_old, ref_tags, eden_lo, eden_span,
                       from_lo, from_span, to_lo, to_res_span, young_lo, young_span, shade_on);
    });
}

} // namespace

void par_visit(Tracer& t, uint64_t* slot, uint64_t word) {
    Worker& w = worker_of(t);
    if (!w.is_ref_tag(word)) return;
    const uintptr_t a = static_cast<uintptr_t>(word & kAddressMask);
    if (w.in_from(a)) {
        const uint8_t b = AtomicRef<uint8_t>(header_of(a)->gc_bits).load(std::memory_order_acquire);
        if (b & kGcForwarded) {
            const uintptr_t now = *reinterpret_cast<const uintptr_t*>(a);
            *slot = (word & ~kAddressMask) | now;
            if (t.owner_old() && w.is_young(now) && (t.owner() >> kCardShift) != w.last_dirty_mature_card) {
                par_remember_slow(w, t.owner(), slot);
            }
            return;
        }
        if (b & kGcPinned) {
            if (t.owner_old() && w.is_young(a) && (t.owner() >> kCardShift) != w.last_dirty_mature_card) {
                par_remember_slow(w, t.owner(), slot);
            }
            return;
        }
        par_evacuate_and_scan(t, w, slot, word, a, b);
        return;
    }
    if (w.shade && !w.is_young(a)) {
        // minor_visit: an old object an old one names is shaded.
        if (t.owner_old()) par_shade_old_slow(w, a);
        return;
    }
    if (t.owner_old() && w.is_young(a) && (t.owner() >> kCardShift) != w.last_dirty_mature_card) {
        par_remember_slow(w, t.owner(), slot);
    }
}

void par_visit_run(Tracer& t, uint64_t* slots, size_t count) noexcept {
    if (count >= 32 && detail::run_filter_avx2) [[unlikely]] {
        par_visit_run_large(t, slots, count);
        return;
    }
    const uintptr_t lo = t.range_lo();
    const uintptr_t span = t.range_span();
    for (uint64_t* const end = slots + count; slots != end; ++slots) {
        const uint64_t word = *slots;
        const uintptr_t a = static_cast<uintptr_t>(word & kAddressMask);
        if (a - lo < span) [[unlikely]] {
            par_visit_run_hit_and_rest(t, slots, end, word, a);
            return;
        }
    }
}

void par_weak(Tracer& t, uint64_t* slot, uint64_t cleared) {
    Worker& w = worker_of(t);
    GcState& g = w.pm.g;
    if (!g.heap.is_reference_tag(*slot)) return;
    if (g.shade && !g.heap.is_young(static_cast<uintptr_t>(*slot & kAddressMask))) {
        if (t.owner_old()) w.cycle_weak.push_back(WeakEntry{slot, cleared, t.owner(), true});
        return;
    }
    w.weak.push_back(WeakEntry{slot, cleared, t.owner(), t.owner_old()});
}

void par_ephemeron(Tracer& t, uint64_t* key, uint64_t* value, uint64_t cleared_key, uint64_t cleared_value) {
    Worker& w = worker_of(t);
    GcState& g = w.pm.g;
    const uint64_t word = *key;
    const uintptr_t a = static_cast<uintptr_t>(word & kAddressMask);
    if (a == 0 || !g.heap.contains(a) || !g.heap.is_reference_tag(word)) {
        t.visit(value);
        return;
    }
    if (g.shade && !g.heap.is_young(a)) {
        if (!marked(w.pm, a) && t.owner_old()) {
            w.cycle_ephemerons.push_back(EphemeronEntry{key, value, cleared_key, cleared_value, t.owner(), true});
            if (g.heap.holds_young(*value)) t.visit(value);
            return;
        }
        t.visit(value);
        return;
    }
    // A key another thread is copying right now reads as not yet alive: the
    // fixpoint looks again once every thread is done.
    const uintptr_t live = live_now(g, a);
    if (!live) {
        w.ephemerons.push_back(EphemeronEntry{key, value, cleared_key, cleared_value, t.owner(), t.owner_old()});
        return;
    }
    *key = (word & ~kAddressMask) | live;
    if (t.owner_old() && g.heap.is_young(live)) dirty(g.s, t.owner());
    t.visit(value);
}

} // namespace brass::gc::detail::par_minor
