// Questions about objects (is this an object, which object contains this
// address, where did this object go) and heap verification: a walk over
// every object and root that checks each reference names a real object and
// each old-to-young reference has a dirty card.

#include "heap_collection.hpp"
#include <brass/gc/heap_snapshot.hpp>
#include <brass/runtime/coroutine.hpp>

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace brass::gc {

using detail::GcState;
using detail::HeapState;

namespace {

// The highest set bit at an index in [min_bit, from_bit], or SIZE_MAX.
size_t find_prev_bit(const uint64_t* words, size_t from_bit, size_t min_bit) noexcept {
    size_t w = from_bit >> 6;
    uint64_t word = words[w] & (~uint64_t{0} >> (63 - (from_bit & 63)));
    for (;;) {
        if (word) {
            const size_t bit = (w << 6) + detail::clz_index64(word);
            return bit >= min_bit ? bit : SIZE_MAX;
        }
        if (w == 0 || (w << 6) <= min_bit) return SIZE_MAX;
        word = words[--w];
    }
}

} // namespace

namespace detail {
uintptr_t eden_object_at(HeapState& s, uintptr_t a) noexcept;
} // namespace detail

bool Heap::is_valid_object(uintptr_t a) const noexcept {
    HeapState& s = *s_;
    if ((a & (kGranuleBytes - 1)) != 0 || !contains(a)) return false;
    if (is_young(a)) {
        if (s.in_eden(a)) {
            if (a < s.eden_lo + kHeaderBytes || a >= s.eden_end()) return false;
            if (a >= s.eden_synced) {
                return detail::eden_object_at(s, a) == a && !header_of(a)->forwarded();
            }
        } else {
            const int w = s.in_survivor(0, a) ? 0 : 1;
            if (a < s.survivor_lo[w] + kHeaderBytes || a >= s.survivor_top[w]) return false;
        }
        return s.young_start(a) && !header_of(a)->forwarded();
    }
    if (s.in_mature(a)) {
        const uint32_t index = s.block_index(a);
        if (index >= s.blocks.size() || !s.blocks[index]->in_use) return false;
        const detail::BlockMeta& meta = *s.blocks[index];
        const size_t granule = (a - s.block_base(index)) / kGranuleBytes;
        uint64_t word = meta.starts[granule >> 6];
        // Unswept (heap_sweep_lazy.cpp): only the marked starts are objects.
        if (s.block_unswept(meta)) word &= meta.marks[granule >> 6];
        return ((word >> (granule & 63)) & 1) != 0;
    }
    if (s.in_large(a)) {
        const uint32_t head = s.large_head_of(a);
        return head != UINT32_MAX && a == s.large_lo + static_cast<uintptr_t>(head) * kPageBytes + kHeaderBytes &&
               !s.large_dead_pending(head);
    }
    return false;
}

uintptr_t Heap::find_object(uintptr_t a) const noexcept {
    return detail::containing_object(*s_, a, false);
}

namespace detail {

// The eden object whose header or payload holds `a`, or 0, without syncing
// eden's start bits: above the sync point, in a fragment's objects, from the
// nearest start recorded there (the runtime records one a chunk,
// kPinChunkBytes) or from where the fragment's unsynced objects begin, header
// by header; everywhere else (below the sync point, the residents between
// fragments and past the window) an object has its start bit.
uintptr_t eden_object_at(HeapState& s, uintptr_t a) noexcept {
    const auto holds = [a](uintptr_t p) { return a + kHeaderBytes >= p && a < p + header_of(p)->size; };
    const uintptr_t top = Collector::buffer(s.heap).top;
    if (a >= s.eden_synced && a < top) {
        // The first fragment from the sync point on that ends past `a` (the
        // window's own, eden_frag, when none before it does). A binary search:
        // each object the stack holds stays in eden as a resident, so a deep
        // recursion that allocates a frame leaves a fragment per frame, and a
        // collection asks this of every one of them.
        const auto first = s.eden_frags.begin() + static_cast<std::ptrdiff_t>(s.eden_sync_frag);
        const auto last = s.eden_frags.begin() + static_cast<std::ptrdiff_t>(s.eden_frag);
        const size_t k = static_cast<size_t>(
            std::upper_bound(first, last, a, [](uintptr_t x, const YoungFragment& f) { return x < f.hi; }) -
            s.eden_frags.begin());
        const uintptr_t lo = k == s.eden_sync_frag ? s.eden_synced : s.eden_frags[k].lo;
        const uintptr_t used = k == s.eden_frag ? top : s.eden_frags[k].used;
        if (a >= lo && a < used) {
            const size_t bit = find_prev_bit(s.young_starts.data(), s.young_bit(a), s.young_bit(lo + kHeaderBytes));
            uintptr_t p = bit != SIZE_MAX ? s.eden_lo + bit * kGranuleBytes : lo + kHeaderBytes;
            while (p - kHeaderBytes < used && p <= a + kHeaderBytes) {
                if (holds(p)) return p;
                p += header_of(p)->size + kHeaderBytes;
            }
            return 0;
        }
    }
    if (a >= s.eden_end()) return 0;
    const uintptr_t probe = std::min(a + kHeaderBytes, s.eden_end() - kGranuleBytes);
    const size_t bit = find_prev_bit(s.young_starts.data(), s.young_bit(probe), s.young_bit(s.eden_lo + kHeaderBytes));
    if (bit == SIZE_MAX) return 0;
    const uintptr_t p = s.eden_lo + bit * kGranuleBytes;
    return holds(p) ? p : 0;
}

uintptr_t young_object_containing(HeapState& s, uintptr_t a) noexcept {
    const uintptr_t p = s.in_eden(a) ? eden_object_at(s, a) : containing_object(s, a, false);
    return p != 0 && a >= p && a < p + header_of(p)->size ? p : 0;
}

uintptr_t containing_object(HeapState& s, uintptr_t a, bool accept_forwarded) noexcept {
    const Heap& heap = s.heap;
    if (!heap.contains(a)) return 0;
    auto is_young = [&heap](uintptr_t x) { return heap.is_young(x); };
    auto inside = [a](uintptr_t payload) -> uintptr_t {
        return (a + kHeaderBytes >= payload && a < payload + header_of(payload)->size) ? payload : 0;
    };
    if (is_young(a)) {
        if (s.in_eden(a)) {
            const uintptr_t payload = eden_object_at(s, a);
            if (payload == 0 || (header_of(payload)->forwarded() && !accept_forwarded)) return 0;
            return payload;
        }
        const int w = s.in_survivor(0, a) ? 0 : 1;
        const uintptr_t lo = s.survivor_lo[w];
        const uintptr_t top = s.survivor_top[w];
        if (a >= top) return 0;
        const uintptr_t probe = std::min(a + kHeaderBytes, top - kGranuleBytes);
        const size_t bit = find_prev_bit(s.young_starts.data(), s.young_bit(probe), s.young_bit(lo + kHeaderBytes));
        if (bit == SIZE_MAX) return 0;
        const uintptr_t payload = s.eden_lo + bit * kGranuleBytes;
        if (header_of(payload)->forwarded() && !accept_forwarded) return 0;
        return inside(payload);
    }
    if (s.in_mature(a)) {
        const uint32_t index = s.block_index(a);
        if (index >= s.blocks.size() || !s.blocks[index]->in_use) return 0;
        const uintptr_t lo = s.block_base(index);
        const BlockMeta& meta = *s.blocks[index];
        const uintptr_t probe = std::min(a + kHeaderBytes, lo + kBlockBytes - kGranuleBytes);
        const size_t bit = find_prev_bit(meta.starts, (probe - lo) / kGranuleBytes, 1);
        if (bit == SIZE_MAX) return 0;
        // In an unswept block (heap_sweep_lazy.cpp) the nearest start may be
        // an object the last cycle found dead: objects never overlap, so an
        // address inside it lies in no live one.
        if (s.block_unswept(meta) && ((meta.marks[bit >> 6] >> (bit & 63)) & 1) == 0) return 0;
        return inside(lo + bit * kGranuleBytes);
    }
    if (s.in_large(a)) {
        const uint32_t head = s.large_head_of(a);
        if (head == UINT32_MAX || s.large_dead_pending(head)) return 0;
        return inside(s.large_lo + static_cast<uintptr_t>(head) * kPageBytes + kHeaderBytes);
    }
    return 0;
}

} // namespace detail

void Heap::remember_interior(uintptr_t address, uint64_t value) noexcept {
    // An old value reaches here only while a cycle is open (the barrier's
    // value range is the young generation otherwise): it is shaded, and no
    // card is needed for it.
    if (!is_young(static_cast<uintptr_t>(value & kAddressMask))) [[unlikely]] {
        shade_stored(value);
        return;
    }
    HeapState& s = *s_;
    // A mature object's slot: the object is the nearest start at or below
    // the slot, and most are small enough that it lies in the same word of
    // the block's start bits. (In a block the lazy sweep has yet to reach,
    // the nearest start below a live object's slot is still that object's:
    // objects never overlap; in a freed block all start bits are cleared.)
    if (s.in_mature(address)) [[likely]] {
        if (address - s.remembered_lo < s.remembered_size) {
            if (cards_[(s.remembered_lo - old_lo_) >> kCardShift] != kCardDirty) dirty_card(s.remembered_lo);
            return;
        }
        const uint32_t index = s.block_index(address);
        if (index < s.blocks.size()) [[likely]] {
            const detail::BlockMeta& meta = *s.blocks[index];
            const uintptr_t lo = s.block_base(index);
            const size_t granule = (address - lo) / kGranuleBytes;
            const size_t word = granule >> 6;
            const uint64_t below = meta.starts[word] & (~uint64_t{0} >> (63 - (granule & 63)));
            if (below != 0) [[likely]] {
                if (cards_[(address - old_lo_) >> kCardShift] == kCardDirty) return;
                const size_t start = (word << 6) + detail::clz_index64(below);
                const uintptr_t object = lo + start * kGranuleBytes;
                if (const size_t size = header_of(object)->size; address - object < size) {
                    dirty_card(object);
                    s.remembered_lo = object;
                    s.remembered_size = size;
                    return;
                }
            } else {
                for (size_t w = word; w-- > 0;) {
                    const uint64_t bits = meta.starts[w];
                    if (bits == 0) continue;
                    const uintptr_t card_addr = lo + (w << kCardShift);
                    if (cards_[(card_addr - old_lo_) >> kCardShift] == kCardDirty) return;
                    const size_t start = (w << 6) + detail::clz_index64(bits);
                    const uintptr_t object = lo + start * kGranuleBytes;
                    if (const size_t size = header_of(object)->size; address - object < size) {
                        dirty_card(object);
                        s.remembered_lo = object;
                        s.remembered_size = size;
                        return;
                    }
                    break;
                }
            }
        }
    } else if (s.in_large(address)) {
        // No object search: the page table names the object, and the slot's
        // own card is what needs rescanning.
        const uint32_t head = s.large_head_of(address);
        if (head != UINT32_MAX) s.remember_slot(s.large_object_at(head), reinterpret_cast<const void*>(address));
        return;
    }
    const uintptr_t object = find_object(address);
    if (object != 0) dirty_card(object);
}

void Heap::remember_range_old(uintptr_t object, uintptr_t begin, uintptr_t end) noexcept {
    HeapState& s = *s_;
    if (!s.in_large(object) || end <= begin || begin < object ||
        end - object > header_of(object)->size) {
        dirty_card(object);
        return;
    }
    for (uintptr_t at = begin & ~(kCardBytes - 1); at < end; at += kCardBytes) {
        s.remember_slot(object, reinterpret_cast<const void*>(std::max(at, begin)));
    }
}

void Heap::check_access(uintptr_t base, int64_t offset, size_t size, const char* what) const {
    if (!contains(base)) return;
    const uintptr_t object = find_object(base);
    if (object == 0 || base < object) {
        throw std::runtime_error(std::string("Memory Error: Invalid GC object access in ") + what);
    }
    const int64_t rel = static_cast<int64_t>(base - object) + offset;
    if (rel < 0 || static_cast<uint64_t>(rel) + size > header_of(object)->size) {
        throw std::runtime_error("Memory Error: GC object access out of bounds");
    }
}

bool Heap::is_movable(uintptr_t object) const noexcept { return is_young(object); }

uintptr_t Heap::survivor_of(uintptr_t object) const noexcept {
    HeapState& s = *s_;
    if (!s.collecting) return object;
    GcState g(s, const_cast<Heap&>(*this), s.collecting_kind);
    g.from = s.from_survivor;
    g.to = 1 - g.from;
    g.eden_top = s.gc_eden_top;
    g.from_top = s.gc_from_top;
    return detail::live_address(g, object);
}

void Heap::for_each_object(const std::function<void(uintptr_t)>& fn) const {
    HeapState& s = *s_;
    s.sync_eden_starts();
    auto walk_bits = [&](const uint64_t* words, size_t first_bit, size_t end_bit, uintptr_t base) {
        for (size_t w = first_bit >> 6; w < (end_bit + 63) >> 6; ++w) {
            uint64_t word = words[w];
            while (word) {
                const size_t bit = (w << 6) + detail::ctz64(word);
                word &= word - 1;
                if (bit < first_bit || bit >= end_bit) continue;
                fn(base + bit * kGranuleBytes);
            }
        }
    };
    walk_bits(s.young_starts.data(), s.young_bit(s.eden_lo), s.young_bit(s.eden_end()), s.eden_lo);
    for (int w = 0; w < 2; ++w) {
        walk_bits(s.young_starts.data(), s.young_bit(s.survivor_lo[w]), s.young_bit(s.survivor_top[w]), s.eden_lo);
    }
    for (size_t i = 0; i < s.blocks.size(); ++i) {
        const detail::BlockMeta& meta = *s.blocks[i];
        if (!meta.in_use) continue;
        if (s.block_unswept(meta)) {
            // The last cycle's dead are not objects any more (heap_sweep_lazy.cpp).
            uint64_t live[detail::kStartWordsPerBlock];
            for (size_t w = 0; w < detail::kStartWordsPerBlock; ++w) live[w] = meta.starts[w] & meta.marks[w];
            walk_bits(live, 0, kGranulesPerBlock, s.block_base(static_cast<uint32_t>(i)));
            continue;
        }
        walk_bits(meta.starts, 0, kGranulesPerBlock, s.block_base(static_cast<uint32_t>(i)));
    }
    std::vector<uint32_t> heads;
    heads.reserve(s.large_objects.size());
    for (const auto& entry : s.large_objects) {
        if (!s.large_dead_pending(entry.first)) heads.push_back(entry.first);
    }
    for (uint32_t head : heads) fn(s.large_lo + static_cast<uintptr_t>(head) * kPageBytes + kHeaderBytes);
}

void Heap::verify() { detail::verify_heap(*this, "on request"); }

namespace detail {

namespace {

struct VerifyState {
    const char* when;
};

[[noreturn]] void verify_fail(const char* when, const std::string& what) {
    const std::string msg = std::string("heap verification ") + when + ": " + what;
    gc_fatal(msg.c_str());
}

std::string describe(uintptr_t owner) {
    char buf[160];
    if (owner == 0) {
        std::snprintf(buf, sizeof buf, "a root");
    } else {
        const ObjectHeader* h = header_of(owner);
        std::snprintf(buf, sizeof buf, "object %p (layout %u '%s', %u bytes)", reinterpret_cast<void*>(owner),
                      static_cast<unsigned>(h->layout), layout_descriptor(h->layout).name,
                      static_cast<unsigned>(h->size));
    }
    return buf;
}

void verify_visit(Tracer& t, uint64_t* slot, uint64_t word) {
    const auto& v = *static_cast<VerifyState*>(t.state());
    Heap& heap = t.heap();
    if (!heap.is_reference_tag(word)) return;
    const uintptr_t a = static_cast<uintptr_t>(word & kAddressMask);
    // An address outside the heap is not a reference to it (a host's
    // immortal data, say).
    if (!heap.contains(a)) return;
    if (!heap.is_valid_object(a)) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "slot %p holds 0x%016llx, inside the heap but not an object",
                      static_cast<void*>(slot), static_cast<unsigned long long>(word));
        verify_fail(v.when, describe(t.owner()) + ": " + buf);
    }
    if (t.owner_old() && heap.is_young(a)) {
        const HeapState& s = Collector::state(heap);
        const uint8_t* first = s.card_of(t.owner());
        const auto region_marked = [&s](uintptr_t addr) {
            return s.regions[(addr - s.mature_lo) >> kCardRegionShift] != 0;
        };
        bool remembered = *first == kCardDirty && region_marked(t.owner());
        if (!remembered && s.in_large(t.owner())) {
            // A large object is remembered card by card: the slot's own card.
            const auto at = reinterpret_cast<uintptr_t>(slot);
            remembered = at - t.owner() < header_of(t.owner())->size && *s.card_of(at) != kCardClean &&
                         region_marked(at);
        }
        if (!remembered) {
            char buf[200];
            std::snprintf(buf, sizeof buf,
                          "slot %p names young object %p but the owner's card is clean (a store without "
                          "a write barrier)",
                          static_cast<void*>(slot), reinterpret_cast<void*>(a));
            verify_fail(v.when, describe(t.owner()) + ": " + buf);
        }
    }
}

void check_header(const char* when, uintptr_t object, size_t max_total, bool young) {
    const ObjectHeader* h = header_of(object);
    char buf[200];
    if (h->size == 0 || (h->size % kGranuleBytes) != 0 || kHeaderBytes + h->size > max_total) {
        std::snprintf(buf, sizeof buf, "object %p has a bad size %u", reinterpret_cast<void*>(object),
                      static_cast<unsigned>(h->size));
        verify_fail(when, buf);
    }
    if (h->layout >= layout_count()) {
        std::snprintf(buf, sizeof buf, "object %p has an unregistered layout %u", reinterpret_cast<void*>(object),
                      static_cast<unsigned>(h->layout));
        verify_fail(when, buf);
    }
    if (h->forwarded()) {
        std::snprintf(buf, sizeof buf, "object %p is a forwarded copy still in a live space",
                      reinterpret_cast<void*>(object));
        verify_fail(when, buf);
    }
    if (young && (h->gc_bits & (kGcPinned | kGcLargeMarked))) {
        std::snprintf(buf, sizeof buf, "young object %p carries old-generation bits 0x%02x",
                      reinterpret_cast<void*>(object), static_cast<unsigned>(h->gc_bits));
        verify_fail(when, buf);
    }
}

} // namespace

void verify_heap(Heap& heap, const char* when) {
    HeapState& s = Collector::state(heap);
    VerifyState v{when};
    Tracer t(heap, Tracer::Purpose::Verify, s.base, s.base + s.reserve_bytes, &verify_visit, &weak_visit,
             &ephemeron_visit, &v);
    const size_t max_young = Collector::max_young_total(heap);
    heap.for_each_object([&](uintptr_t object) {
        if (heap.is_young(object)) {
            check_header(when, object, max_young, true);
            scan_object(t, object, false);
        } else if (s.in_mature(object)) {
            check_header(when, object, kMaxMediumObjectBytes, false);
            const uintptr_t block_end = s.block_base(s.block_index(object)) + kBlockBytes;
            if (object + header_of(object)->size > block_end) {
                verify_fail(when, describe(object) + " runs past the end of its block");
            }
            scan_object(t, object, true);
        } else {
            check_header(when, object, SIZE_MAX, false);
            scan_object(t, object, true);
        }
    });
    // The objects the stacks name now, each of which must be one of the
    // heap's; the collection's own list is left as it was.
    std::vector<uintptr_t> collection_list;
    collection_list.swap(s.stack_objects);
    gather_stack_objects(s, StackObjects::WithOld);
    visit_roots(s, t);
    s.stack_objects.swap(collection_list);
}

} // namespace detail

namespace {

struct GraphWalkState {
    const std::function<void(uintptr_t, uintptr_t)>* on_edge = nullptr;
    const std::function<void(uintptr_t, HeapRootKind)>* on_root = nullptr;
    HeapRootKind root_kind = HeapRootKind::Permanent;
};

void graph_walk_visit(Tracer& t, uint64_t* /*slot*/, uint64_t word) {
    auto* st = static_cast<GraphWalkState*>(t.state());
    Heap& heap = t.heap();
    if (!heap.is_reference_tag(word)) return;
    const uintptr_t a = static_cast<uintptr_t>(word & kAddressMask);
    if (!heap.contains(a) || !heap.is_valid_object(a)) return;
    if (t.owner() == 0) {
        if (st->on_root) (*st->on_root)(a, st->root_kind);
    } else {
        if (st->on_edge) (*st->on_edge)(t.owner(), a);
    }
}

void graph_walk_weak(Tracer&, uint64_t*, uint64_t) {}
void graph_walk_ephemeron(Tracer&, uint64_t*, uint64_t*, uint64_t, uint64_t) {}

} // namespace

void walk_heap_graph(
    Heap& heap,
    const std::function<void(uintptr_t object, size_t bytes, bool isYoung)>& on_object,
    const std::function<void(uintptr_t src, uintptr_t dst)>& on_edge,
    const std::function<void(uintptr_t target, HeapRootKind kind)>& on_root) {
    detail::HeapState& s = detail::Collector::state(heap);
    GraphWalkState st{&on_edge, &on_root, HeapRootKind::Permanent};
    Tracer t(heap, Tracer::Purpose::Full, s.base, s.base + s.reserve_bytes,
             &graph_walk_visit, &graph_walk_weak, &graph_walk_ephemeron, &st);

    // 1. Enumerate every live object and trace its strong outgoing references.
    heap.for_each_object([&](uintptr_t object) {
        const bool young = heap.is_young(object);
        if (on_object) on_object(object, header_of(object)->size, young);
        detail::scan_object(t, object, !young);
    });

    // 2. Enumerate roots by category (Permanent, RootSources, Stack/CoroFrames).
    std::vector<uintptr_t*> frame_roots;
    detail::append_frame_roots(s, frame_roots);
    std::vector<uintptr_t*> coro_slots;
    if (s.coro_frames) runtime::append_active_coro_roots(*s.coro_frames, coro_slots);

    t.set_owner(0, false);
    st.root_kind = HeapRootKind::Permanent;
    for (size_t i = 0; i < s.roots.size(); ++i) t.visit(s.roots[i]);

    st.root_kind = HeapRootKind::RootSource;
    for (size_t i = 0; i < s.sources.size(); ++i) {
        detail::RootSourceEntry& source = s.sources[i];
        if (source.fn) source.fn(t, source.context);
        else source.callable(t);
        t.set_owner(0, false);
    }

    st.root_kind = HeapRootKind::Stack;
    for (uintptr_t* slot : frame_roots) t.visit_ref(slot);
    for (uintptr_t* slot : coro_slots) t.visit_address(slot);

    std::vector<uintptr_t> saved_stack;
    saved_stack.swap(s.stack_objects);
    detail::gather_stack_objects(s, detail::StackObjects::WithOld);
    t.set_owner(0, false);
    for (const uintptr_t object : s.stack_objects) {
        uint64_t word = static_cast<uint64_t>(object) | s.heap.raw_address_tag();
        t.visit(&word);
    }
    s.stack_objects.swap(saved_stack);
}

} // namespace brass::gc
