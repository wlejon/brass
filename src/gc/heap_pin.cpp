// What the thread's stacks name stays where it is.
//
// Host code (an embedder's C++, a runtime's natives) holds references to heap
// objects in plain locals: on its stack, or in registers the compiler keeps
// them in. No stack map describes those frames, so a collection could not
// update such a reference when it moved the object, and the reference would
// name the dead copy afterwards. So every collection that moves young objects
// first reads the words of the thread's stacks, from where the collector was
// entered (at_scan_edge, the callee-saved registers stored where the scan sees
// them) to each stack's base, and of each switched-out fiber's stack from
// where it switched away.
// A word that, untagged or under one of the heap's reference tags, falls in
// a young object's payload (its start or anywhere inside; not its header,
// where the bounds of the spaces and of the object before it fall) names that
// object, and the object is pinned: the evacuation leaves it where it is,
// visits its slots as a root's (so what it names survives, and is updated),
// and keeps it young; it is a resident from then on (kGcResident), copied
// like any other young object by the first evacuation that does not find it
// named again (heap_collect.cpp, reclaim_young; GcState::in_from). A marking
// cycle's finish that leaves the young generation in place marks it, as a
// root (HeapState::stack_objects through visit_roots). Old objects never
// move, but a collection that marks the old generation (a full collection, a
// marking cycle's start and its finish's rescan) reads the stacks for them
// too, and a word naming an old object's payload marks it as a root: a raw
// reference in a local keeps whatever it names alive, old or young. A minor
// collection decides nothing old, so it passes over them.
//
// Generated frames are the exception, where their maps vouch for them. The
// scan first walks the generated frames exactly as visit_roots will
// (append_frame_roots, observed through StackFrameObserverScope), and in each
// one whose map the optimizing emitter wrote (it describes a slot area:
// FunctionStackMap::slot_area_lo/hi, the spill slots and the locals) it
// passes over that area and every frame-slot root the record at the frame's
// return address lists. A reference live across the frame's GC point is kept
// in one of those roots (a spill slot, or a word of an `alloca.tagged`;
// gc_contract.md 1.1), which visit_roots visits and updates, so any other
// word of the slot area is dead: a stale spill left by a value whose last
// use has passed, or a plain alloca's word (a resume twin's guard state,
// which the twin reads before its first GC point). Pinning from it kept a
// long-lived object young for as long as the frame lived, and every old
// object naming it on a dirty card. The rest of such a frame stays
// conservative: its callee-saved register save area (a caller's register,
// possibly a C++ caller's raw pointer), its outgoing argument and guard exit
// areas under the locals (what a helper or the deoptimizer reads), and
// whatever lies between frames. So do every frame no walk visits with a
// record (C++ frames, the interpreters', a frame at a return address without
// a record), and the whole of every frame whose map describes no slot area
// (the baseline tier's, a map encoded before version 2), whose roots then
// pin as well.
//
// The scan is otherwise conservative: a word that merely looks like such a
// reference (a number, a stale slot of a dead frame) keeps its object for
// that collection too. It never makes anything unsound, only something live a
// little longer. The collector keeps its own words out of what it reads: the
// scan starts above every frame of the collector's, whose slots may still
// hold what the last collection put there (the list it copied, which would
// live a collection longer, and be promoted), and of the registers it reads
// only the callee-saved ones, where a caller's references can be; the rest
// are the collector's scratch.

#include "heap_collection.hpp"

#include <brass/gc/stack_walker.hpp>

#include <algorithm>
#include <cstring>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define BRASS_PIN_NOINLINE __declspec(noinline)
#else
#define BRASS_PIN_NOINLINE __attribute__((noinline))
#endif

namespace brass::gc::detail {

namespace {

// More than any stack brass or a host makes: a span past it is a bound gone
// wrong, not a stack, and is not read.
constexpr uintptr_t kMaxStackSpan = uintptr_t{1} << 30;

using Range = std::pair<uintptr_t, uintptr_t>;  // [first, second)

struct StackScan {
    const Heap* heap;
    std::vector<uintptr_t>* candidates;
    bool old;  // old addresses too (StackObjects::WithOld)
    // The words the generated frames' maps describe, sorted and disjoint.
    const std::vector<Range>* described;
};

uintptr_t at(uintptr_t fp, int32_t offset) noexcept {
    return static_cast<uintptr_t>(static_cast<intptr_t>(fp) + offset);
}

// A frame the root walks visit, when its map is an optimizing emitter's (it
// has a slot area): the slot area, and the frame-slot roots of the record at
// its safepoint (a callee-saved register's root is the register's, and
// stays to the scan). Any other map's frame stays to the scan whole, its
// roots too: a baseline frame's, or one encoded before the slot area was.
void note_frame(uintptr_t fp, const FunctionStackMap& map, const StackMapRecord& record, void* ctx) {
    if (map.slot_area_lo >= map.slot_area_hi) return;
    auto& described = *static_cast<std::vector<Range>*>(ctx);
    described.emplace_back(at(fp, map.slot_area_lo), at(fp, map.slot_area_hi));
    for (const StackMapRootLocation& root : record.roots) {
        if (root.kind != StackMapRootKind::FrameSlot) continue;
        const uintptr_t slot = at(fp, root.offset_from_rbp);
        described.emplace_back(slot, slot + sizeof(uint64_t));
    }
}

void describe_generated_frames(const HeapState& s, std::vector<Range>& described) {
    {
        StackFrameObserverScope observe(&note_frame, &described);
        std::vector<uintptr_t*> slots;
        append_frame_roots(s, slots);
    }
    std::sort(described.begin(), described.end());
    size_t n = 0;
    for (const Range& r : described) {
        if (n > 0 && r.first <= described[n - 1].second) {
            described[n - 1].second = std::max(described[n - 1].second, r.second);
        } else {
            described[n++] = r;
        }
    }
    described.resize(n);
}

// Every word of [lo, hi) outside the described ranges that names an address
// in the young generation (and, when the scan asks for them, the old),
// untagged or under a reference tag.
#if defined(__clang__) || defined(__GNUC__)
__attribute__((no_sanitize("address")))
#endif
void scan_words(void* context, uintptr_t lo, uintptr_t hi) {
    auto& scan = *static_cast<StackScan*>(context);
    lo = (lo + sizeof(uint64_t) - 1) & ~(uintptr_t{sizeof(uint64_t)} - 1);
    if (hi <= lo || hi - lo > kMaxStackSpan) return;
    const Heap& heap = *scan.heap;
    const bool old = scan.old;
    const std::vector<Range>& described = *scan.described;
    auto skip = std::upper_bound(described.begin(), described.end(), lo,
                                 [](uintptr_t a, const Range& r) { return a < r.second; });
    for (uintptr_t p = lo; p + sizeof(uint64_t) <= hi; p += sizeof(uint64_t)) {
        while (skip != described.end() && skip->second <= p) ++skip;
        if (skip != described.end() && p >= skip->first) {
            // To the range's last word; the loop steps past it.
            p = ((skip->second + sizeof(uint64_t) - 1) & ~(uintptr_t{sizeof(uint64_t)} - 1)) - sizeof(uint64_t);
            continue;
        }
        const uint64_t word = *reinterpret_cast<const uint64_t*>(p);
        if ((word >> kTagShift) != 0 && !heap.is_reference_tag(word)) continue;
        const auto a = static_cast<uintptr_t>(word & kAddressMask);
        if (old ? heap.contains(a) : heap.is_young(a)) scan.candidates->push_back(a);
    }
}

// Sets the scan's edge at this frame, below its caller's, whose stored
// registers the scan therefore reads, and runs the work below it. Keep
// `marker` on the real hardware stack under ASan (never on ASan's
// heap-allocated FakeStack).
#if defined(__clang__) || defined(__GNUC__)
__attribute__((no_sanitize("address")))
#endif
BRASS_PIN_NOINLINE void run_below_edge(HeapState& s, void (*fn)(void*), void* ctx) {
    volatile uintptr_t marker = 0;
    struct Edge {
        HeapState& s;
        ~Edge() { s.scan_edge = 0; }
    } edge{s};
    s.scan_edge = reinterpret_cast<uintptr_t>(&marker);
    fn(ctx);
    marker = 1;
}

// Puts the callee-saved registers in this frame, where the scan reads them: a
// reference a caller keeps only in a register is seen too. Keep
// `registers` on the real hardware stack under ASan (never on ASan's
// heap-allocated FakeStack, which the scan does not walk).
#if defined(__clang__) || defined(__GNUC__)
__attribute__((no_sanitize("address")))
#endif
BRASS_PIN_NOINLINE void enter_collector(HeapState& s, void (*fn)(void*), void* ctx) {
#if defined(_WIN32) && defined(_M_X64)
    // Only the callee-saved registers (integer plus XMM6..XMM15 on Win64,
    // where MSVC may hold 64-bit/128-bit aggregates across calls): whatever
    // else the context holds is the collector's own scratch, and a stale
    // reference in it would keep its object.
    uintptr_t registers[28];
    {
        CONTEXT context;
        RtlCaptureContext(&context);
        registers[0] = context.Rbx;
        registers[1] = context.Rbp;
        registers[2] = context.Rsi;
        registers[3] = context.Rdi;
        registers[4] = context.R12;
        registers[5] = context.R13;
        registers[6] = context.R14;
        registers[7] = context.R15;
        std::memcpy(&registers[8], &context.Xmm6, 10 * sizeof(M128A));
        SecureZeroMemory(&context, sizeof(context));
    }
    // The address given out before the call, and read after it: the registers
    // are stored when the scan reads them.
    const void* volatile keep = registers;
    run_below_edge(s, fn, ctx);
    (void)keep;
#elif defined(_WIN32) && defined(_M_ARM64)
    uintptr_t registers[12];
    {
        CONTEXT context;
        RtlCaptureContext(&context);
        for (int i = 0; i < 10; ++i) registers[i] = context.X[19 + i];
        registers[10] = context.Fp;
        registers[11] = context.Lr;
        SecureZeroMemory(&context, sizeof(context));
    }
    const void* volatile keep = registers;
    run_below_edge(s, fn, ctx);
    (void)keep;
#elif defined(__x86_64__)
    uintptr_t registers[6];
    __asm__ __volatile__(
        "movq %%rbx, 0(%0)\n\t"
        "movq %%rbp, 8(%0)\n\t"
        "movq %%r12, 16(%0)\n\t"
        "movq %%r13, 24(%0)\n\t"
        "movq %%r14, 32(%0)\n\t"
        "movq %%r15, 40(%0)\n\t"
        :
        : "r"(registers)
        : "memory");
    run_below_edge(s, fn, ctx);
    __asm__ __volatile__("" : : "r"(registers) : "memory");
#elif defined(__aarch64__)
    uintptr_t registers[12];
    __asm__ __volatile__(
        "stp x19, x20, [%0, #0]\n\t"
        "stp x21, x22, [%0, #16]\n\t"
        "stp x23, x24, [%0, #32]\n\t"
        "stp x25, x26, [%0, #48]\n\t"
        "stp x27, x28, [%0, #64]\n\t"
        "stp x29, x30, [%0, #80]\n\t"
        :
        : "r"(registers)
        : "memory");
    run_below_edge(s, fn, ctx);
    __asm__ __volatile__("" : : "r"(registers) : "memory");
#else
#error "brass gc: no register capture for the stack scan on this architecture"
#endif
}

} // namespace

void at_scan_edge(HeapState& s, void (*fn)(void*), void* ctx) {
    if (s.scan_edge != 0) fn(ctx);
    else enter_collector(s, fn, ctx);
}

void gather_stack_objects(HeapState& s, StackObjects which) {
    if (s.scan_edge == 0) {
        // A verification or a graph walk a host asked for.
        at_scan_edge(s, [&] { gather_stack_objects(s, which); });
        return;
    }
    s.stack_objects.clear();
    std::vector<uintptr_t> candidates;
    candidates.reserve(256);
    std::vector<Range> described;
    describe_generated_frames(s, described);
    StackScan scan{&s.heap, &candidates, which == StackObjects::WithOld, &described};
    for_each_thread_stack(s.scan_edge, &scan_words, &scan);
    std::sort(candidates.begin(), candidates.end());
    candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
    // Each candidate to the object whose payload holds it
    // (young_object_containing, containing_object for the old spaces). An
    // address in an object's header is no reference to it (a reference is
    // the payload's address, or inside it) but the bound of a space or of the
    // object before it, which the collector's own frames hold: eden's base
    // would pin eden's first object.
    std::vector<uintptr_t>& objects = s.stack_objects;
    for (const uintptr_t a : candidates) {
        uintptr_t object = 0;
        if (s.heap.is_young(a)) {
            object = young_object_containing(s, a);
        } else {
            object = containing_object(s, a, false);
            if (object > a) object = 0;
        }
        if (object == 0) continue;
        if (objects.empty() || objects.back() != object) objects.push_back(object);
    }
    // Interior addresses of one object come in order, so adjacent duplicates
    // are all there are; sorted for the pinned list's sake.
    std::sort(objects.begin(), objects.end());
    objects.erase(std::unique(objects.begin(), objects.end()), objects.end());
}

void pin_stack_objects(GcState& g) {
    HeapState& s = g.s;
    if (!s.pinned.empty()) gc_fatal("an evacuation began with objects still pinned by the last");
    for (const uintptr_t object : s.stack_objects) {
        if (!g.heap.is_young(object) || !g.in_from(object)) continue;
        ObjectHeader* h = header_of(object);
        if (h->gc_bits & (kGcPinned | kGcForwarded)) continue;
        h->gc_bits = static_cast<uint8_t>(h->gc_bits | kGcPinned);
        s.pinned.push_back(object);
    }
    g.pinned_objects = s.pinned.size();
}

void scan_pinned(HeapState& s, Tracer& tracer) {
    for (const uintptr_t object : s.pinned) scan_object(tracer, object, false);
}

} // namespace brass::gc::detail
