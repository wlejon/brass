// Exhaustive BFS state-space model checker for gc::Heap's card-marking,
// incremental-marking, and lazy-sweep protocol:
//   - src/gc/heap_cards.cpp (scan_mature_cards, collect_dirty_cards)
//   - src/gc/heap_sweep_lazy.cpp (begin_sweep, sweep_block, complete_sweep)
//   - src/gc/heap_verify.cpp (remember_interior fast path)
//   - src/gc/heap_mark_incremental.cpp (start_cycle, mark_cycle, finish_cycle,
//     allocated_old, shade_stored)
//
// The checker explores all reachable interleavings of mutator allocations and
// stores, minor collections, incremental marking steps, and per-block lazy
// sweep steps on a small bounded heap, asserting five safety invariants on
// every reachable state. Fault-injection tests verify that removing any of
// the critical protocol guards (including the abe1f8e0 dirty-card-on-free bug)
// produces a minimal counterexample trace.

#include "test_framework.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

// Small bounded heap geometry:
//   - 2 mature blocks, each with 2 object slots sharing 1 card (so we cover
//     both multi-block reuse/free and shared-card live+dead objects).
//   - 2 young object slots.
//   - 2 mutator roots.
// Ref encoding:
//   0 = null
//   1..4 = old object id (block = (id-1)/2, slot = (id-1)%2)
//   5..6 = young object id (idx = id - 5)
constexpr uint8_t kBlocks = 2;
constexpr uint8_t kSlotsPerBlock = 2;
constexpr uint8_t kOldObjects = kBlocks * kSlotsPerBlock; // 4
constexpr uint8_t kYoungObjects = 2;
constexpr uint8_t kRoots = 2;
constexpr uint8_t kRefNull = 0;
constexpr uint8_t kFirstOld = 1;
constexpr uint8_t kFirstYoung = kFirstOld + kOldObjects; // 5

constexpr bool is_old_ref(uint8_t r) noexcept { return r >= kFirstOld && r < kFirstYoung; }
constexpr bool is_young_ref(uint8_t r) noexcept { return r >= kFirstYoung && r < kFirstYoung + kYoungObjects; }
constexpr uint8_t old_index(uint8_t r) noexcept { return static_cast<uint8_t>(r - kFirstOld); }
constexpr uint8_t young_index(uint8_t r) noexcept { return static_cast<uint8_t>(r - kFirstYoung); }
constexpr uint8_t block_of_old(uint8_t oi) noexcept { return static_cast<uint8_t>(oi / kSlotsPerBlock); }

// Mark color for incremental marking (per old object):
//   0 = White (unmarked)
//   1 = Grey  (marked, on mark stack)
//   2 = Black (marked, scanned)
enum MarkColor : uint8_t { White = 0, Grey = 1, Black = 2 };

struct FaultConfig {
    // abe1f8e0: sweep_block frees a block without clearing its dirty card.
    bool omit_card_clean_on_free = false;
    // scan_mature_cards forgets `if (unswept) starts &= marks`.
    bool omit_unswept_mark_mask = false;
    // Write barrier forgets `shade_stored` on old->old store during marking.
    bool omit_incremental_barrier = false;
    // start_marking forgets `complete_sweep()` before beginning the next cycle.
    bool omit_complete_sweep_on_start = false;
    // Minor GC during an open marking cycle forgets to shade a promoted young
    // object (heap_mark_incremental.cpp:23-26).
    bool omit_promote_shade = false;
};

struct HeapModelState {
    // Mature blocks
    uint8_t block_in_use = 0;      // bit b
    uint8_t block_unswept = 0;     // bit b
    uint8_t block_region = 0;      // bit b (s.regions[b])
    uint8_t block_card_dirty = 0;  // bit b (1 card per block holding 2 slots)

    // Old objects (4 slots)
    uint8_t old_start = 0;                      // bit oi (meta.starts)
    std::array<uint8_t, kOldObjects> old_color{}; // MarkColor
    std::array<uint8_t, kOldObjects> old_field{}; // 1 reference slot per old object

    // Young objects (2 slots)
    uint8_t young_alloc = 0;                         // bit yi
    std::array<uint8_t, kYoungObjects> young_field{}; // 1 reference slot per young object

    // Mutator roots (2 slots)
    std::array<uint8_t, kRoots> roots{};

    // Collector phase
    bool marking = false;

    bool operator==(const HeapModelState&) const noexcept = default;
};

struct StateHash {
    size_t operator()(const HeapModelState& s) const noexcept {
        uint64_t h = 1469598103934665603ULL;
        auto mix = [&](uint8_t v) {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix(s.block_in_use);
        mix(s.block_unswept);
        mix(s.block_region);
        mix(s.block_card_dirty);
        mix(s.old_start);
        for (uint8_t c : s.old_color) mix(c);
        for (uint8_t f : s.old_field) mix(f);
        mix(s.young_alloc);
        for (uint8_t f : s.young_field) mix(f);
        for (uint8_t r : s.roots) mix(r);
        mix(static_cast<uint8_t>(s.marking));
        return static_cast<size_t>(h);
    }
};

constexpr bool bit_test(uint8_t mask, uint8_t idx) noexcept { return ((mask >> idx) & 1u) != 0; }
constexpr void bit_set(uint8_t& mask, uint8_t idx) noexcept { mask = static_cast<uint8_t>(mask | (1u << idx)); }
constexpr void bit_clear(uint8_t& mask, uint8_t idx) noexcept { mask = static_cast<uint8_t>(mask & ~(1u << idx)); }

// Whether old object `oi` is live according to gc::Heap's queries
// (is_valid_object / find_object / card scan): in an unswept block, only
// marked starts are live.
bool old_is_live(const HeapModelState& s, uint8_t oi) noexcept {
    if (!bit_test(s.old_start, oi)) return false;
    const uint8_t b = block_of_old(oi);
    if (!bit_test(s.block_in_use, b)) return false;
    if (bit_test(s.block_unswept, b)) return s.old_color[oi] != White;
    return true;
}

bool ref_is_live(const HeapModelState& s, uint8_t r) noexcept {
    if (r == kRefNull) return true;
    if (is_old_ref(r)) return old_is_live(s, old_index(r));
    if (is_young_ref(r)) return bit_test(s.young_alloc, young_index(r));
    return false;
}

void shade_old(HeapModelState& s, uint8_t oi) noexcept {
    if (!old_is_live(s, oi)) return;
    if (s.old_color[oi] == White) s.old_color[oi] = Grey;
}

// Exact model of Heap::dirty_card(addr): marks both the card and its region.
void dirty_card_and_region(HeapModelState& s, uint8_t b) noexcept {
    bit_set(s.block_card_dirty, b);
    bit_set(s.block_region, b);
}

// Exact model of Heap::remember_interior(slot_in_old, value) fast path
// (src/gc/heap_verify.cpp:174-208):
//   - If value is old (during marking): shade_stored(value), no card touch.
//   - If value is young: if card is ALREADY dirty, return early WITHOUT
//     touching the region! Otherwise dirty card AND mark region.
void write_barrier_interior(HeapModelState& s, uint8_t owner_oi, uint8_t val, const FaultConfig& faults) noexcept {
    if (is_young_ref(val)) {
        const uint8_t b = block_of_old(owner_oi);
        if (bit_test(s.block_card_dirty, b)) return; // fast path!
        dirty_card_and_region(s, b);
    } else if (is_old_ref(val) && s.marking) {
        if (!faults.omit_incremental_barrier) shade_old(s, old_index(val));
    }
}

// Exact model of sweep_block(b) in src/gc/heap_sweep_lazy.cpp:74-118.
void sweep_block(HeapModelState& s, uint8_t b, const FaultConfig& faults) noexcept {
    if (!bit_test(s.block_unswept, b)) return;
    uint8_t live_count = 0;
    for (uint8_t slot = 0; slot < kSlotsPerBlock; ++slot) {
        const uint8_t oi = static_cast<uint8_t>(b * kSlotsPerBlock + slot);
        if (bit_test(s.old_start, oi) && s.old_color[oi] != White) {
            ++live_count;
        } else {
            bit_clear(s.old_start, oi);
            s.old_field[oi] = kRefNull;
        }
        s.old_color[oi] = White;
    }
    bit_clear(s.block_unswept, b);
    if (live_count == 0) {
        bit_clear(s.block_in_use, b);
        if (!faults.omit_card_clean_on_free) {
            bit_clear(s.block_card_dirty, b);
        }
    }
}

void complete_sweep(HeapModelState& s, const FaultConfig& faults) noexcept {
    for (uint8_t b = 0; b < kBlocks; ++b) {
        if (bit_test(s.block_unswept, b)) sweep_block(s, b, faults);
    }
}

// Allocates an old slot in a swept block (sweeping an unswept block first if
// needed, matching sweep_blocks_for_allocation). Returns kRefNull if full.
uint8_t alloc_old_slot(HeapModelState& s, const FaultConfig& faults, bool shade_if_marking) noexcept {
    // First look for a swept in-use block with a free slot, then a free block,
    // then sweep an unswept block.
    auto find_in_swept = [&]() -> uint8_t {
        for (uint8_t b = 0; b < kBlocks; ++b) {
            if (!bit_test(s.block_in_use, b) || bit_test(s.block_unswept, b)) continue;
            for (uint8_t slot = 0; slot < kSlotsPerBlock; ++slot) {
                const uint8_t oi = static_cast<uint8_t>(b * kSlotsPerBlock + slot);
                if (!bit_test(s.old_start, oi)) return oi;
            }
        }
        for (uint8_t b = 0; b < kBlocks; ++b) {
            if (!bit_test(s.block_in_use, b)) {
                bit_set(s.block_in_use, b);
                return static_cast<uint8_t>(b * kSlotsPerBlock);
            }
        }
        return UINT8_MAX;
    };

    uint8_t oi = find_in_swept();
    if (oi == UINT8_MAX) {
        for (uint8_t b = 0; b < kBlocks; ++b) {
            if (bit_test(s.block_unswept, b)) {
                sweep_block(s, b, faults);
                oi = find_in_swept();
                if (oi != UINT8_MAX) break;
            }
        }
    }
    if (oi == UINT8_MAX) return kRefNull;

    bit_set(s.old_start, oi);
    s.old_field[oi] = kRefNull;
    s.old_color[oi] = White;
    if (shade_if_marking && s.marking) {
        shade_old(s, oi);
        dirty_card_and_region(s, block_of_old(oi));
    }
    return static_cast<uint8_t>(kFirstOld + oi);
}

// Check all safety invariants on `s`. Returns empty string if valid.
std::string check_invariants(const HeapModelState& s, bool scanned_dead_object) {
    if (scanned_dead_object) {
        return "Inv4 violated: minor GC card scan traced a dead object in an unswept block";
    }

    // Inv3: No in-use block may have a dirty card while its region byte is 0
    // (remember_interior's fast path relies on dirty_card => region_marked).
    for (uint8_t b = 0; b < kBlocks; ++b) {
        if (bit_test(s.block_in_use, b) && bit_test(s.block_card_dirty, b) && !bit_test(s.block_region, b)) {
            return "Inv3 violated: in-use block " + std::to_string(b) +
                   " has a dirty card under an unmarked region";
        }
    }

    // Inv5: When neither marking nor sweeping, all mark bits must be clean.
    if (!s.marking && s.block_unswept == 0) {
        for (uint8_t oi = 0; oi < kOldObjects; ++oi) {
            if (s.old_color[oi] != White) {
                return "Inv5 violated: stale mark bit on old object " + std::to_string(oi) +
                       " outside marking/sweeping";
            }
        }
    }

    // Reachability walk from roots:
    //   Inv1: every reachable reference must name a live object.
    //   Inv2: every reachable live old object holding a young reference must
    //         have both its card dirty and its block's region marked.
    uint8_t seen_old = 0;
    uint8_t seen_young = 0;
    std::vector<uint8_t> work;
    for (uint8_t r : s.roots) {
        if (r == kRefNull) continue;
        if (!ref_is_live(s, r)) {
            return "Inv1 violated: root names dead/freed ref " + std::to_string(r);
        }
        work.push_back(r);
    }
    while (!work.empty()) {
        const uint8_t r = work.back();
        work.pop_back();
        if (is_old_ref(r)) {
            const uint8_t oi = old_index(r);
            if (bit_test(seen_old, oi)) continue;
            bit_set(seen_old, oi);
            const uint8_t target = s.old_field[oi];
            if (target != kRefNull) {
                if (!ref_is_live(s, target)) {
                    return "Inv1 violated: live old object " + std::to_string(oi) +
                           " points to dead/freed ref " + std::to_string(target);
                }
                if (is_young_ref(target)) {
                    const uint8_t b = block_of_old(oi);
                    if (!bit_test(s.block_card_dirty, b) || !bit_test(s.block_region, b)) {
                        return "Inv2 violated: live old object " + std::to_string(oi) +
                               " holds young ref " + std::to_string(target) +
                               " without dirty card + marked region";
                    }
                }
                work.push_back(target);
            }
        } else if (is_young_ref(r)) {
            const uint8_t yi = young_index(r);
            if (bit_test(seen_young, yi)) continue;
            bit_set(seen_young, yi);
            const uint8_t target = s.young_field[yi];
            if (target != kRefNull) {
                if (!ref_is_live(s, target)) {
                    return "Inv1 violated: live young object " + std::to_string(yi) +
                           " points to dead/freed ref " + std::to_string(target);
                }
                work.push_back(target);
            }
        }
    }
    return {};
}

// Exact model of MinorGC (scan_mature_cards + young trace + optional promotion).
// `promote_young` models tenure promotion of surviving young objects.
bool run_minor_gc(HeapModelState& s, const FaultConfig& faults, bool promote_young) noexcept {
    bool scanned_dead = false;
    uint8_t young_live = 0;
    std::vector<uint8_t> young_work;

    auto mark_young_ref = [&](uint8_t r) {
        if (is_young_ref(r)) {
            const uint8_t yi = young_index(r);
            if (bit_test(s.young_alloc, yi) && !bit_test(young_live, yi)) {
                bit_set(young_live, yi);
                young_work.push_back(yi);
            }
        }
    };

    // 1. Roots (young refs survive; during marking, roots are revisited at finish).
    for (uint8_t r : s.roots) mark_young_ref(r);

    // 2. Card scan (exact model of scan_mature_cards in src/gc/heap_cards.cpp:49-86).
    std::vector<uint8_t> redirty_blocks;
    for (uint8_t b = 0; b < kBlocks; ++b) {
        if (!bit_test(s.block_region, b)) continue;
        bit_clear(s.block_region, b);
        if (!bit_test(s.block_in_use, b)) continue;
        if (!bit_test(s.block_card_dirty, b)) continue;
        bit_clear(s.block_card_dirty, b);
        const bool unswept = bit_test(s.block_unswept, b);
        for (uint8_t slot = 0; slot < kSlotsPerBlock; ++slot) {
            const uint8_t oi = static_cast<uint8_t>(b * kSlotsPerBlock + slot);
            if (!bit_test(s.old_start, oi)) continue;
            const bool dead_unswept = unswept && (s.old_color[oi] == White);
            if (dead_unswept && !faults.omit_unswept_mark_mask) continue;
            if (dead_unswept) scanned_dead = true;
            const uint8_t target = s.old_field[oi];
            if (is_young_ref(target)) {
                mark_young_ref(target);
                redirty_blocks.push_back(b);
            } else if (is_old_ref(target) && s.marking) {
                // Minor GC during open cycle shades old referents of scanned cards.
                shade_old(s, old_index(target));
            }
        }
    }

    // 3. Drain young survivors transitively.
    while (!young_work.empty()) {
        const uint8_t yi = young_work.back();
        young_work.pop_back();
        mark_young_ref(s.young_field[yi]);
    }

    // 4. Re-dirty cards whose scanned objects still hold young refs.
    for (uint8_t b : redirty_blocks) dirty_card_and_region(s, b);

    // 5. Free unreached young objects.
    for (uint8_t yi = 0; yi < kYoungObjects; ++yi) {
        if (bit_test(s.young_alloc, yi) && !bit_test(young_live, yi)) {
            bit_clear(s.young_alloc, yi);
            s.young_field[yi] = kRefNull;
        }
    }

    // 6. Optional promotion of surviving young objects to old space.
    if (promote_young && young_live != 0) {
        std::array<uint8_t, kYoungObjects> remap{};
        for (uint8_t yi = 0; yi < kYoungObjects; ++yi) {
            if (!bit_test(young_live, yi)) continue;
            const uint8_t promoted = alloc_old_slot(s, faults, /*shade_if_marking=*/false);
            if (promoted == kRefNull) continue;
            const uint8_t poi = old_index(promoted);
            s.old_field[poi] = s.young_field[yi];
            if (s.marking && !faults.omit_promote_shade) {
                shade_old(s, poi);
                if (is_old_ref(s.old_field[poi])) {
                    shade_old(s, old_index(s.old_field[poi]));
                }
            }
            bit_clear(s.young_alloc, yi);
            s.young_field[yi] = kRefNull;
            remap[yi] = promoted;
        }
        auto rewrite = [&](uint8_t& ref) {
            if (is_young_ref(ref)) {
                const uint8_t nr = remap[young_index(ref)];
                if (nr != kRefNull) ref = nr;
            }
        };
        for (uint8_t& r : s.roots) rewrite(r);
        for (uint8_t oi = 0; oi < kOldObjects; ++oi) {
            if (!old_is_live(s, oi)) continue;
            rewrite(s.old_field[oi]);
            if (is_young_ref(s.old_field[oi])) dirty_card_and_region(s, block_of_old(oi));
        }
        for (uint8_t yi = 0; yi < kYoungObjects; ++yi) {
            if (bit_test(s.young_alloc, yi)) rewrite(s.young_field[yi]);
        }
    }

    return scanned_dead;
}

// Exact model of start_cycle(evacuate=false) in src/gc/heap_mark_incremental.cpp:278-331.
void run_start_marking(HeapModelState& s, const FaultConfig& faults) noexcept {
    if (!faults.omit_complete_sweep_on_start) {
        complete_sweep(s, faults);
    }
    s.marking = true;
    for (uint8_t r : s.roots) {
        if (is_old_ref(r)) shade_old(s, old_index(r));
    }
}

// Exact model of one grey object pop in mark_cycle.
bool run_mark_step(HeapModelState& s) noexcept {
    for (uint8_t oi = 0; oi < kOldObjects; ++oi) {
        if (s.old_color[oi] == Grey) {
            s.old_color[oi] = Black;
            const uint8_t target = s.old_field[oi];
            if (is_old_ref(target)) shade_old(s, old_index(target));
            return true;
        }
    }
    return false;
}

// Exact model of finish_cycle(rescan=true) (in-place finish, leaves cards & regions
// untouched, then calls begin_sweep() marking all in-use blocks unswept).
void run_finish_marking(HeapModelState& s) noexcept {
    // 1. Mark young in-place from roots + dirty cards (WITHOUT cleaning cards/regions!)
    //    and shade old referents reached from roots or live young objects.
    uint8_t young_marked = 0;
    std::vector<uint8_t> young_work;
    auto visit_in_place = [&](uint8_t r) {
        if (is_young_ref(r)) {
            const uint8_t yi = young_index(r);
            if (bit_test(s.young_alloc, yi) && !bit_test(young_marked, yi)) {
                bit_set(young_marked, yi);
                young_work.push_back(yi);
            }
        } else if (is_old_ref(r)) {
            shade_old(s, old_index(r));
        }
    };
    for (uint8_t r : s.roots) visit_in_place(r);
    for (uint8_t b = 0; b < kBlocks; ++b) {
        if (!bit_test(s.block_region, b) || !bit_test(s.block_in_use, b) || !bit_test(s.block_card_dirty, b)) {
            continue;
        }
        for (uint8_t slot = 0; slot < kSlotsPerBlock; ++slot) {
            const uint8_t oi = static_cast<uint8_t>(b * kSlotsPerBlock + slot);
            if (!old_is_live(s, oi)) continue;
            if (is_young_ref(s.old_field[oi])) visit_in_place(s.old_field[oi]);
        }
    }
    while (!young_work.empty()) {
        const uint8_t yi = young_work.back();
        young_work.pop_back();
        visit_in_place(s.young_field[yi]);
    }

    // 2. Drain remaining grey old objects.
    while (run_mark_step(s)) {
    }

    // 3. Reclaim unmarked young objects (in-place finish).
    for (uint8_t yi = 0; yi < kYoungObjects; ++yi) {
        if (bit_test(s.young_alloc, yi) && !bit_test(young_marked, yi)) {
            bit_clear(s.young_alloc, yi);
            s.young_field[yi] = kRefNull;
        }
    }

    // 4. begin_sweep(): every in-use mature block becomes unswept (keeping marks
    //    and cards intact until sweep_block visits it).
    s.marking = false;
    s.block_unswept = s.block_in_use;
}

struct ModelCheckResult {
    bool ok = true;
    size_t states_explored = 0;
    std::string violation;
    std::vector<std::string> counterexample_trace;
};

ModelCheckResult explore_gc_protocol(const FaultConfig& faults, size_t max_states = 400000) {
    struct Node {
        HeapModelState state;
        int parent = -1;
        std::string action;
    };

    std::vector<Node> nodes;
    nodes.reserve(16384);
    std::unordered_set<HeapModelState, StateHash> visited;
    visited.reserve(32768);

    HeapModelState init;
    nodes.push_back({init, -1, "init"});
    visited.insert(init);

    ModelCheckResult res;
    size_t head = 0;

    auto try_push = [&](const HeapModelState& next, int parent, std::string action, bool scanned_dead = false) -> bool {
        const std::string err = check_invariants(next, scanned_dead);
        if (!err.empty()) {
            res.ok = false;
            res.states_explored = nodes.size();
            res.violation = err;
            std::vector<std::string> trace;
            trace.push_back(std::move(action));
            for (int cur = parent; cur >= 0; cur = nodes[static_cast<size_t>(cur)].parent) {
                trace.push_back(nodes[static_cast<size_t>(cur)].action);
            }
            std::reverse(trace.begin(), trace.end());
            res.counterexample_trace = std::move(trace);
            return false;
        }
        if (visited.insert(next).second) {
            nodes.push_back({next, parent, std::move(action)});
        }
        return true;
    };

    while (head < nodes.size() && nodes.size() < max_states) {
        const HeapModelState cur = nodes[head].state;
        const int cur_idx = static_cast<int>(head);
        ++head;

        // 1. Allocate young object into root r
        for (uint8_t r = 0; r < kRoots; ++r) {
            if (cur.roots[r] != kRefNull) continue;
            for (uint8_t yi = 0; yi < kYoungObjects; ++yi) {
                if (bit_test(cur.young_alloc, yi)) continue;
                HeapModelState nxt = cur;
                bit_set(nxt.young_alloc, yi);
                nxt.young_field[yi] = kRefNull;
                nxt.roots[r] = static_cast<uint8_t>(kFirstYoung + yi);
                if (!try_push(nxt, cur_idx, "AllocYoung(r" + std::to_string(r) + ")")) return res;
                break; // symmetry: only allocate lowest free young slot
            }
        }

        // 2. Allocate old object into root r
        for (uint8_t r = 0; r < kRoots; ++r) {
            if (cur.roots[r] != kRefNull) continue;
            HeapModelState nxt = cur;
            const uint8_t obj = alloc_old_slot(nxt, faults, /*shade_if_marking=*/true);
            if (obj != kRefNull) {
                nxt.roots[r] = obj;
                if (!try_push(nxt, cur_idx, "AllocOld(r" + std::to_string(r) + "->" + std::to_string(obj) + ")")) {
                    return res;
                }
            }
        }

        // 3. Drop root r
        for (uint8_t r = 0; r < kRoots; ++r) {
            if (cur.roots[r] == kRefNull) continue;
            HeapModelState nxt = cur;
            nxt.roots[r] = kRefNull;
            if (!try_push(nxt, cur_idx, "DropRoot(r" + std::to_string(r) + ")")) return res;
        }

        // 4. Store root[src] into root[dst]'s field (mutator store + barrier)
        for (uint8_t dst = 0; dst < kRoots; ++dst) {
            const uint8_t owner = cur.roots[dst];
            if (owner == kRefNull) continue;
            for (uint8_t src = 0; src < kRoots; ++src) {
                if (src == dst) continue;
                const uint8_t val = cur.roots[src];
                if (val == kRefNull) continue;
                HeapModelState nxt = cur;
                if (is_old_ref(owner)) {
                    const uint8_t oi = old_index(owner);
                    if (nxt.old_field[oi] == val) continue;
                    nxt.old_field[oi] = val;
                    write_barrier_interior(nxt, oi, val, faults);
                    if (!try_push(nxt, cur_idx,
                                  "StoreOld(r" + std::to_string(dst) + "<-r" + std::to_string(src) + ")")) {
                        return res;
                    }
                } else if (is_young_ref(owner)) {
                    const uint8_t yi = young_index(owner);
                    if (nxt.young_field[yi] == val) continue;
                    nxt.young_field[yi] = val;
                    if (!try_push(nxt, cur_idx,
                                  "StoreYoung(r" + std::to_string(dst) + "<-r" + std::to_string(src) + ")")) {
                        return res;
                    }
                }
            }
        }

        // 4b. Load field from root[src] into empty root[dst], and clear field of root[dst]
        // (enables full tri-color graph mutation: A(black)<-B(white) while unlinking X(grey)->B).
        for (uint8_t src = 0; src < kRoots; ++src) {
            const uint8_t owner = cur.roots[src];
            if (owner == kRefNull) continue;
            const uint8_t val = is_old_ref(owner) ? cur.old_field[old_index(owner)]
                                                  : cur.young_field[young_index(owner)];
            if (val != kRefNull) {
                for (uint8_t dst = 0; dst < kRoots; ++dst) {
                    if (cur.roots[dst] != kRefNull) continue;
                    HeapModelState nxt = cur;
                    nxt.roots[dst] = val;
                    if (!try_push(nxt, cur_idx,
                                  "LoadField(r" + std::to_string(dst) + "<-r" + std::to_string(src) + ".f)")) {
                        return res;
                    }
                }
                HeapModelState nxt = cur;
                if (is_old_ref(owner)) nxt.old_field[old_index(owner)] = kRefNull;
                else nxt.young_field[young_index(owner)] = kRefNull;
                if (!try_push(nxt, cur_idx, "ClearField(r" + std::to_string(src) + ".f)")) return res;
            }
        }

        // 5. Minor GC (without promotion and with promotion)
        {
            HeapModelState nxt = cur;
            const bool dead_scan = run_minor_gc(nxt, faults, /*promote_young=*/false);
            if (!try_push(nxt, cur_idx, "MinorGC(keep)", dead_scan)) return res;
        }
        {
            HeapModelState nxt = cur;
            const bool dead_scan = run_minor_gc(nxt, faults, /*promote_young=*/true);
            if (!try_push(nxt, cur_idx, "MinorGC(promote)", dead_scan)) return res;
        }

        // 6. Incremental marking lifecycle: StartMarking / MarkStep / FinishMarking
        if (!cur.marking) {
            HeapModelState nxt = cur;
            run_start_marking(nxt, faults);
            if (!try_push(nxt, cur_idx, "StartMarking")) return res;
        } else {
            {
                HeapModelState nxt = cur;
                if (run_mark_step(nxt)) {
                    if (!try_push(nxt, cur_idx, "MarkStep")) return res;
                }
            }
            {
                HeapModelState nxt = cur;
                run_finish_marking(nxt);
                if (!try_push(nxt, cur_idx, "FinishMarking")) return res;
            }
        }

        // 7. Per-block lazy sweep step
        for (uint8_t b = 0; b < kBlocks; ++b) {
            if (!bit_test(cur.block_unswept, b)) continue;
            HeapModelState nxt = cur;
            sweep_block(nxt, b, faults);
            if (!try_push(nxt, cur_idx, "SweepBlock(" + std::to_string(b) + ")")) return res;
        }
    }

    res.states_explored = nodes.size();
    return res;
}

} // namespace

TEST_CASE("GC Protocol Model - exhaustive BFS verifies card marking, incremental marking, and lazy sweep") {
    const FaultConfig clean;
    const ModelCheckResult r = explore_gc_protocol(clean, 250000);
    if (!r.ok) {
        std::cerr << "Protocol violation: " << r.violation << "\nTrace:\n";
        for (const std::string& step : r.counterexample_trace) std::cerr << "  " << step << "\n";
    }
    CHECK(r.ok);
    CHECK(r.states_explored > 10000);
}

TEST_CASE("GC Protocol Model - catches abe1f8e0 dirty card surviving lazy sweep free") {
    FaultConfig f;
    f.omit_card_clean_on_free = true;
    const ModelCheckResult r = explore_gc_protocol(f, 50000);
    CHECK(!r.ok);
    CHECK(r.violation.find("Inv3") != std::string::npos || r.violation.find("Inv1") != std::string::npos ||
          r.violation.find("Inv2") != std::string::npos);
    CHECK(!r.counterexample_trace.empty());
}

TEST_CASE("GC Protocol Model - catches dead object scanned in unswept block on shared card") {
    FaultConfig f;
    f.omit_unswept_mark_mask = true;
    const ModelCheckResult r = explore_gc_protocol(f, 50000);
    CHECK(!r.ok);
    CHECK(r.violation.find("Inv4") != std::string::npos);
}

TEST_CASE("GC Protocol Model - catches missing incremental insertion write barrier") {
    FaultConfig f;
    f.omit_incremental_barrier = true;
    const ModelCheckResult r = explore_gc_protocol(f, 200000);
    CHECK(!r.ok);
    CHECK(r.violation.find("Inv1") != std::string::npos);
}

TEST_CASE("GC Protocol Model - catches missing complete_sweep before next marking cycle") {
    FaultConfig f;
    f.omit_complete_sweep_on_start = true;
    const ModelCheckResult r = explore_gc_protocol(f, 50000);
    CHECK(!r.ok);
    CHECK(r.violation.find("Inv5") != std::string::npos || r.violation.find("Inv1") != std::string::npos);
}

TEST_CASE("GC Protocol Model - catches missing shading of promoted objects during active marking") {
    // Models a minor GC promoting a young object held by a Black old object
    // during an open marking cycle without shading the promoted object.
    FaultConfig f;
    f.omit_promote_shade = true;
    const ModelCheckResult r = explore_gc_protocol(f, 200000);
    CHECK(!r.ok);
    CHECK(r.violation.find("Inv1") != std::string::npos);
}
