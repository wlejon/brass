#include "test_framework.hpp"

#include <brass/gc/heap.hpp>
#include <brass/mir/proof_cert.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <string>
#include <unordered_set>
#include <vector>

using namespace brass;
using namespace brass::gc;

namespace {

// ============================================================================
// Exhaustive BFS Formal Protocol Model Checker for docs/gc_contract.md
//
// Models Brass's generational copying + incremental tricolor mark-sweep GC:
//   - Spaces: Free, Eden, Survivor, Old
//   - Tenure age (heap_collect.cpp:97-98: increment age first, promote if >= tenure_age)
//   - Remembered set (card_dirty) for Old -> Young edges
//   - Incremental tricolor marking (White/Grey/Black) with Dijkstra write barrier
//   - Both FullGC (evacuate + scan_pinned) and FinishMarking (in-place young
//     marking per heap_mark_incremental.cpp:190-220)
//   - Conservative pinning (pinned objects never move)
//   - BarrierCertKind::YoungGenBumpAlloc elision epoch (cleared at GC points)
//   - Weak reference settlement
// ============================================================================

constexpr int kNumObjs = 3;
constexpr int kNumRoots = 2;
constexpr uint8_t kTenureAge = 2;

enum class Space : uint8_t { Free = 0, Eden = 1, Survivor = 2, Old = 3 };
enum class Color : uint8_t { White = 0, Grey = 1, Black = 2 };

struct ModelObj {
    Space space = Space::Free;
    uint8_t age = 0;
    bool pinned = false;
    bool alloc_this_epoch = false; // Valid YoungGenBumpAlloc barrier-elision window
    bool card_dirty = false;
    Color color = Color::White;
    int8_t field = -1;             // -1 = null/non-ref, else 0..kNumObjs-1
    uint8_t addr_epoch = 0;        // Checked per-transition; excluded from canonical state key

    bool operator==(const ModelObj& o) const noexcept {
        return space == o.space &&
               age == o.age &&
               pinned == o.pinned &&
               alloc_this_epoch == o.alloc_this_epoch &&
               card_dirty == o.card_dirty &&
               color == o.color &&
               field == o.field;
    }
};

struct ModelState {
    std::array<ModelObj, kNumObjs> objs{};
    std::array<int8_t, kNumRoots> roots{-1, -1};
    int8_t weak_slot = -1;
    bool marking_open = false;

    bool operator==(const ModelState& o) const noexcept = default;
};

struct ModelStateHash {
    size_t operator()(const ModelState& s) const noexcept {
        uint64_t h = 1469598103934665603ULL;
        auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
        for (const auto& o : s.objs) {
            uint64_t w = static_cast<uint64_t>(o.space) |
                         (static_cast<uint64_t>(o.age) << 3) |
                         (static_cast<uint64_t>(o.pinned ? 1 : 0) << 6) |
                         (static_cast<uint64_t>(o.alloc_this_epoch ? 1 : 0) << 7) |
                         (static_cast<uint64_t>(o.card_dirty ? 1 : 0) << 8) |
                         (static_cast<uint64_t>(o.color) << 9) |
                         (static_cast<uint64_t>(static_cast<uint8_t>(o.field)) << 16);
            mix(w);
        }
        for (int8_t r : s.roots) mix(static_cast<uint8_t>(r));
        mix(static_cast<uint8_t>(s.weak_slot));
        mix(s.marking_open ? 1u : 0u);
        return static_cast<size_t>(h);
    }
};

struct ProtocolFaults {
    bool omit_old_to_young_card_dirty = false;
    bool omit_marking_shade_barrier = false;
    bool stale_bump_alloc_elision_epoch = false;
    bool drop_card_on_surviving_young = false;
    bool omit_pinned_young_old_scan = false;
};

bool is_young_space(Space s) noexcept {
    return s == Space::Eden || s == Space::Survivor;
}

std::array<bool, kNumObjs> compute_true_reachable(const ModelState& s) {
    std::array<bool, kNumObjs> live{};
    std::vector<int> work;
    for (int8_t r : s.roots) {
        if (r >= 0 && r < kNumObjs && s.objs[r].space != Space::Free && !live[r]) {
            live[r] = true;
            work.push_back(r);
        }
    }
    for (int i = 0; i < kNumObjs; ++i) {
        if (s.objs[i].space != Space::Free && s.objs[i].pinned && !live[i]) {
            live[i] = true;
            work.push_back(i);
        }
    }
    while (!work.empty()) {
        int u = work.back();
        work.pop_back();
        int8_t f = s.objs[u].field;
        if (f >= 0 && f < kNumObjs && s.objs[f].space != Space::Free && !live[f]) {
            live[f] = true;
            work.push_back(f);
        }
    }
    return live;
}

bool check_invariants(const ModelState& s, std::string& violation) {
    // 1. No dangling roots or weak_slot
    for (int r = 0; r < kNumRoots; ++r) {
        if (s.roots[r] >= 0 && s.objs[s.roots[r]].space == Space::Free) {
            violation = "dangling root[" + std::to_string(r) + "]";
            return false;
        }
    }
    if (s.weak_slot >= 0 && s.objs[s.weak_slot].space == Space::Free) {
        violation = "dangling weak_slot";
        return false;
    }

    for (int i = 0; i < kNumObjs; ++i) {
        const ModelObj& o = s.objs[i];
        if (o.space == Space::Free) continue;
        // 2. No dangling heap field
        if (o.field >= 0 && s.objs[o.field].space == Space::Free) {
            violation = "dangling heap reference from obj[" + std::to_string(i) + "]";
            return false;
        }
        // 3. Remembered-set completeness: Old -> Young MUST have card_dirty
        if (o.space == Space::Old && o.field >= 0 && is_young_space(s.objs[o.field].space)) {
            if (!o.card_dirty) {
                violation = "missing card_dirty on Old->Young edge obj[" + std::to_string(i) + "]";
                return false;
            }
        }
        // 4. Tricolor strong invariant during marking: no Black Old -> White Old
        if (s.marking_open && o.space == Space::Old && o.color == Color::Black &&
            o.field >= 0 && s.objs[o.field].space == Space::Old &&
            s.objs[o.field].color == Color::White) {
            violation = "tricolor violation: Black Old obj[" + std::to_string(i) + "] -> White Old";
            return false;
        }
        // 5. Outside an open marking cycle, all colors must be White
        if (!s.marking_open && o.color != Color::White) {
            violation = "non-White color outside marking cycle on obj[" + std::to_string(i) + "]";
            return false;
        }
        // 6. YoungGenBumpAlloc certificate invariant: alloc_this_epoch implies Eden
        if (o.alloc_this_epoch && o.space != Space::Eden) {
            violation = "stale alloc_this_epoch outside Eden on obj[" + std::to_string(i) + "]";
            return false;
        }
    }
    return true;
}

ModelState step_store(ModelState s, int obj, int8_t val, const ProtocolFaults& faults) {
    s.objs[obj].field = val;
    if (val < 0) return s; // ConstantOrNullRef / NonRefStore
    if (s.objs[obj].alloc_this_epoch) return s; // YoungGenBumpAlloc elision

    // Exact write_barrier(obj, val) from include/brass/gc/heap.hpp
    if (s.objs[obj].space == Space::Old) {
        if (is_young_space(s.objs[val].space)) {
            if (!faults.omit_old_to_young_card_dirty) {
                s.objs[obj].card_dirty = true;
            }
        } else if (s.marking_open && s.objs[val].space == Space::Old) {
            if (!faults.omit_marking_shade_barrier && s.objs[val].color == Color::White) {
                s.objs[val].color = Color::Grey;
            }
        }
    }
    return s;
}

ModelState step_minor_gc(ModelState s, const ProtocolFaults& faults, bool promote_all = false) {
    std::array<bool, kNumObjs> young_live{};
    std::vector<int> work;
    auto mark_if_young = [&](int8_t idx) {
        if (idx >= 0 && is_young_space(s.objs[idx].space) && !young_live[idx]) {
            young_live[idx] = true;
            work.push_back(idx);
        }
    };
    for (int8_t r : s.roots) mark_if_young(r);
    for (int i = 0; i < kNumObjs; ++i) {
        if (is_young_space(s.objs[i].space) && s.objs[i].pinned) mark_if_young(static_cast<int8_t>(i));
        if (s.objs[i].space == Space::Old && s.objs[i].card_dirty) {
            int8_t f = s.objs[i].field;
            mark_if_young(f);
            // heap_collect.cpp:193-198: when a marking cycle is open, dirty Old cards
            // cleaned by minor GC shade any Old target they hold.
            if (s.marking_open && f >= 0 && s.objs[f].space == Space::Old && s.objs[f].color == Color::White) {
                s.objs[f].color = Color::Grey;
            }
        }
    }
    while (!work.empty()) {
        int u = work.back();
        work.pop_back();
        mark_if_young(s.objs[u].field);
    }

    std::array<bool, kNumObjs> promoted_now{};
    for (int i = 0; i < kNumObjs; ++i) {
        ModelObj& o = s.objs[i];
        if (!faults.stale_bump_alloc_elision_epoch) {
            o.alloc_this_epoch = false;
        }
        if (is_young_space(o.space)) {
            if (!young_live[i]) {
                o = ModelObj{};
            } else if (!o.pinned) {
                ++o.addr_epoch;
                // Exact match to heap_collect.cpp:97-98:
                //   age = min(h->age() + 1, 7);
                //   young_enough = age < tenure_age;
                const uint8_t next_age = static_cast<uint8_t>(std::min<unsigned>(o.age + 1u, 7u));
                if (promote_all || next_age >= kTenureAge) {
                    o.space = Space::Old;
                    o.age = 0;
                    o.card_dirty = false;
                    o.color = s.marking_open ? Color::Grey : Color::White;
                    promoted_now[i] = true;
                } else {
                    o.age = next_age;
                    o.space = Space::Survivor;
                }
            }
        }
    }

    // Promoted objects scanned during open marking cycle shade their Old referents
    if (s.marking_open) {
        for (int i = 0; i < kNumObjs; ++i) {
            if (!promoted_now[i]) continue;
            int8_t f = s.objs[i].field;
            if (f >= 0 && s.objs[f].space == Space::Old && s.objs[f].color == Color::White) {
                s.objs[f].color = Color::Grey;
            }
        }
    }

    // Update remembered set (cards) per docs/gc_contract.md 1.4
    for (int i = 0; i < kNumObjs; ++i) {
        ModelObj& o = s.objs[i];
        if (o.space == Space::Old) {
            const bool points_young = (o.field >= 0 && is_young_space(s.objs[o.field].space));
            o.card_dirty = faults.drop_card_on_surviving_young ? false : points_young;
        }
    }

    if (s.weak_slot >= 0 && s.objs[s.weak_slot].space == Space::Free) {
        s.weak_slot = -1;
    }
    return s;
}

ModelState step_start_marking(ModelState s) {
    s.marking_open = true;
    for (int i = 0; i < kNumObjs; ++i) {
        if (s.objs[i].space == Space::Old) s.objs[i].color = Color::White;
    }
    for (int8_t r : s.roots) {
        if (r >= 0 && s.objs[r].space == Space::Old) s.objs[r].color = Color::Grey;
    }
    for (int i = 0; i < kNumObjs; ++i) {
        if (s.objs[i].space == Space::Old && s.objs[i].pinned) s.objs[i].color = Color::Grey;
    }
    return s;
}

ModelState step_mark_slice(ModelState s) {
    for (int i = 0; i < kNumObjs; ++i) {
        if (s.objs[i].space == Space::Old && s.objs[i].color == Color::Grey) {
            s.objs[i].color = Color::Black;
            int8_t f = s.objs[i].field;
            if (f >= 0 && s.objs[f].space == Space::Old && s.objs[f].color == Color::White) {
                s.objs[f].color = Color::Grey;
            }
            break;
        }
    }
    return s;
}

// Stop-the-world FullGC: evacuate young gen (promote_all=true), visit roots + scan_pinned,
// drain Grey, sweep White Old, preserve dirty cards if pinned young objects remain.
ModelState step_full_gc(ModelState s, const ProtocolFaults& faults) {
    s.marking_open = false;
    for (int i = 0; i < kNumObjs; ++i) {
        if (s.objs[i].space == Space::Old) s.objs[i].color = Color::White;
    }
    s = step_minor_gc(s, faults, /*promote_all=*/true);

    // Visit roots + pinned Old + scan_pinned Young (heap_mark_incremental.cpp:303)
    for (int8_t r : s.roots) {
        if (r >= 0 && s.objs[r].space == Space::Old) s.objs[r].color = Color::Grey;
    }
    for (int i = 0; i < kNumObjs; ++i) {
        if (s.objs[i].space == Space::Old && s.objs[i].pinned) {
            s.objs[i].color = Color::Grey;
        }
        if (!faults.omit_pinned_young_old_scan && is_young_space(s.objs[i].space)) {
            // Any young object remaining after promote_all evacuation is pinned in place;
            // scan_pinned visits its fields into Old.
            int8_t f = s.objs[i].field;
            if (f >= 0 && s.objs[f].space == Space::Old) {
                s.objs[f].color = Color::Grey;
            }
        }
    }

    // Drain Grey worklist to fixpoint
    bool progressed = true;
    while (progressed) {
        progressed = false;
        for (int i = 0; i < kNumObjs; ++i) {
            if (s.objs[i].space == Space::Old && s.objs[i].color == Color::Grey) {
                s.objs[i].color = Color::Black;
                progressed = true;
                int8_t f = s.objs[i].field;
                if (f >= 0 && s.objs[f].space == Space::Old && s.objs[f].color == Color::White) {
                    s.objs[f].color = Color::Grey;
                }
            }
        }
    }

    // Sweep White Old & reset surviving Old colors to White
    for (int i = 0; i < kNumObjs; ++i) {
        if (s.objs[i].space == Space::Old) {
            if (s.objs[i].color == Color::White) {
                s.objs[i] = ModelObj{};
            } else {
                s.objs[i].color = Color::White;
                const bool points_young = (s.objs[i].field >= 0 && is_young_space(s.objs[s.objs[i].field].space));
                s.objs[i].card_dirty = faults.drop_card_on_surviving_young ? false : points_young;
            }
        }
    }
    if (s.weak_slot >= 0 && s.objs[s.weak_slot].space == Space::Free) {
        s.weak_slot = -1;
    }
    return s;
}

// Incremental cycle finish: matches heap_mark_incremental.cpp:190-220 (`mark_young_in_place` +
// `full_reclaim` with `young_in_place = true`): marks young objects in place without moving
// or promoting them, rescans dirty cards of live Old objects, scans marked young objects'
// fields into Old, drains Grey to fixpoint, sweeps White Old + unmarked young.
ModelState step_finish_marking(ModelState s, const ProtocolFaults& faults) {
    std::array<bool, kNumObjs> young_marked{};
    std::array<bool, kNumObjs> young_scanned{};

    for (int i = 0; i < kNumObjs; ++i) {
        if (!faults.stale_bump_alloc_elision_epoch) {
            s.objs[i].alloc_this_epoch = false;
        }
    }

    auto mark_ref = [&](int8_t idx) {
        if (idx < 0 || idx >= kNumObjs) return;
        ModelObj& t = s.objs[idx];
        if (t.space == Space::Old && t.color == Color::White) {
            t.color = Color::Grey;
        } else if (is_young_space(t.space)) {
            young_marked[idx] = true;
        }
    };

    // 1. Visit roots + pinned objects (both Old and Young)
    for (int8_t r : s.roots) mark_ref(r);
    for (int i = 0; i < kNumObjs; ++i) {
        if (s.objs[i].space != Space::Free && s.objs[i].pinned) {
            mark_ref(static_cast<int8_t>(i));
        }
    }

    // 2. Rescan dirty cards of already-marked (Grey/Black) Old objects
    for (int i = 0; i < kNumObjs; ++i) {
        if (s.objs[i].space == Space::Old && s.objs[i].card_dirty &&
            s.objs[i].color != Color::White) {
            mark_ref(s.objs[i].field);
        }
    }

    // 3. Joint fixpoint drain over Grey Old and marked Young objects
    bool progressed = true;
    while (progressed) {
        progressed = false;
        for (int i = 0; i < kNumObjs; ++i) {
            if (s.objs[i].space == Space::Old && s.objs[i].color == Color::Grey) {
                s.objs[i].color = Color::Black;
                progressed = true;
                mark_ref(s.objs[i].field);
            } else if (is_young_space(s.objs[i].space) && young_marked[i] && !young_scanned[i]) {
                young_scanned[i] = true;
                progressed = true;
                if (!faults.omit_pinned_young_old_scan || !s.objs[i].pinned) {
                    mark_ref(s.objs[i].field);
                }
            }
        }
    }

    // 4. Reclaim White Old and unmarked Young; preserve dirty cards on surviving Old->Young
    for (int i = 0; i < kNumObjs; ++i) {
        ModelObj& o = s.objs[i];
        if (o.space == Space::Old) {
            if (o.color == Color::White) {
                o = ModelObj{};
            } else {
                o.color = Color::White;
            }
        } else if (is_young_space(o.space) && !young_marked[i]) {
            o = ModelObj{};
        }
    }
    for (int i = 0; i < kNumObjs; ++i) {
        if (s.objs[i].space == Space::Old) {
            const bool points_young = (s.objs[i].field >= 0 && is_young_space(s.objs[s.objs[i].field].space));
            s.objs[i].card_dirty = faults.drop_card_on_surviving_young ? false : points_young;
        }
    }

    if (s.weak_slot >= 0 && s.objs[s.weak_slot].space == Space::Free) {
        s.weak_slot = -1;
    }
    s.marking_open = false;
    return s;
}

struct ModelCheckResult {
    bool safe = true;
    bool exhausted = false;
    size_t states_explored = 0;
    std::string violation;
    std::vector<std::string> counterexample_trace;
};

ModelCheckResult explore_gc_protocol(
    const ProtocolFaults& faults,
    size_t max_states = 500000,
    bool include_pin_and_weak = true
) {
    ModelCheckResult res;
    struct Node {
        ModelState state;
        std::vector<std::string> trace;
    };

    std::unordered_set<ModelState, ModelStateHash> visited;
    std::deque<Node> queue;
    ModelState init;
    visited.insert(init);
    queue.push_back(Node{init, {}});

    while (!queue.empty() && visited.size() < max_states) {
        Node cur = std::move(queue.front());
        queue.pop_front();
        ++res.states_explored;

        std::string viol;
        if (!check_invariants(cur.state, viol)) {
            res.safe = false;
            res.violation = viol;
            res.counterexample_trace = std::move(cur.trace);
            return res;
        }

        const auto pre_live = compute_true_reachable(cur.state);

        auto push_next = [&](ModelState next, std::string action, bool check_liveness_preserved) -> bool {
            if (check_liveness_preserved) {
                for (int i = 0; i < kNumObjs; ++i) {
                    if (pre_live[i] && next.objs[i].space == Space::Free) {
                        res.safe = false;
                        res.violation = "live object obj[" + std::to_string(i) + "] lost during " + action;
                        res.counterexample_trace = cur.trace;
                        res.counterexample_trace.push_back(std::move(action));
                        return false;
                    }
                    if (cur.state.objs[i].pinned && cur.state.objs[i].space != Space::Free &&
                        next.objs[i].addr_epoch != cur.state.objs[i].addr_epoch) {
                        res.safe = false;
                        res.violation = "pinned object obj[" + std::to_string(i) + "] moved during " + action;
                        res.counterexample_trace = cur.trace;
                        res.counterexample_trace.push_back(std::move(action));
                        return false;
                    }
                }
                if (cur.state.weak_slot >= 0 && pre_live[cur.state.weak_slot] &&
                    next.weak_slot != cur.state.weak_slot) {
                    res.safe = false;
                    res.violation = "live weak_slot cleared prematurely during " + action;
                    res.counterexample_trace = cur.trace;
                    res.counterexample_trace.push_back(std::move(action));
                    return false;
                }
            }
            if (visited.insert(next).second) {
                std::vector<std::string> nt = cur.trace;
                nt.push_back(std::move(action));
                queue.push_back(Node{std::move(next), std::move(nt)});
            }
            return true;
        };

        // Allocate into first free slot (symmetry reduction keeps state space finite & exhaustive)
        int first_free = -1;
        for (int i = 0; i < kNumObjs; ++i) {
            if (cur.state.objs[i].space == Space::Free) { first_free = i; break; }
        }
        if (first_free >= 0) {
            for (int r = 0; r < kNumRoots; ++r) {
                ModelState n = cur.state;
                n.objs[first_free] = ModelObj{Space::Eden, 0, false, true, false, Color::White, -1, 0};
                n.roots[r] = static_cast<int8_t>(first_free);
                if (!push_next(std::move(n), "AllocYoung(" + std::to_string(first_free) + ",r" + std::to_string(r) + ")", false)) return res;

                ModelState nold = cur.state;
                nold.objs[first_free] = ModelObj{Space::Old, 0, false, false, true,
                                                 cur.state.marking_open ? Color::Grey : Color::White, -1, 0};
                nold.roots[r] = static_cast<int8_t>(first_free);
                if (!push_next(std::move(nold), "AllocOld(" + std::to_string(first_free) + ",r" + std::to_string(r) + ")", false)) return res;
            }
        }

        // Mutator stores between live objects (and nulling)
        for (int i = 0; i < kNumObjs; ++i) {
            if (cur.state.objs[i].space == Space::Free) continue;
            if (cur.state.objs[i].field != -1) {
                ModelState n = step_store(cur.state, i, -1, faults);
                if (!push_next(std::move(n), "Store(" + std::to_string(i) + ",null)", false)) return res;
            }
            for (int j = 0; j < kNumObjs; ++j) {
                if (cur.state.objs[j].space == Space::Free || cur.state.objs[i].field == j) continue;
                ModelState n = step_store(cur.state, i, static_cast<int8_t>(j), faults);
                if (!push_next(std::move(n), "Store(" + std::to_string(i) + "," + std::to_string(j) + ")", false)) return res;
            }
            if (include_pin_and_weak) {
                ModelState np = cur.state;
                np.objs[i].pinned = !np.objs[i].pinned;
                if (!push_next(std::move(np), (cur.state.objs[i].pinned ? "Unpin(" : "Pin(") + std::to_string(i) + ")", false)) return res;
                if (cur.state.weak_slot != i) {
                    ModelState nw = cur.state;
                    nw.weak_slot = static_cast<int8_t>(i);
                    if (!push_next(std::move(nw), "SetWeak(" + std::to_string(i) + ")", false)) return res;
                }
            }
        }

        // Drop roots
        for (int r = 0; r < kNumRoots; ++r) {
            if (cur.state.roots[r] >= 0) {
                ModelState n = cur.state;
                n.roots[r] = -1;
                if (!push_next(std::move(n), "DropRoot(r" + std::to_string(r) + ")", false)) return res;
            }
        }

        // GC transitions
        if (!push_next(step_minor_gc(cur.state, faults), "MinorGC", true)) return res;
        if (!cur.state.marking_open) {
            if (!push_next(step_start_marking(cur.state), "StartMarking", true)) return res;
            if (!push_next(step_full_gc(cur.state, faults), "FullGC", true)) return res;
        } else {
            if (!push_next(step_mark_slice(cur.state), "MarkSlice", true)) return res;
            if (!push_next(step_finish_marking(cur.state, faults), "FinishMarking", true)) return res;
        }
    }

    res.exhausted = queue.empty();
    return res;
}

} // namespace

TEST_CASE("GC Protocol Model Checker - Exhaustive Safety Proof of docs/gc_contract.md") {
    const ProtocolFaults clean{};
    // Exhaustive over the entire reachable state space (kNumObjs=3, kNumRoots=2, without pin/weak
    // first for full exhaustion, and with pin/weak at high budget + targeted pinned-young->old trace).
    const ModelCheckResult core_res = explore_gc_protocol(clean, 2000000, /*include_pin_and_weak=*/false);
    CHECK(core_res.safe);
    REQUIRE(core_res.exhausted);
    CHECK(core_res.states_explored > 1000u);

    // Bounded BFS with pinning and weak references enabled (500k state budget, zero violations).
    const ModelCheckResult full_res = explore_gc_protocol(clean, 500000, /*include_pin_and_weak=*/true);
    CHECK(full_res.safe);
    CHECK(full_res.states_explored > 50000u);

    // Explicit regression trace: Pinned Young -> Old across StartMarking -> FinishMarking and FullGC
    // (previously missed when FinishMarking evacuated young without scanning pinned young into Old).
    {
        ModelState s;
        s.objs[0] = ModelObj{Space::Eden, 0, false, true, false, Color::White, -1, 0};
        s.roots[0] = 0;
        s.objs[1] = ModelObj{Space::Old, 0, false, false, true, Color::White, -1, 0};
        s.roots[1] = 1;
        s = step_store(s, 0, 1, clean); // Young[0] -> Old[1]
        s.objs[0].pinned = true;
        s.roots[1] = -1; // Drop direct root to Old[1]; only reachable through pinned Young[0]!

        // Path A: StartMarking -> FinishMarking (in-place young marking)
        ModelState a = step_start_marking(s);
        a = step_finish_marking(a, clean);
        CHECK(a.objs[0].space == Space::Eden);
        CHECK(a.objs[1].space == Space::Old);
        std::string viol;
        CHECK(check_invariants(a, viol));

        // Path B: Stop-the-world FullGC (evacuate + scan_pinned)
        ModelState b = step_full_gc(s, clean);
        CHECK(b.objs[0].space == Space::Eden);
        CHECK(b.objs[1].space == Space::Old);
        CHECK(check_invariants(b, viol));
    }
}

TEST_CASE("GC Protocol Model Checker - Fault Injection Yields Minimal Counterexample Traces") {
    // 1. Missing Old->Young write barrier (card dirty)
    {
        ProtocolFaults f;
        f.omit_old_to_young_card_dirty = true;
        ModelCheckResult r = explore_gc_protocol(f, 20000);
        CHECK(!r.safe);
        CHECK(!r.counterexample_trace.empty());
    }

    // 2. Missing incremental marking shade barrier (Old->Old store while marking_open)
    {
        ProtocolFaults f;
        f.omit_marking_shade_barrier = true;
        ModelCheckResult r = explore_gc_protocol(f, 50000, /*include_pin_and_weak=*/false);
        CHECK(!r.safe);
        CHECK(!r.counterexample_trace.empty());
    }

    // 3. Stale YoungGenBumpAlloc barrier elision surviving past a GC point
    {
        ProtocolFaults f;
        f.stale_bump_alloc_elision_epoch = true;
        ModelCheckResult r = explore_gc_protocol(f, 20000);
        CHECK(!r.safe);
        CHECK(!r.counterexample_trace.empty());
    }

    // 4. Clearing remembered-set card unconditionally even when survivor stays young
    {
        ProtocolFaults f;
        f.drop_card_on_surviving_young = true;
        ModelCheckResult r = explore_gc_protocol(f, 20000);
        CHECK(!r.safe);
        CHECK(!r.counterexample_trace.empty());
    }

    // 5. Omitting scan_pinned on pinned young objects reaching Old objects
    {
        ProtocolFaults f;
        f.omit_pinned_young_old_scan = true;
        ModelCheckResult r = explore_gc_protocol(f, 50000, /*include_pin_and_weak=*/true);
        CHECK(!r.safe);
        CHECK(!r.counterexample_trace.empty());
    }
}

namespace {
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
void alloc_and_link_young(Heap& heap, LayoutId layout, uint64_t* root_old_slot) {
    uint64_t young_child = heap.allocate(16, layout);
    CHECK(heap.is_young(young_child));
    reinterpret_cast<uint64_t*>(young_child)[1] = 0xCAFEBABEULL;
    heap.store(*root_old_slot, 0, young_child); // Executes write_barrier (dirty_card)
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
void check_child_state(Heap& heap, uint64_t* root_old_slot, bool expect_old) {
    uint64_t child = Heap::load(*root_old_slot, 0);
    CHECK(child != 0);
    CHECK(heap.is_valid_object(child));
    if (expect_old) {
        CHECK(heap.is_old(child));
    } else {
        CHECK(heap.is_young(child));
    }
    CHECK_EQ(reinterpret_cast<uint64_t*>(child)[1], 0xCAFEBABEULL);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
void scrub_stack_words() {
    volatile uint64_t pad[64] = {};
    (void)pad[0];
}
} // namespace

TEST_CASE("GC Protocol Refinement - Concrete Replay Against Live brass::gc::Heap") {
    HeapConfig cfg;
    cfg.eden_bytes = 256u << 10;
    cfg.survivor_bytes = 128u << 10;
    cfg.tenure_age = 2;
    cfg.verify = true;
    Heap heap(cfg);

    // Layout: 2 words, word 0 is a heap reference, word 1 is an integer tag
    const LayoutId node_layout = mask_layout(/*pointer_mask=*/1ULL, /*type_tag=*/1);

    uint64_t root_old = 0;
    uint64_t root_pinned = 0;
    heap.add_root(&root_old);
    heap.add_root(&root_pinned);

    // 1. Old -> Young write barrier across minor GCs:
    //    With tenure_age=2 (heap_collect.cpp:97-98: age=age+1; young_enough = age < 2):
    //    Minor #1 (age 0->1): survives in Survivor (still young), remembered set keeps it alive.
    //    Minor #2 (age 1->2 >= 2): promotes to Old.
    root_old = heap.allocate(16, node_layout, kAllocOld);
    CHECK(heap.is_old(root_old));
    alloc_and_link_young(heap, node_layout, &root_old);
    scrub_stack_words();

    heap.collect(CollectionKind::Minor);
    check_child_state(heap, &root_old, /*expect_old=*/false);
    scrub_stack_words();

    heap.collect(CollectionKind::Minor);
    check_child_state(heap, &root_old, /*expect_old=*/true);

    // 2. Pinned object stability across minor and full collections
    root_pinned = heap.allocate(16, node_layout, kAllocPinned);
    const uintptr_t pinned_addr = root_pinned;
    heap.collect(CollectionKind::Minor);
    heap.collect(CollectionKind::Full);
    CHECK_EQ(root_pinned, pinned_addr);

    // 3. Incremental marking tricolor write-barrier preservation (Old -> Old store mid-cycle)
    uint64_t target_old = heap.allocate(16, node_layout, kAllocOld);
    reinterpret_cast<uint64_t*>(target_old)[1] = 0x123456789ABCDEF0ULL;
    uint64_t tmp_root = target_old;
    heap.add_root(&tmp_root);

    heap.start_marking();
    (void)heap.mark_slice(1000000);
    heap.store(root_old, 0, tmp_root);
    tmp_root = 0;
    heap.remove_root(&tmp_root);
    heap.finish_marking();

    const uint64_t survived = Heap::load(root_old, 0);
    CHECK(survived != 0);
    CHECK(heap.is_valid_object(survived));
    CHECK_EQ(reinterpret_cast<uint64_t*>(survived)[1], 0x123456789ABCDEF0ULL);

    // 4. Young -> Old edge across in-place finish_marking (live replay of the 7-step trace)
    uint64_t young_holder = heap.allocate(16, node_layout);
    uint64_t old_leaf = heap.allocate(16, node_layout, kAllocOld);
    reinterpret_cast<uint64_t*>(old_leaf)[1] = 0x0BADF00DCAFE1234ULL;
    heap.store(young_holder, 0, old_leaf);
    uint64_t holder_root = young_holder;
    heap.add_root(&holder_root);
    old_leaf = 0; // Drop direct reference to old_leaf; reachable ONLY via young_holder!
    young_holder = 0;

    heap.start_marking();
    (void)heap.mark_slice(1000000);
    heap.finish_marking();
    const uint64_t leaf_after = Heap::load(holder_root, 0);
    CHECK(leaf_after != 0);
    CHECK(heap.is_valid_object(leaf_after));
    CHECK_EQ(reinterpret_cast<uint64_t*>(leaf_after)[1], 0x0BADF00DCAFE1234ULL);
    heap.remove_root(&holder_root);

    heap.remove_root(&root_pinned);
    heap.remove_root(&root_old);
}

#ifdef BRASS_STANDALONE_TEST
BRASS_TEST_MAIN()
#endif
