#include "test_framework.hpp"

#include <brass/codegen/emit_context.hpp>
#include <brass/codegen/linear_scan.hpp>
#include <brass/codegen/live_range.hpp>
#include <brass/gc/stack_map.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/loop_opt.hpp>
#include <brass/mir/parser.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/runtime/code_installer.hpp>
#include <brass/runtime/deopt.hpp>
#include <brass/runtime/multi_tier_pipeline.hpp>
#include <brass/target/aarch64/aarch64_emit.hpp>
#include <brass/target/aarch64/aarch64_isel.hpp>
#include <brass/target/calling_conv.hpp>
#include <brass/target/target.hpp>
#include <brass/target/x64/x64_isel.hpp>
#include <brass/verify/regalloc_verify.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

using namespace brass;
using namespace brass::codegen;
using namespace brass::verify;

namespace {

// ============================================================================
// 1. Bounded Exhaustive Moving-GC + Regalloc + StackMap + Deopt/OSR Model
// ============================================================================
//
// Models 3 virtual values across a compiled/interpreted function lifecycle:
//   v0: GcRef  (raw heap pointer to heap object 1; must track moving-GC epoch)
//   v1: Tagged (either a tagged heap ref to object 2 OR a tagged integer)
//   v2: I64    (raw unboxed integer; must NEVER be altered by GC relocation)
//
// Physical machine storage (5 slots):
//   0: CallerReg  (clobbered on every Call/Safepoint)
//   1: CalleeReg  (preserved across Calls; spilled to shadow root slot at GC)
//   2: GcSlot0    (stack slot marked as GC root)
//   3: GcSlot1    (stack slot marked as GC root)
//   4: NonGcSlot  (stack slot NOT marked as GC root)
//
// Semi-space moving GC:
//   Each heap object has a `gen` (current to-space generation, 1..4).
//   On GC collection: `heap_gen` advances (saturating at 4 in bounded model),
//   and ONLY locations listed in the active StackMap have their stored generation
//   updated from old_gen to new_gen (with Tagged checking its ref tag bit, while
//   raw GcRef unconditionally relocates!).
//
// Deopt / OSR:
//   - OSR Entry transfers interpreter values into compiled physical locations.
//   - Guard Deopt materializes a DeoptFrame from physical locations according
//     to the StateMap, optionally runs a GC while resuming in Tier 0, and
//     checks that EVERY logical value (and every live heap object's generation!)
//     matches ground truth.

enum class ProtoFault : uint8_t {
    None = 0,
    OmitSpilledGcRoot,           // Spilled GcRef omitted from StackMap -> stale pointer after GC!
    MisclassifyTaggedAsRawGcRef, // Tagged integer recorded as raw GcRef -> GC corrupts integer!
    LiveAcrossCallInCallerReg,   // Live value kept in CallerReg across call -> clobbered!
    AliasLiveSpillSlot,          // Two live values placed in same spill slot -> corruption!
    WrongDeoptSlotMapping,       // Deopt reads wrong physical location for v2 -> wrong value!
    StaleDeoptCopyAcrossGc,      // Deopt copies raw GcRef before GC without rooting copy -> stale ptr!
};

enum LocId : uint8_t {
    LOC_NONE = 0,
    LOC_CALLER = 1,
    LOC_CALLEE = 2,
    LOC_GCSLOT0 = 3,
    LOC_GCSLOT1 = 4,
    LOC_NONGCSLOT = 5,
    LOC_COUNT = 6
};

enum class ValKind : uint8_t {
    Empty = 0,
    GcRef = 1,
    TaggedRef = 2,
    TaggedInt = 3,
    RawInt = 4,
    Clobbered = 5,
};

struct Cell {
    ValKind kind = ValKind::Empty;
    uint8_t val = 0; // heap generation (for GcRef/TaggedRef) or integer payload (for Int)
    bool operator==(const Cell& o) const noexcept = default;
};

struct ProtoState {
    uint8_t mode = 0;      // 0 = Tier0 Interpreter, 1 = Compiled (OSR/Tier2), 2 = DeoptPendingGc
    uint8_t heap_gen = 1;  // Current valid to-space generation (1..4)
    uint8_t v1_is_ref = 1; // 1 = v1 holds TaggedRef, 0 = v1 holds TaggedInt(7)
    // Where each logical value v0(GcRef), v1(Tagged), v2(I64) is mapped in compiled mode:
    std::array<uint8_t, 3> loc = {LOC_NONE, LOC_NONE, LOC_NONE};
    // Actual contents of physical locations 1..5:
    std::array<Cell, LOC_COUNT> phys{};
    // Pending deopt frame copy (mode == 2):
    std::array<Cell, 3> deopt_copy{};

    bool operator==(const ProtoState& o) const noexcept = default;
};

struct ProtoStateHash {
    size_t operator()(const ProtoState& s) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t x) {
            h ^= x;
            h *= 1099511628211ULL;
        };
        mix(s.mode);
        mix(s.heap_gen);
        mix(s.v1_is_ref);
        for (uint8_t l : s.loc) mix(l);
        for (const Cell& c : s.phys) {
            mix(static_cast<uint8_t>(c.kind));
            mix(c.val);
        }
        for (const Cell& c : s.deopt_copy) {
            mix(static_cast<uint8_t>(c.kind));
            mix(c.val);
        }
        return static_cast<size_t>(h);
    }
};

struct ModelCheckResult {
    bool ok = true;
    size_t states_explored = 0;
    size_t transitions_explored = 0;
    std::string violation;
    std::vector<std::string> trace;
};

bool check_invariants(const ProtoState& s, std::string& err) {
    if (s.mode == 0) return true; // Interpreter holds canonical values

    auto verify_logical = [&](const std::array<Cell, 3>& vals, const char* ctx) -> bool {
        // v0 must be a valid GcRef pointing to current to-space heap_gen
        if (vals[0].kind != ValKind::GcRef || vals[0].val != s.heap_gen) {
            err = std::string(ctx) + ": v0(GcRef) corrupted or stale (kind=" +
                  std::to_string(static_cast<int>(vals[0].kind)) +
                  ", gen=" + std::to_string(vals[0].val) +
                  ", expected heap_gen=" + std::to_string(s.heap_gen) + ")";
            return false;
        }
        // v1 must match TaggedRef(heap_gen) or TaggedInt(7)
        if (s.v1_is_ref) {
            if (vals[1].kind != ValKind::TaggedRef || vals[1].val != s.heap_gen) {
                err = std::string(ctx) + ": v1(TaggedRef) corrupted or stale (kind=" +
                      std::to_string(static_cast<int>(vals[1].kind)) +
                      ", gen=" + std::to_string(vals[1].val) +
                      ", expected heap_gen=" + std::to_string(s.heap_gen) + ")";
                return false;
            }
        } else {
            if (vals[1].kind != ValKind::TaggedInt || vals[1].val != 7) {
                err = std::string(ctx) + ": v1(TaggedInt) corrupted (kind=" +
                      std::to_string(static_cast<int>(vals[1].kind)) +
                      ", val=" + std::to_string(vals[1].val) + ", expected 7)";
                return false;
            }
        }
        // v2 must always be RawInt(42)
        if (vals[2].kind != ValKind::RawInt || vals[2].val != 42) {
            err = std::string(ctx) + ": v2(RawInt) corrupted (kind=" +
                  std::to_string(static_cast<int>(vals[2].kind)) +
                  ", val=" + std::to_string(vals[2].val) + ", expected 42)";
            return false;
        }
        return true;
    };

    if (s.mode == 1) {
        std::array<Cell, 3> cur = {s.phys[s.loc[0]], s.phys[s.loc[1]], s.phys[s.loc[2]]};
        return verify_logical(cur, "compiled_frame");
    }
    if (s.mode == 2) {
        return verify_logical(s.deopt_copy, "deopt_frame");
    }
    return true;
}

bool loc_occupied_by_other(const ProtoState& s, uint8_t v_idx, uint8_t target_loc) noexcept {
    for (uint8_t i = 0; i < 3; ++i) {
        if (i != v_idx && s.loc[i] == target_loc) return true;
    }
    return false;
}

ModelCheckResult explore_gc_regalloc_deopt_protocol(ProtoFault fault) {
    ModelCheckResult res;
    std::unordered_map<ProtoState, size_t, ProtoStateHash> visited;
    struct Node {
        ProtoState state;
        int parent = -1;
        std::string action;
    };
    std::vector<Node> nodes;
    std::deque<size_t> q;

    auto enqueue = [&](const ProtoState& next, int parent, std::string action) -> bool {
        ++res.transitions_explored;
        std::string err;
        if (!check_invariants(next, err)) {
            res.ok = false;
            res.violation = std::move(err);
            std::vector<std::string> rev;
            rev.push_back(std::move(action));
            for (int p = parent; p >= 0; p = nodes[static_cast<size_t>(p)].parent) {
                if (!nodes[static_cast<size_t>(p)].action.empty()) {
                    rev.push_back(nodes[static_cast<size_t>(p)].action);
                }
            }
            std::reverse(rev.begin(), rev.end());
            res.trace = std::move(rev);
            return false;
        }
        if (visited.find(next) == visited.end()) {
            const size_t id = nodes.size();
            visited.emplace(next, id);
            nodes.push_back(Node{next, parent, std::move(action)});
            q.push_back(id);
            ++res.states_explored;
        }
        return true;
    };

    // Initial Tier-0 states (both v1 = TaggedRef and v1 = TaggedInt)
    for (uint8_t is_ref : {uint8_t(1), uint8_t(0)}) {
        ProtoState init;
        init.mode = 0;
        init.heap_gen = 1;
        init.v1_is_ref = is_ref;
        const size_t id = nodes.size();
        visited.emplace(init, id);
        nodes.push_back(Node{init, -1, is_ref ? "init(v1=TaggedRef)" : "init(v1=TaggedInt)"});
        q.push_back(id);
        ++res.states_explored;
    }

    while (!q.empty()) {
        const size_t cur_id = q.front();
        q.pop_front();
        const ProtoState s = nodes[cur_id].state;

        if (s.mode == 0) {
            // 1) Toggle v1 between TaggedRef and TaggedInt in Tier-0 interpreter
            {
                ProtoState n = s;
                n.v1_is_ref = s.v1_is_ref ? 0 : 1;
                if (!enqueue(n, static_cast<int>(cur_id), "tier0_toggle_v1_tag")) return res;
            }
            // 2) OSR entry into compiled frame: place v0 in GcSlot0, v1 in GcSlot1, v2 in NonGcSlot or CallerReg
            for (uint8_t v2_loc : {uint8_t(LOC_NONGCSLOT), uint8_t(LOC_CALLER)}) {
                ProtoState n = s;
                n.mode = 1;
                n.phys.fill(Cell{});
                n.loc = {LOC_GCSLOT0, LOC_GCSLOT1, v2_loc};
                n.phys[LOC_GCSLOT0] = Cell{ValKind::GcRef, s.heap_gen};
                n.phys[LOC_GCSLOT1] = s.v1_is_ref ? Cell{ValKind::TaggedRef, s.heap_gen}
                                                  : Cell{ValKind::TaggedInt, 7};
                n.phys[v2_loc] = Cell{ValKind::RawInt, 42};
                if (!enqueue(n, static_cast<int>(cur_id),
                             v2_loc == LOC_CALLER ? "osr_enter(v2=CallerReg)" : "osr_enter(v2=NonGcSlot)")) {
                    return res;
                }
            }
            continue;
        }

        if (s.mode == 1) {
            // 1) Regalloc move / reload / spill transitions between legal locations
            for (uint8_t vi = 0; vi < 3; ++vi) {
                for (uint8_t dst = 1; dst < LOC_COUNT; ++dst) {
                    if (dst == s.loc[vi]) continue;
                    // Type legality for spill slots: GC refs/tagged only in GC slots or regs;
                    // raw ints only in NonGcSlot or regs.
                    if ((vi == 0 || vi == 1) && dst == LOC_NONGCSLOT) continue;
                    if (vi == 2 && (dst == LOC_GCSLOT0 || dst == LOC_GCSLOT1)) continue;
                    // Unless Fault::AliasLiveSpillSlot is injected, forbid overwriting an occupied location.
                    const bool occupied = loc_occupied_by_other(s, vi, dst);
                    if (occupied) {
                        if (!(fault == ProtoFault::AliasLiveSpillSlot &&
                              (dst == LOC_GCSLOT0 || dst == LOC_GCSLOT1) && vi < 2)) {
                            continue;
                        }
                    }
                    ProtoState n = s;
                    const Cell val = n.phys[s.loc[vi]];
                    n.phys[dst] = val;
                    if (!loc_occupied_by_other(s, vi, s.loc[vi])) {
                        n.phys[s.loc[vi]] = Cell{};
                    }
                    n.loc[vi] = dst;
                    if (!enqueue(n, static_cast<int>(cur_id),
                                 "move(v" + std::to_string(vi) + "->loc" + std::to_string(dst) + ")")) {
                        return res;
                    }
                }
            }

            // 2) Safepoint + Call + Moving GC transition (when heap_gen < 4)
            if (s.heap_gen < 4) {
                // In sound regalloc, no live value sits in CallerReg across a call unless fault injected.
                const bool any_in_caller =
                    (s.loc[0] == LOC_CALLER || s.loc[1] == LOC_CALLER || s.loc[2] == LOC_CALLER);
                if (!any_in_caller || fault == ProtoFault::LiveAcrossCallInCallerReg) {
                    ProtoState n = s;
                    // Call ABI clobbers CallerReg!
                    n.phys[LOC_CALLER] = Cell{ValKind::Clobbered, 0};

                    // Moving GC advances heap generation!
                    const uint8_t old_gen = n.heap_gen;
                    const uint8_t new_gen = static_cast<uint8_t>(old_gen + 1);
                    n.heap_gen = new_gen;

                    // Apply StackMap root updates for v0 (GcRef) and v1 (Tagged):
                    auto gc_update_loc = [&](uint8_t loc_id, bool as_tagged) {
                        if (loc_id == LOC_NONE || loc_id == LOC_CALLER) return;
                        Cell& c = n.phys[loc_id];
                        if (as_tagged) {
                            // Tagged root tracer checks the tag bit before relocating!
                            if (c.kind == ValKind::TaggedRef && c.val == old_gen) {
                                c.val = new_gen;
                            }
                        } else {
                            // Raw GcRef tracer unconditionally treats word as heap pointer!
                            if (c.kind == ValKind::GcRef && c.val == old_gen) {
                                c.val = new_gen;
                            } else if (c.kind == ValKind::TaggedInt) {
                                // Misclassified tagged int treated as raw pointer gets corrupted!
                                c.val = static_cast<uint8_t>(c.val + 99);
                            }
                        }
                    };

                    const bool omit_v0 = (fault == ProtoFault::OmitSpilledGcRoot &&
                                          (n.loc[0] == LOC_GCSLOT0 || n.loc[0] == LOC_GCSLOT1));
                    if (!omit_v0) {
                        gc_update_loc(n.loc[0], /*as_tagged=*/false);
                    }
                    const bool misclassify_v1 = (fault == ProtoFault::MisclassifyTaggedAsRawGcRef);
                    gc_update_loc(n.loc[1], /*as_tagged=*/!misclassify_v1);

                    if (!enqueue(n, static_cast<int>(cur_id), "call_safepoint_moving_gc")) return res;
                }
            }

            // 3) Guard failure -> Deopt (materialize DeoptFrame and enter Tier-0 continuation)
            {
                ProtoState n = s;
                n.mode = 2;
                n.deopt_copy[0] = n.phys[n.loc[0]];
                n.deopt_copy[1] = n.phys[n.loc[1]];
                if (fault == ProtoFault::WrongDeoptSlotMapping) {
                    // Bug: read v0's slot instead of v2's slot for state-map entry #2!
                    n.deopt_copy[2] = n.phys[n.loc[0]];
                } else {
                    n.deopt_copy[2] = n.phys[n.loc[2]];
                }
                if (!enqueue(n, static_cast<int>(cur_id), "guard_fail_deopt")) return res;
            }
            continue;
        }

        if (s.mode == 2) {
            // Deopt Tier-0 continuation: a moving GC can run BEFORE/DURING Tier-0 resume!
            if (s.heap_gen < 4) {
                ProtoState n = s;
                const uint8_t old_gen = n.heap_gen;
                const uint8_t new_gen = static_cast<uint8_t>(old_gen + 1);
                n.heap_gen = new_gen;
                // Unless Fault::StaleDeoptCopyAcrossGc is injected, ThreadRootsScope roots
                // the materialized Tier-0 interpreter state so GC updates deopt_copy roots!
                if (fault != ProtoFault::StaleDeoptCopyAcrossGc) {
                    if (n.deopt_copy[0].kind == ValKind::GcRef && n.deopt_copy[0].val == old_gen) {
                        n.deopt_copy[0].val = new_gen;
                    }
                    if (n.deopt_copy[1].kind == ValKind::TaggedRef && n.deopt_copy[1].val == old_gen) {
                        n.deopt_copy[1].val = new_gen;
                    }
                }
                if (!enqueue(n, static_cast<int>(cur_id), "deopt_resume_moving_gc")) return res;
            }
            // Complete transition back to Tier-0 interpreter
            {
                ProtoState n = s;
                n.mode = 0;
                n.loc = {LOC_NONE, LOC_NONE, LOC_NONE};
                n.phys.fill(Cell{});
                n.deopt_copy.fill(Cell{});
                if (!enqueue(n, static_cast<int>(cur_id), "deopt_complete_tier0")) return res;
            }
        }
    }

    return res;
}

std::unique_ptr<Module> parse_verified_mir(std::string_view src) {
    DiagnosticReporter diag;
    auto mod = parse_module(src, &diag, "<regalloc_test>");
    REQUIRE(mod != nullptr);
    REQUIRE(!diag.has_errors());
    REQUIRE(verify_module(*mod, &diag));
    REQUIRE(!diag.has_errors());
    return mod;
}

constexpr std::string_view kConcretePipelineMir = R"(
module @regalloc_stackmap_deopt
extern @gc_helper
extern @pure_helper nocollect

func @deopt_stub(%a: i64, %g: gcref, %t: tagged, %h: f16) -> i64 {
bb0:
  ret %a
}

func @gc_pressure_and_guard(
    %g0: gcref, %g1: gcref, %t0: tagged, %h0: f16,
    %x0: i64, %x1: i64, %x2: i64, %x3: i64,
    %x4: i64, %x5: i64, %x6: i64, %x7: i64
) -> i64 {
bb0:
  %buf = alloca.tagged 16, 8
  store.tagged %buf, 0, %t0
  %a0 = add.i64 %x0, %x1
  %a1 = add.i64 %x2, %x3
  %a2 = add.i64 %x4, %x5
  %a3 = add.i64 %x6, %x7
  %b0 = xor.i64 %a0, %x2
  %b1 = xor.i64 %a1, %x4
  %b2 = xor.i64 %a2, %x6
  %b3 = xor.i64 %a3, %x0
  %c0 = sub.i64 %b0, %x3
  %c1 = sub.i64 %b1, %x5
  %c2 = sub.i64 %b2, %x7
  %c3 = sub.i64 %b3, %x1
  %d0 = add.i64 %c0, %a1
  %d1 = add.i64 %c1, %a2
  %d2 = add.i64 %c2, %a3
  %d3 = add.i64 %c3, %a0
  %k0 = iconst.i64 0
  %ok = ne.i64 %x0, %k0
  guard %ok, @deopt_stub, [%a0, %g0, %t0, %h0]
  %r0 = call.i64 @gc_helper(%g0, %t0)
  %rp = call.i64 @pure_helper(%a0)
  safepoint
  %r1 = call.i64 @gc_helper(%g1, %t0)
  %s0 = add.i64 %a0, %a1
  %s1 = add.i64 %a2, %a3
  %s2 = add.i64 %b0, %b1
  %s3 = add.i64 %b2, %b3
  %s4 = add.i64 %c0, %c1
  %s5 = add.i64 %c2, %c3
  %s6 = add.i64 %d0, %d1
  %s7 = add.i64 %d2, %d3
  %u0 = add.i64 %s0, %s1
  %u1 = add.i64 %s2, %s3
  %u2 = add.i64 %s4, %s5
  %u3 = add.i64 %s6, %s7
  %v0 = add.i64 %u0, %u1
  %v1 = add.i64 %u2, %u3
  %v2 = add.i64 %v0, %v1
  %v3 = add.i64 %v2, %r0
  %v4 = add.i64 %v3, %r1
  %v4b = add.i64 %v4, %rp
  %p0 = load.i64 %g0, 0
  %p1 = load.i64 %g1, 0
  %t0_bits = bitcast.i64.tagged %t0
  %v5 = add.i64 %v4b, %p0
  %v6 = add.i64 %v5, %p1
  %v7 = add.i64 %v6, %t0_bits
  ret %v7
}
)";

} // namespace

TEST_CASE("Formal Regalloc/GC/Deopt Protocol Model - Exhaustive Exploration & 6 Fault Injections") {
    // 1) Baseline sound protocol: exhaustive BFS must explore hundreds/thousands of states with 0 violations.
    const ModelCheckResult base = explore_gc_regalloc_deopt_protocol(ProtoFault::None);
    if (!base.ok) std::cerr << "Baseline violation: " << base.violation << "\n";
    CHECK(base.ok);
    CHECK(base.states_explored >= 700);
    CHECK(base.transitions_explored >= 1500);

    // 2) Every non-tautological fault MUST be caught with a concrete minimal counterexample trace!
    const std::array<std::pair<ProtoFault, const char*>, 6> faults = {{
        {ProtoFault::OmitSpilledGcRoot, "OmitSpilledGcRoot"},
        {ProtoFault::MisclassifyTaggedAsRawGcRef, "MisclassifyTaggedAsRawGcRef"},
        {ProtoFault::LiveAcrossCallInCallerReg, "LiveAcrossCallInCallerReg"},
        {ProtoFault::AliasLiveSpillSlot, "AliasLiveSpillSlot"},
        {ProtoFault::WrongDeoptSlotMapping, "WrongDeoptSlotMapping"},
        {ProtoFault::StaleDeoptCopyAcrossGc, "StaleDeoptCopyAcrossGc"},
    }};
    for (const auto& [fault, name] : faults) {
        const ModelCheckResult r = explore_gc_regalloc_deopt_protocol(fault);
        if (r.ok) {
            std::cerr << "Fault '" << name << "' was NOT caught!\n";
        }
        CHECK(!r.ok);
        CHECK(!r.violation.empty());
        CHECK(!r.trace.empty());
    }
}

TEST_CASE("Formal Regalloc/StackMap/Deopt - Live Concrete x64 And ARM64 Pipeline Verification") {
    auto mod = parse_verified_mir(kConcretePipelineMir);
    const Function* fn = mod->get_function("gc_pressure_and_guard");
    REQUIRE(fn != nullptr);

    // --- x86-64 SysV64 full pipeline ---
    {
        const Target target = Target::x64_linux();
        const CallingConvention cc = CallingConvention::sysv64();
        x64::X64ISel isel(target, cc);
        isel.set_callee_module(mod.get());
        auto pre_ra = isel.lower(*fn);
        REQUIRE(pre_ra != nullptr);
        pre_ra->sort_blocks_rpo();

        // Keep an unmodified pre-RA clone so verify_linear_scan_invariants recomputes liveness independently.
        auto post_ra = isel.lower(*fn);
        REQUIRE(post_ra != nullptr);
        post_ra->sort_blocks_rpo();

        LivenessAnalysis live(*post_ra);
        live.run();
        run_linear_scan_regalloc(*post_ra, live, cc);

        RegallocVerifyOptions opts;
        opts.verify_emitter_clobbers = true;
        opts.verify_stack_map_roundtrip = true;

        RegallocVerifyReport ra_rep = verify_linear_scan_invariants(*pre_ra, *post_ra, cc, opts);
        if (!ra_rep.ok) std::cerr << "x64 RA errors:\n" << ra_rep.format_summary() << "\n";
        CHECK(ra_rep.ok);
        CHECK(ra_rep.vregs_checked > 10);
        CHECK(ra_rep.gc_points_checked >= 3); // 2 calls + 1 safepoint

        EmitContext emitter(*post_ra, target);
        CompilationResult comp = emitter.compile();
        RegallocVerifyReport sm_rep =
            verify_emitted_stack_map(*post_ra, comp.stack_map, cc, &comp.frame_info, opts);
        if (!sm_rep.ok) std::cerr << "x64 StackMap errors:\n" << sm_rep.format_summary() << "\n";
        CHECK(sm_rep.ok);
        // Also verify emitted_frame == nullptr path reconstructs identical layout & offsets!
        RegallocVerifyReport sm_rep_null =
            verify_emitted_stack_map(*post_ra, comp.stack_map, cc, nullptr, opts);
        if (!sm_rep_null.ok) std::cerr << "x64 StackMap (null frame) errors:\n" << sm_rep_null.format_summary() << "\n";
        CHECK(sm_rep_null.ok);
        CHECK(sm_rep.stack_map_records_checked >= 4); // 2 gc calls + 1 nocollect call + 1 safepoint
        CHECK(sm_rep.stack_map_roots_checked >= 4);

        RegallocVerifyReport deopt_rep = verify_deopt_and_osr_contracts(*fn, *fn, post_ra.get());
        if (!deopt_rep.ok) std::cerr << "x64 Deopt errors:\n" << deopt_rep.format_summary() << "\n";
        CHECK(deopt_rep.ok);
        CHECK_EQ(deopt_rep.deopt_guards_checked, uint64_t(1));
    }

    // --- AArch64 Apple AAPCS64 full pipeline ---
    {
        const Target target = Target::aarch64_macos();
        const CallingConvention cc = CallingConvention::apple_aapcs64();
        aarch64::AArch64ISel isel(target, cc);
        isel.set_callee_module(mod.get());
        auto pre_ra = isel.lower(*fn);
        REQUIRE(pre_ra != nullptr);
        pre_ra->sort_blocks_rpo();

        auto post_ra = isel.lower(*fn);
        REQUIRE(post_ra != nullptr);
        post_ra->sort_blocks_rpo();

        LivenessAnalysis live(*post_ra);
        live.run();
        run_linear_scan_regalloc(*post_ra, live, cc);

        RegallocVerifyOptions opts;
        opts.verify_emitter_clobbers = true;
        opts.verify_stack_map_roundtrip = true;

        RegallocVerifyReport ra_rep = verify_linear_scan_invariants(*pre_ra, *post_ra, cc, opts);
        if (!ra_rep.ok) std::cerr << "ARM64 RA errors:\n" << ra_rep.format_summary() << "\n";
        CHECK(ra_rep.ok);
        CHECK(ra_rep.gc_points_checked >= 3);

        aarch64::AArch64EmitContext emitter(*post_ra, target);
        aarch64::AArch64CompilationResult comp = emitter.compile();
        RegallocVerifyReport sm_rep =
            verify_emitted_stack_map(*post_ra, comp.stack_map, cc, nullptr, opts);
        if (!sm_rep.ok) std::cerr << "ARM64 StackMap errors:\n" << sm_rep.format_summary() << "\n";
        CHECK(sm_rep.ok);
        CHECK(sm_rep.stack_map_records_checked >= 3);
        CHECK(sm_rep.stack_map_roots_checked >= 3);

        RegallocVerifyReport deopt_rep = verify_deopt_and_osr_contracts(*fn, *fn, post_ra.get());
        if (!deopt_rep.ok) std::cerr << "ARM64 Deopt errors:\n" << deopt_rep.format_summary() << "\n";
        CHECK(deopt_rep.ok);
        CHECK_EQ(deopt_rep.deopt_guards_checked, uint64_t(1));
    }
}

TEST_CASE("Formal Regalloc/StackMap/Deopt - Negative Mutations Caught Deterministically") {
    auto mod = parse_verified_mir(kConcretePipelineMir);
    const Function* fn = mod->get_function("gc_pressure_and_guard");
    REQUIRE(fn != nullptr);

    const Target target = Target::x64_linux();
    const CallingConvention cc = CallingConvention::sysv64();
    x64::X64ISel isel(target, cc);
    isel.set_callee_module(mod.get());
    auto pre_ra = isel.lower(*fn);
    auto post_ra = isel.lower(*fn);
    REQUIRE(pre_ra != nullptr);
    REQUIRE(post_ra != nullptr);
    pre_ra->sort_blocks_rpo();
    post_ra->sort_blocks_rpo();

    LivenessAnalysis live(*post_ra);
    live.run();
    run_linear_scan_regalloc(*post_ra, live, cc);

    EmitContext emitter(*post_ra, target);
    CompilationResult comp = emitter.compile();

    // Mutation 1: Drop a live GC root from an emitted StackMapRecord.
    {
        FunctionStackMap bad = comp.stack_map;
        bool dropped = false;
        for (auto& rec : bad.records) {
            if (!rec.roots.empty()) {
                rec.roots.pop_back();
                dropped = true;
                break;
            }
        }
        REQUIRE(dropped);
        RegallocVerifyReport rep = verify_emitted_stack_map(*post_ra, bad, cc, &comp.frame_info);
        CHECK(!rep.ok);
    }

    // Mutation 2: Flip GcRef <-> Tagged kind in a StackMapRecord.
    {
        FunctionStackMap bad = comp.stack_map;
        bool flipped = false;
        for (auto& rec : bad.records) {
            if (!rec.roots.empty()) {
                rec.roots[0].value = (rec.roots[0].value == StackMapValueKind::GcRef)
                    ? StackMapValueKind::Tagged
                    : StackMapValueKind::GcRef;
                flipped = true;
                break;
            }
        }
        REQUIRE(flipped);
        RegallocVerifyReport rep = verify_emitted_stack_map(*post_ra, bad, cc, &comp.frame_info);
        CHECK(!rep.ok);
    }

    // Mutation 3: Inject conflicting GcRef + Tagged root at the exact same offset directly into rec.roots.
    {
        FunctionStackMap bad = comp.stack_map;
        bool injected = false;
        for (auto& rec : bad.records) {
            if (!rec.roots.empty()) {
                StackMapRootLocation conflict = rec.roots[0];
                conflict.value = (conflict.value == StackMapValueKind::GcRef)
                    ? StackMapValueKind::Tagged
                    : StackMapValueKind::GcRef;
                rec.roots.push_back(conflict);
                injected = true;
                break;
            }
        }
        REQUIRE(injected);
        RegallocVerifyReport rep = verify_emitted_stack_map(*post_ra, bad, cc, &comp.frame_info);
        CHECK(!rep.ok);
    }

    // Mutation 4: Extra bogus non-live FrameSlot root injected into StackMapRecord.
    {
        FunctionStackMap bad = comp.stack_map;
        REQUIRE(!bad.records.empty());
        // Pick an offset inside slot_area not already rooted in record 0.
        int32_t bogus_off = bad.slot_area_lo;
        for (int32_t off = bad.slot_area_lo; off + 8 <= bad.slot_area_hi; off += 8) {
            bool used = false;
            for (const auto& r : bad.records[0].roots) {
                if (r.offset_from_rbp == off) { used = true; break; }
            }
            if (!used) { bogus_off = off; break; }
        }
        bad.records[0].roots.push_back(StackMapRootLocation::frame_slot(bogus_off, StackMapValueKind::GcRef));
        RegallocVerifyReport rep = verify_emitted_stack_map(*post_ra, bad, cc, &comp.frame_info);
        CHECK(!rep.ok);
    }

    // Mutation 5: Corrupt GuardExit deopt kind (GcRef -> Int64) and empty deopt_kinds in post-RA LIR.
    {
        auto bad_lir = isel.lower(*fn);
        bad_lir->sort_blocks_rpo();
        LivenessAnalysis live2(*bad_lir);
        live2.run();
        run_linear_scan_regalloc(*bad_lir, live2, cc);
        bool mutated = false;
        for (auto& blk : bad_lir->blocks) {
            for (auto& ip : blk->instructions) {
                if (ip && ip->opcode == LirOpcode::GuardExit && ip->deopt_kinds.size() >= 2) {
                    ip->deopt_kinds[1] = static_cast<uint8_t>(runtime::DeoptValueKind::Int64);
                    mutated = true;
                    break;
                }
            }
            if (mutated) break;
        }
        REQUIRE(mutated);
        RegallocVerifyReport rep = verify_deopt_and_osr_contracts(*fn, *fn, bad_lir.get());
        CHECK(!rep.ok);

        // Also clearing deopt_kinds completely must fail!
        for (auto& blk : bad_lir->blocks) {
            for (auto& ip : blk->instructions) {
                if (ip && ip->opcode == LirOpcode::GuardExit) ip->deopt_kinds.clear();
            }
        }
        RegallocVerifyReport rep_empty = verify_deopt_and_osr_contracts(*fn, *fn, bad_lir.get());
        CHECK(!rep_empty.ok);

        // Removing the GuardExit entirely must ALSO fail (bidirectional MIR guard -> GuardExit)!
        for (auto& blk : bad_lir->blocks) {
            blk->instructions.erase(
                std::remove_if(blk->instructions.begin(), blk->instructions.end(),
                               [](const auto& ip) { return ip && ip->opcode == LirOpcode::GuardExit; }),
                blk->instructions.end());
        }
        RegallocVerifyReport rep_missing = verify_deopt_and_osr_contracts(*fn, *fn, bad_lir.get());
        CHECK(!rep_missing.ok);
    }

    // Mutation 5b: Corrupted CalleeSavedReg offset_from_rbp must be caught by verify_emitted_stack_map!
    {
        auto bad_lir = isel.lower(*fn);
        bad_lir->sort_blocks_rpo();
        LivenessAnalysis live2(*bad_lir);
        live2.run();
        run_linear_scan_regalloc(*bad_lir, live2, cc);
        // Synthesize a CalleeSavedReg live_gcref on the first call, compile, and corrupt its offset.
        bool patched = false;
        for (auto& vi : bad_lir->vreg_table) {
            if (vi.vreg.is_gcref && vi.is_spilled) {
                vi.is_spilled = false;
                vi.assigned_spill_slot = -1;
                vi.assigned_preg = PReg::gpr(x64::GPR::RBX);
                bad_lir->frame.saved_callee_gprs |= x64::reg_mask(x64::GPR::RBX);
                patched = true;
                break;
            }
        }
        REQUIRE(patched);
        EmitContext em(*bad_lir, target);
        CompilationResult cr = em.compile();
        CHECK(verify_emitted_stack_map(*bad_lir, cr.stack_map, cc, &cr.frame_info).ok);
        bool corrupted = false;
        for (auto& rec : cr.stack_map.records) {
            for (auto& r : rec.roots) {
                if (r.kind == StackMapRootKind::CalleeSavedReg) {
                    r.offset_from_rbp += 8;
                    corrupted = true;
                    break;
                }
            }
            if (corrupted) break;
        }
        REQUIRE(corrupted);
        CHECK(!verify_emitted_stack_map(*bad_lir, cr.stack_map, cc, &cr.frame_info).ok);
    }

    // Mutation 6: Force two segment-interfering spilled VRegs onto the exact same spill slot
    // (updating BOTH vreg_table AND actual post-RA instruction SpillSlot operands)!
    {
        auto bad_lir = isel.lower(*fn);
        bad_lir->sort_blocks_rpo();
        LivenessAnalysis live2(*bad_lir);
        live2.run();
        run_linear_scan_regalloc(*bad_lir, live2, cc);

        LivenessAnalysis pre_live(*pre_ra);
        pre_live.run();
        auto segments_overlap = [](const LiveInterval& a, const LiveInterval& b) -> bool {
            for (const auto& sa : a.segments) {
                for (const auto& sb : b.segments) {
                    const uint32_t lo = std::max(sa.start, sb.start);
                    const uint32_t hi = std::min(sa.end, sb.end);
                    if (lo < hi) return true;
                }
            }
            return false;
        };
        std::vector<size_t> spilled_ids;
        for (size_t i = 0; i < bad_lir->vreg_table.size(); ++i) {
            if (bad_lir->vreg_table[i].is_spilled && !bad_lir->vreg_table[i].vreg.is_gcref) {
                spilled_ids.push_back(i);
            }
        }
        bool aliased = false;
        int32_t old_slot = -1, target_slot = -1;
        for (size_t a = 0; a < spilled_ids.size() && !aliased; ++a) {
            for (size_t b = a + 1; b < spilled_ids.size() && !aliased; ++b) {
                const auto& va = bad_lir->vreg_table[spilled_ids[a]];
                const auto& vb = bad_lir->vreg_table[spilled_ids[b]];
                const LiveInterval* iva = pre_live.get_interval(va.vreg);
                const LiveInterval* ivb = pre_live.get_interval(vb.vreg);
                if (iva && ivb && va.assigned_spill_slot != vb.assigned_spill_slot &&
                    segments_overlap(*iva, *ivb)) {
                    old_slot = vb.assigned_spill_slot;
                    target_slot = va.assigned_spill_slot;
                    bad_lir->vreg_table[spilled_ids[b]].assigned_spill_slot = target_slot;
                    aliased = true;
                }
            }
        }
        REQUIRE(aliased);
        for (auto& blk : bad_lir->blocks) {
            for (auto& ip : blk->instructions) {
                if (!ip) continue;
                for (auto& op : ip->defs) if (op.is_spill_slot() && op.spill_slot == old_slot) op.spill_slot = target_slot;
                for (auto& op : ip->uses) if (op.is_spill_slot() && op.spill_slot == old_slot) op.spill_slot = target_slot;
            }
        }
        RegallocVerifyOptions opts;
        opts.verify_emitter_clobbers = false;
        RegallocVerifyReport rep = verify_linear_scan_invariants(*pre_ra, *bad_lir, cc, opts);
        CHECK(!rep.ok);
    }
}

TEST_CASE("Formal Regalloc/StackMap/Deopt - Production Bug Regressions (64-bit IP Wrap, Sort, Root Conflict)") {
    // 1) 64-bit return_ip offset wraparound (> 4 GiB) MUST NOT falsely match a stack map record!
    FunctionStackMap fn_map;
    fn_map.function_name = "foo";
    fn_map.function_address = 0x100000000ULL;
    fn_map.code_size = 64;

    StackMapRecord r1;
    r1.instruction_offset = 16;
    r1.frame_size = 32;
    r1.add_root(StackMapRootLocation::frame_slot(-8, StackMapValueKind::GcRef));
    fn_map.add_record(r1);

    StackMapRecord r2;
    r2.instruction_offset = 64; // call at very end of function (return_ip == function_address + code_size)
    r2.frame_size = 32;
    fn_map.add_record(r2);
    fn_map.sort_records();

    // Exact hits succeed
    CHECK(fn_map.find_record_by_ip(fn_map.function_address + 16) != nullptr);
    CHECK(fn_map.find_record_by_ip(fn_map.function_address + 64) != nullptr);

    // 4 GiB wraparound MUST return nullptr (previously truncated to uint32_t(16) and matched r1!)
    const uintptr_t wrapped_ip = fn_map.function_address + (uintptr_t{1} << 32) + 16;
    CHECK(fn_map.find_record_by_ip(wrapped_ip) == nullptr);

    // Beyond code_size MUST return nullptr
    CHECK(fn_map.find_record_by_ip(fn_map.function_address + 80) == nullptr);

    // ModuleStackMap::find_record and find_function_by_ip must enforce the exact same 64-bit & code_size bounds
    ModuleStackMap mod_map;
    mod_map.add_function(fn_map);
    CHECK(mod_map.find_record(fn_map.function_address + 16) != nullptr);
    CHECK(mod_map.find_record(fn_map.function_address + 64) != nullptr);
    CHECK(mod_map.find_function_by_ip(fn_map.function_address + 64) != nullptr);
    CHECK(mod_map.find_record(wrapped_ip) == nullptr);
    CHECK(mod_map.find_function_by_ip(wrapped_ip) == nullptr);

    // 2) Appending an out-of-order record after sort_records() MUST invalidate records_sorted!
    StackMapRecord r0;
    r0.instruction_offset = 8;
    r0.frame_size = 32;
    fn_map.add_record(r0);
    CHECK(!fn_map.records_sorted);
    CHECK(fn_map.find_record_by_offset(8) != nullptr);
    CHECK(fn_map.find_record_by_offset(16) != nullptr);
    CHECK(fn_map.find_record_by_offset(64) != nullptr);

    // 3) StackMapRecord::add_root deduplicates by (kind, offset_from_rbp, reg) per stack_map contract.
    StackMapRecord dedup_rec;
    dedup_rec.add_root(StackMapRootLocation::frame_slot(-16, StackMapValueKind::GcRef));
    dedup_rec.add_root(StackMapRootLocation::frame_slot(-16, StackMapValueKind::GcRef));
    CHECK_EQ(dedup_rec.roots.size(), size_t(1));

    // 4) deopt_targets_valid must reject a null entry in a guard's state_map!
    {
        auto mod = parse_verified_mir(kConcretePipelineMir);
        Function* opt_fn = mod->get_function("gc_pressure_and_guard");
        REQUIRE(opt_fn != nullptr);
        auto tier0_mod = clone_module(*mod);
        const Function* tier0_fn = tier0_mod->get_function("gc_pressure_and_guard");
        REQUIRE(tier0_fn != nullptr);

        std::string why;
        CHECK(runtime::deopt_targets_valid(*opt_fn, tier0_fn, why));

        // Corrupt one state_map slot to nullptr.
        bool nulled = false;
        for (BasicBlock* bb : opt_fn->blocks()) {
            for (Instruction* inst : *bb) {
                if (inst && inst->opcode() == Opcode::guard && !inst->state_map().empty()) {
                    inst->state_map()[0] = nullptr;
                    nulled = true;
                    break;
                }
            }
            if (nulled) break;
        }
        REQUIRE(nulled);
        why.clear();
        CHECK(!runtime::deopt_targets_valid(*opt_fn, tier0_fn, why));
        CHECK(why.find("null") != std::string::npos);
    }

    // 5) tier_deopt::materialize must mask I8 (0xFF) and I16 (0xFFFF) dirty upper bits cleanly!
    {
        auto mod = parse_verified_mir(R"(
module @narrow_deopt

func @narrow_stub(%b: i8, %w: i16) -> i64 {
bb0:
  %b64 = zext.i64 %b
  %w64 = zext.i64 %w
  %sh = iconst.i64 16
  %ws = shl.i64 %w64, %sh
  %r = or.i64 %b64, %ws
  ret %r
}

func @narrow_guard(%b: i8, %w: i16) -> i64 {
bb0:
  %z = iconst.i32 0
  guard %z, @narrow_stub, [%b, %w]
  %r = iconst.i64 0
  ret %r
}
)");
        runtime::FunctionDispatchTable table;
        table.get_or_create("narrow_stub", mod->get_function("narrow_stub"));
        runtime::FunctionHandle* h =
            table.get_or_create("narrow_guard", mod->get_function("narrow_guard"));
        REQUIRE(h != nullptr);
        runtime::DeoptFrame frame;
        frame.resume_id = 0;
        // Inject dirty upper bits in both I8 and I16 slots (0xDEADBEEF0000AB42 & 0xCAFEBABE12345678).
        frame.push_value(0xDEADBEEF0000AB42ULL, runtime::DeoptValueKind::Int32);
        frame.push_value(0xCAFEBABE12345678ULL, runtime::DeoptValueKind::Int32);
        const uint64_t res = table.pipeline().resume_after_deopt(*h, frame, table);
        // Expected: (0x42) | (0x5678 << 16) == 0x56780042 (dirty upper bits stripped!).
        CHECK_EQ(res, uint64_t(0x56780042ULL));
    }
}

#ifdef BRASS_STANDALONE_TEST
BRASS_TEST_MAIN()
#endif
