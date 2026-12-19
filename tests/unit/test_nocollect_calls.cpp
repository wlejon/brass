#include "test_framework.hpp"
#include <brass/brass.hpp>
#include <brass/codegen/linear_scan.hpp>
#include <brass/codegen/live_range.hpp>
#include <brass/mir/inliner.hpp>
#include <brass/mir/interrupt_poll.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/target/aarch64/aarch64_isel.hpp>
#include <brass/target/x64/x64_isel.hpp>
#include <memory>
#include <string>

// A call whose callee reaches no GC point (SymbolRole::NoCollect or Pure: the
// LIR's no_gc_point) is no GC point to the register allocator: a reference
// live across it keeps a register, and the call records no roots. A
// reference that also spans a call that can collect is in its slot at that
// call, and for its whole life when the hot path makes such calls.
// A function declared nocollect must itself reach no GC point, which the
// verifier checks, and it gets no interrupt polls.

using namespace brass;
using namespace brass::codegen;

namespace {

// %t (tagged) is live across the call to @g and read after it.
const char* kAcross = R"(module @m

func @g(%a: i64) -> i64 {
entry:
  %r = add.i64 %a, %a
  ret %r
}

func @f(%x: i64) -> i64 {
entry:
  %t = bitcast.tagged.i64 %x
  %c = call.i64 @g(%x)
  %u = bitcast.i64.tagged %t
  %r = xor.i64 %u, %c
  ret %r
}
)";

// %t is live across a call to @g and then across a call to @h.
const char* kAcrossTwo = R"(module @m

func @g(%a: i64) -> i64 {
entry:
  %r = add.i64 %a, %a
  ret %r
}

func @h(%a: i64) -> i64 {
entry:
  %r = mul.i64 %a, %a
  ret %r
}

func @f(%x: i64) -> i64 {
entry:
  %t = bitcast.tagged.i64 %x
  %c = call.i64 @g(%x)
  %d = call.i64 @h(%c)
  %u = bitcast.i64.tagged %t
  %r = xor.i64 %u, %d
  ret %r
}
)";

struct Allocated {
    std::unique_ptr<Module> mod;
    std::unique_ptr<LirFunction> lir;
};

// @f lowered for x64 SysV or aarch64 AAPCS64 and allocated, with the calls to
// the symbols in `quiet` marked as reaching no GC point (what the object
// writer's mark_no_gc_calls does for a nocollect callee).
Allocated allocate(const char* text, bool aarch64, std::initializer_list<const char*> quiet) {
    Allocated out;
    out.mod = parse_module(text);
    REQUIRE(out.mod != nullptr);
    Function* fn = out.mod->get_function("f");
    REQUIRE(fn != nullptr);
    fn->rebuild_cfg_predecessors();
    if (aarch64) {
        brass::aarch64::AArch64ISel isel(Target::aarch64_linux(), CallingConvention::aapcs64());
        out.lir = isel.lower(*fn);
    } else {
        brass::x64::X64ISel isel(Target::x64_linux(), CallingConvention::sysv64());
        out.lir = isel.lower(*fn);
    }
    REQUIRE(out.lir != nullptr);
    out.lir->sort_blocks_rpo();
    for (auto& b : out.lir->blocks) {
        for (auto& inst : b->instructions) {
            if (!inst->is_call()) continue;
            for (const char* q : quiet) {
                if (inst->callee_symbol == q) inst->no_gc_point = true;
            }
        }
    }
    LivenessAnalysis liveness(*out.lir);
    liveness.run();
    LinearScanAllocator regalloc(*out.lir, liveness, aarch64 ? CallingConvention::aapcs64() : CallingConvention::sysv64());
    regalloc.allocate();
    return out;
}

size_t slot_moves(const LirFunction& fn) {
    size_t n = 0;
    for (const auto& b : fn.blocks) {
        for (const auto& inst : b->instructions) {
            if (inst->is_call()) continue;
            bool slot = false;
            for (const auto& d : inst->defs) slot = slot || d.is_spill_slot();
            for (const auto& u : inst->uses) slot = slot || u.is_spill_slot();
            if (slot) ++n;
        }
    }
    return n;
}

size_t call_roots(const LirFunction& fn) {
    size_t n = 0;
    for (const auto& b : fn.blocks) {
        for (const auto& inst : b->instructions) {
            if (inst->is_call()) n += inst->live_gcrefs.size();
        }
    }
    return n;
}

} // namespace

TEST_CASE("nocollect - a tagged value live across a no-GC call keeps a register") {
    for (bool aarch64 : {false, true}) {
        Allocated gc = allocate(kAcross, aarch64, {});
        CHECK(slot_moves(*gc.lir) >= 1u);
        CHECK(call_roots(*gc.lir) >= 1u);
        Allocated quiet = allocate(kAcross, aarch64, {"g"});
        CHECK_EQ(slot_moves(*quiet.lir), size_t(0));
        CHECK_EQ(call_roots(*quiet.lir), size_t(0));
    }
}

TEST_CASE("nocollect - a value that also spans a collecting call keeps its slot") {
    for (bool aarch64 : {false, true}) {
        // @g reaches no GC point, @h may: %t spans both, so its slot.
        Allocated one = allocate(kAcrossTwo, aarch64, {"g"});
        CHECK(slot_moves(*one.lir) >= 1u);
        CHECK(call_roots(*one.lir) >= 1u);
        Allocated both = allocate(kAcrossTwo, aarch64, {"g", "h"});
        CHECK_EQ(slot_moves(*both.lir), size_t(0));
    }
}

namespace {

// %t (tagged) is read on the hot path after a call only the cold arm makes.
const char* kAcrossCold = R"(module @m

func @g(%a: i64) -> i64 {
entry:
  %r = add.i64 %a, %a
  ret %r
}

func @f(%x: i64, %c: i64) -> i64 {
entry:
  %t = bitcast.tagged.i64 %x
  %z = iconst.i64 0
  %lt = slt.i64 %c, %z
  br_if %lt, slow, join(%z)
slow:
  %r = call.i64 @g(%c)
  br join(%r)
join(%m: i64):
  %u = bitcast.i64.tagged %t
  %s = xor.i64 %u, %m
  ret %s
}
)";

}  // namespace

// A reference live across a collecting call is in its slot at the call, where
// the stack map names it, and no register holds it there. When only a cold
// path makes the call, the hot path keeps the reference in a register: it is
// stored before the call and read back after it, both on the cold path.
TEST_CASE("nocollect - a reference only a cold path's call crosses keeps a register on the hot path") {
    for (bool aarch64 : {false, true}) {
        Allocated a;
        a.mod = parse_module(kAcrossCold);
        REQUIRE(a.mod != nullptr);
        Function* fn = a.mod->get_function("f");
        REQUIRE(fn != nullptr);
        for (BasicBlock* bb : fn->blocks()) {
            if (bb->name() == "slow") bb->set_cold();
        }
        fn->rebuild_cfg_predecessors();
        if (aarch64) {
            brass::aarch64::AArch64ISel isel(Target::aarch64_linux(), CallingConvention::aapcs64());
            a.lir = isel.lower(*fn);
        } else {
            brass::x64::X64ISel isel(Target::x64_linux(), CallingConvention::sysv64());
            a.lir = isel.lower(*fn);
        }
        REQUIRE(a.lir != nullptr);
        a.lir->sort_blocks_rpo();
        LivenessAnalysis liveness(*a.lir);
        liveness.run();
        LinearScanAllocator regalloc(*a.lir, liveness,
                                     aarch64 ? CallingConvention::aapcs64() : CallingConvention::sysv64());
        regalloc.allocate();

        size_t hot_slot_moves = 0;
        size_t cold_slot_writes = 0;
        size_t cold_slot_reads = 0;
        size_t roots = 0;
        bool seen_call = false;
        for (const auto& b : a.lir->blocks) {
            for (const auto& inst : b->instructions) {
                if (inst->is_call()) {
                    seen_call = true;
                    roots += inst->live_gcrefs.size();
                    for (const auto& v : inst->live_gcrefs) {
                        const auto& info = a.lir->get_vreg_info(v);
                        CHECK(info.is_spilled);
                        CHECK(info.assigned_spill_slot >= 0);
                    }
                    continue;
                }
                bool writes = false;
                bool reads = false;
                for (const auto& d : inst->defs) writes = writes || d.is_spill_slot();
                for (const auto& u : inst->uses) reads = reads || u.is_spill_slot();
                if (b->cold) {
                    // The store is ahead of the call, the reload behind it.
                    if (writes && !seen_call) ++cold_slot_writes;
                    if (reads && seen_call) ++cold_slot_reads;
                } else if (writes || reads) {
                    ++hot_slot_moves;
                }
            }
        }
        CHECK_EQ(roots, size_t(1));
        CHECK_EQ(hot_slot_moves, size_t(0));
        CHECK(cold_slot_writes >= 1u);
        CHECK(cold_slot_reads >= 1u);
    }
}

TEST_CASE("nocollect - a declared nocollect callee compiles and runs with the reference in a register") {
    auto mod = parse_module(kAcrossTwo);
    REQUIRE(mod != nullptr);
    mod->add_symbol_role("g", SymbolRole::NoCollect);
    mod->add_symbol_role("h", SymbolRole::NoCollect);
    REQUIRE(verify_module(*mod));
    JitExecutionEngine jit;
    REQUIRE(jit.compile_and_load(*mod));
    auto fn = jit.get_function_ptr<int64_t (*)(int64_t)>("f");
    REQUIRE(fn != nullptr);
    // Small-integer bits: no pointer a stack map could be asked to trace.
    for (int64_t x : {int64_t{3}, int64_t{-8}, int64_t{1} << 40}) CHECK_EQ(fn(x), x ^ ((x + x) * (x + x)));
}

namespace {

// @quiet is declared nocollect below; what its body may contain.
std::unique_ptr<Module> nocollect_body(const char* body) {
    std::string text = "module @m\n\nfunc @loud(%a: i64) -> i64 {\nentry:\n  ret %a\n}\n\n"
                       "func @calm(%a: i64) -> i64 {\nentry:\n  ret %a\n}\n\n"
                       "func @quiet(%a: i64, %p: ptr) -> i64 {\nentry:\n";
    text += body;
    text += "}\n";
    auto mod = parse_module(text);
    REQUIRE(mod != nullptr);
    mod->add_symbol_role("quiet", SymbolRole::NoCollect);
    mod->add_symbol_role("calm", SymbolRole::NoCollect);
    return mod;
}

} // namespace

TEST_CASE("nocollect - the verifier refuses a GC point in a nocollect body") {
    auto fine = nocollect_body("  %r = call.i64 @calm(%a)\n  %s = add.i64 %r, %a\n  ret %s\n");
    CHECK(verify_module(*fine));
    auto direct = nocollect_body("  %r = call.i64 @loud(%a)\n  ret %r\n");
    CHECK_FALSE(verify_module(*direct));
    auto indirect = nocollect_body("  %r = call_indirect.i64 %p(%a)\n  ret %r\n");
    CHECK_FALSE(verify_module(*indirect));
    auto safepoint = nocollect_body("  safepoint\n  ret %a\n");
    CHECK_FALSE(verify_module(*safepoint));
}

TEST_CASE("nocollect - a nocollect function's loops get no interrupt poll") {
    const char* text = R"(module @m

func @spin(%n: i64) -> i64 {
entry:
  br loop(%n)
loop(%i: i64):
  %one = iconst.i64 1
  %j = sub.i64 %i, %one
  %zero = iconst.i64 0
  %more = sgt.i64 %j, %zero
  br_if %more, loop(%j), done(%j)
done(%r: i64):
  ret %r
}
)";
    auto mod = parse_module(text);
    REQUIRE(mod != nullptr);
    mod->set_pinned_tls_register(true);
    mod->set_interrupt_poll(64, "handler");
    Function* fn = mod->get_function("spin");
    REQUIRE(fn != nullptr);
    fn->rebuild_cfg_predecessors();
    CHECK(needs_interrupt_polls(*fn));
    mod->add_symbol_role("spin", SymbolRole::NoCollect);
    CHECK_FALSE(needs_interrupt_polls(*fn));
}

// Inlined, its loop would be the caller's, and be polled there.
TEST_CASE("nocollect - a nocollect function's loop is not inlined into a polled function") {
    const char* text = R"(module @m

func @spin(%n: i64) -> i64 {
entry:
  br loop(%n)
loop(%i: i64):
  %one = iconst.i64 1
  %j = sub.i64 %i, %one
  %zero = iconst.i64 0
  %more = sgt.i64 %j, %zero
  br_if %more, loop(%j), done(%j)
done(%r: i64):
  ret %r
}

func @twice(%n: i64) -> i64 {
entry:
  %r = add.i64 %n, %n
  ret %r
}

func @f(%n: i64) -> i64 {
entry:
  %a = call.i64 @spin(%n)
  %b = call.i64 @twice(%a)
  ret %b
}
)";
    // The calls left in @f: to @spin and to @twice.
    auto calls_left = [&](bool polled, bool nocollect) {
        auto mod = parse_module(text);
        REQUIRE(mod != nullptr);
        if (polled) {
            mod->set_pinned_tls_register(true);
            mod->set_interrupt_poll(64, "handler");
        }
        if (nocollect) {
            mod->add_symbol_role("spin", SymbolRole::NoCollect);
            mod->add_symbol_role("twice", SymbolRole::NoCollect);
        }
        for (Function* fn : mod->functions()) fn->rebuild_cfg_predecessors();
        inline_module(*mod);
        std::pair<int, int> left{0, 0};
        for (const BasicBlock* bb : mod->get_function("f")->blocks()) {
            for (const Instruction* inst : *bb) {
                if (inst->opcode() != Opcode::call) continue;
                if (inst->symbol() == "spin") ++left.first;
                if (inst->symbol() == "twice") ++left.second;
            }
        }
        return left;
    };
    // (The parentheses: a preprocessor that takes the type's comma for the macro's.)
    CHECK((calls_left(true, true) == std::pair<int, int>(1, 0)));
    CHECK((calls_left(true, false) == std::pair<int, int>(0, 0)));
    CHECK((calls_left(false, true) == std::pair<int, int>(0, 0)));
}
