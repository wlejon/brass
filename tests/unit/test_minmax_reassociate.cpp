// Reordering a loop's minimum (or maximum) tree so the loop-carried operand
// is compared last (reassociate_loop_minmax): the back edge's value is a
// select of the carried operand and the others' minimum, and the loop's
// result is unchanged.

#include "test_framework.hpp"
#include "../../src/mir/minmax_reassociate.hpp"
#include <brass/brass.hpp>
#include <brass/codegen/jit_exec.hpp>
#include <brass/mir/parser.hpp>
#include <brass/mir/printer.hpp>
#include <brass/mir/verifier.hpp>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace brass;

namespace {

// left = min(min(left + 1, a[j]), a[j + 1]) for j in [0, n), or the maximum
// with `sgt` in place of `slt`.
std::string dp_row(const char* cmp) {
    return std::string(R"(
func @f(%a: i64, %n: i64) -> i64 {
b0:
  %zero = iconst.i64 0
  %start = iconst.i64 500
  br b1(%zero, %start)

b1(%j: i64, %left: i64):
  %go = slt.i64 %j, %n
  br_if %go, b2, b3

b2:
  %one = iconst.i64 1
  %x = load_indexed.i64 %a, %j, 8
  %jp = add.i64 %j, %one
  %y = load_indexed.i64 %a, %jp, 8
  %l1 = add.i64 %left, %one
  %c1 = )") + cmp + R"(.i64 %l1, %x
  %m1 = select.i64 %c1, %l1, %x
  %c2 = )" + cmp + R"(.i64 %y, %m1
  %m2 = select.i64 %c2, %y, %m1
  %j2 = add.i64 %j, %one
  br b1(%j2, %m2)

b3:
  ret %left
}
)";
}

// The back edge's value for the carried parameter compares `left + 1`
// itself, not a minimum that contains it.
bool carried_last(const Function& fn) {
    for (const BasicBlock* bb : fn.blocks()) {
        const Instruction* term = bb->terminator();
        if (!term || term->opcode() != Opcode::br || term->branch_target().args.size() != 2) continue;
        const BasicBlock* header = term->branch_target().block;
        if (bb == fn.entry_block()) continue;  // the entry edge, not the back edge
        const Value* v = term->branch_target().args[1];
        const Instruction* sel = v && v->is_instruction() ? v->defining_instruction() : nullptr;
        if (!sel || sel->opcode() != Opcode::select) return false;
        for (size_t k = 1; k < 3; ++k) {
            const Value* o = sel->operand(k);
            const Instruction* d = o && o->is_instruction() ? o->defining_instruction() : nullptr;
            if (d && d->opcode() == Opcode::add && d->operand(0) == header->param(1)) return true;
        }
        return false;
    }
    return false;
}

} // namespace

TEST_CASE("minmax reassociation - the carried operand of a loop's minimum is compared last") {
    for (const char* cmp : {"slt", "sgt"}) {
        const bool is_min = std::string(cmp) == "slt";
        DiagnosticReporter diag;
        auto mod = parse_module(dp_row(cmp), &diag);
        if (!mod) std::cerr << diag.format_all() << "\n";
        REQUIRE(mod != nullptr);
        Function& fn = *mod->get_function("f");
        REQUIRE(reassociate_loop_minmax(fn));
        const bool verified = verify_module(*mod, &diag);
        if (!verified) std::cerr << diag.format_all() << "\n" << to_string(fn) << "\n";
        REQUIRE(verified);
        CHECK(carried_last(fn));

        codegen::JitExecutionEngine jit(Target::host());
        REQUIRE(jit.compile_and_load(*mod));
        auto f = jit.get_function_ptr<int64_t (*)(int64_t, int64_t)>("f");
        REQUIRE(f != nullptr);
        std::vector<int64_t> a(65);
        uint64_t seed = 12345;
        for (int round = 0; round < 20; ++round) {
            for (auto& x : a) {
                seed = seed * 6364136223846793005ull + 1442695040888963407ull;
                x = static_cast<int64_t>((seed >> 33) % 1000) - 500;
            }
            for (int64_t n : {int64_t{0}, int64_t{1}, int64_t{7}, int64_t{64}}) {
                int64_t left = 500;
                for (int64_t j = 0; j < n; ++j) {
                    const int64_t x = a[static_cast<size_t>(j)], y = a[static_cast<size_t>(j + 1)];
                    left = is_min ? std::min(std::min(left + 1, x), y) : std::max(std::max(left + 1, x), y);
                }
                const auto p = static_cast<int64_t>(reinterpret_cast<intptr_t>(a.data()));
                CHECK_EQ(f(p, n), left);
            }
        }
    }
}
