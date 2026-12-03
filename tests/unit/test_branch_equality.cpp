#include "test_framework.hpp"

#include <brass/interpreter/interpreter.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/scalar_opt.hpp>
#include <brass/mir/verifier.hpp>

#include <cstdint>
#include <optional>

using namespace brass;

namespace {

std::optional<int64_t> const_operand(const Instruction* inst, size_t i) {
    const Value* v = inst->operand(i);
    if (!v || !v->is_instruction()) return std::nullopt;
    const Instruction* d = v->defining_instruction();
    if (d->opcode() == Opcode::iconst_i32) return d->imm_i32();
    if (d->opcode() == Opcode::iconst_i64) return d->imm_i64();
    return std::nullopt;
}

const Instruction* first_of(const BasicBlock* bb, Opcode op) {
    for (const Instruction* inst : *bb) {
        if (inst->opcode() == op) return inst;
    }
    return nullptr;
}

int32_t run_i32(Module& mod, Function& fn, int32_t x, int32_t y) {
    Interpreter interp;
    interp.set_module(&mod);
    return interp.run(fn, {RuntimeValue::from_i32(x), RuntimeValue::from_i32(y)}).as_i32();
}

} // namespace

TEST_CASE("BranchEquality - x == C makes x the constant where the true edge dominates") {
    // entry: br_if (x == 7), hit, miss. hit: ret x + y. miss: ret x * y.
    Module mod("breq");
    Function* fn = mod.create_function("f", Type::i32(), {Type::i32(), Type::i32()});
    BasicBlock* hit = nullptr;
    BasicBlock* miss = nullptr;
    {
        Builder b(mod);
        b.set_function(fn);
        BasicBlock* entry = b.append_block("entry");
        hit = b.append_block("hit");
        miss = b.append_block("miss");
        b.position_at_end(entry);
        Value* x = b.add_block_param(entry, Type::i32());
        Value* y = b.add_block_param(entry, Type::i32());
        b.build_br_if(b.build_eq(x, b.build_iconst_i32(7)), hit, {}, miss, {});
        b.position_at_end(hit);
        b.build_ret(b.build_add(x, y));
        b.position_at_end(miss);
        b.build_ret(b.build_mul(x, y));
    }
    fn->rebuild_cfg_predecessors();

    CHECK(propagate_branch_equalities(*fn));
    CHECK(verify_function(*fn));
    CHECK(const_operand(first_of(hit, Opcode::add), 0) == 7);
    CHECK(!const_operand(first_of(miss, Opcode::mul), 0).has_value());
    CHECK(run_i32(mod, *fn, 7, 3) == 10);
    CHECK(run_i32(mod, *fn, 2, 3) == 6);
}

TEST_CASE("BranchEquality - x != C makes x the constant on the false edge") {
    Module mod("brne");
    Function* fn = mod.create_function("f", Type::i32(), {Type::i32(), Type::i32()});
    BasicBlock* same = nullptr;
    BasicBlock* differ = nullptr;
    {
        Builder b(mod);
        b.set_function(fn);
        BasicBlock* entry = b.append_block("entry");
        differ = b.append_block("differ");
        same = b.append_block("same");
        b.position_at_end(entry);
        Value* x = b.add_block_param(entry, Type::i32());
        Value* y = b.add_block_param(entry, Type::i32());
        b.build_br_if(b.build_ne(b.build_iconst_i32(5), x), differ, {}, same, {});
        b.position_at_end(differ);
        b.build_ret(b.build_sub(x, y));
        b.position_at_end(same);
        b.build_ret(b.build_sub(x, y));
    }
    fn->rebuild_cfg_predecessors();

    CHECK(propagate_branch_equalities(*fn));
    CHECK(verify_function(*fn));
    CHECK(const_operand(first_of(same, Opcode::sub), 0) == 5);
    CHECK(!const_operand(first_of(differ, Opcode::sub), 0).has_value());
    CHECK(run_i32(mod, *fn, 5, 1) == 4);
    CHECK(run_i32(mod, *fn, 9, 1) == 8);
}

TEST_CASE("BranchEquality - a block with another way in learns nothing") {
    // entry: br_if (x == 7), join, other. other: br join. join: ret x + y.
    Module mod("brjoin");
    Function* fn = mod.create_function("f", Type::i32(), {Type::i32(), Type::i32()});
    BasicBlock* join = nullptr;
    {
        Builder b(mod);
        b.set_function(fn);
        BasicBlock* entry = b.append_block("entry");
        BasicBlock* other = b.append_block("other");
        join = b.append_block("join");
        b.position_at_end(entry);
        Value* x = b.add_block_param(entry, Type::i32());
        Value* y = b.add_block_param(entry, Type::i32());
        b.build_br_if(b.build_eq(x, b.build_iconst_i32(7)), join, {}, other, {});
        b.position_at_end(other);
        b.build_br(join);
        b.position_at_end(join);
        b.build_ret(b.build_add(x, y));
    }
    fn->rebuild_cfg_predecessors();

    CHECK(!propagate_branch_equalities(*fn));
    CHECK(!const_operand(first_of(join, Opcode::add), 0).has_value());
    CHECK(run_i32(mod, *fn, 2, 3) == 5);
}
