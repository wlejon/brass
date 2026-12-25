#include "counted_loop.hpp"
#include <brass/mir/opcodes.hpp>

namespace brass {

bool match_counted_loop(const LoopInfo& loop, CountedLoop& out) {
    BasicBlock* header = loop.header();
    if (!header || loop.latches().size() != 1 || !loop.sub_loops().empty()) return false;
    for (const BasicBlock* bb : loop.blocks()) {
        const Instruction* term = bb->terminator();
        bool leaves = false;
        if (!term) return false;
        if (term->opcode() == Opcode::br) leaves = !loop.contains(term->branch_target().block);
        else if (term->opcode() == Opcode::br_if) {
            leaves = !loop.contains(term->true_target().block) || !loop.contains(term->false_target().block);
        } else return false;
        if (leaves != (bb == header)) return false;
    }

    const Instruction* ht = header->terminator();
    if (ht->opcode() != Opcode::br_if || !loop.contains(ht->true_target().block)) return false;
    Value* cond = ht->operand(0);
    if (!cond || !cond->is_instruction()) return false;
    Instruction* cmp = cond->defining_instruction();
    if (cmp->parent() != header || (cmp->opcode() != Opcode::slt && cmp->opcode() != Opcode::ult)) return false;
    const Value* iv = cmp->operand(0);
    if (!iv->is_block_param() || iv->defining_block() != header || !loop.is_loop_invariant(cmp->operand(1))) return false;
    if (iv->type() != Type::i32() && iv->type() != Type::i64()) return false;

    BasicBlock* latch = loop.latches()[0];
    const Instruction* lt = latch->terminator();
    if (lt->opcode() != Opcode::br || lt->branch_target().block != header) return false;
    const BranchTarget& back = lt->branch_target();
    const Value* next = back.args[iv->param_index()];
    if (!next->is_instruction() || next->defining_instruction()->opcode() != Opcode::add) return false;
    const Instruction& step = *next->defining_instruction();
    const Value* by = step.operand(0) == iv ? step.operand(1) : step.operand(1) == iv ? step.operand(0) : nullptr;
    if (!by || !by->is_instruction()) return false;
    const Instruction& one = *by->defining_instruction();
    if (!(one.opcode() == Opcode::iconst_i32 && one.imm_i32() == 1) &&
        !(one.opcode() == Opcode::iconst_i64 && one.imm_i64() == 1)) {
        return false;
    }

    out.header = header;
    out.body = ht->true_target().block;
    out.latch = latch;
    out.cmp = cmp;
    out.iv = iv->param_index();
    out.limit = cmp->operand(1);
    out.back = &back;
    return true;
}

} // namespace brass
