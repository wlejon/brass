#include <brass/mir/scalar_opt.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/uses.hpp>

#include <cstdint>
#include <optional>
#include <vector>

namespace brass {

namespace {

std::optional<int64_t> int_const(const Value* v) noexcept {
    if (!v || !v->is_instruction()) return std::nullopt;
    const Instruction* inst = v->defining_instruction();
    if (!inst) return std::nullopt;
    if (inst->opcode() == Opcode::iconst_i32) return inst->imm_i32();
    if (inst->opcode() == Opcode::iconst_i64) return inst->imm_i64();
    return std::nullopt;
}

struct EqualityFact {
    BasicBlock* block = nullptr; // the edge's target: the fact holds wherever it dominates
    Value* var = nullptr;
    int64_t value = 0;
};

} // namespace

bool propagate_branch_equalities(Function& fn) {
    if (fn.blocks().empty() || !fn.parent()) return false;
    fn.rebuild_cfg_predecessors();

    std::vector<EqualityFact> facts;
    for (BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        Instruction* term = bb->terminator();
        if (!term || term->opcode() != Opcode::br_if) continue;
        const Value* cond = term->operand(0);
        if (!cond || !cond->is_instruction()) continue;
        const Instruction* cmp = cond->defining_instruction();
        if (!cmp || (cmp->opcode() != Opcode::eq && cmp->opcode() != Opcode::ne) || cmp->operand_count() != 2) {
            continue;
        }
        Value* a = cmp->operand(0);
        Value* b = cmp->operand(1);
        std::optional<int64_t> ca = int_const(a);
        std::optional<int64_t> cb = int_const(b);
        if (ca.has_value() == cb.has_value()) continue;
        Value* var = ca ? b : a;
        const int64_t value = ca ? *ca : *cb;
        // Integers only: a float compare equal is not the same value (NaN, -0.0).
        if (var->type() != Type::i32() && var->type() != Type::i64()) continue;

        BasicBlock* holds = (cmp->opcode() == Opcode::eq) ? term->true_target().block : term->false_target().block;
        BasicBlock* other = (cmp->opcode() == Opcode::eq) ? term->false_target().block : term->true_target().block;
        // The edge dominates its target only when it is the target's one way in.
        if (!holds || holds == other || holds->predecessors().size() != 1) continue;
        facts.push_back({holds, var, value});
    }
    if (facts.empty()) return false;

    DominatorTree dom(fn);
    Builder b(*fn.parent());
    b.set_function(&fn);
    bool changed = false;
    for (const EqualityFact& f : facts) {
        Value* c = nullptr;
        for (BasicBlock* bb : fn.blocks()) {
            if (!bb || !dom.dominates(f.block, bb)) continue;
            for (Instruction* inst : *bb) {
                if (!inst || !uses_value(*inst, f.var)) continue;
                if (inst->opcode() == Opcode::iconst_i32 || inst->opcode() == Opcode::iconst_i64) continue;
                if (!c) {
                    b.position_before(f.block->head());
                    c = (f.var->type() == Type::i32()) ? b.build_iconst_i32(static_cast<int32_t>(f.value))
                                                       : b.build_iconst_i64(f.value);
                }
                if (inst == c->defining_instruction()) continue;
                if (replace_uses_in(*inst, f.var, c) > 0) changed = true;
            }
        }
    }
    return changed;
}

} // namespace brass
