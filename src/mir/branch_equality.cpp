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
    Value* const_val = nullptr;
};

} // namespace

bool propagate_branch_equalities(Function& fn) {
    if (fn.blocks().empty() || !fn.parent()) return false;
    fn.rebuild_cfg_predecessors();

    std::vector<EqualityFact> facts;
    DenseIdMap<BasicBlock, uint32_t> block_fact(fn.current_next_block_id());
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
        // Each single-predecessor block can be targeted by at most one br_if edge.
        block_fact.insert(holds, static_cast<uint32_t>(facts.size()));
        facts.push_back({holds, var, value, nullptr});
    }
    if (facts.empty()) return false;

    DominatorTree dom(fn);
    Builder b(*fn.parent());
    b.set_function(&fn);

    // Single dominator-tree walk: at each block, active_fact[var] holds the
    // outermost dominating fact for `var` (matching the original outer-first
    // block-order replacement), lazily materializing the constant on first use.
    constexpr uint32_t kNoFact = ~0u;
    DenseIdMap<Value, uint32_t> active_fact(fn.current_next_value_id());
    std::vector<std::pair<Value*, uint32_t>> undo_stack;
    std::vector<size_t> scope_marks;
    scope_marks.reserve(64);
    size_t active_count = 0;
    bool changed = false;

    auto enter = [&](const BasicBlock* cbb) {
        auto* bb = const_cast<BasicBlock*>(cbb);
        scope_marks.push_back(undo_stack.size());
        if (const uint32_t* fi = block_fact.find(bb)) {
            EqualityFact& f = facts[*fi];
            const uint32_t prev = active_fact.value_or(f.var, kNoFact);
            if (prev == kNoFact) {
                active_fact[f.var] = *fi;
                undo_stack.emplace_back(f.var, prev);
                ++active_count;
            }
        }
        if (active_count == 0) return;

        for (Instruction* inst = bb->head(); inst != nullptr;) {
            Instruction* next = inst->next();
            if (inst->opcode() != Opcode::iconst_i32 && inst->opcode() != Opcode::iconst_i64) {
                for_each_use_slot(*inst, [&](Value*& slot) {
                    if (!slot) return;
                    const uint32_t* fi = active_fact.find(slot);
                    if (!fi || *fi == kNoFact) return;
                    EqualityFact& f = facts[*fi];
                    if (!f.const_val) {
                        b.position_before(f.block->head());
                        f.const_val = (f.var->type() == Type::i32())
                                          ? b.build_iconst_i32(static_cast<int32_t>(f.value))
                                          : b.build_iconst_i64(f.value);
                    }
                    if (inst == f.const_val->defining_instruction()) return;
                    slot = f.const_val;
                    changed = true;
                });
            }
            inst = next;
        }
    };

    auto leave = [&](const BasicBlock*) {
        const size_t mark = scope_marks.back();
        scope_marks.pop_back();
        while (undo_stack.size() > mark) {
            auto [var, prev] = undo_stack.back();
            undo_stack.pop_back();
            active_fact[var] = prev;
            --active_count;
        }
    };

    walk_dominator_tree(dom, fn.entry_block(), enter, leave);
    return changed;
}

} // namespace brass
