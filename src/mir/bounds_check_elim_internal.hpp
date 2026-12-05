#pragma once

#include <brass/mir/alias_analysis.hpp>
#include <brass/mir/bounds_check_elim.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <cstdint>
#include <unordered_map>

namespace brass::detail {

inline bool bce_get_const_int(const Value* v, int64_t& out) {
    if (!v || !v->is_instruction()) return false;
    const Instruction* d = v->defining_instruction();
    if (!d) return false;
    if (d->opcode() == Opcode::iconst_i32) {
        out = static_cast<int64_t>(d->imm_i32());
        return true;
    }
    if (d->opcode() == Opcode::iconst_i64) {
        out = d->imm_i64();
        return true;
    }
    return false;
}

inline Opcode bce_invert_comparison_opcode(Opcode op) noexcept {
    switch (op) {
        case Opcode::slt: return Opcode::sge;
        case Opcode::sle: return Opcode::sgt;
        case Opcode::sgt: return Opcode::sle;
        case Opcode::sge: return Opcode::slt;
        case Opcode::ult: return Opcode::uge;
        case Opcode::ule: return Opcode::ugt;
        case Opcode::ugt: return Opcode::ule;
        case Opcode::uge: return Opcode::ult;
        case Opcode::eq:  return Opcode::ne;
        case Opcode::ne:  return Opcode::eq;
        default: return op;
    }
}

inline bool bce_is_int_value(const Value* v) noexcept {
    return v && (v->type() == Type::i32() || v->type() == Type::i64());
}

inline bool bce_is_ptr_or_int_value(const Value* v) noexcept {
    return v && (v->type() == Type::i32() || v->type() == Type::i64() || v->type().is_pointer_or_gcref());
}

inline const Instruction* bce_as_int_comparison(const Value* v) {
    if (!v || !v->is_instruction()) return nullptr;
    const Instruction* def = v->defining_instruction();
    if (!def || !is_comparison(def->opcode()) || def->operand_count() != 2) return nullptr;
    if (!bce_is_ptr_or_int_value(def->operand(0)) || !bce_is_ptr_or_int_value(def->operand(1))) return nullptr;
    return def;
}

inline void bce_fold_branch(Instruction* term, bool take_true) {
    BranchTarget kept = take_true ? term->true_target() : term->false_target();
    term->set_opcode(Opcode::br);
    term->operands().clear();
    term->true_target() = BranchTarget();
    term->false_target() = BranchTarget();
    term->set_branch_target(std::move(kept));
}

bool bce_is_bool_expr(const Value* v, int depth = 0);

bool run_implied_check_folder(
    Function& fn,
    Module& mod,
    const DominatorTree& dom,
    const LoopAnalysis& loops,
    const RangeAnalysis& ra,
    const AliasAnalysis& aa,
    const RangeAnalysisOptions& opts,
    std::unordered_map<const Value*, GuardElimCert>& pending_certs
);

} // namespace brass::detail
