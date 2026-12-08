#include "gvn_table.hpp"
#include <brass/mir/gc_refs.hpp>
#include <brass/mir/runtime_symbols.hpp>
#include <cstdlib>

namespace brass {

bool is_commutative_op(Opcode op, Type type) noexcept {
    switch (op) {
        // Float add/mul are not commutative: when both operands are NaN the
        // lhs NaN's payload wins (float_arith.hpp, docs/semantics.md).
        case Opcode::add:
        case Opcode::mul:
        case Opcode::vadd:
        case Opcode::vmul: {
            const Type lane = type.is_vector() ? type.element_type() : type;
            return !lane.is_float();
        }
        case Opcode::and_:
        case Opcode::or_:
        case Opcode::xor_:
        case Opcode::eq:
        case Opcode::ne:
        case Opcode::vand:
        case Opcode::vor:
        case Opcode::vxor:
            return true;
        default:
            return false;
    }
}

bool is_pure_gvn_op(const Instruction* inst) noexcept {
    if (!inst || !inst->produces_value()) return false;
    // Replacing a derived gcref by a dominating copy would stretch its live
    // range across blocks and GC points (gc_refs.hpp).
    if (is_derived_gcref(inst->result())) return false;
    Opcode op = inst->opcode();
    if (op == Opcode::call) {
        return callee_has_role(*inst, SymbolRole::Pure);
    }
    switch (op) {
        case Opcode::iconst_i32:
        case Opcode::iconst_i64:
        case Opcode::fconst_f64:
        case Opcode::sext_i64:
        case Opcode::zext_i64:
        case Opcode::trunc_i32:
        case Opcode::trunc_i8:
        case Opcode::fptosi_i32:
        case Opcode::fptosi_i64:
        case Opcode::fptosi_i32_f32:
        case Opcode::fptosi_i64_f32:
        case Opcode::sitofp_f64_i32:
        case Opcode::sitofp_f64_i64:
        case Opcode::sitofp_f32_i32:
        case Opcode::sitofp_f32_i64:
        case Opcode::fptrunc_f32_f64:
        case Opcode::fpext_f64_f32:
        case Opcode::fptrunc_f16_f32:
        case Opcode::fpext_f32_f16:
        case Opcode::fptrunc_bf16_f32:
        case Opcode::fpext_f32_bf16:
        case Opcode::fma_f32:
        case Opcode::fma_f64:
        case Opcode::sqrt_f32:
        case Opcode::sqrt_f64:
        case Opcode::floor_f32:
        case Opcode::floor_f64:
        case Opcode::ceil_f32:
        case Opcode::ceil_f64:
        case Opcode::round_f32:
        case Opcode::round_f64:
        case Opcode::fabs_f32:
        case Opcode::fabs_f64:
        case Opcode::fmin_f32:
        case Opcode::fmin_f64:
        case Opcode::fmax_f32:
        case Opcode::fmax_f64:
        case Opcode::bitcast_i64_f64:
        case Opcode::bitcast_f64_i64:
        case Opcode::bitcast_i32_f32:
        case Opcode::bitcast_f32_i32:
        // Boxing merges (a dominating box is a root the GC keeps current);
        // bitcast_i64_tagged never does (gc_refs.hpp).
        case Opcode::bitcast_tagged_i64:
        case Opcode::add:
        case Opcode::sub:
        case Opcode::mul:
        case Opcode::neg:
        case Opcode::and_:
        case Opcode::or_:
        case Opcode::xor_:
        case Opcode::shl:
        case Opcode::lshr:
        case Opcode::ashr:
        case Opcode::not_:
        case Opcode::clz:
        case Opcode::ctz:
        case Opcode::popcnt:
        case Opcode::eq:
        case Opcode::ne:
        case Opcode::slt:
        case Opcode::ult:
        case Opcode::sle:
        case Opcode::ule:
        case Opcode::sgt:
        case Opcode::ugt:
        case Opcode::sge:
        case Opcode::uge:
        case Opcode::select:
        case Opcode::vadd:
        case Opcode::vsub:
        case Opcode::vmul:
        case Opcode::vdiv:
        case Opcode::vfma:
        case Opcode::vneg:
        case Opcode::vmin:
        case Opcode::vmax:
        case Opcode::vsqrt:
        case Opcode::vand:
        case Opcode::vor:
        case Opcode::vxor:
        case Opcode::vnot:
        case Opcode::vbroadcast:
        case Opcode::vextract_lane:
        case Opcode::vinsert_lane:
        case Opcode::vshuffle:
        case Opcode::vzero:
        case Opcode::vcmp_eq: case Opcode::vcmp_ne: case Opcode::vcmp_lt:
        case Opcode::vcmp_le: case Opcode::vcmp_gt: case Opcode::vcmp_ge:
        case Opcode::vselect: case Opcode::vshl: case Opcode::vlshr: case Opcode::vashr:
        case Opcode::vconvert: case Opcode::vbitcast: case Opcode::vfloor: case Opcode::vceil:
        case Opcode::vtrunc: case Opcode::vround: case Opcode::vany:
            return true;
        case Opcode::sdiv:
        case Opcode::udiv:
        case Opcode::smod:
        case Opcode::umod: {
            // A float division never traps (IEEE: x / 0 is an infinity or a
            // NaN) and gives the same bits for the same operands, so it
            // merges like a mul; only the integer forms can fault.
            if (op == Opcode::sdiv && (inst->type() == Type::f64() || inst->type() == Type::f32())) {
                return true;
            }
            if (inst->operand_count() < 2 || !inst->operand(1)) return false;
            const Value* denom = inst->operand(1);
            if (denom->is_instruction()) {
                const Instruction* ddef = denom->defining_instruction();
                if (ddef && (ddef->opcode() == Opcode::iconst_i32 || ddef->opcode() == Opcode::iconst_i64)) {
                    return ddef->imm_i64() != 0;
                }
            }
            return false;
        }
        default:
            return false;
    }
}

GvnExpression GvnExpression::from_instruction(const Instruction* inst) {
    GvnExpression expr;
    if (!inst) return expr;

    expr.opcode = inst->opcode();
    expr.type = inst->type();
    expr.offset = inst->offset();
    expr.scale = inst->scale();
    expr.symbol = inst->symbol();

    if (inst->opcode() == Opcode::fconst_f64) {
        double f = inst->imm_f64();
        std::memcpy(&expr.imm_bits, &f, sizeof(double));
    } else {
        expr.imm_bits = static_cast<uint64_t>(inst->imm_i64());
    }

    size_t op_count = inst->operand_count();
    if (op_count >= 1) expr.op0 = inst->operand(0);
    if (op_count >= 2) expr.op1 = inst->operand(1);
    if (op_count >= 3) expr.op2 = inst->operand(2);

    // Canonicalize commutative expressions whose operands share a type; a
    // ptr + i64 offset keeps its order.
    if (is_commutative_op(expr.opcode, expr.type) && expr.op0 && expr.op1 &&
        expr.op0->type() == expr.op1->type()) {
        if (expr.op0->id() > expr.op1->id()) {
            std::swap(expr.op0, expr.op1);
        }
    }

    return expr;
}

bool GvnExpression::operator==(const GvnExpression& other) const noexcept {
    return opcode == other.opcode &&
           type == other.type &&
           op0 == other.op0 &&
           op1 == other.op1 &&
           op2 == other.op2 &&
           imm_bits == other.imm_bits &&
           offset == other.offset &&
           scale == other.scale &&
           symbol == other.symbol;
}

size_t GvnExprHash::operator()(const GvnExpression& k) const noexcept {
    size_t h = static_cast<size_t>(k.opcode);
    h = h * 31 + static_cast<size_t>(k.type.kind());
    h = h * 31 + std::hash<const void*>()(k.op0);
    h = h * 31 + std::hash<const void*>()(k.op1);
    h = h * 31 + std::hash<const void*>()(k.op2);
    h = h * 31 + static_cast<size_t>(k.imm_bits);
    h = h * 31 + static_cast<size_t>(k.offset);
    h = h * 31 + static_cast<size_t>(k.scale);
    h = h * 31 + std::hash<std::string_view>()(k.symbol);
    return h;
}

void GvnTable::enter_scope() {
    scopes_.emplace_back();
}

void GvnTable::exit_scope() {
    if (scopes_.empty()) return;
    const ScopeFrame& frame = scopes_.back();
    for (const auto& expr : frame.exprs) {
        expr_map_.erase(expr);
    }
    for (const auto& load : frame.loads) {
        load_map_.erase(load);
    }
    scopes_.pop_back();
}

Value* GvnTable::lookup_expression(const GvnExpression& expr) const {
    auto it = expr_map_.find(expr);
    return (it != expr_map_.end()) ? it->second : nullptr;
}

void GvnTable::insert_expression(const GvnExpression& expr, Value* val) {
    if (scopes_.empty()) {
        enter_scope();
    }
    auto res = expr_map_.emplace(expr, val);
    if (res.second) {
        scopes_.back().exprs.push_back(expr);
    }
}

Value* GvnTable::lookup_load(const AvailableLoadKey& key) const {
    auto it = load_map_.find(key);
    return (it != load_map_.end()) ? it->second : nullptr;
}

void GvnTable::insert_load(const AvailableLoadKey& key, Value* val) {
    if (scopes_.empty()) {
        enter_scope();
    }
    auto res = load_map_.emplace(key, val);
    if (res.second) {
        scopes_.back().loads.push_back(key);
    }
}

} // namespace brass
