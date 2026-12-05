#include <brass/mir/range_analysis.hpp>
#include <brass/mir/instruction.hpp>
#include <brass/mir/opcodes.hpp>
#include <climits>
#include <cstdint>

namespace brass {

namespace {

#if defined(__SIZEOF_INT128__)
__extension__ typedef __int128 int128_t;
#endif

inline int64_t sat_add(int64_t a, int64_t b) noexcept {
#if defined(__SIZEOF_INT128__)
    int128_t res = static_cast<int128_t>(a) + b;
    if (res > INT64_MAX) return INT64_MAX;
    if (res < INT64_MIN) return INT64_MIN;
    return static_cast<int64_t>(res);
#else
    if (b > 0 && a > INT64_MAX - b) return INT64_MAX;
    if (b < 0 && a < INT64_MIN - b) return INT64_MIN;
    return a + b;
#endif
}

inline int64_t sat_sub(int64_t a, int64_t b) noexcept {
#if defined(__SIZEOF_INT128__)
    int128_t res = static_cast<int128_t>(a) - b;
    if (res > INT64_MAX) return INT64_MAX;
    if (res < INT64_MIN) return INT64_MIN;
    return static_cast<int64_t>(res);
#else
    if (b < 0 && a > INT64_MAX + b) return INT64_MAX;
    if (b > 0 && a < INT64_MIN + b) return INT64_MIN;
    return a - b;
#endif
}

bool get_const_int(const Value* val, int64_t& out_val) noexcept {
    if (!val || !val->is_instruction()) return false;
    const Instruction* inst = val->defining_instruction();
    if (!inst) return false;
    if (inst->opcode() == Opcode::iconst_i32 || inst->opcode() == Opcode::iconst_i64) {
        out_val = inst->imm_i64();
        return true;
    }
    return false;
}

bool is_int_value(const Value* val) noexcept {
    if (!val) return false;
    const Type t = val->type();
    return t == Type::i8() || t == Type::i16() || t == Type::i32() || t == Type::i64();
}

Opcode invert_comparison_opcode(Opcode op) noexcept {
    switch (op) {
        case Opcode::eq:  return Opcode::ne;
        case Opcode::ne:  return Opcode::eq;
        case Opcode::slt: return Opcode::sge;
        case Opcode::sle: return Opcode::sgt;
        case Opcode::sgt: return Opcode::sle;
        case Opcode::sge: return Opcode::slt;
        case Opcode::ult: return Opcode::uge;
        case Opcode::ule: return Opcode::ugt;
        case Opcode::ugt: return Opcode::ule;
        case Opcode::uge: return Opcode::ult;
        default:          return op;
    }
}

} // namespace

void RangeAnalysis::apply_branch_condition(
    const Value* cond,
    bool is_true_edge,
    DenseIdMap<Value, ValueRange>& ranges,
    std::vector<std::pair<const Value*, std::optional<ValueRange>>>& rollback
) {
    if (!cond || !cond->is_instruction()) return;
    const Instruction* cdef = cond->defining_instruction();
    if (!cdef) return;

    if (cdef->opcode() == Opcode::and_ && is_true_edge) {
        apply_branch_condition(cdef->operand(0), true, ranges, rollback);
        apply_branch_condition(cdef->operand(1), true, ranges, rollback);
        return;
    }
    if (cdef->opcode() == Opcode::or_ && !is_true_edge) {
        apply_branch_condition(cdef->operand(0), false, ranges, rollback);
        apply_branch_condition(cdef->operand(1), false, ranges, rollback);
        return;
    }

    if (!is_comparison(cdef->opcode())) return;

    Opcode op = is_true_edge ? cdef->opcode() : invert_comparison_opcode(cdef->opcode());
    auto set_val_range = [&](const Value* val, const ValueRange& r) {
        int64_t c = 0;
        if (get_const_int(val, c)) return;
        if (ValueRange* cur = ranges.find(val)) {
            rollback.emplace_back(val, *cur);
            *cur = r;
        } else {
            rollback.emplace_back(val, std::nullopt);
            ranges.insert(val, r);
        }
    };

    set_val_range(cond, ValueRange::constant(is_true_edge ? 1 : 0));

    const Value* lhs = cdef->operand(0);
    const Value* rhs = cdef->operand(1);
    if (!is_int_value(lhs) || !is_int_value(rhs)) return;

    ValueRange r_lhs = get_context_range(lhs, ranges);
    ValueRange r_rhs = get_context_range(rhs, ranges);

    // Unsigned lower-bound above 2^63-1 (e.g. NaN-box `!IsNumber`, `x >u 0xFFF0...`):
    // [low_u, UINT64_MAX] is a single contiguous negative two's-complement interval
    // [static_cast<int64_t>(low_u), -1] for i64 values!
    auto apply_high_unsigned_lower_bound = [&](const Value* x, ValueRange& rx, uint64_t k, bool strict) {
        if (x->type() != Type::i64()) return;
        constexpr uint64_t kSignBit = 0x8000000000000000ULL;
        if (strict) {
            if (k >= kSignBit && k < UINT64_MAX) {
                rx.intersect_with(ValueRange::range(static_cast<int64_t>(k + 1), -1));
                set_val_range(x, rx);
            }
        } else {
            if (k >= kSignBit) {
                rx.intersect_with(ValueRange::range(static_cast<int64_t>(k), -1));
                set_val_range(x, rx);
            }
        }
    };

    switch (op) {
        case Opcode::slt: {
            r_lhs.intersect_with(ValueRange::range(INT64_MIN, sat_sub(r_rhs.max_val, 1)));
            r_rhs.intersect_with(ValueRange::range(sat_add(r_lhs.min_val, 1), INT64_MAX));
            set_val_range(lhs, r_lhs);
            set_val_range(rhs, r_rhs);
            break;
        }
        case Opcode::sle: {
            r_lhs.intersect_with(ValueRange::range(INT64_MIN, r_rhs.max_val));
            r_rhs.intersect_with(ValueRange::range(r_lhs.min_val, INT64_MAX));
            set_val_range(lhs, r_lhs);
            set_val_range(rhs, r_rhs);
            break;
        }
        case Opcode::sgt: {
            r_rhs.intersect_with(ValueRange::range(INT64_MIN, sat_sub(r_lhs.max_val, 1)));
            r_lhs.intersect_with(ValueRange::range(sat_add(r_rhs.min_val, 1), INT64_MAX));
            set_val_range(lhs, r_lhs);
            set_val_range(rhs, r_rhs);
            break;
        }
        case Opcode::sge: {
            r_rhs.intersect_with(ValueRange::range(INT64_MIN, r_lhs.max_val));
            r_lhs.intersect_with(ValueRange::range(r_rhs.min_val, INT64_MAX));
            set_val_range(lhs, r_lhs);
            set_val_range(rhs, r_rhs);
            break;
        }
        case Opcode::ult: {
            if (r_rhs.min_val >= 0) {
                r_lhs.intersect_with(ValueRange::range(0, sat_sub(r_rhs.max_val, 1)));
                set_val_range(lhs, r_lhs);
                r_rhs.intersect_with(ValueRange::range(1, INT64_MAX));
                set_val_range(rhs, r_rhs);
            }
            int64_t lc = 0;
            if (get_const_int(lhs, lc)) {
                apply_high_unsigned_lower_bound(rhs, r_rhs, static_cast<uint64_t>(lc), true);
            }
            break;
        }
        case Opcode::ule: {
            if (r_rhs.min_val >= 0) {
                r_lhs.intersect_with(ValueRange::range(0, r_rhs.max_val));
                set_val_range(lhs, r_lhs);
            }
            int64_t lc = 0;
            if (get_const_int(lhs, lc)) {
                apply_high_unsigned_lower_bound(rhs, r_rhs, static_cast<uint64_t>(lc), false);
            }
            break;
        }
        case Opcode::ugt: {
            if (r_lhs.min_val >= 0) {
                r_rhs.intersect_with(ValueRange::range(0, sat_sub(r_lhs.max_val, 1)));
                set_val_range(rhs, r_rhs);
                r_lhs.intersect_with(ValueRange::range(1, INT64_MAX));
                set_val_range(lhs, r_lhs);
            }
            int64_t rc = 0;
            if (get_const_int(rhs, rc)) {
                apply_high_unsigned_lower_bound(lhs, r_lhs, static_cast<uint64_t>(rc), true);
            }
            break;
        }
        case Opcode::uge: {
            if (r_lhs.min_val >= 0) {
                r_rhs.intersect_with(ValueRange::range(0, r_lhs.max_val));
                set_val_range(rhs, r_rhs);
            }
            int64_t rc = 0;
            if (get_const_int(rhs, rc)) {
                apply_high_unsigned_lower_bound(lhs, r_lhs, static_cast<uint64_t>(rc), false);
            }
            break;
        }
        case Opcode::eq: {
            ValueRange inter = r_lhs;
            inter.intersect_with(r_rhs);
            set_val_range(lhs, inter);
            set_val_range(rhs, inter);
            break;
        }
        case Opcode::ne: {
            if (r_rhs.is_constant()) {
                if (r_lhs.min_val == r_rhs.min_val && r_lhs.max_val > r_rhs.min_val) {
                    r_lhs.min_val = sat_add(r_rhs.min_val, 1);
                    set_val_range(lhs, r_lhs);
                } else if (r_lhs.max_val == r_rhs.min_val && r_lhs.min_val < r_rhs.min_val) {
                    r_lhs.max_val = sat_sub(r_rhs.min_val, 1);
                    set_val_range(lhs, r_lhs);
                }
            } else if (r_lhs.is_constant()) {
                if (r_rhs.min_val == r_lhs.min_val && r_rhs.max_val > r_lhs.min_val) {
                    r_rhs.min_val = sat_add(r_lhs.min_val, 1);
                    set_val_range(rhs, r_rhs);
                } else if (r_rhs.max_val == r_lhs.min_val && r_rhs.min_val < r_lhs.min_val) {
                    r_rhs.max_val = sat_sub(r_lhs.min_val, 1);
                    set_val_range(rhs, r_rhs);
                }
            }
            break;
        }
        default:
            break;
    }
}

} // namespace brass
