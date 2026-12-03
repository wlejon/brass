#include <brass/mir/range_analysis.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/mir/instruction.hpp>
#include <brass/mir/block.hpp>
#include <brass/mir/function.hpp>
#include <iostream>
#include <sstream>
#include <cmath>
#include <bit>
#include <optional>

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

inline int64_t sat_mul(int64_t a, int64_t b) noexcept {
#if defined(__SIZEOF_INT128__)
    int128_t res = static_cast<int128_t>(a) * b;
    if (res > INT64_MAX) return INT64_MAX;
    if (res < INT64_MIN) return INT64_MIN;
    return static_cast<int64_t>(res);
#else
    if (a == 0 || b == 0) return 0;
    if (a == -1 && b == INT64_MIN) return INT64_MAX;
    if (b == -1 && a == INT64_MIN) return INT64_MAX;
    if (a > 0 && b > 0 && a > INT64_MAX / b) return INT64_MAX;
    if (a > 0 && b < 0 && b < INT64_MIN / a) return INT64_MIN;
    if (a < 0 && b > 0 && a < INT64_MIN / b) return INT64_MIN;
    if (a < 0 && b < 0 && a < INT64_MAX / b) return INT64_MAX;
    return a * b;
#endif
}

bool get_const_int(const Value* val, int64_t& out_val) {
    if (!val || !val->is_instruction()) return false;
    const Instruction* def = val->defining_instruction();
    if (!def) return false;
    if (def->opcode() == Opcode::iconst_i32) {
        out_val = static_cast<int64_t>(def->imm_i32());
        return true;
    }
    if (def->opcode() == Opcode::iconst_i64) {
        out_val = def->imm_i64();
        return true;
    }
    return false;
}

// Ranges hold every value in its canonical int64 form (32-bit values
// sign-extended). Interval arithmetic runs at 64 bits, so a 32-bit result that
// leaves the 32-bit range has wrapped at run time: all that is then known is
// that it is some 32-bit value. Clipping to the 32-bit range instead would
// claim values that never occur.
ValueRange fit_to_type(const ValueRange& r, Type t) noexcept {
    if (r.is_empty()) return r;
    if (t == Type::i32()) {
        const ValueRange i32_range = ValueRange::range(INT32_MIN, INT32_MAX);
        return r.is_subrange_of(i32_range) ? r : i32_range;
    }
    if (t == Type::i64()) return r;
    // Other types (pointers, narrow integers whose representation passes do
    // not agree on, floats) carry no integer facts.
    return ValueRange::full();
}

ValueRange full_range_of(Type t) noexcept {
    return t == Type::i32() ? ValueRange::range(INT32_MIN, INT32_MAX) : ValueRange::full();
}

bool is_int_value(const Value* v) noexcept {
    return v && (v->type() == Type::i32() || v->type() == Type::i64());
}

Opcode invert_comparison_opcode(Opcode op) noexcept {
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

ValueRange evaluate_comparison(Opcode op, const ValueRange& r0, const ValueRange& r1) noexcept {
    if (r0.is_empty() || r1.is_empty()) return ValueRange::empty();
    if (op == Opcode::eq) {
        if (r0.is_constant() && r1.is_constant()) {
            return ValueRange::constant(r0.min_val == r1.min_val ? 1 : 0);
        }
        ValueRange inter = r0;
        inter.intersect_with(r1);
        if (inter.is_empty()) return ValueRange::constant(0);
        return ValueRange::range(0, 1);
    }
    if (op == Opcode::ne) {
        if (r0.is_constant() && r1.is_constant()) {
            return ValueRange::constant(r0.min_val != r1.min_val ? 1 : 0);
        }
        ValueRange inter = r0;
        inter.intersect_with(r1);
        if (inter.is_empty()) return ValueRange::constant(1);
        return ValueRange::range(0, 1);
    }
    if (op == Opcode::slt) {
        if (r0.max_val < r1.min_val) return ValueRange::constant(1);
        if (r0.min_val >= r1.max_val) return ValueRange::constant(0);
        return ValueRange::range(0, 1);
    }
    if (op == Opcode::sle) {
        if (r0.max_val <= r1.min_val) return ValueRange::constant(1);
        if (r0.min_val > r1.max_val) return ValueRange::constant(0);
        return ValueRange::range(0, 1);
    }
    if (op == Opcode::sgt) {
        return evaluate_comparison(Opcode::slt, r1, r0);
    }
    if (op == Opcode::sge) {
        return evaluate_comparison(Opcode::sle, r1, r0);
    }
    if (op == Opcode::ult) {
        if (r0.is_non_negative() && r1.is_non_negative()) {
            return evaluate_comparison(Opcode::slt, r0, r1);
        }
        return ValueRange::range(0, 1);
    }
    if (op == Opcode::ule) {
        if (r0.is_non_negative() && r1.is_non_negative()) {
            return evaluate_comparison(Opcode::sle, r0, r1);
        }
        return ValueRange::range(0, 1);
    }
    if (op == Opcode::ugt) {
        return evaluate_comparison(Opcode::ult, r1, r0);
    }
    if (op == Opcode::uge) {
        return evaluate_comparison(Opcode::ule, r1, r0);
    }
    return ValueRange::range(0, 1);
}

} // namespace

RangeAnalysis::RangeAnalysis(Function& fn) {
    fn.rebuild_cfg_predecessors();
    DominatorTree dom(fn);
    LoopAnalysis loops(fn, dom);
    run_analysis(fn, dom, loops);
}

RangeAnalysis::RangeAnalysis(Function& fn, const DominatorTree& dom, const LoopAnalysis& loops) {
    run_analysis(fn, dom, loops);
}

ValueRange RangeAnalysis::get_range(const Value* v) const {
    if (!v) return ValueRange::full();
    int64_t c = 0;
    if (get_const_int(v, c)) {
        return ValueRange::constant(c);
    }
    if (const ValueRange* r = global_ranges_.find(v)) {
        return *r;
    }
    if (v->type() == Type::i32()) {
        return ValueRange::range(INT32_MIN, INT32_MAX);
    }
    return ValueRange::full();
}

ValueRange RangeAnalysis::get_range_at(const Value* v, const BasicBlock* bb) const {
    if (!v) return ValueRange::full();
    int64_t c = 0;
    if (get_const_int(v, c)) {
        return ValueRange::constant(c);
    }
    if (bb) {
        if (const uint32_t* visited = visit_.find(bb)) {
            // A block pass 3 reached: the in-scope range is the nearest write
            // on the dominator chain, else the snapshot pass 3 started from.
            const uint32_t t = *visited;
            if (const uint32_t* run = write_run_.find(v)) {
                const Pass3Write* first = writes_.data() + write_start_[*run];
                const Pass3Write* last = writes_.data() + write_start_[*run + 1];
                // The last write at or before t in preorder, then up.
                const Pass3Write* w = std::upper_bound(first, last, t, [](uint32_t x, const Pass3Write& e) {
                    return x < e.block;
                });
                int32_t at = w == first ? -1 : static_cast<int32_t>(w - 1 - writes_.data());
                while (at >= 0) {
                    const Pass3Write& e = writes_[static_cast<size_t>(at)];
                    if (e.block <= t && t <= subtree_end_[e.block]) return e.range;
                    at = e.enclosing;
                }
            }
            if (const ValueRange* sr = pass3_initial_ranges_.find(v)) return *sr;
            return get_range(v);
        }
        auto b_it = block_ranges_.find(bb);
        if (b_it != block_ranges_.end()) {
            auto v_it = b_it->second.find(v);
            if (v_it != b_it->second.end()) {
                return v_it->second;
            }
        }
    }
    return get_range(v);
}

ValueRange RangeAnalysis::get_context_range(
    const Value* v,
    const DenseIdMap<Value, ValueRange>& context_ranges
) const {
    if (!v) return ValueRange::full();
    int64_t c = 0;
    if (get_const_int(v, c)) {
        return ValueRange::constant(c);
    }
    if (const ValueRange* r = context_ranges.find(v)) {
        return *r;
    }
    return get_range(v);
}

ValueRange RangeAnalysis::evaluate_instruction(
    const Instruction* inst,
    const DenseIdMap<Value, ValueRange>& context_ranges
) const {
    if (!inst) return ValueRange::full();
    Opcode op = inst->opcode();
    switch (op) {
        case Opcode::iconst_i32:
            return ValueRange::constant(inst->imm_i32());
        case Opcode::iconst_i64:
            return ValueRange::constant(inst->imm_i64());

        case Opcode::add: {
            ValueRange r0 = get_context_range(inst->operand(0), context_ranges);
            ValueRange r1 = get_context_range(inst->operand(1), context_ranges);
            return ValueRange::add(r0, r1);
        }
        case Opcode::sub: {
            ValueRange r0 = get_context_range(inst->operand(0), context_ranges);
            ValueRange r1 = get_context_range(inst->operand(1), context_ranges);
            return ValueRange::sub(r0, r1);
        }
        case Opcode::mul: {
            ValueRange r0 = get_context_range(inst->operand(0), context_ranges);
            ValueRange r1 = get_context_range(inst->operand(1), context_ranges);
            return ValueRange::mul(r0, r1);
        }
        case Opcode::and_: {
            ValueRange r0 = get_context_range(inst->operand(0), context_ranges);
            ValueRange r1 = get_context_range(inst->operand(1), context_ranges);
            return ValueRange::and_(r0, r1);
        }
        case Opcode::or_: {
            ValueRange r0 = get_context_range(inst->operand(0), context_ranges);
            ValueRange r1 = get_context_range(inst->operand(1), context_ranges);
            return ValueRange::or_(r0, r1);
        }
        case Opcode::xor_: {
            ValueRange r0 = get_context_range(inst->operand(0), context_ranges);
            ValueRange r1 = get_context_range(inst->operand(1), context_ranges);
            return ValueRange::xor_(r0, r1);
        }
        case Opcode::shl:
        case Opcode::lshr:
        case Opcode::ashr: {
            ValueRange r0 = get_context_range(inst->operand(0), context_ranges);
            ValueRange r1 = get_context_range(inst->operand(1), context_ranges);
            // The hardware uses the shift amount modulo the operand width.
            if (!r1.is_constant()) return full_range_of(inst->type());
            const int64_t width_mask = inst->type() == Type::i32() ? 31 : 63;
            r1 = ValueRange::constant(r1.min_val & width_mask);
            if (op == Opcode::shl) return ValueRange::shl(r0, r1);
            if (op == Opcode::lshr) {
                if (inst->type() == Type::i32() && r1.min_val > 0 && !r0.is_non_negative()) {
                    return ValueRange::range(0, static_cast<int64_t>(UINT32_MAX >> r1.min_val));
                }
                return ValueRange::lshr(r0, r1);
            }
            return ValueRange::ashr(r0, r1);
        }
        case Opcode::zext_i64: {
            ValueRange r0 = get_context_range(inst->operand(0), context_ranges);
            return ValueRange::zext(r0);
        }
        case Opcode::sext_i64: {
            ValueRange r0 = get_context_range(inst->operand(0), context_ranges);
            return ValueRange::sext(r0);
        }
        case Opcode::trunc_i32: {
            ValueRange r0 = get_context_range(inst->operand(0), context_ranges);
            return ValueRange::trunc(r0);
        }
        case Opcode::select: {
            ValueRange rc = get_context_range(inst->operand(0), context_ranges);
            ValueRange rt = get_context_range(inst->operand(1), context_ranges);
            ValueRange rf = get_context_range(inst->operand(2), context_ranges);
            return ValueRange::select(rc, rt, rf);
        }
        case Opcode::eq:
        case Opcode::ne:
        case Opcode::slt:
        case Opcode::ult:
        case Opcode::sle:
        case Opcode::ule:
        case Opcode::sgt:
        case Opcode::ugt:
        case Opcode::sge:
        case Opcode::uge: {
            // Only integer operands have ranges; float and pointer
            // comparisons are merely known to yield 0 or 1.
            if (!is_int_value(inst->operand(0)) || !is_int_value(inst->operand(1))) {
                return ValueRange::range(0, 1);
            }
            ValueRange r0 = get_context_range(inst->operand(0), context_ranges);
            ValueRange r1 = get_context_range(inst->operand(1), context_ranges);
            return evaluate_comparison(op, r0, r1);
        }
        default:
            return full_range_of(inst->type());
    }
}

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

    // A comparison yields 0 or 1, so the edge taken fixes its value.
    set_val_range(cond, ValueRange::constant(is_true_edge ? 1 : 0));

    const Value* lhs = cdef->operand(0);
    const Value* rhs = cdef->operand(1);
    if (!is_int_value(lhs) || !is_int_value(rhs)) return;

    ValueRange r_lhs = get_context_range(lhs, ranges);
    ValueRange r_rhs = get_context_range(rhs, ranges);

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
        // Unsigned order agrees with signed order only among non-negative
        // values: a negative bound is a huge unsigned number and bounds
        // nothing. So an unsigned fact says something only when the side
        // doing the bounding is known non-negative.
        case Opcode::ult: {
            if (r_rhs.min_val >= 0) {
                r_lhs.intersect_with(ValueRange::range(0, sat_sub(r_rhs.max_val, 1)));
                set_val_range(lhs, r_lhs);
                r_rhs.intersect_with(ValueRange::range(1, INT64_MAX));
                set_val_range(rhs, r_rhs);
            }
            break;
        }
        case Opcode::ule: {
            if (r_rhs.min_val >= 0) {
                r_lhs.intersect_with(ValueRange::range(0, r_rhs.max_val));
                set_val_range(lhs, r_lhs);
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
            break;
        }
        case Opcode::uge: {
            if (r_lhs.min_val >= 0) {
                r_rhs.intersect_with(ValueRange::range(0, r_lhs.max_val));
                set_val_range(rhs, r_rhs);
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

void RangeAnalysis::infer_loop_induction_variables(const LoopAnalysis& loops) {
    for (LoopInfo* loop : loops.post_order_loops()) {
        if (!loop) continue;
        BasicBlock* header = loop->header();
        if (!header || loop->latches().size() != 1) continue;
        BasicBlock* latch = loop->latches()[0];
        BasicBlock* preheader = loop->preheader();
        if (!preheader) {
            std::vector<BasicBlock*> outside_preds;
            for (BasicBlock* pred : header->predecessors()) {
                if (pred && !loop->contains(pred)) {
                    outside_preds.push_back(pred);
                }
            }
            if (outside_preds.size() == 1) {
                preheader = outside_preds[0];
            }
        }
        if (!preheader) continue;

        Instruction* ph_term = preheader->terminator();
        Instruction* latch_term = latch->terminator();
        Instruction* hdr_term = header->terminator();
        if (!ph_term || !latch_term || !hdr_term || hdr_term->opcode() != Opcode::br_if) continue;

        BranchTarget* ph_bt = nullptr;
        if (ph_term->opcode() == Opcode::br && ph_term->branch_target().block == header) {
            ph_bt = &ph_term->branch_target();
        } else if (ph_term->opcode() == Opcode::br_if) {
            if (ph_term->true_target().block == header) ph_bt = &ph_term->true_target();
            else if (ph_term->false_target().block == header) ph_bt = &ph_term->false_target();
        }
        if (!ph_bt || ph_bt->args.size() != header->param_count()) continue;
        // Both edges of a br_if into the header could carry different values.
        if (ph_term->opcode() == Opcode::br_if &&
            ph_term->true_target().block == header && ph_term->false_target().block == header) continue;

        BranchTarget* latch_bt = nullptr;
        if (latch_term->opcode() == Opcode::br && latch_term->branch_target().block == header) {
            latch_bt = &latch_term->branch_target();
        }
        if (!latch_bt || latch_bt->args.size() != header->param_count()) continue;

        bool body_is_true = loop->contains(hdr_term->true_target().block);
        bool body_is_false = loop->contains(hdr_term->false_target().block);
        if (body_is_true == body_is_false) continue;

        Value* cond = hdr_term->operand(0);
        if (!cond || !cond->is_instruction()) continue;
        auto is_bool_tree = [](auto& self, const Value* v, int depth) -> bool {
            if (!v || !v->is_instruction() || depth > 5) return false;
            const Instruction* d = v->defining_instruction();
            if (!d) return false;
            if (is_comparison(d->opcode())) return true;
            int64_t c = 0;
            if (get_const_int(v, c)) return c == 0 || c == 1;
            if ((d->opcode() == Opcode::and_ || d->opcode() == Opcode::or_) && d->operand_count() == 2) {
                return self(self, d->operand(0), depth + 1) && self(self, d->operand(1), depth + 1);
            }
            return false;
        };
        std::vector<std::pair<Instruction*, bool>> cmps;
        auto collect_cmps = [&](auto& self, Value* v, bool is_true, int depth) -> void {
            if (!v || !v->is_instruction() || depth > 4) return;
            Instruction* def = v->defining_instruction();
            if (!def) return;
            if (def->opcode() == Opcode::and_ && is_true && is_bool_tree(is_bool_tree, v, 0)) {
                self(self, def->operand(0), true, depth + 1);
                self(self, def->operand(1), true, depth + 1);
            } else if (def->opcode() == Opcode::or_ && !is_true) {
                self(self, def->operand(0), false, depth + 1);
                self(self, def->operand(1), false, depth + 1);
            } else if (is_comparison(def->opcode())) {
                cmps.emplace_back(def, is_true);
            }
        };
        collect_cmps(collect_cmps, cond, body_is_true, 0);
        if (cmps.empty()) continue;

        auto commute_op = [](Opcode op) noexcept -> Opcode {
            switch (op) {
                case Opcode::slt: return Opcode::sgt;
                case Opcode::sle: return Opcode::sge;
                case Opcode::sgt: return Opcode::slt;
                case Opcode::sge: return Opcode::sle;
                case Opcode::ult: return Opcode::ugt;
                case Opcode::ule: return Opcode::uge;
                case Opcode::ugt: return Opcode::ult;
                case Opcode::uge: return Opcode::ule;
                default: return op;
            }
        };

        for (const auto& [cmp, cmp_true] : cmps) {
            Opcode base_op = cmp_true ? cmp->opcode() : invert_comparison_opcode(cmp->opcode());
            Value* raw_lhs = cmp->operand(0);
            Value* raw_rhs = cmp->operand(1);
            if (!is_int_value(raw_lhs) || !is_int_value(raw_rhs)) continue;

            for (size_t i = 0; i < header->param_count(); ++i) {
                Value* param = header->param(i);
                Opcode cmp_op = base_op;
                Value* cmp_rhs = nullptr;
                if (param == raw_lhs && loop->is_loop_invariant(raw_rhs)) {
                    cmp_rhs = raw_rhs;
                } else if (param == raw_rhs && loop->is_loop_invariant(raw_lhs)) {
                    cmp_rhs = raw_lhs;
                    cmp_op = commute_op(base_op);
                } else {
                    continue;
                }
                Value* init_v = ph_bt->args[i];
                Value* step_v = latch_bt->args[i];
                if (!step_v || !step_v->is_instruction()) continue;
                Instruction* sdef = step_v->defining_instruction();
                if (!sdef || sdef->opcode() != Opcode::add) continue;
                Value* sop0 = sdef->operand(0);
                Value* sop1 = sdef->operand(1);
                Value* step_c_v = (sop0 == param) ? sop1 : ((sop1 == param) ? sop0 : nullptr);
                int64_t step_c = 0;
                if (!step_c_v || !get_const_int(step_c_v, step_c) || step_c <= 0) continue;

                const bool strict = cmp_op == Opcode::slt || cmp_op == Opcode::ult;
                const bool non_strict = cmp_op == Opcode::sle || cmp_op == Opcode::ule;
                if (!strict && !non_strict) continue;
                const bool is_unsigned = cmp_op == Opcode::ult || cmp_op == Opcode::ule;

                const ValueRange init_r = get_range(init_v);
                const ValueRange lim_r = get_range(cmp_rhs);
                if (init_r.is_empty() || lim_r.is_empty()) continue;
                // Unsigned bounds agree with signed ones only for non-negative values.
                if (is_unsigned && (init_r.min_val < 0 || lim_r.min_val < 0)) continue;

                // Largest value the body sees, and the largest the step can then
                // produce. If that step could wrap, the variable can come back
                // around below its start and none of this holds.
                const int64_t type_max = param->type() == Type::i32() ? INT32_MAX : INT64_MAX;
                const int64_t body_max = strict ? sat_sub(lim_r.max_val, 1) : lim_r.max_val;
                if (body_max > type_max - step_c) continue;
                const int64_t after_step_max = body_max + step_c;

                // Every value the header sees is the start value or one step past
                // a value the body saw.
                ValueRange header_r = ValueRange::range(init_r.min_val, std::max(init_r.max_val, after_step_max));
                ValueRange body_r = ValueRange::range(init_r.min_val, body_max);

                if (ValueRange* gr = global_ranges_.find(param)) {
                    header_r.intersect_with(*gr);
                    body_r.intersect_with(*gr);
                    *gr = header_r;
                } else {
                    global_ranges_.insert(param, header_r);
                }
                for (BasicBlock* lbb : loop->blocks()) {
                    block_ranges_[lbb][param] = (lbb == header) ? header_r : body_r;
                }
            }
        }
    }
}

// The dominator tree below `root` in pre-order, each block's ranges in scope
// while its subtree is visited and rolled back after. Iterative: the tree of
// a long straight-line function is as deep as the function is long, and a
// bundled library's top level overflowed the stack as a recursion.
void RangeAnalysis::visit_dominator_block(
    const BasicBlock* root,
    const BasicBlock* root_idom,
    const DominatorTree& dom,
    DenseIdMap<Value, ValueRange>& current_ranges
) {
    using Rollback = std::vector<std::pair<const Value*, std::optional<ValueRange>>>;
    std::vector<Rollback> rollbacks;
    std::vector<const BasicBlock*> path;
    walk_dominator_tree(
        dom, root,
        [&](const BasicBlock* bb) {
            const BasicBlock* idom = path.empty() ? root_idom : path.back();
            path.push_back(bb);
            visit_.insert(bb, static_cast<uint32_t>(subtree_end_.size()));
            subtree_end_.push_back(UINT32_MAX);  // open while its subtree is walked
            rollbacks.emplace_back();
            enter_dominator_block(bb, idom, current_ranges, rollbacks.back());
        },
        [&](const BasicBlock* bb) {
            subtree_end_[*visit_.find(bb)] = static_cast<uint32_t>(subtree_end_.size() - 1);
            Rollback& rollback = rollbacks.back();
            for (auto it = rollback.rbegin(); it != rollback.rend(); ++it) {
                if (it->second.has_value()) {
                    current_ranges[it->first] = *it->second;
                } else {
                    current_ranges.erase(it->first);
                }
            }
            rollbacks.pop_back();
            path.pop_back();
        });
}

void RangeAnalysis::enter_dominator_block(
    const BasicBlock* bb,
    const BasicBlock* idom,
    DenseIdMap<Value, ValueRange>& current_ranges,
    std::vector<std::pair<const Value*, std::optional<ValueRange>>>& rollback
) {
    auto set_range = [&](const Value* val, const ValueRange& r) {
        if (ValueRange* cur = current_ranges.find(val)) {
            rollback.emplace_back(val, *cur);
            *cur = r;
        } else {
            rollback.emplace_back(val, std::nullopt);
            current_ranges.insert(val, r);
        }
    };

    // Load any existing block parameter ranges for this block (e.g. from loop IV inference)
    auto b_it = block_ranges_.find(bb);
    if (b_it != block_ranges_.end()) {
        for (const auto& [param_v, r] : b_it->second) {
            // Both the inherited range and the induction range hold here.
            ValueRange refined = r;
            refined.intersect_with(get_context_range(param_v, current_ranges));
            set_range(param_v, refined);
        }
    }

    if (bb->predecessors().size() == 1) {
        BasicBlock* pred = bb->predecessors()[0];
        Instruction* term = pred ? pred->terminator() : nullptr;
        if (term && term->opcode() == Opcode::br_if) {
            Value* cond = term->operand(0);
            bool to_true = (term->true_target().block == bb && term->false_target().block != bb);
            bool to_false = (term->false_target().block == bb && term->true_target().block != bb);
            if (to_true || to_false) {
                apply_branch_condition(cond, to_true, current_ranges, rollback);
            }
        }
    }

    // Evaluate instructions in basic block
    for (const Instruction* inst : *bb) {
        if (!inst) continue;
        if (inst->produces_value()) {
            ValueRange r = fit_to_type(evaluate_instruction(inst, current_ranges), inst->type());
            set_range(inst->result(), r);

            if (ValueRange* gr = global_ranges_.find(inst->result())) {
                gr->union_with(r);
            } else {
                global_ranges_.insert(inst->result(), r);
            }
        }
    }

    // What this block changed, at the values the changes left in place. Every
    // write above went through `rollback`, so its entries name exactly the
    // values whose in-scope range differs here from the dominator's.
    (void)idom;
    const uint32_t block = *visit_.find(bb);
    for (const auto& entry : rollback) {
        if (const ValueRange* cur = current_ranges.find(entry.first)) {
            stage_write(entry.first, block, *cur);
        }
    }
}

void RangeAnalysis::stage_write(const Value* v, uint32_t block, const ValueRange& r) {
    int32_t& latest = last_staged_.get_or_insert(v, -1);
    if (latest >= 0 && staged_[static_cast<size_t>(latest)].second.block == block) {
        staged_[static_cast<size_t>(latest)].second.range = r;  // the block's last write wins
        return;
    }
    // The blocks still open in the walk are exactly the dominators of this
    // one, so the nearest dominating write is the first open one up the
    // value's chain.
    int32_t up = latest;
    while (up >= 0) {
        const Pass3Write& w = staged_[static_cast<size_t>(up)].second;
        if (subtree_end_[w.block] == UINT32_MAX) break;
        up = w.enclosing;
    }
    latest = static_cast<int32_t>(staged_.size());
    staged_.push_back({v, Pass3Write{block, up, r}});
}

void RangeAnalysis::index_writes() {
    // One run per value, each in walk order (the preorder), so a run is
    // sorted by block; the enclosing links follow the writes to their runs.
    std::vector<uint32_t> counts;
    for (const auto& [v, w] : staged_) {
        uint32_t& run = write_run_.get_or_insert(v, static_cast<uint32_t>(counts.size()));
        if (run == counts.size()) counts.push_back(0);
        ++counts[run];
    }
    write_start_.assign(counts.size() + 1, 0);
    for (size_t i = 0; i < counts.size(); ++i) write_start_[i + 1] = write_start_[i] + counts[i];
    std::vector<uint32_t> fill(write_start_.begin(), write_start_.end() - 1);
    std::vector<int32_t> moved(staged_.size());
    writes_.resize(staged_.size());
    for (size_t i = 0; i < staged_.size(); ++i) {
        const uint32_t at = fill[*write_run_.find(staged_[i].first)]++;
        moved[i] = static_cast<int32_t>(at);
        writes_[at] = staged_[i].second;
    }
    for (Pass3Write& w : writes_) {
        if (w.enclosing >= 0) w.enclosing = moved[static_cast<size_t>(w.enclosing)];
    }
    std::vector<std::pair<const Value*, Pass3Write>>().swap(staged_);
    last_staged_.clear();
}

void RangeAnalysis::run_analysis(Function& fn, const DominatorTree& dom, const LoopAnalysis& loops) {
    global_ranges_.clear();
    block_ranges_.clear();
    visit_.clear();
    subtree_end_.clear();
    write_run_.clear();
    write_start_.clear();
    writes_.clear();
    staged_.clear();
    last_staged_.clear();
    pass3_initial_ranges_.clear();

    global_ranges_.reserve(fn.current_next_value_id());

    // Build Reverse Post-Order once so forward range propagation settles acyclic
    // chains in 1-2 passes even when blocks were appended out of CFG order.
    std::vector<const BasicBlock*> rpo;
    rpo.reserve(fn.blocks().size());
    {
        DenseIdMap<BasicBlock, uint8_t> seen(fn.current_next_block_id());
        struct Frame {
            const BasicBlock* bb;
            std::vector<BasicBlock*> succs;
            size_t next;
        };
        std::vector<Frame> stack;
        auto push = [&](const BasicBlock* b) {
            if (b && seen.insert(b, 1)) stack.push_back({b, b->successors(), 0});
        };
        auto walk = [&](const BasicBlock* root) {
            const size_t base = rpo.size();
            push(root);
            while (!stack.empty()) {
                Frame& f = stack.back();
                if (f.next == f.succs.size()) {
                    rpo.push_back(f.bb);
                    stack.pop_back();
                } else {
                    push(f.succs[f.next++]);
                }
            }
            std::reverse(rpo.begin() + static_cast<ptrdiff_t>(base), rpo.end());
        };
        if (const BasicBlock* entry = fn.entry_block()) walk(entry);
        for (const BasicBlock* bb : fn.blocks()) {
            if (bb && !seen.contains(bb)) walk(bb);
        }
    }

    // Pass 1: Forward evaluation of instructions and block parameters in RPO.
    constexpr size_t kWidenAfter = 4;
    constexpr size_t kMaxIterations = 64;
    auto widen = [](ValueRange next, const ValueRange& prev, Type t) {
        next.union_with(prev);
        const ValueRange limits = full_range_of(t);
        if (next.max_val > prev.max_val) next.max_val = limits.max_val;
        if (next.min_val < prev.min_val) next.min_val = limits.min_val;
        return next;
    };
    std::vector<ValueRange> param_ranges;
    bool converged = false;
    for (size_t iter = 0; iter < kMaxIterations; ++iter) {
        bool changed = false;
        for (const BasicBlock* bb : rpo) {
            const size_t nparams = bb->param_count();
            if (bb == fn.entry_block()) {
                for (size_t i = 0; i < nparams; ++i) {
                    Value* p = bb->param(i);
                    if (p && !global_ranges_.contains(p)) {
                        ValueRange r = (p->type() == Type::i32()) ? ValueRange::range(INT32_MIN, INT32_MAX) : ValueRange::full();
                        global_ranges_.insert(p, r);
                        changed = true;
                    }
                }
            } else if (nparams > 0) {
                param_ranges.assign(nparams, ValueRange::empty());
                for (const BasicBlock* pred : bb->predecessors()) {
                    if (!pred) continue;
                    const Instruction* term = pred->terminator();
                    if (!term) continue;
                    auto from_target = [&](const BranchTarget& bt) {
                        if (bt.block != bb) return;
                        const size_t n = (std::min)(nparams, bt.args.size());
                        for (size_t i = 0; i < n; ++i) {
                            const Value* arg = bt.args[i];
                            if (!arg) continue;
                            int64_t c = 0;
                            if (get_const_int(arg, c)) {
                                param_ranges[i].union_with(ValueRange::constant(c));
                            } else if (const ValueRange* gr = global_ranges_.find(arg)) {
                                param_ranges[i].union_with(*gr);
                            }
                        }
                    };
                    from_target(term->branch_target());
                    from_target(term->true_target());
                    from_target(term->false_target());
                    for (const auto& sc : term->switch_cases()) from_target(sc.target);
                }
                for (size_t i = 0; i < nparams; ++i) {
                    Value* p = bb->param(i);
                    if (!p) continue;
                    ValueRange param_r = fit_to_type(param_ranges[i], p->type());
                    if (!param_r.is_empty()) {
                        ValueRange* cur = global_ranges_.find(p);
                        if (!cur) {
                            global_ranges_.insert(p, param_r);
                            changed = true;
                        } else if (*cur != param_r) {
                            if (iter >= kWidenAfter) param_r = widen(param_r, *cur, p->type());
                            if (*cur != param_r) {
                                *cur = param_r;
                                changed = true;
                            }
                        }
                    }
                }
            }

            for (const Instruction* inst : *bb) {
                if (!inst || !inst->produces_value()) continue;
                ValueRange r = fit_to_type(evaluate_instruction(inst, global_ranges_), inst->type());
                ValueRange* cur = global_ranges_.find(inst->result());
                if (!cur) {
                    global_ranges_.insert(inst->result(), r);
                    changed = true;
                } else if (*cur != r) {
                    if (iter >= kWidenAfter) r = widen(r, *cur, inst->type());
                    if (*cur != r) {
                        *cur = r;
                        changed = true;
                    }
                }
            }
        }
        if (!changed) {
            converged = true;
            break;
        }
    }
    if (!converged) {
        global_ranges_.for_each_mut([](const Value* val, ValueRange& r) {
            r = full_range_of(val->type());
        });
    }

    // Pass 2: Loop induction variable inference
    infer_loop_induction_variables(loops);

    // Pass 3: Path-sensitive refinement across dominator tree.
    if (fn.entry_block()) {
        pass3_initial_ranges_ = global_ranges_;
        visit_.reserve(fn.current_next_block_id());
        last_staged_.reserve(fn.current_next_value_id());
        visit_dominator_block(fn.entry_block(), nullptr, dom, pass3_initial_ranges_);
        index_writes();
    }
}

void RangeAnalysis::dump(std::ostream& os) const {
    os << "=== Value Range Analysis Dump ===\n";
    global_ranges_.for_each([&](const Value* val, const ValueRange& r) {
        if (val) os << "  v" << val->id() << " : " << r << "\n";
    });
}

} // namespace brass
