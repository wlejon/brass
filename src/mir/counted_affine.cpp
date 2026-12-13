#include "counted_affine.hpp"
#include <brass/mir/builder.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/mir/uses.hpp>
#include <algorithm>
#include <cstdlib>

namespace brass::counted_affine {

namespace {

bool const_i32(const Value* v, int32_t& out) {
    if (!v || !v->is_instruction()) return false;
    const Instruction* d = v->defining_instruction();
    if (!d || d->opcode() != Opcode::iconst_i32) return false;
    out = d->imm_i32();
    return true;
}

} // namespace

bool const_i64(const Value* v, int64_t& out) {
    if (!v || !v->is_instruction()) return false;
    const Instruction* d = v->defining_instruction();
    if (!d) return false;
    if (d->opcode() == Opcode::iconst_i64) {
        out = d->imm_i64();
        return true;
    }
    return false;
}

bool Affine::add_term(Value* v, int64_t coef) {
    for (auto& t : terms) {
        if (t.first == v) {
            t.second += coef;
            return std::llabs(t.second) <= kMaxCoef;
        }
    }
    terms.emplace_back(v, coef);
    return terms.size() <= kMaxTerms;
}

bool Affine::plus(const Affine& o, int64_t sign) {
    if (o.iv_scale && o.iv_scale_coef != 0) {
        if (!iv_scale) {
            iv_scale = o.iv_scale;
            iv_scale_coef = sign * o.iv_scale_coef;
        } else if (iv_scale == o.iv_scale) {
            iv_scale_coef += sign * o.iv_scale_coef;
            if (iv_scale_coef == 0) iv_scale = nullptr;
        } else {
            return false;
        }
        if (std::llabs(iv_scale_coef) > kMaxCoef) return false;
    }
    iv_coef += sign * o.iv_coef;
    for (const auto& t : o.terms) {
        if (!add_term(t.first, sign * t.second)) return false;
    }
    c += sign * o.c;
    return std::llabs(iv_coef) <= kMaxCoef && std::llabs(c) <= kMaxConst;
}

bool Affine::scale(int64_t k) {
    if (iv_scale) {
        iv_scale_coef *= k;
        if (iv_scale_coef == 0) iv_scale = nullptr;
        else if (std::llabs(iv_scale_coef) > kMaxCoef) return false;
    }
    iv_coef *= k;
    for (auto& t : terms) {
        t.second *= k;
        if (std::llabs(t.second) > kMaxCoef) return false;
    }
    c *= k;
    return std::llabs(iv_coef) <= kMaxCoef && std::llabs(c) <= kMaxConst;
}

bool same_function(const Affine& a, const Affine& b) {
    if (a.iv_coef != b.iv_coef || a.iv_scale != b.iv_scale || a.iv_scale_coef != b.iv_scale_coef || a.c != b.c) {
        return false;
    }
    // Terms whose coefficients cancelled stay in the list with a zero.
    auto nonzero = [](const Affine& x) {
        size_t n = 0;
        for (const auto& t : x.terms) n += t.second != 0;
        return n;
    };
    if (nonzero(a) != nonzero(b)) return false;
    for (const auto& t : a.terms) {
        if (t.second == 0) continue;
        if (std::find(b.terms.begin(), b.terms.end(), t) == b.terms.end()) return false;
    }
    return true;
}

bool Matcher::match(Value* v, Affine& out, int depth) const {
    out = Affine{};
    if (!v || v->type() != Type::i64() || depth > 12) return false;
    if (v == iv_) {
        out.iv_coef = 1;
        return true;
    }
    if (iv_ && iv_->type() == Type::i32() && v->is_instruction()) {
        const Instruction* d = v->defining_instruction();
        if (d && d->opcode() == Opcode::sext_i64 && d->operand_count() == 1 && d->operand(0) == iv_) {
            out.iv_coef = 1;
            return true;
        }
    }
    int64_t k = 0;
    if (const_i64(v, k)) {
        if (std::llabs(k) > kMaxConst) return false;
        out.c = k;
        return true;
    }
    // A widened invariant int32 is the int32 itself as a term, so the
    // same index computed at 32 and at 64 bits matches as one function.
    if (Value* narrow = invariant_int32(v)) return out.add_term(narrow, 1);
    if (loop_.is_loop_invariant(v)) return out.add_term(v, 1);
    if (!v->is_instruction()) return false;
    const Instruction* d = v->defining_instruction();
    if (!d || d->operand_count() != 2) return false;
    Affine a, b;
    switch (d->opcode()) {
        case Opcode::add:
        case Opcode::sub:
            if (!match(d->operand(0), a, depth + 1) || !match(d->operand(1), b, depth + 1)) return false;
            out = a;
            return out.plus(b, d->opcode() == Opcode::add ? 1 : -1);
        case Opcode::mul: {
            for (int i = 0; i < 2; ++i) {
                Value* other = d->operand(1 - i);
                if (const_i64(d->operand(i), k)) {
                    if (std::llabs(k) > kMaxCoef || !match(other, out, depth + 1)) return false;
                    return out.scale(k);
                }
            }
            for (int i = 0; i < 2; ++i) {
                Value* s = d->operand(i);
                if (!loop_.is_loop_invariant(s) || s->type() != Type::i64()) continue;
                if (!match(d->operand(1 - i), a, depth + 1)) return false;
                if (a.is_iv()) {
                    out.iv_scale = s;
                    out.iv_scale_coef = 1;
                    return true;
                }
                return false;
            }
            return false;
        }
        case Opcode::shl:
            if (!const_i64(d->operand(1), k) || k < 0 || k > 6 || !match(d->operand(0), out, depth + 1)) {
                return false;
            }
            return out.scale(int64_t{1} << k);
        default:
            return false;
    }
}

bool Matcher::match32(Value* v, Affine& out, int depth) const {
    out = Affine{};
    if (!v || v->type() != Type::i32() || depth > 12) return false;
    if (v == iv_) {
        out.iv_coef = 1;
        return true;
    }
    int32_t k = 0;
    if (const_i32(v, k)) {
        out.c = k;
        return true;
    }
    if (loop_.is_loop_invariant(v)) return out.add_term(v, 1);
    if (!v->is_instruction()) return false;
    const Instruction* d = v->defining_instruction();
    if (!d) return false;
    if (d->opcode() == Opcode::trunc_i32 && d->operand_count() == 1) return match(d->operand(0), out, depth + 1);
    if (d->operand_count() != 2) return false;
    Affine a, b;
    switch (d->opcode()) {
        case Opcode::add:
        case Opcode::sub:
            if (!match32(d->operand(0), a, depth + 1) || !match32(d->operand(1), b, depth + 1)) return false;
            out = a;
            return out.plus(b, d->opcode() == Opcode::add ? 1 : -1);
        case Opcode::mul:
            for (int i = 0; i < 2; ++i) {
                if (const_i32(d->operand(i), k)) {
                    if (std::abs(k) > kMaxCoef || !match32(d->operand(1 - i), out, depth + 1)) return false;
                    return out.scale(k);
                }
            }
            for (int i = 0; i < 2; ++i) {
                Value* s = d->operand(i);
                if (!loop_.is_loop_invariant(s) || s->type() != Type::i32()) continue;
                if (!match32(d->operand(1 - i), a, depth + 1)) return false;
                if (a.is_iv()) {
                    out.iv_scale = s;
                    out.iv_scale_coef = 1;
                    return true;
                }
                return false;
            }
            return false;
        case Opcode::shl:
            if (!const_i32(d->operand(1), k) || k < 0 || k > 6 || !match32(d->operand(0), out, depth + 1)) {
                return false;
            }
            return out.scale(int64_t{1} << k);
        default:
            return false;
    }
}

Value* Matcher::invariant_int32(Value* v) const {
    if (!v->is_instruction()) return nullptr;
    const Instruction* d = v->defining_instruction();
    if (!d || d->opcode() != Opcode::sext_i64 || d->operand_count() != 1) return nullptr;
    Value* n = d->operand(0);
    int32_t k = 0;
    // A constant may sit in the loop, where the preheader cannot read it.
    if (const_i32(n, k)) return nullptr;
    return n && n->type() == Type::i32() && loop_.is_loop_invariant(n) ? n : nullptr;
}

const Value* back_edge_value(const Value* arg) {
    if (!arg || !arg->is_block_param()) return arg;
    const BasicBlock* via = arg->defining_block();
    if (!via || via->predecessors().size() != 1) return arg;
    size_t at = 0;
    while (at < via->param_count() && via->param(at) != arg) ++at;
    const Instruction* t = via->predecessors()[0]->terminator();
    if (!t || at == via->param_count()) return arg;
    const Value* found = nullptr;
    int edges = 0;
    for_each_edge(*t, [&](const BranchTarget& bt) {
        if (bt.block != via) return;
        ++edges;
        if (at < bt.args.size()) found = bt.args[at];
    });
    return edges == 1 && found ? found : arg;
}

bool counted_loop(const LoopInfo& loop, BasicBlock* preheader, Counted& out, bool allow_i32, bool allow_step) {
    BasicBlock* header = loop.header();
    const Instruction* ph_term = preheader->terminator();
    const Instruction* hdr_term = header->terminator();
    if (!ph_term || ph_term->opcode() != Opcode::br || ph_term->branch_target().block != header) return false;
    if (!hdr_term || hdr_term->opcode() != Opcode::br_if) return false;
    const bool stays_on_true = loop.contains(hdr_term->true_target().block);
    if (stays_on_true == loop.contains(hdr_term->false_target().block)) return false;
    const Value* cond = hdr_term->operand(0);
    if (!cond || !cond->is_instruction()) return false;
    Instruction* cmp = const_cast<Instruction*>(cond->defining_instruction());
    if (!cmp || cmp->operand_count() != 2) return false;
    // The test under which the loop goes on.
    Opcode stays = cmp->opcode();
    if (!stays_on_true) {
        if (stays == Opcode::sgt) stays = Opcode::sle;
        else if (stays == Opcode::sge) stays = Opcode::slt;
        else return false;
    }
    if (stays != Opcode::slt && stays != Opcode::sle) return false;
    Value* lhs = cmp->operand(0);
    Value* lim = cmp->operand(1);
    Value* iv = lhs;
    bool wide_cmp = false;
    if (allow_i32 && lhs && lhs->type() == Type::i64() && lhs->is_instruction()) {
        const Instruction* ld = lhs->defining_instruction();
        if (ld && ld->opcode() == Opcode::sext_i64 && ld->operand_count() == 1 &&
            ld->operand(0) && ld->operand(0)->type() == Type::i32()) {
            iv = ld->operand(0);
            wide_cmp = true;
        }
    }
    if (!iv || !iv->is_block_param() || iv->defining_block() != header) return false;
    const bool iv_is_i32 = (iv->type() == Type::i32());
    if (iv_is_i32) {
        if (!allow_i32) return false;
        if (!lim || !loop.is_loop_invariant(lim)) return false;
        if (wide_cmp ? (lim->type() != Type::i64()) : (lim->type() != Type::i32())) return false;
    } else {
        if (iv->type() != Type::i64()) return false;
        if (!lim || lim->type() != Type::i64() || !loop.is_loop_invariant(lim)) return false;
    }
    if (loop.latches().empty()) return false;
    for (size_t i = 0; i < header->param_count(); ++i) {
        if (header->param(i) != iv) continue;
        // Every back edge carries the same iv + 1.
        const Value* next = nullptr;
        bool same = true;
        for (const BasicBlock* latch : loop.latches()) {
            const Instruction* t = latch->terminator();
            if (!t) return false;
            for_each_edge(*t, [&](const BranchTarget& bt) {
                if (bt.block != header || i >= bt.args.size()) return;
                const Value* v = back_edge_value(bt.args[i]);
                if (!next) next = v;
                else if (next != v) same = false;
            });
        }
        if (!same || !next) return false;
        const Instruction* step = next->is_instruction() ? next->defining_instruction() : nullptr;
        if (!step || step->opcode() != Opcode::add) return false;
        const Value* step_val = step->operand(0) == iv ? step->operand(1) : step->operand(1) == iv ? step->operand(0) : nullptr;
        int64_t stride = 0;
        if (iv_is_i32) {
            int32_t k32 = 0;
            if (!const_i32(step_val, k32)) return false;
            stride = k32;
        } else {
            if (!const_i64(step_val, stride)) return false;
        }
        if (stride < 1 || (!allow_step && stride != 1) || stride > kMaxCoef) return false;
        out.iv_idx = i;
        out.iv = iv;
        out.init = ph_term->branch_target().args[i];
        out.last = lim;
        out.step = stride;
        out.inclusive = stays == Opcode::sle;
        out.iv_is_i32 = iv_is_i32;
        out.wide_cmp = wide_cmp;
        out.hdr_cmp = cmp;
        return true;
    }
    return false;
}

Value* emit_last_iv(Builder& b, Value* init, Value* lim_hi, int64_t step) {
    if (step <= 1) return lim_hi;
    Value* diff = b.build_sub(lim_hi, init);
    Value* zero = b.build_iconst_i64(0);
    Value* nonneg = b.build_select(b.build_sge(diff, zero), diff, zero);
    Value* aligned = nullptr;
    if ((step & (step - 1)) == 0) {
        aligned = b.build_and(nonneg, b.build_iconst_i64(~(step - 1)));
    } else {
        Value* s = b.build_iconst_i64(step);
        aligned = b.build_mul(b.build_udiv(nonneg, s), s);
    }
    return b.build_add(init, aligned);
}

} // namespace brass::counted_affine
