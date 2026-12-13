#include "range_check_version.hpp"
#include "range_check_overflow.hpp"
#include "ir_clone.hpp"
#include "counted_affine.hpp"
#include <brass/mir/builder.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/mir/uses.hpp>
#include <brass/mir/verifier.hpp>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// Loop predication for range checks: an inner counted loop
//
//     for (iv = init; iv < lim; iv++) { ... if (idx ult len) <in bounds> ... }
//
// whose checks' indices are affine in iv (idx = a*iv + k, a and k and len
// loop-invariant) passes every check on every iteration exactly when each
// check passes at iv = init and iv = lim - 1: an affine function's extremes
// over an interval are at its ends, and an index from 0 to below len at both
// ends is from 0 to below len between them. So the preheader tests the ends
// once and branches to a copy of the loop with those checks taken as passed,
// or to the loop as it is, which still checks each one. That is what lets a
// loop over a typed array whose length or extent is only known at run time
// (a stencil, a matrix product with its sizes passed in) run without its
// bounds checks, and then vectorize and strength-reduce as a loop with known
// sizes does.
//
// The preheader computes the ends in wrapping i64 arithmetic, so it also tests
// that no term is large enough for that to wrap: each invariant term within
// +-2^52 (a coefficient is at most 64 and there are at most eight terms), an
// invariant scale of iv within +-2^31, and init and lim within +-2^31. Then
// the ends it computes are the exact integers, and the loop's own index
// arithmetic, wrapping or not, computes the same values modulo 2^64, which
// are exact because they lie in [0, len).
//
// A check may also be made at 32 bits, as a front end that keeps its numbers
// as i64 and indexes with their low halves does: `ult.i32 idx, len` with idx
// built from `trunc` of an affine i64, i32 adds, and invariant i32s. The loop
// computes idx modulo 2^32, so when the exact value lies in [0, zext(len))
// at both ends it lies there throughout, below 2^32, and the 32 bits the loop
// holds are that value. The same front end tests that an index fits in an
// int32 before using its low half: `eq(sext(a32), a64)` with a32 and a64 the
// same affine function, at 32 and 64 bits. That holds wherever the exact
// value is an int32, which the ends decide the same way.
//
// The loop's back edges may be several (an interrupt poll on the way back is
// a second latch), so long as each carries iv + 1 back to the header, itself
// or through the parameter of a block with one predecessor that passes it.

namespace brass {

namespace {

using counted_affine::Affine;
using counted_affine::const_i64;
using counted_affine::Counted;
using counted_affine::Matcher;
using counted_affine::counted_loop;
using counted_affine::same_function;

constexpr int64_t kTermBound = int64_t{1} << 52;
constexpr int64_t kIvBound = int64_t{1} << 31;
constexpr size_t kMaxLoopInstructions = 2000;
constexpr const char* kCopySuffix = "_rcv";

struct Check {
    enum class Kind { Below, FitsInt32, WithinBound, SgeZero, SltInv, SleInv, InvariantBool };
    Instruction* term;  // br_if
    Affine idx;
    Value* len;         // Below/SltInv/SleInv/InvariantBool: bound or invariant bool
    Value* narrow_index = nullptr;  // Below at 32 bits: the i32 index compared
    std::vector<Affine> i32_reqs;   // intermediate i32 subexpressions that must stay in int32
    std::vector<Affine> nonneg_reqs; // subexpressions that must stay >= 0 (e.g. -0 mul guard)
    int64_t bound_val = 0;          // WithinBound: B in |idx| <= B
    Kind kind = Kind::Below;
    bool pass_on_true = true;
};

// A loop value used past the loop, under `exit`, and the exit's parameter
// that carries it there.
struct Escape {
    BasicBlock* exit;
    Value* value;
    Value* param;
};

// A value the preheader can use: a constant is built again there (a constant
// defined in the loop counts as invariant but does not dominate it).
Value* at_preheader(Builder& b, Value* v) {
    int64_t k = 0;
    if (const_i64(v, k)) return b.build_iconst_i64(k);
    return v;
}

Value* at_preheader_i64(Builder& b, Value* v) {
    if (v && v->type() == Type::i32()) {
        if (v->is_instruction()) {
            const Instruction* d = v->defining_instruction();
            if (d && d->opcode() == Opcode::iconst_i32) {
                return b.build_iconst_i64(static_cast<int64_t>(d->imm_i32()));
            }
        }
        return b.build_sext_i64(v);
    }
    return at_preheader(b, v);
}

bool const_i32_val(const Value* v, int32_t& out) {
    if (!v || !v->is_instruction()) return false;
    const Instruction* d = v->defining_instruction();
    if (!d || d->opcode() != Opcode::iconst_i32) return false;
    out = d->imm_i32();
    return true;
}

void collect_i32_subexprs(Value* v, const Matcher& m, const LoopInfo& loop,
                          std::vector<Affine>& reqs, int depth = 0) {
    if (!v || v->type() != Type::i32() || depth > 8 || loop.is_loop_invariant(v) || !v->is_instruction()) return;
    const Instruction* d = v->defining_instruction();
    if (!d || !loop.contains(d->parent())) return;
    if (d->opcode() == Opcode::add || d->opcode() == Opcode::sub ||
        d->opcode() == Opcode::mul || d->opcode() == Opcode::shl) {
        Affine a;
        if (m.match32(v, a) && !a.is_invariant()) reqs.push_back(a);
        for (size_t i = 0; i < d->operand_count(); ++i) {
            collect_i32_subexprs(d->operand(i), m, loop, reqs, depth + 1);
        }
    }
}

bool match_exact_i64(Value* v, const Matcher& m, const LoopInfo& loop,
                     Affine& out, std::vector<Affine>& i32_reqs, int depth = 0) {
    if (!v || v->type() != Type::i64() || depth > 8) return false;
    if (m.match(v, out)) return true;
    if (!v->is_instruction()) return false;
    const Instruction* d = v->defining_instruction();
    if (!d) return false;
    if (d->opcode() == Opcode::sext_i64 && d->operand_count() == 1 &&
        d->operand(0) && d->operand(0)->type() == Type::i32()) {
        if (!m.match32(d->operand(0), out)) return false;
        collect_i32_subexprs(d->operand(0), m, loop, i32_reqs);
        return true;
    }
    if ((d->opcode() == Opcode::add || d->opcode() == Opcode::sub) && d->operand_count() == 2) {
        Affine a, b;
        if (!match_exact_i64(d->operand(0), m, loop, a, i32_reqs, depth + 1) ||
            !match_exact_i64(d->operand(1), m, loop, b, i32_reqs, depth + 1)) {
            return false;
        }
        out = a;
        return out.plus(b, d->opcode() == Opcode::add ? 1 : -1);
    }
    if (d->opcode() == Opcode::mul && d->operand_count() == 2) {
        int64_t k = 0;
        for (int i = 0; i < 2; ++i)
            if (const_i64(d->operand(i), k) && std::llabs(k) <= counted_affine::kMaxCoef)
                return match_exact_i64(d->operand(1 - i), m, loop, out, i32_reqs, depth + 1) && out.scale(k);
    }
    return false;
}

const Instruction* unwrap_overflow_cond(const Value* cond, bool& has_neg_zero_guard) {
    has_neg_zero_guard = false;
    if (!cond || !cond->is_instruction()) return nullptr;
    const Instruction* d = cond->defining_instruction();
    if (!d) return nullptr;
    if (d->opcode() == Opcode::and_ && d->operand_count() == 2) {
        int32_t k = 0;
        if (const_i32_val(d->operand(1), k) && k == 1) d = d->operand(0)->is_instruction() ? d->operand(0)->defining_instruction() : nullptr;
        else if (const_i32_val(d->operand(0), k) && k == 1) d = d->operand(1)->is_instruction() ? d->operand(1)->defining_instruction() : nullptr;
    } else if (d->opcode() == Opcode::ne && d->operand_count() == 2) {
        int32_t k = 0;
        if (const_i32_val(d->operand(1), k) && k == 0) d = d->operand(0)->is_instruction() ? d->operand(0)->defining_instruction() : nullptr;
        else if (const_i32_val(d->operand(0), k) && k == 0) d = d->operand(1)->is_instruction() ? d->operand(1)->defining_instruction() : nullptr;
    }
    if (!d || d->operand_count() != 2) return nullptr;
    // Match JS `-0` mul guard combined with `smul_overflow`:
    //   or(smul_overflow(a, b), and(eq(mul(a, b), 0), slt(or(a, b), 0)))
    if (d->opcode() == Opcode::or_) {
        for (int i = 0; i < 2; ++i) {
            const Value* ov = d->operand(i);
            const Value* nz = d->operand(1 - i);
            const Instruction* od = ov && ov->is_instruction() ? ov->defining_instruction() : nullptr;
            const Instruction* nd = nz && nz->is_instruction() ? nz->defining_instruction() : nullptr;
            if (!od || od->opcode() != Opcode::smul_overflow || od->operand_count() != 2 || !nd ||
                nd->opcode() != Opcode::and_ || nd->operand_count() != 2) {
                continue;
            }
            const Value* a = od->operand(0);
            const Value* b = od->operand(1);
            bool saw_or_neg = false;
            for (int j = 0; j < 2; ++j) {
                const Value* opj = nd->operand(j);
                const Instruction* jd = opj && opj->is_instruction() ? opj->defining_instruction() : nullptr;
                int32_t z = 0;
                if (!jd || jd->opcode() != Opcode::slt || jd->operand_count() != 2 || !const_i32_val(jd->operand(1), z) ||
                    z != 0 || !jd->operand(0) || !jd->operand(0)->is_instruction()) {
                    continue;
                }
                const Instruction* ord = jd->operand(0)->defining_instruction();
                if (ord && ord->opcode() == Opcode::or_ && ord->operand_count() == 2 &&
                    ((ord->operand(0) == a && ord->operand(1) == b) ||
                     (ord->operand(0) == b && ord->operand(1) == a))) {
                    saw_or_neg = true;
                }
            }
            if (saw_or_neg && a && a->type() == Type::i32() && b && b->type() == Type::i32()) {
                has_neg_zero_guard = true;
                return od;
            }
        }
    }
    if (d->opcode() == Opcode::sadd_overflow || d->opcode() == Opcode::ssub_overflow ||
        d->opcode() == Opcode::smul_overflow) {
        if (d->operand(0) && d->operand(0)->type() == Type::i32() &&
            d->operand(1) && d->operand(1)->type() == Type::i32()) {
            return d;
        }
    }
    return nullptr;
}

// |v| <= bound, as (v + bound) ule 2 * bound.
Value* within(Builder& b, Value* v, int64_t bound) {
    return b.build_ule(b.build_add(v, b.build_iconst_i64(bound)), b.build_iconst_i64(2 * bound));
}

// An int32 widened, or a constant no larger: a value `within` need not test.
bool is_int32(const Value* v) {
    int64_t k = 0;
    if (const_i64(v, k)) return k >= INT32_MIN && k <= INT32_MAX;
    if (!v || !v->is_instruction()) return false;
    const Instruction* d = v->defining_instruction();
    return (d->opcode() == Opcode::sext_i64 || d->opcode() == Opcode::zext_i64) && d->operand(0) &&
           d->operand(0)->type() == Type::i32();
}

Value* affine_at(Builder& b, const Affine& a, Value* x) {
    Value* sum = b.build_iconst_i64(a.c);
    for (const auto& [t, coef] : a.terms) {
        Value* tv = t->type() == Type::i32() ? b.build_sext_i64(t) : at_preheader(b, t);
        sum = b.build_add(sum, coef == 1 ? tv : b.build_mul(tv, b.build_iconst_i64(coef)));
    }
    if (a.iv_coef != 0) sum = b.build_add(sum, b.build_mul(x, b.build_iconst_i64(a.iv_coef)));
    if (a.iv_scale && a.iv_scale_coef != 0) {
        Value* term = b.build_mul(x, at_preheader_i64(b, a.iv_scale));
        sum = b.build_add(sum, a.iv_scale_coef == 1 ? term : b.build_mul(term, b.build_iconst_i64(a.iv_scale_coef)));
    }
    return sum;
}

Value* exact_at(Builder& b, const Affine& a, Value* iv) {
    Value* sum = nullptr;
    auto plus = [&](Value* v) { sum = sum ? b.build_add(sum, v) : v; };
    for (const auto& [t, coef] : a.terms) {
        if (coef == 0) continue;
        Value* tv = t->type() == Type::i32() ? b.build_sext_i64(t) : at_preheader(b, t);
        plus(coef == 1 ? tv : b.build_mul(tv, b.build_iconst_i64(coef)));
    }
    if (a.iv_coef != 0) plus(a.iv_coef == 1 ? iv : b.build_mul(iv, b.build_iconst_i64(a.iv_coef)));
    if (a.iv_scale && a.iv_scale_coef != 0) {
        Value* term = b.build_mul(iv, at_preheader_i64(b, a.iv_scale));
        plus(a.iv_scale_coef == 1 ? term : b.build_mul(term, b.build_iconst_i64(a.iv_scale_coef)));
    }
    if (a.c != 0 || !sum) plus(b.build_iconst_i64(a.c));
    return sum;
}

bool version_loop(Function& fn, LoopInfo& loop) {
    BasicBlock* header = loop.header();
    if (!header || header->is_cold()) return false;
    // Allow an already-versioned outer loop to version once more after an inner
    // loop's RCV exposes new hoistable checks, but cap nesting at 2 copies.
    const std::string_view hname = header->name();
    const size_t first_rcv = hname.find(kCopySuffix);
    if (first_rcv != std::string_view::npos &&
        (loop.sub_loops().empty() || hname.find(kCopySuffix, first_rcv + 4) != std::string_view::npos)) {
        return false;
    }
    BasicBlock* preheader = loop.preheader();
    if (!preheader) preheader = LoopAnalysis::ensure_preheader(fn, loop);
    if (!preheader) return false;
    Counted cl;
    if (!counted_loop(loop, preheader, cl, /*allow_i32=*/true, /*allow_step=*/true)) return false;

    size_t instructions = 0;
    for (const BasicBlock* bb : loop.blocks()) {
        for (const Instruction* inst : *bb) {
            if (!inst) continue;
            if (++instructions > kMaxLoopInstructions) return false;
            if (inst->opcode() == Opcode::invoke) return false;
        }
    }

    auto in_sub_loop = [&](const BasicBlock* bb) {
        for (const auto& sub : loop.sub_loops()) {
            if (sub && sub->contains(bb)) return true;
        }
        return false;
    };

    const Matcher m(loop, cl.iv);
    std::vector<Check> checks;
    auto match_single = [&](const Value* cond, Instruction* term, Check& c, bool allow_inv = false) -> bool {
        c = Check{};
        c.term = term;
        bool has_neg_zero = false;
        if (const Instruction* ovf = unwrap_overflow_cond(cond, has_neg_zero)) {
            if (ovf->opcode() == Opcode::smul_overflow) {
                int32_t k = 0;
                Value* var_op = nullptr;
                Value* inv_op = nullptr;
                if (const_i32_val(ovf->operand(1), k)) var_op = ovf->operand(0);
                else if (const_i32_val(ovf->operand(0), k)) var_op = ovf->operand(1);
                else if (loop.is_loop_invariant(ovf->operand(1))) { var_op = ovf->operand(0); inv_op = ovf->operand(1); }
                else if (loop.is_loop_invariant(ovf->operand(0))) { var_op = ovf->operand(1); inv_op = ovf->operand(0); }
                else return false;
                Affine fa;
                if (inv_op) {
                    if (!m.match32(var_op, fa) || !fa.is_iv()) return false;
                    c.idx = Affine{};
                    c.idx.iv_scale = inv_op;
                    c.idx.iv_scale_coef = 1;
                } else {
                    if (k == 0 || !m.match32(var_op, fa) || !fa.scale(k)) return false;
                    c.idx = fa;
                }
                if (has_neg_zero) {
                    Affine fb;
                    if (!m.match32(ovf->operand(0), fa) || !m.match32(ovf->operand(1), fb)) return false;
                    c.nonneg_reqs.push_back(fa);
                    c.nonneg_reqs.push_back(fb);
                }
                collect_i32_subexprs(var_op, m, loop, c.i32_reqs);
                c.kind = Check::Kind::FitsInt32;
                c.pass_on_true = false;
                return !c.idx.is_invariant();
            }
            Affine fa, fb;
            if (!m.match32(ovf->operand(0), fa) || !m.match32(ovf->operand(1), fb)) return false;
            c.idx = fa;
            if (!c.idx.plus(fb, ovf->opcode() == Opcode::sadd_overflow ? 1 : -1)) return false;
            collect_i32_subexprs(ovf->operand(0), m, loop, c.i32_reqs);
            collect_i32_subexprs(ovf->operand(1), m, loop, c.i32_reqs);
            c.kind = Check::Kind::FitsInt32;
            c.pass_on_true = false;
            return !c.idx.is_invariant();
        }
        const Instruction* cmp = cond && cond->is_instruction() ? cond->defining_instruction() : nullptr;
        if (!cmp || cmp->operand_count() != 2) return false;
        if (cmp->opcode() == Opcode::ult) {
            Value* len = cmp->operand(1);
            if (len && !loop.is_loop_invariant(len) && len->is_instruction() && len->defining_instruction() &&
                len->defining_instruction()->opcode() == Opcode::zext_i64 &&
                len->defining_instruction()->operand_count() == 1 &&
                loop.is_loop_invariant(len->defining_instruction()->operand(0))) {
                len = len->defining_instruction()->operand(0);
            }
            if (!len || !loop.is_loop_invariant(len)) return false;
            const bool narrow = cmp->operand(0)->type() == Type::i32();
            if (!narrow && cmp->operand(0)->type() != Type::i64()) return false;
            if (narrow) {
                if (!m.match32(cmp->operand(0), c.idx)) return false;
                collect_i32_subexprs(cmp->operand(0), m, loop, c.i32_reqs);
                c.narrow_index = cmp->operand(0);
            } else {
                if (!match_exact_i64(cmp->operand(0), m, loop, c.idx, c.i32_reqs)) return false;
            }
            c.len = len;
        } else if (cmp->opcode() == Opcode::ule && cmp->operand(0) && cmp->operand(0)->type() == Type::i64() &&
                   cmp->operand(1) && cmp->operand(1)->type() == Type::i64()) {
            // FitsInt32 `ule(add(idx, 2^31), 2^32 - 1)` or WithinBound `ule(add(idx, B), 2*B)`
            // emitted by inner range_check_version.
            int64_t bound_c = 0;
            if (!const_i64(cmp->operand(1), bound_c) || bound_c <= 0) return false;
            const Instruction* add_d = cmp->operand(0)->is_instruction() ? cmp->operand(0)->defining_instruction() : nullptr;
            if (!add_d || add_d->opcode() != Opcode::add || add_d->operand_count() != 2) return false;
            int64_t shift_c = 0;
            Value* raw = nullptr;
            if (const_i64(add_d->operand(1), shift_c)) raw = add_d->operand(0);
            else if (const_i64(add_d->operand(0), shift_c)) raw = add_d->operand(1);
            else return false;
            const bool is_fits32 = (shift_c == (int64_t{1} << 31) && bound_c == (int64_t{1} << 32) - 1);
            const bool is_within = ((shift_c == kIvBound || shift_c == kTermBound ||
                                     shift_c == ((int64_t{1} << 47) - 1)) && bound_c == 2 * shift_c);
            if (!is_fits32 && !is_within) return false;
            if (!match_exact_i64(raw, m, loop, c.idx, c.i32_reqs)) return false;
            c.kind = is_fits32 ? Check::Kind::FitsInt32 : Check::Kind::WithinBound;
            c.bound_val = shift_c;
            c.pass_on_true = true;
        } else if (int64_t shift_bound = 0; Value* raw = detail::match_signed_shift_fits_i64(cmp, shift_bound)) {
            if (!match_exact_i64(raw, m, loop, c.idx, c.i32_reqs)) return false;
            c.kind = Check::Kind::WithinBound;
            c.bound_val = shift_bound;
            c.pass_on_true = true;
        } else if (cmp->opcode() == Opcode::sge || cmp->opcode() == Opcode::slt || cmp->opcode() == Opcode::sle) {
            Value* lhs = cmp->operand(0);
            Value* rhs = cmp->operand(1);
            if (!lhs || !rhs || lhs->type() != rhs->type()) return false;
            const bool is32 = lhs->type() == Type::i32();
            if (!is32 && lhs->type() != Type::i64()) return false;
            if (cmp->opcode() == Opcode::sle && is32 && loop.is_loop_invariant(lhs) && rhs->is_instruction()) {
                // sle.i32 inv, sub.i32(len, idx)  =>  idx + inv <= len (with len - idx fitting i32)
                const Instruction* sd = rhs->defining_instruction();
                if (sd && sd->opcode() == Opcode::sub && sd->operand_count() == 2 &&
                    loop.is_loop_invariant(sd->operand(0))) {
                    Affine idx_a;
                    if (m.match32(sd->operand(1), idx_a) && !idx_a.is_invariant()) {
                        Affine inv_a;
                        if (m.match32(lhs, inv_a) && idx_a.plus(inv_a, 1)) {
                            c.idx = idx_a;
                            c.len = sd->operand(0);
                            c.kind = Check::Kind::SleInv;
                            c.pass_on_true = true;
                            collect_i32_subexprs(sd->operand(1), m, loop, c.i32_reqs);
                            return true;
                        }
                    }
                }
            }
            if (!loop.is_loop_invariant(rhs)) {
                if (cmp->opcode() != Opcode::sle && cmp->opcode() != Opcode::slt) return false;
                Affine fa, fb;
                if (is32) {
                    if (!m.match32(lhs, fa) || !m.match32(rhs, fb)) return false;
                    collect_i32_subexprs(lhs, m, loop, c.i32_reqs);
                    collect_i32_subexprs(rhs, m, loop, c.i32_reqs);
                } else {
                    if (!match_exact_i64(lhs, m, loop, fa, c.i32_reqs) ||
                        !match_exact_i64(rhs, m, loop, fb, c.i32_reqs)) {
                        return false;
                    }
                }
                c.idx = fa;
                if (!c.idx.plus(fb, -1)) return false;
                c.kind = (cmp->opcode() == Opcode::sle) ? Check::Kind::SleInv : Check::Kind::SltInv;
                c.len = nullptr; // compare against 0
                c.pass_on_true = true;
                return allow_inv || !c.idx.is_invariant();
            }
            int64_t rk = 0;
            int32_t rk32 = 0;
            const bool rhs_is_zero = is32 ? (const_i32_val(rhs, rk32) && rk32 == 0) : (const_i64(rhs, rk) && rk == 0);
            if (is32) {
                if (!m.match32(lhs, c.idx)) return false;
                collect_i32_subexprs(lhs, m, loop, c.i32_reqs);
            } else {
                if (!match_exact_i64(lhs, m, loop, c.idx, c.i32_reqs)) return false;
            }
            if (rhs_is_zero && (cmp->opcode() == Opcode::sge || cmp->opcode() == Opcode::slt)) {
                c.kind = Check::Kind::SgeZero;
                c.pass_on_true = (cmp->opcode() == Opcode::sge);
            } else if (cmp->opcode() == Opcode::sle) {
                c.kind = Check::Kind::SleInv;
                c.len = rhs;
                c.pass_on_true = true;
            } else if (cmp->opcode() == Opcode::slt) {
                c.kind = Check::Kind::SltInv;
                c.len = rhs;
                c.pass_on_true = true;
            } else {
                return false;
            }
        } else if (cmp->opcode() == Opcode::eq || cmp->opcode() == Opcode::ne) {
            // eq(sext(a32), a64): passing on the edge where they agree.
            Affine wide, low;
            bool found = false;
            for (int i = 0; i < 2 && !found; ++i) {
                Value* s = cmp->operand(i);
                const Instruction* sd = s && s->is_instruction() ? s->defining_instruction() : nullptr;
                if (!sd || sd->opcode() != Opcode::sext_i64 || sd->operand_count() != 1) continue;
                found = m.match32(sd->operand(0), low) && m.match(cmp->operand(1 - i), wide) &&
                        same_function(low, wide);
            }
            if (!found) return false;
            c.idx = wide;
            c.kind = Check::Kind::FitsInt32;
            c.pass_on_true = cmp->opcode() == Opcode::eq;
        } else {
            return false;
        }
        return allow_inv || !c.idx.is_invariant();
    };
    auto match_conjunction = [&](const Value* root_cond, Instruction* term,
                                 std::vector<Check>& out) -> bool {
        std::vector<const Value*> stack{root_cond};
        std::unordered_set<const Value*> seen_nodes;
        bool multi = false;
        size_t steps = 0;
        while (!stack.empty()) {
            const Value* cond = stack.back();
            stack.pop_back();
            if (!seen_nodes.insert(cond).second) continue;
            if (++steps > 512) return false;
            if (multi && cond && loop.is_loop_invariant(cond) && cond->type() == Type::i32()) {
                Check inv;
                inv.term = term;
                inv.kind = Check::Kind::InvariantBool;
                inv.len = const_cast<Value*>(cond);
                inv.pass_on_true = true;
                out.push_back(std::move(inv));
                continue;
            }
            Check single;
            if (match_single(cond, term, single, /*allow_inv=*/multi)) {
                if (!single.pass_on_true && multi) return false;
                out.push_back(std::move(single));
                continue;
            }
            const Instruction* d = cond && cond->is_instruction() ? cond->defining_instruction() : nullptr;
            if (d && d->opcode() == Opcode::and_ && d->operand_count() == 2) {
                multi = true;
                stack.push_back(d->operand(1));
                stack.push_back(d->operand(0));
                continue;
            }
            // Standalone loop-invariant branch gating a cold slow path (e.g. an inner
            // loop's RCV predicate hoisted out of the outer loop).
            if (!multi && cond && loop.is_loop_invariant(cond) && cond->type() == Type::i32()) {
                BasicBlock* fblk = term->false_target().block;
                bool false_is_cold = fblk && fblk->is_cold();
                if (!false_is_cold && fblk && fblk->terminator() && fblk->terminator()->opcode() == Opcode::br) {
                    BasicBlock* next = fblk->terminator()->branch_target().block;
                    false_is_cold = next && next->is_cold();
                }
                if (false_is_cold) {
                    Check inv;
                    inv.term = term;
                    inv.kind = Check::Kind::InvariantBool;
                    inv.len = const_cast<Value*>(cond);
                    inv.pass_on_true = true;
                    out.push_back(std::move(inv));
                    continue;
                }
            }
            return false;
        }
        return !out.empty();
    };
    for (BasicBlock* bb : loop.blocks()) {
        if (bb == header || in_sub_loop(bb)) continue;
        Instruction* term = bb->terminator();
        if (!term || term->opcode() != Opcode::br_if) continue;
        std::vector<Check> matched;
        if (match_conjunction(term->operand(0), term, matched)) {
            for (Check& c : matched) checks.push_back(std::move(c));
        }
    }
    if (checks.empty()) return false;

    // The loop's values used past it (a sum read after the loop): each must
    // be under one exit, whose predecessors are all in the loop, so the exit
    // can take it as a parameter from either copy.
    //
    // A cold exit that ends there (a guard leaving for the generic code),
    // entered only from the loop, is copied with it instead: each
    // copy of the loop then enters its own. Shared, one exit entered from
    // both copies reads its state in one place for both, so the register
    // allocator keeps every value it reads in one place for that value's
    // whole life, through the loop too.
    fn.rebuild_cfg_predecessors();
    const DominatorTree dom(fn);
    std::vector<BasicBlock*> exits;
    std::unordered_set<const BasicBlock*> tails;
    // Collect closed dead-end exit regions (blocks outside `loop` that can only
    // reach `unreachable` — e.g. guard deopt stubs and their critical-edge
    // trampolines — and are entered solely from `loop` or each other).
    {
        std::unordered_set<BasicBlock*> cand;
        std::vector<BasicBlock*> wl;
        for (BasicBlock* bb : loop.blocks()) {
            Instruction* term = bb->terminator();
            if (!term) continue;
            for_each_edge(*term, [&](BranchTarget& bt) {
                if (bt.block && !loop.contains(bt.block) && cand.insert(bt.block).second) wl.push_back(bt.block);
            });
        }
        // Expand candidates up to a small cap per loop.
        while (!wl.empty() && cand.size() <= 256) {
            BasicBlock* cur = wl.back();
            wl.pop_back();
            const Instruction* et = cur->terminator();
            if (!et || et->opcode() == Opcode::ret || et->opcode() == Opcode::invoke) continue;
            for_each_edge(*et, [&](const BranchTarget& bt) {
                if (bt.block && !loop.contains(bt.block) && cand.size() <= 256 && cand.insert(bt.block).second) {
                    wl.push_back(bt.block);
                }
            });
        }
        // Keep only blocks whose every successor stays in `cand` (with no
        // ret/invoke/loop re-entry) and whose every predecessor is in `loop`
        // or `cand`. Iterate to a fixed point.
        bool changed_cand = true;
        while (changed_cand) {
            changed_cand = false;
            for (auto it = cand.begin(); it != cand.end();) {
                BasicBlock* b = *it;
                const Instruction* et = b->terminator();
                bool ok_b = (et != nullptr && et->opcode() != Opcode::ret && et->opcode() != Opcode::invoke);
                if (ok_b) {
                    for_each_edge(*et, [&](const BranchTarget& bt) {
                        if (!bt.block || loop.contains(bt.block) || !cand.count(bt.block)) ok_b = false;
                    });
                }
                if (ok_b) {
                    for (const BasicBlock* p : b->predecessors()) {
                        if (!loop.contains(p) && !cand.count(const_cast<BasicBlock*>(p))) ok_b = false;
                    }
                }
                if (!ok_b) {
                    it = cand.erase(it);
                    changed_cand = true;
                } else {
                    ++it;
                }
            }
        }
        // Reject any cycles inside `cand` (every block must reach `unreachable`).
        std::unordered_set<BasicBlock*> reaches_unreach;
        for (BasicBlock* b : cand) {
            if (b->terminator() && b->terminator()->opcode() == Opcode::unreachable) reaches_unreach.insert(b);
        }
        bool grew = true;
        while (grew) {
            grew = false;
            for (BasicBlock* b : cand) {
                if (reaches_unreach.count(b)) continue;
                bool all_reach = true;
                for_each_edge(*b->terminator(), [&](const BranchTarget& bt) {
                    if (!bt.block || !reaches_unreach.count(bt.block)) all_reach = false;
                });
                if (all_reach) {
                    reaches_unreach.insert(b);
                    grew = true;
                }
            }
        }
        for (BasicBlock* b : reaches_unreach) tails.insert(b);
    }
    for (BasicBlock* bb : loop.blocks()) {
        Instruction* term = bb->terminator();
        if (!term) continue;
        for_each_edge(*term, [&](BranchTarget& bt) {
            if (!bt.block || loop.contains(bt.block) || tails.count(bt.block) ||
                std::find(exits.begin(), exits.end(), bt.block) != exits.end()) {
                return;
            }
            exits.push_back(bt.block);
        });
    }
    auto in_region = [&](const BasicBlock* bb) { return loop.contains(bb) || tails.count(bb) != 0; };
    auto defined_in_loop = [&](const Value* v) {
        if (!v) return false;
        if (v->is_block_param()) return loop.contains(v->defining_block());
        return v->is_instruction() && v->defining_instruction() && loop.contains(v->defining_instruction()->parent());
    };
    std::vector<Escape> escapes;
    for (BasicBlock* bb : fn.blocks()) {
        if (!bb || in_region(bb)) continue;
        for (Instruction* inst : *bb) {
            if (!inst) continue;
            bool ok_use = true;
            for_each_use(*inst, [&](Value* v) {
                if (!ok_use || !defined_in_loop(v)) return;
                BasicBlock* under = nullptr;
                for (BasicBlock* e : exits) {
                    if (dom.dominates(e, bb)) under = e;
                }
                if (!under) {
                    ok_use = false;
                    return;
                }
                for (const Escape& x : escapes) {
                    if (x.exit == under && x.value == v) return;
                }
                escapes.push_back({under, v, nullptr});
            });
            if (!ok_use) return false;
        }
    }
    for (const Escape& x : escapes) {
        for (const BasicBlock* p : x.exit->predecessors()) {
            if (!loop.contains(p)) return false;
        }
    }

    // The condition, before the preheader's branch.
    Instruction* ph_term = preheader->terminator();
    Builder b(*fn.parent());
    b.set_function(&fn);
    b.position_before(ph_term);
    Value* init = at_preheader_i64(b, cl.init);
    Value* lim = at_preheader_i64(b, cl.last);
    Value* lim_hi = cl.inclusive ? lim : b.build_sub(lim, b.build_iconst_i64(1));
    Value* hi = counted_affine::emit_last_iv(b, init, lim_hi, cl.step);
    Value* ok = nullptr;
    auto require = [&](Value* cond) { ok = ok ? b.build_and(ok, cond) : cond; };
    auto bound = [&](Value* v, int64_t by) {
        if (!is_int32(v)) require(within(b, v, by));
    };
    bound(init, kIvBound);
    bound(lim, kIvBound);
    Value* narrow_lim = nullptr;
    if (cl.iv_is_i32) {
        // Ensure iv + step on the last iteration cannot wrap signed int32.
        require(b.build_sle(hi, b.build_iconst_i64(static_cast<int64_t>(INT32_MAX) - cl.step)));
        if (cl.wide_cmp) {
            Value* shifted = b.build_add(lim, b.build_iconst_i64(int64_t{1} << 31));
            require(b.build_ule(shifted, b.build_iconst_i64((int64_t{1} << 32) - 1)));
            narrow_lim = b.build_trunc_i32(lim);
        }
    }
    bool ordered_ends = false;
    if (cl.iv_is_i32 || cl.step > 1) {
        require(b.build_sle(init, lim_hi));
        ordered_ends = true;
    }
    std::unordered_set<const Value*> bounded;
    auto bound_terms = [&](const Affine& a) {
        for (const auto& t : a.terms) {
            if (t.first->type() == Type::i64() && bounded.insert(t.first).second) {
                bound(at_preheader(b, t.first), kTermBound);
            }
        }
        if (a.iv_scale && a.iv_scale_coef != 0) {
            if (std::llabs(a.iv_scale_coef) > 1) require(within(b, at_preheader_i64(b, a.iv_scale), kIvBound / 64));
            else if (bounded.insert(a.iv_scale).second) bound(at_preheader_i64(b, a.iv_scale), kIvBound);
        }
    };
    auto require_fits_i32 = [&](const Affine& a) {
        bound_terms(a);
        for (Value* x : {init, hi}) {
            Value* e = b.build_add(affine_at(b, a, x), b.build_iconst_i64(int64_t{1} << 31));
            require(b.build_ule(e, b.build_iconst_i64((int64_t{1} << 32) - 1)));
        }
    };
    for (const Check& c : checks) {
        if (c.kind == Check::Kind::InvariantBool) {
            require(c.len);
            continue;
        }
        bound_terms(c.idx);
        for (const Affine& req : c.i32_reqs) require_fits_i32(req);
        for (const Affine& nn : c.nonneg_reqs) {
            bound_terms(nn);
            for (Value* x : {init, hi}) {
                require(b.build_sge(affine_at(b, nn, x), b.build_iconst_i64(0)));
            }
        }
        if (c.kind == Check::Kind::FitsInt32) {
            require_fits_i32(c.idx);
            continue;
        }
        if (c.kind == Check::Kind::WithinBound) {
            for (Value* x : {init, hi}) {
                require(within(b, affine_at(b, c.idx, x), c.bound_val));
            }
            continue;
        }
        if (c.kind == Check::Kind::SgeZero) {
            for (Value* x : {init, hi}) {
                require(b.build_sge(affine_at(b, c.idx, x), b.build_iconst_i64(0)));
            }
            continue;
        }
        if (c.kind == Check::Kind::SltInv || c.kind == Check::Kind::SleInv) {
            Value* len = c.len ? at_preheader_i64(b, c.len) : b.build_iconst_i64(0);
            for (Value* x : {init, hi}) {
                Value* e = affine_at(b, c.idx, x);
                require(c.kind == Check::Kind::SleInv ? b.build_sle(e, len) : b.build_slt(e, len));
            }
            continue;
        }
        Value* len = at_preheader(b, c.len);
        if (len->type() == Type::i32()) {
            const Instruction* ld = len->is_instruction() ? len->defining_instruction() : nullptr;
            len = ld && ld->opcode() == Opcode::iconst_i32
                      ? b.build_iconst_i64(static_cast<int64_t>(static_cast<uint32_t>(ld->imm_i32())))
                      : b.build_zext_i64(len);
        }
        if (c.idx.iv_coef > 0 && !c.idx.iv_scale) {
            if (!ordered_ends) require(b.build_sle(init, hi));
            ordered_ends = true;
            int64_t first = 0;
            if (!(c.idx.terms.empty() && const_i64(init, first) && c.idx.iv_coef * first + c.idx.c >= 0)) {
                require(b.build_sge(affine_at(b, c.idx, init), b.build_iconst_i64(0)));
            }
            require(b.build_ult(affine_at(b, c.idx, hi), len));
            continue;
        }
        for (Value* x : {init, hi}) {
            Value* e = affine_at(b, c.idx, x);
            require(b.build_and(b.build_sge(e, b.build_iconst_i64(0)), b.build_ult(e, len)));
        }
    }
    if (!ok) return false;

    // The copy, its checks taken as passed.
    std::vector<BasicBlock*> ordered;
    for (BasicBlock* bb : fn.blocks()) if (bb && in_region(bb)) ordered.push_back(bb);
    ir::BlockMap blocks;
    ir::ValueMap values;
    for (BasicBlock* bb : ordered) {
        BasicBlock* copy = ir::new_block(fn, std::string(bb->name()) + kCopySuffix);
        copy->set_cold(bb->is_cold());
        blocks[bb] = copy;
        for (size_t i = 0; i < bb->param_count(); ++i)
            values[bb->param(i)] = ir::new_block_param(fn, copy, bb->param(i)->type());
    }
    std::vector<std::pair<const Instruction*, Instruction*>> pairs;
    std::unordered_map<const Instruction*, bool> checked;  // its passing edge is the true one
    for (const Check& c : checks) checked[c.term] = c.pass_on_true;
    std::vector<std::pair<Instruction*, bool>> to_fold;
    for (BasicBlock* bb : ordered) {
        for (const Instruction* inst : *bb) {
            if (!inst) continue;
            Instruction* shell = ir::clone_shell(fn, *inst, values);
            blocks[bb]->append_instruction(shell);
            pairs.emplace_back(inst, shell);
            auto it = checked.find(inst);
            if (it != checked.end()) to_fold.emplace_back(shell, it->second);
        }
    }
    for (auto& [orig, copy] : pairs) ir::clone_uses(*orig, *copy, values, blocks);
    for (auto [term, on_true] : to_fold) {
        const BranchTarget kept = on_true ? term->true_target() : term->false_target();
        b.position_before(term);
        b.build_br(kept.block, Span<Value* const>(kept.args.data(), kept.args.size()));
        term->parent()->remove_instruction(term);
    }

    // Each escaping value reaches its exit as a parameter, from the loop or
    // from the copy, and its uses past the exit read that.
    std::vector<std::pair<BasicBlock*, size_t>> exit_params;  // exit, its parameter count before
    for (Escape& x : escapes) {
        auto known = std::find_if(exit_params.begin(), exit_params.end(),
                                  [&](const auto& e) { return e.first == x.exit; });
        if (known == exit_params.end()) exit_params.emplace_back(x.exit, x.exit->param_count());
        x.param = ir::new_block_param(fn, x.exit, x.value->type());
        auto mapped = values.find(x.value);
        Value* copied = mapped != values.end() ? mapped->second : x.value;
        for (BasicBlock* bb : ordered) {
            for (BasicBlock* from : {bb, blocks[bb]}) {
                for_each_edge(*from->terminator(), [&](BranchTarget& bt) {
                    if (bt.block == x.exit) bt.args.push_back(from == bb ? x.value : copied);
                });
            }
        }
    }
    std::unordered_set<const BasicBlock*> copies;
    for (const auto& [orig, copy] : blocks) copies.insert(copy);
    std::vector<std::pair<Value**, Value*>> rewritten;  // slot, what it held
    for (BasicBlock* bb : fn.blocks()) {
        if (!bb || in_region(bb) || copies.count(bb)) continue;
        for (Instruction* inst : *bb) {
            if (!inst) continue;
            for_each_use_slot(*inst, [&](Value*& slot) {
                for (const Escape& x : escapes) {
                    if (slot == x.value && dom.dominates(x.exit, bb)) {
                        rewritten.emplace_back(&slot, slot);
                        slot = x.param;
                        return;
                    }
                }
            });
        }
    }

    const std::vector<Value*> args = ph_term->branch_target().args;
    b.position_before(ph_term);
    Instruction* choose = b.build_br_if(ok, blocks[header], Span<Value* const>(args.data(), args.size()), header,
                                        Span<Value* const>(args.data(), args.size()));
    preheader->remove_instruction(ph_term);
    fn.rebuild_cfg_predecessors();
    if (verify_function(fn)) {
        // The cloned loop is the fast check-free path; the original loop
        // runs only when the preheader range check fails, so mark it cold.
        for (BasicBlock* bb : ordered) bb->set_cold();
        // Prune copied blocks made unreachable by folding checks (dead deopt
        // tails and dead inner slow-path loops).
        std::unordered_set<const BasicBlock*> reach;
        std::vector<BasicBlock*> wl{blocks[header]};
        reach.insert(blocks[header]);
        while (!wl.empty()) {
            BasicBlock* cur = wl.back();
            wl.pop_back();
            if (!cur || !cur->terminator()) continue;
            for_each_edge(*cur->terminator(), [&](const BranchTarget& bt) {
                if (bt.block && copies.count(bt.block) && reach.insert(bt.block).second) {
                    wl.push_back(bt.block);
                }
            });
        }
        bool removed = false;
        for (BasicBlock* bb : ordered) {
            if (!reach.count(blocks[bb])) {
                fn.remove_block(blocks[bb]);
                removed = true;
            }
        }
        if (removed) fn.rebuild_cfg_predecessors();
        if (narrow_lim && cl.hdr_cmp && cl.hdr_cmp->result()) {
            auto cmp_it = values.find(cl.hdr_cmp->result());
            if (cmp_it != values.end() && cmp_it->second->is_instruction()) {
                Instruction* copy_cmp = cmp_it->second->defining_instruction();
                Value* copy_iv = values.at(cl.iv);
                if (copy_cmp && copy_cmp->parent() == blocks[header]) {
                    b.position_before(copy_cmp);
                    Value* nc = nullptr;
                    switch (copy_cmp->opcode()) {
                        case Opcode::slt: nc = b.build_slt(copy_iv, narrow_lim); break;
                        case Opcode::sle: nc = b.build_sle(copy_iv, narrow_lim); break;
                        case Opcode::sgt: nc = b.build_sgt(copy_iv, narrow_lim); break;
                        case Opcode::sge: nc = b.build_sge(copy_iv, narrow_lim); break;
                        default: break;
                    }
                    if (nc) {
                        replace_all_uses(fn, copy_cmp->result(), nc);
                        copy_cmp->parent()->remove_instruction(copy_cmp);
                    }
                }
            }
        }
        // In the copy each index a 32-bit check bounds is its exact value,
        // which lies in [0, len): its zero extension is that value computed
        // at 64 bits, whose invariant part the loop need not recompute and
        // whose constant part addressing absorbs.
        if (!cl.iv_is_i32) {
            Value* copy_iv = values.at(cl.iv);
            for (const Check& c : checks) {
                if (!c.narrow_index) continue;
                auto mapped = values.find(c.narrow_index);
                if (mapped == values.end()) continue;
                std::vector<Instruction*> widen;
                for (BasicBlock* bb : ordered) {
                    for (Instruction* inst : *blocks[bb]) {
                        if (inst && inst->opcode() == Opcode::zext_i64 && inst->operand(0) == mapped->second) {
                            widen.push_back(inst);
                        }
                    }
                }
                for (Instruction* z : widen) {
                    b.position_before(z);
                    replace_all_uses(fn, z->result(), exact_at(b, c.idx, copy_iv));
                    z->parent()->remove_instruction(z);
                }
            }
        }
        return true;
    }

    // A shape this did not foresee: take the copy back out (the condition's
    // instructions are dead).
    for (auto& [slot, held] : rewritten) *slot = held;
    for (const auto& [exit, count] : exit_params) {
        for (BasicBlock* bb : ordered)
            for_each_edge(*bb->terminator(), [&](BranchTarget& bt) { if (bt.block == exit) bt.args.resize(count); });
        exit->params().resize(count);
    }
    b.position_before(choose);
    b.build_br(header, Span<Value* const>(args.data(), args.size()));
    preheader->remove_instruction(choose);
    for (BasicBlock* bb : ordered) fn.remove_block(blocks[bb]);
    fn.rebuild_cfg_predecessors();
    return false;
}

} // namespace

bool version_loops_on_range_checks(Function& fn) {
    if (!fn.parent() || fn.blocks().empty()) return false;
    std::unordered_set<const BasicBlock*> tried;
    bool changed = false;
    for (int round = 0; round < 16; ++round) {
        fn.rebuild_cfg_predecessors();
        DominatorTree dom(fn);
        LoopAnalysis loops(fn, dom);
        bool any = false;
        for (LoopInfo* loop : loops.post_order_loops()) {
            if (!loop || !tried.insert(loop->header()).second) continue;
            if (version_loop(fn, *loop)) { any = changed = true; break; }
        }
        if (!any) break;
    }
    changed |= detail::version_bounded_sum_overflow_loops(fn);
    return changed;
}

} // namespace brass
