#include "range_check_version.hpp"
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
    enum class Kind { Below, FitsInt32, SgeZero, SltInv };
    Instruction* term;  // br_if
    Affine idx;
    Value* len;         // Below/SltInv: bound (i64, or i32 for Below at 32 bits)
    Value* narrow_index = nullptr;  // Below at 32 bits: the i32 index compared
    std::vector<Affine> i32_reqs;   // intermediate i32 subexpressions that must stay in int32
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
    return false;
}

const Instruction* unwrap_overflow_cond(const Value* cond) {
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
    if (a.iv_scale) sum = b.build_add(sum, b.build_mul(x, at_preheader(b, a.iv_scale)));
    return sum;
}

// a(iv) in the loop, without the zero terms affine_at builds for the
// preheader.
Value* exact_at(Builder& b, const Affine& a, Value* iv) {
    Value* sum = nullptr;
    auto plus = [&](Value* v) { sum = sum ? b.build_add(sum, v) : v; };
    for (const auto& [t, coef] : a.terms) {
        if (coef == 0) continue;
        Value* tv = t->type() == Type::i32() ? b.build_sext_i64(t) : at_preheader(b, t);
        plus(coef == 1 ? tv : b.build_mul(tv, b.build_iconst_i64(coef)));
    }
    if (a.iv_coef != 0) plus(a.iv_coef == 1 ? iv : b.build_mul(iv, b.build_iconst_i64(a.iv_coef)));
    if (a.iv_scale) plus(b.build_mul(iv, at_preheader(b, a.iv_scale)));
    if (a.c != 0 || !sum) plus(b.build_iconst_i64(a.c));
    return sum;
}

bool version_loop(Function& fn, LoopInfo& loop) {
    BasicBlock* header = loop.header();
    if (!header || header->is_cold() || header->name().find(kCopySuffix) != std::string_view::npos) return false;
    if (!loop.sub_loops().empty()) return false;
    BasicBlock* preheader = loop.preheader();
    if (!preheader) preheader = LoopAnalysis::ensure_preheader(fn, loop);
    if (!preheader) return false;
    Counted cl;
    if (!counted_loop(loop, preheader, cl, /*allow_i32=*/true)) return false;

    size_t instructions = 0;
    for (const BasicBlock* bb : loop.blocks()) {
        for (const Instruction* inst : *bb) {
            if (!inst) continue;
            if (++instructions > kMaxLoopInstructions) return false;
            if (inst->opcode() == Opcode::invoke) return false;
        }
    }

    const Matcher m(loop, cl.iv);
    std::vector<Check> checks;
    auto match_single = [&](const Value* cond, Instruction* term, Check& c) -> bool {
        c = Check{};
        c.term = term;
        if (const Instruction* ovf = unwrap_overflow_cond(cond)) {
            if (ovf->opcode() == Opcode::smul_overflow) {
                int32_t k = 0;
                Value* var_op = nullptr;
                if (const_i32_val(ovf->operand(1), k)) var_op = ovf->operand(0);
                else if (const_i32_val(ovf->operand(0), k)) var_op = ovf->operand(1);
                else return false;
                if (k == 0) return false;
                Affine fa;
                if (!m.match32(var_op, fa) || !fa.scale(k)) return false;
                c.idx = fa;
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
            if (!len || !loop.is_loop_invariant(len)) return false;
            const bool narrow = len->type() == Type::i32();
            if (!narrow && len->type() != Type::i64()) return false;
            if (!(narrow ? m.match32(cmp->operand(0), c.idx) : m.match(cmp->operand(0), c.idx))) return false;
            c.len = len;
            if (narrow) c.narrow_index = cmp->operand(0);
        } else if (cmp->opcode() == Opcode::sge || cmp->opcode() == Opcode::slt) {
            Value* rhs = cmp->operand(1);
            if (!rhs || rhs->type() != Type::i64() || !loop.is_loop_invariant(rhs)) return false;
            int64_t rk = 0;
            const bool rhs_is_zero = const_i64(rhs, rk) && rk == 0;
            if (!match_exact_i64(cmp->operand(0), m, loop, c.idx, c.i32_reqs)) return false;
            if (rhs_is_zero) {
                c.kind = Check::Kind::SgeZero;
                c.pass_on_true = (cmp->opcode() == Opcode::sge);
            } else {
                c.kind = Check::Kind::SltInv;
                c.len = rhs;
                c.pass_on_true = (cmp->opcode() == Opcode::slt);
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
        return !c.idx.is_invariant();
    };
    auto match_conjunction = [&](auto& self, const Value* cond, Instruction* term,
                                 std::vector<Check>& out, int depth) -> bool {
        if (depth > 4) return false;
        Check single;
        if (match_single(cond, term, single)) {
            if (!single.pass_on_true && depth > 0) return false;
            out.push_back(std::move(single));
            return true;
        }
        const Instruction* d = cond && cond->is_instruction() ? cond->defining_instruction() : nullptr;
        if (!d || d->opcode() != Opcode::and_ || d->operand_count() != 2) return false;
        std::vector<Check> lhs, rhs;
        if (!self(self, d->operand(0), term, lhs, depth + 1) ||
            !self(self, d->operand(1), term, rhs, depth + 1)) {
            return false;
        }
        for (Check& c : lhs) out.push_back(std::move(c));
        for (Check& c : rhs) out.push_back(std::move(c));
        return true;
    };
    for (BasicBlock* bb : loop.blocks()) {
        if (bb == header) continue;
        Instruction* term = bb->terminator();
        if (!term || term->opcode() != Opcode::br_if) continue;
        std::vector<Check> matched;
        if (match_conjunction(match_conjunction, term->operand(0), term, matched, 0)) {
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
    for (BasicBlock* bb : loop.blocks()) {
        Instruction* term = bb->terminator();
        if (!term) continue;
        for_each_edge(*term, [&](BranchTarget& bt) {
            if (!bt.block || loop.contains(bt.block) || tails.count(bt.block) ||
                std::find(exits.begin(), exits.end(), bt.block) != exits.end()) {
                return;
            }
            const Instruction* et = bt.block->terminator();
            bool ends = bt.block->is_cold() && et && et->opcode() != Opcode::invoke && bt.block->param_count() == 0;
            if (ends) for_each_edge(*et, [&](const BranchTarget&) { ends = false; });
            for (const BasicBlock* p : bt.block->predecessors()) {
                if (!loop.contains(p)) ends = false;
            }
            if (ends) tails.insert(bt.block);
            else exits.push_back(bt.block);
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
    Value* hi = cl.inclusive ? lim : b.build_sub(lim, b.build_iconst_i64(1));
    Value* ok = nullptr;
    auto require = [&](Value* cond) { ok = ok ? b.build_and(ok, cond) : cond; };
    auto bound = [&](Value* v, int64_t by) {
        if (!is_int32(v)) require(within(b, v, by));
    };
    bound(init, kIvBound);
    bound(lim, kIvBound);
    Value* narrow_lim = nullptr;
    if (cl.iv_is_i32) {
        // Ensure iv + 1 on the last iteration cannot wrap signed int32, and if the
        // header compared sext_i64(iv) against an i64 lim, ensure lim fits in int32
        // so the fast copy can narrow the header compare to i32.
        require(b.build_slt(hi, b.build_iconst_i64(INT32_MAX)));
        if (cl.wide_cmp) {
            Value* shifted = b.build_add(lim, b.build_iconst_i64(int64_t{1} << 31));
            require(b.build_ule(shifted, b.build_iconst_i64((int64_t{1} << 32) - 1)));
            narrow_lim = b.build_trunc_i32(lim);
        }
    }
    // An index that only grows with iv is lowest at the first iteration and
    // highest at the last, so with a first iteration not after the last one
    // each end needs one side tested; any other index is tested whole at
    // both. `ult` tests both sides at once, which is what a length's check
    // is: a length is not negative.
    bool ordered_ends = false;
    if (cl.iv_is_i32) {
        require(b.build_sle(init, hi));
        ordered_ends = true;
    }
    std::unordered_set<const Value*> bounded;
    auto bound_terms = [&](const Affine& a) {
        for (const auto& t : a.terms) {
            if (t.first->type() == Type::i64() && bounded.insert(t.first).second) {
                bound(at_preheader(b, t.first), kTermBound);
            }
        }
        if (a.iv_scale && bounded.insert(a.iv_scale).second) bound(at_preheader(b, a.iv_scale), kIvBound);
    };
    auto require_fits_i32 = [&](const Affine& a) {
        bound_terms(a);
        for (Value* x : {init, hi}) {
            Value* e = b.build_add(affine_at(b, a, x), b.build_iconst_i64(int64_t{1} << 31));
            require(b.build_ule(e, b.build_iconst_i64((int64_t{1} << 32) - 1)));
        }
    };
    for (const Check& c : checks) {
        bound_terms(c.idx);
        for (const Affine& req : c.i32_reqs) require_fits_i32(req);
        if (c.kind == Check::Kind::FitsInt32) {
            require_fits_i32(c.idx);
            continue;
        }
        if (c.kind == Check::Kind::SgeZero) {
            for (Value* x : {init, hi}) {
                require(b.build_sge(affine_at(b, c.idx, x), b.build_iconst_i64(0)));
            }
            continue;
        }
        if (c.kind == Check::Kind::SltInv) {
            Value* len = at_preheader(b, c.len);
            for (Value* x : {init, hi}) {
                require(b.build_slt(affine_at(b, c.idx, x), len));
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
    for (BasicBlock* bb : fn.blocks()) {
        if (bb && in_region(bb)) ordered.push_back(bb);
    }
    ir::BlockMap blocks;
    ir::ValueMap values;
    for (BasicBlock* bb : ordered) {
        BasicBlock* copy = ir::new_block(fn, std::string(bb->name()) + kCopySuffix);
        copy->set_cold(bb->is_cold());
        blocks[bb] = copy;
        for (size_t i = 0; i < bb->param_count(); ++i) {
            values[bb->param(i)] = ir::new_block_param(fn, copy, bb->param(i)->type());
        }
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
        // The copies of exits only a folded check led to.
        bool removed = false;
        for (BasicBlock* bb : ordered) {
            if (tails.count(bb) && blocks[bb]->predecessors().empty()) {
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
        for (BasicBlock* bb : ordered) {
            for_each_edge(*bb->terminator(), [&](BranchTarget& bt) {
                if (bt.block == exit) bt.args.resize(count);
            });
        }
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
            if (version_loop(fn, *loop)) {
                any = changed = true;
                break;
            }
        }
        if (!any) break;
    }
    return changed;
}

} // namespace brass
