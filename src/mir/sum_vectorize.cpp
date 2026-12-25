// Integer sums in narrow lanes (include/brass/mir/sum_vectorize.hpp).
#include <brass/mir/sum_vectorize.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/mir/range_analysis.hpp>
#include <brass/mir/uses.hpp>
#include "counted_loop.hpp"
#include "ir_clone.hpp"

#include <algorithm>
#include <bit>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brass {

namespace {

constexpr std::string_view kTag = "_vsum";
constexpr int64_t kMinNarrowRounds = 256;  // vectors between two emptyings, at least

// One thing a sum takes each time round.
struct Term {
    const Value* value = nullptr;
    const BasicBlock* block = nullptr;     // runs where this block does,
    std::vector<std::pair<const Value*, bool>> also;  // and where each of these holds (or, false, does not)
    bool negate = false;
};

struct Sum {
    size_t param = 0;
    bool wide = false;    // an i64 sum
    std::vector<Term> terms;
    // What `build` chose for it.
    bool narrow = false;  // a wide sum run in 32-bit lanes, emptied in blocks
    bool narrow_signed = false;
    int64_t biased = 0;   // signed terms added less signed terms taken away, per element
};

bool is_bool(const Value* v, int depth = 0) {
    if (!v || !v->is_instruction() || depth > 8) return false;
    const Instruction& d = *v->defining_instruction();
    if (is_comparison(d.opcode())) return true;
    return (d.opcode() == Opcode::and_ || d.opcode() == Opcode::or_ || d.opcode() == Opcode::xor_) &&
           is_bool(d.operand(0), depth + 1) && is_bool(d.operand(1), depth + 1);
}

std::optional<int64_t> int_constant(const Value* v) {
    if (!v || !v->is_instruction()) return std::nullopt;
    const Instruction& d = *v->defining_instruction();
    if (d.opcode() == Opcode::iconst_i32) return d.imm_i32();
    if (d.opcode() == Opcode::iconst_i64) return d.imm_i64();
    return std::nullopt;
}

class SumVectorizer {
public:
    SumVectorizer(Function& fn, LoopInfo& loop, const RangeAnalysis& ranges, const DominatorTree& dom,
                  const SumVectorizeOptions& options)
        : fn_(fn), loop_(loop), ranges_(ranges), dom_(dom), options_(options), W_(options.lanes),
          i32v_(W_ == 8 ? Type::i32x8() : Type::i32x4()), i64v_(W_ == 8 ? Type::i64x4() : Type::i64x2()),
          pre_(*fn.parent()), b_(*fn.parent()) {
        pre_.set_function(&fn);
        b_.set_function(&fn);
    }

    bool match();
    bool build(BasicBlock* preheader);

private:
    // Which 32 bits hold a 64-bit term: as they are, zero-extended, or
    // sign-extended.
    enum class Fit { No, Unsigned, Signed };

    bool order_blocks();
    bool follow_sum(Sum& s);
    Fit fit_of(const Term& t) const;
    int64_t most(const Term& t, bool as_signed) const;
    void choose_lanes();

    // The vector body's values, built on demand; null when one has no form.
    Value* lanes(const Value* v);
    Value* lanes_of_def(const Instruction& d);
    Value* load(const Instruction& d);
    Value* mask(const Value* v);
    Value* compare(const Instruction& d);
    Value* block_mask(const BasicBlock* bb, bool& ok);
    Value* edge_mask(const BasicBlock* from, bool taken, bool& ok);
    Value* merge(const Value* param, const std::function<Value*(const Value*)>& form);
    Value* term_lanes(const Term& t);
    Value* splat(int32_t c);
    Value* both(Value* a, Value* c) { return !a ? c : !c ? a : b_.build_vand(a, c); }
    Value* flipped(Value* m) { return b_.build_vxor(m, splat(-1)); }

    Value* iv_const(int64_t c) {
        return loop_iv_->type() == Type::i32() ? pre_.build_iconst_i32(static_cast<int32_t>(c)) : pre_.build_iconst_i64(c);
    }

    Function& fn_;
    LoopInfo& loop_;
    const RangeAnalysis& ranges_;
    const DominatorTree& dom_;
    const SumVectorizeOptions& options_;
    const uint32_t W_;
    const Type i32v_, i64v_;
    CountedLoop cl_;
    const Value* loop_iv_ = nullptr;
    std::vector<const BasicBlock*> order_;  // the body's blocks, each after what branches to it
    std::vector<Sum> sums_;
    std::unordered_set<const Value*> running_;  // every value of a sum on its way round

    Builder pre_;  // before the vector loops
    Builder b_;    // the vector body
    Value* vec_iv_ = nullptr;
    bool from_zero_ = false;  // the counter must start at 0 or above
    std::unordered_map<const Value*, Value*> lanes_;
    std::unordered_map<const Value*, Value*> masks_;
    std::unordered_map<int32_t, Value*> splats_;
    std::unordered_map<const BasicBlock*, Value*> block_masks_;
};

template <typename F>
void each_target(const Instruction& term, F&& f) {
    if (term.opcode() == Opcode::br) f(term.branch_target(), true);
    else if (term.opcode() == Opcode::br_if) { f(term.true_target(), true); f(term.false_target(), false); }
}

bool SumVectorizer::order_blocks() {
    // Kahn's order over the body, the header left out.
    std::unordered_map<const BasicBlock*, int> waiting;
    size_t blocks = 0;
    for (const BasicBlock* bb : loop_.blocks()) {
        if (bb == cl_.header) continue;
        ++blocks;
        waiting.emplace(bb, 0);
    }
    for (const BasicBlock* bb : loop_.blocks()) {
        if (bb == cl_.header) continue;
        each_target(*bb->terminator(), [&](const BranchTarget& t, bool) {
            if (t.block != cl_.header) ++waiting[t.block];
        });
    }
    std::vector<const BasicBlock*> ready = {cl_.body};
    if (waiting[cl_.body] != 0) return false;
    while (!ready.empty()) {
        const BasicBlock* bb = ready.back();
        ready.pop_back();
        order_.push_back(bb);
        each_target(*bb->terminator(), [&](const BranchTarget& t, bool) {
            if (t.block != cl_.header && --waiting[t.block] == 0) ready.push_back(t.block);
        });
    }
    return order_.size() == blocks;
}

// Follows a sum round the body: every block has one value of it on entry and
// one on leaving, and each addition to it is a term of the block it is in.
bool SumVectorizer::follow_sum(Sum& s) {
    const Value* root = cl_.header->param(s.param);
    std::unordered_map<const BasicBlock*, const Value*> leaving;
    std::unordered_map<const Value*, std::pair<const Value*, size_t>> added;  // an addition -> what it added to, its term
    running_.insert(root);
    for (const BasicBlock* bb : order_) {
        const Value* cur = nullptr;
        if (bb == cl_.body) {
            cur = root;
        } else {
            for (const Value* p : bb->params()) {
                bool flows = p->type() == root->type();
                for (const BasicBlock* pred : order_) {
                    each_target(*pred->terminator(), [&](const BranchTarget& t, bool) {
                        if (t.block == bb && t.args[p->param_index()] != leaving[pred]) flows = false;
                    });
                }
                if (flows) { cur = p; break; }
            }
            if (!cur) {
                bool one = true;
                for (const BasicBlock* pred : order_) {
                    each_target(*pred->terminator(), [&](const BranchTarget& t, bool) {
                        if (t.block != bb) return;
                        if (!cur) cur = leaving[pred];
                        else if (cur != leaving[pred]) one = false;
                    });
                }
                if (!cur || !one) return false;
            }
        }
        running_.insert(cur);
        for (const Instruction* inst : *bb) {
            const Opcode op = inst->opcode();
            if ((op == Opcode::add || op == Opcode::sub) && inst->type() == root->type() &&
                (inst->operand(0) == cur || (op == Opcode::add && inst->operand(1) == cur))) {
                Term t;
                t.value = inst->operand(0) == cur ? inst->operand(1) : inst->operand(0);
                t.block = bb;
                t.negate = op == Opcode::sub;
                if (running_.count(t.value)) return false;
                added.emplace(inst->result(), std::make_pair(cur, s.terms.size()));
                s.terms.push_back(std::move(t));
                cur = inst->result();
                running_.insert(cur);
            } else if (op == Opcode::select && inst->type() == root->type()) {
                // The sum with the last term or without it.
                auto it = added.find(cur);
                if (it == added.end()) continue;
                const bool with = inst->operand(1) == cur && inst->operand(2) == it->second.first;
                const bool without = inst->operand(2) == cur && inst->operand(1) == it->second.first;
                if (!with && !without) continue;
                s.terms[it->second.second].also.emplace_back(inst->operand(0), with);
                cur = inst->result();
                running_.insert(cur);
            }
        }
        leaving[bb] = cur;
    }
    return cl_.back->args[s.param] == leaving[cl_.latch] && !s.terms.empty();
}

bool SumVectorizer::match() {
    if (!match_counted_loop(loop_, cl_) || cl_.header->name().find(kTag) != std::string_view::npos) return false;
    loop_iv_ = cl_.header->param(cl_.iv);
    size_t count = 0;
    bool loads = false;
    for (const BasicBlock* bb : loop_.blocks()) {
        for (const Instruction* inst : *bb) {
            ++count;
            const Opcode op = inst->opcode();
            loads |= op == Opcode::load_indexed;
            if (op == Opcode::load_indexed || op == Opcode::select || is_terminator(op) || is_constant(op) || is_comparison(op) ||
                op == Opcode::sext_i64 || op == Opcode::zext_i64 || op == Opcode::trunc_i32 || op == Opcode::sitofp_f64_i64 ||
                op == Opcode::sitofp_f64_i32 || op == Opcode::add || op == Opcode::sub || op == Opcode::mul ||
                op == Opcode::neg || op == Opcode::and_ || op == Opcode::or_ || op == Opcode::xor_ || op == Opcode::not_ ||
                op == Opcode::shl || op == Opcode::lshr || op == Opcode::ashr) {
                continue;
            }
            return false;
        }
    }
    if (!loads || count > options_.max_loop_instructions || cl_.body == cl_.header || !order_blocks()) return false;
    for (size_t i = 0; i < cl_.header->param_count(); ++i) {
        const Value* p = cl_.header->param(i);
        if (i == cl_.iv || cl_.back->args[i] == p) continue;
        if (p->type() != Type::i32() && p->type() != Type::i64()) return false;
        Sum s;
        s.param = i;
        s.wide = p->type() == Type::i64();
        if (!follow_sum(s)) return false;
        sums_.push_back(std::move(s));
    }
    if (sums_.empty()) return false;
    // A sum on its way round is read by nothing but its additions and the
    // choices followed above.
    for (const BasicBlock* bb : loop_.blocks()) {
        for (const Instruction* inst : *bb) {
            const bool step = inst->result() && running_.count(inst->result());
            for (const Value* op : inst->operands()) {
                if (op && running_.count(op) && !step) return false;
            }
            bool ok = true;
            if (inst->is_terminator()) {
                each_target(*inst, [&](const BranchTarget& t, bool) {
                    if (!loop_.contains(t.block)) return;
                    for (size_t i = 0; i < t.args.size(); ++i) {
                        if (running_.count(t.args[i]) != running_.count(t.block->param(i))) ok = false;
                    }
                });
            }
            if (!ok) return false;
        }
    }
    choose_lanes();
    return true;
}

SumVectorizer::Fit SumVectorizer::fit_of(const Term& t) const {
    const ValueRange r = ranges_.get_range_at(t.value, t.block);
    if (r.is_empty()) return Fit::No;
    if (r.min_val >= 0 && r.max_val <= static_cast<int64_t>(UINT32_MAX)) return Fit::Unsigned;
    if (r.min_val >= INT32_MIN && r.max_val <= INT32_MAX) return Fit::Signed;
    return Fit::No;
}

int64_t SumVectorizer::most(const Term& t, bool as_signed) const {
    const ValueRange r = ranges_.get_range_at(t.value, t.block);
    return as_signed ? std::max(-r.min_val, r.max_val) : r.max_val;
}

void SumVectorizer::choose_lanes() {
    for (Sum& s : sums_) {
        if (!s.wide) continue;
        bool any_no = false;
        for (const Term& t : s.terms) {
            const Fit f = fit_of(t);
            any_no |= f == Fit::No;
            s.narrow_signed |= f == Fit::Signed || t.negate;
        }
        if (any_no) continue;  // build() refuses it
        int64_t each = 0;
        for (const Term& t : s.terms) each += most(t, s.narrow_signed);
        const int64_t room = s.narrow_signed ? INT32_MAX : static_cast<int64_t>(UINT32_MAX);
        s.narrow = each <= room / kMinNarrowRounds;
    }
}

Value* SumVectorizer::splat(int32_t c) {
    Value*& s = splats_[c];
    if (!s) s = c == 0 ? pre_.build_vzero(i32v_) : pre_.build_vbroadcast(i32v_, pre_.build_iconst_i32(c));
    return s;
}

// The condition under which control goes from `from` along its `taken` edge.
Value* SumVectorizer::edge_mask(const BasicBlock* from, bool taken, bool& ok) {
    Value* m = block_mask(from, ok);
    const Instruction* term = from->terminator();
    if (!ok || term->opcode() == Opcode::br) return m;
    if (term->true_target().block == term->false_target().block) { ok = false; return nullptr; }
    Value* c = mask(term->operand(0));
    if (!c) { ok = false; return nullptr; }
    return both(m, taken ? c : flipped(c));
}

// Null for a block every iteration runs.
Value* SumVectorizer::block_mask(const BasicBlock* bb, bool& ok) {
    if (dom_.dominates(bb, cl_.latch)) return nullptr;
    if (auto it = block_masks_.find(bb); it != block_masks_.end()) return it->second;
    Value* m = nullptr;
    for (const BasicBlock* pred : order_) {
        each_target(*pred->terminator(), [&](const BranchTarget& t, bool taken) {
            if (!ok || t.block != bb) return;
            Value* e = edge_mask(pred, taken, ok);
            if (!e) { ok = false; return; }  // always taken, yet the block is not always run
            m = m ? b_.build_vor(m, e) : e;
        });
    }
    if (!m) ok = false;
    if (ok) block_masks_[bb] = m;
    return m;
}

Value* SumVectorizer::merge(const Value* param, const std::function<Value*(const Value*)>& form) {
    const BasicBlock* bb = param->defining_block();
    Value* v = nullptr;
    bool ok = true;
    bool zero = false;
    for (const BasicBlock* pred : order_) {
        each_target(*pred->terminator(), [&](const BranchTarget& t, bool taken) {
            if (!ok || t.block != bb) return;
            const Value* arg = t.args[param->param_index()];
            Value* in = form(arg);
            if (!in) { ok = false; return; }
            const bool in_zero = in == splats_[0];
            if (!v) { v = in; zero = in_zero; return; }
            Value* e = edge_mask(pred, taken, ok);
            if (!ok) return;
            // Edges into one block exclude each other, so the first value may
            // stand where no later edge is taken.
            v = !e ? in : zero ? b_.build_vand(e, in) : b_.build_vselect(e, in, v);
            zero = false;
        });
    }
    return ok ? v : nullptr;
}

Value* SumVectorizer::compare(const Instruction& d) {
    const Value* x = d.operand(0);
    const Value* y = d.operand(1);
    if (is_bool(x) && int_constant(y) == 0 && (d.opcode() == Opcode::eq || d.opcode() == Opcode::ne)) {
        Value* m = mask(x);
        return !m ? nullptr : d.opcode() == Opcode::ne ? m : flipped(m);
    }
    bool as_unsigned = false;
    Opcode op;
    switch (d.opcode()) {
        case Opcode::eq: op = Opcode::vcmp_eq; break;
        case Opcode::ne: op = Opcode::vcmp_ne; break;
        case Opcode::slt: op = Opcode::vcmp_lt; break;
        case Opcode::sle: op = Opcode::vcmp_le; break;
        case Opcode::sgt: op = Opcode::vcmp_gt; break;
        case Opcode::sge: op = Opcode::vcmp_ge; break;
        case Opcode::ult: op = Opcode::vcmp_lt; as_unsigned = true; break;
        case Opcode::ule: op = Opcode::vcmp_le; as_unsigned = true; break;
        case Opcode::ugt: op = Opcode::vcmp_gt; as_unsigned = true; break;
        case Opcode::uge: op = Opcode::vcmp_ge; as_unsigned = true; break;
        default: return nullptr;
    }
    if (x->type() != Type::i32()) return nullptr;
    Value* a = lanes(x);
    Value* c = lanes(y);
    if (!a || !c) return nullptr;
    if (as_unsigned) {
        a = b_.build_vxor(a, splat(INT32_MIN));
        c = b_.build_vxor(c, splat(INT32_MIN));
    }
    return b_.build_vcmp(op, a, c);
}

// A condition as lanes of all ones or zero.
Value* SumVectorizer::mask(const Value* v) {
    if (auto it = masks_.find(v); it != masks_.end()) return it->second;
    Value* m = nullptr;
    if (is_bool(v) && !loop_.is_loop_invariant(v)) {
        const Instruction& d = *v->defining_instruction();
        if (is_comparison(d.opcode())) {
            m = compare(d);
        } else {
            Value* a = mask(d.operand(0));
            Value* c = a ? mask(d.operand(1)) : nullptr;
            if (c) m = d.opcode() == Opcode::and_ ? b_.build_vand(a, c)
                     : d.opcode() == Opcode::or_ ? b_.build_vor(a, c) : b_.build_vxor(a, c);
        }
    } else if (v->type() == Type::i32()) {
        if (Value* x = lanes(v)) m = b_.build_vcmp(Opcode::vcmp_ne, x, splat(0));
    }
    masks_[v] = m;
    return m;
}

Value* SumVectorizer::load(const Instruction& d) {
    if (!dom_.dominates(d.parent(), cl_.latch)) return nullptr;
    if (d.memory_type() != Type::i32() || d.scale() != 4 || !loop_.is_loop_invariant(d.operand(0))) return nullptr;
    const Value* ix = d.operand(1);
    bool signed_iv = false;
    if (ix != loop_iv_) {
        if (!ix->is_instruction()) return nullptr;
        const Instruction& e = *ix->defining_instruction();
        if ((e.opcode() != Opcode::zext_i64 && e.opcode() != Opcode::sext_i64) || e.operand(0) != loop_iv_) return nullptr;
        signed_iv = e.opcode() == Opcode::sext_i64;
    }
    if (loop_iv_->type() == Type::i32()) {
        // Elements i .. i+W-1 are next to each other only while the index
        // does not pass the end of what its extension reads: a zero-extended
        // counter compared signed must not start below 0 (the guard asks).
        if (ix == loop_iv_) return nullptr;
        const bool signed_loop = cl_.cmp->opcode() == Opcode::slt;
        if (signed_iv && !signed_loop) return nullptr;
        from_zero_ |= signed_iv != signed_loop;
    }
    Value* wide = loop_iv_->type() == Type::i64() ? vec_iv_
                : signed_iv ? b_.build_sext_i64(vec_iv_) : b_.build_zext_i64(vec_iv_);
    Value* at = b_.build_add(d.operand(0), b_.build_shl(wide, b_.build_iconst_i64(2)));
    return b_.build_vload(i32v_, at, d.offset());
}

Value* SumVectorizer::lanes_of_def(const Instruction& d) {
    auto two = [&](auto&& make) -> Value* {
        Value* a = lanes(d.operand(0));
        Value* c = a ? lanes(d.operand(1)) : nullptr;
        return c ? make(a, c) : nullptr;
    };
    const bool half = d.type() == Type::i64();  // the low 32 bits of it are wanted
    switch (d.opcode()) {
        case Opcode::load_indexed: return half ? nullptr : load(d);
        case Opcode::zext_i64:
        case Opcode::sext_i64:
        case Opcode::trunc_i32: return lanes(d.operand(0));
        case Opcode::add: return two([&](Value* a, Value* c) { return b_.build_vadd(a, c); });
        case Opcode::sub: return two([&](Value* a, Value* c) { return b_.build_vsub(a, c); });
        case Opcode::mul: return two([&](Value* a, Value* c) { return b_.build_vmul(a, c); });
        case Opcode::and_: return two([&](Value* a, Value* c) { return b_.build_vand(a, c); });
        case Opcode::or_: return two([&](Value* a, Value* c) { return b_.build_vor(a, c); });
        case Opcode::xor_: return two([&](Value* a, Value* c) { return b_.build_vxor(a, c); });
        case Opcode::neg: {
            Value* a = lanes(d.operand(0));
            return a ? b_.build_vsub(splat(0), a) : nullptr;
        }
        case Opcode::not_: {
            Value* a = lanes(d.operand(0));
            return a ? flipped(a) : nullptr;
        }
        case Opcode::shl:
        case Opcode::lshr:
        case Opcode::ashr: {
            const auto by = int_constant(d.operand(1));
            if (!by || *by < 0 || *by > 31 || (half && d.opcode() != Opcode::shl)) return nullptr;
            Value* a = lanes(d.operand(0));
            if (!a) return nullptr;
            Value* s = splat(static_cast<int32_t>(*by));
            return d.opcode() == Opcode::shl ? b_.build_vshl(a, s)
                 : d.opcode() == Opcode::lshr ? b_.build_vlshr(a, s) : b_.build_vashr(a, s);
        }
        case Opcode::select: {
            Value* m = mask(d.operand(0));
            Value* a = m ? lanes(d.operand(1)) : nullptr;
            Value* c = a ? lanes(d.operand(2)) : nullptr;
            if (!c) return nullptr;
            return c == splats_[0] ? b_.build_vand(m, a) : b_.build_vselect(m, a, c);
        }
        default: return nullptr;
    }
}

// An i32 value's lanes, or the low 32 bits of an i64's.
Value* SumVectorizer::lanes(const Value* v) {
    if (auto it = lanes_.find(v); it != lanes_.end()) return it->second;
    Value* r = nullptr;
    if (v->type() == Type::i32() || v->type() == Type::i64()) {
        if (const auto c = int_constant(v)) {
            r = splat(static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint64_t>(*c))));
        } else if (loop_.is_loop_invariant(v)) {
            Value* x = const_cast<Value*>(v);
            r = pre_.build_vbroadcast(i32v_, v->type() == Type::i64() ? pre_.build_trunc_i32(x) : x);
        } else if (is_bool(v)) {
            Value* m = mask(v);
            r = m ? b_.build_vand(m, splat(1)) : nullptr;
        } else if (v->is_block_param()) {
            if (v->defining_block() != cl_.header) r = merge(v, [&](const Value* a) { return lanes(a); });
        } else {
            r = lanes_of_def(*v->defining_instruction());
        }
    }
    lanes_[v] = r;
    return r;
}

// A term's lanes, 0 where this iteration does not add it.
Value* SumVectorizer::term_lanes(const Term& t) {
    bool ok = true;
    Value* m = block_mask(t.block, ok);
    for (const auto& [cond, holds] : t.also) {
        Value* c = ok ? mask(cond) : nullptr;
        if (!c) return nullptr;
        m = both(m, holds ? c : flipped(c));
    }
    Value* v = ok ? lanes(t.value) : nullptr;
    return v && m ? b_.build_vand(m, v) : v;
}

bool SumVectorizer::build(BasicBlock* preheader) {
    const std::string base(cl_.header->name());
    const size_t old_count = fn_.blocks().size();
    const Type ivt = loop_iv_->type();
    const bool is_signed = cl_.cmp->opcode() == Opcode::slt;
    auto block = [&](const char* what) { return ir::new_block(fn_, base + kTag.data() + what); };

    int64_t rounds = INT64_MAX;
    for (const Sum& s : sums_) {
        if (!s.narrow) continue;
        int64_t each = 0;
        for (const Term& t : s.terms) each += most(t, s.narrow_signed);
        // A power of two, by a bound rounded up to one.
        const int bits = static_cast<int>(std::bit_width(static_cast<uint64_t>(std::max<int64_t>(each, 1) - 1)));
        rounds = std::min(rounds, int64_t{1} << std::min((s.narrow_signed ? 31 : 32) - 1 - bits, 24));
    }
    const bool blocked = rounds != INT64_MAX;

    BasicBlock* guard = block("_guard");
    BasicBlock* pre = block("_pre");
    BasicBlock* outer = blocked ? block("_outer") : nullptr;
    BasicBlock* start = blocked ? block("_start") : nullptr;
    BasicBlock* head = block("_hdr");
    BasicBlock* body = block("_body");
    BasicBlock* empty = blocked ? block("_empty") : nullptr;
    BasicBlock* done = block("_done");

    std::vector<Value*> in;
    for (size_t i = 0; i < cl_.header->param_count(); ++i) {
        in.push_back(ir::new_block_param(fn_, guard, cl_.header->param(i)->type()));
    }
    pre_.position_at_end(pre);
    splat(0);
    Value* stop_all = pre_.build_sub(cl_.limit, iv_const(W_ - 1));

    // The accumulators: outer ones carried by the block loop, inner ones by
    // the vector loop. A sum in 32-bit lanes has one inner accumulator from
    // zero and two outer; any other has the same ones in both.
    struct Lanes { std::vector<Value*> outer, inner, next; };
    std::vector<Lanes> acc(sums_.size());
    std::vector<Value*> zeros;
    Value* outer_iv = blocked ? ir::new_block_param(fn_, outer, ivt) : nullptr;
    vec_iv_ = ir::new_block_param(fn_, head, ivt);
    for (size_t k = 0; k < sums_.size(); ++k) {
        const Sum& s = sums_[k];
        const Type t = s.wide ? i64v_ : i32v_;
        const int n = s.wide ? 2 : 1;
        for (int i = 0; i < n; ++i) {
            if (blocked) acc[k].outer.push_back(ir::new_block_param(fn_, outer, t));
            if (!s.narrow) acc[k].inner.push_back(ir::new_block_param(fn_, head, t));
            zeros.push_back(s.wide ? pre_.build_vzero(t) : splat(0));
        }
        if (s.narrow) acc[k].inner.push_back(ir::new_block_param(fn_, head, i32v_));
    }

    // The body.
    b_.position_at_end(body);
    Value* low = pre_.build_vbroadcast(i64v_, pre_.build_iconst_i64(static_cast<int64_t>(UINT32_MAX)));
    Value* by32 = pre_.build_vbroadcast(i64v_, pre_.build_iconst_i64(32));
    auto split = [&](Builder& b, Value* x) {
        Value* pairs = b.build_vbitcast(i64v_, x);
        return std::make_pair(b.build_vand(pairs, low), b.build_vlshr(pairs, by32));
    };
    bool ok = true;
    for (size_t k = 0; k < sums_.size() && ok; ++k) {
        Sum& s = sums_[k];
        std::vector<Value*> a = acc[k].inner;
        for (const Term& t : s.terms) {
            const Fit fit = s.wide ? fit_of(t) : Fit::Unsigned;
            Value* x = fit != Fit::No ? term_lanes(t) : nullptr;
            if (!x) { ok = false; break; }
            if (!s.wide || s.narrow) {
                a[0] = t.negate ? b_.build_vsub(a[0], x) : b_.build_vadd(a[0], x);
                continue;
            }
            if (fit == Fit::Signed) {
                x = b_.build_vxor(x, splat(INT32_MIN));
                s.biased += t.negate ? -1 : 1;
            }
            const auto [even, odd] = split(b_, x);
            a[0] = t.negate ? b_.build_vsub(a[0], even) : b_.build_vadd(a[0], even);
            a[1] = t.negate ? b_.build_vsub(a[1], odd) : b_.build_vadd(a[1], odd);
        }
        acc[k].next = a;
    }
    if (!ok) {
        while (fn_.blocks().size() > old_count) fn_.remove_block(fn_.blocks().back());
        return false;
    }
    std::vector<Value*> again = {b_.build_add(vec_iv_, iv_const(W_))};
    for (const Lanes& a : acc) again.insert(again.end(), a.next.begin(), a.next.end());
    auto args = [](const std::vector<Value*>& v) { return Span<Value* const>(v.data(), v.size()); };
    b_.build_br(head, args(again));

    // Into the vector loops.
    Builder c(*fn_.parent());
    c.set_function(&fn_);
    c.position_at_end(guard);
    Value* enough = is_signed ? c.build_slt(in[cl_.iv], cl_.limit) : c.build_ult(in[cl_.iv], cl_.limit);
    Value* two = ivt == Type::i32() ? c.build_iconst_i32(static_cast<int32_t>(2 * W_)) : c.build_iconst_i64(2 * W_);
    enough = c.build_and(enough, c.build_uge(c.build_sub(cl_.limit, in[cl_.iv]), two));
    if (from_zero_) enough = c.build_and(enough, c.build_sge(in[cl_.iv], c.build_iconst_i32(0)));
    c.build_br_if(enough, pre, {}, cl_.header, args(in));

    std::vector<Value*> first = {in[cl_.iv]};
    first.insert(first.end(), zeros.begin(), zeros.end());
    Value* stop = stop_all;
    if (blocked) {
        Value* span = iv_const(rounds * W_);
        pre_.build_br(outer, args(first));
        c.position_at_end(outer);
        c.build_br_if(is_signed ? c.build_slt(outer_iv, stop_all) : c.build_ult(outer_iv, stop_all), start, {}, done, {});
        c.position_at_end(start);
        stop = c.build_select(c.build_ugt(c.build_sub(stop_all, outer_iv), span), c.build_add(outer_iv, span), stop_all);
        std::vector<Value*> enter = {outer_iv};
        for (size_t k = 0; k < sums_.size(); ++k) {
            if (sums_[k].narrow) enter.push_back(splat(0));
            else enter.insert(enter.end(), acc[k].outer.begin(), acc[k].outer.end());
        }
        c.build_br(head, args(enter));

        // Emptying: each 32-bit lane widened into the 64-bit ones.
        c.position_at_end(empty);
        std::vector<Value*> next = {vec_iv_};
        for (size_t k = 0; k < sums_.size(); ++k) {
            if (!sums_[k].narrow) {
                next.insert(next.end(), acc[k].inner.begin(), acc[k].inner.end());
                continue;
            }
            Value* x = acc[k].inner[0];
            Value* pairs = c.build_vbitcast(i64v_, x);
            Value* even = sums_[k].narrow_signed ? c.build_vashr(c.build_vshl(pairs, by32), by32) : c.build_vand(pairs, low);
            Value* odd = sums_[k].narrow_signed ? c.build_vashr(pairs, by32) : c.build_vlshr(pairs, by32);
            next.push_back(c.build_vadd(acc[k].outer[0], even));
            next.push_back(c.build_vadd(acc[k].outer[1], odd));
        }
        c.build_br(outer, args(next));
    } else {
        pre_.build_br(head, args(first));
    }
    c.position_at_end(head);
    c.build_br_if(is_signed ? c.build_slt(vec_iv_, stop) : c.build_ult(vec_iv_, stop), body, {}, blocked ? empty : done, {});

    // The lanes added up, and the loop as written for what is left.
    c.position_at_end(done);
    Value* at = blocked ? outer_iv : vec_iv_;
    std::vector<Value*> out = in;
    out[cl_.iv] = at;
    for (size_t k = 0; k < sums_.size(); ++k) {
        const Sum& s = sums_[k];
        const std::vector<Value*>& a = blocked ? acc[k].outer : acc[k].inner;
        Value* v = s.wide ? c.build_vadd(a[0], a[1]) : a[0];
        const uint32_t n = v->type().vector_lanes();
        std::vector<Value*> parts;
        for (uint32_t i = 0; i < n; ++i) parts.push_back(c.build_vextract_lane(v, i));
        while (parts.size() > 1) {
            std::vector<Value*> half;
            for (size_t i = 0; i + 1 < parts.size(); i += 2) half.push_back(c.build_add(parts[i], parts[i + 1]));
            parts = std::move(half);
        }
        Value* total = c.build_add(in[s.param], parts[0]);
        if (s.biased != 0) {
            // Every element's signed term went in 2^31 too high.
            Value* went = c.build_sub(at, in[cl_.iv]);
            if (ivt == Type::i32()) went = c.build_zext_i64(went);
            Value* over = c.build_shl(went, c.build_iconst_i64(31));
            if (s.biased != 1) over = c.build_mul(over, c.build_iconst_i64(s.biased));
            total = c.build_sub(total, over);
        }
        out[s.param] = total;
    }
    c.build_br(cl_.header, args(out));

    Instruction* ph_term = preheader->terminator();
    auto retarget = [&](BranchTarget& t) { if (t.block == cl_.header) t.block = guard; };
    if (ph_term->opcode() == Opcode::br) retarget(ph_term->branch_target());
    else { retarget(ph_term->true_target()); retarget(ph_term->false_target()); }

    auto& all = fn_.blocks();
    const auto where = std::find(all.begin(), all.end(), cl_.header);
    std::rotate(where, all.begin() + static_cast<std::ptrdiff_t>(old_count), all.end());
    fn_.rebuild_cfg_predecessors();
    return true;
}

} // namespace

bool sum_vectorize_pass(Function& fn, const SumVectorizeOptions& options) {
    if (options.lanes != 4 && options.lanes != 8) return false;
    // Each loop once: the loop left for the last elements still matches.
    std::unordered_set<const BasicBlock*> done;
    bool changed = false;
    for (;;) {
        fn.rebuild_cfg_predecessors();
        const DominatorTree dom(fn);
        const LoopAnalysis loops(fn, dom);
        std::optional<RangeAnalysis> ranges;
        bool again = false;
        for (LoopInfo* loop : loops.post_order_loops()) {
            if (!done.insert(loop->header()).second || !loop->sub_loops().empty()) continue;
            if (!ranges) ranges.emplace(fn, dom, loops);
            SumVectorizer v(fn, *loop, *ranges, dom, options);
            if (!v.match()) continue;
            BasicBlock* preheader = loop->preheader();
            if (!preheader) preheader = LoopAnalysis::ensure_preheader(fn, *loop);
            if (!preheader || !preheader->terminator()) continue;
            const Opcode pt = preheader->terminator()->opcode();
            if ((pt != Opcode::br && pt != Opcode::br_if) || !v.build(preheader)) continue;
            changed = again = true;
            break;
        }
        if (!again) return changed;
    }
}

} // namespace brass
