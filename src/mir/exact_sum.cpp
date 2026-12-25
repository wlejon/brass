// Exact f64 sums run in an i64 (include/brass/mir/exact_sum.hpp).
#include <brass/mir/exact_sum.hpp>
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
#include <cmath>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brass {

namespace {

constexpr int64_t kExact = int64_t{1} << 53;      // every integer up to here is an f64
constexpr int64_t kBlockGrowth = int64_t{1} << 50; // the most one block adds
constexpr int64_t kEntryBound = kExact - kBlockGrowth;
constexpr int32_t kMinTrip = 16;
constexpr std::string_view kTag = "_exsum";

// A magnitude that an f64 holds exactly, or nothing.
using Bound = std::optional<int64_t>;

Bound add_bounds(Bound a, Bound b) {
    if (!a || !b || *a > kExact - *b) return std::nullopt;
    return *a + *b;
}

Bound mul_bounds(Bound a, Bound b) {
    if (!a || !b) return std::nullopt;
    if (*a != 0 && *b > kExact / *a) return std::nullopt;
    return *a * *b;
}

struct Match {
    CountedLoop loop;
    std::vector<size_t> sums;    // header parameter indices
    int64_t growth = 1;          // the most one iteration adds to any of them
};

class SumLoop {
public:
    SumLoop(LoopInfo& loop, const RangeAnalysis& ranges) : loop_(loop), ranges_(ranges) {}

    bool match(size_t max_instructions);
    const Match& found() const { return m_; }
    bool is_twinned(const Value* v) const { return sums_.count(v) != 0 || terms_.count(v) != 0; }
    bool is_leaf(const Value* v) const { return leaves_.count(v) != 0; }

private:
    Bound sum(const Value* v);
    Bound term(const Value* v);
    Bound term_of_def(const Instruction& d);
    template <typename F>
    Bound over_incoming(const Value* param, F&& f);
    bool uses_stay_inside() const;

    LoopInfo& loop_;
    const RangeAnalysis& ranges_;
    Match m_;
    const Value* root_ = nullptr;
    std::unordered_map<const Value*, int64_t> sums_;   // a running sum -> the most added so far this iteration
    std::unordered_map<const Value*, int64_t> terms_;  // an exact integer that gets an i64 twin
    std::unordered_map<const Value*, int64_t> leaves_; // a conversion or constant: its integer is at hand
};

template <typename F>
void for_each_target(const Instruction& term, F&& f) {
    if (term.opcode() == Opcode::br) f(term.branch_target());
    else if (term.opcode() == Opcode::br_if) { f(term.true_target()); f(term.false_target()); }
}

template <typename F>
Bound SumLoop::over_incoming(const Value* param, F&& f) {
    const BasicBlock* bb = param->defining_block();
    if (!bb || bb == loop_.header() || !loop_.contains(bb)) return std::nullopt;
    int64_t most = 0;
    bool ok = true;
    for (const BasicBlock* pred : loop_.blocks()) {
        for_each_target(*pred->terminator(), [&](const BranchTarget& t) {
            if (!ok || t.block != bb) return;
            const Bound b = param->param_index() < t.args.size() ? f(t.args[param->param_index()]) : std::nullopt;
            if (b) most = std::max(most, *b);
            else ok = false;
        });
    }
    return ok ? Bound(most) : std::nullopt;
}

Bound SumLoop::sum(const Value* v) {
    if (v == root_) return 0;
    if (auto it = sums_.find(v); it != sums_.end()) return it->second;
    Bound r;
    if (v->is_block_param()) {
        r = over_incoming(v, [&](const Value* a) { return sum(a); });
    } else if (v->is_instruction() && loop_.contains(v->defining_instruction()->parent()) && v->type() == Type::f64()) {
        const Instruction& d = *v->defining_instruction();
        if (d.opcode() == Opcode::add) {
            r = add_bounds(sum(d.operand(0)), term(d.operand(1)));
            if (!r) r = add_bounds(term(d.operand(0)), sum(d.operand(1)));
        } else if (d.opcode() == Opcode::sub) {
            r = add_bounds(sum(d.operand(0)), term(d.operand(1)));
        } else if (d.opcode() == Opcode::select) {
            const Bound a = sum(d.operand(1));
            const Bound b = a ? sum(d.operand(2)) : std::nullopt;
            if (a && b) r = std::max(*a, *b);
        }
    }
    if (r) sums_.emplace(v, *r);
    return r;
}

Bound SumLoop::term(const Value* v) {
    if (!v || v->type() != Type::f64()) return std::nullopt;
    if (auto it = terms_.find(v); it != terms_.end()) return it->second;
    if (auto it = leaves_.find(v); it != leaves_.end()) return it->second;
    Bound r;
    bool leaf = false;
    if (v->is_block_param()) {
        r = over_incoming(v, [&](const Value* a) { return term(a); });
    } else if (v->is_instruction()) {
        const Instruction& d = *v->defining_instruction();
        switch (d.opcode()) {
            case Opcode::fconst_f64: {
                // -0 stands for 0 here: a term is only ever added to a sum
                // that is not -0, or goes into a term that is.
                const double c = d.imm_f64();
                if (std::isfinite(c) && c == std::trunc(c) && std::fabs(c) <= static_cast<double>(kExact)) {
                    r = static_cast<int64_t>(std::fabs(c));
                }
                leaf = true;
                break;
            }
            case Opcode::sitofp_f64_i32:
            case Opcode::sitofp_f64_i64: {
                const ValueRange x = ranges_.get_range_at(d.operand(0), d.parent());
                int64_t lo = x.min_val, hi = x.max_val;
                if (d.opcode() == Opcode::sitofp_f64_i32) {
                    lo = std::max<int64_t>(lo, INT32_MIN);
                    hi = std::min<int64_t>(hi, INT32_MAX);
                }
                if (!x.is_empty() && lo <= hi && lo >= -kExact && hi <= kExact) r = std::max(std::abs(lo), std::abs(hi));
                leaf = true;
                break;
            }
            default:
                if (loop_.contains(d.parent())) r = term_of_def(d);
        }
    }
    if (r) (leaf ? leaves_ : terms_).emplace(v, *r);
    return r;
}

Bound SumLoop::term_of_def(const Instruction& d) {
    switch (d.opcode()) {
        case Opcode::add:
        case Opcode::sub:
            return add_bounds(term(d.operand(0)), term(d.operand(1)));
        case Opcode::mul:
            return mul_bounds(term(d.operand(0)), term(d.operand(1)));
        case Opcode::neg:
            return term(d.operand(0));
        case Opcode::select: {
            const Bound a = term(d.operand(1));
            const Bound b = term(d.operand(2));
            return a && b ? Bound(std::max(*a, *b)) : std::nullopt;
        }
        default:
            return std::nullopt;
    }
}

// The copy holds a twinned value as an i64 only, so whatever reads one must
// itself be twinned: an instruction that is, a branch argument to a parameter
// that is, or the header parameter the next round's sum goes to.
bool SumLoop::uses_stay_inside() const {
    for (const BasicBlock* bb : loop_.blocks()) {
        for (const Instruction* inst : *bb) {
            const bool inst_twinned = inst->result() && is_twinned(inst->result());
            for (const Value* op : inst->operands()) {
                if (op && is_twinned(op) && !inst_twinned) return false;
            }
            for (const Value* s : inst->state_map()) {
                if (s && is_twinned(s)) return false;
            }
            if (!inst->is_terminator()) continue;
            bool ok = true;
            for_each_target(*inst, [&](const BranchTarget& t) {
                if (!loop_.contains(t.block)) return;  // the header's own exit: rebuilt
                for (size_t i = 0; i < t.args.size(); ++i) {
                    const bool to = is_twinned(t.block->param(i));
                    if (to != is_twinned(t.args[i]) && !(to && is_leaf(t.args[i]))) ok = false;
                }
            });
            if (!ok) return false;
        }
    }
    return true;
}

bool SumLoop::match(size_t max_instructions) {
    CountedLoop& cl = m_.loop;
    if (!match_counted_loop(loop_, cl) || cl.header->name().find(kTag) != std::string_view::npos) return false;
    size_t count = 0;
    for (const BasicBlock* bb : loop_.blocks()) {
        for (const Instruction* inst : *bb) {
            ++count;
            const Opcode op = inst->opcode();
            if (is_call(op) || op == Opcode::guard || op == Opcode::resume_point || op == Opcode::safepoint) return false;
        }
    }
    if (count > max_instructions) return false;
    for (size_t i = 0; i < cl.header->param_count(); ++i) {
        const Value* p = cl.header->param(i);
        if (p->type() != Type::f64() || cl.back->args[i] == p) continue;
        root_ = p;
        const auto sums = sums_;
        const auto terms = terms_;
        const Bound grown = sum(cl.back->args[i]);
        if (!grown) {
            sums_ = sums;
            terms_ = terms;
            continue;
        }
        sums_.emplace(p, 0);
        m_.growth = std::max(m_.growth, *grown);
        m_.sums.push_back(i);
    }
    return !m_.sums.empty() && m_.growth <= kBlockGrowth / kMinTrip && uses_stay_inside();
}

Value* new_result(Function& fn, Instruction* inst, Type type) {
    Value* r = fn.parent()->arena().make<Value>(fn.next_value_id(), type, ValueKind::InstructionResult);
    r->set_defining_instruction(inst);
    inst->set_result(r);
    return r;
}

// Builds the guard and the i64 copy in front of `loop`.
void split_off_exact(Function& fn, LoopInfo& loop, BasicBlock* preheader, const SumLoop& plan) {
    const Match& m = plan.found();
    BasicBlock* header = m.loop.header;
    const std::string base(header->name());
    Builder b(*fn.parent());
    b.set_function(&fn);

    std::vector<BasicBlock*> ordered;
    for (BasicBlock* bb : fn.blocks()) {
        if (loop.contains(bb)) ordered.push_back(bb);
    }
    const auto at = std::find(fn.blocks().begin(), fn.blocks().end(), header) - fn.blocks().begin();
    const size_t old_count = fn.blocks().size();

    const Type ivt = header->param(m.loop.iv)->type();
    // By a power of two, which keeps the bound a shift for whoever proves it.
    const int64_t block = kBlockGrowth >> std::bit_width(static_cast<uint64_t>(m.growth - 1));
    const bool split = ivt == Type::i64() || block <= static_cast<int64_t>(UINT32_MAX);
    auto iv_const = [&](int64_t c) {
        return ivt == Type::i32() ? b.build_iconst_i32(static_cast<int32_t>(static_cast<uint32_t>(c))) : b.build_iconst_i64(c);
    };

    // The guard, with the header's parameters.
    BasicBlock* guard = ir::new_block(fn, base + kTag.data() + "_guard");
    std::vector<Value*> in;
    for (size_t i = 0; i < header->param_count(); ++i) in.push_back(ir::new_block_param(fn, guard, header->param(i)->type()));
    Instruction* ph_term = preheader->terminator();
    auto retarget = [&](BranchTarget& t) { if (t.block == header) t.block = guard; };
    if (ph_term->opcode() == Opcode::br) retarget(ph_term->branch_target());
    else { retarget(ph_term->true_target()); retarget(ph_term->false_target()); }

    b.position_at_end(guard);
    Value* left = b.build_sub(m.loop.limit, in[m.loop.iv]);
    Value* ok = m.loop.cmp->opcode() == Opcode::slt ? b.build_slt(in[m.loop.iv], m.loop.limit) : b.build_ult(in[m.loop.iv], m.loop.limit);
    ok = b.build_and(ok, b.build_uge(left, iv_const(kMinTrip)));
    std::vector<Value*> enter = in;
    for (size_t i : m.sums) {
        Value* a = in[i];
        Value* near = b.build_and(b.build_sge(a, b.build_fconst_f64(-static_cast<double>(kEntryBound))),
                                  b.build_sle(a, b.build_fconst_f64(static_cast<double>(kEntryBound))));
        Value* s = b.build_fptosi_i64(b.build_select(near, a, b.build_fconst_f64(0.0)));
        Value* same = b.build_eq(b.build_bitcast_i64_f64(a), b.build_bitcast_i64_f64(b.build_sitofp_f64_i64(s)));
        // Said of the integer too, for whoever proves the copy exact from it.
        Value* inside = b.build_and(b.build_sge(s, b.build_iconst_i64(-kEntryBound)), b.build_sle(s, b.build_iconst_i64(kEntryBound)));
        ok = b.build_and(ok, b.build_and(b.build_and(near, same), inside));
        enter[i] = s;
    }
    Value* stop = m.loop.limit;
    if (split) {
        stop = b.build_select(b.build_ugt(left, iv_const(block)), b.build_add(in[m.loop.iv], iv_const(block)), m.loop.limit);
    }

    // The copy.
    ir::BlockMap blocks;
    ir::ValueMap values;  // every value, by its own type
    ir::ValueMap ints;    // twinned values and leaves, as i64
    for (BasicBlock* bb : ordered) {
        BasicBlock* copy = ir::new_block(fn, std::string(bb->name()) + kTag.data());
        if (bb->is_cold()) copy->set_cold();
        blocks[bb] = copy;
        for (Value* p : bb->params()) {
            if (plan.is_twinned(p)) ints[p] = ir::new_block_param(fn, copy, Type::i64());
            else values[p] = ir::new_block_param(fn, copy, p->type());
        }
    }
    std::vector<std::pair<const Instruction*, Instruction*>> plain, twins;
    for (BasicBlock* bb : ordered) {
        for (const Instruction* inst : *bb) {
            const Value* r = inst->result();
            if (r && plan.is_twinned(r)) {
                Instruction* t = fn.parent()->arena().make<Instruction>(inst->opcode(), Type::i64());
                t->set_loc(inst->loc());
                ints[r] = new_result(fn, t, Type::i64());
                blocks[bb]->append_instruction(t);
                twins.emplace_back(inst, t);
                continue;
            }
            Instruction* shell = ir::clone_shell(fn, *inst, values);
            blocks[bb]->append_instruction(shell);
            plain.emplace_back(inst, shell);
            if (!r || !plan.is_leaf(r)) continue;
            // The leaf's integer, beside it.
            if (inst->opcode() == Opcode::sitofp_f64_i64) continue;  // its operand, once mapped
            const bool constant = inst->opcode() == Opcode::fconst_f64;
            Instruction* t = fn.parent()->arena().make<Instruction>(constant ? Opcode::iconst_i64 : Opcode::sext_i64, Type::i64());
            if (constant) t->set_imm_i64(static_cast<int64_t>(inst->imm_f64()));
            ints[r] = new_result(fn, t, Type::i64());
            blocks[bb]->append_instruction(t);
            if (!constant) plain.emplace_back(inst, t);
        }
    }
    auto as_int = [&](Value* v) -> Value* {
        if (auto it = ints.find(v); it != ints.end()) return it->second;
        const Instruction* d = v->defining_instruction();
        Value* r = nullptr;
        if (d->opcode() == Opcode::sitofp_f64_i64) {
            auto it = values.find(d->operand(0));
            r = it != values.end() ? it->second : d->operand(0);
        } else {  // a leaf from before the loop
            b.position_at_end(guard);
            r = d->opcode() == Opcode::fconst_f64 ? b.build_iconst_i64(static_cast<int64_t>(d->imm_f64()))
                                                  : b.build_sext_i64(d->operand(0));
        }
        ints[v] = r;
        return r;
    };
    for (auto& [orig, copy] : plain) {
        ir::clone_uses(*orig, *copy, values, blocks);
        if (!orig->is_terminator()) continue;
        auto fix = [&](const BranchTarget& from, BranchTarget& to) {
            if (!loop.contains(from.block)) return;
            for (size_t i = 0; i < from.args.size(); ++i) {
                if (plan.is_twinned(from.block->param(i))) to.args[i] = as_int(from.args[i]);
            }
        };
        if (orig->opcode() == Opcode::br) fix(orig->branch_target(), copy->branch_target());
        else {
            fix(orig->true_target(), copy->true_target());
            fix(orig->false_target(), copy->false_target());
        }
    }
    for (auto& [orig, copy] : twins) {
        for (size_t i = 0; i < orig->operand_count(); ++i) {
            Value* op = orig->operand(i);
            if (orig->opcode() == Opcode::select && i == 0) {
                auto it = values.find(op);
                copy->add_operand(it != values.end() ? it->second : op);
            } else {
                copy->add_operand(as_int(op));
            }
        }
    }

    // Out of the copy: the sums as f64 again, then the guard for the next
    // block, or the loop itself, whose own test ends it.
    BasicBlock* int_header = blocks[header];
    BasicBlock* done = ir::new_block(fn, base + kTag.data() + "_done");
    b.position_at_end(done);
    std::vector<Value*> out;
    for (size_t i = 0; i < header->param_count(); ++i) {
        Value* p = int_header->param(i);
        out.push_back(p->type() == header->param(i)->type() ? p : b.build_sitofp_f64_i64(p));
    }
    b.build_br(split ? guard : header, Span<Value* const>(out.data(), out.size()));
    for (auto& [orig, copy] : plain) {
        if (orig == m.loop.cmp) copy->set_operand(1, stop);
        if (orig == header->terminator()) copy->set_false_target(BranchTarget(done, {}));
    }

    b.position_at_end(guard);
    b.build_br_if(ok, int_header, Span<Value* const>(enter.data(), enter.size()),
                  header, Span<Value* const>(in.data(), in.size()));

    // Where the loop is, not at the end of the function.
    auto& all = fn.blocks();
    std::rotate(all.begin() + at, all.begin() + static_cast<std::ptrdiff_t>(old_count), all.end());
    fn.rebuild_cfg_predecessors();
}

} // namespace

bool exact_sum_pass(Function& fn, const ExactSumOptions& options) {
    // Each loop once: the loop that stays behind the guard still matches.
    std::unordered_set<const BasicBlock*> done;
    bool changed = false;
    for (;;) {
        fn.rebuild_cfg_predecessors();
        const DominatorTree dom(fn);
        const LoopAnalysis loops(fn, dom);
        std::optional<RangeAnalysis> ranges;
        bool again = false;
        for (LoopInfo* loop : loops.post_order_loops()) {
            if (!done.insert(loop->header()).second) continue;
            bool f64_param = false;
            for (const Value* p : loop->header()->params()) f64_param |= p->type() == Type::f64();
            if (!f64_param) continue;
            if (!ranges) ranges.emplace(fn, dom, loops);
            SumLoop plan(*loop, *ranges);
            if (!plan.match(options.max_loop_instructions)) continue;
            BasicBlock* preheader = loop->preheader();
            if (!preheader) preheader = LoopAnalysis::ensure_preheader(fn, *loop);
            if (!preheader || !preheader->terminator()) continue;
            const Opcode pt = preheader->terminator()->opcode();
            if (pt != Opcode::br && pt != Opcode::br_if) continue;
            split_off_exact(fn, *loop, preheader, plan);
            changed = again = true;
            break;
        }
        if (!again) return changed;
    }
}

} // namespace brass
