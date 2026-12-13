#include "minmax_reassociate.hpp"
#include <brass/mir/builder.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/mir/uses.hpp>
#include <unordered_set>
#include <vector>

// A dynamic-programming cell is the minimum of several candidates, one of
// which is the previous cell (an edit distance's insertion, `curr[j-1] +
// 1`). Written in source order, the carried candidate is compared first and
// every later compare and select waits for it: the loop runs at the latency
// of the whole tree per iteration. Integer minimum is associative and
// commutative, and equal integers are the same value, so the tree's other
// operands may be reduced first and the carried one compared last.
//
// "Carried" is taken from data flow: a value depends on a loop's block
// parameters, other than induction variables (stepped by a constant), through
// arithmetic, not through a load, whose address computation is not what the
// next iteration waits on.
namespace brass {

namespace {

struct MinMax {
    Value* a = nullptr;
    Value* b = nullptr;
    bool is_min = false;
};

Instruction* def_of(Value* v) {
    return v && v->is_instruction() ? v->defining_instruction() : nullptr;
}

bool match_minmax(Instruction* sel, MinMax& m) {
    if (!sel || sel->opcode() != Opcode::select || sel->operand_count() != 3) return false;
    const Type t = sel->type();
    if (t != Type::i32() && t != Type::i64()) return false;
    Instruction* cmp = def_of(sel->operand(0));
    if (!cmp || cmp->operand_count() != 2) return false;
    const Opcode op = cmp->opcode();
    const bool less = op == Opcode::slt || op == Opcode::sle;
    const bool greater = op == Opcode::sgt || op == Opcode::sge;
    if (!less && !greater) return false;
    Value* x = sel->operand(1);
    Value* y = sel->operand(2);
    if (x == y) return false;
    if (cmp->operand(0) == x && cmp->operand(1) == y) {
        m = {x, y, less};
    } else if (cmp->operand(0) == y && cmp->operand(1) == x) {
        m = {x, y, greater};
    } else {
        return false;
    }
    return true;
}

template <typename F>
void for_each_edge_arg(Instruction* term, BasicBlock* target, F&& f) {
    auto visit = [&](const auto& t) {
        if (t.block != target) return;
        for (size_t i = 0; i < t.args.size(); ++i) f(i, t.args[i]);
    };
    visit(term->branch_target());
    visit(term->true_target());
    visit(term->false_target());
    for (const auto& sc : term->switch_cases()) visit(sc.target);
}

// Header parameters stepped by a constant on every back edge.
std::unordered_set<const Value*> induction_params(const LoopInfo& loop) {
    BasicBlock* header = loop.header();
    std::vector<bool> stepped(header->param_count(), true);
    for (BasicBlock* pred : header->predecessors()) {
        if (!loop.contains(pred) || !pred->terminator()) continue;
        for_each_edge_arg(pred->terminator(), header, [&](size_t i, Value* arg) {
            if (i >= stepped.size()) return;
            Instruction* d = def_of(arg);
            const bool step = d && (d->opcode() == Opcode::add || d->opcode() == Opcode::sub) &&
                              d->operand_count() == 2 && d->operand(0) == header->param(i) &&
                              def_of(d->operand(1)) &&
                              (def_of(d->operand(1))->opcode() == Opcode::iconst_i64 ||
                               def_of(d->operand(1))->opcode() == Opcode::iconst_i32);
            if (!step) stepped[i] = false;
        });
    }
    std::unordered_set<const Value*> ivs;
    for (size_t i = 0; i < stepped.size(); ++i) {
        if (stepped[i]) ivs.insert(header->param(i));
    }
    return ivs;
}

std::unordered_set<const Value*> carried_values(const LoopInfo& loop) {
    const auto ivs = induction_params(loop);
    std::unordered_set<const Value*> carried;
    for (BasicBlock* bb : loop.blocks()) {
        for (Value* p : bb->params()) {
            if (!ivs.count(p)) carried.insert(p);
        }
    }
    for (bool grew = true; grew;) {
        grew = false;
        for (BasicBlock* bb : loop.blocks()) {
            for (Instruction* inst : *bb) {
                if (!inst->result() || carried.count(inst->result())) continue;
                const Opcode op = inst->opcode();
                if (op == Opcode::load || op == Opcode::load_indexed) continue;
                for (Value* v : inst->operands()) {
                    if (v && carried.count(v)) {
                        carried.insert(inst->result());
                        grew = true;
                        break;
                    }
                }
            }
        }
    }
    return carried;
}

Value* build_minmax(Builder& b, Value* x, Value* y, bool is_min) {
    Value* c = is_min ? b.build_slt(x, y) : b.build_sgt(x, y);
    return b.build_select(c, x, y);
}

// The leaves of the same-kind tree rooted at `root`: inner nodes are in
// `root`'s block and read only by their parent (its compare and select).
void collect_leaves(Instruction* node, bool is_min, const UseCounts& uses,
                    std::vector<Value*>& leaves, std::vector<Instruction*>& inner) {
    MinMax m;
    match_minmax(node, m);
    for (Value* v : {m.a, m.b}) {
        Instruction* d = def_of(v);
        MinMax sub;
        const uint32_t* n = uses.find(v);
        if (d && d->parent() == node->parent() && d->type() == node->type() && n && *n == 2 &&
            match_minmax(d, sub) && sub.is_min == is_min) {
            const uint32_t* cn = uses.find(d->operand(0));
            if (cn && *cn == 1) {
                inner.push_back(d);
                collect_leaves(d, is_min, uses, leaves, inner);
                continue;
            }
        }
        leaves.push_back(v);
    }
}

bool reassociate_loop(Function& fn, const LoopInfo& loop) {
    const auto carried = carried_values(loop);
    const UseCounts uses = compute_use_counts(fn);
    std::unordered_set<const Instruction*> seen;
    bool changed = false;
    Builder b(*fn.parent());
    b.set_function(&fn);
    for (BasicBlock* bb : loop.blocks()) {
        std::vector<Instruction*> insts(bb->begin(), bb->end());
        for (auto it = insts.rbegin(); it != insts.rend(); ++it) {
            Instruction* root = *it;
            if (seen.count(root)) continue;
            MinMax m;
            if (!match_minmax(root, m)) continue;
            std::vector<Value*> leaves;
            std::vector<Instruction*> inner;
            collect_leaves(root, m.is_min, uses, leaves, inner);
            for (Instruction* i : inner) seen.insert(i);
            if (leaves.size() < 3) continue;
            Value* chain = nullptr;
            std::vector<Value*> rest;
            for (Value* v : leaves) {
                if (carried.count(v)) {
                    if (chain) { chain = nullptr; rest.clear(); break; }
                    chain = v;
                } else {
                    rest.push_back(v);
                }
            }
            // Already last: the root compares it with the rest's minimum.
            if (!chain || chain == m.a || chain == m.b || rest.size() + 1 != leaves.size()) continue;
            b.position_before(root);
            Value* acc = rest[0];
            for (size_t i = 1; i < rest.size(); ++i) acc = build_minmax(b, acc, rest[i], m.is_min);
            Value* result = build_minmax(b, chain, acc, m.is_min);
            replace_all_uses(fn, root->result(), result);
            changed = true;
        }
    }
    return changed;
}

} // namespace

bool reassociate_loop_minmax(Function& fn) {
    if (!fn.parent() || fn.blocks().empty()) return false;
    fn.rebuild_cfg_predecessors();
    DominatorTree dom(fn);
    LoopAnalysis loops(fn, dom);
    bool changed = false;
    for (LoopInfo* loop : loops.post_order_loops()) {
        if (!loop || !loop->sub_loops().empty()) continue;
        changed |= reassociate_loop(fn, *loop);
    }
    return changed;
}

} // namespace brass
