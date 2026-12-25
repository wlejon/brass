#include "loop_flatten.hpp"
#include <brass/mir/builder.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/mir/uses.hpp>

#include <algorithm>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brass {

namespace {

constexpr size_t kMaxBlocks = 40;
constexpr int kMaxChoices = 48;  // selects one merged value may take

// Safe to run when the program would not have: no memory, effect or trap.
bool runs_anywhere(const Instruction& inst) {
    if (inst.has_side_effects() || inst.is_call()) return false;
    switch (inst.opcode()) {
        case Opcode::add: case Opcode::sub: case Opcode::mul: case Opcode::neg:
        case Opcode::and_: case Opcode::or_: case Opcode::xor_: case Opcode::not_:
        case Opcode::shl: case Opcode::lshr: case Opcode::ashr: case Opcode::select:
        case Opcode::iconst_i32: case Opcode::iconst_i64: case Opcode::fconst_f64:
        case Opcode::sext_i64: case Opcode::zext_i64: case Opcode::trunc_i32:
        case Opcode::fpext_f64_f32: case Opcode::fptrunc_f32_f64:
        case Opcode::sqrt_f32: case Opcode::sqrt_f64: case Opcode::fabs_f32: case Opcode::fabs_f64:
        case Opcode::floor_f32: case Opcode::floor_f64: case Opcode::ceil_f32: case Opcode::ceil_f64:
            return true;
        case Opcode::sdiv:
            return inst.type().is_float();
        default:
            return is_comparison(inst.opcode());
    }
}

struct Choice {  // a value, or a choice between two by a condition
    Value* cond = nullptr;
    Value* value = nullptr;
    int yes = -1, no = -1;
};

} // namespace

bool flatten_loop_body(Function& fn, LoopInfo& loop) {
    BasicBlock* header = loop.header();
    if (!header || !loop.sub_loops().empty() || loop.latches().size() != 1) return false;
    if (loop.blocks().size() < 3 || loop.blocks().size() > kMaxBlocks) return false;
    BasicBlock* latch = loop.latches()[0];
    const Instruction* ht = header->terminator();
    if (!ht || ht->opcode() != Opcode::br_if || latch == header) return false;
    const bool first_in = loop.contains(ht->true_target().block);
    if (first_in == loop.contains(ht->false_target().block)) return false;
    const BranchTarget& in = first_in ? ht->true_target() : ht->false_target();
    BasicBlock* body = in.block;
    if (body == header || body == latch) return false;
    const Instruction* lt = latch->terminator();
    if (!lt || lt->opcode() != Opcode::br || lt->branch_target().block != header) return false;

    // Every block after those that lead to it; no other way out, no way in
    // but through the body's first block.
    std::vector<BasicBlock*> order;
    std::unordered_map<const BasicBlock*, int> state;
    bool ok = true;
    std::function<void(BasicBlock*)> visit = [&](BasicBlock* bb) {
        if (!ok || state[bb] == 2) return;
        if (state[bb] == 1 || !loop.contains(bb)) { ok = false; return; }
        state[bb] = 1;
        const Instruction* t = bb->terminator();
        if (!t) { ok = false; return; }
        if (bb != latch) {
            if (t->opcode() == Opcode::br) visit(t->branch_target().block);
            else if (t->opcode() == Opcode::br_if) { visit(t->true_target().block); visit(t->false_target().block); }
            else ok = false;
        }
        state[bb] = 2;
        order.push_back(bb);
    };
    state[header] = 1;
    visit(body);
    if (!ok || order.size() + 1 != loop.blocks().size()) return false;
    std::reverse(order.begin(), order.end());

    const DominatorTree dom(fn);
    for (BasicBlock* bb : order) {
        const bool always = dom.dominates(bb, latch);
        for (const Instruction* inst : *bb) {
            if (inst->is_terminator() || (always && (inst->opcode() == Opcode::load_indexed || inst->opcode() == Opcode::store_indexed))) continue;
            if (!runs_anywhere(*inst)) return false;
        }
    }

    // What each parameter is: walked from the block that decides, down to
    // the edges that enter its own.
    std::unordered_map<const Value*, std::vector<Choice>> merged;
    for (BasicBlock* bb : order) {
        if (bb == body || bb->param_count() == 0) continue;
        const BasicBlock* top = nullptr;  // the last block every way here goes through
        for (const BasicBlock* q : order) {
            if (q == bb) break;
            if (dom.dominates(q, bb)) top = q;
        }
        if (!top) return false;
        for (size_t p = 0; p < bb->param_count(); ++p) {
            std::vector<Choice> tree;
            bool fits = true;
            auto node = [&](Choice c) { tree.push_back(c); fits &= tree.size() <= kMaxChoices; return static_cast<int>(tree.size()) - 1; };
            // -1: this way does not come to the block.
            std::function<int(const BasicBlock*)> from;
            auto along = [&](const BranchTarget& t) -> int {
                if (t.block == bb) return node({nullptr, t.args[p], -1, -1});
                return t.block == header ? -1 : from(t.block);
            };
            from = [&](const BasicBlock* at) -> int {
                if (!fits) return -1;
                const Instruction* t = at->terminator();
                if (t->opcode() == Opcode::br) return along(t->branch_target());
                const int yes = along(t->true_target());
                const int no = along(t->false_target());
                if (yes < 0 || no < 0) return std::max(yes, no);
                if (!tree[yes].cond && !tree[no].cond && tree[yes].value == tree[no].value) return yes;
                return node({t->operand(0), nullptr, yes, no});
            };
            const int root = from(top);
            if (!fits || root < 0) return false;
            std::swap(tree[root], tree.back());  // the root last
            for (Choice& c : tree) {
                const int last = static_cast<int>(tree.size()) - 1;
                for (int* k : {&c.yes, &c.no}) if (*k == root) *k = last; else if (*k == last) *k = root;
            }
            merged[bb->param(p)] = std::move(tree);
        }
    }

    // Everything into the first block, in order.
    Builder b(*fn.parent());
    b.set_function(&fn);
    std::unordered_map<const Value*, Value*> now;
    auto resolved = [&](Value* v) { auto it = now.find(v); return it == now.end() ? v : it->second; };
    const std::vector<Value*> back = [&] {
        const auto& a = lt->branch_target().args;
        return std::vector<Value*>(a.begin(), a.end());
    }();
    body->remove_instruction(body->terminator());
    for (BasicBlock* bb : order) {
        if (bb == body) continue;
        b.position_at_end(body);
        for (Value* p : bb->params()) {
            const std::vector<Choice>& tree = merged[p];
            std::function<Value*(int)> make = [&](int i) -> Value* {
                const Choice& c = tree[i];
                return c.cond ? b.build_select(resolved(c.cond), make(c.yes), make(c.no)) : resolved(c.value);
            };
            now[p] = make(static_cast<int>(tree.size()) - 1);
        }
        while (Instruction* inst = bb->head()) {
            bb->remove_instruction(inst);
            if (inst->is_terminator()) continue;
            for (size_t i = 0; i < inst->operand_count(); ++i) inst->set_operand(i, resolved(inst->operand(i)));
            body->append_instruction(inst);
        }
    }
    b.position_at_end(body);
    std::vector<Value*> args;
    for (Value* v : back) args.push_back(resolved(v));
    b.build_br(header, Span<Value* const>(args.data(), args.size()));
    for (BasicBlock* bb : order) if (bb != body) fn.remove_block(bb);
    fn.rebuild_cfg_predecessors();
    return true;
}

} // namespace brass
