#include "carry_stored_element.hpp"
#include "ir_clone.hpp"
#include "counted_affine.hpp"
#include <brass/mir/builder.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/mir/uses.hpp>
#include <algorithm>
#include <string>
#include <unordered_set>
#include <vector>

// A loop that writes an element and reads it again on the next iteration,
//
//     for (j = 1; j <= n; j++) { ... cur[j - 1] ... cur[j] = v; }
//
// waits each iteration for the store to reach the load through memory: on
// x86 a store-to-load forward, about five cycles, on the loop's critical
// path when the stored value depends on the loaded one. The value is in a
// register at the store, so the store's block passes it round the back edge
// as a header parameter, and the load reads that instead.
//
// The load must read the element the store wrote: the same base and memory
// type, and an index that, as an affine function of the induction variable,
// is on iteration iv + 1 what the store's index is on iteration iv (both i64,
// or both the zero extension of an i32 computed modulo 2^32). Nothing may
// write memory between the two: after the store in its block, which is the
// latch, nor on the way from the header to the load. Another back edge the
// store's block leads to (an interrupt poll's, which calls out) loads the
// element there, where the store's own index names it. The first iteration,
// iv == init, has nothing carried: it takes the element from a store of it on
// the way into the loop when there is one with no write after it (a row's
// `cur[0] = i`), and otherwise runs the load as before, behind a branch,
// not a select, so the carried path has no dependence on the load.
namespace brass {

namespace {

using counted_affine::Affine;
using counted_affine::Counted;
using counted_affine::Matcher;

constexpr int kMaxRounds = 8;
constexpr int kMaxEntryHops = 8;
constexpr int kMaxPureDepth = 4;
constexpr const char* kSuffix = "_carried";

bool writes_memory(const Instruction& inst) {
    switch (inst.opcode()) {
        case Opcode::br:
        case Opcode::br_if:
        case Opcode::switch_:
        case Opcode::pinned_tls_read:
        case Opcode::read_sp:
        case Opcode::keep_alive:
            return false;
        default:
            return has_side_effects(inst.opcode());
    }
}

// An index as an affine function of iv, and whether it is the zero extension
// of an i32 (computed modulo 2^32) rather than an i64.
bool match_index(const Matcher& m, Value* idx, Affine& out, bool& narrow) {
    const Instruction* d = idx && idx->is_instruction() ? idx->defining_instruction() : nullptr;
    if (d && d->opcode() == Opcode::zext_i64 && d->operand_count() == 1 && d->operand(0)->type() == Type::i32()) {
        narrow = true;
        return m.match32(d->operand(0), out);
    }
    narrow = false;
    return m.match(idx, out);
}

Value* zero_of(Builder& b, Type t) {
    if (t == Type::i32()) return b.build_iconst_i32(0);
    if (t == Type::i64()) return b.build_iconst_i64(0);
    if (t == Type::f64()) return b.build_fconst_f64(0.0);
    return nullptr;
}

struct Pair {
    Instruction* store = nullptr;
    Instruction* load = nullptr;
};

// The blocks an iteration passes through from the header to `bb`, `bb` too.
std::vector<BasicBlock*> blocks_before(const LoopInfo& loop, BasicBlock* bb) {
    std::vector<BasicBlock*> seen{bb};
    for (size_t i = 0; i < seen.size(); ++i) {
        if (seen[i] == loop.header()) continue;
        for (BasicBlock* p : seen[i]->predecessors()) {
            if (loop.contains(p) && std::find(seen.begin(), seen.end(), p) == seen.end()) seen.push_back(p);
        }
    }
    return seen;
}

bool write_free_before(const LoopInfo& loop, Instruction* load) {
    BasicBlock* at = load->parent();
    for (BasicBlock* bb : blocks_before(loop, at)) {
        for (Instruction* inst : *bb) {
            if (bb == at && inst == load) break;
            if (inst && writes_memory(*inst)) return false;
        }
    }
    return true;
}

// The store's block is a latch whose edge to the header leaves right after it.
bool store_ends_iteration(const LoopInfo& loop, Instruction* store) {
    BasicBlock* bb = store->parent();
    bool to_header = false;
    for_each_edge(*bb->terminator(), [&](const BranchTarget& bt) { to_header |= bt.block == loop.header(); });
    if (!to_header) return false;
    for (Instruction* inst = store->next(); inst; inst = inst->next()) {
        if (writes_memory(*inst) && inst != bb->terminator()) return false;
    }
    return true;
}

// What `v` is on the next iteration, along the store block's back edge.
Value* next_value(const LoopInfo& loop, BasicBlock* latch, Value* v) {
    BasicBlock* header = loop.header();
    if (!v->is_block_param() || v->defining_block() != header) return loop.is_loop_invariant(v) ? v : nullptr;
    size_t at = 0;
    while (at < header->param_count() && header->param(at) != v) ++at;
    Value* found = nullptr;
    for_each_edge(*latch->terminator(), [&](const BranchTarget& bt) {
        if (bt.block == header && at < bt.args.size()) found = bt.args[at];
    });
    return found;
}

bool find_pair(const LoopInfo& loop, const Counted& cl, const std::unordered_set<const Instruction*>& done,
               Pair& out) {
    const Matcher m(loop, cl.iv);
    std::vector<Instruction*> stores, loads;
    for (BasicBlock* bb : loop.blocks()) {
        for (Instruction* inst : *bb) {
            if (!inst) continue;
            if (inst->opcode() == Opcode::store_indexed) stores.push_back(inst);
            if (inst->opcode() == Opcode::load_indexed && !done.count(inst)) loads.push_back(inst);
        }
    }
    for (Instruction* s : stores) {
        if (!store_ends_iteration(loop, s)) continue;
        Affine sa;
        bool s_narrow = false;
        if (!match_index(m, s->operand(1), sa, s_narrow)) continue;
        Value* stored = s->operand(2);
        for (Instruction* l : loads) {
            if (l->memory_type() != s->memory_type() || l->scale() != s->scale() || l->offset() != s->offset()) continue;
            if (l->type() != stored->type() || !l->result()) continue;
            if (next_value(loop, s->parent(), l->operand(0)) != s->operand(0)) continue;
            Affine la;
            bool l_narrow = false;
            if (!match_index(m, l->operand(1), la, l_narrow) || l_narrow != s_narrow || la.iv_scale) continue;
            la.c += la.iv_coef;  // the load's index on iteration iv + 1
            if (!counted_affine::same_function(la, sa)) continue;
            if (!write_free_before(loop, l)) continue;
            out = {s, l};
            return true;
        }
    }
    return false;
}

// Whether two values are the same computation of the same operands: an
// object's address untagged twice (`xor(bitcast(o), tag)`) before GVN has
// merged the copies.
bool same_pure_value(Value* x, Value* y, int depth) {
    if (x == y) return true;
    if (depth <= 0 || !x || !y || x->type() != y->type()) return false;
    Instruction* a = x->is_instruction() ? x->defining_instruction() : nullptr;
    Instruction* c = y->is_instruction() ? y->defining_instruction() : nullptr;
    if (!a || !c || a->opcode() != c->opcode() || a->operand_count() != c->operand_count()) return false;
    int64_t ka = 0, kc = 0;
    if (counted_affine::const_i64(x, ka) && counted_affine::const_i64(y, kc)) return ka == kc;
    const Opcode op = a->opcode();
    const bool pure = op == Opcode::xor_ || op == Opcode::and_ || op == Opcode::or_ || op == Opcode::add ||
                      op == Opcode::sub || op == Opcode::bitcast_i64_tagged || op == Opcode::bitcast_tagged_i64;
    if (!pure) return false;
    for (size_t k = 0; k < a->operand_count(); ++k) {
        if (!same_pure_value(a->operand(k), c->operand(k), depth - 1)) return false;
    }
    return true;
}

// What the load reads on the first iteration, when the code before the loop
// stored it (a row's `cur[0] = i` before `for (j = 1; ...)` reads cur[j - 1]):
// a store to the same element on the way into the preheader, through blocks
// with one predecessor each, with no write after it. Null when there is none.
Value* stored_before_loop(const LoopInfo& loop, BasicBlock* preheader, const Counted& cl, const Pair& p) {
    BasicBlock* header = loop.header();
    Value* base = p.load->operand(0);
    if (base->is_block_param() && base->defining_block() == header) {
        Value* entry = nullptr;
        for_each_edge(*preheader->terminator(), [&](const BranchTarget& bt) {
            if (bt.block == header && base->param_index() < bt.args.size()) {
                entry = bt.args[base->param_index()];
            }
        });
        base = entry;
    } else if (!loop.is_loop_invariant(base)) {
        return nullptr;
    }
    if (!base) return nullptr;
    const Matcher m(loop, cl.iv);
    Affine la;
    bool l_narrow = false;
    if (!match_index(m, p.load->operand(1), la, l_narrow) || la.iv_scale) return nullptr;
    int64_t init = 0;
    if (counted_affine::const_i64(cl.init, init)) {
        la.c += la.iv_coef * init;
    } else if (la.iv_coef != 0 && !la.add_term(cl.init, la.iv_coef)) {
        return nullptr;
    }
    la.iv_coef = 0;
    auto small_constant = [](const Affine& a) {
        return a.terms.empty() && !a.iv_scale && a.iv_coef == 0 && a.c >= 0 && a.c <= INT32_MAX;
    };
    // The store's base may be an earlier read of the same pointer field (a
    // typed array's data pointer, read again after the store): the same
    // address, when nothing writes between the two reads but the store,
    // which writes an element, not the field.
    std::vector<const Instruction*> after_store;  // instructions the walk passed
    auto same_base = [&](Value* sb, Instruction* store) {
        if (sb == base) return true;
        Instruction* a = sb && sb->is_instruction() ? sb->defining_instruction() : nullptr;
        Instruction* c = base->is_instruction() ? base->defining_instruction() : nullptr;
        if (!a || !c || a->opcode() != Opcode::load || c->opcode() != Opcode::load || a->type() != c->type() ||
            a->operand_count() != c->operand_count() || a->offset() != c->offset() ||
            a->memory_type() != c->memory_type()) {
            return false;
        }
        for (size_t k = 0; k < a->operand_count(); ++k) {
            if (!same_pure_value(a->operand(k), c->operand(k), kMaxPureDepth)) return false;
        }
        if (std::find(after_store.begin(), after_store.end(), c) == after_store.end()) return false;
        if (a->parent() != store->parent()) return false;
        for (Instruction* i = a->next(); i && i != store; i = i->next()) {
            if (writes_memory(*i)) return false;
        }
        return true;
    };
    BasicBlock* bb = preheader;
    for (int hops = 0; bb && hops < kMaxEntryHops; ++hops) {
        for (Instruction* inst = bb->terminator(); inst; inst = inst->prev()) {
            after_store.push_back(inst);
            // A constant element is a plain store at its byte offset.
            if (inst->opcode() == Opcode::store && inst->operand_count() == 2 && small_constant(la) &&
                same_base(inst->operand(0), inst) && inst->memory_type() == p.load->memory_type() &&
                inst->operand(1)->type() == p.load->type() &&
                la.c * static_cast<int64_t>(p.load->scale()) + p.load->offset() == inst->offset()) {
                return inst->operand(1);
            }
            if (inst->opcode() == Opcode::store_indexed && same_base(inst->operand(0), inst) &&
                inst->memory_type() == p.load->memory_type() && inst->scale() == p.load->scale() &&
                inst->offset() == p.load->offset() && inst->operand(2)->type() == p.load->type()) {
                Affine sa;
                bool s_narrow = false;
                if (match_index(m, inst->operand(1), sa, s_narrow) &&
                    (s_narrow == l_narrow || (small_constant(sa) && small_constant(la))) &&
                    counted_affine::same_function(la, sa)) {
                    return inst->operand(2);
                }
            }
            if (writes_memory(*inst) && inst != bb->terminator()) return nullptr;
        }
        bb = bb->predecessors().size() == 1 ? bb->predecessors()[0] : nullptr;
    }
    return nullptr;
}

bool carry(Function& fn, LoopInfo& loop, BasicBlock* preheader, const Counted& cl, const Pair& p) {
    BasicBlock* header = loop.header();
    Builder b(*fn.parent());
    b.set_function(&fn);
    const Type t = p.load->type();
    Value* stored = p.store->operand(2);
    BasicBlock* latch = p.store->parent();
    if (t != Type::i32() && t != Type::i64() && t != Type::f64()) return false;

    // Every edge into the header gets the carried value: the stored one
    // from the store's block; from a back edge that leaves through another
    // latch the store's block leads to (an interrupt poll, which may write
    // memory), the element as it is there, which is the element the store
    // wrote; nothing that is read from the preheader.
    fn.rebuild_cfg_predecessors();
    const DominatorTree dom(fn);
    std::vector<BasicBlock*> into;
    for (BasicBlock* pred : header->predecessors()) {
        if (pred != preheader && !loop.contains(pred)) return false;
        if (pred != preheader && pred != latch && !dom.dominates(latch, pred)) return false;
        if (pred != preheader && pred != latch && !next_value(loop, pred, p.load->operand(0))) return false;
        if (std::find(into.begin(), into.end(), pred) == into.end()) into.push_back(pred);
    }
    Value* initial = stored_before_loop(loop, preheader, cl, p);
    Value* carried = ir::new_block_param(fn, header, t);
    for (BasicBlock* pred : into) {
        Instruction* term = pred->terminator();
        b.position_before(term);
        Value* v = nullptr;
        if (pred == preheader) {
            v = initial ? initial : zero_of(b, t);
        } else if (pred == latch) {
            v = stored;
        } else {
            v = b.build_load_indexed(t, next_value(loop, pred, p.load->operand(0)), p.store->operand(1),
                                     p.store->scale(), p.store->offset());
        }
        for_each_edge(*term, [&](BranchTarget& bt) {
            if (bt.block == header) bt.args.push_back(v);
        });
    }

    // The first iteration's element known on entry: the load reads the
    // carried value on every iteration.
    if (initial) {
        replace_all_uses(fn, p.load->result(), carried);
        p.load->parent()->remove_instruction(p.load);
        fn.rebuild_cfg_predecessors();
        return true;
    }

    // The load's block, split at the load: the carried value after the
    // first iteration, the load on it.
    BasicBlock* at = p.load->parent();
    BasicBlock* reload = ir::new_block(fn, std::string(at->name()) + kSuffix + "_load");
    BasicBlock* join = ir::new_block(fn, std::string(at->name()) + kSuffix);
    reload->set_cold();
    join->set_cold(at->is_cold());
    Value* joined = ir::new_block_param(fn, join, t);
    std::vector<Instruction*> rest;
    for (Instruction* inst = p.load->next(); inst; inst = inst->next()) rest.push_back(inst);
    for (Instruction* inst : rest) {
        at->remove_instruction(inst);
        join->append_instruction(inst);
    }
    at->remove_instruction(p.load);
    reload->append_instruction(p.load);
    replace_all_uses(fn, p.load->result(), joined);
    b.position_at_end(reload);
    b.build_br(join, {p.load->result()});
    b.position_at_end(at);
    b.build_br_if(b.build_ne(cl.iv, cl.init), join, {carried}, reload, {});
    fn.rebuild_cfg_predecessors();
    return true;
}

} // namespace

bool carry_stored_elements(Function& fn) {
    if (!fn.parent() || fn.blocks().empty()) return false;
    bool changed = false;
    std::unordered_set<const Instruction*> done;
    for (int round = 0; round < kMaxRounds; ++round) {
        fn.rebuild_cfg_predecessors();
        DominatorTree dom(fn);
        LoopAnalysis loops(fn, dom);
        bool any = false;
        for (LoopInfo* loop : loops.post_order_loops()) {
            if (!loop || !loop->sub_loops().empty()) continue;
            BasicBlock* preheader = loop->preheader();
            if (!preheader) preheader = LoopAnalysis::ensure_preheader(fn, *loop);
            if (!preheader) continue;
            Counted cl;
            if (!counted_affine::counted_loop(*loop, preheader, cl)) continue;
            Pair p;
            if (!find_pair(*loop, cl, done, p)) continue;
            done.insert(p.load);
            if (carry(fn, *loop, preheader, cl, p)) {
                any = changed = true;
                break;
            }
        }
        if (!any) break;
    }
    if (promote_invariant_elements(fn)) changed = true;
    return changed;
}

} // namespace brass
