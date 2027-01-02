// Loop-invariant code motion (scalar_opt.hpp hoist_loop_invariants).
//
// A pure instruction whose operands the loop does not compute moves to the
// preheader, and so does a load that runs on every iteration (its block
// dominates the latches) when nothing in the loop writes what it reads.
//
// What reads where an object is now (gc_remat.hpp GcSensitive: a tagged
// value's bits, an address made of them, a word loaded through one) moves
// the same way when the loop has no GC point: the object can move only at
// the back edge's interrupt poll, and the poll computes such a value again
// after its handler (interrupt_poll.cpp).
//
// A load through an address made of a tagged value's bits, whatever it
// reads, moves only when it is safe to run at the preheader. A front end
// reads an object's words only where a test it made says what the object
// is: a test inside the loop, or a fact that holds everywhere the loop runs
// (a type, or a test before the loop, which dominates the preheader). So
// the load moves only when no test that can run before it in an iteration
// (a guard, br_if or switch on a path from the header, or before it in its
// block) depends on a tagged value its address is made of. The loop's exit
// test counts like any other. The values an address is made of are the
// tagged values whose bits it holds (and what a block parameter among them
// was handed) and no further: an object read out of
// another (`this.buffer`) is not the object it was read from, so a test of a
// Number read from `this` (a loop's bound, `i !== this.valueSize`) stands in
// front of no load through the buffer. A test depends on everything it was
// computed from, loads included: a shape compare is a test of the object the
// shape word was loaded from.
//
// A value made of a tagged value's bits that is not one itself (a tag test,
// a kind compare) moves with copies of the instructions it is made of,
// whatever GC points the loop has: a collection changes no tag or kind.
//
// THE HEADER'S GUARDS. A guard is a test and an exit, so it does not move
// like a value, and while it stands in the loop every load through the
// object it tests stands behind it (above). But the instructions at the top
// of the header, down to the first that writes or calls, run on every entry
// of the loop before anything of the loop has happened, so running them once
// more at the end of the preheader, on the values the first iteration has
// (each header parameter the value the preheader hands it), changes nothing:
// a guard that fails there leaves with the state it would leave with a
// moment later. That is what is done, a guard at a time and in their order,
// as soon as one of them tests a value the loop does not compute: the guards
// above it are copied with what they read, and it is copied and taken out of
// the loop, where the copy now answers for every iteration. A load among
// them that only the tests above it kept in the loop (nothing writes what it
// reads) moves the same way, below their copies: a view's kind and data
// pointer, behind the bounds test of its first element. A typed array's
// header and kind tests leave an element loop that way, with the loads
// behind them.
//
// Nothing moves that a write or GC point of the loop clobbers, even on a
// cold path: computing it again after each such point (a version per path,
// merged at the header) was tried, and the block parameters it adds cost the
// hot path more than the loads they save (register pressure across the
// loop's calls).
#include <brass/mir/scalar_opt.hpp>
#include <brass/mir/alias_analysis.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/gc_refs.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <brass/mir/uses.hpp>
#include "gc_remat.hpp"
#include "ir_clone.hpp"

#include <algorithm>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brass {

namespace {

// A dependence walk longer than this and the load stays where it is.
constexpr size_t kWalkBudget = 4096;

class Licm {
public:
    Licm(Function& fn, LoopInfo& loop, const DominatorTree& dom, BasicBlock* preheader, GcSensitive& sensitive)
        : fn_(fn), loop_(loop), dom_(dom), preheader_(preheader), sensitive_(sensitive) {}

    bool run();

private:
    bool invariant(const Value* op) const;
    void scan();
    // Whether a write or GC point of the loop clobbers `inst` hoisted.
    bool clobbered(const Instruction* inst, bool is_load);
    // The tagged values `v` is computed from (through instructions and
    // block parameters, wherever defined); false when the walk is too long.
    // `past_roots`: whether the walk goes on through what a root was itself
    // computed from (a test's does, an address's does not).
    bool roots_of(const Value* v, std::vector<const Value*>& roots, bool past_roots,
                  bool stop_at_invariant_loads = false) const;
    bool tested_before(const Instruction* load);
    // An in-loop address computed from invariant tagged values by pure
    // instructions (no load, nothing hoisted, on the way), and its copy in
    // the preheader.
    bool address_chain(const Value* v);
    Value* copy_chain(Value* v);
    // `behind_tests`: the tests an iteration makes before `cur` have been
    // made ahead of it in the preheader (the header's guards, below).
    bool base_proven_before_preheader(const Instruction* cur) const;
    bool hoistable(BasicBlock* bb, Instruction* cur, bool behind_tests);
    bool try_hoist(BasicBlock* bb, Instruction* cur, bool behind_tests = false);
    // The header's guards (the file comment): `v` as the first iteration
    // has it, computed in the preheader, and one guard or load taken out per
    // call.
    bool reads_only(const Instruction* inst) const;
    bool first_computable(const Value* v);
    Value* first_value(Value* v);
    bool peel_header_guard();

    Function& fn_;
    LoopInfo& loop_;
    const DominatorTree& dom_;
    BasicBlock* preheader_;
    std::optional<AliasAnalysis> aa_;
    GcSensitive& sensitive_;

    bool scanned_ = false;
    std::vector<Instruction*> writers_;
    std::vector<Instruction*> gc_points_;
    std::vector<const Instruction*> tests_;
    std::unordered_map<const Instruction*, std::vector<const Value*>> test_roots_;
    std::unordered_set<const Instruction*> test_overflow_;
    std::unordered_map<const Instruction*, std::vector<const Value*>> test_roots_inloop_;
    std::unordered_set<const Instruction*> test_overflow_inloop_;
    std::unordered_map<const BasicBlock*, std::unordered_set<const BasicBlock*>> before_;

    std::unordered_map<const Value*, bool> chain_;
    BranchTarget* entry_edge_ = nullptr;
    std::unordered_map<const Value*, bool> first_ok_;
    std::unordered_map<const Value*, Value*> first_;
    std::unordered_set<const Instruction*> peeled_;
    std::unordered_map<const Value*, Value*> copies_;
};

bool Licm::invariant(const Value* op) const {
    if (!op) return true;
    if (op->is_block_param()) return !loop_.contains(op->defining_block());
    if (op->is_instruction()) {
        const Instruction* def = op->defining_instruction();
        if (def && loop_.contains(def->parent()) && def->parent() != preheader_) return false;
    }
    return true;
}

void Licm::scan() {
    if (scanned_) return;
    scanned_ = true;
    for (BasicBlock* bb : loop_.blocks()) {
        if (!bb || bb == preheader_) continue;
        for (Instruction* inst : *bb) {
            const Opcode wop = inst->opcode();
            if (wop == Opcode::store || wop == Opcode::store_indexed || wop == Opcode::vstore ||
                is_atomic(wop) || inst->is_call() || may_trigger_gc(*inst)) {
                writers_.push_back(inst);
            }
            if (may_trigger_gc(*inst)) gc_points_.push_back(inst);
            const Opcode op = inst->opcode();
            if (op == Opcode::guard || op == Opcode::br_if || op == Opcode::switch_) tests_.push_back(inst);
        }
    }
}

bool Licm::clobbered(const Instruction* inst, bool is_load) {
    if (is_load) {
        if (!aa_) aa_.emplace(fn_);
        for (const Instruction* w : writers_) {
            if (aa_->can_clobber(w, inst)) return true;
        }
    }
    return sensitive_(inst->result()) && !gc_points_.empty();
}

bool Licm::roots_of(const Value* v, std::vector<const Value*>& roots, bool past_roots,
                    bool stop_at_invariant_loads) const {
    std::vector<const Value*> work{v};
    std::unordered_set<const Value*> seen;
    while (!work.empty()) {
        const Value* cur = work.back();
        work.pop_back();
        if (!cur || !seen.insert(cur).second) continue;
        if (seen.size() > kWalkBudget) return false;
        if (cur->is_block_param()) {
            const BasicBlock* bb = cur->defining_block();
            if (!bb) continue;
            const bool at_header = (bb == loop_.header());
            const uint32_t idx = cur->param_index();
            for (BasicBlock* p : bb->predecessors()) {
                if (at_header && loop_.contains(p)) continue;
                Instruction* term = p ? p->terminator() : nullptr;
                if (!term) continue;
                for_each_edge(*term, [&](BranchTarget& t) {
                    if (t.block == bb && idx < t.args.size()) work.push_back(t.args[idx]);
                });
            }
            continue;
        }
        if (!cur->is_instruction()) continue;
        const Instruction* def = cur->defining_instruction();
        if (!def) continue;
        if (stop_at_invariant_loads && def->opcode() == Opcode::load &&
            (!def->parent() || !loop_.contains(def->parent()) || def->parent() == preheader_)) {
            continue;
        }
        if (def->opcode() == Opcode::bitcast_i64_tagged) {
            roots.push_back(def->operand(0));
            if (!past_roots) {
                // The same object under its other names: what a block
                // parameter was handed.
                std::vector<const Value*> names{def->operand(0)};
                while (!names.empty()) {
                    const Value* name = names.back();
                    names.pop_back();
                    if (!name || !name->is_block_param() || !seen.insert(name).second) continue;
                    if (seen.size() > kWalkBudget) return false;
                    const BasicBlock* bb = name->defining_block();
                    if (!bb) continue;
                    const uint32_t idx = name->param_index();
                    for (BasicBlock* p : bb->predecessors()) {
                        Instruction* term = p ? p->terminator() : nullptr;
                        if (!term) continue;
                        for_each_edge(*term, [&](BranchTarget& t) {
                            if (t.block == bb && idx < t.args.size()) {
                                roots.push_back(t.args[idx]);
                                names.push_back(t.args[idx]);
                            }
                        });
                    }
                }
                continue;
            }
        }
        for (const Value* op : def->operands()) work.push_back(op);
    }
    return true;
}

bool Licm::tested_before(const Instruction* load) {
    std::vector<const Value*> mine;
    for (const Value* op : load->operands()) {
        if (!roots_of(op, mine, /*past_roots=*/false)) return true;
    }
    if (mine.empty()) return false;
    std::sort(mine.begin(), mine.end());
    const bool non_trapping = load->non_trapping_load();
    auto& cache = non_trapping ? test_roots_inloop_ : test_roots_;
    auto& overflow = non_trapping ? test_overflow_inloop_ : test_overflow_;
    auto depends = [&](const Instruction* test) {
        auto it = cache.find(test);
        if (it == cache.end()) {
            std::vector<const Value*> roots;
            bool ok = true;
            for (const Value* op : test->operands()) {
                ok = ok && roots_of(op, roots, /*past_roots=*/true, non_trapping);
            }
            if (!ok) overflow.insert(test);
            it = cache.emplace(test, std::move(roots)).first;
        }
        if (overflow.count(test)) return true;
        for (const Value* r : it->second) {
            if (std::binary_search(mine.begin(), mine.end(), r)) return true;
        }
        return false;
    };
    // The blocks an iteration can pass before it reaches the load's.
    const BasicBlock* home = load->parent();
    auto found = before_.find(home);
    if (found == before_.end()) {
        std::unordered_set<const BasicBlock*> reach;
        std::vector<const BasicBlock*> work;
        if (home != loop_.header()) {
            for (const BasicBlock* p : home->predecessors()) work.push_back(p);
        }
        while (!work.empty()) {
            const BasicBlock* b = work.back();
            work.pop_back();
            if (!b || !loop_.contains(b) || b == preheader_ || !reach.insert(b).second) continue;
            if (b == loop_.header()) continue;
            for (const BasicBlock* p : b->predecessors()) work.push_back(p);
        }
        found = before_.emplace(home, std::move(reach)).first;
    }
    for (const Instruction* test : tests_) {
        if (found->second.count(test->parent()) && depends(test)) return true;
    }
    for (const Instruction* i = home->head(); i && i != load; i = i->next()) {
        const Opcode op = i->opcode();
        if ((op == Opcode::guard || op == Opcode::br_if || op == Opcode::switch_) && depends(i)) return true;
    }
    return false;
}

bool Licm::address_chain(const Value* v) {
    if (!v || !v->is_instruction() || !sensitive_.clonable(v) || invariant(v)) return false;
    if (const auto it = chain_.find(v); it != chain_.end()) return it->second;
    chain_[v] = false;  // a cycle is impossible outside block parameters
    const Instruction* d = v->defining_instruction();
    bool ok = (d->opcode() == Opcode::bitcast_i64_tagged || is_pure_instruction(d)) && d->produces_value() &&
              sensitive_.clonable(v);
    for (const Value* op : d->operands()) ok = ok && ((invariant(op) && !sensitive_(op)) || address_chain(op));
    return chain_[v] = ok;
}

Value* Licm::copy_chain(Value* v) {
    if (invariant(v)) return v;
    if (const auto it = copies_.find(v); it != copies_.end()) return it->second;
    const Instruction* d = v->defining_instruction();
    std::vector<Value*> ops;
    for (Value* op : d->operands()) ops.push_back(copy_chain(op));
    ir::ValueMap map;
    Instruction* copy = ir::clone_shell(fn_, *d, map);
    for (Value* op : ops) copy->add_operand(op);
    preheader_->insert_before(copy, preheader_->terminator());
    copies_[v] = copy->result();
    return copy->result();
}

bool Licm::base_proven_before_preheader(const Instruction* cur) const {
    if (!cur || cur->opcode() != Opcode::load || !cur->non_trapping_load() || cur->alias_class() == 0 ||
        cur->operand_count() == 0) {
        return false;
    }
    const uint8_t ac = cur->alias_class();
    const Value* base = cur->operand(0);
    auto dominates_preheader = [&](const BasicBlock* load_bb) {
        return load_bb && (load_bb == preheader_ || (!loop_.contains(load_bb) && dom_.dominates(load_bb, loop_.header())));
    };
    auto is_nonzero_mask = [](const Value* op) {
        const Instruction* d = op && op->is_instruction() ? op->defining_instruction() : nullptr;
        return d && (d->opcode() == Opcode::iconst_i64 || d->opcode() == Opcode::iconst_i32) && d->imm_i64() != 0;
    };
    // Case B: payload extracted via `and(load(non_trapping, ac, preheader_or_dom), mask)`,
    // e.g. TypedArray buffer -> ArrayBuffer pointer in view_data.
    if (base && base->is_instruction()) {
        const Instruction* def = base->defining_instruction();
        if (def && def->opcode() == Opcode::and_ && def->operand_count() == 2) {
            const Instruction* prior = nullptr;
            if (is_nonzero_mask(def->operand(1)) && def->operand(0) && def->operand(0)->is_instruction()) {
                prior = def->operand(0)->defining_instruction();
            } else if (is_nonzero_mask(def->operand(0)) && def->operand(1) && def->operand(1)->is_instruction()) {
                prior = def->operand(1)->defining_instruction();
            }
            if (prior && prior->opcode() == Opcode::load && prior->non_trapping_load() &&
                prior->alias_class() == ac && dominates_preheader(prior->parent())) {
                return true;
            }
        }
    }
    // Case A: base unwraps to the same root as an already-executed non_trapping_load
    // with the same alias class in the preheader or along its dominator chain.
    auto strip_ptr_masks = [](const Value* v) {
        for (int depth = 0; v && depth < 6; ++depth) {
            if (!v->is_instruction()) break;
            const Instruction* def = v->defining_instruction();
            if (!def) break;
            if (def->opcode() == Opcode::bitcast_i64_tagged && def->operand_count() == 1) {
                v = def->operand(0);
                continue;
            }
            if (def->operand_count() != 2) break;
            if (def->opcode() != Opcode::and_ && def->opcode() != Opcode::xor_) break;
            auto is_const = [](const Value* op) {
                const Instruction* d = op && op->is_instruction() ? op->defining_instruction() : nullptr;
                return d && (d->opcode() == Opcode::iconst_i64 || d->opcode() == Opcode::iconst_i32);
            };
            if (is_const(def->operand(1))) v = def->operand(0);
            else if (is_const(def->operand(0))) v = def->operand(1);
            else break;
        }
        return v;
    };
    const Value* target_root = strip_ptr_masks(base);
    auto block_proves_base = [&](const BasicBlock* blk) {
        if (!blk) return false;
        for (const Instruction* prior : *blk) {
            if (prior->opcode() == Opcode::load && prior->non_trapping_load() && prior->alias_class() == ac &&
                prior->operand_count() > 0 && strip_ptr_masks(prior->operand(0)) == target_root) {
                return true;
            }
        }
        return false;
    };
    if (block_proves_base(preheader_)) return true;
    for (const BasicBlock* d = dom_.immediate_dominator(loop_.header()); d; d = dom_.immediate_dominator(d)) {
        if (d == preheader_) continue;
        if (block_proves_base(d)) return true;
    }
    return false;
}

bool Licm::hoistable(BasicBlock* bb, Instruction* cur, bool behind_tests) {
    const bool is_load = cur->opcode() == Opcode::load;
    const bool is_untag = cur->opcode() == Opcode::bitcast_i64_tagged;
    if (!cur->produces_value() || !(is_load || is_untag || is_pure_instruction(cur))) return false;
    const bool gc_sensitive = sensitive_(cur->result());
    // Only what copies of instructions compute again moves (gc_remat.hpp).
    if (gc_sensitive && !sensitive_.clonable(cur->result())) return false;
    // An address made of invariant tagged values stays: it costs a register
    // across the loop and little to compute, and a load through it, or a
    // value made of it that is no address, moves with a copy of it.
    if (!is_load && address_chain(cur->result())) return false;
    for (Value* op : cur->operands()) {
        if (!invariant(op) && !((is_load || !gc_sensitive) && address_chain(op))) return false;
    }
    bool proven_before = false;
    if (is_load) {
        if (is_derived_gcref(cur->result()) || cur->checked_load()) return false;
        const Value* base = cur->operand(0);
        bool dominates_latches = (bb == loop_.header()) || !loop_.latches().empty();
        if (bb != loop_.header()) {
            for (BasicBlock* latch : loop_.latches()) {
                if (!latch || !dom_.dominates(bb, latch)) {
                    dominates_latches = false;
                    break;
                }
            }
        }
        proven_before = base_proven_before_preheader(cur);
        if (!dominates_latches && !proven_before) return false;
        // A compare of the base before the load: a null test it may stand
        // behind.
        auto compared = [&](const BasicBlock* check_bb, const Instruction* stop_at) {
            for (const Instruction* inst : *check_bb) {
                if (inst == stop_at) break;
                if ((inst->opcode() == Opcode::eq || inst->opcode() == Opcode::ne) &&
                    (inst->operand(0) == base || inst->operand(1) == base)) {
                    return true;
                }
            }
            return false;
        };
        if (!proven_before && ((bb != loop_.header() && compared(loop_.header(), nullptr)) || compared(bb, cur))) {
            return false;
        }
    }
    // A load through an address made of a tagged value's bits, whatever it
    // reads (a kind, a length, an address).
    const bool tagged_address = is_load && sensitive_(cur->operand(0));
    if (is_load || gc_sensitive) {
        scan();
        if (tagged_address && !behind_tests && !proven_before && tested_before(cur)) return false;
        if (clobbered(cur, is_load)) return false;
    }
    return true;
}

bool Licm::try_hoist(BasicBlock* bb, Instruction* cur, bool behind_tests) {
    if (!hoistable(bb, cur, behind_tests)) return false;
    Instruction* ph_term = preheader_->terminator();
    const bool is_load = cur->opcode() == Opcode::load;
    if (is_load) {
        // The same load in the preheader, or above it when nothing between
        // writes what it reads, answers for it.
        if (!aa_) aa_.emplace(fn_);
        auto find_existing = [&](Instruction* from_inst) -> Value* {
            for (Instruction* p = from_inst; p != nullptr; p = p->prev()) {
                if (p->opcode() == Opcode::load && p->operand(0) == cur->operand(0) && p->offset() == cur->offset() &&
                    p->memory_type() == cur->memory_type() && p->type() == cur->type()) {
                    return p->result();
                }
                if (aa_->can_clobber(p, cur)) return nullptr;
            }
            return nullptr;
        };
        Value* existing = find_existing(ph_term->prev());
        if (!existing && preheader_->predecessors().size() == 1) {
            BasicBlock* ppred = preheader_->predecessors()[0];
            bool ph_clobbers = false;
            for (Instruction* p = ph_term->prev(); p != nullptr; p = p->prev()) {
                if (aa_->can_clobber(p, cur)) {
                    ph_clobbers = true;
                    break;
                }
            }
            if (!ph_clobbers && ppred && ppred->terminator()) existing = find_existing(ppred->terminator()->prev());
        }
        if (existing) {
            fn_.retarget_guard_elim_witness(cur->result(), existing);
            replace_all_uses(fn_, cur->result(), existing);
            bb->remove_instruction(cur);
            return true;
        }
    }
    for (size_t i = 0; i < cur->operand_count(); ++i) {
        Value* op = cur->operand(i);
        if (!invariant(op)) cur->set_operand(i, copy_chain(op));
    }
    bb->remove_instruction(cur);
    preheader_->insert_before(cur, ph_term);
    // What it made invariant may complete a chain found broken before.
    chain_.clear();
    if (is_load) {
        test_roots_inloop_.clear();
        test_overflow_inloop_.clear();
    }
    return true;
}

bool Licm::reads_only(const Instruction* inst) const {
    if (!inst || !inst->produces_value() || inst->is_call()) return false;
    switch (inst->opcode()) {
        case Opcode::load:
        case Opcode::load_indexed:
        case Opcode::bitcast_i64_tagged:
            return true;
        // An address made of a tagged value's bits: is_pure_instruction
        // refuses it for where a merged copy might be kept, not for what
        // computing it does.
        case Opcode::add:
        case Opcode::sub:
        case Opcode::and_:
        case Opcode::or_:
        case Opcode::xor_:
        case Opcode::shl:
        case Opcode::lshr:
        case Opcode::select:
            return true;
        default:
            return is_pure_instruction(inst);
    }
}

bool Licm::first_computable(const Value* v) {
    if (!v) return false;
    if (invariant(v)) return true;
    if (const auto it = first_ok_.find(v); it != first_ok_.end()) return it->second;
    first_ok_[v] = false;
    bool ok = false;
    if (v->is_block_param()) {
        ok = v->defining_block() == loop_.header() && v->param_index() < entry_edge_->args.size() &&
             entry_edge_->args[v->param_index()] != nullptr;
    } else if (const Instruction* d = v->is_instruction() ? v->defining_instruction() : nullptr) {
        ok = d->parent() == loop_.header() && reads_only(d);
        for (const Value* op : d->operands()) ok = ok && first_computable(op);
    }
    return first_ok_[v] = ok;
}

Value* Licm::first_value(Value* v) {
    if (invariant(v)) return v;
    if (const auto it = first_.find(v); it != first_.end()) return it->second;
    if (v->is_block_param()) return first_[v] = entry_edge_->args[v->param_index()];
    const Instruction* d = v->defining_instruction();
    std::vector<Value*> ops;
    for (Value* op : d->operands()) ops.push_back(first_value(op));
    ir::ValueMap map;
    Instruction* copy = ir::clone_shell(fn_, *d, map);
    for (Value* op : ops) copy->add_operand(op);
    preheader_->insert_before(copy, preheader_->terminator());
    return first_[v] = copy->result();
}

bool Licm::peel_header_guard() {
    BasicBlock* header = loop_.header();
    Instruction* ph_term = preheader_->terminator();
    if (!header || !ph_term) return false;
    entry_edge_ = nullptr;
    size_t edges = 0;
    for_each_edge(*ph_term, [&](BranchTarget& t) {
        if (t.block == header) {
            entry_edge_ = &t;
            ++edges;
        }
    });
    if (edges != 1) return false;
    // A guard a pass folded to a constant tests nothing and stays where its
    // certificate says it stood.
    auto constant = [](const Instruction* g) {
        const Instruction* d = g->operand(0)->is_instruction() ? g->operand(0)->defining_instruction() : nullptr;
        return d && (d->opcode() == Opcode::iconst_i32 || d->opcode() == Opcode::iconst_i64);
    };
    // The first guard of a value the loop does not compute, or the first
    // load only the tests above it keep in the loop, and whether every guard
    // down to it can be made of first-iteration values.
    Instruction* target = nullptr;
    for (Instruction* i = header->head(); i && !target; i = i->next()) {
        if (i->opcode() != Opcode::guard) {
            if (!reads_only(i)) return false;
            if (i->opcode() == Opcode::load && hoistable(header, i, /*behind_tests=*/true)) target = i;
            continue;
        }
        if (constant(i)) continue;
        if (!first_computable(i->operand(0))) return false;
        for (const Value* sv : i->state_map()) {
            if (!first_computable(sv)) return false;
        }
        if (invariant(i->operand(0))) target = i;
    }
    if (!target) return false;
    for (Instruction* i = header->head();; i = i->next()) {
        if (i->opcode() == Opcode::guard && !constant(i) && peeled_.insert(i).second) {
            Value* cond = first_value(i->operand(0));
            std::vector<Value*> state;
            for (Value* sv : i->state_map()) state.push_back(first_value(sv));
            ir::ValueMap map;
            Instruction* copy = ir::clone_shell(fn_, *i, map);
            copy->add_operand(cond);
            for (Value* sv : state) copy->add_state_value(sv);
            preheader_->insert_before(copy, preheader_->terminator());
        }
        if (i == target) break;
    }
    // The load goes below the copies of the guards it stood below.
    if (target->opcode() == Opcode::load) return try_hoist(header, target, /*behind_tests=*/true);
    tests_.erase(std::remove(tests_.begin(), tests_.end(), target), tests_.end());
    test_roots_.erase(target);
    test_overflow_.erase(target);
    test_roots_inloop_.erase(target);
    test_overflow_inloop_.erase(target);
    peeled_.erase(target);
    header->remove_instruction(target);
    return true;
}

bool Licm::run() {
    if (!preheader_->terminator()) return false;
    bool any = false;
    for (bool round = true; round;) {
        round = false;
        for (BasicBlock* bb : loop_.blocks()) {
            if (!bb || bb == preheader_) continue;
            for (Instruction* cur = bb->head(); cur;) {
                Instruction* next = cur->next();
                if (try_hoist(bb, cur)) round = any = true;
                cur = next;
            }
        }
        if (!round && peel_header_guard()) round = any = true;
    }
    return any;
}

bool licm_loop(Function& fn, LoopInfo& loop, const DominatorTree& dom, GcSensitive& sensitive) {
    BasicBlock* preheader = loop.preheader();
    if (!preheader) preheader = LoopAnalysis::ensure_preheader(fn, loop);
    if (!preheader) return false;
    return Licm(fn, loop, dom, preheader, sensitive).run();
}

} // namespace

bool hoist_loop_invariants(Function& fn) {
    if (!fn.entry_block()) return false;
    if (fn.blocks().size() == 1 && fn.blocks()[0] == fn.entry_block()) {
        BasicBlock* entry = fn.entry_block();
        bool self_loop = false;
        entry->for_each_successor([&](BasicBlock* s) {
            if (s == entry) self_loop = true;
        });
        if (!self_loop) return false;
    }
    fn.rebuild_cfg_predecessors();
    DominatorTree dom(fn);
    LoopAnalysis loops(fn, dom);
    const auto& post_order = loops.post_order_loops();
    if (post_order.empty()) return false;
    GcSensitive sensitive(fn);
    bool changed = false;
    for (LoopInfo* loop : post_order) {
        if (loop) changed |= licm_loop(fn, *loop, dom, sensitive);
    }
    if (changed) fn.rebuild_cfg_predecessors();
    return changed;
}

} // namespace brass
