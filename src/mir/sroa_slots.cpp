// Promotion of every plainly used object of a function at once: the objects
// whose pointer is only ever the base of a load or a store. process_candidate
// (sroa_transform.cpp) walks the whole function for each object it promotes,
// which a resume twin of a large function, with a stack slot for each of
// thousands of state values, cannot afford. Here the uses are found in one
// scan and all the fields renamed in one walk of the dominator tree.
#include "sroa_transform.hpp"
#include <brass/mir/uses.hpp>
#include <algorithm>
#include <limits>

namespace brass {

namespace {

constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();

// One load of, store to or (re)making of an object, in block order.
struct Access {
    Instruction* inst = nullptr;
    const BasicBlock* block = nullptr;
    uint32_t field = kNone; // kNone: the allocation, which redefines them all
};

struct Field {
    int32_t offset = 0;
    Type type = Type::void_type();
    bool loaded = false;
    uint32_t var = kNone;
};

struct Candidate {
    Instruction* alloc = nullptr;
    std::vector<Field> fields;
    std::vector<Access> accesses;
    bool rejected = false; // some use rules promotion out
    bool aliased = false;  // passed along an edge: only process_candidate follows it
};

bool has_zero(Type t) {
    return t == Type::i32() || t == Type::i64() || t == Type::f32() || t == Type::f64();
}

bool fields_overlap(std::vector<Field> fields) {
    std::sort(fields.begin(), fields.end(), [](const Field& a, const Field& b) { return a.offset < b.offset; });
    int64_t end = std::numeric_limits<int64_t>::min();
    for (const Field& f : fields) {
        if (f.offset < end) return true;
        end = int64_t{f.offset} + static_cast<int64_t>(std::max<size_t>(1, f.type.size_in_bytes()));
    }
    return false;
}

} // namespace

bool SroaTransformer::promote_plain_objects(const std::vector<const Value*>& candidates,
                                            std::vector<const Value*>& aliased) {
    std::vector<Candidate> objects;
    std::unordered_map<const Value*, uint32_t> index;
    for (const Value* v : candidates) {
        if (!v || !v->is_instruction() || !v->defining_instruction()) continue;
        if (!index.emplace(v, static_cast<uint32_t>(objects.size())).second) continue;
        objects.emplace_back().alloc = v->defining_instruction();
    }
    if (objects.empty()) return false;

    // Every use of every object.
    auto object_of = [&](const Value* v) -> Candidate* {
        auto it = v ? index.find(v) : index.end();
        return it == index.end() ? nullptr : &objects[it->second];
    };
    auto access = [&](Candidate& c, Instruction* inst, const BasicBlock* bb, Type type, bool load) {
        auto it = std::find_if(c.fields.begin(), c.fields.end(),
                               [&](const Field& f) { return f.offset == inst->offset(); });
        if (it == c.fields.end()) {
            if (c.fields.size() >= options_.max_fields_per_object) {
                c.rejected = true;
                return;
            }
            it = c.fields.insert(c.fields.end(), Field{inst->offset(), type, false, kNone});
        } else if (it->type != type) {
            c.rejected = true;
            return;
        }
        it->loaded |= load;
        c.accesses.push_back({inst, bb, static_cast<uint32_t>(it - c.fields.begin())});
    };
    uint32_t block_ids = 0;
    for (const BasicBlock* bb : fn_.blocks()) {
        if (!bb) continue;
        block_ids = std::max(block_ids, bb->id() + 1);
        const bool reachable = dom_->is_reachable(bb);
        for (Instruction* inst = bb->head(); inst; inst = inst->next()) {
            if (Candidate* made = object_of(inst->result())) {
                if (!reachable) made->aliased = true;
                made->accesses.push_back({inst, bb, kNone});
            }
            for (size_t i = 0; i < inst->operand_count(); ++i) {
                Candidate* c = object_of(inst->operand(i));
                if (!c) continue;
                if (!reachable) c->aliased = true;
                // A narrowing store or widening load does not move the whole
                // value through memory, so it cannot become an SSA copy.
                const Type mem = inst->memory_type();
                if (inst->opcode() == Opcode::load && i == 0) {
                    if (!mem.is_void() && mem != inst->type()) c->rejected = true;
                    else access(*c, inst, bb, inst->type(), true);
                } else if (inst->opcode() == Opcode::store && i == 0) {
                    const Value* stored = inst->operand(1);
                    if (!stored || (!mem.is_void() && mem != stored->type())) c->rejected = true;
                    else access(*c, inst, bb, stored->type(), false);
                } else {
                    c->rejected = true;
                }
            }
            if (!inst->has_extra()) continue;
            // Deopt state would need the whole object rematerialized.
            for (const Value* v : inst->state_map()) {
                if (Candidate* c = object_of(v)) c->rejected = true;
            }
            for_each_edge(*inst, [&](const BranchTarget& bt) {
                for (const Value* v : bt.args) {
                    if (Candidate* c = object_of(v)) c->aliased = true;
                }
            });
        }
    }

    // Where each field that is ever read is live, and so where its values
    // meet. As in process_candidate, the allocation kills every field.
    struct Phi {
        uint32_t var;
        Value* param;
    };
    std::vector<Type> var_types;
    std::unordered_map<const BasicBlock*, std::vector<Phi>> phis;
    std::vector<uint32_t> live(block_ids, kNone); // block id -> the last field found live into it
    std::vector<uint32_t> met(block_ids, kNone);
    uint32_t scan = 0; // numbers the fields looked at, promoted or not
    Builder builder(*fn_.parent());
    builder.set_function(&fn_);
    bool any = false;

    for (Candidate& c : objects) {
        if (!c.rejected && c.aliased) aliased.push_back(c.alloc->result());
        if (c.rejected || c.aliased || c.accesses.empty() || fields_overlap(c.fields)) {
            c.rejected = true;
            continue;
        }
        const BasicBlock* alloc_bb = c.alloc->parent();
        std::vector<std::vector<BasicBlock*>> meets(c.fields.size());
        for (uint32_t fi = 0; fi < c.fields.size() && !c.rejected; ++fi) {
            if (!c.fields[fi].loaded) continue;
            const uint32_t mark = scan++;
            // What happens to the field first in each block that touches it.
            std::unordered_map<const BasicBlock*, bool> reads_first;
            std::vector<const BasicBlock*> work;
            std::vector<BasicBlock*> defs;
            const Access* after_alloc = nullptr;
            bool past_alloc = false;
            for (const Access& a : c.accesses) {
                if (a.field != kNone && a.field != fi) continue;
                const bool reads = a.field != kNone && a.inst->opcode() == Opcode::load;
                if (reads_first.emplace(a.block, reads).second && reads) {
                    live[a.block->id()] = mark;
                    work.push_back(a.block);
                }
                if (!reads) defs.push_back(const_cast<BasicBlock*>(a.block));
                if (a.field == kNone) past_alloc = true;
                else if (past_alloc && !after_alloc && a.block == alloc_bb) after_alloc = &a;
            }
            while (!work.empty()) {
                const BasicBlock* b = work.back();
                work.pop_back();
                for (const BasicBlock* p : b->predecessors()) {
                    if (p && live[p->id()] != mark && !reads_first.count(p)) {
                        live[p->id()] = mark;
                        work.push_back(p);
                    }
                }
            }
            // A load that can see the allocation's initial contents needs a
            // zero of the field's type, and only numbers have one.
            if (!has_zero(c.fields[fi].type)) {
                bool sees_zero = after_alloc && after_alloc->inst->opcode() == Opcode::load;
                if (!after_alloc) {
                    for (const BasicBlock* s : alloc_bb->successors()) sees_zero |= s && live[s->id()] == mark;
                }
                if (sees_zero) c.rejected = true;
            }
            for (size_t i = 0; i < defs.size() && !c.rejected; ++i) {
                auto it = df_.find(defs[i]);
                if (it == df_.end()) continue;
                for (BasicBlock* y : it->second) {
                    if (live[y->id()] != mark || met[y->id()] == mark) continue;
                    met[y->id()] = mark;
                    meets[fi].push_back(y);
                    defs.push_back(y);
                }
            }
        }
        if (c.rejected) continue;
        any = true;
        for (uint32_t fi = 0; fi < c.fields.size(); ++fi) {
            Field& f = c.fields[fi];
            if (!f.loaded) continue;
            f.var = static_cast<uint32_t>(var_types.size());
            var_types.push_back(f.type);
            for (BasicBlock* y : meets[fi]) {
                Value* param = builder.create_value(f.type);
                y->add_param(param);
                phis[y].push_back({f.var, param});
                if (stats_) stats_->block_params_created++;
            }
        }
    }
    if (!any) return false;

    // What each load and store does: the field's variable, or kNone for a
    // store nothing reads. Everything in it goes.
    std::unordered_map<const Instruction*, uint32_t> var_of;
    for (const Candidate& c : objects) {
        if (c.rejected) continue;
        for (const Access& a : c.accesses) {
            if (a.field != kNone) var_of.emplace(a.inst, c.fields[a.field].var);
        }
    }

    // Renaming: `now` holds each variable's value at the point the walk is
    // at, and `undo` what to put back when a block's subtree is done. A value
    // recorded is never itself a removed load: a stored value dominates its
    // store, so a load it came from was renamed first and is resolved.
    BasicBlock* entry = fn_.entry_block();
    std::vector<Value*> now(var_types.size(), nullptr);
    std::vector<std::pair<uint32_t, Value*>> undo;
    std::vector<size_t> opened;
    std::unordered_map<const Value*, Value*> replaced;
    auto resolve = [&](Value* v) {
        auto it = v ? replaced.find(v) : replaced.end();
        return it == replaced.end() ? v : it->second;
    };
    auto set = [&](uint32_t var, Value* v) {
        undo.emplace_back(var, now[var]);
        now[var] = v;
    };
    auto feed_edges = [&](const BasicBlock* bb, bool reached) {
        Instruction* term = bb->terminator();
        if (!term) return;
        for_each_edge(*term, [&](BranchTarget& bt) {
            auto it = phis.find(bt.block);
            if (it == phis.end()) return;
            for (const Phi& p : it->second) {
                Value* v = reached ? now[p.var] : nullptr;
                bt.args.push_back(v ? v : get_or_create_zero_constant(builder, entry, var_types[p.var]));
            }
        });
    };
    auto enter = [&](const BasicBlock* bb) {
        opened.push_back(undo.size());
        if (auto it = phis.find(bb); it != phis.end()) {
            for (const Phi& p : it->second) set(p.var, p.param);
        }
        for (Instruction* inst = bb->head(); inst; inst = inst->next()) {
            if (const Candidate* made = object_of(inst->result()); made && !made->rejected) {
                // Every execution starts a fresh, zeroed object.
                for (const Field& f : made->fields) {
                    if (f.var == kNone) continue;
                    set(f.var, has_zero(f.type) ? get_or_create_zero_constant(builder, entry, f.type) : nullptr);
                }
                continue;
            }
            if (inst->opcode() != Opcode::load && inst->opcode() != Opcode::store) continue;
            auto it = var_of.find(inst);
            if (it == var_of.end()) continue;
            if (inst->opcode() == Opcode::store) {
                if (it->second != kNone) set(it->second, resolve(inst->operand(1)));
                continue;
            }
            if (!now[it->second]) set(it->second, get_or_create_zero_constant(builder, entry, inst->type()));
            replaced[inst->result()] = now[it->second];
        }
        feed_edges(bb, true);
    };
    auto leave = [&](const BasicBlock*) {
        for (const size_t to = opened.back(); undo.size() > to; undo.pop_back()) now[undo.back().first] = undo.back().second;
        opened.pop_back();
    };
    walk_dominator_tree(*dom_, entry, enter, leave);
    for (const BasicBlock* bb : fn_.blocks()) {
        if (bb && !dom_->is_reachable(bb)) feed_edges(bb, false);
    }

    // Every use of a removed load reads its field's value, in one pass.
    if (!replaced.empty()) {
        for (BasicBlock* bb : fn_.blocks()) {
            if (!bb) continue;
            for (Instruction* inst : *bb) {
                if (inst) for_each_use_slot(*inst, [&](Value*& v) { v = resolve(v); });
            }
        }
    }
    for (const Candidate& c : objects) {
        if (c.rejected) continue;
        for (const Access& a : c.accesses) {
            if (stats_ && a.field == kNone) stats_->allocations_eliminated++;
            else if (stats_ && a.inst->opcode() == Opcode::load) stats_->loads_eliminated++;
            else if (stats_) stats_->stores_eliminated++;
            a.inst->parent()->remove_instruction(a.inst);
        }
    }
    return true;
}

} // namespace brass
