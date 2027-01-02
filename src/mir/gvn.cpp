#include <brass/mir/gvn.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/alias_analysis.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/memory_ssa.hpp>
#include "gvn_table.hpp"
#include "gvn_gc_free.hpp"
#include <brass/mir/dense_id_map.hpp>
#include <optional>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>

namespace brass {

namespace {

bool is_bool_i32(const Value* v, int depth = 0) {
    if (!v || !v->type().is_i32() || !v->is_instruction() || depth > 4) return false;
    const Instruction* def = v->defining_instruction();
    if (!def) return false;
    const Opcode op = def->opcode();
    if (is_comparison(op) || op == Opcode::sadd_overflow || op == Opcode::ssub_overflow ||
        op == Opcode::smul_overflow || op == Opcode::uadd_overflow || op == Opcode::usub_overflow) {
        return true;
    }
    if (op == Opcode::and_ && def->operand_count() == 2) {
        for (size_t i = 0; i < 2; ++i) {
            const Value* o = def->operand(i);
            const Instruction* od = (o && o->is_instruction()) ? o->defining_instruction() : nullptr;
            if (od && od->opcode() == Opcode::iconst_i32 && od->imm_i32() == 1) return true;
        }
        return is_bool_i32(def->operand(0), depth + 1) && is_bool_i32(def->operand(1), depth + 1);
    }
    if (op == Opcode::or_ && def->operand_count() == 2) {
        return is_bool_i32(def->operand(0), depth + 1) && is_bool_i32(def->operand(1), depth + 1);
    }
    return false;
}

void apply_substitutions(Function& fn, const DenseIdMap<Value, Value*>& subst_map) {
    if (subst_map.empty()) return;

    auto resolve = [&](Value* v) -> Value* {
        if (!v) return nullptr;
        Value* const* found = subst_map.find(v);
        if (!found) return v;
        Value* root = *found;
        size_t depth = 0;
        while (root && depth++ < 100) {
            Value* const* next = subst_map.find(root);
            if (!next) break;
            root = *next;
        }
        return root;
    };

    for (BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (Instruction* inst : *bb) {
            if (!inst) continue;
            for (size_t i = 0; i < inst->operand_count(); ++i) {
                Value* op = inst->operand(i);
                Value* r = resolve(op);
                if (r != op) {
                    inst->set_operand(i, r);
                }
            }
            if (!inst->has_extra()) continue;
            for (size_t i = 0; i < inst->state_map().size(); ++i) {
                Value* op = inst->state_map()[i];
                Value* r = resolve(op);
                if (r != op) {
                    inst->state_map()[i] = r;
                }
            }
            const Opcode iop = inst->opcode();
            if (!is_terminator(iop)) continue;
            auto remap_args = [&](std::vector<Value*>& args) {
                for (Value*& op : args) {
                    Value* r = resolve(op);
                    if (r != op) op = r;
                }
            };
            if (iop == Opcode::br) {
                remap_args(inst->branch_target().args);
            } else if (iop == Opcode::br_if || iop == Opcode::invoke) {
                remap_args(inst->true_target().args);
                remap_args(inst->false_target().args);
            } else if (iop == Opcode::switch_) {
                remap_args(inst->default_target().args);
                for (auto& sc : inst->switch_cases()) remap_args(sc.target.args);
            }
        }
    }
}

struct PendingStore {
    Instruction* inst = nullptr;
    const Value* base = nullptr;
    int32_t offset = 0;
    Type memory_type = Type::void_type();
};

bool run_dse_pass(Function& fn, const AliasAnalysis& aa, GvnStats* stats) {
    bool changed = false;
    std::vector<Instruction*> dead_instructions;

    // Track surviving pending stores at block entry for single-predecessor blocks
    DenseIdMap<BasicBlock, std::vector<PendingStore>> block_entry_stores(fn.current_next_block_id());

    // Process blocks in reverse order
    const auto& blocks = fn.blocks();
    for (auto r_it = blocks.rbegin(); r_it != blocks.rend(); ++r_it) {
        BasicBlock* bb = *r_it;
        if (!bb) continue;

        std::vector<PendingStore> pending;

        // If this block has a single successor and the successor is a single-predecessor block,
        // inherit the surviving stores from the top of the successor
        BasicBlock* only_succ = nullptr;
        size_t succ_count = 0;
        bb->for_each_successor([&](BasicBlock* s) {
            only_succ = s;
            ++succ_count;
        });
        if (succ_count == 1 && only_succ && only_succ->predecessors().size() == 1) {
            if (auto* found = block_entry_stores.find(only_succ)) {
                pending = *found;
            }
        }

        Instruction* cur = bb->tail();
        while (cur) {
            Instruction* prev = cur->prev();
            Opcode op = cur->opcode();

            if (op == Opcode::store || op == Opcode::vstore) {
                const Value* base = cur->operand(0);
                int32_t off = cur->offset();
                Type mtype = cur->memory_type();

                bool is_dead = false;
                for (const auto& ps : pending) {
                    if (ps.memory_type == mtype &&
                        aa.alias(base, off, mtype, ps.base, ps.offset, ps.memory_type) == AliasResult::MustAlias) {
                        is_dead = true;
                        break;
                    }
                }

                if (is_dead) {
                    dead_instructions.push_back(cur);
                    if (stats) stats->dead_stores_eliminated++;
                    changed = true;
                } else {
                    // Remove any pending store that could be clobbered / partially overwritten
                    for (size_t i = 0; i < pending.size(); ) {
                        if (aa.alias(base, off, mtype, pending[i].base, pending[i].offset, pending[i].memory_type) != AliasResult::NoAlias) {
                            pending[i] = pending.back();
                            pending.pop_back();
                        } else {
                            ++i;
                        }
                    }
                    pending.push_back({cur, base, off, mtype});
                }
            } else if (op == Opcode::store_indexed) {
                for (size_t i = 0; i < pending.size(); ) {
                    if (aa.can_clobber(cur, pending[i].inst)) {
                        pending[i] = pending.back();
                        pending.pop_back();
                    } else {
                        ++i;
                    }
                }
            } else if (op == Opcode::load || op == Opcode::load_indexed || op == Opcode::vload || is_call(op)) {
                for (size_t i = 0; i < pending.size(); ) {
                    if (aa.can_clobber(pending[i].inst, cur)) {
                        pending[i] = pending.back();
                        pending.pop_back();
                    } else {
                        ++i;
                    }
                }
            } else if (op == Opcode::guard || op == Opcode::throw_ ||
                       op == Opcode::resume_point || is_coro_op(op) || is_atomic(op) || op == Opcode::resume) {
                pending.clear();
            } else if (op == Opcode::ret || op == Opcode::safepoint) {
                for (size_t i = 0; i < pending.size(); ) {
                    int64_t dummy = 0;
                    const Value* b = aa.get_underlying_base(pending[i].base, dummy);
                    if (!aa.is_non_escaping(b)) {
                        pending[i] = pending.back();
                        pending.pop_back();
                    } else {
                        ++i;
                    }
                }
            }
            cur = prev;
        }

        if (!pending.empty() && bb->predecessors().size() == 1) {
            block_entry_stores[bb] = std::move(pending);
        }
    }

    // Remove dead store instructions
    for (Instruction* dead_inst : dead_instructions) {
        if (dead_inst && dead_inst->parent()) {
            dead_inst->parent()->remove_instruction(dead_inst);
        }
    }

    return changed;
}

} // namespace

bool gvn_function(Function& fn) {
    GvnOptions opts;
    return gvn_function(fn, opts);
}

bool gvn_function(Function& fn, const GvnOptions& options) {
    if (fn.name().starts_with("__wrapper_")) return false;
    fn.rebuild_cfg_predecessors();
    DominatorTree dom(fn);
    const BasicBlock* entry = fn.entry_block();
    if (!entry || !dom.is_reachable(entry)) return false;

    std::unordered_set<const BasicBlock*> resumed_at;
    if (!fn.resume_points().empty()) {
        for (const auto& [id, target] : fn.resume_points()) resumed_at.insert(target);
    }

    bool any_changed = false;

    // Reusable per-iteration scratch structures.
    GvnTable table;
    std::vector<Instruction*> to_remove;
    DenseIdMap<Value, Value*> subst_map(fn.current_next_value_id());
    std::vector<std::pair<const Value*, Instruction*>> tagged_reads;
    std::vector<size_t> tagged_scopes;
    struct FactUndo {
        const Value* val;
        bool had_prev;
        int32_t prev;
    };
    DenseIdMap<Value, int32_t> active_facts(fn.current_next_value_id());
    std::vector<FactUndo> fact_undos;
    std::vector<size_t> fact_scopes;

    // Check once whether the function contains any MIR loads or stores that
    // RLE / DSE can act on (GPU shaders mostly use descriptor intrinsics).
    bool has_loads = false;
    bool has_stores = false;
    if (options.enable_rle || options.enable_dse) {
        for (const BasicBlock* bb : fn.blocks()) {
            if (!bb) continue;
            for (const Instruction* inst : *bb) {
                if (!inst) continue;
                const Opcode op = inst->opcode();
                if (op == Opcode::load || op == Opcode::vload) has_loads = true;
                else if (op == Opcode::store || op == Opcode::vstore) has_stores = true;
            }
            if (has_loads && has_stores) break;
        }
    }

    // Run GVN up to 3 fixed-point iterations (CFG and DominatorTree are invariant).
    for (size_t iter = 0; iter < 3; ++iter) {
        bool iter_changed = false;
        const bool run_rle = options.enable_rle && has_loads;
        const bool run_dse = options.enable_dse && has_stores;

        std::optional<AliasAnalysis> aa_opt;
        std::optional<MemorySSA> mssa_opt;
        if (run_rle || run_dse) {
            aa_opt.emplace(fn);
            if (run_rle) {
                mssa_opt.emplace(fn, dom, *aa_opt);
                mssa_opt->optimize_all_uses();
            }
        }
        table.clear();
        to_remove.clear();
        subst_map.clear();
        subst_map.reserve(fn.current_next_value_id());
        // Lazy GcFreePaths: only constructed if the function contains tagged bitcasts.
        std::optional<GcFreePaths> gc_free;
        auto get_gc_free = [&]() -> GcFreePaths& {
            if (!gc_free) gc_free.emplace(fn, dom);
            return *gc_free;
        };
        tagged_reads.clear();
        tagged_scopes.clear();
        active_facts.clear();
        active_facts.reserve(fn.current_next_value_id());
        fact_undos.clear();
        fact_scopes.clear();
        size_t active_fact_count = 0;
        auto push_fact = [&](const Value* v, int32_t imm) {
            if (int32_t* cur = active_facts.find(v)) {
                fact_undos.push_back({v, true, *cur});
                *cur = imm;
            } else {
                fact_undos.push_back({v, false, 0});
                active_facts.insert(v, imm);
                ++active_fact_count;
            }
        };

        auto resolve = [&](Value* v) -> Value* {
            if (!v) return nullptr;
            Value** found = subst_map.find(v);
            if (!found) return v;
            Value* root = *found;
            size_t depth = 0;
            while (root && depth++ < 100) {
                Value** next = subst_map.find(root);
                if (!next) break;
                root = *next;
            }
            *found = root;
            return root;
        };

        auto visit_block = [&](const BasicBlock* bb) -> void {
            table.enter_scope();
            tagged_scopes.push_back(tagged_reads.size());
            fact_scopes.push_back(fact_undos.size());
            if (bb->predecessors().size() == 1 && bb->predecessors()[0] &&
                (resumed_at.empty() || !resumed_at.count(bb))) {
                const Instruction* term = bb->predecessors()[0]->terminator();
                if (term && term->opcode() == Opcode::br_if && term->operand(0) &&
                    term->operand(0)->type().is_i32() && term->operand(0)->is_instruction() &&
                    term->operand(0)->defining_instruction()->opcode() != Opcode::iconst_i32 &&
                    term->true_target().block != term->false_target().block) {
                    if (term->true_target().block == bb) push_fact(term->operand(0), 1);
                    if (term->false_target().block == bb) push_fact(term->operand(0), 0);
                }
            }

            Instruction* cur = const_cast<BasicBlock*>(bb)->head();
            while (cur) {
                Instruction* next = cur->next();
                Opcode op = cur->opcode();

                // Canonicalize operands of cur
                for (size_t i = 0; i < cur->operand_count(); ++i) {
                    Value* op_val = cur->operand(i);
                    Value* r = resolve(op_val);
                    if (r != op_val) {
                        cur->set_operand(i, r);
                    }
                    if (active_fact_count > 0 && r) {
                        if (const int32_t* imm = active_facts.find(r)) {
                            Builder b(*fn.parent());
                            b.position_before(cur);
                            cur->set_operand(i, b.build_iconst_i32(*imm));
                            iter_changed = true;
                        }
                    }
                }
                if (cur->has_extra() && is_terminator(op)) {
                    auto apply_facts_to_args = [&](std::vector<Value*>& args) {
                        for (Value*& arg : args) {
                            Value* r = resolve(arg);
                            if (r != arg) arg = r;
                            if (active_fact_count > 0 && r) {
                                if (const int32_t* imm = active_facts.find(r)) {
                                    if (*imm == 0 || is_bool_i32(r)) {
                                        Builder b(*fn.parent());
                                        b.position_before(cur);
                                        arg = b.build_iconst_i32(*imm);
                                        iter_changed = true;
                                    }
                                }
                            }
                        }
                    };
                    if (op == Opcode::br) {
                        apply_facts_to_args(cur->branch_target().args);
                    } else if (op == Opcode::br_if || op == Opcode::invoke) {
                        apply_facts_to_args(cur->true_target().args);
                        apply_facts_to_args(cur->false_target().args);
                    } else if (op == Opcode::switch_) {
                        apply_facts_to_args(cur->branch_target().args);
                        for (auto& sc : cur->switch_cases()) {
                            apply_facts_to_args(sc.target.args);
                        }
                    }
                    if (op == Opcode::br_if && cur->operand_count() >= 1 && cur->operand(0) &&
                        cur->operand(0)->type().is_i32()) {
                        Value* cond = resolve(cur->operand(0));
                        if (cond && cond->is_instruction() &&
                            cond->defining_instruction()->opcode() != Opcode::iconst_i32) {
                            auto replace_self = [&](std::vector<Value*>& args, int32_t imm) {
                                for (Value*& arg : args) {
                                    if (resolve(arg) != cond) continue;
                                    Builder b(*fn.parent());
                                    b.position_before(cur);
                                    arg = b.build_iconst_i32(imm);
                                    iter_changed = true;
                                }
                            };
                            replace_self(cur->false_target().args, 0);
                            if (is_bool_i32(cond)) replace_self(cur->true_target().args, 1);
                        }
                    }
                }

                // Past a guard its condition held: what follows in this
                // block and below it reads the constant, as past a branch.
                // Not past a guard a lower tier resumes from inside this
                // function: the branch behind it is that tier's way to the
                // resume block, which no edge would reach once it folded.
                if (op == Opcode::guard && !fn.get_resume_target(cur->resume_id()) &&
                    cur->operand_count() >= 1 && cur->operand(0) &&
                    cur->operand(0)->type().is_i32() && cur->operand(0)->is_instruction() &&
                    cur->operand(0)->defining_instruction()->opcode() != Opcode::iconst_i32) {
                    push_fact(cur->operand(0), 1);
                    cur = next;
                    continue;
                }

                // 0. A re-read of a tagged value's bits with no GC point since
                // the read in scope: the same bits.
                if (options.enable_cse && op == Opcode::bitcast_i64_tagged && cur->operand_count() == 1) {
                    const Value* src = cur->operand(0);
                    // The bits a tagged value was made from, read back with
                    // no GC point since it was made: those bits.
                    if (Instruction* made = src->is_instruction() ? src->defining_instruction() : nullptr;
                        made && made->opcode() == Opcode::bitcast_tagged_i64 && made->operand_count() == 1 &&
                        get_gc_free().between(made, cur)) {
                        subst_map[cur->result()] = resolve(made->operand(0));
                        to_remove.push_back(cur);
                        if (options.stats) options.stats->expressions_eliminated++;
                        iter_changed = true;
                        cur = next;
                        continue;
                    }
                    Instruction* leader = nullptr;
                    for (auto it = tagged_reads.rbegin(); it != tagged_reads.rend(); ++it) {
                        if (it->first == src) {
                            leader = it->second;
                            break;
                        }
                    }
                    if (leader && get_gc_free().between(leader, cur)) {
                        subst_map[cur->result()] = resolve(leader->result());
                        to_remove.push_back(cur);
                        if (options.stats) options.stats->expressions_eliminated++;
                        iter_changed = true;
                        cur = next;
                        continue;
                    }
                    tagged_reads.emplace_back(src, cur);
                    cur = next;
                    continue;
                }

                // 1. Pure Expression CSE with Commutative Canonicalization
                if (options.enable_cse && is_pure_gvn_op(cur)) {
                    GvnExpression expr = GvnExpression::from_instruction(cur);
                    Value* existing = table.lookup_or_insert_expression(expr, cur->result());
                    if (existing && existing != cur->result()) {
                        Value* leader = resolve(existing);
                        subst_map[cur->result()] = leader;
                        to_remove.push_back(cur);
                        if (options.stats) options.stats->expressions_eliminated++;
                        iter_changed = true;
                        cur = next;
                        continue;
                    }
                }

                // 2. Redundant Load Elimination (RLE)
                if (run_rle && (op == Opcode::load || op == Opcode::vload)) {
                    const AliasAnalysis& aa = *aa_opt;
                    MemorySSA& mssa = *mssa_opt;
                    Value* res_val = cur->result();
                    const Value* base = cur->operand(0);
                    int32_t off = cur->offset();
                    Type mtype = cur->memory_type();

                    MemoryUse* use = mssa.get_memory_use(cur);
                    MemoryAccess* def_acc = use ? use->defining_access() : nullptr;

                    // 2A. Store-to-Load Forwarding
                    bool forwarded = false;
                    if (def_acc && def_acc->is_def()) {
                        Instruction* def_inst = def_acc->origin_instruction();
                        if (def_inst && (def_inst->opcode() == Opcode::store || def_inst->opcode() == Opcode::vstore)) {
                            if (def_inst->parent() == cur->parent() || dom.dominates(def_inst->parent(), cur->parent())) {
                                if (def_inst->memory_type() == mtype &&
                                    def_inst->operand(1)->type() == cur->type() &&
                                    aa.alias(def_inst->operand(0), def_inst->offset(), def_inst->memory_type(),
                                             base, off, mtype) == AliasResult::MustAlias) {
                                    Value* stored_val = resolve(def_inst->operand(1));
                                    subst_map[res_val] = stored_val;
                                    to_remove.push_back(cur);
                                    if (options.stats) options.stats->loads_forwarded++;
                                    iter_changed = true;
                                    forwarded = true;
                                }
                            }
                        }
                    }

                    if (forwarded) {
                        cur = next;
                        continue;
                    }

                    // 2B. Load-to-Load Elimination
                    int64_t dummy = 0;
                    const Value* underlying_base = aa.get_underlying_base(base, dummy);
                    uint32_t mem_id = def_acc ? def_acc->id() : 0;
                    int32_t total_off = off + static_cast<int32_t>(dummy);
                    AvailableLoadKey load_key{ underlying_base ? underlying_base : base, total_off, mtype, mem_id };

                    Value* dominating_load_val = table.lookup_or_insert_load(load_key, res_val);
                    if (dominating_load_val && dominating_load_val != res_val) {
                        dominating_load_val = resolve(dominating_load_val);
                        subst_map[res_val] = dominating_load_val;
                        to_remove.push_back(cur);
                        if (options.stats) options.stats->loads_eliminated++;
                        iter_changed = true;
                        cur = next;
                        continue;
                    }
                }

                cur = next;
            }
        };

        walk_dominator_tree(dom, entry, visit_block, [&](const BasicBlock*) {
            table.exit_scope();
            tagged_reads.resize(tagged_scopes.back());
            tagged_scopes.pop_back();
            const size_t mark = fact_scopes.back();
            fact_scopes.pop_back();
            while (fact_undos.size() > mark) {
                const FactUndo u = fact_undos.back();
                fact_undos.pop_back();
                if (u.had_prev) {
                    active_facts[u.val] = u.prev;
                } else {
                    active_facts.erase(u.val);
                    --active_fact_count;
                }
            }
        });

        for (Instruction* inst : to_remove) {
            if (inst && inst->parent()) {
                // A guard-elimination certificate that named the duplicate
                // names the value that stands for it from here on.
                if (inst->result()) {
                    if (Value* const* rep = subst_map.find(inst->result())) {
                        fn.retarget_guard_elim_witness(inst->result(), resolve(*rep));
                    }
                }
                inst->parent()->remove_instruction(inst);
            }
        }

        if (!subst_map.empty()) {
            apply_substitutions(fn, subst_map);
        }

        // 3. Dead Store Elimination (DSE)
        if (run_dse) {
            iter_changed |= run_dse_pass(fn, *aa_opt, options.stats);
        }

        if (iter_changed) {
            any_changed = true;
        } else {
            break;
        }
    }

    return any_changed;
}

bool gvn_module(Module& mod) {
    GvnOptions opts;
    return gvn_module(mod, opts);
}

bool gvn_module(Module& mod, const GvnOptions& options) {
    bool changed = false;
    for (Function* fn : mod.functions()) {
        if (fn && !fn->name().starts_with("__wrapper_")) {
            changed |= gvn_function(*fn, options);
        }
    }
    return changed;
}


} // namespace brass
