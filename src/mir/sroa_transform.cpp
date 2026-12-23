#include "sroa_transform.hpp"
#include <brass/mir/uses.hpp>
#include <algorithm>

namespace brass {

namespace {

void for_each_branch_target(Instruction* term, auto&& fn) {
    if (term) for_each_edge(*term, fn);
}

} // namespace

SroaTransformer::SroaTransformer(Function& fn, const SroaOptions& options, SroaStats* stats)
    : fn_(fn), options_(options), stats_(stats) {}

Value* SroaTransformer::get_or_create_zero_constant(Builder& b, BasicBlock* entry, Type type) {
    uint8_t key = static_cast<uint8_t>(type.kind());
    auto it = zero_constants_.find(key);
    if (it != zero_constants_.end()) {
        return it->second;
    }

    Instruction* insert_pos = entry ? entry->head() : nullptr;
    while (insert_pos && brass::is_constant(insert_pos->opcode())) {
        insert_pos = insert_pos->next();
    }
    if (insert_pos) {
        b.position_before(insert_pos);
    } else if (entry) {
        b.position_at_end(entry);
    }

    Value* zero_val = nullptr;
    if (type.kind() == TypeKind::I32) {
        zero_val = b.build_iconst_i32(0);
    } else if (type.kind() == TypeKind::I64) {
        zero_val = b.build_iconst_i64(0);
    } else if (type.kind() == TypeKind::F32) {
        zero_val = b.build_fconst_f32(0.0f);
    } else if (type.kind() == TypeKind::F64) {
        zero_val = b.build_fconst_f64(0.0);
    } else {
        zero_val = b.build_iconst_i64(0);
    }

    zero_constants_[key] = zero_val;
    return zero_val;
}

bool SroaTransformer::run() {
    bool changed = false;
    constexpr size_t max_rounds = 8;

    for (size_t round = 0; round < max_rounds; ++round) {
        fn_.rebuild_cfg_predecessors();
        EscapeAnalysisOptions ea_opts;
        EscapeAnalysis ea(fn_, ea_opts);

        const auto candidates = ea.non_escaping_allocations();
        if (candidates.empty()) {
            break;
        }

        if (!dom_) {
            dom_.emplace(fn_);
            for (BasicBlock* b : fn_.blocks()) {
                if (!b || b->predecessors().size() < 2) continue;
                const BasicBlock* idom_b = dom_->immediate_dominator(b);
                for (BasicBlock* pred : b->predecessors()) {
                    const BasicBlock* runner = pred;
                    while (runner && runner != idom_b && dom_->is_reachable(runner)) {
                        df_[runner].push_back(b);
                        runner = dom_->immediate_dominator(runner);
                    }
                }
            }
        }

        std::vector<const Value*> aliased;
        bool round_changed = promote_plain_objects(candidates, aliased);
        changed |= round_changed;
        for (const Value* alloc_val : aliased) {
            if (process_candidate(alloc_val)) {
                round_changed = true;
                changed = true;
            }
        }

        if (!round_changed) {
            break;
        }
    }

    return changed;
}

bool SroaTransformer::process_candidate(const Value* alloc_val) {
    if (!alloc_val || !alloc_val->is_instruction()) return false;
    Instruction* alloc_inst = alloc_val->defining_instruction();
    if (!alloc_inst) return false;

    // 1. Gather all aliases of alloc_val across block parameters
    std::unordered_set<const Value*> aliases;
    aliases.insert(alloc_val);

    bool alias_changed = true;
    while (alias_changed) {
        alias_changed = false;
        for (const BasicBlock* bb : fn_.blocks()) {
            if (!bb) continue;
            const Instruction* term = bb->terminator();
            if (!term) continue;

            auto check_bt = [&](const BranchTarget& bt) {
                if (!bt.block) return;
                for (size_t i = 0; i < bt.args.size(); ++i) {
                    if (aliases.count(bt.args[i]) > 0 && i < bt.block->param_count()) {
                        const Value* param = bt.block->param(i);
                        if (param && aliases.insert(param).second) {
                            alias_changed = true;
                        }
                    }
                }
            };

            if (term->opcode() == Opcode::br) {
                check_bt(term->branch_target());
            } else if (term->opcode() == Opcode::br_if) {
                check_bt(term->true_target());
                check_bt(term->false_target());
            } else if (term->opcode() == Opcode::switch_) {
                check_bt(term->default_target());
                for (const auto& sc : term->switch_cases()) {
                    check_bt(sc.target);
                }
            }
        }
    }

    // 2. Validate all uses of all aliases and collect fields accessed
    std::map<int32_t, Type> fields;
    std::unordered_set<int32_t> live_offsets;
    std::vector<Instruction*> candidate_loads;
    std::vector<Instruction*> candidate_stores;

    for (const BasicBlock* bb : fn_.blocks()) {
        if (!bb) continue;
        for (Instruction* inst : *bb) {
            if (!inst) continue;
            if (inst == alloc_inst) continue;

            // Check if any alias is used as an operand
            for (size_t i = 0; i < inst->operand_count(); ++i) {
                const Value* op = inst->operand(i);
                if (aliases.count(op) > 0) {
                    // A narrowing store or widening load does not move the
                    // whole value through memory, so it cannot become an SSA copy.
                    const Type mem = inst->memory_type();
                    if (inst->opcode() == Opcode::load && i == 0) {
                        if (!mem.is_void() && mem != inst->type()) return false;
                        candidate_loads.push_back(inst);
                        live_offsets.insert(inst->offset());
                        auto [it, inserted] = fields.insert({inst->offset(), inst->type()});
                        if (!inserted && it->second != inst->type()) {
                            return false; // Conflicting types at same offset
                        }
                    } else if (inst->opcode() == Opcode::store && i == 0) {
                        candidate_stores.push_back(inst);
                        Value* stored_val = inst->operand(1);
                        if (aliases.count(stored_val) > 0) {
                            return false; // Storing aggregate pointer into itself
                        }
                        if (stored_val && !mem.is_void() && mem != stored_val->type()) return false;
                        Type stored_type = stored_val ? stored_val->type() : inst->memory_type();
                        auto [it, inserted] = fields.insert({inst->offset(), stored_type});
                        if (!inserted && it->second != stored_type) {
                            return false; // Conflicting types at same offset
                        }
                    } else {
                        // Any other use of the pointer prevents full SROA
                        return false;
                    }
                }
            }

            // Deopt state would need the whole object rematerialized.
            if (inst->has_extra()) {
                for (const Value* sv : inst->state_map()) {
                    if (aliases.count(sv) > 0) return false;
                }
            }

            // An alias may only flow into an alias parameter, and an alias
            // parameter may only receive an alias: a parameter that is
            // sometimes this object and sometimes another pointer cannot have
            // its field loads replaced by this object's field values.
            bool branch_arg_invalid = false;
            for_each_branch_target(inst, [&](const BranchTarget& bt) {
                if (!bt.block) return;
                for (size_t i = 0; i < bt.args.size(); ++i) {
                    const bool arg_alias = aliases.count(bt.args[i]) > 0;
                    const bool param_alias = i < bt.block->param_count() && aliases.count(bt.block->param(i)) > 0;
                    if (arg_alias != param_alias) branch_arg_invalid = true;
                }
            });
            if (branch_arg_invalid) {
                return false;
            }
        }
    }

    if (fields.size() > options_.max_fields_per_object) {
        return false;
    }

    // Reject promotion if any field byte ranges overlap
    for (auto it1 = fields.begin(); it1 != fields.end(); ++it1) {
        int32_t start1 = it1->first;
        int32_t sz1 = static_cast<int32_t>(std::max<size_t>(1, it1->second.size_in_bytes()));
        int32_t end1 = start1 + sz1;
        for (auto it2 = std::next(it1); it2 != fields.end(); ++it2) {
            int32_t start2 = it2->first;
            int32_t sz2 = static_cast<int32_t>(std::max<size_t>(1, it2->second.size_in_bytes()));
            int32_t end2 = start2 + sz2;
            if (std::max(start1, start2) < std::min(end1, end2)) {
                return false; // Overlapping field ranges
            }
        }
    }

    // 3. If there are no live loads, all stores and the allocation are dead.
    // With alias parameters the general path below also removes their edges.
    if (live_offsets.empty() && aliases.size() == 1) {
        for (Instruction* st : candidate_stores) {
            if (st && st->parent()) {
                st->parent()->remove_instruction(st);
                if (stats_) stats_->stores_eliminated++;
            }
        }
        if (alloc_inst->parent()) {
            alloc_inst->parent()->remove_instruction(alloc_inst);
            if (stats_) stats_->allocations_eliminated++;
        }
        return true;
    }

    // 4. Determine DefBlocks for each live field
    BasicBlock* alloc_bb = alloc_inst->parent();
    std::vector<FieldInfo> sorted_live_fields;
    for (const auto& [off, type] : fields) {
        if (live_offsets.count(off) > 0) {
            sorted_live_fields.push_back({off, type});
        }
    }

    // Field liveness. The allocation itself redefines every field (each
    // execution makes a fresh object), so it kills like a store. A field is
    // live into a block if a load of it is reachable without an intervening
    // store to it or re-execution of the allocation; parameters go only where
    // the field is live, so no edge ever needs a value from a path on which
    // the object does not exist yet.
    enum class Event { None, Load, Kill };
    auto first_event = [&](const Instruction* from, int32_t off) {
        for (const Instruction* cur = from; cur; cur = cur->next()) {
            if (cur == alloc_inst) return Event::Kill;
            if (cur->operand_count() > 0 && aliases.count(cur->operand(0)) && cur->offset() == off) {
                if (cur->opcode() == Opcode::load) return Event::Load;
                if (cur->opcode() == Opcode::store) return Event::Kill;
            }
        }
        return Event::None;
    };
    std::unordered_map<int32_t, std::unordered_set<const BasicBlock*>> live_in;
    auto live_into_any_successor = [&](const BasicBlock* b, int32_t off) {
        for (const BasicBlock* s : b->successors()) {
            if (s && live_in[off].count(s)) return true;
        }
        return false;
    };
    // Each block that touches the object, scanned once: the first event of
    // every field in it. A block absent from the map has none.
    std::unordered_map<const BasicBlock*, std::unordered_map<int32_t, Event>> block_events;
    {
        std::unordered_set<const BasicBlock*> touched{alloc_bb};
        for (const Instruction* ld : candidate_loads) touched.insert(ld->parent());
        for (const Instruction* st : candidate_stores) touched.insert(st->parent());
        for (const BasicBlock* b : touched) {
            auto& events = block_events[b];
            for (const Instruction* cur = b->head(); cur; cur = cur->next()) {
                if (cur == alloc_inst) {
                    for (const auto& field : fields) events.emplace(field.first, Event::Kill);
                } else if (cur->operand_count() > 0 && aliases.count(cur->operand(0))) {
                    if (cur->opcode() == Opcode::load) events.emplace(cur->offset(), Event::Load);
                    else if (cur->opcode() == Opcode::store) events.emplace(cur->offset(), Event::Kill);
                }
            }
        }
    }
    auto block_event = [&](const BasicBlock* b, int32_t off) {
        auto it = block_events.find(b);
        if (it == block_events.end()) return Event::None;
        auto e = it->second.find(off);
        return e == it->second.end() ? Event::None : e->second;
    };
    for (const auto& [off, type] : fields) {
        if (!live_offsets.count(off)) continue;
        // Backward from the blocks whose first event is a load, through the
        // blocks the field passes through untouched.
        auto& live = live_in[off];
        std::vector<const BasicBlock*> work;
        for (const Instruction* ld : candidate_loads) {
            const BasicBlock* b = ld->parent();
            if (ld->offset() == off && block_event(b, off) == Event::Load && live.insert(b).second) work.push_back(b);
        }
        while (!work.empty()) {
            const BasicBlock* b = work.back();
            work.pop_back();
            for (const BasicBlock* p : b->predecessors()) {
                if (p && !live.count(p) && block_event(p, off) == Event::None) {
                    live.insert(p);
                    work.push_back(p);
                }
            }
        }
        // A load that can see the allocation's initial contents needs a zero
        // of the field's type, and MIR has no constant for a null pointer.
        const bool numeric = type == Type::i32() || type == Type::i64() || type == Type::f32() || type == Type::f64();
        if (!numeric) {
            const Event after = first_event(alloc_inst->next(), off);
            if (after == Event::Load || (after == Event::None && live_into_any_successor(alloc_inst->parent(), off))) {
                return false;
            }
        }
    }

    // Compute IDF for each live field
    std::unordered_map<int32_t, std::unordered_set<BasicBlock*>> field_idf;
    for (const FieldInfo& f : sorted_live_fields) {
        std::vector<BasicBlock*> def_blocks;
        def_blocks.push_back(alloc_bb);
        for (Instruction* st : candidate_stores) {
            if (st->offset() == f.offset && st->parent()) {
                def_blocks.push_back(st->parent());
            }
        }

        std::unordered_set<BasicBlock*> idf_set;
        std::vector<BasicBlock*> worklist(def_blocks.begin(), def_blocks.end());
        std::unordered_set<BasicBlock*> in_worklist(def_blocks.begin(), def_blocks.end());

        size_t w_i = 0;
        while (w_i < worklist.size()) {
            BasicBlock* b = worklist[w_i++];
            auto it = df_.find(b);
            if (it != df_.end()) {
                for (BasicBlock* y : it->second) {
                    if (idf_set.insert(y).second) {
                        if (in_worklist.insert(y).second) {
                            worklist.push_back(y);
                        }
                    }
                }
            }
        }
        field_idf[f.offset] = std::move(idf_set);
    }

    // 5. Insert block parameters at merge blocks (IDF) for live fields
    Builder builder(*fn_.parent());
    builder.set_function(&fn_);

    std::unordered_map<BasicBlock*, std::vector<FieldInfo>> fields_for_block;
    std::unordered_map<BasicBlock*, std::unordered_map<int32_t, Value*>> phi_params;

    for (BasicBlock* b : fn_.blocks()) {
        if (!b) continue;
        for (const FieldInfo& f : sorted_live_fields) {
            if (field_idf[f.offset].count(b) > 0 && live_in[f.offset].count(b) > 0) {
                fields_for_block[b].push_back(f);
            }
        }
    }

    for (auto& [b, flist] : fields_for_block) {
        std::sort(flist.begin(), flist.end(), [](const FieldInfo& a, const FieldInfo& b_f) {
            return a.offset < b_f.offset;
        });
        for (const FieldInfo& f : flist) {
            Value* param = builder.create_value(f.type);
            b->add_param(param);
            phi_params[b][f.offset] = param;
            if (stats_) stats_->block_params_created++;
        }
    }

    // 6. Dominator Tree Traversal & SSA Renaming
    std::unordered_set<Instruction*> insts_to_remove;
    BasicBlock* entry_bb = fn_.entry_block();

    // defs_stack.back() is the reaching definitions at the end of the innermost
    // open block; each dominator-tree child starts from a copy of its parent's.
    // A removed load's result -> the field value it read. Values recorded are
    // never themselves removed loads: a stored value dominates its store, so
    // a load of this object it came from was renamed first and is resolved.
    std::unordered_map<const Value*, Value*> replaced;
    auto resolve = [&](Value* v) {
        auto it = v ? replaced.find(v) : replaced.end();
        return it == replaced.end() ? v : it->second;
    };
    std::vector<std::unordered_map<int32_t, Value*>> defs_stack;
    defs_stack.emplace_back();
    auto rename_block = [&](const BasicBlock* cbb) -> void {
        BasicBlock* bb = const_cast<BasicBlock*>(cbb);
        std::unordered_map<int32_t, Value*> current_def = defs_stack.back();

        // Phi parameters at block entry
        auto it_phi = phi_params.find(bb);
        if (it_phi != phi_params.end()) {
            for (const auto& [off, param_val] : it_phi->second) {
                current_def[off] = param_val;
            }
        }

        // Process instructions in bb
        Instruction* cur = bb->head();
        while (cur) {
            Instruction* next = cur->next();

            if (cur == alloc_inst) {
                // Every execution starts a fresh, zeroed object; values from a
                // previous execution (a loop-carried parameter) do not survive.
                for (const FieldInfo& f : sorted_live_fields) {
                    const bool numeric = f.type == Type::i32() || f.type == Type::i64() ||
                                         f.type == Type::f32() || f.type == Type::f64();
                    if (numeric) {
                        current_def[f.offset] = get_or_create_zero_constant(builder, entry_bb, f.type);
                    } else {
                        current_def.erase(f.offset);
                    }
                }
                insts_to_remove.insert(cur);
            } else if (cur->opcode() == Opcode::store && aliases.count(cur->operand(0)) > 0) {
                int32_t off = cur->offset();
                if (live_offsets.count(off) > 0) {
                    current_def[off] = resolve(cur->operand(1));
                }
                insts_to_remove.insert(cur);
                if (stats_) stats_->stores_eliminated++;
            } else if (cur->opcode() == Opcode::load && aliases.count(cur->operand(0)) > 0) {
                int32_t off = cur->offset();
                Value* loaded_val = current_def[off];
                if (!loaded_val) {
                    loaded_val = get_or_create_zero_constant(builder, entry_bb, cur->type());
                    current_def[off] = loaded_val;
                }
                replaced[cur->result()] = loaded_val;
                insts_to_remove.insert(cur);
                if (stats_) stats_->loads_eliminated++;
            }
            cur = next;
        }

        // Update branch arguments to successors
        for (BasicBlock* succ : bb->successors()) {
            if (!succ) continue;
            auto it_f = fields_for_block.find(succ);
            if (it_f == fields_for_block.end() || it_f->second.empty()) continue;

            Instruction* term = bb->terminator();
            if (!term) continue;

            for (const FieldInfo& f : it_f->second) {
                Value* outgoing = current_def[f.offset];
                if (!outgoing) {
                    outgoing = get_or_create_zero_constant(builder, entry_bb, f.type);
                }
                for_each_branch_target(term, [&](BranchTarget& bt) {
                    if (bt.block == succ) {
                        bt.args.push_back(outgoing);
                    }
                });
            }
        }

        defs_stack.push_back(std::move(current_def));
    };

    walk_dominator_tree(*dom_, entry_bb, rename_block, [&](const BasicBlock*) { defs_stack.pop_back(); });

    // Every use of a removed load reads its field's value, in one pass.
    if (!replaced.empty()) {
        for (BasicBlock* bb : fn_.blocks()) {
            if (!bb) continue;
            for (Instruction* inst : *bb) {
                if (inst) for_each_use_slot(*inst, [&](Value*& v) { v = resolve(v); });
            }
        }
    }

    // 7. Remove dead instructions
    for (Instruction* inst : insts_to_remove) {
        if (inst && inst->parent()) {
            inst->parent()->remove_instruction(inst);
        }
    }
    if (stats_) stats_->allocations_eliminated++;

    // 8. Remove dead alias block parameters
    std::unordered_map<BasicBlock*, std::vector<uint32_t>> params_to_remove;
    for (const Value* v : aliases) {
        if (v && v->is_block_param()) {
            BasicBlock* def_bb = v->defining_block();
            if (def_bb) {
                params_to_remove[def_bb].push_back(v->param_index());
            }
        }
    }

    for (auto& [b, idxs] : params_to_remove) {
        std::sort(idxs.begin(), idxs.end(), std::greater<uint32_t>());
        for (uint32_t idx : idxs) {
            if (idx < b->param_count()) {
                b->params().erase(b->params().begin() + idx);
                for (size_t k = idx; k < b->param_count(); ++k) {
                    b->params()[k]->set_block_param(b, static_cast<uint32_t>(k));
                }
            }
            for (BasicBlock* pred : fn_.blocks()) {
                if (!pred) continue;
                Instruction* term = pred->terminator();
                if (!term) continue;
                for_each_branch_target(term, [&](BranchTarget& bt) {
                    if (bt.block == b && idx < bt.args.size()) {
                        bt.args.erase(bt.args.begin() + idx);
                    }
                });
            }
        }
    }

    fn_.rebuild_cfg_predecessors();
    return true;
}

} // namespace brass
