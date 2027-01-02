#include <brass/target/aarch64/aarch64_isel.hpp>
#include <brass/mir/instruction.hpp>
#include <algorithm>

namespace brass::aarch64 {

using namespace brass::codegen;

AArch64ISel::ImmIntInfo AArch64ISel::get_imm_int_info(const Value* val) const {
    if (!val) return {};
    if (val->is_instruction()) {
        const Instruction* def = val->defining_instruction();
        if (def) {
            if (def->opcode() == Opcode::iconst_i32) {
                return {true, static_cast<int64_t>(def->imm_i32()), true, def};
            }
            if (def->opcode() == Opcode::iconst_i64) {
                int64_t v = def->imm_i64();
                bool fits = (v >= INT32_MIN && v <= INT32_MAX);
                return {true, v, fits, def};
            }
        }
    }
    return {};
}

// Which instructions the selector does not lower on their own.
//
// Only three kinds are skipped, and for each the consumers that absorb them
// decide unconditionally, so this analysis cannot disagree with them:
//   - a comparison (and an `and` it tests against zero) whose only use is
//     the br_if / guard / select right after it in the same block;
//   - a comparison whose every use is the condition of a br_if / guard /
//     select, in any block, each of which recomputes it (find_remat_compares);
//   - an address `add` whose every use is a memory operation that folds it.
// Constants and loads an instruction may fold as an operand are always
// lowered; when the consumer did fold them their definitions are left
// without uses, and eliminate_dead_materializations() deletes them after
// selection. Predicting the consumer's choice here instead is how an operand
// ended up with no register.
void AArch64ISel::analyze_function(const Function& mir_fn) {
    use_count_.clear();
    skipped_vals_.clear();
    remat_cmp_vals_.clear();
    has_bitcast_tagged_i64_ = false;

    auto note_non_op_use = [&](const Value* v) {
        if (!v) return;
        use_count_[v]++;
    };

    for (const auto* bb : mir_fn.blocks()) {
        for (const auto* inst : *bb) {
            if (inst->opcode() == Opcode::bitcast_tagged_i64) has_bitcast_tagged_i64_ = true;
            for (const auto* op : inst->operands()) {
                if (!op) continue;
                use_count_[op]++;
            }
            for (const auto* arg : inst->branch_target().args) note_non_op_use(arg);
            for (const auto* arg : inst->true_target().args) note_non_op_use(arg);
            for (const auto* arg : inst->false_target().args) note_non_op_use(arg);
            // Switch case arguments are uses too (see the x64 selector).
            for (const auto& sc : inst->switch_cases()) {
                for (const auto* arg : sc.target.args) note_non_op_use(arg);
            }
            for (const auto* sv : inst->state_map()) note_non_op_use(sv);
        }
    }
    // Address-only values (match_address): every use the address operand of
    // a load or store, as on x64.
    address_only_.clear();
    {
        DenseIdMap<Value, uint32_t> address_uses;
        for (const auto* bb : mir_fn.blocks()) {
            for (const auto* inst : *bb) {
                if ((inst->opcode() == Opcode::load || inst->opcode() == Opcode::store) && inst->operand(0)) {
                    address_uses[inst->operand(0)]++;
                }
            }
        }
        address_uses.for_each([&](const Value* v, uint32_t n) {
            const uint32_t* uc = use_count_.find(v);
            if (uc && *uc == n) address_only_.insert(v, 1);
        });
    }

    for (const auto* bb : mir_fn.blocks()) {
        for (const auto* inst : *bb) {
            if (inst->opcode() == Opcode::br_if || inst->opcode() == Opcode::guard || inst->opcode() == Opcode::select) {
                const Value* cond = inst->operand(0);
                if (cond && cond->is_instruction()) {
                    const Instruction* def_inst = cond->defining_instruction();
                    if (def_inst && def_inst->parent() == bb && is_comparison(def_inst->opcode()) && !narrow_compare(*def_inst)) {
                        if (use_count_.value_or(cond, 0u) == 1) {
                            mark_skipped(def_inst);
                            if (def_inst->opcode() == Opcode::eq || def_inst->opcode() == Opcode::ne) {
                                ImmIntInfo c0 = get_imm_int_info(def_inst->operand(0));
                                ImmIntInfo c1 = get_imm_int_info(def_inst->operand(1));
                                const Value* and_val = (c1.is_imm && c1.val == 0) ? def_inst->operand(0) : ((c0.is_imm && c0.val == 0) ? def_inst->operand(1) : nullptr);
                                if (and_val && and_val->is_instruction()) {
                                    const Instruction* and_inst = and_val->defining_instruction();
                                    if (and_inst && and_inst->parent() == bb && and_inst->opcode() == Opcode::and_ && use_count_.value_or(and_val, 0u) == 1) {
                                        mark_skipped(and_inst);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // A comparison every use of which is a condition, recomputed at each user
    // (aarch64_isel_fused_cmp.cpp).
    find_remat_compares(mir_fn);

    // An address computation folded into a memory operation is read by that
    // operation through the folded operand only. Only the memory operation's
    // own operands count: an instruction folded one level further down is
    // still read by the (lowered or not) instruction between them.
    DenseIdMap<Value, uint32_t> folded_uses;
    find_nan_canon_stores(mir_fn, folded_uses);
    find_guard_state_folds(mir_fn, folded_uses);
    auto count_direct = [&](const MemFold& mf, std::initializer_list<const Value*> operands) {
        for (const Value* op : operands) {
            if (!op) continue;
            for (uint8_t k = 0; k < mf.folded_count; ++k) {
                const auto* fi = mf.folded_instructions[k];
                if (fi && fi->result() == op && fi->opcode() == Opcode::add) {
                    folded_uses[op]++;
                    break;
                }
            }
        }
    };

    auto access_size = [](const Value* v) -> uint8_t {
        if (!v) return 8;
        uint8_t sz = static_cast<uint8_t>(v->type().size_in_bytes());
        return sz == 0 ? 8 : sz;
    };

    for (const auto* bb : mir_fn.blocks()) {
        for (const auto* inst : *bb) {
            if (is_skipped(inst)) continue;
            switch (inst->opcode()) {
                case Opcode::load:
                    count_direct(match_address(inst->operand(0), inst->offset(), access_size(inst->result()), bb),
                                 {inst->operand(0)});
                    break;
                case Opcode::store: {
                    const uint8_t sz = inst->memory_type().is_void()
                                           ? access_size(inst->operand(1))
                                           : static_cast<uint8_t>(inst->memory_type().size_in_bytes());
                    count_direct(match_address(inst->operand(0), inst->offset(), sz, bb),
                                 {inst->operand(0)});
                    break;
                }
                case Opcode::load_indexed:
                    count_direct(match_indexed_address(inst->operand(0), inst->operand(1),
                                                       x64::scale_from_int(inst->scale()), inst->offset(),
                                                       access_size(inst->result())),
                                 {inst->operand(0), inst->operand(1)});
                    break;
                case Opcode::store_indexed: {
                    const uint8_t sz = inst->memory_type().is_void()
                                           ? access_size(inst->operand(2))
                                           : static_cast<uint8_t>(inst->memory_type().size_in_bytes());
                    count_direct(match_indexed_address(inst->operand(0), inst->operand(1),
                                                       x64::scale_from_int(inst->scale()), inst->offset(), sz),
                                 {inst->operand(0), inst->operand(1)});
                    break;
                }
                default:
                    break;
            }
        }
    }

    folded_uses.for_each([&](const Value* val, uint32_t fold_count) {
        const uint32_t* uc = use_count_.find(val);
        if (uc && *uc == fold_count && val->is_instruction()) {
            mark_skipped(val->defining_instruction());
        }
    });

    auto can_fuse_ext_load = [&](const Instruction& ext) -> const Instruction* {
        if (ext.opcode() != Opcode::sext_i64 && ext.opcode() != Opcode::zext_i64) return nullptr;
        const Value* src_val = ext.operand(0);
        if (!src_val || !src_val->is_instruction()) return nullptr;
        const uint32_t* uc = use_count_.find(src_val);
        if (!uc || *uc != 1) return nullptr;
        const Instruction* ld = src_val->defining_instruction();
        if (!ld || ld->parent() != ext.parent()) return nullptr;
        if (ld->opcode() != Opcode::load && ld->opcode() != Opcode::load_indexed) return nullptr;
        const Type src_ty = src_val->type();
        if (src_ty != Type::i8() && src_ty != Type::i16() && src_ty != Type::i32()) return nullptr;
        if (is_skipped(ld)) return nullptr;

        const Instruction* cur = ld->next();
        for (; cur && cur != &ext; cur = cur->next()) {
            if (cur->has_side_effects()) return nullptr;
            const Opcode op = cur->opcode();
            if (op == Opcode::sdiv || op == Opcode::udiv || op == Opcode::smod || op == Opcode::umod ||
                op == Opcode::vdiv || op == Opcode::load || op == Opcode::load_indexed ||
                op == Opcode::vload) {
                return nullptr;
            }
        }
        return cur == &ext ? ld : nullptr;
    };

    for (const auto* bb : mir_fn.blocks()) {
        for (const auto* inst : *bb) {
            if (const Instruction* ld = can_fuse_ext_load(*inst)) {
                mark_skipped(ld);
            }
        }
    }
}

bool AArch64ISel::is_elidable_materialization(const Instruction& inst) const {
    switch (inst.opcode()) {
        case Opcode::iconst_i32:
        case Opcode::iconst_i64:
        case Opcode::fconst_f64:
            return true;
        case Opcode::add:
        case Opcode::sub:
        case Opcode::mul:
        case Opcode::shl:
        case Opcode::lshr:
        case Opcode::ashr:
        case Opcode::neg:
        case Opcode::xor_:
        case Opcode::not_:
            // Pure integer arithmetic that addressing, madd/msub, shifted ALU, or cs* may fold.
            return !inst.type().is_float() && !inst.type().is_vector();
        default:
            return false;
    }
}

void AArch64ISel::eliminate_dead_materializations() {
    if (!has_elidable_insts_) return;
    const size_t nv = lir_fn_->vreg_table.size();
    const size_t nb = lir_fn_->blocks.size();
    ScratchVector<uint32_t> uses(nv, 0);
    struct ElidableRef {
        uint32_t bb_idx = 0;
        uint32_t inst_idx = 0;
        uint8_t dead = 0;
        uint8_t queued = 0;
    };
    ScratchVector<ElidableRef> elidables;
    ScratchVector<uint32_t> first_def(nv, UINT32_MAX);
    struct DefNode {
        uint32_t elidable_idx = 0;
        uint32_t next = UINT32_MAX;
    };
    ScratchVector<DefNode> def_nodes;

    auto add_vreg_use = [&](const VReg& v) {
        if (v.is_valid() && v.id < nv) uses[v.id]++;
    };
    auto add_op_uses = [&](const LirOperand& op) {
        if (op.is_vreg()) {
            add_vreg_use(op.vreg_val);
        } else if (op.is_mem()) {
            add_vreg_use(op.mem_val.base_vreg);
            add_vreg_use(op.mem_val.index_vreg);
        }
    };

    for (size_t b = 0; b < nb; ++b) {
        const auto& insts = lir_fn_->blocks[b]->instructions;
        for (size_t i = 0; i < insts.size(); ++i) {
            const LirInst* li = insts[i].get();
            if (!li) continue;
            for (const auto& u : li->uses) add_op_uses(u);
            for (const auto& d : li->defs) {
                if (d.is_mem()) add_op_uses(d);
            }
            for (const VReg& g : li->live_gcrefs) add_vreg_use(g);
            if (li->elidable) {
                const uint32_t eidx = static_cast<uint32_t>(elidables.size());
                elidables.push_back(ElidableRef{static_cast<uint32_t>(b), static_cast<uint32_t>(i), 0, 0});
                for (const auto& d : li->defs) {
                    if (!d.is_vreg() || !d.vreg_val.is_valid() || d.vreg_val.id >= nv) continue;
                    const uint32_t vid = d.vreg_val.id;
                    const uint32_t node = static_cast<uint32_t>(def_nodes.size());
                    def_nodes.push_back(DefNode{eidx, first_def[vid]});
                    first_def[vid] = node;
                }
            }
        }
    }

    auto is_dead = [&](const LirInst& li) -> bool {
        if (li.defs.empty()) return false;
        for (const auto& d : li.defs) {
            if (!d.is_vreg() || !d.vreg_val.is_valid() || d.vreg_val.id >= nv) return false;
            const uint32_t vid = d.vreg_val.id;
            uint32_t own = 0;
            for (const auto& u : li.uses) {
                if (u.is_vreg() && u.vreg_val.id == vid) own++;
            }
            if (uses[vid] > own) return false;
        }
        return true;
    };

    ScratchVector<uint32_t> worklist;
    for (uint32_t e = 0; e < elidables.size(); ++e) {
        const auto& ref = elidables[e];
        const LirInst* li = lir_fn_->blocks[ref.bb_idx]->instructions[ref.inst_idx].get();
        if (li && is_dead(*li)) {
            elidables[e].queued = 1;
            worklist.push_back(e);
        }
    }

    ScratchVector<uint8_t> bb_dirty(nb, 0);

    while (!worklist.empty()) {
        const uint32_t e = worklist.back();
        worklist.pop_back();
        ElidableRef& ref = elidables[e];
        if (ref.dead) continue;
        auto& slot = lir_fn_->blocks[ref.bb_idx]->instructions[ref.inst_idx];
        if (!slot) continue;
        ref.dead = 1;
        bb_dirty[ref.bb_idx] = 1;
        // Decrement counts first, then check chained defs for newly dead instructions.
        for (const auto& u : slot->uses) {
            if (u.is_vreg() && u.vreg_val.is_valid() && u.vreg_val.id < nv && uses[u.vreg_val.id] > 0) {
                uses[u.vreg_val.id]--;
            } else if (u.is_mem()) {
                if (u.mem_val.base_vreg.is_valid() && u.mem_val.base_vreg.id < nv && uses[u.mem_val.base_vreg.id] > 0) {
                    uses[u.mem_val.base_vreg.id]--;
                }
                if (u.mem_val.index_vreg.is_valid() && u.mem_val.index_vreg.id < nv && uses[u.mem_val.index_vreg.id] > 0) {
                    uses[u.mem_val.index_vreg.id]--;
                }
            }
        }
        for (const auto& d : slot->defs) {
            if (!d.is_mem()) continue;
            if (d.mem_val.base_vreg.is_valid() && d.mem_val.base_vreg.id < nv && uses[d.mem_val.base_vreg.id] > 0) {
                uses[d.mem_val.base_vreg.id]--;
            }
            if (d.mem_val.index_vreg.is_valid() && d.mem_val.index_vreg.id < nv && uses[d.mem_val.index_vreg.id] > 0) {
                uses[d.mem_val.index_vreg.id]--;
            }
        }
        for (const VReg& g : slot->live_gcrefs) {
            if (g.is_valid() && g.id < nv && uses[g.id] > 0) uses[g.id]--;
        }
        auto notify_vreg = [&](const VReg& v) {
            if (!v.is_valid() || v.id >= nv) return;
            for (uint32_t node = first_def[v.id]; node != UINT32_MAX; node = def_nodes[node].next) {
                const uint32_t e2 = def_nodes[node].elidable_idx;
                if (elidables[e2].dead || elidables[e2].queued) continue;
                const auto& r2 = elidables[e2];
                const LirInst* li2 = lir_fn_->blocks[r2.bb_idx]->instructions[r2.inst_idx].get();
                if (li2 && is_dead(*li2)) {
                    elidables[e2].queued = 1;
                    worklist.push_back(e2);
                }
            }
        };
        auto notify_op = [&](const LirOperand& op) {
            if (op.is_vreg()) notify_vreg(op.vreg_val);
            else if (op.is_mem()) {
                notify_vreg(op.mem_val.base_vreg);
                notify_vreg(op.mem_val.index_vreg);
            }
        };
        for (const auto& u : slot->uses) notify_op(u);
        for (const auto& d : slot->defs) {
            if (d.is_mem()) notify_op(d);
        }
        for (const VReg& g : slot->live_gcrefs) notify_vreg(g);
        slot.reset();
    }

    for (size_t b = 0; b < nb; ++b) {
        if (!bb_dirty[b]) continue;
        auto& insts = lir_fn_->blocks[b]->instructions;
        insts.erase(std::remove(insts.begin(), insts.end(), nullptr), insts.end());
    }
    has_elidable_insts_ = false;
}

} // namespace brass::aarch64
