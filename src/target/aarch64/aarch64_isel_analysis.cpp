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

bool AArch64ISel::is_value_dead_after(
    const Function& mir_fn,
    const BasicBlock& bb,
    const Instruction* inst,
    const Value* val
) const {
    (void)mir_fn;
    if (!val) return false;
    auto it = use_count_.find(val);
    if (it == use_count_.end() || it->second == 0) return true;
    auto sit = use_span_.find(val);
    if (sit == use_span_.end() || sit->second.multi_bb_or_non_op || sit->second.single_bb != &bb) {
        return false;
    }
    auto oit = inst_order_.find(inst);
    if (oit == inst_order_.end()) return false;
    return oit->second >= sit->second.last_inst_idx;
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
    use_span_.clear();
    inst_order_.clear();
    skipped_insts_.clear();
    remat_cmps_.clear();

    auto note_non_op_use = [&](const Value* v) {
        if (!v) return;
        use_count_[v]++;
        use_span_[v].multi_bb_or_non_op = true;
    };

    uint32_t inst_idx = 0;
    for (const auto* bb : mir_fn.blocks()) {
        for (const auto* inst : *bb) {
            const uint32_t cur_idx = inst_idx++;
            inst_order_.emplace(inst, cur_idx);
            for (const auto* op : inst->operands()) {
                if (!op) continue;
                use_count_[op]++;
                ValueUseSpan& sp = use_span_[op];
                if (!sp.multi_bb_or_non_op) {
                    if (!sp.single_bb) sp.single_bb = bb;
                    else if (sp.single_bb != bb) sp.multi_bb_or_non_op = true;
                    sp.last_inst_idx = cur_idx;
                }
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
        std::unordered_map<const Value*, uint32_t> address_uses;
        for (const auto* bb : mir_fn.blocks()) {
            for (const auto* inst : *bb) {
                if ((inst->opcode() == Opcode::load || inst->opcode() == Opcode::store) && inst->operand(0)) {
                    address_uses[inst->operand(0)]++;
                }
            }
        }
        for (const auto& [v, n] : address_uses) {
            auto it = use_count_.find(v);
            if (it != use_count_.end() && it->second == n) address_only_.insert(v);
        }
    }

    for (const auto* bb : mir_fn.blocks()) {
        for (const auto* inst : *bb) {
            if (inst->opcode() == Opcode::br_if || inst->opcode() == Opcode::guard || inst->opcode() == Opcode::select) {
                const Value* cond = inst->operand(0);
                if (cond && cond->is_instruction()) {
                    const Instruction* def_inst = cond->defining_instruction();
                    if (def_inst && def_inst->parent() == bb && is_comparison(def_inst->opcode()) && !narrow_compare(*def_inst)) {
                        if (use_count_[cond] == 1) {
                            skipped_insts_.insert(def_inst);
                            if (def_inst->opcode() == Opcode::eq || def_inst->opcode() == Opcode::ne) {
                                ImmIntInfo c0 = get_imm_int_info(def_inst->operand(0));
                                ImmIntInfo c1 = get_imm_int_info(def_inst->operand(1));
                                const Value* and_val = (c1.is_imm && c1.val == 0) ? def_inst->operand(0) : ((c0.is_imm && c0.val == 0) ? def_inst->operand(1) : nullptr);
                                if (and_val && and_val->is_instruction()) {
                                    const Instruction* and_inst = and_val->defining_instruction();
                                    if (and_inst && and_inst->parent() == bb && and_inst->opcode() == Opcode::and_ && use_count_[and_val] == 1) {
                                        skipped_insts_.insert(and_inst);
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
    std::unordered_map<const Value*, uint32_t> folded_uses;
    find_nan_canon_stores(mir_fn, folded_uses);
    find_guard_state_folds(mir_fn, folded_uses);
    auto count_direct = [&](const MemFold& mf, std::initializer_list<const Value*> operands) {
        for (const Value* op : operands) {
            if (!op) continue;
            for (const auto* fi : mf.folded_instructions) {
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
            if (skipped_insts_.count(inst)) continue;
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

    for (const auto& [val, fold_count] : folded_uses) {
        auto it = use_count_.find(val);
        if (it != use_count_.end() && it->second == fold_count && val->is_instruction()) {
            skipped_insts_.insert(val->defining_instruction());
        }
    }

    auto can_fuse_ext_load = [&](const Instruction& ext) -> const Instruction* {
        if (ext.opcode() != Opcode::sext_i64 && ext.opcode() != Opcode::zext_i64) return nullptr;
        const Value* src_val = ext.operand(0);
        if (!src_val || !src_val->is_instruction()) return nullptr;
        auto uc_it = use_count_.find(src_val);
        if (uc_it == use_count_.end() || uc_it->second != 1) return nullptr;
        const Instruction* ld = src_val->defining_instruction();
        if (!ld || ld->parent() != ext.parent()) return nullptr;
        if (ld->opcode() != Opcode::load && ld->opcode() != Opcode::load_indexed) return nullptr;
        const Type src_ty = src_val->type();
        if (src_ty != Type::i8() && src_ty != Type::i16() && src_ty != Type::i32()) return nullptr;
        if (skipped_insts_.count(ld)) return nullptr;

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
                skipped_insts_.insert(ld);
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

namespace {

void note_vreg_use(std::unordered_map<uint32_t, uint32_t>& uses, const VReg& v) {
    if (v.is_valid()) uses[v.id]++;
}

void note_operand_uses(std::unordered_map<uint32_t, uint32_t>& uses, const LirOperand& op) {
    if (op.is_vreg()) note_vreg_use(uses, op.vreg_val);
    if (op.is_mem()) {
        note_vreg_use(uses, op.mem_val.base_vreg);
        note_vreg_use(uses, op.mem_val.index_vreg);
    }
}

} // namespace

void AArch64ISel::eliminate_dead_materializations() {
    if (elidable_insts_.empty()) return;
    bool changed = true;
    while (changed) {
        changed = false;
        std::unordered_map<uint32_t, uint32_t> uses;
        for (const auto& bb : lir_fn_->blocks) {
            for (const auto& li : bb->instructions) {
                if (!li) continue;
                for (const auto& u : li->uses) note_operand_uses(uses, u);
                // A memory destination reads its address registers.
                for (const auto& d : li->defs) {
                    if (d.is_mem()) note_operand_uses(uses, d);
                }
                for (const VReg& g : li->live_gcrefs) note_vreg_use(uses, g);
            }
        }

        for (auto& bb : lir_fn_->blocks) {
            auto& insts = bb->instructions;
            for (auto& li : insts) {
                if (!li || !elidable_insts_.count(li.get())) continue;
                bool dead = !li->defs.empty();
                for (const auto& d : li->defs) {
                    if (!d.is_vreg()) {
                        dead = false;
                        break;
                    }
                    // Its own operands do not keep it alive (`eor v, v, v`).
                    uint32_t own = 0;
                    for (const auto& u : li->uses) {
                        if (u.is_vreg() && u.vreg_val.id == d.vreg_val.id) own++;
                    }
                    auto it = uses.find(d.vreg_val.id);
                    if (it != uses.end() && it->second > own) {
                        dead = false;
                        break;
                    }
                }
                if (dead) {
                    elidable_insts_.erase(li.get());
                    li.reset();
                    changed = true;
                }
            }
            insts.erase(std::remove(insts.begin(), insts.end(), nullptr), insts.end());
        }
    }
    elidable_insts_.clear();
}

} // namespace brass::aarch64
