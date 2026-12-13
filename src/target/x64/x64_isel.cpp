#include <brass/target/x64/x64_isel.hpp>
#include <brass/codegen/unsupported_operation.hpp>
#include <brass/mir/module.hpp>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>

namespace brass::x64 {

using namespace brass::codegen;

// x64_isel_mem.cpp
void fold_reserved_register_copies(LirFunction& fn, uint32_t pinned_mask);
// x64_isel_pinned_constants.cpp
void fold_pinned_constants(LirFunction& fn);

X64ISel::ImmIntInfo X64ISel::get_imm_int_info(const Value* val) const {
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



bool X64ISel::is_value_dead_after(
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

void X64ISel::analyze_function(const Function& mir_fn) {
    use_count_.clear();
    use_span_.clear();
    inst_order_.clear();
    skipped_insts_.clear();
    wide_read_i32_.clear();

    auto note_non_op_use = [&](const Value* v) {
        if (!v) return;
        use_count_[v]++;
        use_span_[v].multi_bb_or_non_op = true;
        if (v->type() == Type::i32()) wide_read_i32_.insert(v);
    };
    // Users that read an i32 operand's low half only.
    auto reads_low_half = [](Opcode op) {
        switch (op) {
            case Opcode::store: case Opcode::store_indexed:
            case Opcode::add: case Opcode::sub: case Opcode::mul:
            case Opcode::and_: case Opcode::or_: case Opcode::xor_:
            case Opcode::eq: case Opcode::ne: case Opcode::slt: case Opcode::sle:
            case Opcode::sgt: case Opcode::sge: case Opcode::ult: case Opcode::ule:
            case Opcode::ugt: case Opcode::uge:
            case Opcode::sadd_overflow: case Opcode::ssub_overflow:
            case Opcode::select: case Opcode::sext_i64: case Opcode::zext_i64:
            case Opcode::trunc_i8: case Opcode::sitofp_f64_i32:
                return true;
            default:
                return false;
        }
    };

    uint32_t inst_idx = 0;
    for (const auto* bb : mir_fn.blocks()) {
        for (const auto* inst : *bb) {
            const uint32_t cur_idx = inst_idx++;
            inst_order_.emplace(inst, cur_idx);
            for (const auto* op : inst->operands()) {
                if (!op) continue;
                use_count_[op]++;
                if (op->type() == Type::i32() && !reads_low_half(inst->opcode())) wide_read_i32_.insert(op);
                ValueUseSpan& sp = use_span_[op];
                if (!sp.multi_bb_or_non_op) {
                    if (!sp.single_bb) sp.single_bb = bb;
                    else if (sp.single_bb != bb) sp.multi_bb_or_non_op = true;
                    sp.last_inst_idx = cur_idx;
                }
            }
            // A block argument is not read as zero-extended (emit_target_args).
            auto note_arg = [&](const Value* v) {
                const bool wide = v && wide_read_i32_.count(v);
                note_non_op_use(v);
                if (v && !wide) wide_read_i32_.erase(v);
            };
            for (const auto* arg : inst->branch_target().args) note_arg(arg);
            for (const auto* arg : inst->true_target().args) note_arg(arg);
            for (const auto* arg : inst->false_target().args) note_arg(arg);
            // Switch case arguments are uses too: without them a constant
            // also folded into an ALU immediate looks fully folded, gets no
            // register, and the case edge copies an unassigned value.
            for (const auto& sc : inst->switch_cases()) {
                for (const auto* arg : sc.target.args) note_non_op_use(arg);
            }
            for (const auto* sv : inst->state_map()) note_non_op_use(sv);
        }
    }
    find_address_only(mir_fn);

    // 2. Identify fused comparisons in br_if and guard, and LEA fusions in add
    // (add, operand) pairs where the add is lowered as one lea that
    // computes the operand too, so the operand itself is skipped.
    std::vector<std::pair<const Instruction*, const Instruction*>> lea_fusions;
    // The register parts (base, index) of every folded memory address
    // (step 3): each must end up with a register.
    std::vector<const Value*> address_regs;

    auto skip_operand_if_dead = [&](const Value* val) {
        if (val && val->is_instruction() && use_count_[val] == 1) {
            skipped_insts_.insert(val->defining_instruction());
        }
    };

    peeled_branches_.clear();
    parity_guards_.clear();
    for (const auto* bb : mir_fn.blocks()) {
        for (const auto* inst : *bb) {
            if (inst->opcode() == Opcode::br_if && find_peeled_branch(*inst)) continue;
            if (inst->opcode() == Opcode::guard && find_parity_guard(*inst)) continue;
            if (inst->opcode() == Opcode::br_if || inst->opcode() == Opcode::guard || inst->opcode() == Opcode::select) {
                const Value* cond = inst->operand(0);
                if (cond && cond->is_instruction()) {
                    const Instruction* def_inst = cond->defining_instruction();
                    const bool avx_float_select_eq =
                        avx_ && inst->opcode() == Opcode::select && inst->type().is_float() &&
                        !inst->type().is_vector() && def_inst &&
                        (def_inst->opcode() == Opcode::eq || def_inst->opcode() == Opcode::ne) &&
                        def_inst->operand_count() == 2 && def_inst->operand(0) &&
                        def_inst->operand(0)->type() == inst->type();
                    if (def_inst && def_inst->parent() == bb &&
                        (comparison_fusible(*def_inst) || avx_float_select_eq)) {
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
            } else if (inst->opcode() == Opcode::add) {
                const Value* op0 = inst->operand(0);
                const Value* op1 = inst->operand(1);
                ImmIntInfo imm0 = get_imm_int_info(op0);
                ImmIntInfo imm1 = get_imm_int_info(op1);
                const Value* reg_val = (imm1.is_imm && imm1.fits_i32) ? op0 : ((imm0.is_imm && imm0.fits_i32) ? op1 : nullptr);
                if (reg_val && reg_val->is_instruction()) {
                    const Instruction* def = reg_val->defining_instruction();
                    if (def && def->parent() == bb && use_count_[reg_val] == 1) {
                        if (def->opcode() == Opcode::mul) {
                            ImmIntInfo m0 = get_imm_int_info(def->operand(0));
                            ImmIntInfo m1 = get_imm_int_info(def->operand(1));
                            int64_t mult = m1.is_imm ? m1.val : (m0.is_imm ? m0.val : 0);
                            if (mult == 2 || mult == 3 || mult == 4 || mult == 5 || mult == 8 || mult == 9) {
                                skipped_insts_.insert(def);
                                lea_fusions.emplace_back(inst, def);
                                if (m0.is_imm) skip_operand_if_dead(def->operand(0));
                                if (m1.is_imm) skip_operand_if_dead(def->operand(1));
                            }
                        } else if (def->opcode() == Opcode::shl) {
                            ImmIntInfo s1 = get_imm_int_info(def->operand(1));
                            if (s1.is_imm && (s1.val == 1 || s1.val == 2 || s1.val == 3)) {
                                skipped_insts_.insert(def);
                                lea_fusions.emplace_back(inst, def);
                                skip_operand_if_dead(def->operand(1));
                            }
                        } else if (def->opcode() == Opcode::add) {
                            ImmIntInfo a0 = get_imm_int_info(def->operand(0));
                            ImmIntInfo a1 = get_imm_int_info(def->operand(1));
                            if (!a0.is_imm && !a1.is_imm) {
                                skipped_insts_.insert(def);
                                lea_fusions.emplace_back(inst, def);
                            }
                        }
                    }
                } else if (!reg_val && !imm0.is_imm && !imm1.is_imm) {
                    // `a + (b << k)`, k 1 to 3: one lea [a + b * 2^k].
                    if (const Instruction* sh = scaled_lea_shift(*inst)) {
                        skipped_insts_.insert(sh);
                        lea_fusions.emplace_back(inst, sh);
                        skip_operand_if_dead(sh->operand(1));
                    }
                }
            } else if (inst->opcode() == Opcode::or_) {
                if (FunnelShiftMatch m = match_funnel_shift(*inst); m.shr_inst) {
                    skipped_insts_.insert(m.shr_inst);
                    skipped_insts_.insert(m.shl_inst);
                    lea_fusions.emplace_back(inst, m.shr_inst);
                    lea_fusions.emplace_back(inst, m.shl_inst);
                    skip_operand_if_dead(m.shr_inst->operand(1));
                    skip_operand_if_dead(m.shl_inst->operand(1));
                }
            }
        }
    }

    find_and_chains(mir_fn);
    find_remat_compares(mir_fn);

    std::unordered_map<const Value*, uint32_t> folded_uses;
    find_nan_canon_stores(mir_fn, folded_uses);
    find_guard_state_folds(mir_fn, folded_uses);
    // A rematerialized comparison's users take a 32-bit constant operand as
    // an immediate (append_fused_compare, lower_select), as step 3 counts for
    // a single-use one below: its one use of the constant is folded.
    for (const Instruction* cmp : remat_cmps_) {
        const Value* lhs = cmp->operand(0);
        const Value* rhs = cmp->operand(1);
        if (const Value* x = int64_min_equality_operand(*cmp)) {
            folded_uses[x == lhs ? rhs : lhs]++;
        } else if (get_imm_int_info(rhs).fits_i32) {
            folded_uses[rhs]++;
        } else if (get_imm_int_info(lhs).fits_i32) {
            folded_uses[lhs]++;
        }
    }

    // A memory operation that folds its address computation reads only the
    // address value itself without a register: that is the one use it
    // folds. The instructions and constants further down the chain are used
    // by the address instruction, not by the memory operation, so counting
    // them once per memory operation would overcount their folded uses and
    // leave a value that still has a real use without a register.
    auto count_address_fold = [&](const MemFold& mf, std::initializer_list<const Value*> operands) {
        address_regs.push_back(mf.base_val);
        address_regs.push_back(mf.index_val);
        for (const Value* op : operands) {
            for (const auto* fi : mf.folded_instructions) {
                if (fi && op && fi->result() == op) {
                    folded_uses[op]++;
                    break;
                }
            }
        }
    };

    // 3. Count folded uses in load/store/alu/branch/guard
    for (const auto* bb : mir_fn.blocks()) {
        for (const auto* inst : *bb) {
            if (skipped_insts_.count(inst)) continue;

            if (inst->opcode() == Opcode::load) {
                MemFold mf = match_address(inst->operand(0), inst->offset(), bb, true);
                count_address_fold(mf, {inst->operand(0)});
                continue;
            }

            if (inst->opcode() == Opcode::store) {
                const Value* src = inst->operand(1);
                ImmIntInfo imm_src = get_imm_int_info(src);
                const bool imm_store = !src->type().is_float() && imm_src.is_imm && imm_src.fits_i32;
                MemFold mf = match_address(inst->operand(0), inst->offset(), bb, !imm_store);
                count_address_fold(mf, {inst->operand(0)});
                if (imm_store) {
                    folded_uses[src]++;
                }
                continue;
            }

            if (inst->opcode() == Opcode::load_indexed) {
                MemFold mf = match_indexed_address(inst->operand(0), inst->operand(1), scale_from_int(inst->scale()), inst->offset());
                count_address_fold(mf, {inst->operand(0), inst->operand(1)});
                continue;
            }

            if (inst->opcode() == Opcode::store_indexed) {
                MemFold mf = match_indexed_address(inst->operand(0), inst->operand(1), scale_from_int(inst->scale()), inst->offset());
                count_address_fold(mf, {inst->operand(0), inst->operand(1)});
                const Value* src = inst->operand(2);
                ImmIntInfo imm_src = get_imm_int_info(src);
                if (imm_src.is_imm && imm_src.fits_i32) {
                    folded_uses[src]++;
                }
                continue;
            }

            // What append_fused_compare folds of a comparison it emits
            // for this branch or guard: a constant operand, or a load.
            auto count_compare_folds = [&](const Instruction* def_inst) {
                // Counted once for all its users above, and never with a
                // load folded in (find_remat_compares).
                if (remat_cmps_.count(def_inst)) return;
                const Value* lhs = def_inst->operand(0);
                const Value* rhs = def_inst->operand(1);
                ImmIntInfo rhs_imm = get_imm_int_info(rhs);
                ImmIntInfo lhs_imm = get_imm_int_info(lhs);

                // A comparison with zero, equality or relational, is a
                // `test` of the register (append_fused_compare), which
                // reads no memory operand: its other side keeps its load
                // and its register. (An and-chain's bounds check of a
                // constant index 0, `ult 0, length`, is this shape.)
                const bool tests_zero =
                    (rhs_imm.is_imm && rhs_imm.val == 0) || (lhs_imm.is_imm && lhs_imm.val == 0);
                if (const Value* x = int64_min_equality_operand(*def_inst)) {
                    folded_uses[x == lhs ? rhs : lhs]++;
                } else if (rhs_imm.is_imm && rhs_imm.fits_i32) {
                    folded_uses[rhs]++;
                    if (!tests_zero && fuses_compare_imm_load(lhs, inst)) {
                        skipped_insts_.insert(lhs->defining_instruction());
                    }
                } else if (lhs_imm.is_imm && lhs_imm.fits_i32) {
                    folded_uses[lhs]++;
                    if (!tests_zero && fuses_compare_imm_load(rhs, inst)) {
                        skipped_insts_.insert(rhs->defining_instruction());
                    }
                } else if (!lhs->type().is_float() && rhs && rhs->is_instruction() &&
                           can_fuse_load(rhs->defining_instruction(), inst)) {
                    skipped_insts_.insert(rhs->defining_instruction());
                }
            };
            if (inst->opcode() == Opcode::guard && parity_guards_.count(inst) != 0) continue;
            if (inst->opcode() == Opcode::guard) {
                if (auto chain = and_chains_.find(inst); chain != and_chains_.end()) {
                    for (const Value* leaf : chain->second) {
                        const Instruction* def_inst = leaf->defining_instruction();
                        if (def_inst && skipped_insts_.count(def_inst) && is_comparison(def_inst->opcode()) &&
                            comparison_fusible(*def_inst)) {
                            count_compare_folds(def_inst);
                        }
                    }
                    continue;
                }
                const Value* cond = inst->operand(0);
                const Instruction* def_inst = cond && cond->is_instruction() ? cond->defining_instruction() : nullptr;
                if (fused_into(def_inst, *inst)) {
                    count_compare_folds(def_inst);
                    continue;
                }
            }
            auto count_target_arg_folds = [&](const BranchTarget& target) {
                if (!target.block) return;
                for (size_t i = 0; i < target.args.size(); ++i) {
                    if (can_fold_target_arg_imm(target.args[i], target.block->param(i))) {
                        folded_uses[target.args[i]]++;
                    }
                }
            };
            if (inst->opcode() == Opcode::br) {
                count_target_arg_folds(inst->branch_target());
                continue;
            }
            if (inst->opcode() == Opcode::br_if) {
                count_target_arg_folds(inst->true_target());
                count_target_arg_folds(inst->false_target());
                if (auto peeled = peeled_branches_.find(inst); peeled != peeled_branches_.end()) {
                    count_peeled_folds(peeled->second, folded_uses);
                    if (!peeled->second.parity && is_comparison(peeled->second.cmp->opcode())) {
                        count_compare_folds(peeled->second.cmp);
                    } else if (!peeled->second.parity) {
                        count_overflow_imm_folds(*peeled->second.cmp, peeled->second.sum, folded_uses);
                    }
                    continue;
                }
                if (auto chain = and_chains_.find(inst); chain != and_chains_.end()) {
                    for (const Value* leaf : chain->second) {
                        const Instruction* def_inst = leaf->defining_instruction();
                        if (def_inst && skipped_insts_.count(def_inst) && is_comparison(def_inst->opcode()) &&
                            comparison_fusible(*def_inst)) {
                            count_compare_folds(def_inst);
                        }
                    }
                    continue;
                }
                const Value* cond = inst->operand(0);
                if (cond && cond->is_instruction()) {
                    const Instruction* def_inst = cond->defining_instruction();
                    if (def_inst && def_inst->parent() == bb && is_comparison(def_inst->opcode()) && skipped_insts_.count(def_inst)) {
                        count_compare_folds(def_inst);
                        continue;
                    }
                }
            }

            // Division folds only a power-of-two divisor (lower_div_mod) and
            // never a load; a shift folds any constant count but needs a
            // register count in CL otherwise.
            if (inst->opcode() == Opcode::udiv || inst->opcode() == Opcode::umod ||
                inst->opcode() == Opcode::sdiv || inst->opcode() == Opcode::smod) {
                if (!inst->type().is_float() && divisor_unread(*inst)) {
                    folded_uses[inst->operand(1)]++;
                }
                continue;
            }
            if (inst->opcode() == Opcode::shl || inst->opcode() == Opcode::lshr || inst->opcode() == Opcode::ashr) {
                if (get_imm_int_info(inst->operand(1)).is_imm) folded_uses[inst->operand(1)]++;
                continue;
            }
            // Integer multiplication by a constant the lowering strength-
            // reduces or encodes as an immediate reads the other operand
            // from a register, so that operand's load cannot be fused. The
            // choice of constant mirrors lower_binary_alu.
            if (inst->opcode() == Opcode::mul && !inst->type().is_float() && !inst->type().is_vector()) {
                ImmIntInfo imm0 = get_imm_int_info(inst->operand(0));
                ImmIntInfo imm1 = get_imm_int_info(inst->operand(1));
                const Value* imm_val = imm1.is_imm ? inst->operand(1) : (imm0.is_imm ? inst->operand(0) : nullptr);
                const ImmIntInfo& imm = imm1.is_imm ? imm1 : imm0;
                if (imm_val && mul_imm_folds(imm)) {
                    folded_uses[imm_val]++;
                } else if (can_fuse_load(inst->operand(1)->defining_instruction(), inst)) {
                    skipped_insts_.insert(inst->operand(1)->defining_instruction());
                } else if (can_fuse_load(inst->operand(0)->defining_instruction(), inst)) {
                    skipped_insts_.insert(inst->operand(0)->defining_instruction());
                }
                continue;
            }

            switch (inst->opcode()) {
                case Opcode::sadd_overflow: case Opcode::ssub_overflow: case Opcode::smul_overflow:
                case Opcode::uadd_overflow: case Opcode::usub_overflow:
                    count_overflow_imm_folds(*inst, nullptr, folded_uses);
                    continue;
                default:
                    break;
            }
            // A lea `a + (b << k)` (step 2) reads both from registers.
            if (inst->opcode() == Opcode::add) {
                const Instruction* sh = scaled_lea_shift(*inst);
                if (sh && skipped_insts_.count(sh)) continue;
                if (inst->operand_count() == 2 && inst->type().size_in_bytes() == 8) {
                    const Value* op0 = inst->operand(0);
                    const Value* op1 = inst->operand(1);
                    const ImmIntInfo imm0 = get_imm_int_info(op0);
                    const ImmIntInfo imm1 = get_imm_int_info(op1);
                    if (is_local_data_addr(op0) && imm1.is_imm && imm1.fits_i32) {
                        folded_uses[op0]++;
                        folded_uses[op1]++;
                        continue;
                    }
                    if (is_local_data_addr(op1) && imm0.is_imm && imm0.fits_i32) {
                        folded_uses[op1]++;
                        folded_uses[op0]++;
                        continue;
                    }
                }
            }
            if (inst->opcode() == Opcode::or_) {
                const FunnelShiftMatch m = match_funnel_shift(*inst);
                if (m.shr_inst && skipped_insts_.count(m.shr_inst) && skipped_insts_.count(m.shl_inst)) continue;
            }
            bool is_alu = false;
            switch (inst->opcode()) {
                case Opcode::add: case Opcode::sub: case Opcode::mul:
                case Opcode::and_: case Opcode::or_: case Opcode::xor_:
                case Opcode::eq: case Opcode::ne:
                case Opcode::slt: case Opcode::ult: case Opcode::sle: case Opcode::ule:
                case Opcode::sgt: case Opcode::ugt: case Opcode::sge: case Opcode::uge:
                    is_alu = true;
                    break;
                default:
                    break;
            }

            if (is_alu && inst->operand_count() >= 2) {
                const Value* op0 = inst->operand(0);
                const Value* op1 = inst->operand(1);
                ImmIntInfo imm0 = get_imm_int_info(op0);
                ImmIntInfo imm1 = get_imm_int_info(op1);

                // Float add/mul keep src0 first (the lhs NaN wins), as
                // lower_binary_alu does: only their rhs load may be fused.
                const bool float_arith = inst->type().is_float() &&
                                         (inst->opcode() == Opcode::add || inst->opcode() == Opcode::mul);
                bool is_comm = !float_arith &&
                               (inst->opcode() == Opcode::add || inst->opcode() == Opcode::mul ||
                                inst->opcode() == Opcode::and_ || inst->opcode() == Opcode::or_ ||
                                inst->opcode() == Opcode::xor_);

                // Subtraction and integer comparison also take a constant
                // first operand as an immediate (mov + sub, swapped cmp) and
                // then read the second from a register, never from memory.
                const bool imm0_foldable = is_comm || inst->opcode() == Opcode::sub || is_comparison(inst->opcode());

                if (imm1.is_imm && imm1.fits_i32) {
                    folded_uses[op1]++;
                } else if (imm0_foldable && imm0.is_imm && imm0.fits_i32) {
                    folded_uses[op0]++;
                } else if (op1 && op1->is_instruction() && can_fuse_load(op1->defining_instruction(), inst)) {
                    skipped_insts_.insert(op1->defining_instruction());
                } else if (is_comm && op0 && op0->is_instruction() && can_fuse_load(op0->defining_instruction(), inst)) {
                    skipped_insts_.insert(op0->defining_instruction());
                }
            }
        }
    }

    // 4. Skip instructions whose uses have all been folded
    std::unordered_set<const Value*> address_reg_set(address_regs.begin(), address_regs.end());
    for (const auto& [val, fold_count] : folded_uses) {
        auto it = use_count_.find(val);
        if (it != use_count_.end() && it->second == fold_count) {
            if (val->is_instruction()) {
                const Instruction* def = val->defining_instruction();
                if (def->opcode() == Opcode::func_addr && address_reg_set.count(val)) continue;
                skipped_insts_.insert(def);
            }
        }
    }

    // 5. An add that is not lowered itself (folded into a memory operand's
    // address, whose register part is then the add's operand) computes no
    // lea, so the operand it would have absorbed must be computed after all.
    for (const auto& [user, fused] : lea_fusions) {
        if (skipped_insts_.count(user)) skipped_insts_.erase(fused);
    }
    // 6. A folded address reads its base and index from registers, even when
    // they are operands of an add the address absorbed. Such an operand may
    // be a single-use load that step 3 fused into that add as its memory
    // operand (`load [(load tls.deltas) + (load slot)*8]`): whether or not
    // the add is still emitted, the address reads the value itself, so the
    // load has to produce a register after all. At worst the add reads the
    // same memory a second time.
    for (const Value* v : address_regs) {
        if (!v || !v->is_instruction()) continue;
        const Instruction* def = v->defining_instruction();
        if (def && (def->opcode() == Opcode::load || def->opcode() == Opcode::load_indexed)) {
            skipped_insts_.erase(def);
        }
    }
    // 7. A two-register sum `base + (index << k)` folded into every memory
    // operation that reads it (step 4) is never computed, and each address
    // took the shift as its scale, reading `index` itself: a shift whose
    // only readers are such sums is computed for nothing (`mov; shl` with
    // no reader, three per dense-array cursor). It is skipped too, unless
    // some address reads it as a register part (address_regs).
    std::unordered_map<const Value*, uint32_t> dead_sum_uses;
    for (const auto& [val, fold_count] : folded_uses) {
        if (!val->is_instruction()) continue;
        const Instruction* sum = val->defining_instruction();
        if (!sum || sum->opcode() != Opcode::add || !skipped_insts_.count(sum)) continue;
        auto it = use_count_.find(val);
        if (it == use_count_.end() || it->second != fold_count) continue;
        for (const Value* op : sum->operands()) {
            if (op && op->is_instruction() && op->defining_instruction()->opcode() == Opcode::shl) {
                dead_sum_uses[op]++;
            }
        }
    }
    for (const auto& [shift, n] : dead_sum_uses) {
        const Instruction* def = shift->defining_instruction();
        if (address_reg_set.count(shift) || skipped_insts_.count(def)) continue;
        const ImmIntInfo amount = get_imm_int_info(def->operand(1));
        if (!amount.is_imm || amount.val < 1 || amount.val > 3) continue;
        auto it = use_count_.find(shift);
        if (it != use_count_.end() && it->second == n) skipped_insts_.insert(def);
    }
}

X64ISel::X64ISel()
    : target_(Target::host()), cc_(CallingConvention::for_target(Target::host())) {}

X64ISel::X64ISel(const Target& target)
    : target_(target), cc_(CallingConvention::for_target(target)) {}

X64ISel::X64ISel(const Target& target, const CallingConvention& cc)
    : target_(target), cc_(cc) {}

std::unique_ptr<LirFunction> X64ISel::lower(const Function& mir_fn) {
    auto lir = std::make_unique<LirFunction>();
    lir_fn_ = lir.get();
    mir_fn_ = &mir_fn;
    val_to_vreg_.clear();
    select_constants_.clear();

    lir_fn_->name = std::string(mir_fn.name());
    lir_fn_->return_type = mir_fn.return_type();
    lir_fn_->calling_conv = cc_;
    lir_fn_->x64_avx = avx_;
    const bool is_par_kernel = mir_fn.name().find("_par_k_") != std::string_view::npos;
    if (!is_par_kernel && mir_fn.parent() && mir_fn.parent()->pinned_tls_register()) {
        lir_fn_->reserved_gprs |= reg_mask(kPinnedTlsGpr);
        for (const Module::PinnedConstant& c : mir_fn.parent()->pinned_constants()) {
            lir_fn_->pinned_constants.emplace_back(c.value, c.tls_offset);
        }
    }
    lir_fn_->clear_dead_roots_at_calls = !mir_fn.parent() || !mir_fn.parent()->precise_stack_roots();

    const_cast<Function&>(mir_fn).rebuild_cfg_predecessors();

    // 0. Pre-analyze function to identify fusible comparisons, loads, and immediate folds
    analyze_function(mir_fn);

    // 1. Create all LIR blocks matching MIR blocks
    for (const auto* bb : mir_fn.blocks()) {
        lir_fn_->create_block_with_id(bb->id(), std::string(bb->name()))->cold = bb->is_cold();
    }

    // 2. Allocate VRegs for all block parameters and instructions
    name_tagged_sources(mir_fn);
    for (const auto* bb : mir_fn.blocks()) {
        for (const auto* param : bb->params()) {
            get_or_alloc_vreg(param);
        }
    }

    std::vector<const Instruction*> tagged_reads;
    for (const auto* bb : mir_fn.blocks()) {
        for (const auto* inst : *bb) {
            if (!inst->produces_value()) continue;
            if (skipped_insts_.count(inst)) continue;
            if (inst->opcode() == Opcode::bitcast_i64_tagged) {
                tagged_reads.push_back(inst);
                continue;
            }
            get_or_alloc_vreg(inst->result());
        }
    }
    // The arithmetic an overflow branch makes is the result of the sum it
    // stands for (x64_isel_branch.cpp), which is skipped. In block order,
    // not the map's: its order is the branches' addresses, which differ
    // from one compile to the next (parallel compiles share the arena's
    // chunk cache), and a vreg's number breaks the allocator's ties.
    for (const auto* bb : mir_fn.blocks()) {
        for (const auto* inst : *bb) {
            const auto pb = peeled_branches_.find(inst);
            if (pb != peeled_branches_.end() && pb->second.sum != nullptr) get_or_alloc_vreg(pb->second.sum->result());
        }
    }
    // The bits of a tagged value are its register: a read of them names the
    // value's own register rather than a copy. A copy was a second value,
    // live from the read to its last reader, and the IC miss call reading
    // the receiver as its first argument gave it RDI, so every property
    // check began `mov rdi, <receiver>` on its hit path for the miss's sake.
    // The bits are never live across a GC point (gc_refs.hpp), where the
    // value itself, a root, would be kept current anyway.
    for (const Instruction* inst : tagged_reads) {
        const Value* src = inst->operand(0);
        const bool folded = src->is_instruction() && skipped_insts_.count(src->defining_instruction());
        if (folded) {
            get_or_alloc_vreg(inst->result());
        } else {
            val_to_vreg_[inst->result()] = get_or_alloc_vreg(src);
        }
    }

    // 3. Lower entry block parameters from calling convention registers / stack slots
    lower_entry_parameters(mir_fn);

    // 4. Lower all instructions block by block
    for (const auto* bb : mir_fn.blocks()) {
        lower_block(*bb);
    }

    // 5. Connect the CFG. A MIR edge whose block arguments were lowered into
    // an edge trampoline (linked while lowering) runs through that
    // trampoline; a direct edge too would make the target's parameters look
    // live, undefined, on every path into this block, and a gcref parameter
    // would then be reported to the GC with whatever its home holds.
    std::unordered_set<uint32_t> mir_block_ids;
    for (const auto* bb : mir_fn.blocks()) mir_block_ids.insert(bb->id());
    for (size_t i = 0; i < mir_fn.blocks().size(); ++i) {
        const auto* mir_bb = mir_fn.blocks()[i];
        auto* lir_bb = lir_fn_->blocks[i].get();

        auto jumps_directly_to = [&](uint32_t id) {
            for (const auto& li : lir_bb->instructions) {
                if (li->opcode != LirOpcode::Jmp && li->opcode != LirOpcode::Jcc) continue;
                for (const auto& u : li->uses) {
                    if (u.is_label() && u.label_id == id) return true;
                }
            }
            return false;
        };
        // Through any run of blocks the isel made (a trampoline carrying
        // edge copies, the links of an and-chain).
        auto reached_by_trampoline = [&](const LirBlock* target) {
            std::vector<const LirBlock*> work;
            std::unordered_set<const LirBlock*> seen;
            for (const LirBlock* s : lir_bb->successors) {
                if (!mir_block_ids.count(s->id)) work.push_back(s);
            }
            while (!work.empty()) {
                const LirBlock* s = work.back();
                work.pop_back();
                if (!seen.insert(s).second) continue;
                for (const LirBlock* n : s->successors) {
                    if (n == target) return true;
                    if (!mir_block_ids.count(n->id)) work.push_back(n);
                }
            }
            return false;
        };

        for (const auto* succ : mir_bb->successors()) {
            LirBlock* succ_lir = lir_fn_->get_block_by_id(succ->id());
            if (!succ_lir) continue;
            if (reached_by_trampoline(succ_lir) && !jumps_directly_to(succ_lir->id)) continue;
            link_blocks(*lir_bb, *succ_lir);
        }
    }

    // 6. Record resume table entries and connect CFG edges for resume targets
    auto* lir_entry = lir_fn_->entry_block();
    for (const auto& rp : mir_fn.resume_points()) {
        if (rp.second) {
            lir_fn_->resume_entries.push_back({rp.first, rp.second->id()});
            auto* target_lir = lir_fn_->get_block_by_id(rp.second->id());
            if (lir_entry && target_lir) {
                lir_entry->successors.push_back(target_lir);
                target_lir->predecessors.push_back(lir_entry);
            }
        }
    }

    fold_reserved_register_copies(*lir_fn_, lir_fn_->reserved_gprs);
    fold_pinned_constants(*lir_fn_);
    return lir;
}

VReg X64ISel::get_or_alloc_vreg(const Value* val) {
    if (!val) return VReg{};
    auto it = val_to_vreg_.find(val);
    if (it != val_to_vreg_.end()) {
        return it->second;
    }

    Type t = val->type();
    RegClass rc = (t.is_float() || t.is_vector()) ? RegClass::XMM : RegClass::GPR;
    uint8_t sz = static_cast<uint8_t>(t.size_in_bytes());
    if (sz == 0) sz = 8;
    VReg v = lir_fn_->allocate_vreg(rc, sz, t.is_gcref(), t.is_tagged());
    val_to_vreg_[val] = v;
    return v;
}

VReg X64ISel::get_vreg(const Value* val) const {
    if (!val) return VReg{};
    auto it = val_to_vreg_.find(val);
    if (it != val_to_vreg_.end()) {
        return it->second;
    }
    // A value whose every use the analysis folded has no register. Lowering
    // looks some operands up speculatively, so this is not an error here;
    // an invalid register that reaches an emitted instruction is rejected
    // by the register allocator's rewrite.
    return VReg{};
}

void X64ISel::lower_entry_parameters(const Function& mir_fn) {
    const auto* entry = mir_fn.entry_block();
    if (!entry || entry->params().empty()) return;

    auto* lir_entry = lir_fn_->entry_block();
    if (!lir_entry) return;

    auto pcopy = std::make_unique<LirInst>(LirOpcode::ParallelCopy);
    size_t gpr_idx = 0, xmm_idx = 0;
    for (size_t i = 0; i < entry->param_count(); ++i) {
        const auto* param = entry->param(i);
        VReg param_vreg = get_vreg(param);
        Type t = param->type();
        uint8_t sz = static_cast<uint8_t>(t.size_in_bytes());
        if (sz == 0) sz = 8;

        if (cc_.kind() == CallingConvKind::Win64) {
            if (i < 4) {
                pcopy->add_def(LirOperand::vreg(param_vreg, sz));
                if (t.is_float() || t.is_vector()) {
                    XMM xreg = static_cast<XMM>(i);
                    pcopy->add_use(LirOperand::preg_xmm(xreg, sz), FixedConstraint::xmm(xreg));
                } else {
                    GPR greg = cc_.arg_gpr(i);
                    pcopy->add_use(LirOperand::preg_gpr(greg, sz), FixedConstraint::gpr(greg));
                }
            } else {
                if (t.is_vector()) throw_unsupported("x64 isel (entry)", "vector parameter passed on the stack");
                int32_t disp = static_cast<int32_t>(48 + (i - 4) * 8);
                lir_fn_->frame.has_stack_args = true;
                pcopy->add_def(LirOperand::vreg(param_vreg, sz));
                pcopy->add_use(LirOperand::mem(PReg::gpr(GPR::RBP), disp, sz));
            }
        } else {
            if (t.is_float() || t.is_vector()) {
                if (xmm_idx < cc_.num_arg_xmms()) {
                    XMM xreg = cc_.arg_xmm(xmm_idx++);
                    pcopy->add_def(LirOperand::vreg(param_vreg, sz));
                    pcopy->add_use(LirOperand::preg_xmm(xreg, sz), FixedConstraint::xmm(xreg));
                } else {
                    if (t.is_vector()) throw_unsupported("x64 isel (entry)", "vector parameter passed on the stack");
                    size_t stack_idx = (xmm_idx - cc_.num_arg_xmms()) + (gpr_idx > cc_.num_arg_gprs() ? (gpr_idx - cc_.num_arg_gprs()) : 0);
                    int32_t disp = static_cast<int32_t>(16 + stack_idx * 8);
                    lir_fn_->frame.has_stack_args = true;
                    xmm_idx++;
                    pcopy->add_def(LirOperand::vreg(param_vreg, sz));
                    pcopy->add_use(LirOperand::mem(PReg::gpr(GPR::RBP), disp, sz));
                }
            } else {
                if (gpr_idx < cc_.num_arg_gprs()) {
                    GPR greg = cc_.arg_gpr(gpr_idx++);
                    pcopy->add_def(LirOperand::vreg(param_vreg, sz));
                    pcopy->add_use(LirOperand::preg_gpr(greg, sz), FixedConstraint::gpr(greg));
                } else {
                    size_t stack_idx = (gpr_idx - cc_.num_arg_gprs()) + (xmm_idx > cc_.num_arg_xmms() ? (xmm_idx - cc_.num_arg_xmms()) : 0);
                    int32_t disp = static_cast<int32_t>(16 + stack_idx * 8);
                    lir_fn_->frame.has_stack_args = true;
                    gpr_idx++;
                    pcopy->add_def(LirOperand::vreg(param_vreg, sz));
                    pcopy->add_use(LirOperand::mem(PReg::gpr(GPR::RBP), disp, sz));
                }
            }
        }
    }
    lir_entry->append_inst(std::move(pcopy));
    // No resume dispatch on entry: a resume block is reached only through
    // the resume table (docs/mir_reference.md, "Guard exits"), never by
    // matching an ordinary argument against a resume id.
}

void X64ISel::lower_block(const BasicBlock& bb) {
    auto* lir_bb = lir_fn_->get_block_by_id(bb.id());
    if (!lir_bb) return;

    for (const auto* inst : bb) {
        if (!skipped_insts_.count(inst)) {
            size_t before_count = lir_bb->instructions.size();
            if (!lower_narrow_width_op(*inst, *lir_bb)) {
                const auto widened = widen_narrow_operands(*inst, *lir_bb);
                lower_instruction(*inst, *lir_bb);
                restore_narrow_operands(widened);
            }
            for (size_t i = before_count; i < lir_bb->instructions.size(); ++i) {
                if (lir_bb->instructions[i]) {
                    if (!lir_bb->instructions[i]->loc.is_valid() && inst->loc().is_valid()) {
                        lir_bb->instructions[i]->loc = inst->loc();
                    }
                    if (!lir_bb->instructions[i]->mir_origin) {
                        lir_bb->instructions[i]->mir_origin = inst;
                    }
                }
            }
        }
    }
}

void X64ISel::lower_branch(const Instruction& inst, LirBlock& lir_bb) {
    const auto& target = inst.branch_target();
    if (!target.block) return;

    emit_target_args(lir_bb, target);

    auto jmp_inst = std::make_unique<LirInst>(LirOpcode::Jmp);
    jmp_inst->add_use(LirOperand::label(target.block->id()));
    jmp_inst->mir_origin = &inst;
    lir_bb.append_inst(std::move(jmp_inst));
}

// A compare against an immediate whose other side is a load only that compare
// reads, in the branch's block: `cmp [mem], imm`, the load folded in
// (analyze_function marks it skipped, append_fused_compare reads it in place).
bool X64ISel::fuses_compare_imm_load(const Value* side, const Instruction* user) const {
    if (!side || !side->is_instruction() || side->type().is_float() || side->type().is_vector()) return false;
    const Instruction* load = side->defining_instruction();
    if (!can_fuse_load(load, user)) return false;
    if (load->opcode() == Opcode::load &&
        !match_address(load->operand(0), load->offset(), load->parent(), true).rip_symbol.empty()) {
        return false;
    }
    return true;
}

LirOperand X64ISel::compare_imm_side(const Value* side, uint8_t sz) {
    if (side->is_instruction() && skipped_insts_.count(side->defining_instruction()) &&
        (side->defining_instruction()->opcode() == Opcode::load ||
         side->defining_instruction()->opcode() == Opcode::load_indexed)) {
        return get_load_mem_operand(side->defining_instruction());
    }
    return LirOperand::vreg(get_vreg(side), sz);
}

// The non-constant side of `eq` / `ne` of a 64-bit integer against the
// constant INT64_MIN, or null: append_fused_compare tests it with `cmp x, 1`
// and the overflow flag, so the constant is never materialized for it.
const Value* X64ISel::int64_min_equality_operand(const Instruction& cmp) const {
    if (cmp.opcode() != Opcode::eq && cmp.opcode() != Opcode::ne) return nullptr;
    if (cmp.operand_count() != 2 || !cmp.operand(0) || !cmp.operand(1)) return nullptr;
    if (cmp.operand(0)->type() != Type::i64()) return nullptr;
    const ImmIntInfo a = get_imm_int_info(cmp.operand(0));
    const ImmIntInfo b = get_imm_int_info(cmp.operand(1));
    constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
    if (a.is_imm && b.is_imm) return nullptr;
    if (b.is_imm && b.val == kMin) return cmp.operand(0);
    if (a.is_imm && a.val == kMin) return cmp.operand(1);
    return nullptr;
}

// X64ISel::append_fused_compare lives in x64_isel_cmp.cpp.

void X64ISel::lower_return(const Instruction& inst, LirBlock& lir_bb) {
    if (inst.operand_count() > 0) {
        const auto* ret_val = inst.operand(0);
        VReg ret_vreg = get_vreg(ret_val);
        Type t = ret_val->type();
        uint8_t sz = static_cast<uint8_t>(t.size_in_bytes());
        if (sz == 0) sz = 8;

        if (t.is_float()) {
            LirOpcode ret_mov_op = (sz == 4) ? LirOpcode::Movss : LirOpcode::Movsd;
            auto mov_ret = std::make_unique<LirInst>(ret_mov_op);
            mov_ret->add_def(LirOperand::preg_xmm(XMM::XMM0, sz), FixedConstraint::xmm(XMM::XMM0));
            mov_ret->add_use(LirOperand::vreg(ret_vreg, sz));
            lir_bb.append_inst(std::move(mov_ret));

            auto ret_inst = std::make_unique<LirInst>(LirOpcode::Ret);
            ret_inst->add_use(LirOperand::preg_xmm(XMM::XMM0, sz), FixedConstraint::xmm(XMM::XMM0));
            ret_inst->mir_origin = &inst;
            lir_bb.append_inst(std::move(ret_inst));
            return;
        } else if (t.is_vector()) {
            LirOpcode ret_mov_op = (sz == 32) ? LirOpcode::Vmovaps : LirOpcode::Movaps;
            auto mov_ret = std::make_unique<LirInst>(ret_mov_op);
            mov_ret->add_def(LirOperand::preg_xmm(XMM::XMM0, sz), FixedConstraint::xmm(XMM::XMM0));
            mov_ret->add_use(LirOperand::vreg(ret_vreg, sz));
            lir_bb.append_inst(std::move(mov_ret));

            auto ret_inst = std::make_unique<LirInst>(LirOpcode::Ret);
            ret_inst->add_use(LirOperand::preg_xmm(XMM::XMM0, sz), FixedConstraint::xmm(XMM::XMM0));
            ret_inst->mir_origin = &inst;
            lir_bb.append_inst(std::move(ret_inst));
            return;
        } else {
            auto mov_ret = std::make_unique<LirInst>(sz == 4 ? LirOpcode::Mov32 : LirOpcode::Mov);
            mov_ret->add_def(LirOperand::preg_gpr(GPR::RAX, sz), FixedConstraint::gpr(GPR::RAX));
            mov_ret->add_use(LirOperand::vreg(ret_vreg, sz));
            lir_bb.append_inst(std::move(mov_ret));

            auto ret_inst = std::make_unique<LirInst>(LirOpcode::Ret);
            ret_inst->add_use(LirOperand::preg_gpr(GPR::RAX, sz), FixedConstraint::gpr(GPR::RAX));
            ret_inst->mir_origin = &inst;
            lir_bb.append_inst(std::move(ret_inst));
            return;
        }
    }

    auto ret_inst = std::make_unique<LirInst>(LirOpcode::Ret);
    ret_inst->mir_origin = &inst;
    lir_bb.append_inst(std::move(ret_inst));
}

std::unique_ptr<LirFunction> lower_to_x64_lir(
    const Function& mir_fn,
    const Target& target,
    const CallingConvention& cc
) {
    X64ISel isel(target, cc);
    return isel.lower(mir_fn);
}

} // namespace brass::x64
