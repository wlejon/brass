#include <brass/mir/select_opt.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/gc_refs.hpp>
#include <brass/mir/verifier.hpp>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>

namespace brass {

namespace {

bool as_const_int(const Value* v, int64_t& out) {
    const Instruction* def = (v && v->is_instruction()) ? v->defining_instruction() : nullptr;
    if (!def) return false;
    if (def->opcode() == Opcode::iconst_i32) {
        out = static_cast<int64_t>(def->imm_i32());
        return true;
    }
    if (def->opcode() == Opcode::iconst_i64) {
        out = def->imm_i64();
        return true;
    }
    return false;
}

bool is_safe_for_select_hoist(const Instruction* inst) {
    if (!inst) return false;
    if (inst->has_side_effects() || inst->is_terminator() || inst->is_call()) {
        return false;
    }
    if (inst->produces_value() && is_derived_gcref(inst->result())) {
        return false;
    }
    Opcode op = inst->opcode();
    switch (op) {
        case Opcode::iconst_i32:
        case Opcode::iconst_i64:
        case Opcode::fconst_f64:
        case Opcode::patchable_const_i32:
        case Opcode::patchable_const_i64:
        case Opcode::sext_i64:
        case Opcode::zext_i64:
        case Opcode::trunc_i32:
        case Opcode::add:
        case Opcode::sub:
        case Opcode::mul:
        case Opcode::neg:
        case Opcode::and_:
        case Opcode::or_:
        case Opcode::xor_:
        case Opcode::shl:
        case Opcode::lshr:
        case Opcode::ashr:
        case Opcode::not_:
        case Opcode::clz:
        case Opcode::ctz:
        case Opcode::popcnt:
        case Opcode::eq:
        case Opcode::ne:
        case Opcode::slt:
        case Opcode::ult:
        case Opcode::sle:
        case Opcode::ule:
        case Opcode::sgt:
        case Opcode::ugt:
        case Opcode::sge:
        case Opcode::uge:
        case Opcode::select:
            return true;
        case Opcode::sdiv:
        case Opcode::udiv:
        case Opcode::smod:
        case Opcode::umod: {
            // Div/mod is only safe to hoist if divisor is non-zero constant
            // (and not -1 for signed div/mod, which traps on INT_MIN / -1).
            if (inst->operand_count() >= 2 && inst->operand(1)) {
                const Value* denom = inst->operand(1);
                if (denom->is_instruction()) {
                    const Instruction* ddef = denom->defining_instruction();
                    if (ddef) {
                        int64_t c = 0;
                        bool is_const = false;
                        if (ddef->opcode() == Opcode::iconst_i32) {
                            c = static_cast<int64_t>(ddef->imm_i32());
                            is_const = true;
                        } else if (ddef->opcode() == Opcode::iconst_i64) {
                            c = ddef->imm_i64();
                            is_const = true;
                        }
                        if (is_const) {
                            if (c == 0) return false;
                            if ((op == Opcode::sdiv || op == Opcode::smod) && c == -1) return false;
                            return true;
                        }
                    }
                }
            }
            return false;
        }
        default:
            return false;
    }
}

bool is_valid_branch_arm(
    BasicBlock* arm,
    BasicBlock* pred,
    BasicBlock* join,
    size_t max_insts,
    const std::unordered_set<BasicBlock*>& resume_targets
) {
    if (!arm || arm == pred || arm == join) return false;
    if (resume_targets.count(arm) > 0) return false;
    // A cold arm is one the front end says the branch almost never takes: a
    // select would compute it on every pass for a branch that predicts.
    if (arm->is_cold()) return false;
    if (arm->predecessors().size() != 1 || arm->predecessors()[0] != pred) return false;
    if (arm->successors().size() != 1 || arm->successors()[0] != join) return false;

    Instruction* term = arm->terminator();
    if (!term || term->opcode() != Opcode::br) return false;
    if (term->branch_target().block != join) return false;
    if (term->branch_target().args.size() != join->param_count()) return false;
    for (const Value* arg : term->branch_target().args) {
        if (arg && is_derived_gcref(arg)) return false;
    }

    size_t count = 0;
    for (Instruction* inst = arm->head(); inst != nullptr; inst = inst->next()) {
        if (inst == term) break;
        if (!is_safe_for_select_hoist(inst)) return false;
        if (++count > max_insts) return false;
    }
    return true;
}

void hoist_block_instructions(
    BasicBlock* from_bb,
    BasicBlock* to_bb,
    Instruction* insert_before,
    const std::vector<Value*>& branch_args,
    std::unordered_map<Value*, Value*>& val_map
) {
    // Map block parameters of from_bb to branch_args
    for (size_t i = 0; i < from_bb->param_count() && i < branch_args.size(); ++i) {
        val_map[from_bb->param(i)] = branch_args[i];
    }

    Instruction* cur = from_bb->head();
    Instruction* term = from_bb->terminator();

    while (cur && cur != term) {
        Instruction* next = cur->next();
        from_bb->remove_instruction(cur);

        // Remap operands
        for (size_t op_i = 0; op_i < cur->operand_count(); ++op_i) {
            Value* op = cur->operand(op_i);
            if (op) {
                auto it = val_map.find(op);
                if (it != val_map.end()) {
                    cur->set_operand(op_i, it->second);
                }
            }
        }

        to_bb->insert_before(cur, insert_before);
        cur = next;
    }
}

bool is_post_load_cast(Opcode op) {
    switch (op) {
        case Opcode::bitcast_i64_f64:
        case Opcode::bitcast_f64_i64:
        case Opcode::bitcast_i32_f32:
        case Opcode::bitcast_f32_i32:
        case Opcode::bitcast_i64_tagged:
        case Opcode::bitcast_tagged_i64:
        case Opcode::sext_i64:
        case Opcode::zext_i64:
        case Opcode::trunc_i32:
            return true;
        default:
            return false;
    }
}

struct LoadArmInfo {
    Instruction* load_inst = nullptr;
    std::vector<Instruction*> pre_insts;
    std::vector<Instruction*> post_chain;
    Value* final_val = nullptr;
};

bool analyze_load_arm(
    BasicBlock* arm,
    BasicBlock* pred,
    BasicBlock* join,
    size_t max_insts,
    const std::unordered_set<BasicBlock*>& resume_targets,
    LoadArmInfo& out
) {
    if (!arm || arm == pred || arm == join) return false;
    if (resume_targets.count(arm) > 0) return false;
    if (arm->is_cold()) return false;
    if (arm->predecessors().size() != 1 || arm->predecessors()[0] != pred) return false;
    if (arm->successors().size() != 1 || arm->successors()[0] != join) return false;

    Instruction* term = arm->terminator();
    if (!term || term->opcode() != Opcode::br) return false;
    if (term->branch_target().block != join) return false;
    if (term->branch_target().args.size() != join->param_count()) return false;
    if (join->param_count() == 0) return false;
    for (const Value* arg : term->branch_target().args) {
        if (arg && is_derived_gcref(arg)) return false;
    }

    size_t count = 0;
    const size_t limit = std::min<size_t>(max_insts + 2, 8);
    Value* chain_val = nullptr;
    for (Instruction* inst = arm->head(); inst != nullptr; inst = inst->next()) {
        if (inst == term) break;
        if (++count > limit) return false;
        Opcode op = inst->opcode();
        if (!out.load_inst) {
            if (op == Opcode::load || op == Opcode::load_indexed) {
                if (!inst->produces_value()) return false;
                if (inst->type().is_vector() || is_derived_gcref(inst->result())) return false;
                out.load_inst = inst;
                chain_val = inst->result();
            } else if (is_safe_for_select_hoist(inst)) {
                out.pre_insts.push_back(inst);
            } else {
                return false;
            }
        } else {
            if (is_post_load_cast(op) && inst->operand_count() == 1 &&
                inst->operand(0) == chain_val && inst->produces_value() &&
                !is_derived_gcref(inst->result())) {
                out.post_chain.push_back(inst);
                chain_val = inst->result();
            } else {
                return false;
            }
        }
    }
    if (!out.load_inst || !chain_val) return false;

    // Intermediate values of the load chain must not escape directly as join args
    // if further casts follow (only final_val may be passed out).
    for (const Value* arg : term->branch_target().args) {
        if (arg == out.load_inst->result() && !out.post_chain.empty()) return false;
        for (size_t i = 0; i + 1 < out.post_chain.size(); ++i) {
            if (arg == out.post_chain[i]->result()) return false;
        }
    }
    out.final_val = chain_val;
    return true;
}

bool try_if_convert_load_diamond(
    Function& fn,
    BasicBlock* pred_bb,
    Instruction* term,
    BasicBlock* true_bb,
    BasicBlock* false_bb,
    BasicBlock* join_bb,
    size_t max_instructions_per_branch,
    const std::unordered_set<BasicBlock*>& resume_targets
) {
    LoadArmInfo t_info;
    LoadArmInfo f_info;
    if (!analyze_load_arm(true_bb, pred_bb, join_bb, max_instructions_per_branch, resume_targets, t_info) ||
        !analyze_load_arm(false_bb, pred_bb, join_bb, max_instructions_per_branch, resume_targets, f_info)) {
        return false;
    }

    Instruction* t_load = t_info.load_inst;
    Instruction* f_load = f_info.load_inst;
    if (t_load->opcode() != f_load->opcode()) return false;
    if (t_load->type() != f_load->type() || t_load->memory_type() != f_load->memory_type()) return false;
    if (t_info.post_chain.size() != f_info.post_chain.size()) return false;
    for (size_t i = 0; i < t_info.post_chain.size(); ++i) {
        if (t_info.post_chain[i]->opcode() != f_info.post_chain[i]->opcode() ||
            t_info.post_chain[i]->type() != f_info.post_chain[i]->type()) {
            return false;
        }
    }

    Instruction* true_term = true_bb->terminator();
    Instruction* false_term = false_bb->terminator();
    bool uses_load_pair = false;
    for (size_t p_i = 0; p_i < join_bb->param_count(); ++p_i) {
        Value* vt = true_term->branch_target().args[p_i];
        Value* vf = false_term->branch_target().args[p_i];
        const bool is_t = (vt == t_info.final_val);
        const bool is_f = (vf == f_info.final_val);
        if (is_t != is_f) return false;
        if (is_t) uses_load_pair = true;
    }
    if (!uses_load_pair) return false;

    auto resolve_in_arm = [](BasicBlock* arm, const std::vector<Value*>& br_args, Value* v) -> Value* {
        for (size_t i = 0; i < arm->param_count() && i < br_args.size(); ++i) {
            if (arm->param(i) == v) return br_args[i];
        }
        return v;
    };

    const Opcode load_op = t_load->opcode();
    if (load_op == Opcode::load) {
        if (t_load->operand_count() < 1 || f_load->operand_count() < 1) return false;
        Value* bt = resolve_in_arm(true_bb, term->true_target().args, t_load->operand(0));
        Value* bf = resolve_in_arm(false_bb, term->false_target().args, f_load->operand(0));
        if (!bt || !bf || bt->type() != bf->type()) return false;
        if (is_derived_gcref(bt) || is_derived_gcref(bf)) return false;
        if (t_load->offset() != f_load->offset() && bt->type() != Type::i64()) return false;
    } else if (load_op == Opcode::load_indexed) {
        if (t_load->operand_count() < 2 || f_load->operand_count() < 2) return false;
        if (t_load->scale() != f_load->scale() || t_load->offset() != f_load->offset()) return false;
        Value* bt = resolve_in_arm(true_bb, term->true_target().args, t_load->operand(0));
        Value* bf = resolve_in_arm(false_bb, term->false_target().args, f_load->operand(0));
        Value* it = resolve_in_arm(true_bb, term->true_target().args, t_load->operand(1));
        Value* if_ = resolve_in_arm(false_bb, term->false_target().args, f_load->operand(1));
        if (!bt || !bf || !it || !if_) return false;
        if (bt->type() != bf->type() || it->type() != if_->type()) return false;
        if (is_derived_gcref(bt) || is_derived_gcref(bf)) return false;
        if (bt != bf && it != if_) return false;
    } else {
        return false;
    }

    // Hoist the safe pre-load instructions from both arms into pred_bb.
    std::unordered_map<Value*, Value*> val_map;
    auto hoist_pre = [&](BasicBlock* arm, const std::vector<Value*>& br_args, const std::vector<Instruction*>& pre) {
        for (size_t i = 0; i < arm->param_count() && i < br_args.size(); ++i) {
            val_map[arm->param(i)] = br_args[i];
        }
        for (Instruction* inst : pre) {
            arm->remove_instruction(inst);
            for (size_t op_i = 0; op_i < inst->operand_count(); ++op_i) {
                Value* op = inst->operand(op_i);
                if (op) {
                    auto it = val_map.find(op);
                    if (it != val_map.end()) inst->set_operand(op_i, it->second);
                }
            }
            pred_bb->insert_before(inst, term);
        }
    };
    hoist_pre(true_bb, term->true_target().args, t_info.pre_insts);
    hoist_pre(false_bb, term->false_target().args, f_info.pre_insts);

    auto remap = [&](Value* v) -> Value* {
        auto it = val_map.find(v);
        return it != val_map.end() ? it->second : v;
    };

    Value* cond = term->operand(0);
    Builder b(*fn.parent());
    b.set_function(&fn);
    b.position_before(term);

    Value* merged_load = nullptr;
    if (load_op == Opcode::load) {
        Value* bt = remap(t_load->operand(0));
        Value* bf = remap(f_load->operand(0));
        int32_t off = t_load->offset();
        if (t_load->offset() != f_load->offset()) {
            if (t_load->offset() != 0) bt = b.build_add(bt, b.build_iconst_i64(t_load->offset()));
            if (f_load->offset() != 0) bf = b.build_add(bf, b.build_iconst_i64(f_load->offset()));
            off = 0;
        }
        Value* sel_addr = (bt == bf) ? bt : b.build_select(cond, bt, bf);
        merged_load = b.build_load(t_load->type(), sel_addr, off);
    } else {
        Value* bt = remap(t_load->operand(0));
        Value* bf = remap(f_load->operand(0));
        Value* it = remap(t_load->operand(1));
        Value* if_ = remap(f_load->operand(1));
        Value* sel_base = (bt == bf) ? bt : b.build_select(cond, bt, bf);
        Value* sel_idx = (it == if_) ? it : b.build_select(cond, it, if_);
        merged_load = b.build_load_indexed(t_load->type(), sel_base, sel_idx, t_load->scale(), t_load->offset());
    }

    Instruction* ml_inst = merged_load->defining_instruction();
    ml_inst->set_memory_type(t_load->memory_type());
    ml_inst->set_alias_class(t_load->alias_class() == f_load->alias_class() ? t_load->alias_class() : 0);
    ml_inst->set_non_trapping_load(t_load->non_trapping_load() && f_load->non_trapping_load());
    ml_inst->set_non_moving_load(t_load->non_moving_load() && f_load->non_moving_load());
    ml_inst->set_checked_load(t_load->checked_load() || f_load->checked_load());

    // Move the shared post-load cast chain from true_bb onto merged_load.
    Value* cur_val = merged_load;
    for (Instruction* cast_inst : t_info.post_chain) {
        true_bb->remove_instruction(cast_inst);
        cast_inst->set_operand(0, cur_val);
        pred_bb->insert_before(cast_inst, term);
        cur_val = cast_inst->result();
    }

    std::vector<Value*> join_args;
    join_args.reserve(join_bb->param_count());
    for (size_t p_i = 0; p_i < join_bb->param_count(); ++p_i) {
        Value* vt = true_term->branch_target().args[p_i];
        Value* vf = false_term->branch_target().args[p_i];
        if (vt == t_info.final_val && vf == f_info.final_val) {
            join_args.push_back(cur_val);
            continue;
        }
        vt = remap(vt);
        vf = remap(vf);
        join_args.push_back(vt == vf ? vt : b.build_select(cond, vt, vf));
    }

    b.position_before(term);
    b.build_br(join_bb, join_args);
    pred_bb->remove_instruction(term);
    fn.remove_block(true_bb);
    fn.remove_block(false_bb);
    return true;
}

} // namespace

bool simplify_cfg_diamonds(Function& fn, size_t max_instructions_per_branch) {
    bool any_changed = false;
    bool progress = true;
    std::unordered_set<BasicBlock*> resume_targets;
    for (const auto& rp : fn.resume_points()) {
        if (rp.second) {
            resume_targets.insert(rp.second);
        }
    }

    while (progress) {
        progress = false;
        fn.rebuild_cfg_predecessors();

        for (size_t b_idx = 0; b_idx < fn.blocks().size(); ++b_idx) {
            BasicBlock* pred_bb = fn.blocks()[b_idx];
            if (!pred_bb) continue;

            Instruction* term = pred_bb->terminator();
            if (!term || term->opcode() != Opcode::br_if) continue;

            Value* cond = term->operand(0);
            if (!cond) continue;

            BasicBlock* true_bb = term->true_target().block;
            BasicBlock* false_bb = term->false_target().block;
            if (!true_bb || !false_bb || true_bb == false_bb) continue;

            // Pattern 1: Full Diamond (pred -> true_bb/false_bb -> join_bb)
            Instruction* true_term = true_bb->terminator();
            Instruction* false_term = false_bb->terminator();

            if (true_term && false_term &&
                true_term->opcode() == Opcode::br && false_term->opcode() == Opcode::br) {

                BasicBlock* join_bb = true_term->branch_target().block;
                if (join_bb && join_bb == false_term->branch_target().block &&
                    join_bb != pred_bb && join_bb != true_bb && join_bb != false_bb) {

                    if (is_valid_branch_arm(true_bb, pred_bb, join_bb, max_instructions_per_branch, resume_targets) &&
                        is_valid_branch_arm(false_bb, pred_bb, join_bb, max_instructions_per_branch, resume_targets)) {

                        Builder b(*fn.parent());
                        b.set_function(&fn);

                        std::unordered_map<Value*, Value*> val_map;
                        hoist_block_instructions(true_bb, pred_bb, term, term->true_target().args, val_map);
                        hoist_block_instructions(false_bb, pred_bb, term, term->false_target().args, val_map);

                        b.position_before(term);

                        std::vector<Value*> join_args;
                        join_args.reserve(join_bb->param_count());

                        for (size_t p_i = 0; p_i < join_bb->param_count(); ++p_i) {
                            Value* v_true = true_term->branch_target().args[p_i];
                            Value* v_false = false_term->branch_target().args[p_i];

                            if (val_map.count(v_true)) v_true = val_map[v_true];
                            if (val_map.count(v_false)) v_false = val_map[v_false];

                            if (v_true == v_false) {
                                join_args.push_back(v_true);
                            } else {
                                int64_t tc = 0;
                                int64_t fc = 0;
                                const Instruction* cdef = (cond && cond->is_instruction()) ? cond->defining_instruction() : nullptr;
                                if (cdef && is_comparison(cdef->opcode()) && v_true && v_false &&
                                    v_true->type() == cond->type() && v_false->type() == cond->type() &&
                                    as_const_int(v_true, tc) && as_const_int(v_false, fc) &&
                                    ((tc == 1 && fc == 0) || (tc == 0 && fc == 1))) {
                                    if (tc == 1) {
                                        join_args.push_back(cond);
                                    } else {
                                        Value* zero = cond->type() == Type::i32() ? b.build_iconst_i32(0) : b.build_iconst_i64(0);
                                        join_args.push_back(b.build_eq(cond, zero));
                                    }
                                } else {
                                    Value* sel = b.build_select(cond, v_true, v_false);
                                    join_args.push_back(sel);
                                }
                            }
                        }

                        // Replace br_if with unconditional br to join_bb
                        b.build_br(join_bb, join_args);
                        pred_bb->remove_instruction(term);

                        // Remove true_bb and false_bb from function
                        fn.remove_block(true_bb);
                        fn.remove_block(false_bb);

                        progress = true;
                        any_changed = true;
                        break;
                    }
                    if (try_if_convert_load_diamond(fn, pred_bb, term, true_bb, false_bb, join_bb,
                                                    max_instructions_per_branch, resume_targets)) {
                        progress = true;
                        any_changed = true;
                        break;
                    }
                }
            }
        }
    }

    if (any_changed) {
        fn.rebuild_cfg_predecessors();
    }
    return any_changed;
}

} // namespace brass
