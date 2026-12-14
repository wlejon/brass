#include <brass/mir/cfg_simplify.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/uses.hpp>
#include <memory>
#include <vector>
#include <unordered_set>
#include <algorithm>

namespace brass {

namespace {

// Rarely run, as block layout reads it (codegen/block_layout.cpp): the flag,
// or a "cold" in the name, which is how a front end that builds no profile
// names its misses and slow paths.
bool cold_hint(const BasicBlock* bb) {
    return bb && (bb->is_cold() || bb->name().find("cold") != std::string_view::npos);
}

void for_each_target_pointing_to(Instruction* term, BasicBlock* target_bb, auto&& fn) {
    if (!term || !target_bb) return;
    for_each_edge(*term, [&](BranchTarget& bt) {
        if (bt.block == target_bb) fn(bt);
    });
}

class CfgSimplifier {
public:
    CfgSimplifier(Function& fn, const CfgSimplifyOptions& options)
        : fn_(fn), options_(options),
          forward_(fn.current_next_value_id()),
          reachable_(fn.current_next_block_id()) {
        for (const auto& rp : fn_.resume_points()) {
            if (rp.second) {
                resume_targets_.insert(rp.second);
            }
        }
    }

    bool run() {
        if (fn_.blocks().empty() || !fn_.entry_block()) {
            return false;
        }

        bool overall_changed = false;
        size_t iter = 0;
        while (iter < options_.max_iterations) {
            bool iter_changed = false;

            if (options_.enable_branch_simplify) {
                if (simplify_branches()) {
                    iter_changed = true;
                    if (options_.enable_dead_block_removal) {
                        iter_changed |= remove_unreachable_blocks();
                    }
                } else if (iter == 0 && options_.enable_dead_block_removal) {
                    iter_changed |= remove_unreachable_blocks();
                }
            } else if (iter == 0 && options_.enable_dead_block_removal) {
                iter_changed |= remove_unreachable_blocks();
            }

            if (options_.enable_param_elimination) {
                iter_changed |= eliminate_dead_block_params();
            }

            bool tramp_changed = false;
            if (options_.enable_trampoline_elimination) {
                tramp_changed = eliminate_trampolines();
                iter_changed |= tramp_changed;
            }

            if (tramp_changed && options_.enable_dead_block_removal) {
                iter_changed |= remove_unreachable_blocks();
            }

            if (options_.enable_block_merge) {
                iter_changed |= merge_linear_blocks();
            }

            if (iter_changed) {
                fn_.rebuild_cfg_predecessors();
            }

            if (options_.enable_branch_simplify && options_.enable_switch_formation) {
                if (fold_switch_chains()) {
                    use_counts_valid_ = false;
                    fn_.rebuild_cfg_predecessors();
                    iter_changed = true;
                }
            }

            if (!iter_changed) {
                break;
            }
            overall_changed = true;
            iter++;
        }

        return overall_changed;
    }

private:
    Function& fn_;
    const CfgSimplifyOptions& options_;
    std::unordered_set<BasicBlock*> resume_targets_;

    // Block parameters this step has replaced, and by what. The uses are
    // rewritten in one sweep when the step ends (`apply_forwarding`) instead
    // of a whole-function `replace_all_uses` per parameter, which made the
    // pass parameters x instructions: seconds on a bundled library's
    // fourteen-thousand-block top level. Until the sweep a use may still name
    // a replaced parameter, so every value the step READS goes through
    // `resolve`, which answers what the eager rewrite would have left there.
    DenseIdMap<Value, Value*> forward_;
    // Uses per value, as they stand with `forward_` applied: moved to the
    // replacement when a parameter is forwarded, dropped with an edge
    // argument. What `count_uses` over the whole function answered, without
    // the walk.
    UseCounts use_counts_;
    bool use_counts_valid_ = false;
    DenseIdMap<BasicBlock, uint8_t> reachable_;

    void ensure_use_counts() {
        if (!use_counts_valid_) {
            compute_use_counts_into(fn_, use_counts_);
            use_counts_valid_ = true;
        }
    }

    Value* resolve(Value* v) const {
        while (v) {
            Value* const* next = forward_.find(v);
            if (!next) break;
            v = *next;
        }
        return v;
    }

    void forward(Value* from, Value* to) {
        to = resolve(to);
        if (!from || !to || from == to) return;
        forward_[from] = to;
        if (use_counts_valid_) {
            if (uint32_t* moved = use_counts_.find(from)) {
                const uint32_t n = *moved;
                *moved = 0;
                use_counts_[to] += n;
            }
        }
    }

    void drop_use(Value* v) {
        if (!use_counts_valid_) return;
        v = resolve(v);
        if (!v) return;
        if (uint32_t* n = use_counts_.find(v); n && *n > 0) --*n;
    }

    void apply_forwarding() {
        if (forward_.empty()) return;
        for (BasicBlock* bb : fn_.blocks()) {
            if (!bb) continue;
            for (Instruction* inst : *bb) {
                if (!inst) continue;
                for_each_use_slot(*inst, [&](Value*& slot) {
                    if (slot) {
                        if (Value* const* next = forward_.find(slot)) slot = resolve(*next);
                    }
                });
            }
        }
        forward_.clear();
    }

    bool simplify_branches() {
        bool changed = false;

        for (BasicBlock* bb : fn_.blocks()) {
            if (!bb) continue;
            Instruction* term = bb->terminator();
            if (!term) continue;

            if (term->opcode() == Opcode::br_if) {
                Value* cond = term->operand(0);
                Instruction* def = cond ? cond->defining_instruction() : nullptr;

                if (def && def->opcode() == Opcode::iconst_i32) {
                    int32_t val = def->imm_i32();
                    BranchTarget target = (val != 0) ? term->true_target() : term->false_target();
                    if (use_counts_valid_) {
                        drop_use(cond);
                        const BranchTarget& dropped = (val != 0) ? term->false_target() : term->true_target();
                        for (Value* a : dropped.args) drop_use(a);
                    }
                    term->set_opcode(Opcode::br);
                    term->true_target() = BranchTarget();
                    term->false_target() = BranchTarget();
                    term->set_branch_target(std::move(target));
                    term->operands().clear();
                    if (options_.stats) options_.stats->branches_simplified++;
                    changed = true;
                } else if (term->true_target().block == term->false_target().block &&
                           term->true_target().args == term->false_target().args) {
                    BranchTarget target = term->true_target();
                    if (use_counts_valid_) {
                        drop_use(cond);
                        for (Value* a : term->false_target().args) drop_use(a);
                    }
                    term->set_opcode(Opcode::br);
                    term->true_target() = BranchTarget();
                    term->false_target() = BranchTarget();
                    term->set_branch_target(std::move(target));
                    term->operands().clear();
                    if (options_.stats) options_.stats->branches_simplified++;
                    changed = true;
                }
            } else if (term->opcode() == Opcode::switch_) {
                Value* sel = term->operand(0);
                Instruction* def = sel ? sel->defining_instruction() : nullptr;

                if (def && (def->opcode() == Opcode::iconst_i32 || def->opcode() == Opcode::iconst_i64)) {
                    int64_t val = (def->opcode() == Opcode::iconst_i32) ? def->imm_i32() : def->imm_i64();
                    BranchTarget chosen = term->default_target();
                    for (const auto& sc : term->switch_cases()) {
                        if (sc.value == val) {
                            chosen = sc.target;
                            break;
                        }
                    }
                    term->set_opcode(Opcode::br);
                    term->set_branch_target(std::move(chosen));
                    term->switch_cases().clear();
                    term->operands().clear();
                    use_counts_valid_ = false;
                    if (options_.stats) options_.stats->branches_simplified++;
                    changed = true;
                }
            }
        }

        return changed;
    }

    bool remove_unreachable_blocks() {
        bool changed = false;
        reachable_.clear();
        reachable_.reserve(fn_.current_next_block_id());
        std::vector<BasicBlock*> worklist;
        worklist.reserve(fn_.block_count());

        BasicBlock* entry = fn_.entry_block();
        if (entry) {
            reachable_.insert(entry, 1);
            worklist.push_back(entry);
        }

        for (BasicBlock* r_target : resume_targets_) {
            if (r_target && reachable_.insert(r_target, 1)) {
                worklist.push_back(r_target);
            }
        }

        while (!worklist.empty()) {
            BasicBlock* curr = worklist.back();
            worklist.pop_back();

            for (BasicBlock* succ : curr->successors()) {
                if (succ && reachable_.insert(succ, 1)) {
                    worklist.push_back(succ);
                }
            }
        }

        std::vector<BasicBlock*> to_remove;
        for (BasicBlock* bb : fn_.blocks()) {
            if (bb && !reachable_.contains(bb)) {
                to_remove.push_back(bb);
            }
        }

        if (!to_remove.empty()) {
            std::unordered_set<BasicBlock*> dead_set(to_remove.begin(), to_remove.end());
            for (BasicBlock* bb : to_remove) {
                if (use_counts_valid_) {
                    for (Instruction* inst : *bb) {
                        if (inst) for_each_use(*inst, [&](Value* v) { drop_use(v); });
                    }
                }
                for (BasicBlock* succ : bb->successors()) {
                    if (succ) {
                        succ->remove_predecessor(bb);
                    }
                }
            }
            fn_.remove_blocks(dead_set);
            if (options_.stats) options_.stats->blocks_removed += to_remove.size();
            changed = true;
        }

        return changed;
    }

    bool eliminate_dead_block_params() {
        bool any_candidate = false;
        for (BasicBlock* bb : fn_.blocks()) {
            if (bb && bb != fn_.entry_block() && bb->param_count() > 0 &&
                resume_targets_.find(bb) == resume_targets_.end()) {
                any_candidate = true;
                break;
            }
        }
        if (!any_candidate) return false;
        bool changed = false;
        ensure_use_counts();
        struct Sweep {
            CfgSimplifier& self;
            ~Sweep() {
                self.apply_forwarding();
            }
        } sweep{*this};

        for (BasicBlock* bb : fn_.blocks()) {
            if (!bb || bb == fn_.entry_block() || resume_targets_.find(bb) != resume_targets_.end()) {
                continue;
            }
            if (bb->param_count() == 0) continue;

            // Case A: Block has a single predecessor
            if (bb->predecessors().size() == 1) {
                BasicBlock* pred = bb->predecessors().front();
                Instruction* term = pred ? pred->terminator() : nullptr;
                if (term) {
                    BranchTarget* single_bt = nullptr;
                    size_t target_count = 0;
                    for_each_edge(*term, [&](BranchTarget& bt) {
                        if (bt.block == bb) {
                            single_bt = &bt;
                            ++target_count;
                        }
                    });

                    if (target_count == 1) {
                        BranchTarget* bt = single_bt;
                        if (bt->args.size() == bb->param_count()) {
                            for (size_t i = 0; i < bb->param_count(); ++i) {
                                drop_use(bt->args[i]);
                                forward(bb->param(i), bt->args[i]);
                            }
                            bt->args.clear();
                            if (options_.stats) options_.stats->params_removed += bb->param_count();
                            bb->params().clear();
                            changed = true;
                            continue;
                        }
                    }
                }
            }

            // Case B: Filter unused parameters or parameters where all incoming edges pass the same value
            std::vector<bool> keep_param(bb->param_count(), true);
            bool any_param_removed = false;

            for (size_t i = 0; i < bb->param_count(); ++i) {
                Value* param = bb->param(i);
                const size_t use_count = use_counts_.value_or(param, 0);
                if (use_count == 0) {
                    keep_param[i] = false;
                    any_param_removed = true;
                    continue;
                }

                Value* common_val = nullptr;
                bool all_same = !bb->predecessors().empty();
                for (BasicBlock* pred : bb->predecessors()) {
                    Instruction* term = pred ? pred->terminator() : nullptr;
                    if (!term) { all_same = false; break; }
                    for_each_target_pointing_to(term, bb, [&](BranchTarget& bt) {
                        if (i < bt.args.size()) {
                            Value* arg = resolve(bt.args[i]);
                            if (arg == param) return;
                            if (!common_val) {
                                common_val = arg;
                            } else if (common_val != arg) {
                                all_same = false;
                            }
                        } else {
                            all_same = false;
                        }
                    });
                    if (!all_same) break;
                }

                if (all_same && common_val && common_val != param) {
                    forward(param, common_val);
                    keep_param[i] = false;
                    any_param_removed = true;
                }
            }

            if (any_param_removed) {
                std::vector<Value*> new_params;
                for (size_t i = 0; i < bb->param_count(); ++i) {
                    if (keep_param[i]) {
                        new_params.push_back(bb->param(i));
                    } else {
                        if (options_.stats) options_.stats->params_removed++;
                    }
                }
                bb->params() = std::move(new_params);
                // A kept parameter after a removed one moves down: its
                // recorded index must follow, or a pass that reads edge
                // arguments by param_index() reads past them (loop fusion
                // faulted on exactly that).
                for (size_t k = 0; k < bb->param_count(); ++k) {
                    bb->params()[k]->set_block_param(bb, static_cast<uint32_t>(k));
                }

                for (BasicBlock* pred : bb->predecessors()) {
                    Instruction* term = pred ? pred->terminator() : nullptr;
                    if (!term) continue;
                    for_each_target_pointing_to(term, bb, [&](BranchTarget& bt) {
                        std::vector<Value*> new_args;
                        for (size_t i = 0; i < bt.args.size(); ++i) {
                            if (i < keep_param.size() && keep_param[i]) {
                                new_args.push_back(bt.args[i]);
                            } else {
                                drop_use(bt.args[i]);
                            }
                        }
                        bt.args = std::move(new_args);
                    });
                }
                changed = true;
            }
        }

        // Multi-block loop-invariant block parameter cycles: e.g. header(p) <-> latch(q)
        // fed by a single dominating external value ext.
        if (fn_.blocks().size() > 1) {
            std::unique_ptr<DominatorTree> dom;
            std::vector<Value*> order;
            order.reserve(64);
            for (BasicBlock* bb : fn_.blocks()) {
                if (!bb || bb == fn_.entry_block() || bb->param_count() == 0 ||
                    resume_targets_.count(bb) || bb->predecessors().empty()) {
                    continue;
                }
                for (Value* param : bb->params()) {
                    if (!param || forward_.contains(param) || use_counts_.value_or(param, 0) == 0) continue;
                    order.clear();
                    order.push_back(param);
                    Value* ext = nullptr;
                    bool ok = true;
                    for (size_t q = 0; q < order.size() && ok; ++q) {
                        Value* cur_p = order[q];
                        BasicBlock* cur_bb = cur_p->defining_block();
                        const uint32_t cur_idx = cur_p->param_index();
                        if (!cur_bb || cur_bb == fn_.entry_block() || resume_targets_.count(cur_bb) ||
                            cur_bb->predecessors().empty()) {
                            ok = false;
                            break;
                        }
                        for (BasicBlock* pred : cur_bb->predecessors()) {
                            Instruction* term = pred ? pred->terminator() : nullptr;
                            if (!term) {
                                ok = false;
                                break;
                            }
                            for_each_target_pointing_to(term, cur_bb, [&](BranchTarget& bt) {
                                if (!ok) return;
                                if (cur_idx >= bt.args.size()) {
                                    ok = false;
                                    return;
                                }
                                Value* arg = resolve(bt.args[cur_idx]);
                                if (!arg) {
                                    ok = false;
                                    return;
                                }
                                if (arg == cur_p || std::find(order.begin(), order.end(), arg) != order.end()) return;
                                BasicBlock* arg_bb = arg->is_block_param() ? arg->defining_block() : nullptr;
                                if (arg_bb && arg_bb != fn_.entry_block() && !resume_targets_.count(arg_bb) &&
                                    !arg_bb->predecessors().empty()) {
                                    if (order.size() >= 64) {
                                        ok = false;
                                        return;
                                    }
                                    order.push_back(arg);
                                } else if (!ext) {
                                    ext = arg;
                                } else if (ext != arg) {
                                    ok = false;
                                }
                            });
                            if (!ok) break;
                        }
                    }
                    if (!ok || !ext || order.size() <= 1) continue;
                    BasicBlock* ext_bb = ext->is_instruction() ? ext->defining_instruction()->parent()
                                         : ext->is_block_param() ? ext->defining_block()
                                                                 : nullptr;
                    if (!dom) {
                        fn_.rebuild_cfg_predecessors();
                        dom = std::make_unique<DominatorTree>(fn_);
                    }
                    bool dom_ok = true;
                    for (Value* p : order) {
                        BasicBlock* p_bb = p->defining_block();
                        if (!p_bb || !dom->is_reachable(p_bb) ||
                            (ext_bb && (!dom->is_reachable(ext_bb) || !dom->dominates(ext_bb, p_bb)))) {
                            dom_ok = false;
                            break;
                        }
                    }
                    if (!dom_ok) continue;
                    for (Value* p : order) forward(p, ext);
                    changed = true;
                }
            }
        }

        return changed;
    }

    bool merge_linear_blocks() {
        bool changed = false;
        struct Sweep {
            CfgSimplifier& self;
            ~Sweep() { self.apply_forwarding(); }
        } sweep{*this};
        DenseIdMap<BasicBlock, uint8_t> merged_dead(fn_.current_next_block_id());

        for (size_t i = 0; i < fn_.block_count(); ++i) {
            BasicBlock* P = fn_.blocks()[i];
            if (!P || merged_dead.contains(P)) continue;
            Instruction* p_term = P->terminator();
            if (!p_term || p_term->opcode() != Opcode::br) continue;

            BasicBlock* S = p_term->branch_target().block;
            if (!S || S == P || S == fn_.entry_block() || resume_targets_.find(S) != resume_targets_.end() ||
                merged_dead.contains(S)) {
                continue;
            }

            if (S->predecessors().size() == 1) {
                // Forward any block parameters of S
                const auto& branch_args = p_term->branch_target().args;
                for (size_t p_i = 0; p_i < S->param_count(); ++p_i) {
                    Value* arg = (p_i < branch_args.size()) ? branch_args[p_i] : nullptr;
                    if (arg) {
                        drop_use(arg);
                        forward(S->param(p_i), arg);
                    }
                }
                for (size_t p_i = S->param_count(); p_i < branch_args.size(); ++p_i) {
                    drop_use(branch_args[p_i]);
                }
                S->params().clear();

                // Remove P's terminator
                P->remove_instruction(p_term);

                // Copy S's successors BEFORE moving instructions from S,
                // because S->successors() queries S's terminator which is removed below.
                const SuccessorList s_successors = S->successors();

                // Move all instructions from S to P
                Instruction* cur = S->head();
                while (cur) {
                    Instruction* next = cur->next();
                    S->remove_instruction(cur);
                    cur->set_parent(P);
                    P->append_instruction(cur);
                    cur = next;
                }

                // Update predecessor references in S's successors
                for (BasicBlock* succ : s_successors) {
                    if (succ) {
                        for (BasicBlock*& pred_entry : succ->predecessors()) {
                            if (pred_entry == S) {
                                pred_entry = P;
                            }
                        }
                    }
                }

                S->predecessors().clear();
                merged_dead.insert(S, 1);
                if (options_.stats) options_.stats->blocks_merged++;
                changed = true;
                --i; // Re-check P with its new instructions/terminator
            }
        }

        if (!merged_dead.empty()) {
            std::unordered_set<BasicBlock*> dead_set;
            dead_set.reserve(merged_dead.size());
            merged_dead.for_each([&](const BasicBlock* b, uint8_t) {
                dead_set.insert(const_cast<BasicBlock*>(b));
            });
            fn_.remove_blocks(dead_set);
        }

        return changed;
    }

    bool eliminate_trampolines() {
        bool changed = false;
        // An identity trampoline T(p...): br Target(p...) can be bypassed only
        // when its branch is the parameters' one use. A parameter read
        // elsewhere (a loop-invariant step, say, merged in T and used inside
        // the loop T enters) is defined by T alone, and once T's predecessors
        // jump straight to Target that use is no longer dominated.

        for (BasicBlock* T : fn_.blocks()) {
            if (!T || T == fn_.entry_block() || resume_targets_.find(T) != resume_targets_.end()) {
                continue;
            }
            if (!T->head() || T->head() != T->terminator()) {
                continue; // Must contain only the terminator
            }
            Instruction* term = T->terminator();
            if (term->opcode() != Opcode::br) {
                continue;
            }

            BasicBlock* Target = term->branch_target().block;
            if (!Target || Target == T) {
                continue;
            }

            // Identity forwarding or empty forwarding trampoline
            bool is_identity = (T->param_count() > 0 && term->branch_target().args == T->params());
            if (is_identity) {
                ensure_use_counts();
                for (Value* p : T->params()) {
                    const uint32_t* n = use_counts_.find(p);
                    if (n && *n > 1) {
                        is_identity = false;
                        break;
                    }
                }
            }
            bool is_empty_forward = (T->param_count() == 0 && term->branch_target().args.empty());

            if (is_identity || is_empty_forward) {
                // A cold trampoline is all that says its edge is the
                // unlikely one: bypassed, a miss whose test a dominating one
                // made redundant (the receiver tests of two guards on one
                // object) reached its target from a hot branch, and the
                // layout put the hit out of line instead. So it stays
                // between a predecessor that is not cold and the target;
                // the cold path pays the jump.
                const bool keep_for_hot = cold_hint(T) && !cold_hint(Target);
                std::vector<BasicBlock*> preds = T->predecessors();
                std::vector<BasicBlock*> kept;
                size_t bypassed = 0;
                for (BasicBlock* P : preds) {
                    if (P == T) continue;
                    Instruction* p_term = P ? P->terminator() : nullptr;
                    if (!p_term) continue;
                    if (keep_for_hot && !cold_hint(P)) {
                        kept.push_back(P);
                        continue;
                    }

                    for_each_target_pointing_to(p_term, T, [&](BranchTarget& bt) {
                        bt.block = Target;
                    });
                    Target->add_predecessor(P);
                    ++bypassed;
                }
                if (bypassed == 0 && !kept.empty()) continue;
                T->clear_predecessors();
                for (BasicBlock* P : kept) T->add_predecessor(P);
                if (options_.stats) options_.stats->trampolines_eliminated++;
                changed = true;
            }
        }

        return changed;
    }

    bool fold_switch_chains() {
        auto extract_const = [](Instruction* def, Type ct, int64_t& out_c) -> bool {
            if (!def) return false;
            int64_t raw = 0;
            if (def->opcode() == Opcode::iconst_i32) {
                raw = def->imm_i32();
            } else if (def->opcode() == Opcode::iconst_i64) {
                raw = def->imm_i64();
            } else {
                return false;
            }
            if (ct == Type::i8()) out_c = static_cast<int8_t>(raw);
            else if (ct == Type::i16()) out_c = static_cast<int16_t>(raw);
            else if (ct == Type::i32()) out_c = static_cast<int32_t>(raw);
            else if (ct == Type::i64()) out_c = raw;
            else return false;
            return true;
        };

        auto match_eq_const = [&](BasicBlock* bb, Value*& out_val, int64_t& out_c, BranchTarget& out_match,
                                  BranchTarget& out_next) -> bool {
            Instruction* term = bb ? bb->terminator() : nullptr;
            if (!term || term->opcode() != Opcode::br_if) return false;
            Instruction* cond = term->operand(0) ? term->operand(0)->defining_instruction() : nullptr;
            if (!cond || (cond->opcode() != Opcode::eq && cond->opcode() != Opcode::ne)) return false;
            if (cond->operand_count() != 2) return false;
            Value* lhs = cond->operand(0);
            Value* rhs = cond->operand(1);
            if (!lhs || !rhs) return false;

            Value* x = nullptr;
            int64_t c = 0;
            if (lhs->type().is_integer() &&
                extract_const(rhs->defining_instruction(), lhs->type(), c)) {
                x = lhs;
            } else if (rhs->type().is_integer() &&
                       extract_const(lhs->defining_instruction(), rhs->type(), c)) {
                x = rhs;
            } else {
                return false;
            }
            out_match = (cond->opcode() == Opcode::eq) ? term->true_target() : term->false_target();
            out_next = (cond->opcode() == Opcode::eq) ? term->false_target() : term->true_target();
            if (!out_match.block || !out_next.block || out_match.block == out_next.block) return false;
            out_val = x;
            out_c = c;
            return true;
        };

        const UseCounts uses = compute_use_counts(fn_);
        auto is_chain_block_local = [&](BasicBlock* bb) -> bool {
            std::unordered_map<const Value*, uint32_t> local_uses;
            for (Instruction* inst = bb->head(); inst != nullptr; inst = inst->next()) {
                for (Value* op : inst->operands()) {
                    if (op) ++local_uses[op];
                }
                if (inst == bb->terminator()) {
                    for_each_edge(*inst, [&](const BranchTarget& bt) {
                        for (Value* arg : bt.args) {
                            if (arg) ++local_uses[arg];
                        }
                    });
                }
            }
            for (Instruction* inst = bb->head(); inst != nullptr && inst != bb->terminator(); inst = inst->next()) {
                const Opcode op = inst->opcode();
                if (op != Opcode::iconst_i32 && op != Opcode::iconst_i64 && op != Opcode::eq && op != Opcode::ne) {
                    return false;
                }
                if (Value* res = inst->result()) {
                    if (uses.value_or(res, 0) != local_uses[res]) return false;
                }
            }
            return true;
        };

        bool changed = false;
        std::unordered_set<BasicBlock*> consumed;
        for (BasicBlock* head : fn_.blocks()) {
            if (!head || consumed.count(head)) continue;
            Value* x = nullptr;
            int64_t c0 = 0;
            BranchTarget match0;
            BranchTarget next;
            if (!match_eq_const(head, x, c0, match0, next)) continue;

            std::vector<SwitchCase> cases;
            cases.emplace_back(c0, match0);
            std::unordered_set<int64_t> seen_values{c0};
            std::unordered_set<BasicBlock*> chain_blocks{head};
            std::vector<BasicBlock*> tail_blocks;

            while (next.args.empty() && next.block && !chain_blocks.count(next.block) &&
                   !consumed.count(next.block) && next.block != fn_.entry_block() &&
                   next.block->param_count() == 0 && next.block->predecessors().size() == 1 &&
                   resume_targets_.find(next.block) == resume_targets_.end() &&
                   cold_hint(next.block) == cold_hint(head) && is_chain_block_local(next.block)) {
                Value* xk = nullptr;
                int64_t ck = 0;
                BranchTarget matchk;
                BranchTarget nextk;
                if (!match_eq_const(next.block, xk, ck, matchk, nextk) || xk != x) break;
                if (!seen_values.insert(ck).second) break;
                cases.emplace_back(ck, std::move(matchk));
                chain_blocks.insert(next.block);
                tail_blocks.push_back(next.block);
                next = std::move(nextk);
            }

            if (cases.size() < 4) continue;
            Instruction* term = head->terminator();
            term->set_opcode(Opcode::switch_);
            term->operands().clear();
            term->add_operand(x);
            term->set_true_target(BranchTarget{});
            term->set_false_target(BranchTarget{});
            term->set_default_target(std::move(next));
            term->switch_cases().clear();
            for (SwitchCase& sc : cases) {
                term->add_switch_case(sc.value, std::move(sc.target));
            }
            for (BasicBlock* b : tail_blocks) consumed.insert(b);
            if (options_.stats) options_.stats->branches_simplified++;
            changed = true;
        }
        return changed;
    }
};

} // namespace

bool cfg_simplify_function(Function& fn) {
    CfgSimplifyOptions opts;
    return cfg_simplify_function(fn, opts);
}

bool cfg_simplify_function(Function& fn, const CfgSimplifyOptions& options) {
    if (fn.name().starts_with("__wrapper_")) return false;
    CfgSimplifier simplifier(fn, options);
    const bool changed = simplifier.run();
    if (changed && !fn.guard_elim_certs().empty()) fn.reconcile_guard_elim_certs();
    return changed;
}

bool cfg_simplify_module(Module& mod) {
    CfgSimplifyOptions opts;
    return cfg_simplify_module(mod, opts);
}

bool cfg_simplify_module(Module& mod, const CfgSimplifyOptions& options) {
    bool changed = false;
    for (Function* fn : mod.functions()) {
        if (fn && !fn->name().starts_with("__wrapper_")) {
            changed |= cfg_simplify_function(*fn, options);
        }
    }
    return changed;
}

} // namespace brass
