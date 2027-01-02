#include <brass/mir/scalar_opt.hpp>
#include <brass/mir/uses.hpp>
#include <brass/core/scratch_alloc.hpp>
#include <algorithm>
#include <unordered_set>
#include <vector>

namespace brass {

bool eliminate_dead_code(Function& fn) {
    bool changed = false;
    auto use_counts = compute_use_counts(fn);

    std::unordered_set<const BasicBlock*> resume_blocks;
    for (const auto& rp : fn.resume_points()) {
        if (rp.second) resume_blocks.insert(rp.second);
    }

    // Lazily built map from target block -> incoming BranchTarget* edges so
    // removing dead block params is O(in-edges), never O(dead_params * blocks).
    bool edges_built = false;
    DenseIdMap<BasicBlock, std::vector<BranchTarget*>> incoming_edges;
    auto ensure_incoming_edges = [&] {
        if (edges_built) return;
        edges_built = true;
        incoming_edges.reserve(fn.current_next_block_id());
        for (BasicBlock* pred : fn.blocks()) {
            Instruction* term = pred ? pred->terminator() : nullptr;
            if (!term) continue;
            for_each_edge(*term, [&](BranchTarget& bt) {
                if (bt.block) incoming_edges[bt.block].push_back(&bt);
            });
        }
    };

    bool progress = true;
    while (progress) {
        progress = false;
        // Backwards, releasing a removed instruction's operands, so a dead
        // chain goes in one sweep rather than one link per round.
        const auto& blocks = fn.blocks();
        for (auto bit = blocks.rbegin(); bit != blocks.rend(); ++bit) {
            BasicBlock* bb = *bit;
            if (!bb) continue;
            Instruction* cur = bb->tail();
            while (cur) {
                Instruction* prev = cur->prev();
                if (!cur->has_side_effects() && cur->produces_value()) {
                    Value* res = cur->result();
                    if (!res || use_counts.value_or(res, 0) == 0) {
                        for_each_use(*cur, [&](const Value* v) {
                            if (uint32_t* n = use_counts.find(v); n && *n > 0) --*n;
                        });
                        // A certificate that named the dead value as its witness has none now.
                        if (cur->result()) fn.retarget_guard_elim_witness(cur->result(), nullptr);
                        bb->remove_instruction(cur);
                        progress = true;
                        changed = true;
                    }
                }
                cur = prev;
            }
        }

        for (BasicBlock* bb : fn.blocks()) {
            if (!bb || bb == fn.entry_block() || bb->param_count() == 0 || resume_blocks.count(bb)) continue;
            bool any_dead = false;
            for (size_t i = 0; i < bb->param_count(); ++i) {
                Value* p = bb->param(i);
                if (p && use_counts.value_or(p, 0) == 0) {
                    any_dead = true;
                    break;
                }
            }
            if (!any_dead) continue;

            ensure_incoming_edges();
            std::vector<uint8_t> keep(bb->param_count(), 1);
            std::vector<Value*> new_params;
            new_params.reserve(bb->param_count());
            for (size_t i = 0; i < bb->param_count(); ++i) {
                Value* p = bb->param(i);
                if (p && use_counts.value_or(p, 0) == 0) {
                    keep[i] = 0;
                } else {
                    new_params.push_back(p);
                }
            }
            bb->params() = std::move(new_params);
            for (size_t k = 0; k < bb->param_count(); ++k) {
                bb->params()[k]->set_block_param(bb, static_cast<uint32_t>(k));
            }
            if (auto* edges = incoming_edges.find(bb)) {
                for (BranchTarget* bt : *edges) {
                    size_t dst = 0;
                    for (size_t i = 0; i < bt->args.size(); ++i) {
                        if (i < keep.size() && !keep[i]) {
                            if (uint32_t* n = use_counts.find(bt->args[i]); n && *n > 0) --*n;
                        } else {
                            bt->args[dst++] = bt->args[i];
                        }
                    }
                    bt->args.resize(dst);
                }
            }
            progress = true;
            changed = true;
        }
    }
    return changed;
}

namespace {

// Whether any block reaches itself, reachable from the entry or not: a value
// can flow back to a block parameter only along a cycle of edges.
bool has_cfg_cycle(const Function& fn) {
    // 0: unseen, 1: on the walk's path, 2: done.
    DenseIdMap<BasicBlock, uint8_t> state(fn.current_next_block_id());
    struct Frame {
        const BasicBlock* bb;
        SuccessorList succs;
        size_t next;
    };
    std::vector<Frame> stack;
    for (const BasicBlock* root : fn.blocks()) {
        if (!root || state.value_or(root, 0) != 0) continue;
        state[root] = 1;
        stack.push_back({root, root->successors(), 0});
        while (!stack.empty()) {
            Frame& f = stack.back();
            if (f.next == f.succs.size()) {
                state[f.bb] = 2;
                stack.pop_back();
                continue;
            }
            const BasicBlock* s = f.succs[f.next++];
            if (!s) continue;
            const uint8_t st = state.value_or(s, 0);
            if (st == 1) return true;
            if (st == 0) {
                state[s] = 1;
                stack.push_back({s, s->successors(), 0});
            }
        }
    }
    return false;
}

} // namespace

bool eliminate_dead_induction_cycles(Function& fn) {
    // Without a cycle in the CFG there is no induction cycle, and indexing
    // every value's users first was most of loop_cleanup on a straight-line
    // function (three.js' Matrix4.invert).
    if (!has_cfg_cycle(fn)) return false;
    bool changed = false;
    bool progress = true;
    while (progress) {
        progress = false;
        DenseIdMap<Value, uint32_t> user_slot(fn.current_next_value_id());
        std::vector<uint32_t> user_start;
        std::vector<const Instruction*> last_user;
        for (BasicBlock* u_bb : fn.blocks()) {
            if (!u_bb) continue;
            for (Instruction* inst : *u_bb) {
                if (!inst) continue;
                for_each_use(*inst, [&](const Value* v) {
                    uint32_t& slot = user_slot.get_or_insert(v, static_cast<uint32_t>(user_start.size()));
                    if (slot == user_start.size()) {
                        user_start.push_back(0);
                        last_user.push_back(nullptr);
                    }
                    if (last_user[slot] != inst) {
                        last_user[slot] = inst;
                        ++user_start[slot];
                    }
                });
            }
        }
        uint32_t running = 0;
        for (uint32_t& start : user_start) {
            const uint32_t n = start;
            start = running;
            running += n;
        }
        user_start.push_back(running);
        std::vector<Instruction*> user_list(running);
        std::vector<uint32_t> fill(user_start.begin(), user_start.end() - 1);
        std::fill(last_user.begin(), last_user.end(), nullptr);
        for (BasicBlock* u_bb : fn.blocks()) {
            if (!u_bb) continue;
            for (Instruction* inst : *u_bb) {
                if (!inst) continue;
                for_each_use(*inst, [&](const Value* v) {
                    const uint32_t slot = *user_slot.find(v);
                    if (last_user[slot] == inst) return;
                    last_user[slot] = inst;
                    user_list[fill[slot]++] = inst;
                });
            }
        }
        std::unordered_set<const BasicBlock*> resume_blocks;
        for (const auto& rp : fn.resume_points()) {
            if (rp.second) resume_blocks.insert(rp.second);
        }
        std::vector<Instruction*> cycle_insts;
        std::vector<Value*> worklist;
        std::vector<Value*> visited;
        for (BasicBlock* bb : fn.blocks()) {
            if (!bb || bb == fn.entry_block() || resume_blocks.count(bb)) continue;
            size_t p_i = 0;
            while (p_i < bb->param_count()) {
                Value* p = bb->param(p_i);
                if (!p) { ++p_i; continue; }

                cycle_insts.clear();
                worklist.assign(1, p);
                visited.assign(1, p);
                bool is_pure_cycle = true;
                while (!worklist.empty() && is_pure_cycle) {
                    Value* cur_v = worklist.back();
                    worklist.pop_back();
                    const uint32_t* slot = user_slot.find(cur_v);
                    if (!slot) continue;
                    for (uint32_t u = user_start[*slot]; u < user_start[*slot + 1]; ++u) {
                        Instruction* inst = user_list[u];
                        if (!inst || !inst->parent()) continue;
                        for (Value* sv : inst->state_map()) {
                            if (sv == cur_v) is_pure_cycle = false;
                        }
                        for (Value* op : inst->operands()) {
                            if (op != cur_v) continue;
                            if (inst->has_side_effects() || !inst->produces_value() ||
                                (inst->opcode() != Opcode::add && inst->opcode() != Opcode::sub)) {
                                is_pure_cycle = false;
                                break;
                            }
                            if (std::find(cycle_insts.begin(), cycle_insts.end(), inst) == cycle_insts.end()) {
                                cycle_insts.push_back(inst);
                            }
                            Value* res = inst->result();
                            if (res && std::find(visited.begin(), visited.end(), res) == visited.end()) {
                                visited.push_back(res);
                                worklist.push_back(res);
                            }
                        }
                        for_each_edge(*inst, [&](const BranchTarget& bt) {
                            for (size_t arg_idx = 0; arg_idx < bt.args.size(); ++arg_idx) {
                                if (bt.args[arg_idx] == cur_v && !(bt.block == bb && arg_idx == p_i)) {
                                    is_pure_cycle = false;
                                }
                            }
                        });
                        if (!is_pure_cycle) break;
                    }
                }

                if (is_pure_cycle && !cycle_insts.empty()) {
                    for (Instruction* inst : cycle_insts) {
                        if (inst && inst->parent()) inst->parent()->remove_instruction(inst);
                    }
                    remove_block_param(*bb, p_i);
                    progress = true;
                    changed = true;
                } else {
                    ++p_i;
                }
            }
        }
    }
    return changed;
}

bool scalar_cleanup(Function& fn) {
    bool changed = fold_constants(fn);
    changed |= dominator_cse(fn);
    changed |= eliminate_dead_code(fn);
    return changed;
}

bool loop_cleanup(Function& fn, const LoopCleanupOptions& options) {
    bool any_changed = false;
    auto cleanups = [&] {
        bool c = fold_constants(fn);
        c |= dominator_cse(fn);
        c |= eliminate_dead_code(fn);
        const bool cycles_removed = eliminate_dead_induction_cycles(fn);
        c |= cycles_removed;
        if (cycles_removed) c |= eliminate_dead_code(fn);
        return c;
    };
    for (size_t iter = 0; iter < options.max_iterations; ++iter) {
        bool iter_changed = false;
        if (options.fold_and_dce) iter_changed |= cleanups();
        // The second cleanup is for what hoisting exposed: after a round
        // LICM left alone the next iteration's first one is the same run.
        const bool hoisted = options.licm && hoist_loop_invariants(fn);
        iter_changed |= hoisted;
        if (hoisted && options.fold_and_dce) iter_changed |= cleanups();
        fn.rebuild_cfg_predecessors();
        any_changed |= iter_changed;
        // Without LICM a second round would find nothing the first missed.
        if (!iter_changed || !options.licm) break;
    }
    return any_changed;
}

} // namespace brass
