#include <brass/codegen/block_layout.hpp>
#include <brass/mir/function.hpp>
#include <brass/mir/branch_probability.hpp>
#include <unordered_set>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include <queue>

namespace brass::codegen {

namespace {

bool is_block_cold(const LirFunction& fn, const LirBlock& block, const BlockLayoutOptions& opts) {
    // Entry block is never cold
    if (!fn.blocks.empty() && fn.blocks[0].get() == &block) {
        return false;
    }
    if (block.cold) return true;

    if (opts.block_freq && opts.mir_function) {
        const BasicBlock* mb = opts.mir_function->get_block_by_name(block.name);
        if (mb && opts.block_freq->get_block_count(mb) == 0) {
            return true;
        }
    }

    // Check resume entries
    for (const auto& rp : fn.resume_entries) {
        if (rp.second == block.id) {
            return true;
        }
    }

    // Check name heuristics
    if (block.name.find("cold") != std::string::npos ||
        block.name.find("deopt") != std::string::npos ||
        block.name.find("resume") != std::string::npos) {
        return true;
    }

    // Check instructions
    for (const auto& inst : block.instructions) {
        if (!inst) continue;
        if (inst->opcode == LirOpcode::Safepoint && inst->deopt_reason != 0) {
            return true;
        }
        if (inst->opcode == LirOpcode::GuardExit || inst->opcode == LirOpcode::Trap) {
            return true;
        }
        if (!inst->exit_symbol.empty() || inst->callee_symbol == "brass_deopt_exit") {
            return true;
        }
    }

    return false;
}

struct BlockBranchTargets {
    std::vector<uint32_t> targets;
    uint32_t fallthrough_target = UINT32_MAX;
    bool single_unconditional_jump = false;
};

BlockBranchTargets get_branch_targets(const LirBlock& block) {
    BlockBranchTargets res;
    const size_t n = block.instructions.size();
    if (n == 0) return res;

    size_t jcc_count = 0;
    for (size_t i = 0; i < n; ++i) {
        const auto& inst = *block.instructions[i];
        if ((inst.opcode == LirOpcode::Jcc || inst.opcode == LirOpcode::Jmp) &&
            !inst.uses.empty() && inst.uses[0].is_label()) {
            res.targets.push_back(inst.uses[0].label_id);
            if (inst.opcode == LirOpcode::Jcc) ++jcc_count;
        }
    }

    const auto& last = *block.instructions[n - 1];
    if (last.opcode == LirOpcode::Jmp && !last.uses.empty() && last.uses[0].is_label()) {
        res.fallthrough_target = last.uses[0].label_id;
        res.single_unconditional_jump = (jcc_count == 0);
        return res;
    }

    if (!res.targets.empty()) {
        return res;
    }

    // Fallback to CFG successors if present
    for (const LirBlock* succ : block.successors) {
        if (succ) {
            res.targets.push_back(succ->id);
        }
    }

    return res;
}

// Only register and slot moves and the jump on: the block an edge's
// arguments get (a branch's default value, a phi's copies), no work of its
// own.
bool is_copy_block(const LirBlock& block) {
    for (const auto& inst : block.instructions) {
        if (!inst) continue;
        switch (inst->opcode) {
        case LirOpcode::Mov: case LirOpcode::Mov32: case LirOpcode::Movsd: case LirOpcode::Movss:
        case LirOpcode::Movaps: case LirOpcode::ParallelCopy:
            for (const auto& o : inst->uses) {
                if (o.is_mem()) return false;
            }
            for (const auto& o : inst->defs) {
                if (o.is_mem()) return false;
            }
            break;
        case LirOpcode::Jmp:
            break;
        default:
            return false;
        }
    }
    return true;
}

bool has_call(const LirBlock& block) {
    for (const auto& inst : block.instructions) {
        if (inst && (inst->opcode == LirOpcode::Call || inst->opcode == LirOpcode::CallIndirect)) return true;
    }
    return false;
}

} // namespace

// A loop laid out test first (`top: cmp; jcc exit; body...; jmp top`) runs
// two branches an iteration, the test's and the jump back. With the test
// moved after the block that jumps back to it, that block falls into the
// test, whose branch goes back to the body, taken while the loop runs:
// one branch an iteration, and a jump in only on entry. Every block still
// ends in its explicit jumps here (only a jump to the next block is dropped
// once the order is final), so any order is correct; this picks the one.
//
// The test block moves when it ends in a two-way branch to the block placed
// after it and to a block outside the run of hot, at-least-as-deep blocks
// that follows it, and the last block of that run that only jumps back to it
// is the latch it moves behind.
constexpr size_t kMaxRotatedRun = 64;
constexpr size_t kMaxLoopBlocks = 512;

void rotate_loop_tests(std::vector<LirBlock*>& layout, const std::unordered_set<uint32_t>& cold_blocks) {
    for (size_t i = 1; i + 2 < layout.size(); ++i) {
        LirBlock* h = layout[i];
        if (!h || h->loop_depth == 0 || h->rotated_loop_test || cold_blocks.count(h->id) ||
            h->instructions.size() < 2) {
            continue;
        }
        LirInst& jcc = *h->instructions[h->instructions.size() - 2];
        LirInst& jmp = *h->instructions.back();
        if (jcc.opcode != LirOpcode::Jcc || jmp.opcode != LirOpcode::Jmp || jcc.uses.empty() ||
            jmp.uses.empty() || !jcc.uses[0].is_label() || !jmp.uses[0].is_label()) {
            continue;
        }
        bool other_branch = false;
        for (size_t k = 0; k + 2 < h->instructions.size(); ++k) {
            const LirOpcode op = h->instructions[k]->opcode;
            if (op == LirOpcode::Jcc || op == LirOpcode::Jmp) other_branch = true;
        }
        if (other_branch) continue;
        const uint32_t body = layout[i + 1]->id;
        const uint32_t t_true = jcc.uses[0].label_id, t_false = jmp.uses[0].label_id;
        if ((t_true == body) == (t_false == body)) continue;
        const uint32_t exit = t_true == body ? t_false : t_true;
        // Depth counts back edges, so a loop's latch on one of two back
        // edges (the other an interrupt poll's) is shallower than its body:
        // the run ends at the exit or out of every loop, not at a depth.
        // The latch is a block the header dominates: every way back from it
        // reaches the header before a block nothing enters (the entry). Not
        // the loop's preheader, which jumps to the header too and may be
        // placed after the body.
        auto dominated = [&](const LirBlock* from) {
            std::unordered_set<const LirBlock*> seen{from};
            std::vector<const LirBlock*> work{from};
            while (!work.empty()) {
                const LirBlock* b = work.back();
                work.pop_back();
                if (b->predecessors.empty()) return false;
                for (const LirBlock* p : b->predecessors) {
                    if (!p || p == h || !seen.insert(p).second) continue;
                    if (seen.size() > kMaxLoopBlocks) return false;
                    work.push_back(p);
                }
            }
            return true;
        };
        auto is_latch_to_h = [&](const LirBlock& b) {
            const BlockBranchTargets bt = get_branch_targets(b);
            if (bt.fallthrough_target != h->id || bt.targets.empty()) return false;
            if (bt.single_unconditional_jump && bt.targets.size() == 1) return true;
            for (uint32_t t : bt.targets) {
                if (t != h->id && !cold_blocks.count(t)) return false;
            }
            return true;
        };
        size_t latch = 0;
        for (size_t j = i + 1; j < layout.size() && j <= i + kMaxRotatedRun; ++j) {
            LirBlock* b = layout[j];
            if (!b || cold_blocks.count(b->id) || b->loop_depth == 0 || b->id == exit) break;
            if (is_latch_to_h(*b) && dominated(b)) {
                latch = j;
            }
        }
        if (latch == 0) continue;
        if (t_true != body) {
            jcc.condition = x64::invert(jcc.condition);
            jcc.uses[0] = LirOperand::label(body);
            jmp.uses[0] = LirOperand::label(exit);
        }
        layout[i + 1]->rotated_loop_top = true;
        h->rotated_loop_top = false;
        h->rotated_loop_test = true;
        layout.erase(layout.begin() + static_cast<std::ptrdiff_t>(i));
        layout.insert(layout.begin() + static_cast<std::ptrdiff_t>(latch), h);
        // Re-inspect the newly shifted layout[i] (the loop body) so nested inner
        // loops inside an outer loop are rotated too; `rotated_loop_test` bounds
        // total rotations to at most layout.size().
        --i;
    }
}

void optimize_block_layout(LirFunction& fn, const BlockLayoutOptions& opts) {
    if (fn.blocks.size() <= 1) return;

    // Ensure every block (except return/halt) has an explicit jump if it implicitly fell through
    for (size_t i = 0; i < fn.blocks.size(); ++i) {
        auto& b = fn.blocks[i];
        if (!b || b->instructions.empty()) continue;
        const auto& last = *b->instructions.back();
        if (last.opcode != LirOpcode::Jmp && last.opcode != LirOpcode::Ret &&
            last.opcode != LirOpcode::GuardExit && last.opcode != LirOpcode::Trap) {
            if (i + 1 < fn.blocks.size() && fn.blocks[i + 1]) {
                auto jmp = std::make_unique<LirInst>(LirOpcode::Jmp);
                jmp->add_use(LirOperand::label(fn.blocks[i + 1]->id));
                b->append_inst(std::move(jmp));
            }
        }
    }

    std::unordered_map<uint32_t, LirBlock*> id_to_block;
    std::unordered_set<uint32_t> cold_blocks;

    for (const auto& b : fn.blocks) {
        if (!b) continue;
        id_to_block[b->id] = b.get();
        if (is_block_cold(fn, *b, opts)) {
            cold_blocks.insert(b->id);
        }
    }
    const uint32_t entry_id = fn.blocks[0]->id;

    // Per block, how many blocks branch to it, and where it goes.
    std::unordered_map<uint32_t, BlockBranchTargets> targets_of;
    std::unordered_map<uint32_t, uint32_t> entries;
    for (const auto& b : fn.blocks) {
        if (!b) continue;
        BlockBranchTargets t = get_branch_targets(*b);
        std::sort(t.targets.begin(), t.targets.end());
        t.targets.erase(std::unique(t.targets.begin(), t.targets.end()), t.targets.end());
        for (uint32_t x : t.targets) ++entries[x];
        targets_of.emplace(b->id, std::move(t));
    }

    // What only cold blocks branch to is cold too: the code a miss runs
    // (the full inline cache read behind a static guard, its own hit and
    // merge) is named for the miss only at its first block. A block some
    // block that is not cold enters stays, so a loop entered from cold code
    // only keeps its body where its own back edge leaves it, and every merge
    // with the hot path stays hot.
    {
        std::unordered_map<uint32_t, uint32_t> warm_entries;  // entries from blocks not cold
        for (const auto& b : fn.blocks) {
            if (!b || cold_blocks.count(b->id)) continue;
            for (uint32_t x : targets_of[b->id].targets) ++warm_entries[x];
        }
        std::vector<uint32_t> work(cold_blocks.begin(), cold_blocks.end());
        while (!work.empty()) {
            const uint32_t c = work.back();
            work.pop_back();
            for (uint32_t x : targets_of[c].targets) {
                if (cold_blocks.count(x) || warm_entries[x] != 0 || x == entry_id) continue;
                cold_blocks.insert(x);
                for (uint32_t y : targets_of[x].targets) {
                    if (warm_entries[y] > 0) --warm_entries[y];
                }
                work.push_back(x);
            }
        }
    }

    // Backward cold propagation: any non-entry block whose every outgoing
    // edge goes to a cold block (e.g. a critical-edge copy block entering a
    // cold handler or IC miss) is cold too.
    {
        bool changed = true;
        while (changed) {
            changed = false;
            for (const auto& b : fn.blocks) {
                if (!b || b->id == entry_id || cold_blocks.count(b->id)) continue;
                const auto& ts = targets_of[b->id].targets;
                if (ts.empty()) continue;
                bool all_cold = true;
                for (uint32_t x : ts) {
                    if (!cold_blocks.count(x)) {
                        all_cold = false;
                        break;
                    }
                }
                if (all_cold) {
                    cold_blocks.insert(b->id);
                    changed = true;
                }
            }
        }
    }

    // Emission reads the mark: a cold block is not aligned.
    for (uint32_t id : cold_blocks) id_to_block[id]->cold = true;

    std::vector<LirBlock*> layout;
    std::unordered_set<uint32_t> placed;

    // Entry block must remain first (blocks[0])
    LirBlock* entry = fn.blocks[0].get();
    layout.push_back(entry);
    placed.insert(entry->id);

    LirBlock* curr = entry;

    size_t non_cold_count = 0;
    for (const auto& b : fn.blocks) {
        if (b && !cold_blocks.count(b->id)) {
            non_cold_count++;
        }
    }

    // Every block that can start a trace, by its start score (a block's own
    // property, so fixed up front), highest first and earliest first among
    // equals; a block placed since it was queued is skipped when it surfaces.
    // Rescanning every block for the best one at each trace's end was traces
    // x blocks — quadratic in a function of many short if/else traces.
    std::priority_queue<std::pair<int, int64_t>> trace_starts;
    for (size_t i = 0; i < fn.blocks.size(); ++i) {
        const auto& b = fn.blocks[i];
        if (!b || cold_blocks.count(b->id)) continue;
        int b_score = static_cast<int>(b->loop_depth) * 10;
        if (opts.block_freq && opts.mir_function) {
            const BasicBlock* mb = opts.mir_function->get_block_by_name(b->name);
            if (mb) {
                b_score += static_cast<int>(std::min<uint64_t>(1000, opts.block_freq->get_block_count(mb)));
            }
        }
        trace_starts.push({b_score, -static_cast<int64_t>(i)});
    }

    // Of a two-way branch, the side the MIR branch names first (its true
    // target, or the block that carries that edge's copies): where nothing
    // else tells the sides apart, the front end's order does — the likely
    // side first, as a guard's hit before its miss, an Array before a typed
    // array, two Numbers before the generic compare. Instruction selection
    // turns a branch either way (a side's copies decide which one the `jmp`
    // names), so the jump target says nothing.
    auto true_side = [&](const LirBlock& from, const BlockBranchTargets& bt) -> uint32_t {
        if (bt.targets.size() != 2 || from.instructions.empty()) return UINT32_MAX;
        const LirInst& last = *from.instructions.back();
        if (last.opcode != LirOpcode::Jmp || !last.mir_origin || last.mir_origin->opcode() != Opcode::br_if) {
            return UINT32_MAX;
        }
        const BasicBlock* t = last.mir_origin->true_target().block;
        const BasicBlock* f = last.mir_origin->false_target().block;
        if (!t || !f || t == f) return UINT32_MAX;
        for (uint32_t x : bt.targets) {
            if (x == t->id()) return x;
            const BlockBranchTargets& xt = targets_of[x];
            auto xb = id_to_block.find(x);
            if (xt.targets.size() == 1 && xt.targets[0] == t->id() && xb != id_to_block.end() &&
                is_copy_block(*xb->second)) {
                return x;
            }
        }
        return UINT32_MAX;
    };

    // With no profile, a two-way branch's sides are equally likely, so the
    // layout picks the one whose fall-through saves an instruction: the body
    // of an if without an else (entered only from here, going on to the other
    // side) falls through, so only the taken skip jumps and the body needs no
    // jump back; and between a side with work and a side that only carries
    // the edge's copies (a typed array read's NaN for an index out of bounds,
    // a phi's default), the side with work. Falling into the jump target
    // instead put every in-bounds typed array access of computeForces on a
    // taken branch and a jump back.
    //
    // Before either: a side that calls is the unlikely one (the call
    // heuristic of static branch prediction). In compiled JS the call on one
    // side of a two-way branch is nearly always the generic helper behind a
    // type test (ToNumber, a relational compare, ToBoolean, the TDZ and
    // stack-limit checks), and putting it on the fall-through sent the fast
    // side out of line and back: two taken branches a test, 1.9M of
    // three_meshes' 9.3M a frame (docs/aot-specialization.md, "Cycle
    // accounting" in bronze).
    auto shape_score = [&](const LirBlock& from, const BlockBranchTargets& bt, const LirBlock& s) {
        if (bt.targets.size() != 2) return 0;
        const uint32_t other = bt.targets[0] == s.id ? bt.targets[1] : bt.targets[0];
        if (other == s.id || other == from.id) return 0;
        auto ob = id_to_block.find(other);
        // However many branches enter the calling side: an inline cache's
        // or an element access's one slow call is where every one of its
        // tests fails to.
        if (ob != id_to_block.end()) {
            const bool s_call = has_call(s);
            const bool o_call = has_call(*ob->second);
            if (s_call != o_call) return s_call ? -120 : 45;
        }
        if (entries[s.id] != 1) return 0;
        const BlockBranchTargets& st = targets_of[s.id];
        if (st.targets.size() == 1 && st.targets[0] == other) return 45;
        if (ob == id_to_block.end() || entries[other] != 1) return 0;
        const bool s_copies = is_copy_block(s), o_copies = is_copy_block(*ob->second);
        if (s_copies != o_copies) return s_copies ? -45 : 45;
        return 0;
    };

    // Trace building loop for hot/regular blocks
    while (layout.size() < non_cold_count) {
        BlockBranchTargets bt = get_branch_targets(*curr);

        LirBlock* best_succ = nullptr;
        int best_score = -10000;

        for (uint32_t succ_id : bt.targets) {
            if (placed.count(succ_id)) continue;
            auto it = id_to_block.find(succ_id);
            if (it == id_to_block.end()) continue;
            LirBlock* s = it->second;

            int score = 0;
            if (cold_blocks.count(s->id)) {
                score -= 5000;
            } else {
                if (opts.branch_prob && opts.mir_function) {
                    const BasicBlock* curr_mb = opts.mir_function->get_block_by_name(curr->name);
                    const BasicBlock* s_mb = opts.mir_function->get_block_by_name(s->name);
                    if (curr_mb && s_mb) {
                        double prob = opts.branch_prob->get_edge_probability(curr_mb, s_mb);
                        uint64_t edge_cnt = opts.branch_prob->get_edge_count(curr_mb, s_mb);
                        score += static_cast<int>(prob * 10000.0) + (edge_cnt > 0 ? 500 : 0);
                    }
                }

                score += static_cast<int>(s->loop_depth) * 100;
                if (s->loop_depth > curr->loop_depth) {
                    score += 80;
                } else if (s->loop_depth == curr->loop_depth) {
                    score += 50;
                } else {
                    score -= 100;
                }

                const uint32_t preferred = true_side(*curr, bt);
                if (s->id == (preferred != UINT32_MAX ? preferred : bt.fallthrough_target) &&
                    s->loop_depth >= curr->loop_depth) {
                    score += 40;
                }
                if (s->loop_depth == curr->loop_depth) score += shape_score(*curr, bt, *s);
                if (bt.single_unconditional_jump) {
                    score += 60;
                }
            }

            if (score > best_score) {
                best_score = score;
                best_succ = s;
            }
        }

        if (best_succ && !cold_blocks.count(best_succ->id)) {
            curr = best_succ;
            layout.push_back(curr);
            placed.insert(curr->id);
        } else {
            // End of current trace: pick best unplaced block to start new trace
            // — the highest start score, the earliest block among equals.
            LirBlock* next_trace_start = nullptr;
            while (!trace_starts.empty()) {
                LirBlock* b = fn.blocks[static_cast<size_t>(-trace_starts.top().second)].get();
                if (!placed.count(b->id)) {
                    next_trace_start = b;
                    break;
                }
                trace_starts.pop();
            }

            if (next_trace_start) {
                curr = next_trace_start;
                layout.push_back(curr);
                placed.insert(curr->id);
            } else {
                break;
            }
        }
    }

    rotate_loop_tests(layout, cold_blocks);

    // Place cold blocks (and any other remaining unplaced blocks) at the end
    if (opts.cold_block_at_end) {
        for (const auto& b : fn.blocks) {
            if (b && !placed.count(b->id)) {
                layout.push_back(b.get());
                placed.insert(b->id);
            }
        }
    }

    // Rebuild fn.blocks in the new layout order
    std::unordered_map<uint32_t, std::unique_ptr<LirBlock>> block_storage;
    for (auto& b : fn.blocks) {
        if (b) {
            uint32_t id = b->id;
            block_storage[id] = std::move(b);
        }
    }

    fn.blocks.clear();
    fn.blocks.reserve(layout.size());
    for (LirBlock* b : layout) {
        if (b && block_storage.count(b->id)) {
            fn.blocks.push_back(std::move(block_storage[b->id]));
        }
    }

    // Eliminate redundant unconditional jumps where target is immediate fall-through successor
    // unless crossing the hot->cold partition boundary.
    for (size_t i = 0; i + 1 < fn.blocks.size(); ++i) {
        auto& b = fn.blocks[i];
        if (!b || b->instructions.empty()) continue;
        if (!b->cold && fn.blocks[i + 1] && fn.blocks[i + 1]->cold) continue;
        uint32_t next_id = fn.blocks[i + 1]->id;
        const auto& last = *b->instructions.back();
        if (last.opcode == LirOpcode::Jmp && !last.uses.empty() &&
            last.uses[0].is_label() && last.uses[0].label_id == next_id) {
            b->instructions.pop_back();
        }
    }
}

void optimize_block_layout(LirFunction& fn) {
    optimize_block_layout(fn, BlockLayoutOptions());
}

} // namespace brass::codegen
