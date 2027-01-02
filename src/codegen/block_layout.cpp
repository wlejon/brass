#include <brass/codegen/block_layout.hpp>
#include <brass/mir/function.hpp>
#include <brass/mir/branch_probability.hpp>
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
    uint32_t inline_targets[2] = {0, 0};
    uint32_t inline_count = 0;
    std::vector<uint32_t> overflow;
    uint32_t fallthrough_target = UINT32_MAX;
    bool single_unconditional_jump = false;

    size_t size() const noexcept { return inline_count + overflow.size(); }
    bool empty() const noexcept { return inline_count == 0; }
    uint32_t operator[](size_t i) const noexcept {
        return i < inline_count ? inline_targets[i] : overflow[i - inline_count];
    }
    void push_unique(uint32_t id) {
        for (uint32_t i = 0; i < inline_count; ++i) {
            if (inline_targets[i] == id) return;
        }
        for (uint32_t x : overflow) {
            if (x == id) return;
        }
        if (inline_count < 2) {
            inline_targets[inline_count++] = id;
        } else {
            overflow.push_back(id);
        }
    }
    template <typename Fn>
    void for_each(Fn&& fn) const {
        for (uint32_t i = 0; i < inline_count; ++i) fn(inline_targets[i]);
        for (uint32_t x : overflow) fn(x);
    }
};

constexpr uint32_t kInvalidIdx = UINT32_MAX;

struct BlockIdIndex {
    std::vector<uint32_t> dense;
    std::unordered_map<uint32_t, uint32_t> sparse;
    bool use_dense = false;

    void build(const std::vector<std::unique_ptr<LirBlock>>& blocks) {
        const size_t n = blocks.size();
        uint32_t max_id = 0;
        for (const auto& b : blocks) {
            if (b && b->id > max_id) max_id = b->id;
        }
        const size_t limit = std::max<size_t>(n * 4 + 64, 4096);
        if (max_id <= limit && max_id < (1u << 20)) {
            use_dense = true;
            dense.assign(static_cast<size_t>(max_id) + 1, kInvalidIdx);
            for (size_t i = 0; i < n; ++i) {
                if (blocks[i]) dense[blocks[i]->id] = static_cast<uint32_t>(i);
            }
        } else {
            use_dense = false;
            sparse.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                if (blocks[i]) sparse[blocks[i]->id] = static_cast<uint32_t>(i);
            }
        }
    }

    uint32_t find(uint32_t id) const noexcept {
        if (use_dense) {
            return id < dense.size() ? dense[id] : kInvalidIdx;
        }
        auto it = sparse.find(id);
        return it == sparse.end() ? kInvalidIdx : it->second;
    }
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
            res.push_unique(inst.uses[0].label_id);
            if (inst.opcode == LirOpcode::Jcc) ++jcc_count;
        }
    }

    const auto& last = *block.instructions[n - 1];
    if (last.opcode == LirOpcode::Jmp && !last.uses.empty() && last.uses[0].is_label()) {
        res.fallthrough_target = last.uses[0].label_id;
        res.single_unconditional_jump = (jcc_count == 0);
        return res;
    }

    if (!res.empty()) {
        return res;
    }

    // Fallback to CFG successors if present
    for (const LirBlock* succ : block.successors) {
        if (succ) {
            res.push_unique(succ->id);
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

void rotate_loop_tests(std::vector<LirBlock*>& layout,
                       const BlockIdIndex& id_index,
                       const std::vector<uint8_t>& cold,
                       std::vector<BlockBranchTargets>& targets_of) {
    std::vector<uint32_t> seen_stamp(cold.size(), 0);
    std::vector<const LirBlock*> work;
    uint32_t stamp = 0;

    auto is_cold_id = [&](uint32_t id) -> bool {
        const uint32_t idx = id_index.find(id);
        return idx != kInvalidIdx && cold[idx] != 0;
    };

    for (size_t i = 1; i + 2 < layout.size(); ++i) {
        LirBlock* h = layout[i];
        if (!h || h->loop_depth == 0 || h->rotated_loop_test || is_cold_id(h->id) ||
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
        auto dominated = [&](const LirBlock* from, uint32_t from_idx) {
            if (++stamp == 0) {
                std::fill(seen_stamp.begin(), seen_stamp.end(), 0);
                stamp = 1;
            }
            seen_stamp[from_idx] = stamp;
            size_t seen_count = 1;
            work.clear();
            work.push_back(from);
            while (!work.empty()) {
                const LirBlock* b = work.back();
                work.pop_back();
                if (b->predecessors.empty()) return false;
                for (const LirBlock* p : b->predecessors) {
                    if (!p || p == h) continue;
                    const uint32_t p_idx = id_index.find(p->id);
                    if (p_idx == kInvalidIdx) return false;
                    if (seen_stamp[p_idx] == stamp) continue;
                    seen_stamp[p_idx] = stamp;
                    if (++seen_count > kMaxLoopBlocks) return false;
                    work.push_back(p);
                }
            }
            return true;
        };
        auto is_latch_to_h = [&](uint32_t b_idx) {
            const BlockBranchTargets& bt = targets_of[b_idx];
            if (bt.fallthrough_target != h->id || bt.empty()) return false;
            if (bt.single_unconditional_jump && bt.size() == 1) return true;
            bool ok = true;
            bt.for_each([&](uint32_t t) {
                if (t != h->id && !is_cold_id(t)) ok = false;
            });
            return ok;
        };
        size_t end = i + 1;
        while (end < layout.size() && end <= i + kMaxRotatedRun) {
            LirBlock* b = layout[end];
            if (!b || is_cold_id(b->id) || b->loop_depth == 0 || b->id == exit) break;
            ++end;
        }
        size_t latch = 0;
        for (size_t j = end; j-- > i + 1;) {
            LirBlock* b = layout[j];
            const uint32_t b_idx = id_index.find(b->id);
            if (b_idx != kInvalidIdx && is_latch_to_h(b_idx) && dominated(b, b_idx)) {
                latch = j;
                break;
            }
        }
        if (latch == 0) continue;
        if (t_true != body) {
            jcc.condition = x64::invert(jcc.condition);
            jcc.uses[0] = LirOperand::label(body);
            jmp.uses[0] = LirOperand::label(exit);
            const uint32_t h_idx = id_index.find(h->id);
            if (h_idx != kInvalidIdx) targets_of[h_idx].fallthrough_target = exit;
        }
        layout[i + 1]->rotated_loop_top = true;
        h->rotated_loop_top = false;
        h->rotated_loop_test = true;
        std::rotate(layout.begin() + static_cast<std::ptrdiff_t>(i),
                    layout.begin() + static_cast<std::ptrdiff_t>(i + 1),
                    layout.begin() + static_cast<std::ptrdiff_t>(latch + 1));
        // Re-inspect the newly shifted layout[i] (the loop body) so nested inner
        // loops inside an outer loop are rotated too; `rotated_loop_test` bounds
        // total rotations to at most layout.size().
        --i;
    }
}

void optimize_block_layout(LirFunction& fn, const BlockLayoutOptions& opts) {
    const size_t n = fn.blocks.size();
    if (n <= 1) return;

    // Ensure every block (except return/halt) has an explicit jump if it implicitly fell through
    for (size_t i = 0; i < n; ++i) {
        auto& b = fn.blocks[i];
        if (!b || b->instructions.empty()) continue;
        const auto& last = *b->instructions.back();
        if (last.opcode != LirOpcode::Jmp && last.opcode != LirOpcode::Ret &&
            last.opcode != LirOpcode::GuardExit && last.opcode != LirOpcode::Trap) {
            if (i + 1 < n && fn.blocks[i + 1]) {
                auto jmp = std::make_unique<LirInst>(LirOpcode::Jmp);
                jmp->add_use(LirOperand::label(fn.blocks[i + 1]->id));
                b->append_inst(std::move(jmp));
            }
        }
    }

    BlockIdIndex id_index;
    id_index.build(fn.blocks);

    std::vector<uint8_t> cold(n, 0);
    std::vector<uint32_t> cold_work;
    for (size_t i = 0; i < n; ++i) {
        const auto& b = fn.blocks[i];
        if (!b) continue;
        if (is_block_cold(fn, *b, opts)) {
            cold[i] = 1;
            cold_work.push_back(static_cast<uint32_t>(i));
        }
    }
    const uint32_t entry_idx = 0;

    // Per block, how many blocks branch to it, and where it goes.
    std::vector<BlockBranchTargets> targets_of(n);
    std::vector<uint32_t> entries(n, 0);
    for (size_t i = 0; i < n; ++i) {
        const auto& b = fn.blocks[i];
        if (!b) continue;
        BlockBranchTargets t = get_branch_targets(*b);
        t.for_each([&](uint32_t x) {
            const uint32_t x_idx = id_index.find(x);
            if (x_idx != kInvalidIdx) ++entries[x_idx];
        });
        targets_of[i] = std::move(t);
    }

    // What only cold blocks branch to is cold too: the code a miss runs
    // (the full inline cache read behind a static guard, its own hit and
    // merge) is named for the miss only at its first block. A block some
    // block that is not cold enters stays, so a loop entered from cold code
    // only keeps its body where its own back edge leaves it, and every merge
    // with the hot path stays hot.
    {
        std::vector<uint32_t> warm_entries(n, 0);  // entries from blocks not cold
        for (size_t i = 0; i < n; ++i) {
            if (!fn.blocks[i] || cold[i]) continue;
            targets_of[i].for_each([&](uint32_t x) {
                const uint32_t x_idx = id_index.find(x);
                if (x_idx != kInvalidIdx) ++warm_entries[x_idx];
            });
        }
        std::vector<uint32_t> work = cold_work;
        while (!work.empty()) {
            const uint32_t c = work.back();
            work.pop_back();
            targets_of[c].for_each([&](uint32_t x) {
                const uint32_t x_idx = id_index.find(x);
                if (x_idx == kInvalidIdx || cold[x_idx] || warm_entries[x_idx] != 0 || x_idx == entry_idx) {
                    return;
                }
                cold[x_idx] = 1;
                targets_of[x_idx].for_each([&](uint32_t y) {
                    const uint32_t y_idx = id_index.find(y);
                    if (y_idx != kInvalidIdx && warm_entries[y_idx] > 0) --warm_entries[y_idx];
                });
                work.push_back(x_idx);
            });
        }
    }

    // Backward cold propagation: any non-entry block whose every outgoing
    // edge goes to a cold block (e.g. a critical-edge copy block entering a
    // cold handler or IC miss) is cold too.
    {
        std::vector<uint32_t> non_cold_succs(n, 0);
        std::vector<uint32_t> pred_off(n + 1, 0);
        for (size_t i = 0; i < n; ++i) {
            if (!fn.blocks[i]) continue;
            targets_of[i].for_each([&](uint32_t x) {
                const uint32_t x_idx = id_index.find(x);
                if (x_idx == kInvalidIdx) {
                    ++non_cold_succs[i];
                } else {
                    if (!cold[x_idx]) ++non_cold_succs[i];
                    ++pred_off[x_idx + 1];
                }
            });
        }
        for (size_t i = 1; i <= n; ++i) pred_off[i] += pred_off[i - 1];
        std::vector<uint32_t> preds(pred_off[n], 0);
        std::vector<uint32_t> cursor = pred_off;
        for (size_t i = 0; i < n; ++i) {
            if (!fn.blocks[i]) continue;
            targets_of[i].for_each([&](uint32_t x) {
                const uint32_t x_idx = id_index.find(x);
                if (x_idx != kInvalidIdx) {
                    preds[cursor[x_idx]++] = static_cast<uint32_t>(i);
                }
            });
        }
        std::vector<uint32_t> work;
        for (size_t i = 1; i < n; ++i) {
            if (fn.blocks[i] && !cold[i] && !targets_of[i].empty() && non_cold_succs[i] == 0) {
                cold[i] = 1;
                work.push_back(static_cast<uint32_t>(i));
            }
        }
        while (!work.empty()) {
            const uint32_t c = work.back();
            work.pop_back();
            for (uint32_t k = pred_off[c]; k < pred_off[c + 1]; ++k) {
                const uint32_t p = preds[k];
                if (non_cold_succs[p] > 0 && --non_cold_succs[p] == 0 && p != entry_idx && !cold[p]) {
                    cold[p] = 1;
                    work.push_back(p);
                }
            }
        }
    }

    // Emission reads the mark: a cold block is not aligned.
    for (size_t i = 0; i < n; ++i) {
        if (fn.blocks[i] && cold[i]) fn.blocks[i]->cold = true;
    }

    std::vector<LirBlock*> layout;
    layout.reserve(n);
    std::vector<uint8_t> placed(n, 0);

    // Entry block must remain first (blocks[0])
    LirBlock* entry = fn.blocks[0].get();
    layout.push_back(entry);
    placed[0] = 1;

    uint32_t curr_idx = 0;
    LirBlock* curr = entry;

    size_t non_cold_count = 0;
    for (size_t i = 0; i < n; ++i) {
        if (fn.blocks[i] && !cold[i]) {
            non_cold_count++;
        }
    }

    // Every block that can start a trace, by its start score (a block's own
    // property, so fixed up front), highest first and earliest first among
    // equals; a block placed since it was queued is skipped when it surfaces.
    // Rescanning every block for the best one at each trace's end was traces
    // x blocks — quadratic in a function of many short if/else traces.
    std::priority_queue<std::pair<int, int64_t>> trace_starts;
    for (size_t i = 0; i < n; ++i) {
        const auto& b = fn.blocks[i];
        if (!b || cold[i]) continue;
        int b_score = static_cast<int>(b->loop_depth) * 10;
        if (opts.block_freq && opts.mir_function) {
            const BasicBlock* mb = opts.mir_function->get_block_by_name(b->name);
            if (mb) {
                b_score += static_cast<int>(std::min<uint64_t>(1000, opts.block_freq->get_block_count(mb)));
            }
        }
        trace_starts.push({b_score, -static_cast<int64_t>(i)});
    }

    std::vector<int8_t> has_call_cache(n, -1);
    std::vector<int8_t> is_copy_cache(n, -1);
    auto cached_has_call = [&](uint32_t idx) -> bool {
        if (has_call_cache[idx] < 0) has_call_cache[idx] = has_call(*fn.blocks[idx]) ? 1 : 0;
        return has_call_cache[idx] != 0;
    };
    auto cached_is_copy = [&](uint32_t idx) -> bool {
        if (is_copy_cache[idx] < 0) is_copy_cache[idx] = is_copy_block(*fn.blocks[idx]) ? 1 : 0;
        return is_copy_cache[idx] != 0;
    };

    // Of a two-way branch, the side the MIR branch names first (its true
    // target, or the block that carries that edge's copies): where nothing
    // else tells the sides apart, the front end's order does — the likely
    // side first, as a guard's hit before its miss, an Array before a typed
    // array, two Numbers before the generic compare. Instruction selection
    // turns a branch either way (a side's copies decide which one the `jmp`
    // names), so the jump target says nothing.
    auto true_side = [&](const LirBlock& from, const BlockBranchTargets& bt) -> uint32_t {
        if (bt.size() != 2 || from.instructions.empty()) return UINT32_MAX;
        const LirInst& last = *from.instructions.back();
        if (last.opcode != LirOpcode::Jmp || !last.mir_origin || last.mir_origin->opcode() != Opcode::br_if) {
            return UINT32_MAX;
        }
        const BasicBlock* t = last.mir_origin->true_target().block;
        const BasicBlock* f = last.mir_origin->false_target().block;
        if (!t || !f || t == f) return UINT32_MAX;
        for (size_t k = 0; k < 2; ++k) {
            const uint32_t x = bt[k];
            if (x == t->id()) return x;
            const uint32_t x_idx = id_index.find(x);
            if (x_idx != kInvalidIdx) {
                const BlockBranchTargets& xt = targets_of[x_idx];
                if (xt.size() == 1 && xt[0] == t->id() && cached_is_copy(x_idx)) {
                    return x;
                }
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
    auto shape_score = [&](const LirBlock& from, const BlockBranchTargets& bt, uint32_t s_idx, const LirBlock& s) {
        if (bt.size() != 2) return 0;
        const uint32_t other = bt[0] == s.id ? bt[1] : bt[0];
        if (other == s.id || other == from.id) return 0;
        const uint32_t o_idx = id_index.find(other);
        // However many branches enter the calling side: an inline cache's
        // or an element access's one slow call is where every one of its
        // tests fails to.
        if (o_idx != kInvalidIdx) {
            const bool s_call = cached_has_call(s_idx);
            const bool o_call = cached_has_call(o_idx);
            if (s_call != o_call) return s_call ? -120 : 45;
        }
        if (entries[s_idx] != 1) return 0;
        const BlockBranchTargets& st = targets_of[s_idx];
        if (st.size() == 1 && st[0] == other) return 45;
        if (o_idx == kInvalidIdx || entries[o_idx] != 1) return 0;
        const bool s_copies = cached_is_copy(s_idx), o_copies = cached_is_copy(o_idx);
        if (s_copies != o_copies) return s_copies ? -45 : 45;
        return 0;
    };

    // Trace building loop for hot/regular blocks
    while (layout.size() < non_cold_count) {
        const BlockBranchTargets& bt = targets_of[curr_idx];
        const uint32_t preferred = true_side(*curr, bt);
        const uint32_t pref_target = preferred != UINT32_MAX ? preferred : bt.fallthrough_target;

        uint32_t best_idx = kInvalidIdx;
        int best_score = -10000;

        bt.for_each([&](uint32_t succ_id) {
            const uint32_t s_idx = id_index.find(succ_id);
            if (s_idx == kInvalidIdx || placed[s_idx]) return;
            LirBlock* s = fn.blocks[s_idx].get();

            int score = 0;
            if (cold[s_idx]) {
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

                if (s->id == pref_target && s->loop_depth >= curr->loop_depth) {
                    score += 40;
                }
                if (s->loop_depth == curr->loop_depth) score += shape_score(*curr, bt, s_idx, *s);
                if (bt.single_unconditional_jump) {
                    score += 60;
                }
            }

            if (score > best_score) {
                best_score = score;
                best_idx = s_idx;
            }
        });

        if (best_idx != kInvalidIdx && !cold[best_idx]) {
            curr_idx = best_idx;
            curr = fn.blocks[curr_idx].get();
            layout.push_back(curr);
            placed[curr_idx] = 1;
        } else {
            // End of current trace: pick best unplaced block to start new trace
            // — the highest start score, the earliest block among equals.
            uint32_t next_idx = kInvalidIdx;
            while (!trace_starts.empty()) {
                const uint32_t cand = static_cast<uint32_t>(-trace_starts.top().second);
                if (!placed[cand]) {
                    next_idx = cand;
                    break;
                }
                trace_starts.pop();
            }

            if (next_idx != kInvalidIdx) {
                curr_idx = next_idx;
                curr = fn.blocks[curr_idx].get();
                layout.push_back(curr);
                placed[curr_idx] = 1;
            } else {
                break;
            }
        }
    }

    rotate_loop_tests(layout, id_index, cold, targets_of);

    // Place cold blocks (and any other remaining unplaced blocks) at the end
    if (opts.cold_block_at_end) {
        for (size_t i = 0; i < n; ++i) {
            if (fn.blocks[i] && !placed[i]) {
                layout.push_back(fn.blocks[i].get());
                placed[i] = 1;
            }
        }
    }

    // Rebuild fn.blocks in the new layout order
    std::vector<std::unique_ptr<LirBlock>> old_blocks = std::move(fn.blocks);
    fn.blocks.clear();
    fn.blocks.reserve(layout.size());
    for (LirBlock* b : layout) {
        if (!b) continue;
        const uint32_t idx = id_index.find(b->id);
        if (idx != kInvalidIdx && old_blocks[idx]) {
            fn.blocks.push_back(std::move(old_blocks[idx]));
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
