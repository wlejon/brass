#include <brass/codegen/live_range.hpp>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace brass::codegen {

template <typename Vec>
[[maybe_unused]] static bool contains_vreg(const Vec& vec, VReg v) {
    return std::find(vec.begin(), vec.end(), v) != vec.end();
}

template <typename Vec>
[[maybe_unused]] static void add_vreg_unique(Vec& vec, VReg v) {
    if (v.is_valid() && !contains_vreg(vec, v)) {
        vec.push_back(v);
    }
}

void LiveInterval::add_range(uint32_t s, uint32_t e) {
    if (s > e) return;
    start_id = std::min(start_id, s);
    end_id = std::max(end_id, e);

    if (segments.empty()) {
        segments.push_back({s, e});
        return;
    }

    // Merge with the existing segments: every one that touches or overlaps
    // [s, e] — they are sorted, disjoint and never adjacent, so those form
    // one contiguous run — collapses with it into a single segment in place.
    auto lo = std::lower_bound(segments.begin(), segments.end(), s,
        [](const LiveRangeSegment& seg, uint32_t v) { return seg.end + 1 < v; });
    auto hi = std::upper_bound(lo, segments.end(), e,
        [](uint32_t v, const LiveRangeSegment& seg) { return v + 1 < seg.start; });
    LiveRangeSegment merged{s, e};
    if (lo != hi) {
        merged.start = std::min(merged.start, lo->start);
        merged.end = std::max(merged.end, (hi - 1)->end);
        *lo = merged;
        segments.erase(lo + 1, hi);
    } else {
        segments.insert(lo, merged);
    }
}

void LiveInterval::shorten_start(uint32_t from_id) {
    if (segments.empty()) {
        segments.push_back({from_id, from_id + 1});
        start_id = from_id;
        end_id = std::max(end_id, from_id + 1);
        return;
    }

    bool covered = false;
    for (auto& seg : segments) {
        if (seg.start <= from_id && seg.end >= from_id) {
            seg.start = from_id;
            covered = true;
            break;
        }
    }
    // A definition no later use reads (a value redefined before its next
    // read) still writes its location: it is live at the instruction.
    if (!covered) {
        add_range(from_id, from_id + 1);
        return;
    }

    start_id = UINT32_MAX;
    for (const auto& seg : segments) {
        start_id = std::min(start_id, seg.start);
    }
}

void LiveInterval::add_use_pos(uint32_t id, bool is_def, bool requires_reg, PReg fixed) {
    if (fixed.is_valid()) has_fixed_use = true;
    use_positions.push_back(UsePosition{id, is_def, requires_reg, fixed});
    start_id = std::min(start_id, id);
    end_id = std::max(end_id, id);
}

// Segments are kept sorted by start and disjoint (add_range merges, shorten_start
// only moves a start later), so both queries below are searches, not scans.
bool LiveInterval::covers(uint32_t id) const noexcept {
    if (id < start_id || id > end_id) return false;
    auto it = std::upper_bound(segments.begin(), segments.end(), id,
        [](uint32_t v, const LiveRangeSegment& seg) { return v < seg.start; });
    return it != segments.begin() && (it - 1)->contains(id);
}

bool LiveInterval::overlaps(const LiveInterval& other) const noexcept {
    if (end_id <= other.start_id || other.end_id <= start_id) return false;
    auto a = segments.begin();
    auto b = other.segments.begin();
    while (a != segments.end() && b != other.segments.end()) {
        if (a->overlaps(*b)) return true;
        if (a->end < b->end) ++a; else ++b;
    }
    return false;
}

uint32_t LiveInterval::next_use_after(uint32_t id) const noexcept {
    for (const auto& pos : use_positions) {
        if (pos.inst_id > id) {
            return pos.inst_id;
        }
    }
    return UINT32_MAX;
}

uint32_t LiveInterval::first_use() const noexcept {
    if (use_positions.empty()) return UINT32_MAX;
    uint32_t min_id = UINT32_MAX;
    for (const auto& pos : use_positions) {
        min_id = std::min(min_id, pos.inst_id);
    }
    return min_id;
}

std::string to_string(const LiveInterval& interval) {
    std::ostringstream ss;
    ss << "%v" << interval.vreg.id << " [" << interval.start_id << ", " << interval.end_id << "] segments: ";
    for (size_t i = 0; i < interval.segments.size(); ++i) {
        if (i > 0) ss << ", ";
        ss << "[" << interval.segments[i].start << ", " << interval.segments[i].end << "]";
    }
    ss << " uses: {";
    for (size_t i = 0; i < interval.use_positions.size(); ++i) {
        if (i > 0) ss << ", ";
        ss << interval.use_positions[i].inst_id << (interval.use_positions[i].is_def ? "d" : "u");
    }
    ss << "} weight=" << interval.spill_weight;
    return ss.str();
}

LivenessAnalysis::LivenessAnalysis(LirFunction& fn)
    : fn_(fn) {}

void LivenessAnalysis::run() {
    intervals_.clear();
    block_liveness_dense_.clear();
    block_liveness_owner_.clear();
    block_liveness_fallback_.clear();
    call_inst_ids_.clear();
    has_loops_ = false;

    uint32_t max_id = 0;
    for (const auto& block : fn_.blocks) {
        if (block->id > max_id) max_id = block->id;
    }
    if (!fn_.blocks.empty() && max_id < 65536u) {
        block_liveness_dense_.resize(static_cast<size_t>(max_id) + 1);
        block_liveness_owner_.assign(static_cast<size_t>(max_id) + 1, nullptr);
        for (const auto& block : fn_.blocks) {
            if (block_liveness_owner_[block->id] == nullptr) {
                block_liveness_owner_[block->id] = block.get();
            }
        }
    }

    // 1. Initialize intervals for all virtual registers
    intervals_.resize(fn_.vreg_table.size());
    for (size_t i = 0; i < fn_.vreg_table.size(); ++i) {
        intervals_[i] = LiveInterval(fn_.vreg_table[i].vreg);
    }

    // 2. Assign instruction IDs
    assign_instruction_ids();
    find_guard_exits();

    // 3. Compute local defs/uses for each block
    compute_local_liveness();

    // 4. Compute global LiveIn and LiveOut
    compute_global_liveness();

    // 5. Build live intervals
    build_intervals();

    // 5.5 Compute loop depths
    compute_loop_depths();

    // 6. Compute spill weights
    compute_spill_weights();
}

void LivenessAnalysis::assign_instruction_ids() {
    uint32_t current_id = 0;
    for (auto& block : fn_.blocks) {
        BlockLiveness& bl = ensure_block_liveness(block.get());
        bl.start_id = current_id;
        for (auto& inst : block->instructions) {
            inst->id = current_id;
            // The GC points: a call that reaches none (no_gc_point: a
            // `nocollect` or `pure` callee, the write barrier) moves no
            // object, so a reference live across it may stay in a register.
            if ((inst->is_call() && !inst->no_gc_point) || inst->opcode == LirOpcode::Safepoint) {
                call_inst_ids_.push_back(current_id);
            }
            current_id += 2; // Step by 2 for split points
        }
        bl.end_id = (current_id > 0) ? current_id - 2 : 0;
    }
}

// A guard's exit block holds only its GuardExit, which reads the guard's
// state, and is entered only from the guard's Jcc: nothing runs between the
// two, so each state value is read where the Jcc is, from the place it had
// there. The block's uses are therefore counted at the Jcc. Isel creates
// these blocks after all the others, so counted where they stand every state
// value would stay live, and hold a register or a spill slot, from its
// definition to the end of the function: an armed guard's operands (the boxed
// inputs of an arithmetic site, which the fast path otherwise leaves dead once
// unboxed) and every value of a loop body its guards name would compete for
// registers across the whole rest of the function.
void LivenessAnalysis::find_guard_exits() {
    guard_exits_.clear();
    std::unordered_map<uint32_t, const LirBlock*> candidates;
    for (const auto& block : fn_.blocks) {
        if (block->instructions.size() == 1 && block->instructions.front()->opcode == LirOpcode::GuardExit &&
            block->successors.empty()) {
            candidates.emplace(block->id, block.get());
        }
    }
    if (candidates.empty()) return;
    // Every edge into a candidate must be a Jcc naming it.
    std::unordered_map<uint32_t, bool> ok;
    for (const auto& [id, b] : candidates) ok[id] = true;
    for (const auto& block : fn_.blocks) {
        std::unordered_map<uint32_t, bool> by_jcc;
        for (const auto& inst : block->instructions) {
            for (const auto& u : inst->uses) {
                if (!u.is_label() || !candidates.count(u.label_id)) continue;
                if (inst->opcode == LirOpcode::Jcc) {
                    by_jcc[u.label_id] = true;
                } else {
                    ok[u.label_id] = false;
                }
            }
        }
        for (const auto* succ : block->successors) {
            if (succ && candidates.count(succ->id) && !by_jcc.count(succ->id)) ok[succ->id] = false;
        }
    }
    for (const auto& [id, b] : candidates) {
        if (ok[id]) guard_exits_.emplace(id, b->instructions.front().get());
    }
}

const LirInst* LivenessAnalysis::guard_exit_taken_by(const LirInst& inst) const {
    if (inst.opcode != LirOpcode::Jcc || guard_exits_.empty()) return nullptr;
    for (const auto& u : inst.uses) {
        if (!u.is_label()) continue;
        auto it = guard_exits_.find(u.label_id);
        if (it != guard_exits_.end()) return it->second;
    }
    return nullptr;
}

void LivenessAnalysis::compute_local_liveness() {
    const size_t num_vregs = fn_.vreg_table.size();
    std::vector<uint8_t> def_set(num_vregs, 0);
    std::vector<uint8_t> use_set(num_vregs, 0);

    for (const auto& block : fn_.blocks) {
        BlockLiveness& bl = ensure_block_liveness(block.get());
        bl.defs.clear();
        bl.uses.clear();

        auto add_use = [&](VReg v) {
            if (v.is_valid() && v.id < num_vregs && !def_set[v.id]) {
                if (!use_set[v.id]) {
                    use_set[v.id] = 1;
                    bl.uses.push_back(v);
                }
            }
        };

        auto add_def = [&](VReg v) {
            if (v.is_valid() && v.id < num_vregs) {
                if (!def_set[v.id]) {
                    def_set[v.id] = 1;
                    bl.defs.push_back(v);
                }
            }
        };

        // A guard exit block's uses belong to the Jcc that enters it.
        const bool is_guard_exit = guard_exits_.count(block->id) != 0;
        for (const auto& inst : block->instructions) {
            if (is_guard_exit) break;
            auto add_uses_of = [&](const LirInst& reader) {
                for (const auto& u : reader.uses) {
                    if (u.is_vreg()) {
                        add_use(u.vreg_val);
                    } else if (u.is_mem()) {
                        add_use(u.mem_val.base_vreg);
                        add_use(u.mem_val.index_vreg);
                    }
                }
            };
            if (!inst->ignores_uses()) add_uses_of(*inst);
            if (const LirInst* exit = guard_exit_taken_by(*inst)) add_uses_of(*exit);
            for (const auto& d : inst->defs) {
                if (d.is_vreg()) {
                    add_def(d.vreg_val);
                } else if (d.is_mem()) {
                    add_use(d.mem_val.base_vreg);
                    add_use(d.mem_val.index_vreg);
                }
            }
        }

        for (VReg v : bl.defs) def_set[v.id] = 0;
        for (VReg v : bl.uses) use_set[v.id] = 0;
    }
}

// The least solution of
//     live_in(B)  = uses(B) ∪ (live_out(B) − defs(B))
//     live_out(B) = ∪ live_in(S) over B's successors S
// found one register at a time: from each block with an upward-exposed use,
// walk predecessors backwards, marking the register live out of each and live
// into each that does not define it, and stop where it is defined or already
// marked. The work is the size of the answer. The textbook solver — a bit
// vector per block over every register — is blocks x registers of memory and
// of work, and a bundled library's top level (sixty thousand blocks, three
// hundred thousand registers) needed gigabytes and minutes.
void LivenessAnalysis::compute_global_liveness() {
    const size_t num_vregs = fn_.vreg_table.size();
    const size_t n = fn_.blocks.size();
    ScratchVector<BlockLiveness*> info(n);
    for (size_t i = 0; i < n; ++i) {
        info[i] = &ensure_block_liveness(fn_.blocks[i].get());
        info[i]->live_in.clear();
        info[i]->live_out.clear();
    }
    if (num_vregs == 0 || n == 0) return;

    ScratchVector<uint32_t> dense_index;
    ScratchMap<const LirBlock*, uint32_t> fallback_index;
    if (!block_liveness_owner_.empty()) {
        dense_index.assign(block_liveness_owner_.size(), UINT32_MAX);
        for (size_t i = 0; i < n; ++i) {
            const LirBlock* b = fn_.blocks[i].get();
            if (b->id < block_liveness_owner_.size() && block_liveness_owner_[b->id] == b) {
                dense_index[b->id] = static_cast<uint32_t>(i);
            } else {
                fallback_index.emplace(b, static_cast<uint32_t>(i));
            }
        }
    } else {
        fallback_index.reserve(n);
        for (size_t i = 0; i < n; ++i) fallback_index.emplace(fn_.blocks[i].get(), static_cast<uint32_t>(i));
    }
    auto idx_of = [&](const LirBlock* b) -> uint32_t {
        if (!b) return UINT32_MAX;
        if (b->id < dense_index.size() && block_liveness_owner_[b->id] == b) return dense_index[b->id];
        if (!fallback_index.empty()) {
            if (auto it = fallback_index.find(b); it != fallback_index.end()) return it->second;
        }
        return UINT32_MAX;
    };

    // Predecessors come from the successor lists, the edges the equations
    // read, so the walk cannot miss one (stored flat in CSR).
    ScratchVector<uint32_t> pred_off(n + 1, 0);
    for (size_t i = 0; i < n; ++i) {
        for (const auto* succ : fn_.blocks[i]->successors) {
            const uint32_t si = idx_of(succ);
            if (si != UINT32_MAX) ++pred_off[si + 1];
        }
    }
    for (size_t i = 0; i < n; ++i) pred_off[i + 1] += pred_off[i];
    ScratchVector<uint32_t> pred_edges(pred_off[n]);
    {
        ScratchVector<uint32_t> fill(pred_off.begin(), pred_off.end() - 1);
        for (size_t i = 0; i < n; ++i) {
            for (const auto* succ : fn_.blocks[i]->successors) {
                const uint32_t si = idx_of(succ);
                if (si != UINT32_MAX) pred_edges[fill[si]++] = static_cast<uint32_t>(i);
            }
        }
    }

    // Per register, the blocks using it upward-exposed and the blocks
    // defining it: flat arrays indexed by per-register offsets.
    auto bucket = [&](ScratchVector<VReg> BlockLiveness::*member, ScratchVector<uint32_t>& start,
                      ScratchVector<uint32_t>& blocks) {
        start.assign(num_vregs + 1, 0);
        for (size_t i = 0; i < n; ++i) {
            for (VReg v : info[i]->*member) {
                if (v.is_valid() && v.id < num_vregs) ++start[v.id + 1];
            }
        }
        for (size_t v = 0; v < num_vregs; ++v) start[v + 1] += start[v];
        blocks.resize(start[num_vregs]);
        ScratchVector<uint32_t> fill(start.begin(), start.end() - 1);
        for (size_t i = 0; i < n; ++i) {
            for (VReg v : info[i]->*member) {
                if (v.is_valid() && v.id < num_vregs) blocks[fill[v.id]++] = static_cast<uint32_t>(i);
            }
        }
    };
    ScratchVector<uint32_t> use_start, use_blocks, def_start, def_blocks;
    bucket(&BlockLiveness::uses, use_start, use_blocks);
    bucket(&BlockLiveness::defs, def_start, def_blocks);

    // Stamped with the register's id + 1, so nothing is reset per register.
    ScratchVector<uint32_t> def_mark(n, 0), in_mark(n, 0), out_mark(n, 0);
    ScratchVector<uint32_t> worklist;
    // Registers in id order, so every block's lists come out sorted by id.
    for (uint32_t v = 0; v < num_vregs; ++v) {
        if (use_start[v] == use_start[v + 1]) continue;
        const uint32_t stamp = v + 1;
        const VReg reg = fn_.vreg_table[v].vreg;
        for (uint32_t k = def_start[v]; k < def_start[v + 1]; ++k) def_mark[def_blocks[k]] = stamp;
        worklist.clear();
        for (uint32_t k = use_start[v]; k < use_start[v + 1]; ++k) {
            const uint32_t b = use_blocks[k];
            if (in_mark[b] == stamp) continue;
            in_mark[b] = stamp;
            info[b]->live_in.push_back(reg);
            worklist.push_back(b);
        }
        while (!worklist.empty()) {
            const uint32_t b = worklist.back();
            worklist.pop_back();
            for (uint32_t k = pred_off[b]; k < pred_off[b + 1]; ++k) {
                const uint32_t p = pred_edges[k];
                if (out_mark[p] != stamp) {
                    out_mark[p] = stamp;
                    info[p]->live_out.push_back(reg);
                }
                if (def_mark[p] == stamp || in_mark[p] == stamp) continue;
                in_mark[p] = stamp;
                info[p]->live_in.push_back(reg);
                worklist.push_back(p);
            }
        }
    }
}

void LivenessAnalysis::build_intervals() {
    for (auto it = fn_.blocks.rbegin(); it != fn_.blocks.rend(); ++it) {
        auto* block = it->get();
        const BlockLiveness& bl = block_liveness(block);
        // A value live into the block is live before its first instruction:
        // from the position between it and the previous block's last. From
        // the first instruction itself, it could share a register with a
        // value that instruction reads for the last time (strict overlap),
        // both of them live on entry.
        const uint32_t live_from = bl.start_id > 0 ? bl.start_id - 1 : 0;

        // Add whole-block live range for each variable live out of the block
        for (VReg v : bl.live_out) {
            if (v.is_valid() && v.id < intervals_.size()) {
                intervals_[v.id].add_range(live_from, bl.end_id + 1);
            }
        }

        // Walk instructions in reverse (a guard exit block's uses are its
        // Jcc's, find_guard_exits)
        if (guard_exits_.count(block->id)) continue;
        for (auto inst_it = block->instructions.rbegin(); inst_it != block->instructions.rend(); ++inst_it) {
            const auto& inst = *inst_it;
            uint32_t inst_id = inst->id;
            const bool no_reg_needed_op =
                inst->opcode == LirOpcode::ParallelCopy || inst->opcode == LirOpcode::KeepAlive;

            // Defs shorten the live range start to inst_id
            for (size_t i = 0; i < inst->defs.size(); ++i) {
                const auto& d = inst->defs[i];
                if (d.is_vreg() && d.vreg_val.is_valid() && d.vreg_val.id < intervals_.size()) {
                    FixedConstraint fc = (i < inst->def_constraints.size()) ? inst->def_constraints[i] : FixedConstraint::none();
                    const bool req_reg = !no_reg_needed_op || fc.fixed_preg.is_valid();
                    intervals_[d.vreg_val.id].add_use_pos(inst_id, true, req_reg, fc.fixed_preg);
                    intervals_[d.vreg_val.id].shorten_start(inst_id);
                } else if (d.is_mem()) {
                    if (d.mem_val.base_vreg.is_valid() && d.mem_val.base_vreg.id < intervals_.size()) {
                        intervals_[d.mem_val.base_vreg.id].add_use_pos(inst_id, false, true);
                        intervals_[d.mem_val.base_vreg.id].add_range(live_from,inst_id);
                    }
                    if (d.mem_val.index_vreg.is_valid() && d.mem_val.index_vreg.id < intervals_.size()) {
                        intervals_[d.mem_val.index_vreg.id].add_use_pos(inst_id, false, true);
                        intervals_[d.mem_val.index_vreg.id].add_range(live_from,inst_id);
                    }
                }
            }

            // A Jcc into a guard exit block reads the exit's state here
            // (find_guard_exits). The exit copies each value from wherever
            // it lives, so none needs a register.
            if (const LirInst* exit = guard_exit_taken_by(*inst)) {
                for (const auto& u : exit->uses) {
                    if (u.is_vreg() && u.vreg_val.is_valid() && u.vreg_val.id < intervals_.size()) {
                        intervals_[u.vreg_val.id].add_use_pos(inst_id, false, false);
                        intervals_[u.vreg_val.id].add_range(live_from,inst_id);
                    }
                }
            }

            // Uses extend the live range from bl.start_id to inst_id
            if (!inst->ignores_uses()) {
                for (size_t i = 0; i < inst->uses.size(); ++i) {
                    const auto& u = inst->uses[i];
                    FixedConstraint fc = (i < inst->use_constraints.size()) ? inst->use_constraints[i] : FixedConstraint::none();

                    if (u.is_vreg() && u.vreg_val.is_valid() && u.vreg_val.id < intervals_.size()) {
                        const bool req_reg = !no_reg_needed_op || fc.fixed_preg.is_valid();
                        intervals_[u.vreg_val.id].add_use_pos(inst_id, false, req_reg, fc.fixed_preg);
                        intervals_[u.vreg_val.id].add_range(live_from,inst_id);
                    } else if (u.is_mem()) {
                        if (u.mem_val.base_vreg.is_valid() && u.mem_val.base_vreg.id < intervals_.size()) {
                            intervals_[u.mem_val.base_vreg.id].add_use_pos(inst_id, false, true);
                            intervals_[u.mem_val.base_vreg.id].add_range(live_from,inst_id);
                        }
                        if (u.mem_val.index_vreg.is_valid() && u.mem_val.index_vreg.id < intervals_.size()) {
                            intervals_[u.mem_val.index_vreg.id].add_use_pos(inst_id, false, true);
                            intervals_[u.mem_val.index_vreg.id].add_range(live_from,inst_id);
                        }
                    }
                }
            }
        }
    }

    // Sort use positions for all intervals and check if interval spans a call.
    // call_inst_ids_ is in id order, so a segment spans a call exactly when the
    // first call id at or after its start is still inside it.
    for (auto& interval : intervals_) {
        std::sort(interval.use_positions.begin(), interval.use_positions.end(),
            [](const UsePosition& a, const UsePosition& b) {
                return a.inst_id < b.inst_id;
            });

        for (const auto& seg : interval.segments) {
            auto it = std::lower_bound(call_inst_ids_.begin(), call_inst_ids_.end(), seg.start);
            if (it != call_inst_ids_.end() && *it <= seg.end) {
                interval.spans_call = true;
                break;
            }
        }
    }
}

LiveInterval* LivenessAnalysis::get_interval(VReg v) {
    if (v.id < intervals_.size()) {
        return &intervals_[v.id];
    }
    return nullptr;
}

const LiveInterval* LivenessAnalysis::get_interval(VReg v) const {
    if (v.id < intervals_.size()) {
        return &intervals_[v.id];
    }
    return nullptr;
}

BlockLiveness& LivenessAnalysis::ensure_block_liveness(const LirBlock* b) {
    if (b && b->id < block_liveness_owner_.size() && block_liveness_owner_[b->id] == b) {
        return block_liveness_dense_[b->id];
    }
    return block_liveness_fallback_[b];
}

const BlockLiveness& LivenessAnalysis::block_liveness(const LirBlock* b) const {
    if (b && b->id < block_liveness_owner_.size() && block_liveness_owner_[b->id] == b) {
        return block_liveness_dense_[b->id];
    }
    auto it = block_liveness_fallback_.find(b);
    if (it != block_liveness_fallback_.end()) {
        return it->second;
    }
    static const BlockLiveness* const empty = new BlockLiveness();
    return *empty;
}

uint32_t LivenessAnalysis::get_loop_depth_at_slow(uint32_t inst_id) const {
    // block_ranges_ holds the non-empty blocks by start id; the one that
    // starts last at or before inst_id is the only one that can hold it.
    auto it = std::upper_bound(block_ranges_.begin(), block_ranges_.end(), inst_id,
        [](uint32_t id, const BlockRange& r) { return id < r.start_id; });
    if (it == block_ranges_.begin()) return 0;
    --it;
    return inst_id <= it->end_id ? it->loop_depth : 0;
}

void LivenessAnalysis::compute_loop_depths() {
    block_ranges_.clear();
    loop_depth_by_inst_.clear();
    has_loops_ = false;
    fn_.loop_depths_computed = true;
    size_t n = fn_.blocks.size();
    if (n == 0) return;

    if (n == 1 && fn_.blocks[0]->successors.empty()) {
        fn_.blocks[0]->loop_depth = 0;
        BlockLiveness& bl = ensure_block_liveness(fn_.blocks[0].get());
        bl.loop_depth = 0;
        if (!fn_.blocks[0]->instructions.empty()) {
            block_ranges_.push_back(BlockRange{bl.start_id, bl.end_id, 0});
        }
        return;
    }

    ScratchVector<uint32_t> dense_idx;
    ScratchMap<const LirBlock*, uint32_t> fallback_idx;
    if (!block_liveness_owner_.empty()) {
        dense_idx.assign(block_liveness_owner_.size(), UINT32_MAX);
        for (size_t i = 0; i < n; ++i) {
            const LirBlock* b = fn_.blocks[i].get();
            if (b->id < block_liveness_owner_.size() && block_liveness_owner_[b->id] == b) {
                dense_idx[b->id] = static_cast<uint32_t>(i);
            } else {
                fallback_idx.emplace(b, static_cast<uint32_t>(i));
            }
            fn_.blocks[i]->loop_depth = 0;
        }
    } else {
        fallback_idx.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            fallback_idx.emplace(fn_.blocks[i].get(), static_cast<uint32_t>(i));
            fn_.blocks[i]->loop_depth = 0;
        }
    }
    auto block_idx_of = [&](const LirBlock* b) -> uint32_t {
        if (!b) return UINT32_MAX;
        if (b->id < dense_idx.size() && block_liveness_owner_[b->id] == b) return dense_idx[b->id];
        if (!fallback_idx.empty()) {
            if (auto it = fallback_idx.find(b); it != fallback_idx.end()) return it->second;
        }
        return UINT32_MAX;
    };

    ScratchVector<uint32_t> pred_off(n + 1, 0), succ_off(n + 1, 0);
    for (size_t i = 0; i < n; ++i) {
        for (const auto* p : fn_.blocks[i]->predecessors) {
            if (block_idx_of(p) != UINT32_MAX) ++pred_off[i + 1];
        }
        for (const auto* s : fn_.blocks[i]->successors) {
            if (block_idx_of(s) != UINT32_MAX) ++succ_off[i + 1];
        }
    }
    for (size_t i = 0; i < n; ++i) {
        pred_off[i + 1] += pred_off[i];
        succ_off[i + 1] += succ_off[i];
    }
    ScratchVector<uint32_t> pred_edges(pred_off[n]), succ_edges(succ_off[n]);
    {
        ScratchVector<uint32_t> pfill(pred_off.begin(), pred_off.end() - 1);
        ScratchVector<uint32_t> sfill(succ_off.begin(), succ_off.end() - 1);
        for (size_t i = 0; i < n; ++i) {
            for (const auto* p : fn_.blocks[i]->predecessors) {
                const uint32_t pi = block_idx_of(p);
                if (pi != UINT32_MAX) pred_edges[pfill[i]++] = pi;
            }
            for (const auto* s : fn_.blocks[i]->successors) {
                const uint32_t si = block_idx_of(s);
                if (si != UINT32_MAX) succ_edges[sfill[i]++] = si;
            }
        }
    }

    // Dominators. The roots are the entry and every block without
    // predecessors (resume entries), each dominated by itself alone: a
    // virtual root `n` above them all. Immediate dominators by the
    // Cooper-Harvey-Kennedy iteration in reverse post-order, and a dominance
    // question answered by the dominator tree's DFS intervals — a bit set of
    // dominators per block is blocks² of memory and of work, which a
    // sixty-thousand-block function cannot afford. A block no root reaches
    // keeps what the maximal solution of the set equations gives it: every
    // block dominates it.
    const uint32_t root = static_cast<uint32_t>(n);
    const uint32_t kNone = UINT32_MAX;
    ScratchVector<uint32_t> rpo_num(n + 1, kNone);
    ScratchVector<uint32_t> rpo;  // blocks, reverse post-order, root excluded
    {
        ScratchVector<uint32_t> post;
        post.reserve(n);
        ScratchVector<uint8_t> seen(n, 0);
        ScratchVector<std::pair<uint32_t, uint32_t>> stack;
        auto dfs_from = [&](uint32_t start) {
            if (seen[start]) return;
            seen[start] = 1;
            stack.push_back({start, succ_off[start]});
            while (!stack.empty()) {
                auto& [b, k] = stack.back();
                if (k < succ_off[b + 1]) {
                    const uint32_t s = succ_edges[k++];
                    if (!seen[s]) {
                        seen[s] = 1;
                        stack.push_back({s, succ_off[s]});
                    }
                } else {
                    post.push_back(b);
                    stack.pop_back();
                }
            }
        };
        // The root's successors, last first, so the entry is first in RPO.
        for (size_t i = n; i-- > 1;) {
            if (fn_.blocks[i]->predecessors.empty()) dfs_from(static_cast<uint32_t>(i));
        }
        dfs_from(0);
        rpo.assign(post.rbegin(), post.rend());
        rpo_num[root] = 0;
        for (size_t k = 0; k < rpo.size(); ++k) rpo_num[rpo[k]] = static_cast<uint32_t>(k + 1);
    }
    auto is_root_child = [&](uint32_t b) { return b == 0 || fn_.blocks[b]->predecessors.empty(); };
    ScratchVector<uint32_t> idom(n + 1, kNone);
    idom[root] = root;
    auto intersect = [&](uint32_t a, uint32_t b) {
        while (a != b) {
            while (rpo_num[a] > rpo_num[b]) a = idom[a];
            while (rpo_num[b] > rpo_num[a]) b = idom[b];
        }
        return a;
    };
    for (bool changed = true; changed;) {
        changed = false;
        for (uint32_t b : rpo) {
            uint32_t d = is_root_child(b) ? root : kNone;
            if (b != 0) {
                for (uint32_t k = pred_off[b]; k < pred_off[b + 1]; ++k) {
                    const uint32_t p = pred_edges[k];
                    if (idom[p] == kNone) continue;  // unprocessed or unreachable
                    d = d == kNone ? p : intersect(p, d);
                }
            }
            if (d != kNone && idom[b] != d) {
                idom[b] = d;
                changed = true;
            }
        }
    }
    ScratchVector<uint32_t> pre(n + 1, 0), post_end(n + 1, 0);
    {
        ScratchVector<uint32_t> child_off(n + 2, 0);
        for (uint32_t b : rpo) {
            if (idom[b] != kNone) ++child_off[idom[b] + 1];
        }
        for (size_t i = 0; i <= n; ++i) child_off[i + 1] += child_off[i];
        ScratchVector<uint32_t> child_edges(child_off[n + 1]);
        ScratchVector<uint32_t> cfill(child_off.begin(), child_off.end() - 1);
        for (uint32_t b : rpo) {
            if (idom[b] != kNone) child_edges[cfill[idom[b]]++] = b;
        }
        uint32_t clock = 0;
        ScratchVector<std::pair<uint32_t, uint32_t>> stack;
        stack.push_back({root, child_off[root]});
        pre[root] = clock++;
        while (!stack.empty()) {
            auto& [b, k] = stack.back();
            if (k < child_off[b + 1]) {
                const uint32_t c = child_edges[k++];
                pre[c] = clock++;
                stack.push_back({c, child_off[c]});
            } else {
                post_end[b] = clock;
                stack.pop_back();
            }
        }
    }
    auto reached = [&](uint32_t b) { return idom[b] != kNone; };
    auto dominates = [&](uint32_t a, uint32_t b) {
        if (!reached(b)) return true;
        if (!reached(a)) return false;
        return pre[a] <= pre[b] && pre[b] < post_end[a];
    };

    // Identify backedges and natural loops. A loop's blocks are found by
    // walking predecessors back from the latch to the header, marked with
    // the loop's own stamp so nothing is cleared between loops.
    ScratchVector<uint32_t> in_loop(n, 0);
    uint32_t loop_stamp = 0;
    ScratchVector<uint32_t> worklist;
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t sk = succ_off[i]; sk < succ_off[i + 1]; ++sk) {
            const uint32_t s_idx = succ_edges[sk];
            if (!dominates(s_idx, i)) continue;
            // Backedge i -> s_idx
            has_loops_ = true;
            ++loop_stamp;
            in_loop[s_idx] = loop_stamp;
            in_loop[i] = loop_stamp;
            fn_.blocks[s_idx]->loop_depth++;
            if (i != s_idx) fn_.blocks[i]->loop_depth++;
            worklist.clear();
            if (i != s_idx) worklist.push_back(i);
            while (!worklist.empty()) {
                const uint32_t curr = worklist.back();
                worklist.pop_back();
                for (uint32_t pk = pred_off[curr]; pk < pred_off[curr + 1]; ++pk) {
                    const uint32_t p_idx = pred_edges[pk];
                    if (in_loop[p_idx] == loop_stamp) continue;
                    in_loop[p_idx] = loop_stamp;
                    fn_.blocks[p_idx]->loop_depth++;
                    worklist.push_back(p_idx);
                }
            }
        }
    }

    for (const auto& blk : fn_.blocks) {
        BlockLiveness& bl = ensure_block_liveness(blk.get());
        bl.loop_depth = blk->loop_depth;
        // Ids are assigned in block order, so this is already sorted by start;
        // an empty block owns no id and is left out.
        if (!blk->instructions.empty()) {
            block_ranges_.push_back(BlockRange{bl.start_id, bl.end_id, bl.loop_depth});
        }
    }
    if (has_loops_ && !block_ranges_.empty() && block_ranges_.back().end_id <= (1u << 22)) {
        loop_depth_by_inst_.assign(static_cast<size_t>(block_ranges_.back().end_id) + 1, 0);
        for (const BlockRange& r : block_ranges_) {
            const uint16_t d = static_cast<uint16_t>(std::min<uint32_t>(r.loop_depth, UINT16_MAX));
            if (d == 0) continue;
            std::fill(loop_depth_by_inst_.begin() + r.start_id,
                      loop_depth_by_inst_.begin() + r.end_id + 1, d);
        }
    }
}

void LivenessAnalysis::compute_spill_weights() {
    auto pow8f = [](uint32_t depth) -> float {
        if (depth <= 42u) {
            const uint32_t bits = (127u + 3u * depth) << 23;
            float w;
            std::memcpy(&w, &bits, sizeof(w));
            return w;
        }
        return std::pow(8.0f, static_cast<float>(depth));
    };
    if (!has_loops_) {
        for (auto& interval : intervals_) {
            if (interval.start_id > interval.end_id) continue;
            const float len = static_cast<float>(interval.end_id - interval.start_id + 1);
            const size_t nuses = interval.use_positions.size();
            float weighted_uses;
            if (nuses <= (1u << 24)) {
                weighted_uses = static_cast<float>(nuses);
            } else {
                weighted_uses = 0.0f;
                for (size_t i = 0; i < nuses; ++i) weighted_uses += 1.0f;
            }
            interval.max_loop_depth = 0;
            interval.spill_weight = weighted_uses / len;
        }
        return;
    }
    for (auto& interval : intervals_) {
        if (interval.start_id > interval.end_id) continue;
        float len = static_cast<float>(interval.end_id - interval.start_id + 1);
        float weighted_uses = 0.0f;
        uint32_t max_depth = 0;

        for (const auto& pos : interval.use_positions) {
            uint32_t depth = get_loop_depth_at(pos.inst_id);
            max_depth = std::max(max_depth, depth);
            weighted_uses += pow8f(depth);
        }

        interval.max_loop_depth = max_depth;
        interval.spill_weight = weighted_uses / len;
    }
}

} // namespace brass::codegen
