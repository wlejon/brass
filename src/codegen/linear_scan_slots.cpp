#include <brass/codegen/linear_scan.hpp>
#include <algorithm>
#include <bit>
#include <numeric>
#include <unordered_map>

// The allocator's stack slots: allocation, sharing (slot_of), hot-first
// slot ordering (reorder_spill_slots), and the zeroing of dead slots and
// callee-saved registers before calls (clear_dead_callee_gprs_at_calls).

namespace brass::codegen {

// A value wider than 8 bytes takes 2 (16 bytes) or 4 (32 bytes) adjacent
// 8-byte slots, and the slot index it is known by is the one whose address
// is lowest, where the whole value is stored. x64 slots grow downward from
// RBP (slot i at rbp - (i + 1) * 8), so that is the highest of the run;
// AArch64 slots grow upward from FP (AArch64FrameLayout::spill_slot_address),
// so it is the lowest. Getting this backwards stores a vector over the next
// value's slot.
int32_t LinearScanAllocator::allocate_spill_slot(bool is_gcref, uint8_t size) {
    const bool slots_grow_up = cc_.target().is_aarch64();
    if (size == 32) {
        while ((next_spill_slot_ % 4) != 0) {
            next_spill_slot_++;
            fn_.frame.spill_slot_is_gcref.push_back(false);
        }
        for (int i = 0; i < 4; ++i) {
            fn_.frame.spill_slot_is_gcref.push_back(false);
        }
        next_spill_slot_ += 4;
        fn_.frame.num_spill_slots = next_spill_slot_;
        int32_t slot = static_cast<int32_t>(slots_grow_up ? next_spill_slot_ - 4 : next_spill_slot_ - 1);
        allocated_slots_.push_back(AllocatedSlot{slot, 4, false});
        return slot;
    }
    if (size == 16) {
        while ((next_spill_slot_ % 2) != 0) {
            next_spill_slot_++;
            fn_.frame.spill_slot_is_gcref.push_back(false);
        }
        fn_.frame.spill_slot_is_gcref.push_back(false);
        fn_.frame.spill_slot_is_gcref.push_back(false);
        next_spill_slot_ += 2;
        fn_.frame.num_spill_slots = next_spill_slot_;
        int32_t slot = static_cast<int32_t>(slots_grow_up ? next_spill_slot_ - 2 : next_spill_slot_ - 1);
        allocated_slots_.push_back(AllocatedSlot{slot, 2, false});
        return slot;
    }
    int32_t slot = static_cast<int32_t>(next_spill_slot_++);
    fn_.frame.spill_slot_is_gcref.push_back(is_gcref);
    fn_.frame.num_spill_slots = next_spill_slot_;
    allocated_slots_.push_back(AllocatedSlot{slot, 1, is_gcref});
    return slot;
}

// Assign spill slots for every spilled value (and call-spanning GC refs) after
// register scan completes:
// 1) Coalesce copy-connected spilled partners in descending loop-weight order
//    before unrelated slot packing can hijack their slots.
// 2) Pack non-interfering coalesced groups onto shared slots.
void LinearScanAllocator::assign_spill_slots() {
    const size_t num_vregs = fn_.vreg_table.size();
    if (num_vregs == 0) return;

    ScratchVector<uint8_t> needs_slot(num_vregs, 0);
    bool any_needs_slot = false;
    for (const AllocPiece& p : pieces_) {
        if (p.spilled && p.vreg().is_valid() && p.vreg().id < num_vregs) {
            needs_slot[p.vreg().id] = 1;
            any_needs_slot = true;
        }
    }
    for (const LiveInterval& iv : liveness_.intervals()) {
        if (iv.vreg.is_valid() && iv.vreg.id < num_vregs && !vreg_pieces_[iv.vreg.id].empty() &&
            iv.vreg.is_gcref && iv.spans_call) {
            needs_slot[iv.vreg.id] = 1;
            any_needs_slot = true;
        }
    }
    if (!any_needs_slot) return;

    auto is_shareable = [&](uint32_t id) -> bool {
        if (id >= num_vregs || !needs_slot[id]) return false;
        const VReg v = fn_.vreg_table[id].vreg;
        const LiveInterval* iv = liveness_.get_interval(v);
        const bool ok_size = (v.size <= 8) || ((v.size == 16 || v.size == 32) && !v.is_gcref);
        return ok_size && iv && !iv->segments.empty() && !(id < is_constant_vreg_.size() && is_constant_vreg_[id]);
    };

    // Two-pointer sorted-segment interference check. An isolated touch at an odd
    // position `lo == hi` is only a layout-adjacent block boundary (bl.end_id + 1
    // vs bl.start_id - 1), never a shared execution point; a length <= 1 touch
    // at a direct copy position `c` allows copy-partner slot coalescing.
    auto meets = [this](const LiveInterval& a, const LiveInterval& b) -> bool {
        if (a.end_id < b.start_id || b.end_id < a.start_id) return false;
        const std::vector<uint32_t>* copies = nullptr;
        if (auto it = copy_positions_.find(copy_key(a.vreg.id, b.vreg.id)); it != copy_positions_.end()) {
            copies = &it->second;
        }
        size_t ia = 0;
        size_t ib = 0;
        while (ia < a.segments.size() && ib < b.segments.size()) {
            const auto& x = a.segments[ia];
            const auto& y = b.segments[ib];
            const uint32_t lo = std::max(x.start, y.start);
            const uint32_t hi = std::min(x.end, y.end);
            if (lo <= hi) {
                const bool odd_touch = (lo == hi && (lo & 1u) != 0);
                if (!odd_touch) {
                    bool at_copy = false;
                    if (copies && hi - lo <= 1) {
                        for (uint32_t c : *copies) {
                            if (lo >= c && hi <= c + 1) {
                                at_copy = true;
                                break;
                            }
                        }
                    }
                    if (!at_copy) return true;
                }
            }
            if (x.end <= y.end) ++ia;
            if (y.end <= x.end) ++ib;
        }
        return false;
    };

    struct CopyEdge {
        uint32_t u = 0;
        uint32_t v = 0;
        double weight = 0.0;
    };
    std::vector<CopyEdge> edges;
    for (const auto& [key, positions] : copy_positions_) {
        const uint32_t u = static_cast<uint32_t>(key >> 32);
        const uint32_t v = static_cast<uint32_t>(key & 0xFFFFFFFFu);
        if (!is_shareable(u) || !is_shareable(v) || u == v) continue;
        const VReg vu = fn_.vreg_table[u].vreg;
        const VReg vv = fn_.vreg_table[v].vreg;
        if (vu.is_gcref != vv.is_gcref || vu.is_gpr() != vv.is_gpr() || vu.size != vv.size) continue;
        double w = 0.0;
        for (uint32_t c : positions) w += weight_at(c);
        edges.push_back(CopyEdge{u, v, w});
    }
    std::sort(edges.begin(), edges.end(), [](const CopyEdge& a, const CopyEdge& b) {
        if (a.weight != b.weight) return a.weight > b.weight;
        if (a.u != b.u) return a.u < b.u;
        return a.v < b.v;
    });

    std::vector<uint32_t> parent(num_vregs);
    std::vector<std::vector<uint32_t>> members(num_vregs);
    for (uint32_t id = 0; id < num_vregs; ++id) {
        parent[id] = id;
        if (is_shareable(id)) members[id].push_back(id);
    }
    auto find_root = [&](uint32_t x) -> uint32_t {
        uint32_t r = x;
        while (parent[r] != r) r = parent[r];
        while (parent[x] != r) {
            uint32_t next = parent[x];
            parent[x] = r;
            x = next;
        }
        return r;
    };

    // Pass 1: coalesce copy-connected spilled values in descending weight order.
    constexpr size_t kMaxCopyOwners = 16;
    for (const CopyEdge& e : edges) {
        const uint32_t ru = find_root(e.u);
        const uint32_t rv = find_root(e.v);
        if (ru == rv) continue;
        if (members[ru].size() + members[rv].size() > kMaxCopyOwners) continue;
        bool clash = false;
        for (uint32_t x : members[ru]) {
            const LiveInterval* ivx = liveness_.get_interval(fn_.vreg_table[x].vreg);
            for (uint32_t y : members[rv]) {
                const LiveInterval* ivy = liveness_.get_interval(fn_.vreg_table[y].vreg);
                if (!ivx || !ivy || meets(*ivx, *ivy)) {
                    clash = true;
                    break;
                }
            }
            if (clash) break;
        }
        if (clash) continue;
        parent[rv] = ru;
        members[ru].insert(members[ru].end(), members[rv].begin(), members[rv].end());
        members[rv].clear();
    }

    // Pass 2: allocate unshareable slots, then pack coalesced groups sorted by start.
    std::vector<std::pair<uint32_t, uint32_t>> groups;
    for (uint32_t id = 0; id < num_vregs; ++id) {
        if (!needs_slot[id]) continue;
        if (!is_shareable(id)) {
            const VReg v = fn_.vreg_table[id].vreg;
            vreg_slot_[id] = allocate_spill_slot(v.is_gcref, v.size);
            continue;
        }
        if (parent[id] == id) {
            uint32_t min_start = UINT32_MAX;
            for (uint32_t x : members[id]) {
                min_start = std::min(min_start, liveness_.get_interval(fn_.vreg_table[x].vreg)->start_id);
            }
            groups.emplace_back(min_start, id);
        }
    }
    std::sort(groups.begin(), groups.end());

    constexpr size_t kMaxSlotsChecked = 64;
    constexpr size_t kMaxOwners = 16;
    for (const auto& [_, root] : groups) {
        const auto& grp = members[root];
        const VReg v0 = fn_.vreg_table[grp[0]].vreg;
        int32_t assigned = -1;
        size_t checked = 0;
        for (auto it = shared_slots_.rbegin(); it != shared_slots_.rend() && checked < kMaxSlotsChecked; ++it) {
            SlotOwners& so = *it;
            if (so.is_gcref != v0.is_gcref || so.size != v0.size || so.is_gpr != v0.is_gpr() ||
                so.vregs.size() + grp.size() > kMaxOwners) {
                continue;
            }
            ++checked;
            bool clash = false;
            for (uint32_t x : grp) {
                const LiveInterval* ivx = liveness_.get_interval(fn_.vreg_table[x].vreg);
                for (uint32_t o : so.vregs) {
                    const LiveInterval* ivo = liveness_.get_interval(fn_.vreg_table[o].vreg);
                    if (!ivx || !ivo || meets(*ivx, *ivo)) {
                        clash = true;
                        break;
                    }
                }
                if (clash) break;
            }
            if (clash) continue;
            so.vregs.insert(so.vregs.end(), grp.begin(), grp.end());
            assigned = so.slot;
            break;
        }
        if (assigned < 0) {
            assigned = allocate_spill_slot(v0.is_gcref, v0.size);
            shared_slots_.push_back(SlotOwners{assigned, v0.is_gcref, v0.is_gpr(), v0.size, grp});
        }
        for (uint32_t x : grp) vreg_slot_[x] = assigned;
    }
}

// Spill slots are allocated in interval-encounter order, which often puts
// function-wide or cold values in the lowest indices while hot loop spills
// land past x64's signed 8-bit displacement window ([-128, +127] from RBP,
// four code bytes per access instead of one) or past bit 63 of
// clear_dead_callee_gprs_at_calls's GPR slot mask. Score each allocated
// logical slot by the loop-weighted stack accesses of its spilled pieces and
// split moves, deprioritizing x64 single-constant slots that pool into RIP
// operands without touching the stack, and repack highest-frequency first.
void LinearScanAllocator::reorder_spill_slots() {
    const size_t m = allocated_slots_.size();
    if (m <= 1) return;

    std::vector<int32_t> old_to_group(next_spill_slot_, -1);
    for (size_t g = 0; g < m; ++g) {
        const int32_t s = allocated_slots_[g].slot;
        if (s >= 0 && static_cast<size_t>(s) < old_to_group.size()) {
            old_to_group[static_cast<size_t>(s)] = static_cast<int32_t>(g);
        }
    }

    auto block_weight = [](bool cold, uint32_t depth) -> double {
        const double base = cold ? (1.0 / 1024.0) : 1.0;
        return base * static_cast<double>(uint64_t{1} << (3 * std::min<uint32_t>(depth, 10)));
    };
    auto inst_weight = [&](uint32_t pos) -> double {
        auto it = std::upper_bound(spans_.begin(), spans_.end(), pos,
                                   [](uint32_t v, const BlockSpan& s) { return v < s.start; });
        if (it == spans_.begin()) return 1.0;
        const BlockSpan& sp = *std::prev(it);
        return block_weight(sp.block->cold || is_guard_exit(sp.block), sp.depth);
    };

    std::unordered_map<uint32_t, const LirBlock*> block_by_id;
    block_by_id.reserve(fn_.blocks.size());
    for (const auto& b : fn_.blocks) block_by_id.emplace(b->id, b.get());

    std::vector<double> score(m, 0.0);
    auto add_slot = [&](int32_t s, double w) {
        if (s < 0 || static_cast<size_t>(s) >= old_to_group.size()) return;
        const int32_t g = old_to_group[static_cast<size_t>(s)];
        if (g >= 0) score[static_cast<size_t>(g)] += w;
    };
    auto add_vreg = [&](VReg v, uint32_t at, double w) {
        if (!v.is_valid()) return;
        if (v.id >= vreg_slot_.size() || vreg_slot_[v.id] < 0) return;
    const LirOperand loc = location_at(v, at, 8);
        if (loc.is_spill_slot()) add_slot(loc.spill_slot, w);
    };

    auto poolable_opcode = [](const LirInst& in) -> bool {
        switch (in.opcode) {
            case LirOpcode::Mov:
            case LirOpcode::Add:
            case LirOpcode::Sub:
            case LirOpcode::And:
            case LirOpcode::Or:
            case LirOpcode::Xor:
            case LirOpcode::Cmp:
            case LirOpcode::Test:
            case LirOpcode::Cmovcc:
            case LirOpcode::Movsd:
            case LirOpcode::Movq_gx:
                break;
            default:
                return false;
        }
        for (const auto& u : in.uses) {
            if (u.is_imm_int() || u.is_imm_float()) return false;
        }
        return true;
    };

    std::vector<uint8_t> constant_refused(fn_.vreg_table.size(), 0);
    for (const auto& block : fn_.blocks) {
        const bool cold = block->cold || is_guard_exit(block.get());
        const double w = block_weight(cold, block->loop_depth);
        uint32_t exit_at = UINT32_MAX;
        if (is_guard_exit(block.get())) {
            if (auto g = guard_exit_at_.find(block->id); g != guard_exit_at_.end()) exit_at = g->second;
        }
        for (const auto& inst : block->instructions) {
            if (inst->opcode == LirOpcode::Safepoint || inst->opcode == LirOpcode::KeepAlive) continue;
            const uint32_t at = (exit_at != UINT32_MAX && inst->opcode == LirOpcode::GuardExit) ? exit_at : inst->id;
            for (const auto& d : inst->defs) {
                if (d.is_vreg()) add_vreg(d.vreg_val, at, w);
                else if (d.is_spill_slot()) add_slot(d.spill_slot, w);
                else if (d.is_mem()) {
                    add_vreg(d.mem_val.base_vreg, at, w);
                    add_vreg(d.mem_val.index_vreg, at, w);
                }
            }
            if (!inst->ignores_uses()) {
                for (const auto& u : inst->uses) {
                    if (u.is_vreg()) {
                        add_vreg(u.vreg_val, at, w);
                        if (inst->opcode == LirOpcode::GuardExit && u.vreg_val.id < constant_refused.size()) {
                            constant_refused[u.vreg_val.id] = 1;
                        }
                    } else if (u.is_spill_slot()) {
                        add_slot(u.spill_slot, w);
                    } else if (u.is_mem()) {
                        add_vreg(u.mem_val.base_vreg, at, w);
                        add_vreg(u.mem_val.index_vreg, at, w);
                    }
                }
            }
            if (!constant_vreg_ids_.empty() && !inst->uses.empty() && slot_fold_width(inst->opcode) != 0) {
                const LirOperand& last = inst->uses.back();
                if (last.is_vreg() && last.vreg_val.id < constant_refused.size() &&
                    last.vreg_val.id < is_constant_vreg_.size() && is_constant_vreg_[last.vreg_val.id] &&
                    !poolable_opcode(*inst)) {
                    constant_refused[last.vreg_val.id] = 1;
                }
            }
        }
    }

    auto score_moves = [&](const auto& moves, double w) {
        for (const PendingMove& pm : moves) {
            if (pm.dst.is_spill_slot()) add_slot(pm.dst.spill_slot, w);
            if (pm.src.is_spill_slot()) add_slot(pm.src.spill_slot, w);
        }
    };
    for (const auto& [inst_id, moves] : moves_before_) score_moves(moves, inst_weight(inst_id));
    for (const auto& [inst_id, moves] : moves_after_) score_moves(moves, inst_weight(inst_id));
    for (const auto& [block_id, moves] : moves_at_start_) {
        auto it = block_by_id.find(block_id);
        const double w = it != block_by_id.end()
                             ? block_weight(it->second->cold || is_guard_exit(it->second), it->second->loop_depth)
                             : 1.0;
        score_moves(moves, w);
    }
    for (const auto& [block_id, moves] : moves_at_end_) {
        auto it = block_by_id.find(block_id);
        const double w = it != block_by_id.end()
                             ? block_weight(it->second->cold || is_guard_exit(it->second), it->second->loop_depth)
                             : 1.0;
        score_moves(moves, w);
    }
    for (const EdgeSplit& e : edge_splits_) {
        const double w = block_weight(e.pred->cold || e.succ->cold,
                                      std::min(e.pred->loop_depth, e.succ->loop_depth));
        score_moves(e.moves, w);
    }

    if (!constant_vreg_ids_.empty()) {
        std::vector<uint32_t> owners(m, 0);
        for (int32_t s : vreg_slot_) {
            if (s >= 0 && static_cast<size_t>(s) < old_to_group.size()) {
                const int32_t g = old_to_group[static_cast<size_t>(s)];
                if (g >= 0) owners[static_cast<size_t>(g)]++;
            }
        }
        for (uint32_t id : constant_vreg_ids_) {
            if (id >= vreg_slot_.size() || vreg_slot_[id] < 0 || constant_refused[id]) continue;
            const int32_t s = vreg_slot_[id];
            if (static_cast<size_t>(s) >= old_to_group.size()) continue;
            const int32_t g = old_to_group[static_cast<size_t>(s)];
            if (g >= 0 && owners[static_cast<size_t>(g)] == 1 && !allocated_slots_[static_cast<size_t>(g)].is_gcref) {
                score[static_cast<size_t>(g)] = -1.0;
            }
        }
    }

    std::vector<size_t> order(m);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (score[a] != score[b]) return score[a] > score[b];
        return allocated_slots_[a].slot < allocated_slots_[b].slot;
    });

    const bool slots_grow_up = cc_.target().is_aarch64();
    std::vector<uint8_t> placed(m, 0);
    std::vector<int32_t> remap(next_spill_slot_, -1);
    std::vector<bool> new_is_gcref;
    new_is_gcref.reserve(next_spill_slot_);
    std::vector<AllocatedSlot> new_allocated;
    new_allocated.reserve(m);

    size_t placed_count = 0;
    size_t head = 0;
    while (placed_count < m) {
        while (head < m && placed[order[head]]) ++head;
        const size_t primary = order[head];
        const uint8_t need_align = allocated_slots_[primary].words;
        size_t pick = primary;
        if ((new_is_gcref.size() % need_align) != 0) {
            // Fill an alignment gap before a 16B/32B vector slot with the
            // hottest remaining narrower slot instead of dead padding.
            const size_t gap = need_align - (new_is_gcref.size() % need_align);
            for (size_t k = head + 1; k < m; ++k) {
                const size_t cand = order[k];
                if (placed[cand]) continue;
                const uint8_t w = allocated_slots_[cand].words;
                if (w <= gap && (new_is_gcref.size() % w) == 0) {
                    pick = cand;
                    break;
                }
            }
        }
        const AllocatedSlot info = allocated_slots_[pick];
        while ((new_is_gcref.size() % info.words) != 0) {
            new_is_gcref.push_back(false);
        }
        const size_t base = new_is_gcref.size();
        for (uint8_t k = 0; k < info.words; ++k) {
            new_is_gcref.push_back(info.words == 1 ? info.is_gcref : false);
        }
        const int32_t new_slot = static_cast<int32_t>(slots_grow_up ? base : (base + info.words - 1));
        remap[static_cast<size_t>(info.slot)] = new_slot;
        new_allocated.push_back(AllocatedSlot{new_slot, info.words, info.is_gcref});
        placed[pick] = 1;
        ++placed_count;
    }

    fn_.frame.spill_slot_is_gcref = std::move(new_is_gcref);
    next_spill_slot_ = fn_.frame.spill_slot_is_gcref.size();
    fn_.frame.num_spill_slots = next_spill_slot_;
    allocated_slots_ = std::move(new_allocated);

    auto map_slot = [&](int32_t& s) {
        if (s >= 0 && static_cast<size_t>(s) < remap.size() && remap[static_cast<size_t>(s)] >= 0) {
            s = remap[static_cast<size_t>(s)];
        }
    };
    auto map_moves = [&](std::vector<PendingMove>& moves) {
        for (PendingMove& pm : moves) {
            if (pm.dst.is_spill_slot()) map_slot(pm.dst.spill_slot);
            if (pm.src.is_spill_slot()) map_slot(pm.src.spill_slot);
        }
    };
    for (int32_t& s : vreg_slot_) map_slot(s);
    for (SlotOwners& so : shared_slots_) map_slot(so.slot);
    for (auto& [_, moves] : moves_before_) map_moves(moves);
    for (auto& [_, moves] : moves_after_) map_moves(moves);
    for (auto& [_, moves] : moves_at_start_) map_moves(moves);
    for (auto& [_, moves] : moves_at_end_) map_moves(moves);
    for (EdgeSplit& e : edge_splits_) map_moves(e.moves);
}

void LinearScanAllocator::clear_dead_callee_gprs_at_calls(uint32_t final_callee_gprs) {
    const uint32_t alloc_callee_gprs = final_callee_gprs & ~fn_.reserved_gprs & ~fn_.forced_saved_gprs;
    uint64_t gpr_spill_mask = 0;
    for (size_t id = 0; id < vreg_slot_.size(); ++id) {
        int32_t s = vreg_slot_[id];
        if (s >= 0 && s < 64 && fn_.vreg_table[id].vreg.is_gpr() && fn_.vreg_table[id].vreg.size == 8) {
            gpr_spill_mask |= (uint64_t{1} << s);
        }
    }
    if ((alloc_callee_gprs == 0 && gpr_spill_mask == 0) || !fn_.frame.has_calls) return;

    const size_t num_vregs = fn_.vreg_table.size();
    const size_t num_blocks = fn_.blocks.size();
    // The live vregs as a sparse set: reset per block and walked per call in
    // time proportional to what is live. A flag per vreg, cleared per block
    // and scanned whole at every call, was blocks x vregs plus calls x vregs,
    // a fifth of allocating registers for a big function.
    std::vector<uint32_t> live_list;
    std::vector<uint32_t> live_pos(num_vregs, UINT32_MAX);
    auto live_add = [&](uint32_t id) {
        if (live_pos[id] != UINT32_MAX) return;
        live_pos[id] = static_cast<uint32_t>(live_list.size());
        live_list.push_back(id);
    };
    auto live_remove = [&](uint32_t id) {
        const uint32_t p = live_pos[id];
        if (p == UINT32_MAX) return;
        const uint32_t last = live_list.back();
        live_list[p] = last;
        live_pos[last] = p;
        live_list.pop_back();
        live_pos[id] = UINT32_MAX;
    };
    // location_at for the live values at calls, which the backward walk
    // asks at falling positions: each value's last piece is tried first.
    // It answers as location_at does, the later of two pieces sharing a
    // split point included.
    std::vector<uint32_t> last_piece(num_vregs, 0);
    auto location_near = [&](VReg v, uint32_t id) -> LirOperand {
        const auto& list = vreg_pieces_[v.id];
        const uint32_t k = last_piece[v.id];
        if (k < list.size()) {
            const AllocPiece& p = pieces_[list[k]];
            if (p.from <= id && id <= p.to && (k + 1 == list.size() || pieces_[list[k + 1]].from > id)) {
                if (p.spilled) return LirOperand::slot(vreg_slot_[v.id], 8);
                return p.reg.is_valid() ? LirOperand::preg(p.reg, 8) : LirOperand{};
            }
        }
        if (list.size() > 1) {
            auto it = std::upper_bound(list.begin(), list.end(), id,
                [this](uint32_t pos, uint32_t i) { return pos < pieces_[i].from; });
            if (it != list.begin()) last_piece[v.id] = static_cast<uint32_t>(it - list.begin()) - 1;
        }
        return location_at(v, id, 8);
    };
    // What is live at each call, by block and instruction index.
    std::vector<std::vector<uint32_t>> live_callee_by_block(num_blocks);
    std::vector<std::vector<uint64_t>> live_spill_by_block(num_blocks);
    for (size_t bi = 0; bi < num_blocks; ++bi) {
        const auto& block = fn_.blocks[bi];
        for (uint32_t id : live_list) live_pos[id] = UINT32_MAX;
        live_list.clear();
        for (VReg v : liveness_.block_liveness(block.get()).live_out) {
            if (v.is_valid() && v.id < num_vregs && v.is_gpr()) live_add(v.id);
        }
        const size_t n_inst = block->instructions.size();
        std::vector<uint32_t>& live_callee_at = live_callee_by_block[bi];
        std::vector<uint64_t>& live_spill_at = live_spill_by_block[bi];
        live_callee_at.assign(n_inst, 0);
        live_spill_at.assign(n_inst, 0);
        for (size_t idx = n_inst; idx-- > 0;) {
            const LirInst& inst = *block->instructions[idx];
            if (inst.is_call() && !inst.no_gc_point) {
                uint32_t mask = 0;
                uint64_t smask = 0;
                auto mark_loc = [&](const LirOperand& op) {
                    if (op.is_preg() && op.preg_val.is_valid() && op.preg_val.is_gpr() && op.preg_val.code < 32) {
                        mask |= (1u << op.preg_val.code);
                    } else if (op.is_spill_slot() && op.spill_slot >= 0 && op.spill_slot < 64) {
                        smask |= (uint64_t{1} << op.spill_slot);
                    }
                };
                auto mark_vreg = [&](VReg v) {
                    if (!v.is_valid() || v.id >= num_vregs) return;
                    mark_loc(v.id < vreg_pieces_.size() ? location_near(fn_.vreg_table[v.id].vreg, inst.id)
                                                         : LirOperand{});
                    int32_t s = vreg_slot_[v.id];
                    if (s >= 0 && s < 64) {
                        smask |= (uint64_t{1} << s);
                    }
                };
                for (uint32_t id : live_list) mark_vreg(fn_.vreg_table[id].vreg);
                for (const auto& u : inst.uses) {
                    if (u.is_vreg()) mark_vreg(u.vreg_val);
                    else if (u.is_preg() || u.is_spill_slot()) mark_loc(u);
                    else if (u.is_mem()) {
                        if (u.mem_val.base_vreg.is_valid()) mark_vreg(u.mem_val.base_vreg);
                        if (u.mem_val.index_vreg.is_valid()) mark_vreg(u.mem_val.index_vreg);
                    }
                }
                if (auto mit = moves_before_.find(inst.id); mit != moves_before_.end()) {
                    for (const auto& pm : mit->second) {
                        mark_loc(pm.src);
                        mark_loc(pm.dst);
                    }
                }
                live_callee_at[idx] = mask;
                live_spill_at[idx] = smask;
            }
            for (const auto& d : inst.defs) {
                if (d.is_vreg() && d.vreg_val.is_valid() && d.vreg_val.id < num_vregs) {
                    live_remove(d.vreg_val.id);
                }
            }
            if (inst.ignores_uses()) continue;
            auto mark_use = [&](VReg v) {
                if (v.is_valid() && v.id < num_vregs && v.is_gpr()) live_add(v.id);
            };
            for (const auto& d : inst.defs) {
                if (d.is_mem()) {
                    mark_use(d.mem_val.base_vreg);
                    mark_use(d.mem_val.index_vreg);
                }
            }
            for (const auto& u : inst.uses) {
                if (u.is_vreg()) mark_use(u.vreg_val);
                else if (u.is_mem()) {
                    mark_use(u.mem_val.base_vreg);
                    mark_use(u.mem_val.index_vreg);
                } else if (u.is_label() && inst.opcode == LirOpcode::Jcc) {
                    const auto& exits = liveness_.guard_exits();
                    if (auto eit = exits.find(u.label_id); eit != exits.end()) {
                        for (const auto& gu : eit->second->uses) {
                            if (gu.is_vreg()) mark_use(gu.vreg_val);
                            else if (gu.is_mem()) {
                                mark_use(gu.mem_val.base_vreg);
                                mark_use(gu.mem_val.index_vreg);
                            }
                        }
                    }
                }
            }
        }

    }

    // Which registers and slots may hold a stale word, forward over the CFG:
    // a call clears the dead ones, so what is dirty at a call is what was
    // written since the last call on SOME path to it. A call that reaches no
    // GC point (no_gc_point: the write barrier, a pure helper) is no call
    // here: nothing scans the frame while it runs, so what is dirty before it
    // waits for the next call that can collect, cleared there if still
    // dead. Each block's entry is the union of its predecessors' exits; the
    // function's entry, and a block control reaches by no edge the CFG
    // records (a landing pad, a resume target, a guard exit), starts with
    // everything dirty, which is what a block started with when the walk was
    // one block at a time.
    struct Dirty {
        uint32_t callee = 0;
        uint64_t spill = 0;
        bool operator==(const Dirty&) const = default;
    };
    const Dirty all{alloc_callee_gprs, gpr_spill_mask};
    std::unordered_map<uint32_t, size_t> block_index;
    for (size_t bi = 0; bi < num_blocks; ++bi) block_index[fn_.blocks[bi]->id] = bi;
    auto note_into = [&](Dirty& d, const LirOperand& loc) {
        if (loc.is_preg() && loc.preg_val.is_gpr() && loc.preg_val.code < 32) {
            d.callee |= (1u << loc.preg_val.code);
        } else if (loc.is_spill_slot() && loc.spill_slot >= 0 && loc.spill_slot < 64) {
            if (gpr_spill_mask & (uint64_t{1} << loc.spill_slot)) {
                d.spill |= (uint64_t{1} << loc.spill_slot);
            }
        }
    };
    // The x64 rewrite's callee-saved scratches (rewrite_instructions): R14
    // takes a general register value defined into its slot by anything but
    // a register-to-slot copy, R15 a move between slots or memory (a load
    // into a spilled value included) or the third operand reloaded for one
    // instruction (R10 and R11 come first, and are
    // caller-saved). Only those instructions leave a stale word in them; a
    // split's store or reload is a move of its own, through R10/R11 at most.
    // Marking both at every slot touched cleared them at nearly every call.
    const uint32_t r14 = cc_.target().is_aarch64() ? 0u : brass::x64::reg_mask(brass::x64::GPR::R14);
    const uint32_t r15 = cc_.target().is_aarch64() ? 0u : brass::x64::reg_mask(brass::x64::GPR::R15);
    auto in_gpr_slot = [&](VReg v, uint32_t inst_id) {
        if (!v.is_valid() || !v.is_gpr() || v.id >= vreg_slot_.size() || vreg_slot_[v.id] < 0) return false;
        const LirOperand loc = location_at(v, inst_id, 8);
        return loc.is_spill_slot() && loc.spill_slot >= 0;
    };
    auto use_scratches_into = [&](Dirty& d, const LirInst& inst) {
        if (r15 == 0) return;
        uint32_t reloads = 0;
        bool slot_use = false;
        for (const auto& u : inst.uses) {
            if (u.is_vreg() && in_gpr_slot(u.vreg_val, inst.id)) { ++reloads; slot_use = true; }
            else if (u.is_spill_slot()) slot_use = true;
            else if (u.is_mem()) {
                // A memory source into a slot is a memory-to-memory move,
                // through R15 like a slot's.
                slot_use = true;
                reloads += in_gpr_slot(u.mem_val.base_vreg, inst.id);
                reloads += in_gpr_slot(u.mem_val.index_vreg, inst.id);
            }
        }
        for (const auto& df : inst.defs) {
            if (!df.is_mem()) continue;
            reloads += in_gpr_slot(df.mem_val.base_vreg, inst.id);
            reloads += in_gpr_slot(df.mem_val.index_vreg, inst.id);
        }
        bool slot_def = false;
        for (const auto& df : inst.defs) {
            if ((df.is_vreg() && in_gpr_slot(df.vreg_val, inst.id)) || df.is_spill_slot() || df.is_mem()) slot_def = true;
        }
        if (reloads >= 3 || (slot_def && slot_use)) d.callee |= r15;
    };
    auto def_scratch_into = [&](Dirty& d, const LirInst& inst) {
        if (r14 == 0 || inst.defs.empty() || inst.is_call()) return;
        const LirOperand& df = inst.defs[0];
        if (!df.is_vreg() || !in_gpr_slot(df.vreg_val, inst.id)) return;
        const bool reg_copy = inst.opcode == LirOpcode::Mov && inst.uses.size() == 1 && df.size == 8 &&
                              inst.uses[0].size == 8 &&
                              ((inst.uses[0].is_vreg() && inst.uses[0].vreg_val.is_gpr() &&
                                !in_gpr_slot(inst.uses[0].vreg_val, inst.id)) ||
                               inst.uses[0].is_preg());
        if (!reg_copy) d.callee |= r14;
    };
    auto note_op_into = [&](Dirty& d, const LirOperand& op, uint32_t inst_id) {
        if (op.is_vreg() && op.vreg_val.is_valid()) {
            note_into(d, location_at(op.vreg_val, inst_id, 8));
        } else if (op.is_preg() || op.is_spill_slot()) {
            note_into(d, op);
        } else if (op.is_mem()) {
            if (op.mem_val.base_vreg.is_valid()) note_into(d, location_at(op.mem_val.base_vreg, inst_id, 8));
            if (op.mem_val.index_vreg.is_valid()) note_into(d, location_at(op.mem_val.index_vreg, inst_id, 8));
        }
    };
    auto note_moves_into = [&](Dirty& d, const std::vector<PendingMove>& moves) {
        for (const auto& pm : moves) {
            note_into(d, pm.src);
            note_into(d, pm.dst);
        }
    };
    // The moves a split edge carries are made on the way into its target.
    std::vector<Dirty> edge_writes(num_blocks);
    for (const auto& e : edge_splits_) {
        if (auto it = block_index.find(e.succ->id); it != block_index.end()) note_moves_into(edge_writes[it->second], e.moves);
    }
    std::vector<char> starts_dirty(num_blocks, 0);
    for (size_t bi = 0; bi < num_blocks; ++bi) {
        const LirBlock* block = fn_.blocks[bi].get();
        starts_dirty[bi] = bi == 0 || block->predecessors.empty() || is_entered_implicitly(block) ||
                           is_guard_exit(block);
    }

    // One walk of each block notes every location an instruction or a
    // pending move touches, cut at its calls: segs[bi][k] is what is touched
    // after call k-1 (or the block's start) up to call k's uses, and the
    // block's last entry what is touched after its last call. A call clears
    // what is dirty there and replaces it with what is live across it, so
    // the dirty set at call k is the one at its segment's start OR'd with
    // the segment, and nothing else of the walk is needed again: the
    // fixpoint and the clearing below run on the segments. (Walking every
    // instruction again, looking up every operand's location, on every
    // round and once more to emit was most of this function's time.)
    std::vector<std::vector<Dirty>> segs(num_blocks);
    std::vector<std::vector<size_t>> call_at(num_blocks);
    for (size_t bi = 0; bi < num_blocks; ++bi) {
        const auto& block = fn_.blocks[bi];
        std::vector<Dirty>& seg = segs[bi];
        Dirty d{};
        if (auto mit = moves_at_start_.find(block->id); mit != moves_at_start_.end()) note_moves_into(d, mit->second);
        for (size_t idx = 0; idx < block->instructions.size(); ++idx) {
            const LirInst& inst = *block->instructions[idx];
            if (auto mit = moves_before_.find(inst.id); mit != moves_before_.end()) {
                for (const auto& pm : mit->second) {
                    note_op_into(d, pm.src, inst.id);
                    note_op_into(d, pm.dst, inst.id);
                }
            }
            if (!inst.ignores_uses()) {
                for (const auto& u : inst.uses) note_op_into(d, u, inst.id);
                use_scratches_into(d, inst);
            }
            if (inst.is_call() && !inst.no_gc_point) {
                seg.push_back(d);
                call_at[bi].push_back(idx);
                d = Dirty{};
            }
            for (const auto& def : inst.defs) note_op_into(d, def, inst.id);
            def_scratch_into(d, inst);
            if (auto mit = moves_after_.find(inst.id); mit != moves_after_.end()) {
                for (const auto& pm : mit->second) {
                    note_op_into(d, pm.src, inst.id);
                    note_op_into(d, pm.dst, inst.id);
                }
            }
        }
        if (auto mit = moves_at_end_.find(block->id); mit != moves_at_end_.end()) note_moves_into(d, mit->second);
        seg.push_back(d);
    }
    auto exit_of = [&](size_t bi, Dirty d) -> Dirty {
        const std::vector<Dirty>& seg = segs[bi];
        if (seg.size() > 1) {
            const size_t last_call = call_at[bi].back();
            d.callee = live_callee_by_block[bi][last_call] & alloc_callee_gprs;
            d.spill = live_spill_by_block[bi][last_call] & gpr_spill_mask;
        }
        d.callee |= seg.back().callee;
        d.spill |= seg.back().spill;
        return d;
    };

    std::vector<Dirty> in(num_blocks), out(num_blocks);
    for (size_t bi = 0; bi < num_blocks; ++bi) in[bi] = starts_dirty[bi] ? all : Dirty{};
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t bi = 0; bi < num_blocks; ++bi) {
            Dirty d = starts_dirty[bi] ? all : Dirty{};
            for (const LirBlock* p : fn_.blocks[bi]->predecessors) {
                auto it = block_index.find(p->id);
                if (it == block_index.end()) {
                    d = all;
                    break;
                }
                d.callee |= out[it->second].callee;
                d.spill |= out[it->second].spill;
            }
            d.callee |= edge_writes[bi].callee;
            d.spill |= edge_writes[bi].spill;
            in[bi] = d;
            const Dirty o = exit_of(bi, d);
            if (!(o == out[bi])) {
                out[bi] = o;
                changed = true;
            }
        }
    }

    // At each call, the dead registers and slots dirty there are zeroed.
    for (size_t bi = 0; bi < num_blocks; ++bi) {
        const auto& block = fn_.blocks[bi];
        Dirty d = in[bi];
        for (size_t k = 0; k < call_at[bi].size(); ++k) {
            const size_t idx = call_at[bi][k];
            d.callee |= segs[bi][k].callee;
            d.spill |= segs[bi][k].spill;
            const uint32_t inst_id = block->instructions[idx]->id;
            uint32_t to_clear = (d.callee & alloc_callee_gprs) & ~live_callee_by_block[bi][idx];
            while (to_clear != 0) {
                uint32_t r = static_cast<uint32_t>(std::countr_zero(to_clear));
                to_clear &= (to_clear - 1);
                PReg preg = cc_.target().is_aarch64() ? PReg::aarch64_gpr(static_cast<aarch64::GPR>(r))
                                                      : PReg::gpr(static_cast<x64::GPR>(r));
                moves_before_[inst_id].push_back(PendingMove{LirOperand::preg(preg, 8), LirOperand::imm32(0), false, 8});
            }
            uint64_t spill_to_clear = (d.spill & gpr_spill_mask) & ~live_spill_by_block[bi][idx];
            while (spill_to_clear != 0) {
                uint32_t sl = static_cast<uint32_t>(std::countr_zero(spill_to_clear));
                spill_to_clear &= (spill_to_clear - 1);
                moves_before_[inst_id].push_back(
                    PendingMove{LirOperand::slot(static_cast<int32_t>(sl), 8), LirOperand::imm32(0), false, 8});
            }
            d.callee = live_callee_by_block[bi][idx] & alloc_callee_gprs;
            d.spill = live_spill_by_block[bi][idx] & gpr_spill_mask;
        }
    }
}

}  // namespace brass::codegen
