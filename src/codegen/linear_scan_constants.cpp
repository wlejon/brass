#include <brass/codegen/linear_scan.hpp>
#include <algorithm>
#include <cstring>
#include <iterator>
#include <unordered_map>
#include <unordered_set>

// x64 constant slots. A 64-bit constant the allocator spills (a NaN-box tag,
// a payload mask, a limit: bronze hoists one of each to the function entry,
// and the guards in every block read it) was stored to its slot where it was
// made, `movabs r14, C; mov [rbp - x], r14`, and read from there as a folded
// operand. The reads are free; the stores were not: two to twelve of them at
// every entry of a small function, whatever path it took. A slot that only
// ever holds one constant needs no store when its reads take the constant
// from memory that already has it: the function's constant pool, which the
// emitter places after the code (EmitContext::emit_constant_pool) and reads
// rip-relative. Such a read encodes like a slot read, one instruction.

namespace brass::codegen {

namespace {

// Whether every machine instruction the x64 emitter makes of `in` that reads
// a memory operand ends with that operand's displacement: an opcode that
// reads its r/m operand plainly, with no immediate operand anywhere. A
// rip-relative displacement is relative to the end of its instruction, and
// the pool's fixup takes that end to be the displacement's (rip_label_ref).
bool reads_pool_operand(const LirInst& in) {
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
        case LirOpcode::Addsd:
        case LirOpcode::Subsd:
        case LirOpcode::Mulsd:
        case LirOpcode::Divsd:
        case LirOpcode::Ucomisd:
        case LirOpcode::Minsd:
        case LirOpcode::Maxsd:
            break;
        default:
            return false;
    }
    for (const auto& u : in.uses) {
        if (u.is_imm_int() || u.is_imm_float()) return false;
    }
    return true;
}

// A store of the constant into its slot, which the pool makes redundant:
// `mov [slot], reg` or `mov [slot], imm` (or on AArch64, `movsd [slot], reg/imm_float`).
bool is_slot_store(const LirInst& in, int32_t slot, bool is_a64) {
    if (in.defs.size() != 1 || in.uses.size() != 1 ||
        !in.defs[0].is_spill_slot() || in.defs[0].spill_slot != slot || in.defs[0].size != 8) {
        return false;
    }
    if (in.opcode == LirOpcode::Mov) {
        return in.uses[0].is_preg() || in.uses[0].is_imm_int();
    }
    if (in.opcode == LirOpcode::Movsd) {
        return in.uses[0].is_preg() || in.uses[0].is_imm_float();
    }
    return false;
}

bool reads_pool_operand_aarch64(const LirInst& in, int32_t slot) {
    if (in.opcode == LirOpcode::GuardExit) return true;
    if (in.opcode == LirOpcode::Mov || in.opcode == LirOpcode::Movsd) {
        return in.defs.size() == 1 && in.uses.size() == 1 &&
               in.uses[0].is_spill_slot() && in.uses[0].spill_slot == slot &&
               in.uses[0].size == 8 && in.defs[0].size == 8;
    }
    return false;
}

} // namespace

void LinearScanAllocator::collect_constant_vregs() {
    const size_t nv = fn_.vreg_table.size();
    is_constant_vreg_.assign(nv, 0);
    constant_vreg_val_.assign(nv, 0);
    constant_vreg_ids_.clear();
    if ((!cc_.target().is_x64() && !cc_.target().is_aarch64()) || nv == 0) return;
    ScratchVector<uint32_t> defs(nv, 0);
    auto record = [&](uint32_t id, int64_t val) {
        if (id >= nv) return;
        if (!is_constant_vreg_[id]) {
            is_constant_vreg_[id] = 1;
            constant_vreg_ids_.push_back(id);
        }
        constant_vreg_val_[id] = val;
    };
    for (const auto& block : fn_.blocks) {
        for (const auto& inst : block->instructions) {
            for (const auto& d : inst->defs) {
                if (d.is_vreg() && d.vreg_val.id < nv) defs[d.vreg_val.id]++;
            }
            const LirInst& in = *inst;
            if ((in.opcode == LirOpcode::Movabs || in.opcode == LirOpcode::Mov) && !in.is_patchable &&
                in.defs.size() == 1 && in.uses.size() == 1 && in.defs[0].is_vreg() && in.defs[0].size == 8 &&
                in.defs[0].vreg_val.is_gpr() && !in.defs[0].vreg_val.is_gcref && in.uses[0].is_imm_int()) {
                record(in.defs[0].vreg_val.id, in.uses[0].imm_int);
            }
            if (in.opcode == LirOpcode::Movsd && !in.is_patchable &&
                in.defs.size() == 1 && in.uses.size() == 1 && in.defs[0].is_vreg() && in.defs[0].size == 8 &&
                in.defs[0].vreg_val.is_xmm() && in.uses[0].is_imm_float()) {
                int64_t bits = 0;
                std::memcpy(&bits, &in.uses[0].imm_float, sizeof(bits));
                record(in.defs[0].vreg_val.id, bits);
            }
        }
    }
    size_t out = 0;
    for (uint32_t id : constant_vreg_ids_) {
        if (defs[id] == 1) {
            constant_vreg_ids_[out++] = id;
        } else {
            is_constant_vreg_[id] = 0;
        }
    }
    constant_vreg_ids_.resize(out);
}

void LinearScanAllocator::find_constant_slots() {
    constant_slot_candidates_.clear();
    if (constant_vreg_ids_.empty() || next_spill_slot_ == 0) return;
    ScratchVector<uint32_t> owners(next_spill_slot_, 0);
    for (int32_t s : vreg_slot_) {
        if (s >= 0 && static_cast<size_t>(s) < owners.size()) owners[static_cast<size_t>(s)]++;
    }
    for (uint32_t id : constant_vreg_ids_) {
        if (id >= vreg_slot_.size()) continue;
        const int32_t s = vreg_slot_[id];
        if (s < 0 || static_cast<size_t>(s) >= owners.size() || owners[static_cast<size_t>(s)] != 1) continue;
        if (static_cast<size_t>(s) < fn_.frame.spill_slot_is_gcref.size() && fn_.frame.spill_slot_is_gcref[s]) continue;
        constant_slot_candidates_.emplace_back(s, constant_vreg_val_[id]);
    }
}

void LinearScanAllocator::pool_constant_slots() {
    if (constant_slot_candidates_.empty()) return;
    std::unordered_map<int32_t, int64_t> slots(constant_slot_candidates_.begin(), constant_slot_candidates_.end());
    std::unordered_set<int32_t> refused;
    // Every write of the slot must be a store of the constant, and every read
    // one the pool can serve. A parallel copy reads each source with a move
    // of its own, and its moves into the slot are dropped like a store.
    for (const auto& block : fn_.blocks) {
        for (const auto& inst : block->instructions) {
            const LirInst& in = *inst;
            const bool pcopy = in.opcode == LirOpcode::ParallelCopy;
            const bool is_a64 = cc_.target().is_aarch64();
            for (size_t k = 0; k < in.defs.size(); ++k) {
                const LirOperand& d = in.defs[k];
                if (!d.is_spill_slot() || !slots.count(d.spill_slot)) continue;
                const bool ok = pcopy ? (d.size == 8 && k < in.uses.size() &&
                                         (in.uses[k].is_preg() || in.uses[k].is_imm_int() ||
                                          in.uses[k].is_imm_float() ||
                                          (in.uses[k].is_spill_slot() && in.uses[k].spill_slot == d.spill_slot)))
                                      : is_slot_store(in, d.spill_slot, is_a64);
                if (!ok) refused.insert(d.spill_slot);
            }
            for (size_t k = 0; k < in.uses.size(); ++k) {
                const LirOperand& u = in.uses[k];
                if (!u.is_spill_slot() || !slots.count(u.spill_slot)) continue;
                if (pcopy) {
                    if (is_a64 && (k >= in.defs.size() || u.size != 8 || in.defs[k].size != 8)) {
                        refused.insert(u.spill_slot);
                    }
                    continue;
                }
                const bool ok_read = is_a64 ? reads_pool_operand_aarch64(in, u.spill_slot) : reads_pool_operand(in);
                if (!ok_read && !is_slot_store(in, u.spill_slot, is_a64)) refused.insert(u.spill_slot);
            }
        }
    }
    for (int32_t s : refused) slots.erase(s);
    if (slots.empty()) return;
    for (auto& block : fn_.blocks) {
        auto& ins = block->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            LirInst& in = *ins[i];
            if (in.opcode == LirOpcode::ParallelCopy) {
                size_t kept = 0;
                for (size_t k = 0; k < in.defs.size(); ++k) {
                    if (in.defs[k].is_spill_slot() && slots.count(in.defs[k].spill_slot)) continue;
                    in.defs[kept] = in.defs[k];
                    if (k < in.uses.size()) in.uses[kept] = in.uses[k];
                    if (k < in.def_constraints.size()) in.def_constraints[kept] = in.def_constraints[k];
                    if (k < in.use_constraints.size()) in.use_constraints[kept] = in.use_constraints[k];
                    ++kept;
                }
                if (kept != in.defs.size()) {
                    in.defs.resize(kept);
                    in.uses.resize(kept);
                    if (in.def_constraints.size() > kept) in.def_constraints.resize(kept);
                    if (in.use_constraints.size() > kept) in.use_constraints.resize(kept);
                    if (kept == 0) ins[i].reset();
                }
                continue;
            }
            if (in.defs.size() != 1 || !in.defs[0].is_spill_slot() || !slots.count(in.defs[0].spill_slot)) continue;
            // The rewrite makes a spilled constant in a def scratch and
            // stores it from there; the scratch is read by nothing else.
            if (i > 0 && ins[i - 1] && def_scratch_stores_.count(&in) && in.uses[0].is_preg()) {
                const LirInst& prev = *ins[i - 1];
                const bool int_mat = (prev.opcode == LirOpcode::Movabs || prev.opcode == LirOpcode::Mov) &&
                                     prev.uses.size() == 1 && prev.uses[0].is_imm_int();
                const bool fp_mat = prev.opcode == LirOpcode::Movsd &&
                                    prev.uses.size() == 1 && prev.uses[0].is_imm_float();
                if ((int_mat || fp_mat) && prev.defs.size() == 1 &&
                    prev.defs[0].is_preg() && prev.defs[0].preg_val == in.uses[0].preg_val) {
                    ins[i - 1].reset();
                }
            }
            ins[i].reset();
        }
        ins.erase(std::remove(ins.begin(), ins.end(), nullptr), ins.end());
    }
    for (const auto& [s, c] : slots) fn_.frame.constant_slots.emplace_back(s, c);
}

LinearScanAllocator::HintRegs LinearScanAllocator::hint_regs(const AllocPiece& p) const {
    const VReg v = p.vreg();
    const auto& pool = v.is_gpr() ? available_gprs_ : available_xmms_;
    uint32_t pool_mask = 0;
    for (const PReg& x : pool) {
        if (x.code < 32) pool_mask |= 1u << x.code;
    }
    HintRegs hints;
    uint32_t added = 0;
    // Only a register the allocator could have picked anyway: a copy from
    // the stack pointer (`read_sp`) hints its destination at SP, and a value
    // that lives in SP is not a value. AArch64's register 31 is SP only to
    // the few encodings that say so and XZR to every other one, so `cmp`
    // against a vreg allocated there compared against zero.
    auto add = [&](PReg r) {
        if (!r.is_valid() || r.reg_class != v.reg_class || r.code >= 32) return;
        const uint32_t bit = 1u << r.code;
        if (!(pool_mask & bit) || (added & bit)) return;
        if (hints.count >= std::size(hints.regs)) return;
        added |= bit;
        hints.regs[hints.count++] = r;
    };
    // 1. Immediate contiguous piece of `v`: the same register needs no move.
    const auto& list = vreg_pieces_[v.id];
    for (uint32_t i : list) {
        const AllocPiece& q = pieces_[i];
        if (q.to == p.from && &q != &p && !q.spilled) add(q.reg);
    }
    // 2. CFG predecessor block's end register for `v` when `p` starts at a
    //    block entry: picking it directly eliminates the incoming edge move/xchg.
    if (!spans_.empty()) {
        const uint32_t si = span_at_or_before(p.from);
        const size_t sp_idx = si == UINT32_MAX ? 0u : (spans_[si].start == p.from ? si : static_cast<size_t>(si) + 1u);
        if (sp_idx < spans_.size()) {
            const BlockSpan* sp = &spans_[sp_idx];
            if (sp->block && (sp->start == p.from || sp->start == p.from + 1 || sp->start == p.start)) {
                for (const LirBlock* pred : sp->block->predecessors) {
                    if (!pred || pred->instructions.empty()) continue;
                    const uint32_t e = liveness_.block_liveness(pred).end_id;
                    auto vit = std::upper_bound(list.begin(), list.end(), e,
                                                [this](uint32_t x, uint32_t i) { return x < pieces_[i].from; });
                    if (vit == list.begin()) continue;
                    const AllocPiece& q = pieces_[*(vit - 1)];
                    if (e <= q.to && &q != &p && !q.spilled && q.reg.is_valid()) add(q.reg);
                }
            }
        }
    }
    // Helper: true if any clipped segment of piece `q` touches `p`'s start
    // (dying source entering a hole or ending at `p.start`) or `p`'s end
    // (allocated join/latch target starting right where `p` feeds it).
    auto piece_touches_boundary = [](const AllocPiece& q, const AllocPiece& piece) -> bool {
        if (q.end == piece.start || q.start == piece.end) return true;
        if (!q.base) return false;
        const auto& segs = q.base->segments;
        if (segs.empty()) return false;
        if (piece.start > q.from && piece.start <= q.to) {
            auto it = std::lower_bound(segs.begin(), segs.end(), piece.start,
                [](const LiveRangeSegment& s, uint32_t v) { return s.end < v; });
            if (it != segs.end() && it->end > q.from && it->start < q.to &&
                std::min(it->end, q.to) == piece.start) {
                return true;
            }
        }
        if (piece.end >= q.from && piece.end < q.to) {
            auto it = std::upper_bound(segs.begin(), segs.end(), piece.end,
                [](uint32_t v, const LiveRangeSegment& s) { return v < s.start; });
            if (it != segs.begin()) {
                const auto& seg = *(it - 1);
                if (seg.end > q.from && seg.start < q.to &&
                    std::max(seg.start, q.from) == piece.end) {
                    return true;
                }
            }
        }
        return false;
    };
    // 3. Direct copy & exact segment-endpoint partners (weighted by loop level
    //    so hot backedge ParallelCopy hints beat cold preheader moves and LEA
    //    temporaries). Also follow 2-hop copy chains (e.g., branch arm ->
    //    unassigned latch param -> allocated loop-header param).
    const bool has_ch = v.id < coalesce_hints_.size() && !coalesce_hints_[v.id].empty();
    if (has_ch) {
        const auto& ch = coalesce_hints_[v.id];
        ranked_hints_buf_.clear();
        ranked_hints_buf_.reserve(ch.size() * 2);
        for (const CoalesceHint& h : ch) {
            const VReg partner = h.partner;
            if (partner.id >= vreg_pieces_.size()) continue;
            const bool is_copy = h.is_copy;
            const uint32_t lvl = h.max_copy_level;
            bool partner_has_reg = false;
            for (uint32_t i : vreg_pieces_[partner.id]) {
                const AllocPiece& q = pieces_[i];
                if (q.spilled || !q.reg.is_valid()) continue;
                partner_has_reg = true;
                if (piece_touches_boundary(q, p)) {
                    ranked_hints_buf_.push_back({is_copy ? 3u : 1u, lvl, q.reg});
                }
            }
            if (is_copy && !partner_has_reg && partner.id < coalesce_hints_.size()) {
                for (const CoalesceHint& h2 : coalesce_hints_[partner.id]) {
                    const VReg hop = h2.partner;
                    if (!h2.is_copy || hop.id == v.id || hop.id >= vreg_pieces_.size()) continue;
                    const uint32_t lvl2 = h2.max_copy_level;
                    for (uint32_t j : vreg_pieces_[hop.id]) {
                        const AllocPiece& r = pieces_[j];
                        if (r.spilled || !r.reg.is_valid()) continue;
                        ranked_hints_buf_.push_back({2u, std::max(lvl, lvl2), r.reg});
                    }
                }
            }
        }
        std::stable_sort(ranked_hints_buf_.begin(), ranked_hints_buf_.end(),
                         [](const RankedHint& a, const RankedHint& b) {
                             if (a.tier != b.tier) return a.tier > b.tier;
                             return a.level > b.level;
                         });
        for (const RankedHint& rh : ranked_hints_buf_) add(rh.reg);
    }
    // 4. Fixed register uses inside `p` and fixed_preg_hints_ (including
    //    unassigned direct copy partners' fixed hints).
    if (p.base->has_fixed_use) {
        const auto& uses = p.base->use_positions;
        auto it = std::lower_bound(uses.begin(), uses.end(), p.from,
            [](const UsePosition& u, uint32_t x) { return u.inst_id < x; });
        for (; it != uses.end() && it->inst_id <= p.to; ++it) add(it->fixed_reg);
    }
    if (v.id < fixed_preg_hints_.size()) {
        for (PReg r : fixed_preg_hints_[v.id]) add(r);
    }
    if (has_ch) {
        for (const CoalesceHint& h : coalesce_hints_[v.id]) {
            if (!h.is_copy) continue;
            if (h.partner.id < fixed_preg_hints_.size()) {
                for (PReg r : fixed_preg_hints_[h.partner.id]) add(r);
            }
        }
    }
    // 5. Overlapping coalesce partners (primary copies/LEA-base first, then weak LEA-index).
    if (has_ch) {
        for (const CoalesceHint& h : coalesce_hints_[v.id]) {
            if (h.partner.id >= vreg_pieces_.size()) continue;
            for (uint32_t i : vreg_pieces_[h.partner.id]) {
                const AllocPiece& q = pieces_[i];
                if (q.spilled || !q.reg.is_valid()) continue;
                if (q.start <= p.end + 1 && p.start <= q.end + 1) add(q.reg);
            }
        }
    }
    if (v.id < coalesce_weak_hints_.size()) {
        for (VReg partner : coalesce_weak_hints_[v.id]) {
            if (partner.id >= vreg_pieces_.size()) continue;
            for (uint32_t i : vreg_pieces_[partner.id]) {
                const AllocPiece& q = pieces_[i];
                if (q.spilled || !q.reg.is_valid()) continue;
                if (q.start <= p.end + 1 && p.start <= q.end + 1) add(q.reg);
            }
        }
    }
    return hints;
}

} // namespace brass::codegen
