#include <brass/codegen/linear_scan.hpp>
#include <algorithm>
#include <bit>
#include <stdexcept>

// The scan: each piece, in order of its start, gets a register free for all
// of it, else one free for a prefix that holds a use (the rest is split off
// and scanned later), else the register whose holders need it furthest away
// (they are split where they last used it before and wait in their slots
// until their next use), else its spill slot until just before its own next
// use. Split positions move to the shallowest loop depth the range allows,
// so a value evicted for a loop is stored before the loop and a value
// reloaded for one is reloaded before it.

namespace brass::codegen {

namespace {

constexpr uint32_t kNever = UINT32_MAX;

int class_index(RegClass rc) { return rc == RegClass::GPR ? 0 : 1; }

// The last position a piece holding a register may reach, from the first
// position at which the register is blocked (an instruction there, so the
// piece must end one before it).
uint32_t limit_before(uint32_t blocked_at) {
    if (blocked_at == kNever) return kNever;
    return blocked_at == 0 ? 0 : blocked_at - 1;
}

// A piece's segments, clamped to its window (or [max(piece.from, min_pos), piece.to) for strict overlap).
struct SegCursor {
    const AllocPiece& p;
    ScratchVector<LiveRangeSegment>::const_iterator it;
    ScratchVector<LiveRangeSegment>::const_iterator end;

    explicit SegCursor(const AllocPiece& piece) : p(piece), end(piece.base->segments.end()) {
        const auto& segs = piece.base->segments;
        it = std::lower_bound(segs.begin(), segs.end(), piece.from,
            [](const LiveRangeSegment& s, uint32_t v) { return s.end < v; });
    }
    SegCursor(const AllocPiece& piece, uint32_t min_pos) : p(piece), end(piece.base->segments.end()) {
        const auto& segs = piece.base->segments;
        const uint32_t floor_pos = std::max(piece.from, min_pos);
        it = std::lower_bound(segs.begin(), segs.end(), floor_pos,
            [](const LiveRangeSegment& s, uint32_t v) { return s.end <= v; });
    }
    bool valid() const { return it != end && it->start <= p.to; }
    uint32_t lo() const { return std::max(it->start, p.from); }
    uint32_t hi() const { return std::min(it->end, p.to); }
    void next() { ++it; }
    void advance_to(uint32_t pos) {
        if (!valid() || it->end > pos) return;
        if (end - it > 8) {
            it = std::lower_bound(it, end, pos,
                [](const LiveRangeSegment& s, uint32_t v) { return s.end <= v; });
        } else {
            while (it != end && it->end <= pos) ++it;
        }
    }
};

} // namespace

uint32_t LinearScanAllocator::new_piece(const LiveInterval* base, uint32_t from, uint32_t to) {
    AllocPiece p;
    p.base = base;
    p.from = from;
    p.to = to;
    p.seq = next_seq_++;
    const auto& segs = base->segments;
    auto first = std::lower_bound(segs.begin(), segs.end(), from,
        [](const LiveRangeSegment& s, uint32_t v) { return s.end < v; });
    p.start = first == segs.end() ? from : std::max(first->start, from);
    auto last = std::upper_bound(segs.begin(), segs.end(), to,
        [](uint32_t v, const LiveRangeSegment& s) { return v < s.start; });
    p.end = last == segs.begin() ? to : std::min((last - 1)->end, to);
    pieces_.push_back(p);
    PieceTrack tr;
    tr.seg_idx = static_cast<uint32_t>(first - segs.begin());
    piece_track_.push_back(tr);
    return static_cast<uint32_t>(pieces_.size() - 1);
}

bool LinearScanAllocator::piece_covers(const AllocPiece& p, uint32_t id) const {
    return id >= p.from && id <= p.to && p.base->covers(id);
}

uint32_t LinearScanAllocator::next_use(const AllocPiece& p, uint32_t pos, bool reg_only) const {
    const auto& uses = p.base->use_positions;
    auto it = std::lower_bound(uses.begin(), uses.end(), std::max(pos, p.from),
        [](const UsePosition& u, uint32_t v) { return u.inst_id < v; });
    for (; it != uses.end() && it->inst_id <= p.to; ++it) {
        if (!reg_only || it->requires_reg) return it->inst_id;
    }
    return kNever;
}

// In layout order a loop's next iteration lies behind: a value read early in
// the body and carried round the back edge has no use after a position late
// in the body, and by next use alone looked the best one to evict, for a
// reload at every back edge, over a value idle until after the loop.
uint32_t LinearScanAllocator::needed_again(const AllocPiece& h, uint32_t pos) const {
    const uint32_t u = next_use(h, pos, true);
    auto it = std::upper_bound(spans_.begin(), spans_.end(), pos,
        [](uint32_t v, const BlockSpan& s) { return v < s.start; });
    if (it == spans_.begin()) return u;
    const BlockSpan& s = *(it - 1);
    if (s.depth == 0 || pos > s.loop_to) return u;
    if (u != kNever && u <= s.loop_to) return u;
    if (!piece_covers(h, s.loop_to)) return u;
    const auto& uses = h.base->use_positions;
    auto a = std::lower_bound(uses.begin(), uses.end(), s.loop_from,
        [](const UsePosition& x, uint32_t v) { return x.inst_id < v; });
    for (; a != uses.end() && a->inst_id < pos; ++a) {
        if (a->requires_reg) return s.loop_to;
    }
    return u;
}

uint32_t LinearScanAllocator::last_use_at_or_before(const AllocPiece& p, uint32_t pos) const {
    const auto& uses = p.base->use_positions;
    auto it = std::upper_bound(uses.begin(), uses.end(), std::min(pos, p.to),
        [](uint32_t v, const UsePosition& u) { return v < u.inst_id; });
    if (it == uses.begin()) return kNever;
    --it;
    return it->inst_id >= p.from ? it->inst_id : kNever;
}

// The first position at which both pieces are live, by the segments' strict
// overlap: one that ends where the other starts does not meet it (an
// instruction may read one value and write another to the same register,
// and a move may empty a register another move fills).
uint32_t LinearScanAllocator::first_intersection(const AllocPiece& a, const AllocPiece& b, uint32_t limit) const {
    const uint32_t lo_bound = std::max(a.start, b.start);
    const uint32_t hi_bound = std::min(std::min(a.end, b.end), limit);
    if (lo_bound >= hi_bound) return kNever;
    if (a.base->segments.size() == 1 && b.base->segments.size() == 1) {
        const auto& sa = a.base->segments[0];
        const auto& sb = b.base->segments[0];
        const uint32_t a1 = std::max(sa.start, a.from), a2 = std::min(sa.end, a.to);
        const uint32_t b1 = std::max(sb.start, b.from), b2 = std::min(sb.end, b.to);
        if (a1 < a2 && b1 < b2 && a1 < b2 && b1 < a2) {
            const uint32_t hit = std::max(a1, b1);
            return hit < limit ? hit : kNever;
        }
        return kNever;
    }
    SegCursor x(a, lo_bound), y(b, lo_bound);
    while (x.valid() && y.valid()) {
        const uint32_t x1 = x.lo(), y1 = y.lo();
        if (x1 >= hi_bound || y1 >= hi_bound) return kNever;
        const uint32_t x2 = x.hi(), y2 = y.hi();
        if (x1 < y2 && y1 < x2) {
            const uint32_t hit = std::max(x1, y1);
            return hit < limit ? hit : kNever;
        }
        if (x2 <= y1) {
            if (x.it->end > y1) return kNever;
            x.advance_to(y1);
        } else {
            if (y.it->end > x1) return kNever;
            y.advance_to(x1);
        }
    }
    return kNever;
}

uint32_t LinearScanAllocator::own_fixed_regs(const AllocPiece& p, uint32_t pos) const {
    const VReg v = p.vreg();
    uint32_t own = 0;
    const auto& uses = p.base->use_positions;
    auto it = std::lower_bound(uses.begin(), uses.end(), pos,
        [](const UsePosition& u, uint32_t x) { return u.inst_id < x; });
    for (; it != uses.end() && it->inst_id == pos; ++it) {
        if (it->fixed_reg.is_valid() && it->fixed_reg.reg_class == v.reg_class && it->fixed_reg.code < 32) {
            own |= (1u << it->fixed_reg.code);
        }
    }
    if (!vreg_at_preg_hints_.empty()) {
        auto [h_beg, h_end] = vreg_at_preg_hints_.equal_range((static_cast<uint64_t>(v.id) << 32) | pos);
        for (auto h = h_beg; h != h_end; ++h) {
            if (h->second.is_valid() && h->second.reg_class == v.reg_class && h->second.code < 32) {
                own |= (1u << h->second.code);
            }
        }
    }
    return own;
}

uint32_t LinearScanAllocator::always_blocked(const AllocPiece& p) const {
    const VReg v = p.vreg();
    if (!v.is_gpr()) return 0;
    uint32_t blocked = fn_.reserved_gprs;
    if (cc_.target().is_x64() && v.id < is_mem_index_.size() && is_mem_index_[v.id]) {
        blocked |= (1u << static_cast<uint8_t>(x64::GPR::R12)) | (1u << static_cast<uint8_t>(x64::GPR::RSP));
    }
    return blocked;
}

// The first constrained instruction index in [i, end) whose word meets
// `want`, or `end`.
size_t LinearScanAllocator::first_constrained(int cls, bool wide, size_t i, size_t end, uint32_t want) const {
    const auto& t = constraint_or_[cls][wide ? 1 : 0];
    while (i < end) {
        if (t[0][i] & want) return i;
        size_t k = 0;
        while (k + 1 < t.size() && i + (size_t{2} << k) <= end && (t[k + 1][i] & want) == 0) ++k;
        i += size_t{1} << k;
    }
    return end;
}

// For each register of the piece's class, the first position inside the
// piece at which an instruction blocks it (kNever: none; 0: always).
void LinearScanAllocator::reg_limits(const AllocPiece& p, uint32_t out[32]) const {
    const VReg v = p.vreg();
    const int cls = class_index(v.reg_class);
    const bool wide = cls == 1 ? fpr_wider_than_callee_saved(v) : v.is_gcref;
    uint32_t pool_mask = 0;
    for (PReg r : (cls == 0 ? available_gprs_ : available_xmms_)) {
        if (r.code < 32) pool_mask |= (1u << r.code);
    }
    for (int r = 0; r < 32; ++r) out[r] = kNever;
    const uint32_t blocked = always_blocked(p) & pool_mask;
    for (uint32_t m = blocked; m; m &= m - 1) out[std::countr_zero(m)] = 0;
    uint32_t remaining = pool_mask & ~blocked;

    const auto& ids = constrained_ids_[cls];
    const auto& words = constraint_words_[cls];
    if (ids.empty()) return;
    for (SegCursor s(p); s.valid() && remaining; s.next()) {
        size_t i = static_cast<size_t>(std::lower_bound(ids.begin(), ids.end(), s.lo()) - ids.begin());
        const size_t iend = static_cast<size_t>(std::upper_bound(ids.begin() + i, ids.end(), s.hi()) - ids.begin());
        while (i < iend && remaining) {
            i = first_constrained(cls, wide, i, iend, remaining);
            if (i == iend) break;
            const ConstraintWord& w = words[i];
            uint32_t hit = w.clob | (wide ? (cls == 1 ? w.call : w.gc) : 0u);
            if (w.pin & remaining) hit |= w.pin & ~own_fixed_regs(p, ids[i]);
            hit &= remaining;
            for (uint32_t m = hit; m; m &= m - 1) out[std::countr_zero(m)] = ids[i];
            remaining &= ~hit;
            ++i;
        }
    }
}

// An odd position in [lo, hi] to split at: the start of the block entered
// at the least loop depth there, or `hi` itself when that is no deeper;
// the later of equals.
uint32_t LinearScanAllocator::split_position(uint32_t lo, uint32_t hi) const {
    if ((lo & 1u) == 0) ++lo;
    if ((hi & 1u) == 0) {
        if (hi == 0) return kNever;
        --hi;
    }
    if (lo > hi) return kNever;
    uint32_t best = hi;
    uint32_t best_depth = level_at(hi - 1);
    // Blocks starting in [lo + 1, hi + 1]: splitting at start - 1.
    auto i0 = std::lower_bound(spans_.begin(), spans_.end(), lo + 1,
        [](const BlockSpan& s, uint32_t v) { return s.start < v; });
    auto i1 = std::upper_bound(spans_.begin(), spans_.end(), hi + 1,
        [](uint32_t v, const BlockSpan& s) { return v < s.start; });
    if (i0 < i1) {
        const size_t a = static_cast<size_t>(i0 - spans_.begin());
        const size_t b = static_cast<size_t>(i1 - spans_.begin());
        const size_t k = static_cast<size_t>(std::bit_width(b - a) - 1);
        const uint32_t x = depth_rmq_[k][a];
        const uint32_t y = depth_rmq_[k][b - (size_t{1} << k)];
        uint32_t m;
        if (spans_[x].entry_level != spans_[y].entry_level) {
            m = spans_[x].entry_level < spans_[y].entry_level ? x : y;
        } else {
            m = std::max(x, y);
        }
        const uint32_t q = spans_[m].start - 1;
        if (spans_[m].entry_level < best_depth || q == hi) best = q;
    }
    // Not between two branches of a block to one target: a move there is
    // seen by the later one only, and the edge reads the value where the
    // first one is (mark_unsplittable_live_ins).
    auto w = std::upper_bound(no_split_windows_.begin(), no_split_windows_.end(), best,
        [](uint32_t v, const std::pair<uint32_t, uint32_t>& x) { return v < x.first; });
    if (w != no_split_windows_.begin() && best < (w - 1)->second) {
        const uint32_t q = (w - 1)->first - 1;
        return q >= lo ? q : kNever;
    }
    return best;
}

// Cuts piece `idx` at odd position q (start < q < end): it keeps [from, q],
// and the new piece returned takes [q, to].
uint32_t LinearScanAllocator::split_piece(uint32_t idx, uint32_t q) {
    const LiveInterval* base = pieces_[idx].base;
    const uint32_t to = pieces_[idx].to;
    const uint32_t right = new_piece(base, q, to);
    AllocPiece& left = pieces_[idx];
    left.to = q;
    const auto& segs = base->segments;
    auto last = std::upper_bound(segs.begin(), segs.end(), q,
        [](uint32_t v, const LiveRangeSegment& s) { return v < s.start; });
    left.end = last == segs.begin() ? q : std::min((last - 1)->end, q);
    auto& list = vreg_pieces_[base->vreg.id];
    auto at = std::upper_bound(list.begin(), list.end(), q,
        [this](uint32_t v, uint32_t i) { return v < pieces_[i].from; });
    list.insert(at, right);
    return right;
}

void LinearScanAllocator::push_unhandled(std::vector<uint32_t>& unhandled, uint32_t idx) const {
    unhandled.push_back(idx);
    std::push_heap(unhandled.begin(), unhandled.end(), [this](uint32_t a, uint32_t b) {
        const AllocPiece& x = pieces_[a];
        const AllocPiece& y = pieces_[b];
        if (x.start != y.start) return x.start > y.start;
        if (x.end != y.end) return x.end > y.end;
        return x.seq > y.seq;
    });
}

void LinearScanAllocator::track_piece_at(uint32_t idx, uint32_t pos) {
    const AllocPiece& p = pieces_[idx];
    if (p.spilled || !p.reg.is_valid() || p.reg.code >= 32) return;
    PieceTrack& tr = piece_track_[idx];
    const auto& segs = p.base->segments;
    while (tr.seg_idx < segs.size() && segs[tr.seg_idx].start <= p.to) {
        const uint32_t s_lo = std::max(segs[tr.seg_idx].start, p.from);
        const uint32_t s_hi = std::min(segs[tr.seg_idx].end, p.to);
        if (s_lo >= s_hi || s_hi <= pos) {
            ++tr.seg_idx;
            continue;
        }
        const int cls = class_index(p.reg.reg_class);
        const uint8_t rc = p.reg.code;
        if (s_lo <= pos) {
            tr.where = 1;
            tr.next_pos = pos;
            covering_reg_[cls][rc] = idx;
            reg_events_.push_back(RegEvent{s_hi, idx, tr.gen});
        } else {
            tr.where = 2;
            tr.next_pos = s_lo;
            tr.inactive_pos = static_cast<uint32_t>(inactive_reg_[cls][rc].size());
            inactive_reg_[cls][rc].push_back(idx);
            reg_events_.push_back(RegEvent{s_lo, idx, tr.gen});
        }
        std::push_heap(reg_events_.begin(), reg_events_.end(), std::greater<RegEvent>{});
        return;
    }
    tr.where = 0;
    tr.next_pos = kNever;
}

void LinearScanAllocator::untrack_piece(uint32_t idx) {
    PieceTrack& tr = piece_track_[idx];
    if (tr.where == 0) return;
    const PReg r = pieces_[idx].reg;
    const int cls = class_index(r.reg_class);
    const uint8_t rc = r.code;
    if (tr.where == 1) {
        if (covering_reg_[cls][rc] == idx) covering_reg_[cls][rc] = kNever;
    } else if (tr.where == 2) {
        auto& vec = inactive_reg_[cls][rc];
        const uint32_t pos = tr.inactive_pos;
        if (pos < vec.size() && vec[pos] == idx) {
            const uint32_t back = vec.back();
            vec[pos] = back;
            piece_track_[back].inactive_pos = pos;
            vec.pop_back();
        }
    }
    tr.where = 0;
    tr.inactive_pos = kNever;
    ++tr.gen;
}

void LinearScanAllocator::advance_active_to(uint32_t pos) {
    while (!reg_events_.empty() && reg_events_.front().pos <= pos) {
        std::pop_heap(reg_events_.begin(), reg_events_.end(), std::greater<RegEvent>{});
        const RegEvent ev = reg_events_.back();
        reg_events_.pop_back();
        if (ev.gen != piece_track_[ev.idx].gen || piece_track_[ev.idx].where == 0) continue;
        untrack_piece(ev.idx);
        track_piece_at(ev.idx, pos);
    }
}

void LinearScanAllocator::assign(uint32_t idx, PReg reg) {
    AllocPiece& p = pieces_[idx];
    p.reg = reg;
    p.spilled = false;
    mark_callee_saved(reg);
    track_piece_at(idx, scan_pos_);
}

// The position just before the first block in (p.start, limit] that a path
// enters with the value in a register, from a hot predecessor ending before
// the piece, which starts on a cold path: kNever when there is none (among
// the next few blocks). Off the cold paths the reload at the use is cheaper
// than one on every edge from where the value waits in its slot.
uint32_t LinearScanAllocator::register_reentry(const AllocPiece& p, uint32_t limit) const {
    constexpr int kScan = 16;
    const uint32_t from = std::max(p.start, scan_pos_);
    auto here = std::upper_bound(spans_.begin(), spans_.end(), from,
                                 [](uint32_t x, const BlockSpan& s) { return x < s.start; });
    if (here == spans_.begin()) return kNever;
    const auto& list = vreg_pieces_[p.vreg().id];
    auto in_register_at = [&](uint32_t pos) {
        auto it = std::upper_bound(list.begin(), list.end(), pos,
                                   [this](uint32_t x, uint32_t i) { return x < pieces_[i].from; });
        if (it == list.begin()) return false;
        const AllocPiece& q = pieces_[*(it - 1)];
        return pos <= q.to && !q.spilled && q.reg.is_valid();
    };
    auto span = std::upper_bound(spans_.begin(), spans_.end(), from + 1,
                                 [](uint32_t x, const BlockSpan& s) { return x < s.start; });
    for (int n = 0; span != spans_.end() && span->start <= limit && n < kScan; ++span, ++n) {
        for (const LirBlock* pred : span->block->predecessors) {
            if (pred->instructions.empty()) continue;
            const uint32_t e = liveness_.block_liveness(pred).end_id;
            if (e < from && in_register_at(e)) return span->start - 1;
        }
    }
    return kNever;
}

// Piece `idx` lives in its slot; the part of it from just before its next
// use after `after` (moved out of loops) goes back to the scan. A block
// before that use (or before its end, read from the slot in place from
// there on) which a path enters with the value still in a register
// (the hot path past a call made on a cold one) starts the part that goes
// back instead: the reload is on the edges from where the value waits in its
// slot, rather than a store on that path's edge (or at the definition, where
// the store-once rule hoists it) for a slot the block expected it in.
// Never split at or before `scan_pos_`: `active_` has already retired every
// piece ending at or before `scan_pos_`, so rewinding the scan cursor would
// assign registers on top of live intervals that already expired from `active_`.
void LinearScanAllocator::spill_and_requeue(uint32_t idx, uint32_t after, std::vector<uint32_t>& unhandled) {
    AllocPiece& p = pieces_[idx];
    const VReg v = p.vreg();
    p.spilled = true;
    p.reg = PReg{};
    slot_of(v);
    if (unsplittable_[v.id]) return;
    const uint32_t floor = std::max(p.start, scan_pos_);
    uint32_t lo = std::max(floor, after) + 1;
    const uint32_t u = next_use(p, lo + 1, true);
    uint32_t hi = u == kNever ? kNever : u - 1;
    const uint32_t r = register_reentry(p, u == kNever ? p.end : u);
    if (r != kNever && r > floor) {
        lo = floor + 1;
        hi = r;
    }
    if (hi == kNever) return;
    const uint32_t q = split_position(lo, hi);
    if (q == kNever || q <= floor || q >= p.end) return;
    push_unhandled(unhandled, split_piece(idx, q));
}

// Takes the register of active piece `idx` away from position `pos` on: it
// keeps the register up to a split at or before pos (after its last use
// before pos) and waits in its slot from there.
void LinearScanAllocator::evict_from(uint32_t idx, uint32_t pos, std::vector<uint32_t>& unhandled) {
    untrack_piece(idx);
    const AllocPiece& a = pieces_[idx];
    if (unsplittable_[a.vreg().id]) {
        AllocPiece& w = pieces_[idx];
        w.spilled = true;
        w.reg = PReg{};
        slot_of(w.vreg());
        return;
    }
    const uint32_t last = pos == 0 ? kNever : last_use_at_or_before(a, pos - 1);
    const uint32_t lo = std::max(a.start + 1, last == kNever ? 0u : last + 1);
    const uint32_t q = lo <= pos ? split_position(lo, pos) : kNever;
    if (q == kNever || q <= a.start || q >= a.end) {
        spill_and_requeue(idx, pos, unhandled);
        return;
    }
    const uint32_t right = split_piece(idx, q);
    spill_and_requeue(right, pos, unhandled);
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
        added |= bit;
        hints.regs[hints.count++] = r;
    };
    // The value's own previous piece: the same register needs no move.
    const auto& list = vreg_pieces_[v.id];
    for (uint32_t i : list) {
        const AllocPiece& q = pieces_[i];
        if (q.to == p.from && &q != &p && !q.spilled) add(q.reg);
    }
    // The value this one is copied from where it starts (a join's parameter
    // from the edge's argument, which ends there): no move on that edge.
    const auto c = coalesce_hints_.find(v.id);
    if (c != coalesce_hints_.end()) {
        for (VReg partner : c->second) {
            if (partner.id >= vreg_pieces_.size()) continue;
            for (uint32_t i : vreg_pieces_[partner.id]) {
                const AllocPiece& q = pieces_[i];
                if (!q.spilled && q.reg.is_valid() && q.end == p.start) add(q.reg);
            }
        }
    }
    const auto& uses = p.base->use_positions;
    auto it = std::lower_bound(uses.begin(), uses.end(), p.from,
        [](const UsePosition& u, uint32_t x) { return u.inst_id < x; });
    for (; it != uses.end() && it->inst_id <= p.to; ++it) add(it->fixed_reg);
    if (auto f = fixed_preg_hints_.find(v.id); f != fixed_preg_hints_.end()) {
        for (PReg r : f->second) add(r);
    }
    if (c != coalesce_hints_.end()) {
        for (VReg partner : c->second) {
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

bool LinearScanAllocator::try_allocate_free(uint32_t idx, std::vector<uint32_t>& unhandled) {
    const AllocPiece p = pieces_[idx];
    const VReg v = p.vreg();
    const auto& pool = v.is_gpr() ? available_gprs_ : available_xmms_;

    uint32_t max_q[32];
    reg_limits(p, max_q);
    for (uint32_t& m : max_q) m = limit_before(m);
    const int cls = class_index(v.reg_class);
    for (PReg r : pool) {
        const uint8_t rc = r.code;
        if (rc >= 32) continue;
        uint32_t cap = max_q[rc];
        if (p.start >= cap) continue;
        const uint32_t cov = covering_reg_[cls][rc];
        if (cov != kNever) {
            if (p.start < p.end) max_q[rc] = p.start;
            continue;
        }
        for (uint32_t a : inactive_reg_[cls][rc]) {
            const uint32_t next_pos = piece_track_[a].next_pos;
            if (next_pos >= cap || next_pos >= p.end) continue;
            const uint32_t c = first_intersection(pieces_[a], p, cap);
            if (c != kNever && c < cap) {
                cap = c;
                max_q[rc] = c;
                if (p.start >= cap) break;
            }
        }
    }

    const HintRegs hints = hint_regs(p);
    auto whole = [&](PReg r) { return max_q[r.code] >= p.end; };
    for (PReg r : hints) {
        if (whole(r)) { assign(idx, r); return true; }
    }
    for (int callee = 0; callee < 2; ++callee) {
        for (PReg r : pool) {
            if (is_callee_saved(r) == (callee == 1) && whole(r)) { assign(idx, r); return true; }
        }
    }
    if (unsplittable_[v.id]) return false;

    // A register free for a prefix that holds a use: keep it there.
    PReg best{};
    uint32_t best_q = 0;
    // A hinted register free past the next use is kept over one free for
    // longer: it saves a copy here, and costs a split at its conflict where
    // the other's came later.
    const uint32_t u = next_use(p, p.start, true);
    for (PReg r : hints) {
        if (max_q[r.code] > best_q) { best = r; best_q = max_q[r.code]; }
    }
    if (u == kNever || best_q <= u) {
        for (PReg r : pool) {
            if (max_q[r.code] > best_q) { best = r; best_q = max_q[r.code]; }
        }
    }
    if (!best.is_valid() || best_q <= p.start) return false;
    if (u == kNever || u >= best_q) return false;
    const uint32_t q = split_position(u + 1, best_q);
    if (q == kNever || q <= p.start || q >= p.end) return false;
    const uint32_t right = split_piece(idx, q);
    assign(idx, best);
    push_unhandled(unhandled, right);
    return true;
}

void LinearScanAllocator::allocate_blocked(uint32_t idx, std::vector<uint32_t>& unhandled) {
    const AllocPiece p = pieces_[idx];
    const VReg v = p.vreg();
    const auto& pool = v.is_gpr() ? available_gprs_ : available_xmms_;
    const bool whole_only = unsplittable_[v.id] != 0;

    uint32_t hard_q[32];
    reg_limits(p, hard_q);
    for (uint32_t& m : hard_q) m = limit_before(m);
    uint32_t use_q[32];
    std::copy(hard_q, hard_q + 32, use_q);
    double whole_cost[32] = {};
    std::vector<uint32_t> holders[32];
    const int cls = class_index(v.reg_class);
    auto check_holder = [&](uint32_t a, uint8_t r) {
        const AllocPiece& other = pieces_[a];
        const uint32_t c = first_intersection(other, p);
        if (c == kNever) return;
        if (unsplittable_[other.vreg().id]) {
            if (whole_only) {
                whole_cost[r] += whole_life_cost_[other.vreg().id];
                holders[r].push_back(a);
            } else if (only_copied_[other.vreg().id]) {
                holders[r].push_back(a);
            } else {
                hard_q[r] = std::min(hard_q[r], c);
                use_q[r] = std::min(use_q[r], c);
            }
        } else {
            holders[r].push_back(a);
            use_q[r] = std::min(use_q[r], needed_again(other, p.start));
        }
    };
    for (PReg r : pool) {
        const uint8_t rc = r.code;
        if (rc >= 32) continue;
        const uint32_t cov = covering_reg_[cls][rc];
        if (cov != kNever) check_holder(cov, rc);
        for (uint32_t a : inactive_reg_[cls][rc]) {
            if (piece_track_[a].next_pos >= p.end) continue;
            check_holder(a, rc);
        }
    }

    const HintRegs hints = hint_regs(p);
    if (whole_only) {
        // The value takes a register for its whole life, over holders that
        // cost less to spill than it does, or its slot. A whole life in the
        // slot costs a load at each read that needs a register and a store
        // at each definition, weighed by loop depth however long the value
        // lives: per unit of length (spill_weight), a table base read
        // throughout a long function weighed less than a value read twice in
        // a few instructions, and lost the callee-saved register it had been
        // given (settle_call_spanning) to it, setProgram reloading it 52
        // times a draw.
        PReg best{};
        double best_cost = whole_life_cost_[v.id];
        auto consider = [&](PReg r) {
            if (hard_q[r.code] < p.end) return;
            if (whole_cost[r.code] < best_cost) { best = r; best_cost = whole_cost[r.code]; }
        };
        for (PReg r : hints) consider(r);
        for (PReg r : pool) consider(r);
        if (!best.is_valid()) {
            AllocPiece& w = pieces_[idx];
            w.spilled = true;
            w.reg = PReg{};
            slot_of(v);
            return;
        }
        for (uint32_t a : holders[best.code]) evict_from(a, p.start, unhandled);
        assign(idx, best);
        return;
    }

    // The register whose holders cost least to evict, each cost weighed by
    // the depth of the loop it is paid in: a reload where the holder is
    // needed again, and a store where it is split off (evict_from), unless
    // its slot already holds its value (a value defined once, before the
    // loop this is in: store elimination wrote it there). Among equals, the
    // one needed furthest away. Only a register whose holders are not needed
    // before this value's first use is a candidate.
    auto weight = [this](uint32_t pos) { return weight_at(pos); };
    // A move at a split opening a block runs on the edges into it: the
    // depth of entering the block.
    auto weight_split = [&](uint32_t q) {
        auto it = std::lower_bound(spans_.begin(), spans_.end(), q + 1,
            [](const BlockSpan& s, uint32_t v) { return s.start < v; });
        if (it != spans_.end() && it->start == q + 1) return level_weight(it->entry_level);
        return weight(q);
    };
    // The block this piece starts in; a piece split off at a block boundary
    // starts in the gap before the next block, and belongs to that one (the
    // gap itself reads as depth 0).
    uint32_t depth_here = 0;
    uint32_t loop_to = kNever; // the back edge of the loop it starts in
    {
        auto it = std::upper_bound(spans_.begin(), spans_.end(), p.start,
            [](uint32_t x, const BlockSpan& s) { return x < s.start; });
        const BlockSpan* s = nullptr;
        if (it != spans_.begin() && p.start <= (it - 1)->end) s = &*(it - 1);
        else if (it != spans_.end()) s = &*it;
        if (s != nullptr) {
            depth_here = s->depth;
            if (s->depth > 0) loop_to = s->loop_to;
        }
    }
    const uint32_t first = next_use(p, p.start, true);
    // The loop the value is next read in.
    const uint32_t depth_use = first == kNever ? depth_here : liveness_.get_loop_depth_at(first);
    double cost[32] = {};
    bool invariant_only[32];
    for (int r = 0; r < 32; ++r) {
        invariant_only[r] = !holders[r].empty();
        for (uint32_t a : holders[r]) {
            const AllocPiece& h = pieces_[a];
            if (unsplittable_[h.vreg().id]) {
                // Its whole life in the slot: its definition stores there
                // and each copy loads from there, or from nowhere when the
                // parameter shares the slot. Among more such values than
                // there are registers (a run of loads joined at a block,
                // each boxed for its parameter), that is two accesses at
                // most, where a value the scan would evict instead (the
                // address every one of those loads reads) is reloaded at
                // each of them.
                invariant_only[r] = false;
                for (const UsePosition& u : h.base->use_positions) cost[r] += weight(u.inst_id);
                continue;
            }
            const uint32_t again = needed_again(h, p.start);
            if (again != kNever) cost[r] += weight(again);
            const uint32_t def = def_pos_[h.vreg().id];
            const uint32_t def_depth = def == kNever ? kNever : liveness_.get_loop_depth_at(def);
            if (def_depth == kNever || def_depth >= depth_use) invariant_only[r] = false;
            if (def != kNever && def_depth < depth_here) continue;
            const uint32_t last = p.start == 0 ? kNever : last_use_at_or_before(h, p.start - 1);
            const uint32_t lo = std::max(h.start + 1, last == kNever ? 0u : last + 1);
            const uint32_t q = lo <= p.start ? split_position(lo, p.start) : kNever;
            double store = q == kNever ? weight(p.start) : weight_split(q);
            // A value the loop carries round its back edge (an accumulator,
            // a counter), split off before the loop, waits in its slot at the
            // loop header, so the back edge stores it every iteration: the
            // split's own store outside the loop is not what it costs.
            if (again != kNever && loop_to != kNever && piece_covers(h, loop_to)) {
                store = std::max(store, weight(again));
            }
            cost[r] += store;
        }
    }
    // A register whose holders are needed before this value's first use is
    // normally out of reach, except when every holder is invariant in the
    // loop this value lives in: an invariant waits in its slot for the price
    // of a load at each use (often folded into the instruction), while a
    // value the loop defines, left in its slot, pays a load at its use and a
    // store where it is defined, every iteration. So a loop-carried value
    // (an accumulator) takes an invariant's register when that is cheaper.
    double own_cost = 0;
    if (depth_use > 0 && first != kNever && !whole_only) {
        own_cost = weight(first);
        const uint32_t def = def_pos_[v.id];
        if (def == kNever || liveness_.get_loop_depth_at(def) >= depth_use) own_cost += weight(first);
    }
    PReg best{};
    uint32_t best_use = 0;
    double best_cost = 0;
    auto consider = [&](PReg r) {
        if (hard_q[r.code] <= p.start) return;
        if (use_q[r.code] < first && !(invariant_only[r.code] && cost[r.code] < own_cost)) return;
        if (!best.is_valid() || cost[r.code] < best_cost ||
            (cost[r.code] == best_cost && use_q[r.code] > best_use)) {
            best = r;
            best_use = use_q[r.code];
            best_cost = cost[r.code];
        }
    };
    for (PReg r : hints) consider(r);
    for (PReg r : pool) consider(r);
    if (first == kNever || !best.is_valid()) {
        spill_and_requeue(idx, p.start, unhandled);
        return;
    }
    // A value already in its slot (its piece before this one waits there,
    // and this one does not start by defining it) is read from the slot at
    // its next use when taking a register would pay back less than it
    // costs. Taking it, the holder is reloaded before its own next use (and
    // stored here, if dirty); not taking it, each read of this value before
    // then is a load. Each is weighed by the depth of the loop it runs in:
    // a counter of an outer loop, idle through an inner one, gives up its
    // register to a value the inner loop reads, and a value read once
    // stays in its slot over one the same loop needs. Each use gets its own
    // try, and a free register is always taken (try_allocate_free). An
    // invariant's register (best_use before first) was already weighed
    // against this value's whole per-iteration cost above.
    if (!whole_only && first > p.start && best_use >= first) {
        const auto& list = vreg_pieces_[v.id];
        const bool waits_in_slot = std::any_of(list.begin(), list.end(), [&](uint32_t i) {
            return i != idx && pieces_[i].to == p.from && pieces_[i].spilled;
        });
        const auto& uses = p.base->use_positions;
        auto it = std::lower_bound(uses.begin(), uses.end(), p.from,
            [](const UsePosition& u, uint32_t x) { return u.inst_id < x; });
        const bool starts_with_def = it != uses.end() && it->inst_id <= p.to && it->is_def;
        if (waits_in_slot && !starts_with_def) {
            // A value the loop redefines is also stored every iteration.
            double stay = own_cost > weight(first) ? own_cost - weight(first) : 0;
            bool fixed = false;
            for (; it != uses.end() && it->inst_id < best_use && it->inst_id <= p.to; ++it) {
                if (it->requires_reg && !it->is_def) stay += weight(it->inst_id);
                if (it->inst_id == first && it->fixed_reg.is_valid()) fixed = true;
            }
            if (!fixed && stay <= best_cost) {
                spill_and_requeue(idx, first, unhandled);
                return;
            }
        }
    }
    if (hard_q[best.code] < p.end) {
        // Blocked later on: hold the register up to there.
        const uint32_t q = hard_q[best.code] > first ? split_position(first + 1, hard_q[best.code]) : kNever;
        if (q == kNever || q <= p.start || q >= p.end) {
            spill_and_requeue(idx, p.start, unhandled);
            return;
        }
        push_unhandled(unhandled, split_piece(idx, q));
    }
    const AllocPiece assigned_piece = pieces_[idx];
    for (uint32_t a : holders[best.code]) {
        if (first_intersection(pieces_[a], assigned_piece) != kNever) evict_from(a, p.start, unhandled);
    }
    assign(idx, best);
}

// Values that live across calls, settled before the scan.
//
// One live across two or more calls of the hot path is not split: it lives
// in one place for its whole life, a callee-saved register or its slot (a GC
// reference its slot: no register holds one across a call that may
// collect). A call in a loop counts twice, as it runs each iteration, and a
// call in a cold block does not count: a value only such calls
// cross keeps a register on the hot path and leaves it on the cold one, and
// held in its slot for a cache miss's sake every receiver of a function was
// read from the frame at each use. Split, the scan gave
// such a value (a function-wide table address, a receiver read again after
// each call) a caller-saved register between each pair of calls and moved it
// back to its slot around each, and the moves on the edges between those
// pieces (a reload at a join, kept only until the next value evicted it) cost
// more than a load at each use: three_meshes ran about 0.8% fewer
// instructions a frame unsplit, three_skinned about 1.2%.
//
// One read all over such a function (the address of a table its sites
// index, held from its entry on) is worth a callee-saved register for its
// whole life, where the scan in start order gave those to whatever started
// first: the values whose reads (weighted by loop depth) pass
// kPreassignWeight take the callee-saved registers no instruction in their
// life blocks or pins, heaviest first, and keep them.
void LinearScanAllocator::settle_call_spanning(std::vector<uint32_t>& unhandled) {
    constexpr double kPreassignWeight = 64.0;
    constexpr uint32_t kManyCalls = 2;
    std::vector<uint32_t> calls;
    for (size_t i = 0; i < constrained_ids_[0].size(); ++i) {
        if (!constraint_words_[0][i].call) continue;
        const uint32_t at = constrained_ids_[0][i];
        auto sp = std::upper_bound(spans_.begin(), spans_.end(), at,
                                   [](uint32_t x, const BlockSpan& b) { return x < b.start; });
        if (sp != spans_.begin() && ((sp - 1)->block->cold || is_guard_exit((sp - 1)->block))) continue;
        calls.push_back(at);
        // One call in a loop is a call an iteration.
        if (liveness_.get_loop_depth_at(at) > 0) calls.push_back(at);
    }
    struct Cand {
        uint32_t idx;
        double weight;
    };
    std::vector<Cand> cands;
    for (uint32_t idx : unhandled) {
        const AllocPiece& p = pieces_[idx];
        const VReg v = p.vreg();
        const bool allow_fpr = cc_.target().is_aarch64() && v.is_xmm() && v.size <= 8;
        if ((!v.is_gpr() && !allow_fpr) || !p.base->spans_call) continue;
        uint32_t n = 0;
        for (const auto& sg : p.base->segments) {
            n += static_cast<uint32_t>(std::upper_bound(calls.begin(), calls.end(), sg.end) -
                                       std::lower_bound(calls.begin(), calls.end(), sg.start));
            if (n >= kManyCalls) break;
        }
        if (n >= kManyCalls) unsplittable_[v.id] = 1;
        // No register holds a GC reference across a call.
        if (v.is_gcref) continue;
        if (allow_fpr && n == 0) continue;
        double w = 0;
        bool fixed = false;
        for (const UsePosition& u : p.base->use_positions) {
            if (u.fixed_reg.is_valid()) fixed = true;
            // A guard's state reads the value wherever it is.
            if (!u.is_def && !u.requires_reg) continue;
            w += weight_at(u.inst_id);
        }
        if (fixed || w < kPreassignWeight) continue;
        cands.push_back(Cand{idx, w});
    }
    if (cands.empty()) return;
    std::sort(cands.begin(), cands.end(), [this](const Cand& a, const Cand& b) {
        if (a.weight != b.weight) return a.weight > b.weight;
        return pieces_[a.idx].seq < pieces_[b.idx].seq;
    });
    std::vector<uint32_t> taken;
    for (const Cand& c : cands) {
        const AllocPiece& p = pieces_[c.idx];
        uint32_t limits[32];
        reg_limits(p, limits);
        const auto& pool = p.vreg().is_gpr() ? available_gprs_ : available_xmms_;
        for (PReg r : pool) {
            if (!is_callee_saved(r) || limits[r.code] != kNever) continue;
            bool clash = false;
            for (uint32_t t : taken) {
                if (pieces_[t].reg == r && first_intersection(pieces_[t], p) != kNever) { clash = true; break; }
            }
            if (clash) continue;
            unsplittable_[p.vreg().id] = 1;
            assign(c.idx, r);
            taken.push_back(c.idx);
            break;
        }
    }
    if (taken.empty()) return;
    unhandled.erase(std::remove_if(unhandled.begin(), unhandled.end(), [&](uint32_t i) {
        return std::find(taken.begin(), taken.end(), i) != taken.end();
    }), unhandled.end());
    std::make_heap(unhandled.begin(), unhandled.end(), [this](uint32_t a, uint32_t b) {
        const AllocPiece& x = pieces_[a];
        const AllocPiece& y = pieces_[b];
        if (x.start != y.start) return x.start > y.start;
        if (x.end != y.end) return x.end > y.end;
        return x.seq > y.seq;
    });
}

void LinearScanAllocator::run_scan() {
    std::vector<uint32_t> unhandled;
    for (auto& interval : liveness_.intervals()) {
        if (!interval.vreg.is_valid() || interval.start_id > interval.end_id || interval.segments.empty()) continue;
        if (interval.vreg.id >= vreg_pieces_.size()) continue;
        const uint32_t idx = new_piece(&interval, 0, kNever);
        vreg_pieces_[interval.vreg.id].push_back(idx);
        push_unhandled(unhandled, idx);
    }
    settle_call_spanning(unhandled);
    auto later = [this](uint32_t a, uint32_t b) {
        const AllocPiece& x = pieces_[a];
        const AllocPiece& y = pieces_[b];
        if (x.start != y.start) return x.start > y.start;
        if (x.end != y.end) return x.end > y.end;
        return x.seq > y.seq;
    };
    scan_pos_ = 0;
    while (!unhandled.empty()) {
        std::pop_heap(unhandled.begin(), unhandled.end(), later);
        const uint32_t idx = unhandled.back();
        unhandled.pop_back();
        const uint32_t pos = pieces_[idx].start;
        if (pos < scan_pos_) {
            throw std::logic_error("register allocation: scan cursor moved backwards in " + fn_.name);
        }
        scan_pos_ = pos;
        advance_active_to(pos);
        const VReg v = pieces_[idx].vreg();
        // A GC reference that is not split and lives across a call stays in
        // its slot, where the stack map finds it.
        if (v.is_gcref && pieces_[idx].base->spans_call && unsplittable_[v.id]) {
            pieces_[idx].spilled = true;
            slot_of(v);
            continue;
        }
        if (!try_allocate_free(idx, unhandled)) allocate_blocked(idx, unhandled);
    }
}

} // namespace brass::codegen
