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
    const auto& uses = base->use_positions;
    tr.use_idx = static_cast<uint32_t>(
        std::lower_bound(uses.begin(), uses.end(), from,
                         [](const UsePosition& u, uint32_t v) { return u.inst_id < v; }) - uses.begin());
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
uint32_t LinearScanAllocator::needed_again_with_span(const AllocPiece& h, uint32_t pos,
                                                     const BlockSpan* span) const {
    const uint32_t u = next_use(h, pos, true);
    if (!span || span->depth == 0 || pos > span->loop_to) return u;
    if (u != kNever && u <= span->loop_to) return u;
    if (!piece_covers(h, span->loop_to)) return u;
    const auto& uses = h.base->use_positions;
    auto a = std::lower_bound(uses.begin(), uses.end(), span->loop_from,
        [](const UsePosition& x, uint32_t v) { return x.inst_id < v; });
    for (; a != uses.end() && a->inst_id < pos; ++a) {
        if (a->requires_reg) return span->loop_to;
    }
    return u;
}

uint32_t LinearScanAllocator::needed_again_tracked(uint32_t a_idx, uint32_t pos, const BlockSpan* span) {
    const AllocPiece& h = pieces_[a_idx];
    PieceTrack& tr = piece_track_[a_idx];
    const auto& uses = h.base->use_positions;
    if (tr.use_idx < uses.size() && uses[tr.use_idx].inst_id < pos) {
        auto it = uses.begin() + static_cast<std::ptrdiff_t>(tr.use_idx);
        if (uses.end() - it > 8) {
            it = std::lower_bound(it, uses.end(), pos,
                                  [](const UsePosition& x, uint32_t v) { return x.inst_id < v; });
        } else {
            while (it != uses.end() && it->inst_id < pos) ++it;
        }
        tr.use_idx = static_cast<uint32_t>(it - uses.begin());
    }
    while (tr.use_idx < uses.size() && uses[tr.use_idx].inst_id <= h.to && !uses[tr.use_idx].requires_reg) {
        ++tr.use_idx;
    }
    const uint32_t u = (tr.use_idx < uses.size() && uses[tr.use_idx].inst_id <= h.to) ? uses[tr.use_idx].inst_id : kNever;
    if (!span || span->depth == 0 || pos > span->loop_to) return u;
    if (u != kNever && u <= span->loop_to) return u;
    if (!piece_covers(h, span->loop_to)) return u;
    auto a = std::lower_bound(uses.begin(), uses.end(), span->loop_from,
        [](const UsePosition& x, uint32_t v) { return x.inst_id < v; });
    for (; a != uses.end() && a->inst_id < pos; ++a) {
        if (a->requires_reg) return span->loop_to;
    }
    return u;
}

uint32_t LinearScanAllocator::needed_again(const AllocPiece& h, uint32_t pos) const {
    const uint32_t si = span_at_or_before(pos);
    return needed_again_with_span(h, pos, si == kNever ? nullptr : &spans_[si]);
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

uint32_t LinearScanAllocator::first_intersection_tracked(uint32_t a_idx, const AllocPiece& b,
                                                         uint32_t b_seg_idx, uint32_t limit) const {
    const AllocPiece& a = pieces_[a_idx];
    const uint32_t lo_bound = std::max(a.start, b.start);
    const uint32_t hi_bound = std::min(std::min(a.end, b.end), limit);
    if (lo_bound >= hi_bound) return kNever;
    const auto& asegs = a.base->segments;
    const auto& bsegs = b.base->segments;
    if (asegs.size() == 1 && bsegs.size() == 1) {
        const uint32_t a1 = std::max(asegs[0].start, a.from), a2 = std::min(asegs[0].end, a.to);
        const uint32_t b1 = std::max(bsegs[0].start, b.from), b2 = std::min(bsegs[0].end, b.to);
        if (a1 < a2 && b1 < b2 && a1 < b2 && b1 < a2) {
            const uint32_t hit = std::max(a1, b1);
            return hit < limit ? hit : kNever;
        }
        return kNever;
    }
    auto adv = [](auto& it, auto end, uint32_t pos) {
        if (it == end || it->end > pos) return;
        if (end - it > 8) it = std::lower_bound(it, end, pos, [](const LiveRangeSegment& s, uint32_t v) { return s.end <= v; });
        else while (it != end && it->end <= pos) ++it;
    };
    auto ait = asegs.begin() + std::min<size_t>(piece_track_[a_idx].seg_idx, asegs.size());
    auto bit = bsegs.begin() + std::min<size_t>(b_seg_idx, bsegs.size());
    adv(ait, asegs.end(), lo_bound);
    adv(bit, bsegs.end(), lo_bound);
    while (ait != asegs.end() && ait->start <= a.to && bit != bsegs.end() && bit->start <= b.to) {
        const uint32_t x1 = std::max(ait->start, a.from), y1 = std::max(bit->start, b.from);
        if (x1 >= hi_bound || y1 >= hi_bound) return kNever;
        const uint32_t x2 = std::min(ait->end, a.to), y2 = std::min(bit->end, b.to);
        if (x1 < y2 && y1 < x2) {
            const uint32_t hit = std::max(x1, y1);
            return hit < limit ? hit : kNever;
        }
        if (x2 <= y1) { if (ait->end > y1) return kNever; adv(ait, asegs.end(), y1); }
        else { if (bit->end > x1) return kNever; adv(bit, bsegs.end(), x1); }
    }
    return kNever;
}

uint32_t LinearScanAllocator::own_fixed_regs(const AllocPiece& p, uint32_t pos) const {
    const VReg v = p.vreg();
    uint32_t own = 0;
    if (p.base->has_fixed_use) {
        const auto& uses = p.base->use_positions;
        auto it = std::lower_bound(uses.begin(), uses.end(), pos,
            [](const UsePosition& u, uint32_t x) { return u.inst_id < x; });
        for (; it != uses.end() && it->inst_id == pos; ++it) {
            if (it->fixed_reg.is_valid() && it->fixed_reg.reg_class == v.reg_class && it->fixed_reg.code < 32)
                own |= (1u << it->fixed_reg.code);
        }
    }
    if (v.id < has_preg_hint_.size() && has_preg_hint_[v.id]) {
        const uint64_t key = (static_cast<uint64_t>(v.id) << 32) | pos;
        auto h = std::lower_bound(vreg_at_preg_hints_.begin(), vreg_at_preg_hints_.end(), key,
                                  [](const auto& e, uint64_t k) { return e.first < k; });
        for (; h != vreg_at_preg_hints_.end() && h->first == key; ++h) {
            if (h->second.is_valid() && h->second.reg_class == v.reg_class && h->second.code < 32)
                own |= (1u << h->second.code);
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
    const uint32_t pool_mask = pool_mask_[cls];
    for (int r = 0; r < 32; ++r) out[r] = kNever;
    const uint32_t blocked = always_blocked(p) & pool_mask;
    for (uint32_t m = blocked; m; m &= m - 1) out[std::countr_zero(m)] = 0;
    uint32_t remaining = pool_mask & ~blocked;

    const auto& ids = constrained_ids_[cls];
    const auto& words = constraint_words_[cls];
    if (ids.empty()) return;
    const size_t cur = constrained_cursor_[cls];
    for (SegCursor s(p); s.valid() && remaining; s.next()) {
        const size_t base = (cur < ids.size() && s.lo() >= ids[cur]) ? cur : 0;
        if (base == cur && s.hi() < ids[cur]) continue;
        size_t i = static_cast<size_t>(std::lower_bound(ids.begin() + base, ids.end(), s.lo()) - ids.begin());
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
    const uint32_t p0 = span_at_or_before(lo);
    const uint32_t p1 = span_at_or_before(hi + 1);
    const size_t a = p0 == kNever ? 0u : static_cast<size_t>(p0) + 1;
    const size_t b = p1 == kNever ? 0u : static_cast<size_t>(p1) + 1;
    if (a < b) {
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
    if (!no_split_windows_.empty()) {
        auto w = std::upper_bound(no_split_windows_.begin(), no_split_windows_.end(), best,
            [](uint32_t v, const std::pair<uint32_t, uint32_t>& x) { return v < x.first; });
        if (w != no_split_windows_.begin() && best < (w - 1)->second) {
            const uint32_t q = (w - 1)->first - 1;
            return q >= lo ? q : kNever;
        }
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

bool LinearScanAllocator::try_allocate_free(uint32_t idx, std::vector<uint32_t>& unhandled,
                                            uint32_t (&hard_q)[32], HintRegs& hints) {
    const AllocPiece p = pieces_[idx];
    const uint32_t p_seg_idx = piece_track_[idx].seg_idx;
    const VReg v = p.vreg();
    const auto& pool = v.is_gpr() ? available_gprs_ : available_xmms_;

    reg_limits(p, hard_q);
    for (uint32_t& m : hard_q) m = limit_before(m);
    const int cls = class_index(v.reg_class);
    uint32_t max_q[32];
    uint32_t computed = 0;
    auto get_max_q = [&](uint8_t rc) -> uint32_t {
        if (rc >= 32) return 0;
        const uint32_t bit = 1u << rc;
        if (computed & bit) return max_q[rc];
        computed |= bit;
        uint32_t cap = hard_q[rc];
        if (p.start < cap) {
            if (covering_reg_[cls][rc] != kNever) {
                if (p.start < p.end) cap = p.start;
            } else {
                for (uint32_t a : inactive_reg_[cls][rc]) {
                    const uint32_t np = piece_track_[a].next_pos;
                    if (np >= cap || np >= p.end) continue;
                    const uint32_t c = first_intersection_tracked(a, p, p_seg_idx, cap);
                    if (c != kNever && c < cap) {
                        cap = c;
                        if (p.start >= cap) break;
                    }
                }
            }
        }
        return max_q[rc] = cap;
    };

    hints = hint_regs(p);
    for (PReg r : hints) {
        if (get_max_q(r.code) >= p.end) { assign(idx, r); return true; }
    }
    for (PReg r : alloc_order_[cls]) {
        if (get_max_q(r.code) >= p.end) { assign(idx, r); return true; }
    }
    if (unsplittable_[v.id]) return false;

    PReg best{};
    uint32_t best_q = 0;
    const uint32_t u = next_use(p, p.start, true);
    for (PReg r : hints) {
        const uint32_t q = get_max_q(r.code);
        if (q > best_q) { best = r; best_q = q; }
    }
    if (u == kNever || best_q <= u) {
        for (PReg r : pool) {
            const uint32_t q = get_max_q(r.code);
            if (q > best_q) { best = r; best_q = q; }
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

void LinearScanAllocator::allocate_blocked(uint32_t idx, std::vector<uint32_t>& unhandled,
                                           uint32_t (&hard_q)[32], const HintRegs& hints) {
    const AllocPiece p = pieces_[idx];
    const uint32_t p_seg_idx = piece_track_[idx].seg_idx;
    const VReg v = p.vreg();
    const auto& pool = v.is_gpr() ? available_gprs_ : available_xmms_;
    const bool whole_only = unsplittable_[v.id] != 0;

    auto weight = [this](uint32_t pos) { return weight_at(pos); };
    const uint32_t start_si = span_at_or_before(p.start);
    const BlockSpan* start_span = start_si == kNever ? nullptr : &spans_[start_si];
    uint32_t depth_here = 0;
    uint32_t loop_to = kNever;
    if (!whole_only) {
        const BlockSpan* s = nullptr;
        if (start_span && p.start <= start_span->end) s = start_span;
        else if (start_si == kNever && !spans_.empty()) s = &spans_[0];
        else if (start_si != kNever && start_si + 1 < spans_.size()) s = &spans_[start_si + 1];
        if (s != nullptr) {
            depth_here = s->depth;
            if (s->depth > 0) loop_to = s->loop_to;
        }
    }
    const uint32_t first = whole_only ? kNever : next_use(p, p.start, true);
    if (!whole_only && first == kNever) {
        spill_and_requeue(idx, p.start, unhandled);
        return;
    }
    const uint32_t depth_use = (whole_only || first == kNever) ? depth_here : liveness_.get_loop_depth_at(first);
    double own_cost = 0;
    if (!whole_only && depth_use > 0) {
        own_cost = weight(first);
        const uint32_t def = def_pos_[v.id];
        if (def == kNever || liveness_.get_loop_depth_at(def) >= depth_use) own_cost += weight(first);
    }

    uint32_t use_q[32];
    std::copy(hard_q, hard_q + 32, use_q);
    double whole_cost[32] = {};
    const int cls = class_index(v.reg_class);
    auto check_holder = [&](uint32_t a, uint8_t r) {
        const AllocPiece& other = pieces_[a];
        const uint32_t c = first_intersection_tracked(a, p, p_seg_idx);
        if (c == kNever) return;
        if (unsplittable_[other.vreg().id]) {
            if (whole_only) {
                whole_cost[r] += whole_life_cost_[other.vreg().id];
                holders_buf_[r].push_back({a, kNever});
            } else if (only_copied_[other.vreg().id]) {
                holders_buf_[r].push_back({a, kNever});
            } else {
                hard_q[r] = std::min(hard_q[r], c);
                use_q[r] = std::min(use_q[r], c);
            }
        } else {
            const uint32_t again = whole_only ? kNever : needed_again_tracked(a, p.start, start_span);
            holders_buf_[r].push_back({a, again});
            use_q[r] = std::min(use_q[r], again);
        }
    };
    for (PReg r : pool) {
        const uint8_t rc = r.code;
        if (rc >= 32) continue;
        holders_buf_[rc].clear();
        if (whole_only ? (hard_q[rc] < p.end) : (hard_q[rc] <= p.start)) continue;
        const uint32_t cov = covering_reg_[cls][rc];
        if (cov != kNever) check_holder(cov, rc);
        if (!whole_only && (hard_q[rc] <= p.start || (depth_use == 0 && use_q[rc] < first))) continue;
        for (uint32_t a : inactive_reg_[cls][rc]) {
            if (!whole_only && (hard_q[rc] <= p.start || (depth_use == 0 && use_q[rc] < first))) break;
            if (piece_track_[a].next_pos >= p.end) continue;
            check_holder(a, rc);
        }
    }

    if (whole_only) {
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
            return;
        }
        for (const HolderInfo& he : holders_buf_[best.code]) evict_from(he.idx, p.start, unhandled);
        assign(idx, best);
        return;
    }

    auto weight_split = [&](uint32_t q) {
        const uint32_t si = span_at_or_before(q + 1);
        if (si != kNever && spans_[si].start == q + 1) return level_weight(spans_[si].entry_level);
        return weight(q);
    };
    double cost[32] = {};
    bool invariant_only[32] = {};
    for (PReg pr : pool) {
        const int r = pr.code;
        if (r >= 32 || hard_q[r] <= p.start) continue;
        if (use_q[r] < first && depth_use == 0) continue;
        const auto& hlist = holders_buf_[r];
        invariant_only[r] = !hlist.empty();
        for (const HolderInfo& he : hlist) {
            if (use_q[r] < first && (!invariant_only[r] || cost[r] >= own_cost)) break;
            const AllocPiece& h = pieces_[he.idx];
            if (unsplittable_[h.vreg().id]) {
                invariant_only[r] = false;
                for (const UsePosition& u : h.base->use_positions) cost[r] += weight(u.inst_id);
                continue;
            }
            const uint32_t again = he.again;
            if (again != kNever) cost[r] += weight(again);
            const uint32_t def = def_pos_[h.vreg().id];
            const uint32_t def_depth = def == kNever ? kNever : liveness_.get_loop_depth_at(def);
            if (def_depth == kNever || def_depth >= depth_use) invariant_only[r] = false;
            if (def != kNever && def_depth < depth_here) continue;
            const uint32_t last = p.start == 0 ? kNever : last_use_at_or_before(h, p.start - 1);
            const uint32_t lo = std::max(h.start + 1, last == kNever ? 0u : last + 1);
            const uint32_t q = lo <= p.start ? split_position(lo, p.start) : kNever;
            double store = q == kNever ? weight(p.start) : weight_split(q);
            if (again != kNever && loop_to != kNever && piece_covers(h, loop_to)) {
                store = std::max(store, weight(again));
            }
            cost[r] += store;
        }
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
    if (first > p.start && best_use >= first) {
        const auto& list = vreg_pieces_[v.id];
        const bool waits_in_slot = std::any_of(list.begin(), list.end(), [&](uint32_t i) {
            return i != idx && pieces_[i].to == p.from && pieces_[i].spilled;
        });
        const auto& uses = p.base->use_positions;
        auto it = std::lower_bound(uses.begin(), uses.end(), p.from,
            [](const UsePosition& u, uint32_t x) { return u.inst_id < x; });
        const bool starts_with_def = it != uses.end() && it->inst_id <= p.to && it->is_def;
        if (waits_in_slot && !starts_with_def) {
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
        const uint32_t q = hard_q[best.code] > first ? split_position(first + 1, hard_q[best.code]) : kNever;
        if (q == kNever || q <= p.start || q >= p.end) {
            spill_and_requeue(idx, p.start, unhandled);
            return;
        }
        push_unhandled(unhandled, split_piece(idx, q));
    }
    const AllocPiece assigned_piece = pieces_[idx];
    for (const HolderInfo& he : holders_buf_[best.code]) {
        if (first_intersection(pieces_[he.idx], assigned_piece) != kNever) evict_from(he.idx, p.start, unhandled);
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
        const uint32_t si = span_at_or_before(at);
        if (si != kNever && (spans_[si].block->cold || is_guard_exit(spans_[si].block))) continue;
        calls.push_back(at);
        // One call in a loop is a call an iteration.
        if (liveness_.get_loop_depth_at(at) > 0) calls.push_back(at);
    }
    uint32_t max_span_level = 0;
    for (const BlockSpan& s : spans_) max_span_level = std::max(max_span_level, s.level);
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
        double w = 0;
        bool fixed = false;
        uint32_t use_level = 0;
        for (const UsePosition& u : p.base->use_positions) {
            if (u.fixed_reg.is_valid()) fixed = true;
            // A guard's state reads the value wherever it is.
            if (!u.is_def && !u.requires_reg) continue;
            w += weight_at(u.inst_id);
            const uint32_t si = span_at_or_before(u.inst_id);
            if (si != kNever) use_level = std::max(use_level, spans_[si].level);
        }
        // One that lives through a loop hotter than any place it is read (an
        // outer loop's counter, a function-wide address, across an inner
        // loop) is left to the scan, which can split it around that loop:
        // held whole, it kept its register through the inner loop from the
        // values that loop reads, and they were stored and reloaded each
        // iteration.
        bool idle_in_hotter = false;
        if (max_span_level > use_level) {
            auto it = std::lower_bound(spans_.begin(), spans_.end(), p.start,
                [](const BlockSpan& s, uint32_t pos) { return s.start < pos; });
            for (; it != spans_.end() && it->start <= p.end; ++it) {
                if (it->level > use_level && piece_covers(p, it->start)) { idle_in_hotter = true; break; }
            }
        }
        // A GC reference stays whole across its calls: its slot is where a
        // collection finds it.
        if (n >= kManyCalls && (v.is_gcref || !idle_in_hotter)) unsplittable_[v.id] = 1;
        // No register holds a GC reference across a call.
        if (v.is_gcref) continue;
        if (allow_fpr && n == 0) continue;
        if (fixed || w < kPreassignWeight || idle_in_hotter) continue;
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
    std::vector<uint8_t> is_taken(pieces_.size(), 0);
    for (uint32_t t : taken) is_taken[t] = 1;
    unhandled.erase(std::remove_if(unhandled.begin(), unhandled.end(), [&](uint32_t i) {
        return is_taken[i] != 0;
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
    constrained_cursor_[0] = constrained_cursor_[1] = 0;
    while (!unhandled.empty()) {
        std::pop_heap(unhandled.begin(), unhandled.end(), later);
        const uint32_t idx = unhandled.back();
        unhandled.pop_back();
        const uint32_t pos = pieces_[idx].start;
        if (pos < scan_pos_) {
            throw std::logic_error("register allocation: scan cursor moved backwards in " + fn_.name);
        }
        scan_pos_ = pos;
        for (int c = 0; c < 2; ++c) {
            const auto& ids = constrained_ids_[c];
            size_t& cur = constrained_cursor_[c];
            while (cur < ids.size() && ids[cur] < pos) ++cur;
        }
        advance_active_to(pos);
        const VReg v = pieces_[idx].vreg();
        // A GC reference that is not split and lives across a call stays in
        // its slot, where the stack map finds it.
        if (v.is_gcref && pieces_[idx].base->spans_call && unsplittable_[v.id]) {
            pieces_[idx].spilled = true;
            continue;
        }
        uint32_t hard_q[32];
        HintRegs hints;
        if (!try_allocate_free(idx, unhandled, hard_q, hints)) {
            allocate_blocked(idx, unhandled, hard_q, hints);
        }
    }
}

} // namespace brass::codegen
