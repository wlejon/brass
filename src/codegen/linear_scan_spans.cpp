#include <brass/codegen/linear_scan.hpp>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace brass::codegen {

namespace {
constexpr uint32_t kMaxDenseSpanPos = 1u << 22;
} // namespace

uint32_t LinearScanAllocator::level_at_slow(uint32_t pos) const {
    if (spans_.empty()) return kHotLevel;
    auto it = std::upper_bound(spans_.begin(), spans_.end(), pos,
                               [](uint32_t v, const BlockSpan& s) { return v < s.start; });
    if (it == spans_.begin()) return it->level;
    const BlockSpan& s = *(it - 1);
    if (pos <= s.end || it == spans_.end()) return s.level;
    return it->level;
}

uint32_t LinearScanAllocator::span_at_or_before_slow(uint32_t pos) const {
    if (spans_.empty()) return UINT32_MAX;
    auto it = std::upper_bound(spans_.begin(), spans_.end(), pos,
                               [](uint32_t v, const BlockSpan& s) { return v < s.start; });
    if (it == spans_.begin()) return UINT32_MAX;
    return static_cast<uint32_t>((it - spans_.begin()) - 1);
}

// Blocks by position, each with the loop depth at which a move placed where
// it begins runs: its own depth, or its layout predecessor's when that is
// shallower (the edge into a loop header from its preheader), a
// range-minimum table over it for choosing split positions, and dense O(1)
// position lookup tables for level_at and span_at_or_before.
void LinearScanAllocator::build_block_spans() {
    spans_.clear();
    depth_rmq_.clear();
    level_by_pos_.clear();
    span_before_pos_.clear();
    uint32_t prev_depth = 0;
    for (const auto& block : fn_.blocks) {
        if (block->instructions.empty()) continue;
        const BlockLiveness& bl = liveness_.block_liveness(block.get());
        BlockSpan s;
        s.block = block.get();
        s.start = bl.start_id;
        s.end = bl.end_id;
        s.depth = block->loop_depth;
        s.entry_depth = spans_.empty() ? s.depth : std::min(s.depth, prev_depth);
        prev_depth = s.depth;
        const uint32_t hot = (block->cold || is_guard_exit(block.get())) ? 0u : kHotLevel;
        s.level = s.depth + hot;
        s.entry_level = s.entry_depth + hot;
        spans_.push_back(s);
    }
    const size_t n = spans_.size();
    if (n == 0) return;

    if (n == 1) {
        spans_[0].loop_from = spans_[0].start;
        spans_[0].loop_to = spans_[0].end;
        ScratchVector<uint32_t> base;
        base.push_back(0);
        depth_rmq_.push_back(std::move(base));
        return;
    }

    // Each block's run at its depth or deeper: bounded by the nearest
    // shallower block on each side (a monotonic stack each way).
    {
        ScratchVector<uint32_t> stack;
        stack.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            while (!stack.empty() && spans_[stack.back()].depth >= spans_[i].depth) stack.pop_back();
            spans_[i].loop_from = stack.empty() ? spans_[0].start : spans_[stack.back() + 1].start;
            stack.push_back(static_cast<uint32_t>(i));
        }
        stack.clear();
        for (size_t i = n; i-- > 0;) {
            while (!stack.empty() && spans_[stack.back()].depth >= spans_[i].depth) stack.pop_back();
            spans_[i].loop_to = stack.empty() ? spans_[n - 1].end : spans_[stack.back() - 1].end;
            stack.push_back(static_cast<uint32_t>(i));
        }
    }

    ScratchVector<uint32_t> base(n);
    for (size_t i = 0; i < n; ++i) base[i] = static_cast<uint32_t>(i);
    depth_rmq_.push_back(std::move(base));
    auto better = [this](uint32_t a, uint32_t b) {
        // Least level; the later block among equals.
        if (spans_[a].entry_level != spans_[b].entry_level) {
            return spans_[a].entry_level < spans_[b].entry_level ? a : b;
        }
        return std::max(a, b);
    };
    for (size_t span = 2; span <= n; span *= 2) {
        const ScratchVector<uint32_t>& prev = depth_rmq_.back();
        ScratchVector<uint32_t> level(n - span + 1);
        for (size_t i = 0; i < level.size(); ++i) level[i] = better(prev[i], prev[i + span / 2]);
        depth_rmq_.push_back(std::move(level));
    }

    const uint32_t max_end = spans_.back().end;
    if (max_end <= kMaxDenseSpanPos) {
        level_by_pos_.resize(static_cast<size_t>(max_end) + 1);
        span_before_pos_.resize(static_cast<size_t>(max_end) + 2);

        const uint32_t first_start = spans_[0].start;
        if (first_start > 0) {
            const uint32_t cap_l = std::min<uint32_t>(first_start, max_end + 1);
            std::fill(level_by_pos_.begin(), level_by_pos_.begin() + cap_l, spans_[0].level);
            const uint32_t cap_s = std::min<uint32_t>(first_start, max_end + 2);
            std::fill(span_before_pos_.begin(), span_before_pos_.begin() + cap_s, UINT32_MAX);
        }
        for (size_t i = 0; i < n; ++i) {
            const BlockSpan& s = spans_[i];
            const uint32_t end_excl = std::min<uint32_t>(s.end + 1, max_end + 1);
            if (s.start < end_excl) {
                std::fill(level_by_pos_.begin() + s.start, level_by_pos_.begin() + end_excl, s.level);
            }
            if (i + 1 < n) {
                const uint32_t next_start = std::min<uint32_t>(spans_[i + 1].start, max_end + 1);
                if (end_excl < next_start) {
                    std::fill(level_by_pos_.begin() + end_excl, level_by_pos_.begin() + next_start,
                              spans_[i + 1].level);
                }
            }
            const uint32_t span_next = (i + 1 < n) ? spans_[i + 1].start : (max_end + 2);
            const uint32_t span_end = std::min<uint32_t>(span_next, max_end + 2);
            if (s.start < span_end) {
                std::fill(span_before_pos_.begin() + s.start, span_before_pos_.begin() + span_end,
                          static_cast<uint32_t>(i));
            }
        }
    }
}

} // namespace brass::codegen
