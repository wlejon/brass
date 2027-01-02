#pragma once

#include <brass/core/scratch_alloc.hpp>

#include <brass/codegen/lir.hpp>
#include <brass/codegen/live_range.hpp>
#include <brass/target/calling_conv.hpp>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <cstdint>

namespace brass::codegen {

struct InstConstraints {
    uint32_t clobbered_gprs = 0;
    uint32_t clobbered_xmms = 0;
    uint32_t pinned_gprs = 0;
    uint32_t pinned_xmms = 0;
    constexpr bool empty() const noexcept {
        return (clobbered_gprs | clobbered_xmms | pinned_gprs | pinned_xmms) == 0;
    }
    InstConstraints& operator|=(const InstConstraints& o) noexcept {
        clobbered_gprs |= o.clobbered_gprs;
        clobbered_xmms |= o.clobbered_xmms;
        pinned_gprs |= o.pinned_gprs;
        pinned_xmms |= o.pinned_xmms;
        return *this;
    }
    constexpr InstConstraints operator|(const InstConstraints& o) const noexcept {
        return InstConstraints{
            clobbered_gprs | o.clobbered_gprs,
            clobbered_xmms | o.clobbered_xmms,
            pinned_gprs | o.pinned_gprs,
            pinned_xmms | o.pinned_xmms
        };
    }
};

// The allocator splits live intervals (Wimmer & Mössenböck, "Optimized
// Interval Splitting in a Linear Scan Register Allocator"): a value lives in
// a register where one is free for it and in its spill slot elsewhere, so a
// hot loop keeps its own values in registers while a value it does not use
// waits in memory, instead of one location for the value's whole life.
//
// An interval is cut into pieces, each a window [from, to] of instruction
// positions over the liveness interval, with one location each. Instructions
// sit at even positions; a piece ends and the next begins at an odd one, the
// point between two instructions where the move from one location to the
// other goes. A piece that ends at a block boundary is joined to the next by
// moves on the control-flow edges instead (linear_scan_resolve.cpp).
struct AllocPiece {
    const LiveInterval* base = nullptr;
    uint32_t from = 0;          // window, inclusive
    uint32_t to = UINT32_MAX;   // window, inclusive
    uint32_t start = 0;         // first position live inside the window
    uint32_t end = 0;           // last position live inside the window
    PReg reg;                   // or spilled
    bool spilled = false;
    uint32_t seq = 0;           // creation order, a deterministic tie-break
    VReg vreg() const noexcept { return base->vreg; }
};

class LinearScanAllocator {
public:
    LinearScanAllocator(
        LirFunction& fn,
        LivenessAnalysis& liveness,
        const CallingConvention& cc
    );

    void allocate();

    uint32_t used_callee_saved_gprs() const noexcept { return used_callee_gprs_; }
    uint32_t used_callee_saved_xmms() const noexcept { return used_callee_xmms_; }
    size_t num_spill_slots() const noexcept { return next_spill_slot_; }

    // Where `v` lives at instruction position `id` (the piece covering it):
    // a register operand, a spill slot operand, or none when v is not live.
    LirOperand location_at(VReg v, uint32_t id, uint8_t size) const;

private:
    LirFunction& fn_;
    LivenessAnalysis& liveness_;
    CallingConvention cc_;

    std::vector<PReg> available_gprs_;
    std::vector<PReg> available_xmms_;
    uint32_t pool_mask_[2] = {0, 0};
    std::vector<PReg> alloc_order_[2];

    uint32_t used_callee_gprs_ = 0;
    uint32_t used_callee_xmms_ = 0;
    size_t next_spill_slot_ = 0;

    struct CoalesceHint {
        VReg partner;
        uint32_t max_copy_level = 0;
        bool is_copy = false;
    };
    ScratchVector<ScratchVector<CoalesceHint>> coalesce_hints_;
    // Weak coalesce hints (e.g., LEA index operand) considered after copy/base hints.
    ScratchVector<ScratchVector<VReg>> coalesce_weak_hints_;
    // Per unordered pair of values, the positions of the copies between them
    // (a Mov or a ParallelCopy entry), which slot_of lets them meet at.
    ScratchMap<uint64_t, std::vector<uint32_t>> copy_positions_;
    static uint64_t copy_key(uint32_t a, uint32_t b) noexcept {
        return a < b ? (uint64_t{a} << 32) | b : (uint64_t{b} << 32) | a;
    }
    ScratchVector<ScratchVector<PReg>> fixed_preg_hints_;
    ScratchVector<std::pair<uint64_t, PReg>> vreg_at_preg_hints_;
    ScratchVector<uint8_t> has_preg_hint_;

    // Per register class, the instructions that can block a register for a
    // value live across them, in id order: `clob` are clobbers, registers
    // held between a write and a read (compute_held_pregs) and the
    // caller-saved registers at every call and safepoint; `pin` are
    // physical-register operands and fixed constraints, which a value whose
    // own fixed position it is may take; `call` is every register at a call,
    // for a vector no callee-saved register holds in full. constraint_or_
    // [class][wide] is a sparse table over clob | pin (| call when wide):
    // level k, index i holds the OR of [i, i + 2^k), so the first
    // instruction blocking a set of registers in a range is a descent, not a
    // walk.
    struct ConstraintWord {
        uint32_t clob = 0;
        uint32_t pin = 0;
        uint32_t call = 0;
        // Every register at a GC point (a call that may collect, a
        // safepoint): none holds a GC reference across one.
        uint32_t gc = 0;
    };
    ScratchVector<uint32_t> constrained_ids_[2];
    ScratchVector<ConstraintWord> constraint_words_[2];
    ScratchVector<ScratchVector<uint32_t>> constraint_or_[2][2];
    // Guard exit block id -> the one Jcc position entering it (the place its
    // GuardExit reads its state from).
    ScratchMap<uint32_t, uint32_t> guard_exit_at_;

    // Pieces, and per vreg id the indices of its pieces in window order.
    ScratchVector<AllocPiece> pieces_;
    ScratchVector<ScratchVector<uint32_t>> vreg_pieces_;
    ScratchVector<int32_t> vreg_slot_;
    // The values each shareable slot has been given so far (slot_of).
    struct SlotOwners {
        int32_t slot = -1;
        bool is_gcref = false;
        bool is_gpr = false;
        uint8_t size = 0;
        std::vector<uint32_t> vregs;
    };
    std::vector<SlotOwners> shared_slots_;
    struct AllocatedSlot {
        int32_t slot = -1;
        uint8_t words = 1;
        bool is_gcref = false;
    };
    std::vector<AllocatedSlot> allocated_slots_;
    // Values that keep one location for their whole life: GC references
    // (stack maps name one place per value), values live into a block
    // entered other than by an ordinary branch (a landing pad, a resume
    // point, an edge no move can be placed on), and values live across two
    // or more calls (settle_call_spanning).
    ScratchVector<uint8_t> unsplittable_;
    ScratchVector<uint8_t> is_mem_index_;
    // Per vreg, its one definition's position (UINT32_MAX: several or none).
    ScratchVector<uint32_t> def_pos_;
    // Per vreg, whether every read of it is a parallel copy's (a block
    // argument) or one that takes no register (a guard exit's state): a
    // value only on its way into a block parameter, which waits in its slot
    // for that copy at no cost to anything that reads it.
    ScratchVector<uint8_t> only_copied_;
    // Per vreg, what keeping it in its slot for its whole life costs: each
    // definition and each read that needs a register, at 8^loop depth.
    ScratchVector<double> whole_life_cost_;
    struct PieceTrack {
        uint32_t seg_idx = 0;
        uint32_t use_idx = 0;
        uint32_t next_pos = UINT32_MAX;
        uint32_t inactive_pos = UINT32_MAX;
        uint32_t gen = 0;
        uint8_t where = 0;  // 0 = none, 1 = covering, 2 = inactive
    };
    struct RegEvent {
        uint32_t pos = 0;
        uint32_t idx = 0;
        uint32_t gen = 0;
        bool operator>(const RegEvent& o) const { return pos > o.pos; }
    };
    ScratchVector<PieceTrack> piece_track_;
    uint32_t covering_reg_[2][32]{};
    ScratchVector<uint32_t> inactive_reg_[2][32];
    ScratchVector<RegEvent> reg_events_;
    uint32_t next_seq_ = 0;
    uint32_t scan_pos_ = 0;
    size_t constrained_cursor_[2] = {0, 0};

    struct BlockSpan {
        const LirBlock* block = nullptr;
        uint32_t start = 0;
        uint32_t end = 0;
        uint32_t depth = 0;      // loop depth of the block
        uint32_t entry_depth = 0; // loop depth of entering it in layout order
        // How often the block runs, as a power of 8 over a cold block
        // outside loops: its loop depth, plus kHotLevel unless it is cold
        // (an off-path arm, a miss, a guard's exit). entry_level is the
        // same for a move placed where the block begins (entry_depth).
        uint32_t level = 0;
        uint32_t entry_level = 0;
        // The run of blocks around it at its depth or deeper, first start
        // and last end: its innermost loop, the layout keeping loops
        // contiguous (LirFunction::sort_blocks_rpo).
        uint32_t loop_from = 0;
        uint32_t loop_to = 0;
    };
    ScratchVector<BlockSpan> spans_;   // non-empty blocks, by start position
    ScratchVector<uint32_t> level_by_pos_;
    ScratchVector<uint32_t> span_before_pos_;
    // A cold block runs 8^kHotLevel times less often than a hot one of its
    // loop depth.
    static constexpr uint32_t kHotLevel = 2;
    // The level (BlockSpan::level) of the block holding position `pos`, or
    // of the next block when pos lies between two.
    uint32_t level_at_slow(uint32_t pos) const;
    uint32_t span_at_or_before_slow(uint32_t pos) const;
    uint32_t level_at(uint32_t pos) const {
        if (spans_.size() == 1) return spans_[0].level;
        if (pos < level_by_pos_.size()) return level_by_pos_[pos];
        return level_at_slow(pos);
    }
    uint32_t span_at_or_before(uint32_t pos) const {
        if (spans_.size() == 1) return pos < spans_[0].start ? UINT32_MAX : 0u;
        if (pos < span_before_pos_.size()) return span_before_pos_[pos];
        return span_at_or_before_slow(pos);
    }
    // The relative frequency of a level: 1 for hot code outside loops.
    static double level_weight(uint32_t level) {
        return static_cast<double>(uint64_t{1} << (3 * std::min<uint32_t>(level, 8))) /
               static_cast<double>(uint64_t{1} << (3 * kHotLevel));
    }
    double weight_at(uint32_t pos) const { return level_weight(level_at(pos)); }
    // Range-minimum over spans_[i].entry_level: level k, index i holds the
    // index in [i, i + 2^k) of the least level, the last one among equals.
    ScratchVector<ScratchVector<uint32_t>> depth_rmq_;

    void init_register_pools();
    void build_coalesce_hints();
    void build_constraint_index();
    void build_block_spans();
    struct HolderInfo {
        uint32_t idx;
        uint32_t again;
    };
    ScratchVector<HolderInfo> holders_buf_[32];
    struct RankedHint {
        uint32_t tier;
        uint32_t level;
        PReg reg;
    };
    mutable ScratchVector<RankedHint> ranked_hints_buf_;
    // A piece's preferred registers, in order of preference, each once. Held
    // inline: one is built for every piece the scan takes.
    struct HintRegs {
        PReg regs[32];
        uint32_t count = 0;
        const PReg* begin() const { return regs; }
        const PReg* end() const { return regs + count; }
    };
    uint32_t needed_again(const AllocPiece& holder, uint32_t pos) const;
    uint32_t needed_again_with_span(const AllocPiece& holder, uint32_t pos, const BlockSpan* span) const;
    uint32_t needed_again_tracked(uint32_t a_idx, uint32_t pos, const BlockSpan* span);
    void compute_held_pregs(const LirBlock& block, std::vector<InstConstraints>& out) const;
    // True for a vector value that no callee-saved register holds in full:
    // AAPCS64 preserves only the low 64 bits of V8..V15, Win64 only the low
    // 128 bits of XMM6..XMM15. Such a value is spilled across a call.
    bool fpr_wider_than_callee_saved(const VReg& vreg) const;
    bool is_callee_saved(PReg reg) const;
    void mark_callee_saved(PReg reg);
    int32_t allocate_spill_slot(bool is_gcref, uint8_t size);
    int32_t allocate_spill_slot(bool is_gcref) { return allocate_spill_slot(is_gcref, 8); }
    void assign_spill_slots();
    void reorder_spill_slots();

    // linear_scan_pieces.cpp: the interval-splitting scan.
    void run_scan();
    // Before the scan: values live across two or more calls are unsplittable,
    // and the most read of them take the callee-saved registers whole.
    void settle_call_spanning(std::vector<uint32_t>& unhandled);
    uint32_t new_piece(const LiveInterval* base, uint32_t from, uint32_t to);
    bool piece_covers(const AllocPiece& p, uint32_t id) const;
    uint32_t next_use(const AllocPiece& p, uint32_t pos, bool reg_only) const;
    uint32_t last_use_at_or_before(const AllocPiece& p, uint32_t pos) const;
    uint32_t first_intersection(const AllocPiece& a, const AllocPiece& b,
                                uint32_t limit = UINT32_MAX) const;
    uint32_t first_intersection_tracked(uint32_t a_idx, const AllocPiece& b, uint32_t b_seg_idx,
                                        uint32_t limit = UINT32_MAX) const;
    // The last position a piece may reach while holding `reg`: one before
    // the first instruction in it that clobbers or pins the register
    // (UINT32_MAX when none does).
    void reg_limits(const AllocPiece& p, uint32_t out[32]) const;
    size_t first_constrained(int cls, bool wide, size_t i, size_t end, uint32_t want) const;
    void evict_from(uint32_t idx, uint32_t pos, std::vector<uint32_t>& unhandled);
    uint32_t own_fixed_regs(const AllocPiece& p, uint32_t pos) const;
    uint32_t always_blocked(const AllocPiece& p) const;
    uint32_t split_position(uint32_t lo, uint32_t hi) const;
    uint32_t split_piece(uint32_t idx, uint32_t q);
    uint32_t register_reentry(const AllocPiece& p, uint32_t limit) const;
    void spill_and_requeue(uint32_t idx, uint32_t after, std::vector<uint32_t>& unhandled);
    void push_unhandled(std::vector<uint32_t>& unhandled, uint32_t idx) const;
    void track_piece_at(uint32_t idx, uint32_t pos);
    void untrack_piece(uint32_t idx);
    void advance_active_to(uint32_t pos);
    void assign(uint32_t idx, PReg reg);
    bool try_allocate_free(uint32_t idx, std::vector<uint32_t>& unhandled,
                           uint32_t (&hard_q)[32], HintRegs& hints);
    void allocate_blocked(uint32_t idx, std::vector<uint32_t>& unhandled,
                          uint32_t (&hard_q)[32], const HintRegs& hints);
    HintRegs hint_regs(const AllocPiece& p) const;

    // linear_scan_resolve.cpp: moves where a value changes location, between
    // two pieces inside a block (before the instruction at the next
    // position) or on a control-flow edge (at the end of its source, at the
    // start of its target, or in a block of its own when the edge is
    // critical). Each list is one parallel move.
    struct PendingMove {
        LirOperand dst;
        LirOperand src;
        bool is_xmm = false;
        uint8_t size = 8;
        uint8_t shuffle = 0;  // LirInst::shuffle of the move
    };
    // LirInst::shuffle for a move of `v` made for `cause`.
    uint8_t shuffle_tag(ShuffleCause cause, VReg v) const;
    void tag_isel_moves();
    struct EdgeSplit {
        LirBlock* pred = nullptr;
        LirBlock* succ = nullptr;
        std::vector<PendingMove> moves;
    };
    enum class EdgePlace : uint8_t { EndOfPred, StartOfSucc, Split, None };
    ScratchMap<uint32_t, std::vector<PendingMove>> moves_before_;   // inst id
    ScratchMap<uint32_t, std::vector<PendingMove>> moves_after_;    // inst id
    ScratchMap<uint32_t, std::vector<PendingMove>> moves_at_start_; // block id
    ScratchMap<uint32_t, std::vector<PendingMove>> moves_at_end_;   // block id
    std::vector<EdgeSplit> edge_splits_;
    // Position ranges [first, last] of blocks that branch to one target from
    // two places: split_position keeps every split out of their insides.
    ScratchVector<std::pair<uint32_t, uint32_t>> no_split_windows_;
    ScratchVector<uint32_t> landing_pads_;
    ScratchVector<uint32_t> resume_targets_;
    bool emitted_parallel_copy_ = false;
    bool is_guard_exit(const LirBlock* b) const;
    bool is_entered_implicitly(const LirBlock* b) const;
    EdgePlace classify_edge(const LirBlock& pred, const LirBlock& succ, const LirBlock* next_in_order,
                            size_t succ_pred_count) const;
    void mark_unsplittable_live_ins();
    void collect_resolution_moves();
    void emit_moves(std::vector<PendingMove>& moves, std::vector<std::unique_ptr<LirInst>>& out);
    void split_critical_edges();

    // On x64, the use positions the emitter can read from a spill slot in
    // place (slot_fold_width) are marked as needing no register, so a value
    // read only there costs nothing to leave in its slot (linear_scan.cpp).
    void mark_folded_uses();

    void rewrite_instructions();
    // Fill live_gcrefs of every call and safepoint with the gcref vregs live
    // across it (live after the site and not defined by it).
    void record_live_gcrefs();
    void clear_dead_callee_gprs_at_calls(uint32_t final_callee_gprs);
    // x64: a constant spilled to a slot of its own (linear_scan_constants.cpp).
    // find_constant_slots, before the rewrite, names the slots that only ever
    // hold one 64-bit constant; pool_constant_slots, after it, drops their
    // stores and records them in FrameInfo::constant_slots, from which the
    // emitter reads them as rip-relative operands.
    // collect_constant_vregs, before allocating, finds the values that are
    // one constant (single def, an immediate): slot_of gives each a slot of
    // its own, since a slot shared with another value has stores of that one.
    void collect_constant_vregs();
    void find_constant_slots();
    void pool_constant_slots();
    ScratchVector<uint8_t> is_constant_vreg_;
    ScratchVector<int64_t> constant_vreg_val_;
    ScratchVector<uint32_t> constant_vreg_ids_;
    std::vector<std::pair<int32_t, int64_t>> constant_slot_candidates_;
    // The rewrite's stores of a spilled definition from its scratch
    // register, which pool_constant_slots drops with the definition when
    // the slot is pooled.
    std::unordered_set<const LirInst*> def_scratch_stores_;
};

// The width (8, or 4 for a 32-bit form) at which the x64 emitters encode
// `op`'s last use as an r/m operand, which a spilled value is then read from
// its slot in place (linear_scan_rewrite.cpp), else 0.
uint8_t slot_fold_width(LirOpcode op);

void run_linear_scan_regalloc(
    LirFunction& fn,
    LivenessAnalysis& liveness,
    const CallingConvention& cc
);

} // namespace brass::codegen
