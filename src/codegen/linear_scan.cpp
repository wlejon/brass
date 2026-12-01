#include <brass/codegen/linear_scan.hpp>
#include <brass/core/env.hpp>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace brass::codegen {

LinearScanAllocator::LinearScanAllocator(
    LirFunction& fn,
    LivenessAnalysis& liveness,
    const CallingConvention& cc
)
    : fn_(fn), liveness_(liveness), cc_(cc) {
    init_register_pools();
}

void LinearScanAllocator::init_register_pools() {
    if (cc_.target().is_aarch64()) {
        using namespace brass::aarch64;
        available_gprs_.clear();
        // Caller-saved: X0..X13 (X12, X13 double as 3rd/4th on-demand rewrite scratches;
        // X14, X15 are permanent rewrite scratches; X16, X17 are emitter scratches; X18 reserved on Darwin/Windows)
        for (int i = 0; i <= 13; ++i) {
            available_gprs_.push_back(PReg::aarch64_gpr(static_cast<GPR>(i)));
        }
        if (!cc_.target().is_macos() && !cc_.target().is_windows()) {
            available_gprs_.push_back(PReg::aarch64_gpr(GPR::X18));
        }
        // Callee-saved: X19..X28 (excluding FP=X29, LR=X30, SP=31, XZR=32)
        for (int i = 19; i <= 28; ++i) {
            if (fn_.reserved_gprs & (1u << i)) continue;
            available_gprs_.push_back(PReg::aarch64_gpr(static_cast<GPR>(i)));
        }

        available_xmms_.clear();
        // Caller-saved: V0..V7, V16..V27 (V26, V27 double as 3rd/4th on-demand rewrite scratches;
        // V28, V29 are permanent rewrite scratches; V30, V31 are emitter scratches)
        for (int i = 0; i <= 7; ++i) {
            available_xmms_.push_back(PReg::aarch64_fpr(static_cast<FPR>(i)));
        }
        for (int i = 16; i <= 27; ++i) {
            available_xmms_.push_back(PReg::aarch64_fpr(static_cast<FPR>(i)));
        }
        // Callee-saved: V8..V15
        for (int i = 8; i <= 15; ++i) {
            available_xmms_.push_back(PReg::aarch64_fpr(static_cast<FPR>(i)));
        }
    } else {
        using namespace brass::x64;

        // Available GPRs: all but RSP, RBP and the rewrite's scratches R10
        // and R11. R15 and R14, its third and fourth, hold values too: they
        // are blocked only at calls (build_constraint_index), and elsewhere
        // a value in one is saved around an instruction taking it
        // (rewrite_instructions). With them, four callee-saved registers
        // (RBX, R12, R14, R15; R13 is often the pinned TLS register) for
        // values live across calls instead of two.
        std::vector<GPR> gprs = {
            GPR::RAX, GPR::RCX, GPR::RDX, GPR::R8, GPR::R9,
            GPR::RBX, GPR::RSI, GPR::RDI, GPR::R12, GPR::R13, GPR::R14, GPR::R15
        };

        available_gprs_.clear();
        for (GPR g : gprs) {
            if (fn_.reserved_gprs & reg_mask(g)) continue;
            available_gprs_.push_back(PReg::gpr(g));
        }

        // Available XMMs: all but the rewrite's first two scratches XMM14 and
        // XMM15 (which the emitters also take for memory-to-memory moves,
        // ParallelCopy cycles, and Fabs masks). XMM13 and XMM12, its third
        // and fourth scratches, hold values too, as R15 and R14 do.
        available_xmms_.clear();
        for (int i = 0; i <= 13; ++i) {
            available_xmms_.push_back(PReg::xmm(static_cast<XMM>(i)));
        }
    }
}

void LinearScanAllocator::build_coalesce_hints() {
    coalesce_hints_.clear();
    copy_positions_.clear();
    auto note_copy = [this](VReg a, VReg b, uint32_t at) {
        copy_positions_[copy_key(a.id, b.id)].push_back(at);
    };
    fixed_preg_hints_.clear();
    vreg_at_preg_hints_.clear();
    for (const auto& block : fn_.blocks) {
        for (const auto& inst : block->instructions) {
            if (inst->opcode == LirOpcode::Mov || inst->opcode == LirOpcode::Mov32 ||
                inst->opcode == LirOpcode::Movsd || inst->opcode == LirOpcode::Movss ||
                inst->opcode == LirOpcode::Movaps || inst->opcode == LirOpcode::Vmovaps ||
                inst->opcode == LirOpcode::Vmovups) {
                if (inst->defs.size() >= 1 && inst->uses.size() >= 1) {
                    const auto& def = inst->defs[0];
                    const auto& use = inst->uses[0];
                    if (def.is_vreg() && use.is_vreg()) {
                        VReg dst = def.vreg_val;
                        VReg src = use.vreg_val;
                        if (dst.reg_class == src.reg_class && dst.id != src.id) {
                            coalesce_hints_[dst.id].push_back(src);
                            coalesce_hints_[src.id].push_back(dst);
                            note_copy(dst, src, inst->id);
                        }
                    } else if (def.is_vreg() && use.is_preg()) {
                        fixed_preg_hints_[def.vreg_val.id].push_back(use.preg_val);
                        vreg_at_preg_hints_.emplace((static_cast<uint64_t>(def.vreg_val.id) << 32) | inst->id, use.preg_val);
                    } else if (def.is_preg() && use.is_vreg()) {
                        fixed_preg_hints_[use.vreg_val.id].push_back(def.preg_val);
                        vreg_at_preg_hints_.emplace((static_cast<uint64_t>(use.vreg_val.id) << 32) | inst->id, def.preg_val);
                    }
                }
            } else if (inst->opcode == LirOpcode::ParallelCopy) {
                size_t n = std::min(inst->defs.size(), inst->uses.size());
                for (size_t i = 0; i < n; ++i) {
                    const auto& def = inst->defs[i];
                    const auto& use = inst->uses[i];
                    if (def.is_vreg() && use.is_vreg()) {
                        VReg dst = def.vreg_val;
                        VReg src = use.vreg_val;
                        if (dst.reg_class == src.reg_class && dst.id != src.id) {
                            coalesce_hints_[dst.id].push_back(src);
                            coalesce_hints_[src.id].push_back(dst);
                            note_copy(dst, src, inst->id);
                        }
                    } else if (def.is_vreg() && use.is_preg()) {
                        fixed_preg_hints_[def.vreg_val.id].push_back(use.preg_val);
                        vreg_at_preg_hints_.emplace((static_cast<uint64_t>(def.vreg_val.id) << 32) | inst->id, use.preg_val);
                    } else if (def.is_preg() && use.is_vreg()) {
                        fixed_preg_hints_[use.vreg_val.id].push_back(def.preg_val);
                        vreg_at_preg_hints_.emplace((static_cast<uint64_t>(use.vreg_val.id) << 32) | inst->id, def.preg_val);
                    }
                }
            } else if (inst->opcode == LirOpcode::Lea && inst->defs.size() == 1 &&
                       inst->defs[0].is_vreg() && inst->uses.size() == 1 && inst->uses[0].is_mem()) {
                VReg dst = inst->defs[0].vreg_val;
                const auto& mem = inst->uses[0].mem_val;
                if (mem.base_vreg.is_valid() && dst.reg_class == mem.base_vreg.reg_class && dst.id != mem.base_vreg.id &&
                    (!mem.index_vreg.is_valid() || (mem.scale == x64::Scale::One && mem.disp == 0))) {
                    coalesce_hints_[dst.id].push_back(mem.base_vreg);
                    coalesce_hints_[mem.base_vreg.id].push_back(dst);
                }
                if (mem.index_vreg.is_valid() && mem.base_vreg.is_valid() &&
                    mem.scale == x64::Scale::One && mem.disp == 0 &&
                    dst.reg_class == mem.index_vreg.reg_class && dst.id != mem.index_vreg.id &&
                    mem.index_vreg.id != mem.base_vreg.id) {
                    coalesce_hints_[dst.id].push_back(mem.index_vreg);
                    coalesce_hints_[mem.index_vreg.id].push_back(dst);
                }
            }
        }
    }
}

uint8_t LinearScanAllocator::shuffle_tag(ShuffleCause cause, VReg v) const {
    if (!shuffle_marks_wanted()) return 0;
    ShuffleClass cls = ShuffleClass::Split;
    if (v.is_valid() && v.id < fn_.vreg_table.size()) {
        const VReg full = fn_.vreg_table[v.id].vreg;
        const LiveInterval* iv = liveness_.get_interval(full);
        const bool spans = iv != nullptr && iv->spans_call;
        const bool whole = v.id < unsplittable_.size() && unsplittable_[v.id];
        if (full.is_gcref && spans) cls = whole ? ShuffleClass::GcWhole : ShuffleClass::GcAtCalls;
        else if (whole) cls = spans ? ShuffleClass::CallsWhole : ShuffleClass::Whole;
    }
    return static_cast<uint8_t>(static_cast<uint8_t>(cause) | (static_cast<uint8_t>(cls) << 4));
}

// The moves instruction selection made, tagged once the scan is done (so
// the moved value's class is its final one) and before the rewrite adds the
// allocator's own moves, which are tagged where they are made.
void LinearScanAllocator::tag_isel_moves() {
    for (const auto& block : fn_.blocks) {
        for (const auto& inst : block->instructions) {
            if (inst->opcode == LirOpcode::ParallelCopy) {
                VReg v = !inst->defs.empty() && inst->defs[0].is_vreg() ? inst->defs[0].vreg_val : VReg{};
                inst->shuffle = shuffle_tag(ShuffleCause::BlockArgs, v);
                continue;
            }
            switch (inst->opcode) {
                case LirOpcode::Movq_xg: case LirOpcode::Movq_gx: case LirOpcode::Movd_xg: case LirOpcode::Movd_gx:
                    if (!inst->defs.empty() && inst->defs[0].is_vreg()) {
                        inst->shuffle = shuffle_tag(ShuffleCause::CrossClass, inst->defs[0].vreg_val);
                    }
                    continue;
                case LirOpcode::Mov: case LirOpcode::Mov32: case LirOpcode::Movsd: case LirOpcode::Movss:
                case LirOpcode::Movaps: case LirOpcode::Vmovaps: case LirOpcode::Vmovups:
                    break;
                default:
                    continue;
            }
            if (inst->defs.size() != 1 || inst->uses.size() != 1) continue;
            const LirOperand& d = inst->defs[0];
            const LirOperand& u = inst->uses[0];
            if (d.is_vreg() && u.is_vreg()) {
                inst->shuffle = shuffle_tag(ShuffleCause::IselCopy, d.vreg_val);
            }
            else if (d.is_preg() && u.is_vreg()) inst->shuffle = shuffle_tag(ShuffleCause::IselToPreg, u.vreg_val);
            else if (d.is_vreg() && u.is_preg()) inst->shuffle = shuffle_tag(ShuffleCause::IselFromPreg, d.vreg_val);
        }
    }
}

void LinearScanAllocator::build_constraint_index() {
    for (int c = 0; c < 2; ++c) {
        constrained_ids_[c].clear();
        constraint_words_[c].clear();
        constraint_or_[c][0].clear();
        constraint_or_[c][1].clear();
    }
    mem_index_vregs_.clear();

    // A call or safepoint takes every caller-saved register of the pools:
    // a value live across one keeps to callee-saved registers there.
    uint32_t caller_saved[2] = {0, 0};
    for (int c = 0; c < 2; ++c) {
        for (PReg reg : (c == 0 ? available_gprs_ : available_xmms_)) {
            if (reg.code < 32 && !is_callee_saved(reg)) caller_saved[c] |= (1u << reg.code);
        }
    }

    auto note_mem_index = [this](const LirOperand& op) {
        if (op.is_mem() && op.mem_val.index_vreg.is_valid() &&
            std::find(mem_index_vregs_.begin(), mem_index_vregs_.end(), op.mem_val.index_vreg) == mem_index_vregs_.end()) {
            mem_index_vregs_.push_back(op.mem_val.index_vreg);
        }
    };
    // A physical-register operand pins that register; otherwise a fixed
    // operand constraint does.
    auto pinned_by = [](const LirOperand& op, const FixedConstraint* constraint, uint32_t& gprs, uint32_t& xmms) {
        PReg reg;
        if (op.is_preg()) {
            reg = op.preg_val;
        } else if (constraint && constraint->has_fixed_preg) {
            reg = constraint->fixed_preg;
        } else {
            return;
        }
        if (!reg.is_valid() || reg.code >= 32) return;
        (reg.reg_class == RegClass::GPR ? gprs : xmms) |= (1u << reg.code);
    };

    // x64: the rewrite takes R10, R11, R15 and R14 (GPR) and XMM14, XMM15,
    // XMM13 and XMM12 (XMM) in that order for an instruction's spilled
    // operands (each register use or definition, and for GPRs each memory
    // operand's base and index). R15, R14, XMM13 and XMM12 hold values
    // everywhere else: where the rewrite takes one a value lives in, it saves
    // that value around the one instruction (rewrite_instructions). Only a
    // call keeps them blocked where it could need them, as a value saved
    // around a call that may collect would be a stale reference after it.
    const bool x64_scratches = cc_.target().is_x64();
    struct ScratchPair {
        uint32_t gpr = 0;
        uint32_t xmm = 0;
    };
    auto rewrite_scratches = [&](const LirInst& inst) -> ScratchPair {
        if (!x64_scratches || !inst.is_call()) return {};
        switch (inst.opcode) {
            case LirOpcode::Safepoint:
            case LirOpcode::ParallelCopy:
            case LirOpcode::KeepAlive:
            case LirOpcode::GuardExit:
                return {};
            default:
                break;
        }
        uint32_t n_gpr = 0;
        uint32_t n_xmm = 0;
        VReg seen_xmm[4];
        size_t n_seen_xmm = 0;
        auto count = [&](const LirOperand& op) {
            if (op.is_vreg() && op.vreg_val.is_valid()) {
                if (op.vreg_val.is_gpr()) {
                    ++n_gpr;
                } else {
                    for (size_t i = 0; i < n_seen_xmm; ++i) {
                        if (seen_xmm[i] == op.vreg_val) return;
                    }
                    if (n_seen_xmm < 4) seen_xmm[n_seen_xmm++] = op.vreg_val;
                    ++n_xmm;
                }
            } else if (op.is_mem()) {
                n_gpr += op.mem_val.base_vreg.is_valid() + op.mem_val.index_vreg.is_valid();
            } else if (op.is_spill_slot()) {
                ++n_gpr;
                ++n_xmm;
            }
        };
        for (const auto& d : inst.defs) count(d);
        if (!inst.ignores_uses()) {
            for (const auto& u : inst.uses) count(u);
        }
        ScratchPair out;
        if (n_gpr >= 3) out.gpr |= x64::reg_mask(x64::GPR::R15);
        if (n_gpr >= 4) out.gpr |= x64::reg_mask(x64::GPR::R14);
        if (n_xmm >= 3) out.xmm |= x64::reg_mask(x64::XMM::XMM13);
        if (n_xmm >= 4) out.xmm |= x64::reg_mask(x64::XMM::XMM12);
        return out;
    };
    std::vector<InstConstraints> held;
    // Instruction ids are assigned in block order by the liveness analysis, so
    // walking the blocks yields the instructions already sorted by id.
    for (const auto& block : fn_.blocks) {
        compute_held_pregs(*block, held);
        size_t idx_in_block = 0;
        for (const auto& inst : block->instructions) {
            const InstConstraints& h = held[idx_in_block++];
            uint32_t pinned[2] = {0, 0};
            for (size_t i = 0; i < inst->defs.size(); ++i) {
                pinned_by(inst->defs[i], i < inst->def_constraints.size() ? &inst->def_constraints[i] : nullptr,
                          pinned[0], pinned[1]);
            }
            for (size_t i = 0; i < inst->uses.size(); ++i) {
                pinned_by(inst->uses[i], i < inst->use_constraints.size() ? &inst->use_constraints[i] : nullptr,
                          pinned[0], pinned[1]);
            }
            const bool is_call = inst->is_call() || inst->opcode == LirOpcode::Safepoint;
            const ScratchPair scratches = rewrite_scratches(*inst);
            // A register held across the instruction blocks every value
            // covering it, like a clobber: no value's own fixed position
            // there may take it, since that would overwrite the held value.
            const uint32_t blocked[2] = {
                inst->clobbered_gprs | h.clobbered_gprs | (is_call ? caller_saved[0] : 0u) | scratches.gpr,
                inst->clobbered_xmms | h.clobbered_xmms | (is_call ? caller_saved[1] : 0u) | scratches.xmm,
            };
            for (int c = 0; c < 2; ++c) {
                if (blocked[c] == 0 && pinned[c] == 0 && !is_call) continue;
                constrained_ids_[c].push_back(inst->id);
                const bool gc_point = (inst->is_call() && !inst->no_gc_point) || inst->opcode == LirOpcode::Safepoint;
                constraint_words_[c].push_back(ConstraintWord{blocked[c], pinned[c], is_call ? ~0u : 0u, gc_point ? ~0u : 0u});
            }
            for (const auto& op : inst->defs) note_mem_index(op);
            for (const auto& op : inst->uses) note_mem_index(op);
        }
    }

    for (int c = 0; c < 2; ++c) {
        const std::vector<ConstraintWord>& words = constraint_words_[c];
        const size_t n = words.size();
        if (n == 0) continue;
        // The second table is for what no register holds across a call: a
        // vector too wide for the callee-saved ones, a GC reference.
        for (int wide = 0; wide < 2; ++wide) {
            auto& table = constraint_or_[c][wide];
            std::vector<uint32_t> base(n);
            for (size_t i = 0; i < n; ++i) {
                base[i] = words[i].clob | words[i].pin | (wide ? (c == 1 ? words[i].call : words[i].gc) : 0u);
            }
            table.push_back(std::move(base));
            for (size_t span = 2; span <= n; span *= 2) {
                const std::vector<uint32_t>& prev = table.back();
                std::vector<uint32_t> level(n - span + 1);
                for (size_t i = 0; i < level.size(); ++i) level[i] = prev[i] | prev[i + span / 2];
                table.push_back(std::move(level));
            }
        }
    }
}

uint32_t LinearScanAllocator::level_at(uint32_t pos) const {
    if (spans_.empty()) return kHotLevel;
    auto it = std::upper_bound(spans_.begin(), spans_.end(), pos,
                               [](uint32_t v, const BlockSpan& s) { return v < s.start; });
    if (it == spans_.begin()) return it->level;
    const BlockSpan& s = *(it - 1);
    if (pos <= s.end || it == spans_.end()) return s.level;
    return it->level;
}

// Blocks by position, each with the loop depth at which a move placed where
// it begins runs: its own depth, or its layout predecessor's when that is
// shallower (the edge into a loop header from its preheader), and a
// range-minimum table over it for choosing split positions.
void LinearScanAllocator::build_block_spans() {
    spans_.clear();
    depth_rmq_.clear();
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
    // Each block's run at its depth or deeper: bounded by the nearest
    // shallower block on each side (a monotonic stack each way).
    {
        std::vector<uint32_t> stack;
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
    std::vector<uint32_t> base(n);
    for (size_t i = 0; i < n; ++i) base[i] = static_cast<uint32_t>(i);
    depth_rmq_.push_back(std::move(base));
    auto better = [this](uint32_t a, uint32_t b) {
        // Least level; the later block among equals.
        if (spans_[a].entry_level != spans_[b].entry_level) return spans_[a].entry_level < spans_[b].entry_level ? a : b;
        return std::max(a, b);
    };
    for (size_t span = 2; span <= n; span *= 2) {
        const std::vector<uint32_t>& prev = depth_rmq_.back();
        std::vector<uint32_t> level(n - span + 1);
        for (size_t i = 0; i < level.size(); ++i) level[i] = better(prev[i], prev[i + span / 2]);
        depth_rmq_.push_back(std::move(level));
    }
}

// A physical-register operand is a point constraint only at the instruction
// naming it, but the value it carries lives from the instruction that writes
// the register to the last one that reads it: a call's result in RAX until
// the copy out of it, an argument in RCX from its move to the call, a
// dividend in RAX/RDX until the divide. Instruction selection emits those
// pairs adjacent, but the pre-RA scheduler may move independent instructions
// between them, and an interval assigned the register there overwrites the
// value. For each instruction of the block, out[i].clobbered_* receives the
// physical registers held across it (written before it, read after it).
// Only a write in the block opens a value: the registers read at a block's
// start (the entry block's incoming arguments) are read by its first
// instruction, a ParallelCopy.
void LinearScanAllocator::compute_held_pregs(const LirBlock& block, std::vector<InstConstraints>& out) const {
    const size_t n = block.instructions.size();
    out.assign(n, InstConstraints{});    // Per register (class, code): index of the instruction whose write opened
    // the current value (kNone = no value), and the last index already marked.
    constexpr int kNone = -1;
    int open_def[2][32];
    int marked_to[2][32];
    for (int c = 0; c < 2; ++c) {
        for (int r = 0; r < 32; ++r) {
            open_def[c][r] = kNone;
            marked_to[c][r] = kNone;
        }
    }
    auto cls = [](const PReg& p) { return p.reg_class == RegClass::GPR ? 0 : 1; };
    for (size_t i = 0; i < n; ++i) {
        const LirInst& inst = *block.instructions[i];
        // xor r, r (zeroing RDX before an unsigned divide) names r as a use
        // but does not read its value (LirInst::ignores_uses).
        const bool reads_pregs = !inst.ignores_uses();
        for (const auto& u : inst.uses) {
            if (!reads_pregs) break;
            if (!u.is_preg() || !u.preg_val.is_valid() || u.preg_val.code >= 32) continue;
            const int c = cls(u.preg_val);
            const int r = u.preg_val.code;
            if (open_def[c][r] == kNone) continue;
            const int from = std::max(open_def[c][r], marked_to[c][r]) + 1;
            for (int k = from; k < static_cast<int>(i); ++k) {
                (c == 0 ? out[k].clobbered_gprs : out[k].clobbered_xmms) |= (1u << r);
            }
            marked_to[c][r] = std::max(marked_to[c][r], static_cast<int>(i));
        }
        for (const auto& d : inst.defs) {
            if (!d.is_preg() || !d.preg_val.is_valid() || d.preg_val.code >= 32) continue;
            // An 8- or 16-bit write keeps the rest of the register, so the
            // value it merges into stays open.
            if (d.size < 4 && open_def[cls(d.preg_val)][d.preg_val.code] != kNone) continue;
            open_def[cls(d.preg_val)][d.preg_val.code] = static_cast<int>(i);
            marked_to[cls(d.preg_val)][d.preg_val.code] = static_cast<int>(i);
        }
        // A clobber ends whatever value the register held; nothing written
        // before it can be read after it.
        for (int r = 0; r < 32; ++r) {
            const bool gpr_clob = (inst.clobbered_gprs >> r) & 1u;
            const bool xmm_clob = (inst.clobbered_xmms >> r) & 1u;
            if (gpr_clob && open_def[0][r] != static_cast<int>(i)) open_def[0][r] = kNone;
            if (xmm_clob && open_def[1][r] != static_cast<int>(i)) open_def[1][r] = kNone;
        }
    }
}

// An operand the x64 emitter reads straight from a spill slot costs no reload
// when its value is spilled: `xor slot, r` is the load a reload would make,
// in the same instruction. Counted as a register read, it made a value read
// mostly that way look as dear to evict as one read as an address register,
// which no instruction takes from memory: a loop of instanced_mesh_churn
// (built with an experimental shape memo, ledger chunk 18) gave RBX to the
// pointer tag its 56 xors read and reloaded the static-area index of 47
// addresses from its slot instead, 37 instructions an iteration more.
// Marking such a use as needing no register leaves every decision to the
// reads that do (next uses, eviction and split costs), and its weight leaves
// the value's spill weight, which alone decides for a value that keeps one
// location for its whole life (the tag did). The rewrite still
// reloads the operand into a scratch register when another operand of the
// instruction is in memory too, which is no worse than before. Only the last
// use (the one operand those encodings take from memory), only at the slot's
// width, and not one the instruction also reads elsewhere or with a fixed
// register. And in a loop only for a value defined outside the innermost
// loop around the use (every definition at a lesser depth): its slot is
// written before the loop and only read in it, while a value the loop
// defines would be stored there every iteration for its read to wait on.
void LinearScanAllocator::mark_folded_uses() {
    if (!cc_.target().is_x64()) return;
    const auto& guard_exits = liveness_.guard_exits();
    for (const auto& block : fn_.blocks) {
        if (guard_exits.count(block->id)) continue;
        for (const auto& inst : block->instructions) {
            const uint8_t width = slot_fold_width(inst->opcode);
            if (width == 0 || inst->uses.empty()) continue;
            const LirOperand& src = inst->uses.back();
            if (!src.is_vreg() || !src.vreg_val.is_valid() || src.size != width) continue;
            bool alone = true;
            for (size_t i = 0; alone && i + 1 < inst->uses.size(); ++i) {
                const LirOperand& u = inst->uses[i];
                if (u.is_mem() || (u.is_vreg() && u.vreg_val == src.vreg_val)) alone = false;
            }
            for (const auto& d : inst->defs) {
                if (d.is_mem() || (d.is_vreg() && d.vreg_val == src.vreg_val)) alone = false;
            }
            const size_t last = inst->uses.size() - 1;
            if (last < inst->use_constraints.size() && inst->use_constraints[last].fixed_preg.is_valid()) {
                alone = false;
            }
            if (!alone) continue;
            LiveInterval* iv = liveness_.get_interval(src.vreg_val);
            if (iv == nullptr) continue;
            auto& uses = iv->use_positions;
            const uint32_t use_depth = liveness_.get_loop_depth_at(inst->id);
            bool invariant = true;
            for (const UsePosition& u : uses) {
                if (use_depth == 0) break;  // no loop: each store and read runs once
                if (u.is_def && liveness_.get_loop_depth_at(u.inst_id) >= use_depth) {
                    invariant = false;
                    break;
                }
            }
            if (!invariant) continue;
            auto it = std::lower_bound(uses.begin(), uses.end(), inst->id,
                [](const UsePosition& u, uint32_t v) { return u.inst_id < v; });
            // A value that keeps one location for its whole life is weighed
            // by its spill weight alone (allocate_blocked): the read leaves
            // it as it leaves the reads above, at its weight in
            // compute_spill_weights.
            const float len = static_cast<float>(iv->end_id - iv->start_id + 1);
            for (; it != uses.end() && it->inst_id == inst->id; ++it) {
                if (it->is_def || it->fixed_reg.is_valid() || !it->requires_reg) continue;
                it->requires_reg = false;
                iv->spill_weight -= std::pow(8.0f, static_cast<float>(use_depth)) / len;
            }
            if (iv->spill_weight < 0.0f) iv->spill_weight = 0.0f;
        }
    }
}

// Step 4 saved R14 and R15 (and XMM12 and XMM13 on Win64) for any function
// with a spill slot, since the rewrite may take them as scratches; the rewrite
// has now run, and a scratch it never named needs no save. Nothing past the
// allocator introduces these registers behind the LIR's back: the emitters'
// implicit scratches are R10/R11 and XMM14/XMM15, and the peephole only
// renames to a register already named.
static void trim_unused_scratch_saves(LirFunction& fn, uint32_t allocated_callee_gprs,
                                      uint32_t allocated_callee_xmms, bool is_win64) {
    using namespace brass::x64;
    const uint32_t gpr_scratches = reg_mask(GPR::R14) | reg_mask(GPR::R15);
    const uint32_t gpr_candidates =
        fn.frame.saved_callee_gprs & gpr_scratches & ~fn.forced_saved_gprs & ~allocated_callee_gprs;
    const uint32_t xmm_scratches = reg_mask(XMM::XMM12) | reg_mask(XMM::XMM13);
    const uint32_t xmm_candidates =
        is_win64 ? (fn.frame.saved_callee_xmms & xmm_scratches & ~allocated_callee_xmms) : 0u;
    if (gpr_candidates == 0 && xmm_candidates == 0) return;
    uint32_t named_gprs = 0;
    uint32_t named_xmms = 0;
    auto note = [&](const PReg& r) {
        if (!r.is_valid()) return;
        if (r.is_gpr()) named_gprs |= reg_mask(r.as_gpr());
        else named_xmms |= reg_mask(r.as_xmm());
    };
    auto note_operand = [&](const LirOperand& op) {
        if (op.is_preg()) note(op.preg_val);
        else if (op.is_mem()) {
            note(op.mem_val.base_preg);
            note(op.mem_val.index_preg);
        }
    };
    for (const auto& block : fn.blocks) {
        for (const auto& inst : block->instructions) {
            for (const auto& d : inst->defs) note_operand(d);
            for (const auto& u : inst->uses) note_operand(u);
            if ((named_gprs & gpr_candidates) == gpr_candidates &&
                (named_xmms & xmm_candidates) == xmm_candidates) {
                return;
            }
        }
    }
    fn.frame.saved_callee_gprs &= ~(gpr_candidates & ~named_gprs);
    fn.frame.saved_callee_xmms &= ~(xmm_candidates & ~named_xmms);
}

void LinearScanAllocator::allocate() {
    // 0. Build coalescing hints & detect calls
    collect_constant_vregs();
    build_coalesce_hints();
    build_constraint_index();
    build_block_spans();
    std::vector<uint32_t> copy_ids;  // ParallelCopy positions, ascending
    for (const auto& block : fn_.blocks) {
        for (const auto& inst : block->instructions) {
            if (inst->is_call() || inst->opcode == LirOpcode::Safepoint || inst->opcode == LirOpcode::GuardExit) {
                fn_.frame.has_calls = true;
            }
            if (inst->opcode == LirOpcode::ParallelCopy) copy_ids.push_back(inst->id);
        }
    }
    std::sort(copy_ids.begin(), copy_ids.end());

    const size_t num_vregs = fn_.vreg_table.size();
    pieces_.clear();
    piece_track_.clear();
    vreg_pieces_.assign(num_vregs, {});
    vreg_slot_.assign(num_vregs, -1);
    unsplittable_.assign(num_vregs, 0);
    is_mem_index_.assign(num_vregs, 0);
    for (VReg v : mem_index_vregs_) {
        if (v.id < num_vregs) is_mem_index_[v.id] = 1;
    }
    // A GC reference live across a call is in its slot there, where the stack
    // map names it: a call blocks every register for it (reg_limits), the
    // callee-saved ones too, which a collector cannot rewrite. Between calls
    // it is split like any other value, so one that only a cold path's call
    // crosses (a cache miss, a loop's interrupt poll) lives in a register on
    // the hot path and is read back from its slot on the way out of the cold
    // one. One that crosses calls of the hot path stays in its slot for its
    // whole life (settle_call_spanning).
    mark_folded_uses();
    whole_life_cost_.assign(num_vregs, 0.0);
    for (const auto& interval : liveness_.intervals()) {
        if (!interval.vreg.is_valid() || interval.vreg.id >= num_vregs) continue;
        double c = 0;
        for (const auto& u : interval.use_positions) {
            if (!u.is_def && !u.requires_reg) continue;
            c += weight_at(u.inst_id);
        }
        whole_life_cost_[interval.vreg.id] = c;
    }
    def_pos_.assign(num_vregs, UINT32_MAX);
    only_copied_.assign(num_vregs, 0);
    for (const auto& interval : liveness_.intervals()) {
        if (!interval.vreg.is_valid() || interval.vreg.id >= num_vregs) continue;
        uint32_t def = UINT32_MAX;
        for (const auto& u : interval.use_positions) {
            if (!u.is_def) continue;
            if (def != UINT32_MAX && def != u.inst_id) {
                def = UINT32_MAX;
                break;
            }
            def = u.inst_id;
        }
        def_pos_[interval.vreg.id] = def;
        bool only_copied = true;
        for (const auto& u : interval.use_positions) {
            if (u.is_def || !u.requires_reg) continue;
            if (!std::binary_search(copy_ids.begin(), copy_ids.end(), u.inst_id)) {
                only_copied = false;
                break;
            }
        }
        only_copied_[interval.vreg.id] = only_copied;
    }
    for (int c = 0; c < 2; ++c) {
        for (int r = 0; r < 32; ++r) {
            covering_reg_[c][r] = UINT32_MAX;
            inactive_reg_[c][r].clear();
        }
    }
    reg_events_.clear();
    next_seq_ = 0;
    used_callee_gprs_ = 0;
    used_callee_xmms_ = 0;
    next_spill_slot_ = 0;
    fn_.frame.spill_slot_is_gcref.clear();
    shared_slots_.clear();
    allocated_slots_.clear();
    moves_before_.clear();
    moves_after_.clear();
    moves_at_start_.clear();
    moves_at_end_.clear();
    edge_splits_.clear();
    emitted_parallel_copy_ = false;
    def_scratch_stores_.clear();

    // 1-2. Split what cannot move between locations, scan, build resolution
    // moves, and permute spill slots so the hottest stack slots land at the
    // lowest indices (disp8 on x64 and within the 64-bit dead-slot mask).
    mark_unsplittable_live_ins();
    run_scan();
    assign_spill_slots();
    collect_resolution_moves();
    reorder_spill_slots();
    if (shuffle_marks_wanted()) tag_isel_moves();

    // 3. The vreg table and the intervals keep the first piece's location,
    // which is the value's only one unless it was split. After allocation
    // only GC references are looked up there, for the stack map of a call
    // they are live across: such a reference is in its slot at every call
    // (above), whatever its first piece is.
    for (auto& interval : liveness_.intervals()) {
        if (!interval.vreg.is_valid() || interval.vreg.id >= num_vregs) continue;
        const auto& list = vreg_pieces_[interval.vreg.id];
        if (list.empty()) continue;
        const AllocPiece& first = pieces_[list.front()];
        const bool in_slot = first.spilled || (interval.vreg.is_gcref && interval.spans_call);
        if (in_slot && !first.spilled && vreg_slot_[interval.vreg.id] < 0) {
            throw std::logic_error("register allocation: a GC reference live across a call has no slot in " + fn_.name);
        }
        interval.assigned_preg = in_slot ? PReg{} : first.reg;
        interval.assigned_spill_slot = in_slot ? vreg_slot_[interval.vreg.id] : -1;
        VRegInfo& info = fn_.get_vreg_info(interval.vreg);
        info.assigned_preg = interval.assigned_preg;
        info.assigned_spill_slot = interval.assigned_spill_slot;
        info.is_spilled = in_slot;
    }

    // 4. Update function frame info
    uint32_t final_callee_gprs = 0;
    uint32_t final_callee_xmms = 0;
    for (const auto& piece : pieces_) {
        if (!piece.spilled && piece.reg.is_valid()) {
            PReg preg = piece.reg;
            if (cc_.target().is_aarch64()) {
                if (preg.is_gpr() && cc_.is_callee_saved(preg.as_aarch64_gpr())) {
                    final_callee_gprs |= aarch64::reg_mask(preg.as_aarch64_gpr());
                } else if (!preg.is_gpr() && cc_.is_callee_saved(preg.as_aarch64_fpr())) {
                    final_callee_xmms |= aarch64::reg_mask(preg.as_aarch64_fpr());
                }
            } else {
                if (preg.is_gpr() && cc_.is_callee_saved(preg.as_gpr())) {
                    final_callee_gprs |= reg_mask(preg.as_gpr());
                } else if (!preg.is_gpr() && cc_.is_callee_saved(preg.as_xmm())) {
                    final_callee_xmms |= reg_mask(preg.as_xmm());
                }
            }
        }
    }

    const uint32_t allocated_callee_gprs = final_callee_gprs;
    const uint32_t allocated_callee_xmms = final_callee_xmms;
    if (!cc_.target().is_aarch64() && next_spill_slot_ > 0) {
        // If function spills on x64, scratch registers R14 and R15 may be used during rewrite.
        // Ensure they are marked as saved callee-saved GPRs in the frame layout.
        final_callee_gprs |= brass::x64::reg_mask(brass::x64::GPR::R14) | brass::x64::reg_mask(brass::x64::GPR::R15);
    }

    if (cc_.kind() == CallingConvKind::Win64) {
        if (next_spill_slot_ > 0) {
            final_callee_xmms |= brass::x64::reg_mask(brass::x64::XMM::XMM12) |
                                 brass::x64::reg_mask(brass::x64::XMM::XMM13) |
                                 brass::x64::reg_mask(brass::x64::XMM::XMM14) |
                                 brass::x64::reg_mask(brass::x64::XMM::XMM15);
        } else {
            bool uses_xmm_scratch = false;
            for (const auto& block : fn_.blocks) {
                for (const auto& inst : block->instructions) {
                    if (!fn_.x64_avx &&
                        (inst->opcode == LirOpcode::Fabs32 || inst->opcode == LirOpcode::Fabs64 ||
                         inst->opcode == LirOpcode::Fneg32 || inst->opcode == LirOpcode::Fneg)) {
                        uses_xmm_scratch = true;
                        break;
                    }
                    if (inst->opcode == LirOpcode::ParallelCopy && inst->defs.size() > 1) {
                        uses_xmm_scratch = true;
                        break;
                    }
                    if (!inst->defs.empty() && !inst->uses.empty() &&
                        ((inst->defs[0].is_mem() && inst->uses[0].is_mem()) ||
                         ((inst->defs[0].is_mem() || inst->defs[0].is_spill_slot()) &&
                          inst->uses[0].is_imm_float()))) {
                        uses_xmm_scratch = true;
                        break;
                    }
                }
                if (uses_xmm_scratch) break;
            }
            if (uses_xmm_scratch) {
                final_callee_xmms |= brass::x64::reg_mask(brass::x64::XMM::XMM14) |
                                     brass::x64::reg_mask(brass::x64::XMM::XMM15);
            }
        }
    }

    fn_.frame.num_spill_slots = next_spill_slot_;
    fn_.frame.saved_callee_gprs = final_callee_gprs | fn_.forced_saved_gprs;
    fn_.frame.saved_callee_xmms = final_callee_xmms;

    // 5. Record live GC references at all call sites and safepoints.
    record_live_gcrefs();

    // 6. Rewrite all instructions in the function, with the moves between
    // the pieces of split values, and give critical edges their blocks.
    // Only for a host that may scan the frame conservatively (Module::precise_stack_roots unset).
    if (fn_.clear_dead_roots_at_calls) clear_dead_callee_gprs_at_calls(final_callee_gprs);
    find_constant_slots();
    rewrite_instructions();
    split_critical_edges();
    if (emitted_parallel_copy_ && cc_.kind() == CallingConvKind::Win64) {
        // A cycle of moves parks a value in XMM14; a memory-to-memory move
        // goes through XMM15. Both are callee-saved on Win64.
        fn_.frame.saved_callee_xmms |= brass::x64::reg_mask(brass::x64::XMM::XMM14) |
                                       brass::x64::reg_mask(brass::x64::XMM::XMM15);
    }

    // A copy the allocator gave one register at both ends is gone: the emitter
    // writes nothing for these, and one left between a latch's `jcc` out of
    // the loop and its `jmp` back (the block arguments' copy) kept the emitter
    // from folding the two into one branch. Mov32 is kept on AArch64 (and x64)
    // because writing the 32-bit register zero-extends into bits [63:32].
    {
        auto same = [](const LirOperand& d, const LirOperand& s) {
            return d.is_preg() && s.is_preg() && d.preg_val == s.preg_val;
        };
        auto same_pcopy = [&](const LirOperand& d, const LirOperand& s) {
            return same(d, s) || (d.is_spill_slot() && s.is_spill_slot() && d.spill_slot == s.spill_slot);
        };
        for (auto& block : fn_.blocks) {
            auto& ins = block->instructions;
            ins.erase(std::remove_if(ins.begin(), ins.end(), [&](const std::unique_ptr<LirInst>& p) {
                LirInst& i = *p;
                if (i.opcode == LirOpcode::ParallelCopy) {
                    if (i.defs.size() != i.uses.size()) return false;
                    size_t kept = 0;
                    for (size_t k = 0; k < i.defs.size(); ++k) {
                        bool shadowed = false;
                        for (size_t j = k + 1; j < i.defs.size(); ++j) {
                            if (same_pcopy(i.defs[k], i.defs[j])) { shadowed = true; break; }
                        }
                        if (!shadowed && same_pcopy(i.defs[k], i.uses[k])) continue;
                        i.defs[kept] = i.defs[k];
                        i.uses[kept] = i.uses[k];
                        if (k < i.def_constraints.size() && kept < i.def_constraints.size()) {
                            i.def_constraints[kept] = i.def_constraints[k];
                        }
                        if (k < i.use_constraints.size() && kept < i.use_constraints.size()) {
                            i.use_constraints[kept] = i.use_constraints[k];
                        }
                        ++kept;
                    }
                    i.defs.resize(kept);
                    i.uses.resize(kept);
                    if (i.def_constraints.size() > kept) i.def_constraints.resize(kept);
                    if (i.use_constraints.size() > kept) i.use_constraints.resize(kept);
                    return kept == 0;
                }
                if (i.opcode != LirOpcode::Mov && i.opcode != LirOpcode::Movsd && i.opcode != LirOpcode::Movss) {
                    return false;
                }
                return i.defs.size() == 1 && i.uses.size() == 1 && same(i.defs[0], i.uses[0]);
            }), ins.end());
        }
    }
    pool_constant_slots();
    if (cc_.target().is_x64()) {
        trim_unused_scratch_saves(fn_, allocated_callee_gprs, allocated_callee_xmms,
                                  cc_.kind() == CallingConvKind::Win64);
    }
}

LirOperand LinearScanAllocator::location_at(VReg v, uint32_t id, uint8_t size) const {
    if (!v.is_valid() || v.id >= vreg_pieces_.size()) return LirOperand{};
    const auto& list = vreg_pieces_[v.id];
    if (list.empty()) return LirOperand{};
    size_t k = 0;
    if (list.size() > 1) {
        auto it = std::upper_bound(list.begin(), list.end(), id,
            [this](uint32_t pos, uint32_t idx) { return pos < pieces_[idx].from; });
        if (it == list.begin()) return LirOperand{};
        k = static_cast<size_t>(it - list.begin()) - 1;
    }
    const AllocPiece& p = pieces_[list[k]];
    if (id < p.from || id > p.to) return LirOperand{};
    if (p.spilled) return LirOperand::slot(vreg_slot_[v.id], size);
    if (!p.reg.is_valid()) return LirOperand{};
    return LirOperand::preg(p.reg, size);
}

bool LinearScanAllocator::is_callee_saved(PReg reg) const {
    if (cc_.target().is_aarch64()) {
        return reg.is_gpr() ? cc_.is_callee_saved(reg.as_aarch64_gpr()) : cc_.is_callee_saved(reg.as_aarch64_fpr());
    }
    return reg.is_gpr() ? cc_.is_callee_saved(reg.as_gpr()) : cc_.is_callee_saved(reg.as_xmm());
}

void LinearScanAllocator::mark_callee_saved(PReg reg) {
    if (!is_callee_saved(reg)) return;
    if (cc_.target().is_aarch64()) {
        if (reg.is_gpr()) used_callee_gprs_ |= aarch64::reg_mask(reg.as_aarch64_gpr());
        else used_callee_xmms_ |= aarch64::reg_mask(reg.as_aarch64_fpr());
    } else {
        if (reg.is_gpr()) used_callee_gprs_ |= x64::reg_mask(reg.as_gpr());
        else used_callee_xmms_ |= x64::reg_mask(reg.as_xmm());
    }
}

void LinearScanAllocator::record_live_gcrefs() {
    // Backward walk over each block from its live-out set: at a site the
    // running set is exactly what is live after it. The site's own defs (a
    // call's result) are not live across it and uses that end at the site
    // (arguments) are not live after it. Interval position alone cannot
    // answer this: blocks are not in dominance order, so a loop body placed
    // after its exit would see the value's last use before the site.
    const size_t num_vregs = fn_.vreg_table.size();
    auto is_gcref = [&](VReg v) {
        return v.is_valid() && v.id < num_vregs && fn_.vreg_table[v.id].vreg.is_gcref;
    };
    std::vector<uint32_t> gcref_ids;
    for (uint32_t id = 0; id < num_vregs; ++id) {
        if (is_gcref(fn_.vreg_table[id].vreg)) gcref_ids.push_back(id);
    }
    std::vector<char> live(num_vregs, 0);
    for (const auto& block : fn_.blocks) {
        for (uint32_t id : gcref_ids) live[id] = 0;
        for (VReg v : liveness_.block_liveness(block.get()).live_out) {
            if (is_gcref(v)) live[v.id] = 1;
        }
        for (auto it = block->instructions.rbegin(); it != block->instructions.rend(); ++it) {
            LirInst& inst = **it;
            // A call that reaches no GC point has no stack map entry worth
            // the name: nothing walks this frame while it runs, so its roots
            // are none, and a reference held in a callee-saved register
            // across it needs no designated slot.
            if (inst.is_call() || inst.opcode == LirOpcode::Safepoint) {
                inst.live_gcrefs.clear();
                for (uint32_t id : gcref_ids) {
                    if (live[id] && !inst.no_gc_point) inst.live_gcrefs.push_back(fn_.vreg_table[id].vreg);
                }
            }
            for (const auto& d : inst.defs) {
                if (d.is_vreg() && is_gcref(d.vreg_val)) live[d.vreg_val.id] = 0;
            }
            if (inst.ignores_uses()) continue;
            auto mark_use = [&](VReg v) { if (is_gcref(v)) live[v.id] = 1; };
            for (const auto& d : inst.defs) {
                if (d.is_mem()) {
                    mark_use(d.mem_val.base_vreg);
                    mark_use(d.mem_val.index_vreg);
                }
            }
            for (const auto& u : inst.uses) {
                if (u.is_vreg()) {
                    mark_use(u.vreg_val);
                } else if (u.is_mem()) {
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
}

bool LinearScanAllocator::fpr_wider_than_callee_saved(const VReg& vreg) const {
    if (vreg.is_gpr()) return false;
    return vreg.size > (cc_.target().is_aarch64() ? 8u : 16u);
}

void run_linear_scan_regalloc(
    LirFunction& fn,
    LivenessAnalysis& liveness,
    const CallingConvention& cc
) {
    LinearScanAllocator allocator(fn, liveness, cc);
    allocator.allocate();
}

} // namespace brass::codegen
