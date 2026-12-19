#include <brass/codegen/lir_verifier.hpp>
#include <brass/target/aarch64/aarch64_registers.hpp>
#include <brass/target/x64/x64_registers.hpp>

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace brass::codegen {

std::string LirVerifyResult::format_errors() const {
    std::ostringstream ss;
    for (const std::string& e : errors) {
        ss << e << "\n";
    }
    return ss.str();
}

bool lir_verification_enabled() noexcept {
    static const bool enabled = [] {
        const char* env = std::getenv("BRASS_VERIFY_LIR");
        return env && *env && std::string_view(env) != "0";
    }();
    return enabled;
}

namespace {

enum class SlotAccessClass : uint8_t {
    Unknown = 0,
    Gpr,
    Xmm,
};

bool is_float_or_vec_opcode(LirOpcode op) noexcept {
    // Contiguous enum range [Movsd .. Vmovmskpd] minus cross-class ops handled
    // explicitly in slot_access_class().
    const auto v = static_cast<uint16_t>(op);
    return v >= static_cast<uint16_t>(LirOpcode::Movsd) &&
           v <= static_cast<uint16_t>(LirOpcode::Vmovmskpd);
}

SlotAccessClass slot_access_class(const LirInst& inst, bool is_def, size_t idx, const LirOperand& op) noexcept {
    if (op.size > 8) return SlotAccessClass::Xmm;
    switch (inst.opcode) {
        case LirOpcode::GuardExit:
        case LirOpcode::KeepAlive:
            return SlotAccessClass::Unknown;
        case LirOpcode::ParallelCopy:
            if (is_def && idx < inst.uses.size() && inst.uses[idx].is_preg()) {
                return inst.uses[idx].preg_val.is_xmm() ? SlotAccessClass::Xmm : SlotAccessClass::Gpr;
            }
            if (!is_def && idx < inst.defs.size() && inst.defs[idx].is_preg()) {
                return inst.defs[idx].preg_val.is_xmm() ? SlotAccessClass::Xmm : SlotAccessClass::Gpr;
            }
            return SlotAccessClass::Unknown;
        case LirOpcode::Movq_gx:
        case LirOpcode::Movd_gx:
        case LirOpcode::Cvtsi2sd:
        case LirOpcode::Cvtsi2sd32:
        case LirOpcode::Cvtsi2ss:
        case LirOpcode::Cvtsi2ss32:
        case LirOpcode::Cvth2ss:
            return is_def ? SlotAccessClass::Xmm : SlotAccessClass::Gpr;
        case LirOpcode::Movq_xg:
        case LirOpcode::Movd_xg:
        case LirOpcode::Cvttsd2si:
        case LirOpcode::Cvttsd2si32:
        case LirOpcode::Cvttss2si:
        case LirOpcode::Cvttss2si32:
        case LirOpcode::Cvtss2h:
        case LirOpcode::Pextrb:
        case LirOpcode::Pextrw:
        case LirOpcode::Pextrd:
        case LirOpcode::Pextrq:
        case LirOpcode::Extractps:
        case LirOpcode::Vpmovmskb:
        case LirOpcode::Vany8:
        case LirOpcode::Vany16:
        case LirOpcode::Vmovmskps:
        case LirOpcode::Vmovmskpd:
            return is_def ? SlotAccessClass::Gpr : SlotAccessClass::Xmm;
        case LirOpcode::Pinsrb:
        case LirOpcode::Pinsrw:
        case LirOpcode::Pinsrd:
        case LirOpcode::Pinsrq:
            return (!is_def && idx == 1) ? SlotAccessClass::Gpr : SlotAccessClass::Xmm;
        default:
            if (is_float_or_vec_opcode(inst.opcode)) return SlotAccessClass::Xmm;
            return SlotAccessClass::Gpr;
    }
}

bool valid_preg(PReg p, bool is_aarch64) noexcept {
    if (!p.is_valid()) return false;
    if (is_aarch64) {
        if (p.is_gpr()) return p.code <= 32; // X0..X30, SP(31), XZR(32)
        if (p.is_xmm()) return p.code < 32;  // V0..V31
        return false;
    }
    return p.code < 16; // RAX..R15 / XMM0..XMM15
}

bool is_special_gpr(uint8_t code, bool is_aarch64) noexcept {
    if (is_aarch64) {
        return code == static_cast<uint8_t>(aarch64::GPR::X29) ||
               code == static_cast<uint8_t>(aarch64::GPR::X30) ||
               code == static_cast<uint8_t>(aarch64::GPR::SP) ||
               code == static_cast<uint8_t>(aarch64::GPR::XZR);
    }
    return code == static_cast<uint8_t>(x64::GPR::RSP) ||
           code == static_cast<uint8_t>(x64::GPR::RBP);
}

bool slot_span(int32_t slot, uint8_t size, bool is_aarch64, int32_t& lo, int32_t& hi) noexcept {
    const int32_t words = (size == 32) ? 4 : (size == 16 ? 2 : 1);
    if (is_aarch64) {
        lo = slot;
        hi = slot + words - 1;
    } else {
        lo = slot - (words - 1);
        hi = slot;
    }
    return lo >= 0;
}

uint32_t bit_for_preg(PReg p) noexcept {
    if (!p.is_valid() || p.code >= 32) return 0;
    return uint32_t{1} << p.code;
}

bool is_gc_point_inst(const LirInst& inst) noexcept {
    if (inst.no_gc_point) return false;
    return inst.is_call() || inst.opcode == LirOpcode::Safepoint;
}

void bs_set(std::vector<uint64_t>& bs, size_t idx) noexcept {
    bs[idx >> 6] |= (uint64_t{1} << (idx & 63));
}

void bs_clear(std::vector<uint64_t>& bs, size_t idx) noexcept {
    bs[idx >> 6] &= ~(uint64_t{1} << (idx & 63));
}

bool bs_get(const std::vector<uint64_t>& bs, size_t idx) noexcept {
    return (bs[idx >> 6] & (uint64_t{1} << (idx & 63))) != 0;
}

} // namespace

LirVerifyResult verify_post_ra_lir(const LirFunction& fn, const CallingConvention& cc) {
    LirVerifyResult res;
    const bool is_a64 = cc.target().is_aarch64();
    const std::string fn_prefix = "LIR Function '" + fn.name + "': ";

    if (fn.blocks.empty()) {
        res.add_error(fn_prefix + "has no basic blocks.");
        return res;
    }

    const size_t nb = fn.blocks.size();
    std::unordered_map<uint32_t, size_t> block_id_to_idx;
    block_id_to_idx.reserve(nb);
    for (size_t bi = 0; bi < nb; ++bi) {
        if (!fn.blocks[bi]) {
            res.add_error(fn_prefix + "contains null LirBlock.");
            return res;
        }
        if (!block_id_to_idx.emplace(fn.blocks[bi]->id, bi).second) {
            res.add_error(fn_prefix + "duplicate LirBlock id " + std::to_string(fn.blocks[bi]->id) + ".");
        }
    }

    const size_t num_slots = fn.frame.num_spill_slots;
    std::unordered_set<int32_t> constant_slot_set;
    for (const auto& [slot, _] : fn.frame.constant_slots) {
        constant_slot_set.insert(slot);
        if (slot < 0 || static_cast<size_t>(slot) >= num_slots) {
            res.add_error(fn_prefix + "constant spill slot " + std::to_string(slot) + " is out of range.");
        } else if (static_cast<size_t>(slot) < fn.frame.spill_slot_is_gcref.size() &&
                   fn.frame.spill_slot_is_gcref[static_cast<size_t>(slot)]) {
            res.add_error(fn_prefix + "constant spill slot " + std::to_string(slot) + " is also marked as a GC ref.");
        }
    }

    auto slot_is_gcref = [&](int32_t slot) noexcept -> bool {
        return slot >= 0 && static_cast<size_t>(slot) < fn.frame.spill_slot_is_gcref.size() &&
               fn.frame.spill_slot_is_gcref[static_cast<size_t>(slot)];
    };

    // Check spilled VReg assignments against GC-ref spill-slot flags (d431343c class):
    // a float/vector or non-GC-ref VReg must never share a spill slot marked as a GC ref,
    // and every spilled GC-ref VReg must sit in a GC-ref spill slot.
    for (const VRegInfo& vi : fn.vreg_table) {
        if (!vi.is_spilled || vi.assigned_spill_slot < 0) continue;
        int32_t lo = 0, hi = 0;
        if (!slot_span(vi.assigned_spill_slot, vi.vreg.size, is_a64, lo, hi) ||
            static_cast<size_t>(hi) >= num_slots) {
            res.add_error(fn_prefix + "spilled VReg %v" + std::to_string(vi.vreg.id) + " slot " +
                          std::to_string(vi.assigned_spill_slot) + " is out of frame bounds.");
            continue;
        }
        if (vi.vreg.is_gcref) {
            if (!slot_is_gcref(vi.assigned_spill_slot)) {
                res.add_error(fn_prefix + "GC-ref VReg %v" + std::to_string(vi.vreg.id) +
                              " is assigned non-GC-ref spill slot " +
                              std::to_string(vi.assigned_spill_slot) + ".");
            }
        } else {
            for (int32_t s = lo; s <= hi; ++s) {
                if (slot_is_gcref(s)) {
                    res.add_error(fn_prefix + "non-GC-ref VReg %v" + std::to_string(vi.vreg.id) +
                                  " shares GC-ref spill slot " + std::to_string(s) + ".");
                }
            }
        }
    }

    const uint32_t callee_gprs = cc.callee_saved_gpr_mask();
    const uint32_t callee_xmms = cc.callee_saved_xmm_mask();
    const uint32_t caller_gprs = cc.caller_saved_gpr_mask();
    const uint32_t caller_xmms = cc.caller_saved_xmm_mask();
    const uint32_t saved_gprs = fn.frame.saved_callee_gprs | fn.forced_saved_gprs | fn.reserved_gprs;
    const uint32_t saved_xmms = fn.frame.saved_callee_xmms;

    // Pass 1: Structural checks on operands, spill slots, labels, and callee-saved masks.
    std::vector<uint8_t> slot_ever_written(num_slots, 0);
    for (int32_t cs : constant_slot_set) {
        if (cs >= 0 && static_cast<size_t>(cs) < num_slots) slot_ever_written[static_cast<size_t>(cs)] = 1;
    }

    for (size_t bi = 0; bi < nb; ++bi) {
        const LirBlock& blk = *fn.blocks[bi];
        const std::string blk_prefix = fn_prefix + "Block '" + blk.name + "' (id " + std::to_string(blk.id) + "): ";

        for (const LirBlock* succ : blk.successors) {
            if (!succ || !block_id_to_idx.count(succ->id)) {
                res.add_error(blk_prefix + "successor block pointer is missing from function.");
            }
        }
        for (const LirBlock* pred : blk.predecessors) {
            if (!pred || !block_id_to_idx.count(pred->id)) {
                res.add_error(blk_prefix + "predecessor block pointer is missing from function.");
            }
        }

        for (size_t ii = 0; ii < blk.instructions.size(); ++ii) {
            const LirInst* inst_ptr = blk.instructions[ii].get();
            if (!inst_ptr) {
                res.add_error(blk_prefix + "contains null LirInst.");
                continue;
            }
            const LirInst& inst = *inst_ptr;
            auto where = [&]() {
                return blk_prefix + "inst #" + std::to_string(ii) + " (" + to_string(inst) + "): ";
            };

            if (inst.opcode == LirOpcode::ParallelCopy && inst.defs.size() != inst.uses.size()) {
                res.add_error(where() + "ParallelCopy defs/uses count mismatch.");
            }

            auto check_operand = [&](const LirOperand& op, bool is_def, size_t idx) {
                if (op.is_vreg()) {
                    res.add_error(where() + "unallocated VReg operand %v" + std::to_string(op.vreg_val.id) +
                                  " remains after register allocation.");
                    return;
                }
                if (op.is_mem()) {
                    if (op.mem_val.base_vreg.is_valid()) {
                        res.add_error(where() + "unallocated base VReg in memory operand.");
                    }
                    if (op.mem_val.index_vreg.is_valid()) {
                        res.add_error(where() + "unallocated index VReg in memory operand.");
                    }
                    if (op.mem_val.base_preg.is_valid() && !valid_preg(op.mem_val.base_preg, is_a64)) {
                        res.add_error(where() + "invalid base PReg in memory operand.");
                    }
                    if (op.mem_val.index_preg.is_valid() && !valid_preg(op.mem_val.index_preg, is_a64)) {
                        res.add_error(where() + "invalid index PReg in memory operand.");
                    }
                    return;
                }
                if (op.is_preg()) {
                    if (!valid_preg(op.preg_val, is_a64)) {
                        res.add_error(where() + "invalid PReg code " + std::to_string(op.preg_val.code) + ".");
                        return;
                    }
                    if (is_def && op.preg_val.is_gpr() && !is_special_gpr(op.preg_val.code, is_a64)) {
                        const uint32_t bit = bit_for_preg(op.preg_val);
                        if ((bit & fn.reserved_gprs) && !(bit & fn.forced_saved_gprs)) {
                            res.add_error(where() + "writes reserved GPR without forced_saved_gprs.");
                        }
                        if ((bit & callee_gprs) && !(bit & saved_gprs)) {
                            res.add_error(where() + "writes callee-saved GPR without saving it in frame.");
                        }
                    } else if (is_def && op.preg_val.is_xmm()) {
                        const uint32_t bit = bit_for_preg(op.preg_val);
                        if ((bit & callee_xmms) && !(bit & saved_xmms)) {
                            res.add_error(where() + "writes callee-saved XMM/FPR without saving it in frame.");
                        }
                    }
                    return;
                }
                if (op.is_spill_slot()) {
                    int32_t lo = 0, hi = 0;
                    if (!slot_span(op.spill_slot, op.size, is_a64, lo, hi) ||
                        static_cast<size_t>(hi) >= num_slots) {
                        res.add_error(where() + "spill slot " + std::to_string(op.spill_slot) +
                                      " (size " + std::to_string(op.size) + ") is out of frame bounds (" +
                                      std::to_string(num_slots) + ").");
                        return;
                    }
                    if (is_def) {
                        for (int32_t s = lo; s <= hi; ++s) {
                            if (constant_slot_set.count(s)) {
                                res.add_error(where() + "writes to constant spill slot " + std::to_string(s) + ".");
                            }
                            slot_ever_written[static_cast<size_t>(s)] = 1;
                        }
                    }
                    const SlotAccessClass cls = slot_access_class(inst, is_def, idx, op);
                    // LinearScanAllocator::direct_slot_copy intentionally folds 8-byte
                    // Movq_gx / Movq_xg (bitcasting NaN-boxed f64 bits of a tagged value)
                    // directly into 8-byte Movsd on the spill slot.
                    const bool is_raw_64b_movsd =
                        inst.opcode == LirOpcode::Movsd && op.size == 8 &&
                        inst.defs.size() == 1 && inst.uses.size() == 1 &&
                        ((is_def && inst.uses[0].is_preg() && inst.uses[0].preg_val.is_xmm()) ||
                         (!is_def && inst.defs[0].is_preg() && inst.defs[0].preg_val.is_xmm()));
                    for (int32_t s = lo; s <= hi; ++s) {
                        if (!slot_is_gcref(s)) continue;
                        if (op.size > 8) {
                            res.add_error(where() + "wide (" + std::to_string(op.size) +
                                          "-byte) access overlaps GC-ref spill slot " + std::to_string(s) + ".");
                        } else if (cls == SlotAccessClass::Xmm && !is_raw_64b_movsd) {
                            res.add_error(where() + "XMM/FPR instruction accesses GC-ref spill slot " +
                                          std::to_string(s) + ".");
                        }
                    }
                    return;
                }
                if (op.is_label() && (inst.opcode == LirOpcode::Jmp || inst.opcode == LirOpcode::Jcc ||
                                      inst.opcode == LirOpcode::Call)) {
                    if (!block_id_to_idx.count(op.label_id)) {
                        res.add_error(where() + "branch target label " + std::to_string(op.label_id) +
                                      " does not match any block in function.");
                    }
                }
            };

            for (size_t i = 0; i < inst.defs.size(); ++i) check_operand(inst.defs[i], true, i);
            for (size_t i = 0; i < inst.uses.size(); ++i) check_operand(inst.uses[i], false, i);

            // Check explicit clobber masks against callee-saved save masks (outside calls, which save/restore via ABI).
            const uint32_t unsaved_clob_gpr = (inst.clobbered_gprs & callee_gprs) & ~saved_gprs;
            if (unsaved_clob_gpr != 0 && !inst.is_call()) {
                res.add_error(where() + "clobbers unsaved callee-saved GPR mask.");
            }
            const uint32_t unsaved_clob_xmm = (inst.clobbered_xmms & callee_xmms) & ~saved_xmms;
            if (unsaved_clob_xmm != 0 && !inst.is_call()) {
                res.add_error(where() + "clobbers unsaved callee-saved XMM/FPR mask.");
            }
        }
    }

    if (!res.ok) return res;

    // Pass 2: Forward dataflow tracking explicitly clobbered physical registers
    // and written spill slots. A register explicitly killed by `clobbered_*` or
    // by a call's caller-saved kill mask cannot be read before being re-defined.
    std::unordered_set<uint32_t> resume_block_ids;
    for (const auto& [_, blk_id] : fn.resume_entries) resume_block_ids.insert(blk_id);

    // Track per-block may-be-clobbered GPR/XMM masks (1 = clobbered since last def on some path)
    // and may-be-written spill-slot bitset.
    const size_t slot_words = (num_slots + 63) / 64;
    std::vector<uint32_t> clob_gpr_in(nb, 0);
    std::vector<uint32_t> clob_xmm_in(nb, 0);
    std::vector<std::vector<uint64_t>> slot_written_in(nb, std::vector<uint64_t>(slot_words, 0));
    std::vector<uint8_t> reachable(nb, 0);
    std::vector<uint8_t> in_work(nb, 0);
    std::vector<size_t> work;

    // Constant slots are pre-initialized before entry.
    auto init_constant_slots = [&](std::vector<uint64_t>& bs) {
        for (int32_t cs : constant_slot_set) {
            if (cs >= 0 && static_cast<size_t>(cs) < num_slots) bs_set(bs, static_cast<size_t>(cs));
        }
    };

    auto seed_block = [&](size_t bi) {
        if (!reachable[bi]) {
            reachable[bi] = 1;
            init_constant_slots(slot_written_in[bi]);
        }
        if (!in_work[bi]) {
            in_work[bi] = 1;
            work.push_back(bi);
        }
    };
    seed_block(0);
    for (size_t bi = 0; bi < nb; ++bi) {
        if (fn.blocks[bi]->is_landing_pad) {
            seed_block(bi);
        } else if (resume_block_ids.count(fn.blocks[bi]->id)) {
            seed_block(bi);
            // Resume entries are entered from an external deopt/OSR trampoline
            // that populates their live spill slots before branching in.
            for (size_t s = 0; s < num_slots; ++s) bs_set(slot_written_in[bi], s);
        }
    }

    auto transfer_fwd = [&](const LirInst& inst, uint32_t& cg, uint32_t& cx, std::vector<uint64_t>& sw) {
        if (inst.opcode == LirOpcode::GuardExit) {
            return;
        }
        // Apply clobbers before defs (a call clobbers caller-saved regs, then defines its return reg).
        cg |= inst.clobbered_gprs;
        cx |= inst.clobbered_xmms;
        if (inst.is_call()) {
            cg |= caller_gprs;
            cx |= caller_xmms;
        }
        // Special regs (SP/FP/XZR/LR) and reserved regs are never considered clobbered.
        if (is_a64) {
            cg &= ~((uint32_t{1} << 29) | (uint32_t{1} << 30) | (uint32_t{1} << 31) | fn.reserved_gprs);
        } else {
            cg &= ~((uint32_t{1} << static_cast<uint8_t>(x64::GPR::RSP)) |
                    (uint32_t{1} << static_cast<uint8_t>(x64::GPR::RBP)) | fn.reserved_gprs);
        }
        for (const LirOperand& d : inst.defs) {
            if (d.is_preg()) {
                const uint32_t b = bit_for_preg(d.preg_val);
                if (d.preg_val.is_gpr()) cg &= ~b;
                else if (d.preg_val.is_xmm()) cx &= ~b;
            } else if (d.is_spill_slot()) {
                int32_t lo = 0, hi = 0;
                if (slot_span(d.spill_slot, d.size, is_a64, lo, hi)) {
                    for (int32_t s = lo; s <= hi && static_cast<size_t>(s) < num_slots; ++s) {
                        bs_set(sw, static_cast<size_t>(s));
                    }
                }
            }
        }
    };

    std::vector<uint64_t> cur_sw(slot_words, 0);
    auto propagate_edge = [&](const LirBlock* succ, uint32_t cg, uint32_t cx, const std::vector<uint64_t>& sw) {
        if (!succ) return;
        const auto sit = block_id_to_idx.find(succ->id);
        if (sit == block_id_to_idx.end()) return;
        const size_t si = sit->second;
        // Landing pads and resume entries have their own ABI register state;
        // still propagate written spill slots across unwind edges.
        const uint32_t edge_cg = (succ->is_landing_pad || resume_block_ids.count(succ->id)) ? 0u : cg;
        const uint32_t edge_cx = (succ->is_landing_pad || resume_block_ids.count(succ->id)) ? 0u : cx;
        bool changed = !reachable[si];
        reachable[si] = 1;
        if ((clob_gpr_in[si] | edge_cg) != clob_gpr_in[si]) {
            clob_gpr_in[si] |= edge_cg;
            changed = true;
        }
        if ((clob_xmm_in[si] | edge_cx) != clob_xmm_in[si]) {
            clob_xmm_in[si] |= edge_cx;
            changed = true;
        }
        for (size_t w = 0; w < slot_words; ++w) {
            const uint64_t merged = slot_written_in[si][w] | sw[w];
            if (merged != slot_written_in[si][w]) {
                slot_written_in[si][w] = merged;
                changed = true;
            }
        }
        if (changed && !in_work[si]) {
            in_work[si] = 1;
            work.push_back(si);
        }
    };
    while (!work.empty()) {
        const size_t bi = work.back();
        work.pop_back();
        in_work[bi] = 0;

        uint32_t cg = clob_gpr_in[bi];
        uint32_t cx = clob_xmm_in[bi];
        cur_sw = slot_written_in[bi];
        const LirBlock& blk = *fn.blocks[bi];
        std::unordered_set<uint32_t> mid_block_targets;
        for (size_t ii = 0; ii < blk.instructions.size(); ++ii) {
            const LirInst* ip = blk.instructions[ii].get();
            if (!ip) continue;
            // Mid-block Jcc (e.g., guard exit branch before later calls) leaves
            // the block with the state BEFORE subsequent instructions run.
            if (ip->opcode == LirOpcode::Jcc && ii + 1 < blk.instructions.size()) {
                for (const LirOperand& u : ip->uses) {
                    if (u.is_label()) {
                        if (const auto sit = block_id_to_idx.find(u.label_id); sit != block_id_to_idx.end()) {
                            propagate_edge(fn.blocks[sit->second].get(), cg, cx, cur_sw);
                            mid_block_targets.insert(u.label_id);
                        }
                    }
                }
            }
            transfer_fwd(*ip, cg, cx, cur_sw);
        }
        for (const LirBlock* succ : blk.successors) {
            if (!succ || mid_block_targets.count(succ->id)) continue;
            propagate_edge(succ, cg, cx, cur_sw);
        }
    }

    // Pass 3: Backward liveness over GC-ref spill slots to independently verify
    // every live GC-ref slot at a GC point is covered in `inst.live_gcrefs`.
    std::vector<std::vector<uint64_t>> gc_slot_live_in(nb, std::vector<uint64_t>(slot_words, 0));
    std::vector<std::vector<uint64_t>> gc_slot_live_out(nb, std::vector<uint64_t>(slot_words, 0));
    auto mark_inst_gc_slot_liveness = [&](const LirInst& inst, std::vector<uint64_t>& live) {
        for (const LirOperand& d : inst.defs) {
            if (d.is_spill_slot() && slot_is_gcref(d.spill_slot)) {
                bs_clear(live, static_cast<size_t>(d.spill_slot));
            }
        }
        if (inst.ignores_uses()) return;
        for (const LirOperand& u : inst.uses) {
            if (u.is_spill_slot() && slot_is_gcref(u.spill_slot)) {
                bs_set(live, static_cast<size_t>(u.spill_slot));
            }
        }
    };
    if (num_slots > 0) {
        bool changed = true;
        std::vector<uint64_t> tmp(slot_words, 0);
        while (changed) {
            changed = false;
            for (size_t bi = nb; bi-- > 0;) {
                if (!reachable[bi]) continue;
                std::fill(tmp.begin(), tmp.end(), 0);
                for (const LirBlock* succ : fn.blocks[bi]->successors) {
                    if (!succ) continue;
                    const auto sit = block_id_to_idx.find(succ->id);
                    if (sit == block_id_to_idx.end()) continue;
                    for (size_t w = 0; w < slot_words; ++w) tmp[w] |= gc_slot_live_in[sit->second][w];
                }
                gc_slot_live_out[bi] = tmp;
                const auto& insts = fn.blocks[bi]->instructions;
                for (size_t ii = insts.size(); ii-- > 0;) {
                    if (insts[ii]) mark_inst_gc_slot_liveness(*insts[ii], tmp);
                }
                for (size_t w = 0; w < slot_words; ++w) {
                    if (tmp[w] != gc_slot_live_in[bi][w]) {
                        gc_slot_live_in[bi][w] = tmp[w];
                        changed = true;
                    }
                }
            }
        }
    }

    // Pass 4: Check clobbered-reg reads, unwritten-slot reads, and GC stack maps.
    for (size_t bi = 0; bi < nb; ++bi) {
        if (!reachable[bi]) continue;
        const LirBlock& blk = *fn.blocks[bi];
        const std::string blk_prefix = fn_prefix + "Block '" + blk.name + "' (id " + std::to_string(blk.id) + "): ";

        // Precompute gc_slot_live_after for each instruction in this block.
        std::vector<std::vector<uint64_t>> live_after_gc_slots;
        if (num_slots > 0) {
            live_after_gc_slots.resize(blk.instructions.size());
            std::vector<uint64_t> live = gc_slot_live_out[bi];
            for (size_t ii = blk.instructions.size(); ii-- > 0;) {
                live_after_gc_slots[ii] = live;
                if (blk.instructions[ii]) mark_inst_gc_slot_liveness(*blk.instructions[ii], live);
            }
        }

        uint32_t cg = clob_gpr_in[bi];
        uint32_t cx = clob_xmm_in[bi];
        cur_sw = slot_written_in[bi];

        for (size_t ii = 0; ii < blk.instructions.size(); ++ii) {
            const LirInst& inst = *blk.instructions[ii];
            auto where = [&]() {
                return blk_prefix + "inst #" + std::to_string(ii) + " (" + to_string(inst) + "): ";
            };

            auto check_read_preg = [&](PReg p) {
                if (!p.is_valid()) return;
                const uint32_t b = bit_for_preg(p);
                if (p.is_gpr() && !is_special_gpr(p.code, is_a64) && (cg & b)) {
                    res.add_error(where() + "reads GPR " + std::to_string(p.code) +
                                  " that was clobbered on a reaching path without being redefined.");
                } else if (p.is_xmm() && (cx & b)) {
                    res.add_error(where() + "reads XMM/FPR " + std::to_string(p.code) +
                                  " that was clobbered on a reaching path without being redefined.");
                }
            };

            if (!inst.ignores_uses()) {
                for (const LirOperand& d : inst.defs) {
                    if (d.is_mem()) {
                        check_read_preg(d.mem_val.base_preg);
                        check_read_preg(d.mem_val.index_preg);
                    }
                }
                for (const LirOperand& u : inst.uses) {
                    if (u.is_preg()) {
                        check_read_preg(u.preg_val);
                    } else if (u.is_mem()) {
                        check_read_preg(u.mem_val.base_preg);
                        check_read_preg(u.mem_val.index_preg);
                    } else if (u.is_spill_slot()) {
                        int32_t lo = 0, hi = 0;
                        if (slot_span(u.spill_slot, u.size, is_a64, lo, hi)) {
                            for (int32_t s = lo; s <= hi && static_cast<size_t>(s) < num_slots; ++s) {
                                if (!bs_get(cur_sw, static_cast<size_t>(s))) {
                                    res.add_error(where() + "reads spill slot " + std::to_string(s) +
                                                  " that has never been written on any reaching path.");
                                }
                            }
                        }
                    }
                }
            }

            if (is_gc_point_inst(inst)) {
                std::unordered_set<int32_t> rooted_slots;
                for (const VReg& v : inst.live_gcrefs) {
                    if (!v.is_valid() || v.id >= fn.vreg_table.size()) {
                        res.add_error(where() + "live_gcrefs references invalid VReg %v" + std::to_string(v.id) + ".");
                        continue;
                    }
                    const VRegInfo& info = fn.vreg_table[v.id];
                    if (!info.vreg.is_gcref) {
                        res.add_error(where() + "live_gcrefs contains non-gcref VReg %v" + std::to_string(v.id) + ".");
                        continue;
                    }
                    if (info.is_spilled) {
                        const int32_t slot = info.assigned_spill_slot;
                        if (slot < 0 || static_cast<size_t>(slot) >= num_slots) {
                            res.add_error(where() + "live_gcref %v" + std::to_string(v.id) +
                                          " assigned out-of-range spill slot " + std::to_string(slot) + ".");
                        } else {
                            if (!slot_is_gcref(slot)) {
                                res.add_error(where() + "live_gcref %v" + std::to_string(v.id) +
                                              " spill slot " + std::to_string(slot) + " is not marked is_gcref.");
                            }
                            if (constant_slot_set.count(slot)) {
                                res.add_error(where() + "live_gcref %v" + std::to_string(v.id) +
                                              " uses constant spill slot " + std::to_string(slot) + ".");
                            }
                            rooted_slots.insert(slot);
                        }
                    } else {
                        if (!info.assigned_preg.is_valid() || !info.assigned_preg.is_gpr()) {
                            res.add_error(where() + "live_gcref %v" + std::to_string(v.id) +
                                          " has no valid GPR or spill slot.");
                        } else {
                            const uint32_t bit = bit_for_preg(info.assigned_preg);
                            if (!(bit & callee_gprs)) {
                                res.add_error(where() + "live_gcref %v" + std::to_string(v.id) +
                                              " lives in non-callee-saved GPR " +
                                              std::to_string(info.assigned_preg.code) + " across GC point.");
                            } else if (!(bit & saved_gprs)) {
                                res.add_error(where() + "live_gcref %v" + std::to_string(v.id) +
                                              " lives in unsaved callee-saved GPR " +
                                              std::to_string(info.assigned_preg.code) + ".");
                            }
                        }
                    }
                }

                // Reverse check: every GC-ref spill slot live across this GC point
                // (written before and read after) must be present in live_gcrefs.
                if (num_slots > 0) {
                    for (size_t s = 0; s < num_slots; ++s) {
                        if (!slot_is_gcref(static_cast<int32_t>(s))) continue;
                        if (bs_get(live_after_gc_slots[ii], s) && bs_get(cur_sw, s) &&
                            !rooted_slots.count(static_cast<int32_t>(s))) {
                            res.add_error(where() + "GC-ref spill slot " + std::to_string(s) +
                                          " is live across GC point but missing from live_gcrefs.");
                        }
                    }
                }
            }

            transfer_fwd(inst, cg, cx, cur_sw);
        }
    }

    return res;
}

} // namespace brass::codegen
