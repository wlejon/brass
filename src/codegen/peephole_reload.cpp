// Repeated spill reloads into one scratch register (PeepholeOptimizer::
// reuse_scratch_reloads).
//
// The rewriter (linear_scan_rewrite.cpp) reloads a spilled operand into a
// reserved scratch register at every instruction that reads it, so a value
// spilled for its whole life (a function-wide base pointer: a module's IC
// table, kept across calls when the three SysV callee-saved registers are
// taken) is reloaded at each use, often several times in a row with nothing
// in between that could change it: `mov -0x68(%rbp),%r10; mov 0x96868(%r10),
// %r9; mov -0x68(%rbp),%r10; mov 0x96848(%r10),%rsi`. A later reload of the
// same slot into the same register, with the same width, is the value the
// register already holds when neither was written since; it is dropped.
// A spill of the scratch counts as a reload does: a spilled value is defined
// in a scratch and stored, and read back for the instruction after.
//
// The soundness of that rests on knowing every write to the scratch
// registers, including the ones no LIR operand names. Those were audited
// (emit_*.cpp, emit_context.cpp, emit_parallel_copy.cpp, x64_frame.cpp, the
// x64 encoders; aarch64_emit*.cpp, aarch64_frame.cpp):
//   x64     R10  only the cycle temporary of a ParallelCopy
//           R11  memory-to-memory moves (Mov, Mov32, narrow stores from
//                memory), the Fabs mask, a GuardExit's record, an exit
//                stub's stack arguments, a ParallelCopy's memory moves
//           R15  none (the rewriter's third use scratch where an instruction
//                needs one, else an allocatable register: always a LIR def)
//           XMM14  a ParallelCopy's cycle temporary, and Fabs's mask when dst
//                  is XMM15
//           XMM15  memory-to-memory moves (Movsd, Movss, Movups, Vmovups, a
//                  ParallelCopy's memory moves), and Fabs's mask
//   AArch64 X14, X12       none (X14 permanent rewrite scratch, X12 3rd rewrite scratch; X15/X16/X17 untracked)
//           V28, V29, V26  none (V28/V29 permanent rewrite scratches, V26 3rd rewrite scratch; V27/V30/V31 untracked)
// A call, safepoint, guard exit, parallel copy, write barrier or trap ends
// every tracked value, as does an instruction that may enter mid-block
// (resume_id) or that stores relative to the frame or stack pointer other
// than through a spill-slot operand. Blocks start empty: nothing is assumed
// about what a predecessor left in a scratch register.

#include <brass/codegen/peephole.hpp>
#include <brass/codegen/lir_flags.hpp>
#include <brass/target/x64/x64_operands.hpp>
#include <array>
#include <cstdlib>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brass::codegen {

namespace {

using Held = PeepholeOptimizer::ScratchHeld;

bool in_memory(const LirOperand& op) { return op.is_mem() || op.is_spill_slot(); }

// A 32-bit instruction whose single register result zero-extends bits 32..63
// on both x86-64 (writing a 32-bit GPR) and AArch64 (writing a W register):
// when spilled by an 8-byte Mov, the whole 64-bit spill slot holds that
// zero-extended 32-bit value, so a later Mov32 reload into the same scratch
// is already satisfied.
bool is_zero_ext32_def(const LirInst& inst, PReg reg) noexcept {
    if (inst.defs.size() != 1 || !inst.defs[0].is_preg() || inst.defs[0].preg_val != reg) return false;
    switch (inst.opcode) {
        case LirOpcode::Mov32:
        case LirOpcode::Add32:
        case LirOpcode::Sub32:
        case LirOpcode::Imul32:
        case LirOpcode::And32:
        case LirOpcode::Or32:
        case LirOpcode::Xor32:
        case LirOpcode::Shl32:
        case LirOpcode::Shr32:
        case LirOpcode::Sar32:
        case LirOpcode::Ror32:
        case LirOpcode::Shrd32:
        case LirOpcode::Movzx8:
        case LirOpcode::Movzx16:
            return true;
        default:
            return false;
    }
}

// The instructions after which no scratch register is assumed to hold
// anything: they run code the LIR does not describe (a call, the runtime, an
// exit record built in R11) or are reached from elsewhere.
bool ends_all(const LirInst& inst) {
    if (inst.is_call() || inst.resume_id != 0 || is_atomic_lir(inst.opcode)) return true;
    // A safepoint of any kind may let a moving collection rewrite the root
    // a spill slot holds, leaving the register's copy stale; and a clobber
    // mask may name a tracked scratch without a LIR def for it.
    if (inst.safepoint_id != 0 || inst.clobbered_gprs != 0 || inst.clobbered_xmms != 0) return true;
    switch (inst.opcode) {
        case LirOpcode::Safepoint:
        case LirOpcode::GuardExit:
        case LirOpcode::ParallelCopy:
        case LirOpcode::WriteBarrier:
        case LirOpcode::Trap:
        case LirOpcode::Ret:
            return true;
        default:
            return false;
    }
}

bool aliases_slot_mem(const LirOperand& d, int32_t slot, PReg fp, PReg sp) noexcept {
    if (d.is_spill_slot() && (d.spill_slot == slot || d.size > 8)) return true;
    if (d.is_mem()) {
        const auto& m = d.mem_val;
        if (m.base_preg == fp || m.base_preg == sp || m.index_preg == fp || m.index_preg == sp ||
            (!m.base_preg.is_valid() && !m.index_preg.is_valid() && m.rip_symbol.empty())) {
            return true;
        }
    }
    return false;
}

}  // namespace

// Which blocks are entered only by falling through from the block laid out
// just before them: no branch anywhere names them, they are not the entry,
// a resume entry, a landing pad or a call's unwind target, their recorded
// predecessors (where kept) are that block alone, and the block before them ends
// in a conditional branch (a guard's `jcc` to its exit), a jump to them, or
// no terminator at all. What a scratch register holds at the end of the one
// block before is what it holds at their start.
static std::vector<char> fallthrough_only(const LirFunction& fn) {
    const size_t n = fn.blocks.size();
    std::vector<char> only(n, 0);
    std::unordered_map<uint32_t, uint32_t> branch_refs;   // block id -> branches naming it
    std::unordered_set<uint32_t> unwind_targets;
    for (const auto& b : fn.blocks) {
        for (const auto& inst : b->instructions) {
            if (!inst) continue;
            if (inst->is_branch()) {
                for (const auto& u : inst->uses) {
                    if (u.is_label()) ++branch_refs[u.label_id];
                }
            }
            if (inst->unwind_block_id != UINT32_MAX) unwind_targets.insert(inst->unwind_block_id);
        }
    }
    // A resume entry (a deopt or suspension resuming here) is entered from
    // outside, like a landing pad.
    for (const auto& rp : fn.resume_entries) unwind_targets.insert(rp.second);
    for (size_t k = 1; k < n; ++k) {
        const LirBlock& prev = *fn.blocks[k - 1];
        const LirBlock& cur = *fn.blocks[k];
        if (cur.is_landing_pad || unwind_targets.count(cur.id)) continue;
        // The CFG edges, where kept, must agree: one predecessor, the block before.
        if (!cur.predecessors.empty() && (cur.predecessors.size() != 1 || cur.predecessors[0] != &prev)) continue;
        const LirInst* last = nullptr;
        for (auto it = prev.instructions.rbegin(); it != prev.instructions.rend(); ++it) {
            if (*it) {
                last = it->get();
                break;
            }
        }
        uint32_t refs = 0;
        if (auto it = branch_refs.find(cur.id); it != branch_refs.end()) refs = it->second;
        bool falls_in = false;
        if (!last || !last->is_terminator()) {
            falls_in = refs == 0;
        } else if (last->opcode == LirOpcode::Jcc) {
            uint32_t tail_jcc_refs = 0;
            for (auto it = prev.instructions.rbegin(); it != prev.instructions.rend(); ++it) {
                if (!*it) continue;
                if ((*it)->opcode != LirOpcode::Jcc) break;
                for (const auto& u : (*it)->uses) {
                    if (u.is_label() && u.label_id == cur.id) ++tail_jcc_refs;
                }
            }
            falls_in = refs == tail_jcc_refs;
        } else if (last->opcode == LirOpcode::Jmp && !last->uses.empty() && last->uses[0].is_label() &&
                   last->uses[0].label_id == cur.id) {
            falls_in = refs == 1;
        }
        only[k] = falls_in ? 1 : 0;
    }
    return only;
}

bool PeepholeOptimizer::is_untracked_emitter_scratch(PReg reg) const noexcept {
    if (!reg.is_valid()) return true;
    if (fn_.calling_conv.target().is_aarch64()) {
        return reg.is_gpr() ? (reg.code == 15 || reg.code == 16 || reg.code == 17)
                          : (reg.code == 27 || reg.code == 30 || reg.code == 31);
    }
    return false;
}

bool PeepholeOptimizer::implicitly_clobbers_scratch(const LirInst& inst, PReg reg) const noexcept {
    if (ends_all(inst)) return true;
    if (fn_.calling_conv.target().is_aarch64()) {
        return is_untracked_emitter_scratch(reg);
    }
    const bool is_fp_mask = inst.opcode == LirOpcode::Fabs32 || inst.opcode == LirOpcode::Fabs64 ||
                            inst.opcode == LirOpcode::Fneg || inst.opcode == LirOpcode::Fneg32;
    if (reg == PReg::xmm(x64::XMM::XMM14)) {
        return is_fp_mask;
    }
    const bool mem_to_mem_or_imm_fp = !inst.defs.empty() && !inst.uses.empty() && in_memory(inst.defs[0]) &&
                                      (in_memory(inst.uses[0]) || inst.uses[0].is_imm_float());
    if (reg == PReg::xmm(x64::XMM::XMM15)) {
        return is_fp_mask || mem_to_mem_or_imm_fp;
    }
    if (reg == PReg::gpr(x64::GPR::R11)) {
        const bool gpr_mem_helper = !inst.defs.empty() && !inst.uses.empty() && in_memory(inst.defs[0]) &&
                                    !inst.uses[0].is_preg() && !inst.uses[0].is_imm_int();
        return is_fp_mask || gpr_mem_helper;
    }
    return false;
}

bool PeepholeOptimizer::reuse_scratch_reloads() {
    const bool a64 = fn_.calling_conv.target().is_aarch64();
    std::array<Held, 6> held;
    if (a64) {
        held = {Held{PReg::aarch64_gpr(aarch64::GPR::X14)}, Held{PReg::aarch64_gpr(aarch64::GPR::X12)},
                Held{PReg::aarch64_fpr(aarch64::FPR::V28)}, Held{PReg::aarch64_fpr(aarch64::FPR::V29)},
                Held{PReg::aarch64_fpr(aarch64::FPR::V26)}, Held{PReg{}}};
    } else {
        held = {Held{PReg::gpr(x64::GPR::R10)},   Held{PReg::gpr(x64::GPR::R11)},
                Held{PReg::gpr(x64::GPR::R15)},   Held{PReg::gpr(x64::GPR::R14)},
                Held{PReg::xmm(x64::XMM::XMM14)}, Held{PReg::xmm(x64::XMM::XMM15)}};
    }
    const PReg r11 = a64 ? PReg{} : PReg::gpr(x64::GPR::R11);
    const PReg fp = a64 ? PReg::aarch64_gpr(aarch64::GPR::X29) : PReg::gpr(x64::GPR::RBP);
    const PReg sp = a64 ? PReg::aarch64_gpr(aarch64::GPR::SP) : PReg::gpr(x64::GPR::RSP);
    auto forget_all = [&] {
        for (Held& h : held) {
            h.slot = -1;
            h.zero_ext32 = false;
        }
    };

    const std::vector<char> inherits = fallthrough_only(fn_);
    bool changed = false;
    for (size_t bi = 0; bi < fn_.blocks.size(); ++bi) {
        LirBlock& block = *fn_.blocks[bi];
        if (!inherits[bi]) forget_all();
        if (reuse_scratch_reloads_block(block, held, r11, fp, sp)) changed = true;
    }
    return changed;
}

bool PeepholeOptimizer::reuse_scratch_reloads_block(LirBlock& block, std::array<ScratchHeld, 6>& held, PReg r11,
                                                     PReg fp, PReg sp) {
    (void)r11;
    std::array<bool, 6> last_zero_ext32{};
    auto forget_all = [&] {
        for (size_t k = 0; k < held.size(); ++k) {
            held[k].slot = -1;
            held[k].zero_ext32 = false;
            last_zero_ext32[k] = false;
        }
    };
    bool changed = false;
    const size_t n = block.instructions.size();
    for (size_t i = 0; i < n; ++i) {
        if (!block.instructions[i]) continue;
        LirInst& inst = *block.instructions[i];

        // A plain 8-byte (Mov / Movsd), 4-byte (Mov32), or 16/32-byte vector reload of a slot.
        Held* reload = nullptr;
        const bool is_one_slot_load =
            inst.defs.size() == 1 && inst.uses.size() == 1 && inst.defs[0].is_preg() &&
            inst.uses[0].is_spill_slot() && inst.safepoint_id == 0 && inst.resume_id == 0 &&
            !inst.is_patchable && inst.clobbered_gprs == 0 && inst.clobbered_xmms == 0;
        const bool is_64_load =
            is_one_slot_load &&
            (inst.opcode == LirOpcode::Mov || inst.opcode == LirOpcode::Movsd) &&
            inst.defs[0].size == 8 && inst.uses[0].size == 8;
        const bool is_32_load =
            is_one_slot_load &&
            inst.opcode == LirOpcode::Mov32 && inst.defs[0].size == 4 && inst.uses[0].size == 4;
        const bool is_vec_load =
            is_one_slot_load &&
            (inst.opcode == LirOpcode::Vmovups || inst.opcode == LirOpcode::Movups) &&
            (inst.defs[0].size == 16 || inst.defs[0].size == 32) &&
            inst.defs[0].size == inst.uses[0].size;
        const bool plain_load = is_64_load || is_32_load || is_vec_load;
        if (plain_load) {
            for (Held& h : held) {
                if (h.reg.is_valid() && h.reg == inst.defs[0].preg_val) reload = &h;
            }
        }
        const bool reload_hit =
            reload && reload->slot == inst.uses[0].spill_slot &&
            ((reload->opcode == inst.opcode && reload->size == inst.defs[0].size) ||
             (inst.opcode == LirOpcode::Mov32 && reload->opcode == LirOpcode::Mov && reload->zero_ext32));
        if (reload_hit) {
            block.instructions[i].reset();
            stats_.reloads_reused++;
            changed = true;
            continue;
        }

        bool cross_forwarded = false;
        int32_t forwarded_slot = -1;
        bool src_zero_ext32 = false;
        if (plain_load) {
            const Held* src = nullptr;
            const int32_t target_slot = inst.uses[0].spill_slot;
            for (const Held& h : held) {
                if (!h.reg.is_valid() || h.slot != target_slot) continue;
                const bool exact = h.opcode == inst.opcode && h.size == inst.defs[0].size;
                const bool narrowed =
                    inst.opcode == LirOpcode::Mov32 && h.opcode == LirOpcode::Mov && h.size == 8 && h.reg.is_gpr();
                if (exact || narrowed) {
                    src = &h;
                    break;
                }
            }
            if (src != nullptr) {
                forwarded_slot = target_slot;
                src_zero_ext32 = src->zero_ext32;
                inst.uses[0] = LirOperand::preg(src->reg, inst.defs[0].size);
                stats_.reloads_reused++;
                changed = true;
                cross_forwarded = true;
            }
        }

        if (ends_all(inst)) {
            forget_all();
            continue;
        }
        for (size_t k = 0; k < held.size(); ++k) {
            Held& h = held[k];
            if (!h.reg.is_valid()) continue;
            if (defines_register(inst, h.reg)) {
                h.slot = -1;
                h.zero_ext32 = false;
                last_zero_ext32[k] = is_zero_ext32_def(inst, h.reg);
            } else if (implicitly_clobbers_scratch(inst, h.reg)) {
                h.slot = -1;
                h.zero_ext32 = false;
                last_zero_ext32[k] = false;
            }
        }
        const bool slots_grow_up = fn_.calling_conv.target().is_aarch64();
        auto slot_range = [slots_grow_up](int32_t slot, uint8_t size) -> std::pair<int32_t, int32_t> {
            const int32_t words = std::max<int32_t>(1, static_cast<int32_t>((size + 7) / 8));
            return slots_grow_up ? std::pair<int32_t, int32_t>{slot, slot + words - 1}
                                 : std::pair<int32_t, int32_t>{slot - (words - 1), slot};
        };
        for (const LirOperand& d : inst.defs) {
            if (d.is_spill_slot()) {
                // A wide value covers adjacent 8-byte slots (linear_scan_slots.cpp
                // allocate_spill_slot). Invalidate only held entries whose word
                // range overlaps the written slot range.
                const auto [d_lo, d_hi] = slot_range(d.spill_slot, d.size);
                for (Held& h : held) {
                    if (h.slot < 0) continue;
                    const auto [h_lo, h_hi] = slot_range(h.slot, h.size);
                    if (h_lo <= d_hi && d_lo <= h_hi) {
                        h.slot = -1;
                        h.zero_ext32 = false;
                    }
                }
            } else if (d.is_mem()) {
                const auto& m = d.mem_val;
                if (m.base_preg == fp || m.base_preg == sp || m.index_preg == fp || m.index_preg == sp ||
                    (!m.base_preg.is_valid() && !m.index_preg.is_valid() && m.rip_symbol.empty())) {
                    forget_all();
                }
            }
        }
        if (reload) {
            if (cross_forwarded) {
                reload->slot = forwarded_slot;
                reload->opcode = inst.opcode;
                reload->size = inst.defs[0].size;
                reload->zero_ext32 = (inst.opcode == LirOpcode::Mov32) || (inst.opcode == LirOpcode::Mov && src_zero_ext32);
            } else {
                reload->slot = inst.uses[0].spill_slot;
                reload->opcode = inst.opcode;
                reload->size = inst.defs[0].size;
                reload->zero_ext32 = (inst.opcode == LirOpcode::Mov32);
            }
        }
        // A full-width plain spill of a tracked scratch: the register holds
        // what the slot now does, so the reload that follows a spilled
        // value's definition (`mov %r10, slot; mov slot, %r10`) is dropped.
        const bool is_tracked_spill =
            inst.defs.size() == 1 && inst.uses.size() == 1 && inst.defs[0].is_spill_slot() &&
            inst.uses[0].is_preg() && inst.defs[0].size == inst.uses[0].size && !inst.is_patchable &&
            ((((inst.opcode == LirOpcode::Mov || inst.opcode == LirOpcode::Movsd) && inst.defs[0].size == 8)) ||
             (((inst.opcode == LirOpcode::Vmovups || inst.opcode == LirOpcode::Movups) &&
               (inst.defs[0].size == 16 || inst.defs[0].size == 32))));
        if (is_tracked_spill) {
            for (size_t k = 0; k < held.size(); ++k) {
                Held& h = held[k];
                if (!h.reg.is_valid() || h.reg != inst.uses[0].preg_val) continue;
                h.slot = inst.defs[0].spill_slot;
                h.opcode = inst.opcode;
                h.size = inst.defs[0].size;
                h.zero_ext32 = (inst.opcode == LirOpcode::Mov) && last_zero_ext32[k];
            }
        }
    }
    if (changed) {
        std::erase_if(block.instructions, [](const std::unique_ptr<LirInst>& p) { return !p; });
    }
    return changed;
}

namespace {

bool is_implicit_scratch_reg(bool a64, PReg r) noexcept {
    if (!r.is_valid()) return true;
    if (a64) {
        return r.is_gpr() ? (r.code == 15 || r.code == 16 || r.code == 17)
                          : (r.code == 27 || r.code == 30 || r.code == 31);
    }
    return r.is_gpr() ? (r.code == 10 || r.code == 11) : (r.code == 14 || r.code == 15);
}

bool erase_pcopy_entries(LirInst& pc, const std::vector<bool>& drop) {
    size_t kept = 0;
    const size_t n = pc.defs.size();
    const bool has_dc = pc.def_constraints.size() == n;
    const bool has_uc = pc.use_constraints.size() == n;
    for (size_t k = 0; k < n; ++k) {
        if (drop[k]) continue;
        if (kept != k) {
            pc.defs[kept] = pc.defs[k];
            pc.uses[kept] = pc.uses[k];
            if (has_dc) pc.def_constraints[kept] = pc.def_constraints[k];
            if (has_uc) pc.use_constraints[kept] = pc.use_constraints[k];
        }
        ++kept;
    }
    pc.defs.resize(kept);
    pc.uses.resize(kept);
    if (has_dc) pc.def_constraints.resize(kept);
    if (has_uc) pc.use_constraints.resize(kept);
    return kept > 0;
}

}  // namespace

bool PeepholeOptimizer::eliminate_store_after_load() {
    const bool a64 = fn_.calling_conv.target().is_aarch64();
    const PReg fp = a64 ? PReg::aarch64_gpr(aarch64::GPR::X29) : PReg::gpr(x64::GPR::RBP);
    const PReg sp = a64 ? PReg::aarch64_gpr(aarch64::GPR::SP) : PReg::gpr(x64::GPR::RSP);
    auto is_plain_slot_op = [](LirOpcode op) noexcept {
        return op == LirOpcode::Mov || op == LirOpcode::Mov32 || op == LirOpcode::Movsd ||
               op == LirOpcode::Movss || op == LirOpcode::Movaps || op == LirOpcode::Vmovaps ||
               op == LirOpcode::Vmovups;
    };
    auto pcopy_safe = [this](const LirInst& pc) noexcept {
        return pc.opcode == LirOpcode::ParallelCopy && !is_protected(pc) && pc.resume_id == 0 &&
               pc.safepoint_id == 0 && pc.clobbered_gprs == 0 && pc.clobbered_xmms == 0 &&
               !pc.is_branch() && !pc.is_terminator() && pc.defs.size() == pc.uses.size();
    };
    auto op_matches_store = [&](LirOpcode op, bool is_gpr, bool is_32_gpr, uint8_t slot_sz) noexcept {
        if (!is_plain_slot_op(op)) return false;
        if (is_gpr) return op == (is_32_gpr ? LirOpcode::Mov32 : LirOpcode::Mov);
        if (slot_sz == 4) return op == LirOpcode::Movss;
        if (slot_sz == 8) return op == LirOpcode::Movsd;
        return op == LirOpcode::Movaps || op == LirOpcode::Vmovaps || op == LirOpcode::Vmovups;
    };
    // Slots ever read at a width other than 4 bytes cannot skip an 8-byte
    // spill-back after a 4-byte reload, because upper bits [32..63] in the
    // slot might still differ from the zero-extended reload.
    std::unordered_set<int32_t> wide_read_slots;
    for (const auto& b : fn_.blocks) {
        for (const auto& ip : b->instructions) {
            if (!ip) continue;
            if (ip->opcode == LirOpcode::ParallelCopy) {
                for (size_t m = 0; m < ip->uses.size(); ++m) {
                    const LirOperand& u = ip->uses[m];
                    if (u.is_spill_slot() && (u.size != 4 || (m < ip->defs.size() && ip->defs[m].size != 4))) {
                        wide_read_slots.insert(u.spill_slot);
                    }
                }
            } else {
                for (const LirOperand& u : ip->uses) {
                    if (u.is_spill_slot() && u.size != 4) wide_read_slots.insert(u.spill_slot);
                }
            }
        }
    }
    auto aliases_slot_mem = [&](const LirOperand& d, int32_t slot) noexcept {
        return ::brass::codegen::aliases_slot_mem(d, slot, fp, sp);
    };

    struct HeldSlot {
        PReg reg;
        int32_t slot;
        uint8_t def_sz;
        uint8_t slot_sz;
        bool is_gpr;
        bool is_32_gpr;
    };
    std::vector<HeldSlot> held;
    auto matches_held = [&](PReg reg, int32_t slot, uint8_t reg_sz, uint8_t slot_sz, bool is_gpr,
                            bool is_32_gpr) noexcept {
        for (const HeldSlot& h : held) {
            if (h.reg == reg && h.slot == slot && h.is_gpr == is_gpr) {
                if (h.def_sz == reg_sz && h.slot_sz == slot_sz && h.is_32_gpr == is_32_gpr) return true;
                if (is_gpr && h.is_32_gpr && h.def_sz == 4 && h.slot_sz == 4 &&
                    !is_32_gpr && reg_sz == 8 && slot_sz == 8 && !wide_read_slots.count(slot)) {
                    return true;
                }
            }
        }
        return false;
    };
    auto set_held = [&](HeldSlot entry) {
        for (HeldSlot& h : held) {
            if (h.reg == entry.reg) {
                h = entry;
                return;
            }
        }
        held.push_back(entry);
    };
    auto kill_reg = [&](PReg reg) {
        std::erase_if(held, [&](const HeldSlot& h) { return h.reg == reg; });
    };
    auto kill_slot_aliases = [&](const LirOperand& d) {
        std::erase_if(held, [&](const HeldSlot& h) { return aliases_slot_mem(d, h.slot); });
    };

    const std::vector<char> inherits = fallthrough_only(fn_);
    bool changed = false;
    for (size_t bi = 0; bi < fn_.blocks.size(); ++bi) {
        if (!inherits[bi]) held.clear();
        LirBlock& block = *fn_.blocks[bi];
        bool block_changed = false;
        const size_t n = block.instructions.size();
        for (size_t i = 0; i < n; ++i) {
            if (!block.instructions[i]) continue;
            LirInst& inst = *block.instructions[i];

            if (inst.opcode == LirOpcode::ParallelCopy) {
                if (!pcopy_safe(inst)) {
                    held.clear();
                    continue;
                }
                const size_t m_count = inst.defs.size();
                std::vector<bool> drop(m_count, false);
                bool any_drop = false;
                for (size_t m = 0; m < m_count; ++m) {
                    const LirOperand& cd = inst.defs[m];
                    const LirOperand& cu = inst.uses[m];
                    if (cd.is_spill_slot() && cu.is_preg()) {
                        const PReg src_reg = cu.preg_val;
                        const bool is_gpr = src_reg.is_gpr();
                        const bool is_32_gpr = is_gpr && cu.size == 4;
                        if (matches_held(src_reg, cd.spill_slot, cu.size, cd.size, is_gpr, is_32_gpr)) {
                            drop[m] = true;
                            any_drop = true;
                            stats_.redundant_moves_eliminated++;
                        }
                    }
                }
                std::vector<HeldSlot> next_held;
                for (size_t m = 0; m < m_count; ++m) {
                    if (drop[m]) continue;
                    const LirOperand& cd = inst.defs[m];
                    const LirOperand& cu = inst.uses[m];
                    if (cd.is_preg() && cu.is_spill_slot() && !is_implicit_scratch_reg(a64, cd.preg_val)) {
                        const PReg dst_reg = cd.preg_val;
                        const int32_t slot = cu.spill_slot;
                        bool clobbered = false;
                        for (size_t s = 0; s < m_count; ++s) {
                            if (drop[s]) continue;
                            if (aliases_slot_mem(inst.defs[s], slot) ||
                                (s != m && inst.defs[s].is_preg() && inst.defs[s].preg_val == dst_reg)) {
                                clobbered = true;
                                break;
                            }
                        }
                        if (!clobbered) {
                            const bool is_gpr = dst_reg.is_gpr();
                            next_held.push_back(
                                HeldSlot{dst_reg, slot, cd.size, cu.size, is_gpr, is_gpr && cd.size == 4});
                        }
                    } else if (cd.is_spill_slot() && cu.is_preg() && !is_implicit_scratch_reg(a64, cu.preg_val)) {
                        const PReg src_reg = cu.preg_val;
                        const int32_t slot = cd.spill_slot;
                        bool clobbered = false;
                        for (size_t s = 0; s < m_count; ++s) {
                            if (drop[s]) continue;
                            if ((s != m && aliases_slot_mem(inst.defs[s], slot)) ||
                                (inst.defs[s].is_preg() && inst.defs[s].preg_val == src_reg)) {
                                clobbered = true;
                                break;
                            }
                        }
                        if (!clobbered) {
                            const bool is_gpr = src_reg.is_gpr();
                            next_held.push_back(
                                HeldSlot{src_reg, slot, cu.size, cd.size, is_gpr, is_gpr && cu.size == 4});
                        }
                    }
                }
                for (size_t m = 0; m < m_count; ++m) {
                    if (drop[m]) continue;
                    if (inst.defs[m].is_preg()) kill_reg(inst.defs[m].preg_val);
                    kill_slot_aliases(inst.defs[m]);
                }
                for (const HeldSlot& nh : next_held) set_held(nh);
                if (any_drop) {
                    block_changed = changed = true;
                    if (!erase_pcopy_entries(inst, drop)) block.instructions[i].reset();
                }
                continue;
            }

            if (ends_all(inst) || is_protected(inst) ||
                ((inst.is_branch() || inst.is_terminator()) && inst.opcode != LirOpcode::Jcc)) {
                held.clear();
                continue;
            }

            if (is_plain_slot_op(inst.opcode) && inst.clobbered_gprs == 0 && inst.clobbered_xmms == 0 &&
                inst.defs.size() == 1 && inst.uses.size() == 1 && inst.defs[0].is_spill_slot() &&
                inst.uses[0].is_preg()) {
                const PReg src_reg = inst.uses[0].preg_val;
                const bool is_gpr = src_reg.is_gpr();
                const bool is_32_gpr = is_gpr && inst.opcode == LirOpcode::Mov32;
                const int32_t slot = inst.defs[0].spill_slot;
                const uint8_t reg_sz = inst.uses[0].size;
                const uint8_t slot_sz = inst.defs[0].size;
                if (op_matches_store(inst.opcode, is_gpr, is_32_gpr, slot_sz) &&
                    matches_held(src_reg, slot, reg_sz, slot_sz, is_gpr, is_32_gpr)) {
                    block.instructions[i].reset();
                    stats_.redundant_moves_eliminated++;
                    block_changed = changed = true;
                    continue;
                }
                kill_slot_aliases(inst.defs[0]);
                if (!is_implicit_scratch_reg(a64, src_reg) &&
                    op_matches_store(inst.opcode, is_gpr, is_32_gpr, slot_sz)) {
                    set_held(HeldSlot{src_reg, slot, reg_sz, slot_sz, is_gpr, is_32_gpr});
                }
                continue;
            }

            if (is_plain_slot_op(inst.opcode) && inst.clobbered_gprs == 0 && inst.clobbered_xmms == 0 &&
                inst.defs.size() == 1 && inst.uses.size() == 1 && inst.defs[0].is_preg() &&
                inst.uses[0].is_spill_slot()) {
                const PReg dst_reg = inst.defs[0].preg_val;
                kill_reg(dst_reg);
                if (!is_implicit_scratch_reg(a64, dst_reg)) {
                    const bool is_gpr = dst_reg.is_gpr();
                    set_held(HeldSlot{dst_reg, inst.uses[0].spill_slot, inst.defs[0].size, inst.uses[0].size, is_gpr,
                                      is_gpr && inst.opcode == LirOpcode::Mov32});
                }
                continue;
            }

            std::erase_if(held, [&](const HeldSlot& h) {
                if (defines_register(inst, h.reg)) return true;
                for (const LirOperand& d : inst.defs) {
                    if (aliases_slot_mem(d, h.slot)) return true;
                }
                return false;
            });
        }
        if (block_changed) {
            std::erase_if(block.instructions, [](const std::unique_ptr<LirInst>& p) { return !p; });
        }
    }
    return changed;
}

bool PeepholeOptimizer::eliminate_dead_parallel_copy_defs(LirBlock& block) {
    const bool a64 = fn_.calling_conv.target().is_aarch64();
    auto pcopy_safe = [this](const LirInst& pc) noexcept {
        return pc.opcode == LirOpcode::ParallelCopy && !is_protected(pc) && pc.resume_id == 0 &&
               pc.safepoint_id == 0 && pc.clobbered_gprs == 0 && pc.clobbered_xmms == 0 &&
               !pc.is_branch() && !pc.is_terminator() && pc.defs.size() == pc.uses.size();
    };

    bool changed = false;
    const size_t n = block.instructions.size();
    for (size_t i = 0; i < n; ++i) {
        if (!block.instructions[i]) continue;
        LirInst& pc = *block.instructions[i];
        if (!pcopy_safe(pc) || pc.defs.empty()) continue;

        std::vector<bool> dead(pc.defs.size(), false);
        bool any_dead = false;
        for (size_t k = 0; k < pc.defs.size(); ++k) {
            if (!pc.defs[k].is_preg()) continue;
            const PReg reg = pc.defs[k].preg_val;
            if (is_implicit_scratch_reg(a64, reg)) continue;
            const uint8_t def_sz = pc.defs[k].size;

            size_t scanned = 0;
            for (size_t j = i + 1; j < n && scanned < 64; ++j) {
                if (!block.instructions[j]) continue;
                ++scanned;
                const LirInst& cand = *block.instructions[j];
                if (cand.opcode == LirOpcode::ParallelCopy) {
                    if (!pcopy_safe(cand) || uses_register(cand, reg)) break;
                    bool full_kill = false;
                    bool any_def = false;
                    for (const LirOperand& d : cand.defs) {
                        if (d.is_preg() && d.preg_val == reg) {
                            any_def = true;
                            if (d.size >= def_sz || (reg.is_gpr() && d.size >= 4)) full_kill = true;
                        }
                    }
                    if (full_kill) {
                        dead[k] = true;
                        any_dead = true;
                        stats_.dead_moves_eliminated++;
                        break;
                    }
                    if (any_def || defines_register(cand, reg)) break;
                    continue;
                }
                if (uses_register(cand, reg)) break;
                if (ends_all(cand) || is_protected(cand) || cand.is_branch() || cand.is_terminator() ||
                    cand.opcode == LirOpcode::Cmovcc) {
                    break;
                }
                if (defines_register(cand, reg)) {
                    bool full_kill = false;
                    for (const LirOperand& d : cand.defs) {
                        if (d.is_preg() && d.preg_val == reg &&
                            (d.size >= def_sz || (reg.is_gpr() && d.size >= 4))) {
                            full_kill = true;
                        }
                    }
                    if (full_kill) {
                        dead[k] = true;
                        any_dead = true;
                        stats_.dead_moves_eliminated++;
                    }
                    break;
                }
            }
        }
        if (any_dead) {
            changed = true;
            if (!erase_pcopy_entries(pc, dead)) block.instructions[i].reset();
        }
    }
    if (changed) {
        std::erase_if(block.instructions, [](const std::unique_ptr<LirInst>& p) { return !p; });
    }
    return changed;
}

bool PeepholeOptimizer::eliminate_redundant_compares() {
    const Arch arch = lir_arch(fn_);
    const bool a64 = arch == Arch::aarch64;
    const PReg fp = a64 ? PReg::aarch64_gpr(aarch64::GPR::X29) : PReg::gpr(x64::GPR::RBP);
    const PReg sp = a64 ? PReg::aarch64_gpr(aarch64::GPR::SP) : PReg::gpr(x64::GPR::RSP);
    const std::vector<char> inherits = fallthrough_only(fn_);

    auto is_pure_compare = [this](const LirInst& inst) noexcept {
        if (is_protected(inst) || inst.resume_id != 0 || inst.safepoint_id != 0 || inst.is_patchable ||
            inst.clobbered_gprs != 0 || inst.clobbered_xmms != 0 || !inst.defs.empty() || inst.uses.size() != 2) {
            return false;
        }
        switch (inst.opcode) {
            case LirOpcode::Cmp: case LirOpcode::Cmp32:
            case LirOpcode::Test: case LirOpcode::Test32:
            case LirOpcode::Ucomisd: case LirOpcode::Ucomiss:
                return true;
            default:
                return false;
        }
    };
    auto reg_dead = [this](const LirInst& cur, PReg r) noexcept {
        return r.is_valid() && (defines_register(cur, r) || implicitly_clobbers_scratch(cur, r));
    };
    auto uses_implicit_scratch = [a64](const LirInst& inst) noexcept {
        for (const LirOperand& u : inst.uses) {
            if (u.is_preg() && is_implicit_scratch_reg(a64, u.preg_val)) return true;
            if (u.is_mem() && ((u.mem_val.base_preg.is_valid() && is_implicit_scratch_reg(a64, u.mem_val.base_preg)) ||
                               (u.mem_val.index_preg.is_valid() && is_implicit_scratch_reg(a64, u.mem_val.index_preg)))) {
                return true;
            }
        }
        return false;
    };
    auto writes_memory = [](const LirInst& inst) noexcept {
        if (inst.is_call() || inst.opcode == LirOpcode::WriteBarrier || inst.opcode == LirOpcode::Safepoint ||
            inst.opcode == LirOpcode::Push || is_atomic_lir(inst.opcode)) {
            return true;
        }
        for (const LirOperand& d : inst.defs) {
            if (d.is_mem() || d.is_spill_slot() || d.is_local_slot()) return true;
        }
        return false;
    };
    struct SavedCmp {
        bool valid = false, symmetric_only = false;
        LirOpcode opcode = LirOpcode::Nop;
        LirOperand use0, use1;
        LirInst* inst = nullptr;
    };
    auto is_symmetric_cond = [](x64::Condition c) noexcept {
        return c == x64::Condition::E || c == x64::Condition::NE || c == x64::Condition::P || c == x64::Condition::NP;
    };
    auto is_swappable_cmp = [](LirOpcode op) noexcept {
        return op == LirOpcode::Ucomisd || op == LirOpcode::Ucomiss || op == LirOpcode::Cmp || op == LirOpcode::Cmp32;
    };
    auto target_flags_dead = [&](uint32_t lid) noexcept {
        for (int hops = 0; hops < 4; ++hops) {
            size_t tbi = fn_.blocks.size();
            for (size_t k = 0; k < fn_.blocks.size(); ++k)
                if (fn_.blocks[k] && fn_.blocks[k]->id == lid) { tbi = k; break; }
            if (tbi >= fn_.blocks.size()) return false;
            bool jumped = false;
            for (const auto& up : fn_.blocks[tbi]->instructions) {
                if (!up) continue;
                const LirInst& inst = *up;
                if (lir_reads_flags(inst, Arch::x64)) return false;
                if (lir_kills_flags(inst, Arch::x64) || inst.is_call() || inst.opcode == LirOpcode::Safepoint ||
                    inst.opcode == LirOpcode::GuardExit || inst.opcode == LirOpcode::WriteBarrier ||
                    inst.opcode == LirOpcode::Trap || inst.opcode == LirOpcode::Ret) return true;
                if (inst.opcode == LirOpcode::Jmp && !inst.uses.empty() && inst.uses[0].is_label()) {
                    lid = inst.uses[0].label_id; jumped = true; break;
                }
                if (inst.is_branch() || inst.is_terminator()) return false;
            }
            if (!jumped) {
                if (tbi + 1 >= fn_.blocks.size()) return false;
                lid = fn_.blocks[tbi + 1]->id;
            }
        }
        return false;
    };
    auto operand_invalidated = [&](const LirOperand& u, const LirInst& cur) noexcept {
        if (u.is_preg()) return defines_register(cur, u.preg_val) || implicitly_clobbers_scratch(cur, u.preg_val);
        if (u.is_spill_slot()) {
            if (cur.opcode == LirOpcode::Push) return true;
            for (const LirOperand& d : cur.defs) {
                if (aliases_slot_mem(d, u.spill_slot, fp, sp)) return true;
            }
            return false;
        }
        if (u.is_local_slot()) return writes_memory(cur);
        if (u.is_mem()) {
            if (reg_dead(cur, u.mem_val.base_preg) || reg_dead(cur, u.mem_val.index_preg) ||
                cur.opcode == LirOpcode::Push) {
                return true;
            }
            for (const LirOperand& d : cur.defs) {
                if (d.is_mem() || d.is_local_slot() || (d.is_spill_slot() && aliases_slot_mem(u, d.spill_slot, fp, sp))) {
                    return true;
                }
            }
        }
        return false;
    };
    struct AluFlags {
        bool valid = false;
        PReg reg{};
        bool is_64 = false;
        bool exact = false;
    };
    auto alu_result_flags = [this](const LirInst& inst) noexcept -> AluFlags {
        if (is_protected(inst) || inst.resume_id != 0 || inst.safepoint_id != 0 || inst.is_patchable ||
            inst.clobbered_gprs != 0 || inst.clobbered_xmms != 0 || inst.defs.size() != 1 ||
            !inst.defs[0].is_preg() || !inst.defs[0].preg_val.is_gpr() ||
            is_implicit_scratch_reg(false, inst.defs[0].preg_val)) {
            return {};
        }
        const PReg r = inst.defs[0].preg_val;
        switch (inst.opcode) {
            case LirOpcode::Add: case LirOpcode::Sub: return {true, r, true, false};
            case LirOpcode::Add32: case LirOpcode::Sub32: return {true, r, false, false};
            case LirOpcode::And: case LirOpcode::Or: case LirOpcode::Xor: return {true, r, true, true};
            case LirOpcode::And32: case LirOpcode::Or32: case LirOpcode::Xor32: return {true, r, false, true};
            default: return {};
        }
    };
    auto only_reads_zf_sf_until_kill = [&](size_t start_bi, size_t start_i) noexcept {
        size_t scanned = 0, b = start_bi, idx = start_i;
        while (b < fn_.blocks.size()) {
            const auto& instrs = fn_.blocks[b]->instructions;
            for (; idx < instrs.size(); ++idx) {
                if (!instrs[idx]) continue;
                if (++scanned > 128) return false;
                const LirInst& nxt = *instrs[idx];
                if (lir_reads_flags(nxt, Arch::x64)) {
                    const auto c = nxt.condition;
                    if ((nxt.opcode != LirOpcode::Jcc && nxt.opcode != LirOpcode::Setcc &&
                         nxt.opcode != LirOpcode::Cmovcc) ||
                        (c != x64::Condition::E && c != x64::Condition::NE &&
                         c != x64::Condition::S && c != x64::Condition::NS)) {
                        return false;
                    }
                }
                if (lir_kills_flags(nxt, Arch::x64) || nxt.is_call() || nxt.opcode == LirOpcode::Safepoint ||
                    nxt.opcode == LirOpcode::GuardExit || nxt.opcode == LirOpcode::WriteBarrier ||
                    nxt.opcode == LirOpcode::Trap || nxt.opcode == LirOpcode::Ret) {
                    return true;
                }
                if (nxt.opcode == LirOpcode::ParallelCopy || nxt.resume_id != 0 ||
                    lir_flag_effect(nxt, Arch::x64) != FlagEffect::None) {
                    return false;
                }
            }
            if (b + 1 >= fn_.blocks.size() || !inherits[b + 1]) return true;
            ++b;
            idx = 0;
        }
        return true;
    };

    bool changed = false;
    SavedCmp last_cmp{};
    AluFlags alu_flags{};
    for (size_t bi = 0; bi < fn_.blocks.size(); ++bi) {
        // aarch64's branch fusion (plan_branch_fusions) turns a compare and
        // its b.cond into a cbz/tbz that sets no flags, where nothing later
        // in that block reads them: flags do not reach the next block there.
        if (!inherits[bi] || a64) {
            last_cmp.valid = false;
            alu_flags.valid = false;
        }
        LirBlock& block = *fn_.blocks[bi];
        bool block_changed = false;
        const size_t n = block.instructions.size();
        for (size_t i = 0; i < n; ++i) {
            if (!block.instructions[i]) continue;
            const LirInst& cur = *block.instructions[i];

            const bool matches_cmp =
                last_cmp.valid && is_pure_compare(cur) && cur.opcode == last_cmp.opcode &&
                operands_equal(cur.uses[0], last_cmp.use0) && operands_equal(cur.uses[1], last_cmp.use1);
            const bool matches_swapped_cmp =
                !matches_cmp && !a64 && last_cmp.valid && last_cmp.symmetric_only && last_cmp.inst != nullptr &&
                is_pure_compare(cur) && cur.opcode == last_cmp.opcode && is_swappable_cmp(cur.opcode) &&
                last_cmp.use0.is_preg() && last_cmp.use1.is_preg() &&
                operands_equal(cur.uses[0], last_cmp.use1) && operands_equal(cur.uses[1], last_cmp.use0);
            const bool matches_alu =
                !matches_cmp && !matches_swapped_cmp && alu_flags.valid && is_pure_compare(cur) &&
                ((cur.opcode == LirOpcode::Test32 && !alu_flags.is_64) ||
                 (cur.opcode == LirOpcode::Test && alu_flags.is_64)) &&
                cur.uses[0].is_preg() && cur.uses[1].is_preg() &&
                cur.uses[0].preg_val == alu_flags.reg && cur.uses[1].preg_val == alu_flags.reg &&
                (alu_flags.exact || only_reads_zf_sf_until_kill(bi, i + 1));
            if (matches_cmp || matches_swapped_cmp || matches_alu) {
                if (matches_swapped_cmp) {
                    std::swap(last_cmp.inst->uses[0], last_cmp.inst->uses[1]);
                    std::swap(last_cmp.use0, last_cmp.use1);
                    last_cmp.symmetric_only = false;
                }
                block.instructions[i].reset();
                stats_.arithmetic_simplified++;
                block_changed = changed = true;
                continue;
            }

            if (ends_all(cur) || ((cur.is_branch() || cur.is_terminator()) && cur.opcode != LirOpcode::Jcc) ||
                is_protected(cur) || cur.opcode == LirOpcode::Push || cur.opcode == LirOpcode::Pop ||
                lir_flag_effect(cur, arch) != FlagEffect::None) {
                last_cmp.valid = false;
                alu_flags.valid = false;
                if (is_pure_compare(cur) && !uses_implicit_scratch(cur)) {
                    const bool sym = !a64 && is_swappable_cmp(cur.opcode) &&
                                     cur.uses[0].is_preg() && cur.uses[1].is_preg();
                    last_cmp = {true, sym, cur.opcode, cur.uses[0], cur.uses[1], block.instructions[i].get()};
                } else if (arch == Arch::x64) {
                    alu_flags = alu_result_flags(cur);
                }
            } else {
                if (last_cmp.valid && last_cmp.symmetric_only && lir_reads_flags(cur, arch)) {
                    if (a64 || (cur.opcode != LirOpcode::Jcc && cur.opcode != LirOpcode::Setcc &&
                                cur.opcode != LirOpcode::Cmovcc) ||
                        !is_symmetric_cond(cur.condition)) {
                        last_cmp.symmetric_only = false;
                    } else if (cur.opcode == LirOpcode::Jcc) {
                        const bool has_lbl = !cur.uses.empty() && cur.uses[0].is_label();
                        const uint32_t tid = has_lbl ? cur.uses[0].label_id : 0;
                        const bool is_next = has_lbl && bi + 1 < fn_.blocks.size() && fn_.blocks[bi + 1]->id == tid;
                        if (!has_lbl || (!is_next && !target_flags_dead(tid))) last_cmp.symmetric_only = false;
                    }
                }
                if (last_cmp.valid &&
                    (operand_invalidated(last_cmp.use0, cur) || operand_invalidated(last_cmp.use1, cur))) {
                    last_cmp.valid = false;
                }
                if (alu_flags.valid && reg_dead(cur, alu_flags.reg)) alu_flags.valid = false;
            }
        }
        if (block_changed) {
            std::erase_if(block.instructions, [](const std::unique_ptr<LirInst>& p) { return !p; });
        }
    }
    return changed;
}

}  // namespace brass::codegen
