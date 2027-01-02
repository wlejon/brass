#include <brass/codegen/peephole.hpp>
#include <brass/codegen/lir_flags.hpp>
#include <brass/target/x64/x64_operands.hpp>
#include <algorithm>

namespace brass::codegen {

// How far a forward scan looks past the instruction it is trying to rewrite.
// Unbounded scans made the pass quadratic in block length (a 100000-deep add
// chain in one block took most of a minute); a scan that reaches the window
// gives up as though it had met a barrier, which only forgoes the rewrite.
static constexpr size_t kScanWindow = 128;

// Whether a flag reader later in the block sees the flags as they stand
// after `it`. The scan may stop only at a full definition: an instruction that
// merely clobbers (x64 imul, shifts, bsr) leaves some flags as they were.
// Past the scan window the flags count as live.
static bool are_flags_live_after(const LirBlock& block, std::vector<std::unique_ptr<LirInst>>::const_iterator it,
                                 Arch arch) noexcept {
    size_t scanned = 0;
    for (auto next = std::next(it); next != block.instructions.end(); ++next) {
        if (!*next) continue;
        if (++scanned > kScanWindow) return true;
        if (lir_reads_flags(**next, arch)) return true;
        if (lir_kills_flags(**next, arch)) return false;
    }
    return false;
}

// Instructions a sub-pass removes are reset to null in place and dropped
// here in one sweep, rather than erased one by one.
static void compact_block(LirBlock& block) {
    std::erase_if(block.instructions, [](const std::unique_ptr<LirInst>& inst) { return !inst; });
}

PeepholeOptimizer::PeepholeOptimizer(LirFunction& fn)
    : fn_(fn) {}

bool PeepholeOptimizer::is_protected(const LirInst& inst) noexcept {
    if (inst.safepoint_id != 0) return true;
    if (inst.resume_id != 0) return true;
    if (inst.is_patchable) return true;
    if (inst.opcode == LirOpcode::Safepoint) return true;
    if (inst.opcode == LirOpcode::GuardExit || inst.opcode == LirOpcode::Trap) return true;
    if (inst.opcode == LirOpcode::Call || inst.opcode == LirOpcode::CallIndirect) return true;
    if (is_atomic_lir(inst.opcode)) return true;
    if (!inst.live_gcrefs.empty()) return true;
    return false;
}

bool PeepholeOptimizer::operands_equal(const LirOperand& a, const LirOperand& b) noexcept {
    if (a.kind != b.kind || a.size != b.size) return false;
    switch (a.kind) {
        case LirOperandKind::PReg:
            return a.preg_val == b.preg_val;
        case LirOperandKind::VReg:
            return a.vreg_val == b.vreg_val;
        case LirOperandKind::SpillSlot:
            return a.spill_slot == b.spill_slot;
        case LirOperandKind::Mem:
            return a.mem_val == b.mem_val;
        case LirOperandKind::ImmInt:
            return a.imm_int == b.imm_int;
        case LirOperandKind::Label:
            return a.label_id == b.label_id;
        default:
            return false;
    }
}

bool PeepholeOptimizer::uses_register(const LirInst& inst, PReg reg) noexcept {
    if (!inst.ignores_uses()) {
        for (const auto& u : inst.uses) {
            if (u.is_preg() && u.preg_val == reg) {
                return true;
            }
            if (u.is_mem()) {
                if (u.mem_val.base_preg == reg || u.mem_val.index_preg == reg) {
                    return true;
                }
            }
        }
    }
    for (const auto& d : inst.defs) {
        if (d.is_mem()) {
            if (d.mem_val.base_preg == reg || d.mem_val.index_preg == reg) {
                return true;
            }
        }
    }
    if (inst.is_call()) {
        return true;
    }
    return false;
}

bool PeepholeOptimizer::defines_register(const LirInst& inst, PReg reg) noexcept {
    for (const auto& d : inst.defs) {
        if (d.is_preg() && d.preg_val == reg) {
            return true;
        }
    }
    if (reg.is_gpr() && (inst.clobbered_gprs & (1u << reg.code))) {
        return true;
    }
    if (reg.is_xmm() && (inst.clobbered_xmms & (1u << reg.code))) {
        return true;
    }
    return false;
}

bool PeepholeOptimizer::is_reserved_scratch(PReg reg) const noexcept {
    if (!reg.is_valid()) return false;
    if (fn_.calling_conv.target().is_aarch64()) {
        // X14, X15 permanent rewrite scratches, X12, X13 3rd/4th allocatable
        // scratches, X16/X17 emitter; V28, V29 permanent rewrite scratches,
        // V26, V27 3rd/4th allocatable scratches, V30/V31 emitter.
        return reg.is_gpr() ? (reg.code >= 12 && reg.code <= 17) : (reg.code >= 26 && reg.code <= 31);
    }
    // R10, R11, R15, R14 and XMM14, XMM15, XMM13, XMM12 are the rewriter's
    // scratches in that order (reloaded uses take the first, a spilled def
    // the next one free, and XMM14/XMM15 also serve the emitters); R15, R14,
    // XMM13 and XMM12 are allocatable where an instruction needs none of
    // them, so a store from them is not forwarded even when it holds a value.
    return reg.is_gpr() ? (reg.code == 10 || reg.code == 11 || reg.code == 14 || reg.code == 15)
                        : (reg.code >= 12 && reg.code <= 15);
}

bool PeepholeOptimizer::touches_memory(const LirInst& inst) noexcept {
    if (inst.is_call() || inst.opcode == LirOpcode::Safepoint) return true;
    for (const auto& d : inst.defs) {
        if (d.is_mem() || d.is_spill_slot()) return true;
    }
    for (const auto& u : inst.uses) {
        if (u.is_mem() || u.is_spill_slot()) return true;
    }
    return false;
}

bool PeepholeOptimizer::eliminate_redundant_moves(LirBlock& block) {
    bool changed = false;
    const size_t n = block.instructions.size();
    for (size_t i = 0; i < n; ++i) {
        auto& slot = block.instructions[i];
        if (!slot) continue;
        const auto& inst = *slot;
        if (is_protected(inst)) continue;

        if ((inst.opcode == LirOpcode::Mov || inst.opcode == LirOpcode::Movsd ||
             inst.opcode == LirOpcode::Movss || inst.opcode == LirOpcode::Movaps ||
             inst.opcode == LirOpcode::Vmovaps || inst.opcode == LirOpcode::Vmovups) &&
            inst.defs.size() >= 1 && inst.uses.size() >= 1 &&
            inst.defs[0].is_preg() && inst.uses[0].is_preg() &&
            inst.defs[0].preg_val == inst.uses[0].preg_val) {
            slot.reset();
            stats_.redundant_moves_eliminated++;
            changed = true;
            continue;
        }

        if (inst.opcode == LirOpcode::ParallelCopy && inst.defs.size() == inst.uses.size()) {
            auto same_pcopy_loc = [](const LirOperand& a, const LirOperand& b) noexcept {
                if (a.kind != b.kind) return false;
                switch (a.kind) {
                    case LirOperandKind::PReg:
                        return a.preg_val == b.preg_val && a.size == b.size &&
                               !(a.preg_val.is_gpr() && a.size == 4);
                    case LirOperandKind::SpillSlot: return a.spill_slot == b.spill_slot;
                    case LirOperandKind::LocalSlot: return a.local_offset == b.local_offset;
                    case LirOperandKind::Mem: return a.mem_val == b.mem_val && a.size == b.size;
                    default: return false;
                }
            };
            bool all_noop = true;
            for (size_t k = 0; k < inst.defs.size(); ++k) {
                bool shadowed = false;
                for (size_t j = k + 1; j < inst.defs.size(); ++j) {
                    if (same_pcopy_loc(inst.defs[k], inst.defs[j])) {
                        shadowed = true;
                        break;
                    }
                }
                if (!shadowed && !same_pcopy_loc(inst.defs[k], inst.uses[k])) {
                    all_noop = false;
                    break;
                }
            }
            if (all_noop) {
                slot.reset();
                stats_.redundant_moves_eliminated++;
                changed = true;
                continue;
            }
        }

        // A GPR Mov32 to itself zeroes the upper 32 bits, which is how
        // trunc.i32 / zext.i64 are lowered. However, when it comes from a
        // coalesced two-address pre-copy (`mov edi, edi; xor edi, edx`), it is
        // redundant if either:
        //   (a) the most recent def of `reg` in this block already wrote a
        //       32-bit GPR (`size == 4`), which zeroed bits [63:32], or
        //   (b) all uses of `reg` up to the next >=32-bit redefinition in this
        //       block only read the low 32 bits (`size <= 4`).
        if (inst.opcode == LirOpcode::Mov32 &&
            inst.defs.size() == 1 && inst.uses.size() == 1 &&
            inst.defs[0].is_preg() && inst.uses[0].is_preg() &&
            inst.defs[0].preg_val == inst.uses[0].preg_val &&
            inst.defs[0].preg_val.is_gpr()) {
            const PReg reg = inst.defs[0].preg_val;
            bool redundant = false;

            // (a) Backward scan for prior 32-bit def in the same block.
            for (size_t k = i; k > 0 && i - k < kScanWindow; ) {
                --k;
                if (!block.instructions[k]) continue;
                const auto& prev = *block.instructions[k];
                if (prev.is_call() || prev.is_branch() || prev.is_terminator() || is_protected(prev)) {
                    break;
                }
                if (defines_register(prev, reg)) {
                    if (prev.defs.size() == 1 && prev.defs[0].is_preg() &&
                        prev.defs[0].preg_val == reg && prev.defs[0].size == 4) {
                        redundant = true;
                    }
                    break;
                }
            }

            // (b) Forward scan up to next >=32-bit redefinition in the same block.
            if (!redundant) {
                for (size_t j = i + 1; j < n && j - i <= kScanWindow; ++j) {
                    if (!block.instructions[j]) continue;
                    const auto& next = *block.instructions[j];
                    if (next.is_call() || next.is_branch() || next.is_terminator() || is_protected(next)) {
                        break;
                    }
                    bool reads_upper_bits = false;
                    for (const auto& u : next.uses) {
                        if (u.is_preg() && u.preg_val == reg && u.size > 4) {
                            reads_upper_bits = true;
                        }
                        if (u.is_mem() && (u.mem_val.base_preg == reg || u.mem_val.index_preg == reg)) {
                            reads_upper_bits = true;
                        }
                    }
                    for (const auto& d : next.defs) {
                        if (d.is_mem() && (d.mem_val.base_preg == reg || d.mem_val.index_preg == reg)) {
                            reads_upper_bits = true;
                        }
                    }
                    if (reads_upper_bits) break;

                    if (next.defs.size() >= 1 && next.defs[0].is_preg() &&
                        next.defs[0].preg_val == reg && next.defs[0].size >= 4) {
                        redundant = true;
                        break;
                    }
                    if (defines_register(next, reg)) {
                        break;
                    }
                }
            }

            if (redundant) {
                slot.reset();
                stats_.redundant_moves_eliminated++;
                changed = true;
            }
        }
    }
    if (changed) compact_block(block);
    return changed;
}

bool PeepholeOptimizer::eliminate_load_after_store(LirBlock& block) {
    bool changed = false;
    bool removed = false;
    const size_t n = block.instructions.size();
    for (size_t i = 0; i < n; ++i) {
        if (!block.instructions[i]) continue;
        const auto& store_inst = *block.instructions[i];
        if (is_protected(store_inst)) continue;

        bool is_store = (store_inst.opcode == LirOpcode::Mov || store_inst.opcode == LirOpcode::Mov32 ||
                         store_inst.opcode == LirOpcode::Movsd || store_inst.opcode == LirOpcode::Movss ||
                         store_inst.opcode == LirOpcode::Movaps || store_inst.opcode == LirOpcode::Vmovaps ||
                         store_inst.opcode == LirOpcode::Vmovups) &&
                        !store_inst.defs.empty() && (store_inst.defs[0].is_spill_slot() || store_inst.defs[0].is_mem()) &&
                        !store_inst.uses.empty() && store_inst.uses[0].is_preg();
        if (!is_store) continue;

        const LirOperand& store_loc = store_inst.defs[0];
        PReg store_src_reg = store_inst.uses[0].preg_val;
        // A spilled definition is stored from a rewrite scratch (XMM14/XMM15 /
        // R10/R11/R14/R15 on x64; V26..V29 / X12..X15 on AArch64); stop
        // forwarding if an instruction may implicitly clobber it, or if it is
        // an untracked emitter scratch.
        if (is_untracked_emitter_scratch(store_src_reg)) continue;

        size_t scanned = 0;
        for (size_t j = i + 1; j < n; ++j) {
            if (!block.instructions[j]) continue;
            if (++scanned > kScanWindow) break;
            auto& candidate = *block.instructions[j];
            if (is_protected(candidate)) break;
            if (candidate.is_call() || candidate.is_branch() || candidate.is_terminator()) break;
            if (candidate.opcode == LirOpcode::ParallelCopy || candidate.opcode == LirOpcode::WriteBarrier ||
                is_atomic_lir(candidate.opcode)) break;

            bool same_op_load = (candidate.opcode == store_inst.opcode ||
                                 (store_inst.opcode == LirOpcode::Vmovups && candidate.opcode == LirOpcode::Vmovaps) ||
                                 (store_inst.opcode == LirOpcode::Vmovaps && candidate.opcode == LirOpcode::Vmovups)) &&
                                !candidate.defs.empty() && candidate.defs[0].is_preg() &&
                                !candidate.uses.empty() && operands_equal(candidate.uses[0], store_loc);
            // A 32-bit GPR spill is stored as a full 64-bit Mov to its spill
            // slot and reloaded with Mov32; forwarding to Mov32 dst, src_reg
            // keeps the 32-bit zero-extension without touching memory.
            bool narrowed_spill_load = store_inst.opcode == LirOpcode::Mov && store_loc.is_spill_slot() &&
                                       store_loc.size == 8 && store_src_reg.is_gpr() &&
                                       candidate.opcode == LirOpcode::Mov32 &&
                                       !candidate.defs.empty() && candidate.defs[0].is_preg() &&
                                       !candidate.uses.empty() && candidate.uses[0].is_spill_slot() &&
                                       candidate.uses[0].spill_slot == store_loc.spill_slot &&
                                       candidate.uses[0].size == 4;

            if (same_op_load) {
                PReg load_dst_reg = candidate.defs[0].preg_val;
                if (load_dst_reg == store_src_reg) {
                    // Exact redundant load: mov [loc], r; ...; mov r, [loc]
                    if (store_inst.opcode == LirOpcode::Mov32) {
                        // A 32-bit GPR load zero-extends bits [63:32] on both x64 and
                        // AArch64, whereas storing the low 32 bits of r to memory leaves
                        // r's upper 32 bits untouched. Rewrite to Mov32 r, r.
                        candidate.uses[0] = LirOperand::preg(store_src_reg, 4);
                        stats_.load_after_store_eliminated++;
                        changed = true;
                    } else {
                        block.instructions[j].reset();
                        stats_.load_after_store_eliminated++;
                        changed = true;
                        removed = true;
                    }
                    continue;
                } else {
                    // Forwarding: mov [loc], r1; ...; mov r2, [loc] -> mov r2, r1
                    candidate.uses[0] = LirOperand::preg(store_src_reg, store_loc.size);
                    stats_.load_after_store_eliminated++;
                    changed = true;
                }
            } else if (narrowed_spill_load) {
                candidate.uses[0] = LirOperand::preg(store_src_reg, 4);
                stats_.load_after_store_eliminated++;
                changed = true;
            }

            // Check for invalidation
            if (defines_register(candidate, store_src_reg)) {
                break;
            }
            if (implicitly_clobbers_scratch(candidate, store_src_reg)) {
                break;
            }
            // The same operand text names another address once its base or
            // index register is redefined.
            if (store_loc.is_mem() &&
                ((store_loc.mem_val.base_preg.is_valid() && defines_register(candidate, store_loc.mem_val.base_preg)) ||
                 (store_loc.mem_val.index_preg.is_valid() && defines_register(candidate, store_loc.mem_val.index_preg)))) {
                break;
            }
            bool writes_memory = false;
            for (const auto& d : candidate.defs) {
                if (d.is_mem() || (d.is_spill_slot() && (!store_loc.is_spill_slot() || d.spill_slot == store_loc.spill_slot))) {
                    writes_memory = true;
                }
            }
            if (writes_memory) break;
        }
    }
    if (removed) compact_block(block);
    return changed;
}

bool PeepholeOptimizer::eliminate_dead_moves(LirBlock& block) {
    const size_t n = block.instructions.size();
    if (n <= 1) return false;
    auto reg_cls = [](PReg r) noexcept -> int {
        if (!r.is_valid() || r.code >= 32) return -1;
        return r.is_gpr() ? 0 : (r.reg_class == RegClass::XMM) ? 1 : -1;
    };
    uint32_t next_full_def[2][32];
    for (auto& row : next_full_def) std::fill(std::begin(row), std::end(row), UINT32_MAX);
    auto clear_all = [&] {
        for (auto& row : next_full_def) std::fill(std::begin(row), std::end(row), UINT32_MAX);
    };
    auto clear_reg = [&](PReg r) {
        const int c = reg_cls(r);
        if (c >= 0) next_full_def[c][r.code] = UINT32_MAX;
    };
    bool changed = false;
    for (size_t j = n; j-- > 0;) {
        const auto& inst = *block.instructions[j];
        const bool prot = is_protected(inst);
        bool kill = false;
        if (!prot && inst.defs.size() == 1 && inst.defs[0].is_preg() &&
            (inst.opcode == LirOpcode::Mov || inst.opcode == LirOpcode::Mov32 ||
             inst.opcode == LirOpcode::Movsd || inst.opcode == LirOpcode::Movss ||
             inst.opcode == LirOpcode::Movaps || inst.opcode == LirOpcode::Vmovaps ||
             inst.opcode == LirOpcode::Vmovups || inst.opcode == LirOpcode::Movabs ||
             inst.opcode == LirOpcode::Movsx8 || inst.opcode == LirOpcode::Movsx16 ||
             inst.opcode == LirOpcode::Movsxd || inst.opcode == LirOpcode::Movzx8 ||
             inst.opcode == LirOpcode::Movzx16)) {
            const PReg tr = inst.defs[0].preg_val;
            const int c = reg_cls(tr);
            if (c >= 0 && next_full_def[c][tr.code] != UINT32_MAX &&
                next_full_def[c][tr.code] - static_cast<uint32_t>(j) <= kScanWindow) {
                kill = true;
            }
        }
        if (inst.is_call() || inst.is_branch() || inst.is_terminator() || prot) {
            clear_all();
        } else {
            if (!inst.defs.empty() && inst.defs[0].is_preg() && inst.defs[0].size >= 4) {
                const int c = reg_cls(inst.defs[0].preg_val);
                if (c >= 0) next_full_def[c][inst.defs[0].preg_val.code] = static_cast<uint32_t>(j);
            }
            if (!inst.ignores_uses()) {
                for (const auto& u : inst.uses) {
                    if (u.is_preg()) clear_reg(u.preg_val);
                    else if (u.is_mem()) { clear_reg(u.mem_val.base_preg); clear_reg(u.mem_val.index_preg); }
                }
            }
            for (const auto& d : inst.defs) {
                if (d.is_mem()) { clear_reg(d.mem_val.base_preg); clear_reg(d.mem_val.index_preg); }
            }
        }
        if (kill) {
            block.instructions[j].reset();
            stats_.dead_moves_eliminated++;
            changed = true;
        }
    }
    if (changed) compact_block(block);
    return changed;
}

// Whether `reg` is dead from instruction `from` on: the first later
// instruction naming it writes all of it without reading it. A block's end,
// a call, a branch or the scan window counts as live.
bool PeepholeOptimizer::reg_dead_from(const LirBlock& block, size_t from, PReg reg) noexcept {
    const size_t n = block.instructions.size();
    for (size_t j = from; j < n && j - from <= kScanWindow; ++j) {
        const auto& c = *block.instructions[j];
        if (uses_register(c, reg)) return false;
        if (c.is_call() || c.is_branch() || c.is_terminator() || is_protected(c)) return false;
        if (defines_register(c, reg)) {
            return c.defs.size() >= 1 && c.defs[0].is_preg() && c.defs[0].preg_val == reg && c.defs[0].size >= 4;
        }
    }
    return false;
}

// A value spilled from a general register and read as a double goes through
// that register: `r = mov slot; x = movq r` (a boxed Number's bits reloaded
// for its arithmetic), and the reverse `r = movq x; slot = mov r`. The slot
// holds the same 64 bits either way, so one SSE load or store of it does
// both, when r is not read afterwards. In Matrix4.multiplyMatrices' fast
// path each of the 32 elements came through a GPR this way. x64 only.
bool PeepholeOptimizer::bitcast_through_slots(LirBlock& block) {
    bool changed = false;
    const size_t n = block.instructions.size();
    auto is_slot_mov = [](const LirInst& m) {
        return m.opcode == LirOpcode::Mov && m.defs.size() == 1 && m.uses.size() == 1 && m.uses[0].size == 8 &&
               m.defs[0].size == 8;
    };
    for (size_t i = 0; i < n; ++i) {
        if (!block.instructions[i]) continue;
        LirInst& a = *block.instructions[i];
        if (is_protected(a) || !is_slot_mov(a)) continue;
        // Load: r = mov slot, then x = movq_xg r.
        if (a.defs[0].is_preg() && a.defs[0].preg_val.is_gpr() && a.uses[0].is_spill_slot()) {
            const PReg r = a.defs[0].preg_val;
            const int32_t slot = a.uses[0].spill_slot;
            for (size_t j = i + 1; j < n && j - i <= kScanWindow; ++j) {
                if (!block.instructions[j]) continue;
                LirInst& b = *block.instructions[j];
                if (b.opcode == LirOpcode::Movq_xg && b.uses.size() == 1 && b.uses[0].is_preg() &&
                    b.uses[0].preg_val == r && b.defs.size() == 1 && b.defs[0].is_preg() &&
                    b.defs[0].size == 8 && !is_protected(b)) {
                    if (!reg_dead_from(block, j + 1, r)) break;
                    b.opcode = LirOpcode::Movsd;
                    b.uses[0] = LirOperand::slot(slot, 8);
                    block.instructions[i].reset();
                    stats_.bitcasts_through_slots++;
                    changed = true;
                    break;
                }
                if (uses_register(b, r) || defines_register(b, r) || b.is_call() || b.is_branch() ||
                    b.is_terminator() || is_protected(b)) {
                    break;
                }
                bool writes_slot = false;
                for (const auto& d : b.defs) {
                    if (d.is_spill_slot() && d.spill_slot == slot) writes_slot = true;
                }
                if (writes_slot) break;
            }
            continue;
        }
        // Store: slot = mov r, where r = movq_gx x just before it.
        if (a.defs[0].is_spill_slot() && a.uses[0].is_preg() && a.uses[0].preg_val.is_gpr() && i > 0) {
            const PReg r = a.uses[0].preg_val;
            size_t k = i;
            while (k > 0 && !block.instructions[k - 1]) --k;
            if (k == 0) continue;
            LirInst& b = *block.instructions[k - 1];
            if (b.opcode != LirOpcode::Movq_gx || is_protected(b) || b.defs.size() != 1 || !b.defs[0].is_preg() ||
                b.defs[0].preg_val != r || b.uses.size() != 1 || !b.uses[0].is_preg() || b.uses[0].size != 8) {
                continue;
            }
            if (!reg_dead_from(block, i + 1, r)) continue;
            a.opcode = LirOpcode::Movsd;
            a.uses[0] = b.uses[0];
            block.instructions[k - 1].reset();
            stats_.bitcasts_through_slots++;
            changed = true;
        }
    }
    if (changed) compact_block(block);
    return changed;
}

bool PeepholeOptimizer::simplify_arithmetic(LirBlock& block) {
    bool changed = false;
    bool removed = false;
    auto it = block.instructions.begin();
    while (it != block.instructions.end()) {
        auto& inst = **it;
        if (is_protected(inst)) {
            ++it;
            continue;
        }

        // 1. add reg, 0 / add32 reg, 0
        if ((inst.opcode == LirOpcode::Add || inst.opcode == LirOpcode::Add32) &&
            inst.defs.size() >= 1 && inst.defs[0].is_preg() &&
            !inst.uses.empty() && inst.uses.back().is_imm_int() && inst.uses.back().imm_int == 0) {
            if (are_flags_live_after(block, it, lir_arch(fn_))) {
                ++it;
                continue;
            }
            const bool is_32 = (inst.opcode == LirOpcode::Add32);
            if (inst.uses.size() >= 2 && inst.uses[0].is_preg() && inst.defs[0].preg_val == inst.uses[0].preg_val) {
                if (is_32) {
                    inst.opcode = LirOpcode::Mov32;
                    inst.uses.pop_back();
                    ++it;
                } else {
                    it->reset();
                    ++it;
                    removed = true;
                }
            } else if (inst.uses.size() >= 2) {
                inst.opcode = (is_32 ? LirOpcode::Mov32 : LirOpcode::Mov);
                inst.uses.pop_back();
                ++it;
            } else {
                ++it;
                continue;
            }
            stats_.arithmetic_simplified++;
            changed = true;
            continue;
        }

        // 2. sub reg, 0 / sub32 reg, 0
        if ((inst.opcode == LirOpcode::Sub || inst.opcode == LirOpcode::Sub32) &&
            inst.defs.size() >= 1 && inst.defs[0].is_preg() &&
            !inst.uses.empty() && inst.uses.back().is_imm_int() && inst.uses.back().imm_int == 0) {
            if (are_flags_live_after(block, it, lir_arch(fn_))) {
                ++it;
                continue;
            }
            const bool is_32 = (inst.opcode == LirOpcode::Sub32);
            if (inst.uses.size() >= 2 && inst.uses[0].is_preg() && inst.defs[0].preg_val == inst.uses[0].preg_val) {
                if (is_32) {
                    inst.opcode = LirOpcode::Mov32;
                    inst.uses.pop_back();
                    ++it;
                } else {
                    it->reset();
                    ++it;
                    removed = true;
                }
            } else if (inst.uses.size() >= 2) {
                inst.opcode = (is_32 ? LirOpcode::Mov32 : LirOpcode::Mov);
                inst.uses.pop_back();
                ++it;
            } else {
                ++it;
                continue;
            }
            stats_.arithmetic_simplified++;
            changed = true;
            continue;
        }

        // 2b. Consecutive add/sub immediate on the same GPR -> single add/sub (or fold to 0)
        if (std::next(it) != block.instructions.end() && *std::next(it)) {
            auto& next = **std::next(it);
            if (!is_protected(next)) {
                auto as_signed_add_imm = [](const LirInst& x, bool& is_32, PReg& reg, int64_t& imm) noexcept -> bool {
                    if (x.opcode == LirOpcode::Add || x.opcode == LirOpcode::Sub) is_32 = false;
                    else if (x.opcode == LirOpcode::Add32 || x.opcode == LirOpcode::Sub32) is_32 = true;
                    else return false;
                    if (x.defs.size() != 1 || x.uses.size() != 2) return false;
                    if (!x.defs[0].is_preg() || !x.defs[0].preg_val.is_gpr()) return false;
                    if (!x.uses[0].is_preg() || x.uses[0].preg_val != x.defs[0].preg_val ||
                        x.uses[0].size != x.defs[0].size || !x.uses[1].is_imm_int()) {
                        return false;
                    }
                    const int64_t raw = x.uses[1].imm_int;
                    if (raw < INT32_MIN || raw > INT32_MAX) return false;
                    reg = x.defs[0].preg_val;
                    const bool is_sub = (x.opcode == LirOpcode::Sub || x.opcode == LirOpcode::Sub32);
                    imm = is_sub ? -raw : raw;
                    return true;
                };
                bool is_32_0 = false, is_32_1 = false;
                PReg r0, r1;
                int64_t v0 = 0, v1 = 0;
                if (as_signed_add_imm(inst, is_32_0, r0, v0) &&
                    as_signed_add_imm(next, is_32_1, r1, v1) &&
                    is_32_0 == is_32_1 && r0 == r1 &&
                    !are_flags_live_after(block, it, lir_arch(fn_)) &&
                    !are_flags_live_after(block, std::next(it), lir_arch(fn_))) {
                    const int64_t sum = v0 + v1;
                    if (sum >= -4095 && sum <= 4095) {
                        if (sum == 0) {
                            if (is_32_0) {
                                inst.opcode = LirOpcode::Mov32;
                                inst.uses.pop_back();
                            } else {
                                it->reset();
                            }
                        } else {
                            inst.opcode = (sum > 0) ? (is_32_0 ? LirOpcode::Add32 : LirOpcode::Add)
                                                    : (is_32_0 ? LirOpcode::Sub32 : LirOpcode::Sub);
                            inst.uses[1] = LirOperand::imm(sum > 0 ? sum : -sum, inst.defs[0].size);
                        }
                        std::next(it)->reset();
                        removed = true;
                        stats_.arithmetic_simplified++;
                        changed = true;
                        it = std::next(it, 2);
                        continue;
                    }
                }
            }
        }

        // 3. imul reg, 1 / imul32 reg, 1
        if ((inst.opcode == LirOpcode::Imul || inst.opcode == LirOpcode::Imul32) &&
            inst.defs.size() >= 1 && inst.defs[0].is_preg() &&
            !inst.uses.empty() && inst.uses.back().is_imm_int() && inst.uses.back().imm_int == 1) {
            if (are_flags_live_after(block, it, lir_arch(fn_))) {
                ++it;
                continue;
            }
            const bool is_32 = (inst.opcode == LirOpcode::Imul32);
            if (inst.uses.size() >= 2 && inst.uses[0].is_preg() && inst.defs[0].preg_val == inst.uses[0].preg_val) {
                if (is_32) {
                    inst.opcode = LirOpcode::Mov32;
                    inst.uses.pop_back();
                    ++it;
                } else {
                    it->reset();
                    ++it;
                    removed = true;
                }
            } else if (inst.uses.size() >= 2) {
                inst.opcode = (is_32 ? LirOpcode::Mov32 : LirOpcode::Mov);
                inst.uses.pop_back();
                ++it;
            } else {
                ++it;
                continue;
            }
            stats_.arithmetic_simplified++;
            changed = true;
            continue;
        }

        // 4. mov reg, 0 -> xor32 reg, reg (for GPR zeroing)
        if ((inst.opcode == LirOpcode::Mov || inst.opcode == LirOpcode::Mov32) &&
            inst.defs.size() == 1 && inst.defs[0].is_preg() && inst.defs[0].preg_val.is_gpr() &&
            inst.uses.size() == 1 && inst.uses[0].is_imm_int() && inst.uses[0].imm_int == 0) {
            if (!are_flags_live_after(block, it, lir_arch(fn_))) {
                PReg reg = inst.defs[0].preg_val;
                inst.opcode = LirOpcode::Xor32;
                inst.defs = {LirOperand::preg(reg, 4)};
                inst.uses = {LirOperand::preg(reg, 4), LirOperand::preg(reg, 4)};
                stats_.arithmetic_simplified++;
                changed = true;
                ++it;
                continue;
            }
        }

        // 5. lea reg, [reg + other] -> add reg, other
        //    lea reg, [other + reg] -> add reg, other
        //    lea reg, [reg + disp]  -> add reg, disp
        if (inst.opcode == LirOpcode::Lea && inst.defs.size() == 1 && inst.defs[0].is_preg() &&
            inst.uses.size() == 1 && inst.uses[0].is_mem()) {
            if (!are_flags_live_after(block, it, lir_arch(fn_))) {
                PReg dst_reg = inst.defs[0].preg_val;
                uint8_t sz = inst.defs[0].size;
                const auto& mem = inst.uses[0].mem_val;

                if (mem.base_preg == dst_reg && mem.index_preg.is_valid() && mem.scale == x64::Scale::One && mem.disp == 0) {
                    inst.opcode = (sz == 4 ? LirOpcode::Add32 : LirOpcode::Add);
                    inst.uses = {LirOperand::preg(dst_reg, sz), LirOperand::preg(mem.index_preg, sz)};
                    stats_.arithmetic_simplified++;
                    changed = true;
                    ++it;
                    continue;
                } else if (mem.index_preg == dst_reg && mem.base_preg.is_valid() && mem.scale == x64::Scale::One && mem.disp == 0) {
                    inst.opcode = (sz == 4 ? LirOpcode::Add32 : LirOpcode::Add);
                    inst.uses = {LirOperand::preg(dst_reg, sz), LirOperand::preg(mem.base_preg, sz)};
                    stats_.arithmetic_simplified++;
                    changed = true;
                    ++it;
                    continue;
                } else if (mem.base_preg == dst_reg && !mem.index_preg.is_valid() && mem.disp != 0) {
                    inst.opcode = (sz == 4 ? LirOpcode::Add32 : LirOpcode::Add);
                    inst.uses = {LirOperand::preg(dst_reg, sz), LirOperand::imm(mem.disp, sz)};
                    stats_.arithmetic_simplified++;
                    changed = true;
                    ++it;
                    continue;
                }
            }
        }

        ++it;
    }
    if (removed) compact_block(block);
    return changed;
}

bool PeepholeOptimizer::simplify_branches(LirBlock& block, size_t block_index) {
    if (block_index + 1 >= fn_.blocks.size() || block.instructions.empty()) {
        return false;
    }

    uint32_t next_block_id = fn_.blocks[block_index + 1]->id;
    bool changed = false;

    // Case 1: Trailing unconditional jump to immediate fallthrough block
    if (block.instructions.back()->opcode == LirOpcode::Jmp &&
        !block.instructions.back()->uses.empty() &&
        block.instructions.back()->uses[0].is_label() &&
        block.instructions.back()->uses[0].label_id == next_block_id) {
        block.instructions.pop_back();
        stats_.branches_simplified++;
        changed = true;
    }

    // Case 2: Jcc Cond, T1 followed by Jmp T2
    if (block.instructions.size() >= 2) {
        size_t n = block.instructions.size();
        auto& jcc = *block.instructions[n - 2];
        auto& jmp = *block.instructions[n - 1];

        if (jcc.opcode == LirOpcode::Jcc && jmp.opcode == LirOpcode::Jmp &&
            !jcc.uses.empty() && jcc.uses[0].is_label() &&
            !jmp.uses.empty() && jmp.uses[0].is_label()) {
            uint32_t t_true = jcc.uses[0].label_id;
            uint32_t t_false = jmp.uses[0].label_id;

            if (t_false == next_block_id) {
                block.instructions.pop_back();
                stats_.branches_simplified++;
                changed = true;
            } else if (t_true == next_block_id) {
                jcc.condition = x64::invert(jcc.condition);
                jcc.uses[0] = LirOperand::label(t_false);
                block.instructions.pop_back();
                stats_.branches_simplified++;
                changed = true;
            }
        }
    }

    return changed;
}

bool PeepholeOptimizer::propagate_copies(LirBlock& block) {
    bool changed = false;
    for (size_t i = 0; i < block.instructions.size(); ++i) {
        const auto& mov_inst = *block.instructions[i];
        if (is_protected(mov_inst)) continue;

        bool is_reg_move = (mov_inst.opcode == LirOpcode::Mov || mov_inst.opcode == LirOpcode::Mov32 ||
                            mov_inst.opcode == LirOpcode::Movsd || mov_inst.opcode == LirOpcode::Movss ||
                            mov_inst.opcode == LirOpcode::Movaps || mov_inst.opcode == LirOpcode::Vmovaps ||
                            mov_inst.opcode == LirOpcode::Vmovups) &&
                           mov_inst.defs.size() == 1 && mov_inst.defs[0].is_preg() &&
                           mov_inst.uses.size() == 1 && mov_inst.uses[0].is_preg() &&
                           mov_inst.defs[0].preg_val != mov_inst.uses[0].preg_val;
        if (!is_reg_move) continue;

        PReg dst_reg = mov_inst.defs[0].preg_val;
        PReg src_reg = mov_inst.uses[0].preg_val;
        uint8_t sz = mov_inst.defs[0].size;
        if (is_untracked_emitter_scratch(src_reg)) continue;

        if (src_reg.is_gpr()) {
            if (fn_.calling_conv.target().is_aarch64()) {
                if (src_reg.code == 31) continue; // SP
            } else {
                if (src_reg.code == 4) continue; // RSP
            }
        }

        for (size_t j = i + 1; j < block.instructions.size() && j - i <= kScanWindow; ++j) {
            auto& candidate = *block.instructions[j];
            if (is_protected(candidate)) break;
            if (candidate.is_call() || candidate.is_branch() || candidate.is_terminator()) break;

            if (defines_register(candidate, src_reg)) {
                break;
            }
            if (implicitly_clobbers_scratch(candidate, src_reg)) {
                break;
            }

            for (size_t u_idx = 0; u_idx < candidate.uses.size(); ++u_idx) {
                if (!candidate.defs.empty() && candidate.defs[0].is_preg() && candidate.defs[0].preg_val == dst_reg) {
                    continue;
                }
                // An operand pinned to its register (idiv's RAX, a shift's
                // CL, a call argument) is read from that register whatever
                // the operand says; renaming it would only hide the read.
                if (u_idx < candidate.use_constraints.size() && candidate.use_constraints[u_idx].has_fixed_preg) {
                    continue;
                }
                if (candidate.uses[u_idx].is_preg() && candidate.uses[u_idx].preg_val == dst_reg &&
                    candidate.uses[u_idx].size == sz) {
                    candidate.uses[u_idx].preg_val = src_reg;
                    stats_.redundant_moves_eliminated++;
                    changed = true;
                }
            }

            if (defines_register(candidate, dst_reg)) {
                break;
            }
        }
    }
    return changed;
}

bool PeepholeOptimizer::fold_setcc_test_jcc(LirBlock& block) {
    bool changed = false;
    bool removed = false;
    const size_t n = block.instructions.size();
    for (size_t i = 0; i < n; ++i) {
        if (!block.instructions[i]) continue;
        const auto& test_inst = *block.instructions[i];
        if (test_inst.opcode != LirOpcode::Test32 || is_protected(test_inst)) continue;
        if (test_inst.uses.size() != 2 || !test_inst.uses[0].is_preg() || !test_inst.uses[1].is_preg()) continue;
        if (test_inst.uses[0].preg_val != test_inst.uses[1].preg_val || !test_inst.uses[0].preg_val.is_gpr()) {
            continue;
        }
        size_t j = i + 1;
        while (j < n && !block.instructions[j]) ++j;
        if (j >= n) break;
        auto& jcc_inst = *block.instructions[j];
        if (is_protected(jcc_inst) || jcc_inst.opcode != LirOpcode::Jcc) continue;
        if (jcc_inst.condition != x64::Condition::E && jcc_inst.condition != x64::Condition::NE) continue;
        if (are_flags_live_after(block, block.instructions.begin() + static_cast<ptrdiff_t>(j), Arch::x64)) {
            continue;
        }

        PReg cur_reg = test_inst.uses[0].preg_val;
        bool seen_movzx8 = false;
        size_t steps = 0;
        for (size_t k = i; k > 0 && steps < 16;) {
            --k;
            if (!block.instructions[k]) continue;
            ++steps;
            const auto& prev = *block.instructions[k];
            if (is_protected(prev)) break;
            if (seen_movzx8 && prev.opcode == LirOpcode::Setcc && prev.defs.size() == 1 &&
                prev.defs[0].is_preg() && prev.defs[0].preg_val == cur_reg) {
                jcc_inst.condition =
                    (jcc_inst.condition == x64::Condition::E) ? x64::invert(prev.condition) : prev.condition;
                block.instructions[i].reset();
                stats_.branches_simplified++;
                removed = changed = true;
                break;
            }
            if (lir_flag_effect(prev, Arch::x64) != FlagEffect::None) break;
            if (prev.opcode == LirOpcode::Movzx8 && prev.defs.size() == 1 && prev.defs[0].is_preg() &&
                prev.defs[0].preg_val == cur_reg && prev.uses.size() == 1 && prev.uses[0].is_preg() &&
                prev.uses[0].preg_val.is_gpr()) {
                seen_movzx8 = true;
                cur_reg = prev.uses[0].preg_val;
                continue;
            }
            if ((prev.opcode == LirOpcode::Mov32 || prev.opcode == LirOpcode::Mov) &&
                prev.defs.size() == 1 && prev.defs[0].is_preg() && prev.defs[0].preg_val == cur_reg &&
                prev.uses.size() == 1 && prev.uses[0].is_preg() && prev.uses[0].preg_val.is_gpr()) {
                cur_reg = prev.uses[0].preg_val;
                continue;
            }
            if (defines_register(prev, cur_reg)) break;
        }
    }
    if (removed) compact_block(block);
    return changed;
}

bool PeepholeOptimizer::optimize_block(LirBlock& block, size_t block_index) {
    bool changed = false;
    changed |= eliminate_redundant_moves(block);
    changed |= propagate_copies(block);
    changed |= eliminate_load_after_store(block);
    changed |= eliminate_dead_parallel_copy_defs(block);
    changed |= eliminate_dead_moves(block);
    if (fn_.frame.num_spill_slots > 0 || fn_.frame.has_stack_args) changed |= bitcast_through_slots(block);
    changed |= simplify_arithmetic(block);
    if (lir_arch(fn_) == Arch::x64) changed |= fold_setcc_test_jcc(block);
    changed |= simplify_branches(block, block_index);
    return changed;
}

bool PeepholeOptimizer::run_pass() {
    bool changed = false;
    for (size_t i = 0; i < fn_.blocks.size(); ++i) {
        changed |= optimize_block(*fn_.blocks[i], i);
    }
    // After the block passes, which can forward a store into a reload or
    // drop a jump, and over the layout as it now stands.
    bool has_spills = false;
    std::vector<char> zext_inherits;
    const std::vector<char> inherits = compute_fallthrough_only(has_spills, zext_inherits);
    if (has_spills) {
        changed |= eliminate_store_after_load(inherits);
        changed |= reuse_scratch_reloads(inherits);
    }
    changed |= eliminate_redundant_zext32(zext_inherits);
    changed |= eliminate_redundant_compares(inherits);
    return changed;
}

PeepholeStats PeepholeOptimizer::run() {
    constexpr size_t kMaxPasses = 8;
    const size_t n = fn_.blocks.size();
    std::vector<uint8_t> dirty(n, 1);
    for (size_t pass = 0; pass < kMaxPasses; ++pass) {
        bool changed = false;
        for (size_t i = 0; i < n; ++i) {
            if (!dirty[i]) continue;
            dirty[i] = 0;
            if (optimize_block(*fn_.blocks[i], i)) {
                changed = true;
                dirty[i] = 1;
                if (i + 1 < n) dirty[i + 1] = 1;
            }
        }
        bool has_spills = false;
        std::vector<char> zext_inherits;
        const std::vector<char> inherits = compute_fallthrough_only(has_spills, zext_inherits);
        bool cross = false;
        if (has_spills) {
            cross |= eliminate_store_after_load(inherits);
            cross |= reuse_scratch_reloads(inherits);
        }
        cross |= eliminate_redundant_zext32(zext_inherits);
        cross |= eliminate_redundant_compares(inherits);
        if (cross) {
            changed = true;
            std::fill(dirty.begin(), dirty.end(), uint8_t{1});
        }
        if (!changed) break;
    }
    return stats_;
}

PeepholeStats run_lir_peephole_optimizations(LirFunction& fn) {
    PeepholeOptimizer opt(fn);
    return opt.run();
}

} // namespace brass::codegen
