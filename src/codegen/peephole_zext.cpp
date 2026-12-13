#include <brass/codegen/peephole.hpp>
#include <brass/codegen/lir_flags.hpp>
#include <brass/target/x64/x64_operands.hpp>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brass::codegen {

namespace {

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

bool ends_all_zext(const LirInst& inst) {
    if (inst.is_call() || inst.resume_id != 0 || is_atomic_lir(inst.opcode)) return true;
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

bool is_implicit_scratch_gpr(bool a64, PReg r) noexcept {
    if (!r.is_valid()) return true;
    if (a64) return r.code == 15 || r.code == 16 || r.code == 17;
    return r.code == 10 || r.code == 11;
}

std::vector<char> fallthrough_only_zext(const LirFunction& fn) {
    const size_t n = fn.blocks.size();
    std::vector<char> only(n, 0);
    std::unordered_map<uint32_t, uint32_t> branch_refs;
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
    for (const auto& rp : fn.resume_entries) unwind_targets.insert(rp.second);
    for (size_t k = 1; k < n; ++k) {
        const LirBlock& prev = *fn.blocks[k - 1];
        const LirBlock& cur = *fn.blocks[k];
        if (cur.is_landing_pad || unwind_targets.count(cur.id)) continue;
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
        if (!last || (!last->is_branch() && !last->is_terminator())) {
            falls_in = (refs == 0);
        } else if (last->opcode == LirOpcode::Jcc) {
            falls_in = (refs == 0);
        } else if (last->opcode == LirOpcode::Jmp && !last->uses.empty() && last->uses[0].is_label() &&
                   last->uses[0].label_id == cur.id) {
            falls_in = (refs == 1);
        }
        if (falls_in) only[k] = 1;
    }
    return only;
}

}  // namespace

bool PeepholeOptimizer::eliminate_redundant_zext32() {
    const bool a64 = fn_.calling_conv.target().is_aarch64();
    const std::vector<char> inherits = fallthrough_only_zext(fn_);
    uint32_t zext_mask = 0;
    bool changed = false;

    for (size_t bi = 0; bi < fn_.blocks.size(); ++bi) {
        if (!inherits[bi]) zext_mask = 0;
        LirBlock& block = *fn_.blocks[bi];
        bool block_changed = false;
        const size_t n = block.instructions.size();
        for (size_t i = 0; i < n; ++i) {
            if (!block.instructions[i]) continue;
            const LirInst& inst = *block.instructions[i];

            const bool plain_zext_self =
                inst.opcode == LirOpcode::Mov32 && !is_protected(inst) && inst.safepoint_id == 0 &&
                inst.resume_id == 0 && !inst.is_patchable && inst.clobbered_gprs == 0 &&
                inst.clobbered_xmms == 0 && inst.defs.size() == 1 && inst.uses.size() == 1 &&
                inst.defs[0].is_preg() && inst.uses[0].is_preg() &&
                inst.defs[0].size == 4 && inst.uses[0].size == 4 &&
                inst.defs[0].preg_val == inst.uses[0].preg_val && inst.defs[0].preg_val.is_gpr() &&
                inst.defs[0].preg_val.code < 32 && !is_implicit_scratch_gpr(a64, inst.defs[0].preg_val);
            if (plain_zext_self && (zext_mask & (1u << inst.defs[0].preg_val.code)) != 0) {
                block.instructions[i].reset();
                stats_.redundant_moves_eliminated++;
                block_changed = changed = true;
                continue;
            }
            if (ends_all_zext(inst) || is_protected(inst) ||
                ((inst.is_branch() || inst.is_terminator()) && inst.opcode != LirOpcode::Jcc)) {
                zext_mask = 0;
                continue;
            }

            bool propagate_mov = false;
            PReg mov_dst{};
            if (inst.opcode == LirOpcode::Mov && inst.clobbered_gprs == 0 && inst.defs.size() == 1 &&
                inst.uses.size() == 1 && inst.defs[0].is_preg() && inst.uses[0].is_preg() &&
                inst.defs[0].size == 8 && inst.uses[0].size == 8) {
                const PReg dst = inst.defs[0].preg_val, src = inst.uses[0].preg_val;
                if (dst.is_gpr() && dst.code < 32 && !is_implicit_scratch_gpr(a64, dst) &&
                    src.is_gpr() && src.code < 32 && (zext_mask & (1u << src.code)) != 0) {
                    propagate_mov = true;
                    mov_dst = dst;
                }
            }
            PReg def_zext{};
            if (inst.defs.size() == 1 && inst.defs[0].is_preg() && inst.defs[0].preg_val.is_gpr() &&
                inst.defs[0].preg_val.code < 32 && is_zero_ext32_def(inst, inst.defs[0].preg_val) &&
                !is_implicit_scratch_gpr(a64, inst.defs[0].preg_val)) {
                def_zext = inst.defs[0].preg_val;
            }
            for (uint32_t bit = 0, m = zext_mask; m != 0; ++bit, m >>= 1) {
                if ((m & 1u) == 0) continue;
                const PReg r = a64 ? PReg::aarch64_gpr(static_cast<aarch64::GPR>(bit))
                                   : PReg::gpr(static_cast<x64::GPR>(bit));
                if (defines_register(inst, r) || implicitly_clobbers_scratch(inst, r)) zext_mask &= ~(1u << bit);
            }
            if (propagate_mov) zext_mask |= (1u << mov_dst.code);
            else if (def_zext.is_valid()) zext_mask |= (1u << def_zext.code);
        }
        if (block_changed) {
            std::erase_if(block.instructions, [](const std::unique_ptr<LirInst>& p) { return !p; });
        }
    }
    return changed;
}

}  // namespace brass::codegen
