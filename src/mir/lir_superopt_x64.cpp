#include <brass/mir/superopt.hpp>
#include <brass/verify/smt_equiv.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace brass {

bool run_x64_lir_superopt(
    codegen::LirBlock& block,
    const SuperoptOptions& opts) {

    using codegen::LirBlock;
    using codegen::LirInst;
    using codegen::LirOpcode;
    using codegen::LirOperand;

    auto clone_block = [](const LirBlock& src) -> LirBlock {
        LirBlock dst(src.id, src.name);
        dst.loop_depth = src.loop_depth;
        dst.x64_label = src.x64_label;
        dst.is_landing_pad = src.is_landing_pad;
        dst.instructions.reserve(src.instructions.size());
        for (const auto& inst : src.instructions) {
            if (inst) {
                dst.instructions.push_back(std::make_unique<LirInst>(*inst));
            }
        }
        return dst;
    };

    auto is_pure_alu_or_mov = [](LirOpcode op) noexcept {
        switch (op) {
            case LirOpcode::Mov:
            case LirOpcode::Mov32:
            case LirOpcode::Lea:
            case LirOpcode::Add:
            case LirOpcode::Add32:
            case LirOpcode::Sub:
            case LirOpcode::Sub32:
            case LirOpcode::Imul:
            case LirOpcode::Imul32:
            case LirOpcode::And:
            case LirOpcode::And32:
            case LirOpcode::Or:
            case LirOpcode::Or32:
            case LirOpcode::Xor:
            case LirOpcode::Xor32:
            case LirOpcode::Shl:
            case LirOpcode::Shl32:
            case LirOpcode::Shr:
            case LirOpcode::Shr32:
            case LirOpcode::Sar:
            case LirOpcode::Sar32:
                return true;
            default:
                return false;
        }
    };

    // Whether an operand reads `r`: as the register itself, or as a memory
    // operand's base or index.
    auto reads_reg = [](const LirOperand& op, codegen::PReg r) noexcept {
        if (op.is_preg()) return op.preg_val == r;
        if (op.is_mem()) return op.mem_val.base_preg == r || op.mem_val.index_preg == r;
        return false;
    };

    bool any_changed = false;
    bool progress = true;
    const uint16_t gpr_mask = static_cast<uint16_t>(opts.lir_live_out_gpr_mask & 0xFFFFu);
    // Every XMM register is live out, as every vector register is on arm64:
    // the block's later readers are not known here, and a value loaded into
    // one (`movsd xmm13, [rcx + rdi*8]`) is as much the block's result as a
    // general register's.
    constexpr uint32_t xmm_mask = 0xFFFFu;

    while (progress) {
        progress = false;

        // 1. Try 2-instruction window collapse `[i, i + 1]` -> single instruction
        for (size_t i = 0; i + 1 < block.instructions.size(); ++i) {
            const LirInst* i0 = block.instructions[i].get();
            const LirInst* i1 = block.instructions[i + 1].get();
            if (!i0 || !i1 || i0->is_patchable || i1->is_patchable ||
                !is_pure_alu_or_mov(i0->opcode) || !is_pure_alu_or_mov(i1->opcode)) continue;
            if (i0->defs.size() != 1 || i1->defs.size() != 1) continue;
            const LirOperand& d0 = i0->defs[0];
            const LirOperand& d1 = i1->defs[0];
            if (!d0.is_preg() || !d1.is_preg() || d0.preg_val != d1.preg_val) continue;

            std::vector<LirInst> candidates;
            // (a) Overwritten Mov/ALU where i1 is Mov(r, imm/reg/mem) not
            // reading r (`mov rcx, rdi; mov rcx, [rcx + 80]` reads it)
            if (i1->opcode == LirOpcode::Mov && i1->uses.size() == 1 &&
                !reads_reg(i1->uses[0], d0.preg_val)) {
                candidates.push_back(*i1);
            }
            // (b) Mov(r, imm1); Add/Sub(r, r, imm2) -> Mov(r, imm1 +/- imm2)
            if (i0->opcode == LirOpcode::Mov && i0->uses.size() == 1 && i0->uses[0].is_imm_int() &&
                (i1->opcode == LirOpcode::Add || i1->opcode == LirOpcode::Sub) &&
                i1->uses.size() == 2 && i1->uses[0].is_preg() && i1->uses[0].preg_val == d0.preg_val &&
                i1->uses[1].is_imm_int()) {
                LirInst folded = *i0;
                uint64_t v0 = static_cast<uint64_t>(i0->uses[0].imm_int);
                uint64_t v1 = static_cast<uint64_t>(i1->uses[1].imm_int);
                uint64_t res = (i1->opcode == LirOpcode::Add) ? (v0 + v1) : (v0 - v1);
                folded.uses[0] = LirOperand::imm(static_cast<int64_t>(res), 8);
                candidates.push_back(std::move(folded));
            }

            bool accepted = false;
            for (const LirInst& cand_inst : candidates) {
                LirBlock cand_block = clone_block(block);
                *cand_block.instructions[i] = cand_inst;
                cand_block.instructions.erase(cand_block.instructions.begin() + static_cast<std::ptrdiff_t>(i + 1));
                if (opts.stats) opts.stats->solver_queries++;
                auto eq = verify::verify_x64_lir_block_equivalence(
                    block, cand_block, gpr_mask, xmm_mask, opts.lir_check_flags);
                if (eq.status == verify::EquivStatus::ProvenEquivalent) {
                    block.instructions = std::move(cand_block.instructions);
                    if (opts.stats) opts.stats->lir_windows_optimized++;
                    any_changed = true;
                    progress = true;
                    accepted = true;
                    break;
                }
            }
            if (accepted) break;
        }
        if (progress) continue;

        // 2. Try single-instruction redundant instruction elision (`[i]` -> empty)
        for (size_t i = 0; i < block.instructions.size(); ++i) {
            const LirInst* inst = block.instructions[i].get();
            if (!inst || inst->is_patchable || !is_pure_alu_or_mov(inst->opcode) || inst->defs.size() != 1) continue;
            const LirOperand& dst = inst->defs[0];
            if (!dst.is_preg()) continue;

            bool plausible = false;
            if (inst->opcode == LirOpcode::Mov && inst->uses.size() == 1 &&
                inst->uses[0].is_preg() && inst->uses[0].preg_val == dst.preg_val) {
                plausible = true;
            } else if ((inst->opcode == LirOpcode::Add || inst->opcode == LirOpcode::Sub ||
                        inst->opcode == LirOpcode::Or || inst->opcode == LirOpcode::Xor ||
                        inst->opcode == LirOpcode::Shl || inst->opcode == LirOpcode::Shr ||
                        inst->opcode == LirOpcode::Sar) &&
                       inst->uses.size() == 2 && inst->uses[1].is_imm_int() && inst->uses[1].imm_int == 0) {
                plausible = true;
            } else if (inst->opcode == LirOpcode::Imul && inst->uses.size() == 2 &&
                       inst->uses[1].is_imm_int() && inst->uses[1].imm_int == 1) {
                plausible = true;
            } else if (inst->opcode == LirOpcode::And && inst->uses.size() == 2 &&
                       inst->uses[1].is_imm_int() && inst->uses[1].imm_int == -1) {
                plausible = true;
            }

            if (!plausible) continue;

            LirBlock cand_block = clone_block(block);
            cand_block.instructions.erase(cand_block.instructions.begin() + static_cast<std::ptrdiff_t>(i));
            if (opts.stats) opts.stats->solver_queries++;
            auto eq = verify::verify_x64_lir_block_equivalence(
                block, cand_block, gpr_mask, xmm_mask, opts.lir_check_flags);
            if (eq.status == verify::EquivStatus::ProvenEquivalent) {
                block.instructions = std::move(cand_block.instructions);
                if (opts.stats) opts.stats->lir_windows_optimized++;
                any_changed = true;
                progress = true;
                break;
            }
        }
    }

    return any_changed;
}

} // namespace brass
