#pragma once

// Register allocation for the bytecode compiler: SSA values are mapped to
// VM registers so that values whose live ranges do not overlap share one.
//
// Each value gets one conservative interval, the hull of every position it
// is live at (its definition, its uses, the start of every block it is live
// into and the end of every block it is live out of). Intervals are closed,
// so a value never shares a register with an operand of the instruction
// that defines it, and the lowering may write a result before it has read
// all of its operands. Values share registers only with values of the same
// type, which keeps BytecodeFunction::register_types exact (the GC and the
// deopt/throw paths read it).

#include <brass/mir/dense_id_map.hpp>
#include <brass/vm/bytecode.hpp>
#include <brass/mir/function.hpp>
#include <brass/mir/block.hpp>
#include <brass/mir/instruction.hpp>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace brass::detail {

// Blocks in emission order (the entry block first) and the CFG between
// them, including the edges the bytecode adds: invoke -> unwind block and
// guard -> its resume block.
struct BlockLayout {
    std::vector<const BasicBlock*> order;
    DenseIdMap<BasicBlock, uint32_t> index;
    std::vector<std::vector<uint32_t>> succs;
    std::vector<std::vector<uint32_t>> preds;
};

BlockLayout build_block_layout(const Function& fn);

struct RegisterAssignment {
    DenseIdMap<Value, BcReg> reg;
    std::vector<Type> register_types; // per register
    uint32_t num_registers = 0;       // allocated registers (no scratch)
    uint32_t num_values = 0;          // SSA values allocated
    // The registers of the values live at each call, invoke and safepoint
    // (by liveness, not by interval: an interval may hold a point where its
    // value was never written; its operands included, its result not): what
    // a collection run while a frame is stopped there has to root.
    // Stored flat in emission order: safepoint i is safepoint_insts[i] with
    // sorted live registers safepoint_regs[safepoint_offsets[i]..safepoint_offsets[i+1]].
    std::vector<const Instruction*> safepoint_insts;
    std::vector<uint32_t> safepoint_offsets;
    std::vector<BcReg> safepoint_regs;
};

// Whether a collection may run while a frame is stopped at `inst`.
bool is_gc_safepoint(const Instruction& inst) noexcept;

// Throws std::runtime_error when the function needs more registers than
// the encoding holds, or uses a value it never defines.
RegisterAssignment allocate_bytecode_registers(const Function& fn, const BlockLayout& layout);

// Calls `fn` with each branch target of a terminator (br / br_if / switch /
// invoke), in a fixed order; nothing for other instructions.
template <typename Fn>
void for_each_branch_target(const Instruction& inst, Fn&& fn) {
    switch (inst.opcode()) {
        case Opcode::br:
            fn(inst.branch_target());
            break;
        case Opcode::br_if:
            fn(inst.true_target());
            fn(inst.false_target());
            break;
        case Opcode::switch_:
            for (const auto& sc : inst.switch_cases()) fn(sc.target);
            fn(inst.default_target());
            break;
        case Opcode::invoke:
            fn(inst.normal_target());
            fn(inst.unwind_target());
            break;
        default:
            break;
    }
}

// The branch targets of a terminator, as a list (for_each_branch_target's).
std::vector<const BranchTarget*> branch_targets_of(const Instruction& inst);

} // namespace brass::detail
