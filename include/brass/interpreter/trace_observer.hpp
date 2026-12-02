#pragma once

#include <brass/interpreter/frame.hpp>
#include <brass/interpreter/value.hpp>
#include <brass/mir/block.hpp>
#include <brass/mir/function.hpp>
#include <brass/mir/instruction.hpp>
#include <cstddef>

namespace brass {

class Interpreter;

// Optional zero-overhead execution observer for brass::Interpreter.
// When null (the default), the interpreter executes only a single null check
// marked [[unlikely]] per block/instruction with no MIR cloning or rewriting.
struct StepTraceObserver {
    virtual ~StepTraceObserver() = default;

    // Fired upon entering `bb` after its block parameters have been bound in `frame`.
    virtual void on_block_enter(Interpreter& interp,
                                const Function& fn,
                                const BasicBlock& bb,
                                const InterpreterFrame& frame,
                                size_t call_depth) {
        (void)interp; (void)fn; (void)bb; (void)frame; (void)call_depth;
    }

    // Fired immediately after executing a non-terminating instruction `inst` in `bb`.
    virtual void on_inst_post(Interpreter& interp,
                              const Function& fn,
                              const BasicBlock& bb,
                              const Instruction& inst,
                              const InterpreterFrame& frame,
                              size_t call_depth) {
        (void)interp; (void)fn; (void)bb; (void)inst; (void)frame; (void)call_depth;
    }

    // Fired immediately before `Opcode::ret` returns `ret_val` from `fn`.
    virtual void on_function_return(Interpreter& interp,
                                    const Function& fn,
                                    const BasicBlock& bb,
                                    const RuntimeValue& ret_val,
                                    const InterpreterFrame& frame,
                                    size_t call_depth) {
        (void)interp; (void)fn; (void)bb; (void)ret_val; (void)frame; (void)call_depth;
    }
};

} // namespace brass
