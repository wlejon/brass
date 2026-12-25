#pragma once

#include <brass/mir/block.hpp>
#include <brass/mir/instruction.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <cstddef>

namespace brass {

// An innermost loop with one latch, left only at its header, by a counter
// that goes up by one while it is below a limit the loop does not change.
struct CountedLoop {
    BasicBlock* header = nullptr;
    BasicBlock* body = nullptr;            // where the header goes on
    BasicBlock* latch = nullptr;
    Instruction* cmp = nullptr;            // slt or ult: counter, limit
    size_t iv = 0;                         // the counter among the header's parameters
    Value* limit = nullptr;
    const BranchTarget* back = nullptr;    // the latch's edge to the header
};

bool match_counted_loop(const LoopInfo& loop, CountedLoop& out);

} // namespace brass
