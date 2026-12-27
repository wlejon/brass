#pragma once

// What the coordinator keeps of one loop header's OSR code, for its two
// files: osr_coordinator.cpp and osr_provided.cpp.

#include <brass/codegen/jit_exec.hpp>
#include <brass/mir/osr_entry.hpp>
#include <brass/runtime/multi_tier_pipeline.hpp>
#include <brass/runtime/osr_coordinator.hpp>
#include <brass/vm/fast_interpreter.hpp>
#include "../vm/fast_interpreter_impl.hpp"

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace brass::runtime {

struct OsrCoordinator::Entry {
    // Invalid: the code's speculation failed deopt_threshold times; it is
    // never entered again, but frames may still be running it, so it stays
    // alive (retired_) until the program is released.
    enum class State : uint8_t { Compiling, Ready, Failed, Invalid };
    std::atomic<State> state{State::Compiling};
    OsrEntryPlan plan;
    std::string name;
    std::shared_ptr<codegen::JitExecutionEngine> jit;
    // A bridge's code (osr_bridge.cpp), in place of `jit`.
    std::shared_ptr<codegen::BaselineCompiledFunction> baseline;
    void* entry = nullptr;
    const BasicBlock* header = nullptr;
    // A very large function's, whose compile takes long (holds_tier1).
    bool slow = false;
    std::atomic<uint64_t> deopts{0};
    mutable std::atomic<bool> entered{false};
    // The code's leave flag (OsrEntryPlan::leave_check), read by the code at
    // each backedge to its header: set when the code is invalidated, so a
    // frame still in it goes back to the interpreter there instead of
    // calling a failing callee copy on every iteration.
    mutable std::atomic<uint64_t> leave{0};
    // Under the coordinator's mutex: for a loop header of the same function
    // a frame asked at while this entry compiled, whether `header` can be
    // reached from it (block_reaches).
    std::unordered_map<const BasicBlock*, bool> reached_from;
    // Where a frame goes on after each exit of the plan (enter): the exit
    // block's pc and the registers of its values, worked out against the
    // frame's bytecode by the first thread to enter; the program's other
    // threads wait for it. `resumable` false: some exit has no pc or a value
    // no register, and the code is not entered.
    struct ExitResume {
        uint32_t pc = 0;
        std::vector<uint32_t> regs;
    };
    mutable std::once_flag resumes_known;
    mutable bool resumable = false;
    mutable std::vector<ExitResume> resumes;
    // Code the front end built for the loop (osr_provided.cpp), in place of
    // the plan's: what its parameters are, in order, where it may leave the
    // call for the frame to finish (`resumes` too is by these then), and the
    // type of what it returns, the front end's own when it has exits.
    bool provided = false;
    std::vector<MultiTierPipeline::OsrExit> exits;
    Type returns;
    // Its request left the frame's values in seen_ (OsrCoordinator::drop).
    bool seen_kept = false;
    bool build_cancelled = false;  // the front end gave its build up for a stop (the compiling worker's)
    std::vector<MultiTierPipeline::OsrArgument> arguments;
    std::shared_ptr<void> owner;  // the tables the code reads
};

// The OSR'd frame is the native code's while it runs: the interpreter's
// record of it leaves the thread's frame chain, so a stack walk sees the
// function once, as the native frame.
class HiddenFrame {
public:
    explicit HiddenFrame(FastFrame& frame) noexcept : top_(FastInterpreter::thread_frame_top()), saved_(top_) {
        top_ = frame.thread_prev;
    }
    ~HiddenFrame() { top_ = saved_; }
    HiddenFrame(const HiddenFrame&) = delete;
    HiddenFrame& operator=(const HiddenFrame&) = delete;

private:
    FastFrame*& top_;
    FastFrame* saved_;
};

} // namespace brass::runtime
