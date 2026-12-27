#pragma once

#include <brass/mir/function.hpp>
#include <brass/mir/block.hpp>
#include <brass/interpreter/value.hpp>
#include <brass/runtime/tiering.hpp>
#include <memory>
#include <unordered_map>
#include <functional>
#include <mutex>
#include <atomic>
#include <vector>

namespace brass {
class FastInterpreter;
struct FastFrame;
class Module;
}

namespace brass::runtime {

// On-stack replacement for one program: its enablement and threshold, and
// the OSR entries of its hot loops.
//
// OSR happens in a program whose MultiTierPipeline runs it, on the
// FastInterpreter the pipeline runs it with. A backedge past the threshold
// to a loop header asks for the header's OSR entry function
// (mir/osr_entry.hpp): planned and copied, with the bodies of what it calls,
// on the interpreter's thread, then optimized with the program's tier-2
// passes and compiled on the shared CompilePool while the interpreter keeps
// running the loop. A later backedge to the header, once the code is ready,
// hands it the frame's live values; the code runs the loop and returns what
// the frame returns, or leaves by one of the loop's exits, and the frame
// takes the exit block's values back and goes on there, interpreted. The code
// links to the program as its tier-2 code does: calls go through the
// program's stubs, a failed guard finishes the call in Tier 0, and the
// program's host is told of it under the function's own name, so a stack
// trace shows the loop's frame as the function's. A loop the plan refuses (in
// a function with resume points, or live across it a gcref or a vector)
// stays interpreted. A front end that rebuilds its functions for tier 2 may
// build the loop's code too (MultiTierPipeline::Tier2ModuleProvider): that
// code finishes the frame's whole call, or leaves it at a block the front end
// chose (OsrExit). An interpreter running
// outside such a program (the reference Interpreter, or a FastInterpreter
// whose program's pipeline is not initialized) only counts its backedges.
//
// instance() is the default program's (counting into
// TieringRegistry::instance()); an owned FunctionDispatchTable owns its own
// (FunctionDispatchTable::osr()), and interpreters use their table's.
class OsrCoordinator {
public:
    static OsrCoordinator& instance();
    // The coordinator of an owned program; `registry` (not the default
    // program's) must outlive it.
    explicit OsrCoordinator(TieringRegistry& registry);
    ~OsrCoordinator();

    OsrCoordinator(const OsrCoordinator&) = delete;
    OsrCoordinator& operator=(const OsrCoordinator&) = delete;

    TieringRegistry& registry() const noexcept;

    // Configuration
    bool is_enabled() const noexcept { return enabled_; }
    void set_enabled(bool enabled) noexcept { enabled_ = enabled; }

    uint64_t threshold() const noexcept { return threshold_; }
    // Also the program's default backedge OSR threshold.
    void set_threshold(uint64_t threshold) noexcept;

    // Whether this program's loops can OSR: its MultiTierPipeline runs it.
    bool runs_program() const noexcept;
    // Whether `fn_name` already has a Compiling or Ready OSR entry.
    bool has_active_entry(std::string_view fn_name) const;
    // Whether `fn_name` stays in Tier 0 for its OSR entry's sake: baseline
    // code has no OSR, so a long loop entered in it would run there to its
    // end. A Ready entry holds Tier 1 back, and one that will be ready soon;
    // not that of a very large function (TieringConfig::
    // slow_compile_instructions), which would be interpreted for seconds.
    // Such a function is offered to Tier 1 at its next call: one called
    // again leaves its loop.
    bool holds_tier1(std::string_view fn_name) const;

    // A backedge of `frame` (running `fn`) to `loop_header`, past the
    // threshold. Asks for the header's OSR entry the first time; once the
    // entry is compiled, runs the rest of the frame's activation in it and
    // returns true with the activation's result in `out_result`. False: the
    // interpreter carries on with the loop.
    // Keeps what a frame at a loop's header holds, for the code to be asked for
    // there later; the first few frames only.
    void watch(const Function& fn, const BasicBlock& header, const FastFrame& frame);

    bool try_osr_migration(FastInterpreter& interp, const Function& fn, BasicBlock* loop_header, FastFrame& frame,
                           RuntimeValue& out_result);

    // Stops OSR for a program being destroyed (FunctionDispatchTable, before
    // its handles retire): drops its queued OSR compiles and waits out the
    // running ones, and later backedges migrate nowhere.
    void release_program();
    // Drops this program's queued OSR compiles and waits out the running
    // ones; a loop whose compile was dropped asks again on a later backedge.
    // `cancel_others`, if given, runs once the compiles here know that they
    // are being stopped: a front end cancels its own builds in it, and an
    // entry whose build that ends is dropped, not compiled from the
    // interpreter's MIR instead. One thread at a time calls this.
    void stop_compiles(const std::function<void()>& cancel_others = {});

    // Statistics
    uint64_t total_osr_migrations() const noexcept { return total_osr_migrations_.load(std::memory_order_relaxed); }
    // Frames that left invalidated OSR code at a backedge and went on in
    // the interpreter.
    uint64_t total_osr_leaves() const noexcept { return total_osr_leaves_.load(std::memory_order_relaxed); }
    // Frames that left OSR code by one of its loop's exits and went on at
    // the exit's block in the interpreter.
    uint64_t total_osr_exits() const noexcept { return total_osr_exits_.load(std::memory_order_relaxed); }
    // Frames that ran a loop in its bridge; the three above count none of it.
    uint64_t total_osr_bridges() const noexcept { return total_osr_bridges_.load(std::memory_order_relaxed); }
    void reset_stats() noexcept {
        total_osr_migrations_.store(0, std::memory_order_relaxed);
        total_osr_leaves_.store(0, std::memory_order_relaxed);
        total_osr_exits_.store(0, std::memory_order_relaxed);
        total_osr_bridges_.store(0, std::memory_order_relaxed);
    }

private:
    OsrCoordinator();

    struct Entry;
    void request_entry(const Function& fn, const BasicBlock& header, const FastFrame& frame,
                       const std::shared_ptr<Entry>& e);
    // The front end's own code for the loop (MultiTierPipeline::
    // Tier2ModuleProvider::build_osr_on_worker, osr_provided.cpp): what the
    // interpreter's thread hands the worker, null when there is no provider;
    // the build, false when the front end has none and the loop's MIR is
    // compiled as it is; and the way in, which asks for another when the
    // frame's values are not what the code was built to take.
    struct ProvidedRequest;
    std::shared_ptr<ProvidedRequest> request_provided(const Function& fn, const BasicBlock& header,
                                                      const FastFrame& frame, Entry& entry);
    void keep_values(const Function& fn, const BasicBlock& header, const FastFrame& frame);  // watch, mutex_ held
    bool has_unseen_loops(const Function& fn, const BasicBlock& header, const ProvidedRequest& request) const;
    bool compile_provided(const Function& fn, const BasicBlock& header, ProvidedRequest& request,
                          const std::shared_ptr<Entry>& e);
    bool enter_provided(const Function& fn, FastFrame& frame, const std::shared_ptr<Entry>& e,
                        RuntimeValue& out_result);
    // On the compiling worker: plans `e` and copies its entry function with
    // the bodies it calls (and `targets`, the call targets the interpreter's
    // feedback speculates on) into a module of its own; null when the loop
    // has no entry.
    std::unique_ptr<Module> copy_entry(const Function& fn, const BasicBlock& header, const std::shared_ptr<Entry>& e,
                                       const std::vector<std::string>& targets);
    // False when it could not be made, or was stopped.
    bool compile_entry(const Function& fn, Module& copy, const std::shared_ptr<Entry>& e);
    // A guard of `e`'s code failed: past the deopt threshold the entry is
    // never entered again (osr_coordinator.cpp). `resume_id` is the failing
    // guard's.
    void note_deopt(const std::shared_ptr<Entry>& e, uint32_t resume_id);
    bool enter(const Function& fn, FastFrame& frame, const Entry& e, RuntimeValue& out_result);

    // Bridges (osr_bridge.cpp). Optimizing a large loop takes up to a second,
    // and a frame in it was interpreted for all of it. The same entry function
    // baseline-compiled takes milliseconds: a frame runs that while an entry
    // of its function is being optimized, and leaves it at the loop's header
    // (Entry::leave) when that is done, to ask again in the interpreter.
    // Where the loop's own optimized code cannot be made, the bridge stays.
    bool try_bridge(const Function& fn, const BasicBlock& header, FastFrame& frame, RuntimeValue& out_result);
    void compile_bridge(const Function& fn, const BasicBlock& header, const std::shared_ptr<Entry>& bridge);
    // Has the frames in `fn`'s bridges leave them. Under mutex_.
    void leave_bridges(const Function* fn);
    // A module for an OSR entry of a function of `src`, which it declares.
    static std::unique_ptr<Module> entry_module(const Module& src);

    mutable std::mutex mutex_;
    bool released_ = false;
    std::unordered_map<const BasicBlock*, std::shared_ptr<Entry>> entries_;
    // Invalidated entries whose code frames may still be running, and how
    // many times each loop header's entry was replaced.
    std::vector<std::shared_ptr<Entry>> retired_;
    std::unordered_map<const BasicBlock*, std::shared_ptr<Entry>> bridges_;  // by loop header
    std::unordered_map<const BasicBlock*, uint32_t> reoptimizations_;
    // The frames' values seen at a loop header when its provided code was
    // asked for, by value id: the first request's, and of each frame it was
    // then wrong for.
    std::unordered_map<const BasicBlock*, std::vector<std::vector<uint64_t>>> seen_;
    // The frames looked at before a loop is asked for: one alone may hold a
    // whole number where the next holds a fraction, and code made for it would
    // not take that one.
    static constexpr size_t kWatchedFrames = 8;
    std::unordered_map<const BasicBlock*, std::vector<std::vector<uint64_t>>> watched_;

    // The times a frame came to ask (one backedge in 64) at a loop header after
    // the function's first loop that asked, up to the ones before it asks too
    // (try_osr_migration).
    static constexpr uint64_t kSeenFirst = 4;
    std::unordered_map<const BasicBlock*, uint64_t> backedges_;

    TieringRegistry* const registry_ = nullptr; // null: the default program
    bool enabled_ = false;
    uint64_t threshold_ = BACKEDGE_OSR_THRESHOLD;
    // Forgets an entry whose compile was given up for a stop, and what its
    // request recorded: the loop asks again at a later backedge. Under mutex_.
    void drop(const std::shared_ptr<Entry>& e);

    // Set while stop_compiles waits: a compile that is running looks at it
    // between its stages and gives up. `stops_` counts the times it was set,
    // after it is: a compile that fails with the flag down again tells by it
    // whether it was stopped or cannot be made.
    std::atomic<bool> stopping_{false};
    std::atomic<uint64_t> stops_{0};
    std::atomic<uint64_t> total_osr_migrations_{0};
    std::atomic<uint64_t> total_osr_leaves_{0};
    std::atomic<uint64_t> total_osr_exits_{0};
    std::atomic<uint64_t> total_osr_bridges_{0};
};

} // namespace brass::runtime
