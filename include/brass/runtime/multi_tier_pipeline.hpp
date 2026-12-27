#pragma once

#include <brass/runtime/tiering.hpp>
#include <brass/runtime/background_compiler.hpp>
#include <brass/runtime/bytecode_warmer.hpp>
#include <brass/runtime/code_installer.hpp>
#include <brass/codegen/baseline_jit.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/function.hpp>
#include <brass/mir/pass_pipeline.hpp>
#include <brass/interpreter/value.hpp>
#include <brass/gc/stack_map.hpp>
#include <brass/vm/fast_interpreter.hpp>
#include <brass/runtime/deopt.hpp>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <mutex>
#include <unordered_set>
#include <atomic>
#include <any>
#include <iosfwd>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <vector>

namespace brass::runtime {

namespace detail {
enum class Tier1Link;
struct Tier1Node;
} // namespace detail

struct MultiTierStats {
    std::atomic<uint64_t> tier0_invocations{0};
    std::atomic<uint64_t> tier1_compilations{0};
    std::atomic<uint64_t> tier1_invocations{0};
    std::atomic<uint64_t> tier2_compilations{0};
    std::atomic<uint64_t> tier2_invocations{0};
    std::atomic<uint64_t> total_tier1_compile_time_us{0};
    // Functions the baseline tier rejected, and tier-2 compiles requested
    // for such a function straight from Tier 0 (MultiTierPipeline::
    // promote_tier0; also counted in tier2_compilations).
    std::atomic<uint64_t> tier1_rejections{0};
    std::atomic<uint64_t> tier0_promotions{0};

    MultiTierStats() = default;

    MultiTierStats(const MultiTierStats& other) noexcept { *this = other; }

    MultiTierStats& operator=(const MultiTierStats& other) noexcept {
        if (this != &other) {
            auto copy = [](std::atomic<uint64_t>& to, const std::atomic<uint64_t>& from) {
                to.store(from.load(std::memory_order_relaxed), std::memory_order_relaxed);
            };
            copy(tier0_invocations, other.tier0_invocations);
            copy(tier1_compilations, other.tier1_compilations);
            copy(tier1_invocations, other.tier1_invocations);
            copy(tier2_compilations, other.tier2_compilations);
            copy(tier2_invocations, other.tier2_invocations);
            copy(total_tier1_compile_time_us, other.total_tier1_compile_time_us);
            copy(tier1_rejections, other.tier1_rejections);
            copy(tier0_promotions, other.tier0_promotions);
        }
        return *this;
    }
};

// A function the baseline tier rejected, and why: the construct it does not
// compile ("x64 baseline: unsupported operation '...'"), or the function
// whose rejection it inherits (a callee or address it needs, a call cycle).
struct BaselineRejection {
    std::string name;
    std::string reason;
};

// Native code the pipeline installed for one program function, as its
// CodeInstallObserver sees it.
struct InstalledCode {
    std::string_view name;
    TierLevel tier = TierLevel::Tier1_Baseline;
    const void* code = nullptr;
    size_t size = 0;
    // Where each source position begins, as ascending offsets from `code`.
    const std::vector<DebugLineEntry>* lines = nullptr;
    // The context whose inlined scopes the lines' `inlined_at_id`s index:
    // the module the code was compiled from (the program's for tier 1, the
    // tier-2 or OSR copy's, which begins as the program's, for tier 2). A
    // host that reports inline frames reads it during the observer's call
    // only; the copy is gone after.
    const DebugContext* debug_context = nullptr;
};
// Called as code is installed, before any call can reach it, on whichever
// thread installs it (the mutator, or a background compiler's worker).
using CodeInstallObserver = std::function<void(const InstalledCode&)>;

// The tiering driver of one program. instance() is the default program's;
// an owned FunctionDispatchTable owns its own (FunctionDispatchTable::
// pipeline()), which counts into that table's TieringRegistry, compiles
// into its handles (with its own background compiler), and keeps its own
// baseline code, tier-2 stack maps and Tier-0 interpreter.
class MultiTierPipeline {
public:
    static MultiTierPipeline& instance();
    // The pipeline of an owned program; `table` owns it.
    explicit MultiTierPipeline(FunctionDispatchTable& table);
    ~MultiTierPipeline();

    bool is_default() const noexcept { return is_default_; }
    FunctionDispatchTable& dispatch_table() const noexcept { return *table_; }
    TieringRegistry& tiering() const noexcept;

    void initialize(const TieringConfig& config = TieringConfig{});
    void shutdown();
    bool is_initialized() const noexcept { return initialized_; }

    const TieringConfig& config() const noexcept { return config_; }
    TieringConfig& config() noexcept { return config_; }
    void set_config(const TieringConfig& config) noexcept;

    Tier0Interpreter tier0_interpreter() const noexcept { return config_.tier0_interpreter; }
    void set_tier0_interpreter(Tier0Interpreter kind) noexcept;
    bool use_fast_interpreter() const noexcept { return config_.use_fast_interpreter(); }
    void set_use_fast_interpreter(bool enable) noexcept;

    codegen::BaselineJitCompiler& baseline_compiler() noexcept { return baseline_compiler_; }
    const codegen::BaselineJitCompiler& baseline_compiler() const noexcept { return baseline_compiler_; }

    // The default program's is BackgroundCompiler::instance(); an owned
    // program's is its own, created on first use and stopped with it.
    BackgroundCompiler& background_compiler();

    // Tier-0 bytecode built ahead of first calls, and the first-use order
    // that tells a later run what to build (bytecode_warmer.hpp). Stopped
    // with the program, or with the module it was warming.
    BytecodeWarmer& bytecode_warmer() noexcept { return warmer_; }
    // Drops the queued background compiles and joins the workers, once the
    // one in flight has installed its code; the next tier-up starts them
    // again. Nothing when no background compile was ever queued. For a host
    // about to exit, whose program may still be tiering up.
    void stop_background_compiles();

    // This program's code stack maps (baseline and tier-2). While the
    // pipeline is initialized they are the GC's active maps; destroying the
    // program drops them (and the GC's pointer to them).
    ModuleStackMap& active_stack_maps() noexcept { return active_stack_maps_; }
    const ModuleStackMap& active_stack_maps() const noexcept { return active_stack_maps_; }
    void add_stack_maps(const ModuleStackMap& maps);

    // Called by an owned table's destructor before it retires its handles:
    // stops and drains this program's background compiler, and drops its
    // baseline code, stack maps and Tier-0 interpreter.
    void release_program();

    // `heap` is about to be destroyed, by the thread it is bound to, which
    // runs nothing more of this program: the Tier-0 interpreter kept on it
    // goes, and the next execute builds one on its own heap. A host that runs
    // one program on several threads, each with a heap, calls this as each
    // ends.
    void leave_heap(const gc::Heap& heap);

    // Synchronous Tier 1 compilation (< 5 microseconds on mutator thread).
    // Returns false, leaving the function in the interpreter, when the
    // baseline compiler rejects it (codegen::UnsupportedOperation); a rejected
    // function is not retried until clear_baseline_cache(). The module
    // functions it calls that have no native entry yet are compiled first:
    // when one of them is rejected, so is this function, since its code
    // could not call it.
    //
    // A call cycle among such callees is installed as a whole, once every
    // function of it compiles: when one of them is rejected, none is.
    // Returns false too while a function it needs is being compiled on
    // another thread; tiering then asks again later.
    bool compile_and_install_tier1(std::string_view fn_name, const Function* fn = nullptr);
    // compile_and_install_tier1 of `fn_name` as a CompilePool::shared() job,
    // at most one queued or running per function. True if it was queued.
    // Declined while the function's tier-2 code is queued or compiling: a
    // function asks for Tier 2 before Tier 1 only when a loop of it went
    // to OSR (or tier 1 rejected it), and its next calls are better off in
    // Tier 0, which enters the loop's OSR entry, than in baseline code,
    // which has none and would run the rest of a long loop there. Tiering
    // asks again later, and finds tier 2 installed or given up. A very large
    // function whose OSR entry still compiles is not declined
    // (OsrCoordinator::holds_tier1).
    bool request_tier1(std::string_view fn_name);
    // Whether a request_tier1 job of `fn_name` is queued or running.
    bool is_tier1_requested(std::string_view fn_name) const;
    bool is_baseline_rejected(std::string_view fn_name) const;
    // Why the baseline tier rejected `fn_name` ("" if it did not), and every
    // rejection so far, by name.
    std::string baseline_rejection(std::string_view fn_name) const;
    std::vector<BaselineRejection> baseline_rejections() const;

    // A function the baseline tier rejected has no tier-1 code to tier up
    // from, so it goes to Tier 2 from Tier 0 once it is as hot as tier-1
    // code is when it tiers up (TieringFeedback::record_invocation counts
    // it). Its tier-2 code is compiled from the feedback Tier 0 collected
    // (sites with none speculate or not as the front pass decides), and a
    // failed guard finishes the call in Tier 0, where it may tier up again
    // after an invalidation. Returns true when there is nothing more to
    // check (the compile was queued or done, or the function cannot go to
    // Tier 2), false to be asked again later.
    bool promote_tier0(TieringFeedback& fb);

    // The program's one function-pointer representation: the address every
    // tier's func_addr of program function `name` (MIR `fn`) yields, and
    // what type feedback keys call targets on. It is the function's lazy
    // stub, callable from native code in any tier: the first call through
    // it compiles the function to Tier 1, or, when the baseline tier
    // rejects it, binds a native-to-Tier-0 bridge (tier0_bridge.cpp).
    // Registered in the dispatch table, so Tier 0 maps it back.
    void* function_address(std::string_view name, const Function* fn);
    // Whether a native-to-Tier-0 bridge can call `fn`: at most
    // kTier0BridgeMaxParams parameters, each and the result an integer,
    // pointer or f64 (or a void result). `why` says why not.
    static constexpr size_t kTier0BridgeMaxParams = 8;
    static bool tier0_bridge_supported(const Function& fn, std::string* why = nullptr);
    // Called by a bridge: runs `name` in Tier 0 with the raw argument bits,
    // returning the result's bits. It re-enters the interpreter active on
    // this thread when that one runs this program (a fresh one otherwise),
    // and an exception it throws unwinds through the native callers.
    uint64_t call_tier0_from_native(std::string_view name, const uint64_t* bits, size_t count);
    // Runs lowered coroutine body `body` of program `table` on `frame` in a
    // fresh Tier-0 interpreter of this pipeline's kind: a host resumed one of
    // the program's frames with no interpreter running on the thread
    // (coroutine_mir.cpp). The body then runs in the same Tier 0 as every
    // other function of the program, with that interpreter's state and its
    // host symbols.
    RuntimeValue run_coro_body_fresh(FunctionDispatchTable& table, const Function& body, uintptr_t frame);

    // The optimization passes tier 2 runs over the module of a hot
    // function's closure (the function, the bodies it may inline, its exit
    // stubs): speculative devirtualization from this program's type
    // feedback, then pass_pipeline(passes). Unset, brass's own tier-2
    // sequence. A front end whose program runs unoptimized in the lower
    // tiers sets the pipeline it would otherwise run over the whole program
    // ahead of time, so each function is optimized when, and only if, it
    // gets hot. Set before the program runs.
    void set_tier2_passes(std::optional<PassPipelineOptions> passes);
    std::optional<PassPipelineOptions> tier2_passes() const;

    // The front end's speculation pass: run first over every tier-2 copy
    // (tier-up and OSR alike), on the compiling thread, before any brass
    // pass. It decides from the front end's own feedback which of its
    // guards the copy keeps. A front end whose Tier-0 functions carry
    // guards that only exist to give tier 2 somewhere to deoptimize to
    // arms them here, and drops the rest. It may rewrite only guard
    // conditions, branch conditions and the copy's resume table: every
    // guard it keeps must still match its Tier-0 guard (deopt_targets_valid).
    using Tier2FrontPass = std::function<void(Module&)>;
    void set_tier2_front_pass(Tier2FrontPass pass);
    Tier2FrontPass tier2_front_pass() const;

    // Optional front-end Tier-2 module provider: snapshots live front-end type
    // feedback synchronously on the mutator thread at enqueue, then builds a
    // specialized MIR module (plus optional private data symbols + lifetime
    // owner) off-thread on a CompilePool worker. Returning an empty snapshot or
    // null module falls back to brass's default clone_function_module.
    struct Tier2BuiltModule {
        std::unique_ptr<Module> module;
        std::vector<std::pair<std::string, void*>> extra_symbols;
        std::shared_ptr<void> resource_owner;
        // True when the module carries its own resume twins (e.g. Bronze
        // `$generic_t2__twin` targets) rather than deoptimizing into Brass's
        // Tier-0 interpreter.
        bool self_contained_resumes = false;
        // With no module: the build was given up because the program is being
        // stopped, not because it cannot be made. The function or the loop is
        // as it was before it asked, and asks again.
        bool cancelled = false;
    };
    struct OsrArgument {
        const Value* value = nullptr;  // of the frame's function, live into the header
        uint8_t held = 0;              // the front end's: how the value is passed
    };
    // A block at which the function made leaves the call unfinished, for the
    // frame to go on there: each value the frame needs, and which of those
    // the function gives back it is. The rest are in the frame as they were.
    struct OsrExit {
        const BasicBlock* block = nullptr;
        std::vector<std::pair<const Value*, uint32_t>> values;
    };
    struct OsrBuiltModule {
        Tier2BuiltModule built;
        std::vector<OsrArgument> arguments;  // the parameters of the function `entry_name`
        std::vector<OsrExit> exits;          // by the number osr_left tells
    };
    struct OsrRequest {
        const Function* fn = nullptr;
        const BasicBlock* header = nullptr;
        std::string entry_name;  // what the function made is to be called
        // The value of the function that holds value `id` at the header, null
        // when the frame does not have it there.
        std::function<const Value*(uint32_t id)> live;
        // The bits a value held in each frame seen at the header.
        std::function<std::vector<uint64_t>(const Value& value)> seen;
        // The way out at `block` when the values `ids` are given back there,
        // each as 64 bits; nothing when the frame could not go on with those.
        std::function<std::optional<OsrExit>(const BasicBlock& block, const std::vector<uint32_t>& ids)> exit;
    };
    struct Tier2ModuleProvider {
        std::function<std::any(std::string_view fn_name)> snapshot_on_mutator;
        std::function<Tier2BuiltModule(std::string_view fn_name, std::any snapshot)> build_on_worker;
        // The same for a frame of the function halfway through a loop
        // (osr_coordinator.hpp): a function that takes the loop's live values
        // and finishes the frame's call. No module: the loop's MIR is
        // compiled as it is.
        std::function<std::any(std::string_view fn_name)> snapshot_osr_on_mutator;
        std::function<OsrBuiltModule(const OsrRequest& request, std::any snapshot)> build_osr_on_worker;
        // Whether the function has loops after `header`'s that have not run
        // yet, by what snapshot_osr_on_mutator just took: built whole now, it
        // would run them ever after in code that knows nothing of them.
        std::function<bool(const Function& fn, const BasicBlock& header, const std::any& snapshot)> unseen_after;
        // The bits `held` (OsrArgument) carries of a value of the frame;
        // false when the value is not one it can carry.
        bool (*osr_argument)(uint8_t held, uint64_t bits, uint64_t& out) = nullptr;
        // Whether `result`, of a function with exits, says it left by one:
        // which, and where the values it gave back are (until the heap is
        // next used).
        bool (*osr_left)(uint64_t result, uint32_t& exit, const uint64_t*& values) = nullptr;
    };
    void set_tier2_module_provider(Tier2ModuleProvider provider);
    Tier2ModuleProvider tier2_module_provider() const;

    // Tells `observer` of every function's native code this program installs
    // from now on (Tier 1 and Tier 2, not the native-to-Tier-0 bridges): a
    // host that maps code addresses back to its functions, e.g. for stack
    // traces. Set before the program runs.
    void set_code_install_observer(CodeInstallObserver observer) { code_observer_ = std::move(observer); }
    void notify_code_installed(const InstalledCode& code) const {
        if (code_observer_) code_observer_(code);
    }

    // Tells `observer` of each tier-2 invalidation: the function whose code
    // was dropped and the resume id of the guard whose failures dropped it
    // (a guard of an inlined copy carries its own function's id). A front
    // end whose front pass arms guards from its own feedback uses it to
    // stop arming that guard, so a recompile does not repeat the
    // speculation that just failed. Called on the deoptimizing thread,
    // after the code is dropped. Set before the program runs.
    using InvalidationObserver = std::function<void(std::string_view fn_name, uint32_t resume_id)>;
    void set_invalidation_observer(InvalidationObserver observer) { invalidation_observer_ = std::move(observer); }
    // Tells the observer of an invalidation (tier-2 code or an OSR entry).
    void notify_invalidation(std::string_view fn_name, uint32_t resume_id) const {
        if (invalidation_observer_) invalidation_observer_(fn_name, resume_id);
    }

    // Which functions tier 2 and OSR may optimize, asked each time one would
    // be, and when its baseline code is compiled, which counts its calls and
    // backedges only if it may (so the answer for a name never changes, and
    // may be asked for on a compiling thread); the rest stay in the lower
    // tiers. Unset: all. For a host with functions that are not worth
    // optimizing, or one that looks for the function whose optimized code is
    // wrong. Set before the program runs.
    void set_optimize_filter(std::function<bool(std::string_view)> filter) { optimize_filter_ = std::move(filter); }
    bool may_optimize(std::string_view fn_name) const { return !optimize_filter_ || optimize_filter_(fn_name); }
    // The program waits for each tier-2 and OSR compile it asks for, so that
    // it changes tiers at the same call and the same backedge in every run.
    // With background compiling, whose compiles are made from the module
    // provider's code. Set before the program runs.
    void set_wait_for_optimized(bool wait) noexcept { wait_for_optimized_ = wait; }
    bool waits_for_optimized() const noexcept { return wait_for_optimized_; }

    // Testing only: called with each function's name as a Tier 1 compile of
    // it starts (on the compiling thread, while it counts as in progress).
    // Set before compiles start.
    void set_tier1_compile_hook(std::function<void(std::string_view)> hook) {
        tier1_compile_hook_ = std::move(hook);
    }
    // Testing only: called with each function's name before its Tier 1
    // compile; a non-empty result rejects the function with that reason, as
    // the baseline compiler rejects a construct it does not compile (which
    // on some targets no test program can reach). Set before compiles start.
    void set_tier1_reject_hook(std::function<std::string(std::string_view)> hook) {
        tier1_reject_hook_ = std::move(hook);
    }
    // Testing only: called with each function's name as its Tier 1 code is
    // installed, after the code is registered (find_baseline_compiled) and
    // its stubs filled, before its native entry is published. Set before
    // compiles start.
    void set_tier1_install_hook(std::function<void(std::string_view)> hook) {
        tier1_install_hook_ = std::move(hook);
    }

    // Enqueue Tier 2 background optimization. Without `mod`, compiles from
    // tiering().tier2_source_module(handle). False (nothing queued) if the
    // handle is bound to a Function that is not mod's of that name.
    bool enqueue_tier2(
        std::string_view fn_name,
        const Module* mod = nullptr,
        FunctionHandle* handle = nullptr,
        CompilePriority priority = CompilePriority::Normal
    );
    // Tier 2 on the calling thread (tier-up with background compile off):
    // compiles `fn_name` from tiering().tier2_source_module(handle) and
    // installs it over its tier-1 code. False if it is not a tier-2
    // candidate, is being compiled already, is bound to a Function that is
    // not that module's, or tier 2 rejected it (it then stays on its lower tier and
    // is not tried again). Never throws.
    bool compile_tier2_now(std::string_view fn_name, FunctionHandle* handle = nullptr);

    // Mutator notification on function invocation. The feedback overload
    // is the hot path (tier-1 code passes the pointer it was compiled
    // with); the name overload looks the function up first.
    void on_invocation(std::string_view fn_name);
    void on_invocation(TieringFeedback& fb);
    // Tier-1 code spent its backedge budget (TieringFeedback::
    // tier1_backedge_budget): a loop-heavy function is sent to Tier 2 now
    // rather than at the invocation threshold.
    void on_tier1_backedges(TieringFeedback& fb);

    // Called by ~Module: drops the Tier-0 interpreter kept for `mod` (the
    // default program's; forget() is one pipeline's part).
    static void forget_module(const Module* mod) noexcept;
    void forget(const Module* mod) noexcept;

    // Multi-tier execution of an entry function in a module
    RuntimeValue execute(
        Module& mod,
        std::string_view entry_fn,
        const std::vector<RuntimeValue>& args = {}
    );

    // Deopt continuation of tier-2 code (the resumer CodeInstaller
    // registers): rebuilds the failed guard's state as typed values, records
    // the failure, invalidates the optimized code once the guard site is
    // judged mis-speculated (bailing out of tier 2 for good), and finishes
    // the call in a fresh Tier-0 interpreter exactly as the interpreter's own
    // guard would. Returns the call's result bits. Inconsistent deopt state
    // is a fatal error: there is no correct value to return.
    // The Tier-0 interpreter routes its calls through `table`, the program
    // the handle belongs to.
    uint64_t resume_after_deopt(FunctionHandle& handle, const DeoptFrame& frame);
    uint64_t resume_after_deopt(FunctionHandle& handle, const DeoptFrame& frame, FunctionDispatchTable& table);
    // As above, for code compiled from `compiled_from`, which the handle
    // may since have been rebound away from (FunctionHandle::
    // rebind_mir_function): the call finishes in `compiled_from`.
    uint64_t resume_after_deopt(FunctionHandle& handle, const DeoptFrame& frame, FunctionDispatchTable& table,
                                const Function& compiled_from);
    // A guard failed in the body of a callee that `owner`'s tier-2 code at
    // `owner_entry` (compiled from `compiled_from`) carries and calls
    // directly. The owner's code keeps calling that copy, so the failure
    // counts against the owner too, which invalidates it as its own guard
    // failing would; else every later call through it deoptimizes.
    void note_carried_deopt(FunctionHandle& owner, const Function* compiled_from, void* owner_entry,
                            uint32_t resume_id);
    // For code that finishes its failed guards itself
    // (Tier2BuiltModule::self_contained_resumes), which this pipeline sees
    // nothing of: `fn_name`'s tier-2 code keeps being left. Drops it, so the
    // function may tier up again on feedback that has seen why, a bounded
    // number of times (kMaxReoptimizations); after that the code stays, as
    // leaving it is no worse than what else there is. Answers whether it was
    // dropped. On the thread that left.
    bool drop_left_code(std::string_view fn_name, uint32_t resume_id);
    uint64_t tier2_deopts() const noexcept { return tier2_deopts_.load(std::memory_order_relaxed); }
    uint64_t tier2_invalidations() const noexcept { return tier2_invalidations_.load(std::memory_order_relaxed); }

    MultiTierStats stats() const;
    void reset_stats();
    void dump_stats(std::ostream& os) const;

    void register_external_symbol(std::string_view name, void* addr);
    void register_external_symbols(const std::vector<std::pair<std::string_view, void*>>& symbols);
    void register_external_function(std::string_view name, FastHostFn fn);
    // The symbols registered with this pipeline, into a Tier-2 engine
    // compiling one of its program's functions (CodeInstaller::install_tier2),
    // as every lower tier of the program gets them: a program's own data
    // symbols (its module tables) resolve nowhere else.
    void install_external_symbols(codegen::JitExecutionEngine& jit) const;

    void register_baseline_compiled(std::shared_ptr<codegen::BaselineCompiledFunction> fn);
    std::shared_ptr<codegen::BaselineCompiledFunction> find_baseline_compiled(std::string_view name) const;
    void clear_baseline_cache();

    MultiTierPipeline(const MultiTierPipeline&) = delete;
    MultiTierPipeline& operator=(const MultiTierPipeline&) = delete;

private:
    struct DefaultTag {};
    explicit MultiTierPipeline(DefaultTag);

    void tier_invocation(TieringFeedback& fb, std::string_view fn_name, FunctionHandle* handle);
    void promote_tier1(TieringFeedback& fb, std::string_view fn_name, FunctionHandle* handle);
    // Records a failure of guard `resume_id` in `handle`'s tier-2 code and
    // invalidates that code once the guard is judged mis-speculated.
    void charge_deopt(FunctionHandle& handle, FunctionDispatchTable& table, uint32_t resume_id);
    // Calls of `handle` reach its lower tier's code from here on.
    void drop_optimized(FunctionHandle& handle, TieringFeedback& fb, uint32_t resume_id);
    // Tier-1 code reaches a module function with no native entry through a
    // lazy stub that resolves to the callee's native entry. Claims `name`
    // (in progress) and compiles it into a node appended to `nodes`, whose
    // callees are those functions (std::nullopt); or returns why it has
    // nothing to compile: Ready when its native entry is published,
    // Pending or Rejected.
    std::optional<detail::Tier1Link> open_tier1_node(std::string_view name, const Function* fn,
                                                     std::deque<detail::Tier1Node>& nodes);
    // A call cycle's functions are installed together once all of them
    // and everything they reach compile (install), or none is (release).
    // Their claims are released only after every entry is published.
    void install_tier1_group(const std::vector<detail::Tier1Node*>& group);
    void release_tier1_claims(const std::vector<detail::Tier1Node*>& group, bool rejected);
    // Records the baseline tier's rejection of `name` (compiling_mutex_
    // held) and returns whether it is new; note_rejected tells its tiering
    // feedback, with compiling_mutex_ released.
    bool record_rejection_locked(std::string_view name, std::string reason);
    void note_rejected(std::string_view name);
    // A func_addr target's lazy stub, first called with no native entry:
    // compiles and installs it (waiting out another thread's compile of
    // it), returning its entry, or null when the baseline tier rejects it.
    void* compile_tier1_on_demand(std::string_view name);
    // The native entry of `name`'s native-to-Tier-0 bridge, built on first
    // use; null (after reporting why) when its signature has none.
    void* tier0_bridge(std::string_view name);
    // Runs `fn` (or, with `resume_fn`, resumes it at `resume_id`) in a
    // fresh Tier-0 interpreter of this pipeline's kind routing through `table`.
    RuntimeValue run_fresh_tier0(FunctionDispatchTable& table, const Function* fn,
                                 const std::vector<RuntimeValue>& args, const Function* resume_fn = nullptr,
                                 uint32_t resume_id = 0);
    void setup_fast_interpreter(FastInterpreter& interp, Module& mod);
    // The tier timeline's report of this program (BRASS_TIER_LOG,
    // tier_timeline.hpp), once: on release, or when the host stops its
    // compiles on the way out.
    void emit_tier_report();
    std::atomic<bool> tier_report_emitted_{false};
    // The Tier-0 interpreter kept across execute() calls on one module,
    // rebuilt when the module or the registered symbols change. It runs the
    // executes whose current heap is its heap (a private heap of its own:
    // those with none); the rest get an interpreter of their own.
    FastInterpreter* persistent_fast_interpreter(Module& mod);

    FunctionDispatchTable* const table_;
    const bool is_default_;
    std::mutex bg_mutex_;
    std::unique_ptr<BackgroundCompiler> bg_; // owned programs, under bg_mutex_

    std::unique_ptr<FastInterpreter> fast_interp_;
    const Module* fast_interp_module_ = nullptr;
    uint64_t fast_interp_symbols_gen_ = 0;
    const gc::Heap* fast_interp_heap_ = nullptr; // the heap it was built on, under mutex_
    uint64_t symbols_gen_ = 1;
    // The module execute() last prepared (coroutines lowered, every function
    // given a handle) and its function count then: a later execute of the
    // same module skips the two whole-module walks, which on a large program
    // cost as much as a fifth of a second each time the host entered it.
    // Under mutex_.
    const Module* prepared_module_ = nullptr;
    size_t prepared_function_count_ = 0;
    std::atomic<bool> fast_interp_busy_{false};

    // Idle interpreters run_fresh_tier0 set up before, kept (parked off
    // their heap) so the next native-to-Tier-0 call or deopt continuation
    // reuses one, with its compiled bytecode, rather than building a
    // FastInterpreter (every function's pointer, the host's functions) and
    // recompiling each function it runs. Dropped with their module.
    struct FreshInterpreter {
        std::unique_ptr<FastInterpreter> interp;
        const Module* mod = nullptr;
        const FunctionDispatchTable* table = nullptr;
        uint64_t symbols_gen = 0;
    };
    std::mutex fresh_pool_mutex_;
    std::vector<FreshInterpreter> fresh_pool_; // under fresh_pool_mutex_
    std::unique_ptr<FastInterpreter> take_fresh_interpreter(FunctionDispatchTable& table, Module* mod,
                                                            uint64_t& symbols_gen);
    void keep_fresh_interpreter(std::unique_ptr<FastInterpreter> interp, FunctionDispatchTable& table,
                                Module* mod, uint64_t symbols_gen) noexcept;
    void drop_fresh_interpreters(const Module* mod) noexcept;

    bool initialized_ = false;
    TieringConfig config_;
    codegen::BaselineJitCompiler baseline_compiler_;
    ModuleStackMap active_stack_maps_;

    mutable std::mutex mutex_;
    std::unordered_map<std::string, void*> external_symbols_;
    // external_symbols_ as of symbols_gen_ == shared_symbols_gen_, handed to
    // every Tier-2 engine rather than copied into each: an engine lives as
    // long as its code, and a program's retired engines accumulate.
    mutable std::shared_ptr<const std::unordered_map<std::string, void*>> shared_symbols_;
    mutable uint64_t shared_symbols_gen_ = 0;
    // shared_symbols_, rebuilt first if stale; mutex_ held.
    const std::shared_ptr<const std::unordered_map<std::string, void*>>& shared_symbols_locked() const;
    std::unordered_map<std::string, FastHostFn> external_functions_;
    std::unordered_map<std::string, std::shared_ptr<codegen::BaselineCompiledFunction>> baseline_functions_;
    MultiTierStats stats_;
    std::atomic<uint64_t> tier2_deopts_{0};
    std::atomic<uint64_t> tier2_invalidations_{0};

    mutable std::mutex compiling_mutex_;
    std::unordered_set<std::string> in_progress_compilations_;
    // Rejected function -> why (BaselineRejection::reason).
    std::unordered_map<std::string, std::string> baseline_rejected_; // under compiling_mutex_
    std::unordered_set<std::string> tier2_in_progress_; // under compiling_mutex_
    std::unordered_set<std::string> tier1_requested_;   // under compiling_mutex_
    // Drops the queued request_tier1 jobs and waits out the running ones.
    void drain_tier1_requests();
    // Native-to-Tier-0 bridges by function name (tier0_bridge.cpp); kept
    // for the pipeline's lifetime, since lazy stubs point into them.
    std::mutex bridges_mutex_;
    std::unordered_map<std::string, std::shared_ptr<void>> tier0_bridges_;
    CodeInstallObserver code_observer_;
    InvalidationObserver invalidation_observer_;
    std::optional<PassPipelineOptions> tier2_passes_; // under mutex_
    Tier2FrontPass tier2_front_pass_;                  // under mutex_
    Tier2ModuleProvider tier2_module_provider_;        // under mutex_
    std::function<bool(std::string_view)> optimize_filter_;
    bool wait_for_optimized_ = false;
    // Testing only (set_tier1_compile_hook, set_tier1_install_hook).
    std::function<void(std::string_view)> tier1_compile_hook_;
    std::function<void(std::string_view)> tier1_install_hook_;
    std::function<std::string(std::string_view)> tier1_reject_hook_;
    BytecodeWarmer warmer_;
};

} // namespace brass::runtime
