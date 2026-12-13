#pragma once

#include <brass/target/target.hpp>
#include <brass/mir/module.hpp>
#include <brass/runtime/tiering.hpp>
#include <brass/runtime/code_installer.hpp>
#include <brass/runtime/compile_pool.hpp>
#include <memory>
#include <any>
#include <string>
#include <string_view>
#include <vector>
#include <queue>
#include <unordered_set>
#include <unordered_map>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <chrono>
#include <iosfwd>
#include <cstdint>

namespace brass::runtime {

enum class CompilePriority : uint8_t {
    Normal = 0, // Invocation tier-ups
    High = 1    // Hot loops / OSR
};

enum class CompileStatus : uint8_t {
    Pending = 0,
    Compiling = 1,
    Completed = 2,
    Failed = 3
};

std::string_view to_string(CompilePriority priority) noexcept;
std::string_view to_string(CompileStatus status) noexcept;
std::ostream& operator<<(std::ostream& os, CompilePriority priority);
std::ostream& operator<<(std::ostream& os, CompileStatus status);

struct CompileTask {
    uint64_t id = 0;
    std::string function_name;
    std::unique_ptr<Module> module_copy;
    TierLevel target_tier = TierLevel::Tier2_Optimized;
    CompilePriority priority = CompilePriority::Normal;
    CompileStatus status = CompileStatus::Pending;
    FunctionHandle* handle = nullptr;
    // What the handles were bound to when module_copy was taken: the code
    // is published only to handles still bound to these.
    Tier2Bindings bindings;
    // Set when the worker takes the copy (BackgroundCompiler::enqueue in a
    // running program): the Module it copies `function_name` from, and the
    // call targets the function's type feedback named at enqueue. Only
    // `bindings.target` is filled until then.
    const Module* copy_source = nullptr;
    std::vector<std::string> copy_targets;
    std::any provider_snapshot;
    std::string error_message;
    std::chrono::high_resolution_clock::time_point enqueue_time;
    std::chrono::high_resolution_clock::time_point finish_time;

    // Strict priority ordering: High priority first, then FIFO by ID
    bool operator<(const CompileTask& other) const noexcept {
        if (priority != other.priority) {
            return static_cast<uint8_t>(priority) < static_cast<uint8_t>(other.priority);
        }
        return id > other.id;
    }
};

struct BackgroundCompilerConfig {
    // Threads of its own: a private CompilePool of this many workers.
    // Ignored with `pool`.
    size_t num_threads = 2;
    Target target = Target::host();
    // The program whose handles compiled code is installed into; null is
    // the default program. Must outlive the compiler.
    FunctionDispatchTable* table = nullptr;
    // Runs its tasks on this pool (a program's pipeline passes
    // CompilePool::shared()) instead of threads of its own. Must outlive
    // the compiler.
    CompilePool* pool = nullptr;
};

struct BackgroundCompilerStats {
    uint64_t tasks_enqueued = 0;
    uint64_t tasks_completed = 0;
    uint64_t tasks_failed = 0;
    uint64_t tasks_deduplicated = 0;
    uint64_t total_compile_time_us = 0;
};

class BackgroundCompiler {
public:
    explicit BackgroundCompiler(size_t num_threads = 2);
    explicit BackgroundCompiler(const BackgroundCompilerConfig& config);
    ~BackgroundCompiler();

    BackgroundCompiler(const BackgroundCompiler&) = delete;
    BackgroundCompiler& operator=(const BackgroundCompiler&) = delete;

    // The default program's, on CompilePool::shared().
    static BackgroundCompiler& instance();

    // Lifecycle. On a private pool, start() starts its workers (none
    // running) and stop() drops the queued tasks, waits out the running
    // ones and joins the workers; the next enqueue starts them again. On a
    // shared pool the workers are the pool's: stop() drops this compiler's
    // queued tasks and waits out its running ones, and start() does nothing.
    void start(size_t num_threads);
    void stop();
    // Drops every queued (not yet started) task; returns how many.
    size_t cancel_pending();
    bool is_running() const noexcept;
    // Until none of this compiler's tasks is queued or running.
    void wait_idle();
    bool wait_for_function(std::string_view fn_name, std::chrono::milliseconds timeout = std::chrono::milliseconds(5000));

    // Enqueue compilation task
    bool enqueue(
        std::string_view fn_name,
        const Module& module,
        FunctionHandle* handle = nullptr,
        CompilePriority priority = CompilePriority::Normal,
        TierLevel target_tier = TierLevel::Tier2_Optimized
    );

    bool enqueue(
        std::string_view fn_name,
        std::unique_ptr<Module> module_copy,
        FunctionHandle* handle = nullptr,
        CompilePriority priority = CompilePriority::Normal,
        TierLevel target_tier = TierLevel::Tier2_Optimized
    );

    // Queries
    bool is_queued_or_compiling(std::string_view fn_name) const;
    CompileStatus get_task_status(std::string_view fn_name) const;
    size_t queue_size() const;
    size_t active_workers() const;
    // The pool's worker count (a lazily started shared pool: 0 until its
    // first task).
    size_t thread_count() const noexcept { return pool_->thread_count(); }
    CompilePool& pool() const noexcept { return *pool_; }

    // Statistics
    BackgroundCompilerStats stats() const;
    void reset_stats();
    void dump_stats(std::ostream& os) const;

    CodeInstaller& installer() noexcept { return installer_; }
    const CodeInstaller& installer() const noexcept { return installer_; }

    // Whether `handle` may be compiled to tier 2: it runs in Tier 0 without
    // native code or in Tier 1, and tier 2 has not rejected its Function.
    static bool tier2_candidate(const FunctionHandle& handle);

private:
    // Runs one task on a pool worker.
    void run_task(CompileTask& task);
    // `bindings` null: captured from the handles now (module_copy has no
    // source to check the siblings against).
    bool enqueue_copy(std::string_view fn_name, std::unique_ptr<Module> module_copy, FunctionHandle* handle,
                      CompilePriority priority, TierLevel target_tier, const Tier2Bindings* bindings);
    // Queues `task` (its function_name, handle, tiers and bindings set) on
    // the pool, unless its function is already queued or compiling.
    bool submit_task(std::shared_ptr<CompileTask> task);
    // A task queued without its copy takes it here, on the worker.
    bool take_deferred_copy(CompileTask& task);

    BackgroundCompilerConfig config_;
    CodeInstaller installer_;
    std::unique_ptr<CompilePool> own_pool_;  // a standalone compiler's
    CompilePool* pool_;

    mutable std::mutex mutex_;
    std::condition_variable cv_fn_done_;
    std::atomic<bool> stopping_{false};

    std::unordered_set<std::string> active_names_;
    // Queued and not yet started: cancel_pending forgets these, and a task
    // whose name it forgot does not compile when a worker reaches it.
    std::unordered_set<std::string> queued_names_;
    std::unordered_map<std::string, CompileStatus> statuses_;
    uint64_t next_task_id_ = 1;

    BackgroundCompilerStats stats_;
};

} // namespace brass::runtime
