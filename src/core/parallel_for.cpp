#include <brass/core/parallel_for.hpp>
#include <brass/core/env.hpp>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <pthread.h>
#endif
#if defined(__APPLE__)
#include <pthread/qos.h>
#elif defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace brass {

namespace {

thread_local bool t_in_pool_worker = false;
thread_local bool t_background = false;

#if !defined(_WIN32)
// The workers run the same passes the calling thread would, on the module's
// largest functions too, and some walks recurse with the size of a function
// (its dominator tree, its loop nest). A process's main thread typically has
// 8 MB; a std::thread gets what the platform gives secondary threads (512 KB
// on macOS). Reserved, not committed: untouched pages cost nothing.
constexpr size_t kWorkerStackBytes = size_t{64} << 20;

class PersistentWorker {
public:
    explicit PersistentWorker(std::function<void()> fn)
        : fn_(std::make_unique<std::function<void()>>(std::move(fn))) {
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, kWorkerStackBytes);
        started_ = pthread_create(&thread_, &attr, &PersistentWorker::entry, fn_.get()) == 0;
        pthread_attr_destroy(&attr);
        if (started_) pthread_detach(thread_);
    }
    bool started() const noexcept { return started_; }

private:
    static void* entry(void* arg) {
        (*static_cast<std::function<void()>*>(arg))();
        return nullptr;
    }
    std::unique_ptr<std::function<void()>> fn_;
    pthread_t thread_{};
    bool started_ = false;
};
#else
class PersistentWorker {
public:
    explicit PersistentWorker(std::function<void()> fn) : thread_(std::move(fn)) {
        thread_.detach();
        started_ = true;
    }
    bool started() const noexcept { return started_; }

private:
    std::thread thread_;
    bool started_ = false;
};
#endif

// Persistent bounded worker pool reused across passes so large AOT builds do
// not repeatedly create/join threads with 64 MB stacks. Allocated on the heap
// intentionally so process teardown never races with idle workers.
//
// A pool serves one run at a time, and a run may take many seconds (a whole
// module's build), so a run never waits for another: it has an idle pool, a
// new one while there are fewer than kMostPools, or else the calling thread
// alone. A background thread's pools are its kind's own (make_thread_background).
class ThreadPool {
public:
    explicit ThreadPool(bool background) : background_(background) {}

    static void run_on_idle(size_t workers, const std::function<void()>& task) {
        ThreadPool* pool = workers > 1 && !t_in_pool_worker ? take() : nullptr;
        if (!pool) {
            task();
            return;
        }
        struct Return {
            ThreadPool* pool;
            ~Return() {
                std::lock_guard<std::mutex> lock(pools().mutex);
                pool->taken_ = false;
            }
        } back{pool};
        pool->run(workers, task);
    }

private:
    static constexpr std::ptrdiff_t kMostPools = 4;  // of each kind
    struct Pools {
        std::mutex mutex;
        std::vector<ThreadPool*> all;
    };
    static Pools& pools() {
        static auto* p = new Pools();
        return *p;
    }
    static ThreadPool* take() {
        Pools& p = pools();
        std::lock_guard<std::mutex> lock(p.mutex);
        for (ThreadPool* pool : p.all) {
            if (!pool->taken_ && pool->background_ == t_background) {
                pool->taken_ = true;
                return pool;
            }
        }
        const auto same = [](const ThreadPool* pool) { return pool->background_ == t_background; };
        if (std::count_if(p.all.begin(), p.all.end(), same) >= kMostPools) return nullptr;
        p.all.push_back(new ThreadPool(t_background));
        p.all.back()->taken_ = true;
        return p.all.back();
    }

    void run(size_t workers, const std::function<void()>& task) {
        const size_t need_helpers = workers - 1;
        ensure_workers(need_helpers);
        const size_t active = std::min(need_helpers, workers_.size());
        if (active == 0) {
            task();
            return;
        }
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            current_task_ = &task;
            active_workers_ = active;
            remaining_workers_ = active;
            ++generation_;
        }
        cv_start_.notify_all();
        task();
        {
            std::unique_lock<std::mutex> lock(state_mutex_);
            cv_done_.wait(lock, [&] { return remaining_workers_ == 0; });
            current_task_ = nullptr;
            active_workers_ = 0;
        }
    }

    void ensure_workers(size_t needed) {
        const uint64_t init_gen = generation_;
        while (workers_.size() < needed) {
            const size_t idx = workers_.size();
            auto w = std::make_unique<PersistentWorker>([this, idx, init_gen] { worker_loop(idx, init_gen); });
            if (!w->started()) break;
            workers_.push_back(std::move(w));
        }
    }

    void worker_loop(size_t idx, uint64_t seen_gen) {
        t_in_pool_worker = true;
        if (background_) make_thread_background();
        for (;;) {
            const std::function<void()>* task = nullptr;
            {
                std::unique_lock<std::mutex> lock(state_mutex_);
                cv_start_.wait(lock, [&] { return generation_ != seen_gen; });
                seen_gen = generation_;
                if (idx < active_workers_) task = current_task_;
            }
            if (!task) continue;
            (*task)();
            {
                std::lock_guard<std::mutex> lock(state_mutex_);
                if (--remaining_workers_ == 0) cv_done_.notify_one();
            }
        }
    }

    const bool background_;
    bool taken_ = false;  // under pools().mutex
    std::mutex state_mutex_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::vector<std::unique_ptr<PersistentWorker>> workers_;
    const std::function<void()>* current_task_ = nullptr;
    size_t active_workers_ = 0;
    size_t remaining_workers_ = 0;
    uint64_t generation_ = 0;
};

} // namespace

void make_thread_background() noexcept {
    if (t_background) return;
    t_background = true;
#if defined(_WIN32)
    ::SetThreadPriority(::GetCurrentThread(), THREAD_PRIORITY_LOWEST);
#elif defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
#elif defined(__linux__)
    setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), 19);
#endif
}

bool thread_is_background() noexcept { return t_background; }

size_t resolve_thread_count(size_t requested) noexcept {
    if (requested > 0) return requested;
    if (const std::string value = env_value("BRO_COMPILE_JOBS"); !value.empty()) {
        const char* env = value.c_str();
        char* end = nullptr;
        const long parsed = std::strtol(env, &end, 10);
        if (end != env && parsed > 0) {
            return std::clamp<size_t>(static_cast<size_t>(parsed), 1, 64);
        }
    }
    const unsigned hw = std::thread::hardware_concurrency();
    const size_t avail = hw > 0 ? static_cast<size_t>(hw) : 1;
    return std::min<size_t>(4, avail);
}

size_t threads_for_work(size_t requested, size_t items, size_t total_weight,
                        size_t min_weight_per_thread) noexcept {
    size_t n = resolve_thread_count(requested);
    if (min_weight_per_thread > 0) n = std::min(n, std::max<size_t>(1, total_weight / min_weight_per_thread));
    n = std::min(n, std::max<size_t>(1, items));
    return n;
}

std::vector<size_t> heaviest_first(const std::vector<size_t>& weights) {
    std::vector<size_t> order(weights.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return weights[a] > weights[b]; });
    return order;
}

void parallel_for_each(const std::vector<size_t>& order, size_t threads,
                       const std::function<void(size_t)>& body) {
    std::mutex error_mutex;
    std::exception_ptr error;
    size_t error_item = 0;
    auto run_one = [&](size_t item) {
        try {
            body(item);
        } catch (...) {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!error || item < error_item) {
                error = std::current_exception();
                error_item = item;
            }
        }
    };

    const size_t workers = std::min(threads, order.size());
    if (workers <= 1 || t_in_pool_worker) {
        for (size_t item : order) run_one(item);
    } else {
        std::atomic<size_t> next{0};
        const std::function<void()> loop = [&] {
            for (;;) {
                const size_t k = next.fetch_add(1, std::memory_order_relaxed);
                if (k >= order.size()) return;
                run_one(order[k]);
            }
        };
        ThreadPool::run_on_idle(workers, loop);
    }
    if (error) std::rethrow_exception(error);
}

} // namespace brass
