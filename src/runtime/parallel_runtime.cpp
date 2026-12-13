#include <brass/runtime/parallel_runtime.hpp>
#include <brass/gc/native_frames.hpp>
#include <brass/core/env.hpp>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <fstream>
#include <string>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace brass::runtime {

namespace {

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

constexpr int kSpinIterations = 16000;

thread_local uint32_t t_current_worker_id = 0;
thread_local bool t_is_worker_thread = false;
thread_local uint32_t t_nesting_depth = 0;

int64_t get_initial_reduction_i64(ReductionKind kind) noexcept {
    switch (kind) {
        case ReductionKind::SumI64: return 0;
        case ReductionKind::ProdI64: return 1;
        case ReductionKind::MinI64: return std::numeric_limits<int64_t>::max();
        case ReductionKind::MaxI64: return std::numeric_limits<int64_t>::min();
        case ReductionKind::BitAndI64: return ~int64_t{0};
        case ReductionKind::BitOrI64: return 0;
        case ReductionKind::BitXorI64: return 0;
        default: return 0;
    }
}

double get_initial_reduction_f64(ReductionKind kind) noexcept {
    switch (kind) {
        case ReductionKind::SumF64: return 0.0;
        case ReductionKind::ProdF64: return 1.0;
        case ReductionKind::MinF64: return std::numeric_limits<double>::infinity();
        case ReductionKind::MaxF64: return -std::numeric_limits<double>::infinity();
        default: return 0.0;
    }
}

uint32_t default_parallel_workers() noexcept {
    if (const std::string text = env_value("BRASS_PARALLEL_WORKERS"); !text.empty()) {
        const char* env = text.c_str();
        char* end = nullptr;
        unsigned long val = std::strtoul(env, &end, 10);
        if (end != env && *end == '\0' && val > 0ul) {
            return std::clamp<uint32_t>(static_cast<uint32_t>(std::min<unsigned long>(val, 64ul)), 1u, 64u);
        }
    }
    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 4u;
#if defined(__linux__)
    std::ifstream sibs("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list");
    std::string line;
    if (sibs && std::getline(sibs, line)) {
        if ((line.find(',') != std::string::npos || line.find('-') != std::string::npos) && hw >= 4u) {
            hw /= 2u;
        }
    }
#endif
    return std::clamp(hw, 2u, 8u);
}

} // namespace

ParallelRuntime& ParallelRuntime::instance() {
    static ParallelRuntime s_instance;
    return s_instance;
}

ParallelRuntime::ParallelRuntime(uint32_t num_workers) {
    if (num_workers == 0) {
        num_workers = default_parallel_workers();
    }
    set_num_workers(num_workers);
}

ParallelRuntime::~ParallelRuntime() {
    stop_workers();
}

void ParallelRuntime::set_num_workers(uint32_t n) {
    std::lock_guard<std::mutex> lock(dispatch_mutex_);
    if (n == 0) n = 1;
    if (n == num_workers_ && !worker_data_.empty()) return;

    stop_workers();

    num_workers_ = n;
    workers_started_ = false;
    worker_data_.clear();
    worker_data_.reserve(num_workers_);
    for (uint32_t i = 0; i < num_workers_; ++i) {
        auto w = std::make_unique<ParallelWorker>();
        w->id = i;
        worker_data_.push_back(std::move(w));
    }
}

uint32_t ParallelRuntime::get_num_workers() const {
    std::lock_guard<std::mutex> lock(dispatch_mutex_);
    return num_workers_;
}

void ParallelRuntime::start_workers(uint32_t count) {
    stop_flag_.store(false, std::memory_order_relaxed);
    workers_.clear();
    // Worker 0 is always the master thread. Background threads are 1 .. count-1.
    // Each waits for the generation after this one: a thread that starts
    // late must neither run a dispatch that finished before it existed nor
    // miss one made meanwhile.
    const uint32_t gen = task_generation_.load(std::memory_order_acquire);
    for (uint32_t i = 1; i < count; ++i) {
        workers_.emplace_back(&ParallelRuntime::worker_loop, this, i, gen);
    }
}

void ParallelRuntime::stop_workers() {
    if (!workers_.empty()) {
        {
            std::lock_guard<std::mutex> lock(cv_mtx_);
            stop_flag_.store(true, std::memory_order_seq_cst);
        }
        task_cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) {
                t.join();
            }
        }
        workers_.clear();
    }
    workers_started_ = false;
}

void ParallelRuntime::worker_loop(uint32_t worker_id, uint32_t start_generation) {
    t_current_worker_id = worker_id;
    t_is_worker_thread = true;
    uint32_t last_gen = start_generation;

    while (true) {
        for (int spin = 0; spin < kSpinIterations; ++spin) {
            if (stop_flag_.load(std::memory_order_acquire) ||
                task_generation_.load(std::memory_order_acquire) != last_gen) {
                break;
            }
            cpu_relax();
        }
        if (!stop_flag_.load(std::memory_order_acquire) &&
            task_generation_.load(std::memory_order_acquire) == last_gen) {
            std::unique_lock<std::mutex> lock(cv_mtx_);
            waiters_.fetch_add(1, std::memory_order_seq_cst);
            task_cv_.wait(lock, [this, &last_gen]() {
                return stop_flag_.load(std::memory_order_seq_cst) ||
                       task_generation_.load(std::memory_order_seq_cst) != last_gen;
            });
            waiters_.fetch_sub(1, std::memory_order_relaxed);
        }

        if (stop_flag_.load(std::memory_order_acquire)) break;
        last_gen = task_generation_.load(std::memory_order_acquire);

        execute_work(worker_id);

        if (active_tasks_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
            if (master_waiting_.load(std::memory_order_seq_cst)) {
                { std::lock_guard<std::mutex> lock(cv_mtx_); }
                done_cv_.notify_one();
            }
        }
    }
}

void ParallelRuntime::execute_work(uint32_t worker_id) {
    // A worker thread enters the (generated) kernel from C++ here.
    GeneratedCodeEntryScope entry;
    t_current_worker_id = worker_id;
    const uint64_t total = chunk_trip_count_;
    const uint64_t grain = chunk_grain_;
    const uint64_t nchunks = num_chunks_;
    ParallelKernelFn kfn = current_kernel_;
    void* ctx = current_context_;

    if (static_contiguous_) {
        const uint32_t nw = dispatch_workers_;
        const uint64_t base = total / nw;
        const uint64_t rem = total % nw;
        const uint64_t start = static_cast<uint64_t>(worker_id) * base + (std::min<uint64_t>)(worker_id, rem);
        const uint64_t end = start + base + (worker_id < rem ? 1u : 0u);
        if (start < end) kfn(start, end, ctx);
        return;
    }

    while (true) {
        const uint64_t c = next_chunk_.fetch_add(1, std::memory_order_relaxed);
        if (c >= nchunks) break;
        const uint64_t start = c * grain;
        const uint64_t end = (std::min)(start + grain, total);
        kfn(start, end, ctx);
    }
}

void ParallelRuntime::record_reduction_i64(uint32_t worker_id, int64_t val) {
    if (worker_id < worker_data_.size()) {
        worker_data_[worker_id]->red_i64 = combine_reduction_i64(
            current_reduction_, worker_data_[worker_id]->red_i64, val
        );
    }
}

void ParallelRuntime::record_reduction_f64(uint32_t worker_id, double val) {
    if (worker_id < worker_data_.size()) {
        worker_data_[worker_id]->red_f64 = combine_reduction_f64(
            current_reduction_, worker_data_[worker_id]->red_f64, val
        );
    }
}

void ParallelRuntime::record_reduction_slot_i64(uint32_t worker_id, uint32_t slot, int64_t val) {
    if (worker_id < worker_data_.size() && slot < current_multi_count_ && slot < kMaxMultiReductions) {
        worker_data_[worker_id]->multi_i64[slot] = combine_reduction_i64(
            current_multi_kinds_[slot], worker_data_[worker_id]->multi_i64[slot], val
        );
    }
}

void ParallelRuntime::record_reduction_slot_f64(uint32_t worker_id, uint32_t slot, double val) {
    if (worker_id < worker_data_.size() && slot < current_multi_count_ && slot < kMaxMultiReductions) {
        worker_data_[worker_id]->multi_f64[slot] = combine_reduction_f64(
            current_multi_kinds_[slot], worker_data_[worker_id]->multi_f64[slot], val
        );
    }
}

void ParallelRuntime::parallel_for(
    uint64_t trip_count,
    uint64_t grain_size,
    ParallelKernelFn kernel,
    void* context,
    ReductionKind reduction,
    void* red_target
) {
    if (trip_count == 0 || !kernel) return;

    // The kernel is generated code entered from this C++ frame (here, and
    // in execute_work on this thread): a native throw's pad search stops
    // here and leaves as a C++ exception, which unwinds this frame's guards.
    GeneratedCodeEntryScope entry;

    // Nested or worker-thread fallback
    if (t_nesting_depth > 0 || t_is_worker_thread) {
        if (is_reduction(reduction)) {
            int64_t local_red_i64 = get_initial_reduction_i64(reduction);
            double local_red_f64 = get_initial_reduction_f64(reduction);

            uint32_t saved_worker_id = t_current_worker_id;
            uint32_t cur_w = (saved_worker_id < worker_data_.size()) ? saved_worker_id : 0;
            int64_t saved_i64 = worker_data_.empty() ? 0 : worker_data_[cur_w]->red_i64;
            double saved_f64 = worker_data_.empty() ? 0.0 : worker_data_[cur_w]->red_f64;
            ReductionKind saved_red = current_reduction_;

            if (!worker_data_.empty()) {
                worker_data_[cur_w]->red_i64 = local_red_i64;
                worker_data_[cur_w]->red_f64 = local_red_f64;
            }
            current_reduction_ = reduction;

            kernel(0, trip_count, context);

            if (red_target != nullptr) {
                if (is_fp_reduction(reduction)) {
                    *reinterpret_cast<double*>(red_target) = worker_data_.empty() ? local_red_f64 : worker_data_[cur_w]->red_f64;
                } else {
                    *reinterpret_cast<int64_t*>(red_target) = worker_data_.empty() ? local_red_i64 : worker_data_[cur_w]->red_i64;
                }
            }

            if (!worker_data_.empty()) {
                worker_data_[cur_w]->red_i64 = saved_i64;
                worker_data_[cur_w]->red_f64 = saved_f64;
            }
            current_reduction_ = saved_red;
        } else {
            kernel(0, trip_count, context);
        }
        return;
    }

    std::lock_guard<std::mutex> dispatch_lock(dispatch_mutex_);
    t_nesting_depth++;
    struct NestingGuard {
        ~NestingGuard() {
            t_nesting_depth--;
        }
    } nest_guard;

    // Single-worker or trivial workload fallback
    if (num_workers_ <= 1 || trip_count <= grain_size) {
        current_reduction_ = reduction;
        if (is_reduction(reduction)) {
            worker_data_[0]->red_i64 = get_initial_reduction_i64(reduction);
            worker_data_[0]->red_f64 = get_initial_reduction_f64(reduction);
        }

        t_current_worker_id = 0;
        kernel(0, trip_count, context);

        if (is_reduction(reduction) && red_target != nullptr) {
            if (is_fp_reduction(reduction)) {
                *reinterpret_cast<double*>(red_target) = worker_data_[0]->red_f64;
            } else {
                *reinterpret_cast<int64_t*>(red_target) = worker_data_[0]->red_i64;
            }
        }
        current_reduction_ = ReductionKind::None;
        return;
    }

    if (!workers_started_) {
        start_workers(num_workers_);
        workers_started_ = true;
    }

    if (grain_size == 0) {
        grain_size = std::max<uint64_t>(1, trip_count / (num_workers_ * 8));
    }
    grain_size = std::min<uint64_t>(grain_size, trip_count);

    if (is_reduction(reduction)) {
        for (uint32_t i = 0; i < num_workers_; ++i) {
            worker_data_[i]->red_i64 = get_initial_reduction_i64(reduction);
            worker_data_[i]->red_f64 = get_initial_reduction_f64(reduction);
        }
    }

    chunk_trip_count_ = trip_count;
    chunk_grain_ = grain_size;
    num_chunks_ = (trip_count + grain_size - 1) / grain_size;
    static_contiguous_ = is_order_sensitive_reduction(reduction);
    dispatch_workers_ = num_workers_;
    next_chunk_.store(0, std::memory_order_relaxed);
    current_kernel_ = kernel;
    current_context_ = context;
    current_reduction_ = reduction;

    active_tasks_.store(num_workers_, std::memory_order_release);
    task_generation_.fetch_add(1, std::memory_order_seq_cst);
    if (waiters_.load(std::memory_order_seq_cst) > 0) {
        { std::lock_guard<std::mutex> lock(cv_mtx_); }
        task_cv_.notify_all();
    }

    // Master executes worker 0 partition
    execute_work(0);

    // Master decrements task counter and waits for background workers
    if (active_tasks_.fetch_sub(1, std::memory_order_seq_cst) > 1) {
        for (int spin = 0; spin < kSpinIterations; ++spin) {
            if (active_tasks_.load(std::memory_order_acquire) == 0) break;
            cpu_relax();
        }
        if (active_tasks_.load(std::memory_order_acquire) > 0) {
            std::unique_lock<std::mutex> lock(cv_mtx_);
            master_waiting_.store(true, std::memory_order_seq_cst);
            done_cv_.wait(lock, [this]() {
                return active_tasks_.load(std::memory_order_seq_cst) == 0;
            });
            master_waiting_.store(false, std::memory_order_relaxed);
        }
    }

    // Combine reduction aggregation
    if (is_reduction(reduction) && red_target != nullptr) {
        if (is_fp_reduction(reduction)) {
            double* target = reinterpret_cast<double*>(red_target);
            double total = get_initial_reduction_f64(reduction);
            for (uint32_t i = 0; i < num_workers_; ++i) {
                total = combine_reduction_f64(reduction, total, worker_data_[i]->red_f64);
            }
            *target = total;
        } else {
            int64_t* target = reinterpret_cast<int64_t*>(red_target);
            int64_t total = get_initial_reduction_i64(reduction);
            for (uint32_t i = 0; i < num_workers_; ++i) {
                total = combine_reduction_i64(reduction, total, worker_data_[i]->red_i64);
            }
            *target = total;
        }
    }

    current_kernel_ = nullptr;
    current_context_ = nullptr;
    current_reduction_ = ReductionKind::None;
    static_contiguous_ = false;
}

void ParallelRuntime::parallel_for_multi(
    uint64_t trip_count,
    uint64_t grain_size,
    ParallelKernelFn kernel,
    void* context,
    uint32_t num_reductions,
    const uint32_t* kinds,
    uint64_t* targets
) {
    if (trip_count == 0 || !kernel) return;
    if (num_reductions > kMaxMultiReductions) num_reductions = kMaxMultiReductions;
    GeneratedCodeEntryScope entry;

    auto init_slot = [&](ParallelWorker& w, uint32_t s, ReductionKind k) {
        w.multi_i64[s] = get_initial_reduction_i64(k);
        w.multi_f64[s] = get_initial_reduction_f64(k);
    };
    auto write_target = [&](uint32_t s, ReductionKind k, int64_t vi, double vf) {
        if (!targets) return;
        if (is_fp_reduction(k)) std::memcpy(&targets[s], &vf, sizeof(double));
        else targets[s] = static_cast<uint64_t>(vi);
    };

    // Nested or worker-thread fallback
    if (t_nesting_depth > 0 || t_is_worker_thread) {
        uint32_t saved_wid = t_current_worker_id;
        uint32_t cur_w = (saved_wid < worker_data_.size()) ? saved_wid : 0;
        uint32_t saved_cnt = current_multi_count_;
        ReductionKind saved_kinds[kMaxMultiReductions];
        int64_t saved_i64[kMaxMultiReductions] = {};
        double saved_f64[kMaxMultiReductions] = {};
        for (uint32_t s = 0; s < kMaxMultiReductions; ++s) {
            saved_kinds[s] = current_multi_kinds_[s];
            if (!worker_data_.empty()) {
                saved_i64[s] = worker_data_[cur_w]->multi_i64[s];
                saved_f64[s] = worker_data_[cur_w]->multi_f64[s];
            }
        }
        current_multi_count_ = num_reductions;
        for (uint32_t s = 0; s < num_reductions; ++s) {
            ReductionKind k = kinds ? static_cast<ReductionKind>(kinds[s]) : ReductionKind::None;
            current_multi_kinds_[s] = k;
            if (!worker_data_.empty()) init_slot(*worker_data_[cur_w], s, k);
        }
        kernel(0, trip_count, context);
        for (uint32_t s = 0; s < num_reductions; ++s) {
            ReductionKind k = current_multi_kinds_[s];
            int64_t vi = worker_data_.empty() ? get_initial_reduction_i64(k) : worker_data_[cur_w]->multi_i64[s];
            double vf = worker_data_.empty() ? get_initial_reduction_f64(k) : worker_data_[cur_w]->multi_f64[s];
            write_target(s, k, vi, vf);
        }
        for (uint32_t s = 0; s < kMaxMultiReductions; ++s) {
            current_multi_kinds_[s] = saved_kinds[s];
            if (!worker_data_.empty()) {
                worker_data_[cur_w]->multi_i64[s] = saved_i64[s];
                worker_data_[cur_w]->multi_f64[s] = saved_f64[s];
            }
        }
        current_multi_count_ = saved_cnt;
        return;
    }

    std::lock_guard<std::mutex> dispatch_lock(dispatch_mutex_);
    t_nesting_depth++;
    struct NestingGuard { ~NestingGuard() { t_nesting_depth--; } } nest_guard;

    current_multi_count_ = num_reductions;
    for (uint32_t s = 0; s < num_reductions; ++s) {
        current_multi_kinds_[s] = kinds ? static_cast<ReductionKind>(kinds[s]) : ReductionKind::None;
    }

    if (num_workers_ <= 1 || trip_count <= grain_size) {
        for (uint32_t s = 0; s < num_reductions; ++s) init_slot(*worker_data_[0], s, current_multi_kinds_[s]);
        t_current_worker_id = 0;
        kernel(0, trip_count, context);
        for (uint32_t s = 0; s < num_reductions; ++s) {
            write_target(s, current_multi_kinds_[s], worker_data_[0]->multi_i64[s], worker_data_[0]->multi_f64[s]);
        }
        current_multi_count_ = 0;
        return;
    }

    if (!workers_started_) {
        start_workers(num_workers_);
        workers_started_ = true;
    }
    if (grain_size == 0) grain_size = std::max<uint64_t>(1, trip_count / (num_workers_ * 8));
    grain_size = std::min<uint64_t>(grain_size, trip_count);

    for (uint32_t i = 0; i < num_workers_; ++i) {
        for (uint32_t s = 0; s < num_reductions; ++s) init_slot(*worker_data_[i], s, current_multi_kinds_[s]);
    }

    bool need_contiguous = false;
    for (uint32_t s = 0; s < num_reductions; ++s) {
        if (is_order_sensitive_reduction(current_multi_kinds_[s])) {
            need_contiguous = true;
            break;
        }
    }
    chunk_trip_count_ = trip_count;
    chunk_grain_ = grain_size;
    num_chunks_ = (trip_count + grain_size - 1) / grain_size;
    static_contiguous_ = need_contiguous;
    dispatch_workers_ = num_workers_;
    next_chunk_.store(0, std::memory_order_relaxed);
    current_kernel_ = kernel;
    current_context_ = context;

    active_tasks_.store(num_workers_, std::memory_order_release);
    task_generation_.fetch_add(1, std::memory_order_seq_cst);
    if (waiters_.load(std::memory_order_seq_cst) > 0) {
        { std::lock_guard<std::mutex> lock(cv_mtx_); }
        task_cv_.notify_all();
    }

    execute_work(0);

    if (active_tasks_.fetch_sub(1, std::memory_order_seq_cst) > 1) {
        for (int spin = 0; spin < kSpinIterations; ++spin) {
            if (active_tasks_.load(std::memory_order_acquire) == 0) break;
            cpu_relax();
        }
        if (active_tasks_.load(std::memory_order_acquire) > 0) {
            std::unique_lock<std::mutex> lock(cv_mtx_);
            master_waiting_.store(true, std::memory_order_seq_cst);
            done_cv_.wait(lock, [this]() { return active_tasks_.load(std::memory_order_seq_cst) == 0; });
            master_waiting_.store(false, std::memory_order_relaxed);
        }
    }

    for (uint32_t s = 0; s < num_reductions; ++s) {
        ReductionKind k = current_multi_kinds_[s];
        if (is_fp_reduction(k)) {
            double total = get_initial_reduction_f64(k);
            for (uint32_t i = 0; i < num_workers_; ++i) {
                total = combine_reduction_f64(k, total, worker_data_[i]->multi_f64[s]);
            }
            write_target(s, k, 0, total);
        } else {
            int64_t total = get_initial_reduction_i64(k);
            for (uint32_t i = 0; i < num_workers_; ++i) {
                total = combine_reduction_i64(k, total, worker_data_[i]->multi_i64[s]);
            }
            write_target(s, k, total, 0.0);
        }
    }

    current_kernel_ = nullptr;
    current_context_ = nullptr;
    current_multi_count_ = 0;
    static_contiguous_ = false;
}

void* ParallelRuntime::alloc_context(size_t bytes) {
    return std::calloc(1, bytes > 0 ? bytes : 8);
}

void ParallelRuntime::free_context(void* ptr) {
    std::free(ptr);
}

void parallel_for_entry(uint64_t trip_count, uint64_t grain_size, ParallelKernelFn kernel, void* context,
                        ReductionKind reduction, void* red_target) {
    ParallelRuntime::instance().parallel_for(trip_count, grain_size, kernel, context, reduction, red_target);
}

void parallel_for_multi_entry(uint64_t trip_count, uint64_t grain_size, ParallelKernelFn kernel, void* context,
                              uint32_t num_reductions, const uint32_t* kinds, uint64_t* targets) {
    ParallelRuntime::instance().parallel_for_multi(
        trip_count, grain_size, kernel, context, num_reductions, kinds, targets);
}

void parallel_reduce_i64(int64_t val) {
    ParallelRuntime::instance().record_reduction_i64(t_current_worker_id, val);
}

void parallel_reduce_f64(double val) {
    ParallelRuntime::instance().record_reduction_f64(t_current_worker_id, val);
}

void parallel_reduce_slot_i64(uint32_t slot, int64_t val) {
    ParallelRuntime::instance().record_reduction_slot_i64(t_current_worker_id, slot, val);
}

void parallel_reduce_slot_f64(uint32_t slot, double val) {
    ParallelRuntime::instance().record_reduction_slot_f64(t_current_worker_id, slot, val);
}

void* parallel_alloc_context(uint64_t bytes) {
    return ParallelRuntime::alloc_context(static_cast<size_t>(bytes));
}

void parallel_free_context(void* ptr) {
    ParallelRuntime::free_context(ptr);
}

} // namespace brass::runtime

// The C names of the entry points above are in parallel_runtime_abi.cpp.
extern "C" {

void brass_set_parallel_workers(uint32_t workers) {
    brass::runtime::ParallelRuntime::instance().set_num_workers(workers);
}

uint32_t brass_get_parallel_workers() {
    return brass::runtime::ParallelRuntime::instance().get_num_workers();
}

}