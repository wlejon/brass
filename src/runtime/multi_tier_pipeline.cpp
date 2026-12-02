#include <brass/runtime/multi_tier_pipeline.hpp>
#include <brass/interpreter/interpreter.hpp>
#include <brass/vm/fast_interpreter.hpp>
#include <brass/runtime/host_symbols.hpp>
#include <brass/gc/runtime_gc.hpp>
#include <brass/codegen/unsupported_operation.hpp>
#include <brass/mir/coro_transform.hpp>
#include <brass/runtime/tier_timeline.hpp>
#include <brass/runtime/compile_pool.hpp>
#include <brass/runtime/osr_coordinator.hpp>
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <thread>
#include <vector>

// The baseline tiers' (x64 and aarch64) invocation hook: `feedback` is the function's
// TieringFeedback, resolved from its program's registry when the code was
// compiled, so counting takes no lock, hashes no name, and reaches the
// program's own pipeline through the feedback's registry.
extern "C" void brass_tier1_record_invocation_fb(void* feedback) {
    if (!feedback) return;
    auto& fb = *static_cast<brass::runtime::TieringFeedback*>(feedback);
    brass::runtime::MultiTierPipeline& pipeline = fb.registry().pipeline();
    if (!pipeline.is_initialized()) return;
    pipeline.on_invocation(fb);
}

// Tier-1 code's backedge hook, reached when the function's backedge budget
// runs out: counts what the budget measured, re-arms it far away (a
// deferred or refused compile is asked again later, not every iteration)
// and lets the pipeline send the function to Tier 2.
extern "C" void brass_tier1_backedges_fb(void* feedback) {
    if (!feedback) return;
    using brass::runtime::TieringFeedback;
    auto& fb = *static_cast<TieringFeedback*>(feedback);
    const int64_t spent = TieringFeedback::kTier1BackedgeBudget;
    fb.tier1_backedge_budget()->store(TieringFeedback::kTier1BackedgeRearm, std::memory_order_relaxed);
    fb.add_backedges(static_cast<uint64_t>(spent));
    brass::runtime::MultiTierPipeline& pipeline = fb.registry().pipeline();
    if (!pipeline.is_initialized()) return;
    pipeline.on_tier1_backedges(fb);
}

namespace brass::runtime {

namespace detail {
// Whether a function's Tier-1 code can be installed: Ready once everything
// it reaches through lazy stubs has a published native entry (or is
// installed with it), Pending while something it needs is being compiled
// on another thread, Rejected when something it needs never compiles.
enum class Tier1Link { Ready, Pending, Rejected };

inline Tier1Link worse(Tier1Link a, Tier1Link b) {
    return static_cast<int>(a) >= static_cast<int>(b) ? a : b;
}

// A function this thread has claimed (it is in in_progress_compilations_
// while `claimed`) and compiled for Tier 1, not yet installed: a vertex of
// the link graph, whose edges are the module functions its code reaches
// through lazy stubs. The graph is walked with Tarjan's algorithm on an
// explicit stack, so a long chain of cold callees takes no native stack.
struct Tier1Node {
    std::string name;
    FunctionHandle* handle = nullptr;
    std::shared_ptr<codegen::BaselineCompiledFunction> code;
    uint64_t elapsed_us = 0;
    std::vector<std::pair<std::string, const Function*>> callees;
    size_t next_callee = 0;
    size_t index = 0;
    size_t low = 0;
    bool on_stack = false;
    bool claimed = true;
    Tier1Link link = Tier1Link::Ready;
    // Why the link is Rejected: the function it needs that never compiles.
    std::string rejected_why;
};

// The first reason a node's link became Rejected is the one it keeps.
inline void inherit_rejection(Tier1Node& node, Tier1Link link, std::string_view callee) {
    if (link != Tier1Link::Rejected || !node.rejected_why.empty()) return;
    node.rejected_why = "calls '" + std::string(callee) + "', which tier 1 rejects";
}
} // namespace detail

namespace {
using detail::Tier1Link;
using detail::Tier1Node;

// Lets ~Module skip the pipeline when it was never built or is gone.
std::atomic<bool> g_pipeline_alive{false};
} // namespace

MultiTierPipeline& MultiTierPipeline::instance() {
    static MultiTierPipeline pipeline{DefaultTag{}};
    g_pipeline_alive.store(true, std::memory_order_release);
    return pipeline;
}

MultiTierPipeline::MultiTierPipeline(DefaultTag)
    : table_(&FunctionDispatchTable::instance()), is_default_(true) {
    // Every map added here is of code that registered its own (baseline
    // functions, tier-2 modules), and threads walk while it grows.
    active_stack_maps_.set_indexed_by_code_registry(true);
    // Registered symbols are the host's; program functions are installed in
    // the dispatch table one at a time, and shadow a symbol of their name.
    baseline_compiler_.set_module_functions_shadow(true);
}

MultiTierPipeline::MultiTierPipeline(FunctionDispatchTable& table)
    : table_(&table), is_default_(false) {
    if (table.is_default()) {
        throw std::logic_error("MultiTierPipeline: the default program's pipeline is MultiTierPipeline::instance()");
    }
    active_stack_maps_.set_indexed_by_code_registry(true);
    baseline_compiler_.set_dispatch_table(&table);
    baseline_compiler_.set_module_functions_shadow(true);
}

MultiTierPipeline::~MultiTierPipeline() {
    if (is_default_) {
        g_pipeline_alive.store(false, std::memory_order_release);
        return;
    }
    release_program();
}

TieringRegistry& MultiTierPipeline::tiering() const noexcept {
    return table_->tiering();
}

BackgroundCompiler& MultiTierPipeline::background_compiler() {
    if (is_default_) return BackgroundCompiler::instance();
    std::lock_guard<std::mutex> lock(bg_mutex_);
    if (!bg_) {
        BackgroundCompilerConfig cfg;
        cfg.table = table_;
        cfg.pool = &CompilePool::shared();
        bg_ = std::make_unique<BackgroundCompiler>(cfg);
    }
    return *bg_;
}

void MultiTierPipeline::emit_tier_report() {
    if (initialized_ && !tier_report_emitted_.exchange(true)) emit_tier_report_from_env(tiering());
}

void MultiTierPipeline::stop_background_compiles() {
    // A host about to exit: the program's report, as it stands.
    emit_tier_report();
    BackgroundCompiler* bg = nullptr;
    if (is_default_) {
        bg = &BackgroundCompiler::instance();
    } else {
        std::lock_guard<std::mutex> lock(bg_mutex_);
        bg = bg_.get();
    }
    if (!bg) return;
    bg->cancel_pending();
    bg->stop();
}

void MultiTierPipeline::release_program() {
    if (is_default_) {
        throw std::logic_error("MultiTierPipeline::release_program: the default program is never released");
    }
    emit_tier_report();
    warmer_.stop();
    {
        // Drops the queued compiles, then joins the workers: an in-flight
        // compile finishes installing into the program's still-live handles.
        std::lock_guard<std::mutex> lock(bg_mutex_);
        if (bg_) {
            bg_->cancel_pending();
            bg_->stop();
        }
    }
    drain_tier1_requests();
    clear_baseline_cache();
    drop_fresh_interpreters(nullptr);
    std::lock_guard<std::mutex> lock(mutex_);
    initialized_ = false;
    if (brass_get_active_stack_maps() == &active_stack_maps_) {
        // Hand the GC back to the default program's maps, not a dead pointer.
        const bool default_live = g_pipeline_alive.load(std::memory_order_acquire) && instance().is_initialized();
        brass_set_active_stack_maps(default_live ? &instance().active_stack_maps_ : nullptr);
    }
    if (!fast_interp_busy_.load(std::memory_order_acquire)) {
        fast_interp_.reset();
        fast_interp_module_ = nullptr;
    }
}

void MultiTierPipeline::add_stack_maps(const ModuleStackMap& maps) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& fn_map : maps.functions()) {
        active_stack_maps_.add_function(fn_map);
    }
    brass_set_active_stack_maps(&active_stack_maps_);
}

void MultiTierPipeline::forget_module(const Module* mod) noexcept {
    if (!g_pipeline_alive.load(std::memory_order_acquire)) return;
    instance().forget(mod);
}

void MultiTierPipeline::forget(const Module* mod) noexcept {
    warmer_.forget(mod);
    drop_fresh_interpreters(mod);
    std::lock_guard<std::mutex> lock(mutex_);
    if (prepared_module_ == mod) prepared_module_ = nullptr;
    if (fast_interp_module_ != mod) return;
    fast_interp_module_ = nullptr;
    if (!fast_interp_busy_.load(std::memory_order_acquire)) fast_interp_.reset();
}

void MultiTierPipeline::initialize(const TieringConfig& config) {
    enable_tier_timeline_from_env();
    std::lock_guard<std::mutex> lock(mutex_);
    config_ = config;
    initialized_ = true;

    tiering().set_default_config(config_);

    // Setup symbol resolution on baseline compiler
    FunctionDispatchTable* table = table_;
    baseline_compiler_.set_symbol_resolver([table](std::string_view name) -> void* {
        auto* handle = table->find(name);
        if (handle && handle->native_entry()) {
            return handle->native_entry();
        }
        return nullptr;
    });
    baseline_compiler_.set_on_demand_compiler([this](std::string_view name) {
        return compile_tier1_on_demand(name);
    });
    // The host's symbols, then the pipeline's own over them, as every other
    // engine the pipeline makes gets them.
    install_host_symbols(baseline_compiler_);
    for (const auto& [name, addr] : external_symbols_) baseline_compiler_.register_external_symbol(name, addr);

    brass_set_active_stack_maps(&active_stack_maps_);
}

void MultiTierPipeline::shutdown() {
    drain_tier1_requests();
    clear_baseline_cache();
    if (is_default_) {
        if (BackgroundCompiler::instance().is_running()) BackgroundCompiler::instance().stop();
    } else {
        std::lock_guard<std::mutex> lock(bg_mutex_);
        if (bg_) bg_->stop();
    }
    drop_fresh_interpreters(nullptr);
    std::lock_guard<std::mutex> lock(mutex_);
    initialized_ = false;
    if (!fast_interp_busy_.load(std::memory_order_acquire)) {
        fast_interp_.reset();
        fast_interp_module_ = nullptr;
    }
}

void MultiTierPipeline::set_config(const TieringConfig& config) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    config_ = config;
    tiering().set_default_config(config_);
}

void MultiTierPipeline::set_tier0_interpreter(Tier0Interpreter kind) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    config_.tier0_interpreter = kind;
    tiering().set_default_config(config_);
}

void MultiTierPipeline::set_use_fast_interpreter(bool enable) noexcept {
    set_tier0_interpreter(enable ? Tier0Interpreter::Fast : Tier0Interpreter::Oracle);
}

void MultiTierPipeline::register_external_symbol(std::string_view name, void* addr) {
    std::lock_guard<std::mutex> lock(mutex_);
    external_symbols_[std::string(name)] = addr;
    baseline_compiler_.register_external_symbol(name, addr);
    ++symbols_gen_;
}

void MultiTierPipeline::install_external_symbols(codegen::JitExecutionEngine& jit) const {
    std::lock_guard<std::mutex> lock(mutex_);
    jit.set_shared_symbols(shared_symbols_locked());
}

const std::shared_ptr<const std::unordered_map<std::string, void*>>& MultiTierPipeline::shared_symbols_locked() const {
    if (!shared_symbols_ || shared_symbols_gen_ != symbols_gen_) {
        shared_symbols_ = std::make_shared<const std::unordered_map<std::string, void*>>(external_symbols_);
        shared_symbols_gen_ = symbols_gen_;
    }
    return shared_symbols_;
}

void MultiTierPipeline::set_tier2_passes(std::optional<PassPipelineOptions> passes) {
    std::lock_guard<std::mutex> lock(mutex_);
    tier2_passes_ = std::move(passes);
}

std::optional<PassPipelineOptions> MultiTierPipeline::tier2_passes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return tier2_passes_;
}

void MultiTierPipeline::set_tier2_front_pass(Tier2FrontPass pass) {
    std::lock_guard<std::mutex> lock(mutex_);
    tier2_front_pass_ = std::move(pass);
}

MultiTierPipeline::Tier2FrontPass MultiTierPipeline::tier2_front_pass() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return tier2_front_pass_;
}

void MultiTierPipeline::register_external_function(std::string_view name, FastHostFn fn) {
    std::lock_guard<std::mutex> lock(mutex_);
    external_functions_[std::string(name)] = std::move(fn);
    ++symbols_gen_;
}

void MultiTierPipeline::register_baseline_compiled(std::shared_ptr<codegen::BaselineCompiledFunction> fn) {
    if (!fn) return;
    std::lock_guard<std::mutex> lock(mutex_);
    baseline_functions_[std::string(fn->name())] = fn;
    active_stack_maps_.add_function(fn->stack_map());
    brass_set_active_stack_maps(&active_stack_maps_);
}

std::shared_ptr<codegen::BaselineCompiledFunction> MultiTierPipeline::find_baseline_compiled(std::string_view name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = baseline_functions_.find(std::string(name));
    if (it != baseline_functions_.end()) {
        return it->second;
    }
    return nullptr;
}

void MultiTierPipeline::clear_baseline_cache() {
    std::lock_guard<std::mutex> lock(mutex_);
    baseline_functions_.clear();
    active_stack_maps_.clear();
    {
        std::lock_guard<std::mutex> c_lock(compiling_mutex_);
        in_progress_compilations_.clear();
        baseline_rejected_.clear();
    }
}

bool MultiTierPipeline::is_baseline_rejected(std::string_view fn_name) const {
    std::lock_guard<std::mutex> lock(compiling_mutex_);
    return baseline_rejected_.count(std::string(fn_name)) != 0;
}

bool MultiTierPipeline::is_tier1_requested(std::string_view fn_name) const {
    std::lock_guard<std::mutex> lock(compiling_mutex_);
    return tier1_requested_.count(std::string(fn_name)) != 0;
}

bool MultiTierPipeline::request_tier1(std::string_view fn_name) {
    std::string key(fn_name);
    // Tier 2 first means an OSR'd loop (multi_tier_pipeline.hpp says why
    // tier 1 waits then). Likewise never demote a function with an active
    // OSR entry back into unoptimized Tier-1 Baseline (which has no OSR).
    if (config_.enable_background_compile && background_compiler().is_queued_or_compiling(fn_name)) return false;
    if (table_ && table_->osr().has_active_entry(fn_name)) return false;
    {
        std::lock_guard<std::mutex> lock(compiling_mutex_);
        if (baseline_rejected_.count(key) || !tier1_requested_.insert(key).second) return false;
    }
    // Below tier-2 work: a function's baseline code is what it runs until
    // its optimized code exists, and a tier-2 compile of a caller links to
    // its stub either way.
    constexpr uint8_t kTier1Priority = 128;
    auto job = [this, key] {
        try {
            compile_and_install_tier1(key);
        } catch (...) {
            // Left in Tier 0; tiering asks again.
        }
        std::lock_guard<std::mutex> lock(compiling_mutex_);
        tier1_requested_.erase(key);
    };
    if (CompilePool::shared().submit(this, kTier1Priority, std::move(job))) return true;
    std::lock_guard<std::mutex> lock(compiling_mutex_);
    tier1_requested_.erase(key);
    return false;
}

void MultiTierPipeline::drain_tier1_requests() {
    if (process_exiting()) return;
    CompilePool::shared().cancel(this);
    CompilePool::shared().wait_owner(this);
    std::lock_guard<std::mutex> lock(compiling_mutex_);
    tier1_requested_.clear();
}

bool MultiTierPipeline::compile_and_install_tier1(std::string_view fn_name, const Function* fn) {
    if (config_.max_tier < TierLevel::Tier1_Baseline) return false;
    // A callee that has never run has no native entry, and the lazy stub
    // code calls it through would trap: every module function the code
    // reaches through a stub (a call, or a func_addr) is compiled first,
    // and so on through their callees. Tarjan's algorithm over that graph
    // finds its call cycles; each is installed as a whole, once every
    // function it reaches is installed, or not at all.
    std::deque<Tier1Node> nodes;
    std::unordered_map<std::string, size_t> by_name;
    std::vector<size_t> dfs;
    std::vector<size_t> scc;
    size_t next_index = 0;

    // Claims left by an exception (or a failed SCC not yet released).
    struct ReleaseClaims {
        MultiTierPipeline& self;
        std::deque<Tier1Node>& nodes;
        ~ReleaseClaims() {
            std::vector<Tier1Node*> left;
            for (auto& n : nodes) {
                if (n.claimed) left.push_back(&n);
            }
            if (!left.empty()) self.release_tier1_claims(left, false);
        }
    } release_claims{*this, nodes};

    auto visit = [&](std::string_view name, const Function* def) -> std::optional<Tier1Link> {
        std::optional<Tier1Link> opened = open_tier1_node(name, def, nodes);
        if (opened) return opened;
        const size_t v = nodes.size() - 1;
        by_name.emplace(nodes[v].name, v);
        nodes[v].index = nodes[v].low = next_index++;
        nodes[v].on_stack = true;
        scc.push_back(v);
        dfs.push_back(v);
        return std::nullopt;
    };

    if (std::optional<Tier1Link> link = visit(fn_name, fn)) return *link == Tier1Link::Ready;

    while (!dfs.empty()) {
        const size_t v = dfs.back();
        if (nodes[v].next_callee < nodes[v].callees.size()) {
            const auto& [sym, def] = nodes[v].callees[nodes[v].next_callee++];
            if (auto it = by_name.find(sym); it != by_name.end()) {
                const Tier1Node& w = nodes[it->second];
                // On the stack: the same call cycle. Otherwise a finished
                // one, installed or failed.
                if (w.on_stack) {
                    nodes[v].low = std::min(nodes[v].low, w.index);
                } else {
                    nodes[v].link = detail::worse(nodes[v].link, w.link);
                    detail::inherit_rejection(nodes[v], w.link, w.name);
                }
                continue;
            }
            const std::string callee = sym;
            if (std::optional<Tier1Link> link = visit(callee, def)) {
                nodes[v].link = detail::worse(nodes[v].link, *link);
                detail::inherit_rejection(nodes[v], *link, callee);
            }
            continue;
        }
        dfs.pop_back();
        if (nodes[v].low == nodes[v].index) {
            // `v` roots a call cycle (or is alone): every function outside
            // it that it reaches is finished.
            std::vector<Tier1Node*> group;
            Tier1Link link = Tier1Link::Ready;
            size_t w;
            do {
                w = scc.back();
                scc.pop_back();
                nodes[w].on_stack = false;
                link = detail::worse(link, nodes[w].link);
                group.push_back(&nodes[w]);
            } while (w != v);
            for (Tier1Node* n : group) n->link = link;
            // The root (last) is the member reached first: the one tiering
            // asked for, for the outermost cycle.
            if (link == Tier1Link::Ready) install_tier1_group(group);
            else release_tier1_claims(group, link == Tier1Link::Rejected);
        }
        if (!dfs.empty()) {
            const size_t u = dfs.back();
            nodes[u].low = std::min(nodes[u].low, nodes[v].low);
            nodes[u].link = detail::worse(nodes[u].link, nodes[v].link);
            detail::inherit_rejection(nodes[u], nodes[v].link, nodes[v].name);
        }
    }
    return nodes.front().link == Tier1Link::Ready;
}

std::optional<detail::Tier1Link> MultiTierPipeline::open_tier1_node(std::string_view name, const Function* fn,
                                                                    std::deque<detail::Tier1Node>& nodes) {
    FunctionHandle* handle = table_->get_or_create(name, fn);
    {
        // Under compiling_mutex_, which an install releases its claims
        // under only after publishing every native entry: a function
        // neither claimed nor published is not compiled anywhere.
        std::lock_guard<std::mutex> lock(compiling_mutex_);
        if (handle->native_entry()) return Tier1Link::Ready;
        if (baseline_rejected_.count(std::string(name))) return Tier1Link::Rejected;
        // Compiling on another thread: what needs it tiers up later.
        if (!in_progress_compilations_.emplace(std::string(name)).second) return Tier1Link::Pending;
    }
    struct InProgressGuard {
        std::mutex& mtx;
        std::unordered_set<std::string>& set;
        std::string name;
        bool handed_off = false;
        ~InProgressGuard() {
            if (handed_off) return;
            std::lock_guard<std::mutex> lock(mtx);
            set.erase(name);
        }
    } guard{compiling_mutex_, in_progress_compilations_, std::string(name)};

    if (tier1_compile_hook_) tier1_compile_hook_(name);

    if (!fn) {
        fn = handle->mir_function();
    }
    if (!fn) {
        const Module* active_mod = tiering().active_module();
        if (active_mod) {
            fn = active_mod->get_function(name);
        }
    }
    if (!fn) {
        return Tier1Link::Pending;
    }

    handle->set_signature(fn->return_type(), fn->param_types());

    auto start = std::chrono::high_resolution_clock::now();
    codegen::BaselineCompiledFunction compiled;
    TierEventScope timed(TierEventKind::Tier1Compile, name);
    try {
        if (tier1_reject_hook_) {
            if (std::string why = tier1_reject_hook_(name); !why.empty()) {
                throw codegen::UnsupportedOperation("tier-1 reject hook", why);
            }
        }
        compiled = baseline_compiler_.compile(*fn, Target::host());
    } catch (const codegen::UnsupportedOperation& e) {
        timed.set_ok(false);
        // The baseline tier does not compile this function (an opcode it
        // rejects, e.g. exceptions or coroutines): it stays in Tier 0 until
        // it is hot enough for Tier 2 (promote_tier0).
        bool fresh = false;
        {
            std::lock_guard<std::mutex> lock(compiling_mutex_);
            fresh = record_rejection_locked(name, e.what());
        }
        if (fresh) note_rejected(name);
        return Tier1Link::Rejected;
    }
    auto end = std::chrono::high_resolution_clock::now();

    Tier1Node node;
    node.name = std::string(name);
    node.handle = handle;
    node.elapsed_us = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
    const Module* mod = fn->parent() ? fn->parent() : tiering().active_module();
    for (const std::string& sym : compiled.lazy_call_symbols()) {
        // Anything else is a host symbol, bound when it is registered.
        const Function* def = mod ? mod->get_function(sym) : nullptr;
        if (!def || !def->has_body()) continue;
        // A lazy body never built has never run in any tier: compiling it
        // now would build (and compile) code that may never run, and so on
        // through its callees. Its stub compiles it on its first call
        // instead, as for a func_addr target, when a Tier-0 bridge can stand
        // in. (One released since it ran is compiled as any other.)
        const TieringFeedback* callee_fb = config_.enable_background_tier1 ? tiering().find_feedback(sym) : nullptr;
        const bool defer_cold_callee =
            (def->is_lazy() &&
             (!def->built_before() ||
              (config_.enable_background_tier1 && (!callee_fb || callee_fb->invocation_count() == 0)))) ||
            (def->is_resume_twin() && config_.enable_background_tier1 &&
             (!callee_fb || callee_fb->invocation_count() == 0)) ||
            (table_ && table_->osr().has_active_entry(sym));
        if (defer_cold_callee && !is_baseline_rejected(sym) && tier0_bridge_supported(*def)) {
            table_->get_or_create(sym, def);
            continue;
        }
        node.callees.emplace_back(sym, def);
    }
    // A function whose address the code takes is compiled when first
    // called through it (compile_tier1_on_demand), not now: code may take
    // many addresses it never calls. One the baseline tier rejects is
    // called through a native-to-Tier-0 bridge; code taking the address of
    // one that has no bridge either is rejected too, since its pointer
    // could only trap.
    for (const std::string& sym : compiled.lazy_addr_symbols()) {
        const Function* def = mod ? mod->get_function(sym) : nullptr;
        if (!def || !def->has_body()) continue;
        // The stub finds it (and its MIR) through its handle.
        if (table_->get_or_create(sym, def)->native_entry()) continue;
        // The bridge first: it reads only the signature, where the prescan
        // reads (and so builds) the body.
        std::string no_bridge;
        if (!tier0_bridge_supported(*def, &no_bridge) &&
            (is_baseline_rejected(sym) || !baseline_compiler_.passes_prescan(*def, Target::host()))) {
            node.link = Tier1Link::Rejected;
            if (node.rejected_why.empty()) {
                node.rejected_why = "takes the address of '" + sym +
                                    "', which tier 1 rejects and no Tier-0 bridge can call (" + no_bridge + ")";
            }
        }
    }
    node.code = std::make_shared<codegen::BaselineCompiledFunction>(std::move(compiled));
    nodes.push_back(std::move(node));
    guard.handed_off = true;
    return std::nullopt;
}

void* MultiTierPipeline::compile_tier1_on_demand(std::string_view name) {
    FunctionHandle* handle = table_->find(name);
    if (!handle) return nullptr;
    // Nothing of the program is compiled: the call runs it in Tier 0.
    if (config_.max_tier < TierLevel::Tier1_Baseline) return tier0_bridge(name);
    // Tier 0 until the function is warm (TieringConfig::
    // native_call_requests_tier1): its invocation count asks for tier 1.
    if ((!config_.native_call_requests_tier1 || (table_ && table_->osr().has_active_entry(name))) &&
        !handle->native_entry()) {
        const Function* fn = handle->mir_function();
        if (fn && tier0_bridge_supported(*fn)) {
            if (void* bridge = tier0_bridge(name)) return bridge;
        }
    }
    // In the background: this call and the ones after it run in Tier 0
    // through the bridge until the worker installs the code, which points
    // the stub at it (install_tier1_group). The stub keeps whichever of the
    // two reaches it first, so an install that wins is never overwritten.
    if (config_.enable_background_tier1 && !handle->native_entry()) {
        const Function* fn = handle->mir_function();
        if (fn && !is_baseline_rejected(name) && tier0_bridge_supported(*fn)) {
            request_tier1(name);
            if (void* bridge = tier0_bridge(name)) return bridge;
        }
    }
    for (;;) {
        if (void* entry = handle->native_entry()) return entry;
        if (compile_and_install_tier1(name)) continue;
        // The baseline tier rejects it (or a function it calls): the call
        // runs it in Tier 0.
        if (is_baseline_rejected(name)) return tier0_bridge(name);
        // It, or a function it calls, is being compiled on another thread,
        // which publishes it or gives it up without waiting on this one.
        std::this_thread::yield();
    }
}

void MultiTierPipeline::install_tier1_group(const std::vector<detail::Tier1Node*>& group) {
    // The group's code calls within the group through lazy stubs. Every
    // member's maps are registered and every stub filled before any member
    // becomes reachable through its handle, so no call can reach a stub of
    // a member not yet installed.
    std::vector<void*> osr_bridges(group.size(), nullptr);
    for (size_t i = 0; i < group.size(); ++i) {
        const Tier1Node* d = group[i];
        if (d->handle->tier() != TierLevel::Tier2_Optimized && table_ && table_->osr().has_active_entry(d->name)) {
            const Function* fn = d->handle->mir_function();
            if (fn && tier0_bridge_supported(*fn)) osr_bridges[i] = tier0_bridge(d->name);
        }
        if (!osr_bridges[i]) register_baseline_compiled(d->code);
    }
    for (size_t i = 0; i < group.size(); ++i) {
        if (osr_bridges[i]) continue;
        const Tier1Node* d = group[i];
        const Function* fn = d->handle->mir_function();
        const DebugContext* debug = fn && fn->parent() ? &fn->parent()->debug_context() : nullptr;
        notify_code_installed({d->name, TierLevel::Tier1_Baseline, d->code->entry_point(), d->code->code_size(),
                               &d->code->line_table(), debug});
    }
    for (size_t i = 0; i < group.size(); ++i) {
        const Tier1Node* d = group[i];
        void* entry = d->handle->tier() == TierLevel::Tier2_Optimized ? d->handle->native_entry() : osr_bridges[i];
        baseline_compiler_.lazy_symbols()->define(d->name, entry ? entry : d->code->entry_point());
    }
    if (tier1_install_hook_) {
        for (size_t i = 0; i < group.size(); ++i) {
            if (!osr_bridges[i]) tier1_install_hook_(group[i]->name);
        }
    }
    for (size_t i = 0; i < group.size(); ++i) {
        if (osr_bridges[i]) continue;
        const Tier1Node* d = group[i];
        if (d->handle->publish_baseline(d->code)) {
            tiering().get_feedback(d->name).set_tier(TierLevel::Tier1_Baseline);
            if (d->handle->tier() == TierLevel::Tier2_Optimized) {
                baseline_compiler_.lazy_symbols()->define(d->name, d->handle->native_entry());
            }
        } else if (void* entry = d->handle->native_entry()) {
            baseline_compiler_.lazy_symbols()->define(d->name, entry);
        }
        stats_.tier1_compilations.fetch_add(1, std::memory_order_relaxed);
        stats_.total_tier1_compile_time_us.fetch_add(d->elapsed_us, std::memory_order_relaxed);
    }
    // Only now, with every entry published: until then another thread's
    // tier-up that needs a member finds it in progress and waits, rather
    // than installing code whose stub to it cannot resolve yet.
    std::lock_guard<std::mutex> lock(compiling_mutex_);
    for (Tier1Node* d : group) {
        in_progress_compilations_.erase(d->name);
        d->claimed = false;
    }
}

void MultiTierPipeline::release_tier1_claims(const std::vector<detail::Tier1Node*>& group, bool rejected) {
    // Left in Tier 0: compiled again when next asked for, unless something
    // it needs was rejected, which it then is too, since its code could
    // not call that.
    std::string cycle_why;
    if (rejected) {
        for (const Tier1Node* d : group) {
            if (d->rejected_why.empty()) continue;
            cycle_why = "is in a call cycle with '" + d->name + "', which " + d->rejected_why;
            break;
        }
    }
    std::vector<std::string> fresh;
    {
        std::lock_guard<std::mutex> lock(compiling_mutex_);
        for (Tier1Node* d : group) {
            if (rejected && record_rejection_locked(d->name, d->rejected_why.empty() ? cycle_why : d->rejected_why)) {
                fresh.push_back(d->name);
            }
            in_progress_compilations_.erase(d->name);
            d->claimed = false;
        }
    }
    for (const std::string& name : fresh) note_rejected(name);
}

bool MultiTierPipeline::enqueue_tier2(
    std::string_view fn_name,
    const Module* mod,
    FunctionHandle* handle,
    CompilePriority priority
) {
    if (config_.max_tier < TierLevel::Tier2_Optimized) return false;
    if (!handle) {
        handle = table_->get_or_create(fn_name);
    }
    if (!handle) return false;
    const Module* target_mod = mod ? mod : tiering().tier2_source_module(handle);
    if (!target_mod) return false;

    bool enqueued = background_compiler().enqueue(
        fn_name,
        *target_mod,
        handle,
        priority,
        TierLevel::Tier2_Optimized
    );

    if (enqueued) {
        stats_.tier2_compilations.fetch_add(1, std::memory_order_relaxed);
    }
    return enqueued;
}

bool MultiTierPipeline::compile_tier2_now(std::string_view fn_name, FunctionHandle* handle) {
    if (config_.max_tier < TierLevel::Tier2_Optimized) return false;
    if (!handle) handle = table_->find(fn_name);
    if (!handle || !BackgroundCompiler::tier2_candidate(*handle)) return false;
    const Module* mod = tiering().tier2_source_module(handle);
    if (!mod) return false;
    const std::string key(fn_name);
    {
        std::lock_guard<std::mutex> lock(compiling_mutex_);
        if (!tier2_in_progress_.insert(key).second) return false;
    }
    struct Release {
        MultiTierPipeline& p;
        const std::string& key;
        ~Release() {
            std::lock_guard<std::mutex> lock(p.compiling_mutex_);
            p.tier2_in_progress_.erase(key);
        }
    } release{*this, key};
    // Called from the tier-1 invocation hook, inside native code: nothing
    // may be thrown through it. install_tier2 reports compile errors as a
    // result; anything else (a failed clone) rejects the function too.
    CodeInstallResult res;
    try {
        CodeInstaller installer(*table_);
        res = installer.install_tier2(*handle, *mod, fn_name);
    } catch (const std::exception&) {
        handle->mark_tier2_rejected();
        return false;
    }
    if (res.success) stats_.tier2_compilations.fetch_add(1, std::memory_order_relaxed);
    return res.success;
}

void MultiTierPipeline::on_invocation(std::string_view fn_name) {
    auto* handle = table_->find(fn_name);
    if (handle) {
        handle->record_call();
    }
    tier_invocation(tiering().get_feedback(fn_name), fn_name, handle);
}

void MultiTierPipeline::on_invocation(TieringFeedback& fb) {
    tier_invocation(fb, fb.function_name(), nullptr);
}

void MultiTierPipeline::tier_invocation(TieringFeedback& fb, std::string_view fn_name, FunctionHandle* handle) {
    TierLevel tier = fb.current_tier();
    uint64_t count = fb.record_invocation();

    if (tier == TierLevel::Tier0_Interpreter) {
        stats_.tier0_invocations.fetch_add(1, std::memory_order_relaxed);
        if (count >= config_.invocation_tier1_threshold && !fb.is_bailout_set()) {
            if (config_.enable_background_tier1) request_tier1(fn_name);
            else compile_and_install_tier1(fn_name);
        }
    } else if (tier == TierLevel::Tier1_Baseline) {
        stats_.tier1_invocations.fetch_add(1, std::memory_order_relaxed);
        if (count >= config_.invocation_tier2_threshold) promote_tier1(fb, fn_name, handle);
    } else if (tier == TierLevel::Tier2_Optimized) {
        stats_.tier2_invocations.fetch_add(1, std::memory_order_relaxed);
    }
}

void MultiTierPipeline::promote_tier1(TieringFeedback& fb, std::string_view fn_name, FunctionHandle* handle) {
    if (fb.is_bailout_set() || config_.max_tier < TierLevel::Tier2_Optimized) return;
    if (config_.enable_background_compile || tiering().is_background_compile_enabled()) {
        enqueue_tier2(fn_name, nullptr, handle);
    } else {
        compile_tier2_now(fn_name, handle);
    }
}

void MultiTierPipeline::on_tier1_backedges(TieringFeedback& fb) {
    if (fb.current_tier() != TierLevel::Tier1_Baseline) return;
    promote_tier1(fb, fb.function_name(), nullptr);
}

RuntimeValue MultiTierPipeline::execute(
    Module& mod,
    std::string_view entry_fn,
    const std::vector<RuntimeValue>& args
) {
    ProgramScope program_scope(*table_);
    bool prepared = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        prepared = prepared_module_ == &mod && prepared_function_count_ == mod.function_count();
    }
    if (!prepared) {
        // Every tier runs coroutine bodies lowered; a producer need not
        // lower them itself.
        lower_coroutines(mod);
        for (const auto* fn : mod.functions()) {
            if (fn) {
                table_->get_or_create(fn->name(), fn);
            }
        }
        std::lock_guard<std::mutex> lock(mutex_);
        prepared_module_ = &mod;
        prepared_function_count_ = mod.function_count();
    }
    tiering().set_active_module(&mod);

    auto* fn = mod.get_function(entry_fn);
    if (!fn) {
        throw std::runtime_error("MultiTierPipeline::execute: function '" + std::string(entry_fn) + "' not found");
    }

    auto* handle = table_->get_or_create(entry_fn, fn);
    RuntimeValue result;

    if (config_.use_fast_interpreter()) {
        bool ran = false;
        bool expected = false;
        if (fast_interp_busy_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
            struct Release {
                std::atomic<bool>& busy;
                ~Release() { busy.store(false, std::memory_order_release); }
            } release{fast_interp_busy_};
            FastInterpreter& fast_interp = persistent_fast_interpreter(mod);
            // The kept interpreter's frames are roots of the heap it was
            // built on: a shared heap belongs to the thread that built it,
            // and any other thread runs in an interpreter of its own, on its
            // current heap or a private one.
            const gc::Heap* here = gc::Heap::current();
            if (here == &fast_interp.heap() || (!here && fast_interp.owns_heap())) {
                // Each execute starts with a fresh TLS block, as a new
                // interpreter would.
                fast_interp.set_tls_block(0);
                result = handle->call(fast_interp, args);
                ran = true;
            }
        }
        if (!ran) {
            // Re-entrant or concurrent execute, or one on another heap's
            // thread: the kept interpreter is not this call's, so it gets
            // its own, on the calling thread's heap.
            FastInterpreter fast_interp;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                setup_fast_interpreter(fast_interp, mod);
            }
            result = handle->call(fast_interp, args);
        }
    } else {
        Interpreter interp;
        interp.set_dispatch_table(table_);
        install_host_symbols(interp);
        result = handle->call(interp, args);
    }
    // Background compiles still running finish on their own and install
    // their code as they do (the background compiler starts its workers on
    // the first one queued): the program's later calls, a host's callbacks
    // into it, pick the code up.
    return result;
}

void MultiTierPipeline::setup_fast_interpreter(FastInterpreter& interp, Module& mod) {
    interp.set_dispatch_table(table_);
    interp.set_module(&mod);
    install_host_symbols(interp);
    // One shared snapshot rather than a copy per interpreter: a host
    // registers thousands, and native code entering Tier 0 from outside an
    // interpreter sets one up per call (run_fresh_tier0).
    interp.set_shared_external_symbols(shared_symbols_locked());
    for (const auto& [name, fn_ptr] : external_functions_) {
        interp.register_external_function(name, fn_ptr);
    }
}

FastInterpreter& MultiTierPipeline::persistent_fast_interpreter(Module& mod) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!fast_interp_ || fast_interp_module_ != &mod || fast_interp_symbols_gen_ != symbols_gen_) {
        fast_interp_.reset();
        auto interp = std::make_unique<FastInterpreter>();
        setup_fast_interpreter(*interp, mod);
        fast_interp_ = std::move(interp);
        fast_interp_module_ = &mod;
        fast_interp_symbols_gen_ = symbols_gen_;
    }
    return *fast_interp_;
}

MultiTierStats MultiTierPipeline::stats() const {
    return stats_;
}

void MultiTierPipeline::reset_stats() {
    stats_ = MultiTierStats{};
}

void MultiTierPipeline::dump_stats(std::ostream& os) const {
    MultiTierStats s = stats();
    uint64_t t0_invs = s.tier0_invocations.load(std::memory_order_relaxed);
    uint64_t t1_comps = s.tier1_compilations.load(std::memory_order_relaxed);
    uint64_t t1_invs = s.tier1_invocations.load(std::memory_order_relaxed);
    uint64_t t1_time = s.total_tier1_compile_time_us.load(std::memory_order_relaxed);
    uint64_t t2_comps = s.tier2_compilations.load(std::memory_order_relaxed);
    uint64_t t2_invs = s.tier2_invocations.load(std::memory_order_relaxed);

    os << "=== Multi-Tier Execution Pipeline Statistics ===\n";
    os << "  Tier 0 (" << to_string(config_.tier0_interpreter) << ") Invocations: " << t0_invs << "\n";
    os << "  Tier 1 (Baseline JIT) Compilations: " << t1_comps << "\n";
    os << "  Tier 1 (Baseline JIT) Invocations:   " << t1_invs << "\n";
    if (t1_comps > 0) {
        double avg_us = static_cast<double>(t1_time) / static_cast<double>(t1_comps);
        double fns_per_sec = (avg_us > 0.0) ? (1000000.0 / avg_us) : 0.0;
        os << "  Tier 1 Total Compile Time:          " << t1_time << " us ("
           << std::fixed << std::setprecision(2) << avg_us << " us/fn, ~"
           << static_cast<uint64_t>(fns_per_sec) << " fns/sec)\n";
    }
    os << "  Tier 2 (Optimized JIT) Compilations: " << t2_comps << "\n";
    os << "  Tier 2 (Optimized JIT) Invocations:  " << t2_invs << "\n";
    os << "  Tier 1 Rejections:                   " << s.tier1_rejections.load(std::memory_order_relaxed) << "\n";
    os << "  Tier 0 -> Tier 2 Promotions:         " << s.tier0_promotions.load(std::memory_order_relaxed) << "\n";
    for (const BaselineRejection& r : baseline_rejections()) {
        os << "    rejected by tier 1: " << r.name << ": " << r.reason << "\n";
    }
    os << "=================================================\n";
    tiering().dump_stats(os);
}

} // namespace brass::runtime
