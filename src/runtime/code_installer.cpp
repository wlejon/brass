#include <brass/runtime/code_installer.hpp>
#include <brass/codegen/jit_exec.hpp>
#include <brass/codegen/baseline_jit.hpp>
#include <brass/gc/runtime_gc.hpp>
#include <brass/gc/fiber.hpp>
#include <brass/mir/loop_opt.hpp>
#include <brass/mir/pass_catalog.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/runtime/host_symbols.hpp>
#include <brass/runtime/type_feedback.hpp>
#include <brass/runtime/multi_tier_pipeline.hpp>
#include <brass/runtime/deopt.hpp>
#include <brass/runtime/osr_coordinator.hpp>
#include <brass/runtime/coroutine.hpp>
#include <brass/runtime/tier_timeline.hpp>
#include "tier2_link.hpp"
#include <brass/core/phase_times.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <unordered_set>

namespace brass::runtime {

std::unique_ptr<Module> clone_for_tier2(FunctionDispatchTable& table, const Module& module, std::string_view fn_name) {
    // In a program whose pipeline runs it, the function alone: the rest of
    // the program links through its stubs (link_declared_functions), so a
    // tier-up costs one function's compile, not the program's. Without one
    // there are no stubs to link to, and the whole module is compiled.
    if (!table.pipeline().is_initialized()) return clone_module(module);
    // The call targets its type feedback names, with bodies, for
    // speculative inlining.
    auto copy = clone_function_module(module, fn_name, detail::speculated_call_targets(table, fn_name),
                                      detail::uninlinable_callees(table));
    if (!copy) return copy;
    // Each program function it names links to its handle's stub.
    detail::bind_declared_handles(table, *copy, module);
    return copy;
}

// ============================================================================
// FunctionDispatchTable Implementation
// ============================================================================

namespace {
// Lets ~Module skip the table when it was never built or is already gone
// (a static Module can outlive the function-local static table).
std::atomic<bool> g_dispatch_table_alive{false};

// The live owned tables, for ~Module's check. Never freed: modules destroyed
// during static destruction still consult it.
struct OwnedTables {
    std::mutex mutex;
    std::vector<FunctionDispatchTable*> tables;
};
OwnedTables& owned_tables() {
    static OwnedTables* t = new OwnedTables();
    return *t;
}
} // namespace

FunctionDispatchTable::FunctionDispatchTable()
    : tiering_(std::make_unique<TieringRegistry>(*this)),
      pipeline_(std::make_unique<MultiTierPipeline>(*this)),
      osr_(std::make_unique<OsrCoordinator>(*tiering_)) {
    auto& reg = owned_tables();
    std::lock_guard<std::mutex> lock(reg.mutex);
    reg.tables.push_back(this);
}

FunctionDispatchTable::FunctionDispatchTable(DefaultTag) : is_default_(true) {}

FunctionDispatchTable& FunctionDispatchTable::instance() {
    static FunctionDispatchTable table{DefaultTag{}};
    g_dispatch_table_alive.store(true, std::memory_order_release);
    return table;
}

TieringRegistry& FunctionDispatchTable::tiering() const noexcept {
    return tiering_ ? *tiering_ : TieringRegistry::instance();
}

MultiTierPipeline& FunctionDispatchTable::pipeline() const noexcept {
    return pipeline_ ? *pipeline_ : MultiTierPipeline::instance();
}

OsrCoordinator& FunctionDispatchTable::osr() const noexcept {
    return osr_ ? *osr_ : OsrCoordinator::instance();
}

namespace {
thread_local FunctionDispatchTable* t_current_program = nullptr;
// Per stack (gc::StackLocal), nested by ProgramScope on one stack; a fiber
// starts in the program current where it was first resumed.
[[maybe_unused]] const int k_current_program_local = gc::register_stack_local(gc::StackLocal{
    [](void** slot) { *slot = t_current_program; },
    [](void** slot, bool fresh) {
        if (!fresh) t_current_program = static_cast<FunctionDispatchTable*>(*slot);
        *slot = nullptr;
    },
    nullptr});
} // namespace

FunctionDispatchTable& current_program() noexcept {
    return t_current_program ? *t_current_program : FunctionDispatchTable::instance();
}

ProgramScope::ProgramScope(FunctionDispatchTable& table) noexcept : prev_(t_current_program) {
    t_current_program = &table;
}

ProgramScope::~ProgramScope() {
    t_current_program = prev_;
}

TieringRegistry& tiering_of(FunctionDispatchTable* table) noexcept {
    return table ? table->tiering() : TieringRegistry::instance();
}

FunctionDispatchTable::~FunctionDispatchTable() {
    // Coroutine frames of this program's bodies resume in Tier 0 from now on.
    forget_coro_body_program(this);
    if (is_default_) {
        g_dispatch_table_alive.store(false, std::memory_order_release);
        return;
    }
    {
        auto& reg = owned_tables();
        std::lock_guard<std::mutex> lock(reg.mutex);
        auto& v = reg.tables;
        v.erase(std::remove(v.begin(), v.end(), this), v.end());
    }
    // Stop compiling for this program while its handles are still live (an
    // in-flight tier-2 compile installs into them and publishes its stack
    // maps here; queued ones are dropped), then drop its stack maps and
    // baseline code. Its OSR compiles stop first: they install the same way.
    osr_->release_program();
    pipeline_->release_program();
    // Release this program's code and deopt resumers, and make every
    // interpreter's cached handle pointer stale before the memory goes.
    std::lock_guard<std::shared_mutex> lock(mutex_);
    for (auto& [_, handle] : handles_) {
        if (handle) handle->retire();
    }
    handles_.clear();
    retired_.clear();
    bump_registry_generation();
}

std::string FunctionDispatchTable::handle_into(const Module& mod) const {
    const auto& fns = mod.functions();
    if (fns.empty()) return {};
    std::unordered_set<const Function*> dying(fns.begin(), fns.end());
    std::shared_lock<std::shared_mutex> lock(mutex_);
    for (const auto& [name, handle] : handles_) {
        if (handle && dying.count(handle->mir_function()) != 0) return name;
    }
    return {};
}

void FunctionDispatchTable::forget_module(const Module& mod) {
    if (!is_default_) {
        throw std::logic_error("FunctionDispatchTable::forget_module: only the default program detaches "
                               "modules; an owned table must be destroyed before its modules");
    }
    const auto& fns = mod.functions();
    if (fns.empty()) return;
    std::unordered_set<const Function*> dying(fns.begin(), fns.end());
    std::lock_guard<std::shared_mutex> lock(mutex_);
    bool changed = false;
    for (auto& [_, handle] : handles_) {
        if (!handle) continue;
        handle->forget_deopt_functions(dying);
        if (dying.count(handle->mir_function()) != 0) {
            handle->detach_mir_function();
            changed = true;
        }
    }
    if (changed) bump_registry_generation();
}

void FunctionDispatchTable::forget_deopt_functions(const Module& mod) {
    const auto& fns = mod.functions();
    if (fns.empty()) return;
    std::unordered_set<const Function*> dying(fns.begin(), fns.end());
    // Each handle's deopt entries are under its own lock; the map itself is
    // only read, so running code keeps resolving handles meanwhile.
    std::shared_lock<std::shared_mutex> lock(mutex_);
    for (auto& [_, handle] : handles_) {
        if (handle) handle->forget_deopt_functions(dying);
    }
}

void FunctionDispatchTable::retire_locked(std::unique_ptr<FunctionHandle> handle) {
    if (!handle) return;
    handle->retire();
    retired_.push_back(std::move(handle));
}

void forget_module(const Module& mod) noexcept {
    std::string routed;
    // Coroutine descriptors forget the module's bodies (their frames can no
    // longer resume; the descriptors stay, so the frames stay traceable).
    for (const Function* fn : mod.functions()) forget_coro_body_function(fn);
    // No handle was ever bound to one of the module's functions nor holds
    // code that deoptimizes into one (a compile's private copy): there is
    // nothing in any table's handles to detach, forget or report.
    const bool referenced = std::any_of(mod.functions().begin(), mod.functions().end(),
                                        [](const Function* f) { return f && f->dispatch_referenced(); });
    try {
        if (referenced && g_dispatch_table_alive.load(std::memory_order_acquire)) {
            FunctionDispatchTable::instance().forget_module(mod);
        }
        TieringRegistry::forget_module(&mod);
        MultiTierPipeline::forget_module(&mod);
        auto& reg = owned_tables();
        std::lock_guard<std::mutex> lock(reg.mutex);
        for (FunctionDispatchTable* t : reg.tables) {
            // A program may name `mod` as its active module or keep a
            // Tier-0 interpreter on it without routing a handle into it.
            t->tiering().forget(&mod);
            t->pipeline().forget(&mod);
            // Tier-2 code a handle was rebound away from may still deopt:
            // it must not resume in a dead Function.
            if (!referenced) continue;
            t->forget_deopt_functions(mod);
            if (routed.empty()) routed = t->handle_into(mod);
        }
    } catch (...) {
        // Allocation failure while building the lookup set: leaving a stale
        // pointer behind beats throwing out of a destructor.
    }
    if (!routed.empty()) {
        std::fprintf(stderr,
                     "brass: fatal: module '%s' destroyed while a live dispatch table still routes '%s' "
                     "to it; destroy the table before its modules\n",
                     std::string(mod.name()).c_str(), routed.c_str());
        std::fflush(stderr);
        std::abort();
    }
}

FunctionHandle* FunctionDispatchTable::get_or_create(std::string_view name, const Function* fn) {
    FunctionHandle* ptr = nullptr;
    bool retired_code = false;
    {
        // The common case, an existing handle already bound to `fn`, needs
        // only the shared lock.
        std::shared_lock<std::shared_mutex> lock(mutex_);
        auto it = handles_.find(name);
        if (it != handles_.end() && (!fn || it->second->mir_function() == fn)) return it->second.get();
    }
    {
        std::lock_guard<std::shared_mutex> lock(mutex_);
        auto it = handles_.find(name);
        if (it != handles_.end()) {
            FunctionHandle& h = *it->second;
            if (fn && h.mir_function() != fn) {
                // A handle is keyed by name, so another function of that
                // name (a second module, or a module that replaced a
                // destroyed one) takes it over. Code compiled from the
                // function it was bound to is not this one's: retire it.
                // A handle never bound (a host installed code by name
                // first) keeps its code.
                if (h.mir_function() || h.mir_detached()) {
                    retired_code = h.rebind_mir_function(fn);
                } else {
                    h.set_mir_function(fn);
                }
                bump_registry_generation();
            }
            ptr = &h;
        } else {
            auto handle = std::make_unique<FunctionHandle>(name, fn);
            ptr = handle.get();
            handles_.emplace(std::string(name), std::move(handle));
            bump_registry_generation();
        }
    }
    // The lazy stub, the program's pointer to the function, still jumps to
    // the retired code: re-arm it so it compiles `fn` on its next call.
    if (retired_code) {
        const auto& lazy = pipeline().baseline_compiler().lazy_symbols();
        if (lazy && lazy->resolved_target(name)) lazy->define(name, nullptr);
    }
    return ptr;
}

FunctionHandle* FunctionDispatchTable::find(std::string_view name) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    auto it = handles_.find(name);
    if (it != handles_.end()) {
        return it->second.get();
    }
    return nullptr;
}

bool FunctionDispatchTable::has(std::string_view name) const {
    return find(name) != nullptr;
}

void FunctionDispatchTable::register_handle(std::unique_ptr<FunctionHandle> handle) {
    if (!handle) return;
    std::string key(handle->name());
    std::lock_guard<std::shared_mutex> lock(mutex_);
    auto& slot = handles_[key];
    retire_locked(std::move(slot));
    slot = std::move(handle);
    bump_registry_generation();
}

void FunctionDispatchTable::clear() {
    std::lock_guard<std::shared_mutex> lock(mutex_);
    for (auto& [_, handle] : handles_) retire_locked(std::move(handle));
    handles_.clear();
    // The reverse table names functions of the program just cleared: a
    // stale address would map back to a same-named function of the next
    // one. Lazy stubs re-register on every func_addr, tier-2 code on
    // install, so the live program's addresses come back as it runs.
    std::lock_guard<std::shared_mutex> addr_lock(code_addresses_mutex_);
    code_addresses_.clear();
    bump_registry_generation();
}

void FunctionDispatchTable::register_code_address(const void* addr, std::string_view name) {
    if (!addr) return;
    {
        std::shared_lock<std::shared_mutex> lock(code_addresses_mutex_);
        auto it = code_addresses_.find(addr);
        if (it != code_addresses_.end() && it->second == name) return;
    }
    std::lock_guard<std::shared_mutex> lock(code_addresses_mutex_);
    code_addresses_[addr] = std::string(name);
}

std::string FunctionDispatchTable::function_name_at(const void* addr) const {
    std::shared_lock<std::shared_mutex> lock(code_addresses_mutex_);
    auto it = code_addresses_.find(addr);
    return it != code_addresses_.end() ? it->second : std::string();
}

size_t FunctionDispatchTable::size() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return handles_.size();
}

std::vector<FunctionHandle*> FunctionDispatchTable::all_handles() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    std::vector<FunctionHandle*> result;
    result.reserve(handles_.size());
    for (const auto& [_, handle] : handles_) {
        result.push_back(handle.get());
    }
    return result;
}

// ============================================================================
// CodeInstaller Implementation
// ============================================================================

CodeInstaller::CodeInstaller(const Target& target)
    : target_(target), table_(&FunctionDispatchTable::instance()) {}

CodeInstaller::CodeInstaller(FunctionDispatchTable& table, const Target& target)
    : target_(target), table_(&table) {}

void CodeInstaller::register_external_symbol(std::string_view name, void* address) {
    std::lock_guard<std::mutex> lock(symbols_mutex_);
    external_symbols_[std::string(name)] = address;
}

// Points `handle`'s lazy stub at the tier-2 code just published for it. The
// stub is how everything but a direct Tier-0 dispatch reaches a program
// function: a function object's code pointer, a tier-2 caller's link, and a
// tier-1 caller's call. Tier-1 install fills it with the baseline entry;
// left there, every caller but the interpreter kept running the tier-1 code
// after the optimized code was installed. A stub not yet resolved resolves
// to the handle's entry on its first call, and is left alone. Invalidation
// re-arms the stub (tier_deopt.cpp); if it has already dropped this code
// again, the stub is re-armed here too rather than left on dropped code.
static void retarget_lazy_stub(FunctionDispatchTable& table, FunctionHandle& handle, void* entry) {
    MultiTierPipeline& pipeline = table.pipeline();
    if (!pipeline.is_initialized()) return;
    const auto& lazy = pipeline.baseline_compiler().lazy_symbols();
    if (!lazy || !lazy->resolved_target(handle.name())) return;
    lazy->define(handle.name(), entry);
    if (handle.native_entry() != entry) lazy->define(handle.name(), nullptr);
}

static CodeInstallResult foreign_target(const FunctionHandle& handle, std::string_view fn_name,
                                        const Module& module) {
    return {false, nullptr,
            "handle '" + std::string(handle.name()) + "' is not bound to function '" + std::string(fn_name) +
                "' of the module compiled for it ('" + std::string(module.name()) + "')",
            0};
}

CodeInstallResult CodeInstaller::install_tier2(
    FunctionHandle& handle,
    const Module& module,
    std::string_view fn_name
) {
    auto mod_copy = clone_for_tier2(*table_, module, fn_name);
    if (!mod_copy) {
        return {false, nullptr, "Function '" + std::string(fn_name) + "' not found in module", 0};
    }
    Tier2Bindings bindings = capture_tier2_bindings(handle, *mod_copy, fn_name, &module);
    if (bindings.target_foreign) return foreign_target(handle, fn_name, module);
    return install_tier2(handle, std::move(mod_copy), fn_name, bindings);
}

CodeInstallResult CodeInstaller::install_tier2(
    FunctionHandle& handle,
    std::unique_ptr<Module> module,
    std::string_view fn_name
) {
    if (!module) {
        return {false, nullptr, "Module is null", 0};
    }
    Tier2Bindings bindings = capture_tier2_bindings(handle, *module, fn_name, nullptr);
    return install_tier2(handle, std::move(module), fn_name, bindings);
}

Tier2Bindings CodeInstaller::capture_tier2_bindings(const FunctionHandle& handle, const Module& module,
                                                     std::string_view fn_name, const Module* source) const {
    Tier2Bindings b;
    b.target = handle.mir_function();
    if (const Function* t = b.target) {
        const Module* owner = t->parent();
        b.target_foreign = source ? t != source->get_function(fn_name)
                                  : t->name() != fn_name || !owner || owner->name() != module.name();    }
    for (const Function* fn : module.functions()) {
        if (!fn || fn->name() == fn_name) continue;
        const FunctionHandle* other = table_->find(fn->name());
        if (!other) continue;
        const Function* other_fn = other->mir_function();
        if (source && other_fn != source->get_function(fn->name())) continue;
        b.siblings.emplace(std::string(fn->name()), other_fn);
    }
    return b;
}

CodeInstallResult CodeInstaller::install_tier2(
    FunctionHandle& handle,
    std::unique_ptr<Module> module,
    std::string_view fn_name,
    const Tier2Bindings& bindings,
    const std::vector<std::pair<std::string, void*>>& extra_symbols,
    std::shared_ptr<void> resource_owner,
    bool self_contained_resumes,
    const std::atomic<bool>* cancel_flag
) {
    const auto cancelled = [&] { return cancel_flag && cancel_flag->load(std::memory_order_acquire); };
    if (cancelled()) {
        return {false, nullptr, "cancelled", 0};
    }
    if (!module) {
        return {false, nullptr, "Module is null", 0};
    }

    // The Function the handle was bound to when the module was cloned: the
    // code is validated against it, its frames deoptimize into it, and it is
    // published only if the handle is still bound to it when compilation
    // finishes.
    const Function* bound = bindings.target;
    TierEventScope timed(TierEventKind::Tier2Compile, fn_name);
    PhaseTimeSubject timing_subject(fn_name);
    timed.set_ok(false);

    // Compile errors are results, never exceptions: a background worker
    // and the invocation hook in native code both call this. A rejected
    // Function is not tried again by automatic tier-up (a handle rebound
    // since stays eligible).
    auto reject = [&](std::string msg) {
        handle.mark_tier2_rejected(bound);
        return CodeInstallResult{false, nullptr, std::move(msg), 0};
    };

    Function* target_fn = module->get_function(fn_name);
    if (!target_fn) {
        return {false, nullptr, "Function '" + std::string(fn_name) + "' not found in module", 0};
    }
    // Bound to another module's Function: never compiled for it, nor held
    // against it.
    if (bindings.target_foreign) return foreign_target(handle, fn_name, *module);
    // Rebound while the task was queued: the code could never be published.
    if (handle.mir_function() != bound) {
        return {false, nullptr,
                "handle '" + std::string(handle.name()) + "' was rebound before Tier-2 compilation started", 0};
    }

    std::shared_ptr<codegen::JitExecutionEngine> jit;
    try {
    // 1. Run full Tier-2 optimization passes
    if (std::string errors;
        !detail::run_tier2_optimization_pipeline(*module, *table_, fn_name, errors,
                                                 /*allow_spec_devirt=*/!self_contained_resumes, cancel_flag)) {
        // Stopped, not refused: it may be compiled another time.
        if (cancelled()) return {false, nullptr, "cancelled", 0};
        return reject("Tier-2 optimization pipeline failed or invalidated module: " + errors);
    }
    if (cancelled()) return {false, nullptr, "cancelled", 0};

    // Every guard of the optimized code must have somewhere to deoptimize
    // to in the function the lower tiers run (unless the module carries its
    // own self-contained resume twins).
    if (!self_contained_resumes) {
        std::string why;
        if (!deopt_targets_valid(*target_fn, bound, why)) {
            return reject("Tier-2 code for '" + std::string(fn_name) + "' cannot deoptimize: " + why);
        }
        // So must every other body of the copy: the target may call its
        // own copy of a sibling directly, and a guard failing there needs a
        // Tier-0 Function to resume in (as OSR copies require).
        for (const Function* fn : module->functions()) {
            if (!fn || fn == target_fn || fn->block_count() == 0) continue;
            auto recorded = bindings.siblings.find(std::string(fn->name()));
            const Function* tier0 = recorded != bindings.siblings.end() ? recorded->second : nullptr;
            if (!deopt_targets_valid(*fn, tier0, why)) {
                return reject("Tier-2 code for '" + std::string(fn_name) + "' carries '" +
                              std::string(fn->name()) + "', which cannot deoptimize: " + why);
            }
        }
    }

    // 2. Machine code generation and relocation
    // The runtime's, the host's and the program's symbols, then any given
    // this installer.
    jit = detail::make_tier2_engine(*table_, target_);
    if (self_contained_resumes) jit->set_lower_tier_resumes(false);
    {
        std::lock_guard<std::mutex> lock(symbols_mutex_);
        for (const auto& [name, addr] : external_symbols_) jit->register_external_symbol(name, addr);
    }
    for (const auto& [name, addr] : extra_symbols) jit->register_external_symbol(name, addr);

    // Function pointers this code makes are the ones the lower tiers make.
    // Only in a program whose pipeline runs them: its stubs compile a
    // function with no native entry on demand.
    // Only the function and its siblings (functions whose handles are bound
    // to the Functions this code was compiled from) are known to be the
    // program's.
    if (table_->pipeline().is_initialized()) {
        auto known = [&](std::string_view name) {
            return name == fn_name ? bindings.target != nullptr : bindings.siblings.count(std::string(name)) != 0;
        };
        std::string why;
        switch (detail::check_declared_functions(*module, *table_, why)) {
            case detail::DeclaredLink::Linkable: break;
            case detail::DeclaredLink::Pending:
                return {false, nullptr, "a function Tier-2 code for '" + std::string(fn_name) +
                                            "' calls is being compiled on another thread", 0};
            case detail::DeclaredLink::Unlinkable:
                return reject("Tier-2 code for '" + std::string(fn_name) + "' cannot link: " + why);
        }
        detail::canonicalize_function_addresses(*module, known, table_->pipeline(), *jit);
        detail::link_declared_functions(*module, *table_, *jit);
        detail::link_coroutine_bodies(*module, *table_, *jit);
    }

    if (cancelled()) return {false, nullptr, "cancelled", 0};
    // Compile and link in executable memory
    jit->set_cancel_flag(cancel_flag);
    if (!jit->compile_and_load(*module)) {
        if (cancelled()) return {false, nullptr, "cancelled", 0};
        return reject("JIT compilation or relocation failed");
    }
    } catch (const std::exception& e) {
        return reject("Tier-2 compilation of '" + std::string(fn_name) + "' failed: " + e.what());
    }

    // The stack maps belong to the program: its pipeline drops them when
    // the program is destroyed.
    MultiTierPipeline& program_pipeline = table_->pipeline();
    if (program_pipeline.is_initialized()) {
        program_pipeline.add_stack_maps(jit->stack_maps());
    }
    // The program's host learns of the code before anything can call it.
    for (const auto& lf : jit->loaded_functions()) {
        const Function* f = module->get_function(lf.name);
        if (!f || f->block_count() == 0) continue;
        program_pipeline.notify_code_installed(
            {lf.name, TierLevel::Tier2_Optimized, lf.code, lf.size, &lf.lines, &module->debug_context()});
    }

    // 3. load_object has already turned the code pages read-execute (W^X)
    //    and left the data pages after them writable.

    // 4. Retrieve compiled entry point
    void* native_code_ptr = jit->get_symbol_address(fn_name);
    if (!native_code_ptr) {
        return {false, nullptr, "Compiled symbol address not found for " + std::string(fn_name), 0};
    }

    // 5. Register the deopt continuation (a failed guard finishes the call
    //    in Tier 0), then store the engine lifetime holder and atomically
    //    publish the native entry point.
    // A frame resumes in the Function the code was compiled from (its
    // guards were validated against it), even after the handle is rebound
    // to another one; once that Function's module is destroyed the deopt is
    // a fatal error.
    auto register_resumer = [this](FunctionHandle& h, void* entry, const Function* compiled_from_fn) {
        detail::register_tier2_resumer(*table_, h, entry, compiled_from_fn);
    };
    // A func_addr in this code that is not canonicalized (a function no
    // handle knows, or a program whose pipeline is not initialized) yields
    // the engine's own copy of a module function: Tier 0 maps it back to the
    // function by name.
    for (const Function* fn : module->functions()) {
        if (!fn || fn->block_count() == 0) continue;
        if (void* addr = jit->get_symbol_address(fn->name())) table_->register_code_address(addr, fn->name());
    }
    // The module's other functions: the target calls their copies here
    // directly, so each copy's guards resume in its Tier-0 Function
    // (validated above), and their failures count against the target's
    // code too: the target keeps calling this copy until its own code goes.
    // Registered before the target is published, since its first call may
    // reach a copy whose guard fails.
    struct SiblingCopy {
        FunctionHandle* handle;
        void* entry;
        const Function* fn;
        const Function* compiled_from;
    };
    std::vector<SiblingCopy> sibling_copies;
    if (!self_contained_resumes) {
        for (const Function* fn : module->functions()) {
            // A declaration has no code here (its name links to its stub).
            if (!fn || fn->name() == fn_name || fn->block_count() == 0) continue;
            auto recorded = bindings.siblings.find(std::string(fn->name()));
            if (recorded == bindings.siblings.end()) continue;
            FunctionHandle* other_handle = table_->find(fn->name());
            void* other_ptr = jit->get_symbol_address(fn->name());
            const Function* other_fn = recorded->second;
            if (!other_handle || !other_ptr) continue;
            MultiTierPipeline* pipeline = &table_->pipeline();
            FunctionHandle* owner = &handle;
            detail::register_tier2_resumer(*table_, *other_handle, other_ptr, other_fn,
                                           [pipeline, owner, bound, native_code_ptr](const DeoptFrame& frame) {
                                               pipeline->note_carried_deopt(*owner, bound, native_code_ptr,
                                                                            frame.resume_id);
                                           });
            sibling_copies.push_back({other_handle, other_ptr, fn, other_fn});
        }
    }

    // The resumer is registered before the entry is published (a guard can
    // fail on the first call). If the handle was rebound, detached or
    // retired while this compiled, nothing is published: the code is
    // unreachable and kept alive with the handle.
    if (resource_owner) handle.retain_resource(std::move(resource_owner));
    if (!self_contained_resumes) register_resumer(handle, native_code_ptr, bound);
    if (!handle.publish_optimized(jit, native_code_ptr, bound, target_fn->return_type(), target_fn->param_types(),
                                  /*require_no_entry=*/false)) {
        return {false, nullptr,
                "handle '" + std::string(handle.name()) + "' was rebound, detached or retired during Tier-2 compilation",
                0};
    }
    table_->tiering().get_feedback(handle.name()).set_tier(TierLevel::Tier2_Optimized);
    retarget_lazy_stub(*table_, handle, native_code_ptr);

    // Also publish the other functions to their handles, each only while it
    // is bound to the Function recorded when the module was cloned.
    for (const SiblingCopy& s : sibling_copies) {
        FunctionHandle* other_handle = s.handle;
        void* other_ptr = s.entry;
        const Function* other_fn = s.compiled_from;
        const Function* fn = s.fn;
        if (!other_handle->has_native_entry() && other_handle->mir_function() == other_fn &&
            other_handle->publish_optimized(jit, other_ptr, other_fn, fn->return_type(), fn->param_types(),
                                            /*require_no_entry=*/true)) {
            retarget_lazy_stub(*table_, *other_handle, other_ptr);
        }
    }

    timed.set_ok(true);
    return {true, native_code_ptr, "", 0};
}

} // namespace brass::runtime
