#include <brass/mir/module.hpp>
#include <brass/core/env.hpp>
#include <brass/runtime/code_installer.hpp>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>

namespace brass {

struct Module::LazyBodies {
    std::mutex mutex;
    BodyProvider provider;
    std::atomic<size_t> built{0};
    std::atomic<size_t> released{0};
    // BodyReads held now, and whether release_bodies is running (BodyRead's
    // handshake with it: each side writes its own flag, then reads the
    // other's).
    std::atomic<uint32_t> readers{0};
    std::atomic<bool> releasing{false};
    // Where a release that ran out of its budget stopped (release_bodies).
    size_t release_cursor = 0;
};

namespace {

// The live modules with a body provider, for release_idle_bodies.
std::mutex& provider_modules_mutex() {
    static auto* m = new std::mutex();
    return *m;
}
std::vector<Module*>& provider_modules() {
    static auto* mods = new std::vector<Module*>();
    return *mods;
}

void forget_provider_module(Module* mod) {
    std::lock_guard<std::mutex> lock(provider_modules_mutex());
    std::erase(provider_modules(), mod);
}

// The function the calling thread works on (FunctionWorkScope), or null.
thread_local Function* t_work_function = nullptr;

} // namespace

Arena& Module::arena() noexcept {
    Function* fn = t_work_function;
    if (fn && fn->parent() == this) return fn->work_arena();
    return arena_;
}

StringPool& Module::string_pool() noexcept {
    Function* fn = t_work_function;
    if (fn && fn->parent() == this) return fn->work_strings();
    return string_pool_;
}

FunctionWorkScope::FunctionWorkScope(Function& fn) noexcept : previous_(t_work_function) {
    t_work_function = &fn;
}

FunctionWorkScope::~FunctionWorkScope() { t_work_function = previous_; }

Module::Module() noexcept = default;

Module::Module(Module&& other) noexcept
    : arena_(std::move(other.arena_)),
      string_pool_(std::move(other.string_pool_)),
      name_(other.name_),
      functions_(std::move(other.functions_)),
      function_map_(std::move(other.function_map_)),
      external_symbols_(std::move(other.external_symbols_)),
      external_symbol_set_(std::move(other.external_symbol_set_)),
      symbol_roles_(std::move(other.symbol_roles_)),
      string_symbols_(std::move(other.string_symbols_)),
      string_symbol_map_(std::move(other.string_symbol_map_)),
      fallback_declarations_(other.fallback_declarations_),
      allow_fp_reassociation_(other.allow_fp_reassociation_),
      pinned_tls_register_(other.pinned_tls_register_),
      precise_stack_roots_(other.precise_stack_roots_),
      interrupt_poll_(other.interrupt_poll_),
      young_range_(other.young_range_),
      write_barrier_symbol_(other.write_barrier_symbol_),
      tagged_allocator_(other.tagged_allocator_),
      pinned_constants_(std::move(other.pinned_constants_)),
      has_loop_optimizations_(other.has_loop_optimizations_),
      debug_context_(std::move(other.debug_context_)),
      lazy_(std::move(other.lazy_)) {
    if (lazy_) {
        std::lock_guard<std::mutex> lock(provider_modules_mutex());
        std::replace(provider_modules().begin(), provider_modules().end(), &other, this);
    }
}

Module::Module(std::string_view name)
    : arena_(), string_pool_(), name_(string_pool_.intern(name)) {}

Module::~Module() {
    if (lazy_) forget_provider_module(this);
    // Runtime registries hold raw pointers into this module; drop them before
    // the arena frees the functions, so a new module reusing the addresses is
    // never mistaken for this one.
    runtime::forget_module(*this);
}

Module& Module::operator=(Module&& other) noexcept {
    if (this == &other) return *this;
    if (lazy_) forget_provider_module(this);
    runtime::forget_module(*this);
    if (other.lazy_) {
        std::lock_guard<std::mutex> lock(provider_modules_mutex());
        std::replace(provider_modules().begin(), provider_modules().end(), &other, this);
    }
    arena_ = std::move(other.arena_);
    string_pool_ = std::move(other.string_pool_);
    name_ = other.name_;
    functions_ = std::move(other.functions_);
    function_map_ = std::move(other.function_map_);
    external_symbols_ = std::move(other.external_symbols_);
    external_symbol_set_ = std::move(other.external_symbol_set_);
    symbol_roles_ = std::move(other.symbol_roles_);
    string_symbols_ = std::move(other.string_symbols_);
    string_symbol_map_ = std::move(other.string_symbol_map_);
    fallback_declarations_ = other.fallback_declarations_;
    allow_fp_reassociation_ = other.allow_fp_reassociation_;
    pinned_tls_register_ = other.pinned_tls_register_;
    precise_stack_roots_ = other.precise_stack_roots_;
    interrupt_poll_ = other.interrupt_poll_;
    young_range_ = other.young_range_;
    write_barrier_symbol_ = other.write_barrier_symbol_;
    tagged_allocator_ = other.tagged_allocator_;
    pinned_constants_ = std::move(other.pinned_constants_);
    has_loop_optimizations_ = other.has_loop_optimizations_;
    debug_context_ = std::move(other.debug_context_);
    lazy_ = std::move(other.lazy_);
    return *this;
}

void Module::set_body_provider(BodyProvider provider) {
    if (!lazy_) {
        lazy_ = std::make_unique<LazyBodies>();
        std::lock_guard<std::mutex> lock(provider_modules_mutex());
        provider_modules().push_back(this);
    }
    lazy_->provider = std::move(provider);
}

void Module::materialize(const Function& fn) const {
    if (!fn.is_lazy()) return;
    if (!lazy_ || !lazy_->provider) {
        std::fprintf(stderr, "brass: fatal: '%.*s' has a lazy body and its module no provider\n",
                     static_cast<int>(fn.name().size()), fn.name().data());
        std::fflush(stderr);
        std::abort();
    }
    std::lock_guard<std::mutex> lock(lazy_->mutex);
    if (!fn.is_lazy()) return;
    auto& body = const_cast<Function&>(fn);
    // Its own arena, so release_bodies can drop it again.
    body.own_body_arena();
    if (!lazy_->provider(body)) {
        std::fprintf(stderr, "brass: fatal: building the body of '%.*s' failed\n",
                     static_cast<int>(fn.name().size()), fn.name().data());
        std::fflush(stderr);
        std::abort();
    }
    // Coroutine lowering runs once over the bodies a module has when it
    // starts executing, and pairs every coro_create with its body: a body
    // built after that cannot join in, so one needing it is an error of the
    // producer, not something to run unlowered.
    for (const BasicBlock* bb : body.blocks()) {
        for (const Instruction* inst : *bb) {
            if (inst && (inst->opcode() == Opcode::coro_create || inst->opcode() == Opcode::coro_suspend)) {
                std::fprintf(stderr, "brass: fatal: lazy body '%.*s' has coroutine ops; build it eagerly\n",
                             static_cast<int>(fn.name().size()), fn.name().data());
                std::fflush(stderr);
                std::abort();
            }
        }
    }
    lazy_->built.fetch_add(1, std::memory_order_relaxed);
    body.note_built();
    body.mark_body_ready();
}

size_t Module::materialized_count() const noexcept {
    return lazy_ ? lazy_->built.load(std::memory_order_relaxed) : 0;
}

Module::BodyRead::BodyRead(const Module& mod) {
    enter(mod);
}

void Module::BodyRead::enter(const Module& mod) {
    LazyBodies* lazy = mod.lazy_.get();
    if (!lazy) return;
    mod_ = &mod;
    lazy->readers.fetch_add(1, std::memory_order_seq_cst);
    // A release under way finishes first (it holds the lock throughout);
    // one that starts after this sees the reader and releases nothing.
    if (lazy->releasing.load(std::memory_order_seq_cst)) {
        std::lock_guard<std::mutex> wait(lazy->mutex);
    }
}

Module::BodyRead::BodyRead(const Function& fn) {
    if (!fn.parent()) return;
    enter(*fn.parent());
    if (fn.is_lazy()) fn.parent()->materialize(fn);
}

namespace {
// BRASS_RELEASE_BODIES_STRESS=N: every N-th time the last reader leaves,
// it releases every body, so a read after that builds the body again (a
// front end's test that its provider builds the same body twice, and
// brass's that nothing keeps pointers into a body past its read). N=1 is
// every time; a larger N keeps a program that deopts on every call (each
// resume reads its guard) from building a body per call.
uint32_t release_stress_period() {
    static const uint32_t period = [] {
        const unsigned long n = std::strtoul(env_value("BRASS_RELEASE_BODIES_STRESS").c_str(), nullptr, 10);
        return n > 0xFFFFu ? 0xFFFFu : static_cast<uint32_t>(n);
    }();
    return period;
}

bool release_stress_now() {
    const uint32_t period = release_stress_period();
    if (period == 0) return false;
    static std::atomic<uint32_t> exits{0};
    return exits.fetch_add(1, std::memory_order_relaxed) % period == 0;
}
} // namespace

Module::BodyRead::~BodyRead() {
    if (!mod_) return;
    const uint32_t before = mod_->lazy_->readers.fetch_sub(1, std::memory_order_seq_cst);
    if (before == 1 && release_stress_now()) const_cast<Module*>(mod_)->release_bodies();
}

size_t Module::release_bodies(size_t budget, bool* finished) {
    if (finished) *finished = true;
    LazyBodies* lazy = lazy_.get();
    if (!lazy || !lazy->provider) return 0;
    std::unique_lock<std::mutex> lock(lazy->mutex, std::try_to_lock);
    if (!lock.owns_lock()) return 0;
    lazy->releasing.store(true, std::memory_order_seq_cst);
    size_t bytes = 0;
    if (lazy->readers.load(std::memory_order_seq_cst) == 0) {
        size_t count = 0;
        const size_t n = functions_.size();
        size_t i = lazy->release_cursor < n ? lazy->release_cursor : 0;
        for (; i < n; ++i) {
            if (bytes >= budget) {
                if (finished) *finished = false;
                break;
            }
            Function* fn = functions_[i];
            if (!fn || !fn->body_releasable()) continue;
            bytes += fn->release_body();
            ++count;
        }
        lazy->release_cursor = i < n ? i : 0;
        lazy->released.fetch_add(count, std::memory_order_relaxed);
    }
    lazy->releasing.store(false, std::memory_order_seq_cst);
    return bytes;
}

size_t Module::released_count() const noexcept {
    return lazy_ ? lazy_->released.load(std::memory_order_relaxed) : 0;
}

size_t Module::release_idle_bodies(size_t budget, bool* finished) {
    if (finished) *finished = true;
    std::lock_guard<std::mutex> lock(provider_modules_mutex());
    size_t bytes = 0;
    for (Module* mod : provider_modules()) {
        if (bytes >= budget) {
            if (finished) *finished = false;
            break;
        }
        bool done = true;
        bytes += mod->release_bodies(budget - bytes, &done);
        if (!done) {
            if (finished) *finished = false;
            break;
        }
    }
    return bytes;
}

Module::BodyStats Module::body_stats() {
    std::lock_guard<std::mutex> lock(provider_modules_mutex());
    BodyStats stats;
    for (Module* mod : provider_modules()) {
        stats.built += mod->materialized_count();
        stats.released += mod->released_count();
        // Under the body lock: a body being built or released is not read.
        std::lock_guard<std::mutex> body_lock(mod->lazy_->mutex);
        for (const Function* fn : mod->functions_) {
            if (fn && fn->body_arena()) stats.live_bytes += fn->body_arena()->bytes_capacity();
        }
    }
    return stats;
}

void Module::set_name(std::string_view name) {
    name_ = string_pool_.intern(name);
}

Function* Module::create_function(std::string_view name, Type return_type, Span<const Type> param_types) {
    std::string_view interned_name = string_pool_.intern(name);
    std::vector<Type> params;
    params.reserve(param_types.size());
    for (size_t i = 0; i < param_types.size(); ++i) {
        params.push_back(param_types[i]);
    }

    Function* fn = arena_.make<Function>(interned_name, return_type, std::move(params));
    fn->set_parent(this);
    functions_.push_back(fn);
    function_map_[interned_name] = fn;
    return fn;
}

Function* Module::create_function(std::string_view name, Type return_type, std::initializer_list<Type> param_types) {
    return create_function(name, return_type, Span<const Type>(param_types.begin(), param_types.size()));
}

Function* Module::create_function(std::string_view name, Type return_type) {
    return create_function(name, return_type, Span<const Type>());
}

Function* Module::get_function(std::string_view name) const noexcept {
    auto it = function_map_.find(name);
    if (it != function_map_.end()) {
        return it->second;
    }
    return nullptr;
}

void Module::rename_function(Function* fn, std::string_view new_name) {
    if (!fn) return;
    function_map_.erase(fn->name());
    std::string_view interned = string_pool_.intern(new_name);
    fn->set_name(interned);
    function_map_[interned] = fn;
}

void Module::remove_function(Function* fn) {
    if (!fn) return;
    if (auto it = function_map_.find(fn->name()); it != function_map_.end() && it->second == fn) {
        function_map_.erase(it);
    }
    std::erase(functions_, fn);
}

void Module::add_external_symbol(std::string_view sym) {
    if (external_symbol_set_.find(sym) != external_symbol_set_.end()) return;
    if (fallback_declarations_ && fallback_declarations_->has_external_symbol(sym)) return;
    std::string_view interned_sym = string_pool_.intern(sym);
    external_symbol_set_.insert(interned_sym);
    external_symbols_.push_back(interned_sym);
}

bool Module::has_external_symbol(std::string_view sym) const noexcept {
    if (external_symbol_set_.find(sym) != external_symbol_set_.end()) return true;
    return fallback_declarations_ != nullptr && fallback_declarations_->has_external_symbol(sym);
}

namespace {

uint32_t role_bit(SymbolRole role) noexcept {
    return uint32_t{1} << static_cast<uint32_t>(role);
}

} // namespace

void Module::add_symbol_role(std::string_view sym, SymbolRole role) {
    add_external_symbol(sym);
    symbol_roles_[string_pool_.intern(sym)] |= role_bit(role);
}

bool Module::has_symbol_role(std::string_view sym, SymbolRole role) const noexcept {
    auto it = symbol_roles_.find(sym);
    if (it != symbol_roles_.end() && (it->second & role_bit(role)) != 0) return true;
    return fallback_declarations_ != nullptr && fallback_declarations_->has_symbol_role(sym, role);
}

std::vector<SymbolRole> Module::symbol_roles(std::string_view sym) const {
    std::vector<SymbolRole> roles;
    for (SymbolRole role : kAllSymbolRoles) {
        if (has_symbol_role(sym, role)) roles.push_back(role);
    }
    return roles;
}

std::string_view Module::symbol_with_role(SymbolRole role) const noexcept {
    // The least name, not the map's first: the answer must not depend on
    // hashing order when more than one symbol is declared with `role`.
    std::string_view best;
    for (const auto& [sym, bits] : symbol_roles_) {
        if ((bits & role_bit(role)) == 0) continue;
        if (best.empty() || sym < best) best = sym;
    }
    if (fallback_declarations_) {
        std::string_view fb = fallback_declarations_->symbol_with_role(role);
        if (!fb.empty() && (best.empty() || fb < best)) best = fb;
    }
    return best;
}

void Module::add_allocation_function(std::string_view sym) {
    add_symbol_role(sym, SymbolRole::Allocator);
}

bool Module::is_allocation_function(std::string_view sym) const noexcept {
    return has_symbol_role(sym, SymbolRole::Allocator);
}

void Module::define_string_symbol(std::string_view sym, std::string_view text) {
    auto it = string_symbol_map_.find(sym);
    if (it != string_symbol_map_.end()) {
        if (it->second != text) {
            throw std::logic_error("Module::define_string_symbol: '" + std::string(sym) +
                                   "' is already defined with different text");
        }
        return;
    }
    // intern() stores a NUL after the text, so the copy is a C string. An
    // empty string interns to a literal "", which is NUL-terminated too.
    std::string_view interned_sym = string_pool_.intern(sym);
    std::string_view interned_text = string_pool_.intern(text);
    string_symbol_map_.emplace(interned_sym, interned_text);
    string_symbols_.emplace_back(interned_sym, interned_text);
}

const char* Module::string_symbol(std::string_view sym) const noexcept {
    auto it = string_symbol_map_.find(sym);
    if (it != string_symbol_map_.end()) return it->second.data();
    return fallback_declarations_ != nullptr ? fallback_declarations_->string_symbol(sym) : nullptr;
}

void Module::set_fallback_declarations(const Module* src) {
    fallback_declarations_ = src;
    if (!src) return;
    if (src->interrupt_poll()) {
        interrupt_poll_.tls_offset = src->interrupt_poll().tls_offset;
        interrupt_poll_.handler = string_pool_.intern(src->interrupt_poll().handler);
    }
    young_range_ = src->young_range();
    if (!src->write_barrier_symbol().empty()) set_write_barrier_symbol(src->write_barrier_symbol());
    if (const TaggedAllocator& a = src->tagged_allocator()) {
        tagged_allocator_.symbol = string_pool_.intern(a.symbol);
        tagged_allocator_.top_offset = a.top_offset;
        tagged_allocator_.end_offset = a.end_offset;
        tagged_allocator_.tag = a.tag;
    }
    pinned_constants_ = src->pinned_constants();
}

void Module::copy_declarations_from(const Module& src) {
    for (std::string_view sym : src.external_symbols()) {
        add_external_symbol(sym);
        for (SymbolRole role : src.symbol_roles(sym)) add_symbol_role(sym, role);
    }
    for (const auto& [sym, text] : src.string_symbols()) define_string_symbol(sym, text);
    if (src.interrupt_poll()) set_interrupt_poll(src.interrupt_poll().tls_offset, src.interrupt_poll().handler);
    young_range_ = src.young_range();
    if (!src.write_barrier_symbol().empty()) set_write_barrier_symbol(src.write_barrier_symbol());
    if (const TaggedAllocator& a = src.tagged_allocator()) {
        set_tagged_allocator(a.symbol, a.top_offset, a.end_offset, a.tag);
    }
    for (const PinnedConstant& c : src.pinned_constants()) add_pinned_constant(c.value, c.tls_offset);
}

void Module::add_pinned_constant(uint64_t value, int32_t tls_offset) {
    for (const PinnedConstant& c : pinned_constants_) {
        if (c.value == value) return;
    }
    pinned_constants_.push_back({value, tls_offset});
}

void Module::set_tagged_allocator(std::string_view symbol, int32_t top_offset, int32_t end_offset,
                                  uint64_t tag) {
    if (symbol.empty()) {
        tagged_allocator_ = {};
        return;
    }
    add_external_symbol(symbol);
    tagged_allocator_.symbol = string_pool_.intern(symbol);
    const bool window = top_offset >= 0 && end_offset >= 0;
    tagged_allocator_.top_offset = window ? top_offset : -1;
    tagged_allocator_.end_offset = window ? end_offset : -1;
    tagged_allocator_.tag = tag;
}

void Module::set_interrupt_poll(int32_t tls_offset, std::string_view handler) {
    if (tls_offset < 0 || handler.empty()) {
        interrupt_poll_ = {};
        return;
    }
    add_external_symbol(handler);
    interrupt_poll_.tls_offset = tls_offset;
    interrupt_poll_.handler = string_pool_.intern(handler);
}

void Module::set_write_barrier_symbol(std::string_view sym) {
    write_barrier_symbol_ = sym.empty() ? std::string_view{} : string_pool_.intern(sym);
}

} // namespace brass
