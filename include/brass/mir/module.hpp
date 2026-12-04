#pragma once

#include <brass/core/arena.hpp>
#include <brass/core/string_pool.hpp>
#include <brass/core/span.hpp>
#include <brass/mir/function.hpp>
#include <brass/mir/runtime_symbols.hpp>
#include <brass/debug/source_loc.hpp>
#include <cstdint>
#include <functional>
#include <memory>
#include <string_view>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <initializer_list>

namespace brass {

class Module {
public:
    // Defined in module.cpp, where the lazy-body state is complete.
    Module() noexcept;
    explicit Module(std::string_view name);
    ~Module();

    Module(const Module&) = delete;
    Module& operator=(const Module&) = delete;
    Module(Module&&) noexcept;
    // Not defaulted: the functions being replaced must leave the runtime
    // registries first, as in the destructor.
    Module& operator=(Module&& other) noexcept;

    std::string_view name() const noexcept { return name_; }
    void set_name(std::string_view name);

    // Where new IR and interned names of this module go. Inside a
    // FunctionWorkScope for one of its functions, on the scope's thread, that
    // function's own work arena and pool (Function::work_arena): the optimizer
    // runs function-local passes on many functions at once, and the module's
    // arena and pool are not thread-safe. The const forms are the module's own.
    Arena& arena() noexcept;
    const Arena& arena() const noexcept { return arena_; }

    StringPool& string_pool() noexcept;
    const StringPool& string_pool() const noexcept { return string_pool_; }

    Function* create_function(std::string_view name, Type return_type, Span<const Type> param_types);
    Function* create_function(std::string_view name, Type return_type, std::initializer_list<Type> param_types);
    Function* create_function(std::string_view name, Type return_type);

    const std::vector<Function*>& functions() const noexcept { return functions_; }
    std::vector<Function*>& functions() noexcept { return functions_; }
    size_t function_count() const noexcept { return functions_.size(); }
    Function* get_function(std::string_view name) const noexcept;
    void rename_function(Function* fn, std::string_view new_name);
    // Takes `fn` out of the module (its memory stays in the arena until the
    // module goes): a copy made for one compile drops the bodies its
    // optimizer no longer needs, which then become external symbols.
    void remove_function(Function* fn);

    void add_external_symbol(std::string_view sym);
    bool has_external_symbol(std::string_view sym) const noexcept;
    const std::vector<std::string_view>& external_symbols() const noexcept {
        return external_symbols_;
    }

    // The runtime-symbol registry (runtime_symbols.hpp). Declares external
    // `sym` (if it is not yet) with `role`. Passes rely on the role's
    // promise, so only a frontend that owns the function's contract may make
    // it. Printed as `extern @sym role...`.
    void add_symbol_role(std::string_view sym, SymbolRole role);
    bool has_symbol_role(std::string_view sym, SymbolRole role) const noexcept;
    // Every role declared on `sym`, in kAllSymbolRoles order.
    std::vector<SymbolRole> symbol_roles(std::string_view sym) const;
    // A symbol declared with `role` (the least by name if several are), or
    // empty if none is.
    std::string_view symbol_with_role(SymbolRole role) const noexcept;

    // add_symbol_role(sym, SymbolRole::Allocator): calls to `sym` return a
    // fresh object no other pointer refers to, and touch no memory the
    // caller can see.
    void add_allocation_function(std::string_view sym);
    bool is_allocation_function(std::string_view sym) const noexcept;

    // Read-only data the module itself defines: symbol `sym` names a
    // NUL-terminated copy of `text` the module owns. Every engine that loads
    // the module defines it (object emission puts it in read-only data; the
    // baseline JIT resolves it to the module's copy), so `func_addr @sym`
    // needs no host registration. Redefining `sym` with other text throws.
    void define_string_symbol(std::string_view sym, std::string_view text);
    // The module's NUL-terminated copy for `sym`, or null if not defined here.
    const char* string_symbol(std::string_view sym) const noexcept;
    const std::vector<std::pair<std::string_view, std::string_view>>& string_symbols() const noexcept {
        return string_symbols_;
    }

    // Copies `src`'s external declarations and their roles, and its string
    // symbols, for a module built to optimize or compile code cloned out of
    // `src`.
    void copy_declarations_from(const Module& src);

    // Points read-only symbol/role/string-symbol queries at `src` (which must
    // outlive this module) without copying `src`'s symbol tables, while copying
    // the small O(1) runtime-contract fields (interrupt poll, young range,
    // write barrier, tagged allocator, pinned constants).
    void set_fallback_declarations(const Module* src);
    const Module* fallback_declarations() const noexcept { return fallback_declarations_; }

    bool allow_fp_reassociation() const noexcept { return allow_fp_reassociation_; }
    void set_allow_fp_reassociation(bool allow) noexcept { allow_fp_reassociation_ = allow; }


    // When set, every function in the module keeps one callee-saved register
    // (x64: R13, aarch64: X28) out of allocation and reads its thread-local
    // block through it (Opcode::pinned_tls_read). The module entry writes it
    // (Opcode::pinned_tls_write); every other way into the module's code —
    // a callback the runtime invokes — must arrive with the register already
    // set, which is the runtime's trampoline's job.
    bool pinned_tls_register() const noexcept { return pinned_tls_register_; }
    void set_pinned_tls_register(bool pinned) noexcept { pinned_tls_register_ = pinned; }

    // The allocator leaves the registers and spill slots dead at each call
    // as they are, instead of zeroing them
    // (LinearScanAllocator::clear_dead_callee_gprs_at_calls). The stack maps
    // name only what is live at a call, so a dead location is never read as
    // a root through them; the zeroing is for the collector's conservative
    // stack scan (gc::Heap pins what a stack word names, heap_pin.cpp). That
    // scan passes over a frame's spill slots and locals, which its map
    // describes, so a dead slot keeps nothing; a dead callee-saved register, read where a callee
    // saved it or as the collector captures it, still keeps what it names
    // alive, and pinned, for that collection. A host that takes that
    // retention to save the stores at every call sets this. Off by default.
    bool precise_stack_roots() const noexcept { return precise_stack_roots_; }
    void set_precise_stack_roots(bool precise) noexcept { precise_stack_roots_ = precise; }

    // Interrupt polls (a host's time slices). When set, every loop backedge
    // of every function in the module polls, in every tier: Tier 0 at its
    // backward jumps, Tier 1 at its backedges, and Tier 2, OSR and AOT code
    // on every retreating edge of the CFG, inserted after the optimizer so
    // no loop transform sees the poll. A poll compares the stack pointer
    // with the 64-bit word at [pinned TLS block + tls_offset] and, when the
    // stack pointer is below it (unsigned), calls `handler`: a C function
    // taking and returning nothing, which may collect, switch fibers
    // (gc::Fiber) or throw. A host arms a poll by storing UINT64_MAX there,
    // or uses the word as the stack limit its own function prologues
    // already compare against, so one store interrupts both. Requires
    // pinned_tls_register. The handler is declared external here.
    struct InterruptPoll {
        int32_t tls_offset = -1;
        std::string_view handler;
        explicit operator bool() const noexcept { return tls_offset >= 0 && !handler.empty(); }
    };
    const InterruptPoll& interrupt_poll() const noexcept { return interrupt_poll_; }
    void set_interrupt_poll(int32_t tls_offset, std::string_view handler);
    void clear_interrupt_poll() noexcept { interrupt_poll_ = {}; }

    // The young generation of the heap the running thread allocates in, as
    // two 64-bit words of the pinned TLS block: [base, base + span) at
    // [block + base_offset] and [block + span_offset] (gc::Heap::young_base
    // and young_span, which the host copies into its block when the thread
    // binds to a heap; span 0 while it is bound to none). When set, compiled
    // code (Tier 1, Tier 2, OSR, AOT) tests a write_barrier's target against
    // the range inline and calls brass_gc_write_barrier only for a target
    // outside it: the barrier does nothing for a young target
    // (gc_contract.md 2.4). Requires pinned_tls_register; without it a
    // barrier is always the call.
    struct YoungRange {
        int32_t base_offset = -1;
        int32_t span_offset = -1;
        explicit operator bool() const noexcept { return base_offset >= 0 && span_offset >= 0; }
    };
    const YoungRange& young_range() const noexcept { return young_range_; }
    void set_young_range(int32_t base_offset, int32_t span_offset) noexcept {
        young_range_ = (base_offset >= 0 && span_offset >= 0) ? YoungRange{base_offset, span_offset} : YoungRange{};
    }
    // Symbol called on the cold path of expanded write barriers (defaults to
    // brass_gc_write_barrier when empty): allows a host to interpose a local
    // stub that filters stored values inline with zero per-site code bloat.
    std::string_view write_barrier_symbol() const noexcept { return write_barrier_symbol_; }
    void set_write_barrier_symbol(std::string_view sym);

    // The module's tagged allocator (tagged_alloc.hpp, gc_contract.md 2.13):
    // `call.tagged @symbol(%bytes, %header)` allocates an object of `bytes`
    // payload bytes (a multiple of 8) whose collector header word is
    // `header | bytes` (gc_contract.md 2.1: the layout, gc and host bits
    // above the size), and answers its payload address ORed with `tag`. The
    // payload's contents are unspecified: the caller stores every word
    // before its next GC point. The symbol is the out-of-line allocator, a
    // GC point, which every tier may call; when `top_offset` and
    // `end_offset` name where the pinned TLS block holds the thread's
    // allocation window ({top, end}, Heap::bind_allocation_buffer), Tier 2,
    // OSR and AOT code bump the window inline and call the symbol only when
    // it is full. The optimizer sees one call and knows its result is a
    // fresh object reached through the tag arithmetic: escape analysis,
    // scalar replacement and barrier elimination follow it.
    struct TaggedAllocator {
        std::string_view symbol;
        int32_t top_offset = -1;
        int32_t end_offset = -1;
        uint64_t tag = 0;
        explicit operator bool() const noexcept { return !symbol.empty(); }
        bool inline_window() const noexcept { return top_offset >= 0 && end_offset >= 0; }
    };
    const TaggedAllocator& tagged_allocator() const noexcept { return tagged_allocator_; }
    // Declares `symbol` external. An empty symbol clears the declaration;
    // negative offsets leave the allocator without an inline window.
    void set_tagged_allocator(std::string_view symbol, int32_t top_offset, int32_t end_offset, uint64_t tag);

    // 64-bit constants the host keeps in memory at fixed offsets from the
    // pinned TLS register (pinned_tls_register), in every thread that runs
    // the module's code: the NaN-box tags, payload masks and limits a guard
    // compares with. x64 reads such a constant as `[r13 + offset]` instead of
    // from the function's constant pool (`[rip + d32]`, 7 bytes against 4
    // with a one-byte offset) and loads it into a register the same way
    // instead of a 10-byte movabs: the guards that use them are a large share
    // of the bytes hot code fetches. A function that writes the pinned
    // register (the module entry) keeps the pool, as the register holds the
    // caller's value before the write. Offsets in [-128, 127] get the short
    // form; adding a value twice keeps the first offset.
    struct PinnedConstant {
        uint64_t value = 0;
        int32_t tls_offset = 0;
    };
    const std::vector<PinnedConstant>& pinned_constants() const noexcept { return pinned_constants_; }
    void add_pinned_constant(uint64_t value, int32_t tls_offset);

    bool has_loop_optimizations() const noexcept { return has_loop_optimizations_; }
    void set_has_loop_optimizations(bool opt) noexcept { has_loop_optimizations_ = opt; }

    DebugContext& debug_context() noexcept { return debug_context_; }
    const DebugContext& debug_context() const noexcept { return debug_context_; }

    // Lazy function bodies (Function::mark_lazy). The provider builds one
    // lazy function's blocks in this module and returns whether it could;
    // it runs under the module's body lock, so it builds one body at a time
    // and must not ask for another. It may intern strings and allocate in
    // this module, and must not add functions or declarations: other
    // threads read those while it runs.
    using BodyProvider = std::function<bool(Function&)>;
    void set_body_provider(BodyProvider provider);
    // Builds `fn`'s body if it is lazy, on whichever thread first needs it;
    // every other thread asking meanwhile waits for it. Returns once the
    // body can be read. A provider that fails is fatal: the function has
    // no code to run and no declaration to call instead.
    void materialize(const Function& fn) const;
    // How many lazy bodies have been built, for a host's load report.
    size_t materialized_count() const noexcept;

    // Releasing bodies. A body the provider built (or a front end built in
    // its own arena: Function::own_body_arena) is only needed while
    // something reads it: the bytecode compiler, a tier's compile, a
    // deopt's look at its guards. Once the function's code exists it can go,
    // and the provider builds it again, the same, when something next reads
    // it. Every reader of a body holds a BodyRead for as long as it reads
    // (or keeps pointers into) any body of the module; release_bodies does
    // nothing while one is held.
    //
    // Only for a module whose Tier 0 runs bytecode (the FastInterpreter):
    // the reference Interpreter walks the MIR as it runs, holding no BodyRead.
    class BodyRead {
    public:
        // Holds the module's bodies and builds `fn`'s if it is lazy.
        explicit BodyRead(const Function& fn);
        // Holds the module's bodies.
        explicit BodyRead(const Module& mod);
        ~BodyRead();
        BodyRead(const BodyRead&) = delete;
        BodyRead& operator=(const BodyRead&) = delete;

    private:
        void enter(const Module& mod);
        // Null for a module without a provider: nothing to hold.
        const Module* mod_ = nullptr;
    };
    // Drops every releasable body (Function::body_releasable) and returns
    // the bytes their arenas held; 0, releasing nothing, while a BodyRead is
    // held or a body is being built. Any thread. With a `budget`, stops
    // once it has released that many bytes, sets *finished to false, and
    // the next call goes on from there: a host on a frame budget releases a
    // large module's bodies over several frames (freeing 1.5 GB of them took
    // 245 ms at once on an M2 Pro), holding the bodies' lock for a slice at
    // a time.
    size_t release_bodies(size_t budget = SIZE_MAX, bool* finished = nullptr);
    // How many bodies release_bodies has dropped, for a host's report.
    size_t released_count() const noexcept;
    // release_bodies over every live module with a body provider, for a host
    // gone idle. Returns the bytes released; `budget` and *finished as
    // release_bodies', over the modules together.
    static size_t release_idle_bodies(size_t budget = SIZE_MAX, bool* finished = nullptr);
    // Over every live module with a body provider: bodies built (first
    // builds and builds again), bodies released, and the bytes the bodies
    // held now keep in their own arenas.
    struct BodyStats {
        size_t built = 0;
        size_t released = 0;
        size_t live_bytes = 0;
    };
    static BodyStats body_stats();

private:
    Arena arena_;
    StringPool string_pool_;
    std::string_view name_;
    std::vector<Function*> functions_;
    std::unordered_map<std::string_view, Function*> function_map_;
    std::vector<std::string_view> external_symbols_;
    std::unordered_set<std::string_view> external_symbol_set_;
    // Bit i set: the symbol has role kAllSymbolRoles[i].
    std::unordered_map<std::string_view, uint32_t> symbol_roles_;
    std::vector<std::pair<std::string_view, std::string_view>> string_symbols_; // (sym, text), both interned
    std::unordered_map<std::string_view, std::string_view> string_symbol_map_;
    const Module* fallback_declarations_ = nullptr;
    bool allow_fp_reassociation_ = false;
    bool pinned_tls_register_ = false;
    bool precise_stack_roots_ = false;
    InterruptPoll interrupt_poll_;
    YoungRange young_range_;
    std::string_view write_barrier_symbol_;
    TaggedAllocator tagged_allocator_;
    std::vector<PinnedConstant> pinned_constants_;
    bool has_loop_optimizations_ = false;
    DebugContext debug_context_;
    // Last: the lazy-body state is defined in module.cpp.
    struct LazyBodies;
    std::unique_ptr<LazyBodies> lazy_;
};

// While it lives, the calling thread works on `fn` alone: its module's
// arena() and string_pool() answer `fn`'s work arena and pool on this thread
// (other threads, and other modules, are unaffected). What a pass builds is
// then owned by `fn` and freed with its module, as before. Scopes nest; the
// innermost wins. The pass manager opens one around every function-step run
// (pass_manager.hpp, "Threads"), in serial runs too, so a build places its IR
// the same way at any thread count.
class FunctionWorkScope {
public:
    explicit FunctionWorkScope(Function& fn) noexcept;
    ~FunctionWorkScope();
    FunctionWorkScope(const FunctionWorkScope&) = delete;
    FunctionWorkScope& operator=(const FunctionWorkScope&) = delete;

private:
    Function* previous_;
};

} // namespace brass
