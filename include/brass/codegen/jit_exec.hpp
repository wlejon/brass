#pragma once

#include <atomic>
#include <brass/target/target.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/function.hpp>
#include <brass/interpreter/value.hpp>
#include <brass/object/object_writer.hpp>
#include <brass/gc/stack_map.hpp>
#include <brass/debug/debug_section.hpp>
#include <brass/debug/jit_code_registry.hpp>
#include <brass/core/string_map.hpp>
#include <string>
#include <string_view>
#include <vector>
#include <unordered_map>
#include <memory>
#include <utility>
#include <cstdint>
#include <cstddef>

namespace brass::runtime {
class MultiTierPipeline;
}

namespace brass::codegen {

// Apple Silicon: a MAP_JIT page is either writable or executable, switched
// for the calling thread alone by pthread_jit_write_protect_np. A thread
// with a write window open must not run any JIT code (it faults with pc ==
// the fault address), so every window closes on every exit path. Windows
// nest: a per-thread depth counts the open ones, the first opens writing and
// the last one to close returns the thread to executing. Everywhere else
// these are no-ops (W^X there is per page, by mprotect / VirtualProtect).
class JitWriteScope {
public:
    JitWriteScope() noexcept;
    ~JitWriteScope();
    JitWriteScope(const JitWriteScope&) = delete;
    JitWriteScope& operator=(const JitWriteScope&) = delete;
};

// The open write windows of the calling thread (always 0 off Apple Silicon).
int jit_write_depth() noexcept;

class JitMemoryBlock {
public:
    JitMemoryBlock() = default;
    // At `address_hint` when the OS can place it there (else wherever it
    // can). Off Windows and Apple platforms no block holds an address that
    // is a multiple of 4 GiB: libgcc's unwinder ignores the unwind
    // information of a function starting at one (jit_memory.cpp).
    explicit JitMemoryBlock(size_t size, const void* address_hint = nullptr);
    // One mapping holding the code pages first and `data_size` bytes of data
    // pages after them, so that every image-relative 32-bit offset in the
    // loaded object (.pdata's function and unwind-info RVAs, Addr32NB
    // relocations) is a small positive distance from the code base. Two
    // separate mappings can land in either order and further apart than an
    // RVA can express. On Apple Silicon the code pages are MAP_JIT and the
    // data pages an ordinary mapping put in place right after them; should
    // the kernel refuse that, only the code pages remain and size() says so.
    JitMemoryBlock(size_t code_size, size_t data_size);
    ~JitMemoryBlock();

    JitMemoryBlock(const JitMemoryBlock&) = delete;
    JitMemoryBlock& operator=(const JitMemoryBlock&) = delete;
    JitMemoryBlock(JitMemoryBlock&& other) noexcept;
    JitMemoryBlock& operator=(JitMemoryBlock&& other) noexcept;

    uint8_t* data() noexcept { return ptr_; }
    const uint8_t* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return size_; }
    bool is_valid() const noexcept { return ptr_ != nullptr; }

    // W^X: a block is allocated read-write; once the code is in place, the
    // first `code_size` bytes (rounded up to pages; 0 = the whole block) are
    // turned read-execute and registered as JIT code. There is no call that
    // makes a page writable and executable at once. False if the OS refused.
    [[nodiscard]] bool make_executable_read_only(size_t code_size = 0);
    // Back to read-write (not executable) for rewriting the whole block.
    [[nodiscard]] bool make_read_write();
    // Closes the write window a fresh or make_read_write block holds open on
    // the thread that opened it (Apple Silicon; a no-op elsewhere), without
    // sealing the code: for a load that gives up half-way. Sealing, reset()
    // and destruction close it too.
    void end_write() noexcept;
    void reset();

    // Describes code in this block to the process's unwinder, so a C++
    // exception thrown by a callee unwinds through its frames. At `offset`
    // lies, on Windows, an array of `count` RUNTIME_FUNCTIONs whose RVAs are
    // relative to data(); elsewhere a zero-terminated .eh_frame (`count` is
    // ignored). At most one registration per block; it is undone before the
    // memory is freed. False if the unwinder refused it.
    [[nodiscard]] bool register_unwind_info(size_t offset, uint32_t count);

private:
    void unregister_unwind_info() noexcept;
    void begin_write() noexcept;

    uint8_t* ptr_ = nullptr;
    size_t size_ = 0;
    void* unwind_table_ = nullptr; // what register_unwind_info registered
    // The thread whose write window this block holds open (its depth
    // counter), or null. Only that thread can close it.
    int* write_owner_ = nullptr;
};

class DataMemoryBlock {
public:
    DataMemoryBlock() = default;
    explicit DataMemoryBlock(size_t size, void* address_hint = nullptr);
    ~DataMemoryBlock();

    DataMemoryBlock(const DataMemoryBlock&) = delete;
    DataMemoryBlock& operator=(const DataMemoryBlock&) = delete;
    DataMemoryBlock(DataMemoryBlock&& other) noexcept;
    DataMemoryBlock& operator=(DataMemoryBlock&& other) noexcept;

    uint8_t* data() noexcept { return ptr_; }
    const uint8_t* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return size_; }
    bool is_valid() const noexcept { return ptr_ != nullptr; }
    void reset();

private:
    uint8_t* ptr_ = nullptr;
    size_t size_ = 0;
};

bool is_jit_code_address(const void* addr) noexcept;
size_t jit_system_page_size() noexcept;

// Each thunk's argument block. `pinned_tls` is loaded into the pinned TLS
// register (X28 / R13) for the call; the partition functions fill it from
// runtime::host_pinned_tls_block(). The thunks read these fields at fixed
// offsets, so the layouts are asserted below.
struct alignas(16) AArch64InvokeArgs {
    uint64_t x[8] = {0};
    alignas(16) uint8_t v[8][16] = {{0}};
    const uint64_t* stack_words = nullptr;
    uint64_t stack_word_count = 0;
    void* target_fn = nullptr;
    void* pinned_tls = nullptr;
};

struct alignas(16) AArch64InvokeResult {
    uint64_t x0 = 0;
    uint64_t x1 = 0;
    alignas(16) uint8_t q0[16] = {0};
    alignas(16) uint8_t q1[16] = {0};   // the high half of a 256-bit vector result
};

// The value `result` holds for a function returning `ret_type`.
RuntimeValue aarch64_invoke_result_value(Type ret_type, const AArch64InvokeResult& result);

void partition_aarch64_invoke_args(
    const std::vector<RuntimeValue>& args,
    const std::vector<Type>* param_types,
    void* target_fn,
    AArch64InvokeArgs& out_args,
    std::vector<uint64_t>& stack_words
);

struct alignas(16) X64SysVInvokeArgs {
    uint64_t gpr[6] = {0};                 // RDI, RSI, RDX, RCX, R8, R9
    alignas(16) uint8_t xmm[8][16] = {{0}};// XMM0..XMM7
    const uint64_t* stack_words = nullptr;
    uint64_t stack_word_count = 0;
    void* target_fn = nullptr;
    void* pinned_tls = nullptr;
};

struct alignas(16) X64SysVInvokeResult {
    uint64_t rax = 0;
    uint64_t rdx = 0;
    alignas(16) uint8_t xmm0[16] = {0};
};

struct alignas(16) X64Win64InvokeArgs {
    uint64_t gpr[4] = {0};                 // RCX, RDX, R8, R9
    alignas(16) uint8_t xmm[4][16] = {{0}};// XMM0..XMM3
    const uint64_t* stack_words = nullptr;
    uint64_t stack_word_count = 0;
    void* target_fn = nullptr;
    void* pinned_tls = nullptr;
};

static_assert(offsetof(AArch64InvokeArgs, pinned_tls) == 216, "aarch64_invoke_thunk reads pinned_tls at 216");
static_assert(offsetof(X64SysVInvokeArgs, pinned_tls) == 200, "x64_sysv_invoke_thunk reads pinned_tls at 200");
static_assert(offsetof(X64Win64InvokeArgs, pinned_tls) == 120, "x64_win64_invoke_thunk reads pinned_tls at 120");

struct alignas(16) X64Win64InvokeResult {
    uint64_t rax = 0;
    // Explicit, so the 16-byte slot below needs no compiler padding (MSVC
    // warns C4324 on implicit alignment padding in consumers' /W4 builds).
    uint64_t reserved = 0;
    alignas(16) uint8_t xmm0[16] = {0};
};

void partition_x64_sysv_invoke_args(
    const std::vector<RuntimeValue>& args,
    const std::vector<Type>* param_types,
    void* target_fn,
    X64SysVInvokeArgs& out_args,
    std::vector<uint64_t>& stack_words
);

void partition_x64_win64_invoke_args(
    const std::vector<RuntimeValue>& args,
    const std::vector<Type>* param_types,
    void* target_fn,
    X64Win64InvokeArgs& out_args,
    std::vector<uint64_t>& stack_words
);

// The register image of an argument for a parameter of type `param` (null
// when the signature is unknown: the argument's own kind decides). An
// integer narrower than 64 bits is zero-extended from its declared width, so
// no bits of a wider RuntimeValue reach the callee; an i64 parameter given
// an i32 value gets it sign-extended. A float is converted to the
// parameter's width and its bits placed in the low lanes.
uint64_t native_int_arg_bits(const RuntimeValue& arg, const Type* param);
uint64_t native_float_arg_bits(const RuntimeValue& arg, const Type* param);

// The RuntimeValue a native function returning `ret` produced, read from the
// return registers the invoke thunks capture: `gpr` (RAX / X0) and `vec`
// (the 16 bytes of XMM0 / Q0). Every invoke path converts its result here,
// once. An integer narrower than 64 bits is taken from the low bits of `gpr`
// and sign-extended, whatever the callee left above them. A 256-bit vector
// does not fit `vec` and is an error.
RuntimeValue native_return_value(Type ret, uint64_t gpr, const uint8_t* vec);

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
extern "C" void x64_sysv_invoke_thunk(
    const X64SysVInvokeArgs* args,
    X64SysVInvokeResult* result
);
#endif
extern "C" void x64_win64_invoke_thunk(
    const X64Win64InvokeArgs* args,
    X64Win64InvokeResult* result
);
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
// codegen/jit_invoke.cpp (GCC/Clang), gc/gc_msvc_arm64.asm (MSVC).
extern "C" void aarch64_invoke_thunk(
    const AArch64InvokeArgs* args,
    AArch64InvokeResult* result
);
#endif

class JitExecutionEngine {
public:
    explicit JitExecutionEngine(const Target& target);
    JitExecutionEngine();
    ~JitExecutionEngine();

    JitExecutionEngine(const JitExecutionEngine&) = delete;
    JitExecutionEngine& operator=(const JitExecutionEngine&) = delete;
    JitExecutionEngine(JitExecutionEngine&&) noexcept;
    JitExecutionEngine& operator=(JitExecutionEngine&&) noexcept;

    // Register host external function/symbol
    void register_external_symbol(std::string_view name, void* address);
    using SharedSymbols = std::shared_ptr<const std::unordered_map<std::string, void*>>;
    // A table of symbols shared with other engines rather than copied into
    // this one: a program's own symbols, which every Tier-2 engine of the
    // program resolves against and which run to tens of thousands of names.
    // Symbols registered after this take precedence over the table, and the
    // table over those registered before it.
    void set_shared_symbols(SharedSymbols symbols);
    void register_function_signature(std::string_view name, Type ret_type, std::vector<Type> param_types = {});

    // Compilation & loading
    bool compile_and_load(const Module& mod, size_t code_padding = 0);
    bool compile_and_load(const Module& mod, size_t code_padding, const SchedOptions& sched_opts);
    bool load_object(const object::ObjectFile& obj, size_t code_padding = 0);

    const SchedOptions& sched_options() const noexcept { return sched_opts_; }
    void set_sched_options(const SchedOptions& opts) { sched_opts_ = opts; }

    // Code this engine compiles has a lower tier that continues a guard's
    // resume block after a deopt (a pipeline's tier-2 and OSR code). Under
    // deopt stress (runtime/deopt_stress.hpp) its resume-only guards are
    // then forced to fail too; standalone, only guards with exit stubs are.
    void set_lower_tier_resumes(bool enable) noexcept { lower_tier_resumes_ = enable; }
    bool lower_tier_resumes() const noexcept { return lower_tier_resumes_; }

    // The tier the loaded functions are registered as with the JIT code
    // registry (debug/jit_code_registry.hpp): what profilers, debuggers and
    // crash reports call them. Optimized unless set before loading.
    void set_code_tier(debug::JitTier tier) noexcept { code_tier_ = tier; }

    // Looked at as compile_and_load goes; once it is set the compile stops
    // and compile_and_load is false. Not owned.
    void set_cancel_flag(const std::atomic<bool>* flag) noexcept { cancel_flag_ = flag; }
    debug::JitTier code_tier() const noexcept { return code_tier_; }

    // Function/symbol lookup
    void* get_symbol_address(std::string_view name) const;

    template <typename FuncPtr>
    FuncPtr get_function_ptr(std::string_view name) const {
        return reinterpret_cast<FuncPtr>(get_symbol_address(name));
    }

    // A function of the loaded code: where its code is and, when the object
    // recorded them, where each source position begins in it (ascending
    // offsets from `code`).
    struct LoadedFunction {
        std::string name;
        const void* code = nullptr;
        size_t size = 0;
        std::vector<DebugLineEntry> lines;
    };
    const std::vector<LoadedFunction>& loaded_functions() const noexcept { return loaded_functions_; }

    // Stack map access
    const ModuleStackMap& stack_maps() const noexcept { return stack_maps_; }
    ModuleStackMap& stack_maps() noexcept { return stack_maps_; }

    // Resume tables & interior resume points
    const runtime::ResumeTableRegistry& resume_tables() const noexcept { return resume_tables_; }
    const runtime::FunctionResumeTable* get_resume_table(std::string_view fn_name) const noexcept;
    void* get_resume_target_address(std::string_view fn_name, uint32_t resume_id) const;

    // Exception tables
    const runtime::ExceptionTableRegistry& exception_tables() const noexcept { return exception_tables_; }

    // Runtime patching API
    const runtime::PatchRegistry& patch_sites() const noexcept { return patch_sites_; }
    runtime::PatchRegistry& patch_sites() noexcept { return patch_sites_; }
    bool patch_const32(std::string_view site_name, int32_t new_val);
    bool patch_const64(std::string_view site_name, int64_t new_val);
    bool patch_call(std::string_view site_name, const void* new_target);
    bool patch_call(std::string_view site_name, std::string_view new_target_fn);
    bool patch_call(std::string_view site_name, const char* new_target_fn) {
        return patch_call(site_name, std::string_view(new_target_fn));
    }
    bool patch_call(std::string_view site_name, const std::string& new_target_fn) {
        return patch_call(site_name, std::string_view(new_target_fn));
    }

    // Multi-tier pipeline integration
    runtime::MultiTierPipeline* multi_tier_pipeline() noexcept;
    const runtime::MultiTierPipeline* multi_tier_pipeline() const noexcept;
    void set_multi_tier_enabled(bool enabled);
    bool is_multi_tier_enabled() const noexcept;

    // Dynamic invocation helper using RuntimeValue
    RuntimeValue invoke(std::string_view name, const std::vector<RuntimeValue>& args);
    RuntimeValue invoke(std::string_view name);

private:
    // Everything a load registers outside this engine against the loaded
    // code's addresses, and the pointer into that code the patching API
    // writes through. Owned by exactly one engine: a move transfers it and
    // leaves the source empty, and it is released once, before the code it
    // describes is freed.
    class LoadRegistrations {
    public:
        LoadRegistrations() = default;
        ~LoadRegistrations() { release(); }
        LoadRegistrations(const LoadRegistrations&) = delete;
        LoadRegistrations& operator=(const LoadRegistrations&) = delete;
        LoadRegistrations(LoadRegistrations&& other) noexcept;
        LoadRegistrations& operator=(LoadRegistrations&& other) noexcept;

        // Drops every registration and the text base.
        void release() noexcept;
        void release_seh_tables() noexcept;
        void release_eh_frame() noexcept;

        // The loaded functions' entry in the JIT code registry.
        std::shared_ptr<const void> debug_code;
        // The loaded code's entry in the code stack-map registry.
        std::shared_ptr<const void> stack_maps;
        // Function starts mapped in the global exception registry.
        std::vector<uintptr_t> exception_fns;
        // Windows SEH registration.
        void* pdata_table = nullptr;
        size_t pdata_count = 0;
        uintptr_t code_base = 0;
        // DWARF unwind registration (non-Windows): what __register_frame was
        // given, the whole .eh_frame or, on Apple, each FDE.
        std::vector<void*> fdes;
        uint8_t* text_base = nullptr;
        // The code pages: the deopt resumers registered inside them are
        // dropped before they are freed.
        const uint8_t* code_begin = nullptr;
        const uint8_t* code_end = nullptr;
    };

    Target target_;
    // Declared before the memory blocks: the defaulted move assignment
    // releases this engine's registrations before its code is freed.
    LoadRegistrations regs_;
    JitMemoryBlock code_mem_;
    DataMemoryBlock data_mem_;

    StringMap<void*> symbol_table_;
    std::unordered_map<std::string, void*> external_symbols_;
    SharedSymbols shared_symbols_;
    std::unordered_map<std::string, void*> over_shared_symbols_;

    void* find_external_symbol(const std::string& name) const;
    StringMap<std::pair<Type, std::vector<Type>>> function_signatures_;
    ModuleStackMap stack_maps_;
    runtime::ResumeTableRegistry resume_tables_;
    runtime::PatchRegistry patch_sites_;
    // The trampoline area's free tail after load, and the x64 call sites
    // patched onto a target out of rel32 reach: each such site calls a
    // trampoline of its own (jmp [rip+2]; 8-byte target), and a later patch
    // of the site rewrites only that target.
    uint8_t* far_trampoline_next_ = nullptr;
    uint8_t* far_trampoline_end_ = nullptr;
    std::unordered_map<std::string, uint8_t*> site_trampolines_;
    bool patch_call_far(std::string_view site_name, const void* new_target);
    runtime::ExceptionTableRegistry exception_tables_;
    std::vector<LoadedFunction> loaded_functions_;
    SchedOptions sched_opts_;
    bool lower_tier_resumes_ = false;
    debug::JitTier code_tier_ = debug::JitTier::Optimized;
    const std::atomic<bool>* cancel_flag_ = nullptr;

    void register_seh_tables(const object::ObjectFile& obj, uint8_t* base_ptr);
    void register_eh_frame(uint8_t* eh_frame, size_t eh_size = 0);
};

} // namespace brass::codegen
