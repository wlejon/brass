#pragma once

#include <brass/object/reloc_kind.hpp>
#include <brass/target/target.hpp>
#include <brass/target/calling_conv.hpp>
#include <brass/target/x64/code_buffer.hpp>
#include <brass/codegen/codegen_stats.hpp>
#include <brass/codegen/lir.hpp>
#include <brass/codegen/emit_context.hpp>
#include <brass/codegen/instruction_scheduler.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/deopt_stress.hpp>
#include <brass/gc/stack_map.hpp>
#include <string>
#include <string_view>
#include <vector>
#include <atomic>
#include <cstdint>
#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <unordered_map>
#include <utility>

namespace brass {
class Pipeline;
namespace cache {
class ArtifactCache;
}
} // namespace brass

namespace brass::object {

enum class SectionKind : uint8_t {
    Text,
    Data,
    RoData,
    PData,
    XData,
    EhFrame,
    Bss,
    Custom
};

enum class SectionFlags : uint32_t {
    None        = 0,
    Read        = 1 << 0,
    Write       = 1 << 1,
    Execute     = 1 << 2,
    Alloc       = 1 << 3,
    Discardable = 1 << 4,
};

inline SectionFlags operator|(SectionFlags a, SectionFlags b) {
    return static_cast<SectionFlags>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}

inline SectionFlags operator&(SectionFlags a, SectionFlags b) {
    return static_cast<SectionFlags>(static_cast<uint32_t>(a) & static_cast<uint32_t>(b));
}

inline bool has_flag(SectionFlags mask, SectionFlags flag) {
    return (static_cast<uint32_t>(mask) & static_cast<uint32_t>(flag)) != 0;
}

struct ObjectRelocation {
    size_t offset = 0;              // Offset in section data where relocation applies
    RelocKind kind = RelocKind::PCRel32;
    std::string symbol_name;        // Target symbol name
    int64_t addend = 0;             // Addend
    uint32_t symbol_index = 0;      // Index in symbol table (populated during emission)
};

enum class SymbolBinding : uint8_t {
    Local,
    Global,
    Weak
};

enum class SymbolType : uint8_t {
    Notype,
    Function,
    Object,
    Section
};

constexpr int32_t SECTION_UNDEF = -1;

struct ObjectSymbol {
    std::string name;
    int32_t section_index = SECTION_UNDEF; // 0-based section index, or SECTION_UNDEF (-1) for external
    uint64_t value = 0;                    // Section offset or symbol value
    uint64_t size = 0;                     // Symbol size
    SymbolBinding binding = SymbolBinding::Global;
    SymbolType type = SymbolType::Function;
};

struct Section {
    std::string name;
    SectionKind kind = SectionKind::Custom;
    SectionFlags flags = SectionFlags::Read;
    uint32_t alignment = 16;
    std::vector<uint8_t> data;
    std::vector<ObjectRelocation> relocations;

    void emit8(uint8_t v) { data.push_back(v); }
    void emit16(uint16_t v) {
        data.push_back(static_cast<uint8_t>(v & 0xFF));
        data.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    }
    void emit32(uint32_t v) {
        data.push_back(static_cast<uint8_t>(v & 0xFF));
        data.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
        data.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
        data.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
    }
    void emit64(uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            data.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
        }
    }
    void emit_bytes(const uint8_t* ptr, size_t count) {
        data.insert(data.end(), ptr, ptr + count);
    }
    void emit_bytes(std::span<const uint8_t> bytes) {
        data.insert(data.end(), bytes.begin(), bytes.end());
    }
    void align_to(size_t align) {
        if (align <= 1) return;
        size_t rem = data.size() % align;
        if (rem != 0) {
            data.resize(data.size() + (align - rem), 0);
        }
    }
};

#include <brass/runtime/resume_table.hpp>
#include <brass/runtime/patcher.hpp>
#include <brass/runtime/exception.hpp>

struct CompiledFunctionInfo {
    std::string name;
    // Non-empty when this entry is the split cold tail of `cold_parent`.
    std::string cold_parent;
    size_t text_offset = 0;
    size_t text_size = 0;
    size_t prologue_size = 0;
    bool is_cold_split() const noexcept { return !cold_parent.empty(); }
    // The MIR signature, for the procedure types in debug info.
    Type return_type = Type::void_type();
    std::vector<Type> param_types;
    codegen::FrameInfo frame_info;
    CallingConvention cc;
    std::vector<codegen::SafepointRecord> safepoints;
    FunctionStackMap stack_map;
    runtime::FunctionResumeTable resume_table;
    std::vector<runtime::PatchSite> patch_sites;
    runtime::FunctionExceptionTable exception_table;
    // x64: code that runs with RSP below the prologue's frame (guard exits),
    // in ascending order; described by chained unwind entries.
    std::vector<codegen::StackAdjustRegion> stack_adjust_regions;
    codegen::CodegenStats codegen_stats;
};

struct ObjectFile {
    Target target = Target::host();
    // The source module's name; debug info falls back to it for the file
    // name when the module registered no source file.
    std::string module_name;
    std::vector<Section> sections;
    std::vector<ObjectSymbol> symbols;
    std::vector<CompiledFunctionInfo> functions;
    ModuleStackMap stack_maps;
    runtime::ResumeTableRegistry resume_tables;
    runtime::PatchRegistry patch_sites;
    std::vector<FunctionDebugTable> debug_tables;
    runtime::ExceptionTableRegistry exception_tables;
    DebugContext debug_context;
    std::string dump_output;

    Section* get_section(std::string_view name);
    const Section* get_section(std::string_view name) const;
    int32_t get_section_index(std::string_view name) const;

    Section& get_or_create_section(std::string_view name, SectionKind kind, SectionFlags flags, uint32_t alignment);
    Section& get_or_create_section(std::string_view name, SectionKind kind, SectionFlags flags);

    // A symbol is unique by name: add_symbol replaces an existing entry of
    // the same name in place (its index is what relocations hold) and
    // appends otherwise. Both it and find_symbol go through the name index
    // below rather than a scan of `symbols` — at ~19k symbols the scans
    // were a quarter of a second per module.
    uint32_t add_symbol(ObjectSymbol sym);
    const ObjectSymbol* find_symbol(std::string_view name) const;
    ObjectSymbol* find_symbol(std::string_view name);

private:
    struct NameHash {
        using is_transparent = void;
        size_t operator()(std::string_view s) const noexcept { return std::hash<std::string_view>{}(s); }
    };
    // name -> index into `symbols`. `symbols` is public and a caller may
    // append to it directly, so the index is checked against the vector's
    // size on every use and rebuilt when it has fallen behind; a rename in
    // place is the one edit it cannot see, and nothing performs one.
    mutable std::unordered_map<std::string, uint32_t, NameHash, std::equal_to<>> symbol_index_;
    void sync_symbol_index() const;
};

// Where each function goes in .text (ModuleCompiler::set_placement). With no
// placement a module's functions are laid out in module order, which puts a
// program's hot code wherever its source happened to put it: scattered over
// the text, sharing L1 instruction-cache sets and op-cache lines with code
// that never runs, so its speed changes with every edit anywhere in the
// module. A front end that knows which functions ran says so here:
//
//   - `hot`: laid out first, contiguous, in exactly this order (put a caller
//     before the callee it calls most, so they share lines and pages), each
//     aligned as the target aligns every function (32 on x64, whose emitter
//     aligns loop heads to 32 from the function's start; 16 on aarch64);
//   - `cold`: laid out last, in this order (code that ran once, or never);
//   - every other function between them, in module order.
//
// A name that is not one of the module's functions is ignored, as is a
// repeat (the first mention wins; hot before cold). Placement only moves
// code: the instructions of every function are what they are without it, and
// the object is still byte-identical at any thread count.
struct FunctionPlacement {
    std::vector<std::string> hot;
    std::vector<std::string> cold;
    bool empty() const noexcept { return hot.empty() && cold.empty(); }
};

class ModuleCompiler {
public:
    explicit ModuleCompiler(const Target& target);
    ModuleCompiler(const Target& target, const CallingConvention& cc);

    void set_sched_options(const codegen::SchedOptions& opts) { sched_opts_ = opts; }
    const codegen::SchedOptions& sched_options() const noexcept { return sched_opts_; }

    void set_enable_trace_layout(bool enable) { enable_trace_layout_ = enable; }
    bool enable_trace_layout() const noexcept { return enable_trace_layout_; }

    // x64: split each function's trailing cold blocks into a separate symbol
    // placed at the end of .text after all hot/normal functions.
    void set_enable_cold_splitting(bool enable) { enable_cold_splitting_ = enable; }
    bool enable_cold_splitting() const noexcept { return enable_cold_splitting_; }

    // The per-function MIR optimizer (loop opts, GVN, SCCP, DCE, unrolling,
    // vectorization) that runs on every function before instruction
    // selection. Off is the baseline tier: straight ISel of the MIR as given,
    // for a host that wants the code now rather than good.
    void set_enable_mir_opts(bool enable) { enable_mir_opts_ = enable; }
    bool enable_mir_opts() const noexcept { return enable_mir_opts_; }

    // x64: scalar float arithmetic in the three-operand VEX (AVX) form,
    // which needs no copy to keep an operand that is read again. Only for
    // code that will run on a CPU with AVX: the JIT sets it from
    // Target::host_has_avx(), an AOT host when it builds for its own
    // machine. Off by default (SSE2, every x64 CPU).
    void set_x64_avx(bool enable) { x64_avx_ = enable; }
    bool x64_avx() const noexcept { return x64_avx_; }

    // The whole module's stack maps, encoded into read-only data under the
    // global symbol `__brass_stack_maps`, for a host that loads the object's
    // image and registers its maps by that name. Off for a host that encodes
    // `ObjectFile::stack_maps` its own way and would otherwise carry both.
    void set_emit_stack_map_symbol(bool enable) { emit_stack_map_symbol_ = enable; }
    bool emit_stack_map_symbol() const noexcept { return emit_stack_map_symbol_; }

    // Deopt stress (runtime/deopt_stress.hpp): each function's eligible
    // guards get a forced-failure guard before them, placed after the MIR
    // optimizer (mir/deopt_stress.hpp). A plan with period 0 is off, the
    // default; the JIT engine sets it from the runtime configuration.
    void set_deopt_stress(const DeoptStressPlan& plan) { deopt_stress_ = plan; }
    const DeoptStressPlan& deopt_stress() const noexcept { return deopt_stress_; }

    // Threads compile() may use: 0 (the default) is the machine's hardware
    // threads, 1 compiles every function on the calling thread. Each
    // function is selected, allocated and emitted on its own (reading the
    // module, which compile() does not change), and the results are placed
    // in the object in module order, so the object's bytes do not depend on
    // the count. A small module uses fewer threads than it may.
    void set_threads(size_t threads) { threads_ = threads; }
    size_t threads() const noexcept { return threads_; }
    // A thread per this many MIR blocks, at most threads(): below it,
    // starting a thread costs more than it saves.
    void set_min_blocks_per_thread(size_t blocks) { min_blocks_per_thread_ = blocks; }

    // The order of the functions in .text (FunctionPlacement above). Empty,
    // the default, is module order.
    void set_placement(FunctionPlacement placement) { placement_ = std::move(placement); }
    const FunctionPlacement& placement() const noexcept { return placement_; }

    // How far a direct AArch64 branch reaches (+-128 MB). A module whose
    // code is larger gets branch islands (function_codegen.hpp,
    // BranchIslands); a test sets less to exercise them on a small module.
    void set_branch_reach(uint64_t bytes) { branch_reach_ = bytes; }

    void set_dump_options(codegen::FunctionDumpOptions opts) { dump_opts_ = std::move(opts); }
    const codegen::FunctionDumpOptions& dump_options() const noexcept { return dump_opts_; }

    // Optional per-function MIR optimization pipeline (must contain only
    // PassScope::Function steps). When paired with `set_function_cache`, a
    // cache hit skips both this pipeline and all backend codegen stages.
    void set_mir_pipeline(const Pipeline* pipe, std::string tag = {}) {
        mir_pipe_ = pipe;
        mir_pipeline_tag_ = std::move(tag);
    }

    // Optional on-disk per-function codegen cache (not owned; must outlive
    // compile()). Safe for concurrent worker threads inside compile().
    void set_function_cache(cache::ArtifactCache* cache) { function_cache_ = cache; }

    // Optional cooperative cancellation flag polled between functions and
    // between the stages of each.
    // Already-compiled functions stay persisted in function_cache_.
    void set_cancel_flag(const std::atomic<bool>* flag) noexcept { cancel_flag_ = flag; }
    bool was_cancelled() const noexcept { return cancelled_; }

    ObjectFile compile(const Module& mod);
    // Compiles `mod` and releases each non-pinned function's body/work arenas
    // immediately after its machine code is emitted. Intended for callers that
    // destroy `mod` right after compilation (e.g. AOT builds).
    ObjectFile compile_consuming(Module& mod);

private:
    ObjectFile compile_impl(const Module& mod, bool consume);
    Target target_;
    CallingConvention cc_;
    codegen::SchedOptions sched_opts_;
    DeoptStressPlan deopt_stress_;
    FunctionPlacement placement_;
    codegen::FunctionDumpOptions dump_opts_;
    const Pipeline* mir_pipe_ = nullptr;
    std::string mir_pipeline_tag_;
    cache::ArtifactCache* function_cache_ = nullptr;
    const std::atomic<bool>* cancel_flag_ = nullptr;
    bool cancelled_ = false;
    size_t threads_ = 0;
    size_t min_blocks_per_thread_ = 2000;
    uint64_t branch_reach_ = uint64_t{1} << 27;
    bool enable_trace_layout_ = false;
    bool enable_cold_splitting_ = false;
    bool enable_mir_opts_ = true;
    bool x64_avx_ = false;
    bool emit_stack_map_symbol_ = true;
};

ObjectFile compile_module_to_object(const Module& mod, const Target& target, const codegen::SchedOptions& sched_opts);
ObjectFile compile_module_to_object(const Module& mod, const Target& target);

// Turns every GotPCRel32 load of a symbol the object itself defines (or of
// one of its sections) into `lea r64, [rip + symbol]` — the opcode byte
// before the displacement goes from 8B to 8D, the relocation becomes a
// PCRel32 with the same addend — and leaves the loads of undefined symbols
// for the placer's GOT. On AArch64 the GotPage21 / GotLo12 pair of a defined
// symbol becomes AdrPage21 / AddLo12, the `ldr x, [x, #lo12]` rewritten to
// `add x, x, #lo12` (a GotLo12 on any other instruction throws: the object
// is malformed). Run by the image writers on their
// working copy, once the object is complete: a host may define data symbols
// after code generation, and it is only then that "defined" is known. The
// return value is the number of loads left, every one against an undefined
// symbol. With `local_only`, only loads of local (non-preemptible) symbols
// are relaxed: a relocatable ELF object keeps GOT loads of its global
// symbols, which a shared-library link may preempt, and lets the system
// linker relax them (REX_GOTPCRELX) when it can.
size_t relax_got_loads(ObjectFile& obj, bool local_only = false);

// For an object that is going to a system linker without a GOT of its own
// (COFF): after relax_got_loads, every remaining load takes an 8-byte slot
// in `slot_section`, an Abs64 relocation binds the slot to its symbol, and
// the load is rewritten as a PCRel32 against a local symbol at the slot (on
// AArch64: AdrPage21 + LdSt64Lo12 against it).
// Distinct symbols get distinct slots; repeated loads share one.
void materialize_got_slots(ObjectFile& obj, std::string_view slot_section, SectionKind kind,
                           SectionFlags flags);

} // namespace brass::object
