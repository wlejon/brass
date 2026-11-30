#include <brass/codegen/jit_exec.hpp>
#include <brass/gc/native_unwind.hpp>
#include <brass/object/coff_writer.hpp>
#include <brass/object/elf_writer.hpp>
#include <brass/object/aarch64_reloc.hpp>
#include <brass/gc/runtime_gc.hpp>
#include <brass/gc/code_stack_maps.hpp>
#include <brass/runtime/deopt.hpp>
#include <brass/runtime/deopt_stress.hpp>
#include <brass/runtime/resume_table.hpp>
#include <brass/runtime/patcher.hpp>
#include <brass/runtime/exception.hpp>
#include <brass/runtime/coroutine.hpp>
#include <brass/mir/half_float.hpp>
#include <brass/runtime/fast_trig.hpp>
#include <brass/runtime/multi_tier_pipeline.hpp>
#include <brass/runtime/parallel_runtime.hpp>
#include <brass/debug/jit_unwind_registry.hpp>
#include <brass/codegen/jit_unwind_apple.hpp>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <vector>
#include <stdexcept>
#include <cstring>
#include <iostream>
#include <unordered_set>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <pthread.h>
#include <libkern/OSCacheControl.h>
#endif
#endif

namespace brass::codegen {

namespace {

// Where in its first page the next load's code starts. Every load maps a
// block of its own, page-aligned, so without an offset every tier-up and OSR
// entry would start at the same instruction-cache set, and a program's hot
// functions would all compete for the first sets of a 32 KiB 8-way L1i (set
// = address bits 6-11) instead of spreading over it as one image's do:
// instanced_mesh_churn's tier-2 code, thirteen hot functions each at offset 0
// of a page, took three times the L1i misses of the same code in one image
// (19 against 6.2 M per rep) and ran 30.6 ms against 26.9. Each load starts
// where the last one would have ended in a contiguous image, modulo a page,
// so consecutive loads color the sets as consecutive functions do.
std::atomic<size_t> g_next_code_color{0};
constexpr size_t kCodeColorAlign = 64;

size_t take_code_color(size_t code_bytes, size_t page_sz) noexcept {
    const size_t step = (code_bytes + kCodeColorAlign - 1) & ~(kCodeColorAlign - 1);
    return g_next_code_color.fetch_add(step, std::memory_order_relaxed) % page_sz;
}

} // namespace

static void* brass_exit_stub(uint32_t, const uint64_t*) {
    return nullptr;
}

// brass's own runtime entry points, which every engine resolves without the
// embedder's help: GC, deoptimization, patching, exceptions, coroutines and
// the parallel runtime. A host's helpers are the host's to register.
static void register_brass_runtime_symbols(JitExecutionEngine& e) {
    e.register_external_symbol("@exit_stub", reinterpret_cast<void*>(&brass_exit_stub));
    e.register_external_symbol("exit_stub", reinterpret_cast<void*>(&brass_exit_stub));
    e.register_external_symbol("brass_gc_alloc", reinterpret_cast<void*>(&brass_gc_alloc));
    e.register_external_symbol("brass_gc_safepoint", reinterpret_cast<void*>(&brass_gc_safepoint));
    e.register_external_symbol("brass_gc_collect", reinterpret_cast<void*>(&brass_gc_collect));
    e.register_external_symbol("brass_runtime_gc_safepoint", reinterpret_cast<void*>(&brass_gc_safepoint));
    e.register_external_symbol("brass_deopt_exit", reinterpret_cast<void*>(&brass_deopt_exit));
    e.register_external_symbol("brass_deopt_exit_record", reinterpret_cast<void*>(&brass_deopt_exit_record));
    e.register_external_symbol("brass_get_thread_deopt_slots", reinterpret_cast<void*>(&brass_get_thread_deopt_slots));
    e.register_external_symbol("brass_get_thread_deopt_frame", reinterpret_cast<void*>(&brass_get_thread_deopt_frame));
    e.register_external_symbol("brass_set_thread_deopt_frame", reinterpret_cast<void*>(&brass_set_thread_deopt_frame));
    e.register_external_symbol("brass_patch_const32", reinterpret_cast<void*>(&brass_patch_const32));
    e.register_external_symbol("brass_patch_const64", reinterpret_cast<void*>(&brass_patch_const64));
    e.register_external_symbol("brass_patch_call", reinterpret_cast<void*>(&brass_patch_call));
    e.register_external_symbol("brass_throw", reinterpret_cast<void*>(&runtime::brass_default_throw));
    e.register_external_symbol("brass_rethrow", reinterpret_cast<void*>(&runtime::brass_default_rethrow));
#if defined(_WIN32)
    e.register_external_symbol("brass_seh_personality", reinterpret_cast<void*>(&runtime::brass_default_seh_personality));
#else
    e.register_external_symbol("brass_sysv_personality", reinterpret_cast<void*>(&runtime::brass_default_sysv_personality));
#endif
    e.register_external_symbol("brass_coro_create", reinterpret_cast<void*>(&brass_default_coro_create));
    e.register_external_symbol("brass_coro_create_body", reinterpret_cast<void*>(&brass_coro_create_body));
    e.register_external_symbol("brass_coro_set_awaiter", reinterpret_cast<void*>(&brass_coro_set_awaiter));
    e.register_external_symbol("brass_f16_to_f32", reinterpret_cast<void*>(&brass_f16_to_f32));
    e.register_external_symbol("brass_f32_to_f16", reinterpret_cast<void*>(&brass_f32_to_f16));
    e.register_external_symbol("brass_bf16_to_f32", reinterpret_cast<void*>(&brass_bf16_to_f32));
    e.register_external_symbol("brass_f32_to_bf16", reinterpret_cast<void*>(&brass_f32_to_bf16));
    e.register_external_symbol("brass_coro_awaiter", reinterpret_cast<void*>(&brass_coro_awaiter));
    e.register_external_symbol("brass_coro_resume", reinterpret_cast<void*>(&brass_coro_resume_from_generated));
    e.register_external_symbol("brass_coro_resume_from_generated",
                               reinterpret_cast<void*>(&brass_coro_resume_from_generated));
    e.register_external_symbol("brass_coro_is_done", reinterpret_cast<void*>(&brass_coro_is_done));
    e.register_external_symbol("brass_coro_destroy", reinterpret_cast<void*>(&brass_coro_destroy));
    e.register_external_symbol("brass_gc_write_barrier", reinterpret_cast<void*>(&brass_default_gc_write_barrier));
    e.register_external_symbol("brass_gc_card_table_base", reinterpret_cast<void*>(&brass_gc_card_table_base));
    e.register_external_symbol("brass_gc_heap_base", reinterpret_cast<void*>(&brass_gc_heap_base));
    e.register_external_symbol("brass_parallel_for", reinterpret_cast<void*>(&brass::runtime::parallel_for_entry));
    e.register_external_symbol("brass_set_parallel_workers", reinterpret_cast<void*>(&brass_set_parallel_workers));
    e.register_external_symbol("brass_get_parallel_workers", reinterpret_cast<void*>(&brass_get_parallel_workers));
    e.register_external_symbol("brass_parallel_reduce_i64", reinterpret_cast<void*>(&brass::runtime::parallel_reduce_i64));
    e.register_external_symbol("brass_parallel_reduce_f64", reinterpret_cast<void*>(&brass::runtime::parallel_reduce_f64));
    e.register_external_symbol("brass_parallel_alloc_context", reinterpret_cast<void*>(&brass::runtime::parallel_alloc_context));
    e.register_external_symbol("brass_parallel_free_context", reinterpret_cast<void*>(&brass::runtime::parallel_free_context));
    e.register_external_symbol("brass_sin_f64", reinterpret_cast<void*>(&brass_sin_f64));
    e.register_external_symbol("brass_cos_f64", reinterpret_cast<void*>(&brass_cos_f64));
    e.register_external_symbol("brass_sincos_f64", reinterpret_cast<void*>(&brass_sincos_f64));
}

JitExecutionEngine::JitExecutionEngine(const Target& target)
    : target_(target) {
    register_brass_runtime_symbols(*this);
}

JitExecutionEngine::JitExecutionEngine()
    : target_(Target::host()) {
    register_brass_runtime_symbols(*this);
}

JitExecutionEngine::~JitExecutionEngine() {
    // Members are destroyed in reverse order, which would free the code
    // before regs_; the registrations must go first.
    regs_.release();
    if (brass_get_active_stack_maps() == &stack_maps_) {
        brass_set_active_stack_maps(nullptr);
    }
}

// Every member moves as itself: the memory blocks and regs_ transfer
// ownership and leave the source empty, and regs_, declared ahead of the
// memory blocks, drops the target's old registrations before its old code is
// freed. A moved-from engine owns no code, registrations or symbols.
JitExecutionEngine::JitExecutionEngine(JitExecutionEngine&& other) noexcept = default;
JitExecutionEngine& JitExecutionEngine::operator=(JitExecutionEngine&& other) noexcept = default;

JitExecutionEngine::LoadRegistrations::LoadRegistrations(LoadRegistrations&& other) noexcept
    : debug_code(std::move(other.debug_code)),
      stack_maps(std::move(other.stack_maps)),
      exception_fns(std::exchange(other.exception_fns, {})),
      pdata_table(std::exchange(other.pdata_table, nullptr)),
      pdata_count(std::exchange(other.pdata_count, 0)),
      code_base(std::exchange(other.code_base, 0)),
      fdes(std::exchange(other.fdes, {})),
      text_base(std::exchange(other.text_base, nullptr)),
      code_begin(std::exchange(other.code_begin, nullptr)),
      code_end(std::exchange(other.code_end, nullptr)) {}

JitExecutionEngine::LoadRegistrations&
JitExecutionEngine::LoadRegistrations::operator=(LoadRegistrations&& other) noexcept {
    if (this != &other) {
        release();
        debug_code = std::move(other.debug_code);
        stack_maps = std::move(other.stack_maps);
        exception_fns = std::exchange(other.exception_fns, {});
        pdata_table = std::exchange(other.pdata_table, nullptr);
        pdata_count = std::exchange(other.pdata_count, 0);
        code_base = std::exchange(other.code_base, 0);
        fdes = std::exchange(other.fdes, {});
        text_base = std::exchange(other.text_base, nullptr);
        code_begin = std::exchange(other.code_begin, nullptr);
        code_end = std::exchange(other.code_end, nullptr);
    }
    return *this;
}

void JitExecutionEngine::LoadRegistrations::release() noexcept {
    debug_code.reset();
    stack_maps.reset();
    release_seh_tables();
    release_eh_frame();
    for (uintptr_t fn_addr : exception_fns) {
        runtime::get_global_exception_registry().unregister_function_mapping(fn_addr);
    }
    exception_fns.clear();
    runtime::unregister_deopt_resumers_in(code_begin, code_end);
    code_begin = code_end = nullptr;
    text_base = nullptr;
}

void JitExecutionEngine::register_external_symbol(std::string_view name, void* address) {
    if (shared_symbols_) over_shared_symbols_[std::string(name)] = address;
    else external_symbols_[std::string(name)] = address;
}

void JitExecutionEngine::set_shared_symbols(SharedSymbols symbols) {
    shared_symbols_ = std::move(symbols);
}

void* JitExecutionEngine::find_external_symbol(const std::string& name) const {
    if (auto it = over_shared_symbols_.find(name); it != over_shared_symbols_.end()) return it->second;
    if (shared_symbols_) {
        if (auto it = shared_symbols_->find(name); it != shared_symbols_->end()) return it->second;
    }
    if (auto it = external_symbols_.find(name); it != external_symbols_.end()) return it->second;
    return nullptr;
}

void JitExecutionEngine::register_function_signature(std::string_view name, Type ret_type, std::vector<Type> param_types) {
    function_signatures_[std::string(name)] = {ret_type, std::move(param_types)};
}

bool JitExecutionEngine::compile_and_load(const Module& mod, size_t code_padding) {
    // Record signatures of functions in the module
    for (const auto* fn : mod.functions()) {
        if (!fn) continue;
        std::vector<Type> params = fn->param_types();
        function_signatures_[std::string(fn->name())] = {fn->return_type(), std::move(params)};
    }

    object::ModuleCompiler compiler(target_);
    compiler.set_sched_options(sched_opts_);
    // A JIT compile is already one job of its own on a compile thread
    // (runtime::CompilePool); it does not fan out further.
    compiler.set_threads(1);
    // The code runs here, so it may use what this CPU has.
    compiler.set_x64_avx(target_.is_x64() && target_ == Target::host() && Target::host_has_avx());
    if (code_tier_ == debug::JitTier::Optimized) {
        compiler.set_enable_trace_layout(true);
    }
    const runtime::DeoptStressConfig stress = runtime::deopt_stress_config();
    if (stress.active()) {
        DeoptStressPlan plan;
        plan.period = stress.period;
        plan.resume_id = stress.resume_id;
        plan.evaluations = runtime::deopt_stress_evaluation_counter_address();
        plan.forced = runtime::deopt_stress_forced_counter_address();
        plan.resume_targets = lower_tier_resumes_;
        compiler.set_deopt_stress(plan);
    }
    object::ObjectFile obj = compiler.compile(mod);
    return load_object(obj, code_padding);
}

bool JitExecutionEngine::compile_and_load(const Module& mod, size_t code_padding, const SchedOptions& sched_opts) {
    sched_opts_ = sched_opts;
    return compile_and_load(mod, code_padding);
}

bool JitExecutionEngine::load_object(const object::ObjectFile& obj, size_t code_padding) {
    // Before the previous code can be freed and its addresses reused. The
    // previous load's tables go too, so that a failed load leaves none that
    // describe freed code.
    regs_.release();
    symbol_table_.clear();
    stack_maps_ = ModuleStackMap{};
    resume_tables_.clear();
    patch_sites_.clear();
    exception_tables_.clear();
    loaded_functions_.clear();

    object::ObjectFile working_obj = obj;
    // Every GOT load whose symbol turns out to be within reach of the code
    // — the object's own, and in practice the process's — is relaxed to a
    // `lea` once addresses are known; the rest read a slot this engine owns
    // beside the code. Slots are reserved for all of them, since which are
    // which is only settled below. In-process, unlike in an image, "defined
    // here" is not the criterion: a separately mapped data block can be out
    // of a lea's reach and a host symbol within it.
    size_t got_slots = 0;
    {
        std::unordered_set<std::string> got_symbols;
        for (const auto& sec : working_obj.sections) {
            for (const auto& r : sec.relocations) {
                if (r.kind == object::RelocKind::GotPCRel32 || object::a64::is_got_kind(r.kind)) {
                    got_symbols.insert(r.symbol_name);
                }
            }
        }
        got_slots = got_symbols.size();
    }

    // Generate unwind tables for Windows / Linux
    if (target_.is_windows()) {
        if (!working_obj.functions.empty()) {
            working_obj.get_or_create_section(
                ".xdata",
                object::SectionKind::XData,
                object::SectionFlags::Read | object::SectionFlags::Alloc,
                4
            );
            working_obj.get_or_create_section(
                ".pdata",
                object::SectionKind::PData,
                object::SectionFlags::Read | object::SectionFlags::Alloc,
                4
            );
            auto* pdata_sec = working_obj.get_section(".pdata");
            auto* xdata_sec = working_obj.get_section(".xdata");
            if (pdata_sec && xdata_sec) {
                object::CoffUnwindBuilder::build_unwind_info(working_obj, *pdata_sec, *xdata_sec);
            }
        }
    } else if (!working_obj.functions.empty() && !working_obj.get_section(".eh_frame")) {
        // DWARF CFI for every function, laid out with the data pages (its
        // pc-relative FDE addresses are relocated like any other section)
        // and handed to the unwinder below, so that a C++ exception thrown by
        // a host function called from JIT code unwinds through the JIT frames
        // and a BrassException lands at their pads (brass_sysv_personality).
        auto& eh = working_obj.get_or_create_section(
            ".eh_frame",
            object::SectionKind::EhFrame,
            object::SectionFlags::Read | object::SectionFlags::Alloc,
            8
        );
#if !defined(_WIN32) && (defined(__x86_64__) || defined(__aarch64__))
        constexpr bool with_personality = true;
#else
        constexpr bool with_personality = false;  // no brass_sysv_personality in this process
#endif
        object::ElfCfiBuilder::build_eh_frame(working_obj, eh, with_personality);
    }

    size_t page_sz = jit_system_page_size();

    // Compute memory size and section offsets:
    // 1. Executable code sections (.text) first, after the padding asked for
    // and this load's cache color (take_code_color).
    size_t text_bytes = 0;
    for (const auto& sec : working_obj.sections) {
        if (sec.kind == object::SectionKind::Text || object::has_flag(sec.flags, object::SectionFlags::Execute)) {
            text_bytes += sec.data.size();
        }
    }
    size_t code_size = code_padding + (text_bytes > 0 ? take_code_color(text_bytes, page_sz) : 0);
    std::vector<size_t> sec_offsets(working_obj.sections.size(), 0);
    std::vector<bool> is_code_sec(working_obj.sections.size(), false);

    for (size_t i = 0; i < working_obj.sections.size(); ++i) {
        const auto& sec = working_obj.sections[i];
        if (sec.kind == object::SectionKind::Text || object::has_flag(sec.flags, object::SectionFlags::Execute)) {
            is_code_sec[i] = true;
            if (sec.alignment > 1) {
                code_size = (code_size + (sec.alignment - 1)) & ~(size_t(sec.alignment) - 1);
            }
            sec_offsets[i] = code_size;
            code_size += sec.data.size();
        }
    }

    // Reserve space for PLT far-call trampolines in the executable region,
    // and after them the GOT: one 8-byte slot per external symbol whose
    // address the code loads. Both sit in the code mapping so that every
    // rip-relative displacement onto them fits in 32 bits.
    size_t trampoline_capacity = 4096;
    size_t trampoline_offset = (code_size + 15) & ~size_t(15);
    size_t got_offset = trampoline_offset + trampoline_capacity;
    if (code_size > 0 || !working_obj.functions.empty()) {
        code_size = got_offset + got_slots * 8;
    }

    // Code pages end at system page boundary
    size_t code_pages_size = (code_size > 0) ? ((code_size + page_sz - 1) & ~(page_sz - 1)) : 0;

    // 2. Non-executable data sections (.rodata, .data, .bss, .pdata, .xdata, etc.)
    size_t data_size = 0;
    for (size_t i = 0; i < working_obj.sections.size(); ++i) {
        const auto& sec = working_obj.sections[i];
        if (!is_code_sec[i]) {
            if (sec.alignment > 1) {
                data_size = (data_size + (sec.alignment - 1)) & ~(size_t(sec.alignment) - 1);
            }
            sec_offsets[i] = data_size;
            data_size += sec.data.size();
        }
    }
    size_t data_pages_size = (data_size > 0) ? ((data_size + page_sz - 1) & ~(page_sz - 1)) : 0;

    if (code_pages_size == 0 && data_pages_size == 0) return true;

    // Allocate memory: the data pages directly after the code pages in the
    // SAME mapping wherever the platform allows it (JitMemoryBlock says why:
    // .pdata and Addr32NB are 32-bit offsets from the code base, and a
    // separately placed data block can land below the code or beyond 4 GB,
    // where the truncated offset sends the unwinder into unmapped memory).
    // The hint-placed separate block remains for the MAP_JIT case only.
    uint8_t* data_base = nullptr;
    if (code_pages_size > 0) {
        code_mem_ = JitMemoryBlock(code_pages_size, data_pages_size);
        if (!code_mem_.is_valid()) {
            return false;
        }
        regs_.code_begin = code_mem_.data();
        regs_.code_end = code_mem_.data() + code_mem_.size();
    } else {
        code_mem_.reset();
    }
    // Every way out of the load closes the code's write window: a load that
    // gives up (an unresolved symbol, a relocation out of range) must not
    // leave this thread unable to run JIT code (Apple Silicon's MAP_JIT).
    struct EndWriteOnExit {
        JitMemoryBlock& block;
        ~EndWriteOnExit() { block.end_write(); }
    } end_write_on_exit{code_mem_};

    if (data_pages_size > 0 && code_mem_.is_valid() &&
        code_mem_.size() >= code_pages_size + data_pages_size) {
        data_mem_.reset();
        data_base = code_mem_.data() + code_pages_size;
    } else if (data_pages_size > 0) {
        void* hint = code_mem_.is_valid() ? (code_mem_.data() + code_mem_.size()) : nullptr;
        data_mem_ = DataMemoryBlock(data_pages_size, hint);
        if (!data_mem_.is_valid()) {
            code_mem_.reset();
            return false;
        }
        data_base = data_mem_.data();
    } else {
        data_mem_.reset();
    }

    std::vector<uint8_t*> sec_bases(working_obj.sections.size(), nullptr);
    for (size_t i = 0; i < working_obj.sections.size(); ++i) {
        if (is_code_sec[i]) {
            sec_bases[i] = code_mem_.data() + sec_offsets[i];
        } else {
            sec_bases[i] = data_base ? data_base + sec_offsets[i] : nullptr;
        }
    }

    uint8_t* trampoline_ptr = code_mem_.is_valid() ? (code_mem_.data() + trampoline_offset) : nullptr;
    size_t trampoline_used = 0;
    std::unordered_map<std::string, void*> trampolines;
    uint8_t* got_ptr = code_mem_.is_valid() ? (code_mem_.data() + got_offset) : nullptr;
    size_t got_used = 0;
    std::unordered_map<std::string, uint8_t*> got_slot_of;

    // Copy section data to memory block
    for (size_t i = 0; i < working_obj.sections.size(); ++i) {
        const auto& sec = working_obj.sections[i];
        if (!sec.data.empty() && sec_bases[i]) {
            std::memcpy(sec_bases[i], sec.data.data(), sec.data.size());
        }
        symbol_table_[sec.name] = sec_bases[i];
    }

    // Register symbols
    for (const auto& sym : working_obj.symbols) {
        if (sym.section_index >= 0 && sym.section_index < static_cast<int32_t>(working_obj.sections.size())) {
            symbol_table_[sym.name] = sec_bases[sym.section_index] + sym.value;
        }
    }
    std::unordered_map<std::string_view, const FunctionDebugTable*> debug_table_of;
    for (const auto& dt : working_obj.debug_tables) debug_table_of.emplace(dt.function_name(), &dt);
    for (const auto& fn : working_obj.functions) {
        int32_t text_idx = working_obj.get_section_index(".text");
        if (text_idx >= 0 && sec_bases[text_idx]) {
            symbol_table_[fn.name] = sec_bases[text_idx] + fn.text_offset;
            LoadedFunction loaded;
            loaded.name = fn.name;
            loaded.code = sec_bases[text_idx] + fn.text_offset;
            loaded.size = fn.text_size;
            if (auto it = debug_table_of.find(fn.name); it != debug_table_of.end()) {
                loaded.lines = it->second->line_entries();
            }
            loaded_functions_.push_back(std::move(loaded));
        }
    }

    uint8_t* module_base = code_mem_.is_valid() ? code_mem_.data() : data_mem_.data();

    // Resolve relocations
    for (size_t i = 0; i < working_obj.sections.size(); ++i) {
        const auto& sec = working_obj.sections[i];
        uint8_t* sec_runtime_base = sec_bases[i];
        if (!sec_runtime_base) continue;

        for (const auto& r : sec.relocations) {
            uint8_t* patch_loc = sec_runtime_base + r.offset;
            void* target_addr = nullptr;

            auto it = symbol_table_.find(r.symbol_name);
            if (it != symbol_table_.end()) {
                target_addr = it->second;
            } else {
                target_addr = find_external_symbol(r.symbol_name);
            }

            if (!target_addr) {
                std::cerr << "JIT Error: Unresolved symbol '" << r.symbol_name << "'\n";
                return false;
            }

            switch (r.kind) {
                case object::RelocKind::Plt32: {
                    if (target_.is_aarch64()) {
                        int64_t disp = reinterpret_cast<int64_t>(target_addr) + r.addend - reinterpret_cast<int64_t>(patch_loc);
                        int64_t disp_words = disp >> 2;
                        if (disp_words < -33554432 || disp_words > 33554431) {
                            // Out of 26-bit reach (+-128MB): generate or reuse AArch64 trampoline
                            void* tramp_addr = nullptr;
                            auto tramp_it = trampolines.find(r.symbol_name);
                            if (tramp_it != trampolines.end()) {
                                tramp_addr = tramp_it->second;
                            } else {
                                if (trampoline_ptr && trampoline_used + 16 <= trampoline_capacity) {
                                    uint8_t* t = trampoline_ptr + trampoline_used;
                                    trampoline_used += 16;
                                    // AArch64 trampoline:
                                    // ldr x16, #8 (0x58000050)
                                    // br x16      (0xD61F0200)
                                    // [64-bit target_addr]
                                    *reinterpret_cast<uint32_t*>(t) = 0x58000050u;
                                    *reinterpret_cast<uint32_t*>(t + 4) = 0xD61F0200u;
                                    *reinterpret_cast<uint64_t*>(t + 8) = reinterpret_cast<uint64_t>(target_addr);
                                    trampolines[r.symbol_name] = t;
                                    tramp_addr = t;
                                }
                            }
                            if (tramp_addr) {
                                disp = reinterpret_cast<int64_t>(tramp_addr) + r.addend - reinterpret_cast<int64_t>(patch_loc);
                            }
                        }
                        uint32_t inst = 0;
                        std::memcpy(&inst, patch_loc, 4);
                        const std::string err = object::a64::patch(
                            object::RelocKind::Plt32, inst, reinterpret_cast<uint64_t>(patch_loc),
                            reinterpret_cast<uint64_t>(patch_loc) + static_cast<uint64_t>(disp));
                        if (!err.empty()) {
                            std::cerr << "JIT Error: call to '" << r.symbol_name << "': " << err << "\n";
                            return false;
                        }
                        std::memcpy(patch_loc, &inst, 4);
                    } else {
                        int64_t disp = reinterpret_cast<int64_t>(target_addr) + r.addend - reinterpret_cast<int64_t>(patch_loc);
                        // A call through a word (`call [rip + cell]`,
                        // X64Encoder::call_through) reads the word: a
                        // trampoline in its place would be read as the
                        // address called.
                        if ((disp < INT32_MIN || disp > INT32_MAX) && r.offset >= 2 && patch_loc[-2] == 0xFF &&
                            (patch_loc[-1] == 0x15 || patch_loc[-1] == 0x25)) {
                            std::cerr << "JIT Error: call through '" << r.symbol_name << "' is out of 32-bit range\n";
                            return false;
                        }
                        if (disp < INT32_MIN || disp > INT32_MAX) {
                            // Out of 32-bit reach: generate or reuse a 64-bit indirect jump PLT trampoline
                            void* tramp_addr = nullptr;
                            auto tramp_it = trampolines.find(r.symbol_name);
                            if (tramp_it != trampolines.end()) {
                                tramp_addr = tramp_it->second;
                            } else {
                                if (trampoline_ptr && trampoline_used + 16 <= trampoline_capacity) {
                                    uint8_t* t = trampoline_ptr + trampoline_used;
                                    trampoline_used += 16;
                                    // Emit: FF 25 00 00 00 00 (jmp qword ptr [rip + 0]) ; [64-bit target_addr]
                                    t[0] = 0xFF; t[1] = 0x25;
                                    t[2] = 0x00; t[3] = 0x00; t[4] = 0x00; t[5] = 0x00;
                                    *reinterpret_cast<uint64_t*>(t + 6) = reinterpret_cast<uint64_t>(target_addr);
                                    trampolines[r.symbol_name] = t;
                                    tramp_addr = t;
                                }
                            }
                            if (tramp_addr) {
                                disp = reinterpret_cast<int64_t>(tramp_addr) + r.addend - reinterpret_cast<int64_t>(patch_loc);
                            }
                        }
                        if (disp < INT32_MIN || disp > INT32_MAX) {
                            std::cerr << "JIT Error: call to '" << r.symbol_name
                                      << "' is out of range and the trampoline area is full\n";
                            return false;
                        }
                        *reinterpret_cast<int32_t*>(patch_loc) = static_cast<int32_t>(disp);
                    }
                    break;
                }
                case object::RelocKind::AdrPage21:
                case object::RelocKind::AddLo12:
                case object::RelocKind::LdSt8Lo12:
                case object::RelocKind::LdSt16Lo12:
                case object::RelocKind::LdSt32Lo12:
                case object::RelocKind::LdSt64Lo12:
                case object::RelocKind::LdSt128Lo12:
                case object::RelocKind::GotPage21:
                case object::RelocKind::GotLo12: {
                    // AArch64 instruction relocations. A GOT pair always goes
                    // through a slot this engine owns in the code mapping:
                    // the two halves are patched separately, so relaxing one
                    // on a distance test the other did not see could split
                    // the pair.
                    uint64_t value = reinterpret_cast<uint64_t>(target_addr) + static_cast<uint64_t>(r.addend);
                    if (object::a64::is_got_kind(r.kind)) {
                        uint8_t* slot = nullptr;
                        auto slot_it = got_slot_of.find(r.symbol_name);
                        if (slot_it != got_slot_of.end()) {
                            slot = slot_it->second;
                        } else if (got_ptr && got_used < got_slots) {
                            slot = got_ptr + got_used * 8;
                            ++got_used;
                            *reinterpret_cast<uint64_t*>(slot) = reinterpret_cast<uint64_t>(target_addr);
                            got_slot_of[r.symbol_name] = slot;
                        } else {
                            std::cerr << "JIT Error: no GOT slot for '" << r.symbol_name << "'\n";
                            return false;
                        }
                        value = reinterpret_cast<uint64_t>(slot);
                    }
                    uint32_t inst = 0;
                    std::memcpy(&inst, patch_loc, 4);
                    const std::string err =
                        object::a64::patch(r.kind, inst, reinterpret_cast<uint64_t>(patch_loc), value);
                    if (!err.empty()) {
                        std::cerr << "JIT Error: relocation against '" << r.symbol_name << "': " << err << "\n";
                        return false;
                    }
                    std::memcpy(patch_loc, &inst, 4);
                    break;
                }
                case object::RelocKind::PCRel32: {
                    int64_t disp = reinterpret_cast<int64_t>(target_addr) + r.addend - reinterpret_cast<int64_t>(patch_loc);
                    if (disp < INT32_MIN || disp > INT32_MAX) {
                        std::cerr << "JIT Error: PC-relative reference to '" << r.symbol_name
                                  << "' is out of 32-bit range\n";
                        return false;
                    }
                    *reinterpret_cast<int32_t*>(patch_loc) = static_cast<int32_t>(disp);
                    break;
                }
                case object::RelocKind::Abs64: {
                    uint64_t val = reinterpret_cast<uint64_t>(target_addr) + static_cast<uint64_t>(r.addend);
                    *reinterpret_cast<uint64_t*>(patch_loc) = val;
                    break;
                }
                case object::RelocKind::GotPCRel32: {
                    // Within reach: the load becomes a lea of the symbol
                    // (8B -> 8D, the same relaxation an image writer does
                    // for a defined symbol). Otherwise the address goes into
                    // this symbol's slot and the load reads the slot.
                    const int64_t direct = reinterpret_cast<int64_t>(target_addr) + r.addend -
                                           reinterpret_cast<int64_t>(patch_loc);
                    if (direct >= INT32_MIN && direct <= INT32_MAX && r.offset >= 2 &&
                        patch_loc[-2] == 0x8B) {
                        patch_loc[-2] = 0x8D;
                        *reinterpret_cast<int32_t*>(patch_loc) = static_cast<int32_t>(direct);
                        break;
                    }
                    uint8_t* slot = nullptr;
                    auto slot_it = got_slot_of.find(r.symbol_name);
                    if (slot_it != got_slot_of.end()) {
                        slot = slot_it->second;
                    } else if (got_ptr && got_used < got_slots) {
                        slot = got_ptr + got_used * 8;
                        ++got_used;
                        *reinterpret_cast<uint64_t*>(slot) = reinterpret_cast<uint64_t>(target_addr);
                        got_slot_of[r.symbol_name] = slot;
                    } else {
                        std::cerr << "JIT Error: no GOT slot for '" << r.symbol_name << "'\n";
                        return false;
                    }
                    int64_t disp = reinterpret_cast<int64_t>(slot) + r.addend - reinterpret_cast<int64_t>(patch_loc);
                    *reinterpret_cast<int32_t*>(patch_loc) = static_cast<int32_t>(disp);
                    break;
                }
                case object::RelocKind::SecRel32:
                case object::RelocKind::Addr32NB: {
                    int64_t rva = reinterpret_cast<int64_t>(target_addr) + r.addend - reinterpret_cast<int64_t>(module_base);
                    if (r.kind == object::RelocKind::Addr32NB && (rva < 0 || rva > int64_t(UINT32_MAX)) &&
                        target_.is_x64() && r.addend == 0) {
                        // An image-relative reference to host code outside
                        // the JIT image (the SEH personality in .xdata): it
                        // goes through a jump thunk inside the image. Truncated,
                        // it sent the OS dispatcher to a wrong address.
                        void* tramp_addr = nullptr;
                        if (auto tramp_it = trampolines.find(r.symbol_name); tramp_it != trampolines.end()) {
                            tramp_addr = tramp_it->second;
                        } else if (trampoline_ptr && trampoline_used + 16 <= trampoline_capacity) {
                            uint8_t* t = trampoline_ptr + trampoline_used;
                            trampoline_used += 16;
                            t[0] = 0xFF; t[1] = 0x25;
                            t[2] = 0x00; t[3] = 0x00; t[4] = 0x00; t[5] = 0x00;
                            *reinterpret_cast<uint64_t*>(t + 6) = reinterpret_cast<uint64_t>(target_addr);
                            trampolines[r.symbol_name] = t;
                            tramp_addr = t;
                        }
                        if (tramp_addr) rva = reinterpret_cast<int64_t>(tramp_addr) - reinterpret_cast<int64_t>(module_base);
                    }
                    if (r.kind == object::RelocKind::Addr32NB && (rva < 0 || rva > int64_t(UINT32_MAX))) {
                        std::cerr << "JIT Error: image-relative reference to '" << r.symbol_name
                                  << "' is outside the JIT image's 4 GB range\n";
                        return false;
                    }
                    *reinterpret_cast<uint32_t*>(patch_loc) = static_cast<uint32_t>(rva);
                    break;
                }
                case object::RelocKind::Abs32: {
                    uint32_t val = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(target_addr) + static_cast<uintptr_t>(r.addend));
                    *reinterpret_cast<uint32_t*>(patch_loc) = val;
                    break;
                }
                case object::RelocKind::SecIdx: {
                    *reinterpret_cast<uint16_t*>(patch_loc) = 1;
                    break;
                }
            }
        }
    }

    // Register and relocate Stack Maps
    stack_maps_ = working_obj.stack_maps;
    int32_t text_idx = working_obj.get_section_index(".text");
    if (text_idx >= 0 && sec_bases[text_idx]) {
        regs_.text_base = sec_bases[text_idx];
        uintptr_t text_base = reinterpret_cast<uintptr_t>(regs_.text_base);
        stack_maps_.relocate(text_base);
        // One name index for the whole load: register_function_address
        // searches the maps linearly, which made loading a module of many
        // functions quadratic. The first map of a name wins, as there.
        std::unordered_map<std::string, size_t> map_of;
        map_of.reserve(stack_maps_.size());
        for (size_t i = 0; i < stack_maps_.size(); ++i) {
            map_of.emplace(stack_maps_.functions()[i].function_name, i);
        }
        for (const auto& fn : working_obj.functions) {
            uintptr_t fn_addr = reinterpret_cast<uintptr_t>(sec_bases[text_idx] + fn.text_offset);
            auto it = map_of.find(fn.name);
            if (it == map_of.end()) {
                stack_maps_.register_function_address(fn.name, fn_addr, static_cast<uint32_t>(fn.text_size));
                map_of.emplace(fn.name, stack_maps_.size() - 1);
                continue;
            }
            FunctionStackMap& m = stack_maps_.functions()[it->second];
            m.function_address = fn_addr;
            if (fn.text_size > 0) m.code_size = static_cast<uint32_t>(fn.text_size);
        }
    } else {
        regs_.text_base = module_base;
    }

    // Windows SEH / DWARF .eh_frame Registration
    if (target_.is_windows()) {
        register_seh_tables(working_obj, module_base);
    } else {
        auto eh_it = symbol_table_.find(".eh_frame");
        if (eh_it != symbol_table_.end() && eh_it->second) {
            const auto* eh_sec = working_obj.get_section(".eh_frame");
            size_t eh_size = eh_sec ? eh_sec->data.size() : 0;
            register_eh_frame(static_cast<uint8_t*>(eh_it->second), eh_size);
        }
    }
    // Loading code does not touch any thread's active maps (a background
    // compile would retarget the compiling thread's GC at the new module
    // alone): the code registry makes the maps found wherever the code runs.
    regs_.stack_maps = register_code_stack_maps(stack_maps_);

    // Register Resume Tables and Patch Sites
    resume_tables_ = working_obj.resume_tables;
    patch_sites_ = working_obj.patch_sites;
    exception_tables_ = working_obj.exception_tables;
    site_trampolines_.clear();
    far_trampoline_next_ = trampoline_ptr ? trampoline_ptr + trampoline_used : nullptr;
    far_trampoline_end_ = trampoline_ptr ? trampoline_ptr + trampoline_capacity : nullptr;

    if (regs_.text_base) {
        for (const auto& fn : working_obj.functions) {
            if (fn.text_size > 0) {
                uintptr_t fn_addr = reinterpret_cast<uintptr_t>(regs_.text_base) + fn.text_offset;
                runtime::get_global_exception_registry().register_function_mapping(
                    fn_addr,
                    fn.text_size,
                    fn.exception_table
                );
                regs_.exception_fns.push_back(fn_addr);
            }
        }
    }

    // W^X: the code pages go from read-write to read-execute; the data pages
    // after them stay read-write.
    if (code_mem_.is_valid() && !code_mem_.make_executable_read_only(code_pages_size)) {
        std::cerr << "JIT Error: could not make the code pages executable\n";
        return false;
    }
    // Named for profilers, debuggers and crash reports, until release().
    if (!loaded_functions_.empty() && code_mem_.is_valid()) {
        std::vector<debug::JitCodeRange> ranges;
        ranges.reserve(loaded_functions_.size());
        for (const auto& f : loaded_functions_) ranges.push_back({f.name, f.code, f.size});
        regs_.debug_code = debug::register_jit_code(code_tier_, ranges.data(), ranges.size());
    }
    return true;
}

void* JitExecutionEngine::get_symbol_address(std::string_view name) const {
    auto it = symbol_table_.find(name);
    if (it != symbol_table_.end()) {
        return it->second;
    }
    return find_external_symbol(std::string(name));
}

// RtlAddFunctionTable takes the native RUNTIME_FUNCTION: 12 bytes on x64,
// 8 on ARM64, matching the .pdata each target's builder emits.
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__) || defined(_M_ARM64) || defined(__aarch64__))
#define BRASS_JIT_SEH_REGISTRATION 1
#endif

void JitExecutionEngine::register_seh_tables(const object::ObjectFile& obj, uint8_t* base_ptr) {
#if defined(BRASS_JIT_SEH_REGISTRATION)
    regs_.release_seh_tables();
    int32_t pdata_idx = obj.get_section_index(".pdata");
    if (pdata_idx != object::SECTION_UNDEF) {
        const auto& pdata_sec = obj.sections[pdata_idx];
        if (!pdata_sec.data.empty()) {
            auto it = symbol_table_.find(".pdata");
            if (it != symbol_table_.end()) {
                regs_.pdata_table = it->second;
                regs_.pdata_count = pdata_sec.data.size() / sizeof(RUNTIME_FUNCTION);
                regs_.code_base = reinterpret_cast<uintptr_t>(base_ptr);
                RtlAddFunctionTable(
                    reinterpret_cast<PRUNTIME_FUNCTION>(regs_.pdata_table),
                    static_cast<DWORD>(regs_.pdata_count),
                    static_cast<DWORD64>(regs_.code_base)
                );
                debug::register_jit_unwind_table(regs_.pdata_table, static_cast<uint32_t>(regs_.pdata_count),
                                                 regs_.code_base);
            }
        }
    }
#else
    (void)obj;
    (void)base_ptr;
#endif
}

#if !defined(_WIN32)
// The unwinder's dynamic registration interface (libgcc, and libunwind on
// Apple platforms).
extern "C" void __register_frame(void*);
extern "C" void __deregister_frame(void*);
#endif

void JitExecutionEngine::register_eh_frame(uint8_t* eh_frame, size_t eh_size) {
    regs_.release_eh_frame();
#if !defined(_WIN32)
    // Frames are only described to this process's unwinder when this process
    // can run the code.
    const Target host = Target::host();
    if (target_.is_aarch64() != host.is_aarch64() || target_.is_windows()) return;
#if defined(__APPLE__)
    if (has_apple_dynamic_unwind()) {
        const void* code_start = regs_.text_base ? regs_.text_base : (code_mem_.is_valid() ? code_mem_.data() : nullptr);
        // The range ends where the block ends: text_base sits past the
        // block's start by the padding and cache color (take_code_color),
        // and a range that ran on by that much would cover the start of the
        // next block, whose PCs would then find this load's .eh_frame first.
        size_t code_size = 0;
        if (code_start && code_mem_.is_valid()) {
            const uint8_t* end = code_mem_.data() + code_mem_.size();
            const uint8_t* start = static_cast<const uint8_t*>(code_start);
            if (start >= code_mem_.data() && start < end) code_size = static_cast<size_t>(end - start);
        }
        if (code_start && code_size > 0 && register_apple_dynamic_unwind(code_start, code_size, eh_frame, eh_size)) {
            return;
        }
    }
    // Apple's libunwind registers a single FDE per call.
    uint8_t* p = eh_frame;
    for (;;) {
        uint32_t len = 0;
        std::memcpy(&len, p, 4);
        if (len == 0) break;
        if (len == 0xFFFFFFFFu) {
            throw std::runtime_error("JIT .eh_frame uses a 64-bit length, which it never emits");
        }
        uint32_t cie_id = 0;
        std::memcpy(&cie_id, p + 4, 4);
        if (cie_id != 0) {
            __register_frame(p);
            brass_note_unwind_info_changed();
            regs_.fdes.push_back(p);
        }
        p += 4 + len;
    }
#else
    (void)eh_size;
    // libgcc takes the whole zero-terminated section.
    __register_frame(eh_frame);
    brass_note_unwind_info_changed();
    regs_.fdes.push_back(eh_frame);
#endif
#else
    (void)eh_frame;
    (void)eh_size;
#endif
}

void JitExecutionEngine::LoadRegistrations::release_eh_frame() noexcept {
#if !defined(_WIN32)
#if defined(__APPLE__)
    if (text_base) {
        unregister_apple_dynamic_unwind(text_base);
    }
#endif
    for (auto it = fdes.rbegin(); it != fdes.rend(); ++it) {
        __deregister_frame(*it);
        brass_note_unwind_info_changed();
    }
#endif
    fdes.clear();
}

void JitExecutionEngine::LoadRegistrations::release_seh_tables() noexcept {
#if defined(BRASS_JIT_SEH_REGISTRATION)
    if (pdata_table) {
        debug::unregister_jit_unwind_table(pdata_table);
        RtlDeleteFunctionTable(reinterpret_cast<PRUNTIME_FUNCTION>(pdata_table));
    }
#endif
    pdata_table = nullptr;
    pdata_count = 0;
    code_base = 0;
}



const runtime::FunctionResumeTable* JitExecutionEngine::get_resume_table(std::string_view fn_name) const noexcept {
    return resume_tables_.get_table(fn_name);
}

void* JitExecutionEngine::get_resume_target_address(std::string_view fn_name, uint32_t resume_id) const {
    void* fn_addr = get_symbol_address(fn_name);
    if (!fn_addr) return nullptr;
    const auto* table = get_resume_table(fn_name);
    if (!table) return nullptr;
    return table->get_target_address(fn_addr, resume_id);
}

bool JitExecutionEngine::patch_const32(std::string_view site_name, int32_t new_val) {
    if (!regs_.text_base) return false;
    bool ok = patch_sites_.patch_const32(regs_.text_base, site_name, new_val);
#if defined(_WIN32)
    if (ok && code_mem_.data()) {
        FlushInstructionCache(GetCurrentProcess(), code_mem_.data(), code_mem_.size());
    }
#endif
    return ok;
}

bool JitExecutionEngine::patch_const64(std::string_view site_name, int64_t new_val) {
    if (!regs_.text_base) return false;
    bool ok = patch_sites_.patch_const64(regs_.text_base, site_name, new_val);
#if defined(_WIN32)
    if (ok && code_mem_.data()) {
        FlushInstructionCache(GetCurrentProcess(), code_mem_.data(), code_mem_.size());
    }
#endif
    return ok;
}

// A call site's own trampoline: jmp [rip+2], two pad bytes, then the 8-byte
// target, aligned so that a retarget is one aligned 8-byte store.
bool JitExecutionEngine::patch_call_far(std::string_view site_name, const void* new_target) {
    const runtime::PatchSite* site = patch_sites_.find_site(site_name);
    if (!site || site->kind != runtime::PatchKind::Call) return false;
    if (auto it = site_trampolines_.find(std::string(site_name)); it != site_trampolines_.end()) {
        return brass_patch_const64(it->second + 8, static_cast<int64_t>(reinterpret_cast<uintptr_t>(new_target)));
    }
    if (!far_trampoline_next_ || far_trampoline_next_ + 16 > far_trampoline_end_) return false;
    uint8_t* t = far_trampoline_next_;
    static constexpr uint8_t kJmpRipPlus2[8] = {0xFF, 0x25, 0x02, 0x00, 0x00, 0x00, 0xCC, 0xCC};
    int64_t jmp_word = 0;
    std::memcpy(&jmp_word, kJmpRipPlus2, sizeof(jmp_word));
    // The target first: nothing reaches the trampoline until the call is
    // patched onto it below.
    if (!brass_patch_const64(t + 8, static_cast<int64_t>(reinterpret_cast<uintptr_t>(new_target))) ||
        !brass_patch_const64(t, jmp_word)) {
        return false;
    }
    if (!patch_sites_.patch_call(runtime::CodeArch::X64, regs_.text_base, site_name, t)) return false;
    far_trampoline_next_ += 16;
    site_trampolines_.emplace(std::string(site_name), t);
    return true;
}

bool JitExecutionEngine::patch_call(std::string_view site_name, const void* new_target) {
    if (!regs_.text_base) return false;
    const runtime::CodeArch arch = target_.is_aarch64() ? runtime::CodeArch::AArch64 : runtime::CodeArch::X64;
    // An x64 call's rel32 reaches +-2 GiB; a host function beyond that (a PIE
    // executable's code seen from an mmap'd JIT region on Linux) is reached
    // through the site's own trampoline. A site already sent through one
    // keeps it.
    bool ok = arch == runtime::CodeArch::X64 && site_trampolines_.count(std::string(site_name))
                  ? patch_call_far(site_name, new_target)
                  : patch_sites_.patch_call(arch, regs_.text_base, site_name, new_target);
    if (!ok && arch == runtime::CodeArch::X64) ok = patch_call_far(site_name, new_target);
#if defined(_WIN32)
    if (ok && code_mem_.data()) {
        FlushInstructionCache(GetCurrentProcess(), code_mem_.data(), code_mem_.size());
    }
#endif
    return ok;
}

bool JitExecutionEngine::patch_call(std::string_view site_name, std::string_view new_target_fn) {
    void* target_addr = get_symbol_address(new_target_fn);
    if (!target_addr) return false;
    return patch_call(site_name, target_addr);
}

runtime::MultiTierPipeline* JitExecutionEngine::multi_tier_pipeline() noexcept {
    return &runtime::MultiTierPipeline::instance();
}

const runtime::MultiTierPipeline* JitExecutionEngine::multi_tier_pipeline() const noexcept {
    return &runtime::MultiTierPipeline::instance();
}

void JitExecutionEngine::set_multi_tier_enabled(bool enabled) {
    if (enabled) runtime::MultiTierPipeline::instance().initialize();
    else runtime::MultiTierPipeline::instance().shutdown();
}

bool JitExecutionEngine::is_multi_tier_enabled() const noexcept {
    return runtime::MultiTierPipeline::instance().is_initialized();
}

} // namespace brass::codegen
