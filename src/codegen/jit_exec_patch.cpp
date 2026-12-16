#include <brass/codegen/jit_exec.hpp>
#include <brass/codegen/jit_unwind_apple.hpp>
#include <brass/debug/jit_unwind_registry.hpp>
#include <brass/gc/native_unwind.hpp>
#include <brass/object/coff_writer.hpp>
#include <brass/runtime/multi_tier_pipeline.hpp>
#include <brass/runtime/patcher.hpp>
#include <brass/runtime/resume_table.hpp>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace brass::codegen {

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
std::mutex& eh_frame_registration_mutex() noexcept;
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
    {
        std::lock_guard<std::mutex> lock(eh_frame_registration_mutex());
        __register_frame(eh_frame);
        brass_note_unwind_info_changed();
    }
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
    if (!fdes.empty()) {
        std::lock_guard<std::mutex> lock(eh_frame_registration_mutex());
        for (auto it = fdes.rbegin(); it != fdes.rend(); ++it) {
            __deregister_frame(*it);
            brass_note_unwind_info_changed();
        }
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
