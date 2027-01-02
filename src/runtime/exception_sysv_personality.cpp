// brass_sysv_personality: the personality routine the .eh_frame CIE of
// generated code names off Windows (ElfCfiBuilder, and the baseline tier's
// own CIE). It is the SysV counterpart of brass_seh_personality.
//
// Generated code's landing pads catch brass values. A helper or host
// function called from generated code raises into its caller's pads by
// throwing a C++ `BrassException(v)`; the Itanium unwinder carries it up
// through the C++ frames in between (running their destructors) and asks
// this routine at each generated frame whether the call site has a pad. The
// pad comes from the frame's LSDA (emit_sysv_lsda: gcc's layout with a uleb128
// call-site table, with udata4 accepted for compatibility, and no type table) when the FDE names one, and otherwise
// from the JIT registry, which holds every in-process function's table. The
// frame is entered at the pad with the value in the return register (RAX /
// X0) and its callee-saved registers restored by the unwinder, exactly as
// brass_jump_to_landing_pad enters one. Every other exception passes through:
// a generated frame has nothing of its own to clean up.

#include <brass/runtime/exception.hpp>

#if !defined(_WIN32) && (defined(__x86_64__) || defined(__aarch64__))
#include <cstdint>
#include <cstring>
#include <typeinfo>
#include <unwind.h>

extern "C" {
void* __cxa_begin_catch(void*) noexcept;
void __cxa_end_catch();
}

namespace brass::runtime {

namespace {

// Itanium C++ ABI exception classes: "GNUCC++\0" (libstdc++) and
// "CLNGC++\0" (libc++abi); a last byte of 1 marks a dependent exception
// (std::rethrow_exception), whose header points at the primary one's object.
constexpr uint64_t kGnuCxx = 0x474E5543432B2B00ull;
constexpr uint64_t kClangCxx = 0x434C4E47432B2B00ull;

// Negative offsets from _Unwind_Exception to fields in the exception header.
//
// In both libstdc++ (GNU, kGnuCxx) and libc++abi (Apple Clang / LLVM, kClangCxx)
// on 64-bit systems, exactly 10 pointer words (80 bytes) precede _Unwind_Exception:
// exceptionDestructor (1), unexpectedHandler (2), terminateHandler (3),
// nextException (4), handlerCount/handlerSwitchValue (5), actionRecord (6),
// languageSpecificData (7), catchTemp (8), adjustedPtr (9), and directly before
// them at offset -10 * sizeof(void*) is exceptionType.
//
// In dependent exceptions (__cxa_dependent_exception):
// - In libstdc++, primaryException is at offset -10 * sizeof(void*).
// - In libc++abi, primaryException is at offset -11 * sizeof(void*) (before exceptionType).
const void* read_ptr_at_negative_offset(const _Unwind_Exception* ue, size_t offset_bytes) {
    const auto* p = reinterpret_cast<const char*>(ue) - offset_bytes;
    const void* v = nullptr;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// The value a C++ BrassException carries, when `ue` is one.
bool cxx_brass_exception_bits(uint64_t cls, const _Unwind_Exception* ue, uint64_t& bits) {
    const uint64_t kind = cls & ~uint64_t{0xFF};
    const uint64_t last = cls & 0xFF;
    if ((kind != kGnuCxx && kind != kClangCxx) || last > 1) return false;
    const _Unwind_Exception* primary = ue;
    if (last == 1) {
        // A dependent header's primaryException field points to the primary
        // thrown object, which follows the primary header's _Unwind_Exception.
        const size_t dep_offset = (kind == kClangCxx) ? 11 * sizeof(void*) : 10 * sizeof(void*);
        const auto* object = static_cast<const _Unwind_Exception*>(read_ptr_at_negative_offset(ue, dep_offset));
        if (!object) return false;
        primary = object - 1;
    }
    const size_t type_offset = 10 * sizeof(void*);
    const auto* type = static_cast<const std::type_info*>(read_ptr_at_negative_offset(primary, type_offset));
    if (!type) return false;
    if (*type != typeid(BrassException)) {
        const char* n1 = type->name();
        const char* n2 = typeid(BrassException).name();
        if (n1 && n1[0] == '*') ++n1;
        if (n2 && n2[0] == '*') ++n2;
        if (!n1 || !n2 || std::strcmp(n1, n2) != 0) return false;
    }
    const auto* thrown = reinterpret_cast<const BrassException*>(primary + 1);
    bits = thrown->value().raw();
    return true;
}

bool read_u32(const uint8_t*& p, const uint8_t* end, uint32_t& out) {
    if (static_cast<size_t>(end - p) < 4) return false;
    std::memcpy(&out, p, 4);
    p += 4;
    return true;
}

bool read_uleb(const uint8_t*& p, const uint8_t* end, uint64_t& out) {
    uint64_t v = 0;
    unsigned shift = 0;
    uint8_t b = 0;
    do {
        if (end != nullptr && p >= end) return false;
        if (shift >= 64) return false;
        b = *p++;
        const uint64_t payload = static_cast<uint64_t>(b & 0x7F);
        if (shift == 63 && payload > 1) return false;
        v |= payload << shift;
        shift += 7;
    } while (b & 0x80);
    out = v;
    return true;
}

// The pad for the call at function offset `call_off`, from a brass LSDA;
// 0 when the call lies in no scope.
uintptr_t pad_from_lsda(const uint8_t* lsda, uintptr_t fn_start, uintptr_t call_off) {
    constexpr uint8_t kOmit = 0xFF, kUleb128 = 0x01, kUdata4 = 0x03;
    const uint8_t* p = lsda;
    if (*p++ != kOmit) return 0;        // LPStart: always the function start
    uint64_t ttype_off = 0;
    if (*p++ != kOmit && !read_uleb(p, nullptr, ttype_off)) return 0;  // TType: unused by brass pads
    const uint8_t cs_enc = *p++;
    if (cs_enc != kUleb128 && cs_enc != kUdata4) return 0;
    uint64_t table_len = 0;
    if (!read_uleb(p, nullptr, table_len)) return 0;
    if (table_len > UINTPTR_MAX - reinterpret_cast<uintptr_t>(p)) return 0;
    const uint8_t* end = p + table_len;
    while (p < end) {
        uint64_t start = 0, len = 0, lp = 0, action = 0;
        if (cs_enc == kUleb128) {
            if (!read_uleb(p, end, start) || !read_uleb(p, end, len) || !read_uleb(p, end, lp)) return 0;
        } else {
            uint32_t s32 = 0, l32 = 0, lp32 = 0;
            if (!read_u32(p, end, s32) || !read_u32(p, end, l32) || !read_u32(p, end, lp32)) return 0;
            start = s32; len = l32; lp = lp32;
        }
        if (!read_uleb(p, end, action)) return 0;  // action
        if (call_off >= start && (call_off - start) < len) {
            return lp ? fn_start + lp : 0;
        }
    }
    return 0;
}

uintptr_t landing_pad_for(_Unwind_Context* ctx) {
    int before = 0;
    uintptr_t ip = _Unwind_GetIPInfo(ctx, &before);
    if (ip == 0) return 0;
#if defined(__aarch64__)
    ip &= (uintptr_t{1} << 48) - 1;
#endif
    const uintptr_t call_ip = before ? ip : ip - 1;
    if (const auto* lsda = reinterpret_cast<const uint8_t*>(_Unwind_GetLanguageSpecificData(ctx))) {
        uintptr_t fn_start = _Unwind_GetRegionStart(ctx);
#if defined(__aarch64__)
        fn_start &= (uintptr_t{1} << 48) - 1;
#endif
        return call_ip >= fn_start ? pad_from_lsda(lsda, fn_start, call_ip - fn_start) : 0;
    }
    uintptr_t fn_start = 0;
    const ExceptionScopeEntry* scope =
        get_global_exception_registry().find_scope_by_pc(call_ip + 1, &fn_start, nullptr);
    return scope ? fn_start + scope->landing_pad_offset : 0;
}

constexpr int kReturnReg = 0;   // DWARF register 0: rax on x86-64, x0 on AArch64

} // namespace

extern "C" int brass_default_sysv_personality(int version, int actions, uint64_t exception_class,
                                      void* exception_object, void* context) {
    if (version != 1) return _URC_FATAL_PHASE1_ERROR;
    auto* ue = static_cast<_Unwind_Exception*>(exception_object);
    auto* ctx = static_cast<_Unwind_Context*>(context);
    if (!ue || !ctx || (actions & _UA_FORCE_UNWIND)) return _URC_CONTINUE_UNWIND;

    uint64_t bits = 0;
    if (!cxx_brass_exception_bits(exception_class, ue, bits)) return _URC_CONTINUE_UNWIND;
    const uintptr_t pad = landing_pad_for(ctx);
    if (!pad) return _URC_CONTINUE_UNWIND;
    if (actions & _UA_SEARCH_PHASE) return _URC_HANDLER_FOUND;
    if (!(actions & _UA_HANDLER_FRAME)) return _URC_CONTINUE_UNWIND;

    // This frame catches it: the C++ exception is finished with here (the
    // pad holds its value), so it is caught and released as a C++ handler
    // would, which also keeps std::uncaught_exceptions() right.
    __cxa_begin_catch(ue);
    __cxa_end_catch();
    brass_set_current_exception(HostValue::from_raw(bits));
    _Unwind_SetGR(ctx, kReturnReg, static_cast<uintptr_t>(bits));
    _Unwind_SetIP(ctx, pad);
    return _URC_INSTALL_CONTEXT;
}

} // namespace brass::runtime

#else

namespace brass::runtime {

// No Itanium unwinder here: nothing names this personality, and it lands
// nothing (8 is _URC_CONTINUE_UNWIND).
extern "C" int brass_default_sysv_personality(int, int, uint64_t, void*, void*) {
    return 8;
}

} // namespace brass::runtime

#endif
