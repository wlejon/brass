// Native frame stepping off Windows (native_unwind.hpp). On Linux and the
// other ELF hosts, each step reads the frame's FDE from the unwinder
// (_Unwind_Find_FDE: the registered .eh_frame of generated code first, then
// every loaded image's) and runs its call-frame program up to the frame's pc,
// following the CFA, the frame-pointer register and the return address; the
// callee-saved registers the walk does not need are not tracked. On Apple
// platforms libunwind steps a cursor set to the frame, which reads compact
// unwind entries as well as DWARF.

#include <brass/gc/native_unwind.hpp>

#if defined(BRASS_NATIVE_UNWIND)

#include <atomic>
#include <cstddef>
#include <cstring>
#include <dlfcn.h>
#if !defined(__APPLE__)
#include <link.h>
#endif
#include <new>
#include <unwind.h>
#if defined(__APPLE__)
#include <algorithm>
#include <atomic>
#include <iterator>
#include <libunwind.h>
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#include <mutex>
#include <vector>
#endif

namespace brass {

namespace {

#if defined(__aarch64__)
constexpr unsigned kSpReg = 31;
constexpr unsigned kFpReg = 29;
#else
constexpr unsigned kSpReg = 7;   // rsp
constexpr unsigned kFpReg = 6;   // rbp
#endif

uintptr_t load_word(uintptr_t addr) noexcept {
    uintptr_t v = 0;
    std::memcpy(&v, reinterpret_cast<const void*>(addr), sizeof(v));
    return v;
}

// Code no unwind information describes keeps a frame record ([fp] the
// caller's frame pointer, [fp + 8] the return address), as generated code
// and brass's stubs do.
bool step_by_frame_record(NativeUnwindFrame& f) noexcept {
    if (f.fp == 0 || (f.fp % 8) != 0 || f.fp < f.sp) return false;
    uintptr_t ra = load_word(f.fp + 8);
    if (ra == 0) return false;
#if defined(__aarch64__)
    ra &= (uintptr_t{1} << 48) - 1;
#endif
    const uintptr_t next_fp = load_word(f.fp);
    f.sp = f.fp + 16;
    f.fp = next_fp;
    f.ip = ra;
    return true;
}

#if !defined(__APPLE__)

} // namespace

namespace detail {
const void* find_fde(uintptr_t pc, uintptr_t& function_start) noexcept;  // native_unwind_fde.cpp
} // namespace detail

namespace {

struct Reader {
    const uint8_t* p;
    const uint8_t* end;
    bool ok = true;

    bool need(size_t n) noexcept {
        if (!ok || static_cast<size_t>(end - p) < n) ok = false;
        return ok;
    }
    uint8_t u8() noexcept { return need(1) ? *p++ : 0; }
    uint64_t fixed(size_t n) noexcept {
        if (!need(n)) return 0;
        uint64_t v = 0;
        std::memcpy(&v, p, n);  // little-endian hosts only
        p += n;
        return v;
    }
    uint64_t uleb() noexcept {
        uint64_t v = 0;
        unsigned shift = 0;
        for (;;) {
            if (!need(1)) return 0;
            const uint8_t b = *p++;
            if (shift < 64) v |= static_cast<uint64_t>(b & 0x7F) << shift;
            shift += 7;
            if (!(b & 0x80)) return v;
        }
    }
    int64_t sleb() noexcept {
        int64_t v = 0;
        unsigned shift = 0;
        uint8_t b = 0;
        do {
            if (!need(1)) return 0;
            b = *p++;
            if (shift < 64) v |= static_cast<int64_t>(b & 0x7F) << shift;
            shift += 7;
        } while (b & 0x80);
        if (shift < 64 && (b & 0x40)) v |= -(int64_t{1} << shift);
        return v;
    }
    void skip(size_t n) noexcept {
        if (need(n)) p += n;
    }
};

// The size of a pointer in encoding `enc` (DW_EH_PE_*), 0 for a LEB128.
size_t encoded_size(uint8_t enc) noexcept {
    switch (enc & 0x0F) {
    case 0x00: return sizeof(void*);  // absptr
    case 0x02: case 0x0A: return 2;   // udata2 / sdata2
    case 0x03: case 0x0B: return 4;   // udata4 / sdata4
    case 0x04: case 0x0C: return 8;   // udata8 / sdata8
    default: return 0;                // uleb128 / sleb128
    }
}

void skip_encoded(Reader& r, uint8_t enc) noexcept {
    if (enc == 0xFF) return;  // omit
    const size_t n = encoded_size(enc);
    if (n) r.skip(n);
    else r.uleb();
}

// How the caller's value of one register is recovered.
// A DWARF expression inside the CFI, which lives as long as its image does.
struct Expr {
    const uint8_t* p = nullptr;
    uint64_t len = 0;
};

struct Rule {
    enum Kind : uint8_t { Same, Undefined, Offset, ValOffset, Register, Expression, ValExpression };
    Kind kind = Same;
    int64_t value = 0;  // the CFA offset, or the register
    Expr expr;          // Expression / ValExpression

    Rule() = default;
    Rule(Kind k, int64_t v, Expr e = {}) noexcept : kind(k), value(v), expr(e) {}
};

struct Row {
    unsigned cfa_reg = kSpReg;
    int64_t cfa_offset = 0;
    bool cfa_ok = true;
    // A CFA computed by an expression (DW_CFA_def_cfa_expression), as GCC
    // describes a function that realigns its stack: the CFA is then loaded
    // from the frame (`breg6 -40; deref`), not a register plus an offset.
    bool cfa_is_expr = false;
    Expr cfa_expr;
    Rule fp;
    Rule ra;
    bool ra_signed = false;  // AArch64 pointer authentication
};

struct Cie {
    uint64_t code_align = 1;
    int64_t data_align = 1;
    unsigned ra_reg = 0;
    uint8_t fde_encoding = 0;
    bool has_z = false;
    const uint8_t* instructions = nullptr;
    const uint8_t* end = nullptr;
};

bool parse_cie(const uint8_t* cie, Cie& out) noexcept {
    uint32_t len = 0;
    std::memcpy(&len, cie, 4);
    if (len == 0 || len == 0xFFFFFFFFu) return false;
    Reader r{cie + 4, cie + 4 + len};
    if (r.fixed(4) != 0) return false;  // CIE id
    const uint8_t version = r.u8();
    const char* aug = reinterpret_cast<const char*>(r.p);
    const size_t aug_len = strnlen(aug, static_cast<size_t>(r.end - r.p));
    r.skip(aug_len + 1);
    if (aug[0] != '\0' && aug[0] != 'z') return false;  // pre-'z' augmentations
    out.code_align = r.uleb();
    out.data_align = r.sleb();
    out.ra_reg = version == 1 ? r.u8() : static_cast<unsigned>(r.uleb());
    if (aug[0] == 'z') {
        out.has_z = true;
        const uint64_t data_len = r.uleb();
        const uint8_t* data_end = r.p + data_len;
        for (size_t i = 1; i < aug_len && r.ok && r.p < data_end; ++i) {
            switch (aug[i]) {
            case 'R': out.fde_encoding = r.u8(); break;
            case 'L': r.u8(); break;
            case 'P': skip_encoded(r, r.u8()); break;
            default: break;  // 'S', 'B', 'G': no data
            }
        }
        r.p = data_end;
    }
    out.instructions = r.p;
    out.end = r.end;
    return r.ok && r.p <= r.end;
}

void set_rule(Row& row, const Cie& cie, uint64_t reg, Rule rule) noexcept {
    if (reg == kFpReg) row.fp = rule;
    if (reg == cie.ra_reg) row.ra = rule;
}

void restore_rule(Row& row, const Row& initial, const Cie& cie, uint64_t reg) noexcept {
    if (reg == kFpReg) row.fp = initial.fp;
    if (reg == cie.ra_reg) row.ra = initial.ra;
}

// Runs one call-frame program over `row` until the location passes
// `target`. False on an instruction it does not know, or a stack of
// remembered rows too deep.
bool run_cfa_program(const uint8_t* p, const uint8_t* end, const Cie& cie, uintptr_t& loc,
                     uintptr_t target, Row& row, const Row& initial) noexcept {
    constexpr int kMaxRemembered = 16;
    Row remembered[kMaxRemembered];
    int depth = 0;
    Reader r{p, end};
    auto advance = [&](uint64_t delta) {
        loc += static_cast<uintptr_t>(delta * cie.code_align);
        return loc <= target;
    };
    while (r.ok && r.p < r.end) {
        const uint8_t op = r.u8();
        switch (op & 0xC0) {
        case 0x40:  // advance_loc
            if (!advance(op & 0x3F)) return true;
            continue;
        case 0x80:  // offset
            set_rule(row, cie, op & 0x3F, {Rule::Offset, static_cast<int64_t>(r.uleb()) * cie.data_align});
            continue;
        case 0xC0:  // restore
            restore_rule(row, initial, cie, op & 0x3F);
            continue;
        default: break;
        }
        switch (op) {
        case 0x00: break;  // nop
        case 0x02: if (!advance(r.fixed(1))) return true; break;
        case 0x03: if (!advance(r.fixed(2))) return true; break;
        case 0x04: if (!advance(r.fixed(4))) return true; break;
        case 0x05: {  // offset_extended
            const uint64_t reg = r.uleb();
            set_rule(row, cie, reg, {Rule::Offset, static_cast<int64_t>(r.uleb()) * cie.data_align});
            break;
        }
        case 0x06: restore_rule(row, initial, cie, r.uleb()); break;           // restore_extended
        case 0x07: set_rule(row, cie, r.uleb(), {Rule::Undefined, 0}); break;  // undefined
        case 0x08: set_rule(row, cie, r.uleb(), {Rule::Same, 0}); break;       // same_value
        case 0x09: {  // register
            const uint64_t reg = r.uleb();
            set_rule(row, cie, reg, {Rule::Register, static_cast<int64_t>(r.uleb())});
            break;
        }
        case 0x0A:  // remember_state
            if (depth == kMaxRemembered) return false;
            remembered[depth++] = row;
            break;
        case 0x0B:  // restore_state
            if (depth == 0) return false;
            row = remembered[--depth];
            break;
        case 0x0C:  // def_cfa
            row.cfa_reg = static_cast<unsigned>(r.uleb());
            row.cfa_offset = static_cast<int64_t>(r.uleb());
            row.cfa_ok = true;
            row.cfa_is_expr = false;
            break;
        case 0x0D:  // def_cfa_register
            row.cfa_reg = static_cast<unsigned>(r.uleb());
            row.cfa_is_expr = false;
            break;
        case 0x0E: row.cfa_offset = static_cast<int64_t>(r.uleb()); break;  // def_cfa_offset
        case 0x0F: {  // def_cfa_expression
            const uint64_t n = r.uleb();
            row.cfa_expr = {r.p, n};
            row.cfa_is_expr = true;
            row.cfa_ok = true;
            r.skip(n);
            break;
        }
        case 0x10: case 0x16: {  // expression, val_expression
            const uint64_t reg = r.uleb();
            const uint64_t n = r.uleb();
            set_rule(row, cie, reg, {op == 0x10 ? Rule::Expression : Rule::ValExpression, 0, {r.p, n}});
            r.skip(n);
            break;
        }
        case 0x11: {  // offset_extended_sf
            const uint64_t reg = r.uleb();
            set_rule(row, cie, reg, {Rule::Offset, r.sleb() * cie.data_align});
            break;
        }
        case 0x12:  // def_cfa_sf
            row.cfa_reg = static_cast<unsigned>(r.uleb());
            row.cfa_offset = r.sleb() * cie.data_align;
            row.cfa_ok = true;
            row.cfa_is_expr = false;
            break;
        case 0x13: row.cfa_offset = r.sleb() * cie.data_align; break;  // def_cfa_offset_sf
        case 0x14: {  // val_offset
            const uint64_t reg = r.uleb();
            set_rule(row, cie, reg, {Rule::ValOffset, static_cast<int64_t>(r.uleb()) * cie.data_align});
            break;
        }
        case 0x15: {  // val_offset_sf
            const uint64_t reg = r.uleb();
            set_rule(row, cie, reg, {Rule::ValOffset, r.sleb() * cie.data_align});
            break;
        }
        case 0x2D: row.ra_signed = !row.ra_signed; break;  // AArch64 negate_ra_state
        case 0x2E: r.uleb(); break;                         // GNU_args_size
        case 0x2F: {  // GNU_negative_offset_extended
            const uint64_t reg = r.uleb();
            set_rule(row, cie, reg, {Rule::Offset, -static_cast<int64_t>(r.uleb()) * cie.data_align});
            break;
        }
        default: return false;  // set_loc and anything newer
        }
    }
    return r.ok;
}

bool register_value(const NativeUnwindFrame& f, int64_t reg, uintptr_t& out) noexcept {
    if (reg == kSpReg) out = f.sp;
    else if (reg == kFpReg) out = f.fp;
    else return false;
    return true;
}

// Evaluates a CFI expression (DWARF 5 section 2.5) over the frame's known
// registers, with `initial` pushed first when there is one (a register
// rule's expression starts from the CFA). What compilers emit here is small
// — GCC's realigned-stack frames say `breg6 -40; deref` for the CFA and
// `breg6 <off>` for each saved register — so this knows the stack, constant,
// register and arithmetic operations and refuses anything else (a register
// it does not track, a control-flow op), which fails the step as before.
bool eval_expr(const Expr& e, const NativeUnwindFrame& f, const uintptr_t* initial, uintptr_t& out) noexcept {
    constexpr int kDepth = 16;
    uintptr_t st[kDepth];
    int n = 0;
    auto push = [&](uintptr_t v) {
        if (n == kDepth) return false;
        st[n++] = v;
        return true;
    };
    if (initial && !push(*initial)) return false;
    Reader r{e.p, e.p + e.len};
    while (r.ok && r.p < r.end) {
        const uint8_t op = r.u8();
        if (op >= 0x30 && op <= 0x4F) {  // lit0..lit31
            if (!push(op - 0x30u)) return false;
            continue;
        }
        if (op >= 0x70 && op <= 0x8F) {  // breg0..breg31
            uintptr_t v = 0;
            if (!register_value(f, op - 0x70, v)) return false;
            if (!push(v + static_cast<uintptr_t>(r.sleb()))) return false;
            continue;
        }
        switch (op) {
        case 0x06:  // deref
            if (n < 1 || st[n - 1] == 0 || (st[n - 1] % 8) != 0) return false;
            st[n - 1] = load_word(st[n - 1]);
            break;
        case 0x08: if (!push(r.fixed(1))) return false; break;                                 // const1u
        case 0x09: if (!push(static_cast<uintptr_t>(static_cast<int8_t>(r.fixed(1))))) return false; break;   // const1s
        case 0x0A: if (!push(r.fixed(2))) return false; break;                                 // const2u
        case 0x0B: if (!push(static_cast<uintptr_t>(static_cast<int16_t>(r.fixed(2))))) return false; break;  // const2s
        case 0x0C: if (!push(r.fixed(4))) return false; break;                                 // const4u
        case 0x0D: if (!push(static_cast<uintptr_t>(static_cast<int32_t>(r.fixed(4))))) return false; break;  // const4s
        case 0x0E: case 0x0F: if (!push(r.fixed(8))) return false; break;                      // const8u/s
        case 0x10: if (!push(r.uleb())) return false; break;                                   // constu
        case 0x11: if (!push(static_cast<uintptr_t>(r.sleb()))) return false; break;           // consts
        case 0x12: if (n < 1 || !push(st[n - 1])) return false; break;                         // dup
        case 0x13: if (n < 1) return false; --n; break;                                        // drop
        case 0x1A: case 0x1C: case 0x1E: case 0x21: case 0x22: case 0x27: {  // and minus mul or plus xor
            if (n < 2) return false;
            const uintptr_t b = st[--n];
            uintptr_t& a = st[n - 1];
            switch (op) {
            case 0x1A: a &= b; break;
            case 0x1C: a -= b; break;
            case 0x1E: a *= b; break;
            case 0x21: a |= b; break;
            case 0x22: a += b; break;
            default: a ^= b; break;
            }
            break;
        }
        case 0x23:  // plus_uconst
            if (n < 1) return false;
            st[n - 1] += static_cast<uintptr_t>(r.uleb());
            break;
        case 0x92: {  // bregx
            const uint64_t reg = r.uleb();
            uintptr_t v = 0;
            if (!register_value(f, static_cast<int64_t>(reg), v)) return false;
            if (!push(v + static_cast<uintptr_t>(r.sleb()))) return false;
            break;
        }
        default: return false;
        }
    }
    if (!r.ok || n < 1) return false;
    out = st[n - 1];
    return true;
}

bool apply_rule(const Rule& rule, const NativeUnwindFrame& f, uintptr_t cfa, uintptr_t same, uintptr_t& out) noexcept {
    switch (rule.kind) {
    case Rule::Same: out = same; return true;
    case Rule::Undefined: out = 0; return true;
    case Rule::Offset: out = load_word(cfa + static_cast<uintptr_t>(rule.value)); return true;
    case Rule::ValOffset: out = cfa + static_cast<uintptr_t>(rule.value); return true;
    case Rule::Register: return register_value(f, rule.value, out);
    case Rule::Expression: {
        uintptr_t at = 0;
        if (!eval_expr(rule.expr, f, &cfa, at) || (at % 8) != 0) return false;
        out = load_word(at);
        return true;
    }
    case Rule::ValExpression: return eval_expr(rule.expr, f, &cfa, out);
    default: return false;
    }
}

// The outcome of stepping by CFI: the frame was stepped, the stack ends
// here (the return address is undefined), or no CFI describes the frame.
enum class CfiStep { Stepped, End, NoCfi, Failed };

// The row of the CFI table in effect at `lookup`: Stepped when `row` holds
// it, NoCfi when no FDE describes the code there, Failed when one does but
// cannot be read.
CfiStep find_row(uintptr_t lookup, Row& row, uintptr_t& fn_start) noexcept {
    fn_start = 0;
    const auto* fde = static_cast<const uint8_t*>(detail::find_fde(lookup, fn_start));
    if (!fde) return CfiStep::NoCfi;

    uint32_t len = 0;
    std::memcpy(&len, fde, 4);
    if (len == 0 || len == 0xFFFFFFFFu) return CfiStep::Failed;
    int32_t cie_delta = 0;
    std::memcpy(&cie_delta, fde + 4, 4);
    Cie cie;
    if (!parse_cie(fde + 4 - cie_delta, cie)) return CfiStep::Failed;

    Reader r{fde + 8, fde + 4 + len};
    const size_t ptr_size = encoded_size(cie.fde_encoding);
    if (ptr_size == 0) return CfiStep::Failed;
    r.skip(ptr_size);  // pc_begin: fn_start has it decoded
    r.skip(ptr_size);  // pc_range
    if (cie.has_z) r.skip(r.uleb());
    if (!r.ok) return CfiStep::Failed;

    // A register no rule names keeps its value ("same value"): for the
    // return address that is a leaf's link register, never a caller's frame.
    Row initial;
    uintptr_t loc = fn_start;
    if (!run_cfa_program(cie.instructions, cie.end, cie, loc, UINTPTR_MAX, initial, initial)) return CfiStep::Failed;
    row = initial;
    loc = fn_start;
    if (!run_cfa_program(r.p, r.end, cie, loc, lookup, row, initial)) return CfiStep::Failed;
    if (!row.cfa_ok) return CfiStep::Failed;
    return CfiStep::Stepped;
}

// Rows already found during the current walk (UnwindRowCacheScope). A deep
// stack is mostly a few return addresses repeated (nested async resumes are
// the same five or six), so a walk of N frames finds a handful of rows
// instead of running N call-frame programs; under GC stress a collection
// walks the whole stack at every allocation, and finding each row afresh
// was most of the time a deep program spent. The rows are kept only for one
// walk: a return address on the stack being walked is code that cannot be
// unloaded or replaced while its frame is live, but between walks it can
// (a module unloaded, generated code freed), so the next walk starts empty.
struct CachedRow {
    uintptr_t pc = 0;
    uintptr_t fn_start = 0;
    uint32_t epoch = 0;
    CfiStep kind = CfiStep::Failed;
    Row row;
};
constexpr size_t kRowCacheBits = 12;
constexpr size_t kRowCacheSize = size_t{1} << kRowCacheBits;  // 4096 direct-mapped entries

thread_local unsigned t_row_cache_depth = 0;
thread_local uint32_t t_row_cache_epoch = 0;
thread_local CachedRow* t_row_cache = nullptr;

CfiStep find_row_cached(uintptr_t lookup, Row& row, uintptr_t& fn_start) noexcept {
    if (t_row_cache_depth == 0 || t_row_cache == nullptr) return find_row(lookup, row, fn_start);
    const size_t idx =
        static_cast<size_t>((static_cast<uint64_t>(lookup) * 0x9e3779b97f4a7c15ULL) >> (64 - kRowCacheBits));
    CachedRow& slot = t_row_cache[idx];
    if (slot.epoch == t_row_cache_epoch && slot.pc == lookup) {
        if (slot.kind == CfiStep::Stepped) row = slot.row;
        fn_start = slot.fn_start;
        return slot.kind;
    }
    const CfiStep kind = find_row(lookup, row, fn_start);
    if (kind == CfiStep::Stepped || kind == CfiStep::NoCfi) {
        slot.pc = lookup;
        slot.fn_start = fn_start;
        slot.epoch = t_row_cache_epoch;
        slot.kind = kind;
        if (kind == CfiStep::Stepped) slot.row = row;
    }
    return kind;
}

CfiStep step_by_cfi(NativeUnwindFrame& f, uintptr_t lookup) noexcept {
    Row row;
    uintptr_t fn_start = 0;
    const CfiStep found = find_row_cached(lookup, row, fn_start);
    if (found != CfiStep::Stepped) return found;

    uintptr_t cfa = 0;
    if (row.cfa_is_expr) {
        if (!eval_expr(row.cfa_expr, f, nullptr, cfa)) return CfiStep::Failed;
    } else {
        uintptr_t base = 0;
        if (!register_value(f, row.cfa_reg, base)) return CfiStep::Failed;
        cfa = base + static_cast<uintptr_t>(row.cfa_offset);
    }
    if (cfa <= f.sp || (cfa % 8) != 0) return CfiStep::Failed;

    uintptr_t ra = 0, fp = 0;
    if (row.ra.kind == Rule::Undefined) return CfiStep::End;
    if (row.ra.kind == Rule::Same) return CfiStep::Failed;
    if (!apply_rule(row.ra, f, cfa, 0, ra) || !apply_rule(row.fp, f, cfa, f.fp, fp)) return CfiStep::Failed;
#if defined(__aarch64__)
    if (row.ra_signed) ra &= (uintptr_t{1} << 48) - 1;  // strip the pointer authentication code
#endif
    if (ra == 0) return CfiStep::End;
    f.ip = ra;
    f.sp = cfa;
    f.fp = fp;
    return CfiStep::Stepped;
}

#endif // !__APPLE__

} // namespace

bool brass_unwind_step(NativeUnwindFrame& f, bool ip_is_return_address) noexcept {
    if (f.ip == 0) return false;
#if defined(__APPLE__)
    (void)ip_is_return_address;
    NativeUnwindFrame g = f;
    if (!step_by_frame_record(g)) return false;
    f = g;
    return true;
#else
    const uintptr_t lookup = ip_is_return_address ? f.ip - 1 : f.ip;
    NativeUnwindFrame g = f;
    switch (step_by_cfi(g, lookup)) {
    case CfiStep::Stepped: f = g; return true;
    case CfiStep::End: return false;
    case CfiStep::NoCfi:
        if (!step_by_frame_record(g)) return false;
        f = g;
        return true;
    default: return false;
    }
#endif
}

#if !defined(__APPLE__)
namespace {

// How many times the unwind information in the process has changed:
// generated code's frames registered or deregistered
// (brass_note_unwind_info_changed) and images loaded or unloaded (the
// dynamic linker's counts). While none moved, every row a thread found,
// and every pc it found no CFI for, still describes the code at that pc, so
// its rows carry over from one walk to the next; an Error's stack is walked
// at its creation, and finding the same few rows afresh for every Error was
// a third of creating one.
std::atomic<uint64_t> g_unwind_changes{0};
thread_local uint64_t t_rows_jit_changes = 0;
thread_local uint64_t t_rows_image_changes = 0;
thread_local bool t_rows_keyed = false;

// The dynamic linker's count of images loaded plus unloaded; false when it
// does not report them.
bool image_changes(uint64_t& out) noexcept {
    struct Count {
        uint64_t n = 0;
        bool known = false;
    } count;
    dl_iterate_phdr(
        [](dl_phdr_info* info, size_t size, void* data) -> int {
            auto* c = static_cast<Count*>(data);
            if (size >= offsetof(dl_phdr_info, dlpi_subs) + sizeof(info->dlpi_subs)) {
                c->n = info->dlpi_adds + info->dlpi_subs;
                c->known = true;
            }
            return 1;
        },
        &count);
    out = count.n;
    return count.known;
}

} // namespace
#endif

void brass_note_unwind_info_changed() noexcept {
#if !defined(__APPLE__)
    g_unwind_changes.fetch_add(1, std::memory_order_acq_rel);
#endif
}

uintptr_t brass_function_start(uintptr_t pc) noexcept {
#if defined(__APPLE__)
    return reinterpret_cast<uintptr_t>(_Unwind_FindEnclosingFunction(reinterpret_cast<void*>(pc)));
#else
    Row row;
    uintptr_t fn_start = 0;
    const CfiStep kind = find_row_cached(pc, row, fn_start);
    return kind == CfiStep::NoCfi ? 0 : fn_start;
#endif
}

UnwindRowCacheScope::UnwindRowCacheScope() noexcept {
#if !defined(__APPLE__)
    if (t_row_cache_depth++ != 0) return;  // a nested walk shares the outer one's rows
    if (t_row_cache == nullptr) t_row_cache = new (std::nothrow) CachedRow[kRowCacheSize];
    uint64_t images = 0;
    const bool known = image_changes(images);
    const uint64_t jit = g_unwind_changes.load(std::memory_order_acquire);
    if (known && t_rows_keyed && images == t_rows_image_changes && jit == t_rows_jit_changes) return;
    t_rows_keyed = known;
    t_rows_image_changes = images;
    t_rows_jit_changes = jit;
    if (++t_row_cache_epoch == 0) {
        // Wrapped: an entry from 2^32 walks ago must not match.
        if (t_row_cache != nullptr) {
            for (size_t i = 0; i < kRowCacheSize; ++i) t_row_cache[i] = CachedRow{};
        }
        t_row_cache_epoch = 1;
    }
#endif
}

UnwindRowCacheScope::~UnwindRowCacheScope() {
#if !defined(__APPLE__)
    --t_row_cache_depth;
#endif
}

namespace {

struct Capture {
    unsigned want = 0;
    unsigned index = 0;
    NativeUnwindFrame out;
    bool found = false;
};

// A context _Unwind_Backtrace hands the callback describes a frame after the
// unwinder stepped out of its callee: its IP is the return address into the
// frame, and its CFA (_Unwind_GetCFA) is the callee's canonical frame
// address, which is this frame's own stack pointer at that call, as libgcc
// and LLVM libunwind both report it. It is not this frame's CFA: taking the
// next frame's value instead started the walk a whole frame too low.
_Unwind_Reason_Code capture_one(_Unwind_Context* ctx, void* arg) {
    auto* c = static_cast<Capture*>(arg);
    if (c->index == c->want) {
        c->out.ip = static_cast<uintptr_t>(_Unwind_GetIP(ctx));
#if defined(__aarch64__)
        c->out.ip &= (uintptr_t{1} << 48) - 1;
#endif
        c->out.sp = static_cast<uintptr_t>(_Unwind_GetCFA(ctx));
        c->out.fp = static_cast<uintptr_t>(_Unwind_GetGR(ctx, static_cast<int>(kFpReg)));
        c->found = c->out.ip != 0 && c->out.sp != 0;
        return _URC_END_OF_STACK;
    }
    ++c->index;
    return _URC_NO_REASON;
}

} // namespace

__attribute__((noinline)) bool brass_capture_frame(NativeUnwindFrame& f, unsigned skip) noexcept {
#if defined(__APPLE__) && defined(__aarch64__)
    // On Apple ARM64, the ABI strictly mandates frame records (x29).
    // Avoid libunwind cursor APIs which trigger Pointer Authentication (PAC)
    // traps (BRK #0xc471) when querying synthesized frames.
    const auto* fp = static_cast<const uintptr_t*>(__builtin_frame_address(0));
    if (!fp || (reinterpret_cast<uintptr_t>(fp) % 8) != 0) return false;
    if (!fp[0] || (fp[0] % 8) != 0 || fp[0] <= reinterpret_cast<uintptr_t>(fp)) return false;

    NativeUnwindFrame cur;
    cur.fp = fp[0];
    cur.ip = fp[1] & ((uintptr_t{1} << 48) - 1);
    cur.sp = reinterpret_cast<uintptr_t>(fp) + 16;
    for (unsigned i = 0; i <= skip; ++i) {
        if (!step_by_frame_record(cur)) return false;
    }
    f = cur;
    return true;
#else
    // This frame as it is at the asm below, stepped by its own CFI to the
    // frame asked for: libgcc's _Unwind_Backtrace builds a whole context per
    // frame to the same end, and capturing at every Error's creation made
    // it a seventh of the cost of one. Its walk stays the fallback.
    UnwindRowCacheScope row_cache;
    {
        NativeUnwindFrame cur;
#if defined(__x86_64__)
        asm volatile("lea 0(%%rip), %0\n\tmov %%rsp, %1\n\tmov %%rbp, %2"
                     : "=r"(cur.ip), "=r"(cur.sp), "=r"(cur.fp));
#else
        asm volatile("adr %0, .\n\tmov %1, sp\n\tmov %2, x29" : "=r"(cur.ip), "=r"(cur.sp), "=r"(cur.fp));
#endif
        bool ok = brass_unwind_step(cur, /*ip_is_return_address=*/false);
        for (unsigned i = 0; ok && i <= skip; ++i) ok = brass_unwind_step(cur);
        if (ok) {
            f = cur;
            return true;
        }
    }
    // Frame 0 is this function, 1 its caller, 2 that caller's caller.
    Capture c;
    c.want = skip + 2;
    _Unwind_Backtrace(capture_one, &c);
    if (!c.found) return false;
    f = c.out;
    return true;
#endif
}

#if defined(__APPLE__)
namespace {

// The executable segments of every loaded image, sorted by start address.
// dyld has no counterpart to glibc's _dl_find_object, and its dladdr is the
// slow path described below (on Apple it walks the image's symbol table in
// dyld3::MachOLoaded::findClosestSymbol), so the table is kept here instead,
// maintained by dyld's add/remove-image callbacks. Readers load an immutable
// snapshot; a writer copies it under the mutex and publishes the copy. The
// superseded snapshots are kept, never freed, since a collection on another
// thread may still be reading one; images load rarely, so they are few.
struct CodeRange {
    uintptr_t lo = 0;
    uintptr_t hi = 0;
    const void* header = nullptr;
};

struct ImageTable {
    std::vector<CodeRange> ranges;
};

std::atomic<const ImageTable*> g_image_table{nullptr};

std::mutex& image_table_mutex() {
    static auto* m = new std::mutex();
    return *m;
}

std::vector<const ImageTable*>& retired_image_tables() {
    static auto* v = new std::vector<const ImageTable*>();
    return *v;
}

void publish_image_table(ImageTable* next) {
    std::sort(next->ranges.begin(), next->ranges.end(),
              [](const CodeRange& a, const CodeRange& b) { return a.lo < b.lo; });
    const ImageTable* prev = g_image_table.exchange(next, std::memory_order_acq_rel);
    if (prev != nullptr) retired_image_tables().push_back(prev);
}

void on_add_image(const mach_header* mh, intptr_t slide) {
    std::lock_guard<std::mutex> lock(image_table_mutex());
    const ImageTable* cur = g_image_table.load(std::memory_order_acquire);
    auto* next = new ImageTable(cur != nullptr ? *cur : ImageTable{});
    // Every image dyld loads on a 64-bit Apple target has a 64-bit header.
    const auto* hdr = reinterpret_cast<const mach_header_64*>(mh);
    const auto* cmd = reinterpret_cast<const load_command*>(hdr + 1);
    for (uint32_t i = 0; i < hdr->ncmds; ++i) {
        if (cmd->cmd == LC_SEGMENT_64) {
            const auto* seg = reinterpret_cast<const segment_command_64*>(cmd);
            if ((seg->initprot & VM_PROT_EXECUTE) != 0 && seg->vmsize != 0) {
                const uintptr_t lo = static_cast<uintptr_t>(seg->vmaddr + slide);
                next->ranges.push_back({lo, lo + static_cast<uintptr_t>(seg->vmsize), mh});
            }
        }
        cmd = reinterpret_cast<const load_command*>(reinterpret_cast<const char*>(cmd) + cmd->cmdsize);
    }
    publish_image_table(next);
}

void on_remove_image(const mach_header* mh, intptr_t) {
    std::lock_guard<std::mutex> lock(image_table_mutex());
    const ImageTable* cur = g_image_table.load(std::memory_order_acquire);
    if (cur == nullptr) return;
    auto* next = new ImageTable();
    for (const CodeRange& r : cur->ranges) {
        if (r.header != mh) next->ranges.push_back(r);
    }
    publish_image_table(next);
}

const ImageTable* image_table() noexcept {
    // dyld calls on_add_image for every image already loaded before the
    // registration returns, then for each one loaded after.
    static const bool registered = [] {
        _dyld_register_func_for_add_image(on_add_image);
        _dyld_register_func_for_remove_image(on_remove_image);
        return true;
    }();
    (void)registered;
    return g_image_table.load(std::memory_order_acquire);
}

} // namespace
#endif

bool brass_ip_in_image(uintptr_t ip) noexcept {
#if defined(__APPLE__)
    if (const ImageTable* table = image_table()) {
        // A walk asks about the same two or three images frame after frame
        // (the program's, the runtime's, the C++ library's), so the range
        // that answered last is tried before the search. A table is never
        // freed, so a remembered one can be compared by address.
        thread_local const ImageTable* t_last_table = nullptr;
        thread_local CodeRange t_last_range;
        if (t_last_table == table && ip >= t_last_range.lo && ip < t_last_range.hi) return true;
        const auto& r = table->ranges;
        auto it = std::upper_bound(r.begin(), r.end(), ip,
                                   [](uintptr_t v, const CodeRange& c) { return v < c.lo; });
        if (it != r.begin() && ip < std::prev(it)->hi) {
            t_last_table = table;
            t_last_range = *std::prev(it);
            return true;
        }
    }
    // Not in the table: generated code (the walk asks about a frame only
    // once its stack maps have not claimed it, so this is rare), or dyld
    // itself, which the add-image callback never reports. dladdr settles it.
    Dl_info info;
    return dladdr(reinterpret_cast<void*>(ip), &info) != 0 && info.dli_fbase != nullptr;
#elif defined(DLFO_EH_SEGMENT_TYPE)
    // glibc 2.35+: a lock-free lookup in a sorted table of the loaded
    // objects. dladdr answers the same question but also looks for the
    // nearest symbol, scanning the object's whole symbol table on every
    // call; a collection asks once per frame it steps, so under GC stress a
    // deep native stack (82k frames of nested async resumes) made every
    // collection take seconds and the program never finished.
    dl_find_object found;
    return _dl_find_object(reinterpret_cast<void*>(ip), &found) == 0;
#else
    Dl_info info;
    return dladdr(reinterpret_cast<void*>(ip), &info) != 0 && info.dli_fbase != nullptr;
#endif
}

} // namespace brass

#endif // BRASS_NATIVE_UNWIND
