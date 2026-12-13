#include "parser_decode.hpp"
#include "parser_vec.hpp"
#include "parser_coro.hpp"
#include <unordered_map>

namespace brass {

Type parse_type_from_string(std::string_view s) {
    if (s == "i8") return Type::i8();
    if (s == "i16") return Type::i16();
    if (s == "i32") return Type::i32();
    if (s == "i64") return Type::i64();
    if (s == "f16") return Type::f16();
    if (s == "bf16") return Type::bf16();
    if (s == "f32") return Type::f32();
    if (s == "f64") return Type::f64();
    if (s == "ptr") return Type::ptr();
    if (s == "gcref") return Type::gcref();
    if (s == "tagged") return Type::tagged();
    if (s == "void") return Type::void_type();
    if (s == "i8x16") return Type::i8x16();
    if (s == "i16x8") return Type::i16x8();
    if (s == "f32x4") return Type::f32x4();
    if (s == "f64x2") return Type::f64x2();
    if (s == "i32x4") return Type::i32x4();
    if (s == "i64x2") return Type::i64x2();
    if (s == "f32x8") return Type::f32x8();
    if (s == "f64x4") return Type::f64x4();
    if (s == "i32x8") return Type::i32x8();
    if (s == "i64x4") return Type::i64x4();
    return Type::void_type();
}

bool int_literal_in_range(const Token& tok, int64_t lo, int64_t hi, unsigned hex_bits,
                          std::string_view what, int64_t& out, std::string& err) {
    if (!tok.int_overflow) {
        const uint64_t mag = tok.int_magnitude;
        if (tok.int_negative) {
            // -mag >= lo, with mag <= 2^63 guaranteed by the lexer.
            const uint64_t lo_mag = lo < 0 ? uint64_t{0} - static_cast<uint64_t>(lo) : 0;
            if (mag == 0 || (lo < 0 && mag <= lo_mag)) {
                out = static_cast<int64_t>(uint64_t{0} - mag);
                if (out >= lo) return true;
            }
        } else {
            if (hi >= 0 && mag <= static_cast<uint64_t>(hi) && static_cast<int64_t>(mag) >= lo) {
                out = static_cast<int64_t>(mag);
                return true;
            }
            if (tok.int_hex && hex_bits > 0 && hex_bits <= 64 &&
                (hex_bits == 64 || mag < (uint64_t{1} << hex_bits))) {
                // Sign-extend the hex_bits-wide bit pattern.
                const unsigned shift = 64 - hex_bits;
                out = static_cast<int64_t>(mag << shift) >> shift;
                if (out >= lo && out <= hi) return true;
            }
        }
    }
    err = "Integer literal '" + std::string(tok.text) + "' out of range for " + std::string(what) +
          " (expected " + std::to_string(lo) + ".." + std::to_string(hi) + ")";
    return false;
}

bool is_identifier_or_keyword(TokenKind k) noexcept {
    return k == TokenKind::Ident || (k >= TokenKind::Kw_func && k <= TokenKind::Kw_i64x4);
}

bool decode_opcode_string(std::string_view str, Opcode& op, Type& type_suffix, Type& mem_type) {
    type_suffix = Type::void_type();
    mem_type = Type::void_type();

    // Check exact matches first
    if (str == "func" || str == "extern" || str == "module" || str == "resume_table" || str == "entry") {
        return false;
    }

    if (decode_vector_opcode(str, op, type_suffix, mem_type)) {
        return true;
    }

    if (decode_coro_opcode(str, op, type_suffix)) {
        return true;
    }

    if (str == "ret") { op = Opcode::ret; return true; }
    if (str == "br") { op = Opcode::br; return true; }
    if (str == "br_if") { op = Opcode::br_if; return true; }
    if (str == "switch") { op = Opcode::switch_; return true; }
    if (str == "guard") { op = Opcode::guard; return true; }
    if (str == "resume_point") { op = Opcode::resume_point; return true; }
    if (str == "safepoint") { op = Opcode::safepoint; return true; }
    if (str == "keep_alive") { op = Opcode::keep_alive; return true; }
    if (str == "pinned_tls_read") { op = Opcode::pinned_tls_read; return true; }
    if (str == "pinned_tls_write") { op = Opcode::pinned_tls_write; return true; }
    if (str == "read_sp") { op = Opcode::read_sp; return true; }
    if (str == "alloca") { op = Opcode::alloca_; return true; }
    if (str == "alloca.tagged") { op = Opcode::alloca_; mem_type = Type::tagged(); return true; }
    if (str == "write_barrier") { op = Opcode::write_barrier; return true; }
    if (str == "unreachable") { op = Opcode::unreachable; return true; }
    if (str == "call") { op = Opcode::call; return true; }
    if (str == "throw") { op = Opcode::throw_; return true; }
    if (str == "resume") { op = Opcode::resume; return true; }
    if (str == "landing_pad" || str == "landingpad") { op = Opcode::landing_pad; return true; }
    if (str == "invoke") { op = Opcode::invoke; return true; }

    // Special conversions
    if (str == "sitofp.f64.i32" || str == "sitofp_f64_i32") { op = Opcode::sitofp_f64_i32; type_suffix = Type::f64(); return true; }
    if (str == "sitofp.f64.i64" || str == "sitofp_f64_i64") { op = Opcode::sitofp_f64_i64; type_suffix = Type::f64(); return true; }
    if (str == "sitofp.f64") { op = Opcode::sitofp_f64_i32; type_suffix = Type::f64(); return true; }
    if (str == "sitofp.f32.i32" || str == "sitofp_f32_i32") { op = Opcode::sitofp_f32_i32; type_suffix = Type::f32(); return true; }
    if (str == "sitofp.f32.i64" || str == "sitofp_f32_i64") { op = Opcode::sitofp_f32_i64; type_suffix = Type::f32(); return true; }
    if (str == "sitofp.f32") { op = Opcode::sitofp_f32_i32; type_suffix = Type::f32(); return true; }

    if (str == "fptosi.i32.f32" || str == "fptosi_i32_f32") { op = Opcode::fptosi_i32_f32; type_suffix = Type::i32(); return true; }
    if (str == "fptosi.i64.f32" || str == "fptosi_i64_f32") { op = Opcode::fptosi_i64_f32; type_suffix = Type::i64(); return true; }
    if (str == "fptrunc.f32.f64" || str == "fptrunc_f32_f64") { op = Opcode::fptrunc_f32_f64; type_suffix = Type::f32(); return true; }
    if (str == "fpext.f64.f32" || str == "fpext_f64_f32") { op = Opcode::fpext_f64_f32; type_suffix = Type::f64(); return true; }
    if (str == "fptrunc.f16.f32" || str == "fptrunc_f16_f32") { op = Opcode::fptrunc_f16_f32; type_suffix = Type::f16(); return true; }
    if (str == "fpext.f32.f16" || str == "fpext_f32_f16") { op = Opcode::fpext_f32_f16; type_suffix = Type::f32(); return true; }
    if (str == "fptrunc.bf16.f32" || str == "fptrunc_bf16_f32") { op = Opcode::fptrunc_bf16_f32; type_suffix = Type::bf16(); return true; }
    if (str == "fpext.f32.bf16" || str == "fpext_f32_bf16") { op = Opcode::fpext_f32_bf16; type_suffix = Type::f32(); return true; }

    // The bare `bitcast.i64` / `bitcast.f64` / `bitcast.i32` /
    // `bitcast.f32` (docs/mir_reference.md) name
    // only the result: each has exactly one source type.
    if (str == "bitcast.i64.f64" || str == "bitcast_i64_f64" || str == "bitcast.i64") { op = Opcode::bitcast_i64_f64; type_suffix = Type::i64(); return true; }
    if (str == "bitcast.f64.i64" || str == "bitcast_f64_i64" || str == "bitcast.f64") { op = Opcode::bitcast_f64_i64; type_suffix = Type::f64(); return true; }
    if (str == "bitcast.i32.f32" || str == "bitcast_i32_f32" || str == "bitcast.i32") { op = Opcode::bitcast_i32_f32; type_suffix = Type::i32(); return true; }
    if (str == "bitcast.f32.i32" || str == "bitcast_f32_i32" || str == "bitcast.f32") { op = Opcode::bitcast_f32_i32; type_suffix = Type::f32(); return true; }
    if (str == "bitcast.i64.tagged" || str == "bitcast_i64_tagged") { op = Opcode::bitcast_i64_tagged; type_suffix = Type::i64(); return true; }
    if (str == "bitcast.tagged.i64" || str == "bitcast_tagged_i64" || str == "bitcast.tagged") { op = Opcode::bitcast_tagged_i64; type_suffix = Type::tagged(); return true; }

    if (str == "fma.f32" || str == "fma_f32") { op = Opcode::fma_f32; type_suffix = Type::f32(); return true; }
    if (str == "fma.f64" || str == "fma_f64") { op = Opcode::fma_f64; type_suffix = Type::f64(); return true; }

    if (str == "sqrt.f32" || str == "sqrt_f32") { op = Opcode::sqrt_f32; type_suffix = Type::f32(); return true; }
    if (str == "sqrt.f64" || str == "sqrt_f64") { op = Opcode::sqrt_f64; type_suffix = Type::f64(); return true; }
    if (str == "floor.f32" || str == "floor_f32") { op = Opcode::floor_f32; type_suffix = Type::f32(); return true; }
    if (str == "floor.f64" || str == "floor_f64") { op = Opcode::floor_f64; type_suffix = Type::f64(); return true; }
    if (str == "ceil.f32" || str == "ceil_f32") { op = Opcode::ceil_f32; type_suffix = Type::f32(); return true; }
    if (str == "ceil.f64" || str == "ceil_f64") { op = Opcode::ceil_f64; type_suffix = Type::f64(); return true; }
    if (str == "round.f32" || str == "round_f32") { op = Opcode::round_f32; type_suffix = Type::f32(); return true; }
    if (str == "round.f64" || str == "round_f64") { op = Opcode::round_f64; type_suffix = Type::f64(); return true; }
    if (str == "fabs.f32" || str == "fabs_f32") { op = Opcode::fabs_f32; type_suffix = Type::f32(); return true; }
    if (str == "fabs.f64" || str == "fabs_f64") { op = Opcode::fabs_f64; type_suffix = Type::f64(); return true; }
    if (str == "fmin.f32" || str == "fmin_f32") { op = Opcode::fmin_f32; type_suffix = Type::f32(); return true; }
    if (str == "fmin.f64" || str == "fmin_f64") { op = Opcode::fmin_f64; type_suffix = Type::f64(); return true; }
    if (str == "fmax.f32" || str == "fmax_f32") { op = Opcode::fmax_f32; type_suffix = Type::f32(); return true; }
    if (str == "fmax.f64" || str == "fmax_f64") { op = Opcode::fmax_f64; type_suffix = Type::f64(); return true; }

    // Check dot separation: base.suffix or underscore separation
    std::string_view base = str;
    std::string_view suffix = "";
    size_t dot_pos = str.find('.');
    if (dot_pos != std::string_view::npos) {
        base = str.substr(0, dot_pos);
        suffix = str.substr(dot_pos + 1);
    } else {
        size_t underscore_pos = str.rfind('_');
        if (underscore_pos != std::string_view::npos) {
            std::string_view potential_suffix = str.substr(underscore_pos + 1);
            if (potential_suffix == "i32" || potential_suffix == "i64" || potential_suffix == "f64" ||
                potential_suffix == "ptr" || potential_suffix == "gcref" || potential_suffix == "tagged" ||
                potential_suffix == "void") {
                base = str.substr(0, underscore_pos);
                suffix = potential_suffix;
            }
        }
    }

    if (!suffix.empty()) {
        type_suffix = parse_type_from_string(suffix);
    }

    // Constants
    if (base == "iconst") {
        if (type_suffix == Type::i64()) { op = Opcode::iconst_i64; return true; }
        op = Opcode::iconst_i32;
        type_suffix = Type::i32();
        return true;
    }
    if (base == "fconst") {
        op = Opcode::fconst_f64;
        if (type_suffix != Type::f32()) {
            type_suffix = Type::f64();
        }
        return true;
    }
    if (base == "patchable_const") {
        if (type_suffix == Type::i64()) { op = Opcode::patchable_const_i64; return true; }
        op = Opcode::patchable_const_i32;
        type_suffix = Type::i32();
        return true;
    }

    // Conversions
    // MIR has sext / zext to i64 only, and trunc to i32 or i8 only: any other
    // width (sext.i8, trunc.i16, ...) is not an opcode, rather than a quiet
    // alias of the i64 / i32 form.
    if (base == "sext" || base == "zext") {
        if (!type_suffix.is_void() && type_suffix != Type::i64()) return false;
        op = base == "sext" ? Opcode::sext_i64 : Opcode::zext_i64;
        type_suffix = Type::i64();
        return true;
    }
    if (base == "trunc") {
        if (type_suffix == Type::i8()) { op = Opcode::trunc_i8; return true; }
        if (!type_suffix.is_void() && type_suffix != Type::i32()) return false;
        op = Opcode::trunc_i32;
        type_suffix = Type::i32();
        return true;
    }
    if (base == "fptosi") {
        if (type_suffix == Type::i64()) { op = Opcode::fptosi_i64; return true; }
        op = Opcode::fptosi_i32;
        type_suffix = Type::i32();
        return true;
    }

    // Arithmetic / Bitwise / Comparison / Overflow
    static const std::unordered_map<std::string_view, Opcode> op_map = {
        {"add", Opcode::add}, {"sub", Opcode::sub}, {"mul", Opcode::mul},
        {"sdiv", Opcode::sdiv}, {"udiv", Opcode::udiv}, {"smod", Opcode::smod}, {"umod", Opcode::umod},
        {"neg", Opcode::neg}, {"and", Opcode::and_}, {"or", Opcode::or_}, {"xor", Opcode::xor_},
        {"shl", Opcode::shl}, {"lshr", Opcode::lshr}, {"ashr", Opcode::ashr}, {"not", Opcode::not_},
        {"clz", Opcode::clz}, {"ctz", Opcode::ctz}, {"popcnt", Opcode::popcnt},
        {"eq", Opcode::eq}, {"ne", Opcode::ne}, {"slt", Opcode::slt}, {"ult", Opcode::ult},
        {"sle", Opcode::sle}, {"ule", Opcode::ule}, {"sgt", Opcode::sgt}, {"ugt", Opcode::ugt},
        {"sge", Opcode::sge}, {"uge", Opcode::uge},
        {"sadd_overflow", Opcode::sadd_overflow}, {"ssub_overflow", Opcode::ssub_overflow},
        {"smul_overflow", Opcode::smul_overflow}, {"uadd_overflow", Opcode::uadd_overflow},
        {"usub_overflow", Opcode::usub_overflow}, {"umul_overflow", Opcode::umul_overflow},
        {"atomic_load", Opcode::atomic_load}, {"atomic_store", Opcode::atomic_store},
        {"atomic_add", Opcode::atomic_add}, {"atomic_sub", Opcode::atomic_sub},
        {"atomic_and", Opcode::atomic_and}, {"atomic_or", Opcode::atomic_or},
        {"atomic_xor", Opcode::atomic_xor}, {"atomic_xchg", Opcode::atomic_xchg},
        {"atomic_cmpxchg", Opcode::atomic_cmpxchg}, {"cpu_pause", Opcode::cpu_pause},
        {"switch", Opcode::switch_}
    };
    if (base == "fma") {
        if (type_suffix == Type::f32()) { op = Opcode::fma_f32; return true; }
        op = Opcode::fma_f64;
        type_suffix = Type::f64();
        return true;
    }
    auto it = op_map.find(base);
    if (it != op_map.end()) { op = it->second; return true; }

    // Selection
    if (base == "select") { op = Opcode::select; return true; }

    // Memory
    if (base == "load") {
        op = Opcode::load;
        mem_type = type_suffix;
        return true;
    }
    if (base == "store") {
        op = Opcode::store;
        mem_type = type_suffix;
        return true;
    }
    if (base == "load_indexed") {
        op = Opcode::load_indexed;
        mem_type = type_suffix;
        return true;
    }
    if (base == "store_indexed") {
        op = Opcode::store_indexed;
        mem_type = type_suffix;
        return true;
    }

    // Calls
    if (base == "call") { op = Opcode::call; return true; }
    if (base == "call_indirect") { op = Opcode::call_indirect; return true; }
    if (base == "patchable_call") { op = Opcode::patchable_call; return true; }
    if (base == "func_addr") { op = Opcode::func_addr; return true; }
    if (base == "invoke") { op = Opcode::invoke; return true; }
    if (base == "landing_pad" || base == "landingpad") { op = Opcode::landing_pad; return true; }

    return false;
}

} // namespace brass
