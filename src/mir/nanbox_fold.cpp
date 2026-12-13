#include "nanbox_fold.hpp"

#include <cstdint>

namespace brass::nanbox_fold {

namespace {

constexpr uint64_t kNegZeroBits = 0x8000000000000000ULL;
constexpr uint64_t kPayloadLimit = 1ULL << 48;
constexpr uint64_t kPayloadMask = kPayloadLimit - 1;
constexpr uint64_t kTagMask = ~kPayloadMask;
constexpr uint64_t kMinBoxTag = 0xFFF8000000000000ULL;

bool const_u64(const Value* v, uint64_t& out) noexcept {
    if (!v || !v->is_instruction()) return false;
    const Instruction* d = v->defining_instruction();
    if (!d || d->opcode() != Opcode::iconst_i64) return false;
    out = static_cast<uint64_t>(d->imm_i64());
    return true;
}

bool upper16_known_zero(const Value* v, unsigned depth = 0) noexcept {
    if (!v || depth > 6) return false;
    uint64_t c = 0;
    if (const_u64(v, c)) return (c & kTagMask) == 0;
    if (!v->is_instruction()) return false;
    const Instruction* d = v->defining_instruction();
    if (!d) return false;
    switch (d->opcode()) {
        case Opcode::zext_i64: {
            const Value* src = d->operand_count() >= 1 ? d->operand(0) : nullptr;
            if (!src) return false;
            const Type t = src->type();
            return t == Type::i8() || t == Type::i16() || t == Type::i32();
        }
        case Opcode::and_: {
            if (d->operand_count() != 2) return false;
            uint64_t m = 0;
            if ((const_u64(d->operand(0), m) || const_u64(d->operand(1), m)) && (m & kTagMask) == 0) {
                return true;
            }
            return upper16_known_zero(d->operand(0), depth + 1) ||
                   upper16_known_zero(d->operand(1), depth + 1);
        }
        case Opcode::lshr: {
            if (d->operand_count() != 2) return false;
            uint64_t s = 0;
            return const_u64(d->operand(1), s) && (s & 63u) >= 16u;
        }
        case Opcode::or_:
        case Opcode::xor_: {
            if (d->operand_count() != 2) return false;
            return upper16_known_zero(d->operand(0), depth + 1) &&
                   upper16_known_zero(d->operand(1), depth + 1);
        }
        default:
            return false;
    }
}

const Value* strip_single_tagged_roundtrip(const Value* v) noexcept {
    if (!v || !v->is_instruction()) return v;
    const Instruction* d = v->defining_instruction();
    if (d && d->opcode() == Opcode::bitcast_i64_tagged && d->operand_count() == 1) {
        const Value* t = d->operand(0);
        if (t && t->is_instruction()) {
            const Instruction* made = t->defining_instruction();
            if (made && made->opcode() == Opcode::bitcast_tagged_i64 && made->operand_count() == 1) {
                return made->operand(0);
            }
        }
    }
    return v;
}

// The bits of an integer converted to a double. Zero converts to +0.0 and
// rounding a nonzero integer keeps its sign, so these are never -0.0's bits.
bool is_int_to_f64_bits(const Value* v) noexcept {
    v = strip_single_tagged_roundtrip(v);
    if (!v || !v->is_instruction()) return false;
    const Instruction* d = v->defining_instruction();
    if (!d || d->opcode() != Opcode::bitcast_i64_f64 || d->operand_count() != 1) return false;
    const Value* f = d->operand(0);
    if (!f || !f->is_instruction()) return false;
    const Instruction* fd = f->defining_instruction();
    return fd && (fd->opcode() == Opcode::sitofp_f64_i32 || fd->opcode() == Opcode::sitofp_f64_i64);
}

bool extract_known_tag(const Value* v, uint64_t& out_tag) noexcept {
    v = strip_single_tagged_roundtrip(v);
    if (!v || !v->is_instruction()) return false;
    const Instruction* d = v->defining_instruction();
    if (!d) return false;
    if (d->opcode() == Opcode::or_ && d->operand_count() == 2) {
        uint64_t c = 0;
        const Value* other = nullptr;
        if (const_u64(d->operand(1), c)) other = d->operand(0);
        else if (const_u64(d->operand(0), c)) other = d->operand(1);
        if (other && (c & kTagMask) >= kMinBoxTag && upper16_known_zero(other)) {
            out_tag = c & kTagMask;
            return true;
        }
    }
    return false;
}

} // namespace

std::optional<int32_t> try_fold(const Instruction* cur) noexcept {
    if (!cur || cur->operand_count() != 2 || cur->type() != Type::i32()) return std::nullopt;
    const Opcode op = cur->opcode();
    const Value* op0 = cur->operand(0);
    const Value* op1 = cur->operand(1);
    if (!op0 || !op1 || op0->type() != Type::i64() || op1->type() != Type::i64()) return std::nullopt;

    // An integer converted to a double is never `-0.0` (0x8000000000000000ULL).
    if (op == Opcode::ne || op == Opcode::eq) {
        uint64_t c = 0;
        const Value* x = nullptr;
        if (const_u64(op1, c) && c == kNegZeroBits) x = op0;
        else if (const_u64(op0, c) && c == kNegZeroBits) x = op1;
        if (x && is_int_to_f64_bits(x)) {
            return (op == Opcode::ne) ? 1 : 0;
        }
    }

    // `ult(xor(v, TAG2<<48), 1<<48)` when `v` has known upper tag `TAG1<<48`.
    if (op == Opcode::ult || op == Opcode::ugt) {
        uint64_t bound = 0;
        const Value* lhs = nullptr;
        if (op == Opcode::ult && const_u64(op1, bound) && bound == kPayloadLimit) {
            lhs = op0;
        } else if (op == Opcode::ugt && const_u64(op0, bound) && bound == kPayloadLimit) {
            lhs = op1;
        }
        if (lhs && lhs->is_instruction()) {
            const Instruction* xd = lhs->defining_instruction();
            if (xd && xd->opcode() == Opcode::xor_ && xd->operand_count() == 2) {
                uint64_t c2 = 0;
                const Value* inner = nullptr;
                if (const_u64(xd->operand(1), c2)) inner = xd->operand(0);
                else if (const_u64(xd->operand(0), c2)) inner = xd->operand(1);
                uint64_t tag1 = 0;
                if (inner && (c2 & kPayloadMask) == 0 && c2 >= kMinBoxTag && extract_known_tag(inner, tag1)) {
                    return (tag1 == c2) ? 1 : 0;
                }
            }
        }
    }

    return std::nullopt;
}

} // namespace brass::nanbox_fold
