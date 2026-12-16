#pragma once

#include <brass/mir/types.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/mir/half_float.hpp>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <string>
#include <string_view>
#include <iosfwd>
#include <bit>
#include <cmath>

namespace brass {

enum class RuntimeValueKind : uint8_t {
    Void = 0,
    I32,
    I64,
    F16,
    BF16,
    F32,
    F64,
    Ptr,
    GCRef,
    I8x16,
    I16x8,
    F32x4,
    F64x2,
    I32x4,
    I64x2,
    F32x8,
    F64x4,
    I32x8,
    I64x4,
    Tagged
};

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable: 4324) // structure was padded due to alignment specifier
#endif

class RuntimeValue {
public:
    constexpr RuntimeValue() noexcept : kind_(RuntimeValueKind::Void), raw_bits_(0), vec_bytes_{} {}

    static constexpr RuntimeValue from_i32(int32_t val) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::I32;
        v.raw_bits_ = static_cast<uint64_t>(static_cast<uint32_t>(val));
        return v;
    }

    static constexpr RuntimeValue from_u32(uint32_t val) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::I32;
        v.raw_bits_ = static_cast<uint64_t>(val);
        return v;
    }

    static constexpr RuntimeValue from_i64(int64_t val) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::I64;
        v.raw_bits_ = static_cast<uint64_t>(val);
        return v;
    }

    static constexpr RuntimeValue from_u64(uint64_t val) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::I64;
        v.raw_bits_ = val;
        return v;
    }

    static RuntimeValue from_f16_bits(uint16_t bits) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::F16;
        v.raw_bits_ = bits;
        return v;
    }

    static RuntimeValue from_f16(float val) noexcept {
        return from_f16_bits(f32_to_f16_bits(val));
    }

    static RuntimeValue from_bf16_bits(uint16_t bits) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::BF16;
        v.raw_bits_ = bits;
        return v;
    }

    static RuntimeValue from_bf16(float val) noexcept {
        return from_bf16_bits(f32_to_bf16_bits(val));
    }

    static RuntimeValue from_f32(float val) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::F32;
        std::memcpy(&v.raw_bits_, &val, sizeof(float));
        return v;
    }

    static RuntimeValue from_f64(double val) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::F64;
        std::memcpy(&v.raw_bits_, &val, sizeof(double));
        return v;
    }

    static constexpr RuntimeValue from_ptr(uintptr_t val) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::Ptr;
        v.raw_bits_ = static_cast<uint64_t>(val);
        return v;
    }

    static RuntimeValue from_ptr(const void* val) noexcept {
        return from_ptr(reinterpret_cast<uintptr_t>(val));
    }

    static constexpr RuntimeValue from_gcref(uintptr_t val) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::GCRef;
        v.raw_bits_ = static_cast<uint64_t>(val);
        return v;
    }

    static constexpr RuntimeValue from_tagged(uint64_t bits) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::Tagged;
        v.raw_bits_ = bits;
        return v;
    }

    static constexpr RuntimeValue from_void() noexcept {
        return RuntimeValue();
    }

    static RuntimeValue from_i8x16(const int8_t* arr) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::I8x16;
        if (arr) std::memcpy(v.vec_bytes_, arr, 16);
        return v;
    }

    static RuntimeValue from_i16x8(const int16_t* arr) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::I16x8;
        if (arr) std::memcpy(v.vec_bytes_, arr, 16);
        return v;
    }

    static RuntimeValue from_f32x4(float f0, float f1, float f2, float f3) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::F32x4;
        float arr[4] = {f0, f1, f2, f3};
        std::memcpy(v.vec_bytes_, arr, 16);
        return v;
    }

    static RuntimeValue from_f64x2(double d0, double d1) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::F64x2;
        double arr[2] = {d0, d1};
        std::memcpy(v.vec_bytes_, arr, 16);
        return v;
    }

    static RuntimeValue from_i32x4(int32_t i0, int32_t i1, int32_t i2, int32_t i3) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::I32x4;
        int32_t arr[4] = {i0, i1, i2, i3};
        std::memcpy(v.vec_bytes_, arr, 16);
        return v;
    }

    static RuntimeValue from_i64x2(int64_t l0, int64_t l1) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::I64x2;
        int64_t arr[2] = {l0, l1};
        std::memcpy(v.vec_bytes_, arr, 16);
        return v;
    }

    static RuntimeValue from_f32x8(float f0, float f1, float f2, float f3, float f4, float f5, float f6, float f7) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::F32x8;
        float arr[8] = {f0, f1, f2, f3, f4, f5, f6, f7};
        std::memcpy(v.vec_bytes_, arr, 32);
        return v;
    }

    static RuntimeValue from_f32x8(const float* arr) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::F32x8;
        if (arr) std::memcpy(v.vec_bytes_, arr, 32);
        return v;
    }

    static RuntimeValue from_f64x4(double d0, double d1, double d2, double d3) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::F64x4;
        double arr[4] = {d0, d1, d2, d3};
        std::memcpy(v.vec_bytes_, arr, 32);
        return v;
    }

    static RuntimeValue from_f64x4(const double* arr) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::F64x4;
        if (arr) std::memcpy(v.vec_bytes_, arr, 32);
        return v;
    }

    static RuntimeValue from_i32x8(int32_t i0, int32_t i1, int32_t i2, int32_t i3, int32_t i4, int32_t i5, int32_t i6, int32_t i7) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::I32x8;
        int32_t arr[8] = {i0, i1, i2, i3, i4, i5, i6, i7};
        std::memcpy(v.vec_bytes_, arr, 32);
        return v;
    }

    static RuntimeValue from_i32x8(const int32_t* arr) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::I32x8;
        if (arr) std::memcpy(v.vec_bytes_, arr, 32);
        return v;
    }

    static RuntimeValue from_i64x4(int64_t l0, int64_t l1, int64_t l2, int64_t l3) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::I64x4;
        int64_t arr[4] = {l0, l1, l2, l3};
        std::memcpy(v.vec_bytes_, arr, 32);
        return v;
    }

    static RuntimeValue from_i64x4(const int64_t* arr) noexcept {
        RuntimeValue v;
        v.kind_ = RuntimeValueKind::I64x4;
        if (arr) std::memcpy(v.vec_bytes_, arr, 32);
        return v;
    }

    static RuntimeValue from_v128(Type type, const void* bytes) noexcept {
        RuntimeValue v;
        switch (type.kind()) {
            case TypeKind::I8x16: v.kind_ = RuntimeValueKind::I8x16; break;
            case TypeKind::I16x8: v.kind_ = RuntimeValueKind::I16x8; break;
            case TypeKind::F32x4: v.kind_ = RuntimeValueKind::F32x4; break;
            case TypeKind::F64x2: v.kind_ = RuntimeValueKind::F64x2; break;
            case TypeKind::I32x4: v.kind_ = RuntimeValueKind::I32x4; break;
            case TypeKind::I64x2: v.kind_ = RuntimeValueKind::I64x2; break;
            default: v.kind_ = RuntimeValueKind::I32x4; break;
        }
        if (bytes) {
            std::memcpy(v.vec_bytes_, bytes, 16);
        }
        return v;
    }

    static RuntimeValue from_v256(Type type, const void* bytes) noexcept {
        RuntimeValue v;
        switch (type.kind()) {
            case TypeKind::F32x8: v.kind_ = RuntimeValueKind::F32x8; break;
            case TypeKind::F64x4: v.kind_ = RuntimeValueKind::F64x4; break;
            case TypeKind::I32x8: v.kind_ = RuntimeValueKind::I32x8; break;
            case TypeKind::I64x4: v.kind_ = RuntimeValueKind::I64x4; break;
            default: v.kind_ = RuntimeValueKind::I32x8; break;
        }
        if (bytes) {
            std::memcpy(v.vec_bytes_, bytes, 32);
        }
        return v;
    }

    static RuntimeValue from_bits(Type type, uint64_t bits) noexcept {
        RuntimeValue v;
        v.raw_bits_ = bits;
        switch (type.kind()) {
            case TypeKind::I8:
            case TypeKind::I16:
            case TypeKind::I32: v.kind_ = RuntimeValueKind::I32; break;
            case TypeKind::I64: v.kind_ = RuntimeValueKind::I64; break;
            case TypeKind::F16: v.kind_ = RuntimeValueKind::F16; v.raw_bits_ &= 0xFFFFULL; break;
            case TypeKind::BF16: v.kind_ = RuntimeValueKind::BF16; v.raw_bits_ &= 0xFFFFULL; break;
            case TypeKind::F32: v.kind_ = RuntimeValueKind::F32; break;
            case TypeKind::F64: v.kind_ = RuntimeValueKind::F64; break;
            case TypeKind::Ptr: v.kind_ = RuntimeValueKind::Ptr; break;
            case TypeKind::GCRef: v.kind_ = RuntimeValueKind::GCRef; break;
            case TypeKind::Tagged: v.kind_ = RuntimeValueKind::Tagged; break;
            case TypeKind::Void: v.kind_ = RuntimeValueKind::Void; break;
            case TypeKind::I8x16: v.kind_ = RuntimeValueKind::I8x16; std::memcpy(v.vec_bytes_, &bits, 8); break;
            case TypeKind::I16x8: v.kind_ = RuntimeValueKind::I16x8; std::memcpy(v.vec_bytes_, &bits, 8); break;
            case TypeKind::F32x4: v.kind_ = RuntimeValueKind::F32x4; std::memcpy(v.vec_bytes_, &bits, 8); break;
            case TypeKind::F64x2: v.kind_ = RuntimeValueKind::F64x2; std::memcpy(v.vec_bytes_, &bits, 8); break;
            case TypeKind::I32x4: v.kind_ = RuntimeValueKind::I32x4; std::memcpy(v.vec_bytes_, &bits, 8); break;
            case TypeKind::I64x2: v.kind_ = RuntimeValueKind::I64x2; std::memcpy(v.vec_bytes_, &bits, 8); break;
            case TypeKind::F32x8: v.kind_ = RuntimeValueKind::F32x8; std::memcpy(v.vec_bytes_, &bits, 8); break;
            case TypeKind::F64x4: v.kind_ = RuntimeValueKind::F64x4; std::memcpy(v.vec_bytes_, &bits, 8); break;
            case TypeKind::I32x8: v.kind_ = RuntimeValueKind::I32x8; std::memcpy(v.vec_bytes_, &bits, 8); break;
            case TypeKind::I64x4: v.kind_ = RuntimeValueKind::I64x4; std::memcpy(v.vec_bytes_, &bits, 8); break;
        }
        return v;
    }

    constexpr RuntimeValueKind kind() const noexcept { return kind_; }

    constexpr Type type() const noexcept {
        switch (kind_) {
            case RuntimeValueKind::I32: return Type::i32();
            case RuntimeValueKind::I64: return Type::i64();
            case RuntimeValueKind::F16: return Type::f16();
            case RuntimeValueKind::BF16: return Type::bf16();
            case RuntimeValueKind::F32: return Type::f32();
            case RuntimeValueKind::F64: return Type::f64();
            case RuntimeValueKind::Ptr: return Type::ptr();
            case RuntimeValueKind::GCRef: return Type::gcref();
            case RuntimeValueKind::Tagged: return Type::tagged();
            case RuntimeValueKind::Void: return Type::void_type();
            case RuntimeValueKind::I8x16: return Type::i8x16();
            case RuntimeValueKind::I16x8: return Type::i16x8();
            case RuntimeValueKind::F32x4: return Type::f32x4();
            case RuntimeValueKind::F64x2: return Type::f64x2();
            case RuntimeValueKind::I32x4: return Type::i32x4();
            case RuntimeValueKind::I64x2: return Type::i64x2();
            case RuntimeValueKind::F32x8: return Type::f32x8();
            case RuntimeValueKind::F64x4: return Type::f64x4();
            case RuntimeValueKind::I32x8: return Type::i32x8();
            case RuntimeValueKind::I64x4: return Type::i64x4();
        }
        return Type::void_type();
    }

    constexpr bool is_void() const noexcept { return kind_ == RuntimeValueKind::Void; }
    constexpr bool is_i32() const noexcept { return kind_ == RuntimeValueKind::I32; }
    constexpr bool is_i64() const noexcept { return kind_ == RuntimeValueKind::I64; }
    constexpr bool is_f16() const noexcept { return kind_ == RuntimeValueKind::F16; }
    constexpr bool is_bf16() const noexcept { return kind_ == RuntimeValueKind::BF16; }
    constexpr bool is_f32() const noexcept { return kind_ == RuntimeValueKind::F32; }
    constexpr bool is_f64() const noexcept { return kind_ == RuntimeValueKind::F64; }
    constexpr bool is_ptr() const noexcept { return kind_ == RuntimeValueKind::Ptr; }
    constexpr bool is_gcref() const noexcept { return kind_ == RuntimeValueKind::GCRef; }
    constexpr bool is_tagged() const noexcept { return kind_ == RuntimeValueKind::Tagged; }
    // A gcref or a tagged value: a word the collector must see and may update.
    constexpr bool is_gc_root() const noexcept { return is_gcref() || is_tagged(); }
    constexpr bool is_integer() const noexcept { return is_i32() || is_i64(); }
    constexpr bool is_pointer_or_gcref() const noexcept { return is_ptr() || is_gcref(); }
    constexpr bool is_vector() const noexcept {
        return is_v128() || is_v256();
    }
    constexpr bool is_v128() const noexcept {
        return kind_ == RuntimeValueKind::I8x16 || kind_ == RuntimeValueKind::I16x8 ||
               kind_ == RuntimeValueKind::F32x4 || kind_ == RuntimeValueKind::F64x2 ||
               kind_ == RuntimeValueKind::I32x4 || kind_ == RuntimeValueKind::I64x2;
    }
    constexpr bool is_v256() const noexcept {
        return kind_ == RuntimeValueKind::F32x8 || kind_ == RuntimeValueKind::F64x4 ||
               kind_ == RuntimeValueKind::I32x8 || kind_ == RuntimeValueKind::I64x4;
    }
    constexpr bool is_i8x16() const noexcept { return kind_ == RuntimeValueKind::I8x16; }
    constexpr bool is_i16x8() const noexcept { return kind_ == RuntimeValueKind::I16x8; }
    constexpr bool is_f32x4() const noexcept { return kind_ == RuntimeValueKind::F32x4; }
    constexpr bool is_f64x2() const noexcept { return kind_ == RuntimeValueKind::F64x2; }
    constexpr bool is_i32x4() const noexcept { return kind_ == RuntimeValueKind::I32x4; }
    constexpr bool is_i64x2() const noexcept { return kind_ == RuntimeValueKind::I64x2; }
    constexpr bool is_f32x8() const noexcept { return kind_ == RuntimeValueKind::F32x8; }
    constexpr bool is_f64x4() const noexcept { return kind_ == RuntimeValueKind::F64x4; }
    constexpr bool is_i32x8() const noexcept { return kind_ == RuntimeValueKind::I32x8; }
    constexpr bool is_i64x4() const noexcept { return kind_ == RuntimeValueKind::I64x4; }
    constexpr bool is_null() const noexcept { return raw_bits_ == 0; }

    constexpr bool is_u32() const noexcept { return is_i32(); }
    constexpr bool is_u64() const noexcept { return is_i64(); }

    int32_t as_i32() const noexcept {
        return static_cast<int32_t>(static_cast<uint32_t>(raw_bits_ & 0xFFFFFFFFULL));
    }

    uint32_t as_u32() const noexcept {
        return static_cast<uint32_t>(raw_bits_ & 0xFFFFFFFFULL);
    }

    int64_t as_i64() const noexcept {
        if (is_i32()) {
            return static_cast<int64_t>(as_i32());
        }
        return static_cast<int64_t>(raw_bits_);
    }

    uint64_t as_u64() const noexcept {
        return raw_bits_;
    }

    uint16_t as_f16_bits() const noexcept {
        return static_cast<uint16_t>(raw_bits_ & 0xFFFFULL);
    }

    uint16_t as_bf16_bits() const noexcept {
        return static_cast<uint16_t>(raw_bits_ & 0xFFFFULL);
    }

    float as_f32() const noexcept {
        if (is_f16()) return f16_bits_to_f32(as_f16_bits());
        if (is_bf16()) return bf16_bits_to_f32(as_bf16_bits());
        if (is_f32()) {
            float f = 0.0f;
            std::memcpy(&f, &raw_bits_, sizeof(float));
            return f;
        }
        if (is_f64()) {
            double d = 0.0;
            std::memcpy(&d, &raw_bits_, sizeof(double));
            return static_cast<float>(d);
        }
        if (is_i32()) {
            return static_cast<float>(as_i32());
        }
        if (is_i64()) {
            return static_cast<float>(as_i64());
        }
        float f = 0.0f;
        std::memcpy(&f, &raw_bits_, sizeof(float));
        return f;
    }

    double as_f64() const noexcept {
        if (is_f16()) return static_cast<double>(f16_bits_to_f32(as_f16_bits()));
        if (is_bf16()) return static_cast<double>(bf16_bits_to_f32(as_bf16_bits()));
        if (is_f64()) {
            double d = 0.0;
            std::memcpy(&d, &raw_bits_, sizeof(double));
            return d;
        }
        if (is_f32()) {
            float f = 0.0f;
            std::memcpy(&f, &raw_bits_, sizeof(float));
            return static_cast<double>(f);
        }
        if (is_i32()) {
            return static_cast<double>(as_i32());
        }
        if (is_i64()) {
            return static_cast<double>(as_i64());
        }
        double d = 0.0;
        std::memcpy(&d, &raw_bits_, sizeof(double));
        return d;
    }

    float f32_lane(size_t idx) const noexcept {
        float f = 0.0f;
        if (idx < 8) {
            std::memcpy(&f, vec_bytes_ + idx * sizeof(float), sizeof(float));
        }
        return f;
    }

    double f64_lane(size_t idx) const noexcept {
        double d = 0.0;
        if (idx < 4) {
            std::memcpy(&d, vec_bytes_ + idx * sizeof(double), sizeof(double));
        }
        return d;
    }

    int8_t i8_lane(size_t idx) const noexcept {
        int8_t v = 0;
        if (idx < 16) std::memcpy(&v, vec_bytes_ + idx, sizeof(int8_t));
        return v;
    }

    int16_t i16_lane(size_t idx) const noexcept {
        int16_t v = 0;
        if (idx < 8) std::memcpy(&v, vec_bytes_ + idx * sizeof(int16_t), sizeof(int16_t));
        return v;
    }

    int32_t i32_lane(size_t idx) const noexcept {
        int32_t v = 0;
        if (idx < 8) {
            std::memcpy(&v, vec_bytes_ + idx * sizeof(int32_t), sizeof(int32_t));
        }
        return v;
    }

    int64_t i64_lane(size_t idx) const noexcept {
        int64_t v = 0;
        if (idx < 4) {
            std::memcpy(&v, vec_bytes_ + idx * sizeof(int64_t), sizeof(int64_t));
        }
        return v;
    }

    const uint8_t* v128_bytes() const noexcept { return vec_bytes_; }
    uint8_t* v128_bytes_mut() noexcept { return vec_bytes_; }
    const uint8_t* vec_bytes() const noexcept { return vec_bytes_; }
    uint8_t* vec_bytes_mut() noexcept { return vec_bytes_; }

    uintptr_t as_ptr() const noexcept {
        return static_cast<uintptr_t>(raw_bits_);
    }

    template <typename T>
    T* as_native_ptr() const noexcept {
        return reinterpret_cast<T*>(static_cast<uintptr_t>(raw_bits_));
    }

    uintptr_t as_gcref() const noexcept {
        return static_cast<uintptr_t>(raw_bits_);
    }

    void set_gcref(uintptr_t addr) noexcept {
        kind_ = RuntimeValueKind::GCRef;
        raw_bits_ = static_cast<uint64_t>(addr);
    }

    uint64_t raw_bits() const noexcept { return raw_bits_; }
    uint64_t& raw_bits_ref() noexcept { return raw_bits_; }

    bool operator==(const RuntimeValue& other) const noexcept {
        if (kind_ != other.kind_) return false;
        if (is_vector()) {
            size_t sz = is_v256() ? 32 : 16;
            return std::memcmp(vec_bytes_, other.vec_bytes_, sz) == 0;
        }
        return raw_bits_ == other.raw_bits_;
    }

    bool operator!=(const RuntimeValue& other) const noexcept {
        return !(*this == other);
    }

private:
    RuntimeValueKind kind_ = RuntimeValueKind::Void;
    uint64_t raw_bits_ = 0;
    alignas(32) uint8_t vec_bytes_[32];
};

#if defined(_MSC_VER)
#pragma warning(pop)
#endif

// Conversions
inline RuntimeValue val_sext_i64(RuntimeValue v) noexcept {
    return RuntimeValue::from_i64(static_cast<int64_t>(v.as_i32()));
}

inline RuntimeValue val_zext_i64(RuntimeValue v) noexcept {
    return RuntimeValue::from_u64(static_cast<uint64_t>(v.as_u32()));
}

inline RuntimeValue val_trunc_i32(RuntimeValue v) noexcept {
    return RuntimeValue::from_i32(static_cast<int32_t>(v.as_i64()));
}

// fptosi_i32/i64: the truncation, and INT32_MIN/INT64_MIN for NaN and a float
// outside [-2^31, 2^31) or [-2^63, 2^63) (what cvttsd2si/cvttss2si answer; a
// bare cast is undefined there).
inline int32_t fptosi_i32_value(double d) noexcept {
    return d >= -2147483648.0 && d < 2147483648.0 ? static_cast<int32_t>(d) : INT32_MIN;
}

inline int32_t fptosi_i32_value(float f) noexcept {
    return f >= -2147483648.0f && f < 2147483648.0f ? static_cast<int32_t>(f) : INT32_MIN;
}

inline int64_t fptosi_i64_value(double d) noexcept {
    return d >= -9223372036854775808.0 && d < 9223372036854775808.0 ? static_cast<int64_t>(d) : INT64_MIN;
}

inline int64_t fptosi_i64_value(float f) noexcept {
    return f >= -9223372036854775808.0f && f < 9223372036854775808.0f ? static_cast<int64_t>(f) : INT64_MIN;
}

inline RuntimeValue val_fptosi_i32(RuntimeValue v) noexcept {
    return RuntimeValue::from_i32(fptosi_i32_value(v.as_f64()));
}

inline RuntimeValue val_fptosi_i64(RuntimeValue v) noexcept {
    return RuntimeValue::from_i64(fptosi_i64_value(v.as_f64()));
}

inline RuntimeValue val_fptosi_i32_f32(RuntimeValue v) noexcept {
    return RuntimeValue::from_i32(fptosi_i32_value(v.as_f32()));
}

inline RuntimeValue val_fptosi_i64_f32(RuntimeValue v) noexcept {
    return RuntimeValue::from_i64(fptosi_i64_value(v.as_f32()));
}

inline RuntimeValue val_sitofp_f64_i32(RuntimeValue v) noexcept {
    return RuntimeValue::from_f64(static_cast<double>(v.as_i32()));
}

inline RuntimeValue val_sitofp_f64_i64(RuntimeValue v) noexcept {
    return RuntimeValue::from_f64(static_cast<double>(v.as_i64()));
}

inline RuntimeValue val_sitofp_f32_i32(RuntimeValue v) noexcept {
    return RuntimeValue::from_f32(static_cast<float>(v.as_i32()));
}

inline RuntimeValue val_sitofp_f32_i64(RuntimeValue v) noexcept {
    return RuntimeValue::from_f32(static_cast<float>(v.as_i64()));
}

inline RuntimeValue val_fptrunc_f32_f64(RuntimeValue v) noexcept {
    return RuntimeValue::from_f32(static_cast<float>(v.as_f64()));
}

inline RuntimeValue val_fpext_f64_f32(RuntimeValue v) noexcept {
    return RuntimeValue::from_f64(static_cast<double>(v.as_f32()));
}

inline RuntimeValue val_fptrunc_f16_f32(RuntimeValue v) noexcept {
    return RuntimeValue::from_f16_bits(f32_to_f16_bits(v.as_f32()));
}

inline RuntimeValue val_fpext_f32_f16(RuntimeValue v) noexcept {
    return RuntimeValue::from_f32(f16_bits_to_f32(static_cast<uint16_t>(v.raw_bits() & 0xFFFFULL)));
}

inline RuntimeValue val_fptrunc_bf16_f32(RuntimeValue v) noexcept {
    return RuntimeValue::from_bf16_bits(f32_to_bf16_bits(v.as_f32()));
}

inline RuntimeValue val_fpext_f32_bf16(RuntimeValue v) noexcept {
    return RuntimeValue::from_f32(bf16_bits_to_f32(static_cast<uint16_t>(v.raw_bits() & 0xFFFFULL)));
}

inline RuntimeValue val_sqrt_f32(RuntimeValue v) noexcept {
    return RuntimeValue::from_f32(std::sqrt(v.as_f32()));
}

inline RuntimeValue val_sqrt_f64(RuntimeValue v) noexcept {
    return RuntimeValue::from_f64(std::sqrt(v.as_f64()));
}

inline RuntimeValue val_floor_f32(RuntimeValue v) noexcept {
    return RuntimeValue::from_f32(std::floor(v.as_f32()));
}

inline RuntimeValue val_floor_f64(RuntimeValue v) noexcept {
    return RuntimeValue::from_f64(std::floor(v.as_f64()));
}

inline RuntimeValue val_ceil_f32(RuntimeValue v) noexcept {
    return RuntimeValue::from_f32(std::ceil(v.as_f32()));
}

inline RuntimeValue val_ceil_f64(RuntimeValue v) noexcept {
    return RuntimeValue::from_f64(std::ceil(v.as_f64()));
}

inline RuntimeValue val_round_f32(RuntimeValue v) noexcept {
    return RuntimeValue::from_f32(std::round(v.as_f32()));
}

inline RuntimeValue val_round_f64(RuntimeValue v) noexcept {
    return RuntimeValue::from_f64(std::round(v.as_f64()));
}

inline RuntimeValue val_fabs_f32(RuntimeValue v) noexcept {
    return RuntimeValue::from_f32(std::fabs(v.as_f32()));
}

inline RuntimeValue val_fabs_f64(RuntimeValue v) noexcept {
    return RuntimeValue::from_f64(std::fabs(v.as_f64()));
}

inline RuntimeValue val_fmin_f32(RuntimeValue a, RuntimeValue b) noexcept {
    return RuntimeValue::from_f32(std::fmin(a.as_f32(), b.as_f32()));
}

inline RuntimeValue val_fmin_f64(RuntimeValue a, RuntimeValue b) noexcept {
    return RuntimeValue::from_f64(std::fmin(a.as_f64(), b.as_f64()));
}

inline RuntimeValue val_fmax_f32(RuntimeValue a, RuntimeValue b) noexcept {
    return RuntimeValue::from_f32(std::fmax(a.as_f32(), b.as_f32()));
}

inline RuntimeValue val_fmax_f64(RuntimeValue a, RuntimeValue b) noexcept {
    return RuntimeValue::from_f64(std::fmax(a.as_f64(), b.as_f64()));
}

inline RuntimeValue val_bitcast_i64_f64(RuntimeValue v) noexcept {
    return RuntimeValue::from_i64(static_cast<int64_t>(v.raw_bits()));
}

inline RuntimeValue val_bitcast_f64_i64(RuntimeValue v) noexcept {
    double d = 0.0;
    uint64_t b = v.raw_bits();
    std::memcpy(&d, &b, sizeof(double));
    return RuntimeValue::from_f64(d);
}

// The 32-bit pair moves the low word unchanged: as_f32/as_i32 would convert
// numerically across kinds, so both read raw_bits.
inline RuntimeValue val_bitcast_i32_f32(RuntimeValue v) noexcept {
    return RuntimeValue::from_bits(Type::i32(), v.raw_bits() & 0xFFFFFFFFULL);
}

inline RuntimeValue val_bitcast_f32_i32(RuntimeValue v) noexcept {
    return RuntimeValue::from_bits(Type::f32(), v.raw_bits() & 0xFFFFFFFFULL);
}

// Arithmetic & Bitwise
RuntimeValue val_add(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_sub(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_mul(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_sdiv(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_udiv(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_smod(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_umod(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_neg(RuntimeValue val);

RuntimeValue val_and(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_or(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_xor(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_shl(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_lshr(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_ashr(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_not(RuntimeValue val);
RuntimeValue val_clz(RuntimeValue val);
RuntimeValue val_ctz(RuntimeValue val);
RuntimeValue val_popcnt(RuntimeValue val);

// Comparisons (returns i32: 1 for true, 0 for false)
RuntimeValue val_eq(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_ne(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_slt(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_ult(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_sle(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_ule(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_sgt(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_ugt(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_sge(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_uge(RuntimeValue lhs, RuntimeValue rhs);

// Overflow-checked Arithmetic (returns i32: 1 on overflow, 0 on no overflow)
RuntimeValue val_sadd_overflow(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_ssub_overflow(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_smul_overflow(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_uadd_overflow(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_usub_overflow(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_umul_overflow(RuntimeValue lhs, RuntimeValue rhs);

// Vector Operations
RuntimeValue val_vadd(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_vsub(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_vmul(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_vdiv(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_vfma(RuntimeValue a, RuntimeValue b, RuntimeValue c);
RuntimeValue val_fma_f32(RuntimeValue a, RuntimeValue b, RuntimeValue c);
RuntimeValue val_fma_f64(RuntimeValue a, RuntimeValue b, RuntimeValue c);
RuntimeValue val_vneg(RuntimeValue val);
RuntimeValue val_vmin(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_vmax(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_vsqrt(RuntimeValue val);

RuntimeValue val_vand(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_vor(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_vxor(RuntimeValue lhs, RuntimeValue rhs);
RuntimeValue val_vnot(RuntimeValue val);

RuntimeValue val_vbroadcast(Type vec_type, RuntimeValue val);
RuntimeValue val_vextract_lane(RuntimeValue val, uint32_t lane);
RuntimeValue val_vinsert_lane(RuntimeValue vec, RuntimeValue scalar, uint32_t lane);
RuntimeValue val_vshuffle(RuntimeValue v1, RuntimeValue v2, uint32_t mask);
RuntimeValue val_vzero(Type vec_type);
// vcmp_*, vselect, vshl/vlshr/vashr, vconvert, vbitcast, vfloor/vceil/vtrunc/
// vround and vany over the instruction's operands (value_vec_lanes.cpp).
RuntimeValue val_vlanes(Opcode op, Type result_type, const RuntimeValue* operands);

std::string to_string(const RuntimeValue& val);
std::ostream& operator<<(std::ostream& os, const RuntimeValue& val);

namespace interpreter {
    using Value = brass::RuntimeValue;
}

} // namespace brass
