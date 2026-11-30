#pragma once
// brass::i128 — a signed 128-bit integer: the compiler's own where it has one
// (GCC, Clang), else MSVC's library type, which has the same arithmetic,
// shifts and comparisons but converts explicitly, and to integers only (to a
// double through i128_to_double).

#include <cmath>
#include <cstdint>

#if defined(__SIZEOF_INT128__)
namespace brass {
__extension__ typedef __int128 i128;
inline double i128_to_double(i128 x) noexcept { return static_cast<double>(x); }
}  // namespace brass
#elif defined(_MSC_VER)
#include <__msvc_int128.hpp>
namespace brass {
using i128 = std::_Signed128;
inline double i128_to_double(i128 x) noexcept {
    // The high word signed (the shift is arithmetic), the low unsigned.
    const int64_t hi = static_cast<int64_t>(x >> 64);
    const uint64_t lo = static_cast<uint64_t>(x);
    return std::ldexp(static_cast<double>(hi), 64) + static_cast<double>(lo);
}
}  // namespace brass
#else
#error "brass needs a 128-bit integer type"
#endif
