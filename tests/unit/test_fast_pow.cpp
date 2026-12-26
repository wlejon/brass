// x ** y (fast_trig.hpp, fast_pow.cpp): node's bits on every platform.

#include "test_framework.hpp"
#include <bit>
#include <brass/runtime/fast_trig.hpp>
#include <cmath>
#include <cstdint>
#include <limits>

using namespace brass;
using namespace brass::test;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

struct PowGolden { double x, y; uint64_t bits; };

// node 26 on x64 Linux: x ** y. Ordinary values, results at and past both ends
// of the range, subnormals, and the special cases.
constexpr PowGolden kPowGoldens[] = {
    {2.0, 0.5, 0x3ff6a09e667f3bcdULL},
    {2.0, 0.08333333333333333, 0x3ff0f38f92d97963ULL},
    {2.0, -0.5833333333333334, 0x3fe55b8108f0ec5eULL},
    {10.0, -0.15, 0x3fe6a77deae8ab8aULL},
    {0.3, 2.2, 0x3fb21c08eb3f512eULL},
    {1.0000000001, 1000000000.0, 0x3ff1aec7b5ce0287ULL},
    {0.9999999, -300000000.0, 0x42a37048eef60d03ULL},
    {440.0, 0.3333333333333333, 0x401e6c7256f9b404ULL},
    {0.001, 1.7, 0x3ee0a88469b64865ULL},
    {7.0, 3.0, 0x4075700000000000ULL},
    {-7.0, 3.0, 0xc075700000000000ULL},
    {-7.0, -2.0, 0x3f94e5e0a72f0539ULL},
    {-1.5, 2.0, 0x4002000000000000ULL},
    {0.1, 3.0, 0x3f50624dd2f1a9fdULL},
    {1.1, 100.0, 0x40caea4e6126bb95ULL},
    {2.0, 1023.5, 0x7fe6a09e667f3bcdULL},
    {2.0, 1024.0, 0x7ff0000000000000ULL},
    {-2.0, 1025.0, 0xfff0000000000000ULL},
    {3.0, 646.2, 0x7ff0000000000000ULL},
    {2.0, -1022.5, 0x000b504f333f9de6ULL},
    {2.0, -1050.3, 0x0000000000cfefc6ULL},
    {-3.0, -673.0, 0x80000000000000a0ULL},
    {10.0, -323.3, 0x0000000000000001ULL},
    {2.0, -1074.0, 0x0000000000000001ULL},
    {2.0, -1076.0, 0x0000000000000000ULL},
    {-2.0, -1077.0, 0x8000000000000000ULL},
    {1e+300, 2.0, 0x7ff0000000000000ULL},
    {1e-300, 2.0, 0x0000000000000000ULL},
    {5e-324, 0.5, 0x1e60000000000000ULL},
    {1e-310, -0.9, 0x79dc34c70a777ae0ULL},
    {1.5, 1e-20, 0x3ff0000000000000ULL},
    {1.5, 10000000000000000000, 0x7ff0000000000000ULL},
    {0.5, 10000000000000000000, 0x0000000000000000ULL},
    {-1.5, 1e+300, 0x7ff0000000000000ULL},
    {0.0, 3.0, 0x0000000000000000ULL},
    {-0.0, 3.0, 0x8000000000000000ULL},
    {-0.0, -3.0, 0xfff0000000000000ULL},
    {-0.0, 2.0, 0x0000000000000000ULL},
    {0.0, -0.5, 0x7ff0000000000000ULL},
    {kInf, -1.0, 0x0000000000000000ULL},
    {-kInf, 3.0, 0xfff0000000000000ULL},
    {-kInf, -3.0, 0x8000000000000000ULL},
    {-kInf, 2.0, 0x7ff0000000000000ULL},
    {0.5, kInf, 0x0000000000000000ULL},
    {0.5, -kInf, 0x7ff0000000000000ULL},
    {2.0, kInf, 0x7ff0000000000000ULL},
    {9.0, 0.0, 0x3ff0000000000000ULL},
};

} // namespace

TEST_CASE("Fast pow - node's bits") {
    for (const auto& g : kPowGoldens) {
        const uint64_t got = std::bit_cast<uint64_t>(math::pow_f64(g.x, g.y));
        CHECK_EQ(got, g.bits);
    }
}

TEST_CASE("Fast pow - NaN") {
    CHECK(std::isnan(math::pow_f64(-2.0, 0.5)));
    CHECK(std::isnan(math::pow_f64(std::numeric_limits<double>::quiet_NaN(), 1.0)));
    CHECK(std::isnan(math::pow_f64(2.0, std::numeric_limits<double>::quiet_NaN())));
}
