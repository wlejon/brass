#pragma once

#include <cstdint>

namespace brass::math {

// The cases of x ** y that are not worked out from logarithms, on the bits of
// the two, as a template over the world the words are in: machine words
// (fast_pow.cpp), or words that may be any, for a proof. A World has Word, 64
// bits with the operators of C++, and word(c).

template <class Word>
struct PowCase {
    bool answered;  // `answer` is it; else it is |x| ** y, negated if `negative`
    Word answer;
    bool negative;
};

// Whether x is negative, subnormal or no finite number but 0, or y is 0, no
// finite number, of 2^63 or more, or under 2^-65.
template <class Word>
bool pow_may_be_a_case(const Word& ix, const Word& iy) {
    return (ix >> 52) - uint64_t{1} >= uint64_t{0x7fe} ||
           ((iy >> 52) & uint64_t{0x7ff}) - uint64_t{0x3be} >= uint64_t{0x43e - 0x3be};
}

// 0: not an integer, 1: an odd one, 2: an even one. `ay` is finite, not 0 and
// has no sign.
template <class World>
int pow_integer_kind(World&, const typename World::Word& ay) {
    using Word = typename World::Word;
    const Word e = ay >> 52;
    if (e < uint64_t{0x3ff}) return 0;
    if (e > uint64_t{0x3ff + 52}) return 2;
    // The unit's place moved to the top: what is under it is the fraction.
    const Word from_unit = ((ay & ((uint64_t{1} << 52) - 1)) | (uint64_t{1} << 52)) << (e - uint64_t{0x3ff - 11});
    if ((from_unit & ((uint64_t{1} << 63) - 1)) != uint64_t{0}) return 0;
    return from_unit != uint64_t{0} ? 1 : 2;
}

template <class World>
PowCase<typename World::Word> pow_case(World& w, const typename World::Word& ix, const typename World::Word& iy) {
    using Word = typename World::Word;
    constexpr uint64_t kSign = uint64_t{1} << 63, kInf = uint64_t{0x7ff} << 52, kOne = uint64_t{0x3ff} << 52;
    const Word ax = ix & ~kSign, ay = iy & ~kSign;
    const auto is = [&](const Word& answer) { return PowCase<Word>{true, answer, false}; };
    if (ay == uint64_t{0}) return is(w.word(kOne));
    if (ix == kOne) return is(w.word(kOne));
    if (ax > kInf || ay > kInf) return is(w.word(uint64_t{0x7ff8} << 48));
    const bool falls = (iy & kSign) != uint64_t{0};
    if (ay == kInf) {
        if (ax == kOne) return is(w.word(kOne));
        const bool grows = (ax > kOne) != falls;
        return is(w.word(grows ? kInf : 0));
    }
    bool negative = false;
    if ((ix & kSign) != uint64_t{0}) {
        const int kind = pow_integer_kind(w, ay);
        negative = kind == 1;
        if (kind == 0 && ax != uint64_t{0} && ax != kInf) return is(w.word(uint64_t{0x7ff8} << 48));
    }
    const bool nothing = ax == uint64_t{0};
    if (nothing || ax == kInf) return is(w.word((nothing == falls ? kInf : 0) | (negative ? kSign : 0)));
    return {false, w.word(0), negative};
}

} // namespace brass::math
