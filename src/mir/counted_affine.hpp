#pragma once

#include <brass/mir/function.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <cstdint>
#include <utility>
#include <vector>

// Index arithmetic of counted loops as affine functions of the loop's
// induction variable, for the passes that reason about which element an
// access reads on a given iteration (range-check versioning, carrying a
// stored element to the next iteration's load of it).
namespace brass {
class Builder;
}

namespace brass::counted_affine {

constexpr int64_t kMaxCoef = 64;
constexpr size_t kMaxTerms = 8;
constexpr int64_t kMaxConst = int64_t{1} << 40;

bool const_i64(const Value* v, int64_t& out);

// a*iv + s*iv + sum(coef * term) + c. A term is a loop-invariant i64, or an
// invariant i32 standing for its sign extension.
struct Affine {
    int64_t iv_coef = 0;
    Value* iv_scale = nullptr;  // an invariant multiplying iv
    int64_t iv_scale_coef = 0;  // constant multiplier on iv_scale * iv
    std::vector<std::pair<Value*, int64_t>> terms;
    int64_t c = 0;

    bool add_term(Value* v, int64_t coef);
    bool plus(const Affine& o, int64_t sign);
    bool scale(int64_t k);
    bool is_iv() const { return iv_coef == 1 && !iv_scale && terms.empty() && c == 0; }
    bool is_invariant() const { return iv_coef == 0 && !iv_scale; }
};

bool same_function(const Affine& a, const Affine& b);

class Matcher {
public:
    Matcher(const LoopInfo& loop, const Value* iv) : loop_(loop), iv_(iv) {}

    // An i64 the loop computes (modulo 2^64) as an affine function of iv.
    bool match(Value* v, Affine& out, int depth = 0) const;
    // An i32 the loop computes modulo 2^32 from an affine function of iv:
    // the function it is the low 32 bits of.
    bool match32(Value* v, Affine& out, int depth = 0) const;

private:
    Value* invariant_int32(Value* v) const;

    const LoopInfo& loop_;
    const Value* iv_;
};

struct Counted {
    size_t iv_idx = 0;
    Value* iv = nullptr;
    Value* init = nullptr;
    Value* last = nullptr;  // lim, the last value being last - 1 (slt) or last (sle)
    int64_t step = 1;       // positive constant stride (1 by default, up to 64 when allow_step)
    bool inclusive = false;
    bool iv_is_i32 = false;
    bool wide_cmp = false;  // header compares sext_i64(iv_i32) against i64 lim
    Instruction* hdr_cmp = nullptr;
};

// What a back edge's argument for a header parameter is: itself, or, when
// it is the parameter of a block with one predecessor, what that predecessor
// passes for it (an interrupt poll on the way back takes the value through).
const Value* back_edge_value(const Value* arg);

// `for (iv = init; iv < lim (or <=); iv += step)`, lim loop-invariant, entered
// from `preheader`. When `allow_step` is false, requires `step == 1`; when
// true, accepts any positive constant `1 <= step <= 64`.
bool counted_loop(const LoopInfo& loop, BasicBlock* preheader, Counted& out, bool allow_i32 = false,
                  bool allow_step = false);

// Exact last visited induction variable value for a loop starting at `init`
// with inclusive upper limit `lim_hi` and positive constant `step` (valid when
// `init <= lim_hi`). Returns `lim_hi` unchanged when `step == 1`.
Value* emit_last_iv(Builder& b, Value* init, Value* lim_hi, int64_t step);

} // namespace brass::counted_affine
