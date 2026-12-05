#pragma once

#include <brass/mir/function.hpp>
#include <brass/mir/module.hpp>
#include <cstdint>

namespace brass {

struct HotloopOptStats {
    uint32_t bitwise_maj_rewrites = 0;
    uint32_t pow2_div_rewrites = 0;
    uint32_t swar_ascii_rewrites = 0;
    uint32_t const_div_rewrites = 0;
};

struct HotloopOptOptions {
    bool enable_bitwise_maj = true;
    bool enable_pow2_div = true;
    bool enable_swar_ascii = true;
    bool enable_const_div = true;
    HotloopOptStats* stats = nullptr;
};

// Zero-online-SMT, zero-NN deterministic O(N) MIR pass applying proven-equivalent
// hotloop & body transforms discovered offline by `brotensor_hotloop_iterator`
// (backed by `src/mir/hotloop_rules_builtin.inc`).
bool run_hotloop_opt(Function& fn, Module& mod, const HotloopOptOptions& opts = {});

} // namespace brass
