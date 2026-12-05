#include <brass/mir/hotloop_opt.hpp>
#include <brass/superopt/hotloop_actions.hpp>
#include <brass/mir/scalar_opt.hpp>
#include <cstdint>

namespace brass {

namespace {
#include "hotloop_rules_builtin.inc"
} // namespace

bool run_hotloop_opt(Function& fn, Module& /*mod*/, const HotloopOptOptions& opts) {
    if (!fn.has_body() || !fn.body_ready() || !fn.entry_block()) return false;

    bool changed = false;

    if (opts.enable_bitwise_maj && kHotloopBuiltinRules.enable_bitwise_maj) {
        uint32_t maj_rewrites = 0;
        if (superopt::apply_bitwise_majority_compress(fn, &maj_rewrites)) {
            changed = true;
            if (opts.stats) opts.stats->bitwise_maj_rewrites += maj_rewrites;
        }
    }

    if ((opts.enable_pow2_div && kHotloopBuiltinRules.enable_pow2_div) ||
        (opts.enable_const_div && kHotloopBuiltinRules.enable_const_div)) {
        uint32_t p2 = 0;
        uint32_t cd = 0;
        if (superopt::apply_pow2_and_const_udiv_reduce(fn, &p2, &cd)) {
            changed = true;
            if (opts.stats) {
                opts.stats->pow2_div_rewrites += p2;
                opts.stats->const_div_rewrites += cd;
            }
        }
    }

    if (opts.enable_swar_ascii && kHotloopBuiltinRules.enable_swar_ascii) {
        uint32_t swar_cnt = 0;
        if (superopt::apply_swar_ascii_prefix_transform(fn, &swar_cnt)) {
            changed = true;
            if (opts.stats) opts.stats->swar_ascii_rewrites += swar_cnt;
        }
    }

    if (changed) {
        fn.rebuild_cfg_predecessors();
        scalar_cleanup(fn);
    }
    return changed;
}

} // namespace brass
