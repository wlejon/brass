#pragma once

#include <brass/mir/function.hpp>
#include <brass/mir/module.hpp>
#include <cstdint>

namespace brass {

struct TopologyOptStats {
    uint32_t predicate_rewrites = 0;
    uint32_t switch_rewrites = 0;
    uint32_t branch_chain_rewrites = 0;
};

struct TopologyOptOptions {
    bool enable_predicate_rewrites = true;
    bool enable_switch_rewrites = true;
    bool enable_branch_chain_rewrites = true;
    TopologyOptStats* stats = nullptr;
};

// Zero-online-SMT MIR pass applying hardware-proven instruction & dispatch
// topologies discovered offline by `brass-superopt` (topology_thresholds_builtin.inc).
bool run_topology_opt(Function& fn, Module& mod, const TopologyOptOptions& opts = {});

} // namespace brass
