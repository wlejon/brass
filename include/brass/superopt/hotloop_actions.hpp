#pragma once

#include <brass/mir/function.hpp>
#include <brass/mir/module.hpp>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace brass::superopt {

inline constexpr size_t kNumHotloopActions = 20;

enum class HotloopAction : uint8_t {
    LicmCleanup = 0,
    IvsrPointerWalk = 1,
    Unroll2 = 2,
    Unroll4 = 3,
    Unroll8 = 4,
    Unroll2ReductionJam = 5,
    Unroll4ReductionJam = 6,
    VectorizeSimd128 = 7,
    VectorizeAvx2_256 = 8,
    SlpBlockVectorize = 9,
    ConstOrPow2UdivStrengthReduce = 10,
    DiamondToBranchlessSelect = 11,
    BitwiseLogicCompress = 12,
    EGraphSaturate = 13,
    MirSuperoptAndTopology = 14,
    FmaFusion = 15,
    SccpAndGvn = 16,
    AssociativeTreeBalance = 17,
    LoadAheadSchedule = 18,
    SwarAsciiByteScan = 19,
};

std::string_view hotloop_action_name(HotloopAction act) noexcept;

// Returns a 20-bit bitmask of legal actions for `fn` at search `depth`.
uint32_t compute_legal_hotloop_actions(const Function& fn, uint32_t depth);

// Apply `act` in-place on `fn` (belonging to `mod`).
// Rebuilds CFG predecessors and validates `verify_function(fn)`.
// Returns true iff `fn` changed AND passed `verify_function`.
// If an action breaks MIR invariants, `fn` is NOT guaranteed clean — callers should clone before applying.
bool apply_hotloop_action(Function& fn, Module& mod, HotloopAction act);

// Shared atomic helpers also used by production `hotloop_opt`:
bool apply_bitwise_majority_compress(Function& fn, uint32_t* rewrites_out = nullptr);
bool apply_pow2_and_const_udiv_reduce(Function& fn, uint32_t* pow2_out = nullptr, uint32_t* const_out = nullptr);
bool apply_swar_ascii_prefix_transform(Function& fn, uint32_t* rewrites_out = nullptr);
bool apply_associative_tree_balance(Function& fn);
bool apply_load_ahead_schedule(Function& fn);

} // namespace brass::superopt
