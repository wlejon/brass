#pragma once

#include <brass/superopt/hotloop_actions.hpp>
#include <brass/superopt/hotloop_env.hpp>
#include <brass/superopt/hotloop_verifier_bench.hpp>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace brass::superopt {

struct HotloopWinnerRecord {
    std::string name;
    std::string origin;
    HotloopAbiKind abi = HotloopAbiKind::GenericInterpreter;
    std::vector<HotloopAction> actions;
    HotloopEvalResult eval;
    std::string winner_mir;
};

struct HotloopRuleSummary {
    bool enable_bitwise_maj = true;
    bool enable_pow2_div = true;
    bool enable_swar_ascii = true;
    bool enable_const_div = true;
    uint32_t proven_winners = 0;
    uint32_t total_smt_proofs = 0;
    uint32_t total_cegis_rejections = 0;
    double geomean_speedup = 1.0;
};

// Build the 12-kernel real ecosystem hotloop corpus (mirroring brass, brotensor, bronze).
std::vector<HotloopSpec> build_default_hotloop_corpus();

// Load additional .mir files from a file or directory and extract loop-bearing hotloops.
std::vector<HotloopSpec> load_hotloops_from_mir_path(std::string_view path);

// Emit C++ rule table for `src/mir/hotloop_rules_builtin.inc`.
std::string emit_hotloop_rules_inc(const std::vector<HotloopWinnerRecord>& winners,
                                   const HotloopRuleSummary& summary);

// Emit JSON receipt report of proven hotloop winners & optional per-round training history.
std::string emit_hotloop_receipts_json(const std::vector<HotloopWinnerRecord>& winners,
                                       const HotloopRuleSummary& summary,
                                       std::string_view extra_json_fields = "");

// Emit concatenated MIR of all proven faster winners.
std::string emit_hotloop_winners_mir(const std::vector<HotloopWinnerRecord>& winners);

// Lightweight non-neural greedy beam baseline (used by `brass-superopt --hotloops`).
std::vector<HotloopWinnerRecord> run_greedy_hotloop_discovery(
    const std::vector<HotloopSpec>& corpus,
    uint32_t max_depth = 3,
    const HotloopEvalConfig& cfg = {});

} // namespace brass::superopt
