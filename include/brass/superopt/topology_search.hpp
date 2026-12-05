#pragma once

#include <brass/mir/function.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/types.hpp>
#include <brass/superopt/jit_bench_harness.hpp>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace brass::superopt {

enum class PredicateTopologyKind : uint8_t {
    LinearOrChain,
    BalancedOrTree,
    ContiguousRange,
    SingleBitMaskEq,
    StridedRangeMask,
    BitmaskSet64,
    EvolvedBvDag,
};

const char* to_string(PredicateTopologyKind kind) noexcept;

struct PredicateSetSpec {
    std::string name;
    Type key_type = Type::i32();
    std::vector<int64_t> constants;
    bool negated = false;
};

enum class SwitchTopologyKind : uint8_t {
    SwitchBaseline,
    LinearSelectChain,
    BalancedBranchBST,
    BitPackedLookup64,
    PerfectHashRegLookup,
};

const char* to_string(SwitchTopologyKind kind) noexcept;

struct ConstMapSwitchSpec {
    std::string name;
    Type key_type = Type::i32();
    Type val_type = Type::i32();
    std::vector<std::pair<int64_t, int64_t>> cases;
    int64_t default_val = 0;
};

struct TopologySearchOptions {
    uint64_t seed = 0xB4A5500D12345678ULL;
    uint32_t evo_budget = 48;
    uint32_t fuzz_vectors = 96;
    double min_speedup_ratio = 1.03; // >= 3% speedup required to beat baseline
    bool verify_x64 = true;
    bool verify_arm64 = true;
    JitBenchConfig bench;
};

struct CandidateTrialReport {
    std::string family;
    bool passed_fuzz = false;
    bool passed_mir_smt = false;
    bool passed_x64_smt = false;
    bool passed_arm64_smt = false;
    bool timed = false;
    double uniform_ns = 0.0;
    double skewed_ns = 0.0;
    double score_ns = 0.0;
    size_t code_bytes = 0;
    std::string note;
};

struct PredicateDiscoveryResult {
    PredicateSetSpec spec;
    PredicateTopologyKind winner = PredicateTopologyKind::LinearOrChain;
    double baseline_ns = 0.0;
    double winner_ns = 0.0;
    double speedup = 1.0;
    uint32_t cegis_rejections = 0;
    uint32_t smt_proofs_passed = 0;
    std::vector<CandidateTrialReport> trials;
};

struct SwitchDiscoveryResult {
    ConstMapSwitchSpec spec;
    SwitchTopologyKind winner = SwitchTopologyKind::SwitchBaseline;
    double baseline_ns = 0.0;
    double winner_ns = 0.0;
    double speedup = 1.0;
    uint32_t cegis_rejections = 0;
    uint32_t smt_proofs_passed = 0;
    std::vector<CandidateTrialReport> trials;
};

struct DiscoveredThresholds {
    uint32_t min_bitmask_set_cardinality = 3;
    uint32_t min_balanced_or_tree_cardinality = 5;
    uint32_t min_bitpacked_switch_cases = 3;
    uint32_t min_perfect_hash_switch_cases = 3;
    uint32_t max_linear_select_chain_cases = 4;
    double geo_predicate_speedup = 1.0;
    double geo_switch_speedup = 1.0;
    uint32_t total_smt_proofs = 0;
    uint32_t total_cegis_rejections = 0;
};

struct DiscoveryCorpusReport {
    std::vector<PredicateDiscoveryResult> predicates;
    std::vector<SwitchDiscoveryResult> switches;
    DiscoveredThresholds thresholds;
};

// Build standalone reference / candidate MIR functions for inspection or testing.
Function* build_predicate_candidate(Module& mod, const std::string& fn_name,
                                    const PredicateSetSpec& spec, PredicateTopologyKind kind);
Function* build_switch_candidate(Module& mod, const std::string& fn_name,
                                 const ConstMapSwitchSpec& spec, SwitchTopologyKind kind);

// Run the 3-gate (Fuzz+CEGIS -> MIR+x64+ARM64 SMT -> JitExecutionEngine) discovery loop.
PredicateDiscoveryResult discover_predicate_topology(const PredicateSetSpec& spec,
                                                     const TopologySearchOptions& opts = {});
SwitchDiscoveryResult discover_switch_topology(const ConstMapSwitchSpec& spec,
                                               const TopologySearchOptions& opts = {});

// Default offline discovery benchmark corpus covering PredicateSet (k=2..12) and ConstMapSwitch (k=3..8).
DiscoveryCorpusReport run_default_discovery_corpus(const TopologySearchOptions& opts = {});

// Rule/threshold emitters (rule_emitter.cpp).
std::string emit_thresholds_inc(const DiscoveryCorpusReport& report);
std::string emit_discovery_report_json(const DiscoveryCorpusReport& report);
bool write_text_file(const std::string& path, const std::string& content);

} // namespace brass::superopt
