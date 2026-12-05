#pragma once

#include <brass/mir/function.hpp>
#include <brass/superopt/hotloop_actions.hpp>
#include <brass/superopt/hotloop_env.hpp>
#include <brass/verify/smt_equiv.hpp>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace brass::superopt {

struct HotloopEvalConfig {
    uint64_t seed = 0xB4A55001ULL;
    uint32_t fuzz_cases = 24;
    uint32_t timing_samples = 9;
    uint32_t smt_max_conflicts = 10000;
    bool run_gate3_isel = true;
    bool run_gate3_arm64 = true;
    bool run_gate4_timing = true;
};

struct HotloopCegisCase {
    std::vector<uint8_t> buf_a;
    std::vector<uint8_t> buf_b;
    int64_t n = 0;
    int32_t extra = 0;
};

struct HotloopEvalResult {
    bool gate1_fuzz_passed = false;
    bool gate2_mir_smt_proven = false;
    bool gate3_x64_isel_ok = false;
    bool gate3_arm64_isel_ok = false;
    bool gate4_timed = false;
    bool fully_proven = false;

    verify::EquivStatus mir_status = verify::EquivStatus::Unknown;
    verify::EquivStatus x64_status = verify::EquivStatus::Unknown;
    verify::EquivStatus arm64_status = verify::EquivStatus::Unknown;

    double baseline_ns_n64 = 0.0;
    double baseline_ns_n4096 = 0.0;
    double candidate_ns_n64 = 0.0;
    double candidate_ns_n4096 = 0.0;
    double speedup_n64 = 1.0;
    double speedup_n4096 = 1.0;
    double geomean_speedup = 1.0;

    size_t baseline_code_bytes = 0;
    size_t candidate_code_bytes = 0;
    uint64_t output_checksum = 0;
    std::string diagnostic;
};

struct HotloopBaselineTiming {
    bool valid = false;
    double ns_n64 = 0.0;
    double ns_n4096 = 0.0;
    size_t code_bytes = 0;
    uint64_t checksum = 0;
};

// Pre-measure baseline native execution time & code size once per hotloop.
HotloopBaselineTiming benchmark_hotloop_baseline(
    const Function& baseline_fn,
    HotloopAbiKind abi,
    const HotloopEvalConfig& cfg = {});

// Run the full 4-Gate Unfakable Verification & Silicon Timing pipeline:
//   Gate 1: 64B-aligned canary-guarded differential Fuzz + CEGIS
//   Gate 2: Unbounded MIR loop/function SMT proof
//   Gate 3: x64 + ARM64 ISel machine-code lowering proof
//   Gate 4: Native C-ABI JitExecutionEngine median-of-9 silicon timing at N=64 and N=4096
HotloopEvalResult evaluate_hotloop_candidate(
    const Function& baseline_fn,
    const Function& candidate_fn,
    HotloopAbiKind abi,
    const HotloopBaselineTiming* cached_baseline,
    std::vector<HotloopCegisCase>& cegis_bank,
    const HotloopEvalConfig& cfg = {});

} // namespace brass::superopt
