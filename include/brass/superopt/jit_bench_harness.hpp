#pragma once

#include <brass/mir/function.hpp>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace brass::superopt {

struct JitBenchConfig {
    uint32_t batch_size = 32768;
    uint32_t warmup_batches = 2;
    uint32_t timed_batches = 11;
    uint64_t seed = 0x5EED123456789ABCULL;
};

struct JitBenchResult {
    bool ok = false;
    double uniform_ns_per_elem = 0.0;
    double skewed_ns_per_elem = 0.0;
    double score_ns = 0.0;
    size_t code_bytes = 0;
    int64_t checksum = 0;
};

// Splices `candidate` (a pure 1-arg i32/i64 -> i32/i64 MIR function) into an
// unoptimized batch-loop driver via `inline_call_site`, compiles directly via
// `JitExecutionEngine` (without running MIR passes on `candidate`), and times
// both uniform (50% hit / 50% near-miss & random miss) and skewed (80/20 Zipf)
// streams on the host CPU.
JitBenchResult benchmark_mir_function(
    const Function& candidate,
    const std::vector<int64_t>& key_set,
    const JitBenchConfig& cfg = {}
);

} // namespace brass::superopt
