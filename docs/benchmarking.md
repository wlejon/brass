# Performance Tracking & Ratchet

Benchmarks live in `tests/benchmarks` and run under the `perf` CTest label, which also checks results against per-machine ratchet goldens.

## Running Benchmarks & Ratchets

```bash
# Run performance targets and ratchets via CTest
ctest --test-dir build --output-on-failure -L perf

# Run the benchmark binary directly
build_vs/tests/Release/brass_benchmarks.exe --check-ratchet    # gate: exit 1 on regression
build_vs/tests/Release/brass_benchmarks.exe --update-ratchet   # record this machine's goldens
```

`brass_gc_pause_bench` separately reports the heap's minor and full collection pauses against the size of the live old generation.

## Per-Machine Goldens

- Goldens live in `bench/hosts/<host>.json`, keyed by host name (lower case, first DNS label; `--host` or `BRASS_BENCH_HOST` overrides it).
- Ratios compare Brass against native code built by the host compiler for that CPU, and `compile_speed` is a raw wall time, so numbers are only meaningful against the same machine.
- A machine without a goldens file reports its numbers and passes.

## Pass / Fail Policy

- Each key's measurement (median over repetitions) may regress past its golden by at most that key's margin: **10%** by default, unless `RatchetPolicy` in `tests/benchmarks/bench_ratchet.hpp` or the host's goldens file widens it for a noisier key.
- There are no separate aspiration targets: design claims such as `gc_model_speedup` (stack-map GC beating a shadow stack, higher is better) and `compile_speed` are gated by their goldens like every other key.
- `interp_*` keys measure the fast interpreter's time divided by the baseline JIT's time on the same MIR, with the interpreter running on its own program so nothing tiers up. (Using native C++ as the denominator shifted 10–13% when relinking changed alignment; re-baseline `interp_*` whenever baseline JIT codegen changes.)

## Load Guard & Core Pinning

- The suite measures CPU load before and during each run and flags a busy machine, whose numbers should neither be trusted nor recorded.
- On Windows, the benchmark thread is pinned to a single logical CPU (`--cpu`, `BRASS_BENCH_CPU`; `-1` disables pinning) to prevent migration across heterogeneous cores.
- Under CTest, both ratchets (`performance_ratchet`, `gc_pause_ratchet`) run serially and treat the load guard as a verdict:
  - A regression on a quiet machine fails immediately.
  - A regression while other processes kept the machine busy is retried up to three attempts.
  - If the machine stays busy through every attempt that regressed, the test exits with code `77` (reported by CTest as **skipped**, not passed).

## Re-Baselining (`--update-ratchet`)

- Runs the suite `--runs` times (default `5`), each run in its own process so bimodal keys sample their per-process mode, and writes each key's median to this host's file without touching other hosts.
- Refuses to write if the load guard detected a busy machine (`--force` overrides).
- When a key's runs spread past half its margin on a host, `--update-ratchet` also writes `"margin.<key>"` equal to the worst run's excursion plus the base margin. For example, `fib` on `halo` (Strix Halo) and `interp_prime_sieve_100k` on Windows and macOS pick one of two per-process speeds 20–35% apart, so those keys carry wider margins on those hosts. (On `halo`, scalar `f64` matmul baselines can also be bimodal under load, though the alternate mode only lowers the ratio.)
- Always re-baseline on a quiet machine, and use more runs (`--runs=8`, or `12` on `halo`) so minority modes are observed.
