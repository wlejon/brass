# Testing, Fuzzing, GPU Validation & Verification

## Running the Correctness Suite

```bash
cmake -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure -L correctness
```

Each `TEST_CASE` runs in its own process under CTest so a crash isolates to that test. For fast in-process iteration, invoke the test binary directly:

```bash
./build/tests/brass_unit_tests --filter=<substring>   # or --exact=<name>, --list
```

## Linux & AArch64 Execution

- **macOS arm64 (Apple Silicon):** The AArch64 JIT runs natively; CI and nightly builds execute the full correctness suite and differential fuzzer (`brass-fuzz --pipeline=all --seed=1 --iterations=1000`) on `macos-15` arm64 runners. Every test requiring a native tier runs on both x64 and AArch64, except tests targeting Windows x64 unwind data or frame-pointer guarantees specific to Apple's ABI (each notes why).
- **Linux x86_64 & AArch64 (via `qemu-user`):** `scripts/linux-tests.sh` builds and runs both the correctness suite and differential fuzzer natively on x86_64 and cross-compiled for AArch64 under `qemu-user-static`.
  - No root is needed: the first run downloads `qemu-user-static` and the Debian bookworm AArch64 cross toolchain via `apt-get download` into `~/.cache/brass-aarch64`.
  - The AArch64 build uses `cmake/toolchains/aarch64-linux-gnu.cmake`, which sets QEMU as `CMAKE_CROSSCOMPILING_EMULATOR` so CTest discovery and execution work transparently.

```bash
# From Windows with WSL Debian installed (on Linux, drop "wsl -e")
wsl -e bash scripts/linux-tests.sh            # setup, aarch64, then x86_64
wsl -e bash scripts/linux-tests.sh a64        # aarch64 only: build, ctest, fuzz
wsl -e bash scripts/linux-tests.sh fuzz-a64   # one step; see script header
wsl -e env FUZZ_SEEDS=4000 bash scripts/linux-tests.sh fuzz-a64
```

## Differential Fuzzing & Reproducers

`brass-fuzz` compares the MIR interpreter, register-bytecode interpreter, baseline JIT, and optimizing JIT on generated modules:

- Replay a failure with `brass-fuzz --repro=<file>`.
- `--dump-opt=<out>` writes the MIR module after running the optimization pipeline.
- `--unopt-only` replays (or, with `--minimize=`, reduces) the reproducer comparing only the unoptimized JIT against the interpreter, isolating codegen bugs without optimization passes.
- Minimized reproducers can accidentally read memory that removed code used to initialize; narrowing by changing which value the original returns avoids this.

## GPU Kernel Validation

Brass has no link-time CUDA or Vulkan dependency — GPU tests validate and execute kernels dynamically when tools/drivers are present and skip cleanly otherwise:

- **PTX / CUDA:** validates every emitted kernel with `ptxas` and executes against host references on a real GPU when a CUDA driver is loaded.
- **SPIR-V / Vulkan:** validates every emitted module with `spirv-val` when installed and runs ISel tests and fused `MlFusionCompiler::compile_spirv` kernels on a Vulkan 1.2+ device when present (`BRASS_VULKAN_DEVICE=<index>` selects the device).

## Formal Verification & Superoptimization (`brass::verify`)

Brass ships an in-process CDCL bitvector SMT solver (`BVSolver` / `BVContext`) with gate hash-consing, inductive bit-slicing, and IEEE-754 floating-point bit-blasting (modeling NaN, Inf, and signed zero). It backs:

- **Path-sensitive SMT optimization:** guard and dead-branch elimination (`run_smt_guard_elimination`).
- **MIR & GPU superoptimization:** CPU MIR superoptimization (`run_mir_superopt`) and GPU 64→32-bit index narrowing plus magic-multiplier synthesis (`run_gpu_mir_superopt`).
- **Verified LIR peepholes:** x64 LIR superoptimization (`run_x64_lir_superopt`) and ARM64 peephole verification (`verify_arm64_peephole`).
- **Binary GPU auditing:** SPIR-V/PTX memory-safety and barrier-uniformity checks (`verify_spirv_memory_safety`, `verify_spirv_barrier_uniformity`).
