# brass — Agent Instructions

`brass` is a standalone C++20 compiler backend, JIT/AOT code generator, and GPU shader/kernel compiler for the `bro` ecosystem. It has zero external link-time dependencies (pure C++20 STL; CUDA, Vulkan, and Metal drivers/runtimes are loaded dynamically at runtime when GPU tests run).

## Build & Test

```bash
# Configure & build (Linux / macOS — Ninja)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4

# Windows (Visual Studio multi-config; do not use MinGW)
cmake -B build && cmake --build build --config Release

# Run tests
ctest --test-dir build -L correctness --output-on-failure
ctest --test-dir build -L perf --output-on-failure
./build/tests/brass_unit_tests --filter=HotloopOpt

# Helper scripts
bash scripts/linux-tests.sh
bash scripts/z3-oracle-gate.sh
```

## CMake Options & Targets

- **Options:** `BRASS_BUILD_TESTS` (ON), `BRASS_BUILD_BENCHMARKS` (ON), `BRASS_BUILD_TOOLS` (ON), `BRASS_BUILD_EXAMPLES` (ON), `BRASS_BUILD_SHARED` (ON), `BRASS_INSTALL` (ON).
- **Libraries & tools:** `brass` (static), `brass_shared` (shared, C API + exported symbols), `brass-opt`, `brass-fuzz`, `brass-superopt`, `brass_unit_tests`, `brass_public_headers_check`, `brass_c_headers_check`.

## Architecture & Directory Map

- `include/brass/` — public C++ headers and strict C11 C API (`include/brass/c_api/`).
- `src/mir/` — typed SSA MIR (`i8`/`i16`/`i32`/`i64`/`f16`/`bf16`/`f32`/`f64`/`ptr`/`gcref`/`tagged`, 128/256-bit SIMD), verifier, interpreter, optimizer passes (SCCP, GVN, PRE, SROA, BCE, PEA, loop opts, vectorization, hotloop opt).
- `src/codegen/` — LIR, liveness analysis, linear-scan register allocator with live-range splitting, DAG scheduler, software pipeliner, baseline & optimizing JIT (`JitExecutionEngine`), `KernelBuilder` & ML fusion builders.
- `src/target/x64/` & `src/target/aarch64/` — CPU ISels, encoders, emitters, frames, and unwinders (Win64 SEH, SysV `.eh_frame`, macOS Compact Unwind).
- `src/target/ptx/`, `src/target/spirv/`, `src/target/msl/` — GPU backends (typed PTX IR, SPIR-V compute + vertex/fragment graphics, Metal Shading Language) sharing `src/target/gpu_structurize.cpp`.
- `src/object/` — deterministic COFF (`.obj`), ELF64 (`.o`), Mach-O (`.o`), PE DLL, ELF `.so`, and Mach-O `.dylib` writers + `ModuleCompiler`.
- `src/runtime/`, `src/gc/`, `src/cache/`, `src/debug/` — precise moving GC & stack maps, deoptimization/OSR, runtime patching, coroutines, EH, artifact cache, and debugger/perf sinks.
- `src/superopt/`, `src/verify/` — 4-gate hotloop superoptimizer and SMT/symbolic equivalence provers (MIR, x64 ISel, ARM64 ISel, SPIR-V shaders).
- `docs/` — technical references: [mir_reference.md](docs/mir_reference.md), [lowering_guide.md](docs/lowering_guide.md), [embedding.md](docs/embedding.md), [gc_contract.md](docs/gc_contract.md), [speculation_and_deopt.md](docs/speculation_and_deopt.md), [ptx_backend_design.md](docs/ptx_backend_design.md), [ptx_kernel_authoring.md](docs/ptx_kernel_authoring.md), [spirv_backend_design.md](docs/spirv_backend_design.md), [gpu_portability.md](docs/gpu_portability.md).

## Hard Rules & Invariants

- **File size limits:** Keep every source file strictly under 1,000 lines; decompose cleanly along semantic seams (never exceed 2,000 lines).
- **Strict C11 C API:** Headers under `include/brass/c_api/` must compile cleanly as strict C11 (`brass_c_headers_check`).
- **IEEE-754 strictness:** Never enable `-ffast-math` or unsafe FP contractions; preserve NaN, signed zero, and rounding semantics across interpreters and native backends.
- **Zero link-time GPU SDK dependencies:** Do not link CUDA, Vulkan, or Metal SDKs into `brass`; use dynamic loading (`src/gpu/`) for on-device runtime tests.
- **Branch trampolines in ISel:** Both x64 and AArch64 `lower_branch_if` must place edge block-argument copies in dedicated trampoline blocks so every basic block ends cleanly in `Jcc` + `Jmp` (never emit `ParallelCopy` after `Jcc` inside a block).
