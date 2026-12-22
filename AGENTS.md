# brass: Agent Instructions

`brass` is a standalone C++20 compiler backend, JIT/AOT code generator, and GPU shader/kernel compiler for the `bro` ecosystem. It has zero external link-time dependencies (pure C++20 STL; CUDA, Vulkan, and Metal drivers/runtimes are loaded dynamically at runtime when GPU tests run).

## Build & Test

```bash
# Configure & build (Linux / macOS, Ninja)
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

## Formal Verification Gates (Agent Inner Loop)

All formal tests run in ~15 s total with zero external solver dependencies; always rebuild after edits (`--build` or `cmake --build build --target ... -j4`) and export `BRASS_VERIFY_SAT_PROOFS=1` so every LRAT/Farkas certificate is independently re-checked. See [docs/formalization.md](docs/formalization.md).

| If you touched... | Run immediately |
|---|---|
| `src/verify/` (CDCL, bitblaster, theories, FP, proofs, GPU receipt, proof bundles) | `cmake --build build --target test_formal_proof_core test_formal_vc_and_raw_bv test_formal_mir_and_bitblast test_formal_lowering_soundness test_formal_tcb_and_encoder_conformance -j4 && (export BRASS_VERIFY_SAT_PROOFS=1; ./build/tests/test_formal_proof_core && ./build/tests/test_formal_vc_and_raw_bv && ./build/tests/test_formal_mir_and_bitblast && ./build/tests/test_formal_lowering_soundness && ./build/tests/test_formal_tcb_and_encoder_conformance)` |
| `src/mir/` optimization passes (`gvn`, `sccp`, `cfg_simplify`, `scalar_opt`, loops, `autodiff`) | `cmake --build build --target test_formal_pipeline_tv brass-opt brass-lrat-check -j4 && BRASS_VERIFY_SAT_PROOFS=1 ./build/tests/test_formal_pipeline_tv` |
| `src/target/x64/`, `src/target/aarch64/` ISel, peephole, or MC encoders | `cmake --build build --target test_formal_backend_and_lrat_text test_formal_regalloc_and_arm64_tv test_formal_mc_and_bytecode_tv test_formal_pipeline_tv -j4 && (export BRASS_VERIFY_SAT_PROOFS=1; ./build/tests/test_formal_backend_and_lrat_text && ./build/tests/test_formal_regalloc_and_arm64_tv && ./build/tests/test_formal_mc_and_bytecode_tv && ./build/tests/test_formal_pipeline_tv)` |
| `src/vm/` (bytecode lowering / `FastInterpreter`) or `tools/brass-lrat-check/` | `cmake --build build --target test_formal_mc_and_bytecode_tv test_formal_tcb_and_encoder_conformance brass-lrat-check -j4 && (export BRASS_VERIFY_SAT_PROOFS=1; ./build/tests/test_formal_mc_and_bytecode_tv && ./build/tests/test_formal_tcb_and_encoder_conformance)` |
| `src/codegen/linear_scan*`, `live_range*`, `emit_*`, `src/gc/`, `src/runtime/*deopt*` | `cmake --build build --target test_formal_regalloc_stackmap_deopt test_formal_regalloc_and_arm64_tv test_gc_protocol_model -j4 && (export BRASS_VERIFY_SAT_PROOFS=1; ./build/tests/test_formal_regalloc_stackmap_deopt && ./build/tests/test_formal_regalloc_and_arm64_tv && ./build/tests/test_gc_protocol_model)` |
| Any public header under `include/brass/` | `cmake --build build --target brass_public_headers_check brass_c_headers_check -j4` |
| Ecosystem-wide fast gate (`brass` + `bronze` + `bro` + `htmlayout` + `broaudio`) | `../bro/scripts/verify-formal.sh --build --repo brass` (or `--repo all`) |

## CMake Options & Targets

- **Options:** `BRASS_BUILD_DOMAIN_BUILDERS` (ON), `BRASS_BUILD_FUZZ` (ON at top-level), `BRASS_BUILD_SHARED` (ON at top-level), `BRASS_BUILD_TOOLS` (ON at top-level), `BRASS_BUILD_TESTS` (ON at top-level), `BRASS_INSTALL` (ON at top-level), `BRASS_SPIRV_HEADERS_DIR` (defaults to `third_party/spirv-headers/include`), `BRASS_VULKAN_INCLUDE_DIR` (auto-detected via `VULKAN_SDK`).
- **Libraries & tools:** `brass` (`brass::brass`, static), `brass_shared` (`brass::shared`, shared C API + exported symbols), `brass-opt`, `brass-lrat-check`, `brass-fuzz`, `brass-superopt`, `brass_unit_tests`, `brass_benchmarks`, `brass_gc_pause_bench`, `brass_public_headers_check`, `brass_c_headers_check`.

## Architecture & Directory Map

| Path | Contents |
|---|---|
| `include/brass/` | Public C++20 headers and strict C11 C API (`include/brass/brass_c_api.h`, `include/brass/embedding/brass_c_api.h`). |
| `src/mir/` | Typed SSA MIR (`i8`/`i16`/`i32`/`i64`/`f16`/`bf16`/`f32`/`f64`/`ptr`/`gcref`/`tagged`, 128/256-bit SIMD), verifier, interpreter, optimizer passes (SCCP, GVN, PRE, SROA, BCE, PEA, loop opts, vectorization, hotloop opt). |
| `src/codegen/` | LIR, liveness analysis, linear-scan register allocator with live-range splitting, DAG scheduler, software pipeliner, baseline & optimizing JIT (`JitExecutionEngine`), `KernelBuilder`, and ML fusion builders. |
| `src/target/x64/`, `src/target/aarch64/` | CPU ISels, encoders, emitters, frames, and unwinders (Win64 SEH, SysV `.eh_frame`, macOS Compact Unwind). |
| `src/target/ptx/`, `src/target/spirv/`, `src/target/msl/` | GPU backends (typed PTX IR, SPIR-V compute + vertex/fragment graphics, Metal Shading Language) sharing `src/target/gpu_structurize.cpp`. |
| `src/object/` | Deterministic COFF (`.obj`), ELF64 (`.o`), Mach-O (`.o`), PE DLL, ELF `.so`, and Mach-O `.dylib` writers + `ModuleCompiler`. |
| `src/runtime/`, `src/gc/`, `src/cache/`, `src/debug/` | Precise moving GC & stack maps, deoptimization/OSR, runtime patching, coroutines, EH, artifact cache, and debugger/perf sinks. |
| `src/superopt/`, `src/verify/` | 4-gate hotloop superoptimizer and SMT/symbolic equivalence provers (MIR, x64 ISel, ARM64 ISel, SPIR-V shaders). |
| `docs/` | Technical references: [mir_reference.md](docs/mir_reference.md), [lowering_guide.md](docs/lowering_guide.md), [embedding.md](docs/embedding.md), [embedding_guide.md](docs/embedding_guide.md), [gc_contract.md](docs/gc_contract.md), [speculation_and_deopt.md](docs/speculation_and_deopt.md), [ptx_backend_design.md](docs/ptx_backend_design.md), [ptx_kernel_authoring.md](docs/ptx_kernel_authoring.md), [spirv_backend_design.md](docs/spirv_backend_design.md), [gpu_portability.md](docs/gpu_portability.md). |

## Hard Rules & Invariants

- **File size limits:** Keep every source file strictly under 1,000 lines; decompose cleanly along semantic seams (never exceed 2,000 lines).
- **Strict C11 C API:** `include/brass/brass_c_api.h` and `include/brass/embedding/brass_c_api.h` must compile cleanly as strict C11 (`brass_c_headers_check`).
- **IEEE-754 strictness:** Never enable `-ffast-math` or unsafe FP contractions; preserve NaN, signed zero, and rounding semantics across interpreters and native backends.
- **Zero link-time GPU SDK dependencies:** Do not link CUDA, Vulkan, or Metal SDKs into `brass`; use dynamic loading (`src/gpu/`) for on-device runtime tests.
- **Branch trampolines in ISel:** Both x64 and AArch64 `lower_branch_if` must place edge block-argument copies in dedicated trampoline blocks so every basic block ends cleanly in `Jcc` + `Jmp` (never emit `ParallelCopy` after `Jcc` inside a block).
