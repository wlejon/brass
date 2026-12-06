# brass

[![CI](https://github.com/wlejon/brass/actions/workflows/ci.yml/badge.svg)](https://github.com/wlejon/brass/actions/workflows/ci.yml)
[![Nightly](https://github.com/wlejon/brass/actions/workflows/nightly.yml/badge.svg)](https://github.com/wlejon/brass/releases/tag/nightly)
[![CodeQL](https://github.com/wlejon/brass/actions/workflows/codeql.yml/badge.svg)](https://github.com/wlejon/brass/actions/workflows/codeql.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An optimizing code-generation backend, GPU shader/kernel compiler, moving GC runtime, and formal verification library for dynamic languages. Standalone C++20 library with CMake; core backend of the [bro ecosystem](https://github.com/wlejon/bro/blob/main/docs/ecosystem.md).

## Capabilities

- **Precise GC in registers:** `gcref` and NaN-boxed `tagged` values live in registers between safepoints; linear-scan spills live refs and emits binary stack maps (`BSCM`) so a moving collector updates pointers with no shadow stack.
- **Generational moving heap (`gc::Heap`):** per-thread copying young gen + non-moving mark-region (Immix-style) old gen + large-object space in one reserved range, with card-marking, weak refs, ephemerons, finalizers, and verify/stress modes ([docs/gc_contract.md](docs/gc_contract.md)).
- **Tiered execution & OSR:** reference MIR interpreter, register-bytecode interpreter, baseline JIT, optimizing JIT, and on-stack replacement for hot loops, validated by a differential fuzzer.
- **Speculation, deopt & patching:** `guard` instructions with out-of-line exit stubs and deopt resume tables ([docs/speculation_and_deopt.md](docs/speculation_and_deopt.md)), plus single-write atomic code patching for ICs on x64 and AArch64 ([docs/patching_protocol.md](docs/patching_protocol.md)).
- **Optimizing pipeline:** GVN/GVN-PRE, SCCP, SROA, partial escape analysis & allocation sinking, range/bounds-check elimination, inlining, loop transforms (unswitch, unroll, tile, fuse, distribute, array contraction), and write-barrier elimination.
- **SIMD, loops & control flow:** SLP and loop vectorization (`v128`/`v256`, FMA), affine loop dependence analysis & parallel runtime, exceptions (`invoke`/`landing_pad`/`throw`/`resume`), and coroutines (`coro_create`/`suspend`/`resume`).
- **Deterministic object files & linkers:** byte-identical COFF (Win64 `.pdata`/`.xdata`), ELF64 (`.eh_frame`), and Mach-O objects, plus built-in PE DLL, ELF `.so`, and Mach-O `.dylib` linkers.
- **PTX & MSL GPU backends:** single-source `KernelBuilder` MIR lowers to PTX (`PtxTarget`, `wmma` 16×16×16 `coop_*`, dynamic CUDA driver loader) and Metal Shading Language (`MslTarget`, `simdgroup_matrix` `coop_*`, FP16/BF16) with zero link-time GPU SDK dependencies.
- **SPIR-V GPU backend:** `SpirvTarget` lowers MIR to SPIR-V 1.5 compute/vertex/fragment shaders (`third_party/spirv-headers`, `VK_KHR_cooperative_matrix`, `MlFusionCompiler::compile_spirv`), with a dynamic Vulkan loader (`gpu/vulkan_driver`) and binary lifter/verifier.
- **SMT solver & formal verification (`brass::verify`):** in-process CDCL bitvector + IEEE-754 solver (`BVSolver` / `BVContext`) backing SMT guard elimination, MIR/GPU superoptimization, verified x64/ARM64 peepholes, and binary SPIR-V/PTX memory/barrier audits ([docs/testing.md](docs/testing.md)).

## Using Brass in Your Project

### Installed via CMake (`find_package`)

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
cmake --install build --prefix /usr/local
```

```cmake
find_package(brass CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE brass::shared) # or brass::brass (static C++20 API)
```

### Embedded via `FetchContent`

```cmake
include(FetchContent)
FetchContent_Declare(brass
    GIT_REPOSITORY https://github.com/wlejon/brass.git
    GIT_TAG        main
)
# Optional: skip domain builders and fuzzer for a smaller JIT/AOT build
set(BRASS_BUILD_DOMAIN_BUILDERS OFF CACHE BOOL "" FORCE)
set(BRASS_BUILD_FUZZ OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(brass)

target_link_libraries(my_app PRIVATE brass::brass)
```

### `pkg-config` & Examples

```bash
cc main.c $(PKG_CONFIG_PATH=/usr/local/lib/pkgconfig pkg-config --cflags --libs brass) -o app
```

Complete runnable projects live in [`examples/`](examples) (`c_jit`, `c_mir_patch`, `cpp_jit`).

## Building & Testing

Requires CMake ≥ 3.20, Ninja, and a C++20 compiler (GCC 12+, Clang 15+, or MSVC 2022).

```bash
cmake -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure -L correctness   # unit + differential suite
ctest --test-dir build --output-on-failure -L perf          # benchmarks + ratchet
```

See [docs/testing.md](docs/testing.md) for Linux/AArch64 QEMU testing, differential fuzzing, and GPU kernel validation, and [docs/benchmarking.md](docs/benchmarking.md) for per-machine ratchet goldens and load guards.

## Documentation

| Doc | Contents |
|---|---|
| [docs/mir_reference.md](docs/mir_reference.md) | MIR reference specification |
| [docs/semantics.md](docs/semantics.md) | Optimization passes and semantics specification |
| [docs/gc_contract.md](docs/gc_contract.md) | Moving garbage collector design and contract |
| [docs/speculation_and_deopt.md](docs/speculation_and_deopt.md) | Speculation, guards, deoptimization, and OSR |
| [docs/patching_protocol.md](docs/patching_protocol.md) | Runtime code patching and concurrency rules |
| [docs/lowering_guide.md](docs/lowering_guide.md) | Consumer's guide to lowering into Brass MIR |
| [docs/embedding_guide.md](docs/embedding_guide.md) | `libbrass` embedding guide (public C-ABI) |
| [docs/embedding.md](docs/embedding.md) | Host engine and heap embedding guide |
| [docs/artifact_cache.md](docs/artifact_cache.md) | On-disk artifact and native module cache |
| [docs/ptx_backend_design.md](docs/ptx_backend_design.md) | PTX backend design |
| [docs/ptx_kernel_authoring.md](docs/ptx_kernel_authoring.md) | Writing GPU kernels with `KernelBuilder` |
| [docs/gpu_portability.md](docs/gpu_portability.md) | GPU portability and backend-neutral intrinsics |
| [docs/spirv_backend_design.md](docs/spirv_backend_design.md) | SPIR-V backend design |
| [docs/testing.md](docs/testing.md) | Linux/AArch64 QEMU, fuzzing, GPU tests, and `brass::verify` |
| [docs/benchmarking.md](docs/benchmarking.md) | Performance tracking, ratchet policy, and load guard |

## License

[MIT](LICENSE)
