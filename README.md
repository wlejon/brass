# brass

[![CI](https://github.com/wlejon/brass/actions/workflows/ci.yml/badge.svg)](https://github.com/wlejon/brass/actions/workflows/ci.yml)
[![Nightly](https://github.com/wlejon/brass/actions/workflows/nightly.yml/badge.svg)](https://github.com/wlejon/brass/releases/tag/nightly)
[![CodeQL](https://github.com/wlejon/brass/actions/workflows/codeql.yml/badge.svg)](https://github.com/wlejon/brass/actions/workflows/codeql.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A compiler backend for dynamic languages: an optimizing JIT and ahead-of-time compiler for x64 and AArch64, interpreters, a moving garbage collector, a GPU shader and kernel compiler, and the solver that checks what they produce. It is a standalone C++20 library built with CMake, and does without LLVM and system linkers.

[bronze](https://github.com/wlejon/bronze) compiles JavaScript and WebAssembly with it, and [bro](https://github.com/wlejon/bro) its GPU programs; see the [bro ecosystem](https://github.com/wlejon/bro/blob/main/docs/ecosystem.md).

A front end builds MIR, a typed SSA form ([docs/mir_reference.md](docs/mir_reference.md)), with `mir::Builder`, from text, or over the C API. Brass runs it at once in an interpreter, compiles it in memory, or writes object files, shared libraries, PTX, Metal source or SPIR-V.

## Capabilities

- **Precise GC in registers:** `gcref` and NaN-boxed `tagged` values live in registers between safepoints; linear-scan spills live refs and emits binary stack maps (`BSCM`) so a moving collector updates pointers with no shadow stack.
- **Generational moving heap (`gc::Heap`):** per-thread copying young gen + non-moving mark-region (Immix-style) old gen + large-object space in one reserved range, with card-marking, weak refs, ephemerons, finalizers, and verify/stress modes ([docs/gc_contract.md](docs/gc_contract.md)).
- **Tiered execution & OSR:** a register-bytecode interpreter, baseline JIT and optimizing JIT, compiling on background threads, with on-stack replacement for hot loops. A hot loop runs baseline code while its optimized entry is being made, and code that keeps being left is dropped and compiled again from newer feedback. A plain MIR interpreter is the reference the differential fuzzer compares every tier with.
- **Artifact cache:** compiled native modules are kept on disk under a key of everything the compile read ([docs/artifact_cache.md](docs/artifact_cache.md)).
- **Speculation, deopt & patching:** `guard` instructions with out-of-line exit stubs and deopt resume tables ([docs/speculation_and_deopt.md](docs/speculation_and_deopt.md)), plus single-write atomic code patching for ICs on x64 and AArch64 ([docs/patching_protocol.md](docs/patching_protocol.md)).
- **Optimizing pipeline:** GVN/GVN-PRE, SCCP, SROA, partial escape analysis & allocation sinking, range/bounds-check elimination, inlining, loop transforms (unswitch, unroll, tile, fuse, distribute, array contraction), and write-barrier elimination.
- **SIMD, loops & control flow:** SLP and loop vectorization (`v128`/`v256`, FMA), affine loop dependence analysis & parallel runtime, exceptions (`invoke`/`landing_pad`/`throw`/`resume`), and coroutines (`coro_create`/`suspend`/`resume`).
- **Deterministic object files & linkers:** byte-identical COFF (Win64 `.pdata`/`.xdata`), ELF64 (`.eh_frame`), and Mach-O objects, plus built-in PE DLL, ELF `.so`, and Mach-O `.dylib` linkers.
- **Debug information:** DWARF and CodeView, unwind tables for JIT code, and registration with native debuggers and `perf`.
- **Automatic differentiation:** forward (JVP) and reverse (VJP) mode over MIR, through calls and loops, with checkpointing.
- **PTX & MSL GPU backends:** single-source `KernelBuilder` MIR lowers to PTX (`PtxTarget`, `wmma` 16×16×16 `coop_*`, dynamic CUDA driver loader) and Metal Shading Language (`MslTarget`, `simdgroup_matrix` `coop_*`, FP16/BF16) with zero link-time GPU SDK dependencies.
- **SPIR-V GPU backend:** `SpirvTarget` lowers MIR to SPIR-V 1.5 compute/vertex/fragment shaders (`third_party/spirv-headers`, `VK_KHR_cooperative_matrix`, `MlFusionCompiler::compile_spirv`), with a dynamic Vulkan loader (`gpu/vulkan_driver`) and binary lifter/verifier.
- **SMT solver (`brass::verify`):** an in-process CDCL solver for bitvectors and IEEE-754 floats (`BVSolver` / `BVContext`), used for guard elimination, MIR and GPU superoptimization, x64/ARM64 peepholes, and memory-safety and barrier audits of SPIR-V and PTX.

## Checking What It Compiles

Tests and tools can ask of a particular compile whether its result does what its input does (translation validation). There are such checks for MIR passes, instruction selection, register allocation, stack maps and deopt states, the emitted x64 and AArch64 machine code (SIMD included), the interpreter's bytecode, and SPIR-V.

An answer of "the same" can carry a certificate: an LRAT proof for the SAT solver's part, a Farkas or branch-and-bound proof for linear arithmetic. [`tools/brass-lrat-check`](tools/brass-lrat-check) checks LRAT proofs and bundles of them. It is a separate C11 program that shares no code with the solver.

This is not a proof of the whole compiler: each check covers the function it is given, and not every operation is covered. What stays trusted, first of all the translation of MIR and machine instructions into formulas, is listed in [docs/formalization.md](docs/formalization.md).

## Command-Line Tools

| Tool | What it does |
|---|---|
| `brass-opt` | runs passes over MIR text; `--emit-proof-bundle=<dir>` writes certificates for the MIR passes, `--emit-full-proof-bundle=<dir>` down to machine code and bytecode |
| `brass-fuzz` | makes random modules, compares the interpreters and JITs on them, and reduces what differs |
| `brass-superopt` | searches for shorter instruction sequences |
| `brass-lrat-check` | checks proofs and proof bundles |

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
| [docs/formalization.md](docs/formalization.md) | What the proofs and models cover, and what is trusted |
| [docs/benchmarking.md](docs/benchmarking.md) | Performance tracking, ratchet policy, and load guard |

## License

[MIT](LICENSE)
