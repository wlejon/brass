# Brass Formalization Architecture & Trusted Computing Base (TCB)

This document defines the proof-carrying verification core of `brass` (`include/brass/verify/`, `src/verify/`), its minimal Trusted Computing Base (TCB), the independent proof certificates and protocol models verified across `brass`, `bronze`, and `bro`, and the remaining seams on the roadmap to end-to-end compiler formalization.

---

## 1. Proof-Carrying Verification Core

Every formal SMT verdict across `brass`, `bronze` (`bronze prove-equiv`, `bronze audit`, `bro.solve`, `bro.prove`), `brokernel` (GPU memory-safety & barrier-uniformity receipts), and `bro` (`bro.verify.formal`) flows through `brass::verify::BVContext` and `brass::verify::CDCLSolver`.

To shrink the SAT/LIA search TCB down to small, independently auditable checkers, `brass` supports **proof-producing solving** with independent verification:

### 1.1. Standalone Pure-C11 `brass-lrat-check` TCB & Proof-Bundle Verifier
- **Files:** `tools/brass-lrat-check/{lrat_check.h,main.c,bundle.c}`, `include/brass/verify/{sat_proof.hpp,proof_bundle.hpp}`, `src/verify/{sat_proof.cpp,proof_bundle.cpp}`, `tests/unit/test_formal_tcb_and_encoder_conformance.cpp`, `tests/unit/test_formal_backend_and_lrat_text.cpp`.
- **TCB Isolation:** `brass-lrat-check` is a standalone pure-C11 (`-std=c11 -Wall -Wextra -Wpedantic -Werror -Wconversion`) executable with **zero dependency** on `libbrass`, C++, or third-party libraries. It supports both single-pair verification (`brass-lrat-check <formula.cnf> <proof.lrat>`) and full manifest verification (`brass-lrat-check --bundle [--require-lrat] <bundle_dir>`), with an embedded pure-C11 FIPS 180-4 SHA-256 implementation that hashes each `.cnf` file in a single read during DIMACS parsing (zero TOCTOU), checks `cnf_sha256`, `proof_steps`, `proof_hints`, safe flat filenames (rejecting path traversal), and strict `brass-proof-bundle-v1` schema invariants.
- **Verification Guarantees (`verify_lrat_proof` & `brass-lrat-check`):**
  - Verifies every `Add` step in linear time along its exact LRAT antecedent hint chain (strict unit propagation ending in conflict on the final hint, rejecting satisfied/non-unit/trailing hints, duplicates, tautologies, unknown IDs, deleted clause reuse, empty deletes, or steps after the empty clause).
  - Verifies that the proof terminates by deriving the empty clause `[]`.
  - Cross-checkable via hintless Reverse Unit Propagation (`verify_rup_proof`) and via an independent clean-room non-throwing ASCII DIMACS + LRAT parser/verifier in `test_formal_backend_and_lrat_text.cpp`.
  - `canonicalize_sat_proof` renumbers `original_clauses` (`1..O`), `assumption_clauses` (`O+1..O+A`), and `Add` steps (`O+A+1..`) sequentially (without laundering duplicate IDs) so `export_dimacs_cnf` + `export_lrat` match standard external LRAT checkers (`lrat-check`, `cake_lpr`), alongside `export_drat` (`drat-trim`).
  - `brass-opt --emit-proof-bundle=<dir>` exports self-contained `.cnf` / `.lrat` / `manifest.json` proof bundles directly verifiable by `brass-lrat-check --bundle --require-lrat <dir>`.
- **CDCL Proof Tracing (`CDCLSolver`):**
  - **Files:** `src/verify/bv_cdcl_solver.hpp`, `src/verify/bv_cdcl_core.cpp`, `src/verify/bv_cdcl_proof.cpp`.
  - Enabled on demand (`CDCLSolver(true)` / `enable_proof_recording()` before any clauses are added; zero overhead when off).
  - Records exact LRAT hints for original clauses, level-0 unit simplifications & propagations, 1-UIP conflict analysis + recursive learned-clause minimization (ordered by ascending trail position), `reduce_db` deletions, and multi-assumption UNSAT cores (`extract_assumption_proof`).
  - Live checking of CDCL SAT UNSAT results can be enabled globally via `BRASS_VERIFY_SAT_PROOFS=1` or `brass::verify::set_verify_sat_proofs(true)` (use `solve_nonzero_certified` with `require_checked_proof = true` to require a verified certificate on every UNSAT).

### 1.2. Exact Farkas & Branch-and-Bound LIA Proof Checker
- **Files:** `include/brass/verify/bv_simplex.hpp`, `src/verify/bv_simplex_internal.hpp`, `src/verify/bv_simplex_proof.cpp`, `src/verify/bv_simplex.cpp`, `src/verify/bv_simplex_bv.cpp`.
- **Verification Guarantees (`verify_farkas_certificate`, `verify_lia_proof`):**
  - On LRA infeasibility, `LraSimplex::check_lra_certified` extracts a sparse positive rational Farkas multiplier vector directly from the conflict tableau row.
  - On LIA infeasibility, `LraSimplex::check_lia_certified` extracts a complete Branch-and-Bound proof tree (`LiaProofNode`: `Branch(var, floor)` splits with `Farkas` or `GcdEq` leaves).
  - The independent checker in `bv_simplex_proof.cpp` validates all magnitudes within overflow-safe `i128` rational bounds (`[-2^62, 2^62]`, depth-capped recursion) and checks every leaf directly against the original `LinearProblemSpec` ($\lambda_k > 0$, $\sum_k \lambda_k a_{k,j} = 0$ for every variable $j$, $\sum_k \lambda_k b_k < 0$, and integer GCD divisibility), removing simplex pivots and branch-and-bound search from the TCB.
  - `bv_simplex_bv.cpp` enforces strict operand-width equality (`Add`/`Sub`/`Neg`/`Mul`/`Shl`), widening checks (`SExt`: `n.width >= a.width`, `ZExt`: `n.width > a.width`), and signed overflow bounds so modular wraparound or width mismatches cannot produce false UNSAT certificates.

### 1.3. Raw No-Rewrite `BVContext` & Proof-Carrying `solve_nonzero_certified`
- **Files:** `include/brass/verify/bv_solver.hpp`, `src/verify/bv_solver.cpp`, `src/verify/bv_certified.cpp`.
- `BVContext(/*raw_no_rewrite=*/true)` disables construction-time algebraic, interval, FP (`simplify_fp_*`), and array read-over-write folding so formulas are passed unrewritten into the bit-blaster + LRAT proof checker (`CertifiedSolveOutcome::constructed_without_rewrites == true`), including across `eliminate_arrays_and_uf` theory lowering.
- When `CertifiedSolveOptions::require_checked_proof = true`:
  - Pure-BV `Sat` verdicts are verified by concrete replay (`ctx.eval_concrete(bad_cond, model) != 0`).
  - `Unsat` verdicts require an accepted certificate: `ConstantFalse` (unrewritten root constant `0`), `SimplexFarkasProof` (verified by `verify_lia_proof`), or `LratSatProof` (full exact bit-blasted CDCL without heuristic shortcuts, verified by `verify_lrat_proof`).
  - Queries containing Arrays or Uninterpreted Functions set `used_theory_lowering = true` (indicating `eliminate_arrays_and_uf` lowered the query before proof checking, and `Sat` models are not marked `independently_verified`).

### 1.4. VC-Bound SHA-256 GPU Proof Bundles (MIR & End-to-End Binary SPIR-V)
- **Files:** `include/brass/verify/verify_sha256.hpp`, `src/verify/verify_sha256.cpp`, `include/brass/verify/gpu_proof_receipt.hpp`, `src/verify/gpu_proof_receipt.cpp`, `src/verify/gpu_proof_bundle.cpp`, `src/verify/gpu_proof_spirv_bundle.cpp`, `src/verify/gpu_proof_bundle_internal.hpp`.
- `GpuExecTrace::div_zero_safe` is tracked as an explicit proof obligation (`domain.no_div_zero` / `barrier.no_div_zero`) across MIR, SPIR-V, and PTX symbolic execution and is never assumed into downstream bounds/barrier VCs.
- `issue_gpu_mir_proof_bundle` / `verify_gpu_mir_proof_bundle` and `issue_gpu_mir_spirv_proof_bundle` / `verify_gpu_mir_spirv_proof_bundle` bind SHA-256 digests of contracts, prover options, SPIR-V words, VCs, and deterministic bit-blasted DIMACS CNF to checked LRAT proofs, with **zero SAT search** during verification (validating a single `GLCompute` entry point, fixed `ExecutionModeLocalSize`, rejecting specialization constants, validating `OpControlBarrier` scopes/semantics, and certifying MIR↔SPIR-V equivalence).

### 1.5. Proof-Carrying Compiler Pipeline (Bronze IL, MIR, ISel, Regalloc, MC Emit, Bytecode, Loops & Autodiff)
- **Files:** `include/brass/verify/{smt_equiv.hpp,regalloc_equiv.hpp,mc_equiv.hpp,bytecode_equiv.hpp,autodiff_verify.hpp}`, `src/verify/{certified_vc_internal.hpp,mir_equiv.cpp,mir_loop_equiv.cpp,mir_loop_equiv_multi.cpp,lir_equiv.cpp,lir_equiv_arm64.cpp,x64_isel_equiv.cpp,arm64_isel_equiv.cpp,regalloc_equiv.cpp,mc_decode_x64.cpp,mc_equiv_x64.cpp,mc_decode_arm64.cpp,mc_equiv_arm64.cpp,bytecode_equiv.cpp,pipeline_tv.cpp,autodiff_verify.cpp}`, `bronze/src/check/prove_il_mir_equiv.{h,cpp}`.
- **Bronze IL ↔ Bronze IL & Bronze IL ↔ Brass MIR (`bronze_il_mir_tv_tests`):** Certifies Bronze IL optimization passes and `il2mir` lowering on pure primitive scalar functions via LRAT with zero-SAT-search certificate replay, backed by exact IEEE-754 `SiToFp`, `FpToSi`, and bounded-integer `FAdd`/`FSub` bit-blasting (`bv_blast_fp.cpp`).
- **MIR ↔ MIR (`verify_mir_equivalence_certified` / `verify_mir_equivalence_certificate`):** Runs MIR symbolic execution with `forbid_solver_rewrites = true` and optional `raw_no_rewrite = true` (`BVContext(true)` + raw byte-address aliasing), certifying both `"mismatch"` and `"no_truncation"` with zero-SAT-search certificate replay.
- **x64 & ARM64 LIR Block/Function/Peephole & Regalloc (`test_formal_regalloc_and_arm64_tv`):** Certifies `Pre-RA LIR == Post-RA LIR` across x64 & AArch64 (`verify_x64_regalloc_equivalence_certified`, `verify_arm64_regalloc_equivalence_certified`) and AArch64 block/function/peephole equivalence (`verify_arm64_lir_*`), wired into `pipeline_tv`.
- **x64 & ARM64 ISel (`verify_x64_isel_equivalence_certified`, `verify_arm64_isel_equivalence_certified`):** Certifies MIR↔LIR equivalence plus `"no_truncation"` VCs with zero-SAT-search certificate replay.
- **x64 & ARM64 Machine Code & FastInterpreter Bytecode (`test_formal_mc_and_bytecode_tv`, `test_formal_tcb_and_encoder_conformance`):** Certifies `Post-RA x64 LIR == Decoded x86-64 Bytes`, `Post-RA AArch64 LIR == Decoded AArch64 Words`, and `Brass MIR == FastInterpreter Bytecode` via LRAT, cross-checked against differential symbolic-encoder conformance.
- **Unbounded Loop k-Induction (`verify_mir_loop_equivalence_certified`):** Certifies base case and inductive step VCs via LRAT, failing closed on cyclic/back-to-earlier multi-loop edges (`j < s`) or missing incoming edges.
- **Autodiff Verification (`verify_autodiff`):** Routes SMT verification through `solve_nonzero_certified` with explicit IEEE-754 non-finite (`NaN`/`±Inf`) rejection.

### 1.6. Lowering Soundness Suites (Integer BV, Array/UF, BV-to-LIA, IEEE-754 Bit-Level FP)
- **Files:** `tests/unit/test_formal_mir_and_bitblast.cpp`, `tests/unit/test_formal_lowering_soundness.cpp`.
- **All 39 Integer `BVOp`s + `is_square` Squaring (`test_formal_mir_and_bitblast.cpp`):** Exhaustive 4-bit and non-power-of-two 5-bit LRAT soundness + direct `BitBlaster` CNF SAT completeness (zero `try_concrete_search` bypass) against an independent textbook reference in `BVContext(true)`.
- **Array/UF Lowering (`test_formal_lowering_soundness.cpp`):** Verifies McCarthy read-over-write, double-store overwrite, commutativity on distinct indices, `Ite` distribution, EUF unary/transitive/nested/multi-arg congruence, SAT counterexamples in direct `BitBlaster` CNF, and fail-closed rejection of unsupported array `Eq` / mismatched index or argument widths in `BVContext(true)`.
- **BV-to-LIA Simplex Differential Conformance (`test_formal_lowering_soundness.cpp`):** Differential cross-check of `solve_linear_bv_simplex_certified` across 1-bit, 4-bit, 5-bit, and 61/62/63/64-bit boundaries, widened signed/unsigned linear systems, negated comparisons, genuine Branch-and-Bound splits (`branches_checked > 0`), 0-bit `ZExt` & width-mismatch regressions, and modular wraparound traps (`x + 1 <s x`, `Neg(INT_MIN)`, `Shl`/`Mul` overflow).
- **IEEE-754 Bit-Level FP Conformance (`test_formal_lowering_soundness.cpp`):** Verifies all raw-mode bit-blasted f32 & f64 ops (`FAbs`, `FNeg`, `FpExt`, `FEq`..`FGe`, `FMin`, `FMax`, `FAdd`/`FSub`/`FMul` both-sided `±0`/`±1`/`*2` & `x+x` identities) across all IEEE-754 special classes (`±0.0`, `±min_subnorm`, `±max_subnorm`, `±min_norm`, `±1.0`, `±MAX`, `±Inf`, `±qNaN`, payloaded `qNaN`, `±sNaN`) via direct `BitBlaster` CNF SAT completeness (with model replay), LRAT UNSAT soundness, universal 2^32/2^64 symbolic LRAT identities, and conservative `Unknown`/over-approximation checks on general unfolded symbolic FP arithmetic (`FAdd`/`FSub`/`FMul`/`FDiv`/`FSqrt`/`FFma`).

### 1.7. Executable Protocol Models, Direct Real-Code Explorers & Five-Repo Gate (`brass`, `bronze`, `bro`, `htmlayout`, `broaudio`)
- **Moving Generational + Incremental GC (`brass/tests/unit/test_gc_protocol_model.cpp`):** Bounded exhaustive BFS model checker over `docs/gc_contract.md` with 5 fault injections and concrete replay against live `brass::gc::Heap`.
- **`bronze` & `bro` Certified Solving:** `bronze/src/check/certified_solve_helper.h` (`solveNonzeroCertifiedFirst`) wires `solve_nonzero_certified` across `bronze prove-equiv`, `bronze audit` (`package_audit.cpp` + `"smtCertified"` in JSON output), `bro.solve`, `bro.prove`, and `bro/src/bronze_host/host_verify_formal.cpp` (`bro.verify.formal`).
- **`bro` Runtime Protocol Checkers & Direct Real-Code Explorers (`bro/tests/unit/test_state_machines.cpp`, `test_direct_real_code_explorer.h`, `bro/src/scene/vulkan/frame/scene_frame_graph_verify.{h,cpp}`):**
  - **Vulkan 2D Lifetime (`VulkanQueue` + `VulkanFrames` + `VulkanSwapchain`):** 83k+ `VulkanFrames` states + 28k+ `VulkanSwapchain` states + live GPU replay.
  - **Vulkan 3D Scene Frame Graph (`SceneFrameGraph`):** Deterministic barrier/layout/render-scope hazard prover verifying canonical 1x/4x MSAA sync/async 3D passes and 9 hazard regressions.
  - **Direct Real-Code Exploration & Lockstep Conformance:** Drives real `TileTree`, `RollbackSession`, `ScrollLayerSet`, `AppPermissions`, and `WebGLRing` directly alongside bounded exhaustive protocol models.
- **`htmlayout` Incremental Layout Oracle (`htmlayout/tests/test_incremental_oracle.cpp`):** 742 bit-exact incremental-vs-full layout checks (including `hitBounds`/`scrollBounds` and table/flex/grid/block dirty propagation).
- **`broaudio` Lock-Free RT Audio Prover (`broaudio/tests/test_rt_protocol_formal.cpp`):** Exhaustive two-step QSBR RCU swap model + live replay and exhaustive SPSC `RingBuffer` DFS & bulk wraparound verification.
- **Unified Five-Repo Gate:** `../bro/scripts/verify-formal.sh` runs all 18 formal gates across `brass`, `bronze`, `bro`, `htmlayout`, and `broaudio` under `BRASS_VERIFY_SAT_PROOFS=1`.

---

## 2. Current TCB Boundary & Remaining Formalization Seams

### Checked by Minimal Standalone Verifiers Today
- SAT UNSAT search & proof bundles (`CDCLSolver` -> standalone pure-C11 `brass-lrat-check` with FIPS 180-4 SHA-256 + `--bundle` manifest verifier + `verify_lrat_proof` / `verify_rup_proof`)
- LRA/LIA UNSAT search (`LraSimplex` -> `verify_lia_proof` / `verify_farkas_certificate`)
- Pure-BV concrete `Sat` witness validation (`BVContext::eval_concrete`)
- VC-bound SHA-256 MIR & end-to-end MIR+SPIR-V GPU safety bundles (`verify_gpu_mir_proof_bundle`, `verify_gpu_mir_spirv_proof_bundle`, zero SAT search)
- Proof-carrying Bronze IL↔MIR, MIR↔MIR, unbounded loop k-induction, x64/ARM64 ISel, x64/ARM64 regalloc, x64/ARM64 machine-code emit, and FastInterpreter bytecode translation validation (zero-SAT-search certificate verifiers)
- Exhaustive small-width + special-class LRAT + direct `BitBlaster` CNF completeness conformance across all 39 integer `BVOp`s, `is_square`, Array/UF lowering, BV-to-LIA Simplex, IEEE-754 bit-level FP circuits, and x64/ARM64 symbolic encoders
- Bounded exhaustive protocol models, direct real-code explorers, incremental layout oracle, Vulkan 3D scene frame-graph hazard prover, and RT audio protocol provers across all 5 repos

### Still Trusted (Future Formalization Seams)
1. **Arbitrary-Width Lowering & General Symbolic FP Arithmetic (`bv_blast_*.cpp`, `bv_theories.cpp`, `bv_simplex_bv.cpp`)**: Validated via exhaustive small-width/special-class LRAT conformance, `BRASS_Z3_ORACLE`, and strict SAT model replay rather than emitting formal proof terms connecting arbitrary-width BV/FP/Array terms to CNF or linear inequalities; general unfolded symbolic FP arithmetic (`FAdd`/`FSub`/`FMul`/`FDiv`/`FSqrt`/`FFma`) outside exact integer subsets conservatively returns `Unknown` in raw certified mode.
2. **Remaining Compiler & Runtime Seams**: Multi-tier `brass-opt --emit-proof-bundle` export (currently MIR-only from CLI), branching/heap Bronze IL-to-MIR lowering, stack maps & OSR/deopt state-map certification, SIMD/vectorization TV, PTX/MSL binary lowering, `proveLayout` ↔ `htmlayout` conformance, and `bronze` float/MaxSMT extensions (`solve_fn_ext.cpp`).
3. **External Mechanized Proof Assistants**: `export_dimacs_cnf` + `export_lrat` are compatible with external formally verified checkers (`cake_lpr`, `lrat-check`) where installed; mechanizing `docs/semantics.md` and `docs/gc_contract.md` in Lean 4 / Rocq / TLA+ remains a future milestone.
