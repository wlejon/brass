# Brass Formalization Architecture & Trusted Computing Base (TCB)

This document defines the proof-carrying verification core of `brass` (`include/brass/verify/`, `src/verify/`), its minimal Trusted Computing Base (TCB), the independent proof certificates and protocol models verified across `brass`, `bronze`, and `bro`, and the remaining seams on the roadmap to end-to-end compiler formalization.

---

## 1. Proof-Carrying Verification Core

Every formal SMT verdict across `brass`, `bronze` (`bronze prove-equiv`, `bro.solve`, `bro.prove`), `brokernel` (GPU memory-safety & barrier-uniformity receipts), and `bro` (`bro.verify.formal`) flows through `brass::verify::BVContext` and `brass::verify::CDCLSolver`.

To shrink the SAT/LIA search TCB down to small, independently auditable checkers, `brass` supports **proof-producing solving** with independent verification:

### 1.1. Minimal Standalone LRAT / RUP SAT Proof Checker
- **Files:** `include/brass/verify/sat_proof.hpp`, `src/verify/sat_proof.cpp`.
- **TCB Isolation:** Deliberately has **zero dependency** on `CDCLSolver`, `BitBlaster`, or `BVContext`. Operates solely on 1-indexed DIMACS clauses (`1..num_vars`, `num_vars <= INT32_MAX`, rejecting `0` and `INT32_MIN` literals).
- **Verification Guarantees (`verify_lrat_proof`):**
  - Verifies every `Add` step in linear time along its exact LRAT antecedent hint chain (strict unit propagation ending in conflict on the final hint, rejecting satisfied/non-unit/trailing hints, duplicates, tautologies, unknown IDs, deleted clause reuse, empty deletes, or steps after the empty clause).
  - Verifies that the proof terminates by deriving the empty clause `[]`.
  - Cross-checkable via hintless Reverse Unit Propagation (`verify_rup_proof`).
  - `canonicalize_sat_proof` renumbers `original_clauses` (`1..O`), `assumption_clauses` (`O+1..O+A`), and `Add` steps (`O+A+1..`) sequentially (without laundering duplicate IDs) so `export_dimacs_cnf` + `export_lrat` match standard external LRAT checkers (`lrat-check`, `cake_lpr`), alongside `export_drat` (`drat-trim`).
- **CDCL Proof Tracing (`CDCLSolver`):**
  - **Files:** `src/verify/bv_cdcl_solver.hpp`, `src/verify/bv_cdcl_core.cpp`, `src/verify/bv_cdcl_proof.cpp`.
  - Enabled on demand (`CDCLSolver(true)` / `enable_proof_recording()` before any clauses are added; zero overhead when off).
  - Records exact LRAT hints for original clauses, level-0 unit simplifications & propagations, 1-UIP conflict analysis + recursive learned-clause minimization (ordered by ascending trail position), `reduce_db` deletions, and multi-assumption UNSAT cores (`extract_assumption_proof`).
  - Live checking of CDCL SAT UNSAT results can be enabled globally via `BRASS_VERIFY_SAT_PROOFS=1` or `brass::verify::set_verify_sat_proofs(true)` (note: fast-path `solve_nonzero` still uses `propagate_conjunct_bounds` and Stage 1 heuristics; use `solve_nonzero_certified` with `require_checked_proof = true` to require a verified certificate on every UNSAT).

### 1.2. Exact Farkas & Branch-and-Bound LIA Proof Checker
- **Files:** `include/brass/verify/bv_simplex.hpp`, `src/verify/bv_simplex_internal.hpp`, `src/verify/bv_simplex_proof.cpp`, `src/verify/bv_simplex.cpp`, `src/verify/bv_simplex_bv.cpp`.
- **Verification Guarantees (`verify_farkas_certificate`, `verify_lia_proof`):**
  - On LRA infeasibility, `LraSimplex::check_lra_certified` extracts a sparse positive rational Farkas multiplier vector directly from the conflict tableau row.
  - On LIA infeasibility, `LraSimplex::check_lia_certified` extracts a complete Branch-and-Bound proof tree (`LiaProofNode`: `Branch(var, floor)` splits with `Farkas` or `GcdEq` leaves).
  - The independent checker in `bv_simplex_proof.cpp` validates all magnitudes within overflow-safe `i128` rational bounds (`[-2^62, 2^62]`, depth-capped recursion) and checks every leaf directly against the original `LinearProblemSpec` ($\lambda_k > 0$, $\sum_k \lambda_k a_{k,j} = 0$ for every variable $j$, $\sum_k \lambda_k b_k < 0$, and integer GCD divisibility), removing simplex pivots and branch-and-bound search from the TCB.

### 1.3. Raw No-Rewrite `BVContext` & Proof-Carrying `solve_nonzero_certified`
- **Files:** `include/brass/verify/bv_solver.hpp`, `src/verify/bv_solver.cpp`, `src/verify/bv_certified.cpp`.
- `BVContext(/*raw_no_rewrite=*/true)` disables construction-time algebraic, interval, FP (`simplify_fp_*`), and array read-over-write folding so formulas are passed unrewritten into the bit-blaster + LRAT proof checker (`CertifiedSolveOutcome::constructed_without_rewrites == true`), including across `eliminate_arrays_and_uf` theory lowering.
- When `CertifiedSolveOptions::require_checked_proof = true`:
  - Pure-BV `Sat` verdicts are verified by concrete replay (`ctx.eval_concrete(bad_cond, model) != 0`).
  - `Unsat` verdicts require an accepted certificate:
    - `ProofCertificateKind::ConstantFalse` (the root node passed to the solver is already `BVOp::Const(0)` — only unrewritten when `constructed_without_rewrites == true`),
    - `ProofCertificateKind::SimplexFarkasProof` (verified by `verify_lia_proof` with deterministic `hash_lia_proof`), or
    - `ProofCertificateKind::LratSatProof` (full exact bit-blasted CDCL without interval-narrowing shortcuts or heuristic UNSAT tiers, verified by `verify_lrat_proof`).
  - Queries containing Arrays or Uninterpreted Functions set `used_theory_lowering = true` (indicating `eliminate_arrays_and_uf` lowered the query before proof checking, and `Sat` models are not marked `independently_verified`).

### 1.4. VC-Bound SHA-256 GPU Proof Bundles (MIR & End-to-End Binary SPIR-V)
- **Files:** `include/brass/verify/verify_sha256.hpp`, `src/verify/verify_sha256.cpp`, `include/brass/verify/gpu_proof_receipt.hpp`, `src/verify/gpu_proof_receipt.cpp`, `src/verify/gpu_proof_bundle.cpp`, `src/verify/gpu_proof_spirv_bundle.cpp`, `src/verify/gpu_proof_bundle_internal.hpp`.
- **Separation of `div_zero_safe` vs `domain_assumption`:** `GpuExecTrace::div_zero_safe` is tracked as an explicit proof obligation (`domain.no_div_zero` / `barrier.no_div_zero`) across MIR, SPIR-V, and PTX symbolic execution and is never assumed into downstream bounds/barrier VCs; `GpuExecTrace::domain_assumption` carries only inductive loop-exit relations.
- **MIR VC-Bound `GpuCertifiedBundle` (`issue_gpu_mir_proof_bundle` / `verify_gpu_mir_proof_bundle`):**
  - Uses zero-dependency FIPS 180-4 SHA-256 (`sha256_spirv_words`, `sha256_gpu_contract`, `sha256_gpu_prover_options`, `sha256_gpu_vc_records`).
  - Extracts every memory-safety (alignment, shared bounds, global bounds, trace completion), division-by-zero, and two-thread barrier/collective uniformity VC with `env.forbid_solver_rewrites = true` and discharges each via `solve_nonzero_certified(..., prefer_lrat_only = true)`.
  - `verify_gpu_mir_proof_bundle` performs **zero SAT search**: it checks all SHA-256 bindings, re-derives every expected VC and deterministic bit-blasted DIMACS CNF SHA-256 (`compute_certified_vc_cnf_sha256`), rejects dummy `x && !x` proofs / forged `ConstantFalse` / non-empty `assumption_clauses`, runs `verify_lrat_proof` on every LRAT record, and recomputes the exact expected `GpuProofReceipt` header.
- **End-to-End MIR + Binary SPIR-V Bundle (`issue_gpu_mir_spirv_proof_bundle` / `verify_gpu_mir_spirv_proof_bundle`):**
  - Extends MIR certification directly to the emitted binary SPIR-V words: validates a single `GLCompute` `OpEntryPoint`, fixed `ExecutionModeLocalSize` matching the contract, rejects specialization constants (`SpecId`, `BuiltInWorkgroupSize`, `OpSpecConstant*`) so `VkSpecializationInfo` cannot invalidate proven bounds at pipeline creation, validates `OpControlBarrier` execution/memory scopes & semantics (excluding `OpMemoryBarrier` from control barriers), checks all `spv_trace.accesses` bounds & alignment directly on the SPIR-V IR, and certifies MIR↔SPIR-V equivalence with zero SAT search in `verify_gpu_mir_spirv_proof_bundle`.
- **Legacy `GpuProofReceipt` / `GpuProofBundle` (Schema v1 / v2):** Retained for backwards compatibility (`71` / `95` byte binary receipts).

### 1.5. Proof-Carrying MIR↔MIR Translation Validation & Exhaustive Bit-Blaster Conformance
- **Files:** `include/brass/verify/smt_equiv.hpp`, `src/verify/mir_equiv.cpp`, `src/verify/mir_sym_exec.hpp`, `src/verify/mir_sym_exec.cpp`, `src/verify/mir_sym_exec_inst.cpp`, `tests/unit/test_formal_mir_and_bitblast.cpp`.
- **`verify_mir_equivalence_certified` & Zero-SAT-Search `verify_mir_equivalence_certificate`:**
  - Runs MIR symbolic execution with `forbid_solver_rewrites = true` (disabling internal uncertified `solve_nonzero` / interval division rewrites and heuristic `is_local_alloca` store skipping) and optional `raw_no_rewrite = true` (`BVContext(true)` + explicit raw byte-address aliasing in `InitMemEnv::read_init_byte`).
  - Never bypasses through uncertified loop-induction heuristics: certifies BOTH `"mismatch"` and (when completion is not statically constant 1, including bounded loops and raw mode) `"no_truncation"` via `solve_nonzero_certified` (`prefer_lrat_only = true` by default).
  - `verify_mir_equivalence_certificate` verifies a `CertifiedMirEquivResult` against `(before, after, opts)` with **zero SAT search**: re-derives every VC, checks `query_smt2_sha256`, per-VC `vc_smt2_sha256`, deterministic `cnf_sha256` against attached `SatProof`, `used_theory_lowering`, `constructed_without_rewrites`, rejects forged `ConstantFalse` (and stray payloads on `ConstantFalse`) / dummy proofs / smuggled assumptions / spoofed step counts, and independently runs `verify_lrat_proof`.
- **Exhaustive Bit-Blaster Conformance (`test_formal_mir_and_bitblast.cpp`):**
  - Verifies all 39 integer `BVOp`s (`Not`, `Neg`, `Clz`, `Ctz`, `Popcnt`, `And`, `Or`, `Xor`, `Add`, `Sub`, `Mul`, `UDiv`, `URem`, `SDiv`, `SRem`, `Shl`, `LShr`, `AShr`, `Eq`..`Sge`, `UAddOvf`..`SMulOvf`, multi-bit `Ite`, `Extract`, `Concat`, `ZExt`, `SExt`, plus the `is_square` Wallace-tree squaring path `Mul(x,x)`/`UMulOvf(x,x)`/`SMulOvf(x,x)`) against an independent textbook reference in `BVContext(true)` via exhaustive 4-bit and non-power-of-two 5-bit LRAT soundness proofs (`verify_lrat_proof`), actual `BitBlaster` CNF SAT completeness checks via `CDCLSolver::solve_assuming` (no `try_concrete_search` bypass, preventing over-constrained Tseitin bugs), `eval_concrete` cross-checks, and default `BVContext(false)` constant-folding + symbolic rewrite checks.

### 1.6. Executable Protocol Model Checking & Ecosystem Adoption (`brass`, `bronze`, `bro`)
- **Moving Generational + Incremental GC (`brass/tests/unit/test_gc_protocol_model.cpp`):** Bounded exhaustive BFS model checker over `docs/gc_contract.md` (Eden/Survivor/Old, `tenure_age`, pinning, remembered-set cards, incremental tricolor marking + Dijkstra write barrier, `FullGC` and `FinishMarking`, `YoungGenBumpAlloc` elision epochs, weak slots) with 5 fault injections and concrete replay against live `brass::gc::Heap`.
- **`bronze` & `bro` Certified Solving:** `bronze/src/check/certified_solve_helper.h` (`solveNonzeroCertifiedFirst`) wires `solve_nonzero_certified` across `bronze prove-equiv`, `bro.solve`, `bro.prove`, and `bro/src/bronze_host/host_verify_formal.cpp` (`bro.verify.formal`, exposing `smtCertified`, `certKind`, `proofStepsChecked`). (Note: `bronze check` is a static/determinism checker that does not invoke the SMT solver; `bronze audit` (`package_audit.cpp`), float/MaxSMT extensions (`solve_fn_ext.cpp`), and `bro.ad.verify` (`autodiff_verify.cpp`) still have non-certified `solve_nonzero` paths.)
- **`bro` Vulkan Lifetime Protocol Model Checker (`bro/tests/unit/test_vulkan_protocol_model.h`, `test_state_machines.cpp`):** Bounded state-space models over `VulkanQueue` + `VulkanFrames` dual-queue lifetime (83k+ states, 8 fault injections including liveness) and `VulkanSwapchain` acquire/present/retire/abandon lifecycle (28k+ states, 7 fault injections), plus live headless GPU Vulkan replay.

---

## 2. Current TCB Boundary & Remaining Formalization Seams

### Checked by Minimal Standalone Verifiers Today
- SAT UNSAT search (`CDCLSolver` -> `verify_lrat_proof` / `verify_rup_proof`)
- LRA/LIA UNSAT search (`LraSimplex` -> `verify_lia_proof` / `verify_farkas_certificate`)
- Pure-BV concrete `Sat` witness validation (`BVContext::eval_concrete`)
- VC-bound SHA-256 MIR & end-to-end MIR+SPIR-V GPU safety bundles (`verify_gpu_mir_proof_bundle`, `verify_gpu_mir_spirv_proof_bundle`, zero SAT search)
- Proof-carrying MIR↔MIR translation validation (`verify_mir_equivalence_certified` / `verify_mir_equivalence_certificate`, zero SAT search)
- Exhaustive 4-bit and 5-bit LRAT + BitBlaster CNF completeness conformance across all 39 integer `BVOp`s and the `is_square` squaring circuit (`test_formal_mir_and_bitblast.cpp`)
- Bounded exhaustive protocol models of the `brass` moving generational/incremental GC and `bro` Vulkan queue/frames/swapchain lifetime protocols

### Still Trusted (Future Formalization Seams)
1. **Bit-blasting, Array/UF lowering, and BV-to-LIA extraction (`bv_blast_*.cpp`, `bv_theories.cpp`, `bv_simplex_bv.cpp`)**: Validated via exhaustive small-width LRAT conformance, `BRASS_Z3_ORACLE`, and strict SAT model replay rather than emitting formal proof terms connecting arbitrary-width BV/FP/Array terms to CNF or linear inequalities. In raw no-rewrite mode, `bv_blast_fp.cpp` bit-blasts bit-level/comparison/identity FP ops (`FAbs`, `FNeg`, `FEq`..`FGe`, `FMin`/`FMax`, `FpExt`, and `±0`/`±1`/`*2` identities), while general unfolded FP arithmetic ops conservatively return `Unknown`.
2. **Unbounded Loop k-Induction & Whole-Backend Lowering**: `verify_mir_equivalence_certified` certifies bounded loops (`no_truncation`) and rejects truncated loops conservatively; proof-carrying unbounded loop invariants (`verify_mir_loop_equivalence`), whole-CFG register allocation, stack maps, OSR/deopt state maps, and MSL lowering remain open links.
3. **External Verified Checker Integration & Mechanized Semantics**: `export_dimacs_cnf` + `export_lrat` are ready for external checking (`cake_lpr`, `lrat-check`) where installed; mechanizing `docs/semantics.md` and `docs/gc_contract.md` in Lean 4 / Rocq / TLA+ and modeling remaining `bro` runtime protocols (rollback netcode, permissions, `proveLayout` ↔ `htmlayout`) remain future milestones.
