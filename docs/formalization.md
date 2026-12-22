# Brass Formalization Architecture & Trusted Computing Base (TCB)

This document defines the proof-carrying verification core of `brass` (`include/brass/verify/`, `src/verify/`), its minimal Trusted Computing Base (TCB), the independent proof certificates and protocol models it verifies, and the remaining seams on the roadmap to end-to-end compiler formalization.

---

## 1. Proof-Carrying Verification Core

Every formal verdict across `brass`, `bronze` (`bronze check`, `bronze prove-equiv`, `bro.solve`, `bro.prove`), `brokernel` (GPU memory-safety & barrier-uniformity receipts), and `bro` (`bro.verify.formal`, `bro.ad.verify`) flows through `brass::verify::BVContext` and `brass::verify::CDCLSolver`.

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
  - Live checking of CDCL SAT UNSAT results across the compiler/runtime can be enabled globally via `BRASS_VERIFY_SAT_PROOFS=1` or `brass::verify::set_verify_sat_proofs(true)` (note: fast-path `solve_nonzero` still uses `propagate_conjunct_bounds` and Stage 1 heuristics; use `solve_nonzero_certified` with `require_checked_proof = true` to require a verified certificate on every UNSAT).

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

### 1.4. VC-Bound SHA-256 GPU Proof Bundles & Legacy Receipts
- **Files:** `include/brass/verify/verify_sha256.hpp`, `src/verify/verify_sha256.cpp`, `include/brass/verify/gpu_proof_receipt.hpp`, `src/verify/gpu_proof_receipt.cpp`, `src/verify/gpu_proof_bundle.cpp`.
- **VC-Bound `GpuCertifiedBundle` (`issue_gpu_mir_proof_bundle` / `verify_gpu_mir_proof_bundle`):**
  - Uses zero-dependency FIPS 180-4 SHA-256 (`sha256_spirv_words`, `sha256_gpu_contract`, `sha256_gpu_prover_options`, `sha256_gpu_vc_records`, hashing `SatProof` original/assumption clauses and steps directly without allocations).
  - Extracts every memory-safety (alignment, shared bounds, global bounds, trace completion), division-by-zero (`domain.no_div_zero` / `barrier.no_div_zero`, never silently assuming `domain_assumption`), and two-thread barrier/collective uniformity VC directly from `(mir_fn, contract, opts)` with `env.forbid_solver_rewrites = true`, and discharges each with `solve_nonzero_certified(..., prefer_lrat_only = true)`.
  - `verify_gpu_mir_proof_bundle` performs **zero SAT search**: it checks SHA-256 digests of SPIR-V, contract, prover dispatch options (`grid_size`, `subgroup_size`, `loop_unroll_bound`, etc.), and VC records; re-derives every expected VC and its deterministic bit-blasted DIMACS CNF SHA-256 via `compute_certified_vc_cnf_sha256`; enforces 1:1 VC correspondence (rejecting dummy `x && !x` proofs, replayed bundles from other kernels, and forged `ConstantFalse` claims); rejects non-empty `assumption_clauses`; independently runs `verify_lrat_proof` on every LRAT record; and recomputes the exact expected `GpuProofReceipt` header from the verified VCs.
  - Note: `verify_gpu_mir_proof_bundle` certifies the MIR kernel against `(contract, opts)` and binds `spirv_words` by SHA-256; compose with `verify_mir_spirv_equivalence` for end-to-end MIR↔SPIR-V equivalence, and note that inductive loop obligations (`trace.loop_obligations`) are explicitly rejected until inductive VC extraction is wired.
- **Legacy `GpuProofReceipt` / `GpuProofBundle` (Schema v1 / v2):** Retained for backwards compatibility (`71` / `95` byte binary receipts using non-cryptographic `Hash128`, without VC re-derivation).

### 1.5. Executable Protocol Model Checking: Moving Generational + Incremental GC
- **File:** `tests/unit/test_gc_protocol_model.cpp`.
- Bounded BFS state-space model checker (`kNumObjs = 3`, `kNumRoots = 2`, `kTenureAge = 2`) over the protocol of `docs/gc_contract.md`: Eden/Survivor/Old spaces, `tenure_age` (`heap_collect.cpp:97-98`), conservative pinning, remembered-set cards, incremental tricolor marking + Dijkstra write barrier, both stop-the-world `FullGC` (`evacuate + scan_pinned`) and incremental `FinishMarking` (`mark_young_in_place` per `heap_mark_incremental.cpp:190-220`), `BarrierCertKind::YoungGenBumpAlloc` elision epochs, and weak-slot settlement.
- Exhausts the entire reachable core state space (`res.exhausted == true`), checks 6 state invariants + per-transition liveness/pinning/weak-slot preservation, validates minimal counterexample traces under 5 injected protocol bugs, and replays concrete refinement traces against live `brass::gc::Heap` (`cfg.verify = true`).

---

## 2. Current TCB Boundary & Remaining Formalization Seams

### Checked by Minimal Standalone Verifiers Today
- SAT UNSAT search (`CDCLSolver` -> `verify_lrat_proof` / `verify_rup_proof`)
- LRA/LIA UNSAT search (`LraSimplex` -> `verify_lia_proof` / `verify_farkas_certificate`)
- Pure-BV concrete `Sat` witness validation (`BVContext::eval_concrete`)
- VC-bound MIR GPU safety bundles (`verify_gpu_mir_proof_bundle` with FIPS 180-4 SHA-256 & zero SAT search)
- Executable MIR cross-semantics & rewrite soundness conformance (`test_formal_proof_core.cpp`, `test_formal_vc_and_raw_bv.cpp`)
- Bounded exhaustive protocol model of the moving generational/incremental GC (`test_gc_protocol_model.cpp`)

### Still Trusted (Next Formalization Milestones)
1. **Bit-blasting, Array/UF lowering, and BV-to-LIA extraction (`bv_blast_*.cpp`, `bv_theories.cpp`, `bv_simplex_bv.cpp`)**: Validated via `BRASS_Z3_ORACLE`, strict SAT model replay, and conformance tests rather than emitting proof terms connecting BV/FP/Array terms to CNF or linear inequalities. Note that in raw no-rewrite mode, `bv_blast_fp.cpp` bit-blasts bit-level/comparison/identity FP ops (`FAbs`, `FNeg`, `FEq`..`FGe`, `FMin`/`FMax`, `FpExt`, and `±0`/`±1`/`*2` identities), while general unfolded FP arithmetic ops (`FAdd`, `FSub`, `FMul`, `FDiv`, `FSqrt`, `FFma`, rounding, and int/fp conversions) are unmodeled in the bit-blaster and conservatively return `Unknown`.
2. **Default rewriting `BVContext(false)`**: Still performs construction-time simplifications unless `BVContext(/*raw_no_rewrite=*/true)` is chosen (note: GPU MIR VC extraction currently uses default `BVContext(false)` for tractable VC sizes).
3. **MIR / LIR / GPU Symbolic Executors (`mir_sym_exec.cpp`, `lir_sym_exec_*.cpp`, `gpu_equiv_*.cpp`)**: Translation validation covers MIR↔MIR, block-level x64/ARM64 LIR, and MIR↔PTX/SPIR-V; whole-CFG register allocation, stack maps, OSR/deopt state maps, and MSL lowering remain open links.
4. **External Verified Checker Integration & Mechanized Semantics**: `export_dimacs_cnf` + `export_lrat` are ready for external checking (`cake_lpr`, `lrat-check`) where installed; mechanizing `docs/semantics.md` and `docs/gc_contract.md` in Lean 4 / Rocq / TLA+ and formalizing `bro`'s runtime protocols (Vulkan timeline/defer, rollback netcode, permissions, `proveLayout` ↔ `htmlayout`) remain next milestones.
