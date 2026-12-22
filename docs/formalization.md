# Brass Formalization Architecture & Trusted Computing Base (TCB)

This document defines the proof-carrying verification core of `brass` (`include/brass/verify/`, `src/verify/`), its minimal Trusted Computing Base (TCB), the independent proof certificates it produces and verifies, and the remaining seams on the roadmap to end-to-end compiler formalization.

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
  - `canonicalize_sat_proof` renumbers `original_clauses` (`1..O`), `assumption_clauses` (`O+1..O+A`), and `Add` steps (`O+A+1..`) sequentially so `export_dimacs_cnf` + `export_lrat` match standard external LRAT checkers (`lrat-check`, `cake_lpr`), alongside `export_drat` (`drat-trim`).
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

### 1.3. Proof-Carrying BV Solver (`solve_nonzero_certified`)
- **Files:** `include/brass/verify/bv_solver.hpp`, `src/verify/bv_certified.cpp`.
- When `CertifiedSolveOptions::require_checked_proof = true`:
  - Pure-BV `Sat` verdicts are verified by concrete replay (`ctx.eval_concrete(bad_cond, model) != 0`).
  - `Unsat` verdicts require an accepted certificate:
    - `ProofCertificateKind::ConstantFalse` (the root node passed to the solver is already `BVOp::Const(0)` — note `BVContext` construction-time folding is still trusted; see Section 2),
    - `ProofCertificateKind::SimplexFarkasProof` (verified by `verify_lia_proof` with deterministic `hash_lia_proof`), or
    - `ProofCertificateKind::LratSatProof` (full exact bit-blasted CDCL without interval-narrowing shortcuts or heuristic UNSAT tiers, verified by `verify_lrat_proof`).
  - Queries containing Arrays or Uninterpreted Functions set `used_theory_lowering = true` (indicating `eliminate_arrays_and_uf` lowered the query before proof checking, and `Sat` models are not marked `independently_verified`).

### 1.4. Proof-Carrying GPU Receipt Bundles (Schema v2)
- **Files:** `include/brass/verify/gpu_proof_receipt.hpp`, `src/verify/gpu_proof_receipt.cpp`.
- Schema v1 receipts (71 bytes) attest SPIR-V hash, `GpuKernelContract` hash, and codegen fingerprint.
- Schema v2 `GpuProofBundle` receipts (95 bytes serialized) additionally store a 128-bit non-cryptographic `Hash128` digest over attached LRAT `SatProof`s (`proof_bundle_hash_lo/hi`, `proof_count`, `checked_proof_steps`). `verify_gpu_proof_bundle` verifies receipt header bindings, digest integrity, and runs `verify_lrat_proof` on every attached proof.
- **Current boundary:** Schema v2 verifies proof-bundle integrity and independent LRAT validity of producer-attached proofs. It does **not** yet re-derive verification conditions from `(spirv_words, contract)` to prove semantic correspondence between the SPIR-V binary and the attached CNF clauses, uses non-cryptographic hashing (not a cryptographic signature/MAC), and GPU provers (`gpu_kernel_prover.cpp` / `gpu_mem_safety.cpp`) do not yet auto-populate `GpuProofBundle`s.

---

## 2. Current TCB Boundary & Remaining Formalization Seams

### Checked by Minimal Standalone Verifiers Today
- SAT UNSAT search (`CDCLSolver` -> `verify_lrat_proof` / `verify_rup_proof`)
- LRA/LIA UNSAT search (`LraSimplex` -> `verify_lia_proof` / `verify_farkas_certificate`)
- Pure-BV concrete `Sat` witness validation (`BVContext::eval_concrete`)
- GPU receipt bundle integrity + attached LRAT validity (`verify_gpu_proof_bundle`)
- Executable cross-semantics conformance (`test_formal_proof_core.cpp`: Reference MIR Interpreter vs. `BVContext::eval_concrete` vs. LRAT-checked MIR equivalence)

### Still Trusted (Next Formalization Milestones)
1. **`BVContext` construction-time rewriting (`bv_solver.cpp`)**: Algebraic, interval, FP (`simplify_fp_*`), and array read-over-write simplifications execute during DAG construction and can fold a formula to `Const(0)` (`ConstantFalse`) before solving.
2. **Bit-blasting, Array/UF lowering, and BV-to-LIA extraction (`bv_blast_*.cpp`, `bv_theories.cpp`, `bv_simplex_bv.cpp`)**: Currently validated via differential testing (`BRASS_Z3_ORACLE`), strict SAT model replay, and conformance tests rather than emitting proof terms connecting BV/FP/Array terms to CNF or linear inequalities.
3. **GPU VC-to-Proof semantic binding & cryptographic receipts**: Re-deriving or digest-binding SPIR-V verification conditions inside `verify_gpu_proof_bundle` and replacing `Hash128` with a cryptographic hash/signature where receipts cross trust boundaries.
4. **MIR / LIR / GPU Symbolic Executors (`mir_sym_exec.cpp`, `lir_sym_exec_*.cpp`, `gpu_equiv_*.cpp`)**: Translation validation covers MIR↔MIR, block-level x64/ARM64 LIR, and MIR↔PTX/SPIR-V; whole-CFG register allocation, stack maps, OSR/deopt state maps, and MSL lowering remain open links.
5. **Mechanized Reference Semantics & Unbounded Loops**: `docs/semantics.md` and `docs/gc_contract.md` remain prose specifications, and loop proofs rely on bounded unrolling or affine/k-induction patterns (`mir_loop_equiv*.cpp`).
