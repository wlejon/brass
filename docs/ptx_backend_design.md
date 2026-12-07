# PTX Backend Design

This document is the reference for the PTX backend: the typed PTX IR, the printer and verifier, the instruction selector, the cleanup and scheduling passes, and how they are tested. Writing kernels against the backend -- the intrinsic table, the `KernelBuilder` GPU helpers, the shared memory model, and the eleven fused ML kernels -- is covered in [ptx_kernel_authoring.md](ptx_kernel_authoring.md).

## Pipeline

```
MIR --PtxISel--> ptx::Function --ptx::cleanup + ptx::schedule_and_remat--> PtxVerifier --> PtxPrinter --> text
                 (typed PTX IR)   (copy prop, DCE, branches, remat/sched,   (structural,
                                   renumber)                                 no ptxas)
```

`PtxTarget::emit_function(fn, opts)` (`src/target/ptx_target.cpp`) runs lowering, cleanup, scheduling/rematerialization, verification, and printing; `emit_module` does it per function and concatenates the bodies under one header. `PtxOptions` carries `.target` (`sm_arch`, default `sm_70`), `.version` (7.0), launch bounds directives (`.maxntid`, `.minnctapersm`, `.maxnreg`), and `cleanup` (default true; false prints the raw ISel output). A verifier failure on the lowered IR is a compiler bug and throws with every diagnostic attached; nothing that fails verification is printed.

## ptx IR (`include/brass/target/ptx/ptx_ir.hpp`)

- `ptx::RegClass { Pred, B32, B64, F32, F64 }` with one counter per class per
  function (`Function::new_pred/new_b32/...`). Register counts are known by
  construction; `.reg` declarations are derived from the function, never
  guessed. Numbering starts at 0; there is no reserved register.
- `ptx::Type`: the suffix set (`.pred .b8 .b16 .b32 .b64 .u8 .u16 .u32 .u64
  .s8 .s16 .s32 .s64 .f16 .f32 .f64`). Three functions map MIR `Type` to a
  suffix and nothing else decides suffixes: `type_for` (data suffix:
  u32/u64/f32/f64, used for ld/st/param/cvt), `signed_type_for` (s32/s64 for
  signed arithmetic and comparisons) and `bit_type_for` (b32/b64 for
  mov/selp/bitwise/shifts). `wide_type_for` gives the `mul.wide`/`mad.wide`
  result type. `reg_class_for` maps a suffix to its register class:
  sub-32-bit types and `.f16` live in B32 registers (PTX permits wider
  registers for `ld/st/cvt` of narrow types; `ld.global.u16 %r` and
  `cvt.f32.f16 %f, %r` rely on it).
- `ptx::Opcode` for every mnemonic the backend emits: `ld st mov cvt add sub
  mul mad fma div rem neg abs min max and or xor not shl shr setp selp bra
  ret call shfl bar atom rsqrt sqrt sin cos ex2 lg2 rcp trap exit`.
- Modifiers are typed fields, not strings: rounding (`.rn .rz .rm .rp`),
  `.approx`, `.ftz`, state space (`.global .shared .param .local`), vector
  width (`.v2 .v4`), `.lo/.hi/.wide`, comparison operator, `.sync`, shuffle
  mode, `AtomOp` (printed as `atom.global.add.f32`).
- `ptx::Operand` tagged union: register (class + index), immediate (integer,
  or float with its own width `imm_f32`/`imm_f64`), address (`[reg + disp]`
  with a B32 or B64 base), vector tuple `{r0, r1, r2, r3}`, label, kernel
  param (prints `[name]`, legal only as an `ld.param` source), special
  register (`%tid.x`, `%ctaid.x`, `%ntid.x`, `%nctaid.x`, `%laneid`,
  `%warpid`, `%nwarpid`, `%smid`, `%nsmid`, `%clock`, `%clock64`,
  `%globaltimer`), and `Symbol` (the address-of-shared-array source of
  `mov.u64 %rd, smem_0` and the callee of `call`).
- `ptx::Inst { opcode, type(s), modifiers, guard predicate (optional,
  negatable), dst operands, src operands, MIR origin }`, built with the
  fluent `Inst::make(op, type).dst(..).src(..).guard(..)`.
- `ptx::Block { label, insts }` and `ptx::Function { name, params, shared
  declarations, reg counts, blocks, is_entry }`. Kernel params carry a
  `ptx::Type` and a name; the entry signature is derived from them. A
  `SharedDecl` is `.shared .align 16 .<type> name[count]`.

**Register/type compatibility** is stricter than ptxas except for bit types:
`.f32`/`.f64` operands must be F32/F64 registers and `.u*/.s*` operands must
be B32/B64, but `.b32` accepts B32 *or* F32 and `.b64` accepts B64 *or* F64.
The relaxation is required by `shfl.sync.down.b32` on f32 accumulators and
by `mov.b64` / `mov.b32` bitcasts between `%rd` and `%fd`, `%r` and `%f`.

**Immediate operands.** One table, `allows_immediate(op, src_index)`, is
consulted by `PtxISel::operand_of` when it turns a MIR value into a source
operand and by the verifier for every source of every instruction. It is
deliberately narrower than what ptxas accepts (ptxas takes an immediate in
every source of `setp`, `cvt` and `shfl`; probed on 12.9):

| Opcode | Immediate allowed in source |
| --- | --- |
| `mov`, `neg`, `abs`, `not`, `rsqrt`, `sqrt`, `sin`, `cos`, `ex2`, `lg2`, `rcp` | 0 |
| `add`, `sub`, `mul`, `div`, `rem`, `min`, `max`, `and`, `or`, `xor`, `shl`, `shr` | 0 or 1 |
| `selp` | 0 or 1 (2 is the predicate) |
| `mad`, `fma` | 0, 1 or 2 |
| `setp` | 1 only (a constant on the left keeps its register) |
| `st` | 1 (the stored value; the address is never an immediate) |
| `atom` | 1 and 2 (value, cas compare value) |
| `shfl` | 1, 2, 3 (delta/lane, clamp, member mask; the value never) |
| `bar` | 0, 1 |
| `call` | 1.. (arguments; 0 is the callee) |
| `ld`, `cvt`, `bra`, `ret`, `trap`, `exit` | none |

Width rule (`imm_fits`): a 64-bit slot takes any `int64_t`; a 32-bit slot
takes `-2^31 .. 2^32-1` (either reading), 16/8-bit slots likewise; `.pred`
takes none, so `mov` of a constant into a Pred is not representable.
Consequences: shift counts are `.u32` immediates when the MIR constant fits,
whatever the width of the shifted value; `mul.wide`/`mad.wide` immediates
must fit the *narrow* type (`ptx_mul_wide_u32(x, 144)` prints `mul.wide.u32
%rd, %r, 144`); `selp` folds both values; `st` and the shared/narrow store
rules fold the stored value. Integer immediates print in decimal
(`4294967295` for a full lane mask); float immediates print as `0f%08X` /
`0d%016X` and the verifier checks their width against the instruction type.

## PtxPrinter (`ptx_printer.hpp`)

A single dumb walk that makes no decisions beyond formatting: the header
(`.version`, `.target`, `.address_size 64`), the entry signature, `.reg`
declarations from the counts, `.shared` declarations, then blocks in order
(`print_body` prints only the function, for tests and diagnostics).

## PtxVerifier (`ptx_verifier.hpp`)

Runs on any platform without ptxas and returns a list of diagnostics, each
carrying the function, block label, instruction index and printed
instruction text (`format_diagnostics`). It checks:

- register index < declared count for its class,
- operand register class matches the instruction type (the compatibility
  rule above); an address base is B32 or B64 (`.shared` accepts both),
- guard is a Pred register; `setp` destination is Pred; `selp` condition is
  Pred,
- vector operand arity matches `.vN`,
- shift amounts are B32 (or a `.u32` immediate),
- an immediate appears only where `allows_immediate` permits and fits its
  slot (`imm_fits`); float immediates match the instruction width,
- the modifier requirements ptxas has for PTX 7.x: integer `mul`/`mad` need
  `.lo/.hi/.wide`, `fma` needs a rounding mode, float `div` needs `.approx`
  or a rounding mode, `shfl`/`bar` need `.sync`, `rsqrt/sin/cos/ex2/lg2`
  need `.approx`, int<->float `cvt` needs a rounding mode, `and/or/xor/shl`
  need bit types,
- `ret` inside `.entry` has no operand; every `bra` target label exists;
  `ld.param` sources name a declared param.

It does not require a block to end in a terminator: falling through to the
next block, or off the end of an `.entry`, is valid PTX (probed with ptxas)
and the cleanup passes produce it.

## PtxISel (`ptx_isel.hpp`)

Lowers one MIR `Function` to a `ptx::Function`. File layout (mirrors
`x64_isel_*.cpp`):

| File | Concern |
| --- | --- |
| `include/brass/target/ptx/ptx_isel.hpp` | `class PtxISel { ptx::Function lower(const Function&); }`, the intrinsic-table query API (`is_intrinsic`, `intrinsic_names`), private state |
| `src/target/ptx/ptx_isel.cpp` | driver, use analysis, register assignment, `ld.param` prologue, opcode dispatch, value/register helpers (`reg_of`, `operand_of`, `special_register`, `materialize_pred`, `shift_amount`, `emit`) |
| `src/target/ptx/ptx_isel_alu.cpp` | constants, arithmetic, bitwise, shifts, comparisons, `select`, conversions |
| `src/target/ptx/ptx_isel_mem.cpp` | `load/store`, `vload/vstore` (v4/v2 tuples, two tuples for 256-bit types), `load_indexed/store_indexed` |
| `src/target/ptx/ptx_isel_control.cpp` | `br/br_if/ret/unreachable`, edge copies, the parallel-copy resolver |
| `src/target/ptx/ptx_isel_vec.cpp` | vector MIR ops -> per-lane scalar PTX |
| `src/target/ptx/ptx_isel_intrinsics.hpp` | private: `struct PtxISel::Intrinsics` (all rule declarations) |
| `src/target/ptx/ptx_isel_intrinsics.cpp` | the name -> rule table; special registers, math, conversions, plain `call` |
| `src/target/ptx/ptx_isel_intrinsics_warp.cpp` | `bar.sync`, `shfl`, `atom`, `mul.wide/hi`, `mad.lo` |
| `src/target/ptx/ptx_isel_intrinsics_mem.cpp` | shared memory, narrow loads/stores, operand helpers (`const_int`, `address_operand`, `indexed_operand`, `lane_operand`) |
| `src/target/ptx/ptx_isel_coopmat.cpp` | cooperative matrix intrinsics (`ptx_coop_*` / `gpu_coop_*`) |
| `src/target/ptx/ptx_isel_mma.cpp` | warp-level `mma.sync` / `ldmatrix` tensor-core intrinsics |
| `src/target/ptx/ptx_schedule.cpp` | register-pressure scheduling and rematerialization (`ptx::schedule_and_remat`) |

Rules:

- **Type suffixes** come from the `type_for`/`signed_type_for`/`bit_type_for`
  tables. Unsigned MIR ops (`udiv`, `urem`, `ult`, `lshr`, ...) emit unsigned
  PTX types; `shl` uses `.b32/.b64`, `lshr` `.u32/.u64`, `ashr` `.s32/.s64`.
- **Register mapping lives in one place.** `allocate_registers` assigns every
  MIR value (entry params, block params, instruction results) a register run
  up front, in block order: one register for scalars, a contiguous run of
  `vector_lanes()` registers of the element class for vector types (f32x4 ->
  4 x `%f`, f64x2 -> 2 x `%fd`, i32x4 -> 4 x `%r`, i64x2 -> 2 x `%rd`, and the
  8/4-lane 256-bit types likewise). Comparison results get a Pred register in
  addition to their B32 result. Temporaries (narrowed shift counts, indexed
  addresses, materialized predicates, intrinsic scratch, parallel-copy
  scratch) are allocated lazily during lowering and number after the value
  registers.
- **Constants** are emitted as `mov.b32/b64/f32/f64 %r, c` (`lower_const`),
  and `operand_of` prints the constant as an immediate wherever
  `allows_immediate` permits. ISel does not know whether every use folded,
  so the `mov` stays; cleanup's DCE removes it when nothing reads the
  register.
- **Special registers.** `special_register(s)` returns one register per
  invariant special register per function; the `mov.u32 %r, %tid.x` is
  appended to the `$L_params` prologue on first use. Invariant means
  `is_invariant(s)`: `%tid.*`, `%ntid.*`, `%ctaid.*`, `%nctaid.*`, `%laneid`,
  `%nwarpid`, `%nsmid`. `%warpid` and `%smid` are not (the PTX ISA allows
  them to change when a warp is rescheduled), nor are `%clock`, `%clock64`
  and `%globaltimer`; those are read at every use, in place, and DCE keeps
  such a `mov` even when its result is unused. `global_tid_x` composes the
  cached `%ctaid.x`/`%ntid.x`/`%tid.x` with one `mad.lo.s32`.
- **Comparisons** emit `setp.<cmp>.<type>` into the Pred and only emit the
  `selp.u32 r, 1, 0, p` integer materialization when the result has a use
  other than the condition of `br_if`/`select` (`analyze_uses`). Float `ne`
  is `setp.neu` (unordered), matching the x64 lowering; other float
  comparisons are ordered. Unsigned MIR comparisons use `.u32/.u64`, signed
  ones and `eq/ne` use `.s32/.s64`.
- **Predicate materialization** for a non-comparison `br_if`/`select`
  condition is `setp.ne.u32/u64 p, r, 0` or `setp.neu.f32/f64 p, r, 0f0`,
  emitted at the use (never cached across blocks).
- **Kernel parameters** are declared from `Function::param_types()` as
  `param_<i>` and loaded in a `$L_params` fall-through block placed before
  the MIR entry block (created on demand by `prologue_block()`, so it also
  exists for a kernel without parameters that reads `%tid.x`); an entry
  block with incoming edges is therefore not re-entered through the loads.
  Load types come from the entry block parameter types. Non-void kernels
  are rejected (`.entry` cannot return values).
- **Block arguments** become `Copy{dst, src, bit_type}` lists per edge (one
  per lane for vector values; identity copies dropped).
  `emit_parallel_copies` emits any copy whose destination no other pending
  copy still reads; when only cycles remain it moves one source into a
  scratch register of the same class and redirects its readers, which
  unblocks the cycle. For `br_if` the taken edge's copies are guarded on the
  predicate and precede the guarded `bra`; the fall-through edge's copies
  are unguarded and follow it.
- **Shift counts** that are 64-bit and not foldable are narrowed with
  `cvt.u32.u64` into a fresh B32 (`shift_amount`).
- **Indexed addressing** sign-extends a 32-bit index (`cvt.s64.s32`), scales
  by `shl.b64` for 2/4/8 (or `mul.lo.s64` by an immediate otherwise), adds to
  the base and addresses `[addr + offset]`.
- **Loads and stores** are always `.global`; shared memory is reached only
  through the `ptx_shared_*` intrinsics (see the authoring guide).
- **Errors:** unsupported MIR opcodes throw `runtime_error("PtxISel:
  unsupported opcode in PTX lowering: <name>")`; malformed instructions
  throw naming the opcode and the missing piece.
- Every emitted `Inst` carries `.origin(&mir_inst)` (set by `PtxISel::emit`).

**Vector lowering (`ptx_isel_vec.cpp`).** Vector ops emit one scalar
instruction per lane with the suffix the scalar op would use:

| MIR | per lane (float / integer element) |
| --- | --- |
| `vadd vsub vmin vmax` | `add/sub/min/max.f32|f64` / `.s32|s64` |
| `vmul` | `mul.f32|f64` / `mul.lo.s32|s64` |
| `vdiv` | `div.rn.f32|f64` / `div.s32|s64` |
| `vfma` | `fma.rn.f32|f64` / `mad.lo.s32|s64` |
| `vneg` | `neg.f32|f64` / `neg.s32|s64` |
| `vsqrt` | `sqrt.rn.f32|f64` (float only) |
| `vand vor vxor vnot` | `and/or/xor/not.b32|b64` |
| `vbroadcast` | `mov.b32|b64` of the scalar into each lane |
| `vextract_lane` | `mov` from lane `inst.lane()` |
| `vinsert_lane` | `mov` of every lane, the chosen one from the scalar |
| `vshuffle` | `mov`s using the x64 `shufps`/`shufpd` mask encoding (per 128-bit half: 4-lane result takes lanes 0..1 from `a`, 2..3 from `b`, 2-bit selectors; 2-lane result takes lane 0 from `a`, lane 1 from `b`, 1-bit selectors) |
| `vzero` | `mov.f32 %f, 0f00000000` / `mov.b32 %r, 0` per lane |
| `vload/vstore` | `ld/st.global.v4.<f32|u32>` or `.v2.<f64|u64>`; 256-bit types are two tuples at `+0` and `+16` |

All eight vector types (`f32x4 f64x2 i32x4 i64x2 f32x8 f64x4 i32x8 i64x4`)
are accepted everywhere (arithmetic, loads/stores, block arguments). A
`vload(i32x4)` is the `ld.global.v4.u32 {..}` header load of the Q4_K
kernel; lanes come out with `vextract_lane`. The extract/insert `mov`s are
removed by copy propagation, so they cost nothing in the printed PTX.

**Intrinsic table.** `PtxISel::Intrinsics::table()` maps a callee name to an
`IntrinsicLowering` (`void(*)(PtxISel&, const Instruction&)`); a MIR
`build_call(name, ...)` whose name is in the table is lowered inline, any
other `call` prints as a PTX `call` to an undeclared symbol. To add one:
write a static rule in `PtxISel::Intrinsics` (or instantiate the
`special<SpecialReg>` / `approx_f32<Opcode>` templates) that reads its
arguments with `isel.reg_of(inst.operand(i), "...")` or `isel.const_int`,
allocates scratch with `isel.fn_->new_*()`, writes `isel.result_reg(inst)`
when the call has a result, and calls `isel.emit(...)`; then add one row per
name/alias, a signature row in `tests/unit/test_ptx_intrinsics.cpp` (its
coverage test fails for a table entry without a row) and a line in the
authoring guide's table. `intrinsic_names()` lets tests iterate the table.
Shared arrays are per-kernel `SharedDecl`s appended by the
`ptx_shared_alloc_*` rules (`.align 16`, `smem_<index>`, unique within the
function; the same names in different `.entry` bodies are fine because PTX
scopes them per function -- verified on a two-kernel module).

## Cleanup passes (`ptx_cleanup.hpp`, `src/target/ptx/ptx_cleanup.cpp`)

`ptx::cleanup` runs `simplify_branches`, then `propagate_copies` +
`eliminate_dead_instructions` to a fixed point, then `renumber_registers`.
Each is a public function, is a no-op on clean input (the tests run the
pipeline twice and compare the printed body) and only removes or renames;
none reorders or introduces an instruction. The IR is "SSA-ish": most
registers have exactly one def, block parameters and parallel-copy scratch
registers have several; every pass computes def/use counts first and only
rewrites registers whose def count it can reason about.

1. *Copy propagation* looks at plain copies: an unguarded `mov` with one
   register destination and one register source of the same class and no
   modifier (`mov.b32 %f0, %r3` across register files is not a copy).
   - Identity copies are deleted.
   - Case A, both registers single-def: every read of the destination
     becomes a read of the source and the `mov` is deleted. Block
     parameters (multi-def) and the parallel-copy scratch are never
     rewritten this way.
   - Case B, the source is single-def and this `mov` is its only read: the
     defining instruction earlier in the same block writes the destination
     directly (`add.s32 %r11, %r8, %r5; mov.b32 %r8, %r11` becomes
     `add.s32 %r8, %r8, %r5`). Refused when the def is guarded or has
     several destinations, when anything between the def and the `mov`
     reads or writes the destination (the swap pattern), or when a `bra`,
     `ret`, `exit` or `trap` sits between them -- a guarded `bra` there
     would make the early write visible on the taken path where the `mov`
     never ran. This removes loop back-edge and entry copies.
   - Guarded copies (the `br_if` taken-edge argument copies) are left alone.
2. *Dead instruction elimination* deletes any instruction with a
   destination none of whose registers is read anywhere, to a fixed point
   (so a constant chain disappears in one call). Side effects that keep an
   instruction: `st`, `atom`, `bar`, `call`, `ret`, `bra`, `trap`, `exit`,
   `shfl` (warp-collective; kept even when its result is unused, which is
   conservative) and a `mov` from a non-invariant special register. Loads
   are deletable.
3. *Branch simplification*: unreachable blocks (worklist from the first
   block over `bra` targets and fall-through edges; the first block is
   never removed) are dropped; a trailing `bra next` or `@p bra next` is
   dropped; `@p bra next; bra B` becomes `@!p bra B`; repeated until the
   block's tail is stable.
4. *Register renumbering* compacts each class's indices in order of the
   surviving indices and sets `reg_counts` to the number in use, so the
   printed `.reg` counts shrink with the code.

Deliberately not done (ptxas handles all of it): loop-invariant code motion
(a `vbroadcast` of a loop-invariant scalar inside a loop body is still 4
`mov.f32` per iteration), algebraic identities (`add x, 0` from a folded
zero byte offset survives), swapping `setp` operands so a constant left
operand can fold, `mad.wide` addressing for indexed shared accesses
(`cvt.s64.s32; shl.b64; add.s64` per access), and dropping an unused `shfl`.

## Testing

Every test that needs a GPU or ptxas prints a visible `[SKIP]` line and
passes when they are absent; the library has no link-time CUDA dependency
(`src/gpu/cuda_driver.cpp` loads the driver at runtime on Windows and
Linux). `tests/unit/ptx_test_support.hpp` has the shared helpers (ptxas /
device availability, `lower_ok`, `emit_checked`, `upload`/`launch`/
`download`, the `run_map` one-element-per-thread harness, host f16
conversion).

| File | Covers |
| --- | --- |
| `test_ptx_ir.cpp` | IR construction, printer formatting (exact hex floats, modifiers), every verifier rule with a hand-built failing instruction |
| `test_ptx_isel.cpp` | suffix selection, comparisons and predicate materialization, the parallel-copy resolver (swaps, cycles), indexed addressing, the original intrinsic aliases, error paths |
| `test_ptx_intrinsics.cpp` | a signature row per table entry (coverage-checked against `intrinsic_names()`), ptxas on each, on-device runs per family |
| `test_ptx_vector.cpp` | every vector opcode on device vs a host reference, warp/block reductions, shared memory round trips, `if_then`/`for_range` and the unrolled loop forms |
| `test_ptx_cleanup.cpp` | each pass on hand-built IR, immediate folding and the special-register cache, the pipeline over every intrinsic and all eleven kernels (verify + ptxas, idempotence) |
| `test_ptx_target.cpp` | the facade: header, params, `ret`, options |
| `test_gpu_execution.cpp` | the CPU-style MIR kernels and every emitted fused kernel on device against host references |
| `test_gpu_kernels.cpp`, `test_gpu_kernels_quant.cpp` | the eleven `build_ptx_*` kernels: verify, ptxas, recipe checks on the PTX text, on-device runs against double-precision host references over shape/block-size grids (see the authoring guide for the tolerances) |
| `test_ml_fusion.cpp` | the CPU JIT side of the fused kernels |

## File size rule

Files stay under 1,000 lines. A file that grows past that is decomposed by
concern (as `x64_isel_*.cpp` and `ptx_isel_*.cpp` are). Files over 2,000
lines are never acceptable.
