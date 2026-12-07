# Brass MIR Reference Specification

Brass Machine Intermediate Representation (MIR) is a typed SSA intermediate representation designed specifically for machine-level code generation with first-class support for precise moving garbage collection, speculation, inline caching, vectorization, coroutines, and zero-cost exception handling.

---

## 1. Type System

Brass MIR provides scalar, pointer, reference, and fixed-width SIMD vector types:

### Scalar and Pointer Types

| Type | Size (Bytes) | Register Class | Description |
| :--- | :--- | :--- | :--- |
| `i8` | 1 | GPR | 8-bit integer |
| `i16` | 2 | GPR | 16-bit integer |
| `i32` | 4 | GPR | 32-bit two's-complement integer |
| `i64` | 8 | GPR | 64-bit two's-complement integer |
| `f16` | 2 | GPR / XMM | 16-bit IEEE-754 half-precision floating point |
| `bf16` | 2 | GPR / XMM | 16-bit bfloat16 floating point |
| `f32` | 4 | XMM / FPR | 32-bit IEEE-754 single-precision floating point |
| `f64` | 8 | XMM / FPR | 64-bit IEEE-754 double-precision floating point |
| `ptr` | 8 | GPR | Raw unmanaged machine pointer (not traced by GC) |
| `gcref` | 8 | GPR | Managed object reference (participates in regalloc, recorded in stack maps) |
| `tagged` | 8 | GPR | A word that is a managed reference only when its high 16 bits are one of the heap's reference tags (a NaN-boxed value). It is recorded in stack maps as a tagged root, and the collector keeps the tag when it moves the object. Its only uses are the two tagged bitcasts, a store's value, a call argument, a return, a block argument or deopt state; arithmetic goes through `bitcast.i64.tagged` |
| `void` | 0 | None | Void return type for functions |

### 128-Bit SIMD Vector Types (`v128`)

| Type | Size (Bytes) | Register Class | Description |
| :--- | :--- | :--- | :--- |
| `f32x4` | 16 | XMM | Vector of 4 single-precision floats |
| `f64x2` | 16 | XMM | Vector of 2 double-precision floats |
| `i32x4` | 16 | XMM | Vector of 4 32-bit integers |
| `i64x2` | 16 | XMM | Vector of 2 64-bit integers |
| `i8x16` | 16 | XMM | Vector of 16 8-bit integers |
| `i16x8` | 16 | XMM | Vector of 8 16-bit integers |

### 256-Bit SIMD Vector Types (`v256`, AVX2)

| Type | Size (Bytes) | Register Class | Description |
| :--- | :--- | :--- | :--- |
| `f32x8` | 32 | YMM | Vector of 8 single-precision floats |
| `f64x4` | 32 | YMM | Vector of 4 double-precision floats |
| `i32x8` | 32 | YMM | Vector of 8 32-bit integers |
| `i64x4` | 32 | YMM | Vector of 4 64-bit integers |

---

## 2. SSA & Control Flow

- **Block Structured CFG**: A function body consists of one or more basic blocks (`bb0`, `bb1`, etc.).
- **Block Parameters**: Block arguments replace Phi nodes. Every branch to a target block passes values matching that block's parameter types.
- **Strict Dominance**: Values are defined once and must dominate all uses. In the text, a use may appear before its definition when the defining block comes later in the file (the parser resolves such forward references after reading the whole function); a use before its definition within one block, or a name no block defines, is a parse error. Dominance itself is checked by the verifier.
- **Explicit Terminators**: Every basic block must end in a single terminator instruction (`br`, `br_if`, `switch`, `ret`, `unreachable`, `throw`, `invoke`, `resume`).
- **Exception Unwinding**: Call sites that may throw use `invoke`, specifying both a normal successor block and an unwind landing pad block.

---

## 3. Instruction Set Summary

### Constants & Conversions

Integer literals must fit the field they fill, or the parser reports "out of range": `iconst.i32` and 32-bit offsets take [-2^31, 2^31-1], `iconst.i64` takes [-2^63, 2^63-1], and a `switch` case value must fit the condition's type (the verifier checks the same, and rejects duplicate case values). Decimal literals are written signed, as the printer writes them (`iconst.i32 4294967295` is an error; write `-1`); for `iconst`, `patchable_const` and `switch` cases a hex literal may spell the value's bit pattern (`iconst.i32 0xFFFFFFFF` is -1).
- `iconst.i32 <imm32>` -> `i32`
- `iconst.i64 <imm64>` -> `i64`
- `fconst.f64 <imm64>` -> `f64`
- `patchable_const.i32 @sym, <imm32>` -> `i32`
- `patchable_const.i64 @sym, <imm64>` -> `i64`
- `sext.i64 <val:i32>` -> `i64`
- `zext.i64 <val:i32>` -> `i64`
- `trunc.i32 <val:i64>` -> `i32`
- `fptosi.i32 <val:f64>` -> `i32`
- `fptosi.i64 <val:f64>` -> `i64` (truncates toward zero; NaN and a value outside [-2^63, 2^63) give INT64_MIN on every target and in the interpreters)
- `sitofp.f64 <val:i32|i64>` -> `f64` (the bare form takes its source width from the operand; `sitofp.f64.i32` / `sitofp.f64.i64` name it explicitly; `sitofp.f32` likewise)
- `bitcast.i64 <val:f64>` -> `i64` (also spelled `bitcast.i64.f64`, as the printer writes it)
- `bitcast.f64 <val:i64>` -> `f64` (also spelled `bitcast.f64.i64`, as the printer writes it)
- `bitcast.i32 <val:f32>` -> `i32` (also spelled `bitcast.i32.f32`, as the printer writes it)
- `bitcast.f32 <val:i32>` -> `f32` (also spelled `bitcast.f32.i32`, as the printer writes it). Both bitcast pairs move the bits unchanged on every backend, NaN payloads and denormals included: `movq`/`movd` between a GPR and an XMM register on x64, `fmov x<->d` / `fmov w<->s` on AArch64, `mov.b64` / `mov.b32` across register classes in PTX, `OpBitcast` in SPIR-V. SCCP folds both, except a `bitcast.f32` whose constant result is a NaN: an `f32` constant materialises through an `f64` immediate, which would quiet a signalling payload
- `bitcast.tagged.i64 <val:i64>` -> `tagged` (box: the bits become a value the collector tracks; pure)
- `bitcast.i64.tagged <val:tagged>` -> `i64` (unbox: the bits as they are now. It is not pure, because a GC point between two unboxes can move the object, so it is never merged or hoisted across one)

### Arithmetic, Logic & Bitwise
- `add.<type> <lhs>, <rhs>`, `sub.<type> <lhs>, <rhs>`, `mul.<type> <lhs>, <rhs>` (`i32`, `i64`, `f32`, `f64`)
- `fma.f32 <a:f32>, <b:f32>, <c:f32>` -> `f32` ($a \times b + c$)
- `fma.f64 <a:f64>, <b:f64>, <c:f64>` -> `f64` ($a \times b + c$)
- `sdiv.<type> <lhs>, <rhs>`, `udiv.<type> <lhs>, <rhs>`, `smod.<type> <lhs>, <rhs>`, `umod.<type> <lhs>, <rhs>` (`i32`, `i64`)
- `sdiv.f64 <lhs>, <rhs>`, `sdiv.f32 <lhs>, <rhs>`: floating-point division (there is no separate `fdiv`)
- `neg.<type> <val>` (`i32`, `i64`, `f32`, `f64`)
- `and.<type> <lhs>, <rhs>`, `or.<type> <lhs>, <rhs>`, `xor.<type> <lhs>, <rhs>` (`i32`, `i64`)
- `shl.<type> <lhs>, <rhs>`, `lshr.<type> <lhs>, <rhs>`, `ashr.<type> <lhs>, <rhs>`, `not.<type> <val>` (`i32`, `i64`)
- `clz.<type> <val>`, `ctz.<type> <val>`, `popcnt.<type> <val>` (`i32`, `i64`)
- `select.<type> <cond:i32>, <true_val>, <false_val>` (`i32`, `i64`, `f32`, `f64`, `ptr`, `gcref`)
- `sadd_overflow.<type> <lhs>, <rhs>`, `ssub_overflow.<type>`, `smul_overflow.<type>` (`i32`, `i64` -> `i32` overflow flag)
- `uadd_overflow.<type> <lhs>, <rhs>`, `usub_overflow.<type>`, `umul_overflow.<type>` (`i32`, `i64` -> `i32` overflow flag)

### Comparisons
- `eq.<type>`, `ne.<type>`, `slt.<type>`, `ult.<type>`, `sle.<type>`, `ule.<type>`, `sgt.<type>`, `ugt.<type>`, `sge.<type>`, `uge.<type>` (`i32`, `i64`, `f32`, `f64` -> `i32` condition)

### Memory Operations & GC Barriers
- `load.<type> <base:ptr|gcref> [, <offset:i32>]` -> `<type>`
- `store.<type> <base:ptr|gcref> [, <offset:i32>], <val>`
- `load_indexed.<type> <base>, <index:i64>, <scale:1|2|4|8> [, <offset:i32>]` -> `<type>`
- `store_indexed.<type> <base>, <index:i64>, <scale:1|2|4|8> [, <offset:i32>], <val>`
- `write_barrier <obj>, <val>` (after a store of `val` into the object `obj` names: a `gcref`, a pointer, or an i64 holding a raw or tagged address anywhere inside it. Calls `brass_gc_write_barrier`, which dirties the card of an old object given a young reference and shades an old one while a marking cycle is open, gc_contract.md 2.4. It is no memory access to the optimizer and no GC point; `write_barrier_elim` drops one it proves does nothing. With the module attribute `young_range <base> <span>` (`Module::set_young_range`) and a pinned TLS register, compiled code tests an i64 target against the thread's young range read at those TLS offsets and calls only for a target outside it)
- `alloca.tagged <size>, <align>` -> `ptr` (a frame block of `size / 8` words, zeroed on entry. Every word is a tagged root at each GC point in the function, so values stored into it stay current across collections)

### Function Calls, Addresses & Safepoints
- `call.<type> @fn_symbol(<args...>)` -> `<type>` (every call has a fixed signature: a variadic C function is not called through one, and the x64 SysV lowering sets no `%al` vector count)
- `call.<type> @fn_symbol via @cell(<args...>)` -> `<type>` (and `invoke ... via @cell`: the call goes through the word `@cell` of the image, `call [rip + cell]` on x64, which holds `@fn_symbol`'s address or that of another entry computing the same thing. Passes read the callee; AArch64 and the interpreters call it directly)
- `call_indirect.<type> <callee_ptr:ptr>(<args...>)` -> `<type>`
- `patchable_call.<type> @patch_sym, @default_target(<args...>)` -> `<type>`
- `func_addr @fn_symbol` -> `ptr`
- `safepoint`
- `keep_alive <val>` (emits no code. It is a use of `val`, so `val` stays live up to this point, and a `gcref` or `tagged` value stays a root at every GC point before it. A frontend places one after the last point at which something derived from the object, such as a raw pointer into memory it owns, is still in use)

### Speculation & Deoptimization
- `guard <cond:i32>, @exit_stub [, [<val1>, <val2>, ...]]`
- `resume_point <resume_id:i32>`

#### Guard exits

When a guard's condition is 0, the guard exits with its state values `[v0, ..., vN-1]`. A guard can exit in three ways:

- **Exit stub.** The guard's `@label` names a function of the same module. That function is called as `stub(v0, ..., vN-1)`, and its result becomes the guarded function's result. The verifier requires the stub to have exactly N parameters, where parameter i has the type of vi, and to return the guarded function's return type. A label that names no function (for example `@exit_stub`) is only a label, and the guard then has no exit stub.
- **Resume twin.** The guard's `@label` names a function of the same module with the attribute `resume_twin` (written after the return type: `func @t(%0: i32, %1: ptr) -> i64 resume_twin {`). It is called as `twin(resume id, state)`, where `state` points at the state values, value i in the 8 bytes at `8 * i` (a narrower value in the low bytes), and its result becomes the guarded function's result. The verifier requires the twin to be `(i32, ptr)` and to return the guarded function's return type, rejects a vector state value, and, for a twin built by `build_resume_twin`, requires the state to have the types the twin reads at that resume id. See "Guards in AOT images" in `speculation_and_deopt.md`.
- **Resume target.** The function's `resume_table` maps the guard's resume id to a block. Execution continues in that block, in the same function, and block parameter i takes vi. The verifier requires the block to have at most N parameters, with matching types, and every value live into the block (read from it onward without being defined first) to be one of the guard's state values: a lower tier resuming there after a tier-2 deopt gets the state values and nothing else, and restores each under its own name.

A guard with an exit stub or a resume twin always takes it, even when it also has a resume target. A twin exit is the same in every tier that has it: the interpreters and tier 2 (x64 and AArch64) call the twin directly, with no deopt handler, resumer or runtime call first; the baseline JITs reject the guard. A guard with neither can only exit through a deopt handler. The tiers behave as follows:

| Tier | Exit stub | Resume target only | Neither |
|---|---|---|---|
| Interpreter | calls `stub(v...)` | branches to the block | the installed deopt handler handles it; with no handler, `DeoptException` |
| Baseline JIT (x64, AArch64) | calls `stub(v...)` | branches to the block | compile error |
| Tier 2, with a pipeline resumer or deopt handler (tier-up and OSR code) | the lower tier finishes the call and takes the same exits as the interpreter, in the same order | the same | the resumer or handler handles it; with neither, a fatal error |
| Tier 2, standalone (no resumer and no handler) | native call `stub(v...)`; the stub's return registers are the function's | fatal error: nothing can resume the frame | fatal error |

Tier 2 rejects a guard in a function that returns a vector, because a lower tier returns its result as one 64-bit word; a guard that names a resume twin is exempt, since the twin returns in the function's own register. Arguments past the registers go on the stack as for any call, on AArch64 as on x64.

### Terminators
- `br <target_block>(<args...>)`
- `br_if <cond:i32>, <true_block>(<true_args...>), <false_block>(<false_args...>)`
- `switch.<type> <val>, default: <def_block>(<def_args...>), [<val_1>: <target_1>(<args_1...>), ...]`
- `ret [<val>]`
- `unreachable`
- `throw <val>`
- `invoke.<type> @fn_symbol(<args...>), <normal_block>(<normal_args...>), <unwind_block>(<unwind_args...>)`
- `resume [<val>]`

### Exception Handling (Non-Terminator)
- `landing_pad [.<type>]` (retrieves active exception reference at catch block entry)

### Vector & SIMD Operations
- `vadd <lhs>, <rhs>`, `vsub <lhs>, <rhs>`, `vmul <lhs>, <rhs>`, `vdiv <lhs>, <rhs>`
- `vmin <lhs>, <rhs>`, `vmax <lhs>, <rhs>`
- `vfma <a:vec>, <b:vec>, <c:vec>`
- `vand <lhs>, <rhs>`, `vor <lhs>, <rhs>`, `vxor <lhs>, <rhs>`, `vnot <val>`
- `vneg <val>`, `vsqrt <val>`
- `vload.<type> <base:ptr|gcref>, <offset:i32>`
- `vstore.<type> <base:ptr|gcref>, <offset:i32>, <val>`
- `vbroadcast.<vec_type> <scalar_val>`
- `vextract_lane <vec_val>, <lane:i32>`
- `vinsert_lane <vec_val>, <scalar_val>, <lane:i32>`
- `vshuffle <lhs>, <rhs>, <mask:hex_imm>`
- `vzero.<vec_type>`

### Coroutines
- `coro_create @fn_symbol(<args...>)` -> `ptr`
- `coro_suspend.<type> <coro_ptr:ptr> [, <resume_id:i32>]` -> `<type>`
- `coro_resume.<type> <coro_ptr:ptr> [, <resume_val> [, <mode:i32>]]` -> `<type>`
- `coro_destroy <coro_ptr:ptr>`

`coro_resume` stores the resume value and the mode (`CoroResumeMode` in `include/brass/runtime/coroutine.hpp`: 0 next, 1 throw, 2 return; 0 when omitted) in the frame header before it runs the body; the suspend returns the value. The mode is the body's to interpret: a body that declares its frame as a leading `gcref` parameter reads it with `load.i32 %frame, 40` (`CORO_OFFSET_RESUME_MODE`; `MirBuilder::build_coro_resume_mode`) after a suspend and throws or returns accordingly.

`CoroTransformPass` lowers every `coro_create` target into a state machine that takes the frame as its only parameter. The multi-tier pipeline and the embedding compile entry points run it themselves (`lower_coroutines`), so producers emit unlowered coroutines. A lowered body runs in every tier: a frame records the body's descriptor (`CoroBody`, one per body and program), and each resume enters the best code the body's handle has installed, counting toward its tier-up while it runs in Tier 0, so a suspended frame resumes in a higher tier than it was created in. The descriptor's reference map covers any number of frame slots. The frame layout (slot count and which slots hold references) is recorded on the body when it is lowered (`Function::set_coro_frame_layout`, kept by `clone_function`), so later passes that retype or fold frame accesses cannot change what `coro_create` allocates; `compute_coro_frame_layout` answers the recorded layout. A value live across a suspend is spilled into the frame (an `invoke`'s result on its normal edge); the entry block's allocas are re-created on every resume, and an alloca elsewhere that is live across a suspend is rejected. A body resumed in Tier 0 with no interpreter running on the thread starts one through its program's pipeline (`MultiTierPipeline::run_coro_body_fresh`), so it has the same host symbols and pinned-register support as the rest of the program. Each frame header also holds an awaiter link (`brass_coro_set_awaiter` / `brass_coro_awaiter`), traced as a reference; `coro_async_stack` and `current_async_stack` walk it from a frame or from the innermost running body.

---

## 4. Textual Format Example

```mir
module @fib_module

func @fibonacci(%0: i64) -> i64 {
bb0:
  %1 = iconst.i64 2
  %2 = slt.i64 %0, %1
  br_if %2, bb_base, bb_rec

bb_base:
  ret %0

bb_rec:
  %3 = iconst.i64 1
  %4 = sub.i64 %0, %3
  %5 = call.i64 @fibonacci(%4)
  %6 = iconst.i64 2
  %7 = sub.i64 %0, %6
  %8 = call.i64 @fibonacci(%7)
  %9 = add.i64 %5, %8
  ret %9
}
```
