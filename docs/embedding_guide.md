# Brass Embedding Guide (libbrass SDK & Public C-ABI)

The **Brass Compiler Backend** provides a high-performance, standalone, and zero-dependency code-generation infrastructure for garbage-collected dynamic languages, JIT runtimes, and ahead-of-time (AOT) toolchains.

The public C-ABI (`<brass/brass_c_api.h>`) and embedder SDK (`libbrass`) allow C, C++, Rust, Zig, Go, Python, and other language runtimes to easily embed Brass for:
- In-memory JIT code generation and dynamic function pointer execution.
- SSA IR construction with basic blocks, instructions, and block parameters.
- External host symbol registration and interop.
- Relocatable object file emission in memory (`COFF`, `ELF64`, `Mach-O`).
- Standalone shared library linking (`.dll`, `.so`, `.dylib`) without external linkers.

---

## 1. Quick Start (Hello World)

To embed Brass in pure C99/C11:

```c
#include <brass/brass_c_api.h>
#include <stdio.h>

int main(void) {
    // 1. Create compiler context
    BrassContext ctx = brass_context_create();

    // 2. Create module and function: add(a: i64, b: i64) -> i64
    BrassModule mod = brass_module_create(ctx, "hello_module");
    BrassType i64_t = brass_type_i64();
    BrassType param_types[2] = { i64_t, i64_t };
    BrassFunction fn = brass_function_create(mod, "add", i64_t, param_types, 2);

    // 3. Build function body
    BrassBlock entry = brass_function_append_block(fn, "entry");
    BrassValue a = brass_block_add_param(entry, i64_t);
    BrassValue b = brass_block_add_param(entry, i64_t);

    BrassBuilder builder = brass_builder_create(ctx, fn);
    brass_builder_position_at_end(builder, entry);
    BrassValue sum = brass_build_add(builder, a, b);
    brass_build_ret(builder, sum);

    // 4. Verify module
    char err[256];
    if (brass_module_verify(mod, err, sizeof(err)) != BRASS_OK) {
        fprintf(stderr, "Verification error: %s\n", err);
        return 1;
    }

    // 5. JIT compile and execute
    BrassJitEngine jit = brass_jit_create(ctx);
    brass_jit_compile_module(jit, mod);

    typedef int64_t (*AddFn)(int64_t, int64_t);
    AddFn add_fn = (AddFn)brass_jit_get_function_address(jit, "add");
    printf("Result: 40 + 2 = %lld\n", (long long)add_fn(40, 2));

    // 6. Clean up
    brass_builder_destroy(builder);
    brass_jit_destroy(jit);
    brass_module_destroy(mod);
    brass_context_destroy(ctx);
    return 0;
}
```

---

## 2. In-Memory JIT Compilation: Loops & Block Parameters

Brass uses canonical SSA block parameters rather than phi nodes. Values are forwarded to successor blocks via branch arguments.

```c
#include <brass/brass_c_api.h>
#include <stdio.h>

// Builds loop: computes sum_{i=1..n} (i * 3 + 1)
void build_and_run_loop(void) {
    BrassContext ctx = brass_context_create();
    BrassModule mod = brass_module_create(ctx, "loop_kernel_mod");

    BrassType i64_t = brass_type_i64();
    BrassFunction fn = brass_function_create(mod, "loop_kernel", i64_t, &i64_t, 1);

    BrassBlock entry = brass_function_append_block(fn, "entry");
    BrassValue n = brass_block_add_param(entry, i64_t);

    BrassBlock check_bb = brass_function_append_block(fn, "check");
    BrassValue i_param = brass_block_add_param(check_bb, i64_t);
    BrassValue acc_param = brass_block_add_param(check_bb, i64_t);

    BrassBlock body_bb = brass_function_append_block(fn, "body");
    BrassBlock exit_bb = brass_function_append_block(fn, "exit");
    BrassValue res_param = brass_block_add_param(exit_bb, i64_t);

    BrassBuilder b = brass_builder_create(ctx, fn);

    // entry: jump to check with i=0, acc=0
    brass_builder_position_at_end(b, entry);
    BrassValue zero = brass_build_iconst_i64(b, 0);
    BrassValue init_args[2] = { zero, zero };
    brass_build_br(b, check_bb, init_args, 2);

    // check: if (i < n) goto body; else goto exit(acc);
    brass_builder_position_at_end(b, check_bb);
    BrassValue cond = brass_build_cmp(b, BRASS_CMP_SLT, i_param, n);
    BrassValue exit_args[1] = { acc_param };
    brass_build_br_if(b, cond, body_bb, NULL, 0, exit_bb, exit_args, 1);

    // body: next_acc = acc + (i * 3 + 1); next_i = i + 1; goto check(next_i, next_acc);
    brass_builder_position_at_end(b, body_bb);
    BrassValue c3 = brass_build_iconst_i64(b, 3);
    BrassValue c1 = brass_build_iconst_i64(b, 1);
    BrassValue term = brass_build_add(b, brass_build_mul(b, i_param, c3), c1);
    BrassValue next_acc = brass_build_add(b, acc_param, term);
    BrassValue next_i = brass_build_add(b, i_param, c1);
    BrassValue loop_args[2] = { next_i, next_acc };
    brass_build_br(b, check_bb, loop_args, 2);

    // exit: ret res_param
    brass_builder_position_at_end(b, exit_bb);
    brass_build_ret(b, res_param);

    brass_builder_destroy(b);

    // JIT compile and invoke
    BrassJitEngine jit = brass_jit_create(ctx);
    brass_jit_compile_module(jit, mod);

    typedef int64_t (*LoopFn)(int64_t);
    LoopFn kernel = (LoopFn)brass_jit_get_function_address(jit, "loop_kernel");

    printf("Kernel(10) = %lld\n", (long long)kernel(10));

    brass_jit_destroy(jit);
    brass_module_destroy(mod);
    brass_context_destroy(ctx);
}
```

---

## 3. External Host Symbol Registration

Host applications can register C/C++ callbacks and runtime helper functions so JIT-compiled code can invoke them via `brass_build_call`.

```c
#include <brass/brass_c_api.h>
#include <stdio.h>

// Host runtime callback
static int64_t host_log_number(int64_t x) {
    printf("[Host Log] Processed value: %lld\n", (long long)x);
    return x * 2;
}

void run_with_host_symbol(void) {
    BrassContext ctx = brass_context_create();
    BrassModule mod = brass_module_create(ctx, "extern_test_mod");

    // Declare symbol in module
    brass_module_add_external_symbol(mod, "host_log_number");

    BrassType i64_t = brass_type_i64();
    BrassFunction fn = brass_function_create(mod, "run_log", i64_t, &i64_t, 1);
    BrassBlock entry = brass_function_append_block(fn, "entry");
    BrassValue in_val = brass_block_add_param(entry, i64_t);

    BrassBuilder b = brass_builder_create(ctx, fn);
    brass_builder_position_at_end(b, entry);

    BrassValue call_args[1] = { in_val };
    BrassValue call_res = brass_build_call(b, "host_log_number", i64_t, call_args, 1);
    brass_build_ret(b, call_res);
    brass_builder_destroy(b);

    // JIT Engine & symbol binding
    BrassJitEngine jit = brass_jit_create(ctx);
    brass_jit_register_symbol(jit, "host_log_number", (void*)&host_log_number);
    brass_jit_compile_module(jit, mod);

    typedef int64_t (*LogFn)(int64_t);
    LogFn run_log = (LogFn)brass_jit_get_function_address(jit, "run_log");
    int64_t out = run_log(21);
    printf("Result returned from JIT: %lld\n", (long long)out); // 42

    brass_jit_destroy(jit);
    brass_module_destroy(mod);
    brass_context_destroy(ctx);
}
```

---

## 4. In-Memory AOT Object File Emission

Brass can compile modules ahead-of-time directly into memory buffers without writing temporary files to disk.

```c
#include <brass/brass_c_api.h>
#include <stdio.h>

void emit_relocatable_object(BrassModule mod) {
    void* object_bytes = NULL;
    size_t object_size = 0;

    // Target formats:
    //   BRASS_OBJECT_AUTO  = 0 (Host platform)
    //   BRASS_OBJECT_COFF  = 1 (Windows COFF, host architecture)
    //   BRASS_OBJECT_ELF   = 2 (Linux ELF, host architecture)
    //   BRASS_OBJECT_MACHO = 3 (macOS Mach-O, host architecture)
    //   BRASS_OBJECT_{COFF,ELF,MACHO}_AARCH64 = 4, 5, 6 and
    //   BRASS_OBJECT_{COFF,ELF,MACHO}_X64     = 7, 8, 9 name the architecture
    BrassStatus s = brass_compile_to_object(mod, BRASS_OBJECT_ELF, &object_bytes, &object_size);
    if (s == BRASS_OK && object_bytes != NULL) {
        printf("Emitted %zu relocatable ELF bytes in memory.\n", object_size);

        // Process or persist buffer...

        // Free memory buffer via Brass allocator
        brass_free_buffer(object_bytes);
    }
}
```

A Mach-O object or `.dylib` carries an `LC_BUILD_VERSION` (without one, `ld`
warns "no platform load command found"). Its minimum OS is
`MACOSX_DEPLOYMENT_TARGET` from the environment when set, else the deployment
target brass itself was compiled for (so a brass built in the same CMake tree
as the host follows its `CMAKE_OSX_DEPLOYMENT_TARGET`), else 11.0 on arm64 and
10.15 on x86_64. From C++, `object::MachOBuildVersion` (`MachOWriter`'s second
argument, `LinkerOptions::macho_build_version`) sets the platform and
versions explicitly, including `PLATFORM_IOS` / `PLATFORM_IOSSIMULATOR` for an
iOS object built from an `aarch64_macos()` (Darwin ABI) target.

---

## 5. Standalone AOT Shared Library Linking

Brass embeds standalone PE DLL, ELF `.so`, and Mach-O `.dylib` linkers that link emitted objects directly into shared libraries without requiring `link.exe`, `ld`, or `lld`.

```c
#include <brass/brass_c_api.h>
#include <stdio.h>

void compile_to_dll(BrassModule mod, const char* out_path) {
    BrassOptions* opts = brass_options_create();
    brass_options_set_optimize(opts, 1);

    BrassStatus s = brass_compile_to_shared_lib(mod, out_path, opts);
    if (s != BRASS_OK) {
        fprintf(stderr, "Failed to link shared library\n");
    } else {
        printf("Generated standalone dynamic library: %s\n", out_path);
    }

    brass_options_destroy(opts);
}
```

---

## 6. MIR Parsing, Optimization, Runtime Patching, GC, and GPU Emitters

Beyond constructing MIR instruction-by-instruction, `<brass/brass_c_api.h>` exposes:

- **Version & Capabilities**: `brass_version_string()`, `brass_version_major()` / `minor` / `patch`, `brass_has_host_backend()`, `brass_has_spirv_backend()`.
- **Textual MIR & Optimization**: `brass_module_parse_mir(ctx, text, len)`, `brass_module_get_function(mod, name)`, `brass_module_define_string_symbol(mod, sym, text)`, and `brass_module_optimize(mod, opts)` (or pass `opts` directly to `brass_jit_compile_module_with_options(jit, mod, opts)`).
- **Runtime Code Patching & Stack Walking**: Build patchable constants (`brass_build_patchable_const_i32/i64`) and calls (`brass_build_patchable_call`), then update them in place via `brass_jit_patch_const32`, `brass_jit_patch_const64`, `brass_jit_patch_call`, and `brass_jit_patch_call_target`. Walk live GC frames via `brass_jit_walk_stack`.
- **GC Integration**: `brass_type_gcref()`, `brass_type_tagged()`, `brass_build_write_barrier`, and `brass_build_safepoint` pair directly with `<brass/embedding/brass_c_api.h>` (`brass_heap_create`, `brass_heap_bind`, `brass_heap_collect`); `brass_jit_compile_module` registers `brass_gc_alloc`, `brass_gc_safepoint`, and `brass_gc_collect` automatically.
- **Cross-Platform GPU Emitters**: `brass_kernel_emit_ptx`, `brass_kernel_emit_spirv`, and `brass_kernel_emit_msl` target CUDA PTX, Vulkan SPIR-V, and Apple Metal Shading Language from the same MIR kernel.

See [`examples/`](../examples) for standalone C11 and C++20 projects (`c_jit`, `c_mir_patch`, `cpp_jit`).

---

## 7. Error Handling Model

Every C-ABI boundary function is guarded against null pointers, invalid arguments, and C++ exceptions:
1. Functions returning `BrassStatus` return `BRASS_OK` (0) on success, or negative `BRASS_ERR_*` codes on failure.
2. Context-bound functions record human-readable error diagnostics into `BrassContext`.
3. Query the latest error message using `brass_context_get_last_error(ctx)`.
4. Inject custom diagnostics using `brass_context_set_error(ctx, msg)`.

---

## 8. CMake, FetchContent, and `pkg-config` Integration

### Installed CMake package (`find_package`)
```cmake
find_package(brass CONFIG REQUIRED)
target_link_libraries(my_host PRIVATE brass::shared) # or brass::brass (static)
```

### `FetchContent` or `add_subdirectory`
```cmake
include(FetchContent)
FetchContent_Declare(brass
    GIT_REPOSITORY https://github.com/wlejon/brass.git
    GIT_TAG        main
)
set(BRASS_BUILD_DOMAIN_BUILDERS OFF CACHE BOOL "" FORCE)
set(BRASS_BUILD_FUZZ OFF CACHE BOOL "" FORCE)
set(BRASS_BUILD_SHARED ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(brass)

target_link_libraries(my_host PRIVATE brass::shared) # or brass::brass
```
All include directories, `cxx_std_20`, `BRASS_SHARED` (on Windows DLL builds), and transitive platform libraries (`Threads::Threads`, `dl`, `m`) are attached to `brass::brass` and `brass::shared` automatically.

### `pkg-config` (Makefile, Meson, Zig, Rust `build.rs`, plain `cc`)
```bash
cc main.c $(pkg-config --cflags --libs brass) -o app
```

---

## 9. JIT Code in Native Tools

Every function a JIT tier installs (baseline, tier 2, OSR, lazy-link stubs)
is registered by name and tier in the JIT code registry
(`include/brass/debug/jit_code_registry.hpp`) and unregistered before its
code is freed. Tools see it as `<name> [tier 1]`, `[tier 2]`, `[tier 2 osr]`
or `[stub]`.

| Knob | Effect |
|------|--------|
| `BRASS_PERF_MAP=1` | appends `START SIZE name` lines to `<dir>/perf-<pid>.map` (perf, bpftrace) |
| `BRASS_JITDUMP=1` | writes `<dir>/jit-<pid>.dump` with each function's code (`perf record -k 1`, then `perf inject --jit`) |
| `BRASS_PERF_DIR=<dir>` | `<dir>` for both; default `/tmp` (`%TEMP%` on Windows) |
| `BRASS_GDB_JIT=1` | the GDB JIT interface: an in-memory ELF symbol file per load, through `__jit_debug_register_code` |
| `INTEL_JIT_PROFILER64` | set by VTune itself: brass loads its collector and reports method loads and unloads |
| `BRASS_JIT_CRASH_REPORT=0/1` | the crash report: on by default on Windows, opt-in on POSIX |

Knobs are read at the first registration. With all of them off, a
registration is one map insert under a mutex on the compile path (about
0.1 us against about 100 us for the smallest compile); nothing runs on the
execution path.

In process, `Symbolicator::symbolize_ip` names any registered JIT address,
`Symbolicator::symbolize_current_stack` and `debug::capture_native_stack`
walk the native stack (Windows through the RUNTIME_FUNCTIONs brass registers
with `RtlAddFunctionTable`, elsewhere `_Unwind_Backtrace` through the
registered `.eh_frame`), and both append the running coroutine's async stack
(the awaiter chain, `runtime::current_async_stack`).

The crash report prints, for a fault whose address is JIT code, the named
stack to stderr and passes the fault on unhandled. On Windows it is a
vectored handler added last, so it runs after the host's own handlers and,
under a debugger, once the debugger passes the first chance on (`gn`).

WinDbg / cdb have no JIT registration interface. They unwind through JIT
frames (the dynamic function tables are read out of the process), so `k`
shows the whole stack, but JIT frames appear as bare addresses. To name one,
continue the first-chance exception so the crash report prints, or look the
address up in the perf map (`BRASS_PERF_MAP=1` works on Windows too). ETW
sampling (WPR / WPA) likewise walks the stacks but shows JIT frames unnamed;
naming them would need MethodLoad-style rundown events, which brass does
not emit.
