# Brass Embedding API & Host Integration Guide

Brass provides a clean, thread-safe embedding surface for embedding dynamic language runtimes, AOT/JIT execution engines, and moving garbage collectors.

---

## 1. Overview & Architecture

```
+-------------------------------------------------------------------------------+
|                             Host Application                                  |
|  - C++ API: #include <brass/embedding/embedding.hpp>                          |
|  - C   API: #include <brass/embedding/brass_c_api.h>                         |
+-------------------------------------------------------------------------------+
       |                                             |
       v                                             v
+-------------------------------+             +-------------------------------+
|    HostEngine / Embedding     |             |          gc::Heap             |
|  - Register host callbacks    |             |  - Generational, per thread   |
|  - In-memory MIR compilation  |             |  - Host-defined layouts       |
|  - Target ABI configuration   |             |  - Stack-map root relocation  |
+-------------------------------+             +-------------------------------+
       |                                             |
       v                                             v
+-------------------------------------------------------------------------------+
|                       CompiledModule / JIT Execution                          |
|  - Function entry pointers: `get_function_ptr<T>("foo")`                      |
|  - Stack maps query: `stack_maps()`                                           |
|  - Dynamic patching: `patch_constant(...)`, `patch_call(...)`                 |
|  - Deopt/Resume table points: `resume_tables()`                               |
|  - Stack walking helper: `walk_stack(...)`                                    |
+-------------------------------------------------------------------------------+
```

---

## 2. C++ Embedding API

### 2.1 `brass::HostEngine`

`HostEngine` is the top-level builder and compiler manager for host applications.

```cpp
#include <brass/brass.hpp>
#include <brass/embedding/embedding.hpp>

// Initialize engine
brass::HostEngine engine(brass::Target::host());

// Register a host C++ callback callable from JIT code
auto host_print = [](int64_t val) -> void {
    std::cout << "Host received: " << val << "\n";
};
engine.register_external_symbol("host_print", reinterpret_cast<void*>(+host_print));

// Compile in-memory MIR Module into an executable CompiledModule
std::unique_ptr<brass::CompiledModule> compiled = engine.compile(my_module);

// Code that allocates (brass_gc_alloc) runs with a heap bound on the thread
brass::gc::Heap heap;
brass::gc::HeapScope bind(heap);
```

### 2.2 `brass::CompiledModule`

`CompiledModule` holds executable JIT code, stack maps, patch registries, and resume tables.

```cpp
// 1. Direct Typed Function Pointer Retrieval
using MyFunc = int64_t (*)(int64_t, int64_t);
MyFunc fn = compiled->get_function_ptr<MyFunc>("compute");
int64_t result = fn(10, 20);

// 2. Dynamic Invocation Helper
brass::RuntimeValue dyn_res = compiled->invoke("compute", {
    brass::RuntimeValue::from_i64(10),
    brass::RuntimeValue::from_i64(20)
});

// 3. Runtime Patching (Thread-Safe, Cache-Line Aligned)
compiled->patch_constant("bias_site", int64_t(42));
compiled->patch_call("ic_call_site", "optimized_stub_v2");

// 4. Stack Walking
compiled->walk_stack(top_rbp, top_ip, [](void** root_slot) {
    std::cout << "Live GC root found at: " << root_slot << " (val=" << *root_slot << ")\n";
});
```

---

## 3. Host C Embedding Interface (`brass/embedding/brass_c_api.h`)

For runtimes integrating directly with the internal host engine and heap via C FFI, Brass exposes host embedding hooks in `<brass/embedding/brass_c_api.h>` (for the general public `libbrass` compiler SDK C-ABI, see the [Embedding Guide](embedding_guide.md)):

```c
#include <brass/embedding/brass_c_api.h>

// Create the engine, and a heap bound to this thread for compiled code
brass_engine_t* engine = brass_engine_create();
brass_heap_t* heap = brass_heap_create(0);   /* 0: default young size */
brass_heap_bind(heap);

// Register external host symbol
brass_engine_register_symbol(engine, "my_host_fn", (void*)&my_host_fn);

// Create and compile module
brass_module_t* mod = brass_embed_module_create("my_module");
/* ... populate module ... */
brass_compiled_module_t* compiled = brass_engine_compile_module(engine, mod);

// Retrieve function entry point
typedef int64_t (*compute_fn_t)(int64_t);
compute_fn_t fn = (compute_fn_t)brass_embed_compiled_module_get_symbol(compiled, "compute");
int64_t res = fn(42);

// Runtime patching via C API
brass_compiled_module_patch_const64(compiled, "bias_site", 100);
brass_compiled_module_patch_call(compiled, "call_site", (const void*)&new_stub);

// Cleanup
brass_embed_compiled_module_destroy(compiled);
brass_embed_module_destroy(mod);
brass_heap_bind(NULL);
brass_heap_destroy(heap);
brass_engine_destroy(engine);
```

---

## 4. NaN-Boxed 64-Bit Value System

`brass::HostValue` implements an IEEE 754 NaN-boxing encoding:
- All canonical double-precision floating point values are represented directly (raw unsigned 64-bit value `< TAG_BASE = 0x7FF8000000000000ULL`).
- Non-floating values are encoded inside the quiet NaN payload space with a 3-bit tag:

| Value Type | Tag Bits (48..50) | Lower 32/48-bit Payload |
|---|---|---|
| **Double (f64)** | `000` (non-NaN) | Standard IEEE 754 float bits |
| **Int32** | `001` (`TAG_INT32`) | 32-bit signed integer in bits 0..31 |
| **Bool** | `010` (`TAG_BOOL`) | `1` for true, `0` for false in bit 0 |
| **Null** | `011` (`TAG_NULL`) | `0` |
| **Undefined** | `100` (`TAG_UNDEFINED`) | `0` |
| **GCRef / Object** | `101` (`TAG_GCREF`) | 48-bit heap payload pointer |
| **Raw Pointer** | `110` (`TAG_POINTER`) | 48-bit virtual address |

```cpp
#include <brass/embedding/nanbox.hpp>

brass::HostValue v_num = brass::HostValue::from_f64(3.14159);
brass::HostValue v_int = brass::HostValue::from_i32(42);
brass::HostValue v_obj = brass::HostValue::from_gcref(heap_addr);

if (v_int.is_i32()) {
    int32_t val = v_int.as_i32();
}
```

---

## 5. The Heap and Stack Maps

Compiled code allocates from the calling thread's `gc::Heap` (bound with `gc::HeapScope` or `brass_heap_bind`); [gc_contract.md](gc_contract.md) is the full design and contract. In short:

1. **Roots in generated frames.** A collection that `brass_gc_alloc`, `brass_gc_safepoint` or `brass_gc_collect` triggers walks the calling frames with `brass_stack_walk` and the stack maps each loaded module registers, and rewrites every live `gcref` slot in place. A NaN-boxed `HostValue` gcref keeps its tag when its address is rewritten.
2. **Host roots.** Slots the host holds outside the heap are registered with `brass_heap_add_root` (or `gc::Heap::add_root` / `add_root_source`).
3. **Barrier.** A store of a young reference into an old object goes through the write barrier (`brass_heap_write_barrier`, or MIR `write_barrier` in compiled code).
4. **Checking.** `brass_heap_set_stress` collects at every allocation and safepoint; `BRASS_GC_VERIFY=1` verifies the heap around every collection and `BRASS_GC_POISON=1` fills freed memory with `0xDB`.

---

## 6. Runtime Patching Protocol

Brass supports atomic, cache-line-safe runtime patching without stopping mutator threads (with instruction-cache invalidation on AArch64):

- **`patch_constant(name, val)`**: Writes a new 32-bit or 64-bit immediate with a cache-line aligned atomic store.
- **`patch_call(name, target)`**: Atomically updates direct call displacements on x64 (`0xE8 <disp32>`) and direct `B`/`BL` branch/call encodings on AArch64.
