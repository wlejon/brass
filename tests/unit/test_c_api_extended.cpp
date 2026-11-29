#include "test_framework.hpp"
#include <brass/brass_c_api.h>
#include <brass/embedding/brass_c_api.h>

#include <cmath>
#include <cstdint>
#include <cstring>

using namespace brass::test;

namespace {

int64_t stub_add_10(int64_t x) { return x + 10; }
int64_t stub_mul_3(int64_t x) { return x * 3; }

int64_t indirect_triple(int64_t x) { return x * 3 + 1; }

} // namespace

TEST_CASE("C-API - Version and Backend Capabilities") {
    const char* ver = brass_version_string();
    REQUIRE(ver != nullptr);
    CHECK(std::strcmp(ver, BRASS_VERSION_STRING) == 0);
    CHECK_EQ(brass_version_major(), BRASS_VERSION_MAJOR);
    CHECK_EQ(brass_version_minor(), BRASS_VERSION_MINOR);
    CHECK_EQ(brass_version_patch(), BRASS_VERSION_PATCH);
#if BRASS_HOST_BACKEND
    CHECK_EQ(brass_has_host_backend(), 1);
#else
    CHECK_EQ(brass_has_host_backend(), 0);
#endif
#if BRASS_WITH_SPIRV
    CHECK_EQ(brass_has_spirv_backend(), 1);
#else
    CHECK_EQ(brass_has_spirv_backend(), 0);
#endif

    CHECK(brass_type_i8() != nullptr);
    CHECK(brass_type_i16() != nullptr);
    CHECK(brass_type_gcref() != nullptr);
    CHECK(brass_type_tagged() != nullptr);
}

TEST_CASE("C-API - MIR Parsing, Lookup, Optimization, and Error Reporting") {
    BrassContext ctx = brass_context_create();
    REQUIRE(ctx != nullptr);

    // Invalid MIR fails and records an error on the context.
    brass_context_set_error(ctx, "");
    BrassModule bad = brass_module_parse_mir(ctx, "func @broken( { }", 0);
    CHECK(bad == nullptr);
    const char* err = brass_context_get_last_error(ctx);
    CHECK(err != nullptr);
    CHECK(err[0] != '\0');

    const char* mir_src =
        "func @compute(%0: i64, %1: i64) -> i64 {\n"
        "bb0:\n"
        "  %2 = iconst.i64 2\n"
        "  %3 = iconst.i64 3\n"
        "  %4 = add.i64 %2, %3\n"
        "  %5 = add.i64 %0, %1\n"
        "  %6 = mul.i64 %5, %4\n"
        "  ret %6\n"
        "}\n";

    BrassModule mod = brass_module_parse_mir(ctx, mir_src, 0);
    REQUIRE(mod != nullptr);

    BrassFunction fn = brass_module_get_function(mod, "compute");
    REQUIRE(fn != nullptr);
    CHECK(brass_module_get_function(mod, "does_not_exist") == nullptr);

    BrassOptions* opts = brass_options_create();
    REQUIRE(opts != nullptr);
    brass_options_set_optimize(opts, 1);

    BrassJitEngine jit = brass_jit_create(ctx);
    REQUIRE(jit != nullptr);
    BrassCompiledModule cmod = brass_jit_compile_module_with_options(jit, mod, opts);
    REQUIRE(cmod != nullptr);

    using ComputeFn = int64_t (*)(int64_t, int64_t);
    auto compute = reinterpret_cast<ComputeFn>(brass_compiled_module_get_symbol(cmod, "compute"));
    REQUIRE(compute != nullptr);
    CHECK_EQ(compute(4, 6), int64_t{50});

    brass_options_destroy(opts);
    brass_jit_destroy(jit);
    brass_module_destroy(mod);
    brass_context_destroy(ctx);
}

TEST_CASE("C-API - Extended Arithmetic, Casts, Select, Alloca, and Indirect Call") {
    BrassContext ctx = brass_context_create();
    BrassModule mod = brass_module_create(ctx, "c_api_ext_ops");

    BrassType i8_t = brass_type_i8();
    BrassType i32_t = brass_type_i32();
    BrassType i64_t = brass_type_i64();
    BrassType f32_t = brass_type_f32();
    BrassType f64_t = brass_type_f64();

    // f_int(a: i64, b: i64) -> i64: exercises srem, neg, not, select, sext, zext, trunc, alloca, call_indirect
    BrassType params[2] = { i64_t, i64_t };
    BrassFunction f_int = brass_function_create(mod, "f_int", i64_t, params, 2);
    BrassBlock bb = brass_function_append_block(f_int, "entry");
    BrassBuilder b = brass_builder_create(ctx, f_int);
    brass_builder_position_at_end(b, bb);

    BrassValue a = brass_function_get_param(f_int, 0);
    BrassValue bv = brass_function_get_param(f_int, 1);
    BrassValue rem = brass_build_srem(b, a, bv);
    BrassValue neg_rem = brass_build_neg(b, rem);
    BrassValue not_b = brass_build_not(b, bv);
    BrassValue cond = brass_build_cmp(b, BRASS_CMP_SGT, a, bv);
    BrassValue chosen = brass_build_select(b, cond, neg_rem, not_b);

    // trunc to i32 -> sext back to i64; trunc to i8 -> zext to i64
    BrassValue t32 = brass_build_trunc(b, i32_t, chosen);
    BrassValue s64 = brass_build_sext(b, i64_t, t32);
    BrassValue t8 = brass_build_trunc(b, i8_t, chosen);
    BrassValue z64 = brass_build_zext(b, i64_t, t8);
    BrassValue combined = brass_build_add(b, s64, z64);

    // stack slot store + load
    BrassValue slot = brass_build_alloca(b, 8, 8);
    REQUIRE(brass_build_store(b, i64_t, slot, 0, combined) == BRASS_OK);
    BrassValue reloaded = brass_build_load(b, i64_t, slot, 0);

    // indirect call to registered host function
    BrassValue fn_ptr = brass_build_func_addr(b, "indirect_triple");
    BrassValue ind = brass_build_call_indirect(b, fn_ptr, i64_t, &reloaded, 1);
    REQUIRE(ind != nullptr);
    CHECK_EQ(brass_build_ret(b, ind), BRASS_OK);
    brass_builder_destroy(b);

    // f_fp(x: i32) -> i64: sitofp(f32) -> fpext(f64) -> bitcast(i64) -> bitcast(f64) -> fptrunc(f32) -> fptosi(i64)
    BrassFunction f_fp = brass_function_create(mod, "f_fp", i64_t, &i32_t, 1);
    BrassBlock fp_bb = brass_function_append_block(f_fp, "entry");
    BrassBuilder fb = brass_builder_create(ctx, f_fp);
    brass_builder_position_at_end(fb, fp_bb);
    BrassValue x = brass_function_get_param(f_fp, 0);
    BrassValue xf32 = brass_build_sitofp(fb, f32_t, x);
    BrassValue xf64 = brass_build_fpext(fb, f64_t, xf32);
    BrassValue xbits = brass_build_bitcast(fb, i64_t, xf64);
    BrassValue xback = brass_build_bitcast(fb, f64_t, xbits);
    BrassValue xtr = brass_build_fptrunc(fb, f32_t, xback);
    BrassValue xres = brass_build_fptosi(fb, i64_t, xtr);
    CHECK_EQ(brass_build_ret(fb, xres), BRASS_OK);
    brass_builder_destroy(fb);

    char err[512] = {0};
    REQUIRE_EQ(brass_module_verify(mod, err, sizeof(err)), BRASS_OK);

    BrassJitEngine jit = brass_jit_create(ctx);
    REQUIRE_EQ(brass_jit_register_symbol(jit, "indirect_triple", reinterpret_cast<void*>(&indirect_triple)), BRASS_OK);
    BrassCompiledModule cmod = brass_jit_compile_module(jit, mod);
    REQUIRE(cmod != nullptr);

    using IntFn = int64_t (*)(int64_t, int64_t);
    using FpFn = int64_t (*)(int32_t);
    auto f_int_ptr = reinterpret_cast<IntFn>(brass_compiled_module_get_symbol(cmod, "f_int"));
    auto f_fp_ptr = reinterpret_cast<FpFn>(brass_compiled_module_get_symbol(cmod, "f_fp"));
    REQUIRE(f_int_ptr != nullptr);
    REQUIRE(f_fp_ptr != nullptr);

    // a=17, b=5: 17 > 5 -> chosen = -(17 % 5) = -2. s64=-2, z64=254, combined=252, indirect_triple(252)=757
    CHECK_EQ(f_int_ptr(17, 5), int64_t{757});
    CHECK_EQ(f_fp_ptr(-42), int64_t{-42});

    brass_jit_destroy(jit);
    brass_module_destroy(mod);
    brass_context_destroy(ctx);
}

TEST_CASE("C-API - Runtime Patching of Constants and Calls") {
    BrassContext ctx = brass_context_create();
    BrassModule mod = brass_module_create(ctx, "c_api_patch_mod");
    brass_module_add_external_symbol(mod, "stub_add_10");
    brass_module_add_external_symbol(mod, "stub_mul_3");

    BrassType i64_t = brass_type_i64();
    BrassFunction fn = brass_function_create(mod, "patched_fn", i64_t, &i64_t, 1);
    BrassBlock entry = brass_function_append_block(fn, "entry");
    BrassBuilder b = brass_builder_create(ctx, fn);
    brass_builder_position_at_end(b, entry);

    BrassValue x = brass_function_get_param(fn, 0);
    BrassValue bias = brass_build_patchable_const_i64(b, "bias_site", 5);
    BrassValue x_plus_bias = brass_build_add(b, x, bias);
    BrassValue res = brass_build_patchable_call(b, "call_site", "stub_add_10", i64_t, &x_plus_bias, 1);
    CHECK_EQ(brass_build_ret(b, res), BRASS_OK);
    brass_builder_destroy(b);

    char err[256] = {0};
    REQUIRE_EQ(brass_module_verify(mod, err, sizeof(err)), BRASS_OK);

    BrassJitEngine jit = brass_jit_create(ctx);
    REQUIRE_EQ(brass_jit_register_symbol(jit, "stub_add_10", reinterpret_cast<void*>(&stub_add_10)), BRASS_OK);
    REQUIRE_EQ(brass_jit_register_symbol(jit, "stub_mul_3", reinterpret_cast<void*>(&stub_mul_3)), BRASS_OK);

    BrassCompiledModule cmod = brass_jit_compile_module(jit, mod);
    REQUIRE(cmod != nullptr);

    using PatchFn = int64_t (*)(int64_t);
    auto pfn = reinterpret_cast<PatchFn>(brass_compiled_module_get_symbol(cmod, "patched_fn"));
    REQUIRE(pfn != nullptr);

    // (2 + 5) + 10 = 17
    CHECK_EQ(pfn(2), int64_t{17});

    CHECK_EQ(brass_jit_patch_const64(cmod, "bias_site", 100), BRASS_OK);
    // (2 + 100) + 10 = 112
    CHECK_EQ(pfn(2), int64_t{112});

    CHECK_EQ(brass_jit_patch_call_target(cmod, "call_site", "stub_mul_3"), BRASS_OK);
    // (2 + 100) * 3 = 306
    CHECK_EQ(pfn(2), int64_t{306});

    CHECK_EQ(brass_jit_patch_call(cmod, "call_site", reinterpret_cast<const void*>(&stub_add_10)), BRASS_OK);
    // (2 + 100) + 10 = 112
    CHECK_EQ(pfn(2), int64_t{112});

    brass_jit_destroy(jit);
    brass_module_destroy(mod);
    brass_context_destroy(ctx);
}

TEST_CASE("C-API - Unified GC Allocation, Safepoint, and Write Barrier") {
    BrassContext ctx = brass_context_create();
    BrassModule mod = brass_module_create(ctx, "c_api_gc_mod");
    brass_module_add_external_symbol(mod, "brass_gc_alloc");

    BrassType i64_t = brass_type_i64();
    BrassType i32_t = brass_type_i32();
    BrassType gcref_t = brass_type_gcref();

    // alloc_pair(val: i64) -> gcref: allocates an object with 1 ref slot and 1 i64 payload
    BrassFunction fn = brass_function_create(mod, "alloc_pair", gcref_t, &i64_t, 1);
    BrassBlock entry = brass_function_append_block(fn, "entry");
    BrassBuilder b = brass_builder_create(ctx, fn);
    brass_builder_position_at_end(b, entry);

    BrassValue val = brass_function_get_param(fn, 0);
    BrassValue sz = brass_build_iconst_i64(b, 16);
    BrassValue mask = brass_build_iconst_i64(b, 1);
    BrassValue tag = brass_build_iconst_i32(b, 1);
    BrassValue args[3] = { sz, mask, tag };
    BrassValue obj = brass_build_call(b, "brass_gc_alloc", gcref_t, args, 3);
    BrassValue child = brass_build_call(b, "brass_gc_alloc", gcref_t, args, 3);
    REQUIRE(obj != nullptr);
    REQUIRE(child != nullptr);

    CHECK_EQ(brass_build_store(b, i64_t, child, 8, val), BRASS_OK);
    CHECK_EQ(brass_build_store(b, gcref_t, obj, 0, child), BRASS_OK);
    CHECK_EQ(brass_build_write_barrier(b, obj, child), BRASS_OK);
    CHECK_EQ(brass_build_safepoint(b), BRASS_OK);

    // Reload child after safepoint and return child's payload
    BrassValue loaded_child = brass_build_load(b, gcref_t, obj, 0);
    BrassValue loaded_val = brass_build_load(b, i64_t, loaded_child, 8);
    BrassFunction ret_fn = brass_function_create(mod, "alloc_and_read", i64_t, &i64_t, 1);
    BrassBlock r_entry = brass_function_append_block(ret_fn, "entry");
    BrassBuilder rb = brass_builder_create(ctx, ret_fn);
    brass_builder_position_at_end(rb, r_entry);
    BrassValue r_arg = brass_function_get_param(ret_fn, 0);
    BrassValue r_sz = brass_build_iconst_i64(rb, 16);
    BrassValue r_mask = brass_build_iconst_i64(rb, 1);
    BrassValue r_tag = brass_build_iconst_i32(rb, 1);
    BrassValue r_args[3] = { r_sz, r_mask, r_tag };
    BrassValue r_obj = brass_build_call(rb, "brass_gc_alloc", gcref_t, r_args, 3);
    BrassValue r_child = brass_build_call(rb, "brass_gc_alloc", gcref_t, r_args, 3);
    CHECK_EQ(brass_build_store(rb, i64_t, r_child, 8, r_arg), BRASS_OK);
    CHECK_EQ(brass_build_store(rb, gcref_t, r_obj, 0, r_child), BRASS_OK);
    CHECK_EQ(brass_build_write_barrier(rb, r_obj, r_child), BRASS_OK);
    CHECK_EQ(brass_build_safepoint(rb), BRASS_OK);
    BrassValue r_loaded_child = brass_build_load(rb, gcref_t, r_obj, 0);
    BrassValue r_loaded_val = brass_build_load(rb, i64_t, r_loaded_child, 8);
    CHECK_EQ(brass_build_ret(rb, r_loaded_val), BRASS_OK);

    // finish alloc_pair
    CHECK_EQ(brass_build_ret(b, obj), BRASS_OK);
    (void)loaded_val;
    brass_builder_destroy(rb);
    brass_builder_destroy(b);

    char err[512] = {0};
    REQUIRE_EQ(brass_module_verify(mod, err, sizeof(err)), BRASS_OK);

    BrassJitEngine jit = brass_jit_create(ctx);
    BrassCompiledModule cmod = brass_jit_compile_module(jit, mod);
    REQUIRE(cmod != nullptr);

    brass_heap_t* heap = brass_heap_create(0);
    REQUIRE(heap != nullptr);
    brass_heap_t* prev = brass_heap_bind(heap);

    using AllocReadFn = int64_t (*)(int64_t);
    auto fn_ptr = reinterpret_cast<AllocReadFn>(brass_compiled_module_get_symbol(cmod, "alloc_and_read"));
    REQUIRE(fn_ptr != nullptr);
    CHECK_EQ(fn_ptr(98765), int64_t{98765});

    brass_heap_collect(heap, 1);
    CHECK(brass_heap_collection_count(heap) >= 1);
    CHECK_EQ(fn_ptr(12345), int64_t{12345});

    brass_heap_bind(prev);
    brass_heap_destroy(heap);
    brass_jit_destroy(jit);
    brass_module_destroy(mod);
    brass_context_destroy(ctx);
}

TEST_CASE("C-API - Cross-Platform GPU Kernel Emitters (MSL and SPIR-V)") {
    BrassContext ctx = brass_context_create();
    BrassModule mod = brass_module_create(ctx, "c_api_gpu_emit");

    const char* mir_kernel =
        "func @vec_scale(%0: ptr, %1: ptr, %2: f32, %3: i32) -> void {\n"
        "bb0:\n"
        "  ret\n"
        "}\n";
    BrassModule parsed = brass_module_parse_mir(ctx, mir_kernel, 0);
    REQUIRE(parsed != nullptr);
    BrassFunction kfn = brass_module_get_function(parsed, "vec_scale");
    REQUIRE(kfn != nullptr);

    char* msl_src = nullptr;
    size_t msl_len = 0;
    CHECK_EQ(brass_kernel_emit_msl(kfn, &msl_src, &msl_len), BRASS_OK);
    REQUIRE(msl_src != nullptr);
    CHECK(msl_len > 0);
    CHECK(std::strstr(msl_src, "kernel void") != nullptr);
    brass_free_string(msl_src);

#if BRASS_WITH_SPIRV
    uint32_t* spv_words = nullptr;
    size_t spv_count = 0;
    CHECK_EQ(brass_kernel_emit_spirv(kfn, &spv_words, &spv_count), BRASS_OK);
    REQUIRE(spv_words != nullptr);
    CHECK(spv_count >= 5);
    CHECK_EQ(spv_words[0], uint32_t{0x07230203u});
    brass_free_buffer(spv_words);
#endif

    brass_module_destroy(parsed);
    brass_module_destroy(mod);
    brass_context_destroy(ctx);
}
