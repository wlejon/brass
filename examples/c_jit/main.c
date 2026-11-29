#include <brass/brass_c_api.h>
#include <stdio.h>

int main(void) {
    printf("Brass %s (host backend=%d, spirv=%d)\n",
           brass_version_string(),
           brass_has_host_backend(),
           brass_has_spirv_backend());

    BrassContext ctx = brass_context_create();
    BrassModule mod = brass_module_create(ctx, "c_jit_example");
    BrassType i64_t = brass_type_i64();
    BrassType params[2] = { i64_t, i64_t };
    BrassFunction fn = brass_function_create(mod, "add", i64_t, params, 2);

    BrassBlock entry = brass_function_append_block(fn, "entry");
    BrassValue a = brass_block_add_param(entry, i64_t);
    BrassValue b = brass_block_add_param(entry, i64_t);

    BrassBuilder builder = brass_builder_create(ctx, fn);
    brass_builder_position_at_end(builder, entry);
    BrassValue sum = brass_build_add(builder, a, b);
    brass_build_ret(builder, sum);
    brass_builder_destroy(builder);

    char err[256] = {0};
    if (brass_module_verify(mod, err, sizeof(err)) != BRASS_OK) {
        fprintf(stderr, "Verification failed: %s\n", err);
        brass_module_destroy(mod);
        brass_context_destroy(ctx);
        return 1;
    }

    BrassJitEngine jit = brass_jit_create(ctx);
    BrassCompiledModule compiled = brass_jit_compile_module(jit, mod);
    if (!compiled) {
        fprintf(stderr, "Compile failed: %s\n", brass_context_get_last_error(ctx));
        brass_jit_destroy(jit);
        brass_module_destroy(mod);
        brass_context_destroy(ctx);
        return 1;
    }

    typedef int64_t (*AddFn)(int64_t, int64_t);
    AddFn add_fn = (AddFn)brass_compiled_module_get_symbol(compiled, "add");
    int64_t result = add_fn(40, 2);
    printf("add(40, 2) = %lld\n", (long long)result);

    brass_jit_destroy(jit);
    brass_module_destroy(mod);
    brass_context_destroy(ctx);
    return (result == 42) ? 0 : 1;
}
