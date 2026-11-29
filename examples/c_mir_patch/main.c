#include <brass/brass_c_api.h>
#include <stdio.h>

int main(void) {
    const char* mir_source =
        "func @biased_sum(%0: i64, %1: i64) -> i64 {\n"
        "bb0:\n"
        "  %2 = patchable_const.i64 @bias, 10\n"
        "  %3 = add.i64 %0, %1\n"
        "  %4 = add.i64 %3, %2\n"
        "  ret %4\n"
        "}\n";

    BrassContext ctx = brass_context_create();
    BrassModule mod = brass_module_parse_mir(ctx, mir_source, 0);
    if (!mod) {
        fprintf(stderr, "Parse error: %s\n", brass_context_get_last_error(ctx));
        brass_context_destroy(ctx);
        return 1;
    }

    BrassOptions* opts = brass_options_create();
    brass_options_set_optimize(opts, 1);

    BrassJitEngine jit = brass_jit_create(ctx);
    BrassCompiledModule compiled = brass_jit_compile_module_with_options(jit, mod, opts);
    brass_options_destroy(opts);
    if (!compiled) {
        fprintf(stderr, "Compile error: %s\n", brass_context_get_last_error(ctx));
        brass_jit_destroy(jit);
        brass_module_destroy(mod);
        brass_context_destroy(ctx);
        return 1;
    }

    typedef int64_t (*SumFn)(int64_t, int64_t);
    SumFn fn = (SumFn)brass_compiled_module_get_symbol(compiled, "biased_sum");

    int64_t before = fn(20, 12);
    printf("Before patch: biased_sum(20, 12) = %lld\n", (long long)before);

    if (brass_jit_patch_const64(compiled, "bias", 100) != BRASS_OK) {
        fprintf(stderr, "Patch error: %s\n", brass_context_get_last_error(ctx));
        brass_jit_destroy(jit);
        brass_module_destroy(mod);
        brass_context_destroy(ctx);
        return 1;
    }

    int64_t after = fn(20, 12);
    printf("After patch:  biased_sum(20, 12) = %lld\n", (long long)after);

    brass_jit_destroy(jit);
    brass_module_destroy(mod);
    brass_context_destroy(ctx);
    return (before == 42 && after == 132) ? 0 : 1;
}
