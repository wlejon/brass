#include "brass_c_api_internal.hpp"
#include <brass/gc/runtime_gc.hpp>
#include <brass/gc/stack_walker.hpp>
#include <brass/mir/coro_transform.hpp>

using namespace brass;

extern "C" {

BrassJitEngine brass_jit_create(BrassContext ctx) {
    try {
        auto* jit = new BrassJitEngine_T();
        jit->ctx = ctx;
        ctx_retain(ctx);
        return jit;
    } catch (const std::exception& e) {
        set_ctx_exception(ctx, "brass_jit_create", e);
        return nullptr;
    }
}

void brass_jit_destroy(BrassJitEngine jit) {
    if (!jit) return;
    BrassContext ctx = jit->ctx;
    delete jit;
    ctx_release(ctx);
}

BrassStatus brass_jit_register_symbol(BrassJitEngine jit, const char* name, void* address) {
    if (!jit || !name) return BRASS_ERR_INVALID_ARGUMENT;
    try {
        jit->external_symbols.emplace_back(name, address);
        return BRASS_OK;
    } catch (const std::exception& e) {
        set_ctx_exception(jit->ctx, "brass_jit_register_symbol", e);
        return BRASS_ERR_GENERIC;
    }
}

BrassCompiledModule brass_jit_compile_module(BrassJitEngine jit, BrassModule mod) {
    return brass_jit_compile_module_with_options(jit, mod, nullptr);
}

BrassCompiledModule brass_jit_compile_module_with_options(
    BrassJitEngine jit, BrassModule mod, const BrassOptions* opts) {
    if (!jit || !mod || !mod->mod) {
        if (jit) set_ctx_error(jit->ctx, "brass_jit_compile_module: null or destroyed module");
        return nullptr;
    }
    try {
        if (opts && opts->enable_optimizations) {
            if (brass_module_optimize(mod, opts) != BRASS_OK) {
                if (jit->ctx != mod->ctx && mod->ctx && !mod->ctx->last_error.empty()) {
                    set_ctx_error(jit->ctx, mod->ctx->last_error);
                }
                return nullptr;
            }
        }

        // Lower any unlowered coroutine bodies before collecting function names
        // and compiling, matching HostEngine::compile.
        lower_coroutines(*mod->mod);

        // Function symbols are unique across the live modules of one engine:
        // a second definition (including compiling the same module again
        // while its first compilation is alive) is an error, not a shadow.
        std::vector<std::string> names;
        for (auto* fn : mod->mod->functions()) {
            if (!fn || fn->block_count() == 0) continue;
            std::string name(fn->name());
            for (const auto& live : jit->compiled_modules) {
                if (!live->engine) continue;
                for (const auto& other : live->function_names) {
                    if (other == name) {
                        set_ctx_error(jit->ctx, "brass_jit_compile_module: function '" + name +
                            "' of module '" + std::string(mod->mod->name()) +
                            "' is already defined by compiled module '" + live->module_name +
                            "' in this JIT engine");
                        return nullptr;
                    }
                }
            }
            names.push_back(std::move(name));
        }

        for (auto* fn : mod->mod->functions()) {
            if (fn) fn->rebuild_cfg_predecessors();
        }

        auto engine = std::make_unique<codegen::JitExecutionEngine>(Target::host());
        engine->register_external_symbol("brass_gc_safepoint", reinterpret_cast<void*>(&brass_gc_safepoint));
        engine->register_external_symbol("brass_gc_alloc", reinterpret_cast<void*>(&brass_gc_alloc));
        engine->register_external_symbol("brass_gc_collect", reinterpret_cast<void*>(&brass_gc_collect));
        runtime::install_host_symbols(*engine);
        for (const auto& [sym, addr] : jit->external_symbols) {
            engine->register_external_symbol(sym, addr);
        }
        bool ok = engine->compile_and_load(*mod->mod);
        if (!ok) {
            set_ctx_error(jit->ctx, "JIT compilation and loading failed");
            return nullptr;
        }

        auto cmod = std::make_unique<BrassCompiledModule_T>();
        cmod->ctx = jit->ctx;
        cmod->module_name = std::string(mod->mod->name());
        cmod->jit = jit;
        cmod->engine = std::move(engine);
        cmod->function_names = std::move(names);
        BrassCompiledModule ptr = cmod.get();
        jit->compiled_modules.push_back(std::move(cmod));
        return ptr;
    } catch (const std::exception& e) {
        set_ctx_exception(jit->ctx, "brass_jit_compile_module", e);
        return nullptr;
    }
}

void* brass_jit_get_function_address(BrassJitEngine jit, const char* name) {
    if (!jit || !name) return nullptr;
    try {
        for (const auto& cmod : jit->compiled_modules) {
            if (!cmod->engine) continue;
            for (const auto& fn_name : cmod->function_names) {
                if (fn_name == name) return cmod->engine->get_symbol_address(name);
            }
        }
        return nullptr;
    } catch (...) {
        return nullptr;
    }
}

void brass_compiled_module_destroy(BrassCompiledModule mod) {
    // The handle itself stays owned by its JIT engine (freed with it), so a
    // later lookup through it is a reported error rather than a dangling read.
    if (!mod) return;
    mod->engine.reset();
    mod->function_names.clear();
}

void* brass_compiled_module_get_symbol(BrassCompiledModule mod, const char* name) {
    if (!mod || !name) return nullptr;
    if (!mod->engine) {
        set_ctx_error(mod->ctx, "brass_compiled_module_get_symbol: compiled module '" +
            mod->module_name + "' has been destroyed");
        return nullptr;
    }
    try {
        return mod->engine->get_symbol_address(name);
    } catch (...) {
        return nullptr;
    }
}

BrassStatus brass_jit_patch_const32(BrassCompiledModule mod, const char* site_name, int32_t new_val) {
    if (!mod || !site_name) return BRASS_ERR_INVALID_ARGUMENT;
    if (!mod->engine) {
        set_ctx_error(mod->ctx, "brass_jit_patch_const32: compiled module has been destroyed");
        return BRASS_ERR_INVALID_ARGUMENT;
    }
    try {
        if (!mod->engine->patch_const32(site_name, new_val)) {
            set_ctx_error(mod->ctx, std::string("brass_jit_patch_const32: failed to patch site '") + site_name + "'");
            return BRASS_ERR_NOT_FOUND;
        }
        return BRASS_OK;
    } catch (const std::exception& e) {
        set_ctx_exception(mod->ctx, "brass_jit_patch_const32", e);
        return BRASS_ERR_GENERIC;
    }
}

BrassStatus brass_jit_patch_const64(BrassCompiledModule mod, const char* site_name, int64_t new_val) {
    if (!mod || !site_name) return BRASS_ERR_INVALID_ARGUMENT;
    if (!mod->engine) {
        set_ctx_error(mod->ctx, "brass_jit_patch_const64: compiled module has been destroyed");
        return BRASS_ERR_INVALID_ARGUMENT;
    }
    try {
        if (!mod->engine->patch_const64(site_name, new_val)) {
            set_ctx_error(mod->ctx, std::string("brass_jit_patch_const64: failed to patch site '") + site_name + "'");
            return BRASS_ERR_NOT_FOUND;
        }
        return BRASS_OK;
    } catch (const std::exception& e) {
        set_ctx_exception(mod->ctx, "brass_jit_patch_const64", e);
        return BRASS_ERR_GENERIC;
    }
}

BrassStatus brass_jit_patch_call(BrassCompiledModule mod, const char* site_name, const void* new_target) {
    if (!mod || !site_name || !new_target) return BRASS_ERR_INVALID_ARGUMENT;
    if (!mod->engine) {
        set_ctx_error(mod->ctx, "brass_jit_patch_call: compiled module has been destroyed");
        return BRASS_ERR_INVALID_ARGUMENT;
    }
    try {
        if (!mod->engine->patch_call(site_name, new_target)) {
            set_ctx_error(mod->ctx, std::string("brass_jit_patch_call: failed to patch site '") + site_name + "'");
            return BRASS_ERR_NOT_FOUND;
        }
        return BRASS_OK;
    } catch (const std::exception& e) {
        set_ctx_exception(mod->ctx, "brass_jit_patch_call", e);
        return BRASS_ERR_GENERIC;
    }
}

BrassStatus brass_jit_patch_call_target(BrassCompiledModule mod, const char* site_name, const char* new_target_fn) {
    if (!mod || !site_name || !new_target_fn) return BRASS_ERR_INVALID_ARGUMENT;
    if (!mod->engine) {
        set_ctx_error(mod->ctx, "brass_jit_patch_call_target: compiled module has been destroyed");
        return BRASS_ERR_INVALID_ARGUMENT;
    }
    try {
        void* addr = mod->engine->get_symbol_address(new_target_fn);
        if (!addr && mod->jit) {
            addr = brass_jit_get_function_address(mod->jit, new_target_fn);
        }
        if (!addr) {
            set_ctx_error(mod->ctx, std::string("brass_jit_patch_call_target: target symbol '") +
                new_target_fn + "' not found");
            return BRASS_ERR_NOT_FOUND;
        }
        if (!mod->engine->patch_call(site_name, addr)) {
            set_ctx_error(mod->ctx, std::string("brass_jit_patch_call_target: failed to patch site '") +
                site_name + "'");
            return BRASS_ERR_NOT_FOUND;
        }
        return BRASS_OK;
    } catch (const std::exception& e) {
        set_ctx_exception(mod->ctx, "brass_jit_patch_call_target", e);
        return BRASS_ERR_GENERIC;
    }
}

size_t brass_jit_walk_stack(
    BrassCompiledModule mod, uintptr_t rbp, uintptr_t return_ip,
    BrassRootVisitorFn visitor, void* user_data) {
    if (!mod || !mod->engine || !visitor) return 0;
    try {
        return brass_stack_walk(rbp, return_ip, mod->engine->stack_maps(), visitor, user_data);
    } catch (...) {
        return 0;
    }
}

} /* extern "C" */
