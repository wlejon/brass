#include "test_framework.hpp"

#include <brass/cache/artifact_cache.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/loop_opt.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/parser.hpp>
#include <brass/mir/pass_catalog.hpp>
#include <brass/mir/pass_manager.hpp>
#include <brass/mir/pass_pipeline.hpp>
#include <brass/object/object_writer.hpp>
#include <brass/target/aot_linker.hpp>
#include <brass/target/elf_so_writer.hpp>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#include <unistd.h>
#endif

using namespace brass;

namespace {

std::filesystem::path make_temp_dir(std::string_view tag) {
    static std::atomic<uint64_t> seq{0};
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    auto dir = std::filesystem::temp_directory_path() /
               ("brass_fn_cache_" + std::string(tag) + "_" + std::to_string(stamp) + "_" +
                std::to_string(seq.fetch_add(1)));
    std::filesystem::create_directories(dir);
    return dir;
}

struct TempDirGuard {
    std::filesystem::path dir;
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

std::unique_ptr<Module> build_sample_module(int64_t add_const, bool with_debug, bool reverse_files = false) {
    auto mod = std::make_unique<Module>("fn_cache_mod");
    uint32_t f1 = 0, f2 = 0, scope_id = 0;
    if (with_debug) {
        if (reverse_files) {
            f2 = mod->debug_context().get_or_add_file("src/beta.js");
            f1 = mod->debug_context().get_or_add_file("src/alpha.js");
        } else {
            f1 = mod->debug_context().get_or_add_file("src/alpha.js");
            f2 = mod->debug_context().get_or_add_file("src/beta.js");
        }
        scope_id = mod->debug_context().record_inlined_scope("helper_inlined", DebugLoc(f1, 12, 4), 0);
    }

    auto make_arith = [&](std::string_view name, int64_t k) {
        Function* fn = mod->create_function(name, Type::i64(), {Type::i64()});
        Builder b(*mod);
        b.set_function(fn);
        BasicBlock* entry = b.append_block("entry");
        Value* x = b.add_block_param(entry, Type::i64());
        b.position_at_end(entry);
        if (with_debug) b.set_current_loc(DebugLoc(f2, 42, 2, scope_id));
        Value* c = b.build_iconst_i64(k);
        Value* s = b.build_add(x, c);
        b.build_ret(s);
    };

    make_arith("fn_a", add_const);
    make_arith("fn_b", add_const + 10);

    // Three structurally identical __wrapper_<X> functions calling distinct callees.
    for (const char* callee : {"fn_a", "fn_b", "fn_c"}) {
        if (std::string_view(callee) == "fn_c") make_arith("fn_c", add_const + 20);
        Function* w = mod->create_function(std::string("__wrapper_") + callee, Type::i64(), {Type::i64()});
        Builder b(*mod);
        b.set_function(w);
        BasicBlock* entry = b.append_block("entry");
        Value* x = b.add_block_param(entry, Type::i64());
        b.position_at_end(entry);
        Value* res = b.build_call(callee, Type::i64(), {x});
        b.build_ret(res);
    }
    return mod;
}

} // namespace

TEST_CASE("FunctionCache: cold miss, warm hit, wrapper template sharing, and ELF parity") {
    TempDirGuard tmp{make_temp_dir("parity")};
    cache::ArtifactCache fn_cache(tmp.dir, 64ULL * 1024 * 1024, /*shard_subdirs=*/true);

    PassPipelineOptions popts = production_pass_pipeline_options();
    popts.enable_inlining = false;
    Pipeline pipe = pass_pipeline(popts);

    auto compile_once = [&](const Module& mod, cache::ArtifactCache* cache_ptr,
                            bool post_ra, size_t threads = 0) -> object::ObjectFile {
        object::ModuleCompiler mc(Target::host());
        codegen::SchedOptions sched;
        sched.enable_post_ra = post_ra;
        mc.set_sched_options(sched);
        mc.set_enable_trace_layout(post_ra);
        mc.set_enable_cold_splitting(Target::host().is_x64() && !Target::host().is_windows() && post_ra);
        mc.set_mir_pipeline(&pipe, "prod-v1");
        mc.set_function_cache(cache_ptr);
        mc.set_threads(threads);
        return mc.compile(mod);
    };

    auto mod1 = build_sample_module(7, /*with_debug=*/true);
    object::ObjectFile uncached = compile_once(*mod1, nullptr, /*post_ra=*/true);

    // Cold single-threaded compile populates cache: 3 distinct arith functions
    // + 1 shared __wrapper_<X> template = 4 stores and 2 immediate template hits.
    object::ObjectFile cold_obj = compile_once(*mod1, &fn_cache, /*post_ra=*/true, /*threads=*/1);
    const auto st_cold = fn_cache.stats();
    REQUIRE(st_cold.stores == 4);
    REQUIRE(st_cold.hits == 2);

    // Warm compile into a fresh module with reversed file interning order.
    auto mod2 = build_sample_module(7, /*with_debug=*/true, /*reverse_files=*/true);
    object::ObjectFile warm_obj = compile_once(*mod2, &fn_cache, /*post_ra=*/true);
    const auto st_warm = fn_cache.stats();
    REQUIRE(st_warm.hits == st_cold.hits + 6);
    REQUIRE(st_warm.stores == st_cold.stores);

    // .text bytes must be byte-identical across uncached, cold, and warm builds.
    const auto* t_uncached = uncached.get_section(".text");
    const auto* t_cold = cold_obj.get_section(".text");
    const auto* t_warm = warm_obj.get_section(".text");
    REQUIRE(t_uncached != nullptr && t_cold != nullptr && t_warm != nullptr);
    REQUIRE(t_uncached->data == t_cold->data);
    REQUIRE(t_uncached->data == t_warm->data);

    // Debug tables & inlined scope must survive cache hit.
    REQUIRE(warm_obj.debug_context.file_count() >= 2);
    REQUIRE(warm_obj.debug_context.inlined_scope_count() >= 1);
    bool found_inlined_loc = false;
    for (const auto& dt : warm_obj.debug_tables) {
        if (dt.function_name() != "fn_a") continue;
        for (const auto& le : dt.line_entries()) {
            if (le.loc.inlined_at_id != 0) {
                const InlinedScope* sc = warm_obj.debug_context.get_inlined_scope(le.loc.inlined_at_id);
                if (sc && sc->callee_name == "helper_inlined") found_inlined_loc = true;
            }
        }
    }
    REQUIRE(found_inlined_loc);

    // Invalidation: changing an immediate or SchedOptions must miss.
    auto mod3 = build_sample_module(99, /*with_debug=*/true);
    object::ObjectFile mutated_obj = compile_once(*mod3, &fn_cache, /*post_ra=*/true);
    REQUIRE(fn_cache.stats().stores > st_warm.stores);
    const auto st_mut = fn_cache.stats();

    object::ObjectFile diff_cfg = compile_once(*mod2, &fn_cache, /*post_ra=*/false);
    REQUIRE(fn_cache.stats().stores > st_mut.stores);

#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
    // Emit ELF .so via move-overload and execute both direct and wrapper entries.
    const std::filesystem::path so_path = tmp.dir / "warm_test.so";
    target::LinkerOptions lopts;
    lopts.module_name = "warm_test.so";
    lopts.soname = "warm_test.so";
    lopts.export_all_functions = true;
    std::string link_err;
    REQUIRE(target::AotLinker::link_to_file(std::move(warm_obj), so_path.string(), lopts, &link_err));

    void* handle = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    REQUIRE(handle != nullptr);
    using Fn = int64_t (*)(int64_t);
    auto wa = reinterpret_cast<Fn>(dlsym(handle, "__wrapper_fn_a"));
    auto wb = reinterpret_cast<Fn>(dlsym(handle, "__wrapper_fn_b"));
    auto wc = reinterpret_cast<Fn>(dlsym(handle, "__wrapper_fn_c"));
    REQUIRE(wa != nullptr && wb != nullptr && wc != nullptr);
    REQUIRE(wa(5) == 12);
    REQUIRE(wb(5) == 22);
    REQUIRE(wc(5) == 32);
    dlclose(handle);
#endif
}

// A parallel loop's kernel is compiled after the function it was cut from. Called
// off between the two, the function was stored without it, and every build that
// found it there named a kernel that nobody had.
TEST_CASE("FunctionCache: a compile that is called off stores no function without its kernel") {
    DiagnosticReporter diag;
    auto mod = parse_module(R"(
func @fill(%a: ptr, %n: i64) -> i64 {
entry:
  %zero = iconst.i64 0
  %one = iconst.i64 1
  br hdr(%zero)

hdr(%i: i64):
  %c = slt.i64 %i, %n
  br_if %c, body, done

body:
  store_indexed.i64 %a, %i, 8, %i
  %i2 = add.i64 %i, %one
  br hdr(%i2)

done:
  ret %n
}
)", &diag);
    REQUIRE(mod != nullptr);
    LoopOptOptions lo;
    lo.enable_parallel_loops = true;
    lo.parallel_threshold = 1;
    const Pipeline pipe = loop_pipeline(lo);
    const auto compile = [&](cache::ArtifactCache& cache, const std::atomic<bool>* cancel) {
        object::ModuleCompiler mc(Target::host());
        mc.set_mir_pipeline(&pipe, "test_par");
        mc.set_function_cache(&cache);
        mc.set_threads(1);
        if (cancel) mc.set_cancel_flag(cancel);
        return mc.compile(*mod);
    };
    const auto has_kernel = [](const object::ObjectFile& obj) {
        for (const auto& sym : obj.symbols) {
            if (sym.name.find("fill_par_k_") != std::string::npos && sym.section_index >= 0) return true;
        }
        return false;
    };
    using Clock = std::chrono::steady_clock;
    TempDirGuard tmp{make_temp_dir("called_off")};
    auto took = Clock::duration::max();
    for (int i = 0; i < 5; ++i) {
        cache::ArtifactCache cache(tmp.dir / ("whole" + std::to_string(i)), 64ULL << 20, true);
        const auto start = Clock::now();
        REQUIRE(has_kernel(compile(cache, nullptr)));
        took = std::min(took, Clock::now() - start);
    }
    constexpr int kTimes = 300;
    for (int i = 0; i < kTimes; ++i) {
        cache::ArtifactCache cache(tmp.dir / std::to_string(i), 64ULL << 20, true);
        std::atomic<bool> cancel{false};
        const auto when = Clock::now() + took * i / kTimes;
        std::thread stop([&] {
            while (Clock::now() < when) {}
            cancel.store(true);
        });
        (void)compile(cache, &cancel);
        stop.join();
        REQUIRE(has_kernel(compile(cache, nullptr)));
    }
}

TEST_CASE("FunctionCache: exception scopes survive cache hit") {
    TempDirGuard tmp{make_temp_dir("eh")};
    cache::ArtifactCache fn_cache(tmp.dir, 16ULL * 1024 * 1024, /*shard_subdirs=*/true);

    auto make_eh_mod = [] {
        auto mod = std::make_unique<Module>("eh_cache_mod");
        mod->add_external_symbol("may_throw");
        Function* fn = mod->create_function("try_fn", Type::i64(), {Type::i64()});
        Builder b(*mod);
        b.set_function(fn);
        BasicBlock* entry = b.append_block("entry");
        BasicBlock* norm = b.append_block("norm");
        BasicBlock* unw = b.append_block("unw");
        Value* x = b.add_block_param(entry, Type::i64());
        Value* ok_v = b.add_block_param(norm, Type::i64());
        b.position_at_end(entry);
        b.build_invoke("may_throw", Type::i64(), {x}, norm, unw);
        b.position_at_end(norm);
        b.build_ret(ok_v);
        b.position_at_end(unw);
        Value* ex = b.build_landing_pad(Type::i64());
        b.build_ret(ex);
        return mod;
    };

    auto m1 = make_eh_mod();
    object::ModuleCompiler mc(Target::host());
    mc.set_function_cache(&fn_cache);
    object::ObjectFile o1 = mc.compile(*m1);
    REQUIRE(fn_cache.stats().stores == 1);

    auto m2 = make_eh_mod();
    object::ObjectFile o2 = mc.compile(*m2);
    REQUIRE(fn_cache.stats().hits == 1);
    REQUIRE(fn_cache.stats().stores == 1);
    const auto* et1 = o1.exception_tables.get_table("try_fn");
    const auto* et2 = o2.exception_tables.get_table("try_fn");
    REQUIRE(et1 != nullptr && et2 != nullptr);
    REQUIRE(et1->scopes().size() == et2->scopes().size());
    REQUIRE(!et2->scopes().empty());
    REQUIRE(et1->scopes()[0].begin_offset == et2->scopes()[0].begin_offset);
    REQUIRE(et1->scopes()[0].end_offset == et2->scopes()[0].end_offset);
    REQUIRE(et1->scopes()[0].landing_pad_offset == et2->scopes()[0].landing_pad_offset);
}

TEST_CASE("FunctionCache: cross-unit module-local symbol remapping hits and rewrites relocations") {
    TempDirGuard tmp{make_temp_dir("xmod")};
    cache::ArtifactCache fn_cache(tmp.dir, 16ULL * 1024 * 1024, /*shard_subdirs=*/true);

    auto make_unit = [](const char* unit_tag, const char* helper_name, const char* caller_name) {
        auto mod = std::make_unique<Module>(unit_tag);
        const std::string wb = std::string("__bronze_wb_stub_") + unit_tag;
        const std::string ic = std::string("__bronze_ic_table_") + unit_tag;
        const std::string str_sym = std::string("__bronze_str_") + unit_tag;
        mod->set_write_barrier_symbol(wb);
        mod->define_string_symbol(str_sym, "shared_lit");

        Function* helper = mod->create_function(helper_name, Type::i64(), {Type::i64()});
        {
            Builder b(*mod);
            b.set_function(helper);
            BasicBlock* e = b.append_block("entry");
            Value* x = b.add_block_param(e, Type::i64());
            b.position_at_end(e);
            b.build_ret(b.build_add(x, b.build_iconst_i64(1)));
        }

        Function* fn = mod->create_function(caller_name, Type::i64(), {Type::i64()});
        {
            Builder b(*mod);
            b.set_function(fn);
            BasicBlock* e = b.append_block("entry");
            Value* x = b.add_block_param(e, Type::i64());
            b.position_at_end(e);
            Value* tbl = b.build_func_addr(ic);
            Value* lit = b.build_func_addr(str_sym);
            Value* r = b.build_call(helper_name, Type::i64(), {x});
            Value* w = b.build_call(wb, Type::i64(), {tbl, lit});
            b.build_ret(b.build_add(r, w));
        }
        return mod;
    };

    auto m1 = make_unit("u1", "mod1.helper", "mod1.caller");
    object::ModuleCompiler mc(Target::host());
    mc.set_function_cache(&fn_cache);
    object::ObjectFile o1 = mc.compile(*m1);
    REQUIRE(fn_cache.stats().stores == 2);
    REQUIRE(fn_cache.stats().hits == 0);

    auto m2 = make_unit("u2", "mod99.helper", "mod99.caller");
    object::ObjectFile o2 = mc.compile(*m2);
    // Both helper and caller must hit across distinct module-local names & symbols!
    REQUIRE(fn_cache.stats().stores == 2);
    REQUIRE(fn_cache.stats().hits == 2);

    const auto* t1 = o1.get_section(".text");
    const auto* t2 = o2.get_section(".text");
    REQUIRE(t1 != nullptr && t2 != nullptr);
    REQUIRE(t1->data == t2->data);

    // Every relocation in m2 must reference u2 / mod99 names, never u1 / mod1.
    bool saw_helper = false, saw_wb = false, saw_ic = false, saw_str = false;
    for (const auto& rel : t2->relocations) {
        const auto& sym = rel.symbol_name;
        REQUIRE(sym.find("u1") == std::string::npos);
        REQUIRE(sym.find("mod1") == std::string::npos);
        if (sym.find("mod99.helper") != std::string::npos) saw_helper = true;
        if (sym.find("__bronze_wb_stub_u2") != std::string::npos) saw_wb = true;
        if (sym.find("__bronze_ic_table_u2") != std::string::npos) saw_ic = true;
        if (sym.find("__bronze_str_u2") != std::string::npos) saw_str = true;
    }
    REQUIRE(saw_helper);
    REQUIRE(saw_wb);
    REQUIRE(saw_ic);
    REQUIRE(saw_str);
}
