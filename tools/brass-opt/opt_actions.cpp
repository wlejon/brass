#include "opt_actions.hpp"
#include "native_fault.hpp"
#include <brass/brass.hpp>
#include <brass/codegen/jit_exec.hpp>
#include <brass/codegen/baseline_jit.hpp>
#include <brass/runtime/multi_tier_pipeline.hpp>
#include <brass/interpreter/interpreter.hpp>
#include <brass/object/coff_writer.hpp>
#include <brass/object/elf_writer.hpp>
#include <brass/object/macho_writer.hpp>
#include <brass/object/object_writer.hpp>
#include <brass/target/aot_linker.hpp>
#include <brass/runtime/tiering.hpp>
#include <brass/runtime/background_compiler.hpp>
#include <brass/runtime/code_installer.hpp>
#include <brass/runtime/osr_coordinator.hpp>
#include <brass/runtime/compile_pool.hpp>
#include <brass/vm/fast_interpreter.hpp>
#include <brass/pgo/instrument.hpp>
#include <brass/runtime/parallel_runtime.hpp>
#include <brass/gc/heap.hpp>
#include <brass/gc/runtime_gc.hpp>
#include <brass/gc/stack_map.hpp>
#include <iostream>
#include <fstream>

namespace brass {

namespace {

// The C entry point by its exact type: a using-directive for brass::codegen
// in scope makes its inline overload of the same name visible to `::` lookup
// too, and `&::brass_parallel_for` alone is then ambiguous.
using ParallelForFn = void (*)(uint64_t, uint64_t, runtime::ParallelKernelFn, void*, runtime::ReductionKind, void*);
void* parallel_for_address() { return reinterpret_cast<void*>(static_cast<ParallelForFn>(&::brass_parallel_for)); }

bool write_binary_file(const std::string& path, const std::vector<uint8_t>& bytes) {
    std::ofstream file(path, std::ios::out | std::ios::binary);
    if (!file.is_open()) {
        return false;
    }
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return true;
}

RuntimeValue parse_arg_for_type(Type type, const std::string& arg_str) {
    switch (type.kind()) {
        case TypeKind::I32:
            return RuntimeValue::from_i32(static_cast<int32_t>(std::stol(arg_str, nullptr, 0)));
        case TypeKind::I64:
            return RuntimeValue::from_i64(std::stoll(arg_str, nullptr, 0));
        case TypeKind::F32:
            return RuntimeValue::from_f32(std::stof(arg_str));
        case TypeKind::F64:
            return RuntimeValue::from_f64(std::stod(arg_str));
        case TypeKind::Ptr:
            return RuntimeValue::from_ptr(static_cast<uintptr_t>(std::stoull(arg_str, nullptr, 0)));
        case TypeKind::GCRef:
            return RuntimeValue::from_gcref(static_cast<uintptr_t>(std::stoull(arg_str, nullptr, 0)));
        case TypeKind::Tagged:
            return RuntimeValue::from_tagged(std::stoull(arg_str, nullptr, 0));
        case TypeKind::Void:
            return RuntimeValue::from_void();
        default:
            break;
    }
    return RuntimeValue::from_i64(std::stoll(arg_str, nullptr, 0));
}

// Native runs allocate through brass_gc_alloc, which needs the thread's heap
// and the running code's stack maps. Installs both for the lifetime of the
// guard; --gc-stress collects on every allocation.
class NativeGcScope {
public:
    NativeGcScope(bool stress, const ModuleStackMap* maps)
        : heap_scope_(heap_), prev_maps_(brass_get_active_stack_maps()) {
        if (stress) heap_.set_stress(gc::StressMode::Alternate);
        brass_set_active_stack_maps(maps);
    }
    ~NativeGcScope() { brass_set_active_stack_maps(prev_maps_); }
    NativeGcScope(const NativeGcScope&) = delete;
    NativeGcScope& operator=(const NativeGcScope&) = delete;

private:
    gc::Heap heap_;
    gc::HeapScope heap_scope_;
    const ModuleStackMap* prev_maps_;
};

// A module parsed from a .mir file registers no source file of its own; name
// the input as the source so object debug info attributes code to it.
void register_debug_source(object::ObjectFile& obj, const std::string& input_file) {
    if (obj.debug_context.file_count() > 0) return;
    obj.debug_context.get_or_add_file(input_file == "-" || input_file.empty() ? "<stdin>" : input_file);
}

// --enable-osr: the function runs in a program of its own whose pipeline
// keeps it interpreted, with OSR after `osr_threshold` backedges. A first
// run asks for the OSR code of the loops it runs hot; once that code is
// compiled, the run whose result is printed enters it mid-loop.
bool run_with_osr(const Function& fn, const std::vector<RuntimeValue>& args, const RunFunctionOptions& opts) {
    runtime::FunctionDispatchTable program;
    runtime::TieringConfig cfg;
    cfg.invocation_tier1_threshold = UINT32_MAX;
    cfg.invocation_tier2_threshold = UINT32_MAX;
    cfg.enable_background_compile = false;
    cfg.set_use_fast_interpreter(true);
    program.pipeline().initialize(cfg);
    program.osr().set_enabled(true);
    program.osr().set_threshold(opts.osr_threshold);
    FastInterpreter interp;
    interp.set_dispatch_table(&program);
    try {
        RuntimeValue result;
        const char* fault = call_catching_arith_faults([&] { result = interp.run(fn, args); });
        if (!fault) {
            runtime::CompilePool::shared().wait_owner(&program.osr());
            fault = call_catching_arith_faults([&] { result = interp.run(fn, args); });
        }
        if (fault) {
            std::cerr << "Runtime error during execution: " << fault << "\n";
            return false;
        }
        if (!fn.return_type().is_void()) {
            std::cout << result << "\n";
        }
        if (opts.dump_tiering_stats) {
            program.tiering().dump_stats(std::cout);
            std::cout << "OSR migrations: " << program.osr().total_osr_migrations() << "\n";
        }
    } catch (const std::exception& ex) {
        std::cerr << "Runtime error during execution: " << ex.what() << "\n";
        return false;
    }
    return true;
}

} // namespace

bool execute_compile_object(const Module& mod, const CompileObjectOptions& opts) {
    Target target = Target::host();
    if (opts.obj_format == "coff") {
        target = Target::x64_windows();
    } else if (opts.obj_format == "elf") {
        target = Target::x64_linux();
    } else if (opts.obj_format == "macho") {
        target = Target::x64_macos();
    } else if (!opts.obj_format.empty()) {
        std::cerr << "Error: unknown object format '" << opts.obj_format << "'\n";
        return false;
    }

    codegen::SchedOptions sched_opts;
    sched_opts.enable_pre_ra = opts.enable_schedule_insns;
    sched_opts.enable_post_ra = opts.enable_schedule_insns;
    sched_opts.enable_software_pipelining = opts.enable_software_pipeline;
    sched_opts.enable_lir_superopt = opts.enable_lir_superopt;

    object::ModuleCompiler compiler(target);
    compiler.set_sched_options(sched_opts);
    compiler.set_enable_trace_layout(opts.enable_trace_layout);
    compiler.set_x64_avx(opts.x64_avx);
    if (opts.dump_lir) {
        codegen::FunctionDumpOptions dopts;
        dopts.fn_filter = opts.fn_filter;
        dopts.dump_mir = true;
        dopts.dump_lir_isel = true;
        dopts.dump_lir_ra = true;
        dopts.dump_lir_final = true;
        dopts.dump_asm_hex = true;
        compiler.set_dump_options(std::move(dopts));
    }

    auto obj = compiler.compile(mod);
    if (!obj.dump_output.empty()) {
        std::cerr << obj.dump_output << "\n";
    }
    if (opts.codegen_stats) {
        std::cerr << codegen::format_codegen_stats_report(obj) << "\n";
    }
    register_debug_source(obj, opts.input_file);
    std::vector<uint8_t> binary_data;
    const char* format_name = "ELF64";
    if (target.is_windows()) {
        binary_data = object::emit_coff_object(obj);
        format_name = "COFF";
    } else if (target.is_macos()) {
        binary_data = object::emit_macho_object(obj);
        format_name = "Mach-O";
    } else {
        binary_data = object::emit_elf_object(obj);
    }

    std::string out_file = opts.output_file;
    if (out_file.empty()) {
        if (opts.input_file != "-") {
            size_t dot_pos = opts.input_file.find_last_of('.');
            std::string base = (dot_pos != std::string::npos) ? opts.input_file.substr(0, dot_pos) : opts.input_file;
            out_file = base + (target.is_windows() ? ".obj" : ".o");
        } else {
            out_file = target.is_windows() ? "out.obj" : "out.o";
        }
    }

    if (!write_binary_file(out_file, binary_data)) {
        std::cerr << "Error: Could not write object file to '" << out_file << "'\n";
        return false;
    }

    std::cout << "Successfully emitted object file '" << out_file << "' ("
              << binary_data.size() << " bytes, " << format_name << ")\n";
    return true;
}

bool execute_emit_shared(const Module& mod, const EmitSharedOptions& opts) {
    Target target = Target::host();
    target::OutputFormat fmt = target::OutputFormat::Auto;
    if (opts.obj_format == "coff") {
        target = Target::x64_windows();
        fmt = target::OutputFormat::WindowsPeDll;
    } else if (opts.obj_format == "elf") {
        target = Target::x64_linux();
        fmt = target::OutputFormat::LinuxElfSo;
    } else if (!opts.obj_format.empty()) {
        std::cerr << "Error: --emit-shared does not support --format '" << opts.obj_format
                  << "' (supported: coff, elf)\n";
        return false;
    }

    std::string final_output = opts.shared_output_file.empty() ? opts.output_file : opts.shared_output_file;
    if (final_output.empty()) {
        if (opts.input_file != "-") {
            size_t dot_pos = opts.input_file.find_last_of('.');
            std::string base = (dot_pos != std::string::npos) ? opts.input_file.substr(0, dot_pos) : opts.input_file;
            final_output = base + (target.is_windows() ? ".dll" : ".so");
        } else {
            final_output = target.is_windows() ? "out.dll" : "out.so";
        }
    }

    target::LinkerOptions link_opts;
    link_opts.format = fmt;
    link_opts.export_all_functions = true;

    object::ObjectFile obj = object::compile_module_to_object(mod, target);
    register_debug_source(obj, opts.input_file);
    std::string link_error;
    if (!target::AotLinker::link_to_file(obj, final_output, link_opts, &link_error)) {
        std::cerr << "Error: Could not link shared library to '" << final_output << "': "
                  << (link_error.empty() ? "unknown linker error" : link_error) << "\n";
        return false;
    }

    std::cout << "Successfully emitted shared library '" << final_output << "' ("
              << (target.is_windows() ? "PE32+ DLL" : "ELF64 SO") << ")\n";
    return true;
}

bool execute_run_function(Module& mod, const RunFunctionOptions& opts) {
    const Function* fn = mod.get_function(opts.run_fn);
    if (!fn) {
        std::cerr << "Error: Function '" << opts.run_fn << "' not found in module '" << mod.name() << "'\n";
        return false;
    }

    std::vector<RuntimeValue> run_args;
    for (size_t i = 0; i < fn->param_count(); ++i) {
        if (i < opts.run_arg_strings.size()) {
            try {
                run_args.push_back(parse_arg_for_type(fn->param_type(i), opts.run_arg_strings[i]));
            } catch (const std::exception& ex) {
                std::cerr << "Error: Could not parse argument " << i << " ('" << opts.run_arg_strings[i]
                          << "') for parameter type " << fn->param_type(i) << ": " << ex.what() << "\n";
                return false;
            }
        } else {
            run_args.push_back(RuntimeValue::from_i64(0));
        }
    }

    if (opts.use_baseline_jit) {
        codegen::BaselineJitCompiler baseline(Target::host());
        baseline.register_external_symbol("brass_pgo_inc", reinterpret_cast<void*>(&brass_pgo_inc));
        baseline.register_external_symbol("brass_parallel_for", parallel_for_address());
        baseline.register_external_symbol("brass_set_parallel_workers", reinterpret_cast<void*>(&brass_set_parallel_workers));
        baseline.register_external_symbol("brass_get_parallel_workers", reinterpret_cast<void*>(&brass_get_parallel_workers));
        baseline.register_external_symbol("brass_parallel_reduce_i64", reinterpret_cast<void*>(&brass_parallel_reduce_i64));
        baseline.register_external_symbol("brass_parallel_reduce_f64", reinterpret_cast<void*>(&brass_parallel_reduce_f64));
        baseline.register_external_symbol("brass_parallel_alloc_context", reinterpret_cast<void*>(&brass_parallel_alloc_context));
        baseline.register_external_symbol("brass_parallel_free_context", reinterpret_cast<void*>(&brass_parallel_free_context));

        ModuleStackMap baseline_maps;
        try {
            for (const auto& compiled : baseline.compile_module(mod)) {
                baseline_maps.add_function(compiled.stack_map());
            }
        } catch (const std::exception& ex) {
            std::cerr << "Baseline JIT Error: " << ex.what() << "\n";
            return false;
        }
        auto* handle = runtime::FunctionDispatchTable::instance().find(opts.run_fn);
        if (!handle || !handle->has_native_entry()) {
            std::cerr << "Error: Baseline JIT compilation failed for '" << opts.run_fn << "'\n";
            return false;
        }

        try {
            NativeGcScope gc_scope(opts.gc_stress, &baseline_maps);
            RuntimeValue result;
            if (const char* fault = call_catching_arith_faults([&] { result = handle->call_native(run_args); })) {
                std::cerr << "Baseline JIT Execution error: " << fault << "\n";
                return false;
            }
            if (!fn->return_type().is_void()) {
                std::cout << result << "\n";
            }
            if (opts.dump_tiering_stats) {
                runtime::TieringRegistry::instance().dump_stats(std::cout);
            }
        } catch (const std::exception& ex) {
            std::cerr << "Baseline JIT Execution error: " << ex.what() << "\n";
            return false;
        }
        return true;
    }

    if (opts.use_jit) {
        codegen::JitExecutionEngine jit(Target::host());
        codegen::SchedOptions sched_opts;
        sched_opts.enable_pre_ra = opts.enable_schedule_insns;
        sched_opts.enable_post_ra = opts.enable_schedule_insns;
        sched_opts.enable_software_pipelining = opts.enable_software_pipeline;
        jit.set_sched_options(sched_opts);
        jit.register_external_symbol("brass_pgo_inc", reinterpret_cast<void*>(&brass_pgo_inc));
        jit.register_external_symbol("brass_parallel_for", parallel_for_address());
        jit.register_external_symbol("brass_set_parallel_workers", reinterpret_cast<void*>(&brass_set_parallel_workers));
        jit.register_external_symbol("brass_get_parallel_workers", reinterpret_cast<void*>(&brass_get_parallel_workers));
        jit.register_external_symbol("brass_parallel_reduce_i64", reinterpret_cast<void*>(&brass_parallel_reduce_i64));
        jit.register_external_symbol("brass_parallel_reduce_f64", reinterpret_cast<void*>(&brass_parallel_reduce_f64));
        jit.register_external_symbol("brass_parallel_alloc_context", reinterpret_cast<void*>(&brass_parallel_alloc_context));
        jit.register_external_symbol("brass_parallel_free_context", reinterpret_cast<void*>(&brass_parallel_free_context));
        try {
            if (!jit.compile_and_load(mod)) {
                std::cerr << "Error: JIT compilation/loading failed for module '" << mod.name() << "'\n";
                return false;
            }
        } catch (const std::exception& ex) {
            std::cerr << "Error: JIT compilation failed: " << ex.what() << "\n";
            return false;
        }

        try {
            NativeGcScope gc_scope(opts.gc_stress, &jit.stack_maps());
            RuntimeValue result;
            if (const char* fault = call_catching_arith_faults([&] { result = jit.invoke(opts.run_fn, run_args); })) {
                std::cerr << "JIT Execution error: " << fault << "\n";
                return false;
            }
            if (!fn->return_type().is_void()) {
                std::cout << result << "\n";
            }
        } catch (const std::exception& ex) {
            std::cerr << "JIT Execution error: " << ex.what() << "\n";
            return false;
        }
        return true;
    }

    if (opts.enable_osr) return run_with_osr(*fn, run_args, opts);

    Interpreter interp;
    interp.register_external_function("brass_pgo_inc", [](Interpreter&, const std::vector<RuntimeValue>& args) {
        if (!args.empty()) {
            uint32_t idx = args[0].is_i32() ? args[0].as_u32() : static_cast<uint32_t>(args[0].as_u64());
            brass_pgo_inc(idx);
        }
        return RuntimeValue::from_void();
    });
    if (opts.gc_stress) {
        interp.heap().set_stress(gc::StressMode::Alternate);
    }
    if (opts.enable_background_compile) {
        runtime::TieringRegistry::instance().set_background_compile_enabled(true);
        // The pool the default program's background compiler runs on.
        runtime::CompilePool::shared().start(opts.jit_threads);
    }

    try {
        // Tier-up can run JIT code on this thread.
        RuntimeValue result;
        if (const char* fault = call_catching_arith_faults([&] { result = interp.run(mod, opts.run_fn, run_args); })) {
            std::cerr << "Runtime error during execution: " << fault << "\n";
            return false;
        }
        if (!fn->return_type().is_void()) {
            std::cout << result << "\n";
        }
        if (opts.enable_background_compile) {
            runtime::BackgroundCompiler::instance().wait_idle();
        }
        if (opts.dump_tiering_stats) {
            runtime::TieringRegistry::instance().dump_stats(std::cout);
        }
        if (opts.dump_jit_thread_stats) {
            runtime::BackgroundCompiler::instance().dump_stats(std::cout);
        }
    } catch (const std::exception& ex) {
        std::cerr << "Runtime error during execution: " << ex.what() << "\n";
        return false;
    }

    return true;
}

bool execute_dump_debug_lines(Module& mod) {
    Target target = Target::host();
    codegen::SchedOptions sched_opts;
    auto obj = object::compile_module_to_object(mod, target, sched_opts);
    for (const auto& table : obj.debug_tables) {
        std::cout << "Function: " << table.function_name() << "\n";
        for (const auto& entry : table.line_entries()) {
            std::string fname = mod.debug_context().get_file(entry.loc.file_id);
            if (fname.empty()) fname = "source";
            std::cout << "  0x" << std::hex << entry.code_offset << std::dec << " -> "
                      << fname << ":" << entry.loc.line << ":" << entry.loc.column << "\n";
        }
    }
    return true;
}

bool execute_symbolize_offset(Module& mod, std::string_view symbolize_arg) {
    size_t comma = symbolize_arg.find(',');
    if (comma == std::string::npos) {
        std::cerr << "Error: Invalid --symbolize-offset format, expected <fn,offset>\n";
        return false;
    }
    std::string fn_name(symbolize_arg.substr(0, comma));
    uint32_t offset = static_cast<uint32_t>(std::stoul(std::string(symbolize_arg.substr(comma + 1)), nullptr, 0));

    Target target = Target::host();
    codegen::SchedOptions sched_opts;
    auto obj = object::compile_module_to_object(mod, target, sched_opts);
    Symbolicator symbolicator(mod.debug_context(), obj.debug_tables);
    StackTrace trace = symbolicator.symbolize_offset(fn_name, offset);
    std::cout << trace.format();
    return true;
}

bool execute_emit_source_map(Module& mod, const std::string& source_map_file) {
    Target target = Target::host();
    codegen::SchedOptions sched_opts;
    auto obj = object::compile_module_to_object(mod, target, sched_opts);
    SourceMap combined_sm(mod.name().empty() ? "output" : std::string(mod.name()));
    for (const auto& f_path : mod.debug_context().files()) {
        combined_sm.add_source(f_path);
    }
    for (const auto& table : obj.debug_tables) {
        for (const auto& entry : table.line_entries()) {
            combined_sm.add_mapping(entry.code_offset, entry.loc);
        }
    }
    std::string sm_err;
    if (!combined_sm.write_file(source_map_file, &sm_err)) {
        std::cerr << "Error writing source map: " << sm_err << "\n";
        return false;
    }
    std::cout << "Successfully emitted source map to '" << source_map_file << "'\n";
    return true;
}

} // namespace brass
