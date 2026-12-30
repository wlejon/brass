#include "function_codegen.hpp"

#include <brass/core/env.hpp>
#include <brass/core/phase_times.hpp>
#include <brass/codegen/block_layout.hpp>
#include <brass/codegen/codegen_stats.hpp>
#include <brass/codegen/instruction_scheduler.hpp>
#include <brass/codegen/linear_scan.hpp>
#include <brass/codegen/live_range.hpp>
#include <brass/codegen/peephole.hpp>
#include <brass/codegen/lir_verifier.hpp>
#include <brass/codegen/software_pipeline.hpp>
#include <brass/mir/interrupt_poll.hpp>
#include <brass/mir/loop_opt.hpp>
#include <brass/mir/printer.hpp>
#include <brass/mir/superopt.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/mir/tagged_alloc_lowering.hpp>
#include <brass/mir/write_barrier_lowering.hpp>
#include <brass/target/aarch64/aarch64_emit.hpp>
#include <brass/target/aarch64/aarch64_frame.hpp>
#include <brass/target/aarch64/aarch64_isel.hpp>
#include <brass/target/x64/x64_isel.hpp>
#include <brass/object/aarch64_reloc.hpp>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace brass::object::detail {

namespace {

// The x64 emitter aligns a loop's head to 32 bytes from the start of its
// function (EmitContext::compile), which holds in memory only where the
// function, and the section under it, start 32-byte aligned too.
constexpr uint32_t kX64FunctionAlignment = 32;
constexpr uint32_t kAArch64FunctionAlignment = 16;
constexpr size_t kMinColdSplitBytes = 128;

std::unique_ptr<EmittedFunction> try_split_x64_function(
    const Function& fn,
    const FunctionCodegenConfig& cfg,
    const codegen::CompilationResult& res,
    EmittedFunction& hot) {
    const size_t split_off = res.cold_split_offset;
    const size_t total = hot.code.size();
    if (split_off == 0 || split_off >= total || total - split_off < kMinColdSplitBytes) return nullptr;
    if (!hot.info.resume_table.entries().empty() || !hot.info.patch_sites.empty()) return nullptr;

    std::string cold_name = std::string(fn.name()) + ".cold";
    std::string hot_local_name = std::string(fn.name()) + ".hot";
    if (cfg.all_function_names &&
        (cfg.all_function_names->count(cold_name) || cfg.all_function_names->count(hot_local_name))) {
        return nullptr;
    }

    for (const auto& sc : hot.info.exception_table.scopes()) {
        if (!(sc.end_offset <= split_off || sc.begin_offset >= split_off)) return nullptr;
    }

    for (const auto& reg : hot.info.stack_adjust_regions) {
        if (!(reg.end <= split_off || reg.begin >= split_off)) return nullptr;
    }

    const auto& fixups = res.code_buffer.all_fixups();
    for (const x64::LabelFixup& f : fixups) {
        const x64::Label lbl{f.label_id};
        if (!res.code_buffer.is_bound(lbl)) continue;
        const size_t target_off = res.code_buffer.label_offset(lbl);
        if ((f.patch_offset < split_off) != (target_off < split_off) &&
            f.kind != x64::FixupKind::Rel32) {
            throw std::logic_error("x64 cold splitting: non-Rel32 branch or fixup crosses split boundary in '" +
                                   std::string(fn.name()) + "'");
        }
    }

    auto cold = std::make_unique<EmittedFunction>();
    cold->emitted = true;
    cold->alignment = 16;
    cold->symbol_binding = SymbolBinding::Local;
    cold->code.assign(hot.code.begin() + static_cast<std::ptrdiff_t>(split_off), hot.code.end());
    hot.code.resize(split_off);

    std::vector<ObjectRelocation> hot_relocs;
    hot_relocs.reserve(hot.relocations.size());
    for (ObjectRelocation& r : hot.relocations) {
        if (r.offset < split_off) {
            hot_relocs.push_back(std::move(r));
        } else {
            r.offset -= split_off;
            cold->relocations.push_back(std::move(r));
        }
    }
    hot.relocations = std::move(hot_relocs);

    bool has_cold_to_hot = false;
    for (const x64::LabelFixup& f : fixups) {
        const x64::Label lbl{f.label_id};
        if (!res.code_buffer.is_bound(lbl)) continue;
        const size_t target_off = res.code_buffer.label_offset(lbl);
        const bool src_hot = f.patch_offset < split_off;
        const bool dst_hot = target_off < split_off;
        if (src_hot == dst_hot) continue;
        if (src_hot) {
            std::memset(hot.code.data() + f.patch_offset, 0, 4);
            hot.relocations.push_back(ObjectRelocation{
                f.patch_offset, RelocKind::PCRel32, cold_name,
                static_cast<int64_t>(target_off - split_off) - 4, 0});
        } else {
            has_cold_to_hot = true;
            const size_t cold_off = f.patch_offset - split_off;
            std::memset(cold->code.data() + cold_off, 0, 4);
            cold->relocations.push_back(ObjectRelocation{
                cold_off, RelocKind::PCRel32, hot_local_name,
                static_cast<int64_t>(target_off) - 4, 0});
        }
    }

    std::vector<codegen::SafepointRecord> hot_sps;
    for (auto& sp : hot.info.safepoints) {
        if (sp.code_offset < split_off) {
            hot_sps.push_back(std::move(sp));
        } else {
            sp.code_offset -= split_off;
            cold->info.safepoints.push_back(std::move(sp));
        }
    }
    hot.info.safepoints = std::move(hot_sps);

    cold->info.stack_map.function_name = cold_name;
    cold->info.stack_map.slot_area_lo = hot.info.stack_map.slot_area_lo;
    cold->info.stack_map.slot_area_hi = hot.info.stack_map.slot_area_hi;
    std::vector<StackMapRecord> hot_recs;
    for (auto& rec : hot.info.stack_map.records) {
        if (rec.instruction_offset < split_off) {
            hot_recs.push_back(std::move(rec));
        } else {
            rec.instruction_offset -= static_cast<uint32_t>(split_off);
            cold->info.stack_map.records.push_back(std::move(rec));
        }
    }
    hot.info.stack_map.records = std::move(hot_recs);

    std::vector<DebugLineEntry> hot_lines, cold_lines;
    for (auto le : hot.debug_table.line_entries()) {
        if (le.code_offset < split_off) {
            hot_lines.push_back(le);
        } else {
            le.code_offset -= static_cast<uint32_t>(split_off);
            cold_lines.push_back(le);
        }
    }
    if (!hot_lines.empty() && (cold_lines.empty() || cold_lines.front().code_offset > 0)) {
        cold_lines.insert(cold_lines.begin(), DebugLineEntry{0, hot_lines.back().loc});
    }
    cold->debug_table.set_function_name(cold_name);
    cold->debug_table.set_prologue_size(0);
    cold->debug_table.set_decl_file(hot.debug_table.decl_file());
    cold->debug_table.set_decl_line(hot.debug_table.decl_line());
    cold->debug_table.set_line_entries(std::move(cold_lines));
    hot.debug_table.set_line_entries(std::move(hot_lines));

    runtime::FunctionExceptionTable hot_et(hot.info.name, 0, 0);
    hot_et.set_frame_size(hot.info.exception_table.frame_size());
    hot_et.set_saved_callee_gprs(hot.info.exception_table.saved_callee_gprs());
    runtime::FunctionExceptionTable cold_et(cold_name, 0, 0);
    cold_et.set_frame_size(hot.info.exception_table.frame_size());
    cold_et.set_saved_callee_gprs(hot.info.exception_table.saved_callee_gprs());
    const uint32_t s32 = static_cast<uint32_t>(split_off);
    std::unordered_map<uint32_t, uint32_t> hot_pad_tramp;
    std::unordered_map<uint32_t, uint32_t> cold_pad_tramp;
    auto emit_pad_trampoline = [](std::vector<uint8_t>& code, std::vector<ObjectRelocation>& relocs,
                                  const std::string& target_sym, int64_t target_off) -> uint32_t {
        const uint32_t off = static_cast<uint32_t>(code.size());
        code.insert(code.end(), {0xE9, 0x00, 0x00, 0x00, 0x00});
        relocs.push_back(ObjectRelocation{off + 1, RelocKind::PCRel32, target_sym, target_off - 4, 0});
        return off;
    };
    for (const auto& sc : hot.info.exception_table.scopes()) {
        if (sc.begin_offset < s32) {
            uint32_t lpad = sc.landing_pad_offset;
            if (lpad >= s32) {
                auto [it, inserted] = hot_pad_tramp.emplace(lpad, 0u);
                if (inserted) {
                    it->second = emit_pad_trampoline(hot.code, hot.relocations, cold_name,
                                                     static_cast<int64_t>(lpad - s32));
                }
                lpad = it->second;
            }
            hot_et.add_scope(sc.begin_offset, sc.end_offset, lpad);
        } else {
            uint32_t lpad = 0;
            if (sc.landing_pad_offset >= s32) {
                lpad = sc.landing_pad_offset - s32;
                if (lpad == 0) {
                    auto [it, inserted] = cold_pad_tramp.emplace(sc.landing_pad_offset, 0u);
                    if (inserted) {
                        it->second = emit_pad_trampoline(cold->code, cold->relocations, cold_name, 0);
                    }
                    lpad = it->second;
                }
            } else {
                has_cold_to_hot = true;
                auto [it, inserted] = cold_pad_tramp.emplace(sc.landing_pad_offset, 0u);
                if (inserted) {
                    it->second = emit_pad_trampoline(cold->code, cold->relocations, hot_local_name,
                                                     static_cast<int64_t>(sc.landing_pad_offset));
                }
                lpad = it->second;
            }
            cold_et.add_scope(sc.begin_offset - s32, sc.end_offset - s32, lpad);
        }
    }
    if (has_cold_to_hot) hot.local_alias_name = hot_local_name;

    const uint32_t hot_sz = static_cast<uint32_t>(hot.code.size());
    const uint32_t cold_sz = static_cast<uint32_t>(cold->code.size());
    hot_et.set_code_size(hot_sz);
    cold_et.set_code_size(cold_sz);
    hot.info.exception_table = std::move(hot_et);
    cold->info.exception_table = std::move(cold_et);

    std::vector<codegen::StackAdjustRegion> hot_adj;
    for (auto reg : hot.info.stack_adjust_regions) {
        if (reg.end <= s32) {
            hot_adj.push_back(reg);
        } else {
            reg.begin -= s32;
            reg.end -= s32;
            cold->info.stack_adjust_regions.push_back(reg);
        }
    }
    hot.info.stack_adjust_regions = std::move(hot_adj);

    hot.info.text_size = hot.code.size();
    hot.info.stack_map.code_size = hot_sz;
    hot.debug_table.set_code_size(hot_sz);
    cold->info.name = std::move(cold_name);
    cold->info.cold_parent = hot.info.name;
    cold->info.text_size = cold->code.size();
    cold->info.stack_map.code_size = cold_sz;
    cold->debug_table.set_code_size(cold_sz);
    cold->info.prologue_size = 0;
    cold->info.return_type = hot.info.return_type;
    cold->info.param_types = hot.info.param_types;
    cold->info.frame_info = hot.info.frame_info;
    cold->info.cc = cfg.cc;
    return cold;
}

// The calls of `lir` whose callee never reaches a GC point: one declared
// `pure` or `nocollect`, and the write barrier, which by its contract
// (runtime_gc.hpp) only marks a card. The allocator clears the frame's dead
// spill slots and callee-saved registers for a conservative scan only at the
// others: no collection, so no scan of this frame, runs inside these.
void mark_no_gc_calls(codegen::LirFunction& lir, const Module& mod) {
    for (auto& block : lir.blocks) {
        for (auto& inst : block->instructions) {
            if (!inst->is_call() || inst->callee_symbol.empty() || inst->is_patchable) continue;
            const std::string_view sym = inst->callee_symbol;
            inst->no_gc_point = sym == "brass_gc_write_barrier" ||
                                (!mod.write_barrier_symbol().empty() && sym == mod.write_barrier_symbol()) ||
                                mod.has_symbol_role(sym, SymbolRole::Pure) ||
                                mod.has_symbol_role(sym, SymbolRole::NoCollect);
        }
    }
}

const std::string& block_map_path() {
    static const std::string* const path = new std::string(env_value("BRASS_BLOCK_MAP"));
    return *path;
}

// Diagnostic: BRASS_BLOCK_MAP=<file> gets each emitted function's blocks as
// "function<TAB>offset<TAB>block name<TAB>cold", offsets from the function's
// start, in layout order — what maps a profile's hot or out-of-line address
// back to the IR that made it.
//
// Then each instruction as "function<TAB>i<TAB>offset<TAB>shuffle<TAB>opcode":
// LirInst::shuffle says which of them are data moves and what made them,
// which a profile joined to the code weighs by how often each runs.
std::string block_map_lines(std::string_view fn_name, const codegen::LirFunction& lir,
                            const std::unordered_map<uint32_t, size_t>& offsets,
                            const std::vector<std::pair<uint32_t, const codegen::LirInst*>>& inst_offsets) {
    std::string out;
    if (block_map_path().empty()) return out;
    for (const auto& b : lir.blocks) {
        if (!b) continue;
        auto it = offsets.find(b->id);
        if (it == offsets.end()) continue;
        out.append(fn_name).append("\t").append(std::to_string(it->second)).append("\t");
        out.append(b->name).append("\t").append(b->cold ? "1" : "0").append("\n");
    }
    for (const auto& [off, inst] : inst_offsets) {
        out.append(fn_name).append("\ti\t").append(std::to_string(off)).append("\t");
        out.append(std::to_string(inst->shuffle)).append("\t").append(codegen::to_string(inst->opcode)).append("\n");
    }
    return out;
}

// A private module for the copy of `fn` this compile rewrites.
std::unique_ptr<Module> private_module(const Module& mod) {
    auto m = std::make_unique<Module>(mod.name());
    m->set_allow_fp_reassociation(mod.allow_fp_reassociation());
    m->set_pinned_tls_register(mod.pinned_tls_register());
    m->set_precise_stack_roots(mod.precise_stack_roots());
    // Share `mod`'s external declarations, roles, and string data read-only
    // (`mod` outlives `m` for the duration of `compile_function`), avoiding
    // copying thousands of symbols per function.
    m->set_fallback_declarations(&mod);
    return m;
}

RelocKind object_kind(x64::RelocationKind k) {
    switch (k) {
        case x64::RelocationKind::PCRel32: return RelocKind::Plt32;
        case x64::RelocationKind::Abs64: return RelocKind::Abs64;
        case x64::RelocationKind::SecRel32: return RelocKind::SecRel32;
        case x64::RelocationKind::GotPCRel32: return RelocKind::GotPCRel32;
        case x64::RelocationKind::DataPCRel32: return RelocKind::PCRel32;
    }
    return RelocKind::Plt32;
}

RelocKind object_kind(aarch64::RelocationKind k) {
    switch (k) {
        case aarch64::RelocationKind::Call26:
        case aarch64::RelocationKind::Jump26: return RelocKind::Plt32;
        case aarch64::RelocationKind::Page21: return RelocKind::AdrPage21;
        case aarch64::RelocationKind::AddLo12: return RelocKind::AddLo12;
        case aarch64::RelocationKind::LdSt8Lo12: return RelocKind::LdSt8Lo12;
        case aarch64::RelocationKind::LdSt16Lo12: return RelocKind::LdSt16Lo12;
        case aarch64::RelocationKind::LdSt32Lo12: return RelocKind::LdSt32Lo12;
        case aarch64::RelocationKind::LdSt64Lo12: return RelocKind::LdSt64Lo12;
        case aarch64::RelocationKind::LdSt128Lo12: return RelocKind::LdSt128Lo12;
        case aarch64::RelocationKind::GotPage21: return RelocKind::GotPage21;
        case aarch64::RelocationKind::GotLo12: return RelocKind::GotLo12;
        case aarch64::RelocationKind::Abs64: return RelocKind::Abs64;
    }
    return RelocKind::Plt32;
}

// What both targets' compilation results carry, into `out`.
template <typename Result, typename CodeBuffer>
void take_result(EmittedFunction& out, const Function& fn, const codegen::LirFunction& lir, Result& res,
                 const CodeBuffer& code) {
    out.emitted = true;
    const auto bytes = code.span();
    out.code.assign(bytes.begin(), bytes.end());

    size_t prologue_sz = 0;
    if (!lir.blocks.empty()) {
        auto it = res.block_offsets.find(lir.blocks.front()->id);
        if (it != res.block_offsets.end()) prologue_sz = it->second;
    }

    CompiledFunctionInfo& cfi = out.info;
    cfi.name = std::string(fn.name());
    cfi.text_size = out.code.size();
    cfi.prologue_size = prologue_sz;
    cfi.return_type = fn.return_type();
    cfi.param_types = fn.param_types();
    cfi.frame_info = lir.frame;
    cfi.safepoints = std::move(res.safepoints);
    cfi.stack_map = std::move(res.stack_map);
    cfi.stack_map.code_size = static_cast<uint32_t>(out.code.size());
    cfi.resume_table = std::move(res.resume_table);
    cfi.exception_table = std::move(res.exception_table);
    cfi.patch_sites = std::move(res.patch_sites);

    out.debug_table = std::move(res.debug_table);
    out.debug_table.set_prologue_size(static_cast<uint32_t>(prologue_sz));

    for (const auto& r : code.relocations()) {
        ObjectRelocation obj_r;
        obj_r.offset = r.offset;
        obj_r.kind = object_kind(r.kind);
        obj_r.symbol_name = r.symbol_name;
        obj_r.addend = r.addend;
        out.relocations.push_back(std::move(obj_r));
    }
}

} // namespace

EmittedFunction compile_function(const Module& mod, const Function& fn, const FunctionCodegenConfig& config) {
    // A cold function (Function::is_cold) gets none of the optional work.
    FunctionCodegenConfig cold;
    if (fn.is_cold()) {
        cold = config;
        cold.mir_pipe = nullptr;
        cold.mir_pipeline_tag = {};
        cold.loop_pipes[0] = cold.loop_pipes[1] = nullptr;
        cold.sched.enable_post_ra = false;
        cold.sched.enable_software_pipelining = false;
        cold.sched.enable_lir_superopt = false;
        cold.enable_trace_layout = false;
        cold.enable_cold_splitting = false;
    }
    const FunctionCodegenConfig& cfg = fn.is_cold() ? cold : config;
    EmittedFunction out;
    const auto cancelled = [&] { return cfg.cancel && cfg.cancel->load(std::memory_order_acquire); };
    const bool reassoc = fn.allow_fp_reassociation() || mod.allow_fp_reassociation();

    const Function* fn_to_lower = &fn;
    Function* opt_fn_mut = nullptr;
    std::unique_ptr<Module> opt_mod;
    if (cfg.mir_pipe) {
        opt_mod = private_module(mod);
        Function* opt_fn = clone_function(fn, *opt_mod);
        PipelineRunOptions run_opts;
        run_opts.threads = 1;
        run_opts.skip_prepare = true;
        run_opts.cancel = cfg.cancel;
        run_pipeline(*opt_mod, *cfg.mir_pipe, {}, run_opts);
        if (cancelled()) return out;
        for (Function* mf : opt_mod->functions()) {
            if (!mf) continue;
            mf->rebuild_cfg_predecessors();
            mf->sort_blocks_rpo();
            mf->rebuild_cfg_predecessors();
        }
        DiagnosticReporter diag;
        if (!verify_certificates(*opt_fn, &diag)) {
            throw std::runtime_error("MIR optimization failed certificate verification for '" +
                                     std::string(fn.name()) + "':\n" + diag.format_all());
        }
        fn_to_lower = opt_fn;
        opt_fn_mut = opt_fn;
    } else if (const Pipeline* loops = cfg.loop_pipes[reassoc ? 1 : 0]) {
        opt_mod = private_module(mod);
        Function* opt_fn = clone_function(fn, *opt_mod);
        // The optimizer's guarantees hold only for well-formed input; IR the
        // verifier rejects is lowered as given, unoptimized.
        const bool input_valid = verify_function(*opt_fn);
        PipelineRunOptions run_opts;
        run_opts.threads = 1;
        run_opts.skip_prepare = true;
        run_opts.cancel = cfg.cancel;
        const bool optimized = input_valid && run_pipeline(*opt_mod, *loops, {}, run_opts).changed;
        if (cancelled()) return out;
        for (Function* mf : opt_mod->functions()) {
            if (!mf) continue;
            mf->rebuild_cfg_predecessors();
            mf->sort_blocks_rpo();
            mf->rebuild_cfg_predecessors();
        }
        // Lowering broken IR would emit wrong code silently; an optimizer
        // bug has to surface here instead. A function the optimizer left
        // unchanged is the valid input, reordered.
        DiagnosticReporter diag;
        if (optimized && !verify_function(*opt_fn, &diag)) {
            throw std::runtime_error("MIR loop optimization produced invalid IR for '" + std::string(fn.name()) +
                                     "':\n" + diag.format_all());
        }
        fn_to_lower = opt_fn;
        opt_fn_mut = opt_fn;
    }

    // Deopt stress guards go in after the optimizer, into the copy that is
    // lowered (a copy made for them when there is none yet).
    if (has_deopt_stress_guards(*fn_to_lower, &mod, cfg.deopt_stress)) {
        if (!opt_fn_mut) {
            opt_mod = private_module(mod);
            opt_fn_mut = clone_function(fn, *opt_mod);
            fn_to_lower = opt_fn_mut;
        }
        insert_deopt_stress_guards(*opt_fn_mut, &mod, cfg.deopt_stress);
        opt_fn_mut->rebuild_cfg_predecessors();
    }

    // Interrupt polls on the back edges (Module::interrupt_poll), last, so
    // neither the optimizer nor the stress guards see them.
    if (mod.interrupt_poll() && needs_interrupt_polls(*fn_to_lower)) {
        if (!opt_fn_mut) {
            opt_mod = private_module(mod);
            opt_fn_mut = clone_function(fn, *opt_mod);
            fn_to_lower = opt_fn_mut;
        }
        insert_interrupt_polls(*opt_fn_mut);
    }

    // The barriers' inline young-target filter (Module::young_range), after
    // the optimizer too, so its passes see each barrier as one instruction.
    if (needs_write_barrier_expansion(*fn_to_lower)) {
        if (!opt_fn_mut) {
            opt_mod = private_module(mod);
            opt_fn_mut = clone_function(fn, *opt_mod);
            fn_to_lower = opt_fn_mut;
        }
        expand_write_barriers(*opt_fn_mut);
    }

    // The tagged allocator's inline window (Module::tagged_allocator), after
    // the optimizer, which sees each allocation as one call.
    if (needs_tagged_allocation_expansion(*fn_to_lower)) {
        if (!opt_fn_mut) {
            opt_mod = private_module(mod);
            opt_fn_mut = clone_function(fn, *opt_mod);
            fn_to_lower = opt_fn_mut;
        }
        expand_tagged_allocations(*opt_fn_mut);
    }

    const bool want_dump = cfg.dump.matches(fn.name());
    if (want_dump && cfg.dump.dump_mir) {
        out.dump_text += "=== Post-MIR: @" + std::string(fn.name()) + " ===\n" + to_string(*fn_to_lower) + "\n";
    }

    // 1. ISel to LIR
    std::unique_ptr<codegen::LirFunction> lir;
    {
        PhaseTimeScope timing("backend: isel");
        if (cfg.target.is_aarch64()) {
            aarch64::AArch64ISel isel(cfg.target, cfg.cc);
            isel.set_callee_module(&mod);
            lir = isel.lower(*fn_to_lower);
        } else {
            x64::X64ISel isel(cfg.target, cfg.cc);
            isel.set_callee_module(&mod);
            isel.set_avx(cfg.x64_avx);
            lir = isel.lower(*fn_to_lower);
        }
        if (lir) lir->sort_blocks_rpo();
    }
    if (!lir || cancelled()) return out;
    mark_no_gc_calls(*lir, mod);
    if (want_dump && cfg.dump.dump_lir_isel) {
        out.dump_text += "=== Post-ISel LIR: @" + std::string(fn.name()) + " ===\n" +
                         codegen::format_lir_annotated(*lir) + "\n";
    }

    // 1.5 Loop Software Pipelining (if enabled)
    if (cfg.sched.enable_software_pipelining) {
        PhaseTimeScope timing("backend: software pipelining");
        codegen::run_software_pipelining(*lir);
    }

    // 1.6 Pre-RA Instruction Scheduling (if enabled)
    if (cfg.sched.enable_pre_ra) {
        PhaseTimeScope timing("backend: pre-RA scheduling");
        codegen::schedule_function(*lir, cfg.sched);
    }
    if (cancelled()) return out;

    {
        PhaseTimeScope timing("backend: liveness + register allocation");
        // 2. Liveness Analysis
        codegen::LivenessAnalysis liveness(*lir);
        liveness.run();
        if (cancelled()) return out;

        // 3. Linear Scan Register Allocation
        codegen::LinearScanAllocator regalloc(*lir, liveness, cfg.cc);
        regalloc.allocate();
    }
    if (want_dump && cfg.dump.dump_lir_ra) {
        out.dump_text += "=== Post-RA LIR: @" + std::string(fn.name()) + " ===\n" +
                         codegen::format_lir_annotated(*lir) + "\n";
    }

    if (cancelled()) return out;

    // 3.4 Post-RA Instruction Scheduling (if enabled)
    if (cfg.sched.enable_post_ra) {
        PhaseTimeScope timing("backend: post-RA scheduling");
        codegen::schedule_function(*lir, cfg.sched);
    }

    if (cancelled()) return out;

    // 3.5 LIR Trace Scheduling & Fall-Through Block Layout
    // (The loop options' enable_trace_layout was always its default, false,
    // here.)
    if (cfg.enable_trace_layout) {
        PhaseTimeScope timing("backend: block layout");
        codegen::optimize_block_layout(*lir);
    }

    // 3.6 LIR Peephole Optimization
    PhaseTimeScope peephole_timing("backend: peephole + emit");
    const codegen::PeepholeStats peephole_stats = codegen::run_lir_peephole_optimizations(*lir);
    if (cfg.sched.enable_lir_superopt) {
        SuperoptOptions sopts;
        sopts.lir_check_flags = true;
        for (auto& blk : lir->blocks) {
            if (!blk || blk->instructions.size() > 128) continue;
            if (cfg.target.is_x64()) run_x64_lir_superopt(*blk, sopts);
            else if (cfg.target.is_aarch64()) run_arm64_lir_superopt(*blk, sopts);
        }
    }
    if (want_dump && cfg.dump.dump_lir_final) {
        out.dump_text += "=== Post-Peephole LIR: @" + std::string(fn.name()) + " ===\n" +
                         codegen::format_lir_annotated(*lir) + "\n";
    }

    const bool verify_lir = codegen::lir_verification_enabled();
    if (verify_lir) {
        codegen::LirVerifyResult lv = codegen::verify_post_ra_lir(*lir, cfg.cc);
        if (!lv.ok) {
            throw std::runtime_error("Post-RA LIR verification failed:\n" + lv.format_errors());
        }
    }

    if (cfg.target.is_aarch64()) {
        // 4. AArch64 Machine Code Emission
        aarch64::AArch64EmitContext emit_ctx(*lir, cfg.target);
        codegen::LirVerifyResult clobber_res;
        if (verify_lir) emit_ctx.set_clobber_verify(&clobber_res);
        aarch64::AArch64CompilationResult res = emit_ctx.compile();
        if (verify_lir && !clobber_res.ok) {
            throw std::runtime_error("AArch64 emitter clobber check failed:\n" + clobber_res.format_errors());
        }
        out.alignment = kAArch64FunctionAlignment;
        take_result(out, fn, *lir, res, res.code_buffer);
        aarch64::AArch64FrameLayout::compute_layout(out.info.frame_info, cfg.cc);
    } else {
        // 4. Machine Code Emission
        codegen::EmitContext emit_ctx(*lir, cfg.target);
        emit_ctx.set_cold_split(cfg.enable_cold_splitting);
        codegen::LirVerifyResult clobber_res;
        if (verify_lir) emit_ctx.set_clobber_verify(&clobber_res);
        codegen::CompilationResult res = emit_ctx.compile();
        if (verify_lir && !clobber_res.ok) {
            throw std::runtime_error("x64 emitter clobber check failed:\n" + clobber_res.format_errors());
        }
        out.alignment = kX64FunctionAlignment;
        out.block_map = block_map_lines(fn.name(), *lir, res.block_offsets, res.inst_offsets);
        out.info.stack_adjust_regions = std::move(res.stack_adjust_regions);
        out.info.codegen_stats = res.codegen_stats;
        take_result(out, fn, *lir, res, res.code_buffer);
        out.info.frame_info = res.frame_info;
        if (want_dump && cfg.dump.dump_asm_hex) {
            std::vector<std::pair<std::string, size_t>> blk_offs;
            for (const auto& b : lir->blocks) {
                if (!b) continue;
                auto it = res.block_offsets.find(b->id);
                if (it != res.block_offsets.end()) blk_offs.emplace_back(b->name, it->second);
            }
            out.dump_text += codegen::format_asm_hex_annotated(std::string(fn.name()), out.code, blk_offs) + "\n";
        }
        if (cfg.enable_cold_splitting) {
            out.cold_part = try_split_x64_function(fn, cfg, res, out);
        }
    }
    out.info.codegen_stats.spill_slots = lir->frame.num_spill_slots;
    out.info.codegen_stats.reg_moves_eliminated = peephole_stats.redundant_moves_eliminated;
    out.info.codegen_stats.reloads_reused = peephole_stats.reloads_reused;
    out.info.codegen_stats.load_after_store_eliminated = peephole_stats.load_after_store_eliminated;
    out.info.cc = cfg.cc;
    if (opt_mod && opt_mod->functions().size() > 1) {
        FunctionCodegenConfig comp_cfg = cfg;
        comp_cfg.mir_pipe = nullptr;
        comp_cfg.mir_pipeline_tag = {};
        comp_cfg.loop_pipes[0] = comp_cfg.loop_pipes[1] = nullptr;
        for (Function* extra : opt_mod->functions()) {
            if (!extra || extra == opt_fn_mut) continue;
            EmittedFunction comp = compile_function(*opt_mod, *extra, comp_cfg);
            // Without one of its companions the function calls what is not there: called off, it is as if not begun.
            if (cancelled()) return EmittedFunction{};
            if (!comp.dump_text.empty()) out.dump_text += comp.dump_text;
            if (comp.emitted) {
                comp.symbol_binding = SymbolBinding::Local;
                out.companions.push_back(std::move(comp));
            }
        }
    }
    return out;
}

std::vector<size_t> placement_order(const std::vector<const Function*>& fns, const FunctionPlacement& placement) {
    std::vector<size_t> order;
    order.reserve(fns.size());
    if (placement.empty()) {
        for (size_t i = 0; i < fns.size(); ++i) order.push_back(i);
        return order;
    }
    // The first function of a name answers for it, as get_function does.
    std::unordered_map<std::string_view, size_t> index;
    index.reserve(fns.size());
    for (size_t i = 0; i < fns.size(); ++i) index.try_emplace(fns[i]->name(), i);
    std::vector<uint8_t> placed(fns.size(), 0);
    const auto take = [&](const std::vector<std::string>& names, std::vector<size_t>& into) {
        for (const std::string& name : names) {
            const auto it = index.find(name);
            if (it == index.end() || placed[it->second]) continue;
            placed[it->second] = 1;
            into.push_back(it->second);
        }
    };
    take(placement.hot, order);
    std::vector<size_t> cold;
    take(placement.cold, cold);
    for (size_t i = 0; i < fns.size(); ++i) {
        if (!placed[i]) order.push_back(i);
    }
    order.insert(order.end(), cold.begin(), cold.end());
    return order;
}

void place_function(ObjectPlacement& at, EmittedFunction&& fn) {
    ObjectFile& obj = at.obj;
    Section& text = at.text;
    text.align_to(fn.alignment);
    const size_t fn_offset = text.data.size();
    text.emit_bytes(fn.code);

    CompiledFunctionInfo& cfi = fn.info;
    cfi.text_offset = fn_offset;
    cfi.stack_map.code_offset = static_cast<uint32_t>(fn_offset);
    // Stack maps appended by name without add_function's linear search for
    // an existing map (quadratic over a large module); a repeated name still
    // replaces through it.
    if (at.mapped.insert(cfi.stack_map.function_name).second) obj.stack_maps.functions().push_back(cfi.stack_map);
    else obj.stack_maps.add_function(cfi.stack_map);

    obj.resume_tables.register_table(cfi.name, cfi.resume_table);

    cfi.exception_table.set_code_offset(static_cast<uint32_t>(fn_offset));
    obj.exception_tables.register_table(cfi.name, cfi.exception_table);

    for (runtime::PatchSite& ps : cfi.patch_sites) {
        ps.code_offset += fn_offset;
        obj.patch_sites.register_site(ps);
    }

    ObjectSymbol fn_sym;
    fn_sym.name = cfi.name;
    fn_sym.section_index = obj.get_section_index(".text");
    fn_sym.value = fn_offset;
    fn_sym.size = fn.code.size();
    fn_sym.binding = fn.symbol_binding;
    fn_sym.type = SymbolType::Function;

    if (!fn.local_alias_name.empty()) {
        ObjectSymbol alias_sym;
        alias_sym.name = fn.local_alias_name;
        alias_sym.section_index = obj.get_section_index(".text");
        alias_sym.value = fn_offset;
        alias_sym.size = fn.code.size();
        alias_sym.binding = SymbolBinding::Local;
        alias_sym.type = SymbolType::Function;
        obj.add_symbol(std::move(alias_sym));
    }

    if (!fn.local_debug_files.empty() || !fn.local_inlined_scopes.empty()) {
        std::vector<uint32_t> file_ids(fn.local_debug_files.size() + 1, 0);
        for (size_t i = 0; i < fn.local_debug_files.size(); ++i) {
            file_ids[i + 1] = obj.debug_context.get_or_add_file(fn.local_debug_files[i]);
        }
        std::vector<uint32_t> scope_ids(fn.local_inlined_scopes.size() + 1, 0);
        auto map_file = [&](uint32_t id) -> uint32_t {
            return (id > 0 && id < file_ids.size()) ? file_ids[id] : 0;
        };
        auto map_scope = [&](uint32_t id) -> uint32_t {
            return (id > 0 && id < scope_ids.size()) ? scope_ids[id] : 0;
        };
        for (size_t i = 0; i < fn.local_inlined_scopes.size(); ++i) {
            const InlinedScope& sc = fn.local_inlined_scopes[i];
            DebugLoc cs = sc.callsite_loc;
            cs.file_id = map_file(cs.file_id);
            cs.inlined_at_id = map_scope(cs.inlined_at_id);
            scope_ids[i + 1] = obj.debug_context.record_inlined_scope(
                sc.callee_name, cs, map_scope(sc.parent_inlined_at_id));
        }
        if (fn.debug_table.decl_file() > 0 && fn.debug_table.decl_file() < file_ids.size()) {
            fn.debug_table.set_decl_file(file_ids[fn.debug_table.decl_file()]);
        }
        std::vector<DebugLineEntry> remapped = fn.debug_table.line_entries();
        for (DebugLineEntry& le : remapped) {
            le.loc.file_id = map_file(le.loc.file_id);
            le.loc.inlined_at_id = map_scope(le.loc.inlined_at_id);
        }
        fn.debug_table.set_line_entries(std::move(remapped));
        for (DebugVariable& dv : fn.debug_table.variables()) {
            dv.decl_file = map_file(dv.decl_file);
        }
    }

    obj.functions.push_back(std::move(cfi));
    obj.debug_tables.push_back(std::move(fn.debug_table));
    obj.add_symbol(std::move(fn_sym));

    for (ObjectRelocation& r : fn.relocations) {
        r.offset += fn_offset;
        text.relocations.push_back(std::move(r));
    }
}

namespace {

// Room after .text for what an image writer places right behind it (the
// import stubs, alignment), whose distance a branch to an import must also
// cover: such a branch's target is taken to be this far past .text's end.
constexpr uint64_t kAfterTextSlack = uint64_t{1} << 20;
constexpr uint32_t kVeneerBytes = 12;

uint32_t read_u32(const std::vector<uint8_t>& data, size_t at) {
    return static_cast<uint32_t>(data[at]) | (static_cast<uint32_t>(data[at + 1]) << 8) |
           (static_cast<uint32_t>(data[at + 2]) << 16) | (static_cast<uint32_t>(data[at + 3]) << 24);
}

void write_u32(std::vector<uint8_t>& data, size_t at, uint32_t v) {
    for (int i = 0; i < 4; ++i) data[at + i] = static_cast<uint8_t>(v >> (8 * i));
}

} // namespace

BranchIslands::BranchIslands(const Target& target, const std::vector<EmittedFunction>& emitted,
                             const std::vector<size_t>& order, uint64_t reach)
    : reach_(reach), spacing_(reach / 2), next_mark_(reach / 2) {
    if (!target.is_aarch64() || reach == 0) return;
    uint64_t text = 0;
    for (size_t k : order) {
        const EmittedFunction& fn = emitted[k];
        if (!fn.emitted) continue;
        const uint64_t align = std::max<uint32_t>(fn.alignment, 1);
        text = (text + align - 1) / align * align + fn.code.size();
        for (const EmittedFunction& comp : fn.companions) {
            if (!comp.emitted) continue;
            const uint64_t calign = std::max<uint32_t>(comp.alignment, 1);
            text = (text + calign - 1) / calign * calign + comp.code.size();
        }
    }
    if (text + kAfterTextSlack < reach) return;
    std::unordered_set<std::string> names;
    for (const EmittedFunction& fn : emitted) {
        if (!fn.emitted) continue;
        for (const ObjectRelocation& r : fn.relocations) {
            if (r.kind == RelocKind::Plt32 && r.addend == 0) names.insert(r.symbol_name);
        }
    }
    targets_.assign(names.begin(), names.end());
    std::sort(targets_.begin(), targets_.end());
    for (uint32_t i = 0; i < targets_.size(); ++i) target_index_.emplace(targets_[i], i);
    active_ = !targets_.empty();
}

void BranchIslands::before_function(ObjectPlacement& at) {
    if (!active_ || at.text.data.size() < next_mark_) return;
    emit_island(at);
    while (next_mark_ <= at.text.data.size()) next_mark_ += spacing_;
}

void BranchIslands::emit_island(ObjectPlacement& at) {
    Section& text = at.text;
    text.align_to(16);
    islands_.push_back(text.data.size());
    for (const std::string& target : targets_) {
        const size_t here = text.data.size();
        text.relocations.push_back(ObjectRelocation{here, RelocKind::GotPage21, target, 0, 0});
        text.emit32(0x90000010u);   // adrp x16, :got:target
        text.relocations.push_back(ObjectRelocation{here + 4, RelocKind::GotLo12, target, 0, 0});
        text.emit32(0xF9400210u);   // ldr x16, [x16, :got_lo12:target]
        text.emit32(0xD61F0200u);   // br x16
    }
}

void BranchIslands::retarget(ObjectPlacement& at) {
    if (!active_) return;
    Section& text = at.text;
    const int32_t text_index = at.obj.get_section_index(".text");
    const auto reach = static_cast<int64_t>(reach_);
    const auto in_reach = [reach](int64_t disp) { return disp >= -reach && disp < reach; };
    const auto past_end = static_cast<int64_t>(text.data.size() + kAfterTextSlack);
    std::vector<ObjectRelocation> kept;
    kept.reserve(text.relocations.size());
    for (ObjectRelocation& r : text.relocations) {
        if (r.kind != RelocKind::Plt32 || r.addend != 0) {
            kept.push_back(std::move(r));
            continue;
        }
        const ObjectSymbol* sym = at.obj.find_symbol(r.symbol_name);
        const int64_t target = sym != nullptr && sym->section_index == text_index ? static_cast<int64_t>(sym->value)
                                                                                 : past_end;
        const auto place = static_cast<int64_t>(r.offset);
        const auto index = target_index_.find(r.symbol_name);
        if (in_reach(target - place) || index == target_index_.end()) {
            kept.push_back(std::move(r));
            continue;
        }
        int64_t best = 0;
        bool found = false;
        for (uint64_t island : islands_) {
            const int64_t veneer = static_cast<int64_t>(island) + static_cast<int64_t>(index->second) * kVeneerBytes;
            if (!found || std::llabs(veneer - place) < std::llabs(best - place)) best = veneer;
            found = true;
        }
        uint32_t inst = read_u32(text.data, r.offset);
        if (!found || !in_reach(best - place) || !a64::is_branch26(inst)) {
            kept.push_back(std::move(r));   // the writer reports it
            continue;
        }
        inst = (inst & 0xFC000000u) | (static_cast<uint32_t>((best - place) >> 2) & 0x03FFFFFFu);
        write_u32(text.data, r.offset, inst);
    }
    text.relocations = std::move(kept);
}

void write_block_map(const std::string& lines) {
    if (lines.empty() || block_map_path().empty()) return;
    static std::ofstream out(block_map_path(), std::ios::app);
    out << lines;
}

} // namespace brass::object::detail
