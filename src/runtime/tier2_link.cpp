#include "tier2_link.hpp"

#include <brass/gc/runtime_gc.hpp>
#include <brass/interpreter/interpreter.hpp>
#include <brass/mir/loop_opt.hpp>
#include <brass/mir/pass_catalog.hpp>
#include <brass/mir/pass_pipeline.hpp>
#include <brass/core/phase_times.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/runtime/deopt.hpp>
#include <brass/runtime/coroutine.hpp>
#include <brass/mir/coro_transform.hpp>
#include <brass/runtime/exception.hpp>
#include <brass/runtime/host_symbols.hpp>
#include <brass/runtime/multi_tier_pipeline.hpp>
#include <brass/runtime/type_feedback.hpp>
#include <brass/runtime/tier_timeline.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <unordered_set>

extern "C" void brass_pgo_inc(uint32_t);

namespace brass::runtime::detail {

namespace {

// The tier-2 JIT pipeline: feedback-driven speculative devirtualization
// (from the type feedback of the program being compiled for), then the
// program's own passes when it set them, else the scalar and CFG passes,
// the default loop stage and write-barrier elimination.
Pipeline tier2_pipeline(const FeedbackRegistry& feedback, const std::optional<PassPipelineOptions>& passes,
                        bool allow_spec_devirt) {
    Pipeline p;
    if (allow_spec_devirt) p.add(passes::speculative_devirtualization(feedback));
    if (passes) {
        p.append(pass_pipeline(*passes));
        return p;
    }
    LoopOptOptions loop_opts;
    p.add(passes::gvn());
    p.add(passes::gvn_pre());
    p.add(passes::sccp(true));
    p.add(passes::cfg_simplify());
    p.add(passes::loop_unswitch(loop_opts, false));
    p.add(passes::jump_threading(loop_opts, false));
    p.add(passes::cfg_simplify("cfg_simplify 2"));
    p.append(loop_pipeline(loop_opts));
    p.add(passes::write_barrier_elim());
    return p;
}

// The prefix of the symbol a canonicalized func_addr links against.
constexpr std::string_view kCanonicalFnPtrPrefix = "brass.fn_ptr:";
// The prefix of the symbol a coro_create's body descriptor links against.
constexpr std::string_view kCoroBodyPrefix = "brass.coro_body:";

} // namespace

std::vector<std::string> speculated_call_targets(FunctionDispatchTable& table, std::string_view fn_name) {
    std::vector<std::string> targets;
    if (const TypeFeedbackVector* tfv = table.tiering().type_feedback().find(fn_name)) {
        for (const FeedbackSlot& slot : tfv->slots()) {
            if (slot.kind != FeedbackSlotKind::Call || slot.is_megamorphic()) continue;
            for (const CallFeedback& t : slot.targets) targets.push_back(t.target_name);
        }
    }
    return targets;
}

void bind_declared_handles(FunctionDispatchTable& table, const Module& copy, const Module& src) {
    for (std::string_view name : copy.external_symbols()) {
        if (copy.get_function(name)) continue;
        const Function* def = src.get_function(name);
        if (def && def->has_body() && !table.find(name)) table.get_or_create(name, def);
    }
}

namespace {

// Whether a call of `name` in tier-2 code can go through the program's stub,
// as a call of a function the copy never carried does, and reach code no
// worse than this copy would make of it soon: a handle bound to a body that
// has native code installed, or whose baseline compile is queued or running
// (the stub runs it in Tier 0 through the bridge until the install repoints
// the stub). check_declared_functions finds either linkable at once, with
// no compile of its own and nothing to wait out. A callee with neither keeps
// its body, and the install publishes the copy as its code (install_tier2's
// sibling copies), which is how a callee no tier has compiled yet gets any.
bool links_through_stub(FunctionDispatchTable& table, std::string_view name) {
    // Only a program its pipeline runs has stubs (link_declared_functions).
    MultiTierPipeline& pipeline = table.pipeline();
    if (!pipeline.is_initialized()) return false;
    const FunctionHandle* h = table.find(name);
    const Function* def = h ? h->mir_function() : nullptr;
    if (!def || !def->has_body()) return false;
    if (h->has_native_entry()) return true;
    return (!pipeline.config().native_call_requests_tier1 || pipeline.is_tier1_requested(name)) &&
           MultiTierPipeline::tier0_bridge_supported(*def);
}

// A callee's size as the inliners measure it: its instructions outside cold
// blocks.
size_t hot_instruction_count(const Function& fn) {
    size_t n = 0;
    for (const BasicBlock* bb : fn.blocks()) {
        if (bb && !bb->is_cold()) n += bb->instruction_count();
    }
    return n;
}

} // namespace

std::function<bool(const Function&)> uninlinable_callees(FunctionDispatchTable& table) {
    // The largest callee any of the tier-2 pipeline's inlining steps takes:
    // speculative devirtualization's default, and the inliner's own limits
    // when the program's passes inline. Twice that leaves room for what the
    // front pass and scalar replacement remove before the inliner looks.
    size_t largest = 120;
    if (const std::optional<PassPipelineOptions> passes = table.pipeline().tier2_passes();
        passes && passes->enable_inlining) {
        largest = std::max({largest, passes->inliner.max_callee_instruction_count,
                            passes->inliner.hinted_callee_instruction_count});
    }
    const size_t limit = 2 * largest;
    return [&table, limit](const Function& f) {
        return hot_instruction_count(f) > limit && links_through_stub(table, f.name());
    };
}

void drop_carried_bodies(Module& mod, FunctionDispatchTable& table, std::string_view keep) {
    // A program its pipeline does not run compiles the whole module
    // (clone_for_tier2): every body is its code, called or not.
    if (!table.pipeline().is_initialized()) return;
    Function* root = mod.get_function(keep);
    if (!root || root->block_count() == 0) return;
    // The bodies the kept code still needs: what its guards name (an exit
    // stub is compiled with its guard), and every callee that cannot link
    // through its stub (links_through_stub). A callee that can becomes a
    // declaration, and the stub reaches its best tier: its own tier-2 code
    // once that lands, rather than a second copy compiled here.
    std::unordered_set<const Function*> kept{root};
    std::unordered_set<std::string_view> declared;
    std::vector<const Function*> work{root};
    auto reach = [&](std::string_view sym, bool needed) {
        if (sym.empty()) return;
        Function* f = mod.get_function(sym);
        if (!f || f->block_count() == 0 || kept.count(f)) return;
        if (!needed && links_through_stub(table, f->name())) {
            declared.insert(f->name());
            return;
        }
        kept.insert(f);
        work.push_back(f);
    };
    while (!work.empty()) {
        const Function* f = work.back();
        work.pop_back();
        for (const BasicBlock* bb : f->blocks()) {
            if (!bb) continue;
            for (const Instruction* inst : *bb) {
                if (!inst) continue;
                reach(inst->symbol(), inst->opcode() == Opcode::guard);
                reach(inst->extra_symbol(), false);
            }
        }
    }
    // A function reached both ways (an exit stub a guard names, also
    // called) is kept, and keeps its body.
    std::vector<Function*> drop;
    for (Function* f : mod.functions()) {
        if (f && f->block_count() != 0 && !kept.count(f)) drop.push_back(f);
    }
    for (Function* f : drop) {
        const bool named = declared.count(f->name()) != 0;
        const std::string name(f->name());
        mod.remove_function(f);
        if (named) mod.add_external_symbol(name);
    }
}

bool run_tier2_optimization_pipeline(Module& mod, FunctionDispatchTable& table, std::string_view target,
                                     std::string& errors, bool allow_spec_devirt,
                                     const std::atomic<bool>* cancel) {
    if (MultiTierPipeline::Tier2FrontPass front = table.pipeline().tier2_front_pass()) {
        TierEventScope timed(TierEventKind::FrontPass, mod.name());
        front(mod);
    }
    const Pipeline pipeline =
        tier2_pipeline(table.tiering().type_feedback(), table.pipeline().tier2_passes(), allow_spec_devirt);
    // The carried callee bodies are there for the inliner (clone_callee_
    // closure): once it and the scalar replacement of what it brought in
    // have run, what is left of them would only be optimized and compiled
    // again here while their own tier-2 compiles do the same.
    std::string_view last_use;
    for (const PassStep& step : pipeline.steps()) {
        if (step.name == "inline" || step.name == "sroa 2" || step.name == "speculative_devirt") last_use = step.name;
    }
    PassPipelineHooks hooks;
    bool dropped = false;
    auto drop = [&] {
        if (dropped) return;
        dropped = true;
        PhaseTimeScope timing("drop carried bodies");
        drop_carried_bodies(mod, table, target);
    };
    if (last_use.empty()) drop();
    if (!last_use.empty() || cancel) {
        hooks.after_pass = [&](std::string_view name) {
            if (name == last_use) drop();
            return !cancel || !cancel->load(std::memory_order_acquire);
        };
    }
    // On the compile thread that runs this job, without fanning out.
    PipelineRunOptions run;
    run.threads = 1;
    if (!run_pipeline(mod, pipeline, hooks, run).completed) {
        errors = "cancelled";
        return false;
    }
    DiagnosticReporter diag;
    if (verify_module(mod, &diag)) return true;
    errors = diag.format_all();
    return false;
}

std::shared_ptr<codegen::JitExecutionEngine> make_tier2_engine(FunctionDispatchTable& table, const Target& target) {
    auto jit = std::make_shared<codegen::JitExecutionEngine>(target);
    codegen::SchedOptions sched;
    sched.enable_post_ra = true;
    sched.enable_software_pipelining = true;
    jit->set_sched_options(sched);
    // Tier-2 and OSR code of a program finish a failed guard in Tier 0.
    jit->set_lower_tier_resumes(true);
    jit->register_external_symbol("brass_gc_safepoint", reinterpret_cast<void*>(&brass_gc_safepoint));
    jit->register_external_symbol("brass_gc_alloc", reinterpret_cast<void*>(&brass_gc_alloc));
    jit->register_external_symbol("brass_gc_collect", reinterpret_cast<void*>(&brass_gc_collect));
    jit->register_external_symbol("brass_pgo_inc", reinterpret_cast<void*>(&brass_pgo_inc));
    jit->register_external_symbol("brass_record_call_feedback", reinterpret_cast<void*>(&brass_record_call_feedback));
    jit->register_external_symbol("brass_record_property_feedback",
                                  reinterpret_cast<void*>(&brass_record_property_feedback));
    install_host_symbols(*jit);
    // The program's own symbols over the host's.
    table.pipeline().install_external_symbols(*jit);
    return jit;
}

void canonicalize_function_addresses(Module& mod, const std::function<bool(std::string_view)>& known,
                                     MultiTierPipeline& pipeline, codegen::JitExecutionEngine& jit) {
    std::unordered_map<std::string, std::string> canonical;  // name -> symbol
    auto symbol_for = [&](std::string_view name) -> const std::string* {
        const std::string key(name);
        if (auto it = canonical.find(key); it != canonical.end()) return &it->second;
        const Function* def = mod.get_function(name);
        if (!def || !def->has_body()) return nullptr;
        if (!known(name)) return nullptr;
        // No Function: the handle exists and keeps what it is bound to.
        void* stub = pipeline.function_address(name, nullptr);
        if (!stub) return nullptr;
        std::string sym = std::string(kCanonicalFnPtrPrefix) + key;
        jit.register_external_symbol(sym, stub);
        return &canonical.emplace(key, std::move(sym)).first->second;
    };
    for (Function* fn : mod.functions()) {
        if (!fn) continue;
        for (BasicBlock* bb : fn->blocks()) {
            if (!bb) continue;
            for (Instruction* inst : *bb) {
                if (!inst || inst->opcode() != Opcode::func_addr) continue;
                if (const std::string* sym = symbol_for(inst->symbol())) {
                    inst->set_symbol(mod.string_pool().intern(*sym));
                }
            }
        }
    }
}

void link_coroutine_bodies(Module& mod, FunctionDispatchTable& table, codegen::JitExecutionEngine& jit) {
    std::unordered_map<std::string, std::string> linked;  // body name -> descriptor symbol
    for (Function* fn : mod.functions()) {
        if (!fn) continue;
        for (BasicBlock* bb : fn->blocks()) {
            if (!bb) continue;
            for (Instruction* inst : *bb) {
                if (!inst || inst->opcode() != Opcode::coro_create) continue;
                const std::string name(inst->symbol());
                auto it = linked.find(name);
                if (it == linked.end()) {
                    const FunctionHandle* h = table.find(name);
                    const Function* body = h ? h->mir_function() : nullptr;
                    if (!body || !is_lowered_coro_body(*body)) continue;
                    std::string sym = std::string(kCoroBodyPrefix) + name;
                    jit.register_external_symbol(sym, const_cast<CoroBody*>(&coro_body_of(*body, &table)));
                    it = linked.emplace(name, std::move(sym)).first;
                }
                inst->set_extra_symbol(mod.string_pool().intern(it->second));
            }
        }
    }
}

// A program function `mod` names: its handle, made now for one of the program's functions no
// other code has named yet. (The module's write-barrier function, Module::write_barrier_symbol,
// is called only by what write_barrier_lowering expands late, so no earlier tier's code names
// it and it has no handle until a tier-2 copy calls it.)
static FunctionHandle* program_function(FunctionDispatchTable& table, std::string_view name) {
    if (FunctionHandle* h = table.find(name)) return h;
    const Module* program = table.tiering().active_module();
    const Function* def = program ? program->get_function(name) : nullptr;
    return def && def->has_body() ? table.get_or_create(name, def) : nullptr;
}

// What `mod` names and may not define: its external symbols, and the write-barrier function its
// codegen will call (write_barrier_lowering runs in compile_and_load, after the link, and
// declares it only then).
static std::vector<std::string_view> declared_names(const Module& mod) {
    std::vector<std::string_view> names(mod.external_symbols().begin(), mod.external_symbols().end());
    const std::string_view wb = mod.write_barrier_symbol();
    if (!wb.empty() && std::find(names.begin(), names.end(), wb) == names.end()) names.push_back(wb);
    return names;
}

void link_declared_functions(const Module& mod, FunctionDispatchTable& table, codegen::JitExecutionEngine& jit) {
    for (std::string_view name : declared_names(mod)) {
        if (mod.get_function(name)) continue;
        const FunctionHandle* h = program_function(table, name);
        const Function* def = h ? h->mir_function() : nullptr;
        if (!def || !def->has_body()) continue;
        if (void* stub = table.pipeline().function_address(name, nullptr)) {
            jit.register_external_symbol(name, stub);
        }
    }
}

DeclaredLink check_declared_functions(const Module& mod, FunctionDispatchTable& table, std::string& why) {
    MultiTierPipeline& pipeline = table.pipeline();
    DeclaredLink result = DeclaredLink::Linkable;
    for (std::string_view name : declared_names(mod)) {
        if (mod.get_function(name)) continue;
        FunctionHandle* h = program_function(table, name);
        const Function* def = h ? h->mir_function() : nullptr;
        if (!def || !def->has_body() || h->has_native_entry()) continue;
        std::string no_bridge;
        if (MultiTierPipeline::tier0_bridge_supported(*def, &no_bridge)) continue;
        if (!pipeline.is_baseline_rejected(name) && pipeline.compile_and_install_tier1(name)) continue;
        // Compiling elsewhere, or rejected by tier 1 but still on its way to
        // Tier 2 from Tier 0 (promote_tier0): its code may exist later.
        if (!pipeline.is_baseline_rejected(name) || !h->tier2_rejected()) {
            result = DeclaredLink::Pending;
            continue;
        }
        why = "it calls '" + std::string(name) + "', which tier 1 rejects (" + pipeline.baseline_rejection(name) +
              "), tier 2 rejects, and no Tier-0 bridge can call (" + no_bridge + ")";
        return DeclaredLink::Unlinkable;
    }
    return result;
}

void register_tier2_resumer(FunctionDispatchTable& table, FunctionHandle& handle, void* entry,
                            const Function* compiled_from, std::function<void(const DeoptFrame&)> before) {
    // The resumer is unregistered when the handle retires, which the table
    // does before it goes away, so capturing both raw is safe.
    FunctionHandle* hp = &handle;
    FunctionDispatchTable* tp = &table;
    register_deopt_resumer(entry, [hp, tp, entry, before = std::move(before)](const DeoptFrame& frame) -> uint64_t {
        if (before) before(frame);
        const Function* from = hp->deopt_function(entry);
        if (!from) {
            std::fprintf(stderr, "brass: fatal deoptimization error: tier-2 code of '%s' deoptimized but the "
                                 "Function it was compiled from is gone\n",
                         std::string(hp->name()).c_str());
            std::fflush(stderr);
            std::abort();
        }
        // A MIR exception the Tier-0 continuation throws must reach the
        // native callers' landing pads (an `invoke` in tier-2 code) as a
        // native throw does; a C++ exception passes them by.
        try {
            return tp->pipeline().resume_after_deopt(*hp, frame, *tp, *from);
        } catch (const InterpreterThrownException& ex) {
            deopt_handler_throw_native(ex.value().raw_bits(), UINTPTR_MAX, std::current_exception());
        } catch (const BrassException& ex) {
            deopt_handler_throw_native(ex.value().raw(), UINTPTR_MAX, std::current_exception());
        }
        return 0;
    });
    handle.add_deopt_entry(entry, compiled_from);
}

} // namespace brass::runtime::detail
