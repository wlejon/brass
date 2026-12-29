// Bridges: a loop's OSR entry function, baseline-compiled, for a frame to run
// in while the optimized one is being made (osr_coordinator.hpp).

#include "osr_entry_state.hpp"

#include <brass/codegen/baseline_jit.hpp>
#include <brass/runtime/code_installer.hpp>
#include <brass/runtime/compile_pool.hpp>
#include <brass/runtime/tier_timeline.hpp>
#include <brass/target/target.hpp>

#include <algorithm>
#include <exception>

namespace brass::runtime {

namespace {

// Ahead of the optimized entries and eligible for the reserved worker
// (kReservedPriority = 128): it is of use only before they are done.
constexpr uint8_t kBridgePriority = 128;

} // namespace

std::unique_ptr<Module> OsrCoordinator::entry_module(const Module& src) {
    auto mod = std::make_unique<Module>(src.name());
    mod->set_allow_fp_reassociation(src.allow_fp_reassociation());
    mod->set_pinned_tls_register(src.pinned_tls_register());
    mod->set_precise_stack_roots(src.precise_stack_roots());
    mod->copy_declarations_from(src);
    // The copied positions keep their file and inlined-scope ids, which
    // index the source's context (clone_function_module).
    mod->debug_context() = src.debug_context();
    return mod;
}

void OsrCoordinator::leave_bridges(const Function* fn) {
    for (const auto& [header, bridge] : bridges_) {
        if (header->parent() == fn) bridge->leave.store(1, std::memory_order_release);
    }
}

bool OsrCoordinator::try_bridge(const Function& fn, const BasicBlock& header, FastFrame& frame,
                                RuntimeValue& out_result) {
    // (A program that waits for its optimized code has it at the next backedge.)
    if (registry().dispatch_table().pipeline().waits_for_optimized() || fn.has_coro_frame_layout()) return false;
    std::shared_ptr<Entry> bridge;
    bool start = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (released_) return false;
        // Only while there is an end to it, which leave_bridges tells the
        // frame: in the bridge it asks for nothing, so with no entry of the
        // function on its way the loop's own would never be asked for. The
        // loop's own that is not to be had is as good a reason.
        const auto own = entries_.find(&header);
        bool wanted = own != entries_.end() && own->second->state.load(std::memory_order_acquire) != Entry::State::Ready;
        for (auto it = entries_.begin(); !wanted && it != entries_.end(); ++it) {
            wanted = it->first->parent() == &fn && it->second->state.load(std::memory_order_acquire) == Entry::State::Compiling;
        }
        if (!wanted) return false;
        auto& slot = bridges_[&header];
        if (!slot) {
            slot = std::make_shared<Entry>();
            slot->header = &header;
            start = true;
        }
        bridge = slot;
        // Under the mutex, as leave_bridges is: an entry done after this look
        // at them raises it again.
        bridge->leave.store(0, std::memory_order_release);
    }
    if (start) {
        auto job = [this, &fn, hdr = &header, bridge] { compile_bridge(fn, *hdr, bridge); };
        if (!CompilePool::shared().submit(this, kBridgePriority, std::move(job))) {
            bridge->state.store(Entry::State::Failed, std::memory_order_release);
        }
        return false;
    }
    if (bridge->state.load(std::memory_order_acquire) != Entry::State::Ready) return false;
    {
        // Not where another loop of the nest has its optimized code. An
        // entry's region is the whole nest, whichever header it is for: the
        // interpreter comes to that header and is in optimized code for the
        // rest, which the bridge would run in its own, slower.
        const auto& region = bridge->plan.region;
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& [other, entry] : entries_) {
            if (other == &header || other->parent() != &fn) continue;
            if (entry->state.load(std::memory_order_acquire) != Entry::State::Ready) continue;
            if (std::find(region.begin(), region.end(), other) != region.end()) return false;
        }
    }
    return enter(fn, frame, *bridge, out_result);
}

void OsrCoordinator::compile_bridge(const Function& fn, const BasicBlock& header, const std::shared_ptr<Entry>& bridge) {
    Entry& e = *bridge;
    TierEventScope timed(TierEventKind::OsrBridge, fn.name());
    auto fail = [&](std::string_view why) {
        timed.fail(why);
        e.state.store(Entry::State::Failed, std::memory_order_release);
    };
    const Module* src = fn.parent();
    if (!src) return fail("the function has no module");
    FunctionDispatchTable& table = registry().dispatch_table();
    MultiTierPipeline& pipeline = table.pipeline();
    try {
        std::string why;
        auto plan = plan_osr_entry(fn, header, &why);
        if (!plan) return fail(why);
        e.plan = std::move(*plan);
        e.plan.leave_check = true;
        e.name = std::string(fn.name()) + ".bridge" + std::to_string(header.id());
        const std::unique_ptr<Module> mod = entry_module(*src);
        const Function* entry = build_osr_entry_function(e.plan, *mod, e.name, &why);
        if (!entry) return fail(why);
        auto code = std::make_shared<codegen::BaselineCompiledFunction>(
            pipeline.baseline_compiler().compile_osr_entry(*entry, fn, Target::host()));
        // What it calls is reached through lazy stubs, which compile it on
        // its first call or run it in Tier 0 (compile_tier1_on_demand); what
        // no such call can reach has to be compiled first.
        for (const auto* symbols : {&code->lazy_call_symbols(), &code->lazy_addr_symbols()}) {
            for (const std::string& sym : *symbols) {
                const Function* def = src->get_function(sym);
                if (!def || !def->has_body()) continue;
                if (table.get_or_create(sym, def)->native_entry()) continue;
                if (MultiTierPipeline::tier0_bridge_supported(*def) || pipeline.compile_and_install_tier1(sym)) continue;
                return fail("nothing native can call '" + sym + "'");
            }
        }
        ModuleStackMap maps;
        maps.add_function(code->stack_map());
        pipeline.add_stack_maps(maps);
        table.register_code_address(code->entry_point(), fn.name());
        pipeline.notify_code_installed({fn.name(), TierLevel::Tier1_Baseline, code->entry_point(), code->code_size(),
                                        &code->line_table(), &src->debug_context()});
        e.entry = code->entry_point();
        e.baseline = std::move(code);
    } catch (const std::exception& ex) {
        return fail(ex.what());
    }
    e.state.store(Entry::State::Ready, std::memory_order_release);
}

} // namespace brass::runtime
