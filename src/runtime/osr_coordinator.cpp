// On-stack replacement (osr_coordinator.hpp): a hot loop's OSR entry
// function, compiled on the shared CompilePool and entered from the
// FastInterpreter's backedge once it is ready.

#include <brass/runtime/osr_coordinator.hpp>
#include <brass/codegen/jit_exec.hpp>
#include <brass/mir/loop_opt.hpp>
#include <brass/mir/osr_entry.hpp>
#include <brass/runtime/code_installer.hpp>
#include <brass/runtime/compile_pool.hpp>
#include <brass/runtime/multi_tier_pipeline.hpp>
#include <brass/runtime/tier_timeline.hpp>
#include <brass/target/target.hpp>
#include <brass/vm/fast_interpreter.hpp>
#include "../vm/fast_interpreter_impl.hpp"
#include "osr_entry_state.hpp"
#include "tier2_link.hpp"
#include <brass/core/phase_times.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace brass::runtime {

namespace {

constexpr uint8_t kOsrPriority = 120;

static_assert(sizeof(std::atomic<uint64_t>) == sizeof(uint64_t) && std::atomic<uint64_t>::is_always_lock_free,
              "OSR code reads the leave flag as a plain u64");

// A value the OSR code wrote back as the interpreter's register holds it: a
// narrower value's store left the slot's upper bytes as they were on entry
// (the interpreter keeps a narrow value zero-extended, as trunc8 and trunc16
// leave it).
uint64_t register_bits(Type t, uint64_t bits) {
    switch (t.kind()) {
        case TypeKind::I8:
            return bits & 0xFFull;
        case TypeKind::I16:
        case TypeKind::F16:
        case TypeKind::BF16:
            return bits & 0xFFFFull;
        case TypeKind::I32:
        case TypeKind::F32:
            return bits & 0xFFFFFFFFull;
        default:
            return bits;
    }
}

} // namespace

OsrCoordinator& OsrCoordinator::instance() {
    static OsrCoordinator s_instance;
    return s_instance;
}

OsrCoordinator::OsrCoordinator() = default;

OsrCoordinator::OsrCoordinator(TieringRegistry& registry) : registry_(&registry) {
    if (registry.is_default()) {
        throw std::logic_error("OsrCoordinator: the default program's coordinator is OsrCoordinator::instance()");
    }
}

OsrCoordinator::~OsrCoordinator() {
    release_program();
}

TieringRegistry& OsrCoordinator::registry() const noexcept {
    return registry_ ? *registry_ : TieringRegistry::instance();
}

void OsrCoordinator::set_threshold(uint64_t threshold) noexcept {
    threshold_ = threshold;
    registry().default_config().backedge_osr_threshold = threshold;
}

void OsrCoordinator::release_program() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        released_ = true;
    }
    CompilePool& pool = CompilePool::shared();
    stopping_.store(true, std::memory_order_release);
    pool.cancel(this);
    pool.wait_owner(this);
    stopping_.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lock(mutex_);
    entries_.clear();
    retired_.clear();
    bridges_.clear();
    reoptimizations_.clear();
}

void OsrCoordinator::note_deopt(const std::shared_ptr<Entry>& e, uint32_t resume_id) {
    const uint64_t threshold = registry().default_config().deopt_threshold;
    if (e->deopts.fetch_add(1, std::memory_order_relaxed) + 1 < threshold) return;
    Entry::State ready = Entry::State::Ready;
    if (!e->state.compare_exchange_strong(ready, Entry::State::Invalid, std::memory_order_acq_rel)) return;
    e->leave.store(1, std::memory_order_release);
    const std::string_view fn_name = e->plan.function ? e->plan.function->name() : std::string_view(e->name);
    record_tier_instant(TierEventKind::Invalidate, fn_name);
    registry().dispatch_table().pipeline().notify_invalidation(fn_name, resume_id);
    // The continuation runs the loop in a Tier-0 frame nested under this
    // code; entering the code again at its next backedge would fail the
    // same guard and nest another frame, without bound. With a front pass
    // the loop may get a new entry, compiled against the feedback the
    // failures produced, a bounded number of times, as tier-up does.
    const bool front_pass = static_cast<bool>(registry().dispatch_table().pipeline().tier2_front_pass());
    std::lock_guard<std::mutex> lock(mutex_);
    if (released_) return;
    auto it = entries_.find(e->header);
    if (it == entries_.end() || it->second != e) return;
    if (front_pass && ++reoptimizations_[e->header] <= kMaxReoptimizations) {
        retired_.push_back(std::move(it->second));
        entries_.erase(it);
    }
}

void OsrCoordinator::stop_compiles(const std::function<void()>& cancel_others) {
    CompilePool& pool = CompilePool::shared();
    stopping_.store(true, std::memory_order_release);
    stops_.fetch_add(1, std::memory_order_acq_rel);
    if (cancel_others) cancel_others();
    pool.cancel(this);
    pool.wait_owner(this);
    stopping_.store(false, std::memory_order_release);
    // Nothing of this coordinator's is queued or running now: an entry still
    // compiling was dropped.
    {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<std::shared_ptr<Entry>> dropped;
        for (const auto& [header, e] : entries_) {
            if (e->state.load(std::memory_order_acquire) == Entry::State::Compiling) dropped.push_back(e);
        }
        for (const auto& e : dropped) drop(e);
        for (auto it = bridges_.begin(); it != bridges_.end();) {
            const bool dropped_too = it->second->state.load(std::memory_order_acquire) == Entry::State::Compiling;
            it = dropped_too ? bridges_.erase(it) : std::next(it);
        }
    }
}

void OsrCoordinator::drop(const std::shared_ptr<Entry>& e) {
    const auto it = entries_.find(e->header);
    if (it == entries_.end() || it->second != e || e->state.load(std::memory_order_acquire) == Entry::State::Ready) return;
    // (A thread that just took hold of it must not see it Compiling.)
    e->state.store(Entry::State::Failed, std::memory_order_release);
    if (e->seen_kept) {
        const auto seen = seen_.find(e->header);
        if (seen != seen_.end() && !seen->second.empty()) seen->second.pop_back();
    }
    leave_bridges(e->header->parent());
    entries_.erase(it);
}

bool OsrCoordinator::runs_program() const noexcept {
    return registry().dispatch_table().pipeline().is_initialized();
}

bool OsrCoordinator::has_active_entry(std::string_view fn_name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& [hdr, entry] : entries_) {
        if (!entry || !hdr || !hdr->parent() || hdr->parent()->name() != fn_name) continue;
        const Entry::State st = entry->state.load(std::memory_order_acquire);
        if (st == Entry::State::Compiling || st == Entry::State::Ready) return true;
    }
    return false;
}

bool OsrCoordinator::holds_tier1(std::string_view fn_name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& [hdr, entry] : entries_) {
        if (!entry || !hdr || !hdr->parent() || hdr->parent()->name() != fn_name) continue;
        const Entry::State st = entry->state.load(std::memory_order_acquire);
        if (st == Entry::State::Ready || (st == Entry::State::Compiling && !entry->slow)) return true;
    }
    return false;
}

namespace {

bool is_larger_than(const Function& fn, size_t instructions) {
    size_t n = 0;
    for (const BasicBlock* bb : fn.blocks()) {
        n += bb->instruction_count();
        if (n > instructions) return true;
    }
    return false;
}

// Whether a frame at `from` can still come to `to`: a path of successors
// leads there.
bool block_reaches(const BasicBlock& from, const BasicBlock& to) {
    std::unordered_set<const BasicBlock*> seen{&from};
    std::vector<const BasicBlock*> work{&from};
    while (!work.empty()) {
        const BasicBlock* bb = work.back();
        work.pop_back();
        for (const BasicBlock* s : bb->successors()) {
            if (!s) continue;
            if (s == &to) return true;
            if (seen.insert(s).second) work.push_back(s);
        }
    }
    return false;
}

} // namespace

bool OsrCoordinator::try_osr_migration(FastInterpreter&, const Function& fn, BasicBlock* loop_header,
                                       FastFrame& frame, RuntimeValue& out_result) {
    if (!enabled_ || !loop_header || !runs_program()) return false;
    std::shared_ptr<Entry> e;
    bool start = false;
    bool elsewhere = false;  // another loop's entry compiles: this one's is asked for after it
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (released_) return false;
        auto it = entries_.find(loop_header);
        if (it == entries_.end()) {
            // One entry of a function compiles at a time. The backedge count
            // is the function's, so a frame past the threshold asks at every
            // loop header it crosses, and an outer loop's entry carries its
            // inner loops: each would cost a compile of the same code. The
            // frame enters the first one at its header; a
            // header that can no longer lead there asks at once (below).
            bool later = false;
            for (const auto& [header, other] : entries_) {
                if (header->parent() != loop_header->parent()) continue;
                later = true;
                if (other->state.load(std::memory_order_acquire) == Entry::State::Compiling) {
                    // Unless the frame has left that loop for good: from a
                    // header that cannot lead back to it (the next loop of
                    // a function that runs its loops one after another)
                    // the entry compiling is of no use to this frame, and
                    // waiting for it ran this loop interpreted for a whole
                    // compile before it asked for its own (mesh_churn_2k's
                    // frame loop, behind the setup loop's entry).
                    auto [known, fresh] = other->reached_from.emplace(loop_header, false);
                    if (fresh) known->second = block_reaches(*loop_header, *header);
                    if (!known->second) continue;
                    elsewhere = true;
                    break;
                }
            }
            // The count that brought the frame here is the function's, most of
            // it an earlier loop's: this one runs a little first, or it would
            // be compiled knowing nothing of what it does.
            if (!elsewhere && later && ++backedges_[loop_header] < std::min(kSeenFirst, threshold_)) {
                keep_values(fn, *loop_header, frame);
                return false;
            }
            if (!elsewhere) {
                auto slot = std::make_shared<Entry>();
                slot->header = loop_header;
                slot->slow = is_larger_than(fn, registry().default_config().slow_compile_instructions);
                it = entries_.emplace(loop_header, std::move(slot)).first;
                start = true;
            }
        }
        if (!elsewhere) e = it->second;
    }
    if (elsewhere) return try_bridge(fn, *loop_header, frame, out_result);
    if (start) {
        request_entry(fn, *loop_header, frame, e);
        if (e->slow) registry().get_feedback(fn.name()).check_tier_up_at_next_call();
        // Its bridge is asked for with it.
        return try_bridge(fn, *loop_header, frame, out_result);
    }
    const Entry::State st = e->state.load(std::memory_order_acquire);
    // (Compiling, the frame carries on with the loop: a wait here, of up to
    // 50 ms, sped up no loop of an idle machine, and cost an app's start 140 ms.)
    if (st != Entry::State::Ready) return try_bridge(fn, *loop_header, frame, out_result);
    if (e->provided) return enter_provided(fn, frame, e, out_result);
    return enter(fn, frame, *e, out_result);
}

void OsrCoordinator::request_entry(const Function& fn, const BasicBlock& header, const FastFrame& frame,
                                   const std::shared_ptr<Entry>& e) {
    TierEventScope timed(TierEventKind::OsrRequest, fn.name());
    auto fail = [&](std::string_view why) {
        timed.fail(why);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            e->state.store(Entry::State::Failed, std::memory_order_release);
            leave_bridges(&fn);
        }
    };
    FunctionDispatchTable& table = registry().dispatch_table();
    // The function's handle is where a failed guard of the code resumes;
    // one bound to another Function is not this code's.
    FunctionHandle* handle = table.get_or_create(fn.name(), &fn);
    if (!fn.parent() || !handle || handle->mir_function() != &fn) return fail("the function's handle is another's");
    if (!table.pipeline().may_optimize(fn.name())) return fail("the host keeps the function in the lower tiers");

    // Only the call targets are read here, on the interpreter's thread: its
    // type feedback grows as it runs. Planning the entry and copying it
    // with its callees read the program's MIR, which running it does not
    // change, and take milliseconds (a loop nest's liveness, the region's
    // SSA repair), so they run on the worker, ahead of the compile, while
    // the interpreter carries on with the loop.
    std::shared_ptr<ProvidedRequest> provided = request_provided(fn, header, frame, *e);
    {
        // Dropped meanwhile, by another thread's end: a later backedge asks.
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = entries_.find(&header);
        if (it == entries_.end() || it->second != e) return;
    }

    // Enqueue the whole function's Tier-2 code HERE on the mutator thread
    // (before submitting the OSR worker job) so a Tier2ModuleProvider can
    // snapshot live runtime ICs and slow-site counters on the mutator thread
    // rather than falling back to static-only specialization on a worker.
    // Skip 1-shot top-level entry/segment functions and enqueue at Normal
    // priority so OSR loop entries and genuinely hot functions compile first.
    // A coroutine's at High: its frame resumes in the body's best tier, so a
    // loop with an `await` in it (work done in frame-sized slices) runs that
    // code from its next resume on, and may have no OSR entry of its own.
    // Not while a later loop has yet to run: that loop asks in its turn.
    if (!provided || !has_unseen_loops(fn, header, *provided)) {
        MultiTierPipeline& pipeline = table.pipeline();
        const std::string_view name = fn.name();
        const bool isOneShotEntry = name == "main" ||
                                    name.rfind("main.seg", 0) == 0 ||
                                    name.find("__bronze_dyn_entry_") != std::string_view::npos;
        if (pipeline.config().enable_background_compile && !isOneShotEntry) {
            pipeline.enqueue_tier2(name, fn.parent(), handle,
                                   fn.has_coro_frame_layout() ? CompilePriority::High : CompilePriority::Normal);
        }
    }

    auto job = [this, &fn, hdr = &header, e, provided, targets = detail::speculated_call_targets(table, fn.name())] {
        // Stopped, the entry is dropped: the loop may be compiled another time.
        const uint64_t stops = stops_.load(std::memory_order_acquire);
        const bool stopping = stopping_.load(std::memory_order_acquire);
        const auto stopped = [&] {
            if (!stopping && !stopping_.load(std::memory_order_acquire) && stops_.load(std::memory_order_acquire) == stops &&
                !e->build_cancelled) return false;
            std::lock_guard<std::mutex> lock(mutex_);
            drop(e);
            return true;
        };
        if (provided && compile_provided(fn, *hdr, *provided, e)) return;
        if (stopped()) return;
        std::unique_ptr<Module> mod = copy_entry(fn, *hdr, e, targets);
        if (mod && compile_entry(fn, *mod, e)) return;
        if (stopped()) return;
        std::lock_guard<std::mutex> lock(mutex_);
        e->state.store(Entry::State::Failed, std::memory_order_release);
        leave_bridges(&fn);
    };
    if (!CompilePool::shared().submit(this, kOsrPriority, std::move(job))) return fail("the compile pool refused the job");
    if (table.pipeline().waits_for_optimized()) CompilePool::shared().wait_owner(this);
}

std::unique_ptr<Module> OsrCoordinator::copy_entry(const Function& fn, const BasicBlock& header,
                                                   const std::shared_ptr<Entry>& e,
                                                   const std::vector<std::string>& targets) {
    TierEventScope timed(TierEventKind::OsrRequest, fn.name());
    timed.set_ok(false);
    const Module* src = fn.parent();
    FunctionDispatchTable& table = registry().dispatch_table();
    std::string why;
    auto plan = plan_osr_entry(fn, header, &why);
    if (!plan) {
        timed.fail(why);
        return nullptr;
    }
    e->plan = std::move(*plan);
    e->plan.leave_check = region_has_call(e->plan);
    e->name = std::string(fn.name()) + ".osr" + std::to_string(header.id());

    // The copy: the entry function, the bodies of what it calls and of its
    // speculated call targets, every other program function declared.
    std::unique_ptr<Module> mod;
    try {
        mod = entry_module(*src);
        if (!build_osr_entry_function(e->plan, *mod, e->name, &why)) {
            timed.fail(why);
            return nullptr;
        }
        clone_callee_closure(*src, *mod, e->plan.region, targets, &fn, detail::uninlinable_callees(table));
        // Every program function the copy carries a body of has its handle
        // now: a guard of that body failing in the OSR code resumes through
        // it (compile_entry registers the resumer), and a callee the
        // interpreter had not yet called has none, which left such a
        // failure with nowhere to go.
        for (const Function* f : mod->functions()) {
            if (!f || f->block_count() == 0 || f->name() == e->name) continue;
            if (const Function* def = src->get_function(f->name())) table.get_or_create(f->name(), def);
        }
        detail::bind_declared_handles(table, *mod, *src);
    } catch (const std::exception& ex) {
        timed.fail(ex.what());
        return nullptr;
    }
    timed.set_ok(true);
    return mod;
}

bool OsrCoordinator::compile_entry(const Function& fn, Module& copy, const std::shared_ptr<Entry>& shared) {
    Entry& e = *shared;
    Module* const mod = &copy;
    TierEventScope timed(TierEventKind::OsrCompile, fn.name());
    const std::string timing_name = std::string(fn.name()) + " osr";
    PhaseTimeSubject timing_subject(timing_name);
    auto fail = [&](std::string_view why) {
        timed.fail(why);
        return false;
    };
    FunctionDispatchTable& table = registry().dispatch_table();
    MultiTierPipeline& pipeline = table.pipeline();
    FunctionHandle* handle = table.find(fn.name());
    if (!handle || handle->mir_function() != &fn) return fail("the function's handle was rebound");

    // The program's own functions this copy defines: their func_addrs yield
    // the program's addresses, their guards resume in their Functions.
    std::unordered_map<std::string, const Function*> siblings;
    for (const Function* f : mod->functions()) {
        if (!f || f->block_count() == 0 || f->name() == e.name) continue;
        const FunctionHandle* h = table.find(f->name());
        const Function* def = fn.parent()->get_function(f->name());
        if (h && def && h->mir_function() == def) siblings.emplace(std::string(f->name()), def);
    }

    std::shared_ptr<codegen::JitExecutionEngine> jit;
    try {
        std::string errors;
        if (!detail::run_tier2_optimization_pipeline(*mod, table, e.name, errors, /*allow_spec_devirt=*/true,
                                                     &stopping_)) return fail(errors);
        const Function* entry_fn = mod->get_function(e.name);
        std::string why;
        if (!entry_fn) return fail("the optimizer dropped the entry");
        if (!deopt_targets_valid(*entry_fn, &fn, why)) return fail(why);
        // Every other body's guards need a Tier-0 Function to resume in (its
        // resumer, registered below): a guard failing where there is none
        // would be fatal, so such a copy stays uncompiled.
        for (const Function* f : mod->functions()) {
            if (!f || f->block_count() == 0 || f == entry_fn) continue;
            auto sib = siblings.find(std::string(f->name()));
            if (!deopt_targets_valid(*f, sib != siblings.end() ? sib->second : nullptr, why)) return fail(why);
        }
        // A loop of a function tier 1 rejected may call another such
        // function that nothing native can call.
        if (detail::check_declared_functions(*mod, table, why) != detail::DeclaredLink::Linkable) return fail(why);
        jit = detail::make_tier2_engine(table, Target::host());
        jit->set_code_tier(debug::JitTier::Osr);
        auto known = [&](std::string_view name) { return name == fn.name() || siblings.count(std::string(name)) != 0; };
        detail::canonicalize_function_addresses(*mod, known, pipeline, *jit);
        detail::link_declared_functions(*mod, table, *jit);
        detail::link_coroutine_bodies(*mod, table, *jit);
        jit->set_cancel_flag(&stopping_);
        if (!jit->compile_and_load(*mod)) return fail("the JIT rejected the entry's module");
    } catch (const std::exception& ex) {
        return fail(ex.what());
    }

    void* entry = jit->get_symbol_address(e.name);
    if (!entry) return fail("the entry has no address after loading");
    pipeline.add_stack_maps(jit->stack_maps());
    for (const auto& lf : jit->loaded_functions()) {
        const Function* f = mod->get_function(lf.name);
        if (!f || f->block_count() == 0) continue;
        const std::string_view shown = lf.name == e.name ? fn.name() : std::string_view(lf.name);
        pipeline.notify_code_installed(
            {shown, TierLevel::Tier2_Optimized, lf.code, lf.size, &lf.lines, &mod->debug_context()});
    }
    // Weak: the entry owns the code the resumers are registered for. A
    // guard of a carried callee body failing counts against the entry as
    // its own guards do: the loop keeps calling that copy.
    std::weak_ptr<Entry> weak = shared;
    auto count_against_entry = [this, weak](const DeoptFrame& frame) {
        if (std::shared_ptr<Entry> live = weak.lock()) note_deopt(live, frame.resume_id);
    };
    for (const Function* f : mod->functions()) {
        if (!f || f->block_count() == 0) continue;
        void* addr = jit->get_symbol_address(f->name());
        if (!addr) continue;
        if (f->name() == e.name) {
            table.register_code_address(addr, fn.name());
            continue;
        }
        table.register_code_address(addr, f->name());
        auto sib = siblings.find(std::string(f->name()));
        FunctionHandle* h = sib != siblings.end() ? table.find(f->name()) : nullptr;
        std::string why;
        if (h && deopt_targets_valid(*f, sib->second, why)) {
            detail::register_tier2_resumer(table, *h, addr, sib->second, count_against_entry);
        }
    }
    detail::register_tier2_resumer(table, *handle, entry, &fn, count_against_entry);
    e.jit = std::move(jit);
    e.entry = entry;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        e.state.store(Entry::State::Ready, std::memory_order_release);
        leave_bridges(&fn);
    }
    return true;
}

bool OsrCoordinator::enter(const Function& fn, FastFrame& frame, const Entry& e, RuntimeValue& out_result) {
    const BytecodeFunction* bfn = frame.bfn;
    if (!bfn || FastInterpreter::thread_frame_top() != &frame) return false;
    // The frame's live values, where the entry reads them: a register each,
    // raw (a narrower value is read from its low bytes).
    const size_t n = e.plan.live_ins.size();
    std::vector<uint64_t> buffer(e.plan.buffer_slots(), 0);
    std::vector<uint32_t> regs(n, 0);
    for (size_t i = 0; i < n; ++i) {
        const auto& li = e.plan.live_ins[i];
        if (li.rematerialize) continue;
        const BcReg r = bfn->reg_of_ssa(li.value->id());
        if (r == kNoReg || r >= frame.num_registers) return false;
        regs[i] = r;
        buffer[i] = frame.registers[r];
    }
    std::call_once(e.resumes_known, [&] {
        bool resumable = true;
        std::vector<Entry::ExitResume> resumes;
        for (const auto& x : e.plan.exits) {
            Entry::ExitResume res;
            const uint32_t id = x.block->id();
            bool found = false;
            for (const auto& [pc, block_id] : bfn->pc_block_map) {
                if (block_id == id) {
                    res.pc = pc;
                    found = true;
                    break;
                }
            }
            for (const Value* v : x.values) {
                const BcReg r = bfn->reg_of_ssa(v->id());
                if (r == kNoReg || r >= frame.num_registers) found = false;
                res.regs.push_back(r);
            }
            if (!found) resumable = false;
            resumes.push_back(std::move(res));
        }
        e.resumes = std::move(resumes);
        e.resumable = resumable;
    });
    if (!e.resumable) return false;
    if (e.plan.leave_check) buffer[e.plan.leave_flag_slot()] = reinterpret_cast<uintptr_t>(&e.leave);
    const std::vector<Type> params{Type::ptr()};
    const std::vector<RuntimeValue> args{RuntimeValue::from_ptr(buffer.data())};
    // Counted on entry: a throw can end the OSR call.
    const bool bridge = e.baseline != nullptr;
    (bridge ? total_osr_bridges_ : total_osr_migrations_)++;
    if (!e.entered.exchange(true, std::memory_order_relaxed)) {
        record_tier_instant(bridge ? TierEventKind::OsrBridgeEnter : TierEventKind::OsrEnter, fn.name());
    }
    RuntimeValue result;
    {
        HiddenFrame hidden(frame);
        result = invoke_native_address(e.entry, fn.return_type(), &params, args);
    }
    const uint64_t left = e.plan.can_leave() ? buffer[e.plan.left_slot()] : 0;
    if (left != 1 && !bridge) {
        // The loop is done (the call finished, or the frame goes on after
        // it), and the function's tier-2 code is on its way. The next call
        // waits for it only if it would otherwise run baseline code, which
        // has no OSR and would keep a long loop there; in Tier 0 it reaches
        // this entry again at the loop's first backedge (request_tier1 holds
        // tier 1 back meanwhile), at no cost to the mutator.
        MultiTierPipeline& pipeline = registry().dispatch_table().pipeline();
        const FunctionHandle* handle = registry().dispatch_table().find(fn.name());
        const TieringFeedback* fb = registry().find_feedback(fn.name());
        const bool tier1_eligible =
            fb && fb->invocation_count() >= pipeline.config().invocation_tier1_threshold;
        const bool baseline_next = (handle && handle->tier() == TierLevel::Tier1_Baseline) ||
                                   pipeline.is_tier1_requested(fn.name()) || tier1_eligible;
        if (baseline_next && !process_exiting() && pipeline.config().enable_background_compile &&
            pipeline.background_compiler().is_queued_or_compiling(fn.name())) {
            pipeline.background_compiler().wait_for_function(fn.name(), std::chrono::milliseconds(50));
        }
    }
    if (left >= 2) {
        // Out of the loop by an exit: the frame takes the values its block
        // reads and goes on there, in the interpreter.
        const size_t k = static_cast<size_t>(left - 2);
        const auto& x = e.plan.exits[k];
        const Entry::ExitResume& res = e.resumes[k];
        for (size_t j = 0; j < x.values.size(); ++j) {
            frame.registers[res.regs[j]] = register_bits(x.values[j]->type(), buffer[e.plan.exit_slot(j)]);
        }
        frame.osr_resume_pc = res.pc;
        if (!bridge) total_osr_exits_++;
        return false;
    }
    if (left == 0) {
        out_result = result;
        return true;
    }
    // The code was invalidated (or, a bridge, is no longer needed) and left at
    // a backedge to the header with the loop's values in the buffer: the frame
    // takes them back and goes on with the backedge, in the interpreter.
    for (size_t i = 0; i < n; ++i) {
        const auto& li = e.plan.live_ins[i];
        if (li.rematerialize) continue;
        frame.registers[regs[i]] = register_bits(li.value->type(), buffer[i]);
    }
    if (!bridge) total_osr_leaves_++;
    return false;
}

} // namespace brass::runtime
