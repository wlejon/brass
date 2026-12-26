// Deoptimization of tier-2 code into Tier 0: install-time validation of
// every guard's deopt target, and the continuation that finishes a call in
// the interpreter when an optimized guard fails.
#include <brass/runtime/multi_tier_pipeline.hpp>
#include <brass/runtime/code_installer.hpp>
#include <brass/runtime/deopt.hpp>
#include <brass/runtime/tier_timeline.hpp>
#include <brass/interpreter/interpreter.hpp>
#include <brass/vm/fast_interpreter.hpp>
#include <brass/runtime/host_symbols.hpp>
#include <brass/gc/native_frames.hpp>
#include <brass/gc/runtime_gc.hpp>
#include <brass/gc/heap.hpp>
#include <cstdio>
#include <type_traits>
#include <cstdlib>
#include <optional>
#include <string>

namespace brass::runtime {

namespace {

const Instruction* find_guard(const Function& fn, uint32_t resume_id) {
    for (const auto* bb : fn.blocks()) {
        if (!bb) continue;
        for (const auto* inst : *bb) {
            if (inst && inst->opcode() == Opcode::guard && inst->resume_id() == resume_id) return inst;
        }
    }
    return nullptr;
}

const Function* exit_stub_of(const Function& fn, const Instruction& guard) {
    const Module* mod = fn.parent();
    if (!mod || guard.symbol().empty()) return nullptr;
    return mod->get_function(guard.symbol());
}

[[noreturn]] void deopt_fatal(const std::string& msg) {
    std::fprintf(stderr, "brass: fatal deoptimization error: %s\n", msg.c_str());
    std::fflush(stderr);
    std::abort();
}

// Raw slot bits as the value the interpreter holds for a value of type `t`.
// Narrow integer/float types are zero-extended to match FastInterpreter and
// OsrCoordinator::register_bits.
RuntimeValue materialize(Type t, uint64_t bits) {
    switch (t.kind()) {
        case TypeKind::I8:
            bits &= 0xFFull;
            break;
        case TypeKind::I16:
        case TypeKind::F16:
        case TypeKind::BF16:
            bits &= 0xFFFFull;
            break;
        case TypeKind::I32:
        case TypeKind::F32:
            bits &= 0xFFFFFFFFull;
            break;
        default:
            break;
    }
    return RuntimeValue::from_bits(t, bits);
}

} // namespace

bool deopt_targets_valid(const Function& optimized, const Function* tier0, std::string& why) {
    // Tier 0's guards by resume id, built on the first guard: one walk of
    // its body rather than one per guard of the optimized copy. Its body may
    // have been released since it ran, so it is held (and built again if
    // need be) from the first guard on.
    std::optional<Module::BodyRead> tier0_read;
    std::optional<std::unordered_map<uint32_t, const Instruction*>> tier0_guards;
    for (const auto* bb : optimized.blocks()) {
        if (!bb) continue;
        for (const auto* inst : *bb) {
            if (!inst || inst->opcode() != Opcode::guard) continue;
            const std::string site = "guard (resume id " + std::to_string(inst->resume_id()) + ")";
            if (!tier0) {
                why = site + " but no Tier-0 function to resume in";
                return false;
            }
            if (!tier0_guards) {
                tier0_read.emplace(*tier0);
                tier0_guards = tier0->guards_by_resume_id();
            }
            const auto git = tier0_guards->find(inst->resume_id());
            const Instruction* g = git == tier0_guards->end() ? nullptr : git->second;
            if (!g) {
                why = site + " has no matching guard in the Tier-0 function";
                return false;
            }
            if (g->state_map().size() != inst->state_map().size()) {
                why = site + " state map has " + std::to_string(inst->state_map().size()) +
                      " values, Tier-0 guard has " + std::to_string(g->state_map().size());
                return false;
            }
            // The resume id names the same guard: the same exit, and state
            // values the Tier-0 guard reads as the types the optimized code
            // wrote (a value retyped by optimization, say f64 demoted to i64,
            // would be rebuilt from the wrong bits).
            if (g->symbol() != inst->symbol()) {
                why = site + " exits to '" + std::string(inst->symbol()) + "' but the Tier-0 guard exits to '" +
                      std::string(g->symbol()) + "'";
                return false;
            }
            for (size_t i = 0; i < g->state_map().size(); ++i) {
                const Value* ov = inst->state_map()[i];
                const Value* tv = g->state_map()[i];
                if (!ov || !tv) {
                    why = site + " state value " + std::to_string(i) + " is null";
                    return false;
                }
                if (ov->type() != tv->type()) {
                    why = site + " state value " + std::to_string(i) + " is " + std::string(ov->type().name()) +
                          " but the Tier-0 guard's is " + std::string(tv->type().name());
                    return false;
                }
            }
            if (!exit_stub_of(*tier0, *g) && !tier0->get_resume_target(g->resume_id())) {
                why = site + " has neither an exit stub function nor a resume target";
                return false;
            }
        }
    }
    return true;
}

uint64_t MultiTierPipeline::resume_after_deopt(FunctionHandle& handle, const DeoptFrame& frame) {
    return resume_after_deopt(handle, frame, *table_);
}

uint64_t MultiTierPipeline::resume_after_deopt(FunctionHandle& handle, const DeoptFrame& frame,
                                               FunctionDispatchTable& table) {
    const Function* fn = handle.mir_function();
    if (!fn) {
        deopt_fatal("optimized code of '" + std::string(handle.name()) + "' deoptimized but its MIR is gone");
    }
    return resume_after_deopt(handle, frame, table, *fn);
}

uint64_t MultiTierPipeline::resume_after_deopt(FunctionHandle& handle, const DeoptFrame& frame,
                                               FunctionDispatchTable& table, const Function& compiled_from) {
    if (&table != table_) {
        // The deopt counts and the Tier-0 config are this pipeline's
        // program's; resuming another program's code here would mix them.
        deopt_fatal("tier-2 code of '" + std::string(handle.name()) +
                    "' deoptimized into the pipeline of a different program");
    }
    const Function* fn = &compiled_from;
    // The handle may have been rebound to another Function since this code
    // was compiled (rebind_mir_function keeps the code for frames still
    // running it): the frame resumes in the Function it was compiled from,
    // and its failures say nothing about the handle's current code.
    const bool current_code = handle.mir_function() == fn;
    const std::string fname(fn->name());
    // The guard's state and exits, read from the Tier-0 body (built again
    // if it was released since it ran) and held only while read: the
    // continuation runs bytecode.
    std::vector<RuntimeValue> state;
    const Function* stub = nullptr;
    bool has_resume = false;
    {
        Module::BodyRead read(*fn);
        const Instruction* guard = find_guard(*fn, frame.resume_id);
        if (!guard) {
            deopt_fatal("no guard with resume id " + std::to_string(frame.resume_id) + " in '" + fname + "'");
        }
        const auto& state_map = guard->state_map();
        if (state_map.size() != frame.count) {
            deopt_fatal("deopt frame of '" + fname + "' carries " + std::to_string(frame.count) +
                        " values, guard expects " + std::to_string(state_map.size()));
        }
        state.reserve(frame.count);
        for (size_t i = 0; i < frame.count; ++i) {
            const Value* sv = state_map[i];
            state.push_back(materialize(sv ? sv->type() : Type::i64(), frame.slots[i]));
        }
        stub = exit_stub_of(*fn, *guard);
        has_resume = fn->get_resume_target(frame.resume_id) != nullptr;
    }

    tier2_deopts_.fetch_add(1, std::memory_order_relaxed);
    if (tier_timeline_enabled()) {
        record_tier_instant(TierEventKind::Deopt,
                            std::string(handle.name()) + " guard=" + std::to_string(frame.resume_id));
    }
    if (current_code) charge_deopt(handle, table, frame.resume_id);

    // The same exits the interpreter's guard takes, in its order.
    if (!stub && !has_resume) {
        deopt_fatal("guard " + std::to_string(frame.resume_id) + " of '" + fname +
                    "' has neither an exit stub nor a resume target");
    }
    // Resume in the interpreter whose frames called into this native code,
    // if it runs this program, as a native-to-Tier-0 call re-enters it
    // (call_tier0_from_native): the continuation then allocates in its
    // heap, and the gcrefs it holds are that GC's roots.
    Interpreter* active = Interpreter::active_on_thread();
    if (active && &active->dispatch_table() == &table) {
        RuntimeValue result = active->resume_from_native(*fn, frame.resume_id, state);
        return result.is_void() ? 0 : result.raw_bits();
    }
    FastInterpreter* active_fast = FastInterpreter::current();
    if (active_fast && &active_fast->dispatch_table() == &table) {
        RuntimeValue result = active_fast->resume_from_native(*fn, frame.resume_id, state);
        return result.is_void() ? 0 : result.raw_bits();
    }
    // Otherwise (a host entered the native code) a fresh interpreter
    // finishes the call in the thread's active GC (run_fresh_tier0).
    RuntimeValue result = stub ? run_fresh_tier0(table, stub, state)
                               : run_fresh_tier0(table, nullptr, state, fn, frame.resume_id);
    return result.is_void() ? 0 : result.raw_bits();
}

void MultiTierPipeline::drop_optimized(FunctionHandle& handle, TieringFeedback& fb, uint32_t resume_id) {
    handle.invalidate_optimized();
    // Tier-1 callers reach tier-2 code through the function's lazy stub,
    // which may still jump to the dropped code: re-armed, it resolves to
    // whatever code the handle has now on its next call.
    if (const auto& lazy = baseline_compiler_.lazy_symbols(); lazy && lazy->resolved_target(handle.name())) {
        lazy->define(handle.name(), nullptr);
    }
    fb.set_tier(handle.tier());
    tier2_invalidations_.fetch_add(1, std::memory_order_relaxed);
    record_tier_instant(TierEventKind::Invalidate, handle.name());
    notify_invalidation(handle.name(), resume_id);
}

bool MultiTierPipeline::drop_left_code(std::string_view fn_name, uint32_t resume_id) {
    FunctionHandle* handle = table_->find(fn_name);
    if (!handle || handle->tier() != TierLevel::Tier2_Optimized) return false;
    TieringFeedback& fb = table_->tiering().get_feedback(fn_name);
    if (fb.is_bailout_set() || fb.reoptimizations() >= kMaxReoptimizations) return false;
    fb.record_reoptimization();
    fb.hold_tier2();
    drop_optimized(*handle, fb, resume_id);
    fb.check_tier_up_at_next_call();
    return true;
}

void MultiTierPipeline::charge_deopt(FunctionHandle& handle, FunctionDispatchTable& table, uint32_t resume_id) {
    TieringFeedback& fb = table.tiering().get_feedback(handle.name());
    fb.record_deopt(resume_id);
    if (handle.tier() != TierLevel::Tier2_Optimized || !fb.is_speculation_invalid(resume_id)) return;
    // The speculation is wrong for this program: stop entering the
    // optimized code. With a front pass, a recompile asks the front end
    // again, and its feedback now records what failed here (the
    // continuation ran the lower tier's path), so the function may tier
    // up again, a bounded number of times. Otherwise tier 2 has no
    // non-speculating variant to fall back to, and it never recompiles.
    drop_optimized(handle, fb, resume_id);
    if (tier2_front_pass() && fb.record_reoptimization() <= kMaxReoptimizations) {
        fb.clear_deopts();
        fb.clear_bailout();
        // Tier-1 code asks for Tier 2 again from its invocation hook. A
        // function the baseline tier rejected is back in Tier 0, whose
        // counting asks again once its promotion check is re-armed.
        if (fb.tier1_rejected()) fb.rearm_tier0_promotion();
    } else {
        fb.trigger_bailout("guard " + std::to_string(resume_id) + " failed repeatedly in tier-2 code");
    }
}

void MultiTierPipeline::note_carried_deopt(FunctionHandle& owner, const Function* compiled_from, void* owner_entry,
                                           uint32_t resume_id) {
    // The owner's current code is the one carrying the failed copy; code it
    // has since replaced or dropped is not charged again.
    if (owner.mir_function() != compiled_from || owner.native_entry() != owner_entry) return;
    charge_deopt(owner, *table_, resume_id);
}

std::unique_ptr<FastInterpreter> MultiTierPipeline::take_fresh_interpreter(FunctionDispatchTable& table, Module* mod,
                                                                           uint64_t& symbols_gen) {
    std::unique_ptr<FastInterpreter> interp;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        symbols_gen = symbols_gen_;
    }
    {
        std::lock_guard<std::mutex> lock(fresh_pool_mutex_);
        for (size_t i = fresh_pool_.size(); i-- > 0;) {
            FreshInterpreter& f = fresh_pool_[i];
            if (f.mod == mod && f.table == &table && f.symbols_gen == symbols_gen) {
                interp = std::move(f.interp);
                fresh_pool_.erase(fresh_pool_.begin() + static_cast<std::ptrdiff_t>(i));
                break;
            }
        }
    }
    if (interp) {
        // As a new interpreter would: the thread's current heap, a fresh TLS
        // block.
        interp->use_heap(gc::Heap::current());
        interp->set_tls_block(0);
        return interp;
    }
    interp = std::make_unique<FastInterpreter>();
    interp->set_dispatch_table(&table);
    if (mod) {
        std::lock_guard<std::mutex> lock(mutex_);
        setup_fast_interpreter(*interp, *mod);
    }
    return interp;
}

void MultiTierPipeline::keep_fresh_interpreter(std::unique_ptr<FastInterpreter> interp, FunctionDispatchTable& table,
                                               Module* mod, uint64_t symbols_gen) noexcept {
    // Only one on a heap it does not own (a private heap dies with it), and
    // a few: nested fresh runs are rare and shallow.
    constexpr size_t kMaxKept = 8;
    if (!interp || !interp->is_parkable()) return;
    interp->park_heap();
    std::unique_ptr<FastInterpreter> dropped;
    std::lock_guard<std::mutex> lock(fresh_pool_mutex_);
    if (fresh_pool_.size() >= kMaxKept) {
        dropped = std::move(fresh_pool_.front().interp);
        fresh_pool_.erase(fresh_pool_.begin());
    }
    try {
        fresh_pool_.push_back({std::move(interp), mod, &table, symbols_gen});
    } catch (...) {
    }
}

void MultiTierPipeline::drop_fresh_interpreters(const Module* mod) noexcept {
    std::vector<FreshInterpreter> dropped;
    std::lock_guard<std::mutex> lock(fresh_pool_mutex_);
    for (auto it = fresh_pool_.begin(); it != fresh_pool_.end();) {
        if (!mod || it->mod == mod) {
            dropped.push_back(std::move(*it));
            it = fresh_pool_.erase(it);
        } else {
            ++it;
        }
    }
}

RuntimeValue MultiTierPipeline::run_fresh_tier0(FunctionDispatchTable& table, const Function* fn,
                                                const std::vector<RuntimeValue>& args, const Function* resume_fn,
                                                uint32_t resume_id) {
    const Function* owner = fn ? fn : resume_fn;
    Module* mod = owner ? owner->parent() : nullptr;
    const std::string where(owner ? owner->name() : std::string_view("?"));
    // The fresh interpreter's heap dies when it returns: a gcref result
    // into it would dangle.
    auto check_result = [&](RuntimeValue r, const gc::Heap& private_heap) {
        if (r.is_gcref() && private_heap.contains(static_cast<uintptr_t>(r.raw_bits() & gc::kAddressMask))) {
            deopt_fatal("'" + where + "' finished in a fresh Tier-0 interpreter and returned a gcref into its "
                        "private heap; bind a gc::Heap for the thread (gc::HeapScope) or enter the native "
                        "code from the Tier-0 interpreter");
        }
        return r;
    };
    // Either interpreter allocates from the thread's current heap, which the
    // native code on this thread allocates from and whose objects it and its
    // caller hold; its frames are that heap's roots. They are also published
    // as thread roots (brass_append_native_frame_roots), which every
    // collection on the thread visits whichever heap the interpreter uses.
    auto run = [&](auto& interp) {
        using Interp = std::remove_reference_t<decltype(interp)>;
        ThreadRootsScope roots([](void* ctx, std::vector<uintptr_t*>& out) {
            static_cast<Interp*>(ctx)->collect_all_roots(out);
        }, &interp);
        RuntimeValue r = fn ? interp.run(*fn, args) : interp.resume(*resume_fn, resume_id, args);
        return interp.owns_heap() ? check_result(r, interp.heap()) : r;
    };
    if (config_.use_fast_interpreter()) {
        uint64_t gen = 0;
        std::unique_ptr<FastInterpreter> interp = take_fresh_interpreter(table, mod, gen);
        // A run that throws may leave the interpreter mid-frame: it is not
        // kept then.
        RuntimeValue r = run(*interp);
        keep_fresh_interpreter(std::move(interp), table, mod, gen);
        return r;
    }
    // As execute() sets up the oracle interpreter.
    Interpreter interp;
    interp.set_dispatch_table(&table);
    install_host_symbols(interp);
    return run(interp);
}

} // namespace brass::runtime
