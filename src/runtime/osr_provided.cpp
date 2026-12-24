// OSR code the front end builds (MultiTierPipeline::Tier2ModuleProvider::
// build_osr_on_worker): the loop of a frame, and the rest of its function,
// rebuilt from the front end's own form with what it learnt of the run, as
// it rebuilds a whole function for tier 2. The loop's MIR is the
// interpreter's: it counts what it sees and holds every value as the
// language's general one, and passes over it do not take that back.

#include "osr_entry_state.hpp"
#include "tier2_link.hpp"

#include <brass/mir/block_liveness.hpp>
#include <brass/mir/builder.hpp>
#include <brass/core/phase_times.hpp>
#include <brass/runtime/compile_pool.hpp>
#include <brass/runtime/tier_timeline.hpp>
#include <brass/target/target.hpp>

#include <any>

namespace brass::runtime {

namespace {

// Frames whose values one header's code is built for. One more that does not
// fit, and the loop's MIR is compiled instead.
constexpr size_t kMostSeen = 4;

// The value a copy of tagged bits is a copy of.
const Value* uncast(const Value* v) {
    while (const Instruction* d = v->defining_instruction()) {
        if (d->opcode() != Opcode::bitcast_i64_tagged && d->opcode() != Opcode::bitcast_tagged_i64) break;
        v = d->operand(0);
    }
    return v;
}

// `name`(ptr buffer) -> the function's result: `body` called with its
// parameters from the buffer, a word each.
void add_entry(Module& mod, const Function& body, std::string_view name) {
    Function* out = mod.create_function(name, body.return_type(), std::vector<Type>{Type::ptr()});
    Builder b(mod);
    b.set_function(out);
    BasicBlock* entry = b.append_block("osr.entry");
    Value* buffer = b.add_block_param(entry, Type::ptr());
    b.position_at_end(entry);
    std::vector<Value*> args;
    for (size_t i = 0; i < body.param_count(); ++i) {
        args.push_back(b.build_load(body.param_type(i), buffer, static_cast<int32_t>(i * 8)));
    }
    Value* result =
        b.build_call(body.name(), body.return_type(), Span<Value* const>(args.data(), args.size()));
    if (body.return_type().is_void()) b.build_ret_void();
    else b.build_ret(result);
    out->rebuild_cfg_predecessors();
}

}  // namespace

struct OsrCoordinator::ProvidedRequest {
    std::any snapshot;
    // By frame seen at the header, the bits of the value of each id.
    std::vector<std::vector<uint64_t>> seen;
};

std::shared_ptr<OsrCoordinator::ProvidedRequest> OsrCoordinator::request_provided(const Function& fn,
                                                                                  const BasicBlock& header,
                                                                                  const FastFrame& frame) {
    if (fn.source_values().empty() || !frame.bfn) return nullptr;
    const auto provider = registry().dispatch_table().pipeline().tier2_module_provider();
    if (!provider.snapshot_osr_on_mutator || !provider.build_osr_on_worker || !provider.osr_argument) return nullptr;
    auto request = std::make_shared<ProvidedRequest>();
    std::vector<uint64_t> bits(frame.bfn->ssa_to_reg.size(), 0);
    for (size_t id = 0; id < bits.size(); ++id) {
        const BcReg r = frame.bfn->ssa_to_reg[id];
        if (r != kNoReg && r < frame.num_registers) bits[id] = frame.registers[r];
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto& seen = seen_[&header];
        if (seen.size() >= kMostSeen) return nullptr;
        seen.push_back(std::move(bits));
        request->seen = seen;
    }
    request->snapshot = provider.snapshot_osr_on_mutator(fn.name());
    if (!request->snapshot.has_value()) return nullptr;
    return request;
}

bool OsrCoordinator::compile_provided(const Function& fn, const BasicBlock& header, ProvidedRequest& request,
                                      const std::shared_ptr<Entry>& shared) {
    Entry& e = *shared;
    TierEventScope timed(TierEventKind::OsrCompile, fn.name());
    const std::string timing_name = std::string(fn.name()) + " osr";
    PhaseTimeSubject timing_subject(timing_name);
    timed.set_ok(false);
    FunctionDispatchTable& table = registry().dispatch_table();
    MultiTierPipeline& pipeline = table.pipeline();
    FunctionHandle* handle = table.find(fn.name());
    const Module* src = fn.parent();
    if (!handle || handle->mir_function() != &fn || !src) return false;
    const auto provider = pipeline.tier2_module_provider();

    std::shared_ptr<codegen::JitExecutionEngine> jit;
    MultiTierPipeline::OsrBuiltModule made;
    // The entry is named as the stub it is, for a profile's sample in it.
    const std::string body_name = std::string(fn.name()) + ".osr" + std::to_string(header.id());
    const std::string name = "__osr_enter_" + body_name;
    try {
        const auto live_in = block_live_ins(fn, {&header});
        std::unordered_map<const Value*, const Value*> held;  // a value, uncast -> the live one with its bits
        for (const Value* p : header.params()) held.emplace(uncast(p), p);
        if (const auto it = live_in.find(&header); it != live_in.end()) {
            for (const Value* v : it->second) held.emplace(uncast(v), v);
        }
        std::unordered_map<uint32_t, const Value*> by_id;
        for (const BasicBlock* bb : fn.blocks()) {
            if (!bb) continue;
            for (const Value* p : bb->params()) by_id.emplace(p->id(), p);
            for (const Instruction* inst : *bb) {
                if (inst && inst->result()) by_id.emplace(inst->result()->id(), inst->result());
            }
        }
        MultiTierPipeline::OsrRequest ask;
        ask.fn = &fn;
        ask.header = &header;
        ask.entry_name = body_name;
        ask.live = [&](uint32_t id) -> const Value* {
            const auto v = by_id.find(id);
            if (v == by_id.end()) return nullptr;
            const auto it = held.find(uncast(v->second));
            return it == held.end() ? nullptr : it->second;
        };
        ask.seen = [&](const Value& v) {
            std::vector<uint64_t> out;
            for (const auto& frame : request.seen) out.push_back(v.id() < frame.size() ? frame[v.id()] : 0);
            return out;
        };
        made = provider.build_osr_on_worker(ask, std::move(request.snapshot));
        e.build_cancelled = !made.built.module && made.built.cancelled;
        if (stopping_.load(std::memory_order_acquire)) return false;
        Module* mod = made.built.module.get();
        if (!mod) return false;
        const Function* body = mod->get_function(body_name);
        if (!body || body->param_count() != made.arguments.size() || body->return_type() != fn.return_type() ||
            body->return_type().is_vector()) {
            return false;
        }
        detail::bind_declared_handles(table, *mod, *src);
        add_entry(*mod, *body, name);

        std::string errors;
        if (!detail::run_tier2_optimization_pipeline(*mod, table, name, errors, /*allow_spec_devirt=*/false, &stopping_)) {
            timed.fail(errors);
            return false;
        }
        jit = detail::make_tier2_engine(table, Target::host());
        jit->set_code_tier(debug::JitTier::Osr);
        jit->set_lower_tier_resumes(!made.built.self_contained_resumes);
        for (const auto& [symbol, addr] : made.built.extra_symbols) jit->register_external_symbol(symbol, addr);
        std::string why;
        if (detail::check_declared_functions(*mod, table, why) != detail::DeclaredLink::Linkable) {
            timed.fail(why);
            return false;
        }
        const auto known = [&](std::string_view f) {
            const FunctionHandle* h = table.find(f);
            return h && h->mir_function() && h->mir_function() == src->get_function(f);
        };
        detail::canonicalize_function_addresses(*mod, known, pipeline, *jit);
        detail::link_declared_functions(*mod, table, *jit);
        detail::link_coroutine_bodies(*mod, table, *jit);
        jit->set_cancel_flag(&stopping_);
        if (!jit->compile_and_load(*mod)) {
            timed.fail("the JIT rejected the entry's module");
            return false;
        }
    } catch (const std::exception& ex) {
        timed.fail(ex.what());
        return false;
    }

    void* entry = jit->get_symbol_address(name);
    if (!entry) return false;
    pipeline.add_stack_maps(jit->stack_maps());
    const Module& mod = *made.built.module;
    for (const auto& lf : jit->loaded_functions()) {
        const Function* f = mod.get_function(lf.name);
        if (!f || f->block_count() == 0) continue;
        // The entry is no call of the program's: only its body is the function
        // to a stack or a profile.
        if (lf.name == name) continue;
        const bool own = lf.name == body_name;
        pipeline.notify_code_installed({own ? fn.name() : std::string_view(lf.name), TierLevel::Tier2_Optimized, lf.code,
                                        lf.size, &lf.lines, &mod.debug_context()});
    }
    for (const Function* f : mod.functions()) {
        if (!f || f->block_count() == 0) continue;
        if (f->name() == name) continue;
        const bool own = f->name() == body_name;
        if (void* addr = jit->get_symbol_address(f->name())) {
            table.register_code_address(addr, own ? fn.name() : f->name());
        }
    }
    e.name = name;
    e.jit = std::move(jit);
    e.owner = std::move(made.built.resource_owner);
    e.arguments = std::move(made.arguments);
    e.entry = entry;
    e.provided = true;
    timed.set_ok(true);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        e.state.store(Entry::State::Ready, std::memory_order_release);
    }
    return true;
}

bool OsrCoordinator::enter_provided(const Function& fn, FastFrame& frame, const std::shared_ptr<Entry>& shared,
                                    RuntimeValue& out_result) {
    const Entry& e = *shared;
    const BytecodeFunction* bfn = frame.bfn;
    if (!bfn || FastInterpreter::thread_frame_top() != &frame) return false;
    const auto provider = registry().dispatch_table().pipeline().tier2_module_provider();
    if (!provider.osr_argument) return false;
    std::vector<uint64_t> buffer(e.arguments.size() + 1, 0);
    for (size_t i = 0; i < e.arguments.size(); ++i) {
        const auto& arg = e.arguments[i];
        const BcReg r = bfn->reg_of_ssa(arg.value->id());
        if (r == kNoReg || r >= frame.num_registers) return false;
        if (provider.osr_argument(arg.held, frame.registers[r], buffer[i])) continue;
        // Not the values it was built to take: the next backedge asks again,
        // with this frame's among the ones to be built for.
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = entries_.find(e.header);
        if (it != entries_.end() && it->second == shared) {
            retired_.push_back(shared);
            entries_.erase(it);
        }
        return false;
    }
    const std::vector<Type> params{Type::ptr()};
    const std::vector<RuntimeValue> args{RuntimeValue::from_ptr(buffer.data())};
    // Counted on entry: a throw can end the call.
    total_osr_migrations_++;
    if (!e.entered.exchange(true, std::memory_order_relaxed)) record_tier_instant(TierEventKind::OsrEnter, fn.name());
    HiddenFrame hidden(frame);
    out_result = invoke_native_address(e.entry, fn.return_type(), &params, args);
    return true;
}

}  // namespace brass::runtime
