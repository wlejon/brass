// OSR entry functions (osr_entry.hpp): the plan (liveness at the entry
// block, the region reachable from it) and the function built from it.

#include <brass/mir/osr_entry.hpp>
#include <brass/mir/block_liveness.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/coro_transform.hpp>
#include <brass/mir/sroa.hpp>
#include <brass/mir/uses.hpp>
#include <brass/mir/verifier.hpp>
#include "ir_clone.hpp"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>

namespace brass {

namespace {

bool fail(std::string* why, std::string msg) {
    if (why) *why = std::move(msg);
    return false;
}

bool is_rematerializable(const Value* v) {
    const Instruction* def = v->is_instruction() ? v->defining_instruction() : nullptr;
    if (!def || def->operand_count() != 0) return false;
    return is_constant(def->opcode()) || def->opcode() == Opcode::func_addr;
}

} // namespace

std::optional<OsrEntryPlan> plan_osr_entry(const Function& fn, const BasicBlock& block, std::string* why) {
    // A guard's resume target is not the entry function's to have: it carries
    // the guard (not the resume table), and a failure in it finishes the call
    // in Tier 0, at the original function's target. A lowered coroutine's
    // suspend writes its state to the coroutine's frame and returns, and only
    // the dispatch at the body's entry goes to its resume block, so the loop
    // is what runs between two suspends, and a suspend in it is a `ret`.
    if (fn.has_coro_frame_layout() && !is_lowered_coro_body(fn)) {
        fail(why, "a coroutine body not lowered yet");
        return std::nullopt;
    }
    for (const auto& rp : fn.resume_points()) {
        if (!fn.find_guard(rp.first) && !(fn.has_coro_frame_layout() && (rp.first & kCoroSuspendResumeIdBit))) {
            fail(why, "resume point " + std::to_string(rp.first) + " belongs to no guard");
            return std::nullopt;
        }
    }
    if (fn.entry_block() == &block) {
        fail(why, "the entry block is not an OSR entry");
        return std::nullopt;
    }

    OsrEntryPlan plan;
    plan.function = &fn;
    plan.block = &block;

    // The region: the loop the block heads, every block reachable from it
    // that reaches it again (the block's strongly connected component,
    // nested loops included).
    std::unordered_set<const BasicBlock*> reach{&block};
    std::unordered_map<const BasicBlock*, std::vector<const BasicBlock*>> preds;
    std::vector<const BasicBlock*> work{&block};
    while (!work.empty()) {
        const BasicBlock* bb = work.back();
        work.pop_back();
        for (const BasicBlock* s : bb->successors()) {
            if (!s) continue;
            preds[s].push_back(bb);
            if (reach.insert(s).second) work.push_back(s);
        }
    }
    if (!preds.count(&block)) {
        fail(why, "every way back to the block is through a suspend");
        return std::nullopt;
    }
    std::unordered_set<const BasicBlock*> loop{&block};
    work.assign(1, &block);
    while (!work.empty()) {
        const BasicBlock* bb = work.back();
        work.pop_back();
        for (const BasicBlock* p : preds[bb]) {
            if (loop.insert(p).second) work.push_back(p);
        }
    }
    // A landing pad an invoke in the loop unwinds to cannot be an exit (a pad
    // begins its block, and the exception exists only in the code that
    // caught it): the pad's block comes along, and its own edges out are
    // exits.
    std::unordered_set<const BasicBlock*> in_region = loop;
    for (const BasicBlock* bb : loop) {
        const Instruction* term = bb->terminator();
        if (term && term->opcode() == Opcode::invoke && term->unwind_target().block) {
            in_region.insert(term->unwind_target().block);
        }
    }
    std::vector<const BasicBlock*> exit_blocks;
    for (const BasicBlock* bb : fn.blocks()) {
        if (!bb || !in_region.count(bb)) continue;
        plan.region.push_back(bb);
    }
    {
        std::unordered_set<const BasicBlock*> seen;
        for (const BasicBlock* bb : plan.region) {
            for (const BasicBlock* s : bb->successors()) {
                if (s && !in_region.count(s) && seen.insert(s).second) exit_blocks.push_back(s);
            }
        }
    }

    std::vector<const BasicBlock*> targets{&block};
    targets.insert(targets.end(), exit_blocks.begin(), exit_blocks.end());
    const auto live_in = block_live_ins(fn, targets);
    auto sorted_live = [&](const BasicBlock* bb) {
        std::vector<const Value*> live(live_in.at(bb).begin(), live_in.at(bb).end());
        std::sort(live.begin(), live.end(), [](const Value* a, const Value* b) { return a->id() < b->id(); });
        return live;
    };
    auto carried = [&](const Value* v) -> bool {
        const Type t = v->type();
        if (t.is_vector()) return fail(why, "value %" + std::to_string(v->id()) + " is a vector");
        return true;
    };

    for (const Value* p : block.params()) {
        if (!carried(p)) return std::nullopt;
        plan.live_ins.push_back({p, is_rematerializable(p)});
    }
    for (const Value* v : sorted_live(&block)) {
        if (!carried(v)) return std::nullopt;
        // One defined in the region goes through a stack slot (below), and
        // no slot is a gcref's root. One from outside it (a coroutine's own
        // frame) is loaded once, on entry.
        const BasicBlock* def = v->is_block_param()          ? v->defining_block()
                                : v->defining_instruction() ? v->defining_instruction()->parent()
                                                            : nullptr;
        if (v->type().is_gcref() && def && in_region.count(def)) {
            fail(why, "value %" + std::to_string(v->id()) + " is a gcref an enclosing loop defines");
            return std::nullopt;
        }
        plan.live_ins.push_back({v, is_rematerializable(v)});
    }
    // Every value an exit block reads goes back to the frame, constants
    // too: the interpreter never ran a definition the code ran for it.
    for (const BasicBlock* x : exit_blocks) {
        OsrEntryPlan::Exit exit;
        exit.block = x;
        for (const Value* p : x->params()) exit.values.push_back(p);
        for (const Value* v : sorted_live(x)) exit.values.push_back(v);
        for (const Value* v : exit.values) {
            if (!carried(v)) return std::nullopt;
        }
        plan.exits.push_back(std::move(exit));
    }
    return plan;
}

bool region_has_call(const OsrEntryPlan& plan) {
    for (const BasicBlock* bb : plan.region) {
        for (const Instruction* inst : *const_cast<BasicBlock*>(bb)) {
            if (inst && is_call(inst->opcode())) return true;
        }
    }
    return false;
}

namespace {

// Every backedge to `header` goes through a poll of the leave flag: set, the
// frame's live values go back to the buffer and the function returns.
void add_leave_check(const OsrEntryPlan& plan, Function& out, Builder& b, Value* buffer, Value* flag_addr,
                     BasicBlock* header, const ir::ValueMap& values, const std::vector<BasicBlock*>& latches) {
    BasicBlock* poll = ir::new_block(out, "osr.poll");
    BasicBlock* leave = ir::new_block(out, "osr.leave");
    std::vector<Value*> poll_params;
    std::vector<Value*> leave_params;
    for (const Value* p : plan.block->params()) {
        poll_params.push_back(ir::new_block_param(out, poll, p->type()));
        leave_params.push_back(ir::new_block_param(out, leave, p->type()));
    }
    for (BasicBlock* bb : latches) {
        Instruction* term = bb->terminator();
        if (!term) continue;
        for_each_edge(*term, [&](BranchTarget& t) {
            if (t.block == header) t.block = poll;
        });
    }

    b.position_at_end(poll);
    Value* flag = b.build_load(Type::i64(), flag_addr);
    Value* set = b.build_ne(flag, b.build_iconst_i64(0));
    const Span<Value* const> args(poll_params.data(), poll_params.size());
    b.build_br_if(set, leave, args, header, args);

    b.position_at_end(leave);
    for (size_t i = 0; i < plan.live_ins.size(); ++i) {
        const auto& li = plan.live_ins[i];
        if (li.rematerialize) continue;
        Value* v = i < leave_params.size() ? leave_params[i] : values.at(li.value);
        b.build_store(li.value->type(), buffer, static_cast<int32_t>(i * 8), v);
    }
    b.build_store(Type::i64(), buffer, static_cast<int32_t>(plan.left_slot() * 8), b.build_iconst_i64(1));
    const Type rt = out.return_type();
    if (rt.is_void()) {
        b.build_ret_void();
    } else {
        b.build_ret(b.build_load(rt, buffer, static_cast<int32_t>((plan.left_slot() + 1) * 8)));
    }
}

} // namespace

Function* build_osr_entry_function(const OsrEntryPlan& plan, Module& dst, std::string_view name, std::string* why) {
    const Function& fn = *plan.function;
    const std::vector<Type> params{Type::ptr()};
    Function* out = dst.create_function(name, fn.return_type(), params);
    out->set_allow_fp_reassociation(fn.allow_fp_reassociation());
    // New blocks and values are numbered past fn's.
    uint32_t max_block = 0;
    uint32_t max_value = 0;
    for (const BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        max_block = std::max(max_block, bb->id());
        for (const Value* p : bb->params()) max_value = std::max(max_value, p->id());
        for (const Instruction* inst : *const_cast<BasicBlock*>(bb)) {
            if (inst && inst->result()) max_value = std::max(max_value, inst->result()->id());
        }
    }
    out->set_next_block_id(max_block + 1);
    out->set_next_value_id(max_value + 1);

    std::unordered_set<const BasicBlock*> in_region(plan.region.begin(), plan.region.end());

    // The entry: every live value, loaded or recomputed.
    Builder b(dst);
    b.set_function(out);
    BasicBlock* entry = b.append_block("osr.entry");
    Value* buffer = b.add_block_param(entry, Type::ptr());
    b.position_at_end(entry);
    ir::ValueMap values;
    ir::BlockMap blocks;
    std::vector<std::pair<const Value*, Value*>> incoming;  // live value -> its value on entry
    for (size_t i = 0; i < plan.live_ins.size(); ++i) {
        const auto& li = plan.live_ins[i];
        Value* v = nullptr;
        if (li.rematerialize) {
            Instruction* copy = ir::clone_shell(*out, *li.value->defining_instruction(), values);
            entry->append_instruction(copy);
            copy->set_parent(entry);
            v = copy->result();
        } else {
            v = b.build_load(li.value->type(), buffer, static_cast<int32_t>(i * 8));
        }
        incoming.emplace_back(li.value, v);
    }
    const bool leave_check = plan.leave_check && !fn.return_type().is_vector();
    Value* flag_addr =
        leave_check ? b.build_load(Type::ptr(), buffer, static_cast<int32_t>(plan.leave_flag_slot() * 8)) : nullptr;

    // A live value defined in the region (an enclosing loop's, reached again
    // through its latch) has two definitions in the entry function: the
    // entry's and its own. It goes through a stack slot, stored at both.
    std::unordered_map<const Value*, Value*> slots;  // fn's value -> slot
    std::vector<Value*> header_args;
    for (size_t i = 0; i < incoming.size(); ++i) {
        const Value* v = incoming[i].first;
        const bool header_param = i < plan.block->param_count();
        if (header_param) {
            header_args.push_back(incoming[i].second);
            continue;
        }
        const BasicBlock* def_block = v->is_block_param() ? v->defining_block()
                                      : v->defining_instruction() ? v->defining_instruction()->parent()
                                                                  : nullptr;
        if (def_block && in_region.count(def_block) && !plan.live_ins[i].rematerialize) {
            // A tagged value's slot is a root, as its value is.
            Value* slot = v->type().is_tagged() ? b.build_alloca_tagged(1) : b.build_alloca(8, 8);
            b.build_store(v->type(), slot, 0, incoming[i].second);
            slots.emplace(v, slot);
        } else {
            values[v] = incoming[i].second;
        }
    }

    // The region, cloned: blocks and their parameters first, then the
    // instructions, then their uses.
    for (const BasicBlock* src_bb : plan.region) {
        BasicBlock* bb = ir::new_block(*out, src_bb->name());
        bb->set_cold(src_bb->is_cold());
        blocks[src_bb] = bb;
        for (const Value* p : src_bb->params()) values[p] = ir::new_block_param(*out, bb, p->type());
    }
    // An exit's block stands for the block it leaves to: an edge out of the
    // loop, cloned, lands in it with the arguments that block would get.
    const Type rt = fn.return_type();
    if (!plan.exits.empty() && rt.is_vector()) {
        fail(why, "a loop with exits in a function returning a vector");
        return nullptr;
    }
    std::vector<BasicBlock*> stubs;
    for (const auto& x : plan.exits) {
        BasicBlock* stub = ir::new_block(*out, "osr.exit");
        stub->set_cold(true);
        for (const Value* p : x.block->params()) ir::new_block_param(*out, stub, p->type());
        blocks[x.block] = stub;
        stubs.push_back(stub);
    }
    b.build_br(blocks.at(plan.block), Span<Value* const>(header_args.data(), header_args.size()));

    std::vector<std::pair<const Instruction*, Instruction*>> cloned;
    for (const BasicBlock* src_bb : plan.region) {
        BasicBlock* bb = blocks.at(src_bb);
        for (const Instruction* inst : *const_cast<BasicBlock*>(src_bb)) {
            if (!inst) continue;
            Instruction* copy = ir::clone_shell(*out, *inst, values);
            bb->append_instruction(copy);
            copy->set_parent(bb);
            cloned.emplace_back(inst, copy);
        }
    }
    // A rematerialized live value (a constant, a function's address) is the
    // same wherever it is computed: every use reads the entry's copy, which
    // dominates the region, even where the region defines it too (an
    // enclosing loop's body, reached again through its latch). Its clone
    // there is left unused.
    for (size_t i = 0; i < incoming.size(); ++i) {
        if (plan.live_ins[i].rematerialize) values[incoming[i].first] = incoming[i].second;
    }
    for (const auto& [src_inst, copy] : cloned) ir::clone_uses(*src_inst, *copy, values, blocks);

    // Each exit writes the values its block reads and says which exit it is.
    for (size_t k = 0; k < plan.exits.size(); ++k) {
        const auto& x = plan.exits[k];
        BasicBlock* stub = stubs[k];
        b.position_at_end(stub);
        const size_t nparams = x.block->param_count();
        for (size_t j = 0; j < x.values.size(); ++j) {
            const Value* v = x.values[j];
            Value* src = nullptr;
            if (j < nparams) {
                src = stub->params()[j];
            } else if (auto it = values.find(v); it != values.end()) {
                src = it->second;
            } else {
                fail(why, "value %" + std::to_string(v->id()) + " read after the loop is not the loop's");
                return nullptr;
            }
            b.build_store(v->type(), buffer, static_cast<int32_t>(plan.exit_slot(j) * 8), src);
        }
        b.build_store(Type::i64(), buffer, static_cast<int32_t>(plan.left_slot() * 8),
                      b.build_iconst_i64(static_cast<int64_t>(2 + k)));
        if (rt.is_void()) {
            b.build_ret_void();
        } else {
            b.build_ret(b.build_load(rt, buffer, static_cast<int32_t>((plan.left_slot() + 1) * 8)));
        }
    }

    if (leave_check) {
        std::vector<BasicBlock*> region_blocks;
        for (const BasicBlock* src_bb : plan.region) region_blocks.push_back(blocks.at(src_bb));
        add_leave_check(plan, *out, b, buffer, flag_addr, blocks.at(plan.block), values, region_blocks);
    }

    if (!slots.empty()) {
        // Every read of a slotted value loads the slot just before it, and
        // each of its definitions in the region stores to it; SROA then
        // rebuilds the value's SSA form with block parameters.
        std::unordered_map<const Value*, std::pair<Value*, Type>> by_clone;  // clone -> (slot, type)
        for (const auto& [v, slot] : slots) by_clone.emplace(values.at(v), std::make_pair(slot, v->type()));
        std::vector<Instruction*> readers;
        for (BasicBlock* bb : out->blocks()) {
            if (bb == entry) continue;
            for (Instruction* inst : *bb) {
                bool reads = false;
                for_each_use(*inst, [&](Value* u) { reads |= by_clone.count(u) != 0; });
                if (reads) readers.push_back(inst);
            }
        }
        for (Instruction* inst : readers) {
            for_each_use_slot(*inst, [&](Value*& u) {
                auto it = u ? by_clone.find(u) : by_clone.end();
                if (it == by_clone.end()) return;
                b.position_before(inst);
                u = b.build_load(it->second.second, it->second.first);
            });
        }
        for (const auto& [clone, st] : by_clone) {
            Value* def = const_cast<Value*>(clone);
            if (def->is_block_param()) {
                BasicBlock* bb = def->defining_block();
                if (bb->head()) {
                    b.position_before(bb->head());
                } else {
                    b.position_at_end(bb);
                }
            } else {
                Instruction* d = def->defining_instruction();
                if (d->is_terminator()) {
                    // An invoke's result exists only on its normal edge, and
                    // a store placed after a terminator is past the end of
                    // its block, where SROA never sees the definition (the
                    // slot reads then all fold to the entry's value). The
                    // store goes on that edge, in a block of its own, since
                    // the normal successor may have other predecessors.
                    BranchTarget& normal = d->normal_target();
                    BasicBlock* on_edge = ir::new_block(*out, "osr.def");
                    b.position_at_end(on_edge);
                    b.build_br(normal.block, Span<Value* const>(normal.args.data(), normal.args.size()));
                    normal = BranchTarget(on_edge);
                    b.position_before(on_edge->head());
                } else if (d->next()) {
                    b.position_before(d->next());
                } else {
                    b.position_at_end(d->parent());
                }
            }
            b.build_store(st.second, st.first, 0, def);
        }
    }

    out->rebuild_cfg_predecessors();
    if (!slots.empty()) sroa_function(*out);
    DiagnosticReporter diag;
    if (!verify_function(*out, &diag)) {
        fail(why, "the OSR entry function does not verify:\n" + diag.format_all());
        return nullptr;
    }
    return out;
}

} // namespace brass
