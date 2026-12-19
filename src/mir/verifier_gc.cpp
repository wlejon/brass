#include "verifier_gc.hpp"
#include "gc_remat.hpp"
#include <brass/mir/block.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/gc_refs.hpp>
#include <brass/mir/interrupt_poll.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/mir/runtime_symbols.hpp>
#include <brass/mir/uses.hpp>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brass {

namespace {

bool derived(const Value* val, int depth) noexcept {
    if (!val || !val->type().is_gcref() || !val->is_instruction()) return false;
    const Instruction* def = val->defining_instruction();
    if (!def) return false;
    switch (def->opcode()) {
        case Opcode::add:
        case Opcode::sub:
            return true;
        case Opcode::select:
            // Chains of selects are short in practice; past the bound the
            // answer errs towards "derived", the restrictive side.
            if (depth > 16) return true;
            return derived(def->operand(1), depth + 1) || derived(def->operand(2), depth + 1);
        default:
            return false;
    }
}

// Operand positions through which a derived gcref would escape into a
// place the GC or another frame reads as an object reference.
bool escapes_through_operand(const Instruction& inst, size_t idx) noexcept {
    switch (inst.opcode()) {
        case Opcode::ret: return true;
        case Opcode::store: return idx == 1;
        case Opcode::store_indexed: return idx == 2;
        case Opcode::write_barrier: return idx == 1;
        default: return may_trigger_gc(inst);
    }
}

bool is_gc_address_use(const Instruction& inst) noexcept {
    const Opcode op = inst.opcode();
    if (is_atomic(op)) return inst.operand_count() > 0;
    switch (op) {
        case Opcode::load:
        case Opcode::load_indexed:
        case Opcode::store:
        case Opcode::store_indexed:
        case Opcode::vload:
        case Opcode::vstore:
        case Opcode::write_barrier:
        case Opcode::bitcast_tagged_i64:
            return inst.operand_count() > 0;
        default:
            return false;
    }
}

inline bool bs_get(const std::vector<uint64_t>& bs, size_t idx) noexcept {
    return (bs[idx >> 6] & (uint64_t{1} << (idx & 63))) != 0;
}

inline void bs_set(std::vector<uint64_t>& bs, size_t idx) noexcept {
    bs[idx >> 6] |= (uint64_t{1} << (idx & 63));
}

inline void bs_clear(std::vector<uint64_t>& bs, size_t idx) noexcept {
    bs[idx >> 6] &= ~(uint64_t{1} << (idx & 63));
}

inline void bs_set_all(std::vector<uint64_t>& bs, size_t nbits) noexcept {
    if (bs.empty()) return;
    for (uint64_t& w : bs) w = ~uint64_t{0};
    const size_t rem = nbits & 63;
    if (rem != 0) bs.back() = (uint64_t{1} << rem) - 1;
}

} // namespace

bool is_derived_gcref(const Value* val) noexcept {
    return derived(val, 0);
}

bool may_trigger_gc(const Instruction& inst) noexcept {
    const Opcode op = inst.opcode();
    if (op == Opcode::safepoint || is_coro_op(op)) return true;
    if (!is_call(op)) return false;
    // A declared-pure runtime function never allocates, and a `nocollect` one
    // never reaches a GC point by its contract (the object writer already
    // records neither as one).
    return !callee_has_role(inst, SymbolRole::Pure) &&
           !callee_has_role(inst, SymbolRole::NoCollect) &&
           !callee_has_role(inst, SymbolRole::MetadataOnly);
}

void verify_derived_gcrefs(
    const Function& fn,
    const std::string& fn_prefix,
    const std::function<void(const std::string&)>& report_error
) {
    for (const BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        // Derived gcrefs defined so far in this block that are still usable:
        // a GC point ends the usability of every one defined before it.
        std::unordered_map<const Value*, bool> usable;
        for (const Instruction* inst : *bb) {
            if (!inst) continue;
            // Built only for a report: a string per instruction was an
            // allocation per instruction of every verified function.
            auto where = [&] {
                return fn_prefix + "Block '" + std::string(bb->name()) + "': Instruction '" +
                       std::string(opcode_name(inst->opcode())) + "': ";
            };
            for (size_t i = 0; i < inst->operand_count(); ++i) {
                const Value* op = inst->operand(i);
                if (!is_derived_gcref(op)) continue;
                auto it = usable.find(op);
                if (it == usable.end()) {
                    report_error(where() + "derived gcref operand " + std::to_string(i) +
                                 " is defined in another block; derived gcrefs are block-local.");
                } else if (!it->second) {
                    report_error(where() + "derived gcref operand " + std::to_string(i) +
                                 " is live across a GC point; recompute it after the GC point.");
                } else if (escapes_through_operand(*inst, i)) {
                    report_error(where() + "derived gcref operand " + std::to_string(i) +
                                 " escapes as an object reference.");
                }
            }
            for (const Value* sv : inst->state_map()) {
                if (is_derived_gcref(sv)) {
                    report_error(where() + "derived gcref in deopt state; the GC cannot relocate it.");
                }
            }
            bool in_edge = false;
            auto check_edge = [&](const BranchTarget& t) {
                for (const Value* a : t.args) if (is_derived_gcref(a)) in_edge = true;
            };
            check_edge(inst->branch_target());
            check_edge(inst->true_target());
            check_edge(inst->false_target());
            for (const SwitchCase& sc : inst->switch_cases()) check_edge(sc.target);
            if (in_edge) {
                report_error(where() + "derived gcref passed as a branch argument; derived gcrefs are block-local.");
            }

            if (may_trigger_gc(*inst)) {
                for (auto& entry : usable) entry.second = false;
            }
            if (inst->result() && is_derived_gcref(inst->result())) {
                usable[inst->result()] = true;
            }
        }
    }
}

void verify_nocollect_body(
    const Function& fn,
    const std::string& fn_prefix,
    const std::function<void(const std::string&)>& report_error
) {
    const Module* mod = fn.parent();
    if (!mod || !mod->has_symbol_role(fn.name(), SymbolRole::NoCollect)) return;
    for (const BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (const Instruction* inst : *bb) {
            if (inst && may_trigger_gc(*inst)) {
                report_error(fn_prefix + "Block '" + std::string(bb->name()) + "': Instruction '" +
                             std::string(opcode_name(inst->opcode())) +
                             "': a GC point in a function declared nocollect.");
            }
        }
    }
}

bool verify_tagged_bitcast(
    const Instruction& inst,
    const std::string& prefix,
    const std::function<void(const std::string&)>& report_error
) {
    Type from, to;
    switch (inst.opcode()) {
        case Opcode::bitcast_i64_tagged: from = Type::tagged(); to = Type::i64(); break;
        case Opcode::bitcast_tagged_i64: from = Type::i64(); to = Type::tagged(); break;
        default: return false;
    }
    if (inst.operand_count() != 1 || !inst.operand(0) || inst.operand(0)->type() != from) {
        report_error(prefix + "Requires 1 " + std::string(from.name()) + " operand.");
    }
    if (inst.type() != to) {
        report_error(prefix + "Result type must be " + std::string(to.name()) + ".");
    }
    return true;
}

bool verify_keep_alive(
    const Instruction& inst,
    const std::string& prefix,
    const std::function<void(const std::string&)>& report_error
) {
    if (inst.opcode() != Opcode::keep_alive) return false;
    if (inst.operand_count() != 1 || !inst.operand(0)) {
        report_error(prefix + "keep_alive requires 1 operand.");
    }
    if (!inst.type().is_void() || inst.result()) {
        report_error(prefix + "keep_alive produces no value.");
    }
    return true;
}

void verify_tagged_alloca(
    const Instruction& inst,
    const std::string& prefix,
    const std::function<void(const std::string&)>& report_error
) {
    const Type mt = inst.memory_type();
    if (mt.is_void()) return;
    if (!mt.is_tagged()) {
        report_error(prefix + "Alloca element type must be tagged, got " + std::string(mt.name()) + ".");
        return;
    }
    if (inst.imm_i32() <= 0 || inst.imm_i32() % 8 != 0 || inst.offset() % 8 != 0) {
        report_error(prefix + "alloca.tagged needs a positive whole number of 8-byte words, 8-aligned.");
    }
}

void verify_gc_sensitive_addresses(
    const Function& fn,
    const std::string& fn_prefix,
    const std::function<void(const std::string&)>& report_error
) {
    bool has_tagged_bitcast = false;
    bool has_explicit_gc = false;
    for (const BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (const Instruction* inst : *bb) {
            if (!inst) continue;
            if (inst->opcode() == Opcode::bitcast_i64_tagged) has_tagged_bitcast = true;
            if (may_trigger_gc(*inst)) has_explicit_gc = true;
        }
    }
    const bool polled = needs_interrupt_polls(fn);
    const std::string_view poll_handler =
        (polled && fn.parent()) ? fn.parent()->interrupt_poll().handler : std::string_view{};
    if (!has_tagged_bitcast || (!has_explicit_gc && !polled)) return;

    // After insert_interrupt_polls runs, a back edge `bb -> header` is either:
    // - the hot (non-collecting) arm of a poll branch whose sibling target calls
    //   `poll_handler`, or
    // - the exit of the cold handler block itself (which already contains the
    //   explicit `call @poll_handler` GC point).
    // Neither needs the pre-poll implicit back-edge GC taint.
    auto is_already_polled_edge = [&](const BasicBlock* from, const BasicBlock* to) -> bool {
        if (poll_handler.empty() || !from) return false;
        if (const Instruction* h = from->head(); h && h->is_call() && h->symbol() == poll_handler) {
            return true;
        }
        const Instruction* term = from->terminator();
        if (!term || term->opcode() != Opcode::br_if) return false;
        const BasicBlock* other =
            (term->true_target().block == to) ? term->false_target().block
          : (term->false_target().block == to) ? term->true_target().block
                                               : nullptr;
        return other && other->head() && other->head()->is_call() &&
               other->head()->symbol() == poll_handler;
    };

    std::vector<const BasicBlock*> blocks;
    std::unordered_map<const BasicBlock*, uint32_t> block_idx;
    blocks.reserve(fn.block_count());
    block_idx.reserve(fn.block_count());
    for (const BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        block_idx.emplace(bb, static_cast<uint32_t>(blocks.size()));
        blocks.push_back(bb);
    }
    const size_t nb = blocks.size();
    if (nb == 0) return;

    // Reachable blocks and DFS back edges from entry and resume targets.
    std::vector<uint8_t> dfs_state(nb, 0); // 0 unvisited, 1 on stack, 2 done
    std::unordered_set<uint64_t> polled_back_edges;
    auto edge_key = [](uint32_t u, uint32_t v) noexcept -> uint64_t {
        return (static_cast<uint64_t>(u) << 32) | v;
    };
    auto walk_dfs = [&](const BasicBlock* root) {
        if (!root) return;
        const auto rit = block_idx.find(root);
        if (rit == block_idx.end() || dfs_state[rit->second] != 0) return;
        struct Frame {
            uint32_t bi;
            SuccessorList succs;
            size_t next;
        };
        std::vector<Frame> stack;
        dfs_state[rit->second] = 1;
        stack.push_back({rit->second, root->successors(), 0});
        while (!stack.empty()) {
            Frame& f = stack.back();
            if (f.next == f.succs.size()) {
                dfs_state[f.bi] = 2;
                stack.pop_back();
                continue;
            }
            const BasicBlock* succ = f.succs[f.next++];
            if (!succ) continue;
            const auto sit = block_idx.find(succ);
            if (sit == block_idx.end()) continue;
            const uint32_t si = sit->second;
            if (dfs_state[si] == 0) {
                dfs_state[si] = 1;
                stack.push_back({si, succ->successors(), 0});
            } else if (dfs_state[si] == 1 && polled) {
                if (!(succ->head() && succ->head()->opcode() == Opcode::landing_pad) &&
                    !is_already_polled_edge(blocks[f.bi], succ)) {
                    polled_back_edges.insert(edge_key(f.bi, si));
                }
            }
        }
    };
    walk_dfs(fn.entry_block());
    for (const auto& [_, target] : fn.resume_points()) walk_dfs(target);

    // Index every GcSensitive value defined in reachable blocks.
    GcSensitive sensitive(fn);
    std::unordered_map<const Value*, size_t> val_idx;
    std::vector<uint8_t> is_clonable;
    auto register_val = [&](const Value* v) {
        if (!v || !sensitive(v)) return;
        if (val_idx.find(v) != val_idx.end()) return;
        val_idx.emplace(v, is_clonable.size());
        is_clonable.push_back(sensitive.clonable(v) ? 1 : 0);
    };
    for (size_t bi = 0; bi < nb; ++bi) {
        if (dfs_state[bi] == 0) continue;
        const BasicBlock* bb = blocks[bi];
        for (const Value* p : bb->params()) register_val(p);
        for (const Instruction* inst : *bb) {
            if (inst && inst->result()) register_val(inst->result());
        }
    }
    const size_t nv = is_clonable.size();
    if (nv == 0) return;

    const size_t nw = (nv + 63) / 64;
    std::vector<uint64_t> non_clonable_mask(nw, 0);
    for (size_t i = 0; i < nv; ++i) {
        if (!is_clonable[i]) bs_set(non_clonable_mask, i);
    }
    std::vector<std::vector<uint64_t>> param_mask(nb, std::vector<uint64_t>(nw, 0));
    for (size_t bi = 0; bi < nb; ++bi) {
        if (dfs_state[bi] == 0) continue;
        for (const Value* p : blocks[bi]->params()) {
            if (const auto it = val_idx.find(p); it != val_idx.end()) {
                bs_set(param_mask[bi], it->second);
            }
        }
    }

    auto transfer_inst = [&](const Instruction& inst, std::vector<uint64_t>& cur) {
        if (const Value* res = inst.result()) {
            if (const auto it = val_idx.find(res); it != val_idx.end()) {
                if (inst.opcode() == Opcode::bitcast_i64_tagged) {
                    bs_clear(cur, it->second);
                } else {
                    bool any_stale = false;
                    for (const Value* op : inst.operands()) {
                        if (const auto oit = val_idx.find(op); oit != val_idx.end() && bs_get(cur, oit->second)) {
                            any_stale = true;
                            break;
                        }
                    }
                    if (any_stale) bs_set(cur, it->second);
                    else bs_clear(cur, it->second);
                }
            }
        }
        if (may_trigger_gc(inst)) {
            bs_set_all(cur, nv);
        }
    };

    std::vector<std::vector<uint64_t>> stale_in(nb, std::vector<uint64_t>(nw, 0));
    std::vector<uint8_t> visited(nb, 0);
    std::vector<uint8_t> in_work(nb, 0);
    std::vector<uint32_t> work;
    auto seed_block = [&](const BasicBlock* bb) {
        if (!bb) return;
        const auto it = block_idx.find(bb);
        if (it == block_idx.end()) return;
        const uint32_t bi = it->second;
        visited[bi] = 1;
        if (!in_work[bi]) {
            in_work[bi] = 1;
            work.push_back(bi);
        }
    };
    seed_block(fn.entry_block());
    for (const auto& [_, target] : fn.resume_points()) seed_block(target);

    std::vector<uint64_t> cur(nw, 0);
    std::vector<uint64_t> edge_stale(nw, 0);
    while (!work.empty()) {
        const uint32_t bi = work.back();
        work.pop_back();
        in_work[bi] = 0;

        cur = stale_in[bi];
        const BasicBlock* bb = blocks[bi];
        for (const Instruction* inst : *bb) {
            if (inst) transfer_inst(*inst, cur);
        }
        const Instruction* term = bb->terminator();
        if (!term) continue;
        for_each_edge(*term, [&](const BranchTarget& t) {
            if (!t.block) return;
            const auto sit = block_idx.find(t.block);
            if (sit == block_idx.end()) return;
            const uint32_t si = sit->second;
            const bool is_pbe = polled && polled_back_edges.count(edge_key(bi, si)) != 0;

            for (size_t w = 0; w < nw; ++w) {
                uint64_t v = cur[w];
                if (is_pbe) v |= non_clonable_mask[w];
                v &= ~param_mask[si][w];
                edge_stale[w] = v;
            }
            const auto& params = t.block->params();
            for (size_t pi = 0; pi < params.size(); ++pi) {
                const auto pit = val_idx.find(params[pi]);
                if (pit == val_idx.end()) continue;
                const Value* arg = (pi < t.args.size()) ? t.args[pi] : nullptr;
                const auto ait = arg ? val_idx.find(arg) : val_idx.end();
                if (ait != val_idx.end()) {
                    const bool arg_stale = bs_get(cur, ait->second) || (is_pbe && !is_clonable[ait->second]);
                    if (arg_stale) bs_set(edge_stale, pit->second);
                }
            }

            bool changed = !visited[si];
            visited[si] = 1;
            for (size_t w = 0; w < nw; ++w) {
                const uint64_t merged = stale_in[si][w] | edge_stale[w];
                if (merged != stale_in[si][w]) {
                    stale_in[si][w] = merged;
                    changed = true;
                }
            }
            if (changed && !in_work[si]) {
                in_work[si] = 1;
                work.push_back(si);
            }
        });
    }

    // Final check pass: reject any stale GcSensitive address dereference or re-tag.
    for (size_t bi = 0; bi < nb; ++bi) {
        if (!visited[bi]) continue;
        cur = stale_in[bi];
        const BasicBlock* bb = blocks[bi];
        for (const Instruction* inst : *bb) {
            if (!inst) continue;
            if (is_gc_address_use(*inst)) {
                const Value* addr = inst->operand(0);
                if (const auto ait = addr ? val_idx.find(addr) : val_idx.end();
                    ait != val_idx.end() && bs_get(cur, ait->second)) {
                    report_error(fn_prefix + "Block '" + std::string(bb->name()) + "': Instruction '" +
                                 std::string(opcode_name(inst->opcode())) +
                                 "': GC-sensitive address operand 0 is stale across a GC point; "
                                 "recompute it from its tagged root after the GC point.");
                }
            }
            transfer_inst(*inst, cur);
        }
    }
}

} // namespace brass
