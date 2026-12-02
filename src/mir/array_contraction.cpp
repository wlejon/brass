#include <brass/mir/array_contraction.hpp>
#include <brass/mir/dense_id_map.hpp>
#include <brass/mir/loop_fusion.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/mir/escape_analysis.hpp>
#include <brass/mir/range_analysis.hpp>
#include <brass/mir/runtime_symbols.hpp>
#include <brass/mir/uses.hpp>
#include <sstream>
#include <unordered_set>
#include <vector>

namespace brass {

std::string ArrayContractionStats::format_report() const {
    std::ostringstream ss;
    ss << "=== Array Contraction Statistics ===\n"
       << "  Arrays contracted: " << arrays_contracted << "\n"
       << "  Loads eliminated: " << loads_eliminated << "\n"
       << "  Stores eliminated: " << stores_eliminated << "\n"
       << "  Allocations eliminated: " << allocations_eliminated << "\n";
    return ss.str();
}

namespace {

// Two kinds of buffer are contracted. A raw buffer (malloc, the GC
// allocator) is read and written with load_indexed / store_indexed, and a
// load returns the bytes the last store to the same address wrote. A runtime
// array (a declared `array_new`) is read and written through the runtime's
// `array_get` / `array_set` calls, and a read returns the last value written
// at the same index only while that index is a plain in-range element index:
// the runtime drops writes at negative indices and truncates huge ones, so
// any other index could read something else.
enum class BufferKind { Raw, RuntimeArray };

bool is_elem_set(const Instruction* inst) {
    return callee_has_role(*inst, SymbolRole::ArraySet) && inst->operand_count() >= 3;
}

bool is_elem_get(const Instruction* inst) {
    return callee_has_role(*inst, SymbolRole::ArrayGet) && inst->operand_count() == 2;
}

struct Access {
    Instruction* inst = nullptr;
    bool is_store = false;
};

struct BufferCandidate {
    Instruction* alloc = nullptr;
    BufferKind kind = BufferKind::Raw;
    std::vector<Access> accesses;
    std::vector<Instruction*> barriers;
    bool escaped = false;
    bool contracted = false;
};

// Collect all candidate allocations and partition every use of each candidate
// in a single O(|insts|) walk over the function. Any use other than an element
// access (operand 0) or write barrier (operand 0) marks the buffer escaped.
std::vector<BufferCandidate> collect_candidates(Function& fn) {
    std::vector<BufferCandidate> cands;
    DenseIdMap<Value, uint32_t> by_val(fn.current_next_value_id());
    for (BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (Instruction* inst : *bb) {
            if (!inst || inst->opcode() != Opcode::call || !inst->result()) continue;
            if (callee_has_role(*inst, SymbolRole::ArrayNew)) {
                by_val.insert(inst->result(), static_cast<uint32_t>(cands.size()));
                cands.push_back({inst, BufferKind::RuntimeArray, {}, {}, false, false});
            } else if (is_allocation_call(inst)) {
                by_val.insert(inst->result(), static_cast<uint32_t>(cands.size()));
                cands.push_back({inst, BufferKind::Raw, {}, {}, false, false});
            }
        }
    }
    if (cands.empty()) return cands;

    auto mark_escaped = [&](const Value* v) {
        if (!v) return;
        if (const uint32_t* idx = by_val.find(v)) cands[*idx].escaped = true;
    };

    for (BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (Instruction* inst : *bb) {
            if (!inst) continue;
            const Instruction& cinst = *inst;
            const auto& ops = cinst.operands();
            for (size_t i = 1; i < ops.size(); ++i) mark_escaped(ops[i]);
            if (cinst.has_extra()) {
                for (const Value* sv : cinst.state_map()) mark_escaped(sv);
                for (const Value* a : cinst.branch_target().args) mark_escaped(a);
                for (const Value* a : cinst.true_target().args) mark_escaped(a);
                for (const Value* a : cinst.false_target().args) mark_escaped(a);
                for (const auto& sc : cinst.switch_cases()) {
                    for (const Value* a : sc.target.args) mark_escaped(a);
                }
            }
            if (ops.empty() || !ops[0]) continue;
            const uint32_t* idx = by_val.find(ops[0]);
            if (!idx) continue;
            BufferCandidate& cand = cands[*idx];
            if (cand.escaped) continue;
            const Opcode op = cinst.opcode();
            if (op == Opcode::write_barrier) {
                cand.barriers.push_back(inst);
            } else if (cand.kind == BufferKind::Raw &&
                       (op == Opcode::store_indexed || op == Opcode::load_indexed)) {
                cand.accesses.push_back({inst, op == Opcode::store_indexed});
            } else if (cand.kind == BufferKind::RuntimeArray &&
                       (is_elem_set(inst) || is_elem_get(inst))) {
                cand.accesses.push_back({inst, is_elem_set(inst)});
            } else {
                cand.escaped = true;
            }
        }
    }
    return cands;
}

bool index_is_plain_element(const Value* idx, const BasicBlock* bb, const RangeAnalysis& ra) {
    if (!idx || (idx->type() != Type::i64() && idx->type() != Type::i32())) return false;
    ValueRange r = ra.get_range_at(idx, bb);
    return !r.is_empty() && r.min_val >= 0 && r.max_val < INT32_MAX;
}

// Whether `store` writes exactly what `load` then reads.
bool same_location(const Instruction* store, const Instruction* load, BufferKind kind) {
    if (store->operand(1) != load->operand(1)) return false;
    if (kind == BufferKind::Raw) {
        return store->scale() == load->scale() && store->offset() == load->offset() &&
               store->memory_type() == load->memory_type() && store->operand(2)->type() == load->type();
    }
    return store->operand(2)->type() == load->type();
}

// A load whose result is immediately unboxed can take the unboxed value
// directly when the forwarded value is the matching box.
void forward_through_unbox(Function& fn, Value* loaded, Value* stored) {
    if (!stored || !stored->is_instruction()) return;
    const Instruction* sdef = stored->defining_instruction();
    if (!sdef || sdef->operand_count() < 1) return;
    for (BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (Instruction* inst : *bb) {
            if (!inst || inst->operand_count() < 1 || inst->operand(0) != loaded || !inst->result()) continue;
            const bool unbox_call = inst->opcode() == Opcode::call && inst->symbol() == "unbox_f64" &&
                                    sdef->opcode() == Opcode::call && sdef->symbol() == "box_f64";
            const bool bit_roundtrip = inst->opcode() == Opcode::bitcast_f64_i64 &&
                                       sdef->opcode() == Opcode::bitcast_i64_f64;
            if ((unbox_call || bit_roundtrip) && sdef->operand(0)->type() == inst->type()) {
                replace_all_uses(fn, inst->result(), sdef->operand(0));
            }
        }
    }
}

bool contract_buffer(Function& fn, const LoopInfo& loop, BufferCandidate& cand,
                     const RangeAnalysis& ra, const ArrayContractionOptions& options) {
    if (cand.escaped || cand.contracted || !cand.alloc || !cand.alloc->result()) return false;
    const BufferKind kind = cand.kind;
    const auto& accesses = cand.accesses;
    const auto& barriers = cand.barriers;

    bool has_store = false;
    bool has_load = false;
    for (const Access& a : accesses) {
        if (!a.inst || !a.inst->parent() || !loop.contains(a.inst->parent())) return false;
        (a.is_store ? has_store : has_load) = true;
        if (kind == BufferKind::RuntimeArray && !index_is_plain_element(a.inst->operand(1), a.inst->parent(), ra)) {
            return false;
        }
    }
    if (!has_store || !has_load) return false;

    // Every read must be answered by the last write to the buffer before it
    // in its own block; a write in between at an index not proven equal
    // could have replaced the value.
    std::unordered_set<const Instruction*> buffer_accesses;
    for (const Access& a : accesses) buffer_accesses.insert(a.inst);
    std::vector<std::pair<Instruction*, Value*>> forwards;
    for (const Access& a : accesses) {
        if (a.is_store) continue;
        Instruction* last_store = nullptr;
        for (Instruction* prev = a.inst->prev(); prev; prev = prev->prev()) {
            if (buffer_accesses.count(prev) && (prev->opcode() == Opcode::store_indexed || is_elem_set(prev))) {
                last_store = prev;
                break;
            }
        }
        if (!last_store || !same_location(last_store, a.inst, kind)) return false;
        if (last_store->opcode() == Opcode::store_indexed && last_store->operand(2)->type() != a.inst->type()) return false;
        forwards.emplace_back(a.inst, last_store->operand(2));
    }

    for (auto& [load, value] : forwards) {
        Value* loaded = load->result();
        if (loaded) {
            forward_through_unbox(fn, loaded, value);
            replace_all_uses(fn, loaded, value);
        }
        load->parent()->remove_instruction(load);
        if (options.stats) options.stats->loads_eliminated++;
    }
    for (const Access& a : accesses) {
        if (!a.is_store) continue;
        a.inst->parent()->remove_instruction(a.inst);
        if (options.stats) options.stats->stores_eliminated++;
    }
    for (Instruction* wb : barriers) wb->parent()->remove_instruction(wb);
    cand.alloc->parent()->remove_instruction(cand.alloc);
    cand.contracted = true;
    if (options.stats) {
        options.stats->allocations_eliminated++;
        options.stats->arrays_contracted++;
    }
    return true;
}

bool contract_in_loop(Function& fn, const LoopInfo& loop, std::vector<BufferCandidate>& candidates,
                      const RangeAnalysis& ra, const ArrayContractionOptions& options) {
    bool any = false;
    for (BufferCandidate& cand : candidates) {
        any |= contract_buffer(fn, loop, cand, ra, options);
    }
    return any;
}

} // namespace

bool contract_arrays_in_loop(
    Function& fn,
    LoopInfo& loop,
    const DominatorTree& dom,
    const ArrayContractionOptions& options
) {
    (void)dom;
    auto candidates = collect_candidates(fn);
    bool has_live = false;
    for (const auto& c : candidates) {
        if (!c.escaped && !c.accesses.empty()) { has_live = true; break; }
    }
    if (!has_live) return false;
    RangeAnalysis ra(fn);
    return contract_in_loop(fn, loop, candidates, ra, options);
}

bool array_contraction_pass(
    Function& fn,
    const DominatorTree& dom,
    const ArrayContractionOptions& options
) {
    bool changed = false;

    if (options.fuse_loops_first) {
        LoopFusionOptions fusion_opts;
        changed |= loop_fusion_pass(fn, dom, fusion_opts);
    }

    auto candidates = collect_candidates(fn);
    bool has_live = false;
    for (const auto& c : candidates) {
        if (!c.escaped && !c.accesses.empty()) { has_live = true; break; }
    }
    if (!has_live) return changed;

    fn.rebuild_cfg_predecessors();
    DominatorTree current_dom(fn);
    LoopAnalysis la(fn, current_dom);
    RangeAnalysis ra(fn, current_dom, la);

    for (LoopInfo* loop : la.post_order_loops()) {
        if (!loop) continue;
        if (contract_in_loop(fn, *loop, candidates, ra, options)) {
            changed = true;
        }
    }

    return changed;
}

} // namespace brass
