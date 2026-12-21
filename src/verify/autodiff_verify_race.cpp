// Shared-memory race check for GPU kernels (`verify_gpu_shared_race_freedom`).
//
// The kernel is split into epochs by workgroup barriers. A subgroup barrier only
// orders one subgroup, so it does not end an epoch. Within an epoch, for each shared
// allocation:
//   - only reads, or only atomics: no race;
//   - atomics mixed with plain loads or stores: a race (counterexample);
//   - every plain access uses one index that is an injective function of the thread's
//     id (tid.x, possibly offset, scaled, extended, or kept in and reloaded from a
//     thread's own stack slot): each thread reaches only its own element, so no race;
//   - anything else with a store in it is not decided here (Unknown): a store to one
//     address may be guarded so that only one thread makes it.
// tid.x identifies a thread only in a one-dimensional workgroup, so a kernel that also
// reads tid.y or tid.z gets Unknown rather than a proof from that rule.
#include <brass/verify/autodiff_verify.hpp>

#include "../mir/autodiff_internal.hpp"

#include <brass/target/gpu_intrinsics.hpp>

#include <cstdint>
#include <queue>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace brass::verify {

namespace {

bool is_workgroup_barrier(std::string_view sym) {
    const std::string_view c = target::canonical_gpu_intrinsic(sym);
    return c == "ptx_sync" || c == "ptx_bar_sync";
}

bool is_shared_atomic(std::string_view sym) {
    return target::canonical_gpu_intrinsic(sym).find("atom_shared") != std::string_view::npos;
}

bool is_indexed(std::string_view sym) {
    return target::canonical_gpu_intrinsic(sym).find("_indexed") != std::string_view::npos;
}

const Instruction* def_of(const Value* v) {
    return (v && v->is_instruction()) ? v->defining_instruction() : nullptr;
}

bool const_int(const Value* v, int64_t& out) {
    const Instruction* d = def_of(v);
    if (!d) return false;
    if (d->opcode() == Opcode::iconst_i32) { out = d->imm_i32(); return true; }
    if (d->opcode() == Opcode::iconst_i64) { out = d->imm_i64(); return true; }
    return false;
}

bool is_tid_x(const Value* v) {
    const Instruction* d = def_of(v);
    if (!d || d->opcode() != Opcode::call) return false;
    const std::string_view c = target::canonical_gpu_intrinsic(d->symbol());
    return c == "ptx_tid_x" || c == "ptx_global_tid_x" || c == "ptx_global_id_x";
}

// True when distinct threads (distinct tid.x, which stays below 2^16) always get
// distinct values. A load from a stack slot (`alloca`, private to its thread) counts
// when every store to that slot in `fn` stores such a value.
bool injective_in_tid(const Function& fn, const Value* v, int depth = 0);

bool slot_holds_injective(const Function& fn, const Value* slot, int depth) {
    const Instruction* a = def_of(slot);
    if (!a || a->opcode() != Opcode::alloca_) return false;
    bool any = false;
    for (const BasicBlock* bb : fn.blocks()) {
        for (const Instruction* inst : *bb) {
            for (size_t i = 0; i < inst->operand_count(); ++i) {
                if (inst->operand(i) != slot) continue;
                // The slot may only be stored to directly, and only with tid-injective values.
                if (inst->opcode() == Opcode::load && i == 0) continue;
                if (inst->opcode() != Opcode::store || i != 0) return false;
                if (inst->operand_count() < 2 || !injective_in_tid(fn, inst->operand(1), depth + 1)) return false;
                any = true;
            }
        }
    }
    return any;
}

bool injective_in_tid(const Function& fn, const Value* v, int depth) {
    if (!v || depth > 8) return false;
    if (is_tid_x(v)) return true;
    const Instruction* d = def_of(v);
    if (!d) return false;
    int64_t k = 0;
    switch (d->opcode()) {
        case Opcode::load:
            return slot_holds_injective(fn, d->operand(0), depth);
        case Opcode::sext_i64:
        case Opcode::zext_i64:
            return injective_in_tid(fn, d->operand(0), depth + 1);
        case Opcode::add:
            if (const_int(d->operand(1), k)) return injective_in_tid(fn, d->operand(0), depth + 1);
            if (const_int(d->operand(0), k)) return injective_in_tid(fn, d->operand(1), depth + 1);
            return false;
        case Opcode::sub:
            return const_int(d->operand(1), k) && injective_in_tid(fn, d->operand(0), depth + 1);
        case Opcode::mul:
            if (const_int(d->operand(1), k) && k != 0 && k > -(1 << 15) && k < (1 << 15))
                return injective_in_tid(fn, d->operand(0), depth + 1);
            if (const_int(d->operand(0), k) && k != 0 && k > -(1 << 15) && k < (1 << 15))
                return injective_in_tid(fn, d->operand(1), depth + 1);
            return false;
        case Opcode::shl:
            return const_int(d->operand(1), k) && k >= 0 && k < 15 && injective_in_tid(fn, d->operand(0), depth + 1);
        default:
            return false;
    }
}

// The element index a shared access reaches, relative to its allocation: the index
// operand of an `_indexed` call, else the offset added to the root pointer (nullptr
// for the root itself, which every thread reaches alike).
const Value* access_index(const Instruction* inst, bool& is_root_itself) {
    is_root_itself = false;
    if (is_indexed(inst->symbol())) return inst->operand_count() > 1 ? inst->operand(1) : nullptr;
    const Value* ptr = inst->operand(0);
    const Instruction* d = def_of(ptr);
    if (d && (d->opcode() == Opcode::add) && d->operand_count() >= 2 && d->operand(0)->type().is_pointer())
        return d->operand(1);
    is_root_itself = true;
    return nullptr;
}

constexpr uint8_t kRead = 1u, kWrite = 2u, kAtomic = 4u;

struct RootAccess {
    uint8_t flags = 0;
    const Value* index = nullptr;   // the one index of every plain access so far
    bool index_mixed = false;       // plain accesses used more than one index
    bool private_index = true;      // that index is injective in the thread id

    bool merge(const RootAccess& o) {
        RootAccess before = *this;
        if (o.flags & (kRead | kWrite)) {
            if (!(flags & (kRead | kWrite))) { index = o.index; index_mixed = o.index_mixed; private_index = o.private_index; }
            else {
                if (o.index_mixed || o.index != index) index_mixed = true;
                private_index = private_index && o.private_index;
            }
        }
        flags |= o.flags;
        return before.flags != flags || before.index != index || before.index_mixed != index_mixed ||
               before.private_index != private_index;
    }
};

using EpochState = std::unordered_map<const Value*, RootAccess>;

}  // namespace

AdCheckStatus verify_gpu_shared_race_freedom(const Function& fn, std::string* out_diagnostic) {
    auto say = [&](const std::string& s) { if (out_diagnostic) *out_diagnostic = s; };
    if (!fn.has_body() || !fn.entry_block()) {
        say("function has no body");
        return AdCheckStatus::Skipped;
    }

    bool multi_dim_tid = false;
    for (const BasicBlock* bb : fn.blocks()) {
        for (const Instruction* inst : *bb) {
            if (inst->opcode() != Opcode::call) continue;
            const std::string_view c = target::canonical_gpu_intrinsic(inst->symbol());
            if (c == "ptx_tid_y" || c == "ptx_tid_z") multi_dim_tid = true;
        }
    }

    std::unordered_map<const BasicBlock*, EpochState> in_state;
    std::queue<const BasicBlock*> worklist;
    std::unordered_set<const BasicBlock*> in_queue;
    in_state[fn.entry_block()] = {};
    worklist.push(fn.entry_block());
    in_queue.insert(fn.entry_block());

    size_t shared_ops_seen = 0, barriers_seen = 0;
    std::string unknown_reason;

    while (!worklist.empty()) {
        const BasicBlock* bb = worklist.front();
        worklist.pop();
        in_queue.erase(bb);

        EpochState st = in_state[bb];
        for (const Instruction* inst : *bb) {
            if (inst->opcode() != Opcode::call) continue;
            const std::string_view sym = inst->symbol();
            if (is_workgroup_barrier(sym)) {
                ++barriers_seen;
                st.clear();
                continue;
            }
            const bool load = ad_detail::is_gpu_shared_load(sym);
            const bool store = ad_detail::is_gpu_shared_store(sym);
            const bool atomic = is_shared_atomic(sym);
            if (!load && !store && !atomic) continue;
            ++shared_ops_seen;

            RootAccess acc;
            if (atomic) {
                acc.flags = kAtomic;
            } else {
                bool root_itself = false;
                const Value* idx = access_index(inst, root_itself);
                acc.flags = store ? kWrite : kRead;
                acc.index = idx;
                acc.private_index = !root_itself && !multi_dim_tid && injective_in_tid(fn, idx);
            }
            RootAccess& cur = st[ad_detail::root_pointer(inst->operand(0))];
            cur.merge(acc);

            const std::string where = " in block '" + std::string(bb->name()) + "' without an intervening workgroup barrier";
            if ((cur.flags & kAtomic) && (cur.flags & (kRead | kWrite))) {
                say("hazard: shared atomic mixed with plain shared access" + where);
                return AdCheckStatus::Counterexample;
            }
            if ((cur.flags & kWrite) && (cur.index_mixed || !cur.private_index) && unknown_reason.empty()) {
                unknown_reason = "a shared store" + where +
                                 " meets an access whose index is not shown to be private to its thread";
                if (multi_dim_tid) unknown_reason += " (the kernel reads tid.y or tid.z)";
            }
        }

        for (const BasicBlock* succ : bb->successors()) {
            const bool fresh = in_state.count(succ) == 0;
            EpochState& dst = in_state[succ];
            bool changed = fresh;
            for (const auto& [root, acc] : st) changed = dst[root].merge(acc) || changed;
            if (changed && in_queue.insert(succ).second) worklist.push(succ);
        }
    }

    if (!unknown_reason.empty()) {
        say(unknown_reason);
        return AdCheckStatus::Unknown;
    }
    if (shared_ops_seen == 0) {
        say("no shared-memory operations");
        return AdCheckStatus::Skipped;
    }
    std::ostringstream oss;
    oss << "verified " << shared_ops_seen << " shared-memory ops across " << barriers_seen
        << " workgroup barrier(s): within each epoch every buffer is read-only, atomic-only, "
           "or reached through one index injective in tid.x (one-dimensional workgroup)";
    say(oss.str());
    return AdCheckStatus::Proven;
}

}  // namespace brass::verify
