// Address spaces of MSL pointer values: threadgroup arrays (shared allocs),
// thread-local arrays (MIR `alloca`), and device buffers (everything else).

#include "msl_builder.hpp"

#include <algorithm>

namespace brass::msl {

namespace {

bool is_load_op(Opcode op) {
    return op == Opcode::load || op == Opcode::vload || op == Opcode::load_indexed;
}

} // namespace

void MslFnBuilder::find_pointer_spaces() {
    for (const auto* bb : fn_.blocks()) {
        for (const auto* inst : *bb) {
            if (!inst->result()) continue;
            if (inst->opcode() == Opcode::call && is_shared_alloc(inst->symbol())) {
                shared_ptrs_.insert(inst->result());
            } else if (inst->opcode() == Opcode::alloca_) {
                local_ptrs_.insert(inst->result());
            }
        }
    }

    // A pointer derived from a shared or local pointer (offset arithmetic,
    // select, calls, block params) lives in the same address space. A pointer loaded
    // from memory does not inherit the space of the memory it was loaded from.
    auto propagate = [&](std::unordered_set<const Value*>& set) {
        bool changed = true;
        while (changed) {
            changed = false;
            for (const auto* bb : fn_.blocks()) {
                for (const auto* inst : *bb) {
                    if (!inst->result() || !inst->type().is_pointer() || set.count(inst->result())) continue;
                    if (is_load_op(inst->opcode())) continue;
                    for (size_t i = 0; i < inst->operand_count(); ++i) {
                        if (set.count(inst->operand(i))) {
                            set.insert(inst->result());
                            changed = true;
                            break;
                        }
                    }
                }
                const Instruction* term = bb->terminator();
                if (!term) continue;
                auto prop = [&](const BranchTarget& tgt) {
                    if (!tgt.block) return;
                    const size_t n = std::min(tgt.args.size(), tgt.block->param_count());
                    for (size_t k = 0; k < n; ++k) {
                        const Value* pv = tgt.block->param(k);
                        if (pv->type().is_pointer() && set.count(tgt.args[k]) && !set.count(pv)) {
                            set.insert(pv);
                            changed = true;
                        }
                    }
                };
                switch (term->opcode()) {
                    case Opcode::br: prop(term->branch_target()); break;
                    case Opcode::br_if:
                        prop(term->true_target());
                        prop(term->false_target());
                        break;
                    case Opcode::switch_:
                        for (const auto& sc : term->switch_cases()) prop(sc.target);
                        prop(term->default_target());
                        break;
                    default: break;
                }
            }
        }
    };
    propagate(shared_ptrs_);
    propagate(local_ptrs_);

    for (const Value* v : local_ptrs_) {
        if (shared_ptrs_.count(v)) {
            fail_msl(fn_, "pointer %" + std::to_string(v->id()) +
                              " mixes thread-local (alloca) and threadgroup address spaces");
        }
    }
}

// A thread-local array for one `alloca`, hoisted to function scope. Its
// storage is uint4 so every access the MIR can make (up to a 16-byte vector)
// is aligned; loads and stores address it as bytes like device buffers.
void MslFnBuilder::declare_local_alloca(const Instruction& inst, std::ostream& decls) {
    const int64_t bytes = inst.imm_i32();
    if (bytes <= 0) fail_msl(fn_, "alloca requires a positive byte size");
    const int64_t align = inst.offset();
    if (align > 16) fail_msl(fn_, "alloca alignment above 16 bytes is not supported in Metal MSL");
    const int64_t count = std::max<int64_t>(1, (bytes + 15) / 16);
    const std::string name = "_loc_" + std::to_string(local_count_++);
    decls << "    uint4 " << name << "[" << count << "];\n";
    val_names_[inst.result()] = "((thread uint8_t*)" + name + ")";
}

} // namespace brass::msl
