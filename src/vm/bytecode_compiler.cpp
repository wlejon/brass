#include "bytecode_compiler_impl.hpp"
#include <brass/mir/module.hpp>
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace brass {

std::unique_ptr<BytecodeModule> BytecodeCompiler::compile(const Module& mod) {
    auto bmod = std::make_unique<BytecodeModule>(mod.name());
    for (const auto& fn : mod.functions()) {
        if (fn) {
            auto bfn = compile(*fn);
            bmod->add_function(std::move(bfn));
        }
    }
    return bmod;
}

namespace {

// Use counts of every value, for compare-branch fusion.
DenseIdMap<Value, uint32_t> count_uses(const Function& fn, const detail::BlockLayout& layout) {
    DenseIdMap<Value, uint32_t> uses;
    uses.reserve(fn.current_next_value_id());
    auto count = [&](const Value* v) {
        if (v) ++uses.get_or_insert(v, 0);
    };
    for (const BasicBlock* bb : layout.order) {
        for (const Instruction* inst : *bb) {
            if (!inst) continue;
            for (size_t i = 0; i < inst->operand_count(); ++i) count(inst->operand(i));
            for (const Value* v : inst->state_map()) count(v);
            detail::for_each_branch_target(*inst, [&](const BranchTarget& t) {
                for (const Value* v : t.args) count(v);
            });
        }
    }
    return uses;
}

bool is_safepoint_op(BytecodeOp op) noexcept {
    switch (op) {
        case BytecodeOp::call:
        case BytecodeOp::patchable_call:
        case BytecodeOp::call_indirect:
        case BytecodeOp::invoke:
        case BytecodeOp::safepoint: return true;
        default: return false;
    }
}

// The live registers of the call or safepoint lowered from `from` on, at
// its word's pc. The scratch registers may carry an operand into it.
void record_gc_safepoint(BytecodeFunction& bfn, uint32_t from, const BcReg* live, uint32_t live_count,
                         BcReg scratch, BcReg scratch2) {
    for (size_t pc = from; pc < bfn.code.size(); pc += bytecode_inst_words(decode_op(bfn.code[pc]))) {
        if (!is_safepoint_op(decode_op(bfn.code[pc]))) continue;
        BytecodeFunction::GcSafepoint sp;
        sp.pc = static_cast<uint32_t>(pc);
        const uint32_t total = live_count + 2;
        if (!bfn.gc_safepoints.empty()) {
            const auto& prev = bfn.gc_safepoints.back();
            if (prev.count == total &&
                (live_count == 0 ||
                 std::memcmp(bfn.gc_live_regs.data() + prev.first, live, live_count * sizeof(BcReg)) == 0)) {
                sp.first = prev.first;
                sp.count = prev.count;
                bfn.gc_safepoints.push_back(sp);
                return;
            }
        }
        sp.first = static_cast<uint32_t>(bfn.gc_live_regs.size());
        bfn.gc_live_regs.insert(bfn.gc_live_regs.end(), live, live + live_count);
        bfn.gc_live_regs.push_back(scratch);
        bfn.gc_live_regs.push_back(scratch2);
        sp.count = total;
        bfn.gc_safepoints.push_back(sp);
        return;
    }
}

} // namespace

std::unique_ptr<BytecodeFunction> BytecodeCompiler::compile(const Function& fn) {
    Module::BodyRead read(fn);
    auto bfn = std::make_unique<BytecodeFunction>(fn.name(), fn.return_type(), fn.param_types());

    // Step 1: register allocation over the emission order.
    detail::BlockLayout layout = detail::build_block_layout(fn);
    detail::RegisterAssignment regs = detail::allocate_bytecode_registers(fn, layout);

    detail::FunctionCompilerContext ctx(fn, *bfn, layout, regs);
    const BasicBlock* entry = fn.entry_block();
    bfn->num_params = static_cast<uint32_t>(entry ? entry->param_count() : fn.param_count());
    bfn->num_ssa_values = regs.num_values;
    bfn->register_types = regs.register_types;
    ctx.scratch_reg = static_cast<BcReg>(regs.num_registers);
    ctx.scratch_reg2 = static_cast<BcReg>(regs.num_registers + 1);
    bfn->register_types.push_back(Type::i64());
    bfn->register_types.push_back(Type::i64());
    bfn->num_registers = regs.num_registers + 2;
    ctx.move_use_count.assign(bfn->num_registers, 0);
    ctx.move_writer_of.assign(bfn->num_registers, -1);
    bfn->ssa_to_reg.assign(fn.current_next_value_id(), kNoReg);
    regs.reg.for_each([&](const Value* v, BcReg r) {
        if (v->id() >= bfn->ssa_to_reg.size()) bfn->ssa_to_reg.resize(v->id() + 1, kNoReg);
        bfn->ssa_to_reg[v->id()] = r;
    });

    // Step 2: lower the blocks in layout order.
    const auto uses = count_uses(fn, layout);
    ctx.block_pc_map.reserve(fn.current_next_block_id());
    bfn->pc_block_map.reserve(layout.order.size());
    size_t sp_cursor = 0;
    for (size_t bi = 0; bi < layout.order.size(); ++bi) {
        const BasicBlock* bb = layout.order[bi];
        ctx.next_block = bi + 1 < layout.order.size() ? layout.order[bi + 1] : nullptr;
        uint32_t b_pc = static_cast<uint32_t>(bfn->current_pc());
        ctx.block_pc_map.insert(bb, b_pc);
        // Pcs only grow, so the list stays sorted. Keep every block entry even
        // when an empty fallthrough block shares its pc with the next block so
        // OSR exit resume lookups (`OsrCoordinator::enter`) can find empty
        // exit blocks by block_id, while `block_at_pc` returns the last block
        // at that pc.
        bfn->pc_block_map.emplace_back(b_pc, bb->id());
        // Falling off a block into its layout successor would be silent
        // misexecution; malformed blocks are rejected.
        if (!bb->terminator()) ctx.fail("block does not end in a terminator");

        for (const Instruction* inst : *bb) {
            if (!inst) continue;
            if (inst->is_terminator() && inst != bb->tail()) ctx.fail("terminator in the middle of a block");
            if (inst->loc().is_valid()) {
                bfn->set_line_info(static_cast<uint32_t>(bfn->current_pc()), inst->loc());
            }
            // A comparison used only by the br_if right after it becomes
            // part of that branch.
            const Instruction* next = inst->next();
            if (next && next->opcode() == Opcode::br_if && next->operand(0) == inst->result() &&
                inst->result()) {
                const uint32_t* n = uses.find(inst->result());
                if (n && *n == 1 && ctx.can_fuse_compare_branch(*inst)) {
                    ctx.fused_compare = inst;
                    continue;
                }
            }
            const uint32_t inst_pc = static_cast<uint32_t>(bfn->current_pc());
            ctx.lower_instruction(*inst);
            if (sp_cursor < regs.safepoint_insts.size() && regs.safepoint_insts[sp_cursor] == inst) {
                const uint32_t beg = regs.safepoint_offsets[sp_cursor];
                const uint32_t end = regs.safepoint_offsets[sp_cursor + 1];
                record_gc_safepoint(*bfn, inst_pc, regs.safepoint_regs.data() + beg, end - beg,
                                    ctx.scratch_reg, ctx.scratch_reg2);
                ++sp_cursor;
            }
        }
        ctx.fused_compare = nullptr;
    }

    // Step 3: patch jump targets.
    for (const auto& fixup : ctx.jump_fixups) {
        const uint32_t* placed = ctx.block_pc_map.find(fixup.target);
        if (!placed) ctx.fail("jump target block was never placed");
        int64_t rel = static_cast<int64_t>(*placed) - static_cast<int64_t>(fixup.inst_idx);
        BytecodeWord& w = bfn->code[fixup.inst_idx];
        if (fixup.imm24) {
            if (!fits_imm24(rel)) ctx.fail("compare-branch offset out of range: " + std::to_string(rel));
            w = encode_abi(decode_op(w), decode_a(w), decode_b(w), static_cast<int32_t>(rel));
        } else {
            if (rel < INT32_MIN || rel > INT32_MAX) ctx.fail("jump offset out of range");
            w = encode_ai(decode_op(w), decode_a(w), static_cast<int32_t>(rel));
        }
    }

    for (const auto& sf : ctx.switch_fixups) {
        int64_t target_pc = sf.trampoline_pc;
        if (target_pc < 0) {
            const uint32_t* placed = ctx.block_pc_map.find(sf.target);
            if (!placed) ctx.fail("switch target block was never placed");
            target_pc = *placed;
        }
        SwitchTable& table = bfn->switch_tables[sf.table_idx];
        if (sf.is_default) {
            table.default_offset = static_cast<int32_t>(target_pc);
        } else {
            table.cases[sf.case_idx].second = static_cast<int32_t>(target_pc);
        }
    }
    for (SwitchTable& table : bfn->switch_tables) {
        std::stable_sort(table.cases.begin(), table.cases.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
    }

    for (const auto& ef : ctx.exception_fixups) {
        int64_t handler = ef.trampoline_pc;
        if (handler < 0) {
            const uint32_t* placed = ctx.block_pc_map.find(ef.unwind_target);
            if (!placed) ctx.fail("unwind block was never placed");
            handler = *placed;
        }
        bfn->exception_table[ef.ee_idx].handler_pc = static_cast<uint32_t>(handler);
    }

    // Step 4: resume points.
    const auto guards_by_id = fn.resume_points().empty()
                                  ? std::unordered_map<uint32_t, const Instruction*>{}
                                  : fn.guards_by_resume_id();
    for (const auto& [resume_id, target_bb] : fn.resume_points()) {
        const uint32_t* placed = ctx.block_pc_map.find(target_bb);
        if (!placed) continue;
        ResumePointEntry rpe;
        rpe.resume_id = resume_id;
        rpe.target_pc = *placed;
        for (size_t p = 0; p < target_bb->param_count(); ++p) {
            if (const Value* pv = target_bb->param(p)) rpe.param_regs.push_back(ctx.get_reg(pv));
        }
        const auto git = guards_by_id.find(resume_id);
        if (const Instruction* g = git == guards_by_id.end() ? nullptr : git->second) {
            for (const Value* sv : g->state_map()) rpe.state_regs.push_back(sv ? ctx.get_reg(sv) : kNoReg);
            for (size_t i = 0; i < g->state_map().size(); ++i) {
                const Value* sv = g->state_map()[i];
                const Instruction* def = sv ? sv->defining_instruction() : nullptr;
                if (!def || def->opcode() != Opcode::alloca_) continue;
                ResumePointEntry::AllocaRemat r;
                r.state_index = static_cast<uint32_t>(i);
                r.size = static_cast<uint32_t>(def->imm_i32() > 0 ? def->imm_i32() : 0);
                r.align = static_cast<uint32_t>(def->offset() > 0 ? def->offset() : 16);
                r.tagged = def->memory_type().is_tagged();
                rpe.allocas.push_back(r);
            }
        }
        bfn->resume_points.push_back(std::move(rpe));
    }
    if (!bfn->guards.empty()) {
        std::unordered_map<uint32_t, int32_t> resume_index;
        resume_index.reserve(bfn->resume_points.size() * 2);
        for (size_t i = 0; i < bfn->resume_points.size(); ++i) {
            resume_index.emplace(bfn->resume_points[i].resume_id, static_cast<int32_t>(i));
        }
        for (GuardInfo& g : bfn->guards) {
            auto it = resume_index.find(g.resume_id);
            if (it != resume_index.end()) g.resume_index = it->second;
        }
    }

    return bfn;
}

namespace detail {

uint32_t FunctionCompilerContext::add_constant(uint64_t bits) {
    auto [it, inserted] = constant_index.emplace(bits, static_cast<uint32_t>(out.constants.size()));
    if (inserted) out.constants.push_back(bits);
    return it->second;
}

uint32_t FunctionCompilerContext::add_string(std::string_view s) {
    auto [it, inserted] = string_index.emplace(std::string(s), static_cast<uint32_t>(out.string_pool.size()));
    if (inserted) out.string_pool.emplace_back(s);
    return it->second;
}

void FunctionCompilerContext::emit_const64(BcReg dst, uint64_t bits) {
    int64_t v = static_cast<int64_t>(bits);
    if (v >= INT32_MIN && v <= INT32_MAX) {
        emit_ai(BytecodeOp::mov_imm, dst, static_cast<int32_t>(v));
    } else {
        emit_ai(BytecodeOp::load_const, dst, static_cast<int32_t>(add_constant(bits)));
    }
}

} // namespace detail

} // namespace brass
