#include <brass/target/x64/x64_isel.hpp>
#include <climits>
#include <algorithm>

namespace brass::x64 {

using namespace brass::codegen;

void X64ISel::lower_switch(const Instruction& inst, LirBlock& lir_bb) {
    const Value* val = inst.operand(0);
    VReg val_vreg = get_vreg(val);
    uint8_t sz = val_vreg.size;

    auto emit_target_args = [&](LirBlock& bb, const BranchTarget& target) {
        if (target.args.empty()) return;
        if (target.args.size() == 1) {
            VReg arg_v = get_vreg(target.args[0]);
            VReg param_v = get_vreg(target.block->param(0));
            uint8_t psz = param_v.size;
            if (arg_v != param_v) {
                auto mov_inst = std::make_unique<LirInst>(
                    param_v.is_xmm() ? ((psz == 16) ? LirOpcode::Movaps : LirOpcode::Movsd) : (psz == 4 ? LirOpcode::Mov32 : LirOpcode::Mov)
                );
                mov_inst->add_def(LirOperand::vreg(param_v, psz));
                mov_inst->add_use(LirOperand::vreg(arg_v, psz));
                bb.append_inst(std::move(mov_inst));
            }
        } else {
            auto pcopy = std::make_unique<LirInst>(LirOpcode::ParallelCopy);
            for (size_t i = 0; i < target.args.size(); ++i) {
                VReg arg_v = get_vreg(target.args[i]);
                VReg param_v = get_vreg(target.block->param(i));
                uint8_t psz = param_v.size;
                pcopy->add_def(LirOperand::vreg(param_v, psz));
                pcopy->add_use(LirOperand::vreg(arg_v, psz));
            }
            bb.append_inst(std::move(pcopy));
        }
    };

    auto emit_cmp = [&](LirBlock& bb, int64_t case_val) {
        if (sz == 4) {
            auto cmp_inst = std::make_unique<LirInst>(LirOpcode::Cmp32);
            cmp_inst->add_use(LirOperand::vreg(val_vreg, 4));
            cmp_inst->add_use(LirOperand::imm(static_cast<int32_t>(case_val), 4));
            bb.append_inst(std::move(cmp_inst));
        } else if (case_val >= INT32_MIN && case_val <= INT32_MAX) {
            auto cmp_inst = std::make_unique<LirInst>(LirOpcode::Cmp);
            cmp_inst->add_use(LirOperand::vreg(val_vreg, 8));
            cmp_inst->add_use(LirOperand::imm(case_val, 8));
            bb.append_inst(std::move(cmp_inst));
        } else {
            VReg tmp = lir_fn_->allocate_vreg(RegClass::GPR, 8);
            auto movabs = std::make_unique<LirInst>(LirOpcode::Movabs);
            movabs->add_def(LirOperand::vreg(tmp, 8));
            movabs->add_use(LirOperand::imm(case_val, 8));
            bb.append_inst(std::move(movabs));

            auto cmp_inst = std::make_unique<LirInst>(LirOpcode::Cmp);
            cmp_inst->add_use(LirOperand::vreg(val_vreg, 8));
            cmp_inst->add_use(LirOperand::vreg(tmp, 8));
            bb.append_inst(std::move(cmp_inst));
        }
    };

    auto emit_case_je = [&](LirBlock& bb, const SwitchCase& sc, bool link_direct) {
        if (sc.target.args.empty()) {
            auto jcc = std::make_unique<LirInst>(LirOpcode::Jcc);
            jcc->condition = Condition::E;
            jcc->add_use(LirOperand::label(sc.target.block->id()));
            bb.append_inst(std::move(jcc));
            if (link_direct) {
                if (auto* target_lir = lir_fn_->get_block_by_id(sc.target.block->id())) {
                    link_blocks(bb, *target_lir);
                }
            }
        } else {
            auto* case_trampoline = lir_fn_->create_block("switch_case");
            link_blocks(bb, *case_trampoline);
            if (auto* target_lir = lir_fn_->get_block_by_id(sc.target.block->id())) {
                link_blocks(*case_trampoline, *target_lir);
            }

            auto jcc = std::make_unique<LirInst>(LirOpcode::Jcc);
            jcc->condition = Condition::E;
            jcc->add_use(LirOperand::label(case_trampoline->id));
            bb.append_inst(std::move(jcc));

            emit_target_args(*case_trampoline, sc.target);
            auto jmp = std::make_unique<LirInst>(LirOpcode::Jmp);
            jmp->add_use(LirOperand::label(sc.target.block->id()));
            case_trampoline->append_inst(std::move(jmp));
        }
    };

    const auto& cases = inst.switch_cases();
    if (cases.size() < 5) {
        for (size_t i = 0; i < cases.size(); ++i) {
            emit_cmp(lir_bb, cases[i].value);
            emit_case_je(lir_bb, cases[i], /*link_direct=*/false);
        }

        // Default branch (fallthrough)
        emit_target_args(lir_bb, inst.default_target());
        auto jmp_def = std::make_unique<LirInst>(LirOpcode::Jmp);
        jmp_def->add_use(LirOperand::label(inst.default_target().block->id()));
        jmp_def->mir_origin = &inst;
        lir_bb.append_inst(std::move(jmp_def));
        return;
    }

    std::vector<const SwitchCase*> sorted;
    sorted.reserve(cases.size());
    for (const auto& sc : cases) sorted.push_back(&sc);
    std::sort(sorted.begin(), sorted.end(), [](const SwitchCase* a, const SwitchCase* b) {
        return a->value < b->value;
    });

    const auto& def_target = inst.default_target();
    uint32_t default_dest_id = def_target.block->id();
    LirBlock* default_lir = lir_fn_->get_block_by_id(default_dest_id);
    if (!def_target.args.empty()) {
        auto* def_trampoline = lir_fn_->create_block("switch_default");
        if (default_lir) link_blocks(*def_trampoline, *default_lir);
        emit_target_args(*def_trampoline, def_target);
        auto jmp = std::make_unique<LirInst>(LirOpcode::Jmp);
        jmp->add_use(LirOperand::label(def_target.block->id()));
        def_trampoline->append_inst(std::move(jmp));
        default_dest_id = def_trampoline->id;
        default_lir = def_trampoline;
    }

    auto emit_bst = [&](auto& self, LirBlock& bb, size_t lo, size_t hi) -> void {
        if (hi - lo <= 3) {
            for (size_t i = lo; i < hi; ++i) {
                emit_cmp(bb, sorted[i]->value);
                emit_case_je(bb, *sorted[i], /*link_direct=*/true);
            }
            auto jmp_def = std::make_unique<LirInst>(LirOpcode::Jmp);
            jmp_def->add_use(LirOperand::label(default_dest_id));
            jmp_def->mir_origin = &inst;
            bb.append_inst(std::move(jmp_def));
            if (default_lir) link_blocks(bb, *default_lir);
            return;
        }
        const size_t mid = lo + (hi - lo) / 2;
        emit_cmp(bb, sorted[mid]->value);
        emit_case_je(bb, *sorted[mid], /*link_direct=*/true);

        auto* left_bb = lir_fn_->create_block("switch_lt");
        auto* right_bb = lir_fn_->create_block("switch_gt");
        link_blocks(bb, *left_bb);
        link_blocks(bb, *right_bb);

        auto jlt = std::make_unique<LirInst>(LirOpcode::Jcc);
        jlt->condition = Condition::L;
        jlt->add_use(LirOperand::label(left_bb->id));
        bb.append_inst(std::move(jlt));

        auto jmp_r = std::make_unique<LirInst>(LirOpcode::Jmp);
        jmp_r->add_use(LirOperand::label(right_bb->id));
        jmp_r->mir_origin = &inst;
        bb.append_inst(std::move(jmp_r));

        self(self, *left_bb, lo, mid);
        self(self, *right_bb, mid + 1, hi);
    };

    emit_bst(emit_bst, lir_bb, 0, sorted.size());
}

} // namespace brass::x64
