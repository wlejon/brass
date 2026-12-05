#include <brass/target/x64/x64_isel.hpp>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <vector>

namespace brass::x64 {

using namespace brass::codegen;

namespace {

struct BitmaskCluster {
    const BranchTarget* target = nullptr;
    int64_t lo = 0;
    uint64_t span = 0;
    uint64_t mask = 0;
};

bool same_branch_target(const BranchTarget& a, const BranchTarget& b) noexcept {
    if (a.block != b.block || a.args.size() != b.args.size()) return false;
    for (size_t i = 0; i < a.args.size(); ++i) {
        if (a.args[i] != b.args[i]) return false;
    }
    return true;
}

int64_t norm_switch_val(int64_t v, uint8_t sz) noexcept {
    return (sz == 4) ? static_cast<int64_t>(static_cast<int32_t>(v)) : v;
}

void extract_bitmask_clusters(const std::vector<const SwitchCase*>& sorted, uint8_t sz,
                              std::vector<BitmaskCluster>& out_clusters,
                              std::vector<const SwitchCase*>& out_remaining) {
    const size_t n = sorted.size();
    std::vector<bool> used(n, false);
    constexpr size_t kMaxClusters = 4;

    for (size_t c = 0; c < kMaxClusters; ++c) {
        size_t best_count = 0;
        std::vector<size_t> best_indices;
        int64_t best_lo = 0;
        uint64_t best_span = 0;

        for (size_t i = 0; i < n; ++i) {
            if (used[i]) continue;
            const int64_t lo = norm_switch_val(sorted[i]->value, sz);
            std::vector<size_t> idxs;
            int64_t hi = lo;
            for (size_t j = i; j < n; ++j) {
                if (used[j]) continue;
                const int64_t vj = norm_switch_val(sorted[j]->value, sz);
                const uint64_t diff = static_cast<uint64_t>(vj) - static_cast<uint64_t>(lo);
                if (diff >= 64ULL) break;
                if (same_branch_target(sorted[i]->target, sorted[j]->target)) {
                    idxs.push_back(j);
                    hi = vj;
                }
            }
            if (idxs.size() >= 3 && idxs.size() > best_count) {
                best_count = idxs.size();
                best_lo = lo;
                best_span = static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo);
                best_indices = std::move(idxs);
            }
        }
        if (best_count < 3) break;

        uint64_t mask = 0;
        for (size_t idx : best_indices) {
            used[idx] = true;
            const int64_t v = norm_switch_val(sorted[idx]->value, sz);
            mask |= (1ULL << (static_cast<uint64_t>(v) - static_cast<uint64_t>(best_lo)));
        }
        out_clusters.push_back(BitmaskCluster{&sorted[best_indices[0]]->target, best_lo, best_span, mask});
    }

    out_remaining.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (!used[i]) out_remaining.push_back(sorted[i]);
    }
}

} // namespace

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
                    param_v.is_xmm() ? ((psz == 16) ? LirOpcode::Movaps : LirOpcode::Movsd)
                                     : (psz == 4 ? LirOpcode::Mov32 : LirOpcode::Mov)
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

    auto emit_target_jcc = [&](LirBlock& bb, Condition cond, const BranchTarget& target, bool link_direct) {
        if (target.args.empty()) {
            auto jcc = std::make_unique<LirInst>(LirOpcode::Jcc);
            jcc->condition = cond;
            jcc->add_use(LirOperand::label(target.block->id()));
            bb.append_inst(std::move(jcc));
            if (link_direct) {
                if (auto* target_lir = lir_fn_->get_block_by_id(target.block->id())) {
                    link_blocks(bb, *target_lir);
                }
            }
        } else {
            auto* case_trampoline = lir_fn_->create_block("switch_case");
            link_blocks(bb, *case_trampoline);
            if (auto* target_lir = lir_fn_->get_block_by_id(target.block->id())) {
                link_blocks(*case_trampoline, *target_lir);
            }
            auto jcc = std::make_unique<LirInst>(LirOpcode::Jcc);
            jcc->condition = cond;
            jcc->add_use(LirOperand::label(case_trampoline->id));
            bb.append_inst(std::move(jcc));

            emit_target_args(*case_trampoline, target);
            auto jmp = std::make_unique<LirInst>(LirOpcode::Jmp);
            jmp->add_use(LirOperand::label(target.block->id()));
            case_trampoline->append_inst(std::move(jmp));
        }
    };

    const auto& cases = inst.switch_cases();
    if (cases.size() < 4) {
        for (size_t i = 0; i < cases.size(); ++i) {
            emit_cmp(lir_bb, cases[i].value);
            emit_target_jcc(lir_bb, Condition::E, cases[i].target, /*link_direct=*/false);
        }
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
    std::sort(sorted.begin(), sorted.end(), [sz](const SwitchCase* a, const SwitchCase* b) {
        return norm_switch_val(a->value, sz) < norm_switch_val(b->value, sz);
    });

    std::vector<BitmaskCluster> clusters;
    std::vector<const SwitchCase*> remaining;
    extract_bitmask_clusters(sorted, sz, clusters, remaining);

    if (clusters.empty() && cases.size() < 5) {
        for (size_t i = 0; i < cases.size(); ++i) {
            emit_cmp(lir_bb, cases[i].value);
            emit_target_jcc(lir_bb, Condition::E, cases[i].target, /*link_direct=*/false);
        }
        emit_target_args(lir_bb, inst.default_target());
        auto jmp_def = std::make_unique<LirInst>(LirOpcode::Jmp);
        jmp_def->add_use(LirOperand::label(inst.default_target().block->id()));
        jmp_def->mir_origin = &inst;
        lir_bb.append_inst(std::move(jmp_def));
        return;
    }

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

    LirBlock* cur_bb = &lir_bb;
    for (const BitmaskCluster& cl : clusters) {
        auto* shift_bb = lir_fn_->create_block("switch_mask_test");
        auto* next_bb = lir_fn_->create_block("switch_after_mask");
        link_blocks(*cur_bb, *shift_bb);
        link_blocks(*cur_bb, *next_bb);

        VReg delta = lir_fn_->allocate_vreg(RegClass::GPR, 8);
        if (sz == 4) {
            auto mov = std::make_unique<LirInst>(LirOpcode::Mov32);
            mov->add_def(LirOperand::vreg(delta, 4));
            mov->add_use(LirOperand::vreg(val_vreg, 4));
            cur_bb->append_inst(std::move(mov));
            if (cl.lo != 0) {
                auto sub = std::make_unique<LirInst>(LirOpcode::Sub32);
                sub->add_def(LirOperand::vreg(delta, 4));
                sub->add_use(LirOperand::vreg(delta, 4));
                sub->add_use(LirOperand::imm(static_cast<int32_t>(cl.lo), 4));
                cur_bb->append_inst(std::move(sub));
            }
            auto cmp = std::make_unique<LirInst>(LirOpcode::Cmp32);
            cmp->add_use(LirOperand::vreg(delta, 4));
            cmp->add_use(LirOperand::imm(static_cast<int32_t>(cl.span), 4));
            cur_bb->append_inst(std::move(cmp));
        } else {
            auto mov = std::make_unique<LirInst>(LirOpcode::Mov);
            mov->add_def(LirOperand::vreg(delta, 8));
            mov->add_use(LirOperand::vreg(val_vreg, 8));
            cur_bb->append_inst(std::move(mov));
            if (cl.lo != 0) {
                if (cl.lo >= INT32_MIN && cl.lo <= INT32_MAX) {
                    auto sub = std::make_unique<LirInst>(LirOpcode::Sub);
                    sub->add_def(LirOperand::vreg(delta, 8));
                    sub->add_use(LirOperand::vreg(delta, 8));
                    sub->add_use(LirOperand::imm(cl.lo, 8));
                    cur_bb->append_inst(std::move(sub));
                } else {
                    VReg lo_tmp = lir_fn_->allocate_vreg(RegClass::GPR, 8);
                    auto movabs = std::make_unique<LirInst>(LirOpcode::Movabs);
                    movabs->add_def(LirOperand::vreg(lo_tmp, 8));
                    movabs->add_use(LirOperand::imm(cl.lo, 8));
                    cur_bb->append_inst(std::move(movabs));
                    auto sub = std::make_unique<LirInst>(LirOpcode::Sub);
                    sub->add_def(LirOperand::vreg(delta, 8));
                    sub->add_use(LirOperand::vreg(delta, 8));
                    sub->add_use(LirOperand::vreg(lo_tmp, 8));
                    cur_bb->append_inst(std::move(sub));
                }
            }
            auto cmp = std::make_unique<LirInst>(LirOpcode::Cmp);
            cmp->add_use(LirOperand::vreg(delta, 8));
            cmp->add_use(LirOperand::imm(static_cast<int64_t>(cl.span), 8));
            cur_bb->append_inst(std::move(cmp));
        }

        auto ja = std::make_unique<LirInst>(LirOpcode::Jcc);
        ja->condition = Condition::A;
        ja->add_use(LirOperand::label(next_bb->id));
        cur_bb->append_inst(std::move(ja));

        auto jmp_sh = std::make_unique<LirInst>(LirOpcode::Jmp);
        jmp_sh->add_use(LirOperand::label(shift_bb->id));
        cur_bb->append_inst(std::move(jmp_sh));

        // shift_bb: 0 <= delta <= cl.span < 64 guaranteed.
        VReg mreg = lir_fn_->allocate_vreg(RegClass::GPR, 8);
        auto mov_mask = std::make_unique<LirInst>(LirOpcode::Movabs);
        mov_mask->add_def(LirOperand::vreg(mreg, 8));
        mov_mask->add_use(LirOperand::imm(static_cast<int64_t>(cl.mask), 8));
        shift_bb->append_inst(std::move(mov_mask));

        auto mov_cl = std::make_unique<LirInst>(LirOpcode::Mov);
        mov_cl->add_def(LirOperand::preg_gpr(GPR::RCX, 8), FixedConstraint::gpr(GPR::RCX));
        mov_cl->add_use(LirOperand::vreg(delta, 8));
        shift_bb->append_inst(std::move(mov_cl));

        auto shr = std::make_unique<LirInst>(LirOpcode::Shr);
        shr->add_def(LirOperand::vreg(mreg, 8));
        shr->add_use(LirOperand::vreg(mreg, 8));
        shr->add_use(LirOperand::preg_gpr(GPR::RCX, 1), FixedConstraint::gpr(GPR::RCX));
        shift_bb->append_inst(std::move(shr));

        auto tst = std::make_unique<LirInst>(LirOpcode::Test32);
        tst->add_use(LirOperand::vreg(mreg, 4));
        tst->add_use(LirOperand::imm(1, 4));
        shift_bb->append_inst(std::move(tst));

        emit_target_jcc(*shift_bb, Condition::NE, *cl.target, /*link_direct=*/true);

        link_blocks(*shift_bb, *next_bb);
        auto jmp_nxt = std::make_unique<LirInst>(LirOpcode::Jmp);
        jmp_nxt->add_use(LirOperand::label(next_bb->id));
        shift_bb->append_inst(std::move(jmp_nxt));

        cur_bb = next_bb;
    }

    auto emit_bst = [&](auto& self, LirBlock& bb, size_t lo, size_t hi) -> void {
        if (hi - lo <= 3) {
            for (size_t i = lo; i < hi; ++i) {
                emit_cmp(bb, remaining[i]->value);
                emit_target_jcc(bb, Condition::E, remaining[i]->target, /*link_direct=*/true);
            }
            auto jmp_def = std::make_unique<LirInst>(LirOpcode::Jmp);
            jmp_def->add_use(LirOperand::label(default_dest_id));
            jmp_def->mir_origin = &inst;
            bb.append_inst(std::move(jmp_def));
            if (default_lir) link_blocks(bb, *default_lir);
            return;
        }
        const size_t mid = lo + (hi - lo) / 2;
        emit_cmp(bb, remaining[mid]->value);
        emit_target_jcc(bb, Condition::E, remaining[mid]->target, /*link_direct=*/true);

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

    emit_bst(emit_bst, *cur_bb, 0, remaining.size());
}

} // namespace brass::x64
