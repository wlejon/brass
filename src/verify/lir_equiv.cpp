#include <brass/verify/smt_equiv.hpp>
#include "bv_solver.hpp"
#include "lir_sym_exec_x64.hpp"
#include <brass/codegen/lir.hpp>
#include <brass/codegen/lir_flags.hpp>
#include <brass/codegen/peephole.hpp>
#include <algorithm>
#include <sstream>
#include <unordered_map>

namespace brass::verify {

using namespace brass::codegen;
using namespace x64_lir_detail;

LirEquivResult verify_x64_lir_block_equivalence(
    const codegen::LirBlock& before,
    const codegen::LirBlock& after,
    uint16_t live_out_gpr_mask,
    uint16_t live_out_xmm_mask,
    bool check_flags,
    uint32_t fallthrough_block_id) {

    LirEquivResult res;
    BVContext ctx;
    LirInitEnv env;
    env.init_defaults(ctx);

    LirExecState st_b = execute_x64_lir_block(ctx, before, env, "b_");
    if (!st_b.supported) {
        res.status = EquivStatus::Unsupported;
        res.diagnostic = st_b.error_msg;
        return res;
    }
    LirExecState st_a = execute_x64_lir_block(ctx, after, env, "a_");
    if (!st_a.supported) {
        res.status = EquivStatus::Unsupported;
        res.diagnostic = st_a.error_msg;
        return res;
    }

    struct NamedCheck {
        std::string name;
        BVNodeId b_val;
        BVNodeId a_val;
        BVNodeId diff;
    };
    std::vector<NamedCheck> checks;

    for (uint8_t i = 0; i < 16; ++i) {
        if (live_out_gpr_mask & (1u << i)) {
            auto g = static_cast<x64::GPR>(i);
            checks.push_back({std::string(x64::to_string(g, x64::OperandSize::Qword)), st_b.gpr[i], st_a.gpr[i],
                              ctx.make_binary(BVOp::Ne, st_b.gpr[i], st_a.gpr[i], 1)});
        }
        if (live_out_xmm_mask & (1u << i)) {
            std::string xn(x64::to_string(static_cast<x64::XMM>(i)));
            checks.push_back({xn + ".lo", st_b.xmm_lo[i], st_a.xmm_lo[i], ctx.make_binary(BVOp::Ne, st_b.xmm_lo[i], st_a.xmm_lo[i], 1)});
            checks.push_back({xn + ".hi", st_b.xmm_hi[i], st_a.xmm_hi[i], ctx.make_binary(BVOp::Ne, st_b.xmm_hi[i], st_a.xmm_hi[i], 1)});
        }
    }

    // Check any vregs defined in either block
    for (const auto& [vid, b_v] : st_b.vregs) {
        auto it = st_a.vregs.find(vid);
        if (it != st_a.vregs.end()) {
            BVNodeId d = ctx.make_binary(BVOp::Ne, b_v, it->second, 1);
            checks.push_back({"vreg" + std::to_string(vid), b_v, it->second, d});
        }
    }

    // Check spill slots written in either block
    std::vector<int32_t> all_spills;
    for (const auto& [slot, _] : st_b.spill_slots) all_spills.push_back(slot);
    for (const auto& [slot, _] : st_a.spill_slots) {
        if (std::find(all_spills.begin(), all_spills.end(), slot) == all_spills.end()) {
            all_spills.push_back(slot);
        }
    }
    for (int32_t slot : all_spills) {
        BVNodeId bv = st_b.spill_slots.count(slot) ? st_b.spill_slots[slot] : env.get_spill_init(ctx, slot);
        BVNodeId av = st_a.spill_slots.count(slot) ? st_a.spill_slots[slot] : env.get_spill_init(ctx, slot);
        BVNodeId d = ctx.make_binary(BVOp::Ne, bv, av, 1);
        checks.push_back({"spill[" + std::to_string(slot) + "]", bv, av, d});
    }

    // Check memory stores
    auto eval_final_mem = [&](const std::vector<LirSymMemStore>& stores, BVNodeId addr, uint32_t sz) {
        BVNodeId v = env.read_init_mem(ctx, addr, sz);
        for (const auto& s : stores) {
            if (s.size == sz) v = ctx.make_ite(ctx.make_binary(BVOp::Eq, addr, s.addr, 1), s.val, v);
        }
        return v;
    };
    for (const auto* side : {&st_b.mem_stores, &st_a.mem_stores}) {
        for (const auto& ms : *side) {
            BVNodeId bv = eval_final_mem(st_b.mem_stores, ms.addr, ms.size);
            BVNodeId av = eval_final_mem(st_a.mem_stores, ms.addr, ms.size);
            checks.push_back({"mem_store", bv, av, ctx.make_binary(BVOp::Ne, bv, av, 1)});
        }
    }

    if (check_flags) {
        checks.push_back({"ZF", st_b.flags.zf, st_a.flags.zf, ctx.make_binary(BVOp::Xor, st_b.flags.zf, st_a.flags.zf, 1)});
        checks.push_back({"SF", st_b.flags.sf, st_a.flags.sf, ctx.make_binary(BVOp::Xor, st_b.flags.sf, st_a.flags.sf, 1)});
        checks.push_back({"OF", st_b.flags.of, st_a.flags.of, ctx.make_binary(BVOp::Xor, st_b.flags.of, st_a.flags.of, 1)});
        checks.push_back({"CF", st_b.flags.cf, st_a.flags.cf, ctx.make_binary(BVOp::Xor, st_b.flags.cf, st_a.flags.cf, 1)});
        checks.push_back({"PF", st_b.flags.pf, st_a.flags.pf, ctx.make_binary(BVOp::Xor, st_b.flags.pf, st_a.flags.pf, 1)});
    }

    if (st_b.has_branch || st_a.has_branch || fallthrough_block_id != UINT32_MAX) {
        auto target_of = [&](const LirExecState& st) -> BVNodeId {
            uint32_t ft = (st.fallthrough_label != UINT32_MAX) ? st.fallthrough_label : fallthrough_block_id;
            BVNodeId ft_node = ctx.make_const(ft, 32);
            return st.has_branch ? ctx.make_ite(st.branch_taken, ctx.make_const(st.taken_label, 32), ft_node) : ft_node;
        };
        BVNodeId tb = target_of(st_b), ta = target_of(st_a);
        checks.push_back({"branch_target", tb, ta, ctx.make_binary(BVOp::Ne, tb, ta, 1)});
    }

    BVNodeId total_diff = ctx.make_const(0, 1);
    for (const auto& c : checks) {
        total_diff = ctx.make_binary(BVOp::Or, total_diff, c.diff, 1);
    }

    SolveOutcome solved = solve_nonzero(ctx, total_diff, 10000);
    if (solved.status == SolveOutcome::Unsat) {
        res.status = EquivStatus::ProvenEquivalent;
        return res;
    }
    if (solved.status == SolveOutcome::Unknown) {
        res.status = EquivStatus::Unknown;
        res.diagnostic = "Solver budget exhausted in LIR equivalence check";
        return res;
    }

    res.status = EquivStatus::Counterexample;
    std::ostringstream diag;
    diag << "x64 LIR equivalence counterexample in block '" << before.name << "': ";
    for (const auto& c : checks) {
        if (ctx.eval_concrete(c.diff, solved.model) != 0) {
            uint64_t bv = ctx.eval_concrete(c.b_val, solved.model);
            uint64_t av = ctx.eval_concrete(c.a_val, solved.model);
            diag << c.name << " mismatch (before=0x" << std::hex << bv
                 << ", after=0x" << av << std::dec << ")";
            break;
        }
    }
    res.diagnostic = diag.str();
    return res;
}

static bool are_x64_flags_live_out_of_block(const LirFunction& fn, size_t block_idx) noexcept {
    if (block_idx >= fn.blocks.size()) return false;
    for (const LirBlock* succ : fn.blocks[block_idx]->successors) {
        if (!succ) continue;
        for (const auto& inst : succ->instructions) {
            if (!inst) continue;
            if (lir_reads_flags(*inst, Arch::x64)) return true;
            if (lir_kills_flags(*inst, Arch::x64)) break;
        }
    }
    return false;
}

LirEquivResult verify_x64_lir_function_equivalence(
    const codegen::LirFunction& before, const codegen::LirFunction& after) {

    if (before.blocks.size() != after.blocks.size()) {
        return {EquivStatus::Counterexample, "Block count mismatch between before and after LirFunction"};
    }
    for (size_t i = 0; i < before.blocks.size(); ++i) {
        uint32_t fallthrough_id = (i + 1 < before.blocks.size()) ? before.blocks[i + 1]->id : UINT32_MAX;
        bool check_flags = are_x64_flags_live_out_of_block(before, i) || are_x64_flags_live_out_of_block(after, i);
        LirEquivResult blk_res = verify_x64_lir_block_equivalence(
            *before.blocks[i], *after.blocks[i], 0xFFFF, 0xFFFF, check_flags, fallthrough_id);
        if (blk_res.status != EquivStatus::ProvenEquivalent) return blk_res;
    }
    return {EquivStatus::ProvenEquivalent, {}};
}

LirEquivResult verify_x64_peephole(const codegen::LirFunction& fn) {
    LirFunction copy;
    copy.name = fn.name;
    copy.return_type = fn.return_type;
    copy.calling_conv = fn.calling_conv;
    copy.vreg_table = fn.vreg_table;
    copy.frame = fn.frame;
    copy.resume_entries = fn.resume_entries;
    copy.reserved_gprs = fn.reserved_gprs;
    copy.forced_saved_gprs = fn.forced_saved_gprs;

    std::unordered_map<uint32_t, LirBlock*> id_map;
    for (const auto& blk : fn.blocks) {
        auto cloned = std::make_unique<LirBlock>(blk->id, blk->name);
        cloned->loop_depth = blk->loop_depth;
        cloned->is_landing_pad = blk->is_landing_pad;
        for (const auto& inst : blk->instructions) {
            if (inst) cloned->append_inst(std::make_unique<LirInst>(*inst));
        }
        id_map[cloned->id] = cloned.get();
        copy.blocks.push_back(std::move(cloned));
    }
    for (size_t i = 0; i < fn.blocks.size(); ++i) {
        for (const LirBlock* succ : fn.blocks[i]->successors) {
            if (succ && id_map.count(succ->id)) link_blocks(*copy.blocks[i], *id_map[succ->id]);
        }
    }
    run_lir_peephole_optimizations(copy);
    return verify_x64_lir_function_equivalence(fn, copy);
}

} // namespace brass::verify
