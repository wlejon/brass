#include <brass/verify/regalloc_verify.hpp>

#include <brass/mir/module.hpp>
#include <brass/runtime/code_installer.hpp>
#include <brass/runtime/deopt.hpp>
#include "certified_vc_internal.hpp"
#include "mir_sym_exec.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <queue>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brass::verify {

namespace {

using codegen::LirBlock;
using codegen::LirFunction;
using codegen::LirInst;
using codegen::LirOpcode;
using codegen::LirOperand;
using codegen::VReg;

bool is_gc_point(const LirInst& inst) noexcept {
    if (inst.no_gc_point) return false;
    return inst.is_call() || inst.opcode == LirOpcode::Safepoint;
}

bool bs_get(const std::vector<uint64_t>& bs, size_t idx) noexcept {
    return ((bs[idx / 64] >> (idx % 64)) & 1ULL) != 0;
}

void bs_set(std::vector<uint64_t>& bs, size_t idx) noexcept {
    bs[idx / 64] |= (1ULL << (idx % 64));
}

void bs_clear(std::vector<uint64_t>& bs, size_t idx) noexcept {
    bs[idx / 64] &= ~(1ULL << (idx % 64));
}

bool bs_or_eq(std::vector<uint64_t>& dst, const std::vector<uint64_t>& src) noexcept {
    bool changed = false;
    for (size_t i = 0; i < dst.size(); ++i) {
        const uint64_t nv = dst[i] | src[i];
        if (nv != dst[i]) {
            dst[i] = nv;
            changed = true;
        }
    }
    return changed;
}

bool bs_and_eq(std::vector<uint64_t>& dst, const std::vector<uint64_t>& src) noexcept {
    bool changed = false;
    for (size_t i = 0; i < dst.size(); ++i) {
        const uint64_t nv = dst[i] & src[i];
        if (nv != dst[i]) {
            dst[i] = nv;
            changed = true;
        }
    }
    return changed;
}

BVNodeId build_store_mem_diff(
    BVContext& ctx,
    InitMemEnv& init_mem,
    const std::vector<SymStore>& stores_a,
    const std::vector<SymStore>& stores_b,
    BVNodeId active_cond
) {
    // In certified mode, do NOT skip `is_local_alloca` stores (matching mir_equiv.cpp:200-204),
    // because `is_alloca_address` inspects only the base and cannot bound arbitrary indexed offsets.
    std::vector<SymStore> ext_a, ext_b;
    for (const auto& s : stores_a) {
        if (!s.is_synthetic_stack_arg) ext_a.push_back(s);
    }
    for (const auto& s : stores_b) {
        if (!s.is_synthetic_stack_arg) ext_b.push_back(s);
    }
    if (ext_a.empty() && ext_b.empty()) return ctx.make_const(0, 1);

    std::vector<BVNodeId> probe_addrs;
    auto add_probes = [&](const std::vector<SymStore>& st) {
        for (const auto& s : st) {
            for (uint32_t b = 0; b < s.num_bytes; ++b) {
                BVNodeId ba = (b == 0) ? s.addr : ctx.make_binary(BVOp::Add, s.addr, ctx.make_const(b, 64), 64);
                if (std::find(probe_addrs.begin(), probe_addrs.end(), ba) == probe_addrs.end()) {
                    probe_addrs.push_back(ba);
                }
            }
        }
    };
    add_probes(ext_a);
    add_probes(ext_b);

    BVNodeId diff = ctx.make_const(0, 1);
    for (BVNodeId pa : probe_addrs) {
        BVNodeId va = read_byte_at(ctx, init_mem, ext_a, pa);
        BVNodeId vb = read_byte_at(ctx, init_mem, ext_b, pa);
        diff = ctx.make_binary(BVOp::Or, diff, ctx.make_binary(BVOp::Ne, va, vb, 1), 1);
    }
    return ctx.make_binary(BVOp::And, active_cond, diff, 1);
}

BVNodeId build_outcome_diff(
    BVContext& ctx,
    InitMemEnv& init_mem,
    Type ret_type,
    const SymExecOutput& a,
    const SymExecOutput& b,
    BVNodeId path_cond
) {
    // Gate all outcome checks on `active = path_cond && a.completed && b.completed`
    // so loop truncation is reported via `deopt_guard_no_truncation` (Unknown) rather
    // than a spurious Counterexample, AND check observable memory on BOTH returning
    // and trapping completed paths (preventing unsound store hoisting before a trap!).
    BVNodeId both_done = ctx.make_binary(BVOp::And, a.completed, b.completed, 1);
    BVNodeId active = ctx.make_binary(BVOp::And, path_cond, both_done, 1);

    BVNodeId trap_diff = ctx.make_binary(BVOp::Xor, a.trapped, b.trapped, 1);
    BVNodeId both_no_trap = ctx.make_binary(
        BVOp::And, ctx.make_unary(BVOp::Not, a.trapped, 1),
        ctx.make_unary(BVOp::Not, b.trapped, 1), 1);
    BVNodeId ret_flag_diff = ctx.make_binary(BVOp::And, both_no_trap,
                                             ctx.make_binary(BVOp::Xor, a.returned, b.returned, 1), 1);
    BVNodeId both_ret = ctx.make_binary(BVOp::And, both_no_trap,
                                        ctx.make_binary(BVOp::And, a.returned, b.returned, 1), 1);

    BVNodeId val_diff = ctx.make_const(0, 1);
    if (!ret_type.is_void()) {
        if (ret_type.is_vector()) {
            uint32_t lanes = ret_type.vector_lanes();
            for (uint32_t li = 0; li < lanes && li < a.ret_vec.size() && li < b.ret_vec.size(); ++li) {
                val_diff = ctx.make_binary(BVOp::Or, val_diff,
                                           ctx.make_binary(BVOp::Ne, a.ret_vec[li], b.ret_vec[li], 1), 1);
            }
        } else {
            val_diff = ctx.make_binary(BVOp::Ne, a.ret_val, b.ret_val, 1);
        }
    }
    BVNodeId ret_diff = ctx.make_binary(BVOp::Or, ret_flag_diff,
                                        ctx.make_binary(BVOp::And, both_ret, val_diff, 1), 1);
    BVNodeId mem_diff = build_store_mem_diff(ctx, init_mem, a.stores, b.stores, active);

    BVNodeId any_diff = ctx.make_binary(
        BVOp::Or, ctx.make_binary(BVOp::And, active, ctx.make_binary(BVOp::Or, trap_diff, ret_diff, 1), 1),
        mem_diff, 1);
    return any_diff;
}

struct BuiltDeoptQuery {
    explicit BuiltDeoptQuery(bool raw_no_rewrite) : ctx(raw_no_rewrite) {}
    BVContext ctx;
    std::vector<BVNodeId> param_vars;
    SymExecOutput opt_out;
    SymExecOutput tier0_out;
    BVNodeId pass_diff = 0;
    std::vector<std::pair<uint32_t, BVNodeId>> exit_diffs;
    BVNodeId mismatch = 0;
    BVNodeId not_completed = 0;
    EquivStatus early_status = EquivStatus::ProvenEquivalent;
    std::string early_diag;
};

BuiltDeoptQuery build_deopt_guard_query(
    const Function& optimized,
    const Function& tier0,
    const EquivOptions& opts,
    bool raw_no_rewrite
) {
    BuiltDeoptQuery q(raw_no_rewrite);
    if (optimized.param_types() != tier0.param_types() || optimized.return_type() != tier0.return_type()) {
        q.early_status = EquivStatus::Counterexample;
        q.early_diag = "Function signature mismatch between optimized and tier0 MIR";
        return q;
    }

    if (!tier0.guards_by_resume_id().empty()) {
        std::string why;
        if (!runtime::deopt_targets_valid(optimized, &tier0, why)) {
            q.early_status = EquivStatus::Counterexample;
            q.early_diag = "deopt_targets_valid failed: " + why;
            return q;
        }
    }

    for (size_t i = 0; i < tier0.param_count(); ++i) {
        Type pt = tier0.param_type(i);
        uint32_t w = type_bv_width(pt);
        if (w == 0) {
            q.early_status = EquivStatus::Unsupported;
            q.early_diag = "Unsupported parameter type in certified deopt verifier";
            return q;
        }
        q.param_vars.push_back(q.ctx.make_var("p" + std::to_string(i), w, pt.is_float()));
    }

    InitMemEnv init_mem;
    SymExecRegionConfig rcfg;
    rcfg.forbid_solver_rewrites = true;

    q.opt_out = symbolically_execute_mir_region(q.ctx, optimized, q.param_vars, init_mem, opts, rcfg);
    if (!q.opt_out.supported || q.opt_out.has_type_error) {
        q.early_status = EquivStatus::Unsupported;
        q.early_diag = "Optimized MIR symbolic execution unsupported: " + q.opt_out.error_msg;
        return q;
    }

    q.tier0_out = symbolically_execute_mir_region(q.ctx, tier0, q.param_vars, init_mem, opts, rcfg);
    if (!q.tier0_out.supported || q.tier0_out.has_type_error) {
        q.early_status = EquivStatus::Unsupported;
        q.early_diag = "Tier0 MIR symbolic execution unsupported: " + q.tier0_out.error_msg;
        return q;
    }
    if (!q.tier0_out.guard_exits.empty()) {
        q.early_status = EquivStatus::Unsupported;
        q.early_diag = "Baseline tier0 MIR contains unmodeled guard instructions";
        return q;
    }

    // 1) Guard-pass paths: when no guard fires, optimized == tier0.
    BVNodeId no_guard_fired = q.ctx.make_unary(BVOp::Not, q.opt_out.guard_failed, 1);
    q.pass_diff = build_outcome_diff(q.ctx, init_mem, tier0.return_type(), q.opt_out, q.tier0_out, no_guard_fired);
    q.mismatch = q.pass_diff;

    BVNodeId all_completed = q.ctx.make_binary(BVOp::And, q.opt_out.completed, q.tier0_out.completed, 1);

    // 2) Every guard-fail / deopt exit in `optimized`: resume in `tier0` (or exit stub)
    //    with `ge.state_vals` + `ge.pre_stores`, and prove equivalence against `tier0` from entry!
    for (const SymGuardExit& ge : q.opt_out.guard_exits) {
        const Function* stub = (tier0.parent() && !ge.exit_symbol.empty())
            ? tier0.parent()->get_function(ge.exit_symbol)
            : nullptr;

        SymExecOutput resumed;
        if (stub && !stub->blocks().empty()) {
            // Resume twins take `(i32 resume_id, ptr slots)` ABI rather than unpacked state values;
            // fail closed as Unsupported instead of invoking them with wrong arguments.
            if (stub->is_resume_twin()) {
                q.early_status = EquivStatus::Unsupported;
                q.early_diag = "Resume-twin exit stub @" + ge.exit_symbol +
                               " ABI unsupported in certified deopt verifier";
                return q;
            }
            if (stub->return_type() != tier0.return_type() || stub->param_count() != ge.state_vals.size()) {
                q.early_status = EquivStatus::Counterexample;
                q.early_diag = "Exit stub @" + ge.exit_symbol + " signature mismatch with guard resume_id=" +
                               std::to_string(ge.resume_id);
                return q;
            }
            for (size_t i = 0; i < stub->param_count(); ++i) {
                if (stub->param_type(i) != ge.state_types[i]) {
                    q.early_status = EquivStatus::Counterexample;
                    q.early_diag = "Exit stub @" + ge.exit_symbol + " param #" + std::to_string(i) +
                                   " type mismatch with guard state_map";
                    return q;
                }
            }
            SymExecRegionConfig scfg;
            scfg.forbid_solver_rewrites = true;
            scfg.initial_stores = ge.pre_stores;
            scfg.initial_alloca_addr = q.opt_out.next_alloca_addr;
            resumed = symbolically_execute_mir_region(q.ctx, *stub, ge.state_vals, init_mem, opts, scfg);
        } else {
            const BasicBlock* rt = tier0.get_resume_target(ge.resume_id);
            if (!rt) {
                q.early_status = EquivStatus::Counterexample;
                q.early_diag = "No resume target block or exit stub found in tier0 for resume_id=" +
                               std::to_string(ge.resume_id);
                return q;
            }
            if (ge.state_vals.size() < rt->param_count()) {
                q.early_status = EquivStatus::Counterexample;
                q.early_diag = "Guard resume_id=" + std::to_string(ge.resume_id) +
                               " supplies fewer state_map values than resume block params";
                return q;
            }
            SymExecRegionConfig scfg;
            scfg.forbid_solver_rewrites = true;
            scfg.start_block = rt;
            scfg.initial_stores = ge.pre_stores;
            scfg.initial_alloca_addr = q.opt_out.next_alloca_addr;
            for (size_t i = 0; i < rt->param_count(); ++i) {
                const Value* pv = rt->param(i);
                if (!pv || pv->type() != ge.state_types[i]) {
                    q.early_status = EquivStatus::Counterexample;
                    q.early_diag = "Guard resume_id=" + std::to_string(ge.resume_id) +
                                   " state_map entry #" + std::to_string(i) + " type mismatch with resume block param";
                    return q;
                }
                scfg.initial_vals[pv] = ge.state_vals[i];
            }
            resumed = symbolically_execute_mir_region(q.ctx, tier0, {}, init_mem, opts, scfg);
        }

        if (!resumed.supported || resumed.has_type_error || !resumed.guard_exits.empty()) {
            q.early_status = EquivStatus::Unsupported;
            q.early_diag = !resumed.guard_exits.empty()
                ? "Resumed tier0 path contains nested guard instructions"
                : ("Resumed tier0 symbolic execution unsupported for resume_id=" +
                   std::to_string(ge.resume_id) + ": " + resumed.error_msg);
            return q;
        }

        BVNodeId ediff = build_outcome_diff(q.ctx, init_mem, tier0.return_type(), resumed, q.tier0_out, ge.fail_cond);
        q.exit_diffs.emplace_back(ge.resume_id, ediff);
        q.mismatch = q.ctx.make_binary(BVOp::Or, q.mismatch, ediff, 1);

        // Resumed continuation must complete whenever this guard exit triggers.
        BVNodeId res_done_or_inactive = q.ctx.make_binary(
            BVOp::Or, q.ctx.make_unary(BVOp::Not, ge.fail_cond, 1), resumed.completed, 1);
        all_completed = q.ctx.make_binary(BVOp::And, all_completed, res_done_or_inactive, 1);
    }

    q.not_completed = q.ctx.make_unary(BVOp::Not, all_completed, 1);
    return q;
}

std::vector<certified_vc_detail::ExpectedVcItem> build_deopt_vcs(const BuiltDeoptQuery& q) {
    std::vector<certified_vc_detail::ExpectedVcItem> vcs = {{"deopt_guard_mismatch", q.mismatch}};
    const bool done_const = q.ctx.nodes()[q.not_completed].op == BVOp::Const &&
                            q.ctx.nodes()[q.not_completed].imm == 0;
    if (!done_const) vcs.push_back({"deopt_guard_no_truncation", q.not_completed});
    return vcs;
}

} // namespace

RegallocVerifyReport verify_gc_root_liveness_independent(
    const LirFunction& pre_ra,
    const LirFunction& post_ra,
    const CallingConvention& /*cc*/
) {
    RegallocVerifyReport rep;
    const size_t n_vregs = pre_ra.vreg_table.size();
    const size_t words = (n_vregs + 63u) / 64u;
    const size_t nb = pre_ra.blocks.size();

    auto is_managed = [&](VReg v) noexcept -> bool {
        return v.is_valid() && v.id < n_vregs && pre_ra.vreg_table[v.id].vreg.is_gcref;
    };

    if (post_ra.vreg_table.size() != n_vregs) {
        rep.add_error("GC liveness check: pre_ra/post_ra vreg_table size mismatch");
        return rep;
    }

    std::unordered_map<uint32_t, size_t> pre_blk_idx;
    std::unordered_map<uint32_t, const LirBlock*> guard_candidates;
    for (size_t i = 0; i < nb; ++i) {
        if (!pre_ra.blocks[i]) continue;
        pre_blk_idx[pre_ra.blocks[i]->id] = i;
        const auto& b = pre_ra.blocks[i];
        if (b->instructions.size() == 1 && b->instructions.front() &&
            b->instructions.front()->opcode == LirOpcode::GuardExit && b->successors.empty()) {
            guard_candidates[b->id] = b.get();
        }
    }
    // Match LivenessAnalysis::find_guard_exits() exactly: a pure GuardExit block
    // entered exclusively by Jcc instructions has its uses hoisted to the Jcc and
    // skipped in local backward liveness so they never leak past mid-block Jccs.
    std::unordered_map<uint32_t, const LirInst*> guard_exit_by_blk;
    if (!guard_candidates.empty()) {
        std::unordered_map<uint32_t, bool> ok;
        for (const auto& [id, b] : guard_candidates) ok[id] = true;
        for (const auto& b : pre_ra.blocks) {
            if (!b) continue;
            std::unordered_map<uint32_t, bool> by_jcc;
            for (const auto& ip : b->instructions) {
                if (!ip) continue;
                for (const auto& u : ip->uses) {
                    if (!u.is_label() || !guard_candidates.count(u.label_id)) continue;
                    if (ip->opcode == LirOpcode::Jcc) by_jcc[u.label_id] = true;
                    else ok[u.label_id] = false;
                }
            }
            for (const LirBlock* succ : b->successors) {
                if (succ && guard_candidates.count(succ->id) && !by_jcc.count(succ->id)) {
                    ok[succ->id] = false;
                }
            }
        }
        for (const auto& [id, b] : guard_candidates) {
            if (ok[id]) guard_exit_by_blk[id] = b->instructions.front().get();
        }
    }

    // Build explicit predecessor lists and reachability from entry block.
    std::vector<std::vector<size_t>> preds(nb);
    std::vector<bool> reachable(nb, false);
    if (nb > 0 && pre_ra.blocks[0]) {
        std::queue<size_t> q;
        reachable[0] = true;
        q.push(0);
        while (!q.empty()) {
            const size_t u = q.front();
            q.pop();
            for (const LirBlock* succ : pre_ra.blocks[u]->successors) {
                if (!succ) continue;
                auto it = pre_blk_idx.find(succ->id);
                if (it == pre_blk_idx.end()) continue;
                const size_t v = it->second;
                preds[v].push_back(u);
                if (!reachable[v]) {
                    reachable[v] = true;
                    q.push(v);
                }
            }
        }
    }

    auto collect_inst_uses = [&](const LirInst& inst, std::vector<uint64_t>& bs) {
        if (inst.ignores_uses()) return;
        for (const LirOperand& d : inst.defs) {
            if (d.is_mem()) {
                if (is_managed(d.mem_val.base_vreg)) bs_set(bs, d.mem_val.base_vreg.id);
                if (is_managed(d.mem_val.index_vreg)) bs_set(bs, d.mem_val.index_vreg.id);
            }
        }
        for (const LirOperand& u : inst.uses) {
            if (u.is_vreg()) {
                if (is_managed(u.vreg_val)) bs_set(bs, u.vreg_val.id);
            } else if (u.is_mem()) {
                if (is_managed(u.mem_val.base_vreg)) bs_set(bs, u.mem_val.base_vreg.id);
                if (is_managed(u.mem_val.index_vreg)) bs_set(bs, u.mem_val.index_vreg.id);
            } else if (u.is_label() && inst.opcode == LirOpcode::Jcc) {
                auto git = guard_exit_by_blk.find(u.label_id);
                if (git != guard_exit_by_blk.end()) {
                    for (const LirOperand& gu : git->second->uses) {
                        if (gu.is_vreg() && is_managed(gu.vreg_val)) bs_set(bs, gu.vreg_val.id);
                        else if (gu.is_mem()) {
                            if (is_managed(gu.mem_val.base_vreg)) bs_set(bs, gu.mem_val.base_vreg.id);
                            if (is_managed(gu.mem_val.index_vreg)) bs_set(bs, gu.mem_val.index_vreg.id);
                        }
                    }
                }
            }
        }
    };

    // 1) Independent backward CFG liveness fixpoint over managed VRegs.
    std::vector<std::vector<uint64_t>> live_in(nb, std::vector<uint64_t>(words, 0));
    std::vector<std::vector<uint64_t>> live_out(nb, std::vector<uint64_t>(words, 0));
    if (words > 0) {
        bool changed = true;
        while (changed) {
            changed = false;
            for (size_t bi = nb; bi-- > 0;) {
                if (!pre_ra.blocks[bi]) continue;
                // Skip pure Jcc-only GuardExit blocks (their uses are accounted for at the Jcc).
                if (guard_exit_by_blk.count(pre_ra.blocks[bi]->id)) continue;
                std::vector<uint64_t> out_bs(words, 0);
                for (const LirBlock* succ : pre_ra.blocks[bi]->successors) {
                    if (!succ) continue;
                    auto it = pre_blk_idx.find(succ->id);
                    if (it != pre_blk_idx.end()) bs_or_eq(out_bs, live_in[it->second]);
                }
                live_out[bi] = out_bs;
                std::vector<uint64_t> cur = out_bs;
                const auto& ins = pre_ra.blocks[bi]->instructions;
                for (size_t ii = ins.size(); ii-- > 0;) {
                    if (!ins[ii]) continue;
                    for (const LirOperand& d : ins[ii]->defs) {
                        if (d.is_vreg() && is_managed(d.vreg_val)) bs_clear(cur, d.vreg_val.id);
                    }
                    collect_inst_uses(*ins[ii], cur);
                }
                if (bs_or_eq(live_in[bi], cur)) changed = true;
            }
        }
    }

    // 2) Independent forward definite-initialization (`must_def`) fixpoint.
    //    `must_def_in[0]` starts EMPTY (all valid Brass LIR functions define
    //    incoming parameter VRegs explicitly from ABI PRegs/stack slots in bb0),
    //    so any never-defined or partially-defined live GC root is caught!
    std::vector<std::vector<uint64_t>> must_def_in(nb, std::vector<uint64_t>(words, 0));
    std::vector<std::vector<uint64_t>> must_def_out(nb, std::vector<uint64_t>(words, 0));
    if (words > 0 && nb > 0) {
        std::vector<uint64_t> all_ones(words, ~uint64_t{0});
        for (size_t bi = 0; bi < nb; ++bi) {
            if (bi > 0 && reachable[bi]) must_def_in[bi] = all_ones;
            must_def_out[bi] = must_def_in[bi];
        }
        bool changed = true;
        while (changed) {
            changed = false;
            for (size_t bi = 0; bi < nb; ++bi) {
                if (!reachable[bi] || !pre_ra.blocks[bi]) continue;
                if (bi > 0) {
                    std::vector<uint64_t> in_bs(words, ~uint64_t{0});
                    bool any_pred = false;
                    for (size_t p : preds[bi]) {
                        if (!reachable[p]) continue;
                        any_pred = true;
                        bs_and_eq(in_bs, must_def_out[p]);
                    }
                    if (!any_pred) std::fill(in_bs.begin(), in_bs.end(), 0);
                    if (in_bs != must_def_in[bi]) {
                        must_def_in[bi] = in_bs;
                        changed = true;
                    }
                }
                std::vector<uint64_t> cur = must_def_in[bi];
                for (const auto& ip : pre_ra.blocks[bi]->instructions) {
                    if (!ip) continue;
                    for (const LirOperand& d : ip->defs) {
                        if (d.is_vreg() && is_managed(d.vreg_val)) bs_set(cur, d.vreg_val.id);
                    }
                }
                if (cur != must_def_out[bi]) {
                    must_def_out[bi] = std::move(cur);
                    changed = true;
                }
            }
        }
    }

    // 3) Index post_ra blocks by ID, enforce empty `live_gcrefs` on `no_gc_point`
    //    calls & GuardExit instructions, validate unreachable blocks, and verify
    //    every reachable GC point bidirectionally!
    std::unordered_map<uint32_t, const LirBlock*> post_blks;
    for (const auto& pb : post_ra.blocks) {
        if (!pb) continue;
        post_blks[pb->id] = pb.get();
        auto pre_it = pre_blk_idx.find(pb->id);
        const bool is_unreach = (pre_it == pre_blk_idx.end()) || !reachable[pre_it->second];
        for (const auto& ip : pb->instructions) {
            if (!ip) continue;
            if ((ip->is_call() && ip->no_gc_point) || ip->opcode == LirOpcode::GuardExit) {
                if (!ip->live_gcrefs.empty()) {
                    rep.add_error("GC liveness check: no_gc_point call or GuardExit in block '" +
                                  pb->name + "' unexpectedly carries non-empty live_gcrefs");
                }
            }
            if (pre_it == pre_blk_idx.end() && is_gc_point(*ip)) {
                rep.add_error("GC liveness check: post_ra split block '" + pb->name +
                              "' unexpectedly contains a GC point");
            }
            if (is_unreach && is_gc_point(*ip)) {
                std::unordered_set<uint32_t> seen;
                for (const VReg& v : ip->live_gcrefs) {
                    if (!seen.insert(v.id).second || !is_managed(v)) {
                        rep.add_error("GC liveness check: unreachable block '" + pb->name +
                                      "' has invalid or duplicate live_gcref %v" + std::to_string(v.id));
                    }
                }
            }
        }
    }

    for (size_t bi = 0; bi < nb; ++bi) {
        const LirBlock* pre_blk = pre_ra.blocks[bi].get();
        if (!pre_blk || !reachable[bi]) continue;

        std::vector<const LirInst*> pre_gc_insts;
        std::vector<std::vector<uint64_t>> pre_live_across;
        std::vector<std::vector<uint64_t>> pre_must_def;

        const auto& ins = pre_blk->instructions;
        std::vector<std::vector<uint64_t>> inst_live_across(ins.size());
        if (words > 0) {
            std::vector<uint64_t> cur = live_out[bi];
            for (size_t ii = ins.size(); ii-- > 0;) {
                if (!ins[ii]) continue;
                std::vector<uint64_t> across = cur;
                for (const LirOperand& d : ins[ii]->defs) {
                    if (d.is_vreg() && is_managed(d.vreg_val)) bs_clear(across, d.vreg_val.id);
                }
                if (is_gc_point(*ins[ii])) inst_live_across[ii] = across;
                cur = std::move(across);
                collect_inst_uses(*ins[ii], cur);
            }
        }

        std::vector<uint64_t> def_cur = words > 0 ? must_def_in[bi] : std::vector<uint64_t>{};
        for (size_t ii = 0; ii < ins.size(); ++ii) {
            if (!ins[ii]) continue;
            if (is_gc_point(*ins[ii])) {
                pre_gc_insts.push_back(ins[ii].get());
                pre_live_across.push_back(words > 0 ? inst_live_across[ii] : std::vector<uint64_t>{});
                pre_must_def.push_back(def_cur);
            }
            for (const LirOperand& d : ins[ii]->defs) {
                if (d.is_vreg() && is_managed(d.vreg_val)) bs_set(def_cur, d.vreg_val.id);
            }
        }

        auto pbit = post_blks.find(pre_blk->id);
        if (pbit == post_blks.end()) {
            if (!pre_gc_insts.empty()) {
                rep.add_error("GC liveness check: reachable block '" + pre_blk->name +
                              "' with GC points is missing in post_ra");
            }
            continue;
        }

        std::vector<const LirInst*> post_gc_insts;
        for (const auto& pip : pbit->second->instructions) {
            if (pip && is_gc_point(*pip)) post_gc_insts.push_back(pip.get());
        }
        if (post_gc_insts.size() != pre_gc_insts.size()) {
            rep.add_error("GC liveness check: block '" + pre_blk->name + "' GC point count mismatch (pre=" +
                          std::to_string(pre_gc_insts.size()) + ", post=" +
                          std::to_string(post_gc_insts.size()) + ")");
            continue;
        }

        for (size_t gi = 0; gi < pre_gc_insts.size(); ++gi) {
            ++rep.gc_points_checked;
            const LirInst& pre_i = *pre_gc_insts[gi];
            const LirInst& post_i = *post_gc_insts[gi];
            if (pre_i.opcode != post_i.opcode || pre_i.mir_origin != post_i.mir_origin) {
                rep.add_error("GC liveness check: GC point #" + std::to_string(gi) + " in block '" +
                              pre_blk->name + "' opcode/origin mismatch between pre_ra and post_ra");
                continue;
            }

            std::unordered_set<uint32_t> actual_ids;
            for (const VReg& v : post_i.live_gcrefs) {
                if (!actual_ids.insert(v.id).second) {
                    rep.add_error("Duplicate VReg %v" + std::to_string(v.id) +
                                  " in live_gcrefs at GC point in block '" + pre_blk->name + "'");
                    continue;
                }
                if (!is_managed(v)) {
                    rep.add_error("Non-managed or invalid VReg %v" + std::to_string(v.id) +
                                  " in live_gcrefs at GC point in block '" + pre_blk->name + "'");
                    continue;
                }
                if (words > 0 && !bs_get(pre_must_def[gi], v.id)) {
                    rep.add_error("Uninitialized managed VReg %v" + std::to_string(v.id) +
                                  " in live_gcrefs at GC point in block '" + pre_blk->name + "'");
                }
                if (words > 0 && !bs_get(pre_live_across[gi], v.id)) {
                    rep.add_error("Dead/non-live managed VReg %v" + std::to_string(v.id) +
                                  " spuriously listed in live_gcrefs at GC point in block '" + pre_blk->name + "'");
                }
            }

            if (words > 0) {
                for (size_t vid = 0; vid < n_vregs; ++vid) {
                    if (bs_get(pre_live_across[gi], vid) && !actual_ids.count(static_cast<uint32_t>(vid))) {
                        const auto& info = post_ra.vreg_table[vid];
                        const std::string loc = info.is_spilled
                            ? ("spill slot " + std::to_string(info.assigned_spill_slot))
                            : ("callee-saved GPR " + std::to_string(info.assigned_preg.code));
                        rep.add_error("Live managed VReg %v" + std::to_string(vid) + " (" + loc +
                                      ") missing from live_gcrefs at GC point in block '" + pre_blk->name + "'");
                    }
                }
            }
        }
    }

    return rep;
}

CertifiedMirEquivResult verify_deopt_guard_equivalence_certified(
    const Function& optimized,
    const Function& tier0,
    const CertifiedMirEquivOptions& opts
) {
    using namespace certified_vc_detail;
    BuiltDeoptQuery q = build_deopt_guard_query(optimized, tier0, opts.equiv_opts, opts.raw_no_rewrite);
    if (q.early_status != EquivStatus::ProvenEquivalent) {
        CertifiedMirEquivResult out;
        out.constructed_without_rewrites = opts.raw_no_rewrite;
        out.equiv = EquivResult{q.early_status, {}, q.early_diag};
        return out;
    }

    return solve_vc_list_certified_result(
        q.ctx, build_deopt_vcs(q),
        "Deopt/OSR guard preservation certified query for @" + std::string(optimized.name()), opts,
        [&](const std::vector<uint64_t>& model) -> std::string {
            std::ostringstream d;
            d << "Deopt/OSR semantic mismatch for @" << optimized.name()
              << " (guard_pass_diff=" << q.ctx.eval_concrete(q.pass_diff, model);
            for (const auto& [rid, ed] : q.exit_diffs) {
                if (q.ctx.eval_concrete(ed, model) != 0) {
                    d << ", resume_id=" << rid << "_diff=1";
                }
            }
            d << ", args=[";
            for (size_t i = 0; i < q.param_vars.size(); ++i) {
                if (i) d << ", ";
                d << "0x" << std::hex << q.ctx.eval_concrete(q.param_vars[i], model) << std::dec;
            }
            d << "])";
            return d.str();
        });
}

bool verify_deopt_guard_certificate(
    const Function& optimized,
    const Function& tier0,
    const CertifiedMirEquivResult& cert,
    const CertifiedMirEquivOptions& opts,
    std::string* err_out
) {
    using namespace certified_vc_detail;
    BuiltDeoptQuery q = build_deopt_guard_query(optimized, tier0, opts.equiv_opts, opts.raw_no_rewrite);
    if (q.early_status != EquivStatus::ProvenEquivalent) {
        return fail_cert(err_out, "re-derived deopt guard query failed: " + q.early_diag);
    }
    return verify_vc_list_result_zero_sat(
        q.ctx, build_deopt_vcs(q),
        "Deopt/OSR guard preservation certified query for @" + std::string(optimized.name()),
        cert, opts, err_out);
}

} // namespace brass::verify
