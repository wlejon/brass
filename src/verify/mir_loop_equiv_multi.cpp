#include <brass/verify/smt_equiv.hpp>
#include "certified_vc_internal.hpp"
#include "mir_loop_equiv_internal.hpp"

#include <string>
#include <unordered_set>
#include <vector>

namespace brass::verify::detail {

EquivResult verify_mir_multi_loop_equivalence(
    const Function& before,
    const Function& after,
    const std::vector<const BasicBlock*>& hb,
    const std::vector<const BasicBlock*>& ha,
    const EquivOptions& opts,
    const CertifiedMirEquivOptions* cert_opts,
    CertifiedMirEquivResult* cert_out,
    const CertifiedMirEquivResult* verify_cert,
    std::string* verify_err) {

    const bool verify_only = (verify_cert != nullptr);
    const bool certified = (cert_opts != nullptr && (cert_out != nullptr || verify_only));
    EquivResult res;
    const size_t m = hb.size();
    if (m != ha.size() || m < 2) {
        res.status = EquivStatus::Unsupported;
        res.diagnostic = "Multi-loop cutset count mismatch";
        if (verify_only && verify_err) *verify_err = res.diagnostic;
        return res;
    }
    for (size_t i = 0; i < m; ++i) {
        if (hb[i]->param_count() != ha[i]->param_count()) {
            res.status = EquivStatus::Unsupported;
            res.diagnostic = "Loop header block parameter count mismatch";
            if (verify_only && verify_err) *verify_err = res.diagnostic;
            return res;
        }
        for (size_t k = 0; k < hb[i]->param_count(); ++k) {
            if (hb[i]->param(k)->type() != ha[i]->param(k)->type()) {
                res.status = EquivStatus::Unsupported;
                res.diagnostic = "Loop header parameter types do not match";
                if (verify_only && verify_err) *verify_err = res.diagnostic;
                return res;
            }
        }
    }

    std::unordered_set<const BasicBlock*> cut_b(hb.begin(), hb.end());
    std::unordered_set<const BasicBlock*> cut_a(ha.begin(), ha.end());

    BVContext ctx(certified && cert_opts->raw_no_rewrite);
    std::vector<BVNodeId> param_vars;
    std::vector<std::vector<BVNodeId>> param_vec_vars;
    if (!init_fn_sym_params(ctx, before, param_vars, param_vec_vars)) {
        res.status = EquivStatus::Unsupported;
        res.diagnostic = "Unsupported parameter type";
        if (verify_only && verify_err) *verify_err = res.diagnostic;
        return res;
    }

    EquivOptions reg_opts = opts;
    reg_opts.loop_unroll_bound = 0;

    std::vector<std::vector<SymCapturedEdge>> incoming_b(m);
    std::vector<std::vector<SymCapturedEdge>> incoming_a(m);
    std::vector<BVNodeId> reach_cond(m, ctx.make_const(0, 1));
    BVNodeId total_diff = ctx.make_const(0, 1);

    for (int s = -1; s < static_cast<int>(m); ++s) {
        SymExecRegionConfig seg_cfg_b;
        SymExecRegionConfig seg_cfg_a;
        seg_cfg_b.capture_blocks = cut_b;
        seg_cfg_a.capture_blocks = cut_a;
        seg_cfg_b.param_vec_vars = param_vec_vars;
        seg_cfg_a.param_vec_vars = param_vec_vars;
        seg_cfg_b.forbid_solver_rewrites = certified;
        seg_cfg_a.forbid_solver_rewrites = certified;

        BVNodeId seg_reach = ctx.make_const(1, 1);
        if (s < 0) {
            seg_cfg_b.start_block = before.entry_block();
            seg_cfg_a.start_block = after.entry_block();
            seg_cfg_b.capture_on_first_visit = true;
            seg_cfg_a.capture_on_first_visit = true;
        } else {
            const size_t si = static_cast<size_t>(s);
            if (incoming_b[si].empty() || incoming_a[si].empty()) {
                if (certified) {
                    res.status = EquivStatus::Unsupported;
                    res.diagnostic = "Cutset header missing incoming edges in certified multi-loop induction";
                    if (verify_only && verify_err) *verify_err = res.diagnostic;
                    return res;
                }
                continue;
            }
            MergedCapture init_b = merge_captured_edges(ctx, hb[si], incoming_b[si]);
            MergedCapture init_a = merge_captured_edges(ctx, ha[si], incoming_a[si]);
            seg_cfg_b.initial_vals = std::move(init_b.vals);
            seg_cfg_a.initial_vals = std::move(init_a.vals);
            seg_cfg_b.initial_vec_vals = std::move(init_b.vec_vals);
            seg_cfg_a.initial_vec_vals = std::move(init_a.vec_vals);
            for (size_t k = 0; k < hb[si]->param_count(); ++k) {
                Type pt = hb[si]->param(k)->type();
                if (pt.is_vector()) {
                    uint32_t lanes = pt.vector_lanes();
                    uint32_t ew = type_bv_width(pt.element_type());
                    std::vector<BVNodeId> shv(lanes);
                    for (uint32_t l = 0; l < lanes; ++l) {
                        shv[l] = ctx.make_var("loop" + std::to_string(si) + "_h" + std::to_string(k) + "_l" + std::to_string(l),
                                              ew, pt.element_type().is_float());
                    }
                    seg_cfg_b.initial_vec_vals[hb[si]->param(k)] = shv;
                    seg_cfg_a.initial_vec_vals[ha[si]->param(k)] = std::move(shv);
                } else {
                    BVNodeId sh = ctx.make_var("loop" + std::to_string(si) + "_h" + std::to_string(k),
                                               type_bv_width(pt), pt.is_float());
                    seg_cfg_b.initial_vals[hb[si]->param(k)] = sh;
                    seg_cfg_a.initial_vals[ha[si]->param(k)] = sh;
                }
            }
            seg_cfg_b.start_block = hb[si];
            seg_cfg_a.start_block = ha[si];
            seg_cfg_b.capture_on_first_visit = false;
            seg_cfg_a.capture_on_first_visit = false;
            seg_reach = reach_cond[si];
        }

        InitMemEnv seg_mem;
        SymExecOutput seg_b = symbolically_execute_mir_region(ctx, before, param_vars, seg_mem, reg_opts, seg_cfg_b);
        if (!seg_b.supported) {
            res.status = EquivStatus::Unsupported;
            res.diagnostic = seg_b.error_msg;
            if (verify_only && verify_err) *verify_err = res.diagnostic;
            return res;
        }
        SymExecOutput seg_a = symbolically_execute_mir_region(ctx, after, param_vars, seg_mem, reg_opts, seg_cfg_a);
        if (!seg_a.supported) {
            res.status = EquivStatus::Unsupported;
            res.diagnostic = seg_a.error_msg;
            if (verify_only && verify_err) *verify_err = res.diagnostic;
            return res;
        }
        if (seg_b.hit_truncation || seg_a.hit_truncation ||
            (certified && (seg_b.has_type_error || seg_a.has_type_error))) {
            res.status = EquivStatus::Unknown;
            res.diagnostic = "Cutset segment hit loop truncation bound or type error";
            if (verify_only && verify_err) *verify_err = res.diagnostic;
            return res;
        }

        BVNodeId seg_diff = build_region_obs_diff(ctx, seg_reach, seg_mem, seg_b, seg_a, before.return_type(), opts, certified);
        BVNodeId seg_no_abort = ctx.make_binary(
            BVOp::And, seg_reach,
            ctx.make_binary(
                BVOp::And,
                ctx.make_binary(BVOp::And,
                                ctx.make_unary(BVOp::Not, seg_b.guard_failed, 1),
                                ctx.make_unary(BVOp::Not, seg_a.guard_failed, 1), 1),
                ctx.make_binary(BVOp::And,
                                ctx.make_unary(BVOp::Not, seg_b.trapped, 1),
                                ctx.make_unary(BVOp::Not, seg_a.trapped, 1), 1), 1), 1);

        for (size_t j = 0; j < m; ++j) {
            std::vector<SymCapturedEdge> eb, ea;
            for (const auto& e : seg_b.captured_edges) {
                if (e.target == hb[j]) eb.push_back(e);
            }
            for (const auto& e : seg_a.captured_edges) {
                if (e.target == ha[j]) ea.push_back(e);
            }
            // Soundness fix (CRITICAL #1): an edge from a later-ordered header `s`
            // back to an earlier-ordered header `j < s` (irreducible/mutual loop cycle
            // or non-DAG header flow) would bypass `reach_cond[j]` & `incoming[j]`.
            if (certified && static_cast<int>(j) < s && (!eb.empty() || !ea.empty())) {
                res.status = EquivStatus::Unsupported;
                res.diagnostic = "Cyclic / back-to-earlier header edge unsupported in certified multi-loop induction";
                if (verify_only && verify_err) *verify_err = res.diagnostic;
                return res;
            }
            MergedCapture mc_b = merge_captured_edges(ctx, hb[j], eb);
            MergedCapture mc_a = merge_captured_edges(ctx, ha[j], ea);

            BVNodeId cond_ne = ctx.make_binary(BVOp::Xor, mc_b.cond, mc_a.cond, 1);
            seg_diff = ctx.make_binary(BVOp::Or, seg_diff, ctx.make_binary(BVOp::And, seg_no_abort, cond_ne, 1), 1);

            BVNodeId both_j = ctx.make_binary(BVOp::And, seg_no_abort,
                                              ctx.make_binary(BVOp::And, mc_b.cond, mc_a.cond, 1), 1);
            for (size_t k = 0; k < hb[j]->param_count(); ++k) {
                BVNodeId arg_ne = compare_captured_arg(ctx, hb[j]->param(k)->type(),
                                                       mc_b.args[k], mc_a.args[k],
                                                       mc_b.vec_args[k], mc_a.vec_args[k]);
                seg_diff = ctx.make_binary(BVOp::Or, seg_diff, ctx.make_binary(BVOp::And, both_j, arg_ne, 1), 1);
            }
            if (static_cast<int>(j) > s) {
                for (auto& e : eb) incoming_b[j].push_back(e);
                for (auto& e : ea) incoming_a[j].push_back(e);
                reach_cond[j] = ctx.make_binary(BVOp::Or, reach_cond[j], both_j, 1);
            }
        }
        total_diff = ctx.make_binary(BVOp::Or, total_diff, seg_diff, 1);
    }

    if (verify_only) {
        using namespace certified_vc_detail;
        const std::vector<ExpectedVcItem> vcs = {{"multi_loop_induction", total_diff}};
        const bool ok = verify_vc_list_result_zero_sat(
            ctx, vcs, "MIR multi-loop certified induction", *verify_cert, *cert_opts, verify_err);
        res.status = ok ? EquivStatus::ProvenEquivalent : EquivStatus::Unknown;
        return res;
    }

    if (certified) {
        using namespace certified_vc_detail;
        const std::vector<ExpectedVcItem> vcs = {{"multi_loop_induction", total_diff}};
        cert_out->query_smt2_sha256 = compute_vc_list_smt2_sha256(ctx, vcs, "MIR multi-loop certified induction");
        CertifiedSolveOutcome solved = solve_nonzero_certified(ctx, total_diff, make_certified_solve_opts(*cert_opts));
        cert_out->used_theory_lowering = solved.used_theory_lowering;
        if (solved.status == SolveOutcome::Unsat && solved.independently_verified) {
            MirEquivVcRecord rec = build_vc_record(ctx, "multi_loop_induction", total_diff, solved, cert_opts->retain_sat_proof);
            cert_out->proof_steps_checked = rec.proof_steps_checked;
            cert_out->proof_hints_checked = rec.proof_hints_checked;
            cert_out->cert_kind = rec.cert_kind;
            cert_out->vcs.push_back(std::move(rec));
            cert_out->independently_verified = true;
            res.status = EquivStatus::ProvenEquivalent;
            return res;
        }
        cert_out->used_theory_lowering = false;
        cert_out->query_smt2_sha256 = Sha256Digest{};
        res.status = EquivStatus::Unknown;
        res.diagnostic = "Certified multi-loop induction inconclusive";
        return res;
    }

    if (solve_nonzero(ctx, total_diff, opts.max_sat_conflicts).status == SolveOutcome::Unsat) {
        res.status = EquivStatus::ProvenEquivalent;
        return res;
    }
    return validate_bounded_counterexample(before, after, opts);
}

} // namespace brass::verify::detail
