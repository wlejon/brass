#include <brass/verify/autodiff_verify.hpp>

#include "../mir/autodiff_internal.hpp"
#include "autodiff_verify_algebra.hpp"
#include "mir_sym_exec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <queue>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace brass::verify {

namespace {

using namespace ad_verify_detail;

BVNodeId make_fp_in_box(BVContext& ctx, BVNodeId x, uint32_t w, double lo, double hi) {
    BVNodeId c_lo = ctx.make_const(fp_const_bits(lo, w), w);
    BVNodeId c_hi = ctx.make_const(fp_const_bits(hi, w), w);
    return ctx.make_binary(BVOp::And, ctx.make_binary(BVOp::FGe, x, c_lo, 1),
                           ctx.make_binary(BVOp::FLe, x, c_hi, 1), 1);
}

bool find_concrete_duality_counterexample(
    const BVContext& ctx, BVNodeId lhs, BVNodeId rhs, uint32_t fp_w,
    const std::vector<BVNodeId>& x_vars, const std::vector<BVNodeId>& v_vars,
    BVNodeId u_var, const AdVerifyOptions& opts, AdCounterexample& out_cex) {
    std::vector<uint64_t> env(ctx.vars().size(), 0);
    auto set_var = [&](BVNodeId nid, double val) {
        const BVNode& n = ctx.nodes()[nid];
        if (n.op == BVOp::Var) env[n.imm] = fp_const_bits(val, n.width);
    };
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    auto next_u = [&]() -> double {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return static_cast<double>((rng * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
    };
    const double span = opts.input_hi - opts.input_lo;
    for (int sample = 0; sample < 64; ++sample) {
        std::vector<double> xv, vv;
        for (BVNodeId xid : x_vars) {
            double val = (sample == 0) ? 0.5 : (sample == 1) ? -0.75 : (opts.input_lo + span * next_u());
            if (sample != 2 && std::abs(val) < 0.05) val = (val >= 0 ? 0.25 : -0.25);
            xv.push_back(val);
            set_var(xid, val);
        }
        for (BVNodeId vid : v_vars) {
            double val = (sample == 0) ? 1.0 : (opts.input_lo + span * next_u());
            vv.push_back(val);
            set_var(vid, val);
        }
        double uv = (sample == 0) ? 1.0 : (opts.input_lo + span * next_u());
        set_var(u_var, uv);

        double lv = bits_to_double(ctx.eval_concrete(lhs, env), fp_w);
        double rv = bits_to_double(ctx.eval_concrete(rhs, env), fp_w);
        const bool bad = std::isnan(lv) || std::isnan(rv) ||
                         std::abs(lv - rv) > opts.duality_rel_tol * (1.0 + std::max(std::abs(lv), std::abs(rv)));
        if (bad) {
            out_cex.property = "adjoint_duality";
            out_cex.primal_inputs = xv;
            out_cex.tangent_inputs = vv;
            out_cex.cotangent_seed = uv;
            out_cex.observed_lhs = lv;
            out_cex.observed_rhs = rv;
            std::ostringstream oss;
            oss << "<Jv, u> = " << lv << " != <v, J^Tu> = " << rv;
            out_cex.detail = oss.str();
            return true;
        }
    }
    return false;
}

bool find_concrete_nan_counterexample(
    const BVContext& ctx, const std::vector<BVNodeId>& grad_nodes, uint32_t fp_w,
    const std::vector<BVNodeId>& x_vars, BVNodeId u_var, const AdVerifyOptions& opts,
    AdCounterexample& out_cex) {
    std::vector<uint64_t> env(ctx.vars().size(), 0);
    auto set_var = [&](BVNodeId nid, double val) {
        const BVNode& n = ctx.nodes()[nid];
        if (n.op == BVOp::Var) env[n.imm] = fp_const_bits(val, n.width);
    };
    // Singular points, then points spread across the input box out to its edges.
    std::vector<double> probes = {0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1e-6, -1e-6, 2.0, -2.0};
    for (double t : {0.25, 0.5, 0.75, 0.9, 1.0}) {
        probes.push_back(opts.input_lo + t * (opts.input_hi - opts.input_lo));
        probes.push_back(opts.input_hi - t * (opts.input_hi - opts.input_lo));
    }
    for (double p : probes) {
        if (p < opts.input_lo || p > opts.input_hi) continue;
        for (double uv : {0.0, 1.0, -1.0}) {
            std::vector<double> xv;
            for (BVNodeId xv_id : x_vars) { xv.push_back(p); set_var(xv_id, p); }
            if (u_var != 0) set_var(u_var, uv);
            for (size_t gi = 0; gi < grad_nodes.size(); ++gi) {
                double gv = bits_to_double(ctx.eval_concrete(grad_nodes[gi], env), fp_w);
                if (std::isnan(gv) || std::isinf(gv)) {
                    out_cex.property = "nan_safety";
                    out_cex.primal_inputs = xv;
                    out_cex.cotangent_seed = uv;
                    out_cex.observed_lhs = gv;
                    std::ostringstream oss;
                    oss << "non-finite gradient[" << gi << "] = " << gv << " at x=" << p << ", u=" << uv;
                    out_cex.detail = oss.str();
                    return true;
                }
            }
        }
    }
    return false;
}

} // namespace

AdVerificationCertificate verify_autodiff(
    const Function& primal, const Function* jvp_fn, const Function* vjp_fn,
    const AdConfig& cfg, const AdVerifyOptions& opts) {
    AdVerificationCertificate cert;

    if (vjp_fn) {
        cert.race_free = verify_gpu_shared_race_freedom(*vjp_fn, &cert.race_detail);
        if (cert.race_free == AdCheckStatus::Proven) ++cert.queries_proven;
        else if (cert.race_free == AdCheckStatus::Counterexample) {
            AdCounterexample cex;
            cex.property = "gpu_shared_race_freedom";
            cex.detail = cert.race_detail;
            cert.counterexamples.push_back(std::move(cex));
        }
    }

    // A property whose function was given starts Unknown, with the reason it was not
    // decided; only a proof or a counterexample replaces that. Skipped means the
    // function it needs was not given.
    if (vjp_fn) { cert.nan_safe = AdCheckStatus::Unknown; cert.nan_method = "not checked"; }
    if (jvp_fn) { cert.duality = AdCheckStatus::Unknown; cert.duality_method = "not checked"; }
    auto undecided = [&](const std::string& why) -> AdVerificationCertificate& {
        if (cert.nan_safe == AdCheckStatus::Unknown) cert.nan_method = "not checked: " + why;
        if (cert.duality == AdCheckStatus::Unknown) cert.duality_method = "not checked: " + why;
        return cert;
    };

    if (!primal.has_body() || !primal.entry_block()) return undecided("the primal has no body");

    ActivityReport act = analyze_activity(primal, cfg);
    const Type ret_type = primal.return_type();
    if (ret_type.is_void() || !ad_detail::is_fp_scalar(ret_type))
        return undecided("only functions returning one floating-point scalar are modelled");

    std::vector<size_t> active_fp_params;
    for (size_t idx : act.resolved_active_params) {
        if (idx < primal.param_count() && ad_detail::is_fp_scalar(primal.param_type(idx))) {
            active_fp_params.push_back(idx);
        }
    }
    if (active_fp_params.empty()) return undecided("no active floating-point scalar parameters");

    const uint32_t fp_w = type_bv_width(ret_type);
    EquivOptions eq_opts;
    eq_opts.loop_unroll_bound = opts.loop_unroll_bound;
    eq_opts.max_sat_conflicts = opts.max_sat_conflicts;
    eq_opts.assume_calls_pure = true;

    BVContext ctx;
    InitMemEnv init_mem;
    std::vector<BVNodeId> primal_vars, active_x_vars;
    primal_vars.reserve(primal.param_count());
    for (size_t i = 0; i < primal.param_count(); ++i) {
        const Type pt = primal.param_type(i);
        BVNodeId var = ctx.make_var("x" + std::to_string(i), type_bv_width(pt), ad_detail::is_fp_scalar(pt));
        primal_vars.push_back(var);
        if (std::find(active_fp_params.begin(), active_fp_params.end(), i) != active_fp_params.end()) {
            active_x_vars.push_back(var);
        }
    }
    BVNodeId u_var = ctx.make_var("u_adj", fp_w, true);

    std::vector<BVNodeId> vjp_grad_nodes;
    bool vjp_sym_ok = false;
    if (vjp_fn && vjp_fn->has_body()) {
        const bool single_ret = !vjp_fn->return_type().is_void();
        std::vector<BVNodeId> vjp_args = primal_vars;
        vjp_args.push_back(u_var);
        std::vector<BVNodeId> grad_ptrs;
        constexpr uint64_t kGradBase = 0x5000000000000000ULL;
        if (!single_ret) {
            for (size_t k = 0; k < active_fp_params.size(); ++k) {
                BVNodeId gp = ctx.make_const(kGradBase + k * 64ULL, 64);
                grad_ptrs.push_back(gp);
                vjp_args.push_back(gp);
                for (uint32_t bi = 0; bi < fp_w / 8; ++bi) {
                    const uint64_t baddr = kGradBase + k * 64ULL + bi;
                    BVNodeId z8 = ctx.make_const(0, 8);
                    init_mem.bytes.push_back({ctx.make_const(baddr, 64), z8, z8, LinearAddrKey{{}, baddr}});
                }
            }
        }
        if (vjp_args.size() == vjp_fn->param_count()) {
            SymExecOutput vout = symbolically_execute_mir(ctx, *vjp_fn, vjp_args, init_mem, eq_opts);
            if (vout.hit_truncation) {
                undecided("the VJP has a loop longer than the unroll bound (" +
                          std::to_string(opts.loop_unroll_bound) + ")");
            } else if (!vout.supported || vout.has_type_error) {
                undecided("the VJP uses an instruction symbolic execution does not model");
            }
            if (vout.supported && !vout.has_type_error && !vout.hit_truncation) {
                vjp_sym_ok = true;
                std::unordered_map<BVNodeId, BVNodeId> norm_memo;
                if (single_ret) {
                    vjp_grad_nodes.push_back(normalize_mem_nodes(ctx, vout.ret_val, norm_memo));
                } else {
                    for (BVNodeId gp : grad_ptrs) {
                        BVNodeId raw = read_memory_bv(ctx, init_mem, vout.stores, gp, fp_w / 8);
                        vjp_grad_nodes.push_back(normalize_mem_nodes(ctx, raw, norm_memo));
                    }
                }
            }
        } else {
            undecided("the VJP's signature does not match the primal's");
        }
    }

    if (vjp_sym_ok && !vjp_grad_nodes.empty()) {
        AdCounterexample nan_cex;
        if (find_concrete_nan_counterexample(ctx, vjp_grad_nodes, fp_w, active_x_vars, u_var, opts, nan_cex)) {
            cert.nan_safe = AdCheckStatus::Counterexample;
            cert.nan_method = "concrete-singular-probe";
            cert.counterexamples.push_back(std::move(nan_cex));
        } else if (prove_all_grads_interval_non_nan(ctx, vjp_grad_nodes, active_x_vars, u_var, opts)) {
            cert.nan_safe = AdCheckStatus::Proven;
            cert.nan_method = "sound-fp-interval";
            ++cert.queries_proven;
        } else {
            BVNodeId dom_ok = make_fp_in_box(ctx, u_var, fp_w, opts.input_lo, opts.input_hi);
            for (BVNodeId xv : active_x_vars) {
                dom_ok = ctx.make_binary(BVOp::And, dom_ok,
                                         make_fp_in_box(ctx, xv, ctx.width(xv), opts.input_lo, opts.input_hi), 1);
            }
            // Exact IEEE-754 non-finite check (NaN OR +/-Inf): exponent bits all 1s.
            auto make_fp_non_finite = [&](BVNodeId gn) -> BVNodeId {
                const uint32_t w = ctx.width(gn);
                const uint64_t exp_mask = (w == 32) ? 0x7F800000ULL : 0x7FF0000000000000ULL;
                BVNodeId masked = ctx.make_binary(BVOp::And, gn, ctx.make_const(exp_mask, w), w);
                return ctx.make_binary(BVOp::Eq, masked, ctx.make_const(exp_mask, w), 1);
            };
            BVNodeId any_non_finite = ctx.make_const(0, 1);
            for (BVNodeId gn : vjp_grad_nodes) {
                any_non_finite = ctx.make_binary(BVOp::Or, any_non_finite, make_fp_non_finite(gn), 1);
            }
            CertifiedSolveOptions copt;
            copt.max_sat_conflicts = opts.max_sat_conflicts;
            copt.require_checked_proof = true;
            copt.retain_sat_proof = false;
            copt.prefer_lrat_only = false;
            CertifiedSolveOutcome so = solve_nonzero_certified(
                ctx, ctx.make_binary(BVOp::And, dom_ok, any_non_finite, 1), copt);
            cert.proof_steps_checked += so.proof_steps_checked;
            if (so.status == SolveOutcome::Unsat && so.independently_verified) {
                cert.nan_safe = AdCheckStatus::Proven;
                cert.nan_method = "smt-bv-fp-unsat";
                cert.smt_certified = true;
                cert.smt_cert_kind = so.cert_kind;
                ++cert.queries_proven;
            } else if (so.status == SolveOutcome::Sat && so.independently_verified) {
                cert.nan_safe = AdCheckStatus::Counterexample;
                cert.nan_method = "smt-bv-fp-sat";
                cert.smt_certified = false;
                cert.smt_cert_kind = so.cert_kind;
                AdCounterexample cex;
                cex.property = "nan_safety";
                cex.detail = "SMT solver found finite input producing NaN or infinite adjoint";
                cert.counterexamples.push_back(std::move(cex));
            } else {
                cert.nan_safe = AdCheckStatus::Unknown;
                cert.nan_method = "smt-budget-exceeded";
                cert.smt_certified = false;
            }
        }
    }

    if (jvp_fn && jvp_fn->has_body() && vjp_sym_ok && vjp_grad_nodes.size() == active_fp_params.size()) {
        std::vector<BVNodeId> v_vars, jvp_args = primal_vars;
        for (size_t k = 0; k < active_fp_params.size(); ++k) {
            BVNodeId vv = ctx.make_var("v" + std::to_string(k), type_bv_width(primal.param_type(active_fp_params[k])), true);
            v_vars.push_back(vv);
            jvp_args.push_back(vv);
        }
        if (jvp_args.size() == jvp_fn->param_count()) {
            SymExecOutput jout = symbolically_execute_mir(ctx, *jvp_fn, jvp_args, init_mem, eq_opts);
            if (jout.hit_truncation) {
                cert.duality_method = "not checked: the JVP has a loop longer than the unroll bound";
            } else if (!jout.supported || jout.has_type_error) {
                cert.duality_method = "not checked: the JVP uses an instruction symbolic execution does not model";
            }
            if (jout.supported && !jout.has_type_error && !jout.hit_truncation) {
                std::unordered_map<BVNodeId, BVNodeId> norm_memo;
                BVNodeId jret = normalize_mem_nodes(ctx, jout.ret_val, norm_memo);
                BVNodeId lhs = ctx.make_binary(BVOp::FMul, jret, u_var, fp_w);
                BVNodeId rhs = ctx.make_const(fp_const_bits(0.0, fp_w), fp_w);
                for (size_t k = 0; k < v_vars.size(); ++k) {
                    BVNodeId term = ctx.make_binary(BVOp::FMul, v_vars[k], vjp_grad_nodes[k], fp_w);
                    rhs = (k == 0) ? term : ctx.make_binary(BVOp::FAdd, rhs, term, fp_w);
                }
                if (prove_real_algebra_equal(ctx, lhs, rhs)) {
                    cert.duality = AdCheckStatus::Proven;
                    cert.duality_method = "symbolic-real-algebra";
                    ++cert.queries_proven;
                    if (opts.export_smt2) {
                        cert.smt2_duality = ctx.export_smt2(ctx.make_binary(BVOp::FNe, lhs, rhs, 1),
                                                            "adjoint duality <Jv,u> == <v,J^Tu>");
                    }
                } else {
                    AdCounterexample cex;
                    if (find_concrete_duality_counterexample(ctx, lhs, rhs, fp_w, active_x_vars, v_vars, u_var, opts, cex)) {
                        cert.duality = AdCheckStatus::Counterexample;
                        cert.duality_method = "concrete-counterexample";
                        cert.counterexamples.push_back(std::move(cex));
                    } else {
                        BVNodeId dom_ok = make_fp_in_box(ctx, u_var, fp_w, opts.input_lo, opts.input_hi);
                        for (BVNodeId xv : active_x_vars) {
                            dom_ok = ctx.make_binary(BVOp::And, dom_ok,
                                                     make_fp_in_box(ctx, xv, ctx.width(xv), opts.input_lo, opts.input_hi), 1);
                        }
                        for (BVNodeId vv : v_vars) {
                            dom_ok = ctx.make_binary(BVOp::And, dom_ok,
                                                     make_fp_in_box(ctx, vv, ctx.width(vv), opts.input_lo, opts.input_hi), 1);
                        }
                        BVNodeId diff = ctx.make_unary(BVOp::FAbs, ctx.make_binary(BVOp::FSub, lhs, rhs, fp_w), fp_w);
                        BVNodeId mag = ctx.make_binary(
                            BVOp::FAdd, ctx.make_const(fp_const_bits(1.0, fp_w), fp_w),
                            ctx.make_binary(BVOp::FMax, ctx.make_unary(BVOp::FAbs, lhs, fp_w),
                                            ctx.make_unary(BVOp::FAbs, rhs, fp_w), fp_w), fp_w);
                        BVNodeId bound = ctx.make_binary(BVOp::FMul,
                                                         ctx.make_const(fp_const_bits(opts.duality_rel_tol, fp_w), fp_w),
                                                         mag, fp_w);
                        // Use Not(FLe(diff, bound)) rather than FGt(diff, bound): in IEEE-754,
                        // FGt(NaN, bound) is FALSE, so FGt would falsely certify NaN / Inf-Inf as UNSAT!
                        BVNodeId bad = ctx.make_binary(
                            BVOp::And, dom_ok,
                            ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::FLe, diff, bound, 1), 1), 1);
                        if (opts.export_smt2) cert.smt2_duality = ctx.export_smt2(bad, "adjoint duality IEEE-754");
                        CertifiedSolveOptions copt;
                        copt.max_sat_conflicts = opts.max_sat_conflicts;
                        copt.require_checked_proof = true;
                        copt.retain_sat_proof = false;
                        copt.prefer_lrat_only = false;
                        CertifiedSolveOutcome so = solve_nonzero_certified(ctx, bad, copt);
                        cert.proof_steps_checked += so.proof_steps_checked;
                        if (so.status == SolveOutcome::Unsat && so.independently_verified) {
                            cert.duality = AdCheckStatus::Proven;
                            cert.duality_method = "smt-bv-fp-unsat";
                            cert.smt_certified = (cert.nan_safe != AdCheckStatus::Unknown &&
                                                  cert.nan_safe != AdCheckStatus::Counterexample);
                            cert.smt_cert_kind = so.cert_kind;
                            ++cert.queries_proven;
                        } else if (so.status == SolveOutcome::Sat && so.independently_verified) {
                            cert.duality = AdCheckStatus::Counterexample;
                            cert.duality_method = "smt-bv-fp-sat";
                            cert.smt_certified = false;
                            cert.smt_cert_kind = so.cert_kind;
                            AdCounterexample smt_cex;
                            smt_cex.property = "adjoint_duality";
                            smt_cex.detail = "SMT solver found duality violation";
                            cert.counterexamples.push_back(std::move(smt_cex));
                        } else {
                            cert.duality = AdCheckStatus::Unknown;
                            cert.duality_method = "smt-budget-exceeded";
                            cert.smt_certified = false;
                        }
                    }
                }
            }
        }
    }

    return cert;
}

} // namespace brass::verify
