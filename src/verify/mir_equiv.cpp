#include <brass/verify/smt_equiv.hpp>
#include <brass/verify/bv_theories.hpp>
#include "mir_sym_exec.hpp"
#include <brass/mir/module.hpp>
#include <brass/mir/function.hpp>
#include <algorithm>
#include <cstring>
#include <sstream>

namespace brass::verify {
namespace {

RuntimeValue model_bits_to_runtime_value(Type t, uint64_t bits) {
    switch (t.kind()) {
        case TypeKind::I8:     return RuntimeValue::from_i32(static_cast<int32_t>(bits & 0xFFu));
        case TypeKind::I16:    return RuntimeValue::from_i32(static_cast<int32_t>(bits & 0xFFFFu));
        case TypeKind::F16:    return RuntimeValue::from_f16_bits(static_cast<uint16_t>(bits & 0xFFFFu));
        case TypeKind::BF16:   return RuntimeValue::from_bf16_bits(static_cast<uint16_t>(bits & 0xFFFFu));
        case TypeKind::I32:    return RuntimeValue::from_i32(static_cast<int32_t>(static_cast<uint32_t>(bits)));
        case TypeKind::I64:    return RuntimeValue::from_i64(static_cast<int64_t>(bits));
        case TypeKind::F32: {
            float f = 0.0f;
            uint32_t b32 = static_cast<uint32_t>(bits);
            std::memcpy(&f, &b32, 4);
            return RuntimeValue::from_f32(f);
        }
        case TypeKind::F64: {
            double d = 0.0;
            std::memcpy(&d, &bits, 8);
            return RuntimeValue::from_f64(d);
        }
        case TypeKind::Ptr:    return RuntimeValue::from_ptr(static_cast<uintptr_t>(bits));
        case TypeKind::GCRef:  return RuntimeValue::from_gcref(static_cast<uintptr_t>(bits));
        case TypeKind::Tagged: return RuntimeValue::from_tagged(bits);
        default:               return RuntimeValue::from_void();
    }
}

struct BuiltEquivQuery {
    explicit BuiltEquivQuery(bool raw_no_rewrite = false) : ctx(raw_no_rewrite) {}

    BVContext ctx;
    std::vector<BVNodeId> param_vars;
    std::vector<std::vector<BVNodeId>> param_vec_vars;
    SymExecOutput out_before;
    SymExecOutput out_after;
    BVNodeId mismatch = 0;
    BVNodeId guard_diff = 0;
    BVNodeId deopt_diff = 0;
    BVNodeId trap_diff = 0;
    BVNodeId ret_diff = 0;
    BVNodeId mem_diff = 0;
    EquivStatus early_status = EquivStatus::ProvenEquivalent;
    std::string early_diag;
};

BuiltEquivQuery build_mir_equiv_query(
    const Function& before,
    const Function& after,
    const EquivOptions& opts,
    bool raw_no_rewrite = false,
    bool forbid_solver_rewrites = false) {

    BuiltEquivQuery q(raw_no_rewrite);
    if (before.param_count() != after.param_count() || before.return_type() != after.return_type()) {
        q.early_status = EquivStatus::Counterexample;
        q.early_diag = "Function signature mismatch between unoptimized and optimized MIR";
        return q;
    }
    q.param_vec_vars.resize(before.param_count());
    for (size_t i = 0; i < before.param_count(); ++i) {
        Type pt = before.param_type(i);
        if (pt != after.param_type(i)) {
            q.early_status = EquivStatus::Counterexample;
            q.early_diag = "Parameter " + std::to_string(i) + " type mismatch";
            return q;
        }
        if (pt.is_vector()) {
            uint32_t lanes = pt.vector_lanes();
            uint32_t ew = type_bv_width(pt.element_type());
            if (lanes == 0 || ew == 0 || lanes * ew > 256) {
                q.early_status = EquivStatus::Unsupported;
                q.early_diag = "Unsupported vector parameter type";
                return q;
            }
            q.param_vars.push_back(UINT32_MAX);
            std::vector<BVNodeId> vvars(lanes);
            for (uint32_t l = 0; l < lanes; ++l) {
                vvars[l] = q.ctx.make_var("arg" + std::to_string(i) + "_l" + std::to_string(l),
                                          ew, pt.element_type().is_float());
            }
            q.param_vec_vars[i] = std::move(vvars);
        } else {
            uint32_t w = type_bv_width(pt);
            if (w == 0) {
                q.early_status = EquivStatus::Unsupported;
                q.early_diag = "Unsupported parameter type";
                return q;
            }
            q.param_vars.push_back(q.ctx.make_var("arg" + std::to_string(i), w, pt.is_float()));
        }
    }

    InitMemEnv init_mem;
    SymExecRegionConfig sym_cfg;
    sym_cfg.param_vec_vars = q.param_vec_vars;
    sym_cfg.forbid_solver_rewrites = forbid_solver_rewrites;
    q.out_before = symbolically_execute_mir_region(q.ctx, before, q.param_vars, init_mem, opts, sym_cfg);
    if (!q.out_before.supported) {
        q.early_status = EquivStatus::Unsupported;
        q.early_diag = q.out_before.error_msg;
        return q;
    }
    q.out_after = symbolically_execute_mir_region(q.ctx, after, q.param_vars, init_mem, opts, sym_cfg);
    if (!q.out_after.supported) {
        q.early_status = EquivStatus::Unsupported;
        q.early_diag = q.out_after.error_msg;
        return q;
    }
    if (!q.out_before.has_type_error && q.out_after.has_type_error) {
        q.early_diag = "Optimized MIR has type/SSA error: " + q.out_after.error_msg;
    }

    BVNodeId both_completed = q.ctx.make_binary(BVOp::And, q.out_before.completed, q.out_after.completed, 1);

    q.guard_diff = q.ctx.make_const(0, 1);
    q.deopt_diff = q.ctx.make_const(0, 1);
    if (opts.check_guards) {
        BVNodeId g_ne = q.ctx.make_binary(BVOp::Xor, q.out_before.guard_failed, q.out_after.guard_failed, 1);
        q.guard_diff = q.ctx.make_binary(BVOp::And, both_completed, g_ne, 1);

        // Verify deopt state_map(), resume_id(), and exit_symbol when both trigger a guard on the same input (#75)
        for (const auto& gb : q.out_before.guard_exits) {
            for (const auto& ga : q.out_after.guard_exits) {
                BVNodeId pair_cond = q.ctx.make_binary(
                    BVOp::And, both_completed,
                    q.ctx.make_binary(BVOp::And, gb.fail_cond, ga.fail_cond, 1), 1);
                if (q.ctx.nodes()[pair_cond].op == BVOp::Const && q.ctx.nodes()[pair_cond].imm == 0) continue;

                BVNodeId pair_bad = q.ctx.make_const(0, 1);
                if (gb.resume_id != ga.resume_id || gb.exit_symbol != ga.exit_symbol ||
                    gb.state_vals.size() != ga.state_vals.size()) {
                    pair_bad = pair_cond;
                } else {
                    for (size_t k = 0; k < gb.state_vals.size(); ++k) {
                        if (gb.state_types[k] != ga.state_types[k] ||
                            q.ctx.width(gb.state_vals[k]) != q.ctx.width(ga.state_vals[k])) {
                            pair_bad = pair_cond;
                            break;
                        }
                        BVNodeId v_ne = q.ctx.make_binary(BVOp::Ne, gb.state_vals[k], ga.state_vals[k], 1);
                        pair_bad = q.ctx.make_binary(BVOp::Or, pair_bad,
                                                     q.ctx.make_binary(BVOp::And, pair_cond, v_ne, 1), 1);
                    }
                }
                q.deopt_diff = q.ctx.make_binary(BVOp::Or, q.deopt_diff, pair_bad, 1);
            }
        }
    }

    BVNodeId no_guard_fail = q.ctx.make_binary(
        BVOp::And, both_completed,
        q.ctx.make_binary(BVOp::And,
                          q.ctx.make_unary(BVOp::Not, q.out_before.guard_failed, 1),
                          q.ctx.make_unary(BVOp::Not, q.out_after.guard_failed, 1), 1), 1);

    BVNodeId t_ne = q.ctx.make_binary(BVOp::Xor, q.out_before.trapped, q.out_after.trapped, 1);
    q.trap_diff = q.ctx.make_binary(BVOp::And, no_guard_fail, t_ne, 1);

    // Where one side reached its end and the other did not, the other was cut
    // off at loop_unroll_bound: a fused or unrolled loop takes a different
    // number of unrolled iterations than the original, so the two complete on
    // different inputs without differing in behaviour. That is no
    // counterexample, and it is not in the mismatch; every difference below is
    // judged where both completed, and verify_mir_equivalence answers Unknown
    // when a proof leaves truncated inputs uncovered.
    BVNodeId both_returned = q.ctx.make_binary(
        BVOp::And, no_guard_fail,
        q.ctx.make_binary(BVOp::And, q.out_before.returned, q.out_after.returned, 1), 1);

    q.ret_diff = q.ctx.make_const(0, 1);
    if (!before.return_type().is_void()) {
        if (before.return_type().is_vector()) {
            uint32_t lanes = before.return_type().vector_lanes();
            BVNodeId any_lane_ne = q.ctx.make_const(0, 1);
            for (uint32_t li = 0; li < lanes && li < q.out_before.ret_vec.size() &&
                                  li < q.out_after.ret_vec.size(); ++li) {
                BVNodeId l_ne = q.ctx.make_binary(BVOp::Ne, q.out_before.ret_vec[li],
                                                  q.out_after.ret_vec[li], 1);
                any_lane_ne = q.ctx.make_binary(BVOp::Or, any_lane_ne, l_ne, 1);
            }
            q.ret_diff = q.ctx.make_binary(BVOp::And, both_returned, any_lane_ne, 1);
        } else {
            BVNodeId r_ne = q.ctx.make_binary(BVOp::Ne, q.out_before.ret_val, q.out_after.ret_val, 1);
            q.ret_diff = q.ctx.make_binary(BVOp::And, both_returned, r_ne, 1);
        }
    }

    q.mem_diff = q.ctx.make_const(0, 1);
    if (opts.check_memory) {
        std::vector<BVNodeId> check_byte_addrs;
        auto collect_addrs = [&](const std::vector<SymStore>& stores) {
            for (const auto& st : stores) {
                // In certified mode (`forbid_solver_rewrites`), never skip stores
                // based on the heuristic `is_local_alloca` tag: an unconstrained
                // offset or escaping alloca could otherwise omit observable stores.
                if (!forbid_solver_rewrites && st.is_local_alloca) continue;
                for (uint32_t b = 0; b < st.num_bytes; ++b) {
                    BVNodeId ba = (b == 0) ? st.addr : q.ctx.make_binary(BVOp::Add, st.addr, q.ctx.make_const(b, 64), 64);
                    if (std::find(check_byte_addrs.begin(), check_byte_addrs.end(), ba) == check_byte_addrs.end())
                        check_byte_addrs.push_back(ba);
                }
            }
        };
        collect_addrs(q.out_before.stores);
        collect_addrs(q.out_after.stores);

        for (BVNodeId ba : check_byte_addrs) {
            BVNodeId mb = read_byte_at(q.ctx, init_mem, q.out_before.stores, ba);
            BVNodeId ma = read_byte_at(q.ctx, init_mem, q.out_after.stores, ba);
            BVNodeId m_ne = q.ctx.make_binary(BVOp::Ne, mb, ma, 1);
            q.mem_diff = q.ctx.make_binary(BVOp::Or, q.mem_diff,
                                           q.ctx.make_binary(BVOp::And, both_completed, m_ne, 1), 1);
        }
    }

    BVNodeId any_guard_or_deopt = q.ctx.make_binary(BVOp::Or, q.guard_diff, q.deopt_diff, 1);
    BVNodeId any_ctrl_diff = q.ctx.make_binary(BVOp::Or, any_guard_or_deopt, q.trap_diff, 1);
    q.mismatch = q.ctx.make_binary(
        BVOp::Or,
        any_ctrl_diff,
        q.ctx.make_binary(BVOp::Or, q.ret_diff, q.mem_diff, 1), 1);

    if (!q.out_before.has_type_error && q.out_after.has_type_error) {
        q.mismatch = q.ctx.make_const(1, 1);
    }

    return q;
}

void populate_counterexample_result(
    const Function& before,
    const Function& after,
    const BuiltEquivQuery& q,
    const std::vector<uint64_t>& model,
    EquivResult& res) {

    auto model_vec_rv = [&](Type vt, const std::vector<BVNodeId>& lane_nodes) -> RuntimeValue {
        uint8_t bytes[32]{};
        uint32_t lanes = vt.vector_lanes();
        uint32_t ew = type_bv_width(vt.element_type());
        uint32_t eb = (ew >= 8) ? (ew / 8) : 4;
        for (uint32_t l = 0; l < lanes && l < lane_nodes.size() && (l + 1) * eb <= 32; ++l) {
            uint64_t lb = q.ctx.eval_concrete(lane_nodes[l], model);
            std::memcpy(bytes + l * eb, &lb, eb);
        }
        return (lanes * eb > 16) ? RuntimeValue::from_v256(vt, bytes)
                                 : RuntimeValue::from_v128(vt, bytes);
    };

    res.status = EquivStatus::Counterexample;
    res.counterexample.clear();
    for (size_t i = 0; i < before.param_count(); ++i) {
        Type pt = before.param_type(i);
        if (pt.is_vector()) {
            res.counterexample.push_back(model_vec_rv(pt, q.param_vec_vars[i]));
        } else {
            uint64_t bits = q.ctx.eval_concrete(q.param_vars[i], model);
            res.counterexample.push_back(model_bits_to_runtime_value(pt, bits));
        }
    }

    std::ostringstream diag;
    diag << "MIR equivalence counterexample in @" << before.name() << "(";
    for (size_t i = 0; i < res.counterexample.size(); ++i) {
        if (i > 0) diag << ", ";
        diag << to_string(res.counterexample[i]);
    }
    diag << "): ";
    if (!q.early_diag.empty()) {
        diag << q.early_diag;
    } else if (q.ctx.eval_concrete(q.guard_diff, model) != 0) {
        diag << "guard failure mismatch (before guard_failed="
             << q.ctx.eval_concrete(q.out_before.guard_failed, model)
             << ", after guard_failed="
             << q.ctx.eval_concrete(q.out_after.guard_failed, model) << ")";
    } else if (q.ctx.eval_concrete(q.deopt_diff, model) != 0) {
        diag << "deopt state_map/resume mismatch on triggered guard";
    } else if (q.ctx.eval_concrete(q.trap_diff, model) != 0) {
        diag << "trap mismatch (before trapped="
             << q.ctx.eval_concrete(q.out_before.trapped, model)
             << ", after trapped="
             << q.ctx.eval_concrete(q.out_after.trapped, model) << ")";
    } else if (q.ctx.eval_concrete(q.ret_diff, model) != 0) {
        RuntimeValue rv_b = before.return_type().is_vector()
            ? model_vec_rv(before.return_type(), q.out_before.ret_vec)
            : model_bits_to_runtime_value(before.return_type(),
                                          q.ctx.eval_concrete(q.out_before.ret_val, model));
        RuntimeValue rv_a = after.return_type().is_vector()
            ? model_vec_rv(after.return_type(), q.out_after.ret_vec)
            : model_bits_to_runtime_value(after.return_type(),
                                          q.ctx.eval_concrete(q.out_after.ret_val, model));
        diag << "return value mismatch (before=" << to_string(rv_b)
             << ", after=" << to_string(rv_a) << ")";
    } else {
        diag << "observable memory store mismatch";
    }
    res.diagnostic = diag.str();
}

struct ExpectedMirVc {
    std::string name;
    BVNodeId bad_cond = 0;
};

std::vector<ExpectedMirVc> build_expected_mir_equiv_vcs(BuiltEquivQuery& q) {
    std::vector<ExpectedMirVc> vcs;
    vcs.push_back({"mismatch", q.mismatch});
    const bool b_always_done = (q.ctx.nodes()[q.out_before.completed].op == BVOp::Const &&
                                q.ctx.nodes()[q.out_before.completed].imm == 1);
    const bool a_always_done = (q.ctx.nodes()[q.out_after.completed].op == BVOp::Const &&
                                q.ctx.nodes()[q.out_after.completed].imm == 1);
    if (!b_always_done || !a_always_done) {
        BVNodeId both_done = q.ctx.make_binary(BVOp::And, q.out_before.completed, q.out_after.completed, 1);
        BVNodeId truncated = q.ctx.make_unary(BVOp::Not, both_done, 1);
        vcs.push_back({"no_truncation", truncated});
    }
    return vcs;
}

ProofCertificateKind aggregate_vc_cert_kind(const std::vector<MirEquivVcRecord>& vcs) noexcept {
    ProofCertificateKind agg = ProofCertificateKind::None;
    for (const auto& vc : vcs) {
        if (vc.cert_kind == ProofCertificateKind::LratSatProof) {
            return ProofCertificateKind::LratSatProof;
        }
        if (vc.cert_kind == ProofCertificateKind::SimplexFarkasProof) {
            agg = ProofCertificateKind::SimplexFarkasProof;
        } else if (vc.cert_kind == ProofCertificateKind::ConstantFalse &&
                   agg == ProofCertificateKind::None) {
            agg = ProofCertificateKind::ConstantFalse;
        }
    }
    return agg;
}

bool fail_mir_cert(std::string* err_out, std::string msg) {
    if (err_out) *err_out = std::move(msg);
    return false;
}

} // namespace

EquivResult verify_mir_equivalence(
    const Function& before,
    const Function& after,
    const EquivOptions& opts) {

    EquivResult res;
    BuiltEquivQuery q = build_mir_equiv_query(before, after, opts);
    if (q.early_status != EquivStatus::ProvenEquivalent) {
        res.status = q.early_status;
        res.diagnostic = q.early_diag;
        return res;
    }

    const bool b_always_done = (q.ctx.nodes()[q.out_before.completed].op == BVOp::Const &&
                                q.ctx.nodes()[q.out_before.completed].imm == 1);
    const bool a_always_done = (q.ctx.nodes()[q.out_after.completed].op == BVOp::Const &&
                                q.ctx.nodes()[q.out_after.completed].imm == 1);
    if ((!b_always_done || !a_always_done) && !q.out_before.has_type_error && !q.out_after.has_type_error) {
        EquivResult loop_res = verify_mir_loop_equivalence(before, after, opts);
        if (loop_res.status == EquivStatus::ProvenEquivalent ||
            loop_res.status == EquivStatus::Counterexample) {
            return loop_res;
        }
    }

    SolveOutcome solved = solve_nonzero(q.ctx, q.mismatch, opts.max_sat_conflicts);
    if (solved.status == SolveOutcome::Unsat) {
        if (!b_always_done || !a_always_done) {
            BVNodeId both_done = q.ctx.make_binary(BVOp::And, q.out_before.completed, q.out_after.completed, 1);
            BVNodeId truncated = q.ctx.make_unary(BVOp::Not, both_done, 1);
            if (solve_nonzero(q.ctx, truncated, opts.max_sat_conflicts).status != SolveOutcome::Unsat) {
                res.status = EquivStatus::Unknown;
                res.diagnostic = "Symbolic execution truncated at loop_unroll_bound";
                return res;
            }
        }
        res.status = EquivStatus::ProvenEquivalent;
        return res;
    }
    if (solved.status == SolveOutcome::Unknown) {
        res.status = EquivStatus::Unknown;
        res.diagnostic = "Solver budget exhausted before proving equivalence";
        return res;
    }

    populate_counterexample_result(before, after, q, solved.model, res);
    return res;
}

CertifiedMirEquivResult verify_mir_equivalence_certified(
    const Function& before,
    const Function& after,
    const CertifiedMirEquivOptions& opts) {

    CertifiedMirEquivResult out;
    out.constructed_without_rewrites = opts.raw_no_rewrite;

    BuiltEquivQuery q = build_mir_equiv_query(
        before, after, opts.equiv_opts, opts.raw_no_rewrite, /*forbid_solver_rewrites=*/true);
    if (q.early_status != EquivStatus::ProvenEquivalent) {
        out.equiv.status = q.early_status;
        out.equiv.diagnostic = q.early_diag;
        return out;
    }
    if (q.out_before.has_type_error) {
        out.equiv.status = EquivStatus::Unsupported;
        out.equiv.diagnostic = "Input 'before' MIR has type/SSA error: " + q.out_before.error_msg;
        return out;
    }

    out.query_smt2_sha256 = sha256_string(
        q.ctx.export_smt2(q.mismatch, "MIR certified equivalence query for @" + std::string(before.name())));

    const std::vector<ExpectedMirVc> expected_vcs = build_expected_mir_equiv_vcs(q);

    CertifiedSolveOptions copt;
    copt.max_sat_conflicts = opts.equiv_opts.max_sat_conflicts;
    copt.require_checked_proof = true;
    copt.retain_sat_proof = opts.retain_sat_proof;
    copt.prefer_lrat_only = opts.prefer_lrat_only;

    for (size_t i = 0; i < expected_vcs.size(); ++i) {
        const ExpectedMirVc& vc = expected_vcs[i];
        CertifiedSolveOutcome solved = solve_nonzero_certified(q.ctx, vc.bad_cond, copt);
        out.used_theory_lowering = out.used_theory_lowering || solved.used_theory_lowering;

        if (i == 0 && solved.status == SolveOutcome::Sat) {
            populate_counterexample_result(before, after, q, solved.model, out.equiv);
            out.cert_kind = solved.cert_kind;
            out.independently_verified = solved.independently_verified;
            return out;
        }
        if (solved.status != SolveOutcome::Unsat || !solved.independently_verified) {
            out.equiv.status = EquivStatus::Unknown;
            out.equiv.diagnostic = (i == 0)
                ? (solved.diagnostic.empty()
                       ? "Solver budget exhausted or proof unverified for MIR equivalence mismatch VC"
                       : solved.diagnostic)
                : "Symbolic execution truncated at loop_unroll_bound (no_truncation VC not certified)";
            out.cert_kind = ProofCertificateKind::None;
            out.independently_verified = false;
            out.vcs.clear();
            return out;
        }

        MirEquivVcRecord rec;
        rec.vc_name = vc.name;
        rec.cert_kind = solved.cert_kind;
        rec.independently_verified = true;
        rec.proof_steps_checked = solved.proof_steps_checked;
        rec.proof_hints_checked = solved.proof_hints_checked;
        rec.vc_smt2_sha256 = sha256_string(q.ctx.export_smt2(vc.bad_cond));
        if (solved.cert_kind == ProofCertificateKind::LratSatProof) {
            rec.cnf_sha256 = compute_certified_vc_cnf_sha256(q.ctx, vc.bad_cond);
            if (opts.retain_sat_proof) {
                rec.sat_proof = canonicalize_sat_proof(solved.sat_proof);
            }
        }
        out.proof_steps_checked += rec.proof_steps_checked;
        out.proof_hints_checked += rec.proof_hints_checked;
        out.vcs.push_back(std::move(rec));
    }

    out.equiv.status = EquivStatus::ProvenEquivalent;
    out.cert_kind = aggregate_vc_cert_kind(out.vcs);
    out.independently_verified = !out.vcs.empty();
    return out;
}

bool verify_mir_equivalence_certificate(
    const Function& before,
    const Function& after,
    const CertifiedMirEquivResult& cert,
    const CertifiedMirEquivOptions& opts,
    std::string* err_out) {

    if (cert.equiv.status != EquivStatus::ProvenEquivalent || !cert.independently_verified) {
        return fail_mir_cert(err_out, "certificate does not claim a verified ProvenEquivalent verdict");
    }
    if (cert.constructed_without_rewrites != opts.raw_no_rewrite) {
        return fail_mir_cert(err_out, "certificate raw_no_rewrite flag does not match verification options");
    }

    BuiltEquivQuery q = build_mir_equiv_query(
        before, after, opts.equiv_opts, opts.raw_no_rewrite, /*forbid_solver_rewrites=*/true);
    if (q.early_status != EquivStatus::ProvenEquivalent) {
        return fail_mir_cert(err_out, "re-derived MIR equivalence query failed early: " + q.early_diag);
    }
    if (q.out_before.has_type_error || q.out_after.has_type_error) {
        return fail_mir_cert(err_out, "re-derived MIR equivalence query detected type/SSA error");
    }

    const Sha256Digest expected_query_sha = sha256_string(
        q.ctx.export_smt2(q.mismatch, "MIR certified equivalence query for @" + std::string(before.name())));
    if (cert.query_smt2_sha256 != expected_query_sha) {
        return fail_mir_cert(err_out, "certificate query_smt2_sha256 does not match (before, after, opts)");
    }

    const std::vector<ExpectedMirVc> expected_vcs = build_expected_mir_equiv_vcs(q);
    if (cert.vcs.size() != expected_vcs.size()) {
        return fail_mir_cert(err_out, "certificate VC count mismatch");
    }

    uint64_t total_steps = 0;
    uint64_t total_hints = 0;
    bool expected_theory_lowering = false;
    for (size_t i = 0; i < expected_vcs.size(); ++i) {
        const ExpectedMirVc& vc = expected_vcs[i];
        const MirEquivVcRecord& rec = cert.vcs[i];
        expected_theory_lowering = expected_theory_lowering ||
                                   cone_has_arrays_or_uf(q.ctx, vc.bad_cond);
        if (!rec.independently_verified) {
            return fail_mir_cert(err_out, "VC '" + vc.name + "' is not marked independently_verified");
        }
        if (rec.vc_name != vc.name) {
            return fail_mir_cert(err_out, "VC name mismatch: expected '" + vc.name + "', got '" + rec.vc_name + "'");
        }
        const Sha256Digest expected_vc_smt2 = sha256_string(q.ctx.export_smt2(vc.bad_cond));
        if (rec.vc_smt2_sha256 != expected_vc_smt2) {
            return fail_mir_cert(err_out, "VC '" + vc.name + "' SMT-LIB2 SHA-256 mismatch");
        }

        if (rec.cert_kind == ProofCertificateKind::ConstantFalse) {
            const BVNode& root = q.ctx.nodes()[vc.bad_cond];
            if (!(root.op == BVOp::Const && root.imm == 0)) {
                return fail_mir_cert(err_out, "VC '" + vc.name + "' claims ConstantFalse on non-constant VC");
            }
            if (rec.proof_steps_checked != 0 || rec.proof_hints_checked != 0) {
                return fail_mir_cert(err_out, "VC '" + vc.name + "' ConstantFalse has non-zero proof step counts");
            }
            if (rec.cnf_sha256 != Sha256Digest{} ||
                !rec.sat_proof.original_clauses.empty() ||
                !rec.sat_proof.assumption_clauses.empty() ||
                !rec.sat_proof.steps.empty()) {
                return fail_mir_cert(err_out, "VC '" + vc.name + "' ConstantFalse carries unexpected CNF/SAT proof payload");
            }
        } else if (rec.cert_kind == ProofCertificateKind::LratSatProof) {
            if (rec.sat_proof.original_clauses.empty()) {
                return fail_mir_cert(err_out, "VC '" + vc.name + "' LRAT certificate missing original clauses (retain_sat_proof required)");
            }
            if (!rec.sat_proof.assumption_clauses.empty()) {
                return fail_mir_cert(err_out, "VC '" + vc.name + "' LRAT certificate must not carry assumption clauses");
            }
            const Sha256Digest expected_cnf = compute_certified_vc_cnf_sha256(q.ctx, vc.bad_cond);
            if (rec.cnf_sha256 != expected_cnf) {
                return fail_mir_cert(err_out, "VC '" + vc.name + "' CNF SHA-256 does not match re-derived VC");
            }
            const SatProof canon = canonicalize_sat_proof(rec.sat_proof);
            const Sha256Digest actual_cnf = sha256_string(export_dimacs_cnf(canon));
            if (actual_cnf != expected_cnf) {
                return fail_mir_cert(err_out, "VC '" + vc.name + "' attached SatProof CNF does not match re-derived VC");
            }
            const SatProofCheckResult lrat = verify_lrat_proof(rec.sat_proof);
            if (!lrat.valid) {
                return fail_mir_cert(err_out, "VC '" + vc.name + "' LRAT proof failed verification: " + lrat.diagnostic);
            }
            if (rec.proof_steps_checked != lrat.steps_checked || rec.proof_hints_checked != lrat.hints_checked) {
                return fail_mir_cert(err_out, "VC '" + vc.name + "' proof step/hint counts do not match verified LRAT proof");
            }
            total_steps += lrat.steps_checked;
            total_hints += lrat.hints_checked;
        } else {
            return fail_mir_cert(err_out, "VC '" + vc.name + "' requires LratSatProof (prefer_lrat_only=true, retain_sat_proof=true) or genuine ConstantFalse for offline verification");
        }
    }

    if (cert.cert_kind != aggregate_vc_cert_kind(cert.vcs)) {
        return fail_mir_cert(err_out, "certificate aggregate cert_kind mismatch");
    }
    if (cert.used_theory_lowering != expected_theory_lowering) {
        return fail_mir_cert(err_out, "certificate used_theory_lowering flag mismatch");
    }
    if (cert.proof_steps_checked != total_steps || cert.proof_hints_checked != total_hints) {
        return fail_mir_cert(err_out, "certificate aggregate proof step/hint counts mismatch");
    }
    return true;
}

EquivResult verify_mir_module_equivalence(
    const Module& before,
    const Module& after,
    const EquivOptions& opts) {

    EquivResult overall;
    overall.status = EquivStatus::ProvenEquivalent;
    for (const Function* fn_before : before.functions()) {
        if (!fn_before || fn_before->blocks().empty()) continue;
        const Function* fn_after = after.get_function(fn_before->name());
        if (!fn_after || fn_after->blocks().empty()) continue;
        EquivResult r = verify_mir_equivalence(*fn_before, *fn_after, opts);
        if (r.status == EquivStatus::Counterexample) return r;
        if ((r.status == EquivStatus::Unknown || r.status == EquivStatus::Unsupported) &&
            overall.status == EquivStatus::ProvenEquivalent) {
            overall = r;
        }
    }
    return overall;
}

std::string export_mir_equivalence_smt2(
    const Function& before,
    const Function& after,
    const EquivOptions& opts) {

    BuiltEquivQuery q = build_mir_equiv_query(before, after, opts);
    if (q.early_status != EquivStatus::ProvenEquivalent && q.mismatch == 0) {
        return "; Unable to build SMT-LIB2 equivalence query: " + q.early_diag + "\n";
    }
    return q.ctx.export_smt2(q.mismatch, "MIR equivalence query for @" + std::string(before.name()));
}

} // namespace brass::verify
