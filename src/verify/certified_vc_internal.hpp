#pragma once

#include <brass/core/parallel_for.hpp>
#include <brass/verify/bv_solver.hpp>
#include <brass/verify/bv_theories.hpp>
#include <brass/verify/sat_proof.hpp>
#include <brass/verify/smt_equiv.hpp>
#include <brass/verify/verify_sha256.hpp>

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace brass::verify::certified_vc_detail {

inline ProofCertificateKind aggregate_vc_cert_kind(const std::vector<MirEquivVcRecord>& vcs) noexcept {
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

inline CertifiedSolveOptions make_certified_solve_opts(const CertifiedMirEquivOptions& opts) noexcept {
    CertifiedSolveOptions copt;
    copt.max_sat_conflicts = opts.equiv_opts.max_sat_conflicts;
    copt.require_checked_proof = true;
    copt.retain_sat_proof = opts.retain_sat_proof;
    copt.prefer_lrat_only = opts.prefer_lrat_only;
    return copt;
}

inline MirEquivVcRecord build_vc_record(
    const BVContext& ctx,
    std::string vc_name,
    BVNodeId bad_cond,
    const CertifiedSolveOutcome& solved,
    bool retain_sat_proof
) {
    MirEquivVcRecord rec;
    rec.vc_name = std::move(vc_name);
    rec.cert_kind = solved.cert_kind;
    rec.independently_verified = true;
    rec.proof_steps_checked = solved.proof_steps_checked;
    rec.proof_hints_checked = solved.proof_hints_checked;
    rec.vc_smt2_sha256 = sha256_string(ctx.export_smt2(bad_cond));
    if (solved.cert_kind == ProofCertificateKind::LratSatProof) {
        rec.cnf_sha256 = compute_certified_vc_cnf_sha256(ctx, bad_cond);
        if (retain_sat_proof) {
            rec.sat_proof = canonicalize_sat_proof(solved.sat_proof);
        }
    }
    return rec;
}

inline bool fail_cert(std::string* err_out, std::string msg) {
    if (err_out) *err_out = std::move(msg);
    return false;
}

inline bool verify_vc_record_zero_sat(
    const BVContext& ctx,
    const std::string& expected_name,
    BVNodeId bad_cond,
    const MirEquivVcRecord& rec,
    uint64_t& total_steps,
    uint64_t& total_hints,
    bool& expected_theory_lowering,
    std::string* err_out
) {
    expected_theory_lowering = expected_theory_lowering || cone_has_arrays_or_uf(ctx, bad_cond);
    if (!rec.independently_verified) {
        return fail_cert(err_out, "VC '" + expected_name + "' is not marked independently_verified");
    }
    if (rec.vc_name != expected_name) {
        return fail_cert(err_out, "VC name mismatch: expected '" + expected_name + "', got '" + rec.vc_name + "'");
    }
    const Sha256Digest expected_vc_smt2 = sha256_string(ctx.export_smt2(bad_cond));
    if (rec.vc_smt2_sha256 != expected_vc_smt2) {
        return fail_cert(err_out, "VC '" + expected_name + "' SMT-LIB2 SHA-256 mismatch");
    }

    if (rec.cert_kind == ProofCertificateKind::ConstantFalse) {
        const BVNode& root = ctx.nodes()[bad_cond];
        if (!(root.op == BVOp::Const && root.imm == 0)) {
            return fail_cert(err_out, "VC '" + expected_name + "' claims ConstantFalse on non-constant VC");
        }
        if (rec.proof_steps_checked != 0 || rec.proof_hints_checked != 0) {
            return fail_cert(err_out, "VC '" + expected_name + "' ConstantFalse has non-zero proof step counts");
        }
        if (rec.cnf_sha256 != Sha256Digest{} ||
            rec.sat_proof.num_vars != 0 ||
            !rec.sat_proof.original_clauses.empty() ||
            !rec.sat_proof.assumption_clauses.empty() ||
            !rec.sat_proof.steps.empty()) {
            return fail_cert(err_out, "VC '" + expected_name + "' ConstantFalse carries unexpected CNF/SAT proof payload");
        }
        return true;
    }

    if (rec.cert_kind == ProofCertificateKind::LratSatProof) {
        if (rec.sat_proof.original_clauses.empty()) {
            return fail_cert(err_out, "VC '" + expected_name + "' LRAT certificate missing original clauses (retain_sat_proof required)");
        }
        if (!rec.sat_proof.assumption_clauses.empty()) {
            return fail_cert(err_out, "VC '" + expected_name + "' LRAT certificate must not carry assumption clauses");
        }
        const Sha256Digest expected_cnf = compute_certified_vc_cnf_sha256(ctx, bad_cond);
        if (rec.cnf_sha256 != expected_cnf) {
            return fail_cert(err_out, "VC '" + expected_name + "' CNF SHA-256 does not match re-derived VC");
        }
        // (DIMACS text has no clause ids, so the proof is hashed as it is.)
        const Sha256Digest actual_cnf = sha256_string(export_dimacs_cnf(rec.sat_proof));
        if (actual_cnf != expected_cnf) {
            return fail_cert(err_out, "VC '" + expected_name + "' attached SatProof CNF does not match re-derived VC");
        }
        const SatProofCheckResult lrat = verify_lrat_proof(rec.sat_proof);
        if (!lrat.valid) {
            return fail_cert(err_out, "VC '" + expected_name + "' LRAT proof failed verification: " + lrat.diagnostic);
        }
        if (rec.proof_steps_checked != lrat.steps_checked || rec.proof_hints_checked != lrat.hints_checked) {
            return fail_cert(err_out, "VC '" + expected_name + "' proof step/hint counts do not match verified LRAT proof");
        }
        total_steps += lrat.steps_checked;
        total_hints += lrat.hints_checked;
        return true;
    }

    return fail_cert(err_out, "VC '" + expected_name +
                              "' requires LratSatProof (prefer_lrat_only=true, retain_sat_proof=true) or genuine ConstantFalse for offline verification");
}

inline bool verify_single_vc_result_zero_sat(
    const BVContext& ctx,
    BVNodeId bad_cond,
    const std::string& vc_name,
    const std::string& query_comment,
    const CertifiedMirEquivResult& cert,
    const CertifiedMirEquivOptions& opts,
    std::string* err_out
) {
    if (cert.equiv.status != EquivStatus::ProvenEquivalent || !cert.independently_verified) {
        return fail_cert(err_out, "certificate does not claim a verified ProvenEquivalent verdict");
    }
    if (cert.constructed_without_rewrites != opts.raw_no_rewrite) {
        return fail_cert(err_out, "certificate raw_no_rewrite flag mismatch");
    }
    const Sha256Digest expected_q = sha256_string(ctx.export_smt2(bad_cond, query_comment));
    if (cert.query_smt2_sha256 != expected_q) {
        return fail_cert(err_out, vc_name + " query_smt2_sha256 mismatch");
    }
    if (cert.vcs.size() != 1u) {
        return fail_cert(err_out, vc_name + " certificate VC count mismatch");
    }
    uint64_t total_steps = 0, total_hints = 0;
    bool expected_theory = false;
    if (!verify_vc_record_zero_sat(ctx, vc_name, bad_cond, cert.vcs[0],
                                   total_steps, total_hints, expected_theory, err_out)) {
        return false;
    }
    if (cert.cert_kind != aggregate_vc_cert_kind(cert.vcs) ||
        cert.used_theory_lowering != expected_theory ||
        cert.proof_steps_checked != total_steps || cert.proof_hints_checked != total_hints) {
        return fail_cert(err_out, vc_name + " certificate aggregate metadata mismatch");
    }
    return true;
}

template <typename FormatCexFn>
inline CertifiedMirEquivResult solve_single_vc_certified_result(
    const BVContext& ctx,
    BVNodeId bad_cond,
    std::string vc_name,
    const std::string& query_comment,
    const CertifiedMirEquivOptions& opts,
    FormatCexFn&& format_cex
) {
    CertifiedMirEquivResult out;
    out.constructed_without_rewrites = opts.raw_no_rewrite;
    out.query_smt2_sha256 = sha256_string(ctx.export_smt2(bad_cond, query_comment));
    CertifiedSolveOutcome solved = solve_nonzero_certified(ctx, bad_cond, make_certified_solve_opts(opts));
    out.used_theory_lowering = solved.used_theory_lowering;
    if (solved.status == SolveOutcome::Sat) {
        out.equiv = {EquivStatus::Counterexample, {}, format_cex(solved.model)};
        out.cert_kind = solved.cert_kind;
        out.independently_verified = solved.independently_verified;
        return out;
    }
    if (solved.status != SolveOutcome::Unsat || !solved.independently_verified) {
        out.equiv = {EquivStatus::Unknown, {},
                     solved.diagnostic.empty() ? (vc_name + " proof unverified") : solved.diagnostic};
        return out;
    }
    MirEquivVcRecord rec = build_vc_record(ctx, std::move(vc_name), bad_cond, solved, opts.retain_sat_proof);
    out.proof_steps_checked = rec.proof_steps_checked;
    out.proof_hints_checked = rec.proof_hints_checked;
    out.cert_kind = rec.cert_kind;
    out.vcs.push_back(std::move(rec));
    out.equiv.status = EquivStatus::ProvenEquivalent;
    out.independently_verified = true;
    return out;
}

struct ExpectedVcItem {
    std::string name;
    BVNodeId bad_cond = 0;
    bool is_counterexample_vc = false;
};

// Runs body(context, i) for each of `count` queries of `ctx`, a longer list on
// several threads. (A context has a scratch cone its const functions write, so
// a thread has a copy of the context to itself; node ids are the same in it.)
template <typename Body>
inline void for_each_vc(const BVContext& ctx, size_t count, Body&& body) {
    const size_t threads = count < 4 ? 1 : resolve_thread_count(0);
    std::vector<size_t> order(count);
    for (size_t i = 0; i < count; ++i) order[i] = i;
    parallel_for_each(order, threads, [&](size_t i) {
        if (threads == 1) {
            body(ctx, i);
        } else {
            const BVContext own = ctx;
            body(own, i);
        }
    });
}

inline Sha256Digest compute_vc_list_smt2_sha256(
    const BVContext& ctx,
    const std::vector<ExpectedVcItem>& vcs,
    const std::string& header_comment
) {
    Sha256 h;
    h.update("BRASS-CERT-VC-LIST-V1");
    h.update_u64_le(header_comment.size());
    h.update(header_comment);
    h.update_u64_le(vcs.size());
    for (const auto& vc : vcs) {
        h.update_u64_le(vc.name.size());
        h.update(vc.name);
        const Sha256Digest d = sha256_string(ctx.export_smt2(vc.bad_cond));
        h.update(d.bytes);
    }
    return h.finish();
}

inline bool verify_vc_list_result_zero_sat(
    const BVContext& ctx,
    const std::vector<ExpectedVcItem>& expected_vcs,
    const std::string& query_comment,
    const CertifiedMirEquivResult& cert,
    const CertifiedMirEquivOptions& opts,
    std::string* err_out
) {
    if (cert.equiv.status != EquivStatus::ProvenEquivalent || !cert.independently_verified) {
        return fail_cert(err_out, "certificate does not claim a verified ProvenEquivalent verdict");
    }
    if (cert.constructed_without_rewrites != opts.raw_no_rewrite) {
        return fail_cert(err_out, "certificate raw_no_rewrite flag mismatch");
    }
    const Sha256Digest expected_q = compute_vc_list_smt2_sha256(ctx, expected_vcs, query_comment);
    if (cert.query_smt2_sha256 != expected_q) {
        return fail_cert(err_out, "certificate query_smt2_sha256 mismatch");
    }
    if (cert.vcs.size() != expected_vcs.size()) {
        return fail_cert(err_out, "certificate VC count mismatch");
    }
    struct Checked {
        bool ok = false;
        bool theory = false;
        uint64_t steps = 0;
        uint64_t hints = 0;
        std::string error;
    };
    std::vector<Checked> checked(expected_vcs.size());
    for_each_vc(ctx, expected_vcs.size(), [&](const BVContext& own, size_t i) {
        Checked& c = checked[i];
        c.ok = verify_vc_record_zero_sat(own, expected_vcs[i].name, expected_vcs[i].bad_cond, cert.vcs[i],
                                         c.steps, c.hints, c.theory, &c.error);
    });
    uint64_t total_steps = 0, total_hints = 0;
    bool expected_theory = false;
    for (Checked& c : checked) {
        if (!c.ok) return fail_cert(err_out, std::move(c.error));
        total_steps += c.steps;
        total_hints += c.hints;
        expected_theory = expected_theory || c.theory;
    }
    if (cert.cert_kind != aggregate_vc_cert_kind(cert.vcs) ||
        cert.used_theory_lowering != expected_theory ||
        cert.proof_steps_checked != total_steps || cert.proof_hints_checked != total_hints) {
        return fail_cert(err_out, "certificate aggregate metadata mismatch");
    }
    return true;
}

template <typename FormatCexFn>
inline CertifiedMirEquivResult solve_vc_list_certified_result(
    const BVContext& ctx,
    const std::vector<ExpectedVcItem>& expected_vcs,
    const std::string& query_comment,
    const CertifiedMirEquivOptions& opts,
    FormatCexFn&& format_cex
) {
    CertifiedMirEquivResult out;
    out.constructed_without_rewrites = opts.raw_no_rewrite;
    out.query_smt2_sha256 = compute_vc_list_smt2_sha256(ctx, expected_vcs, query_comment);
    const CertifiedSolveOptions copt = make_certified_solve_opts(opts);
    // Every query is solved, up to the first that is not proved: what is
    // reported is the same whatever order they end in.
    struct Solved {
        CertifiedSolveOutcome outcome;
        MirEquivVcRecord record;
    };
    std::vector<Solved> all(expected_vcs.size());
    std::atomic<size_t> first_unproved{expected_vcs.size()};
    for_each_vc(ctx, expected_vcs.size(), [&](const BVContext& own, size_t i) {
        if (i > first_unproved.load()) return;
        const auto& vc = expected_vcs[i];
        CertifiedSolveOutcome& solved = all[i].outcome;
        solved = solve_nonzero_certified(own, vc.bad_cond, copt);
        if (solved.status == SolveOutcome::Unsat && solved.independently_verified) {
            all[i].record = build_vc_record(own, vc.name, vc.bad_cond, solved, opts.retain_sat_proof);
            solved.sat_proof = SatProof{};
            return;
        }
        size_t known = first_unproved.load();
        while (i < known && !first_unproved.compare_exchange_weak(known, i)) {}
    });
    for (size_t i = 0; i < expected_vcs.size(); ++i) {
        const auto& vc = expected_vcs[i];
        const CertifiedSolveOutcome& solved = all[i].outcome;
        out.used_theory_lowering = out.used_theory_lowering || solved.used_theory_lowering;
        if ((i == 0 || vc.is_counterexample_vc) && solved.status == SolveOutcome::Sat) {
            out.equiv = {EquivStatus::Counterexample, {}, format_cex(solved.model)};
            out.cert_kind = solved.cert_kind;
            out.independently_verified = solved.independently_verified;
            return out;
        }
        if (solved.status != SolveOutcome::Unsat || !solved.independently_verified) {
            out.equiv = {EquivStatus::Unknown, {},
                         solved.diagnostic.empty() ? (vc.name + " proof unverified") : solved.diagnostic};
            out.vcs.clear();
            out.proof_steps_checked = 0;
            out.proof_hints_checked = 0;
            out.cert_kind = ProofCertificateKind::None;
            out.independently_verified = false;
            out.used_theory_lowering = false;
            out.query_smt2_sha256 = Sha256Digest{};
            return out;
        }
        MirEquivVcRecord& rec = all[i].record;
        out.proof_steps_checked += rec.proof_steps_checked;
        out.proof_hints_checked += rec.proof_hints_checked;
        out.vcs.push_back(std::move(rec));
    }
    out.cert_kind = aggregate_vc_cert_kind(out.vcs);
    out.equiv.status = EquivStatus::ProvenEquivalent;
    out.independently_verified = !out.vcs.empty();
    return out;
}

} // namespace brass::verify::certified_vc_detail
