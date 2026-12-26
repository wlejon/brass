#include "bv_solver.hpp"
#include "bv_bitblast.hpp"
#include <brass/core/env.hpp>
#include <brass/verify/bv_icp_float.hpp>
#include <brass/verify/bv_simplex.hpp>
#include <brass/verify/bv_theories.hpp>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace brass::verify {

namespace {

std::atomic<int> g_verify_sat_proofs_state{-1}; // -1 = uninitialized, 0 = off, 1 = on
std::atomic<uint64_t> g_sat_proofs_verified{0};

bool init_verify_sat_proofs_env() noexcept {
    int cur = g_verify_sat_proofs_state.load(std::memory_order_relaxed);
    if (cur >= 0) return cur != 0;
    const auto env = brass::env_value("BRASS_VERIFY_SAT_PROOFS");
    const bool enabled = (env == "1" || env == "true" || env == "TRUE" || env == "yes");
    int expected = -1;
    g_verify_sat_proofs_state.compare_exchange_strong(
        expected, enabled ? 1 : 0, std::memory_order_relaxed);
    return g_verify_sat_proofs_state.load(std::memory_order_relaxed) != 0;
}

bool finalize_sat_proof(
    const CDCLSolver& sat,
    bool record_and_verify_proof,
    CertifiedSolveOutcome* cert_out
) {
    if (!record_and_verify_proof) return true;
    SatProof proof = sat.extract_proof();
    SatProofCheckResult chk = verify_lrat_proof(proof);
    if (!chk.valid) {
        if (strict_solver_check_enabled()) {
            std::fprintf(stderr,
                "[brass::verify] FATAL: CDCL LRAT proof verification failed at step %llu (clause %llu): %s\n",
                static_cast<unsigned long long>(chk.failing_step_index),
                static_cast<unsigned long long>(chk.failing_clause_id),
                chk.diagnostic.c_str());
            std::abort();
        }
        if (cert_out) {
            cert_out->status = SolveOutcome::Unknown;
            cert_out->independently_verified = false;
            cert_out->diagnostic = "LRAT proof verification failed: " + chk.diagnostic;
        }
        return false;
    }

    g_sat_proofs_verified.fetch_add(1, std::memory_order_relaxed);
    if (cert_out) {
        cert_out->status = SolveOutcome::Unsat;
        cert_out->cert_kind = ProofCertificateKind::LratSatProof;
        cert_out->independently_verified = true;
        cert_out->proof_steps_checked = chk.steps_checked;
        cert_out->proof_hints_checked = chk.hints_checked;
        cert_out->proof_hash = hash_sat_proof(proof);
        cert_out->sat_proof = std::move(proof);
    }
    return true;
}

struct EmittedVcCnf {
    bool root_unsat = false;
    bool used_bit_split = false;
    std::vector<CDCLSolver::Lit> diff_lits;
};

// Deterministic CNF emission shared between solve_bitblasted_cdcl and
// compute_certified_vc_cnf_sha256 so proof-carrying verifiers can re-derive
// the exact expected original_clauses without running SAT search.
EmittedVcCnf emit_vc_cnf_into_blaster(
    BitBlaster& blaster,
    BVNodeId bad_cond,
    bool add_bit_split_disjunction
) {
    EmittedVcCnf emitted;
    const auto& nodes = blaster.ctx.nodes();
    const auto& root = nodes[bad_cond];

    if (root.width == 1) {
        BVNodeId neq_eq_node = UINT32_MAX;
        std::vector<BVNodeId> dom_nodes;
        std::vector<BVNodeId> stack = {bad_cond};
        while (!stack.empty()) {
            BVNodeId u = stack.back();
            stack.pop_back();
            const BVNode& n = nodes[u];
            if (n.op == BVOp::And && n.width == 1) {
                stack.push_back(n.a);
                stack.push_back(n.b);
            } else if (neq_eq_node == UINT32_MAX && n.op == BVOp::Not && n.width == 1 &&
                       nodes[n.a].op == BVOp::Eq && nodes[nodes[n.a].a].width > 1) {
                neq_eq_node = n.a;
            } else {
                dom_nodes.push_back(u);
            }
        }
        if (neq_eq_node != UINT32_MAX) {
            emitted.used_bit_split = true;
            blaster.blast_cone(bad_cond);
            for (BVNodeId d : dom_nodes) {
                if (!blaster.sat.add_clause(blaster.bits[d][0])) {
                    emitted.root_unsat = true;
                    return emitted;
                }
            }
            const auto& ba = blaster.bits[nodes[neq_eq_node].a];
            const auto& bb = blaster.bits[nodes[neq_eq_node].b];
            const size_t bw = std::max(ba.size(), bb.size());
            emitted.diff_lits.reserve(bw);
            for (size_t bi = 0; bi < bw; ++bi) {
                emitted.diff_lits.push_back(
                    blaster.sat.mk_xor(blaster.bit_at(ba, bi), blaster.bit_at(bb, bi)));
            }
            if (add_bit_split_disjunction) {
                if (!blaster.sat.add_clause(emitted.diff_lits)) {
                    emitted.root_unsat = true;
                    return emitted;
                }
            }
            return emitted;
        }

        std::vector<BVNodeId> conjuncts;
        std::vector<BVNodeId> cstack = {bad_cond};
        while (!cstack.empty()) {
            BVNodeId u = cstack.back();
            cstack.pop_back();
            const BVNode& n = nodes[u];
            if (n.op == BVOp::And && n.width == 1) {
                cstack.push_back(n.a);
                cstack.push_back(n.b);
            } else {
                conjuncts.push_back(u);
            }
        }
        for (BVNodeId c : conjuncts) {
            blaster.blast_cone(c);
            if (!blaster.sat.add_clause(blaster.bits[c][0])) {
                emitted.root_unsat = true;
                return emitted;
            }
        }
        return emitted;
    }

    blaster.blast_cone(bad_cond);
    CDCLSolver::Lit root_lit = blaster.sat.false_lit();
    for (CDCLSolver::Lit b : blaster.bits[bad_cond]) {
        root_lit = blaster.sat.mk_or(root_lit, b);
    }
    if (!blaster.sat.add_clause(root_lit)) {
        emitted.root_unsat = true;
    }
    return emitted;
}

} // namespace

void set_verify_sat_proofs(bool enabled) noexcept {
    g_verify_sat_proofs_state.store(enabled ? 1 : 0, std::memory_order_relaxed);
}

bool verify_sat_proofs_enabled() noexcept {
    return init_verify_sat_proofs_env();
}

uint64_t sat_proofs_verified_count() noexcept {
    return g_sat_proofs_verified.load(std::memory_order_relaxed);
}

Sha256Digest compute_certified_vc_cnf_sha256(
    const BVContext& ctx,
    BVNodeId bad_cond,
    SatProof* out_cnf
) {
    if (bad_cond >= ctx.nodes().size()) {
        return Sha256Digest{};
    }
    if (cone_has_arrays_or_uf(ctx, bad_cond)) {
        BVContext lowered_ctx(ctx.is_raw_no_rewrite());
        BVNodeId lowered_root = 0;
        std::vector<uint32_t> orig_to_out;
        if (!eliminate_arrays_and_uf(ctx, bad_cond, lowered_ctx, lowered_root, orig_to_out)) {
            return Sha256Digest{};
        }
        return compute_certified_vc_cnf_sha256(lowered_ctx, lowered_root, out_cnf);
    }
    BitBlaster blaster(ctx);
    blaster.sat.enable_proof_recording();
    (void)emit_vc_cnf_into_blaster(blaster, bad_cond, /*add_bit_split_disjunction=*/true);
    SatProof cnf = blaster.sat.extract_proof();
    cnf.steps.clear();
    // (DIMACS text has no clause ids, so it is the same before they are renumbered.)
    const Sha256Digest digest = sha256_string(export_dimacs_cnf(cnf));
    if (out_cnf) *out_cnf = canonicalize_sat_proof(cnf);
    return digest;
}

SolveOutcome solve_bitblasted_cdcl(
    const BVContext& ctx,
    BVNodeId bad_cond,
    uint32_t max_sat_conflicts,
    bool record_and_verify_proof,
    bool allow_bound_narrowing,
    bool allow_fp_icp_fallback,
    CertifiedSolveOutcome* cert_out
) {
    SolveOutcome out;
    const auto& nodes = ctx.nodes();
    const auto& root = nodes[bad_cond];

    BitBlaster blaster(ctx);
    if (record_and_verify_proof) {
        if (!blaster.sat.enable_proof_recording()) {
            out.status = SolveOutcome::Unknown;
            return out;
        }
    }
    if (allow_bound_narrowing) {
        if (!blaster.propagate_conjunct_bounds(bad_cond)) {
            out.status = SolveOutcome::Unsat;
            return out;
        }
    }

    auto accept_unsat = [&]() -> SolveOutcome {
        if (!finalize_sat_proof(blaster.sat, record_and_verify_proof, cert_out)) {
            out.status = SolveOutcome::Unknown;
            return out;
        }
        out.status = SolveOutcome::Unsat;
        return out;
    };

    enum class SatVerifyStatus : uint8_t { VerifiedSat, Mismatch, UnverifiableWide };
    auto try_accept_sat = [&]() -> SatVerifyStatus {
        std::vector<uint64_t> model = blaster.extract_model();
        uint64_t root_val = 0;
        bool root_nonzero = false;
        if (!ctx.eval_concrete_wide(bad_cond, blaster.extract_wide_model(), root_val, &root_nonzero)) {
            return SatVerifyStatus::UnverifiableWide;
        }
        if (root_nonzero) {
            out.status = SolveOutcome::Sat;
            out.model = std::move(model);
            if (cert_out) {
                cert_out->status = SolveOutcome::Sat;
                cert_out->model = out.model;
                cert_out->cert_kind = ProofCertificateKind::SatModelVerified;
                cert_out->independently_verified = true;
            }
            return SatVerifyStatus::VerifiedSat;
        }
        return SatVerifyStatus::Mismatch;
    };

    EmittedVcCnf emitted = emit_vc_cnf_into_blaster(
        blaster, bad_cond, /*add_bit_split_disjunction=*/record_and_verify_proof);
    if (emitted.root_unsat) {
        return accept_unsat();
    }

    // The operands of paired floating-point operations first, each within a
    // small part of the budget: once two are known equal, so are the results.
    for (CDCLSolver::Lit eq : blaster.fp_operand_eqs) {
        const uint32_t part = std::min(max_sat_conflicts / 8u, 4000u);
        if (part == 0) break;
        const SolveOutcome::Status est = blaster.sat.solve_assuming(CDCLSolver::neg(eq), part);
        max_sat_conflicts -= std::min(blaster.sat.last_conflicts(), max_sat_conflicts);
        if (est != SolveOutcome::Unsat) continue;
        if (!blaster.sat.is_ok()) return accept_unsat();
        if (record_and_verify_proof) {
            const uint64_t core_pid = blaster.sat.last_core_proof_id();
            if (core_pid != 0 && !blaster.sat.assert_derived_unit(eq, core_pid)) return accept_unsat();
        } else if (!blaster.sat.add_clause(eq)) {
            return accept_unsat();
        }
    }

    if (emitted.used_bit_split) {
        bool all_bits_unsat = true;
        uint32_t rem_conflicts = max_sat_conflicts;
        const size_t bw = emitted.diff_lits.size();
        for (size_t bi = 0; bi < bw; ++bi) {
            CDCLSolver::Lit diff_i = emitted.diff_lits[bi];
            SolveOutcome::Status bst = blaster.sat.solve_assuming(diff_i, rem_conflicts);
            uint32_t used = blaster.sat.last_conflicts();
            rem_conflicts = (used >= rem_conflicts) ? 0u : (rem_conflicts - used);
            if (bst == SolveOutcome::Sat) {
                const SatVerifyStatus sv = try_accept_sat();
                if (sv == SatVerifyStatus::VerifiedSat) {
                    return out;
                }
                if (sv == SatVerifyStatus::UnverifiableWide) {
                    out.status = SolveOutcome::Unknown;
                    return out;
                }
                all_bits_unsat = false;
                break;
            }
            if (bst == SolveOutcome::Unsat) {
                if (!blaster.sat.is_ok()) {
                    return accept_unsat();
                }
                if (record_and_verify_proof) {
                    const uint64_t core_pid = blaster.sat.last_core_proof_id();
                    if (core_pid == 0) {
                        all_bits_unsat = false;
                        break;
                    }
                    if (!blaster.sat.assert_derived_unit(CDCLSolver::neg(diff_i), core_pid)) {
                        return accept_unsat();
                    }
                } else {
                    if (!blaster.sat.add_clause(CDCLSolver::neg(diff_i))) {
                        out.status = SolveOutcome::Unsat;
                        return out;
                    }
                }
            } else {
                all_bits_unsat = false;
                break;
            }
            if (rem_conflicts == 0 && bi + 1 < bw) {
                all_bits_unsat = false;
                break;
            }
        }
        if (all_bits_unsat) {
            return accept_unsat();
        }
        if (record_and_verify_proof) {
            // In proof-recording mode, the disjunction (OR_i diff_i) is already asserted
            // as an original clause; run a direct solve without appending duplicate clauses.
            if (rem_conflicts == 0) {
                out.status = SolveOutcome::Unknown;
                return out;
            }
            max_sat_conflicts = rem_conflicts;
        } else {
            if (rem_conflicts == 0) {
                out.status = SolveOutcome::Unknown;
                return out;
            }
            // Non-proof mode did not assert (OR_i diff_i); fall through to conjunct assertion.
            if (root.width == 1) {
                std::vector<BVNodeId> conjuncts, stack = {bad_cond};
                while (!stack.empty()) {
                    BVNodeId u = stack.back();
                    stack.pop_back();
                    const BVNode& n = nodes[u];
                    if (n.op == BVOp::And && n.width == 1) {
                        stack.push_back(n.a);
                        stack.push_back(n.b);
                    } else {
                        conjuncts.push_back(u);
                    }
                }
                for (BVNodeId c : conjuncts) {
                    blaster.blast_cone(c);
                    if (!blaster.sat.add_clause(blaster.bits[c][0])) {
                        return accept_unsat();
                    }
                }
            }
        }
    }

    SolveOutcome::Status st = blaster.sat.solve(max_sat_conflicts);
    if (st == SolveOutcome::Unsat) {
        return accept_unsat();
    }
    if (st == SolveOutcome::Sat) {
        const SatVerifyStatus sv = try_accept_sat();
        if (sv == SatVerifyStatus::VerifiedSat) {
            return out;
        }
        if (sv == SatVerifyStatus::UnverifiableWide) {
            out.status = SolveOutcome::Unknown;
            return out;
        }
        if (!blaster.has_unsupported_op) {
            if (strict_solver_check_enabled()) {
                assert(false && "BVSolver soundness bug: SAT model from bit-blaster failed concrete evaluation");
                std::abort();
            }
            static std::atomic<bool> s_logged_mismatch{false};
            if (!s_logged_mismatch.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                    "[brass::verify] warning: BVSolver bit-blaster SAT model failed concrete evaluation; "
                    "falling back to SolveOutcome::Unknown\n");
            }
        }
        if (allow_fp_icp_fallback && blaster.has_unsupported_op) {
            FloatIcpOptions fopts;
            fopts.allow_special_values = true;
            SolveOutcome fp_out = solve_fp_icp_unchecked(ctx, bad_cond, fopts);
            if (fp_out.status != SolveOutcome::Unknown) return fp_out;
        }
        out.status = SolveOutcome::Unknown;
        return out;
    }

    if (allow_fp_icp_fallback && blaster.has_unsupported_op) {
        FloatIcpOptions fopts;
        fopts.allow_special_values = true;
        SolveOutcome fp_out = solve_fp_icp_unchecked(ctx, bad_cond, fopts);
        if (fp_out.status != SolveOutcome::Unknown) return fp_out;
    }
    out.status = SolveOutcome::Unknown;
    return out;
}

CertifiedSolveOutcome solve_nonzero_certified(
    const BVContext& ctx,
    BVNodeId bad_cond,
    const CertifiedSolveOptions& opts
) {
    CertifiedSolveOutcome res;
    res.constructed_without_rewrites = ctx.is_raw_no_rewrite();
    const auto& nodes = ctx.nodes();
    if (bad_cond >= nodes.size()) {
        res.diagnostic = "bad_cond node index out of range";
        return res;
    }

    const BVNode& root = nodes[bad_cond];
    if (root.op == BVOp::Const) {
        if (root.imm == 0) {
            res.status = SolveOutcome::Unsat;
            res.cert_kind = ProofCertificateKind::ConstantFalse;
            res.independently_verified = true;
        } else {
            res.status = SolveOutcome::Sat;
            res.model.assign(ctx.vars().size(), 0);
            res.cert_kind = ProofCertificateKind::SatModelVerified;
            res.independently_verified = true;
        }
        return res;
    }

    if (!opts.require_checked_proof) {
        SolveOutcome fast = solve_nonzero(ctx, bad_cond, opts.max_sat_conflicts);
        res.status = fast.status;
        res.model = std::move(fast.model);
        if (res.status == SolveOutcome::Sat) {
            res.cert_kind = ProofCertificateKind::SatModelVerified;
            bool root_nz = false;
            res.independently_verified = !cone_has_arrays_or_uf(ctx, bad_cond) &&
                                         ctx.eval_concrete_nonzero_exact(bad_cond, res.model, root_nz) &&
                                         root_nz;
        } else if (res.status == SolveOutcome::Unsat) {
            res.cert_kind = ProofCertificateKind::HeuristicUnchecked;
            res.independently_verified = false;
        }
        return res;
    }

    // 1) Fast concrete search (self-certifying via exact concrete evaluation on pure BV).
    if (!cone_has_arrays_or_uf(ctx, bad_cond)) {
        std::vector<uint64_t> model;
        bool root_nz = false;
        if (try_concrete_search(ctx, bad_cond, model) &&
            ctx.eval_concrete_nonzero_exact(bad_cond, model, root_nz) && root_nz) {
            res.status = SolveOutcome::Sat;
            res.model = std::move(model);
            res.cert_kind = ProofCertificateKind::SatModelVerified;
            res.independently_verified = true;
            return res;
        }
    }

    // 2) Theory lowering for Arrays/UF: lower to pure BV, then run certified solve.
    if (cone_has_arrays_or_uf(ctx, bad_cond)) {
        BVContext lowered_ctx(ctx.is_raw_no_rewrite());
        BVNodeId lowered_root = 0;
        std::vector<uint32_t> orig_to_out;
        if (!eliminate_arrays_and_uf(ctx, bad_cond, lowered_ctx, lowered_root, orig_to_out)) {
            res.diagnostic = "array/UF elimination failed";
            return res;
        }
        CertifiedSolveOutcome sub = solve_nonzero_certified(lowered_ctx, lowered_root, opts);
        sub.constructed_without_rewrites = ctx.is_raw_no_rewrite();
        sub.used_theory_lowering = true;
        if (sub.status == SolveOutcome::Sat) {
            std::vector<uint64_t> mapped(ctx.vars().size(), 0);
            for (size_t vi = 0; vi < ctx.vars().size(); ++vi) {
                uint32_t ov = orig_to_out[vi];
                if (ov < sub.model.size()) mapped[vi] = sub.model[ov];
            }
            sub.model = std::move(mapped);
            // ctx.eval_concrete cannot replay Select/Store/UF directly on the original context.
            sub.cert_kind = ProofCertificateKind::HeuristicUnchecked;
            sub.independently_verified = false;
        }
        return sub;
    }

    // 3) Certified Dual-Simplex LIA (exact Farkas + B&B proof tree verification).
    if (!opts.prefer_lrat_only) {
        LiaProofCheckResult lia_chk;
        std::pair<uint64_t, uint64_t> lia_hash{0, 0};
        SolveOutcome simp = solve_linear_bv_simplex_certified(ctx, bad_cond, &lia_chk, &lia_hash);
        if (simp.status == SolveOutcome::Sat && ctx.eval_concrete(bad_cond, simp.model) != 0) {
            res.status = SolveOutcome::Sat;
            res.model = std::move(simp.model);
            res.cert_kind = ProofCertificateKind::SatModelVerified;
            res.independently_verified = true;
            return res;
        }
        if (simp.status == SolveOutcome::Unsat && lia_chk.valid) {
            res.status = SolveOutcome::Unsat;
            res.cert_kind = ProofCertificateKind::SimplexFarkasProof;
            res.independently_verified = true;
            res.proof_steps_checked = static_cast<uint64_t>(lia_chk.leaves_checked) + lia_chk.branches_checked;
            res.proof_hash = lia_hash;
            return res;
        }
    }

    // 4) Full exact bit-blasted CDCL with mandatory LRAT proof verification.
    if (opts.max_sat_conflicts == 0) {
        res.diagnostic = "conflict budget is 0 in certified mode";
        return res;
    }
    solve_bitblasted_cdcl(
        ctx, bad_cond, opts.max_sat_conflicts,
        /*record_and_verify_proof=*/true,
        /*allow_bound_narrowing=*/false,
        /*allow_fp_icp_fallback=*/false,
        &res);
    if (!opts.retain_sat_proof) {
        res.sat_proof = SatProof{};
    }
    return res;
}

} // namespace brass::verify
