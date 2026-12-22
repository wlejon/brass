#include "bv_cdcl_solver.hpp"
#include <algorithm>
#include <unordered_map>

namespace brass::verify {

namespace {

void push_unique_u64(std::vector<uint64_t>& vec, uint64_t v) {
    if (v == 0) return;
    if (std::find(vec.begin(), vec.end(), v) == vec.end()) {
        vec.push_back(v);
    }
}

} // namespace

bool CDCLSolver::enable_proof_recording() {
    if (record_proof_) return true;
    // Proof recording must begin before any clauses or level-0 assignments
    // beyond var 0 = FALSE are added.
    if (!ok_ || !clauses_.empty() || trail_.size() > 1u || !trail_lim_.empty()) {
        return false;
    }
    record_proof_ = true;
    init_proof_root();
    return true;
}

void CDCLSolver::init_proof_root() {
    proof_ = SatProof{};
    proof_has_empty_ = false;
    last_core_direct_contradiction_ = false;
    last_core_proof_id_ = 0;
    next_proof_id_ = 1;
    root_unit_proof_id_.assign(assigns_.size(), 0);

    // Original clause 1 asserts that var 0 is FALSE (true_lit() is TRUE).
    const uint64_t root_id = next_proof_id_++;
    proof_.original_clauses.push_back(SatClause{root_id, {to_dimacs_lit(true_lit())}});
    root_unit_proof_id_[0] = root_id;
}

uint64_t CDCLSolver::emit_proof_add(std::span<const Lit> lits, std::vector<uint64_t> hints) {
    const uint64_t pid = next_proof_id_++;
    SatProofStep step;
    step.kind = SatProofStep::Kind::Add;
    step.id = pid;
    step.lits.reserve(lits.size());
    for (Lit l : lits) {
        step.lits.push_back(to_dimacs_lit(l));
    }
    step.hints = std::move(hints);
    proof_.steps.push_back(std::move(step));
    return pid;
}

void CDCLSolver::emit_proof_delete(std::vector<uint64_t> ids) {
    if (ids.empty()) return;
    SatProofStep step;
    step.kind = SatProofStep::Kind::Delete;
    step.id = 0;
    step.hints = std::move(ids);
    proof_.steps.push_back(std::move(step));
}

void CDCLSolver::record_level0_unit_proof(Lit unit_lit, uint32_t reason_cid) {
    if (!record_proof_ || proof_has_empty_) return;
    const ClauseHeader& hdr = clauses_[reason_cid];
    const Lit* c = arena_.data() + hdr.offset;
    std::vector<uint64_t> hints;
    hints.reserve(hdr.size);
    for (uint32_t k = 0; k < hdr.size; ++k) {
        if (c[k] == unit_lit) continue;
        push_unique_u64(hints, root_unit_proof_id_[var(c[k])]);
    }
    hints.push_back(hdr.proof_id);
    Lit arr[1] = {unit_lit};
    root_unit_proof_id_[var(unit_lit)] = emit_proof_add(std::span<const Lit>(arr, 1), std::move(hints));
}

void CDCLSolver::record_level0_conflict_proof(uint32_t confl_cid) {
    if (!record_proof_ || proof_has_empty_) return;
    const ClauseHeader& hdr = clauses_[confl_cid];
    const Lit* c = arena_.data() + hdr.offset;
    std::vector<uint64_t> hints;
    hints.reserve(static_cast<size_t>(hdr.size) + 1u);
    for (uint32_t k = 0; k < hdr.size; ++k) {
        push_unique_u64(hints, root_unit_proof_id_[var(c[k])]);
    }
    hints.push_back(hdr.proof_id);
    emit_proof_add(std::span<const Lit>{}, std::move(hints));
    proof_has_empty_ = true;
}

SatProof CDCLSolver::extract_proof() const {
    SatProof out = proof_;
    out.num_vars = static_cast<uint32_t>(assigns_.size());
    return out;
}

SatProof CDCLSolver::extract_assumption_proof(std::span<const Lit> assumptions) const {
    SatProof out = proof_;
    out.num_vars = static_cast<uint32_t>(assigns_.size());
    if (proof_has_empty_) {
        return out;
    }

    uint64_t next_id = next_proof_id_;
    std::unordered_map<Lit, uint64_t> assump_id;
    assump_id.reserve(assumptions.size());
    for (Lit a : assumptions) {
        if (assump_id.find(a) != assump_id.end()) continue;
        const uint64_t cid = next_id++;
        out.assumption_clauses.push_back(SatClause{cid, {to_dimacs_lit(a)}});
        assump_id.emplace(a, cid);
    }

    if (last_core_direct_contradiction_) {
        for (Lit a : assumptions) {
            auto it_neg = assump_id.find(neg(a));
            if (it_neg != assump_id.end()) {
                SatProofStep empty_step;
                empty_step.kind = SatProofStep::Kind::Add;
                empty_step.id = next_id++;
                empty_step.hints = {assump_id[a], it_neg->second};
                out.steps.push_back(std::move(empty_step));
                break;
            }
        }
        return out;
    }

    if (last_core_proof_id_ != 0) {
        SatProofStep empty_step;
        empty_step.kind = SatProofStep::Kind::Add;
        empty_step.id = next_id++;
        empty_step.hints.reserve(conflict_core_.size() + 1u);
        for (Lit a : conflict_core_) {
            auto it = assump_id.find(a);
            if (it != assump_id.end()) {
                push_unique_u64(empty_step.hints, it->second);
            }
        }
        empty_step.hints.push_back(last_core_proof_id_);
        out.steps.push_back(std::move(empty_step));
    }
    return out;
}

bool CDCLSolver::assert_derived_unit(Lit l, uint64_t derived_proof_id) {
    if (!ok_) return false;
    if (record_proof_ && derived_proof_id == 0) {
        // Refuse to record an unjustified unit literal into a proof trace.
        return true;
    }
    reset_to_root();
    int8_t v = value_lit(l);
    if (v == 1) return true;
    if (v == 0) {
        if (record_proof_ && !proof_has_empty_) {
            emit_proof_add(std::span<const Lit>{}, {root_unit_proof_id_[var(l)], derived_proof_id});
            proof_has_empty_ = true;
        }
        ok_ = false;
        return false;
    }
    if (record_proof_) {
        root_unit_proof_id_[var(l)] = derived_proof_id;
    }
    assign(l, kReasonDecision);
    uint32_t confl = propagate();
    if (confl != UINT32_MAX) {
        if (record_proof_) record_level0_conflict_proof(confl);
        ok_ = false;
        return false;
    }
    return true;
}

} // namespace brass::verify
