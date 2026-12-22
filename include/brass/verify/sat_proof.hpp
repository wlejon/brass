#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace brass::verify {

// ============================================================================
// Minimal, Standalone LRAT / RUP SAT Proof Representation & Checker
//
// Deliberately independent of CDCLSolver internals so the proof checker forms
// a tiny, auditable Trusted Computing Base (TCB) for UNSAT verdicts.
//
// Literal convention (standard DIMACS):
//   - Variables are 1-indexed integers in [1, num_vars] (num_vars <= INT32_MAX).
//   - Positive literal: +v; negative literal: -v; 0 and INT32_MIN are invalid.
//   - Clause IDs are strictly positive integers (>= 1).
// ============================================================================

struct SatClause {
    uint64_t id = 0;
    std::vector<int32_t> lits;
};

struct SatProofStep {
    enum class Kind : uint8_t {
        Add = 0,
        Delete = 1
    };

    Kind kind = Kind::Add;
    uint64_t id = 0;                 // New clause ID for Add (unused for Delete)
    std::vector<int32_t> lits;       // Derived clause literals for Add (empty = empty clause)
    std::vector<uint64_t> hints;     // LRAT antecedent clause IDs (Add) or deleted IDs (Delete)
};

struct SatProof {
    uint32_t num_vars = 0;
    std::vector<SatClause> original_clauses;
    // Optional unit assumption clauses (for solve_assuming proofs). Each must
    // contain a single literal and carry a unique clause ID.
    std::vector<SatClause> assumption_clauses;
    std::vector<SatProofStep> steps;

    bool empty() const noexcept {
        return original_clauses.empty() && assumption_clauses.empty() && steps.empty();
    }
};

struct SatProofCheckResult {
    bool valid = false;
    uint64_t steps_checked = 0;
    uint64_t hints_checked = 0;
    uint64_t failing_step_index = 0;
    uint64_t failing_clause_id = 0;
    std::string diagnostic;
};

/// Independently verify an LRAT proof in linear time over the hint chains.
/// Every Add step must be strictly justified by Reverse Unit Propagation along
/// its listed hint clause IDs in exact order, ending in a conflict on the last
/// hint, and the proof must derive the empty clause.
SatProofCheckResult verify_lrat_proof(const SatProof& proof);

/// Independently verify a proof via hintless Reverse Unit Propagation (RUP)
/// search (ignores Add step hints; useful for cross-checking or DRAT proofs).
SatProofCheckResult verify_rup_proof(const SatProof& proof);

/// Renumber clause IDs into canonical DIMACS/LRAT sequential order:
///   original_clauses:   1 .. O
///   assumption_clauses: O+1 .. O+A
///   Add steps:          O+A+1, O+A+2, ...
/// Rewrites all Add IDs, Add hints, and Delete hints consistently so the
/// exported DIMACS CNF and LRAT files match standard external checkers
/// (lrat-check, cake_lpr).
SatProof canonicalize_sat_proof(const SatProof& proof);

/// Export original (+ assumption) clauses in standard DIMACS CNF format.
std::string export_dimacs_cnf(const SatProof& proof);

/// Export canonicalized proof steps in standard LRAT text format (checkable
/// against export_dimacs_cnf() by lrat-check / cake_lpr).
std::string export_lrat(const SatProof& proof);

/// Export proof steps in standard DRAT text format (checkable by drat-trim).
std::string export_drat(const SatProof& proof);

/// Compute a deterministic 128-bit digest over a SatProof (variables, original
/// clauses, assumption clauses, and all proof steps).
std::pair<uint64_t, uint64_t> hash_sat_proof(const SatProof& proof) noexcept;

} // namespace brass::verify
