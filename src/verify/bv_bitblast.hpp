#pragma once

#include "bv_cdcl_solver.hpp"
#include <brass/verify/bv_solver.hpp>
#include <vector>

namespace brass::verify {

struct BitBlaster {
    using Lit = CDCLSolver::Lit;

    const BVContext& ctx;
    CDCLSolver sat;
    std::vector<std::vector<Lit>> bits;
    std::vector<uint8_t> blasted;
    std::vector<BVInterval> local_iv;
    bool local_unsat = false;
    bool has_unsupported_op = false;

    struct UninterpFpApp {
        std::vector<Lit> a_bits;
        std::vector<Lit> b_bits;
        std::vector<Lit> out_bits;
    };
    std::unordered_map<uint64_t, std::vector<UninterpFpApp>> uninterp_fp_apps;

    struct ExactFpApp {
        BVOp op;
        BVNodeId a = 0;
        BVNodeId b = 0;
        std::vector<Lit> out_bits;
    };
    std::vector<ExactFpApp> exact_fp_apps;
    // For each pair of those linked by congruence, whether the operands they
    // do not share are equal: worth proving before anything built on them.
    std::vector<Lit> fp_operand_eqs;

    explicit BitBlaster(const BVContext& c);

    void sync_nodes();
    Lit bit_at(const std::vector<Lit>& v, size_t i) const noexcept {
        return (i < v.size()) ? v[i] : sat.false_lit();
    }

    // Extract conjunctive variable bounds from `cond` and propagate into `local_iv`
    // for unblasted nodes. Returns false only if interval contradiction proves Unsat.
    bool propagate_conjunct_bounds(BVNodeId cond);

    // Blast all unblasted nodes in the cone of `root`.
    void blast_cone(BVNodeId root);

    // Convenience: propagate conjunct bounds on `root` (when one-shot) and blast.
    void blast_all(BVNodeId root);

    std::vector<uint64_t> extract_model() const;
    std::vector<std::vector<uint64_t>> extract_wide_model() const;

    void add_adder(const std::vector<Lit>& a, const std::vector<Lit>& b,
                   Lit cin, std::vector<Lit>& sum,
                   Lit* cout_last = nullptr, Lit* cin_last = nullptr);
    void blast_cond_neg(const std::vector<Lit>& a, Lit cond, std::vector<Lit>& out);
    void blast_umul(const std::vector<Lit>& ba, const std::vector<Lit>& bb,
                    std::vector<Lit>& out, Lit* out_ovf = nullptr);
    void blast_udiv_urem(const std::vector<Lit>& ba, const std::vector<Lit>& bb,
                         std::vector<Lit>& quot, std::vector<Lit>& rem);
    Lit blast_ult(const std::vector<Lit>& a, const std::vector<Lit>& b);
    Lit blast_slt(const std::vector<Lit>& a, const std::vector<Lit>& b);
    Lit blast_eq(const std::vector<Lit>& a, const std::vector<Lit>& b);

private:
    void blast_node(size_t id);
};

} // namespace brass::verify
