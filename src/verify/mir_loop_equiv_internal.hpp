#pragma once

#include <brass/verify/smt_equiv.hpp>
#include "mir_sym_exec.hpp"

#include <string>
#include <unordered_set>
#include <vector>

namespace brass::verify::detail {

RuntimeValue bits_to_rv(Type t, uint64_t bits);

std::vector<const BasicBlock*> find_loop_headers_rpo(const Function& fn);

bool init_fn_sym_params(
    BVContext& ctx,
    const Function& fn,
    std::vector<BVNodeId>& param_vars,
    std::vector<std::vector<BVNodeId>>& param_vec_vars);

RuntimeValue extract_model_param(
    const BVContext& ctx,
    const Function& fn,
    size_t i,
    const std::vector<BVNodeId>& param_vars,
    const std::vector<std::vector<BVNodeId>>& param_vec_vars,
    const std::vector<uint64_t>& model);

BVNodeId compare_captured_arg(
    BVContext& ctx,
    Type pt,
    BVNodeId scalar_b,
    BVNodeId scalar_a,
    const std::vector<BVNodeId>& vec_b,
    const std::vector<BVNodeId>& vec_a);

struct MergedCapture {
    BVNodeId cond = 0;
    std::vector<BVNodeId> args;
    std::vector<std::vector<BVNodeId>> vec_args;
    std::unordered_map<const Value*, BVNodeId> vals;
    SymVecMap vec_vals;
};

MergedCapture merge_captured_edges(
    BVContext& ctx,
    const BasicBlock* header,
    const std::vector<SymCapturedEdge>& edges);

MergedCapture merge_captured_edges_for_block(
    BVContext& ctx,
    const BasicBlock* header,
    const std::vector<SymCapturedEdge>& edges);

BVNodeId build_region_obs_diff(
    BVContext& ctx,
    BVNodeId domain_cond,
    InitMemEnv& mem_env,
    const SymExecOutput& out_b,
    const SymExecOutput& out_a,
    Type ret_type,
    const EquivOptions& opts,
    bool strict_alloca = false);

EquivResult validate_bounded_counterexample(
    const Function& before,
    const Function& after,
    const EquivOptions& opts);

EquivResult verify_mir_multi_loop_equivalence(
    const Function& before,
    const Function& after,
    const std::vector<const BasicBlock*>& hb,
    const std::vector<const BasicBlock*>& ha,
    const EquivOptions& opts,
    const CertifiedMirEquivOptions* cert_opts = nullptr,
    CertifiedMirEquivResult* cert_out = nullptr,
    const CertifiedMirEquivResult* verify_cert = nullptr,
    std::string* verify_err = nullptr);

// Shared helpers for coupled/unrolled/affine loop equivalence (mir_loop_equiv_affine.cpp)
bool is_const_zero(const BVContext& ctx, BVNodeId id);
bool is_const_one(const BVContext& ctx, BVNodeId id);
BVNodeId bv_and(BVContext& ctx, BVNodeId a, BVNodeId b);
BVNodeId bv_or(BVContext& ctx, BVNodeId a, BVNodeId b);

// `node` with `from` replaced by `to`.
BVNodeId substitute_node(BVContext& ctx, BVNodeId node, BVNodeId from, BVNodeId to,
                         std::unordered_map<BVNodeId, BVNodeId>& memo);

// Tautologically sound UNSAT prover: splits Or / De-Morgan Not(And), slices
// disjoint-variable domain conjuncts, and applies 1-level value-ITE Shannon
// cofactoring when needed.
bool is_unsat_decomposed(BVContext& ctx, BVNodeId dom, BVNodeId bad, uint32_t max_conflicts);

struct StepProbe {
    bool supported = false;
    std::vector<BVNodeId> sym_args;
    std::vector<std::vector<BVNodeId>> sym_vec_args;
    MergedCapture self_next;
    SymExecOutput out;
};

StepProbe probe_single_step(
    BVContext& ctx,
    const Function& fn,
    const BasicBlock* hdr,
    const std::vector<BVNodeId>& param_vars,
    const std::vector<std::vector<BVNodeId>>& param_vec_vars,
    const MergedCapture& init_mc,
    const std::unordered_set<const BasicBlock*>& extra_captures,
    const EquivOptions& opts,
    const std::string& tag);

uint32_t detect_const_iv_step(
    BVContext& ctx,
    const BasicBlock* hdr,
    const StepProbe& sp,
    size_t idx,
    BVNodeId domain_cond,
    uint32_t max_conflicts);

struct AffineLink {
    bool valid = false;
    size_t iv_idx_a = 0;
    BVNodeId stride = UINT32_MAX;
    uint32_t width = 64;
};

AffineLink detect_affine_param(
    BVContext& ctx,
    const BasicBlock* hdr,
    const StepProbe& sp,
    const std::vector<BVNodeId>& param_vars,
    size_t iv_idx,
    uint32_t iv_step,
    size_t p_idx,
    BVNodeId domain_cond,
    uint32_t max_conflicts);

BVNodeId compute_affine_value(
    BVContext& ctx,
    BVNodeId init_p,
    BVNodeId sym_iv,
    BVNodeId init_iv,
    const AffineLink& link);

BVNodeId infer_iv_nonneg_invariant(
    BVContext& ctx,
    const BasicBlock* hdr,
    const MergedCapture& init_mc,
    const StepProbe& sp,
    size_t iv_idx,
    BVNodeId enter_cond,
    uint32_t max_conflicts);

EquivResult verify_single_header_affine_coupled(
    const Function& before,
    const Function& after,
    const BasicBlock* hb,
    const BasicBlock* ha,
    const EquivOptions& opts);

EquivResult verify_mir_coupled_loop_equivalence(
    const Function& before,
    const Function& after,
    const EquivOptions& opts);

// One loop against several that share its iterations out (mir_loop_equiv_cut.cpp).
EquivResult verify_mir_cut_point_simulation(
    const Function& before,
    const Function& after,
    const EquivOptions& opts);

} // namespace brass::verify::detail
