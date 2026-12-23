#include <brass/verify/gpu_proof_receipt.hpp>
#include "gpu_proof_bundle_internal.hpp"
#include "gpu_mem_safety_internal.hpp"
#include <brass/mir/block.hpp>
#include <brass/mir/instruction.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/target/gpu_intrinsics.hpp>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <string>
#include <vector>

namespace brass::verify {

namespace {

enum class ExtractedVcKind : uint8_t {
    GlobalBounds = 0,
    SharedBounds = 1,
    Alignment = 2,
    Barrier = 3,
    Collective = 4,
    TraceComplete = 5,
    DomainGuard = 6,
};

struct ExtractedVc {
    std::string name;
    BVNodeId bad_cond = 0;
    ExtractedVcKind kind = ExtractedVcKind::GlobalBounds;
};

GpuProverOptions canonicalize_opts_from_contract(
    const GpuKernelContract& contract,
    const GpuProverOptions& opts
) {
    GpuProverOptions eff = opts;
    eff.stage = contract.stage;
    eff.local_size_x = std::max(1u, contract.local_size_x);
    eff.local_size_y = std::max(1u, contract.local_size_y);
    eff.local_size_z = std::max(1u, contract.local_size_z);
    eff.grid_size_x = std::max(1u, eff.grid_size_x);
    eff.grid_size_y = std::max(1u, eff.grid_size_y);
    eff.grid_size_z = std::max(1u, eff.grid_size_z);
    eff.subgroup_size = std::max(1u, eff.subgroup_size);
    eff.buffers = contract.buffers;
    eff.param_constraints = contract.param_constraints;
    eff.check_global_bounds = true;
    eff.enable_inductive_loops = false;
    return eff;
}

bool mir_has_barriers_or_collectives(const Function& mir_fn) {
    for (const BasicBlock* bb : mir_fn.blocks()) {
        for (const Instruction* inst : *bb) {
            if (inst->opcode() != Opcode::call) continue;
            const std::string_view sym = target::canonical_gpu_intrinsic(inst->symbol());
            if (sym == "bar.sync" || sym == "ptx_sync" ||
                sym == "ptx_bar_sync" || sym == "ptx_bar_sync_count" ||
                sym.starts_with("ptx_shfl_") || sym == "shfl_down_sync_f32") {
                return true;
            }
        }
    }
    return false;
}

BVNodeId build_gpu_domain_constraints(
    BVContext& ctx,
    const GpuSymEnv& env,
    const GpuProverOptions& eff
) {
    BVNodeId domain = env.coord_bounds;
    std::vector<BVNodeId> sym_div_guards;

    for (const auto& c : eff.param_constraints) {
        if (c.param_index >= env.param_vars.size()) continue;
        BVNodeId lhs = env.param_vars[c.param_index];
        BVNodeId lhs64 = gpu_coerce_width(ctx, lhs, 64, false);
        if (c.min_val > 0) {
            domain = bv_bin(ctx, BVOp::And, 1, domain,
                bv_bin(ctx, BVOp::Uge, 1, lhs64, bv_const(ctx, 64, c.min_val)));
        }
        if (c.max_val > 0) {
            domain = bv_bin(ctx, BVOp::And, 1, domain,
                bv_bin(ctx, BVOp::Ule, 1, lhs64, bv_const(ctx, 64, c.max_val)));
        }
        if (c.rhs_param_index != UINT32_MAX && c.rhs_param_index < env.param_vars.size()) {
            BVNodeId rhs64 = gpu_coerce_width(ctx, env.param_vars[c.rhs_param_index], 64, false);
            domain = bv_bin(ctx, BVOp::And, 1, domain, bv_bin(ctx, BVOp::Ule, 1, lhs64, rhs64));
        }
        if (c.divisor_param != UINT32_MAX && c.divisor_param < env.param_vars.size()) {
            BVNodeId rhs64 = gpu_coerce_width(ctx, env.param_vars[c.divisor_param], 64, false);
            domain = bv_bin(ctx, BVOp::And, 1, domain, bv_bin(ctx, BVOp::Ne, 1, rhs64, bv_const(ctx, 64, 0)));
            sym_div_guards.push_back(
                bv_bin(ctx, BVOp::Eq, 1, bv_bin(ctx, BVOp::URem, 64, lhs64, rhs64), bv_const(ctx, 64, 0)));
        }
        if (c.divisor_const > 1) {
            if (std::has_single_bit(c.divisor_const)) {
                domain = bv_bin(ctx, BVOp::And, 1, domain,
                    bv_bin(ctx, BVOp::Eq, 1,
                           bv_bin(ctx, BVOp::And, 64, lhs64, bv_const(ctx, 64, c.divisor_const - 1)),
                           bv_const(ctx, 64, 0)));
            } else {
                sym_div_guards.push_back(
                    bv_bin(ctx, BVOp::Eq, 1,
                           bv_bin(ctx, BVOp::URem, 64, lhs64, bv_const(ctx, 64, c.divisor_const)),
                           bv_const(ctx, 64, 0)));
            }
        }
    }

    for (const auto& bspec : eff.buffers) {
        std::vector<uint32_t> dims = collect_buffer_dim_params(bspec, env);
        uint32_t scale = std::max(1u, bspec.elem_scale);
        uint64_t off = std::min<uint64_t>(bspec.elem_offset, kMaxProverDim1D);
        uint64_t avail = kMaxProverDim1D - off;
        auto bound_dim = [&](uint32_t idx, uint64_t hi) {
            BVNodeId lvar64 = gpu_coerce_width(ctx, env.param_vars[idx], 64, false);
            domain = bv_bin(ctx, BVOp::And, 1, domain,
                bv_bin(ctx, BVOp::Ule, 1, lvar64, bv_const(ctx, 64, hi)));
        };
        if (dims.size() == 1) {
            bound_dim(dims[0], avail / scale);
        } else if (dims.size() == 2) {
            bound_dim(dims[0], kMaxProverDim2D);
            bound_dim(dims[1], std::min<uint64_t>(kMaxProverDim2D / scale, avail / (kMaxProverDim2D * scale)));
        } else if (dims.size() >= 3) {
            bound_dim(dims[0], kMaxProverDim3D);
            bound_dim(dims[1], kMaxProverDim3D);
            bound_dim(dims[2], std::min<uint64_t>(kMaxProverDim3D / scale,
                                                  avail / (kMaxProverDim3D * kMaxProverDim3D * scale)));
        }
    }

    for (BVNodeId dg : sym_div_guards) {
        domain = bv_bin(ctx, BVOp::And, 1, domain, dg);
    }
    return domain;
}

bool is_const_one(const BVContext& ctx, BVNodeId id) noexcept {
    return id < ctx.nodes().size() && ctx.nodes()[id].op == BVOp::Const && ctx.nodes()[id].imm == 1;
}

bool extract_gpu_mir_memory_vcs(
    BVContext& ctx,
    const Function& mir_fn,
    const GpuProverOptions& eff,
    std::vector<ExtractedVc>& out_vcs,
    std::string& err_out
) {
    GpuSymEnv env;
    uint32_t fixed_ntid[3] = {eff.local_size_x, eff.local_size_y, eff.local_size_z};
    uint32_t max_cta[3] = {eff.grid_size_x, eff.grid_size_y, eff.grid_size_z};
    init_gpu_sym_env(ctx, env, mir_fn.param_types(), "", fixed_ntid, fixed_ntid, max_cta);
    env.stage = eff.stage;
    env.abstract_uf = true;
    env.inductive_loops = false;
    env.forbid_solver_rewrites = true;

    EquivOptions eq_opts;
    eq_opts.loop_unroll_bound = eff.loop_unroll_bound;
    eq_opts.max_paths = eff.max_paths;
    eq_opts.max_sat_conflicts = eff.max_sat_conflicts;
    eq_opts.max_term_nodes = eff.max_term_nodes;

    GpuExecTrace trace = execute_gpu_mir(ctx, mir_fn, env, eq_opts);
    if (!trace.supported) {
        err_out = trace.error_msg.empty() ? "GPU MIR symbolic execution unsupported" : trace.error_msg;
        return false;
    }
    if (!trace.loop_obligations.empty()) {
        err_out = "inductive loop obligations are not supported in VC-bound GPU proof bundle";
        return false;
    }

    const BVNodeId domain = build_gpu_domain_constraints(ctx, env, eff);

    // Do NOT conjoin trace.div_zero_safe into safety VCs: a reachable div-by-zero
    // must be rejected as a proof obligation rather than silently assuming it away.
    if (!is_const_one(ctx, trace.div_zero_safe)) {
        BVNodeId bad_div = bv_bin(ctx, BVOp::And, 1, domain,
            bv_un(ctx, BVOp::Not, 1, trace.div_zero_safe));
        out_vcs.push_back(ExtractedVc{"domain.no_div_zero", bad_div, ExtractedVcKind::DomainGuard});
    }

    const BVNodeId full_domain = bv_bin(ctx, BVOp::And, 1, domain, trace.completed);

    auto find_buffer_spec = [&](uint32_t param_idx) -> const GpuBufferSpec* {
        for (const auto& b : eff.buffers) {
            if (b.param_index == param_idx) return &b;
        }
        if (eff.buffers.size() == 1 && param_idx == UINT32_MAX) {
            return &eff.buffers[0];
        }
        return nullptr;
    };

    for (size_t i = 0; i < trace.accesses.size(); ++i) {
        const auto& acc = trace.accesses[i];
        BVNodeId active = bv_bin(ctx, BVOp::And, 1, full_domain, acc.guard);

        // 1. Alignment VC
        if (acc.required_align > 1) {
            if (!std::has_single_bit(acc.required_align)) {
                err_out = "non-power-of-two required alignment at access " + std::to_string(i);
                return false;
            }
            if (!acc.is_shared) {
                if (!acc.addr_resolved) {
                    err_out = "unresolved global pointer alignment at access " + std::to_string(i);
                    return false;
                }
                const GpuBufferSpec* align_spec = find_buffer_spec(acc.region_index);
                if (!align_spec) {
                    err_out = "missing GpuBufferSpec for alignment at access " + std::to_string(i);
                    return false;
                }
                if (align_spec->base_alignment < acc.required_align ||
                    (align_spec->base_alignment % acc.required_align) != 0) {
                    err_out = "buffer base alignment incompatible with access alignment at access " + std::to_string(i);
                    return false;
                }
            }
            BVNodeId off64 = acc.byte_offset_64 ? acc.byte_offset_64 : bv_const(ctx, 64, 0);
            uint64_t mask = static_cast<uint64_t>(acc.required_align - 1);
            BVNodeId misalign = bv_bin(ctx, BVOp::Ne, 1,
                bv_bin(ctx, BVOp::And, 64, off64, bv_const(ctx, 64, mask)),
                bv_const(ctx, 64, 0));
            BVNodeId bad = bv_bin(ctx, BVOp::And, 1, active, misalign);
            out_vcs.push_back(ExtractedVc{
                "access[" + std::to_string(i) + "].align", bad, ExtractedVcKind::Alignment});
        }

        // 2. Bounds VC
        if (acc.is_local) {
            if (acc.local_byte_size == 0) {
                err_out = "local stack access of unknown byte size at access " + std::to_string(i);
                return false;
            }
            BVNodeId byte_off = acc.byte_offset_64 ? acc.byte_offset_64 : bv_const(ctx, 64, 0);
            BVNodeId cap = bv_const(ctx, 64, acc.local_byte_size);
            BVNodeId neg_off = bv_bin(ctx, BVOp::Slt, 1, byte_off, bv_const(ctx, 64, 0));
            BVNodeId end_off = bv_bin(ctx, BVOp::Add, 64, byte_off, bv_const(ctx, 64, acc.access_bytes));
            BVNodeId past_end = bv_bin(ctx, BVOp::Ugt, 1, end_off, cap);
            BVNodeId start_past = bv_bin(ctx, BVOp::Uge, 1, byte_off, cap);
            BVNodeId oob = bv_bin(ctx, BVOp::Or, 1, neg_off, bv_bin(ctx, BVOp::Or, 1, past_end, start_past));
            BVNodeId bad = bv_bin(ctx, BVOp::And, 1, active, oob);
            out_vcs.push_back(ExtractedVc{
                "access[" + std::to_string(i) + "].local_bounds", bad, ExtractedVcKind::SharedBounds});
        } else if (acc.is_shared) {
            if (acc.shared_elem_count == 0) {
                err_out = "shared memory access to array of unknown length at access " + std::to_string(i);
                return false;
            }
            BVNodeId oob = bv_bin(ctx, BVOp::Uge, 1, acc.elem_index_32, bv_const(ctx, 32, acc.shared_elem_count));
            BVNodeId bad = bv_bin(ctx, BVOp::And, 1, active, oob);
            out_vcs.push_back(ExtractedVc{
                "access[" + std::to_string(i) + "].shared_bounds", bad, ExtractedVcKind::SharedBounds});
        } else {
            if (!acc.addr_resolved) {
                err_out = "unresolved global pointer base at access " + std::to_string(i);
                return false;
            }
            const GpuBufferSpec* bspec = find_buffer_spec(acc.region_index);
            if (!bspec) {
                err_out = "missing GpuBufferSpec for parameter " + std::to_string(acc.region_index);
                return false;
            }
            BVNodeId cap_node = build_buffer_capacity_64(ctx, *bspec, env);
            if (cap_node == 0) {
                err_out = "missing GpuBufferSpec capacity for parameter " + std::to_string(acc.region_index);
                return false;
            }
            BVNodeId byte_off = acc.byte_offset_64 ? acc.byte_offset_64 : bv_const(ctx, 64, 0);
            BVNodeId neg_off = bv_bin(ctx, BVOp::Slt, 1, byte_off, bv_const(ctx, 64, 0));
            BVNodeId end_off = bv_bin(ctx, BVOp::Add, 64, byte_off, bv_const(ctx, 64, acc.access_bytes));
            BVNodeId past_end = bv_bin(ctx, BVOp::Ugt, 1, end_off, cap_node);
            BVNodeId start_past = bv_bin(ctx, BVOp::Uge, 1, byte_off, cap_node);
            BVNodeId oob = bv_bin(ctx, BVOp::Or, 1, neg_off, bv_bin(ctx, BVOp::Or, 1, past_end, start_past));
            BVNodeId bad = bv_bin(ctx, BVOp::And, 1, active, oob);
            out_vcs.push_back(ExtractedVc{
                "access[" + std::to_string(i) + "].global_bounds", bad, ExtractedVcKind::GlobalBounds});
        }
    }

    // 3. Loop/trace completion VC (uses full parameter/buffer domain, never domain_assumption)
    if (!is_const_one(ctx, trace.completed)) {
        BVNodeId trunc = bv_bin(ctx, BVOp::And, 1, domain, bv_un(ctx, BVOp::Not, 1, trace.completed));
        out_vcs.push_back(ExtractedVc{"trace.complete", trunc, ExtractedVcKind::TraceComplete});
    }

    return true;
}

bool extract_gpu_mir_barrier_vcs(
    BVContext& ctx,
    const Function& mir_fn,
    const GpuProverOptions& eff,
    std::vector<ExtractedVc>& out_vcs,
    std::string& err_out
) {
    GpuSymEnv env_a, env_b;
    uint32_t fixed_ntid[3] = {eff.local_size_x, eff.local_size_y, eff.local_size_z};
    uint32_t max_cta[3] = {eff.grid_size_x, eff.grid_size_y, eff.grid_size_z};

    init_gpu_sym_env(ctx, env_a, mir_fn.param_types(), "_a", fixed_ntid, fixed_ntid, max_cta);
    init_gpu_sym_env(ctx, env_b, mir_fn.param_types(), "_b", fixed_ntid, fixed_ntid, max_cta);
    env_b.param_vars = env_a.param_vars;
    env_b.param_types = env_a.param_types;
    for (int d = 0; d < 3; ++d) {
        env_b.ctaid[d] = env_a.ctaid[d];
        env_b.ntid[d] = env_a.ntid[d];
        env_b.nctaid[d] = env_a.nctaid[d];
        env_b.global_tid[d] = bv_bin(
            ctx, BVOp::Add, 32,
            bv_bin(ctx, BVOp::Mul, 32, env_b.ctaid[d], env_b.ntid[d]),
            env_b.tid[d]);
    }
    env_a.abstract_uf = true;
    env_b.abstract_uf = true;
    env_a.inductive_loops = false;
    env_b.inductive_loops = false;
    env_a.exact_loop_exit_reachability = true;
    env_b.exact_loop_exit_reachability = true;
    env_a.forbid_solver_rewrites = true;
    env_b.forbid_solver_rewrites = true;

    const uint32_t sg_size = eff.subgroup_size;
    auto lin_tid = [&](const GpuSymEnv& e) -> BVNodeId {
        BVNodeId lin = e.tid[0];
        if (fixed_ntid[1] > 1) {
            lin = bv_bin(ctx, BVOp::Add, 32, lin,
                gpu_mul_or_shl(ctx, 32, e.tid[1], bv_const(ctx, 32, fixed_ntid[0])));
        }
        if (fixed_ntid[2] > 1) {
            lin = bv_bin(ctx, BVOp::Add, 32, lin,
                gpu_mul_or_shl(ctx, 32, e.tid[2], bv_const(ctx, 32, fixed_ntid[0] * fixed_ntid[1])));
        }
        return lin;
    };
    BVNodeId lin_a = lin_tid(env_a);
    BVNodeId lin_b = lin_tid(env_b);
    BVNodeId sg_a = bv_bin(ctx, BVOp::UDiv, 32, lin_a, bv_const(ctx, 32, sg_size));
    BVNodeId sg_b = bv_bin(ctx, BVOp::UDiv, 32, lin_b, bv_const(ctx, 32, sg_size));
    BVNodeId same_sg = bv_bin(ctx, BVOp::Eq, 1, sg_a, sg_b);
    auto bind_lane = [&](GpuSymEnv& e, BVNodeId lin, BVNodeId sg) {
        e.raw_subgroup_lane = bv_bin(ctx, BVOp::URem, 32, lin, bv_const(ctx, 32, sg_size));
        e.laneid = bv_bin(ctx, BVOp::And, 32, e.raw_subgroup_lane, bv_const(ctx, 32, 31));
        e.lanebase = bv_bin(ctx, BVOp::And, 32, e.raw_subgroup_lane, bv_const(ctx, 32, ~31u));
        e.subgroup_id = sg;
        e.subgroup_size = sg_size;
    };
    bind_lane(env_a, lin_a, sg_a);
    bind_lane(env_b, lin_b, sg_b);
    env_a.stage = eff.stage;
    env_b.stage = eff.stage;

    EquivOptions eq_opts;
    eq_opts.loop_unroll_bound = eff.loop_unroll_bound;
    eq_opts.max_paths = eff.max_paths;
    eq_opts.max_sat_conflicts = eff.max_sat_conflicts;
    eq_opts.max_term_nodes = eff.max_term_nodes;

    GpuExecTrace trace_a = execute_gpu_mir(ctx, mir_fn, env_a, eq_opts);
    env_b.copy_uf_state_from(env_a);
    env_b.global_init_bytes = env_a.global_init_bytes;
    env_b.shared_init_bytes = env_a.shared_init_bytes;
    GpuExecTrace trace_b = execute_gpu_mir(ctx, mir_fn, env_b, eq_opts);

    if (!trace_a.supported || !trace_b.supported) {
        err_out = !trace_a.supported ? trace_a.error_msg : trace_b.error_msg;
        return false;
    }
    if (!trace_a.loop_obligations.empty() || !trace_b.loop_obligations.empty()) {
        err_out = "inductive loop obligations are not supported in VC-bound GPU barrier proof bundle";
        return false;
    }
    if (trace_a.barriers.size() != trace_b.barriers.size()) {
        err_out = "barrier trace length mismatch between threads";
        return false;
    }

    const BVNodeId base_domain = bv_bin(ctx, BVOp::And, 1,
        build_gpu_domain_constraints(ctx, env_a, eff), env_b.coord_bounds);

    BVNodeId both_div_safe = bv_bin(ctx, BVOp::And, 1, trace_a.div_zero_safe, trace_b.div_zero_safe);
    if (!is_const_one(ctx, both_div_safe)) {
        BVNodeId bad_div = bv_bin(ctx, BVOp::And, 1, base_domain, bv_un(ctx, BVOp::Not, 1, both_div_safe));
        out_vcs.push_back(ExtractedVc{"barrier.no_div_zero", bad_div, ExtractedVcKind::DomainGuard});
    }

    BVNodeId both_done = bv_bin(ctx, BVOp::And, 1, trace_a.completed, trace_b.completed);
    BVNodeId domain = bv_bin(ctx, BVOp::And, 1, base_domain, both_done);

    for (size_t i = 0; i < trace_a.barriers.size(); ++i) {
        const auto& ba = trace_a.barriers[i];
        const auto& bb = trace_b.barriers[i];
        if (ba.is_subgroup_collective != bb.is_subgroup_collective ||
            ba.inst_index != bb.inst_index) {
            err_out = "barrier event mismatch between threads at index " + std::to_string(i);
            return false;
        }
        BVNodeId cond_diff = bv_bin(ctx, BVOp::Xor, 1, ba.reach_cond, bb.reach_cond);
        if (!ba.is_subgroup_collective) {
            BVNodeId id_diff = bv_bin(ctx, BVOp::And, 1, ba.reach_cond,
                bv_bin(ctx, BVOp::Ne, 1, ba.barrier_id, bb.barrier_id));
            cond_diff = bv_bin(ctx, BVOp::Or, 1, cond_diff, id_diff);
        }
        BVNodeId scope_guard = ba.is_subgroup_collective
            ? bv_bin(ctx, BVOp::And, 1, domain, same_sg)
            : domain;
        BVNodeId bad = bv_bin(ctx, BVOp::And, 1, scope_guard, cond_diff);
        out_vcs.push_back(ExtractedVc{
            "barrier[" + std::to_string(i) + "].uniform",
            bad,
            ba.is_subgroup_collective ? ExtractedVcKind::Collective : ExtractedVcKind::Barrier});
    }

    if (!is_const_one(ctx, both_done)) {
        BVNodeId trunc = bv_bin(ctx, BVOp::And, 1, base_domain, bv_un(ctx, BVOp::Not, 1, both_done));
        out_vcs.push_back(ExtractedVc{"barrier.complete", trunc, ExtractedVcKind::TraceComplete});
    }
    return true;
}

void hash_sat_clauses(Sha256& h, const std::vector<SatClause>& clauses) noexcept {
    h.update_u64_le(clauses.size());
    for (const auto& cl : clauses) {
        h.update_u64_le(cl.id);
        h.update_u64_le(cl.lits.size());
        for (int32_t lit : cl.lits) {
            h.update_u32_le(static_cast<uint32_t>(lit));
        }
    }
}

void hash_sat_proof_sha256(Sha256& h, const SatProof& p) noexcept {
    h.update_u32_le(p.num_vars);
    hash_sat_clauses(h, p.original_clauses);
    hash_sat_clauses(h, p.assumption_clauses);
    h.update_u64_le(p.steps.size());
    for (const auto& st : p.steps) {
        const uint8_t kind = static_cast<uint8_t>(st.kind);
        h.update(std::span<const uint8_t>(&kind, 1));
        h.update_u64_le(st.id);
        h.update_u64_le(st.lits.size());
        for (int32_t lit : st.lits) {
            h.update_u32_le(static_cast<uint32_t>(lit));
        }
        h.update_u64_le(st.hints.size());
        for (uint64_t hint : st.hints) {
            h.update_u64_le(hint);
        }
    }
}

void tally_vc_kind(
    ExtractedVcKind kind,
    GpuMemorySafetyResult& mem_res,
    BarrierUniformityResult& bar_res
) noexcept {
    switch (kind) {
        case ExtractedVcKind::GlobalBounds: ++mem_res.global_accesses_proven; break;
        case ExtractedVcKind::SharedBounds: ++mem_res.shared_accesses_proven; break;
        case ExtractedVcKind::Alignment:    ++mem_res.alignments_proven; break;
        case ExtractedVcKind::Barrier:      ++bar_res.barriers_proven; break;
        case ExtractedVcKind::Collective:   ++bar_res.collectives_proven; break;
        case ExtractedVcKind::TraceComplete:
        case ExtractedVcKind::DomainGuard:
            break;
    }
}

bool receipts_equal(const GpuProofReceipt& a, const GpuProofReceipt& b) noexcept {
    return a.schema_version == b.schema_version &&
           a.spirv_hash_lo == b.spirv_hash_lo &&
           a.spirv_hash_hi == b.spirv_hash_hi &&
           a.contract_hash_lo == b.contract_hash_lo &&
           a.contract_hash_hi == b.contract_hash_hi &&
           a.codegen_fp_hash == b.codegen_fp_hash &&
           a.memory_status == b.memory_status &&
           a.barrier_status == b.barrier_status &&
           a.hardening_tier == b.hardening_tier &&
           a.global_accesses_proven == b.global_accesses_proven &&
           a.shared_accesses_proven == b.shared_accesses_proven &&
           a.alignments_proven == b.alignments_proven &&
           a.barriers_proven == b.barriers_proven &&
           a.clamped_accesses == b.clamped_accesses &&
           a.proof_bundle_hash_lo == b.proof_bundle_hash_lo &&
           a.proof_bundle_hash_hi == b.proof_bundle_hash_hi &&
           a.proof_count == b.proof_count &&
           a.checked_proof_steps == b.checked_proof_steps;
}

bool fail_bundle(std::string* err_out, const std::string& msg) {
    if (err_out) *err_out = msg;
    return false;
}

} // namespace

Sha256Digest sha256_spirv_words(std::span<const uint32_t> words) noexcept {
    Sha256 h;
    h.update("BRASS-SPIRV-V1");
    h.update_u64_le(words.size());
    for (uint32_t w : words) h.update_u32_le(w);
    return h.finish();
}

Sha256Digest sha256_gpu_contract(const GpuKernelContract& contract) noexcept {
    Sha256 h;
    h.update("BRASS-GPU-CONTRACT-V1");
    h.update_u32_le(static_cast<uint32_t>(contract.stage));
    h.update_u32_le(contract.local_size_x);
    h.update_u32_le(contract.local_size_y);
    h.update_u32_le(contract.local_size_z);
    h.update_u64_le(contract.buffers.size());
    for (const auto& b : contract.buffers) {
        h.update_u32_le(b.param_index);
        h.update_u64_le(b.static_byte_size);
        h.update_u32_le(static_cast<uint32_t>(b.length_param_index));
        h.update_u32_le(b.elem_bytes);
        h.update_u32_le(b.base_alignment);
        h.update_u32_le(static_cast<uint32_t>(b.length_param_index2));
        h.update_u32_le(static_cast<uint32_t>(b.length_param_index3));
        h.update_u32_le(b.elem_scale);
        h.update_u32_le(b.elem_offset);
    }
    h.update_u64_le(contract.param_constraints.size());
    for (const auto& c : contract.param_constraints) {
        h.update_u32_le(c.param_index);
        h.update_u32_le(c.rhs_param_index);
        h.update_u64_le(c.min_val);
        h.update_u64_le(c.max_val);
        h.update_u32_le(c.divisor_param);
        h.update_u32_le(c.divisor_const);
    }
    return h.finish();
}

Sha256Digest sha256_gpu_prover_options(
    const GpuKernelContract& contract,
    const GpuProverOptions& opts
) noexcept {
    Sha256 h;
    h.update("BRASS-GPU-PROVER-OPTS-V1");
    h.update_u32_le(static_cast<uint32_t>(contract.stage));
    h.update_u32_le(std::max(1u, contract.local_size_x));
    h.update_u32_le(std::max(1u, contract.local_size_y));
    h.update_u32_le(std::max(1u, contract.local_size_z));
    h.update_u32_le(std::max(1u, opts.grid_size_x));
    h.update_u32_le(std::max(1u, opts.grid_size_y));
    h.update_u32_le(std::max(1u, opts.grid_size_z));
    h.update_u32_le(std::max(1u, opts.subgroup_size));
    h.update_u32_le(opts.loop_unroll_bound);
    h.update_u32_le(opts.max_paths);
    h.update_u32_le(opts.max_term_nodes);
    return h.finish();
}

Sha256Digest sha256_gpu_vc_records(std::span<const GpuVcProofRecord> records) noexcept {
    Sha256 h;
    h.update("BRASS-GPU-VC-RECORDS-V2");
    h.update_u64_le(records.size());
    for (const auto& rec : records) {
        h.update_u64_le(rec.vc_name.size());
        h.update(rec.vc_name);
        h.update(rec.vc_smt2_sha256.bytes);
        h.update(rec.cnf_sha256.bytes);
        const uint8_t ck = static_cast<uint8_t>(rec.cert_kind);
        h.update(std::span<const uint8_t>(&ck, 1));
        if (rec.cert_kind == ProofCertificateKind::LratSatProof) {
            hash_sat_proof_sha256(h, rec.sat_proof);
        }
    }
    return h.finish();
}

GpuCertifiedBundle issue_gpu_mir_proof_bundle(
    const Function& mir_fn,
    std::span<const uint32_t> spirv_words,
    const GpuKernelContract& contract,
    const GpuProverOptions& opts
) {
    GpuCertifiedBundle bundle;
    bundle.spirv_sha256 = sha256_spirv_words(spirv_words);
    bundle.contract_sha256 = sha256_gpu_contract(contract);
    bundle.prover_opts_sha256 = sha256_gpu_prover_options(contract, opts);

    const GpuProverOptions eff = canonicalize_opts_from_contract(contract, opts);

    BVContext mem_ctx;
    std::vector<ExtractedVc> mem_vcs;
    if (!extract_gpu_mir_memory_vcs(mem_ctx, mir_fn, eff, mem_vcs, bundle.diagnostic)) {
        return bundle;
    }

    BVContext bar_ctx;
    std::vector<ExtractedVc> bar_vcs;
    if (mir_has_barriers_or_collectives(mir_fn)) {
        if (!extract_gpu_mir_barrier_vcs(bar_ctx, mir_fn, eff, bar_vcs, bundle.diagnostic)) {
            return bundle;
        }
    }

    GpuMemorySafetyResult mem_res;
    mem_res.status = EquivStatus::ProvenEquivalent;
    BarrierUniformityResult bar_res;
    bar_res.status = EquivStatus::ProvenEquivalent;

    CertifiedSolveOptions copts;
    copts.max_sat_conflicts = eff.max_sat_conflicts;
    copts.require_checked_proof = true;
    copts.retain_sat_proof = true;
    copts.prefer_lrat_only = true;

    std::vector<SatProof> all_lrat_proofs;

    auto discharge_vcs = [&](const BVContext& ctx, const std::vector<ExtractedVc>& vcs) -> bool {
        for (const auto& vc : vcs) {
            GpuVcProofRecord rec;
            rec.vc_name = vc.name;
            rec.vc_smt2_sha256 = sha256_string(ctx.export_smt2(vc.bad_cond));

            CertifiedSolveOutcome cso = solve_nonzero_certified(ctx, vc.bad_cond, copts);
            if (cso.status != SolveOutcome::Unsat || !cso.independently_verified) {
                bundle.diagnostic = "VC '" + vc.name + "' was not certified Unsat";
                return false;
            }
            rec.cert_kind = cso.cert_kind;
            if (cso.cert_kind == ProofCertificateKind::LratSatProof) {
                rec.sat_proof = canonicalize_sat_proof(cso.sat_proof);
                rec.cnf_sha256 = sha256_string(export_dimacs_cnf(rec.sat_proof));
                all_lrat_proofs.push_back(rec.sat_proof);
            } else if (cso.cert_kind != ProofCertificateKind::ConstantFalse) {
                bundle.diagnostic = "VC '" + vc.name + "' produced unexpected certificate kind";
                return false;
            }

            tally_vc_kind(vc.kind, mem_res, bar_res);
            bundle.vc_records.push_back(std::move(rec));
        }
        return true;
    };

    if (!discharge_vcs(mem_ctx, mem_vcs) || !discharge_vcs(bar_ctx, bar_vcs)) {
        return bundle;
    }

    bundle.vc_bundle_sha256 = sha256_gpu_vc_records(bundle.vc_records);
    if (!all_lrat_proofs.empty()) {
        GpuProofBundle legacy = issue_gpu_proof_bundle(
            spirv_words, contract, mem_res, bar_res, std::move(all_lrat_proofs),
            HardeningTier::PureSmtZeroOverhead, 0);
        bundle.receipt = legacy.receipt;
    } else {
        bundle.receipt = issue_gpu_proof_receipt(
            spirv_words, contract, mem_res, bar_res, HardeningTier::PureSmtZeroOverhead, 0);
    }
    bundle.proven = true;
    return bundle;
}

bool verify_gpu_mir_proof_bundle(
    const Function& mir_fn,
    const GpuCertifiedBundle& bundle,
    std::span<const uint32_t> spirv_words,
    const GpuKernelContract& contract,
    const GpuProverOptions& opts,
    std::string* err_out
) {
    if (!bundle.proven) {
        return fail_bundle(err_out, "GPU certified bundle is marked not proven");
    }
    if (bundle.spirv_sha256 != sha256_spirv_words(spirv_words)) {
        return fail_bundle(err_out, "GPU certified bundle SPIR-V SHA-256 mismatch");
    }
    if (bundle.contract_sha256 != sha256_gpu_contract(contract)) {
        return fail_bundle(err_out, "GPU certified bundle contract SHA-256 mismatch");
    }
    if (bundle.prover_opts_sha256 != sha256_gpu_prover_options(contract, opts)) {
        return fail_bundle(err_out, "GPU certified bundle prover options SHA-256 mismatch");
    }
    if (bundle.vc_bundle_sha256 != sha256_gpu_vc_records(bundle.vc_records)) {
        return fail_bundle(err_out, "GPU certified bundle VC records SHA-256 mismatch");
    }
    if (!verify_gpu_proof_receipt(bundle.receipt, spirv_words, contract, err_out, /*require_pure_smt=*/true)) {
        return false;
    }

    const GpuProverOptions eff = canonicalize_opts_from_contract(contract, opts);

    BVContext mem_ctx;
    std::vector<ExtractedVc> mem_vcs;
    std::string extract_err;
    if (!extract_gpu_mir_memory_vcs(mem_ctx, mir_fn, eff, mem_vcs, extract_err)) {
        return fail_bundle(err_out, "failed to re-derive memory VCs: " + extract_err);
    }

    BVContext bar_ctx;
    std::vector<ExtractedVc> bar_vcs;
    if (mir_has_barriers_or_collectives(mir_fn)) {
        if (!extract_gpu_mir_barrier_vcs(bar_ctx, mir_fn, eff, bar_vcs, extract_err)) {
            return fail_bundle(err_out, "failed to re-derive barrier VCs: " + extract_err);
        }
    }

    const size_t expected_total = mem_vcs.size() + bar_vcs.size();
    if (bundle.vc_records.size() != expected_total) {
        return fail_bundle(err_out,
            "VC record count mismatch: bundle has " + std::to_string(bundle.vc_records.size()) +
            ", kernel requires " + std::to_string(expected_total));
    }

    GpuMemorySafetyResult expected_mem;
    expected_mem.status = EquivStatus::ProvenEquivalent;
    BarrierUniformityResult expected_bar;
    expected_bar.status = EquivStatus::ProvenEquivalent;
    std::vector<SatProof> verified_lrat_proofs;

    size_t rec_idx = 0;
    auto check_vcs = [&](const BVContext& ctx, const std::vector<ExtractedVc>& vcs) -> bool {
        for (const auto& vc : vcs) {
            const GpuVcProofRecord& rec = bundle.vc_records[rec_idx++];
            if (!gpu_bundle_detail::verify_vc_record_against_node(ctx, vc.name, vc.bad_cond, rec, err_out)) {
                return false;
            }
            if (rec.cert_kind == ProofCertificateKind::LratSatProof) {
                verified_lrat_proofs.push_back(rec.sat_proof);
            }
            tally_vc_kind(vc.kind, expected_mem, expected_bar);
        }
        return true;
    };

    if (!check_vcs(mem_ctx, mem_vcs) || !check_vcs(bar_ctx, bar_vcs)) {
        return false;
    }

    const GpuProofReceipt expected_receipt = !verified_lrat_proofs.empty()
        ? issue_gpu_proof_bundle(
              spirv_words, contract, expected_mem, expected_bar, std::move(verified_lrat_proofs),
              HardeningTier::PureSmtZeroOverhead, 0).receipt
        : issue_gpu_proof_receipt(
              spirv_words, contract, expected_mem, expected_bar,
              HardeningTier::PureSmtZeroOverhead, 0);

    if (!receipts_equal(bundle.receipt, expected_receipt)) {
        return fail_bundle(err_out, "GPU certified bundle receipt header does not match verified VC summary");
    }
    return true;
}

namespace gpu_bundle_detail {

GpuProverOptions canonicalize_opts_from_contract(
    const GpuKernelContract& contract,
    const GpuProverOptions& opts
) {
    return ::brass::verify::canonicalize_opts_from_contract(contract, opts);
}

BVNodeId build_gpu_domain_constraints(
    BVContext& ctx,
    const GpuSymEnv& env,
    const GpuProverOptions& eff
) {
    return ::brass::verify::build_gpu_domain_constraints(ctx, env, eff);
}

bool is_const_one(const BVContext& ctx, BVNodeId id) noexcept {
    return ::brass::verify::is_const_one(ctx, id);
}

bool verify_vc_record_against_node(
    const BVContext& ctx,
    const std::string& expected_name,
    BVNodeId bad_cond,
    const GpuVcProofRecord& rec,
    std::string* err_out
) {
    if (rec.vc_name != expected_name) {
        return fail_bundle(err_out, "VC name mismatch: expected '" + expected_name +
                                    "', got '" + rec.vc_name + "'");
    }
    const Sha256Digest expected_smt2 = sha256_string(ctx.export_smt2(bad_cond));
    if (rec.vc_smt2_sha256 != expected_smt2) {
        return fail_bundle(err_out, "VC '" + expected_name + "' SMT-LIB2 SHA-256 mismatch");
    }
    if (rec.cert_kind == ProofCertificateKind::ConstantFalse) {
        const BVNode& root = ctx.nodes()[bad_cond];
        if (!(root.op == BVOp::Const && root.imm == 0)) {
            return fail_bundle(err_out, "VC '" + expected_name +
                                        "' claims ConstantFalse but re-derived VC is non-constant");
        }
    } else if (rec.cert_kind == ProofCertificateKind::LratSatProof) {
        if (!rec.sat_proof.assumption_clauses.empty()) {
            return fail_bundle(err_out, "VC '" + expected_name +
                                        "' LRAT proof must not carry unverified assumption clauses");
        }
        const Sha256Digest expected_cnf = compute_certified_vc_cnf_sha256(ctx, bad_cond);
        if (rec.cnf_sha256 != expected_cnf) {
            return fail_bundle(err_out, "VC '" + expected_name + "' CNF SHA-256 does not match kernel VC");
        }
        const SatProof canon = canonicalize_sat_proof(rec.sat_proof);
        const Sha256Digest actual_cnf = sha256_string(export_dimacs_cnf(canon));
        if (actual_cnf != expected_cnf) {
            return fail_bundle(err_out, "VC '" + expected_name +
                                        "' attached SatProof original clauses do not match kernel VC CNF");
        }
        const SatProofCheckResult lrat = verify_lrat_proof(rec.sat_proof);
        if (!lrat.valid) {
            return fail_bundle(err_out, "VC '" + expected_name +
                                        "' LRAT proof failed independent verification: " + lrat.diagnostic);
        }
    } else {
        return fail_bundle(err_out, "VC '" + expected_name + "' has unsupported certificate kind");
    }
    return true;
}

} // namespace gpu_bundle_detail

} // namespace brass::verify
