#include "gpu_mem_safety_internal.hpp"
#include "gpu_loop_invariant.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brass::verify {


GpuMemorySafetyResult check_trace_memory_safety(
    BVContext& ctx,
    const GpuSymEnv& env,
    const GpuExecTrace& trace,
    const GpuProverOptions& opts,
    bool has_static_shared) {
    GpuMemorySafetyResult res;
    if (!trace.supported) {
        res.status = EquivStatus::Unsupported;
        res.diagnostic = trace.error_msg;
        return res;
    }

    BVNodeId light_domain = env.coord_bounds;

    // Apply caller parameter constraints (e.g. d >= 1, width <= pitch, n % d == 0)
    std::vector<DivConstraint> div_pairs;
    std::vector<BVNodeId> sym_div_guards;
    auto bv_mask = [](uint32_t w) noexcept -> uint64_t {
        return (w >= 64u) ? ~0ULL : ((1ULL << w) - 1ULL);
    };
    for (const auto& c : opts.param_constraints) {
        if (c.param_index >= env.param_vars.size()) continue;
        BVNodeId lhs = env.param_vars[c.param_index];
        uint32_t lw = ctx.width(lhs);
        uint64_t lmask = bv_mask(lw);
        BVNodeId lhs64 = gpu_coerce_width(ctx, lhs, 64, false);
        if (c.min_val > 0) {
            BVNodeId ge = (c.min_val > lmask)
                ? bv_false(ctx)
                : bv_bin(ctx, BVOp::Uge, 1, lhs, bv_const(ctx, lw, c.min_val));
            light_domain = bv_bin(ctx, BVOp::And, 1, light_domain, ge);
        }
        if (c.max_val > 0 && c.max_val <= lmask) {
            light_domain = bv_bin(ctx, BVOp::And, 1, light_domain,
                bv_bin(ctx, BVOp::Ule, 1, lhs, bv_const(ctx, lw, c.max_val)));
        }
        if (c.rhs_param_index != UINT32_MAX && c.rhs_param_index < env.param_vars.size()) {
            BVNodeId rhs_raw = env.param_vars[c.rhs_param_index];
            if (ctx.width(rhs_raw) == lw) {
                light_domain = bv_bin(ctx, BVOp::And, 1, light_domain, bv_bin(ctx, BVOp::Ule, 1, lhs, rhs_raw));
            } else {
                BVNodeId rhs64 = gpu_coerce_width(ctx, rhs_raw, 64, false);
                light_domain = bv_bin(ctx, BVOp::And, 1, light_domain, bv_bin(ctx, BVOp::Ule, 1, lhs64, rhs64));
            }
        }
        if (c.divisor_param != UINT32_MAX && c.divisor_param < env.param_vars.size()) {
            BVNodeId rhs64 = gpu_coerce_width(ctx, env.param_vars[c.divisor_param], 64, false);
            BVNodeId rhs32 = gpu_coerce_width(ctx, env.param_vars[c.divisor_param], 32, false);
            BVNodeId lhs32 = gpu_coerce_width(ctx, lhs, 32, false);
            light_domain = bv_bin(ctx, BVOp::And, 1, light_domain, bv_bin(ctx, BVOp::Ne, 1, rhs64, bv_const(ctx, 64, 0)));
            div_pairs.push_back({lhs32, rhs32});
            sym_div_guards.push_back(
                bv_bin(ctx, BVOp::Eq, 1, bv_bin(ctx, BVOp::URem, 64, lhs64, rhs64), bv_const(ctx, 64, 0)));
        }
        if (c.divisor_const > 1) {
            BVNodeId lhs32 = gpu_coerce_width(ctx, lhs, 32, false);
            div_pairs.push_back({lhs32, bv_const(ctx, 32, c.divisor_const)});
            if (std::has_single_bit(c.divisor_const)) {
                light_domain = bv_bin(ctx, BVOp::And, 1, light_domain,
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

    auto with_div_guards = [&](BVNodeId base_cond) -> BVNodeId {
        BVNodeId full = base_cond;
        for (BVNodeId dg : sym_div_guards) full = bv_bin(ctx, BVOp::And, 1, full, dg);
        return full;
    };

    // Constrain dynamic length parameters so their product * elem_scale + elem_offset fits in 30 bits (no multipliers in domain)
    for (const auto& bspec : opts.buffers) {
        std::vector<uint32_t> dims = collect_buffer_dim_params(bspec, env);
        uint32_t scale = std::max(1u, bspec.elem_scale);
        uint64_t off = std::min<uint64_t>(bspec.elem_offset, kMaxProverDim1D);
        uint64_t avail = kMaxProverDim1D - off;
        auto bound_dim = [&](uint32_t idx, uint64_t hi) {
            BVNodeId lvar = env.param_vars[idx];
            uint32_t lw = ctx.width(lvar);
            if (hi <= bv_mask(lw)) {
                light_domain = bv_bin(ctx, BVOp::And, 1, light_domain,
                    bv_bin(ctx, BVOp::Ule, 1, lvar, bv_const(ctx, lw, hi)));
            }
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

    // trace.domain_assumption holds inductive loop-exit relations only;
    // trace.div_zero_safe is checked as an explicit proof obligation below.
    BVNodeId full_domain = bv_bin(ctx, BVOp::And, 1, light_domain,
        bv_bin(ctx, BVOp::And, 1, trace.completed, trace.domain_assumption));

    auto find_buffer_spec = [&](uint32_t param_idx) -> const GpuBufferSpec* {
        for (const auto& b : opts.buffers) {
            if (b.param_index == param_idx) return &b;
        }
        if (opts.buffers.size() == 1 && param_idx == UINT32_MAX) {
            return &opts.buffers[0];
        }
        return nullptr;
    };

    std::unordered_map<BVNodeId, SolveOutcome::Status> query_cache;
    auto solve_cached = [&](BVNodeId q) -> SolveOutcome {
        auto it = query_cache.find(q);
        if (it != query_cache.end()) {
            SolveOutcome o;
            o.status = it->second;
            return o;
        }
        SolveOutcome o = solve_nonzero(ctx, q, opts.max_sat_conflicts);
        if (o.status != SolveOutcome::Sat) query_cache.emplace(q, o.status);
        return o;
    };

    std::unordered_map<const Instruction*, bool> inst_all_ok;
    std::vector<const Instruction*> inst_order;
    auto record_inst_outcome = [&](const GpuSymAccess& acc, bool ok) {
        if (!acc.source_inst) return;
        auto it = inst_all_ok.find(acc.source_inst);
        if (it == inst_all_ok.end()) {
            inst_order.push_back(acc.source_inst);
            inst_all_ok.emplace(acc.source_inst, ok);
        } else {
            it->second = it->second && ok;
        }
    };

    for (const auto& acc : trace.accesses) {
        if (!acc.is_shared && !acc.is_local && !opts.check_global_bounds) {
            continue;
        }
        BVNodeId guard_domain = bv_bin(ctx, BVOp::And, 1, light_domain, acc.guard);
        if (bv_node(ctx, guard_domain).op == BVOp::Const && bv_node(ctx, guard_domain).imm == 0) {
            record_inst_outcome(acc, true);
            continue;
        }
        BVNodeId active = bv_bin(ctx, BVOp::And, 1, full_domain, acc.guard);
        if (bv_node(ctx, active).op == BVOp::Const && bv_node(ctx, active).imm == 0) {
            record_inst_outcome(acc, true);
            continue;
        }

        bool align_ok = false;
        // 1. Check natural alignment if required_align > 1
        if (acc.required_align > 1) {
            if (!std::has_single_bit(acc.required_align)) {
                if (res.status == EquivStatus::ProvenEquivalent) {
                    res.status = EquivStatus::Unknown;
                    if (res.diagnostic.empty()) res.diagnostic = "Non-power-of-two access alignment";
                }
            } else if (!acc.is_shared && !acc.addr_resolved) {
                if (opts.check_global_bounds && res.status == EquivStatus::ProvenEquivalent) {
                    res.status = EquivStatus::Unknown;
                    if (res.diagnostic.empty()) res.diagnostic = "Unresolved global pointer alignment";
                }
            } else {
                const GpuBufferSpec* align_spec = acc.is_shared ? nullptr : find_buffer_spec(acc.region_index);
                if (!acc.is_shared && opts.check_global_bounds && !align_spec) {
                    if (res.status == EquivStatus::ProvenEquivalent) {
                        res.status = EquivStatus::Unknown;
                        if (res.diagnostic.empty()) res.diagnostic = "Missing GpuBufferSpec for alignment check";
                    }
                } else if (!acc.is_shared && opts.check_global_bounds && align_spec &&
                    (align_spec->base_alignment < acc.required_align ||
                     (align_spec->base_alignment % acc.required_align) != 0)) {
                    if (res.status == EquivStatus::ProvenEquivalent) {
                        res.status = EquivStatus::Unknown;
                        if (res.diagnostic.empty()) res.diagnostic = "Buffer base alignment incompatible with access alignment";
                    }
                } else {
                    BVNodeId off64 = acc.byte_offset_64 ? acc.byte_offset_64 : bv_const(ctx, 64, 0);
                    uint64_t mask = static_cast<uint64_t>(acc.required_align - 1);
                    BVNodeId misalign = bv_bin(ctx, BVOp::Ne, 1,
                        bv_bin(ctx, BVOp::And, 64, off64, bv_const(ctx, 64, mask)),
                        bv_const(ctx, 64, 0));
                    SolveOutcome out = solve_cached(
                        bv_bin(ctx, BVOp::And, 1, light_domain, misalign));
                    if (out.status != SolveOutcome::Unsat && guard_domain != light_domain) {
                        out = solve_cached(
                            bv_bin(ctx, BVOp::And, 1, guard_domain, misalign));
                    }
                    if (out.status != SolveOutcome::Unsat && active != guard_domain) {
                        out = solve_cached(
                            bv_bin(ctx, BVOp::And, 1, active, misalign));
                    }
                    if (out.status == SolveOutcome::Sat && !sym_div_guards.empty()) {
                        BVNodeId guarded_bad = bv_bin(ctx, BVOp::And, 1, with_div_guards(active), misalign);
                        out = solve_cached(guarded_bad);
                    }
                    if (out.status == SolveOutcome::Unsat) {
                        ++res.alignments_proven;
                        align_ok = true;
                    } else if (out.status == SolveOutcome::Sat) {
                        std::vector<uint64_t> nvals;
                        ctx.evaluate_all(out.model, nvals);
                        auto mv = [&](BVNodeId id) { return id < nvals.size() ? nvals[id] : 0ULL; };
                        GpuAccessViolation v;
                        v.is_shared = acc.is_shared;
                        v.is_alignment = true;
                        v.region_index = acc.region_index == UINT32_MAX ? 0 : acc.region_index;
                        v.tid_x = static_cast<uint32_t>(mv(env.tid[0]));
                        v.tid_y = static_cast<uint32_t>(mv(env.tid[1]));
                        v.tid_z = static_cast<uint32_t>(mv(env.tid[2]));
                        v.ctaid_x = static_cast<uint32_t>(mv(env.ctaid[0]));
                        v.ctaid_y = static_cast<uint32_t>(mv(env.ctaid[1]));
                        v.ctaid_z = static_cast<uint32_t>(mv(env.ctaid[2]));
                        v.offending_index_or_offset = static_cast<int64_t>(mv(off64));
                        v.bound_limit = acc.required_align;
                        std::ostringstream oss;
                        oss << "Misaligned " << (acc.is_shared ? "shared" : "global")
                            << " access: byte_offset=" << v.offending_index_or_offset
                            << " not aligned to " << acc.required_align << " bytes at tid=("
                            << v.tid_x << "," << v.tid_y << "," << v.tid_z << ")";
                        v.description = oss.str();
                        res.violations.push_back(std::move(v));
                        res.status = EquivStatus::Counterexample;
                    } else if (res.status == EquivStatus::ProvenEquivalent) {
                        res.status = EquivStatus::Unknown;
                    }
                }
            }
        } else {
            ++res.alignments_proven;
            align_ok = true;
        }

        // 2. Check bounds
        if (acc.is_local) {
            if (acc.local_byte_size == 0) {
                if (res.status == EquivStatus::ProvenEquivalent) {
                    res.status = EquivStatus::Unknown;
                    if (res.diagnostic.empty()) res.diagnostic = "Local stack access of unknown byte size";
                }
                record_inst_outcome(acc, false);
                continue;
            }
            BVNodeId byte_off = acc.byte_offset_64 ? acc.byte_offset_64 : bv_const(ctx, 64, 0);
            BVNodeId cap = bv_const(ctx, 64, acc.local_byte_size);
            BVNodeId neg_off = bv_bin(ctx, BVOp::Slt, 1, byte_off, bv_const(ctx, 64, 0));
            BVNodeId end_off = bv_bin(ctx, BVOp::Add, 64, byte_off, bv_const(ctx, 64, acc.access_bytes));
            BVNodeId past_end = bv_bin(ctx, BVOp::Ugt, 1, end_off, cap);
            BVNodeId start_past = bv_bin(ctx, BVOp::Uge, 1, byte_off, cap);
            BVNodeId oob = bv_bin(ctx, BVOp::Or, 1, neg_off, bv_bin(ctx, BVOp::Or, 1, past_end, start_past));
            SolveOutcome out = solve_cached(bv_bin(ctx, BVOp::And, 1, active, oob));
            if (out.status == SolveOutcome::Unsat) {
                ++res.shared_accesses_proven;
            } else if (out.status == SolveOutcome::Sat) {
                GpuAccessViolation v;
                v.is_shared = true;
                v.is_alignment = false;
                v.region_index = acc.region_index;
                v.bound_limit = acc.local_byte_size;
                v.description = "Local stack array OOB on alloca " + std::to_string(acc.region_index);
                res.violations.push_back(std::move(v));
                res.status = EquivStatus::Counterexample;
            } else if (res.status == EquivStatus::ProvenEquivalent) {
                res.status = EquivStatus::Unknown;
            }
            record_inst_outcome(acc, align_ok && out.status == SolveOutcome::Unsat);
        } else if (acc.is_shared) {
            const uint32_t count = acc.shared_elem_count;
            if (count == 0) {
                // The array's length is unknown (not a constant, or no
                // allocation the access resolves to): nothing to prove against.
                if (res.status == EquivStatus::ProvenEquivalent) {
                    res.status = EquivStatus::Unknown;
                    if (res.diagnostic.empty()) res.diagnostic = "Shared memory access to an array of unknown length";
                }
                record_inst_outcome(acc, false);
                continue;
            }
            BVNodeId oob = bv_bin(ctx, BVOp::Uge, 1, acc.elem_index_32, bv_const(ctx, 32, count));
            SolveOutcome out = solve_cached(
                bv_bin(ctx, BVOp::And, 1, light_domain, oob));
            if (out.status != SolveOutcome::Unsat && guard_domain != light_domain) {
                out = solve_cached(
                    bv_bin(ctx, BVOp::And, 1, guard_domain, oob));
            }
            if (out.status != SolveOutcome::Unsat && active != guard_domain) {
                out = solve_cached(
                    bv_bin(ctx, BVOp::And, 1, active, oob));
            }
            if (out.status == SolveOutcome::Unsat) {
                ++res.shared_accesses_proven;
            } else if (out.status == SolveOutcome::Sat) {
                std::vector<uint64_t> nvals;
                ctx.evaluate_all(out.model, nvals);
                auto mv = [&](BVNodeId id) { return id < nvals.size() ? nvals[id] : 0ULL; };
                GpuAccessViolation v;
                v.is_shared = true;
                v.is_alignment = false;
                v.region_index = acc.region_index;
                v.tid_x = static_cast<uint32_t>(mv(env.tid[0]));
                v.tid_y = static_cast<uint32_t>(mv(env.tid[1]));
                v.tid_z = static_cast<uint32_t>(mv(env.tid[2]));
                v.ctaid_x = static_cast<uint32_t>(mv(env.ctaid[0]));
                v.ctaid_y = static_cast<uint32_t>(mv(env.ctaid[1]));
                v.ctaid_z = static_cast<uint32_t>(mv(env.ctaid[2]));
                v.offending_index_or_offset = static_cast<int32_t>(static_cast<uint32_t>(mv(acc.elem_index_32)));
                v.bound_limit = count;
                std::ostringstream oss;
                oss << "Shared memory OOB on array " << v.region_index
                    << ": index=" << v.offending_index_or_offset << " (limit=" << count
                    << ") at tid=(" << v.tid_x << "," << v.tid_y << "," << v.tid_z << ")";
                v.description = oss.str();
                res.violations.push_back(std::move(v));
                res.status = EquivStatus::Counterexample;
            } else if (res.status == EquivStatus::ProvenEquivalent) {
                res.status = EquivStatus::Unknown;
            }
            record_inst_outcome(acc, align_ok && out.status == SolveOutcome::Unsat);
        } else {
            if (!acc.addr_resolved) {
                if (opts.check_global_bounds && res.status == EquivStatus::ProvenEquivalent) {
                    res.status = EquivStatus::Unknown;
                    if (res.diagnostic.empty()) res.diagnostic = "Unresolved global pointer base in bounds check";
                }
                record_inst_outcome(acc, false);
                continue;
            }
            const GpuBufferSpec* bspec = find_buffer_spec(acc.region_index);
            BVNodeId byte_off = acc.byte_offset_64 ? acc.byte_offset_64 : bv_const(ctx, 64, 0);
            if (try_prove_global_access_algebraic(
                    ctx, light_domain, guard_domain, active, byte_off, acc.access_bytes, bspec, env, div_pairs, opts.max_sat_conflicts)) {
                ++res.global_accesses_proven;
                record_inst_outcome(acc, align_ok);
                continue;
            }

            BVNodeId neg_off = bv_bin(ctx, BVOp::Slt, 1, byte_off, bv_const(ctx, 64, 0));
            BVNodeId oob = neg_off;
            BVNodeId cap_node = 0;

            if (bspec) {
                cap_node = build_buffer_capacity_64(ctx, *bspec, env);
                if (cap_node != 0) {
                    BVNodeId end_off = bv_bin(ctx, BVOp::Add, 64, byte_off, bv_const(ctx, 64, acc.access_bytes));
                    BVNodeId past_end = bv_bin(ctx, BVOp::Ugt, 1, end_off, cap_node);
                    BVNodeId start_past = bv_bin(ctx, BVOp::Uge, 1, byte_off, cap_node);
                    oob = bv_bin(ctx, BVOp::Or, 1, oob, bv_bin(ctx, BVOp::Or, 1, past_end, start_past));
                }
            }

            SolveOutcome out = solve_nonzero(
                ctx, bv_bin(ctx, BVOp::And, 1, with_div_guards(guard_domain), oob), opts.max_sat_conflicts);
            if (out.status != SolveOutcome::Unsat && active != guard_domain) {
                out = solve_nonzero(
                    ctx, bv_bin(ctx, BVOp::And, 1, with_div_guards(active), oob), opts.max_sat_conflicts);
            }
            bool bounds_ok = false;
            if (out.status == SolveOutcome::Unsat) {
                if (cap_node == 0 && opts.check_global_bounds) {
                    if (res.status == EquivStatus::ProvenEquivalent) {
                        res.status = EquivStatus::Unknown;
                        if (res.diagnostic.empty()) {
                            res.diagnostic = "Missing GpuBufferSpec capacity for parameter " +
                                             std::to_string(acc.region_index);
                        }
                    }
                } else {
                    ++res.global_accesses_proven;
                    bounds_ok = true;
                }
            } else if (out.status == SolveOutcome::Sat) {
                std::vector<uint64_t> nvals;
                ctx.evaluate_all(out.model, nvals);
                auto mv = [&](BVNodeId id) { return id < nvals.size() ? nvals[id] : 0ULL; };
                GpuAccessViolation v;
                v.is_shared = false;
                v.is_alignment = false;
                v.region_index = acc.region_index == UINT32_MAX ? 0 : acc.region_index;
                v.tid_x = static_cast<uint32_t>(mv(env.tid[0]));
                v.tid_y = static_cast<uint32_t>(mv(env.tid[1]));
                v.tid_z = static_cast<uint32_t>(mv(env.tid[2]));
                v.ctaid_x = static_cast<uint32_t>(mv(env.ctaid[0]));
                v.ctaid_y = static_cast<uint32_t>(mv(env.ctaid[1]));
                v.ctaid_z = static_cast<uint32_t>(mv(env.ctaid[2]));
                v.offending_index_or_offset = static_cast<int64_t>(mv(byte_off));
                v.bound_limit = cap_node ? mv(cap_node) : 0;
                std::ostringstream oss;
                oss << "Global buffer OOB on param " << v.region_index
                    << ": byte_offset=" << v.offending_index_or_offset
                    << " + " << acc.access_bytes << " > capacity=" << v.bound_limit
                    << " at tid=(" << v.tid_x << "," << v.tid_y << "," << v.tid_z
                    << ") ctaid=(" << v.ctaid_x << "," << v.ctaid_y << "," << v.ctaid_z << ")";
                v.description = oss.str();
                res.violations.push_back(std::move(v));
                res.status = EquivStatus::Counterexample;
            } else if (res.status == EquivStatus::ProvenEquivalent) {
                res.status = EquivStatus::Unknown;
            }
            record_inst_outcome(acc, align_ok && bounds_ok);
        }
    }

    bool trace_complete_and_loops_ok = true;
    if (!(bv_node(ctx, trace.div_zero_safe).op == BVOp::Const &&
          bv_node(ctx, trace.div_zero_safe).imm == 1)) {
        BVNodeId bad_div = bv_bin(ctx, BVOp::And, 1,
            bv_bin(ctx, BVOp::And, 1, with_div_guards(light_domain), trace.domain_assumption),
            bv_un(ctx, BVOp::Not, 1, trace.div_zero_safe));
        SolveOutcome div_out = solve_cached(bad_div);
        if (div_out.status == SolveOutcome::Sat) {
            std::vector<uint64_t> nvals;
            ctx.evaluate_all(div_out.model, nvals);
            auto mv = [&](BVNodeId id) { return id < nvals.size() ? nvals[id] : 0ULL; };
            GpuAccessViolation v;
            v.is_shared = false;
            v.is_alignment = false;
            v.tid_x = static_cast<uint32_t>(mv(env.tid[0]));
            v.tid_y = static_cast<uint32_t>(mv(env.tid[1]));
            v.tid_z = static_cast<uint32_t>(mv(env.tid[2]));
            v.ctaid_x = static_cast<uint32_t>(mv(env.ctaid[0]));
            v.ctaid_y = static_cast<uint32_t>(mv(env.ctaid[1]));
            v.ctaid_z = static_cast<uint32_t>(mv(env.ctaid[2]));
            v.description = "Reachable integer division or modulo by zero in GPU kernel";
            res.violations.push_back(std::move(v));
            res.status = EquivStatus::Counterexample;
            trace_complete_and_loops_ok = false;
        } else if (div_out.status != SolveOutcome::Unsat) {
            if (res.status == EquivStatus::ProvenEquivalent) {
                res.status = EquivStatus::Unknown;
                if (res.diagnostic.empty()) {
                    res.diagnostic = "GPU kernel division-by-zero safety could not be proven";
                }
            }
            trace_complete_and_loops_ok = false;
        }
    }

    if (!trace.loop_obligations.empty() && res.status == EquivStatus::ProvenEquivalent) {
        std::string ob_diag;
        BVNodeId ob_domain = with_div_guards(
            bv_bin(ctx, BVOp::And, 1, light_domain, trace.domain_assumption));
        if (!verify_loop_obligations(ctx, ob_domain, trace.loop_obligations, opts.max_sat_conflicts, ob_diag)) {
            res.status = EquivStatus::Unknown;
            if (res.diagnostic.empty()) res.diagnostic = std::move(ob_diag);
            trace_complete_and_loops_ok = false;
        }
    }

    bool has_local_access = false;
    for (const auto& acc : trace.accesses) {
        if (acc.is_local) { has_local_access = true; break; }
    }
    if ((opts.check_global_bounds || has_static_shared || has_local_access) &&
        res.status == EquivStatus::ProvenEquivalent &&
        !(bv_node(ctx, trace.completed).op == BVOp::Const && bv_node(ctx, trace.completed).imm == 1)) {
        BVNodeId trunc = bv_bin(ctx, BVOp::And, 1,
            bv_bin(ctx, BVOp::And, 1, with_div_guards(light_domain), trace.domain_assumption),
            bv_un(ctx, BVOp::Not, 1, trace.completed));
        if (solve_nonzero(ctx, trunc, opts.max_sat_conflicts).status != SolveOutcome::Unsat) {
            res.status = EquivStatus::Unknown;
            res.diagnostic = "GPU memory safety proof truncated at loop_unroll_bound";
            trace_complete_and_loops_ok = false;
        }
    }

    for (const Instruction* inst : inst_order) {
        if (trace_complete_and_loops_ok && inst_all_ok[inst]) {
            res.proven_mir_accesses.push_back(inst);
        } else {
            res.unproven_mir_accesses.push_back(inst);
        }
    }

    if (!res.violations.empty()) {
        res.diagnostic = res.violations.front().description;
    }
    return res;
}

} // namespace brass::verify
