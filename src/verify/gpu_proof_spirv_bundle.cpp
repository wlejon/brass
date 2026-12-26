#include <brass/verify/gpu_proof_receipt.hpp>
#include "gpu_proof_bundle_internal.hpp"
#include <brass/target/spirv/spirv_binary_reader.hpp>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace brass::verify {

namespace {

struct SpirvEquivVc {
    std::string name;
    BVNodeId bad_cond = 0;
};

bool stores_identically_equal(
    const std::vector<GpuSymStore>& a,
    const std::vector<GpuSymStore>& b
) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].guard != b[i].guard || a[i].addr != b[i].addr ||
            a[i].num_bytes != b[i].num_bytes || a[i].val != b[i].val) {
            return false;
        }
    }
    return true;
}

bool check_spirv_module_strict(
    const spirv::Module& mod,
    const Function& mir_fn,
    const GpuProverOptions& eff,
    std::string& err_out
) {
    // C2: Require exactly one entry point matching contract stage so unverified
    // secondary entry points or cross-stage binaries cannot be smuggled in.
    if (mod.entry_points.size() != 1) {
        err_out = "SPIR-V binary must declare exactly one OpEntryPoint (found " +
                  std::to_string(mod.entry_points.size()) + ")";
        return false;
    }
    const spv::ExecutionModel want_model =
        (eff.stage == GpuShaderStage::Vertex)   ? spv::ExecutionModelVertex
      : (eff.stage == GpuShaderStage::Fragment) ? spv::ExecutionModelFragment
                                                : spv::ExecutionModelGLCompute;
    if (mod.entry_points[0].model != want_model) {
        err_out = "SPIR-V OpEntryPoint ExecutionModel does not match contract stage";
        return false;
    }
    const spirv::Id entry_id = mod.entry_points[0].function;

    // C3: Reject BuiltInWorkgroupSize and SpecId decorations as well as
    // specialization constants, which can override workgroup size or branch
    // conditions at Vulkan pipeline creation time.
    for (const auto& ann : mod.annotations) {
        if (ann.op == spv::OpDecorate && ann.operands.size() >= 2) {
            const uint32_t dec = ann.operands[1].value;
            if (dec == spv::DecorationSpecId) {
                err_out = "SPIR-V binary with DecorationSpecId is not allowed in certified bundle";
                return false;
            }
            if (dec == spv::DecorationBuiltIn && ann.operands.size() >= 3 &&
                ann.operands[2].value == spv::BuiltInWorkgroupSize) {
                err_out = "SPIR-V binary with BuiltInWorkgroupSize override is not allowed in certified bundle";
                return false;
            }
        }
    }
    for (const auto& g : mod.globals) {
        if (g.op == spv::OpSpecConstant || g.op == spv::OpSpecConstantTrue ||
            g.op == spv::OpSpecConstantFalse || g.op == spv::OpSpecConstantComposite ||
            g.op == spv::OpSpecConstantOp) {
            err_out = "SPIR-V specialization constants are not allowed in certified bundle";
            return false;
        }
    }

    // Stage-specific execution mode allowlist (C3): reject all OpExecutionModeId
    // and any unlisted OpExecutionMode so shaders cannot smuggle DepthGreater,
    // DepthUnchanged, EarlyFragmentTests, PixelCenterInteger, OriginLowerLeft, etc.
    bool found_local_size = false;
    bool found_origin_upper_left = false;
    bool found_depth_replacing = false;
    bool found_depth_less = false;
    for (const auto& em : mod.execution_modes) {
        if (em.op == spv::OpExecutionModeId) {
            err_out = "SPIR-V OpExecutionModeId is not allowed in certified bundle";
            return false;
        }
        if (em.op != spv::OpExecutionMode || em.operands.size() < 2) {
            err_out = "Malformed SPIR-V OpExecutionMode in certified bundle";
            return false;
        }
        if (em.operands[0].value != entry_id) {
            err_out = "SPIR-V OpExecutionMode does not target the single OpEntryPoint";
            return false;
        }
        const uint32_t mode = em.operands[1].value;
        if (mode == spv::ExecutionModeSignedZeroInfNanPreserve) {
            continue;
        }
        if (eff.stage == GpuShaderStage::Compute) {
            if (mode == spv::ExecutionModeLocalSize) {
                if (em.operands.size() < 5) {
                    err_out = "Malformed SPIR-V ExecutionModeLocalSize";
                    return false;
                }
                found_local_size = true;
                const uint32_t lx = em.operands[2].value;
                const uint32_t ly = em.operands[3].value;
                const uint32_t lz = em.operands[4].value;
                if (lx != eff.local_size_x || ly != eff.local_size_y || lz != eff.local_size_z) {
                    err_out = "SPIR-V ExecutionModeLocalSize (" + std::to_string(lx) + "," +
                              std::to_string(ly) + "," + std::to_string(lz) +
                              ") disagrees with contract local_size (" + std::to_string(eff.local_size_x) +
                              "," + std::to_string(eff.local_size_y) + "," +
                              std::to_string(eff.local_size_z) + ")";
                    return false;
                }
            } else {
                err_out = "Disallowed Compute SPIR-V ExecutionMode " + std::to_string(mode) + " in certified bundle";
                return false;
            }
        } else if (eff.stage == GpuShaderStage::Vertex) {
            err_out = "Disallowed Vertex SPIR-V ExecutionMode " + std::to_string(mode) + " in certified bundle";
            return false;
        } else if (eff.stage == GpuShaderStage::Fragment) {
            if (mode == spv::ExecutionModeOriginUpperLeft) {
                found_origin_upper_left = true;
            } else if (mode == spv::ExecutionModeDepthReplacing) {
                found_depth_replacing = true;
            } else if (mode == spv::ExecutionModeDepthLess) {
                found_depth_less = true;
            } else if (mode == spv::ExecutionModeOriginLowerLeft) {
                err_out = "SPIR-V ExecutionModeOriginLowerLeft is not allowed in certified bundle";
                return false;
            } else {
                err_out = "Disallowed Fragment SPIR-V ExecutionMode " + std::to_string(mode) + " in certified bundle";
                return false;
            }
        }
    }
    if (eff.stage == GpuShaderStage::Compute && !found_local_size) {
        err_out = "SPIR-V binary missing ExecutionModeLocalSize for OpEntryPoint";
        return false;
    }
    if (eff.stage == GpuShaderStage::Fragment) {
        if (!found_origin_upper_left) {
            err_out = "Fragment SPIR-V binary missing ExecutionModeOriginUpperLeft";
            return false;
        }
        bool mir_depth = false;
        bool mir_depth_less = false;
        for (const BasicBlock* bb : mir_fn.blocks()) {
            if (!bb) continue;
            for (const Instruction* inst : *bb) {
                if (!inst || inst->opcode() != Opcode::call) continue;
                if (inst->symbol() == "spirv_set_frag_depth") mir_depth = true;
                else if (inst->symbol() == "spirv_set_frag_depth_less") {
                    mir_depth = true;
                    mir_depth_less = true;
                }
            }
        }
        if (found_depth_replacing != mir_depth) {
            err_out = "Fragment SPIR-V ExecutionModeDepthReplacing disagrees with MIR frag-depth writes";
            return false;
        }
        if (found_depth_less != mir_depth_less) {
            err_out = "Fragment SPIR-V ExecutionModeDepthLess disagrees with MIR spirv_set_frag_depth_less";
            return false;
        }
    }
    return true;
}

bool emit_spirv_access_safety_vcs(
    BVContext& ctx,
    const GpuSymEnv& env,
    const GpuExecTrace& spv_trace,
    const GpuProverOptions& eff,
    BVNodeId spv_domain,
    std::vector<SpirvEquivVc>& out_vcs,
    std::string& err_out
) {
    auto find_buffer_spec = [&](uint32_t param_idx) -> const GpuBufferSpec* {
        for (const auto& b : eff.buffers) {
            if (b.param_index == param_idx) return &b;
        }
        if (eff.buffers.size() == 1 && param_idx == UINT32_MAX) {
            return &eff.buffers[0];
        }
        return nullptr;
    };

    for (size_t i = 0; i < spv_trace.accesses.size(); ++i) {
        const auto& acc = spv_trace.accesses[i];
        BVNodeId active = bv_bin(ctx, BVOp::And, 1, spv_domain, acc.guard);

        // 1. Alignment VC for SPIR-V access
        if (acc.required_align > 1) {
            if (!std::has_single_bit(acc.required_align)) {
                err_out = "non-power-of-two SPIR-V access alignment at access " + std::to_string(i);
                return false;
            }
            if (!acc.is_shared) {
                if (!acc.addr_resolved) {
                    err_out = "unresolved SPIR-V global pointer alignment at access " + std::to_string(i);
                    return false;
                }
                const GpuBufferSpec* align_spec = find_buffer_spec(acc.region_index);
                if (!align_spec) {
                    err_out = "missing GpuBufferSpec for SPIR-V alignment at access " + std::to_string(i);
                    return false;
                }
                if (align_spec->base_alignment < acc.required_align ||
                    (align_spec->base_alignment % acc.required_align) != 0) {
                    err_out = "buffer base alignment incompatible with SPIR-V access alignment at access " +
                              std::to_string(i);
                    return false;
                }
            }
            BVNodeId off64 = acc.byte_offset_64 ? acc.byte_offset_64 : bv_const(ctx, 64, 0);
            uint64_t mask = static_cast<uint64_t>(acc.required_align - 1);
            BVNodeId misalign = bv_bin(ctx, BVOp::Ne, 1,
                bv_bin(ctx, BVOp::And, 64, off64, bv_const(ctx, 64, mask)),
                bv_const(ctx, 64, 0));
            BVNodeId bad = bv_bin(ctx, BVOp::And, 1, active, misalign);
            out_vcs.push_back(SpirvEquivVc{"spirv.access[" + std::to_string(i) + "].align", bad});
        }

        // 2. Bounds VC for SPIR-V access (catches OOB loads, self-overwriting OOB stores,
        //    undersized Workgroup shared OpTypeArray declarations, and OOB local stack arrays!)
        if (acc.is_local) {
            if (acc.local_byte_size == 0) {
                err_out = "SPIR-V local stack access of unknown byte size at access " + std::to_string(i);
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
            out_vcs.push_back(SpirvEquivVc{"spirv.access[" + std::to_string(i) + "].local_bounds", bad});
        } else if (acc.is_shared) {
            if (acc.shared_elem_count == 0) {
                err_out = "SPIR-V shared memory access to array of unknown length at access " + std::to_string(i);
                return false;
            }
            BVNodeId oob = bv_bin(ctx, BVOp::Uge, 1, acc.elem_index_32, bv_const(ctx, 32, acc.shared_elem_count));
            BVNodeId bad = bv_bin(ctx, BVOp::And, 1, active, oob);
            out_vcs.push_back(SpirvEquivVc{"spirv.access[" + std::to_string(i) + "].shared_bounds", bad});
        } else {
            if (!acc.addr_resolved) {
                err_out = "unresolved SPIR-V global pointer base at access " + std::to_string(i);
                return false;
            }
            const GpuBufferSpec* bspec = find_buffer_spec(acc.region_index);
            if (!bspec) {
                err_out = "missing GpuBufferSpec for SPIR-V global access param " + std::to_string(acc.region_index);
                return false;
            }
            BVNodeId cap_node = build_buffer_capacity_64(ctx, *bspec, env);
            if (cap_node == 0) {
                err_out = "missing GpuBufferSpec capacity for SPIR-V global access param " +
                          std::to_string(acc.region_index);
                return false;
            }
            BVNodeId byte_off = acc.byte_offset_64 ? acc.byte_offset_64 : bv_const(ctx, 64, 0);
            BVNodeId neg_off = bv_bin(ctx, BVOp::Slt, 1, byte_off, bv_const(ctx, 64, 0));
            BVNodeId end_off = bv_bin(ctx, BVOp::Add, 64, byte_off, bv_const(ctx, 64, acc.access_bytes));
            BVNodeId past_end = bv_bin(ctx, BVOp::Ugt, 1, end_off, cap_node);
            BVNodeId start_past = bv_bin(ctx, BVOp::Uge, 1, byte_off, cap_node);
            BVNodeId oob = bv_bin(ctx, BVOp::Or, 1, neg_off, bv_bin(ctx, BVOp::Or, 1, past_end, start_past));
            BVNodeId bad = bv_bin(ctx, BVOp::And, 1, active, oob);
            out_vcs.push_back(SpirvEquivVc{"spirv.access[" + std::to_string(i) + "].global_bounds", bad});
        }
    }
    return true;
}

bool extract_mir_spirv_equiv_vcs(
    BVContext& ctx,
    const Function& mir_fn,
    std::span<const uint32_t> spirv_words,
    const GpuProverOptions& eff,
    std::vector<SpirvEquivVc>& out_vcs,
    std::string& err_out,
    const std::vector<GpuVcProofRecord>* verify_records = nullptr
) {
    spirv::Module spv_mod;
    std::string spv_err;
    if (!spirv::parse_binary(spirv_words, spv_mod, &spv_err)) {
        err_out = "SPIR-V binary parse failed: " + spv_err;
        return false;
    }
    if (!spirv::verify_spirv_structural(spv_mod, &spv_err)) {
        err_out = "SPIR-V structural verification failed: " + spv_err;
        return false;
    }
    if (!check_spirv_module_strict(spv_mod, mir_fn, eff, err_out)) {
        return false;
    }

    GpuSymEnv env;
    uint32_t fixed_ntid[3] = {eff.local_size_x, eff.local_size_y, eff.local_size_z};
    uint32_t max_cta[3] = {eff.grid_size_x, eff.grid_size_y, eff.grid_size_z};
    init_gpu_sym_env(ctx, env, mir_fn.param_types(), "", fixed_ntid, fixed_ntid, max_cta);
    env.stage = eff.stage;
    env.abstract_uf = false;
    env.inductive_loops = false;
    env.forbid_solver_rewrites = true;
    env.record_shared_atomics = true;

    EquivOptions eq_opts;
    eq_opts.loop_unroll_bound = eff.loop_unroll_bound;
    eq_opts.max_paths = eff.max_paths;
    eq_opts.max_sat_conflicts = eff.max_sat_conflicts;
    eq_opts.max_term_nodes = eff.max_term_nodes;

    const BVNodeId base_domain = gpu_bundle_detail::build_gpu_domain_constraints(ctx, env, eff);
    uint32_t uf_cong_seq = 0;
    uint32_t uf_cong_attempts = 0;
    std::unordered_map<BVNodeId, bool> uf_cong_cache;
    env.uf_certify_args_eq = [&](BVNodeId args_ne) -> bool {
        auto it = uf_cong_cache.find(args_ne);
        if (it != uf_cong_cache.end()) return it->second;
        if (uf_cong_attempts >= 48u || uf_cong_seq >= 32u) return false;
        const std::string vc_name = "spirv_equiv.uf_cong[" + std::to_string(uf_cong_seq) + "]";
        BVNodeId bad = bv_bin(ctx, BVOp::And, 1, base_domain, args_ne);
        bool ok = false;
        if (verify_records) {
            // Zero-SAT verifier replay: accept lemma iff bundle carries matching
            // vc_name + SMT2 SHA-256 (its LRAT proof is verified in the main loop).
            const size_t idx = out_vcs.size();
            if (idx < verify_records->size() && (*verify_records)[idx].vc_name == vc_name) {
                ok = ((*verify_records)[idx].vc_smt2_sha256 == sha256_string(ctx.export_smt2(bad)));
            }
        } else {
            ++uf_cong_attempts;
            // One given up on leaves the two calls unrelated, and what is
            // made of them then differs in a model no run has.
            ok = (solve_nonzero(ctx, bad, 20000).status == SolveOutcome::Unsat);
        }
        uf_cong_cache[args_ne] = ok;
        if (ok) {
            ++uf_cong_seq;
            out_vcs.push_back(SpirvEquivVc{vc_name, bad});
        }
        return ok;
    };

    GpuExecTrace mir_trace = execute_gpu_mir(ctx, mir_fn, env, eq_opts);
    env.begin_uf_phase2();
    GpuExecTrace spv_trace = execute_gpu_spirv(ctx, spv_mod, env, eq_opts);
    env.uf_certify_args_eq = nullptr;
    if (!mir_trace.supported || !spv_trace.supported) {
        err_out = !mir_trace.supported
            ? (mir_trace.error_msg.empty() ? "MIR symbolic execution unsupported" : mir_trace.error_msg)
            : (spv_trace.error_msg.empty() ? "SPIR-V symbolic execution unsupported" : spv_trace.error_msg);
        return false;
    }
    if (!mir_trace.loop_obligations.empty() || !spv_trace.loop_obligations.empty()) {
        err_out = "inductive loop obligations are not supported in MIR<->SPIR-V proof bundle";
        return false;
    }

    // 1. Explicit division-by-zero proof obligation (never conjoin div_zero_safe silently)
    BVNodeId both_div_safe = bv_bin(ctx, BVOp::And, 1, mir_trace.div_zero_safe, spv_trace.div_zero_safe);
    if (!gpu_bundle_detail::is_const_one(ctx, both_div_safe)) {
        BVNodeId bad_div = bv_bin(ctx, BVOp::And, 1, base_domain, bv_un(ctx, BVOp::Not, 1, both_div_safe));
        out_vcs.push_back(SpirvEquivVc{"spirv_equiv.no_div_zero", bad_div});
    }

    // 2. Direct SPIR-V binary memory & shared-array safety VCs (C1)
    BVNodeId spv_domain = bv_bin(ctx, BVOp::And, 1, base_domain, spv_trace.completed);
    if (!emit_spirv_access_safety_vcs(ctx, env, spv_trace, eff, spv_domain, out_vcs, err_out)) {
        return false;
    }

    // 3. Trace semantic equivalence (traps, barriers/collectives, global & shared memory stores)
    BVNodeId both_done = bv_bin(ctx, BVOp::And, 1, mir_trace.completed, spv_trace.completed);
    BVNodeId domain = bv_bin(ctx, BVOp::And, 1, base_domain, both_done);

    BVNodeId trap_diff = bv_bin(ctx, BVOp::Xor, 1, mir_trace.trapped, spv_trace.trapped);
    BVNodeId no_trap = bv_un(ctx, BVOp::Not, 1, bv_bin(ctx, BVOp::Or, 1, mir_trace.trapped, spv_trace.trapped));

    BVNodeId bar_diff = bv_false(ctx);
    const size_t min_bars = std::min(mir_trace.barriers.size(), spv_trace.barriers.size());
    for (size_t i = 0; i < min_bars; ++i) {
        const auto& ba = mir_trace.barriers[i];
        const auto& bb = spv_trace.barriers[i];
        if (ba.is_subgroup_collective != bb.is_subgroup_collective) {
            bar_diff = bv_bin(ctx, BVOp::Or, 1, bar_diff,
                bv_bin(ctx, BVOp::Or, 1, ba.reach_cond, bb.reach_cond));
        } else {
            bar_diff = bv_bin(ctx, BVOp::Or, 1, bar_diff,
                bv_bin(ctx, BVOp::Xor, 1, ba.reach_cond, bb.reach_cond));
        }
    }
    for (size_t i = min_bars; i < mir_trace.barriers.size(); ++i) {
        bar_diff = bv_bin(ctx, BVOp::Or, 1, bar_diff, mir_trace.barriers[i].reach_cond);
    }
    for (size_t i = min_bars; i < spv_trace.barriers.size(); ++i) {
        bar_diff = bv_bin(ctx, BVOp::Or, 1, bar_diff, spv_trace.barriers[i].reach_cond);
    }

    auto is_const_zero = [&](BVNodeId id) -> bool {
        return id < ctx.nodes().size() && ctx.nodes()[id].op == BVOp::Const && ctx.nodes()[id].imm == 0;
    };
    const BVNodeId live_dom = bv_bin(ctx, BVOp::And, 1, domain, no_trap);
    const size_t vc_start = out_vcs.size();

    auto emit_if_nonzero = [&](std::string name, BVNodeId cond) {
        if (!is_const_zero(cond)) {
            out_vcs.push_back(SpirvEquivVc{std::move(name), cond});
        }
    };

    emit_if_nonzero("spirv_equiv.trap", bv_bin(ctx, BVOp::And, 1, domain, trap_diff));
    emit_if_nonzero("spirv_equiv.barriers", bv_bin(ctx, BVOp::And, 1, live_dom, bar_diff));

    auto emit_stores_diff = [&](bool is_shared,
                                const std::vector<GpuSymStore>& a,
                                const std::vector<GpuSymStore>& b,
                                const char* pfx,
                                const char* probe_name) {
        if (stores_identically_equal(a, b)) return;
        // When both traces emit the exact same number of stores with matching
        // widths, lockstep per-store (guard, addr, val) equality strictly implies
        // final memory equality at every address (100% sound) and splits complex
        // multi-store kernels into small independently LRAT-certified VCs.
        bool same_widths = (a.size() == b.size());
        for (size_t i = 0; same_widths && i < a.size(); ++i) {
            if (a[i].num_bytes != b[i].num_bytes ||
                ctx.width(a[i].val) != ctx.width(b[i].val) ||
                ctx.width(a[i].addr) != ctx.width(b[i].addr)) {
                same_widths = false;
            }
        }
        if (same_widths) {
            for (size_t i = 0; i < a.size(); ++i) {
                if (a[i].guard == b[i].guard && a[i].addr == b[i].addr && a[i].val == b[i].val) continue;
                const std::string spfx = std::string("spirv_equiv.") + pfx + "[" + std::to_string(i) + "]";
                if (a[i].guard != b[i].guard) {
                    BVNodeId gdiff = bv_bin(ctx, BVOp::Xor, 1, a[i].guard, b[i].guard);
                    emit_if_nonzero(spfx + ".guard", bv_bin(ctx, BVOp::And, 1, live_dom, gdiff));
                }
                BVNodeId active_st = bv_bin(ctx, BVOp::And, 1, live_dom, a[i].guard);
                if (a[i].addr != b[i].addr) {
                    BVNodeId adiff = bv_bin(ctx, BVOp::Ne, 1, a[i].addr, b[i].addr);
                    emit_if_nonzero(spfx + ".addr", bv_bin(ctx, BVOp::And, 1, active_st, adiff));
                }
                if (a[i].val != b[i].val) {
                    BVNodeId vdiff = bv_bin(ctx, BVOp::Ne, 1, a[i].val, b[i].val);
                    emit_if_nonzero(spfx + ".val", bv_bin(ctx, BVOp::And, 1, active_st, vdiff));
                }
            }
            return;
        }
        BVNodeId probe_addr = ctx.make_var(probe_name, 64);
        BVNodeId ra = env.read_mem(ctx, is_shared, a, probe_addr, 1);
        BVNodeId rb = env.read_mem(ctx, is_shared, b, probe_addr, 1);
        emit_if_nonzero(
            std::string("spirv_equiv.") + pfx,
            bv_bin(ctx, BVOp::And, 1, live_dom, bv_bin(ctx, BVOp::Ne, 1, ra, rb)));
    };

    emit_stores_diff(false, mir_trace.global_stores, spv_trace.global_stores, "gstore", "gpu_probe_gaddr");
    emit_stores_diff(true, mir_trace.shared_stores, spv_trace.shared_stores, "sstore", "gpu_probe_saddr");

    BVNodeId atom_diff = build_gpu_atomics_diff(ctx, mir_trace.atomics, spv_trace.atomics);
    emit_if_nonzero("spirv_equiv.atomics", bv_bin(ctx, BVOp::And, 1, live_dom, atom_diff));

    if (out_vcs.size() == vc_start) {
        out_vcs.push_back(SpirvEquivVc{"spirv_equiv.trace_diff", bv_false(ctx)});
    }

    // 4. Loop/trace completion VC
    if (!gpu_bundle_detail::is_const_one(ctx, both_done)) {
        BVNodeId trunc = bv_bin(ctx, BVOp::And, 1, base_domain, bv_un(ctx, BVOp::Not, 1, both_done));
        out_vcs.push_back(SpirvEquivVc{"spirv_equiv.complete", trunc});
    }
    return true;
}

bool fail_spirv_bundle(std::string* err_out, const std::string& msg) {
    if (err_out) *err_out = msg;
    return false;
}

} // namespace

GpuCertifiedBundle issue_gpu_mir_spirv_proof_bundle(
    const Function& mir_fn,
    std::span<const uint32_t> spirv_words,
    const GpuKernelContract& contract,
    const GpuProverOptions& opts
) {
    GpuCertifiedBundle bundle = issue_gpu_mir_proof_bundle(mir_fn, spirv_words, contract, opts);
    if (!bundle.proven) {
        return bundle;
    }

    const GpuProverOptions eff = gpu_bundle_detail::canonicalize_opts_from_contract(contract, opts);
    BVContext eq_ctx;
    std::vector<SpirvEquivVc> eq_vcs;
    if (!extract_mir_spirv_equiv_vcs(eq_ctx, mir_fn, spirv_words, eff, eq_vcs, bundle.diagnostic)) {
        bundle.proven = false;
        return bundle;
    }

    CertifiedSolveOptions copts;
    copts.max_sat_conflicts = eff.max_sat_conflicts;
    copts.require_checked_proof = true;
    copts.retain_sat_proof = true;
    copts.prefer_lrat_only = true;

    for (const auto& vc : eq_vcs) {
        GpuVcProofRecord rec;
        rec.vc_name = vc.name;
        rec.vc_smt2_sha256 = sha256_string(eq_ctx.export_smt2(vc.bad_cond));
        CertifiedSolveOutcome cso = solve_nonzero_certified(eq_ctx, vc.bad_cond, copts);
        if (cso.status != SolveOutcome::Unsat || !cso.independently_verified) {
            bundle.proven = false;
            bundle.spirv_equiv_proven = false;
            const char* st_str = (cso.status == SolveOutcome::Sat) ? "Sat"
                               : (cso.status == SolveOutcome::Unsat) ? "Unsat(unverified)"
                               : "Unknown/budget";
            bundle.diagnostic = "MIR<->SPIR-V VC '" + vc.name + "' was not certified Unsat (" + st_str + ")";
            return bundle;
        }
        rec.cert_kind = cso.cert_kind;
        if (cso.cert_kind == ProofCertificateKind::LratSatProof) {
            rec.sat_proof = canonicalize_sat_proof(cso.sat_proof);
            rec.cnf_sha256 = sha256_string(export_dimacs_cnf(rec.sat_proof));
        } else if (cso.cert_kind != ProofCertificateKind::ConstantFalse) {
            bundle.proven = false;
            bundle.spirv_equiv_proven = false;
            bundle.diagnostic = "MIR<->SPIR-V VC '" + vc.name + "' produced unexpected certificate kind";
            return bundle;
        }
        bundle.spirv_equiv_records.push_back(std::move(rec));
    }

    bundle.spirv_equiv_bundle_sha256 = sha256_gpu_vc_records(bundle.spirv_equiv_records);
    bundle.spirv_equiv_proven = true;
    return bundle;
}

bool verify_gpu_mir_spirv_proof_bundle(
    const Function& mir_fn,
    const GpuCertifiedBundle& bundle,
    std::span<const uint32_t> spirv_words,
    const GpuKernelContract& contract,
    const GpuProverOptions& opts,
    std::string* err_out
) {
    if (!bundle.spirv_equiv_proven) {
        return fail_spirv_bundle(err_out, "GPU certified bundle does not carry MIR<->SPIR-V equivalence proofs");
    }
    if (!verify_gpu_mir_proof_bundle(mir_fn, bundle, spirv_words, contract, opts, err_out)) {
        return false;
    }
    if (bundle.spirv_equiv_bundle_sha256 != sha256_gpu_vc_records(bundle.spirv_equiv_records)) {
        return fail_spirv_bundle(err_out, "GPU certified bundle MIR<->SPIR-V VC records SHA-256 mismatch");
    }

    const GpuProverOptions eff = gpu_bundle_detail::canonicalize_opts_from_contract(contract, opts);
    BVContext eq_ctx;
    std::vector<SpirvEquivVc> eq_vcs;
    std::string extract_err;
    if (!extract_mir_spirv_equiv_vcs(eq_ctx, mir_fn, spirv_words, eff, eq_vcs, extract_err,
                                     &bundle.spirv_equiv_records)) {
        return fail_spirv_bundle(err_out, "failed to re-derive MIR<->SPIR-V VCs: " + extract_err);
    }

    if (bundle.spirv_equiv_records.size() != eq_vcs.size()) {
        return fail_spirv_bundle(err_out,
            "MIR<->SPIR-V VC record count mismatch: bundle has " +
            std::to_string(bundle.spirv_equiv_records.size()) +
            ", kernel requires " + std::to_string(eq_vcs.size()));
    }

    for (size_t i = 0; i < eq_vcs.size(); ++i) {
        if (!gpu_bundle_detail::verify_vc_record_against_node(
                eq_ctx, eq_vcs[i].name, eq_vcs[i].bad_cond, bundle.spirv_equiv_records[i], err_out)) {
            return false;
        }
    }
    return true;
}

} // namespace brass::verify
