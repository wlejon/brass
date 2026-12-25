#include <brass/verify/smt_equiv.hpp>
#include "certified_vc_internal.hpp"
#include "mir_loop_equiv_internal.hpp"
#include "mir_sym_exec.hpp"
#include <brass/mir/function.hpp>
#include <brass/mir/block.hpp>
#include <brass/mir/instruction.hpp>
#include <brass/mir/opcodes.hpp>
#include <algorithm>
#include <cstring>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace brass::verify {

namespace detail {

RuntimeValue bits_to_rv(Type t, uint64_t bits) {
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

void collect_rpo(const BasicBlock* bb,
                 std::unordered_set<const BasicBlock*>& visited,
                 std::vector<const BasicBlock*>& postorder) {
    if (!bb || !visited.insert(bb).second) return;
    if (const Instruction* term = bb->terminator()) {
        switch (term->opcode()) {
            case Opcode::br:
                collect_rpo(term->branch_target().block, visited, postorder);
                break;
            case Opcode::br_if:
                collect_rpo(term->false_target().block, visited, postorder);
                collect_rpo(term->true_target().block, visited, postorder);
                break;
            case Opcode::switch_:
                collect_rpo(term->default_target().block, visited, postorder);
                for (const auto& sc : term->switch_cases()) collect_rpo(sc.target.block, visited, postorder);
                break;
            default: break;
        }
    }
    postorder.push_back(bb);
}

std::vector<const BasicBlock*> find_loop_headers_rpo(const Function& fn) {
    std::vector<const BasicBlock*> headers;
    if (!fn.entry_block()) return headers;
    std::unordered_set<const BasicBlock*> visited;
    std::vector<const BasicBlock*> rpo;
    collect_rpo(fn.entry_block(), visited, rpo);
    std::reverse(rpo.begin(), rpo.end());

    std::unordered_map<const BasicBlock*, size_t> rpo_pos;
    for (size_t i = 0; i < rpo.size(); ++i) rpo_pos[rpo[i]] = i;

    std::unordered_set<const BasicBlock*> is_header;
    for (size_t i = 0; i < rpo.size(); ++i) {
        const BasicBlock* bb = rpo[i];
        for (const BasicBlock* succ : bb->successors()) {
            auto it = rpo_pos.find(succ);
            if (it != rpo_pos.end() && it->second <= i) {
                is_header.insert(succ);
            }
        }
    }
    for (const BasicBlock* bb : rpo) {
        if (is_header.count(bb) > 0) headers.push_back(bb);
    }
    return headers;
}

bool init_fn_sym_params(
    BVContext& ctx,
    const Function& fn,
    std::vector<BVNodeId>& param_vars,
    std::vector<std::vector<BVNodeId>>& param_vec_vars) {
    param_vars.clear();
    param_vec_vars.assign(fn.param_count(), {});
    for (size_t i = 0; i < fn.param_count(); ++i) {
        Type pt = fn.param_type(i);
        if (pt.is_vector()) {
            uint32_t lanes = pt.vector_lanes();
            uint32_t ew = type_bv_width(pt.element_type());
            if (lanes == 0 || ew == 0 || lanes * ew > 256) return false;
            param_vars.push_back(UINT32_MAX);
            std::vector<BVNodeId> vvars(lanes);
            for (uint32_t l = 0; l < lanes; ++l) {
                vvars[l] = ctx.make_var("arg" + std::to_string(i) + "_l" + std::to_string(l),
                                        ew, pt.element_type().is_float());
            }
            param_vec_vars[i] = std::move(vvars);
        } else {
            uint32_t w = type_bv_width(pt);
            if (w == 0) return false;
            param_vars.push_back(ctx.make_var("arg" + std::to_string(i), w, pt.is_float()));
        }
    }
    return true;
}

RuntimeValue extract_model_param(
    const BVContext& ctx,
    const Function& fn,
    size_t i,
    const std::vector<BVNodeId>& param_vars,
    const std::vector<std::vector<BVNodeId>>& param_vec_vars,
    const std::vector<uint64_t>& model) {
    Type pt = fn.param_type(i);
    if (pt.is_vector()) {
        uint8_t bytes[32]{};
        uint32_t lanes = pt.vector_lanes();
        uint32_t ew = type_bv_width(pt.element_type());
        uint32_t eb = (ew >= 8) ? (ew / 8) : 4;
        const auto& vnodes = param_vec_vars[i];
        for (uint32_t l = 0; l < lanes && l < vnodes.size() && (l + 1) * eb <= 32; ++l) {
            uint64_t lb = ctx.eval_concrete(vnodes[l], model);
            std::memcpy(bytes + l * eb, &lb, eb);
        }
        return (lanes * eb > 16) ? RuntimeValue::from_v256(pt, bytes)
                                 : RuntimeValue::from_v128(pt, bytes);
    }
    uint64_t bits = ctx.eval_concrete(param_vars[i], model);
    return bits_to_rv(pt, bits);
}

BVNodeId compare_captured_arg(
    BVContext& ctx,
    Type pt,
    BVNodeId scalar_b,
    BVNodeId scalar_a,
    const std::vector<BVNodeId>& vec_b,
    const std::vector<BVNodeId>& vec_a) {
    if (!pt.is_vector()) {
        return ctx.make_binary(BVOp::Ne, scalar_b, scalar_a, 1);
    }
    uint32_t lanes = pt.vector_lanes();
    BVNodeId any_ne = ctx.make_const(0, 1);
    for (uint32_t l = 0; l < lanes && l < vec_b.size() && l < vec_a.size(); ++l) {
        BVNodeId lne = ctx.make_binary(BVOp::Ne, vec_b[l], vec_a[l], 1);
        any_ne = ctx.make_binary(BVOp::Or, any_ne, lne, 1);
    }
    return any_ne;
}

MergedCapture merge_captured_edges(
    BVContext& ctx,
    const BasicBlock* header,
    const std::vector<SymCapturedEdge>& edges) {

    MergedCapture mc;
    mc.cond = ctx.make_const(0, 1);
    size_t np = header->param_count();
    mc.args.resize(np, 0);
    mc.vec_args.resize(np);
    for (size_t k = 0; k < np; ++k) {
        Type pt = header->param(k)->type();
        if (pt.is_vector()) {
            uint32_t lanes = pt.vector_lanes();
            uint32_t ew = type_bv_width(pt.element_type());
            mc.vec_args[k].assign(lanes, ctx.make_const(0, ew ? ew : 32));
        } else {
            uint32_t w = type_bv_width(pt);
            mc.args[k] = ctx.make_const(0, w ? w : 64);
        }
    }
    for (size_t ei = 0; ei < edges.size(); ++ei) {
        BVNodeId ec = edges[ei].cond;
        mc.cond = ctx.make_binary(BVOp::Or, mc.cond, ec, 1);
        for (size_t k = 0; k < np; ++k) {
            if (header->param(k)->type().is_vector()) {
                if (k < edges[ei].vec_args.size() && !edges[ei].vec_args[k].empty()) {
                    const auto& src = edges[ei].vec_args[k];
                    auto& dst = mc.vec_args[k];
                    for (size_t l = 0; l < dst.size() && l < src.size(); ++l) {
                        dst[l] = (ei == 0) ? src[l] : ctx.make_ite(ec, src[l], dst[l]);
                    }
                }
            } else if (k < edges[ei].args.size()) {
                BVNodeId v = edges[ei].args[k];
                if (v == UINT32_MAX) continue;
                mc.args[k] = (ei == 0) ? v : ctx.make_ite(ec, v, mc.args[k]);
            }
        }
        for (const auto& [val_ptr, node_id] : edges[ei].vals) {
            auto vit = mc.vals.find(val_ptr);
            if (vit == mc.vals.end()) {
                mc.vals[val_ptr] = node_id;
            } else if (vit->second != node_id) {
                vit->second = ctx.make_ite(ec, node_id, vit->second);
            }
        }
        for (const auto& [val_ptr, lanes] : edges[ei].vec_vals) {
            auto vit = mc.vec_vals.find(val_ptr);
            if (vit == mc.vec_vals.end()) {
                mc.vec_vals[val_ptr] = lanes;
            } else {
                for (size_t l = 0; l < vit->second.size() && l < lanes.size(); ++l) {
                    if (vit->second[l] != lanes[l]) {
                        vit->second[l] = ctx.make_ite(ec, lanes[l], vit->second[l]);
                    }
                }
            }
        }
    }
    return mc;
}

MergedCapture merge_captured_edges_for_block(
    BVContext& ctx,
    const BasicBlock* header,
    const std::vector<SymCapturedEdge>& edges) {
    std::vector<SymCapturedEdge> filtered;
    for (const auto& e : edges) {
        if (e.target == header) filtered.push_back(e);
    }
    return merge_captured_edges(ctx, header, filtered);
}

BVNodeId build_region_obs_diff(
    BVContext& ctx,
    BVNodeId domain_cond,
    InitMemEnv& mem_env,
    const SymExecOutput& out_b,
    const SymExecOutput& out_a,
    Type ret_type,
    const EquivOptions& opts,
    bool strict_alloca) {

    BVNodeId diff = ctx.make_const(0, 1);
    if (opts.check_guards) {
        BVNodeId g_ne = ctx.make_binary(BVOp::Xor, out_b.guard_failed, out_a.guard_failed, 1);
        diff = ctx.make_binary(BVOp::Or, diff, ctx.make_binary(BVOp::And, domain_cond, g_ne, 1), 1);

        for (const auto& gb : out_b.guard_exits) {
            for (const auto& ga : out_a.guard_exits) {
                BVNodeId pair_cond = ctx.make_binary(
                    BVOp::And, domain_cond,
                    ctx.make_binary(BVOp::And, gb.fail_cond, ga.fail_cond, 1), 1);
                if (ctx.nodes()[pair_cond].op == BVOp::Const && ctx.nodes()[pair_cond].imm == 0) continue;
                BVNodeId pair_bad = ctx.make_const(0, 1);
                if (gb.resume_id != ga.resume_id || gb.exit_symbol != ga.exit_symbol ||
                    gb.state_vals.size() != ga.state_vals.size()) {
                    pair_bad = pair_cond;
                } else {
                    for (size_t k = 0; k < gb.state_vals.size(); ++k) {
                        if (gb.state_types[k] != ga.state_types[k] ||
                            ctx.width(gb.state_vals[k]) != ctx.width(ga.state_vals[k])) {
                            pair_bad = pair_cond;
                            break;
                        }
                        BVNodeId v_ne = ctx.make_binary(BVOp::Ne, gb.state_vals[k], ga.state_vals[k], 1);
                        pair_bad = ctx.make_binary(BVOp::Or, pair_bad,
                                                   ctx.make_binary(BVOp::And, pair_cond, v_ne, 1), 1);
                    }
                }
                diff = ctx.make_binary(BVOp::Or, diff, pair_bad, 1);
            }
        }
    }

    BVNodeId no_guard = ctx.make_binary(
        BVOp::And, domain_cond,
        ctx.make_binary(BVOp::And,
                        ctx.make_unary(BVOp::Not, out_b.guard_failed, 1),
                        ctx.make_unary(BVOp::Not, out_a.guard_failed, 1), 1), 1);

    BVNodeId t_ne = ctx.make_binary(BVOp::Xor, out_b.trapped, out_a.trapped, 1);
    diff = ctx.make_binary(BVOp::Or, diff, ctx.make_binary(BVOp::And, no_guard, t_ne, 1), 1);

    BVNodeId no_trap = ctx.make_binary(
        BVOp::And, no_guard,
        ctx.make_binary(BVOp::And,
                        ctx.make_unary(BVOp::Not, out_b.trapped, 1),
                        ctx.make_unary(BVOp::Not, out_a.trapped, 1), 1), 1);

    BVNodeId ret_cond_ne = ctx.make_binary(BVOp::Xor, out_b.returned, out_a.returned, 1);
    diff = ctx.make_binary(BVOp::Or, diff, ctx.make_binary(BVOp::And, no_trap, ret_cond_ne, 1), 1);

    BVNodeId both_ret = ctx.make_binary(
        BVOp::And, no_trap,
        ctx.make_binary(BVOp::And, out_b.returned, out_a.returned, 1), 1);

    if (!ret_type.is_void()) {
        if (ret_type.is_vector()) {
            uint32_t lanes = ret_type.vector_lanes();
            BVNodeId any_ne = ctx.make_const(0, 1);
            for (uint32_t l = 0; l < lanes && l < out_b.ret_vec.size() && l < out_a.ret_vec.size(); ++l) {
                BVNodeId l_ne = ctx.make_binary(BVOp::Ne, out_b.ret_vec[l], out_a.ret_vec[l], 1);
                any_ne = ctx.make_binary(BVOp::Or, any_ne, l_ne, 1);
            }
            diff = ctx.make_binary(BVOp::Or, diff, ctx.make_binary(BVOp::And, both_ret, any_ne, 1), 1);
        } else {
            BVNodeId r_ne = ctx.make_binary(BVOp::Ne, out_b.ret_val, out_a.ret_val, 1);
            diff = ctx.make_binary(BVOp::Or, diff, ctx.make_binary(BVOp::And, both_ret, r_ne, 1), 1);
        }
    }

    if (opts.check_memory && (!out_b.stores.empty() || !out_a.stores.empty())) {
        std::vector<BVNodeId> check_byte_addrs;
        auto collect_addrs = [&](const std::vector<SymStore>& stores) {
            for (const auto& st : stores) {
                if (!strict_alloca && st.is_local_alloca) continue;
                for (uint32_t b = 0; b < st.num_bytes; ++b) {
                    BVNodeId ba = (b == 0) ? st.addr : ctx.make_binary(BVOp::Add, st.addr, ctx.make_const(b, 64), 64);
                    if (std::find(check_byte_addrs.begin(), check_byte_addrs.end(), ba) == check_byte_addrs.end())
                        check_byte_addrs.push_back(ba);
                }
            }
        };
        collect_addrs(out_b.stores);
        collect_addrs(out_a.stores);

        for (BVNodeId ba : check_byte_addrs) {
            BVNodeId mb = read_byte_at(ctx, mem_env, out_b.stores, ba);
            BVNodeId ma = read_byte_at(ctx, mem_env, out_a.stores, ba);
            BVNodeId m_ne = ctx.make_binary(BVOp::Ne, mb, ma, 1);
            diff = ctx.make_binary(BVOp::Or, diff, ctx.make_binary(BVOp::And, no_trap, m_ne, 1), 1);
        }
    }

    return diff;
}

EquivResult validate_bounded_counterexample(
    const Function& before,
    const Function& after,
    const EquivOptions& opts) {
    EquivResult res;
    res.status = EquivStatus::Unknown;

    BVContext bctx;
    std::vector<BVNodeId> bparams;
    std::vector<std::vector<BVNodeId>> bparam_vecs;
    if (!init_fn_sym_params(bctx, before, bparams, bparam_vecs)) {
        res.status = EquivStatus::Unsupported;
        res.diagnostic = "Unsupported parameter type";
        return res;
    }
    EquivOptions bopts = opts;
    bopts.loop_unroll_bound = std::max(opts.loop_unroll_bound, 4u);
    InitMemEnv bmem;
    SymExecRegionConfig bcfg;
    bcfg.param_vec_vars = bparam_vecs;
    SymExecOutput ob = symbolically_execute_mir_region(bctx, before, bparams, bmem, bopts, bcfg);
    SymExecOutput oa = symbolically_execute_mir_region(bctx, after, bparams, bmem, bopts, bcfg);
    if (ob.supported && oa.supported) {
        BVNodeId both_comp = bctx.make_binary(BVOp::And, ob.completed, oa.completed, 1);
        BVNodeId bdiff = build_region_obs_diff(bctx, both_comp, bmem, ob, oa, before.return_type(), bopts);
        SolveOutcome bsolved = solve_nonzero(bctx, bdiff, bopts.max_sat_conflicts);
        if (bsolved.status == SolveOutcome::Sat) {
            res.status = EquivStatus::Counterexample;
            for (size_t i = 0; i < before.param_count(); ++i) {
                res.counterexample.push_back(
                    extract_model_param(bctx, before, i, bparams, bparam_vecs, bsolved.model));
            }
            std::ostringstream diag;
            diag << "MIR loop equivalence counterexample in @" << before.name() << "(";
            for (size_t i = 0; i < res.counterexample.size(); ++i) {
                if (i > 0) diag << ", ";
                diag << to_string(res.counterexample[i]);
            }
            diag << ")";
            res.diagnostic = diag.str();
            return res;
        }
    }
    res.diagnostic = "Inductive loop equivalence check inconclusive";
    return res;
}

EquivResult verify_mir_loop_equivalence_impl(
    const Function& before,
    const Function& after,
    const EquivOptions& opts,
    const CertifiedMirEquivOptions* cert_opts,
    CertifiedMirEquivResult* cert_out,
    const CertifiedMirEquivResult* verify_cert = nullptr,
    std::string* verify_err = nullptr) {
    const bool verify_only = (verify_cert != nullptr);
    const bool certified = (cert_opts != nullptr && (cert_out != nullptr || verify_only));

    EquivResult res;
    if (before.param_count() != after.param_count() || before.return_type() != after.return_type()) {
        res.status = EquivStatus::Counterexample;
        res.diagnostic = "Function signature mismatch between unoptimized and optimized MIR";
        return res;
    }
    for (size_t i = 0; i < before.param_count(); ++i) {
        Type pt = before.param_type(i);
        if (pt != after.param_type(i)) {
            res.status = EquivStatus::Counterexample;
            res.diagnostic = "Parameter " + std::to_string(i) + " type mismatch";
            return res;
        }
        if (type_bv_width(pt) == 0 && !pt.is_vector()) {
            res.status = EquivStatus::Unsupported;
            res.diagnostic = "Unsupported parameter type";
            return res;
        }
    }

    std::vector<const BasicBlock*> headers_b = find_loop_headers_rpo(before);
    std::vector<const BasicBlock*> headers_a = find_loop_headers_rpo(after);
    if (headers_b.empty()) {
        res.status = EquivStatus::Unsupported;
        res.diagnostic = "Functions do not share matching natural loop structure";
        return res;
    }
    if (headers_b.size() == 1 && headers_a.size() == 2) {
        if (certified) { res.status = EquivStatus::Unsupported; res.diagnostic = "Coupled loop structure not supported in certified loop induction"; return res; }
        // Stores of whole vectors: the cut points match them one for one, where
        // the coupled proof carries memory through every one of them.
        bool cut_first = false;
        for (const BasicBlock* bb : after.blocks()) {
            for (const Instruction* inst : *bb) cut_first |= inst->opcode() == Opcode::vstore;
        }
        EquivResult cut;
        if (cut_first) {
            cut = verify_mir_cut_point_simulation(before, after, opts);
            if (cut.is_equivalent()) return cut;
        }
        EquivResult coupled = verify_mir_coupled_loop_equivalence(before, after, opts);
        if (coupled.is_equivalent() || coupled.is_counterexample()) return coupled;
        if (!cut_first) cut = verify_mir_cut_point_simulation(before, after, opts);
        if (cut.is_equivalent()) return cut;
        EquivResult bcex = validate_bounded_counterexample(before, after, opts);
        if (bcex.is_counterexample()) return bcex;
        coupled.diagnostic += " | " + cut.diagnostic;
        return coupled;
    }
    if (headers_b.size() == 1 && headers_a.size() > 2 && !certified) {
        EquivResult cut = verify_mir_cut_point_simulation(before, after, opts);
        if (cut.is_equivalent()) return cut;
        EquivResult bcex = validate_bounded_counterexample(before, after, opts);
        return bcex.is_counterexample() ? bcex : cut;
    }
    if (headers_b.size() != headers_a.size()) {
        res.status = EquivStatus::Unsupported;
        res.diagnostic = "Functions do not share matching natural loop structure";
        return res;
    }
    if (headers_b.size() >= 2) {
        return verify_mir_multi_loop_equivalence(
            before, after, headers_b, headers_a, opts, cert_opts, cert_out, verify_cert, verify_err);
    }

    const BasicBlock* hb = headers_b[0];
    const BasicBlock* ha = headers_a[0];
    if (hb->param_count() == 0) {
        res.status = EquivStatus::Unsupported;
        res.diagnostic = "Loop header has no block parameters";
        return res;
    }
    if (hb->param_count() != ha->param_count()) {
        if (certified) { res.status = EquivStatus::Unsupported; res.diagnostic = "Loop header param count mismatch in certified loop induction"; return res; }
        EquivResult coupled = verify_mir_coupled_loop_equivalence(before, after, opts);
        if (coupled.is_equivalent() || coupled.is_counterexample()) return coupled;
        EquivResult bcex = validate_bounded_counterexample(before, after, opts);
        if (bcex.is_counterexample()) return bcex;
        return coupled;
    }

    BVContext ctx(certified && cert_opts->raw_no_rewrite);
    std::vector<BVNodeId> param_vars;
    std::vector<std::vector<BVNodeId>> param_vec_vars;
    if (!init_fn_sym_params(ctx, before, param_vars, param_vec_vars)) {
        res.status = EquivStatus::Unsupported;
        res.diagnostic = "Unsupported parameter type";
        return res;
    }

    EquivOptions reg_opts = opts;
    reg_opts.loop_unroll_bound = 0;

    // -----------------------------------------------------------------------
    // 1. Base Case: Entry / Preheader -> Loop Header (and zero-trip exits)
    // -----------------------------------------------------------------------
    InitMemEnv pre_mem;
    SymExecRegionConfig pre_cfg_b;
    pre_cfg_b.start_block = before.entry_block();
    pre_cfg_b.capture_block = hb;
    pre_cfg_b.capture_on_first_visit = true;
    pre_cfg_b.param_vec_vars = param_vec_vars;
    pre_cfg_b.forbid_solver_rewrites = certified;
    SymExecOutput pre_b = symbolically_execute_mir_region(ctx, before, param_vars, pre_mem, reg_opts, pre_cfg_b);
    if (!pre_b.supported || (certified && (pre_b.has_type_error || pre_b.hit_truncation))) {
        res.status = EquivStatus::Unsupported;
        res.diagnostic = pre_b.error_msg.empty() ? "Loop preheader unsupported or truncated" : pre_b.error_msg;
        return res;
    }

    SymExecRegionConfig pre_cfg_a;
    pre_cfg_a.start_block = after.entry_block();
    pre_cfg_a.capture_block = ha;
    pre_cfg_a.capture_on_first_visit = true;
    pre_cfg_a.param_vec_vars = param_vec_vars;
    pre_cfg_a.forbid_solver_rewrites = certified;
    SymExecOutput pre_a = symbolically_execute_mir_region(ctx, after, param_vars, pre_mem, reg_opts, pre_cfg_a);
    if (!pre_a.supported || (certified && (pre_a.has_type_error || pre_a.hit_truncation))) {
        res.status = EquivStatus::Unsupported;
        res.diagnostic = pre_a.error_msg.empty() ? "Loop preheader unsupported or truncated" : pre_a.error_msg;
        return res;
    }

    MergedCapture init_b = merge_captured_edges(ctx, hb, pre_b.captured_edges);
    MergedCapture init_a = merge_captured_edges(ctx, ha, pre_a.captured_edges);

    const size_t num_hp = hb->param_count();
    std::vector<size_t> perm(num_hp);
    for (size_t k = 0; k < num_hp; ++k) perm[k] = k;

    bool types_match = true;
    for (size_t k = 0; k < num_hp; ++k) {
        if (hb->param(k)->type() != ha->param(k)->type()) {
            types_match = false;
            break;
        }
    }
    if (!types_match) {
        if (!certified) {
            EquivResult coupled = verify_mir_coupled_loop_equivalence(before, after, opts);
            if (coupled.is_equivalent() || coupled.is_counterexample()) return coupled;
            EquivResult bcex = validate_bounded_counterexample(before, after, opts);
            if (bcex.is_counterexample()) return bcex;
        }
        res.status = EquivStatus::Unsupported;
        res.diagnostic = "Loop header parameter types do not match";
        return res;
    }

    BVNodeId base_diff = build_region_obs_diff(ctx, ctx.make_const(1, 1), pre_mem, pre_b, pre_a,
                                               before.return_type(), opts, certified);
    BVNodeId pre_no_abort = ctx.make_binary(
        BVOp::And,
        ctx.make_binary(BVOp::And,
                        ctx.make_unary(BVOp::Not, pre_b.guard_failed, 1),
                        ctx.make_unary(BVOp::Not, pre_a.guard_failed, 1), 1),
        ctx.make_binary(BVOp::And,
                        ctx.make_unary(BVOp::Not, pre_b.trapped, 1),
                        ctx.make_unary(BVOp::Not, pre_a.trapped, 1), 1), 1);

    BVNodeId enter_ne = ctx.make_binary(BVOp::Xor, init_b.cond, init_a.cond, 1);
    base_diff = ctx.make_binary(BVOp::Or, base_diff, ctx.make_binary(BVOp::And, pre_no_abort, enter_ne, 1), 1);

    BVNodeId enter_ok = ctx.make_binary(
        BVOp::And, pre_no_abort,
        ctx.make_binary(BVOp::And, init_b.cond, init_a.cond, 1), 1);

    for (size_t k = 0; k < num_hp; ++k) {
        BVNodeId init_k_ne = compare_captured_arg(ctx, hb->param(k)->type(),
                                                  init_b.args[k], init_a.args[perm[k]],
                                                  init_b.vec_args[k], init_a.vec_args[perm[k]]);
        base_diff = ctx.make_binary(BVOp::Or, base_diff,
                                    ctx.make_binary(BVOp::And, enter_ok, init_k_ne, 1), 1);
    }

    // -----------------------------------------------------------------------
    // 2. Inductive Step: One Symbolic Iteration from Loop Header
    // -----------------------------------------------------------------------
    std::vector<BVNodeId> sym_h(num_hp, UINT32_MAX);
    std::vector<std::vector<BVNodeId>> sym_h_vec(num_hp);
    for (size_t k = 0; k < num_hp; ++k) {
        Type pt = hb->param(k)->type();
        if (pt.is_vector()) {
            uint32_t lanes = pt.vector_lanes();
            uint32_t ew = type_bv_width(pt.element_type());
            sym_h_vec[k].resize(lanes);
            for (uint32_t l = 0; l < lanes; ++l) {
                sym_h_vec[k][l] = ctx.make_var("loop_h" + std::to_string(k) + "_l" + std::to_string(l),
                                               ew, pt.element_type().is_float());
            }
        } else {
            sym_h[k] = ctx.make_var("loop_h" + std::to_string(k), type_bv_width(pt), pt.is_float());
        }
    }

    InitMemEnv iter_mem;
    SymExecRegionConfig iter_cfg_b;
    iter_cfg_b.start_block = hb;
    iter_cfg_b.capture_block = hb;
    iter_cfg_b.capture_on_first_visit = false;
    iter_cfg_b.param_vec_vars = param_vec_vars;
    iter_cfg_b.forbid_solver_rewrites = certified;
    iter_cfg_b.initial_vals = init_b.vals;
    iter_cfg_b.initial_vec_vals = init_b.vec_vals;
    for (size_t k = 0; k < num_hp; ++k) {
        if (hb->param(k)->type().is_vector()) {
            iter_cfg_b.initial_vec_vals[hb->param(k)] = sym_h_vec[k];
        } else {
            iter_cfg_b.initial_vals[hb->param(k)] = sym_h[k];
        }
    }
    SymExecOutput iter_b = symbolically_execute_mir_region(ctx, before, param_vars, iter_mem, reg_opts, iter_cfg_b);
    if (!iter_b.supported || (certified && (iter_b.has_type_error || iter_b.hit_truncation))) {
        res.status = EquivStatus::Unsupported;
        res.diagnostic = iter_b.error_msg.empty() ? "Loop body unsupported or truncated" : iter_b.error_msg;
        return res;
    }

    SymExecRegionConfig iter_cfg_a;
    iter_cfg_a.start_block = ha;
    iter_cfg_a.capture_block = ha;
    iter_cfg_a.capture_on_first_visit = false;
    iter_cfg_a.param_vec_vars = param_vec_vars;
    iter_cfg_a.forbid_solver_rewrites = certified;
    iter_cfg_a.initial_vals = init_a.vals;
    iter_cfg_a.initial_vec_vals = init_a.vec_vals;
    for (size_t k = 0; k < num_hp; ++k) {
        if (hb->param(k)->type().is_vector()) {
            iter_cfg_a.initial_vec_vals[ha->param(perm[k])] = sym_h_vec[k];
        } else {
            iter_cfg_a.initial_vals[ha->param(perm[k])] = sym_h[k];
        }
    }
    SymExecOutput iter_a = symbolically_execute_mir_region(ctx, after, param_vars, iter_mem, reg_opts, iter_cfg_a);
    if (!iter_a.supported || (certified && (iter_a.has_type_error || iter_a.hit_truncation))) {
        res.status = EquivStatus::Unsupported;
        res.diagnostic = iter_a.error_msg.empty() ? "Loop body unsupported or truncated" : iter_a.error_msg;
        return res;
    }

    MergedCapture next_b = merge_captured_edges(ctx, hb, iter_b.captured_edges);
    MergedCapture next_a = merge_captured_edges(ctx, ha, iter_a.captured_edges);

    // Check sound inductive lower-bound invariants on integer induction variables (e.g. i >= 0)
    BVNodeId ind_hyp = enter_ok;
    std::vector<certified_vc_detail::ExpectedVcItem> cert_vcs;
    size_t verify_vc_idx = 0;
    for (size_t k = 0; k < num_hp; ++k) {
        if (!hb->param(k)->type().is_integer()) continue;
        BVNodeId init_k = init_b.args[k];
        if (ctx.interval(init_k).smin < 0) continue;
        BVNodeId cand_base = ctx.make_binary(BVOp::Sge, init_k, init_k, 1);
        BVNodeId cand_hyp = ctx.make_binary(BVOp::Sge, sym_h[k], init_k, 1);
        BVNodeId cand_step = ctx.make_binary(BVOp::Sge, next_b.args[k], init_k, 1);
        BVNodeId step_viol = ctx.make_binary(
            BVOp::And,
            ctx.make_binary(BVOp::And, enter_ok, cand_hyp, 1),
            ctx.make_binary(BVOp::And, next_b.cond, ctx.make_unary(BVOp::Not, cand_step, 1), 1), 1);
        (void)cand_base;
        const std::string inv_name = "loop_inv_" + std::to_string(k);
        if (verify_only) {
            if (verify_vc_idx < verify_cert->vcs.size() && verify_cert->vcs[verify_vc_idx].vc_name == inv_name) {
                cert_vcs.push_back({inv_name, step_viol});
                ++verify_vc_idx;
                ind_hyp = ctx.make_binary(BVOp::And, ind_hyp, cand_hyp, 1);
            }
        } else if (certified) {
            using namespace certified_vc_detail;
            CertifiedSolveOptions inv_copt = make_certified_solve_opts(*cert_opts);
            inv_copt.max_sat_conflicts = std::min<uint32_t>(inv_copt.max_sat_conflicts, 2000u);
            CertifiedSolveOutcome inv_res = solve_nonzero_certified(ctx, step_viol, inv_copt);
            if (inv_res.status == SolveOutcome::Unsat && inv_res.independently_verified) {
                cert_out->used_theory_lowering = cert_out->used_theory_lowering || inv_res.used_theory_lowering;
                MirEquivVcRecord rec = build_vc_record(
                    ctx, inv_name, step_viol, inv_res, cert_opts->retain_sat_proof);
                cert_out->proof_steps_checked += rec.proof_steps_checked;
                cert_out->proof_hints_checked += rec.proof_hints_checked;
                cert_out->vcs.push_back(std::move(rec));
                cert_vcs.push_back({inv_name, step_viol});
                ind_hyp = ctx.make_binary(BVOp::And, ind_hyp, cand_hyp, 1);
            }
        } else if (solve_nonzero(ctx, step_viol, 2000).status == SolveOutcome::Unsat) {
            ind_hyp = ctx.make_binary(BVOp::And, ind_hyp, cand_hyp, 1);
        }
    }

    BVNodeId step_diff = build_region_obs_diff(ctx, ind_hyp, iter_mem, iter_b, iter_a,
                                               before.return_type(), opts, certified);
    BVNodeId iter_no_abort = ctx.make_binary(
        BVOp::And, ind_hyp,
        ctx.make_binary(
            BVOp::And,
            ctx.make_binary(BVOp::And,
                            ctx.make_unary(BVOp::Not, iter_b.guard_failed, 1),
                            ctx.make_unary(BVOp::Not, iter_a.guard_failed, 1), 1),
            ctx.make_binary(BVOp::And,
                            ctx.make_unary(BVOp::Not, iter_b.trapped, 1),
                            ctx.make_unary(BVOp::Not, iter_a.trapped, 1), 1), 1), 1);

    BVNodeId cont_ne = ctx.make_binary(BVOp::Xor, next_b.cond, next_a.cond, 1);
    step_diff = ctx.make_binary(BVOp::Or, step_diff, ctx.make_binary(BVOp::And, iter_no_abort, cont_ne, 1), 1);

    BVNodeId both_cont = ctx.make_binary(
        BVOp::And, iter_no_abort,
        ctx.make_binary(BVOp::And, next_b.cond, next_a.cond, 1), 1);

    for (size_t k = 0; k < num_hp; ++k) {
        BVNodeId next_k_ne = compare_captured_arg(ctx, hb->param(k)->type(),
                                                  next_b.args[k], next_a.args[perm[k]],
                                                  next_b.vec_args[k], next_a.vec_args[perm[k]]);
        step_diff = ctx.make_binary(BVOp::Or, step_diff,
                                    ctx.make_binary(BVOp::And, both_cont, next_k_ne, 1), 1);
    }

    BVNodeId total_diff = ctx.make_binary(BVOp::Or, base_diff, step_diff, 1);
    if (verify_only) {
        using namespace certified_vc_detail;
        cert_vcs.push_back({"loop_induction", total_diff});
        const bool ok = verify_vc_list_result_zero_sat(
            ctx, cert_vcs, "MIR single-loop certified induction", *verify_cert, *cert_opts, verify_err);
        res.status = ok ? EquivStatus::ProvenEquivalent : EquivStatus::Unknown;
        return res;
    }
    if (certified) {
        using namespace certified_vc_detail;
        cert_vcs.push_back({"loop_induction", total_diff});
        cert_out->query_smt2_sha256 = compute_vc_list_smt2_sha256(ctx, cert_vcs, "MIR single-loop certified induction");
        CertifiedSolveOutcome ind_solved = solve_nonzero_certified(ctx, total_diff, make_certified_solve_opts(*cert_opts));
        cert_out->used_theory_lowering = cert_out->used_theory_lowering || ind_solved.used_theory_lowering;
        if (ind_solved.status == SolveOutcome::Unsat && ind_solved.independently_verified) {
            MirEquivVcRecord rec = build_vc_record(ctx, "loop_induction", total_diff, ind_solved, cert_opts->retain_sat_proof);
            cert_out->proof_steps_checked += rec.proof_steps_checked;
            cert_out->proof_hints_checked += rec.proof_hints_checked;
            cert_out->vcs.push_back(std::move(rec));
            cert_out->cert_kind = aggregate_vc_cert_kind(cert_out->vcs);
            cert_out->independently_verified = true;
            res.status = EquivStatus::ProvenEquivalent;
            return res;
        }
        cert_out->vcs.clear();
        cert_out->proof_steps_checked = 0;
        cert_out->proof_hints_checked = 0;
        cert_out->used_theory_lowering = false;
        cert_out->query_smt2_sha256 = Sha256Digest{};
        res.status = EquivStatus::Unknown;
        res.diagnostic = "Certified inductive loop equivalence check inconclusive";
        return res;
    }

    SolveOutcome ind_solved = solve_nonzero(ctx, total_diff, opts.max_sat_conflicts);
    if (ind_solved.status == SolveOutcome::Unsat) {
        res.status = EquivStatus::ProvenEquivalent;
        return res;
    }

    // -----------------------------------------------------------------------
    // 3. Counterexample Validation via Concrete / Bounded Unrolling
    // -----------------------------------------------------------------------
    // First check bounded unrolling from entry (1..4 trips) to obtain a guaranteed
    // reachable counterexample over the function parameters.
    {
        BVContext bctx;
        std::vector<BVNodeId> bparams;
        std::vector<std::vector<BVNodeId>> bparam_vecs;
        if (init_fn_sym_params(bctx, before, bparams, bparam_vecs)) {
            EquivOptions bopts = opts;
            bopts.loop_unroll_bound = std::max(opts.loop_unroll_bound, 4u);
            InitMemEnv bmem;
            SymExecRegionConfig bcfg;
            bcfg.param_vec_vars = bparam_vecs;
            SymExecOutput ob = symbolically_execute_mir_region(bctx, before, bparams, bmem, bopts, bcfg);
            SymExecOutput oa = symbolically_execute_mir_region(bctx, after, bparams, bmem, bopts, bcfg);
            if (ob.supported && oa.supported) {
                BVNodeId both_comp = bctx.make_binary(BVOp::And, ob.completed, oa.completed, 1);
                BVNodeId bdiff = build_region_obs_diff(bctx, both_comp, bmem, ob, oa, before.return_type(), bopts);
                SolveOutcome bsolved = solve_nonzero(bctx, bdiff, bopts.max_sat_conflicts);
                if (bsolved.status == SolveOutcome::Sat) {
                    res.status = EquivStatus::Counterexample;
                    for (size_t i = 0; i < before.param_count(); ++i) {
                        res.counterexample.push_back(
                            extract_model_param(bctx, before, i, bparams, bparam_vecs, bsolved.model));
                    }
                    std::ostringstream diag;
                    diag << "MIR loop equivalence counterexample in @" << before.name() << "(";
                    for (size_t i = 0; i < res.counterexample.size(); ++i) {
                        if (i > 0) diag << ", ";
                        diag << to_string(res.counterexample[i]);
                    }
                    diag << ")";
                    res.diagnostic = diag.str();
                    return res;
                }
            }
        }
    }

    // 1-step lockstep failed; try coupled / unrolled / affine relational proof,
    // then check bounded observable outputs for a true counterexample.
    {
        EquivResult coupled = verify_mir_coupled_loop_equivalence(before, after, opts);
        if (coupled.is_equivalent()) return coupled;
    }
    {
        EquivResult bcex = validate_bounded_counterexample(before, after, opts);
        if (bcex.is_counterexample()) return bcex;
    }

    res.status = EquivStatus::Unknown;
    res.diagnostic = "Inductive loop equivalence check inconclusive";
    return res;
}

} // namespace detail

EquivResult verify_mir_loop_equivalence(
    const Function& before,
    const Function& after,
    const EquivOptions& opts) {
    return detail::verify_mir_loop_equivalence_impl(before, after, opts, nullptr, nullptr);
}

CertifiedMirEquivResult verify_mir_loop_equivalence_certified(
    const Function& before,
    const Function& after,
    const CertifiedMirEquivOptions& opts) {
    CertifiedMirEquivResult out;
    out.constructed_without_rewrites = opts.raw_no_rewrite;
    out.equiv = detail::verify_mir_loop_equivalence_impl(before, after, opts.equiv_opts, &opts, &out);
    return out;
}

bool verify_mir_loop_equivalence_certificate(
    const Function& before,
    const Function& after,
    const CertifiedMirEquivResult& cert,
    const CertifiedMirEquivOptions& opts,
    std::string* err_out) {
    if (cert.equiv.status != EquivStatus::ProvenEquivalent || !cert.independently_verified) {
        if (err_out) *err_out = "certificate does not claim a verified ProvenEquivalent verdict";
        return false;
    }
    std::string local_err;
    EquivResult r = detail::verify_mir_loop_equivalence_impl(
        before, after, opts.equiv_opts, &opts, nullptr, &cert, &local_err);
    if (r.status == EquivStatus::ProvenEquivalent) return true;
    if (err_out) *err_out = !local_err.empty() ? local_err : r.diagnostic;
    return false;
}

} // namespace brass::verify
