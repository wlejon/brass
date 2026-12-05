#include "mir_loop_equiv_internal.hpp"
#include <brass/mir/block.hpp>
#include <brass/mir/function.hpp>
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace brass::verify::detail {

namespace {

BVNodeId fold_bv_list(BVContext& ctx, BVOp op, const std::vector<BVNodeId>& elems, uint32_t w) {
    BVNodeId acc = coerce_width(ctx, elems[0], w, false);
    for (size_t i = 1; i < elems.size(); ++i) {
        acc = ctx.make_binary(op, acc, coerce_width(ctx, elems[i], w, false), w);
    }
    return acc;
}

struct ParamCoupling {
    enum class Kind : uint8_t { Direct, ScalarJam, VectorReduce };
    Kind kind = Kind::Direct;
    BVOp combine_op = BVOp::Add;
    std::vector<size_t> main_indices;
};

BVNodeId eval_coupled_hb_arg(
    BVContext& ctx,
    const BasicBlock* hb,
    size_t k,
    const ParamCoupling& pc,
    const std::vector<BVNodeId>& main_args,
    const std::vector<std::vector<BVNodeId>>& main_vec_args) {
    uint32_t w = type_bv_width(hb->param(k)->type());
    if (pc.kind == ParamCoupling::Kind::Direct) {
        return main_args[pc.main_indices[0]];
    }
    if (pc.kind == ParamCoupling::Kind::ScalarJam) {
        std::vector<BVNodeId> vals;
        vals.reserve(pc.main_indices.size());
        for (size_t j : pc.main_indices) vals.push_back(main_args[j]);
        return fold_bv_list(ctx, pc.combine_op, vals, w);
    }
    return fold_bv_list(ctx, pc.combine_op, main_vec_args[pc.main_indices[0]], w);
}

EquivResult verify_main_plus_rem_coupled(
    const Function& before,
    const Function& after,
    const BasicBlock* hb,
    const BasicBlock* ha_main,
    const BasicBlock* ha_rem,
    const EquivOptions& opts) {
    EquivResult res;
    res.status = EquivStatus::Unknown;

    const size_t nb = hb->param_count();
    const size_t nm = ha_main->param_count();
    const size_t nr = ha_rem->param_count();
    if (nb == 0 || nm == 0 || nr != nb) {
        res.diagnostic = "coupled: rem param count mismatch";
        return res;
    }

    std::vector<size_t> rem_map(nb, SIZE_MAX);
    std::vector<bool> rem_used(nr, false);
    for (size_t k = 0; k < nb; ++k) {
        if (ha_rem->param(k)->type() == hb->param(k)->type()) {
            rem_map[k] = k;
            rem_used[k] = true;
        }
    }
    for (size_t k = 0; k < nb; ++k) {
        if (rem_map[k] != SIZE_MAX) continue;
        for (size_t j = 0; j < nr; ++j) {
            if (!rem_used[j] && ha_rem->param(j)->type() == hb->param(k)->type()) {
                rem_map[k] = j;
                rem_used[j] = true;
                break;
            }
        }
        if (rem_map[k] == SIZE_MAX) return res;
    }

    BVContext ctx;
    std::vector<BVNodeId> param_vars;
    std::vector<std::vector<BVNodeId>> param_vec_vars;
    if (!init_fn_sym_params(ctx, before, param_vars, param_vec_vars)) {
        res.status = EquivStatus::Unsupported;
        return res;
    }

    EquivOptions ro = opts;
    ro.loop_unroll_bound = 0;

    InitMemEnv pre_mem;
    SymExecRegionConfig pre_cfg_b;
    pre_cfg_b.start_block = before.entry_block();
    pre_cfg_b.capture_block = hb;
    pre_cfg_b.capture_on_first_visit = true;
    pre_cfg_b.param_vec_vars = param_vec_vars;
    SymExecOutput pre_b = symbolically_execute_mir_region(ctx, before, param_vars, pre_mem, ro, pre_cfg_b);
    if (!pre_b.supported) { res.status = EquivStatus::Unsupported; return res; }

    SymExecRegionConfig pre_cfg_a;
    pre_cfg_a.start_block = after.entry_block();
    pre_cfg_a.capture_blocks = {ha_main, ha_rem};
    pre_cfg_a.capture_on_first_visit = true;
    pre_cfg_a.param_vec_vars = param_vec_vars;
    SymExecOutput pre_a = symbolically_execute_mir_region(ctx, after, param_vars, pre_mem, ro, pre_cfg_a);
    if (!pre_a.supported) { res.status = EquivStatus::Unsupported; return res; }

    MergedCapture init_b = merge_captured_edges_for_block(ctx, hb, pre_b.captured_edges);
    MergedCapture init_m = merge_captured_edges_for_block(ctx, ha_main, pre_a.captured_edges);
    MergedCapture init_r = merge_captured_edges_for_block(ctx, ha_rem, pre_a.captured_edges);

    StepProbe sp_b = probe_single_step(ctx, before, hb, param_vars, param_vec_vars, init_b, {}, opts, "pb");
    StepProbe sp_m = probe_single_step(ctx, after, ha_main, param_vars, param_vec_vars, init_m, {ha_rem}, opts, "pm");
    if (!sp_b.supported || !sp_m.supported) return res;

    BVNodeId pure_pre_inv = (pre_b.stores.empty() && pre_a.stores.empty() && pre_mem.bytes.empty())
        ? init_m.cond
        : ctx.make_const(1, 1);

    size_t iv_b = SIZE_MAX;
    for (size_t k = 0; k < nb; ++k) {
        if (detect_const_iv_step(ctx, hb, sp_b, k, ctx.make_const(1, 1), opts.max_sat_conflicts) == 1) {
            iv_b = k;
            break;
        }
    }
    if (iv_b == SIZE_MAX) { res.diagnostic = "coupled: iv_b not detected"; return res; }

    size_t iv_m = SIZE_MAX;
    uint32_t U = 0;
    for (size_t j = 0; j < nm; ++j) {
        if (ha_main->param(j)->type() != hb->param(iv_b)->type()) continue;
        uint32_t s = detect_const_iv_step(ctx, ha_main, sp_m, j, pure_pre_inv, opts.max_sat_conflicts);
        if (s == 2 || s == 4 || s == 8) {
            iv_m = j;
            U = s;
            break;
        }
    }
    if (iv_m == SIZE_MAX || U < 2) { res.diagnostic = "coupled: iv_m/U not detected"; return res; }

    std::vector<BVOp> candidate_ops = {BVOp::Add, BVOp::Xor, BVOp::Or, BVOp::And};
    bool has_jam_or_vec = false;

    std::vector<bool> used_m(nm, false);
    std::vector<ParamCoupling> base_coupling(nb);
    base_coupling[iv_b] = {ParamCoupling::Kind::Direct, BVOp::Add, {iv_m}};
    used_m[iv_m] = true;

    for (size_t k = 0; k < nb; ++k) {
        if (k == iv_b) continue;
        Type tb = hb->param(k)->type();
        if (tb.is_integer() && !tb.is_vector()) {
            size_t vec_j = SIZE_MAX;
            for (size_t j = 0; j < nm; ++j) {
                if (used_m[j]) continue;
                Type tm = ha_main->param(j)->type();
                if (tm.is_vector() && tm.element_type() == tb && tm.vector_lanes() == U) {
                    vec_j = j;
                    break;
                }
            }
            if (vec_j != SIZE_MAX) {
                base_coupling[k] = {ParamCoupling::Kind::VectorReduce, BVOp::Add, {vec_j}};
                used_m[vec_j] = true;
                has_jam_or_vec = true;
                continue;
            }
        }
        std::vector<size_t> same_t;
        for (size_t j = 0; j < nm; ++j) {
            if (!used_m[j] && ha_main->param(j)->type() == tb) same_t.push_back(j);
        }
        if (same_t.empty()) return res;
        size_t rem_hb_same = 0;
        for (size_t k2 = k; k2 < nb; ++k2) {
            if (k2 != iv_b && hb->param(k2)->type() == tb) ++rem_hb_same;
        }
        if (rem_hb_same == 1 && same_t.size() >= 2 && tb.is_integer() && !tb.is_vector()) {
            base_coupling[k] = {ParamCoupling::Kind::ScalarJam, BVOp::Add, same_t};
            for (size_t j : same_t) used_m[j] = true;
            has_jam_or_vec = true;
        } else {
            size_t pick = same_t[0];
            for (size_t j : same_t) {
                BVNodeId ne = compare_captured_arg(ctx, tb, init_b.args[k], init_m.args[j],
                                                   init_b.vec_args[k], init_m.vec_args[j]);
                if (is_unsat_decomposed(ctx, init_m.cond, ne, 500u)) {
                    pick = j;
                    break;
                }
            }
            base_coupling[k] = {ParamCoupling::Kind::Direct, BVOp::Add, {pick}};
            used_m[pick] = true;
        }
    }

    std::vector<AffineLink> affine_m(nm);
    for (size_t j = 0; j < nm; ++j) {
        if (used_m[j]) continue;
        affine_m[j] = detect_affine_param(ctx, ha_main, sp_m, param_vars, iv_m, U, j, pure_pre_inv, opts.max_sat_conflicts);
        if (!affine_m[j].valid) return res;
    }

    BVNodeId main_iv_inv = infer_iv_nonneg_invariant(ctx, ha_main, init_m, sp_m, iv_m, pure_pre_inv, opts.max_sat_conflicts);
    const std::vector<BVOp> ops_to_try = has_jam_or_vec ? candidate_ops : std::vector<BVOp>{BVOp::Add};

    for (BVOp try_op : ops_to_try) {
        auto coupling = base_coupling;
        for (auto& c : coupling) {
            if (c.kind != ParamCoupling::Kind::Direct) c.combine_op = try_op;
        }

        // Obligation 1: Base case (preheader -> {ha_main, ha_rem, exit})
        BVNodeId base_diff = build_region_obs_diff(ctx, ctx.make_const(1, 1), pre_mem, pre_b, pre_a,
                                                   before.return_type(), opts);
        BVNodeId pre_no_abort = bv_and(ctx,
            bv_and(ctx, ctx.make_unary(BVOp::Not, pre_b.guard_failed, 1),
                        ctx.make_unary(BVOp::Not, pre_a.guard_failed, 1)),
            bv_and(ctx, ctx.make_unary(BVOp::Not, pre_b.trapped, 1),
                        ctx.make_unary(BVOp::Not, pre_a.trapped, 1)));
        BVNodeId any_a_loop = bv_or(ctx, init_m.cond, init_r.cond);
        base_diff = bv_or(ctx, base_diff, bv_and(ctx, pre_no_abort, ctx.make_binary(BVOp::Xor, init_b.cond, any_a_loop, 1)));

        BVNodeId enter_m = bv_and(ctx, pre_no_abort, bv_and(ctx, init_b.cond, init_m.cond));
        for (size_t k = 0; k < nb; ++k) {
            Type tb = hb->param(k)->type();
            BVNodeId cm = tb.is_vector() ? UINT32_MAX : eval_coupled_hb_arg(ctx, hb, k, coupling[k], init_m.args, init_m.vec_args);
            BVNodeId kne = tb.is_vector()
                ? compare_captured_arg(ctx, tb, init_b.args[k], init_m.args[coupling[k].main_indices[0]],
                                       init_b.vec_args[k], init_m.vec_args[coupling[k].main_indices[0]])
                : ctx.make_binary(BVOp::Ne, init_b.args[k], cm, 1);
            base_diff = bv_or(ctx, base_diff, bv_and(ctx, enter_m, kne));
        }

        BVNodeId enter_r = bv_and(ctx, pre_no_abort, bv_and(ctx, init_b.cond, init_r.cond));
        for (size_t k = 0; k < nb; ++k) {
            Type tb = hb->param(k)->type();
            BVNodeId kne = compare_captured_arg(ctx, tb, init_b.args[k], init_r.args[rem_map[k]],
                                                init_b.vec_args[k], init_r.vec_args[rem_map[k]]);
            base_diff = bv_or(ctx, base_diff, bv_and(ctx, enter_r, kne));
        }
        if (!is_unsat_decomposed(ctx, ctx.make_const(1, 1), base_diff, opts.max_sat_conflicts)) {
            res.diagnostic = "coupled: ob1 failed";
            continue;
        }

        // Obligation 2 & 3: Main loop 1-step (`ha_main`) vs U-step (`hb`) + Bridge (`ha_main -> ha_rem`)
        BVContext mctx;
        std::vector<BVNodeId> mp_vars;
        std::vector<std::vector<BVNodeId>> mp_vecs;
        if (!init_fn_sym_params(mctx, before, mp_vars, mp_vecs)) continue;

        InitMemEnv mpre_mem;
        SymExecRegionConfig mpre_cb = pre_cfg_b; mpre_cb.param_vec_vars = mp_vecs;
        SymExecRegionConfig mpre_ca = pre_cfg_a; mpre_ca.param_vec_vars = mp_vecs;
        SymExecOutput mpre_b = symbolically_execute_mir_region(mctx, before, mp_vars, mpre_mem, ro, mpre_cb);
        SymExecOutput mpre_a = symbolically_execute_mir_region(mctx, after, mp_vars, mpre_mem, ro, mpre_ca);
        if (!mpre_b.supported || !mpre_a.supported) continue;

        MergedCapture minit_b = merge_captured_edges_for_block(mctx, hb, mpre_b.captured_edges);
        MergedCapture minit_m = merge_captured_edges_for_block(mctx, ha_main, mpre_a.captured_edges);

        BVNodeId m_pre_inv = (mpre_b.stores.empty() && mpre_a.stores.empty() && mpre_mem.bytes.empty())
            ? minit_m.cond
            : mctx.make_const(1, 1);

        std::vector<BVNodeId> sym_m(nm, UINT32_MAX);
        std::vector<std::vector<BVNodeId>> sym_m_vec(nm);
        std::unordered_map<const Value*, BVNodeId> mvals_a = minit_m.vals;
        SymVecMap mvecs_a = minit_m.vec_vals;
        for (size_t j = 0; j < nm; ++j) {
            if (!used_m[j]) continue;
            Type pt = ha_main->param(j)->type();
            if (pt.is_vector()) {
                uint32_t lanes = pt.vector_lanes();
                uint32_t ew = type_bv_width(pt.element_type());
                sym_m_vec[j].resize(lanes);
                for (uint32_t l = 0; l < lanes; ++l) {
                    sym_m_vec[j][l] = mctx.make_var("sm_" + std::to_string(j) + "_l" + std::to_string(l),
                                                    ew, pt.element_type().is_float());
                }
                mvecs_a[ha_main->param(j)] = sym_m_vec[j];
            } else {
                uint32_t w = type_bv_width(pt);
                sym_m[j] = mctx.make_var("sm_" + std::to_string(j), w, pt.is_float());
                mvals_a[ha_main->param(j)] = sym_m[j];
            }
        }
        std::vector<AffineLink> m_affine(nm);
        if (std::any_of(used_m.begin(), used_m.end(), [](bool u) { return !u; })) {
            StepProbe msp = probe_single_step(mctx, after, ha_main, mp_vars, mp_vecs, minit_m, {ha_rem}, opts, "maff");
            if (!msp.supported) continue;
            bool all_ok = true;
            for (size_t j = 0; j < nm; ++j) {
                if (used_m[j]) continue;
                m_affine[j] = detect_affine_param(mctx, ha_main, msp, mp_vars, iv_m, U, j, m_pre_inv, opts.max_sat_conflicts);
                if (!m_affine[j].valid) { all_ok = false; break; }
                mvals_a[ha_main->param(j)] = compute_affine_value(mctx, minit_m.args[j], sym_m[iv_m], minit_m.args[iv_m], m_affine[j]);
                sym_m[j] = mvals_a[ha_main->param(j)];
            }
            if (!all_ok) continue;
        }

        std::vector<BVNodeId> sym_b(nb, UINT32_MAX);
        std::vector<std::vector<BVNodeId>> sym_b_vec(nb);
        std::unordered_map<const Value*, BVNodeId> mvals_b = minit_b.vals;
        SymVecMap mvecs_b = minit_b.vec_vals;
        for (size_t k = 0; k < nb; ++k) {
            Type tb = hb->param(k)->type();
            if (tb.is_vector()) {
                sym_b_vec[k] = sym_m_vec[coupling[k].main_indices[0]];
                mvecs_b[hb->param(k)] = sym_b_vec[k];
            } else {
                sym_b[k] = eval_coupled_hb_arg(mctx, hb, k, coupling[k], sym_m, sym_m_vec);
                mvals_b[hb->param(k)] = sym_b[k];
            }
        }

        BVNodeId m_dom = m_pre_inv;
        if (!is_const_one(ctx, main_iv_inv)) {
            m_dom = bv_and(mctx, m_dom, mctx.make_binary(BVOp::Sge, sym_m[iv_m], minit_m.args[iv_m], 1));
        }

        InitMemEnv main_mem;
        SymExecRegionConfig mcfg_a;
        mcfg_a.start_block = ha_main;
        mcfg_a.capture_block = ha_main;
        mcfg_a.capture_blocks = {ha_rem};
        mcfg_a.capture_on_first_visit = false;
        mcfg_a.capture_at_level = 1;
        mcfg_a.param_vec_vars = mp_vecs;
        mcfg_a.initial_vals = std::move(mvals_a);
        mcfg_a.initial_vec_vals = std::move(mvecs_a);

        EquivOptions u_opts = opts;
        u_opts.loop_unroll_bound = U;
        SymExecRegionConfig mcfg_b;
        mcfg_b.start_block = hb;
        mcfg_b.capture_block = hb;
        mcfg_b.capture_on_first_visit = false;
        mcfg_b.capture_at_level = U;
        mcfg_b.param_vec_vars = mp_vecs;
        mcfg_b.initial_vals = mvals_b;
        mcfg_b.initial_vec_vals = mvecs_b;

        SymExecOutput mout_a = symbolically_execute_mir_region(mctx, after, mp_vars, main_mem, ro, mcfg_a);
        SymExecOutput mout_b = symbolically_execute_mir_region(mctx, before, mp_vars, main_mem, u_opts, mcfg_b);
        if (!mout_a.supported || !mout_b.supported) continue;

        MergedCapture mback_a = merge_captured_edges_for_block(mctx, ha_main, mout_a.captured_edges);
        MergedCapture mto_rem = merge_captured_edges_for_block(mctx, ha_rem, mout_a.captured_edges);
        MergedCapture mback_b = merge_captured_edges_for_block(mctx, hb, mout_b.captured_edges);

        BVNodeId main_step_dom = bv_and(mctx, m_dom, mback_a.cond);
        BVNodeId ob2_obs = build_region_obs_diff(mctx, main_step_dom, main_mem, mout_b, mout_a, before.return_type(), opts);
        if (!is_unsat_decomposed(mctx, main_step_dom, ob2_obs, opts.max_sat_conflicts)) {
            res.diagnostic = "coupled: ob2_obs failed";
            continue;
        }
        if (!is_unsat_decomposed(mctx, main_step_dom, mctx.make_unary(BVOp::Not, mback_b.cond, 1), opts.max_sat_conflicts)) {
            res.diagnostic = "coupled: ob2_cond failed";
            continue;
        }
        BVNodeId both_u = bv_and(mctx, main_step_dom, mback_b.cond);
        bool args_ok = true;
        for (size_t k = 0; k < nb; ++k) {
            Type tb = hb->param(k)->type();
            BVNodeId cm = tb.is_vector() ? UINT32_MAX : eval_coupled_hb_arg(mctx, hb, k, coupling[k], mback_a.args, mback_a.vec_args);
            BVNodeId kne = tb.is_vector()
                ? compare_captured_arg(mctx, tb, mback_b.args[k], mback_a.args[coupling[k].main_indices[0]],
                                       mback_b.vec_args[k], mback_a.vec_args[coupling[k].main_indices[0]])
                : mctx.make_binary(BVOp::Ne, mback_b.args[k], cm, 1);
            if (!is_unsat_decomposed(mctx, both_u, kne, opts.max_sat_conflicts)) { args_ok = false; break; }
        }
        if (args_ok) {
            for (size_t j = 0; j < nm; ++j) {
                if (used_m[j]) continue;
                BVNodeId exp_j = compute_affine_value(mctx, minit_m.args[j], mback_b.args[iv_b], minit_b.args[iv_b], m_affine[j]);
                if (!is_unsat_decomposed(mctx, both_u, mctx.make_binary(BVOp::Ne, mback_a.args[j], exp_j, 1), opts.max_sat_conflicts)) {
                    args_ok = false;
                    break;
                }
            }
        }
        if (!args_ok) { res.diagnostic = "coupled: ob2_args failed"; continue; }

        // Obligation 3: Bridge `ha_main -> ha_rem` (and direct `ha_main` exit if reachable).
        BVNodeId bridge_dom = bv_and(mctx, m_dom, mto_rem.cond);
        bool ob3_ok = true;
        for (size_t k = 0; k < nb; ++k) {
            Type tb = hb->param(k)->type();
            BVNodeId kne = compare_captured_arg(mctx, tb, sym_b[k], mto_rem.args[rem_map[k]],
                                                sym_b_vec[k], mto_rem.vec_args[rem_map[k]]);
            if (!is_unsat_decomposed(mctx, bridge_dom, kne, opts.max_sat_conflicts)) { ob3_ok = false; break; }
        }
        if (ob3_ok) {
            for (const auto& st : mout_a.stores) {
                if (st.is_local_alloca) continue;
                if (!is_unsat_decomposed(mctx, bridge_dom, st.guard, opts.max_sat_conflicts)) { ob3_ok = false; break; }
            }
        }
        BVNodeId direct_done = bv_and(mctx, m_dom, mout_a.completed);
        if (ob3_ok && !is_unsat_decomposed(mctx, m_dom, mout_a.completed, 500u)) {
            InitMemEnv dmem;
            SymExecRegionConfig dcfg_b = mcfg_b;
            dcfg_b.capture_at_level = 1;
            dcfg_b.initial_vals = std::move(mvals_b);
            dcfg_b.initial_vec_vals = std::move(mvecs_b);
            SymExecOutput dout_b = symbolically_execute_mir_region(mctx, before, mp_vars, dmem, ro, dcfg_b);
            if (!dout_b.supported) ob3_ok = false;
            else {
                BVNodeId ddiff = build_region_obs_diff(mctx, direct_done, dmem, dout_b, mout_a, before.return_type(), opts);
                ob3_ok = is_unsat_decomposed(mctx, direct_done, ddiff, opts.max_sat_conflicts);
            }
        }
        if (!ob3_ok) { res.diagnostic = "coupled: ob3 failed"; continue; }

        // Obligation 4: Remainder loop `ha_rem` 1-to-1 lockstep vs `hb`
        BVContext rctx;
        std::vector<BVNodeId> rp_vars;
        std::vector<std::vector<BVNodeId>> rp_vecs;
        if (!init_fn_sym_params(rctx, before, rp_vars, rp_vecs)) continue;

        InitMemEnv rpre_mem;
        SymExecRegionConfig rpre_cb = pre_cfg_b; rpre_cb.param_vec_vars = rp_vecs;
        SymExecRegionConfig rpre_ca = pre_cfg_a; rpre_ca.param_vec_vars = rp_vecs;
        SymExecOutput rpre_b = symbolically_execute_mir_region(rctx, before, rp_vars, rpre_mem, ro, rpre_cb);
        SymExecOutput rpre_a = symbolically_execute_mir_region(rctx, after, rp_vars, rpre_mem, ro, rpre_ca);
        if (!rpre_b.supported || !rpre_a.supported) continue;

        MergedCapture rinit_b = merge_captured_edges_for_block(rctx, hb, rpre_b.captured_edges);
        MergedCapture rinit_r = merge_captured_edges_for_block(rctx, ha_rem, rpre_a.captured_edges);

        std::unordered_map<const Value*, BVNodeId> rvals_b = rinit_b.vals;
        std::unordered_map<const Value*, BVNodeId> rvals_a = rinit_r.vals;
        SymVecMap rvecs_b = rinit_b.vec_vals;
        SymVecMap rvecs_a = rinit_r.vec_vals;
        if (rvals_a.empty() && after.entry_block()) {
            MergedCapture rinit_m = merge_captured_edges_for_block(rctx, ha_main, rpre_a.captured_edges);
            rvals_a = rinit_m.vals;
            rvecs_a = rinit_m.vec_vals;
            for (size_t i = 0; i < after.entry_block()->param_count() && i < rp_vars.size(); ++i) {
                if (after.entry_block()->param(i)->type().is_vector()) rvecs_a[after.entry_block()->param(i)] = rp_vecs[i];
                else rvals_a[after.entry_block()->param(i)] = rp_vars[i];
            }
        }

        std::vector<BVNodeId> sym_r(nb, UINT32_MAX);
        std::vector<std::vector<BVNodeId>> sym_r_vec(nb);
        for (size_t k = 0; k < nb; ++k) {
            Type tb = hb->param(k)->type();
            if (tb.is_vector()) {
                uint32_t lanes = tb.vector_lanes();
                uint32_t ew = type_bv_width(tb.element_type());
                sym_r_vec[k].resize(lanes);
                for (uint32_t l = 0; l < lanes; ++l) {
                    sym_r_vec[k][l] = rctx.make_var("sr_" + std::to_string(k) + "_l" + std::to_string(l),
                                                    ew, tb.element_type().is_float());
                }
                rvecs_b[hb->param(k)] = sym_r_vec[k];
                rvecs_a[ha_rem->param(rem_map[k])] = sym_r_vec[k];
            } else {
                uint32_t w = type_bv_width(tb);
                sym_r[k] = rctx.make_var("sr_" + std::to_string(k), w, tb.is_float());
                rvals_b[hb->param(k)] = sym_r[k];
                rvals_a[ha_rem->param(rem_map[k])] = sym_r[k];
            }
        }

        InitMemEnv rem_mem;
        SymExecRegionConfig rcfg_b;
        rcfg_b.start_block = hb;
        rcfg_b.capture_block = hb;
        rcfg_b.param_vec_vars = rp_vecs;
        rcfg_b.initial_vals = std::move(rvals_b);
        rcfg_b.initial_vec_vals = std::move(rvecs_b);

        SymExecRegionConfig rcfg_a;
        rcfg_a.start_block = ha_rem;
        rcfg_a.capture_block = ha_rem;
        rcfg_a.param_vec_vars = rp_vecs;
        rcfg_a.initial_vals = std::move(rvals_a);
        rcfg_a.initial_vec_vals = std::move(rvecs_a);

        SymExecOutput rout_b = symbolically_execute_mir_region(rctx, before, rp_vars, rem_mem, ro, rcfg_b);
        SymExecOutput rout_a = symbolically_execute_mir_region(rctx, after, rp_vars, rem_mem, ro, rcfg_a);
        if (!rout_b.supported || !rout_a.supported) continue;

        MergedCapture rnxt_b = merge_captured_edges_for_block(rctx, hb, rout_b.captured_edges);
        MergedCapture rnxt_a = merge_captured_edges_for_block(rctx, ha_rem, rout_a.captured_edges);

        BVNodeId r_obs = build_region_obs_diff(rctx, rctx.make_const(1, 1), rem_mem, rout_b, rout_a,
                                               before.return_type(), opts);
        if (!is_unsat_decomposed(rctx, rctx.make_const(1, 1), r_obs, opts.max_sat_conflicts)) {
            res.diagnostic = "coupled: ob4_obs failed";
            continue;
        }
        BVNodeId r_no_abort = bv_and(rctx,
            bv_and(rctx, rctx.make_unary(BVOp::Not, rout_b.guard_failed, 1),
                         rctx.make_unary(BVOp::Not, rout_a.guard_failed, 1)),
            bv_and(rctx, rctx.make_unary(BVOp::Not, rout_b.trapped, 1),
                         rctx.make_unary(BVOp::Not, rout_a.trapped, 1)));
        if (!is_unsat_decomposed(rctx, r_no_abort, rctx.make_binary(BVOp::Xor, rnxt_b.cond, rnxt_a.cond, 1),
                                 opts.max_sat_conflicts)) {
            res.diagnostic = "coupled: ob4_cond failed";
            continue;
        }
        BVNodeId r_both = bv_and(rctx, r_no_abort, bv_and(rctx, rnxt_b.cond, rnxt_a.cond));
        bool r_args_ok = true;
        for (size_t k = 0; k < nb; ++k) {
            BVNodeId kne = compare_captured_arg(rctx, hb->param(k)->type(),
                                                rnxt_b.args[k], rnxt_a.args[rem_map[k]],
                                                rnxt_b.vec_args[k], rnxt_a.vec_args[rem_map[k]]);
            if (!is_unsat_decomposed(rctx, r_both, kne, opts.max_sat_conflicts)) { r_args_ok = false; break; }
        }
        if (r_args_ok) {
            res.status = EquivStatus::ProvenEquivalent;
            return res;
        }
        res.diagnostic = "coupled: ob4_args failed";
    }

    return res;
}

} // namespace

EquivResult verify_mir_coupled_loop_equivalence(
    const Function& before,
    const Function& after,
    const EquivOptions& opts) {
    EquivResult res;
    res.status = EquivStatus::Unknown;

    std::vector<const BasicBlock*> headers_b = find_loop_headers_rpo(before);
    std::vector<const BasicBlock*> headers_a = find_loop_headers_rpo(after);
    if (headers_b.size() != 1) return res;

    if (headers_a.size() == 1) {
        return verify_single_header_affine_coupled(before, after, headers_b[0], headers_a[0], opts);
    }
    if (headers_a.size() == 2) {
        EquivResult r0 = verify_main_plus_rem_coupled(before, after, headers_b[0], headers_a[0], headers_a[1], opts);
        if (r0.is_equivalent()) return r0;
        EquivResult r1 = verify_main_plus_rem_coupled(before, after, headers_b[0], headers_a[1], headers_a[0], opts);
        if (r1.is_equivalent()) return r1;
        r0.diagnostic += " | alt: " + r1.diagnostic;
        return r0;
    }
    return res;
}

} // namespace brass::verify::detail
