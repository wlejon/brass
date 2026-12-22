#include <brass/verify/smt_equiv.hpp>
#include "arm64_lir_fn_sym_exec.hpp"
#include "certified_vc_internal.hpp"
#include "mir_sym_exec.hpp"
#include "x64_lir_fn_sym_exec.hpp"

#include <algorithm>
#include <sstream>
#include <vector>

namespace brass::verify {

using codegen::LirFunction;

namespace {

// ---------------------------------------------------------------------------
// x64 Pre-RA LIR == Post-RA LIR (including ABI/callee-saved/SP/RBP/reserved preservation)
// ---------------------------------------------------------------------------

struct BuiltX64RegallocQuery {
    explicit BuiltX64RegallocQuery(bool raw_no_rewrite = false) : ctx(raw_no_rewrite) {}
    BVContext ctx;
    X64LirExecResult out_pre;
    X64LirExecResult out_post;
    BVNodeId trap_diff = 0, ret_diff = 0, mem_diff = 0, reg_diff = 0, mismatch = 0;
    EquivStatus early_status = EquivStatus::ProvenEquivalent;
    std::string early_diag;
};

BuiltX64RegallocQuery build_x64_regalloc_query(
    const Function& mir_fn,
    const LirFunction& pre_ra,
    const LirFunction& post_ra,
    const EquivOptions& opts,
    bool raw_no_rewrite) {

    BuiltX64RegallocQuery q(raw_no_rewrite);
    std::vector<BVNodeId> param_vars;
    for (size_t i = 0; i < mir_fn.param_count(); ++i) {
        Type pt = mir_fn.param_type(i);
        uint32_t w = x64_mir_type_width(pt);
        if (w == 0) {
            q.early_status = EquivStatus::Unsupported;
            q.early_diag = "Unsupported parameter type in x64 regalloc verifier";
            return q;
        }
        param_vars.push_back(q.ctx.make_var("arg" + std::to_string(i), w, pt.is_float()));
    }
    if (!mir_fn.return_type().is_void() && x64_mir_type_width(mir_fn.return_type()) == 0) {
        q.early_status = EquivStatus::Unsupported;
        q.early_diag = "Unsupported return type in x64 regalloc verifier";
        return q;
    }

    InitMemEnv init_mem;
    X64EntryInitEnv shared_entry;
    shared_entry.ensure_init(q.ctx);

    q.out_pre = symbolically_execute_x64_lir(q.ctx, mir_fn, pre_ra, param_vars, init_mem, opts, &shared_entry);
    if (!q.out_pre.supported) {
        q.early_status = EquivStatus::Unsupported;
        q.early_diag = "pre-RA x64 LIR unsupported: " + q.out_pre.error_msg;
        return q;
    }
    q.out_post = symbolically_execute_x64_lir(q.ctx, mir_fn, post_ra, param_vars, init_mem, opts, &shared_entry);
    if (!q.out_post.supported) {
        q.early_status = EquivStatus::Unsupported;
        q.early_diag = "post-RA x64 LIR unsupported: " + q.out_post.error_msg;
        return q;
    }

    q.trap_diff = q.ctx.make_binary(BVOp::Xor, q.out_pre.trapped, q.out_post.trapped, 1);
    BVNodeId no_trap = q.ctx.make_binary(
        BVOp::And, q.ctx.make_unary(BVOp::Not, q.out_pre.trapped, 1),
        q.ctx.make_unary(BVOp::Not, q.out_post.trapped, 1), 1);
    BVNodeId both_ret = q.ctx.make_binary(BVOp::And, q.out_pre.returned, q.out_post.returned, 1);
    BVNodeId can_cmp_ret = q.ctx.make_binary(BVOp::And, no_trap, both_ret, 1);
    q.ret_diff = q.ctx.make_binary(
        BVOp::And, no_trap, q.ctx.make_binary(BVOp::Xor, q.out_pre.returned, q.out_post.returned, 1), 1);
    if (!mir_fn.return_type().is_void()) {
        q.ret_diff = q.ctx.make_binary(
            BVOp::Or, q.ret_diff,
            q.ctx.make_binary(BVOp::And, can_cmp_ret,
                              q.ctx.make_binary(BVOp::Ne, q.out_pre.ret_val, q.out_post.ret_val, 1), 1), 1);
    }

    // Verify post-RA preserves RSP, RBP, reserved_gprs (except forced_saved_gprs),
    // and every callee-saved GPR/XMM not declared in saved_callee_gprs/xmms.
    q.reg_diff = q.ctx.make_const(0, 1);
    const uint32_t saved_gprs = post_ra.frame.saved_callee_gprs | post_ra.forced_saved_gprs;
    const uint32_t saved_xmms = post_ra.frame.saved_callee_xmms;
    const uint32_t must_preserve_gprs =
        (uint32_t{1} << static_cast<uint8_t>(x64::GPR::RSP)) |
        (uint32_t{1} << static_cast<uint8_t>(x64::GPR::RBP)) |
        (post_ra.reserved_gprs & ~post_ra.forced_saved_gprs) |
        (post_ra.calling_conv.callee_saved_gpr_mask() & ~saved_gprs);
    const uint32_t must_preserve_xmms = post_ra.calling_conv.callee_saved_xmm_mask() & ~saved_xmms;
    for (uint8_t r = 0; r < 16; ++r) {
        if (must_preserve_gprs & (uint32_t{1} << r)) {
            BVNodeId ne = q.ctx.make_binary(BVOp::Ne, q.out_post.ret_gprs[r], shared_entry.gprs[r], 1);
            q.reg_diff = q.ctx.make_binary(BVOp::Or, q.reg_diff, q.ctx.make_binary(BVOp::And, can_cmp_ret, ne, 1), 1);
        }
        if (must_preserve_xmms & (uint32_t{1} << r)) {
            BVNodeId ne = q.ctx.make_binary(BVOp::Ne, q.out_post.ret_xmms[r], shared_entry.xmms[r], 1);
            q.reg_diff = q.ctx.make_binary(BVOp::Or, q.reg_diff, q.ctx.make_binary(BVOp::And, can_cmp_ret, ne, 1), 1);
        }
    }

    q.mem_diff = q.ctx.make_const(0, 1);
    if (opts.check_memory) {
        std::vector<BVNodeId> addrs;
        for (const auto* sl : {&q.out_pre.stores, &q.out_post.stores}) {
            for (const auto& s : *sl) {
                if (s.is_synthetic_stack_arg) continue;
                for (uint32_t b = 0; b < s.num_bytes; ++b) {
                    BVNodeId ba = (b == 0) ? s.addr : q.ctx.make_binary(BVOp::Add, s.addr, q.ctx.make_const(b, 64), 64);
                    if (std::find(addrs.begin(), addrs.end(), ba) == addrs.end()) addrs.push_back(ba);
                }
            }
        }
        for (BVNodeId ba : addrs) {
            BVNodeId m_ne = q.ctx.make_binary(
                BVOp::Ne, read_byte_at(q.ctx, init_mem, q.out_pre.stores, ba),
                read_byte_at(q.ctx, init_mem, q.out_post.stores, ba), 1);
            q.mem_diff = q.ctx.make_binary(BVOp::Or, q.mem_diff, q.ctx.make_binary(BVOp::And, no_trap, m_ne, 1), 1);
        }
    }
    q.mismatch = q.ctx.make_binary(
        BVOp::Or, q.trap_diff,
        q.ctx.make_binary(BVOp::Or, q.ret_diff, q.ctx.make_binary(BVOp::Or, q.mem_diff, q.reg_diff, 1), 1), 1);
    return q;
}

std::string format_x64_regalloc_cex(
    const Function& mir_fn, const BuiltX64RegallocQuery& q, const std::vector<uint64_t>& model) {
    std::ostringstream d;
    d << "Pre-RA != Post-RA x64 LIR counterexample in @" << mir_fn.name()
      << " (trap_diff=" << q.ctx.eval_concrete(q.trap_diff, model)
      << ", ret_diff=" << q.ctx.eval_concrete(q.ret_diff, model)
      << ", mem_diff=" << q.ctx.eval_concrete(q.mem_diff, model)
      << ", reg_diff=" << q.ctx.eval_concrete(q.reg_diff, model);
    if (q.out_pre.ret_val != 0 && q.out_post.ret_val != 0) {
        d << ", pre_ret=0x" << std::hex << q.ctx.eval_concrete(q.out_pre.ret_val, model)
          << ", post_ret=0x" << q.ctx.eval_concrete(q.out_post.ret_val, model);
    }
    d << ")";
    return d.str();
}

std::vector<certified_vc_detail::ExpectedVcItem> build_x64_regalloc_vcs(BuiltX64RegallocQuery& q) {
    std::vector<certified_vc_detail::ExpectedVcItem> vcs = {{"x64_regalloc_mismatch", q.mismatch}};
    const bool pre_done = q.ctx.nodes()[q.out_pre.completed].op == BVOp::Const && q.ctx.nodes()[q.out_pre.completed].imm == 1;
    const bool post_done = q.ctx.nodes()[q.out_post.completed].op == BVOp::Const && q.ctx.nodes()[q.out_post.completed].imm == 1;
    if (!pre_done || !post_done) {
        BVNodeId both = q.ctx.make_binary(BVOp::And, q.out_pre.completed, q.out_post.completed, 1);
        vcs.push_back({"x64_regalloc_no_truncation", q.ctx.make_unary(BVOp::Not, both, 1)});
    }
    return vcs;
}

// ---------------------------------------------------------------------------
// AArch64 Pre-RA LIR == Post-RA LIR (including ABI/callee-saved/SP/FP/LR/reserved preservation)
// ---------------------------------------------------------------------------

struct BuiltArm64RegallocQuery {
    explicit BuiltArm64RegallocQuery(bool raw_no_rewrite = false) : ctx(raw_no_rewrite) {}
    BVContext ctx;
    Arm64LirExecResult out_pre;
    Arm64LirExecResult out_post;
    BVNodeId trap_diff = 0, ret_diff = 0, mem_diff = 0, reg_diff = 0, mismatch = 0;
    EquivStatus early_status = EquivStatus::ProvenEquivalent;
    std::string early_diag;
};

BuiltArm64RegallocQuery build_arm64_regalloc_query(
    const Function& mir_fn,
    const LirFunction& pre_ra,
    const LirFunction& post_ra,
    const EquivOptions& opts,
    bool raw_no_rewrite) {

    BuiltArm64RegallocQuery q(raw_no_rewrite);
    std::vector<BVNodeId> param_vars(mir_fn.param_count(), 0);
    std::vector<std::vector<BVNodeId>> param_vec_vars(mir_fn.param_count());
    for (size_t i = 0; i < mir_fn.param_count(); ++i) {
        Type pt = mir_fn.param_type(i);
        if (pt.is_v128()) {
            uint32_t lanes = pt.vector_lanes();
            uint32_t ew = type_bv_width(pt.element_type());
            bool is_fp = pt.element_type().is_float();
            param_vec_vars[i].resize(lanes);
            for (uint32_t l = 0; l < lanes; ++l) {
                param_vec_vars[i][l] = q.ctx.make_var(
                    "arg" + std::to_string(i) + "_l" + std::to_string(l), ew, is_fp);
            }
        } else {
            uint32_t w = type_bv_width(pt);
            if (w == 0) {
                q.early_status = EquivStatus::Unsupported;
                q.early_diag = "Unsupported parameter type in AArch64 regalloc verifier";
                return q;
            }
            param_vars[i] = q.ctx.make_var("arg" + std::to_string(i), w, pt.is_float());
        }
    }
    if (!mir_fn.return_type().is_void() && !mir_fn.return_type().is_v128() &&
        type_bv_width(mir_fn.return_type()) == 0) {
        q.early_status = EquivStatus::Unsupported;
        q.early_diag = "Unsupported return type in AArch64 regalloc verifier";
        return q;
    }

    InitMemEnv init_mem;
    Arm64EntryInitEnv shared_entry;
    shared_entry.ensure_init(q.ctx);

    q.out_pre = symbolically_execute_arm64_lir(
        q.ctx, mir_fn, pre_ra, param_vars, param_vec_vars, init_mem, opts, &shared_entry);
    if (!q.out_pre.supported) {
        q.early_status = EquivStatus::Unsupported;
        q.early_diag = "pre-RA AArch64 LIR unsupported: " + q.out_pre.error_msg;
        return q;
    }
    q.out_post = symbolically_execute_arm64_lir(
        q.ctx, mir_fn, post_ra, param_vars, param_vec_vars, init_mem, opts, &shared_entry);
    if (!q.out_post.supported) {
        q.early_status = EquivStatus::Unsupported;
        q.early_diag = "post-RA AArch64 LIR unsupported: " + q.out_post.error_msg;
        return q;
    }

    q.trap_diff = q.ctx.make_binary(BVOp::Xor, q.out_pre.trapped, q.out_post.trapped, 1);
    BVNodeId no_trap = q.ctx.make_binary(
        BVOp::And, q.ctx.make_unary(BVOp::Not, q.out_pre.trapped, 1),
        q.ctx.make_unary(BVOp::Not, q.out_post.trapped, 1), 1);
    BVNodeId both_ret = q.ctx.make_binary(BVOp::And, q.out_pre.returned, q.out_post.returned, 1);
    BVNodeId can_cmp_ret = q.ctx.make_binary(BVOp::And, no_trap, both_ret, 1);
    q.ret_diff = q.ctx.make_binary(
        BVOp::And, no_trap, q.ctx.make_binary(BVOp::Xor, q.out_pre.returned, q.out_post.returned, 1), 1);
    if (mir_fn.return_type().is_v128()) {
        if (q.out_pre.ret_vec.size() != q.out_post.ret_vec.size()) {
            q.early_status = EquivStatus::Unsupported;
            q.early_diag = "Vector return lane count mismatch in AArch64 regalloc verifier";
            return q;
        }
        BVNodeId any_lane_ne = q.ctx.make_const(0, 1);
        for (size_t li = 0; li < q.out_pre.ret_vec.size(); ++li) {
            any_lane_ne = q.ctx.make_binary(
                BVOp::Or, any_lane_ne, q.ctx.make_binary(BVOp::Ne, q.out_pre.ret_vec[li], q.out_post.ret_vec[li], 1), 1);
        }
        q.ret_diff = q.ctx.make_binary(BVOp::Or, q.ret_diff, q.ctx.make_binary(BVOp::And, can_cmp_ret, any_lane_ne, 1), 1);
    } else if (!mir_fn.return_type().is_void()) {
        q.ret_diff = q.ctx.make_binary(
            BVOp::Or, q.ret_diff,
            q.ctx.make_binary(BVOp::And, can_cmp_ret, q.ctx.make_binary(BVOp::Ne, q.out_pre.ret_val, q.out_post.ret_val, 1), 1), 1);
    }

    // Verify post-RA preserves SP (31), FP (29), LR (30), reserved_gprs (except forced_saved_gprs),
    // and every callee-saved GPR/FPR(low 64b) not declared in saved_callee_gprs/xmms.
    q.reg_diff = q.ctx.make_const(0, 1);
    const uint32_t saved_gprs = post_ra.frame.saved_callee_gprs | post_ra.forced_saved_gprs;
    const uint32_t saved_fprs = post_ra.frame.saved_callee_xmms;
    const uint32_t must_preserve_gprs =
        (uint32_t{1} << static_cast<uint8_t>(aarch64::GPR::FP)) |
        (uint32_t{1} << static_cast<uint8_t>(aarch64::GPR::LR)) |
        (uint32_t{1} << static_cast<uint8_t>(aarch64::GPR::SP)) |
        (post_ra.reserved_gprs & ~post_ra.forced_saved_gprs) |
        (post_ra.calling_conv.aarch64_callee_saved_gpr_mask() & ~saved_gprs);
    const uint32_t must_preserve_fprs = post_ra.calling_conv.aarch64_callee_saved_fpr_mask() & ~saved_fprs;
    for (uint8_t r = 0; r < 32; ++r) {
        if (must_preserve_gprs & (uint32_t{1} << r)) {
            BVNodeId ne = q.ctx.make_binary(BVOp::Ne, q.out_post.ret_gprs[r], shared_entry.gprs[r], 1);
            q.reg_diff = q.ctx.make_binary(BVOp::Or, q.reg_diff, q.ctx.make_binary(BVOp::And, can_cmp_ret, ne, 1), 1);
        }
        if (must_preserve_fprs & (uint32_t{1} << r)) {
            BVNodeId ne = q.ctx.make_binary(BVOp::Ne, q.out_post.ret_vec_lo[r], shared_entry.vec_lo[r], 1);
            q.reg_diff = q.ctx.make_binary(BVOp::Or, q.reg_diff, q.ctx.make_binary(BVOp::And, can_cmp_ret, ne, 1), 1);
        }
    }

    q.mem_diff = q.ctx.make_const(0, 1);
    if (opts.check_memory) {
        std::vector<BVNodeId> check_addrs;
        for (const auto* sl : {&q.out_pre.stores, &q.out_post.stores}) {
            for (const auto& s : *sl) {
                if (s.is_synthetic_stack_arg) continue;
                for (uint32_t b = 0; b < s.num_bytes; ++b) {
                    BVNodeId ba = (b == 0) ? s.addr : q.ctx.make_binary(BVOp::Add, s.addr, q.ctx.make_const(b, 64), 64);
                    if (std::find(check_addrs.begin(), check_addrs.end(), ba) == check_addrs.end()) {
                        check_addrs.push_back(ba);
                    }
                }
            }
        }
        for (BVNodeId ba : check_addrs) {
            BVNodeId pb = read_byte_at(q.ctx, init_mem, q.out_pre.stores, ba);
            BVNodeId qb = read_byte_at(q.ctx, init_mem, q.out_post.stores, ba);
            q.mem_diff = q.ctx.make_binary(
                BVOp::Or, q.mem_diff,
                q.ctx.make_binary(BVOp::And, no_trap, q.ctx.make_binary(BVOp::Ne, pb, qb, 1), 1), 1);
        }
    }
    q.mismatch = q.ctx.make_binary(
        BVOp::Or, q.trap_diff,
        q.ctx.make_binary(BVOp::Or, q.ret_diff, q.ctx.make_binary(BVOp::Or, q.mem_diff, q.reg_diff, 1), 1), 1);
    return q;
}

std::string format_arm64_regalloc_cex(
    const Function& mir_fn, const BuiltArm64RegallocQuery& q, const std::vector<uint64_t>& model) {
    std::ostringstream d;
    d << "Pre-RA != Post-RA AArch64 LIR counterexample in @" << mir_fn.name()
      << " (trap_diff=" << q.ctx.eval_concrete(q.trap_diff, model)
      << ", ret_diff=" << q.ctx.eval_concrete(q.ret_diff, model)
      << ", mem_diff=" << q.ctx.eval_concrete(q.mem_diff, model)
      << ", reg_diff=" << q.ctx.eval_concrete(q.reg_diff, model);
    if (q.out_pre.ret_val != 0 && q.out_post.ret_val != 0) {
        d << ", pre_ret=0x" << std::hex << q.ctx.eval_concrete(q.out_pre.ret_val, model)
          << ", post_ret=0x" << q.ctx.eval_concrete(q.out_post.ret_val, model);
    }
    d << ")";
    return d.str();
}

std::vector<certified_vc_detail::ExpectedVcItem> build_arm64_regalloc_vcs(BuiltArm64RegallocQuery& q) {
    std::vector<certified_vc_detail::ExpectedVcItem> vcs = {{"arm64_regalloc_mismatch", q.mismatch}};
    const bool pre_done = q.ctx.nodes()[q.out_pre.completed].op == BVOp::Const && q.ctx.nodes()[q.out_pre.completed].imm == 1;
    const bool post_done = q.ctx.nodes()[q.out_post.completed].op == BVOp::Const && q.ctx.nodes()[q.out_post.completed].imm == 1;
    if (!pre_done || !post_done) {
        BVNodeId both = q.ctx.make_binary(BVOp::And, q.out_pre.completed, q.out_post.completed, 1);
        vcs.push_back({"arm64_regalloc_no_truncation", q.ctx.make_unary(BVOp::Not, both, 1)});
    }
    return vcs;
}

} // namespace

CertifiedMirEquivResult verify_x64_regalloc_equivalence_certified(
    const Function& mir_fn,
    const codegen::LirFunction& pre_ra,
    const codegen::LirFunction& post_ra,
    const CertifiedMirEquivOptions& opts) {
    using namespace certified_vc_detail;
    BuiltX64RegallocQuery q = build_x64_regalloc_query(mir_fn, pre_ra, post_ra, opts.equiv_opts, opts.raw_no_rewrite);
    if (q.early_status != EquivStatus::ProvenEquivalent || q.out_pre.hit_truncation || q.out_post.hit_truncation) {
        CertifiedMirEquivResult out;
        out.constructed_without_rewrites = opts.raw_no_rewrite;
        out.equiv = (q.early_status != EquivStatus::ProvenEquivalent)
            ? EquivResult{q.early_status, {}, q.early_diag}
            : EquivResult{EquivStatus::Unknown, {}, "Bounded loop unrolling truncated certified x64 regalloc check"};
        return out;
    }
    return solve_vc_list_certified_result(
        q.ctx, build_x64_regalloc_vcs(q),
        "Pre-RA == Post-RA x64 LIR certified query for @" + std::string(mir_fn.name()), opts,
        [&](const std::vector<uint64_t>& model) { return format_x64_regalloc_cex(mir_fn, q, model); });
}

bool verify_x64_regalloc_certificate(
    const Function& mir_fn,
    const codegen::LirFunction& pre_ra,
    const codegen::LirFunction& post_ra,
    const CertifiedMirEquivResult& cert,
    const CertifiedMirEquivOptions& opts,
    std::string* err_out) {
    using namespace certified_vc_detail;
    BuiltX64RegallocQuery q = build_x64_regalloc_query(mir_fn, pre_ra, post_ra, opts.equiv_opts, opts.raw_no_rewrite);
    if (q.early_status != EquivStatus::ProvenEquivalent || q.out_pre.hit_truncation || q.out_post.hit_truncation) {
        return fail_cert(err_out, "re-derived x64 regalloc query failed or truncated: " + q.early_diag);
    }
    return verify_vc_list_result_zero_sat(
        q.ctx, build_x64_regalloc_vcs(q),
        "Pre-RA == Post-RA x64 LIR certified query for @" + std::string(mir_fn.name()),
        cert, opts, err_out);
}

CertifiedMirEquivResult verify_arm64_regalloc_equivalence_certified(
    const Function& mir_fn,
    const codegen::LirFunction& pre_ra,
    const codegen::LirFunction& post_ra,
    const CertifiedMirEquivOptions& opts) {
    using namespace certified_vc_detail;
    BuiltArm64RegallocQuery q = build_arm64_regalloc_query(mir_fn, pre_ra, post_ra, opts.equiv_opts, opts.raw_no_rewrite);
    if (q.early_status != EquivStatus::ProvenEquivalent || q.out_pre.hit_truncation || q.out_post.hit_truncation) {
        CertifiedMirEquivResult out;
        out.constructed_without_rewrites = opts.raw_no_rewrite;
        out.equiv = (q.early_status != EquivStatus::ProvenEquivalent)
            ? EquivResult{q.early_status, {}, q.early_diag}
            : EquivResult{EquivStatus::Unknown, {}, "Bounded loop unrolling truncated certified AArch64 regalloc check"};
        return out;
    }
    return solve_vc_list_certified_result(
        q.ctx, build_arm64_regalloc_vcs(q),
        "Pre-RA == Post-RA AArch64 LIR certified query for @" + std::string(mir_fn.name()), opts,
        [&](const std::vector<uint64_t>& model) { return format_arm64_regalloc_cex(mir_fn, q, model); });
}

bool verify_arm64_regalloc_certificate(
    const Function& mir_fn,
    const codegen::LirFunction& pre_ra,
    const codegen::LirFunction& post_ra,
    const CertifiedMirEquivResult& cert,
    const CertifiedMirEquivOptions& opts,
    std::string* err_out) {
    using namespace certified_vc_detail;
    BuiltArm64RegallocQuery q = build_arm64_regalloc_query(mir_fn, pre_ra, post_ra, opts.equiv_opts, opts.raw_no_rewrite);
    if (q.early_status != EquivStatus::ProvenEquivalent || q.out_pre.hit_truncation || q.out_post.hit_truncation) {
        return fail_cert(err_out, "re-derived AArch64 regalloc query failed or truncated: " + q.early_diag);
    }
    return verify_vc_list_result_zero_sat(
        q.ctx, build_arm64_regalloc_vcs(q),
        "Pre-RA == Post-RA AArch64 LIR certified query for @" + std::string(mir_fn.name()),
        cert, opts, err_out);
}

} // namespace brass::verify
