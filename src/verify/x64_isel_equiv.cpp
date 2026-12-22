#include <brass/verify/smt_equiv.hpp>
#include <brass/target/x64/x64_isel.hpp>
#include <brass/target/target.hpp>
#include <brass/target/calling_conv.hpp>
#include <brass/mir/function.hpp>
#include "certified_vc_internal.hpp"
#include "mir_sym_exec.hpp"
#include "x64_lir_fn_sym_exec.hpp"

#include <algorithm>
#include <sstream>
#include <vector>

namespace brass::verify {

using codegen::LirFunction;

namespace {

bool is_supported_x64_vec_type(Type t) noexcept {
    return (t.is_v128() || t.is_v256()) && type_bv_width(t.element_type()) > 0;
}

struct BuiltX64IselQuery {
    explicit BuiltX64IselQuery(bool raw_no_rewrite = false) : ctx(raw_no_rewrite) {}
    BVContext ctx;
    SymExecOutput out_mir;
    X64LirExecResult out_lir;
    BVNodeId trap_diff = 0, ret_diff = 0, mem_diff = 0, mismatch = 0;
    EquivStatus early_status = EquivStatus::ProvenEquivalent;
    std::string early_diag;
};

BuiltX64IselQuery build_x64_isel_query(
    const Function& mir_fn, const LirFunction& lir_fn, const EquivOptions& opts,
    bool raw_no_rewrite, bool strict_certified) {
    BuiltX64IselQuery q(raw_no_rewrite);
    std::vector<BVNodeId> param_vars;
    std::vector<std::vector<BVNodeId>> param_vec_vars(mir_fn.param_count());
    for (size_t i = 0; i < mir_fn.param_count(); ++i) {
        Type pt = mir_fn.param_type(i);
        if (is_supported_x64_vec_type(pt)) {
            const uint32_t ew = type_bv_width(pt.element_type());
            const bool is_fl = pt.element_type().is_float();
            param_vec_vars[i].reserve(pt.vector_lanes());
            for (uint32_t l = 0; l < pt.vector_lanes(); ++l) {
                param_vec_vars[i].push_back(
                    q.ctx.make_var("arg" + std::to_string(i) + "_l" + std::to_string(l), ew, is_fl));
            }
            param_vars.push_back(0);
            continue;
        }
        uint32_t w = x64_mir_type_width(pt);
        if (w == 0) {
            q.early_status = EquivStatus::Unsupported;
            q.early_diag = "Unsupported parameter type in x64 ISel verifier";
            return q;
        }
        param_vars.push_back(q.ctx.make_var("arg" + std::to_string(i), w, pt.is_float()));
    }
    const Type rty = mir_fn.return_type();
    if (!rty.is_void() && !is_supported_x64_vec_type(rty) && x64_mir_type_width(rty) == 0) {
        q.early_status = EquivStatus::Unsupported;
        q.early_diag = "Unsupported return type in x64 ISel verifier";
        return q;
    }
    InitMemEnv init_mem;
    SymExecRegionConfig rcfg;
    rcfg.param_vec_vars = param_vec_vars;
    rcfg.forbid_solver_rewrites = strict_certified;
    q.out_mir = symbolically_execute_mir_region(q.ctx, mir_fn, param_vars, init_mem, opts, rcfg);
    if (!q.out_mir.supported || (strict_certified && (q.out_mir.has_type_error || !q.out_mir.guard_exits.empty()))) {
        q.early_status = EquivStatus::Unsupported;
        q.early_diag = !q.out_mir.guard_exits.empty() ? "MIR guards unsupported in certified x64 ISel" : q.out_mir.error_msg;
        return q;
    }
    q.out_lir = symbolically_execute_x64_lir(
        q.ctx, mir_fn, lir_fn, param_vars, init_mem, opts, nullptr, param_vec_vars);
    if (!q.out_lir.supported) {
        q.early_status = EquivStatus::Unsupported;
        q.early_diag = q.out_lir.error_msg;
        return q;
    }

    // x64 `idiv_wrapping` traps on zero divisor and refines MIR signed INT_MIN / -1
    // UB (`sdiv_ovf_trapped`) into wrapping; all other MIR traps must still trap.
    BVNodeId lir_extra_trap = q.ctx.make_binary(
        BVOp::And, q.out_lir.trapped, q.ctx.make_unary(BVOp::Not, q.out_mir.trapped, 1), 1);
    BVNodeId mir_missed_trap = q.ctx.make_binary(
        BVOp::And, q.out_mir.trapped,
        q.ctx.make_binary(BVOp::And, q.ctx.make_unary(BVOp::Not, q.out_lir.trapped, 1),
                          q.ctx.make_unary(BVOp::Not, q.out_mir.sdiv_ovf_trapped, 1), 1), 1);
    q.trap_diff = q.ctx.make_binary(BVOp::Or, lir_extra_trap, mir_missed_trap, 1);
    BVNodeId no_trap = q.ctx.make_binary(
        BVOp::And, q.ctx.make_unary(BVOp::Not, q.out_mir.trapped, 1),
        q.ctx.make_unary(BVOp::Not, q.out_lir.trapped, 1), 1);
    BVNodeId both_ret = q.ctx.make_binary(BVOp::And, q.out_mir.returned, q.out_lir.returned, 1);
    BVNodeId can_cmp_ret = q.ctx.make_binary(BVOp::And, no_trap, both_ret, 1);
    q.ret_diff = strict_certified
        ? q.ctx.make_binary(BVOp::And, no_trap, q.ctx.make_binary(BVOp::Xor, q.out_mir.returned, q.out_lir.returned, 1), 1)
        : q.ctx.make_const(0, 1);
    if (is_supported_x64_vec_type(rty)) {
        if (q.out_mir.ret_vec.size() != q.out_lir.ret_vec.size()) {
            q.early_status = EquivStatus::Unsupported;
            q.early_diag = "Vector return lane count mismatch in x64 ISel verifier";
            return q;
        }
        BVNodeId any_lane_ne = q.ctx.make_const(0, 1);
        for (size_t li = 0; li < q.out_mir.ret_vec.size(); ++li) {
            any_lane_ne = q.ctx.make_binary(
                BVOp::Or, any_lane_ne, q.ctx.make_binary(BVOp::Ne, q.out_mir.ret_vec[li], q.out_lir.ret_vec[li], 1), 1);
        }
        q.ret_diff = q.ctx.make_binary(BVOp::Or, q.ret_diff, q.ctx.make_binary(BVOp::And, can_cmp_ret, any_lane_ne, 1), 1);
    } else if (!rty.is_void()) {
        q.ret_diff = q.ctx.make_binary(BVOp::Or, q.ret_diff,
            q.ctx.make_binary(BVOp::And, can_cmp_ret,
                              q.ctx.make_binary(BVOp::Ne, q.out_mir.ret_val, q.out_lir.ret_val, 1), 1), 1);
    }
    q.mem_diff = q.ctx.make_const(0, 1);
    if (opts.check_memory) {
        std::vector<BVNodeId> addrs;
        for (const auto* sl : {&q.out_mir.stores, &q.out_lir.stores}) {
            for (const auto& s : *sl) {
                if (s.is_synthetic_stack_arg || (!strict_certified && s.is_local_alloca)) continue;
                for (uint32_t b = 0; b < s.num_bytes; ++b) {
                    BVNodeId ba = (b == 0) ? s.addr : q.ctx.make_binary(BVOp::Add, s.addr, q.ctx.make_const(b, 64), 64);
                    if (std::find(addrs.begin(), addrs.end(), ba) == addrs.end()) addrs.push_back(ba);
                }
            }
        }
        for (BVNodeId ba : addrs) {
            BVNodeId m_ne = q.ctx.make_binary(BVOp::Ne, read_byte_at(q.ctx, init_mem, q.out_mir.stores, ba),
                                              read_byte_at(q.ctx, init_mem, q.out_lir.stores, ba), 1);
            q.mem_diff = q.ctx.make_binary(BVOp::Or, q.mem_diff, q.ctx.make_binary(BVOp::And, no_trap, m_ne, 1), 1);
        }
    }
    q.mismatch = q.ctx.make_binary(BVOp::Or, q.trap_diff, q.ctx.make_binary(BVOp::Or, q.ret_diff, q.mem_diff, 1), 1);
    return q;
}

std::string format_x64_isel_cex(const Function& mir_fn, const BuiltX64IselQuery& q, const std::vector<uint64_t>& model) {
    std::ostringstream d;
    d << "MIR != x64 LIR counterexample in @" << mir_fn.name()
      << " (trap_diff=" << q.ctx.eval_concrete(q.trap_diff, model) << ", ret_diff=" << q.ctx.eval_concrete(q.ret_diff, model)
      << ", mem_diff=" << q.ctx.eval_concrete(q.mem_diff, model);
    if (q.out_mir.ret_val != 0 && q.out_lir.ret_val != 0) {
        d << ", mir_ret=0x" << std::hex << q.ctx.eval_concrete(q.out_mir.ret_val, model)
          << ", lir_ret=0x" << q.ctx.eval_concrete(q.out_lir.ret_val, model) << std::dec;
    }
    d << ")";
    return d.str();
}

std::vector<certified_vc_detail::ExpectedVcItem> build_x64_isel_vcs(BuiltX64IselQuery& q) {
    std::vector<certified_vc_detail::ExpectedVcItem> vcs = {{"x64_isel_mismatch", q.mismatch}};
    const bool m_done = q.ctx.nodes()[q.out_mir.completed].op == BVOp::Const && q.ctx.nodes()[q.out_mir.completed].imm == 1;
    const bool l_done = q.ctx.nodes()[q.out_lir.completed].op == BVOp::Const && q.ctx.nodes()[q.out_lir.completed].imm == 1;
    if (!m_done || !l_done) {
        vcs.push_back({"x64_isel_no_truncation",
                       q.ctx.make_unary(BVOp::Not, q.ctx.make_binary(BVOp::And, q.out_mir.completed, q.out_lir.completed, 1), 1)});
    }
    return vcs;
}

} // namespace

EquivResult verify_x64_isel_equivalence(const Function& mir_fn, const LirFunction& lir_fn, const EquivOptions& opts) {
    BuiltX64IselQuery q = build_x64_isel_query(mir_fn, lir_fn, opts, false, false);
    if (q.early_status != EquivStatus::ProvenEquivalent) return {q.early_status, {}, q.early_diag};
    SolveOutcome solved = solve_nonzero(q.ctx, q.mismatch, opts.max_sat_conflicts);
    if (solved.status == SolveOutcome::Unsat) {
        if (q.out_mir.hit_truncation || q.out_lir.hit_truncation) return {EquivStatus::Unknown, {}, "Bounded loop unrolling truncated x64 ISel check"};
        return {EquivStatus::ProvenEquivalent, {}, {}};
    }
    if (solved.status == SolveOutcome::Unknown) return {EquivStatus::Unknown, {}, "Solver returned Unknown for x64 ISel check"};
    return {EquivStatus::Counterexample, {}, format_x64_isel_cex(mir_fn, q, solved.model)};
}

CertifiedMirEquivResult verify_x64_isel_equivalence_certified(
    const Function& mir_fn, const LirFunction& lir_fn, const CertifiedMirEquivOptions& opts) {
    using namespace certified_vc_detail;
    BuiltX64IselQuery q = build_x64_isel_query(mir_fn, lir_fn, opts.equiv_opts, opts.raw_no_rewrite, true);
    if (q.early_status != EquivStatus::ProvenEquivalent || q.out_mir.hit_truncation || q.out_lir.hit_truncation) {
        CertifiedMirEquivResult out;
        out.constructed_without_rewrites = opts.raw_no_rewrite;
        out.equiv = (q.early_status != EquivStatus::ProvenEquivalent)
            ? EquivResult{q.early_status, {}, q.early_diag}
            : EquivResult{EquivStatus::Unknown, {}, "Bounded loop unrolling truncated certified x64 ISel check"};
        return out;
    }
    return solve_vc_list_certified_result(
        q.ctx, build_x64_isel_vcs(q), "MIR == x64 LIR certified query for @" + std::string(mir_fn.name()), opts,
        [&](const std::vector<uint64_t>& model) { return format_x64_isel_cex(mir_fn, q, model); });
}

bool verify_x64_isel_certificate(
    const Function& mir_fn, const LirFunction& lir_fn, const CertifiedMirEquivResult& cert,
    const CertifiedMirEquivOptions& opts, std::string* err_out) {
    using namespace certified_vc_detail;
    BuiltX64IselQuery q = build_x64_isel_query(mir_fn, lir_fn, opts.equiv_opts, opts.raw_no_rewrite, true);
    if (q.early_status != EquivStatus::ProvenEquivalent || q.out_mir.hit_truncation || q.out_lir.hit_truncation)
        return fail_cert(err_out, "re-derived x64 ISel query failed or truncated: " + q.early_diag);
    return verify_vc_list_result_zero_sat(
        q.ctx, build_x64_isel_vcs(q), "MIR == x64 LIR certified query for @" + std::string(mir_fn.name()),
        cert, opts, err_out);
}

static std::unique_ptr<LirFunction> lower_x64_for_verify(const Function& mir_fn, bool avx) {
    x64::X64ISel isel(Target::x64_linux(), CallingConvention::sysv64());
    isel.set_avx(avx);
    return isel.lower(mir_fn);
}

EquivResult verify_x64_isel(const Function& mir_fn, bool avx, const EquivOptions& opts) {
    auto lir_fn = lower_x64_for_verify(mir_fn, avx);
    return lir_fn ? verify_x64_isel_equivalence(mir_fn, *lir_fn, opts)
                  : EquivResult{EquivStatus::Unsupported, {}, "X64ISel::lower returned null"};
}

CertifiedMirEquivResult verify_x64_isel_certified(const Function& mir_fn, bool avx, const CertifiedMirEquivOptions& opts) {
    auto lir_fn = lower_x64_for_verify(mir_fn, avx);
    if (!lir_fn) { CertifiedMirEquivResult out; out.equiv = {EquivStatus::Unsupported, {}, "X64ISel::lower returned null"}; return out; }
    return verify_x64_isel_equivalence_certified(mir_fn, *lir_fn, opts);
}

} // namespace brass::verify
