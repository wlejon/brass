#include "mir_sym_exec.hpp"
#include <brass/mir/function.hpp>
#include <brass/mir/block.hpp>
#include <brass/mir/instruction.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/interpreter/narrow_int.hpp>
#include <bit>
#include <cstring>
#include <string>
#include <vector>

namespace brass::verify {

namespace {

bool is_pure_math_intrinsic(std::string_view sym) {
    static constexpr std::string_view kPure[] = {
        "ptx_rcp",      "ptx_rcp_approx", "ptx_div_approx", "ptx_ex2",       "ptx_lg2",
        "ptx_exp",      "ptx_log",        "ptx_rsqrt",      "ptx_sqrt",      "ptx_sqrt_rn",
        "ptx_fabs",     "ptx_fmin",       "ptx_fmax",       "ptx_sin",       "ptx_cos",
        "ptx_tanh",     "ptx_clamp",      "ptx_mix",        "ptx_smoothstep","ptx_step",
        "ptx_fma",      "ptx_selp",       "ptx_f16_to_f32", "ptx_f32_to_f16","ptx_i32_to_f32",
        "ptx_i64_to_f32","ptx_u32_to_f32","ptx_u64_to_f32", "ptx_f32_to_i32","ptx_f32_to_u32",
        "ptx_f32_to_f64","ptx_f64_to_f32",
        "rsqrtf", "rsqrt", "sqrtf", "sqrt", "sinf", "sin", "cosf", "cos", "tanf", "tan",
        "tanhf", "tanh", "expf", "exp", "ex2f", "ex2", "exp2f", "exp2", "logf", "log",
        "lg2f", "lg2", "log2f", "log2", "fabsf", "fabs", "fminf", "fmin", "fmaxf", "fmax",
        "floorf", "floor", "ceilf", "ceil", "roundf", "round", "truncf", "trunc",
        "fmaf", "fma", "powf", "pow", "clampf", "mixf", "smoothstepf", "stepf",
        "i32_to_f32", "f32_to_i32",
    };
    for (std::string_view k : kPure) {
        if (sym == k) return true;
    }
    return false;
}

} // namespace

bool symbolically_execute_scalar_inst(SymScalarExecState& st, const Instruction* inst) {
    BVContext& ctx = st.ctx;
    const Function& fn = st.fn;
    InitMemEnv& init_mem = st.init_mem;
    const EquivOptions& opts = st.opts;
    const SymExecRegionConfig& region_cfg = st.region_cfg;
    SymExecOutput& out = st.out;
    const auto& rpo = st.rpo;
    const size_t bi = st.bi;
    const uint32_t level = st.level;
    const uint32_t ret_w = st.ret_w;
    BVNodeId& cur_cond = st.cur_cond;
    auto& vals = st.vals;
    auto& vec_vals = st.vec_vals;
    auto& alloca_bases = st.alloca_bases;

    Opcode op = inst->opcode();
    uint32_t res_w = type_bv_width(inst->type());

    auto get_op = [&](size_t idx) -> BVNodeId {
        const Value* v = inst->operand(idx);
        if (!v) {
            out.has_type_error = true;
            out.error_msg = "Null instruction operand";
            return ctx.make_const(0, 64);
        }
        auto it = vals.find(v);
        if (it == vals.end()) {
            out.has_type_error = true;
            std::string def = "an entry value";
            for (size_t di = 0; di < rpo.size(); ++di) {
                for (size_t pi = 0; pi < rpo[di]->param_count(); ++pi) {
                    if (rpo[di]->param(pi) == v) {
                        def = "a parameter of block " + std::string(rpo[di]->name()) + " #" + std::to_string(di);
                    }
                }
                for (const Instruction* d = rpo[di]->head(); d; d = d->next()) {
                    if (d->result() == v) {
                        def = std::string(opcode_name(d->opcode())) + " in block " +
                              std::string(rpo[di]->name()) + " #" + std::to_string(di);
                    }
                }
            }
            if (out.error_msg.empty()) {
                out.error_msg = "Use of undefined/undominated SSA value (" + def + ") by " +
                                std::string(opcode_name(op)) + " in block " + std::string(rpo[bi]->name()) +
                                " #" + std::to_string(bi) + " at level " + std::to_string(level);
            }
            uint32_t w = type_bv_width(v->type());
            return ctx.make_const(0, w ? w : 64);
        }
        return it->second;
    };
    auto set_res = [&](BVNodeId id) {
        if (inst->result()) vals[inst->result()] = id;
    };

    switch (op) {
        case Opcode::iconst_i32:
            if (inst->type() != Type::i32()) out.has_type_error = true;
            set_res(ctx.make_const(static_cast<uint32_t>(inst->imm_i32()), 32));
            break;
        case Opcode::iconst_i64:
            if (inst->type() != Type::i64()) out.has_type_error = true;
            set_res(ctx.make_const(static_cast<uint64_t>(inst->imm_i64()), 64));
            break;
        case Opcode::fconst_f64: {
            if (inst->type() == Type::f32()) {
                float f = static_cast<float>(inst->imm_f64());
                uint32_t bits = 0;
                std::memcpy(&bits, &f, 4);
                set_res(ctx.make_const(bits, 32));
            } else {
                if (inst->type() != Type::f64()) out.has_type_error = true;
                uint64_t bits = 0;
                double d = inst->imm_f64();
                std::memcpy(&bits, &d, 8);
                set_res(ctx.make_const(bits, 64));
            }
            break;
        }
        case Opcode::patchable_const_i32: set_res(init_mem.get_patchable_const(ctx, inst->symbol(), 32)); break;
        case Opcode::patchable_const_i64: set_res(init_mem.get_patchable_const(ctx, inst->symbol(), 64)); break;
        case Opcode::sext_i64:
            if (!inst->operand(0) || inst->operand(0)->type() != Type::i32() || inst->type() != Type::i64())
                out.has_type_error = true;
            set_res(ctx.make_sext(coerce_width(ctx, get_op(0), 32, true), 32));
            break;
        case Opcode::zext_i64: {
            BVNodeId a = get_op(0);
            if (!inst->operand(0) ||
                (inst->operand(0)->type() != Type::i32() &&
                 inst->operand(0)->type() != Type::i16() &&
                 inst->operand(0)->type() != Type::i8()) ||
                inst->type() != Type::i64())
                out.has_type_error = true;
            uint32_t w = ctx.width(a);
            set_res(w < 64 ? ctx.make_zext(a, 64 - w) : coerce_width(ctx, a, 64, false));
            break;
        }
        case Opcode::trunc_i32:
            if (!inst->operand(0) || inst->operand(0)->type() != Type::i64() || inst->type() != Type::i32())
                out.has_type_error = true;
            set_res(coerce_width(ctx, get_op(0), 32, false));
            break;
        case Opcode::trunc_i8:
            if (!inst->operand(0) || !inst->operand(0)->type().is_integer() || inst->type() != Type::i8())
                out.has_type_error = true;
            set_res(coerce_width(ctx, get_op(0), 8, false));
            break;
        case Opcode::fptosi_i32:
        case Opcode::fptosi_i32_f32: set_res(ctx.make_unary(BVOp::FpToSi, get_op(0), 32)); break;
        case Opcode::fptosi_i64:
        case Opcode::fptosi_i64_f32: set_res(ctx.make_unary(BVOp::FpToSi, get_op(0), 64)); break;
        case Opcode::sitofp_f64_i32:
        case Opcode::sitofp_f64_i64: set_res(ctx.make_unary(BVOp::SiToFp, get_op(0), 64)); break;
        case Opcode::sitofp_f32_i32:
        case Opcode::sitofp_f32_i64: set_res(ctx.make_unary(BVOp::SiToFp, get_op(0), 32)); break;
        case Opcode::fptrunc_f32_f64: set_res(ctx.make_unary(BVOp::FpTrunc, get_op(0), 32)); break;
        case Opcode::fpext_f64_f32:   set_res(ctx.make_unary(BVOp::FpExt, get_op(0), 64)); break;
        case Opcode::fpext_f32_f16:
            set_res(init_mem.eval_uninterpreted_call(
                ctx, "brass_f16_to_f32", {coerce_width(ctx, get_op(0), 16, false)}, Type::f32()));
            break;
        case Opcode::fptrunc_f16_f32:
            set_res(init_mem.eval_uninterpreted_call(
                ctx, "brass_f32_to_f16", {coerce_width(ctx, get_op(0), 32, false)}, Type::f16()));
            break;
        case Opcode::fpext_f32_bf16:
            set_res(ctx.make_binary(BVOp::Shl, coerce_width(ctx, get_op(0), 32, false),
                                    ctx.make_const(16, 32), 32));
            break;
        case Opcode::fptrunc_bf16_f32: {
            BVNodeId u = coerce_width(ctx, get_op(0), 32, false);
            BVNodeId hi = ctx.make_binary(BVOp::LShr, u, ctx.make_const(16, 32), 32);
            BVNodeId lsb = ctx.make_binary(BVOp::And, hi, ctx.make_const(1, 32), 32);
            BVNodeId rnd = ctx.make_binary(
                BVOp::LShr,
                ctx.make_binary(BVOp::Add, ctx.make_binary(BVOp::Add, u, ctx.make_const(0x7FFFu, 32), 32), lsb, 32),
                ctx.make_const(16, 32), 32);
            BVNodeId abs_u = ctx.make_binary(BVOp::And, u, ctx.make_const(0x7FFFFFFFu, 32), 32);
            BVNodeId is_nan = ctx.make_binary(BVOp::Ugt, abs_u, ctx.make_const(0x7F800000u, 32), 1);
            BVNodeId quiet = ctx.make_binary(BVOp::Or, hi, ctx.make_const(0x40u, 32), 32);
            set_res(ctx.make_extract(ctx.make_ite(is_nan, quiet, rnd), 15, 0));
            break;
        }
        case Opcode::bitcast_i64_f64:
        case Opcode::bitcast_f64_i64:
        case Opcode::bitcast_i64_tagged:
        case Opcode::bitcast_tagged_i64: set_res(coerce_width(ctx, get_op(0), 64, false)); break;
        case Opcode::bitcast_i32_f32:
        case Opcode::bitcast_f32_i32:    set_res(coerce_width(ctx, get_op(0), 32, false)); break;

        case Opcode::add:
        case Opcode::sub:
        case Opcode::mul: {
            BVNodeId a = get_op(0), b = get_op(1);
            Type t0 = inst->operand(0) ? inst->operand(0)->type() : Type::void_type();
            Type t1 = inst->operand(1) ? inst->operand(1)->type() : Type::void_type();
            if (t0.is_pointer_or_gcref() && t1.is_integer() && (op == Opcode::add || op == Opcode::sub)) {
                b = coerce_width(ctx, b, 64, true);
                set_res(ctx.make_binary(op == Opcode::add ? BVOp::Add : BVOp::Sub, a, b, 64));
            } else if (op == Opcode::sub && t0.is_pointer_or_gcref() && t0 == t1) {
                set_res(ctx.make_binary(BVOp::Sub, a, b, 64));
            } else {
                if (t0 != t1 || inst->type() != t0 || res_w == 0) out.has_type_error = true;
                uint32_t w = res_w ? res_w : 64;
                a = coerce_width(ctx, a, w, false);
                b = coerce_width(ctx, b, w, false);
                BVOp bop = t0.is_float()
                    ? (op == Opcode::add ? BVOp::FAdd : op == Opcode::sub ? BVOp::FSub : BVOp::FMul)
                    : (op == Opcode::add ? BVOp::Add  : op == Opcode::sub ? BVOp::Sub  : BVOp::Mul);
                set_res(ctx.make_binary(bop, a, b, w));
            }
            break;
        }

        case Opcode::sdiv:
        case Opcode::udiv:
        case Opcode::smod:
        case Opcode::umod: {
            BVNodeId a = get_op(0), b = get_op(1);
            Type t0 = inst->operand(0) ? inst->operand(0)->type() : Type::void_type();
            Type t1 = inst->operand(1) ? inst->operand(1)->type() : Type::void_type();
            if (t0 != t1 || inst->type() != t0 || res_w == 0) out.has_type_error = true;
            uint32_t w = res_w ? res_w : 64;
            a = coerce_width(ctx, a, w, false);
            b = coerce_width(ctx, b, w, false);
            if (t0.is_float()) {
                if (op != Opcode::sdiv) {
                    out.supported = false;
                    out.error_msg = "Unsupported float opcode in MIR equivalence checker: " +
                                    std::string(opcode_name(op));
                    return false;
                }
                set_res(ctx.make_binary(BVOp::FDiv, a, b, w));
            } else {
                BVNodeId div_zero = ctx.make_binary(BVOp::Eq, b, ctx.make_const(0, w), 1);
                BVNodeId trap_cond = div_zero;
                if (op == Opcode::sdiv || op == Opcode::smod) {
                    uint64_t smin = (w == 32) ? 0x80000000ULL : 0x8000000000000000ULL;
                    uint64_t neg1 = (w == 32) ? 0xFFFFFFFFULL : ~0ULL;
                    BVNodeId ovf = ctx.make_binary(
                        BVOp::And,
                        ctx.make_binary(BVOp::Eq, a, ctx.make_const(smin, w), 1),
                        ctx.make_binary(BVOp::Eq, b, ctx.make_const(neg1, w), 1), 1);
                    BVNodeId ovf_only = ctx.make_binary(
                        BVOp::And, cur_cond,
                        ctx.make_binary(BVOp::And, ctx.make_unary(BVOp::Not, div_zero, 1), ovf, 1), 1);
                    out.sdiv_ovf_trapped = ctx.make_binary(BVOp::Or, out.sdiv_ovf_trapped, ovf_only, 1);
                    trap_cond = ctx.make_binary(BVOp::Or, trap_cond, ovf, 1);
                }
                BVNodeId trap_now = ctx.make_binary(BVOp::And, cur_cond, trap_cond, 1);
                out.trapped = ctx.make_binary(BVOp::Or, out.trapped, trap_now, 1);
                out.div_ub_trapped = ctx.make_binary(BVOp::Or, out.div_ub_trapped, trap_now, 1);
                out.completed = ctx.make_binary(BVOp::Or, out.completed, trap_now, 1);
                cur_cond = ctx.make_binary(BVOp::And, cur_cond, ctx.make_unary(BVOp::Not, trap_cond, 1), 1);
                BVOp iop = (op == Opcode::sdiv) ? BVOp::SDiv : (op == Opcode::udiv) ? BVOp::UDiv
                         : (op == Opcode::smod) ? BVOp::SRem : BVOp::URem;
                const bool allow_div_rewrites = !st.region_cfg.forbid_solver_rewrites && !ctx.is_raw_no_rewrite();
                if (allow_div_rewrites && w == 32 && (iop == BVOp::SDiv || iop == BVOp::SRem)) {
                    const BVNode& cb = ctx.nodes()[b];
                    if (cb.op == BVOp::Const) {
                        const uint32_t u_d = static_cast<uint32_t>(cb.imm & 0xFFFFFFFFULL);
                        const int32_t sd = static_cast<int32_t>(u_d);
                        if (sd > 1 && !std::has_single_bit(u_d)) {
                            BVNodeId neg_a = ctx.make_binary(BVOp::Slt, a, ctx.make_const(0, 32), 1);
                            BVNodeId bad = ctx.make_binary(BVOp::And, cur_cond, neg_a, 1);
                            if (solve_nonzero(ctx, bad, 500).status == SolveOutcome::Unsat) {
                                iop = (iop == BVOp::SDiv) ? BVOp::UDiv : BVOp::URem;
                            }
                        }
                    }
                }
                if (allow_div_rewrites && (iop == BVOp::UDiv || iop == BVOp::URem)) {
                    const BVNode& nb = ctx.nodes()[b];
                    if (nb.op == BVOp::Shl && ctx.nodes()[nb.a].op == BVOp::Const &&
                        ctx.nodes()[nb.a].imm == 1 && ctx.interval(nb.b).umax < w) {
                        if (iop == BVOp::UDiv) {
                            set_res(ctx.make_binary(BVOp::LShr, a, nb.b, w));
                        } else {
                            BVNodeId mask = ctx.make_binary(BVOp::Sub, b, ctx.make_const(1, w), w);
                            set_res(ctx.make_binary(BVOp::And, a, mask, w));
                        }
                        break;
                    }
                    if (nb.op != BVOp::Const && !(ctx.nodes()[cur_cond].op == BVOp::Const && ctx.nodes()[cur_cond].imm == 1)) {
                        BVNodeId bm1 = ctx.make_binary(BVOp::Sub, b, ctx.make_const(1, w), w);
                        BVNodeId not_p2 = ctx.make_binary(
                            BVOp::Or,
                            ctx.make_binary(BVOp::Eq, b, ctx.make_const(0, w), 1),
                            ctx.make_binary(BVOp::Ne, ctx.make_binary(BVOp::And, b, bm1, w), ctx.make_const(0, w), 1),
                            1);
                        if (solve_nonzero(ctx, ctx.make_binary(BVOp::And, cur_cond, not_p2, 1), 500).status == SolveOutcome::Unsat) {
                            if (iop == BVOp::UDiv) {
                                BVNodeId sh = ctx.make_unary(BVOp::Ctz, b, w);
                                set_res(ctx.make_binary(BVOp::LShr, a, sh, w));
                            } else {
                                set_res(ctx.make_binary(BVOp::And, a, bm1, w));
                            }
                            break;
                        }
                    }
                }
                set_res(ctx.make_binary(iop, a, b, w));
            }
            break;
        }

        case Opcode::neg: {
            BVNodeId a = get_op(0);
            uint32_t w = res_w ? res_w : ctx.width(a);
            a = coerce_width(ctx, a, w, false);
            set_res(ctx.make_unary(inst->type().is_float() ? BVOp::FNeg : BVOp::Neg, a, w));
            break;
        }

        case Opcode::fabs_f32: case Opcode::fabs_f64:
        case Opcode::sqrt_f32: case Opcode::sqrt_f64:
        case Opcode::floor_f32: case Opcode::floor_f64:
        case Opcode::ceil_f32: case Opcode::ceil_f64:
        case Opcode::round_f32: case Opcode::round_f64: {
            uint32_t w = (op == Opcode::fabs_f32 || op == Opcode::sqrt_f32 || op == Opcode::floor_f32 ||
                          op == Opcode::ceil_f32 || op == Opcode::round_f32) ? 32 : 64;
            BVOp uop = (op == Opcode::fabs_f32 || op == Opcode::fabs_f64) ? BVOp::FAbs
                     : (op == Opcode::sqrt_f32 || op == Opcode::sqrt_f64) ? BVOp::FSqrt
                     : (op == Opcode::floor_f32 || op == Opcode::floor_f64) ? BVOp::FFloor
                     : (op == Opcode::ceil_f32 || op == Opcode::ceil_f64) ? BVOp::FCeil : BVOp::FRound;
            set_res(ctx.make_unary(uop, coerce_width(ctx, get_op(0), w, false), w));
            break;
        }
        case Opcode::fmin_f32: case Opcode::fmin_f64:
        case Opcode::fmax_f32: case Opcode::fmax_f64: {
            uint32_t w = (op == Opcode::fmin_f32 || op == Opcode::fmax_f32) ? 32 : 64;
            BVOp bop = (op == Opcode::fmin_f32 || op == Opcode::fmin_f64) ? BVOp::FMin : BVOp::FMax;
            set_res(ctx.make_binary(bop, coerce_width(ctx, get_op(0), w, false),
                                    coerce_width(ctx, get_op(1), w, false), w));
            break;
        }
        case Opcode::fma_f32: case Opcode::fma_f64: {
            uint32_t w = (op == Opcode::fma_f32) ? 32 : 64;
            Type ft = (op == Opcode::fma_f32) ? Type::f32() : Type::f64();
            set_res(init_mem.eval_uninterpreted_call(
                ctx, op == Opcode::fma_f32 ? "fmaf" : "fma",
                {coerce_width(ctx, get_op(0), w, false),
                 coerce_width(ctx, get_op(1), w, false),
                 coerce_width(ctx, get_op(2), w, false)},
                ft));
            break;
        }
        case Opcode::and_: case Opcode::or_: case Opcode::xor_:
        case Opcode::shl:  case Opcode::lshr: case Opcode::ashr: {
            BVNodeId a = get_op(0), b = get_op(1);
            Type t0 = inst->operand(0) ? inst->operand(0)->type() : Type::void_type();
            Type t1 = inst->operand(1) ? inst->operand(1)->type() : Type::void_type();
            if (!t0.is_integer() || !t1.is_integer() || inst->type() != t0 || res_w == 0)
                out.has_type_error = true;
            if ((op == Opcode::and_ || op == Opcode::or_ || op == Opcode::xor_) && t0 != t1)
                out.has_type_error = true;
            uint32_t w = res_w ? res_w : 64;
            BVOp bv_op = (op == Opcode::and_) ? BVOp::And : (op == Opcode::or_)  ? BVOp::Or
                       : (op == Opcode::xor_) ? BVOp::Xor : (op == Opcode::shl)  ? BVOp::Shl
                       : (op == Opcode::lshr) ? BVOp::LShr : BVOp::AShr;
            set_res(ctx.make_binary(bv_op, coerce_width(ctx, a, w, false),
                                    coerce_width(ctx, b, w, false), w));
            break;
        }
        case Opcode::not_: case Opcode::clz: case Opcode::ctz: case Opcode::popcnt: {
            BVNodeId a = get_op(0);
            uint32_t w = res_w ? res_w : ctx.width(a);
            BVOp bv_op = (op == Opcode::not_) ? BVOp::Not : (op == Opcode::clz) ? BVOp::Clz
                       : (op == Opcode::ctz)  ? BVOp::Ctz : BVOp::Popcnt;
            set_res(ctx.make_unary(bv_op, coerce_width(ctx, a, w, false), w));
            break;
        }
        case Opcode::eq: case Opcode::ne:
        case Opcode::slt: case Opcode::ult: case Opcode::sle: case Opcode::ule:
        case Opcode::sgt: case Opcode::ugt: case Opcode::sge: case Opcode::uge: {
            BVNodeId a = get_op(0), b = get_op(1);
            Type t0 = inst->operand(0) ? inst->operand(0)->type() : Type::void_type();
            Type t1 = inst->operand(1) ? inst->operand(1)->type() : Type::void_type();
            if (t0 != t1 || inst->type() != Type::i32()) out.has_type_error = true;
            uint32_t w = type_bv_width(t0);
            if (w == 0) w = 64;
            a = coerce_width(ctx, a, w, false);
            b = coerce_width(ctx, b, w, false);
            BVOp bop = t0.is_float()
                ? ((op == Opcode::eq) ? BVOp::FEq : (op == Opcode::ne) ? BVOp::FNe
                   : (op == Opcode::slt || op == Opcode::ult) ? BVOp::FLt
                   : (op == Opcode::sle || op == Opcode::ule) ? BVOp::FLe
                   : (op == Opcode::sgt || op == Opcode::ugt) ? BVOp::FGt : BVOp::FGe)
                : ((op == Opcode::eq)  ? BVOp::Eq  : (op == Opcode::ne)  ? BVOp::Ne
                   : (op == Opcode::slt) ? BVOp::Slt : (op == Opcode::ult) ? BVOp::Ult
                   : (op == Opcode::sle) ? BVOp::Sle : (op == Opcode::ule) ? BVOp::Ule
                   : (op == Opcode::sgt) ? BVOp::Sgt : (op == Opcode::ugt) ? BVOp::Ugt
                   : (op == Opcode::sge) ? BVOp::Sge : BVOp::Uge);
            set_res(ctx.make_zext(ctx.make_binary(bop, a, b, 1), 31));
            break;
        }
        case Opcode::sadd_overflow: case Opcode::ssub_overflow: case Opcode::smul_overflow:
        case Opcode::uadd_overflow: case Opcode::usub_overflow: case Opcode::umul_overflow: {
            BVNodeId a = get_op(0), b = get_op(1);
            Type t0 = inst->operand(0) ? inst->operand(0)->type() : Type::void_type();
            Type t1 = inst->operand(1) ? inst->operand(1)->type() : Type::void_type();
            if (t0 != t1 || !t0.is_integer() || inst->type() != Type::i32()) out.has_type_error = true;
            uint32_t w = type_bv_width(t0);
            if (w == 0) w = 32;
            BVOp ovf_op = (op == Opcode::sadd_overflow) ? BVOp::SAddOvf
                        : (op == Opcode::ssub_overflow) ? BVOp::SSubOvf
                        : (op == Opcode::smul_overflow) ? BVOp::SMulOvf
                        : (op == Opcode::uadd_overflow) ? BVOp::UAddOvf
                        : (op == Opcode::usub_overflow) ? BVOp::USubOvf : BVOp::UMulOvf;
            set_res(ctx.make_zext(ctx.make_binary(ovf_op, coerce_width(ctx, a, w, false),
                                                  coerce_width(ctx, b, w, false), 1), 31));
            break;
        }

        case Opcode::select: {
            BVNodeId cond_v = get_op(0);
            if (!inst->operand(0) || inst->operand(0)->type() != Type::i32() ||
                !inst->operand(1) || !inst->operand(2) ||
                inst->operand(1)->type() != inst->operand(2)->type() ||
                inst->type() != inst->operand(1)->type())
                out.has_type_error = true;
            uint32_t cw = ctx.width(cond_v);
            BVNodeId cond_bit = ctx.make_binary(BVOp::Ne, cond_v, ctx.make_const(0, cw), 1);
            if (inst->type().is_vector()) {
                auto it1 = inst->operand(1) ? vec_vals.find(inst->operand(1)) : vec_vals.end();
                auto it2 = inst->operand(2) ? vec_vals.find(inst->operand(2)) : vec_vals.end();
                uint32_t lanes = inst->type().vector_lanes();
                uint32_t ew = type_bv_width(inst->type().element_type());
                ew = ew ? ew : 32;
                if (it1 == vec_vals.end() || it2 == vec_vals.end() ||
                    it1->second.size() != lanes || it2->second.size() != lanes) {
                    out.has_type_error = true;
                } else if (inst->result()) {
                    std::vector<BVNodeId> dst(lanes);
                    for (uint32_t li = 0; li < lanes; ++li) {
                        dst[li] = ctx.make_ite(cond_bit,
                            coerce_width(ctx, it1->second[li], ew, false),
                            coerce_width(ctx, it2->second[li], ew, false));
                    }
                    vec_vals[inst->result()] = std::move(dst);
                }
            } else {
                BVNodeId t_v = get_op(1), f_v = get_op(2);
                uint32_t w = res_w ? res_w : ctx.width(t_v);
                set_res(ctx.make_ite(cond_bit, coerce_width(ctx, t_v, w, false), coerce_width(ctx, f_v, w, false)));
            }
            break;
        }

        case Opcode::alloca_: {
            uint64_t addr = st.next_alloca_addr;
            uint64_t sz = inst->imm_i32() > 0 ? static_cast<uint64_t>(inst->imm_i32()) : 16ULL;
            st.next_alloca_addr += (sz + 15ULL) & ~15ULL;
            alloca_bases.insert(addr);
            set_res(ctx.make_const(addr, 64));
            break;
        }
        case Opcode::pinned_tls_read:  set_res(st.tls_reg_val); break;
        case Opcode::pinned_tls_write:
            st.tls_reg_val = ctx.make_ite(cur_cond, coerce_width(ctx, get_op(0), 64, false), st.tls_reg_val);
            break;
        case Opcode::read_sp:          set_res(st.sp_reg_val); break;

        case Opcode::load:
        case Opcode::load_indexed: {
            if (region_cfg.value_given && region_cfg.value_given(inst, get_op(0))) {
                set_res(ctx.make_var("given_" + std::to_string(ctx.nodes().size()), res_w));
                break;
            }
            BVNodeId addr = coerce_width(ctx, get_op(0), 64, false);
            if (op == Opcode::load_indexed) {
                Type idx_t = inst->operand(1) ? inst->operand(1)->type() : Type::i64();
                BVNodeId idx64 = coerce_width(ctx, get_op(1), 64, idx_t.is_integer());
                if (inst->scale() > 1)
                    idx64 = ctx.make_binary(BVOp::Mul, idx64, ctx.make_const(inst->scale(), 64), 64);
                addr = ctx.make_binary(BVOp::Add, addr, idx64, 64);
            }
            uint32_t num_bytes = static_cast<uint32_t>(inst->type().size_in_bytes());
            if (num_bytes == 0 || num_bytes > 8) {
                out.supported = false;
                out.error_msg = "Unsupported load width";
                return false;
            }
            set_res(read_memory_bv_offset(ctx, init_mem, out.stores, addr, inst->offset(), num_bytes));
            break;
        }

        case Opcode::store:
        case Opcode::store_indexed: {
            BVNodeId base = coerce_width(ctx, get_op(0), 64, false);
            BVNodeId addr = base;
            BVNodeId val = (op == Opcode::store) ? get_op(1) : get_op(2);
            if (op == Opcode::store_indexed) {
                Type idx_t = inst->operand(1) ? inst->operand(1)->type() : Type::i64();
                BVNodeId idx64 = coerce_width(ctx, get_op(1), 64, idx_t.is_integer());
                if (inst->scale() > 1)
                    idx64 = ctx.make_binary(BVOp::Mul, idx64, ctx.make_const(inst->scale(), 64), 64);
                addr = ctx.make_binary(BVOp::Add, addr, idx64, 64);
            }
            uint32_t num_bytes = static_cast<uint32_t>(inst->memory_type().size_in_bytes());
            if (num_bytes == 0 || num_bytes > 8) {
                out.supported = false;
                out.error_msg = "Unsupported store width";
                return false;
            }
            bool is_local = is_alloca_address(ctx, base, alloca_bases, 8,
                                              region_cfg.initial_alloca_addr, st.next_alloca_addr);
            push_store_bytes_offset(ctx, out.stores, cur_cond, addr, inst->offset(), num_bytes,
                                    coerce_width(ctx, val, num_bytes * 8, false), is_local);
            break;
        }

        case Opcode::write_barrier:
        case Opcode::safepoint:
        case Opcode::keep_alive:
        case Opcode::resume_point:
            break;

        case Opcode::func_addr:
            set_res(init_mem.eval_uninterpreted_call(ctx, inst->symbol(), {}, Type::ptr()));
            break;

        // Through a register: only a model can say what it calls. Its operands
        // are the address called, then the arguments.
        case Opcode::call_indirect:
            if (!region_cfg.model_call_with_mem) {
                out.supported = false;
                out.error_msg = "Unsupported opcode in MIR equivalence checker: " + std::string(opcode_name(op));
                return false;
            }
            [[fallthrough]];
        case Opcode::call:
        case Opcode::patchable_call: {
            std::string_view sym = inst->symbol();
            std::vector<BVNodeId> call_args;
            for (size_t i = 0; i < inst->operand_count(); ++i) {
                const Value* a = inst->operand(i);
                if (a && a->type().is_vector()) {
                    if (auto vit = vec_vals.find(a); vit != vec_vals.end()) {
                        call_args.insert(call_args.end(), vit->second.begin(), vit->second.end());
                        continue;
                    }
                }
                call_args.push_back(get_op(i));
            }
            if (region_cfg.model_call_with_mem) {
                BVNodeId scalar = UINT32_MAX;
                std::vector<BVNodeId> lanes;
                if (region_cfg.model_call_with_mem(inst, call_args, cur_cond, out.stores, scalar, lanes)) {
                    if (inst->result() && inst->type().is_vector()) {
                        vec_vals[inst->result()] = std::move(lanes);
                    } else if (inst->result() && scalar != UINT32_MAX) {
                        set_res(scalar);
                    }
                    break;
                }
            }
            if (region_cfg.model_call) {
                BVNodeId scalar = UINT32_MAX;
                std::vector<BVNodeId> lanes;
                if (region_cfg.model_call(inst, call_args, cur_cond, scalar, lanes)) {
                    if (inst->result() && inst->type().is_vector()) {
                        vec_vals[inst->result()] = std::move(lanes);
                    } else if (inst->result() && scalar != UINT32_MAX) {
                        set_res(scalar);
                    }
                    break;
                }
            }
            BVNodeId gpu_v = try_eval_gpu_call_bv(ctx, sym, call_args);
            const bool is_ro_coord =
                (sym == "ptx_tid_x" || sym == "ptx_tid_y" || sym == "ptx_tid_z" ||
                 sym == "ptx_ntid_x" || sym == "ptx_ntid_y" || sym == "ptx_ntid_z" ||
                 sym == "ptx_ctaid_x" || sym == "ptx_ctaid_y" || sym == "ptx_ctaid_z" ||
                 sym == "ptx_nctaid_x" || sym == "ptx_nctaid_y" || sym == "ptx_nctaid_z" ||
                 sym == "ptx_laneid" || sym == "ptx_lane_id" ||
                 sym == "ptx_global_tid_x" || sym == "ptx_global_id_x");
            if (gpu_v != UINT32_MAX || is_ro_coord || is_pure_math_intrinsic(sym) || opts.assume_calls_pure) {
                if (inst->result() && !inst->type().is_void()) {
                    set_res(init_mem.eval_uninterpreted_call(ctx, sym, call_args, inst->type()));
                }
            } else {
                out.supported = false;
                out.error_msg = "Unsupported potentially stateful call in MIR equivalence checker: " +
                                std::string(sym);
                return false;
            }
            break;
        }

        case Opcode::guard: {
            BVNodeId cond_v = get_op(0);
            if (!inst->operand(0) || inst->operand(0)->type() != Type::i32()) out.has_type_error = true;
            uint32_t cw = ctx.width(cond_v);
            BVNodeId is_zero = ctx.make_binary(BVOp::Eq, cond_v, ctx.make_const(0, cw), 1);
            BVNodeId fail_now = ctx.make_binary(BVOp::And, cur_cond, is_zero, 1);
            if (!(ctx.nodes()[fail_now].op == BVOp::Const && ctx.nodes()[fail_now].imm == 0)) {
                SymGuardExit ge;
                ge.fail_cond = fail_now;
                ge.resume_id = inst->resume_id();
                ge.exit_symbol = std::string(inst->symbol());
                for (const Value* sv : inst->state_map()) {
                    if (!sv) {
                        out.has_type_error = true;
                        out.error_msg = "Null state_map value in guard";
                        ge.state_types.push_back(Type::i64());
                        ge.state_vals.push_back(ctx.make_const(0, 64));
                        continue;
                    }
                    auto vit = vals.find(sv);
                    if (vit == vals.end()) {
                        out.has_type_error = true;
                        out.error_msg = "Undefined state_map SSA value in guard";
                        uint32_t sw = type_bv_width(sv->type());
                        ge.state_types.push_back(sv->type());
                        ge.state_vals.push_back(ctx.make_const(0, sw ? sw : 64));
                    } else {
                        ge.state_types.push_back(sv->type());
                        ge.state_vals.push_back(vit->second);
                    }
                }
                // Snapshot ALL non-synthetic-stack-arg stores (preserving local allocas too so
                // certified deopt verification sees both frame-escaping stores and alloca-passed pointers!).
                for (const SymStore& s : out.stores) {
                    if (!s.is_synthetic_stack_arg) {
                        SymStore ps = s;
                        ps.guard = ctx.make_binary(BVOp::And, s.guard, fail_now, 1);
                        ge.pre_stores.push_back(ps);
                    }
                }
                out.guard_exits.push_back(std::move(ge));
            }
            out.guard_failed = ctx.make_binary(BVOp::Or, out.guard_failed, fail_now, 1);
            out.completed = ctx.make_binary(BVOp::Or, out.completed, fail_now, 1);
            cur_cond = ctx.make_binary(BVOp::And, cur_cond, ctx.make_unary(BVOp::Not, is_zero, 1), 1);
            break;
        }

        case Opcode::br:
            st.route_branch(bi, level, cur_cond, inst->branch_target(), vals, vec_vals);
            break;

        case Opcode::br_if: {
            BVNodeId cond_v = get_op(0);
            if (!inst->operand(0) || inst->operand(0)->type() != Type::i32()) out.has_type_error = true;
            uint32_t cw = ctx.width(cond_v);
            BVNodeId c_true = ctx.make_binary(BVOp::Ne, cond_v, ctx.make_const(0, cw), 1);
            BVNodeId c_false = ctx.make_binary(BVOp::Eq, cond_v, ctx.make_const(0, cw), 1);
            st.route_branch(bi, level, ctx.make_binary(BVOp::And, cur_cond, c_true, 1), inst->true_target(), vals, vec_vals);
            st.route_branch(bi, level, ctx.make_binary(BVOp::And, cur_cond, c_false, 1), inst->false_target(), vals, vec_vals);
            break;
        }

        case Opcode::invoke: {
            const Instruction* pad = inst->unwind_target().block ? inst->unwind_target().block->head() : nullptr;
            std::vector<BVNodeId> call_args;
            bool scalars = !inst->type().is_vector();
            for (size_t i = 0; i < inst->operand_count(); ++i) {
                scalars = scalars && inst->operand(i) && !inst->operand(i)->type().is_vector();
                if (scalars) call_args.push_back(get_op(i));
            }
            BVNodeId scalar = UINT32_MAX;
            std::vector<BVNodeId> lanes;
            if (!region_cfg.model_throw || !region_cfg.model_call_with_mem || !scalars || !pad ||
                pad->opcode() != Opcode::landing_pad ||
                !region_cfg.model_call_with_mem(inst, call_args, cur_cond, out.stores, scalar, lanes)) {
                out.supported = false;
                out.error_msg = "Unsupported invoke in MIR equivalence checker: " + std::string(inst->symbol());
                return false;
            }
            BVNodeId throws = ctx.make_const(0, 1);
            BVNodeId thrown = ctx.make_const(0, 64);
            region_cfg.model_throw(inst, throws, thrown);
            auto caught = vals;
            caught[pad->result()] = coerce_width(ctx, thrown, type_bv_width(pad->type()), false);
            if (inst->result() && scalar != UINT32_MAX) set_res(scalar);
            const BVNodeId goes_on = ctx.make_unary(BVOp::Not, throws, 1);
            st.route_branch(bi, level, ctx.make_binary(BVOp::And, cur_cond, goes_on, 1), inst->normal_target(), vals, vec_vals);
            st.route_branch(bi, level, ctx.make_binary(BVOp::And, cur_cond, throws, 1), inst->unwind_target(), caught, vec_vals);
            break;
        }

        // Its value came with the edge that led here.
        case Opcode::landing_pad:
            if (!region_cfg.model_throw || !vals.count(inst->result())) {
                out.supported = false;
                out.error_msg = "Unsupported landing pad in MIR equivalence checker";
                return false;
            }
            break;

        case Opcode::throw_:
            if (!region_cfg.model_throw) {
                out.supported = false;
                out.error_msg = "Unsupported opcode in MIR equivalence checker: " + std::string(opcode_name(op));
                return false;
            }
            out.thrown_val = ctx.make_ite(cur_cond, coerce_width(ctx, get_op(0), 64, false), out.thrown_val);
            out.thrown = ctx.make_binary(BVOp::Or, out.thrown, cur_cond, 1);
            out.completed = ctx.make_binary(BVOp::Or, out.completed, cur_cond, 1);
            break;

        case Opcode::switch_: {
            BVNodeId cond_v = get_op(0);
            Type ct = inst->operand(0) ? inst->operand(0)->type() : Type::i32();
            uint32_t cw = ctx.width(cond_v);
            BVNodeId rem_cond = cur_cond;
            for (const auto& sc : inst->switch_cases()) {
                uint64_t case_bits = (cw < 64)
                    ? (static_cast<uint64_t>(sc.value) & ((1ULL << cw) - 1ULL))
                    : static_cast<uint64_t>(sc.value);
                if (unsigned nb = narrow_int_bits(ct))
                    case_bits = static_cast<uint64_t>(narrow_zext(static_cast<uint64_t>(sc.value), nb));
                BVNodeId hit = ctx.make_binary(BVOp::Eq, cond_v, ctx.make_const(case_bits, cw), 1);
                st.route_branch(bi, level, ctx.make_binary(BVOp::And, rem_cond, hit, 1), sc.target, vals, vec_vals);
                rem_cond = ctx.make_binary(BVOp::And, rem_cond, ctx.make_unary(BVOp::Not, hit, 1), 1);
            }
            st.route_branch(bi, level, rem_cond, inst->default_target(), vals, vec_vals);
            break;
        }

        case Opcode::ret: {
            bool first_ret = (ctx.nodes()[out.returned].op == BVOp::Const &&
                              ctx.nodes()[out.returned].imm == 0);
            out.returned = ctx.make_binary(BVOp::Or, out.returned, cur_cond, 1);
            out.completed = ctx.make_binary(BVOp::Or, out.completed, cur_cond, 1);
            if (!fn.return_type().is_void()) {
                if (inst->operand_count() == 0 || !inst->operand(0) ||
                    inst->operand(0)->type() != fn.return_type())
                    out.has_type_error = true;
                if (fn.return_type().is_vector()) {
                    const Value* rv_val = inst->operand_count() > 0 ? inst->operand(0) : nullptr;
                    auto vvit = rv_val ? vec_vals.find(rv_val) : vec_vals.end();
                    uint32_t lanes = fn.return_type().vector_lanes();
                    uint32_t ew = type_bv_width(fn.return_type().element_type());
                    ew = ew ? ew : 32;
                    if (vvit == vec_vals.end() || vvit->second.size() != lanes) {
                        out.has_type_error = true;
                    } else {
                        if (out.ret_vec.size() != lanes)
                            out.ret_vec.assign(lanes, ctx.make_const(0, ew));
                        for (uint32_t li = 0; li < lanes; ++li) {
                            BVNodeId lane_v = coerce_width(ctx, vvit->second[li], ew, false);
                            out.ret_vec[li] = first_ret ? lane_v
                                                        : ctx.make_ite(cur_cond, lane_v, out.ret_vec[li]);
                        }
                    }
                } else {
                    BVNodeId rv = coerce_width(ctx, get_op(0), ret_w, false);
                    out.ret_val = first_ret ? rv : ctx.make_ite(cur_cond, rv, out.ret_val);
                }
            }
            break;
        }

        case Opcode::unreachable:
            out.trapped = ctx.make_binary(BVOp::Or, out.trapped, cur_cond, 1);
            out.completed = ctx.make_binary(BVOp::Or, out.completed, cur_cond, 1);
            cur_cond = ctx.make_const(0, 1);
            break;

        default:
            if (symbolically_execute_vec_inst(ctx, init_mem, out, cur_cond, inst, vals, vec_vals, alloca_bases)) {
                return out.supported;
            }
            out.supported = false;
            out.error_msg = "Unsupported opcode in MIR equivalence checker: " +
                            std::string(opcode_name(op));
            return false;
    }
    return true;
}

} // namespace brass::verify
