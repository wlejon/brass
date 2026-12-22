#include "bytecode_equiv_vec.hpp"

#include <algorithm>
#include <vector>

namespace brass::verify {

namespace {

BVNodeId fit_w(BVContext& ctx, BVNodeId n, uint32_t w) {
    const uint32_t cur = ctx.width(n);
    if (cur == w) return n;
    if (cur > w) return ctx.make_extract(n, w - 1u, 0u);
    return ctx.make_zext(n, w - cur);
}

BcVecStatus fail_bc_vec(BcVecCallbacks& cb, const std::string& msg) {
    if (cb.error_msg) *cb.error_msg = msg;
    return BcVecStatus::Unsupported;
}

} // namespace

BcVecStatus try_exec_bytecode_vec(size_t pc, BcVecCallbacks& cb) {
    BVContext& ctx = cb.ctx;
    const BytecodeFunction& bc_fn = cb.bc_fn;
    const BytecodeWord inst = bc_fn.code[pc];
    const BytecodeOp op = decode_op(inst);

    switch (op) {
        case BytecodeOp::vmov:
        case BytecodeOp::vzero:
        case BytecodeOp::vbroadcast:
        case BytecodeOp::vload:
        case BytecodeOp::vstore:
        case BytecodeOp::vadd:
        case BytecodeOp::vsub:
        case BytecodeOp::vmul:
        case BytecodeOp::vdiv:
        case BytecodeOp::vmin:
        case BytecodeOp::vmax:
        case BytecodeOp::vand:
        case BytecodeOp::vor:
        case BytecodeOp::vxor:
        case BytecodeOp::vfma:
        case BytecodeOp::vneg:
        case BytecodeOp::vsqrt:
        case BytecodeOp::vnot:
        case BytecodeOp::vextract_lane:
        case BytecodeOp::vinsert_lane:
        case BytecodeOp::vshuffle:
            break;
        default:
            return BcVecStatus::NotHandled;
    }

    const uint32_t a = decode_a(inst);
    const uint32_t b = decode_b(inst);
    const uint32_t c = decode_c(inst);
    const uint32_t d = decode_d(inst);

    auto valid_reg = [&](uint32_t r) -> bool {
        return r < cb.regs.size() && r < cb.vec_regs.size() && r < bc_fn.register_types.size();
    };
    auto vec_type_info = [&](uint32_t r, Type& ty_out, uint32_t& lanes_out, uint32_t& ew_out, bool& is_f_out) -> bool {
        if (!valid_reg(r)) return false;
        ty_out = bc_fn.register_types[r];
        if (!ty_out.is_vector()) return false;
        lanes_out = ty_out.vector_lanes();
        ew_out = type_bv_width(ty_out.element_type());
        is_f_out = ty_out.element_type().is_float();
        return lanes_out > 0u && ew_out > 0u && (ew_out % 8u) == 0u;
    };
    auto read_v = [&](uint32_t r, Type expect_ty, uint32_t expect_lanes, uint32_t expect_ew,
                      std::vector<BVNodeId>& out) -> bool {
        if (!valid_reg(r) || bc_fn.register_types[r] != expect_ty ||
            cb.vec_regs[r].size() != expect_lanes) return false;
        out.resize(expect_lanes);
        for (uint32_t i = 0; i < expect_lanes; ++i) out[i] = fit_w(ctx, cb.vec_regs[r][i], expect_ew);
        return true;
    };
    auto is_scalar_reg_of_elem = [&](uint32_t r, Type elem_ty) -> bool {
        if (!valid_reg(r)) return false;
        const Type rt = bc_fn.register_types[r];
        if (rt.is_vector()) return false;
        if (elem_ty.is_float()) return rt == elem_ty;
        if (type_bv_width(elem_ty) == 64u) return !rt.is_float() && type_bv_width(rt) == 64u;
        return !rt.is_float() && type_bv_width(rt) > 0u;
    };

    if (op == BytecodeOp::vmov) {
        Type ty; uint32_t lanes = 0, ew = 0; bool is_f = false;
        if (!vec_type_info(a, ty, lanes, ew, is_f)) return fail_bc_vec(cb, "Invalid vmov dst register type");
        std::vector<BVNodeId> src;
        if (!read_v(b, ty, lanes, ew, src)) return fail_bc_vec(cb, "Invalid vmov src register or type mismatch");
        cb.regs[a] = cb.regs[b];
        cb.vec_regs[a] = std::move(src);
        return BcVecStatus::Handled;
    }

    if (op == BytecodeOp::vzero) {
        Type ty; uint32_t lanes = 0, ew = 0; bool is_f = false;
        if (!vec_type_info(a, ty, lanes, ew, is_f)) return fail_bc_vec(cb, "Invalid vzero register type");
        cb.vec_regs[a].assign(lanes, ctx.make_const(0, ew));
        return BcVecStatus::Handled;
    }

    if (op == BytecodeOp::vbroadcast) {
        Type ty; uint32_t lanes = 0, ew = 0; bool is_f = false;
        if (!vec_type_info(a, ty, lanes, ew, is_f) || !is_scalar_reg_of_elem(b, ty.element_type())) {
            return fail_bc_vec(cb, "Invalid vbroadcast register or type mismatch");
        }
        BVNodeId scalar = fit_w(ctx, cb.regs[b], ew);
        cb.vec_regs[a].assign(lanes, scalar);
        return BcVecStatus::Handled;
    }

    if (op == BytecodeOp::vload) {
        Type ty; uint32_t lanes = 0, ew = 0; bool is_f = false;
        if (!vec_type_info(a, ty, lanes, ew, is_f) || !valid_reg(b) || bc_fn.register_types[b].is_vector()) {
            return fail_bc_vec(cb, "Invalid vload register");
        }
        const int64_t off = static_cast<int64_t>(decode_imm24(inst));
        const uint32_t elem_bytes = ew / 8u;
        BVNodeId base = cb.regs[b];
        std::vector<BVNodeId> loaded(lanes);
        for (uint32_t i = 0; i < lanes; ++i) {
            const int64_t lane_off = off + static_cast<int64_t>(i) * static_cast<int64_t>(elem_bytes);
            loaded[i] = read_memory_bv_offset(ctx, cb.init_mem, cb.stores, base, lane_off, elem_bytes);
        }
        cb.vec_regs[a] = std::move(loaded);
        return BcVecStatus::Handled;
    }

    if (op == BytecodeOp::vstore) {
        Type ty; uint32_t lanes = 0, ew = 0; bool is_f = false;
        if (!vec_type_info(a, ty, lanes, ew, is_f) || !valid_reg(b) || bc_fn.register_types[b].is_vector()) {
            return fail_bc_vec(cb, "Invalid vstore register");
        }
        std::vector<BVNodeId> vals;
        if (!read_v(a, ty, lanes, ew, vals)) return fail_bc_vec(cb, "Invalid vstore value register");
        const int64_t off = static_cast<int64_t>(decode_imm24(inst));
        const uint32_t elem_bytes = ew / 8u;
        BVNodeId base = cb.regs[b];
        for (uint32_t i = 0; i < lanes; ++i) {
            const int64_t lane_off = off + static_cast<int64_t>(i) * static_cast<int64_t>(elem_bytes);
            BVNodeId lane_addr = make_byte_addr_offset(ctx, base, lane_off);
            push_store_bytes_offset(ctx, cb.stores, cb.cur_cond, base, lane_off, elem_bytes,
                                    fit_w(ctx, vals[i], ew), cb.is_local_alloca_store(lane_addr, elem_bytes));
        }
        return BcVecStatus::Handled;
    }

    if (op == BytecodeOp::vextract_lane) {
        Type ty; uint32_t lanes = 0, ew = 0; bool is_f = false;
        if (!valid_reg(a) || !vec_type_info(b, ty, lanes, ew, is_f) ||
            !is_scalar_reg_of_elem(a, ty.element_type()) || d >= lanes) {
            return fail_bc_vec(cb, "Invalid vextract_lane operand or lane index");
        }
        std::vector<BVNodeId> src;
        if (!read_v(b, ty, lanes, ew, src)) return fail_bc_vec(cb, "Invalid vextract_lane src vector");
        cb.regs[a] = fit_w(ctx, src[d], 64u);
        return BcVecStatus::Handled;
    }

    if (op == BytecodeOp::vinsert_lane) {
        Type ty; uint32_t lanes = 0, ew = 0; bool is_f = false;
        if (!vec_type_info(a, ty, lanes, ew, is_f) || !is_scalar_reg_of_elem(c, ty.element_type()) || d >= lanes) {
            return fail_bc_vec(cb, "Invalid vinsert_lane operand or lane index");
        }
        std::vector<BVNodeId> src;
        if (!read_v(b, ty, lanes, ew, src)) return fail_bc_vec(cb, "Invalid vinsert_lane src vector");
        src[d] = fit_w(ctx, cb.regs[c], ew);
        cb.vec_regs[a] = std::move(src);
        return BcVecStatus::Handled;
    }

    if (op == BytecodeOp::vshuffle) {
        Type ty; uint32_t lanes = 0, ew = 0; bool is_f = false;
        if (!vec_type_info(a, ty, lanes, ew, is_f) || pc + 1u >= bc_fn.code.size()) {
            return fail_bc_vec(cb, "Invalid vshuffle register or truncated mask word");
        }
        std::vector<BVNodeId> lhs, rhs;
        if (!read_v(b, ty, lanes, ew, lhs) || !read_v(c, ty, lanes, ew, rhs)) {
            return fail_bc_vec(cb, "Invalid vshuffle source vectors or type mismatch");
        }
        // Matches FastInterpreter `val_vshuffle` (value_vec.cpp:722-751) exactly:
        // x86 SHUFPS/SHUFPD lane encoding for 128-bit 32/64-bit vectors; identity (v1) otherwise.
        const uint32_t mask = static_cast<uint32_t>(bc_fn.code[pc + 1u]);
        std::vector<BVNodeId> res = lhs;
        if (ty == Type::f32x4() || ty == Type::i32x4()) {
            res[0] = lhs[mask & 3u];
            res[1] = lhs[(mask >> 2u) & 3u];
            res[2] = rhs[(mask >> 4u) & 3u];
            res[3] = rhs[(mask >> 6u) & 3u];
        } else if (ty == Type::f64x2() || ty == Type::i64x2()) {
            res[0] = lhs[mask & 1u];
            res[1] = rhs[(mask >> 1u) & 1u];
        }
        cb.vec_regs[a] = std::move(res);
        return BcVecStatus::Handled;
    }

    // Element-wise unary / binary / ternary (vfma) vector arithmetic & bitwise ops
    Type ty; uint32_t lanes = 0, ew = 0; bool is_f = false;
    if (!vec_type_info(a, ty, lanes, ew, is_f)) {
        return fail_bc_vec(cb, "Invalid destination vector register type in bytecode");
    }

    if (op == BytecodeOp::vneg || op == BytecodeOp::vsqrt || op == BytecodeOp::vnot) {
        std::vector<BVNodeId> src;
        if (!read_v(b, ty, lanes, ew, src)) return fail_bc_vec(cb, "Invalid unary vector source in bytecode");
        std::vector<BVNodeId> res(lanes);
        for (uint32_t i = 0; i < lanes; ++i) {
            if (op == BytecodeOp::vnot) res[i] = ctx.make_unary(BVOp::Not, src[i], ew);
            else if (op == BytecodeOp::vsqrt) {
                if (!is_f) return fail_bc_vec(cb, "vsqrt on non-float vector");
                res[i] = ctx.make_unary(BVOp::FSqrt, src[i], ew);
            } else {
                res[i] = ctx.make_unary(is_f ? BVOp::FNeg : BVOp::Neg, src[i], ew);
            }
        }
        cb.vec_regs[a] = std::move(res);
        return BcVecStatus::Handled;
    }

    if (op == BytecodeOp::vfma) {
        if (!is_f) return fail_bc_vec(cb, "vfma on non-float vector");
        std::vector<BVNodeId> lhs, rhs, acc;
        if (!read_v(b, ty, lanes, ew, lhs) || !read_v(c, ty, lanes, ew, rhs) || !read_v(a, ty, lanes, ew, acc)) {
            return fail_bc_vec(cb, "Invalid vfma operand vectors in bytecode");
        }
        const char* fn_name = (ew == 64u) ? "fma" : "fmaf";
        const Type et = (ew == 64u) ? Type::f64() : Type::f32();
        std::vector<BVNodeId> res(lanes);
        for (uint32_t i = 0; i < lanes; ++i) {
            res[i] = cb.init_mem.eval_uninterpreted_call(ctx, fn_name, {lhs[i], rhs[i], acc[i]}, et);
        }
        cb.vec_regs[a] = std::move(res);
        return BcVecStatus::Handled;
    }

    std::vector<BVNodeId> lhs, rhs;
    if (!read_v(b, ty, lanes, ew, lhs) || !read_v(c, ty, lanes, ew, rhs)) {
        return fail_bc_vec(cb, "Invalid binary vector operands in bytecode");
    }
    std::vector<BVNodeId> res(lanes);
    for (uint32_t i = 0; i < lanes; ++i) {
        switch (op) {
            case BytecodeOp::vadd: res[i] = ctx.make_binary(is_f ? BVOp::FAdd : BVOp::Add, lhs[i], rhs[i], ew); break;
            case BytecodeOp::vsub: res[i] = ctx.make_binary(is_f ? BVOp::FSub : BVOp::Sub, lhs[i], rhs[i], ew); break;
            case BytecodeOp::vmul: res[i] = ctx.make_binary(is_f ? BVOp::FMul : BVOp::Mul, lhs[i], rhs[i], ew); break;
            case BytecodeOp::vdiv:
                if (!is_f) return fail_bc_vec(cb, "Integer vdiv unsupported in bytecode verifier");
                res[i] = ctx.make_binary(BVOp::FDiv, lhs[i], rhs[i], ew);
                break;
            case BytecodeOp::vmin:
                // Matches FastInterpreter `val_vmin` (value_vec.cpp): `(b < a) ? b : a` for floats.
                res[i] = is_f ? ctx.make_ite(ctx.make_binary(BVOp::FLt, rhs[i], lhs[i], 1), rhs[i], lhs[i])
                              : ctx.make_ite(ctx.make_binary(BVOp::Slt, lhs[i], rhs[i], 1), lhs[i], rhs[i]);
                break;
            case BytecodeOp::vmax:
                // Matches FastInterpreter `val_vmax` (value_vec.cpp): `(b > a) ? b : a` for floats.
                res[i] = is_f ? ctx.make_ite(ctx.make_binary(BVOp::FGt, rhs[i], lhs[i], 1), rhs[i], lhs[i])
                              : ctx.make_ite(ctx.make_binary(BVOp::Sgt, lhs[i], rhs[i], 1), lhs[i], rhs[i]);
                break;
            case BytecodeOp::vand: res[i] = ctx.make_binary(BVOp::And, lhs[i], rhs[i], ew); break;
            case BytecodeOp::vor:  res[i] = ctx.make_binary(BVOp::Or,  lhs[i], rhs[i], ew); break;
            case BytecodeOp::vxor: res[i] = ctx.make_binary(BVOp::Xor, lhs[i], rhs[i], ew); break;
            default: return fail_bc_vec(cb, "Unhandled bytecode vector op");
        }
    }
    cb.vec_regs[a] = std::move(res);
    return BcVecStatus::Handled;
}

} // namespace brass::verify
