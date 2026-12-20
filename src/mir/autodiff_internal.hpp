#pragma once

#include <brass/mir/autodiff.hpp>
#include <brass/mir/builder.hpp>
#include <brass/target/gpu_intrinsics.hpp>

#include <cmath>
#include <string>
#include <string_view>

namespace brass::ad_detail {

/// Appends a new basic block to `b`'s function WITHOUT moving `b`'s insertion point.
inline BasicBlock* make_block(Builder& b, std::string_view name) {
    BasicBlock* prev = b.current_block();
    BasicBlock* bb = b.append_block(name);
    if (prev) b.position_at_end(prev);
    return bb;
}

inline bool is_fp_scalar(Type t) noexcept {
    return t.is_any_float();
}

inline bool is_fp_vector(Type t) noexcept {
    switch (t.kind()) {
        case TypeKind::F32x4:
        case TypeKind::F64x2:
        case TypeKind::F32x8:
        case TypeKind::F64x4:
            return true;
        default:
            return false;
    }
}

inline Type fp_lane_type(Type t) noexcept {
    switch (t.kind()) {
        case TypeKind::F32x4:
        case TypeKind::F32x8:
            return Type::f32();
        case TypeKind::F64x2:
        case TypeKind::F64x4:
            return Type::f64();
        default:
            return t;
    }
}

/// Returns the canonical base name of a math or GPU intrinsic call.
inline std::string_view canonical_math_callee(std::string_view raw) noexcept {
    std::string_view c = target::canonical_gpu_intrinsic(raw);
    if (c.rfind("ptx_", 0) == 0) return c.substr(4);
    if (c.rfind("llvm.", 0) == 0) return c.substr(5);
    return c;
}

/// Returns true if `raw` names a known differentiable scalar math call.
inline bool is_known_diff_math_call(std::string_view raw) noexcept {
    std::string_view n = canonical_math_callee(raw);
    return n == "sin" || n == "cos" || n == "tan" ||
           n == "asin" || n == "acos" || n == "atan" || n == "atan2" ||
           n == "sinh" || n == "cosh" || n == "tanh" ||
           n == "exp" || n == "exp2" || n == "ex2" ||
           n == "log" || n == "log2" || n == "lg2" ||
           n == "sqrt" || n == "sqrt_rn" || n == "rsqrt" ||
           n == "rcp" || n == "rcp_approx" || n == "div_approx" ||
           n == "pow" || n == "fabs" || n == "fmin" || n == "fmax" ||
           n == "clamp" || n == "mix" || n == "smoothstep" || n == "fma" ||
           n == "sinf" || n == "cosf" || n == "tanf" ||
           n == "asinf" || n == "acosf" || n == "atanf" || n == "atan2f" ||
           n == "sinhf" || n == "coshf" || n == "tanhf" ||
           n == "expf" || n == "exp2f" || n == "logf" || n == "log2f" ||
           n == "sqrtf" || n == "powf" || n == "fabsf" || n == "fminf" || n == "fmaxf";
}

/// Builds a floating-point constant of any differentiable scalar or vector type.
inline Value* build_fp_const(Builder& b, Type t, double val) {
    if (t == Type::f32()) return b.build_fconst_f32(static_cast<float>(val));
    if (t == Type::f64()) return b.build_fconst_f64(val);
    if (t == Type::f16()) return b.build_fptrunc_f16_f32(b.build_fconst_f32(static_cast<float>(val)));
    if (t == Type::bf16()) return b.build_fptrunc_bf16_f32(b.build_fconst_f32(static_cast<float>(val)));
    if (is_fp_vector(t)) {
        if (val == 0.0) return b.build_vzero(t);
        Value* lane = build_fp_const(b, fp_lane_type(t), val);
        return b.build_vbroadcast(t, lane);
    }
    return b.build_fconst_f64(val);
}

inline Value* build_fp_zero(Builder& b, Type t) {
    return build_fp_const(b, t, 0.0);
}

inline Value* build_fp_one(Builder& b, Type t) {
    return build_fp_const(b, t, 1.0);
}

/// Polymorphic add/sub/mul/div/neg across scalar FP and vector FP types.
inline Value* build_fp_add(Builder& b, Value* a, Value* c) {
    if (is_fp_vector(a->type())) return b.build_vadd(a, c);
    return b.build_add(a, c);
}

inline Value* build_fp_sub(Builder& b, Value* a, Value* c) {
    if (is_fp_vector(a->type())) return b.build_vsub(a, c);
    return b.build_sub(a, c);
}

inline Value* build_fp_mul(Builder& b, Value* a, Value* c) {
    if (is_fp_vector(a->type())) return b.build_vmul(a, c);
    return b.build_mul(a, c);
}

inline Value* build_fp_div(Builder& b, Value* a, Value* c) {
    if (is_fp_vector(a->type())) return b.build_vdiv(a, c);
    return b.build_sdiv(a, c);
}

inline Value* build_fp_neg(Builder& b, Value* a) {
    if (is_fp_vector(a->type())) return b.build_vneg(a);
    return b.build_neg(a);
}

inline Value* build_fp_max(Builder& b, Value* a, Value* c) {
    if (is_fp_vector(a->type())) return b.build_vmax(a, c);
    return b.build_fmax(a, c);
}

inline Value* build_fp_sqrt(Builder& b, Value* a) {
    if (is_fp_vector(a->type())) return b.build_vsqrt(a);
    return b.build_sqrt(a);
}

/// Emits a math call using the matching convention of the primal call (`ptx_*`, `gpu_*`, or libm).
inline Value* build_math_call(Builder& b, std::string_view primal_callee, std::string_view base_name,
                              Type t, std::initializer_list<Value*> args) {
    const bool is_ptx = primal_callee.rfind("ptx_", 0) == 0;
    const bool is_gpu = primal_callee.rfind("gpu_", 0) == 0;
    const bool has_f_suffix = !is_ptx && !is_gpu && t == Type::f32();
    std::string sym;
    if (is_ptx) {
        sym = "ptx_" + std::string(base_name);
    } else if (is_gpu) {
        sym = "gpu_" + std::string(base_name);
    } else {
        sym = std::string(base_name);
        if (has_f_suffix) sym += "f";
    }
    if (Module* m = b.current_module()) {
        if (!m->has_external_symbol(sym)) m->add_external_symbol(sym);
    }
    return b.build_call(sym, t, args);
}

/// Computes `max(x, eps)` when `nan_safe` is true to protect singular denominators.
inline Value* safe_pos_denom(Builder& b, Value* x, bool nan_safe) {
    if (!nan_safe) return x;
    Value* eps = build_fp_const(b, x->type(), 1e-12);
    return build_fp_max(b, x, eps);
}

/// Returns true if `inst` is a GPU shared memory intrinsic or workgroup barrier.
inline bool is_gpu_shared_alloc(std::string_view sym) noexcept {
    std::string_view c = target::canonical_gpu_intrinsic(sym);
    return c == "ptx_shared_alloc_f32" || c == "ptx_shared_alloc_f64";
}

inline bool is_gpu_shared_load(std::string_view sym) noexcept {
    std::string_view c = target::canonical_gpu_intrinsic(sym);
    return c == "ptx_shared_load_f32" || c == "ptx_shared_load_f64" ||
           c == "ptx_shared_load_f32_indexed" || c == "ptx_shared_load_f64_indexed";
}

inline bool is_gpu_shared_store(std::string_view sym) noexcept {
    std::string_view c = target::canonical_gpu_intrinsic(sym);
    return c == "ptx_shared_store_f32" || c == "ptx_shared_store_f64" ||
           c == "ptx_shared_store_f32_indexed" || c == "ptx_shared_store_f64_indexed";
}

inline bool is_gpu_barrier(std::string_view sym) noexcept {
    std::string_view c = target::canonical_gpu_intrinsic(sym);
    return c == "ptx_sync" || c == "ptx_bar_sync" || c == "ptx_subgroup_barrier";
}

/// Traces a derived pointer value (e.g. `add(ptr, offset)`) back to its root
/// parameter, `alloca`, or `gpu_shared_alloc` pointer.
inline const Value* root_pointer(const Value* ptr) noexcept {
    int hops = 0;
    while (ptr && hops++ < 32) {
        if (!ptr->is_instruction()) return ptr;
        const Instruction* def = ptr->defining_instruction();
        if (!def) return ptr;
        if (def->opcode() == Opcode::add || def->opcode() == Opcode::sub) {
            if (def->operand_count() >= 1 && def->operand(0) && def->operand(0)->type().is_pointer()) {
                ptr = def->operand(0);
                continue;
            }
        }
        return ptr;
    }
    return ptr;
}

/// Computes `d(f(a))` partial derivative w.r.t. operand `arg_idx` for a known math call.
/// Returns nullptr if the derivative with respect to `arg_idx` is identically zero.
inline Value* build_math_partial(Builder& b, std::string_view raw_callee, Value* result_val,
                                 const std::vector<Value*>& args, size_t arg_idx, bool nan_safe) {
    std::string_view n = canonical_math_callee(raw_callee);
    // Strip trailing 'f' from libm names like sinf/cosf/expf/logf/sqrtf/powf/fabsf/atan2f
    if (n.size() > 2 && n.back() == 'f' && n != "fmin" && n != "fmax") {
        std::string_view trimmed = n.substr(0, n.size() - 1);
        if (is_known_diff_math_call(trimmed)) n = trimmed;
    }
    Type t = result_val->type();
    if (args.size() == 1 && arg_idx == 0) {
        Value* x = args[0];
        if (n == "sin") return build_math_call(b, raw_callee, "cos", t, {x});
        if (n == "cos") return build_fp_neg(b, build_math_call(b, raw_callee, "sin", t, {x}));
        if (n == "tan") {
            Value* c = build_math_call(b, raw_callee, "cos", t, {x});
            return build_fp_div(b, build_fp_one(b, t), build_fp_mul(b, c, c));
        }
        if (n == "asin" || n == "acos") {
            Value* one_m_x2 = build_fp_sub(b, build_fp_one(b, t), build_fp_mul(b, x, x));
            Value* den = build_fp_sqrt(b, safe_pos_denom(b, one_m_x2, nan_safe));
            Value* d = build_fp_div(b, build_fp_one(b, t), den);
            return (n == "acos") ? build_fp_neg(b, d) : d;
        }
        if (n == "atan") {
            Value* den = build_fp_add(b, build_fp_one(b, t), build_fp_mul(b, x, x));
            return build_fp_div(b, build_fp_one(b, t), den);
        }
        if (n == "sinh") return build_math_call(b, raw_callee, "cosh", t, {x});
        if (n == "cosh") return build_math_call(b, raw_callee, "sinh", t, {x});
        if (n == "tanh") {
            return build_fp_sub(b, build_fp_one(b, t), build_fp_mul(b, result_val, result_val));
        }
        if (n == "exp") return result_val;
        if (n == "exp2" || n == "ex2") {
            return build_fp_mul(b, result_val, build_fp_const(b, t, 0.6931471805599453));
        }
        if (n == "log") {
            return build_fp_div(b, build_fp_one(b, t), safe_pos_denom(b, x, nan_safe));
        }
        if (n == "log2" || n == "lg2") {
            return build_fp_div(b, build_fp_const(b, t, 1.4426950408889634), safe_pos_denom(b, x, nan_safe));
        }
        if (n == "sqrt" || n == "sqrt_rn") {
            Value* two_y = build_fp_mul(b, build_fp_const(b, t, 2.0), result_val);
            return build_fp_div(b, build_fp_one(b, t), safe_pos_denom(b, two_y, nan_safe));
        }
        if (n == "rsqrt") {
            Value* num = build_fp_mul(b, build_fp_const(b, t, -0.5), result_val);
            return build_fp_div(b, num, safe_pos_denom(b, x, nan_safe));
        }
        if (n == "rcp" || n == "rcp_approx") {
            return build_fp_neg(b, build_fp_mul(b, result_val, result_val));
        }
        if (n == "fabs") {
            Value* zero = build_fp_zero(b, t);
            Value* pos = b.build_sgt(x, zero);
            Value* neg = b.build_slt(x, zero);
            Value* neg_or_zero = b.build_select(neg, build_fp_const(b, t, -1.0), zero);
            return b.build_select(pos, build_fp_one(b, t), neg_or_zero);
        }
    } else if (args.size() == 2) {
        Value* a = args[0];
        Value* c = args[1];
        if (n == "pow") {
            Value* safe_a = safe_pos_denom(b, a, nan_safe);
            if (arg_idx == 0) {
                Value* pm1 = build_fp_sub(b, c, build_fp_one(b, t));
                Value* pw = build_math_call(b, raw_callee, "pow", t, {safe_a, pm1});
                return build_fp_mul(b, c, pw);
            }
            if (arg_idx == 1) {
                Value* lg = build_math_call(b, raw_callee, "log", t, {safe_a});
                return build_fp_mul(b, result_val, lg);
            }
        }
        if (n == "atan2") {
            Value* den = build_fp_add(b, build_fp_mul(b, a, a), build_fp_mul(b, c, c));
            den = safe_pos_denom(b, den, nan_safe);
            if (arg_idx == 0) return build_fp_div(b, c, den);
            if (arg_idx == 1) return build_fp_neg(b, build_fp_div(b, a, den));
        }
        if (n == "fmin") {
            Value* cond = b.build_sle(a, c);
            return arg_idx == 0 ? b.build_select(cond, build_fp_one(b, t), build_fp_zero(b, t))
                                : b.build_select(cond, build_fp_zero(b, t), build_fp_one(b, t));
        }
        if (n == "fmax") {
            Value* cond = b.build_sge(a, c);
            return arg_idx == 0 ? b.build_select(cond, build_fp_one(b, t), build_fp_zero(b, t))
                                : b.build_select(cond, build_fp_zero(b, t), build_fp_one(b, t));
        }
        if (n == "div_approx") {
            if (arg_idx == 0) return build_fp_div(b, build_fp_one(b, t), c);
            if (arg_idx == 1) return build_fp_neg(b, build_fp_div(b, a, build_fp_mul(b, c, c)));
        }
    } else if (args.size() == 3) {
        Value* a = args[0];
        Value* c = args[1];
        Value* d = args[2];
        if (n == "fma") {
            if (arg_idx == 0) return c;
            if (arg_idx == 1) return a;
            if (arg_idx == 2) return build_fp_one(b, t);
        }
        if (n == "mix") {
            if (arg_idx == 0) return build_fp_sub(b, build_fp_one(b, t), d);
            if (arg_idx == 1) return d;
            if (arg_idx == 2) return build_fp_sub(b, c, a);
        }
        if (n == "clamp") {
            Value* ge_lo = b.build_sge(a, c);
            Value* le_hi = b.build_sle(a, d);
            Value* in_mid = b.build_and(ge_lo, le_hi);
            if (arg_idx == 0) return b.build_select(in_mid, build_fp_one(b, t), build_fp_zero(b, t));
            if (arg_idx == 1) return b.build_select(ge_lo, build_fp_zero(b, t), build_fp_one(b, t));
            if (arg_idx == 2) {
                Value* gt_hi = b.build_and(ge_lo, b.build_eq(le_hi, b.build_iconst_i32(0)));
                return b.build_select(gt_hi, build_fp_one(b, t), build_fp_zero(b, t));
            }
        }
    }
    return nullptr;
}

} // namespace brass::ad_detail
