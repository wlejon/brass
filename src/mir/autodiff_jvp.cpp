#include "autodiff_internal.hpp"

#include <brass/mir/verifier.hpp>

#include <algorithm>
#include <unordered_map>

namespace brass {

namespace {

using namespace ad_detail;

/// Clones a non-terminator instruction from `primal` into `b` using `val_map`.
Value* clone_primal_inst(Builder& b, const Instruction* inst,
                         const std::unordered_map<const Value*, Value*>& val_map) {
    auto map_op = [&](const Value* v) -> Value* {
        if (!v) return nullptr;
        auto it = val_map.find(v);
        return it != val_map.end() ? it->second : const_cast<Value*>(v);
    };

    Instruction* copy = b.arena().make<Instruction>(inst->opcode(), inst->type());
    copy->copy_attributes_from(*inst);
    if (!inst->symbol().empty()) {
        copy->set_symbol(b.current_module()->string_pool().intern(inst->symbol()));
    }
    if (!inst->extra_symbol().empty()) {
        copy->set_extra_symbol(b.current_module()->string_pool().intern(inst->extra_symbol()));
    }
    copy->set_loc(inst->loc());
    for (const Value* op : inst->operands()) {
        copy->add_operand(map_op(op));
    }
    Value* res = nullptr;
    if (inst->produces_value()) {
        res = b.create_value(inst->type());
        res->set_defining_instruction(copy);
        copy->set_result(res);
    }
    b.insert(copy);
    return res;
}

} // namespace

AdResult build_jvp(Module& mod, const Function& primal, const AdConfig& cfg) {
    AdResult result;
    if (!primal.has_body() || !primal.entry_block()) {
        result.diagnostic = "build_jvp: primal function has no body";
        return result;
    }

    result.activity = analyze_activity(primal, cfg);
    const ActivityReport& act = result.activity;

    // Determine JVP parameter list:
    //   [primal params...] + [tangent params for active_params and output_ptr_params]
    std::vector<Type> jvp_param_types = primal.param_types();
    std::vector<size_t> tangent_param_indices = act.resolved_active_params;
    for (size_t out_idx : cfg.output_ptr_params) {
        if (std::find(tangent_param_indices.begin(), tangent_param_indices.end(), out_idx) ==
            tangent_param_indices.end()) {
            tangent_param_indices.push_back(out_idx);
        }
    }
    for (size_t idx : tangent_param_indices) {
        if (idx >= primal.param_count()) {
            result.diagnostic = "build_jvp: active_params index out of range";
            return result;
        }
        jvp_param_types.push_back(primal.param_type(idx));
    }

    const Type ret_type = primal.return_type();
    const std::string fn_name = cfg.output_name.empty()
                                    ? (std::string(primal.name()) + "__jvp")
                                    : cfg.output_name;
    Function* jvp = mod.create_function(fn_name, ret_type, jvp_param_types);
    jvp->set_allow_fp_reassociation(primal.allow_fp_reassociation());

    Builder b(mod);
    b.set_function(jvp);

    // 1. Create mirrored basic blocks and block parameters.
    std::unordered_map<const BasicBlock*, BasicBlock*> bb_map;
    std::unordered_map<const Value*, Value*> val_map;
    std::unordered_map<const Value*, Value*> tan_map;      // active float value -> tangent float value
    std::unordered_map<const Value*, Value*> tan_ptr_map;  // active pointer/shared -> shadow pointer

    for (const BasicBlock* bb : primal.blocks()) {
        BasicBlock* dst = b.append_block(bb->name());
        bb_map[bb] = dst;
        for (size_t i = 0; i < bb->param_count(); ++i) {
            const Value* p = bb->param(i);
            val_map[p] = b.add_block_param(dst, p->type());
        }
    }

    // Entry tangent parameters.
    const BasicBlock* primal_entry = primal.entry_block();
    BasicBlock* jvp_entry = bb_map[primal_entry];
    for (size_t idx : tangent_param_indices) {
        const Value* p = primal_entry->param(idx);
        Value* dp = b.add_block_param(jvp_entry, p->type());
        if (p->type().is_pointer()) {
            tan_ptr_map[p] = dp;
        } else {
            tan_map[p] = dp;
        }
    }

    // Non-entry block tangent parameters for active block params.
    struct BlockTanParam {
        size_t orig_index;
        bool is_ptr;
    };
    std::unordered_map<const BasicBlock*, std::vector<BlockTanParam>> bb_tan_params;
    for (const BasicBlock* bb : primal.blocks()) {
        if (bb == primal_entry) continue;
        BasicBlock* dst = bb_map[bb];
        auto& list = bb_tan_params[bb];
        for (size_t i = 0; i < bb->param_count(); ++i) {
            const Value* p = bb->param(i);
            if (act.is_active(p)) {
                Value* dp = b.add_block_param(dst, p->type());
                tan_map[p] = dp;
                list.push_back({i, false});
            } else if (act.is_active_ptr(p)) {
                Value* dp = b.add_block_param(dst, p->type());
                tan_ptr_map[p] = dp;
                list.push_back({i, true});
            }
        }
    }

    auto get_primal = [&](const Value* v) -> Value* {
        if (!v) return nullptr;
        auto it = val_map.find(v);
        return it != val_map.end() ? it->second : const_cast<Value*>(v);
    };

    auto get_tan = [&](const Value* v) -> Value* {
        if (!v) return nullptr;
        auto it = tan_map.find(v);
        if (it != tan_map.end()) return it->second;
        return build_fp_zero(b, v->type());
    };

    auto get_tan_ptr = [&](const Value* p) -> Value* {
        if (!p) return nullptr;
        auto it = tan_ptr_map.find(p);
        return it != tan_ptr_map.end() ? it->second : nullptr;
    };

    auto build_target_args = [&](const BranchTarget& tgt) -> std::vector<Value*> {
        std::vector<Value*> out;
        out.reserve(tgt.args.size() + 4);
        for (const Value* a : tgt.args) out.push_back(get_primal(a));
        auto it = bb_tan_params.find(tgt.block);
        if (it != bb_tan_params.end()) {
            for (const BlockTanParam& tp : it->second) {
                const Value* a = (tp.orig_index < tgt.args.size()) ? tgt.args[tp.orig_index] : nullptr;
                if (tp.is_ptr) {
                    Value* dp = get_tan_ptr(a);
                    out.push_back(dp ? dp : get_primal(a));
                } else {
                    out.push_back(get_tan(a));
                }
            }
        }
        return out;
    };

    // 2. Emit primal + tangent instructions block by block.
    for (const BasicBlock* bb : primal.blocks()) {
        b.position_at_end(bb_map[bb]);
        for (const Instruction* inst : *bb) {
            const Opcode op = inst->opcode();

            // Terminators
            if (op == Opcode::br) {
                const auto& t = inst->branch_target();
                b.build_br(bb_map[t.block], build_target_args(t));
                continue;
            }
            if (op == Opcode::br_if) {
                const auto& tt = inst->true_target();
                const auto& ft = inst->false_target();
                b.build_br_if(get_primal(inst->operand(0)),
                              bb_map[tt.block], build_target_args(tt),
                              bb_map[ft.block], build_target_args(ft));
                continue;
            }
            if (op == Opcode::switch_) {
                const auto& dt = inst->default_target();
                std::vector<SwitchCase> cases;
                cases.reserve(inst->switch_cases().size());
                for (const auto& sc : inst->switch_cases()) {
                    cases.emplace_back(sc.value, bb_map[sc.target.block], build_target_args(sc.target));
                }
                b.build_switch(get_primal(inst->operand(0)), bb_map[dt.block], build_target_args(dt), cases);
                continue;
            }
            if (op == Opcode::ret) {
                if (ret_type.is_void()) {
                    b.build_ret_void();
                } else if (is_differentiable_type(ret_type) && inst->operand_count() >= 1) {
                    b.build_ret(get_tan(inst->operand(0)));
                } else if (inst->operand_count() >= 1) {
                    b.build_ret(get_primal(inst->operand(0)));
                } else {
                    b.build_ret_void();
                }
                continue;
            }
            if (op == Opcode::unreachable) {
                b.build_unreachable();
                continue;
            }

            // Clone primal instruction first.
            Value* primal_res = clone_primal_inst(b, inst, val_map);
            if (inst->produces_value()) val_map[inst->result()] = primal_res;

            // Pointer shadow allocation & derivation.
            if (op == Opcode::alloca_ && inst->result() && act.is_active_ptr(inst->result())) {
                const uint32_t sz = static_cast<uint32_t>(std::max<int32_t>(inst->imm_i32(), 4));
                const uint32_t al = static_cast<uint32_t>(std::max<int32_t>(inst->offset(), 4));
                Value* shadow = b.build_alloca(sz, al);
                tan_ptr_map[inst->result()] = shadow;
                // Zero-initialize scalar/small shadow allocas (up to 64 bytes) cleanly.
                for (uint32_t off = 0; off + 4 <= sz && off < 64; off += 4) {
                    b.build_store(Type::i32(), shadow, static_cast<int32_t>(off), b.build_iconst_i32(0));
                }
                continue;
            }
            if ((op == Opcode::add || op == Opcode::sub) && inst->result() &&
                inst->result()->type().is_pointer() && act.is_active_ptr(inst->result())) {
                if (Value* sp = get_tan_ptr(inst->operand(0))) {
                    Value* off = get_primal(inst->operand(1));
                    tan_ptr_map[inst->result()] = (op == Opcode::add) ? b.build_add(sp, off) : b.build_sub(sp, off);
                }
                continue;
            }

            // GPU shared memory allocation shadow.
            if (op == Opcode::call && is_gpu_shared_alloc(inst->symbol()) &&
                inst->result() && act.is_active_ptr(inst->result())) {
                std::vector<Value*> cargs;
                for (const Value* a : inst->operands()) cargs.push_back(get_primal(a));
                tan_ptr_map[inst->result()] = b.build_call(inst->symbol(), inst->type(), cargs);
                continue;
            }

            // Skip inactive instructions.
            if (!act.is_active(inst)) continue;

            // Memory load/store tangent propagation.
            if (op == Opcode::load) {
                if (Value* sp = get_tan_ptr(inst->operand(0))) {
                    tan_map[inst->result()] = b.build_load(inst->type(), sp, inst->offset());
                }
                continue;
            }
            if (op == Opcode::load_indexed) {
                if (Value* sp = get_tan_ptr(inst->operand(0))) {
                    tan_map[inst->result()] = b.build_load_indexed(
                        inst->type(), sp, get_primal(inst->operand(1)), inst->scale(), inst->offset());
                }
                continue;
            }
            if (op == Opcode::vload) {
                if (Value* sp = get_tan_ptr(inst->operand(0))) {
                    tan_map[inst->result()] = b.build_vload(inst->type(), sp, inst->offset());
                }
                continue;
            }
            if (op == Opcode::store) {
                if (Value* sp = get_tan_ptr(inst->operand(0))) {
                    b.build_store(inst->memory_type(), sp, inst->offset(), get_tan(inst->operand(1)));
                }
                continue;
            }
            if (op == Opcode::store_indexed) {
                if (Value* sp = get_tan_ptr(inst->operand(0))) {
                    b.build_store_indexed(inst->memory_type(), sp, get_primal(inst->operand(1)),
                                          inst->scale(), inst->offset(), get_tan(inst->operand(2)));
                }
                continue;
            }
            if (op == Opcode::vstore) {
                if (Value* sp = get_tan_ptr(inst->operand(0))) {
                    b.build_vstore(inst->memory_type(), sp, inst->offset(), get_tan(inst->operand(1)));
                }
                continue;
            }

            // GPU shared memory load/store tangent propagation.
            if (op == Opcode::call && is_gpu_shared_load(inst->symbol())) {
                if (Value* sp = get_tan_ptr(inst->operand(0))) {
                    std::vector<Value*> cargs;
                    cargs.push_back(sp);
                    for (size_t i = 1; i < inst->operand_count(); ++i) cargs.push_back(get_primal(inst->operand(i)));
                    tan_map[inst->result()] = b.build_call(inst->symbol(), inst->type(), cargs);
                }
                continue;
            }
            if (op == Opcode::call && is_gpu_shared_store(inst->symbol())) {
                if (Value* sp = get_tan_ptr(inst->operand(0))) {
                    std::vector<Value*> cargs;
                    cargs.push_back(sp);
                    for (size_t i = 1; i + 1 < inst->operand_count(); ++i) cargs.push_back(get_primal(inst->operand(i)));
                    cargs.push_back(get_tan(inst->operand(inst->operand_count() - 1)));
                    b.build_call(inst->symbol(), Type::void_type(), cargs);
                }
                continue;
            }
            if (op == Opcode::call && is_gpu_barrier(inst->symbol())) {
                continue; // Cloned barrier already synchronizes both primal and shadow shared memory.
            }
            if (op == Opcode::call && !inst->produces_value()) {
                if (const Function* callee = mod.get_function(inst->symbol()); callee && callee->has_body()) {
                    AdConfig sub_cfg;
                    sub_cfg.differentiate_all_floats = false;
                    sub_cfg.nan_safe_guards = cfg.nan_safe_guards;
                    sub_cfg.verify_output = false;
                    std::string suffix = "_a";
                    std::vector<Value*> pargs;
                    pargs.reserve(inst->operand_count());
                    for (size_t i = 0; i < inst->operand_count(); ++i) {
                        const Value* oa = inst->operand(i);
                        pargs.push_back(get_primal(oa));
                        const bool a = act.is_active(oa) || act.is_active_ptr(oa);
                        suffix += a ? '1' : '0';
                        if (a) sub_cfg.active_params.push_back(i);
                    }
                    if (!sub_cfg.active_params.empty()) {
                        sub_cfg.output_name = std::string(callee->name()) + "__jvp" + suffix;
                        Function* sub_jvp = mod.get_function(sub_cfg.output_name);
                        if (!sub_jvp) {
                            AdResult sub_res = build_jvp(mod, *callee, sub_cfg);
                            if (!sub_res.ok) {
                                result.diagnostic = "build_jvp: void callee '" + std::string(callee->name()) +
                                                    "' failed: " + sub_res.diagnostic;
                                return result;
                            }
                            sub_jvp = sub_res.diff_fn;
                        }
                        std::vector<Value*> call_args = pargs;
                        for (size_t i : sub_cfg.active_params) {
                            const Value* orig_a = inst->operand(i);
                            if (orig_a->type().is_pointer()) {
                                Value* dp = get_tan_ptr(orig_a);
                                call_args.push_back(dp ? dp : get_primal(orig_a));
                            } else {
                                call_args.push_back(get_tan(orig_a));
                            }
                        }
                        b.build_call(sub_jvp->name(), Type::void_type(), call_args);
                    }
                }
                continue;
            }

            // Scalar & vector arithmetic JVP rules.
            const Type rt = inst->type();
            Value* dt = nullptr;
            switch (op) {
                case Opcode::add:
                case Opcode::vadd: {
                    const Value* a = inst->operand(0);
                    const Value* c = inst->operand(1);
                    if (act.is_active(a) && act.is_active(c)) dt = build_fp_add(b, get_tan(a), get_tan(c));
                    else if (act.is_active(a)) dt = get_tan(a);
                    else dt = get_tan(c);
                    break;
                }
                case Opcode::sub:
                case Opcode::vsub: {
                    const Value* a = inst->operand(0);
                    const Value* c = inst->operand(1);
                    if (act.is_active(a) && act.is_active(c)) dt = build_fp_sub(b, get_tan(a), get_tan(c));
                    else if (act.is_active(a)) dt = get_tan(a);
                    else dt = build_fp_neg(b, get_tan(c));
                    break;
                }
                case Opcode::neg:
                case Opcode::vneg:
                    dt = build_fp_neg(b, get_tan(inst->operand(0)));
                    break;
                case Opcode::mul:
                case Opcode::vmul: {
                    const Value* a = inst->operand(0);
                    const Value* c = inst->operand(1);
                    Value* t1 = act.is_active(a) ? build_fp_mul(b, get_tan(a), get_primal(c)) : nullptr;
                    Value* t2 = act.is_active(c) ? build_fp_mul(b, get_primal(a), get_tan(c)) : nullptr;
                    if (t1 && t2) dt = build_fp_add(b, t1, t2);
                    else dt = t1 ? t1 : t2;
                    break;
                }
                case Opcode::sdiv:
                case Opcode::vdiv: {
                    const Value* a = inst->operand(0);
                    const Value* c = inst->operand(1);
                    Value* pb = get_primal(c);
                    Value* t1 = act.is_active(a) ? build_fp_div(b, get_tan(a), pb) : nullptr;
                    Value* t2 = nullptr;
                    if (act.is_active(c)) {
                        Value* num = build_fp_mul(b, get_primal(a), get_tan(c));
                        t2 = build_fp_div(b, num, build_fp_mul(b, pb, pb));
                    }
                    if (t1 && t2) dt = build_fp_sub(b, t1, t2);
                    else if (t1) dt = t1;
                    else if (t2) dt = build_fp_neg(b, t2);
                    break;
                }
                case Opcode::fma_f32:
                case Opcode::fma_f64:
                case Opcode::vfma: {
                    const Value* a = inst->operand(0);
                    const Value* c = inst->operand(1);
                    const Value* d = inst->operand(2);
                    Value* acc = nullptr;
                    if (act.is_active(a)) acc = build_fp_mul(b, get_tan(a), get_primal(c));
                    if (act.is_active(c)) {
                        Value* term = build_fp_mul(b, get_primal(a), get_tan(c));
                        acc = acc ? build_fp_add(b, acc, term) : term;
                    }
                    if (act.is_active(d)) acc = acc ? build_fp_add(b, acc, get_tan(d)) : get_tan(d);
                    dt = acc;
                    break;
                }
                case Opcode::sqrt_f32:
                case Opcode::sqrt_f64:
                case Opcode::vsqrt: {
                    Value* two_y = build_fp_mul(b, build_fp_const(b, rt, 2.0), primal_res);
                    dt = build_fp_div(b, get_tan(inst->operand(0)), safe_pos_denom(b, two_y, cfg.nan_safe_guards));
                    break;
                }
                case Opcode::fabs_f32:
                case Opcode::fabs_f64: {
                    Value* x = get_primal(inst->operand(0));
                    Value* dx = get_tan(inst->operand(0));
                    Value* zero = build_fp_zero(b, rt);
                    Value* pos = b.build_sgt(x, zero);
                    Value* neg = b.build_slt(x, zero);
                    Value* neg_or_zero = b.build_select(neg, build_fp_neg(b, dx), zero);
                    dt = b.build_select(pos, dx, neg_or_zero);
                    break;
                }
                case Opcode::fmin_f32:
                case Opcode::fmin_f64: {
                    Value* cond = b.build_sle(get_primal(inst->operand(0)), get_primal(inst->operand(1)));
                    dt = b.build_select(cond, get_tan(inst->operand(0)), get_tan(inst->operand(1)));
                    break;
                }
                case Opcode::fmax_f32:
                case Opcode::fmax_f64: {
                    Value* cond = b.build_sge(get_primal(inst->operand(0)), get_primal(inst->operand(1)));
                    dt = b.build_select(cond, get_tan(inst->operand(0)), get_tan(inst->operand(1)));
                    break;
                }
                case Opcode::vmin: {
                    Value* mask = b.build_vcmp(Opcode::vcmp_le, get_primal(inst->operand(0)), get_primal(inst->operand(1)));
                    dt = b.build_vselect(mask, get_tan(inst->operand(0)), get_tan(inst->operand(1)));
                    break;
                }
                case Opcode::vmax: {
                    Value* mask = b.build_vcmp(Opcode::vcmp_ge, get_primal(inst->operand(0)), get_primal(inst->operand(1)));
                    dt = b.build_vselect(mask, get_tan(inst->operand(0)), get_tan(inst->operand(1)));
                    break;
                }
                case Opcode::select:
                    dt = b.build_select(get_primal(inst->operand(0)), get_tan(inst->operand(1)), get_tan(inst->operand(2)));
                    break;
                case Opcode::vselect:
                    dt = b.build_vselect(get_primal(inst->operand(0)), get_tan(inst->operand(1)), get_tan(inst->operand(2)));
                    break;
                case Opcode::fptrunc_f32_f64:
                    dt = b.build_fptrunc_f32_f64(get_tan(inst->operand(0)));
                    break;
                case Opcode::fpext_f64_f32:
                    dt = b.build_fpext_f64_f32(get_tan(inst->operand(0)));
                    break;
                case Opcode::fptrunc_f16_f32:
                    dt = b.build_fptrunc_f16_f32(get_tan(inst->operand(0)));
                    break;
                case Opcode::fpext_f32_f16:
                    dt = b.build_fpext_f32_f16(get_tan(inst->operand(0)));
                    break;
                case Opcode::fptrunc_bf16_f32:
                    dt = b.build_fptrunc_bf16_f32(get_tan(inst->operand(0)));
                    break;
                case Opcode::fpext_f32_bf16:
                    dt = b.build_fpext_f32_bf16(get_tan(inst->operand(0)));
                    break;
                case Opcode::vbroadcast:
                    dt = b.build_vbroadcast(rt, get_tan(inst->operand(0)));
                    break;
                case Opcode::vextract_lane:
                    dt = b.build_vextract_lane(get_tan(inst->operand(0)), inst->lane());
                    break;
                case Opcode::vinsert_lane:
                    dt = b.build_vinsert_lane(get_tan(inst->operand(0)), get_tan(inst->operand(1)), inst->lane());
                    break;
                case Opcode::vshuffle:
                    dt = b.build_vshuffle(get_tan(inst->operand(0)), get_tan(inst->operand(1)), inst->shuffle_mask());
                    break;
                case Opcode::vconvert:
                    if (is_differentiable_type(inst->operand(0)->type())) {
                        dt = b.build_vconvert(rt, get_tan(inst->operand(0)));
                    }
                    break;
                case Opcode::call: {
                    std::vector<Value*> pargs;
                    pargs.reserve(inst->operand_count());
                    for (const Value* a : inst->operands()) pargs.push_back(get_primal(a));
                    if (is_known_diff_math_call(inst->symbol())) {
                        Value* acc = nullptr;
                        for (size_t i = 0; i < inst->operand_count(); ++i) {
                            if (!act.is_active(inst->operand(i))) continue;
                            Value* partial = build_math_partial(b, inst->symbol(), primal_res, pargs, i, cfg.nan_safe_guards);
                            if (!partial) continue;
                            Value* term = build_fp_mul(b, partial, get_tan(inst->operand(i)));
                            acc = acc ? build_fp_add(b, acc, term) : term;
                        }
                        dt = acc ? acc : build_fp_zero(b, rt);
                    } else if (const Function* callee = mod.get_function(inst->symbol()); callee && callee->has_body()) {
                        // Interprocedural JVP: synthesize or reuse JVP of the callee.
                        AdConfig sub_cfg;
                        sub_cfg.differentiate_all_floats = false;
                        sub_cfg.nan_safe_guards = cfg.nan_safe_guards;
                        sub_cfg.verify_output = false;
                        std::string suffix = "_a";
                        for (size_t i = 0; i < inst->operand_count(); ++i) {
                            const bool a = act.is_active(inst->operand(i)) || act.is_active_ptr(inst->operand(i));
                            suffix += a ? '1' : '0';
                            if (a) sub_cfg.active_params.push_back(i);
                        }
                        sub_cfg.output_name = std::string(callee->name()) + "__jvp" + suffix;
                        Function* sub_jvp = mod.get_function(sub_cfg.output_name);
                        if (!sub_jvp) {
                            AdResult sub_res = build_jvp(mod, *callee, sub_cfg);
                            if (!sub_res.ok) {
                                result.diagnostic = "build_jvp: callee '" + std::string(callee->name()) +
                                                    "' failed: " + sub_res.diagnostic;
                                return result;
                            }
                            sub_jvp = sub_res.diff_fn;
                        }
                        std::vector<Value*> call_args = pargs;
                        for (size_t i : sub_cfg.active_params) {
                            const Value* orig_a = inst->operand(i);
                            if (orig_a->type().is_pointer()) {
                                Value* dp = get_tan_ptr(orig_a);
                                call_args.push_back(dp ? dp : get_primal(orig_a));
                            } else {
                                call_args.push_back(get_tan(orig_a));
                            }
                        }
                        dt = b.build_call(sub_jvp->name(), rt, call_args);
                    } else {
                        result.diagnostic = "build_jvp: unsupported differentiable call '" + std::string(inst->symbol()) + "'";
                        return result;
                    }
                    break;
                }
                default:
                    result.diagnostic = "build_jvp: unsupported active opcode '" + std::string(opcode_name(op)) + "'";
                    return result;
            }

            if (dt && inst->produces_value()) {
                tan_map[inst->result()] = dt;
            }
        }
    }

    jvp->rebuild_cfg_predecessors();
    if (cfg.prune_dead_primal) {
        result.pruned_dead_insts = prune_dead_ad_code(*jvp);
    }

    if (cfg.verify_output) {
        DiagnosticReporter diag;
        if (!verify_module(mod, &diag)) {
            result.diagnostic = "build_jvp: generated invalid MIR:\n" + diag.format_all();
            return result;
        }
    }

    result.ok = true;
    result.diff_fn = jvp;
    return result;
}

} // namespace brass
