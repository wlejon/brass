#include "autodiff_vjp_internal.hpp"

namespace brass::ad_detail {

void emit_subgroup_reduced_atomic_add_f32(Builder& b, Module& mod, Value* ptr, Value* val) {
    auto ensure_ext = [&](std::string_view sym) {
        if (!mod.has_external_symbol(sym)) mod.add_external_symbol(sym);
    };
    ensure_ext("ptx_shfl_down_f32");
    ensure_ext("ptx_laneid");
    ensure_ext("ptx_atom_add_f32");

    Value* sum = val;
    for (int32_t delta : {16, 8, 4, 2, 1}) {
        Value* other = b.build_call("ptx_shfl_down_f32", Type::f32(), {sum, b.build_iconst_i32(delta)});
        sum = b.build_add(sum, other);
    }
    Value* lane = b.build_call("ptx_laneid", Type::i32());
    Value* is_zero = b.build_eq(lane, b.build_iconst_i32(0));
    BasicBlock* do_bb = make_block(b, "sg_atom");
    BasicBlock* skip_bb = make_block(b, "sg_done");
    b.build_br_if(is_zero, do_bb, skip_bb);
    b.position_at_end(do_bb);
    b.build_call("ptx_atom_add_f32", Type::f32(), {ptr, sum});
    b.build_br(skip_bb);
    b.position_at_end(skip_bb);
}

namespace {

bool emit_interproc_call_pullback(VjpEmitContext& ctx, const Instruction* inst, Value* ret_adj) {
    Builder& b = ctx.b;
    const ActivityReport& act = ctx.act;
    const Function* callee = ctx.mod.get_function(inst->symbol());
    if (!callee || !callee->has_body()) return false;

    AdConfig sub_cfg;
    sub_cfg.differentiate_all_floats = false;
    sub_cfg.nan_safe_guards = ctx.cfg.nan_safe_guards;
    sub_cfg.atomic_ptr_grads = ctx.cfg.atomic_ptr_grads;
    sub_cfg.enable_subgroup_reduction = ctx.cfg.enable_subgroup_reduction;
    sub_cfg.max_loop_tape_iters = ctx.cfg.max_loop_tape_iters;
    sub_cfg.checkpoint_slots = ctx.cfg.checkpoint_slots;
    sub_cfg.checkpoint_segment_len = ctx.cfg.checkpoint_segment_len;
    sub_cfg.return_single_grad = false;
    sub_cfg.verify_output = false;

    std::string suffix = "_a";
    std::vector<size_t> active_scalar_args;
    for (size_t i = 0; i < inst->operand_count(); ++i) {
        const Value* arg = inst->operand(i);
        const bool is_act_val = act.is_active(arg);
        const bool is_act_ptr = arg && arg->type().is_pointer() &&
                                (act.is_active_ptr(arg) || ctx.grad_ptr_of(arg) != nullptr);
        const bool is_out_ptr = arg && arg->type().is_pointer() && ctx.output_ptr_roots.count(root_pointer(arg)) != 0;
        if (is_out_ptr) {
            sub_cfg.output_ptr_params.push_back(i);
            suffix += 'o';
        } else if (is_act_val || is_act_ptr) {
            sub_cfg.active_params.push_back(i);
            if (is_act_val) active_scalar_args.push_back(i);
            suffix += '1';
        } else {
            suffix += '0';
        }
    }
    std::vector<size_t> grad_arg_indices = sub_cfg.active_params;
    for (size_t oi : sub_cfg.output_ptr_params) {
        grad_arg_indices.push_back(oi);
    }
    if (grad_arg_indices.empty()) return true;

    sub_cfg.output_name = std::string(callee->name()) + "__vjp" + suffix;
    Function* sub_vjp = ctx.mod.get_function(sub_cfg.output_name);
    if (!sub_vjp) {
        AdResult sub_res = build_vjp(ctx.mod, *callee, sub_cfg);
        if (!sub_res.ok) {
            ctx.error = "build_vjp: interprocedural callee '" + std::string(callee->name()) +
                        "' failed: " + sub_res.diagnostic;
            return false;
        }
        sub_vjp = sub_res.diff_fn;
    }

    // Assemble call args: [primal_args..., [ret_adj if callee has active float return], grad_ptrs...]
    std::vector<Value*> call_args;
    call_args.reserve(sub_vjp->param_count());
    for (const Value* a : inst->operands()) {
        Value* pv = ctx.load_primal(a);
        if (!pv) {
            ctx.error = "build_vjp: missing saved primal argument for call '" + std::string(callee->name()) + "'";
            return false;
        }
        call_args.push_back(pv);
    }

    const bool expects_ret_adj =
        (sub_vjp->param_count() == inst->operand_count() + 1 + grad_arg_indices.size());
    if (expects_ret_adj) {
        call_args.push_back(ret_adj ? ret_adj : build_fp_zero(b, callee->return_type()));
    }

    // Allocate zeroed stack grad slots for scalar/vector active args; pass shadow ptrs for ptr args.
    std::unordered_map<size_t, Value*> tmp_grad_slots;
    for (size_t idx : grad_arg_indices) {
        const Value* a = inst->operand(idx);
        if (a->type().is_pointer()) {
            Value* gp = ctx.grad_ptr_of(a);
            if (!gp) {
                ctx.error = "build_vjp: missing shadow pointer for call arg in '" + std::string(callee->name()) + "'";
                return false;
            }
            call_args.push_back(gp);
        } else {
            const uint32_t sz = std::max<uint32_t>(static_cast<uint32_t>(a->type().size_in_bytes()), 4u);
            BasicBlock* cur_bb = b.current_block();
            BasicBlock* entry_bb = b.current_function()->entry_block();
            b.position_before(entry_bb->terminator());
            Value* slot = b.build_alloca(sz, type_align_bytes(a->type()));
            b.position_at_end(cur_bb);
            b.build_store(a->type(), slot, 0, build_fp_zero(b, a->type()));
            tmp_grad_slots[idx] = slot;
            call_args.push_back(slot);
        }
    }

    b.build_call(sub_vjp->name(), Type::void_type(), call_args);

    for (size_t idx : active_scalar_args) {
        const Value* a = inst->operand(idx);
        Value* slot = tmp_grad_slots[idx];
        Value* contrib = is_fp_vector(a->type()) ? b.build_vload(a->type(), slot, 0) : b.build_load(a->type(), slot, 0);
        ctx.add_adj(a, contrib);
    }
    return true;
}

void emit_ptr_grad_accumulate(VjpEmitContext& ctx, Value* base_grad_ptr, Value* index,
                              uint8_t scale, int32_t offset, Type mem_type, Value* contrib) {
    Builder& b = ctx.b;
    if (ctx.cfg.atomic_ptr_grads && mem_type == Type::f32()) {
        Value* addr = base_grad_ptr;
        if (index) {
            Value* idx64 = (index->type() == Type::i64()) ? index : b.build_sext_i64(index);
            Value* byte_off = (scale > 1) ? b.build_mul(idx64, b.build_iconst_i64(scale)) : idx64;
            addr = b.build_add(addr, byte_off);
        }
        if (offset != 0) {
            addr = b.build_add(addr, b.build_iconst_i64(offset));
        }
        if (!ctx.mod.has_external_symbol("ptx_atom_add_f32")) {
            ctx.mod.add_external_symbol("ptx_atom_add_f32");
        }
        b.build_call("ptx_atom_add_f32", Type::f32(), {addr, contrib});
        return;
    }
    if (index) {
        Value* cur = b.build_load_indexed(mem_type, base_grad_ptr, index, scale, offset);
        Value* sum = build_fp_add(b, cur, contrib);
        b.build_store_indexed(mem_type, base_grad_ptr, index, scale, offset, sum);
    } else if (is_fp_vector(mem_type)) {
        Value* cur = b.build_vload(mem_type, base_grad_ptr, offset);
        Value* sum = build_fp_add(b, cur, contrib);
        b.build_vstore(mem_type, base_grad_ptr, offset, sum);
    } else {
        Value* cur = b.build_load(mem_type, base_grad_ptr, offset);
        Value* sum = build_fp_add(b, cur, contrib);
        b.build_store(mem_type, base_grad_ptr, offset, sum);
    }
}

} // namespace

bool emit_inst_pullback(VjpEmitContext& ctx, const Instruction* inst) {
    const Opcode op = inst->opcode();
    Builder& b = ctx.b;
    const ActivityReport& act = ctx.act;

    // GPU barrier reversal: reverse barriers mirror forward barriers.
    if (op == Opcode::call && is_gpu_barrier(inst->symbol())) {
        if (!ctx.mod.has_external_symbol(inst->symbol())) {
            ctx.mod.add_external_symbol(inst->symbol());
        }
        std::vector<Value*> cargs;
        for (const Value* a : inst->operands()) cargs.push_back(ctx.load_primal(a));
        b.build_call(inst->symbol(), Type::void_type(), cargs);
        ++ctx.shared_barriers_reversed;
        return true;
    }

    if (!act.is_active(inst)) return true;

    // Memory loads: accumulate adj[result] into shadow gradient buffer.
    if (op == Opcode::load || op == Opcode::load_indexed || op == Opcode::vload) {
        Value* gp = ctx.grad_ptr_of(inst->operand(0));
        if (!gp || !inst->result() || !act.is_active(inst->result())) return true;
        Value* g = ctx.load_adj(inst->result());
        Value* idx = (op == Opcode::load_indexed) ? ctx.load_primal(inst->operand(1)) : nullptr;
        emit_ptr_grad_accumulate(ctx, gp, idx, inst->scale(), inst->offset(), inst->type(), g);
        return true;
    }

    // Memory stores: read upstream cotangent from shadow buffer into adj[val],
    // then zero shadow slot (unless output seed is read-only) so earlier writes don't double-count.
    if (op == Opcode::store || op == Opcode::store_indexed || op == Opcode::vstore) {
        const Value* base = inst->operand(0);
        const Value* val = (op == Opcode::store_indexed) ? inst->operand(2) : inst->operand(1);
        Value* gp = ctx.grad_ptr_of(base);
        if (!gp || !act.is_active(val)) return true;
        const Type mt = inst->memory_type();
        Value* seed = nullptr;
        if (op == Opcode::store_indexed) {
            Value* idx = ctx.load_primal(inst->operand(1));
            seed = b.build_load_indexed(mt, gp, idx, inst->scale(), inst->offset());
            if (!ctx.output_ptr_roots.count(root_pointer(base))) {
                b.build_store_indexed(mt, gp, idx, inst->scale(), inst->offset(), build_fp_zero(b, mt));
            }
        } else if (op == Opcode::vstore) {
            seed = b.build_vload(mt, gp, inst->offset());
            if (!ctx.output_ptr_roots.count(root_pointer(base))) {
                b.build_vstore(mt, gp, inst->offset(), build_fp_zero(b, mt));
            }
        } else {
            seed = b.build_load(mt, gp, inst->offset());
            if (!ctx.output_ptr_roots.count(root_pointer(base))) {
                b.build_store(mt, gp, inst->offset(), build_fp_zero(b, mt));
            }
        }
        ctx.add_adj(val, seed);
        return true;
    }

    // GPU shared memory load -> atomic_add to shadow shared buffer.
    if (op == Opcode::call && is_gpu_shared_load(inst->symbol())) {
        Value* gsh = ctx.grad_ptr_of(inst->operand(0));
        if (!gsh || !inst->result() || !act.is_active(inst->result())) return true;
        Value* g = ctx.load_adj(inst->result());
        if (!ctx.mod.has_external_symbol("ptx_atom_shared_add_f32")) {
            ctx.mod.add_external_symbol("ptx_atom_shared_add_f32");
        }
        if (inst->operand_count() >= 2) {
            Value* idx = ctx.load_primal(inst->operand(1));
            Value* byte_off = b.build_mul(idx, b.build_iconst_i32(4));
            Value* addr = b.build_add(gsh, b.build_sext_i64(byte_off));
            b.build_call("ptx_atom_shared_add_f32", Type::f32(), {addr, g});
        } else {
            b.build_call("ptx_atom_shared_add_f32", Type::f32(), {gsh, g});
        }
        return true;
    }

    // GPU shared memory store -> read shadow shared gradient into adj[val] and clear slot.
    if (op == Opcode::call && is_gpu_shared_store(inst->symbol())) {
        Value* gsh = ctx.grad_ptr_of(inst->operand(0));
        const Value* val = inst->operand(inst->operand_count() - 1);
        if (!gsh || !act.is_active(val)) return true;
        const bool indexed = inst->operand_count() >= 3;
        const std::string load_sym = indexed ? "ptx_shared_load_f32_indexed" : "ptx_shared_load_f32";
        const std::string store_sym = indexed ? "ptx_shared_store_f32_indexed" : "ptx_shared_store_f32";
        if (!ctx.mod.has_external_symbol(load_sym)) ctx.mod.add_external_symbol(load_sym);
        if (!ctx.mod.has_external_symbol(store_sym)) ctx.mod.add_external_symbol(store_sym);
        Value* g = nullptr;
        if (indexed) {
            Value* idx = ctx.load_primal(inst->operand(1));
            g = b.build_call(load_sym, val->type(), {gsh, idx});
            b.build_call(store_sym, Type::void_type(), {gsh, idx, build_fp_zero(b, val->type())});
        } else {
            g = b.build_call(load_sym, val->type(), {gsh});
            b.build_call(store_sym, Type::void_type(), {gsh, build_fp_zero(b, val->type())});
        }
        ctx.add_adj(val, g);
        return true;
    }

    // Void interprocedural call with active pointer arguments.
    if (op == Opcode::call && !inst->produces_value()) {
        if (emit_interproc_call_pullback(ctx, inst, nullptr)) return true;
        if (!ctx.error.empty()) return false;
        return true;
    }

    if (!inst->produces_value() || !act.is_active(inst->result())) return true;
    Value* g = ctx.load_adj(inst->result());
    const Type rt = inst->type();

    switch (op) {
        case Opcode::add:
        case Opcode::vadd:
            ctx.add_adj(inst->operand(0), g);
            ctx.add_adj(inst->operand(1), g);
            return true;

        case Opcode::sub:
        case Opcode::vsub:
            ctx.add_adj(inst->operand(0), g);
            ctx.add_adj(inst->operand(1), build_fp_neg(b, g));
            return true;

        case Opcode::neg:
        case Opcode::vneg:
            ctx.add_adj(inst->operand(0), build_fp_neg(b, g));
            return true;

        case Opcode::mul:
        case Opcode::vmul: {
            const Value* a = inst->operand(0);
            const Value* c = inst->operand(1);
            if (act.is_active(a)) ctx.add_adj(a, build_fp_mul(b, g, ctx.load_primal(c)));
            if (act.is_active(c)) ctx.add_adj(c, build_fp_mul(b, g, ctx.load_primal(a)));
            return true;
        }

        case Opcode::sdiv:
        case Opcode::vdiv: {
            const Value* a = inst->operand(0);
            const Value* c = inst->operand(1);
            Value* pb = ctx.load_primal(c);
            if (act.is_active(a)) ctx.add_adj(a, build_fp_div(b, g, pb));
            if (act.is_active(c)) {
                Value* pa = ctx.load_primal(a);
                Value* num = build_fp_neg(b, build_fp_mul(b, g, pa));
                ctx.add_adj(c, build_fp_div(b, num, build_fp_mul(b, pb, pb)));
            }
            return true;
        }

        case Opcode::fma_f32:
        case Opcode::fma_f64:
        case Opcode::vfma: {
            const Value* a = inst->operand(0);
            const Value* c = inst->operand(1);
            const Value* d = inst->operand(2);
            if (act.is_active(a)) ctx.add_adj(a, build_fp_mul(b, g, ctx.load_primal(c)));
            if (act.is_active(c)) ctx.add_adj(c, build_fp_mul(b, g, ctx.load_primal(a)));
            if (act.is_active(d)) ctx.add_adj(d, g);
            return true;
        }

        case Opcode::sqrt_f32:
        case Opcode::sqrt_f64:
        case Opcode::vsqrt: {
            Value* y = ctx.load_primal(inst->result());
            Value* two_y = build_fp_mul(b, build_fp_const(b, rt, 2.0), y);
            ctx.add_adj(inst->operand(0), build_fp_div(b, g, safe_pos_denom(b, two_y, ctx.cfg.nan_safe_guards)));
            return true;
        }

        case Opcode::fabs_f32:
        case Opcode::fabs_f64: {
            Value* x = ctx.load_primal(inst->operand(0));
            Value* zero = build_fp_zero(b, rt);
            Value* pos = b.build_sgt(x, zero);
            Value* neg = b.build_slt(x, zero);
            Value* neg_or_zero = b.build_select(neg, build_fp_neg(b, g), zero);
            ctx.add_adj(inst->operand(0), b.build_select(pos, g, neg_or_zero));
            return true;
        }

        case Opcode::fmin_f32:
        case Opcode::fmin_f64: {
            Value* cond = b.build_sle(ctx.load_primal(inst->operand(0)), ctx.load_primal(inst->operand(1)));
            Value* z = build_fp_zero(b, rt);
            if (act.is_active(inst->operand(0))) ctx.add_adj(inst->operand(0), b.build_select(cond, g, z));
            if (act.is_active(inst->operand(1))) ctx.add_adj(inst->operand(1), b.build_select(cond, z, g));
            return true;
        }

        case Opcode::fmax_f32:
        case Opcode::fmax_f64: {
            Value* cond = b.build_sge(ctx.load_primal(inst->operand(0)), ctx.load_primal(inst->operand(1)));
            Value* z = build_fp_zero(b, rt);
            if (act.is_active(inst->operand(0))) ctx.add_adj(inst->operand(0), b.build_select(cond, g, z));
            if (act.is_active(inst->operand(1))) ctx.add_adj(inst->operand(1), b.build_select(cond, z, g));
            return true;
        }

        case Opcode::vmin: {
            Value* mask = b.build_vcmp(Opcode::vcmp_le, ctx.load_primal(inst->operand(0)), ctx.load_primal(inst->operand(1)));
            Value* z = build_fp_zero(b, rt);
            if (act.is_active(inst->operand(0))) ctx.add_adj(inst->operand(0), b.build_vselect(mask, g, z));
            if (act.is_active(inst->operand(1))) ctx.add_adj(inst->operand(1), b.build_vselect(mask, z, g));
            return true;
        }

        case Opcode::vmax: {
            Value* mask = b.build_vcmp(Opcode::vcmp_ge, ctx.load_primal(inst->operand(0)), ctx.load_primal(inst->operand(1)));
            Value* z = build_fp_zero(b, rt);
            if (act.is_active(inst->operand(0))) ctx.add_adj(inst->operand(0), b.build_vselect(mask, g, z));
            if (act.is_active(inst->operand(1))) ctx.add_adj(inst->operand(1), b.build_vselect(mask, z, g));
            return true;
        }

        case Opcode::select: {
            Value* cond = ctx.load_primal(inst->operand(0));
            Value* z = build_fp_zero(b, rt);
            if (act.is_active(inst->operand(1))) ctx.add_adj(inst->operand(1), b.build_select(cond, g, z));
            if (act.is_active(inst->operand(2))) ctx.add_adj(inst->operand(2), b.build_select(cond, z, g));
            return true;
        }

        case Opcode::vselect: {
            Value* mask = ctx.load_primal(inst->operand(0));
            Value* z = build_fp_zero(b, rt);
            if (act.is_active(inst->operand(1))) ctx.add_adj(inst->operand(1), b.build_vselect(mask, g, z));
            if (act.is_active(inst->operand(2))) ctx.add_adj(inst->operand(2), b.build_vselect(mask, z, g));
            return true;
        }

        case Opcode::fptrunc_f32_f64:
            ctx.add_adj(inst->operand(0), b.build_fpext_f64_f32(g));
            return true;
        case Opcode::fpext_f64_f32:
            ctx.add_adj(inst->operand(0), b.build_fptrunc_f32_f64(g));
            return true;
        case Opcode::fptrunc_f16_f32:
            ctx.add_adj(inst->operand(0), b.build_fpext_f32_f16(g));
            return true;
        case Opcode::fpext_f32_f16:
            ctx.add_adj(inst->operand(0), b.build_fptrunc_f16_f32(g));
            return true;
        case Opcode::fptrunc_bf16_f32:
            ctx.add_adj(inst->operand(0), b.build_fpext_f32_bf16(g));
            return true;
        case Opcode::fpext_f32_bf16:
            ctx.add_adj(inst->operand(0), b.build_fptrunc_bf16_f32(g));
            return true;

        case Opcode::vbroadcast: {
            // Pullback of broadcast is sum over all lanes.
            const uint32_t lanes = (rt == Type::f32x8() || rt == Type::f64x4()) ? 8u :
                                   (rt == Type::f32x4()) ? 4u : 2u;
            const uint32_t actual_lanes = (rt == Type::f64x4()) ? 4u : lanes;
            Value* acc = b.build_vextract_lane(g, 0);
            for (uint32_t l = 1; l < actual_lanes; ++l) {
                acc = b.build_add(acc, b.build_vextract_lane(g, l));
            }
            ctx.add_adj(inst->operand(0), acc);
            return true;
        }

        case Opcode::vextract_lane: {
            const Type vt = inst->operand(0)->type();
            Value* z = b.build_vzero(vt);
            ctx.add_adj(inst->operand(0), b.build_vinsert_lane(z, g, inst->lane()));
            return true;
        }

        case Opcode::vinsert_lane: {
            const uint32_t lane = inst->lane();
            if (act.is_active(inst->operand(1))) {
                ctx.add_adj(inst->operand(1), b.build_vextract_lane(g, lane));
            }
            if (act.is_active(inst->operand(0))) {
                Value* zero_lane = build_fp_zero(b, fp_lane_type(rt));
                ctx.add_adj(inst->operand(0), b.build_vinsert_lane(g, zero_lane, lane));
            }
            return true;
        }

        case Opcode::call: {
            if (is_known_diff_math_call(inst->symbol())) {
                std::vector<Value*> pargs;
                pargs.reserve(inst->operand_count());
                for (const Value* a : inst->operands()) pargs.push_back(ctx.load_primal(a));
                Value* res_val = ctx.load_primal(inst->result());
                for (size_t i = 0; i < inst->operand_count(); ++i) {
                    if (!act.is_active(inst->operand(i))) continue;
                    Value* partial = build_math_partial(b, inst->symbol(), res_val, pargs, i, ctx.cfg.nan_safe_guards);
                    if (!partial) continue;
                    ctx.add_adj(inst->operand(i), build_fp_mul(b, g, partial));
                }
                return true;
            }
            if (emit_interproc_call_pullback(ctx, inst, g)) return true;
            if (ctx.error.empty()) {
                ctx.error = "build_vjp: unsupported differentiable call '" + std::string(inst->symbol()) + "'";
            }
            return false;
        }

        default:
            ctx.error = "build_vjp: unsupported active opcode '" + std::string(opcode_name(op)) + "'";
            return false;
    }
}

} // namespace brass::ad_detail
