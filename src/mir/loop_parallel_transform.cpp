// Outlines a loop accepted by analyze_parallel_loop into a kernel
// `void kernel(i64 start, i64 end, ptr ctx)` that runs iterations
// [start, end) of it, and replaces the loop with one brass_parallel_for call.
//
// The kernel is a faithful copy of the loop: every block except the header
// is cloned with its control flow, the header's own (pure) computations are
// recomputed per iteration from the rebuilt induction variable, and values
// from before the loop arrive through a context block of 8-byte slots.

#include "ir_clone.hpp"
#include "loop_affine.hpp"
#include <brass/mir/loop_parallel.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/opcodes.hpp>
#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

namespace brass {

namespace {

using runtime::ReductionKind;

bool is_fp_kind(ReductionKind k) {
    return k == ReductionKind::SumF64 || k == ReductionKind::ProdF64 ||
           k == ReductionKind::MinF64 || k == ReductionKind::MaxF64;
}

// The value that leaves a partial result unchanged. -0.0 for a
// floating-point sum, so that init + identity == init even for init == -0.0.
Value* build_identity_for(Builder& b, ReductionKind kind, Type red_type, bool wide_int) {
    switch (kind) {
        case ReductionKind::SumF64: return b.build_fconst_f64(-0.0);
        case ReductionKind::ProdF64: return b.build_fconst_f64(1.0);
        case ReductionKind::MinF64: return b.build_fconst_f64(std::numeric_limits<double>::infinity());
        case ReductionKind::MaxF64: return b.build_fconst_f64(-std::numeric_limits<double>::infinity());
        default: break;
    }
    const bool i32 = !wide_int && red_type == Type::i32();
    int64_t id = 0;
    switch (kind) {
        case ReductionKind::SumI64:
        case ReductionKind::BitOrI64:
        case ReductionKind::BitXorI64: id = 0; break;
        case ReductionKind::ProdI64: id = 1; break;
        case ReductionKind::BitAndI64: id = -1; break;
        case ReductionKind::MinI64:
            id = i32 ? static_cast<int64_t>(std::numeric_limits<int32_t>::max())
                     : std::numeric_limits<int64_t>::max();
            break;
        case ReductionKind::MaxI64:
            id = i32 ? static_cast<int64_t>(std::numeric_limits<int32_t>::min())
                     : std::numeric_limits<int64_t>::min();
            break;
        default: id = 0; break;
    }
    if (i32) return b.build_iconst_i32(static_cast<int32_t>(id));
    return b.build_iconst_i64(id);
}

std::vector<ParallelLoopInfo::ReductionInfo> effective_reductions(const ParallelLoopInfo& pli) {
    if (!pli.reductions.empty()) return pli.reductions;
    if (!pli.has_reduction) return {};
    ParallelLoopInfo::ReductionInfo ri;
    ri.kind = pli.reduction_kind;
    ri.param_index = pli.reduction_param_index;
    ri.param = pli.reduction_param;
    ri.init_val = pli.reduction_init_val;
    ri.op_inst = pli.reduction_op_inst;
    ri.next_val = pli.reduction_next_val ? pli.reduction_next_val : (pli.reduction_op_inst ? pli.reduction_op_inst->result() : nullptr);
    ri.type = pli.reduction_type;
    return {ri};
}

Value* build_combine(Builder& b, ReductionKind kind, Value* lhs, Value* rhs) {
    switch (kind) {
        case ReductionKind::SumI64:
        case ReductionKind::SumF64: return b.build_add(lhs, rhs);
        case ReductionKind::ProdI64:
        case ReductionKind::ProdF64: return b.build_mul(lhs, rhs);
        case ReductionKind::BitAndI64: return b.build_and(lhs, rhs);
        case ReductionKind::BitOrI64: return b.build_or(lhs, rhs);
        case ReductionKind::BitXorI64: return b.build_xor(lhs, rhs);
        case ReductionKind::MinI64: return b.build_select(b.build_slt(lhs, rhs), lhs, rhs);
        case ReductionKind::MaxI64: return b.build_select(b.build_sgt(lhs, rhs), lhs, rhs);
        // `lhs` is the initial accumulator, `rhs` is the worker aggregate:
        // keep `lhs` on NaN and +/-0.0 ties to match sequential `if (v < acc) acc = v`.
        case ReductionKind::MinF64: return b.build_select(b.build_slt(rhs, lhs), rhs, lhs);
        case ReductionKind::MaxF64: return b.build_select(b.build_sgt(rhs, lhs), rhs, lhs);
        default: return lhs;
    }
}

Value* build_int_const(Builder& b, Type t, int64_t v) {
    return t == Type::i32() ? b.build_iconst_i32(static_cast<int32_t>(v)) : b.build_iconst_i64(v);
}

// A copy of an iconst/fconst in the builder's current block.
Value* rematerialize(Builder& b, const Value* v) {
    const Instruction* def = v->defining_instruction();
    switch (def->opcode()) {
        case Opcode::iconst_i32: return b.build_iconst_i32(def->imm_i32());
        case Opcode::iconst_i64: return b.build_iconst_i64(def->imm_i64());
        default:
            return def->type() == Type::f32()
                ? b.build_fconst_f32(static_cast<float>(def->imm_f64()))
                : b.build_fconst_f64(def->imm_f64());
    }
}

// Maps a value from before the loop into the kernel: constants are copied,
// everything else was loaded from the context.
Value* outside_value(Builder& b, ir::ValueMap& vm, Value* v) {
    auto it = vm.find(v);
    if (it != vm.end()) return it->second;
    Value* out = affine::is_plain_constant(v) ? rematerialize(b, v) : v;
    vm[v] = out;
    return out;
}

Function* outline_kernel(Function& fn, const ParallelLoopInfo& pli, const std::string& name) {
    Module* mod = fn.parent();
    Function* kfn = mod->create_function(name, Type::void_type(), {Type::i64(), Type::i64(), Type::ptr()});
    if (!kfn) return nullptr;
    Builder b(*mod);
    b.set_function(kfn);

    BasicBlock* k_entry = ir::new_block(*kfn, "k_entry");
    Value* p_start = ir::new_block_param(*kfn, k_entry, Type::i64());
    Value* p_end = ir::new_block_param(*kfn, k_entry, Type::i64());
    Value* p_ctx = ir::new_block_param(*kfn, k_entry, Type::ptr());
    BasicBlock* k_hdr = ir::new_block(*kfn, "k_hdr");
    BasicBlock* k_iter = ir::new_block(*kfn, "k_iter");
    BasicBlock* k_exit = ir::new_block(*kfn, "k_exit");

    ir::ValueMap vm;
    ir::BlockMap bm;

    // Entry: unpack the context and seed the partial result.
    b.position_at_end(k_entry);
    for (size_t j = 0; j < pli.captured.size(); ++j) {
        Value* v = pli.captured[j];
        vm[v] = b.build_load(v->type(), p_ctx, static_cast<int32_t>(j * 8));
    }
    Value* init_iv = outside_value(b, vm, pli.init_iv);
    std::vector<Value*> inv_values;
    const BranchTarget& ph_bt = pli.preheader->terminator()->branch_target();
    for (size_t i : pli.invariant_param_indices) inv_values.push_back(outside_value(b, vm, ph_bt.args[i]));
    const auto reds = effective_reductions(pli);
    std::vector<Value*> entry_args = {p_start};
    for (const auto& ri : reds) entry_args.push_back(build_identity_for(b, ri.kind, ri.type, false));
    b.build_br(k_hdr, entry_args);

    // Header: idx < end.
    Value* idx = ir::new_block_param(*kfn, k_hdr, Type::i64());
    std::vector<Value*> accs;
    accs.reserve(reds.size());
    for (const auto& ri : reds) accs.push_back(ir::new_block_param(*kfn, k_hdr, ri.type));
    b.position_at_end(k_hdr);
    Value* more = b.build_ult(idx, p_end);
    b.build_br_if(more, k_iter, {}, k_exit, accs);

    // Iteration: iv = init + idx * step, then the header's own work.
    b.position_at_end(k_iter);
    Value* n = pli.iv_type == Type::i32() ? b.build_trunc_i32(idx) : idx;
    if (pli.step != 1) n = b.build_mul(n, build_int_const(b, pli.iv_type, pli.step));
    vm[pli.iv_param] = b.build_add(init_iv, n);
    for (size_t r = 0; r < reds.size(); ++r) vm[reds[r].param] = accs[r];
    for (size_t k = 0; k < pli.invariant_param_indices.size(); ++k) {
        vm[pli.header->param(pli.invariant_param_indices[k])] = inv_values[k];
    }

    // Constants from before the loop are copied into the entry block.
    b.position_before(k_entry->terminator());
    for (BasicBlock* bb : pli.loop->blocks()) {
        for (Instruction* inst : *bb) {
            for_each_use_slot(*inst, [&](Value*& v) {
                if (v && affine::defined_outside(*pli.loop, v) && affine::is_plain_constant(v)) outside_value(b, vm, v);
            });
        }
    }

    // Shells first so every use can be mapped, then the uses.
    Instruction* hdr_term = pli.header->terminator();
    Instruction* latch_term = pli.latch->terminator();
    std::vector<std::pair<const Instruction*, Instruction*>> clones;
    for (Instruction* inst : *pli.header) {
        if (inst == hdr_term) continue;
        Instruction* c = ir::clone_shell(*kfn, *inst, vm);
        k_iter->append_instruction(c);
        clones.emplace_back(inst, c);
    }
    for (BasicBlock* bb : pli.loop->blocks()) {
        if (bb == pli.header) continue;
        BasicBlock* kb = ir::new_block(*kfn, std::string(bb->name()));
        bm[bb] = kb;
        for (Value* p : bb->params()) vm[p] = ir::new_block_param(*kfn, kb, p->type());
    }
    for (BasicBlock* bb : pli.loop->blocks()) {
        if (bb == pli.header) continue;
        for (Instruction* inst : *bb) {
            if (inst == latch_term) continue;
            Instruction* c = ir::clone_shell(*kfn, *inst, vm);
            bm[bb]->append_instruction(c);
            clones.emplace_back(inst, c);
        }
    }
    for (const auto& [src, dst] : clones) ir::clone_uses(*src, *dst, vm, bm);

    // k_iter enters the body the way the header did.
    b.position_at_end(k_iter);
    std::vector<Value*> body_args;
    for (Value* a : hdr_term->true_target().args) body_args.push_back(vm.count(a) ? vm[a] : a);
    b.build_br(bm[pli.body], body_args);

    // The latch goes on to the next index.
    b.position_at_end(bm[pli.latch]);
    Value* next_idx = b.build_add(idx, b.build_iconst_i64(1));
    std::vector<Value*> latch_args = {next_idx};
    for (const auto& ri : reds) {
        Value* red_next = ri.next_val ? ri.next_val : ri.op_inst->result();
        latch_args.push_back(vm.at(red_next));
    }
    b.build_br(k_hdr, latch_args);

    // Exit: hand partial result(s) to the runtime.
    b.position_at_end(k_exit);
    if (reds.size() == 1) {
        const auto& ri = reds[0];
        Value* part = ir::new_block_param(*kfn, k_exit, ri.type);
        if (is_fp_kind(ri.kind)) {
            b.build_call("brass_parallel_reduce_f64", Type::void_type(), {part});
        } else {
            Value* wide = ri.type == Type::i32() ? b.build_sext_i64(part) : part;
            b.build_call("brass_parallel_reduce_i64", Type::void_type(), {wide});
        }
    } else if (reds.size() > 1) {
        std::vector<Value*> parts;
        parts.reserve(reds.size());
        for (const auto& ri : reds) parts.push_back(ir::new_block_param(*kfn, k_exit, ri.type));
        for (size_t r = 0; r < reds.size(); ++r) {
            const auto& ri = reds[r];
            Value* slot = b.build_iconst_i32(static_cast<int32_t>(r));
            if (is_fp_kind(ri.kind)) {
                b.build_call("brass_parallel_reduce_slot_f64", Type::void_type(), {slot, parts[r]});
            } else {
                Value* wide = ri.type == Type::i32() ? b.build_sext_i64(parts[r]) : parts[r];
                b.build_call("brass_parallel_reduce_slot_i64", Type::void_type(), {slot, wide});
            }
        }
    }
    b.build_ret_void();
    kfn->rebuild_cfg_predecessors();
    return kfn;
}

// Iterations of the loop: cmp(init, limit) ? ceil((limit - init) / step) : 0,
// with the difference taken in the induction variable's own width (exact as
// an unsigned value whenever the loop runs at all).
Value* build_trip_count(Builder& b, const ParallelLoopInfo& pli, Value* limit) {
    Value* init = pli.init_iv;
    const bool inclusive = (pli.cmp_opcode == Opcode::sle || pli.cmp_opcode == Opcode::ule);
    const bool is_signed = (pli.cmp_opcode == Opcode::slt || pli.cmp_opcode == Opcode::sle);
    Value* runs = nullptr;
    if (inclusive) {
        runs = is_signed ? b.build_sle(init, limit) : b.build_ule(init, limit);
    } else {
        runs = is_signed ? b.build_slt(init, limit) : b.build_ult(init, limit);
    }
    Value* diff = b.build_sub(limit, init);
    Value* wide = pli.iv_type == Type::i32() ? b.build_zext_i64(diff) : diff;
    Value* trips = wide;
    if (inclusive) {
        if (pli.step != 1) {
            Value* step = b.build_iconst_i64(pli.step);
            trips = b.build_add(b.build_udiv(wide, step), b.build_iconst_i64(1));
        } else {
            trips = b.build_add(wide, b.build_iconst_i64(1));
        }
    } else if (pli.step != 1) {
        Value* step = b.build_iconst_i64(pli.step);
        Value* q = b.build_udiv(wide, step);
        Value* r = b.build_umod(wide, step);
        Value* partial = b.build_ne(r, b.build_iconst_i64(0));
        trips = b.build_select(partial, b.build_add(q, b.build_iconst_i64(1)), q);
    }
    return b.build_select(runs, trips, b.build_iconst_i64(0));
}

uint64_t estimate_iter_work(const ParallelLoopInfo& pli) {
    size_t max_sub_depth = 0;
    if (pli.loop) {
        const size_t base_depth = pli.loop->depth();
        for (const auto& sub : pli.loop->sub_loops()) {
            if (sub && sub->depth() > base_depth) {
                max_sub_depth = std::max(max_sub_depth, sub->depth() - base_depth);
            }
        }
    }
    uint64_t work = std::max<uint64_t>(pli.instruction_count, 1u);
    for (size_t d = 0; d < std::min<size_t>(max_sub_depth, 3u); ++d) work *= 64u;
    return work;
}

bool header_param_used_outside(const Function& fn, const LoopInfo& loop) {
    for (Value* p : loop.header()->params()) {
        if (affine::used_outside(fn, loop, p)) return true;
    }
    return false;
}

Value* preheader_i64(Builder& b, Value* v, bool is_unsigned) {
    if (!v) return b.build_iconst_i64(0);
    int64_t k = 0;
    if (affine::is_int_constant(v, k)) {
        if (is_unsigned && v->type() == Type::i32()) {
            return b.build_iconst_i64(static_cast<int64_t>(static_cast<uint32_t>(k)));
        }
        return b.build_iconst_i64(k);
    }
    if (v->type() == Type::i32()) return is_unsigned ? b.build_zext_i64(v) : b.build_sext_i64(v);
    return v;
}

void require_cond(Builder& b, Value*& ok, Value* cond) {
    int64_t k = 0;
    if (affine::is_int_constant(cond, k) && k != 0) return;
    ok = ok ? b.build_and(ok, cond) : cond;
}

Value* fold_add_i64(Builder& b, Value* x, Value* y) {
    int64_t kx = 0, ky = 0;
    const bool cx = affine::is_int_constant(x, kx);
    const bool cy = affine::is_int_constant(y, ky);
    if (cx && cy) {
        return b.build_iconst_i64(static_cast<int64_t>(static_cast<uint64_t>(kx) + static_cast<uint64_t>(ky)));
    }
    if (cx && kx == 0) return y;
    if (cy && ky == 0) return x;
    return b.build_add(x, y);
}

Value* fold_mul_i64(Builder& b, Value* x, Value* y) {
    int64_t kx = 0, ky = 0;
    const bool cx = affine::is_int_constant(x, kx);
    const bool cy = affine::is_int_constant(y, ky);
    if (cx && cy) {
        return b.build_iconst_i64(static_cast<int64_t>(static_cast<uint64_t>(kx) * static_cast<uint64_t>(ky)));
    }
    if ((cx && kx == 0) || (cy && ky == 0)) return b.build_iconst_i64(0);
    if (cx && kx == 1) return y;
    if (cy && ky == 1) return x;
    return b.build_mul(x, y);
}

void require_cmp_i64(Builder& b, Value*& ok, Opcode op, Value* x, Value* y) {
    int64_t kx = 0, ky = 0;
    if (affine::is_int_constant(x, kx) && affine::is_int_constant(y, ky)) {
        bool holds = false;
        switch (op) {
            case Opcode::sle: holds = kx <= ky; break;
            case Opcode::sge: holds = kx >= ky; break;
            case Opcode::slt: holds = kx < ky; break;
            case Opcode::sgt: holds = kx > ky; break;
            case Opcode::ule: holds = static_cast<uint64_t>(kx) <= static_cast<uint64_t>(ky); break;
            default: break;
        }
        if (!holds) require_cond(b, ok, b.build_iconst_i32(0));
        return;
    }
    Value* c = nullptr;
    switch (op) {
        case Opcode::sle: c = b.build_sle(x, y); break;
        case Opcode::sge: c = b.build_sge(x, y); break;
        case Opcode::slt: c = b.build_slt(x, y); break;
        case Opcode::sgt: c = b.build_sgt(x, y); break;
        case Opcode::ule: c = b.build_ule(x, y); break;
        default: return;
    }
    require_cond(b, ok, c);
}

void require_abs_bound(Builder& b, Value*& ok, Value* v, int64_t bound) {
    int64_t k = 0;
    if (affine::is_int_constant(v, k)) {
        if (k < -bound || k > bound) require_cond(b, ok, b.build_iconst_i32(0));
        return;
    }
    Value* shifted = b.build_add(v, b.build_iconst_i64(bound));
    require_cond(b, ok, b.build_ule(shifted, b.build_iconst_i64(2 * bound)));
}

void require_i32_range(Builder& b, Value*& ok, Value* v, bool zext) {
    const int64_t lo = zext ? 0 : static_cast<int64_t>(INT32_MIN);
    const int64_t hi = static_cast<int64_t>(INT32_MAX);
    int64_t k = 0;
    if (affine::is_int_constant(v, k)) {
        if (k < lo || k > hi) require_cond(b, ok, b.build_iconst_i32(0));
        return;
    }
    require_cond(b, ok, b.build_sge(v, b.build_iconst_i64(lo)));
    require_cond(b, ok, b.build_sle(v, b.build_iconst_i64(hi)));
}

void emit_row_disjoint_guard(Builder& b, const ParallelLoopInfo& pli,
                             const ParallelLoopInfo::RowDisjointGuard& g, Value*& ok) {
    constexpr int64_t kDimBound = int64_t{1} << 27;
    const bool outer_uns = (pli.cmp_opcode == Opcode::ult || pli.cmp_opcode == Opcode::ule);
    const bool outer_inc = (pli.cmp_opcode == Opcode::sle || pli.cmp_opcode == Opcode::ule);
    Value* o_init = preheader_i64(b, pli.init_iv, outer_uns);
    Value* o_lim = preheader_i64(b, pli.limit_val, outer_uns);
    Value* o_last = outer_inc ? o_lim : b.build_sub(o_lim, b.build_iconst_i64(1));
    require_cond(b, ok, b.build_sle(o_init, o_last));

    if (!g.row_stride && g.const_stride == 1 && !g.col_init) {
        if (g.needs_i32_nowrap) {
            require_abs_bound(b, ok, o_init, int64_t{1} << 30);
            require_abs_bound(b, ok, o_last, int64_t{1} << 30);
            Value* lo = g.min_col_off ? b.build_add(o_init, b.build_iconst_i64(g.min_col_off)) : o_init;
            Value* hi = g.max_col_off ? b.build_add(o_last, b.build_iconst_i64(g.max_col_off)) : o_last;
            require_i32_range(b, ok, lo, g.i32_zext);
            require_i32_range(b, ok, hi, g.i32_zext);
        }
        return;
    }

    Value* stride = g.row_stride ? preheader_i64(b, g.row_stride, false) : b.build_iconst_i64(g.const_stride);
    require_cmp_i64(b, ok, Opcode::sgt, stride, b.build_iconst_i64(0));
    require_cmp_i64(b, ok, Opcode::sle, stride, b.build_iconst_i64(kDimBound));

    Value* c_lo = nullptr;
    Value* c_hi = nullptr;
    if (g.col_init) {
        Value* ci = preheader_i64(b, g.col_init, g.col_unsigned);
        Value* cl = preheader_i64(b, g.col_limit, g.col_unsigned);
        Value* clast = g.col_inclusive ? cl : b.build_sub(cl, b.build_iconst_i64(1));
        require_cmp_i64(b, ok, Opcode::sle, ci, clast);
        require_abs_bound(b, ok, ci, kDimBound);
        require_abs_bound(b, ok, clast, kDimBound);
        c_lo = g.min_col_off ? fold_add_i64(b, ci, b.build_iconst_i64(g.min_col_off)) : ci;
        c_hi = g.max_col_off ? fold_add_i64(b, clast, b.build_iconst_i64(g.max_col_off)) : clast;
    } else {
        c_lo = b.build_iconst_i64(g.min_col_off);
        c_hi = b.build_iconst_i64(g.max_col_off);
    }

    Value* step_stride = pli.step == 1 ? stride : fold_mul_i64(b, stride, b.build_iconst_i64(pli.step));
    require_cmp_i64(b, ok, Opcode::sge, c_lo, b.build_iconst_i64(0));
    require_cmp_i64(b, ok, Opcode::slt, c_hi, step_stride);

    if (g.needs_i32_nowrap) {
        require_abs_bound(b, ok, o_init, kDimBound);
        require_abs_bound(b, ok, o_last, kDimBound);
        Value* r0 = fold_mul_i64(b, o_init, stride);
        Value* r1 = fold_mul_i64(b, o_last, stride);
        require_i32_range(b, ok, r0, g.i32_zext);
        require_i32_range(b, ok, r1, g.i32_zext);
        Value* lo_idx = fold_add_i64(b, r0, c_lo);
        Value* hi_idx = fold_add_i64(b, r1, c_hi);
        require_i32_range(b, ok, lo_idx, g.i32_zext);
        require_i32_range(b, ok, hi_idx, g.i32_zext);
        if (g.i32_factor > 1) {
            Value* f = b.build_iconst_i64(g.i32_factor);
            require_i32_range(b, ok, fold_mul_i64(b, lo_idx, f), g.i32_zext);
            require_i32_range(b, ok, fold_add_i64(b, fold_mul_i64(b, hi_idx, f), b.build_iconst_i64(g.i32_factor - 1)),
                              g.i32_zext);
        }
    }
}

std::pair<Value*, Value*> emit_buffer_range(Builder& b, const ParallelLoopInfo::BufferRange& br, Value*& ok) {
    constexpr int64_t kDimBound = int64_t{1} << 27;
    if (br.is_invariant) {
        Value* s = b.build_add(br.base, b.build_iconst_i64(br.min_byte_off));
        Value* e = b.build_add(br.base, b.build_iconst_i64(br.max_byte_off + br.max_elem_size));
        require_cond(b, ok, b.build_ule(s, e));
        return {s, e};
    }

    Value* r_init = preheader_i64(b, br.row_init, br.row_unsigned);
    Value* r_lim = preheader_i64(b, br.row_limit, br.row_unsigned);
    Value* r_last = br.row_inclusive ? r_lim : b.build_sub(r_lim, b.build_iconst_i64(1));
    require_cmp_i64(b, ok, Opcode::sle, r_init, r_last);
    Value* r_lo = br.min_row_off ? fold_add_i64(b, r_init, b.build_iconst_i64(br.min_row_off)) : r_init;
    Value* r_hi = br.max_row_off ? fold_add_i64(b, r_last, b.build_iconst_i64(br.max_row_off)) : r_last;

    const bool has_stride = (br.row_stride != nullptr || br.const_stride != 1);
    const int64_t rbound = has_stride ? kDimBound : (int64_t{1} << 30);
    require_abs_bound(b, ok, r_lo, rbound);
    require_abs_bound(b, ok, r_hi, rbound);

    Value* row_lo_mul = r_lo;
    Value* row_hi_mul = r_hi;
    if (has_stride) {
        Value* stride = br.row_stride ? preheader_i64(b, br.row_stride, false) : b.build_iconst_i64(br.const_stride);
        require_cmp_i64(b, ok, Opcode::sge, stride, b.build_iconst_i64(0));
        require_cmp_i64(b, ok, Opcode::sle, stride, b.build_iconst_i64(kDimBound));
        row_lo_mul = fold_mul_i64(b, r_lo, stride);
        row_hi_mul = fold_mul_i64(b, r_hi, stride);
    }

    Value* c_lo = nullptr;
    Value* c_hi = nullptr;
    if (br.col_init) {
        Value* ci = preheader_i64(b, br.col_init, br.col_unsigned);
        Value* cl = preheader_i64(b, br.col_limit, br.col_unsigned);
        Value* clast = br.col_inclusive ? cl : b.build_sub(cl, b.build_iconst_i64(1));
        require_cmp_i64(b, ok, Opcode::sle, ci, clast);
        require_abs_bound(b, ok, ci, kDimBound);
        require_abs_bound(b, ok, clast, kDimBound);
        c_lo = br.min_col_off ? fold_add_i64(b, ci, b.build_iconst_i64(br.min_col_off)) : ci;
        c_hi = br.max_col_off ? fold_add_i64(b, clast, b.build_iconst_i64(br.max_col_off)) : clast;
    } else {
        c_lo = b.build_iconst_i64(br.min_col_off);
        c_hi = b.build_iconst_i64(br.max_col_off);
    }

    Value* lo_elem = fold_add_i64(b, row_lo_mul, c_lo);
    Value* hi_elem = fold_add_i64(b, row_hi_mul, c_hi);
    if (br.needs_i32_nowrap) {
        require_i32_range(b, ok, row_lo_mul, br.i32_zext);
        require_i32_range(b, ok, row_hi_mul, br.i32_zext);
        require_i32_range(b, ok, lo_elem, br.i32_zext);
        require_i32_range(b, ok, hi_elem, br.i32_zext);
        if (br.i32_factor > 1) {
            Value* f = b.build_iconst_i64(br.i32_factor);
            require_i32_range(b, ok, fold_mul_i64(b, lo_elem, f), br.i32_zext);
            require_i32_range(b, ok, fold_add_i64(b, fold_mul_i64(b, hi_elem, f), b.build_iconst_i64(br.i32_factor - 1)),
                              br.i32_zext);
        }
    }

    Value* lo_scaled = br.scale == 1 ? lo_elem : fold_mul_i64(b, lo_elem, b.build_iconst_i64(br.scale));
    Value* hi_scaled = br.scale == 1 ? hi_elem : fold_mul_i64(b, hi_elem, b.build_iconst_i64(br.scale));
    Value* lo_bytes = br.min_byte_off ? fold_add_i64(b, lo_scaled, b.build_iconst_i64(br.min_byte_off)) : lo_scaled;
    Value* hi_bytes = fold_add_i64(b, hi_scaled, b.build_iconst_i64(br.max_byte_off + br.max_elem_size));
    Value* start = fold_add_i64(b, br.base, lo_bytes);
    Value* end = fold_add_i64(b, br.base, hi_bytes);
    require_cond(b, ok, b.build_ule(start, end));
    return {start, end};
}

bool transform_parallel_loop(Function& fn, ParallelLoopInfo& pli, const ParallelLoopOptions& options) {
    const uint64_t est_work = estimate_iter_work(pli);
    uint64_t min_par_trips = (options.parallel_threshold + est_work - 1) / est_work;
    if (options.parallel_threshold >= 1000) {
        // Avoid waking worker threads for tiny outer trip counts (e.g. 4x4 matrices).
        min_par_trips = std::max<uint64_t>(min_par_trips, 16u);
    }
    if (pli.has_const_trip_count) {
        const uint64_t work_units = pli.const_trip_count * est_work;
        if (work_units < options.parallel_threshold || pli.const_trip_count < min_par_trips) {
            if (options.stats) options.stats->loops_rejected_cost++;
            return false;
        }
    }

    Module* mod = fn.parent();
    if (!mod) return false;
    const std::string kernel_name = std::string(fn.name()) + "_par_k_" + std::to_string(pli.header->id());
    if (mod->get_function(kernel_name)) return false;
    if (!outline_kernel(fn, pli, kernel_name)) return false;

    const bool use_trip_guard =
        !pli.has_const_trip_count && min_par_trips > 1 && !header_param_used_outside(fn, *pli.loop);
    const bool has_mem_guards = !pli.row_guards.empty() || !pli.alias_guards.empty();
    const bool keep_seq_fallback = pli.needs_wrap_guard || use_trip_guard || has_mem_guards;

    Instruction* ph_term = pli.preheader->terminator();
    const BranchTarget ph_bt = ph_term->branch_target();
    Builder b(*mod);
    b.set_function(&fn);

    // Stack-allocate context (and reduction slots) in entry_block so repeated
    // dispatches inside an outer loop reuse fixed stack space with zero heap allocs.
    const auto reds = effective_reductions(pli);
    BasicBlock* entry = fn.entry_block();
    b.position_before(entry->terminator());
    const size_t slots = pli.captured.empty() ? 1 : pli.captured.size();
    Value* ctx = b.build_alloca(static_cast<uint32_t>(slots * 8), 8);
    Value* red = !reds.empty() ? b.build_alloca(static_cast<uint32_t>(reds.size() * 8), 8) : nullptr;
    Value* kinds_buf = reds.size() > 1 ? b.build_alloca(static_cast<uint32_t>(reds.size() * 4), 4) : nullptr;

    b.position_before(ph_term);
    Value* limit = affine::defined_outside(*pli.loop, pli.limit_val) ? pli.limit_val : rematerialize(b, pli.limit_val);
    Value* trips = build_trip_count(b, pli, limit);
    if (keep_seq_fallback) {
        // Keep the original sequential loop for wrapping limits, small dynamic
        // trip counts, or failing row-disjoint/alias guards; mark it so it is
        // not parallelized again.
        BasicBlock* dispatch = ir::new_block(fn, std::string(pli.header->name()) + "_par_dispatch");
        Value* ok = nullptr;
        if (pli.needs_wrap_guard) {
            Value* max = build_int_const(b, pli.iv_type, pli.wrap_free_limit_max);
            const bool is_signed = (pli.cmp_opcode == Opcode::slt || pli.cmp_opcode == Opcode::sle);
            ok = is_signed ? b.build_sle(limit, max) : b.build_ule(limit, max);
        }
        if (use_trip_guard) {
            Value* enough = b.build_uge(trips, b.build_iconst_i64(static_cast<int64_t>(min_par_trips)));
            require_cond(b, ok, enough);
        }
        for (const auto& rg : pli.row_guards) {
            emit_row_disjoint_guard(b, pli, rg, ok);
        }
        for (const auto& ag : pli.alias_guards) {
            auto [sa, ea] = emit_buffer_range(b, ag.a, ok);
            auto [sb, eb] = emit_buffer_range(b, ag.b, ok);
            Value* disjoint = b.build_or(b.build_ule(ea, sb), b.build_ule(eb, sa));
            require_cond(b, ok, disjoint);
        }
        if (!ok) ok = b.build_iconst_i32(1);
        b.build_br_if(ok, dispatch, {}, pli.header, ph_bt.args);
        pli.preheader->remove_instruction(ph_term);
        pli.header->set_name(mod->string_pool().intern(std::string(pli.header->name()) + "_par_seq"));
        b.position_at_end(dispatch);
    }

    for (size_t j = 0; j < pli.captured.size(); ++j) {
        Value* v = pli.captured[j];
        b.build_store(v->type(), ctx, static_cast<int32_t>(j * 8), v);
    }
    Value* kernel = b.build_func_addr(kernel_name);
    // A kernel holds the addresses it was given for as long as it runs: it is
    // arithmetic and plain memory accesses (body_instruction_ok) and is not
    // polled (interrupt_poll.cpp), so no object moves during the call, and what
    // follows the loop may go on with the addresses made before it.
    mod->add_symbol_role("brass_parallel_for", SymbolRole::NoCollect);
    mod->add_symbol_role("brass_parallel_for_multi", SymbolRole::NoCollect);
    if (reds.size() <= 1) {
        if (reds.size() == 1) {
            Value* id = build_identity_for(b, reds[0].kind, reds[0].type, true);
            b.build_store(id->type(), red, 0, id);
        }
        Value* kind = b.build_iconst_i32(static_cast<int32_t>(reds.empty() ? ReductionKind::None : reds[0].kind));
        b.build_call("brass_parallel_for", Type::void_type(),
                     {trips, b.build_iconst_i64(0), kernel, ctx, kind, red ? red : b.build_iconst_i64(0)});
    } else {
        for (size_t r = 0; r < reds.size(); ++r) {
            Value* id = build_identity_for(b, reds[r].kind, reds[r].type, true);
            b.build_store(id->type(), red, static_cast<int32_t>(r * 8), id);
            b.build_store(Type::i32(), kinds_buf, static_cast<int32_t>(r * 4),
                          b.build_iconst_i32(static_cast<int32_t>(reds[r].kind)));
        }
        Value* nreds = b.build_iconst_i32(static_cast<int32_t>(reds.size()));
        b.build_call("brass_parallel_for_multi", Type::void_type(),
                     {trips, b.build_iconst_i64(0), kernel, ctx, nreds, kinds_buf, red});
    }

    // Values of the header parameters once the loop is done.
    ir::ValueMap final_values;
    Value* tn = pli.iv_type == Type::i32() ? b.build_trunc_i32(trips) : trips;
    if (pli.step != 1) tn = b.build_mul(tn, build_int_const(b, pli.iv_type, pli.step));
    final_values[pli.iv_param] = b.build_add(pli.init_iv, tn);
    if (!reds.empty()) {
        Value* ran = b.build_ne(trips, b.build_iconst_i64(0));
        for (size_t r = 0; r < reds.size(); ++r) {
            const auto& ri = reds[r];
            const bool fp = is_fp_kind(ri.kind);
            Value* part = b.build_load(fp ? Type::f64() : Type::i64(), red, static_cast<int32_t>(r * 8));
            if (ri.type == Type::i32()) part = b.build_trunc_i32(part);
            Value* init = ri.init_val;
            Value* combined = build_combine(b, ri.kind, init, part);
            final_values[ri.param] = b.build_select(ran, combined, init);
        }
    }
    for (size_t i : pli.invariant_param_indices) final_values[pli.header->param(i)] = ph_bt.args[i];

    // The preheader now continues straight to the exit.
    const BranchTarget& exit_bt = pli.header->terminator()->false_target();
    BranchTarget to_exit;
    to_exit.block = pli.exit_bb;
    for (Value* a : exit_bt.args) {
        auto it = final_values.find(a);
        to_exit.args.push_back(it != final_values.end() ? it->second : a);
    }
    if (keep_seq_fallback) {
        b.build_br(to_exit.block, to_exit.args);
        fn.rebuild_cfg_predecessors();
        if (options.stats) options.stats->parallel_loops_transformed++;
        return true;
    }
    ph_term->set_branch_target(to_exit);

    // Code after the loop that read a header parameter directly reads its
    // final value (the preheader dominates everything the header did).
    for (BasicBlock* bb : fn.blocks()) {
        if (!bb || pli.loop->contains(bb)) continue;
        for (Instruction* inst : *bb) {
            for_each_use_slot(*inst, [&](Value*& v) {
                auto it = final_values.find(v);
                if (it != final_values.end()) v = it->second;
            });
        }
    }

    const std::vector<BasicBlock*> dead = pli.loop->blocks();
    for (BasicBlock* bb : dead) fn.remove_block(bb);
    fn.rebuild_cfg_predecessors();
    if (options.stats) options.stats->parallel_loops_transformed++;
    return true;
}

} // namespace

bool auto_parallelize_function(
    Function& fn,
    const DominatorTree& dom,
    const ParallelLoopOptions& options
) {
    if (fn.name().find("_par_k_") != std::string_view::npos) return false;
    fn.rebuild_cfg_predecessors();
    LoopAnalysis loop_analysis(fn, dom);
    // Outermost loops first: parallelizing an outer loop amortizes dispatch
    // overhead across the entire nest and leaves inner loops free for SIMD
    // vectorization and unrolling inside the outlined kernel.
    std::vector<LoopInfo*> ordered = loop_analysis.post_order_loops();
    std::stable_sort(ordered.begin(), ordered.end(), [](const LoopInfo* a, const LoopInfo* b) {
        return (a ? a->depth() : 0u) < (b ? b->depth() : 0u);
    });
    for (LoopInfo* loop : ordered) {
        if (!loop) continue;
        if (options.stats) options.stats->loops_analyzed++;

        ParallelLoopInfo pli;
        if (analyze_parallel_loop(fn, *loop, dom, pli, options) && pli.is_parallelizable() &&
            transform_parallel_loop(fn, pli, options)) {
            return true; // The CFG changed; the caller re-analyzes.
        }
    }
    return false;
}

} // namespace brass
