#include "loop_vectorize_analysis.hpp"
#include <brass/mir/alias_analysis.hpp>
#include <brass/mir/opcodes.hpp>
#include <algorithm>
#include <unordered_map>

namespace brass {

namespace {

static bool get_const_int(const Value* val, int64_t& out_val) {
    if (!val || !val->is_instruction()) return false;
    const Instruction* def = val->defining_instruction();
    if (!def) return false;
    if (def->opcode() == Opcode::iconst_i32) {
        out_val = static_cast<int64_t>(def->imm_i32());
        return true;
    }
    if (def->opcode() == Opcode::iconst_i64) {
        out_val = def->imm_i64();
        return true;
    }
    return false;
}

static Type vec_type_for_lane(Type elem, uint32_t w) {
    if (elem == Type::f32()) return (w == 8) ? Type::f32x8() : (w == 4) ? Type::f32x4() : Type::void_type();
    if (elem == Type::i32()) return (w == 8) ? Type::i32x8() : (w == 4) ? Type::i32x4() : Type::void_type();
    if (elem == Type::f64()) return (w == 4) ? Type::f64x4() : (w == 2) ? Type::f64x2() : Type::void_type();
    if (elem == Type::i64()) return (w == 4) ? Type::i64x4() : (w == 2) ? Type::i64x2() : Type::void_type();
    return Type::void_type();
}

static bool is_supported_loop_arithmetic(Opcode op) {
    switch (op) {
        case Opcode::add:
        case Opcode::sub:
        case Opcode::mul:
        case Opcode::fma_f32:
        case Opcode::fma_f64:
        case Opcode::sdiv:
        case Opcode::udiv:
        case Opcode::neg:
        case Opcode::vmin:
        case Opcode::vmax:
        case Opcode::vsqrt:
        case Opcode::fmin_f32:
        case Opcode::fmin_f64:
        case Opcode::fmax_f32:
        case Opcode::fmax_f64:
        case Opcode::floor_f32:
        case Opcode::floor_f64:
        case Opcode::ceil_f32:
        case Opcode::ceil_f64:
        case Opcode::round_f32:
        case Opcode::round_f64:
        case Opcode::sqrt_f32:
        case Opcode::sqrt_f64:
        case Opcode::fabs_f32:
        case Opcode::fabs_f64:
        case Opcode::fpext_f64_f32:
        case Opcode::fptrunc_f32_f64:
        case Opcode::fptosi_i32_f32:
        case Opcode::sitofp_f32_i32:
        case Opcode::bitcast_f32_i32:
        case Opcode::bitcast_i32_f32:
        case Opcode::bitcast_f64_i64:
        case Opcode::bitcast_i64_f64:
        case Opcode::shl:
        case Opcode::lshr:
        case Opcode::ashr:
        case Opcode::and_:
        case Opcode::or_:
        case Opcode::xor_:
        case Opcode::not_:
        case Opcode::select:
            return true;
        default:
            return false;
    }
}

// Whether `op` on `elem` lanes has a vector lowering: x64 has no integer
// vector division and no 64-bit lane multiply below AVX-512, and lowers
// vector negate and not only at 128 bits. `round_*` is ties-away while `vround`
// is ties-to-even, and `fmin_*`/`fmax_*` may handle signed-zero/NaN differently,
// so both require `allow_fp`.
bool vector_op_lowerable(Opcode op, Type elem, Type vec, bool allow_fp, const Instruction* inst) {
    switch (op) {
        case Opcode::add:
        case Opcode::sub:
        case Opcode::and_:
        case Opcode::or_:
        case Opcode::xor_:
        case Opcode::bitcast_f32_i32:
        case Opcode::bitcast_i32_f32:
        case Opcode::bitcast_f64_i64:
        case Opcode::bitcast_i64_f64:
            return true;
        case Opcode::mul:
            return elem != Type::i64();
        case Opcode::fma_f32:
        case Opcode::fma_f64:
        case Opcode::sdiv:
        case Opcode::udiv:
        case Opcode::floor_f32:
        case Opcode::floor_f64:
        case Opcode::ceil_f32:
        case Opcode::ceil_f64:
        case Opcode::sqrt_f32:
        case Opcode::sqrt_f64:
        case Opcode::fabs_f32:
        case Opcode::fabs_f64:
        case Opcode::fpext_f64_f32:
        case Opcode::fptrunc_f32_f64:
            return elem.is_float();
        case Opcode::fmin_f32:
        case Opcode::fmin_f64:
        case Opcode::fmax_f32:
        case Opcode::fmax_f64:
        case Opcode::round_f32:
        case Opcode::round_f64:
            return elem.is_float() && allow_fp;
        case Opcode::fptosi_i32_f32:
            return elem == Type::i32();
        case Opcode::sitofp_f32_i32:
            return elem == Type::f32();
        case Opcode::shl:
        case Opcode::lshr:
        case Opcode::ashr: {
            int64_t shift_amt = 0;
            return elem.is_integer() && inst != nullptr && inst->operand_count() == 2 &&
                   get_const_int(inst->operand(1), shift_amt) &&
                   shift_amt >= 0 && shift_amt < static_cast<int64_t>(elem.size_in_bytes() * 8);
        }
        case Opcode::neg:
            return true;
        case Opcode::not_:
            return !vec.is_v256();
        default:
            return false;
    }
}

// Opcodes the body transform emits a vector instruction for.
bool transform_vectorizes(Opcode op) {
    switch (op) {
        case Opcode::add: case Opcode::sub: case Opcode::mul: case Opcode::fma_f32: case Opcode::fma_f64:
        case Opcode::sdiv: case Opcode::udiv:
        case Opcode::neg: case Opcode::and_: case Opcode::or_: case Opcode::xor_: case Opcode::not_:
        case Opcode::fmin_f32: case Opcode::fmin_f64: case Opcode::fmax_f32: case Opcode::fmax_f64:
        case Opcode::floor_f32: case Opcode::floor_f64: case Opcode::ceil_f32: case Opcode::ceil_f64:
        case Opcode::round_f32: case Opcode::round_f64:
        case Opcode::sqrt_f32: case Opcode::sqrt_f64: case Opcode::fabs_f32: case Opcode::fabs_f64:
        case Opcode::fpext_f64_f32: case Opcode::fptrunc_f32_f64:
        case Opcode::fptosi_i32_f32: case Opcode::sitofp_f32_i32:
        case Opcode::bitcast_f32_i32: case Opcode::bitcast_i32_f32:
        case Opcode::bitcast_f64_i64: case Opcode::bitcast_i64_f64:
        case Opcode::shl: case Opcode::lshr: case Opcode::ashr:
            return true;
        default:
            return false;
    }
}

// Replays vectorize_loop's body transform without building anything. Every
// value a vector instruction consumes must be one the transform produces in
// the vector body, or be defined outside the loop (it is then broadcast). A
// value read straight from the scalar body would not dominate the vector
// body, and a store or reduction whose value cannot be formed would be
// dropped. The induction variable and the accumulator have no per-lane
// form, so no vector instruction may consume them.
bool transform_is_closed(const LoopInfo& loop,const VectorizableLoopInfo& vli, const Instruction* cmp_inst,
                         const Instruction* step_inst, const Value* next_iv) {
    const BasicBlock* header = vli.header;
    const BasicBlock* body = vli.body;
    // The vector header rebuilds only the exit compare; anything else in the
    // header must be droppable (pure and non-trapping). Its results are loop
    // values, which `usable` refuses below.
    if (header != body) {
        for (const Instruction* inst = header->head(); inst != nullptr; inst = inst->next()) {
            if (inst->is_terminator() || inst == cmp_inst) continue;
            switch (inst->opcode()) {
                case Opcode::iconst_i32: case Opcode::iconst_i64: case Opcode::fconst_f64:
                case Opcode::add: case Opcode::sub: case Opcode::mul: case Opcode::neg:
                case Opcode::and_: case Opcode::or_: case Opcode::xor_: case Opcode::not_:
                case Opcode::select:
                    break;
                default:
                    if (!is_comparison(inst->opcode())) return false;
            }
        }
    }
    if (step_inst && step_inst->parent() != body) return false;
    if (vli.has_reduction && vli.reduction_update_inst->parent() != body) return false;
    for (const VectorizableMemOp& m : vli.mem_ops) {
        if (m.elem_type != vli.elem_type && !(vli.f32_through_f64 && m.elem_type == Type::f32())) return false;
    }

    const Value* iv = header->param(vli.primary_iv_index);
    const Value* acc = vli.has_reduction ? header->param(vli.reduction_param_index) : nullptr;
    const Value* acc_next = vli.has_reduction ? vli.reduction_update_inst->result() : nullptr;

    // A comparison -> the size of the lanes it speaks of.
    std::unordered_map<const Value*, size_t> masks;
    // Value -> type of its counterpart in the vector body.
    std::unordered_map<const Value*, Type> mapped;
    for (size_t i = 0; i < header->param_count(); ++i) {
        const Value* p = header->param(i);
        if (p != iv && p != acc) mapped.emplace(p, p->type());
    }
    auto usable_as = [&](const Value* op, Type want_elem) {
        if (!op || op == iv || op == acc || op == acc_next || op->type() != want_elem) return false;
        Type want_vec = vec_type_for_lane(want_elem, vli.vector_width);
        if (!want_vec.is_vector()) return false;
        auto it = mapped.find(op);
        if (it == mapped.end()) {
            return loop.is_loop_invariant(op);
        }
        return it->second == want_vec || it->second == want_elem;
    };
    auto usable = [&](const Value* op) {
        return usable_as(op, vli.elem_type);
    };

    for (const Instruction* inst = body->head(); inst != nullptr; inst = inst->next()) {
        if (inst->is_terminator()) break;
        if (inst == step_inst || (next_iv && inst->result() == next_iv)) continue;
        const Opcode op = inst->opcode();
        if ((op == Opcode::sext_i64 || op == Opcode::zext_i64) && inst->operand(0) == iv) {
            continue;
        }
        if (vli.index_only_insts.count(inst)) {
            continue;
        }
        if (op == Opcode::iconst_i32 || op == Opcode::iconst_i64 || op == Opcode::fconst_f64) {
            mapped.emplace(inst->result(), inst->type());
            continue;
        }
        if (vli.has_reduction && inst == vli.reduction_update_inst) {
            if (op == Opcode::fma_f32 || op == Opcode::fma_f64) {
                if (!usable(inst->operand(0)) || !usable(inst->operand(1))) return false;
            } else {
                const Value* val_op = inst->operand(0) == acc ? inst->operand(1) : inst->operand(0);
                if (!usable(val_op)) return false;
            }
            mapped.emplace(inst->result(), vli.vec_type);
            continue;
        }
        if (op == Opcode::load_indexed) {
            mapped.emplace(inst->result(), vec_type_for_lane(inst->memory_type(), vli.vector_width));
            continue;
        }
        if (op == Opcode::store_indexed) {
            if (!usable_as(inst->operand(2), inst->memory_type())) return false;
            continue;
        }
        if (is_comparison(op)) {
            const Type t = inst->operand(0)->type();
            if (has_lanes(vli, t) && lane_compare(op, t) != op && usable_as(inst->operand(0), t) && usable_as(inst->operand(1), t)) {
                masks.emplace(inst->result(), t.size_in_bytes());
            }
            continue;
        }
        if (op == Opcode::select) {
            const auto m = masks.find(inst->operand(0));
            const Type t = inst->type();
            if (m != masks.end() && m->second == t.size_in_bytes() && has_lanes(vli, t) && usable_as(inst->operand(1), t) &&
                usable_as(inst->operand(2), t)) {
                mapped.emplace(inst->result(), vec_type_for_lane(t, vli.vector_width));
            }
            continue;
        }
        // Anything else stays scalar and unmapped unless it is lane-width
        // compatible arithmetic with usable operands.
        if (!inst->produces_value() ||
            !has_lanes(vli, inst->type()) ||
            !transform_vectorizes(op)) {
            continue;
        }
        Type out_vec = vec_type_for_lane(inst->type(), vli.vector_width);
        if (!out_vec.is_vector()) continue;
        bool ok = true;
        for (size_t i = 0; i < inst->operand_count(); ++i) {
            const Value* opnd = inst->operand(i);
            if (!opnd || !has_lanes(vli, opnd->type()) ||
                !usable_as(opnd, opnd->type())) {
                ok = false;
                break;
            }
        }
        if (ok) mapped.emplace(inst->result(), out_vec);
    }
    return true;
}

} // namespace

Opcode lane_compare(Opcode op, Type t) {
    if (!t.is_float() && t != Type::i32() && t != Type::i64()) return op;
    switch (op) {
        case Opcode::eq: return Opcode::vcmp_eq;
        case Opcode::ne: return Opcode::vcmp_ne;
        case Opcode::slt: return Opcode::vcmp_lt;
        case Opcode::sle: return Opcode::vcmp_le;
        case Opcode::sgt: return Opcode::vcmp_gt;
        case Opcode::sge: return Opcode::vcmp_ge;
        default: return op;
    }
}

bool analyze_vectorizable_loop(
    Function& fn,
    LoopInfo& loop,
    const DominatorTree& dom,
    VectorizableLoopInfo& vli,
    const LoopVectorizeOptions& options
) {
    (void)dom;
    BasicBlock* header = loop.header();
    if (!header || loop.latches().size() != 1) return false;

    // Do not re-vectorize already vectorized or unrolled loops
    if (header->name().find("_vec_hdr") != std::string_view::npos ||
        header->name().find("_rem_hdr") != std::string_view::npos ||
        header->name().find("_unroll_hdr") != std::string_view::npos) {
        return false;
    }

    BasicBlock* latch = loop.latches()[0];
    if (!latch) return false;

    BasicBlock* preheader = loop.preheader();
    if (!preheader) preheader = LoopAnalysis::ensure_preheader(fn, loop);
    if (!preheader) return false;

    Instruction* ph_term = preheader->terminator();
    Instruction* latch_term = latch->terminator();
    Instruction* hdr_term = header->terminator();
    if (!ph_term || !latch_term || !hdr_term) return false;

    // Check preheader branch target
    BranchTarget* ph_bt = nullptr;
    if (ph_term->opcode() == Opcode::br && ph_term->branch_target().block == header) {
        ph_bt = &ph_term->branch_target();
    } else if (ph_term->opcode() == Opcode::br_if) {
        if (ph_term->true_target().block == header) ph_bt = &ph_term->true_target();
        else if (ph_term->false_target().block == header) ph_bt = &ph_term->false_target();
    }
    if (!ph_bt || ph_bt->args.size() != header->param_count()) return false;

    // Check latch branch target
    BranchTarget* latch_bt = nullptr;
    if (latch_term->opcode() == Opcode::br && latch_term->branch_target().block == header) {
        latch_bt = &latch_term->branch_target();
    }
    if (!latch_bt || latch_bt->args.size() != header->param_count()) return false;

    // Header terminator must be br_if
    if (hdr_term->opcode() != Opcode::br_if) return false;

    Value* cond_val = hdr_term->operand(0);
    if (!cond_val || !cond_val->is_instruction()) return false;
    Instruction* cmp_inst = cond_val->defining_instruction();
    if (!cmp_inst || !is_comparison(cmp_inst->opcode()) || cmp_inst->parent() != header) return false;

    BasicBlock* body_bb = nullptr;
    BasicBlock* exit_bb = nullptr;
    bool exit_on_false = true;

    if (loop.contains(hdr_term->true_target().block) && !loop.contains(hdr_term->false_target().block)) {
        body_bb = hdr_term->true_target().block;
        exit_bb = hdr_term->false_target().block;
        exit_on_false = true;
    } else if (!loop.contains(hdr_term->true_target().block) && loop.contains(hdr_term->false_target().block)) {
        body_bb = hdr_term->false_target().block;
        exit_bb = hdr_term->true_target().block;
        exit_on_false = false;
    } else {
        return false;
    }

    if (!body_bb || !exit_bb) return false;
    if (loop.blocks().size() > 2) return false; // Single body block + header (or header==body)

    // Check cmp opcode
    Opcode cmp_op = cmp_inst->opcode();
    if (cmp_op != Opcode::slt && cmp_op != Opcode::ult &&
        cmp_op != Opcode::sle && cmp_op != Opcode::ule) {
        return false;
    }

    Value* cmp_lhs = cmp_inst->operand(0);
    Value* cmp_rhs = cmp_inst->operand(1);

    // Identify Primary IV
    bool found_primary_iv = false;
    size_t primary_iv_idx = 0;
    Value* limit_val = nullptr;
    Instruction* primary_iv_step_inst = nullptr;

    for (size_t i = 0; i < header->param_count(); ++i) {
        Value* param = header->param(i);
        if (param == cmp_lhs && loop.is_loop_invariant(cmp_rhs)) {
            Value* latch_next = latch_bt->args[i];
            if (latch_next && latch_next->is_instruction()) {
                Instruction* def = latch_next->defining_instruction();
                if (def && def->opcode() == Opcode::add) {
                    Value* step = (def->operand(0) == param) ? def->operand(1) : ((def->operand(1) == param) ? def->operand(0) : nullptr);
                    int64_t step_c = 0;
                    if (step && get_const_int(step, step_c) && step_c == 1) {
                        found_primary_iv = true;
                        primary_iv_idx = i;
                        limit_val = cmp_rhs;
                        primary_iv_step_inst = def;
                        break;
                    }
                }
            }
        }
    }

    if (!found_primary_iv || !limit_val) return false;

    Value* primary_iv_param = header->param(primary_iv_idx);
    vli.primary_iv_index = primary_iv_idx;
    vli.iv_type = primary_iv_param->type();
    vli.init_iv = ph_bt->args[primary_iv_idx];
    vli.limit_val = limit_val;
    vli.cmp_opcode = cmp_op;
    vli.header = header;
    vli.body = body_bb;
    vli.latch = latch;
    vli.preheader = preheader;
    vli.exit_bb = exit_bb;
    vli.exit_on_false = exit_on_false;

    // Check for reductions in header parameters
    bool allow_fp = options.allow_fp_reassociation || fn.allow_fp_reassociation() ||
                    (fn.parent() && fn.parent()->allow_fp_reassociation());

    bool found_reduction = false;
    for (size_t i = 0; i < header->param_count(); ++i) {
        if (i == primary_iv_idx) continue;
        Value* param = header->param(i);
        Value* latch_next = latch_bt->args[i];
        if (latch_next == param) {
            // Invariant parameter
            continue;
        }

        if (latch_next && latch_next->is_instruction()) {
            Instruction* def = latch_next->defining_instruction();
            if (def && loop.contains(def->parent())) {
                bool is_add_red = (def->opcode() == Opcode::add &&
                                   (def->operand(0) == param || def->operand(1) == param));
                bool is_fma_red = ((def->opcode() == Opcode::fma_f32 || def->opcode() == Opcode::fma_f64) &&
                                   def->operand(2) == param &&
                                   def->operand(0) != param && def->operand(1) != param);
                if (is_add_red || is_fma_red) {
                    Type t = param->type();
                    if (t.is_float() && !allow_fp) {
                        return false; // FP reduction refused without opt-in FP reassociation
                    }
                    if (found_reduction) {
                        return false; // Multiple reductions not supported currently
                    }
                    found_reduction = true;
                    vli.has_reduction = true;
                    vli.reduction_param_index = i;
                    vli.reduction_type = t;
                    vli.reduction_update_inst = def;
                    vli.reduction_init_val = ph_bt->args[i];
                    continue;
                }
            }
        }
        return false; // Unknown non-invariant parameter
    }

    // Inspect instructions in loop body
    std::vector<VectorizableMemOp> mem_ops;
    std::unordered_set<const Instruction*> index_only_insts;
    Type determined_elem_type = Type::void_type();
    bool mixed_floats = false;

    // Match an index of the form `iv`, `sext/zext(iv)`, or `sext/zext(iv + sum(±inv) + c)`
    // where each step inside the loop is an `add`/`sub` combining a single chain from
    // `primary_iv_param` with a loop-invariant operand.
    auto match_affine_index = [&](Value* idx, VectorizableMemOp& mop,
                                  std::vector<const Instruction*>& chain_insts) -> bool {
        if (!idx) return false;
        Value* cur = idx;
        if (cur->is_instruction()) {
            Instruction* d = cur->defining_instruction();
            if (d && (d->opcode() == Opcode::sext_i64 || d->opcode() == Opcode::zext_i64)) {
                mop.index_is_zext = (d->opcode() == Opcode::zext_i64);
                mop.index_is_i32 = (d->operand(0) && d->operand(0)->type() == Type::i32());
                if (loop.contains(d->parent())) chain_insts.push_back(d);
                cur = d->operand(0);
            }
        }
        if (!cur) return false;
        if (cur == primary_iv_param) {
            if (cur->type() == Type::i32()) mop.index_is_i32 = true;
            return true;
        }
        if (cur->type() == Type::i32()) mop.index_is_i32 = true;
        // Of a 64-bit counter, its low half: what a loop shared out among
        // threads adds its own first index to.
        const auto low_half = [&](const Value* v) {
            if (v->type() != Type::i32() || !v->is_instruction()) return false;
            const Instruction* d = v->defining_instruction();
            return d->opcode() == Opcode::trunc_i32 && d->operand(0) == primary_iv_param;
        };
        const Type index_type = cur->type();
        if (index_type != primary_iv_param->type() && index_type != Type::i32()) return false;

        // Walk inward from `cur` toward `primary_iv_param`, collecting outer-to-inner steps.
        struct Step {
            Value* inv = nullptr;
            bool negate = false;
            bool is_const = false;
            int64_t cval = 0;
        };
        std::vector<Step> steps;
        for (int depth = 0; depth < 6; ++depth) {
            if (cur == primary_iv_param) break;
            if (cur && low_half(cur)) {
                mop.truncates_iv = true;
                if (loop.contains(cur->defining_instruction()->parent())) chain_insts.push_back(cur->defining_instruction());
                cur = primary_iv_param;
                break;
            }
            if (!cur || !cur->is_instruction()) return false;
            Instruction* d = cur->defining_instruction();
            if (!d || !loop.contains(d->parent())) return false;
            if (d->opcode() != Opcode::add && d->opcode() != Opcode::sub) return false;
            if (d->type() != index_type) return false;
            Value* lhs = d->operand(0);
            Value* rhs = d->operand(1);
            if (!lhs || !rhs) return false;

            Step st;
            Value* next_cur = nullptr;
            if (loop.is_loop_invariant(rhs)) {
                st.inv = rhs;
                st.negate = (d->opcode() == Opcode::sub);
                next_cur = lhs;
            } else if (d->opcode() == Opcode::add && loop.is_loop_invariant(lhs)) {
                st.inv = lhs;
                st.negate = false;
                next_cur = rhs;
            } else {
                return false;
            }
            int64_t cv = 0;
            if (get_const_int(st.inv, cv)) {
                st.is_const = true;
                st.cval = st.negate ? -cv : cv;
            }
            chain_insts.push_back(d);
            steps.push_back(st);
            cur = next_cur;
        }
        if (cur != primary_iv_param) return false;

        // Build terms and inner-to-outer i32 prefixes.
        std::reverse(steps.begin(), steps.end());
        for (const Step& st : steps) {
            if (st.is_const) {
                mop.const_elem_offset += st.cval;
            } else {
                mop.index_terms.push_back({st.inv, st.negate});
            }
            if (mop.index_is_i32) {
                mop.i32_prefixes.emplace_back(mop.index_terms, mop.const_elem_offset);
            }
        }
        return true;
    };

    // First pass: identify mem ops and their index-addressing instruction trees.
    for (Instruction* inst = body_bb->head(); inst != nullptr; inst = inst->next()) {
        if (inst->is_terminator()) continue;
        Opcode op = inst->opcode();
        if (op != Opcode::load_indexed && op != Opcode::store_indexed) continue;
        bool is_store = (op == Opcode::store_indexed);
        Value* base = inst->operand(0);
        Value* index = inst->operand(1);
        if (!loop.is_loop_invariant(base)) return false;
        VectorizableMemOp mop;
        mop.inst = inst;
        mop.is_store = is_store;
        mop.base = base;
        mop.index = index;
        std::vector<const Instruction*> chain_insts;
        if (!match_affine_index(index, mop, chain_insts)) return false;
        if (is_store && inst->operand(2) == primary_iv_param) return false;

        Type mem_t = inst->memory_type();
        uint8_t scale = inst->scale();
        if (scale != mem_t.size_in_bytes()) return false;

        if (determined_elem_type.is_void()) {
            determined_elem_type = mem_t;
        } else if (determined_elem_type != mem_t) {
            if (!determined_elem_type.is_float() || !mem_t.is_float()) return false; // Mixed types in loop
            mixed_floats = true;
        }

        mop.scale = scale;
        mop.offset = inst->offset();
        mop.elem_type = mem_t;
        for (const Instruction* ci : chain_insts) index_only_insts.insert(ci);
        mem_ops.push_back(std::move(mop));
    }

    if (mem_ops.empty()) {
        return false; // Loop vectorization requires vector loads/stores
    }

    for (Instruction* inst = body_bb->head(); inst != nullptr; inst = inst->next()) {
        if (inst->is_terminator()) continue;
        Opcode op = inst->opcode();

        if (op == Opcode::call || op == Opcode::call_indirect || op == Opcode::patchable_call ||
            op == Opcode::safepoint || op == Opcode::guard || op == Opcode::resume_point) {
            return false;
        }

        if (op == Opcode::load_indexed || op == Opcode::store_indexed) {
            continue;
        }

        if (index_only_insts.count(inst)) {
            continue;
        }

        if ((op == Opcode::sext_i64 || op == Opcode::zext_i64) && inst->operand(0) == primary_iv_param) {
            continue;
        }

        if (op == Opcode::fpext_f64_f32 || op == Opcode::fptrunc_f32_f64) {
            mixed_floats = true;
            continue;
        }

        if (is_comparison(op) && options.enable_f32_through_f64) continue;

        if (is_supported_loop_arithmetic(op)) {
            // Ensure primary IV is not directly used in vector arithmetic,
            // as vector IV expansion is not supported. The backedge IV step
            // instruction itself is permitted, as is non-vector-element integer arithmetic.
            if ((determined_elem_type.is_void() || inst->type() == determined_elem_type) &&
                inst != primary_iv_step_inst) {
                for (size_t i = 0; i < inst->operand_count(); ++i) {
                    if (inst->operand(i) == primary_iv_param) {
                        return false;
                    }
                }
            }
            continue;
        }

        if (op == Opcode::iconst_i32 || op == Opcode::iconst_i64 || op == Opcode::fconst_f64) {
            continue;
        }

        return false; // Unsupported opcode in loop body
    }

    if (mixed_floats) {
        for (const VectorizableMemOp& m : mem_ops) {
            if (m.elem_type != Type::f32() && m.elem_type != Type::f64()) return false;
        }
        if (!options.enable_f32_through_f64 || !options.enable_f64x2) return false;
        if (vli.has_reduction && vli.reduction_type != Type::f64()) return false;
        determined_elem_type = Type::f64();
        vli.f32_through_f64 = true;
    }
    if (vli.has_reduction) {
        determined_elem_type = vli.reduction_type;
    }

    if (determined_elem_type.is_void()) {
        return false;
    }

    // Configure vector width & vector type
    bool use_256 = options.enable_avx2 || options.vector_width == 256 || options.vector_width == 8;
    if (determined_elem_type == Type::f32()) {
        if (!options.enable_f32x4) return false;
        if (use_256) {
            vli.vector_width = 8;
            vli.elem_type = Type::f32();
            vli.vec_type = Type::f32x8();
        } else {
            vli.vector_width = 4;
            vli.elem_type = Type::f32();
            vli.vec_type = Type::f32x4();
        }
    } else if (determined_elem_type == Type::i32()) {
        if (!options.enable_i32x4) return false;
        if (use_256) {
            vli.vector_width = 8;
            vli.elem_type = Type::i32();
            vli.vec_type = Type::i32x8();
        } else {
            vli.vector_width = 4;
            vli.elem_type = Type::i32();
            vli.vec_type = Type::i32x4();
        }
    } else if (determined_elem_type == Type::f64()) {
        if (!options.enable_f64x2) return false;
        if (use_256 || vli.f32_through_f64) {
            vli.vector_width = 4;
            vli.elem_type = Type::f64();
            vli.vec_type = Type::f64x4();
        } else {
            vli.vector_width = 2;
            vli.elem_type = Type::f64();
            vli.vec_type = Type::f64x2();
        }
    } else if (determined_elem_type == Type::i64()) {
        if (use_256) {
            vli.vector_width = 4;
            vli.elem_type = Type::i64();
            vli.vec_type = Type::i64x4();
        } else {
            return false;
        }
    } else {
        return false;
    }

    // Every lane-width operation must have a vector form the transform
    // emits and the backends lower for this vector width; one that does not
    // would be left scalar or lowered to nothing.
    for (Instruction* inst = body_bb->head(); inst != nullptr; inst = inst->next()) {
        if (inst->is_terminator() || inst == primary_iv_step_inst || !inst->produces_value()) continue;
        if (index_only_insts.count(inst)) continue;
        if (!is_supported_loop_arithmetic(inst->opcode())) continue;
        if (inst->opcode() == Opcode::select && options.enable_f32_through_f64) continue;  // transform_is_closed asks
        if (!has_lanes(vli, inst->type())) continue;
        Type out_vec = vec_type_for_lane(inst->type(), vli.vector_width);
        if (!out_vec.is_vector()) continue;
        if (!vector_op_lowerable(inst->opcode(), inst->type(), out_vec, allow_fp, inst)) return false;
    }

    // Ensure memory accesses do not alias without runtime checks or proven NoAlias
    AliasAnalysis aa(fn);
    std::vector<VectorizableLoopInfo::RuntimeAliasCheck> alias_checks;
    for (size_t i = 0; i < mem_ops.size(); ++i) {
        for (size_t j = i + 1; j < mem_ops.size(); ++j) {
            const auto& m1 = mem_ops[i];
            const auto& m2 = mem_ops[j];
            if (!m1.is_store && !m2.is_store) {
                continue; // Load-load pairs never hazard
            }

            if (m1.base == m2.base) {
                if (m1.elem_type != m2.elem_type) return false;  // one element is not the other's
                const bool same_terms = (m1.index_terms == m2.index_terms);
                if (!same_terms) {
                    if (!options.enable_runtime_alias_checks) {
                        return false;
                    }
                    alias_checks.push_back({m1, m2});
                    continue;
                }
                const int64_t byte_off1 = m1.const_elem_offset * static_cast<int64_t>(m1.scale) + m1.offset;
                const int64_t byte_off2 = m2.const_elem_offset * static_cast<int64_t>(m2.scale) + m2.offset;
                if (byte_off1 != byte_off2) {
                    // Different constant offsets on same base and affine offset: cross-iteration dependence
                    return false;
                }
                // Same base and same offset: store-store or store-load
                if (m1.is_store && m2.is_store) {
                    return false;
                }
                // Store and load to same address: safe only if load strictly precedes store in body
                bool m1_is_load = !m1.is_store;
                bool m2_is_store = m2.is_store;
                if (!m1_is_load || !m2_is_store) {
                    return false;
                }
                bool found_m1 = false;
                bool m1_before_m2 = false;
                for (const Instruction* cur = body_bb->head(); cur != nullptr; cur = cur->next()) {
                    if (cur == m1.inst) found_m1 = true;
                    else if (cur == m2.inst) {
                        if (found_m1) m1_before_m2 = true;
                        break;
                    }
                }
                if (!m1_before_m2) {
                    return false;
                }
            } else {
                // Different bases: check static alias analysis
                const bool has_affine = !m1.index_terms.empty() || !m2.index_terms.empty() ||
                                        m1.const_elem_offset != 0 || m2.const_elem_offset != 0;
                AliasResult res = has_affine ? AliasResult::MayAlias
                                             : aa.alias(m1.base, m1.offset, m1.elem_type, m2.base, m2.offset, m2.elem_type);
                if (res != AliasResult::NoAlias) {
                    if (!options.enable_runtime_alias_checks) {
                        return false;
                    }
                    alias_checks.push_back({m1, m2});
                }
            }
        }
    }

    vli.alias_checks = std::move(alias_checks);
    vli.mem_ops = std::move(mem_ops);
    vli.index_only_insts = std::move(index_only_insts);
    if (!transform_is_closed(loop, vli, cmp_inst, primary_iv_step_inst, latch_bt->args[primary_iv_idx])) {
        return false;
    }
    vli.is_vectorizable = true;
    return true;
}

} // namespace brass