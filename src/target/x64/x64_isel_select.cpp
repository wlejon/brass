#include <brass/target/x64/x64_isel.hpp>

namespace brass::x64 {

using namespace brass::codegen;

static constexpr std::pair<Condition, Condition> get_comparison_conditions(Opcode op) noexcept {
    switch (op) {
        case Opcode::eq:  return {Condition::E, Condition::E};
        case Opcode::ne:  return {Condition::NE, Condition::NE};
        case Opcode::slt: return {Condition::L, Condition::B};
        case Opcode::ult: return {Condition::B, Condition::B};
        case Opcode::sle: return {Condition::LE, Condition::BE};
        case Opcode::ule: return {Condition::BE, Condition::BE};
        case Opcode::sgt: return {Condition::G, Condition::A};
        case Opcode::ugt: return {Condition::A, Condition::A};
        case Opcode::sge: return {Condition::GE, Condition::AE};
        case Opcode::uge: return {Condition::AE, Condition::AE};
        default: return {Condition::None, Condition::None};
    }
}

static constexpr Condition swap_relational_condition(Condition cond) noexcept {
    switch (cond) {
        case Condition::E:   return Condition::E;
        case Condition::NE:  return Condition::NE;
        case Condition::L:   return Condition::G;
        case Condition::LE:  return Condition::GE;
        case Condition::G:   return Condition::L;
        case Condition::GE:  return Condition::LE;
        case Condition::B:   return Condition::A;
        case Condition::BE:  return Condition::AE;
        case Condition::A:   return Condition::B;
        case Condition::AE:  return Condition::BE;
        default: return cond;
    }
}

// The register a 64-bit constant a select made shortly before in this block
// still holds, when nothing in between is a call (which would make it a
// value kept across the call, in a callee-saved register or a slot, for what
// one movabs costs): a run of boxed double stores each canonicalises NaN
// with `cmovp bits, 0x7ff8...`, and rematerialised it at every one. The
// window bounds how long the constant holds a register.
VReg X64ISel::recent_select_constant(const LirBlock& lir_bb, int64_t value) const {
    constexpr size_t kWindow = 64;
    auto it = select_constants_.find(value);
    if (it == select_constants_.end() || it->second.block != &lir_bb) return VReg{};
    const size_t from = it->second.end;
    const size_t to = lir_bb.instructions.size();
    if (from > to || to - from > kWindow) return VReg{};
    for (size_t i = from; i < to; ++i) {
        if (lir_bb.instructions[i]->is_call()) return VReg{};
    }
    return it->second.vreg;
}

// The pinned TLS register as a select's false value (the guards' stand-in
// receiver: `ptr < limit ? ptr : tls`) was copied into the result and the other
// value moved over it, `mov r9, r13; cmovb r9, r8`. With the operands swapped
// and the condition inverted, the result starts as the other value, which
// usually dies here and shares its register, and the cmov reads r13 itself
// (fold_reserved_register_copies): `cmovae r8, r13`.
static bool is_pinned_tls(const Value* v) {
    return v && v->is_instruction() && v->defining_instruction()->opcode() == Opcode::pinned_tls_read;
}

void X64ISel::lower_select(const Instruction& inst, LirBlock& lir_bb) {
    const Value* cond_val = inst.operand(0);
    const Value* true_val = inst.operand(1);
    const Value* false_val = inst.operand(2);

    VReg dst = get_vreg(inst.result());
    bool is_float = dst.is_xmm();
    bool inverted = false;
    // The result starts as the false value and the cmov moves the true one
    // over it: a false value read again later is copied first (`mov dst, f`),
    // while one that dies here shares its register. When only the true value
    // dies here (its one use is this select), the swapped select starts from
    // it instead and the copy is gone: `lea t, [p + 168]; cmovbe t, p`
    // rather than `mov t, p; cmova t, lea`.
    auto dies_here_only_true = [&]() {
        if (true_val == false_val || is_pinned_tls(true_val)) return false;
        if (get_imm_int_info(false_val).is_imm) return false;
        auto t = use_count_.find(true_val);
        auto f = use_count_.find(false_val);
        if (t == use_count_.end() || t->second != 1 || f == use_count_.end() || f->second < 2) return false;
        return mir_fn_ && inst.parent() && !is_value_dead_after(*mir_fn_, *inst.parent(), &inst, false_val);
    };
    if (!is_float && !get_imm_int_info(true_val).is_imm &&
        ((is_pinned_tls(false_val) && !is_pinned_tls(true_val)) || dies_here_only_true())) {
        const Instruction* c = cond_val ? cond_val->defining_instruction() : nullptr;
        const bool float_compare = c && fused_into(c, inst) && is_comparison(c->opcode()) &&
                                   c->operand(0)->type().is_float();
        if (!float_compare) {
            std::swap(true_val, false_val);
            inverted = true;
        }
    }
    uint8_t sz = dst.size;
    if (sz == 0) sz = 8;
    // A vector on a scalar condition (an if/else diamond on a uniform branch
    // folded to a select): the cmov picks an all-ones or zero mask, which is
    // broadcast to every lane and blends the two vectors. Moved through a
    // GPR, the vectors themselves would keep their low eight bytes alone.
    const bool is_vector = is_float && sz > 8;

    // Scalar float select in the FP domain:
    //  1. `min`/`max` when strict slt/sgt compares the two selected operands:
    //     on x86 minsd/maxsd return src2 on NaN and -0.0/+0.0, matching
    //     `cmp(a, b) ? true_val : false_val` when true_val is src1 and
    //     false_val is src2. Never match sle/sge (NaN returns false_val != min/max
    //     unless sle/sge uses vcmppd+vblendvpd).
    //  2. Any scalar float comparison under AVX: vcmppd/vcmpps + vblendvpd/vps,
    //     avoiding XMM -> GPR -> cmov -> XMM roundtrips completely.
    if (is_float && !is_vector && (sz == 4 || sz == 8)) {
        const Instruction* cmp_inst = (cond_val && cond_val->is_instruction()) ? cond_val->defining_instruction() : nullptr;
        auto is_skipped = [&](const Value* v) {
            return v && v->is_instruction() && skipped_insts_.count(v->defining_instruction()) != 0;
        };
        if (cmp_inst && (cmp_inst->opcode() == Opcode::slt || cmp_inst->opcode() == Opcode::sgt) &&
            cmp_inst->operand_count() == 2 && cmp_inst->operand(0)->type() == inst.type()) {
            const Value* a = cmp_inst->operand(0);
            const Value* b = cmp_inst->operand(1);
            if (a != b && ((true_val == a && false_val == b) || (true_val == b && false_val == a))) {
                const bool is_min = (cmp_inst->opcode() == Opcode::slt && true_val == a) ||
                                    (cmp_inst->opcode() == Opcode::sgt && true_val == b);
                const LirOpcode op = (sz == 4) ? (is_min ? LirOpcode::Minss : LirOpcode::Maxss)
                                               : (is_min ? LirOpcode::Minsd : LirOpcode::Maxsd);
                const VReg src1 = get_vreg(true_val);
                const VReg src2 = get_vreg(false_val);
                if (avx_) {
                    auto mm = std::make_unique<LirInst>(op);
                    mm->add_def(LirOperand::vreg(dst, sz));
                    mm->add_use(LirOperand::vreg(src1, sz));
                    mm->add_use(LirOperand::vreg(src2, sz));
                    mm->mir_origin = &inst;
                    lir_bb.append_inst(std::move(mm));
                } else {
                    if (dst != src1) {
                        auto mov = std::make_unique<LirInst>(sz == 4 ? LirOpcode::Movss : LirOpcode::Movsd);
                        mov->add_def(LirOperand::vreg(dst, sz));
                        mov->add_use(LirOperand::vreg(src1, sz));
                        lir_bb.append_inst(std::move(mov));
                    }
                    auto mm = std::make_unique<LirInst>(op);
                    mm->add_def(LirOperand::vreg(dst, sz));
                    mm->add_use(LirOperand::vreg(dst, sz));
                    mm->add_use(LirOperand::vreg(src2, sz));
                    mm->mir_origin = &inst;
                    lir_bb.append_inst(std::move(mm));
                }
                return;
            }
        }
        if (avx_ && cmp_inst && is_comparison(cmp_inst->opcode()) && cmp_inst->operand_count() == 2 &&
            cmp_inst->operand(0)->type() == inst.type() &&
            !is_skipped(cmp_inst->operand(0)) && !is_skipped(cmp_inst->operand(1))) {
            int pred = -1;
            switch (cmp_inst->opcode()) {
                case Opcode::eq:  pred = 0x00; break;  // EQ_OQ
                case Opcode::ne:  pred = 0x04; break;  // NEQ_UQ
                case Opcode::slt: pred = 0x11; break;  // LT_OQ
                case Opcode::sle: pred = 0x12; break;  // LE_OQ
                case Opcode::sgt: pred = 0x1E; break;  // GT_OQ
                case Opcode::sge: pred = 0x1D; break;  // GE_OQ
                default: break;
            }
            if (pred >= 0) {
                const VReg mask = lir_fn_->allocate_vreg(RegClass::XMM, sz);
                auto vcmp = std::make_unique<LirInst>(sz == 8 ? LirOpcode::Vcmppd : LirOpcode::Vcmpps);
                vcmp->add_def(LirOperand::vreg(mask, sz));
                vcmp->add_use(LirOperand::vreg(get_vreg(cmp_inst->operand(0)), sz));
                vcmp->add_use(LirOperand::vreg(get_vreg(cmp_inst->operand(1)), sz));
                vcmp->add_use(LirOperand::imm(pred, 1));
                lir_bb.append_inst(std::move(vcmp));

                auto blend = std::make_unique<LirInst>(sz == 8 ? LirOpcode::Vblendvpd : LirOpcode::Vblendvps);
                blend->add_def(LirOperand::vreg(dst, sz));
                blend->add_use(LirOperand::vreg(get_vreg(false_val), sz));  // mask clear
                blend->add_use(LirOperand::vreg(get_vreg(true_val), sz));   // mask set
                blend->add_use(LirOperand::vreg(mask, sz));
                blend->mir_origin = &inst;
                lir_bb.append_inst(std::move(blend));
                return;
            }
        }
    }

    // 1. Prepare false value into target register (or GPR for float)
    VReg target_reg = dst;
    VReg g_false{};
    VReg g_true{};

    if (is_vector) {
        g_false = lir_fn_->allocate_vreg(RegClass::GPR, 4);
        g_true = lir_fn_->allocate_vreg(RegClass::GPR, 4);
        target_reg = g_false;
        auto zero = std::make_unique<LirInst>(LirOpcode::Xor32);
        zero->add_def(LirOperand::vreg(g_false, 4));
        zero->add_use(LirOperand::vreg(g_false, 4));
        zero->add_use(LirOperand::vreg(g_false, 4));
        lir_bb.append_inst(std::move(zero));
        auto ones = std::make_unique<LirInst>(LirOpcode::Mov32);
        ones->add_def(LirOperand::vreg(g_true, 4));
        ones->add_use(LirOperand::imm(-1, 4));
        lir_bb.append_inst(std::move(ones));
    } else if (is_float) {
        uint8_t gsz = (sz == 4) ? 4 : 8;
        g_false = lir_fn_->allocate_vreg(RegClass::GPR, gsz);
        g_true = lir_fn_->allocate_vreg(RegClass::GPR, gsz);
        target_reg = g_false;

        VReg f_vreg = get_vreg(false_val);
        LirOpcode mov_to_g = (sz == 4) ? LirOpcode::Movd_gx : LirOpcode::Movq_gx;
        auto mq_f = std::make_unique<LirInst>(mov_to_g);
        mq_f->add_def(LirOperand::vreg(g_false, gsz));
        mq_f->add_use(LirOperand::vreg(f_vreg, sz));
        lir_bb.append_inst(std::move(mq_f));

        VReg t_vreg = get_vreg(true_val);
        auto mq_t = std::make_unique<LirInst>(mov_to_g);
        mq_t->add_def(LirOperand::vreg(g_true, gsz));
        mq_t->add_use(LirOperand::vreg(t_vreg, sz));
        lir_bb.append_inst(std::move(mq_t));
    } else {
        ImmIntInfo false_imm = get_imm_int_info(false_val);
        if (false_imm.is_imm) {
            if (false_imm.val == 0) {
                auto xor_inst = std::make_unique<LirInst>(sz == 4 ? LirOpcode::Xor32 : LirOpcode::Xor);
                xor_inst->add_def(LirOperand::vreg(dst, sz));
                xor_inst->add_use(LirOperand::vreg(dst, sz));
                xor_inst->add_use(LirOperand::vreg(dst, sz));
                lir_bb.append_inst(std::move(xor_inst));
            } else if (sz == 4 || (false_imm.val >= INT32_MIN && false_imm.val <= INT32_MAX)) {
                auto mov_inst = std::make_unique<LirInst>(sz == 4 ? LirOpcode::Mov32 : LirOpcode::Mov);
                mov_inst->add_def(LirOperand::vreg(dst, sz));
                mov_inst->add_use(LirOperand::imm(false_imm.val, sz));
                lir_bb.append_inst(std::move(mov_inst));
            } else {
                auto movabs_inst = std::make_unique<LirInst>(LirOpcode::Movabs);
                movabs_inst->add_def(LirOperand::vreg(dst, 8));
                movabs_inst->add_use(LirOperand::imm(false_imm.val, 8));
                lir_bb.append_inst(std::move(movabs_inst));
            }
        } else {
            VReg f_vreg = get_vreg(false_val);
            if (dst != f_vreg) {
                auto mov_inst = std::make_unique<LirInst>(sz == 4 ? LirOpcode::Mov32 : LirOpcode::Mov);
                mov_inst->add_def(LirOperand::vreg(dst, sz));
                mov_inst->add_use(LirOperand::vreg(f_vreg, sz));
                lir_bb.append_inst(std::move(mov_inst));
            }
        }
    }

    // 2. Prepare true value register
    VReg src_vreg{};
    if (is_float) {
        src_vreg = g_true;
    } else {
        ImmIntInfo true_imm = get_imm_int_info(true_val);
        if (true_imm.is_imm) {
            const bool wide = sz != 4 && (true_imm.val < INT32_MIN || true_imm.val > INT32_MAX);
            const VReg held = wide ? recent_select_constant(lir_bb, true_imm.val) : VReg{};
            VReg tmp = held.is_valid() ? held : lir_fn_->allocate_vreg(RegClass::GPR, sz);
            if (held.is_valid()) {
                // the register the earlier select left the constant in
            } else if (true_imm.val == 0) {
                auto xor_inst = std::make_unique<LirInst>(sz == 4 ? LirOpcode::Xor32 : LirOpcode::Xor);
                xor_inst->add_def(LirOperand::vreg(tmp, sz));
                xor_inst->add_use(LirOperand::vreg(tmp, sz));
                xor_inst->add_use(LirOperand::vreg(tmp, sz));
                lir_bb.append_inst(std::move(xor_inst));
            } else if (sz == 4 || (true_imm.val >= INT32_MIN && true_imm.val <= INT32_MAX)) {
                auto mov_inst = std::make_unique<LirInst>(sz == 4 ? LirOpcode::Mov32 : LirOpcode::Mov);
                mov_inst->add_def(LirOperand::vreg(tmp, sz));
                mov_inst->add_use(LirOperand::imm(true_imm.val, sz));
                lir_bb.append_inst(std::move(mov_inst));
            } else {
                auto movabs_inst = std::make_unique<LirInst>(LirOpcode::Movabs);
                movabs_inst->add_def(LirOperand::vreg(tmp, 8));
                movabs_inst->add_use(LirOperand::imm(true_imm.val, 8));
                lir_bb.append_inst(std::move(movabs_inst));
                select_constants_[true_imm.val] = SelectConstant{&lir_bb, lir_bb.instructions.size(), tmp};
            }
            src_vreg = tmp;
        } else {
            src_vreg = get_vreg(true_val);
        }
    }

    // 3. Emit comparison / test
    const Instruction* cmp_inst = cond_val ? cond_val->defining_instruction() : nullptr;
    bool is_fused_cmp = fused_into(cmp_inst, inst);

    Condition select_cond = Condition::NE;

    if (is_fused_cmp) {
        Opcode cmp_op = cmp_inst->opcode();
        const Condition gpr_c = get_comparison_conditions(cmp_op).first;
        const Value* lhs = cmp_inst->operand(0);
        const Value* rhs = cmp_inst->operand(1);

        if (lhs->type().is_float()) {
            append_fused_float_compare(*cmp_inst, lir_bb, select_cond);
        } else {
            uint8_t cmp_sz = static_cast<uint8_t>(lhs->type().size_in_bytes());
            if (cmp_sz == 0) cmp_sz = 8;
            LirOpcode cmp_lir_op = (cmp_sz == 4) ? LirOpcode::Cmp32 : LirOpcode::Cmp;
            LirOpcode test_lir_op = (cmp_sz == 4) ? LirOpcode::Test32 : LirOpcode::Test;

            ImmIntInfo rhs_imm = get_imm_int_info(rhs);
            ImmIntInfo lhs_imm = get_imm_int_info(lhs);

            if (const Value* x = int64_min_equality_operand(*cmp_inst)) {
                select_cond = (cmp_op == Opcode::eq) ? Condition::O : Condition::NO;
                auto cmp_lir = std::make_unique<LirInst>(LirOpcode::Cmp);
                cmp_lir->add_use(LirOperand::vreg(get_vreg(x), 8));
                cmp_lir->add_use(LirOperand::imm(1, 8));
                lir_bb.append_inst(std::move(cmp_lir));
            } else if ((cmp_op == Opcode::eq || cmp_op == Opcode::ne) &&
                       ((rhs_imm.is_imm && rhs_imm.val == 0) ||
                        (lhs_imm.is_imm && lhs_imm.val == 0 && !(rhs_imm.is_imm && rhs_imm.fits_i32)))) {
                const Value* non_zero = (rhs_imm.is_imm && rhs_imm.val == 0) ? lhs : rhs;
                if (non_zero->is_instruction() && skipped_insts_.count(non_zero->defining_instruction()) && non_zero->defining_instruction()->opcode() == Opcode::and_) {
                    const Instruction* and_inst = non_zero->defining_instruction();
                    const Value* a = and_inst->operand(0);
                    const Value* b = and_inst->operand(1);
                    ImmIntInfo imm_b = get_imm_int_info(b);
                    ImmIntInfo imm_a = get_imm_int_info(a);

                    auto test_lir = std::make_unique<LirInst>(test_lir_op);
                    if (imm_b.is_imm && imm_b.fits_i32) {
                        test_lir->add_use(LirOperand::vreg(get_vreg(a), cmp_sz));
                        test_lir->add_use(LirOperand::imm(imm_b.val, cmp_sz));
                    } else if (imm_a.is_imm && imm_a.fits_i32) {
                        test_lir->add_use(LirOperand::vreg(get_vreg(b), cmp_sz));
                        test_lir->add_use(LirOperand::imm(imm_a.val, cmp_sz));
                    } else {
                        test_lir->add_use(LirOperand::vreg(get_vreg(a), cmp_sz));
                        test_lir->add_use(LirOperand::vreg(get_vreg(b), cmp_sz));
                    }
                    lir_bb.append_inst(std::move(test_lir));
                    select_cond = (cmp_op == Opcode::eq) ? Condition::E : Condition::NE;
                } else {
                    auto test_lir = std::make_unique<LirInst>(test_lir_op);
                    VReg reg = get_vreg(non_zero);
                    test_lir->add_use(LirOperand::vreg(reg, cmp_sz));
                    test_lir->add_use(LirOperand::vreg(reg, cmp_sz));
                    lir_bb.append_inst(std::move(test_lir));
                    select_cond = (rhs_imm.is_imm && rhs_imm.val == 0) ? gpr_c : swap_relational_condition(gpr_c);
                }
            } else if (rhs_imm.is_imm && rhs_imm.val == 0) {
                auto test_lir = std::make_unique<LirInst>(test_lir_op);
                test_lir->add_use(LirOperand::vreg(get_vreg(lhs), cmp_sz));
                test_lir->add_use(LirOperand::vreg(get_vreg(lhs), cmp_sz));
                lir_bb.append_inst(std::move(test_lir));
                select_cond = gpr_c;
            } else if (lhs_imm.is_imm && lhs_imm.val == 0 && !(rhs_imm.is_imm && rhs_imm.fits_i32)) {
                auto test_lir = std::make_unique<LirInst>(test_lir_op);
                test_lir->add_use(LirOperand::vreg(get_vreg(rhs), cmp_sz));
                test_lir->add_use(LirOperand::vreg(get_vreg(rhs), cmp_sz));
                lir_bb.append_inst(std::move(test_lir));
                select_cond = swap_relational_condition(gpr_c);
            } else if (rhs_imm.is_imm && rhs_imm.fits_i32) {
                select_cond = gpr_c;
                auto cmp_lir = std::make_unique<LirInst>(cmp_lir_op);
                cmp_lir->add_use(LirOperand::vreg(get_vreg(lhs), cmp_sz));
                cmp_lir->add_use(LirOperand::imm(rhs_imm.val, cmp_sz));
                lir_bb.append_inst(std::move(cmp_lir));
            } else if (lhs_imm.is_imm && lhs_imm.fits_i32) {
                select_cond = swap_relational_condition(gpr_c);
                auto cmp_lir = std::make_unique<LirInst>(cmp_lir_op);
                cmp_lir->add_use(LirOperand::vreg(get_vreg(rhs), cmp_sz));
                cmp_lir->add_use(LirOperand::imm(lhs_imm.val, cmp_sz));
                lir_bb.append_inst(std::move(cmp_lir));
            } else if (!remat_cmps_.count(cmp_inst) && rhs && rhs->is_instruction() &&
                       can_fuse_load(rhs->defining_instruction(), &inst)) {
                select_cond = gpr_c;
                auto cmp_lir = std::make_unique<LirInst>(cmp_lir_op);
                cmp_lir->add_use(LirOperand::vreg(get_vreg(lhs), cmp_sz));
                cmp_lir->add_use(get_load_mem_operand(rhs->defining_instruction()));
                lir_bb.append_inst(std::move(cmp_lir));
            } else {
                select_cond = gpr_c;
                auto cmp_lir = std::make_unique<LirInst>(cmp_lir_op);
                cmp_lir->add_use(LirOperand::vreg(get_vreg(lhs), cmp_sz));
                cmp_lir->add_use(LirOperand::vreg(get_vreg(rhs), cmp_sz));
                lir_bb.append_inst(std::move(cmp_lir));
            }
        }
    } else {
        VReg c_reg = get_vreg(cond_val);
        uint8_t c_sz = c_reg.size;
        if (c_sz == 0) c_sz = 4;
        auto test_inst = std::make_unique<LirInst>(c_sz == 4 ? LirOpcode::Test32 : LirOpcode::Test);
        test_inst->add_use(LirOperand::vreg(c_reg, c_sz));
        test_inst->add_use(LirOperand::vreg(c_reg, c_sz));
        lir_bb.append_inst(std::move(test_inst));
        select_cond = Condition::NE;
    }

    // 4. Emit cmovcc
    uint8_t op_sz = is_vector ? 4 : is_float ? (sz == 4 ? 4 : 8) : sz;
    auto cmov = std::make_unique<LirInst>(LirOpcode::Cmovcc);
    cmov->condition = inverted ? invert(select_cond) : select_cond;
    cmov->add_def(LirOperand::vreg(target_reg, op_sz));
    cmov->add_use(LirOperand::vreg(target_reg, op_sz));
    cmov->add_use(LirOperand::vreg(src_vreg, op_sz));
    cmov->mir_origin = &inst;
    lir_bb.append_inst(std::move(cmov));

    // 5. A vector: the mask to every lane, and the blend (the true value
    // where the mask is set). Otherwise, if float, the result back to dst.
    if (is_vector) {
        VReg x = lir_fn_->allocate_vreg(RegClass::XMM, 16);
        auto movd = std::make_unique<LirInst>(LirOpcode::Movd_xg);
        movd->add_def(LirOperand::vreg(x, 16));
        movd->add_use(LirOperand::vreg(g_false, 4));
        lir_bb.append_inst(std::move(movd));
        VReg mask = lir_fn_->allocate_vreg(RegClass::XMM, sz);
        auto bcast = std::make_unique<LirInst>(LirOpcode::Vpbroadcastd);
        bcast->add_def(LirOperand::vreg(mask, sz));
        bcast->add_use(LirOperand::vreg(x, 16));
        lir_bb.append_inst(std::move(bcast));
        auto blend = std::make_unique<LirInst>(inst.type().element_type().size_in_bytes() == 8 ? LirOpcode::Vblendvpd
                                                                                               : LirOpcode::Vblendvps);
        blend->add_def(LirOperand::vreg(dst, sz));
        blend->add_use(LirOperand::vreg(get_vreg(false_val), sz));
        blend->add_use(LirOperand::vreg(get_vreg(true_val), sz));
        blend->add_use(LirOperand::vreg(mask, sz));
        blend->mir_origin = &inst;
        lir_bb.append_inst(std::move(blend));
    } else if (is_float) {
        LirOpcode mov_to_x = (sz == 4) ? LirOpcode::Movd_xg : LirOpcode::Movq_xg;
        auto mq_res = std::make_unique<LirInst>(mov_to_x);
        mq_res->add_def(LirOperand::vreg(dst, sz));
        mq_res->add_use(LirOperand::vreg(g_false, op_sz));
        lir_bb.append_inst(std::move(mq_res));
    }
}

} // namespace brass::x64
