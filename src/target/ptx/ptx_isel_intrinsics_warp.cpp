// PtxISel intrinsic rules: barriers, warp shuffles, atomics and the wide /
// fused integer multiplies. See ptx_isel_intrinsics.hpp for the contract.

#include "ptx_isel_intrinsics.hpp"

namespace brass::ptx {

// ---------------------------------------------------------------------------
// Barriers
// ---------------------------------------------------------------------------

// subgroup_id -> tid.x >> 5
void PtxISel::Intrinsics::subgroup_id(PtxISel& isel, const brass::Instruction& inst) {
    Reg tid = isel.special_register(SpecialReg::tid_x);
    isel.emit(Inst::make(Opcode::shr, Type::u32).dst(isel.result_reg(inst)).src(tid).src(Operand::imm(5)));
}

// bar.sync 0
void PtxISel::Intrinsics::bar_sync(PtxISel& isel, const brass::Instruction&) {
    isel.emit(Inst::make(Opcode::bar).sync().src(Operand::imm(0)));
}

// bar.sync id          (id: immediate when constant, else a B32 register)
void PtxISel::Intrinsics::bar_sync_id(PtxISel& isel, const brass::Instruction& inst) {
    isel.emit(Inst::make(Opcode::bar).sync().src(isel.lane_operand(inst.operand(0), "barrier id")));
}

// bar.sync id, nthreads   (nthreads must be a multiple of the warp size)
void PtxISel::Intrinsics::bar_sync_count(PtxISel& isel, const brass::Instruction& inst) {
    isel.emit(Inst::make(Opcode::bar).sync()
                  .src(isel.lane_operand(inst.operand(0), "barrier id"))
                  .src(isel.lane_operand(inst.operand(1), "barrier thread count")));
}

// membar.gl: orders this thread's memory accesses at GPU scope (a grid
// barrier's release before its arrival atomic, acquire after its spin).
void PtxISel::Intrinsics::membar_gl(PtxISel& isel, const brass::Instruction&) {
    isel.emit(Inst::make(Opcode::membar_gl));
}

// bar.warp.sync 0xffffffff
void PtxISel::Intrinsics::subgroup_barrier(PtxISel& isel, const brass::Instruction&) {
    isel.emit(Inst::make(Opcode::bar).warp().sync().src(Operand::imm(0xffffffffLL)));
}

// ---------------------------------------------------------------------------
// Shuffles. The clamp operand follows what nvcc emits for the CUDA
// __shfl_*_sync family: 0 for .up (no lower segment bound), 0x1f otherwise.
// ---------------------------------------------------------------------------

// shfl.sync.down.b32 d, value, delta, 0x1f, mask     for (mask, value, delta)
void PtxISel::Intrinsics::shfl_down_sync_f32(PtxISel& isel, const brass::Instruction& inst) {
    isel.emit(Inst::make(Opcode::shfl, Type::b32).sync().shfl(ShflMode::down)
                  .dst(isel.result_reg(inst))
                  .src(isel.reg_of(inst.operand(1), "value"))
                  .src(isel.lane_operand(inst.operand(2), "lane delta"))
                  .src(Operand::imm(0x1f))
                  .src(isel.reg_of(inst.operand(0), "member mask")));
}

// shfl.sync.<mode>.b32 d, value, delta_or_lane, clamp, mask   for (value, delta[, mask])
template <ShflMode M>
void PtxISel::Intrinsics::shfl(PtxISel& isel, const brass::Instruction& inst) {
    const Value* value = inst.operand(0);
    if (!value) isel.malformed(inst, "missing value");
    if (value->type().size_in_bytes() != 4) isel.malformed(inst, "shfl value must be a 32-bit f32/i32");

    Operand mask_op;
    if (inst.operand_count() > 2 && inst.operand(2) != nullptr) {
        mask_op = isel.lane_operand(inst.operand(2), "member mask");
    } else {
        Reg mask_reg = isel.fn_->new_b32();
        isel.emit(Inst::make(Opcode::activemask, Type::b32).dst(mask_reg));
        mask_op = Operand::reg(mask_reg);
    }

    isel.emit(Inst::make(Opcode::shfl, Type::b32).sync().shfl(M)
                  .dst(isel.result_reg(inst))
                  .src(isel.reg_of(value, "value"))
                  .src(isel.lane_operand(inst.operand(1), "lane delta"))
                  .src(Operand::imm(M == ShflMode::up ? 0 : 0x1f))
                  .src(mask_op));
}
template void PtxISel::Intrinsics::shfl<ShflMode::down>(PtxISel&, const brass::Instruction&);
template void PtxISel::Intrinsics::shfl<ShflMode::up>(PtxISel&, const brass::Instruction&);
template void PtxISel::Intrinsics::shfl<ShflMode::bfly>(PtxISel&, const brass::Instruction&);
template void PtxISel::Intrinsics::shfl<ShflMode::idx>(PtxISel&, const brass::Instruction&);

// ---------------------------------------------------------------------------
// Atomics: atom.<space>.<op>.<type> old, [ptr], value. The suffix follows
// the value type: f32/f64 as is, integers as .u32/.u64 for add, .s32/.s64
// for min/max and .b32/.b64 for exch (a float's too: exch moves bits).
// ---------------------------------------------------------------------------

template <AtomOp A, StateSpace S, bool Unsigned>
void PtxISel::Intrinsics::atom(PtxISel& isel, const brass::Instruction& inst) {
    if constexpr (A == AtomOp::cas) {
        const Value* cmp = inst.operand(1);
        const Value* value = inst.operand(2);
        if (!inst.operand(0) || !cmp || !value) isel.malformed(inst, "missing argument");
        brass::Type vt = value->type();
        if (is_float(type_for(vt))) isel.malformed(inst, "only atom.add and atom.exch support float values");
        Type t = bit_type_for(vt);
        isel.emit(Inst::make(Opcode::atom, t).space(S).atom(A)
                      .dst(isel.result_reg(inst))
                      .src(Operand::addr(isel.reg_of(inst.operand(0), "pointer"), 0))
                      .src(isel.operand_of(cmp, Opcode::atom, 1, t, "compare"))
                      .src(isel.operand_of(value, Opcode::atom, 2, t, "value")));
        return;
    }
    const Value* value = inst.operand(1);
    if (!inst.operand(0) || !value) isel.malformed(inst, "missing argument");
    brass::Type vt = value->type();
    constexpr bool is_bit_op = A == AtomOp::exch || A == AtomOp::and_ || A == AtomOp::or_ || A == AtomOp::xor_;
    Type t = ((A == AtomOp::min || A == AtomOp::max) && !Unsigned) ? signed_type_for(vt)
           : (A == AtomOp::exch && is_float(type_for(vt)))         ? (bit_width(type_for(vt)) == 64 ? Type::b64 : Type::b32)
           : is_bit_op                                             ? bit_type_for(vt)
                                                                   : type_for(vt);
    if constexpr (A != AtomOp::add && A != AtomOp::exch) {
        if (is_float(type_for(vt))) isel.malformed(inst, "only atom.add and atom.exch support float values");
    }
    isel.emit(Inst::make(Opcode::atom, t).space(S).atom(A)
                  .dst(isel.result_reg(inst))
                  .src(Operand::addr(isel.reg_of(inst.operand(0), "pointer"), 0))
                  .src(isel.operand_of(value, Opcode::atom, 1, t, "value")));
}
template void PtxISel::Intrinsics::atom<AtomOp::add, StateSpace::global>(PtxISel&, const brass::Instruction&);
template void PtxISel::Intrinsics::atom<AtomOp::min, StateSpace::global>(PtxISel&, const brass::Instruction&);
template void PtxISel::Intrinsics::atom<AtomOp::min, StateSpace::global, true>(PtxISel&, const brass::Instruction&);
template void PtxISel::Intrinsics::atom<AtomOp::max, StateSpace::global>(PtxISel&, const brass::Instruction&);
template void PtxISel::Intrinsics::atom<AtomOp::max, StateSpace::global, true>(PtxISel&, const brass::Instruction&);
template void PtxISel::Intrinsics::atom<AtomOp::exch, StateSpace::global>(PtxISel&, const brass::Instruction&);
template void PtxISel::Intrinsics::atom<AtomOp::and_, StateSpace::global>(PtxISel&, const brass::Instruction&);
template void PtxISel::Intrinsics::atom<AtomOp::or_, StateSpace::global>(PtxISel&, const brass::Instruction&);
template void PtxISel::Intrinsics::atom<AtomOp::xor_, StateSpace::global>(PtxISel&, const brass::Instruction&);
template void PtxISel::Intrinsics::atom<AtomOp::cas, StateSpace::global>(PtxISel&, const brass::Instruction&);
template void PtxISel::Intrinsics::atom<AtomOp::add, StateSpace::shared>(PtxISel&, const brass::Instruction&);
template void PtxISel::Intrinsics::atom<AtomOp::min, StateSpace::shared>(PtxISel&, const brass::Instruction&);
template void PtxISel::Intrinsics::atom<AtomOp::min, StateSpace::shared, true>(PtxISel&, const brass::Instruction&);
template void PtxISel::Intrinsics::atom<AtomOp::max, StateSpace::shared>(PtxISel&, const brass::Instruction&);
template void PtxISel::Intrinsics::atom<AtomOp::max, StateSpace::shared, true>(PtxISel&, const brass::Instruction&);
template void PtxISel::Intrinsics::atom<AtomOp::exch, StateSpace::shared>(PtxISel&, const brass::Instruction&);
template void PtxISel::Intrinsics::atom<AtomOp::and_, StateSpace::shared>(PtxISel&, const brass::Instruction&);
template void PtxISel::Intrinsics::atom<AtomOp::or_, StateSpace::shared>(PtxISel&, const brass::Instruction&);
template void PtxISel::Intrinsics::atom<AtomOp::xor_, StateSpace::shared>(PtxISel&, const brass::Instruction&);
template void PtxISel::Intrinsics::atom<AtomOp::cas, StateSpace::shared>(PtxISel&, const brass::Instruction&);

// ---------------------------------------------------------------------------
// Wide and fused integer multiplies
// ---------------------------------------------------------------------------

// The multiply sources are checked against the narrow (.u32/.s32) type, so a
// .wide immediate always fits the operand width.

// mul.wide.u32 %rd, %r, %r    (i32, i32) -> i64
void PtxISel::Intrinsics::mul_wide_u32(PtxISel& isel, const brass::Instruction& inst) {
    isel.emit(Inst::make(Opcode::mul, Type::u32).wide()
                  .dst(isel.result_reg(inst))
                  .src(isel.operand_of(inst.operand(0), Opcode::mul, 0, Type::u32, "argument 0"))
                  .src(isel.operand_of(inst.operand(1), Opcode::mul, 1, Type::u32, "argument 1")));
}

// mul.wide.s32 %rd, %r, %r    (i32, i32) -> i64
void PtxISel::Intrinsics::mul_wide_s32(PtxISel& isel, const brass::Instruction& inst) {
    isel.emit(Inst::make(Opcode::mul, Type::s32).wide()
                  .dst(isel.result_reg(inst))
                  .src(isel.operand_of(inst.operand(0), Opcode::mul, 0, Type::s32, "argument 0"))
                  .src(isel.operand_of(inst.operand(1), Opcode::mul, 1, Type::s32, "argument 1")));
}

// mul.hi.u32 %r, %r, %r       (i32, i32) -> i32
void PtxISel::Intrinsics::mul_hi_u32(PtxISel& isel, const brass::Instruction& inst) {
    isel.emit(Inst::make(Opcode::mul, Type::u32).hi()
                  .dst(isel.result_reg(inst))
                  .src(isel.operand_of(inst.operand(0), Opcode::mul, 0, Type::u32, "argument 0"))
                  .src(isel.operand_of(inst.operand(1), Opcode::mul, 1, Type::u32, "argument 1")));
}

// mad.lo.u32 %r, a, b, c      (i32, i32, i32) -> i32
void PtxISel::Intrinsics::mad_lo_u32(PtxISel& isel, const brass::Instruction& inst) {
    isel.emit(Inst::make(Opcode::mad, Type::u32).lo()
                  .dst(isel.result_reg(inst))
                  .src(isel.operand_of(inst.operand(0), Opcode::mad, 0, Type::u32, "argument 0"))
                  .src(isel.operand_of(inst.operand(1), Opcode::mad, 1, Type::u32, "argument 1"))
                  .src(isel.operand_of(inst.operand(2), Opcode::mad, 2, Type::u32, "argument 2")));
}

} // namespace brass::ptx
