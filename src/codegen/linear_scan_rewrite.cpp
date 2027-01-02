#include <brass/codegen/linear_scan.hpp>
#include <brass/target/x64/x64_encoder.hpp>
#include <brass/target/aarch64/aarch64_encoder.hpp>
#include <vector>
#include <memory>
#include <algorithm>
#include <optional>
#include <cassert>
#include <stdexcept>

namespace brass::codegen {

// Registers the x64 emitter uses inside an instruction beyond its operands:
// a memory-to-memory move goes through R11 (GPR) or XMM15 (SSE and vector),
// and Fabs builds its mask in R11 and XMM15 (XMM14 when the result is XMM15).
// Recorded as clobbers, so the post-RA scheduler and the peephole pass see
// them: a spill reload into R11 that the scheduler once hoisted above a
// Fabs64 was overwritten by the mask before its use.
static void note_x64_emitter_scratch(LirInst& inst, bool x64_avx) {
    using namespace brass::x64;
    if (is_atomic_lir(inst.opcode) && inst.opcode != LirOpcode::CpuPause) {
        // emit_alu.cpp uses R10 for the pointer operand and R11 for the value/CAS scratch.
        inst.clobbered_gprs |= reg_mask(GPR::R10) | reg_mask(GPR::R11);
        return;
    }
    auto in_memory = [](const LirOperand& op) { return op.is_mem() || op.is_spill_slot(); };
    if (!x64_avx &&
        (inst.opcode == LirOpcode::Fabs32 || inst.opcode == LirOpcode::Fabs64 ||
         inst.opcode == LirOpcode::Fneg || inst.opcode == LirOpcode::Fneg32)) {
        inst.clobbered_gprs |= reg_mask(GPR::R11);
        inst.clobbered_xmms |= reg_mask(XMM::XMM14) | reg_mask(XMM::XMM15);
        return;
    }
    if (!inst.defs.empty() && !inst.uses.empty() && in_memory(inst.defs[0]) && in_memory(inst.uses[0])) {
        inst.clobbered_gprs |= reg_mask(GPR::R11);
        inst.clobbered_xmms |= reg_mask(XMM::XMM15);
    } else if (!inst.defs.empty() && !inst.uses.empty() && in_memory(inst.defs[0]) && inst.uses[0].is_imm_float()) {
        inst.clobbered_xmms |= reg_mask(XMM::XMM15);
    }
}

// The plain load or store an eight-byte copy between a register and a spill
// slot is, or none when `inst` is no such copy: a Mov (GPR) or
// Movsd (XMM) with one side a register of its class and the other a slot, or
// a Movq between the classes with its GPR or its XMM side in a slot. A slot
// holds bits, not a class, so the register side alone says which load or
// store it takes: the XMM value a Movq_gx reads from its slot is the GPR
// value it would have made.
static std::optional<LirOpcode> direct_slot_copy(const LirInst& inst, bool def_is_xmm, bool use_is_xmm) {
    constexpr std::nullopt_t kNone = std::nullopt;
    if (inst.defs.size() != 1 || inst.uses.size() != 1) return kNone;
    const LirOperand& d = inst.defs[0];
    const LirOperand& u = inst.uses[0];
    if (d.size != 8 || u.size != 8) return kNone;
    bool want_def_xmm = false;
    bool want_use_xmm = false;
    switch (inst.opcode) {
        case LirOpcode::Mov: break;
        case LirOpcode::Movsd: want_def_xmm = want_use_xmm = true; break;
        case LirOpcode::Movq_xg: want_def_xmm = true; break;
        case LirOpcode::Movq_gx: want_use_xmm = true; break;
        default: return kNone;
    }
    if (def_is_xmm != want_def_xmm || use_is_xmm != want_use_xmm) return kNone;
    auto reg_of_class = [](const LirOperand& op, bool xmm) {
        return op.is_preg() && op.preg_val.reg_class == (xmm ? RegClass::XMM : RegClass::GPR);
    };
    if (d.is_spill_slot() && reg_of_class(u, want_use_xmm)) return want_use_xmm ? LirOpcode::Movsd : LirOpcode::Mov;
    if (reg_of_class(d, want_def_xmm) && u.is_spill_slot()) return want_def_xmm ? LirOpcode::Movsd : LirOpcode::Mov;
    return kNone;
}

// The constant `inst` puts in a spill slot, when one `mov m64, imm32` (sign
// extended) stores it: a GPR immediate move, or the zero idiom `v = xor v, v`
// on a spilled v. A 32-bit move's value is zero-extended, as its store to the
// slot is (the whole slot is written at every spill).
static std::optional<int64_t> slot_constant(const LirInst& inst) {
    if (inst.defs.size() != 1 || !inst.defs[0].is_spill_slot() || inst.is_patchable || inst.resume_id != 0) {
        return std::nullopt;
    }
    const LirOperand& d = inst.defs[0];
    int64_t k = 0;
    switch (inst.opcode) {
        case LirOpcode::Xor:
        case LirOpcode::Xor32:
            if (inst.uses.size() != 2) return std::nullopt;
            for (const LirOperand& u : inst.uses) {
                if (!u.is_spill_slot() || u.spill_slot != d.spill_slot) return std::nullopt;
            }
            break;
        case LirOpcode::Mov:
            if (inst.uses.size() != 1 || !inst.uses[0].is_imm_int() || d.size != 8) return std::nullopt;
            k = inst.uses[0].imm_int;
            break;
        case LirOpcode::Mov32:
            if (inst.uses.size() != 1 || !inst.uses[0].is_imm_int()) return std::nullopt;
            k = static_cast<int64_t>(static_cast<uint32_t>(inst.uses[0].imm_int));
            break;
        default:
            return std::nullopt;
    }
    if (k < INT32_MIN || k > INT32_MAX) return std::nullopt;
    return k;
}

// note_x64_emitter_scratch's AArch64 counterpart: a store of an immediate, or a
// memory-to-memory move, to an address it builds in X16 (base + index +
// displacement, or an offset out of range) puts the data through X15, one of
// the use scratches. A reload into X15 the scheduler hoisted above such a
// store was overwritten before its use: [0, 3]'s second element, reloaded for
// the next store, was stored as the 0 the first one wrote.
static void note_aarch64_emitter_scratch(LirInst& inst) {
    using namespace brass::aarch64;
    if (is_atomic_lir(inst.opcode) && inst.opcode != LirOpcode::CpuPause) {
        // aarch64_emit_alu.cpp uses X15 for the loaded/old/store value across all atomic ops.
        inst.clobbered_gprs |= reg_mask(GPR::X15);
        return;
    }
    if (inst.opcode != LirOpcode::Mov && inst.opcode != LirOpcode::Mov32) return;
    if (inst.defs.empty() || inst.uses.empty() || !inst.defs[0].is_mem()) return;
    if (inst.uses[0].is_preg()) return;
    inst.clobbered_gprs |= reg_mask(GPR::X15);
}

// Whether x64 reads `inst`'s last use straight from its spill slot when the
// value is spilled there: the source of a two-address ALU or scalar-double
// operation and the right side of a compare, which the emitters encode as an
// r/m operand (emit_alu.cpp, emit_sse.cpp). Reading the slot in place is the
// load the scratch register would have made, with one instruction fewer and
// no scratch: a guard's spilled tag constant is `xor slot, r`, not a reload
// into R10 and `xor r10, r`. Only the last use, which is the one operand
// those encodings take from memory, and only at the slot's own width.
uint8_t slot_fold_width(LirOpcode op) {
    switch (op) {
        case LirOpcode::Add:
        case LirOpcode::Sub:
        case LirOpcode::And:
        case LirOpcode::Or:
        case LirOpcode::Xor:
        case LirOpcode::Cmp:
        case LirOpcode::Addsd:
        case LirOpcode::Subsd:
        case LirOpcode::Mulsd:
        case LirOpcode::Divsd:
        case LirOpcode::Minsd:
        case LirOpcode::Maxsd:
            return 8;
        case LirOpcode::Add32:
        case LirOpcode::Sub32:
        case LirOpcode::And32:
        case LirOpcode::Or32:
        case LirOpcode::Xor32:
        case LirOpcode::Cmp32:
            return 4;  // the slot's low half: the whole slot is written at every spill
        default:
            return 0;
    }
}

static bool reads_last_use_from_slot(const LirInst& inst) {
    if (inst.uses.empty()) return false;
    const LirOperand& src = inst.uses.back();
    if (!src.is_spill_slot()) return false;
    const uint8_t want = slot_fold_width(inst.opcode);
    if (want == 0 || src.size != want) return false;
    // One memory operand an instruction: every other operand is a register
    // or an immediate by the time this is asked.
    for (size_t i = 0; i + 1 < inst.uses.size(); ++i) {
        if (inst.uses[i].is_mem() || inst.uses[i].is_spill_slot()) return false;
    }
    for (const auto& d : inst.defs) {
        if (d.is_mem() || d.is_spill_slot()) return false;
    }
    return true;
}

static bool is_xmm_opcode(LirOpcode op) {
    switch (op) {
        case LirOpcode::Movsd:
        case LirOpcode::Movss:
        case LirOpcode::Addsd:
        case LirOpcode::Subsd:
        case LirOpcode::Mulsd:
        case LirOpcode::Divsd:
        case LirOpcode::Sqrtsd:
        case LirOpcode::Addss:
        case LirOpcode::Subss:
        case LirOpcode::Mulss:
        case LirOpcode::Divss:
        case LirOpcode::Sqrtss:
        case LirOpcode::Ucomisd:
        case LirOpcode::Ucomiss:
        case LirOpcode::Xorpd:
        case LirOpcode::Xorps:
        case LirOpcode::Cvtsi2sd:
        case LirOpcode::Cvtsi2sd32:
        case LirOpcode::Cvtsi2ss:
        case LirOpcode::Cvtsi2ss32:
        case LirOpcode::Cvtsd2ss:
        case LirOpcode::Cvtss2sd:
        case LirOpcode::Cvth2ss:
        case LirOpcode::Cvtss2h:
        case LirOpcode::Floor32:
        case LirOpcode::Floor64:
        case LirOpcode::Ceil32:
        case LirOpcode::Ceil64:
        case LirOpcode::Round32:
        case LirOpcode::Round64:
        case LirOpcode::Fabs32:
        case LirOpcode::Fabs64:
        case LirOpcode::Fneg32:
        case LirOpcode::Fneg:
        case LirOpcode::Minss:
        case LirOpcode::Minsd:
        case LirOpcode::Maxss:
        case LirOpcode::Maxsd:
        case LirOpcode::Movq_xg:
        case LirOpcode::Movaps:
        case LirOpcode::Movups:
        case LirOpcode::Movd_xg:
        case LirOpcode::Addps:
        case LirOpcode::Subps:
        case LirOpcode::Mulps:
        case LirOpcode::Divps:
        case LirOpcode::Minps:
        case LirOpcode::Maxps:
        case LirOpcode::Sqrtps:
        case LirOpcode::Addpd:
        case LirOpcode::Subpd:
        case LirOpcode::Mulpd:
        case LirOpcode::Divpd:
        case LirOpcode::Minpd:
        case LirOpcode::Maxpd:
        case LirOpcode::Sqrtpd:
        case LirOpcode::Paddb: case LirOpcode::Psubb: case LirOpcode::Pmulb:
        case LirOpcode::Pminsb: case LirOpcode::Pmaxsb:
        case LirOpcode::Paddw: case LirOpcode::Psubw: case LirOpcode::Pmullw:
        case LirOpcode::Pminsw: case LirOpcode::Pmaxsw:
        case LirOpcode::Paddd: case LirOpcode::Psubd: case LirOpcode::Pmulld:
        case LirOpcode::Pminsd: case LirOpcode::Pmaxsd:
        case LirOpcode::Paddq: case LirOpcode::Psubq:
        case LirOpcode::Pand: case LirOpcode::Por: case LirOpcode::Pxor:
        case LirOpcode::Pandn: case LirOpcode::Pnot: case LirOpcode::Pcmpeqd:
        case LirOpcode::Psllb: case LirOpcode::Psrlb: case LirOpcode::Psrab:
        case LirOpcode::Psllw: case LirOpcode::Psrlw: case LirOpcode::Psraw:
        case LirOpcode::Pslld: case LirOpcode::Psllq:
        case LirOpcode::Psrld: case LirOpcode::Psrlq:
        case LirOpcode::Psrad: case LirOpcode::Psraq:
        case LirOpcode::Shufps: case LirOpcode::Shufpd:
        case LirOpcode::Pshufd: case LirOpcode::Pshuflw: case LirOpcode::Punpcklbw:
        case LirOpcode::Movddup:
        case LirOpcode::Pinsrb: case LirOpcode::Pinsrw:
        case LirOpcode::Pinsrd: case LirOpcode::Pinsrq:
        case LirOpcode::Insertps:
        case LirOpcode::Vfmadd213ss: case LirOpcode::Vfmadd231ss:
        case LirOpcode::Vfmadd213sd: case LirOpcode::Vfmadd231sd:
        case LirOpcode::Vfmadd213ps: case LirOpcode::Vfmadd231ps:
        case LirOpcode::Vfmadd213pd: case LirOpcode::Vfmadd231pd:
        case LirOpcode::Vbroadcastss: case LirOpcode::Vbroadcastsd:
        case LirOpcode::Vcmpps: case LirOpcode::Vcmppd:
        case LirOpcode::Vpcmpeqb: case LirOpcode::Vpcmpgtb:
        case LirOpcode::Vpcmpeqw: case LirOpcode::Vpcmpgtw:
        case LirOpcode::Vpcmpeqd: case LirOpcode::Vpcmpgtd:
        case LirOpcode::Vpcmpeqq: case LirOpcode::Vpcmpgtq:
        case LirOpcode::Vpminsd: case LirOpcode::Vpmaxsd:
        case LirOpcode::Vpsllvb: case LirOpcode::Vpsrlvb: case LirOpcode::Vpsravb:
        case LirOpcode::Vpsllvw: case LirOpcode::Vpsrlvw: case LirOpcode::Vpsravw:
        case LirOpcode::Vpsllvd: case LirOpcode::Vpsllvq:
        case LirOpcode::Vpsrlvd: case LirOpcode::Vpsrlvq:
        case LirOpcode::Vpsravd: case LirOpcode::Vpsravq:
        case LirOpcode::Vshufps: case LirOpcode::Vpblendvb: case LirOpcode::Vblendvw:
        case LirOpcode::Vblendvps: case LirOpcode::Vblendvpd:
        case LirOpcode::Vcvtdq2ps: case LirOpcode::Vcvttps2dq:
        case LirOpcode::Vcvtdq2pd: case LirOpcode::Vcvttpd2dq:
        case LirOpcode::Vcvtps2pd: case LirOpcode::Vcvtpd2ps:
        case LirOpcode::Vpmovsxdq:
        case LirOpcode::Vpmovsxwd: case LirOpcode::Vpmovzxwd:
        case LirOpcode::Vpmovsxbd: case LirOpcode::Vpmovzxbd:
        case LirOpcode::Vpackssdw: case LirOpcode::Vpacksswb:
        case LirOpcode::Vroundps: case LirOpcode::Vroundpd:
            return true;
        default:
            return false;
    }
}

// Scratch registers in the order the rewrite takes them: the first two of
// each class are never allocated (R10/R11, XMM14/XMM15 on x64; X14/X15,
// V28/V29 on AArch64); the third and fourth (R15/R14, XMM13/XMM12 on x64;
// X12/X13, V26/V27 on AArch64) are allocatable and saved on demand.
static const PReg kX64GprScratches[4] = {PReg::gpr(x64::GPR::R10), PReg::gpr(x64::GPR::R11), PReg::gpr(x64::GPR::R15),
                                         PReg::gpr(x64::GPR::R14)};
static const PReg kX64XmmScratches[4] = {PReg::xmm(x64::XMM::XMM14), PReg::xmm(x64::XMM::XMM15),
                                         PReg::xmm(x64::XMM::XMM13), PReg::xmm(x64::XMM::XMM12)};
static const PReg kA64GprScratches[4] = {
    PReg::aarch64_gpr(aarch64::GPR::X14), PReg::aarch64_gpr(aarch64::GPR::X15),
    PReg::aarch64_gpr(aarch64::GPR::X12), PReg::aarch64_gpr(aarch64::GPR::X13)};
static const PReg kA64XmmScratches[4] = {
    PReg::aarch64_fpr(aarch64::FPR::V28), PReg::aarch64_fpr(aarch64::FPR::V29),
    PReg::aarch64_fpr(aarch64::FPR::V26), PReg::aarch64_fpr(aarch64::FPR::V27)};

void LinearScanAllocator::rewrite_instructions() {
    using namespace brass::x64;

    // The location of a value at the instruction being rewritten: the piece
    // covering its position (a guard exit's, the Jcc entering it).
    uint32_t at = 0;
    auto resolve_operand = [this, &at](LirOperand& op) {
        if (op.is_vreg()) {
            // A register operand the allocator gave no home would be
            // emitted as an arbitrary frame address; that is a bug in the
            // lowering or in liveness, never something to paper over.
            if (!op.vreg_val.is_valid() || op.vreg_val.id >= fn_.vreg_table.size()) {
                throw std::logic_error("register allocation: operand has no virtual register in " +
                                       std::string(fn_.name));
            }
            LirOperand loc = location_at(op.vreg_val, at, op.size);
            if (!loc.is_none()) {
                op = loc;
                return;
            }
            throw std::logic_error("register allocation: v" + std::to_string(op.vreg_val.id) +
                                   " was given neither a register nor a spill slot in " + std::string(fn_.name));
        } else if (op.is_mem()) {
            LirMem& mem = op.mem_val;
            if (mem.base_vreg.is_valid() && mem.base_vreg.id < fn_.vreg_table.size()) {
                LirOperand loc = location_at(mem.base_vreg, at, 8);
                if (loc.is_preg()) {
                    mem.base_preg = loc.preg_val;
                    mem.base_vreg = VReg{};
                }
            }
            if (mem.index_vreg.is_valid() && mem.index_vreg.id < fn_.vreg_table.size()) {
                LirOperand loc = location_at(mem.index_vreg, at, 8);
                if (loc.is_preg()) {
                    mem.index_preg = loc.preg_val;
                    mem.index_vreg = VReg{};
                }
            }
            if (cc_.target().is_x64()) {
                if (mem.index_preg.is_valid() && mem.index_preg == PReg::gpr(x64::GPR::R12) && mem.scale == Scale::One &&
                    mem.base_preg.is_valid() && mem.base_preg != PReg::gpr(x64::GPR::R12)) {
                    std::swap(mem.base_preg, mem.index_preg);
                }
            }
        }
    };

    bool is_aarch64 = cc_.target().is_aarch64();
    const PReg (&gpr_scratches)[4] = is_aarch64 ? kA64GprScratches : kX64GprScratches;
    const PReg (&xmm_scratches)[4] = is_aarch64 ? kA64XmmScratches : kX64XmmScratches;
    PReg base_scratch_reg = gpr_scratches[0];
    PReg idx_scratch_reg = gpr_scratches[1];

    // The rewrite's third and fourth scratches (R15/R14, XMM13/XMM12 on x64;
    // X12/X13, V26/V27 on AArch64) also hold allocated values. Where an
    // instruction needs one that a value lives in across it, the value is
    // stored to a save slot of the register's own before the instruction's
    // reloads and loaded back after its write-back. Calls never get here:
    // build_constraint_index blocks them via caller_saved (AArch64) or
    // rewrite_scratches (x64) at any call that could need them.
    auto scratch_idx = [&](PReg r) -> int {
        if (r == gpr_scratches[2]) return 0;
        if (r == gpr_scratches[3]) return 1;
        if (r == xmm_scratches[2]) return 2;
        if (r == xmm_scratches[3]) return 3;
        return -1;
    };
    ScratchVector<uint32_t> held_in[4];
    for (uint32_t i = 0; i < pieces_.size(); ++i) {
        const AllocPiece& p = pieces_[i];
        if (p.spilled || !p.reg.is_valid() || p.reg.code >= 32) continue;
        const int si = scratch_idx(p.reg);
        if (si >= 0) held_in[si].push_back(i);
    }
    // The piece holding `r` at `pos`, or none.
    auto holder_of = [&](PReg r, uint32_t pos) -> const AllocPiece* {
        const int si = scratch_idx(r);
        if (si < 0) return nullptr;
        for (uint32_t i : held_in[si]) {
            if (piece_covers(pieces_[i], pos)) return &pieces_[i];
        }
        return nullptr;
    };
    int32_t save_slots[4][3];
    for (auto& reg_row : save_slots) {
        for (int32_t& s : reg_row) s = -1;
    }
    // A save right after the previous instruction's restore of the same
    // register would store what the slot still holds: the restore goes
    // instead (the instruction overwrites the register), and `at_index`, the
    // instruction's start, moves back over it.
    auto save_moves = [&](PReg r, uint32_t pos, std::vector<std::unique_ptr<LirInst>>& out, size_t& at_index) {
        const int si = scratch_idx(r);
        if (si < 0) return;
        const AllocPiece* h = holder_of(r, pos);
        if (h == nullptr) return;
        const VReg v = h->vreg();
        const uint8_t sz = r.is_gpr() ? uint8_t{8} : static_cast<uint8_t>(std::max<uint8_t>(v.size, 8));
        const size_t sz_idx = sz == 8 ? 0 : (sz == 16 ? 1 : 2);
        int32_t& slot = save_slots[si][sz_idx];
        if (slot < 0) slot = allocate_spill_slot(false, sz);
        const LirOpcode op = r.is_gpr() ? LirOpcode::Mov
                             : sz == 32 ? LirOpcode::Vmovups
                             : sz == 16 ? LirOpcode::Movaps
                                        : LirOpcode::Movsd;
        const LirInst* prev = at_index > 0 ? out[at_index - 1].get() : nullptr;
        if (prev != nullptr && prev->opcode == op && prev->defs.size() == 1 && prev->uses.size() == 1 &&
            prev->defs[0].is_preg() && prev->defs[0].preg_val == r && prev->uses[0].is_spill_slot() &&
            prev->uses[0].spill_slot == slot) {
            out.erase(out.begin() + static_cast<std::ptrdiff_t>(at_index - 1));
            --at_index;
        } else {
            auto save = std::make_unique<LirInst>(op);
            save->shuffle = shuffle_tag(ShuffleCause::ScratchSave, v);
            save->add_def(LirOperand::slot(slot, sz));
            save->add_use(LirOperand::preg(r, sz));
            out.insert(out.begin() + static_cast<std::ptrdiff_t>(at_index), std::move(save));
        }
        auto restore = std::make_unique<LirInst>(op);
        restore->shuffle = shuffle_tag(ShuffleCause::ScratchSave, v);
        restore->add_def(LirOperand::preg(r, sz));
        restore->add_use(LirOperand::slot(slot, sz));
        out.push_back(std::move(restore));
    };

    const auto& guard_exits = liveness_.guard_exits();
    // Reused across blocks and instructions: allocating these per block and
    // per instruction was a tenth of rewriting.
    std::vector<std::unique_ptr<LirInst>> rewritten;
    std::vector<char> orig_use_is_xmm;
    std::vector<VReg> orig_use_vregs;
    std::vector<int32_t> scratch_slots;
    std::vector<int32_t> orig_slot_indices;
    std::vector<PReg> busy_registers;
    std::vector<PReg> assigned_use_scratches;
    for (const auto& block : fn_.blocks) {
        rewritten.clear();
        rewritten.reserve(block->instructions.size());
        // A guard exit's state is read where the Jcc entering it is.
        uint32_t exit_at = UINT32_MAX;
        if (guard_exits.count(block->id)) {
            if (auto g = guard_exit_at_.find(block->id); g != guard_exit_at_.end()) exit_at = g->second;
        }
        auto emit_pending = [&](auto& map, uint32_t key) {
            auto it = map.find(key);
            if (it != map.end()) emit_moves(it->second, rewritten);
        };
        emit_pending(moves_at_start_, block->id);
        const size_t count = block->instructions.size();
        const bool ends_with_jmp = count > 0 && block->instructions.back()->opcode == LirOpcode::Jmp;

        // Moves after an instruction go in once it and its write-back are
        // out, at the top of the next iteration (some paths `continue`).
        uint32_t prev_id = UINT32_MAX;
        for (size_t inst_index = 0; inst_index < count; ++inst_index) {
            auto& inst = block->instructions[inst_index];
            if (prev_id != UINT32_MAX) emit_pending(moves_after_, prev_id);
            prev_id = inst->id;
            at = exit_at != UINT32_MAX && inst->opcode == LirOpcode::GuardExit ? exit_at : inst->id;
            emit_pending(moves_before_, inst->id);
            if (inst_index + 1 == count && inst->opcode == LirOpcode::Jmp) emit_pending(moves_at_end_, block->id);
            size_t inst_start = rewritten.size();
            bool base_reloaded = false;
            bool idx_reloaded = false;

            // First, check if any memory operands have spilled base or index registers
            auto reload_mem_regs = [&](auto& op_list) {
                for (auto& op : op_list) {
                    if (op.is_mem()) {
                        if (op.mem_val.base_vreg.is_valid() && op.mem_val.base_vreg.id < fn_.vreg_table.size()) {
                            LirOperand loc = location_at(op.mem_val.base_vreg, at, 8);
                            if (loc.is_spill_slot()) {
                                auto load_base = std::make_unique<LirInst>(LirOpcode::Mov);
                                load_base->shuffle = shuffle_tag(ShuffleCause::Reload, op.mem_val.base_vreg);
                                load_base->add_def(LirOperand::preg(base_scratch_reg, 8));
                                load_base->add_use(LirOperand::slot(loc.spill_slot, 8));
                                rewritten.push_back(std::move(load_base));

                                op.mem_val.base_preg = base_scratch_reg;
                                op.mem_val.base_vreg = VReg{};
                                base_reloaded = true;
                            }
                        }
                        if (op.mem_val.index_vreg.is_valid() && op.mem_val.index_vreg.id < fn_.vreg_table.size()) {
                            LirOperand loc = location_at(op.mem_val.index_vreg, at, 8);
                            if (loc.is_spill_slot()) {
                                auto load_idx = std::make_unique<LirInst>(LirOpcode::Mov);
                                load_idx->shuffle = shuffle_tag(ShuffleCause::Reload, op.mem_val.index_vreg);
                                load_idx->add_def(LirOperand::preg(idx_scratch_reg, 8));
                                load_idx->add_use(LirOperand::slot(loc.spill_slot, 8));
                                rewritten.push_back(std::move(load_idx));

                                op.mem_val.index_preg = idx_scratch_reg;
                                op.mem_val.index_vreg = VReg{};
                                idx_reloaded = true;
                            }
                        }
                    }
                }
            };
            reload_mem_regs(inst->defs);
            reload_mem_regs(inst->uses);

            // Track whether defs and uses were originally XMM operands
            bool orig_def_is_xmm = false;
            if (!inst->defs.empty()) {
                if (inst->defs[0].is_vreg() && inst->defs[0].vreg_val.is_valid() && inst->defs[0].vreg_val.id < fn_.vreg_table.size()) {
                    orig_def_is_xmm = fn_.get_vreg_info(inst->defs[0].vreg_val).vreg.is_xmm();
                } else if (inst->defs[0].is_preg()) {
                    orig_def_is_xmm = inst->defs[0].preg_val.is_xmm();
                }
            }

            orig_use_is_xmm.assign(inst->uses.size(), 0);
            for (size_t i = 0; i < inst->uses.size(); ++i) {
                if (inst->uses[i].is_vreg() && inst->uses[i].vreg_val.is_valid() && inst->uses[i].vreg_val.id < fn_.vreg_table.size()) {
                    orig_use_is_xmm[i] = fn_.get_vreg_info(inst->uses[i].vreg_val).vreg.is_xmm();
                } else if (inst->uses[i].is_preg()) {
                    orig_use_is_xmm[i] = inst->uses[i].preg_val.is_xmm();
                }
            }

            // The values the operands name, for the diagnostic's tags.
            const VReg def_vreg = !inst->defs.empty() && inst->defs[0].is_vreg() ? inst->defs[0].vreg_val : VReg{};
            orig_use_vregs.assign(shuffle_marks_wanted() ? inst->uses.size() : 0, VReg{});
            for (size_t i = 0; i < orig_use_vregs.size(); ++i) {
                if (inst->uses[i].is_vreg()) orig_use_vregs[i] = inst->uses[i].vreg_val;
            }

            // Rewrite defs and uses
            try {
                for (size_t i = 0; i < inst->defs.size(); ++i) {
                    resolve_operand(inst->defs[i]);
                }
                for (size_t i = 0; i < inst->uses.size(); ++i) {
                    resolve_operand(inst->uses[i]);
                }
            } catch (const std::logic_error& e) {
                throw std::logic_error(std::string(e.what()) + " (instruction `" + to_string(*inst) +
                                       "` in block " + block->name + ")");
            }

            // The registers the instruction names after allocation: no
            // scratch may be one of them.
            uint32_t named[2] = {0, 0};
            auto name = [&](const PReg& r) {
                if (r.is_valid() && r.code < 32) named[r.is_gpr() ? 0 : 1] |= 1u << r.code;
            };
            auto collect_named = [&](const auto& list) {
                for (const auto& op : list) {
                    if (op.is_preg()) name(op.preg_val);
                    else if (op.is_mem()) {
                        name(op.mem_val.base_preg);
                        name(op.mem_val.index_preg);
                    }
                }
            };
            collect_named(inst->defs);
            collect_named(inst->uses);
            auto is_named = [&](const PReg& r) {
                return r.is_valid() && r.code < 32 && ((named[r.is_gpr() ? 0 : 1] >> r.code) & 1u);
            };

            // A keep_alive's use is satisfied wherever the value lives, a
            // spill slot included, so it takes no reload.
            if (inst->opcode == LirOpcode::Safepoint || inst->opcode == LirOpcode::ParallelCopy ||
                inst->opcode == LirOpcode::KeepAlive) {
                rewritten.push_back(std::move(inst));
                continue;
            }

            bool def_is_mem = !inst->defs.empty() && (inst->defs[0].is_mem() || inst->defs[0].is_spill_slot());
            bool use_is_mem = !inst->uses.empty() && (inst->uses[0].is_mem() || inst->uses[0].is_spill_slot());

            // A full-width copy between a register and a spill slot is itself
            // the store or the reload: `slot = mov reg` and `reg = mov slot`
            // are one instruction each, where the general path below took the
            // value through a scratch register first (two, and a scratch
            // register's write on the chain). Mov32 keeps that path: its
            // store is widened to the whole slot, which needs the zero-extended
            // copy only the scratch holds.
            if (const auto direct = direct_slot_copy(*inst, orig_def_is_xmm, !orig_use_is_xmm.empty() && orig_use_is_xmm[0])) {
                inst->opcode = *direct;
                rewritten.push_back(std::move(inst));
                continue;
            }

            // A constant whose value lives in a spill slot is one store of
            // an immediate, where the general path made it in a scratch
            // register and stored that (and, for the zero idiom, reloaded
            // the slot first as the idiom's operand).
            if (const auto k = slot_constant(*inst)) {
                auto store = std::make_unique<LirInst>(LirOpcode::Mov);
                store->add_def(LirOperand::slot(inst->defs[0].spill_slot, 8));
                store->add_use(LirOperand::imm(*k, 8));
                store->id = inst->id;
                store->mir_origin = inst->mir_origin;
                store->shuffle = shuffle_tag(ShuffleCause::SpillDef, def_vreg);
                rewritten.push_back(std::move(store));
                continue;
            }

            // Moves between memory / spill slots:
            if ((inst->opcode == LirOpcode::Mov || inst->opcode == LirOpcode::Mov32 ||
                 inst->opcode == LirOpcode::Movsd || inst->opcode == LirOpcode::Movss ||
                 inst->opcode == LirOpcode::Movaps) &&
                def_is_mem && use_is_mem) {
                uint8_t sz = inst->uses[0].size;
                bool is_xmm = orig_def_is_xmm || orig_use_is_xmm[0] || (inst->opcode == LirOpcode::Movsd || inst->opcode == LirOpcode::Movss ||
                               inst->opcode == LirOpcode::Movaps || inst->opcode == LirOpcode::Vmovaps ||
                               inst->opcode == LirOpcode::Vmovups || sz == 16 || sz == 32);
                PReg scratch = is_xmm ? xmm_scratches[0] : gpr_scratches[0];
                if (!is_xmm) {
                    // Take the first GPR scratch that does not conflict with either
                    // address's base/index; [0] first so a subsequent reload in the
                    // same block can reuse it via reuse_scratch_reloads.
                    scratch = gpr_scratches[0];
                    for (PReg c : gpr_scratches) {
                        bool conflict = false;
                        if (inst->defs[0].is_mem() && (inst->defs[0].mem_val.base_preg == c || inst->defs[0].mem_val.index_preg == c)) conflict = true;
                        if (inst->uses[0].is_mem() && (inst->uses[0].mem_val.base_preg == c || inst->uses[0].mem_val.index_preg == c)) conflict = true;
                        if (!conflict) {
                            scratch = c;
                            break;
                        }
                    }
                }

                LirOpcode op = is_xmm ? ((sz == 32) ? LirOpcode::Vmovups : ((sz == 16) ? LirOpcode::Movaps : ((sz == 4) ? LirOpcode::Movss : LirOpcode::Movsd)))
                                      : ((sz == 4) ? LirOpcode::Mov32 : LirOpcode::Mov);
                auto load_scratch = std::make_unique<LirInst>(op);
                load_scratch->shuffle = inst->shuffle;
                if (load_scratch->shuffle == 0 && inst->uses[0].is_spill_slot() && !orig_use_vregs.empty()) {
                    load_scratch->shuffle = shuffle_tag(ShuffleCause::Reload, orig_use_vregs[0]);
                }
                load_scratch->add_def(LirOperand::preg(scratch, sz));
                load_scratch->add_use(inst->uses[0]);
                rewritten.push_back(std::move(load_scratch));

                // The 32-bit load zero-extended the value; a spill slot gets
                // all of it (see the spilled-def write-back below). A real
                // memory destination keeps the instruction's width.
                const bool widen = !is_xmm && sz == 4 && inst->defs[0].is_spill_slot();
                auto store_scratch = std::make_unique<LirInst>(widen ? LirOpcode::Mov : op);
                store_scratch->shuffle = inst->shuffle;
                if (store_scratch->shuffle == 0 && inst->defs[0].is_spill_slot()) {
                    store_scratch->shuffle = shuffle_tag(ShuffleCause::SpillDef, def_vreg);
                }
                store_scratch->add_def(widen ? LirOperand::slot(inst->defs[0].spill_slot, 8) : inst->defs[0]);
                store_scratch->add_use(LirOperand::preg(scratch, widen ? uint8_t{8} : sz));
                rewritten.push_back(std::move(store_scratch));
                save_moves(scratch, at, rewritten, inst_start);
                continue;
            }

            // Whether spilled use i is reloaded into an XMM scratch.
            auto use_is_xmm = [&](size_t i) {
                const uint8_t sz = inst->uses[i].size;
                bool is_xmm_use = (i < orig_use_is_xmm.size()) ? orig_use_is_xmm[i] : false;
                if (!is_xmm_use) {
                    if (inst->opcode == LirOpcode::Pinsrb || inst->opcode == LirOpcode::Pinsrw ||
                        inst->opcode == LirOpcode::Pinsrd || inst->opcode == LirOpcode::Pinsrq) {
                        is_xmm_use = (i == 0);
                    } else if (inst->opcode == LirOpcode::Movd_xg || inst->opcode == LirOpcode::Movq_xg ||
                               inst->opcode == LirOpcode::Cvtsi2sd || inst->opcode == LirOpcode::Cvtsi2sd32 ||
                               inst->opcode == LirOpcode::Cvtsi2ss || inst->opcode == LirOpcode::Cvtsi2ss32) {
                        is_xmm_use = false;
                    } else if (inst->opcode == LirOpcode::Cvttsd2si || inst->opcode == LirOpcode::Cvttsd2si32 ||
                               inst->opcode == LirOpcode::Cvttss2si || inst->opcode == LirOpcode::Cvttss2si32 ||
                               inst->opcode == LirOpcode::Movq_gx || inst->opcode == LirOpcode::Movd_gx ||
                               inst->opcode == LirOpcode::Pextrb || inst->opcode == LirOpcode::Pextrw ||
                               inst->opcode == LirOpcode::Pextrd || inst->opcode == LirOpcode::Pextrq ||
                               inst->opcode == LirOpcode::Extractps ||
                               inst->opcode == LirOpcode::Vpmovmskb || inst->opcode == LirOpcode::Vany8 ||
                               inst->opcode == LirOpcode::Vany16 ||
                               inst->opcode == LirOpcode::Vmovmskps || inst->opcode == LirOpcode::Vmovmskpd) {
                        is_xmm_use = true;
                    } else {
                        is_xmm_use = is_xmm_opcode(inst->opcode) || sz == 16 || sz == 32;
                    }
                }
                return is_xmm_use;
            };

            bool has_spill_def = !inst->defs.empty() && inst->defs[0].is_spill_slot();

            // Other instructions with spill def or spill uses
            LirOperand original_spill_def;
            PReg def_scratch;
            bool is_xmm_def = false;

            if (has_spill_def) {
                original_spill_def = inst->defs[0];
                uint8_t sz = original_spill_def.size;
                is_xmm_def = orig_def_is_xmm || is_xmm_opcode(inst->opcode) || sz == 16 || sz == 32;
                if (inst->is_call()) {
                    def_scratch = is_xmm_def ? (is_aarch64 ? PReg::aarch64_fpr(brass::aarch64::FPR::V0) : PReg::xmm(XMM::XMM0))
                                             : (is_aarch64 ? PReg::aarch64_gpr(brass::aarch64::GPR::X0) : PReg::gpr(GPR::RAX));
                } else if (is_xmm_def) {
                    // Take the scratch after those the uses take (the loop below
                    // takes them first, in the same order), so the instruction
                    // needs no more scratches than it has operands to spill.
                    scratch_slots.clear();
                    for (size_t i = 0; i < inst->uses.size(); ++i) {
                        const LirOperand& u = inst->uses[i];
                        if (!u.is_spill_slot() || u.spill_slot == original_spill_def.spill_slot || !use_is_xmm(i)) continue;
                        if (std::find(scratch_slots.begin(), scratch_slots.end(), u.spill_slot) == scratch_slots.end()) scratch_slots.push_back(u.spill_slot);
                    }
                    size_t skip = scratch_slots.size();
                    for (PReg r : xmm_scratches) {
                        if (is_named(r)) continue;
                        if (skip-- == 0) { def_scratch = r; break; }
                    }
                    if (!def_scratch.is_valid()) {
                        throw std::runtime_error("Insufficient XMM scratch registers for a spilled definition");
                    }
                } else {
                    // Take the scratch after those the uses take (the loop below
                    // takes them first, in the same order), so the instruction
                    // needs no more scratches than it has GPR operands to spill.
                    scratch_slots.clear();
                    for (size_t i = 0; i < inst->uses.size(); ++i) {
                        const LirOperand& u = inst->uses[i];
                        if (!u.is_spill_slot() || u.spill_slot == original_spill_def.spill_slot || use_is_xmm(i)) continue;
                        if (std::find(scratch_slots.begin(), scratch_slots.end(), u.spill_slot) == scratch_slots.end()) scratch_slots.push_back(u.spill_slot);
                    }
                    size_t skip = scratch_slots.size();
                    for (PReg r : gpr_scratches) {
                        if ((base_reloaded && r == base_scratch_reg) || (idx_reloaded && r == idx_scratch_reg) ||
                            is_named(r)) {
                            continue;
                        }
                        if (skip-- == 0) { def_scratch = r; break; }
                    }
                    if (!def_scratch.is_valid()) {
                        throw std::runtime_error("Insufficient scratch registers for a spilled definition");
                    }
                }

                // If instruction reads from def (e.g. add dst, src), load initial value of def into scratch
                const bool self_idiom = inst->ignores_uses();
                bool reads_def = false;
                for (size_t i = 0; i < inst->uses.size(); ++i) {
                    if (inst->uses[i].is_spill_slot() && inst->uses[i].spill_slot == original_spill_def.spill_slot) {
                        reads_def = true;
                        inst->uses[i] = LirOperand::preg(def_scratch, sz);
                    }
                }

                if (reads_def && !self_idiom) {
                    LirOpcode load_op = is_xmm_def ? ((sz == 32) ? LirOpcode::Vmovups : ((sz == 16) ? LirOpcode::Movaps : ((sz == 4) ? LirOpcode::Movss : LirOpcode::Movsd)))
                                                   : ((sz == 4) ? LirOpcode::Mov32 : LirOpcode::Mov);
                    auto load_def = std::make_unique<LirInst>(load_op);
                    load_def->shuffle = shuffle_tag(ShuffleCause::Reload, def_vreg);
                    load_def->add_def(LirOperand::preg(def_scratch, sz));
                    load_def->add_use(original_spill_def);
                    rewritten.push_back(std::move(load_def));
                }

                inst->defs[0] = LirOperand::preg(def_scratch, sz);
            }

            // Handle any remaining spill uses with scratch registers:
            // GPR: R10/R11/R15/R14 (x64) or X14/X15/X12/X13 (AArch64)
            // XMM: XMM14/XMM15/XMM13/XMM12 (x64) or V28/V29/V26/V27 (AArch64)
            orig_slot_indices.assign(inst->uses.size(), -1);
            for (size_t i = 0; i < inst->uses.size(); ++i) {
                if (inst->uses[i].is_spill_slot()) {
                    orig_slot_indices[i] = inst->uses[i].spill_slot;
                }
            }

            busy_registers.clear();
            if (base_reloaded) {
                busy_registers.push_back(base_scratch_reg);
            }
            if (idx_reloaded) {
                busy_registers.push_back(idx_scratch_reg);
            }
            if (has_spill_def) {
                busy_registers.push_back(def_scratch);
            }
            for (const PReg* list : {gpr_scratches, xmm_scratches}) {
                for (size_t k = 0; k < 4; ++k) {
                    if (is_named(list[k])) busy_registers.push_back(list[k]);
                }
            }

            assigned_use_scratches.clear();

            // A guard exit (x64 and AArch64 alike) copies each state value
            // from wherever it lives (its spill slot is frame-pointer
            // relative), so spilled state needs no scratch: any number of
            // values can be spilled.
            const bool uses_read_from_memory = inst->opcode == LirOpcode::GuardExit;
            // Decided after the spilled def took its scratch, so the def is a
            // register here and the last use is the only memory operand.
            const bool last_use_in_place = !is_aarch64 && reads_last_use_from_slot(*inst);

            for (size_t i = 0; i < inst->uses.size(); ++i) {
                if (last_use_in_place && i + 1 == inst->uses.size()) continue;
                if (inst->uses[i].is_spill_slot() && !uses_read_from_memory) {
                    uint8_t sz = inst->uses[i].size;
                    const bool is_xmm_use = use_is_xmm(i);
                    int32_t slot = inst->uses[i].spill_slot;

                    // Check if this same slot was already loaded for a previous use
                    PReg use_scratch{};
                    bool already_loaded = false;
                    for (size_t j = 0; j < i; ++j) {
                        if (orig_slot_indices[j] == slot && inst->uses[j].is_preg()) {
                            use_scratch = inst->uses[j].preg_val;
                            already_loaded = true;
                            break;
                        }
                    }

                    if (!already_loaded) {
                        bool found = false;
                        if (is_xmm_use) {
                            for (PReg s : xmm_scratches) {
                                if (!s.is_valid()) continue;
                                bool is_busy = false;
                                for (PReg b : busy_registers) {
                                    if (s == b) { is_busy = true; break; }
                                }
                                for (PReg a : assigned_use_scratches) {
                                    if (s == a) { is_busy = true; break; }
                                }
                                if (!is_busy) {
                                    use_scratch = s;
                                    found = true;
                                    break;
                                }
                            }
                        } else {
                            for (PReg s : gpr_scratches) {
                                if (!s.is_valid()) continue;
                                bool is_busy = false;
                                for (PReg b : busy_registers) {
                                    if (s == b) { is_busy = true; break; }
                                }
                                for (PReg a : assigned_use_scratches) {
                                    if (s == a) { is_busy = true; break; }
                                }
                                if (!is_busy) {
                                    use_scratch = s;
                                    found = true;
                                    break;
                                }
                            }
                        }
                        if (!found) {
                            throw std::runtime_error("Insufficient scratch registers for spilled operands: scratch conflict or reuse");
                        }
                        for ([[maybe_unused]] PReg b : busy_registers) {
                            assert(use_scratch != b && "Scratch register clobbers a busy register (base, idx, or def)!");
                        }
                        for ([[maybe_unused]] PReg a : assigned_use_scratches) {
                            assert(use_scratch != a && "Scratch register reused within same instruction use list!");
                        }
                        assigned_use_scratches.push_back(use_scratch);

                        LirOpcode load_op = is_xmm_use ? ((sz == 32) ? LirOpcode::Vmovups : ((sz == 16) ? LirOpcode::Movaps : ((sz == 4) ? LirOpcode::Movss : LirOpcode::Movsd)))
                                                       : ((sz == 4) ? LirOpcode::Mov32 : LirOpcode::Mov);
                        auto load_use = std::make_unique<LirInst>(load_op);
                        if (i < orig_use_vregs.size()) load_use->shuffle = shuffle_tag(ShuffleCause::Reload, orig_use_vregs[i]);
                        load_use->add_def(LirOperand::preg(use_scratch, sz));
                        load_use->add_use(inst->uses[i]);
                        rewritten.push_back(std::move(load_use));
                    }

                    inst->uses[i] = LirOperand::preg(use_scratch, sz);
                }
            }

            if (is_aarch64) note_aarch64_emitter_scratch(*inst);
            else note_x64_emitter_scratch(*inst, fn_.x64_avx);
            rewritten.push_back(std::move(inst));

            // Write back to spill slot if def was spilled
            if (has_spill_def) {
                uint8_t sz = original_spill_def.size;
                // A 32-bit GPR operation zero-extends into the whole
                // register, and the value it defines may be 64 bits wide
                // (zext.i64 is a 32-bit move). Storing only the low half
                // would leave the slot's upper half stale; store all of it.
                if (!is_xmm_def && sz == 4) sz = 8;
                LirOpcode store_op = is_xmm_def ? ((sz == 32) ? LirOpcode::Vmovups : ((sz == 16) ? LirOpcode::Movaps : ((sz == 4) ? LirOpcode::Movss : LirOpcode::Movsd)))
                                                : ((sz == 4) ? LirOpcode::Mov32 : LirOpcode::Mov);
                auto store_back = std::make_unique<LirInst>(store_op);
                store_back->shuffle = shuffle_tag(ShuffleCause::SpillDef, def_vreg);
                store_back->add_def(LirOperand::slot(original_spill_def.spill_slot, sz));
                store_back->add_use(LirOperand::preg(def_scratch, sz));
                const LirInst* prev = rewritten.empty() ? nullptr : rewritten.back().get();
                if (prev &&
                    (((prev->opcode == LirOpcode::Movabs || prev->opcode == LirOpcode::Mov) &&
                      prev->uses.size() == 1 && prev->uses[0].is_imm_int()) ||
                     (prev->opcode == LirOpcode::Movsd && prev->uses.size() == 1 && prev->uses[0].is_imm_float()))) {
                    def_scratch_stores_.insert(store_back.get());
                }
                rewritten.push_back(std::move(store_back));
            }
            for (PReg r : assigned_use_scratches) save_moves(r, at, rewritten, inst_start);
            if (has_spill_def) save_moves(def_scratch, at, rewritten, inst_start);
        }
        if (prev_id != UINT32_MAX) emit_pending(moves_after_, prev_id);
        if (!ends_with_jmp) emit_pending(moves_at_end_, block->id);

        block->instructions.swap(rewritten);
    }
}

} // namespace brass::codegen
