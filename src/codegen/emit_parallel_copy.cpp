#include <brass/codegen/emit_context.hpp>
#include <brass/target/x64/x64_frame.hpp>
#include <algorithm>
#include <vector>
#include <cstdint>

namespace brass::codegen {

using namespace brass::x64;

void EmitContext::emit_parallel_copy(const LirInst& inst) {
    size_t n = inst.defs.size();
    if (n == 0 || n != inst.uses.size()) return;

    struct Move {
        LirOperand dst;
        LirOperand src;
        bool done = false;
    };

    auto same_loc = [](const LirOperand& a, const LirOperand& b) -> bool {
        if (a.kind != b.kind) return false;
        switch (a.kind) {
            case LirOperandKind::PReg: return a.preg_val == b.preg_val;
            case LirOperandKind::SpillSlot: return a.spill_slot == b.spill_slot;
            case LirOperandKind::LocalSlot: return a.local_offset == b.local_offset;
            case LirOperandKind::Mem: return a.mem_val == b.mem_val && a.size == b.size;
            default: return false;
        }
    };

    std::vector<Move> moves;
    for (size_t i = 0; i < n; ++i) {
        bool shadowed = false;
        for (size_t j = i + 1; j < n; ++j) {
            if (same_loc(inst.defs[i], inst.defs[j])) {
                shadowed = true;
                break;
            }
        }
        if (shadowed || same_loc(inst.defs[i], inst.uses[i])) continue;
        moves.push_back({inst.defs[i], inst.uses[i], false});
    }

    auto emit_move = [&](const LirOperand& dst, const LirOperand& src) {
        if (same_loc(dst, src)) return;
        if (dst.is_preg()) {
            if (dst.preg_val.is_gpr()) {
                GPR dst_gpr = dst.preg_val.as_gpr();
                if (src.is_preg()) {
                    if (src.preg_val.is_gpr()) {
                        GPR src_gpr = src.preg_val.as_gpr();
                        if (dst.size == 4 && src.size == 4) enc_.mov32(dst_gpr, src_gpr);
                        else enc_.mov(dst_gpr, src_gpr);
                    } else {
                        if (fn_.x64_avx) enc_.vmovq(dst_gpr, src.preg_val.as_xmm());
                        else enc_.movq(dst_gpr, src.preg_val.as_xmm());
                    }
                } else if (src.is_imm_int()) {
                    if (dst.size == 4) enc_.mov32(dst_gpr, static_cast<uint32_t>(src.imm_int));
                    else {
                        if (src.imm_int < INT32_MIN || src.imm_int > static_cast<int64_t>(UINT32_MAX)) {
                            if (emitting_cold_) stats_.cold_movabs++;
                            else stats_.hot_movabs++;
                        }
                        enc_.mov(dst_gpr, src.imm_int);
                    }
                } else {
                    if (dst.size == 4) enc_.mov32(dst_gpr, to_mem_address(src));
                    else enc_.mov(dst_gpr, to_mem_address(src));
                }
            } else {
                XMM dst_xmm = dst.preg_val.as_xmm();
                const bool avx = fn_.x64_avx;
                if (src.is_preg() && src.preg_val.is_gpr()) {
                    if (avx) enc_.vmovq(dst_xmm, src.preg_val.as_gpr());
                    else enc_.movq(dst_xmm, src.preg_val.as_gpr());
                } else if (dst.size == 32 || src.size == 32) {
                    if (src.is_preg()) enc_.vmovaps(dst_xmm, src.preg_val.as_xmm());
                    else enc_.vmovups(dst_xmm, to_mem_address(src));
                } else if (dst.size == 16 || src.size == 16) {
                    if (src.is_preg()) {
                        if (avx) enc_.vmovaps128(dst_xmm, src.preg_val.as_xmm());
                        else enc_.movaps(dst_xmm, src.preg_val.as_xmm());
                    } else {
                        if (avx) enc_.vmovups128(dst_xmm, to_mem_address(src));
                        else enc_.movups(dst_xmm, to_mem_address(src));
                    }
                } else if (src.is_preg()) {
                    // A scalar register copy: (v)movaps, not the merging movss /
                    // movsd, which would wait on dst's previous value.
                    if (avx) enc_.vmovaps128(dst_xmm, src.preg_val.as_xmm());
                    else enc_.movaps(dst_xmm, src.preg_val.as_xmm());
                } else if (dst.size == 4 && src.size == 4) {
                    if (avx) enc_.vmovss(dst_xmm, to_mem_address(src));
                    else enc_.movss(dst_xmm, to_mem_address(src));
                } else {
                    if (avx) enc_.vmovsd(dst_xmm, to_mem_address(src));
                    else enc_.movsd(dst_xmm, to_mem_address(src));
                }
            }
        } else {
            MemAddress dst_mem = to_mem_address(dst);
            // A spill slot holds a 32-bit GPR value zero-extended to all 8
            // bytes (linear_scan_rewrite's write-back does the same): its
            // reloads may be 64-bit, e.g. as an address index.
            const bool whole_slot = dst.is_spill_slot();
            if (src.is_preg()) {
                if (src.preg_val.is_gpr()) {
                    if (src.size == 4 && !whole_slot) enc_.mov32(dst_mem, src.preg_val.as_gpr());
                    else enc_.mov(dst_mem, src.preg_val.as_gpr());
                } else {
                    if (dst.size == 32 || src.size == 32) {
                        enc_.vmovups(dst_mem, src.preg_val.as_xmm());
                    } else if (dst.size == 16 || src.size == 16) {
                        if (fn_.x64_avx) enc_.vmovups128(dst_mem, src.preg_val.as_xmm());
                        else enc_.movups(dst_mem, src.preg_val.as_xmm());
                    } else if (dst.size == 4 && src.size == 4) {
                        if (fn_.x64_avx) enc_.vmovss(dst_mem, src.preg_val.as_xmm());
                        else enc_.movss(dst_mem, src.preg_val.as_xmm());
                    } else {
                        if (fn_.x64_avx) enc_.vmovsd(dst_mem, src.preg_val.as_xmm());
                        else enc_.movsd(dst_mem, src.preg_val.as_xmm());
                    }
                }
            } else if (src.is_imm_int()) {
                if (dst.size == 4) {
                    enc_.mov32(dst_mem, static_cast<int32_t>(src.imm_int));
                    if (whole_slot) {
                        MemAddress hi = dst_mem;
                        hi.disp += 4;
                        enc_.mov32(hi, 0);
                    }
                } else if (src.imm_int >= INT32_MIN && src.imm_int <= INT32_MAX) {
                    enc_.mov(dst_mem, static_cast<int32_t>(src.imm_int));
                } else {
                    // A store immediate is sign-extended from 32 bits, and
                    // R11 may hold a cycle's saved value: store two halves.
                    const uint64_t bits = static_cast<uint64_t>(src.imm_int);
                    MemAddress hi = dst_mem;
                    hi.disp += 4;
                    enc_.mov32(dst_mem, static_cast<int32_t>(static_cast<uint32_t>(bits)));
                    enc_.mov32(hi, static_cast<int32_t>(static_cast<uint32_t>(bits >> 32)));
                }
            } else {
                // Memory-to-memory move using scratch register
                MemAddress src_mem = to_mem_address(src);
                if (dst.size == 32 || src.size == 32) {
                    enc_.vmovups(XMM::XMM15, src_mem);
                    enc_.vmovups(dst_mem, XMM::XMM15);
                } else if (dst.size == 16 || src.size == 16) {
                    if (fn_.x64_avx) {
                        enc_.vmovups128(XMM::XMM15, src_mem);
                        enc_.vmovups128(dst_mem, XMM::XMM15);
                    } else {
                        enc_.movups(XMM::XMM15, src_mem);
                        enc_.movups(dst_mem, XMM::XMM15);
                    }
                } else if (dst.size == 4 && src.size == 4) {
                    enc_.mov32(GPR::R11, src_mem);   // zero-extends
                    if (whole_slot) enc_.mov(dst_mem, GPR::R11);
                    else enc_.mov32(dst_mem, GPR::R11);
                } else {
                    enc_.mov(GPR::R11, src_mem);
                    enc_.mov(dst_mem, GPR::R11);
                }
            }
        }
    };

    // A cycle's saved value must survive the moves that follow it, and a
    // memory-to-memory move goes through R11 / XMM15; so the cycle keeps
    // its value in the other reserved scratch register of the class.
    auto cycle_scratch = [](bool is_xmm) {
        return is_xmm ? PReg::xmm(XMM::XMM14) : PReg::gpr(GPR::R10);
    };

    auto peel_acyclic = [&]() -> bool {
        bool progress = false;
        for (auto& m : moves) {
            if (m.done) continue;
            bool dst_used = false;
            for (const auto& other : moves) {
                if (other.done) continue;
                if (same_loc(m.dst, other.src)) {
                    dst_used = true;
                    break;
                }
            }
            if (!dst_used) {
                emit_move(m.dst, m.src);
                m.done = true;
                progress = true;
            }
        }
        return progress;
    };

    while (true) {
        while (peel_acyclic()) {}

        size_t start_idx = SIZE_MAX;
        for (size_t i = 0; i < moves.size(); ++i) {
            if (!moves[i].done) {
                start_idx = i;
                break;
            }
        }
        if (start_idx == SIZE_MAX) break;

        // Trace permutation cycle
        std::vector<size_t> cycle;
        size_t curr = start_idx;
        while (true) {
            cycle.push_back(curr);
            size_t next_idx = SIZE_MAX;
            for (size_t i = 0; i < moves.size(); ++i) {
                if (!moves[i].done && same_loc(moves[i].dst, moves[curr].src)) {
                    next_idx = i;
                    break;
                }
            }
            if (next_idx == SIZE_MAX || next_idx == start_idx) {
                break;
            }
            auto it = std::find(cycle.begin(), cycle.end(), next_idx);
            if (it != cycle.end()) {
                cycle.erase(cycle.begin(), it);
                break;
            }
            curr = next_idx;
        }

        if (cycle.size() == 2) {
            size_t idx0 = cycle[0];
            size_t idx1 = cycle[1];
            auto& m0 = moves[idx0];
            auto& m1 = moves[idx1];

            if (m0.dst.is_preg() && m0.dst.preg_val.is_gpr() &&
                m1.dst.is_preg() && m1.dst.preg_val.is_gpr() &&
                m0.src.is_preg() && m0.src.preg_val.is_gpr() &&
                m1.src.is_preg() && m1.src.preg_val.is_gpr()) {
                GPR r0 = m0.dst.preg_val.as_gpr();
                GPR r1 = m1.dst.preg_val.as_gpr();
                if (m0.dst.size == 4 && m1.dst.size == 4) {
                    enc_.xchg32(r0, r1);
                } else {
                    enc_.xchg(r0, r1);
                }
                m0.done = true;
                m1.done = true;
            } else {
                bool is_xmm = (m0.dst.is_preg() && m0.dst.preg_val.is_xmm()) ||
                              (m1.dst.is_preg() && m1.dst.preg_val.is_xmm()) ||
                              (m0.src.is_preg() && m0.src.preg_val.is_xmm()) ||
                              (m1.src.is_preg() && m1.src.preg_val.is_xmm()) ||
                              (m0.dst.size == 16 || m0.dst.size == 32);
                PReg scratch = cycle_scratch(is_xmm);
                uint8_t sz = m0.dst.size;
                emit_move(LirOperand::preg(scratch, sz), m0.src);
                emit_move(m1.dst, m0.dst);
                emit_move(m0.dst, LirOperand::preg(scratch, sz));
                m0.done = true;
                m1.done = true;
            }
        } else if (!cycle.empty()) {
            size_t idx0 = cycle[0];
            auto& m0 = moves[idx0];
            bool is_xmm = false;
            for (size_t idx : cycle) {
                const auto& cm = moves[idx];
                if ((cm.dst.is_preg() && cm.dst.preg_val.is_xmm()) ||
                    (cm.src.is_preg() && cm.src.preg_val.is_xmm()) ||
                    cm.dst.size >= 16 || cm.src.size >= 16) {
                    is_xmm = true;
                    break;
                }
            }
            PReg scratch = cycle_scratch(is_xmm);
            // The scratch parks m0.dst's current value for the move that
            // reads it (the last in the cycle), whose width can differ from
            // m0's: an i32 edge argument and an i64 one swapping registers.
            // A 32-bit park would drop the i64 value's upper half.
            size_t last_idx = cycle.back();
            const uint8_t sz = std::max({m0.dst.size, moves[last_idx].src.size, moves[last_idx].dst.size});
            LirOperand parked = m0.dst;
            parked.size = sz;

            emit_move(LirOperand::preg(scratch, sz), parked);
            moves[last_idx].src = LirOperand::preg(scratch, sz);
        } else {
            emit_move(moves[start_idx].dst, moves[start_idx].src);
            moves[start_idx].done = true;
        }
    }
}

} // namespace brass::codegen
