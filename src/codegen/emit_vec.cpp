#include <brass/codegen/emit_context.hpp>
#include <brass/codegen/branch_threading.hpp>
#include <unordered_map>
#include <vector>
#include <stdexcept>

namespace brass::codegen {

using namespace brass::x64;

void EmitContext::emit_vec_instruction(const LirInst& inst) {
    const bool avx = fn_.x64_avx;
    switch (inst.opcode) {
        case LirOpcode::Movaps: {
            const auto& dst = inst.defs[0];
            const auto& src = inst.uses[0];
            if (dst.is_preg() && src.is_preg() && dst.preg_val == src.preg_val) {
                return;
            }
            if (dst.is_preg()) {
                XMM dst_x = dst.preg_val.as_xmm();
                if (src.is_preg()) {
                    if (avx) enc_.vmovaps128(dst_x, src.preg_val.as_xmm());
                    else enc_.movaps(dst_x, src.preg_val.as_xmm());
                } else {
                    if (avx) enc_.vmovups128(dst_x, to_mem_address(src));
                    else enc_.movups(dst_x, to_mem_address(src));
                }
            } else {
                MemAddress dst_mem = to_mem_address(dst);
                if (src.is_preg()) {
                    if (avx) enc_.vmovups128(dst_mem, src.preg_val.as_xmm());
                    else enc_.movups(dst_mem, src.preg_val.as_xmm());
                } else if (avx) {
                    enc_.vmovups128(XMM::XMM15, to_mem_address(src));
                    enc_.vmovups128(dst_mem, XMM::XMM15);
                } else {
                    enc_.movups(XMM::XMM15, to_mem_address(src));
                    enc_.movups(dst_mem, XMM::XMM15);
                }
            }
            break;
        }
        case LirOpcode::Movups: {
            const auto& dst = inst.defs[0];
            const auto& src = inst.uses[0];
            if (dst.is_preg()) {
                XMM dst_x = dst.preg_val.as_xmm();
                if (src.is_preg()) {
                    if (avx) enc_.vmovaps128(dst_x, src.preg_val.as_xmm());
                    else enc_.movups(dst_x, src.preg_val.as_xmm());
                } else {
                    if (avx) enc_.vmovups128(dst_x, to_mem_address(src));
                    else enc_.movups(dst_x, to_mem_address(src));
                }
            } else {
                MemAddress dst_mem = to_mem_address(dst);
                if (src.is_preg()) {
                    if (avx) enc_.vmovups128(dst_mem, src.preg_val.as_xmm());
                    else enc_.movups(dst_mem, src.preg_val.as_xmm());
                } else if (avx) {
                    enc_.vmovups128(XMM::XMM15, to_mem_address(src));
                    enc_.vmovups128(dst_mem, XMM::XMM15);
                } else {
                    enc_.movups(XMM::XMM15, to_mem_address(src));
                    enc_.movups(dst_mem, XMM::XMM15);
                }
            }
            break;
        }
        case LirOpcode::Vmovaps: {
            const auto& dst = inst.defs[0];
            const auto& src = inst.uses[0];
            if (dst.is_preg() && src.is_preg() && dst.preg_val == src.preg_val) {
                return;
            }
            if (dst.is_preg()) {
                XMM dst_x = dst.preg_val.as_xmm();
                if (src.is_preg()) enc_.vmovaps(dst_x, src.preg_val.as_xmm());
                else enc_.vmovups(dst_x, to_mem_address(src));
            } else {
                MemAddress dst_mem = to_mem_address(dst);
                if (src.is_preg()) enc_.vmovups(dst_mem, src.preg_val.as_xmm());
                else {
                    enc_.vmovups(XMM::XMM15, to_mem_address(src));
                    enc_.vmovups(dst_mem, XMM::XMM15);
                }
            }
            break;
        }
        case LirOpcode::Vmovups: {
            const auto& dst = inst.defs[0];
            const auto& src = inst.uses[0];
            if (dst.is_preg()) {
                XMM dst_x = dst.preg_val.as_xmm();
                if (src.is_preg()) enc_.vmovups(dst_x, src.preg_val.as_xmm());
                else enc_.vmovups(dst_x, to_mem_address(src));
            } else {
                MemAddress dst_mem = to_mem_address(dst);
                if (src.is_preg()) enc_.vmovups(dst_mem, src.preg_val.as_xmm());
                else {
                    enc_.vmovups(XMM::XMM15, to_mem_address(src));
                    enc_.vmovups(dst_mem, XMM::XMM15);
                }
            }
            break;
        }
        case LirOpcode::Movd_xg: {
            XMM dst = to_xmm(inst.defs[0]);
            GPR src = to_gpr(inst.uses[0]);
            if (inst.uses[0].size == 8) enc_.movq(dst, src);
            else enc_.movd(dst, src);
            break;
        }
        case LirOpcode::Movd_gx: {
            GPR dst = to_gpr(inst.defs[0]);
            XMM src = to_xmm(inst.uses[0]);
            if (inst.defs[0].size == 8) enc_.movq(dst, src);
            else enc_.movd(dst, src);
            break;
        }

        #define EMIT_VEC_BINOP(OpcodeEnum, EncMethod)                              \
        case LirOpcode::OpcodeEnum: {                                              \
            XMM dst = to_xmm(inst.defs[0]);                                        \
            const auto& src = inst.uses.back();                                    \
            if (src.is_preg()) enc_.EncMethod(dst, to_xmm(src));                   \
            else enc_.EncMethod(dst, to_mem_address(src));                         \
            break;                                                                 \
        }

        EMIT_VEC_BINOP(Addps, addps)
        EMIT_VEC_BINOP(Subps, subps)
        EMIT_VEC_BINOP(Mulps, mulps)
        EMIT_VEC_BINOP(Divps, divps)
        EMIT_VEC_BINOP(Minps, minps)
        EMIT_VEC_BINOP(Maxps, maxps)

        EMIT_VEC_BINOP(Addpd, addpd)
        EMIT_VEC_BINOP(Subpd, subpd)
        EMIT_VEC_BINOP(Mulpd, mulpd)
        EMIT_VEC_BINOP(Divpd, divpd)
        EMIT_VEC_BINOP(Minpd, minpd)
        EMIT_VEC_BINOP(Maxpd, maxpd)

        EMIT_VEC_BINOP(Paddb, paddb)
        EMIT_VEC_BINOP(Psubb, psubb)
        EMIT_VEC_BINOP(Pminsb, pminsb)
        EMIT_VEC_BINOP(Pmaxsb, pmaxsb)
        EMIT_VEC_BINOP(Paddw, paddw)
        EMIT_VEC_BINOP(Psubw, psubw)
        EMIT_VEC_BINOP(Pmullw, pmullw)
        EMIT_VEC_BINOP(Pminsw, pminsw)
        EMIT_VEC_BINOP(Pmaxsw, pmaxsw)
        EMIT_VEC_BINOP(Punpcklbw, punpcklbw)
        EMIT_VEC_BINOP(Paddd, paddd)
        EMIT_VEC_BINOP(Psubd, psubd)
        EMIT_VEC_BINOP(Pmulld, pmulld)
        EMIT_VEC_BINOP(Pminsd, pminsd)
        EMIT_VEC_BINOP(Pmaxsd, pmaxsd)

        EMIT_VEC_BINOP(Paddq, paddq)
        EMIT_VEC_BINOP(Psubq, psubq)

        EMIT_VEC_BINOP(Pand, pand)
        EMIT_VEC_BINOP(Por, por)
        EMIT_VEC_BINOP(Pxor, pxor)
        EMIT_VEC_BINOP(Pandn, pandn)
        EMIT_VEC_BINOP(Pcmpeqd, pcmpeqd)
        EMIT_VEC_BINOP(Xorps, xorps)

        #undef EMIT_VEC_BINOP

        #define EMIT_AVX2_BINOP(OpcodeEnum, EncMethod)                              \
        case LirOpcode::OpcodeEnum: {                                              \
            XMM dst = to_xmm(inst.defs[0]);                                        \
            XMM src1 = to_xmm(inst.uses[0]);                                       \
            const auto& src2 = (inst.uses.size() > 1) ? inst.uses[1] : inst.uses[0]; \
            if (src2.is_preg()) enc_.EncMethod(dst, src1, to_xmm(src2));           \
            else enc_.EncMethod(dst, src1, to_mem_address(src2));                  \
            break;                                                                 \
        }

        EMIT_AVX2_BINOP(Vaddps, vaddps)
        EMIT_AVX2_BINOP(Vsubps, vsubps)
        EMIT_AVX2_BINOP(Vmulps, vmulps)
        EMIT_AVX2_BINOP(Vdivps, vdivps)
        EMIT_AVX2_BINOP(Vminps, vminps)
        EMIT_AVX2_BINOP(Vmaxps, vmaxps)
        EMIT_AVX2_BINOP(Vaddpd, vaddpd)
        EMIT_AVX2_BINOP(Vsubpd, vsubpd)
        EMIT_AVX2_BINOP(Vmulpd, vmulpd)
        EMIT_AVX2_BINOP(Vdivpd, vdivpd)
        EMIT_AVX2_BINOP(Vminpd, vminpd)
        EMIT_AVX2_BINOP(Vmaxpd, vmaxpd)
        EMIT_AVX2_BINOP(Vpaddd, vpaddd)
        EMIT_AVX2_BINOP(Vpsubd, vpsubd)
        EMIT_AVX2_BINOP(Vpmulld, vpmulld)
        EMIT_AVX2_BINOP(Vpaddq, vpaddq)
        EMIT_AVX2_BINOP(Vpsubq, vpsubq)
        EMIT_AVX2_BINOP(Vandps, vandps)
        EMIT_AVX2_BINOP(Vorps, vorps)
        EMIT_AVX2_BINOP(Vxorps, vxorps)
        EMIT_AVX2_BINOP(Vandpd, vandpd)
        EMIT_AVX2_BINOP(Vorpd, vorpd)
        EMIT_AVX2_BINOP(Vxorpd, vxorpd)
        EMIT_AVX2_BINOP(Vpand, vpand)
        EMIT_AVX2_BINOP(Vpor, vpor)
        EMIT_AVX2_BINOP(Vpxor, vpxor)

        #undef EMIT_AVX2_BINOP

        case LirOpcode::Vsqrtps:
        case LirOpcode::Vsqrtpd: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            const bool ps = inst.opcode == LirOpcode::Vsqrtps;
            if (src.is_preg()) {
                if (ps) enc_.vsqrtps(dst, to_xmm(src));
                else enc_.vsqrtpd(dst, to_xmm(src));
            } else {
                if (ps) enc_.vsqrtps(dst, to_mem_address(src));
                else enc_.vsqrtpd(dst, to_mem_address(src));
            }
            break;
        }

        case LirOpcode::Vextractf128:
            enc_.vextractf128(to_xmm(inst.defs[0]), to_xmm(inst.uses[0]),
                              static_cast<uint8_t>(inst.uses.back().imm_int));
            break;
        case LirOpcode::Vinsertf128:
            enc_.vinsertf128(to_xmm(inst.defs[0]), to_xmm(inst.uses[0]), to_xmm(inst.uses[1]),
                             static_cast<uint8_t>(inst.uses.back().imm_int));
            break;

        #define EMIT_AVX2_BROADCAST(OpcodeEnum, EncMethod)                         \
        case LirOpcode::OpcodeEnum: {                                              \
            XMM dst = to_xmm(inst.defs[0]);                                        \
            const auto& src = inst.uses[0];                                        \
            if (src.is_preg()) enc_.EncMethod(dst, to_xmm(src));                   \
            else enc_.EncMethod(dst, to_mem_address(src));                         \
            break;                                                                 \
        }

        EMIT_AVX2_BROADCAST(Vbroadcastss, vbroadcastss)
        EMIT_AVX2_BROADCAST(Vbroadcastsd, vbroadcastsd)
        EMIT_AVX2_BROADCAST(Vpbroadcastd, vpbroadcastd)
        EMIT_AVX2_BROADCAST(Vpbroadcastq, vpbroadcastq)

        #undef EMIT_AVX2_BROADCAST

        #define EMIT_FMA_VEC(OpcodeEnum, EncMethod)                                \
        case LirOpcode::OpcodeEnum: {                                              \
            XMM dst = to_xmm(inst.defs[0]);                                        \
            size_t s2_idx = (inst.uses.size() >= 3) ? 1 : 0;                      \
            size_t s3_idx = (inst.uses.size() >= 3) ? 2 : 1;                      \
            XMM src2 = to_xmm(inst.uses[s2_idx]);                                  \
            const auto& src3 = inst.uses[s3_idx];                                  \
            bool is_256 = (inst.defs[0].size == 32);                               \
            if (src3.is_preg()) enc_.EncMethod(dst, src2, to_xmm(src3), is_256);   \
            else enc_.EncMethod(dst, src2, to_mem_address(src3), is_256);          \
            break;                                                                 \
        }

        EMIT_FMA_VEC(Vfmadd213ps, vfmadd213ps)
        EMIT_FMA_VEC(Vfmadd231ps, vfmadd231ps)
        EMIT_FMA_VEC(Vfmadd213pd, vfmadd213pd)
        EMIT_FMA_VEC(Vfmadd231pd, vfmadd231pd)

        #undef EMIT_FMA_VEC

        #define EMIT_FMA_SCALAR(OpcodeEnum, EncMethod)                             \
        case LirOpcode::OpcodeEnum: {                                              \
            XMM dst = to_xmm(inst.defs[0]);                                        \
            size_t s2_idx = (inst.uses.size() >= 3) ? 1 : 0;                      \
            size_t s3_idx = (inst.uses.size() >= 3) ? 2 : 1;                      \
            XMM src2 = to_xmm(inst.uses[s2_idx]);                                  \
            const auto& src3 = inst.uses[s3_idx];                                  \
            if (src3.is_preg()) enc_.EncMethod(dst, src2, to_xmm(src3));           \
            else enc_.EncMethod(dst, src2, to_mem_address(src3));                  \
            break;                                                                 \
        }

        EMIT_FMA_SCALAR(Vfmadd213ss, vfmadd213ss)
        EMIT_FMA_SCALAR(Vfmadd231ss, vfmadd231ss)
        EMIT_FMA_SCALAR(Vfmadd213sd, vfmadd213sd)
        EMIT_FMA_SCALAR(Vfmadd231sd, vfmadd231sd)

        #undef EMIT_FMA_SCALAR

        case LirOpcode::Sqrtps: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_preg()) enc_.sqrtps(dst, to_xmm(src));
            else enc_.sqrtps(dst, to_mem_address(src));
            break;
        }
        case LirOpcode::Sqrtpd: {
            XMM dst = to_xmm(inst.defs[0]);
            const auto& src = inst.uses.back();
            if (src.is_preg()) enc_.sqrtpd(dst, to_xmm(src));
            else enc_.sqrtpd(dst, to_mem_address(src));
            break;
        }

        case LirOpcode::Psllw: {
            enc_.psllw(to_xmm(inst.defs[0]), static_cast<uint8_t>(inst.uses.back().imm_int));
            break;
        }
        case LirOpcode::Psrlw: {
            enc_.psrlw(to_xmm(inst.defs[0]), static_cast<uint8_t>(inst.uses.back().imm_int));
            break;
        }
        case LirOpcode::Psraw: {
            enc_.psraw(to_xmm(inst.defs[0]), static_cast<uint8_t>(inst.uses.back().imm_int));
            break;
        }
        case LirOpcode::Pslld: {
            XMM dst = to_xmm(inst.defs[0]);
            uint8_t imm = static_cast<uint8_t>(inst.uses.back().imm_int);
            enc_.pslld(dst, imm);
            break;
        }
        case LirOpcode::Psrad: {
            enc_.psrad(to_xmm(inst.defs[0]), static_cast<uint8_t>(inst.uses.back().imm_int));
            break;
        }
        case LirOpcode::Psllq: {
            XMM dst = to_xmm(inst.defs[0]);
            uint8_t imm = static_cast<uint8_t>(inst.uses.back().imm_int);
            enc_.psllq(dst, imm);
            break;
        }
        case LirOpcode::Shufps: {
            XMM dst = to_xmm(inst.defs[0]);
            XMM src0 = to_xmm(inst.uses[0]);
            XMM src1 = to_xmm(inst.uses[1]);
            uint8_t imm = static_cast<uint8_t>(inst.uses.back().imm_int);
            if (dst != src0) {
                enc_.movaps(dst, src0);
            }
            enc_.shufps(dst, src1, imm);
            break;
        }
        case LirOpcode::Shufpd: {
            XMM dst = to_xmm(inst.defs[0]);
            XMM src0 = to_xmm(inst.uses[0]);
            XMM src1 = to_xmm(inst.uses[1]);
            uint8_t imm = static_cast<uint8_t>(inst.uses.back().imm_int);
            if (dst != src0) {
                enc_.movaps(dst, src0);
            }
            enc_.shufpd(dst, src1, imm);
            break;
        }
        case LirOpcode::Pshufd: {
            XMM dst = to_xmm(inst.defs[0]);
            XMM src = to_xmm(inst.uses[1]);
            uint8_t imm = static_cast<uint8_t>(inst.uses.back().imm_int);
            enc_.pshufd(dst, src, imm);
            break;
        }
        case LirOpcode::Pshuflw: {
            enc_.pshuflw(to_xmm(inst.defs[0]), to_xmm(inst.uses[1]),
                         static_cast<uint8_t>(inst.uses.back().imm_int));
            break;
        }
        case LirOpcode::Movddup: {
            XMM dst = to_xmm(inst.defs[0]);
            XMM src = to_xmm(inst.uses.back());
            enc_.movddup(dst, src);
            break;
        }
        case LirOpcode::Pinsrb: {
            enc_.pinsrb(to_xmm(inst.defs[0]), to_gpr(inst.uses[1]),
                        static_cast<uint8_t>(inst.uses.back().imm_int));
            break;
        }
        case LirOpcode::Pextrb: {
            enc_.pextrb(to_gpr(inst.defs[0]), to_xmm(inst.uses[0]),
                        static_cast<uint8_t>(inst.uses.back().imm_int));
            break;
        }
        case LirOpcode::Pinsrw: {
            enc_.pinsrw(to_xmm(inst.defs[0]), to_gpr(inst.uses[1]),
                        static_cast<uint8_t>(inst.uses.back().imm_int));
            break;
        }
        case LirOpcode::Pextrw: {
            enc_.pextrw(to_gpr(inst.defs[0]), to_xmm(inst.uses[0]),
                        static_cast<uint8_t>(inst.uses.back().imm_int));
            break;
        }
        case LirOpcode::Pinsrd: {
            XMM dst = to_xmm(inst.defs[0]);
            GPR src = to_gpr(inst.uses[1]);
            uint8_t lane = static_cast<uint8_t>(inst.uses.back().imm_int);
            enc_.pinsrd(dst, src, lane);
            break;
        }
        case LirOpcode::Pextrd: {
            GPR dst = to_gpr(inst.defs[0]);
            XMM src = to_xmm(inst.uses[0]);
            uint8_t lane = static_cast<uint8_t>(inst.uses.back().imm_int);
            enc_.pextrd(dst, src, lane);
            break;
        }
        case LirOpcode::Pinsrq: {
            XMM dst = to_xmm(inst.defs[0]);
            GPR src = to_gpr(inst.uses[1]);
            uint8_t lane = static_cast<uint8_t>(inst.uses.back().imm_int);
            enc_.pinsrq(dst, src, lane);
            break;
        }
        case LirOpcode::Pextrq: {
            GPR dst = to_gpr(inst.defs[0]);
            XMM src = to_xmm(inst.uses[0]);
            uint8_t lane = static_cast<uint8_t>(inst.uses.back().imm_int);
            enc_.pextrq(dst, src, lane);
            break;
        }
        case LirOpcode::Insertps: {
            XMM dst = to_xmm(inst.defs[0]);
            XMM src = to_xmm(inst.uses[1]);
            uint8_t imm = static_cast<uint8_t>(inst.uses.back().imm_int);
            enc_.insertps(dst, src, imm);
            break;
        }
        case LirOpcode::Extractps: {
            GPR dst = to_gpr(inst.defs[0]);
            XMM src = to_xmm(inst.uses[0]);
            uint8_t lane = static_cast<uint8_t>(inst.uses.back().imm_int);
            enc_.extractps(dst, src, lane);
            break;
        }
        default:
            throw_unsupported("x64 emit (vector)", to_string(inst.opcode));
    }
}

namespace {

bool is_vex256_op(LirOpcode op) {
    switch (op) {
        case LirOpcode::Vmovaps: case LirOpcode::Vmovups:
        case LirOpcode::Vaddps: case LirOpcode::Vsubps: case LirOpcode::Vmulps:
        case LirOpcode::Vdivps: case LirOpcode::Vminps: case LirOpcode::Vmaxps:
        case LirOpcode::Vaddpd: case LirOpcode::Vsubpd: case LirOpcode::Vmulpd:
        case LirOpcode::Vdivpd: case LirOpcode::Vminpd: case LirOpcode::Vmaxpd:
        case LirOpcode::Vsqrtps: case LirOpcode::Vsqrtpd:
        case LirOpcode::Vextractf128: case LirOpcode::Vinsertf128:
        case LirOpcode::Vpaddd: case LirOpcode::Vpsubd: case LirOpcode::Vpmulld:
        case LirOpcode::Vpaddq: case LirOpcode::Vpsubq:
        case LirOpcode::Vandps: case LirOpcode::Vorps: case LirOpcode::Vxorps:
        case LirOpcode::Vandpd: case LirOpcode::Vorpd: case LirOpcode::Vxorpd:
        case LirOpcode::Vpand: case LirOpcode::Vpor: case LirOpcode::Vpxor:
        case LirOpcode::Vbroadcastss: case LirOpcode::Vbroadcastsd:
        case LirOpcode::Vpbroadcastd: case LirOpcode::Vpbroadcastq:
            return true;
        default:
            return false;
    }
}

bool inst_uses_256(const LirInst& inst) {
    if (is_vex256_op(inst.opcode)) return true;
    for (const auto& op : inst.defs) if (op.size == 32) return true;
    for (const auto& op : inst.uses) if (op.size == 32) return true;
    return false;
}

bool inst_uses_xmm_128(const LirInst& inst) {
    if (inst_uses_256(inst)) return false;
    for (const auto& op : inst.defs) {
        if (op.is_preg() && op.preg_val.is_xmm()) return true;
    }
    for (const auto& op : inst.uses) {
        if (op.is_preg() && op.preg_val.is_xmm()) return true;
    }
    return false;
}

bool inst_is_call(const LirInst& inst) {
    return inst.opcode == LirOpcode::Call || inst.opcode == LirOpcode::CallIndirect;
}

} // namespace

// Place vzeroupper at blocks where control leaves a 256-bit AVX2 region into
// scalar/SSE code with no live YMM upper halves. Works at any loop depth
// (e.g., an inner vectorized loop inside an outer loop followed by a scalar
// loop) while skipping headers/latches that stay inside the 256-bit loop.
std::vector<uint8_t> EmitContext::compute_vzeroupper_blocks(const LirFunction& fn, const BranchThreading& threading) {
    const size_t n = fn.blocks.size();
    std::vector<uint8_t> emit(n, 0);
    if (n <= 1) return emit;

    std::unordered_map<uint32_t, size_t> id_to_idx;
    id_to_idx.reserve(n);
    std::vector<uint8_t> uses_256(n, 0);
    std::vector<uint8_t> dirties_exit(n, 0);
    std::vector<uint8_t> clears_entry(n, 0);
    std::vector<uint8_t> sse_before_clean(n, 0);
    std::vector<uint16_t> gen_256(n, 0);
    std::vector<uint16_t> kill_256(n, 0);

    for (size_t i = 0; i < n; ++i) {
        const auto& blk = fn.blocks[i];
        if (!blk) continue;
        id_to_idx[blk->id] = i;

        bool saw_256_or_call_or_ret = false;
        bool dirty = false;
        bool cleared = false;
        for (const auto& inst_ptr : blk->instructions) {
            const LirInst& inst = *inst_ptr;
            if (inst_uses_256(inst)) {
                uses_256[i] = 1;
                dirty = true;
                cleared = false;
                saw_256_or_call_or_ret = true;
            } else if (inst_is_call(inst)) {
                // Call emission invokes clear_upper_state() before the call,
                // and the ABI returns with clean upper YMM unless returning v256
                // (handled by inst_uses_256 above).
                dirty = false;
                cleared = true;
                saw_256_or_call_or_ret = true;
            } else if (inst.opcode == LirOpcode::Ret) {
                saw_256_or_call_or_ret = true;
            } else if (!saw_256_or_call_or_ret && inst_uses_xmm_128(inst)) {
                sse_before_clean[i] = 1;
            }
        }
        dirties_exit[i] = dirty ? 1u : 0u;
        clears_entry[i] = cleared ? 1u : 0u;

        uint16_t live = 0;
        uint16_t killed = 0;
        for (size_t k = blk->instructions.size(); k-- > 0;) {
            const LirInst& inst = *blk->instructions[k];
            if (inst.opcode == LirOpcode::Ret && fn.return_type.is_v256()) live |= 1u;
            for (const auto& d : inst.defs) {
                if (d.size == 32 && d.is_preg() && d.preg_val.is_xmm() && d.preg_val.code < 16) {
                    const uint16_t bit = static_cast<uint16_t>(1u << d.preg_val.code);
                    live = static_cast<uint16_t>(live & ~bit);
                    killed = static_cast<uint16_t>(killed | bit);
                }
            }
            for (const auto& u : inst.uses) {
                if (u.size == 32 && u.is_preg() && u.preg_val.is_xmm() && u.preg_val.code < 16) {
                    live = static_cast<uint16_t>(live | (1u << u.preg_val.code));
                }
            }
        }
        gen_256[i] = live;
        kill_256[i] = killed;
    }

    std::vector<uint16_t> live_in(n, 0);
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t i = n; i-- > 0;) {
            const auto& blk = fn.blocks[i];
            if (!blk) continue;
            uint16_t live_out = 0;
            for (const LirBlock* succ : blk->successors) {
                if (!succ) continue;
                if (auto it = id_to_idx.find(succ->id); it != id_to_idx.end()) {
                    live_out = static_cast<uint16_t>(live_out | live_in[it->second]);
                }
            }
            const uint16_t new_in = static_cast<uint16_t>(gen_256[i] | (live_out & ~kill_256[i]));
            if (new_in != live_in[i]) {
                live_in[i] = new_in;
                changed = true;
            }
        }
    }

    // Blocks that stay inside a 256-bit loop without crossing scalar SSE or a call
    // (e.g. a vectorized loop header) must not emit vzeroupper on every iteration.
    std::vector<uint8_t> stays_256(n, 0);
    for (size_t i = 0; i < n; ++i) stays_256[i] = uses_256[i];
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t i = n; i-- > 0;) {
            if (stays_256[i] || sse_before_clean[i] || clears_entry[i]) continue;
            const auto& blk = fn.blocks[i];
            if (!blk) continue;
            for (const LirBlock* succ : blk->successors) {
                if (!succ || succ->loop_depth != blk->loop_depth) continue;
                if (auto it = id_to_idx.find(succ->id); it != id_to_idx.end() && stays_256[it->second]) {
                    stays_256[i] = 1;
                    changed = true;
                    break;
                }
            }
        }
    }

    // Only emit vzeroupper when scalar/128-bit XMM code is reachable before the
    // next 256-bit op, call, or return.
    std::vector<uint8_t> needs_clean(n, 0);
    for (size_t i = 0; i < n; ++i) needs_clean[i] = sse_before_clean[i];
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t i = n; i-- > 0;) {
            if (needs_clean[i] || uses_256[i] || clears_entry[i]) continue;
            const auto& blk = fn.blocks[i];
            if (!blk) continue;
            for (const LirBlock* succ : blk->successors) {
                if (!succ) continue;
                if (auto it = id_to_idx.find(succ->id); it != id_to_idx.end() && needs_clean[it->second]) {
                    needs_clean[i] = 1;
                    changed = true;
                    break;
                }
            }
        }
    }

    std::vector<uint8_t> dirty_in(n, 0);
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t i = 0; i < n; ++i) {
            const auto& blk = fn.blocks[i];
            if (!blk) continue;
            const bool bypassed = threading.skipped(i) || threading.target(blk->id) != blk->id;
            const uint8_t do_emit =
                (!bypassed && !uses_256[i] && !stays_256[i] && needs_clean[i] &&
                 live_in[i] == 0 && dirty_in[i])
                    ? 1u
                    : 0u;
            if (do_emit != emit[i]) {
                emit[i] = do_emit;
                changed = true;
            }
            const uint8_t dirty_out = (dirties_exit[i] || (dirty_in[i] && !do_emit && !clears_entry[i])) ? 1u : 0u;
            if (!dirty_out) continue;
            for (const LirBlock* succ : blk->successors) {
                if (!succ) continue;
                const uint32_t tid = threading.target(succ->id);
                if (auto it = id_to_idx.find(tid); it != id_to_idx.end()) {
                    if (!dirty_in[it->second]) {
                        dirty_in[it->second] = 1;
                        changed = true;
                    }
                }
            }
        }
    }
    return emit;
}

} // namespace brass::codegen
