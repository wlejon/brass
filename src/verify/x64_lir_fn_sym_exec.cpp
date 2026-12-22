#include "x64_lir_fn_sym_exec.hpp"
#include "x64_lir_sym_exec_state.hpp"
#include "x64_lir_sym_exec_vec.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brass::verify {

using codegen::LirBlock;
using codegen::LirFunction;
using codegen::LirInst;
using codegen::LirOpcode;
using codegen::LirOperand;
using x64::Condition;
using x64::GPR;
using namespace x64_sym_detail;

uint32_t x64_mir_type_width(Type t) {
    switch (t.kind()) {
        case TypeKind::I8:     return 8;
        case TypeKind::I16:
        case TypeKind::F16:
        case TypeKind::BF16:   return 16;
        case TypeKind::I32:
        case TypeKind::F32:    return 32;
        case TypeKind::I64:
        case TypeKind::F64:
        case TypeKind::Ptr:
        case TypeKind::GCRef:
        case TypeKind::Tagged: return 64;
        default:               return 0;
    }
}

void X64EntryInitEnv::ensure_init(BVContext& ctx) {
    if (initialized) return;
    for (size_t i = 0; i < 16; ++i) {
        gprs[i] = ctx.make_var("init_gpr_" + std::to_string(i), 64, false);
        xmms[i] = ctx.make_var("init_xmm_" + std::to_string(i), 128, false);
        xmm_q2[i] = ctx.make_var("init_ymm_q2_" + std::to_string(i), 64, false);
        xmm_q3[i] = ctx.make_var("init_ymm_q3_" + std::to_string(i), 64, false);
    }
    gprs[static_cast<size_t>(GPR::RSP)] = ctx.make_const(kLirCanonicalRbp, 64);
    gprs[static_cast<size_t>(GPR::RBP)] = ctx.make_const(kLirCanonicalRbp, 64);
    zf = ctx.make_var("init_zf", 1, false);
    cf = ctx.make_var("init_cf", 1, false);
    sf = ctx.make_var("init_sf", 1, false);
    of = ctx.make_var("init_of", 1, false);
    pf = ctx.make_var("init_pf", 1, false);
    initialized = true;
}

X64LirExecResult symbolically_execute_x64_lir(
    BVContext& ctx, const Function& mir_fn, const LirFunction& lir_fn,
    const std::vector<BVNodeId>& param_vars, InitMemEnv& init_mem, const EquivOptions& opts,
    X64EntryInitEnv* shared_entry_env,
    const std::vector<std::vector<BVNodeId>>& param_vec_vars) {

    X64LirExecResult out;
    out.completed = ctx.make_const(0, 1);
    out.trapped = ctx.make_const(0, 1);
    out.returned = ctx.make_const(0, 1);
    const Type ret_ty = mir_fn.return_type();
    uint32_t ret_w = x64_mir_type_width(ret_ty);
    out.ret_val = ret_w > 0 ? ctx.make_const(0, ret_w) : 0;
    if (ret_ty.is_v128() || ret_ty.is_v256()) {
        uint32_t ew = type_bv_width(ret_ty.element_type());
        out.ret_vec.assign(ret_ty.vector_lanes(), ctx.make_const(0, ew ? ew : 32));
    }

    if (lir_fn.blocks.empty()) {
        out.supported = false;
        out.error_msg = "LirFunction has no blocks";
        return out;
    }

    std::unordered_map<uint32_t, size_t> id_to_idx;
    for (size_t i = 0; i < lir_fn.blocks.size(); ++i) id_to_idx[lir_fn.blocks[i]->id] = i;
    std::vector<uint8_t> visited(lir_fn.blocks.size(), 0);
    std::vector<size_t> postorder;
    compute_lir_rpo(lir_fn, id_to_idx, 0, visited, postorder);
    std::reverse(postorder.begin(), postorder.end());
    std::vector<size_t> rpo_pos(lir_fn.blocks.size(), SIZE_MAX);
    for (size_t i = 0; i < postorder.size(); ++i) rpo_pos[postorder[i]] = i;

    X64EntryInitEnv local_entry_env;
    X64EntryInitEnv& entry_env = shared_entry_env ? *shared_entry_env : local_entry_env;
    entry_env.ensure_init(ctx);

    X64SymInitSlots init_slots;
    LirExecState seed;
    seed.cond = ctx.make_const(1, 1);
    seed.gprs = entry_env.gprs;
    for (size_t i = 0; i < 16; ++i) {
        seed.xmm_lo[i] = ctx.make_extract(entry_env.xmms[i], 63, 0);
        seed.xmm_hi[i] = ctx.make_extract(entry_env.xmms[i], 127, 64);
        seed.xmm_q2[i] = entry_env.xmm_q2[i];
        seed.xmm_q3[i] = entry_env.xmm_q3[i];
    }
    seed.zf = entry_env.zf; seed.cf = entry_env.cf; seed.sf = entry_env.sf;
    seed.of = entry_env.of; seed.pf = entry_env.pf;
    out.ret_gprs = entry_env.gprs;
    out.ret_xmms = entry_env.xmms;

    // Seed read-only pooled constant spill slots from LinearScanAllocator::pool_constant_slots.
    std::unordered_set<int32_t> readonly_constant_slots;
    for (const auto& [slot, imm] : lir_fn.frame.constant_slots) {
        seed.spills[slot] = ctx.make_const(static_cast<uint64_t>(imm), 64);
        readonly_constant_slots.insert(slot);
    }

    const auto& cc = lir_fn.calling_conv;
    size_t gpr_idx = 0, xmm_idx = 0;
    for (size_t i = 0; i < mir_fn.param_count(); ++i) {
        Type pt = mir_fn.param_type(i);
        if (pt.is_vector()) {
            if ((!pt.is_v128() && !pt.is_v256()) || i >= param_vec_vars.size() ||
                param_vec_vars[i].size() != pt.vector_lanes()) {
                out.supported = false;
                out.error_msg = "Unsupported or missing vector parameter in x64 LIR verifier";
                return out;
            }
            X64Vec256 pv = x64_pack_vec_lanes(ctx, pt, param_vec_vars[i]);
            if (cc.kind() == CallingConvKind::Win64) {
                if (i >= 4) {
                    out.supported = false;
                    out.error_msg = "Stack-passed vector parameter unsupported in x64 LIR verifier";
                    return out;
                }
                seed.xmm_lo[i] = pv.q[0]; seed.xmm_hi[i] = pv.q[1];
                seed.xmm_q2[i] = pv.q[2]; seed.xmm_q3[i] = pv.q[3];
            } else {
                if (xmm_idx >= cc.num_arg_xmms()) {
                    out.supported = false;
                    out.error_msg = "Stack-passed vector parameter unsupported in x64 LIR verifier";
                    return out;
                }
                size_t xi = static_cast<size_t>(cc.arg_xmm(xmm_idx++));
                seed.xmm_lo[xi] = pv.q[0]; seed.xmm_hi[xi] = pv.q[1];
                seed.xmm_q2[xi] = pv.q[2]; seed.xmm_q3[xi] = pv.q[3];
            }
            continue;
        }
        BVNodeId pv = fit_width(ctx, param_vars[i], 64, false);
        auto place_stack_arg = [&](int32_t disp) {
            BVNodeId saddr = ctx.make_const(kLirCanonicalRbp + static_cast<uint64_t>(static_cast<int64_t>(disp)), 64);
            out.stores.push_back({ctx.make_const(1, 1), saddr, 8, pv, true, true});
        };
        if (cc.kind() == CallingConvKind::Win64) {
            if (i < 4) {
                if (pt.is_float()) { seed.xmm_lo[i] = pv; seed.xmm_hi[i] = ctx.make_const(0, 64); }
                else seed.gprs[static_cast<size_t>(cc.arg_gpr(i))] = pv;
            } else {
                place_stack_arg(static_cast<int32_t>(48 + (i - 4) * 8));
            }
        } else if (pt.is_float()) {
            if (xmm_idx < cc.num_arg_xmms()) {
                size_t xi = static_cast<size_t>(cc.arg_xmm(xmm_idx++));
                seed.xmm_lo[xi] = pv; seed.xmm_hi[xi] = ctx.make_const(0, 64);
            } else {
                size_t si = (xmm_idx - cc.num_arg_xmms()) + (gpr_idx > cc.num_arg_gprs() ? (gpr_idx - cc.num_arg_gprs()) : 0);
                place_stack_arg(static_cast<int32_t>(16 + si * 8));
                xmm_idx++;
            }
        } else {
            if (gpr_idx < cc.num_arg_gprs()) {
                seed.gprs[static_cast<size_t>(cc.arg_gpr(gpr_idx++))] = pv;
            } else {
                size_t si = (gpr_idx - cc.num_arg_gprs()) + (xmm_idx > cc.num_arg_xmms() ? (xmm_idx - cc.num_arg_xmms()) : 0);
                place_stack_arg(static_cast<int32_t>(16 + si * 8));
                gpr_idx++;
            }
        }
    }

    const uint32_t max_level = opts.loop_unroll_bound;
    std::vector<std::vector<std::vector<LirExecState>>> incoming(
        max_level + 1, std::vector<std::vector<LirExecState>>(postorder.size()));
    incoming[0][0].push_back(std::move(seed));

    auto route_label = [&](size_t src_rpo, uint32_t level, BVNodeId edge_cond, uint32_t label_id,
                           const LirExecState& st) {
        if (ctx.nodes()[edge_cond].op == BVOp::Const && ctx.nodes()[edge_cond].imm == 0) return;
        auto it = id_to_idx.find(label_id);
        if (it == id_to_idx.end() || rpo_pos[it->second] == SIZE_MAX) {
            out.supported = false;
            out.error_msg = "Unknown or unreachable LIR branch target label";
            return;
        }
        size_t dst_rpo = rpo_pos[it->second];
        uint32_t dst_level = (dst_rpo <= src_rpo) ? (level + 1) : level;
        if (dst_level > max_level) { out.hit_truncation = true; return; }
        LirExecState nxt = st;
        nxt.cond = edge_cond;
        incoming[dst_level][dst_rpo].push_back(std::move(nxt));
    };

    for (uint32_t level = 0; level <= max_level; ++level) {
        for (size_t ri = 0; ri < postorder.size(); ++ri) {
            auto& edges = incoming[level][ri];
            if (edges.empty()) continue;

            LirExecState st = edges[0];
            for (size_t ei = 1; ei < edges.size(); ++ei) {
                LirExecState::merge_into(ctx, init_slots, st, edges[ei].cond, edges[ei]);
            }

            const LirBlock* bb = lir_fn.blocks[postorder[ri]].get();
            BVNodeId cur_cond = st.cond;

            auto emit_trap = [&](BVNodeId trap_c) {
                BVNodeId trap_now = ctx.make_binary(BVOp::And, cur_cond, trap_c, 1);
                out.trapped = ctx.make_binary(BVOp::Or, out.trapped, trap_now, 1);
                out.completed = ctx.make_binary(BVOp::Or, out.completed, trap_now, 1);
                cur_cond = ctx.make_binary(BVOp::And, cur_cond, ctx.make_unary(BVOp::Not, trap_c, 1), 1);
            };
            auto is_gpr_op = [](const LirOperand& op) {
                return (op.is_vreg() && op.vreg_val.is_gpr()) || (op.is_preg() && op.preg_val.is_gpr());
            };
            auto local_slot_addr = [&](int32_t off) -> BVNodeId {
                return ctx.make_const(kLirLocalSlotBase + static_cast<uint64_t>(static_cast<int64_t>(off)), 64);
            };
            auto eval_mem_addr = [&](const LirOperand& op) -> BVNodeId {
                const auto& m = op.mem_val;
                BVNodeId addr = ctx.make_const(0, 64);
                bool has = false;
                if (m.base_vreg.is_valid()) {
                    addr = st.vregs.count(m.base_vreg.id)
                        ? fit_width(ctx, st.vregs[m.base_vreg.id], 64)
                        : init_slots.get_vreg(ctx, m.base_vreg.id, 64);
                    has = true;
                } else if (m.base_preg.is_gpr()) {
                    addr = st.gprs[static_cast<size_t>(m.base_preg.as_gpr())];
                    has = true;
                }
                if (m.has_index()) {
                    BVNodeId idx_v = m.index_vreg.is_valid()
                        ? (st.vregs.count(m.index_vreg.id)
                            ? fit_width(ctx, st.vregs[m.index_vreg.id], 64)
                            : init_slots.get_vreg(ctx, m.index_vreg.id, 64))
                        : st.gprs[static_cast<size_t>(m.index_preg.as_gpr())];
                    uint64_t sc = static_cast<uint64_t>(x64::scale_value(m.scale));
                    if (sc != 1) idx_v = ctx.make_binary(BVOp::Mul, idx_v, ctx.make_const(sc, 64), 64);
                    addr = has ? ctx.make_binary(BVOp::Add, addr, idx_v, 64) : idx_v;
                    has = true;
                }
                if (m.disp != 0 || !has) {
                    BVNodeId dv = ctx.make_const(static_cast<uint64_t>(static_cast<int64_t>(m.disp)), 64);
                    addr = has ? ctx.make_binary(BVOp::Add, addr, dv, 64) : dv;
                }
                return addr;
            };
            auto read_spill = [&](int32_t slot, uint32_t w) -> BVNodeId {
                auto get_s = [&](int32_t s) {
                    auto it = st.spills.find(s);
                    return (it != st.spills.end()) ? it->second : init_slots.get_spill(ctx, s);
                };
                BVNodeId lo = get_s(slot);
                if (w <= 64) return fit_width(ctx, lo, w, false);
                if (slot <= 0) {
                    emit_trap(ctx.make_const(1, 1));
                    return ctx.make_const(0, w);
                }
                // On x64, 16-byte spill at `slot` spans physical slots `{slot (lo), slot - 1 (hi)}`.
                BVNodeId hi = get_s(slot - 1);
                return fit_width(ctx, ctx.make_concat(fit_width(ctx, hi, 64), fit_width(ctx, lo, 64)), w, false);
            };
            auto read_op = [&](const LirOperand& op, uint32_t w) -> BVNodeId {
                if (op.is_vreg()) {
                    auto it = st.vregs.find(op.vreg_val.id);
                    return fit_width(ctx, (it != st.vregs.end()) ? it->second : init_slots.get_vreg(ctx, op.vreg_val.id, w), w, false);
                }
                if (op.is_preg()) {
                    if (op.preg_val.is_gpr()) return fit_width(ctx, st.gprs[op.preg_val.code & 15u], w, false);
                    if (op.preg_val.is_xmm()) {
                        size_t xi = op.preg_val.code & 15u;
                        return (w <= 64) ? fit_width(ctx, st.xmm_lo[xi], w, false)
                                         : fit_width(ctx, ctx.make_concat(st.xmm_hi[xi], st.xmm_lo[xi]), w, false);
                    }
                }
                if (op.is_spill_slot()) return read_spill(op.spill_slot, w);
                if (op.is_imm_int()) return ctx.make_const(static_cast<uint64_t>(op.imm_int), w);
                if (op.is_imm_float()) {
                    uint64_t b = 0;
                    if (w == 32) { float f = static_cast<float>(op.imm_float); std::memcpy(&b, &f, 4); }
                    else         { double d = op.imm_float; std::memcpy(&b, &d, 8); }
                    return ctx.make_const(b, w);
                }
                if (op.is_mem()) {
                    uint32_t nb = op.size ? op.size : (w / 8);
                    BVNodeId addr = eval_mem_addr(op);
                    if (!is_local_stack_addr(ctx, addr)) out.caller_mem_accesses.push_back({cur_cond, addr});
                    return fit_width(ctx, read_memory_bv(ctx, init_mem, out.stores, addr, nb), w, false);
                }
                if (op.is_local_slot()) {
                    uint32_t nb = op.size ? op.size : std::max(1u, w / 8);
                    return fit_width(ctx, read_memory_bv(ctx, init_mem, out.stores, local_slot_addr(op.local_offset), nb), w, false);
                }
                out.supported = false;
                out.error_msg = "Unsupported LIR operand kind in x64 LIR verifier read_op";
                return ctx.make_const(0, w);
            };
            auto write_op = [&](const LirOperand& op, BVNodeId val, bool zero_upper_gpr = true,
                                bool whole_spill_slot = false, bool vex_zero_upper_128 = false) {
                uint32_t w = ctx.width(val);
                const bool clear_ymm_hi = lir_fn.x64_avx || vex_zero_upper_128;
                if (op.is_vreg()) {
                    if (op.vreg_val.is_gpr()) {
                        if (w == 32 && zero_upper_gpr) {
                            st.vregs[op.vreg_val.id] = fit_width(ctx, val, 64, false);
                        } else if ((w == 8 || w == 16) && !zero_upper_gpr) {
                            BVNodeId prev = st.vregs.count(op.vreg_val.id)
                                ? fit_width(ctx, st.vregs[op.vreg_val.id], 64)
                                : init_slots.get_vreg(ctx, op.vreg_val.id, 64);
                            st.vregs[op.vreg_val.id] = ctx.make_concat(ctx.make_extract(prev, 63, w), val);
                        } else {
                            st.vregs[op.vreg_val.id] = fit_width(ctx, val, op.vreg_val.size * 8u, false);
                        }
                    } else {
                        st.vregs[op.vreg_val.id] = fit_width(ctx, val, 128, false);
                        if (clear_ymm_hi) {
                            BVNodeId z64 = ctx.make_const(0, 64);
                            st.vreg_q2[op.vreg_val.id] = z64;
                            st.vreg_q3[op.vreg_val.id] = z64;
                        }
                    }
                    return;
                }
                if (op.is_preg()) {
                    if (op.preg_val.is_gpr()) {
                        size_t idx = op.preg_val.code & 15u;
                        if (w == 64 || (w == 32 && zero_upper_gpr)) st.gprs[idx] = fit_width(ctx, val, 64, false);
                        else st.gprs[idx] = ctx.make_concat(ctx.make_extract(st.gprs[idx], 63, w), val);
                    } else if (op.preg_val.is_xmm()) {
                        size_t xi = op.preg_val.code & 15u;
                        if (w == 128) { st.xmm_lo[xi] = ctx.make_extract(val, 63, 0); st.xmm_hi[xi] = ctx.make_extract(val, 127, 64); }
                        else { st.xmm_lo[xi] = fit_width(ctx, val, 64, false); st.xmm_hi[xi] = ctx.make_const(0, 64); }
                        if (clear_ymm_hi) {
                            BVNodeId z64 = ctx.make_const(0, 64);
                            st.xmm_q2[xi] = z64;
                            st.xmm_q3[xi] = z64;
                        }
                    }
                    return;
                }
                if (op.is_spill_slot()) {
                    const int32_t slot = op.spill_slot;
                    if (readonly_constant_slots.count(slot) ||
                        (w == 128 && (slot <= 0 || readonly_constant_slots.count(slot - 1)))) {
                        emit_trap(ctx.make_const(1, 1));
                        return;
                    }
                    if (w == 128) {
                        st.spills[slot] = ctx.make_extract(val, 63, 0);
                        st.spills[slot - 1] = ctx.make_extract(val, 127, 64);
                    } else if (w == 64 || whole_spill_slot) {
                        st.spills[slot] = fit_width(ctx, val, 64, false);
                    } else if (w < 64) {
                        BVNodeId prev = st.spills.count(slot) ? fit_width(ctx, st.spills[slot], 64)
                                                              : init_slots.get_spill(ctx, slot);
                        st.spills[slot] = ctx.make_concat(ctx.make_extract(prev, 63, w), val);
                    } else {
                        st.spills[slot] = fit_width(ctx, val, 64, false);
                    }
                    return;
                }
                if (op.is_local_slot()) {
                    uint32_t nb = op.size ? op.size : std::max(1u, w / 8);
                    out.stores.push_back({cur_cond, local_slot_addr(op.local_offset), nb,
                                          fit_width(ctx, val, nb * 8, false), true, false});
                    return;
                }
                if (op.is_mem()) {
                    uint32_t nb = op.size ? op.size : std::max(1u, w / 8);
                    BVNodeId addr = eval_mem_addr(op);
                    const bool is_loc = is_local_stack_addr(ctx, addr);
                    if (!is_loc) out.caller_mem_accesses.push_back({cur_cond, addr});
                    out.stores.push_back({cur_cond, addr, nb, fit_width(ctx, val, nb * 8, false), is_loc, false});
                    return;
                }
                out.supported = false;
                out.error_msg = "Unsupported LIR operand kind in x64 LIR verifier write_op";
            };

            auto read_vec = [&](const LirOperand& op, uint32_t nbytes) -> X64Vec256 {
                X64Vec256 v = x64_zero_vec256(ctx);
                if (op.is_vreg()) {
                    BVNodeId lo128 = st.vregs.count(op.vreg_val.id)
                        ? fit_width(ctx, st.vregs[op.vreg_val.id], 128, false)
                        : init_slots.get_vreg(ctx, op.vreg_val.id, 128);
                    v.q[0] = ctx.make_extract(lo128, 63, 0);
                    v.q[1] = ctx.make_extract(lo128, 127, 64);
                    if (nbytes > 16) {
                        v.q[2] = st.vreg_q2.count(op.vreg_val.id) ? st.vreg_q2[op.vreg_val.id] : init_slots.get_vreg_q2(ctx, op.vreg_val.id);
                        v.q[3] = st.vreg_q3.count(op.vreg_val.id) ? st.vreg_q3[op.vreg_val.id] : init_slots.get_vreg_q3(ctx, op.vreg_val.id);
                    }
                    return v;
                }
                if (op.is_preg() && op.preg_val.is_xmm()) {
                    size_t xi = op.preg_val.code & 15u;
                    v.q[0] = st.xmm_lo[xi];
                    v.q[1] = st.xmm_hi[xi];
                    if (nbytes > 16) { v.q[2] = st.xmm_q2[xi]; v.q[3] = st.xmm_q3[xi]; }
                    return v;
                }
                if (op.is_spill_slot()) {
                    const uint32_t nq = std::min<uint32_t>(4u, std::max<uint32_t>(2u, nbytes / 8u));
                    if (op.spill_slot < static_cast<int32_t>(nq - 1)) {
                        emit_trap(ctx.make_const(1, 1));
                        return v;
                    }
                    for (uint32_t qi = 0; qi < nq; ++qi) {
                        int32_t s = op.spill_slot - static_cast<int32_t>(qi);
                        auto it = st.spills.find(s);
                        v.q[qi] = (it != st.spills.end()) ? it->second : init_slots.get_spill(ctx, s);
                    }
                    return v;
                }
                if (op.is_mem() || op.is_local_slot()) {
                    BVNodeId base = op.is_local_slot() ? local_slot_addr(op.local_offset) : eval_mem_addr(op);
                    const bool is_loc = op.is_local_slot() || is_local_stack_addr(ctx, base);
                    const uint32_t nq = std::min<uint32_t>(4u, std::max<uint32_t>(1u, nbytes / 8u));
                    for (uint32_t qi = 0; qi < nq; ++qi) {
                        const int64_t qoff = static_cast<int64_t>(qi) * 8;
                        if (!is_loc) out.caller_mem_accesses.push_back({cur_cond, make_byte_addr_offset(ctx, base, qoff)});
                        v.q[qi] = read_memory_bv_offset(ctx, init_mem, out.stores, base, qoff, 8);
                    }
                    return v;
                }
                out.supported = false;
                out.error_msg = "Unsupported LIR operand kind in x64 LIR verifier read_vec";
                return v;
            };
            auto write_vec = [&](const LirOperand& op, const X64Vec256& v, uint32_t nbytes, bool zero_upper_128) {
                BVNodeId z64 = ctx.make_const(0, 64);
                if (op.is_vreg()) {
                    st.vregs[op.vreg_val.id] = ctx.make_concat(fit_width(ctx, v.q[1], 64), fit_width(ctx, v.q[0], 64));
                    if (nbytes > 16) {
                        st.vreg_q2[op.vreg_val.id] = fit_width(ctx, v.q[2], 64);
                        st.vreg_q3[op.vreg_val.id] = fit_width(ctx, v.q[3], 64);
                    } else if (zero_upper_128) {
                        st.vreg_q2[op.vreg_val.id] = z64;
                        st.vreg_q3[op.vreg_val.id] = z64;
                    }
                    return;
                }
                if (op.is_preg() && op.preg_val.is_xmm()) {
                    size_t xi = op.preg_val.code & 15u;
                    st.xmm_lo[xi] = fit_width(ctx, v.q[0], 64);
                    st.xmm_hi[xi] = fit_width(ctx, v.q[1], 64);
                    if (nbytes > 16) {
                        st.xmm_q2[xi] = fit_width(ctx, v.q[2], 64);
                        st.xmm_q3[xi] = fit_width(ctx, v.q[3], 64);
                    } else if (zero_upper_128) {
                        st.xmm_q2[xi] = z64;
                        st.xmm_q3[xi] = z64;
                    }
                    return;
                }
                if (op.is_spill_slot()) {
                    const uint32_t nq = std::min<uint32_t>(4u, std::max<uint32_t>(2u, nbytes / 8u));
                    if (op.spill_slot < static_cast<int32_t>(nq - 1)) {
                        emit_trap(ctx.make_const(1, 1));
                        return;
                    }
                    for (uint32_t qi = 0; qi < nq; ++qi) {
                        int32_t s = op.spill_slot - static_cast<int32_t>(qi);
                        if (readonly_constant_slots.count(s)) { emit_trap(ctx.make_const(1, 1)); return; }
                    }
                    for (uint32_t qi = 0; qi < nq; ++qi) {
                        st.spills[op.spill_slot - static_cast<int32_t>(qi)] = fit_width(ctx, v.q[qi], 64);
                    }
                    return;
                }
                if (op.is_mem() || op.is_local_slot()) {
                    BVNodeId base = op.is_local_slot() ? local_slot_addr(op.local_offset) : eval_mem_addr(op);
                    const bool is_loc = op.is_local_slot() || is_local_stack_addr(ctx, base);
                    const uint32_t nq = std::min<uint32_t>(4u, std::max<uint32_t>(1u, nbytes / 8u));
                    for (uint32_t qi = 0; qi < nq; ++qi) {
                        const int64_t qoff = static_cast<int64_t>(qi) * 8;
                        if (!is_loc) out.caller_mem_accesses.push_back({cur_cond, make_byte_addr_offset(ctx, base, qoff)});
                        push_store_bytes_offset(ctx, out.stores, cur_cond, base, qoff, 8, fit_width(ctx, v.q[qi], 64), is_loc);
                    }
                    return;
                }
                out.supported = false;
                out.error_msg = "Unsupported LIR operand kind in x64 LIR verifier write_vec";
            };
            X64VecExecCallbacks vec_cb{
                ctx, init_mem, read_vec, write_vec, read_op,
                [&](const LirOperand& dst, BVNodeId val, bool zero_up, bool zero_u128) {
                    write_op(dst, val, zero_up, false, zero_u128);
                },
                lir_fn.x64_avx, &out.error_msg, &out.supported
            };

            bool terminated = false;

            for (const auto& ip : bb->instructions) {
                const LirInst& inst = *ip;
                const LirOpcode op = inst.opcode;
                auto bin_lhs = [&](uint32_t w) { return read_op(inst.uses.size() >= 2 ? inst.uses[0] : inst.defs[0], w); };
                auto bin_rhs = [&](uint32_t w) { return read_op(inst.uses.back(), w); };

                switch (op) {
                    case LirOpcode::Nop:
                    case LirOpcode::KeepAlive:
                        break;

                    case LirOpcode::ParallelCopy: {
                        struct PCopyVal {
                            bool is_vec = false;
                            uint32_t nbytes = 8;
                            BVNodeId scalar = 0;
                            X64Vec256 vec{};
                            bool zero_up = true;
                            bool whole_slot = false;
                        };
                        std::vector<PCopyVal> nv;
                        size_t n = std::min(inst.defs.size(), inst.uses.size());
                        nv.reserve(n);
                        for (size_t k = 0; k < n; ++k) {
                            uint32_t nb = inst.defs[k].size ? static_cast<uint32_t>(inst.defs[k].size)
                                        : (inst.uses[k].size ? static_cast<uint32_t>(inst.uses[k].size) : 8u);
                            PCopyVal pv;
                            pv.nbytes = nb;
                            if (nb >= 16) {
                                pv.is_vec = true;
                                pv.vec = read_vec(inst.uses[k], nb);
                            } else {
                                pv.scalar = read_op(inst.uses[k], nb * 8u);
                                pv.zero_up = is_gpr_op(inst.defs[k]);
                                pv.whole_slot = inst.defs[k].is_spill_slot() && nb <= 8;
                            }
                            nv.push_back(pv);
                        }
                        for (size_t k = 0; k < n; ++k) {
                            if (nv[k].is_vec) write_vec(inst.defs[k], nv[k].vec, nv[k].nbytes, lir_fn.x64_avx || nv[k].nbytes > 16);
                            else write_op(inst.defs[k], nv[k].scalar, nv[k].zero_up, nv[k].whole_slot);
                        }
                        break;
                    }
                    case LirOpcode::Mov: case LirOpcode::Movabs: case LirOpcode::Mov32: {
                        const auto& dst = inst.defs[0];
                        uint32_t w = (op == LirOpcode::Mov32) ? 32 : (dst.size ? dst.size * 8u : 64u);
                        if (op == LirOpcode::Mov && (dst.is_preg() || dst.is_spill_slot()) && !inst.uses[0].is_mem()) {
                            w = 64u;
                        }
                        write_op(dst, read_op(inst.uses[0], w), true, op == LirOpcode::Mov && dst.is_spill_slot());
                        break;
                    }
                    case LirOpcode::Movsxd:
                        write_op(inst.defs[0], ctx.make_sext(read_op(inst.uses[0], 32), 32), true);
                        break;
                    case LirOpcode::Movsx8: case LirOpcode::Movsx16:
                    case LirOpcode::Movzx8: case LirOpcode::Movzx16: {
                        uint32_t sw = (op == LirOpcode::Movsx8 || op == LirOpcode::Movzx8) ? 8 : 16;
                        uint32_t dw = (inst.defs[0].size == 4) ? 32 : 64;
                        BVNodeId sv = read_op(inst.uses[0], sw);
                        write_op(inst.defs[0], (op == LirOpcode::Movsx8 || op == LirOpcode::Movsx16)
                                 ? ctx.make_sext(sv, dw - sw) : ctx.make_zext(sv, dw - sw), true);
                        break;
                    }
                    case LirOpcode::Lea: {
                        const auto& u = inst.uses[0];
                        BVNodeId a = u.is_local_slot() ? local_slot_addr(u.local_offset) : eval_mem_addr(u);
                        write_op(inst.defs[0], fit_width(ctx, a, inst.defs[0].size == 4 ? 32 : 64), true);
                        break;
                    }
                    case LirOpcode::Add: case LirOpcode::Add32:
                    case LirOpcode::Adds: case LirOpcode::Adds32: {
                        uint32_t w = (op == LirOpcode::Add32 || op == LirOpcode::Adds32) ? 32 : 64;
                        BVNodeId a = bin_lhs(w), b = bin_rhs(w), r = ctx.make_binary(BVOp::Add, a, b, w);
                        write_op(inst.defs[0], r, true);
                        set_add_flags(ctx, st, a, b, r, w);
                        break;
                    }
                    case LirOpcode::Sub: case LirOpcode::Sub32:
                    case LirOpcode::Subs: case LirOpcode::Subs32: {
                        uint32_t w = (op == LirOpcode::Sub32 || op == LirOpcode::Subs32) ? 32 : 64;
                        BVNodeId a = bin_lhs(w), b = bin_rhs(w), r = ctx.make_binary(BVOp::Sub, a, b, w);
                        write_op(inst.defs[0], r, true);
                        set_sub_flags(ctx, st, a, b, r, w);
                        break;
                    }
                    case LirOpcode::Imul: case LirOpcode::Imul32: {
                        uint32_t w = (op == LirOpcode::Imul32) ? 32 : 64;
                        BVNodeId a = bin_lhs(w), b = bin_rhs(w), r = ctx.make_binary(BVOp::Mul, a, b, w);
                        write_op(inst.defs[0], r, true);
                        st.of = st.cf = ctx.make_binary(BVOp::SMulOvf, a, b, 1);
                        st.zf = init_slots.fresh_undef_flag(ctx);
                        st.sf = init_slots.fresh_undef_flag(ctx);
                        st.pf = init_slots.fresh_undef_flag(ctx);
                        break;
                    }
                    case LirOpcode::Smulh:
                    case LirOpcode::Umulh: {
                        BVNodeId a = read_op(inst.uses[0], 64), b = read_op(inst.uses[1], 64);
                        BVNodeId a_lo = ctx.make_zext(ctx.make_extract(a, 31, 0), 32);
                        BVNodeId a_hi = ctx.make_zext(ctx.make_extract(a, 63, 32), 32);
                        BVNodeId b_lo = ctx.make_zext(ctx.make_extract(b, 31, 0), 32);
                        BVNodeId b_hi = ctx.make_zext(ctx.make_extract(b, 63, 32), 32);
                        BVNodeId p00 = ctx.make_binary(BVOp::Mul, a_lo, b_lo, 64);
                        BVNodeId p01 = ctx.make_binary(BVOp::Mul, a_lo, b_hi, 64);
                        BVNodeId p10 = ctx.make_binary(BVOp::Mul, a_hi, b_lo, 64);
                        BVNodeId p11 = ctx.make_binary(BVOp::Mul, a_hi, b_hi, 64);
                        BVNodeId mask32 = ctx.make_const(0xFFFFFFFFULL, 64);
                        BVNodeId c32 = ctx.make_const(32ULL, 64);
                        BVNodeId mid = ctx.make_binary(BVOp::Add,
                            ctx.make_binary(BVOp::LShr, p00, c32, 64),
                            ctx.make_binary(BVOp::Add,
                                ctx.make_binary(BVOp::And, p01, mask32, 64),
                                ctx.make_binary(BVOp::And, p10, mask32, 64), 64), 64);
                        BVNodeId hi_u = ctx.make_binary(BVOp::Add, p11,
                            ctx.make_binary(BVOp::Add,
                                ctx.make_binary(BVOp::LShr, p01, c32, 64),
                                ctx.make_binary(BVOp::Add,
                                    ctx.make_binary(BVOp::LShr, p10, c32, 64),
                                    ctx.make_binary(BVOp::LShr, mid, c32, 64), 64), 64), 64);
                        st.gprs[static_cast<size_t>(GPR::RAX)] = ctx.make_binary(BVOp::Mul, a, b, 64);
                        if (op == LirOpcode::Umulh) {
                            st.gprs[static_cast<size_t>(GPR::RDX)] = hi_u;
                        } else {
                            BVNodeId z64 = ctx.make_const(0ULL, 64);
                            BVNodeId adj_a = ctx.make_ite(ctx.make_extract(a, 63, 63), b, z64);
                            BVNodeId adj_b = ctx.make_ite(ctx.make_extract(b, 63, 63), a, z64);
                            st.gprs[static_cast<size_t>(GPR::RDX)] =
                                ctx.make_binary(BVOp::Sub, ctx.make_binary(BVOp::Sub, hi_u, adj_a, 64), adj_b, 64);
                        }
                        clobber_all_flags(ctx, init_slots, st);
                        break;
                    }
                    case LirOpcode::Cdq: {
                        BVNodeId eax = fit_width(ctx, st.gprs[static_cast<size_t>(GPR::RAX)], 32);
                        BVNodeId edx = ctx.make_zext(
                            ctx.make_ite(ctx.make_extract(eax, 31, 31), ctx.make_const(0xFFFFFFFFu, 32), ctx.make_const(0, 32)), 32);
                        st.gprs[static_cast<size_t>(GPR::RDX)] = edx;
                        st.cdq_eax = eax; st.cdq_edx = edx;
                        break;
                    }
                    case LirOpcode::Cqo: {
                        BVNodeId rax = st.gprs[static_cast<size_t>(GPR::RAX)];
                        BVNodeId rdx = ctx.make_ite(ctx.make_extract(rax, 63, 63),
                                                    ctx.make_const(~0ULL, 64), ctx.make_const(0ULL, 64));
                        st.gprs[static_cast<size_t>(GPR::RDX)] = rdx;
                        st.cqo_rax = rax; st.cqo_rdx = rdx;
                        break;
                    }
                    case LirOpcode::Idiv32: case LirOpcode::Div32: {
                        BVNodeId r32 = fit_width(ctx, st.gprs[static_cast<size_t>(GPR::RAX)], 32);
                        BVNodeId d32_full = st.gprs[static_cast<size_t>(GPR::RDX)];
                        BVNodeId d32 = fit_width(ctx, d32_full, 32);
                        BVNodeId dv = read_op(inst.uses.back(), 32);
                        bool is_s = (op == LirOpcode::Idiv32);
                        uint64_t rdx_c = 1;
                        clobber_all_flags(ctx, init_slots, st);
                        if (is_s && r32 == st.cdq_eax && d32_full == st.cdq_edx) {
                            // x64 emit lowers LirOpcode::Idiv32 via `idiv32_wrapping` (cmp -1 -> neg eax, xor edx).
                            BVNodeId neg1 = ctx.make_binary(BVOp::Eq, dv, ctx.make_const(0xFFFFFFFFULL, 32), 1);
                            emit_trap(ctx.make_binary(BVOp::Eq, dv, ctx.make_const(0, 32), 1));
                            BVNodeId q32 = ctx.make_ite(neg1, ctx.make_unary(BVOp::Neg, r32, 32), ctx.make_binary(BVOp::SDiv, r32, dv, 32));
                            BVNodeId m32 = ctx.make_ite(neg1, ctx.make_const(0, 32), ctx.make_binary(BVOp::SRem, r32, dv, 32));
                            st.gprs[static_cast<size_t>(GPR::RAX)] = ctx.make_zext(q32, 32);
                            st.gprs[static_cast<size_t>(GPR::RDX)] = ctx.make_zext(m32, 32);
                            break;
                        }
                        if (!is_s && try_eval_const_u64(ctx, d32_full, rdx_c) && (rdx_c & 0xFFFFFFFFULL) == 0) {
                            emit_trap(ctx.make_binary(BVOp::Eq, dv, ctx.make_const(0, 32), 1));
                            st.gprs[static_cast<size_t>(GPR::RAX)] = ctx.make_zext(ctx.make_binary(BVOp::UDiv, r32, dv, 32), 32);
                            st.gprs[static_cast<size_t>(GPR::RDX)] = ctx.make_zext(ctx.make_binary(BVOp::URem, r32, dv, 32), 32);
                            break;
                        }
                        BVNodeId num64 = ctx.make_concat(d32, r32);
                        BVNodeId dv64 = is_s ? ctx.make_sext(dv, 32) : ctx.make_zext(dv, 32);
                        BVNodeId q64 = ctx.make_binary(is_s ? BVOp::SDiv : BVOp::UDiv, num64, dv64, 64);
                        BVNodeId r64 = ctx.make_binary(is_s ? BVOp::SRem : BVOp::URem, num64, dv64, 64);
                        BVNodeId q32 = ctx.make_extract(q64, 31, 0);
                        BVNodeId ovf = is_s ? ctx.make_binary(BVOp::Ne, ctx.make_sext(q32, 32), q64, 1)
                                            : ctx.make_binary(BVOp::Ne, ctx.make_extract(q64, 63, 32), ctx.make_const(0, 32), 1);
                        emit_trap(ctx.make_binary(BVOp::Or, ctx.make_binary(BVOp::Eq, dv, ctx.make_const(0, 32), 1), ovf, 1));
                        st.gprs[static_cast<size_t>(GPR::RAX)] = ctx.make_zext(q32, 32);
                        st.gprs[static_cast<size_t>(GPR::RDX)] = ctx.make_zext(ctx.make_extract(r64, 31, 0), 32);
                        break;
                    }
                    case LirOpcode::Idiv: {
                        BVNodeId rax = st.gprs[static_cast<size_t>(GPR::RAX)];
                        BVNodeId rdx = st.gprs[static_cast<size_t>(GPR::RDX)];
                        BVNodeId dv = read_op(inst.uses.back(), 64);
                        if (rax != st.cqo_rax || rdx != st.cqo_rdx) {
                            out.supported = false;
                            out.error_msg = "64-bit idiv without preceding cqo is unsupported";
                            return out;
                        }
                        clobber_all_flags(ctx, init_slots, st);
                        // x64 emit lowers LirOpcode::Idiv via `idiv_wrapping` (cmp -1 -> neg rax, xor edx).
                        BVNodeId neg1 = ctx.make_binary(BVOp::Eq, dv, ctx.make_const(~0ULL, 64), 1);
                        emit_trap(ctx.make_binary(BVOp::Eq, dv, ctx.make_const(0, 64), 1));
                        st.gprs[static_cast<size_t>(GPR::RAX)] = ctx.make_ite(neg1, ctx.make_unary(BVOp::Neg, rax, 64), ctx.make_binary(BVOp::SDiv, rax, dv, 64));
                        st.gprs[static_cast<size_t>(GPR::RDX)] = ctx.make_ite(neg1, ctx.make_const(0, 64), ctx.make_binary(BVOp::SRem, rax, dv, 64));
                        break;
                    }
                    case LirOpcode::Div: {
                        BVNodeId rax = st.gprs[static_cast<size_t>(GPR::RAX)];
                        BVNodeId rdx = st.gprs[static_cast<size_t>(GPR::RDX)];
                        BVNodeId dv = read_op(inst.uses.back(), 64);
                        uint64_t rdx_c = 1;
                        if (!try_eval_const_u64(ctx, rdx, rdx_c) || rdx_c != 0) {
                            out.supported = false;
                            out.error_msg = "64-bit div with non-zero RDX is unsupported";
                            return out;
                        }
                        clobber_all_flags(ctx, init_slots, st);
                        emit_trap(ctx.make_binary(BVOp::Eq, dv, ctx.make_const(0, 64), 1));
                        st.gprs[static_cast<size_t>(GPR::RAX)] = ctx.make_binary(BVOp::UDiv, rax, dv, 64);
                        st.gprs[static_cast<size_t>(GPR::RDX)] = ctx.make_binary(BVOp::URem, rax, dv, 64);
                        break;
                    }
                    case LirOpcode::And: case LirOpcode::And32:
                    case LirOpcode::Or:  case LirOpcode::Or32:
                    case LirOpcode::Xor: case LirOpcode::Xor32: {
                        uint32_t w = (op == LirOpcode::And32 || op == LirOpcode::Or32 || op == LirOpcode::Xor32) ? 32 : 64;
                        if ((op == LirOpcode::Xor || op == LirOpcode::Xor32) &&
                            inst.uses.size() >= 2 && same_reg_operand(inst.uses[0], inst.uses[1])) {
                            BVNodeId z = ctx.make_const(0, w);
                            write_op(inst.defs[0], z, true);
                            set_logic_flags(ctx, st, z, w);
                            break;
                        }
                        BVOp bop = (op == LirOpcode::And || op == LirOpcode::And32) ? BVOp::And
                                 : (op == LirOpcode::Or  || op == LirOpcode::Or32)  ? BVOp::Or : BVOp::Xor;
                        BVNodeId r = ctx.make_binary(bop, bin_lhs(w), bin_rhs(w), w);
                        write_op(inst.defs[0], r, true);
                        set_logic_flags(ctx, st, r, w);
                        break;
                    }
                    case LirOpcode::Not: case LirOpcode::Not32: {
                        uint32_t w = (op == LirOpcode::Not32) ? 32 : 64;
                        write_op(inst.defs[0], ctx.make_unary(BVOp::Not, read_op(inst.uses[0], w), w), true);
                        break;
                    }
                    case LirOpcode::Neg: case LirOpcode::Neg32: {
                        uint32_t w = (op == LirOpcode::Neg32) ? 32 : 64;
                        BVNodeId a = read_op(inst.uses[0], w), r = ctx.make_unary(BVOp::Neg, a, w);
                        write_op(inst.defs[0], r, true);
                        set_sub_flags(ctx, st, ctx.make_const(0, w), a, r, w);
                        break;
                    }
                    case LirOpcode::Shl: case LirOpcode::Shl32:
                    case LirOpcode::Shr: case LirOpcode::Shr32:
                    case LirOpcode::Sar: case LirOpcode::Sar32: {
                        uint32_t w = (op == LirOpcode::Shl32 || op == LirOpcode::Shr32 || op == LirOpcode::Sar32) ? 32 : 64;
                        BVOp sop = (op == LirOpcode::Shl || op == LirOpcode::Shl32) ? BVOp::Shl
                                 : (op == LirOpcode::Shr || op == LirOpcode::Shr32) ? BVOp::LShr : BVOp::AShr;
                        write_op(inst.defs[0], ctx.make_binary(sop, bin_lhs(w), bin_rhs(w), w), true);
                        clobber_all_flags(ctx, init_slots, st);
                        break;
                    }
                    case LirOpcode::Ror: case LirOpcode::Ror32:
                    case LirOpcode::Shrd: case LirOpcode::Shrd32: {
                        const bool is_shrd = (op == LirOpcode::Shrd || op == LirOpcode::Shrd32);
                        const uint32_t w = (op == LirOpcode::Ror32 || op == LirOpcode::Shrd32) ? 32 : 64;
                        BVNodeId lo = bin_lhs(w);
                        BVNodeId hi = is_shrd ? read_op(inst.uses[1], w) : lo;
                        BVNodeId cnt = ctx.make_binary(BVOp::And, read_op(inst.uses.back(), w), ctx.make_const(w - 1, w), w);
                        BVNodeId r_part = ctx.make_binary(BVOp::LShr, lo, cnt, w);
                        BVNodeId l_part = ctx.make_binary(BVOp::Shl, hi, ctx.make_binary(BVOp::Sub, ctx.make_const(w, w), cnt, w), w);
                        BVNodeId nz = ctx.make_binary(BVOp::Ne, cnt, ctx.make_const(0, w), 1);
                        write_op(inst.defs[0], ctx.make_ite(nz, ctx.make_binary(BVOp::Or, r_part, l_part, w), lo), true);
                        clobber_all_flags(ctx, init_slots, st);
                        break;
                    }
                    case LirOpcode::Popcnt: case LirOpcode::Popcnt32:
                    case LirOpcode::Lzcnt:  case LirOpcode::Lzcnt32:
                    case LirOpcode::Tzcnt:  case LirOpcode::Tzcnt32: {
                        uint32_t w = (op == LirOpcode::Popcnt32 || op == LirOpcode::Lzcnt32 || op == LirOpcode::Tzcnt32) ? 32 : 64;
                        BVOp uop = (op == LirOpcode::Popcnt || op == LirOpcode::Popcnt32) ? BVOp::Popcnt
                                 : (op == LirOpcode::Lzcnt  || op == LirOpcode::Lzcnt32)  ? BVOp::Clz : BVOp::Ctz;
                        write_op(inst.defs[0], ctx.make_unary(uop, read_op(inst.uses[0], w), w), true);
                        clobber_all_flags(ctx, init_slots, st);
                        break;
                    }
                    case LirOpcode::Cmp: case LirOpcode::Cmp32: {
                        uint32_t w = (op == LirOpcode::Cmp32) ? 32 : 64;
                        BVNodeId a = read_op(inst.uses[0], w), b = read_op(inst.uses[1], w);
                        set_sub_flags(ctx, st, a, b, ctx.make_binary(BVOp::Sub, a, b, w), w);
                        break;
                    }
                    case LirOpcode::Test: case LirOpcode::Test32: {
                        uint32_t w = (op == LirOpcode::Test32) ? 32 : 64;
                        BVNodeId a = read_op(inst.uses[0], w), b = read_op(inst.uses[1], w);
                        set_logic_flags(ctx, st, ctx.make_binary(BVOp::And, a, b, w), w);
                        break;
                    }
                    case LirOpcode::Setcc:
                        write_op(inst.defs[0], ctx.make_zext(eval_cond(ctx, st, inst.condition), 7), false);
                        break;
                    case LirOpcode::Cmovcc: {
                        BVNodeId bit = eval_cond(ctx, st, inst.condition);
                        uint32_t w = (inst.defs[0].size == 4) ? 32 : 64;
                        BVNodeId f_v = read_op(inst.uses.size() >= 2 ? inst.uses[0] : inst.defs[0], w);
                        write_op(inst.defs[0], ctx.make_ite(bit, read_op(inst.uses.back(), w), f_v), true);
                        break;
                    }
                    case LirOpcode::Movsd:
                        if (inst.uses.size() >= 2) {
                            X64Vec256 mv = read_vec(inst.uses[1], 16);
                            mv.q[0] = read_op(inst.uses[0], 64);
                            write_vec(inst.defs[0], mv, 16, lir_fn.x64_avx);
                        } else {
                            write_op(inst.defs[0], read_op(inst.uses[0], 64), true);
                        }
                        break;
                    case LirOpcode::Movss:
                        if (inst.uses.size() >= 2) {
                            X64Vec256 mv = read_vec(inst.uses[1], 16);
                            mv.q[0] = ctx.make_concat(ctx.make_extract(fit_width(ctx, mv.q[0], 64), 63, 32),
                                                      read_op(inst.uses[0], 32));
                            write_vec(inst.defs[0], mv, 16, lir_fn.x64_avx);
                        } else {
                            write_op(inst.defs[0], read_op(inst.uses[0], 32), true);
                        }
                        break;
                    case LirOpcode::Movq_gx: case LirOpcode::Movq_xg:
                        write_op(inst.defs[0], read_op(inst.uses[0], 64), true);
                        break;
                    case LirOpcode::Movd_gx: {
                        uint32_t w = (inst.defs[0].size == 8) ? 64u : 32u;
                        write_op(inst.defs[0], read_op(inst.uses[0], w), true);
                        break;
                    }
                    case LirOpcode::Movd_xg: {
                        uint32_t w = (inst.uses[0].size == 8) ? 64u : 32u;
                        write_op(inst.defs[0], read_op(inst.uses[0], w), true);
                        break;
                    }
                    case LirOpcode::Addsd: case LirOpcode::Addss:
                    case LirOpcode::Subsd: case LirOpcode::Subss:
                    case LirOpcode::Mulsd: case LirOpcode::Mulss:
                    case LirOpcode::Divsd: case LirOpcode::Divss:
                    case LirOpcode::Minsd: case LirOpcode::Minss:
                    case LirOpcode::Maxsd: case LirOpcode::Maxss: {
                        uint32_t w = (op == LirOpcode::Addss || op == LirOpcode::Subss ||
                                      op == LirOpcode::Mulss || op == LirOpcode::Divss ||
                                      op == LirOpcode::Minss || op == LirOpcode::Maxss) ? 32 : 64;
                        BVOp fop = (op == LirOpcode::Addsd || op == LirOpcode::Addss) ? BVOp::FAdd
                                 : (op == LirOpcode::Subsd || op == LirOpcode::Subss) ? BVOp::FSub
                                 : (op == LirOpcode::Mulsd || op == LirOpcode::Mulss) ? BVOp::FMul
                                 : (op == LirOpcode::Divsd || op == LirOpcode::Divss) ? BVOp::FDiv
                                 : (op == LirOpcode::Minsd || op == LirOpcode::Minss) ? BVOp::FMin : BVOp::FMax;
                        write_op(inst.defs[0], ctx.make_binary(fop, bin_lhs(w), bin_rhs(w), w), true);
                        break;
                    }
                    case LirOpcode::Sqrtsd:  case LirOpcode::Sqrtss:
                    case LirOpcode::Floor64: case LirOpcode::Floor32:
                    case LirOpcode::Ceil64:  case LirOpcode::Ceil32:
                    case LirOpcode::Round64: case LirOpcode::Round32:
                    case LirOpcode::Fabs64:  case LirOpcode::Fabs32:
                    case LirOpcode::Fneg:    case LirOpcode::Fneg32: {
                        uint32_t w = (op == LirOpcode::Sqrtss  || op == LirOpcode::Floor32 || op == LirOpcode::Ceil32 ||
                                      op == LirOpcode::Round32 || op == LirOpcode::Fabs32  || op == LirOpcode::Fneg32) ? 32 : 64;
                        BVOp uop = (op == LirOpcode::Sqrtsd  || op == LirOpcode::Sqrtss)  ? BVOp::FSqrt
                                 : (op == LirOpcode::Floor64 || op == LirOpcode::Floor32) ? BVOp::FFloor
                                 : (op == LirOpcode::Ceil64  || op == LirOpcode::Ceil32)  ? BVOp::FCeil
                                 : (op == LirOpcode::Round64 || op == LirOpcode::Round32) ? BVOp::FRound
                                 : (op == LirOpcode::Fabs64  || op == LirOpcode::Fabs32)  ? BVOp::FAbs : BVOp::FNeg;
                        write_op(inst.defs[0], ctx.make_unary(uop, read_op(inst.uses[0], w), w), true);
                        break;
                    }
                    case LirOpcode::Cvtsi2sd: case LirOpcode::Cvtsi2sd32:
                    case LirOpcode::Cvtsi2ss: case LirOpcode::Cvtsi2ss32: {
                        uint32_t sw = (op == LirOpcode::Cvtsi2sd32 || op == LirOpcode::Cvtsi2ss32) ? 32 : 64;
                        uint32_t dw = (op == LirOpcode::Cvtsi2ss   || op == LirOpcode::Cvtsi2ss32) ? 32 : 64;
                        write_op(inst.defs[0], ctx.make_unary(BVOp::SiToFp, read_op(inst.uses.back(), sw), dw), true);
                        break;
                    }
                    case LirOpcode::Cvttsd2si: case LirOpcode::Cvttsd2si32:
                    case LirOpcode::Cvttss2si: case LirOpcode::Cvttss2si32: {
                        uint32_t sw = (op == LirOpcode::Cvttss2si   || op == LirOpcode::Cvttss2si32) ? 32 : 64;
                        uint32_t dw = (op == LirOpcode::Cvttsd2si32 || op == LirOpcode::Cvttss2si32) ? 32 : 64;
                        write_op(inst.defs[0], ctx.make_unary(BVOp::FpToSi, read_op(inst.uses[0], sw), dw), true);
                        break;
                    }
                    case LirOpcode::Cvtsd2ss:
                        write_op(inst.defs[0], ctx.make_unary(BVOp::FpTrunc, read_op(inst.uses[0], 64), 32), true);
                        break;
                    case LirOpcode::Cvtss2sd:
                        write_op(inst.defs[0], ctx.make_unary(BVOp::FpExt, read_op(inst.uses[0], 32), 64), true);
                        break;
                    case LirOpcode::Cvth2ss:
                        write_op(inst.defs[0],
                                 init_mem.eval_uninterpreted_call(
                                     ctx, "brass_f16_to_f32",
                                     {ctx.make_extract(read_op(inst.uses[0], 32), 15, 0)}, Type::f32()),
                                 true);
                        break;
                    case LirOpcode::Cvtss2h: {
                        BVNodeId r16 = init_mem.eval_uninterpreted_call(
                            ctx, "brass_f32_to_f16", {read_op(inst.uses[0], 32)}, Type::f16());
                        write_op(inst.defs[0], ctx.make_zext(ctx.make_extract(r16, 15, 0), 16), true);
                        break;
                    }
                    case LirOpcode::Ucomisd: case LirOpcode::Ucomiss: {
                        uint32_t w = (op == LirOpcode::Ucomiss) ? 32 : 64;
                        BVNodeId a = read_op(inst.uses[0], w), b = read_op(inst.uses[1], w);
                        BVNodeId unord = ctx.make_binary(BVOp::Or,
                            ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::FEq, a, a, 1), 1),
                            ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::FEq, b, b, 1), 1), 1);
                        st.zf = ctx.make_binary(BVOp::Or, unord, ctx.make_binary(BVOp::FEq, a, b, 1), 1);
                        st.cf = ctx.make_binary(BVOp::Or, unord, ctx.make_binary(BVOp::FLt, a, b, 1), 1);
                        st.pf = unord;
                        st.sf = st.of = ctx.make_const(0, 1);
                        break;
                    }
                    case LirOpcode::Jmp:
                        if (inst.uses.empty() || !inst.uses[0].is_label()) {
                            out.supported = false;
                            out.error_msg = "Indirect jmp unsupported in x64 LIR verifier";
                            return out;
                        }
                        route_label(ri, level, cur_cond, inst.uses[0].label_id, st);
                        terminated = true;
                        break;
                    case LirOpcode::Jcc: {
                        if (inst.uses.empty() || !inst.uses[0].is_label()) {
                            out.supported = false;
                            out.error_msg = "Jcc missing target label";
                            return out;
                        }
                        BVNodeId taken = eval_cond(ctx, st, inst.condition);
                        route_label(ri, level, ctx.make_binary(BVOp::And, cur_cond, taken, 1),
                                    inst.uses[0].label_id, st);
                        cur_cond = ctx.make_binary(BVOp::And, cur_cond, ctx.make_unary(BVOp::Not, taken, 1), 1);
                        break;
                    }
                    case LirOpcode::Ret: {
                        bool first_ret = (ctx.nodes()[out.returned].op == BVOp::Const &&
                                          ctx.nodes()[out.returned].imm == 0);
                        out.returned = ctx.make_binary(BVOp::Or, out.returned, cur_cond, 1);
                        out.completed = ctx.make_binary(BVOp::Or, out.completed, cur_cond, 1);
                        for (size_t i = 0; i < 16; ++i) {
                            out.ret_gprs[i] = first_ret ? st.gprs[i] : ctx.make_ite(cur_cond, st.gprs[i], out.ret_gprs[i]);
                            BVNodeId x128 = ctx.make_concat(st.xmm_hi[i], st.xmm_lo[i]);
                            out.ret_xmms[i] = first_ret ? x128 : ctx.make_ite(cur_cond, x128, out.ret_xmms[i]);
                        }
                        if (ret_ty.is_v128() || ret_ty.is_v256()) {
                            X64Vec256 retv{{st.xmm_lo[0], st.xmm_hi[0], st.xmm_q2[0], st.xmm_q3[0]}};
                            auto lanes = x64_unpack_vec_lanes(ctx, ret_ty, retv);
                            for (size_t li = 0; li < out.ret_vec.size() && li < lanes.size(); ++li) {
                                out.ret_vec[li] = first_ret ? lanes[li] : ctx.make_ite(cur_cond, lanes[li], out.ret_vec[li]);
                            }
                        } else if (!ret_ty.is_void()) {
                            BVNodeId rv = ret_ty.is_float()
                                ? fit_width(ctx, st.xmm_lo[0], ret_w, false)
                                : fit_width(ctx, st.gprs[static_cast<size_t>(GPR::RAX)], ret_w, false);
                            out.ret_val = first_ret ? rv : ctx.make_ite(cur_cond, rv, out.ret_val);
                        }
                        terminated = true;
                        break;
                    }
                    case LirOpcode::Trap:
                        out.trapped = ctx.make_binary(BVOp::Or, out.trapped, cur_cond, 1);
                        out.completed = ctx.make_binary(BVOp::Or, out.completed, cur_cond, 1);
                        cur_cond = ctx.make_const(0, 1);
                        terminated = true;
                        break;
                    default:
                        if (!symbolically_execute_x64_vec_inst(inst, vec_cb)) {
                            out.supported = false;
                            out.error_msg = "Unsupported LIR opcode in x64 LIR verifier: " + std::string(codegen::to_string(op));
                            return out;
                        }
                        break;
                }
                if (!out.supported) return out;
                if (terminated) break;
            }

            if (!terminated && postorder[ri] + 1 < lir_fn.blocks.size()) {
                route_label(ri, level, cur_cond, lir_fn.blocks[postorder[ri] + 1]->id, st);
            }
            if (!out.supported) return out;
        }
    }
    return out;
}

} // namespace brass::verify
