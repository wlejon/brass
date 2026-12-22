#include <brass/verify/smt_equiv.hpp>
#include <brass/target/aarch64/aarch64_isel.hpp>
#include <brass/target/target.hpp>
#include <brass/target/calling_conv.hpp>
#include <brass/mir/function.hpp>
#include "certified_vc_internal.hpp"
#include "arm64_lir_fn_sym_exec.hpp"
#include "lir_sym_exec_arm64.hpp"

#include <algorithm>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace brass::verify {

using aarch64::FPR;
using aarch64::GPR;
using codegen::LirBlock;
using codegen::LirFunction;
using codegen::LirInst;
using codegen::LirOpcode;
using codegen::LirOperand;

namespace {

constexpr uint64_t kArm64LocalSlotBase = 0x7FFF000000000000ULL;
constexpr uint64_t kArm64CanonicalFp   = 0x7FFD000000000000ULL;

BVNodeId fit_width(BVContext& ctx, BVNodeId n, uint32_t w, bool sext = false) {
    uint32_t cur = ctx.width(n);
    if (cur == w) return n;
    if (cur > w) return ctx.make_extract(n, w - 1, 0);
    return sext ? ctx.make_sext(n, w - cur) : ctx.make_zext(n, w - cur);
}

std::pair<BVNodeId, BVNodeId> pack_v128_lanes(BVContext& ctx, Type t, const std::vector<BVNodeId>& lanes) {
    uint32_t ew = type_bv_width(t.element_type());
    size_t half = 64u / ew;
    BVNodeId lo = fit_width(ctx, lanes[half - 1], ew);
    BVNodeId hi = fit_width(ctx, lanes[2 * half - 1], ew);
    for (size_t k = half - 1; k-- > 0;) {
        lo = ctx.make_concat(lo, fit_width(ctx, lanes[k], ew));
        hi = ctx.make_concat(hi, fit_width(ctx, lanes[half + k], ew));
    }
    return {lo, hi};
}

std::vector<BVNodeId> unpack_v128_lanes(BVContext& ctx, Type t, BVNodeId lo, BVNodeId hi) {
    uint32_t ew = type_bv_width(t.element_type());
    if (ew == 64) {
        return {fit_width(ctx, lo, 64), fit_width(ctx, hi, 64)};
    }
    size_t half = 64u / ew;
    std::vector<BVNodeId> out(2 * half);
    for (size_t k = 0; k < half; ++k) {
        uint32_t bit = static_cast<uint32_t>(k) * ew;
        out[k] = ctx.make_extract(lo, bit + ew - 1, bit);
        out[half + k] = ctx.make_extract(hi, bit + ew - 1, bit);
    }
    return out;
}

template <typename KeyT, typename GetInitFn>
void merge_slot_map(BVContext& ctx, std::unordered_map<KeyT, BVNodeId>& dst,
                    BVNodeId ec, const std::unordered_map<KeyT, BVNodeId>& src,
                    GetInitFn&& get_init) {
    std::vector<KeyT> keys;
    keys.reserve(dst.size() + src.size());
    for (const auto& [k, _] : dst) keys.push_back(k);
    for (const auto& [k, _] : src) {
        if (!dst.count(k)) keys.push_back(k);
    }
    std::sort(keys.begin(), keys.end());
    for (KeyT k : keys) {
        auto dit = dst.find(k);
        auto sit = src.find(k);
        BVNodeId dv = (dit != dst.end()) ? dit->second : get_init(k);
        BVNodeId sv = (sit != src.end()) ? sit->second : get_init(k);
        if (dv != sv) {
            uint32_t w = std::max(ctx.width(dv), ctx.width(sv));
            dst[k] = ctx.make_ite(ec, fit_width(ctx, sv, w), fit_width(ctx, dv, w));
        } else {
            dst[k] = dv;
        }
    }
}

void merge_arm64_state(BVContext& ctx, Arm64InitEnv& env, Arm64ExecState& dst, BVNodeId& dst_cond,
                       BVNodeId ec, const Arm64ExecState& src) {
    dst_cond = ctx.make_binary(BVOp::Or, dst_cond, ec, 1);
    for (size_t i = 0; i < 32; ++i) {
        if (dst.gpr[i] != src.gpr[i]) dst.gpr[i] = ctx.make_ite(ec, src.gpr[i], dst.gpr[i]);
        if (dst.vec_lo[i] != src.vec_lo[i]) dst.vec_lo[i] = ctx.make_ite(ec, src.vec_lo[i], dst.vec_lo[i]);
        if (dst.vec_hi[i] != src.vec_hi[i]) dst.vec_hi[i] = ctx.make_ite(ec, src.vec_hi[i], dst.vec_hi[i]);
    }
    merge_slot_map(ctx, dst.vregs, ec, src.vregs,
                   [&](uint32_t id) { return env.get_vreg_init(ctx, id); });
    merge_slot_map(ctx, dst.vreg_hi, ec, src.vreg_hi,
                   [&](uint32_t id) { return env.get_vreg_hi_init(ctx, id); });
    merge_slot_map(ctx, dst.spill_slots, ec, src.spill_slots,
                   [&](int32_t s) { return env.get_spill_init(ctx, s); });
    merge_slot_map(ctx, dst.local_slots, ec, src.local_slots,
                   [&](int32_t o) { return env.get_local_init(ctx, o); });
    merge_slot_map(ctx, dst.local_slots_hi, ec, src.local_slots_hi,
                   [&](int32_t o) { return env.get_local_hi_init(ctx, o); });

    auto mb = [&](BVNodeId& d, BVNodeId s) {
        if (d != s) {
            d = ctx.make_ite(ec, s, d);
            dst.nzcv.from_subs = false;
        }
    };
    mb(dst.nzcv.n, src.nzcv.n);
    mb(dst.nzcv.z, src.nzcv.z);
    mb(dst.nzcv.c, src.nzcv.c);
    mb(dst.nzcv.v, src.nzcv.v);
    dst.uses_vec128 = dst.uses_vec128 || src.uses_vec128;
}

void compute_arm64_lir_rpo(const LirFunction& fn, const std::unordered_map<uint32_t, size_t>& id_to_idx,
                           size_t bi, std::vector<uint8_t>& visited, std::vector<size_t>& postorder) {
    if (bi >= fn.blocks.size() || visited[bi]) return;
    visited[bi] = 1;
    const LirBlock* bb = fn.blocks[bi].get();
    bool has_uncond_end = false;
    for (const auto& inst : bb->instructions) {
        if (!inst) continue;
        const LirOpcode op = inst->opcode;
        if (op == LirOpcode::Jmp) {
            for (const auto& u : inst->uses) {
                if (u.is_label()) {
                    auto it = id_to_idx.find(u.label_id);
                    if (it != id_to_idx.end()) compute_arm64_lir_rpo(fn, id_to_idx, it->second, visited, postorder);
                }
            }
            has_uncond_end = true;
        } else if (op == LirOpcode::Jcc) {
            for (const auto& u : inst->uses) {
                if (u.is_label()) {
                    auto it = id_to_idx.find(u.label_id);
                    if (it != id_to_idx.end()) compute_arm64_lir_rpo(fn, id_to_idx, it->second, visited, postorder);
                }
            }
        } else if (op == LirOpcode::Ret || op == LirOpcode::Trap) {
            has_uncond_end = true;
        }
    }
    if (!has_uncond_end && bi + 1 < fn.blocks.size()) compute_arm64_lir_rpo(fn, id_to_idx, bi + 1, visited, postorder);
    postorder.push_back(bi);
}

struct PendingIncoming {
    BVNodeId edge_cond = 0;
    Arm64ExecState state;
};

} // namespace

void Arm64EntryInitEnv::ensure_init(BVContext& ctx) {
    if (initialized) return;
    for (uint8_t i = 0; i < 31; ++i) {
        auto g = static_cast<aarch64::GPR>(i);
        gprs[i] = ctx.make_var(std::string(aarch64::to_string(g, aarch64::OperandSize::Xword)), 64, false);
    }
    gprs[static_cast<size_t>(GPR::FP)] = ctx.make_const(kArm64CanonicalFp, 64);
    gprs[static_cast<size_t>(GPR::SP)] = ctx.make_const(kArm64CanonicalFp, 64);
    for (uint8_t i = 0; i < 32; ++i) {
        std::string vn = "v" + std::to_string(i);
        vec_lo[i] = ctx.make_var(vn + "_lo", 64, true);
        vec_hi[i] = ctx.make_var(vn + "_hi", 64, true);
    }
    nzcv_n = ctx.make_var("init_n", 1, false);
    nzcv_z = ctx.make_var("init_z", 1, false);
    nzcv_c = ctx.make_var("init_c", 1, false);
    nzcv_v = ctx.make_var("init_v", 1, false);
    initialized = true;
}

Arm64LirExecResult symbolically_execute_arm64_lir(
    BVContext& ctx, const Function& mir_fn, const LirFunction& lir_fn,
    const std::vector<BVNodeId>& param_vars, const std::vector<std::vector<BVNodeId>>& param_vec_vars,
    InitMemEnv& init_mem, const EquivOptions& opts, Arm64EntryInitEnv* shared_entry_env) {

    Arm64LirExecResult out;
    out.completed = ctx.make_const(0, 1);
    out.trapped = ctx.make_const(0, 1);
    out.returned = ctx.make_const(0, 1);
    uint32_t ret_w = type_bv_width(mir_fn.return_type());
    out.ret_val = ret_w > 0 ? ctx.make_const(0, ret_w) : 0;
    if (mir_fn.return_type().is_v128()) {
        uint32_t ew = type_bv_width(mir_fn.return_type().element_type());
        out.ret_vec.assign(mir_fn.return_type().vector_lanes(), ctx.make_const(0, ew ? ew : 32));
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
    compute_arm64_lir_rpo(lir_fn, id_to_idx, 0, visited, postorder);
    std::reverse(postorder.begin(), postorder.end());
    std::vector<size_t> rpo_pos(lir_fn.blocks.size(), SIZE_MAX);
    for (size_t i = 0; i < postorder.size(); ++i) rpo_pos[postorder[i]] = i;

    Arm64EntryInitEnv local_entry_env;
    Arm64EntryInitEnv& entry_env = shared_entry_env ? *shared_entry_env : local_entry_env;
    entry_env.ensure_init(ctx);

    Arm64InitEnv env;
    for (size_t i = 0; i < 32; ++i) {
        env.gpr_init[i] = entry_env.gprs[i];
        env.vec_lo_init[i] = entry_env.vec_lo[i];
        env.vec_hi_init[i] = entry_env.vec_hi[i];
    }
    env.nzcv_init.n = entry_env.nzcv_n;
    env.nzcv_init.z = entry_env.nzcv_z;
    env.nzcv_init.c = entry_env.nzcv_c;
    env.nzcv_init.v = entry_env.nzcv_v;
    env.shared_mem = &init_mem;

    std::unordered_set<int32_t> readonly_constant_slots;
    Arm64ExecState seed;
    for (int i = 0; i < 32; ++i) {
        seed.gpr[i] = env.gpr_init[i];
        seed.vec_lo[i] = env.vec_lo_init[i];
        seed.vec_hi[i] = env.vec_hi_init[i];
        out.ret_gprs[i] = env.gpr_init[i];
        out.ret_vec_lo[i] = env.vec_lo_init[i];
    }
    seed.nzcv = env.nzcv_init;
    seed.shared_stores = &out.stores;
    seed.caller_mem_accesses = &out.caller_mem_accesses;
    seed.readonly_constant_slots = &readonly_constant_slots;
    seed.local_slot_base = kArm64LocalSlotBase;
    seed.canonical_fp = kArm64CanonicalFp;
    for (const auto& [slot, imm] : lir_fn.frame.constant_slots) {
        seed.spill_slots[slot] = ctx.make_const(static_cast<uint64_t>(imm), 64);
        readonly_constant_slots.insert(slot);
    }

    // Seed ABI parameters identically to AArch64ISel::lower_entry_parameters.
    size_t gpr_idx = 0, fpr_idx = 0, stack_bytes = 0;
    const bool is_apple = (lir_fn.calling_conv.kind() == CallingConvKind::AppleAAPCS64);
    const BVNodeId always = ctx.make_const(1, 1);
    for (size_t i = 0; i < mir_fn.param_count(); ++i) {
        Type pt = mir_fn.param_type(i);
        if (pt.is_v256()) {
            out.supported = false;
            out.error_msg = "v256 parameters not yet supported in AArch64 ISel verifier";
            return out;
        }
        uint8_t sz = static_cast<uint8_t>(pt.size_in_bytes());
        if (sz == 0) sz = 8;

        auto alloc_caller_offset = [&]() -> int32_t {
            size_t align = is_apple ? ((sz >= 16) ? 16 : (sz >= 8 ? 8 : (sz >= 4 ? 4 : (sz >= 2 ? 2 : 1))))
                                    : ((sz >= 16) ? 16 : 8);
            stack_bytes = (stack_bytes + align - 1) & ~(align - 1);
            int32_t off = static_cast<int32_t>(stack_bytes);
            stack_bytes += is_apple ? sz : ((sz >= 16) ? 16 : 8);
            return off;
        };

        if (pt.is_v128()) {
            auto [vlo, vhi] = pack_v128_lanes(ctx, pt, param_vec_vars[i]);
            if (fpr_idx < 8) {
                seed.vec_lo[fpr_idx] = vlo;
                seed.vec_hi[fpr_idx] = vhi;
                ++fpr_idx;
            } else {
                int32_t off = alloc_caller_offset();
                BVNodeId a_lo = ctx.make_const(kArm64CanonicalFp + static_cast<uint64_t>(static_cast<int64_t>(-1 - off)), 64);
                BVNodeId a_hi = ctx.make_const(kArm64CanonicalFp + static_cast<uint64_t>(static_cast<int64_t>(-1 - off)) + 8ULL, 64);
                out.stores.push_back({always, a_lo, 8, vlo, true, true});
                out.stores.push_back({always, a_hi, 8, vhi, true, true});
            }
            seed.uses_vec128 = true;
        } else if (pt.is_float()) {
            BVNodeId pv = fit_width(ctx, param_vars[i], 64, false);
            if (fpr_idx < 8) {
                seed.vec_lo[fpr_idx] = pv;
                seed.vec_hi[fpr_idx] = ctx.make_const(0, 64);
                ++fpr_idx;
            } else {
                int32_t off = alloc_caller_offset();
                BVNodeId saddr = ctx.make_const(kArm64CanonicalFp + static_cast<uint64_t>(static_cast<int64_t>(-1 - off)), 64);
                out.stores.push_back({always, saddr, sz, fit_width(ctx, param_vars[i], sz * 8u, false), true, true});
            }
        } else {
            BVNodeId pv = fit_width(ctx, param_vars[i], 64, false);
            if (gpr_idx < 8) {
                seed.gpr[gpr_idx++] = pv;
            } else {
                int32_t off = alloc_caller_offset();
                BVNodeId saddr = ctx.make_const(kArm64CanonicalFp + static_cast<uint64_t>(static_cast<int64_t>(-1 - off)), 64);
                out.stores.push_back({always, saddr, sz, fit_width(ctx, param_vars[i], sz * 8u, false), true, true});
            }
        }
    }

    const uint32_t max_level = opts.loop_unroll_bound;
    std::vector<std::vector<std::vector<PendingIncoming>>> incoming(
        max_level + 1, std::vector<std::vector<PendingIncoming>>(postorder.size()));
    incoming[0][0].push_back({ctx.make_const(1, 1), std::move(seed)});

    auto route_label = [&](size_t src_rpo, uint32_t level, BVNodeId edge_cond, uint32_t label_id,
                           const Arm64ExecState& st) {
        if (ctx.nodes()[edge_cond].op == BVOp::Const && ctx.nodes()[edge_cond].imm == 0) return;
        auto it = id_to_idx.find(label_id);
        if (it == id_to_idx.end() || rpo_pos[it->second] == SIZE_MAX) {
            out.supported = false;
            out.error_msg = "Unknown or unreachable AArch64 LIR branch target label";
            return;
        }
        size_t dst_rpo = rpo_pos[it->second];
        uint32_t dst_level = (dst_rpo <= src_rpo) ? (level + 1) : level;
        if (dst_level > max_level) {
            out.hit_truncation = true;
            return;
        }
        incoming[dst_level][dst_rpo].push_back({edge_cond, st});
    };

    for (uint32_t level = 0; level <= max_level; ++level) {
        for (size_t ri = 0; ri < postorder.size(); ++ri) {
            auto& edges = incoming[level][ri];
            if (edges.empty()) continue;

            BVNodeId cur_cond = edges[0].edge_cond;
            Arm64ExecState st = std::move(edges[0].state);
            for (size_t ei = 1; ei < edges.size(); ++ei) {
                merge_arm64_state(ctx, env, st, cur_cond, edges[ei].edge_cond, edges[ei].state);
            }
            edges.clear();

            const LirBlock* bb = lir_fn.blocks[postorder[ri]].get();
            bool terminated = false;

            auto emit_trap = [&](BVNodeId trap_c) {
                BVNodeId trap_now = ctx.make_binary(BVOp::And, cur_cond, trap_c, 1);
                out.trapped = ctx.make_binary(BVOp::Or, out.trapped, trap_now, 1);
                out.completed = ctx.make_binary(BVOp::Or, out.completed, trap_now, 1);
                cur_cond = ctx.make_binary(BVOp::And, cur_cond, ctx.make_unary(BVOp::Not, trap_c, 1), 1);
            };

            for (const auto& ip : bb->instructions) {
                if (!ip) continue;
                if (ctx.nodes()[cur_cond].op == BVOp::Const && ctx.nodes()[cur_cond].imm == 0) {
                    terminated = true;
                    break;
                }
                const LirInst& inst = *ip;
                const LirOpcode op = inst.opcode;
                st.path_cond = cur_cond;

                if (op == LirOpcode::Trap) {
                    out.trapped = ctx.make_binary(BVOp::Or, out.trapped, cur_cond, 1);
                    out.completed = ctx.make_binary(BVOp::Or, out.completed, cur_cond, 1);
                    cur_cond = ctx.make_const(0, 1);
                    terminated = true;
                    break;
                }
                if (op == LirOpcode::Ret) {
                    const bool first_ret = (ctx.nodes()[out.returned].op == BVOp::Const &&
                                            ctx.nodes()[out.returned].imm == 0);
                    out.returned = ctx.make_binary(BVOp::Or, out.returned, cur_cond, 1);
                    out.completed = ctx.make_binary(BVOp::Or, out.completed, cur_cond, 1);
                    for (size_t i = 0; i < 32; ++i) {
                        out.ret_gprs[i] = first_ret ? st.gpr[i] : ctx.make_ite(cur_cond, st.gpr[i], out.ret_gprs[i]);
                        out.ret_vec_lo[i] = first_ret ? st.vec_lo[i] : ctx.make_ite(cur_cond, st.vec_lo[i], out.ret_vec_lo[i]);
                    }
                    if (!mir_fn.return_type().is_void()) {
                        if (mir_fn.return_type().is_v128()) {
                            std::vector<BVNodeId> rlanes =
                                unpack_v128_lanes(ctx, mir_fn.return_type(), st.vec_lo[0], st.vec_hi[0]);
                            for (size_t li = 0; li < out.ret_vec.size() && li < rlanes.size(); ++li) {
                                out.ret_vec[li] = first_ret ? rlanes[li]
                                                            : ctx.make_ite(cur_cond, rlanes[li], out.ret_vec[li]);
                            }
                        } else {
                            BVNodeId rv = mir_fn.return_type().is_float()
                                ? fit_width(ctx, st.vec_lo[0], ret_w, false)
                                : fit_width(ctx, st.gpr[0], ret_w, false);
                            out.ret_val = first_ret ? rv : ctx.make_ite(cur_cond, rv, out.ret_val);
                        }
                    }
                    terminated = true;
                    break;
                }
                if (op == LirOpcode::Idiv || op == LirOpcode::Idiv32 ||
                    op == LirOpcode::Div || op == LirOpcode::Div32) {
                    const uint32_t w = (op == LirOpcode::Idiv32 || op == LirOpcode::Div32) ? 32u : 64u;
                    const bool is_s = (op == LirOpcode::Idiv || op == LirOpcode::Idiv32);
                    BVNodeId a = arm64_read_op(ctx, env, st, inst.uses.size() >= 2 ? inst.uses[0] : inst.defs[0], w);
                    BVNodeId b = arm64_read_op(ctx, env, st, inst.uses.back(), w);
                    if (!st.supported) {
                        out.supported = false;
                        out.error_msg = st.error_msg;
                        return out;
                    }
                    BVNodeId trap_c = ctx.make_binary(BVOp::Eq, b, ctx.make_const(0, w), 1);
                    if (is_s) {
                        uint64_t smin = (w == 32) ? 0x80000000ULL : 0x8000000000000000ULL;
                        uint64_t neg1 = (w == 32) ? 0xFFFFFFFFULL : ~0ULL;
                        BVNodeId ovf = ctx.make_binary(
                            BVOp::And,
                            ctx.make_binary(BVOp::Eq, a, ctx.make_const(smin, w), 1),
                            ctx.make_binary(BVOp::Eq, b, ctx.make_const(neg1, w), 1), 1);
                        trap_c = ctx.make_binary(BVOp::Or, trap_c, ovf, 1);
                    }
                    emit_trap(trap_c);
                }

                st.has_cond_branch = false;
                st.has_uncond_branch = false;
                st.hit_readonly_constant_write = false;
                if (!execute_arm64_inst(ctx, env, st, inst) || !st.supported) {
                    out.supported = false;
                    out.error_msg = st.error_msg;
                    return out;
                }
                if (st.hit_readonly_constant_write) {
                    st.hit_readonly_constant_write = false;
                    emit_trap(ctx.make_const(1, 1));
                    terminated = true;
                    break;
                }

                if (st.has_cond_branch) {
                    BVNodeId taken = st.cond_branch_taken;
                    uint32_t target = st.cond_target_label;
                    st.has_cond_branch = false;
                    route_label(ri, level, ctx.make_binary(BVOp::And, cur_cond, taken, 1), target, st);
                    if (!out.supported) return out;
                    cur_cond = ctx.make_binary(BVOp::And, cur_cond, ctx.make_unary(BVOp::Not, taken, 1), 1);
                } else if (st.has_uncond_branch) {
                    uint32_t target = st.uncond_target_label;
                    st.has_uncond_branch = false;
                    route_label(ri, level, cur_cond, target, st);
                    if (!out.supported) return out;
                    terminated = true;
                    break;
                }
            }

            if (!terminated && postorder[ri] + 1 < lir_fn.blocks.size()) {
                route_label(ri, level, cur_cond, lir_fn.blocks[postorder[ri] + 1]->id, st);
                if (!out.supported) return out;
            }
        }
    }
    return out;
}

namespace {

struct BuiltArm64IselQuery {
    explicit BuiltArm64IselQuery(bool raw_no_rewrite = false) : ctx(raw_no_rewrite) {}
    BVContext ctx;
    SymExecOutput out_mir;
    Arm64LirExecResult out_lir;
    BVNodeId trap_diff = 0, ret_diff = 0, mem_diff = 0, mismatch = 0;
    EquivStatus early_status = EquivStatus::ProvenEquivalent;
    std::string early_diag;
};

BuiltArm64IselQuery build_arm64_isel_query(
    const Function& mir_fn, const LirFunction& lir_fn, const EquivOptions& opts,
    bool raw_no_rewrite, bool strict_certified) {

    BuiltArm64IselQuery q(raw_no_rewrite);
    std::vector<BVNodeId> param_vars(mir_fn.param_count(), 0);
    std::vector<std::vector<BVNodeId>> param_vec_vars(mir_fn.param_count());
    for (size_t i = 0; i < mir_fn.param_count(); ++i) {
        Type pt = mir_fn.param_type(i);
        if (pt.is_v128()) {
            uint32_t lanes = pt.vector_lanes();
            uint32_t ew = type_bv_width(pt.element_type());
            bool is_fp = pt.element_type().is_float();
            param_vec_vars[i].resize(lanes);
            for (uint32_t l = 0; l < lanes; ++l) {
                param_vec_vars[i][l] = q.ctx.make_var(
                    "arg" + std::to_string(i) + "_l" + std::to_string(l), ew, is_fp);
            }
        } else {
            uint32_t w = type_bv_width(pt);
            if (w == 0) {
                q.early_status = EquivStatus::Unsupported;
                q.early_diag = "Unsupported parameter type in AArch64 ISel verifier";
                return q;
            }
            param_vars[i] = q.ctx.make_var("arg" + std::to_string(i), w, pt.is_float());
        }
    }
    if (!mir_fn.return_type().is_void() && !mir_fn.return_type().is_v128() &&
        type_bv_width(mir_fn.return_type()) == 0) {
        q.early_status = EquivStatus::Unsupported;
        q.early_diag = "Unsupported return type in AArch64 ISel verifier";
        return q;
    }

    SymExecRegionConfig region_cfg;
    region_cfg.param_vec_vars = param_vec_vars;
    region_cfg.forbid_solver_rewrites = strict_certified;

    InitMemEnv init_mem;
    q.out_mir = symbolically_execute_mir_region(q.ctx, mir_fn, param_vars, init_mem, opts, region_cfg);
    if (!q.out_mir.supported || (strict_certified && (q.out_mir.has_type_error || !q.out_mir.guard_exits.empty()))) {
        q.early_status = EquivStatus::Unsupported;
        q.early_diag = !q.out_mir.guard_exits.empty()
            ? "MIR guards unsupported in certified AArch64 ISel"
            : (q.out_mir.error_msg.empty() ? "MIR symbolic execution unsupported" : q.out_mir.error_msg);
        return q;
    }
    q.out_lir = symbolically_execute_arm64_lir(
        q.ctx, mir_fn, lir_fn, param_vars, param_vec_vars, init_mem, opts);
    if (!q.out_lir.supported) {
        q.early_status = EquivStatus::Unsupported;
        q.early_diag = q.out_lir.error_msg;
        return q;
    }

    q.trap_diff = q.ctx.make_binary(BVOp::Xor, q.out_mir.trapped, q.out_lir.trapped, 1);
    BVNodeId no_trap = q.ctx.make_binary(
        BVOp::And, q.ctx.make_unary(BVOp::Not, q.out_mir.trapped, 1),
        q.ctx.make_unary(BVOp::Not, q.out_lir.trapped, 1), 1);
    BVNodeId both_ret = q.ctx.make_binary(BVOp::And, q.out_mir.returned, q.out_lir.returned, 1);
    BVNodeId can_cmp_ret = q.ctx.make_binary(BVOp::And, no_trap, both_ret, 1);
    q.ret_diff = strict_certified
        ? q.ctx.make_binary(BVOp::And, no_trap, q.ctx.make_binary(BVOp::Xor, q.out_mir.returned, q.out_lir.returned, 1), 1)
        : q.ctx.make_const(0, 1);
    if (mir_fn.return_type().is_v128()) {
        if (q.out_mir.ret_vec.size() != q.out_lir.ret_vec.size()) {
            q.early_status = EquivStatus::Unsupported;
            q.early_diag = "Vector return lane count mismatch in AArch64 ISel verifier";
            return q;
        }
        BVNodeId any_lane_ne = q.ctx.make_const(0, 1);
        for (size_t li = 0; li < q.out_mir.ret_vec.size(); ++li) {
            any_lane_ne = q.ctx.make_binary(
                BVOp::Or, any_lane_ne, q.ctx.make_binary(BVOp::Ne, q.out_mir.ret_vec[li], q.out_lir.ret_vec[li], 1), 1);
        }
        q.ret_diff = q.ctx.make_binary(BVOp::Or, q.ret_diff, q.ctx.make_binary(BVOp::And, can_cmp_ret, any_lane_ne, 1), 1);
    } else if (!mir_fn.return_type().is_void()) {
        q.ret_diff = q.ctx.make_binary(BVOp::Or, q.ret_diff,
            q.ctx.make_binary(BVOp::And, can_cmp_ret, q.ctx.make_binary(BVOp::Ne, q.out_mir.ret_val, q.out_lir.ret_val, 1), 1), 1);
    }

    q.mem_diff = q.ctx.make_const(0, 1);
    if (opts.check_memory) {
        std::vector<BVNodeId> check_addrs;
        auto add_addrs = [&](const std::vector<SymStore>& stores) {
            for (const auto& s : stores) {
                if (s.is_synthetic_stack_arg || (!strict_certified && s.is_local_alloca)) continue;
                for (uint32_t b = 0; b < s.num_bytes; ++b) {
                    BVNodeId ba = (b == 0) ? s.addr : q.ctx.make_binary(BVOp::Add, s.addr, q.ctx.make_const(b, 64), 64);
                    if (std::find(check_addrs.begin(), check_addrs.end(), ba) == check_addrs.end()) {
                        check_addrs.push_back(ba);
                    }
                }
            }
        };
        add_addrs(q.out_mir.stores);
        add_addrs(q.out_lir.stores);
        for (BVNodeId ba : check_addrs) {
            BVNodeId mb = read_byte_at(q.ctx, init_mem, q.out_mir.stores, ba);
            BVNodeId lb = read_byte_at(q.ctx, init_mem, q.out_lir.stores, ba);
            q.mem_diff = q.ctx.make_binary(BVOp::Or, q.mem_diff,
                q.ctx.make_binary(BVOp::And, no_trap, q.ctx.make_binary(BVOp::Ne, mb, lb, 1), 1), 1);
        }
    }
    q.mismatch = q.ctx.make_binary(BVOp::Or, q.trap_diff, q.ctx.make_binary(BVOp::Or, q.ret_diff, q.mem_diff, 1), 1);
    return q;
}

std::string format_arm64_isel_cex(const Function& mir_fn, const BuiltArm64IselQuery& q, const std::vector<uint64_t>& model) {
    std::ostringstream diag;
    diag << "MIR != AArch64 LIR counterexample in @" << mir_fn.name()
         << " (trap_diff=" << q.ctx.eval_concrete(q.trap_diff, model)
         << ", ret_diff=" << q.ctx.eval_concrete(q.ret_diff, model)
         << ", mem_diff=" << q.ctx.eval_concrete(q.mem_diff, model);
    if (q.out_mir.ret_val != 0 && q.out_lir.ret_val != 0) {
        diag << ", mir_ret=0x" << std::hex << q.ctx.eval_concrete(q.out_mir.ret_val, model)
             << ", lir_ret=0x" << q.ctx.eval_concrete(q.out_lir.ret_val, model);
    }
    diag << ")";
    return diag.str();
}

std::vector<certified_vc_detail::ExpectedVcItem> build_arm64_isel_vcs(BuiltArm64IselQuery& q) {
    std::vector<certified_vc_detail::ExpectedVcItem> vcs = {{"arm64_isel_mismatch", q.mismatch}};
    const bool m_done = q.ctx.nodes()[q.out_mir.completed].op == BVOp::Const && q.ctx.nodes()[q.out_mir.completed].imm == 1;
    const bool l_done = q.ctx.nodes()[q.out_lir.completed].op == BVOp::Const && q.ctx.nodes()[q.out_lir.completed].imm == 1;
    if (!m_done || !l_done) {
        BVNodeId both = q.ctx.make_binary(BVOp::And, q.out_mir.completed, q.out_lir.completed, 1);
        vcs.push_back({"arm64_isel_no_truncation", q.ctx.make_unary(BVOp::Not, both, 1)});
    }
    return vcs;
}

} // namespace

EquivResult verify_arm64_isel_equivalence(
    const Function& mir_fn, const LirFunction& lir_fn, const EquivOptions& opts) {
    EquivResult res;
    BuiltArm64IselQuery q = build_arm64_isel_query(mir_fn, lir_fn, opts, false, false);
    if (q.early_status != EquivStatus::ProvenEquivalent) return {q.early_status, {}, q.early_diag};
    SolveOutcome solved = solve_nonzero(q.ctx, q.mismatch, opts.max_sat_conflicts);
    if (solved.status == SolveOutcome::Unsat) {
        if (q.out_mir.hit_truncation || q.out_lir.hit_truncation) {
            return {EquivStatus::Unknown, {}, "Bounded loop unrolling truncated AArch64 ISel check"};
        }
        return {EquivStatus::ProvenEquivalent, {}, {}};
    }
    if (solved.status == SolveOutcome::Unknown) {
        return {EquivStatus::Unknown, {}, "Solver returned Unknown for AArch64 ISel check"};
    }
    return {EquivStatus::Counterexample, {}, format_arm64_isel_cex(mir_fn, q, solved.model)};
}

CertifiedMirEquivResult verify_arm64_isel_equivalence_certified(
    const Function& mir_fn, const LirFunction& lir_fn, const CertifiedMirEquivOptions& opts) {
    using namespace certified_vc_detail;
    BuiltArm64IselQuery q = build_arm64_isel_query(mir_fn, lir_fn, opts.equiv_opts, opts.raw_no_rewrite, true);
    if (q.early_status != EquivStatus::ProvenEquivalent) {
        CertifiedMirEquivResult out;
        out.constructed_without_rewrites = opts.raw_no_rewrite;
        out.equiv = {q.early_status, {}, q.early_diag};
        return out;
    }
    if (q.out_mir.hit_truncation || q.out_lir.hit_truncation) {
        CertifiedMirEquivResult out;
        out.constructed_without_rewrites = opts.raw_no_rewrite;
        out.equiv = {EquivStatus::Unknown, {}, "Bounded loop unrolling truncated certified AArch64 ISel check"};
        return out;
    }
    return solve_vc_list_certified_result(
        q.ctx, build_arm64_isel_vcs(q), "MIR == AArch64 LIR certified query for @" + std::string(mir_fn.name()), opts,
        [&](const std::vector<uint64_t>& model) { return format_arm64_isel_cex(mir_fn, q, model); });
}

bool verify_arm64_isel_certificate(
    const Function& mir_fn, const LirFunction& lir_fn, const CertifiedMirEquivResult& cert,
    const CertifiedMirEquivOptions& opts, std::string* err_out) {
    using namespace certified_vc_detail;
    BuiltArm64IselQuery q = build_arm64_isel_query(mir_fn, lir_fn, opts.equiv_opts, opts.raw_no_rewrite, true);
    if (q.early_status != EquivStatus::ProvenEquivalent || q.out_mir.hit_truncation || q.out_lir.hit_truncation) {
        return fail_cert(err_out, "re-derived AArch64 ISel query failed or truncated: " + q.early_diag);
    }
    return verify_vc_list_result_zero_sat(
        q.ctx, build_arm64_isel_vcs(q), "MIR == AArch64 LIR certified query for @" + std::string(mir_fn.name()),
        cert, opts, err_out);
}

EquivResult verify_arm64_isel(const Function& mir_fn, const EquivOptions& opts) {
    Target target = Target::aarch64_macos();
    CallingConvention cc = CallingConvention::apple_aapcs64();
    aarch64::AArch64ISel isel(target, cc);
    std::unique_ptr<LirFunction> lir_fn = isel.lower(mir_fn);
    if (!lir_fn) return {EquivStatus::Unsupported, {}, "AArch64ISel::lower returned null"};
    return verify_arm64_isel_equivalence(mir_fn, *lir_fn, opts);
}

CertifiedMirEquivResult verify_arm64_isel_certified(const Function& mir_fn, const CertifiedMirEquivOptions& opts) {
    Target target = Target::aarch64_macos();
    CallingConvention cc = CallingConvention::apple_aapcs64();
    aarch64::AArch64ISel isel(target, cc);
    std::unique_ptr<LirFunction> lir_fn = isel.lower(mir_fn);
    if (!lir_fn) {
        CertifiedMirEquivResult out;
        out.equiv = {EquivStatus::Unsupported, {}, "AArch64ISel::lower returned null"};
        return out;
    }
    return verify_arm64_isel_equivalence_certified(mir_fn, *lir_fn, opts);
}

} // namespace brass::verify
