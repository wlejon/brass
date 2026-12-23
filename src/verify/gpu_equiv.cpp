#include "gpu_equiv_internal.hpp"
#include <brass/target/ptx/ptx_cleanup.hpp>
#include <brass/target/ptx/ptx_isel.hpp>
#include <brass/target/spirv/spirv_isel.hpp>
#include <brass/verify/gpu_equiv.h>
#include <algorithm>
#include <cstring>
#include <sstream>

namespace brass::verify {

uint32_t gpu_type_bv_width(Type t) noexcept {
    if (t.is_void()) return 0;
    if (t.is_pointer() || t.is_i64() || t.kind() == TypeKind::F64) return 64;
    if (t.is_i8()) return 8;
    if (t.is_i16() || t.is_half_float()) return 16;
    return 32;
}

BVNodeId gpu_coerce_width(BVContext& ctx, BVNodeId node, uint32_t target_w, bool sign_ext) {
    if (target_w == 0) return 0;
    uint32_t cur_w = ctx.width(node);
    if (cur_w == target_w) return node;
    if (cur_w < target_w) return bv_ext(ctx, sign_ext, target_w, node);
    return bv_extract(ctx, target_w - 1, 0, node);
}

uint32_t shift_for_elem_bytes(uint32_t elem_bytes) noexcept {
    return (elem_bytes == 8) ? 3 : (elem_bytes == 4) ? 2 : (elem_bytes == 2) ? 1 : 0;
}

BVNodeId GpuSymEnv::read_init_byte(
    BVContext& ctx,
    std::vector<ByteEntry>& table,
    std::string_view prefix,
    BVNodeId byte_addr) {
    for (const auto& entry : table) {
        if (entry.addr == byte_addr) return entry.val;
    }
    std::string vname = std::string(prefix) + "_" + std::to_string(table.size());
    BVNodeId fresh = ctx.make_var(vname, 8);
    if (!abstract_uf) {
        for (const auto& entry : table) {
            BVNodeId same = bv_bin(ctx, BVOp::Eq, 1, byte_addr, entry.addr);
            fresh = bv_ite(ctx, 8, same, entry.val, fresh);
        }
    }
    table.push_back({byte_addr, fresh});
    return fresh;
}

BVNodeId GpuSymEnv::read_mem(
    BVContext& ctx,
    bool is_shared,
    const std::vector<GpuSymStore>& stores,
    BVNodeId addr,
    uint32_t num_bytes) {
    addr = gpu_coerce_width(ctx, addr, 64, false);
    constexpr uint64_t kLow36Cap = (1ULL << 36);
    uint64_t rd_desc_key = 0, rd_max_low36 = 0;
    const bool rd_has_desc_key = !is_shared &&
        extract_gpu_desc_space_key(ctx, addr, rd_desc_key, rd_max_low36) &&
        num_bytes <= kLow36Cap && rd_max_low36 <= kLow36Cap - num_bytes;
    if (abstract_uf && stores.size() > 8) {
        std::string sym_abs = (is_shared && shared_bar_epoch > 0)
            ? ("gpu_smem_e" + std::to_string(shared_bar_epoch) + "_abs")
            : (!is_shared && global_loop_epoch > 0)
            ? ("gpu_gmem_e" + std::to_string(global_loop_epoch) + "_abs")
            : (is_shared ? "gpu_smem_abs" : "gpu_gmem_abs");
        return eval_uf(
            ctx,
            sym_abs,
            {addr, bv_const(ctx, 32, static_cast<uint32_t>(stores.size()))},
            num_bytes * 8,
            false);
    }
    auto& init_table = is_shared ? shared_init_bytes : global_init_bytes;
    std::string_view prefix = is_shared ? "gpu_smem_b" : "gpu_gmem_b";
    std::string epoch_sym = (is_shared && shared_bar_epoch > 0)
        ? ("gpu_smem_e" + std::to_string(shared_bar_epoch))
        : (!is_shared && global_loop_epoch > 0)
        ? ("gpu_gmem_e" + std::to_string(global_loop_epoch))
        : std::string{};
    BVNodeId result = 0;
    for (uint32_t b = 0; b < num_bytes; ++b) {
        BVNodeId b_addr = (b == 0)
            ? addr
            : gpu_add_addr64(ctx, addr, bv_const(ctx, 64, b));
        BVNodeId byte_val = epoch_sym.empty()
            ? read_init_byte(ctx, init_table, prefix, b_addr)
            : eval_uf(ctx, epoch_sym, {b_addr}, 8, false);
        for (const auto& st : stores) {
            if (rd_has_desc_key) {
                uint64_t st_desc_key = 0, st_max_low36 = 0;
                if (extract_gpu_desc_space_key(ctx, st.addr, st_desc_key, st_max_low36) &&
                    st.num_bytes <= kLow36Cap && st_max_low36 <= kLow36Cap - st.num_bytes &&
                    st_desc_key != rd_desc_key) {
                    continue;
                }
            }
            for (uint32_t sb = 0; sb < st.num_bytes; ++sb) {
                BVNodeId sb_addr = (sb == 0)
                    ? st.addr
                    : gpu_add_addr64(ctx, st.addr, bv_const(ctx, 64, sb));
                BVNodeId addr_eq = bv_bin(ctx, BVOp::Eq, 1, b_addr, sb_addr);
                BVNodeId hit = bv_bin(ctx, BVOp::And, 1, st.guard, addr_eq);
                if (bv_node(ctx, hit).op == BVOp::Const && bv_node(ctx, hit).imm == 0) continue;
                BVNodeId st_byte = bv_extract(ctx, sb * 8 + 7, sb * 8, st.val);
                byte_val = bv_ite(ctx, 8, hit, st_byte, byte_val);
            }
        }
        result = (b == 0) ? byte_val : ctx.make_concat(byte_val, result);
    }
    return result;
}

BVNodeId GpuSymEnv::eval_uf(
    BVContext& ctx,
    std::string_view sym,
    const std::vector<BVNodeId>& args,
    uint32_t ret_width,
    bool is_float) {
    bool all_const = true;
    for (BVNodeId a : args) {
        if (bv_node(ctx, a).op != BVOp::Const) { all_const = false; break; }
    }
    if (all_const && is_float && args.size() == 2 && ret_width == 32) {
        uint32_t u0 = static_cast<uint32_t>(bv_node(ctx, args[0]).imm);
        uint32_t u1 = static_cast<uint32_t>(bv_node(ctx, args[1]).imm);
        float f0 = 0.0f, f1 = 0.0f;
        std::memcpy(&f0, &u0, 4);
        std::memcpy(&f1, &u1, 4);
        float fres = 0.0f;
        bool folded = true;
        if (sym == "fp_add") fres = f0 + f1;
        else if (sym == "fp_sub") fres = f0 - f1;
        else if (sym == "fp_mul") fres = f0 * f1;
        else if (sym == "fp_div") fres = f0 / f1;
        else folded = false;
        if (folded) {
            uint32_t ures = 0;
            std::memcpy(&ures, &fres, 4);
            return bv_const(ctx, 32, ures);
        }
    }
    UfKey key{std::string(sym), ret_width, args};
    const size_t spv_seen_idx = uf_in_phase2 ? uf_phase2_seen[key.sym]++ : 0u;
    if (auto it = uf_exact_cache.find(key); it != uf_exact_cache.end()) {
        if (!uf_in_phase2) uf_phase1_seq[key.sym].push_back(it->second);
        return uf_calls[it->second].ret_val;
    }
    // Proof-carrying congruence cut-elimination (phase 2 MIR<->SPIR-V):
    // when a SPIR-V UF call misses exact hash-consing, check its matching MIR
    // call(s); if `domain => args == mir_args` is certified and recorded as an
    // explicit LRAT lemma VC in the bundle, reuse `mir_entry.ret_val` directly.
    if (uf_in_phase2 && uf_certify_args_eq) {
        auto pit = uf_phase1_seq.find(key.sym);
        if (pit != uf_phase1_seq.end() && !pit->second.empty()) {
            const auto& seq = pit->second;
            auto try_match = [&](size_t eidx) -> BVNodeId {
                const auto& entry = uf_calls[eidx];
                if (entry.args.size() != args.size() || ctx.width(entry.ret_val) != ret_width) return 0u;
                // Quick syntactic rejection before proving per-argument equality lemmas.
                for (size_t i = 0; i < args.size(); ++i) {
                    if (ctx.width(args[i]) != ctx.width(entry.args[i])) return 0u;
                    if (args[i] == entry.args[i]) continue;
                    BVNodeId ne_i = bv_bin(ctx, BVOp::Ne, 1, args[i], entry.args[i]);
                    if (bv_node(ctx, ne_i).op == BVOp::Const && bv_node(ctx, ne_i).imm == 1) return 0u;
                }
                for (size_t i = 0; i < args.size(); ++i) {
                    if (args[i] == entry.args[i]) continue;
                    BVNodeId ne_i = bv_bin(ctx, BVOp::Ne, 1, args[i], entry.args[i]);
                    if (bv_node(ctx, ne_i).op == BVOp::Const && bv_node(ctx, ne_i).imm == 0) continue;
                    if (!uf_certify_args_eq(ne_i)) return 0u;
                }
                uf_exact_cache.emplace(std::move(key), eidx);
                return entry.ret_val;
            };
            // Check exact aligned MIR call index (O(1) per miss).
            if (spv_seen_idx < seq.size()) {
                if (BVNodeId m = try_match(seq[spv_seen_idx])) return m;
            }
        }
    }
    std::string vname = "uf_" + key.sym + "_" + std::to_string(uf_calls.size());
    BVNodeId res = ctx.make_var(vname, ret_width);
    auto& bucket = uf_by_sym[key.sym];
    // Sound Ackermann congruence: full within small buckets (<=24), or O(1)
    // windowed MIR<->SPIR-V pairing in phase 2 so large unrolled loops stay O(N).
    auto apply_ackermann_entry = [&](size_t eidx) {
        const auto& entry = uf_calls[eidx];
        if (entry.args.size() != args.size() || ctx.width(entry.ret_val) != ret_width) {
            return;
        }
        BVNodeId args_eq = bv_true(ctx);
        for (size_t i = 0; i < args.size(); ++i) {
            if (ctx.width(args[i]) != ctx.width(entry.args[i])) return;
            BVNodeId eq_i = bv_bin(ctx, BVOp::Eq, 1, args[i], entry.args[i]);
            if (bv_node(ctx, eq_i).op == BVOp::Const && bv_node(ctx, eq_i).imm == 0) return;
            args_eq = bv_bin(ctx, BVOp::And, 1, args_eq, eq_i);
        }
        res = bv_ite(ctx, ret_width, args_eq, entry.ret_val, res);
    };
    const bool full_ack = (!abstract_uf && bucket.size() <= 24u) || sym == "gpu_warp_bfly_reduce";
    if (full_ack) {
        for (size_t eidx : bucket) apply_ackermann_entry(eidx);
    } else if (!abstract_uf && uf_in_phase2) {
        auto pit = uf_phase1_seq.find(key.sym);
        if (pit != uf_phase1_seq.end() && !pit->second.empty()) {
            const auto& seq = pit->second;
            const size_t lo = (spv_seen_idx > 6u) ? (spv_seen_idx - 6u) : 0u;
            const size_t hi = std::min(seq.size(), spv_seen_idx + 7u);
            for (size_t k = lo; k < hi; ++k) apply_ackermann_entry(seq[k]);
        }
    }
    const size_t new_idx = uf_calls.size();
    uf_calls.push_back({key.sym, args, res});
    bucket.push_back(new_idx);
    if (!uf_in_phase2) uf_phase1_seq[key.sym].push_back(new_idx);
    uf_exact_cache.emplace(std::move(key), new_idx);
    return res;
}

BVNodeId GpuSymEnv::eval_shuffle_mode(BVContext& ctx, uint32_t mode, BVNodeId val32, BVNodeId delta32) {
    val32 = gpu_coerce_width(ctx, val32, 32, false);
    delta32 = gpu_coerce_width(ctx, delta32, 32, false);
    BVNodeId c31 = bv_const(ctx, 32, 31);
    BVNodeId src = 0;
    if (mode == 0) { // down
        BVNodeId j = bv_bin(ctx, BVOp::Add, 32, raw_subgroup_lane, delta32);
        BVNodeId seg_plus_d = bv_bin(ctx, BVOp::Add, 32, laneid, delta32);
        BVNodeId ok = bv_bin(ctx, BVOp::Ule, 1, seg_plus_d, c31);
        src = bv_ite(ctx, 32, ok, j, raw_subgroup_lane);
    } else if (mode == 1) { // up
        BVNodeId j = bv_bin(ctx, BVOp::Sub, 32, raw_subgroup_lane, delta32);
        BVNodeId ok = bv_bin(ctx, BVOp::Uge, 1, laneid, delta32);
        src = bv_ite(ctx, 32, ok, j, raw_subgroup_lane);
    } else if (mode == 2) { // bfly / xor
        BVNodeId d_masked = bv_bin(ctx, BVOp::And, 32, delta32, c31);
        BVNodeId x = bv_bin(ctx, BVOp::Xor, 32, laneid, d_masked);
        src = bv_bin(ctx, BVOp::Or, 32, lanebase, x);
    } else { // idx
        BVNodeId d_masked = bv_bin(ctx, BVOp::And, 32, delta32, c31);
        src = bv_bin(ctx, BVOp::Or, 32, lanebase, d_masked);
    }
    return eval_uf(ctx, "gpu_shfl", {val32, src}, 32, false);
}

void init_gpu_sym_env(
    BVContext& ctx,
    GpuSymEnv& env,
    const std::vector<Type>& param_types,
    std::string_view thread_suffix,
    const uint32_t* fixed_ntid,
    const uint32_t* max_tid_bounds,
    const uint32_t* max_ctaid_bounds) {
    env.param_types = param_types;
    env.param_vars.clear();
    env.global_init_bytes.clear();
    env.shared_init_bytes.clear();
    env.uf_calls.clear();
    env.uf_exact_cache.clear();
    env.uf_by_sym.clear();
    env.uf_phase1_seq.clear();
    env.uf_phase2_seen.clear();
    env.uf_in_phase2 = false;
    for (size_t i = 0; i < param_types.size(); ++i) {
        uint32_t w = gpu_type_bv_width(param_types[i]);
        if (w == 0) w = 64;
        env.param_vars.push_back(ctx.make_var("gpu_param_" + std::to_string(i), w));
    }
    std::string suf(thread_suffix);
    const char* dims[3] = {"x", "y", "z"};
    BVNodeId bounds = bv_true(ctx);
    for (int d = 0; d < 3; ++d) {
        env.tid[d] = ctx.make_var(std::string("gpu_tid_") + dims[d] + suf, 32);
        env.ctaid[d] = ctx.make_var(std::string("gpu_ctaid_") + dims[d] + suf, 32);
        if (fixed_ntid) {
            env.ntid[d] = bv_const(ctx, 32, fixed_ntid[d]);
        } else {
            env.ntid[d] = ctx.make_var(std::string("gpu_ntid_") + dims[d], 32);
        }
        env.nctaid[d] = ctx.make_var(std::string("gpu_nctaid_") + dims[d], 32);
        env.global_tid[d] = bv_bin(
            ctx, BVOp::Add, 32,
            bv_bin(ctx, BVOp::Mul, 32, env.ctaid[d], env.ntid[d]),
            env.tid[d]);
        uint32_t tid_lim = max_tid_bounds ? max_tid_bounds[d] : (d == 0 ? 1024u : 64u);
        uint32_t cta_lim = max_ctaid_bounds ? max_ctaid_bounds[d] : 65535u;
        bounds = bv_bin(ctx, BVOp::And, 1, bounds,
            bv_bin(ctx, BVOp::Ult, 1, env.tid[d], bv_const(ctx, 32, tid_lim)));
        bounds = bv_bin(ctx, BVOp::And, 1, bounds,
            bv_bin(ctx, BVOp::Ult, 1, env.ctaid[d], bv_const(ctx, 32, cta_lim)));
        bounds = bv_bin(ctx, BVOp::And, 1, bounds,
            bv_bin(ctx, BVOp::Ugt, 1, env.nctaid[d], bv_const(ctx, 32, 0)));
        bounds = bv_bin(ctx, BVOp::And, 1, bounds,
            bv_bin(ctx, BVOp::Ule, 1, env.nctaid[d], bv_const(ctx, 32, cta_lim)));
        bounds = bv_bin(ctx, BVOp::And, 1, bounds,
            bv_bin(ctx, BVOp::Ult, 1, env.ctaid[d], env.nctaid[d]));
        if (!fixed_ntid) {
            bounds = bv_bin(ctx, BVOp::And, 1, bounds,
                bv_bin(ctx, BVOp::Ugt, 1, env.ntid[d], bv_const(ctx, 32, 0)));
            bounds = bv_bin(ctx, BVOp::And, 1, bounds,
                bv_bin(ctx, BVOp::Ule, 1, env.ntid[d], bv_const(ctx, 32, 1024)));
            bounds = bv_bin(ctx, BVOp::And, 1, bounds,
                bv_bin(ctx, BVOp::Ult, 1, env.tid[d], env.ntid[d]));
        }
    }
    env.raw_subgroup_lane = ctx.make_var("gpu_raw_lane" + suf, 32);
    env.laneid = bv_bin(ctx, BVOp::And, 32, env.raw_subgroup_lane, bv_const(ctx, 32, 31));
    env.lanebase = bv_bin(ctx, BVOp::And, 32, env.raw_subgroup_lane, bv_const(ctx, 32, ~31u));
    env.subgroup_id = env.lanebase;
    env.subgroup_size = 32;
    bounds = bv_bin(ctx, BVOp::And, 1, bounds,
        bv_bin(ctx, BVOp::Ult, 1, env.raw_subgroup_lane, bv_const(ctx, 32, 64)));
    env.coord_bounds = bounds;
}

static bool is_disjoint_add_like(const BVContext& ctx, const BVNode& n) noexcept {
    if (n.op == BVOp::Add) return true;
    if (n.op == BVOp::Or) {
        const uint64_t m = width_mask(n.width);
        return ((ctx.interval(n.a).known_zeros | ctx.interval(n.b).known_zeros) & m) == m;
    }
    return false;
}

BVNodeId extract_shared_elem_index_32(BVContext& ctx, BVNodeId byte_off_64, uint32_t shift) {
    if (ctx.width(byte_off_64) == 32) {
        return shift == 0 ? byte_off_64
                          : bv_bin(ctx, BVOp::LShr, 32, byte_off_64, bv_const(ctx, 32, shift));
    }
    const BVNode& n = bv_node(ctx, byte_off_64);
    if (n.op == BVOp::Const) {
        auto signed_off = static_cast<int64_t>(n.imm);
        return bv_const(ctx, 32, static_cast<uint32_t>(signed_off >> shift));
    }
    if (is_disjoint_add_like(ctx, n)) {
        BVNodeId lhs = extract_shared_elem_index_32(ctx, n.a, shift);
        BVNodeId rhs = extract_shared_elem_index_32(ctx, n.b, shift);
        return bv_bin(ctx, BVOp::Add, 32, lhs, rhs);
    }
    if (n.op == BVOp::Shl) {
        const BVNode& sh = bv_node(ctx, n.b);
        if (sh.op == BVOp::Const && sh.imm == shift) {
            const BVNode& inner = bv_node(ctx, n.a);
            if ((inner.op == BVOp::SExt || inner.op == BVOp::ZExt) && ctx.width(inner.a) == 32) {
                return inner.a;
            }
            return bv_extract(ctx, 31, 0, n.a);
        }
    }
    if (n.op == BVOp::Mul) {
        const BVNode& mul_r = bv_node(ctx, n.b);
        if (mul_r.op == BVOp::Const && mul_r.imm == (1ULL << shift)) {
            const BVNode& inner = bv_node(ctx, n.a);
            if ((inner.op == BVOp::SExt || inner.op == BVOp::ZExt) && ctx.width(inner.a) == 32) {
                return inner.a;
            }
            return bv_extract(ctx, 31, 0, n.a);
        }
    }
    if ((n.op == BVOp::SExt || n.op == BVOp::ZExt) && ctx.width(n.a) == 32) {
        const BVNode& inner = bv_node(ctx, n.a);
        if (inner.op == BVOp::Shl && bv_node(ctx, inner.b).op == BVOp::Const &&
            bv_node(ctx, inner.b).imm == shift) {
            return inner.a;
        }
        return shift == 0 ? n.a
                          : bv_bin(ctx, BVOp::LShr, 32, n.a, bv_const(ctx, 32, shift));
    }
    BVNodeId shifted = shift == 0
        ? byte_off_64
        : bv_bin(ctx, BVOp::LShr, 64, byte_off_64, bv_const(ctx, 64, shift));
    return bv_extract(ctx, 31, 0, shifted);
}

namespace {

void collect_and_conjuncts_gpu(const BVContext& ctx, BVNodeId node, std::vector<BVNodeId>& out, int depth = 0) {
    if (depth > 16 || node >= ctx.nodes().size()) {
        if (std::find(out.begin(), out.end(), node) == out.end()) out.push_back(node);
        return;
    }
    const BVNode& n = bv_node(ctx, node);
    if (n.op == BVOp::And) {
        collect_and_conjuncts_gpu(ctx, n.a, out, depth + 1);
        collect_and_conjuncts_gpu(ctx, n.b, out, depth + 1);
        return;
    }
    if (n.op == BVOp::Const && n.imm == 1) return;
    if (std::find(out.begin(), out.end(), node) == out.end()) out.push_back(node);
}

bool are_complements_gpu(const BVContext& ctx, BVNodeId a, BVNodeId b) noexcept {
    if (a >= ctx.nodes().size() || b >= ctx.nodes().size()) return false;
    const BVNode& na = bv_node(ctx, a);
    const BVNode& nb = bv_node(ctx, b);
    return (na.op == BVOp::Not && na.a == b) || (nb.op == BVOp::Not && nb.a == a);
}

BVNodeId build_conjunction_gpu(BVContext& ctx, const std::vector<BVNodeId>& items) {
    if (items.empty()) return bv_true(ctx);
    BVNodeId acc = items[0];
    for (size_t i = 1; i < items.size(); ++i) acc = bv_bin(ctx, BVOp::And, 1, acc, items[i]);
    return acc;
}

} // namespace

BVNodeId gpu_merge_path_cond(BVContext& ctx, BVNodeId a, BVNodeId b) {
    if (a == b) return a;
    if (bv_node(ctx, a).op == BVOp::Const) return bv_node(ctx, a).imm ? a : b;
    if (bv_node(ctx, b).op == BVOp::Const) return bv_node(ctx, b).imm ? b : a;

    std::vector<BVNodeId> ca, cb;
    collect_and_conjuncts_gpu(ctx, a, ca);
    collect_and_conjuncts_gpu(ctx, b, cb);

    std::vector<BVNodeId> common, rem_a, rem_b;
    for (BVNodeId x : ca) {
        if (std::find(cb.begin(), cb.end(), x) != cb.end()) common.push_back(x);
        else rem_a.push_back(x);
    }
    for (BVNodeId y : cb) {
        if (std::find(common.begin(), common.end(), y) == common.end()) rem_b.push_back(y);
    }
    if (rem_a.empty() || rem_b.empty()) return build_conjunction_gpu(ctx, common);
    if (rem_a.size() == 1 && rem_b.size() == 1 && are_complements_gpu(ctx, rem_a[0], rem_b[0])) {
        return build_conjunction_gpu(ctx, common);
    }

    // Unit-resolution simplification on Or-of-Ands (order-independent collapse
    // of multi-way early-return / if-else-if diamonds: x | (!x & Y) == x | Y).
    std::vector<std::vector<BVNodeId>> terms;
    auto push_or = [&](auto& self, BVNodeId node, uint32_t depth) -> void {
        if (terms.size() >= 16u || depth > 8u) {
            std::vector<BVNodeId> cs;
            collect_and_conjuncts_gpu(ctx, node, cs);
            terms.push_back(std::move(cs));
            return;
        }
        const BVNode n = bv_node(ctx, node);
        if (n.op == BVOp::Or && n.width == 1u) {
            self(self, n.a, depth + 1);
            self(self, n.b, depth + 1);
        } else {
            std::vector<BVNodeId> cs;
            collect_and_conjuncts_gpu(ctx, node, cs);
            terms.push_back(std::move(cs));
        }
    };
    push_or(push_or, build_conjunction_gpu(ctx, rem_a), 0);
    push_or(push_or, build_conjunction_gpu(ctx, rem_b), 0);
    bool changed = true;
    while (changed) {
        changed = false;
        for (size_t i = 0; i < terms.size(); ++i) {
            if (terms[i].empty()) return build_conjunction_gpu(ctx, common);
            if (terms[i].size() != 1u) continue;
            BVNodeId u = terms[i][0];
            for (size_t j = 0; j < terms.size(); ++j) {
                if (i == j) continue;
                auto& tj = terms[j];
                for (auto it = tj.begin(); it != tj.end(); ) {
                    if (are_complements_gpu(ctx, u, *it)) {
                        it = tj.erase(it);
                        changed = true;
                    } else {
                        ++it;
                    }
                }
                if (tj.empty()) return build_conjunction_gpu(ctx, common);
            }
        }
    }
    BVNodeId rem_or = build_conjunction_gpu(ctx, terms[0]);
    for (size_t i = 1; i < terms.size(); ++i) {
        rem_or = bv_bin(ctx, BVOp::Or, 1, rem_or, build_conjunction_gpu(ctx, terms[i]));
    }
    if (common.empty()) return rem_or;
    common.push_back(rem_or);
    return build_conjunction_gpu(ctx, common);
}

namespace {

bool split_base_from_expr(
    BVContext& ctx,
    BVNodeId expr,
    BVNodeId target_base,
    BVNodeId& out_rem) {
    if (expr == target_base) {
        out_rem = bv_const(ctx, 64, 0);
        return true;
    }
    const BVNode& n = bv_node(ctx, expr);
    if (n.op == BVOp::Const && bv_node(ctx, target_base).op == BVOp::Const) {
        uint64_t base_c = bv_node(ctx, target_base).imm;
        int64_t diff = static_cast<int64_t>(n.imm - base_c);
        if (diff >= -static_cast<int64_t>(kGpuSharedWindowHalf) &&
            diff < static_cast<int64_t>(kGpuSharedWindowHalf)) {
            out_rem = bv_const(ctx, 64, static_cast<uint64_t>(diff));
            return true;
        }
    }
    if (is_disjoint_add_like(ctx, n)) {
        BVNodeId sub_rem = 0;
        if (split_base_from_expr(ctx, n.a, target_base, sub_rem)) {
            out_rem = gpu_add_addr64(ctx, sub_rem, n.b);
            return true;
        }
        if (split_base_from_expr(ctx, n.b, target_base, sub_rem)) {
            out_rem = gpu_add_addr64(ctx, n.a, sub_rem);
            return true;
        }
    }
    return false;
}

} // namespace

bool resolve_shared_address(
    BVContext& ctx,
    BVNodeId addr_64,
    const std::vector<GpuSharedAllocInfo>& shared_allocs,
    uint32_t& out_array_idx,
    BVNodeId& out_byte_offset_64,
    BVNodeId& out_elem_index_32) {
    addr_64 = gpu_coerce_width(ctx, addr_64, 64, false);
    for (const auto& alloc : shared_allocs) {
        BVNodeId base_node = bv_const(ctx, 64, alloc.sym_base_addr);
        BVNodeId rem = 0;
        if (split_base_from_expr(ctx, addr_64, base_node, rem)) {
            out_array_idx = alloc.array_idx;
            out_byte_offset_64 = rem;
            uint32_t shift = shift_for_elem_bytes(alloc.elem_bytes);
            out_elem_index_32 = extract_shared_elem_index_32(ctx, rem, shift);
            return true;
        }
    }
    return false;
}

bool resolve_global_address(
    BVContext& ctx,
    BVNodeId addr_64,
    const GpuSymEnv& env,
    uint32_t& out_param_idx,
    BVNodeId& out_byte_offset_64) {
    addr_64 = gpu_coerce_width(ctx, addr_64, 64, false);
    for (size_t i = 0; i < env.param_vars.size(); ++i) {
        if (ctx.width(env.param_vars[i]) != 64) continue;
        BVNodeId rem = 0;
        if (split_base_from_expr(ctx, addr_64, env.param_vars[i], rem)) {
            out_param_idx = static_cast<uint32_t>(i);
            out_byte_offset_64 = rem;
            return true;
        }
    }
    return false;
}

BVNodeId make_shared_canonical_addr(
    BVContext& ctx,
    uint32_t array_idx,
    BVNodeId elem_index_32,
    uint32_t elem_bytes) {
    elem_index_32 = gpu_coerce_width(ctx, elem_index_32, 32, false);
    uint32_t shift = shift_for_elem_bytes(elem_bytes);
    uint64_t base_addr = kGpuSharedBase0 + static_cast<uint64_t>(array_idx) * kGpuSharedStride;
    BVNodeId idx64 = bv_ext(ctx, false, 64, elem_index_32);
    BVNodeId byte_off = (shift == 0)
        ? idx64
        : bv_bin(ctx, BVOp::Shl, 64, idx64, bv_const(ctx, 64, shift));
    return bv_bin(ctx, BVOp::Add, 64, bv_const(ctx, 64, base_addr), byte_off);
}

BVNodeId gpu_add_addr64(BVContext& ctx, BVNodeId a, BVNodeId b) {
    a = gpu_coerce_width(ctx, a, 64, false);
    b = gpu_coerce_width(ctx, b, 64, true);
    const BVNode& na = bv_node(ctx, a);
    const BVNode& nb = bv_node(ctx, b);
    if (na.op == BVOp::Add && bv_node(ctx, na.b).op == BVOp::Const && nb.op == BVOp::Const) {
        return bv_bin(ctx, BVOp::Add, 64, na.a, bv_const(ctx, 64, bv_node(ctx, na.b).imm + nb.imm));
    }
    return bv_bin(ctx, BVOp::Add, 64, a, b);
}

BVNodeId gpu_mul_or_shl(BVContext& ctx, uint32_t w, BVNodeId a, BVNodeId b) {
    const BVNode& nb = bv_node(ctx, b);
    if (nb.op == BVOp::Const && nb.imm > 1 && (nb.imm & (nb.imm - 1)) == 0) {
        uint32_t sh = 0;
        while ((1ULL << sh) < nb.imm && sh < w) ++sh;
        if ((1ULL << sh) == nb.imm) {
            return bv_bin(ctx, BVOp::Shl, w, a, bv_const(ctx, w, sh));
        }
    }
    return bv_bin(ctx, BVOp::Mul, w, a, b);
}

void record_global_access(
    BVContext& ctx,
    GpuExecTrace& trace,
    const GpuSymEnv& env,
    BVNodeId guard,
    bool is_store,
    BVNodeId full_addr,
    uint32_t access_bytes,
    uint32_t required_align,
    const Instruction* source_inst) {
    GpuSymAccess acc;
    acc.guard = guard;
    acc.is_shared = false;
    acc.is_store = is_store;
    acc.full_addr_64 = full_addr;
    acc.access_bytes = access_bytes;
    acc.required_align = required_align ? required_align : access_bytes;
    acc.addr_resolved = resolve_global_address(ctx, full_addr, env, acc.region_index, acc.byte_offset_64);
    acc.source_inst = source_inst;
    trace.accesses.push_back(acc);
}

void record_shared_access(
    BVContext& ctx,
    GpuExecTrace& trace,
    BVNodeId guard,
    bool is_store,
    uint32_t array_idx,
    BVNodeId elem_idx_32,
    uint32_t access_bytes,
    BVNodeId raw_byte_off_64,
    const Instruction* source_inst) {
    GpuSymAccess acc;
    acc.guard = guard;
    acc.is_shared = true;
    acc.source_inst = source_inst;
    acc.is_store = is_store;
    acc.addr_resolved = true;
    acc.region_index = array_idx;
    acc.elem_index_32 = gpu_coerce_width(ctx, elem_idx_32, 32, false);
    uint32_t shift = shift_for_elem_bytes(access_bytes);
    acc.byte_offset_64 = (raw_byte_off_64 != 0)
        ? gpu_coerce_width(ctx, raw_byte_off_64, 64, true)
        : bv_bin(ctx, BVOp::Shl, 64, bv_ext(ctx, true, 64, acc.elem_index_32), bv_const(ctx, 64, shift));
    acc.full_addr_64 = make_shared_canonical_addr(ctx, array_idx, acc.elem_index_32, access_bytes);
    acc.access_bytes = access_bytes;
    acc.required_align = access_bytes;
    if (array_idx < trace.shared_allocs.size()) {
        acc.shared_elem_count = trace.shared_allocs[array_idx].elem_count;
        acc.shared_elem_bytes = trace.shared_allocs[array_idx].elem_bytes;
    }
    trace.accesses.push_back(acc);
}

namespace {

bool stores_identically_equal(const std::vector<GpuSymStore>& a, const std::vector<GpuSymStore>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].guard != b[i].guard || a[i].addr != b[i].addr ||
            a[i].num_bytes != b[i].num_bytes || a[i].val != b[i].val) {
            return false;
        }
    }
    return true;
}

} // namespace

BVNodeId build_gpu_atomics_diff(
    BVContext& ctx,
    const std::vector<GpuSymAtomic>& a,
    const std::vector<GpuSymAtomic>& b) {
    BVNodeId diff = bv_false(ctx);
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const auto& aa = a[i];
        const auto& bb = b[i];
        diff = bv_bin(ctx, BVOp::Or, 1, diff, bv_bin(ctx, BVOp::Xor, 1, aa.reach_cond, bb.reach_cond));
        if (aa.num_bytes != bb.num_bytes || aa.op_tag != bb.op_tag ||
            aa.scope != bb.scope || aa.semantics != bb.semantics) {
            diff = bv_bin(ctx, BVOp::Or, 1, diff, bv_bin(ctx, BVOp::Or, 1, aa.reach_cond, bb.reach_cond));
        } else {
            BVNodeId both = bv_bin(ctx, BVOp::And, 1, aa.reach_cond, bb.reach_cond);
            BVNodeId payload_ne = bv_bin(ctx, BVOp::Or, 1,
                bv_bin(ctx, BVOp::Ne, 1, aa.addr, bb.addr),
                bv_bin(ctx, BVOp::Ne, 1, aa.arg, bb.arg));
            if (aa.op_tag == 10u) {
                payload_ne = bv_bin(ctx, BVOp::Or, 1, payload_ne, bv_bin(ctx, BVOp::Ne, 1, aa.cmp, bb.cmp));
            }
            diff = bv_bin(ctx, BVOp::Or, 1, diff, bv_bin(ctx, BVOp::And, 1, both, payload_ne));
        }
    }
    for (size_t i = n; i < a.size(); ++i) diff = bv_bin(ctx, BVOp::Or, 1, diff, a[i].reach_cond);
    for (size_t i = n; i < b.size(); ++i) diff = bv_bin(ctx, BVOp::Or, 1, diff, b[i].reach_cond);
    return diff;
}

EquivResult compare_gpu_traces(
    BVContext& ctx,
    GpuSymEnv& env,
    const GpuExecTrace& trace_a,
    const GpuExecTrace& trace_b,
    std::string_view label_a,
    std::string_view label_b,
    std::string* err_out,
    const EquivOptions& opts) {
    if (!trace_a.supported || !trace_b.supported) {
        std::string msg = !trace_a.supported ? trace_a.error_msg : trace_b.error_msg;
        if (err_out) *err_out = msg;
        return EquivResult{EquivStatus::Unsupported, {}, msg};
    }

    // H2: Conjoin only trace_a's (reference spec) div_zero_safe into the
    // equivalence domain; if trace_b introduces a reachable div-by-zero where
    // trace_a is well-defined, div_ub_introduced flags it as a counterexample.
    BVNodeId well_defined = bv_bin(ctx, BVOp::And, 1,
        bv_bin(ctx, BVOp::And, 1, trace_a.domain_assumption, trace_b.domain_assumption),
        trace_a.div_zero_safe);
    BVNodeId domain = bv_bin(ctx, BVOp::And, 1, env.coord_bounds,
        bv_bin(ctx, BVOp::And, 1,
            bv_bin(ctx, BVOp::And, 1, trace_a.completed, trace_b.completed),
            well_defined));

    BVNodeId trap_diff = bv_bin(ctx, BVOp::Xor, 1, trace_a.trapped, trace_b.trapped);
    BVNodeId no_trap = bv_un(ctx, BVOp::Not, 1,
        bv_bin(ctx, BVOp::Or, 1, trace_a.trapped, trace_b.trapped));

    BVNodeId bar_diff = bv_false(ctx);
    size_t min_bars = std::min(trace_a.barriers.size(), trace_b.barriers.size());
    bool compare_bar_id = (label_a != "SPIR-V" && label_b != "SPIR-V");
    for (size_t i = 0; i < min_bars; ++i) {
        const auto& ba = trace_a.barriers[i];
        const auto& bb = trace_b.barriers[i];
        if (ba.is_subgroup_collective != bb.is_subgroup_collective) {
            bar_diff = bv_bin(ctx, BVOp::Or, 1, bar_diff,
                bv_bin(ctx, BVOp::Or, 1, ba.reach_cond, bb.reach_cond));
        } else {
            bar_diff = bv_bin(ctx, BVOp::Or, 1, bar_diff,
                bv_bin(ctx, BVOp::Xor, 1, ba.reach_cond, bb.reach_cond));
            if (compare_bar_id && !ba.is_subgroup_collective) {
                BVNodeId id_ne = bv_bin(ctx, BVOp::Ne, 1, ba.barrier_id, bb.barrier_id);
                bar_diff = bv_bin(ctx, BVOp::Or, 1, bar_diff,
                    bv_bin(ctx, BVOp::And, 1, ba.reach_cond, id_ne));
            }
        }
    }
    for (size_t i = min_bars; i < trace_a.barriers.size(); ++i) {
        bar_diff = bv_bin(ctx, BVOp::Or, 1, bar_diff, trace_a.barriers[i].reach_cond);
    }
    for (size_t i = min_bars; i < trace_b.barriers.size(); ++i) {
        bar_diff = bv_bin(ctx, BVOp::Or, 1, bar_diff, trace_b.barriers[i].reach_cond);
    }

    BVNodeId gmem_diff = bv_false(ctx);
    BVNodeId probe_gaddr = 0;
    if (!stores_identically_equal(trace_a.global_stores, trace_b.global_stores)) {
        probe_gaddr = ctx.make_var("gpu_probe_gaddr", 64);
        BVNodeId ga = env.read_mem(ctx, false, trace_a.global_stores, probe_gaddr, 1);
        BVNodeId gb = env.read_mem(ctx, false, trace_b.global_stores, probe_gaddr, 1);
        gmem_diff = bv_bin(ctx, BVOp::Ne, 1, ga, gb);
    }

    BVNodeId smem_diff = bv_false(ctx);
    BVNodeId probe_saddr = 0;
    if (!stores_identically_equal(trace_a.shared_stores, trace_b.shared_stores)) {
        probe_saddr = ctx.make_var("gpu_probe_saddr", 64);
        BVNodeId sa = env.read_mem(ctx, true, trace_a.shared_stores, probe_saddr, 1);
        BVNodeId sb = env.read_mem(ctx, true, trace_b.shared_stores, probe_saddr, 1);
        smem_diff = bv_bin(ctx, BVOp::Ne, 1, sa, sb);
    }

    BVNodeId atom_diff = build_gpu_atomics_diff(ctx, trace_a.atomics, trace_b.atomics);

    BVNodeId div_ub_introduced = bv_un(ctx, BVOp::Not, 1, trace_b.div_zero_safe);
    BVNodeId post_trap_diff = bv_bin(ctx, BVOp::And, 1, no_trap,
        bv_bin(ctx, BVOp::Or, 1, bv_bin(ctx, BVOp::Or, 1, bar_diff, atom_diff),
            bv_bin(ctx, BVOp::Or, 1, gmem_diff, smem_diff)));
    BVNodeId any_diff = bv_bin(ctx, BVOp::And, 1, domain,
        bv_bin(ctx, BVOp::Or, 1, div_ub_introduced,
            bv_bin(ctx, BVOp::Or, 1, trap_diff, post_trap_diff)));

    SolveOutcome out = solve_nonzero(ctx, any_diff, opts.max_sat_conflicts);
    if (out.status == SolveOutcome::Unsat) {
        BVNodeId both_done = bv_bin(ctx, BVOp::And, 1, trace_a.completed, trace_b.completed);
        const bool always_done = (bv_node(ctx, both_done).op == BVOp::Const && bv_node(ctx, both_done).imm == 1);
        if (!always_done) {
            BVNodeId trunc = bv_bin(
                ctx, BVOp::And, 1, env.coord_bounds,
                bv_bin(ctx, BVOp::And, 1, well_defined,
                       bv_un(ctx, BVOp::Not, 1, both_done)));
            if (solve_nonzero(ctx, trunc, opts.max_sat_conflicts).status != SolveOutcome::Unsat) {
                std::string msg = "GPU equivalence truncated at loop_unroll_bound comparing " +
                                  std::string(label_a) + " vs " + std::string(label_b);
                if (err_out) *err_out = msg;
                return EquivResult{EquivStatus::Unknown, {}, msg};
            }
        }
        return EquivResult{EquivStatus::ProvenEquivalent, {}, {}};
    }
    if (out.status == SolveOutcome::Unknown) {
        std::string msg = "SAT solver conflict budget exhausted comparing " +
                          std::string(label_a) + " vs " + std::string(label_b);
        if (err_out) *err_out = msg;
        return EquivResult{EquivStatus::Unknown, {}, msg};
    }

    std::vector<uint64_t> node_vals;
    ctx.evaluate_all(out.model, node_vals);
    auto mval = [&](BVNodeId id) -> uint64_t {
        return id < node_vals.size() ? node_vals[id] : 0;
    };

    std::ostringstream oss;
    oss << "Counterexample (" << label_a << " != " << label_b << "): "
        << "tid=(" << mval(env.tid[0]) << "," << mval(env.tid[1]) << "," << mval(env.tid[2]) << ") "
        << "ctaid=(" << mval(env.ctaid[0]) << "," << mval(env.ctaid[1]) << "," << mval(env.ctaid[2]) << ") "
        << "laneid=" << mval(env.laneid);
    std::vector<RuntimeValue> cex;
    for (size_t i = 0; i < env.param_vars.size(); ++i) {
        uint64_t pv = mval(env.param_vars[i]);
        oss << " param_" << i << "=0x" << std::hex << pv << std::dec;
        cex.push_back(RuntimeValue::from_i64(static_cast<int64_t>(pv)));
    }
    if (mval(trap_diff) != 0) {
        oss << " [trap mismatch: " << label_a << "=" << mval(trace_a.trapped)
            << " vs " << label_b << "=" << mval(trace_b.trapped) << "]";
    } else if (mval(bar_diff) != 0) {
        oss << " [barrier/collective divergence]";
    } else if (mval(atom_diff) != 0) {
        oss << " [atomic divergence]";
    } else if (probe_gaddr && mval(gmem_diff) != 0) {
        oss << " [global mem mismatch at 0x" << std::hex << mval(probe_gaddr) << std::dec << "]";
    } else if (probe_saddr && mval(smem_diff) != 0) {
        oss << " [shared mem mismatch at 0x" << std::hex << mval(probe_saddr) << std::dec << "]";
    }
    std::string diag = oss.str();
    if (err_out) *err_out = diag;
    return EquivResult{EquivStatus::Counterexample, std::move(cex), diag};
}

namespace {

bool extract_spirv_fixed_local_size(const spirv::Module& mod, uint32_t out_ntid[3]) {
    bool has_spec_wg = false;
    for (const auto& ann : mod.annotations) {
        if (ann.op == spv::OpDecorate && ann.operands.size() >= 3 &&
            ann.operands[1].value == spv::DecorationBuiltIn &&
            ann.operands[2].value == spv::BuiltInWorkgroupSize) {
            has_spec_wg = true;
            break;
        }
    }
    if (has_spec_wg) return false;
    for (const auto& em : mod.execution_modes) {
        if (em.op == spv::OpExecutionMode && em.operands.size() >= 5 &&
            em.operands[1].value == spv::ExecutionModeLocalSize) {
            out_ntid[0] = em.operands[2].value;
            out_ntid[1] = em.operands[3].value;
            out_ntid[2] = em.operands[4].value;
            return true;
        }
    }
    return false;
}

} // namespace

EquivResult verify_spirv_equivalence(
    const Function& mir_fn,
    const spirv::Module& spv_mod,
    std::string* err_out,
    const EquivOptions& opts) {
    BVContext ctx;
    GpuSymEnv env;
    uint32_t fixed_ntid[3] = {256, 1, 1};
    const uint32_t* ntid_ptr = extract_spirv_fixed_local_size(spv_mod, fixed_ntid) ? fixed_ntid : nullptr;
    init_gpu_sym_env(ctx, env, mir_fn.param_types(), "", ntid_ptr);

    GpuExecTrace mir_trace = execute_gpu_mir(ctx, mir_fn, env, opts);
    GpuExecTrace spv_trace = execute_gpu_spirv(ctx, spv_mod, env, opts);
    return compare_gpu_traces(ctx, env, mir_trace, spv_trace, "MIR", "SPIR-V", err_out, opts);
}

EquivResult verify_spirv_equivalence(
    const Function& mir_fn,
    const target::SpirvOptions& spv_opts,
    std::string* err_out,
    const EquivOptions& opts) {
    try {
        spirv::Module mod(spv_opts.spirv_version);
        spirv::SpirvISel isel(mod, spv_opts);
        isel.lower(mir_fn);
        return verify_spirv_equivalence(mir_fn, mod, err_out, opts);
    } catch (const std::exception& ex) {
        if (err_out) *err_out = ex.what();
        return EquivResult{EquivStatus::Unsupported, {}, ex.what()};
    }
}

EquivResult verify_spirv_ptx_equivalence(
    const Function& mir_fn,
    const spirv::Module& spv_mod,
    const ptx::Function& ptx_mod,
    std::string* err_out,
    const EquivOptions& opts) {
    BVContext ctx;
    GpuSymEnv env;
    uint32_t fixed_ntid[3] = {256, 1, 1};
    const uint32_t* ntid_ptr = extract_spirv_fixed_local_size(spv_mod, fixed_ntid) ? fixed_ntid : nullptr;
    init_gpu_sym_env(ctx, env, mir_fn.param_types(), "", ntid_ptr);

    GpuExecTrace mir_trace = execute_gpu_mir(ctx, mir_fn, env, opts);
    GpuExecTrace spv_trace = execute_gpu_spirv(ctx, spv_mod, env, opts);
    GpuExecTrace ptx_trace = execute_gpu_ptx(ctx, ptx_mod, env, opts);

    EquivResult r1 = compare_gpu_traces(ctx, env, mir_trace, spv_trace, "MIR", "SPIR-V", err_out, opts);
    if (!r1.is_equivalent()) return r1;
    EquivResult r2 = compare_gpu_traces(ctx, env, mir_trace, ptx_trace, "MIR", "PTX", err_out, opts);
    if (!r2.is_equivalent()) return r2;
    return compare_gpu_traces(ctx, env, spv_trace, ptx_trace, "SPIR-V", "PTX", err_out, opts);
}

EquivResult verify_spirv_ptx_equivalence(
    const Function& mir_fn,
    std::string* err_out,
    const EquivOptions& opts) {
    try {
        target::SpirvOptions spv_opts;
        spirv::Module spv_mod(spv_opts.spirv_version);
        spirv::SpirvISel spv_isel(spv_mod, spv_opts);
        spv_isel.lower(mir_fn);

        ptx::PtxISel ptx_isel;
        ptx::Function ptx_fn = ptx_isel.lower(mir_fn);
        ptx::cleanup(ptx_fn);

        return verify_spirv_ptx_equivalence(mir_fn, spv_mod, ptx_fn, err_out, opts);
    } catch (const std::exception& ex) {
        if (err_out) *err_out = ex.what();
        return EquivResult{EquivStatus::Unsupported, {}, ex.what()};
    }
}

} // namespace brass::verify

extern "C" {

static void copy_err_str(const std::string& s, char* buf, size_t cap) {
    if (!buf || cap == 0) return;
    size_t n = std::min(s.size(), cap - 1);
    std::memcpy(buf, s.data(), n);
    buf[n] = '\0';
}

int32_t brass_verify_spirv_equivalence(
    const struct BrassFunction_T* mir_fn,
    char* err_buf,
    size_t err_buf_cap) {
    if (!mir_fn) return -3;
    std::string err;
    auto res = brass::verify::verify_spirv_equivalence(
        *reinterpret_cast<const brass::Function*>(mir_fn),
        brass::target::SpirvOptions{},
        &err);
    copy_err_str(err, err_buf, err_buf_cap);
    return static_cast<int32_t>(res.status);
}

int32_t brass_verify_ptx_equivalence(
    const struct BrassFunction_T* mir_fn,
    char* err_buf,
    size_t err_buf_cap) {
    if (!mir_fn) return -3;
    std::string err;
    auto res = brass::verify::verify_ptx_equivalence(
        *reinterpret_cast<const brass::Function*>(mir_fn),
        brass::target::PtxOptions{},
        &err);
    copy_err_str(err, err_buf, err_buf_cap);
    return static_cast<int32_t>(res.status);
}

int32_t brass_verify_spirv_ptx_equivalence(
    const struct BrassFunction_T* mir_fn,
    char* err_buf,
    size_t err_buf_cap) {
    if (!mir_fn) return -3;
    std::string err;
    auto res = brass::verify::verify_spirv_ptx_equivalence(
        *reinterpret_cast<const brass::Function*>(mir_fn),
        &err);
    copy_err_str(err, err_buf, err_buf_cap);
    return static_cast<int32_t>(res.status);
}

} // extern "C"
