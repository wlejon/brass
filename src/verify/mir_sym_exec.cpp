#include "mir_sym_exec.hpp"
#include <brass/mir/function.hpp>
#include <brass/mir/block.hpp>
#include <brass/mir/instruction.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/interpreter/narrow_int.hpp>
#include <algorithm>
#include <bit>
#include <cstring>
#include <unordered_map>
#include <unordered_set>

namespace brass::verify {

uint32_t type_bv_width(Type t) noexcept {
    switch (t.kind()) {
        case TypeKind::I8: return 8;
        case TypeKind::I16: case TypeKind::F16: case TypeKind::BF16: return 16;
        case TypeKind::I32: case TypeKind::F32: return 32;
        case TypeKind::I64: case TypeKind::F64: case TypeKind::Ptr:
        case TypeKind::GCRef: case TypeKind::Tagged: return 64;
        default: return 0;
    }
}

namespace {

void collect_linear_terms(const BVContext& ctx, BVNodeId n, uint64_t scale,
                          std::vector<std::pair<BVNodeId, uint64_t>>& terms,
                          uint64_t& offset, int depth) {
    if (scale == 0) return;
    const BVNode& nd = ctx.nodes()[n];
    if (nd.width != 64 || depth <= 0) {
        terms.emplace_back(n, scale);
        return;
    }
    if (nd.op == BVOp::Const) {
        offset += nd.imm * scale;
        return;
    }
    if (nd.op == BVOp::Add) {
        collect_linear_terms(ctx, nd.a, scale, terms, offset, depth - 1);
        collect_linear_terms(ctx, nd.b, scale, terms, offset, depth - 1);
        return;
    }
    if (nd.op == BVOp::Sub) {
        collect_linear_terms(ctx, nd.a, scale, terms, offset, depth - 1);
        collect_linear_terms(ctx, nd.b, static_cast<uint64_t>(0) - scale, terms, offset, depth - 1);
        return;
    }
    if (nd.op == BVOp::Mul) {
        const BVNode& na = ctx.nodes()[nd.a];
        const BVNode& nb = ctx.nodes()[nd.b];
        if (nb.op == BVOp::Const) {
            collect_linear_terms(ctx, nd.a, scale * nb.imm, terms, offset, depth - 1);
            return;
        }
        if (na.op == BVOp::Const) {
            collect_linear_terms(ctx, nd.b, scale * na.imm, terms, offset, depth - 1);
            return;
        }
    }
    if (nd.op == BVOp::Shl) {
        const BVNode& nb = ctx.nodes()[nd.b];
        if (nb.op == BVOp::Const && nb.imm < 64) {
            collect_linear_terms(ctx, nd.a, scale << nb.imm, terms, offset, depth - 1);
            return;
        }
    }
    terms.emplace_back(n, scale);
}

LinearAddrKey canonicalize_addr_64(const BVContext& ctx, BVNodeId addr) {
    LinearAddrKey key;
    std::vector<std::pair<BVNodeId, uint64_t>> raw;
    collect_linear_terms(ctx, addr, 1ULL, raw, key.offset, 12);
    std::sort(raw.begin(), raw.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& [id, coeff] : raw) {
        if (!key.terms.empty() && key.terms.back().first == id) {
            key.terms.back().second += coeff;
            if (key.terms.back().second == 0) key.terms.pop_back();
        } else if (coeff != 0) {
            key.terms.emplace_back(id, coeff);
        }
    }
    return key;
}

} // namespace

BVNodeId InitMemEnv::read_init_byte(BVContext& ctx, BVNodeId byte_addr) {
    const bool raw = ctx.is_raw_no_rewrite();
    LinearAddrKey key = raw ? LinearAddrKey{} : canonicalize_addr_64(ctx, byte_addr);
    for (const auto& e : bytes) {
        if (e.addr == byte_addr || (!raw && e.key == key)) return e.val;
    }
    BVNodeId raw_v = ctx.make_var("mem_b" + std::to_string(bytes.size()), 8, false);
    BVNodeId v = raw_v;
    // Reverse order with raw_val: selects the earliest matching entry j = min{i : addr_i == byte_addr}.
    // Semantically exact Ackermannization without nested val DAG cascades or late-entry case splits.
    for (size_t idx = bytes.size(); idx-- > 0;) {
        const auto& e = bytes[idx];
        // Same base terms with distinct constant offsets mod 2^64 can never alias.
        if (!raw && e.key.same_base(key) && e.key.offset != key.offset) continue;
        v = ctx.make_ite(ctx.make_binary(BVOp::Eq, byte_addr, e.addr, 1), e.raw_val, v);
    }
    bytes.push_back({byte_addr, raw_v, v, std::move(key)});
    return v;
}

BVNodeId InitMemEnv::eval_uninterpreted_call(BVContext& ctx, std::string_view sym,
                                             const std::vector<BVNodeId>& args, Type ret_type) {
    BVNodeId gpu_v = try_eval_gpu_call_bv(ctx, sym, args);
    if (gpu_v != UINT32_MAX) return gpu_v;
    uint32_t w = type_bv_width(ret_type);
    if (w == 0) return 0;
    for (const auto& c : calls) {
        if (c.sym == sym && c.args == args && ctx.width(c.ret_val) == w) return c.ret_val;
    }
    BVNodeId raw_v = ctx.make_var("call_" + std::string(sym) + "_" + std::to_string(calls.size()),
                                  w, ret_type.is_float());
    if (w == 32 && args.empty() && sym.substr(0, 4) == "ptx_") {
        if (sym == "ptx_tid_x" || sym == "ptx_tid_y" || sym == "ptx_tid_z") {
            raw_v = ctx.make_binary(BVOp::And, raw_v, ctx.make_const(0x3FFu, 32), 32);
        } else if (sym == "ptx_ntid_x" || sym == "ptx_ntid_y" || sym == "ptx_ntid_z") {
            raw_v = ctx.make_binary(BVOp::Add,
                                    ctx.make_binary(BVOp::And, raw_v, ctx.make_const(0x3FFu, 32), 32),
                                    ctx.make_const(1u, 32), 32);
        } else if (sym == "ptx_ctaid_x" || sym == "ptx_ctaid_y" || sym == "ptx_ctaid_z") {
            raw_v = ctx.make_binary(BVOp::And, raw_v, ctx.make_const(0xFFFFu, 32), 32);
        } else if (sym == "ptx_nctaid_x" || sym == "ptx_nctaid_y" || sym == "ptx_nctaid_z") {
            BVNodeId m = ctx.make_binary(BVOp::And, raw_v, ctx.make_const(0xFFFFu, 32), 32);
            BVNodeId is0 = ctx.make_binary(BVOp::Eq, m, ctx.make_const(0u, 32), 1);
            raw_v = ctx.make_ite(is0, ctx.make_const(1u, 32), m);
        } else if (sym == "ptx_laneid" || sym == "ptx_lane_id") {
            raw_v = ctx.make_binary(BVOp::And, raw_v, ctx.make_const(0x1Fu, 32), 32);
        } else {
            raw_v = ctx.make_binary(BVOp::And, raw_v, ctx.make_const(0x3FFFFFFu, 32), 32);
        }
    }
    BVNodeId v = raw_v;
    for (size_t idx = calls.size(); idx-- > 0;) {
        const auto& c = calls[idx];
        if (c.sym == sym && c.args.size() == args.size() && ctx.width(c.raw_val) == w) {
            BVNodeId all_eq = ctx.make_const(1, 1);
            for (size_t i = 0; i < args.size(); ++i) {
                if (ctx.width(args[i]) != ctx.width(c.args[i])) { all_eq = ctx.make_const(0, 1); break; }
                all_eq = ctx.make_binary(BVOp::And, all_eq, ctx.make_binary(BVOp::Eq, args[i], c.args[i], 1), 1);
            }
            v = ctx.make_ite(all_eq, c.raw_val, v);
        }
    }
    calls.push_back({std::string(sym), args, raw_v, v});
    return v;
}

BVNodeId InitMemEnv::get_patchable_const(BVContext& ctx, std::string_view sym, uint32_t width) {
    std::string key = std::string(sym) + ":" + std::to_string(width);
    auto it = patchable_consts.find(key);
    if (it != patchable_consts.end()) return it->second;
    BVNodeId v = ctx.make_var("patch_" + std::string(sym), width, false);
    patchable_consts.emplace(std::move(key), v);
    return v;
}

BVNodeId read_byte_at(BVContext& ctx, InitMemEnv& init_mem,
                      const std::vector<SymStore>& stores, BVNodeId byte_addr) {
    BVNodeId val = init_mem.read_init_byte(ctx, byte_addr);
    for (const auto& st : stores) {
        for (uint32_t b = 0; b < st.num_bytes; ++b) {
            BVNodeId st_b_addr = (b == 0)
                ? st.addr
                : ctx.make_binary(BVOp::Add, st.addr, ctx.make_const(b, 64), 64);
            BVNodeId hit = ctx.make_binary(BVOp::And, st.guard,
                                           ctx.make_binary(BVOp::Eq, byte_addr, st_b_addr, 1), 1);
            BVNodeId st_byte = (st.num_bytes == 1) ? st.val : ctx.make_extract(st.val, b * 8 + 7, b * 8);
            val = ctx.make_ite(hit, st_byte, val);
        }
    }
    return val;
}

BVNodeId make_byte_addr_offset(BVContext& ctx, BVNodeId base, int64_t off) {
    if (off == 0) return base;
    return ctx.make_binary(BVOp::Add, base, ctx.make_const(static_cast<uint64_t>(off), 64), 64);
}

BVNodeId read_memory_bv(BVContext& ctx, InitMemEnv& init_mem,
                        const std::vector<SymStore>& stores, BVNodeId addr, uint32_t num_bytes) {
    return read_memory_bv_offset(ctx, init_mem, stores, addr, 0, num_bytes);
}

BVNodeId read_memory_bv_offset(BVContext& ctx, InitMemEnv& init_mem,
                               const std::vector<SymStore>& stores,
                               BVNodeId base, int64_t base_off, uint32_t num_bytes) {
    BVNodeId cur = 0;
    const uint64_t ubase = static_cast<uint64_t>(base_off);
    for (uint32_t b = 0; b < num_bytes; ++b) {
        const uint64_t uoff = ubase + static_cast<uint64_t>(b);
        BVNodeId b_addr = (uoff == 0) ? base : ctx.make_binary(BVOp::Add, base, ctx.make_const(uoff, 64), 64);
        BVNodeId byte_val = read_byte_at(ctx, init_mem, stores, b_addr);
        cur = (b == 0) ? byte_val : ctx.make_concat(byte_val, cur);
    }
    return cur;
}

void push_store_bytes_offset(BVContext& ctx, std::vector<SymStore>& stores,
                             BVNodeId guard, BVNodeId base, int64_t base_off,
                             uint32_t num_bytes, BVNodeId val, bool is_local) {
    const uint64_t ubase = static_cast<uint64_t>(base_off);
    for (uint32_t b = 0; b < num_bytes; ++b) {
        const uint64_t uoff = ubase + static_cast<uint64_t>(b);
        BVNodeId b_addr = (uoff == 0) ? base : ctx.make_binary(BVOp::Add, base, ctx.make_const(uoff, 64), 64);
        BVNodeId b_val = (num_bytes == 1) ? val : ctx.make_extract(val, b * 8 + 7, b * 8);
        stores.push_back({guard, b_addr, 1, b_val, is_local, false});
    }
}

BVNodeId coerce_width(BVContext& ctx, BVNodeId node, uint32_t target_w, bool sign_ext) {
    uint32_t w = ctx.width(node);
    if (w == target_w) return node;
    if (w > target_w) return ctx.make_extract(node, target_w - 1, 0);
    return sign_ext ? ctx.make_sext(node, target_w - w) : ctx.make_zext(node, target_w - w);
}

namespace {

void compute_rpo(const BasicBlock* bb,
                 std::unordered_set<const BasicBlock*>& visited,
                 std::vector<const BasicBlock*>& postorder) {
    if (!bb || !visited.insert(bb).second) return;
    if (const Instruction* term = bb->terminator()) {
        switch (term->opcode()) {
            case Opcode::br:
                compute_rpo(term->branch_target().block, visited, postorder);
                break;
            case Opcode::invoke:
            case Opcode::br_if:
                compute_rpo(term->false_target().block, visited, postorder);
                compute_rpo(term->true_target().block, visited, postorder);
                break;
            case Opcode::switch_:
                compute_rpo(term->default_target().block, visited, postorder);
                for (const auto& sc : term->switch_cases()) compute_rpo(sc.target.block, visited, postorder);
                break;
            default: break;
        }
    }
    postorder.push_back(bb);
}

} // namespace

SymExecOutput symbolically_execute_mir_region(
    BVContext& ctx,
    const Function& fn,
    const std::vector<BVNodeId>& param_vars,
    InitMemEnv& init_mem,
    const EquivOptions& opts,
    const SymExecRegionConfig& region_cfg) {

    SymExecOutput out;
    out.completed = ctx.make_const(0, 1);
    out.guard_failed = ctx.make_const(0, 1);
    out.trapped = ctx.make_const(0, 1);
    out.div_ub_trapped = ctx.make_const(0, 1);
    out.sdiv_ovf_trapped = ctx.make_const(0, 1);
    out.returned = ctx.make_const(0, 1);
    out.thrown = ctx.make_const(0, 1);
    out.thrown_val = ctx.make_const(0, 64);
    out.stores = region_cfg.initial_stores;
    uint32_t ret_w = type_bv_width(fn.return_type());
    out.ret_val = ret_w > 0 ? ctx.make_const(0, ret_w) : 0;
    if (fn.return_type().is_vector()) {
        uint32_t ew = type_bv_width(fn.return_type().element_type());
        out.ret_vec.assign(fn.return_type().vector_lanes(), ctx.make_const(0, ew ? ew : 32));
    }

    if (!fn.entry_block()) {
        out.supported = false;
        out.error_msg = "Function has no entry block";
        return out;
    }
    if (!fn.return_type().is_void() && ret_w == 0 && !fn.return_type().is_vector()) {
        out.supported = false;
        out.error_msg = "Unsupported return type in MIR equivalence checker";
        return out;
    }
    for (size_t i = 0; i < fn.param_count(); ++i) {
        if (type_bv_width(fn.param_type(i)) == 0 && !fn.param_type(i).is_vector()) {
            out.supported = false;
            out.error_msg = "Unsupported parameter type in MIR equivalence checker";
            return out;
        }
    }

    std::unordered_set<const BasicBlock*> visited;
    std::vector<const BasicBlock*> rpo;
    const BasicBlock* rpo_root = region_cfg.start_block ? region_cfg.start_block : fn.entry_block();
    compute_rpo(rpo_root, visited, rpo);
    std::reverse(rpo.begin(), rpo.end());

    std::unordered_map<const BasicBlock*, size_t> rpo_pos;
    for (size_t i = 0; i < rpo.size(); ++i) rpo_pos[rpo[i]] = i;

    // The values live into each block (region_cfg.prune_dead_values): an edge
    // carries only those, so a path's state is its live values, not every
    // value computed before it. Liveness over the CFG holds for every
    // unrolled level too (a value live around a back edge is live in it).
    std::vector<std::vector<const Value*>> live_in(rpo.size());
    if (region_cfg.prune_dead_values) {
        std::unordered_map<const Value*, uint32_t> vidx;
        std::vector<const Value*> by_idx;
        auto define = [&](const Value* v) {
            if (v && vidx.emplace(v, static_cast<uint32_t>(by_idx.size())).second) by_idx.push_back(v);
        };
        for (const BasicBlock* bb : rpo) {
            for (size_t i = 0; i < bb->param_count(); ++i) define(bb->param(i));
            for (const Instruction* inst = bb->head(); inst; inst = inst->next()) define(inst->result());
        }
        const size_t words = (by_idx.size() + 63) / 64;
        std::vector<uint64_t> use(rpo.size() * words, 0), def(rpo.size() * words, 0), in(rpo.size() * words, 0);
        auto bit = [&](std::vector<uint64_t>& s, size_t bi, uint32_t i) -> uint64_t& { return s[bi * words + i / 64]; };
        for (size_t bi = 0; bi < rpo.size(); ++bi) {
            const BasicBlock* bb = rpo[bi];
            for (size_t i = 0; i < bb->param_count(); ++i) {
                const uint32_t x = vidx[bb->param(i)];
                bit(def, bi, x) |= 1ULL << (x % 64);
            }
            for (const Instruction* inst = bb->head(); inst; inst = inst->next()) {
                auto used = [&](const Value* op) {
                    auto it = vidx.find(op);
                    if (it == vidx.end()) return;
                    const uint32_t x = it->second;
                    if (!(bit(def, bi, x) & (1ULL << (x % 64)))) bit(use, bi, x) |= 1ULL << (x % 64);
                };
                for (const Value* op : inst->operands()) used(op);
                // A branch's arguments are its targets', not its operands.
                switch (inst->opcode()) {
                    case Opcode::br:
                        for (const Value* a : inst->branch_target().args) used(a);
                        break;
                    case Opcode::br_if:
                        for (const Value* a : inst->true_target().args) used(a);
                        for (const Value* a : inst->false_target().args) used(a);
                        break;
                    case Opcode::switch_:
                        for (const Value* a : inst->default_target().args) used(a);
                        for (const auto& sc : inst->switch_cases()) {
                            for (const Value* a : sc.target.args) used(a);
                        }
                        break;
                    default:
                        break;
                }
                if (inst->result()) {
                    const uint32_t x = vidx[inst->result()];
                    bit(def, bi, x) |= 1ULL << (x % 64);
                }
            }
        }
        std::vector<uint64_t> live_out(words);
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t r = rpo.size(); r > 0; --r) {
                const size_t bi = r - 1;
                std::fill(live_out.begin(), live_out.end(), 0);
                for (const BasicBlock* s : rpo[bi]->successors()) {
                    auto sit = rpo_pos.find(s);
                    if (sit == rpo_pos.end()) continue;
                    for (size_t w = 0; w < words; ++w) live_out[w] |= in[sit->second * words + w];
                }
                for (size_t w = 0; w < words; ++w) {
                    const uint64_t v = use[bi * words + w] | (live_out[w] & ~def[bi * words + w]);
                    if (v != in[bi * words + w]) {
                        in[bi * words + w] = v;
                        changed = true;
                    }
                }
            }
        }
        for (size_t bi = 0; bi < rpo.size(); ++bi) {
            for (size_t w = 0; w < words; ++w) {
                for (uint64_t m = in[bi * words + w]; m; m &= m - 1) {
                    live_in[bi].push_back(by_idx[w * 64 + static_cast<size_t>(std::countr_zero(m))]);
                }
            }
        }
    }

    struct IncomingEdge {
        BVNodeId cond = 0;
        std::unordered_map<const Value*, BVNodeId> vals;
        SymVecMap vec_vals;
    };

    const uint32_t max_level = opts.loop_unroll_bound;
    std::vector<std::vector<IncomingEdge>> incoming((max_level + 1) * rpo.size());

    {
        const BasicBlock* start_bb = region_cfg.start_block ? region_cfg.start_block : fn.entry_block();
        auto sit = rpo_pos.find(start_bb);
        if (sit == rpo_pos.end()) {
            out.supported = false;
            out.error_msg = "Region start block is unreachable";
            return out;
        }
        IncomingEdge seed;
        seed.cond = ctx.make_const(1, 1);
        if (!region_cfg.initial_vals.empty() || !region_cfg.initial_vec_vals.empty() ||
            (region_cfg.start_block != nullptr && region_cfg.start_block != fn.entry_block())) {
            seed.vals = region_cfg.initial_vals;
            seed.vec_vals = region_cfg.initial_vec_vals;
        } else {
            const BasicBlock* entry = fn.entry_block();
            if (entry->param_count() != param_vars.size() && entry->param_count() != region_cfg.param_vec_vars.size()) {
                out.has_type_error = true;
                out.error_msg = "Entry block parameter count mismatch";
                return out;
            }
            for (size_t i = 0; i < entry->param_count(); ++i) {
                if (entry->param(i)->type() != fn.param_type(i)) {
                    out.has_type_error = true;
                    out.error_msg = "Entry block parameter type mismatch";
                    return out;
                }
                if (entry->param(i)->type().is_vector()) {
                    if (i < region_cfg.param_vec_vars.size() && !region_cfg.param_vec_vars[i].empty()) {
                        seed.vec_vals[entry->param(i)] = region_cfg.param_vec_vars[i];
                    } else {
                        uint32_t lanes = entry->param(i)->type().vector_lanes();
                        uint32_t ew = type_bv_width(entry->param(i)->type().element_type());
                        std::vector<BVNodeId> lanes_v(lanes);
                        for (uint32_t l = 0; l < lanes; ++l) {
                            lanes_v[l] = ctx.make_var("argvec_" + std::to_string(i) + "_" + std::to_string(l),
                                                      ew, entry->param(i)->type().element_type().is_float());
                        }
                        seed.vec_vals[entry->param(i)] = std::move(lanes_v);
                    }
                } else {
                    seed.vals[entry->param(i)] = param_vars[i];
                }
            }
        }
        if (region_cfg.capture_on_first_visit &&
            (region_cfg.capture_block == start_bb || region_cfg.capture_blocks.count(start_bb) > 0)) {
            out.captured_edges.push_back({start_bb, seed.cond, param_vars, region_cfg.param_vec_vars,
                                          seed.vals, seed.vec_vals});
            return out;
        }
        incoming[sit->second].push_back(std::move(seed));
    }

    uint64_t next_alloca_addr = region_cfg.initial_alloca_addr;
    std::unordered_set<uint64_t> alloca_bases;
    BVNodeId tls_reg_val = ctx.make_const(0x7FFE000000000000ULL, 64);
    BVNodeId sp_reg_val = ctx.make_const(0x7FFD000000000000ULL, 64);

    auto route_branch = [&](size_t src_bi, uint32_t level, BVNodeId edge_cond,
                            const BranchTarget& target,
                            const std::unordered_map<const Value*, BVNodeId>& cur_vals,
                            const SymVecMap& cur_vecs) {
        if (ctx.nodes()[edge_cond].op == BVOp::Const && ctx.nodes()[edge_cond].imm == 0) return;
        auto it = rpo_pos.find(target.block);
        if (it == rpo_pos.end()) return;
        size_t dst_bi = it->second;
        const BasicBlock* dst = target.block;

        std::unordered_map<const Value*, BVNodeId> next_vals;
        SymVecMap next_vecs;
        if (region_cfg.prune_dead_values) {
            for (const Value* v : live_in[dst_bi]) {
                if (auto vit = cur_vals.find(v); vit != cur_vals.end()) next_vals.emplace(v, vit->second);
                else if (auto vvit = cur_vecs.find(v); vvit != cur_vecs.end()) next_vecs.emplace(v, vvit->second);
            }
        } else {
            next_vals = cur_vals;
            next_vecs = cur_vecs;
        }
        if (target.args.size() != dst->param_count()) {
            out.has_type_error = true;
            out.error_msg = "Branch argument count mismatch";
        }
        size_t n_args = std::min(target.args.size(), dst->param_count());
        std::vector<BVNodeId> arg_nodes(n_args, UINT32_MAX);
        std::vector<std::vector<BVNodeId>> arg_vecs(n_args);
        for (size_t i = 0; i < n_args; ++i) {
            const Value* arg_v = target.args[i];
            const Value* param_v = dst->param(i);
            if (!arg_v || !param_v || arg_v->type() != param_v->type()) {
                out.has_type_error = true;
                out.error_msg = "Branch argument type mismatch";
            }
            if (param_v && param_v->type().is_vector()) {
                auto vvit = cur_vecs.find(arg_v);
                if (vvit != cur_vecs.end()) {
                    arg_vecs[i] = vvit->second;
                    next_vecs[param_v] = vvit->second;
                }
            } else {
                auto vit = cur_vals.find(arg_v);
                if (vit != cur_vals.end()) {
                    arg_nodes[i] = vit->second;
                    next_vals[param_v] = vit->second;
                }
            }
        }

        uint32_t dst_level = (dst_bi <= src_bi) ? (level + 1) : level;
        const uint32_t cap_lvl = std::max<uint32_t>(1u, region_cfg.capture_at_level);
        const bool is_capture_single =
            region_cfg.capture_block && dst == region_cfg.capture_block &&
            (region_cfg.capture_on_first_visit || (dst_level > level && dst_level >= cap_lvl));
        const bool is_capture_set =
            !region_cfg.capture_blocks.empty() && region_cfg.capture_blocks.count(dst) > 0;
        if (is_capture_single || is_capture_set) {
            out.captured_edges.push_back({dst, edge_cond, std::move(arg_nodes), std::move(arg_vecs),
                                          std::move(next_vals), std::move(next_vecs)});
            return;
        }
        if (dst_level > max_level) {
            out.hit_truncation = true;
            return;
        }
        incoming[dst_level * rpo.size() + dst_bi].push_back({edge_cond, std::move(next_vals), std::move(next_vecs)});
    };

    for (uint32_t level = 0; level <= max_level; ++level) {
        for (size_t bi = 0; bi < rpo.size(); ++bi) {
            auto& edges = incoming[level * rpo.size() + bi];
            if (edges.empty()) continue;

            BVNodeId cur_cond = edges[0].cond;
            std::unordered_map<const Value*, BVNodeId> vals = edges[0].vals;
            SymVecMap vec_vals = edges[0].vec_vals;
            for (size_t ei = 1; ei < edges.size(); ++ei) {
                BVNodeId ec = edges[ei].cond;
                cur_cond = ctx.make_binary(BVOp::Or, cur_cond, ec, 1);
                for (const auto& [val_ptr, node_id] : edges[ei].vals) {
                    auto vit = vals.find(val_ptr);
                    if (vit == vals.end()) {
                        vals[val_ptr] = node_id;
                    } else if (vit->second != node_id) {
                        uint32_t w = ctx.width(vit->second);
                        vit->second = ctx.make_ite(ec, coerce_width(ctx, node_id, w, false), vit->second);
                    }
                }
                for (const auto& [val_ptr, lanes] : edges[ei].vec_vals) {
                    auto vit = vec_vals.find(val_ptr);
                    if (vit == vec_vals.end()) {
                        vec_vals[val_ptr] = lanes;
                    } else if (vit->second.size() == lanes.size()) {
                        for (size_t l = 0; l < lanes.size(); ++l) {
                            if (vit->second[l] != lanes[l]) {
                                vit->second[l] = ctx.make_ite(ec, lanes[l], vit->second[l]);
                            }
                        }
                    }
                }
            }
            if (ctx.nodes()[cur_cond].op == BVOp::Const && ctx.nodes()[cur_cond].imm == 0) continue;

            SymScalarExecState exec_st{
                ctx, fn, init_mem, opts, region_cfg, out, rpo, bi, level, ret_w,
                cur_cond, vals, vec_vals, next_alloca_addr, alloca_bases,
                tls_reg_val, sp_reg_val, route_branch
            };
            for (const Instruction* inst = rpo[bi]->head(); inst != nullptr; inst = inst->next()) {
                const BVNodeId inst_cond = cur_cond;
                if (!symbolically_execute_scalar_inst(exec_st, inst)) return out;
                if (region_cfg.on_instruction) {
                    SymInstEvent ev{inst, inst_cond, &vals, &vec_vals};
                    region_cfg.on_instruction(ev);
                }
            }
        }
    }

    out.next_alloca_addr = next_alloca_addr;
    return out;
}

SymExecOutput symbolically_execute_mir(
    BVContext& ctx,
    const Function& fn,
    const std::vector<BVNodeId>& param_vars,
    InitMemEnv& init_mem,
    const EquivOptions& opts) {
    return symbolically_execute_mir_region(ctx, fn, param_vars, init_mem, opts, {});
}

} // namespace brass::verify
