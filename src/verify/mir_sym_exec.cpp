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

BVNodeId InitMemEnv::read_init_byte(BVContext& ctx, BVNodeId byte_addr) {
    for (const auto& e : bytes) if (e.addr == byte_addr) return e.val;
    BVNodeId v = ctx.make_var("mem_b" + std::to_string(bytes.size()), 8, false);
    for (const auto& e : bytes) v = ctx.make_ite(ctx.make_binary(BVOp::Eq, byte_addr, e.addr, 1), e.val, v);
    bytes.push_back({byte_addr, v});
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
    BVNodeId v = ctx.make_var("call_" + std::string(sym) + "_" + std::to_string(calls.size()),
                              w, ret_type.is_float());
    if (w == 32 && args.empty() && sym.substr(0, 4) == "ptx_") {
        if (sym == "ptx_tid_x" || sym == "ptx_tid_y" || sym == "ptx_tid_z") {
            v = ctx.make_binary(BVOp::And, v, ctx.make_const(0x3FFu, 32), 32);
        } else if (sym == "ptx_ntid_x" || sym == "ptx_ntid_y" || sym == "ptx_ntid_z") {
            v = ctx.make_binary(BVOp::Add,
                                ctx.make_binary(BVOp::And, v, ctx.make_const(0x3FFu, 32), 32),
                                ctx.make_const(1u, 32), 32);
        } else if (sym == "ptx_ctaid_x" || sym == "ptx_ctaid_y" || sym == "ptx_ctaid_z") {
            v = ctx.make_binary(BVOp::And, v, ctx.make_const(0xFFFFu, 32), 32);
        } else if (sym == "ptx_nctaid_x" || sym == "ptx_nctaid_y" || sym == "ptx_nctaid_z") {
            BVNodeId m = ctx.make_binary(BVOp::And, v, ctx.make_const(0xFFFFu, 32), 32);
            BVNodeId is0 = ctx.make_binary(BVOp::Eq, m, ctx.make_const(0u, 32), 1);
            v = ctx.make_ite(is0, ctx.make_const(1u, 32), m);
        } else if (sym == "ptx_laneid" || sym == "ptx_lane_id") {
            v = ctx.make_binary(BVOp::And, v, ctx.make_const(0x1Fu, 32), 32);
        } else {
            v = ctx.make_binary(BVOp::And, v, ctx.make_const(0x3FFFFFFu, 32), 32);
        }
    }
    for (const auto& c : calls) {
        if (c.sym == sym && c.args.size() == args.size() && ctx.width(c.ret_val) == w) {
            BVNodeId all_eq = ctx.make_const(1, 1);
            for (size_t i = 0; i < args.size(); ++i) {
                if (ctx.width(args[i]) != ctx.width(c.args[i])) { all_eq = ctx.make_const(0, 1); break; }
                all_eq = ctx.make_binary(BVOp::And, all_eq, ctx.make_binary(BVOp::Eq, args[i], c.args[i], 1), 1);
            }
            v = ctx.make_ite(all_eq, c.ret_val, v);
        }
    }
    calls.push_back({std::string(sym), args, v});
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

BVNodeId read_memory_bv(BVContext& ctx, InitMemEnv& init_mem,
                        const std::vector<SymStore>& stores, BVNodeId addr, uint32_t num_bytes) {
    BVNodeId cur = 0;
    for (uint32_t b = 0; b < num_bytes; ++b) {
        BVNodeId b_addr = (b == 0) ? addr : ctx.make_binary(BVOp::Add, addr, ctx.make_const(b, 64), 64);
        BVNodeId byte_val = read_byte_at(ctx, init_mem, stores, b_addr);
        cur = (b == 0) ? byte_val : ctx.make_concat(byte_val, cur);
    }
    return cur;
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

BVNodeId coerce_width(BVContext& ctx, BVNodeId node, uint32_t target_w, bool sign_ext = false) {
    uint32_t w = ctx.width(node);
    if (w == target_w) return node;
    if (w > target_w) return ctx.make_extract(node, target_w - 1, 0);
    return sign_ext ? ctx.make_sext(node, target_w - w) : ctx.make_zext(node, target_w - w);
}

bool is_pure_math_intrinsic(std::string_view sym) {
    static constexpr std::string_view kPure[] = {
        "ptx_rcp",      "ptx_rcp_approx", "ptx_div_approx", "ptx_ex2",       "ptx_lg2",
        "ptx_exp",      "ptx_log",        "ptx_rsqrt",      "ptx_sqrt",      "ptx_sqrt_rn",
        "ptx_fabs",     "ptx_fmin",       "ptx_fmax",       "ptx_sin",       "ptx_cos",
        "ptx_tanh",     "ptx_clamp",      "ptx_mix",        "ptx_smoothstep","ptx_step",
        "ptx_fma",      "ptx_selp",       "ptx_f16_to_f32", "ptx_f32_to_f16","ptx_i32_to_f32",
        "ptx_i64_to_f32","ptx_u32_to_f32","ptx_u64_to_f32", "ptx_f32_to_i32","ptx_f32_to_u32",
        "ptx_f32_to_f64","ptx_f64_to_f32",
        "rsqrtf", "rsqrt", "sqrtf", "sqrt", "sinf", "sin", "cosf", "cos", "tanf", "tan",
        "tanhf", "tanh", "expf", "exp", "ex2f", "ex2", "exp2f", "exp2", "logf", "log",
        "lg2f", "lg2", "log2f", "log2", "fabsf", "fabs", "fminf", "fmin", "fmaxf", "fmax",
        "floorf", "floor", "ceilf", "ceil", "roundf", "round", "truncf", "trunc",
        "fmaf", "fma", "powf", "pow", "clampf", "mixf", "smoothstepf", "stepf",
        "i32_to_f32", "f32_to_i32",
    };
    for (std::string_view k : kPure) {
        if (sym == k) return true;
    }
    return false;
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
    out.returned = ctx.make_const(0, 1);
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
    compute_rpo(fn.entry_block(), visited, rpo);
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
        if (!region_cfg.initial_vals.empty() || !region_cfg.initial_vec_vals.empty()) {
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

    uint64_t next_alloca_addr = kSymAllocaRegionBase;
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
        const bool is_capture_single =
            region_cfg.capture_block && dst == region_cfg.capture_block &&
            (region_cfg.capture_on_first_visit || dst_level > level);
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

            for (const Instruction* inst = rpo[bi]->head(); inst != nullptr; inst = inst->next()) {
                Opcode op = inst->opcode();
                uint32_t res_w = type_bv_width(inst->type());

                auto get_op = [&](size_t idx) -> BVNodeId {
                    const Value* v = inst->operand(idx);
                    if (!v) {
                        out.has_type_error = true;
                        out.error_msg = "Null instruction operand";
                        return ctx.make_const(0, 64);
                    }
                    auto it = vals.find(v);
                    if (it == vals.end()) {
                        out.has_type_error = true;
                        std::string def = "an entry value";
                        for (size_t di = 0; di < rpo.size(); ++di) {
                            for (size_t pi = 0; pi < rpo[di]->param_count(); ++pi) {
                                if (rpo[di]->param(pi) == v) def = "a parameter of block " + std::string(rpo[di]->name()) + " #" + std::to_string(di);
                            }
                            for (const Instruction* d = rpo[di]->head(); d; d = d->next()) {
                                if (d->result() == v) {
                                    def = std::string(opcode_name(d->opcode())) + " in block " +
                                          std::string(rpo[di]->name()) + " #" + std::to_string(di);
                                }
                            }
                        }
                        if (out.error_msg.empty()) out.error_msg = "Use of undefined/undominated SSA value (" + def + ") by " +
                                        std::string(opcode_name(op)) + " in block " + std::string(rpo[bi]->name()) +
                                        " #" + std::to_string(bi) + " at level " + std::to_string(level);
                        uint32_t w = type_bv_width(v->type());
                        return ctx.make_const(0, w ? w : 64);
                    }
                    return it->second;
                };
                auto set_res = [&](BVNodeId id) {
                    if (inst->result()) vals[inst->result()] = id;
                };
                const BVNodeId inst_cond = cur_cond;

                switch (op) {
                    case Opcode::iconst_i32:
                        if (inst->type() != Type::i32()) out.has_type_error = true;
                        set_res(ctx.make_const(static_cast<uint32_t>(inst->imm_i32()), 32));
                        break;
                    case Opcode::iconst_i64:
                        if (inst->type() != Type::i64()) out.has_type_error = true;
                        set_res(ctx.make_const(static_cast<uint64_t>(inst->imm_i64()), 64));
                        break;
                    case Opcode::fconst_f64: {
                        if (inst->type() == Type::f32()) {
                            float f = static_cast<float>(inst->imm_f64());
                            uint32_t bits = 0;
                            std::memcpy(&bits, &f, 4);
                            set_res(ctx.make_const(bits, 32));
                        } else {
                            if (inst->type() != Type::f64()) out.has_type_error = true;
                            uint64_t bits = 0;
                            double d = inst->imm_f64();
                            std::memcpy(&bits, &d, 8);
                            set_res(ctx.make_const(bits, 64));
                        }
                        break;
                    }
                    case Opcode::patchable_const_i32: set_res(init_mem.get_patchable_const(ctx, inst->symbol(), 32)); break;
                    case Opcode::patchable_const_i64: set_res(init_mem.get_patchable_const(ctx, inst->symbol(), 64)); break;
                    case Opcode::sext_i64:
                        if (!inst->operand(0) || inst->operand(0)->type() != Type::i32() || inst->type() != Type::i64())
                            out.has_type_error = true;
                        set_res(ctx.make_sext(coerce_width(ctx, get_op(0), 32, true), 32));
                        break;
                    case Opcode::zext_i64: {
                        BVNodeId a = get_op(0);
                        if (!inst->operand(0) ||
                            (inst->operand(0)->type() != Type::i32() &&
                             inst->operand(0)->type() != Type::i16() &&
                             inst->operand(0)->type() != Type::i8()) ||
                            inst->type() != Type::i64())
                            out.has_type_error = true;
                        uint32_t w = ctx.width(a);
                        set_res(w < 64 ? ctx.make_zext(a, 64 - w) : coerce_width(ctx, a, 64, false));
                        break;
                    }
                    case Opcode::trunc_i32:
                        if (!inst->operand(0) || inst->operand(0)->type() != Type::i64() || inst->type() != Type::i32())
                            out.has_type_error = true;
                        set_res(coerce_width(ctx, get_op(0), 32, false));
                        break;
                    case Opcode::trunc_i8:
                        if (!inst->operand(0) || !inst->operand(0)->type().is_integer() || inst->type() != Type::i8())
                            out.has_type_error = true;
                        set_res(coerce_width(ctx, get_op(0), 8, false));
                        break;
                    case Opcode::fptosi_i32:
                    case Opcode::fptosi_i32_f32: set_res(ctx.make_unary(BVOp::FpToSi, get_op(0), 32)); break;
                    case Opcode::fptosi_i64:
                    case Opcode::fptosi_i64_f32: set_res(ctx.make_unary(BVOp::FpToSi, get_op(0), 64)); break;
                    case Opcode::sitofp_f64_i32:
                    case Opcode::sitofp_f64_i64: set_res(ctx.make_unary(BVOp::SiToFp, get_op(0), 64)); break;
                    case Opcode::sitofp_f32_i32:
                    case Opcode::sitofp_f32_i64: set_res(ctx.make_unary(BVOp::SiToFp, get_op(0), 32)); break;
                    case Opcode::fptrunc_f32_f64: set_res(ctx.make_unary(BVOp::FpTrunc, get_op(0), 32)); break;
                    case Opcode::fpext_f64_f32:   set_res(ctx.make_unary(BVOp::FpExt, get_op(0), 64)); break;
                    case Opcode::fpext_f32_f16:
                        set_res(init_mem.eval_uninterpreted_call(
                            ctx, "brass_f16_to_f32", {coerce_width(ctx, get_op(0), 16, false)}, Type::f32()));
                        break;
                    case Opcode::fptrunc_f16_f32:
                        set_res(init_mem.eval_uninterpreted_call(
                            ctx, "brass_f32_to_f16", {coerce_width(ctx, get_op(0), 32, false)}, Type::f16()));
                        break;
                    case Opcode::fpext_f32_bf16:
                        set_res(ctx.make_binary(BVOp::Shl, coerce_width(ctx, get_op(0), 32, false),
                                                ctx.make_const(16, 32), 32));
                        break;
                    case Opcode::fptrunc_bf16_f32: {
                        BVNodeId u = coerce_width(ctx, get_op(0), 32, false);
                        BVNodeId hi = ctx.make_binary(BVOp::LShr, u, ctx.make_const(16, 32), 32);
                        BVNodeId lsb = ctx.make_binary(BVOp::And, hi, ctx.make_const(1, 32), 32);
                        BVNodeId rnd = ctx.make_binary(
                            BVOp::LShr,
                            ctx.make_binary(BVOp::Add, ctx.make_binary(BVOp::Add, u, ctx.make_const(0x7FFFu, 32), 32), lsb, 32),
                            ctx.make_const(16, 32), 32);
                        BVNodeId abs_u = ctx.make_binary(BVOp::And, u, ctx.make_const(0x7FFFFFFFu, 32), 32);
                        BVNodeId is_nan = ctx.make_binary(BVOp::Ugt, abs_u, ctx.make_const(0x7F800000u, 32), 1);
                        BVNodeId quiet = ctx.make_binary(BVOp::Or, hi, ctx.make_const(0x40u, 32), 32);
                        set_res(ctx.make_extract(ctx.make_ite(is_nan, quiet, rnd), 15, 0));
                        break;
                    }
                    case Opcode::bitcast_i64_f64:
                    case Opcode::bitcast_f64_i64:
                    case Opcode::bitcast_i64_tagged:
                    case Opcode::bitcast_tagged_i64: set_res(coerce_width(ctx, get_op(0), 64, false)); break;
                    case Opcode::bitcast_i32_f32:
                    case Opcode::bitcast_f32_i32:    set_res(coerce_width(ctx, get_op(0), 32, false)); break;

                    case Opcode::add:
                    case Opcode::sub:
                    case Opcode::mul: {
                        BVNodeId a = get_op(0), b = get_op(1);
                        Type t0 = inst->operand(0) ? inst->operand(0)->type() : Type::void_type();
                        Type t1 = inst->operand(1) ? inst->operand(1)->type() : Type::void_type();
                        if (t0.is_pointer_or_gcref() && t1.is_integer() && (op == Opcode::add || op == Opcode::sub)) {
                            b = coerce_width(ctx, b, 64, true);
                            set_res(ctx.make_binary(op == Opcode::add ? BVOp::Add : BVOp::Sub, a, b, 64));
                        } else if (op == Opcode::sub && t0.is_pointer_or_gcref() && t0 == t1) {
                            set_res(ctx.make_binary(BVOp::Sub, a, b, 64));
                        } else {
                            if (t0 != t1 || inst->type() != t0 || res_w == 0) out.has_type_error = true;
                            uint32_t w = res_w ? res_w : 64;
                            a = coerce_width(ctx, a, w, false);
                            b = coerce_width(ctx, b, w, false);
                            BVOp bop = t0.is_float()
                                ? (op == Opcode::add ? BVOp::FAdd : op == Opcode::sub ? BVOp::FSub : BVOp::FMul)
                                : (op == Opcode::add ? BVOp::Add  : op == Opcode::sub ? BVOp::Sub  : BVOp::Mul);
                            set_res(ctx.make_binary(bop, a, b, w));
                        }
                        break;
                    }

                    case Opcode::sdiv:
                    case Opcode::udiv:
                    case Opcode::smod:
                    case Opcode::umod: {
                        BVNodeId a = get_op(0), b = get_op(1);
                        Type t0 = inst->operand(0) ? inst->operand(0)->type() : Type::void_type();
                        Type t1 = inst->operand(1) ? inst->operand(1)->type() : Type::void_type();
                        if (t0 != t1 || inst->type() != t0 || res_w == 0) out.has_type_error = true;
                        uint32_t w = res_w ? res_w : 64;
                        a = coerce_width(ctx, a, w, false);
                        b = coerce_width(ctx, b, w, false);
                        if (t0.is_float()) {
                            set_res(ctx.make_binary(op == Opcode::sdiv ? BVOp::FDiv : BVOp::FSub, a, b, w));
                        } else {
                            BVNodeId trap_cond = ctx.make_binary(BVOp::Eq, b, ctx.make_const(0, w), 1);
                            if (op == Opcode::sdiv || op == Opcode::smod) {
                                uint64_t smin = (w == 32) ? 0x80000000ULL : 0x8000000000000000ULL;
                                uint64_t neg1 = (w == 32) ? 0xFFFFFFFFULL : ~0ULL;
                                BVNodeId ovf = ctx.make_binary(
                                    BVOp::And,
                                    ctx.make_binary(BVOp::Eq, a, ctx.make_const(smin, w), 1),
                                    ctx.make_binary(BVOp::Eq, b, ctx.make_const(neg1, w), 1), 1);
                                trap_cond = ctx.make_binary(BVOp::Or, trap_cond, ovf, 1);
                            }
                            BVNodeId trap_now = ctx.make_binary(BVOp::And, cur_cond, trap_cond, 1);
                            out.trapped = ctx.make_binary(BVOp::Or, out.trapped, trap_now, 1);
                            out.completed = ctx.make_binary(BVOp::Or, out.completed, trap_now, 1);
                            cur_cond = ctx.make_binary(BVOp::And, cur_cond, ctx.make_unary(BVOp::Not, trap_cond, 1), 1);
                            BVOp iop = (op == Opcode::sdiv) ? BVOp::SDiv : (op == Opcode::udiv) ? BVOp::UDiv
                                     : (op == Opcode::smod) ? BVOp::SRem : BVOp::URem;
                            if (w == 32 && (iop == BVOp::SDiv || iop == BVOp::SRem)) {
                                const BVNode& cb = ctx.nodes()[b];
                                if (cb.op == BVOp::Const) {
                                    const uint32_t u_d = static_cast<uint32_t>(cb.imm & 0xFFFFFFFFULL);
                                    const int32_t sd = static_cast<int32_t>(u_d);
                                    if (sd > 1 && !std::has_single_bit(u_d)) {
                                        BVNodeId neg_a = ctx.make_binary(BVOp::Slt, a, ctx.make_const(0, 32), 1);
                                        BVNodeId bad = ctx.make_binary(BVOp::And, cur_cond, neg_a, 1);
                                        if (solve_nonzero(ctx, bad, 500).status == SolveOutcome::Unsat) {
                                            iop = (iop == BVOp::SDiv) ? BVOp::UDiv : BVOp::URem;
                                        }
                                    }
                                }
                            }
                            set_res(ctx.make_binary(iop, a, b, w));
                        }
                        break;
                    }

                    case Opcode::neg: {
                        BVNodeId a = get_op(0);
                        uint32_t w = res_w ? res_w : ctx.width(a);
                        a = coerce_width(ctx, a, w, false);
                        set_res(ctx.make_unary(inst->type().is_float() ? BVOp::FNeg : BVOp::Neg, a, w));
                        break;
                    }

                    case Opcode::fabs_f32: case Opcode::fabs_f64:
                    case Opcode::sqrt_f32: case Opcode::sqrt_f64:
                    case Opcode::floor_f32: case Opcode::floor_f64:
                    case Opcode::ceil_f32: case Opcode::ceil_f64:
                    case Opcode::round_f32: case Opcode::round_f64: {
                        uint32_t w = (op == Opcode::fabs_f32 || op == Opcode::sqrt_f32 || op == Opcode::floor_f32 ||
                                      op == Opcode::ceil_f32 || op == Opcode::round_f32) ? 32 : 64;
                        BVOp uop = (op == Opcode::fabs_f32 || op == Opcode::fabs_f64) ? BVOp::FAbs
                                 : (op == Opcode::sqrt_f32 || op == Opcode::sqrt_f64) ? BVOp::FSqrt
                                 : (op == Opcode::floor_f32 || op == Opcode::floor_f64) ? BVOp::FFloor
                                 : (op == Opcode::ceil_f32 || op == Opcode::ceil_f64) ? BVOp::FCeil : BVOp::FRound;
                        set_res(ctx.make_unary(uop, coerce_width(ctx, get_op(0), w, false), w));
                        break;
                    }
                    case Opcode::fmin_f32: case Opcode::fmin_f64:
                    case Opcode::fmax_f32: case Opcode::fmax_f64: {
                        uint32_t w = (op == Opcode::fmin_f32 || op == Opcode::fmax_f32) ? 32 : 64;
                        BVOp bop = (op == Opcode::fmin_f32 || op == Opcode::fmin_f64) ? BVOp::FMin : BVOp::FMax;
                        set_res(ctx.make_binary(bop, coerce_width(ctx, get_op(0), w, false),
                                                coerce_width(ctx, get_op(1), w, false), w));
                        break;
                    }
                    case Opcode::fma_f32: case Opcode::fma_f64: {
                        uint32_t w = (op == Opcode::fma_f32) ? 32 : 64;
                        Type ft = (op == Opcode::fma_f32) ? Type::f32() : Type::f64();
                        set_res(init_mem.eval_uninterpreted_call(
                            ctx, op == Opcode::fma_f32 ? "fmaf" : "fma",
                            {coerce_width(ctx, get_op(0), w, false),
                             coerce_width(ctx, get_op(1), w, false),
                             coerce_width(ctx, get_op(2), w, false)},
                            ft));
                        break;
                    }
                    case Opcode::and_: case Opcode::or_: case Opcode::xor_:
                    case Opcode::shl:  case Opcode::lshr: case Opcode::ashr: {
                        BVNodeId a = get_op(0), b = get_op(1);
                        Type t0 = inst->operand(0) ? inst->operand(0)->type() : Type::void_type();
                        Type t1 = inst->operand(1) ? inst->operand(1)->type() : Type::void_type();
                        if (!t0.is_integer() || !t1.is_integer() || inst->type() != t0 || res_w == 0)
                            out.has_type_error = true;
                        if ((op == Opcode::and_ || op == Opcode::or_ || op == Opcode::xor_) && t0 != t1)
                            out.has_type_error = true;
                        uint32_t w = res_w ? res_w : 64;
                        BVOp bv_op = (op == Opcode::and_) ? BVOp::And : (op == Opcode::or_)  ? BVOp::Or
                                   : (op == Opcode::xor_) ? BVOp::Xor : (op == Opcode::shl)  ? BVOp::Shl
                                   : (op == Opcode::lshr) ? BVOp::LShr : BVOp::AShr;
                        set_res(ctx.make_binary(bv_op, coerce_width(ctx, a, w, false),
                                                coerce_width(ctx, b, w, false), w));
                        break;
                    }
                    case Opcode::not_: case Opcode::clz: case Opcode::ctz: case Opcode::popcnt: {
                        BVNodeId a = get_op(0);
                        uint32_t w = res_w ? res_w : ctx.width(a);
                        BVOp bv_op = (op == Opcode::not_) ? BVOp::Not : (op == Opcode::clz) ? BVOp::Clz
                                   : (op == Opcode::ctz)  ? BVOp::Ctz : BVOp::Popcnt;
                        set_res(ctx.make_unary(bv_op, coerce_width(ctx, a, w, false), w));
                        break;
                    }
                    case Opcode::eq: case Opcode::ne:
                    case Opcode::slt: case Opcode::ult: case Opcode::sle: case Opcode::ule:
                    case Opcode::sgt: case Opcode::ugt: case Opcode::sge: case Opcode::uge: {
                        BVNodeId a = get_op(0), b = get_op(1);
                        Type t0 = inst->operand(0) ? inst->operand(0)->type() : Type::void_type();
                        Type t1 = inst->operand(1) ? inst->operand(1)->type() : Type::void_type();
                        if (t0 != t1 || inst->type() != Type::i32()) out.has_type_error = true;
                        uint32_t w = type_bv_width(t0);
                        if (w == 0) w = 64;
                        a = coerce_width(ctx, a, w, false);
                        b = coerce_width(ctx, b, w, false);
                        BVOp bop = t0.is_float()
                            ? ((op == Opcode::eq) ? BVOp::FEq : (op == Opcode::ne) ? BVOp::FNe
                               : (op == Opcode::slt || op == Opcode::ult) ? BVOp::FLt
                               : (op == Opcode::sle || op == Opcode::ule) ? BVOp::FLe
                               : (op == Opcode::sgt || op == Opcode::ugt) ? BVOp::FGt : BVOp::FGe)
                            : ((op == Opcode::eq)  ? BVOp::Eq  : (op == Opcode::ne)  ? BVOp::Ne
                               : (op == Opcode::slt) ? BVOp::Slt : (op == Opcode::ult) ? BVOp::Ult
                               : (op == Opcode::sle) ? BVOp::Sle : (op == Opcode::ule) ? BVOp::Ule
                               : (op == Opcode::sgt) ? BVOp::Sgt : (op == Opcode::ugt) ? BVOp::Ugt
                               : (op == Opcode::sge) ? BVOp::Sge : BVOp::Uge);
                        set_res(ctx.make_zext(ctx.make_binary(bop, a, b, 1), 31));
                        break;
                    }
                    case Opcode::sadd_overflow: case Opcode::ssub_overflow: case Opcode::smul_overflow:
                    case Opcode::uadd_overflow: case Opcode::usub_overflow: case Opcode::umul_overflow: {
                        BVNodeId a = get_op(0), b = get_op(1);
                        Type t0 = inst->operand(0) ? inst->operand(0)->type() : Type::void_type();
                        Type t1 = inst->operand(1) ? inst->operand(1)->type() : Type::void_type();
                        if (t0 != t1 || !t0.is_integer() || inst->type() != Type::i32()) out.has_type_error = true;
                        uint32_t w = type_bv_width(t0);
                        if (w == 0) w = 32;
                        BVOp ovf_op = (op == Opcode::sadd_overflow) ? BVOp::SAddOvf
                                    : (op == Opcode::ssub_overflow) ? BVOp::SSubOvf
                                    : (op == Opcode::smul_overflow) ? BVOp::SMulOvf
                                    : (op == Opcode::uadd_overflow) ? BVOp::UAddOvf
                                    : (op == Opcode::usub_overflow) ? BVOp::USubOvf : BVOp::UMulOvf;
                        set_res(ctx.make_zext(ctx.make_binary(ovf_op, coerce_width(ctx, a, w, false),
                                                              coerce_width(ctx, b, w, false), 1), 31));
                        break;
                    }

                    case Opcode::select: {
                        BVNodeId cond_v = get_op(0);
                        if (!inst->operand(0) || inst->operand(0)->type() != Type::i32() ||
                            !inst->operand(1) || !inst->operand(2) ||
                            inst->operand(1)->type() != inst->operand(2)->type() ||
                            inst->type() != inst->operand(1)->type())
                            out.has_type_error = true;
                        uint32_t cw = ctx.width(cond_v);
                        BVNodeId cond_bit = ctx.make_binary(BVOp::Ne, cond_v, ctx.make_const(0, cw), 1);
                        if (inst->type().is_vector()) {
                            auto it1 = inst->operand(1) ? vec_vals.find(inst->operand(1)) : vec_vals.end();
                            auto it2 = inst->operand(2) ? vec_vals.find(inst->operand(2)) : vec_vals.end();
                            uint32_t lanes = inst->type().vector_lanes();
                            uint32_t ew = type_bv_width(inst->type().element_type());
                            ew = ew ? ew : 32;
                            if (it1 == vec_vals.end() || it2 == vec_vals.end() ||
                                it1->second.size() != lanes || it2->second.size() != lanes) {
                                out.has_type_error = true;
                            } else if (inst->result()) {
                                std::vector<BVNodeId> dst(lanes);
                                for (uint32_t li = 0; li < lanes; ++li) {
                                    dst[li] = ctx.make_ite(cond_bit,
                                        coerce_width(ctx, it1->second[li], ew, false),
                                        coerce_width(ctx, it2->second[li], ew, false));
                                }
                                vec_vals[inst->result()] = std::move(dst);
                            }
                        } else {
                            BVNodeId t_v = get_op(1), f_v = get_op(2);
                            uint32_t w = res_w ? res_w : ctx.width(t_v);
                            set_res(ctx.make_ite(cond_bit, coerce_width(ctx, t_v, w, false), coerce_width(ctx, f_v, w, false)));
                        }
                        break;
                    }

                    case Opcode::alloca_: {
                        uint64_t addr = next_alloca_addr;
                        uint64_t sz = inst->imm_i32() > 0 ? static_cast<uint64_t>(inst->imm_i32()) : 16ULL;
                        next_alloca_addr += (sz + 15ULL) & ~15ULL;
                        alloca_bases.insert(addr);
                        set_res(ctx.make_const(addr, 64));
                        break;
                    }
                    case Opcode::pinned_tls_read:  set_res(tls_reg_val); break;
                    case Opcode::pinned_tls_write:
                        tls_reg_val = ctx.make_ite(cur_cond, coerce_width(ctx, get_op(0), 64, false), tls_reg_val);
                        break;
                    case Opcode::read_sp:          set_res(sp_reg_val); break;

                    case Opcode::load:
                    case Opcode::load_indexed: {
                        BVNodeId addr = coerce_width(ctx, get_op(0), 64, false);
                        if (op == Opcode::load_indexed) {
                            Type idx_t = inst->operand(1) ? inst->operand(1)->type() : Type::i64();
                            BVNodeId idx64 = coerce_width(ctx, get_op(1), 64, idx_t.is_integer());
                            if (inst->scale() > 1)
                                idx64 = ctx.make_binary(BVOp::Mul, idx64, ctx.make_const(inst->scale(), 64), 64);
                            addr = ctx.make_binary(BVOp::Add, addr, idx64, 64);
                        }
                        if (inst->offset() != 0)
                            addr = ctx.make_binary(BVOp::Add, addr,
                                ctx.make_const(static_cast<uint64_t>(static_cast<int64_t>(inst->offset())), 64), 64);
                        uint32_t num_bytes = static_cast<uint32_t>(inst->type().size_in_bytes());
                        if (num_bytes == 0 || num_bytes > 8) {
                            out.supported = false;
                            out.error_msg = "Unsupported load width";
                            return out;
                        }
                        set_res(read_memory_bv(ctx, init_mem, out.stores, addr, num_bytes));
                        break;
                    }

                    case Opcode::store:
                    case Opcode::store_indexed: {
                        BVNodeId base = coerce_width(ctx, get_op(0), 64, false);
                        BVNodeId addr = base;
                        BVNodeId val = (op == Opcode::store) ? get_op(1) : get_op(2);
                        if (op == Opcode::store_indexed) {
                            Type idx_t = inst->operand(1) ? inst->operand(1)->type() : Type::i64();
                            BVNodeId idx64 = coerce_width(ctx, get_op(1), 64, idx_t.is_integer());
                            if (inst->scale() > 1)
                                idx64 = ctx.make_binary(BVOp::Mul, idx64, ctx.make_const(inst->scale(), 64), 64);
                            addr = ctx.make_binary(BVOp::Add, addr, idx64, 64);
                        }
                        if (inst->offset() != 0)
                            addr = ctx.make_binary(BVOp::Add, addr,
                                ctx.make_const(static_cast<uint64_t>(static_cast<int64_t>(inst->offset())), 64), 64);
                        uint32_t num_bytes = static_cast<uint32_t>(inst->memory_type().size_in_bytes());
                        if (num_bytes == 0 || num_bytes > 8) {
                            out.supported = false;
                            out.error_msg = "Unsupported store width";
                            return out;
                        }
                        bool is_local = is_alloca_address(ctx, base, alloca_bases);
                        out.stores.push_back({cur_cond, addr, num_bytes, coerce_width(ctx, val, num_bytes * 8, false), is_local});
                        break;
                    }

                    case Opcode::write_barrier:
                    case Opcode::safepoint:
                    case Opcode::keep_alive:
                    case Opcode::resume_point:
                        break;

                    case Opcode::func_addr:
                        set_res(init_mem.eval_uninterpreted_call(ctx, inst->symbol(), {}, Type::ptr()));
                        break;

                    case Opcode::call:
                    case Opcode::patchable_call: {
                        std::string_view sym = inst->symbol();
                        std::vector<BVNodeId> call_args;
                        // A vector argument (a texel stored, a sample's coordinates)
                        // is passed as its lanes, in place.
                        for (size_t i = 0; i < inst->operand_count(); ++i) {
                            const Value* a = inst->operand(i);
                            if (a && a->type().is_vector()) {
                                if (auto vit = vec_vals.find(a); vit != vec_vals.end()) {
                                    call_args.insert(call_args.end(), vit->second.begin(), vit->second.end());
                                    continue;
                                }
                            }
                            call_args.push_back(get_op(i));
                        }
                        if (region_cfg.model_call) {
                            BVNodeId scalar = UINT32_MAX;
                            std::vector<BVNodeId> lanes;
                            if (region_cfg.model_call(inst, call_args, cur_cond, scalar, lanes)) {
                                if (inst->result() && inst->type().is_vector()) {
                                    vec_vals[inst->result()] = std::move(lanes);
                                } else if (inst->result() && scalar != UINT32_MAX) {
                                    set_res(scalar);
                                }
                                break;
                            }
                        }
                        BVNodeId gpu_v = try_eval_gpu_call_bv(ctx, sym, call_args);
                        const bool is_ro_coord =
                            (sym == "ptx_tid_x" || sym == "ptx_tid_y" || sym == "ptx_tid_z" ||
                             sym == "ptx_ntid_x" || sym == "ptx_ntid_y" || sym == "ptx_ntid_z" ||
                             sym == "ptx_ctaid_x" || sym == "ptx_ctaid_y" || sym == "ptx_ctaid_z" ||
                             sym == "ptx_nctaid_x" || sym == "ptx_nctaid_y" || sym == "ptx_nctaid_z" ||
                             sym == "ptx_laneid" || sym == "ptx_lane_id" ||
                             sym == "ptx_global_tid_x" || sym == "ptx_global_id_x");
                        if (gpu_v != UINT32_MAX || is_ro_coord || is_pure_math_intrinsic(sym) || opts.assume_calls_pure) {
                            if (inst->result() && !inst->type().is_void()) {
                                set_res(init_mem.eval_uninterpreted_call(ctx, sym, call_args, inst->type()));
                            }
                        } else {
                            out.supported = false;
                            out.error_msg = "Unsupported potentially stateful call in MIR equivalence checker: " +
                                            std::string(sym);
                            return out;
                        }
                        break;
                    }

                    case Opcode::guard: {
                        BVNodeId cond_v = get_op(0);
                        if (!inst->operand(0) || inst->operand(0)->type() != Type::i32()) out.has_type_error = true;
                        uint32_t cw = ctx.width(cond_v);
                        BVNodeId is_zero = ctx.make_binary(BVOp::Eq, cond_v, ctx.make_const(0, cw), 1);
                        BVNodeId fail_now = ctx.make_binary(BVOp::And, cur_cond, is_zero, 1);
                        if (!(ctx.nodes()[fail_now].op == BVOp::Const && ctx.nodes()[fail_now].imm == 0)) {
                            SymGuardExit ge;
                            ge.fail_cond = fail_now;
                            ge.resume_id = inst->resume_id();
                            ge.exit_symbol = std::string(inst->symbol());
                            for (const Value* sv : inst->state_map()) {
                                if (!sv) {
                                    out.has_type_error = true;
                                    out.error_msg = "Null state_map value in guard";
                                    ge.state_types.push_back(Type::i64());
                                    ge.state_vals.push_back(ctx.make_const(0, 64));
                                    continue;
                                }
                                auto vit = vals.find(sv);
                                if (vit == vals.end()) {
                                    out.has_type_error = true;
                                    out.error_msg = "Undefined state_map SSA value in guard";
                                    uint32_t sw = type_bv_width(sv->type());
                                    ge.state_types.push_back(sv->type());
                                    ge.state_vals.push_back(ctx.make_const(0, sw ? sw : 64));
                                } else {
                                    ge.state_types.push_back(sv->type());
                                    ge.state_vals.push_back(vit->second);
                                }
                            }
                            out.guard_exits.push_back(std::move(ge));
                        }
                        out.guard_failed = ctx.make_binary(BVOp::Or, out.guard_failed, fail_now, 1);
                        out.completed = ctx.make_binary(BVOp::Or, out.completed, fail_now, 1);
                        cur_cond = ctx.make_binary(BVOp::And, cur_cond, ctx.make_unary(BVOp::Not, is_zero, 1), 1);
                        break;
                    }

                    case Opcode::br:
                        route_branch(bi, level, cur_cond, inst->branch_target(), vals, vec_vals);
                        break;

                    case Opcode::br_if: {
                        BVNodeId cond_v = get_op(0);
                        if (!inst->operand(0) || inst->operand(0)->type() != Type::i32()) out.has_type_error = true;
                        uint32_t cw = ctx.width(cond_v);
                        BVNodeId c_true = ctx.make_binary(BVOp::Ne, cond_v, ctx.make_const(0, cw), 1);
                        BVNodeId c_false = ctx.make_binary(BVOp::Eq, cond_v, ctx.make_const(0, cw), 1);
                        route_branch(bi, level, ctx.make_binary(BVOp::And, cur_cond, c_true, 1), inst->true_target(), vals, vec_vals);
                        route_branch(bi, level, ctx.make_binary(BVOp::And, cur_cond, c_false, 1), inst->false_target(), vals, vec_vals);
                        break;
                    }

                    case Opcode::switch_: {
                        BVNodeId cond_v = get_op(0);
                        Type ct = inst->operand(0) ? inst->operand(0)->type() : Type::i32();
                        uint32_t cw = ctx.width(cond_v);
                        BVNodeId rem_cond = cur_cond;
                        for (const auto& sc : inst->switch_cases()) {
                            uint64_t case_bits = (cw < 64)
                                ? (static_cast<uint64_t>(sc.value) & ((1ULL << cw) - 1ULL))
                                : static_cast<uint64_t>(sc.value);
                            if (unsigned nb = narrow_int_bits(ct))
                                case_bits = static_cast<uint64_t>(narrow_zext(static_cast<uint64_t>(sc.value), nb));
                            BVNodeId hit = ctx.make_binary(BVOp::Eq, cond_v, ctx.make_const(case_bits, cw), 1);
                            route_branch(bi, level, ctx.make_binary(BVOp::And, rem_cond, hit, 1), sc.target, vals, vec_vals);
                            rem_cond = ctx.make_binary(BVOp::And, rem_cond, ctx.make_unary(BVOp::Not, hit, 1), 1);
                        }
                        route_branch(bi, level, rem_cond, inst->default_target(), vals, vec_vals);
                        break;
                    }

                    case Opcode::ret: {
                        bool first_ret = (ctx.nodes()[out.returned].op == BVOp::Const &&
                                          ctx.nodes()[out.returned].imm == 0);
                        out.returned = ctx.make_binary(BVOp::Or, out.returned, cur_cond, 1);
                        out.completed = ctx.make_binary(BVOp::Or, out.completed, cur_cond, 1);
                        if (!fn.return_type().is_void()) {
                            if (inst->operand_count() == 0 || !inst->operand(0) ||
                                inst->operand(0)->type() != fn.return_type())
                                out.has_type_error = true;
                            if (fn.return_type().is_vector()) {
                                const Value* rv_val = inst->operand_count() > 0 ? inst->operand(0) : nullptr;
                                auto vvit = rv_val ? vec_vals.find(rv_val) : vec_vals.end();
                                uint32_t lanes = fn.return_type().vector_lanes();
                                uint32_t ew = type_bv_width(fn.return_type().element_type());
                                ew = ew ? ew : 32;
                                if (vvit == vec_vals.end() || vvit->second.size() != lanes) {
                                    out.has_type_error = true;
                                } else {
                                    if (out.ret_vec.size() != lanes)
                                        out.ret_vec.assign(lanes, ctx.make_const(0, ew));
                                    for (uint32_t li = 0; li < lanes; ++li) {
                                        BVNodeId lane_v = coerce_width(ctx, vvit->second[li], ew, false);
                                        out.ret_vec[li] = first_ret ? lane_v
                                                                    : ctx.make_ite(cur_cond, lane_v, out.ret_vec[li]);
                                    }
                                }
                            } else {
                                BVNodeId rv = coerce_width(ctx, get_op(0), ret_w, false);
                                out.ret_val = first_ret ? rv : ctx.make_ite(cur_cond, rv, out.ret_val);
                            }
                        }
                        break;
                    }

                    case Opcode::unreachable:
                        out.trapped = ctx.make_binary(BVOp::Or, out.trapped, cur_cond, 1);
                        out.completed = ctx.make_binary(BVOp::Or, out.completed, cur_cond, 1);
                        cur_cond = ctx.make_const(0, 1);
                        break;

                    default:
                        if (symbolically_execute_vec_inst(ctx, init_mem, out, cur_cond, inst, vals, vec_vals, alloca_bases)) {
                            if (!out.supported) return out;
                            break;
                        }
                        out.supported = false;
                        out.error_msg = "Unsupported opcode in MIR equivalence checker: " +
                                        std::string(opcode_name(op));
                        return out;
                }
                if (region_cfg.on_instruction) {
                    SymInstEvent ev{inst, inst_cond, &vals, &vec_vals};
                    region_cfg.on_instruction(ev);
                }
            }
        }
    }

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
