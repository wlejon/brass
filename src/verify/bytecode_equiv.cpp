#include <brass/verify/bytecode_equiv.hpp>
#include <brass/vm/bytecode_compiler.hpp>
#include "bytecode_equiv_vec.hpp"
#include "certified_vc_internal.hpp"
#include "mir_sym_exec.hpp"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <set>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace brass::verify {

namespace {

BVNodeId fit_w(BVContext& ctx, BVNodeId n, uint32_t w, bool sext = false) {
    uint32_t cur = ctx.width(n);
    if (cur == w) return n;
    if (cur > w) return ctx.make_extract(n, w - 1, 0);
    return sext ? ctx.make_sext(n, w - cur) : ctx.make_zext(n, w - cur);
}

struct BcState {
    std::vector<BVNodeId> regs;
    std::vector<std::vector<BVNodeId>> vec_regs;
    BVNodeId cond = 0;

    static bool merge_into(BVContext& ctx, BcState& dst, BVNodeId ec, const BcState& src) {
        dst.cond = ctx.make_binary(BVOp::Or, dst.cond, ec, 1);
        const size_t n = std::min(dst.regs.size(), src.regs.size());
        for (size_t i = 0; i < n; ++i) {
            if (dst.regs[i] != src.regs[i]) dst.regs[i] = ctx.make_ite(ec, src.regs[i], dst.regs[i]);
        }
        const size_t vn = std::min(dst.vec_regs.size(), src.vec_regs.size());
        for (size_t i = 0; i < vn; ++i) {
            if (dst.vec_regs[i].size() != src.vec_regs[i].size()) return false;
            for (size_t li = 0; li < dst.vec_regs[i].size(); ++li) {
                if (dst.vec_regs[i][li] != src.vec_regs[i][li]) {
                    dst.vec_regs[i][li] = ctx.make_ite(ec, src.vec_regs[i][li], dst.vec_regs[i][li]);
                }
            }
        }
        return true;
    }
};

struct BcExecResult {
    bool supported = true;
    bool hit_truncation = false;
    std::string error_msg;
    BVNodeId completed = 0;
    BVNodeId trapped = 0;
    BVNodeId abi_error = 0;
    BVNodeId returned = 0;
    BVNodeId ret_val = 0;
    std::vector<BVNodeId> ret_vec;
    std::vector<SymStore> stores;
};

struct BcBlock {
    size_t start_pc = 0;
    std::vector<size_t> pcs;
    std::vector<size_t> succs;
};

BcExecResult symbolically_execute_bytecode(
    BVContext& ctx,
    const Function& mir_fn,
    const BytecodeFunction& bc_fn,
    const std::vector<BVNodeId>& param_vars,
    const std::vector<std::vector<BVNodeId>>& param_vec_vars,
    InitMemEnv& init_mem,
    const EquivOptions& opts) {

    BcExecResult out;
    out.completed = ctx.make_const(0, 1);
    out.trapped = ctx.make_const(0, 1);
    out.abi_error = ctx.make_const(0, 1);
    out.returned = ctx.make_const(0, 1);
    const Type ret_ty = mir_fn.return_type();
    const uint32_t ret_w = type_bv_width(ret_ty);
    out.ret_val = ret_w > 0 ? ctx.make_const(0, ret_w) : 0;
    if (ret_ty.is_vector()) {
        const uint32_t ew = type_bv_width(ret_ty.element_type());
        out.ret_vec.assign(ret_ty.vector_lanes(), ctx.make_const(0, ew ? ew : 32));
    }

    if (bc_fn.code.empty()) {
        out.supported = false;
        out.error_msg = "BytecodeFunction has empty code";
        return out;
    }

    // Step 1: Discover reachable bytecode PCs & basic block leaders.
    const size_t code_n = bc_fn.code.size();
    std::set<size_t> leaders = {0};
    std::set<size_t> visited_pc = {0};
    std::deque<size_t> work = {0};
    while (!work.empty()) {
        size_t pc = work.front();
        work.pop_front();
        while (pc < code_n) {
            BytecodeWord word = bc_fn.code[pc];
            BytecodeOp op = decode_op(word);
            size_t step = bytecode_inst_words(op);
            if (pc + step > code_n) {
                out.supported = false;
                out.error_msg = "Truncated multi-word bytecode instruction";
                return out;
            }
            if (op == BytecodeOp::jump) {
                int64_t tgt = bytecode_branch_target(word, pc);
                if (tgt < 0 || static_cast<size_t>(tgt) >= code_n) {
                    out.supported = false; out.error_msg = "Bytecode jump target out of bounds"; return out;
                }
                leaders.insert(static_cast<size_t>(tgt));
                if (visited_pc.insert(static_cast<size_t>(tgt)).second) work.push_back(static_cast<size_t>(tgt));
                break;
            }
            if (op == BytecodeOp::jump_if || op == BytecodeOp::jump_if_not || is_bytecode_cond_branch(op)) {
                int64_t tgt = bytecode_branch_target(word, pc);
                if (tgt < 0 || static_cast<size_t>(tgt) >= code_n || pc + step >= code_n) {
                    out.supported = false; out.error_msg = "Bytecode branch target out of bounds"; return out;
                }
                leaders.insert(static_cast<size_t>(tgt));
                leaders.insert(pc + step);
                if (visited_pc.insert(static_cast<size_t>(tgt)).second) work.push_back(static_cast<size_t>(tgt));
                if (visited_pc.insert(pc + step).second) work.push_back(pc + step);
                break;
            }
            if (op == BytecodeOp::switch_) {
                uint32_t tid = decode_uimm32(word);
                if (tid >= bc_fn.switch_tables.size()) {
                    out.supported = false; out.error_msg = "Invalid switch table index"; return out;
                }
                const SwitchTable& tbl = bc_fn.switch_tables[tid];
                auto add_tgt = [&](int32_t t) -> bool {
                    if (t < 0 || static_cast<size_t>(t) >= code_n) return false;
                    leaders.insert(static_cast<size_t>(t));
                    if (visited_pc.insert(static_cast<size_t>(t)).second) work.push_back(static_cast<size_t>(t));
                    return true;
                };
                if (!add_tgt(tbl.default_offset)) { out.supported = false; out.error_msg = "Switch default OOB"; return out; }
                for (const auto& [cv, t] : tbl.cases) {
                    if (!add_tgt(t)) { out.supported = false; out.error_msg = "Switch case target OOB"; return out; }
                }
                break;
            }
            if (op == BytecodeOp::ret || op == BytecodeOp::ret_void || op == BytecodeOp::unreachable) break;
            pc += step;
            if (pc >= code_n) {
                out.supported = false; out.error_msg = "Bytecode falls off end without terminator"; return out;
            }
            if (!visited_pc.insert(pc).second) break;
        }
    }

    std::vector<BcBlock> blocks;
    std::unordered_map<size_t, size_t> leader_to_idx;
    for (size_t lp : leaders) {
        if (!visited_pc.count(lp)) continue;
        leader_to_idx[lp] = blocks.size();
        BcBlock blk;
        blk.start_pc = lp;
        size_t pc = lp;
        while (pc < code_n) {
            BytecodeWord word = bc_fn.code[pc];
            BytecodeOp op = decode_op(word);
            size_t step = bytecode_inst_words(op);
            blk.pcs.push_back(pc);
            if (op == BytecodeOp::jump) {
                blk.succs.push_back(static_cast<size_t>(bytecode_branch_target(word, pc)));
                break;
            }
            if (op == BytecodeOp::jump_if || op == BytecodeOp::jump_if_not || is_bytecode_cond_branch(op)) {
                blk.succs.push_back(static_cast<size_t>(bytecode_branch_target(word, pc)));
                blk.succs.push_back(pc + step);
                break;
            }
            if (op == BytecodeOp::switch_) {
                const SwitchTable& tbl = bc_fn.switch_tables[decode_uimm32(word)];
                for (const auto& [cv, t] : tbl.cases) blk.succs.push_back(static_cast<size_t>(t));
                blk.succs.push_back(static_cast<size_t>(tbl.default_offset));
                break;
            }
            if (op == BytecodeOp::ret || op == BytecodeOp::ret_void || op == BytecodeOp::unreachable) break;
            pc += step;
            if (leaders.count(pc)) { blk.succs.push_back(pc); break; }
        }
        blocks.push_back(std::move(blk));
    }

    std::vector<uint8_t> vis(blocks.size(), 0);
    std::vector<size_t> postorder;
    std::function<void(size_t)> dfs = [&](size_t bi) {
        if (bi >= blocks.size() || vis[bi]) return;
        vis[bi] = 1;
        for (size_t s : blocks[bi].succs) {
            auto it = leader_to_idx.find(s);
            if (it != leader_to_idx.end()) dfs(it->second);
        }
        postorder.push_back(bi);
    };
    dfs(0);
    std::reverse(postorder.begin(), postorder.end());
    std::vector<size_t> rpo_pos(blocks.size(), SIZE_MAX);
    for (size_t i = 0; i < postorder.size(); ++i) rpo_pos[postorder[i]] = i;

    const uint32_t num_regs = bc_fn.num_registers;
    BcState seed;
    seed.cond = ctx.make_const(1, 1);
    seed.regs.resize(num_regs);
    seed.vec_regs.resize(num_regs);
    for (uint32_t i = 0; i < num_regs; ++i) {
        if (i < param_vars.size() && i < mir_fn.param_count() && mir_fn.param_type(i).is_vector()) {
            seed.regs[i] = ctx.make_const(0, 64);
            seed.vec_regs[i] = param_vec_vars[i];
        } else if (i < param_vars.size()) {
            seed.regs[i] = fit_w(ctx, param_vars[i], 64, false);
        } else {
            seed.regs[i] = ctx.make_var("bc_init_r" + std::to_string(i), 64, false);
            if (i < bc_fn.register_types.size() && bc_fn.register_types[i].is_vector()) {
                const Type vt = bc_fn.register_types[i];
                const uint32_t ew = type_bv_width(vt.element_type());
                if (ew > 0 && vt.vector_lanes() > 0) {
                    seed.vec_regs[i].reserve(vt.vector_lanes());
                    for (uint32_t li = 0; li < vt.vector_lanes(); ++li) {
                        seed.vec_regs[i].push_back(ctx.make_var(
                            "bc_init_v" + std::to_string(i) + "_l" + std::to_string(li), ew, vt.element_type().is_float()));
                    }
                }
            }
        }
    }

    uint64_t next_alloca_addr = kSymAllocaRegionBase;
    bool has_alloca = false;
    auto is_bc_local_alloca_store = [&](BVNodeId addr, uint32_t nb) -> bool {
        if (!has_alloca) return false;
        uint64_t c = 0;
        if (!try_eval_const_u64(ctx, addr, c)) return false;
        return c >= kSymAllocaRegionBase && (c - kSymAllocaRegionBase) < kSymAllocaRegionBytes &&
               nb <= (kSymAllocaRegionBytes - (c - kSymAllocaRegionBase));
    };

    const uint32_t max_level = opts.loop_unroll_bound;
    std::vector<std::vector<std::vector<BcState>>> incoming(
        max_level + 1, std::vector<std::vector<BcState>>(postorder.size()));
    incoming[0][0].push_back(std::move(seed));

    auto route_pc = [&](size_t src_rpo, uint32_t level, BVNodeId edge_cond, size_t tgt, const BcState& st) {
        if (ctx.nodes()[edge_cond].op == BVOp::Const && ctx.nodes()[edge_cond].imm == 0) return;
        auto it = leader_to_idx.find(tgt);
        if (it == leader_to_idx.end() || rpo_pos[it->second] == SIZE_MAX) {
            out.supported = false; out.error_msg = "Bytecode branch to unknown PC"; return;
        }
        size_t dst_rpo = rpo_pos[it->second];
        uint32_t dst_level = (dst_rpo <= src_rpo) ? (level + 1) : level;
        if (dst_level > max_level) { out.hit_truncation = true; return; }
        BcState nxt = st;
        nxt.cond = edge_cond;
        incoming[dst_level][dst_rpo].push_back(std::move(nxt));
    };

    for (uint32_t level = 0; level <= max_level; ++level) {
        for (size_t ri = 0; ri < postorder.size(); ++ri) {
            auto& edges = incoming[level][ri];
            if (edges.empty()) continue;

            BcState st = edges[0];
            for (size_t ei = 1; ei < edges.size(); ++ei) {
                if (!BcState::merge_into(ctx, st, edges[ei].cond, edges[ei])) {
                    out.supported = false;
                    out.error_msg = "Mismatched vector register lane count across CFG merge in bytecode";
                    return out;
                }
            }
            BVNodeId cur_cond = st.cond;

            auto check_reg = [&](uint32_t r) -> bool {
                if (r >= st.regs.size()) {
                    out.supported = false; out.error_msg = "Bytecode register index out of bounds"; return false;
                }
                return true;
            };
            auto emit_trap = [&](BVNodeId trap_c) {
                BVNodeId tn = ctx.make_binary(BVOp::And, cur_cond, trap_c, 1);
                out.trapped = ctx.make_binary(BVOp::Or, out.trapped, tn, 1);
                out.completed = ctx.make_binary(BVOp::Or, out.completed, tn, 1);
                cur_cond = ctx.make_binary(BVOp::And, cur_cond, ctx.make_unary(BVOp::Not, trap_c, 1), 1);
            };

            const BcBlock& blk = blocks[postorder[ri]];
            bool terminated = false;
            for (size_t pc : blk.pcs) {
                const BytecodeWord inst = bc_fn.code[pc];
                const BytecodeOp op = decode_op(inst);
                const uint32_t a = decode_a(inst), b = decode_b(inst), c = decode_c(inst), d = decode_d(inst);

                auto set_r32 = [&](uint32_t dst, BVNodeId v32) {
                    if (!check_reg(dst)) return;
                    st.regs[dst] = ctx.make_zext(fit_w(ctx, v32, 32), 32);
                };
                auto set_r64 = [&](uint32_t dst, BVNodeId v64) {
                    if (!check_reg(dst)) return;
                    st.regs[dst] = fit_w(ctx, v64, 64);
                };
                auto get_r32 = [&](uint32_t r) -> BVNodeId {
                    return check_reg(r) ? fit_w(ctx, st.regs[r], 32) : ctx.make_const(0, 32);
                };
                auto get_r64 = [&](uint32_t r) -> BVNodeId {
                    return check_reg(r) ? st.regs[r] : ctx.make_const(0, 64);
                };

                switch (op) {
                    case BytecodeOp::nop: break;
                    case BytecodeOp::unreachable:
                        emit_trap(ctx.make_const(1, 1));
                        terminated = true;
                        break;
                    case BytecodeOp::iconst32:
                        set_r64(a, ctx.make_const(static_cast<uint64_t>(decode_uimm32(inst)), 64));
                        break;
                    case BytecodeOp::load_const: {
                        uint32_t idx = decode_uimm32(inst);
                        if (idx >= bc_fn.constants.size()) { out.supported = false; out.error_msg = "load_const OOB"; return out; }
                        set_r64(a, ctx.make_const(bc_fn.constants[idx], 64));
                        break;
                    }
                    case BytecodeOp::mov: set_r64(a, get_r64(b)); break;
                    case BytecodeOp::mov_imm:
                        set_r64(a, ctx.make_const(static_cast<uint64_t>(static_cast<int64_t>(decode_imm32(inst))), 64));
                        break;
                    case BytecodeOp::sext64: set_r64(a, ctx.make_sext(get_r32(b), 32)); break;
                    case BytecodeOp::zext64:
                    case BytecodeOp::trunc32: set_r32(a, get_r32(b)); break;
                    case BytecodeOp::trunc8:  set_r64(a, ctx.make_zext(ctx.make_extract(get_r64(b), 7, 0), 56)); break;
                    case BytecodeOp::trunc16: set_r64(a, ctx.make_zext(ctx.make_extract(get_r64(b), 15, 0), 48)); break;
                    case BytecodeOp::sext8:   set_r32(a, ctx.make_sext(ctx.make_extract(get_r64(b), 7, 0), 24)); break;
                    case BytecodeOp::sext16:  set_r32(a, ctx.make_sext(ctx.make_extract(get_r64(b), 15, 0), 16)); break;
                    case BytecodeOp::bitcast_i64_f64:
                    case BytecodeOp::bitcast_f64_i64: set_r64(a, get_r64(b)); break;
                    case BytecodeOp::fptosi32:     set_r32(a, ctx.make_unary(BVOp::FpToSi, get_r64(b), 32)); break;
                    case BytecodeOp::fptosi64:     set_r64(a, ctx.make_unary(BVOp::FpToSi, get_r64(b), 64)); break;
                    case BytecodeOp::fptosi32_f32: set_r32(a, ctx.make_unary(BVOp::FpToSi, get_r32(b), 32)); break;
                    case BytecodeOp::fptosi64_f32: set_r64(a, ctx.make_unary(BVOp::FpToSi, get_r32(b), 64)); break;
                    case BytecodeOp::sitofp_f64:     set_r64(a, ctx.make_unary(BVOp::SiToFp, get_r32(b), 64)); break;
                    case BytecodeOp::sitofp_f32:     set_r32(a, ctx.make_unary(BVOp::SiToFp, get_r32(b), 32)); break;
                    case BytecodeOp::sitofp_f64_i64: set_r64(a, ctx.make_unary(BVOp::SiToFp, get_r64(b), 64)); break;
                    case BytecodeOp::sitofp_f32_i64: set_r32(a, ctx.make_unary(BVOp::SiToFp, get_r64(b), 32)); break;
                    case BytecodeOp::fptrunc_f32:    set_r32(a, ctx.make_unary(BVOp::FpTrunc, get_r64(b), 32)); break;
                    case BytecodeOp::fpext_f64:      set_r64(a, ctx.make_unary(BVOp::FpExt, get_r32(b), 64)); break;

                    case BytecodeOp::add_i32: set_r32(a, ctx.make_binary(BVOp::Add, get_r32(b), get_r32(c), 32)); break;
                    case BytecodeOp::add_i64: set_r64(a, ctx.make_binary(BVOp::Add, get_r64(b), get_r64(c), 64)); break;
                    case BytecodeOp::sub_i32: set_r32(a, ctx.make_binary(BVOp::Sub, get_r32(b), get_r32(c), 32)); break;
                    case BytecodeOp::sub_i64: set_r64(a, ctx.make_binary(BVOp::Sub, get_r64(b), get_r64(c), 64)); break;
                    case BytecodeOp::mul_i32: set_r32(a, ctx.make_binary(BVOp::Mul, get_r32(b), get_r32(c), 32)); break;
                    case BytecodeOp::mul_i64: set_r64(a, ctx.make_binary(BVOp::Mul, get_r64(b), get_r64(c), 64)); break;
                    case BytecodeOp::neg_i32: set_r32(a, ctx.make_unary(BVOp::Neg, get_r32(b), 32)); break;
                    case BytecodeOp::neg_i64: set_r64(a, ctx.make_unary(BVOp::Neg, get_r64(b), 64)); break;
                    case BytecodeOp::add_imm_i32:
                        set_r32(a, ctx.make_binary(BVOp::Add, get_r32(b), ctx.make_const(static_cast<uint32_t>(decode_imm24(inst)), 32), 32));
                        break;
                    case BytecodeOp::add_imm_i64:
                        set_r64(a, ctx.make_binary(BVOp::Add, get_r64(b), ctx.make_const(static_cast<uint64_t>(static_cast<int64_t>(decode_imm24(inst))), 64), 64));
                        break;
                    case BytecodeOp::index_addr: {
                        BVNodeId off = (d == 1) ? get_r64(c) : ctx.make_binary(BVOp::Mul, get_r64(c), ctx.make_const(d, 64), 64);
                        set_r64(a, ctx.make_binary(BVOp::Add, get_r64(b), off, 64));
                        break;
                    }

                    case BytecodeOp::sdiv_i32: case BytecodeOp::sdiv_i64:
                    case BytecodeOp::udiv_i32: case BytecodeOp::udiv_i64:
                    case BytecodeOp::smod_i32: case BytecodeOp::smod_i64:
                    case BytecodeOp::umod_i32: case BytecodeOp::umod_i64: {
                        bool is64 = (op == BytecodeOp::sdiv_i64 || op == BytecodeOp::udiv_i64 ||
                                     op == BytecodeOp::smod_i64 || op == BytecodeOp::umod_i64);
                        bool is_s = (op == BytecodeOp::sdiv_i32 || op == BytecodeOp::sdiv_i64 ||
                                     op == BytecodeOp::smod_i32 || op == BytecodeOp::smod_i64);
                        bool is_m = (op == BytecodeOp::smod_i32 || op == BytecodeOp::smod_i64 ||
                                     op == BytecodeOp::umod_i32 || op == BytecodeOp::umod_i64);
                        uint32_t w = is64 ? 64u : 32u;
                        BVNodeId x = is64 ? get_r64(b) : get_r32(b);
                        BVNodeId y = is64 ? get_r64(c) : get_r32(c);
                        emit_trap(ctx.make_binary(BVOp::Eq, y, ctx.make_const(0, w), 1));
                        BVOp dop = is_s ? (is_m ? BVOp::SRem : BVOp::SDiv) : (is_m ? BVOp::URem : BVOp::UDiv);
                        BVNodeId r = ctx.make_binary(dop, x, y, w);
                        if (is_s) {
                            uint64_t smin = is64 ? 0x8000000000000000ULL : 0x80000000ULL;
                            uint64_t neg1 = is64 ? ~0ULL : 0xFFFFFFFFULL;
                            BVNodeId ovf = ctx.make_binary(BVOp::And,
                                ctx.make_binary(BVOp::Eq, x, ctx.make_const(smin, w), 1),
                                ctx.make_binary(BVOp::Eq, y, ctx.make_const(neg1, w), 1), 1);
                            r = ctx.make_ite(ovf, ctx.make_const(is_m ? 0ULL : smin, w), r);
                        }
                        if (is64) set_r64(a, r); else set_r32(a, r);
                        break;
                    }

                    case BytecodeOp::add_f32: set_r32(a, ctx.make_binary(BVOp::FAdd, get_r32(b), get_r32(c), 32)); break;
                    case BytecodeOp::add_f64: set_r64(a, ctx.make_binary(BVOp::FAdd, get_r64(b), get_r64(c), 64)); break;
                    case BytecodeOp::sub_f32: set_r32(a, ctx.make_binary(BVOp::FSub, get_r32(b), get_r32(c), 32)); break;
                    case BytecodeOp::sub_f64: set_r64(a, ctx.make_binary(BVOp::FSub, get_r64(b), get_r64(c), 64)); break;
                    case BytecodeOp::mul_f32: set_r32(a, ctx.make_binary(BVOp::FMul, get_r32(b), get_r32(c), 32)); break;
                    case BytecodeOp::mul_f64: set_r64(a, ctx.make_binary(BVOp::FMul, get_r64(b), get_r64(c), 64)); break;
                    case BytecodeOp::fdiv_f32: set_r32(a, ctx.make_binary(BVOp::FDiv, get_r32(b), get_r32(c), 32)); break;
                    case BytecodeOp::fdiv_f64: set_r64(a, ctx.make_binary(BVOp::FDiv, get_r64(b), get_r64(c), 64)); break;
                    case BytecodeOp::neg_f32:  set_r32(a, ctx.make_unary(BVOp::FNeg, get_r32(b), 32)); break;
                    case BytecodeOp::neg_f64:  set_r64(a, ctx.make_unary(BVOp::FNeg, get_r64(b), 64)); break;
                    case BytecodeOp::sqrt_f32: set_r32(a, ctx.make_unary(BVOp::FSqrt, get_r32(b), 32)); break;
                    case BytecodeOp::sqrt_f64: set_r64(a, ctx.make_unary(BVOp::FSqrt, get_r64(b), 64)); break;
                    case BytecodeOp::fabs_f32: set_r32(a, ctx.make_unary(BVOp::FAbs, get_r32(b), 32)); break;
                    case BytecodeOp::fabs_f64: set_r64(a, ctx.make_unary(BVOp::FAbs, get_r64(b), 64)); break;
                    case BytecodeOp::floor_f32: set_r32(a, ctx.make_unary(BVOp::FFloor, get_r32(b), 32)); break;
                    case BytecodeOp::floor_f64: set_r64(a, ctx.make_unary(BVOp::FFloor, get_r64(b), 64)); break;
                    case BytecodeOp::ceil_f32:  set_r32(a, ctx.make_unary(BVOp::FCeil, get_r32(b), 32)); break;
                    case BytecodeOp::ceil_f64:  set_r64(a, ctx.make_unary(BVOp::FCeil, get_r64(b), 64)); break;
                    case BytecodeOp::round_f32: set_r32(a, ctx.make_unary(BVOp::FRound, get_r32(b), 32)); break;
                    case BytecodeOp::round_f64: set_r64(a, ctx.make_unary(BVOp::FRound, get_r64(b), 64)); break;
                    case BytecodeOp::fmin_f32:  set_r32(a, ctx.make_binary(BVOp::FMin, get_r32(b), get_r32(c), 32)); break;
                    case BytecodeOp::fmin_f64:  set_r64(a, ctx.make_binary(BVOp::FMin, get_r64(b), get_r64(c), 64)); break;
                    case BytecodeOp::fmax_f32:  set_r32(a, ctx.make_binary(BVOp::FMax, get_r32(b), get_r32(c), 32)); break;
                    case BytecodeOp::fmax_f64:  set_r64(a, ctx.make_binary(BVOp::FMax, get_r64(b), get_r64(c), 64)); break;

                    case BytecodeOp::sadd_overflow_i32: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::SAddOvf, get_r32(b), get_r32(c), 1), 63)); break;
                    case BytecodeOp::sadd_overflow_i64: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::SAddOvf, get_r64(b), get_r64(c), 1), 63)); break;
                    case BytecodeOp::ssub_overflow_i32: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::SSubOvf, get_r32(b), get_r32(c), 1), 63)); break;
                    case BytecodeOp::ssub_overflow_i64: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::SSubOvf, get_r64(b), get_r64(c), 1), 63)); break;
                    case BytecodeOp::smul_overflow_i32: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::SMulOvf, get_r32(b), get_r32(c), 1), 63)); break;
                    case BytecodeOp::smul_overflow_i64: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::SMulOvf, get_r64(b), get_r64(c), 1), 63)); break;
                    case BytecodeOp::uadd_overflow_i32: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::UAddOvf, get_r32(b), get_r32(c), 1), 63)); break;
                    case BytecodeOp::uadd_overflow_i64: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::UAddOvf, get_r64(b), get_r64(c), 1), 63)); break;
                    case BytecodeOp::usub_overflow_i32: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::USubOvf, get_r32(b), get_r32(c), 1), 63)); break;
                    case BytecodeOp::usub_overflow_i64: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::USubOvf, get_r64(b), get_r64(c), 1), 63)); break;
                    case BytecodeOp::umul_overflow_i32: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::UMulOvf, get_r32(b), get_r32(c), 1), 63)); break;
                    case BytecodeOp::umul_overflow_i64: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::UMulOvf, get_r64(b), get_r64(c), 1), 63)); break;

                    case BytecodeOp::and_i32: set_r32(a, ctx.make_binary(BVOp::And, get_r32(b), get_r32(c), 32)); break;
                    case BytecodeOp::and_i64: set_r64(a, ctx.make_binary(BVOp::And, get_r64(b), get_r64(c), 64)); break;
                    case BytecodeOp::or_i32:  set_r32(a, ctx.make_binary(BVOp::Or,  get_r32(b), get_r32(c), 32)); break;
                    case BytecodeOp::or_i64:  set_r64(a, ctx.make_binary(BVOp::Or,  get_r64(b), get_r64(c), 64)); break;
                    case BytecodeOp::xor_i32: set_r32(a, ctx.make_binary(BVOp::Xor, get_r32(b), get_r32(c), 32)); break;
                    case BytecodeOp::xor_i64: set_r64(a, ctx.make_binary(BVOp::Xor, get_r64(b), get_r64(c), 64)); break;
                    case BytecodeOp::shl_i32: set_r32(a, ctx.make_binary(BVOp::Shl, get_r32(b), get_r32(c), 32)); break;
                    case BytecodeOp::shl_i64: set_r64(a, ctx.make_binary(BVOp::Shl, get_r64(b), get_r64(c), 64)); break;
                    case BytecodeOp::lshr_i32: set_r32(a, ctx.make_binary(BVOp::LShr, get_r32(b), get_r32(c), 32)); break;
                    case BytecodeOp::lshr_i64: set_r64(a, ctx.make_binary(BVOp::LShr, get_r64(b), get_r64(c), 64)); break;
                    case BytecodeOp::ashr_i32: set_r32(a, ctx.make_binary(BVOp::AShr, get_r32(b), get_r32(c), 32)); break;
                    case BytecodeOp::ashr_i64: set_r64(a, ctx.make_binary(BVOp::AShr, get_r64(b), get_r64(c), 64)); break;
                    case BytecodeOp::not_i32:  set_r32(a, ctx.make_unary(BVOp::Not, get_r32(b), 32)); break;
                    case BytecodeOp::not_i64:  set_r64(a, ctx.make_unary(BVOp::Not, get_r64(b), 64)); break;
                    case BytecodeOp::clz_i32:  set_r32(a, ctx.make_unary(BVOp::Clz, get_r32(b), 32)); break;
                    case BytecodeOp::clz_i64:  set_r64(a, ctx.make_unary(BVOp::Clz, get_r64(b), 64)); break;
                    case BytecodeOp::ctz_i32:  set_r32(a, ctx.make_unary(BVOp::Ctz, get_r32(b), 32)); break;
                    case BytecodeOp::ctz_i64:  set_r64(a, ctx.make_unary(BVOp::Ctz, get_r64(b), 64)); break;
                    case BytecodeOp::popcnt_i32: set_r32(a, ctx.make_unary(BVOp::Popcnt, get_r32(b), 32)); break;
                    case BytecodeOp::popcnt_i64: set_r64(a, ctx.make_unary(BVOp::Popcnt, get_r64(b), 64)); break;

                    case BytecodeOp::eq_i32:  set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::Eq,  get_r32(b), get_r32(c), 1), 63)); break;
                    case BytecodeOp::eq_i64:  set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::Eq,  get_r64(b), get_r64(c), 1), 63)); break;
                    case BytecodeOp::ne_i32:  set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::Ne,  get_r32(b), get_r32(c), 1), 63)); break;
                    case BytecodeOp::ne_i64:  set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::Ne,  get_r64(b), get_r64(c), 1), 63)); break;
                    case BytecodeOp::slt_i32: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::Slt, get_r32(b), get_r32(c), 1), 63)); break;
                    case BytecodeOp::slt_i64: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::Slt, get_r64(b), get_r64(c), 1), 63)); break;
                    case BytecodeOp::ult_i32: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::Ult, get_r32(b), get_r32(c), 1), 63)); break;
                    case BytecodeOp::ult_i64: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::Ult, get_r64(b), get_r64(c), 1), 63)); break;
                    case BytecodeOp::sle_i32: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::Sle, get_r32(b), get_r32(c), 1), 63)); break;
                    case BytecodeOp::sle_i64: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::Sle, get_r64(b), get_r64(c), 1), 63)); break;
                    case BytecodeOp::ule_i32: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::Ule, get_r32(b), get_r32(c), 1), 63)); break;
                    case BytecodeOp::ule_i64: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::Ule, get_r64(b), get_r64(c), 1), 63)); break;
                    case BytecodeOp::sgt_i32: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::Sgt, get_r32(b), get_r32(c), 1), 63)); break;
                    case BytecodeOp::sgt_i64: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::Sgt, get_r64(b), get_r64(c), 1), 63)); break;
                    case BytecodeOp::ugt_i32: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::Ugt, get_r32(b), get_r32(c), 1), 63)); break;
                    case BytecodeOp::ugt_i64: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::Ugt, get_r64(b), get_r64(c), 1), 63)); break;
                    case BytecodeOp::sge_i32: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::Sge, get_r32(b), get_r32(c), 1), 63)); break;
                    case BytecodeOp::sge_i64: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::Sge, get_r64(b), get_r64(c), 1), 63)); break;
                    case BytecodeOp::uge_i32: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::Uge, get_r32(b), get_r32(c), 1), 63)); break;
                    case BytecodeOp::uge_i64: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::Uge, get_r64(b), get_r64(c), 1), 63)); break;
                    case BytecodeOp::eq_f32: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::FEq, get_r32(b), get_r32(c), 1), 63)); break;
                    case BytecodeOp::eq_f64: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::FEq, get_r64(b), get_r64(c), 1), 63)); break;
                    case BytecodeOp::ne_f32: set_r64(a, ctx.make_zext(ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::FEq, get_r32(b), get_r32(c), 1), 1), 63)); break;
                    case BytecodeOp::ne_f64: set_r64(a, ctx.make_zext(ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::FEq, get_r64(b), get_r64(c), 1), 1), 63)); break;
                    case BytecodeOp::lt_f32: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::FLt, get_r32(b), get_r32(c), 1), 63)); break;
                    case BytecodeOp::lt_f64: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::FLt, get_r64(b), get_r64(c), 1), 63)); break;
                    case BytecodeOp::le_f32: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::FLe, get_r32(b), get_r32(c), 1), 63)); break;
                    case BytecodeOp::le_f64: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::FLe, get_r64(b), get_r64(c), 1), 63)); break;
                    case BytecodeOp::gt_f32: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::FLt, get_r32(c), get_r32(b), 1), 63)); break;
                    case BytecodeOp::gt_f64: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::FLt, get_r64(c), get_r64(b), 1), 63)); break;
                    case BytecodeOp::ge_f32: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::FLe, get_r32(c), get_r32(b), 1), 63)); break;
                    case BytecodeOp::ge_f64: set_r64(a, ctx.make_zext(ctx.make_binary(BVOp::FLe, get_r64(c), get_r64(b), 1), 63)); break;

                    case BytecodeOp::select: {
                        BVNodeId cond_nz = ctx.make_binary(BVOp::Ne, get_r64(b), ctx.make_const(0, 64), 1);
                        if (d == 0u) {
                            set_r64(a, ctx.make_ite(cond_nz, get_r64(c), get_r64(a)));
                        } else if (d == 1u) {
                            if (!check_reg(a) || !check_reg(c) ||
                                a >= bc_fn.register_types.size() || c >= bc_fn.register_types.size() ||
                                !bc_fn.register_types[a].is_vector() ||
                                bc_fn.register_types[a] != bc_fn.register_types[c] ||
                                st.vec_regs[a].size() != st.vec_regs[c].size()) {
                                out.supported = false;
                                out.error_msg = "Invalid vector select operand register or type mismatch in bytecode";
                                return out;
                            }
                            set_r64(a, ctx.make_ite(cond_nz, get_r64(c), get_r64(a)));
                            for (size_t li = 0; li < st.vec_regs[a].size(); ++li) {
                                st.vec_regs[a][li] = ctx.make_ite(cond_nz, st.vec_regs[c][li], st.vec_regs[a][li]);
                            }
                        } else {
                            out.supported = false;
                            out.error_msg = "Unsupported BytecodeOp::select flag d=" + std::to_string(d);
                            return out;
                        }
                        break;
                    }

                    case BytecodeOp::load8: case BytecodeOp::load16:
                    case BytecodeOp::load32: case BytecodeOp::load64: {
                        uint32_t nb = (op == BytecodeOp::load8) ? 1u : (op == BytecodeOp::load16) ? 2u : (op == BytecodeOp::load32) ? 4u : 8u;
                        BVNodeId addr = ctx.make_binary(BVOp::Add, get_r64(b),
                            ctx.make_const(static_cast<uint64_t>(static_cast<int64_t>(decode_imm24(inst))), 64), 64);
                        set_r64(a, fit_w(ctx, read_memory_bv(ctx, init_mem, out.stores, addr, nb), 64, false));
                        break;
                    }
                    case BytecodeOp::store8: case BytecodeOp::store16:
                    case BytecodeOp::store32: case BytecodeOp::store64: {
                        uint32_t nb = (op == BytecodeOp::store8) ? 1u : (op == BytecodeOp::store16) ? 2u : (op == BytecodeOp::store32) ? 4u : 8u;
                        BVNodeId addr = ctx.make_binary(BVOp::Add, get_r64(b),
                            ctx.make_const(static_cast<uint64_t>(static_cast<int64_t>(decode_imm24(inst))), 64), 64);
                        out.stores.push_back({cur_cond, addr, nb, fit_w(ctx, get_r64(a), nb * 8, false),
                                              is_bc_local_alloca_store(addr, nb), false});
                        break;
                    }
                    case BytecodeOp::load8_indexed: case BytecodeOp::load16_indexed:
                    case BytecodeOp::load32_indexed: case BytecodeOp::load64_indexed: {
                        uint32_t nb = (op == BytecodeOp::load8_indexed) ? 1u : (op == BytecodeOp::load16_indexed) ? 2u
                                    : (op == BytecodeOp::load32_indexed) ? 4u : 8u;
                        BVNodeId off = (d == 1) ? get_r64(c) : ctx.make_binary(BVOp::Mul, get_r64(c), ctx.make_const(d, 64), 64);
                        BVNodeId addr = ctx.make_binary(BVOp::Add, get_r64(b), off, 64);
                        set_r64(a, fit_w(ctx, read_memory_bv(ctx, init_mem, out.stores, addr, nb), 64, false));
                        break;
                    }
                    case BytecodeOp::store8_indexed: case BytecodeOp::store16_indexed:
                    case BytecodeOp::store32_indexed: case BytecodeOp::store64_indexed: {
                        uint32_t nb = (op == BytecodeOp::store8_indexed) ? 1u : (op == BytecodeOp::store16_indexed) ? 2u
                                    : (op == BytecodeOp::store32_indexed) ? 4u : 8u;
                        BVNodeId off = (d == 1) ? get_r64(c) : ctx.make_binary(BVOp::Mul, get_r64(c), ctx.make_const(d, 64), 64);
                        BVNodeId addr = ctx.make_binary(BVOp::Add, get_r64(b), off, 64);
                        out.stores.push_back({cur_cond, addr, nb, fit_w(ctx, get_r64(a), nb * 8, false),
                                              is_bc_local_alloca_store(addr, nb), false});
                        break;
                    }
                    case BytecodeOp::alloca_: {
                        // Every dynamic execution allocates a fresh 16-byte-aligned slot
                        // (matching MIR symbolic execution & FastInterpreter stack bump).
                        uint64_t addr = next_alloca_addr;
                        uint64_t sz = bc_fn.code[pc + 1] > 0 ? bc_fn.code[pc + 1] : 16ULL;
                        next_alloca_addr += (sz + 15ULL) & ~15ULL;
                        has_alloca = true;
                        set_r64(a, ctx.make_const(addr, 64));
                        break;
                    }

                    case BytecodeOp::jump:
                        route_pc(ri, level, cur_cond, static_cast<size_t>(bytecode_branch_target(inst, pc)), st);
                        terminated = true;
                        break;
                    case BytecodeOp::jump_if:
                    case BytecodeOp::jump_if_not: {
                        BVNodeId cond_nz = ctx.make_binary(BVOp::Ne, get_r64(a), ctx.make_const(0, 64), 1);
                        BVNodeId taken = (op == BytecodeOp::jump_if) ? cond_nz : ctx.make_unary(BVOp::Not, cond_nz, 1);
                        route_pc(ri, level, ctx.make_binary(BVOp::And, cur_cond, taken, 1),
                                 static_cast<size_t>(bytecode_branch_target(inst, pc)), st);
                        cur_cond = ctx.make_binary(BVOp::And, cur_cond, ctx.make_unary(BVOp::Not, taken, 1), 1);
                        break;
                    }
                    case BytecodeOp::br_eq_i32: case BytecodeOp::br_ne_i32:
                    case BytecodeOp::br_slt_i32: case BytecodeOp::br_sle_i32:
                    case BytecodeOp::br_ult_i32: case BytecodeOp::br_ule_i32:
                    case BytecodeOp::br_eq_i64: case BytecodeOp::br_ne_i64:
                    case BytecodeOp::br_slt_i64: case BytecodeOp::br_sle_i64:
                    case BytecodeOp::br_ult_i64: case BytecodeOp::br_ule_i64:
                    case BytecodeOp::br_eq_f32: case BytecodeOp::br_ne_f32:
                    case BytecodeOp::br_lt_f32: case BytecodeOp::br_le_f32:
                    case BytecodeOp::br_not_lt_f32: case BytecodeOp::br_not_le_f32:
                    case BytecodeOp::br_eq_f64: case BytecodeOp::br_ne_f64:
                    case BytecodeOp::br_lt_f64: case BytecodeOp::br_le_f64:
                    case BytecodeOp::br_not_lt_f64: case BytecodeOp::br_not_le_f64: {
                        BVNodeId taken = 0;
                        switch (op) {
                            case BytecodeOp::br_eq_i32:  taken = ctx.make_binary(BVOp::Eq,  get_r32(a), get_r32(b), 1); break;
                            case BytecodeOp::br_ne_i32:  taken = ctx.make_binary(BVOp::Ne,  get_r32(a), get_r32(b), 1); break;
                            case BytecodeOp::br_slt_i32: taken = ctx.make_binary(BVOp::Slt, get_r32(a), get_r32(b), 1); break;
                            case BytecodeOp::br_sle_i32: taken = ctx.make_binary(BVOp::Sle, get_r32(a), get_r32(b), 1); break;
                            case BytecodeOp::br_ult_i32: taken = ctx.make_binary(BVOp::Ult, get_r32(a), get_r32(b), 1); break;
                            case BytecodeOp::br_ule_i32: taken = ctx.make_binary(BVOp::Ule, get_r32(a), get_r32(b), 1); break;
                            case BytecodeOp::br_eq_i64:  taken = ctx.make_binary(BVOp::Eq,  get_r64(a), get_r64(b), 1); break;
                            case BytecodeOp::br_ne_i64:  taken = ctx.make_binary(BVOp::Ne,  get_r64(a), get_r64(b), 1); break;
                            case BytecodeOp::br_slt_i64: taken = ctx.make_binary(BVOp::Slt, get_r64(a), get_r64(b), 1); break;
                            case BytecodeOp::br_sle_i64: taken = ctx.make_binary(BVOp::Sle, get_r64(a), get_r64(b), 1); break;
                            case BytecodeOp::br_ult_i64: taken = ctx.make_binary(BVOp::Ult, get_r64(a), get_r64(b), 1); break;
                            case BytecodeOp::br_ule_i64: taken = ctx.make_binary(BVOp::Ule, get_r64(a), get_r64(b), 1); break;
                            case BytecodeOp::br_eq_f32:  taken = ctx.make_binary(BVOp::FEq, get_r32(a), get_r32(b), 1); break;
                            case BytecodeOp::br_ne_f32:  taken = ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::FEq, get_r32(a), get_r32(b), 1), 1); break;
                            case BytecodeOp::br_lt_f32:  taken = ctx.make_binary(BVOp::FLt, get_r32(a), get_r32(b), 1); break;
                            case BytecodeOp::br_le_f32:  taken = ctx.make_binary(BVOp::FLe, get_r32(a), get_r32(b), 1); break;
                            case BytecodeOp::br_not_lt_f32: taken = ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::FLt, get_r32(a), get_r32(b), 1), 1); break;
                            case BytecodeOp::br_not_le_f32: taken = ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::FLe, get_r32(a), get_r32(b), 1), 1); break;
                            case BytecodeOp::br_eq_f64:  taken = ctx.make_binary(BVOp::FEq, get_r64(a), get_r64(b), 1); break;
                            case BytecodeOp::br_ne_f64:  taken = ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::FEq, get_r64(a), get_r64(b), 1), 1); break;
                            case BytecodeOp::br_lt_f64:  taken = ctx.make_binary(BVOp::FLt, get_r64(a), get_r64(b), 1); break;
                            case BytecodeOp::br_le_f64:  taken = ctx.make_binary(BVOp::FLe, get_r64(a), get_r64(b), 1); break;
                            case BytecodeOp::br_not_lt_f64: taken = ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::FLt, get_r64(a), get_r64(b), 1), 1); break;
                            case BytecodeOp::br_not_le_f64: taken = ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::FLe, get_r64(a), get_r64(b), 1), 1); break;
                            default: break;
                        }
                        route_pc(ri, level, ctx.make_binary(BVOp::And, cur_cond, taken, 1),
                                 static_cast<size_t>(bytecode_branch_target(inst, pc)), st);
                        cur_cond = ctx.make_binary(BVOp::And, cur_cond, ctx.make_unary(BVOp::Not, taken, 1), 1);
                        break;
                    }
                    case BytecodeOp::switch_: {
                        const SwitchTable& tbl = bc_fn.switch_tables[decode_uimm32(inst)];
                        // FastInterpreter uses binary search (`std::lower_bound`), which
                        // requires strictly sorted case keys. Flag unsorted tables as ABI error.
                        bool sorted = true;
                        for (size_t si = 1; si < tbl.cases.size(); ++si) {
                            if (tbl.cases[si].first <= tbl.cases[si - 1].first) { sorted = false; break; }
                        }
                        if (!sorted) {
                            out.abi_error = ctx.make_binary(BVOp::Or, out.abi_error, cur_cond, 1);
                            out.completed = ctx.make_binary(BVOp::Or, out.completed, cur_cond, 1);
                            terminated = true;
                            break;
                        }
                        BVNodeId val = tbl.is_i32 ? ctx.make_sext(get_r32(a), 32) : get_r64(a);
                        BVNodeId rem = cur_cond;
                        for (const auto& [cv, tgt] : tbl.cases) {
                            BVNodeId hit = ctx.make_binary(BVOp::Eq, val, ctx.make_const(static_cast<uint64_t>(cv), 64), 1);
                            route_pc(ri, level, ctx.make_binary(BVOp::And, rem, hit, 1), static_cast<size_t>(tgt), st);
                            rem = ctx.make_binary(BVOp::And, rem, ctx.make_unary(BVOp::Not, hit, 1), 1);
                        }
                        route_pc(ri, level, rem, static_cast<size_t>(tbl.default_offset), st);
                        terminated = true;
                        break;
                    }
                    case BytecodeOp::ret:
                    case BytecodeOp::ret_void: {
                        const bool is_void_fn = mir_fn.return_type().is_void();
                        if ((op == BytecodeOp::ret_void && !is_void_fn) ||
                            (op == BytecodeOp::ret && is_void_fn)) {
                            out.abi_error = ctx.make_binary(BVOp::Or, out.abi_error, cur_cond, 1);
                            out.completed = ctx.make_binary(BVOp::Or, out.completed, cur_cond, 1);
                            terminated = true;
                            break;
                        }
                        bool first_ret = (ctx.nodes()[out.returned].op == BVOp::Const && ctx.nodes()[out.returned].imm == 0);
                        out.returned = ctx.make_binary(BVOp::Or, out.returned, cur_cond, 1);
                        out.completed = ctx.make_binary(BVOp::Or, out.completed, cur_cond, 1);
                        if (op == BytecodeOp::ret && !is_void_fn) {
                            if (ret_ty.is_vector()) {
                                if (!check_reg(a) || a >= bc_fn.register_types.size() ||
                                    bc_fn.register_types[a] != ret_ty ||
                                    st.vec_regs[a].size() != ret_ty.vector_lanes()) {
                                    out.abi_error = ctx.make_binary(BVOp::Or, out.abi_error, cur_cond, 1);
                                } else {
                                    for (size_t li = 0; li < out.ret_vec.size(); ++li) {
                                        out.ret_vec[li] = first_ret ? st.vec_regs[a][li]
                                                                    : ctx.make_ite(cur_cond, st.vec_regs[a][li], out.ret_vec[li]);
                                    }
                                }
                            } else {
                                BVNodeId rv = fit_w(ctx, get_r64(a), ret_w, false);
                                out.ret_val = first_ret ? rv : ctx.make_ite(cur_cond, rv, out.ret_val);
                            }
                        }
                        terminated = true;
                        break;
                    }
                    default: {
                        BcVecCallbacks vcb{ctx, bc_fn, init_mem, st.regs, st.vec_regs, out.stores, cur_cond,
                                           is_bc_local_alloca_store, &out.error_msg};
                        BcVecStatus vs = try_exec_bytecode_vec(pc, vcb);
                        if (vs == BcVecStatus::Handled) break;
                        out.supported = false;
                        if (out.error_msg.empty()) {
                            out.error_msg = "Unsupported BytecodeOp in MIR == Bytecode verifier: " +
                                            std::string(bytecode_op_name(op));
                        }
                        return out;
                    }
                }
                if (!out.supported) return out;
                if (terminated) break;
            }
            if (!terminated && !blk.pcs.empty()) {
                size_t last_pc = blk.pcs.back();
                route_pc(ri, level, cur_cond, last_pc + bytecode_inst_words(decode_op(bc_fn.code[last_pc])), st);
            }
            if (!out.supported) return out;
        }
    }
    return out;
}

struct BuiltBytecodeQuery {
    explicit BuiltBytecodeQuery(bool raw_no_rewrite = false) : ctx(raw_no_rewrite) {}
    BVContext ctx;
    SymExecOutput out_mir;
    BcExecResult out_bc;
    BVNodeId trap_diff = 0, ret_diff = 0, mem_diff = 0, core_mismatch = 0, mismatch = 0;
    std::vector<BVNodeId> mem_byte_vcs;
    EquivStatus early_status = EquivStatus::ProvenEquivalent;
    std::string early_diag;
};

BuiltBytecodeQuery build_bytecode_query(
    const Function& mir_fn, const BytecodeFunction& bc_fn,
    const EquivOptions& opts, bool raw_no_rewrite) {

    BuiltBytecodeQuery q(raw_no_rewrite);
    std::vector<BVNodeId> param_vars(mir_fn.param_count(), 0);
    std::vector<std::vector<BVNodeId>> param_vec_vars(mir_fn.param_count());
    for (size_t i = 0; i < mir_fn.param_count(); ++i) {
        Type pt = mir_fn.param_type(i);
        if (pt.is_vector()) {
            uint32_t ew = type_bv_width(pt.element_type());
            if (ew == 0 || pt.vector_lanes() == 0) {
                q.early_status = EquivStatus::Unsupported;
                q.early_diag = "Unsupported vector parameter element in MIR == Bytecode verifier";
                return q;
            }
            bool is_f = pt.element_type().is_float();
            param_vec_vars[i].reserve(pt.vector_lanes());
            for (uint32_t li = 0; li < pt.vector_lanes(); ++li) {
                param_vec_vars[i].push_back(q.ctx.make_var("arg" + std::to_string(i) + "_l" + std::to_string(li), ew, is_f));
            }
            continue;
        }
        uint32_t w = type_bv_width(pt);
        if (w == 0) {
            q.early_status = EquivStatus::Unsupported;
            q.early_diag = "Unsupported parameter type in MIR == Bytecode verifier";
            return q;
        }
        param_vars[i] = q.ctx.make_var("arg" + std::to_string(i), w, pt.is_float());
    }
    const Type ret_ty = mir_fn.return_type();
    if (!ret_ty.is_void() && !ret_ty.is_vector() && type_bv_width(ret_ty) == 0) {
        q.early_status = EquivStatus::Unsupported;
        q.early_diag = "Unsupported return type in MIR == Bytecode verifier";
        return q;
    }

    // Validate BytecodeFunction signature & frame ABI metadata against MIR.
    if (bc_fn.return_type != mir_fn.return_type() ||
        bc_fn.num_params != mir_fn.param_count() ||
        bc_fn.param_types.size() != mir_fn.param_count() ||
        bc_fn.num_registers < mir_fn.param_count() ||
        bc_fn.register_types.size() != bc_fn.num_registers) {
        q.early_status = EquivStatus::Counterexample;
        q.early_diag = "BytecodeFunction ABI signature/register metadata mismatch vs MIR";
        return q;
    }
    for (size_t i = 0; i < mir_fn.param_count(); ++i) {
        if (bc_fn.param_types[i] != mir_fn.param_type(i) ||
            bc_fn.register_types[i] != mir_fn.param_type(i)) {
            q.early_status = EquivStatus::Counterexample;
            q.early_diag = "BytecodeFunction parameter/register type mismatch at index " + std::to_string(i);
            return q;
        }
    }

    InitMemEnv init_mem;
    SymExecRegionConfig rcfg;
    rcfg.forbid_solver_rewrites = true;
    rcfg.param_vec_vars = param_vec_vars;
    q.out_mir = symbolically_execute_mir_region(q.ctx, mir_fn, param_vars, init_mem, opts, rcfg);
    if (!q.out_mir.supported || q.out_mir.has_type_error || !q.out_mir.guard_exits.empty()) {
        q.early_status = EquivStatus::Unsupported;
        q.early_diag = !q.out_mir.guard_exits.empty() ? "MIR guards unsupported in certified bytecode TV" : q.out_mir.error_msg;
        return q;
    }
    q.out_bc = symbolically_execute_bytecode(q.ctx, mir_fn, bc_fn, param_vars, param_vec_vars, init_mem, opts);
    if (!q.out_bc.supported) {
        q.early_status = EquivStatus::Unsupported;
        q.early_diag = q.out_bc.error_msg;
        return q;
    }

    // Trap soundness: FastInterpreter may refine TRUSTED MIR sdiv/smod INT_MIN/-1
    // UB (`out_mir.sdiv_ovf_trapped == 1`) into wrapping, but untrusted bytecode
    // can never silence any other MIR trap nor introduce extra traps.
    BVNodeId bc_extra_trap = q.ctx.make_binary(BVOp::And, q.out_bc.trapped, q.ctx.make_unary(BVOp::Not, q.out_mir.trapped, 1), 1);
    BVNodeId mir_missed_trap = q.ctx.make_binary(
        BVOp::And, q.out_mir.trapped,
        q.ctx.make_binary(BVOp::And, q.ctx.make_unary(BVOp::Not, q.out_bc.trapped, 1),
                          q.ctx.make_unary(BVOp::Not, q.out_mir.sdiv_ovf_trapped, 1), 1), 1);
    q.trap_diff = q.ctx.make_binary(BVOp::Or, bc_extra_trap, mir_missed_trap, 1);

    BVNodeId no_trap = q.ctx.make_binary(
        BVOp::And, q.ctx.make_unary(BVOp::Not, q.out_mir.trapped, 1),
        q.ctx.make_unary(BVOp::Not, q.out_bc.trapped, 1), 1);
    BVNodeId both_ret = q.ctx.make_binary(BVOp::And, q.out_mir.returned, q.out_bc.returned, 1);
    q.ret_diff = q.ctx.make_binary(
        BVOp::Or, q.out_bc.abi_error,
        q.ctx.make_binary(BVOp::And, no_trap, q.ctx.make_binary(BVOp::Xor, q.out_mir.returned, q.out_bc.returned, 1), 1), 1);
    if (ret_ty.is_vector()) {
        BVNodeId can_cmp = q.ctx.make_binary(BVOp::And, no_trap, both_ret, 1);
        for (size_t li = 0; li < q.out_mir.ret_vec.size() && li < q.out_bc.ret_vec.size(); ++li) {
            BVNodeId lne = q.ctx.make_binary(BVOp::Ne, q.out_mir.ret_vec[li], q.out_bc.ret_vec[li], 1);
            q.ret_diff = q.ctx.make_binary(BVOp::Or, q.ret_diff, q.ctx.make_binary(BVOp::And, can_cmp, lne, 1), 1);
        }
    } else if (!ret_ty.is_void()) {
        q.ret_diff = q.ctx.make_binary(
            BVOp::Or, q.ret_diff,
            q.ctx.make_binary(BVOp::And, q.ctx.make_binary(BVOp::And, no_trap, both_ret, 1),
                              q.ctx.make_binary(BVOp::Ne, q.out_mir.ret_val, q.out_bc.ret_val, 1), 1), 1);
    }

    q.mem_diff = q.ctx.make_const(0, 1);
    if (opts.check_memory) {
        auto addr_key = [&](BVNodeId base, uint32_t b) -> std::pair<BVNodeId, uint64_t> {
            const BVNode& n = q.ctx.nodes()[base];
            if (n.op == BVOp::Add && n.b < q.ctx.nodes().size() && q.ctx.nodes()[n.b].op == BVOp::Const) {
                return {n.a, q.ctx.nodes()[n.b].imm + b};
            }
            return {base, b};
        };
        std::vector<std::pair<BVNodeId, uint64_t>> seen_keys;
        std::vector<BVNodeId> addrs;
        for (const auto* sl : {&q.out_mir.stores, &q.out_bc.stores}) {
            for (const auto& s : *sl) {
                if (s.is_synthetic_stack_arg || s.is_local_alloca) continue;
                for (uint32_t b = 0; b < s.num_bytes; ++b) {
                    auto k = addr_key(s.addr, b);
                    if (std::find(seen_keys.begin(), seen_keys.end(), k) != seen_keys.end()) continue;
                    seen_keys.push_back(k);
                    addrs.push_back(make_byte_addr_offset(q.ctx, s.addr, static_cast<int64_t>(b)));
                }
            }
        }
        for (BVNodeId ba : addrs) {
            BVNodeId ne = q.ctx.make_binary(
                BVOp::Ne, read_byte_at(q.ctx, init_mem, q.out_mir.stores, ba),
                read_byte_at(q.ctx, init_mem, q.out_bc.stores, ba), 1);
            BVNodeId bdiff = q.ctx.make_binary(BVOp::And, no_trap, ne, 1);
            q.mem_byte_vcs.push_back(bdiff);
            q.mem_diff = q.ctx.make_binary(BVOp::Or, q.mem_diff, bdiff, 1);
        }
    }
    q.core_mismatch = q.ctx.make_binary(BVOp::Or, q.trap_diff, q.ret_diff, 1);
    q.mismatch = q.ctx.make_binary(BVOp::Or, q.core_mismatch, q.mem_diff, 1);
    return q;
}

std::string format_bytecode_cex(const Function& mir_fn, const BuiltBytecodeQuery& q, const std::vector<uint64_t>& model) {
    std::ostringstream d;
    d << "MIR != FastInterpreter Bytecode counterexample in @" << mir_fn.name()
      << " (trap_diff=" << q.ctx.eval_concrete(q.trap_diff, model)
      << ", ret_diff=" << q.ctx.eval_concrete(q.ret_diff, model)
      << ", mem_diff=" << q.ctx.eval_concrete(q.mem_diff, model);
    if (q.out_mir.ret_val != 0 && q.out_bc.ret_val != 0) {
        d << ", mir_ret=0x" << std::hex << q.ctx.eval_concrete(q.out_mir.ret_val, model)
          << ", bc_ret=0x" << q.ctx.eval_concrete(q.out_bc.ret_val, model);
    }
    d << ")";
    return d.str();
}

std::vector<certified_vc_detail::ExpectedVcItem> build_bytecode_vcs(BuiltBytecodeQuery& q) {
    std::vector<certified_vc_detail::ExpectedVcItem> vcs;
    if (q.mem_byte_vcs.size() > 8) {
        vcs.push_back({"bytecode_core_mismatch", q.core_mismatch, true});
        for (size_t i = 0; i < q.mem_byte_vcs.size(); ++i) {
            vcs.push_back({"bytecode_mem_b" + std::to_string(i), q.mem_byte_vcs[i], true});
        }
    } else {
        vcs.push_back({"bytecode_mismatch", q.mismatch, true});
    }
    const bool m_done = q.ctx.nodes()[q.out_mir.completed].op == BVOp::Const && q.ctx.nodes()[q.out_mir.completed].imm == 1;
    const bool b_done = q.ctx.nodes()[q.out_bc.completed].op == BVOp::Const && q.ctx.nodes()[q.out_bc.completed].imm == 1;
    if (!m_done || !b_done) {
        BVNodeId both = q.ctx.make_binary(BVOp::And, q.out_mir.completed, q.out_bc.completed, 1);
        vcs.push_back({"bytecode_no_truncation", q.ctx.make_unary(BVOp::Not, both, 1)});
    }
    return vcs;
}

} // namespace

CertifiedMirEquivResult verify_bytecode_equivalence_certified(
    const Function& mir_fn, const BytecodeFunction& bc_fn, const CertifiedMirEquivOptions& opts) {
    using namespace certified_vc_detail;
    BuiltBytecodeQuery q = build_bytecode_query(mir_fn, bc_fn, opts.equiv_opts, opts.raw_no_rewrite);
    if (q.early_status != EquivStatus::ProvenEquivalent) {
        CertifiedMirEquivResult out;
        out.constructed_without_rewrites = opts.raw_no_rewrite;
        out.equiv = EquivResult{q.early_status, {}, q.early_diag};
        return out;
    }
    return solve_vc_list_certified_result(
        q.ctx, build_bytecode_vcs(q),
        "MIR == FastInterpreter Bytecode certified query for @" + std::string(mir_fn.name()), opts,
        [&](const std::vector<uint64_t>& model) { return format_bytecode_cex(mir_fn, q, model); });
}

bool verify_bytecode_certificate(
    const Function& mir_fn, const BytecodeFunction& bc_fn,
    const CertifiedMirEquivResult& cert, const CertifiedMirEquivOptions& opts, std::string* err_out) {
    using namespace certified_vc_detail;
    BuiltBytecodeQuery q = build_bytecode_query(mir_fn, bc_fn, opts.equiv_opts, opts.raw_no_rewrite);
    if (q.early_status != EquivStatus::ProvenEquivalent) {
        return fail_cert(err_out, "re-derived bytecode TV query failed: " + q.early_diag);
    }
    return verify_vc_list_result_zero_sat(
        q.ctx, build_bytecode_vcs(q),
        "MIR == FastInterpreter Bytecode certified query for @" + std::string(mir_fn.name()),
        cert, opts, err_out);
}

CertifiedMirEquivResult verify_bytecode_compile_certified(
    const Function& mir_fn, const CertifiedMirEquivOptions& opts) {
    BytecodeCompiler compiler;
    auto bfn = compiler.compile(mir_fn);
    if (!bfn) {
        CertifiedMirEquivResult out;
        out.equiv = {EquivStatus::Unsupported, {}, "BytecodeCompiler::compile returned null"};
        return out;
    }
    return verify_bytecode_equivalence_certified(mir_fn, *bfn, opts);
}

} // namespace brass::verify
