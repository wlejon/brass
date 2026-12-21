#include "gpu_loop_invariant.hpp"
#include <algorithm>
#include <bit>
#include <limits>
#include <utility>

namespace brass::verify {

namespace {

BVOp invert_cmp(BVOp op) noexcept {
    switch (op) {
    case BVOp::Slt: return BVOp::Sge;
    case BVOp::Sle: return BVOp::Sgt;
    case BVOp::Sgt: return BVOp::Sle;
    case BVOp::Sge: return BVOp::Slt;
    case BVOp::Ult: return BVOp::Uge;
    case BVOp::Ule: return BVOp::Ugt;
    case BVOp::Ugt: return BVOp::Ule;
    case BVOp::Uge: return BVOp::Ult;
    default: return op;
    }
}

void compute_cfg_rpo(
    std::vector<std::vector<size_t>> succs,
    const std::vector<std::vector<size_t>>& preds,
    std::vector<size_t>& out_rpo_rank,
    std::vector<size_t>& out_rpo_order) {
    const size_t n = succs.size();
    for (size_t u = 0; u < n; ++u) {
        if (succs[u].size() <= 1) continue;
        std::vector<uint8_t> can_reach_u(n, 0);
        std::vector<size_t> q{u};
        can_reach_u[u] = 1;
        for (size_t qi = 0; qi < q.size(); ++qi) {
            for (size_t p : preds[q[qi]]) {
                if (p < n && !can_reach_u[p]) {
                    can_reach_u[p] = 1;
                    q.push_back(p);
                }
            }
        }
        std::stable_partition(succs[u].begin(), succs[u].end(),
                              [&](size_t v) { return v < n && can_reach_u[v] != 0; });
    }

    std::vector<size_t> postorder;
    postorder.reserve(n);
    std::vector<uint8_t> state(n, 0);
    for (size_t root = 0; root < n; ++root) {
        if (state[root] != 0) continue;
        std::vector<std::pair<size_t, size_t>> stk{{root, 0}};
        state[root] = 1;
        while (!stk.empty()) {
            auto& [u, si] = stk.back();
            // Visit non-looping branches first so loop body blocks receive earlier RPO ranks than exits.
            if (si < succs[u].size()) {
                size_t v = succs[u][succs[u].size() - 1 - si];
                ++si;
                if (v < n && state[v] == 0) {
                    state[v] = 1;
                    stk.push_back({v, 0});
                }
            } else {
                state[u] = 2;
                postorder.push_back(u);
                stk.pop_back();
            }
        }
    }

    out_rpo_rank.assign(n, 0);
    out_rpo_order.assign(n, 0);
    for (size_t i = 0; i < postorder.size(); ++i) {
        size_t b = postorder[postorder.size() - 1 - i];
        out_rpo_order[i] = b;
        out_rpo_rank[b] = i;
    }
}

void compute_reachable_idom(
    const std::vector<std::vector<size_t>>& preds,
    const std::vector<size_t>& rpo_rank,
    const std::vector<size_t>& rpo_order,
    size_t n,
    std::vector<size_t>& out_idom) {
    out_idom.assign(n, std::numeric_limits<size_t>::max());
    if (n == 0) return;

    std::vector<uint8_t> reach(n, 0);
    reach[0] = 1;
    // Propagate reachability from entry using forward CFG walk via BFS on RPO/adj would need succs;
    // since idom initializes only 0 and converges over predecessors already having idom != max,
    // wait: propagate idom iteratively in rpo_order from 0.
    out_idom[0] = 0;

    auto intersect = [&](size_t b1, size_t b2) -> size_t {
        size_t f1 = b1, f2 = b2;
        while (f1 != f2) {
            while (rpo_rank[f1] > rpo_rank[f2]) f1 = out_idom[f1];
            while (rpo_rank[f2] > rpo_rank[f1]) f2 = out_idom[f2];
        }
        return f1;
    };

    bool changed = true;
    while (changed) {
        changed = false;
        for (size_t b : rpo_order) {
            if (b == 0) continue;
            size_t new_idom = std::numeric_limits<size_t>::max();
            for (size_t p : preds[b]) {
                if (p < n && out_idom[p] != std::numeric_limits<size_t>::max()) {
                    new_idom = p;
                    break;
                }
            }
            if (new_idom == std::numeric_limits<size_t>::max()) continue;
            for (size_t p : preds[b]) {
                if (p < n && p != new_idom && out_idom[p] != std::numeric_limits<size_t>::max()) {
                    new_idom = intersect(p, new_idom);
                }
            }
            if (out_idom[b] != new_idom) {
                out_idom[b] = new_idom;
                changed = true;
            }
        }
    }
}

bool dominates(const std::vector<size_t>& idom, size_t dom, size_t node) noexcept {
    const size_t inv = std::numeric_limits<size_t>::max();
    if (dom >= idom.size() || node >= idom.size() || idom[node] == inv) return false;
    while (node != dom && node != 0) {
        size_t parent = idom[node];
        if (parent == inv || parent == node) break;
        node = parent;
    }
    return node == dom;
}

bool always_true_const(const BVContext& ctx, BVNodeId cond) noexcept {
    const BVNode& n = bv_node(ctx, cond);
    return n.op == BVOp::Const && n.imm == 1;
}

} // namespace

GpuCfgLoops analyze_gpu_cfg_loops(const std::vector<std::vector<size_t>>& succs) {
    GpuCfgLoops res;
    const size_t n = succs.size();
    std::vector<std::vector<size_t>> preds(n);
    for (size_t u = 0; u < n; ++u) {
        for (size_t v : succs[u]) {
            if (v < n) preds[v].push_back(u);
        }
    }

    compute_cfg_rpo(succs, preds, res.rpo_rank, res.rpo_order);
    std::vector<size_t> idom;
    compute_reachable_idom(preds, res.rpo_rank, res.rpo_order, n, idom);

    const size_t inv = std::numeric_limits<size_t>::max();
    for (size_t u = 0; u < n; ++u) {
        if (idom[u] == inv) continue;
        for (size_t h : succs[u]) {
            if (h == 0 || h >= n || !dominates(idom, h, u)) continue;
            auto& loop = res.by_header[h];
            loop.header = h;
            loop.latches.push_back(u);
            loop.blocks.insert(h);
            if (loop.blocks.insert(u).second) {
                std::vector<size_t> q{u};
                for (size_t qi = 0; qi < q.size(); ++qi) {
                    size_t cur = q[qi];
                    if (cur == h) continue;
                    for (size_t p : preds[cur]) {
                        if (p < n && idom[p] != inv && loop.blocks.insert(p).second) {
                            q.push_back(p);
                        }
                    }
                }
            }
        }
    }

    for (auto& [h, loop] : res.by_header) {
        for (size_t b : loop.blocks) {
            if (b == h) continue;
            for (size_t p : preds[b]) {
                if (p < n && idom[p] != inv && !loop.blocks.count(p)) {
                    loop.single_entry = false;
                    break;
                }
            }
            if (!loop.single_entry) break;
        }
    }
    return res;
}

GpuParsedLoopGuard match_loop_guard_bv(
    const BVContext& ctx,
    BVNodeId cond_for_body,
    BVNodeId candidate_iv) {
    GpuParsedLoopGuard res;
    if (!cond_for_body || !candidate_iv) return res;

    bool neg = false;
    BVNodeId cur = cond_for_body;
    while (cur) {
        const BVNode& cn = bv_node(ctx, cur);
        if (cn.op == BVOp::Not) {
            neg = !neg;
            cur = cn.a;
        } else if (cn.op == BVOp::ZExt && ctx.width(cn.a) == 1) {
            cur = cn.a;
        } else if (cn.op == BVOp::Ne || cn.op == BVOp::Eq) {
            BVNodeId other = 0;
            if (bv_node(ctx, cn.b).op == BVOp::Const && bv_node(ctx, cn.b).imm == 0) other = cn.a;
            else if (bv_node(ctx, cn.a).op == BVOp::Const && bv_node(ctx, cn.a).imm == 0) other = cn.b;
            if (other && (ctx.width(other) == 1 ||
                          (bv_node(ctx, other).op == BVOp::ZExt && ctx.width(bv_node(ctx, other).a) == 1))) {
                if (cn.op == BVOp::Eq) neg = !neg;
                cur = other;
                continue;
            }
            break;
        } else {
            break;
        }
    }
    const BVNode& n = bv_node(ctx, cur);
    BVOp op = neg ? invert_cmp(n.op) : n.op;

    bool iv_left = (n.a == candidate_iv);
    bool iv_right = (n.b == candidate_iv);
    if (iv_left == iv_right) return res;

    BVNodeId bound = iv_left ? n.b : n.a;
    if (ctx.width(candidate_iv) != ctx.width(bound)) return res;

    switch (op) {
    case BVOp::Slt:
    case BVOp::Sle:
        res.valid = true;
        res.dir = iv_left ? GpuLoopDir::SignedAsc : GpuLoopDir::SignedDesc;
        res.strict = (op == BVOp::Slt);
        break;
    case BVOp::Sgt:
    case BVOp::Sge:
        res.valid = true;
        res.dir = iv_left ? GpuLoopDir::SignedDesc : GpuLoopDir::SignedAsc;
        res.strict = (op == BVOp::Sgt);
        break;
    case BVOp::Ult:
    case BVOp::Ule:
        res.valid = true;
        res.dir = iv_left ? GpuLoopDir::UnsignedAsc : GpuLoopDir::UnsignedDesc;
        res.strict = (op == BVOp::Ult);
        break;
    case BVOp::Ugt:
    case BVOp::Uge:
        res.valid = true;
        res.dir = iv_left ? GpuLoopDir::UnsignedDesc : GpuLoopDir::UnsignedAsc;
        res.strict = (op == BVOp::Ugt);
        break;
    default:
        return res;
    }
    res.iv_node = candidate_iv;
    res.bound_node = bound;
    return res;
}

BVNodeId build_loop_iv_invariant(
    BVContext& ctx,
    GpuLoopDir dir,
    BVNodeId init_val,
    BVNodeId iv_val,
    uint64_t pow2_stride_align) {
    uint32_t w = ctx.width(iv_val);
    init_val = gpu_coerce_width(ctx, init_val, w,
        dir == GpuLoopDir::SignedAsc || dir == GpuLoopDir::SignedDesc);
    BVNodeId ord = 0;
    switch (dir) {
    case GpuLoopDir::SignedAsc:
        ord = bv_bin(ctx, BVOp::Sle, 1, init_val, iv_val);
        break;
    case GpuLoopDir::UnsignedAsc:
        ord = bv_bin(ctx, BVOp::Ule, 1, init_val, iv_val);
        break;
    case GpuLoopDir::SignedDesc:
        ord = bv_bin(ctx, BVOp::Sle, 1, iv_val, init_val);
        break;
    case GpuLoopDir::UnsignedDesc:
        ord = bv_bin(ctx, BVOp::Ule, 1, iv_val, init_val);
        break;
    }
    if (pow2_stride_align > 1 && std::has_single_bit(pow2_stride_align)) {
        BVNodeId diff = bv_bin(ctx, BVOp::Sub, w, iv_val, init_val);
        BVNodeId rem = bv_bin(ctx, BVOp::And, w, diff, bv_const(ctx, w, pow2_stride_align - 1));
        BVNodeId aligned = bv_bin(ctx, BVOp::Eq, 1, rem, bv_const(ctx, w, 0));
        ord = bv_bin(ctx, BVOp::And, 1, ord, aligned);
    }
    return ord;
}

uint64_t infer_bv_pow2_align(const BVContext& ctx, BVNodeId step_node, int depth) noexcept {
    if (!step_node || step_node >= ctx.nodes().size() || depth > 12) return 1;
    const BVNode& n = bv_node(ctx, step_node);
    if (n.op == BVOp::Const) {
        if (n.imm == 0) return 1024;
        return 1ULL << std::min<uint32_t>(static_cast<uint32_t>(std::countr_zero(n.imm)), 10u);
    }
    uint32_t w = ctx.width(step_node);
    uint64_t wm = (w >= 64) ? ~0ULL : ((1ULL << w) - 1ULL);
    uint64_t nzero = (~ctx.interval(step_node).known_zeros) & wm;
    uint64_t al = (nzero == 0)
        ? 1024ULL
        : (1ULL << std::min<uint32_t>(static_cast<uint32_t>(std::countr_zero(nzero)), 10u));
    if (n.op == BVOp::ZExt || n.op == BVOp::SExt) {
        al = std::max(al, infer_bv_pow2_align(ctx, n.a, depth + 1));
    } else if (n.op == BVOp::Shl && bv_node(ctx, n.b).op == BVOp::Const) {
        uint64_t sh = std::min<uint64_t>(bv_node(ctx, n.b).imm, 10ULL);
        uint64_t sub_al = infer_bv_pow2_align(ctx, n.a, depth + 1);
        al = std::max(al, std::min<uint64_t>(1024ULL, sub_al << sh));
    } else if (n.op == BVOp::Mul) {
        uint64_t aa = infer_bv_pow2_align(ctx, n.a, depth + 1);
        uint64_t ab = infer_bv_pow2_align(ctx, n.b, depth + 1);
        al = std::max(al, std::min<uint64_t>(1024ULL, aa * ab));
    } else if (n.op == BVOp::Add || n.op == BVOp::Sub) {
        uint64_t aa = infer_bv_pow2_align(ctx, n.a, depth + 1);
        uint64_t ab = infer_bv_pow2_align(ctx, n.b, depth + 1);
        al = std::max(al, std::min(aa, ab));
    }
    return std::min<uint64_t>(al, 1024ULL);
}

bool verify_loop_obligations(
    BVContext& ctx,
    BVNodeId domain,
    const std::vector<GpuLoopObligation>& obligations,
    uint32_t max_conflicts,
    std::string& out_diag) {
    for (const auto& ob : obligations) {
        if (!always_true_const(ctx, ob.base_check)) {
            BVNodeId base_bad = bv_bin(ctx, BVOp::And, 1,
                bv_bin(ctx, BVOp::And, 1, domain, ob.entry_cond),
                bv_un(ctx, BVOp::Not, 1, ob.base_check));
            SolveOutcome bout = solve_nonzero(ctx, base_bad, max_conflicts);
            if (bout.status != SolveOutcome::Unsat) {
                out_diag = "Inductive loop base invariant failed for " + ob.label;
                return false;
            }
        }
        if (!always_true_const(ctx, ob.step_check)) {
            BVNodeId step_bad = bv_bin(ctx, BVOp::And, 1,
                bv_bin(ctx, BVOp::And, 1, domain, ob.step_cond),
                bv_un(ctx, BVOp::Not, 1, ob.step_check));
            SolveOutcome sout = solve_nonzero(ctx, step_bad, max_conflicts);
            if (sout.status != SolveOutcome::Unsat) {
                out_diag = "Inductive loop step invariant failed for " + ob.label;
                return false;
            }
        }
    }
    return true;
}

bool gpu_loop_body_is_acyclic(
    const GpuNaturalLoop& loop,
    const std::unordered_map<size_t, std::vector<size_t>>& in_loop_succs) {
    std::unordered_map<size_t, uint8_t> color;
    auto dfs = [&](size_t u, auto& self) -> bool {
        color[u] = 1;
        auto it = in_loop_succs.find(u);
        if (it != in_loop_succs.end()) {
            for (size_t v : it->second) {
                if (v == loop.header || !loop.blocks.count(v)) continue;
                uint8_t c = color[v];
                if (c == 1) return false;
                if (c == 0 && !self(v, self)) return false;
            }
        }
        color[u] = 2;
        return true;
    };
    for (size_t bi : loop.blocks) {
        if (color[bi] == 0 && !dfs(bi, dfs)) return false;
    }
    return true;
}

bool record_backedge_loop_cutset(
    BVContext& ctx,
    const std::unordered_map<size_t, GpuActiveLoopCutset>& cutsets,
    size_t from_idx,
    size_t dst_idx,
    BVNodeId back_cond,
    BVNodeId next_iv,
    GpuExecTrace& trace) {
    auto it = cutsets.find(dst_idx);
    if (it == cutsets.end() || !it->second.loop || !it->second.loop->blocks.count(from_idx)) {
        return false;
    }
    const GpuActiveLoopCutset& cut = it->second;
    next_iv = gpu_coerce_width(ctx, next_iv, cut.iv_width,
        cut.dir == GpuLoopDir::SignedAsc || cut.dir == GpuLoopDir::SignedDesc);
    BVNodeId base_check = build_loop_iv_invariant(ctx, cut.dir, cut.init_val, cut.init_val, cut.stride_align);
    BVNodeId step_check = build_loop_iv_invariant(ctx, cut.dir, cut.init_val, next_iv, cut.stride_align);
    if (cut.require_termination && cut.body_iv != 0) {
        BVNodeId progress = 0;
        switch (cut.dir) {
        case GpuLoopDir::SignedAsc:    progress = bv_bin(ctx, BVOp::Slt, 1, cut.body_iv, next_iv); break;
        case GpuLoopDir::UnsignedAsc:  progress = bv_bin(ctx, BVOp::Ult, 1, cut.body_iv, next_iv); break;
        case GpuLoopDir::SignedDesc:   progress = bv_bin(ctx, BVOp::Slt, 1, next_iv, cut.body_iv); break;
        case GpuLoopDir::UnsignedDesc: progress = bv_bin(ctx, BVOp::Ult, 1, next_iv, cut.body_iv); break;
        }
        step_check = bv_bin(ctx, BVOp::And, 1, step_check, progress);
    }
    trace.loop_obligations.push_back({cut.entry_cond, base_check, back_cond, step_check, cut.label});
    return true;
}

namespace {

uint64_t ptx_rkey(ptx::Reg r) noexcept {
    return (static_cast<uint64_t>(r.cls) << 32) | static_cast<uint64_t>(r.index);
}

uint32_t ptx_rwidth(ptx::Reg r) noexcept {
    switch (r.cls) {
    case ptx::RegClass::Pred: return 1;
    case ptx::RegClass::B32:
    case ptx::RegClass::F32:  return 32;
    case ptx::RegClass::B64:
    case ptx::RegClass::F64:  return 64;
    }
    return 32;
}

bool is_ptx_pure_hdr_op(const ptx::Inst& inst) noexcept {
    switch (inst.op) {
    case ptx::Opcode::mov:
    case ptx::Opcode::add:
    case ptx::Opcode::sub:
    case ptx::Opcode::mul:
    case ptx::Opcode::neg:
    case ptx::Opcode::abs:
    case ptx::Opcode::and_:
    case ptx::Opcode::or_:
    case ptx::Opcode::xor_:
    case ptx::Opcode::not_:
    case ptx::Opcode::shl:
    case ptx::Opcode::shr:
    case ptx::Opcode::setp:
    case ptx::Opcode::selp:
    case ptx::Opcode::cvt:
    case ptx::Opcode::bra:
        return (inst.dsts.empty() || inst.dsts[0].is_reg()) &&
               (inst.srcs.empty() || !inst.srcs[0].is_vec());
    case ptx::Opcode::ld:
        return inst.state_space == ptx::StateSpace::param && !inst.dsts.empty() && inst.dsts[0].is_reg();
    default:
        return false;
    }
}

bool eval_ptx_pure_hdr_block(
    BVContext& ctx,
    const ptx::Block& bb,
    const GpuSymEnv& env,
    const std::unordered_map<std::string, size_t>& param_map,
    std::unordered_map<uint64_t, BVNodeId>& regs,
    BVNodeId& out_taken_guard) {
    auto get_r = [&](ptx::Reg r) -> BVNodeId {
        auto it = regs.find(ptx_rkey(r));
        return it != regs.end() ? it->second : bv_const(ctx, ptx_rwidth(r), 0);
    };
    auto eval_sr = [&](ptx::SpecialReg sr) -> BVNodeId {
        switch (sr) {
        case ptx::SpecialReg::tid_x: return env.tid[0];
        case ptx::SpecialReg::tid_y: return env.tid[1];
        case ptx::SpecialReg::tid_z: return env.tid[2];
        case ptx::SpecialReg::ntid_x: return env.ntid[0];
        case ptx::SpecialReg::ntid_y: return env.ntid[1];
        case ptx::SpecialReg::ntid_z: return env.ntid[2];
        case ptx::SpecialReg::ctaid_x: return env.ctaid[0];
        case ptx::SpecialReg::ctaid_y: return env.ctaid[1];
        case ptx::SpecialReg::ctaid_z: return env.ctaid[2];
        case ptx::SpecialReg::nctaid_x: return env.nctaid[0];
        case ptx::SpecialReg::nctaid_y: return env.nctaid[1];
        case ptx::SpecialReg::nctaid_z: return env.nctaid[2];
        case ptx::SpecialReg::laneid: return env.laneid;
        default: return bv_const(ctx, ptx::reg_class_for(sr) == ptx::RegClass::B64 ? 64 : 32, 0);
        }
    };
    auto eval_op = [&](const ptx::Operand& op, uint32_t w, bool s = false) -> BVNodeId {
        if (op.kind == ptx::OperandKind::Reg) return gpu_coerce_width(ctx, get_r(op.reg_val), w, s);
        if (op.kind == ptx::OperandKind::ImmInt) return bv_const(ctx, w, static_cast<uint64_t>(op.imm_int));
        if (op.kind == ptx::OperandKind::Special) return gpu_coerce_width(ctx, eval_sr(op.special_reg), w, false);
        return bv_const(ctx, w, 0);
    };

    out_taken_guard = 0;
    for (const auto& inst : bb.insts) {
        BVNodeId gv = bv_true(ctx);
        if (inst.has_guard) {
            gv = get_r(inst.guard_reg);
            if (inst.guard_negated) gv = bv_un(ctx, BVOp::Not, 1, gv);
        }
        if (inst.op == ptx::Opcode::bra) {
            if (inst.has_guard) {
                if (out_taken_guard != 0) return false;
                out_taken_guard = gv;
            } else {
                break;
            }
            continue;
        }
        if (ptx::is_float(inst.type) && inst.op != ptx::Opcode::mov && inst.op != ptx::Opcode::selp) return false;
        uint32_t iw = ptx::bit_width(inst.type) ? ptx::bit_width(inst.type) : 32;
        uint32_t dw = (!inst.dsts.empty() && inst.dsts[0].is_reg()) ? ptx_rwidth(inst.dsts[0].reg_val) : iw;
        BVNodeId res = UINT32_MAX;
        switch (inst.op) {
        case ptx::Opcode::mov:
            res = eval_op(inst.srcs[0], dw, false);
            break;
        case ptx::Opcode::ld: {
            std::string pname = inst.srcs[0].is_param() ? inst.srcs[0].name : inst.srcs[0].addr_symbol;
            auto pit = param_map.find(pname);
            size_t pidx = (pit != param_map.end()) ? pit->second : 0;
            res = (pidx < env.param_vars.size()) ? gpu_coerce_width(ctx, env.param_vars[pidx], dw) : bv_const(ctx, dw, 0);
            break;
        }
        case ptx::Opcode::add:
        case ptx::Opcode::sub: {
            BVNodeId a = eval_op(inst.srcs[0], dw), b = eval_op(inst.srcs[1], dw);
            res = (inst.op == ptx::Opcode::add && dw == 64) ? gpu_add_addr64(ctx, a, b)
                : bv_bin(ctx, inst.op == ptx::Opcode::add ? BVOp::Add : BVOp::Sub, dw, a, b);
            break;
        }
        case ptx::Opcode::mul:
            if (inst.mul_mode != ptx::MulMode::lo && inst.mul_mode != ptx::MulMode::none) return false;
            res = gpu_mul_or_shl(ctx, dw, eval_op(inst.srcs[0], dw), eval_op(inst.srcs[1], dw));
            break;
        case ptx::Opcode::neg: res = bv_un(ctx, BVOp::Neg, dw, eval_op(inst.srcs[0], dw)); break;
        case ptx::Opcode::abs: res = bv_bin(ctx, BVOp::And, dw, eval_op(inst.srcs[0], dw), bv_const(ctx, dw, ~(1ULL << (dw - 1)))); break;
        case ptx::Opcode::and_:
        case ptx::Opcode::or_:
        case ptx::Opcode::xor_: {
            BVOp bop = (inst.op == ptx::Opcode::and_) ? BVOp::And : (inst.op == ptx::Opcode::or_) ? BVOp::Or : BVOp::Xor;
            res = bv_bin(ctx, bop, dw, eval_op(inst.srcs[0], dw), eval_op(inst.srcs[1], dw));
            break;
        }
        case ptx::Opcode::not_: res = bv_un(ctx, BVOp::Not, dw, eval_op(inst.srcs[0], dw)); break;
        case ptx::Opcode::shl:
        case ptx::Opcode::shr: {
            BVOp bop = (inst.op == ptx::Opcode::shl) ? BVOp::Shl : (ptx::is_signed(inst.type) ? BVOp::AShr : BVOp::LShr);
            res = bv_bin(ctx, bop, dw, eval_op(inst.srcs[0], dw), eval_op(inst.srcs[1], dw, false));
            break;
        }
        case ptx::Opcode::setp: {
            uint32_t cw = ptx::bit_width(inst.type) ? ptx::bit_width(inst.type) : 32;
            BVNodeId a = eval_op(inst.srcs[0], cw), b = eval_op(inst.srcs[1], cw, ptx::is_signed(inst.type));
            bool is_u = ptx::is_unsigned(inst.type) || ptx::is_bits(inst.type);
            BVOp cop = BVOp::Eq;
            switch (inst.cmp_op) {
            case ptx::CmpOp::eq: cop = BVOp::Eq; break;
            case ptx::CmpOp::ne: cop = BVOp::Ne; break;
            case ptx::CmpOp::lt: cop = is_u ? BVOp::Ult : BVOp::Slt; break;
            case ptx::CmpOp::le: cop = is_u ? BVOp::Ule : BVOp::Sle; break;
            case ptx::CmpOp::gt: cop = is_u ? BVOp::Ugt : BVOp::Sgt; break;
            case ptx::CmpOp::ge: cop = is_u ? BVOp::Uge : BVOp::Sge; break;
            case ptx::CmpOp::lo: cop = BVOp::Ult; break;
            case ptx::CmpOp::ls: cop = BVOp::Ule; break;
            case ptx::CmpOp::hi: cop = BVOp::Ugt; break;
            case ptx::CmpOp::hs: cop = BVOp::Uge; break;
            default: return false;
            }
            res = bv_bin(ctx, cop, 1, a, b);
            break;
        }
        case ptx::Opcode::selp:
            res = bv_ite(ctx, dw, eval_op(inst.srcs[2], 1), eval_op(inst.srcs[0], dw), eval_op(inst.srcs[1], dw));
            break;
        case ptx::Opcode::cvt: {
            if (ptx::is_float(inst.type) || ptx::is_float(inst.src_type)) return false;
            uint32_t sw = ptx::bit_width(inst.src_type) ? ptx::bit_width(inst.src_type) : 32;
            res = gpu_coerce_width(ctx, eval_op(inst.srcs[0], sw), dw, ptx::is_signed(inst.src_type));
            break;
        }
        default: return false;
        }
        if (!inst.dsts.empty() && inst.dsts[0].is_reg() && res != UINT32_MAX) {
            uint64_t dk = ptx_rkey(inst.dsts[0].reg_val);
            BVNodeId cv = gpu_coerce_width(ctx, res, ptx_rwidth(inst.dsts[0].reg_val));
            regs[dk] = inst.has_guard ? bv_ite(ctx, ptx_rwidth(inst.dsts[0].reg_val), gv, cv, get_r(inst.dsts[0].reg_val)) : cv;
        }
    }
    return out_taken_guard != 0;
}

} // namespace

bool try_prepare_ptx_loop_cutset(
    BVContext& ctx,
    const ptx::Function& fn,
    GpuSymEnv& env,
    GpuExecTrace& trace,
    const GpuNaturalLoop& loop,
    size_t hdr_idx,
    BVNodeId cur_cond,
    const std::unordered_map<uint64_t, BVNodeId>& cur_regs,
    const std::unordered_map<std::string, size_t>& label_to_idx,
    const std::unordered_map<std::string, size_t>& param_map,
    uint32_t& cutset_seq,
    GpuActiveLoopCutset& out_cutset,
    PtxLoopFork& out_fork) {
    const ptx::Block& bb = *fn.blocks[hdr_idx];
    size_t taken_idx = std::numeric_limits<size_t>::max();
    size_t fall_idx = std::numeric_limits<size_t>::max();
    for (const auto& inst : bb.insts) {
        if (!is_ptx_pure_hdr_op(inst)) return false;
        if (inst.op == ptx::Opcode::bra) {
            auto lit = inst.srcs.empty() ? label_to_idx.end() : label_to_idx.find(inst.srcs[0].name);
            if (lit == label_to_idx.end()) return false;
            if (inst.has_guard) {
                if (taken_idx != std::numeric_limits<size_t>::max()) return false;
                taken_idx = lit->second;
            } else {
                fall_idx = lit->second;
                break;
            }
        }
    }
    if (taken_idx == std::numeric_limits<size_t>::max()) return false;
    if (fall_idx == std::numeric_limits<size_t>::max()) fall_idx = hdr_idx + 1;
    if (fall_idx >= fn.blocks.size()) return false;
    const bool t_in = loop.blocks.count(taken_idx) > 0;
    const bool f_in = loop.blocks.count(fall_idx) > 0;
    if (t_in == f_in) return false;
    const bool body_is_taken = t_in;
    out_fork.body_idx = body_is_taken ? taken_idx : fall_idx;
    out_fork.exit_idx = body_is_taken ? fall_idx : taken_idx;

    bool writes_shared = false;
    bool writes_global = false;
    std::unordered_map<uint64_t, ptx::Reg> mod_regs;
    std::unordered_map<size_t, std::vector<size_t>> in_loop_succs;
    for (size_t bi : loop.blocks) {
        bool has_uncond_bra = false;
        for (const auto& inst : fn.blocks[bi]->insts) {
            if (inst.op == ptx::Opcode::call) return false;
            if (env.exact_loop_exit_reachability) {
                if (inst.op == ptx::Opcode::bar || inst.op == ptx::Opcode::shfl ||
                    inst.op == ptx::Opcode::vote || inst.op == ptx::Opcode::ldmatrix ||
                    inst.op == ptx::Opcode::mma_sync || inst.op == ptx::Opcode::ret ||
                    inst.op == ptx::Opcode::exit) {
                    return false;
                }
                if (inst.op == ptx::Opcode::bra) {
                    auto lit = inst.srcs.empty() ? label_to_idx.end() : label_to_idx.find(inst.srcs[0].name);
                    if (lit == label_to_idx.end()) return false;
                    size_t dst = lit->second;
                    if (loop.blocks.count(dst)) {
                        in_loop_succs[bi].push_back(dst);
                    } else if (bi != hdr_idx || dst != out_fork.exit_idx) {
                        return false;
                    }
                    if (!inst.has_guard) has_uncond_bra = true;
                }
            }
            if ((inst.op == ptx::Opcode::ld || inst.op == ptx::Opcode::st) &&
                (inst.state_space == ptx::StateSpace::local || inst.state_space == ptx::StateSpace::generic)) {
                return false;
            }
            if (inst.op == ptx::Opcode::cp_async) writes_shared = true;
            if (inst.op == ptx::Opcode::st || inst.op == ptx::Opcode::atom) {
                if (inst.state_space == ptx::StateSpace::shared) writes_shared = true;
                else writes_global = true;
            }
            if (bi == hdr_idx) continue;
            for (const auto& d : inst.dsts) {
                if (d.is_reg()) mod_regs[ptx_rkey(d.reg_val)] = d.reg_val;
                else if (d.is_vec()) {
                    for (ptx::Reg r : d.elems) mod_regs[ptx_rkey(r)] = r;
                }
            }
        }
        if (env.exact_loop_exit_reachability && !has_uncond_bra) {
            size_t fall = bi + 1;
            if (fall >= fn.blocks.size()) return false;
            if (loop.blocks.count(fall)) {
                in_loop_succs[bi].push_back(fall);
            } else if (bi != hdr_idx || fall != out_fork.exit_idx) {
                return false;
            }
        }
    }
    if (env.exact_loop_exit_reachability && !gpu_loop_body_is_acyclic(loop, in_loop_succs)) {
        return false;
    }

    std::vector<std::pair<uint64_t, ptx::Reg>> int_cands;
    std::vector<std::pair<uint64_t, ptx::Reg>> float_carried;
    for (const auto& [rk, rv] : cur_regs) {
        auto mit = mod_regs.find(rk);
        if (mit == mod_regs.end()) continue;
        ptx::Reg reg = mit->second;
        if (reg.cls == ptx::RegClass::F32 || reg.cls == ptx::RegClass::F64) {
            float_carried.push_back({rk, reg});
        } else if (reg.cls == ptx::RegClass::B32 || reg.cls == ptx::RegClass::B64) {
            int_cands.push_back({rk, reg});
        }
    }
    if (int_cands.size() != 1) return false;
    const uint64_t iv_key = int_cands[0].first;
    const uint32_t iv_w = ptx_rwidth(int_cands[0].second);

    BVNodeId p1 = ctx.make_var("gpu_ptx_probe1", iv_w);
    BVNodeId p2 = ctx.make_var("gpu_ptx_probe2", iv_w);
    auto r1 = cur_regs; r1[iv_key] = p1;
    auto r2 = cur_regs; r2[iv_key] = p2;
    BVNodeId g1_raw = 0, g2_raw = 0;
    if (!eval_ptx_pure_hdr_block(ctx, bb, env, param_map, r1, g1_raw) ||
        !eval_ptx_pure_hdr_block(ctx, bb, env, param_map, r2, g2_raw)) {
        return false;
    }
    BVNodeId bc1 = body_is_taken ? g1_raw : bv_un(ctx, BVOp::Not, 1, g1_raw);
    BVNodeId bc2 = body_is_taken ? g2_raw : bv_un(ctx, BVOp::Not, 1, g2_raw);
    GpuParsedLoopGuard m1 = match_loop_guard_bv(ctx, bc1, p1);
    GpuParsedLoopGuard m2 = match_loop_guard_bv(ctx, bc2, p2);
    if (!m1.valid || !m2.valid || m1.dir != m2.dir || m1.strict != m2.strict ||
        m1.bound_node != m2.bound_node) {
        return false;
    }

    if (writes_shared) {
        ++env.shared_bar_epoch;
        trace.shared_stores.clear();
    }
    if (writes_global) {
        ++env.global_loop_epoch;
        trace.global_stores.clear();
    }

    const uint32_t seq = cutset_seq++;
    uint64_t stride_align = 0;
    std::unordered_map<uint64_t, const ptx::Inst*> loop_defs;
    std::vector<const ptx::Inst*> iv_updates;
    for (size_t bi : loop.blocks) {
        for (const auto& inst : fn.blocks[bi]->insts) {
            if (!inst.dsts.empty() && inst.dsts[0].is_reg()) {
                uint64_t dk = ptx_rkey(inst.dsts[0].reg_val);
                loop_defs[dk] = &inst;
                if (dk == iv_key) iv_updates.push_back(&inst);
            }
        }
    }
    auto resolve_ptx_step = [&](const ptx::Operand& op, auto& self) -> BVNodeId {
        if (op.kind == ptx::OperandKind::ImmInt) return bv_const(ctx, iv_w, static_cast<uint64_t>(op.imm_int));
        if (op.kind == ptx::OperandKind::Reg) {
            uint64_t sk = ptx_rkey(op.reg_val);
            if (cur_regs.count(sk)) return cur_regs.at(sk);
            auto dit = loop_defs.find(sk);
            if (dit != loop_defs.end() && dit->second->srcs.size() >= 2 &&
                (dit->second->op == ptx::Opcode::mul || dit->second->op == ptx::Opcode::shl)) {
                BVNodeId a = self(dit->second->srcs[0], self);
                BVNodeId b = self(dit->second->srcs[1], self);
                if (a && b) return dit->second->op == ptx::Opcode::shl ? bv_bin(ctx, BVOp::Shl, iv_w, a, b) : gpu_mul_or_shl(ctx, iv_w, a, b);
            }
        }
        return 0;
    };
    uint64_t min_al = UINT64_MAX;
    for (const ptx::Inst* ui : iv_updates) {
        if (ui->op == ptx::Opcode::mov && ui->srcs.size() == 1 && ui->srcs[0].is_reg()) {
            auto dit = loop_defs.find(ptx_rkey(ui->srcs[0].reg_val));
            if (dit != loop_defs.end()) ui = dit->second;
        }
        if ((ui->op == ptx::Opcode::add || ui->op == ptx::Opcode::sub) && ui->srcs.size() >= 2) {
            BVNodeId step_node = 0;
            if (ui->srcs[0].is_reg() && ptx_rkey(ui->srcs[0].reg_val) == iv_key) step_node = resolve_ptx_step(ui->srcs[1], resolve_ptx_step);
            else if (ui->op == ptx::Opcode::add && ui->srcs[1].is_reg() && ptx_rkey(ui->srcs[1].reg_val) == iv_key) {
                step_node = resolve_ptx_step(ui->srcs[0], resolve_ptx_step);
            }
            if (step_node) { min_al = std::min(min_al, infer_bv_pow2_align(ctx, step_node)); continue; }
        }
        min_al = 1;
        break;
    }
    if (min_al > 1 && min_al != UINT64_MAX) stride_align = min_al;

    BVNodeId init_val = gpu_coerce_width(ctx, cur_regs.at(iv_key), iv_w,
        m1.dir == GpuLoopDir::SignedAsc || m1.dir == GpuLoopDir::SignedDesc);
    BVNodeId iv_body = ctx.make_var("gpu_ptx_loop_iv_" + std::to_string(seq), iv_w);
    BVNodeId iv_exit = ctx.make_var("gpu_ptx_loop_exit_" + std::to_string(seq), iv_w);

    out_fork.body_regs = cur_regs;
    out_fork.exit_regs = cur_regs;
    out_fork.body_regs[iv_key] = iv_body;
    out_fork.exit_regs[iv_key] = iv_exit;
    for (const auto& [fk, freg] : float_carried) {
        uint32_t fw = ptx_rwidth(freg);
        out_fork.body_regs[fk] = ctx.make_var("gpu_ptx_lfb_" + std::to_string(seq) + "_" + std::to_string(fk), fw);
        out_fork.exit_regs[fk] = ctx.make_var("gpu_ptx_lfe_" + std::to_string(seq) + "_" + std::to_string(fk), fw);
    }

    BVNodeId tg_b = 0, tg_e = 0;
    if (!eval_ptx_pure_hdr_block(ctx, bb, env, param_map, out_fork.body_regs, tg_b) ||
        !eval_ptx_pure_hdr_block(ctx, bb, env, param_map, out_fork.exit_regs, tg_e)) {
        return false;
    }
    BVNodeId guard_body = body_is_taken ? tg_b : bv_un(ctx, BVOp::Not, 1, tg_b);
    BVNodeId guard_exit = body_is_taken ? bv_un(ctx, BVOp::Not, 1, tg_e) : tg_e;
    BVNodeId inv_body = build_loop_iv_invariant(ctx, m1.dir, init_val, iv_body, stride_align);
    BVNodeId inv_exit = build_loop_iv_invariant(ctx, m1.dir, init_val, iv_exit, stride_align);

    out_fork.body_cond = bv_bin(ctx, BVOp::And, 1, cur_cond, bv_bin(ctx, BVOp::And, 1, inv_body, guard_body));
    if (env.exact_loop_exit_reachability) {
        BVNodeId exit_dom = bv_bin(ctx, BVOp::Or, 1, bv_un(ctx, BVOp::Not, 1, cur_cond),
                                   bv_bin(ctx, BVOp::And, 1, inv_exit, guard_exit));
        trace.domain_assumption = bv_bin(ctx, BVOp::And, 1, trace.domain_assumption, exit_dom);
        out_fork.exit_cond = cur_cond;
    } else {
        out_fork.exit_cond = bv_bin(ctx, BVOp::And, 1, cur_cond, bv_bin(ctx, BVOp::And, 1, inv_exit, guard_exit));
    }
    out_cutset.loop = &loop;
    out_cutset.iv_key = iv_key;
    out_cutset.iv_width = iv_w;
    out_cutset.dir = m1.dir;
    out_cutset.init_val = init_val;
    out_cutset.body_iv = iv_body;
    out_cutset.entry_cond = cur_cond;
    out_cutset.stride_align = stride_align;
    out_cutset.require_termination = env.exact_loop_exit_reachability;
    out_cutset.label = fn.name + "@" + bb.label;
    return true;
}

} // namespace brass::verify
