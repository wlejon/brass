#include <brass/verify/arm64_lir_equiv.hpp>
#include "certified_vc_internal.hpp"
#include "lir_sym_exec_arm64.hpp"
#include <brass/codegen/lir_flags.hpp>
#include <brass/codegen/peephole.hpp>
#include <brass/target/aarch64/aarch64_emit.hpp>
#include <algorithm>
#include <deque>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace brass::verify {

namespace {

using namespace brass::codegen;

constexpr uint32_t kArm64RetTarget  = 0xFFFFFFFDu;
constexpr uint32_t kArm64TrapTarget = 0xFFFFFFFCu;

BVNodeId compute_block_target_label(BVContext& ctx, const Arm64ExecState& st, uint32_t fallthrough_id) {
    uint32_t def_target = fallthrough_id;
    if (st.has_uncond_branch) def_target = st.uncond_target_label;
    else if (st.has_ret) def_target = kArm64RetTarget;
    else if (st.has_trap) def_target = kArm64TrapTarget;
    BVNodeId def_node = ctx.make_const(def_target, 32);
    return st.has_cond_branch
        ? ctx.make_ite(st.cond_branch_taken, ctx.make_const(st.cond_target_label, 32), def_node)
        : def_node;
}

// Transitive multi-hop CFG flag liveness: walk successors derived from BOTH
// `block->successors`, explicit `Jmp`/`Jcc` labels, and layout fallthrough,
// so stale or missing `successors` edges can never hide live NZCV flags.
bool are_flags_live_out_of_block(const LirFunction& fn, size_t block_idx) noexcept {
    if (block_idx >= fn.blocks.size()) return false;
    std::unordered_map<uint32_t, size_t> id_to_idx;
    id_to_idx.reserve(fn.blocks.size());
    for (size_t i = 0; i < fn.blocks.size(); ++i) {
        if (fn.blocks[i]) id_to_idx[fn.blocks[i]->id] = i;
    }

    std::deque<size_t> worklist;
    std::unordered_set<size_t> visited;
    auto push_succs = [&](size_t bi) {
        const LirBlock* b = fn.blocks[bi].get();
        if (!b) return;
        for (const LirBlock* s : b->successors) {
            if (!s) continue;
            auto it = id_to_idx.find(s->id);
            if (it != id_to_idx.end() && visited.insert(it->second).second) worklist.push_back(it->second);
        }
        bool has_uncond = false;
        for (const auto& inst : b->instructions) {
            if (!inst) continue;
            if (inst->opcode == LirOpcode::Jmp || inst->opcode == LirOpcode::Jcc) {
                for (const auto& u : inst->uses) {
                    if (u.is_label()) {
                        auto it = id_to_idx.find(u.label_id);
                        if (it != id_to_idx.end() && visited.insert(it->second).second) worklist.push_back(it->second);
                    }
                }
                if (inst->opcode == LirOpcode::Jmp) has_uncond = true;
            } else if (inst->opcode == LirOpcode::Ret || inst->opcode == LirOpcode::Trap) {
                has_uncond = true;
            }
        }
        if (!has_uncond && bi + 1 < fn.blocks.size() && visited.insert(bi + 1).second) {
            worklist.push_back(bi + 1);
        }
    };

    push_succs(block_idx);
    while (!worklist.empty()) {
        const size_t cur_idx = worklist.front();
        worklist.pop_front();
        const LirBlock* cur = fn.blocks[cur_idx].get();
        if (!cur) continue;
        bool killed = false;
        for (const auto& inst : cur->instructions) {
            if (!inst) continue;
            if (lir_reads_flags(*inst, Arch::aarch64)) return true;
            if (lir_kills_flags(*inst, Arch::aarch64)) {
                killed = true;
                break;
            }
        }
        if (!killed) push_succs(cur_idx);
    }
    return false;
}

LirBlock clone_lir_block(const LirBlock& src) {
    LirBlock dst(src.id, src.name);
    dst.loop_depth = src.loop_depth;
    dst.is_landing_pad = src.is_landing_pad;
    dst.cold = src.cold;
    dst.rotated_loop_top = src.rotated_loop_top;
    dst.rotated_loop_test = src.rotated_loop_test;
    for (const auto& inst : src.instructions) if (inst) dst.append_inst(std::make_unique<LirInst>(*inst));
    return dst;
}

LirFunction clone_and_peephole_arm64(const LirFunction& fn) {
    LirFunction copy;
    copy.name = fn.name;
    copy.return_type = fn.return_type;
    copy.calling_conv = fn.calling_conv;
    copy.vreg_table = fn.vreg_table;
    copy.frame = fn.frame;
    copy.resume_entries = fn.resume_entries;
    copy.reserved_gprs = fn.reserved_gprs;
    copy.forced_saved_gprs = fn.forced_saved_gprs;
    copy.pinned_constants = fn.pinned_constants;
    copy.clear_dead_roots_at_calls = fn.clear_dead_roots_at_calls;
    copy.loop_depths_computed = fn.loop_depths_computed;
    copy.x64_avx = fn.x64_avx;
    copy.allow_tail_calls = fn.allow_tail_calls;

    std::unordered_map<uint32_t, LirBlock*> id_map;
    for (const auto& blk : fn.blocks) {
        auto cloned = std::make_unique<LirBlock>(clone_lir_block(*blk));
        id_map[cloned->id] = cloned.get();
        copy.blocks.push_back(std::move(cloned));
    }
    for (size_t i = 0; i < fn.blocks.size(); ++i) {
        for (const LirBlock* succ : fn.blocks[i]->successors) {
            if (succ && id_map.count(succ->id)) link_blocks(*copy.blocks[i], *id_map[succ->id]);
        }
    }
    run_lir_peephole_optimizations(copy);
    return copy;
}

struct BuiltArm64BlockQuery {
    explicit BuiltArm64BlockQuery(bool raw_no_rewrite = false) : ctx(raw_no_rewrite) {}
    struct NamedCheck {
        std::string name;
        BVNodeId b_val;
        BVNodeId a_val;
        BVNodeId diff;
    };
    BVContext ctx;
    std::vector<NamedCheck> checks;
    BVNodeId total_diff = 0;
    EquivStatus early_status = EquivStatus::ProvenEquivalent;
    std::string early_diag;
};

BuiltArm64BlockQuery build_arm64_lir_block_query(
    const LirBlock& before, const LirBlock& after,
    uint32_t live_out_gpr_mask, uint32_t live_out_vec_mask,
    bool check_flags, uint32_t fallthrough_block_id,
    bool raw_no_rewrite = false) {

    BuiltArm64BlockQuery q(raw_no_rewrite);
    Arm64InitEnv env;
    env.init_defaults(q.ctx);

    Arm64ExecState st_b = execute_arm64_block(q.ctx, before, env);
    if (!st_b.supported) {
        q.early_status = EquivStatus::Unsupported;
        q.early_diag = st_b.error_msg;
        return q;
    }
    Arm64ExecState st_a = execute_arm64_block(q.ctx, after, env);
    if (!st_a.supported) {
        q.early_status = EquivStatus::Unsupported;
        q.early_diag = st_a.error_msg;
        return q;
    }

    for (uint8_t i = 0; i < 32; ++i) {
        if (live_out_gpr_mask & (1u << i)) {
            auto g = static_cast<aarch64::GPR>(i);
            std::string gname = (i == 31) ? "sp" : std::string(aarch64::to_string(g, aarch64::OperandSize::Xword));
            q.checks.push_back({std::move(gname), st_b.gpr[i], st_a.gpr[i],
                                q.ctx.make_binary(BVOp::Ne, st_b.gpr[i], st_a.gpr[i], 1)});
        }
        if (live_out_vec_mask & (1u << i)) {
            std::string vn = "v" + std::to_string(i);
            q.checks.push_back({vn + ".lo", st_b.vec_lo[i], st_a.vec_lo[i],
                                q.ctx.make_binary(BVOp::Ne, st_b.vec_lo[i], st_a.vec_lo[i], 1)});
            q.checks.push_back({vn + ".hi", st_b.vec_hi[i], st_a.vec_hi[i],
                                q.ctx.make_binary(BVOp::Ne, st_b.vec_hi[i], st_a.vec_hi[i], 1)});
        }
    }

    auto check_u32_map = [&](const auto& map_b, const auto& map_a, const char* prefix, const char* suffix, auto get_init) {
        std::vector<uint32_t> keys;
        for (const auto& [k, _] : map_b) keys.push_back(k);
        for (const auto& [k, _] : map_a) {
            if (std::find(keys.begin(), keys.end(), k) == keys.end()) keys.push_back(k);
        }
        std::sort(keys.begin(), keys.end());
        for (uint32_t k : keys) {
            BVNodeId bv = map_b.count(k) ? map_b.at(k) : get_init(k);
            BVNodeId av = map_a.count(k) ? map_a.at(k) : get_init(k);
            q.checks.push_back({std::string(prefix) + std::to_string(k) + suffix, bv, av,
                                q.ctx.make_binary(BVOp::Ne, bv, av, 1)});
        }
    };
    check_u32_map(st_b.vregs, st_a.vregs, "vreg", "", [&](uint32_t id) { return env.get_vreg_init(q.ctx, id); });
    check_u32_map(st_b.vreg_hi, st_a.vreg_hi, "vreg", ".hi", [&](uint32_t id) { return env.get_vreg_hi_init(q.ctx, id); });

    auto check_slot_map = [&](const auto& map_b, const auto& map_a, const char* prefix, const char* suffix, auto get_init) {
        std::vector<int32_t> keys;
        for (const auto& [k, _] : map_b) keys.push_back(k);
        for (const auto& [k, _] : map_a) {
            if (std::find(keys.begin(), keys.end(), k) == keys.end()) keys.push_back(k);
        }
        std::sort(keys.begin(), keys.end());
        for (int32_t k : keys) {
            BVNodeId bv = map_b.count(k) ? map_b.at(k) : get_init(k);
            BVNodeId av = map_a.count(k) ? map_a.at(k) : get_init(k);
            q.checks.push_back({std::string(prefix) + "[" + std::to_string(k) + "]" + suffix, bv, av,
                                q.ctx.make_binary(BVOp::Ne, bv, av, 1)});
        }
    };
    check_slot_map(st_b.spill_slots, st_a.spill_slots, "spill", "", [&](int32_t s) { return env.get_spill_init(q.ctx, s); });
    check_slot_map(st_b.local_slots, st_a.local_slots, "local", "", [&](int32_t o) { return env.get_local_init(q.ctx, o); });
    check_slot_map(st_b.local_slots_hi, st_a.local_slots_hi, "local", ".hi", [&](int32_t o) { return env.get_local_hi_init(q.ctx, o); });

    // Byte-granular memory comparison catches mixed-size / overlapping stores.
    auto eval_final_byte = [&](const std::vector<Arm64SymMemStore>& stores, BVNodeId byte_addr) {
        BVNodeId v = env.read_init_mem(q.ctx, byte_addr, 1);
        for (const auto& s : stores) {
            const uint32_t nb = std::max<uint32_t>(1u, s.size);
            for (uint32_t b = 0; b < nb; ++b) {
                BVNodeId s_ba = (b == 0) ? s.addr : q.ctx.make_binary(BVOp::Add, s.addr, q.ctx.make_const(b, 64), 64);
                BVNodeId sb = (nb == 1 && q.ctx.width(s.val) == 8) ? s.val : q.ctx.make_extract(s.val, b * 8 + 7, b * 8);
                v = q.ctx.make_ite(q.ctx.make_binary(BVOp::Eq, byte_addr, s_ba, 1), sb, v);
            }
        }
        return v;
    };
    std::vector<BVNodeId> check_byte_addrs;
    for (const auto* side : {&st_b.mem_stores, &st_a.mem_stores}) {
        for (const auto& ms : *side) {
            const uint32_t nb = std::max<uint32_t>(1u, ms.size);
            for (uint32_t b = 0; b < nb; ++b) {
                BVNodeId ba = (b == 0) ? ms.addr : q.ctx.make_binary(BVOp::Add, ms.addr, q.ctx.make_const(b, 64), 64);
                if (std::find(check_byte_addrs.begin(), check_byte_addrs.end(), ba) == check_byte_addrs.end()) {
                    check_byte_addrs.push_back(ba);
                }
            }
        }
    }
    for (BVNodeId ba : check_byte_addrs) {
        BVNodeId bv = eval_final_byte(st_b.mem_stores, ba);
        BVNodeId av = eval_final_byte(st_a.mem_stores, ba);
        q.checks.push_back({"mem_byte", bv, av, q.ctx.make_binary(BVOp::Ne, bv, av, 1)});
    }

    if (check_flags) {
        q.checks.push_back({"N", st_b.nzcv.n, st_a.nzcv.n, q.ctx.make_binary(BVOp::Xor, st_b.nzcv.n, st_a.nzcv.n, 1)});
        q.checks.push_back({"Z", st_b.nzcv.z, st_a.nzcv.z, q.ctx.make_binary(BVOp::Xor, st_b.nzcv.z, st_a.nzcv.z, 1)});
        q.checks.push_back({"C", st_b.nzcv.c, st_a.nzcv.c, q.ctx.make_binary(BVOp::Xor, st_b.nzcv.c, st_a.nzcv.c, 1)});
        q.checks.push_back({"V", st_b.nzcv.v, st_a.nzcv.v, q.ctx.make_binary(BVOp::Xor, st_b.nzcv.v, st_a.nzcv.v, 1)});
    }

    if (st_b.has_cond_branch || st_b.has_uncond_branch || st_b.has_ret || st_b.has_trap ||
        st_a.has_cond_branch || st_a.has_uncond_branch || st_a.has_ret || st_a.has_trap ||
        fallthrough_block_id != UINT32_MAX) {
        BVNodeId tb = compute_block_target_label(q.ctx, st_b, fallthrough_block_id);
        BVNodeId ta = compute_block_target_label(q.ctx, st_a, fallthrough_block_id);
        q.checks.push_back({"branch_target", tb, ta, q.ctx.make_binary(BVOp::Ne, tb, ta, 1)});
    }

    q.total_diff = q.ctx.make_const(0, 1);
    for (const auto& c : q.checks) q.total_diff = q.ctx.make_binary(BVOp::Or, q.total_diff, c.diff, 1);
    return q;
}

std::string format_arm64_block_cex(
    const LirBlock& before, const BuiltArm64BlockQuery& q, const std::vector<uint64_t>& model) {
    std::ostringstream diag;
    diag << "AArch64 LIR equivalence counterexample in block '" << before.name << "': ";
    for (const auto& c : q.checks) {
        if (q.ctx.eval_concrete(c.diff, model) != 0) {
            diag << c.name << " mismatch (before=0x" << std::hex << q.ctx.eval_concrete(c.b_val, model)
                 << ", after=0x" << q.ctx.eval_concrete(c.a_val, model) << std::dec << ")";
            break;
        }
    }
    return diag.str();
}

} // namespace

LirEquivResult verify_arm64_lir_block_equivalence(
    const codegen::LirBlock& before, const codegen::LirBlock& after,
    uint32_t live_out_gpr_mask, uint32_t live_out_vec_mask,
    bool check_flags, uint32_t fallthrough_block_id) {

    BuiltArm64BlockQuery q = build_arm64_lir_block_query(
        before, after, live_out_gpr_mask, live_out_vec_mask, check_flags, fallthrough_block_id, false);
    if (q.early_status != EquivStatus::ProvenEquivalent) {
        return {q.early_status, q.early_diag};
    }
    SolveOutcome solved = solve_nonzero(q.ctx, q.total_diff, 10000);
    if (solved.status == SolveOutcome::Unsat) return {EquivStatus::ProvenEquivalent, {}};
    if (solved.status == SolveOutcome::Unknown) {
        return {EquivStatus::Unknown, "Solver budget exhausted in AArch64 LIR equivalence check"};
    }
    return {EquivStatus::Counterexample, format_arm64_block_cex(before, q, solved.model)};
}

CertifiedLirEquivResult verify_arm64_lir_block_equivalence_certified(
    const codegen::LirBlock& before, const codegen::LirBlock& after,
    uint32_t live_out_gpr_mask, uint32_t live_out_vec_mask,
    bool check_flags, uint32_t fallthrough_block_id,
    const CertifiedMirEquivOptions& opts) {

    using namespace certified_vc_detail;
    CertifiedLirEquivResult out;
    out.constructed_without_rewrites = opts.raw_no_rewrite;

    BuiltArm64BlockQuery q = build_arm64_lir_block_query(
        before, after, live_out_gpr_mask, live_out_vec_mask, check_flags, fallthrough_block_id, opts.raw_no_rewrite);
    if (q.early_status != EquivStatus::ProvenEquivalent) {
        out.equiv = {q.early_status, q.early_diag};
        return out;
    }

    out.query_smt2_sha256 = sha256_string(
        q.ctx.export_smt2(q.total_diff, "AArch64 LIR block certified equivalence query"));
    CertifiedSolveOptions copt = make_certified_solve_opts(opts);
    CertifiedSolveOutcome solved = solve_nonzero_certified(q.ctx, q.total_diff, copt);
    out.used_theory_lowering = solved.used_theory_lowering;

    if (solved.status == SolveOutcome::Sat) {
        out.equiv = {EquivStatus::Counterexample, format_arm64_block_cex(before, q, solved.model)};
        out.cert_kind = solved.cert_kind;
        out.independently_verified = solved.independently_verified;
        return out;
    }
    if (solved.status != SolveOutcome::Unsat || !solved.independently_verified) {
        out.equiv = {EquivStatus::Unknown,
                     solved.diagnostic.empty()
                         ? "Solver budget exhausted or proof unverified in AArch64 LIR block check"
                         : solved.diagnostic};
        return out;
    }

    MirEquivVcRecord rec = build_vc_record(q.ctx, "arm64_lir_block_mismatch", q.total_diff, solved, opts.retain_sat_proof);
    out.proof_steps_checked = rec.proof_steps_checked;
    out.proof_hints_checked = rec.proof_hints_checked;
    out.cert_kind = rec.cert_kind;
    out.vcs.push_back(std::move(rec));
    out.equiv.status = EquivStatus::ProvenEquivalent;
    out.independently_verified = true;
    return out;
}

bool verify_arm64_lir_block_certificate(
    const codegen::LirBlock& before, const codegen::LirBlock& after,
    const CertifiedLirEquivResult& cert,
    uint32_t live_out_gpr_mask, uint32_t live_out_vec_mask,
    bool check_flags, uint32_t fallthrough_block_id,
    const CertifiedMirEquivOptions& opts,
    std::string* err_out) {

    using namespace certified_vc_detail;
    if (cert.equiv.status != EquivStatus::ProvenEquivalent || !cert.independently_verified) {
        return fail_cert(err_out, "certificate does not claim a verified ProvenEquivalent verdict");
    }
    if (cert.constructed_without_rewrites != opts.raw_no_rewrite) {
        return fail_cert(err_out, "certificate raw_no_rewrite flag mismatch");
    }
    BuiltArm64BlockQuery q = build_arm64_lir_block_query(
        before, after, live_out_gpr_mask, live_out_vec_mask, check_flags, fallthrough_block_id, opts.raw_no_rewrite);
    if (q.early_status != EquivStatus::ProvenEquivalent) {
        return fail_cert(err_out, "re-derived AArch64 LIR block query failed: " + q.early_diag);
    }
    const Sha256Digest expected_q = sha256_string(
        q.ctx.export_smt2(q.total_diff, "AArch64 LIR block certified equivalence query"));
    if (cert.query_smt2_sha256 != expected_q) {
        return fail_cert(err_out, "AArch64 LIR block query_smt2_sha256 mismatch");
    }
    if (cert.vcs.size() != 1u) {
        return fail_cert(err_out, "AArch64 LIR block certificate VC count mismatch");
    }
    uint64_t total_steps = 0, total_hints = 0;
    bool expected_theory = false;
    if (!verify_vc_record_zero_sat(q.ctx, "arm64_lir_block_mismatch", q.total_diff, cert.vcs[0],
                                   total_steps, total_hints, expected_theory, err_out)) {
        return false;
    }
    if (cert.cert_kind != aggregate_vc_cert_kind(cert.vcs) ||
        cert.used_theory_lowering != expected_theory ||
        cert.proof_steps_checked != total_steps || cert.proof_hints_checked != total_hints) {
        return fail_cert(err_out, "AArch64 LIR block certificate aggregate metadata mismatch");
    }
    return true;
}

LirEquivResult verify_arm64_lir_function_equivalence(
    const codegen::LirFunction& before, const codegen::LirFunction& after) {

    if (before.blocks.size() != after.blocks.size()) {
        return {EquivStatus::Counterexample, "Block count mismatch between before and after LirFunction"};
    }
    LirEquivResult first_unknown{EquivStatus::ProvenEquivalent, {}};
    LirEquivResult first_unsupported{EquivStatus::ProvenEquivalent, {}};
    bool has_unknown = false;
    bool has_unsupported = false;
    for (size_t i = 0; i < before.blocks.size(); ++i) {
        if (before.blocks[i]->id != after.blocks[i]->id) {
            return {EquivStatus::Counterexample, "Block ID mismatch between before and after LirFunction"};
        }
        uint32_t fallthrough_id = (i + 1 < before.blocks.size()) ? before.blocks[i + 1]->id : UINT32_MAX;
        bool check_flags = are_flags_live_out_of_block(before, i) || are_flags_live_out_of_block(after, i);
        LirEquivResult blk_res = verify_arm64_lir_block_equivalence(
            *before.blocks[i], *after.blocks[i],
            kArm64AllGprsAndSpMask, kArm64AllVecMask, check_flags, fallthrough_id);
        if (blk_res.status == EquivStatus::Counterexample) return blk_res;
        if (blk_res.status == EquivStatus::Unknown && !has_unknown) {
            has_unknown = true;
            first_unknown = blk_res;
        } else if (blk_res.status == EquivStatus::Unsupported && !has_unsupported) {
            has_unsupported = true;
            first_unsupported = blk_res;
        }
    }
    if (has_unknown) return first_unknown;
    if (has_unsupported) return first_unsupported;
    return {EquivStatus::ProvenEquivalent, {}};
}

CertifiedLirEquivResult verify_arm64_lir_function_equivalence_certified(
    const codegen::LirFunction& before,
    const codegen::LirFunction& after,
    const CertifiedMirEquivOptions& opts) {

    using namespace certified_vc_detail;
    CertifiedLirEquivResult out;
    out.constructed_without_rewrites = opts.raw_no_rewrite;
    if (before.blocks.size() != after.blocks.size()) {
        out.equiv = {EquivStatus::Counterexample, "Block count mismatch between before and after LirFunction"};
        return out;
    }
    if (before.blocks.empty()) {
        out.equiv = {EquivStatus::ProvenEquivalent, {}};
        out.cert_kind = ProofCertificateKind::ConstantFalse;
        out.independently_verified = true;
        return out;
    }
    Sha256 fn_q_hash;
    fn_q_hash.update("BRASS-ARM64-LIR-FN-CERT-V1");
    fn_q_hash.update_u64_le(before.blocks.size());
    for (size_t i = 0; i < before.blocks.size(); ++i) {
        if (before.blocks[i]->id != after.blocks[i]->id) {
            out.equiv = {EquivStatus::Counterexample, "Block ID mismatch between before and after LirFunction"};
            return out;
        }
        uint32_t fallthrough_id = (i + 1 < before.blocks.size()) ? before.blocks[i + 1]->id : UINT32_MAX;
        bool check_flags = are_flags_live_out_of_block(before, i) || are_flags_live_out_of_block(after, i);
        CertifiedLirEquivResult blk_res = verify_arm64_lir_block_equivalence_certified(
            *before.blocks[i], *after.blocks[i], kArm64AllGprsAndSpMask, kArm64AllVecMask,
            check_flags, fallthrough_id, opts);
        if (!blk_res.is_equivalent()) return blk_res;
        fn_q_hash.update(blk_res.query_smt2_sha256.bytes);
        out.used_theory_lowering = out.used_theory_lowering || blk_res.used_theory_lowering;
        out.proof_steps_checked += blk_res.proof_steps_checked;
        out.proof_hints_checked += blk_res.proof_hints_checked;
        for (auto& rec : blk_res.vcs) {
            rec.vc_name = "block_" + std::to_string(i) + "." + rec.vc_name;
            out.vcs.push_back(std::move(rec));
        }
    }
    out.query_smt2_sha256 = fn_q_hash.finish();
    out.equiv = {EquivStatus::ProvenEquivalent, {}};
    out.cert_kind = aggregate_vc_cert_kind(out.vcs);
    out.independently_verified = !out.vcs.empty();
    return out;
}

bool verify_arm64_lir_function_certificate(
    const codegen::LirFunction& before,
    const codegen::LirFunction& after,
    const CertifiedLirEquivResult& cert,
    const CertifiedMirEquivOptions& opts,
    std::string* err_out) {

    using namespace certified_vc_detail;
    if (cert.equiv.status != EquivStatus::ProvenEquivalent || !cert.independently_verified) {
        return fail_cert(err_out, "certificate does not claim a verified ProvenEquivalent verdict");
    }
    if (cert.constructed_without_rewrites != opts.raw_no_rewrite) {
        return fail_cert(err_out, "certificate raw_no_rewrite flag mismatch");
    }
    if (before.blocks.size() != after.blocks.size()) {
        return fail_cert(err_out, "AArch64 LIR function block count mismatch");
    }
    if (before.blocks.empty()) {
        if (!cert.vcs.empty() || cert.cert_kind != ProofCertificateKind::ConstantFalse ||
            cert.query_smt2_sha256 != Sha256Digest{} || cert.used_theory_lowering ||
            cert.proof_steps_checked != 0 || cert.proof_hints_checked != 0) {
            return fail_cert(err_out, "empty AArch64 LIR function certificate mismatch");
        }
        return true;
    }
    if (cert.vcs.size() != before.blocks.size()) {
        return fail_cert(err_out, "AArch64 LIR function certificate VC count mismatch");
    }

    Sha256 fn_q_hash;
    fn_q_hash.update("BRASS-ARM64-LIR-FN-CERT-V1");
    fn_q_hash.update_u64_le(before.blocks.size());

    uint64_t total_steps = 0;
    uint64_t total_hints = 0;
    bool expected_theory = false;

    for (size_t i = 0; i < before.blocks.size(); ++i) {
        if (before.blocks[i]->id != after.blocks[i]->id) {
            return fail_cert(err_out, "AArch64 LIR function block ID mismatch at block " + std::to_string(i));
        }
        const std::string expected_name = "block_" + std::to_string(i) + ".arm64_lir_block_mismatch";
        if (cert.vcs[i].vc_name != expected_name) {
            return fail_cert(err_out, "AArch64 LIR function VC name mismatch: expected " + expected_name +
                                      ", got " + cert.vcs[i].vc_name);
        }
        const uint32_t fallthrough_id =
            (i + 1 < before.blocks.size()) ? before.blocks[i + 1]->id : UINT32_MAX;
        const bool check_flags =
            are_flags_live_out_of_block(before, i) || are_flags_live_out_of_block(after, i);
        BuiltArm64BlockQuery q = build_arm64_lir_block_query(
            *before.blocks[i], *after.blocks[i], kArm64AllGprsAndSpMask, kArm64AllVecMask,
            check_flags, fallthrough_id, opts.raw_no_rewrite);
        if (q.early_status != EquivStatus::ProvenEquivalent) {
            return fail_cert(err_out, "re-derived AArch64 LIR block query failed at block " +
                                      std::to_string(i) + ": " + q.early_diag);
        }
        const Sha256Digest blk_q = sha256_string(
            q.ctx.export_smt2(q.total_diff, "AArch64 LIR block certified equivalence query"));
        fn_q_hash.update(blk_q.bytes);

        if (!verify_vc_record_zero_sat(q.ctx, expected_name, q.total_diff, cert.vcs[i],
                                       total_steps, total_hints, expected_theory, err_out)) {
            return false;
        }
    }

    if (cert.query_smt2_sha256 != fn_q_hash.finish()) {
        return fail_cert(err_out, "AArch64 LIR function query_smt2_sha256 mismatch");
    }
    if (cert.cert_kind != aggregate_vc_cert_kind(cert.vcs) ||
        cert.used_theory_lowering != expected_theory ||
        cert.proof_steps_checked != total_steps || cert.proof_hints_checked != total_hints) {
        return fail_cert(err_out, "AArch64 LIR function certificate aggregate metadata mismatch");
    }
    return true;
}

LirEquivResult verify_arm64_peephole(const codegen::LirFunction& fn) {
    LirFunction copy = clone_and_peephole_arm64(fn);
    return verify_arm64_lir_function_equivalence(fn, copy);
}

CertifiedLirEquivResult verify_arm64_peephole_certified(
    const codegen::LirFunction& fn,
    const CertifiedMirEquivOptions& opts) {
    LirFunction copy = clone_and_peephole_arm64(fn);
    return verify_arm64_lir_function_equivalence_certified(fn, copy, opts);
}

bool verify_arm64_peephole_certificate(
    const codegen::LirFunction& fn,
    const CertifiedLirEquivResult& cert,
    const CertifiedMirEquivOptions& opts,
    std::string* err_out) {
    LirFunction copy = clone_and_peephole_arm64(fn);
    return verify_arm64_lir_function_certificate(fn, copy, cert, opts, err_out);
}

LirEquivResult verify_arm64_ccmp_chain(
    bool first_is_64, bool first_is_cmn,
    const codegen::LirOperand& first_lhs, const codegen::LirOperand& first_rhs,
    const Arm64CcmpStep& ccmp_step, aarch64::Condition final_cond,
    bool expect_and_conjunction, aarch64::Condition first_cond, aarch64::Condition second_cond) {

    BVContext ctx;
    Arm64InitEnv env;
    env.init_defaults(ctx);

    auto eval_op = [&](const LirOperand& op, uint32_t w) -> BVNodeId {
        if (op.is_preg() && op.preg_val.is_gpr()) {
            if (op.preg_val.code == static_cast<uint8_t>(aarch64::GPR::XZR)) return ctx.make_const(0, w);
            BVNodeId g = env.gpr_init[op.preg_val.code & 31u];
            return (w == 64) ? g : ctx.make_extract(g, 31, 0);
        }
        if (op.is_vreg()) {
            BVNodeId v = env.get_vreg_init(ctx, op.vreg_val.id);
            return (w == 64) ? v : ctx.make_extract(v, 31, 0);
        }
        if (op.is_imm_int()) return ctx.make_const(static_cast<uint64_t>(op.imm_int), w);
        return ctx.make_const(0, w);
    };

    uint32_t w1 = first_is_64 ? 64 : 32, w2 = ccmp_step.is_64 ? 64 : 32;
    BVNodeId a1 = eval_op(first_lhs, w1), b1 = eval_op(first_rhs, w1);
    BVNodeId a2 = eval_op(ccmp_step.lhs, w2), b2 = eval_op(ccmp_step.rhs, w2);
    Arm64NzcvState flags1{}, cmp2_flags{};
    if (first_is_cmn) set_arm64_adds_flags(ctx, flags1, a1, b1, ctx.make_binary(BVOp::Add, a1, b1, w1), w1);
    else              set_arm64_subs_flags(ctx, flags1, a1, b1, ctx.make_binary(BVOp::Sub, a1, b1, w1), w1);
    if (ccmp_step.is_cmn) set_arm64_adds_flags(ctx, cmp2_flags, a2, b2, ctx.make_binary(BVOp::Add, a2, b2, w2), w2);
    else                  set_arm64_subs_flags(ctx, cmp2_flags, a2, b2, ctx.make_binary(BVOp::Sub, a2, b2, w2), w2);

    BVNodeId c1_expected = eval_arm64_cond(ctx, flags1, first_cond);
    BVNodeId c2_expected = eval_arm64_cond(ctx, cmp2_flags, second_cond);
    BVNodeId spec_bool = expect_and_conjunction
        ? ctx.make_binary(BVOp::And, c1_expected, c2_expected, 1)
        : ctx.make_binary(BVOp::Or, c1_expected, c2_expected, 1);

    BVNodeId gate = eval_arm64_cond(ctx, flags1, ccmp_step.cond);
    Arm64NzcvState ccmp_out{};
    ccmp_out.n = ctx.make_ite(gate, cmp2_flags.n, ctx.make_const((ccmp_step.nzcv_imm >> 3) & 1u, 1));
    ccmp_out.z = ctx.make_ite(gate, cmp2_flags.z, ctx.make_const((ccmp_step.nzcv_imm >> 2) & 1u, 1));
    ccmp_out.c = ctx.make_ite(gate, cmp2_flags.c, ctx.make_const((ccmp_step.nzcv_imm >> 1) & 1u, 1));
    ccmp_out.v = ctx.make_ite(gate, cmp2_flags.v, ctx.make_const(ccmp_step.nzcv_imm & 1u, 1));

    BVNodeId ccmp_bool = eval_arm64_cond(ctx, ccmp_out, final_cond);
    BVNodeId diff = ctx.make_binary(BVOp::Xor, spec_bool, ccmp_bool, 1);

    SolveOutcome solved = solve_nonzero(ctx, diff, 10000);
    if (solved.status == SolveOutcome::Unsat) return {EquivStatus::ProvenEquivalent, {}};
    if (solved.status == SolveOutcome::Unknown) {
        return {EquivStatus::Unknown, "Solver budget exhausted in AArch64 CCMP equivalence check"};
    }

    std::ostringstream diag;
    diag << "AArch64 CCMP equivalence counterexample: expected="
         << ctx.eval_concrete(spec_bool, solved.model)
         << ", ccmp=" << ctx.eval_concrete(ccmp_bool, solved.model);
    return {EquivStatus::Counterexample, diag.str()};
}

} // namespace brass::verify
