#include <brass/verify/smt_equiv.hpp>
#include "bv_solver.hpp"
#include "certified_vc_internal.hpp"
#include "lir_sym_exec_x64.hpp"
#include <brass/codegen/lir.hpp>
#include <brass/codegen/lir_flags.hpp>
#include <brass/codegen/peephole.hpp>
#include <algorithm>
#include <deque>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace brass::verify {

using namespace brass::codegen;
using namespace x64_lir_detail;

namespace {

struct BuiltLirBlockQuery {
    explicit BuiltLirBlockQuery(bool raw_no_rewrite = false) : ctx(raw_no_rewrite) {}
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

BuiltLirBlockQuery build_x64_lir_block_query(
    const codegen::LirBlock& before,
    const codegen::LirBlock& after,
    uint16_t live_out_gpr_mask,
    uint16_t live_out_xmm_mask,
    bool check_flags,
    uint32_t fallthrough_block_id,
    bool raw_no_rewrite = false) {

    BuiltLirBlockQuery q(raw_no_rewrite);
    LirInitEnv env;
    env.init_defaults(q.ctx);

    LirExecState st_b = execute_x64_lir_block(q.ctx, before, env, "b_");
    if (!st_b.supported) {
        q.early_status = EquivStatus::Unsupported;
        q.early_diag = st_b.error_msg;
        return q;
    }
    LirExecState st_a = execute_x64_lir_block(q.ctx, after, env, "a_");
    if (!st_a.supported) {
        q.early_status = EquivStatus::Unsupported;
        q.early_diag = st_a.error_msg;
        return q;
    }

    for (uint8_t i = 0; i < 16; ++i) {
        if (live_out_gpr_mask & (1u << i)) {
            auto g = static_cast<x64::GPR>(i);
            q.checks.push_back({std::string(x64::to_string(g, x64::OperandSize::Qword)), st_b.gpr[i], st_a.gpr[i],
                                q.ctx.make_binary(BVOp::Ne, st_b.gpr[i], st_a.gpr[i], 1)});
        }
        if (live_out_xmm_mask & (1u << i)) {
            std::string xn(x64::to_string(static_cast<x64::XMM>(i)));
            q.checks.push_back({xn + ".lo", st_b.xmm_lo[i], st_a.xmm_lo[i], q.ctx.make_binary(BVOp::Ne, st_b.xmm_lo[i], st_a.xmm_lo[i], 1)});
            q.checks.push_back({xn + ".hi", st_b.xmm_hi[i], st_a.xmm_hi[i], q.ctx.make_binary(BVOp::Ne, st_b.xmm_hi[i], st_a.xmm_hi[i], 1)});
        }
    }

    // Check the sorted UNION of all vregs defined on either side (missing side
    // reads its initial symbolic value, preventing one-sided clobber blind spots
    // and ensuring deterministic SMT2/CNF hashes across runs).
    std::vector<uint32_t> all_vregs;
    for (const auto& [vid, _] : st_b.vregs) all_vregs.push_back(vid);
    for (const auto& [vid, _] : st_a.vregs) {
        if (std::find(all_vregs.begin(), all_vregs.end(), vid) == all_vregs.end()) {
            all_vregs.push_back(vid);
        }
    }
    std::sort(all_vregs.begin(), all_vregs.end());
    for (uint32_t vid : all_vregs) {
        BVNodeId bv = st_b.vregs.count(vid) ? st_b.vregs[vid] : env.get_vreg_init(q.ctx, vid);
        BVNodeId av = st_a.vregs.count(vid) ? st_a.vregs[vid] : env.get_vreg_init(q.ctx, vid);
        BVNodeId d = q.ctx.make_binary(BVOp::Ne, bv, av, 1);
        q.checks.push_back({"vreg" + std::to_string(vid), bv, av, d});
    }

    std::vector<int32_t> all_spills;
    for (const auto& [slot, _] : st_b.spill_slots) all_spills.push_back(slot);
    for (const auto& [slot, _] : st_a.spill_slots) {
        if (std::find(all_spills.begin(), all_spills.end(), slot) == all_spills.end()) {
            all_spills.push_back(slot);
        }
    }
    std::sort(all_spills.begin(), all_spills.end());
    for (int32_t slot : all_spills) {
        BVNodeId bv = st_b.spill_slots.count(slot) ? st_b.spill_slots[slot] : env.get_spill_init(q.ctx, slot);
        BVNodeId av = st_a.spill_slots.count(slot) ? st_a.spill_slots[slot] : env.get_spill_init(q.ctx, slot);
        BVNodeId d = q.ctx.make_binary(BVOp::Ne, bv, av, 1);
        q.checks.push_back({"spill[" + std::to_string(slot) + "]", bv, av, d});
    }

    // Check sorted union of local stack slots written on either side.
    std::vector<int32_t> all_locals;
    for (const auto& [slot, _] : st_b.local_slots) all_locals.push_back(slot);
    for (const auto& [slot, _] : st_a.local_slots) {
        if (std::find(all_locals.begin(), all_locals.end(), slot) == all_locals.end()) {
            all_locals.push_back(slot);
        }
    }
    std::sort(all_locals.begin(), all_locals.end());
    for (int32_t slot : all_locals) {
        BVNodeId bv = st_b.local_slots.count(slot) ? st_b.local_slots[slot] : env.get_local_init(q.ctx, slot);
        BVNodeId av = st_a.local_slots.count(slot) ? st_a.local_slots[slot] : env.get_local_init(q.ctx, slot);
        BVNodeId d = q.ctx.make_binary(BVOp::Ne, bv, av, 1);
        q.checks.push_back({"local[" + std::to_string(slot) + "]", bv, av, d});
    }

    // Byte-granular memory comparison catches mixed-size / overlapping stores.
    auto eval_final_byte = [&](const std::vector<LirSymMemStore>& stores, BVNodeId byte_addr) {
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
        q.checks.push_back({"ZF", st_b.flags.zf, st_a.flags.zf, q.ctx.make_binary(BVOp::Xor, st_b.flags.zf, st_a.flags.zf, 1)});
        q.checks.push_back({"SF", st_b.flags.sf, st_a.flags.sf, q.ctx.make_binary(BVOp::Xor, st_b.flags.sf, st_a.flags.sf, 1)});
        q.checks.push_back({"OF", st_b.flags.of, st_a.flags.of, q.ctx.make_binary(BVOp::Xor, st_b.flags.of, st_a.flags.of, 1)});
        q.checks.push_back({"CF", st_b.flags.cf, st_a.flags.cf, q.ctx.make_binary(BVOp::Xor, st_b.flags.cf, st_a.flags.cf, 1)});
        q.checks.push_back({"PF", st_b.flags.pf, st_a.flags.pf, q.ctx.make_binary(BVOp::Xor, st_b.flags.pf, st_a.flags.pf, 1)});
    }

    if (st_b.has_branch || st_a.has_branch || fallthrough_block_id != UINT32_MAX) {
        auto target_of = [&](const LirExecState& st) -> BVNodeId {
            uint32_t ft = (st.fallthrough_label != UINT32_MAX) ? st.fallthrough_label : fallthrough_block_id;
            BVNodeId ft_node = q.ctx.make_const(ft, 32);
            return st.has_branch ? q.ctx.make_ite(st.branch_taken, q.ctx.make_const(st.taken_label, 32), ft_node) : ft_node;
        };
        BVNodeId tb = target_of(st_b), ta = target_of(st_a);
        q.checks.push_back({"branch_target", tb, ta, q.ctx.make_binary(BVOp::Ne, tb, ta, 1)});
    }

    q.total_diff = q.ctx.make_const(0, 1);
    for (const auto& c : q.checks) {
        q.total_diff = q.ctx.make_binary(BVOp::Or, q.total_diff, c.diff, 1);
    }
    return q;
}

std::string format_lir_counterexample(
    const codegen::LirBlock& before,
    const BuiltLirBlockQuery& q,
    const std::vector<uint64_t>& model) {
    std::ostringstream diag;
    diag << "x64 LIR equivalence counterexample in block '" << before.name << "': ";
    for (const auto& c : q.checks) {
        if (q.ctx.eval_concrete(c.diff, model) != 0) {
            uint64_t bv = q.ctx.eval_concrete(c.b_val, model);
            uint64_t av = q.ctx.eval_concrete(c.a_val, model);
            diag << c.name << " mismatch (before=0x" << std::hex << bv
                 << ", after=0x" << av << std::dec << ")";
            break;
        }
    }
    return diag.str();
}

LirFunction clone_and_peephole_x64(const LirFunction& fn) {
    LirFunction copy;
    copy.name = fn.name;
    copy.return_type = fn.return_type;
    copy.calling_conv = fn.calling_conv;
    copy.vreg_table = fn.vreg_table;
    copy.frame = fn.frame;
    copy.resume_entries = fn.resume_entries;
    copy.reserved_gprs = fn.reserved_gprs;
    copy.forced_saved_gprs = fn.forced_saved_gprs;

    std::unordered_map<uint32_t, LirBlock*> id_map;
    for (const auto& blk : fn.blocks) {
        auto cloned = std::make_unique<LirBlock>(blk->id, blk->name);
        cloned->loop_depth = blk->loop_depth;
        cloned->is_landing_pad = blk->is_landing_pad;
        for (const auto& inst : blk->instructions) {
            if (inst) cloned->append_inst(std::make_unique<LirInst>(*inst));
        }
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

} // namespace

LirEquivResult verify_x64_lir_block_equivalence(
    const codegen::LirBlock& before,
    const codegen::LirBlock& after,
    uint16_t live_out_gpr_mask,
    uint16_t live_out_xmm_mask,
    bool check_flags,
    uint32_t fallthrough_block_id) {

    LirEquivResult res;
    BuiltLirBlockQuery q = build_x64_lir_block_query(
        before, after, live_out_gpr_mask, live_out_xmm_mask, check_flags, fallthrough_block_id, false);
    if (q.early_status != EquivStatus::ProvenEquivalent) {
        res.status = q.early_status;
        res.diagnostic = q.early_diag;
        return res;
    }

    SolveOutcome solved = solve_nonzero(q.ctx, q.total_diff, 10000);
    if (solved.status == SolveOutcome::Unsat) {
        res.status = EquivStatus::ProvenEquivalent;
        return res;
    }
    if (solved.status == SolveOutcome::Unknown) {
        res.status = EquivStatus::Unknown;
        res.diagnostic = "Solver budget exhausted in LIR equivalence check";
        return res;
    }
    res.status = EquivStatus::Counterexample;
    res.diagnostic = format_lir_counterexample(before, q, solved.model);
    return res;
}

CertifiedLirEquivResult verify_x64_lir_block_equivalence_certified(
    const codegen::LirBlock& before,
    const codegen::LirBlock& after,
    uint16_t live_out_gpr_mask,
    uint16_t live_out_xmm_mask,
    bool check_flags,
    uint32_t fallthrough_block_id,
    const CertifiedMirEquivOptions& opts) {

    using namespace certified_vc_detail;
    CertifiedLirEquivResult out;
    out.constructed_without_rewrites = opts.raw_no_rewrite;

    BuiltLirBlockQuery q = build_x64_lir_block_query(
        before, after, live_out_gpr_mask, live_out_xmm_mask, check_flags, fallthrough_block_id, opts.raw_no_rewrite);
    if (q.early_status != EquivStatus::ProvenEquivalent) {
        out.equiv.status = q.early_status;
        out.equiv.diagnostic = q.early_diag;
        return out;
    }

    out.query_smt2_sha256 = sha256_string(
        q.ctx.export_smt2(q.total_diff, "x64 LIR block certified equivalence query"));
    CertifiedSolveOptions copt = make_certified_solve_opts(opts);
    CertifiedSolveOutcome solved = solve_nonzero_certified(q.ctx, q.total_diff, copt);
    out.used_theory_lowering = solved.used_theory_lowering;

    if (solved.status == SolveOutcome::Sat) {
        out.equiv.status = EquivStatus::Counterexample;
        out.equiv.diagnostic = format_lir_counterexample(before, q, solved.model);
        out.cert_kind = solved.cert_kind;
        out.independently_verified = solved.independently_verified;
        return out;
    }
    if (solved.status != SolveOutcome::Unsat || !solved.independently_verified) {
        out.equiv.status = EquivStatus::Unknown;
        out.equiv.diagnostic = solved.diagnostic.empty()
            ? "Solver budget exhausted or proof unverified in x64 LIR block check"
            : solved.diagnostic;
        return out;
    }

    MirEquivVcRecord rec = build_vc_record(q.ctx, "lir_block_mismatch", q.total_diff, solved, opts.retain_sat_proof);
    out.proof_steps_checked = rec.proof_steps_checked;
    out.proof_hints_checked = rec.proof_hints_checked;
    out.cert_kind = rec.cert_kind;
    out.vcs.push_back(std::move(rec));
    out.equiv.status = EquivStatus::ProvenEquivalent;
    out.independently_verified = true;
    return out;
}

bool verify_x64_lir_block_certificate(
    const codegen::LirBlock& before,
    const codegen::LirBlock& after,
    const CertifiedLirEquivResult& cert,
    uint16_t live_out_gpr_mask,
    uint16_t live_out_xmm_mask,
    bool check_flags,
    uint32_t fallthrough_block_id,
    const CertifiedMirEquivOptions& opts,
    std::string* err_out) {

    using namespace certified_vc_detail;
    if (cert.equiv.status != EquivStatus::ProvenEquivalent || !cert.independently_verified) {
        return fail_cert(err_out, "certificate does not claim a verified ProvenEquivalent verdict");
    }
    if (cert.constructed_without_rewrites != opts.raw_no_rewrite) {
        return fail_cert(err_out, "certificate raw_no_rewrite flag mismatch");
    }
    BuiltLirBlockQuery q = build_x64_lir_block_query(
        before, after, live_out_gpr_mask, live_out_xmm_mask, check_flags, fallthrough_block_id, opts.raw_no_rewrite);
    if (q.early_status != EquivStatus::ProvenEquivalent) {
        return fail_cert(err_out, "re-derived x64 LIR block query failed: " + q.early_diag);
    }
    const Sha256Digest expected_q = sha256_string(
        q.ctx.export_smt2(q.total_diff, "x64 LIR block certified equivalence query"));
    if (cert.query_smt2_sha256 != expected_q) {
        return fail_cert(err_out, "x64 LIR block query_smt2_sha256 mismatch");
    }
    if (cert.vcs.size() != 1u) {
        return fail_cert(err_out, "x64 LIR block certificate VC count mismatch");
    }
    uint64_t total_steps = 0, total_hints = 0;
    bool expected_theory = false;
    if (!verify_vc_record_zero_sat(q.ctx, "lir_block_mismatch", q.total_diff, cert.vcs[0],
                                   total_steps, total_hints, expected_theory, err_out)) {
        return false;
    }
    if (cert.cert_kind != aggregate_vc_cert_kind(cert.vcs)) {
        return fail_cert(err_out, "x64 LIR block aggregate cert_kind mismatch");
    }
    if (cert.used_theory_lowering != expected_theory) {
        return fail_cert(err_out, "x64 LIR block used_theory_lowering mismatch");
    }
    if (cert.proof_steps_checked != total_steps || cert.proof_hints_checked != total_hints) {
        return fail_cert(err_out, "x64 LIR block proof step/hint count mismatch");
    }
    return true;
}

// Transitive multi-hop CFG flag liveness: walk successors through flag-preserving
// blocks until a block reads flags (live) or kills flags (dead on that path).
static bool are_x64_flags_live_out_of_block(const LirFunction& fn, size_t block_idx) noexcept {
    if (block_idx >= fn.blocks.size()) return false;
    std::deque<const LirBlock*> worklist;
    std::unordered_set<const LirBlock*> visited;
    for (const LirBlock* succ : fn.blocks[block_idx]->successors) {
        if (succ && visited.insert(succ).second) worklist.push_back(succ);
    }
    while (!worklist.empty()) {
        const LirBlock* cur = worklist.front();
        worklist.pop_front();
        bool killed = false;
        for (const auto& inst : cur->instructions) {
            if (!inst) continue;
            if (lir_reads_flags(*inst, Arch::x64)) return true;
            if (lir_kills_flags(*inst, Arch::x64)) { killed = true; break; }
        }
        if (!killed) {
            for (const LirBlock* next : cur->successors) {
                if (next && visited.insert(next).second) worklist.push_back(next);
            }
        }
    }
    return false;
}

LirEquivResult verify_x64_lir_function_equivalence(
    const codegen::LirFunction& before, const codegen::LirFunction& after) {

    if (before.blocks.size() != after.blocks.size()) {
        return {EquivStatus::Counterexample, "Block count mismatch between before and after LirFunction"};
    }
    for (size_t i = 0; i < before.blocks.size(); ++i) {
        uint32_t fallthrough_id = (i + 1 < before.blocks.size()) ? before.blocks[i + 1]->id : UINT32_MAX;
        bool check_flags = are_x64_flags_live_out_of_block(before, i) || are_x64_flags_live_out_of_block(after, i);
        LirEquivResult blk_res = verify_x64_lir_block_equivalence(
            *before.blocks[i], *after.blocks[i], 0xFFFF, 0xFFFF, check_flags, fallthrough_id);
        if (blk_res.status != EquivStatus::ProvenEquivalent) return blk_res;
    }
    return {EquivStatus::ProvenEquivalent, {}};
}

CertifiedLirEquivResult verify_x64_lir_function_equivalence_certified(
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
    fn_q_hash.update("BRASS-X64-LIR-FN-CERT-V1");
    fn_q_hash.update_u64_le(before.blocks.size());
    for (size_t i = 0; i < before.blocks.size(); ++i) {
        if (before.blocks[i]->id != after.blocks[i]->id) {
            out.equiv = {EquivStatus::Counterexample, "Block ID mismatch between before and after LirFunction"};
            return out;
        }
        uint32_t fallthrough_id = (i + 1 < before.blocks.size()) ? before.blocks[i + 1]->id : UINT32_MAX;
        bool check_flags = are_x64_flags_live_out_of_block(before, i) || are_x64_flags_live_out_of_block(after, i);
        CertifiedLirEquivResult blk_res = verify_x64_lir_block_equivalence_certified(
            *before.blocks[i], *after.blocks[i], 0xFFFF, 0xFFFF, check_flags, fallthrough_id, opts);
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

bool verify_x64_lir_function_certificate(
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
        return fail_cert(err_out, "x64 LIR function block count mismatch");
    }
    if (before.blocks.empty()) {
        if (!cert.vcs.empty() || cert.cert_kind != ProofCertificateKind::ConstantFalse) {
            return fail_cert(err_out, "empty x64 LIR function certificate mismatch");
        }
        return true;
    }
    if (cert.vcs.size() != before.blocks.size()) {
        return fail_cert(err_out, "x64 LIR function certificate VC count mismatch");
    }

    Sha256 fn_q_hash;
    fn_q_hash.update("BRASS-X64-LIR-FN-CERT-V1");
    fn_q_hash.update_u64_le(before.blocks.size());

    uint64_t total_steps = 0;
    uint64_t total_hints = 0;
    bool expected_theory = false;

    for (size_t i = 0; i < before.blocks.size(); ++i) {
        if (before.blocks[i]->id != after.blocks[i]->id) {
            return fail_cert(err_out, "x64 LIR function block ID mismatch at block " + std::to_string(i));
        }
        const std::string expected_name = "block_" + std::to_string(i) + ".lir_block_mismatch";
        if (cert.vcs[i].vc_name != expected_name) {
            return fail_cert(err_out, "x64 LIR function VC name mismatch: expected " + expected_name +
                                      ", got " + cert.vcs[i].vc_name);
        }
        const uint32_t fallthrough_id =
            (i + 1 < before.blocks.size()) ? before.blocks[i + 1]->id : UINT32_MAX;
        const bool check_flags =
            are_x64_flags_live_out_of_block(before, i) || are_x64_flags_live_out_of_block(after, i);
        BuiltLirBlockQuery q = build_x64_lir_block_query(
            *before.blocks[i], *after.blocks[i], 0xFFFF, 0xFFFF, check_flags, fallthrough_id,
            opts.raw_no_rewrite);
        if (q.early_status != EquivStatus::ProvenEquivalent) {
            return fail_cert(err_out, "re-derived x64 LIR block query failed at block " +
                                      std::to_string(i) + ": " + q.early_diag);
        }
        const Sha256Digest blk_q = sha256_string(
            q.ctx.export_smt2(q.total_diff, "x64 LIR block certified equivalence query"));
        fn_q_hash.update(blk_q.bytes);

        if (!verify_vc_record_zero_sat(q.ctx, expected_name, q.total_diff, cert.vcs[i],
                                       total_steps, total_hints, expected_theory, err_out)) {
            return false;
        }
    }

    if (cert.query_smt2_sha256 != fn_q_hash.finish()) {
        return fail_cert(err_out, "x64 LIR function query_smt2_sha256 mismatch");
    }
    if (cert.cert_kind != aggregate_vc_cert_kind(cert.vcs)) {
        return fail_cert(err_out, "x64 LIR function aggregate cert_kind mismatch");
    }
    if (cert.used_theory_lowering != expected_theory) {
        return fail_cert(err_out, "x64 LIR function used_theory_lowering mismatch");
    }
    if (cert.proof_steps_checked != total_steps || cert.proof_hints_checked != total_hints) {
        return fail_cert(err_out, "x64 LIR function proof step/hint count mismatch");
    }
    return true;
}

LirEquivResult verify_x64_peephole(const codegen::LirFunction& fn) {
    LirFunction copy = clone_and_peephole_x64(fn);
    return verify_x64_lir_function_equivalence(fn, copy);
}

CertifiedLirEquivResult verify_x64_peephole_certified(
    const codegen::LirFunction& fn,
    const CertifiedMirEquivOptions& opts) {
    LirFunction copy = clone_and_peephole_x64(fn);
    return verify_x64_lir_function_equivalence_certified(fn, copy, opts);
}

bool verify_x64_peephole_certificate(
    const codegen::LirFunction& fn,
    const CertifiedLirEquivResult& cert,
    const CertifiedMirEquivOptions& opts,
    std::string* err_out) {
    LirFunction copy = clone_and_peephole_x64(fn);
    return verify_x64_lir_function_certificate(fn, copy, cert, opts, err_out);
}

} // namespace brass::verify
