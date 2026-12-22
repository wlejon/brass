#include "test_framework.hpp"

#include <brass/codegen/emit_context.hpp>
#include <brass/codegen/linear_scan.hpp>
#include <brass/codegen/live_range.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/parser.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/target/aarch64/aarch64_emit.hpp>
#include <brass/target/aarch64/aarch64_isel.hpp>
#include <brass/target/calling_conv.hpp>
#include <brass/target/target.hpp>
#include <brass/target/x64/x64_isel.hpp>
#include <brass/verify/pipeline_tv.hpp>
#include <brass/verify/regalloc_verify.hpp>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

using namespace brass;
using namespace brass::codegen;
using namespace brass::verify;

namespace {

std::unique_ptr<Module> parse_verified_mir(std::string_view src) {
    DiagnosticReporter diag;
    auto mod = parse_module(src, &diag, "<deopt_stackmap_test>");
    if (!mod || diag.has_errors()) std::cerr << "MIR parse diag:\n" << diag.format_all() << "\n";
    REQUIRE(mod != nullptr);
    REQUIRE(!diag.has_errors());
    if (!verify_module(*mod, &diag) || diag.has_errors()) std::cerr << "MIR verify diag:\n" << diag.format_all() << "\n";
    REQUIRE(!diag.has_errors());
    return mod;
}

std::unique_ptr<LirFunction> clone_lir(const LirFunction& fn) {
    auto copy = std::make_unique<LirFunction>();
    copy->name = fn.name;
    copy->return_type = fn.return_type;
    copy->calling_conv = fn.calling_conv;
    copy->vreg_table = fn.vreg_table;
    copy->frame = fn.frame;
    copy->resume_entries = fn.resume_entries;
    copy->reserved_gprs = fn.reserved_gprs;
    copy->forced_saved_gprs = fn.forced_saved_gprs;
    copy->pinned_constants = fn.pinned_constants;
    copy->clear_dead_roots_at_calls = fn.clear_dead_roots_at_calls;
    copy->loop_depths_computed = fn.loop_depths_computed;
    copy->x64_avx = fn.x64_avx;
    copy->allow_tail_calls = fn.allow_tail_calls;

    std::unordered_map<uint32_t, LirBlock*> id_map;
    for (const auto& blk : fn.blocks) {
        auto cloned = std::make_unique<LirBlock>(blk->id, blk->name);
        cloned->loop_depth = blk->loop_depth;
        cloned->is_landing_pad = blk->is_landing_pad;
        cloned->cold = blk->cold;
        for (const auto& inst : blk->instructions) {
            if (inst) cloned->append_inst(std::make_unique<LirInst>(*inst));
        }
        id_map[cloned->id] = cloned.get();
        copy->blocks.push_back(std::move(cloned));
    }
    for (size_t i = 0; i < fn.blocks.size(); ++i) {
        for (const LirBlock* succ : fn.blocks[i]->successors) {
            if (succ && id_map.count(succ->id)) link_blocks(*copy->blocks[i], *id_map[succ->id]);
        }
    }
    return copy;
}

// Builds a baseline tier0 function with an in-function resume target (resume_id = 1):
//   entry(%a: i64, %b: i64):
//     %s = add.i64 %a, %b
//     br resume_1(%a, %s)
//   resume_1(%ra: i64, %rs: i64) [resume_id=1]:
//     %r = sub.i64 %rs, %ra
//     ret %r
// Notice: for all (a, b), tier0 returns (a + b) - a == b.
void build_in_fn_deopt_pair(Module& mod, bool buggy_state_map, bool buggy_fast_path,
                            Function*& out_opt, Function*& out_tier0) {
    out_tier0 = mod.create_function("tier0_fn", Type::i64(), {Type::i64(), Type::i64()});
    {
        Builder b(*out_tier0);
        BasicBlock* entry = b.append_block("entry");
        Value* pa = b.add_block_param(entry, Type::i64());
        Value* pb = b.add_block_param(entry, Type::i64());
        BasicBlock* res_bb = b.append_block("resume_1");
        out_tier0->add_resume_point(1, res_bb);
        Value* ra = b.add_block_param(res_bb, Type::i64());
        Value* rs = b.add_block_param(res_bb, Type::i64());

        b.position_at_end(entry);
        Value* s = b.build_add(pa, pb);
        b.build_br(res_bb, {pa, s});

        b.position_at_end(res_bb);
        Value* r = b.build_sub(rs, ra);
        b.build_ret(r);
    }

    out_opt = mod.create_function("opt_fn", Type::i64(), {Type::i64(), Type::i64()});
    {
        Builder b(*out_opt);
        BasicBlock* entry = b.append_block("entry");
        Value* pa = b.add_block_param(entry, Type::i64());
        Value* pb = b.add_block_param(entry, Type::i64());
        b.position_at_end(entry);
        Value* s = b.build_add(pa, pb);
        Value* zero = b.build_iconst_i64(0);
        Value* cond = b.build_sge(pa, zero);
        Instruction* g = buggy_state_map
            ? b.build_guard(cond, "deopt_1", {s, pa})
            : b.build_guard(cond, "deopt_1", {pa, s});
        g->set_resume_id(1);
        if (buggy_fast_path) {
            Value* one = b.build_iconst_i64(1);
            b.build_ret(b.build_add(pb, one));
        } else {
            b.build_ret(pb);
        }
    }
}

// Builds a deopt pair with an observable memory store BEFORE the guard that
// the resumed tier0 continuation loads and returns!
void build_mem_deopt_pair(Module& mod, bool drop_pre_store, Function*& out_opt, Function*& out_tier0) {
    out_tier0 = mod.create_function("tier0_mem", Type::i64(), {Type::ptr(), Type::i64()});
    {
        Builder b(*out_tier0);
        BasicBlock* entry = b.append_block("entry");
        Value* p = b.add_block_param(entry, Type::ptr());
        Value* x = b.add_block_param(entry, Type::i64());
        BasicBlock* res_bb = b.append_block("resume_mem");
        out_tier0->add_resume_point(2, res_bb);
        Value* rp = b.add_block_param(res_bb, Type::ptr());

        b.position_at_end(entry);
        Value* ten = b.build_iconst_i64(10);
        Value* v = b.build_add(x, ten);
        b.build_store(Type::i64(), p, v);
        b.build_br(res_bb, {p});

        b.position_at_end(res_bb);
        Value* loaded = b.build_load(Type::i64(), rp);
        Value* one = b.build_iconst_i64(1);
        b.build_ret(b.build_add(loaded, one));
    }

    out_opt = mod.create_function("opt_mem", Type::i64(), {Type::ptr(), Type::i64()});
    {
        Builder b(*out_opt);
        BasicBlock* entry = b.append_block("entry");
        Value* p = b.add_block_param(entry, Type::ptr());
        Value* x = b.add_block_param(entry, Type::i64());
        b.position_at_end(entry);
        Value* ten = b.build_iconst_i64(10);
        Value* v = b.build_add(x, ten);
        if (!drop_pre_store) b.build_store(Type::i64(), p, v);
        Value* zero = b.build_iconst_i64(0);
        Value* cond = b.build_sge(x, zero);
        Instruction* g = b.build_guard(cond, "deopt_mem", {p});
        g->set_resume_id(2);
        Value* eleven = b.build_iconst_i64(11);
        b.build_ret(b.build_add(x, eleven));
    }
}

// Builds a deopt pair using an exit stub function (`guard %cond, @exit_stub, [state], id 3`).
void build_exit_stub_deopt_pair(Module& mod, bool buggy_stub, Function*& out_opt, Function*& out_tier0) {
    Function* stub = mod.create_function("exit_stub", Type::i64(), {Type::i64(), Type::i64()});
    {
        Builder b(*stub);
        BasicBlock* bb = b.append_block("entry");
        Value* sa = b.add_block_param(bb, Type::i64());
        Value* sb = b.add_block_param(bb, Type::i64());
        b.position_at_end(bb);
        b.build_ret(buggy_stub ? b.build_sub(sa, sb) : b.build_xor(sa, sb));
    }

    out_tier0 = mod.create_function("tier0_stub", Type::i64(), {Type::i64(), Type::i64()});
    {
        Builder b(*out_tier0);
        BasicBlock* bb = b.append_block("entry");
        Value* a = b.add_block_param(bb, Type::i64());
        Value* bv = b.add_block_param(bb, Type::i64());
        b.position_at_end(bb);
        b.build_ret(b.build_xor(a, bv));
    }

    out_opt = mod.create_function("opt_stub", Type::i64(), {Type::i64(), Type::i64()});
    {
        Builder b(*out_opt);
        BasicBlock* bb = b.append_block("entry");
        Value* a = b.add_block_param(bb, Type::i64());
        Value* bv = b.add_block_param(bb, Type::i64());
        b.position_at_end(bb);
        Value* cond = b.build_eq(a, bv);
        Instruction* g = b.build_guard(cond, "exit_stub", {a, bv});
        g->set_resume_id(3);
        // When a == b, a ^ b == 0.
        b.build_ret(b.build_iconst_i64(0));
    }
}

} // namespace

TEST_CASE("Formal StackMap GC-Root Liveness - Independent CFG Prover Catches Callee-Saved, Dead, And Uninit Roots") {
    // 1) Real x64 + ARM64 compilation with live GCRefs in BOTH callee-saved GPRs and spill slots!
    auto mod = parse_verified_mir(R"(
module @gc_liveness_mod

extern @gc_helper(gcref) -> i64

func @keep_roots(%r0: gcref, %r1: gcref, %r2: gcref, %r3: gcref, %r4: gcref, %r5: gcref) -> gcref {
bb0:
  %u0 = call.i64 @gc_helper(%r0)
  %z = iconst.i64 0
  %c = eq.i64 %u0, %z
  br_if %c, bb1, bb2
bb1:
  %u1 = call.i64 @gc_helper(%r1)
  %u2 = call.i64 @gc_helper(%r2)
  %u3 = call.i64 @gc_helper(%r3)
  br bb3(%r4)
bb2:
  %u4 = call.i64 @gc_helper(%r5)
  br bb3(%r5)
bb3(%out: gcref):
  ret %out
}
)");
    const Function* fn = mod->get_function("keep_roots");
    REQUIRE(fn != nullptr);

    // Check BOTH x64 and AArch64!
    for (bool is_a64 : {false, true}) {
        const CallingConvention cc = is_a64 ? CallingConvention::apple_aapcs64() : CallingConvention::sysv64();
        std::unique_ptr<LirFunction> post_ra;
        if (is_a64) {
            aarch64::AArch64ISel isel(Target::aarch64_macos(), cc);
            isel.set_callee_module(mod.get());
            post_ra = isel.lower(*fn);
        } else {
            x64::X64ISel isel(Target::x64_linux(), cc);
            isel.set_callee_module(mod.get());
            post_ra = isel.lower(*fn);
        }
        REQUIRE(post_ra != nullptr);
        post_ra->sort_blocks_rpo();
        auto pre_ra = clone_lir(*post_ra);

        LivenessAnalysis live(*post_ra);
        live.run();
        run_linear_scan_regalloc(*post_ra, live, cc);

        auto ind_rep = verify_gc_root_liveness_independent(*pre_ra, *post_ra, cc);
        if (!ind_rep.ok) std::cerr << "independent GC liveness failed: " << ind_rep.format_summary() << "\n";
        CHECK(ind_rep.ok);
        CHECK(ind_rep.gc_points_checked >= 5);

        auto ra_rep = verify_linear_scan_invariants(*pre_ra, *post_ra, cc);
        CHECK(ra_rep.ok);

        // Negative 1: Drop a live GCRef (preferring callee-saved GPR if present) from live_gcrefs -> CAUGHT!
        {
            auto mut = clone_lir(*post_ra);
            bool dropped = false;
            for (auto& blk : mut->blocks) {
                for (auto& ip : blk->instructions) {
                    if (!ip || ip->no_gc_point || !ip->is_call() || ip->live_gcrefs.empty()) continue;
                    auto it = std::find_if(ip->live_gcrefs.begin(), ip->live_gcrefs.end(), [&](VReg v) {
                        return v.id < mut->vreg_table.size() && !mut->vreg_table[v.id].is_spilled;
                    });
                    if (it == ip->live_gcrefs.end()) it = ip->live_gcrefs.begin();
                    ip->live_gcrefs.erase(it);
                    dropped = true;
                    break;
                }
                if (dropped) break;
            }
            REQUIRE(dropped);
            auto bad_rep = verify_gc_root_liveness_independent(*pre_ra, *mut, cc);
            CHECK(!bad_rep.ok);
        }

        // Negative 2: Inject a DEAD managed VReg (%r0 is dead after bb0's call!) into a later call's live_gcrefs -> CAUGHT!
        {
            auto mut = clone_lir(*post_ra);
            // Find a managed VReg that is NOT live at some GC point in bb1/bb2.
            bool injected = false;
            for (auto& blk : mut->blocks) {
                for (auto& ip : blk->instructions) {
                    if (!ip || ip->no_gc_point || !ip->is_call()) continue;
                    for (const auto& vi : mut->vreg_table) {
                        if (!vi.vreg.is_gcref) continue;
                        if (std::find(ip->live_gcrefs.begin(), ip->live_gcrefs.end(), vi.vreg) == ip->live_gcrefs.end()) {
                            ip->live_gcrefs.push_back(vi.vreg);
                            injected = true;
                            break;
                        }
                    }
                    if (injected) break;
                }
                if (injected) break;
            }
            REQUIRE(injected);
            auto bad_rep = verify_gc_root_liveness_independent(*pre_ra, *mut, cc);
            CHECK(!bad_rep.ok);
        }
    }

    // 2) Negative 3: Uninitialized managed VReg (defined only AFTER the safepoint) listed in live_gcrefs -> CAUGHT!
    {
        LirFunction pre;
        pre.calling_conv = CallingConvention::sysv64();
        VReg uninit_ref = pre.allocate_vreg(RegClass::GPR, 8, /*is_gcref=*/true);
        LirBlock* bb = pre.create_block("entry");
        auto sp = std::make_unique<LirInst>(LirOpcode::Safepoint);
        bb->append_inst(std::move(sp));
        auto def = std::make_unique<LirInst>(LirOpcode::Mov);
        def->defs.push_back(LirOperand::vreg(uninit_ref));
        def->uses.push_back(LirOperand::imm(0));
        bb->append_inst(std::move(def));
        auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
        ret->uses.push_back(LirOperand::vreg(uninit_ref));
        bb->append_inst(std::move(ret));

        auto post = clone_lir(pre);
        post->blocks[0]->instructions[0]->live_gcrefs.push_back(uninit_ref);
        auto bad_rep = verify_gc_root_liveness_independent(pre, *post, CallingConvention::sysv64());
        CHECK(!bad_rep.ok);
    }

    // 3) Negative 4: Live GCRef in a CALLEE-SAVED GPR (RBX, not spilled!) dropped from live_gcrefs -> CAUGHT!
    {
        LirFunction pre;
        pre.calling_conv = CallingConvention::sysv64();
        VReg g = pre.allocate_vreg(RegClass::GPR, 8, /*is_gcref=*/true);
        LirBlock* bb = pre.create_block("entry");
        auto def = std::make_unique<LirInst>(LirOpcode::Mov);
        def->defs.push_back(LirOperand::vreg(g));
        def->uses.push_back(LirOperand::preg(PReg::gpr(x64::GPR::RDI), 8));
        bb->append_inst(std::move(def));
        auto sp = std::make_unique<LirInst>(LirOpcode::Safepoint);
        bb->append_inst(std::move(sp));
        auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
        ret->uses.push_back(LirOperand::vreg(g));
        bb->append_inst(std::move(ret));

        auto post = clone_lir(pre);
        post->vreg_table[g.id].is_spilled = false;
        post->vreg_table[g.id].assigned_preg = PReg::gpr(x64::GPR::RBX);
        post->frame.saved_callee_gprs = x64::reg_mask(x64::GPR::RBX);
        // With g present in live_gcrefs: PASS
        post->blocks[0]->instructions[1]->live_gcrefs = {g};
        CHECK(verify_gc_root_liveness_independent(pre, *post, CallingConvention::sysv64()).ok);
        // Drop callee-saved GPR root g from live_gcrefs: MUST FAIL!
        post->blocks[0]->instructions[1]->live_gcrefs.clear();
        auto bad_cs = verify_gc_root_liveness_independent(pre, *post, CallingConvention::sysv64());
        CHECK(!bad_cs.ok);
    }

    // 4) Negative 5 (C1a): Never-defined live GC root in bb0 (`Safepoint; Ret %v`) MUST FAIL!
    {
        LirFunction pre;
        pre.calling_conv = CallingConvention::sysv64();
        VReg ghost = pre.allocate_vreg(RegClass::GPR, 8, /*is_gcref=*/true);
        LirBlock* bb = pre.create_block("entry");
        bb->append_inst(std::make_unique<LirInst>(LirOpcode::Safepoint));
        auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
        ret->uses.push_back(LirOperand::vreg(ghost));
        bb->append_inst(std::move(ret));

        auto post = clone_lir(pre);
        post->blocks[0]->instructions[0]->live_gcrefs = {ghost};
        auto bad_undef = verify_gc_root_liveness_independent(pre, *post, CallingConvention::sysv64());
        CHECK(!bad_undef.ok);
    }

    // 5) Negative 6 (C1b): Diamond where ONLY ONE branch defines `%v` before merge `Safepoint; Ret %v` MUST FAIL!
    {
        LirFunction pre;
        pre.calling_conv = CallingConvention::sysv64();
        VReg half_def = pre.allocate_vreg(RegClass::GPR, 8, /*is_gcref=*/true);
        LirBlock* entry = pre.create_block("entry");
        LirBlock* left = pre.create_block("left");
        LirBlock* right = pre.create_block("right");
        LirBlock* merge = pre.create_block("merge");
        link_blocks(*entry, *left);
        link_blocks(*entry, *right);
        link_blocks(*left, *merge);
        link_blocks(*right, *merge);

        auto jcc = std::make_unique<LirInst>(LirOpcode::Jcc);
        jcc->uses.push_back(LirOperand::label(left->id));
        entry->append_inst(std::move(jcc));
        auto jmp_r = std::make_unique<LirInst>(LirOpcode::Jmp);
        jmp_r->uses.push_back(LirOperand::label(right->id));
        entry->append_inst(std::move(jmp_r));

        auto def = std::make_unique<LirInst>(LirOpcode::Mov);
        def->defs.push_back(LirOperand::vreg(half_def));
        def->uses.push_back(LirOperand::preg(PReg::gpr(x64::GPR::RDI), 8));
        left->append_inst(std::move(def));
        auto jmp_lm = std::make_unique<LirInst>(LirOpcode::Jmp);
        jmp_lm->uses.push_back(LirOperand::label(merge->id));
        left->append_inst(std::move(jmp_lm));

        auto jmp_rm = std::make_unique<LirInst>(LirOpcode::Jmp);
        jmp_rm->uses.push_back(LirOperand::label(merge->id));
        right->append_inst(std::move(jmp_rm));

        merge->append_inst(std::make_unique<LirInst>(LirOpcode::Safepoint));
        auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
        ret->uses.push_back(LirOperand::vreg(half_def));
        merge->append_inst(std::move(ret));

        auto post = clone_lir(pre);
        post->blocks[3]->instructions[0]->live_gcrefs = {half_def};
        auto bad_half = verify_gc_root_liveness_independent(pre, *post, CallingConvention::sysv64());
        CHECK(!bad_half.ok);
    }

    // 6) Negative 7 (M2): Non-empty `live_gcrefs` on a `no_gc_point` call or `GuardExit` MUST FAIL!
    {
        LirFunction pre;
        pre.calling_conv = CallingConvention::sysv64();
        VReg g = pre.allocate_vreg(RegClass::GPR, 8, /*is_gcref=*/true);
        LirBlock* bb = pre.create_block("entry");
        auto def = std::make_unique<LirInst>(LirOpcode::Mov);
        def->defs.push_back(LirOperand::vreg(g));
        def->uses.push_back(LirOperand::preg(PReg::gpr(x64::GPR::RDI), 8));
        bb->append_inst(std::move(def));
        auto nc = std::make_unique<LirInst>(LirOpcode::Call);
        nc->no_gc_point = true;
        bb->append_inst(std::move(nc));
        auto ge = std::make_unique<LirInst>(LirOpcode::GuardExit);
        ge->uses.push_back(LirOperand::vreg(g));
        bb->append_inst(std::move(ge));

        auto post_nc = clone_lir(pre);
        post_nc->blocks[0]->instructions[1]->live_gcrefs = {g};
        CHECK(!verify_gc_root_liveness_independent(pre, *post_nc, CallingConvention::sysv64()).ok);

        auto post_ge = clone_lir(pre);
        post_ge->blocks[0]->instructions[2]->live_gcrefs = {g};
        CHECK(!verify_gc_root_liveness_independent(pre, *post_ge, CallingConvention::sysv64()).ok);
    }

    // 7) Positive (H1): Real ISel + regalloc on a function with a mid-block `guard` capturing a `gcref`
    //    followed by a GC call where that `gcref` is DEAD on the fast path -> MUST PASS on both x64 & ARM64!
    {
        Module gmod("mid_block_guard_gc");
        gmod.add_external_symbol("gc_helper");
        Function* f = gmod.create_function("guarded_gc", Type::gcref(), {Type::gcref(), Type::gcref(), Type::i64()});
        {
            Builder b(*f);
            BasicBlock* entry = b.append_block("entry");
            Value* r_guard_only = b.add_block_param(entry, Type::gcref());
            Value* r_fast = b.add_block_param(entry, Type::gcref());
            Value* x = b.add_block_param(entry, Type::i64());
            b.position_at_end(entry);
            Value* zero = b.build_iconst_i64(0);
            Value* cond = b.build_sge(x, zero);
            Instruction* g = b.build_guard(cond, "deopt_mid", {r_guard_only});
            g->set_resume_id(7);
            // After the guard, `r_guard_only` is dead on the fast path; `r_fast` is live across the call.
            (void)b.build_call("gc_helper", Type::i64(), {r_fast});
            b.build_ret(r_fast);
        }
        DiagnosticReporter diag;
        REQUIRE(verify_module(gmod, &diag));

        for (bool is_a64 : {false, true}) {
            const CallingConvention cc = is_a64 ? CallingConvention::apple_aapcs64() : CallingConvention::sysv64();
            std::unique_ptr<LirFunction> post_ra;
            if (is_a64) {
                aarch64::AArch64ISel isel(Target::aarch64_macos(), cc);
                isel.set_callee_module(&gmod);
                post_ra = isel.lower(*f);
            } else {
                x64::X64ISel isel(Target::x64_linux(), cc);
                isel.set_callee_module(&gmod);
                post_ra = isel.lower(*f);
            }
            REQUIRE(post_ra != nullptr);
            post_ra->sort_blocks_rpo();
            auto pre_ra = clone_lir(*post_ra);

            LivenessAnalysis live(*post_ra);
            live.run();
            run_linear_scan_regalloc(*post_ra, live, cc);

            auto ind_rep = verify_gc_root_liveness_independent(*pre_ra, *post_ra, cc);
            if (!ind_rep.ok) std::cerr << "mid-block guard GC liveness failed: " << ind_rep.format_summary() << "\n";
            CHECK(ind_rep.ok);
            CHECK(ind_rep.gc_points_checked >= 1);
            CHECK(verify_linear_scan_invariants(*pre_ra, *post_ra, cc).ok);
        }
    }
}

TEST_CASE("Formal Deopt/OSR Guard Preservation - Certified LRAT Proofs, Memory Continuity, And Negative Counterexamples") {
    CertifiedMirEquivOptions copts;
    copts.raw_no_rewrite = true;
    copts.prefer_lrat_only = true;
    copts.retain_sat_proof = true;

    // 1) In-function resume_target: valid guard + state map -> ProvenEquivalent (LratSatProof) + zero-SAT recheck!
    {
        Module mod("deopt_in_fn_ok");
        Function *opt = nullptr, *t0 = nullptr;
        build_in_fn_deopt_pair(mod, /*buggy_state_map=*/false, /*buggy_fast_path=*/false, opt, t0);
        DiagnosticReporter diag;
        REQUIRE(verify_module(mod, &diag));

        auto cert = verify_deopt_guard_equivalence_certified(*opt, *t0, copts);
        if (!cert.is_equivalent()) std::cerr << "deopt in-fn error: " << cert.equiv.diagnostic << "\n";
        REQUIRE(cert.is_equivalent());
        CHECK(cert.independently_verified);
        CHECK(cert.constructed_without_rewrites);
        CHECK(cert.cert_kind == ProofCertificateKind::LratSatProof);
        CHECK(cert.proof_steps_checked > 0);
        std::string err;
        CHECK(verify_deopt_guard_certificate(*opt, *t0, cert, copts, &err));

        // Negative 1a: Swapped state_map values -> Counterexample + forged cert rejected!
        Module bad_state_mod("deopt_bad_state");
        Function *bad_opt = nullptr, *bad_t0 = nullptr;
        build_in_fn_deopt_pair(bad_state_mod, /*buggy_state_map=*/true, /*buggy_fast_path=*/false, bad_opt, bad_t0);
        auto cex = verify_deopt_guard_equivalence_certified(*bad_opt, *bad_t0, copts);
        CHECK(cex.equiv.is_counterexample());
        CHECK(cex.equiv.diagnostic.find("resume_id=1_diff=1") != std::string::npos);
        CHECK(!verify_deopt_guard_certificate(*bad_opt, *bad_t0, cert, copts, &err));

        // Negative 1b: Buggy fast-path computation when guard passes -> Counterexample!
        Module bad_fast_mod("deopt_bad_fast");
        Function *bf_opt = nullptr, *bf_t0 = nullptr;
        build_in_fn_deopt_pair(bad_fast_mod, /*buggy_state_map=*/false, /*buggy_fast_path=*/true, bf_opt, bf_t0);
        auto cex2 = verify_deopt_guard_equivalence_certified(*bf_opt, *bf_t0, copts);
        CHECK(cex2.equiv.is_counterexample());
    }

    // 2) Pre-guard observable memory store read by resumed tier0 continuation!
    {
        Module ok_mod("deopt_mem_ok");
        Function *opt = nullptr, *t0 = nullptr;
        build_mem_deopt_pair(ok_mod, /*drop_pre_store=*/false, opt, t0);
        DiagnosticReporter diag;
        REQUIRE(verify_module(ok_mod, &diag));

        auto cert = verify_deopt_guard_equivalence_certified(*opt, *t0, copts);
        if (!cert.is_equivalent()) std::cerr << "deopt mem error: " << cert.equiv.diagnostic << "\n";
        REQUIRE(cert.is_equivalent());
        CHECK(cert.independently_verified);
        CHECK(cert.cert_kind == ProofCertificateKind::LratSatProof);
        std::string err;
        CHECK(verify_deopt_guard_certificate(*opt, *t0, cert, copts, &err));

        // Negative 2: Drop the pre-guard store -> Counterexample!
        Module bad_mod("deopt_mem_bad");
        Function *bopt = nullptr, *bt0 = nullptr;
        build_mem_deopt_pair(bad_mod, /*drop_pre_store=*/true, bopt, bt0);
        auto cex = verify_deopt_guard_equivalence_certified(*bopt, *bt0, copts);
        CHECK(cex.equiv.is_counterexample());
    }

    // 3) Exit stub function deopt (`guard %cond, @exit_stub, [a, b], id 3`)!
    {
        Module ok_mod("deopt_stub_ok");
        Function *opt = nullptr, *t0 = nullptr;
        build_exit_stub_deopt_pair(ok_mod, /*buggy_stub=*/false, opt, t0);
        DiagnosticReporter diag;
        REQUIRE(verify_module(ok_mod, &diag));

        auto cert = verify_deopt_guard_equivalence_certified(*opt, *t0, copts);
        if (!cert.is_equivalent()) std::cerr << "deopt stub error: " << cert.equiv.diagnostic << "\n";
        REQUIRE(cert.is_equivalent());
        CHECK(cert.independently_verified);
        CHECK(cert.cert_kind == ProofCertificateKind::LratSatProof);
        std::string err;
        CHECK(verify_deopt_guard_certificate(*opt, *t0, cert, copts, &err));

        // Negative 3: Buggy exit stub (`a - b` instead of `a ^ b`) -> Counterexample!
        Module bad_mod("deopt_stub_bad");
        Function *bopt = nullptr, *bt0 = nullptr;
        build_exit_stub_deopt_pair(bad_mod, /*buggy_stub=*/true, bopt, bt0);
        auto cex = verify_deopt_guard_equivalence_certified(*bopt, *bt0, copts);
        CHECK(cex.equiv.is_counterexample());
    }

    // 4) Negative 4 (C2): Pre-trap store hoisting exploit (`store *p, 999; guard b != 0, @stub; sdiv 10, b`
    //    vs `sdiv 10, b; store *p, q`) MUST be caught as Counterexample (observable memory mutated before trap)!
    {
        Module mod("deopt_pre_trap_hoist");
        Function* stub = mod.create_function("div_stub", Type::i64(), {Type::ptr(), Type::i64()});
        {
            Builder b(*stub);
            BasicBlock* bb = b.append_block("entry");
            Value* p = b.add_block_param(bb, Type::ptr());
            Value* bv = b.add_block_param(bb, Type::i64());
            b.position_at_end(bb);
            Value* q = b.build_sdiv(b.build_iconst_i64(10), bv);
            b.build_store(Type::i64(), p, q);
            b.build_ret(q);
        }
        Function* t0 = mod.create_function("tier0_div", Type::i64(), {Type::ptr(), Type::i64()});
        {
            Builder b(*t0);
            BasicBlock* bb = b.append_block("entry");
            Value* p = b.add_block_param(bb, Type::ptr());
            Value* bv = b.add_block_param(bb, Type::i64());
            b.position_at_end(bb);
            Value* q = b.build_sdiv(b.build_iconst_i64(10), bv);
            b.build_store(Type::i64(), p, q);
            b.build_ret(q);
        }
        Function* opt = mod.create_function("opt_div_hoist", Type::i64(), {Type::ptr(), Type::i64()});
        {
            Builder b(*opt);
            BasicBlock* bb = b.append_block("entry");
            Value* p = b.add_block_param(bb, Type::ptr());
            Value* bv = b.add_block_param(bb, Type::i64());
            b.position_at_end(bb);
            // Unsoundly hoist a store before the guard/division: when b == 0, both trap,
            // but `opt` has already clobbered `*p` with 999!
            b.build_store(Type::i64(), p, b.build_iconst_i64(999));
            Value* cond = b.build_ne(bv, b.build_iconst_i64(0));
            Instruction* g = b.build_guard(cond, "div_stub", {p, bv});
            g->set_resume_id(4);
            Value* q = b.build_sdiv(b.build_iconst_i64(10), bv);
            b.build_store(Type::i64(), p, q);
            b.build_ret(q);
        }
        DiagnosticReporter diag;
        REQUIRE(verify_module(mod, &diag));
        auto cex = verify_deopt_guard_equivalence_certified(*opt, *t0, copts);
        CHECK(cex.equiv.is_counterexample());
    }

    // 5) Negative 5 (C3): Alloca out-of-bounds `store_indexed %a, %idx, 999` MUST be caught as Counterexample!
    {
        Module mod("deopt_alloca_oob");
        Function* t0 = mod.create_function("tier0_oob", Type::i64(), {Type::i64()});
        {
            Builder b(*t0);
            BasicBlock* bb = b.append_block("entry");
            Value* idx = b.add_block_param(bb, Type::i64());
            b.position_at_end(bb);
            b.build_ret(idx);
        }
        Function* opt = mod.create_function("opt_oob", Type::i64(), {Type::i64()});
        {
            Builder b(*opt);
            BasicBlock* bb = b.append_block("entry");
            Value* idx = b.add_block_param(bb, Type::i64());
            b.position_at_end(bb);
            Value* slot = b.build_alloca(8, 8);
            b.build_store_indexed(Type::i64(), slot, idx, 8, b.build_iconst_i64(999));
            b.build_ret(idx);
        }
        DiagnosticReporter diag;
        REQUIRE(verify_module(mod, &diag));
        auto cex = verify_deopt_guard_equivalence_certified(*opt, *t0, copts);
        CHECK(cex.equiv.is_counterexample());
    }
}

TEST_CASE("Formal Pipeline TV - verify_stack_maps Covers x64 And ARM64 Emitted StackMaps") {
    auto mod = parse_verified_mir(R"(
module @sm_pipeline_mod
func @f(%a: i64, %b: i64) -> i64 {
bb0:
  %lt = slt.i64 %a, %b
  br_if %lt, bb1, bb2
bb1:
  %s = add.i64 %a, %b
  ret %s
bb2:
  %d = sub.i64 %a, %b
  ret %d
}
)");
    PipelineTvOptions opts;
    opts.verify_certificates = true;
    opts.strict_require_proven = true;
    opts.verify_x64_peephole = false;
    opts.verify_stack_maps = true;

    PipelineTvReport rep = verify_module_isel_certified(*mod, /*check_x64=*/true, /*check_arm64=*/true,
                                                        /*x64_avx=*/false, opts);
    if (!rep.ok) std::cerr << rep.format_summary() << "\n";
    CHECK(rep.ok);
    CHECK_EQ(rep.proven_certified, uint64_t{4}); // x64_isel + x64_stack_map + arm64_isel + arm64_stack_map
    bool saw_x64_sm = false, saw_arm64_sm = false;
    for (const auto& r : rep.records) {
        if (r.pass_name == "x64_stack_map") { saw_x64_sm = true; CHECK(r.certified); }
        if (r.pass_name == "arm64_stack_map") { saw_arm64_sm = true; CHECK(r.certified); }
    }
    CHECK(saw_x64_sm);
    CHECK(saw_arm64_sm);
}

#ifdef BRASS_STANDALONE_TEST
BRASS_TEST_MAIN()
#endif
