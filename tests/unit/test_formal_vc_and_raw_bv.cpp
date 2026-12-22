#include "test_framework.hpp"

#include <brass/codegen/kernel_jit.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/module.hpp>
#include <brass/target/spirv_target.hpp>
#include <brass/verify/bv_solver.hpp>
#include <brass/verify/gpu_proof_receipt.hpp>
#include <brass/verify/sat_proof.hpp>
#include <brass/verify/verify_sha256.hpp>

#include <cstdint>
#include <string>
#include <vector>

using namespace brass;
using namespace brass::codegen;
using namespace brass::verify;

namespace {

Function* build_safe_copy_kernel(Module& mod) {
    Function* fn = mod.create_function(
        "copy_safe", Type::void_type(), {Type::ptr(), Type::ptr(), Type::i32()});
    KernelBuilder kb(mod, fn);
    Builder& b = kb.builder();
    BasicBlock* entry = b.append_block("entry");
    b.position_at_end(entry);
    Value* dst = b.add_block_param(entry, Type::ptr());
    Value* src = b.add_block_param(entry, Type::ptr());
    Value* n = b.add_block_param(entry, Type::i32());
    Value* gid = kb.global_tid_x();
    kb.if_then(b.build_ult(gid, n), [&] {
        Value* v = kb.load_f32_indexed(src, gid, 4, 0);
        kb.store_f32_indexed(dst, gid, v, 4, 0);
    });
    b.build_ret_void();
    fn->rebuild_cfg_predecessors();
    return fn;
}

Function* build_unsafe_copy_kernel(Module& mod) {
    Function* fn = mod.create_function(
        "copy_unsafe", Type::void_type(), {Type::ptr(), Type::ptr(), Type::i32()});
    KernelBuilder kb(mod, fn);
    Builder& b = kb.builder();
    BasicBlock* entry = b.append_block("entry");
    b.position_at_end(entry);
    Value* dst = b.add_block_param(entry, Type::ptr());
    Value* src = b.add_block_param(entry, Type::ptr());
    (void)b.add_block_param(entry, Type::i32());
    Value* gid = kb.global_tid_x();
    Value* v = kb.load_f32_indexed(src, gid, 4, 0);
    kb.store_f32_indexed(dst, gid, v, 4, 0);
    b.build_ret_void();
    fn->rebuild_cfg_predecessors();
    return fn;
}

Function* build_div_zero_oob_kernel(Module& mod) {
    Function* fn = mod.create_function(
        "div_zero_oob", Type::void_type(), {Type::ptr(), Type::ptr(), Type::i32()});
    KernelBuilder kb(mod, fn);
    Builder& b = kb.builder();
    BasicBlock* entry = b.append_block("entry");
    b.position_at_end(entry);
    Value* dst = b.add_block_param(entry, Type::ptr());
    Value* src = b.add_block_param(entry, Type::ptr());
    (void)b.add_block_param(entry, Type::i32());
    Value* gid = kb.global_tid_x();
    // Reachable division by zero must NOT collapse downstream OOB VCs to ConstantFalse!
    Value* zero = b.build_iconst_i32(0);
    Value* q = b.build_udiv(gid, zero);
    Value* v = kb.load_f32_indexed(src, q, 4, 0);
    kb.store_f32_indexed(dst, gid, v, 4, 0);
    b.build_ret_void();
    fn->rebuild_cfg_predecessors();
    return fn;
}

Function* build_uniform_barrier_kernel(Module& mod) {
    Function* fn = mod.create_function(
        "barrier_safe", Type::void_type(), {Type::ptr(), Type::i32()});
    KernelBuilder kb(mod, fn);
    Builder& b = kb.builder();
    BasicBlock* entry = b.append_block("entry");
    b.position_at_end(entry);
    Value* dst = b.add_block_param(entry, Type::ptr());
    Value* n = b.add_block_param(entry, Type::i32());
    Value* tid = kb.tid_x();
    Value* sh = kb.shared_alloc_f32(64);
    kb.shared_store_f32_indexed(sh, tid, b.build_fconst_f32(1.0f));
    kb.bar_sync(0);
    Value* v = kb.shared_load_f32_indexed(sh, tid);
    Value* gid = kb.global_tid_x();
    kb.if_then(b.build_ult(gid, n), [&] {
        kb.store_f32_indexed(dst, gid, v, 4, 0);
    });
    b.build_ret_void();
    fn->rebuild_cfg_predecessors();
    return fn;
}

Function* build_divergent_barrier_kernel(Module& mod) {
    Function* fn = mod.create_function(
        "barrier_divergent", Type::void_type(), {Type::ptr(), Type::i32()});
    KernelBuilder kb(mod, fn);
    Builder& b = kb.builder();
    BasicBlock* entry = b.append_block("entry");
    b.position_at_end(entry);
    Value* dst = b.add_block_param(entry, Type::ptr());
    Value* n = b.add_block_param(entry, Type::i32());
    Value* gid = kb.global_tid_x();
    kb.if_then(b.build_ult(gid, n), [&] {
        kb.bar_sync(0);
        kb.store_f32_indexed(dst, gid, b.build_fconst_f32(1.0f), 4, 0);
    });
    b.build_ret_void();
    fn->rebuild_cfg_predecessors();
    return fn;
}

SatProof make_dummy_unsat_proof() {
    SatProof p;
    p.num_vars = 1;
    p.original_clauses = {{1, {1}}, {2, {-1}}};
    p.steps.push_back({SatProofStep::Kind::Add, 3, {}, {1, 2}});
    return p;
}

} // namespace

TEST_CASE("Formal Core - FIPS 180-4 SHA-256 Standard NIST Test Vectors and Non-Destructive Finish") {
    CHECK_EQ(
        sha256_string("").hex(),
        std::string("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));
    CHECK_EQ(
        sha256_string("abc").hex(),
        std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    CHECK_EQ(
        sha256_string("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq").hex(),
        std::string("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"));

    // Multi-block streaming consistency (55, 56, 63, 64, 65, 128 byte boundaries)
    for (size_t len : {size_t{55}, size_t{56}, size_t{63}, size_t{64}, size_t{65}, size_t{128}}) {
        std::string msg(len, 'a');
        Sha256 streamed;
        for (size_t i = 0; i < len; i += 7) {
            size_t chunk = (i + 7 <= len) ? 7 : (len - i);
            streamed.update(std::string_view(msg.data() + i, chunk));
        }
        const Sha256Digest d1 = streamed.finish();
        const Sha256Digest d2 = streamed.finish();
        CHECK(d1 == sha256_string(msg));
        CHECK(d1 == d2); // Non-destructive finish()
    }

    // update() after finish() continues hashing cleanly, and reset() restores initial state
    Sha256 inc;
    inc.update("ab");
    CHECK(inc.finish() == sha256_string("ab"));
    inc.update("c");
    CHECK(inc.finish() == sha256_string("abc"));
    inc.reset();
    CHECK(inc.finish() == sha256_string(""));
}

TEST_CASE("Formal Core - Raw No-Rewrite BVContext, Multi-Bit Ite, and Array Lowering Preservation") {
    CertifiedSolveOptions opts;
    opts.max_sat_conflicts = 50000;
    opts.require_checked_proof = true;
    opts.retain_sat_proof = true;
    opts.prefer_lrat_only = true;

    // 1. fneg(fneg(x)) == x on f32:
    //    Rewriting BVContext folds this to Const(0) during construction,
    //    while raw_no_rewrite BVContext MUST produce a real LRAT proof!
    {
        BVContext rw(false);
        BVNodeId rx = rw.make_var("x", 32, true);
        BVNodeId rbad = rw.make_unary(
            BVOp::Not,
            rw.make_binary(BVOp::Eq, rw.make_unary(BVOp::FNeg, rw.make_unary(BVOp::FNeg, rx, 32), 32), rx, 1),
            1);
        CHECK(rw.nodes()[rbad].op == BVOp::Const);

        BVContext raw(/*raw_no_rewrite=*/true);
        BVNodeId x = raw.make_var("x", 32, true);
        BVNodeId nn = raw.make_unary(BVOp::FNeg, raw.make_unary(BVOp::FNeg, x, 32), 32);
        BVNodeId bad = raw.make_binary(BVOp::Ne, nn, x, 1);
        CHECK(raw.nodes()[bad].op != BVOp::Const);

        CertifiedSolveOutcome r = solve_nonzero_certified(raw, bad, opts);
        CHECK_EQ(r.status, SolveOutcome::Unsat);
        CHECK(r.cert_kind == ProofCertificateKind::LratSatProof);
        CHECK(r.constructed_without_rewrites);
        CHECK(r.independently_verified);
        CHECK(verify_lrat_proof(r.sat_proof).valid);
        CHECK(verify_rup_proof(r.sat_proof).valid);
    }

    // 2. Raw BVContext + ArrayVar/Select lowering preserves raw_no_rewrite (no silent ConstantFalse!)
    {
        BVContext raw(/*raw_no_rewrite=*/true);
        BVNodeId arr = raw.make_array_var("A", 8, 32);
        BVNodeId idx = raw.make_var("i", 8);
        BVNodeId x = raw.make_select(arr, idx);
        BVNodeId nn = raw.make_unary(BVOp::FNeg, raw.make_unary(BVOp::FNeg, x, 32), 32);
        BVNodeId bad = raw.make_binary(BVOp::Ne, nn, x, 1);

        CertifiedSolveOutcome r = solve_nonzero_certified(raw, bad, opts);
        CHECK_EQ(r.status, SolveOutcome::Unsat);
        CHECK(r.cert_kind == ProofCertificateKind::LratSatProof);
        CHECK(r.constructed_without_rewrites);
        CHECK(r.used_theory_lowering);
        CHECK(r.independently_verified);
        CHECK(verify_lrat_proof(r.sat_proof).valid);
        const Sha256Digest expected_cnf = compute_certified_vc_cnf_sha256(raw, bad);
        const Sha256Digest actual_cnf = sha256_string(export_dimacs_cnf(canonicalize_sat_proof(r.sat_proof)));
        CHECK(expected_cnf == actual_cnf);
    }

    // 3. Multi-bit BVOp::Ite condition semantics (cond != 0): cond = 2 (0b10) MUST select t, not f!
    {
        BVContext raw(/*raw_no_rewrite=*/true);
        BVNodeId t = raw.make_const(0xAA, 8);
        BVNodeId f = raw.make_const(0x55, 8);
        BVNodeId ite_val = raw.make_ite(raw.make_const(2, 8), t, f);
        BVNodeId bad = raw.make_binary(BVOp::Ne, ite_val, t, 1);

        CertifiedSolveOutcome r = solve_nonzero_certified(raw, bad, opts);
        CHECK_EQ(r.status, SolveOutcome::Unsat);
        CHECK(r.cert_kind == ProofCertificateKind::LratSatProof);
        CHECK(r.independently_verified);
        CHECK(verify_lrat_proof(r.sat_proof).valid);
    }

    // 4. Prove BVContext algebraic rewrites bit-exact against raw no-rewrite LRAT semantics
    {
        BVContext raw(/*raw_no_rewrite=*/true);
        BVNodeId x = raw.make_var("x", 8);
        BVNodeId y = raw.make_var("y", 8);
        BVNodeId c = raw.make_var("c", 1);

        std::vector<BVNodeId> checks = {
            raw.make_binary(BVOp::Ne, raw.make_binary(BVOp::Add, x, raw.make_const(0, 8), 8), x, 1),
            raw.make_binary(BVOp::Ne, raw.make_binary(BVOp::Add, raw.make_binary(BVOp::Sub, x, y, 8), y, 8), x, 1),
            raw.make_binary(BVOp::Ne, raw.make_binary(BVOp::Mul, x, raw.make_const(4, 8), 8),
                            raw.make_binary(BVOp::Shl, x, raw.make_const(2, 8), 8), 1),
            raw.make_binary(BVOp::Ne,
                raw.make_binary(BVOp::Add,
                    raw.make_binary(BVOp::Xor, x, y, 8),
                    raw.make_binary(BVOp::Shl, raw.make_binary(BVOp::And, x, y, 8), raw.make_const(1, 8), 8), 8),
                raw.make_binary(BVOp::Add, x, y, 8), 1),
            raw.make_binary(BVOp::Ne,
                raw.make_unary(BVOp::Not, raw.make_binary(BVOp::And, x, y, 8), 8),
                raw.make_binary(BVOp::Or, raw.make_unary(BVOp::Not, x, 8), raw.make_unary(BVOp::Not, y, 8), 8), 1),
            raw.make_binary(BVOp::Ne, raw.make_ite(c, x, x), x, 1),
        };

        for (BVNodeId bad : checks) {
            CHECK(raw.nodes()[bad].op != BVOp::Const);
            CertifiedSolveOutcome r = solve_nonzero_certified(raw, bad, opts);
            CHECK_EQ(r.status, SolveOutcome::Unsat);
            CHECK(r.cert_kind == ProofCertificateKind::LratSatProof);
            CHECK(r.constructed_without_rewrites);
            CHECK(r.independently_verified);
            CHECK(verify_lrat_proof(r.sat_proof).valid);
            const Sha256Digest expected_cnf = compute_certified_vc_cnf_sha256(raw, bad);
            const Sha256Digest actual_cnf = sha256_string(export_dimacs_cnf(canonicalize_sat_proof(r.sat_proof)));
            CHECK(expected_cnf == actual_cnf);
        }
    }
}

TEST_CASE("Formal Core - VC-Bound SHA-256 GPU Proof Bundle Prevents Forgery, Div-by-Zero, and Divergent Barriers") {
    Module safe_mod("safe_gpu");
    Function* safe_fn = build_safe_copy_kernel(safe_mod);

    Module unsafe_mod("unsafe_gpu");
    Function* unsafe_fn = build_unsafe_copy_kernel(unsafe_mod);

    Module div0_mod("div0_gpu");
    Function* div0_fn = build_div_zero_oob_kernel(div0_mod);

    target::SpirvOptions spv_opts;
    spv_opts.stage = target::SpirvStage::Compute;
    spv_opts.local_size_x = 64;
    spv_opts.local_size_spec_constants = false; // Certified SPIR-V binaries disallow pipeline SpecId overrides
    target::SpirvKernel spv = target::SpirvTarget::compile(*safe_fn, spv_opts);
    REQUIRE(!spv.words.empty());
    const std::vector<uint32_t>& spv_words = spv.words;

    GpuKernelContract contract;
    contract.local_size_x = 64;
    contract.buffers.push_back(GpuBufferSpec{0, 0, 2, 4, 16}); // dst: n * 4 bytes, 16B aligned
    contract.buffers.push_back(GpuBufferSpec{1, 0, 2, 4, 16}); // src: n * 4 bytes, 16B aligned
    contract.param_constraints.push_back(GpuParamConstraint{2, UINT32_MAX, 1, 1024, UINT32_MAX, 0});

    GpuProverOptions opts = contract.to_prover_options(2, 50000);
    opts.grid_size_x = 1;

    // 1. Safe kernel produces a fully VC-bound bundle verified in linear time (zero SAT search)
    GpuCertifiedBundle bundle = issue_gpu_mir_proof_bundle(*safe_fn, spv_words, contract, opts);
    REQUIRE(bundle.proven);
    REQUIRE(!bundle.vc_records.empty());

    bool has_lrat_record = false;
    for (const auto& rec : bundle.vc_records) {
        if (rec.cert_kind == ProofCertificateKind::LratSatProof) {
            has_lrat_record = true;
            CHECK(verify_lrat_proof(rec.sat_proof).valid);
        }
    }
    CHECK(has_lrat_record);

    std::string err;
    CHECK(verify_gpu_mir_proof_bundle(*safe_fn, bundle, spv_words, contract, opts, &err));

    // 2. Unsafe OOB kernel and div-by-zero kernel MUST fail bundle issuance
    CHECK(!issue_gpu_mir_proof_bundle(*unsafe_fn, spv_words, contract, opts).proven);
    CHECK(!issue_gpu_mir_proof_bundle(*div0_fn, spv_words, contract, opts).proven);

    // 3. Adversarial forgery #1: replay safe bundle against unsafe kernel -> REJECTED!
    CHECK(!verify_gpu_mir_proof_bundle(*unsafe_fn, bundle, spv_words, contract, opts, &err));

    // 4. Adversarial forgery #2: replace an LRAT proof with a valid dummy (x && !x) proof
    //    AND recompute vc_bundle_sha256 -> REJECTED because CNF SHA-256 does not match kernel VC!
    {
        GpuCertifiedBundle forged = bundle;
        for (auto& rec : forged.vc_records) {
            if (rec.cert_kind == ProofCertificateKind::LratSatProof) {
                rec.sat_proof = make_dummy_unsat_proof();
                rec.cnf_sha256 = sha256_string(export_dimacs_cnf(canonicalize_sat_proof(rec.sat_proof)));
                break;
            }
        }
        forged.vc_bundle_sha256 = sha256_gpu_vc_records(forged.vc_records);
        CHECK(!verify_gpu_mir_proof_bundle(*safe_fn, forged, spv_words, contract, opts, &err));
    }

    // 5. Adversarial forgery #3: claim ConstantFalse on a non-constant LRAT VC -> REJECTED!
    {
        GpuCertifiedBundle forged = bundle;
        for (auto& rec : forged.vc_records) {
            if (rec.cert_kind == ProofCertificateKind::LratSatProof) {
                rec.cert_kind = ProofCertificateKind::ConstantFalse;
                rec.sat_proof = SatProof{};
                rec.cnf_sha256 = Sha256Digest{};
                break;
            }
        }
        forged.vc_bundle_sha256 = sha256_gpu_vc_records(forged.vc_records);
        CHECK(!verify_gpu_mir_proof_bundle(*safe_fn, forged, spv_words, contract, opts, &err));
    }

    // 6. Adversarial forgery #4: tamper with receipt header (schema_version / proven counts) or prover opts
    {
        GpuCertifiedBundle forged = bundle;
        forged.receipt.schema_version = 1;
        CHECK(!verify_gpu_mir_proof_bundle(*safe_fn, forged, spv_words, contract, opts, &err));

        GpuCertifiedBundle inflated = bundle;
        inflated.receipt.global_accesses_proven += 10;
        CHECK(!verify_gpu_mir_proof_bundle(*safe_fn, inflated, spv_words, contract, opts, &err));

        GpuProverOptions bad_opts = opts;
        bad_opts.grid_size_x = 16;
        CHECK(!verify_gpu_mir_proof_bundle(*safe_fn, bundle, spv_words, contract, bad_opts, &err));
    }

    // 7. Adversarial forgery #5: tamper with SPIR-V words or contract -> SHA-256 REJECTS!
    {
        std::vector<uint32_t> bad_spv = spv_words;
        if (!bad_spv.empty()) bad_spv[bad_spv.size() - 1] ^= 1u;
        CHECK(!verify_gpu_mir_proof_bundle(*safe_fn, bundle, bad_spv, contract, opts, &err));

        GpuKernelContract bad_contract = contract;
        bad_contract.local_size_x = 128;
        CHECK(!verify_gpu_mir_proof_bundle(*safe_fn, bundle, spv_words, bad_contract, opts, &err));
    }

    // 8. Barrier uniformity VCs: uniform barrier certifies & verifies; divergent barrier is rejected!
    {
        Module bar_ok_mod("bar_ok");
        Function* bar_ok_fn = build_uniform_barrier_kernel(bar_ok_mod);
        Module bar_bad_mod("bar_bad");
        Function* bar_bad_fn = build_divergent_barrier_kernel(bar_bad_mod);

        GpuKernelContract bcontract;
        bcontract.local_size_x = 64;
        bcontract.buffers.push_back(GpuBufferSpec{0, 0, 1, 4, 16});
        bcontract.param_constraints.push_back(GpuParamConstraint{1, UINT32_MAX, 1, 1024, UINT32_MAX, 0});
        GpuProverOptions bopts = bcontract.to_prover_options(2, 50000);
        bopts.grid_size_x = 1;

        target::SpirvKernel bspv = target::SpirvTarget::compile(*bar_ok_fn, spv_opts);
        REQUIRE(!bspv.words.empty());

        GpuCertifiedBundle bbundle = issue_gpu_mir_proof_bundle(*bar_ok_fn, bspv.words, bcontract, bopts);
        REQUIRE(bbundle.proven);
        CHECK_EQ(bbundle.receipt.barriers_proven, 1u);
        CHECK(verify_gpu_mir_proof_bundle(*bar_ok_fn, bbundle, bspv.words, bcontract, bopts, &err));

        CHECK(!issue_gpu_mir_proof_bundle(*bar_bad_fn, bspv.words, bcontract, bopts).proven);
    }

    // 9. Legacy verify_gpu_memory_safety also rejects reachable div-by-zero (no domain_assumption bypass)
    {
        GpuMemorySafetyResult div_res = verify_gpu_memory_safety(*div0_fn, opts);
        CHECK(!div_res.is_safe());
        CHECK(div_res.is_counterexample());
    }

    // 10. End-to-end MIR + SPIR-V binary certified proof bundle (zero SAT search verification)
    {
        GpuCertifiedBundle e2e = issue_gpu_mir_spirv_proof_bundle(*safe_fn, spv_words, contract, opts);
        REQUIRE(e2e.proven);
        REQUIRE(e2e.spirv_equiv_proven);
        REQUIRE(!e2e.spirv_equiv_records.empty());
        CHECK(verify_gpu_mir_spirv_proof_bundle(*safe_fn, e2e, spv_words, contract, opts, &err));

        // Compiling a DIFFERENT kernel's SPIR-V binary fails end-to-end issuance against safe_fn!
        target::SpirvKernel wrong_spv = target::SpirvTarget::compile(*unsafe_fn, spv_opts);
        REQUIRE(!wrong_spv.words.empty());
        GpuCertifiedBundle mismatched = issue_gpu_mir_spirv_proof_bundle(*safe_fn, wrong_spv.words, contract, opts);
        CHECK(!mismatched.proven);

        // Tampering with spirv_equiv_records is rejected even after recomputing spirv_equiv_bundle_sha256
        GpuCertifiedBundle forged_eq = e2e;
        forged_eq.spirv_equiv_records[0].vc_name = "tampered";
        forged_eq.spirv_equiv_bundle_sha256 = sha256_gpu_vc_records(forged_eq.spirv_equiv_records);
        CHECK(!verify_gpu_mir_spirv_proof_bundle(*safe_fn, forged_eq, spv_words, contract, opts, &err));

        // C2: Secondary OpEntryPoint smuggled in SPIR-V binary MUST be rejected
        {
            spirv::Module dup_mod;
            std::string perr;
            REQUIRE(spirv::parse_binary(spv_words, dup_mod, &perr));
            REQUIRE(dup_mod.entry_points.size() == 1);
            auto ep2 = dup_mod.entry_points[0];
            ep2.name = "evil_main";
            dup_mod.entry_points.push_back(ep2);
            std::vector<uint32_t> dup_words = spirv::write(dup_mod);
            CHECK(!issue_gpu_mir_spirv_proof_bundle(*safe_fn, dup_words, contract, opts).proven);
        }

        // C3: Specialization constants (both BuiltInWorkgroupSize SpecId 0..2 and OpSpecConstantFalse) MUST be rejected
        {
            target::SpirvOptions spec_wg_opts = spv_opts;
            spec_wg_opts.local_size_spec_constants = true;
            target::SpirvKernel spec_wg_spv = target::SpirvTarget::compile(*safe_fn, spec_wg_opts);
            REQUIRE(!spec_wg_spv.words.empty());
            CHECK(!issue_gpu_mir_spirv_proof_bundle(*safe_fn, spec_wg_spv.words, contract, opts).proven);

            spirv::Module spec_mod;
            std::string perr;
            REQUIRE(spirv::parse_binary(spv_words, spec_mod, &perr));
            spirv::Id tb = spec_mod.t_bool();
            spirv::Id sc_id = spec_mod.new_id();
            spec_mod.globals.push_back(spirv::Inst(spv::OpSpecConstantFalse, tb, sc_id));
            std::vector<uint32_t> spec_words = spirv::write(spec_mod);
            CHECK(!issue_gpu_mir_spirv_proof_bundle(*safe_fn, spec_words, contract, opts).proven);
        }

        // C4: Replacing OpControlBarrier with OpMemoryBarrier in a barrier kernel MUST be rejected
        {
            Module bar_mod("bar_c4");
            Function* bar_fn = build_uniform_barrier_kernel(bar_mod);
            GpuKernelContract bc;
            bc.local_size_x = 64;
            bc.buffers.push_back(GpuBufferSpec{0, 0, 1, 4, 16});
            bc.param_constraints.push_back(GpuParamConstraint{1, UINT32_MAX, 1, 1024, UINT32_MAX, 0});
            GpuProverOptions bo = bc.to_prover_options(2, 50000);
            bo.grid_size_x = 1;
            target::SpirvKernel bspv = target::SpirvTarget::compile(*bar_fn, spv_opts);
            REQUIRE(!bspv.words.empty());
            // Clean barrier binary certifies end-to-end
            GpuCertifiedBundle bar_e2e = issue_gpu_mir_spirv_proof_bundle(*bar_fn, bspv.words, bc, bo);
            CHECK(bar_e2e.proven);
            CHECK(bar_e2e.spirv_equiv_proven);
            CHECK(verify_gpu_mir_spirv_proof_bundle(*bar_fn, bar_e2e, bspv.words, bc, bo, &err));

            // Weakened OpControlBarrier -> OpMemoryBarrier MUST fail!
            spirv::Module weak_mod;
            std::string perr;
            REQUIRE(spirv::parse_binary(bspv.words, weak_mod, &perr));
            bool replaced = false;
            for (auto& fn : weak_mod.functions) {
                for (auto& blk : fn.blocks) {
                    for (auto& inst : blk.insts) {
                        if (inst.op == spv::OpControlBarrier && inst.operands.size() >= 3) {
                            spirv::Id mem_scope = inst.operands[1].value;
                            spirv::Id mem_sem = inst.operands[2].value;
                            inst = spirv::Inst(spv::OpMemoryBarrier).id(mem_scope).id(mem_sem);
                            replaced = true;
                        }
                    }
                }
            }
            REQUIRE(replaced);
            std::vector<uint32_t> weak_words = spirv::write(weak_mod);
            CHECK(!issue_gpu_mir_spirv_proof_bundle(*bar_fn, weak_words, bc, bo).proven);
        }
    }
}

#ifdef BRASS_STANDALONE_TEST
BRASS_TEST_MAIN()
#endif
