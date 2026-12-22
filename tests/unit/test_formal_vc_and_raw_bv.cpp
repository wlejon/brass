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

TEST_CASE("FormalBitblast: Exact SiToFp, FpToSi, and bounded-int FAdd/FSub bitblasting") {
    using namespace brass::verify;
    CertifiedSolveOptions copts;
    copts.max_sat_conflicts = 50000;
    copts.require_checked_proof = true;
    copts.prefer_lrat_only = true;
    copts.retain_sat_proof = true;

    // 1) Round-trip SiToFp(i32 -> f64) -> FpToSi(f64 -> i32/i64) + NaN-box bound under raw_no_rewrite=true.
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId x32 = ctx.make_var("x", 32);
        BVNodeId f = ctx.make_unary(BVOp::SiToFp, x32, 64);
        BVNodeId back32 = ctx.make_unary(BVOp::FpToSi, f, 32);
        BVNodeId back64 = ctx.make_unary(BVOp::FpToSi, f, 64);
        BVNodeId diff32 = ctx.make_binary(BVOp::Ne, back32, x32, 1);
        BVNodeId diff64 = ctx.make_binary(BVOp::Ne, back64, ctx.make_sext(x32, 32), 1);
        BVNodeId not_num = ctx.make_binary(BVOp::Ugt, f, ctx.make_const(0xFFF8000000000000ULL, 64), 1);
        BVNodeId is_nan = ctx.make_unary(BVOp::Not, ctx.make_binary(BVOp::FEq, f, f, 1), 1);
        BVNodeId bad = ctx.make_binary(BVOp::Or, ctx.make_binary(BVOp::Or, diff32, diff64, 1),
                                       ctx.make_binary(BVOp::Or, not_num, is_nan, 1), 1);
        auto res = solve_nonzero_certified(ctx, bad, copts);
        CHECK(res.status == SolveOutcome::Unsat);
        CHECK(res.independently_verified);
        CHECK(res.cert_kind == ProofCertificateKind::LratSatProof);
    }

    // 2) Exact bounded-int FAdd/FSub + box_f64_bits peel + FpToSi_i64 trunc_i32 == wrap32 add/sub.
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId a32 = ctx.make_var("a", 32);
        BVNodeId b32 = ctx.make_var("b", 32);
        BVNodeId fa = ctx.make_unary(BVOp::SiToFp, a32, 64);
        BVNodeId fb = ctx.make_unary(BVOp::SiToFp, b32, 64);
        BVNodeId fsum = ctx.make_binary(BVOp::FAdd, fa, fb, 64);
        BVNodeId fsum_boxed = ctx.make_ite(ctx.make_binary(BVOp::FNe, fsum, fsum, 1),
                                           ctx.make_const(0x7FF8000000000000ULL, 64), fsum);
        BVNodeId fdiff = ctx.make_binary(BVOp::FSub, fa, fb, 64);
        BVNodeId sum32 = ctx.make_extract(ctx.make_unary(BVOp::FpToSi, fsum_boxed, 64), 31, 0);
        BVNodeId diff32 = ctx.make_extract(ctx.make_unary(BVOp::FpToSi, fdiff, 64), 31, 0);
        BVNodeId bad = ctx.make_binary(
            BVOp::Or,
            ctx.make_binary(BVOp::Ne, sum32, ctx.make_binary(BVOp::Add, a32, b32, 32), 1),
            ctx.make_binary(BVOp::Ne, diff32, ctx.make_binary(BVOp::Sub, a32, b32, 32), 1), 1);
        auto res = solve_nonzero_certified(ctx, bad, copts);
        CHECK(res.status == SolveOutcome::Unsat);
        CHECK(res.independently_verified);
        CHECK(res.cert_kind == ProofCertificateKind::LratSatProof);

        // Negative: 32-bit FpToSi saturates on INT32_MAX + 1, so it MUST NOT equal wrapping add32!
        BVNodeId sat32 = ctx.make_unary(BVOp::FpToSi, fsum, 32);
        BVNodeId ovf_diff = ctx.make_binary(BVOp::Ne, sat32, ctx.make_binary(BVOp::Add, a32, b32, 32), 1);
        auto cex = solve_nonzero_certified(ctx, ovf_diff, copts);
        CHECK(cex.status == SolveOutcome::Sat);
        CHECK(cex.independently_verified);
    }

    // 3) General FpToSi(f64 -> i32 / i64) boundary conformance vs eval_concrete.
    {
        const uint64_t edges[] = {
            0x0000000000000000ULL, // +0.0
            0x8000000000000000ULL, // -0.0
            0x0000000000000001ULL, // smallest positive subnormal
            0x3FECCCCCCCCCCCCCULL, // +0.9
            0xBFECCCCCCCCCCCCCULL, // -0.9
            0xBFFE666666666666ULL, // -1.9
            0x7FF8000000000000ULL, // qNaN
            0x7FF0000000000000ULL, // +Inf
            0xFFF0000000000000ULL, // -Inf
            0x41DFFFFFFFC00000ULL, // +2147483647.0 (INT32_MAX)
            0x41DFFFFFFFE00000ULL, // +2147483647.5
            0xC1E0000000000000ULL, // -2147483648.0 (INT32_MIN)
            0x41E0000000000000ULL, // +2^31
            0x43DFFFFFFFFFFFFFULL, // 2^63 - 1024 (largest f64 < 2^63)
            0x43E0000000000000ULL, // +2^63
            0xC3E0000000000000ULL, // -2^63
        };
        for (uint64_t bits : edges) {
            BVContext ctx(/*raw_no_rewrite=*/true);
            BVNodeId v = ctx.make_var("d", 64);
            BVNodeId eq_v = ctx.make_binary(BVOp::Eq, v, ctx.make_const(bits, 64), 1);
            BVNodeId i32n = ctx.make_unary(BVOp::FpToSi, v, 32);
            BVNodeId i64n = ctx.make_unary(BVOp::FpToSi, v, 64);
            const std::vector<uint64_t> model = {bits};
            const uint64_t exp32 = ctx.eval_concrete(i32n, model);
            const uint64_t exp64 = ctx.eval_concrete(i64n, model);
            BVNodeId bad = ctx.make_binary(
                BVOp::And, eq_v,
                ctx.make_binary(
                    BVOp::Or,
                    ctx.make_binary(BVOp::Ne, i32n, ctx.make_const(exp32, 32), 1),
                    ctx.make_binary(BVOp::Ne, i64n, ctx.make_const(exp64, 64), 1), 1), 1);
            auto res = solve_nonzero_certified(ctx, bad, copts);
            CHECK(res.status == SolveOutcome::Unsat);
            CHECK(res.independently_verified);
        }
    }

    // 4) Exact SiToFp(ZExt(u32)) roundtrip, FpToSi(FNeg(SiToFp(i32))) == -sext(i32),
    //    and IEEE-754 -0.0 preservation: FAdd(FNeg(+0.0), -0.0) must NOT equal +0.0!
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId u32 = ctx.make_var("u", 32);
        BVNodeId z64 = ctx.make_zext(u32, 32);
        BVNodeId f_u32 = ctx.make_unary(BVOp::SiToFp, z64, 64);
        BVNodeId rt64 = ctx.make_unary(BVOp::FpToSi, f_u32, 64);
        BVNodeId bad_zext = ctx.make_binary(BVOp::Ne, rt64, z64, 1);
        auto rz = solve_nonzero_certified(ctx, bad_zext, copts);
        CHECK(rz.status == SolveOutcome::Unsat);
        CHECK(rz.independently_verified);
        CHECK(rz.cert_kind == ProofCertificateKind::LratSatProof);

        BVNodeId s32 = ctx.make_var("s", 32);
        BVNodeId s64 = ctx.make_sext(s32, 32);
        BVNodeId f_neg = ctx.make_unary(BVOp::FNeg, ctx.make_unary(BVOp::SiToFp, s64, 64), 64);
        BVNodeId neg_rt = ctx.make_unary(BVOp::FpToSi, f_neg, 64);
        BVNodeId expected_neg = ctx.make_unary(BVOp::Neg, s64, 64);
        BVNodeId bad_fneg = ctx.make_binary(BVOp::Ne, neg_rt, expected_neg, 1);
        auto rn = solve_nonzero_certified(ctx, bad_fneg, copts);
        CHECK(rn.status == SolveOutcome::Unsat);
        CHECK(rn.independently_verified);
        CHECK(rn.cert_kind == ProofCertificateKind::LratSatProof);

        // Soundness guard: FAdd(FNeg(SiToFp(0)), -0.0) == -0.0 (bit 63 == 1), so claiming == +0.0 must NOT be Unsat!
        BVNodeId f_neg_zero = ctx.make_unary(BVOp::FNeg, ctx.make_unary(BVOp::SiToFp, ctx.make_const(0, 32), 64), 64);
        BVNodeId neg_zero_c = ctx.make_const(0x8000000000000000ULL, 64);
        BVNodeId sum_nz = ctx.make_binary(BVOp::FAdd, f_neg_zero, neg_zero_c, 64);
        BVNodeId claim_pos_zero = ctx.make_binary(BVOp::Ne, sum_nz, ctx.make_const(0, 64), 1);
        auto rnz = solve_nonzero_certified(ctx, claim_pos_zero, copts);
        CHECK(rnz.status != SolveOutcome::Unsat);
    }
}

TEST_CASE("Formal BV - Wide (>64-bit) Concrete Evaluation & Raw-No-Rewrite Certified Solving") {
    CertifiedSolveOptions copts;
    copts.require_checked_proof = true;
    copts.prefer_lrat_only = true;
    copts.retain_sat_proof = true;
    copts.max_sat_conflicts = 50000;

    // 1) Raw 128-bit Concat + Extract(127, 64) roundtrip must NOT trigger spurious SAT in concrete search
    //    and must certify UNSAT with an LRAT proof!
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId lo = ctx.make_var("lo", 64);
        BVNodeId hi = ctx.make_var("hi", 64);
        BVNodeId c128 = ctx.make_concat(hi, lo);
        BVNodeId ex_hi = ctx.make_extract(c128, 127, 64);
        BVNodeId ex_lo = ctx.make_extract(c128, 63, 0);
        BVNodeId diff_hi = ctx.make_binary(BVOp::Ne, ex_hi, hi, 1);
        BVNodeId diff_lo = ctx.make_binary(BVOp::Ne, ex_lo, lo, 1);
        BVNodeId bad = ctx.make_binary(BVOp::Or, diff_hi, diff_lo, 1);

        // Concrete evaluation must be exact on nonzero hi/lo (never truncate hi to 0!).
        std::vector<uint64_t> sample = {0x1122334455667788ULL, 0x99AABBCCDDEEFF01ULL};
        CHECK_EQ(ctx.eval_concrete(ex_lo, sample), sample[0]);
        CHECK_EQ(ctx.eval_concrete(ex_hi, sample), sample[1]);
        CHECK_EQ(ctx.eval_concrete(bad, sample), 0ULL);

        auto res = solve_nonzero_certified(ctx, bad, copts);
        CHECK(res.status == SolveOutcome::Unsat);
        CHECK(res.independently_verified);
        CHECK(res.cert_kind == ProofCertificateKind::LratSatProof);
    }

    // 2) Negative: 128-bit Var whose difference lives strictly in bits [64..127] must return Sat
    //    and verify via eval_concrete_wide (no UB shifting >=64, no dropped upper-limb model)!
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId v128 = ctx.make_var("xmm0", 128);
        BVNodeId hi = ctx.make_extract(v128, 127, 64);
        BVNodeId bad = ctx.make_binary(BVOp::Eq, hi, ctx.make_const(0xCAFEBABE12345678ULL, 64), 1);

        uint64_t out_val = 0;
        std::vector<std::vector<uint64_t>> wide_ok = {{0ULL, 0xCAFEBABE12345678ULL}};
        std::vector<std::vector<uint64_t>> wide_no = {{0xCAFEBABE12345678ULL, 0ULL}};
        CHECK(ctx.eval_concrete_wide(bad, wide_ok, out_val));
        CHECK_EQ(out_val, 1ULL);
        CHECK(ctx.eval_concrete_wide(bad, wide_no, out_val));
        CHECK_EQ(out_val, 0ULL);

        auto res = solve_nonzero_certified(ctx, bad, copts);
        CHECK(res.status == SolveOutcome::Sat);
        CHECK(res.independently_verified);
    }

    // 3) 256-bit Concat + Xor + Extract(255, 192) self-cancellation under raw_no_rewrite=true!
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId q0 = ctx.make_var("q0", 64);
        BVNodeId q1 = ctx.make_var("q1", 64);
        BVNodeId q2 = ctx.make_var("q2", 64);
        BVNodeId q3 = ctx.make_var("q3", 64);
        BVNodeId lo128 = ctx.make_concat(q1, q0);
        BVNodeId hi128 = ctx.make_concat(q3, q2);
        BVNodeId v256 = ctx.make_concat(hi128, lo128);
        BVNodeId x256 = ctx.make_binary(BVOp::Xor, v256, v256, 256);
        BVNodeId top64 = ctx.make_extract(x256, 255, 192);
        BVNodeId bad = ctx.make_binary(BVOp::Ne, top64, ctx.make_const(0, 64), 1);

        auto res = solve_nonzero_certified(ctx, bad, copts);
        CHECK(res.status == SolveOutcome::Unsat);
        CHECK(res.independently_verified);
        CHECK(res.cert_kind == ProofCertificateKind::LratSatProof);
    }

    // 4) Wide Ite condition (nonzero ONLY in upper limb [64..127]) MUST pick true branch!
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId cond128 = ctx.make_concat(ctx.make_const(1, 64), ctx.make_const(0, 64));
        BVNodeId picked = ctx.make_ite(cond128, ctx.make_const(1, 64), ctx.make_const(2, 64));
        BVNodeId bad = ctx.make_binary(BVOp::Ne, picked, ctx.make_const(1, 64), 1);

        bool root_nz = true;
        CHECK(ctx.eval_concrete_nonzero_exact(bad, {}, root_nz));
        CHECK(!root_nz);

        auto res = solve_nonzero_certified(ctx, bad, copts);
        CHECK(res.status == SolveOutcome::Unsat);
        CHECK(res.independently_verified);
        CHECK(res.cert_kind == ProofCertificateKind::LratSatProof);
    }

    // 5) Wide bad_cond root (>64-bit) with low64 == 0 and high64 != 0 must be Sat & verified!
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId wide_root = ctx.make_concat(ctx.make_const(1, 64), ctx.make_const(0, 64));
        bool root_nz = false;
        CHECK(ctx.eval_concrete_nonzero_exact(wide_root, {}, root_nz));
        CHECK(root_nz);

        auto res = solve_nonzero_certified(ctx, wide_root, copts);
        CHECK(res.status == SolveOutcome::Sat);
        CHECK(res.independently_verified);
    }

    // 6) Wide Const(w=128) must zero-extend bits [64..127] without shift-wrap UB!
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId c128 = ctx.make_const(0xFFULL, 128);
        BVNodeId hi64 = ctx.make_extract(c128, 127, 64);
        BVNodeId bad = ctx.make_binary(BVOp::Ne, hi64, ctx.make_const(0, 64), 1);
        auto res = solve_nonzero_certified(ctx, bad, copts);
        CHECK(res.status == SolveOutcome::Unsat);
        CHECK(res.independently_verified);
    }

    // 7) Unmodeled wide op (128-bit Add) must NEVER falsely claim SatModelVerified or abort!
    {
        BVContext ctx(/*raw_no_rewrite=*/true);
        BVNodeId x = ctx.make_var("x", 128);
        BVNodeId y = ctx.make_var("y", 128);
        BVNodeId sum = ctx.make_binary(BVOp::Add, x, y, 128);
        BVNodeId five = ctx.make_concat(ctx.make_const(0, 64), ctx.make_const(5, 64));
        BVNodeId eq5 = ctx.make_binary(BVOp::Eq, sum, five, 1);

        bool root_nz = false;
        CHECK(!ctx.eval_concrete_nonzero_exact(eq5, {0ULL, 0ULL}, root_nz));

        auto res = solve_nonzero_certified(ctx, eq5, copts);
        CHECK(res.status == SolveOutcome::Unknown);
        CHECK(!res.independently_verified);
    }
}

#ifdef BRASS_STANDALONE_TEST
BRASS_TEST_MAIN()
#endif
