#include "test_framework.hpp"

#include <brass/codegen/kernel_jit.hpp>
#include <brass/mir/block.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/cross_module.hpp>
#include <brass/mir/gpu_opt.hpp>
#include <brass/mir/instruction.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/mir/uses.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/target/spirv/spirv_binary_reader.hpp>
#include <brass/target/spirv_target.hpp>
#include <brass/verify/gpu_kernel_prover.hpp>
#include <brass/verify/gpu_kernel_sandbox.hpp>
#include <brass/verify/gpu_proof_receipt.hpp>
#include <brass/verify/gpu_sandbox_instrument.hpp>
#include <brass/verify/gpu_verified_tuner.hpp>

using namespace brass;
using namespace brass::codegen;
using namespace brass::verify;

TEST_CASE("gpu_proof_receipt_issue_verify_roundtrip_and_tamper") {
    Module mod("receipt_mod");
    Function* fn = mod.create_function(
        "vec_copy", Type::void_type(), {Type::ptr(), Type::ptr(), Type::i32()});
    KernelBuilder kb(mod, fn);
    Builder& b = kb.builder();
    BasicBlock* entry = b.append_block("entry");
    b.position_at_end(entry);
    Value* src = b.add_block_param(entry, Type::ptr());
    Value* dst = b.add_block_param(entry, Type::ptr());
    Value* n = b.add_block_param(entry, Type::i32());
    Value* gid = kb.global_tid_x();
    kb.if_then(b.build_ult(gid, n), [&] {
        Value* v = kb.load_f32_indexed(src, gid, 4, 0);
        kb.store_f32_indexed(dst, gid, v, 4, 0);
    });
    b.build_ret_void();
    fn->rebuild_cfg_predecessors();

    GpuKernelContract contract;
    contract.local_size_x = 64;
    contract.buffers = {
        GpuBufferSpec{0, 0, 2, 4, 4, -1, -1, 1},
        GpuBufferSpec{1, 0, 2, 4, 4, -1, -1, 1},
    };
    contract.param_constraints = {{2, UINT32_MAX, 1, 0}};

    target::SpirvOptions spv_opts;
    spv_opts.stage = target::SpirvStage::Compute;
    spv_opts.local_size_x = 64;
    target::SpirvKernel spv = target::SpirvTarget::compile(*fn, spv_opts);
    REQUIRE(!spv.words.empty());

    spirv::Module spv_mod;
    REQUIRE(spirv::parse_binary(spv.words, spv_mod));
    const GpuProverOptions popts = contract.to_prover_options(2, 4000);
    const GpuMemorySafetyResult mem = verify_spirv_memory_safety(spv_mod, popts);
    const BarrierUniformityResult bar = verify_spirv_barrier_uniformity(spv_mod, popts);
    REQUIRE(mem.is_safe());
    REQUIRE(bar.is_uniform());

    const GpuProofReceipt r = issue_gpu_proof_receipt(spv.words, contract, mem, bar);
    CHECK(r.is_pure_proven());
    std::string err;
    CHECK(verify_gpu_proof_receipt(r, spv.words, contract, &err, true));

    const std::vector<uint8_t> blob = serialize_gpu_proof_receipt(r);
    GpuProofReceipt decoded;
    CHECK(deserialize_gpu_proof_receipt(blob, decoded));
    CHECK(verify_gpu_proof_receipt(decoded, spv.words, contract, &err, true));

    // Reject mutated SPIR-V word.
    std::vector<uint32_t> bad_words = spv.words;
    bad_words.back() ^= 1u;
    CHECK(!verify_gpu_proof_receipt(decoded, bad_words, contract, &err, false));

    // Reject mutated contract.
    GpuKernelContract bad_contract = contract;
    bad_contract.buffers[0].elem_scale = 2;
    CHECK(!verify_gpu_proof_receipt(decoded, spv.words, bad_contract, &err, false));

    // Reject mutated codegen fingerprint hash.
    GpuProofReceipt bad_fp = decoded;
    bad_fp.codegen_fp_hash ^= 0x12345678ULL;
    CHECK(!verify_gpu_proof_receipt(bad_fp, spv.words, contract, &err, false));
}

TEST_CASE("gpu_sandbox_selective_clamping") {
    Module mod("selective_clamp_mod");
    Function* fn = mod.create_function(
        "indirect_gather", Type::void_type(),
        {Type::ptr(), Type::ptr(), Type::ptr(), Type::i32()});
    KernelBuilder kb(mod, fn);
    Builder& b = kb.builder();
    BasicBlock* entry = b.append_block("entry");
    b.position_at_end(entry);
    Value* idx_buf = b.add_block_param(entry, Type::ptr());
    Value* tbl_buf = b.add_block_param(entry, Type::ptr());
    Value* out_buf = b.add_block_param(entry, Type::ptr());
    Value* n = b.add_block_param(entry, Type::i32());

    Value* gid = kb.global_tid_x();
    kb.if_then(b.build_ult(gid, n), [&] {
        Value* gathered_idx = kb.load_i32_indexed(idx_buf, gid, 4, 0);
        Value* val = kb.load_f32_indexed(tbl_buf, gathered_idx, 4, 0);
        kb.store_f32_indexed(out_buf, gid, val, 4, 0);
    });
    b.build_ret_void();
    fn->rebuild_cfg_predecessors();

    GpuProverOptions popts;
    popts.local_size_x = 64;
    popts.loop_unroll_bound = 2;
    popts.buffers = {
        GpuBufferSpec{0, 0, 3, 4, 4, -1, -1, 1},
        GpuBufferSpec{1, 0, 3, 4, 4, -1, -1, 1},
        GpuBufferSpec{2, 0, 3, 4, 4, -1, -1, 1},
    };
    popts.param_constraints = {{3, UINT32_MAX, 1, 0}};

    // Directly test selective clamping: idx_buf[gid] and out_buf[gid] skipped, tbl_buf[gathered_idx] clamped.
    Module mod_clamp("selective_direct");
    CrossModuleLinkResult lr = import_function_into_module(mod_clamp, mod, fn->name());
    REQUIRE(lr.ok && lr.imported);
    const GpuClampResult cr = instrument_unproven_gpu_accesses(*lr.imported, popts);
    CHECK(cr.ok);
    CHECK(cr.skipped_proven_accesses == 2);
    CHECK(cr.clamped_global_loads == 1);
    CHECK(cr.clamped_global_stores == 0);

    // End-to-end harden_and_verify_gpu_sandbox produces HybridSmtClamped and safe final SPIR-V.
    GpuHardenOptions hopts;
    hopts.sandbox_opts.spirv_opts.stage = target::SpirvStage::Compute;
    hopts.sandbox_opts.spirv_opts.local_size_x = 64;
    hopts.sandbox_opts.prover_opts = popts;
    const GpuHardenResult hres = harden_and_verify_gpu_sandbox(*fn, hopts);
    CHECK(hres.passed());
    CHECK(hres.tier == HardeningTier::HybridSmtClamped);
    CHECK(hres.clamp.skipped_proven_accesses == 2);
    CHECK(hres.clamp.clamped_global_loads == 1);
    CHECK(hres.clamp.clamped_global_stores == 0);
}

TEST_CASE("gpu_proof_guided_opt_sdiv_clamp_and_vec4") {
    // 1. Non-negative sdiv/smod -> udiv/umod and redundant lower-zero clamp elimination.
    {
        Module mod("proof_opt_sdiv");
        Function* fn = mod.create_function(
            "coord_div", Type::void_type(),
            {Type::ptr(), Type::ptr(), Type::i32(), Type::i32()});
        KernelBuilder kb(mod, fn);
        Builder& b = kb.builder();
        BasicBlock* entry = b.append_block("entry");
        b.position_at_end(entry);
        Value* src = b.add_block_param(entry, Type::ptr());
        Value* dst = b.add_block_param(entry, Type::ptr());
        Value* w = b.add_block_param(entry, Type::i32());
        Value* h = b.add_block_param(entry, Type::i32());
        Value* gid = kb.global_tid_x();
        kb.if_then(b.build_slt(gid, b.build_mul(w, h)), [&] {
            Value* clamped_x = b.build_select(b.build_slt(gid, kb.const_i32(0)), kb.const_i32(0), gid);
            Value* row = b.build_sdiv(clamped_x, w);
            Value* col = b.build_smod(clamped_x, w);
            Value* idx = b.build_add(b.build_mul(row, w), col);
            kb.store_f32_indexed(dst, idx, kb.load_f32_indexed(src, idx, 4, 0), 4, 0);
        });
        b.build_ret_void();
        fn->rebuild_cfg_predecessors();

        GpuKernelContract c;
        c.local_size_x = 64;
        c.buffers = {
            GpuBufferSpec{0, 0, 2, 4, 4, 3, -1, 1},
            GpuBufferSpec{1, 0, 2, 4, 4, 3, -1, 1},
        };
        c.param_constraints = {{2, UINT32_MAX, 1, 0}, {3, UINT32_MAX, 1, 0}};

        GpuOptOptions opts;
        opts.enable_load_coalesce = false;
        opts.contract = &c;
        CHECK(run_proof_guided_gpu_opt(*fn, mod, &c, opts));

        size_t sdiv_cnt = 0, udiv_cnt = 0, smod_cnt = 0, umod_cnt = 0, sel_cnt = 0;
        for (const BasicBlock* bb : fn->blocks()) {
            for (const Instruction* inst : *bb) {
                if (inst->opcode() == Opcode::sdiv) ++sdiv_cnt;
                if (inst->opcode() == Opcode::udiv) ++udiv_cnt;
                if (inst->opcode() == Opcode::smod) ++smod_cnt;
                if (inst->opcode() == Opcode::umod) ++umod_cnt;
                if (inst->opcode() == Opcode::select) ++sel_cnt;
            }
        }
        CHECK(sdiv_cnt == 0);
        CHECK(smod_cnt == 0);
        CHECK(udiv_cnt == 1);
        CHECK(umod_cnt == 1);
        CHECK(sel_cnt == 0);
    }

    // 2. Contract-aware vec4 coalescing: loop IV aligned step 4 + base_alignment>=16 vs base_alignment=4.
    auto make_strided4_loop = [](Module& mod, const char* name) -> Function* {
        Function* fn = mod.create_function(name, Type::void_type(), {Type::ptr(), Type::ptr(), Type::i32()});
        KernelBuilder kb(mod, fn);
        Builder& b = kb.builder();
        BasicBlock* entry = b.append_block("entry");
        BasicBlock* hdr = b.append_block("hdr");
        BasicBlock* body = b.append_block("body");
        BasicBlock* done = b.append_block("done");
        b.position_at_end(entry);
        Value* src = b.add_block_param(entry, Type::ptr());
        Value* dst = b.add_block_param(entry, Type::ptr());
        Value* n4 = b.add_block_param(entry, Type::i32());
        Value* init_i = b.build_shl(kb.tid_x(), kb.const_i32(2));
        Value* stride = kb.const_i32(256 * 4);
        b.build_br(hdr, {init_i});
        b.position_at_end(hdr);
        Value* iv = b.add_block_param(hdr, Type::i32());
        b.build_br_if(b.build_ult(iv, n4), body, {}, done, {});
        b.position_at_end(body);
        for (int k = 0; k < 4; ++k) {
            Value* idx = (k == 0) ? iv : b.build_add(iv, kb.const_i32(k));
            Value* v = kb.load_f32_indexed(src, idx, 4, 0);
            kb.store_f32_indexed(dst, idx, v, 4, 0);
        }
        b.build_br(hdr, {b.build_add(iv, stride)});
        b.position_at_end(done);
        b.build_ret_void();
        fn->rebuild_cfg_predecessors();
        return fn;
    };

    {
        Module mod("coal_aligned");
        Function* fn = make_strided4_loop(mod, "coal_ok");
        GpuKernelContract c16;
        c16.local_size_x = 256;
        c16.buffers = {
            GpuBufferSpec{0, 0, 2, 4, 16, -1, -1, 1},
            GpuBufferSpec{1, 0, 2, 4, 16, -1, -1, 1},
        };
        c16.param_constraints = {{2, UINT32_MAX, 4, 0, UINT32_MAX, 4}};
        CHECK(coalesce_gpu_v4_accesses(*fn, true, &c16));
        size_t vld = 0, vst = 0;
        for (const BasicBlock* bb : fn->blocks()) {
            for (const Instruction* inst : *bb) {
                if (inst->opcode() == Opcode::vload) ++vld;
                if (inst->opcode() == Opcode::vstore) ++vst;
            }
        }
        CHECK(vld == 1);
        CHECK(vst == 1);
    }

    {
        Module mod("coal_unaligned");
        Function* fn = make_strided4_loop(mod, "coal_skip");
        GpuKernelContract c4;
        c4.local_size_x = 256;
        c4.buffers = {
            GpuBufferSpec{0, 0, 2, 4, 4, -1, -1, 1},
            GpuBufferSpec{1, 0, 2, 4, 4, -1, -1, 1},
        };
        c4.param_constraints = {{2, UINT32_MAX, 4, 0, UINT32_MAX, 4}};
        CHECK(!coalesce_gpu_v4_accesses(*fn, true, &c4));
    }
}

TEST_CASE("gpu_verified_auto_tuner_rejects_unsound_and_picks_fastest") {
    Module mod("tuner_ref_mod");
    Function* ref_fn = mod.create_function(
        "saxpy_div", Type::void_type(), {Type::ptr(), Type::ptr(), Type::i32()});
    KernelBuilder kb(mod, ref_fn);
    Builder& b = kb.builder();
    BasicBlock* entry = b.append_block("entry");
    b.position_at_end(entry);
    Value* src = b.add_block_param(entry, Type::ptr());
    Value* dst = b.add_block_param(entry, Type::ptr());
    Value* n = b.add_block_param(entry, Type::i32());
    Value* gid = kb.global_tid_x();
    kb.if_then(b.build_ult(gid, n), [&] {
        Value* v = kb.load_f32_indexed(src, gid, 4, 0);
        Value* doubled = b.build_add(v, v);
        kb.store_f32_indexed(dst, gid, doubled, 4, 0);
    });
    b.build_ret_void();
    ref_fn->rebuild_cfg_predecessors();

    GpuKernelContract contract;
    contract.local_size_x = 64;
    contract.buffers = {
        GpuBufferSpec{0, 0, 2, 4, 16, -1, -1, 1},
        GpuBufferSpec{1, 0, 2, 4, 16, -1, -1, 1},
    };
    contract.param_constraints = {{2, UINT32_MAX, 1, 0}};

    GpuTuneCandidate baseline;
    baseline.name = "baseline_o0";
    baseline.opt_opts.opt_level = 0;

    GpuTuneCandidate optimized;
    optimized.name = "optimized_o2";
    optimized.opt_opts.opt_level = 2;
    optimized.opt_opts.enable_proof_guided_opt = true;

    GpuTuneCandidate buggy_oob;
    buggy_oob.name = "unsound_oob";
    buggy_oob.opt_opts.opt_level = 1;
    buggy_oob.custom_transform = [](Function& fn, Module& m) {
        // Corrupt the load offset by +1 so the last element reads out of bounds.
        for (BasicBlock* bb : fn.blocks()) {
            for (Instruction* inst : *bb) {
                if (inst->opcode() == Opcode::load_indexed) {
                    Builder tb(m);
                    tb.set_function(&fn);
                    tb.position_before(inst);
                    Value* plus1 = tb.build_add(inst->operand(1), tb.build_iconst_i32(1));
                    inst->set_operand(1, plus1);
                    return true;
                }
            }
        }
        return false;
    };

    GpuTuneCandidate wrong_math;
    wrong_math.name = "unsound_math";
    wrong_math.opt_opts.opt_level = 1;
    wrong_math.custom_transform = [](Function& fn, Module&) {
        for (BasicBlock* bb : fn.blocks()) {
            for (Instruction* inst : *bb) {
                if (inst->opcode() == Opcode::add && inst->type() == Type::f32()) {
                    // Replace v + v with v * v (wrong semantics even though memory-safe).
                    Instruction* repl = fn.parent()->arena().make<Instruction>(Opcode::mul, Type::f32());
                    repl->add_operand(inst->operand(0));
                    repl->add_operand(inst->operand(1));
                    Value* rv = fn.parent()->arena().make<Value>(fn.next_value_id(), Type::f32(), ValueKind::InstructionResult);
                    rv->set_defining_instruction(repl);
                    repl->set_result(rv);
                    bb->insert_before(repl, inst);
                    for (BasicBlock* obb : fn.blocks()) {
                        for (Instruction* oi : *obb) replace_uses_in(*oi, inst->result(), rv);
                    }
                    bb->remove_instruction(inst);
                    return true;
                }
            }
        }
        return false;
    };

    const GpuTuneCandidate cands[] = {baseline, buggy_oob, wrong_math, optimized};
    auto scorer = [](const Function& fn, const target::SpirvKernel& spv) -> double {
        double d = static_cast<double>(spv.words.size());
        if (fn.name() == "saxpy_div") {
            size_t cnt = 0;
            for (const BasicBlock* bb : fn.blocks()) cnt += bb->instruction_count();
            d += static_cast<double>(cnt);
        }
        return d;
    };

    GpuTuneOptions topts;
    topts.check_mir_equivalence = true;
    const GpuTuneResult tres = tune_gpu_kernel_verified(*ref_fn, contract, cands, topts, scorer);
    REQUIRE(tres.reports.size() == 4);
    CHECK(tres.reports[0].accepted);
    CHECK(!tres.reports[1].accepted);
    CHECK(!tres.reports[1].memory_safe);
    CHECK(!tres.reports[2].accepted);
    CHECK(tres.reports[2].memory_safe);
    CHECK(!tres.reports[2].equiv_ok);
    CHECK(tres.reports[3].accepted);
    CHECK(tres.found);
    CHECK(!tres.best_spirv.words.empty());
    CHECK(tres.best_receipt.is_pure_proven());
    std::string rerr;
    CHECK(verify_gpu_proof_receipt(tres.best_receipt, tres.best_spirv.words, contract, &rerr, true));
}

#ifdef BRASS_STANDALONE_TEST
BRASS_TEST_MAIN()
#endif
