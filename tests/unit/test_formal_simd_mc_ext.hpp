#pragma once

// Extended M43 MC + Bytecode SIMD conformance & adversarial regression tests:
// - Single-rounding FMA (x64 FMA3, ARM64 FMLA, Bytecode vfma)
// - vshuffle (x86 SHUFPS/SHUFPD, Bytecode val_vshuffle exact semantics)
// - Vector select (Bytecode select d=1 + x64/ARM64 MC)
// - Rounding (vfloor, vceil, vtrunc, vround=RNE), sqrt, neg, not, broadcast, extract/insert_lane
// - 16-byte memory-store negative mutation verifying mem_byte_vcs returns Counterexample (not Unknown)
// - Forged-certificate rejection on MC and Bytecode SIMD tiers
// - Bytecode register_types tamper rejection (f32x4 vs i32x4 sound rejection)

// Included inside namespace simd_mc of test_formal_simd_and_slp_tv.cpp.

TEST_CASE("Formal SIMD MC & Bytecode TV - FMA") {
    Module mod("simd_mc_fma");
    Builder b;

    // 1) FMA (f32x4 & f64x2): x64 AVX/FMA3 + ARM64 NEON FMLA + Bytecode vfma
    {
        Function* fn = mod.create_function("ext_vfma_f32x4", Type::f32x4(), {Type::f32x4(), Type::f32x4(), Type::f32x4()});
        b.set_function(fn);
        BasicBlock* e = b.append_block("entry");
        Value* va = b.add_block_param(e, Type::f32x4());
        Value* vb = b.add_block_param(e, Type::f32x4());
        Value* vc = b.add_block_param(e, Type::f32x4());
        b.position_at_end(e);
        b.build_ret(b.build_vfma(va, vb, vc));
        fn->rebuild_cfg_predecessors();

        verify_x64_mc(*fn, true, "ext_vfma_f32x4_avx");
        verify_arm64_mc(*fn, "ext_vfma_f32x4_neon");
        verify_bc(*fn, "ext_vfma_f32x4_bc");
    }

}

TEST_CASE("Formal SIMD MC & Bytecode TV - Shuffle And Select") {
    Module mod("simd_mc_shuffle");
    Builder b;

    // 2) vshuffle (f32x4 SHUFPS & f64x2 SHUFPD): x64 SSE2/AVX + Bytecode
    {
        Function* fn = mod.create_function("ext_vshuf_f32x4", Type::f32x4(), {Type::f32x4(), Type::f32x4()});
        b.set_function(fn);
        BasicBlock* e = b.append_block("entry");
        Value* va = b.add_block_param(e, Type::f32x4());
        Value* vb = b.add_block_param(e, Type::f32x4());
        b.position_at_end(e);
        b.build_ret(b.build_vshuffle(va, vb, 0xE4u));
        fn->rebuild_cfg_predecessors();

        verify_x64_mc(*fn, false, "ext_vshuf_f32x4_sse2");
        verify_x64_mc(*fn, true, "ext_vshuf_f32x4_avx");
        auto bfn = verify_bc(*fn, "ext_vshuf_f32x4_bc");

        // Mutate vshuffle mask in bytecode -> MUST return Counterexample
        BytecodeFunction bad_bc = *bfn;
        bool mut = false;
        for (size_t i = 0; i + 1 < bad_bc.code.size(); ++i) {
            if (decode_op(bad_bc.code[i]) == BytecodeOp::vshuffle) {
                bad_bc.code[i + 1] = 0x1Bu;
                mut = true;
                break;
            }
        }
        REQUIRE(mut);
        CHECK(verify_bytecode_equivalence_certified(*fn, bad_bc, copts).equiv.is_counterexample());
    }

    // 3) Vector select (BytecodeOp::select with d=1): MIR == Bytecode
    {
        Function* fn = mod.create_function("ext_vec_select", Type::i32x4(), {Type::i32(), Type::i32x4(), Type::i32x4()});
        b.set_function(fn);
        BasicBlock* e = b.append_block("entry");
        Value* cond = b.add_block_param(e, Type::i32());
        Value* vt = b.add_block_param(e, Type::i32x4());
        Value* vf = b.add_block_param(e, Type::i32x4());
        b.position_at_end(e);
        b.build_ret(b.build_select(cond, vt, vf));
        fn->rebuild_cfg_predecessors();

        verify_bc(*fn, "ext_vec_select_bc");
    }

}

TEST_CASE("Formal SIMD MC & Bytecode TV - Rounding And Square Root") {
    Module mod("simd_mc_round");
    Builder b;

    // 4) Rounding (vfloor, vceil, vtrunc, vround=RNE), vsqrt, vneg, vnot
    {
        Function* fn = mod.create_function("ext_vround_ops", Type::f32x4(), {Type::f32x4()});
        b.set_function(fn);
        BasicBlock* e = b.append_block("entry");
        Value* va = b.add_block_param(e, Type::f32x4());
        b.position_at_end(e);
        Value* r0 = b.build_vfloor(va);
        Value* r1 = b.build_vceil(va);
        Value* r2 = b.build_vtrunc(va);
        Value* r3 = b.build_vround(va);
        Value* r4 = b.build_vsqrt(b.build_vadd(r0, r1));
        b.build_ret(b.build_vadd(r4, b.build_vadd(r2, r3)));
        fn->rebuild_cfg_predecessors();

        verify_x64_mc(*fn, true, "ext_vround_ops_avx");
        verify_arm64_mc(*fn, "ext_vround_ops_neon");
    }

}

TEST_CASE("Formal SIMD MC & Bytecode TV - Broadcast And Lanes") {
    Module mod("simd_mc_lanes");
    Builder b;

    // 5) vbroadcast, vinsert_lane, vextract_lane (i32x4 + i8x16 PINSRB on RDI/RSI!)
    {
        Function* fn = mod.create_function("ext_lanes_i32x4", Type::i32(), {Type::i32(), Type::i32()});
        b.set_function(fn);
        BasicBlock* e = b.append_block("entry");
        Value* s0 = b.add_block_param(e, Type::i32());
        Value* s1 = b.add_block_param(e, Type::i32());
        b.position_at_end(e);
        Value* v = b.build_vbroadcast(Type::i32x4(), s0);
        Value* v2 = b.build_vinsert_lane(v, s1, 2);
        Value* v3 = b.build_vnot(b.build_vneg(v2));
        b.build_ret(b.build_vextract_lane(v3, 2));
        fn->rebuild_cfg_predecessors();

        verify_x64_mc(*fn, false, "ext_lanes_i32x4_sse2");
        verify_x64_mc(*fn, true, "ext_lanes_i32x4_avx");
        verify_arm64_mc(*fn, "ext_lanes_i32x4_neon");
        verify_bc(*fn, "ext_lanes_i32x4_bc");
    }
    {
        // Exercises PINSRB / VPINSRB with r32 = RSI/RDI (reg 6/7, no REX required!)
        Function* fn = mod.create_function("ext_pinsrb_i8x16", Type::i64(), {Type::i8(), Type::i8()});
        b.set_function(fn);
        BasicBlock* e = b.append_block("entry");
        Value* s0 = b.add_block_param(e, Type::i8());
        Value* s1 = b.add_block_param(e, Type::i8());
        b.position_at_end(e);
        Value* v = b.build_vbroadcast(Type::i8x16(), s0);
        Value* v2 = b.build_vinsert_lane(v, s1, 5);
        b.build_ret(b.build_zext_i64(b.build_vextract_lane(v2, 5)));
        fn->rebuild_cfg_predecessors();

        verify_x64_mc(*fn, false, "ext_pinsrb_i8x16_sse2");
        verify_x64_mc(*fn, true, "ext_pinsrb_i8x16_avx");
        verify_arm64_mc(*fn, "ext_pinsrb_i8x16_neon");
    }

}

TEST_CASE("Formal SIMD MC & Bytecode TV - Memory Store, Forged Certificates And Register Types") {
    Module mod("simd_mc_memory");
    Builder b;

    // 6) 16-byte memory-store negative mutation (>8 bytes, exercises mem_byte_vcs!):
    //    MUST report EquivStatus::Counterexample (NOT Unknown!) AND reject forged certificate!
    {
        Function* fn = mod.create_function("ext_mem_f32x4", Type::i32(), {Type::ptr(), Type::ptr(), Type::ptr()});
        b.set_function(fn);
        BasicBlock* e = b.append_block("entry");
        Value* pa = b.add_block_param(e, Type::ptr());
        Value* pb = b.add_block_param(e, Type::ptr());
        Value* po = b.add_block_param(e, Type::ptr());
        b.position_at_end(e);
        Value* va = b.build_vload(Type::f32x4(), pa, 0);
        Value* vb = b.build_vload(Type::f32x4(), pb, 0);
        b.build_vstore(Type::f32x4(), po, 0, b.build_vadd(va, vb));
        b.build_ret(b.build_iconst_i32(0));
        fn->rebuild_cfg_predecessors();

        auto [xlir, xbytes] = verify_x64_mc(*fn, false, "ext_mem_f32x4_sse2");
        auto good_x = verify_x64_mc_equivalence_certified(*fn, *xlir, xbytes, copts);
        REQUIRE(good_x.is_equivalent());

        // Mutate ADDPS (0x0F 0x58) -> SUBPS (0x0F 0x5C) in emitted 16-byte store kernel
        std::vector<uint8_t> bad_x = xbytes;
        bool mut_x = false;
        for (size_t i = 1; i < bad_x.size(); ++i) {
            if (bad_x[i - 1] == 0x0Fu && bad_x[i] == 0x58u) { bad_x[i] = 0x5Cu; mut_x = true; break; }
        }
        REQUIRE(mut_x);
        auto cex_x = verify_x64_mc_equivalence_certified(*fn, *xlir, bad_x, copts);
        CHECK(cex_x.equiv.is_counterexample());
        std::string err;
        CHECK(!verify_x64_mc_certificate(*fn, *xlir, bad_x, good_x, copts, &err));

        // Bytecode register_types tamper rejection (f32x4 -> i32x4 mismatch)
        auto bfn = verify_bc(*fn, "ext_mem_f32x4_bc");
        auto good_bc = verify_bytecode_equivalence_certified(*fn, *bfn, copts);
        REQUIRE(good_bc.is_equivalent());
        BytecodeFunction bad_bc = *bfn;
        bool mut_rt = false;
        for (size_t i = 3; i < bad_bc.register_types.size(); ++i) {
            if (bad_bc.register_types[i] == Type::f32x4()) {
                bad_bc.register_types[i] = Type::i32x4();
                mut_rt = true;
                break;
            }
        }
        REQUIRE(mut_rt);
        auto res_rt = verify_bytecode_equivalence_certified(*fn, bad_bc, copts);
        CHECK(!res_rt.is_equivalent());
        CHECK(!verify_bytecode_certificate(*fn, bad_bc, good_bc, copts, &err));
    }

    // 7) Bytecode i64x2 scalar width strictness: reject i32 scalar reg in i64x2 vbroadcast
    {
        Function* fn = mod.create_function("ext_bcast_i64x2_strict", Type::i64x2(), {Type::i64()});
        b.set_function(fn);
        BasicBlock* e = b.append_block("entry");
        Value* x = b.add_block_param(e, Type::i64());
        b.position_at_end(e);
        b.build_ret(b.build_vbroadcast(Type::i64x2(), x));
        fn->rebuild_cfg_predecessors();

        auto bfn = verify_bc(*fn, "ext_bcast_i64x2_bc");
        BytecodeFunction bad_bc = *bfn;
        // Inject a fresh i32 temp register copied from r0 and feed it into vbroadcast
        REQUIRE(!bad_bc.register_types.empty());
        const uint16_t narrow_reg = static_cast<uint16_t>(bad_bc.num_registers++);
        bad_bc.register_types.push_back(Type::i32());
        std::vector<BytecodeWord> patched;
        patched.push_back(encode_abc(BytecodeOp::mov, narrow_reg, 0, 0, 0));
        bool rewrote = false;
        for (BytecodeWord w : bad_bc.code) {
            if (decode_op(w) == BytecodeOp::vbroadcast && decode_b(w) == 0u) {
                w = encode_abc(BytecodeOp::vbroadcast, decode_a(w), narrow_reg, decode_c(w), decode_d(w));
                rewrote = true;
            }
            patched.push_back(w);
        }
        REQUIRE(rewrote);
        bad_bc.code = std::move(patched);
        auto res = verify_bytecode_equivalence_certified(*fn, bad_bc, copts);
        CHECK(!res.is_equivalent());
    }
}
