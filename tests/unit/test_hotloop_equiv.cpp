#include "test_framework.hpp"

#include <brass/codegen/div_magic.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <brass/mir/loop_opt.hpp>
#include <brass/mir/loop_unroll.hpp>
#include <brass/mir/loop_vectorize.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/scalar_opt.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/verify/smt_equiv.hpp>

using namespace brass;

namespace {

Function* build_i32_array_sum(Module& mod, std::string_view name) {
    Function* fn = mod.create_function(name, Type::i32(), {Type::ptr(), Type::i64()});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* hdr   = b.append_block("hdr");
    BasicBlock* body  = b.append_block("body");
    BasicBlock* exit  = b.append_block("exit");

    Value* p   = b.add_block_param(entry, Type::ptr());
    Value* n   = b.add_block_param(entry, Type::i64());
    Value* i   = b.add_block_param(hdr, Type::i64());
    Value* acc = b.add_block_param(hdr, Type::i32());

    b.position_at_end(entry);
    b.build_br(hdr, {b.build_iconst_i64(0), b.build_iconst_i32(0)});

    b.position_at_end(hdr);
    b.build_br_if(b.build_slt(i, n), body, {}, exit, {});

    b.position_at_end(body);
    Value* v = b.build_load_indexed(Type::i32(), p, i, 4, 0);
    Value* nacc = b.build_add(acc, v);
    Value* ni = b.build_add(i, b.build_iconst_i64(1));
    b.build_br(hdr, {ni, nacc});

    b.position_at_end(exit);
    b.build_ret(acc);
    fn->rebuild_cfg_predecessors();
    return fn;
}

Function* build_utf8_ascii_scalar(Module& mod, std::string_view name) {
    Function* fn = mod.create_function(name, Type::i64(), {Type::ptr(), Type::i64()});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* hdr   = b.append_block("hdr");
    BasicBlock* body  = b.append_block("body");
    BasicBlock* step  = b.append_block("step");
    BasicBlock* exit  = b.append_block("exit");

    Value* p = b.add_block_param(entry, Type::ptr());
    Value* n = b.add_block_param(entry, Type::i64());
    Value* i = b.add_block_param(hdr, Type::i64());

    b.position_at_end(entry);
    b.build_br(hdr, {b.build_iconst_i64(0)});

    b.position_at_end(hdr);
    b.build_br_if(b.build_slt(i, n), body, {}, exit, {});

    b.position_at_end(body);
    Value* ch = b.build_load_indexed(Type::i8(), p, i, 1, 0);
    Value* ch64 = b.build_zext_i64(ch);
    Value* is_ascii = b.build_eq(b.build_and(ch64, b.build_iconst_i64(0x80)), b.build_iconst_i64(0));
    b.build_br_if(is_ascii, step, {}, exit, {});

    b.position_at_end(step);
    b.build_br(hdr, {b.build_add(i, b.build_iconst_i64(1))});

    b.position_at_end(exit);
    b.build_ret(i);
    fn->rebuild_cfg_predecessors();
    return fn;
}

Function* build_utf8_ascii_swar(Module& mod, std::string_view name, uint64_t mask_val) {
    Function* fn = mod.create_function(name, Type::i64(), {Type::ptr(), Type::i64()});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* entry  = b.append_block("entry");
    BasicBlock* sw_hdr = b.append_block("sw_hdr");
    BasicBlock* sw_bdy = b.append_block("sw_bdy");
    BasicBlock* sw_stp = b.append_block("sw_stp");
    BasicBlock* rm_hdr = b.append_block("rm_hdr");
    BasicBlock* rm_bdy = b.append_block("rm_bdy");
    BasicBlock* rm_stp = b.append_block("rm_stp");
    BasicBlock* exit   = b.append_block("exit");

    Value* p   = b.add_block_param(entry, Type::ptr());
    Value* n   = b.add_block_param(entry, Type::i64());
    Value* i_s = b.add_block_param(sw_hdr, Type::i64());
    Value* i_r = b.add_block_param(rm_hdr, Type::i64());

    b.position_at_end(entry);
    Value* z = b.build_iconst_i64(0);
    Value* lim = b.build_sub(n, b.build_iconst_i64(8));
    Value* can_swar = b.build_sge(n, b.build_iconst_i64(8));
    b.build_br_if(can_swar, sw_hdr, {z}, rm_hdr, {z});

    b.position_at_end(sw_hdr);
    b.build_br_if(b.build_sle(i_s, lim), sw_bdy, {}, rm_hdr, {i_s});

    b.position_at_end(sw_bdy);
    Value* word = b.build_load_indexed(Type::i64(), p, i_s, 1, 0);
    Value* ok = b.build_eq(b.build_and(word, b.build_iconst_i64(static_cast<int64_t>(mask_val))), z);
    b.build_br_if(ok, sw_stp, {}, rm_hdr, {i_s});

    b.position_at_end(sw_stp);
    b.build_br(sw_hdr, {b.build_add(i_s, b.build_iconst_i64(8))});

    b.position_at_end(rm_hdr);
    b.build_br_if(b.build_slt(i_r, n), rm_bdy, {}, exit, {i_r});

    b.position_at_end(rm_bdy);
    Value* ch = b.build_load_indexed(Type::i8(), p, i_r, 1, 0);
    Value* ch64 = b.build_zext_i64(ch);
    Value* is_ascii = b.build_eq(b.build_and(ch64, b.build_iconst_i64(0x80)), z);
    b.build_br_if(is_ascii, rm_stp, {}, exit, {i_r});

    b.position_at_end(rm_stp);
    b.build_br(rm_hdr, {b.build_add(i_r, b.build_iconst_i64(1))});

    Value* out_i = b.add_block_param(exit, Type::i64());
    b.position_at_end(exit);
    b.build_ret(out_i);
    fn->rebuild_cfg_predecessors();
    return fn;
}

Function* build_const_udiv_loop(Module& mod, std::string_view name, uint32_t const_d, bool use_magic, uint32_t corrupt_delta) {
    Function* fn = mod.create_function(name, Type::i32(), {Type::i32()});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* hdr   = b.append_block("hdr");
    BasicBlock* body  = b.append_block("body");
    BasicBlock* exit  = b.append_block("exit");

    Value* n   = b.add_block_param(entry, Type::i32());
    Value* i   = b.add_block_param(hdr, Type::i32());
    Value* acc = b.add_block_param(hdr, Type::i32());

    b.position_at_end(entry);
    Value* z32 = b.build_iconst_i32(0);
    Value* d   = b.build_iconst_i32(static_cast<int32_t>(const_d));
    b.build_br(hdr, {z32, z32});

    b.position_at_end(hdr);
    b.build_br_if(b.build_ult(i, n), body, {}, exit, {acc});

    b.position_at_end(body);
    Value* q = nullptr;
    if (!use_magic) {
        q = b.build_udiv(i, d);
    } else {
        const codegen::UnsignedDivMagic32 mg = codegen::unsigned_div_magic32(const_d);
        Value* x = i;
        if (mg.pre_shift > 0u) {
            x = b.build_lshr(x, b.build_iconst_i32(static_cast<int32_t>(mg.pre_shift)));
        }
        Value* x64 = b.build_zext_i64(x);
        Value* m64 = b.build_iconst_i64(static_cast<int64_t>(static_cast<uint64_t>(mg.multiplier + corrupt_delta)));
        Value* prod64 = b.build_mul(x64, m64);
        if (!mg.needs_add) {
            q = b.build_trunc_i32(b.build_lshr(prod64, b.build_iconst_i64(static_cast<int64_t>(32u + mg.post_shift))));
        } else {
            Value* hi = b.build_trunc_i32(b.build_lshr(prod64, b.build_iconst_i64(32)));
            Value* sum = b.build_add(b.build_lshr(b.build_sub(x, hi), b.build_iconst_i32(1)), hi);
            q = (mg.post_shift > 1u)
                ? b.build_lshr(sum, b.build_iconst_i32(static_cast<int32_t>(mg.post_shift - 1u)))
                : sum;
        }
    }
    Value* nacc = b.build_add(acc, q);
    Value* ni = b.build_add(i, b.build_iconst_i32(1));
    b.build_br(hdr, {ni, nacc});

    Value* ret_v = b.add_block_param(exit, Type::i32());
    b.position_at_end(exit);
    b.build_ret(ret_v);
    fn->rebuild_cfg_predecessors();
    return fn;
}

Function* build_pow2_udiv_loop(Module& mod, std::string_view name, bool use_shift) {
    Function* fn = mod.create_function(name, Type::i32(), {Type::i32(), Type::i32()});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* hdr   = b.append_block("hdr");
    BasicBlock* body  = b.append_block("body");
    BasicBlock* exit  = b.append_block("exit");

    Value* n   = b.add_block_param(entry, Type::i32());
    Value* sh  = b.add_block_param(entry, Type::i32());
    Value* i   = b.add_block_param(hdr, Type::i32());
    Value* acc = b.add_block_param(hdr, Type::i32());

    b.position_at_end(entry);
    Value* z32 = b.build_iconst_i32(0);
    Value* sh_ok = b.build_and(sh, b.build_iconst_i32(31));
    Value* d = b.build_shl(b.build_iconst_i32(1), sh_ok);
    b.build_br(hdr, {z32, z32});

    b.position_at_end(hdr);
    b.build_br_if(b.build_ult(i, n), body, {}, exit, {acc});

    b.position_at_end(body);
    Value* q = use_shift ? b.build_lshr(i, sh_ok) : b.build_udiv(i, d);
    Value* nacc = b.build_add(acc, q);
    Value* ni = b.build_add(i, b.build_iconst_i32(1));
    b.build_br(hdr, {ni, nacc});

    Value* ret_v = b.add_block_param(exit, Type::i32());
    b.position_at_end(exit);
    b.build_ret(ret_v);
    fn->rebuild_cfg_predecessors();
    return fn;
}

} // namespace

TEST_CASE("HotloopEquiv - Unbounded proof of 2x/4x unrolling, reduction jam, and IVSR") {
    Module mod("hotloop_equiv_unroll");
    Function* ref = build_i32_array_sum(mod, "sum_ref");
    REQUIRE(verify_function(*ref));

    // 1. 4x unroll with reduction jam + remainder loop
    {
        Module mod_u("u4");
        Function* cand = clone_function(*ref, mod_u, "sum_u4");
        DominatorTree dom(*cand);
        LoopUnrollOptions uo;
        uo.unroll_factor = 4;
        uo.enable_reduction_jam = true;
        REQUIRE(loop_unroll_pass(*cand, dom, uo));
        cand->rebuild_cfg_predecessors();
        REQUIRE(verify_function(*cand));

        EquivResult er = verify_mir_loop_equivalence(*ref, *cand);
        CHECK_EQ(er.status, EquivStatus::ProvenEquivalent);
    }

    // 2. 2x unroll with reduction jam + remainder loop
    {
        Module mod_u2("u2");
        Function* cand = clone_function(*ref, mod_u2, "sum_u2");
        DominatorTree dom(*cand);
        LoopUnrollOptions uo;
        uo.unroll_factor = 2;
        uo.enable_reduction_jam = true;
        REQUIRE(loop_unroll_pass(*cand, dom, uo));
        cand->rebuild_cfg_predecessors();
        REQUIRE(verify_function(*cand));

        EquivResult er = verify_mir_loop_equivalence(*ref, *cand);
        CHECK_EQ(er.status, EquivStatus::ProvenEquivalent);
    }

    // 3. IVSR pointer-walk loop (extra affine pointer header parameter)
    {
        Module mod_iv("ivsr");
        Function* cand = mod_iv.create_function("sum_ivsr", Type::i32(), {Type::ptr(), Type::i64()});
        Builder b(mod_iv);
        b.set_function(cand);
        BasicBlock* entry = b.append_block("entry");
        BasicBlock* hdr   = b.append_block("hdr");
        BasicBlock* body  = b.append_block("body");
        BasicBlock* exit  = b.append_block("exit");
        Value* p   = b.add_block_param(entry, Type::ptr());
        Value* n   = b.add_block_param(entry, Type::i64());
        Value* i   = b.add_block_param(hdr, Type::i64());
        Value* cur = b.add_block_param(hdr, Type::ptr());
        Value* acc = b.add_block_param(hdr, Type::i32());

        b.position_at_end(entry);
        b.build_br(hdr, {b.build_iconst_i64(0), p, b.build_iconst_i32(0)});
        b.position_at_end(hdr);
        b.build_br_if(b.build_slt(i, n), body, {}, exit, {});
        b.position_at_end(body);
        Value* v = b.build_load(Type::i32(), cur, 0);
        Value* nacc = b.build_add(acc, v);
        Value* ni = b.build_add(i, b.build_iconst_i64(1));
        Value* ncur = b.build_add(cur, b.build_iconst_i64(4));
        b.build_br(hdr, {ni, ncur, nacc});
        b.position_at_end(exit);
        b.build_ret(acc);
        cand->rebuild_cfg_predecessors();
        REQUIRE(verify_function(*cand));

        EquivResult er = verify_mir_loop_equivalence(*ref, *cand);
        CHECK_EQ(er.status, EquivStatus::ProvenEquivalent);
    }
}

// An integer sum may be split over the copies of a loop, a float sum may not:
// a loop that has both keeps each sum's updates.
TEST_CASE("HotloopEquiv - An integer sum beside a float sum survives unrolling") {
    for (const uint32_t factor : {2u, 4u}) {
        Module mod("hotloop_equiv_mixed");
        Function* ref = mod.create_function("mixed_ref", Type::i32(), {Type::ptr(), Type::i64()});
        Builder b(mod);
        b.set_function(ref);
        BasicBlock* entry = b.append_block("entry");
        BasicBlock* hdr   = b.append_block("hdr");
        BasicBlock* body  = b.append_block("body");
        BasicBlock* exit  = b.append_block("exit");
        Value* p    = b.add_block_param(entry, Type::ptr());
        Value* n    = b.add_block_param(entry, Type::i64());
        Value* i    = b.add_block_param(hdr, Type::i64());
        Value* acc  = b.add_block_param(hdr, Type::i32());
        Value* facc = b.add_block_param(hdr, Type::f64());
        b.position_at_end(entry);
        b.build_br(hdr, {b.build_iconst_i64(0), b.build_iconst_i32(0), b.build_fconst_f64(0.0)});
        b.position_at_end(hdr);
        b.build_br_if(b.build_slt(i, n), body, {}, exit, {});
        b.position_at_end(body);
        Value* v = b.build_load_indexed(Type::i32(), p, i, 4, 0);
        Value* nacc = b.build_add(acc, v);
        Value* nfacc = b.build_add(facc, b.build_sitofp_f64_i32(v));
        Value* ni = b.build_add(i, b.build_iconst_i64(1));
        b.build_br(hdr, {ni, nacc, nfacc});
        b.position_at_end(exit);
        b.build_ret(acc);
        ref->rebuild_cfg_predecessors();
        REQUIRE(verify_function(*ref));

        Module mod_u("mixed_u");
        Function* cand = clone_function(*ref, mod_u, "mixed_u");
        DominatorTree dom(*cand);
        LoopUnrollOptions uo;
        uo.unroll_factor = factor;
        uo.enable_reduction_jam = true;
        REQUIRE(loop_unroll_pass(*cand, dom, uo));
        cand->rebuild_cfg_predecessors();
        REQUIRE(verify_function(*cand));
        CHECK_EQ(verify_mir_loop_equivalence(*ref, *cand).status, EquivStatus::ProvenEquivalent);
    }
}

TEST_CASE("HotloopEquiv - Unbounded proof of 8-byte SWAR ASCII scan and refutation of buggy mask") {
    Module mod("swar_test");
    Function* ref = build_utf8_ascii_scalar(mod, "ascii_ref");
    Function* good = build_utf8_ascii_swar(mod, "ascii_swar_good", 0x8080808080808080ULL);
    Function* bad  = build_utf8_ascii_swar(mod, "ascii_swar_bad",  0x8080808000808080ULL);
    REQUIRE(verify_function(*ref));
    REQUIRE(verify_function(*good));
    REQUIRE(verify_function(*bad));

    EquivResult ok = verify_mir_loop_equivalence(*ref, *good);
    CHECK_EQ(ok.status, EquivStatus::ProvenEquivalent);

    EquivResult rej = verify_mir_loop_equivalence(*ref, *bad);
    CHECK(rej.status != EquivStatus::ProvenEquivalent);
}

TEST_CASE("HotloopEquiv - Unbounded proof of magic-multiplier and pow2 udiv and refutation of buggy multiplier") {
    Module mod("udiv_test");
    Function* ref7  = build_const_udiv_loop(mod, "udiv7_ref", 7u, false, 0u);
    Function* good7 = build_const_udiv_loop(mod, "udiv7_magic_good", 7u, true, 0u);
    Function* bad7  = build_const_udiv_loop(mod, "udiv7_magic_bad", 7u, true, 1u);
    Function* ref_p2  = build_pow2_udiv_loop(mod, "udiv_p2_ref", false);
    Function* good_p2 = build_pow2_udiv_loop(mod, "udiv_p2_shift", true);
    REQUIRE(verify_function(*ref7));
    REQUIRE(verify_function(*good7));
    REQUIRE(verify_function(*bad7));
    REQUIRE(verify_function(*ref_p2));
    REQUIRE(verify_function(*good_p2));

    CHECK_EQ(verify_mir_loop_equivalence(*ref7, *good7).status, EquivStatus::ProvenEquivalent);
    CHECK_EQ(verify_mir_loop_equivalence(*ref_p2, *good_p2).status, EquivStatus::ProvenEquivalent);
    CHECK(verify_mir_loop_equivalence(*ref7, *bad7).status != EquivStatus::ProvenEquivalent);
}

TEST_CASE("HotloopEquiv - Unbounded proof of SIMD i32x4 vectorized reduction loop") {
    Module mod("simd_sum");
    Function* ref = build_i32_array_sum(mod, "sum_scalar");
    Module mod_v("simd_vec");
    Function* vec = clone_function(*ref, mod_v, "sum_vec");
    DominatorTree dom(*vec);
    LoopVectorizeOptions vo;
    vo.enable_i32x4 = true;
    vo.enable_avx2 = false;
    vo.vector_width = 4;
    bool changed = loop_vectorize_pass(*vec, dom, vo);
    vec->rebuild_cfg_predecessors();
    REQUIRE(verify_function(*vec));
    if (changed) {
        EquivResult er = verify_mir_loop_equivalence(*ref, *vec);
        CHECK_EQ(er.status, EquivStatus::ProvenEquivalent);
    }
}
