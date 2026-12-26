#include "test_framework.hpp"

#include <brass/codegen/emit_context.hpp>
#include <brass/codegen/linear_scan.hpp>
#include <brass/codegen/live_range.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/slp_vectorize.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/target/aarch64/aarch64_emit.hpp>
#include <brass/target/aarch64/aarch64_isel.hpp>
#include <brass/target/calling_conv.hpp>
#include <brass/target/target.hpp>
#include <brass/target/x64/x64_isel.hpp>
#include <brass/verify/bytecode_equiv.hpp>
#include <brass/verify/mc_equiv.hpp>
#include <brass/verify/proof_bundle.hpp>
#include <brass/verify/smt_equiv.hpp>
#include <brass/vm/bytecode_compiler.hpp>

#include <cstring>
#include <filesystem>

#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

using namespace brass;
using namespace brass::verify;

namespace {

bool has_vector_opcode(const Function& fn, Opcode target) {
    for (const auto& bb : fn.blocks()) {
        for (const Instruction* inst = bb->head(); inst; inst = inst->next()) {
            if (inst->opcode() == target) return true;
        }
    }
    return false;
}

void check_x64_cert(const Function& fn, bool avx, const CertifiedMirEquivOptions& copts, const char* tag) {
    x64::X64ISel isel(Target::x64_linux(), CallingConvention::sysv64());
    isel.set_avx(avx);
    auto lir = isel.lower(fn);
    REQUIRE(lir != nullptr);
    auto cert = verify_x64_isel_equivalence_certified(fn, *lir, copts);
    if (!cert.is_equivalent()) {
        std::cerr << "[x64 SIMD TV FAIL] " << tag << " (avx=" << avx << "): " << cert.equiv.diagnostic << "\n";
    }
    CHECK(cert.is_equivalent());
    CHECK(cert.independently_verified);
    std::string err;
    CHECK(verify_x64_isel_certificate(fn, *lir, cert, copts, &err));
    if (!err.empty()) std::cerr << "[x64 cert recheck err] " << tag << ": " << err << "\n";
}

void check_arm64_cert(const Function& fn, const CertifiedMirEquivOptions& copts, const char* tag) {
    aarch64::AArch64ISel isel(Target::aarch64_macos(), CallingConvention::apple_aapcs64());
    auto lir = isel.lower(fn);
    REQUIRE(lir != nullptr);
    auto cert = verify_arm64_isel_equivalence_certified(fn, *lir, copts);
    if (!cert.is_equivalent()) {
        std::cerr << "[arm64 NEON TV FAIL] " << tag << ": " << cert.equiv.diagnostic << "\n";
    }
    CHECK(cert.is_equivalent());
    CHECK(cert.independently_verified);
    std::string err;
    CHECK(verify_arm64_isel_certificate(fn, *lir, cert, copts, &err));
    if (!err.empty()) std::cerr << "[arm64 cert recheck err] " << tag << ": " << err << "\n";
}

} // namespace

TEST_CASE("Formal SIMD TV - Certified SLP Vectorization Pass (Scalar == Vectorized MIR) -> x64 SSE2/AVX2 & ARM64 NEON") {
    CertifiedMirEquivOptions copts;
    copts.raw_no_rewrite = false;
    copts.prefer_lrat_only = true;
    copts.retain_sat_proof = true;
    copts.equiv_opts.check_memory = true;
    copts.equiv_opts.max_sat_conflicts = 50000;

    // 1) 4-lane i32 scalar loads + add/sub/xor + stores -> SLP i32x4 -> x64 SSE2/AVX2 + ARM64 NEON!
    {
        Module mod("slp_i32x4");
        auto build_scalar_i32 = [&](const char* name) -> Function* {
            Function* fn = mod.create_function(name, Type::void_type(), {Type::ptr(), Type::ptr(), Type::ptr()});
            Builder b(*fn);
            BasicBlock* bb = b.append_block("entry");
            Value* pa = b.add_block_param(bb, Type::ptr());
            Value* pb = b.add_block_param(bb, Type::ptr());
            Value* po = b.add_block_param(bb, Type::ptr());
            b.position_at_end(bb);
            Value* a[4], *bv[4], *s[4], *d[4];
            for (int i = 0; i < 4; ++i) a[i] = b.build_load(Type::i32(), pa, i * 4);
            for (int i = 0; i < 4; ++i) bv[i] = b.build_load(Type::i32(), pb, i * 4);
            for (int i = 0; i < 4; ++i) s[i] = b.build_add(a[i], bv[i]);
            for (int i = 0; i < 4; ++i) d[i] = b.build_xor(s[i], b.build_sub(a[i], bv[i]));
            for (int i = 0; i < 4; ++i) b.build_store(Type::i32(), po, i * 4, d[i]);
            b.build_ret_void();
            fn->rebuild_cfg_predecessors();
            return fn;
        };

        Function* before = build_scalar_i32("scalar_i32");
        Function* after = build_scalar_i32("slp_i32");
        DiagnosticReporter diag;
        REQUIRE(verify_module(mod, &diag));

        SlpOptions slp_opts;
        REQUIRE(slp_vectorize_function(*after, slp_opts));
        after->rebuild_cfg_predecessors();
        REQUIRE(verify_module(mod, &diag));
        REQUIRE(has_vector_opcode(*after, Opcode::vload));
        REQUIRE(has_vector_opcode(*after, Opcode::vstore));
        REQUIRE(has_vector_opcode(*after, Opcode::vadd));

        // Prove Scalar MIR == SLP-Vectorized MIR with LRAT + zero-SAT recheck!
        auto slp_cert = verify_mir_equivalence_certified(*before, *after, copts);
        if (!slp_cert.is_equivalent()) {
            std::cerr << "SLP i32x4 TV failed: " << slp_cert.equiv.diagnostic << "\n";
        }
        CHECK(slp_cert.is_equivalent());
        CHECK(slp_cert.independently_verified);
        std::string err;
        CHECK(verify_mir_equivalence_certificate(*before, *after, slp_cert, copts, &err));

        // End-to-end chain: certify the REAL SLP-vectorized MIR on x64 (SSE2 + AVX2) AND ARM64 NEON!
        check_x64_cert(*after, /*avx=*/false, copts, "slp_i32x4_sse2");
        check_x64_cert(*after, /*avx=*/true, copts, "slp_i32x4_avx2");
        check_arm64_cert(*after, copts, "slp_i32x4_neon");

        // Negative: corrupt `vadd` -> `vsub` in SLP-vectorized MIR -> Counterexample + forged cert rejected!
        Function* bad = build_scalar_i32("slp_i32_bad");
        REQUIRE(slp_vectorize_function(*bad, slp_opts));
        bool mutated = false;
        for (const auto& bb : bad->blocks()) {
            for (Instruction* inst = bb->head(); inst; inst = inst->next()) {
                if (inst->opcode() == Opcode::vadd) {
                    inst->set_opcode(Opcode::vsub);
                    mutated = true;
                }
            }
        }
        REQUIRE(mutated);
        auto bad_res = verify_mir_equivalence_certified(*before, *bad, copts);
        if (!bad_res.equiv.is_counterexample()) {
            std::cerr << "slp_i32_bad unexpected status=" << static_cast<int>(bad_res.equiv.status)
                      << " diag=" << bad_res.equiv.diagnostic << "\n";
        }
        CHECK(bad_res.equiv.is_counterexample());
        CHECK(!verify_mir_equivalence_certificate(*before, *bad, slp_cert, copts, &err));
    }

    // 2) 4-lane f32 & 2-lane f64 SLP vectorization -> certified Scalar==SLP -> x64 SSE2/AVX2 + ARM64 NEON!
    {
        Module mod("slp_fp");
        auto build_fp = [&](const char* name, Type ety, int lanes) -> Function* {
            Function* fn = mod.create_function(name, Type::void_type(), {Type::ptr(), Type::ptr(), Type::ptr()});
            Builder b(*fn);
            BasicBlock* bb = b.append_block("entry");
            Value* pa = b.add_block_param(bb, Type::ptr());
            Value* pb = b.add_block_param(bb, Type::ptr());
            Value* po = b.add_block_param(bb, Type::ptr());
            b.position_at_end(bb);
            const int32_t eb = static_cast<int32_t>(ety.size_in_bytes());
            std::vector<Value*> a(lanes), bv(lanes), m(lanes), r(lanes);
            for (int i = 0; i < lanes; ++i) a[i] = b.build_load(ety, pa, i * eb);
            for (int i = 0; i < lanes; ++i) bv[i] = b.build_load(ety, pb, i * eb);
            for (int i = 0; i < lanes; ++i) m[i] = b.build_mul(a[i], bv[i]);
            for (int i = 0; i < lanes; ++i) r[i] = b.build_sub(m[i], a[i]);
            for (int i = 0; i < lanes; ++i) b.build_store(ety, po, i * eb, r[i]);
            b.build_ret_void();
            fn->rebuild_cfg_predecessors();
            return fn;
        };

        for (auto [tag, ety, lanes] : std::vector<std::tuple<const char*, Type, int>>{
                 {"slp_f32x4", Type::f32(), 4}, {"slp_f64x2", Type::f64(), 2}}) {
            Function* before = build_fp((std::string(tag) + "_before").c_str(), ety, lanes);
            Function* after = build_fp((std::string(tag) + "_after").c_str(), ety, lanes);
            REQUIRE(slp_vectorize_function(*after, SlpOptions{}));
            after->rebuild_cfg_predecessors();
            REQUIRE(has_vector_opcode(*after, Opcode::vmul));
            REQUIRE(has_vector_opcode(*after, Opcode::vstore));

            auto cert = verify_mir_equivalence_certified(*before, *after, copts);
            CHECK(cert.is_equivalent());
            CHECK(cert.independently_verified);
            std::string err;
            CHECK(verify_mir_equivalence_certificate(*before, *after, cert, copts, &err));

            check_x64_cert(*after, /*avx=*/false, copts, tag);
            check_x64_cert(*after, /*avx=*/true, copts, tag);
            check_arm64_cert(*after, copts, tag);
        }
    }
}

TEST_CASE("Formal SIMD TV - Certified x64 SSE2/AVX2 (128-bit & 256-bit) And ARM64 NEON Lane-Equivalence") {
    CertifiedMirEquivOptions copts;
    copts.raw_no_rewrite = false;
    copts.prefer_lrat_only = true;
    copts.retain_sat_proof = true;
    copts.equiv_opts.check_memory = true;
    copts.equiv_opts.max_sat_conflicts = 50000;

    Module mod("simd_isa_tv");
    Builder b(mod);

    // 1) 128-bit i32x4: arith, bitwise, vnot, vneg, vmin/vmax, vcmp, vselect, shifts, shuffle, extract/insert
    {
        Function* fn = mod.create_function("vec_i32x4_full", Type::i32x4(), {Type::i32x4(), Type::i32x4(), Type::i32()});
        b.set_function(fn);
        BasicBlock* e = b.append_block("entry");
        Value* x = b.add_block_param(e, Type::i32x4());
        Value* y = b.add_block_param(e, Type::i32x4());
        Value* s = b.add_block_param(e, Type::i32());
        b.position_at_end(e);
        Value* bc = b.build_vbroadcast(Type::i32x4(), s);
        Value* sh_amt = b.build_vbroadcast(Type::i32x4(), b.build_iconst_i32(2));
        Value* a = b.build_vadd(x, y);
        Value* d = b.build_vsub(b.build_vneg(x), bc);
        Value* m = b.build_vand(b.build_vnot(a), b.build_vor(d, b.build_vxor(x, y)));
        Value* sh = b.build_vadd(b.build_vshl(m, sh_amt), b.build_vashr(y, sh_amt));
        Value* mn = b.build_vmin(sh, a);
        Value* mx = b.build_vmax(sh, d);
        Value* cmp = b.build_vcmp(Opcode::vcmp_lt, x, y);
        Value* sel = b.build_vselect(cmp, mn, mx);
        Value* shuf = b.build_vshuffle(sel, a, 0x1B);
        Value* l2 = b.build_vextract_lane(shuf, 2);
        Value* out = b.build_vinsert_lane(shuf, b.build_add(l2, s), 1);
        b.build_ret(out);
        fn->rebuild_cfg_predecessors();

        check_x64_cert(*fn, /*avx=*/false, copts, "vec_i32x4_full_sse2");
        check_x64_cert(*fn, /*avx=*/true, copts, "vec_i32x4_full_avx2");
        check_arm64_cert(*fn, copts, "vec_i32x4_full_neon");
    }

    // 2) 128-bit i8x16 & i16x8 & i64x2 (including x64 i8x16 odd/even vmul split, i64x2 GPR vmul split & vashr emulation!)
    {
        Function* fi8 = mod.create_function("vec_i8x16", Type::i8x16(), {Type::i8x16(), Type::i8x16(), Type::i8()});
        b.set_function(fi8);
        BasicBlock* e8 = b.append_block("entry");
        Value* a8 = b.add_block_param(e8, Type::i8x16());
        Value* b8 = b.add_block_param(e8, Type::i8x16());
        Value* s8 = b.add_block_param(e8, Type::i8());
        b.position_at_end(e8);
        Value* bc8 = b.build_vbroadcast(Type::i8x16(), s8);
        Value* sum8 = b.build_vadd(a8, bc8);
        Value* prod8 = b.build_vmul(a8, b8);
        Value* cmp8 = b.build_vcmp(Opcode::vcmp_gt, sum8, b8);
        Value* sel8 = b.build_vselect(cmp8, b.build_vmin(prod8, a8), b.build_vmax(sum8, b8));
        Value* sh8 = b.build_vshl(sel8, bc8);
        Value* lane = b.build_vextract_lane(sh8, 5);
        b.build_ret(b.build_vinsert_lane(sh8, lane, 11));
        fi8->rebuild_cfg_predecessors();

        check_x64_cert(*fi8, false, copts, "vec_i8x16_sse2");
        check_x64_cert(*fi8, true, copts, "vec_i8x16_avx2");
        check_arm64_cert(*fi8, copts, "vec_i8x16_neon");

        Function* fi16 = mod.create_function("vec_i16x8", Type::i16x8(), {Type::i16x8(), Type::i16x8(), Type::i16()});
        b.set_function(fi16);
        BasicBlock* e16 = b.append_block("entry");
        Value* a16 = b.add_block_param(e16, Type::i16x8());
        Value* b16 = b.add_block_param(e16, Type::i16x8());
        Value* s16 = b.add_block_param(e16, Type::i16());
        b.position_at_end(e16);
        Value* cmp16 = b.build_vcmp(Opcode::vcmp_le, a16, b16);
        Value* sel16 = b.build_vselect(cmp16, b.build_vadd(a16, b16), b.build_vsub(a16, b16));
        Value* sh16 = b.build_vashr(sel16, b.build_vbroadcast(Type::i16x8(), s16));
        b.build_ret(sh16);
        fi16->rebuild_cfg_predecessors();

        check_x64_cert(*fi16, false, copts, "vec_i16x8_sse2");
        check_x64_cert(*fi16, true, copts, "vec_i16x8_avx2");
        check_arm64_cert(*fi16, copts, "vec_i16x8_neon");

        Function* fi64 = mod.create_function("vec_i64x2", Type::i64x2(), {Type::i64x2(), Type::i64x2(), Type::i64()});
        b.set_function(fi64);
        BasicBlock* e64 = b.append_block("entry");
        Value* a64 = b.add_block_param(e64, Type::i64x2());
        Value* b64 = b.add_block_param(e64, Type::i64x2());
        Value* s64 = b.add_block_param(e64, Type::i64());
        b.position_at_end(e64);
        Value* bc64 = b.build_vbroadcast(Type::i64x2(), s64);
        Value* sh64 = b.build_vashr(a64, b.build_vbroadcast(Type::i64x2(), b.build_iconst_i64(3)));
        Value* m64 = b.build_vmul(sh64, b.build_vadd(b64, bc64));
        Value* l1 = b.build_vextract_lane(m64, 1);
        b.build_ret(b.build_vinsert_lane(m64, l1, 0));
        fi64->rebuild_cfg_predecessors();

        check_x64_cert(*fi64, false, copts, "vec_i64x2_sse2");
        check_x64_cert(*fi64, true, copts, "vec_i64x2_avx2");
        check_arm64_cert(*fi64, copts, "vec_i64x2_neon");
    }

    // 3) 128-bit f32x4 & f64x2: vadd/vsub/vmul/vneg/vmin/vmax/vsqrt/vfma/vround/vfloor/vceil/vtrunc/vcmp/vselect/vconvert/vbitcast/vany
    {
        Function* ff32 = mod.create_function("vec_f32x4", Type::f32x4(), {Type::f32x4(), Type::f32x4(), Type::f32x4()});
        b.set_function(ff32);
        BasicBlock* ef = b.append_block("entry");
        Value* vx = b.add_block_param(ef, Type::f32x4());
        Value* vy = b.add_block_param(ef, Type::f32x4());
        Value* vz = b.add_block_param(ef, Type::f32x4());
        b.position_at_end(ef);
        Value* vfm = b.build_vfma(vx, vy, b.build_vround(vz));
        Value* vcmp = b.build_vcmp(Opcode::vcmp_lt, vx, vy);
        Value* vsel = b.build_vselect(vcmp, b.build_vfloor(vfm), b.build_vtrunc(b.build_vadd(b.build_vneg(vx), vy)));
        Value* vcv = b.build_vconvert(Type::f32x4(), b.build_vconvert(Type::i32x4(), vsel));
        b.build_ret(b.build_vshuffle(vcv, b.build_vsqrt(b.build_vmax(vx, vy)), 0x4E));
        ff32->rebuild_cfg_predecessors();

        check_x64_cert(*ff32, false, copts, "vec_f32x4_sse2");
        check_x64_cert(*ff32, true, copts, "vec_f32x4_avx2");
        check_arm64_cert(*ff32, copts, "vec_f32x4_neon");

        Function* ff64 = mod.create_function("vec_f64x2", Type::f64x2(), {Type::f64x2(), Type::f64x2(), Type::f64()});
        b.set_function(ff64);
        BasicBlock* ef64 = b.append_block("entry");
        Value* dx = b.add_block_param(ef64, Type::f64x2());
        Value* dy = b.add_block_param(ef64, Type::f64x2());
        Value* ds = b.add_block_param(ef64, Type::f64());
        b.position_at_end(ef64);
        Value* bc = b.build_vbroadcast(Type::f64x2(), ds);
        Value* s0 = b.build_vadd(dx, dy);
        Value* c0 = b.build_vcmp(Opcode::vcmp_ge, s0, bc);
        Value* sel = b.build_vselect(c0, b.build_vceil(s0), b.build_vneg(dy));
        Value* lane1 = b.build_vextract_lane(sel, 1);
        Value* ins0 = b.build_vinsert_lane(sel, lane1, 0);
        b.build_ret(b.build_vinsert_lane(ins0, ds, 1));
        ff64->rebuild_cfg_predecessors();

        check_x64_cert(*ff64, false, copts, "vec_f64x2_sse2");
        check_x64_cert(*ff64, true, copts, "vec_f64x2_avx2");
        check_arm64_cert(*ff64, copts, "vec_f64x2_neon");

        // vload + vstore + vany (tests 16-byte memory + movemask on both x64 and ARM64)
        Function* vmem = mod.create_function("vec_mem_vany", Type::i32(), {Type::ptr(), Type::ptr()});
        b.set_function(vmem);
        BasicBlock* em = b.append_block("entry");
        Value* pi = b.add_block_param(em, Type::ptr());
        Value* po = b.add_block_param(em, Type::ptr());
        b.position_at_end(em);
        Value* ld0 = b.build_vload(Type::i32x4(), pi, 0);
        Value* ld1 = b.build_vload(Type::i32x4(), pi, 16);
        Value* sumv = b.build_vadd(ld0, ld1);
        b.build_vstore(Type::i32x4(), po, 0, sumv);
        Value* negs = b.build_vcmp(Opcode::vcmp_lt, sumv, b.build_vzero(Type::i32x4()));
        b.build_ret(b.build_vany(negs));
        vmem->rebuild_cfg_predecessors();

        check_x64_cert(*vmem, false, copts, "vec_mem_vany_sse2");
        check_x64_cert(*vmem, true, copts, "vec_mem_vany_avx2");
        check_arm64_cert(*vmem, copts, "vec_mem_vany_neon");
    }

    // 4) 256-bit AVX2 vectors: i32x8, i64x4 (incl. 2-half vmul + Vinsertf128/Vextractf128), f32x8, f64x4, vload/vstore!
    {
        Function* f256_i32 = mod.create_function("avx2_i32x8", Type::i32x8(), {Type::i32x8(), Type::i32x8(), Type::i32()});
        b.set_function(f256_i32);
        BasicBlock* e = b.append_block("entry");
        Value* a = b.add_block_param(e, Type::i32x8());
        Value* bv = b.add_block_param(e, Type::i32x8());
        Value* s = b.add_block_param(e, Type::i32());
        b.position_at_end(e);
        Value* bc = b.build_vbroadcast(Type::i32x8(), s);
        Value* sum = b.build_vadd(a, bv);
        Value* diff = b.build_vsub(b.build_vneg(a), bc);
        Value* cmp = b.build_vcmp(Opcode::vcmp_gt, sum, diff);
        Value* sel = b.build_vselect(cmp, b.build_vmin(sum, bv), b.build_vmax(diff, a));
        Value* shuf = b.build_vshuffle(sel, bc, 0xB1);
        Value* hi_lane = b.build_vextract_lane(shuf, 6);
        b.build_ret(b.build_vinsert_lane(shuf, hi_lane, 1));
        f256_i32->rebuild_cfg_predecessors();

        check_x64_cert(*f256_i32, /*avx=*/true, copts, "avx2_i32x8");

        Function* f256_i64 = mod.create_function("avx2_i64x4_mul", Type::i64x4(), {Type::i64x4(), Type::i64x4()});
        b.set_function(f256_i64);
        BasicBlock* e64 = b.append_block("entry");
        Value* a64 = b.add_block_param(e64, Type::i64x4());
        Value* b64 = b.add_block_param(e64, Type::i64x4());
        b.position_at_end(e64);
        Value* prod = b.build_vmul(a64, b64);
        Value* sh = b.build_vashr(prod, b.build_vbroadcast(Type::i64x4(), b.build_iconst_i64(4)));
        b.build_ret(b.build_vadd(sh, a64));
        f256_i64->rebuild_cfg_predecessors();

        check_x64_cert(*f256_i64, /*avx=*/true, copts, "avx2_i64x4_mul");

        Function* f256_f32 = mod.create_function("avx2_f32x8_mem", Type::i32(), {Type::ptr(), Type::ptr(), Type::f32()});
        b.set_function(f256_f32);
        BasicBlock* ef = b.append_block("entry");
        Value* pi = b.add_block_param(ef, Type::ptr());
        Value* po = b.add_block_param(ef, Type::ptr());
        Value* fs = b.add_block_param(ef, Type::f32());
        b.position_at_end(ef);
        Value* v0 = b.build_vload(Type::f32x8(), pi, 0);
        Value* v1 = b.build_vload(Type::f32x8(), pi, 32);
        Value* bc_f32 = b.build_vbroadcast(Type::f32x8(), fs);
        Value* fm = b.build_vfma(v0, v1, b.build_vneg(bc_f32));
        b.build_vstore(Type::f32x8(), po, 0, fm);
        Value* lt = b.build_vcmp(Opcode::vcmp_lt, fm, b.build_vzero(Type::f32x8()));
        b.build_ret(b.build_vany(lt));
        f256_f32->rebuild_cfg_predecessors();

        check_x64_cert(*f256_f32, /*avx=*/true, copts, "avx2_f32x8_mem");

        Function* f256_f64 = mod.create_function("avx2_f64x4", Type::f64x4(), {Type::f64x4(), Type::f64x4(), Type::f64()});
        b.set_function(f256_f64);
        BasicBlock* ed4 = b.append_block("entry");
        Value* da = b.add_block_param(ed4, Type::f64x4());
        Value* db = b.add_block_param(ed4, Type::f64x4());
        Value* ds = b.add_block_param(ed4, Type::f64());
        b.position_at_end(ed4);
        Value* dbc = b.build_vbroadcast(Type::f64x4(), ds);
        Value* dfm = b.build_vfma(da, db, b.build_vneg(dbc));
        Value* dcmp = b.build_vcmp(Opcode::vcmp_ge, dfm, da);
        Value* dsel = b.build_vselect(dcmp, b.build_vceil(dfm), b.build_vadd(da, db));
        Value* d2 = b.build_vextract_lane(dsel, 2);
        b.build_ret(b.build_vinsert_lane(dsel, d2, 0));
        f256_f64->rebuild_cfg_predecessors();

        check_x64_cert(*f256_f64, /*avx=*/true, copts, "avx2_f64x4");
    }

    // 5) Negative mutations on x64 SSE2, x64 AVX2 (256-bit), and ARM64 NEON -> Counterexample + forged cert rejected!
    {
        Function* fn128 = mod.create_function("neg_vadd128", Type::i32x4(), {Type::i32x4(), Type::i32x4()});
        b.set_function(fn128);
        BasicBlock* e = b.append_block("entry");
        Value* a = b.add_block_param(e, Type::i32x4());
        Value* bv = b.add_block_param(e, Type::i32x4());
        b.position_at_end(e);
        b.build_ret(b.build_vadd(a, bv));
        fn128->rebuild_cfg_predecessors();

        // x64 SSE2 mutation: Paddd -> Psubd
        x64::X64ISel xisel(Target::x64_linux(), CallingConvention::sysv64());
        auto xlir = xisel.lower(*fn128);
        REQUIRE(xlir != nullptr);
        auto good_x = verify_x64_isel_equivalence_certified(*fn128, *xlir, copts);
        REQUIRE(good_x.is_equivalent());
        bool xmut = false;
        for (auto& blk : xlir->blocks) {
            for (auto& ip : blk->instructions) {
                if (ip->opcode == codegen::LirOpcode::Paddd) {
                    ip->opcode = codegen::LirOpcode::Psubd;
                    xmut = true;
                    break;
                }
            }
            if (xmut) break;
        }
        REQUIRE(xmut);
        CHECK(verify_x64_isel_equivalence_certified(*fn128, *xlir, copts).equiv.is_counterexample());
        std::string err;
        CHECK(!verify_x64_isel_certificate(*fn128, *xlir, good_x, copts, &err));

        // ARM64 NEON mutation: Paddd -> Psubd
        aarch64::AArch64ISel aisel(Target::aarch64_macos(), CallingConvention::apple_aapcs64());
        auto alir = aisel.lower(*fn128);
        REQUIRE(alir != nullptr);
        auto good_a = verify_arm64_isel_equivalence_certified(*fn128, *alir, copts);
        REQUIRE(good_a.is_equivalent());
        bool amut = false;
        for (auto& blk : alir->blocks) {
            for (auto& ip : blk->instructions) {
                if (ip->opcode == codegen::LirOpcode::Paddd || ip->opcode == codegen::LirOpcode::Vpaddd) {
                    ip->opcode = codegen::LirOpcode::Psubd;
                    amut = true;
                    break;
                }
            }
            if (amut) break;
        }
        REQUIRE(amut);
        CHECK(verify_arm64_isel_equivalence_certified(*fn128, *alir, copts).equiv.is_counterexample());
        CHECK(!verify_arm64_isel_certificate(*fn128, *alir, good_a, copts, &err));

        // x64 AVX2 256-bit mutation: Vpaddd -> Vpsubd (ensures high 128-bit lanes are also checked!)
        Function* fn256 = mod.create_function("neg_vadd256", Type::i32x8(), {Type::i32x8(), Type::i32x8()});
        b.set_function(fn256);
        BasicBlock* e2 = b.append_block("entry");
        Value* a2 = b.add_block_param(e2, Type::i32x8());
        Value* b2 = b.add_block_param(e2, Type::i32x8());
        b.position_at_end(e2);
        b.build_ret(b.build_vadd(a2, b2));
        fn256->rebuild_cfg_predecessors();

        x64::X64ISel xisel_avx(Target::x64_linux(), CallingConvention::sysv64());
        xisel_avx.set_avx(true);
        auto xlir256 = xisel_avx.lower(*fn256);
        REQUIRE(xlir256 != nullptr);
        auto good_256 = verify_x64_isel_equivalence_certified(*fn256, *xlir256, copts);
        REQUIRE(good_256.is_equivalent());
        bool mut256 = false;
        for (auto& blk : xlir256->blocks) {
            for (auto& ip : blk->instructions) {
                if (ip->opcode == codegen::LirOpcode::Vpaddd) {
                    ip->opcode = codegen::LirOpcode::Vpsubd;
                    mut256 = true;
                    break;
                }
            }
            if (mut256) break;
        }
        REQUIRE(mut256);
        CHECK(verify_x64_isel_equivalence_certified(*fn256, *xlir256, copts).equiv.is_counterexample());
        CHECK(!verify_x64_isel_certificate(*fn256, *xlir256, good_256, copts, &err));

        // Upper-128-only negative mutation: mutating Vmovaps -> Movaps on the 256-bit return
        // keeps lanes [0..3] identical while zeroing upper lanes [4..7] (VEX.128), proving
        // upper-128 miscompiles are caught!
        auto xlir256_hi = xisel_avx.lower(*fn256);
        REQUIRE(xlir256_hi != nullptr);
        bool mut_hi = false;
        for (auto& blk : xlir256_hi->blocks) {
            for (auto& ip : blk->instructions) {
                if (ip->opcode == codegen::LirOpcode::Vmovaps) {
                    ip->opcode = codegen::LirOpcode::Movaps;
                    mut_hi = true;
                    break;
                }
            }
            if (mut_hi) break;
        }
        REQUIRE(mut_hi);
        CHECK(verify_x64_isel_equivalence_certified(*fn256, *xlir256_hi, copts).equiv.is_counterexample());
        CHECK(!verify_x64_isel_certificate(*fn256, *xlir256_hi, good_256, copts, &err));
    }
}

// SIMD MIR against the machine code (x64 SSE2/AVX2, ARM64 NEON) and bytecode it
// becomes, and against those with a bit changed. One case per lane type: these
// are the longest proofs here, and ctest runs cases side by side.
namespace simd_mc {

    static const CertifiedMirEquivOptions copts = [] {
        CertifiedMirEquivOptions o;
        o.raw_no_rewrite = true;
        o.prefer_lrat_only = true;
        o.retain_sat_proof = true;
        o.equiv_opts.check_memory = true;
        o.equiv_opts.max_sat_conflicts = 50000;
        return o;
    }();

    static const auto verify_x64_mc = [](const Function& fn, bool avx, const char* tag) -> std::pair<std::unique_ptr<codegen::LirFunction>, std::vector<uint8_t>> {
        const CallingConvention cc = CallingConvention::sysv64();
        x64::X64ISel isel(Target::x64_linux(), cc);
        isel.set_avx(avx);
        auto lir = isel.lower(fn);
        REQUIRE(lir != nullptr);
        lir->sort_blocks_rpo();
        codegen::LivenessAnalysis live(*lir);
        live.run();
        codegen::run_linear_scan_regalloc(*lir, live, cc);
        codegen::CompilationResult cr = codegen::compile_lir_to_x64(*lir, Target::x64_linux());
        REQUIRE(!cr.code_buffer.bytes().empty());
        auto cert = verify_x64_mc_equivalence_certified(fn, *lir, cr.code_buffer.bytes(), copts);
        if (!cert.is_equivalent()) {
            std::cerr << "[x64 SIMD MC FAIL] " << tag << " (avx=" << avx << "): " << cert.equiv.diagnostic << "\n";
        }
        CHECK(cert.is_equivalent());
        CHECK(cert.independently_verified);
        std::string err;
        CHECK(verify_x64_mc_certificate(fn, *lir, cr.code_buffer.bytes(), cert, copts, &err));
        return {std::move(lir), cr.code_buffer.bytes()};
    };

    static const auto verify_arm64_mc = [](const Function& fn, const char* tag) -> std::pair<std::unique_ptr<codegen::LirFunction>, std::vector<uint8_t>> {
        const CallingConvention cc = CallingConvention::apple_aapcs64();
        aarch64::AArch64ISel isel(Target::aarch64_macos(), cc);
        auto lir = isel.lower(fn);
        REQUIRE(lir != nullptr);
        lir->sort_blocks_rpo();
        codegen::LivenessAnalysis live(*lir);
        live.run();
        codegen::run_linear_scan_regalloc(*lir, live, cc);
        aarch64::AArch64CompilationResult cr = aarch64::compile_lir_to_aarch64(*lir, Target::aarch64_macos());
        REQUIRE(!cr.code_buffer.bytes().empty());
        auto cert = verify_arm64_mc_equivalence_certified(fn, *lir, cr.code_buffer.bytes(), copts);
        if (!cert.is_equivalent()) {
            std::cerr << "[ARM64 NEON MC FAIL] " << tag << ": " << cert.equiv.diagnostic << "\n";
        }
        CHECK(cert.is_equivalent());
        CHECK(cert.independently_verified);
        std::string err;
        CHECK(verify_arm64_mc_certificate(fn, *lir, cr.code_buffer.bytes(), cert, copts, &err));
        return {std::move(lir), cr.code_buffer.bytes()};
    };

    static const auto verify_bc = [](const Function& fn, const char* tag) -> std::unique_ptr<BytecodeFunction> {
        BytecodeCompiler compiler;
        auto bfn = compiler.compile(fn);
        REQUIRE(bfn != nullptr);
        auto cert = verify_bytecode_equivalence_certified(fn, *bfn, copts);
        if (!cert.is_equivalent()) {
            std::cerr << "[Bytecode SIMD FAIL] " << tag << ": " << cert.equiv.diagnostic << "\n";
        }
        CHECK(cert.is_equivalent());
        CHECK(cert.independently_verified);
        std::string err;
        CHECK(verify_bytecode_certificate(fn, *bfn, cert, copts, &err));
        return bfn;
    };

TEST_CASE("Formal SIMD MC & Bytecode TV - i32x4 And Its Mutations") {
    {
        Module mod("simd_mc_i32x4");
        Builder b;

        Function* fi32 = mod.create_function("mc_i32x4", Type::i32x4(), {Type::i32x4(), Type::i32x4()});
        b.set_function(fi32);
        BasicBlock* e0 = b.append_block("entry");
        Value* x0 = b.add_block_param(e0, Type::i32x4());
        Value* y0 = b.add_block_param(e0, Type::i32x4());
        b.position_at_end(e0);
        b.build_ret(b.build_vxor(b.build_vadd(x0, y0), b.build_vsub(x0, y0)));
        fi32->rebuild_cfg_predecessors();

        auto [x_lir_sse, x_bytes_sse] = verify_x64_mc(*fi32, false, "mc_i32x4_sse2");
        verify_x64_mc(*fi32, true, "mc_i32x4_avx");
        auto [a_lir_i32, a_bytes_i32] = verify_arm64_mc(*fi32, "mc_i32x4_neon");
        auto bc_i32 = verify_bc(*fi32, "mc_i32x4_bc");

        // Negative mutation 1 (x64 SSE2 machine bytes): mutate PADDD (0xFE) -> PSUBD (0xFA)
        {
            std::vector<uint8_t> bad = x_bytes_sse;
            bool mutated = false;
            for (size_t i = 1; i < bad.size(); ++i) {
                if (bad[i - 1] == 0x0Fu && bad[i] == 0xFEu) { bad[i] = 0xFAu; mutated = true; break; }
            }
            REQUIRE(mutated);
            CHECK(verify_x64_mc_equivalence_certified(*fi32, *x_lir_sse, bad, copts).equiv.is_counterexample());
        }

        // Negative mutation 2 (ARM64 NEON machine words): flip bit 29 turning ADD.4S -> SUB.4S
        {
            std::vector<uint8_t> bad = a_bytes_i32;
            bool mutated = false;
            for (size_t off = 0; off + 4 <= bad.size(); off += 4) {
                uint32_t w = 0;
                std::memcpy(&w, &bad[off], 4);
                if ((w & 0xFFE0FC00u) == 0x4EA08400u) {
                    w |= (1u << 29); // ADD.4S -> SUB.4S
                    std::memcpy(&bad[off], &w, 4);
                    mutated = true;
                    break;
                }
            }
            REQUIRE(mutated);
            CHECK(verify_arm64_mc_equivalence_certified(*fi32, *a_lir_i32, bad, copts).equiv.is_counterexample());
        }

        // Negative mutation 3 (Bytecode SIMD): mutate BytecodeOp::vadd -> BytecodeOp::vsub
        {
            BytecodeFunction bad_bc = *bc_i32;
            bool mutated = false;
            for (BytecodeWord& word : bad_bc.code) {
                if (decode_op(word) == BytecodeOp::vadd) {
                    word = (word & ~uint64_t{0xFF}) | static_cast<uint64_t>(BytecodeOp::vsub);
                    mutated = true;
                    break;
                }
            }
            REQUIRE(mutated);
            CHECK(verify_bytecode_equivalence_certified(*fi32, bad_bc, copts).equiv.is_counterexample());
        }

    }
}

TEST_CASE("Formal SIMD MC & Bytecode TV - f32x4 And Its Mutations") {
    {
        Module mod("simd_mc_f32x4");
        Builder b;

        Function* ff32 = mod.create_function("mc_f32x4", Type::f32x4(), {Type::f32x4(), Type::f32x4()});
        b.set_function(ff32);
        BasicBlock* e1 = b.append_block("entry");
        Value* fx0 = b.add_block_param(e1, Type::f32x4());
        Value* fy0 = b.add_block_param(e1, Type::f32x4());
        b.position_at_end(e1);
        b.build_ret(b.build_vmul(b.build_vadd(fx0, fy0), b.build_vsub(fx0, fy0)));
        ff32->rebuild_cfg_predecessors();

        verify_x64_mc(*ff32, false, "mc_f32x4_sse2");
        verify_x64_mc(*ff32, true, "mc_f32x4_avx");
        auto [a_lir_f32, a_bytes_f32] = verify_arm64_mc(*ff32, "mc_f32x4_neon");
        verify_bc(*ff32, "mc_f32x4_bc");

        // Negative mutation 4 (ARM64 NEON float words): flip bit 23 turning FADD.4S -> FSUB.4S
        {
            std::vector<uint8_t> bad = a_bytes_f32;
            bool mutated = false;
            for (size_t off = 0; off + 4 <= bad.size(); off += 4) {
                uint32_t w = 0;
                std::memcpy(&w, &bad[off], 4);
                if ((w & 0xFFE0FC00u) == 0x4E20D400u) {
                    w |= (1u << 23); // FADD.4S -> FSUB.4S
                    std::memcpy(&bad[off], &w, 4);
                    mutated = true;
                    break;
                }
            }
            REQUIRE(mutated);
            CHECK(verify_arm64_mc_equivalence_certified(*ff32, *a_lir_f32, bad, copts).equiv.is_counterexample());
        }

    }
}

TEST_CASE("Formal SIMD MC & Bytecode TV - f64x2") {
    {
        Module mod("simd_mc_f64x2");
        Builder b;

        Function* ff64 = mod.create_function("mc_f64x2", Type::f64x2(), {Type::f64x2(), Type::f64x2()});
        b.set_function(ff64);
        BasicBlock* e2 = b.append_block("entry");
        Value* dx0 = b.add_block_param(e2, Type::f64x2());
        Value* dy0 = b.add_block_param(e2, Type::f64x2());
        b.position_at_end(e2);
        b.build_ret(b.build_vadd(dx0, dy0));
        ff64->rebuild_cfg_predecessors();

        verify_x64_mc(*ff64, false, "mc_f64x2_sse2");
        verify_x64_mc(*ff64, true, "mc_f64x2_avx");
        verify_arm64_mc(*ff64, "mc_f64x2_neon");
        verify_bc(*ff64, "mc_f64x2_bc");
    }

}

TEST_CASE("Formal SIMD MC & Bytecode TV - i32x8 And Its VEX.L Mutation") {
    {
        Module mod("simd_mc_i32x8");
        Builder b;

        Function* f256i = mod.create_function("mc_i32x8", Type::i32x8(), {Type::i32x8(), Type::i32x8()});
        b.set_function(f256i);
        BasicBlock* e0 = b.append_block("entry");
        Value* a0 = b.add_block_param(e0, Type::i32x8());
        Value* b0 = b.add_block_param(e0, Type::i32x8());
        b.position_at_end(e0);
        b.build_ret(b.build_vadd(a0, b0));
        f256i->rebuild_cfg_predecessors();

        auto [x_lir_256, x_bytes_256] = verify_x64_mc(*f256i, true, "mc_i32x8_avx2");
        verify_bc(*f256i, "mc_i32x8_bc");

        // Negative mutation 5 (x64 AVX2 VEX.L bit 1 -> 0): silently downgrades 256-bit VPADDD
        // to 128-bit VPADDD (zeroing upper 128 bits!). MUST catch counterexample!
        {
            std::vector<uint8_t> bad = x_bytes_256;
            bool mutated = false;
            for (size_t i = 0; i + 2 < bad.size(); ++i) {
                if (bad[i] == 0xC5u && (bad[i + 1] & 0x04u) != 0u && bad[i + 2] == 0xFEu) {
                    bad[i + 1] &= static_cast<uint8_t>(~0x04u); // L: 1 -> 0
                    mutated = true;
                    break;
                }
                if (bad[i] == 0xC4u && i + 3 < bad.size() && (bad[i + 2] & 0x04u) != 0u && bad[i + 3] == 0xFEu) {
                    bad[i + 2] &= static_cast<uint8_t>(~0x04u); // L: 1 -> 0
                    mutated = true;
                    break;
                }
            }
            REQUIRE(mutated);
            CHECK(verify_x64_mc_equivalence_certified(*f256i, *x_lir_256, bad, copts).equiv.is_counterexample());
        }

    }
}

TEST_CASE("Formal SIMD MC & Bytecode TV - f32x8 And Its Mutation") {
    {
        Module mod("simd_mc_f32x8");
        Builder b;

        Function* f256f = mod.create_function("mc_f32x8", Type::f32x8(), {Type::f32x8(), Type::f32x8()});
        b.set_function(f256f);
        BasicBlock* e1 = b.append_block("entry");
        Value* fa = b.add_block_param(e1, Type::f32x8());
        Value* fb = b.add_block_param(e1, Type::f32x8());
        b.position_at_end(e1);
        b.build_ret(b.build_vadd(fa, fb));
        f256f->rebuild_cfg_predecessors();

        auto [x_lir_256f, x_bytes_256f] = verify_x64_mc(*f256f, true, "mc_f32x8_avx2");
        verify_bc(*f256f, "mc_f32x8_bc");

        // Negative mutation 6 (x64 AVX2 float opcode): mutate VADDPS (0x58) -> VSUBPS (0x5C)
        {
            std::vector<uint8_t> bad = x_bytes_256f;
            bool mutated = false;
            for (size_t i = 0; i + 2 < bad.size(); ++i) {
                if (bad[i] == 0xC5u && bad[i + 2] == 0x58u) { bad[i + 2] = 0x5Cu; mutated = true; break; }
                if (bad[i] == 0xC4u && i + 3 < bad.size() && bad[i + 3] == 0x58u) { bad[i + 3] = 0x5Cu; mutated = true; break; }
            }
            REQUIRE(mutated);
            CHECK(verify_x64_mc_equivalence_certified(*f256f, *x_lir_256f, bad, copts).equiv.is_counterexample());
        }
    }

}

TEST_CASE("Formal SIMD MC & Bytecode TV - 8-Tier Proof Bundle Of An SLP-Vectorized f32x4 Memory Kernel") {
    {
        Module before_mod("slp_8tier_before");
        Module after_mod("slp_8tier_after");
        auto build_slp = [](Module& m) -> Function* {
            Function* fn = m.create_function("slp_fadd4", Type::i32(), {Type::ptr(), Type::ptr(), Type::ptr()});
            Builder b(*fn);
            BasicBlock* bb = b.append_block("entry");
            Value* pa = b.add_block_param(bb, Type::ptr());
            Value* pb = b.add_block_param(bb, Type::ptr());
            Value* po = b.add_block_param(bb, Type::ptr());
            b.position_at_end(bb);
            Value* a[4], *bv[4], *s[4];
            for (int i = 0; i < 4; ++i) a[i] = b.build_load(Type::f32(), pa, i * 4);
            for (int i = 0; i < 4; ++i) bv[i] = b.build_load(Type::f32(), pb, i * 4);
            for (int i = 0; i < 4; ++i) s[i] = b.build_add(a[i], bv[i]);
            for (int i = 0; i < 4; ++i) b.build_store(Type::f32(), po, i * 4, s[i]);
            b.build_ret(b.build_iconst_i32(0));
            fn->rebuild_cfg_predecessors();
            return fn;
        };
        build_slp(before_mod);
        Function* aft = build_slp(after_mod);
        SlpOptions slp_opts;
        REQUIRE(slp_vectorize_function(*aft, slp_opts));
        aft->rebuild_cfg_predecessors();
        REQUIRE(has_vector_opcode(*aft, Opcode::vload));
        REQUIRE(has_vector_opcode(*aft, Opcode::vstore));

        std::filesystem::path bdir = std::filesystem::temp_directory_path() / "brass_m43_slp_8tier_bundle";
        std::error_code ec;
        std::filesystem::remove_all(bdir, ec);
        FullPipelineProofBundleOptions fopts;
        auto rep = export_full_pipeline_proof_bundle(before_mod, after_mod, bdir.string(), fopts);
        if (!rep.ok) std::cerr << "[8-tier SLP bundle FAIL] " << rep.error << "\n";
        CHECK(rep.ok);
        CHECK(rep.functions_certified == 1);
        CHECK(rep.tiers_certified == 8);
        CHECK(rep.lrat_vcs_exported > 0);
        CHECK(rep.stack_maps_verified == 4);
        std::filesystem::remove_all(bdir, ec);
    }

}

#include "test_formal_simd_mc_ext.hpp"

}  // namespace simd_mc

#ifdef BRASS_STANDALONE_TEST
BRASS_TEST_MAIN()
#endif
