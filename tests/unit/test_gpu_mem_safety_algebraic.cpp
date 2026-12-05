#include "test_framework.hpp"

#include <brass/codegen/kernel_jit.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/module.hpp>
#include <brass/target/ptx/ptx_isel.hpp>
#include <brass/target/spirv/spirv_ir.hpp>
#include <brass/target/spirv/spirv_isel.hpp>
#include <brass/verify/gpu_kernel_prover.hpp>

using namespace brass;
using namespace brass::codegen;
using namespace brass::verify;

namespace {

ptx::Function lower_ptx(const Function& fn) {
    ptx::PtxISel isel;
    return isel.lower(fn);
}

spirv::Module lower_spirv(const Function& fn, uint32_t lx = 64) {
    target::SpirvOptions opts;
    opts.local_size_x = lx;
    spirv::Module m(opts.spirv_version);
    spirv::SpirvISel isel(m, opts);
    isel.lower(fn);
    return m;
}

Value* build_clamp_i32(Builder& b, Value* v, Value* lo, Value* hi) {
    Value* t = b.build_select(b.build_slt(v, lo), lo, v);
    return b.build_select(b.build_sgt(t, hi), hi, t);
}

} // namespace

TEST_CASE("gpu_mem_safety_algebraic_signed_2d_rgb_chw") {
    Module mod("alg_signed_rgb_chw");
    Function* fn = mod.create_function(
        "rgb_chw_signed", Type::void_type(),
        {Type::ptr(), Type::ptr(), Type::ptr(), Type::i32(), Type::i32()});
    KernelBuilder kb(mod, fn);
    Builder& b = kb.builder();
    BasicBlock* entry = b.append_block("entry");
    b.position_at_end(entry);

    Value* p_rgb = b.add_block_param(entry, Type::ptr());
    Value* p_chw = b.add_block_param(entry, Type::ptr());
    Value* p_out = b.add_block_param(entry, Type::ptr());
    Value* w = b.add_block_param(entry, Type::i32());
    Value* h = b.add_block_param(entry, Type::i32());

    Value* plane = b.build_mul(w, h);
    Value* gid = b.build_add(b.build_mul(kb.ctaid_x(), kb.ntid_x()), kb.tid_x());
    kb.if_then(b.build_slt(gid, plane), [&] {
        Value* c3 = kb.const_i32(3);
        Value* base = b.build_mul(gid, c3);
        Value* v0 = kb.load_f32_indexed(p_rgb, base, 4, 0);
        Value* v1 = kb.load_f32_indexed(p_rgb, b.build_add(base, kb.const_i32(1)), 4, 0);
        Value* v2 = kb.load_f32_indexed(p_rgb, b.build_add(base, kb.const_i32(2)), 4, 0);

        Value* c0 = kb.load_f32_indexed(p_chw, gid, 4, 0);
        Value* c1 = kb.load_f32_indexed(p_chw, b.build_add(gid, plane), 4, 0);
        Value* c2 = kb.load_f32_indexed(p_chw, b.build_add(gid, b.build_mul(kb.const_i32(2), plane)), 4, 0);
        Value* sum = b.build_add(b.build_add(v0, v1), b.build_add(v2, b.build_add(c0, b.build_add(c1, c2))));
        kb.store_f32_indexed(p_out, gid, sum, 4, 0);
    });
    b.build_ret_void();
    fn->rebuild_cfg_predecessors();

    GpuProverOptions opts;
    opts.local_size_x = 64;
    opts.max_sat_conflicts = 4000;
    opts.buffers = {
        GpuBufferSpec{0, 0, 3, 4, 4, 4, -1, 3},
        GpuBufferSpec{1, 0, 3, 4, 4, 4, -1, 3},
        GpuBufferSpec{2, 0, 3, 4, 4, 4, -1, 1},
    };
    opts.param_constraints = {
        {3, UINT32_MAX, 1, 0},
        {4, UINT32_MAX, 1, 0},
    };

    const auto r_mir = verify_gpu_memory_safety(*fn, opts);
    if (!r_mir.is_safe()) {
        std::printf("  mir status=%d global=%u align=%u diag=%s\n",
                    static_cast<int>(r_mir.status), r_mir.global_accesses_proven,
                    r_mir.alignments_proven, r_mir.diagnostic.c_str());
    }
    CHECK(r_mir.is_safe());
    const auto r_spv = verify_spirv_memory_safety(lower_spirv(*fn, 64), opts);
    if (!r_spv.is_safe()) {
        std::printf("  spv status=%d global=%u align=%u diag=%s\n",
                    static_cast<int>(r_spv.status), r_spv.global_accesses_proven,
                    r_spv.alignments_proven, r_spv.diagnostic.c_str());
    }
    CHECK(r_spv.is_safe());
    const auto r_ptx = verify_ptx_memory_safety(lower_ptx(*fn), opts);
    if (!r_ptx.is_safe()) {
        std::printf("  ptx status=%d global=%u align=%u diag=%s\n",
                    static_cast<int>(r_ptx.status), r_ptx.global_accesses_proven,
                    r_ptx.alignments_proven, r_ptx.diagnostic.c_str());
    }
    CHECK(r_ptx.is_safe());
}

TEST_CASE("gpu_mem_safety_algebraic_sdiv_rem_clamp_and_weights_offset") {
    Module mod("alg_blur_clamp");
    Function* fn = mod.create_function(
        "blur_clamp_offset", Type::void_type(),
        {Type::ptr(), Type::ptr(), Type::ptr(), Type::i32(), Type::i32(), Type::i32()});
    KernelBuilder kb(mod, fn);
    Builder& b = kb.builder();
    BasicBlock* entry = b.append_block("entry");
    b.position_at_end(entry);

    Value* src = b.add_block_param(entry, Type::ptr());
    Value* dst = b.add_block_param(entry, Type::ptr());
    Value* weights = b.add_block_param(entry, Type::ptr());
    Value* w = b.add_block_param(entry, Type::i32());
    Value* h = b.add_block_param(entry, Type::i32());
    Value* radius = b.add_block_param(entry, Type::i32());

    Value* total = b.build_mul(w, h);
    Value* gid = b.build_add(b.build_mul(kb.ctaid_x(), kb.ntid_x()), kb.tid_x());
    kb.if_then(b.build_slt(gid, total), [&] {
        Value* y = b.build_sdiv(gid, w);
        Value* x = b.build_sub(gid, b.build_mul(y, w));
        Value* c0 = kb.const_i32(0);
        Value* c1 = kb.const_i32(1);
        Value* wm1 = b.build_sub(w, c1);
        Value* neg_r = b.build_sub(c0, radius);
        Value* rp1 = b.build_add(radius, c1);
        Value* acc = kb.for_range_reduce(neg_r, rp1, c1, kb.const_f32(0.0f), [&](Value* k, Value* sum) {
            Value* sx = build_clamp_i32(b, b.build_add(x, k), c0, wm1);
            Value* sample = kb.load_f32_indexed(src, b.build_add(b.build_mul(y, w), sx), 4, 0);
            Value* weight = kb.load_f32_indexed(weights, b.build_add(k, radius), 4, 0);
            return b.build_add(sum, b.build_mul(sample, weight));
        });
        kb.store_f32_indexed(dst, b.build_add(b.build_mul(y, w), x), acc, 4, 0);
    });
    b.build_ret_void();
    fn->rebuild_cfg_predecessors();

    GpuProverOptions opts;
    opts.local_size_x = 64;
    opts.loop_unroll_bound = 2;
    opts.max_sat_conflicts = 4000;
    opts.buffers = {
        GpuBufferSpec{0, 0, 3, 4, 4, 4, -1, 1},
        GpuBufferSpec{1, 0, 3, 4, 4, 4, -1, 1},
        GpuBufferSpec{2, 0, 5, 4, 4, -1, -1, 2, 1},
    };
    opts.param_constraints = {
        {3, UINT32_MAX, 1, 0},
        {4, UINT32_MAX, 1, 0},
        {5, UINT32_MAX, 0, 0},
    };

    const auto r_mir = verify_gpu_memory_safety(*fn, opts);
    if (!r_mir.is_safe()) {
        std::printf("  mir status=%d global=%u align=%u diag=%s\n",
                    static_cast<int>(r_mir.status), r_mir.global_accesses_proven,
                    r_mir.alignments_proven, r_mir.diagnostic.c_str());
    }
    CHECK(r_mir.is_safe());
    const auto r_spv = verify_spirv_memory_safety(lower_spirv(*fn, 64), opts);
    if (!r_spv.is_safe()) {
        std::printf("  spv status=%d global=%u align=%u diag=%s\n",
                    static_cast<int>(r_spv.status), r_spv.global_accesses_proven,
                    r_spv.alignments_proven, r_spv.diagnostic.c_str());
    }
    CHECK(r_spv.is_safe());
    const auto r_ptx = verify_ptx_memory_safety(lower_ptx(*fn), opts);
    if (!r_ptx.is_safe()) {
        std::printf("  ptx status=%d global=%u align=%u diag=%s\n",
                    static_cast<int>(r_ptx.status), r_ptx.global_accesses_proven,
                    r_ptx.alignments_proven, r_ptx.diagnostic.c_str());
    }
    CHECK(r_ptx.is_safe());
}

TEST_CASE("gpu_mem_safety_algebraic_64bit_multiplane_nested_loops") {
    Module mod("alg_nested_64bit");
    Function* fn = mod.create_function(
        "nested_64bit_planes", Type::void_type(),
        {Type::ptr(), Type::ptr(), Type::ptr(), Type::i32(), Type::i32()});
    KernelBuilder kb(mod, fn);
    Builder& b = kb.builder();

    BasicBlock* entry = b.append_block("entry");
    BasicBlock* phdr = b.append_block("phdr");
    BasicBlock* pbody = b.append_block("pbody");
    BasicBlock* nhdr = b.append_block("nhdr");
    BasicBlock* nbody = b.append_block("nbody");
    BasicBlock* pstore = b.append_block("pstore");
    BasicBlock* done = b.append_block("done");
    b.position_at_end(entry);

    Value* p_out = b.add_block_param(entry, Type::ptr());
    Value* p_xy = b.add_block_param(entry, Type::ptr());
    Value* p_ang = b.add_block_param(entry, Type::ptr());
    Value* p_H = b.add_block_param(entry, Type::i32());
    Value* p_W = b.add_block_param(entry, Type::i32());

    Value* gid = b.build_add(b.build_mul(kb.ctaid_x(), kb.ntid_x()), kb.tid_x());
    Value* stride = b.build_mul(kb.nctaid_x(), kb.const_i32(256));
    Value* hw = b.build_mul(p_H, p_W);
    Value* hw64 = b.build_zext_i64(hw);
    Value* hw2_64 = b.build_add(hw64, hw64);
    b.build_br(phdr, {gid});

    b.position_at_end(phdr);
    Value* phi_p = b.add_block_param(phdr, Type::i32());
    b.build_br_if(b.build_ult(phi_p, hw), pbody, {}, done, {});

    b.position_at_end(pbody);
    Value* p0 = b.build_zext_i64(phi_p);
    b.build_br(nhdr, {kb.const_i32(0), kb.const_f32(0.0f)});

    b.position_at_end(nhdr);
    Value* phi_nn = b.add_block_param(nhdr, Type::i32());
    Value* phi_acc = b.add_block_param(nhdr, Type::f32());
    b.build_br_if(b.build_slt(phi_nn, kb.const_i32(25)), nbody, {}, pstore, {});

    b.position_at_end(nbody);
    Value* nn64 = b.build_zext_i64(phi_nn);
    Value* ch_off = b.build_add(b.build_mul(nn64, hw64), p0);
    Value* ch_off2 = b.build_add(b.build_mul(b.build_add(nn64, b.build_iconst_i64(25)), hw64), p0);
    Value* v_xy = kb.load_f32_indexed(p_xy, ch_off2, 4, 0);
    Value* v_ang = kb.load_f32_indexed(p_ang, ch_off, 4, 0);
    Value* next_acc = b.build_add(phi_acc, b.build_mul(v_xy, v_ang));
    b.build_br(nhdr, {b.build_add(phi_nn, kb.const_i32(1)), next_acc});

    b.position_at_end(pstore);
    kb.store_f32_indexed(p_out, p0, phi_acc, 4, 0);
    kb.store_f32_indexed(p_out, b.build_add(p0, hw64), phi_acc, 4, 0);
    kb.store_f32_indexed(p_out, b.build_add(p0, hw2_64), phi_acc, 4, 0);
    b.build_br(phdr, {b.build_add(phi_p, stride)});

    b.position_at_end(done);
    b.build_ret_void();
    fn->rebuild_cfg_predecessors();

    GpuProverOptions opts;
    opts.local_size_x = 256;
    opts.loop_unroll_bound = 2;
    opts.max_sat_conflicts = 4000;
    opts.buffers = {
        GpuBufferSpec{0, 0, 3, 4, 16, 4, -1, 3},
        GpuBufferSpec{1, 0, 3, 4, 16, 4, -1, 50},
        GpuBufferSpec{2, 0, 3, 4, 16, 4, -1, 25},
    };
    opts.param_constraints = {
        {3, UINT32_MAX, 1, 0},
        {4, UINT32_MAX, 1, 0},
    };

    CHECK(verify_gpu_memory_safety(*fn, opts).is_safe());
    CHECK(verify_spirv_memory_safety(lower_spirv(*fn, 256), opts).is_safe());
    CHECK(verify_ptx_memory_safety(lower_ptx(*fn), opts).is_safe());
}

TEST_CASE("gpu_mem_safety_algebraic_negative_soundness") {
    // 1. Negative signed index guarded only by slt(gid - 1, w * h) -> must catch OOB (-1)
    {
        Module mod("neg_signed_slt");
        Function* fn = mod.create_function(
            "neg_signed_slt", Type::void_type(), {Type::ptr(), Type::i32(), Type::i32()});
        KernelBuilder kb(mod, fn);
        Builder& b = kb.builder();
        BasicBlock* entry = b.append_block("entry");
        b.position_at_end(entry);
        Value* buf = b.add_block_param(entry, Type::ptr());
        Value* w = b.add_block_param(entry, Type::i32());
        Value* h = b.add_block_param(entry, Type::i32());
        Value* total = b.build_mul(w, h);
        Value* idx = b.build_sub(b.build_add(b.build_mul(kb.ctaid_x(), kb.ntid_x()), kb.tid_x()), kb.const_i32(1));
        kb.if_then(b.build_slt(idx, total), [&] {
            kb.store_f32_indexed(buf, idx, kb.const_f32(1.0f), 4, 0);
        });
        b.build_ret_void();
        fn->rebuild_cfg_predecessors();

        GpuProverOptions opts;
        opts.local_size_x = 64;
        opts.buffers = {GpuBufferSpec{0, 0, 1, 4, 4, 2, -1, 1}};
        opts.param_constraints = {{1, UINT32_MAX, 1, 0}, {2, UINT32_MAX, 1, 0}};
        CHECK(verify_gpu_memory_safety(*fn, opts).is_counterexample());
        CHECK(verify_spirv_memory_safety(lower_spirv(*fn, 64), opts).is_counterexample());
    }

    // 2. SDiv of possibly-negative numerator -> must NOT falsely prove safe
    {
        Module mod("neg_sdiv");
        Function* fn = mod.create_function(
            "neg_sdiv", Type::void_type(), {Type::ptr(), Type::i32(), Type::i32()});
        KernelBuilder kb(mod, fn);
        Builder& b = kb.builder();
        BasicBlock* entry = b.append_block("entry");
        b.position_at_end(entry);
        Value* buf = b.add_block_param(entry, Type::ptr());
        Value* w = b.add_block_param(entry, Type::i32());
        Value* h = b.add_block_param(entry, Type::i32());
        Value* total = b.build_mul(w, h);
        Value* neg_num = b.build_sub(b.build_add(b.build_mul(kb.ctaid_x(), kb.ntid_x()), kb.tid_x()), kb.const_i32(4));
        kb.if_then(b.build_slt(neg_num, total), [&] {
            Value* q = b.build_sdiv(neg_num, w);
            kb.store_f32_indexed(buf, q, kb.const_f32(1.0f), 4, 0);
        });
        b.build_ret_void();
        fn->rebuild_cfg_predecessors();

        GpuProverOptions opts;
        opts.local_size_x = 64;
        opts.buffers = {GpuBufferSpec{0, 0, 1, 4, 4, 2, -1, 1}};
        opts.param_constraints = {{1, UINT32_MAX, 1, 0}, {2, UINT32_MAX, 1, 0}};
        CHECK(!verify_gpu_memory_safety(*fn, opts).is_safe());
        CHECK(!verify_spirv_memory_safety(lower_spirv(*fn, 64), opts).is_safe());
    }

    // 3. 64-bit Mul64 plane OOB: (nn + 26) * hw + p0 against 50 * hw (24 + 26 == 50 -> OOB)
    {
        Module mod("neg_mul64_oob");
        Function* fn = mod.create_function(
            "neg_mul64_oob", Type::void_type(), {Type::ptr(), Type::i32(), Type::i32()});
        KernelBuilder kb(mod, fn);
        Builder& b = kb.builder();
        BasicBlock* entry = b.append_block("entry");
        BasicBlock* hdr = b.append_block("hdr");
        BasicBlock* body = b.append_block("body");
        BasicBlock* done = b.append_block("done");
        b.position_at_end(entry);
        Value* p_xy = b.add_block_param(entry, Type::ptr());
        Value* p_H = b.add_block_param(entry, Type::i32());
        Value* p_W = b.add_block_param(entry, Type::i32());
        Value* gid = b.build_add(b.build_mul(kb.ctaid_x(), kb.ntid_x()), kb.tid_x());
        Value* hw = b.build_mul(p_H, p_W);
        Value* hw64 = b.build_zext_i64(hw);
        kb.if_then(b.build_ult(gid, hw), [&] {
            Value* p0 = b.build_zext_i64(gid);
            b.build_br(hdr, {kb.const_i32(0)});
            b.position_at_end(hdr);
            Value* phi_nn = b.add_block_param(hdr, Type::i32());
            b.build_br_if(b.build_slt(phi_nn, kb.const_i32(25)), body, {}, done, {});
            b.position_at_end(body);
            Value* nn64 = b.build_zext_i64(phi_nn);
            Value* off = b.build_add(b.build_mul(b.build_add(nn64, b.build_iconst_i64(26)), hw64), p0);
            kb.store_f32_indexed(p_xy, off, kb.const_f32(1.0f), 4, 0);
            b.build_br(hdr, {b.build_add(phi_nn, kb.const_i32(1))});
            b.position_at_end(done);
        });
        b.build_ret_void();
        fn->rebuild_cfg_predecessors();

        GpuProverOptions opts;
        opts.local_size_x = 64;
        opts.loop_unroll_bound = 2;
        opts.buffers = {GpuBufferSpec{0, 0, 1, 4, 16, 2, -1, 50}};
        opts.param_constraints = {{1, UINT32_MAX, 1, 0}, {2, UINT32_MAX, 1, 0}};
        CHECK(!verify_gpu_memory_safety(*fn, opts).is_safe());
        CHECK(!verify_spirv_memory_safety(lower_spirv(*fn, 64), opts).is_safe());
    }

    // 4. Signed clamp off-by-one: clamp(gid, 0, W) instead of W - 1 -> OOB when gid >= W
    {
        Module mod("neg_clamp_hi");
        Function* fn = mod.create_function(
            "neg_clamp_hi", Type::void_type(), {Type::ptr(), Type::i32(), Type::i32()});
        KernelBuilder kb(mod, fn);
        Builder& b = kb.builder();
        BasicBlock* entry = b.append_block("entry");
        b.position_at_end(entry);
        Value* buf = b.add_block_param(entry, Type::ptr());
        Value* w = b.add_block_param(entry, Type::i32());
        Value* h = b.add_block_param(entry, Type::i32());
        Value* gid = b.build_add(b.build_mul(kb.ctaid_x(), kb.ntid_x()), kb.tid_x());
        kb.if_then(b.build_slt(gid, b.build_mul(w, h)), [&] {
            Value* sx = build_clamp_i32(b, gid, kb.const_i32(0), w);
            kb.store_f32_indexed(buf, b.build_add(b.build_mul(b.build_sub(h, kb.const_i32(1)), w), sx),
                                 kb.const_f32(1.0f), 4, 0);
        });
        b.build_ret_void();
        fn->rebuild_cfg_predecessors();

        GpuProverOptions opts;
        opts.local_size_x = 64;
        opts.buffers = {GpuBufferSpec{0, 0, 1, 4, 4, 2, -1, 1}};
        opts.param_constraints = {{1, UINT32_MAX, 1, 0}, {2, UINT32_MAX, 1, 0}};
        CHECK(verify_gpu_memory_safety(*fn, opts).is_counterexample());
        CHECK(verify_spirv_memory_safety(lower_spirv(*fn, 64), opts).is_counterexample());
    }
}

TEST_CASE("gpu_kernel_contract_validation") {
    GpuKernelContract c;
    c.local_size_x = 64;
    c.buffers = {
        GpuBufferSpec{0, 0, 2, 4, 16, 3, -1, 1},      // img: W * H * 4, align 16
        GpuBufferSpec{1, 0, 4, 4, 4, -1, -1, 2, 1},   // weights: (2 * radius + 1) * 4
    };
    c.param_constraints = {
        {2, UINT32_MAX, 1, 0},
        {3, UINT32_MAX, 1, 0},
        {4, UINT32_MAX, 0, 8},
    };

    const GpuProverOptions popts = c.to_prover_options(3, 4000);
    CHECK(popts.local_size_x == 64);
    CHECK(popts.loop_unroll_bound == 3);
    CHECK(popts.buffers.size() == 2);
    CHECK(popts.buffers[1].elem_offset == 1);
    CHECK(popts.param_constraints.size() == 3);

    std::string err;
    const GpuDispatchArg valid_args[] = {
        GpuDispatchArg::buffer(16u * 8u * 4u, 0x1000),
        GpuDispatchArg::buffer(5u * 4u, 0x2004),
        GpuDispatchArg::scalar(16),
        GpuDispatchArg::scalar(8),
        GpuDispatchArg::scalar(2),
    };
    CHECK(validate_gpu_dispatch_contract(c, valid_args, &err));

    // Undersized weights buffer for elem_offset = 1
    const GpuDispatchArg small_weights[] = {
        GpuDispatchArg::buffer(16u * 8u * 4u, 0x1000),
        GpuDispatchArg::buffer(4u * 4u, 0x2004),
        GpuDispatchArg::scalar(16),
        GpuDispatchArg::scalar(8),
        GpuDispatchArg::scalar(2),
    };
    CHECK(!validate_gpu_dispatch_contract(c, small_weights, &err));

    // Misaligned 16-byte buffer address
    const GpuDispatchArg misalign_args[] = {
        GpuDispatchArg::buffer(16u * 8u * 4u, 0x1004),
        GpuDispatchArg::buffer(5u * 4u, 0x2004),
        GpuDispatchArg::scalar(16),
        GpuDispatchArg::scalar(8),
        GpuDispatchArg::scalar(2),
    };
    CHECK(!validate_gpu_dispatch_contract(c, misalign_args, &err));

    // Violated param max_val
    const GpuDispatchArg bad_radius[] = {
        GpuDispatchArg::buffer(16u * 8u * 4u, 0x1000),
        GpuDispatchArg::buffer(21u * 4u, 0x2004),
        GpuDispatchArg::scalar(16),
        GpuDispatchArg::scalar(8),
        GpuDispatchArg::scalar(10),
    };
    CHECK(!validate_gpu_dispatch_contract(c, bad_radius, &err));

    // Overflow / 30-bit cap rejection
    const GpuDispatchArg huge_dim[] = {
        GpuDispatchArg::buffer(UINT64_MAX, 0x1000),
        GpuDispatchArg::buffer(5u * 4u, 0x2004),
        GpuDispatchArg::scalar(1ULL << 20),
        GpuDispatchArg::scalar(1ULL << 20),
        GpuDispatchArg::scalar(2),
    };
    CHECK(!validate_gpu_dispatch_contract(c, huge_dim, &err));
}

TEST_CASE("GpuProver: barrier uniformity proves 12288-col strided loop and rejects divergent interior barrier") {
    // 1. Wide 12288-col strided barrier-free loop (48 trips > max_const_visits=16)
    //    followed by a uniform workgroup barrier (mirrors RowNorm 16x12288 scalar).
    {
        Module mod("wide_strided_bar_mod");
        Function* fn = mod.create_function("wide_strided_bar", Type::void_type(), {Type::ptr()});
        KernelBuilder kb(mod, fn);
        auto& b = kb.builder();
        BasicBlock* entry = b.append_block("entry");
        Value* x = b.add_block_param(entry, Type::ptr());
        kb.position_at_end(entry);
        Value* tid = kb.tid_x();
        Value* sum = kb.for_range_reduce(
            tid, b.build_iconst_i32(12288), b.build_iconst_i32(256), b.build_fconst_f32(0.0f),
            [&](Value* col, Value* acc) {
                Value* off = b.build_shl(b.build_zext_i64(col), b.build_iconst_i64(2));
                Value* xi = b.build_load(Type::f32(), b.build_add(x, off), 0);
                return b.build_add(acc, xi);
            });
        kb.sync();
        Value* out_off = b.build_shl(b.build_zext_i64(tid), b.build_iconst_i64(2));
        b.build_store(Type::f32(), b.build_add(x, out_off), 0, sum);
        b.build_ret_void();
        fn->rebuild_cfg_predecessors();

        GpuProverOptions opts;
        opts.local_size_x = 256;
        opts.grid_size_x = 16;
        opts.loop_unroll_bound = 2;
        opts.max_sat_conflicts = 4000;
        opts.enable_inductive_loops = true;

        const auto mir_res = verify_gpu_barrier_uniformity(*fn, opts);
        CHECK_EQ(mir_res.status, EquivStatus::ProvenEquivalent);
        CHECK(mir_res.barriers_proven >= 1u);

        const spirv::Module spv = lower_spirv(*fn, 256);
        const auto spv_res = verify_spirv_barrier_uniformity(spv, opts);
        CHECK_EQ(spv_res.status, EquivStatus::ProvenEquivalent);
        CHECK(spv_res.barriers_proven >= 1u);
    }

    // 2. Divergent interior-barrier loop (threads execute different trip counts
    //    around a workgroup barrier): MUST NOT be cut unsoundly as ProvenEquivalent.
    {
        Module mod("div_interior_bar_mod");
        Function* fn = mod.create_function("div_interior_bar", Type::void_type(), {Type::ptr()});
        KernelBuilder kb(mod, fn);
        auto& b = kb.builder();
        BasicBlock* entry = b.append_block("entry");
        (void)b.add_block_param(entry, Type::ptr());
        kb.position_at_end(entry);
        Value* tid = kb.tid_x();
        kb.for_range(b.build_iconst_i32(0), tid, b.build_iconst_i32(1), [&](Value*) {
            kb.sync();
        });
        b.build_ret_void();
        fn->rebuild_cfg_predecessors();

        GpuProverOptions opts;
        opts.local_size_x = 32;
        opts.grid_size_x = 1;
        opts.loop_unroll_bound = 2;
        opts.max_sat_conflicts = 4000;
        opts.enable_inductive_loops = true;

        const auto mir_res = verify_gpu_barrier_uniformity(*fn, opts);
        CHECK(mir_res.status == EquivStatus::Counterexample);

        const spirv::Module spv = lower_spirv(*fn, 32);
        const auto spv_res = verify_spirv_barrier_uniformity(spv, opts);
        CHECK(spv_res.status == EquivStatus::Counterexample);
    }
}

#ifdef BRASS_STANDALONE_TEST
BRASS_TEST_MAIN()
#endif
