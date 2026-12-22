#include "test_framework.hpp"

#include <brass/interpreter/interpreter.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/module.hpp>
#include <brass/verify/gpu_sandbox_instrument.hpp>

#include <cstdint>
#include <vector>

using namespace brass;

namespace {

Function* build_safe_saxpy_kernel(Module& mod, const char* name) {
    // params: (ptr out, ptr in, i32 n)
    Function* fn = mod.create_function(name, Type::void_type(), {Type::ptr(), Type::ptr(), Type::i32()});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* work = b.append_block("work");
    BasicBlock* done = b.append_block("done");

    b.position_at_end(entry);
    Value* out = b.add_block_param(entry, Type::ptr());
    Value* in = b.add_block_param(entry, Type::ptr());
    Value* n = b.add_block_param(entry, Type::i32());
    Value* gid = b.build_call("gpu_global_tid_x", Type::i32());
    Value* ok = b.build_and(b.build_sge(gid, b.build_iconst_i32(0)), b.build_slt(gid, n));
    b.build_br_if(ok, work, {}, done, {});

    b.position_at_end(work);
    Value* x = b.build_load_indexed(Type::f32(), in, gid, 4);
    Value* y = b.build_fadd(b.build_mul(x, b.build_fconst_f32(2.0f)), b.build_fconst_f32(1.0f));
    b.build_store_indexed(Type::f32(), out, gid, 4, y);
    b.build_br(done);

    b.position_at_end(done);
    b.build_ret_void();
    fn->rebuild_cfg_predecessors();
    return fn;
}

} // namespace

TEST_CASE("GpuSandboxHarden - Pure SMT Zero-Overhead Fast Path + PTX/MSL Parity") {
    Module mod("safe_gpu");
    Function* fn = build_safe_saxpy_kernel(mod, "safe_saxpy");

    GpuHardenOptions hopts;
    hopts.sandbox_opts.verify_spirv = true;
    hopts.sandbox_opts.run_smt_prover = true;
    hopts.sandbox_opts.verify_ptx_compile = true;
    hopts.sandbox_opts.verify_ptx_equiv = true;
    hopts.sandbox_opts.verify_msl_compile = true;
    hopts.sandbox_opts.prover_opts.local_size_x = 16;
    hopts.sandbox_opts.prover_opts.grid_size_x = 4;

    GpuBufferSpec b0{};
    b0.param_index = 0;
    b0.length_param_index = 2;
    b0.elem_bytes = 4;
    GpuBufferSpec b1{};
    b1.param_index = 1;
    b1.length_param_index = 2;
    b1.elem_bytes = 4;
    hopts.sandbox_opts.prover_opts.buffers = {b0, b1};

    const GpuHardenResult hr = harden_and_verify_gpu_sandbox(*fn, hopts);
    CHECK(hr.passed());
    CHECK(hr.initial_sandbox.ptx_compiled);
    CHECK(hr.initial_sandbox.ptx_equiv_ok);
    CHECK(hr.initial_sandbox.msl_compiled);
#if BRASS_WITH_SPIRV
    CHECK(hr.tier == HardeningTier::PureSmtZeroOverhead);
#endif
    CHECK(hr.clamp.clamped_global_loads == 0);
    CHECK(hr.clamp.clamped_global_stores == 0);
    CHECK(hr.fuel.loops_fuel_instrumented == 0);
}

TEST_CASE("GpuSandboxHarden - Indirect Gather/Scatter Clamping + Runtime OOB Check") {
    Module mod("indirect_gpu");
    // params: (ptr out, ptr in, ptr idx_buf, i32 n)
    Function* fn = mod.create_function("gather_scatter", Type::void_type(),
                                       {Type::ptr(), Type::ptr(), Type::ptr(), Type::i32()});
    {
        Builder b(mod);
        b.set_function(fn);
        BasicBlock* entry = b.append_block("entry");
        BasicBlock* work = b.append_block("work");
        BasicBlock* done = b.append_block("done");

        b.position_at_end(entry);
        Value* out = b.add_block_param(entry, Type::ptr());
        Value* in = b.add_block_param(entry, Type::ptr());
        Value* idx_buf = b.add_block_param(entry, Type::ptr());
        Value* n = b.add_block_param(entry, Type::i32());
        Value* tid = b.build_call("gpu_global_tid_x", Type::i32());
        Value* ok = b.build_and(b.build_sge(tid, b.build_iconst_i32(0)), b.build_slt(tid, n));
        b.build_br_if(ok, work, {}, done, {});

        b.position_at_end(work);
        Value* target_i = b.build_load_indexed(Type::i32(), idx_buf, tid, 4);
        // Indirect load & indirect store with data-dependent `target_i`
        Value* val = b.build_load_indexed(Type::i32(), in, target_i, 4);
        Value* val_plus_1 = b.build_add(val, b.build_iconst_i32(1));
        b.build_store_indexed(Type::i32(), out, target_i, 4, val_plus_1);
        b.build_br(done);

        b.position_at_end(done);
        b.build_ret_void();
    }
    fn->rebuild_cfg_predecessors();

    GpuHardenOptions hopts;
    hopts.sandbox_opts.verify_spirv = true;
    hopts.sandbox_opts.run_smt_prover = true;
    hopts.sandbox_opts.prover_opts.local_size_x = 8;
    hopts.sandbox_opts.prover_opts.grid_size_x = 1;

    GpuBufferSpec bout{0, 0, 3, 4};
    GpuBufferSpec bin{1, 0, 3, 4};
    GpuBufferSpec bidx{2, 0, 3, 4};
    hopts.sandbox_opts.prover_opts.buffers = {bout, bin, bidx};

    const GpuHardenResult hr = harden_and_verify_gpu_sandbox(*fn, hopts);
    CHECK(hr.passed());
    CHECK(hr.tier == HardeningTier::HybridSmtClamped);
    CHECK(hr.clamp.skipped_proven_accesses == 1);
    CHECK(hr.clamp.clamped_global_loads == 1);
    CHECK(hr.clamp.clamped_global_stores == 1);
    CHECK(hr.final_sandbox.portability_ok);
#if BRASS_WITH_SPIRV
    CHECK(hr.final_sandbox.spirv_compiled);
    CHECK(hr.final_sandbox.spirv_parsed);
#endif

    // Execute the hardened MIR on host buffers via Interpreter with malicious indices
    // Alloc buffers with canary guard sentinels before/after the declared length (4 elems)
    std::vector<int32_t> out_backing(8, -777);
    std::vector<int32_t> in_backing(8, 999);
    // Active 4 elements start at index +2
    int32_t* out_ptr = out_backing.data() + 2;
    int32_t* in_ptr = in_backing.data() + 2;
    for (int32_t i = 0; i < 4; ++i) {
        out_ptr[i] = 0;
        in_ptr[i] = (i + 1) * 10; // {10, 20, 30, 40}
    }
    // Thread indices: 0 -> idx 2 (in-bounds: 30+1=31), 1 -> idx 10 (OOB store!),
    //                 2 -> idx -1 (OOB!), 3 -> idx 4 (OOB!)
    int32_t idx_data[4] = {2, 10, -1, 4};

    for (int32_t tid_v = 0; tid_v < 4; ++tid_v) {
        Interpreter interp;
        interp.set_module(&mod);
        interp.register_external_function("gpu_global_tid_x",
            [tid_v](Interpreter&, const std::vector<RuntimeValue>&) {
                return RuntimeValue::from_i32(tid_v);
            });
        interp.run(*fn, {
            RuntimeValue::from_ptr(out_ptr),
            RuntimeValue::from_ptr(in_ptr),
            RuntimeValue::from_ptr(idx_data),
            RuntimeValue::from_i32(4)
        });
    }

    // Valid element updated
    CHECK(out_ptr[2] == 31);
    // Out-of-bounds canary sentinels completely untouched!
    CHECK(out_backing[0] == -777);
    CHECK(out_backing[1] == -777);
    CHECK(out_backing[6] == -777);
    CHECK(out_backing[7] == -777);
}

TEST_CASE("GpuSandboxHarden - Term Budget Exhausted Leaves Accesses Clamped") {
    // The saxpy kernel is proven at tier 1 with the default budget; with too
    // few term nodes for any trace, nothing is proven and every access clamps.
    Module mod("budget_gpu");
    Function* fn = build_safe_saxpy_kernel(mod, "budget_saxpy");

    GpuHardenOptions hopts;
    hopts.sandbox_opts.verify_spirv = true;
    hopts.sandbox_opts.run_smt_prover = true;
    hopts.sandbox_opts.prover_opts.local_size_x = 16;
    hopts.sandbox_opts.prover_opts.grid_size_x = 4;
    hopts.sandbox_opts.prover_opts.max_term_nodes = 8;
    GpuBufferSpec b0{};
    b0.param_index = 0;
    b0.length_param_index = 2;
    b0.elem_bytes = 4;
    GpuBufferSpec b1{};
    b1.param_index = 1;
    b1.length_param_index = 2;
    b1.elem_bytes = 4;
    hopts.sandbox_opts.prover_opts.buffers = {b0, b1};

    const GpuMemorySafetyResult mir = verify_gpu_memory_safety(*fn, hopts.sandbox_opts.prover_opts);
    CHECK(!mir.is_safe());
    CHECK(mir.diagnostic.find("term-node budget") != std::string::npos);

    const GpuHardenResult hr = harden_and_verify_gpu_sandbox(*fn, hopts);
    CHECK(hr.passed());
#if BRASS_WITH_SPIRV
    CHECK(!hr.initial_sandbox.global_bounds_proven);
    CHECK(hr.tier == HardeningTier::HybridSmtClamped);
    CHECK(hr.clamp.skipped_proven_accesses == 0);
    CHECK(hr.clamp.clamped_global_loads == 1);
    CHECK(hr.clamp.clamped_global_stores == 1);
#endif
}

namespace {

// params: (S ptr, S_len i64, OUT ptr, OUT_len i64, n i32, grid_w i32).
// if (tid <u grid_w) { acc = 0; for (k = 0; k < n; ++k) acc += S[guard(tid + k)]; OUT[tid] = acc; }
// where guard(x) = select(x <u S_len, x, fallback): a loop with no bound on
// its trips, so the SMT proof is cut short and proves nothing in it.
// The variants break one guard each.
enum class GuardVariant {
    Bounds,
    FalseEdge,    // the loop runs where tid >=u grid_w
    WrongParam,   // tid <u n, which says nothing of OUT
    Bypassed,     // in_grid has a second way in that skips the grid guard
    LoadScale2,   // S is read at index * 2, not its element size
};

Function* build_guarded_loop_kernel(Module& mod, int64_t fallback, GuardVariant variant = GuardVariant::Bounds) {
    Function* fn = mod.create_function("guarded_loop", Type::void_type(),
                                       {Type::ptr(), Type::i64(), Type::ptr(), Type::i64(), Type::i32(), Type::i32()});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* in_grid = b.append_block("in_grid");
    BasicBlock* head = b.append_block("head");
    BasicBlock* body = b.append_block("body");
    BasicBlock* exit = b.append_block("exit");
    BasicBlock* done = b.append_block("done");
    BasicBlock* other = variant == GuardVariant::Bypassed ? b.append_block("other") : nullptr;

    b.position_at_end(entry);
    Value* s = b.add_block_param(entry, Type::ptr());
    Value* s_len = b.add_block_param(entry, Type::i64());
    Value* out = b.add_block_param(entry, Type::ptr());
    b.add_block_param(entry, Type::i64());
    Value* n = b.add_block_param(entry, Type::i32());
    Value* grid_w = b.add_block_param(entry, Type::i32());
    Value* tid = b.build_call("gpu_global_tid_x", Type::i32());
    Value* in_range = b.build_ult(tid, variant == GuardVariant::WrongParam ? n : grid_w);
    if (variant == GuardVariant::FalseEdge) {
        b.build_br_if(in_range, done, {}, in_grid, {});
    } else if (variant == GuardVariant::Bypassed) {
        b.build_br_if(in_range, in_grid, {}, other, {});
        b.position_at_end(other);
        b.build_br(in_grid);
    } else {
        b.build_br_if(in_range, in_grid, {}, done, {});
    }

    b.position_at_end(in_grid);
    b.build_br(head, {b.build_iconst_i32(0), b.build_fconst_f32(0.0f)});

    b.position_at_end(head);
    Value* k = b.add_block_param(head, Type::i32());
    Value* acc = b.add_block_param(head, Type::f32());
    b.build_br_if(b.build_slt(k, n), body, {}, exit, {});

    b.position_at_end(body);
    Value* x = b.build_sext_i64(b.build_add(tid, k));
    Value* idx = b.build_select(b.build_ult(x, s_len), x, b.build_iconst_i64(fallback));
    Value* v = b.build_load_indexed(Type::f32(), s, idx, variant == GuardVariant::LoadScale2 ? 2 : 4);
    b.build_br(head, {b.build_add(k, b.build_iconst_i32(1)), b.build_fadd(acc, v)});

    b.position_at_end(exit);
    b.build_store_indexed(Type::f32(), out, b.build_sext_i64(tid), 4, acc);
    b.build_br(done);

    b.position_at_end(done);
    b.build_ret_void();
    fn->rebuild_cfg_predecessors();
    return fn;
}

GpuHardenOptions guarded_loop_options(bool grid_covers_out) {
    GpuHardenOptions hopts;
    hopts.sandbox_opts.verify_spirv = true;
    hopts.sandbox_opts.run_smt_prover = true;
    hopts.sandbox_opts.prover_opts.local_size_x = 8;
    hopts.sandbox_opts.prover_opts.grid_size_x = 1;
    GpuBufferSpec bs{};
    bs.param_index = 0;
    bs.length_param_index = 1;
    bs.elem_bytes = 4;
    GpuBufferSpec bo{};
    bo.param_index = 2;
    bo.length_param_index = 3;
    bo.elem_bytes = 4;
    hopts.sandbox_opts.prover_opts.buffers = {bs, bo};
    GpuParamConstraint s_min{};
    s_min.param_index = 1;
    s_min.min_val = 1;
    GpuParamConstraint o_min{};
    o_min.param_index = 3;
    o_min.min_val = 1;
    hopts.sandbox_opts.prover_opts.param_constraints = {s_min, o_min};
    if (grid_covers_out) {
        GpuParamConstraint cover{};
        cover.param_index = 5;
        cover.rhs_param_index = 3;
        cover.min_val = 1;
        cover.max_val = 0x3FFFFFFFu;
        hopts.sandbox_opts.prover_opts.param_constraints.push_back(cover);
    }
    return hopts;
}

} // namespace

TEST_CASE("GpuSandboxHarden - An Index Its Own Guard Bounds Is Not Clamped In A Loop") {
    // Without induction over the loop the SMT proof stops at its unroll bound
    // and proves neither access; both are bounded by their guards all the same.
    Module mod("guarded_loop_gpu");
    Function* fn = build_guarded_loop_kernel(mod, 0);
    GpuProverOptions popts = guarded_loop_options(true).sandbox_opts.prover_opts;
    popts.enable_inductive_loops = false;
    CHECK(!verify_gpu_memory_safety(*fn, popts).is_safe());
    const GpuClampResult cr = instrument_unproven_gpu_accesses(*fn, popts);
    CHECK(cr.ok);
    CHECK(cr.skipped_proven_accesses == 2);
    CHECK(cr.clamped_global_loads == 0);
    CHECK(cr.clamped_global_stores == 0);
}

TEST_CASE("GpuSandboxHarden - A Guard That Does Not Bound The Index Leaves It Clamped") {
    // A fallback of 1 may be past a one-element S; without the contract's
    // grid_w <= OUT_len the grid guard says nothing of OUT.
    Module mod("unguarded_loop_gpu");
    Function* fn = build_guarded_loop_kernel(mod, 1);
    GpuProverOptions popts = guarded_loop_options(false).sandbox_opts.prover_opts;
    popts.enable_inductive_loops = false;
    const GpuClampResult cr = instrument_unproven_gpu_accesses(*fn, popts);
    CHECK(cr.ok);
    CHECK(cr.skipped_proven_accesses == 0);
    CHECK(cr.clamped_global_loads == 1);
    CHECK(cr.clamped_global_stores == 1);
}

TEST_CASE("GpuSandboxHarden - A Grid Guard That Does Not Hold At The Store Leaves It Clamped") {
    // The false edge, a guard on the wrong parameter, and a block with a way
    // in around the guard: OUT[tid] is clamped, the guarded S read is not.
    for (const GuardVariant variant : {GuardVariant::FalseEdge, GuardVariant::WrongParam, GuardVariant::Bypassed}) {
        Module mod("broken_grid_guard_gpu");
        Function* fn = build_guarded_loop_kernel(mod, 0, variant);
        GpuProverOptions popts = guarded_loop_options(true).sandbox_opts.prover_opts;
        popts.enable_inductive_loops = false;
        const GpuClampResult cr = instrument_unproven_gpu_accesses(*fn, popts);
        CHECK(cr.ok);
        CHECK(cr.clamped_global_stores == 1);
        CHECK(cr.clamped_global_loads == 0);
    }
}

TEST_CASE("GpuSandboxHarden - A Guarded Index At Another Scale Than Its Element Is Clamped") {
    Module mod("scaled_guard_gpu");
    Function* fn = build_guarded_loop_kernel(mod, 0, GuardVariant::LoadScale2);
    GpuProverOptions popts = guarded_loop_options(true).sandbox_opts.prover_opts;
    popts.enable_inductive_loops = false;
    const GpuClampResult cr = instrument_unproven_gpu_accesses(*fn, popts);
    CHECK(cr.ok);
    CHECK(cr.clamped_global_loads == 1);
    CHECK(cr.clamped_global_stores == 0);
}

TEST_CASE("GpuSandboxHarden - Data-Dependent Shared Memory Indices Are Clamped") {
    // shared s: [i32; 8]. j = idx[tid]; s[j] = 1; atomic_add(&s[j], 2); out[tid] = s[j].
    // j comes from memory, so no access to `s` is provable: each is guarded
    // against the array's length and the kernel passes the sandbox instead of
    // being rejected for a dynamic shared index.
    Module mod("shared_gpu");
    Function* fn = mod.create_function("shared_scatter", Type::void_type(),
                                       {Type::ptr(), Type::ptr(), Type::i32()});
    {
        Builder b(mod);
        b.set_function(fn);
        BasicBlock* entry = b.append_block("entry");
        BasicBlock* work = b.append_block("work");
        BasicBlock* done = b.append_block("done");

        b.position_at_end(entry);
        Value* out = b.add_block_param(entry, Type::ptr());
        Value* idx_buf = b.add_block_param(entry, Type::ptr());
        Value* n = b.add_block_param(entry, Type::i32());
        Value* smem = b.build_call("ptx_shared_alloc_i32", Type::ptr(), {b.build_iconst_i32(8)});
        Value* tid = b.build_call("gpu_global_tid_x", Type::i32());
        Value* ok = b.build_and(b.build_sge(tid, b.build_iconst_i32(0)), b.build_slt(tid, n));
        b.build_br_if(ok, work, {}, done, {});

        b.position_at_end(work);
        Value* j = b.build_load_indexed(Type::i32(), idx_buf, tid, 4);
        b.build_call("ptx_shared_store_i32_indexed", Type::void_type(), {smem, j, b.build_iconst_i32(1)});
        Value* addr = b.build_add(smem, b.build_mul(b.build_sext_i64(j), b.build_iconst_i64(4)));
        b.build_call("ptx_atom_shared_add_u32", Type::i32(), {addr, b.build_iconst_i32(2)});
        Value* v = b.build_call("ptx_shared_load_i32_indexed", Type::i32(), {smem, j});
        b.build_store_indexed(Type::i32(), out, tid, 4, v);
        b.build_br(done);

        b.position_at_end(done);
        b.build_ret_void();
    }
    fn->rebuild_cfg_predecessors();

    GpuHardenOptions hopts;
    hopts.sandbox_opts.verify_spirv = true;
    hopts.sandbox_opts.run_smt_prover = true;
    hopts.sandbox_opts.prover_opts.local_size_x = 8;
    hopts.sandbox_opts.prover_opts.grid_size_x = 1;
    GpuBufferSpec bout{0, 0, 2, 4};
    GpuBufferSpec bidx{1, 0, 2, 4};
    hopts.sandbox_opts.prover_opts.buffers = {bout, bidx};

    const GpuHardenResult hr = harden_and_verify_gpu_sandbox(*fn, hopts);
    CHECK(hr.passed());
    CHECK(hr.clamp.ok);
    CHECK(hr.clamp.clamped_shared_stores == 1);
    CHECK(hr.clamp.clamped_shared_loads == 2);
#if BRASS_WITH_SPIRV
    CHECK(hr.tier == HardeningTier::HybridSmtClamped);
    CHECK(hr.final_sandbox.spirv_compiled);
#endif
}

TEST_CASE("GpuSandboxHarden - A Shared Index Guard Counts Only At Its Own Width") {
    // atomic_add(&s[j], 2) on shared s: [i32; 8], behind `j * 4 <= 28`. In 64
    // bits that bounds j; in 32 the product wraps (j = 0x40000000 passes), and
    // the access must not be taken as in bounds.
    for (const bool wide : {true, false}) {
        Module mod("shared_guard");
        Function* fn = mod.create_function("guarded", Type::void_type(), {Type::ptr()});
        Builder b(mod);
        b.set_function(fn);
        BasicBlock* entry = b.append_block("entry");
        BasicBlock* work = b.append_block("work");
        BasicBlock* done = b.append_block("done");
        b.position_at_end(entry);
        Value* idx_buf = b.add_block_param(entry, Type::ptr());
        Value* smem = b.build_call("ptx_shared_alloc_i32", Type::ptr(), {b.build_iconst_i32(8)});
        Value* j = b.build_load_indexed(Type::i32(), idx_buf, b.build_call("gpu_global_tid_x", Type::i32()), 4);
        Value* off = b.build_mul(b.build_sext_i64(j), b.build_iconst_i64(4));
        Value* ok = wide ? b.build_ule(off, b.build_iconst_i64(28))
                         : b.build_ule(b.build_mul(j, b.build_iconst_i32(4)), b.build_iconst_i32(28));
        b.build_br_if(ok, work, {}, done, {});
        b.position_at_end(work);
        b.build_call("ptx_atom_shared_add_u32", Type::i32(), {b.build_add(smem, off), b.build_iconst_i32(2)});
        b.build_br(done);
        b.position_at_end(done);
        b.build_ret_void();
        fn->rebuild_cfg_predecessors();

#if BRASS_WITH_SPIRV
        GpuSandboxOptions sopts;
        sopts.verify_spirv = true;
        sopts.run_smt_prover = false;
        CHECK(verify_gpu_kernel_sandbox(*fn, sopts).passed() == wide);
#endif
    }
}

TEST_CASE("GpuSandboxHarden - Untraceable SPIR-V Leaves Global Accesses Unproven") {
    // atan2 lowers to GLSL.std.450 Atan2, which the SPIR-V tracer does not
    // model, so the SMT run cannot check the data-dependent global accesses.
    // They must be clamped, not taken as proven.
    Module mod("untraceable_gpu");
    Function* fn = mod.create_function("gather_atan2", Type::void_type(),
                                       {Type::ptr(), Type::ptr(), Type::ptr(), Type::i32()});
    {
        Builder b(mod);
        b.set_function(fn);
        BasicBlock* entry = b.append_block("entry");
        BasicBlock* work = b.append_block("work");
        BasicBlock* done = b.append_block("done");

        b.position_at_end(entry);
        Value* out = b.add_block_param(entry, Type::ptr());
        Value* in = b.add_block_param(entry, Type::ptr());
        Value* idx_buf = b.add_block_param(entry, Type::ptr());
        Value* n = b.add_block_param(entry, Type::i32());
        Value* tid = b.build_call("gpu_global_tid_x", Type::i32());
        Value* ok = b.build_and(b.build_sge(tid, b.build_iconst_i32(0)), b.build_slt(tid, n));
        b.build_br_if(ok, work, {}, done, {});

        b.position_at_end(work);
        Value* target_i = b.build_load_indexed(Type::i32(), idx_buf, tid, 4);
        Value* x = b.build_load_indexed(Type::f32(), in, target_i, 4);
        Value* y = b.build_call("atan2f", Type::f32(), {x, b.build_fconst_f32(1.0f)});
        b.build_store_indexed(Type::f32(), out, target_i, 4, y);
        b.build_br(done);

        b.position_at_end(done);
        b.build_ret_void();
    }
    fn->rebuild_cfg_predecessors();

    GpuHardenOptions hopts;
    hopts.sandbox_opts.verify_spirv = true;
    hopts.sandbox_opts.run_smt_prover = true;
    hopts.sandbox_opts.prover_opts.local_size_x = 8;
    hopts.sandbox_opts.prover_opts.grid_size_x = 1;
    GpuBufferSpec bout{0, 0, 3, 4};
    GpuBufferSpec bin{1, 0, 3, 4};
    GpuBufferSpec bidx{2, 0, 3, 4};
    hopts.sandbox_opts.prover_opts.buffers = {bout, bin, bidx};

    const GpuHardenResult hr = harden_and_verify_gpu_sandbox(*fn, hopts);
    CHECK(hr.passed());
#if BRASS_WITH_SPIRV
    CHECK(!hr.initial_sandbox.global_bounds_proven);
    CHECK(hr.tier == HardeningTier::HybridSmtClamped);
    CHECK(hr.clamp.clamped_global_loads == 1);
    CHECK(hr.clamp.clamped_global_stores == 1);
#endif
}

TEST_CASE("GpuSandboxHarden - Loop Fuel Bounds Unbounded Loop + Terminates") {
    Module mod("fuel_gpu");
    // Kernel with an unbounded loop (`while (true) { acc++; }`) that stores result to out[0]
    Function* fn = mod.create_function("unbounded_loop", Type::void_type(), {Type::ptr()});
    {
        Builder b(mod);
        b.set_function(fn);
        BasicBlock* entry = b.append_block("entry");
        BasicBlock* loop = b.append_block("loop");
        BasicBlock* exit = b.append_block("exit");

        b.position_at_end(entry);
        Value* out = b.add_block_param(entry, Type::ptr());
        b.build_br(loop, {b.build_iconst_i32(0)});

        b.position_at_end(loop);
        Value* cnt = b.add_block_param(loop, Type::i32());
        Value* always_true = b.build_iconst_i32(1);
        Value* next_cnt = b.build_add(cnt, b.build_iconst_i32(1));
        b.build_store_indexed(Type::i32(), out, b.build_iconst_i32(0), 4, next_cnt);
        b.build_br_if(always_true, loop, {next_cnt}, exit, {});

        b.position_at_end(exit);
        b.build_ret_void();
    }
    fn->rebuild_cfg_predecessors();

    GpuHardenOptions hopts;
    hopts.fuel_opts.max_loop_iterations = 25;
    GpuBufferSpec b0{0, 16, -1, 4};
    hopts.sandbox_opts.prover_opts.buffers = {b0};

    const GpuHardenResult hr = harden_and_verify_gpu_sandbox(*fn, hopts);
    CHECK(hr.passed());
    CHECK(hr.fuel.loops_fuel_instrumented == 1);
#if BRASS_WITH_SPIRV
    CHECK(hr.final_sandbox.spirv_compiled);
    CHECK(hr.final_sandbox.spirv_parsed);
#endif

    int32_t out_val = 0;
    Interpreter interp;
    interp.set_module(&mod);
    interp.run(*fn, {RuntimeValue::from_ptr(&out_val)});
    CHECK(out_val == 25);
}

TEST_CASE("GpuSandboxHarden - Loop Fuel When The Header Does Not Exit And A Loop Value Outlives It") {
    // header: x = cnt + 1; br body. body: out[0] = x; br_if true, header(x), exit.
    // exit: out[1] = x. The header does not control the exit, and x, defined
    // in the loop, is used after it, so a fuel check at the header cannot
    // branch to `exit`: out of fuel the thread returns.
    Module mod("fuel_escape_gpu");
    Function* fn = mod.create_function("escaping_loop", Type::void_type(), {Type::ptr()});
    {
        Builder b(mod);
        b.set_function(fn);
        BasicBlock* entry = b.append_block("entry");
        BasicBlock* header = b.append_block("header");
        BasicBlock* body = b.append_block("body");
        BasicBlock* exit = b.append_block("exit");

        b.position_at_end(entry);
        Value* out = b.add_block_param(entry, Type::ptr());
        b.build_br(header, {b.build_iconst_i32(0)});

        b.position_at_end(header);
        Value* cnt = b.add_block_param(header, Type::i32());
        Value* x = b.build_add(cnt, b.build_iconst_i32(1));
        b.build_br(body);

        b.position_at_end(body);
        b.build_store_indexed(Type::i32(), out, b.build_iconst_i32(0), 4, x);
        b.build_br_if(b.build_iconst_i32(1), header, {x}, exit, {});

        b.position_at_end(exit);
        b.build_store_indexed(Type::i32(), out, b.build_iconst_i32(1), 4, x);
        b.build_ret_void();
    }
    fn->rebuild_cfg_predecessors();

    GpuHardenOptions hopts;
    hopts.fuel_opts.max_loop_iterations = 25;
    GpuBufferSpec b0{0, 16, -1, 4};
    hopts.sandbox_opts.prover_opts.buffers = {b0};

    const GpuHardenResult hr = harden_and_verify_gpu_sandbox(*fn, hopts);
    CHECK(hr.passed());
    CHECK(hr.fuel.ok);
    CHECK(hr.fuel.loops_fuel_instrumented == 1);

    int32_t out_vals[2] = {0, -1};
    Interpreter interp;
    interp.set_module(&mod);
    interp.run(*fn, {RuntimeValue::from_ptr(out_vals)});
    CHECK(out_vals[0] == 25);
    CHECK(out_vals[1] == -1);
}

TEST_CASE("GpuSandboxHarden - Reject Untracked Pointer and Divergent Unbounded Barrier Loop") {
    // 1. Untracked derived pointer loaded from buffer `ptrs[0]`
    {
        Module mod("untracked_gpu");
        const uint32_t f_id = mod.debug_context().get_or_add_file("user_shader.bk");
        Function* fn = mod.create_function("bad_ptr", Type::void_type(), {Type::ptr()});
        {
            Builder b(mod);
            b.set_function(fn);
            BasicBlock* entry = b.append_block("entry");
            b.position_at_end(entry);
            Value* pbuf = b.add_block_param(entry, Type::ptr());
            b.set_current_loc(f_id, 19, 3);
            Value* leaked_ptr = b.build_load(Type::ptr(), pbuf);
            Value* v = b.build_load(Type::i32(), leaked_ptr);
            b.build_store(Type::i32(), pbuf, v);
            b.build_ret_void();
        }
        GpuHardenOptions hopts;
        hopts.sandbox_opts.verify_spirv = false;
        hopts.clamp_opts.debug_ctx = &mod.debug_context();
        GpuBufferSpec b0{0, 64, -1, 8};
        hopts.sandbox_opts.prover_opts.buffers = {b0};

        const GpuHardenResult hr = harden_and_verify_gpu_sandbox(*fn, hopts);
        CHECK(!hr.passed());
        CHECK(hr.tier == HardeningTier::Rejected);
        CHECK(hr.clamp.untracked_accesses >= 1);
        CHECK(hr.diagnostic.find("user_shader.bk:19") != std::string::npos);
    }

    // 2. Divergent unbounded barrier loop
    {
        Module mod("div_loop_gpu");
        Function* fn = mod.create_function("div_bar_loop", Type::void_type(), {Type::ptr(), Type::i32()});
        {
            Builder b(mod);
            b.set_function(fn);
            BasicBlock* entry = b.append_block("entry");
            BasicBlock* loop = b.append_block("loop");
            BasicBlock* exit = b.append_block("exit");

            b.position_at_end(entry);
            Value* out = b.add_block_param(entry, Type::ptr());
            Value* n = b.add_block_param(entry, Type::i32());
            Value* tid = b.build_call("gpu_tid_x", Type::i32());
            b.build_br_if(b.build_slt(tid, b.build_iconst_i32(4)), loop, {b.build_iconst_i32(0)}, exit, {});

            b.position_at_end(loop);
            Value* i = b.add_block_param(loop, Type::i32());
            b.build_call("gpu_sync", Type::void_type());
            Value* ni = b.build_add(i, b.build_iconst_i32(1));
            b.build_store_indexed(Type::i32(), out, tid, 4, ni);
            b.build_br_if(b.build_slt(ni, n), loop, {ni}, exit, {});

            b.position_at_end(exit);
            b.build_ret_void();
        }
        fn->rebuild_cfg_predecessors();

        GpuHardenOptions hopts;
        hopts.sandbox_opts.verify_spirv = false;
        GpuBufferSpec b0{0, 64, -1, 4};
        hopts.sandbox_opts.prover_opts.buffers = {b0};

        const GpuHardenResult hr = harden_and_verify_gpu_sandbox(*fn, hopts);
        CHECK(!hr.passed());
        CHECK(hr.tier == HardeningTier::Rejected);

        const GpuLoopFuelResult direct_fuel = instrument_gpu_loop_fuel(*fn);
        CHECK(!direct_fuel.ok);
        CHECK(!direct_fuel.violations.empty());
    }
}

#ifdef BRASS_STANDALONE_TEST
BRASS_TEST_MAIN()
#endif
