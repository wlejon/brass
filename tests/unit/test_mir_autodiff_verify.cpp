#include "test_framework.hpp"

#include <brass/mir/autodiff.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/module.hpp>
#include <brass/verify/autodiff_verify.hpp>

#include "../../src/verify/autodiff_verify_algebra.hpp"

using namespace brass;
using namespace brass::verify;

TEST_CASE("MIR AD Verify: symbolic adjoint duality and NaN-safety certificate on polynomial + branch") {
    Module mod("ad_verify_poly");
    Builder b(mod);

    // f(x, y) = (x > 0) ? (x * x * y + 3.0 * y) : (x * y - y * y)
    Function* fn = mod.create_function("piecewise_poly", Type::f64(), {Type::f64(), Type::f64()});
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    Value* x = b.add_block_param(entry, Type::f64());
    Value* y = b.add_block_param(entry, Type::f64());

    BasicBlock* pos_bb = b.append_block("pos");
    BasicBlock* neg_bb = b.append_block("neg");
    BasicBlock* merge = b.append_block("merge");
    Value* res = b.add_block_param(merge, Type::f64());

    b.position_at_end(entry);
    b.build_br_if(b.build_sgt(x, b.build_fconst_f64(0.0)), pos_bb, neg_bb);

    b.position_at_end(pos_bb);
    Value* p1 = b.build_add(b.build_mul(b.build_mul(x, x), y), b.build_mul(b.build_fconst_f64(3.0), y));
    b.build_br(merge, {p1});

    b.position_at_end(neg_bb);
    Value* p2 = b.build_sub(b.build_mul(x, y), b.build_mul(y, y));
    b.build_br(merge, {p2});

    b.position_at_end(merge);
    b.build_ret(res);
    fn->rebuild_cfg_predecessors();

    AdResult jvp = build_jvp(mod, *fn);
    AdResult vjp = build_vjp(mod, *fn);
    REQUIRE(jvp.ok);
    REQUIRE(vjp.ok);

    AdVerifyOptions opts;
    opts.export_smt2 = true;
    AdVerificationCertificate cert = verify_autodiff(*fn, jvp.diff_fn, vjp.diff_fn, {}, opts);
    CHECK(cert.duality == AdCheckStatus::Proven);
    CHECK(cert.nan_safe == AdCheckStatus::Proven);
    CHECK(cert.race_free == AdCheckStatus::Skipped);  // no shared memory
    CHECK(cert.queries_proven == 2);
    CHECK(cert.all_proven());
    CHECK(!cert.smt2_duality.empty());
}

TEST_CASE("MIR AD Verify: detects intentionally corrupted VJP with concrete counterexample") {
    Module mod("ad_verify_buggy");
    Builder b(mod);

    // f(x) = x * x * x
    Function* fn = mod.create_function("cube", Type::f64(), {Type::f64()});
    b.set_function(fn);
    BasicBlock* e = b.append_block("entry");
    Value* x = b.add_block_param(e, Type::f64());
    b.build_ret(b.build_mul(b.build_mul(x, x), x));
    fn->rebuild_cfg_predecessors();

    AdResult jvp = build_jvp(mod, *fn);
    REQUIRE(jvp.ok);

    // Build an intentionally WRONG VJP returning 2 * x * u instead of 3 * x^2 * u.
    Function* bad_vjp = mod.create_function("cube__bad_vjp", Type::f64(), {Type::f64(), Type::f64()});
    b.set_function(bad_vjp);
    BasicBlock* be = b.append_block("entry");
    Value* bx = b.add_block_param(be, Type::f64());
    Value* bu = b.add_block_param(be, Type::f64());
    b.build_ret(b.build_mul(b.build_mul(b.build_fconst_f64(2.0), bx), bu));
    bad_vjp->rebuild_cfg_predecessors();

    AdVerificationCertificate cert = verify_autodiff(*fn, jvp.diff_fn, bad_vjp);
    CHECK(cert.duality == AdCheckStatus::Counterexample);
    CHECK(cert.has_counterexample());
    REQUIRE(!cert.counterexamples.empty());
    CHECK(cert.counterexamples[0].property == "adjoint_duality");
}

TEST_CASE("MIR AD Verify: proves NaN-safety with guards and catches singularity without guards") {
    Module mod("ad_verify_nan");
    Builder b(mod);

    // f(x) = sqrt(x * x)
    Function* fn = mod.create_function("sq_root", Type::f64(), {Type::f64()});
    b.set_function(fn);
    BasicBlock* e = b.append_block("entry");
    Value* x = b.add_block_param(e, Type::f64());
    b.build_ret(b.build_sqrt(b.build_mul(x, x)));
    fn->rebuild_cfg_predecessors();

    AdConfig safe_cfg;
    safe_cfg.return_single_grad = true;
    safe_cfg.nan_safe_guards = true;
    safe_cfg.output_name = "sq_root__safe_vjp";
    AdResult safe_vjp = build_vjp(mod, *fn, safe_cfg);
    REQUIRE(safe_vjp.ok);

    AdVerificationCertificate safe_cert = verify_autodiff(*fn, nullptr, safe_vjp.diff_fn, safe_cfg);
    CHECK(safe_cert.nan_safe == AdCheckStatus::Proven);

    AdConfig unsafe_cfg;
    unsafe_cfg.return_single_grad = true;
    unsafe_cfg.nan_safe_guards = false;
    unsafe_cfg.output_name = "sq_root__unsafe_vjp";
    AdResult unsafe_vjp = build_vjp(mod, *fn, unsafe_cfg);
    REQUIRE(unsafe_vjp.ok);

    AdVerificationCertificate unsafe_cert = verify_autodiff(*fn, nullptr, unsafe_vjp.diff_fn, unsafe_cfg);
    CHECK(unsafe_cert.nan_safe == AdCheckStatus::Counterexample);
    CHECK(unsafe_cert.has_counterexample());
}

TEST_CASE("MIR AD Verify: GPU shared-memory barrier race freedom proves safe VJP and catches missing barrier") {
    Module mod("ad_verify_race");
    mod.add_external_symbol("gpu_tid_x");
    mod.add_external_symbol("ptx_shared_alloc_f32");
    mod.add_external_symbol("ptx_shared_store_f32_indexed");
    mod.add_external_symbol("ptx_shared_load_f32_indexed");
    mod.add_external_symbol("ptx_bar_sync");
    mod.add_external_symbol("ptx_atom_shared_add_f32");

    Builder b(mod);
    // Safe kernel: shared_store -> bar_sync -> shared_load -> out_store
    Function* fn = mod.create_function("shared_stencil", Type::void_type(), {Type::ptr(), Type::ptr()});
    b.set_function(fn);
    BasicBlock* e = b.append_block("entry");
    Value* in_p = b.add_block_param(e, Type::ptr());
    Value* out_p = b.add_block_param(e, Type::ptr());
    Value* tid = b.build_call("gpu_tid_x", Type::i32());
    Value* sh = b.build_call("ptx_shared_alloc_f32", Type::ptr(), {b.build_iconst_i32(64)});
    Value* x = b.build_load_indexed(Type::f32(), in_p, tid, 4, 0);
    b.build_call("ptx_shared_store_f32_indexed", Type::void_type(), {sh, tid, x});
    b.build_call("ptx_bar_sync", Type::void_type(), {});
    Value* s = b.build_call("ptx_shared_load_f32_indexed", Type::f32(), {sh, tid});
    b.build_store_indexed(Type::f32(), out_p, tid, 4, 0, b.build_mul(s, s));
    b.build_ret_void();
    fn->rebuild_cfg_predecessors();

    AdConfig cfg;
    cfg.active_params = {0};
    cfg.output_ptr_params = {1};
    cfg.atomic_ptr_grads = true;
    AdResult vjp = build_vjp(mod, *fn, cfg);
    REQUIRE(vjp.ok);

    AdVerificationCertificate cert = verify_autodiff(*fn, nullptr, vjp.diff_fn, cfg);
    CHECK(cert.race_free == AdCheckStatus::Proven);

    // Build an intentionally racy kernel: atom_shared_add followed by shared_load with NO barrier!
    Function* racy = mod.create_function("racy_kernel", Type::void_type(), {Type::ptr()});
    b.set_function(racy);
    BasicBlock* re = b.append_block("entry");
    (void)b.add_block_param(re, Type::ptr());
    Value* rtid = b.build_call("gpu_tid_x", Type::i32());
    Value* rsh = b.build_call("ptx_shared_alloc_f32", Type::ptr(), {b.build_iconst_i32(64)});
    b.build_call("ptx_atom_shared_add_f32", Type::f32(), {rsh, b.build_fconst_f32(1.0f)});
    (void)b.build_call("ptx_shared_load_f32_indexed", Type::f32(), {rsh, rtid});
    b.build_ret_void();
    racy->rebuild_cfg_predecessors();

    std::string diag;
    CHECK(verify_gpu_shared_race_freedom(*racy, &diag) == AdCheckStatus::Counterexample);
    CHECK(diag.find("hazard") != std::string::npos);
}

TEST_CASE("MIR AD Verify: interval bounds respect f32 rounding and overflow") {
    // g = x * x * 1e38 over x in [-4, 4]: at most 1.6e39, finite in f64, past FLT_MAX in f32.
    for (uint32_t w : {32u, 64u}) {
        BVContext ctx;
        BVNodeId x = ctx.make_var("x", w, true);
        BVNodeId k = ctx.make_const(ad_verify_detail::fp_const_bits(1e38, w), w);
        BVNodeId g = ctx.make_binary(BVOp::FMul, ctx.make_binary(BVOp::FMul, x, x, w), k, w);
        AdVerifyOptions opts;
        const bool proven = ad_verify_detail::prove_all_grads_interval_non_nan(ctx, {g}, {x}, 0, opts);
        CHECK(proven == (w == 64));
    }
}

TEST_CASE("MIR AD Verify: an f32 gradient that overflows inside the box is not proven NaN-safe") {
    Module mod("ad_verify_f32_overflow");
    Builder b(mod);
    // f(x) = y * y, y = (x*x + 1) * 2e18 in f32: df/dx = 1.6e38 at x = 2, inf at x = 4.
    Function* fn = mod.create_function("f32_overflow", Type::f32(), {Type::f32()});
    b.set_function(fn);
    BasicBlock* e = b.append_block("entry");
    Value* x = b.add_block_param(e, Type::f32());
    Value* y = b.build_mul(b.build_add(b.build_mul(x, x), b.build_fconst_f32(1.0f)), b.build_fconst_f32(2e18f));
    b.build_ret(b.build_mul(y, y));
    fn->rebuild_cfg_predecessors();
    AdConfig cfg;
    cfg.return_single_grad = true;
    AdResult vjp = build_vjp(mod, *fn, cfg);
    REQUIRE(vjp.ok);
    AdVerificationCertificate cert = verify_autodiff(*fn, nullptr, vjp.diff_fn, cfg);
    CHECK(cert.nan_safe == AdCheckStatus::Counterexample);
    CHECK(!cert.all_proven());
}

TEST_CASE("MIR AD Verify: checks that decide nothing do not add up to a proof") {
    Module mod("ad_verify_unmodelled");
    Builder b(mod);
    // A kernel with no scalar return: duality and NaN safety are outside the model, and
    // there is no shared memory for the race check.
    Function* fn = mod.create_function("scale", Type::void_type(), {Type::ptr(), Type::ptr()});
    b.set_function(fn);
    BasicBlock* e = b.append_block("entry");
    Value* in_p = b.add_block_param(e, Type::ptr());
    Value* out_p = b.add_block_param(e, Type::ptr());
    Value* tid = b.build_call("gpu_tid_x", Type::i32());
    Value* v = b.build_load_indexed(Type::f32(), in_p, tid, 4, 0);
    b.build_store_indexed(Type::f32(), out_p, tid, 4, 0, b.build_mul(v, v));
    b.build_ret_void();
    fn->rebuild_cfg_predecessors();
    mod.add_external_symbol("gpu_tid_x");
    AdConfig cfg;
    cfg.active_params = {0};
    cfg.output_ptr_params = {1};
    AdResult jvp = build_jvp(mod, *fn, cfg);
    AdResult vjp = build_vjp(mod, *fn, cfg);
    REQUIRE(vjp.ok);
    AdVerificationCertificate cert = verify_autodiff(*fn, jvp.ok ? jvp.diff_fn : nullptr, vjp.diff_fn, cfg);
    CHECK(cert.race_free == AdCheckStatus::Skipped);
    CHECK(cert.nan_safe == AdCheckStatus::Unknown);
    CHECK(cert.nan_method.find("not checked") != std::string::npos);
    CHECK(cert.queries_proven == 0);
    CHECK(!cert.all_proven());
}

namespace {

// A kernel `racecase_<name>` over one 64-float shared buffer `sh`, built by `body`.
template <typename Body>
Function* make_shared_kernel(Module& mod, Builder& b, const char* name, Body body) {
    Function* fn = mod.create_function(name, Type::void_type(), {Type::ptr()});
    b.set_function(fn);
    BasicBlock* e = b.append_block("entry");
    (void)b.add_block_param(e, Type::ptr());
    Value* tid = b.build_call("gpu_tid_x", Type::i32());
    Value* sh = b.build_call("ptx_shared_alloc_f32", Type::ptr(), {b.build_iconst_i32(64)});
    body(tid, sh);
    b.build_ret_void();
    fn->rebuild_cfg_predecessors();
    return fn;
}

}  // namespace

TEST_CASE("MIR AD Verify: race check on plain shared accesses, barriers and later blocks") {
    Module mod("ad_verify_race_plain");
    for (const char* s : {"gpu_tid_x", "ptx_shared_alloc_f32", "ptx_shared_store_f32_indexed",
                          "ptx_shared_load_f32_indexed", "ptx_bar_sync", "ptx_subgroup_barrier",
                          "ptx_atom_shared_add_f32"}) {
        mod.add_external_symbol(s);
    }
    Builder b(mod);
    std::string diag;

    // Each thread stores and reloads its own slot: no barrier needed.
    Function* own = make_shared_kernel(mod, b, "own_slot", [&](Value* tid, Value* sh) {
        b.build_call("ptx_shared_store_f32_indexed", Type::void_type(), {sh, tid, b.build_fconst_f32(1.0f)});
        (void)b.build_call("ptx_shared_load_f32_indexed", Type::f32(), {sh, tid});
    });
    CHECK(verify_gpu_shared_race_freedom(*own, &diag) == AdCheckStatus::Proven);

    // Thread t stores s[t] and reads its neighbour's s[t + 1] with no barrier: a race.
    Function* neighbour = make_shared_kernel(mod, b, "neighbour", [&](Value* tid, Value* sh) {
        b.build_call("ptx_shared_store_f32_indexed", Type::void_type(), {sh, tid, b.build_fconst_f32(1.0f)});
        Value* next = b.build_add(tid, b.build_iconst_i32(1));
        (void)b.build_call("ptx_shared_load_f32_indexed", Type::f32(), {sh, next});
    });
    CHECK(verify_gpu_shared_race_freedom(*neighbour, &diag) != AdCheckStatus::Proven);

    // The same with a barrier between them is fine.
    Function* fenced = make_shared_kernel(mod, b, "fenced", [&](Value* tid, Value* sh) {
        b.build_call("ptx_shared_store_f32_indexed", Type::void_type(), {sh, tid, b.build_fconst_f32(1.0f)});
        b.build_call("ptx_bar_sync", Type::void_type(), {});
        Value* next = b.build_add(tid, b.build_iconst_i32(1));
        (void)b.build_call("ptx_shared_load_f32_indexed", Type::f32(), {sh, next});
    });
    CHECK(verify_gpu_shared_race_freedom(*fenced, &diag) == AdCheckStatus::Proven);

    // A subgroup barrier does not order the whole workgroup.
    Function* subgroup = make_shared_kernel(mod, b, "subgroup_only", [&](Value* tid, Value* sh) {
        b.build_call("ptx_atom_shared_add_f32", Type::f32(), {sh, b.build_fconst_f32(1.0f)});
        b.build_call("ptx_subgroup_barrier", Type::void_type(), {});
        (void)b.build_call("ptx_shared_load_f32_indexed", Type::f32(), {sh, tid});
    });
    CHECK(verify_gpu_shared_race_freedom(*subgroup, &diag) == AdCheckStatus::Counterexample);

    // The hazard sits in a block after one that only holds a barrier: it is still checked.
    Function* later = make_shared_kernel(mod, b, "later_block", [&](Value* tid, Value* sh) {
        b.build_call("ptx_bar_sync", Type::void_type(), {});
        BasicBlock* here = b.current_block();
        BasicBlock* next_bb = b.append_block("next");
        b.position_at_end(here);
        b.build_br(next_bb, {});
        b.position_at_end(next_bb);
        b.build_call("ptx_atom_shared_add_f32", Type::f32(), {sh, b.build_fconst_f32(1.0f)});
        (void)b.build_call("ptx_shared_load_f32_indexed", Type::f32(), {sh, tid});
    });
    const AdCheckStatus later_status = verify_gpu_shared_race_freedom(*later, &diag);
    CHECK(later_status == AdCheckStatus::Counterexample);
}
