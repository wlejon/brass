#include "test_framework.hpp"

#include <brass/codegen/kernel_jit.hpp>
#include <brass/interpreter/interpreter.hpp>
#include <brass/mir/autodiff.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/target/spirv/spirv_binary_reader.hpp>
#include <brass/target/spirv_target.hpp>

#include <cmath>
#include <vector>

using namespace brass;

namespace {

void register_math_hosts(Interpreter& interp) {
    interp.register_external_function("sin", [](Interpreter&, const std::vector<RuntimeValue>& a) {
        return RuntimeValue::from_f64(std::sin(a[0].as_f64()));
    });
    interp.register_external_function("cos", [](Interpreter&, const std::vector<RuntimeValue>& a) {
        return RuntimeValue::from_f64(std::cos(a[0].as_f64()));
    });
    interp.register_external_function("exp", [](Interpreter&, const std::vector<RuntimeValue>& a) {
        return RuntimeValue::from_f64(std::exp(a[0].as_f64()));
    });
    interp.register_external_function("log", [](Interpreter&, const std::vector<RuntimeValue>& a) {
        return RuntimeValue::from_f64(std::log(a[0].as_f64()));
    });
    interp.register_external_function("tanh", [](Interpreter&, const std::vector<RuntimeValue>& a) {
        return RuntimeValue::from_f64(std::tanh(a[0].as_f64()));
    });
    interp.register_external_function("pow", [](Interpreter&, const std::vector<RuntimeValue>& a) {
        return RuntimeValue::from_f64(std::pow(a[0].as_f64(), a[1].as_f64()));
    });
}

bool approx(double a, double b, double tol = 1e-6) {
    return std::isfinite(a) && std::isfinite(b) &&
           std::abs(a - b) <= tol * (1.0 + std::max(std::abs(a), std::abs(b)));
}

} // namespace

TEST_CASE("MIR AD: arithmetic and transcendentals JVP/VJP dot-product and finite diff") {
    Module mod("ad_arith");
    mod.add_external_symbol("sin");
    mod.add_external_symbol("exp");
    mod.add_external_symbol("tanh");

    // f(x, y) = sin(x * y) + exp(x / (y + 2.0)) - tanh(y) + sqrt(x * x + 1.0)
    Function* fn = mod.create_function("f", Type::f64(), {Type::f64(), Type::f64()});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* bb = b.append_block("entry");
    Value* x = b.add_block_param(bb, Type::f64());
    Value* y = b.add_block_param(bb, Type::f64());

    Value* xy = b.build_mul(x, y);
    Value* s = b.build_call("sin", Type::f64(), {xy});
    Value* yp2 = b.build_add(y, b.build_fconst_f64(2.0));
    Value* q = b.build_sdiv(x, yp2);
    Value* e = b.build_call("exp", Type::f64(), {q});
    Value* th = b.build_call("tanh", Type::f64(), {y});
    Value* x2p1 = b.build_add(b.build_mul(x, x), b.build_fconst_f64(1.0));
    Value* sq = b.build_sqrt_f64(x2p1);
    Value* res = b.build_add(b.build_sub(b.build_add(s, e), th), sq);
    b.build_ret(res);
    fn->rebuild_cfg_predecessors();

    AdResult jvp = build_jvp(mod, *fn);
    if (!jvp.ok) std::cerr << "JVP diag: " << jvp.diagnostic << "\n";
    REQUIRE(jvp.ok);
    REQUIRE(jvp.diff_fn != nullptr);

    AdResult vjp = build_vjp(mod, *fn);
    if (!vjp.ok) std::cerr << "VJP diag: " << vjp.diagnostic << "\n";
    REQUIRE(vjp.ok);
    REQUIRE(vjp.diff_fn != nullptr);

    Interpreter interp;
    interp.set_module(&mod);
    register_math_hosts(interp);

    const double xv = 1.3, yv = 0.7;
    const double vx = 0.4, vy = -0.9;
    const double u = 1.7;

    // JVP: <J * v, u>
    double jv = interp.run(*jvp.diff_fn, {
        RuntimeValue::from_f64(xv), RuntimeValue::from_f64(yv),
        RuntimeValue::from_f64(vx), RuntimeValue::from_f64(vy),
    }).as_f64();

    // VJP: J^T * u
    double gx = 0.0, gy = 0.0;
    interp.run(*vjp.diff_fn, {
        RuntimeValue::from_f64(xv), RuntimeValue::from_f64(yv),
        RuntimeValue::from_f64(u),
        RuntimeValue::from_ptr(&gx), RuntimeValue::from_ptr(&gy),
    });

    // Adjoint identity: <J*v, u> == <v, J^T*u>
    CHECK(approx(jv * u, vx * gx + vy * gy, 1e-11));

    // Central finite difference check
    const double h = 1e-6;
    auto eval = [&](double px, double py) {
        return interp.run(*fn, {RuntimeValue::from_f64(px), RuntimeValue::from_f64(py)}).as_f64();
    };
    double fdx = (eval(xv + h, yv) - eval(xv - h, yv)) / (2.0 * h);
    double fdy = (eval(xv, yv + h) - eval(xv, yv - h)) / (2.0 * h);
    CHECK(approx(gx / u, fdx, 1e-6));
    CHECK(approx(gy / u, fdy, 1e-6));
}

TEST_CASE("MIR AD: control-flow branches and block-param phi merges") {
    Module mod("ad_branch");
    // f(x, y) = if (x > y) { x*x + 2*y } else { y*y*y - x }
    Function* fn = mod.create_function("branch_fn", Type::f64(), {Type::f64(), Type::f64()});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* tbb = b.append_block("then");
    BasicBlock* ebb = b.append_block("else");
    BasicBlock* mbb = b.append_block("merge");

    Value* x = b.add_block_param(entry, Type::f64());
    Value* y = b.add_block_param(entry, Type::f64());
    Value* mp = b.add_block_param(mbb, Type::f64());

    b.position_at_end(entry);
    b.build_br_if(b.build_sgt(x, y), tbb, ebb);

    b.position_at_end(tbb);
    Value* tv = b.build_add(b.build_mul(x, x), b.build_mul(b.build_fconst_f64(2.0), y));
    b.build_br(mbb, {tv});

    b.position_at_end(ebb);
    Value* ev = b.build_sub(b.build_mul(b.build_mul(y, y), y), x);
    b.build_br(mbb, {ev});

    b.position_at_end(mbb);
    b.build_ret(b.build_mul(mp, b.build_fconst_f64(3.0)));
    fn->rebuild_cfg_predecessors();

    AdResult jvp = build_jvp(mod, *fn);
    AdResult vjp = build_vjp(mod, *fn);
    if (!jvp.ok) std::cerr << "branch JVP diag: " << jvp.diagnostic << "\n";
    if (!vjp.ok) std::cerr << "branch VJP diag: " << vjp.diagnostic << "\n";
    REQUIRE(jvp.ok);
    REQUIRE(vjp.ok);

    Interpreter interp;
    interp.set_module(&mod);

    // Branch 1: x = 3.0 > y = 1.0 -> 3 * (x^2 + 2y), d/dx = 6x = 18, d/dy = 6
    double gx = 0.0, gy = 0.0;
    interp.run(*vjp.diff_fn, {
        RuntimeValue::from_f64(3.0), RuntimeValue::from_f64(1.0),
        RuntimeValue::from_f64(1.0),
        RuntimeValue::from_ptr(&gx), RuntimeValue::from_ptr(&gy),
    });
    CHECK(approx(gx, 18.0, 1e-11));
    CHECK(approx(gy, 6.0, 1e-11));

    // Branch 2: x = -1.0 <= y = 2.0 -> 3 * (y^3 - x), d/dx = -3, d/dy = 9 y^2 = 36
    gx = 0.0; gy = 0.0;
    interp.run(*vjp.diff_fn, {
        RuntimeValue::from_f64(-1.0), RuntimeValue::from_f64(2.0),
        RuntimeValue::from_f64(1.0),
        RuntimeValue::from_ptr(&gx), RuntimeValue::from_ptr(&gy),
    });
    CHECK(approx(gx, -3.0, 1e-11));
    CHECK(approx(gy, 36.0, 1e-11));

    // JVP dot-product check on both branches
    double jv = interp.run(*jvp.diff_fn, {
        RuntimeValue::from_f64(-1.0), RuntimeValue::from_f64(2.0),
        RuntimeValue::from_f64(0.5), RuntimeValue::from_f64(-0.25),
    }).as_f64();
    CHECK(approx(jv, 0.5 * (-3.0) + (-0.25) * 36.0, 1e-11));
}

TEST_CASE("MIR AD: dynamic runtime-bounded loop (0, 2, 10, and 150 iterations) with inner branch") {
    Module mod("ad_dyn_loop");
    // Dynamic loop:
    //   acc = x
    //   for (i = 0; i < n; ++i) {
    //       if (acc > 0.5) acc = 0.7 * acc + 0.2 * x;
    //       else           acc = acc * acc + 0.5 * x;
    //   }
    //   return acc
    Function* fn = mod.create_function("dyn_loop", Type::f64(), {Type::f64(), Type::i32()});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* hdr = b.append_block("hdr");
    BasicBlock* body = b.append_block("body");
    BasicBlock* hi = b.append_block("hi");
    BasicBlock* lo = b.append_block("lo");
    BasicBlock* latch = b.append_block("latch");
    BasicBlock* exit_bb = b.append_block("exit");

    Value* x = b.add_block_param(entry, Type::f64());
    Value* n = b.add_block_param(entry, Type::i32());
    Value* i_phi = b.add_block_param(hdr, Type::i32());
    Value* acc_phi = b.add_block_param(hdr, Type::f64());
    Value* next_acc = b.add_block_param(latch, Type::f64());

    b.position_at_end(entry);
    b.build_br(hdr, {b.build_iconst_i32(0), x});

    b.position_at_end(hdr);
    b.build_br_if(b.build_slt(i_phi, n), body, exit_bb);

    b.position_at_end(body);
    b.build_br_if(b.build_sgt(acc_phi, b.build_fconst_f64(0.5)), hi, lo);

    b.position_at_end(hi);
    Value* a_hi = b.build_add(b.build_mul(b.build_fconst_f64(0.7), acc_phi),
                              b.build_mul(b.build_fconst_f64(0.2), x));
    b.build_br(latch, {a_hi});

    b.position_at_end(lo);
    Value* a_lo = b.build_add(b.build_mul(acc_phi, acc_phi),
                              b.build_mul(b.build_fconst_f64(0.5), x));
    b.build_br(latch, {a_lo});

    b.position_at_end(latch);
    Value* i_next = b.build_add(i_phi, b.build_iconst_i32(1));
    b.build_br(hdr, {i_next, next_acc});

    b.position_at_end(exit_bb);
    b.build_ret(acc_phi);
    fn->rebuild_cfg_predecessors();

    AdConfig cfg;
    cfg.active_params = {0};
    cfg.max_loop_tape_iters = 512;

    AdResult jvp = build_jvp(mod, *fn, cfg);
    AdResult vjp = build_vjp(mod, *fn, cfg);
    if (!jvp.ok) std::cerr << "dyn_loop JVP diag: " << jvp.diagnostic << "\n";
    if (!vjp.ok) std::cerr << "dyn_loop VJP diag: " << vjp.diagnostic << "\n";
    REQUIRE(jvp.ok);
    REQUIRE(vjp.ok);
    CHECK(vjp.loop_count == 1);

    Interpreter interp;
    interp.set_module(&mod);

    const double xv = 0.42;
    const double h = 1e-6;
    for (int32_t iters : {0, 1, 2, 10, 150}) {
        double g = 0.0;
        interp.run(*vjp.diff_fn, {
            RuntimeValue::from_f64(xv), RuntimeValue::from_i32(iters),
            RuntimeValue::from_f64(1.0), RuntimeValue::from_ptr(&g),
        });
        double j = interp.run(*jvp.diff_fn, {
            RuntimeValue::from_f64(xv), RuntimeValue::from_i32(iters),
            RuntimeValue::from_f64(1.0),
        }).as_f64();
        double fp = interp.run(*fn, {RuntimeValue::from_f64(xv + h), RuntimeValue::from_i32(iters)}).as_f64();
        double fm = interp.run(*fn, {RuntimeValue::from_f64(xv - h), RuntimeValue::from_i32(iters)}).as_f64();
        double fd = (fp - fm) / (2.0 * h);

        CHECK(approx(g, j, 1e-10));
        CHECK(approx(g, fd, 1e-5));
    }
}

TEST_CASE("MIR AD: composable 2nd-order AD (JVP-over-VJP = exact 2nd derivative)") {
    Module mod("ad_second_order");
    // f(x) = x^4 - 3*x^2 + 5*x => f'(x) = 4*x^3 - 6*x + 5, f''(x) = 12*x^2 - 6
    Function* fn = mod.create_function("poly", Type::f64(), {Type::f64()});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    Value* x = b.add_block_param(entry, Type::f64());
    Value* x2 = b.build_mul(x, x);
    Value* x4 = b.build_mul(x2, x2);
    Value* term2 = b.build_mul(b.build_fconst_f64(3.0), x2);
    Value* term3 = b.build_mul(b.build_fconst_f64(5.0), x);
    b.build_ret(b.build_add(b.build_sub(x4, term2), term3));
    fn->rebuild_cfg_predecessors();

    AdConfig vjp_cfg;
    vjp_cfg.active_params = {0};
    vjp_cfg.return_single_grad = true;
    AdResult vjp = build_vjp(mod, *fn, vjp_cfg);
    if (!vjp.ok) std::cerr << "poly VJP diag: " << vjp.diagnostic << "\n";
    REQUIRE(vjp.ok);
    REQUIRE(vjp.diff_fn != nullptr);

    // Differentiate vjp(x, adj_ret) w.r.t. x (param 0) using forward-mode JVP!
    AdConfig jvp_cfg;
    jvp_cfg.active_params = {0};
    jvp_cfg.output_name = "poly__hvp";
    AdResult hvp = build_jvp(mod, *vjp.diff_fn, jvp_cfg);
    if (!hvp.ok) std::cerr << "poly HVP diag: " << hvp.diagnostic << "\n";
    REQUIRE(hvp.ok);
    REQUIRE(hvp.diff_fn != nullptr);

    Interpreter interp;
    interp.set_module(&mod);

    for (double xv : {-2.5, 0.0, 1.5, 3.25}) {
        double d1 = interp.run(*vjp.diff_fn, {
            RuntimeValue::from_f64(xv), RuntimeValue::from_f64(1.0),
        }).as_f64();
        double d2 = interp.run(*hvp.diff_fn, {
            RuntimeValue::from_f64(xv), RuntimeValue::from_f64(1.0), RuntimeValue::from_f64(1.0),
        }).as_f64();
        CHECK(approx(d1, 4.0 * xv * xv * xv - 6.0 * xv + 5.0, 1e-10));
        CHECK(approx(d2, 12.0 * xv * xv - 6.0, 1e-10));
    }
}

TEST_CASE("MIR AD: memory buffer load_indexed / store_indexed dynamic loop kernel") {
    Module mod("ad_mem_kernel");
    // void kernel(ptr in_buf, ptr out_buf, i32 n) {
    //   for (i = 0; i < n; ++i) out_buf[i] = in_buf[i] * in_buf[i] + in_buf[(i + 1) % n];
    // }
    // Here test simpler: out_buf[i] = in_buf[i] * in_buf[i] * 0.5 + in_buf[0]
    Function* fn = mod.create_function("buf_kernel", Type::void_type(), {Type::ptr(), Type::ptr(), Type::i32()});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* hdr = b.append_block("hdr");
    BasicBlock* body = b.append_block("body");
    BasicBlock* exit_bb = b.append_block("exit");

    Value* in_p = b.add_block_param(entry, Type::ptr());
    Value* out_p = b.add_block_param(entry, Type::ptr());
    Value* n = b.add_block_param(entry, Type::i32());
    Value* i_phi = b.add_block_param(hdr, Type::i32());

    b.position_at_end(entry);
    b.build_br(hdr, {b.build_iconst_i32(0)});

    b.position_at_end(hdr);
    b.build_br_if(b.build_slt(i_phi, n), body, exit_bb);

    b.position_at_end(body);
    Value* xi = b.build_load_indexed(Type::f32(), in_p, i_phi, 4, 0);
    Value* x0 = b.build_load_indexed(Type::f32(), in_p, b.build_iconst_i32(0), 4, 0);
    Value* yi = b.build_add(b.build_mul(b.build_mul(xi, xi), b.build_fconst_f32(0.5f)), x0);
    b.build_store_indexed(Type::f32(), out_p, i_phi, 4, 0, yi);
    b.build_br(hdr, {b.build_add(i_phi, b.build_iconst_i32(1))});

    b.position_at_end(exit_bb);
    b.build_ret_void();
    fn->rebuild_cfg_predecessors();

    AdConfig cfg;
    cfg.active_params = {0};
    cfg.output_ptr_params = {1};
    AdResult vjp = build_vjp(mod, *fn, cfg);
    if (!vjp.ok) std::cerr << "mem VJP diag: " << vjp.diagnostic << "\n";
    REQUIRE(vjp.ok);
    REQUIRE(vjp.diff_fn != nullptr);

    Interpreter interp;
    interp.set_module(&mod);

    std::vector<float> in_buf = {1.5f, -2.0f, 3.0f, 0.5f};
    std::vector<float> out_buf(4, 0.0f);
    std::vector<float> d_in(4, 0.0f);
    std::vector<float> d_out = {1.0f, 2.0f, -1.5f, 0.5f};

    interp.run(*vjp.diff_fn, {
        RuntimeValue::from_ptr(in_buf.data()),
        RuntimeValue::from_ptr(out_buf.data()),
        RuntimeValue::from_i32(4),
        RuntimeValue::from_ptr(d_in.data()),
        RuntimeValue::from_ptr(d_out.data()),
    });

    // dL/din[i] = d_out[i] * in[i] + (i == 0 ? sum(d_out) : 0)
    float sum_dout = 1.0f + 2.0f - 1.5f + 0.5f;
    CHECK(approx(d_in[0], d_out[0] * in_buf[0] + sum_dout, 1e-5));
    CHECK(approx(d_in[1], d_out[1] * in_buf[1], 1e-5));
    CHECK(approx(d_in[2], d_out[2] * in_buf[2], 1e-5));
    CHECK(approx(d_in[3], d_out[3] * in_buf[3], 1e-5));
}

TEST_CASE("MIR AD: NaN-safe guards at sqrt(0) and fabs(0)") {
    Module mod("ad_nan_safe");
    Function* fn = mod.create_function("nonsmooth", Type::f64(), {Type::f64()});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    Value* x = b.add_block_param(entry, Type::f64());
    Value* r = b.build_add(b.build_sqrt_f64(b.build_fabs_f64(x)), b.build_fabs_f64(x));
    b.build_ret(r);
    fn->rebuild_cfg_predecessors();

    AdConfig cfg;
    cfg.active_params = {0};
    cfg.return_single_grad = true;
    cfg.nan_safe_guards = true;
    AdResult vjp = build_vjp(mod, *fn, cfg);
    CHECK(vjp.ok);

    Interpreter interp;
    interp.set_module(&mod);
    double g0 = interp.run(*vjp.diff_fn, {
        RuntimeValue::from_f64(0.0), RuntimeValue::from_f64(1.0),
    }).as_f64();
    CHECK(std::isfinite(g0));
    CHECK(approx(g0, 0.0, 1e-12));
}

TEST_CASE("MIR AD: GPU shared memory and barrier reversal + subgroup reduction IR validity") {
    Module mod("ad_gpu_shared");
    mod.add_external_symbol("gpu_shared_alloc_f32");
    mod.add_external_symbol("gpu_shared_store_f32_indexed");
    mod.add_external_symbol("gpu_shared_load_f32_indexed");
    mod.add_external_symbol("gpu_bar_sync");

    Function* fn = mod.create_function("shared_kern", Type::f32(), {Type::f32(), Type::i32()});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    Value* x = b.add_block_param(entry, Type::f32());
    Value* tid = b.add_block_param(entry, Type::i32());

    Value* sh = b.build_call("gpu_shared_alloc_f32", Type::ptr(), {b.build_iconst_i32(64)});
    b.build_call("gpu_shared_store_f32_indexed", Type::void_type(), {sh, tid, b.build_mul(x, x)});
    b.build_call("gpu_bar_sync", Type::void_type());
    Value* other = b.build_call("gpu_shared_load_f32_indexed", Type::f32(), {sh, tid});
    b.build_ret(other);
    fn->rebuild_cfg_predecessors();

    AdConfig cfg;
    cfg.active_params = {0};
    cfg.enable_subgroup_reduction = true;
    AdResult vjp = build_vjp(mod, *fn, cfg);
    CHECK(vjp.ok);
    CHECK(vjp.shared_barriers_reversed == 1);
    REQUIRE(vjp.diff_fn != nullptr);
}

TEST_CASE("MIR AD: native KernelJit optimized execution of dynamic loop VJP and 2nd-order HVP") {
    Module mod("ad_native_jit");
    // f(x, n): acc = x; for (i=0; i<n; ++i) acc = acc * 0.8 + x * x * 0.1; return acc;
    Function* fn = mod.create_function("iter_fn", Type::f64(), {Type::f64(), Type::i32()});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* hdr = b.append_block("hdr");
    BasicBlock* body = b.append_block("body");
    BasicBlock* exit_bb = b.append_block("exit");

    Value* x = b.add_block_param(entry, Type::f64());
    Value* n = b.add_block_param(entry, Type::i32());
    Value* i_phi = b.add_block_param(hdr, Type::i32());
    Value* acc = b.add_block_param(hdr, Type::f64());

    b.position_at_end(entry);
    b.build_br(hdr, {b.build_iconst_i32(0), x});
    b.position_at_end(hdr);
    b.build_br_if(b.build_slt(i_phi, n), body, exit_bb);
    b.position_at_end(body);
    Value* next_acc = b.build_add(b.build_mul(acc, b.build_fconst_f64(0.8)),
                                  b.build_mul(b.build_mul(x, x), b.build_fconst_f64(0.1)));
    b.build_br(hdr, {b.build_add(i_phi, b.build_iconst_i32(1)), next_acc});
    b.position_at_end(exit_bb);
    b.build_ret(acc);
    fn->rebuild_cfg_predecessors();

    AdConfig vcfg;
    vcfg.active_params = {0};
    vcfg.return_single_grad = true;
    vcfg.max_loop_tape_iters = 512;
    AdResult vjp = build_vjp(mod, *fn, vcfg);
    REQUIRE(vjp.ok);

    AdConfig hcfg;
    hcfg.active_params = {0};
    hcfg.output_name = "iter_fn__hvp";
    AdResult hvp = build_jvp(mod, *vjp.diff_fn, hcfg);
    REQUIRE(hvp.ok);

    codegen::KernelOptions kopts;
    kopts.opt_level = 2;
    codegen::KernelJit jit(kopts);
    auto k_primal = jit.compile(mod, "iter_fn");
    auto k_vjp = jit.compile(mod, "iter_fn__vjp");
    auto k_hvp = jit.compile(mod, "iter_fn__hvp");
    REQUIRE(k_primal.is_valid());
    REQUIRE(k_vjp.is_valid());
    REQUIRE(k_hvp.is_valid());

    auto f_fn = k_primal.as<double(*)(double, int32_t)>();
    auto g_fn = k_vjp.as<double(*)(double, int32_t, double)>();
    auto h_fn = k_hvp.as<double(*)(double, int32_t, double, double)>();

    // Analytically: f_n(x) = 0.8^n * x + 0.1 * x^2 * (1 - 0.8^n) / 0.2 = 0.8^n * x + 0.5 * (1 - 0.8^n) * x^2
    // f'_n(x) = 0.8^n + (1 - 0.8^n) * x, f''_n(x) = (1 - 0.8^n)
    const double xv = 2.3;
    for (int32_t iters : {0, 1, 5, 100}) {
        double p = std::pow(0.8, static_cast<double>(iters));
        double expected_f = p * xv + 0.5 * (1.0 - p) * xv * xv;
        double expected_g = p + (1.0 - p) * xv;
        double expected_h = 1.0 - p;
        CHECK(approx(f_fn(xv, iters), expected_f, 1e-10));
        CHECK(approx(g_fn(xv, iters, 1.0), expected_g, 1e-10));
        CHECK(approx(h_fn(xv, iters, 1.0, 1.0), expected_h, 1e-10));
    }
}

#if BRASS_WITH_SPIRV
TEST_CASE("MIR AD: SPIR-V compilation of GPU VJP kernel") {
    Module mod("ad_spirv_gpu");
    mod.add_external_symbol("gpu_global_tid_x");
    // void sq_kernel(ptr in_buf, ptr out_buf): tid = global_tid_x(); out[tid] = in[tid] * in[tid] * 0.5f;
    Function* fn = mod.create_function("sq_kernel", Type::void_type(), {Type::ptr(), Type::ptr()});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    Value* in_p = b.add_block_param(entry, Type::ptr());
    Value* out_p = b.add_block_param(entry, Type::ptr());
    Value* tid = b.build_call("gpu_global_tid_x", Type::i32());
    Value* x = b.build_load_indexed(Type::f32(), in_p, tid, 4, 0);
    Value* y = b.build_mul(b.build_mul(x, x), b.build_fconst_f32(0.5f));
    b.build_store_indexed(Type::f32(), out_p, tid, 4, 0, y);
    b.build_ret_void();
    fn->rebuild_cfg_predecessors();

    AdConfig cfg;
    cfg.active_params = {0};
    cfg.output_ptr_params = {1};
    cfg.atomic_ptr_grads = true;
    AdResult vjp = build_vjp(mod, *fn, cfg);
    if (!vjp.ok) std::cerr << "spirv VJP diag: " << vjp.diagnostic << "\n";
    REQUIRE(vjp.ok);

    target::SpirvOptions spv_opts;
    spv_opts.stage = target::SpirvStage::Compute;
    spv_opts.local_size_x = 64;
    target::SpirvKernel spv = target::SpirvTarget::compile(*vjp.diff_fn, spv_opts);
    REQUIRE(!spv.words.empty());
    spirv::Module spv_mod;
    CHECK(spirv::parse_binary(spv.words, spv_mod));
}
#endif

TEST_CASE("MIR AD: interprocedural multi-function JVP and VJP") {
    Module mod("ad_interproc");
    Builder b(mod);

    // Helper: double energy(double a, double c) { return a * a * c + 0.5 * c * c; }
    Function* helper = mod.create_function("energy", Type::f64(), {Type::f64(), Type::f64()});
    b.set_function(helper);
    BasicBlock* he = b.append_block("entry");
    Value* ha = b.add_block_param(he, Type::f64());
    Value* hc = b.add_block_param(he, Type::f64());
    Value* ha2c = b.build_mul(b.build_mul(ha, ha), hc);
    Value* hc2 = b.build_mul(b.build_fconst_f64(0.5), b.build_mul(hc, hc));
    b.build_ret(b.build_add(ha2c, hc2));
    helper->rebuild_cfg_predecessors();

    // Caller: double total(double x, double y) { e1 = energy(x, y); e2 = energy(e1, x); return e1 + e2; }
    Function* caller = mod.create_function("total", Type::f64(), {Type::f64(), Type::f64()});
    b.set_function(caller);
    BasicBlock* ce = b.append_block("entry");
    Value* cx = b.add_block_param(ce, Type::f64());
    Value* cy = b.add_block_param(ce, Type::f64());
    Value* e1 = b.build_call("energy", Type::f64(), {cx, cy});
    Value* e2 = b.build_call("energy", Type::f64(), {e1, cx});
    b.build_ret(b.build_add(e1, e2));
    caller->rebuild_cfg_predecessors();

    AdResult jvp = build_jvp(mod, *caller);
    if (!jvp.ok) std::cerr << "interproc JVP diag: " << jvp.diagnostic << "\n";
    REQUIRE(jvp.ok);

    AdResult vjp = build_vjp(mod, *caller);
    if (!vjp.ok) std::cerr << "interproc VJP diag: " << vjp.diagnostic << "\n";
    REQUIRE(vjp.ok);

    Interpreter interp;
    const double xv = 1.4, yv = -0.7, vx = 0.6, vy = -1.2;
    const double eps = 1e-6;
    auto eval_f = [&](double a, double c) {
        return interp.run(*caller, {RuntimeValue::from_f64(a), RuntimeValue::from_f64(c)}).as_f64();
    };
    const double fd_x = (eval_f(xv + eps, yv) - eval_f(xv - eps, yv)) / (2.0 * eps);
    const double fd_y = (eval_f(xv, yv + eps) - eval_f(xv, yv - eps)) / (2.0 * eps);

    double jvp_val = interp.run(*jvp.diff_fn, {
        RuntimeValue::from_f64(xv), RuntimeValue::from_f64(yv),
        RuntimeValue::from_f64(vx), RuntimeValue::from_f64(vy),
    }).as_f64();

    double gx = 0.0, gy = 0.0;
    interp.run(*vjp.diff_fn, {
        RuntimeValue::from_f64(xv), RuntimeValue::from_f64(yv),
        RuntimeValue::from_f64(1.0),
        RuntimeValue::from_ptr(&gx), RuntimeValue::from_ptr(&gy),
    });

    CHECK(approx(gx, fd_x, 1e-5));
    CHECK(approx(gy, fd_y, 1e-5));
    CHECK(approx(jvp_val, gx * vx + gy * vy, 1e-9));
}

TEST_CASE("MIR AD: Revolve binomial checkpointing on 2000-iter dynamic loop") {
    Module mod("ad_revolve_2000");
    // Same recurrence as JIT test, run for 2000 iterations with only 16 checkpoints & segment len 16!
    // s_{k+1} = 0.99 * s_k + 0.005 * x * x
    Function* fn = mod.create_function("long_rollout", Type::f64(), {Type::f64(), Type::i32()});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    Value* x = b.add_block_param(entry, Type::f64());
    Value* n = b.add_block_param(entry, Type::i32());

    BasicBlock* hdr = b.append_block("hdr");
    Value* i_p = b.add_block_param(hdr, Type::i32());
    Value* s_p = b.add_block_param(hdr, Type::f64());
    BasicBlock* body = b.append_block("body");
    BasicBlock* exit_bb = b.append_block("exit");

    b.position_at_end(entry);
    b.build_br(hdr, {b.build_iconst_i32(0), x});

    b.position_at_end(hdr);
    b.build_br_if(b.build_slt(i_p, n), body, exit_bb);

    b.position_at_end(body);
    Value* s_next = b.build_add(
        b.build_mul(s_p, b.build_fconst_f64(0.99)),
        b.build_mul(b.build_fconst_f64(0.005), b.build_mul(x, x)));
    b.build_br(hdr, {b.build_add(i_p, b.build_iconst_i32(1)), s_next});

    b.position_at_end(exit_bb);
    b.build_ret(s_p);
    fn->rebuild_cfg_predecessors();

    AdConfig rv_cfg;
    rv_cfg.active_params = {0};
    rv_cfg.return_single_grad = true;
    rv_cfg.checkpoint_slots = 16;
    rv_cfg.checkpoint_segment_len = 16;
    AdResult vjp = build_vjp(mod, *fn, rv_cfg);
    if (!vjp.ok) std::cerr << "revolve VJP diag: " << vjp.diagnostic << "\n";
    REQUIRE(vjp.ok);
    CHECK(vjp.revolve_loops_checkpointed == 1);
    // Bounded O(S + B) stack usage (< 2 KB) instead of 2000-iter flat tape (> 64 KB)!
    CHECK(vjp.tape_alloca_bytes < 2048);

    codegen::KernelJit jit;
    auto k_vjp = jit.compile(*vjp.diff_fn);
    REQUIRE(k_vjp.is_valid());
    auto g_fn = k_vjp.as<double(*)(double, int32_t, double)>();

    // Analytic: f_n(x) = 0.99^n * x + 0.5 * (1 - 0.99^n) * x^2
    //           f'_n(x) = 0.99^n + (1 - 0.99^n) * x
    const double xv = 1.75;
    for (int32_t iters : {0, 1, 15, 16, 17, 100, 500, 2000}) {
        const double p = std::pow(0.99, static_cast<double>(iters));
        const double expected_g = p + (1.0 - p) * xv;
        CHECK(approx(g_fn(xv, iters, 1.0), expected_g, 1e-8));
    }
}

TEST_CASE("MIR AD: build_hvp helper produces exact second-order derivatives") {
    Module mod("ad_build_hvp");
    // f(x) = x^4 + 2*x^2
    Function* fn = mod.create_function("quartic", Type::f64(), {Type::f64()});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    Value* x = b.add_block_param(entry, Type::f64());
    Value* x2 = b.build_mul(x, x);
    Value* x4 = b.build_mul(x2, x2);
    b.build_ret(b.build_add(x4, b.build_mul(b.build_fconst_f64(2.0), x2)));
    fn->rebuild_cfg_predecessors();

    AdResult hvp = build_hvp(mod, *fn);
    if (!hvp.ok) std::cerr << "build_hvp diag: " << hvp.diagnostic << "\n";
    REQUIRE(hvp.ok);

    Interpreter interp;
    const double xv = 2.5, vv = 0.4;
    // f''(x) = 12*x^2 + 4 => H*v = (12*6.25 + 4) * 0.4 = 79 * 0.4 = 31.6
    // build_hvp signature for single scalar: (x, adj_ret, dx) -> d(df/dx)
    double got = interp.run(*hvp.diff_fn, {
        RuntimeValue::from_f64(xv), RuntimeValue::from_f64(1.0), RuntimeValue::from_f64(vv)
    }).as_f64();
    CHECK(approx(got, (12.0 * xv * xv + 4.0) * vv, 1e-9));
}

TEST_CASE("MIR AD: loop body values used after the loop, both branch orders") {
    // do { t = acc * x; acc = t + 0.1; i++ } while (i < n);
    // then a diamond on t: r = (t > 1) ? t * t + acc * x : acc * x - t
    // `t` and `acc'` are defined in the loop body and used after it, so the reverse pass
    // needs their values from the final iteration, and must reverse the post-loop
    // blocks before the loop.
    for (bool exit_first : {false, true}) {
        Module mod("ad_loop_escape");
        Function* fn = mod.create_function("escape", Type::f64(), {Type::f64(), Type::i32()});
        Builder b(mod);
        b.set_function(fn);
        BasicBlock* entry = b.append_block("entry");
        BasicBlock* body = b.append_block("body");
        BasicBlock* exit_bb = b.append_block("exit");
        BasicBlock* big = b.append_block("big");
        BasicBlock* small = b.append_block("small");
        BasicBlock* merge = b.append_block("merge");
        Value* x = b.add_block_param(entry, Type::f64());
        Value* n = b.add_block_param(entry, Type::i32());
        Value* i_phi = b.add_block_param(body, Type::i32());
        Value* acc_phi = b.add_block_param(body, Type::f64());
        Value* r = b.add_block_param(merge, Type::f64());

        b.position_at_end(entry);
        b.build_br(body, {b.build_iconst_i32(0), x});

        b.position_at_end(body);
        Value* t = b.build_mul(acc_phi, x);
        Value* acc_next = b.build_add(t, b.build_fconst_f64(0.1));
        Value* i_next = b.build_add(i_phi, b.build_iconst_i32(1));
        if (exit_first) {
            b.build_br_if(b.build_sge(i_next, n), exit_bb, {}, body, {i_next, acc_next});
        } else {
            b.build_br_if(b.build_slt(i_next, n), body, {i_next, acc_next}, exit_bb, {});
        }

        b.position_at_end(exit_bb);
        b.build_br_if(b.build_sgt(t, b.build_fconst_f64(1.0)), big, small);

        b.position_at_end(big);
        b.build_br(merge, {b.build_add(b.build_mul(t, t), b.build_mul(acc_next, x))});

        b.position_at_end(small);
        b.build_br(merge, {b.build_sub(b.build_mul(acc_next, x), t)});

        b.position_at_end(merge);
        b.build_ret(r);
        fn->rebuild_cfg_predecessors();

        AdConfig cfg;
        cfg.active_params = {0};
        cfg.max_loop_tape_iters = 64;
        AdResult jvp = build_jvp(mod, *fn, cfg);
        AdResult vjp = build_vjp(mod, *fn, cfg);
        if (!vjp.ok) std::cerr << "escape VJP diag: " << vjp.diagnostic << "\n";
        REQUIRE(jvp.ok);
        REQUIRE(vjp.ok);

        Interpreter interp;
        interp.set_module(&mod);
        const double h = 1e-6;
        for (double xv : {0.8, 1.3}) {
            for (int32_t iters : {1, 2, 5}) {
                double g = 0.0;
                interp.run(*vjp.diff_fn, {RuntimeValue::from_f64(xv), RuntimeValue::from_i32(iters),
                                          RuntimeValue::from_f64(1.0), RuntimeValue::from_ptr(&g)});
                const double j = interp.run(*jvp.diff_fn, {RuntimeValue::from_f64(xv), RuntimeValue::from_i32(iters),
                                                           RuntimeValue::from_f64(1.0)}).as_f64();
                const double fp = interp.run(*fn, {RuntimeValue::from_f64(xv + h), RuntimeValue::from_i32(iters)}).as_f64();
                const double fm = interp.run(*fn, {RuntimeValue::from_f64(xv - h), RuntimeValue::from_i32(iters)}).as_f64();
                const double fd = (fp - fm) / (2.0 * h);
                CHECK(approx(j, fd, 1e-5));
                CHECK(approx(g, fd, 1e-5));
            }
        }
    }
}
