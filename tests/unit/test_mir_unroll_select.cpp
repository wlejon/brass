#include "test_framework.hpp"
#include <brass/brass.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/mir/printer.hpp>
#include <brass/mir/parser.hpp>
#include <brass/mir/select_opt.hpp>
#include <brass/mir/loop_unroll.hpp>
#include <brass/mir/loop_opt.hpp>
#include <brass/mir/scalar_opt.hpp>
#include <brass/interpreter/interpreter.hpp>
#include <brass/codegen/jit_exec.hpp>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

using namespace brass;

TEST_CASE("Select - Verification and Roundtrip") {
    Module mod("test_select_roundtrip");
    Builder b(mod);

    Function* fn = mod.create_function("test_sel", Type::i64(), {Type::i32(), Type::i64(), Type::i64()});
    b.set_function(fn);

    BasicBlock* entry = b.append_block("entry");
    b.position_at_end(entry);
    Value* c = b.add_block_param(entry, Type::i32());
    Value* t = b.add_block_param(entry, Type::i64());
    Value* f = b.add_block_param(entry, Type::i64());

    Value* sel = b.build_select(c, t, f);
    b.build_ret(sel);

    DiagnosticReporter diag;
    REQUIRE(verify_module(mod, &diag));

    std::string printed = to_string(mod);
    DiagnosticReporter p_diag;
    auto parsed_mod = parse_module(printed, &p_diag);
    if (!parsed_mod || p_diag.has_errors()) {
        std::cerr << "Roundtrip failed!\nPrinted:\n" << printed << "\nDiag:\n" << p_diag.format_all() << "\n";
    }
    REQUIRE(parsed_mod != nullptr);
    REQUIRE(verify_module(*parsed_mod, &p_diag));
}

TEST_CASE("Select - JIT Branchless Execution (i64 & f64)") {
    Module mod("test_select_exec");
    Builder b(mod);

    Function* fn_i64 = mod.create_function("sel_i64", Type::i64(), {Type::i64(), Type::i64(), Type::i64()});
    b.set_function(fn_i64);
    BasicBlock* entry_i = b.append_block("entry");
    b.position_at_end(entry_i);
    Value* cond_val = b.add_block_param(entry_i, Type::i64());
    Value* t_val = b.add_block_param(entry_i, Type::i64());
    Value* f_val = b.add_block_param(entry_i, Type::i64());
    Value* cmp_i = b.build_slt(cond_val, b.build_iconst_i64(10));
    Value* res_i = b.build_select(cmp_i, t_val, f_val);
    b.build_ret(res_i);

    Function* fn_f64 = mod.create_function("sel_f64", Type::f64(), {Type::f64(), Type::f64(), Type::f64()});
    b.set_function(fn_f64);
    BasicBlock* entry_f = b.append_block("entry");
    b.position_at_end(entry_f);
    Value* fcond = b.add_block_param(entry_f, Type::f64());
    Value* ft = b.add_block_param(entry_f, Type::f64());
    Value* ff = b.add_block_param(entry_f, Type::f64());
    Value* cmp_f = b.build_slt(fcond, b.build_fconst_f64(0.0));
    Value* res_f = b.build_select(cmp_f, ft, ff);
    b.build_ret(res_f);

    codegen::JitExecutionEngine jit(Target::host());
    REQUIRE(jit.compile_and_load(mod));

    auto ptr_i = jit.get_function_ptr<int64_t(*)(int64_t, int64_t, int64_t)>("sel_i64");
    REQUIRE(ptr_i != nullptr);
    CHECK_EQ(ptr_i(5, 100, 200), 100);
    CHECK_EQ(ptr_i(15, 100, 200), 200);

    auto ptr_f = jit.get_function_ptr<double(*)(double, double, double)>("sel_f64");
    REQUIRE(ptr_f != nullptr);
    CHECK_EQ(ptr_f(-2.5, 3.14, 2.71), 3.14);
    CHECK_EQ(ptr_f(2.5, 3.14, 2.71), 2.71);
}

TEST_CASE("Diamond to Select - Optimization Pass Transformation") {
    Module mod("test_diamond_opt");
    Builder b(mod);

    Function* fn = mod.create_function("abs_diff", Type::i64(), {Type::i64(), Type::i64()});
    b.set_function(fn);

    BasicBlock* entry = b.append_block("entry");
    BasicBlock* bb_then = b.create_block("bb_then");
    BasicBlock* bb_else = b.create_block("bb_else");
    BasicBlock* bb_join = b.create_block("bb_join");

    b.position_at_end(entry);
    Value* x = b.add_block_param(entry, Type::i64());
    Value* y = b.add_block_param(entry, Type::i64());
    Value* is_gt = b.build_sgt(x, y);
    b.build_br_if(is_gt, bb_then, {}, bb_else, {});

    fn->append_block(bb_then);
    b.position_at_end(bb_then);
    Value* d_pos = b.build_sub(x, y);
    b.build_br(bb_join, {d_pos});

    fn->append_block(bb_else);
    b.position_at_end(bb_else);
    Value* d_neg = b.build_sub(y, x);
    b.build_br(bb_join, {d_neg});

    fn->append_block(bb_join);
    b.position_at_end(bb_join);
    Value* diff = b.add_block_param(bb_join, Type::i64());
    b.build_ret(diff);

    fn->rebuild_cfg_predecessors();

    CHECK_EQ(fn->block_count(), 4);
    bool changed = simplify_cfg_diamonds(*fn);
    CHECK(changed);
    CHECK_EQ(fn->block_count(), 2);

    DiagnosticReporter diag;
    REQUIRE(verify_module(mod, &diag));

    codegen::JitExecutionEngine jit(Target::host());
    REQUIRE(jit.compile_and_load(mod));
    auto abs_diff_fn = jit.get_function_ptr<int64_t(*)(int64_t, int64_t)>("abs_diff");
    REQUIRE(abs_diff_fn != nullptr);

    CHECK_EQ(abs_diff_fn(10, 4), 6);
    CHECK_EQ(abs_diff_fn(4, 10), 6);
    CHECK_EQ(abs_diff_fn(7, 7), 0);
}

// Fuzz seed 3594: %s2 adds the running value of the other accumulator %s1.
// Jamming split %s1 into partial sums, so %s2 summed partials instead of
// prefix sums. An accumulator read by anything but its own update is not a
// reduction; the loop must keep its answer.
TEST_CASE("Loop Unrolling - an accumulator read by another reduction is not jammed") {
    const char* text = R"(
module @unroll_cross_reduction

func @f(%n: i64) -> i64 {
entry:
  %zero = iconst.i64 0
  %one = iconst.i64 1
  %sh = iconst.i64 28
  %k = iconst.i64 1099511628211
  %init2 = iconst.i64 4398046511103
  br hdr(%zero, %n, %init2)

hdr(%i: i64, %s1: i64, %s2: i64):
  %c = slt.i64 %i, %n
  br_if %c, body, exit

body:
  %t = shl.i64 %i, %sh
  %s1n = add.i64 %s1, %t
  %s2n = add.i64 %s2, %s1
  %in = add.i64 %i, %one
  br hdr(%in, %s1n, %s2n)

exit:
  %m = mul.i64 %s1, %k
  %r = xor.i64 %m, %s2
  ret %r
}
)";
    DiagnosticReporter diag;
    auto mod = parse_module(text, &diag);
    REQUIRE(mod != nullptr);
    Function* fn = mod->get_function("f");
    REQUIRE(fn != nullptr);

    const std::vector<int64_t> inputs = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 14};
    std::vector<int64_t> expected;
    {
        Interpreter interp;
        for (int64_t n : inputs) expected.push_back(interp.run(*fn, {RuntimeValue::from_i64(n)}).as_i64());
    }

    DominatorTree dom(*fn);
    loop_unroll_pass(*fn, dom, LoopUnrollOptions{});
    DiagnosticReporter vdiag;
    REQUIRE(verify_module(*mod, &vdiag));

    Interpreter interp;
    for (size_t i = 0; i < inputs.size(); ++i) {
        CHECK_EQ(interp.run(*fn, {RuntimeValue::from_i64(inputs[i])}).as_i64(), expected[i]);
    }
}

// A value the header computes and only code after the loop reads (GVN merges
// an after-loop computation with the header's equal one): the unrolled loop
// runs other headers, so the loop is left as it is.
TEST_CASE("Loop Unrolling - a header value read after the loop keeps the loop whole") {
    const char* text = R"(
module @unroll_header_value

func @f(%n: i64, %x: i64) -> i64 {
entry:
  %zero = iconst.i64 0
  %one = iconst.i64 1
  br hdr(%zero)

hdr(%i: i64):
  %d = add.i64 %i, %x
  %c = slt.i64 %i, %n
  br_if %c, body, exit

body:
  %in = add.i64 %i, %one
  br hdr(%in)

exit:
  %r = xor.i64 %d, %n
  ret %r
}
)";
    DiagnosticReporter diag;
    auto mod = parse_module(text, &diag);
    REQUIRE(mod != nullptr);
    Function* fn = mod->get_function("f");
    REQUIRE(fn != nullptr);

    const std::vector<int64_t> inputs = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 14};
    std::vector<int64_t> expected;
    {
        Interpreter interp;
        for (int64_t n : inputs) {
            expected.push_back(interp.run(*fn, {RuntimeValue::from_i64(n), RuntimeValue::from_i64(100)}).as_i64());
        }
    }

    DominatorTree dom(*fn);
    loop_unroll_pass(*fn, dom, LoopUnrollOptions{});
    DiagnosticReporter vdiag;
    REQUIRE(verify_module(*mod, &vdiag));

    Interpreter interp;
    for (size_t i = 0; i < inputs.size(); ++i) {
        CHECK_EQ(interp.run(*fn, {RuntimeValue::from_i64(inputs[i]), RuntimeValue::from_i64(100)}).as_i64(), expected[i]);
    }
}

TEST_CASE("Loop Unrolling - Reduction Accumulator with Remainder Loops (i64 & f64)") {
    // 1. Integer reduction unrolling (default ON)
    {
        Module mod("test_unroll_reduction_i64");
        Builder b(mod);

        Function* fn = mod.create_function("sum_array_i64", Type::i64(), {Type::ptr(), Type::i64()});
        b.set_function(fn);

        BasicBlock* entry = b.append_block("entry");
        Value* arr = b.add_block_param(entry, Type::ptr());
        Value* n = b.add_block_param(entry, Type::i64());

        BasicBlock* loop_hdr = b.create_block("loop_hdr");
        BasicBlock* loop_body = b.create_block("loop_body");
        BasicBlock* exit_bb = b.create_block("exit");

        Value* zero_i = b.build_iconst_i64(0);
        Value* one = b.build_iconst_i64(1);
        b.build_br(loop_hdr, {zero_i, zero_i});

        fn->append_block(loop_hdr);
        b.position_at_end(loop_hdr);
        Value* i = b.add_block_param(loop_hdr, Type::i64());
        Value* acc = b.add_block_param(loop_hdr, Type::i64());
        Value* cond = b.build_slt(i, n);
        b.build_br_if(cond, loop_body, {}, exit_bb, {acc});

        fn->append_block(loop_body);
        b.position_at_end(loop_body);
        Value* elem = b.build_load_indexed(Type::i64(), arr, i, 8, 0);
        Value* next_acc = b.build_add(acc, elem);
        Value* next_i = b.build_add(i, one);
        b.build_br(loop_hdr, {next_i, next_acc});

        fn->append_block(exit_bb);
        b.position_at_end(exit_bb);
        Value* res = b.add_block_param(exit_bb, Type::i64());
        b.build_ret(res);

        fn->rebuild_cfg_predecessors();

        bool changed = optimize_function_loops(*fn);
        CHECK(changed);

        DiagnosticReporter diag;
        REQUIRE(verify_module(mod, &diag));

        codegen::JitExecutionEngine jit(Target::host());
        REQUIRE(jit.compile_and_load(mod));
        auto sum_fn = jit.get_function_ptr<int64_t(*)(const int64_t*, int64_t)>("sum_array_i64");
        REQUIRE(sum_fn != nullptr);

        for (int64_t count : {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 64, 100}) {
            std::vector<int64_t> vals(static_cast<size_t>(count + 4));
            int64_t expected = 0;
            for (size_t k = 0; k < static_cast<size_t>(count); ++k) {
                vals[k] = static_cast<int64_t>(k + 1) * 3;
                expected += vals[k];
            }

            int64_t got = sum_fn(vals.data(), count);
            CHECK_EQ(got, expected);
        }
    }

    // 2. Float reduction unrolling (flagged opt-in)
    {
        Module mod("test_unroll_reduction_f64");
        mod.set_allow_fp_reassociation(true);
        Builder b(mod);

        Function* fn = mod.create_function("sum_array_f64", Type::f64(), {Type::ptr(), Type::i64()});
        fn->set_allow_fp_reassociation(true);
        b.set_function(fn);

        BasicBlock* entry = b.append_block("entry");
        Value* arr = b.add_block_param(entry, Type::ptr());
        Value* n = b.add_block_param(entry, Type::i64());

        BasicBlock* loop_hdr = b.create_block("loop_hdr");
        BasicBlock* loop_body = b.create_block("loop_body");
        BasicBlock* exit_bb = b.create_block("exit");

        Value* zero_i = b.build_iconst_i64(0);
        Value* zero_f = b.build_fconst_f64(0.0);
        Value* one = b.build_iconst_i64(1);
        b.build_br(loop_hdr, {zero_i, zero_f});

        fn->append_block(loop_hdr);
        b.position_at_end(loop_hdr);
        Value* i = b.add_block_param(loop_hdr, Type::i64());
        Value* acc = b.add_block_param(loop_hdr, Type::f64());
        Value* cond = b.build_slt(i, n);
        b.build_br_if(cond, loop_body, {}, exit_bb, {acc});

        fn->append_block(loop_body);
        b.position_at_end(loop_body);
        Value* elem = b.build_load_indexed(Type::f64(), arr, i, 8, 0);
        Value* next_acc = b.build_add(acc, elem);
        Value* next_i = b.build_add(i, one);
        b.build_br(loop_hdr, {next_i, next_acc});

        fn->append_block(exit_bb);
        b.position_at_end(exit_bb);
        Value* res = b.add_block_param(exit_bb, Type::f64());
        b.build_ret(res);

        fn->rebuild_cfg_predecessors();

        LoopOptOptions opts;
        opts.enable_fp_reassociation = true;
        bool changed = optimize_function_loops(*fn, opts);
        CHECK(changed);

        DiagnosticReporter diag;
        REQUIRE(verify_module(mod, &diag));

        codegen::JitExecutionEngine jit(Target::host());
        REQUIRE(jit.compile_and_load(mod));
        auto sum_fn = jit.get_function_ptr<double(*)(const double*, int64_t)>("sum_array_f64");
        REQUIRE(sum_fn != nullptr);

        for (int64_t count : {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 64, 100}) {
            std::vector<double> vals(static_cast<size_t>(count + 4));
            double expected = 0.0;
            for (size_t k = 0; k < static_cast<size_t>(count); ++k) {
                vals[k] = static_cast<double>(k + 1) * 1.5;
                expected += vals[k];
            }

            double got = sum_fn(vals.data(), count);
            CHECK(std::abs(got - expected) < 1e-9);
        }
    }
}

TEST_CASE("Diamond to Select - Rejects sdiv/smod by -1, derived gcrefs, and resume_points") {
    // 1. sdiv / smod by -1 must not be speculatively hoisted (traps on INT_MIN / -1)
    {
        Module mod("test_diamond_sdiv_neg1");
        Builder b(mod);
        Function* fn = mod.create_function("sdiv_neg1", Type::i32(), {Type::i32(), Type::i32()});
        b.set_function(fn);
        BasicBlock* entry = b.append_block("entry");
        BasicBlock* bb_then = b.append_block("bb_then");
        BasicBlock* bb_else = b.append_block("bb_else");
        BasicBlock* bb_join = b.append_block("bb_join");

        b.position_at_end(entry);
        Value* cond = b.add_block_param(entry, Type::i32());
        Value* x = b.add_block_param(entry, Type::i32());
        b.build_br_if(cond, bb_then, {}, bb_else, {});

        b.position_at_end(bb_then);
        Value* q = b.build_sdiv(x, b.build_iconst_i32(-1));
        b.build_br(bb_join, {q});

        b.position_at_end(bb_else);
        b.build_br(bb_join, {b.build_iconst_i32(0)});

        b.position_at_end(bb_join);
        Value* res = b.add_block_param(bb_join, Type::i32());
        b.build_ret(res);

        fn->rebuild_cfg_predecessors();
        CHECK(!simplify_cfg_diamonds(*fn));
        CHECK_EQ(fn->blocks().size(), size_t{4});
    }

    // 2. Derived gcref in diamond arm must not be hoisted into a select across blocks
    {
        Module mod("test_diamond_derived_gcref");
        Builder b(mod);
        Function* fn = mod.create_function("derived_gcref_diamond", Type::i64(), {Type::i32(), Type::gcref()});
        b.set_function(fn);
        BasicBlock* entry = b.append_block("entry");
        BasicBlock* bb_then = b.append_block("bb_then");
        BasicBlock* bb_else = b.append_block("bb_else");
        BasicBlock* bb_join = b.append_block("bb_join");

        b.position_at_end(entry);
        Value* cond = b.add_block_param(entry, Type::i32());
        Value* obj = b.add_block_param(entry, Type::gcref());
        b.build_br_if(cond, bb_then, {}, bb_else, {});

        b.position_at_end(bb_then);
        Value* derived = b.build_add(obj, b.build_iconst_i64(8));
        Value* eq_null = b.build_eq(derived, obj);
        b.build_br(bb_join, {b.build_zext_i64(eq_null)});

        b.position_at_end(bb_else);
        b.build_br(bb_join, {b.build_iconst_i64(0)});

        b.position_at_end(bb_join);
        Value* res = b.add_block_param(bb_join, Type::i64());
        b.build_ret(res);

        fn->rebuild_cfg_predecessors();
        CHECK(!simplify_cfg_diamonds(*fn));
        CHECK_EQ(fn->blocks().size(), size_t{4});
    }

    // 3. Diamond arm registered in fn.resume_points() must not be deleted
    {
        Module mod("test_diamond_resume_point");
        Builder b(mod);
        Function* fn = mod.create_function("resume_diamond", Type::i64(), {Type::i32(), Type::i64()});
        b.set_function(fn);
        BasicBlock* entry = b.append_block("entry");
        BasicBlock* bb_then = b.append_block("bb_then");
        BasicBlock* bb_else = b.append_block("bb_else");
        BasicBlock* bb_join = b.append_block("bb_join");

        b.position_at_end(entry);
        Value* cond = b.add_block_param(entry, Type::i32());
        Value* x = b.add_block_param(entry, Type::i64());
        b.build_br_if(cond, bb_then, {}, bb_else, {});

        b.position_at_end(bb_then);
        Value* v1 = b.build_add(x, b.build_iconst_i64(1));
        b.build_br(bb_join, {v1});

        b.position_at_end(bb_else);
        Value* v2 = b.build_add(x, b.build_iconst_i64(2));
        b.build_br(bb_join, {v2});

        b.position_at_end(bb_join);
        Value* res = b.add_block_param(bb_join, Type::i64());
        b.build_ret(res);

        fn->add_resume_point(0, bb_then);
        fn->rebuild_cfg_predecessors();
        CHECK(!simplify_cfg_diamonds(*fn));
        CHECK_EQ(fn->blocks().size(), size_t{4});
    }

    // 4. A diamond with a cold arm stays a branch: the select would compute
    // the arm the front end says is almost never taken on every pass.
    {
        Module mod("test_diamond_cold_arm");
        Builder b(mod);
        Function* fn = mod.create_function("cold_diamond", Type::i64(), {Type::i32(), Type::i64()});
        b.set_function(fn);
        BasicBlock* entry = b.append_block("entry");
        BasicBlock* bb_then = b.append_block("bb_then");
        BasicBlock* bb_else = b.append_block("bb_else");
        BasicBlock* bb_join = b.append_block("bb_join");

        b.position_at_end(entry);
        Value* cond = b.add_block_param(entry, Type::i32());
        Value* x = b.add_block_param(entry, Type::i64());
        b.build_br_if(cond, bb_then, {}, bb_else, {});

        b.position_at_end(bb_then);
        Value* v1 = b.build_add(x, b.build_iconst_i64(1));
        b.build_br(bb_join, {v1});

        b.position_at_end(bb_else);
        Value* v2 = b.build_add(x, b.build_iconst_i64(2));
        b.build_br(bb_join, {v2});

        b.position_at_end(bb_join);
        Value* res = b.add_block_param(bb_join, Type::i64());
        b.build_ret(res);

        bb_else->set_cold();
        fn->rebuild_cfg_predecessors();
        CHECK(!simplify_cfg_diamonds(*fn));
        CHECK_EQ(fn->blocks().size(), size_t{4});
        bb_else->set_cold(false);
        CHECK(simplify_cfg_diamonds(*fn));
    }
}

TEST_CASE("Diamond to Select - Boolean 1/0 diamonds from comparison omit select") {
    Module mod("test_diamond_bool");
    Builder b(mod);
    Function* fn = mod.create_function("bool_diamond", Type::i32(), {Type::i32(), Type::i32()});
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* t0 = b.append_block("t0");
    BasicBlock* f0 = b.append_block("f0");
    BasicBlock* j0 = b.append_block("j0");
    BasicBlock* t1 = b.append_block("t1");
    BasicBlock* f1 = b.append_block("f1");
    BasicBlock* j1 = b.append_block("j1");

    b.position_at_end(entry);
    Value* x = b.add_block_param(entry, Type::i32());
    Value* y = b.add_block_param(entry, Type::i32());
    Value* c0 = b.build_ult(x, y);
    b.build_br_if(c0, t0, {}, f0, {});

    b.position_at_end(t0);
    b.build_br(j0, {b.build_iconst_i32(1)});
    b.position_at_end(f0);
    b.build_br(j0, {b.build_iconst_i32(0)});

    b.position_at_end(j0);
    Value* p0 = b.add_block_param(j0, Type::i32());
    Value* c1 = b.build_sgt(x, y);
    b.build_br_if(c1, t1, {}, f1, {});

    b.position_at_end(t1);
    b.build_br(j1, {b.build_iconst_i32(0)});
    b.position_at_end(f1);
    b.build_br(j1, {b.build_iconst_i32(1)});

    b.position_at_end(j1);
    Value* p1 = b.add_block_param(j1, Type::i32());
    b.build_ret(b.build_add(p0, p1));

    fn->rebuild_cfg_predecessors();
    CHECK(simplify_cfg_diamonds(*fn));
    CHECK(verify_function(*fn));
    for (const BasicBlock* bb : fn->blocks()) {
        for (const Instruction* inst : *bb) {
            CHECK(inst->opcode() != Opcode::select);
        }
    }
}

TEST_CASE("Loop Unrolling - tight store-free loop-carried hash with dynamic limit") {
    const char* text = R"(
module @unroll_dynamic_carried

func @hash_loop(%n: i32) -> i32 {
entry:
  %zero = iconst.i32 0
  %one = iconst.i32 1
  %init = iconst.i32 -1
  %sh = iconst.i32 8
  %mask = iconst.i32 255
  br hdr(%zero, %init)

hdr(%i: i32, %h: i32):
  %c = slt.i32 %i, %n
  br_if %c, body, exit(%h)

body:
  %x = xor.i32 %h, %i
  %m = and.i32 %x, %mask
  %s = lshr.i32 %h, %sh
  %hn = xor.i32 %s, %m
  %in = add.i32 %i, %one
  br hdr(%in, %hn)

exit(%out: i32):
  ret %out
}
)";
    DiagnosticReporter diag;
    auto mod = parse_module(text, &diag);
    REQUIRE(mod != nullptr);
    Function* fn = mod->get_function("hash_loop");
    REQUIRE(fn != nullptr);

    const std::vector<int32_t> inputs = {-1, 0, 1, 2, 3, 4, 5, 7, 8, 13, 17};
    std::vector<int32_t> expected;
    {
        Interpreter interp;
        for (int32_t n : inputs) expected.push_back(interp.run(*fn, {RuntimeValue::from_i32(n)}).as_i32());
    }

    DominatorTree dom(*fn);
    CHECK(loop_unroll_pass(*fn, dom, LoopUnrollOptions{}));
    DiagnosticReporter vdiag;
    REQUIRE(verify_module(*mod, &vdiag));

    bool has_unroll = false;
    for (const BasicBlock* bb : fn->blocks()) {
        if (bb && bb->name().find("_unroll_hdr") != std::string_view::npos) has_unroll = true;
    }
    CHECK(has_unroll);

    Interpreter interp;
    for (size_t i = 0; i < inputs.size(); ++i) {
        CHECK_EQ(interp.run(*fn, {RuntimeValue::from_i32(inputs[i])}).as_i32(), expected[i]);
    }
}

TEST_CASE("ScalarOpt - f64 mul by 2.0 folds to add with IEEE-754 bit exactness") {
    const char* text = R"(
module @mul_two_exact

func @dbl(%x: f64) -> f64 {
entry:
  %two = fconst.f64 2.0
  %r = mul.f64 %x, %two
  ret %r
}
)";
    DiagnosticReporter diag;
    auto mod = parse_module(text, &diag);
    REQUIRE(mod != nullptr);
    Function* fn = mod->get_function("dbl");
    REQUIRE(fn != nullptr);

    CHECK(fold_constants(*fn));
    DiagnosticReporter vdiag;
    REQUIRE(verify_module(*mod, &vdiag));

    bool has_add = false;
    bool has_mul = false;
    for (const BasicBlock* bb : fn->blocks()) {
        for (const Instruction* inst : *bb) {
            if (inst->opcode() == Opcode::add) has_add = true;
            if (inst->opcode() == Opcode::mul) has_mul = true;
        }
    }
    CHECK(has_add);
    CHECK_FALSE(has_mul);

    Interpreter interp;
    const double vals[] = {0.0, -0.0, 1.5, -3.25, std::numeric_limits<double>::denorm_min(),
                           std::numeric_limits<double>::max(), std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()};
    for (double v : vals) {
        const double got = interp.run(*fn, {RuntimeValue::from_f64(v)}).as_f64();
        const double want = v * 2.0;
        if (std::isnan(want)) {
            CHECK(std::isnan(got));
        } else {
            uint64_t gb = 0, wb = 0;
            std::memcpy(&gb, &got, sizeof(gb));
            std::memcpy(&wb, &want, sizeof(wb));
            CHECK_EQ(gb, wb);
        }
    }
}

TEST_CASE("SelectOpt - matching load diamond if-converts address without speculative load") {
    const char* text = R"(
module @load_diamond

func @pick(%cond: i32, %a: i64, %b: i64) -> i64 {
entry:
  %c40 = iconst.i64 40
  %c48 = iconst.i64 48
  br_if %cond, left, right

left:
  %pa = add.i64 %a, %c40
  %va = load.i64 %pa
  br join(%va)

right:
  %pb = add.i64 %b, %c48
  %vb = load.i64 %pb
  br join(%vb)

join(%res: i64):
  ret %res
}
)";
    DiagnosticReporter diag;
    auto mod = parse_module(text, &diag);
    REQUIRE(mod != nullptr);
    Function* fn = mod->get_function("pick");
    REQUIRE(fn != nullptr);

    fn->rebuild_cfg_predecessors();
    CHECK(simplify_cfg_diamonds(*fn));
    DiagnosticReporter vdiag;
    REQUIRE(verify_module(*mod, &vdiag));

    int loads = 0;
    int selects = 0;
    for (const BasicBlock* bb : fn->blocks()) {
        for (const Instruction* inst : *bb) {
            if (inst->opcode() == Opcode::load) ++loads;
            if (inst->opcode() == Opcode::select) ++selects;
        }
    }
    CHECK_EQ(loads, 1);
    CHECK_EQ(selects, 1);

    // Passing 0 (null) on the untaken arm proves the transformed code never
    // speculatively dereferences the untaken address.
    alignas(8) int64_t buf[8] = {0, 0, 0, 0, 0, 111, 222, 0};
    const int64_t base = reinterpret_cast<int64_t>(buf);
    Interpreter interp;
    CHECK_EQ(interp.run(*fn, {RuntimeValue::from_i32(1), RuntimeValue::from_i64(base), RuntimeValue::from_i64(0)}).as_i64(), 111);
    CHECK_EQ(interp.run(*fn, {RuntimeValue::from_i32(0), RuntimeValue::from_i64(0), RuntimeValue::from_i64(base)}).as_i64(), 222);
}
