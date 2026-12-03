#include "test_framework.hpp"
#include <brass/brass.hpp>
#include <brass/codegen/emit_context.hpp>
#include <brass/codegen/linear_scan.hpp>
#include <brass/codegen/live_range.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/target/x64/x64_isel.hpp>
#include <cstdint>
#include <memory>

using namespace brass;
using namespace brass::codegen;

namespace {

CompilationResult compile_fn_x64(Function& fn) {
    fn.rebuild_cfg_predecessors();
    REQUIRE(verify_function(fn));
    brass::x64::X64ISel isel(Target::x64_linux(), CallingConvention::sysv64());
    auto lir = isel.lower(fn);
    REQUIRE(lir != nullptr);
    lir->sort_blocks_rpo();
    LivenessAnalysis liveness(*lir);
    liveness.run();
    LinearScanAllocator regalloc(*lir, liveness, CallingConvention::sysv64());
    regalloc.allocate();
    return compile_lir_to_x64(*lir, Target::x64_linux());
}

bool contains_bytes(const std::vector<uint8_t>& buf, uint8_t b0, uint8_t b1) {
    for (size_t i = 0; i + 1 < buf.size(); ++i) {
        if (buf[i] == b0 && buf[i + 1] == b1) return true;
    }
    return false;
}

bool contains_byte(const std::vector<uint8_t>& buf, uint8_t b) {
    for (uint8_t x : buf) {
        if (x == b) return true;
    }
    return false;
}

int64_t helper_mul3_add(int64_t a, int64_t b) {
    return a * 3 + b;
}

} // namespace

TEST_CASE("x64 tail call - direct tail call promotes frame-less wrapper to leaf jmp") {
    Module mod("tc_direct");
    Function* add1 = mod.create_function("add1", Type::i64(), {Type::i64()});
    {
        Builder b(mod);
        b.set_function(add1);
        BasicBlock* entry = b.append_block("entry");
        Value* x = b.add_block_param(entry, Type::i64());
        b.build_ret(b.build_add(x, b.build_iconst_i64(1)));
    }

    Function* wrap = mod.create_function("wrap", Type::i64(), {Type::i64()});
    wrap->set_allow_tail_calls(true);
    {
        Builder b(mod);
        b.set_function(wrap);
        BasicBlock* entry = b.append_block("entry");
        Value* x = b.add_block_param(entry, Type::i64());
        b.build_ret(b.build_call("add1", Type::i64(), {b.build_add(x, b.build_iconst_i64(10))}));
    }

    CompilationResult res = compile_fn_x64(*wrap);
    CHECK(res.frame_info.is_leaf);
    const auto& bytes = res.code_buffer.bytes();
    CHECK_FALSE(bytes.empty());
    CHECK_NE(bytes[0], uint8_t{0x55}); // no push rbp
    CHECK(contains_byte(bytes, uint8_t{0xE9})); // jmp rel32
    CHECK_NE(bytes.back(), uint8_t{0xC3}); // no ret

    // Deep self-recursive tail call (600,000 steps would exceed default 8MB stack if non-tail)
    Function* sum_down = mod.create_function("sum_down", Type::i64(), {Type::i64(), Type::i64()});
    sum_down->set_allow_tail_calls(true);
    {
        Builder b(mod);
        b.set_function(sum_down);
        BasicBlock* entry = b.append_block("entry");
        Value* n = b.add_block_param(entry, Type::i64());
        Value* acc = b.add_block_param(entry, Type::i64());
        BasicBlock* done = b.append_block("done");
        BasicBlock* rec = b.append_block("rec");

        b.position_at_end(entry);
        Value* is_zero = b.build_eq(n, b.build_iconst_i64(0));
        b.build_br_if(is_zero, done, rec);

        b.position_at_end(done);
        b.build_ret(acc);

        b.position_at_end(rec);
        Value* n1 = b.build_sub(n, b.build_iconst_i64(1));
        Value* acc1 = b.build_add(acc, n);
        b.build_ret(b.build_call("sum_down", Type::i64(), {n1, acc1}));
    }

    CompilationResult sum_res = compile_fn_x64(*sum_down);
    CHECK(sum_res.frame_info.is_leaf);

    REQUIRE(verify_module(mod));
    JitExecutionEngine jit;
    REQUIRE(jit.compile_and_load(mod));
    auto wfn = jit.get_function_ptr<int64_t (*)(int64_t)>("wrap");
    auto sfn = jit.get_function_ptr<int64_t (*)(int64_t, int64_t)>("sum_down");
    REQUIRE(wfn != nullptr);
    REQUIRE(sfn != nullptr);
    CHECK_EQ(wfn(31), int64_t{42});
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_WIN32)
    // Only x64 SysV code makes tail calls; the host JIT on Windows compiles for
    // the Windows x64 convention, and on an arm64 host for AArch64, which emits
    // no tail calls: there 600,000 real frames overflow the stack.
    CHECK_EQ(sfn(600000, 0), int64_t{180000300000LL});
#else
    CHECK_EQ(sfn(1000, 0), int64_t{500500});
#endif
}

TEST_CASE("x64 tail call - call_indirect in leaf and non-leaf callee-saved reg") {
    Module mod("tc_indirect");
    Function* bump = mod.create_function("bump", Type::i64(), {Type::i64()});
    {
        Builder b(mod);
        b.set_function(bump);
        BasicBlock* entry = b.append_block("entry");
        Value* x = b.add_block_param(entry, Type::i64());
        b.build_ret(b.build_add(x, b.build_iconst_i64(5)));
    }

    Function* leaf_ind = mod.create_function("leaf_ind", Type::i64(), {Type::ptr(), Type::i64()});
    leaf_ind->set_allow_tail_calls(true);
    {
        Builder b(mod);
        b.set_function(leaf_ind);
        BasicBlock* entry = b.append_block("entry");
        Value* target = b.add_block_param(entry, Type::ptr());
        Value* x = b.add_block_param(entry, Type::i64());
        b.build_ret(b.build_call_indirect(target, Type::i64(), {x}));
    }

    // Non-leaf caller: keeps `target` and `a` live across an earlier call,
    // forcing callee-saved register restore before tail-jumping through `target`.
    Function* nonleaf_ind =
        mod.create_function("nonleaf_ind", Type::i64(), {Type::ptr(), Type::i64(), Type::i64()});
    nonleaf_ind->set_allow_tail_calls(true);
    {
        Builder b(mod);
        b.set_function(nonleaf_ind);
        BasicBlock* entry = b.append_block("entry");
        Value* target = b.add_block_param(entry, Type::ptr());
        Value* a = b.add_block_param(entry, Type::i64());
        Value* c = b.add_block_param(entry, Type::i64());
        Value* first = b.build_call("bump", Type::i64(), {a});
        Value* combined = b.build_add(first, c);
        b.build_ret(b.build_call_indirect(target, Type::i64(), {a, combined}));
    }

    CompilationResult leaf_res = compile_fn_x64(*leaf_ind);
    CHECK_FALSE(leaf_res.frame_info.has_calls);
    CHECK_NE(leaf_res.code_buffer.bytes().back(), uint8_t{0xC3});

    // LIR CallIndirect targeting volatile R11 promotes to a true leaf `jmp r11`.
    {
        LirFunction lir_ind;
        lir_ind.name = "lir_leaf_ind";
        lir_ind.calling_conv = CallingConvention::sysv64();
        lir_ind.return_type = Type::i64();
        lir_ind.allow_tail_calls = true;
        lir_ind.frame.has_calls = true;
        LirBlock* bb = lir_ind.create_block("entry");
        auto call = std::make_unique<LirInst>(LirOpcode::CallIndirect);
        call->clobbered_gprs = 0xFFu;
        call->add_use(LirOperand::preg_gpr(x64::GPR::R11, 8), FixedConstraint::gpr(x64::GPR::R11));
        call->add_def(LirOperand::preg_gpr(x64::GPR::RAX, 8), FixedConstraint::gpr(x64::GPR::RAX));
        bb->append_inst(std::move(call));
        auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
        ret->add_use(LirOperand::preg_gpr(x64::GPR::RAX, 8), FixedConstraint::gpr(x64::GPR::RAX));
        bb->append_inst(std::move(ret));

        CompilationResult r = compile_lir_to_x64(lir_ind, Target::x64_linux());
        CHECK(r.frame_info.is_leaf);
        const auto& b = r.code_buffer.bytes();
        CHECK_EQ(b.size(), size_t{3});
        CHECK_EQ(b[0], uint8_t{0x41});
        CHECK_EQ(b[1], uint8_t{0xFF});
        CHECK_EQ(b[2], uint8_t{0xE3});
    }
    CompilationResult nonleaf_res = compile_fn_x64(*nonleaf_ind);
    CHECK_FALSE(nonleaf_res.frame_info.is_leaf);

    REQUIRE(verify_module(mod));
    JitExecutionEngine jit;
    REQUIRE(jit.compile_and_load(mod));
    auto lfn = jit.get_function_ptr<int64_t (*)(const void*, int64_t)>("leaf_ind");
    auto nfn = jit.get_function_ptr<int64_t (*)(const void*, int64_t, int64_t)>("nonleaf_ind");
    auto bfn = jit.get_function_ptr<int64_t (*)(int64_t)>("bump");
    REQUIRE(lfn != nullptr);
    REQUIRE(nfn != nullptr);
    REQUIRE(bfn != nullptr);
    CHECK_EQ(lfn(reinterpret_cast<const void*>(bfn), 37), int64_t{42});
    CHECK_EQ(nfn(reinterpret_cast<const void*>(&helper_mul3_add), 10, 7), int64_t{52});
}

TEST_CASE("x64 tail call - entry_cell emits leaf jmp through cell") {
    LirFunction fn;
    fn.name = "wrapper_cell";
    fn.calling_conv = CallingConvention::sysv64();
    fn.return_type = Type::i64();
    fn.allow_tail_calls = true;
    fn.frame.has_calls = true;
    LirBlock* bb = fn.create_block("entry");
    auto call = std::make_unique<LirInst>(LirOpcode::Call);
    call->callee_symbol = "opt_target";
    call->entry_cell = "cell_sym";
    call->clobbered_gprs = 0xFFu;
    call->add_def(LirOperand::preg_gpr(x64::GPR::RAX, 8), FixedConstraint::gpr(x64::GPR::RAX));
    bb->append_inst(std::move(call));

    auto ret = std::make_unique<LirInst>(LirOpcode::Ret);
    ret->add_use(LirOperand::preg_gpr(x64::GPR::RAX, 8), FixedConstraint::gpr(x64::GPR::RAX));
    bb->append_inst(std::move(ret));

    CompilationResult res = compile_lir_to_x64(fn, Target::x64_linux());
    CHECK(res.frame_info.is_leaf);
    const auto& bytes = res.code_buffer.bytes();
    CHECK(contains_bytes(bytes, uint8_t{0xFF}, uint8_t{0x25}));
    CHECK_FALSE(contains_bytes(bytes, uint8_t{0xFF}, uint8_t{0x15}));
    CHECK(res.safepoints.empty());
    CHECK(res.stack_map.records.empty());
}

TEST_CASE("x64 tail call - guards reject alloca, stack args, and forced_saved_gprs") {
    Module mod("tc_neg");
    mod.set_pinned_tls_register(true);
    Function* sink7 = mod.create_function(
        "sink7", Type::i64(),
        {Type::i64(), Type::i64(), Type::i64(), Type::i64(), Type::i64(), Type::i64(), Type::i64()});
    {
        Builder b(mod);
        b.set_function(sink7);
        BasicBlock* entry = b.append_block("entry");
        Value* s = b.add_block_param(entry, Type::i64());
        for (int i = 1; i < 7; ++i) s = b.build_add(s, b.add_block_param(entry, Type::i64()));
        b.build_ret(s);
    }

    Function* sink1 = mod.create_function("sink1", Type::i64(), {Type::i64()});
    {
        Builder b(mod);
        b.set_function(sink1);
        BasicBlock* entry = b.append_block("entry");
        b.build_ret(b.add_block_param(entry, Type::i64()));
    }

    Function* has_alloca = mod.create_function("has_alloca", Type::i64(), {Type::i64()});
    has_alloca->set_allow_tail_calls(true);
    {
        Builder b(mod);
        b.set_function(has_alloca);
        BasicBlock* entry = b.append_block("entry");
        Value* x = b.add_block_param(entry, Type::i64());
        Value* slot = b.build_alloca(8);
        b.build_store(Type::i64(), slot, 0, x);
        Value* loaded = b.build_load(Type::i64(), slot, 0);
        b.build_ret(b.build_call("sink1", Type::i64(), {loaded}));
    }
    CHECK_FALSE(compile_fn_x64(*has_alloca).frame_info.is_leaf);
    CHECK(compile_fn_x64(*has_alloca).frame_info.has_calls);

    Function* has_stack_args = mod.create_function("has_stack_args", Type::i64(), {Type::i64()});
    has_stack_args->set_allow_tail_calls(true);
    {
        Builder b(mod);
        b.set_function(has_stack_args);
        BasicBlock* entry = b.append_block("entry");
        Value* x = b.add_block_param(entry, Type::i64());
        b.build_ret(b.build_call("sink7", Type::i64(), {x, x, x, x, x, x, x}));
    }
    CompilationResult sa_res = compile_fn_x64(*has_stack_args);
    CHECK_FALSE(sa_res.frame_info.is_leaf);
    CHECK(sa_res.frame_info.has_calls);

    Function* writes_tls = mod.create_function("writes_tls", Type::i64(), {Type::i64()});
    writes_tls->set_allow_tail_calls(true);
    {
        Builder b(mod);
        b.set_function(writes_tls);
        BasicBlock* entry = b.append_block("entry");
        Value* x = b.add_block_param(entry, Type::i64());
        b.build_pinned_tls_write(x);
        b.build_ret(b.build_call("sink1", Type::i64(), {x}));
    }
    CompilationResult tls_res = compile_fn_x64(*writes_tls);
    CHECK_FALSE(tls_res.frame_info.is_leaf);
    CHECK(tls_res.frame_info.has_calls);

    // Default allow_tail_calls() == false must preserve frames (never tail-call).
    Function* default_no_tc = mod.create_function("default_no_tc", Type::i64(), {Type::i64()});
    {
        Builder b(mod);
        b.set_function(default_no_tc);
        BasicBlock* entry = b.append_block("entry");
        Value* x = b.add_block_param(entry, Type::i64());
        b.build_ret(b.build_call("sink1", Type::i64(), {x}));
    }
    CompilationResult def_res = compile_fn_x64(*default_no_tc);
    CHECK_FALSE(def_res.frame_info.is_leaf);
    CHECK(def_res.frame_info.has_calls);

    REQUIRE(verify_module(mod));
    JitExecutionEngine jit;
    REQUIRE(jit.compile_and_load(mod));
    auto afn = jit.get_function_ptr<int64_t (*)(int64_t)>("has_alloca");
    auto sfn = jit.get_function_ptr<int64_t (*)(int64_t)>("has_stack_args");
    REQUIRE(afn != nullptr);
    REQUIRE(sfn != nullptr);
    CHECK_EQ(afn(9), int64_t{9});
    CHECK_EQ(sfn(3), int64_t{21});
}
