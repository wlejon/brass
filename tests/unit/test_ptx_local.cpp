// PTX local arrays (MIR alloca): which state space each load and store gets from the
// provenance of its address. An address made only from a thread's arrays (add, select,
// block parameters) is .local; one that may also be another address is generic, with the
// arrays' addresses cvta.local'd; an address loaded from memory is .global; and an
// array's address stored to memory or passed to a call is refused.

#include "ptx_test_support.hpp"

#include <brass/mir/builder.hpp>
#include <brass/mir/module.hpp>

#include <stdexcept>
#include <string>

using namespace brass;
using ptxtest::emit_checked;
using ptxtest::lower_ok;

namespace {

bool has(const std::string& ptx, const char* s) { return ptx.find(s) != std::string::npos; }

}  // namespace

TEST_CASE("PTX local - an address made only from an alloca is .local") {
    Module mod("loc");
    brass::Function* f = mod.create_function("loc", Type::void_type(), {Type::ptr(), Type::i32()});
    Builder b(mod);
    b.set_function(f);
    BasicBlock* e = b.append_block("entry");
    BasicBlock* loop = b.append_block("loop");
    BasicBlock* done = b.append_block("done");
    b.position_at_end(e);
    Value* out = b.add_block_param(e, Type::ptr());
    Value* n = b.add_block_param(e, Type::i32());
    Value* arr = b.build_alloca(64, 16);
    b.build_store(Type::f32(), arr, 0, b.build_fconst_f32(1.5f));
    b.build_br(loop, {arr, b.build_iconst_i32(0)});

    // A pointer walked along the array through a loop's block parameter.
    b.position_at_end(loop);
    Value* p = b.add_block_param(loop, Type::ptr());
    Value* i = b.add_block_param(loop, Type::i32());
    b.build_store(Type::f32(), p, 4, b.build_load(Type::f32(), p, 0));
    Value* p2 = b.build_add(p, b.build_iconst_i64(4));
    Value* i2 = b.build_add(i, b.build_iconst_i32(1));
    b.build_br_if(b.build_slt(i2, n), loop, {p2, i2}, done, {});

    b.position_at_end(done);
    b.build_store(Type::f32(), out, 0, b.build_load(Type::f32(), arr, 8));
    b.build_ret_void();

    lower_ok(*f);
    const std::string ptx = emit_checked(*f);
    CHECK(has(ptx, ".local .align 16 .b32 lmem_0[16]"));
    CHECK(has(ptx, "ld.local.f32"));
    CHECK(has(ptx, "st.local.f32"));
    CHECK(has(ptx, "st.global.f32"));
    CHECK(!has(ptx, "cvta.local"));
}

TEST_CASE("PTX local - a select of a local and a global address is generic") {
    Module mod("mix");
    brass::Function* f = mod.create_function("mix", Type::void_type(), {Type::ptr(), Type::i32()});
    Builder b(mod);
    b.set_function(f);
    BasicBlock* e = b.append_block("entry");
    b.position_at_end(e);
    Value* g = b.add_block_param(e, Type::ptr());
    Value* c = b.add_block_param(e, Type::i32());
    Value* arr = b.build_alloca(16, 16);
    b.build_store(Type::f32(), arr, 0, b.build_fconst_f32(2.0f));
    Value* either = b.build_select(c, arr, g);
    Value* v = b.build_load(Type::f32(), either, 0);
    b.build_store(Type::f32(), g, 4, v);
    b.build_ret_void();

    lower_ok(*f);
    const std::string ptx = emit_checked(*f);
    // The array's address is made generic, and so are the accesses through it and the select.
    CHECK(has(ptx, "cvta.local.u64"));
    CHECK(has(ptx, "ld.f32"));
    CHECK(has(ptx, "st.f32"));
    CHECK(!has(ptx, "ld.local"));
    CHECK(!has(ptx, "st.local"));
    // The kernel parameter's own access stays .global.
    CHECK(has(ptx, "st.global.f32"));
}

TEST_CASE("PTX local - a block parameter meeting a local and a global address is generic") {
    Module mod("join");
    brass::Function* f = mod.create_function("join", Type::void_type(), {Type::ptr(), Type::i32()});
    Builder b(mod);
    b.set_function(f);
    BasicBlock* e = b.append_block("entry");
    BasicBlock* a = b.append_block("a");
    BasicBlock* bb = b.append_block("b");
    BasicBlock* j = b.append_block("join");
    b.position_at_end(e);
    Value* g = b.add_block_param(e, Type::ptr());
    Value* c = b.add_block_param(e, Type::i32());
    Value* arr = b.build_alloca(16, 16);
    b.build_br_if(c, a, {}, bb, {});
    b.position_at_end(a);
    b.build_br(j, {arr});
    b.position_at_end(bb);
    b.build_br(j, {g});
    b.position_at_end(j);
    Value* p = b.add_block_param(j, Type::ptr());
    b.build_store(Type::i32(), p, 0, b.build_iconst_i32(7));
    b.build_ret_void();

    lower_ok(*f);
    const std::string ptx = emit_checked(*f);
    CHECK(has(ptx, "cvta.local.u64"));
    CHECK(has(ptx, "st.u32") || has(ptx, "st.s32") || has(ptx, "st.b32"));
    CHECK(!has(ptx, "st.local"));
    CHECK(!has(ptx, "st.global"));
}

TEST_CASE("PTX local - an address loaded from a local array is not itself local") {
    Module mod("ld");
    brass::Function* f = mod.create_function("ld", Type::void_type(), {Type::ptr()});
    Builder b(mod);
    b.set_function(f);
    BasicBlock* e = b.append_block("entry");
    b.position_at_end(e);
    Value* g = b.add_block_param(e, Type::ptr());
    Value* arr = b.build_alloca(16, 16);
    // The array holds a global address (an i64 word), read back and stored through.
    b.build_store(Type::i64(), arr, 0, b.build_iconst_i64(0x1000));
    Value* q = b.build_load(Type::ptr(), arr, 0);
    b.build_store(Type::f32(), q, 0, b.build_load(Type::f32(), g, 0));
    b.build_ret_void();

    lower_ok(*f);
    const std::string ptx = emit_checked(*f);
    CHECK(has(ptx, "ld.local.u64") || has(ptx, "ld.local.b64") || has(ptx, "ld.local.s64"));
    CHECK(has(ptx, "st.global.f32"));
}

TEST_CASE("PTX local - an array's address stored to memory is refused") {
    Module mod("esc");
    brass::Function* f = mod.create_function("esc", Type::void_type(), {Type::ptr()});
    Builder b(mod);
    b.set_function(f);
    BasicBlock* e = b.append_block("entry");
    b.position_at_end(e);
    Value* g = b.add_block_param(e, Type::ptr());
    Value* arr = b.build_alloca(16, 16);
    b.build_store(Type::ptr(), g, 0, b.build_add(arr, b.build_iconst_i64(8)));
    b.build_ret_void();

    std::string msg;
    try {
        ptx::PtxISel isel;
        isel.lower(*f);
    } catch (const std::runtime_error& err) {
        msg = err.what();
    }
    CHECK(has(msg, "address of a local array"));
}
