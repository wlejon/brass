#include <brass/superopt/hotloop_corpus.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/verifier.hpp>
#include <memory>

namespace brass::superopt {

namespace {

HotloopSpec make_spec(std::string name, HotloopAbiKind abi, std::unique_ptr<Module> mod) {
    Function* fn = mod->get_function(name);
    if (fn) fn->rebuild_cfg_predecessors();
    HotloopSpec s;
    s.name = name;
    s.source_origin = "builtin";
    s.abi = abi;
    s.fn_name = name;
    s.structural_hash = fn ? canonical_mir_hash(*fn) : 0;
    s.module = std::move(mod);
    return s;
}

// 1. UTF-8 ASCII prefix scan (mirrors bronze/src/runtime/string.cpp decodeUTF8)
HotloopSpec build_utf8_ascii_prefix_scan() {
    auto mod = std::make_unique<Module>("utf8_ascii_prefix_scan");
    Function* fn = mod->create_function("utf8_ascii_prefix_scan", Type::i64(), {Type::ptr(), Type::i64()});
    Builder b(*mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* hdr   = b.append_block("hdr");
    BasicBlock* body  = b.append_block("body");
    BasicBlock* latch = b.append_block("latch");
    BasicBlock* exit  = b.append_block("exit");
    Value* p = b.add_block_param(entry, Type::ptr());
    Value* n = b.add_block_param(entry, Type::i64());
    Value* i = b.add_block_param(hdr, Type::i64());
    Value* r = b.add_block_param(exit, Type::i64());

    b.position_at_end(entry);
    b.build_br(hdr, {b.build_iconst_i64(0)});
    b.position_at_end(hdr);
    b.build_br_if(b.build_slt(i, n), body, {}, exit, {i});
    b.position_at_end(body);
    Value* byte = b.build_load(Type::i8(), b.build_add(p, i), 0);
    Value* hi = b.build_and(b.build_zext_i64(byte), b.build_iconst_i64(0x80));
    b.build_br_if(b.build_eq(hi, b.build_iconst_i64(0)), latch, {}, exit, {i});
    b.position_at_end(latch);
    b.build_br(hdr, {b.build_add(i, b.build_iconst_i64(1))});
    b.position_at_end(exit);
    b.build_ret(r);
    return make_spec("utf8_ascii_prefix_scan", HotloopAbiKind::PtrU8LenToI64, std::move(mod));
}

// 2. SHA-256 Maj/Ch bitwise compression rounds (mirrors bronze/src/runtime/web_crypto_primitives.cpp)
HotloopSpec build_sha256_maj_ch_rounds() {
    auto mod = std::make_unique<Module>("sha256_maj_ch_rounds");
    Function* fn = mod->create_function("sha256_maj_ch_rounds", Type::i32(), {Type::ptr(), Type::i64()});
    Builder b(*mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* hdr   = b.append_block("hdr");
    BasicBlock* body  = b.append_block("body");
    BasicBlock* exit  = b.append_block("exit");
    Value* p = b.add_block_param(entry, Type::ptr());
    Value* n = b.add_block_param(entry, Type::i64());
    Value* i = b.add_block_param(hdr, Type::i64());
    Value* a = b.add_block_param(hdr, Type::i32());
    Value* bv = b.add_block_param(hdr, Type::i32());
    Value* c = b.add_block_param(hdr, Type::i32());

    b.position_at_end(entry);
    b.build_br(hdr, {b.build_iconst_i64(0),
                     b.build_iconst_i32(static_cast<int32_t>(0x6a09e667u)),
                     b.build_iconst_i32(static_cast<int32_t>(0xbb67ae85u)),
                     b.build_iconst_i32(static_cast<int32_t>(0x3c6ef372u))});
    b.position_at_end(hdr);
    b.build_br_if(b.build_slt(i, n), body, {}, exit, {});
    b.position_at_end(body);
    Value* w = b.build_load_indexed(Type::i32(), p, i, 4, 0);
    // 5-op majority: (a & b) ^ (a & c) ^ (b & c) -> compressible to (a & b) | (c & (a ^ b))
    Value* maj = b.build_xor(b.build_xor(b.build_and(a, bv), b.build_and(a, c)), b.build_and(bv, c));
    Value* r2 = b.build_or(b.build_lshr(a, b.build_iconst_i32(2)), b.build_shl(a, b.build_iconst_i32(30)));
    Value* na = b.build_add(b.build_add(maj, r2), w);
    b.build_br(hdr, {b.build_add(i, b.build_iconst_i64(1)), na, a, bv});
    b.position_at_end(exit);
    b.build_ret(b.build_xor(a, b.build_xor(bv, c)));
    return make_spec("sha256_maj_ch_rounds", HotloopAbiKind::PtrU32LenToU32, std::move(mod));
}

// 3. Constant non-pow2 unsigned division loop (d = 7)
HotloopSpec build_const_udiv7_index_map() {
    auto mod = std::make_unique<Module>("const_udiv7_index_map");
    Function* fn = mod->create_function("const_udiv7_index_map", Type::i32(), {Type::i32(), Type::i32()});
    Builder b(*mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* hdr   = b.append_block("hdr");
    BasicBlock* body  = b.append_block("body");
    BasicBlock* exit  = b.append_block("exit");
    Value* n   = b.add_block_param(entry, Type::i32());
    Value* off = b.add_block_param(entry, Type::i32());
    Value* i   = b.add_block_param(hdr, Type::i32());
    Value* acc = b.add_block_param(hdr, Type::i32());

    b.position_at_end(entry);
    b.build_br(hdr, {b.build_iconst_i32(0), b.build_iconst_i32(0)});
    b.position_at_end(hdr);
    b.build_br_if(b.build_ult(i, n), body, {}, exit, {});
    b.position_at_end(body);
    Value* x = b.build_add(i, off);
    Value* q = b.build_udiv(x, b.build_iconst_i32(7));
    Value* r = b.build_umod(x, b.build_iconst_i32(7));
    b.build_br(hdr, {b.build_add(i, b.build_iconst_i32(1)), b.build_add(acc, b.build_xor(q, r))});
    b.position_at_end(exit);
    b.build_ret(acc);
    return make_spec("const_udiv7_index_map", HotloopAbiKind::I32I32ToI32, std::move(mod));
}

// 4. Uniform pow2 udiv+umod index loop (mirrors brotensor mir_rope / mir_elementwise)
HotloopSpec build_pow2_udiv_rem_rope_index() {
    auto mod = std::make_unique<Module>("pow2_udiv_rem_rope_index");
    Function* fn = mod->create_function("pow2_udiv_rem_rope_index", Type::i32(),
                                        {Type::ptr(), Type::i64(), Type::i32()});
    Builder b(*mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* hdr   = b.append_block("hdr");
    BasicBlock* body  = b.append_block("body");
    BasicBlock* exit  = b.append_block("exit");
    Value* p   = b.add_block_param(entry, Type::ptr());
    Value* n   = b.add_block_param(entry, Type::i64());
    Value* sh  = b.add_block_param(entry, Type::i32());
    Value* i   = b.add_block_param(hdr, Type::i64());
    Value* acc = b.add_block_param(hdr, Type::i32());

    b.position_at_end(entry);
    Value* sh_ok = b.build_and(sh, b.build_iconst_i32(31));
    Value* d = b.build_shl(b.build_iconst_i32(1), sh_ok);
    b.build_br(hdr, {b.build_iconst_i64(0), b.build_iconst_i32(0)});
    b.position_at_end(hdr);
    b.build_br_if(b.build_slt(i, n), body, {}, exit, {});
    b.position_at_end(body);
    Value* v = b.build_load_indexed(Type::i32(), p, i, 4, 0);
    Value* q = b.build_udiv(v, d);
    Value* r = b.build_umod(v, d);
    b.build_br(hdr, {b.build_add(i, b.build_iconst_i64(1)), b.build_add(acc, b.build_add(q, r))});
    b.position_at_end(exit);
    b.build_ret(acc);
    return make_spec("pow2_udiv_rem_rope_index", HotloopAbiKind::PtrI32LenI32ToI32, std::move(mod));
}

// 5. Contiguous i32 array sum reduction
HotloopSpec build_i32_array_sum_reduction() {
    auto mod = std::make_unique<Module>("i32_array_sum_reduction");
    Function* fn = mod->create_function("i32_array_sum_reduction", Type::i32(), {Type::ptr(), Type::i64()});
    Builder b(*mod);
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
    b.build_br(hdr, {b.build_add(i, b.build_iconst_i64(1)), b.build_add(acc, v)});
    b.position_at_end(exit);
    b.build_ret(acc);
    return make_spec("i32_array_sum_reduction", HotloopAbiKind::PtrI32LenToI32, std::move(mod));
}

// 6. Dual-pointer i32 dot product
HotloopSpec build_i32_dot_product() {
    auto mod = std::make_unique<Module>("i32_dot_product");
    Function* fn = mod->create_function("i32_dot_product", Type::i32(), {Type::ptr(), Type::ptr(), Type::i64()});
    Builder b(*mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* hdr   = b.append_block("hdr");
    BasicBlock* body  = b.append_block("body");
    BasicBlock* exit  = b.append_block("exit");
    Value* a   = b.add_block_param(entry, Type::ptr());
    Value* bv  = b.add_block_param(entry, Type::ptr());
    Value* n   = b.add_block_param(entry, Type::i64());
    Value* i   = b.add_block_param(hdr, Type::i64());
    Value* acc = b.add_block_param(hdr, Type::i32());

    b.position_at_end(entry);
    b.build_br(hdr, {b.build_iconst_i64(0), b.build_iconst_i32(0)});
    b.position_at_end(hdr);
    b.build_br_if(b.build_slt(i, n), body, {}, exit, {});
    b.position_at_end(body);
    Value* va = b.build_load_indexed(Type::i32(), a, i, 4, 0);
    Value* vb = b.build_load_indexed(Type::i32(), bv, i, 4, 0);
    b.build_br(hdr, {b.build_add(i, b.build_iconst_i64(1)), b.build_add(acc, b.build_mul(va, vb))});
    b.position_at_end(exit);
    b.build_ret(acc);
    return make_spec("i32_dot_product", HotloopAbiKind::PtrI32PtrI32LenToI32, std::move(mod));
}

// 7. Branchy u8 clamp accumulation (diamond -> branchless select candidate)
HotloopSpec build_u8_branchy_clamp_lut() {
    auto mod = std::make_unique<Module>("u8_branchy_clamp_lut");
    Function* fn = mod->create_function("u8_branchy_clamp_lut", Type::i32(), {Type::ptr(), Type::i64()});
    Builder b(*mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* hdr   = b.append_block("hdr");
    BasicBlock* body  = b.append_block("body");
    BasicBlock* t_bb  = b.append_block("t_bb");
    BasicBlock* f_bb  = b.append_block("f_bb");
    BasicBlock* merge = b.append_block("merge");
    BasicBlock* exit  = b.append_block("exit");
    Value* p   = b.add_block_param(entry, Type::ptr());
    Value* n   = b.add_block_param(entry, Type::i64());
    Value* i   = b.add_block_param(hdr, Type::i64());
    Value* acc = b.add_block_param(hdr, Type::i32());
    Value* mv  = b.add_block_param(merge, Type::i32());

    b.position_at_end(entry);
    b.build_br(hdr, {b.build_iconst_i64(0), b.build_iconst_i32(0)});
    b.position_at_end(hdr);
    b.build_br_if(b.build_slt(i, n), body, {}, exit, {});
    b.position_at_end(body);
    Value* byte = b.build_trunc_i32(b.build_zext_i64(b.build_load(Type::i8(), b.build_add(p, i), 0)));
    b.build_br_if(b.build_sgt(byte, b.build_iconst_i32(127)), t_bb, {}, f_bb, {});
    b.position_at_end(t_bb);
    b.build_br(merge, {b.build_iconst_i32(127)});
    b.position_at_end(f_bb);
    b.build_br(merge, {byte});
    b.position_at_end(merge);
    b.build_br(hdr, {b.build_add(i, b.build_iconst_i64(1)), b.build_add(acc, mv)});
    b.position_at_end(exit);
    b.build_ret(acc);
    return make_spec("u8_branchy_clamp_lut", HotloopAbiKind::PtrU8LenToI32, std::move(mod));
}

// 8. CRC32 byte-fold loop (mirrors brass/src/mir/inst_opt_model.cpp crc32_bytes)
HotloopSpec build_crc32_step_fold() {
    auto mod = std::make_unique<Module>("crc32_step_fold");
    Function* fn = mod->create_function("crc32_step_fold", Type::i32(), {Type::ptr(), Type::i64()});
    Builder b(*mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* hdr   = b.append_block("hdr");
    BasicBlock* body  = b.append_block("body");
    BasicBlock* exit  = b.append_block("exit");
    Value* p   = b.add_block_param(entry, Type::ptr());
    Value* n   = b.add_block_param(entry, Type::i64());
    Value* i   = b.add_block_param(hdr, Type::i64());
    Value* crc = b.add_block_param(hdr, Type::i32());

    b.position_at_end(entry);
    b.build_br(hdr, {b.build_iconst_i64(0), b.build_iconst_i32(-1)});
    b.position_at_end(hdr);
    b.build_br_if(b.build_slt(i, n), body, {}, exit, {});
    b.position_at_end(body);
    Value* byte = b.build_trunc_i32(b.build_zext_i64(b.build_load(Type::i8(), b.build_add(p, i), 0)));
    Value* c0 = b.build_xor(crc, byte);
    Value* poly = b.build_iconst_i32(static_cast<int32_t>(0xEDB88320u));
    Value* one = b.build_iconst_i32(1);
    Value* cur = c0;
    for (int bit = 0; bit < 4; ++bit) {
        Value* m = b.build_neg(b.build_and(cur, one));
        cur = b.build_xor(b.build_lshr(cur, one), b.build_and(poly, m));
    }
    b.build_br(hdr, {b.build_add(i, b.build_iconst_i64(1)), cur});
    b.position_at_end(exit);
    b.build_ret(b.build_not(crc));
    return make_spec("crc32_step_fold", HotloopAbiKind::PtrU8LenToU32, std::move(mod));
}

// 9. RV32 bitfield decode + ALU mix loop (mirrors bronze cpu_emu_rv32.mjs)
HotloopSpec build_rv32_alu_dispatch_step() {
    auto mod = std::make_unique<Module>("rv32_alu_dispatch_step");
    Function* fn = mod->create_function("rv32_alu_dispatch_step", Type::i32(), {Type::ptr(), Type::i64()});
    Builder b(*mod);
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
    Value* insn = b.build_load_indexed(Type::i32(), p, i, 4, 0);
    Value* rd = b.build_and(b.build_lshr(insn, b.build_iconst_i32(7)), b.build_iconst_i32(0x1F));
    Value* rs1 = b.build_and(b.build_lshr(insn, b.build_iconst_i32(15)), b.build_iconst_i32(0x1F));
    Value* rs2 = b.build_and(b.build_lshr(insn, b.build_iconst_i32(20)), b.build_iconst_i32(0x1F));
    Value* is_add = b.build_eq(b.build_and(insn, b.build_iconst_i32(0x7F)), b.build_iconst_i32(0x33));
    Value* res = b.build_select(is_add, b.build_add(rs1, rs2), b.build_xor(rs1, rd));
    b.build_br(hdr, {b.build_add(i, b.build_iconst_i64(1)), b.build_add(acc, res)});
    b.position_at_end(exit);
    b.build_ret(acc);
    return make_spec("rv32_alu_dispatch_step", HotloopAbiKind::PtrU32LenToU32, std::move(mod));
}

// 10. Strided i64 gather sum (IVSR + unroll + reduction jam candidate)
HotloopSpec build_strided_i64_gather_sum() {
    auto mod = std::make_unique<Module>("strided_i64_gather_sum");
    Function* fn = mod->create_function("strided_i64_gather_sum", Type::i64(), {Type::ptr(), Type::i64()});
    Builder b(*mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* hdr   = b.append_block("hdr");
    BasicBlock* body  = b.append_block("body");
    BasicBlock* exit  = b.append_block("exit");
    Value* p   = b.add_block_param(entry, Type::ptr());
    Value* n   = b.add_block_param(entry, Type::i64());
    Value* i   = b.add_block_param(hdr, Type::i64());
    Value* acc = b.add_block_param(hdr, Type::i64());

    b.position_at_end(entry);
    b.build_br(hdr, {b.build_iconst_i64(0), b.build_iconst_i64(0)});
    b.position_at_end(hdr);
    b.build_br_if(b.build_slt(i, n), body, {}, exit, {});
    b.position_at_end(body);
    Value* off = b.build_mul(i, b.build_iconst_i64(8));
    Value* v = b.build_load(Type::i64(), b.build_add(p, off), 0);
    b.build_br(hdr, {b.build_add(i, b.build_iconst_i64(1)), b.build_add(acc, v)});
    b.position_at_end(exit);
    b.build_ret(acc);
    return make_spec("strided_i64_gather_sum", HotloopAbiKind::PtrI64LenToI64, std::move(mod));
}

// 11. u32 XOR-rotate ARX hash/mix loop
HotloopSpec build_u32_xor_rotate_mix() {
    auto mod = std::make_unique<Module>("u32_xor_rotate_mix");
    Function* fn = mod->create_function("u32_xor_rotate_mix", Type::i32(), {Type::ptr(), Type::i64()});
    Builder b(*mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* hdr   = b.append_block("hdr");
    BasicBlock* body  = b.append_block("body");
    BasicBlock* exit  = b.append_block("exit");
    Value* p   = b.add_block_param(entry, Type::ptr());
    Value* n   = b.add_block_param(entry, Type::i64());
    Value* i   = b.add_block_param(hdr, Type::i64());
    Value* h   = b.add_block_param(hdr, Type::i32());

    b.position_at_end(entry);
    b.build_br(hdr, {b.build_iconst_i64(0), b.build_iconst_i32(static_cast<int32_t>(0x811c9dc5u))});
    b.position_at_end(hdr);
    b.build_br_if(b.build_slt(i, n), body, {}, exit, {});
    b.position_at_end(body);
    Value* v = b.build_load_indexed(Type::i32(), p, i, 4, 0);
    Value* x = b.build_xor(h, v);
    Value* rot = b.build_or(b.build_shl(x, b.build_iconst_i32(13)), b.build_lshr(x, b.build_iconst_i32(19)));
    Value* nh = b.build_add(rot, b.build_iconst_i32(static_cast<int32_t>(0x9e3779b9u)));
    b.build_br(hdr, {b.build_add(i, b.build_iconst_i64(1)), nh});
    b.position_at_end(exit);
    b.build_ret(h);
    return make_spec("u32_xor_rotate_mix", HotloopAbiKind::PtrU32LenToU32, std::move(mod));
}

// 12. f32 RMS squared-sum reduction (mirrors brotensor cpu_jit.cpp populate_rms_norm_row)
HotloopSpec build_f32_rms_sq_sum() {
    auto mod = std::make_unique<Module>("f32_rms_sq_sum");
    Function* fn = mod->create_function("f32_rms_sq_sum", Type::f32(), {Type::ptr(), Type::i64()});
    Builder b(*mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* hdr   = b.append_block("hdr");
    BasicBlock* body  = b.append_block("body");
    BasicBlock* exit  = b.append_block("exit");
    Value* p   = b.add_block_param(entry, Type::ptr());
    Value* n   = b.add_block_param(entry, Type::i64());
    Value* i   = b.add_block_param(hdr, Type::i64());
    Value* acc = b.add_block_param(hdr, Type::f32());

    b.position_at_end(entry);
    b.build_br(hdr, {b.build_iconst_i64(0), b.build_fconst_f32(0.0f)});
    b.position_at_end(hdr);
    b.build_br_if(b.build_slt(i, n), body, {}, exit, {});
    b.position_at_end(body);
    Value* v = b.build_load_indexed(Type::f32(), p, i, 4, 0);
    Value* sq = b.build_mul(v, v);
    Value* nacc = b.build_fadd(acc, sq);
    b.build_br(hdr, {b.build_add(i, b.build_iconst_i64(1)), nacc});
    b.position_at_end(exit);
    b.build_ret(acc);
    return make_spec("f32_rms_sq_sum", HotloopAbiKind::PtrF32LenToF32, std::move(mod));
}

} // namespace

std::vector<HotloopSpec> build_default_hotloop_corpus() {
    std::vector<HotloopSpec> corpus;
    corpus.reserve(12);
    corpus.push_back(build_utf8_ascii_prefix_scan());
    corpus.push_back(build_sha256_maj_ch_rounds());
    corpus.push_back(build_const_udiv7_index_map());
    corpus.push_back(build_pow2_udiv_rem_rope_index());
    corpus.push_back(build_i32_array_sum_reduction());
    corpus.push_back(build_i32_dot_product());
    corpus.push_back(build_u8_branchy_clamp_lut());
    corpus.push_back(build_crc32_step_fold());
    corpus.push_back(build_rv32_alu_dispatch_step());
    corpus.push_back(build_strided_i64_gather_sum());
    corpus.push_back(build_u32_xor_rotate_mix());
    corpus.push_back(build_f32_rms_sq_sum());
    return corpus;
}

} // namespace brass::superopt
