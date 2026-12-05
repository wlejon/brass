#include "test_framework.hpp"
#include <brass/mir/alias_analysis.hpp>
#include <brass/mir/bounds_check_elim.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/gvn.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/range_analysis.hpp>
#include <brass/mir/runtime_symbols.hpp>
#include <brass/mir/scalar_opt.hpp>
#include <brass/mir/verifier.hpp>

using namespace brass;

namespace {

constexpr uint64_t kNumMax = 0xFFF0000000000000ULL;
constexpr uint64_t kTagObj = 0xFFFC000000000000ULL;
constexpr uint64_t kTagStr = 0xFFFD000000000000ULL;
constexpr uint64_t kPayloadLimit = 1ULL << 48;

} // namespace

TEST_CASE("Stage1C - MetadataOnly calls do not clobber classified loads in GVN") {
    Module mod("test_metadata_only");
    mod.add_external_symbol("rt_meta_fill");
    mod.add_symbol_role("rt_meta_fill", SymbolRole::NoCollect);
    mod.add_symbol_role("rt_meta_fill", SymbolRole::MetadataOnly);

    Builder b(mod);
    Function* fn = mod.create_function("meta_gvn", Type::i64(), {Type::ptr()});
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    Value* obj = b.add_block_param(entry, Type::ptr());

    Value* s1 = b.build_load(Type::i64(), obj, 8);
    s1->defining_instruction()->set_alias_class(5);
    Value* meta1 = b.build_load(Type::i64(), obj, 96);
    meta1->defining_instruction()->set_alias_class(0);
    (void)b.build_call("rt_meta_fill", Type::i64(), {s1});
    Value* s2 = b.build_load(Type::i64(), obj, 8);
    s2->defining_instruction()->set_alias_class(5);
    Value* meta2 = b.build_load(Type::i64(), obj, 96);
    meta2->defining_instruction()->set_alias_class(0);
    b.build_ret(b.build_add(b.build_add(s1, s2), b.build_add(meta1, meta2)));

    AliasAnalysis aa(*fn);
    const Instruction* call_i = nullptr;
    const Instruction* cls5_load = nullptr;
    const Instruction* cls0_load = nullptr;
    for (const Instruction* inst : *entry) {
        if (inst->opcode() == Opcode::call) call_i = inst;
        if (inst->opcode() == Opcode::load && inst->alias_class() == 5) cls5_load = inst;
        if (inst->opcode() == Opcode::load && inst->alias_class() == 0) cls0_load = inst;
    }
    REQUIRE(call_i != nullptr && cls5_load != nullptr && cls0_load != nullptr);
    CHECK(!aa.can_clobber(call_i, cls5_load));
    CHECK(aa.can_clobber(call_i, cls0_load));

    CHECK(gvn_function(*fn));
    REQUIRE(verify_function(*fn));
    size_t cls5_loads = 0;
    size_t cls0_loads = 0;
    for (const Instruction* inst : *entry) {
        if (inst->opcode() == Opcode::load) {
            if (inst->alias_class() == 5) ++cls5_loads;
            if (inst->alias_class() == 0) ++cls0_loads;
        }
    }
    CHECK_EQ(cls5_loads, 1ULL);
    CHECK_EQ(cls0_loads, 2ULL);
}

TEST_CASE("Stage1C - NaN-box scalar fold eliminates -0.0 check on sitofp_f64_i32") {
    Module mod("test_nanbox_i32");
    Builder b(mod);
    Function* fn = mod.create_function("i32_not_neg_zero", Type::i32(), {Type::i32()});
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    Value* x = b.add_block_param(entry, Type::i32());

    Value* f = b.build_sitofp_f64_i32(x);
    Value* bits = b.build_bitcast_i64_f64(f);
    Value* nz = b.build_ne(bits, b.build_iconst_i64(static_cast<int64_t>(0x8000000000000000ULL)));
    b.build_ret(nz);

    CHECK(fold_constants(*fn));
    REQUIRE(verify_function(*fn));
    const Instruction* ret = entry->terminator();
    REQUIRE(ret && ret->opcode() == Opcode::ret);
    const Instruction* rv = ret->operand(0)->defining_instruction();
    REQUIRE(rv && rv->opcode() == Opcode::iconst_i32);
    CHECK_EQ(rv->imm_i64(), 1LL);
}

TEST_CASE("Stage1C - ImpliedCheckFolder folds disjoint NaN-box partitions") {
    Module mod("test_nanbox_partition");
    Builder b(mod);
    Function* fn = mod.create_function("obj_implies_not_num_or_str", Type::i32(), {Type::i64()});
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    Value* v = b.add_block_param(entry, Type::i64());

    BasicBlock* is_obj_bb = b.create_block("is_obj");
    BasicBlock* not_obj_bb = b.create_block("not_obj");

    Value* obj_ptr = b.build_xor(v, b.build_iconst_i64(static_cast<int64_t>(kTagObj)));
    Value* is_obj = b.build_ult(obj_ptr, b.build_iconst_i64(static_cast<int64_t>(kPayloadLimit)));
    b.build_br_if(is_obj, is_obj_bb, {}, not_obj_bb, {});

    fn->append_block(is_obj_bb);
    b.position_at_end(is_obj_bb);
    Value* is_num = b.build_ule(v, b.build_iconst_i64(static_cast<int64_t>(kNumMax)));
    Value* str_ptr = b.build_xor(v, b.build_iconst_i64(static_cast<int64_t>(kTagStr)));
    Value* is_str = b.build_ult(str_ptr, b.build_iconst_i64(static_cast<int64_t>(kPayloadLimit)));
    Value* is_barrier = b.build_ugt(v, b.build_iconst_i64(static_cast<int64_t>(kNumMax)));
    b.build_ret(b.build_add(b.build_add(is_num, is_str), is_barrier));

    fn->append_block(not_obj_bb);
    b.position_at_end(not_obj_bb);
    b.build_ret(b.build_iconst_i32(0));

    RangeAnalysisStats stats;
    RangeAnalysisOptions opts;
    opts.stats = &stats;
    CHECK(run_bounds_check_elimination(*fn, mod, opts));
    CHECK(fold_constants(*fn));
    REQUIRE(verify_function(*fn));
    CHECK(stats.checks_implied >= 3ULL);
    const Instruction* ret = is_obj_bb->terminator();
    REQUIRE(ret && ret->opcode() == Opcode::ret);
    const Instruction* rv = ret->operand(0)->defining_instruction();
    REQUIRE(rv && rv->opcode() == Opcode::iconst_i32);
    CHECK_EQ(rv->imm_i64(), 1LL);
}

TEST_CASE("Stage1C - RangeAnalysis refines negative signed interval on !IsNumber edge") {
    Module mod("test_unsigned_high_bound");
    Builder b(mod);
    Function* fn = mod.create_function("not_num_negative", Type::i64(), {Type::i64()});
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    Value* v = b.add_block_param(entry, Type::i64());

    BasicBlock* num_bb = b.create_block("is_num");
    BasicBlock* tagged_bb = b.create_block("is_tagged");

    Value* is_num = b.build_ule(v, b.build_iconst_i64(static_cast<int64_t>(kNumMax)));
    b.build_br_if(is_num, num_bb, {}, tagged_bb, {});

    fn->append_block(num_bb);
    b.position_at_end(num_bb);
    b.build_ret(b.build_iconst_i64(0));

    fn->append_block(tagged_bb);
    b.position_at_end(tagged_bb);
    b.build_ret(v);

    fn->rebuild_cfg_predecessors();
    DominatorTree dom(*fn);
    LoopAnalysis loops(*fn, dom);
    RangeAnalysis ra(*fn, dom, loops);
    ValueRange r = ra.get_range_at(v, tagged_bb);
    CHECK(!r.is_empty());
    CHECK_EQ(r.min_val, static_cast<int64_t>(kNumMax + 1));
    CHECK_EQ(r.max_val, -1LL);
}
