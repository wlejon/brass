#include "test_framework.hpp"

#include <brass/codegen/jit_exec.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/scalar_opt.hpp>
#include <brass/mir/topology_opt.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/superopt/topology_builders.hpp>
#include <brass/superopt/topology_search.hpp>
#include <brass/target/target.hpp>
#include <brass/verify/smt_equiv.hpp>

#include <climits>
#include <cstdint>
#include <vector>

using namespace brass;

namespace {

Function* build_or_eq_fn(Module& mod, const std::string& name, Type ty,
                         const std::vector<int64_t>& consts, bool and_ne) {
    Function* fn = mod.create_function(name, Type::i32(), {ty});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    Value* x = b.add_block_param(entry, ty);
    auto ic = [&](int64_t v) {
        return (ty == Type::i32()) ? b.build_iconst_i32(static_cast<int32_t>(v))
                                   : b.build_iconst_i64(v);
    };
    Value* acc = and_ne ? b.build_ne(x, ic(consts[0])) : b.build_eq(x, ic(consts[0]));
    for (size_t i = 1; i < consts.size(); ++i) {
        Value* c = and_ne ? b.build_ne(x, ic(consts[i])) : b.build_eq(x, ic(consts[i]));
        acc = and_ne ? b.build_and(acc, c) : b.build_or(acc, c);
    }
    b.build_ret(acc);
    fn->rebuild_cfg_predecessors();
    return fn;
}

Function* build_const_switch_fn(Module& mod, const std::string& name, Type key_ty, Type val_ty,
                                const std::vector<std::pair<int64_t, int64_t>>& cases, int64_t def_v) {
    superopt::ConstMapSwitchSpec spec{name, key_ty, val_ty, cases, def_v};
    return superopt::build_switch_candidate(mod, name, spec, superopt::SwitchTopologyKind::SwitchBaseline);
}

void prove_all_layers(const Function& before, const Function& after) {
    REQUIRE(verify_function(after));
    EquivOptions opts;
    opts.max_sat_conflicts = 25000;
    auto mir_eq = verify_mir_equivalence(before, after, opts);
    REQUIRE(mir_eq.is_equivalent());
    auto x64_eq = verify_x64_isel(after, /*avx=*/false, opts);
    REQUIRE(x64_eq.is_equivalent());
    auto arm_eq = verify_arm64_isel(after, opts);
    REQUIRE(arm_eq.is_equivalent());
}

} // namespace

TEST_CASE("TopologySuperopt - Offline search discovers proven winners and rejects bad mutants") {
    superopt::TopologySearchOptions opts;
    opts.evo_budget = 12;
    opts.fuzz_vectors = 64;
    opts.bench.batch_size = 4096;
    opts.bench.warmup_batches = 1;
    opts.bench.timed_batches = 3;

    // PredicateSet: ASCII whitespace {9, 10, 13, 32}
    superopt::PredicateSetSpec ws{"ws", Type::i32(), {9, 10, 13, 32}, false};
    auto pr = superopt::discover_predicate_topology(ws, opts);
    REQUIRE(pr.smt_proofs_passed >= 1u);
    REQUIRE(pr.cegis_rejections >= 1u);
    REQUIRE(pr.winner != superopt::PredicateTopologyKind::LinearOrChain);

    // PredicateSet: single-bit mask {65, 97} ('A' | 'a')
    superopt::PredicateSetSpec alpha{"alpha_a", Type::i32(), {65, 97}, false};
    Module m_alpha("m_alpha");
    Function* base_a = superopt::build_predicate_candidate(m_alpha, "base", alpha,
                                                           superopt::PredicateTopologyKind::LinearOrChain);
    Function* mask_a = superopt::build_predicate_candidate(m_alpha, "mask", alpha,
                                                           superopt::PredicateTopologyKind::SingleBitMaskEq);
    REQUIRE(base_a != nullptr);
    REQUIRE(mask_a != nullptr);
    prove_all_layers(*base_a, *mask_a);

    // ConstMapSwitch: BitPackedLookup64 + PerfectHashRegLookup exact SMT proofs
    superopt::ConstMapSwitchSpec dense_sw{"dense", Type::i32(), Type::i32(),
                                          {{10, 1}, {11, 2}, {13, 3}, {16, 1}, {18, 2}}, 0};
    Module m_sw("m_sw");
    Function* sw_base = superopt::build_switch_candidate(m_sw, "base", dense_sw,
                                                         superopt::SwitchTopologyKind::SwitchBaseline);
    Function* sw_bp = superopt::build_switch_candidate(m_sw, "bp", dense_sw,
                                                       superopt::SwitchTopologyKind::BitPackedLookup64);
    Function* sw_ph = superopt::build_switch_candidate(m_sw, "ph", dense_sw,
                                                       superopt::SwitchTopologyKind::PerfectHashRegLookup);
    REQUIRE(sw_base != nullptr);
    REQUIRE(sw_bp != nullptr);
    REQUIRE(sw_ph != nullptr);
    prove_all_layers(*sw_base, *sw_bp);
    prove_all_layers(*sw_base, *sw_ph);

    // Intentionally broken candidate (missing range guard on bitmask) must be caught by SMT.
    Module m_bad("m_bad");
    Function* good_ws = superopt::build_predicate_candidate(m_bad, "good", ws,
                                                            superopt::PredicateTopologyKind::LinearOrChain);
    Function* bad_ws = m_bad.create_function("bad", Type::i32(), {Type::i32()});
    Builder b(m_bad);
    b.set_function(bad_ws);
    BasicBlock* entry = b.append_block("entry");
    Value* x = b.add_block_param(entry, Type::i32());
    Value* d64 = b.build_zext_i64(b.build_sub(x, b.build_iconst_i32(9)));
    Value* sh = b.build_and(d64, b.build_iconst_i64(63));
    uint64_t mask = (1ULL << 0) | (1ULL << 1) | (1ULL << 4) | (1ULL << 23);
    Value* bit = b.build_trunc_i32(b.build_and(b.build_lshr(b.build_iconst_i64(static_cast<int64_t>(mask)), sh),
                                               b.build_iconst_i64(1)));
    b.build_ret(bit);
    bad_ws->rebuild_cfg_predecessors();
    auto cex = verify_mir_equivalence(*good_ws, *bad_ws);
    REQUIRE(cex.is_counterexample());
}

TEST_CASE("TopologyOpt - Rewrites or-of-eq, and-of-ne, switches, and br_if chains soundly") {
    // 1. i32 with negative constants crossing 0: {-3, -1, 0, 2, 5}
    {
        Module mb("before_neg"), ma("after_neg");
        Function* fb = build_or_eq_fn(mb, "f", Type::i32(), {-3, -1, 0, 2, 5}, false);
        Function* fa = build_or_eq_fn(ma, "f", Type::i32(), {-3, -1, 0, 2, 5}, false);
        TopologyOptStats st{};
        TopologyOptOptions opts;
        opts.stats = &st;
        REQUIRE(run_topology_opt(*fa, ma, opts));
        scalar_cleanup(*fa);
        REQUIRE(st.predicate_rewrites == 1u);
        prove_all_layers(*fb, *fa);

        codegen::JitExecutionEngine jit(Target::host());
        REQUIRE(jit.compile_and_load(ma));
        auto fptr = jit.get_function_ptr<int32_t (*)(int32_t)>("f");
        REQUIRE(fptr != nullptr);
        for (int32_t v : {-67, -4, -3, -2, -1, 0, 1, 2, 3, 5, 6, 61, INT32_MIN, INT32_MAX}) {
            int32_t expect = (v == -3 || v == -1 || v == 0 || v == 2 || v == 5) ? 1 : 0;
            REQUIRE(fptr(v) == expect);
        }
    }

    // 2. i64 and-of-ne: x != 100 && x != 102 && x != 104 && x != 106 (strided)
    {
        Module mb("before_ne"), ma("after_ne");
        Function* fb = build_or_eq_fn(mb, "f", Type::i64(), {100, 102, 104, 106}, true);
        Function* fa = build_or_eq_fn(ma, "f", Type::i64(), {100, 102, 104, 106}, true);
        TopologyOptStats st{};
        TopologyOptOptions opts;
        opts.stats = &st;
        REQUIRE(run_topology_opt(*fa, ma, opts));
        scalar_cleanup(*fa);
        REQUIRE(st.predicate_rewrites == 1u);
        prove_all_layers(*fb, *fa);
    }

    // 3. Dense 4-case pure const switch -> BitPackedLookup64
    {
        std::vector<std::pair<int64_t, int64_t>> cases = {{10, 1}, {12, 2}, {15, 3}, {20, 1}};
        Module mb("sw_b"), ma("sw_a");
        Function* fb = build_const_switch_fn(mb, "f", Type::i32(), Type::i32(), cases, 0);
        Function* fa = build_const_switch_fn(ma, "f", Type::i32(), Type::i32(), cases, 0);
        TopologyOptStats st{};
        TopologyOptOptions opts;
        opts.stats = &st;
        REQUIRE(run_topology_opt(*fa, ma, opts));
        scalar_cleanup(*fa);
        REQUIRE(st.switch_rewrites == 1u);
        prove_all_layers(*fb, *fa);
    }

    // 4. Sparse 7-case pure const switch -> PerfectHashRegLookup
    {
        std::vector<std::pair<int64_t, int64_t>> cases = {
            {10, 1}, {45, 2}, {91, 3}, {123, 4}, {170, 5}, {210, 6}, {250, 7}
        };
        Module mb("ph_b"), ma("ph_a");
        Function* fb = build_const_switch_fn(mb, "f", Type::i32(), Type::i32(), cases, 0);
        Function* fa = build_const_switch_fn(ma, "f", Type::i32(), Type::i32(), cases, 0);
        TopologyOptStats st{};
        TopologyOptOptions opts;
        opts.stats = &st;
        REQUIRE(run_topology_opt(*fa, ma, opts));
        scalar_cleanup(*fa);
        REQUIRE(st.switch_rewrites == 1u);
        prove_all_layers(*fb, *fa);

        codegen::JitExecutionEngine jit(Target::host());
        REQUIRE(jit.compile_and_load(ma));
        auto fptr = jit.get_function_ptr<int32_t (*)(int32_t)>("f");
        REQUIRE(fptr != nullptr);
        REQUIRE(fptr(10) == 1);
        REQUIRE(fptr(91) == 3);
        REQUIRE(fptr(250) == 7);
        REQUIRE(fptr(251) == 0);
        REQUIRE(fptr(265) == 0);
        REQUIRE(fptr(-1) == 0);
    }

    // 5. Pure cascading eq + br_if chain -> collapsed single block
    {
        auto build_chain = [](Module& mod) {
            Function* fn = mod.create_function("chain", Type::i32(), {Type::i32()});
            Builder b(mod);
            b.set_function(fn);
            BasicBlock* b0 = b.append_block("b0");
            BasicBlock* b1 = b.append_block("b1");
            BasicBlock* b2 = b.append_block("b2");
            BasicBlock* b3 = b.append_block("b3");
            BasicBlock* t0 = b.append_block("t0");
            BasicBlock* t1 = b.append_block("t1");
            BasicBlock* t2 = b.append_block("t2");
            BasicBlock* merge = b.append_block("merge");
            Value* x = b.add_block_param(b0, Type::i32());
            Value* res = b.add_block_param(merge, Type::i32());

            b.position_at_end(b0);
            b.build_br_if(b.build_eq(x, b.build_iconst_i32(4)), t0, {}, b1, {});
            b.position_at_end(b1);
            b.build_br_if(b.build_eq(x, b.build_iconst_i32(7)), t1, {}, b2, {});
            b.position_at_end(b2);
            b.build_br_if(b.build_eq(x, b.build_iconst_i32(11)), t2, {}, b3, {});
            b.position_at_end(t0);
            b.build_br(merge, {b.build_iconst_i32(10)});
            b.position_at_end(t1);
            b.build_br(merge, {b.build_iconst_i32(20)});
            b.position_at_end(t2);
            b.build_br(merge, {b.build_iconst_i32(30)});
            b.position_at_end(b3);
            b.build_br(merge, {b.build_iconst_i32(0)});
            b.position_at_end(merge);
            b.build_ret(res);
            fn->rebuild_cfg_predecessors();
            return fn;
        };
        Module mb("cb"), ma("ca");
        Function* fb = build_chain(mb);
        Function* fa = build_chain(ma);
        TopologyOptStats st{};
        TopologyOptOptions opts;
        opts.stats = &st;
        REQUIRE(run_topology_opt(*fa, ma, opts));
        scalar_cleanup(*fa);
        REQUIRE(st.branch_chain_rewrites == 1u);
        prove_all_layers(*fb, *fa);
    }

    // 6. Negative safety test: impure switch arm with side-effecting call must NOT be rewritten.
    {
        Module m("impure_sw");
        m.add_external_symbol("side_effect");
        Function* fn = m.create_function("f", Type::i32(), {Type::i32()});
        Builder b(m);
        b.set_function(fn);
        BasicBlock* entry = b.append_block("entry");
        BasicBlock* c0 = b.append_block("c0");
        BasicBlock* c1 = b.append_block("c1");
        BasicBlock* c2 = b.append_block("c2");
        BasicBlock* c3 = b.append_block("c3");
        BasicBlock* def_bb = b.append_block("def");
        Value* x = b.add_block_param(entry, Type::i32());
        std::vector<SwitchCase> cases = {
            {1, {c0, {}}}, {2, {c1, {}}}, {3, {c2, {}}}, {4, {c3, {}}}
        };
        b.position_at_end(entry);
        b.build_switch(x, def_bb, Span<const SwitchCase>(cases.data(), cases.size()));
        b.position_at_end(c0);
        (void)b.build_call("side_effect", Type::i32(), {});
        b.build_ret(b.build_iconst_i32(1));
        b.position_at_end(c1); b.build_ret(b.build_iconst_i32(2));
        b.position_at_end(c2); b.build_ret(b.build_iconst_i32(3));
        b.position_at_end(c3); b.build_ret(b.build_iconst_i32(4));
        b.position_at_end(def_bb); b.build_ret(b.build_iconst_i32(0));
        fn->rebuild_cfg_predecessors();

        TopologyOptStats st{};
        TopologyOptOptions opts;
        opts.stats = &st;
        REQUIRE(!run_topology_opt(*fn, m, opts));
        REQUIRE(st.switch_rewrites == 0u);
    }
}

TEST_CASE("ISelSwitch - Shared-target 64-bit bitmask clustering + BST proven on x64 and ARM64") {
    // Mixed switch: 4 cases sharing target A (negative crossing 0: -2, 0, 3, 7) with block arg,
    // plus 5 distinct cases going to target B/C/D/E/F (exercises bitmask pre-cluster + BST tail).
    auto run_for_type = [](Type key_ty) {
        Module mod("isel_sw");
        Function* fn = mod.create_function("sw_cluster", Type::i32(), {key_ty});
        Builder b(mod);
        b.set_function(fn);
        BasicBlock* entry = b.append_block("entry");
        BasicBlock* tgt_shared = b.append_block("tgt_shared");
        BasicBlock* tgt_other = b.append_block("tgt_other");
        BasicBlock* tgt_def = b.append_block("tgt_def");
        Value* x = b.add_block_param(entry, key_ty);
        Value* p_shared = b.add_block_param(tgt_shared, Type::i32());
        Value* p_other = b.add_block_param(tgt_other, Type::i32());
        Value* p_def = b.add_block_param(tgt_def, Type::i32());

        b.position_at_end(entry);
        Value* v100 = b.build_iconst_i32(100);
        Value* v200 = b.build_iconst_i32(200);
        Value* v300 = b.build_iconst_i32(300);
        Value* v400 = b.build_iconst_i32(400);
        Value* v500 = b.build_iconst_i32(500);
        Value* v600 = b.build_iconst_i32(600);
        Value* vdef = b.build_iconst_i32(-7);

        std::vector<SwitchCase> cases = {
            {-2,  {tgt_shared, {v100}}},
            {0,   {tgt_shared, {v100}}},
            {3,   {tgt_shared, {v100}}},
            {7,   {tgt_shared, {v100}}},
            {100, {tgt_other,  {v200}}},
            {200, {tgt_other,  {v300}}},
            {300, {tgt_other,  {v400}}},
            {400, {tgt_other,  {v500}}},
            {500, {tgt_other,  {v600}}},
        };
        Value* def_args[1] = {vdef};
        b.build_switch(x, tgt_def, Span<Value* const>(def_args, 1), Span<const SwitchCase>(cases.data(), cases.size()));

        b.position_at_end(tgt_shared);
        b.build_ret(b.build_add(p_shared, b.build_iconst_i32(1)));
        b.position_at_end(tgt_other);
        b.build_ret(b.build_add(p_other, b.build_iconst_i32(2)));
        b.position_at_end(tgt_def);
        b.build_ret(p_def);
        fn->rebuild_cfg_predecessors();

        REQUIRE(verify_function(*fn));
        EquivOptions opts;
        opts.max_sat_conflicts = 25000;
        REQUIRE(verify_x64_isel(*fn, /*avx=*/false, opts).is_equivalent());
        REQUIRE(verify_arm64_isel(*fn, opts).is_equivalent());

        codegen::JitExecutionEngine jit(Target::host());
        REQUIRE(jit.compile_and_load(mod));
        auto expect = [](int64_t k) -> int32_t {
            if (k == -2 || k == 0 || k == 3 || k == 7) return 101;
            if (k == 100) return 202;
            if (k == 200) return 302;
            if (k == 300) return 402;
            if (k == 400) return 502;
            if (k == 500) return 602;
            return -7;
        };
        std::vector<int64_t> probes = {-66, -3, -2, -1, 0, 1, 3, 6, 7, 8, 62, 64, 99, 100, 200, 300, 400, 500, 501};
        if (key_ty == Type::i32()) {
            auto fptr = jit.get_function_ptr<int32_t (*)(int32_t)>("sw_cluster");
            REQUIRE(fptr != nullptr);
            for (int64_t k : probes) REQUIRE(fptr(static_cast<int32_t>(k)) == expect(k));
            REQUIRE(fptr(INT32_MIN) == -7);
            REQUIRE(fptr(INT32_MAX) == -7);
        } else {
            auto fptr = jit.get_function_ptr<int32_t (*)(int64_t)>("sw_cluster");
            REQUIRE(fptr != nullptr);
            for (int64_t k : probes) REQUIRE(fptr(k) == expect(k));
            REQUIRE(fptr(INT64_MIN) == -7);
            REQUIRE(fptr(INT64_MAX) == -7);
        }
    };

    run_for_type(Type::i32());
    run_for_type(Type::i64());
}
