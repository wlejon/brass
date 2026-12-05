#include <brass/superopt/topology_search.hpp>
#include <brass/superopt/topology_builders.hpp>

#include <brass/interpreter/interpreter.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/verify/smt_equiv.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_set>

namespace brass::superopt {

namespace {

uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

int64_t eval_fn_concrete(const Function& fn, Type arg_ty, Type ret_ty, int64_t x) {
    Interpreter interp;
    RuntimeValue arg = (arg_ty == Type::i32())
                           ? RuntimeValue::from_i32(static_cast<int32_t>(x))
                           : RuntimeValue::from_i64(x);
    RuntimeValue rv = interp.run(fn, {arg});
    return (ret_ty == Type::i32()) ? static_cast<int64_t>(rv.as_i32()) : rv.as_i64();
}

std::vector<int64_t> build_fuzz_bank(Type arg_ty, const std::vector<int64_t>& keys,
                                     uint32_t target_size, uint64_t seed) {
    std::vector<int64_t> bank;
    std::unordered_set<int64_t> seen;
    auto push = [&](int64_t v) {
        int64_t n = normalize_const(arg_ty, v);
        if (seen.insert(n).second) bank.push_back(n);
    };

    for (int64_t k : keys) {
        push(k);
        push(static_cast<int64_t>(static_cast<uint64_t>(k) + 1ULL));
        push(static_cast<int64_t>(static_cast<uint64_t>(k) - 1ULL));
        push(static_cast<int64_t>(static_cast<uint64_t>(k) + 64ULL));
        push(static_cast<int64_t>(static_cast<uint64_t>(k) ^ 1ULL));
    }
    static constexpr int64_t kEdges[] = {
        0, 1, -1, 2, -2, 31, 32, 63, 64, 65, 127, 128, 255, 256,
        65535, 65536, INT32_MIN, INT32_MAX, INT64_MIN, INT64_MAX
    };
    for (int64_t e : kEdges) push(e);
    uint64_t rng = seed ^ 0xCAFEBABE12345678ULL;
    while (bank.size() < target_size) {
        push(static_cast<int64_t>(splitmix64(rng)));
    }
    return bank;
}

bool passes_concrete_fuzz(const Function& spec_fn, const Function& cand_fn,
                          Type arg_ty, Type ret_ty, const std::vector<int64_t>& bank) {
    for (int64_t x : bank) {
        if (eval_fn_concrete(spec_fn, arg_ty, ret_ty, x) !=
            eval_fn_concrete(cand_fn, arg_ty, ret_ty, x)) {
            return false;
        }
    }
    return true;
}

struct GateResult {
    bool passed_fuzz = false;
    bool passed_mir_smt = false;
    bool passed_x64_smt = false;
    bool passed_arm64_smt = false;
    bool cegis_cex = false;
    std::string note;
};

GateResult verify_candidate_gates(const Function& spec_fn, const Function& cand_fn,
                                  Type arg_ty, Type ret_ty,
                                  std::vector<int64_t>& cegis_bank,
                                  const TopologySearchOptions& opts) {
    GateResult g;
    if (!verify_function(cand_fn)) {
        g.note = "MIR verifier failed";
        return g;
    }
    if (!passes_concrete_fuzz(spec_fn, cand_fn, arg_ty, ret_ty, cegis_bank)) {
        g.note = "Rejected by concrete fuzz/CEGIS bank";
        return g;
    }
    g.passed_fuzz = true;

    EquivOptions eopts;
    eopts.max_sat_conflicts = 25000;
    EquivResult mir_res = verify_mir_equivalence(spec_fn, cand_fn, eopts);
    if (!mir_res.is_equivalent()) {
        if (mir_res.is_counterexample() && !mir_res.counterexample.empty()) {
            int64_t cex = (arg_ty == Type::i32())
                              ? static_cast<int64_t>(mir_res.counterexample[0].as_i32())
                              : mir_res.counterexample[0].as_i64();
            cegis_bank.push_back(normalize_const(arg_ty, cex));
            g.cegis_cex = true;
            g.note = "MIR SMT counterexample added to CEGIS bank";
        } else {
            g.note = "MIR SMT proof not equivalent: " + mir_res.diagnostic;
        }
        return g;
    }
    g.passed_mir_smt = true;

    if (opts.verify_x64) {
        EquivResult x64_res = verify_x64_isel(cand_fn, /*avx=*/false, eopts);
        if (!x64_res.is_equivalent()) {
            g.note = "x64 ISel SMT failed: " + x64_res.diagnostic;
            return g;
        }
        g.passed_x64_smt = true;
    } else {
        g.passed_x64_smt = true;
    }

    if (opts.verify_arm64) {
        EquivResult arm_res = verify_arm64_isel(cand_fn, eopts);
        if (!arm_res.is_equivalent()) {
            g.note = "ARM64 ISel SMT failed: " + arm_res.diagnostic;
            return g;
        }
        g.passed_arm64_smt = true;
    } else {
        g.passed_arm64_smt = true;
    }
    return g;
}

// Evolutionary / enumerative BV DAG mutator for Domain A predicate sets:
// explores algebraic combinations (`sub`, `xor`, `and`, `ule`, `eq`) with
// mutated constants/masks seeded from `pa` (exercises CEGIS rejection & discovery).
Function* build_evolved_bv_candidate(Module& mod, const std::string& fn_name,
                                     const PredicateSetSpec& spec, const PredicateAnalysis& pa,
                                     uint32_t arm, uint64_t& rng) {
    if (pa.sorted_unique.empty()) return nullptr;
    Function* fn = mod.create_function(fn_name, Type::i32(), {spec.key_type});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    Value* x = b.add_block_param(entry, spec.key_type);
    b.position_at_end(entry);

    auto iconst = [&](int64_t v) -> Value* {
        return (spec.key_type == Type::i32()) ? b.build_iconst_i32(static_cast<int32_t>(v))
                                              : b.build_iconst_i64(v);
    };

    Value* pred = nullptr;
    const uint64_t r = splitmix64(rng);
    switch (arm % 4) {
        case 0: {
            // Mutated offset-range test: `ule(sub(x, lo + jitter), span + jitter2)`
            int64_t j1 = static_cast<int64_t>(r % 3) - 1;
            int64_t j2 = static_cast<int64_t>((r >> 4) % 3) - 1;
            Value* d = b.build_sub(x, iconst(pa.lo + j1));
            pred = b.build_ule(d, iconst(static_cast<int64_t>(pa.span) + j2));
            break;
        }
        case 1: {
            // Mutated bitmask test: `eq(and(x, mask), target)`
            uint64_t bit = 1ULL << (r % (spec.key_type == Type::i32() ? 32u : 64u));
            uint64_t mask = (pa.single_bit_mask ? pa.fixed_mask : ~bit);
            if ((r & 1ULL) != 0) mask ^= bit;
            uint64_t target = static_cast<uint64_t>(pa.lo) & mask;
            pred = b.build_eq(b.build_and(x, iconst(static_cast<int64_t>(mask))),
                              iconst(static_cast<int64_t>(target)));
            break;
        }
        case 2: {
            // Mutated 64-bit shift-mask: occasionally drops range check or flips a mask bit (caught by Gate 1/2!)
            uint64_t m = pa.fits_bitmask64 ? pa.bitmask64 : (1ULL | (1ULL << 1));
            if ((r % 5) == 0) m ^= (1ULL << ((r >> 8) & 63u));
            Value* d = b.build_sub(x, iconst(pa.lo));
            Value* d64 = (spec.key_type == Type::i32()) ? b.build_zext_i64(d) : d;
            Value* sh = b.build_and(d64, b.build_iconst_i64(63));
            Value* bit = b.build_trunc_i32(b.build_and(b.build_lshr(b.build_iconst_i64(static_cast<int64_t>(m)), sh),
                                                       b.build_iconst_i64(1)));
            if ((r % 3) == 0) {
                pred = bit; // Missing range guard -> caught by Fuzz/SMT CEGIS!
            } else {
                Value* in = b.build_ule(d, iconst(static_cast<int64_t>(pa.span)));
                pred = b.build_and(in, bit);
            }
            break;
        }
        default: {
            // XOR-range form: `(x ^ c0) <= bound` (exact for aligned power-of-2 intervals!)
            uint64_t bound = pa.span;
            if ((r & 3ULL) == 0) bound ^= 1ULL;
            pred = b.build_ule(b.build_xor(x, iconst(pa.lo)), iconst(static_cast<int64_t>(bound)));
            break;
        }
    }
    if (spec.negated) pred = b.build_xor(pred, b.build_iconst_i32(1));
    b.build_ret(pred);
    fn->rebuild_cfg_predecessors();
    return fn;
}

} // namespace

PredicateDiscoveryResult discover_predicate_topology(const PredicateSetSpec& spec,
                                                     const TopologySearchOptions& opts) {
    PredicateDiscoveryResult out;
    out.spec = spec;

    Module spec_mod("pred_spec");
    Function* spec_fn = build_predicate_candidate(spec_mod, "spec", spec, PredicateTopologyKind::LinearOrChain);
    if (!spec_fn) return out;

    JitBenchResult base_bench = benchmark_mir_function(*spec_fn, spec.constants, opts.bench);
    out.baseline_ns = base_bench.ok ? base_bench.score_ns : 0.0;
    out.winner = PredicateTopologyKind::LinearOrChain;
    out.winner_ns = out.baseline_ns;
    out.speedup = 1.0;

    {
        CandidateTrialReport rep;
        rep.family = to_string(PredicateTopologyKind::LinearOrChain);
        rep.passed_fuzz = true;
        rep.passed_mir_smt = true;
        rep.passed_x64_smt = true;
        rep.passed_arm64_smt = true;
        rep.timed = base_bench.ok;
        rep.uniform_ns = base_bench.uniform_ns_per_elem;
        rep.skewed_ns = base_bench.skewed_ns_per_elem;
        rep.score_ns = base_bench.score_ns;
        rep.code_bytes = base_bench.code_bytes;
        rep.note = "baseline";
        out.trials.push_back(std::move(rep));
    }

    std::vector<int64_t> cegis_bank = build_fuzz_bank(spec.key_type, spec.constants, opts.fuzz_vectors, opts.seed);
    PredicateAnalysis pa = analyze_predicate_set(spec.key_type, spec.constants);

    const PredicateTopologyKind families[] = {
        PredicateTopologyKind::ContiguousRange,
        PredicateTopologyKind::SingleBitMaskEq,
        PredicateTopologyKind::StridedRangeMask,
        PredicateTopologyKind::BitmaskSet64,
        PredicateTopologyKind::BalancedOrTree,
    };

    for (PredicateTopologyKind kind : families) {
        Module cand_mod("pred_cand");
        Function* cand_fn = build_predicate_candidate(cand_mod, "cand", spec, kind);
        if (!cand_fn) continue;

        GateResult g = verify_candidate_gates(*spec_fn, *cand_fn, spec.key_type, Type::i32(), cegis_bank, opts);
        CandidateTrialReport rep;
        rep.family = to_string(kind);
        rep.passed_fuzz = g.passed_fuzz;
        rep.passed_mir_smt = g.passed_mir_smt;
        rep.passed_x64_smt = g.passed_x64_smt;
        rep.passed_arm64_smt = g.passed_arm64_smt;
        rep.note = g.note;
        if (!g.passed_fuzz || g.cegis_cex) ++out.cegis_rejections;

        if (g.passed_fuzz && g.passed_mir_smt && g.passed_x64_smt && g.passed_arm64_smt) {
            ++out.smt_proofs_passed;
            JitBenchResult br = benchmark_mir_function(*cand_fn, spec.constants, opts.bench);
            rep.timed = br.ok;
            rep.uniform_ns = br.uniform_ns_per_elem;
            rep.skewed_ns = br.skewed_ns_per_elem;
            rep.score_ns = br.score_ns;
            rep.code_bytes = br.code_bytes;
            if (br.ok && out.baseline_ns > 0.0 &&
                br.score_ns * opts.min_speedup_ratio <= out.baseline_ns &&
                br.score_ns < out.winner_ns) {
                out.winner = kind;
                out.winner_ns = br.score_ns;
                out.speedup = out.baseline_ns / out.winner_ns;
            }
        }
        out.trials.push_back(std::move(rep));
    }

    // UCB1 multi-armed bandit over evolutionary BV DAG mutations.
    constexpr uint32_t kArms = 4;
    uint32_t arm_pulls[kArms] = {0, 0, 0, 0};
    double arm_reward[kArms] = {0.0, 0.0, 0.0, 0.0};
    uint64_t rng = opts.seed ^ (spec.constants.size() * 0x9E3779B97F4A7C15ULL);
    for (uint32_t step = 0; step < opts.evo_budget; ++step) {
        uint32_t arm = step < kArms ? step : 0;
        if (step >= kArms) {
            double best_ucb = -1.0;
            for (uint32_t a = 0; a < kArms; ++a) {
                double avg = arm_reward[a] / static_cast<double>(arm_pulls[a]);
                double ucb = avg + std::sqrt(2.0 * std::log(static_cast<double>(step + 1)) /
                                             static_cast<double>(arm_pulls[a]));
                if (ucb > best_ucb) {
                    best_ucb = ucb;
                    arm = a;
                }
            }
        }
        ++arm_pulls[arm];
        Module evo_mod("pred_evo");
        Function* evo_fn = build_evolved_bv_candidate(evo_mod, "evo", spec, pa, arm, rng);
        if (!evo_fn) continue;
        GateResult g = verify_candidate_gates(*spec_fn, *evo_fn, spec.key_type, Type::i32(), cegis_bank, opts);
        if (!g.passed_fuzz || g.cegis_cex) {
            ++out.cegis_rejections;
            continue;
        }
        if (g.passed_mir_smt && g.passed_x64_smt && g.passed_arm64_smt) {
            ++out.smt_proofs_passed;
            JitBenchResult br = benchmark_mir_function(*evo_fn, spec.constants, opts.bench);
            if (br.ok && out.baseline_ns > 0.0) {
                double ratio = out.baseline_ns / std::max(br.score_ns, 1e-6);
                arm_reward[arm] += ratio;
                if (br.score_ns * opts.min_speedup_ratio <= out.baseline_ns && br.score_ns < out.winner_ns) {
                    out.winner = PredicateTopologyKind::EvolvedBvDag;
                    out.winner_ns = br.score_ns;
                    out.speedup = ratio;
                    CandidateTrialReport rep;
                    rep.family = "EvolvedBvDag(arm=" + std::to_string(arm) + ")";
                    rep.passed_fuzz = true;
                    rep.passed_mir_smt = true;
                    rep.passed_x64_smt = true;
                    rep.passed_arm64_smt = true;
                    rep.timed = true;
                    rep.uniform_ns = br.uniform_ns_per_elem;
                    rep.skewed_ns = br.skewed_ns_per_elem;
                    rep.score_ns = br.score_ns;
                    rep.code_bytes = br.code_bytes;
                    rep.note = "evolved winner";
                    out.trials.push_back(std::move(rep));
                }
            }
        }
    }

    return out;
}

SwitchDiscoveryResult discover_switch_topology(const ConstMapSwitchSpec& spec,
                                               const TopologySearchOptions& opts) {
    SwitchDiscoveryResult out;
    out.spec = spec;

    Module spec_mod("sw_spec");
    Function* spec_fn = build_switch_candidate(spec_mod, "spec", spec, SwitchTopologyKind::SwitchBaseline);
    if (!spec_fn) return out;

    std::vector<int64_t> keys;
    keys.reserve(spec.cases.size());
    for (const auto& [k, v] : spec.cases) keys.push_back(k);

    JitBenchResult base_bench = benchmark_mir_function(*spec_fn, keys, opts.bench);
    out.baseline_ns = base_bench.ok ? base_bench.score_ns : 0.0;
    out.winner = SwitchTopologyKind::SwitchBaseline;
    out.winner_ns = out.baseline_ns;
    out.speedup = 1.0;

    {
        CandidateTrialReport rep;
        rep.family = to_string(SwitchTopologyKind::SwitchBaseline);
        rep.passed_fuzz = true;
        rep.passed_mir_smt = true;
        rep.passed_x64_smt = true;
        rep.passed_arm64_smt = true;
        rep.timed = base_bench.ok;
        rep.uniform_ns = base_bench.uniform_ns_per_elem;
        rep.skewed_ns = base_bench.skewed_ns_per_elem;
        rep.score_ns = base_bench.score_ns;
        rep.code_bytes = base_bench.code_bytes;
        rep.note = "baseline";
        out.trials.push_back(std::move(rep));
    }

    std::vector<int64_t> cegis_bank = build_fuzz_bank(spec.key_type, keys, opts.fuzz_vectors, opts.seed + 7);
    const SwitchTopologyKind families[] = {
        SwitchTopologyKind::BitPackedLookup64,
        SwitchTopologyKind::PerfectHashRegLookup,
        SwitchTopologyKind::LinearSelectChain,
        SwitchTopologyKind::BalancedBranchBST,
    };

    for (SwitchTopologyKind kind : families) {
        Module cand_mod("sw_cand");
        Function* cand_fn = build_switch_candidate(cand_mod, "cand", spec, kind);
        if (!cand_fn) continue;

        GateResult g = verify_candidate_gates(*spec_fn, *cand_fn, spec.key_type, spec.val_type, cegis_bank, opts);
        CandidateTrialReport rep;
        rep.family = to_string(kind);
        rep.passed_fuzz = g.passed_fuzz;
        rep.passed_mir_smt = g.passed_mir_smt;
        rep.passed_x64_smt = g.passed_x64_smt;
        rep.passed_arm64_smt = g.passed_arm64_smt;
        rep.note = g.note;
        if (!g.passed_fuzz || g.cegis_cex) ++out.cegis_rejections;

        if (g.passed_fuzz && g.passed_mir_smt && g.passed_x64_smt && g.passed_arm64_smt) {
            ++out.smt_proofs_passed;
            JitBenchResult br = benchmark_mir_function(*cand_fn, keys, opts.bench);
            rep.timed = br.ok;
            rep.uniform_ns = br.uniform_ns_per_elem;
            rep.skewed_ns = br.skewed_ns_per_elem;
            rep.score_ns = br.score_ns;
            rep.code_bytes = br.code_bytes;
            if (br.ok && out.baseline_ns > 0.0 &&
                br.score_ns * opts.min_speedup_ratio <= out.baseline_ns &&
                br.score_ns < out.winner_ns) {
                out.winner = kind;
                out.winner_ns = br.score_ns;
                out.speedup = out.baseline_ns / out.winner_ns;
            }
        }
        out.trials.push_back(std::move(rep));
    }

    return out;
}

DiscoveryCorpusReport run_default_discovery_corpus(const TopologySearchOptions& opts) {
    DiscoveryCorpusReport rep;

    const std::vector<PredicateSetSpec> pred_specs = {
        {"ascii_ws_k4", Type::i32(), {9, 10, 13, 32}, false},
        {"json_delim_k6", Type::i32(), {44, 58, 91, 93, 123, 125}, false},
        {"hex_sep_k3", Type::i32(), {32, 44, 59}, false},
        {"contig_digits_k10", Type::i32(), {48, 49, 50, 51, 52, 53, 54, 55, 56, 57}, false},
        {"single_bit_case_k2", Type::i32(), {65, 97}, false},
        {"strided_even_k6", Type::i32(), {10, 12, 14, 16, 18, 20}, false},
        {"neg_tokens_k5", Type::i32(), {-3, -1, 0, 2, 5}, false},
        {"dense_tokens_k8", Type::i32(), {100, 102, 105, 108, 111, 119, 127, 133}, false},
        {"sparse_tags_k8_i64", Type::i64(), {10, 1000, 2000, 3000, 4000, 5000, 6000, 7000}, false},
        {"negated_ws_k4", Type::i32(), {9, 10, 13, 32}, true},
    };

    const std::vector<ConstMapSwitchSpec> sw_specs = {
        {"dense_bool_k4", Type::i32(), Type::i32(), {{10, 1}, {13, 1}, {17, 1}, {22, 1}}, 0},
        {"dense_2bit_k5", Type::i32(), Type::i32(), {{0, 1}, {2, 2}, {5, 3}, {9, 1}, {14, 2}}, 0},
        {"dense_4bit_k6", Type::i32(), Type::i32(), {{10, 1}, {11, 3}, {13, 5}, {16, 7}, {18, 9}, {21, 11}}, 0},
        {"dense_affine_k4", Type::i32(), Type::i32(), {{40, 100}, {41, 108}, {43, 124}, {46, 148}}, 92},
        {"sparse_ascii_ph_k6", Type::i32(), Type::i32(), {{40, 1}, {41, 2}, {91, 3}, {93, 4}, {123, 5}, {125, 6}}, 0},
        {"sparse_opcodes_ph_k4", Type::i32(), Type::i32(), {{10, 4}, {77, 8}, {154, 12}, {231, 16}}, 0},
        {"sparse_ast_ph16_k4", Type::i32(), Type::i32(), {{120, 10}, {412, 20}, {1024, 30}, {2450, 40}}, 0},
        {"sparse_wide_i64_k5", Type::i64(), Type::i64(), {{100000, 7}, {200000, 13}, {300000, 19}, {400000, 29}, {500000, 37}}, -1},
    };

    double pred_log_sum = 0.0;
    for (const auto& s : pred_specs) {
        auto r = discover_predicate_topology(s, opts);
        pred_log_sum += std::log(std::max(r.speedup, 1.0));
        rep.thresholds.total_smt_proofs += r.smt_proofs_passed;
        rep.thresholds.total_cegis_rejections += r.cegis_rejections;
        rep.predicates.push_back(std::move(r));
    }
    if (!rep.predicates.empty()) {
        rep.thresholds.geo_predicate_speedup = std::exp(pred_log_sum / static_cast<double>(rep.predicates.size()));
    }

    double sw_log_sum = 0.0;
    for (const auto& s : sw_specs) {
        auto r = discover_switch_topology(s, opts);
        sw_log_sum += std::log(std::max(r.speedup, 1.0));
        rep.thresholds.total_smt_proofs += r.smt_proofs_passed;
        rep.thresholds.total_cegis_rejections += r.cegis_rejections;
        rep.switches.push_back(std::move(r));
    }
    if (!rep.switches.empty()) {
        rep.thresholds.geo_switch_speedup = std::exp(sw_log_sum / static_cast<double>(rep.switches.size()));
    }

    // Derive empirical crossover thresholds from verified hardware winners.
    uint32_t min_bitmask_k = 64;
    for (const auto& pr : rep.predicates) {
        if (pr.winner == PredicateTopologyKind::BitmaskSet64 && pr.spec.constants.size() < min_bitmask_k) {
            min_bitmask_k = static_cast<uint32_t>(pr.spec.constants.size());
        }
    }
    if (min_bitmask_k <= 16) rep.thresholds.min_bitmask_set_cardinality = std::max<uint32_t>(3, min_bitmask_k);

    uint32_t min_bitpacked_k = 64;
    uint32_t min_ph_k = 64;
    for (const auto& sr : rep.switches) {
        if (sr.winner == SwitchTopologyKind::BitPackedLookup64 && sr.spec.cases.size() < min_bitpacked_k) {
            min_bitpacked_k = static_cast<uint32_t>(sr.spec.cases.size());
        }
        if (sr.winner == SwitchTopologyKind::PerfectHashRegLookup && sr.spec.cases.size() < min_ph_k) {
            min_ph_k = static_cast<uint32_t>(sr.spec.cases.size());
        }
    }
    if (min_bitpacked_k <= 8) rep.thresholds.min_bitpacked_switch_cases = std::max<uint32_t>(3, min_bitpacked_k);
    if (min_ph_k <= 8) rep.thresholds.min_perfect_hash_switch_cases = std::max<uint32_t>(3, min_ph_k);

    return rep;
}

} // namespace brass::superopt
