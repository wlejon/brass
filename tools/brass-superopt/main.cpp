#include <brass/superopt/hotloop_corpus.hpp>
#include <brass/superopt/topology_search.hpp>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    brass::superopt::TopologySearchOptions opts;
    std::string inc_path;
    std::string json_path;
    std::string mir_dir;
    std::string emit_mir_path;
    bool hotloops_mode = false;
    uint32_t max_depth = 3;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--hotloops") {
            hotloops_mode = true;
        } else if (arg == "--mir-dir" && i + 1 < argc) {
            mir_dir = argv[++i];
        } else if (arg == "--emit-mir" && i + 1 < argc) {
            emit_mir_path = argv[++i];
        } else if (arg == "--max-depth" && i + 1 < argc) {
            max_depth = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        } else if (arg == "--emit-inc" && i + 1 < argc) {
            inc_path = argv[++i];
        } else if (arg == "--report-json" && i + 1 < argc) {
            json_path = argv[++i];
        } else if (arg == "--seed" && i + 1 < argc) {
            opts.seed = std::strtoull(argv[++i], nullptr, 0);
        } else if (arg == "--budget" && i + 1 < argc) {
            opts.evo_budget = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        } else if (arg == "--no-arm64") {
            opts.verify_arm64 = false;
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: brass-superopt [--hotloops] [--mir-dir <dir>] [--max-depth <D>] "
                         "[--emit-inc <path>] [--emit-mir <path>] [--report-json <path>] "
                         "[--seed <u64>] [--budget <N>] [--no-arm64]\n";
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 1;
        }
    }

    if (hotloops_mode) {
        std::cout << "[brass-superopt] Running greedy 4-gate hotloop discovery baseline...\n";
        auto corpus = brass::superopt::build_default_hotloop_corpus();
        if (!mir_dir.empty()) {
            auto extra = brass::superopt::load_hotloops_from_mir_path(mir_dir);
            for (auto& e : extra) corpus.push_back(std::move(e));
        }
        brass::superopt::HotloopEvalConfig hcfg;
        hcfg.seed = opts.seed;
        hcfg.run_gate3_arm64 = opts.verify_arm64;
        auto winners = brass::superopt::run_greedy_hotloop_discovery(corpus, max_depth, hcfg);

        brass::superopt::HotloopRuleSummary summary;
        double log_sum = 0.0;
        uint32_t timed = 0;
        std::cout << std::fixed << std::setprecision(3);
        for (const auto& w : winners) {
            if (!w.actions.empty() && w.eval.fully_proven) {
                ++summary.proven_winners;
                ++summary.total_smt_proofs;
            }
            if (w.eval.geomean_speedup > 0.0) {
                log_sum += std::log(std::max(1.0, w.eval.geomean_speedup));
                ++timed;
            }
            std::cout << "  " << std::left << std::setw(28) << w.name
                      << " speedup=" << w.eval.geomean_speedup << "x"
                      << " (N64=" << w.eval.speedup_n64 << "x N4096=" << w.eval.speedup_n4096 << "x) [";
            for (size_t j = 0; j < w.actions.size(); ++j) {
                if (j > 0) std::cout << " -> ";
                std::cout << brass::superopt::hotloop_action_name(w.actions[j]);
            }
            std::cout << "]\n";
        }
        summary.geomean_speedup = (timed > 0) ? std::exp(log_sum / static_cast<double>(timed)) : 1.0;
        std::cout << "Geomean speedup: " << summary.geomean_speedup << "x (" << summary.proven_winners
                  << "/" << winners.size() << " proven wins)\n";

        if (!inc_path.empty()) {
            brass::superopt::write_text_file(inc_path, brass::superopt::emit_hotloop_rules_inc(winners, summary));
        }
        if (!json_path.empty()) {
            brass::superopt::write_text_file(json_path, brass::superopt::emit_hotloop_receipts_json(winners, summary));
        }
        if (!emit_mir_path.empty()) {
            brass::superopt::write_text_file(emit_mir_path, brass::superopt::emit_hotloop_winners_mir(winners));
        }
        return 0;
    }

    std::cout << "[brass-superopt] Running offline fuzz/CEGIS -> MIR+x64+ARM64 SMT -> JIT hardware discovery...\n";
    auto report = brass::superopt::run_default_discovery_corpus(opts);

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "\n=== PredicateSet Topologies ===\n";
    for (const auto& pr : report.predicates) {
        std::cout << "  " << std::left << std::setw(22) << pr.spec.name
                  << " winner=" << std::setw(18) << brass::superopt::to_string(pr.winner)
                  << " base=" << pr.baseline_ns << "ns win=" << pr.winner_ns << "ns"
                  << " speedup=" << pr.speedup << "x"
                  << " smt=" << pr.smt_proofs_passed << " cegis_rej=" << pr.cegis_rejections << "\n";
    }
    std::cout << "\n=== ConstMapSwitch Topologies ===\n";
    for (const auto& sr : report.switches) {
        std::cout << "  " << std::left << std::setw(22) << sr.spec.name
                  << " winner=" << std::setw(20) << brass::superopt::to_string(sr.winner)
                  << " base=" << sr.baseline_ns << "ns win=" << sr.winner_ns << "ns"
                  << " speedup=" << sr.speedup << "x"
                  << " smt=" << sr.smt_proofs_passed << " cegis_rej=" << sr.cegis_rejections << "\n";
    }
    std::cout << "\n=== Summary ===\n"
              << "  Predicate geomean speedup: " << report.thresholds.geo_predicate_speedup << "x\n"
              << "  Switch geomean speedup:    " << report.thresholds.geo_switch_speedup << "x\n"
              << "  Total SMT proofs passed:   " << report.thresholds.total_smt_proofs << "\n"
              << "  Total CEGIS rejections:    " << report.thresholds.total_cegis_rejections << "\n";

    if (!inc_path.empty()) {
        std::string inc = brass::superopt::emit_thresholds_inc(report);
        if (!brass::superopt::write_text_file(inc_path, inc)) {
            std::cerr << "Failed to write " << inc_path << "\n";
            return 1;
        }
        std::cout << "Wrote " << inc_path << "\n";
    }
    if (!json_path.empty()) {
        std::string js = brass::superopt::emit_discovery_report_json(report);
        if (!brass::superopt::write_text_file(json_path, js)) {
            std::cerr << "Failed to write " << json_path << "\n";
            return 1;
        }
        std::cout << "Wrote " << json_path << "\n";
    }
    return 0;
}
