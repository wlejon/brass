#include <brass/superopt/topology_search.hpp>

#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    brass::superopt::TopologySearchOptions opts;
    std::string inc_path;
    std::string json_path;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--emit-inc" && i + 1 < argc) {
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
            std::cout << "Usage: brass-superopt [--emit-inc <path>] [--report-json <path>] "
                         "[--seed <u64>] [--budget <N>]\n";
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 1;
        }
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
