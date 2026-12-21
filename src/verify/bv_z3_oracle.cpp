// Differential check of solve_nonzero against an external SMT solver (Z3).
//
// Off unless BRASS_Z3_ORACLE names a log file. Then every Sat or Unsat that
// solve_nonzero answers is exported (export_smt2, the query's cone), run
// through z3, and one tab-separated line is appended to the log:
//
//   id  brass  z3  class  theory  cone_nodes  z3_ms
//
// brass and z3 are sat / unsat (z3 also unknown or error). theory is bv
// (exported exactly), fp (in SMT-LIB's FP theory, a NaN's payload z3's
// choice), uf/array (what has no export is a free value, so z3 sees an
// over-approximation), or icp: a refutation by solve_fp_icp called directly,
// as mir_value_prover and bronze's solver do.
// class is the verdict:
//
//   agree             both said the same thing
//   UNSOUND           brass said unsat; z3's model, evaluated by brass's own
//                     evaluator (eval_concrete), satisfies the query: brass
//                     was wrong by its own semantics
//   EXPORT_MISMATCH   a bv query where z3's model (or brass's) does not
//                     evaluate the way z3 says: the SMT-LIB export and
//                     eval_concrete disagree on some operator
//   BAD_SAT_MODEL     brass said sat with a model that does not satisfy the
//                     query under eval_concrete
//   SAT_VS_UNSAT      brass said sat, z3 unsat on a non-bv query
//   inconclusive      brass unsat, z3 sat on a non-bv query, and z3's model
//                     does not replay (the free values stood in for floats)
//   z3_unknown        z3 gave up within its timeout or failed to parse
//
// A query whose class is not agree keeps its .smt2 file beside the log
// (BRASS_Z3_ORACLE_KEEP=1 keeps every file). BRASS_Z3_BIN names the z3
// binary (default z3 on PATH), BRASS_Z3_TIMEOUT its timeout in seconds
// (default 10). BRASS_Z3_ORACLE_MUTATE=N reports every Nth Sat to the oracle
// as Unsat (the compile still sees the real answer), to show the check flags
// a wrong Unsat. At most four z3 processes run at once.
#include "bv_solver.hpp"
#include <brass/core/env.hpp>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#if defined(_WIN32)
#include <process.h>
#define getpid _getpid
#define popen _popen
#define pclose _pclose
#else
#include <unistd.h>
#endif
#include <fstream>
#include <mutex>
#include <semaphore>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace brass::verify {

namespace {

struct OracleConfig {
    bool enabled = false;
    std::string log_path;
    std::filesystem::path dir;
    std::string z3 = "z3";
    int timeout_s = 10;
    bool keep_all = false;
    uint64_t mutate_every = 0;
};

const OracleConfig& config() {
    static const OracleConfig cfg = [] {
        OracleConfig c;
        c.log_path = env_value("BRASS_Z3_ORACLE");
        if (c.log_path.empty()) return c;
        c.enabled = true;
        c.dir = std::filesystem::path(c.log_path).parent_path();
        if (c.dir.empty()) c.dir = ".";
        std::string bin = env_value("BRASS_Z3_BIN");
        if (!bin.empty()) c.z3 = bin;
        std::string t = env_value("BRASS_Z3_TIMEOUT");
        if (!t.empty()) c.timeout_s = std::max(1, std::atoi(t.c_str()));
        std::string k = env_value("BRASS_Z3_ORACLE_KEEP");
        c.keep_all = !k.empty() && k[0] != '0';
        std::string m = env_value("BRASS_Z3_ORACLE_MUTATE");
        if (!m.empty()) c.mutate_every = std::strtoull(m.c_str(), nullptr, 10);
        return c;
    }();
    return cfg;
}

std::counting_semaphore<4> g_z3_slots{4};
std::atomic<uint64_t> g_next_id{0};
std::atomic<uint64_t> g_sat_seen{0};
std::mutex g_log_mutex;

const char* theory_of(const BVContext& ctx, const std::vector<BVNodeId>& cone) {
    bool arrays = false;
    for (BVNodeId id : cone) {
        const BVOp op = ctx.nodes()[id].op;
        if (op == BVOp::UF) return "uf";
        if (op >= BVOp::FAdd && op <= BVOp::FNearbyInt) return "fp";
        if (op == BVOp::ArrayVar || op == BVOp::Select || op == BVOp::Store) arrays = true;
    }
    return arrays ? "array" : "bv";
}

// "#x0000002a" / "#b101" / "(_ bv42 32)" to a value.
bool parse_bv_literal(const std::string& s, size_t& pos, uint64_t& out) {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    if (s.compare(pos, 2, "#x") == 0) {
        pos += 2;
        size_t start = pos;
        while (pos < s.size() && std::isxdigit(static_cast<unsigned char>(s[pos]))) ++pos;
        out = std::strtoull(s.substr(start, pos - start).c_str(), nullptr, 16);
        return pos > start;
    }
    if (s.compare(pos, 2, "#b") == 0) {
        pos += 2;
        out = 0;
        size_t start = pos;
        while (pos < s.size() && (s[pos] == '0' || s[pos] == '1')) out = (out << 1) | uint64_t(s[pos++] - '0');
        return pos > start;
    }
    if (s.compare(pos, 5, "(_ bv") == 0) {
        pos += 5;
        size_t start = pos;
        while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
        out = std::strtoull(s.substr(start, pos - start).c_str(), nullptr, 10);
        return pos > start;
    }
    return false;
}

// Reads `((|x| #x..) (|y| #b..))` into a model over ctx.vars().
std::vector<uint64_t> parse_model(const BVContext& ctx, const std::vector<uint32_t>& cone_vars,
                                  const std::string& out) {
    std::vector<uint64_t> model(ctx.vars().size(), 0);
    for (uint32_t vi : cone_vars) {
        const std::string sym = smt2_var_symbol(ctx, vi);
        size_t at = out.find("(" + sym + " ");
        if (at == std::string::npos) continue;
        size_t pos = at + sym.size() + 2;
        uint64_t v = 0;
        if (parse_bv_literal(out, pos, v)) model[vi] = v & width_mask(ctx.vars()[vi].width);
    }
    return model;
}

std::string run_z3(const OracleConfig& cfg, const std::filesystem::path& file, double& ms) {
    std::string cmd = cfg.z3 + " -T:" + std::to_string(cfg.timeout_s) + " '" + file.string() + "' 2>&1";
    auto t0 = std::chrono::steady_clock::now();
    g_z3_slots.acquire();
    FILE* pipe = popen(cmd.c_str(), "r");
    std::string output;
    if (pipe) {
        char buf[4096];
        while (fgets(buf, sizeof(buf), pipe)) output += buf;
        pclose(pipe);
    }
    g_z3_slots.release();
    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return output;
}

} // namespace

void z3_oracle_check_icp(const BVContext& ctx, BVNodeId bad_cond, const FloatIcpOptions& opts,
                         const SolveOutcome& out) {
    // A Sat is a model eval_concrete has already checked.
    if (!config().enabled || out.status != SolveOutcome::Unsat) return;
    BVContext c = ctx;
    BVNodeId q = bad_cond;
    std::vector<BVNodeId> cone;
    std::vector<uint32_t> cone_vars;
    ctx.compute_cone(bad_cond, cone, cone_vars);
    for (uint32_t vi : cone_vars) {
        auto it = opts.int_var_bounds.find(vi);
        if (it == opts.int_var_bounds.end()) continue;
        const uint32_t w = c.vars()[vi].width;
        const BVNodeId v = c.vars()[vi].node_id;
        const BVNodeId lo = c.make_const(static_cast<uint64_t>(it->second.first) & width_mask(w), w);
        const BVNodeId hi = c.make_const(static_cast<uint64_t>(it->second.second) & width_mask(w), w);
        q = c.make_binary(BVOp::And, q, c.make_binary(BVOp::Sge, v, lo, 1), 1);
        q = c.make_binary(BVOp::And, q, c.make_binary(BVOp::Sle, v, hi, 1), 1);
    }
    z3_oracle_check(c, q, out, "icp");
}

void z3_oracle_check(const BVContext& ctx, BVNodeId bad_cond, const SolveOutcome& real, const char* label) {
    const OracleConfig& cfg = config();
    if (!cfg.enabled || real.status == SolveOutcome::Unknown) return;

    SolveOutcome::Status brass = real.status;
    bool mutated = false;
    if (brass == SolveOutcome::Sat && cfg.mutate_every) {
        if ((g_sat_seen.fetch_add(1, std::memory_order_relaxed) + 1) % cfg.mutate_every == 0) {
            brass = SolveOutcome::Unsat;
            mutated = true;
        }
    }

    std::vector<BVNodeId> cone;
    std::vector<uint32_t> cone_vars;
    ctx.compute_cone(bad_cond, cone, cone_vars);
    const char* theory = label ? label : theory_of(ctx, cone);
    const bool exact = std::string_view(theory) == "bv";

    const uint64_t id = g_next_id.fetch_add(1, std::memory_order_relaxed);
    std::ostringstream q;
    q << ctx.export_smt2(bad_cond, std::string("brass answered ") +
                                       (brass == SolveOutcome::Sat ? "sat" : "unsat") +
                                       (mutated ? " (mutated from sat)" : ""));
    if (!cone_vars.empty()) {
        q << "(get-value (";
        for (size_t i = 0; i < cone_vars.size(); ++i) {
            q << (i ? " " : "") << smt2_var_symbol(ctx, cone_vars[i]);
        }
        q << "))\n";
    }
    // The process id keeps processes that share one log apart.
    const std::string qname = "q" + std::to_string(getpid()) + "-" + std::to_string(id);
    std::filesystem::path file = cfg.dir / (qname + ".smt2");
    {
        std::ofstream ofs(file);
        ofs << q.str();
    }

    double ms = 0;
    const std::string out = run_z3(cfg, file, ms);
    const char* z3 = "unknown";
    if (out.rfind("unsat", 0) == 0) z3 = "unsat";
    else if (out.rfind("sat", 0) == 0) z3 = "sat";
    else if (out.find("error") != std::string::npos) z3 = "error";

    const std::string z3s = z3;
    const char* cls = "agree";
    if (z3s != "sat" && z3s != "unsat") {
        cls = "z3_unknown";
    } else if (brass == SolveOutcome::Sat) {
        // A model holds the variables, not the arrays' contents, so a query that
        // reads an array has only the two answers to compare.
        const bool reads_array = std::any_of(cone.begin(), cone.end(), [&](BVNodeId id) {
            return ctx.nodes()[id].op == BVOp::ArrayVar;
        });
        const bool model_ok = mutated || reads_array || ctx.eval_concrete(bad_cond, real.model) != 0;
        if (z3s == "sat") {
            cls = model_ok ? "agree" : "BAD_SAT_MODEL";
        } else {
            cls = !model_ok ? "BAD_SAT_MODEL" : (exact ? "EXPORT_MISMATCH" : "SAT_VS_UNSAT");
        }
    } else if (z3s == "sat") {
        const std::vector<uint64_t> model = parse_model(ctx, cone_vars, out);
        const bool replays = ctx.eval_concrete(bad_cond, model) != 0;
        if (replays) cls = mutated ? "UNSOUND(mutation)" : "UNSOUND";
        else cls = exact ? "EXPORT_MISMATCH" : "inconclusive";
    }

    const bool keep = cfg.keep_all || std::string_view(cls) != "agree";
    if (keep) {
        std::ofstream ofs(file, std::ios::app);
        ofs << "; z3 said:\n";
        std::istringstream lines(out);
        for (std::string line; std::getline(lines, line);) ofs << ";   " << line << "\n";
    } else {
        std::error_code ec;
        std::filesystem::remove(file, ec);
    }

    std::lock_guard<std::mutex> lock(g_log_mutex);
    std::ofstream log(cfg.log_path, std::ios::app);
    log << qname << '\t' << (brass == SolveOutcome::Sat ? "sat" : "unsat") << '\t' << z3s << '\t'
        << cls << '\t' << theory << '\t' << cone.size() << '\t' << static_cast<int64_t>(ms) << '\n';
}

} // namespace brass::verify
