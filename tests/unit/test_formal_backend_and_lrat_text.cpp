#include "test_framework.hpp"

#include <brass/codegen/kernel_jit.hpp>
#include <brass/codegen/lir.hpp>
#include <brass/mir/autodiff.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/module.hpp>
#include <brass/target/aarch64/aarch64_isel.hpp>
#include <brass/target/calling_conv.hpp>
#include <brass/target/spirv_target.hpp>
#include <brass/target/target.hpp>
#include <brass/target/x64/x64_isel.hpp>
#include <brass/verify/autodiff_verify.hpp>
#include <brass/verify/bv_solver.hpp>
#include <brass/verify/gpu_proof_receipt.hpp>
#include <brass/verify/sat_proof.hpp>
#include <brass/verify/smt_equiv.hpp>

#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace brass;
using namespace brass::codegen;
using namespace brass::verify;

namespace {

// Strict non-throwing signed 64-bit integer parser (zero trailing garbage, no UB).
bool parse_strict_i64(std::string_view tok, int64_t& out) noexcept {
    if (tok.empty()) return false;
    const char* begin = tok.data();
    const char* end = tok.data() + tok.size();
    int64_t v = 0;
    auto [ptr, ec] = std::from_chars(begin, end, v);
    if (ec != std::errc{} || ptr != end) return false;
    out = v;
    return true;
}

std::vector<std::string_view> split_ws_tokens(std::string_view line) {
    std::vector<std::string_view> toks;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r' || line[i] == '\n')) ++i;
        if (i >= line.size()) break;
        size_t j = i;
        while (j < line.size() && line[j] != ' ' && line[j] != '\t' && line[j] != '\r' && line[j] != '\n') ++j;
        toks.push_back(line.substr(i, j - i));
        i = j;
    }
    return toks;
}

// ============================================================================
// Independent Clean-Room DIMACS CNF + LRAT ASCII Text Parser & Verifier
// (Zero calls into brass::verify::verify_lrat_proof / verify_rup_proof / CDCL!)
// Strictly validates every token, bounds `num_vars <= INT32_MAX` (preventing
// `INT32_MIN` negation UB), and rejects trailing garbage on all line formats.
// ============================================================================
struct CleanroomLratResult {
    bool ok = false;
    uint64_t parsed_clauses = 0;
    uint64_t verified_adds = 0;
    uint64_t verified_dels = 0;
    std::string error;
};

CleanroomLratResult cleanroom_verify_dimacs_and_lrat_text(
    const std::string& dimacs_cnf,
    const std::string& lrat_text
) {
    CleanroomLratResult out;
    auto fail = [&](std::string msg) {
        out.ok = false;
        out.error = std::move(msg);
        return out;
    };

    // 1) Parse DIMACS CNF header & clauses (1-indexed clause IDs 1..num_clauses).
    uint32_t num_vars = 0;
    uint64_t declared_clauses = 0;
    bool seen_header = false;
    std::unordered_map<uint64_t, std::vector<int32_t>> db;
    std::unordered_set<uint64_t> all_used_ids;
    std::vector<int32_t> cur_clause;

    {
        std::istringstream iss(dimacs_cnf);
        std::string line;
        while (std::getline(iss, line)) {
            auto toks = split_ws_tokens(line);
            if (toks.empty() || toks[0] == "c" || toks[0][0] == 'c') continue;
            if (toks[0] == "p") {
                if (seen_header) return fail("duplicate DIMACS p-line");
                if (toks.size() != 4 || toks[1] != "cnf") return fail("malformed DIMACS header");
                int64_t nv = -1, nc = -1;
                if (!parse_strict_i64(toks[2], nv) || !parse_strict_i64(toks[3], nc)) {
                    return fail("non-integer DIMACS header field");
                }
                if (nv < 0 || nv > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) || nc < 0) {
                    return fail("DIMACS header num_vars/num_clauses out of valid int32 range");
                }
                num_vars = static_cast<uint32_t>(nv);
                declared_clauses = static_cast<uint64_t>(nc);
                seen_header = true;
                continue;
            }
            if (!seen_header) return fail("clause appeared before DIMACS header");
            for (std::string_view tok : toks) {
                int64_t lit64 = 0;
                if (!parse_strict_i64(tok, lit64)) return fail("malformed token in DIMACS clause");
                if (lit64 == 0) {
                    const uint64_t cid = out.parsed_clauses + 1;
                    db.emplace(cid, cur_clause);
                    all_used_ids.insert(cid);
                    cur_clause.clear();
                    ++out.parsed_clauses;
                } else {
                    if (lit64 < -static_cast<int64_t>(num_vars) || lit64 > static_cast<int64_t>(num_vars)) {
                        return fail("DIMACS literal out of variable range");
                    }
                    cur_clause.push_back(static_cast<int32_t>(lit64));
                }
            }
        }
    }
    if (!seen_header) return fail("missing DIMACS header");
    if (!cur_clause.empty()) return fail("unterminated clause in DIMACS CNF");
    if (out.parsed_clauses != declared_clauses) return fail("DIMACS clause count mismatch");

    // 2) Parse & linearly verify every LRAT ASCII step.
    std::vector<int8_t> assign(static_cast<size_t>(num_vars) + 1u, 0);
    auto eval_lit = [&](int32_t lit) -> int8_t {
        const uint32_t v = static_cast<uint32_t>(lit > 0 ? lit : -lit);
        const int8_t a = assign[v];
        return (lit > 0) ? a : static_cast<int8_t>(-a);
    };
    auto set_lit = [&](int32_t lit, std::vector<uint32_t>& trail) -> bool {
        const uint32_t v = static_cast<uint32_t>(lit > 0 ? lit : -lit);
        const int8_t want = (lit > 0) ? int8_t{1} : int8_t{-1};
        if (assign[v] == want) return true;
        if (assign[v] == static_cast<int8_t>(-want)) return false;
        assign[v] = want;
        trail.push_back(v);
        return true;
    };

    bool derived_empty = false;
    std::istringstream lss(lrat_text);
    std::string line;
    while (std::getline(lss, line)) {
        auto toks = split_ws_tokens(line);
        if (toks.empty() || toks[0] == "c" || toks[0][0] == 'c') continue;
        if (derived_empty) return fail("trailing LRAT step after empty clause");
        if (toks.size() < 2) return fail("truncated LRAT line");

        int64_t step_id64 = 0;
        if (!parse_strict_i64(toks[0], step_id64) || step_id64 <= 0) return fail("invalid LRAT step id");
        const uint64_t step_id = static_cast<uint64_t>(step_id64);

        if (toks[1] == "d") {
            if (toks.size() < 4 || toks.back() != "0") return fail("malformed or empty LRAT delete line");
            for (size_t i = 2; i + 1 < toks.size(); ++i) {
                int64_t did64 = 0;
                if (!parse_strict_i64(toks[i], did64) || did64 <= 0) return fail("invalid clause id in LRAT delete");
                auto it = db.find(static_cast<uint64_t>(did64));
                if (it == db.end()) return fail("LRAT delete references missing/already-deleted clause");
                db.erase(it);
            }
            ++out.verified_dels;
            continue;
        }

        // Addition line: <id> <lit_1> ... <lit_m> 0 <hint_1> ... <hint_r> 0 (no trailing tokens!)
        if (!all_used_ids.insert(step_id).second) return fail("duplicate LRAT clause id");
        std::vector<int32_t> lits;
        size_t idx = 1;
        bool saw_lit_zero = false;
        while (idx < toks.size()) {
            int64_t v64 = 0;
            if (!parse_strict_i64(toks[idx++], v64)) return fail("malformed literal token in LRAT add");
            if (v64 == 0) { saw_lit_zero = true; break; }
            if (v64 < -static_cast<int64_t>(num_vars) || v64 > static_cast<int64_t>(num_vars)) {
                return fail("LRAT add literal out of variable range");
            }
            lits.push_back(static_cast<int32_t>(v64));
        }
        if (!saw_lit_zero) return fail("LRAT add line missing 0 after literals");

        std::vector<int64_t> hints;
        bool saw_hint_zero = false;
        while (idx < toks.size()) {
            int64_t h64 = 0;
            if (!parse_strict_i64(toks[idx++], h64)) return fail("malformed hint token in LRAT add");
            if (h64 == 0) { saw_hint_zero = true; break; }
            if (h64 < 0) return fail("RAT negative hints not expected in RUP-only LRAT proof");
            hints.push_back(h64);
        }
        if (!saw_hint_zero || hints.empty()) return fail("LRAT add line missing hints or terminator 0");
        if (idx != toks.size()) return fail("trailing garbage after LRAT add terminator 0");

        std::vector<uint32_t> trail;
        auto cleanup = [&]() {
            for (uint32_t v : trail) assign[v] = 0;
        };

        bool tautology = false;
        std::unordered_set<int32_t> seen_lits;
        for (int32_t lit : lits) {
            if (!seen_lits.insert(lit).second) { cleanup(); return fail("duplicate literal in LRAT add clause"); }
            if (!set_lit(-lit, trail)) { tautology = true; break; }
        }
        if (tautology) { cleanup(); return fail("tautological clause in LRAT add"); }

        bool reached_conflict = false;
        for (size_t hi = 0; hi < hints.size(); ++hi) {
            if (reached_conflict) { cleanup(); return fail("trailing hint after conflict in LRAT add"); }
            auto it = db.find(static_cast<uint64_t>(hints[hi]));
            if (it == db.end()) { cleanup(); return fail("LRAT hint references unknown/deleted clause"); }
            int32_t unassigned_lit = 0;
            int unassigned_count = 0;
            bool satisfied = false;
            for (int32_t clit : it->second) {
                int8_t ev = eval_lit(clit);
                if (ev == 1) { satisfied = true; break; }
                if (ev == 0) {
                    unassigned_lit = clit;
                    ++unassigned_count;
                }
            }
            if (satisfied) { cleanup(); return fail("LRAT hint clause is already satisfied"); }
            if (unassigned_count == 0) {
                reached_conflict = true;
            } else if (unassigned_count == 1) {
                if (!set_lit(unassigned_lit, trail)) {
                    reached_conflict = true;
                }
            } else {
                cleanup();
                return fail("LRAT hint clause is not unit under current trail");
            }
        }
        cleanup();
        if (!reached_conflict) return fail("LRAT hint chain did not reach conflict");

        db.emplace(step_id, lits);
        ++out.verified_adds;
        if (lits.empty()) derived_empty = true;
    }

    if (!derived_empty) return fail("LRAT proof did not derive empty clause");
    out.ok = true;
    return out;
}

void assert_proof_passes_cleanroom_text_checker(const SatProof& proof) {
    SatProof canon = canonicalize_sat_proof(proof);
    const std::string cnf_text = export_dimacs_cnf(canon);
    const std::string lrat_text = export_lrat(canon);
    CleanroomLratResult cr = cleanroom_verify_dimacs_and_lrat_text(cnf_text, lrat_text);
    CHECK_EQ(cr.error, std::string(""));
    CHECK(cr.ok);
    CHECK(cr.parsed_clauses > 0u);
    CHECK(cr.verified_adds > 0u);
}

Function* build_isel_arith_branch_fn(Module& mod, const char* name) {
    Function* fn = mod.create_function(name, Type::i64(), {Type::i64(), Type::i64()});
    Builder b(*fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* then_bb = b.append_block("then");
    BasicBlock* else_bb = b.append_block("else");
    BasicBlock* merge = b.append_block("merge");

    b.position_at_end(entry);
    Value* x = b.add_block_param(entry, Type::i64());
    Value* y = b.add_block_param(entry, Type::i64());
    Value* sum = b.build_add(x, y);
    Value* cond = b.build_slt(x, y);
    b.build_br_if(cond, then_bb, {}, else_bb, {});

    b.position_at_end(then_bb);
    Value* t1 = b.build_xor(sum, b.build_iconst_i64(0x5A));
    b.build_br(merge, {t1});

    b.position_at_end(else_bb);
    Value* e1 = b.build_sub(sum, y);
    b.build_br(merge, {e1});

    b.position_at_end(merge);
    Value* res = b.add_block_param(merge, Type::i64());
    b.build_ret(res);
    fn->rebuild_cfg_predecessors();
    return fn;
}

Function* build_unbounded_sum_loop(Module& mod, const char* name, bool swapped_add, bool buggy = false) {
    Function* fn = mod.create_function(name, Type::i32(), {Type::i32(), Type::i32()});
    Builder b(*fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* hdr = b.append_block("hdr");
    BasicBlock* body = b.append_block("body");
    BasicBlock* exit_bb = b.append_block("exit");

    b.position_at_end(entry);
    Value* n = b.add_block_param(entry, Type::i32());
    Value* x = b.add_block_param(entry, Type::i32());
    Value* c0 = b.build_iconst_i32(0);
    Value* c1 = b.build_iconst_i32(1);
    b.build_br(hdr, {c0, c0});

    b.position_at_end(hdr);
    Value* i = b.add_block_param(hdr, Type::i32());
    Value* acc = b.add_block_param(hdr, Type::i32());
    Value* cmp = b.build_slt(i, n);
    b.build_br_if(cmp, body, {}, exit_bb, {});

    b.position_at_end(body);
    Value* step = swapped_add ? b.build_add(c1, x) : b.build_add(x, c1);
    Value* next_acc = buggy ? b.build_sub(acc, step) : b.build_add(acc, step);
    Value* next_i = b.build_add(i, c1);
    b.build_br(hdr, {next_i, next_acc});

    b.position_at_end(exit_bb);
    b.build_ret(acc);
    fn->rebuild_cfg_predecessors();
    return fn;
}

// Adversarial CRITICAL #1 regression: mutual/cyclic two-header loop where H0 <-> H1
// and H1 returns different values when x == 0 (reached via H0 -> H1 edge with j < s).
Function* build_mutual_loop_exploit(Module& mod, const char* name, int32_t ret_when_x0) {
    Function* fn = mod.create_function(name, Type::i32(), {Type::i32()});
    Builder b(*fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* h1 = b.append_block("h1");
    BasicBlock* h0 = b.append_block("h0");
    BasicBlock* ret_bb = b.append_block("ret_bb");

    b.position_at_end(entry);
    Value* x = b.add_block_param(entry, Type::i32());
    Value* c0 = b.build_iconst_i32(0);
    Value* is0 = b.build_eq(x, c0);
    b.build_br_if(is0, h0, {c0}, h1, {c0});

    b.position_at_end(h1);
    Value* a1 = b.add_block_param(h1, Type::i32());
    Value* keep1 = b.build_slt(a1, c0);
    b.build_br_if(keep1, h1, {a1}, ret_bb, {b.build_select(is0, b.build_iconst_i32(ret_when_x0), b.build_iconst_i32(7))});

    b.position_at_end(h0);
    Value* a0 = b.add_block_param(h0, Type::i32());
    Value* keep0 = b.build_slt(a0, c0);
    b.build_br_if(keep0, h0, {a0}, h1, {a0});

    b.position_at_end(ret_bb);
    Value* rv = b.add_block_param(ret_bb, Type::i32());
    b.build_ret(rv);
    fn->rebuild_cfg_predecessors();
    return fn;
}

} // namespace

TEST_CASE("Clean-Room DIMACS+LRAT Text Checker Rejects Malformed and Tampered Serialized Proofs") {
    BVContext raw(/*raw_no_rewrite=*/true);
    BVNodeId x = raw.make_var("x", 8);
    BVNodeId y = raw.make_var("y", 8);
    BVNodeId lhs = raw.make_binary(BVOp::Add, x, y, 8);
    BVNodeId rhs = raw.make_binary(
        BVOp::Add,
        raw.make_binary(BVOp::Xor, x, y, 8),
        raw.make_binary(BVOp::Shl, raw.make_binary(BVOp::And, x, y, 8), raw.make_const(1, 8), 8), 8);
    BVNodeId bad = raw.make_binary(BVOp::Ne, lhs, rhs, 1);

    CertifiedSolveOptions copt;
    copt.require_checked_proof = true;
    copt.prefer_lrat_only = true;
    copt.retain_sat_proof = true;
    CertifiedSolveOutcome solved = solve_nonzero_certified(raw, bad, copt);
    REQUIRE(solved.status == SolveOutcome::Unsat);
    REQUIRE(solved.cert_kind == ProofCertificateKind::LratSatProof);

    SatProof canon = canonicalize_sat_proof(solved.sat_proof);
    const std::string cnf = export_dimacs_cnf(canon);
    const std::string lrat = export_lrat(canon);
    CHECK(cleanroom_verify_dimacs_and_lrat_text(cnf, lrat).ok);

    // Truncated LRAT proof (missing empty clause) rejected.
    const size_t last_nl = lrat.find_last_of('\n', lrat.size() > 1 ? lrat.size() - 2 : 0);
    if (last_nl != std::string::npos) {
        CHECK(!cleanroom_verify_dimacs_and_lrat_text(cnf, lrat.substr(0, last_nl + 1)).ok);
    }

    // Strict parser rejections (HIGH #5): trailing garbage, non-integers, INT32_MAX overflow, deleted reuse.
    const std::string tiny_cnf = "p cnf 1 2\n1 0\n-1 0\n";
    CHECK(cleanroom_verify_dimacs_and_lrat_text(tiny_cnf, "3 0 1 2 0\n").ok);
    CHECK(!cleanroom_verify_dimacs_and_lrat_text(tiny_cnf, "3 d 1 0\n4 0 1 2 0\n").ok);
    CHECK(!cleanroom_verify_dimacs_and_lrat_text(tiny_cnf, "3 0 1 0\n").ok);
    CHECK(!cleanroom_verify_dimacs_and_lrat_text(tiny_cnf, "3 1garbage 0 1 2 0\n").ok);
    CHECK(!cleanroom_verify_dimacs_and_lrat_text(tiny_cnf, "3 0 1 2 0 EXTRA\n").ok);
    CHECK(!cleanroom_verify_dimacs_and_lrat_text(tiny_cnf, "3 d 1 0 EXTRA\n4 0 1 2 0\n").ok);
    CHECK(!cleanroom_verify_dimacs_and_lrat_text("p cnf 1 2 EXTRA\n1 0\n-1 0\n", "3 0 1 2 0\n").ok);
    CHECK(!cleanroom_verify_dimacs_and_lrat_text("p cnf 1 2\n1 0 EXTRA\n-1 0\n", "3 0 1 2 0\n").ok);
    CHECK(!cleanroom_verify_dimacs_and_lrat_text("p cnf 2147483648 1\n-2147483648 0\n", "2 0 1 0\n").ok);
}

TEST_CASE("Certified x64 LIR Block and Peephole Equivalence plus Soundness Regressions") {
    LirBlock before(0, "entry");
    {
        auto i0 = std::make_unique<LirInst>(LirOpcode::Xor);
        i0->add_def(LirOperand::preg_gpr(x64::GPR::RAX, 8));
        i0->add_use(LirOperand::preg_gpr(x64::GPR::RAX, 8));
        i0->add_use(LirOperand::preg_gpr(x64::GPR::RAX, 8));
        before.append_inst(std::move(i0));

        auto i1 = std::make_unique<LirInst>(LirOpcode::Add);
        i1->add_def(LirOperand::preg_gpr(x64::GPR::RAX, 8));
        i1->add_use(LirOperand::preg_gpr(x64::GPR::RAX, 8));
        i1->add_use(LirOperand::preg_gpr(x64::GPR::RDI, 8));
        before.append_inst(std::move(i1));

        auto i2 = std::make_unique<LirInst>(LirOpcode::Add);
        i2->add_def(LirOperand::preg_gpr(x64::GPR::RAX, 8));
        i2->add_use(LirOperand::preg_gpr(x64::GPR::RAX, 8));
        i2->add_use(LirOperand::imm(0, 8));
        before.append_inst(std::move(i2));
    }

    LirBlock after(0, "entry");
    {
        auto j0 = std::make_unique<LirInst>(LirOpcode::Mov);
        j0->add_def(LirOperand::preg_gpr(x64::GPR::RAX, 8));
        j0->add_use(LirOperand::preg_gpr(x64::GPR::RDI, 8));
        after.append_inst(std::move(j0));
    }

    CertifiedMirEquivOptions opts;
    opts.raw_no_rewrite = true;
    opts.prefer_lrat_only = true;
    opts.retain_sat_proof = true;

    CertifiedLirEquivResult cert = verify_x64_lir_block_equivalence_certified(
        before, after, /*live_out_gpr_mask=*/0x1, /*live_out_xmm_mask=*/0x0,
        /*check_flags=*/false, UINT32_MAX, opts);
    REQUIRE(cert.is_equivalent());
    CHECK(cert.constructed_without_rewrites);
    CHECK(cert.cert_kind == ProofCertificateKind::LratSatProof);
    CHECK_EQ(cert.vcs.size(), 1u);
    assert_proof_passes_cleanroom_text_checker(cert.vcs[0].sat_proof);

    std::string err;
    CHECK(verify_x64_lir_block_certificate(before, after, cert, 0x1, 0x0, false, UINT32_MAX, opts, &err));
    CHECK(err.empty());
    CHECK(!verify_x64_lir_block_certificate(before, after, cert, 0x1, 0x0, true, UINT32_MAX, opts, &err));

    // HIGH #4 regression: one-sided vreg clobber must be caught as Counterexample (not silently skipped).
    {
        LirBlock vb(0, "vreg_b"), va(0, "vreg_a");
        auto inst = std::make_unique<LirInst>(LirOpcode::Mov);
        inst->add_def(LirOperand::vreg(VReg{7, RegClass::GPR, 8}));
        inst->add_use(LirOperand::imm(42, 8));
        va.append_inst(std::move(inst));
        CertifiedLirEquivResult vr = verify_x64_lir_block_equivalence_certified(vb, va, 0x0, 0x0, false, UINT32_MAX, opts);
        CHECK(vr.equiv.status == EquivStatus::Counterexample);
        CHECK(!vr.is_equivalent());
    }

    // Certified peephole on a lowered function (including non-zero query_smt2_sha256).
    Module mod;
    Function* fn = build_isel_arith_branch_fn(mod, "peep_fn");
    x64::X64ISel isel(Target::x64_linux(), CallingConvention::sysv64());
    std::unique_ptr<LirFunction> lir_fn = isel.lower(*fn);
    REQUIRE(lir_fn != nullptr);
    CertifiedLirEquivResult peep_cert = verify_x64_peephole_certified(*lir_fn, opts);
    CHECK(peep_cert.is_equivalent());
    CHECK(peep_cert.query_smt2_sha256 != Sha256Digest{});
    CHECK(!peep_cert.vcs.empty());
    for (const auto& rec : peep_cert.vcs) {
        if (rec.cert_kind == ProofCertificateKind::LratSatProof) {
            assert_proof_passes_cleanroom_text_checker(rec.sat_proof);
        }
    }
}

TEST_CASE("Certified x64 and ARM64 ISel Equivalence plus No-Truncation and Zero-SAT-Search Verifier") {
    Module mod;
    Function* fn = build_isel_arith_branch_fn(mod, "isel_cert_fn");

    CertifiedMirEquivOptions opts;
    opts.raw_no_rewrite = true;
    opts.prefer_lrat_only = true;
    opts.retain_sat_proof = true;

    // 1) Certified x64 ISel (raw mode emits BOTH mismatch AND no_truncation VCs!).
    {
        x64::X64ISel isel(Target::x64_linux(), CallingConvention::sysv64());
        std::unique_ptr<LirFunction> lir_fn = isel.lower(*fn);
        REQUIRE(lir_fn != nullptr);

        CertifiedMirEquivResult cert = verify_x64_isel_equivalence_certified(*fn, *lir_fn, opts);
        REQUIRE(cert.is_equivalent());
        CHECK(cert.constructed_without_rewrites);
        CHECK(cert.cert_kind == ProofCertificateKind::LratSatProof);
        CHECK_EQ(cert.vcs.size(), 2u);
        CHECK_EQ(cert.vcs[0].vc_name, std::string("x64_isel_mismatch"));
        CHECK_EQ(cert.vcs[1].vc_name, std::string("x64_isel_no_truncation"));
        for (const auto& rec : cert.vcs) assert_proof_passes_cleanroom_text_checker(rec.sat_proof);

        std::string err;
        CHECK(verify_x64_isel_certificate(*fn, *lir_fn, cert, opts, &err));
        CHECK(err.empty());

        CertifiedMirEquivResult tampered = cert;
        tampered.query_smt2_sha256.bytes[0] ^= 0x55u;
        CHECK(!verify_x64_isel_certificate(*fn, *lir_fn, tampered, opts, &err));

        // HIGH #2 regression: LIR block that falls off without returning must NOT certify equivalent!
        LirFunction broken;
        broken.name = fn->name();
        broken.return_type = fn->return_type();
        broken.calling_conv = CallingConvention::sysv64();
        broken.blocks.push_back(std::make_unique<LirBlock>(0, "entry"));
        CertifiedMirEquivResult broken_res = verify_x64_isel_equivalence_certified(*fn, broken, opts);
        CHECK(!broken_res.is_equivalent());

        CHECK(verify_x64_isel_certified(*fn, false, opts).is_equivalent());
    }

    // 2) Certified ARM64 ISel (raw mode emits BOTH mismatch AND no_truncation VCs!).
    {
        aarch64::AArch64ISel isel(Target::aarch64_macos(), CallingConvention::apple_aapcs64());
        std::unique_ptr<LirFunction> lir_fn = isel.lower(*fn);
        REQUIRE(lir_fn != nullptr);

        CertifiedMirEquivResult cert = verify_arm64_isel_equivalence_certified(*fn, *lir_fn, opts);
        REQUIRE(cert.is_equivalent());
        CHECK(cert.constructed_without_rewrites);
        CHECK(cert.cert_kind == ProofCertificateKind::LratSatProof);
        CHECK_EQ(cert.vcs.size(), 2u);
        CHECK_EQ(cert.vcs[0].vc_name, std::string("arm64_isel_mismatch"));
        CHECK_EQ(cert.vcs[1].vc_name, std::string("arm64_isel_no_truncation"));
        for (const auto& rec : cert.vcs) assert_proof_passes_cleanroom_text_checker(rec.sat_proof);

        std::string err;
        CHECK(verify_arm64_isel_certificate(*fn, *lir_fn, cert, opts, &err));
        CHECK(err.empty());

        CertifiedMirEquivResult tampered = cert;
        tampered.vcs[0].cnf_sha256.bytes[0] ^= 0xAAu;
        CHECK(!verify_arm64_isel_certificate(*fn, *lir_fn, tampered, opts, &err));

        CHECK(verify_arm64_isel_certified(*fn, opts).is_equivalent());
    }
}

TEST_CASE("Certified Unbounded Loop k-Induction, Zero-SAT-Search Verifier, and Mutual-Loop Soundness") {
    Module m_before, m_after, m_buggy;
    Function* f_before = build_unbounded_sum_loop(m_before, "sum_loop", false, false);
    Function* f_after = build_unbounded_sum_loop(m_after, "sum_loop", true, false);
    Function* f_buggy = build_unbounded_sum_loop(m_buggy, "sum_loop", false, true);

    CertifiedMirEquivOptions opts;
    opts.raw_no_rewrite = true;
    opts.prefer_lrat_only = true;
    opts.retain_sat_proof = true;

    CertifiedMirEquivResult cert = verify_mir_loop_equivalence_certified(*f_before, *f_after, opts);
    REQUIRE(cert.is_equivalent());
    CHECK(cert.constructed_without_rewrites);
    CHECK(cert.cert_kind == ProofCertificateKind::LratSatProof);
    CHECK(!cert.vcs.empty());
    for (const auto& rec : cert.vcs) {
        if (rec.cert_kind == ProofCertificateKind::LratSatProof) {
            assert_proof_passes_cleanroom_text_checker(rec.sat_proof);
        }
    }

    // Zero-SAT-search offline verification + forgery rejection (MEDIUM #7).
    std::string err;
    CHECK(verify_mir_loop_equivalence_certificate(*f_before, *f_after, cert, opts, &err));
    CHECK(err.empty());
    CHECK(!verify_mir_loop_equivalence_certificate(*f_before, *f_buggy, cert, opts, &err));

    CertifiedMirEquivResult bad = verify_mir_loop_equivalence_certified(*f_before, *f_buggy, opts);
    CHECK(!bad.is_equivalent());
    CHECK(!bad.independently_verified);

    // CRITICAL #1 regression: mutual-loop H0 <-> H1 returning 1 vs 2 when x == 0 must NEVER certify!
    Module mm1, mm2;
    Function* fm1 = build_mutual_loop_exploit(mm1, "mutual", 1);
    Function* fm2 = build_mutual_loop_exploit(mm2, "mutual", 2);
    CertifiedMirEquivResult mut_res = verify_mir_loop_equivalence_certified(*fm1, *fm2, opts);
    CHECK(!mut_res.is_equivalent());
    CHECK(!mut_res.independently_verified);
}

TEST_CASE("Certified GPU SPIR-V Bundle LRAT Proofs Pass Clean-Room DIMACS+LRAT Text Checker") {
    Module mod;
    Function* fn = mod.create_function(
        "copy_cleanroom", Type::void_type(), {Type::ptr(), Type::ptr(), Type::i32()});
    KernelBuilder kb(mod, fn);
    Builder& b = kb.builder();
    BasicBlock* entry = b.append_block("entry");
    b.position_at_end(entry);
    Value* dst = b.add_block_param(entry, Type::ptr());
    Value* src = b.add_block_param(entry, Type::ptr());
    Value* n = b.add_block_param(entry, Type::i32());
    Value* gid = kb.global_tid_x();
    kb.if_then(b.build_ult(gid, n), [&] {
        Value* v = kb.load_f32_indexed(src, gid, 4, 0);
        kb.store_f32_indexed(dst, gid, v, 4, 0);
    });
    b.build_ret_void();
    fn->rebuild_cfg_predecessors();

    GpuKernelContract contract;
    contract.local_size_x = 64;
    contract.buffers.push_back(GpuBufferSpec{0, 0, 2, 4, 4, -1, -1, 1, 0});
    contract.buffers.push_back(GpuBufferSpec{1, 0, 2, 4, 4, -1, -1, 1, 0});

    target::SpirvOptions sopts;
    sopts.stage = target::SpirvStage::Compute;
    sopts.local_size_x = 64;
    sopts.local_size_spec_constants = false;
    target::SpirvKernel spv = target::SpirvTarget::compile(*fn, sopts);
    REQUIRE(!spv.words.empty());

    GpuProverOptions popts;
    popts.grid_size_x = 64;
    GpuCertifiedBundle bundle = issue_gpu_mir_spirv_proof_bundle(*fn, spv.words, contract, popts);
    REQUIRE(bundle.proven);
    std::string err;
    CHECK(verify_gpu_mir_spirv_proof_bundle(*fn, bundle, spv.words, contract, popts, &err));

    uint32_t lrat_checked = 0;
    for (const auto& rec : bundle.vc_records) {
        if (rec.cert_kind == ProofCertificateKind::LratSatProof) {
            assert_proof_passes_cleanroom_text_checker(rec.sat_proof);
            ++lrat_checked;
        }
    }
    CHECK(lrat_checked > 0u);
}

TEST_CASE("Certified verify_autodiff Exercises solve_nonzero_certified and Rejects Inf/NaN") {
    // 1) Construct a VJP whose NaN/Inf safety CANNOT be proven by interval arithmetic
    //    alone (x / 0 on unreachable branch `x > 10` when domain is [-4, 4], or select
    //    returning finite value inside box), forcing the SMT `solve_nonzero_certified` path!
    Module mod;
    Function* primal = mod.create_function("ad_smt_primal", Type::f32(), {Type::f32()});
    {
        Builder b(*primal);
        BasicBlock* e = b.append_block("entry");
        b.position_at_end(e);
        Value* x = b.add_block_param(e, Type::f32());
        b.build_ret(x);
        primal->rebuild_cfg_predecessors();
    }

    // Custom single-grad VJP: returns `select(x > 10.0f, 1.0f / 0.0f, fabs(x))` -> interval
    // evaluator joins both branches (sees +Inf -> fails interval check), concrete probes in
    // [-4, 4] all stay finite, so `verify_autodiff` MUST discharge it via `solve_nonzero_certified`!
    Function* vjp_safe = mod.create_function("ad_smt_vjp", Type::f32(), {Type::f32(), Type::f32()});
    {
        Builder b(*vjp_safe);
        BasicBlock* e = b.append_block("entry");
        b.position_at_end(e);
        Value* x = b.add_block_param(e, Type::f32());
        (void)b.add_block_param(e, Type::f32());
        Value* c10 = b.build_fconst_f32(10.0f);
        Value* bad_inf = b.build_fconst_f32(std::numeric_limits<float>::infinity());
        Value* ok_val = b.build_fabs(x);
        Value* gt10 = b.build_sgt(x, c10);
        b.build_ret(b.build_select(gt10, bad_inf, ok_val));
        vjp_safe->rebuild_cfg_predecessors();
    }

    AdConfig cfg;
    cfg.return_single_grad = true;
    AdVerifyOptions vopts;
    vopts.input_lo = -4.0;
    vopts.input_hi = 4.0;
    AdVerificationCertificate cert = verify_autodiff(*primal, nullptr, vjp_safe, cfg, vopts);
    CHECK(cert.nan_safe == AdCheckStatus::Proven);
    CHECK_EQ(cert.nan_method, std::string("smt-bv-fp-unsat"));
    CHECK(cert.smt_certified);
    CHECK(cert.smt_cert_kind != ProofCertificateKind::None);

    // 2) HIGH #3 regression: a VJP that returns +Inf inside [-4, 4] MUST NOT be proven safe!
    Function* vjp_inf = mod.create_function("ad_smt_vjp_inf", Type::f32(), {Type::f32(), Type::f32()});
    {
        Builder b(*vjp_inf);
        BasicBlock* e = b.append_block("entry");
        b.position_at_end(e);
        Value* x = b.add_block_param(e, Type::f32());
        (void)b.add_block_param(e, Type::f32());
        Value* c1 = b.build_fconst_f32(1.0f);
        Value* pos_inf = b.build_fconst_f32(std::numeric_limits<float>::infinity());
        Value* gt2 = b.build_sgt(x, b.build_fconst_f32(2.0f));
        b.build_ret(b.build_select(gt2, pos_inf, c1));
        vjp_inf->rebuild_cfg_predecessors();
    }
    AdVerificationCertificate inf_cert = verify_autodiff(*primal, nullptr, vjp_inf, cfg, vopts);
    CHECK(inf_cert.nan_safe != AdCheckStatus::Proven);
    CHECK(!inf_cert.smt_certified);
}

#ifdef BRASS_STANDALONE_TEST
BRASS_TEST_MAIN()
#endif
