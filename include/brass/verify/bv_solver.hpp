#pragma once

#include <brass/verify/sat_proof.hpp>
#include <brass/verify/verify_sha256.hpp>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace brass::verify {

using BVNodeId = uint32_t;

enum class BVOp : uint8_t {
    Const,
    Var,
    Extract,
    Concat,
    ZExt,
    SExt,
    Not,
    Neg,
    And,
    Or,
    Xor,
    Add,
    Sub,
    Mul,
    UDiv,
    SDiv,
    URem,
    SRem,
    Shl,
    LShr,
    AShr,
    Eq,
    Ne,
    Ult,
    Ule,
    Ugt,
    Uge,
    Slt,
    Sle,
    Sgt,
    Sge,
    Ite,
    Clz,
    Ctz,
    Popcnt,
    SAddOvf,
    SSubOvf,
    SMulOvf,
    UAddOvf,
    USubOvf,
    UMulOvf,
    // IEEE-754 floating-point ops (evaluated bit-precisely via float_arith)
    FAdd,
    FSub,
    FMul,
    FDiv,
    FSqrt,
    FAbs,
    FNeg,
    FFloor,
    FCeil,
    FRound,
    FMin,
    FMax,
    FEq,
    FNe,
    FLt,
    FLe,
    FGt,
    FGe,
    SiToFp,
    FpToSi,
    FpExt,
    FpTrunc,
    FFma,
    FTrunc,
    FNearbyInt,
    // Theory of Arrays (McCarthy read-over-write) & Uninterpreted Functions (EUF)
    ArrayVar,
    Select,
    Store,
    UF
};

struct BVArrayVarInfo {
    std::string name;
    uint32_t idx_width = 64;
    uint32_t elem_width = 64;
    BVNodeId node_id = 0;
};

struct BVNode {
    BVOp op = BVOp::Const;
    uint32_t width = 64;
    BVNodeId a = 0;
    BVNodeId b = 0;
    BVNodeId c = 0;
    uint64_t imm = 0;   // constant value (for Const), var index (for Var), or hi_bit (for Extract)
    uint32_t extra = 0; // lo_bit (for Extract) or extend amount (for ZExt/SExt)

    bool operator==(const BVNode& o) const noexcept {
        return op == o.op && width == o.width && a == o.a && b == o.b &&
               c == o.c && imm == o.imm && extra == o.extra;
    }
};

struct BVNodeHasher {
    size_t operator()(const BVNode& n) const noexcept {
        size_t h = static_cast<size_t>(n.op) * 1099511628211ULL;
        h ^= static_cast<size_t>(n.width) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(n.a) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(n.b) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(n.c) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(n.imm) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(n.extra) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

struct BVVarInfo {
    std::string name;
    uint32_t width = 64;
    BVNodeId node_id = 0;
    bool is_float = false;
};

struct BVInterval {
    uint64_t umin = 0;
    uint64_t umax = ~0ULL;
    int64_t smin = INT64_MIN;
    int64_t smax = INT64_MAX;
    uint64_t known_zeros = 0;
    uint64_t known_ones = 0;
    bool fp_non_nan = false;
    bool fp_non_inf = false;
    bool fp_non_neg_zero = false;
    bool fp_exact_int = false;
};

struct BVCone {
    BVNodeId root = UINT32_MAX;
    std::vector<BVNodeId> nodes;
    std::vector<uint32_t> vars;
    std::vector<uint8_t> reachable;
    std::vector<BVNodeId> stack;
    std::vector<uint8_t> var_seen;
    std::vector<uint64_t> node_vals;
    std::vector<uint64_t> model;
    // The last few models solve_nonzero answered Sat with, newest first.
    // Queries on one context usually share a path condition (a superoptimizer
    // asks "is x equal to y" for many y under one block's guards), so a model
    // that satisfied the last one is the first candidate the concrete search
    // tries: a refuted candidate costs an evaluation, not a bit-blast.
    std::vector<std::vector<uint64_t>> recent_models;
};

inline constexpr uint64_t width_mask(uint32_t w) noexcept {
    if (w == 0) return 0;
    if (w >= 64) return ~0ULL;
    return (1ULL << w) - 1ULL;
}

inline constexpr int64_t sign_extend_bits(uint64_t v, uint32_t w) noexcept {
    if (w == 0) return 0;
    if (w >= 64) return static_cast<int64_t>(v);
    uint64_t m = width_mask(w);
    v &= m;
    uint64_t sign_bit = 1ULL << (w - 1);
    if (v & sign_bit) {
        v |= ~m;
    }
    return static_cast<int64_t>(v);
}

class BVContext {
public:
    explicit BVContext(bool raw_no_rewrite = false);

    bool is_raw_no_rewrite() const noexcept { return raw_no_rewrite_; }

    BVNodeId make_const(uint64_t val, uint32_t width);
    BVNodeId make_var(std::string name, uint32_t width, bool is_float = false);
    BVNodeId make_extract(BVNodeId a, uint32_t hi, uint32_t lo);
    BVNodeId make_concat(BVNodeId hi, BVNodeId lo);
    BVNodeId make_zext(BVNodeId a, uint32_t ext_bits);
    BVNodeId make_sext(BVNodeId a, uint32_t ext_bits);
    BVNodeId make_unary(BVOp op, BVNodeId a, uint32_t res_width = 0);
    BVNodeId make_binary(BVOp op, BVNodeId a, BVNodeId b, uint32_t res_width = 0);
    BVNodeId make_ternary(BVOp op, BVNodeId a, BVNodeId b, BVNodeId c, uint32_t res_width = 0);
    BVNodeId make_ite(BVNodeId cond, BVNodeId t_val, BVNodeId f_val);
    BVNodeId make_array_var(std::string name, uint32_t idx_width, uint32_t elem_width);
    BVNodeId make_select(BVNodeId arr, BVNodeId idx);
    BVNodeId make_store(BVNodeId arr, BVNodeId idx, BVNodeId val);
    BVNodeId make_uf(std::string_view sym, const std::vector<BVNodeId>& args, uint32_t res_width);

    const std::vector<BVNode>& nodes() const noexcept { return nodes_; }
    const std::vector<BVVarInfo>& vars() const noexcept { return vars_; }
    const std::vector<BVArrayVarInfo>& array_vars() const noexcept { return array_vars_; }
    std::string_view uf_symbol_name(uint64_t sym_id) const noexcept;
    const std::vector<BVNodeId>& uf_args(BVNodeId id) const noexcept;
    const BVInterval& interval(BVNodeId id) const noexcept { return intervals_[id]; }
    uint32_t width(BVNodeId id) const noexcept { return nodes_[id].width; }

    uint64_t eval_concrete(BVNodeId root, const std::vector<uint64_t>& var_values) const;
    bool eval_concrete_nonzero_exact(BVNodeId root, const std::vector<uint64_t>& var_values, bool& out_nonzero) const;
    bool eval_concrete_wide(BVNodeId root, const std::vector<std::vector<uint64_t>>& wide_var_values,
                            uint64_t& out_val, bool* out_nonzero = nullptr) const;
    void evaluate_all(const std::vector<uint64_t>& var_values, std::vector<uint64_t>& node_vals) const;
    void evaluate_cone(const std::vector<BVNodeId>& cone_nodes, const std::vector<uint64_t>& var_values, std::vector<uint64_t>& node_vals) const;
    bool evaluate_cone_exact(const std::vector<BVNodeId>& cone_nodes, const std::vector<uint64_t>& var_values,
                             std::vector<uint64_t>& node_vals,
                             BVNodeId root = UINT32_MAX, bool* out_root_nonzero = nullptr) const;
    void compute_cone(BVNodeId root, std::vector<BVNodeId>& out_nodes, std::vector<uint32_t>& out_vars) const;
    BVCone& scratch_cone() const noexcept { return scratch_cone_; }

    std::string export_smt2(BVNodeId bad_cond, std::string_view comment = "") const;

private:
    BVNodeId intern(const BVNode& node);
    BVInterval compute_interval(const BVNode& n) const noexcept;
    void compute_fp_interval(const BVNode& n, BVInterval& iv) const noexcept;
    BVNodeId simplify_fp_unary(BVOp op, BVNodeId a, uint32_t w);
    BVNodeId simplify_fp_binary(BVOp op, BVNodeId a, BVNodeId b, uint32_t w);
    BVNodeId simplify_fp_ite(BVNodeId cond, BVNodeId t_val, BVNodeId f_val);
    uint64_t eval_node_concrete(const BVNode& n, uint64_t va, uint64_t vb, uint64_t vc) const noexcept;

    std::vector<BVNode> nodes_;
    std::vector<BVInterval> intervals_;
    std::vector<BVVarInfo> vars_;
    std::vector<BVArrayVarInfo> array_vars_;
    std::vector<std::string> uf_symbols_;
    std::unordered_map<std::string, uint64_t> uf_symbol_ids_;
    std::vector<std::vector<BVNodeId>> uf_arg_lists_;
    struct ArgListHasher {
        size_t operator()(const std::vector<BVNodeId>& v) const noexcept {
            uint64_t h = 1469598103934665603ULL ^ v.size();
            for (BVNodeId x : v) h = (h ^ x) * 1099511628211ULL;
            return static_cast<size_t>(h);
        }
    };
    std::unordered_map<std::vector<BVNodeId>, uint32_t, ArgListHasher> uf_arg_ids_;
    std::unordered_map<BVNode, BVNodeId, BVNodeHasher> memo_;
    std::unordered_map<uint64_t, BVNodeId> extract_memo_;
    mutable BVCone scratch_cone_;
    bool raw_no_rewrite_ = false;
};

struct SolveOutcome {
    enum Status : uint8_t {
        Unsat,      // Condition is unsatisfiable (no input makes root != 0)
        Sat,        // Found concrete assignment making root != 0
        Unknown     // Budget exhausted
    };
    Status status = Unknown;
    std::vector<uint64_t> model;
};

/// Solve whether there exists an assignment to `ctx.vars()` making `bad_cond != 0`.
/// Tiers, cheapest first: constant/structural contradictions, ring identities
/// (a top-level `x != y` with x, y equal polynomials mod 2^w), a concrete search
/// (models of this context's recent Sat answers first, then vars drawn inside
/// the `var op const` bounds the condition's conjuncts set), then a bit-blasted CDCL
/// run of at most `max_sat_conflicts` conflicts. 0 skips the bit-blast: Unknown
/// unless a cheap tier decides.
SolveOutcome solve_nonzero(
    const BVContext& ctx,
    BVNodeId bad_cond,
    uint32_t max_sat_conflicts = 10000
);

/// Enable or query strict solver verification mode (enabled by default in Debug builds,
/// when BRASS_VERIFY_UNSAT_SAMPLES=1 is set, and in test suites). When enabled:
/// - Every Unsat result is cross-checked against 32 boundary/PRNG concrete samples.
/// - Any bit-blaster SAT model mismatch on supported ops aborts immediately.
/// When disabled (production Release default), bit-blaster model mismatches log a
/// one-time warning and return SolveOutcome::Unknown without aborting the host process.
void set_strict_solver_check(bool enabled) noexcept;
bool strict_solver_check_enabled() noexcept;
uint64_t unsat_sample_checks_performed() noexcept;

/// Enable or query live LRAT proof verification for CDCL SAT UNSAT results
/// (also enabled automatically when BRASS_VERIFY_SAT_PROOFS=1 is set).
void set_verify_sat_proofs(bool enabled) noexcept;
bool verify_sat_proofs_enabled() noexcept;
uint64_t sat_proofs_verified_count() noexcept;

enum class ProofCertificateKind : uint8_t {
    None = 0,
    SatModelVerified,       // Concrete model verified by eval_concrete(bad_cond, model) != 0
    ConstantFalse,          // bad_cond is statically constant 0
    LratSatProof,           // Bit-blasted CDCL UNSAT with independently verified LRAT proof
    SimplexFarkasProof,     // Linear integer arithmetic UNSAT with independently verified Farkas/B&B proof
    HeuristicUnchecked      // Fast tier verdict when checked proof was not required
};

struct CertifiedSolveOptions {
    uint32_t max_sat_conflicts = 10000;
    /// When true, never return Unsat without an independently verified certificate
    /// (ConstantFalse, SimplexFarkasProof, or LratSatProof). Heuristic UNSAT shortcuts
    /// are bypassed in favor of proof-producing solving.
    bool require_checked_proof = true;
    /// Retain the full SatProof object in CertifiedSolveOutcome when LratSatProof is used.
    bool retain_sat_proof = true;
    /// Skip Simplex/Farkas and always produce an LRAT SatProof for non-constant VCs.
    bool prefer_lrat_only = false;
};

struct CertifiedSolveOutcome {
    SolveOutcome::Status status = SolveOutcome::Unknown;
    std::vector<uint64_t> model;
    ProofCertificateKind cert_kind = ProofCertificateKind::None;
    bool independently_verified = false;
    /// True when the input BVContext was built in raw_no_rewrite mode (no
    /// construction-time algebraic, interval, FP, or array folding).
    bool constructed_without_rewrites = false;
    /// True when Array/UF Ackermann/McCarthy elimination lowered the query to
    /// pure BV before proof generation (so the proof certifies the lowered BV
    /// formula, and Sat models cannot be replayed directly via ctx.eval_concrete).
    bool used_theory_lowering = false;
    uint64_t proof_steps_checked = 0;
    uint64_t proof_hints_checked = 0;
    std::pair<uint64_t, uint64_t> proof_hash{0, 0};
    SatProof sat_proof;
    std::string diagnostic;
};

/// Solve `bad_cond != 0` with an independently verified proof certificate.
CertifiedSolveOutcome solve_nonzero_certified(
    const BVContext& ctx,
    BVNodeId bad_cond,
    const CertifiedSolveOptions& opts = {}
);

/// Deterministically emit the exact bit-blasted CNF (original clauses only,
/// no SAT solving) used by `solve_nonzero_certified` for `bad_cond`, and
/// return the SHA-256 digest of its canonical DIMACS CNF text.
Sha256Digest compute_certified_vc_cnf_sha256(
    const BVContext& ctx,
    BVNodeId bad_cond,
    SatProof* out_cnf = nullptr
);

struct MagicConstU32 {
    uint32_t multiplier = 0;
    uint32_t pre_shift = 0;
    uint32_t post_shift = 0;
    bool needs_add = false;
};

MagicConstU32 compute_magic_const_u32(uint32_t d) noexcept;
BVNodeId build_magic_udiv_u32(BVContext& ctx, BVNodeId a, const MagicConstU32& mag);
BVNodeId expand_const_div_rem_bv(BVContext& ctx, BVOp op, BVNodeId a, BVNodeId b, uint32_t w);
BVNodeId try_eval_gpu_call_bv(BVContext& ctx, std::string_view sym, const std::vector<BVNodeId>& args);

} // namespace brass::verify
