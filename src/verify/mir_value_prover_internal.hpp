#pragma once

#include <brass/verify/mir_value_prover.hpp>

#include <brass/mir/block.hpp>
#include <brass/mir/function.hpp>
#include <brass/mir/instruction.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/verify/bv_icp_float.hpp>
#include <brass/verify/smt_equiv.hpp>

#include "mir_sym_exec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace brass::verify::mir_vp_detail {

inline constexpr double kPi = 3.14159265358979323846;

inline uint64_t fbits(double v, uint32_t w) {
    if (w == 32) {
        float f = static_cast<float>(v);
        uint32_t b = 0;
        std::memcpy(&b, &f, 4);
        return b;
    }
    uint64_t b = 0;
    std::memcpy(&b, &v, 8);
    return b;
}

inline double fval(uint64_t bits, uint32_t w) {
    if (w == 32) {
        uint32_t b = static_cast<uint32_t>(bits);
        float f = 0.0f;
        std::memcpy(&f, &b, 4);
        return f;
    }
    double d = 0.0;
    std::memcpy(&d, &bits, 8);
    return d;
}

// A math call the prover models: its result is a variable bounded by what the
// function can return, the NaN / infinite cases spelled out over the
// arguments; a counterexample re-runs the real function on its arguments.
struct MathModel {
    const char* name;
    uint32_t arity;
    double lo, hi;   // the finite results
};

inline constexpr MathModel kMathModels[] = {
    {"sin", 1, -1.0, 1.0},           {"cos", 1, -1.0, 1.0},
    {"tan", 1, -3.4028234663852886e38, 3.4028234663852886e38},
    {"asin", 1, -kPi / 2 - 1e-6, kPi / 2 + 1e-6},
    {"acos", 1, 0.0, kPi + 1e-6},
    {"atan", 1, -kPi / 2 - 1e-6, kPi / 2 + 1e-6},
    {"atan2", 2, -kPi - 1e-6, kPi + 1e-6},
    {"tanh", 1, -1.0, 1.0},
    {"exp", 1, 0.0, 3.4028234663852886e38},  {"exp2", 1, 0.0, 3.4028234663852886e38},
    {"log", 1, -104.0, 89.0},        {"log2", 1, -150.0, 129.0},
    {"pow", 2, 0.0, 3.4028234663852886e38},
};

// "sinf", "ptx_sin", "gpu_sin", "sin" -> "sin".
inline std::string math_base_name(std::string_view sym) {
    std::string s(sym);
    for (const char* p : {"ptx_", "gpu_"}) {
        if (s.rfind(p, 0) == 0) s = s.substr(std::strlen(p));
    }
    if (s == "ex2" || s == "ex2f") s = "exp2";
    if (s == "lg2" || s == "lg2f") s = "log2";
    for (const auto& m : kMathModels) {
        if (s == m.name) return s;
        if (s.size() == std::strlen(m.name) + 1 && s.back() == 'f' && s.compare(0, s.size() - 1, m.name) == 0) {
            return m.name;
        }
    }
    return {};
}

inline double run_math(const std::string& fn, const std::vector<double>& a) {
    const float x = static_cast<float>(a.empty() ? 0.0 : a[0]);
    const float y = static_cast<float>(a.size() > 1 ? a[1] : 0.0);
    if (fn == "sin") return std::sin(x);
    if (fn == "cos") return std::cos(x);
    if (fn == "tan") return std::tan(x);
    if (fn == "asin") return std::asin(x);
    if (fn == "acos") return std::acos(x);
    if (fn == "atan") return std::atan(x);
    if (fn == "atan2") return std::atan2(x, y);
    if (fn == "tanh") return std::tanh(x);
    if (fn == "exp") return std::exp(x);
    if (fn == "exp2") return std::exp2(x);
    if (fn == "log") return std::log(x);
    if (fn == "log2") return std::log2(x);
    if (fn == "pow") return std::pow(x, y);
    return 0.0;
}

enum class CheckKind : uint8_t { Arith, Div, FpToInt, IntDiv };

struct Occ {
    const Instruction* inst = nullptr;
    uint32_t lane = 0;
    CheckKind kind = CheckKind::Arith;
    BVNodeId cond = 0;
    std::vector<BVNodeId> ops;
    BVNodeId res = 0;
    uint32_t width = 32;      // the float width (Arith/Div/FpToInt operand), the integer width (IntDiv)
    uint32_t int_width = 32;  // FpToInt: the integer's width
    bool is_signed = true;    // IntDiv
    std::string op;
};

struct Out {
    const Instruction* inst = nullptr;
    uint32_t lane = 0;
    BVNodeId cond = 0;
    BVNodeId val = 0;
    int32_t param = -1;
    int64_t offset = 0;
    bool offset_known = false;
};

struct Modelled {
    uint32_t var = 0;
    std::string fn;
    std::vector<BVNodeId> args;
    uint32_t width = 32;
};

class MirValueProver {
public:
    MirValueProver(const Function& fn, const MirValueProverOptions& opts) : fn_(fn), opts_(opts) {}
    MirValueProofResult run();

private:
    const Function& fn_;
    const MirValueProverOptions& opts_;
    BVContext ctx_;
    InitMemEnv mem_;
    MirValueProofResult res_;
    const std::chrono::steady_clock::time_point t0_ = std::chrono::steady_clock::now();
    // The first pass over the checks: small per-query budgets, so every site
    // is tried before any gets the full one.
    bool quick_ = false;
    double prof_icp_ = 0.0, prof_nz_ = 0.0;   // BRASS_PROVE_TRACE: where the queries' time goes
    double prof_hooks_ = 0.0;                 // ... and the executor's calls into this prover
    uint32_t prof_queries_ = 0;
    std::optional<MirHazardKind> only_kind_;   // the second pass: the one kind still unknown
    std::unordered_map<uint32_t, MirInputRef> refs_;          // ctx var index -> where it came from
    std::unordered_map<uint32_t, BVNodeId> domain_;           // ctx var index -> its domain term
    std::unordered_map<uint32_t, std::pair<int64_t, int64_t>> int_bounds_;
    std::vector<Modelled> modelled_;
    std::unordered_set<const Value*> float_bits_;             // integers bitcast to floats
    std::vector<Occ> occs_;
    std::vector<Out> outs_;
    std::map<std::pair<const Instruction*, uint32_t>, uint32_t> visits_;
    std::map<std::pair<std::string, std::vector<BVNodeId>>, std::vector<BVNodeId>> call_cache_;
    std::map<std::string, BVNodeId> coords_;   // thread coordinates with the workgroup size known, by label
    std::unordered_set<std::string> unmodelled_;
    // A read-only descriptor's 32-bit slots, by (set, binding, byte offset,
    // as float): every read of one is one value. Descriptors the function
    // writes (or any, when a write's binding is not a constant) are not.
    std::map<std::tuple<int64_t, int64_t, int64_t, bool>, BVNodeId> slot_vars_;
    std::set<std::pair<int64_t, int64_t>> written_bindings_;
    bool written_unknown_ = false;
    // Each value's uses (operands and branch arguments), and each scalar
    // select's condition and visits: a site whose value reaches only one arm
    // of a select is a hazard only where that arm is taken.
    std::unordered_map<const Value*, std::vector<const Instruction*>> users_;
    std::unordered_map<const Instruction*, BVNodeId> sel_cond_;
    std::unordered_map<const Instruction*, uint32_t> sel_visits_;

    // The select a site's value is used by alone (through single-use float
    // arithmetic), and whether as its true arm.
    std::optional<std::pair<const Instruction*, bool>> select_guard(const Instruction* site) const {
        const Value* v = site->result();
        for (int depth = 0; v && depth < 16; ++depth) {
            auto it = users_.find(v);
            if (it == users_.end() || it->second.size() != 1) return std::nullopt;
            const Instruction* u = it->second[0];
            if (u->opcode() == Opcode::select && u->operand_count() == 3 && u->operand(0) != v) {
                if (u->operand(1) == v && u->operand(2) != v) return std::make_pair(u, true);
                if (u->operand(2) == v && u->operand(1) != v) return std::make_pair(u, false);
                return std::nullopt;
            }
            const Opcode op = u->opcode();
            const bool arith = op == Opcode::add || op == Opcode::sub || op == Opcode::mul ||
                               op == Opcode::sdiv || op == Opcode::neg ||
                               ((op == Opcode::call || op == Opcode::patchable_call) &&
                                !math_base_name(u->symbol()).empty());
            if (!arith || !u->result() || !u->type().is_float()) return std::nullopt;
            v = u->result();
        }
        return std::nullopt;
    }

    BVNodeId tru() { return ctx_.make_const(1, 1); }
    BVNodeId land(BVNodeId a, BVNodeId b) { return ctx_.make_binary(BVOp::And, a, b, 1); }
    BVNodeId lnot(BVNodeId a) { return ctx_.make_unary(BVOp::Not, a, 1); }
    BVNodeId fconst(double v, uint32_t w) { return ctx_.make_const(fbits(v, w), w); }
    BVNodeId fmax_const(uint32_t w) { return ctx_.make_const(w == 32 ? 0x7F7FFFFFULL : 0x7FEFFFFFFFFFFFFFULL, w); }
    BVNodeId finite(BVNodeId x) {
        const uint32_t w = ctx_.width(x);
        return ctx_.make_binary(BVOp::FLe, ctx_.make_unary(BVOp::FAbs, x, w), fmax_const(w), 1);
    }
    BVNodeId is_nan(BVNodeId x) { return ctx_.make_binary(BVOp::FNe, x, x, 1); }
    BVNodeId is_inf(BVNodeId x) {
        const uint32_t w = ctx_.width(x);
        return ctx_.make_binary(BVOp::FGt, ctx_.make_unary(BVOp::FAbs, x, w), fmax_const(w), 1);
    }

    BVNodeId new_float(MirInputRef ref, MirInputDomain d, uint32_t w) {
        ref.is_float = true;
        BVNodeId v = ctx_.make_var(ref.label, w, true);
        const uint32_t vi = static_cast<uint32_t>(ctx_.nodes()[v].imm);
        refs_[vi] = std::move(ref);
        BVNodeId term = tru();
        if (std::isfinite(d.lo)) term = land(term, ctx_.make_binary(BVOp::FGe, v, fconst(d.lo, w), 1));
        else term = land(term, ctx_.make_binary(BVOp::FEq, v, v, 1));
        if (std::isfinite(d.hi)) term = land(term, ctx_.make_binary(BVOp::FLe, v, fconst(d.hi, w), 1));
        domain_[vi] = term;
        return v;
    }

    BVNodeId new_int(MirInputRef ref, MirInputDomain d, uint32_t w) {
        ref.is_float = false;
        BVNodeId v = ctx_.make_var(ref.label, w, false);
        const uint32_t vi = static_cast<uint32_t>(ctx_.nodes()[v].imm);
        refs_[vi] = std::move(ref);
        const double smin = w >= 64 ? -9.2233720368547758e18 : -std::ldexp(1.0, static_cast<int>(w) - 1);
        const double smax = w >= 64 ? 9.2233720368547748e18 : std::ldexp(1.0, static_cast<int>(w) - 1) - 1;
        const int64_t lo = static_cast<int64_t>(std::max(d.lo, smin));
        const int64_t hi = static_cast<int64_t>(std::min(d.hi, smax));
        int_bounds_[vi] = {lo, hi};
        domain_[vi] = land(ctx_.make_binary(BVOp::Sge, v, ctx_.make_const(static_cast<uint64_t>(lo) & width_mask(w), w), 1),
                           ctx_.make_binary(BVOp::Sle, v, ctx_.make_const(static_cast<uint64_t>(hi) & width_mask(w), w), 1));
        return v;
    }

    MirInputDomain lane_domain(uint32_t param, uint32_t lane, Type t) const {
        auto it = opts_.params.find(param);
        if (it != opts_.params.end() && lane < it->second.lanes.size()) return it->second.lanes[lane];
        if (t.is_float()) return opts_.default_float;
        if (t == Type::i64()) return opts_.default_i64;
        return opts_.default_int;
    }

    MirInputDomain load_domain(int32_t param) const {
        if (param >= 0) {
            auto it = opts_.params.find(static_cast<uint32_t>(param));
            if (it != opts_.params.end() && it->second.loads) return *it->second.loads;
        }
        return opts_.loaded_float;
    }

    // The parameter a pointer is based on (-1 unknown, -2 a local alloca),
    // with the constant byte offset added to it.
    int32_t base_param(const Value* v, int64_t& off, bool& known) const {
        off = 0;
        known = true;
        for (int guard = 0; v && guard < 64; ++guard) {
            if (v->is_block_param()) {
                if (v->defining_block() == fn_.entry_block()) return static_cast<int32_t>(v->param_index());
                known = false;
                return -1;
            }
            const Instruction* d = v->defining_instruction();
            if (!d) break;
            if (d->opcode() == Opcode::alloca_) return -2;
            if ((d->opcode() == Opcode::add || d->opcode() == Opcode::sub) && d->operand_count() == 2 &&
                d->operand(0) && d->operand(0)->type().is_pointer_or_gcref()) {
                const Value* rhs = d->operand(1);
                const Instruction* rd = rhs ? rhs->defining_instruction() : nullptr;
                if (rd && (rd->opcode() == Opcode::iconst_i32 || rd->opcode() == Opcode::iconst_i64)) {
                    int64_t c = rd->opcode() == Opcode::iconst_i32 ? rd->imm_i32() : rd->imm_i64();
                    off += d->opcode() == Opcode::add ? c : -c;
                } else {
                    known = false;
                }
                v = d->operand(0);
                continue;
            }
            break;
        }
        known = false;
        return -1;
    }

    std::string label_of(const Instruction* inst, std::string_view what) const {
        std::string s(what);
        if (inst && inst->result()) s += " %" + std::to_string(inst->result()->id());
        return s;
    }

    void add_occ(Occ o) {
        uint32_t& n = visits_[{o.inst, o.lane}];
        if (n >= opts_.max_visits_per_site) return;
        ++n;
        occs_.push_back(std::move(o));
    }

    bool model_call(const Instruction* call, const std::vector<BVNodeId>& args, BVNodeId cond,
                    BVNodeId& scalar, std::vector<BVNodeId>& lanes);
    void observe(SymInstEvent& ev);
    BVNodeId domain_for(BVNodeId root);
    bool validate(std::vector<uint64_t>& model, BVNodeId full);
    MirProofStatus decide(BVNodeId bad, uint32_t sat_conflicts, MirHazard& h, const Occ& occ);
    void check(const Occ& o, const std::vector<FpRange>& global, const std::unordered_map<BVNodeId, size_t>& gi);
    void record(MirHazardKind kind, const Occ& o, MirProofStatus st, MirHazard h);
};

} // namespace brass::verify::mir_vp_detail
