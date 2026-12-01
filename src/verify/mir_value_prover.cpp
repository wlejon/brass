#include <brass/verify/mir_value_prover.hpp>

#include <brass/mir/block.hpp>
#include <brass/mir/function.hpp>
#include <brass/mir/instruction.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/verify/bv_icp_float.hpp>
#include <brass/verify/smt_equiv.hpp>

#include "mir_sym_exec.hpp"

#include <brass/core/env.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <tuple>
#include <unordered_set>

namespace brass::verify {

const char* mir_hazard_kind_name(MirHazardKind k) noexcept {
    switch (k) {
        case MirHazardKind::InvalidOperation: return "nan";
        case MirHazardKind::DivisionByZero: return "div-zero";
        case MirHazardKind::Overflow: return "overflow";
        case MirHazardKind::IntDivisionByZero: return "int-div-zero";
        case MirHazardKind::FloatToIntRange: return "float-to-int";
    }
    return "?";
}

const char* mir_proof_status_name(MirProofStatus s) noexcept {
    switch (s) {
        case MirProofStatus::Proven: return "proven";
        case MirProofStatus::Counterexample: return "counterexample";
        case MirProofStatus::Unknown: return "unknown";
    }
    return "?";
}

namespace {

constexpr double kPi = 3.14159265358979323846;

uint64_t fbits(double v, uint32_t w) {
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

double fval(uint64_t bits, uint32_t w) {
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

constexpr MathModel kMathModels[] = {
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

// "sinf", "ptx_sin", "gpu_sin", "sin" → "sin".
std::string math_base_name(std::string_view sym) {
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

double run_math(const std::string& fn, const std::vector<double>& a) {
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

class Prover {
public:
    Prover(const Function& fn, const MirValueProverOptions& opts) : fn_(fn), opts_(opts) {}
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
    std::unordered_map<uint32_t, MirInputRef> refs_;          // ctx var index → where it came from
    std::unordered_map<uint32_t, BVNodeId> domain_;           // ctx var index → its domain term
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

bool Prover::model_call(const Instruction* call, const std::vector<BVNodeId>& args, BVNodeId cond,
                        BVNodeId& scalar, std::vector<BVNodeId>& lanes) {
    const std::string sym(call->symbol());
    const Type rt = call->type();
    // With the workgroup size known, the thread coordinates are plain bounded
    // integers: a workgroup's size that constant, a thread's place in it
    // below it, a workgroup's place below 65536, a global id below 65536
    // workgroups (no masks of the executor's model, which interval solving
    // cannot narrow).
    if (args.empty() && rt.is_integer() && sym.rfind("ptx_", 0) == 0 &&
        (sym.back() == 'x' || sym.back() == 'y' || sym.back() == 'z')) {
        const uint32_t axis = static_cast<uint32_t>(sym.back() - 'x');
        const uint32_t size = opts_.workgroup_size[axis];
        const std::string base = sym.substr(4, sym.size() - 6);
        const char* name = base == "tid" ? "local_id" : base == "ctaid" ? "workgroup_id"
                         : (base == "global_tid" || base == "global_id") ? "global_id" : nullptr;
        if (size > 0 && (base == "ntid" || name)) {
            const uint32_t w = type_bv_width(rt);
            if (base == "ntid") {
                scalar = ctx_.make_const(size, w);
                return true;
            }
            const std::string label = std::string(name) + "." + sym.back();
            auto it = coords_.find(label);
            if (it == coords_.end()) {
                MirInputRef r;
                r.kind = MirInputRef::Kind::Call;
                r.inst = call;
                r.label = label;
                const double hi = base == "tid" ? size - 1.0 : base == "ctaid" ? 65535.0 : 65536.0 * size - 1.0;
                MirInputDomain d{0.0, hi};
                if (opts_.describe_input) opts_.describe_input(r, d);
                it = coords_.emplace(label, new_int(std::move(r), d, w)).first;
            }
            scalar = it->second;
            return true;
        }
    }
    // Thread and grid coordinates: the executor's own bounded model.
    if (sym.rfind("ptx_", 0) == 0 &&
        (sym.find("tid") != std::string::npos || sym.find("ctaid") != std::string::npos ||
         sym.find("lane") != std::string::npos)) {
        return false;
    }
    auto cached = [&](uint32_t count, auto make) -> std::vector<BVNodeId>& {
        // By result type too: a scalar and a vector read at one offset
        // (`u.v.x`, then `u.v`) are different values.
        auto key = std::make_pair(sym + "#" + to_string(rt) + "#" + std::to_string(count), args);
        auto it = call_cache_.find(key);
        if (it != call_cache_.end()) return it->second;
        std::vector<BVNodeId> v;
        for (uint32_t i = 0; i < count; ++i) v.push_back(make(i));
        return call_cache_.emplace(std::move(key), std::move(v)).first->second;
    };
    auto result_ref = [&](uint32_t lane) {
        MirInputRef r;
        r.kind = MirInputRef::Kind::Call;
        r.inst = call;
        r.lane = lane;
        r.label = label_of(call, sym) + (rt.is_vector() ? "[" + std::to_string(lane) + "]" : "");
        return r;
    };

    if (sym == "ptx_u32_to_f32" && args.size() == 1) {
        scalar = ctx_.make_unary(BVOp::SiToFp, ctx_.make_zext(args[0], 32), 32);
        return true;
    }
    if ((sym == "ptx_i32_to_f32" || sym == "i32_to_f32") && args.size() == 1) {
        scalar = ctx_.make_unary(BVOp::SiToFp, args[0], 32);
        return true;
    }
    if ((sym == "ptx_f32_to_u32" || sym == "ptx_f32_to_i32" || sym == "f32_to_i32") && args.size() == 1) {
        const bool is_u = sym == "ptx_f32_to_u32";
        Occ o;
        o.inst = call;
        o.kind = CheckKind::FpToInt;
        o.cond = cond;
        o.ops = {args[0]};
        o.width = 32;
        o.int_width = is_u ? 33 : 32;   // an unsigned 32-bit range is checked as [0, 2^32)
        o.op = sym;
        BVNodeId wide = ctx_.make_unary(BVOp::FpToSi, args[0], 64);
        o.res = ctx_.make_extract(wide, 31, 0);
        add_occ(o);
        scalar = o.res;
        return true;
    }
    if ((sym == "rsqrtf" || sym == "rsqrt" || sym == "ptx_rsqrt") && args.size() == 1) {
        const uint32_t w = ctx_.width(args[0]);
        scalar = ctx_.make_binary(BVOp::FDiv, fconst(1.0, w), ctx_.make_unary(BVOp::FSqrt, args[0], w), w);
        return true;
    }
    if ((sym == "sqrtf" || sym == "ptx_sqrt" || sym == "ptx_sqrt_rn") && args.size() == 1) {
        scalar = ctx_.make_unary(BVOp::FSqrt, args[0], ctx_.width(args[0]));
        return true;
    }
    if ((sym == "ptx_rcp" || sym == "ptx_rcp_approx") && args.size() == 1) {
        const uint32_t w = ctx_.width(args[0]);
        scalar = ctx_.make_binary(BVOp::FDiv, fconst(1.0, w), args[0], w);
        return true;
    }

    const std::string math = math_base_name(sym);
    if (!math.empty() && rt.is_float()) {
        const MathModel* m = nullptr;
        for (const auto& mm : kMathModels) {
            if (math == mm.name) m = &mm;
        }
        if (!m || args.size() < m->arity) return false;
        const uint32_t w = ctx_.width(args[0]);
        auto& v = cached(1, [&](uint32_t) {
            MirInputDomain d{m->lo, m->hi};
            // A monotone function's result lies between its values at the
            // ends of its argument's enclosure (over the input domains), with
            // room for a GPU's approximate math. Arguments outside where it
            // is defined are its NaN / infinity cases, spelled out below.
            const bool inc = math == "exp" || math == "exp2" || math == "log" || math == "log2" ||
                             math == "atan" || math == "tanh" || math == "asin";
            if (m->arity == 1 && (inc || math == "acos")) {
                FloatIcpOptions eo;
                eo.max_boxes = 8;
                eo.timeout_ms = std::min<uint64_t>(opts_.query_timeout_ms, 20);
                eo.int_var_bounds = int_bounds_;
                const FpRange ar = enclose_fp(ctx_, args[0], domain_for(args[0]), eo);
                double lo = ar.lo, hi = ar.hi;
                if (math == "log" || math == "log2") lo = std::max(lo, 0.0);
                if (math == "asin" || math == "acos") {
                    lo = std::max(lo, -1.0);
                    hi = std::min(hi, 1.0);
                }
                if (ar.reachable && std::isfinite(lo) && std::isfinite(hi) && lo <= hi) {
                    double flo = run_math(math, {inc ? lo : hi});
                    double fhi = run_math(math, {inc ? hi : lo});
                    auto widen = [](double y, double dir) { return y + dir * (std::fabs(y) * 1e-3 + 1e-6); };
                    if (std::isfinite(flo)) d.lo = std::max(d.lo, widen(flo, -1.0));
                    if (std::isfinite(fhi)) d.hi = std::min(d.hi, widen(fhi, 1.0));
                    if (math == "exp" || math == "exp2") d.lo = std::max(d.lo, 0.0);
                    if (d.lo > d.hi) d = {m->lo, m->hi};
                }
            }
            BVNodeId var = new_float(result_ref(0), d, w);
            modelled_.push_back({static_cast<uint32_t>(ctx_.nodes()[var].imm), math,
                                 std::vector<BVNodeId>(args.begin(), args.begin() + m->arity), w});
            return var;
        });
        BVNodeId x = args[0];
        BVNodeId nan = ctx_.make_const(w == 32 ? 0x7FC00000ULL : 0x7FF8000000000000ULL, w);
        BVNodeId pinf = fconst(INFINITY, w);
        BVNodeId zero = fconst(0.0, w);
        BVNodeId out = v[0];
        if (math == "asin" || math == "acos") {
            out = ctx_.make_ite(ctx_.make_binary(BVOp::FLe, ctx_.make_unary(BVOp::FAbs, x, w), fconst(1.0, w), 1), out, nan);
        } else if (math == "atan2") {
            BVNodeId both0 = land(ctx_.make_binary(BVOp::FEq, x, zero, 1), ctx_.make_binary(BVOp::FEq, args[1], zero, 1));
            out = ctx_.make_ite(both0, nan, out);
        } else if (math == "exp" || math == "exp2") {
            const double lim = math == "exp" ? 88.72283935546875 : 128.0;
            out = ctx_.make_ite(ctx_.make_binary(BVOp::FGt, x, fconst(lim, w), 1), pinf, out);
        } else if (math == "log" || math == "log2") {
            out = ctx_.make_ite(ctx_.make_binary(BVOp::FLt, x, zero, 1), nan,
                                ctx_.make_ite(ctx_.make_binary(BVOp::FEq, x, zero, 1), fconst(-INFINITY, w), out));
        } else if (math == "pow") {
            // GLSL: undefined for x < 0, and for x == 0 with y <= 0. Overflow
            // is not modelled: the result is any finite non-negative float.
            BVNodeId bad = ctx_.make_binary(
                BVOp::Or, ctx_.make_binary(BVOp::FLt, x, zero, 1),
                land(ctx_.make_binary(BVOp::FEq, x, zero, 1), ctx_.make_binary(BVOp::FLe, args[1], zero, 1)), 1);
            out = ctx_.make_ite(bad, nan, out);
        }
        scalar = out;
        return true;
    }

    // Fragment-stage values: a screen derivative is the difference of a value
    // between neighbouring pixels (bounded by the derivative domain), and the
    // fragment's own coordinates.
    if (rt.is_float() && (sym.rfind("spirv_dpdx", 0) == 0 || sym.rfind("spirv_dpdy", 0) == 0 ||
                          sym.rfind("spirv_fwidth", 0) == 0)) {
        const bool fwidth = sym.rfind("spirv_fwidth", 0) == 0;
        MirInputDomain d = opts_.derivative;
        if (fwidth) d = {0.0, 2.0 * std::max(std::fabs(d.lo), std::fabs(d.hi))};
        MirInputRef r = result_ref(0);
        r.label = std::string(fwidth ? "fwidth" : sym.rfind("spirv_dpdx", 0) == 0 ? "dpdx" : "dpdy") +
                  (call->result() ? " %" + std::to_string(call->result()->id()) : std::string{});
        if (opts_.describe_input) opts_.describe_input(r, d);
        auto& v = cached(1, [&](uint32_t) { return new_float(r, d, type_bv_width(rt)); });
        scalar = v[0];
        return true;
    }
    if (rt.is_float() && sym.rfind("spirv_frag_coord_", 0) == 0) {
        const char axis = sym.back();
        MirInputDomain d = axis == 'z' ? MirInputDomain{0.0, 1.0}
                         : axis == 'w' ? MirInputDomain{1e-6, 1e6}       // 1 / clip w: positive
                                       : MirInputDomain{0.0, 16384.0};   // pixel centres on screen
        MirInputRef r = result_ref(0);
        r.label = std::string("frag_coord.") + axis;
        if (opts_.describe_input) opts_.describe_input(r, d);
        auto& v = cached(1, [&](uint32_t) { return new_float(r, d, type_bv_width(rt)); });
        scalar = v[0];
        return true;
    }

    // A stage's inputs: (location, desc, lane), named "in<location>.<lane>";
    // a float takes the default float domain, an integer the default int's.
    if (sym == "spirv_stage_in" && !rt.is_void() && !rt.is_vector()) {
        auto& v = cached(1, [&](uint32_t) {
            static const char* kLane[] = {"x", "y", "z", "w"};
            auto const_arg = [&](size_t i) -> int64_t {
                if (i >= args.size()) return -1;
                const BVNode& n = ctx_.nodes()[args[i]];
                return n.op == BVOp::Const ? static_cast<int64_t>(static_cast<int32_t>(n.imm)) : -1;
            };
            const int64_t loc = const_arg(0);
            const int64_t lane = const_arg(2);
            MirInputRef r = result_ref(0);
            r.label = "in" + (loc >= 0 ? std::to_string(loc) : std::string("?")) +
                      (lane >= 0 && lane < 4 ? std::string(".") + kLane[lane] : std::string{});
            r.binding = static_cast<int32_t>(loc);
            r.lane = lane >= 0 ? static_cast<uint32_t>(lane) : 0;
            MirInputDomain d = rt.is_float() ? opts_.default_float : opts_.default_int;
            if (opts_.describe_input) opts_.describe_input(r, d);
            return rt.is_float() ? new_float(std::move(r), d, type_bv_width(rt))
                                 : new_int(std::move(r), d, type_bv_width(rt));
        });
        scalar = v[0];
        return true;
    }
    if ((sym == "spirv_vertex_index" || sym == "spirv_instance_index") && rt.is_integer()) {
        auto& v = cached(1, [&](uint32_t) {
            MirInputRef r = result_ref(0);
            r.label = sym == "spirv_vertex_index" ? "vertex_index" : "instance_index";
            MirInputDomain d{0.0, 16777216.0};
            if (opts_.describe_input) opts_.describe_input(r, d);
            return new_int(std::move(r), d, type_bv_width(rt));
        });
        scalar = v[0];
        return true;
    }

    // Values read through descriptors: buffers and textures.
    if (sym == "spirv_buffer_length") {
        auto& v = cached(1, [&](uint32_t) {
            MirInputRef r = result_ref(0);
            MirInputDomain d{0.0, 1073741824.0};
            for (size_t i = 0; i < 2 && i < args.size(); ++i) {
                const BVNode& n = ctx_.nodes()[args[i]];
                const int32_t c = n.op == BVOp::Const ? static_cast<int32_t>(n.imm) : -1;
                (i == 0 ? r.set : r.binding) = c;
            }
            r.length = true;
            if (opts_.describe_input) opts_.describe_input(r, d);
            return new_int(std::move(r), d, std::max<uint32_t>(type_bv_width(rt), 8));
        });
        scalar = v[0];
        return true;
    }
    if (sym == "spirv_buffer_load" || sym == "spirv_tex_fetch" || sym.rfind("spirv_image_", 0) == 0 ||
        sym.rfind("spirv_tex", 0) == 0) {
        // (set, binding, ...): a buffer load's last argument is its byte offset.
        auto const_arg = [&](size_t i) -> int64_t {
            if (i >= args.size()) return -1;
            const BVNode& n = ctx_.nodes()[args[i]];
            return n.op == BVOp::Const ? static_cast<int64_t>(static_cast<int32_t>(n.imm)) : -1;
        };
        const bool is_buffer = sym == "spirv_buffer_load";
        auto described = [&](uint32_t lane, bool is_float, MirInputDomain d, uint32_t w) {
            MirInputRef r = result_ref(lane);
            r.set = static_cast<int32_t>(const_arg(0));
            r.binding = static_cast<int32_t>(const_arg(1));
            if (is_buffer) {
                const int64_t off = const_arg(3);
                r.offset = off >= 0 ? off + 4 * static_cast<int64_t>(lane) : -1;
            }
            if (opts_.describe_input) opts_.describe_input(r, d);
            return is_float ? new_float(std::move(r), d, w) : new_int(std::move(r), d, w);
        };
        // A 32-bit lane of a read-only buffer at a constant offset is its
        // slot's value, whichever load reads it (`u.v.x`, then `u.v`).
        const int64_t cset = const_arg(0), cbinding = const_arg(1), coff = is_buffer ? const_arg(3) : -1;
        const bool by_slot = is_buffer && cset >= 0 && cbinding >= 0 && coff >= 0 && !written_unknown_ &&
                             !written_bindings_.count({cset, cbinding});
        auto slot = [&](uint32_t lane, bool is_float, MirInputDomain d, uint32_t w) {
            if (!by_slot || w != 32) return described(lane, is_float, d, w);
            const auto key = std::make_tuple(cset, cbinding, coff + 4 * static_cast<int64_t>(lane), is_float);
            if (auto it = slot_vars_.find(key); it != slot_vars_.end()) return it->second;
            const BVNodeId v = described(lane, is_float, d, w);
            slot_vars_.emplace(key, v);
            return v;
        };
        if (rt.is_vector()) {
            const Type et = rt.element_type();
            const uint32_t ew = type_bv_width(et);
            lanes = cached(rt.vector_lanes(), [&](uint32_t l) {
                return slot(l, et.is_float(), et.is_float() ? opts_.loaded_float : opts_.default_int, ew);
            });
            return true;
        }
        if (rt.is_void()) return true;
        const uint32_t w = type_bv_width(rt);
        const bool as_float = rt.is_float() || float_bits_.count(call->result()) > 0;
        auto& v = cached(1, [&](uint32_t) {
            return slot(0, as_float, as_float ? opts_.loaded_float : opts_.default_int, w);
        });
        scalar = v[0];
        return true;
    }
    if (sym.rfind("ptx_atom_", 0) == 0 || sym.rfind("spirv_atomic", 0) == 0) {
        if (rt.is_void()) return true;
        scalar = new_int(result_ref(0), {-2147483648.0, 2147483647.0}, type_bv_width(rt));
        unmodelled_.insert(sym + " (memory effect not modelled)");
        return true;
    }
    if (sym.find("sync") != std::string::npos || sym.find("barrier") != std::string::npos) {
        return true;   // ordering only: no value
    }
    // A stage's outputs and stores: values leave the function and nothing it
    // computes depends on them. A demoted fragment keeps running as a helper,
    // so what follows is still checked. A later read of a stored resource
    // takes the loaded domain, not the value stored: that is an assumption.
    if (rt.is_void() && (sym == "spirv_stage_out" || sym == "spirv_set_vertex_position" ||
                         sym == "spirv_set_frag_depth" || sym == "spirv_set_frag_depth_less" ||
                         sym == "spirv_demote_to_helper")) {
        return true;
    }
    if (rt.is_void() && (sym == "spirv_buffer_store" || sym == "spirv_img_store" ||
                         sym.rfind("ptx_shared_store_", 0) == 0)) {
        unmodelled_.insert(sym + " (a later read takes the loaded domain, not the value stored)");
        return true;
    }
    if (call->opcode() == Opcode::call && !rt.is_void()) {
        // Anything else: an unconstrained result, so what depends on it stays unknown.
        unmodelled_.insert(sym);
        if (rt.is_vector()) {
            const Type et = rt.element_type();
            for (uint32_t l = 0; l < rt.vector_lanes(); ++l) {
                MirInputRef r = result_ref(l);
                BVNodeId var = ctx_.make_var(r.label, type_bv_width(et), et.is_float());
                refs_[static_cast<uint32_t>(ctx_.nodes()[var].imm)] = r;
                lanes.push_back(var);
            }
        } else {
            MirInputRef r = result_ref(0);
            r.is_float = rt.is_float();
            BVNodeId var = ctx_.make_var(r.label, type_bv_width(rt), rt.is_float());
            refs_[static_cast<uint32_t>(ctx_.nodes()[var].imm)] = r;
            scalar = var;
        }
        return true;
    }
    return false;
}

void Prover::observe(SymInstEvent& ev) {
    const Instruction* inst = ev.inst;
    auto& vals = *ev.vals;
    auto& vecs = *ev.vec_vals;
    const Opcode op = inst->opcode();
    const Type t = inst->type();
    auto scalar_of = [&](const Value* v) -> BVNodeId {
        auto it = vals.find(v);
        return it == vals.end() ? UINT32_MAX : it->second;
    };
    auto lanes_of = [&](const Value* v) -> const std::vector<BVNodeId>* {
        auto it = vecs.find(v);
        return it == vecs.end() ? nullptr : &it->second;
    };
    auto arith = [&](CheckKind kind, std::vector<const Value*> operands) {
        if (!inst->result()) return;
        BVNodeId r = scalar_of(inst->result());
        if (r == UINT32_MAX) return;
        Occ o;
        o.inst = inst;
        o.kind = kind;
        o.cond = ev.cond;
        o.res = r;
        o.width = type_bv_width(t);
        o.op = std::string(opcode_name(op));
        for (const Value* v : operands) {
            BVNodeId n = scalar_of(v);
            if (n == UINT32_MAX) return;
            o.ops.push_back(n);
        }
        add_occ(std::move(o));
    };
    auto vec_arith = [&](CheckKind kind, size_t nops) {
        if (!inst->result() || !t.is_vector() || !t.element_type().is_float()) return;
        const auto* r = lanes_of(inst->result());
        if (!r) return;
        std::vector<const std::vector<BVNodeId>*> ops;
        for (size_t i = 0; i < nops; ++i) {
            const auto* l = lanes_of(inst->operand(i));
            if (!l || l->size() != r->size()) return;
            ops.push_back(l);
        }
        for (uint32_t lane = 0; lane < r->size(); ++lane) {
            Occ o;
            o.inst = inst;
            o.lane = lane;
            o.kind = kind;
            o.cond = ev.cond;
            o.res = (*r)[lane];
            o.width = type_bv_width(t.element_type());
            o.op = std::string(opcode_name(op));
            for (const auto* l : ops) o.ops.push_back((*l)[lane]);
            add_occ(std::move(o));
        }
    };
    auto out_value = [&](const Value* ptr, int64_t extra, BVNodeId val, uint32_t lane) {
        Out out;
        out.inst = inst;
        out.lane = lane;
        out.cond = ev.cond;
        out.val = val;
        if (ptr) {
            out.param = base_param(ptr, out.offset, out.offset_known);
            out.offset += extra;
        }
        if (out.param == -2) return;   // a local
        outs_.push_back(out);
    };

    switch (op) {
        case Opcode::load:
        case Opcode::load_indexed: {
            if (!inst->result()) break;
            const bool floaty = t.is_float() || float_bits_.count(inst->result()) > 0;
            if (!floaty) break;
            int64_t off = 0;
            bool known = false;
            const int32_t p = base_param(inst->operand(0), off, known);
            if (p == -2) break;
            MirInputRef r;
            r.kind = MirInputRef::Kind::Load;
            r.param = p >= 0 ? static_cast<uint32_t>(p) : 0;
            r.inst = inst;
            r.label = label_of(inst, "load");
            vals[inst->result()] = new_float(std::move(r), load_domain(p), type_bv_width(t));
            break;
        }
        case Opcode::vload: {
            if (!inst->result() || !t.is_vector() || !t.element_type().is_float()) break;
            int64_t off = 0;
            bool known = false;
            const int32_t p = base_param(inst->operand(0), off, known);
            if (p == -2) break;
            std::vector<BVNodeId> lanes;
            for (uint32_t l = 0; l < t.vector_lanes(); ++l) {
                MirInputRef r;
                r.kind = MirInputRef::Kind::Load;
                r.param = p >= 0 ? static_cast<uint32_t>(p) : 0;
                r.inst = inst;
                r.lane = l;
                r.label = label_of(inst, "load") + "[" + std::to_string(l) + "]";
                lanes.push_back(new_float(std::move(r), load_domain(p), type_bv_width(t.element_type())));
            }
            vecs[inst->result()] = std::move(lanes);
            break;
        }
        case Opcode::add:
        case Opcode::sub:
        case Opcode::mul:
            if (t.is_float()) arith(CheckKind::Arith, {inst->operand(0), inst->operand(1)});
            break;
        case Opcode::sdiv:
            if (t.is_float()) {
                arith(CheckKind::Div, {inst->operand(0), inst->operand(1)});
                break;
            }
            [[fallthrough]];
        case Opcode::udiv:
        case Opcode::smod:
        case Opcode::umod:
            if (t.is_integer() && inst->result()) {
                Occ o;
                o.inst = inst;
                o.kind = CheckKind::IntDiv;
                o.cond = ev.cond;
                o.width = type_bv_width(t);
                o.is_signed = op == Opcode::sdiv || op == Opcode::smod;
                o.op = std::string(opcode_name(op));
                BVNodeId a = scalar_of(inst->operand(0)), b = scalar_of(inst->operand(1));
                if (a == UINT32_MAX || b == UINT32_MAX) break;
                o.ops = {a, b};
                o.res = scalar_of(inst->result());
                add_occ(std::move(o));
            }
            break;
        case Opcode::sqrt_f32:
        case Opcode::sqrt_f64:
        case Opcode::fptrunc_f32_f64:
            arith(CheckKind::Arith, {inst->operand(0)});
            break;
        case Opcode::fma_f32:
        case Opcode::fma_f64: {
            // The executor leaves fma uninterpreted (equivalence checks pair
            // it by name); its value here is the fused operation itself.
            const BVNodeId a = scalar_of(inst->operand(0)), b = scalar_of(inst->operand(1)),
                           c = scalar_of(inst->operand(2));
            if (inst->result() && a != UINT32_MAX && b != UINT32_MAX && c != UINT32_MAX) {
                vals[inst->result()] = ctx_.make_ternary(BVOp::FFma, a, b, c, type_bv_width(t));
            }
            arith(CheckKind::Arith, {inst->operand(0), inst->operand(1), inst->operand(2)});
            break;
        }
        case Opcode::fptosi_i32:
        case Opcode::fptosi_i32_f32:
        case Opcode::fptosi_i64:
        case Opcode::fptosi_i64_f32: {
            if (!inst->result()) break;
            BVNodeId a = scalar_of(inst->operand(0));
            if (a == UINT32_MAX) break;
            Occ o;
            o.inst = inst;
            o.kind = CheckKind::FpToInt;
            o.cond = ev.cond;
            o.ops = {a};
            o.res = scalar_of(inst->result());
            o.width = ctx_.width(a);
            o.int_width = type_bv_width(t);
            o.op = std::string(opcode_name(op));
            add_occ(std::move(o));
            break;
        }
        case Opcode::call:
        case Opcode::patchable_call:
            if (t.is_float() && !math_base_name(inst->symbol()).empty()) {
                std::vector<const Value*> operands(inst->operands().begin(), inst->operands().end());
                arith(CheckKind::Arith, operands);
                if (!occs_.empty() && occs_.back().inst == inst) occs_.back().op = std::string(inst->symbol());
            }
            break;
        case Opcode::vadd:
        case Opcode::vsub:
        case Opcode::vmul:
            vec_arith(CheckKind::Arith, 2);
            break;
        case Opcode::vdiv:
            vec_arith(CheckKind::Div, 2);
            break;
        case Opcode::vfma: {
            const auto* a = lanes_of(inst->operand(0));
            const auto* b = lanes_of(inst->operand(1));
            const auto* c = lanes_of(inst->operand(2));
            if (inst->result() && t.is_vector() && t.element_type().is_float() && a && b && c &&
                a->size() == b->size() && b->size() == c->size()) {
                std::vector<BVNodeId> r;
                for (size_t l = 0; l < a->size(); ++l) {
                    r.push_back(ctx_.make_ternary(BVOp::FFma, (*a)[l], (*b)[l], (*c)[l], type_bv_width(t.element_type())));
                }
                vecs[inst->result()] = std::move(r);
            }
            vec_arith(CheckKind::Arith, 3);
            break;
        }
        case Opcode::vsqrt:
            vec_arith(CheckKind::Arith, 1);
            break;
        case Opcode::store:
        case Opcode::store_indexed: {
            const Value* v = op == Opcode::store ? inst->operand(1) : inst->operand(2);
            if (!v || !(v->type().is_float() || inst->memory_type().is_float())) break;
            if (!v->type().is_float()) break;
            BVNodeId n = scalar_of(v);
            if (n == UINT32_MAX) break;
            out_value(inst->operand(0), inst->offset(), n, 0);
            // An indexed store adds a variable index to the constant offset.
            if (op == Opcode::store_indexed && !outs_.empty() && outs_.back().inst == inst) outs_.back().offset_known = false;
            break;
        }
        case Opcode::vstore: {
            const Value* v = inst->operand(1);
            if (!v || !v->type().is_vector() || !v->type().element_type().is_float()) break;
            const auto* l = lanes_of(v);
            if (!l) break;
            const int64_t eb = static_cast<int64_t>(v->type().element_type().size_in_bytes());
            for (uint32_t lane = 0; lane < l->size(); ++lane) {
                out_value(inst->operand(0), inst->offset() + eb * lane, (*l)[lane], lane);
            }
            break;
        }
        case Opcode::select: {
            if (inst->operand_count() == 3 && !t.is_vector()) {
                const BVNodeId c = scalar_of(inst->operand(0));
                if (c != UINT32_MAX) sel_cond_[inst] = c;
                ++sel_visits_[inst];
            }
            break;
        }
        case Opcode::ret: {
            if (inst->operand_count() == 0 || !inst->operand(0)) break;
            const Value* v = inst->operand(0);
            if (v->type().is_float()) {
                BVNodeId n = scalar_of(v);
                if (n != UINT32_MAX) out_value(nullptr, 0, n, 0);
            } else if (v->type().is_vector() && v->type().element_type().is_float()) {
                if (const auto* l = lanes_of(v)) {
                    for (uint32_t lane = 0; lane < l->size(); ++lane) out_value(nullptr, 0, (*l)[lane], lane);
                }
            }
            break;
        }
        default:
            break;
    }
}

BVNodeId Prover::domain_for(BVNodeId root) {
    const auto& nodes = ctx_.nodes();
    std::vector<uint8_t> seen(nodes.size(), 0);
    std::vector<BVNodeId> stack{root};
    BVNodeId term = tru();
    while (!stack.empty()) {
        BVNodeId u = stack.back();
        stack.pop_back();
        if (u >= nodes.size() || seen[u]) continue;
        seen[u] = 1;
        const BVNode& n = nodes[u];
        if (n.op == BVOp::Var) {
            auto it = domain_.find(static_cast<uint32_t>(n.imm));
            if (it != domain_.end()) term = land(term, it->second);
            continue;
        }
        if (n.op == BVOp::Const) continue;
        stack.push_back(n.a);
        stack.push_back(n.b);
        stack.push_back(n.c);
    }
    return term;
}

bool Prover::validate(std::vector<uint64_t>& model, BVNodeId full) {
    model.resize(ctx_.vars().size(), 0);
    // The modelled math results take the real function of their arguments,
    // inner calls first (they were made in execution order).
    for (int pass = 0; pass < 3; ++pass) {
        bool changed = false;
        for (const auto& m : modelled_) {
            std::vector<double> a;
            for (BVNodeId arg : m.args) a.push_back(fval(ctx_.eval_concrete(arg, model), ctx_.width(arg)));
            const double r = run_math(m.fn, a);
            if (!std::isfinite(r)) continue;   // the NaN / infinite cases are spelled out in the terms
            const uint64_t bits = fbits(r, m.width);
            if (model[m.var] != bits) {
                model[m.var] = bits;
                changed = true;
            }
        }
        if (!changed) break;
    }
    return ctx_.eval_concrete(full, model) != 0;
}

MirProofStatus Prover::decide(BVNodeId bad, uint32_t sat_conflicts, MirHazard& h, const Occ& occ) {
    const BVNodeId full = land(domain_for(bad), bad);
    if (ctx_.nodes()[full].op == BVOp::Const && ctx_.nodes()[full].imm == 0) return MirProofStatus::Proven;

    auto report = [&](std::vector<uint64_t> model) {
        if (!validate(model, full)) return false;
        std::vector<BVNodeId> stack{full};
        std::vector<uint8_t> seen(ctx_.nodes().size(), 0);
        while (!stack.empty()) {
            BVNodeId u = stack.back();
            stack.pop_back();
            if (u >= ctx_.nodes().size() || seen[u]) continue;
            seen[u] = 1;
            const BVNode& n = ctx_.nodes()[u];
            if (n.op == BVOp::Var) {
                const uint32_t vi = static_cast<uint32_t>(n.imm);
                MirInputValue iv;
                auto it = refs_.find(vi);
                if (it != refs_.end()) {
                    iv.ref = it->second;
                } else {
                    // The executor's own (thread coordinates): its name.
                    iv.ref.label = ctx_.vars()[vi].name;
                    iv.ref.is_float = ctx_.vars()[vi].is_float;
                    iv.ref.kind = MirInputRef::Kind::Call;
                }
                const uint32_t w = ctx_.vars()[vi].width;
                iv.value = iv.ref.is_float ? fval(model[vi], w)
                                           : static_cast<double>(sign_extend_bits(model[vi], w));
                h.counterexample.push_back(std::move(iv));
                continue;
            }
            if (n.op == BVOp::Const) continue;
            stack.push_back(n.a);
            stack.push_back(n.b);
            stack.push_back(n.c);
        }
        std::sort(h.counterexample.begin(), h.counterexample.end(),
                  [](const MirInputValue& a, const MirInputValue& b) { return a.ref.label < b.ref.label; });
        for (BVNodeId o : occ.ops) {
            const uint32_t w = ctx_.width(o);
            const uint64_t bits = ctx_.eval_concrete(o, model);
            h.operands.push_back(occ.kind == CheckKind::IntDiv ? static_cast<double>(sign_extend_bits(bits, w))
                                                               : fval(bits, w));
        }
        if (occ.res != 0 && occ.kind != CheckKind::IntDiv && occ.kind != CheckKind::FpToInt) {
            h.result = fval(ctx_.eval_concrete(occ.res, model), ctx_.width(occ.res));
        }
        return true;
    };

    FloatIcpOptions io;
    io.max_boxes = quick_ ? std::min<uint32_t>(opts_.max_boxes, 32) : opts_.max_boxes;
    io.timeout_ms = quick_ ? std::min<uint64_t>(opts_.query_timeout_ms, 10) : opts_.query_timeout_ms;
    io.int_var_bounds = int_bounds_;
    // ICP never splits integers: an assignment of them that meets the
    // conjuncts holding no float (`p.x < width && i < BINS`), from a solver of
    // those alone, is the one it samples with.
    {
        BVNodeId ints = tru();
        bool any = false;
        std::vector<BVNodeId> stk{full};
        while (!stk.empty()) {
            const BVNodeId u = stk.back();
            stk.pop_back();
            const BVNode& n = ctx_.nodes()[u];
            if (n.op == BVOp::And && n.width == 1) {
                stk.push_back(n.a);
                stk.push_back(n.b);
                continue;
            }
            bool has_float = false, has_var = false;
            std::vector<BVNodeId> s2{u};
            std::set<BVNodeId> seen;
            while (!s2.empty() && !has_float) {
                const BVNodeId v = s2.back();
                s2.pop_back();
                if (v >= ctx_.nodes().size() || !seen.insert(v).second) continue;
                const BVNode& m = ctx_.nodes()[v];
                if (m.op == BVOp::Var) {
                    has_var = true;
                    has_float = ctx_.vars()[static_cast<uint32_t>(m.imm)].is_float;
                    continue;
                }
                if (m.op == BVOp::Const) continue;
                s2.push_back(m.a);
                s2.push_back(m.b);
                s2.push_back(m.c);
            }
            if (!has_float && has_var) {
                ints = land(ints, u);
                any = true;
            }
        }
        if (any) {
            const SolveOutcome s = solve_nonzero(ctx_, ints, std::min<uint32_t>(sat_conflicts, 2000));
            if (s.status == SolveOutcome::Sat) {
                for (uint32_t vi = 0; vi < ctx_.vars().size() && vi < s.model.size(); ++vi) {
                    if (!ctx_.vars()[vi].is_float) io.int_seed[vi] = s.model[vi];
                }
            }
        }
    }
    io.default_lo = -3.4e38;
    io.default_hi = 3.4e38;
    using clk = std::chrono::steady_clock;
    const auto c0 = clk::now();
    SolveOutcome r = solve_fp_icp(ctx_, full, io);
    const auto c1 = clk::now();
    prof_icp_ += std::chrono::duration<double, std::milli>(c1 - c0).count();
    ++prof_queries_;
    if (r.status == SolveOutcome::Unsat) return MirProofStatus::Proven;
    if (r.status == SolveOutcome::Sat && report(r.model)) return MirProofStatus::Counterexample;
    r = solve_nonzero(ctx_, full, sat_conflicts);
    prof_nz_ += std::chrono::duration<double, std::milli>(clk::now() - c1).count();
    if (r.status == SolveOutcome::Unsat) return MirProofStatus::Proven;
    if (r.status == SolveOutcome::Sat && report(r.model)) return MirProofStatus::Counterexample;
    h.detail = "undecided within the budget";
    return MirProofStatus::Unknown;
}

void Prover::record(MirHazardKind kind, const Occ& o, MirProofStatus st, MirHazard h) {
    // One site per (instruction, lane, kind): the worst status over its visits.
    auto rank = [](MirProofStatus s) { return s == MirProofStatus::Counterexample ? 2 : s == MirProofStatus::Unknown ? 1 : 0; };
    for (auto& s : res_.sites) {
        if (s.inst == o.inst && s.lane == o.lane && s.kind == kind) {
            if (rank(st) > rank(s.status)) {
                h.kind = kind;
                h.status = st;
                h.inst = o.inst;
                h.loc = o.inst->loc();
                h.op = o.op;
                h.lane = o.lane;
                s = std::move(h);
            }
            return;
        }
    }
    h.kind = kind;
    h.status = st;
    h.inst = o.inst;
    h.loc = o.inst->loc();
    h.op = o.op;
    h.lane = o.lane;
    res_.sites.push_back(std::move(h));
}

void Prover::check(const Occ& o, const std::vector<FpRange>& global, const std::unordered_map<BVNodeId, size_t>& gi) {
    auto globally = [&](BVNodeId n) -> const FpRange* {
        auto it = gi.find(n);
        return it == gi.end() ? nullptr : &global[it->second];
    };
    auto finite_range = [](const FpRange* r) {
        return r && (!r->reachable || (!r->may_be_nan && std::isfinite(r->lo) && std::isfinite(r->hi)));
    };
    auto run = [&](MirHazardKind kind, BVNodeId bad, uint32_t conflicts) {
        if (only_kind_ && kind != *only_kind_) return;
        // A site another visit already has a counterexample for is settled.
        for (const auto& s : res_.sites) {
            if (s.inst == o.inst && s.lane == o.lane && s.kind == kind && s.status == MirProofStatus::Counterexample) return;
        }
        MirHazard h;
        if (opts_.total_timeout_ms > 0 &&
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0_).count() >=
                static_cast<int64_t>(opts_.total_timeout_ms)) {
            h.detail = "not tried: the function's time budget was spent";
            record(kind, o, MirProofStatus::Unknown, std::move(h));
            return;
        }
        MirProofStatus st = decide(bad, conflicts, h, o);
        if (st == MirProofStatus::Counterexample && kind == MirHazardKind::InvalidOperation &&
            !math_base_name(o.op).empty()) {
            h.detail = "GLSL leaves " + o.op + " undefined here (taken as NaN)";
        }
        record(kind, o, st, std::move(h));
    };
    BVNodeId pre = o.cond;
    // A value only one arm of a select takes is discarded where the other is
    // chosen: the site matters where its arm is. Both visited once, so the
    // condition is this visit's.
    if (o.kind != CheckKind::IntDiv) {
        if (auto g = select_guard(o.inst)) {
            auto vs = visits_.find({o.inst, o.lane});
            auto sv = sel_visits_.find(g->first);
            auto sc = sel_cond_.find(g->first);
            if (vs != visits_.end() && vs->second == 1 && sv != sel_visits_.end() && sv->second == 1 &&
                sc != sel_cond_.end()) {
                const BVNodeId c = sc->second;
                const uint32_t cw = ctx_.width(c);
                const BVNodeId nz = ctx_.make_binary(BVOp::Ne, c, ctx_.make_const(0, cw), 1);
                pre = land(pre, g->second ? nz : lnot(nz));
            }
        }
    }
    if (o.kind != CheckKind::IntDiv) {
        for (BVNodeId op : o.ops) {
            if (ctx_.width(op) == 32 || ctx_.width(op) == 64) pre = land(pre, finite(op));
        }
    }

    switch (o.kind) {
        case CheckKind::Arith: {
            if (finite_range(globally(o.res))) {
                record(MirHazardKind::InvalidOperation, o, MirProofStatus::Proven, {});
                record(MirHazardKind::Overflow, o, MirProofStatus::Proven, {});
                return;
            }
            run(MirHazardKind::InvalidOperation, land(pre, is_nan(o.res)), 0);
            run(MirHazardKind::Overflow, land(pre, is_inf(o.res)), 0);
            break;
        }
        case CheckKind::Div: {
            const BVNodeId b = o.ops[1];
            const FpRange* br = globally(b);
            const bool b_nonzero = br && (!br->reachable || (!br->may_be_nan && (br->lo > 0.0 || br->hi < 0.0)));
            if (b_nonzero) record(MirHazardKind::DivisionByZero, o, MirProofStatus::Proven, {});
            else run(MirHazardKind::DivisionByZero, land(pre, ctx_.make_binary(BVOp::FEq, b, fconst(0.0, o.width), 1)), 0);
            if (finite_range(globally(o.res))) {
                record(MirHazardKind::Overflow, o, MirProofStatus::Proven, {});
            } else {
                BVNodeId nz = lnot(ctx_.make_binary(BVOp::FEq, b, fconst(0.0, o.width), 1));
                run(MirHazardKind::Overflow, land(land(pre, nz), is_inf(o.res)), 0);
            }
            break;
        }
        case CheckKind::FpToInt: {
            const BVNodeId a = o.ops[0];
            const double lo = o.int_width == 33 ? 0.0 : -std::ldexp(1.0, static_cast<int>(o.int_width) - 1);
            const double hi = o.int_width == 33 ? std::ldexp(1.0, 32) : std::ldexp(1.0, static_cast<int>(o.int_width) - 1);
            const FpRange* ar = globally(a);
            if (ar && (!ar->reachable || (!ar->may_be_nan && ar->lo >= lo && ar->hi < hi))) {
                record(MirHazardKind::FloatToIntRange, o, MirProofStatus::Proven, {});
                return;
            }
            BVNodeId in_range = land(ctx_.make_binary(BVOp::FGe, a, fconst(lo, o.width), 1),
                                     ctx_.make_binary(BVOp::FLt, a, fconst(hi, o.width), 1));
            run(MirHazardKind::FloatToIntRange, land(pre, lnot(in_range)), 0);
            break;
        }
        case CheckKind::IntDiv: {
            const BVNodeId a = o.ops[0], b = o.ops[1];
            const uint32_t w = o.width;
            BVNodeId bad = ctx_.make_binary(BVOp::Eq, b, ctx_.make_const(0, w), 1);
            if (o.is_signed) {
                const uint64_t smin = w >= 64 ? 0x8000000000000000ULL : (1ULL << (w - 1));
                bad = ctx_.make_binary(
                    BVOp::Or, bad,
                    land(ctx_.make_binary(BVOp::Eq, a, ctx_.make_const(smin, w), 1),
                         ctx_.make_binary(BVOp::Eq, b, ctx_.make_const(width_mask(w), w), 1)), 1);
            }
            run(MirHazardKind::IntDivisionByZero, land(o.cond, bad), 2000);
            break;
        }
    }
}

MirValueProofResult Prover::run() {
    if (!fn_.entry_block()) {
        res_.supported = false;
        res_.diagnostic = "function has no body";
        return res_;
    }
    // Integers bitcast to floats: read through memory they are floats.
    for (const BasicBlock* bb : fn_.blocks()) {
        for (const Instruction* inst = bb->head(); inst; inst = inst->next()) {
            if ((inst->opcode() == Opcode::bitcast_i32_f32 || inst->opcode() == Opcode::bitcast_i64_f64) &&
                inst->operand(0)) {
                float_bits_.insert(inst->operand(0));
            }
            for (const Value* op : inst->operands()) {
                if (op) users_[op].push_back(inst);
            }
            auto add_args = [&](const BranchTarget& t) {
                for (const Value* a : t.args) {
                    if (a) users_[a].push_back(inst);
                }
            };
            if (inst->opcode() == Opcode::br) add_args(inst->branch_target());
            if (inst->opcode() == Opcode::br_if) {
                add_args(inst->true_target());
                add_args(inst->false_target());
            }
            if (inst->opcode() == Opcode::switch_) {
                add_args(inst->default_target());
                for (const auto& sc : inst->switch_cases()) add_args(sc.target);
            }
            // The descriptors this function writes.
            if (inst->opcode() == Opcode::call || inst->opcode() == Opcode::patchable_call) {
                const std::string_view s = inst->symbol();
                if (s == "spirv_buffer_store" || s.rfind("spirv_buffer_atomic", 0) == 0 ||
                    s == "spirv_img_store") {
                    auto const_of = [&](size_t i) -> std::optional<int64_t> {
                        const Value* v = i < inst->operand_count() ? inst->operand(i) : nullptr;
                        const Instruction* d = v && v->is_instruction() ? v->defining_instruction() : nullptr;
                        if (!d || (d->opcode() != Opcode::iconst_i32 && d->opcode() != Opcode::iconst_i64)) {
                            return std::nullopt;
                        }
                        return d->imm_i64();
                    };
                    auto set = const_of(0), binding = const_of(1);
                    if (set && binding) written_bindings_.insert({*set, *binding});
                    else written_unknown_ = true;
                }
            }
        }
    }

    std::vector<BVNodeId> param_vars(fn_.param_count(), 0);
    SymExecRegionConfig cfg;
    cfg.param_vec_vars.resize(fn_.param_count());
    for (uint32_t i = 0; i < fn_.param_count(); ++i) {
        const Type t = fn_.param_type(i);
        MirInputRef r;
        r.kind = MirInputRef::Kind::Param;
        r.param = i;
        r.label = "%" + std::to_string(i);
        if (t.is_vector()) {
            const Type et = t.element_type();
            for (uint32_t l = 0; l < t.vector_lanes(); ++l) {
                MirInputRef rl = r;
                rl.lane = l;
                rl.label += "[" + std::to_string(l) + "]";
                const MirInputDomain d = lane_domain(i, l, et);
                cfg.param_vec_vars[i].push_back(et.is_float() ? new_float(rl, d, type_bv_width(et))
                                                              : new_int(rl, d, type_bv_width(et)));
            }
        } else if (t.is_float()) {
            param_vars[i] = new_float(r, lane_domain(i, 0, t), type_bv_width(t));
        } else if (t.is_pointer_or_gcref()) {
            BVNodeId v = ctx_.make_var(r.label, 64, false);
            refs_[static_cast<uint32_t>(ctx_.nodes()[v].imm)] = r;
            param_vars[i] = v;
        } else if (t.is_integer()) {
            param_vars[i] = new_int(r, lane_domain(i, 0, t), type_bv_width(t));
        } else {
            res_.supported = false;
            res_.diagnostic = "unsupported parameter type";
            return res_;
        }
    }
    cfg.prune_dead_values = true;
    cfg.on_instruction = [this](SymInstEvent& ev) {
        const auto c0 = std::chrono::steady_clock::now();
        observe(ev);
        prof_hooks_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
    };
    cfg.model_call = [this](const Instruction* call, const std::vector<BVNodeId>& args, BVNodeId cond,
                            BVNodeId& scalar, std::vector<BVNodeId>& lanes) {
        const auto c0 = std::chrono::steady_clock::now();
        const bool r = model_call(call, args, cond, scalar, lanes);
        prof_hooks_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
        return r;
    };

    EquivOptions eo;
    eo.loop_unroll_bound = opts_.loop_unroll_bound;
    const bool trace = !env_value("BRASS_PROVE_TRACE").empty();
    auto stamp = [&](const char* what) {
        if (trace) {
            std::fprintf(stderr, "[prove] %s: %lld ms (%zu checks, %zu outputs; %u queries: icp %.0f ms, cdcl %.0f ms; hooks %.0f ms; %zu nodes)\n",
                         what,
                         static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - t0_).count()),
                         occs_.size(), outs_.size(), prof_queries_, prof_icp_, prof_nz_, prof_hooks_, ctx_.nodes().size());
        }
    };
    SymExecOutput sx = symbolically_execute_mir_region(ctx_, fn_, param_vars, mem_, eo, cfg);
    stamp("symbolically executed");
    if (!sx.supported || sx.has_type_error) {
        res_.supported = false;
        res_.diagnostic = sx.error_msg.empty() ? "symbolic execution failed" : sx.error_msg;
        return res_;
    }
    res_.loops_truncated = sx.hit_truncation;
    res_.unmodelled_calls.assign(unmodelled_.begin(), unmodelled_.end());
    std::sort(res_.unmodelled_calls.begin(), res_.unmodelled_calls.end());

    // One pass over every value a check needs, under every input's domain:
    // most sites are settled here, path-insensitively.
    std::vector<BVNodeId> wanted;
    std::unordered_map<BVNodeId, size_t> gi;
    auto want = [&](BVNodeId n) {
        if (n == 0 || n >= ctx_.nodes().size() || gi.count(n)) return;
        const uint32_t w = ctx_.width(n);
        if (w != 32 && w != 64) return;
        gi[n] = wanted.size();
        wanted.push_back(n);
    };
    for (const auto& o : occs_) {
        if (o.kind == CheckKind::IntDiv) continue;
        want(o.res);
        for (BVNodeId op : o.ops) want(op);
    }
    BVNodeId all_domains = tru();
    for (const auto& [vi, term] : domain_) all_domains = land(all_domains, term);
    FloatIcpOptions gopts;
    gopts.max_boxes = 1;
    gopts.int_var_bounds = int_bounds_;
    stamp("executed");
    std::vector<FpRange> global = wanted.empty() ? std::vector<FpRange>{}
                                                 : enclose_fp(ctx_, wanted, all_domains, gopts);
    stamp("global pass");
    // Every site cheaply first, then what is still unknown with the full
    // per-query budget while the function's lasts.
    quick_ = true;
    for (const auto& o : occs_) check(o, global, gi);
    quick_ = false;
    {
        std::vector<std::pair<const Occ*, MirHazardKind>> again;
        for (const auto& o : occs_) {
            for (const auto& s : res_.sites) {
                if (s.inst == o.inst && s.lane == o.lane && s.status == MirProofStatus::Unknown) again.push_back({&o, s.kind});
            }
        }
        // Their sites are decided afresh (record keeps the worst status).
        res_.sites.erase(std::remove_if(res_.sites.begin(), res_.sites.end(),
                                        [](const MirHazard& s) { return s.status == MirProofStatus::Unknown; }),
                         res_.sites.end());
        for (const auto& [o, kind] : again) {
            only_kind_ = kind;
            check(*o, global, gi);
        }
        only_kind_.reset();
    }
    stamp("checks");
    for (const auto& s : res_.sites) {
        if (s.status == MirProofStatus::Proven) ++res_.proven;
        else if (s.status == MirProofStatus::Counterexample) ++res_.counterexamples;
        else ++res_.unknown;
    }

    if (opts_.ranges) {
        FloatIcpOptions ro;
        ro.max_boxes = opts_.max_boxes;
        ro.timeout_ms = opts_.query_timeout_ms;
        ro.int_var_bounds = int_bounds_;
        // Past the time budget, each range is one contraction, not a search.
        for (const auto& out : outs_) {
            if (opts_.total_timeout_ms > 0 && ro.max_boxes > 1 &&
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0_).count() >=
                    static_cast<int64_t>(opts_.total_timeout_ms)) {
                ro.max_boxes = 1;
            }
            const BVNodeId cond = land(domain_for(land(out.cond, finite(out.val))), out.cond);
            FpRange fr = enclose_fp(ctx_, out.val, cond, ro);
            if (!fr.reachable) continue;
            MirValueRange* slot = nullptr;
            for (auto& r : res_.outputs) {
                if (r.inst == out.inst && r.lane == out.lane) slot = &r;
            }
            if (!slot) {
                MirValueRange r;
                r.inst = out.inst;
                r.loc = out.inst->loc();
                r.param = out.param;
                r.offset = out.offset;
                r.offset_known = out.offset_known;
                r.lane = out.lane;
                r.lo = fr.lo;
                r.hi = fr.hi;
                r.may_be_nan = fr.may_be_nan;
                res_.outputs.push_back(r);
            } else {
                slot->lo = std::min(slot->lo, fr.lo);
                slot->hi = std::max(slot->hi, fr.hi);
                slot->may_be_nan = slot->may_be_nan || fr.may_be_nan;
            }
        }
    }
    return res_;
}

} // namespace

MirValueProofResult prove_mir_values(const Function& fn, const MirValueProverOptions& opts) {
    Prover p(fn, opts);
    return p.run();
}

} // namespace brass::verify
