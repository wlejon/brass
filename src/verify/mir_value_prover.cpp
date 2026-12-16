#include "mir_value_prover_internal.hpp"

#include <brass/core/env.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <optional>
#include <set>
#include <unordered_map>
#include <vector>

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

namespace mir_vp_detail {

BVNodeId MirValueProver::domain_for(BVNodeId root) {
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

bool MirValueProver::validate(std::vector<uint64_t>& model, BVNodeId full) {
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

MirProofStatus MirValueProver::decide(BVNodeId bad, uint32_t sat_conflicts, MirHazard& h, const Occ& occ) {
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

void MirValueProver::record(MirHazardKind kind, const Occ& o, MirProofStatus st, MirHazard h) {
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

void MirValueProver::check(const Occ& o, const std::vector<FpRange>& global, const std::unordered_map<BVNodeId, size_t>& gi) {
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

MirValueProofResult MirValueProver::run() {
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

} // namespace mir_vp_detail

MirValueProofResult prove_mir_values(const Function& fn, const MirValueProverOptions& opts) {
    mir_vp_detail::MirValueProver p(fn, opts);
    return p.run();
}

} // namespace brass::verify
