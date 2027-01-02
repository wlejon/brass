// Legality of running a loop's iterations in parallel.
//
// The accepted shape is exactly what the outliner in
// loop_parallel_transform.cpp reproduces faithfully:
//   - one entry, from a preheader ending in `br header(...)`, one latch
//     ending in `br header(...)`, and one exit, the header's false edge;
//   - the header tests `iv slt|ult limit` with `limit` fixed before the loop,
//     and the latch advances `iv` by a positive constant that cannot wrap;
//   - every other header parameter is passed back unchanged, or is the one
//     integer (or opted-in floating-point) sum/product reduction;
//   - the header computes nothing that is used after the loop, and nothing
//     in the loop has an effect other than plain loads and stores (no calls,
//     no traps, no allocation);
//   - no two iterations can touch the same bytes where one of them writes.

#include "loop_affine.hpp"
#include "loop_parallel_memory.hpp"
#include <brass/mir/loop_parallel.hpp>
#include <brass/mir/alias_analysis.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/opcodes.hpp>
#include <cstdlib>
#include <limits>
#include <unordered_set>

namespace brass {

namespace {

bool captured_type_ok(Type t) noexcept {
    return !t.is_vector() && !t.is_void() && t.size_in_bytes() <= 8;
}

// Visits every value the loop reads during an iteration: every use slot in
// the loop except the arguments of the header's exit edge, which are read
// only on leaving it.
void for_each_iteration_use(const LoopInfo& loop, const std::function<void(Instruction&, Value*&)>& f) {
    Instruction* hdr_term = loop.header()->terminator();
    for (BasicBlock* bb : loop.blocks()) {
        for (Instruction* inst : *bb) {
            if (inst == hdr_term) {
                for (Value*& v : inst->operands()) f(*inst, v);
                for (Value*& v : inst->true_target().args) f(*inst, v);
                continue;
            }
            for_each_use_slot(*inst, [&](Value*& u) { f(*inst, u); });
        }
    }
}

size_t uses_in_loop(const LoopInfo& loop, const Value* v) {
    size_t n = 0;
    for_each_iteration_use(loop, [&](Instruction&, Value*& u) { n += (u == v); });
    return n;
}

bool in_sub_loop(const LoopInfo& loop, const BasicBlock* bb) {
    for (const auto& sub : loop.sub_loops()) {
        if (sub && sub->contains(bb)) return true;
    }
    return false;
}

// Match a single reduction step updating `param` inside `cur` (outside
// `cur.header()` and sub-loops). Recognizes:
//   - direct associative ops (`add`, `mul`, `and_`, `or_`, `xor_`, `fmin_f64`, `fmax_f64`),
//   - integer min/max (`select(slt|sle|sgt|sge(a, b), ...)`),
//   - conditional update (`select(cond, op(param, d), param)`),
//   - 2-pred merge block param `{param, op(param, d)}` (e.g. `if (c) acc += d`).
bool match_direct_reduction_step(const Function& fn, const LoopInfo& cur, Value* param, Value* next,
                                 bool is_fp, runtime::ReductionKind& out_kind, Instruction*& out_op) {
    auto is_assoc_binop = [is_fp](Opcode op, runtime::ReductionKind& k) -> bool {
        if (is_fp) {
            if (op == Opcode::add) { k = runtime::ReductionKind::SumF64; return true; }
            if (op == Opcode::mul) { k = runtime::ReductionKind::ProdF64; return true; }
            if (op == Opcode::fmin_f64) { k = runtime::ReductionKind::MinF64; return true; }
            if (op == Opcode::fmax_f64) { k = runtime::ReductionKind::MaxF64; return true; }
            return false;
        }
        switch (op) {
            case Opcode::add: k = runtime::ReductionKind::SumI64; return true;
            case Opcode::mul: k = runtime::ReductionKind::ProdI64; return true;
            case Opcode::and_: k = runtime::ReductionKind::BitAndI64; return true;
            case Opcode::or_: k = runtime::ReductionKind::BitOrI64; return true;
            case Opcode::xor_: k = runtime::ReductionKind::BitXorI64; return true;
            default: return false;
        }
    };
    auto in_cur_body = [&cur](const Instruction* i) {
        return i && i->parent() && cur.contains(i->parent()) &&
               i->parent() != cur.header() && !in_sub_loop(cur, i->parent());
    };

    // 1. Direct binary op: `next = op(param, delta)`
    Instruction* def = next->is_instruction() ? next->defining_instruction() : nullptr;
    if (in_cur_body(def)) {
        runtime::ReductionKind kind = runtime::ReductionKind::None;
        if (is_assoc_binop(def->opcode(), kind) && def->operand_count() == 2 &&
            (def->operand(0) == param) != (def->operand(1) == param) &&
            uses_in_loop(cur, param) == 1 && uses_in_loop(cur, next) == 1 &&
            !affine::used_outside(fn, cur, next)) {
            out_kind = kind;
            out_op = def;
            return true;
        }
        // 2. Select-based min/max or conditional associative update.
        if (def->opcode() == Opcode::select && def->operand_count() == 3 &&
            uses_in_loop(cur, next) == 1 && !affine::used_outside(fn, cur, next)) {
            Value* cond = def->operand(0);
            Value* tval = def->operand(1);
            Value* fval = def->operand(2);
            // 2a. Conditional update: `select(cond, op(param, d), param)` or swapped.
            if ((tval == param) != (fval == param)) {
                Value* other = (tval == param) ? fval : tval;
                Instruction* op_i = other && other->is_instruction() ? other->defining_instruction() : nullptr;
                if (in_cur_body(op_i) && is_assoc_binop(op_i->opcode(), kind) && op_i->operand_count() == 2 &&
                    (op_i->operand(0) == param) != (op_i->operand(1) == param) &&
                    uses_in_loop(cur, param) == 2 && uses_in_loop(cur, other) == 1 &&
                    !affine::used_outside(fn, cur, other)) {
                    out_kind = kind;
                    out_op = def;
                    return true;
                }
            }
            // 2b. Signed integer or strict IEEE-754 float min/max:
            // `select(cmp(x, param), x, param)`.
            // For floats, only accept the NaN- and tie-preserving-acc forms
            // (`select(cand < param, cand, param)` / `select(param > cand, cand, param)`
            // for min, and the symmetric `>` forms for max) so NaN in either
            // `cand` or `param` keeps `param` and matches sequential `<` / `>`.
            if ((tval == param) != (fval == param)) {
                Value* cand = (tval == param) ? fval : tval;
                const bool take_cand_on_true = (tval == cand);
                Instruction* cmp = cond && cond->is_instruction() ? cond->defining_instruction() : nullptr;
                const bool cmp_ok = cmp && cmp->operand_count() == 2 &&
                    (is_fp ? (take_cand_on_true && (cmp->opcode() == Opcode::slt || cmp->opcode() == Opcode::sgt))
                           : (cmp->opcode() == Opcode::slt || cmp->opcode() == Opcode::sle ||
                              cmp->opcode() == Opcode::sgt || cmp->opcode() == Opcode::sge));
                if (in_cur_body(cmp) && cmp_ok &&
                    uses_in_loop(cur, param) == 2 && uses_in_loop(cur, cond) == 1 &&
                    !affine::used_outside(fn, cur, cond)) {
                    Value* c0 = cmp->operand(0);
                    Value* c1 = cmp->operand(1);
                    if ((c0 == cand && c1 == param) || (c0 == param && c1 == cand)) {
                        // True means cand < param (or <=) when cand_lt is true.
                        bool cmp_lt = (cmp->opcode() == Opcode::slt || cmp->opcode() == Opcode::sle);
                        bool cand_lt = (c0 == cand) ? cmp_lt : !cmp_lt;
                        // Taking `cand` when `cand < param` (or keeping `param` when `cand > param`) is Min.
                        const bool is_min = (take_cand_on_true == cand_lt);
                        if (is_fp) {
                            out_kind = is_min ? runtime::ReductionKind::MinF64 : runtime::ReductionKind::MaxF64;
                        } else {
                            out_kind = is_min ? runtime::ReductionKind::MinI64 : runtime::ReductionKind::MaxI64;
                        }
                        out_op = def;
                        return true;
                    }
                }
            }
        }
    }

    // 3. 2-predecessor conditional merge block param `{param, op(param, delta)}`.
    if (next->is_block_param() && next->defining_block()) {
        BasicBlock* join = next->defining_block();
        if (cur.contains(join) && join != cur.header() && !in_sub_loop(cur, join) &&
            join->predecessors().size() == 2 && uses_in_loop(cur, next) == 1 &&
            !affine::used_outside(fn, cur, next)) {
            const size_t pidx = next->param_index();
            Value* in_vals[2] = {nullptr, nullptr};
            int n_edges = 0;
            for (BasicBlock* pred : join->predecessors()) {
                if (!pred || !cur.contains(pred) || in_sub_loop(cur, pred) || !pred->terminator()) return false;
                for_each_edge(*pred->terminator(), [&](const BranchTarget& bt) {
                    if (bt.block != join) return;
                    if (n_edges < 2 && pidx < bt.args.size()) in_vals[n_edges] = bt.args[pidx];
                    ++n_edges;
                });
            }
            if (n_edges == 2 && in_vals[0] && in_vals[1] && (in_vals[0] == param) != (in_vals[1] == param)) {
                Value* upd = (in_vals[0] == param) ? in_vals[1] : in_vals[0];
                Instruction* op_i = upd->is_instruction() ? upd->defining_instruction() : nullptr;
                runtime::ReductionKind kind = runtime::ReductionKind::None;
                if (in_cur_body(op_i) && is_assoc_binop(op_i->opcode(), kind) && op_i->operand_count() == 2 &&
                    (op_i->operand(0) == param) != (op_i->operand(1) == param) &&
                    uses_in_loop(cur, param) == 2 && uses_in_loop(cur, upd) == 1 &&
                    !affine::used_outside(fn, cur, upd)) {
                    out_kind = kind;
                    out_op = op_i;
                    return true;
                }
            }
        }
    }
    return false;
}

// Recursively match a loop-carried reduction carried through nested
// single-entry/single-latch sub-loops.
bool match_nested_reduction(const Function& fn, const LoopInfo& outer, const LoopInfo& cur,
                            Value* param, Value* next, bool is_fp,
                            runtime::ReductionKind& out_kind, Instruction*& out_op, int depth = 0) {
    if (depth > 3 || !param || !next) return false;
    if (match_direct_reduction_step(fn, cur, param, next, is_fp, out_kind, out_op)) return true;
    // Recursive case: `param` enters a single direct sub-loop `sub` as header
    // param `next`, and `next` is returned to `cur`'s latch.
    if (!next->is_block_param() || !next->defining_block()) return false;
    BasicBlock* sub_hdr = next->defining_block();
    const LoopInfo* sub = nullptr;
    for (const auto& s : cur.sub_loops()) {
        if (s && s->header() == sub_hdr) { sub = s.get(); break; }
    }
    if (!sub || sub->latches().size() != 1) return false;
    BasicBlock* sub_latch = sub->latches()[0];
    Instruction* sub_lt = sub_latch ? sub_latch->terminator() : nullptr;
    if (!sub_lt || sub_lt->opcode() != Opcode::br || sub_lt->branch_target().block != sub_hdr ||
        sub_lt->branch_target().args.size() != sub_hdr->param_count()) {
        return false;
    }
    BasicBlock* sub_ph = nullptr;
    for (BasicBlock* pred : sub_hdr->predecessors()) {
        if (!pred || sub->contains(pred)) continue;
        if (sub_ph && sub_ph != pred) return false;
        sub_ph = pred;
    }
    Instruction* sub_pht = sub_ph ? sub_ph->terminator() : nullptr;
    if (!sub_pht || sub_pht->opcode() != Opcode::br || sub_pht->branch_target().block != sub_hdr ||
        sub_pht->branch_target().args.size() != sub_hdr->param_count()) {
        return false;
    }
    const size_t sub_idx = next->param_index();
    if (sub_pht->branch_target().args[sub_idx] != param) return false;
    if (uses_in_loop(cur, param) != 1) return false;
    const size_t uses_in_sub = uses_in_loop(*sub, next);
    const size_t uses_in_cur = uses_in_loop(cur, next);
    if (uses_in_cur != uses_in_sub + 1) return false;
    if (affine::used_outside(fn, outer, next)) return false;
    Value* sub_next = sub_lt->branch_target().args[sub_idx];
    return match_nested_reduction(fn, outer, *sub, next, sub_next, is_fp, out_kind, out_op, depth + 1);
}

// The largest limit (signed for slt/sle, unsigned for ult/ule, as a bit pattern
// of the iv's width) for which the step cannot wrap: for slt/ult the largest iv
// entering the body is limit - 1 (needs limit - 1 + step <= MAX); for sle/ule
// the largest iv is limit (needs limit + step <= MAX).
int64_t max_wrap_free_limit(Opcode cmp, Type iv_type, int64_t step) {
    const bool wide = iv_type == Type::i64();
    const bool is_signed = (cmp == Opcode::slt || cmp == Opcode::sle);
    const bool inclusive = (cmp == Opcode::sle || cmp == Opcode::ule);
    const int64_t margin = inclusive ? step : (step - 1);
    if (is_signed) {
        const int64_t max = wide ? std::numeric_limits<int64_t>::max() : std::numeric_limits<int32_t>::max();
        return max - margin;
    }
    const uint64_t umax = wide ? std::numeric_limits<uint64_t>::max() : std::numeric_limits<uint32_t>::max();
    const uint64_t lim = umax - static_cast<uint64_t>(margin);
    return wide ? static_cast<int64_t>(lim) : static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(lim)));
}

bool const_limit_wrap_free(Opcode cmp, Type iv_type, int64_t lim, int64_t step) {
    const int64_t max = max_wrap_free_limit(cmp, iv_type, step);
    const bool wide = iv_type == Type::i64();
    if (cmp == Opcode::slt || cmp == Opcode::sle) return (wide ? lim : static_cast<int32_t>(lim)) <= max;
    const uint64_t ul = wide ? static_cast<uint64_t>(lim) : static_cast<uint32_t>(lim);
    const uint64_t um = wide ? static_cast<uint64_t>(max) : static_cast<uint32_t>(max);
    return ul <= um;
}

bool header_param_used_after_loop(const Function& fn, const LoopInfo& loop) {
    for (Value* p : loop.header()->params()) {
        if (affine::used_outside(fn, loop, p)) return true;
    }
    return false;
}

bool const_trip_count(const ParallelLoopInfo& pli, uint64_t& out) {
    int64_t init = 0, lim = 0;
    if (!affine::is_int_constant(pli.init_iv, init) || !affine::is_int_constant(pli.limit_val, lim)) return false;
    const bool wide = pli.iv_type == Type::i64();
    const bool is_signed = (pli.cmp_opcode == Opcode::slt || pli.cmp_opcode == Opcode::sle);
    const bool inclusive = (pli.cmp_opcode == Opcode::sle || pli.cmp_opcode == Opcode::ule);
    uint64_t diff = 0;
    if (is_signed) {
        if (!wide) { init = static_cast<int32_t>(init); lim = static_cast<int32_t>(lim); }
        if (inclusive ? (init > lim) : (init >= lim)) { out = 0; return true; }
        diff = static_cast<uint64_t>(lim) - static_cast<uint64_t>(init);
    } else {
        const uint64_t ui = wide ? static_cast<uint64_t>(init) : static_cast<uint32_t>(init);
        const uint64_t ul = wide ? static_cast<uint64_t>(lim) : static_cast<uint32_t>(lim);
        if (inclusive ? (ui > ul) : (ui >= ul)) { out = 0; return true; }
        diff = ul - ui;
    }
    const uint64_t step = static_cast<uint64_t>(pli.step);
    out = inclusive ? (diff / step + 1) : (diff / step + (diff % step != 0 ? 1 : 0));
    return true;
}

bool is_scalar_numeric(Type t) noexcept {
    return t == Type::i32() || t == Type::i64() || t == Type::f32() || t == Type::f64();
}

bool is_pure_libm_name(std::string_view name) noexcept {
    static constexpr std::string_view kLibm[] = {
        "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
        "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
        "exp", "exp2", "expm1", "log", "log2", "log10", "log1p",
        "pow", "cbrt", "hypot", "fmod", "remainder",
        "sqrt", "fabs", "floor", "ceil", "trunc", "round",
        "sinf", "cosf", "tanf", "asinf", "acosf", "atanf", "atan2f",
        "sinhf", "coshf", "tanhf", "asinhf", "acoshf", "atanhf",
        "expf", "exp2f", "expm1f", "logf", "log2f", "log10f", "log1pf",
        "powf", "cbrtf", "hypotf", "fmodf", "remainderf",
        "sqrtf", "fabsf", "floorf", "ceilf", "truncf", "roundf",
        "brass_sin_f64", "brass_cos_f64"
    };
    for (std::string_view s : kLibm) {
        if (name == s) return true;
    }
    return false;
}

// Pure stateless scalar math calls (libm or SymbolRole::Pure with scalar numeric
// signature and no TLS access) are safe to run concurrently on worker threads.
bool is_parallel_safe_pure_call(const Module* mod, const Instruction& inst) noexcept {
    if (inst.opcode() != Opcode::call) return false;
    if (!is_scalar_numeric(inst.type())) return false;
    for (size_t i = 0; i < inst.operand_count(); ++i) {
        Value* op = inst.operand(i);
        if (!op || !is_scalar_numeric(op->type())) return false;
    }
    const std::string_view callee = inst.symbol();
    if (callee.empty() || callee.find("tls") != std::string_view::npos) return false;
    if (is_pure_libm_name(callee)) return true;
    return mod && mod->has_symbol_role(callee, SymbolRole::Pure);
}

// Every instruction the outlined kernel may contain.
bool body_instruction_ok(const Module* mod, const Instruction& inst) noexcept {
    if (affine::is_pure_nontrapping(inst)) return true;
    const Opcode op = inst.opcode();
    if (affine::is_plain_memory_access(op) || op == Opcode::br || op == Opcode::br_if || op == Opcode::switch_) {
        return true;
    }
    return is_parallel_safe_pure_call(mod, inst);
}

// A write-involving pair of accesses that different iterations can make to
// overlapping bytes.
bool may_conflict(const affine::Form& x, const affine::Form& y, const Value* iv, int64_t step,
                  const AliasAnalysis& aa) {
    int64_t period = 0;
    if (x.ok && y.ok && x.invariants == y.invariants && x.terms == y.terms && x.terms.size() == 1) {
        const auto& [key, coeff] = *x.terms.begin();
        // Consecutive iterations are `step` apart in the iv.
        if (key.first == iv && key.second == nullptr && affine::checked_mul(coeff, step, period) &&
            period != std::numeric_limits<int64_t>::min()) {
            period = std::llabs(period);
            // Iterations are at least one stride apart. With equal constant
            // parts two different iterations never meet when the stride
            // covers the access; otherwise the second access must sit in the
            // gap the first leaves within every stride period.
            if (x.constant == y.constant && x.size == y.size) return period < static_cast<int64_t>(x.size);
            int64_t delta = 0;
            if (!affine::checked_sub(y.constant, x.constant, delta)) return true;
            const int64_t r = ((delta % period) + period) % period;
            return !(r >= static_cast<int64_t>(x.size) && static_cast<int64_t>(y.size) <= period - r);
        }
    }
    return !affine::distinct_objects(aa, x.pointer, y.pointer);
}

} // namespace

bool analyze_parallel_loop(
    Function& fn,
    LoopInfo& loop,
    const DominatorTree& dom,
    ParallelLoopInfo& pli,
    const ParallelLoopOptions& options
) {
    (void)dom;
    pli = ParallelLoopInfo();
    pli.loop = &loop;
    pli.kind = LoopParallelKind::Sequential;
    auto reject = [&pli](const char* why) {
        pli.rejection_reason = why;
        return false;
    };

    BasicBlock* header = loop.header();
    if (!header || loop.latches().size() != 1) return reject("loop without single header/latch");
    if (fn.name().find("_par_k_") != std::string_view::npos ||
        fn.name().starts_with("__bronze_shared_") ||
        header->name().find("_par_seq") != std::string_view::npos) {
        return reject("already parallelized");
    }

    BasicBlock* latch = loop.latches()[0];
    Instruction* latch_term = latch ? latch->terminator() : nullptr;
    if (!latch_term || latch_term->opcode() != Opcode::br || latch_term->branch_target().block != header ||
        latch_term->branch_target().args.size() != header->param_count()) {
        return reject("invalid latch branch");
    }

    BasicBlock* preheader = nullptr;
    for (BasicBlock* pred : header->predecessors()) {
        if (!pred || loop.contains(pred)) continue;
        if (preheader && preheader != pred) return reject("loop with more than one entry");
        preheader = pred;
    }
    Instruction* ph_term = preheader ? preheader->terminator() : nullptr;
    if (!ph_term || ph_term->opcode() != Opcode::br || ph_term->branch_target().block != header ||
        ph_term->branch_target().args.size() != header->param_count()) {
        return reject("invalid preheader branch");
    }

    Instruction* hdr_term = header->terminator();
    if (!hdr_term || hdr_term->opcode() != Opcode::br_if) return reject("header terminator not br_if");
    BasicBlock* body = hdr_term->true_target().block;
    BasicBlock* exit = hdr_term->false_target().block;
    if (!body || !exit || !loop.contains(body) || loop.contains(exit)) {
        return reject("header must continue on true and exit on false");
    }
    for (BasicBlock* bb : loop.blocks()) {
        for (BasicBlock* succ : bb->successors()) {
            if (!loop.contains(succ) && !(bb == header && succ == exit)) return reject("multi-exit loop");
        }
    }

    Value* cond = hdr_term->operand(0);
    Instruction* cmp = cond && cond->is_instruction() ? cond->defining_instruction() : nullptr;
    if (!cmp || cmp->parent() != header ||
        (cmp->opcode() != Opcode::slt && cmp->opcode() != Opcode::sle &&
         cmp->opcode() != Opcode::ult && cmp->opcode() != Opcode::ule)) {
        return reject("unsupported loop condition comparison");
    }
    Value* iv = cmp->operand(0);
    Value* limit = cmp->operand(1);
    if (!iv || !iv->is_block_param() || iv->defining_block() != header) {
        return reject("could not identify countable induction variable");
    }
    int64_t ignored = 0;
    if (!affine::defined_outside(loop, limit) && !affine::is_int_constant(limit, ignored)) {
        return reject("loop limit is not fixed before the loop");
    }
    const size_t iv_idx = iv->param_index();
    if (iv->type() != Type::i32() && iv->type() != Type::i64()) return reject("unsupported induction variable type");

    Value* iv_next = latch_term->branch_target().args[iv_idx];
    Instruction* inc = iv_next && iv_next->is_instruction() ? iv_next->defining_instruction() : nullptr;
    int64_t step = 0;
    if (!inc || inc->opcode() != Opcode::add) return reject("could not identify countable induction variable");
    if (!((inc->operand(0) == iv && affine::is_int_constant(inc->operand(1), step)) ||
          (inc->operand(1) == iv && affine::is_int_constant(inc->operand(0), step))) || step <= 0 ||
        step > std::numeric_limits<int32_t>::max()) {
        return reject("could not identify countable induction variable");
    }
    int64_t const_limit = 0;
    const bool inclusive = (cmp->opcode() == Opcode::sle || cmp->opcode() == Opcode::ule);
    if (step != 1 || inclusive) {
        pli.wrap_free_limit_max = max_wrap_free_limit(cmp->opcode(), iv->type(), step);
        if (affine::is_int_constant(limit, const_limit)) {
            if (!const_limit_wrap_free(cmp->opcode(), iv->type(), const_limit, step)) {
                return reject("induction variable step wraps");
            }
        } else {
            // The loop keeps its sequential form for limits where the step
            // would wrap; after it, the header's values reach the code that
            // follows only through the exit edge.
            pli.needs_wrap_guard = true;
            if (header_param_used_after_loop(fn, loop)) return reject("induction variable step may wrap");
        }
    }

    pli.header = header;
    pli.preheader = preheader;
    pli.body = body;
    pli.latch = latch;
    pli.exit_bb = exit;
    pli.exit_on_false = true;
    pli.iv_param_index = iv_idx;
    pli.iv_param = iv;
    pli.iv_type = iv->type();
    pli.init_iv = ph_term->branch_target().args[iv_idx];
    pli.limit_val = limit;
    pli.step = step;
    pli.cmp_opcode = cmp->opcode();
    pli.has_const_trip_count = const_trip_count(pli, pli.const_trip_count);

    // Instructions: header work must be repeatable and stay inside the loop;
    // the body may only compute, call pure scalar math, and access memory.
    const Module* mod = fn.parent();
    pli.instruction_count = 0;
    for (BasicBlock* bb : loop.blocks()) {
        for (Instruction* inst : *bb) {
            const bool is_pure_call = (bb != header) && is_parallel_safe_pure_call(mod, *inst);
            pli.instruction_count += is_pure_call ? 40u : 1u;
            const bool ok = bb == header ? (inst == hdr_term || affine::is_pure_nontrapping(*inst))
                                         : body_instruction_ok(mod, *inst);
            if (!ok) {
                if (options.stats) options.stats->loops_rejected_uncontrolled_effects++;
                return reject("loop contains uncontrolled side effects or exceptions");
            }
            if (bb == header && inst->result() && affine::used_outside(fn, loop, inst->result())) {
                return reject("header value used after the loop");
            }
        }
    }

    // Any value passed on the exit edge to `exit_bb` must either be defined
    // outside the loop or be a header parameter (whose final value is known).
    // `affine::used_outside` only scans blocks outside `loop`, so a value
    // defined inside the loop that escapes via the header's own exit edge
    // arguments would violate SSA dominance on the parallel dispatch path.
    for (const Value* arg : hdr_term->false_target().args) {
        if (!arg) continue;
        if (!affine::defined_outside(loop, arg) &&
            !(arg->is_block_param() && arg->defining_block() == header)) {
            return reject("loop value escapes through exit edge argument");
        }
    }

    // Header parameters other than the induction variable.
    const bool allow_fp = options.allow_fp_reassociation || fn.allow_fp_reassociation() ||
                          (fn.parent() && fn.parent()->allow_fp_reassociation());
    for (size_t i = 0; i < header->param_count(); ++i) {
        if (i == iv_idx) continue;
        Value* param = header->param(i);
        Value* next = latch_term->branch_target().args[i];
        if (detail::is_unchanged_outer_param(loop, param, next)) {
            pli.invariant_param_indices.push_back(i);
            continue;
        }
        const Type t = param->type();
        const bool int_red = t == Type::i32() || t == Type::i64();
        const bool fp_red = t == Type::f64();
        Instruction* def = nullptr;
        runtime::ReductionKind rkind = runtime::ReductionKind::None;
        if (pli.reductions.size() >= runtime::kMaxMultiReductions || (!int_red && !fp_red) ||
            !match_nested_reduction(fn, loop, loop, param, next, fp_red, rkind, def)) {
            return reject("unsupported loop-carried value");
        }
        // Strict IEEE-754 select-based float min/max (`if (v < acc) acc = v`)
        // is bit-exact under static contiguous partitioning and ordered combine;
        // FP sum/product (and fmin_f64/fmax_f64) still require opt-in FP reassociation.
        const bool strict_fp_minmax =
            fp_red && def && def->opcode() == Opcode::select &&
            (rkind == runtime::ReductionKind::MinF64 || rkind == runtime::ReductionKind::MaxF64);
        if (fp_red && !allow_fp && !strict_fp_minmax) {
            return reject("FP reduction requires opt-in FP reassociation");
        }
        ParallelLoopInfo::ReductionInfo ri;
        ri.kind = rkind;
        ri.param_index = i;
        ri.param = param;
        ri.init_val = ph_term->branch_target().args[i];
        ri.op_inst = def;
        ri.next_val = next;
        ri.type = t;
        pli.reductions.push_back(ri);
        if (!pli.has_reduction) {
            pli.has_reduction = true;
            pli.reduction_kind = ri.kind;
            pli.reduction_param_index = ri.param_index;
            pli.reduction_param = ri.param;
            pli.reduction_init_val = ri.init_val;
            pli.reduction_op_inst = ri.op_inst;
            pli.reduction_next_val = ri.next_val;
            pli.reduction_type = ri.type;
        }
    }

    // Values the kernel must receive.
    std::unordered_set<Value*> seen;
    bool bad_capture = false;
    auto capture = [&](Value* v) {
        if (!v || !affine::defined_outside(loop, v) || affine::is_plain_constant(v)) return;
        if (!captured_type_ok(v->type())) bad_capture = true;
        if (seen.insert(v).second) pli.captured.push_back(v);
    };
    for_each_iteration_use(loop, [&](Instruction&, Value*& v) { capture(v); });
    // The kernel rebuilds the induction variable and the unchanged header
    // parameters from their preheader values.
    capture(pli.init_iv);
    for (size_t i : pli.invariant_param_indices) capture(ph_term->branch_target().args[i]);
    if (bad_capture) return reject("loop reads a value the kernel context cannot carry");

    // Memory: no two iterations may touch overlapping bytes where one writes.
    const std::vector<const Value*> ivs = {iv};
    const affine::InvariantFn invariant = [&loop](const Value* v) { return affine::defined_outside(loop, v); };
    std::vector<affine::Form> forms;
    for (BasicBlock* bb : loop.blocks()) {
        for (Instruction* inst : *bb) {
            if (affine::is_plain_memory_access(inst->opcode())) forms.push_back(affine::address_form(*inst, ivs, invariant));
        }
    }
    AliasAnalysis aa(fn);
    bool static_conflict = false;
    for (size_t a = 0; a < forms.size() && !static_conflict; ++a) {
        for (size_t b = a; b < forms.size(); ++b) {
            if (!forms[a].is_store && !forms[b].is_store) continue;
            if (may_conflict(forms[a], forms[b], iv, step, aa)) {
                static_conflict = true;
                break;
            }
        }
    }
    if (static_conflict) {
        if (!detail::analyze_structured_parallel_memory(fn, loop, aa, pli)) {
            if (options.stats) options.stats->loops_rejected_carried_dependence++;
            return reject("loop-carried memory dependence detected");
        }
    }

    if (pli.has_reduction) {
        pli.kind = LoopParallelKind::Reduction;
        if (options.stats) options.stats->reduction_loops_found++;
    } else {
        pli.kind = LoopParallelKind::DOALL;
        if (options.stats) options.stats->doall_loops_found++;
    }
    return true;
}

} // namespace brass
