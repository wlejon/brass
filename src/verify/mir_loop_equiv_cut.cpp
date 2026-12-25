#include "linear_form.hpp"
#include "mir_loop_equiv_internal.hpp"
#include <brass/mir/block.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/function.hpp>
#include <brass/mir/opcodes.hpp>

#include <algorithm>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// CUT-POINT SIMULATION: one loop against any number of loops that do its
// iterations in blocks, in lanes, or in another type, and hand over to each
// other: what the exact sums and the narrow lanes make (exact_sum.hpp,
// sum_vectorize.hpp).
//
// Every loop header of `after` is a cut point C. At each, the state of the
// one loop of `before` is a function R_C of C's state, and I_C holds. The
// checker shows, for every way control goes in `after` from the entry or a
// cut point S to the next cut point T, that `before` run for n iterations
// from R_S (n fixed per way, found from the counters) arrives at R_T with the
// same effects, that I_T holds there, and that where `after` returns `before`
// returns the same.
//
//  R_C needs no template. The last loop of `after` is `before`'s own loop,
//  with the same parameters, and there R is the identity. Any other loop is
//  left some time, and what it hands over on leaving, taken as a function of
//  the state at its header, is the state of `before` there: the accumulators
//  folded, emptied, unbiased or turned back into an f64, as the code itself
//  does it. A wrong fold gives a wrong R, and the step or the entry fails.
//
//  I_C is found by proposing facts (bounds on the counters by each other, by
//  the loop's limit, and by a constant block length; multiples of the lane
//  count; bounds on a sum by the iterations done) and dropping, until nothing
//  changes, those some way into C does not establish.
//
//  A way with n = 0 that goes back to a dominating cut point must move that
//  cut point's counter up, so `after` cannot go round without `before` doing
//  so too.
namespace brass::verify::detail {

namespace {

constexpr size_t kMaxHeaders = 6;
constexpr uint32_t kAddressConflicts = 400000;

using Vals = std::unordered_map<const Value*, BVNodeId>;

// A block's parameters, scalar or by lanes.
struct State {
    std::vector<BVNodeId> args;
    std::vector<std::vector<BVNodeId>> lanes;
};

struct Way {
    size_t from = 0, to = 0;  // cut points; `from` 0 is the entry
    BVNodeId cond = 0;
    State state;
};

using Fact = std::function<BVNodeId(const State&)>;

struct Cut {
    const BasicBlock* block = nullptr;
    size_t dom = 0;           // the nearest cut point dominating this one
    State sym;
    Vals vals;                // every value that may be live here
    SymVecMap vecs;
    BVNodeId given = 0;       // holds on every visit: how the dominator got here
    size_t iv = SIZE_MAX;
    BVNodeId limit = UINT32_MAX;  // the counter goes on while below it
    bool limit_signed = true;
    std::vector<Fact> facts;
    std::optional<State> image;   // R: the parameters of before's header
    SymExecOutput out;
};

struct Load { BVNodeId cond, addr, val; size_t writes; };  // writes: how many came before it
struct Write { BVNodeId cond, addr, val; uint32_t bytes; };

class CutChecker {
public:
    CutChecker(const Function& before, const Function& after, const BasicBlock* hb,
               std::vector<const BasicBlock*> ha, const EquivOptions& opts)
        : before_(before), after_(after), hb_(hb), ha_(std::move(ha)), opts_(opts), dom_(after) {}

    bool run(std::string& why);

private:
    bool start();
    bool execute(size_t c);
    bool find_images();
    bool find_counters();
    void propose(size_t c);
    void prune();
    BVNodeId known(size_t c);
    bool check_way(const Way& w, std::string& why);
    bool check_end(size_t c, std::string& why);
    SymExecOutput run_before(size_t c, uint32_t steps, BVNodeId domain);
    BVNodeId address(const SymInstEvent& ev);
    BVNodeId apart(BVNodeId a, uint64_t na, BVNodeId b, uint64_t nb);
    void note_write(const SymInstEvent& ev, std::vector<Write>& to);
    bool same_writes(size_t c, BVNodeId domain, LinearForm& lf);
    bool never_meet(BVNodeId domain, BVNodeId when, BVNodeId a, uint64_t na, BVNodeId b, uint64_t nb);
    BVNodeId relation(BVOp op, BVNodeId a, BVNodeId b) { return ctx_.make_binary(op, a, b, 1); }
    BVNodeId both(BVNodeId a, BVNodeId b) { return bv_and(ctx_, a, b); }
    BVNodeId negated(BVNodeId a) { return ctx_.make_unary(BVOp::Not, a, 1); }
    State symbols(const BasicBlock* bb, const std::string& tag);
    void bind(const BasicBlock* bb, const State& s, Vals& vals, SymVecMap& vecs) const;
    State substituted(const State& image, const State& from, const State& to);

    const Function& before_;
    const Function& after_;
    const BasicBlock* hb_;
    std::vector<const BasicBlock*> ha_;
    EquivOptions opts_;
    DominatorTree dom_;
    BVContext ctx_;
    std::vector<BVNodeId> params_;
    std::vector<std::vector<BVNodeId>> param_vecs_;
    std::vector<InitMemEnv> mems_;  // what memory holds at each cut point
    std::vector<Cut> cuts_;  // cuts_[0] is the entry
    std::vector<Way> ways_;
    std::vector<std::vector<Load>> loads_;
    std::vector<std::vector<Write>> stores_;
    std::vector<Write> before_stores_;  // of the last run_before
    MergedCapture before_entry_;
    SymExecOutput before_entry_out_;
    size_t before_iv_ = SIZE_MAX;
    bool writes_ = false;  // a call or an atomic: memory is modelled, not named
};

// Whether it touches memory otherwise than by plain loads and stores.
bool writes_memory(const Function& fn) {
    for (const BasicBlock* bb : fn.blocks()) {
        for (const Instruction* inst : *bb) {
            const Opcode op = inst->opcode();
            if (op == Opcode::store || op == Opcode::store_indexed || op == Opcode::vstore) continue;
            if (has_side_effects(op) && !is_terminator(op)) return true;
        }
    }
    return false;
}

State CutChecker::symbols(const BasicBlock* bb, const std::string& tag) {
    State s;
    s.args.assign(bb->param_count(), UINT32_MAX);
    s.lanes.resize(bb->param_count());
    for (size_t i = 0; i < bb->param_count(); ++i) {
        const Type t = bb->param(i)->type();
        const std::string name = tag + "_" + std::to_string(i);
        if (t.is_vector()) {
            for (uint32_t l = 0; l < t.vector_lanes(); ++l) {
                s.lanes[i].push_back(ctx_.make_var(name + "_l" + std::to_string(l), type_bv_width(t.element_type()),
                                                   t.element_type().is_float()));
            }
        } else {
            s.args[i] = ctx_.make_var(name, type_bv_width(t), t.is_float());
        }
    }
    return s;
}

void CutChecker::bind(const BasicBlock* bb, const State& s, Vals& vals, SymVecMap& vecs) const {
    for (size_t i = 0; i < bb->param_count(); ++i) {
        if (bb->param(i)->type().is_vector()) vecs[bb->param(i)] = s.lanes[i];
        else vals[bb->param(i)] = s.args[i];
    }
}

// Where a scalar load reads.
BVNodeId CutChecker::address(const SymInstEvent& ev) {
    BVNodeId addr = coerce_width(ctx_, ev.vals->at(ev.inst->operand(0)), 64);
    if (ev.inst->opcode() == Opcode::load_indexed || ev.inst->opcode() == Opcode::store_indexed) {
        const BVNodeId ix = coerce_width(ctx_, ev.vals->at(ev.inst->operand(1)), 64, true);
        addr = ctx_.make_binary(BVOp::Add, addr, ctx_.make_binary(BVOp::Mul, ix, ctx_.make_const(ev.inst->scale(), 64), 64), 64);
    }
    return make_byte_addr_offset(ctx_, addr, ev.inst->offset());
}

// Whether two stretches of memory have no byte in common.
BVNodeId CutChecker::apart(BVNodeId a, uint64_t na, BVNodeId b, uint64_t nb) {
    return bv_or(ctx_, relation(BVOp::Ule, make_byte_addr_offset(ctx_, a, static_cast<int64_t>(na)), b),
                 relation(BVOp::Ule, make_byte_addr_offset(ctx_, b, static_cast<int64_t>(nb)), a));
}

void CutChecker::note_write(const SymInstEvent& ev, std::vector<Write>& to) {
    const Opcode op = ev.inst->opcode();
    if (op == Opcode::vstore) {
        const std::vector<BVNodeId>& lanes = ev.vec_vals->at(ev.inst->operand(1));
        const uint32_t bytes = static_cast<uint32_t>(ev.inst->operand(1)->type().element_type().size_in_bytes());
        const BVNodeId base = coerce_width(ctx_, ev.vals->at(ev.inst->operand(0)), 64);
        for (size_t l = 0; l < lanes.size(); ++l) {
            to.push_back({ev.cond, make_byte_addr_offset(ctx_, base, ev.inst->offset() + static_cast<int64_t>(l * bytes)), lanes[l], bytes});
        }
    } else if (op == Opcode::store || op == Opcode::store_indexed) {
        const Value* v = ev.inst->operand(op == Opcode::store ? 1 : 2);
        const Type t = ev.inst->memory_type().is_void() ? v->type() : ev.inst->memory_type();
        const uint32_t bytes = static_cast<uint32_t>(t.size_in_bytes());
        to.push_back({ev.cond, address(ev), coerce_width(ctx_, ev.vals->at(v), bytes * 8), bytes});
    }
}

// Whether two accesses, where both happen, have no byte in common. Nothing
// but sums and compares of addresses, which the solver does settle, if after
// more conflicts than a wrong guess elsewhere is worth.
bool CutChecker::never_meet(BVNodeId domain, BVNodeId when, BVNodeId a, uint64_t na, BVNodeId b, uint64_t nb) {
    return is_unsat_decomposed(ctx_, domain, both(when, negated(apart(a, na, b, nb))),
                               std::max(opts_.max_sat_conflicts, kAddressConflicts));
}

// Whether what `after` read on a way was as at its start, and what it wrote
// is what `before` wrote: the same writes, in an order that differs only
// between writes with no byte in common.
bool CutChecker::same_writes(size_t c, BVNodeId domain, LinearForm& lf) {
    auto never = [&](BVNodeId cond) { return lf.holds(negated(cond)); };
    const std::vector<Write>& wrote = stores_[c];
    for (const Load& l : loads_[c]) {
        for (size_t i = 0; i < l.writes; ++i) {
            if (!never_meet(domain, both(l.cond, wrote[i].cond), l.addr, ctx_.width(l.val) / 8, wrote[i].addr, wrote[i].bytes)) return false;
        }
    }
    std::vector<const Write*> left;
    for (const Write& w : before_stores_) if (!never(w.cond)) left.push_back(&w);
    for (const Write& w : wrote) {
        if (never(w.cond)) continue;
        bool found = false;
        for (size_t i = 0; i < left.size() && !found; ++i) {
            const Write& o = *left[i];
            if (o.bytes != w.bytes || !lf.holds(relation(BVOp::Eq, o.cond, w.cond)) || !lf.equal(o.addr, w.addr) ||
                !lf.equal(o.val, w.val)) {
                continue;
            }
            for (size_t k = 0; k < i; ++k) {
                if (!never_meet(domain, both(o.cond, left[k]->cond), o.addr, o.bytes, left[k]->addr, left[k]->bytes)) return false;
            }
            left.erase(left.begin() + static_cast<std::ptrdiff_t>(i));
            found = true;
        }
        if (!found) return false;
    }
    return left.empty();
}

// Runs `after` from cut point c to the next ones.
bool CutChecker::execute(size_t c) {
    Cut& cut = cuts_[c];
    EquivOptions once = opts_;
    once.loop_unroll_bound = 0;
    SymExecRegionConfig cfg;
    cfg.start_block = c == 0 ? after_.entry_block() : cut.block;
    for (size_t i = 1; i < cuts_.size(); ++i) cfg.capture_blocks.insert(cuts_[i].block);
    cfg.param_vec_vars = param_vecs_;
    if (c != 0) {
        cfg.initial_vals = cut.vals;
        cfg.initial_vec_vals = cut.vecs;
    }
    // What each load of a loop reads becomes a name of its own, noted with
    // its address: memory is the same for both functions, so a load of
    // `before` shown to read the same address reads the same name.
    std::vector<Load>& seen = loads_[c];
    if (c != 0 && !writes_) {
        cfg.on_instruction = [&](SymInstEvent& ev) {
            const Opcode op = ev.inst->opcode();
            note_write(ev, stores_[c]);
            if (op == Opcode::vload) {
                std::vector<BVNodeId>& lanes = (*ev.vec_vals)[ev.inst->result()];
                const BVNodeId base = (*ev.vals)[ev.inst->operand(0)];
                const uint32_t bytes = static_cast<uint32_t>(ev.inst->type().element_type().size_in_bytes());
                for (size_t l = 0; l < lanes.size(); ++l) {
                    lanes[l] = ctx_.make_var("lane" + std::to_string(seen.size()), bytes * 8, ev.inst->type().element_type().is_float());
                    seen.push_back({ev.cond, make_byte_addr_offset(ctx_, base, ev.inst->offset() + static_cast<int64_t>(l * bytes)),
                                    lanes[l], stores_[c].size()});
                }
            } else if (op == Opcode::load || op == Opcode::load_indexed) {
                const uint32_t bytes = static_cast<uint32_t>(ev.inst->type().size_in_bytes());
                BVNodeId& v = (*ev.vals)[ev.inst->result()];
                const BVNodeId at = address(ev);
                v = ctx_.make_var("read" + std::to_string(seen.size()), bytes * 8, ev.inst->type().is_float());
                seen.push_back({ev.cond, at, v, stores_[c].size()});
            }
        };
    }
    cut.out = symbolically_execute_mir_region(ctx_, after_, params_, mems_[c], once, cfg);
    if (!cut.out.supported || cut.out.has_type_error || cut.out.hit_truncation) return false;
    for (size_t t = 1; t < cuts_.size(); ++t) {
        bool any = false;
        for (const SymCapturedEdge& e : cut.out.captured_edges) any |= e.target == cuts_[t].block;
        if (!any) continue;
        const MergedCapture m = merge_captured_edges_for_block(ctx_, cuts_[t].block, cut.out.captured_edges);
        Way w;
        w.from = c;
        w.to = t;
        w.cond = m.cond;
        w.state.args = m.args;
        w.state.lanes = m.vec_args;
        ways_.push_back(std::move(w));
    }
    return true;
}

bool CutChecker::start() {
    if (!init_fn_sym_params(ctx_, before_, params_, param_vecs_)) return false;
    mems_.resize(ha_.size() + 1);
    EquivOptions once = opts_;
    once.loop_unroll_bound = 0;
    SymExecRegionConfig cfg;
    cfg.start_block = before_.entry_block();
    cfg.capture_block = hb_;
    cfg.capture_on_first_visit = true;
    cfg.param_vec_vars = param_vecs_;
    before_entry_out_ = symbolically_execute_mir_region(ctx_, before_, params_, mems_[0], once, cfg);
    if (!before_entry_out_.supported || before_entry_out_.has_type_error) return false;
    before_entry_ = merge_captured_edges_for_block(ctx_, hb_, before_entry_out_.captured_edges);

    writes_ = writes_memory(before_) || writes_memory(after_);
    cuts_.resize(ha_.size() + 1);
    loads_.resize(cuts_.size());
    stores_.resize(cuts_.size());
    for (size_t i = 0; i < ha_.size(); ++i) cuts_[i + 1].block = ha_[i];
    for (size_t c = 1; c < cuts_.size(); ++c) {
        for (size_t d = 1; d < cuts_.size(); ++d) {
            if (d == c || !dom_.dominates(cuts_[d].block, cuts_[c].block)) continue;
            if (cuts_[c].dom == 0 || dom_.dominates(cuts_[cuts_[c].dom].block, cuts_[d].block)) cuts_[c].dom = d;
        }
    }
    cuts_[0].given = ctx_.make_const(1, 1);
    if (opts_.assume_user_pointers) {
        for (size_t i = 0; i < before_.entry_block()->param_count(); ++i) {
            if (before_.entry_block()->param(i)->type() != Type::ptr()) continue;
            cuts_[0].given = both(cuts_[0].given, relation(BVOp::Ule, params_[i], ctx_.make_const(uint64_t{1} << 47, 64)));
        }
    }
    if (!execute(0)) return false;
    // Dominators first: headers come in reverse postorder.
    for (size_t c = 1; c < cuts_.size(); ++c) {
        Cut& cut = cuts_[c];
        if (cut.dom >= c) return false;
        const Cut& d = cuts_[cut.dom];
        cut.vals = d.vals;
        cut.vecs = d.vecs;
        // Straight-line code between two cut points gives each value one
        // term, whichever way out it was seen on.
        for (const SymCapturedEdge& e : d.out.captured_edges) {
            for (const auto& [v, n] : e.vals) cut.vals.emplace(v, n);
            for (const auto& [v, n] : e.vec_vals) cut.vecs.emplace(v, n);
        }
        cut.sym = symbols(cut.block, "c" + std::to_string(c));
        bind(cut.block, cut.sym, cut.vals, cut.vecs);
        if (!execute(c)) return false;
    }
    for (size_t c = 1; c < cuts_.size(); ++c) {
        // How the dominator got here holds here only when there is no other
        // way in than from it (or round this loop).
        Cut& cut = cuts_[c];
        cut.given = cuts_[cut.dom].given;
        BVNodeId came = ctx_.make_const(0, 1);
        bool direct = true;
        for (const Way& w : ways_) {
            if (w.to != c) continue;
            if (w.from == cut.dom) came = w.cond;
            else if (!dom_.dominates(cut.block, w.from ? cuts_[w.from].block : after_.entry_block())) direct = false;
        }
        if (direct) cut.given = both(cut.given, came);
    }
    return true;
}

// The image with the cut point's own symbols replaced by other terms.
State CutChecker::substituted(const State& image, const State& from, const State& to) {
    std::unordered_map<BVNodeId, BVNodeId> memo;
    for (size_t i = 0; i < from.args.size(); ++i) {
        if (from.args[i] != UINT32_MAX) memo[from.args[i]] = to.args[i];
        for (size_t l = 0; l < from.lanes[i].size(); ++l) memo[from.lanes[i][l]] = to.lanes[i][l];
    }
    std::function<BVNodeId(BVNodeId)> go = [&](BVNodeId n) -> BVNodeId {
        if (auto it = memo.find(n); it != memo.end()) return it->second;
        const BVNode d = ctx_.nodes()[n];
        BVNodeId r = n;
        switch (d.op) {
            case BVOp::Const: case BVOp::Var: case BVOp::ArrayVar: case BVOp::UF: break;
            case BVOp::Extract: r = ctx_.make_extract(go(d.a), static_cast<uint32_t>(d.imm), d.extra); break;
            case BVOp::Concat: { const BVNodeId a = go(d.a); r = ctx_.make_concat(a, go(d.b)); break; }
            case BVOp::ZExt: r = ctx_.make_zext(go(d.a), d.extra); break;
            case BVOp::SExt: r = ctx_.make_sext(go(d.a), d.extra); break;
            case BVOp::Ite: { const BVNodeId a = go(d.a), b = go(d.b); r = ctx_.make_ite(a, b, go(d.c)); break; }
            case BVOp::Not: case BVOp::Neg: case BVOp::Clz: case BVOp::Ctz: case BVOp::Popcnt: case BVOp::FSqrt:
            case BVOp::FAbs: case BVOp::FNeg: case BVOp::FFloor: case BVOp::FCeil: case BVOp::FRound: case BVOp::SiToFp:
            case BVOp::FpToSi: case BVOp::FpExt: case BVOp::FpTrunc: case BVOp::FTrunc: case BVOp::FNearbyInt:
                r = ctx_.make_unary(d.op, go(d.a), d.width);
                break;
            case BVOp::FFma: case BVOp::Select: case BVOp::Store: break;  // refused by the caller's proof
            default: { const BVNodeId a = go(d.a); r = ctx_.make_binary(d.op, a, go(d.b), d.width); break; }
        }
        memo[n] = r;
        return r;
    };
    State out = image;
    for (BVNodeId& a : out.args) if (a != UINT32_MAX) a = go(a);
    for (auto& v : out.lanes) for (BVNodeId& a : v) a = go(a);
    return out;
}

bool CutChecker::find_images() {
    // The loop `before` has, still there: the last one with its parameters.
    for (size_t c = cuts_.size(); c-- > 1;) {
        const BasicBlock* bb = cuts_[c].block;
        bool same = bb->param_count() == hb_->param_count();
        for (size_t i = 0; same && i < bb->param_count(); ++i) same = bb->param(i)->type() == hb_->param(i)->type();
        if (!same) continue;
        cuts_[c].image = cuts_[c].sym;
        break;
    }
    for (bool more = true; more;) {
        more = false;
        for (size_t c = 1; c < cuts_.size(); ++c) {
            if (cuts_[c].image) continue;
            for (const Way& w : ways_) {
                if (w.from != c || w.to == c || !cuts_[w.to].image) continue;
                cuts_[c].image = substituted(*cuts_[w.to].image, cuts_[w.to].sym, w.state);
                more = true;
                break;
            }
        }
    }
    return std::all_of(cuts_.begin() + 1, cuts_.end(), [](const Cut& c) { return c.image.has_value(); });
}

// The counters: the parameter a header compares with a limit from outside.
bool CutChecker::find_counters() {
    auto counter = [](const BasicBlock* bb, const Instruction*& cmp) -> size_t {
        const Instruction* t = bb->terminator();
        if (!t || t->opcode() != Opcode::br_if || !t->operand(0)->is_instruction()) return SIZE_MAX;
        cmp = t->operand(0)->defining_instruction();
        if (cmp->opcode() != Opcode::slt && cmp->opcode() != Opcode::ult) return SIZE_MAX;
        const Value* v = cmp->operand(0);
        return v->is_block_param() && v->defining_block() == bb ? v->param_index() : SIZE_MAX;
    };
    const Instruction* cmp = nullptr;
    before_iv_ = counter(hb_, cmp);
    if (before_iv_ == SIZE_MAX) return false;
    const bool is_signed = cmp->opcode() == Opcode::slt;
    for (size_t c = 1; c < cuts_.size(); ++c) {
        Cut& cut = cuts_[c];
        // The parameter that is before's counter, whatever tests it.
        for (size_t i = 0; i < cut.sym.args.size(); ++i) {
            if (cut.sym.args[i] != UINT32_MAX && cut.sym.args[i] == cut.image->args[before_iv_]) cut.iv = i;
        }
        if (cut.iv == SIZE_MAX) return false;
        cut.limit_signed = is_signed;
        const Instruction* own = nullptr;
        if (counter(cut.block, own) == cut.iv) {
            auto it = cut.vals.find(own->operand(1));
            if (it != cut.vals.end()) cut.limit = it->second;
        }
    }
    return true;
}

BVNodeId CutChecker::known(size_t c) {
    BVNodeId k = cuts_[c].given;
    for (size_t d = c; d != 0; d = cuts_[d].dom) {
        for (const Fact& f : cuts_[d].facts) k = both(k, f(cuts_[d].sym));
    }
    return k;
}

void CutChecker::propose(size_t c) {
    Cut& cut = cuts_[c];
    const size_t iv = cut.iv;
    const uint32_t w = ctx_.width(cut.sym.args[iv]);
    const BVOp le = cut.limit_signed ? BVOp::Sle : BVOp::Ule;
    const BVOp lt = cut.limit_signed ? BVOp::Slt : BVOp::Ult;
    auto fact = [&](Fact f) { cut.facts.push_back(std::move(f)); };
    auto num = [&](uint64_t v, uint32_t width) { return ctx_.make_const(v, width); };
    auto wide = [this, w](BVNodeId n) { return w == 64 ? n : ctx_.make_zext(n, 64 - w); };

    // Where the counter came in, and the counters of the loops around.
    std::vector<BVNodeId> below;
    for (const Way& e : ways_) {
        if (e.to == c && e.from == cut.dom) below.push_back(e.state.args[iv]);
    }
    for (size_t d = cut.dom; d != 0; d = cuts_[d].dom) below.push_back(cuts_[d].sym.args[cuts_[d].iv]);
    std::sort(below.begin(), below.end());
    below.erase(std::unique(below.begin(), below.end()), below.end());
    for (const BVNodeId b : below) {
        fact([=, this](const State& s) { return relation(le, b, s.args[iv]); });
    }
    fact([=, this](const State& s) { return relation(BVOp::Sge, s.args[iv], num(0, w)); });
    if (cut.limit != UINT32_MAX) {
        const BVNodeId limit = cut.limit;
        fact([=, this](const State& s) { return relation(le, s.args[iv], limit); });
        for (const BVNodeId b : below) {
            fact([=, this](const State& s) {
                return bv_or(ctx_, relation(BVOp::Ne, s.args[iv], b), relation(lt, s.args[iv], limit));
            });
        }
    }
    uint32_t lanes = 1;
    for (const Value* p : cut.block->params()) {
        if (p->type().is_vector()) lanes = std::max(lanes, p->type().vector_lanes());
    }
    for (const BVNodeId b : below) {
        if (lanes > 1) {
            fact([=, this](const State& s) {
                const BVNodeId done = ctx_.make_binary(BVOp::Sub, s.args[iv], b, w);
                return relation(BVOp::Eq, ctx_.make_binary(BVOp::And, done, num(lanes - 1, w), w), num(0, w));
            });
        }
        // The block lengths and bounds the code itself tests.
        std::unordered_set<uint64_t> lengths;
        for (const BasicBlock* bb : after_.blocks()) {
            for (const Instruction* inst : *bb) {
                if (inst->opcode() != Opcode::ugt || !inst->operand(1)->is_instruction()) continue;
                const Instruction& k = *inst->operand(1)->defining_instruction();
                if (k.opcode() == Opcode::iconst_i32 && w == 32) lengths.insert(static_cast<uint32_t>(k.imm_i32()));
                if (k.opcode() == Opcode::iconst_i64 && w == 64) lengths.insert(static_cast<uint64_t>(k.imm_i64()));
            }
        }
        for (const uint64_t n : lengths) {
            fact([=, this](const State& s) { return relation(BVOp::Ule, ctx_.make_binary(BVOp::Sub, s.args[iv], b, w), num(n, w)); });
        }
    }

    // An accumulator grows by at most 2^k a round, so after d elements it is
    // at most (d << k) / lanes past where it started: 0 for a lane, a bound
    // the code tests for a sum.
    const Way* round = nullptr;
    for (const Way& e : ways_) if (e.from == c && e.to == c) round = &e;
    if (!round) return;
    const BVNodeId domain = both(known(c), round->cond);
    LinearForm lf(ctx_, domain, opts_.max_sat_conflicts);
    auto growth = [&](BVNodeId was, BVNodeId is) -> int {
        const uint32_t vw = ctx_.width(was);
        const BVNodeId by = ctx_.make_binary(BVOp::Sub, is, was, vw);
        auto fits = [&](int k) {
            const BVNodeId m = num(uint64_t{1} << k, vw);
            return lf.holds(both(relation(BVOp::Sle, by, m), relation(BVOp::Sge, by, ctx_.make_unary(BVOp::Neg, m, vw))));
        };
        int lo = 0, hi = static_cast<int>(vw) - 2;
        if (!fits(hi)) return -1;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (fits(mid)) hi = mid;
            else lo = mid + 1;
        }
        return hi;
    };
    std::vector<uint64_t> starts;
    for (const BasicBlock* bb : after_.blocks()) {
        for (const Instruction* inst : *bb) {
            if (inst->opcode() == Opcode::iconst_i64 && inst->imm_i64() > (int64_t{1} << 40) && inst->imm_i64() <= (int64_t{1} << 53)) {
                starts.push_back(static_cast<uint64_t>(inst->imm_i64()));
            }
        }
    }
    const int log = std::countr_zero(lanes);
    for (size_t i = 0; i < cut.sym.args.size(); ++i) {
        const Type t = cut.block->param(i)->type();
        if (i == iv) continue;
        if (t == Type::i64() && cut.image->args.size() > 0 && !starts.empty()) {
            const int k = growth(cut.sym.args[i], round->state.args[i]);
            if (k < 0 || k > 52) continue;
            for (const uint64_t start : starts) {
                for (const BVNodeId b : below) {
                    fact([=, this](const State& s) {
                        const BVNodeId done = wide(ctx_.make_binary(BVOp::Sub, s.args[iv], b, w));
                        const BVNodeId most = ctx_.make_binary(BVOp::Add, num(start, 64), ctx_.make_binary(BVOp::Shl, done, num(k, 64), 64), 64);
                        return both(relation(BVOp::Sle, s.args[i], most),
                                    relation(BVOp::Sge, s.args[i], ctx_.make_unary(BVOp::Neg, most, 64)));
                    });
                }
            }
        } else if (t.is_vector() && t.element_type() == Type::i32()) {
            int k = 0;
            for (size_t l = 0; l < cut.sym.lanes[i].size() && k >= 0; ++l) {
                const int g = growth(cut.sym.lanes[i][l], round->state.lanes[i][l]);
                k = g < 0 ? -1 : std::max(k, g);
            }
            if (k < 0 || k > 24) continue;
            for (size_t l = 0; l < cut.sym.lanes[i].size(); ++l) {
                for (const BVNodeId b : below) {
                    for (const bool below_zero : {false, true}) {
                        fact([=, this](const State& s) {
                            const BVNodeId done = wide(ctx_.make_binary(BVOp::Sub, s.args[iv], b, w));
                            const BVNodeId most = ctx_.make_binary(BVOp::LShr, ctx_.make_binary(BVOp::Shl, done, num(k, 64), 64), num(log, 64), 64);
                            if (!below_zero) return relation(BVOp::Ule, ctx_.make_zext(s.lanes[i][l], 32), most);
                            const BVNodeId x = ctx_.make_sext(s.lanes[i][l], 32);
                            return both(relation(BVOp::Sle, x, most), relation(BVOp::Sge, x, ctx_.make_unary(BVOp::Neg, most, 64)));
                        });
                    }
                }
            }
        }
    }
}

// Drops every proposed fact some way in does not establish, until all are.
void CutChecker::prune() {
    for (bool changed = true; changed;) {
        changed = false;
        for (const Way& w : ways_) {
            std::vector<Fact>& facts = cuts_[w.to].facts;
            if (facts.empty()) continue;
            const BVNodeId domain = both(known(w.from), w.cond);
            LinearForm lf(ctx_, domain, opts_.max_sat_conflicts);
            std::vector<Fact> kept;
            for (Fact& f : facts) {
                if (lf.holds(f(w.state))) kept.push_back(std::move(f));
            }
            if (kept.size() != facts.size()) changed = true;
            facts = std::move(kept);
        }
    }
}

// Runs `before` round its loop from what cut point c stands for, on the
// memory `after` was run on from there.
SymExecOutput CutChecker::run_before(size_t c, uint32_t steps, BVNodeId domain) {
    const std::vector<Load>& seen = loads_[c];
    SymExecRegionConfig cfg;
    cfg.start_block = hb_;
    cfg.capture_block = hb_;
    cfg.capture_on_first_visit = false;
    cfg.capture_at_level = steps;
    cfg.param_vec_vars = param_vecs_;
    cfg.initial_vals = before_entry_.vals;
    cfg.initial_vec_vals = before_entry_.vec_vals;
    bind(hb_, *cuts_[c].image, cfg.initial_vals, cfg.initial_vec_vals);
    LinearForm lf(ctx_, domain, opts_.max_sat_conflicts);
    size_t next = 0;
    before_stores_.clear();
    bool muddled = false;  // a load that may read some of what was written
    if (!writes_) {
        cfg.on_instruction = [&](SymInstEvent& ev) {
            const Opcode op = ev.inst->opcode();
            note_write(ev, before_stores_);
            if (op != Opcode::load_indexed && op != Opcode::load) return;
            const uint32_t bytes = static_cast<uint32_t>(ev.inst->type().size_in_bytes());
            const BVNodeId addr = address(ev);
            for (size_t i = before_stores_.size(); i-- > 0;) {
                const Write& w = before_stores_[i];
                if (w.bytes == bytes && lf.holds(w.cond) && lf.equal(addr, w.addr)) {
                    (*ev.vals)[ev.inst->result()] = w.val;
                    return;
                }
                if (never_meet(domain, both(ev.cond, w.cond), addr, bytes, w.addr, w.bytes)) continue;
                muddled = true;
            }
            // Loads come in the same order as a rule: look on from the last.
            for (size_t i = 0; i < seen.size(); ++i) {
                const Load& l = seen[(next + i) % seen.size()];
                if (ctx_.width(l.val) != bytes * 8 || !lf.equal(addr, l.addr)) continue;
                (*ev.vals)[ev.inst->result()] = l.val;
                next = (next + i + 1) % seen.size();
                return;
            }
            (*ev.vals)[ev.inst->result()] = ctx_.make_var("unseen", bytes * 8, ev.inst->type().is_float());
        };
    }
    EquivOptions o = opts_;
    o.loop_unroll_bound = steps;
    SymExecOutput out = symbolically_execute_mir_region(ctx_, before_, params_, mems_[c], o, cfg);
    if (out.has_type_error || out.hit_truncation || muddled) out.supported = false;
    return out;
}

bool CutChecker::check_way(const Way& w, std::string& why) {
    const Cut& to = cuts_[w.to];
    const BVNodeId domain = both(known(w.from), w.cond);
    const std::string name = std::string(w.from ? cuts_[w.from].block->name() : "entry") + " -> " + std::string(to.block->name());
    const State want = substituted(*to.image, to.sym, w.state);
    LinearForm lf(ctx_, domain, opts_.max_sat_conflicts);

    // No store, guard or trap may be passed on the way unless before's
    // iterations match it.
    const SymExecOutput& out = cuts_[w.from].out;
    State got;
    if (w.from == 0) {
        if (!lf.holds(before_entry_.cond)) { why = name + ": before does not reach its loop"; return false; }
        got.args = before_entry_.args;
        got.lanes = before_entry_.vec_args;
        const BVNodeId diff = build_region_obs_diff(ctx_, domain, mems_[0], before_entry_out_, out, before_.return_type(), opts_);
        if (!lf.holds(negated(diff))) { why = name + ": effects before the loop differ"; return false; }
    } else {
        const State& at = *cuts_[w.from].image;
        const uint32_t iw = ctx_.width(at.args[before_iv_]);
        uint32_t steps = UINT32_MAX;
        for (const uint32_t n : {0u, 1u, 2u, 4u, 8u}) {
            const BVNodeId moved = ctx_.make_binary(BVOp::Add, at.args[before_iv_], ctx_.make_const(n, iw), iw);
            if (lf.equal(moved, want.args[before_iv_])) { steps = n; break; }
        }
        if (steps == UINT32_MAX) { why = name + ": no fixed number of iterations"; return false; }
        if (steps == 0) {
            got = at;
            for (const SymStore& s : out.stores) {
                if (!s.is_local_alloca && !lf.holds(negated(s.guard))) { why = name + ": a store of its own"; return false; }
            }
            if (!lf.holds(negated(bv_or(ctx_, out.guard_failed, out.trapped)))) { why = name + ": a trap of its own"; return false; }
            // Round without an iteration of before: only so many times.
            if (dom_.dominates(to.block, cuts_[w.from].block)) {
                const BVOp gt = to.limit_signed ? BVOp::Sgt : BVOp::Ugt;
                if (!lf.holds(relation(gt, w.state.args[to.iv], to.sym.args[to.iv]))) {
                    why = name + ": may go round for ever";
                    return false;
                }
            }
        } else {
            const SymExecOutput b = run_before(w.from, steps, domain);
            if (!b.supported) { why = name + ": before not executable"; return false; }
            const MergedCapture m = merge_captured_edges_for_block(ctx_, hb_, b.captured_edges);
            if (!lf.holds(m.cond)) { why = name + ": before leaves its loop"; return false; }
            got.args = m.args;
            got.lanes = m.vec_args;
            if (writes_) {
                const BVNodeId diff = build_region_obs_diff(ctx_, domain, mems_[w.from], b, out, before_.return_type(), opts_);
                if (!lf.holds(negated(diff))) { why = name + ": effects differ"; return false; }
            } else if (!lf.holds(negated(bv_or(ctx_, bv_or(ctx_, out.guard_failed, out.trapped), bv_or(ctx_, b.guard_failed, b.trapped))))) {
                why = name + ": a trap on the way";
                return false;
            } else if (!same_writes(w.from, domain, lf)) {
                why = name + ": writes differ";
                return false;
            }
        }
    }
    for (size_t i = 0; i < want.args.size(); ++i) {
        bool same = true;
        if (hb_->param(i)->type().is_vector()) {
            for (size_t l = 0; same && l < want.lanes[i].size(); ++l) same = lf.equal(got.lanes[i][l], want.lanes[i][l]);
        } else {
            same = lf.equal(got.args[i], want.args[i]);
        }
        if (!same) { why = name + ": parameter " + std::to_string(i) + " differs"; return false; }
    }
    return true;
}

// Where `after` goes to no other cut point, `before` ends the same way.
bool CutChecker::check_end(size_t c, std::string& why) {
    BVNodeId on = ctx_.make_const(0, 1);
    for (const Way& w : ways_) if (w.from == c) on = bv_or(ctx_, on, w.cond);
    const BVNodeId domain = both(known(c), negated(on));
    LinearForm lf(ctx_, domain, opts_.max_sat_conflicts);
    if (lf.holds(ctx_.make_const(0, 1))) return true;
    const std::string name = c ? std::string(cuts_[c].block->name()) : "entry";
    if (c == 0) {
        if (!lf.holds(negated(before_entry_.cond)) ||
            !lf.holds(negated(build_region_obs_diff(ctx_, domain, mems_[0], before_entry_out_, cuts_[0].out, before_.return_type(), opts_)))) {
            why = name + ": ends differ";
            return false;
        }
        return true;
    }
    const SymExecOutput b = run_before(c, 1, domain);
    if (!b.supported) { why = name + ": before not executable"; return false; }
    const MergedCapture m = merge_captured_edges_for_block(ctx_, hb_, b.captured_edges);
    if (!lf.holds(negated(m.cond)) ||
        !lf.holds(negated(build_region_obs_diff(ctx_, domain, mems_[c], b, cuts_[c].out, before_.return_type(), opts_)))) {
        why = name + ": ends differ";
        return false;
    }
    return true;
}

bool CutChecker::run(std::string& why) {
    if (hb_->param_count() == 0 || ha_.size() > kMaxHeaders) { why = "shape"; return false; }
    if (!start()) { why = "not executable"; return false; }
    if (!find_images()) { why = "a loop hands nothing over"; return false; }
    if (!find_counters()) { why = "no counter"; return false; }
    for (size_t c = 1; c < cuts_.size(); ++c) {
        propose(c);
        prune();
    }
    for (const Way& w : ways_) if (!check_way(w, why)) return false;
    for (size_t c = 0; c < cuts_.size(); ++c) if (!check_end(c, why)) return false;
    return true;
}

} // namespace

EquivResult verify_mir_cut_point_simulation(const Function& before, const Function& after, const EquivOptions& opts) {
    EquivResult res;
    res.status = EquivStatus::Unknown;
    const std::vector<const BasicBlock*> hb = find_loop_headers_rpo(before);
    std::vector<const BasicBlock*> ha = find_loop_headers_rpo(after);
    if (hb.size() != 1 || ha.empty()) return res;
    std::string why;
    if (CutChecker(before, after, hb[0], std::move(ha), opts).run(why)) res.status = EquivStatus::ProvenEquivalent;
    else res.diagnostic = "cut points: " + why;
    return res;
}

} // namespace brass::verify::detail
