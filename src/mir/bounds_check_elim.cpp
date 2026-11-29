#include <brass/mir/bounds_check_elim.hpp>
#include <brass/mir/alias_analysis.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/cfg_simplify.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <brass/mir/loop_unswitch.hpp>
#include <brass/mir/uses.hpp>
#include "loop_unswitch_internal.hpp"
#include "range_check_version.hpp"
#include <algorithm>
#include <cstdint>
#include <optional>
#include <functional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace brass {

namespace {

bool get_const_int(const Value* v, int64_t& out) {
    if (!v || !v->is_instruction()) return false;
    const Instruction* d = v->defining_instruction();
    if (!d) return false;
    if (d->opcode() == Opcode::iconst_i32) {
        out = static_cast<int64_t>(d->imm_i32());
        return true;
    }
    if (d->opcode() == Opcode::iconst_i64) {
        out = d->imm_i64();
        return true;
    }
    return false;
}

Opcode invert_comparison_opcode(Opcode op) noexcept {
    switch (op) {
        case Opcode::slt: return Opcode::sge;
        case Opcode::sle: return Opcode::sgt;
        case Opcode::sgt: return Opcode::sle;
        case Opcode::sge: return Opcode::slt;
        case Opcode::ult: return Opcode::uge;
        case Opcode::ule: return Opcode::ugt;
        case Opcode::ugt: return Opcode::ule;
        case Opcode::uge: return Opcode::ult;
        case Opcode::eq:  return Opcode::ne;
        case Opcode::ne:  return Opcode::eq;
        default: return op;
    }
}

bool is_int_value(const Value* v) noexcept {
    return v && (v->type() == Type::i32() || v->type() == Type::i64());
}

bool is_ptr_or_int_value(const Value* v) noexcept {
    return v && (v->type() == Type::i32() || v->type() == Type::i64() || v->type().is_pointer_or_gcref());
}

// A comparison `a op b`, as an instruction or as a fact known to hold.
const Instruction* as_int_comparison(const Value* v) {
    if (!v || !v->is_instruction()) return nullptr;
    const Instruction* def = v->defining_instruction();
    if (!def || !is_comparison(def->opcode()) || def->operand_count() != 2) return nullptr;
    if (!is_ptr_or_int_value(def->operand(0)) || !is_ptr_or_int_value(def->operand(1))) return nullptr;
    return def;
}

void fold_branch(Instruction* term, bool take_true) {
    BranchTarget kept = take_true ? term->true_target() : term->false_target();
    term->set_opcode(Opcode::br);
    term->operands().clear();
    term->true_target() = BranchTarget();
    term->false_target() = BranchTarget();
    term->set_branch_target(std::move(kept));
}

// ---------------------------------------------------------------------------
// Comparisons implied by a dominating comparison of the same two values.
//
// A predicate is the set of orderings {less, equal, greater} it accepts,
// read in the signed or the unsigned order (eq and ne mean the same in both).
// If every ordering the known fact allows is one the check accepts, the check
// is true; if none is, it is false. Signed and unsigned orders only agree
// when both values are non-negative, which range analysis must show first.

constexpr uint8_t kLess = 1;
constexpr uint8_t kEqual = 2;
constexpr uint8_t kGreater = 4;

enum class Order : uint8_t { Either, Signed, Unsigned };

struct Predicate {
    uint8_t accepts = 0;
    Order order = Order::Either;
};

std::optional<Predicate> predicate_of(Opcode op) noexcept {
    switch (op) {
        case Opcode::eq:  return Predicate{kEqual, Order::Either};
        case Opcode::ne:  return Predicate{kLess | kGreater, Order::Either};
        case Opcode::slt: return Predicate{kLess, Order::Signed};
        case Opcode::sle: return Predicate{kLess | kEqual, Order::Signed};
        case Opcode::sgt: return Predicate{kGreater, Order::Signed};
        case Opcode::sge: return Predicate{kGreater | kEqual, Order::Signed};
        case Opcode::ult: return Predicate{kLess, Order::Unsigned};
        case Opcode::ule: return Predicate{kLess | kEqual, Order::Unsigned};
        case Opcode::ugt: return Predicate{kGreater, Order::Unsigned};
        case Opcode::uge: return Predicate{kGreater | kEqual, Order::Unsigned};
        default: return std::nullopt;
    }
}

uint8_t swap_sides(uint8_t accepts) noexcept {
    uint8_t out = accepts & kEqual;
    if (accepts & kLess) out |= kGreater;
    if (accepts & kGreater) out |= kLess;
    return out;
}

struct Fact {
    Opcode op;
    const Value* lhs;
    const Value* rhs;
    const Value* witness = nullptr;
};

// What `fact` says about `check_op(x, y)`, if anything.
std::optional<bool> implied_by(const Fact& fact, Opcode check_op, const Value* x, const Value* y, bool both_non_negative) {
    auto known = predicate_of(fact.op);
    auto check = predicate_of(check_op);
    if (!known || !check) return std::nullopt;
    uint8_t allowed = known->accepts;
    if (fact.lhs == x && fact.rhs == y) {
        // Same orientation.
    } else if (fact.lhs == y && fact.rhs == x) {
        allowed = swap_sides(allowed);
    } else {
        return std::nullopt;
    }
    if (known->order != Order::Either && check->order != Order::Either &&
        known->order != check->order && !both_non_negative) {
        return std::nullopt;
    }
    if ((allowed & ~check->accepts) == 0) return true;
    if ((allowed & check->accepts) == 0) return false;
    return std::nullopt;
}

class ImpliedCheckFolder {
public:
    ImpliedCheckFolder(Function& fn, Module& mod, const DominatorTree& dom, const LoopAnalysis& loops,
                       const RangeAnalysis& ra, const AliasAnalysis& aa, const RangeAnalysisOptions& opts,
                       std::unordered_map<const Value*, GuardElimCert>& pending_certs)
        : fn_(fn), mod_(mod), dom_(dom), loops_(loops), ra_(ra), aa_(aa), opts_(opts),
          pending_certs_(pending_certs) {
        for (const BasicBlock* bb : fn_.blocks()) {
            if (!bb) continue;
            for (const Instruction* inst : *bb) {
                if (!inst) continue;
                const Opcode op = inst->opcode();
                if (is_call(op)) {
                    calls_in_block_[bb].push_back(inst);
                } else if (op == Opcode::store || op == Opcode::store_indexed || op == Opcode::vstore || is_coro_op(op)) {
                    non_call_writers_.push_back(inst);
                }
            }
        }
    }

    bool run() {
        struct Marks {
            size_t facts;
            size_t loads;
            size_t exprs;
            size_t known;
        };
        std::vector<Marks> marks;
        walk_dominator_tree(
            dom_, fn_.entry_block(),
            [&](const BasicBlock* bb) {
                marks.push_back({facts_.size(), dom_loads_.size(), dom_exprs_.size(), known_.size()});
                visit(const_cast<BasicBlock*>(bb));
            },
            [&](const BasicBlock*) {
                facts_.resize(marks.back().facts);
                known_.resize(marks.back().known);
                truncate_loads(marks.back().loads);
                truncate_exprs(marks.back().exprs);
                marks.pop_back();
            });
        return changed_;
    }

private:
    struct DomExpr {
        Opcode op;
        Type type;
        const Value* op0;
        const Value* op1;
        int64_t imm;
        const Value* result;
    };

    bool is_non_negative(const Value* v, const BasicBlock* bb) const {
        if (!v) return false;
        ValueRange r = ra_.get_range_at(v, bb);
        return !r.is_empty() && r.min_val >= 0;
    }

    bool can_shift_without_overflow(const Value* shifted_val, const Value* idx_val, int64_t shift, const BasicBlock* bb) const {
        if (!shifted_val || !idx_val || shift < 0 || shift >= 63) return false;
        ValueRange r = ra_.get_range_at(idx_val, bb);
        if (r.is_empty() || r.min_val < 0) return false;
        int64_t max_safe = (shifted_val->type() == Type::i32())
                               ? (static_cast<int64_t>(INT32_MAX) >> shift)
                               : (INT64_MAX >> shift);
        return r.max_val <= max_safe;
    }

    // Whether nothing between dom_load and cur_load can write what they read:
    // a scan of the function, the same answer for a pair every time it is
    // asked (folding only replaces comparisons with constants).
    bool is_load_preserved(const Instruction* dom_load, const Instruction* cur_load) const {
        const auto key = std::make_pair(dom_load, cur_load);
        if (auto it = preserved_memo_.find(key); it != preserved_memo_.end()) return it->second;
        const bool preserved = is_load_preserved_uncached(dom_load, cur_load);
        preserved_memo_.emplace(key, preserved);
        return preserved;
    }

    bool is_load_preserved_uncached(const Instruction* dom_load, const Instruction* cur_load) const {
        const BasicBlock* dom_bb = dom_load->parent();
        const BasicBlock* cur_bb = cur_load->parent();
        if (!dom_bb || !cur_bb) return false;
        if (non_call_writers_.size() > 1024) return false;

        // Check precomputed non-call memory writers across the function.
        for (const Instruction* inst : non_call_writers_) {
            if (aa_.can_clobber(inst, cur_load)) {
                return false;
            }
        }
        // Check calls in blocks that dominate cur_bb (after dom_load)
        for (const auto& [bb, calls] : calls_in_block_) {
            if (!dom_.dominates(dom_bb, bb) || !dom_.dominates(bb, cur_bb)) continue;
            bool after_dom = (bb != dom_bb);
            for (const Instruction* inst : calls) {
                if (bb == dom_bb && !after_dom) {
                    // Check whether inst appears after dom_load in dom_bb.
                    for (const Instruction* walk = dom_load->next(); walk; walk = walk->next()) {
                        if (walk == cur_load) break;
                        if (walk == inst) {
                            after_dom = true;
                            break;
                        }
                    }
                    if (!after_dom) continue;
                }
                if (bb == cur_bb) {
                    bool before_cur = false;
                    for (const Instruction* walk = cur_load->prev(); walk; walk = walk->prev()) {
                        if (walk == inst) {
                            before_cur = true;
                            break;
                        }
                    }
                    if (!before_cur) continue;
                }
                if (aa_.can_clobber(inst, cur_load)) {
                    return false;
                }
            }
        }
        // Check calls in any enclosing loop that execute on the main loop path (dominate a latch)
        for (LoopInfo* loop : loops_.post_order_loops()) {
            if (!loop || !loop->contains(cur_bb)) continue;
            for (BasicBlock* lbb : loop->blocks()) {
                if (!lbb) continue;
                auto it = calls_in_block_.find(lbb);
                if (it == calls_in_block_.end()) continue;
                bool dominates_any_latch = false;
                for (BasicBlock* latch : loop->latches()) {
                    if (latch && dom_.dominates(lbb, latch)) {
                        dominates_any_latch = true;
                        break;
                    }
                }
                if (!dominates_any_latch) continue;
                for (const Instruction* inst : it->second) {
                    if (aa_.can_clobber(inst, cur_load)) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    // A value's canonical form, as the dominating loads and expressions in
    // scope now give it. One call's recursion asks the same (value, block,
    // depth) many times over, so a call remembers its answers and enforces
    // strict depth and step budgets to prevent super-linear blowup on huge
    // functions.
    const Value* canonicalize(const Value* v, const BasicBlock* bb, int depth = 0) const {
        if (depth == 0) {
            canon_memo_.clear();
            canon_budget_ = 64;
        }
        if (!v || depth > 4 || canon_budget_ <= 0) return v;
        const CanonKey key{v, bb, depth};
        if (auto it = canon_memo_.find(key); it != canon_memo_.end()) return it->second;
        --canon_budget_;
        const Value* c = canonicalize_uncached(v, bb, depth);
        canon_memo_.emplace(key, c);
        return c;
    }

    const Value* canonicalize_uncached(const Value* v, const BasicBlock* bb, int depth) const {
        while (v && v->is_instruction()) {
            const Instruction* d = v->defining_instruction();
            if (!d) break;
            if ((d->opcode() == Opcode::sext_i64 || d->opcode() == Opcode::zext_i64) &&
                is_non_negative(d->operand(0), bb)) {
                v = d->operand(0);
            } else {
                break;
            }
        }
        if (!v || !v->is_instruction() || canon_budget_ <= 0) return v;
        const Instruction* d = v->defining_instruction();
        if (!d) return v;
        if (d->opcode() == Opcode::load && d->offset() >= 0 && d->offset() <= 64) {
            const Value* c_base = canonicalize(d->operand(0), bb, depth + 1);
            const auto bucket = load_index_.find(load_key(d));
            if (bucket == load_index_.end()) return v;
            int scanned = 0;
            for (auto it = bucket->second.rbegin(); it != bucket->second.rend() && scanned < 32 && canon_budget_ > 0; ++it, ++scanned) {
                const Instruction* dl = dom_loads_[*it];
                if (dl == d) continue;
                if (canonicalize(dl->operand(0), dl->parent(), depth + 1) == c_base && is_load_preserved(dl, d)) {
                    return dl->result();
                }
            }
        } else if (d->opcode() == Opcode::lshr || d->opcode() == Opcode::ashr ||
                   d->opcode() == Opcode::shl || d->opcode() == Opcode::add ||
                   d->opcode() == Opcode::sub || d->opcode() == Opcode::mul ||
                   d->opcode() == Opcode::and_) {
            const Value* c0 = d->operand_count() >= 1 ? canonicalize(d->operand(0), bb, depth + 1) : nullptr;
            const Value* c1 = d->operand_count() >= 2 ? canonicalize(d->operand(1), bb, depth + 1) : nullptr;
            int64_t c1_const = 0;
            bool has_c1 = get_const_int(c1, c1_const);
            const auto bucket = expr_index_.find(ExprKey{d->opcode(), d->type(), c0});
            if (bucket == expr_index_.end()) return v;
            int scanned = 0;
            for (auto it = bucket->second.rbegin(); it != bucket->second.rend() && scanned < 32; ++it, ++scanned) {
                const DomExpr& de = dom_exprs_[*it];
                int64_t de_const = 0;
                if (de.op1 == c1 || (has_c1 && get_const_int(de.op1, de_const) && de_const == c1_const)) {
                    return de.result;
                }
            }
        }
        return v;
    }

public:
    static bool is_bool_expr(const Value* v, int depth = 0) {
        if (!v || !v->is_instruction() || depth > 6) return false;
        if (as_int_comparison(v)) return true;
        int64_t c = 0;
        if (get_const_int(v, c)) return c == 0 || c == 1;
        const Instruction* d = v->defining_instruction();
        if (!d || (d->opcode() != Opcode::and_ && d->opcode() != Opcode::or_) || d->operand_count() != 2) return false;
        return is_bool_expr(d->operand(0), depth + 1) && is_bool_expr(d->operand(1), depth + 1);
    }

private:

    // A condition a dominating edge or guard decided: `value` is `holds`
    // there, `tested` being the operand of that branch or guard.
    struct Known {
        const Value* value;
        const Value* tested;
        bool holds;
    };

    void collect_edge_facts(const Value* cond, bool on_true, const BasicBlock* bb, const Value* tested = nullptr) {
        if (!cond || !cond->is_instruction()) return;
        const Instruction* def = cond->defining_instruction();
        if (!def) return;
        // The condition itself, whatever it is: a value read again where this
        // edge or guard dominates (a guard on `and(a, b)` after one on each).
        if (!tested) tested = cond;
        known_.push_back(Known{cond, tested, on_true});
        if (const Instruction* cmp = as_int_comparison(cond)) {
            Opcode op = on_true ? cmp->opcode() : invert_comparison_opcode(cmp->opcode());
            const Value* lhs = canonicalize(cmp->operand(0), bb);
            const Value* rhs = canonicalize(cmp->operand(1), bb);
            facts_.push_back(Fact{op, lhs, rhs, cond});
            return;
        }
        if (def->opcode() == Opcode::and_ && on_true && is_bool_expr(cond)) {
            collect_edge_facts(def->operand(0), true, bb, tested);
            collect_edge_facts(def->operand(1), true, bb, tested);
        } else if (def->opcode() == Opcode::or_ && !on_true) {
            collect_edge_facts(def->operand(0), false, bb, tested);
            collect_edge_facts(def->operand(1), false, bb, tested);
        }
    }

    bool match_shifted(const Value* v, const BasicBlock* bb, const Value*& out_idx, int64_t& out_shift) const {
        if (!v || !v->is_instruction()) return false;
        const Instruction* d = v->defining_instruction();
        if (!d) return false;
        int64_t c = 0;
        if (d->opcode() == Opcode::shl && get_const_int(d->operand(1), c) && c >= 1 && c <= 4) {
            out_idx = canonicalize(d->operand(0), bb);
            out_shift = c;
            return true;
        }
        if (d->opcode() == Opcode::mul) {
            const Value* idx_op = nullptr;
            if (get_const_int(d->operand(1), c)) idx_op = d->operand(0);
            else if (get_const_int(d->operand(0), c)) idx_op = d->operand(1);
            if (idx_op && (c == 2 || c == 4 || c == 8 || c == 16)) {
                out_idx = canonicalize(idx_op, bb);
                out_shift = (c == 2) ? 1 : (c == 4) ? 2 : (c == 8) ? 3 : 4;
                return true;
            }
        }
        return false;
    }

    bool is_length_bound(const Value* n, const Value* byte_len, int64_t shift, Type shifted_type, const BasicBlock* bb) const {
        const Value* cn = canonicalize(n, bb);
        while (cn && cn->is_instruction()) {
            const Instruction* d = cn->defining_instruction();
            if (d && (d->opcode() == Opcode::sext_i64 || d->opcode() == Opcode::zext_i64) &&
                is_non_negative(d->operand(0), bb)) {
                cn = canonicalize(d->operand(0), bb);
            } else if (d && d->opcode() == Opcode::trunc_i32) {
                ValueRange r = ra_.get_range_at(d->operand(0), bb);
                if (!r.is_empty() && r.min_val >= 0 && r.max_val <= INT32_MAX) {
                    cn = canonicalize(d->operand(0), bb);
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        const Value* cbl = canonicalize(byte_len, bb);
        if (cn && cn->is_instruction()) {
            const Instruction* d = cn->defining_instruction();
            if (d && d->opcode() == Opcode::trunc_i32 && shifted_type == Type::i64() &&
                d->operand(0) && d->operand(0)->is_instruction()) {
                const Instruction* inner = d->operand(0)->defining_instruction();
                int64_t sc = 0;
                if (inner && inner->opcode() == Opcode::lshr && inner->type() == Type::i64() &&
                    get_const_int(inner->operand(1), sc) && sc == shift &&
                    canonicalize(inner->operand(0), bb) == cbl) {
                    return true;
                }
            }
            int64_t sc = 0;
            if ((d->opcode() == Opcode::lshr || d->opcode() == Opcode::ashr) &&
                d->type() == shifted_type &&
                get_const_int(d->operand(1), sc) && sc == shift &&
                canonicalize(d->operand(0), bb) == cbl) {
                return true;
            }
        }
        if (cbl && cbl->is_instruction()) {
            const Value* idx = nullptr;
            int64_t s = 0;
            if (cbl->type() == shifted_type && match_shifted(cbl, bb, idx, s) &&
                s == shift && idx == cn && can_shift_without_overflow(cbl, cn, shift, bb)) {
                return true;
            }
        }
        for (const Fact& f : facts_) {
            // Check if fact implies cn <= (cbl >> shift) or (cn << shift) <= cbl
            if (f.rhs && f.rhs->is_instruction()) {
                const Instruction* rd = f.rhs->defining_instruction();
                int64_t sc = 0;
                if ((rd->opcode() == Opcode::lshr || rd->opcode() == Opcode::ashr) &&
                    rd->type() == shifted_type &&
                    get_const_int(rd->operand(1), sc) && sc == shift &&
                    canonicalize(rd->operand(0), bb) == cbl) {
                    const bool both_nn = is_non_negative(cn, bb) && is_non_negative(f.rhs, bb);
                    if (implied_by(f, Opcode::ule, cn, f.rhs, both_nn) == true) return true;
                }
            }
            const Value* sh_idx = nullptr;
            int64_t s = 0;
            if (f.lhs && f.lhs->type() == shifted_type &&
                match_shifted(f.lhs, bb, sh_idx, s) && s == shift && sh_idx == cn &&
                can_shift_without_overflow(f.lhs, cn, shift, bb)) {
                const bool both_nn = is_non_negative(f.lhs, bb) && is_non_negative(cbl, bb);
                if (implied_by(f, Opcode::ule, f.lhs, cbl, both_nn) == true) return true;
            }
        }
        return false;
    }

    std::optional<bool> check_implied(
        Opcode check_op,
        const Value* raw_x,
        const Value* raw_y,
        const BasicBlock* bb,
        const Value** out_witness = nullptr) const {
        const Value* x = canonicalize(raw_x, bb);
        const Value* y = canonicalize(raw_y, bb);
        const bool x_non_neg = is_non_negative(raw_x, bb) || is_non_negative(x, bb);
        const bool y_non_neg = is_non_negative(raw_y, bb) || is_non_negative(y, bb);
        const bool both_non_negative = x_non_neg && y_non_neg;

        int64_t yc = 0;
        if (get_const_int(raw_y, yc)) y = raw_y;

        // Direct fact lookup
        for (auto it = facts_.rbegin(); it != facts_.rend(); ++it) {
            int64_t f_rc = 0;
            Fact f = *it;
            if (get_const_int(raw_y, yc) && get_const_int(f.rhs, f_rc) && yc == f_rc) {
                f.rhs = y;
            }
            if (auto outcome = implied_by(f, check_op, x, y, both_non_negative)) {
                if (out_witness) *out_witness = it->witness;
                return outcome;
            }
        }

        auto check_pred = predicate_of(check_op);
        if (!check_pred) return std::nullopt;

        // Transitive inequality: x < mid <= y or x <= mid < y
        if (x_non_neg) {
            for (const Fact& f1 : facts_) {
                const Value* mid = nullptr;
                bool strict1 = false;
                const bool f1_rhs_nn = is_non_negative(f1.rhs, bb);
                const bool f1_lhs_nn = is_non_negative(f1.lhs, bb);
                if (f1.lhs == x && implied_by(f1, Opcode::ule, x, f1.rhs, f1_rhs_nn) == true) {
                    mid = f1.rhs;
                    strict1 = (implied_by(f1, Opcode::ult, x, f1.rhs, f1_rhs_nn) == true);
                } else if (f1.rhs == x && implied_by(f1, Opcode::ule, x, f1.lhs, f1_lhs_nn) == true) {
                    mid = f1.lhs;
                    strict1 = (implied_by(f1, Opcode::ult, x, f1.lhs, f1_lhs_nn) == true);
                }
                if (!mid) continue;
                const bool mid_and_y_nn = is_non_negative(mid, bb) && y_non_neg;
                for (const Fact& f2 : facts_) {
                    if (implied_by(f2, Opcode::ule, mid, y, mid_and_y_nn) == true) {
                        bool strict2 = (implied_by(f2, Opcode::ult, mid, y, mid_and_y_nn) == true);
                        uint8_t trans_accepts = (strict1 || strict2) ? kLess : (kLess | kEqual);
                        if ((trans_accepts & ~check_pred->accepts) == 0) {
                            if (out_witness) *out_witness = f1.witness;
                            return true;
                        }
                        if ((trans_accepts & check_pred->accepts) == 0) {
                            if (out_witness) *out_witness = f1.witness;
                            return false;
                        }
                    }
                }
            }
        }

        // Scaled/shifted bounds check: (idx << shift) < byte_len when 0 <= idx < N and (N << shift) <= byte_len
        const Value* idx = nullptr;
        int64_t shift = 0;
        if (match_shifted(raw_x, bb, idx, shift) && is_non_negative(idx, bb)) {
            for (const Fact& f : facts_) {
                const Value* bound_n = nullptr;
                const bool f_rhs_nn = is_non_negative(f.rhs, bb);
                const bool f_lhs_nn = is_non_negative(f.lhs, bb);
                if (f.lhs == idx && implied_by(f, Opcode::ult, idx, f.rhs, f_rhs_nn) == true) {
                    bound_n = f.rhs;
                } else if (f.rhs == idx && implied_by(f, Opcode::ult, idx, f.lhs, f_lhs_nn) == true) {
                    bound_n = f.lhs;
                }
                if (bound_n && is_length_bound(bound_n, y, shift, raw_x->type(), bb)) {
                    if (check_pred->order == Order::Signed && !y_non_neg) {
                        const Value* cn = canonicalize(bound_n, bb);
                        bool signed_safe = false;
                        if (cn && cn->is_instruction() && cn->defining_instruction()->opcode() == Opcode::ashr) {
                            signed_safe = true;
                        }
                        if (!signed_safe) continue;
                    }
                    if ((kLess & ~check_pred->accepts) == 0) {
                        if (out_witness) *out_witness = f.witness;
                        return true;
                    }
                    if ((kLess & check_pred->accepts) == 0) {
                        if (out_witness) *out_witness = f.witness;
                        return false;
                    }
                }
            }
        }

        return std::nullopt;
    }

    void visit(BasicBlock* bb) {
        if (bb->predecessors().size() == 1) {
            const BasicBlock* pred = bb->predecessors()[0];
            const Instruction* term = pred ? pred->terminator() : nullptr;
            if (term && term->opcode() == Opcode::br_if && term->true_target().block != term->false_target().block) {
                collect_edge_facts(term->operand(0), term->true_target().block == bb, bb);
            }
        }

        fold_checks_in(bb);
    }

    void fold_checks_in(BasicBlock* bb) {
        for (Instruction* cur = bb->head(); cur; cur = cur->next()) {
            if (cur->opcode() == Opcode::load && cur->offset() >= 0 && cur->offset() <= 64) {
                push_load(cur);
            } else if (cur->produces_value() &&
                       (cur->opcode() == Opcode::lshr || cur->opcode() == Opcode::ashr ||
                        cur->opcode() == Opcode::shl || cur->opcode() == Opcode::add ||
                        cur->opcode() == Opcode::sub || cur->opcode() == Opcode::mul ||
                        cur->opcode() == Opcode::and_)) {
                const Value* c0 = cur->operand_count() >= 1 ? canonicalize(cur->operand(0), bb) : nullptr;
                const Value* c1 = cur->operand_count() >= 2 ? canonicalize(cur->operand(1), bb) : nullptr;
                push_expr({cur->opcode(), cur->type(), c0, c1, cur->imm_i64(), cur->result()});
            } else if (cur->opcode() == Opcode::guard) {
                // A guard on a condition a dominating one already tested
                // tests nothing (it goes with the constant guards below).
                if (const Known* k = known_value(cur->operand(0)); k && k->holds) {
                    Builder b(mod_);
                    b.set_function(&fn_);
                    b.position_before(cur);
                    Value* folded = b.build_iconst_i32(1);
                    GuardElimCert cert;
                    cert.reason = GuardElimCert::Reason::DominatedSameCond;
                    const Instruction* def = cur->operand(0)->defining_instruction();
                    cert.check_op = def ? def->opcode() : Opcode::eq;
                    cert.witness_inst_or_val_id = k->tested->id();
                    pending_certs_[folded] = cert;
                    cur->set_operand(0, folded);
                    if (opts_.stats) opts_.stats->checks_implied++;
                    changed_ = true;
                    continue;
                }
                collect_edge_facts(cur->operand(0), true, bb);
                continue;
            }

            if (fold_known_bool(cur)) continue;
            if (facts_.empty()) continue;
            const Instruction* cmp = as_int_comparison(cur->result());
            if (!cmp) continue;
            const Value* w = nullptr;
            std::optional<bool> outcome = check_implied(cmp->opcode(), cmp->operand(0), cmp->operand(1), bb, &w);
            if (!outcome) continue;
            Builder b(mod_);
            b.set_function(&fn_);
            b.position_before(cur);
            Value* folded = b.build_iconst_i32(*outcome ? 1 : 0);
            if (*outcome) {
                GuardElimCert cert;
                cert.reason = w ? GuardElimCert::Reason::DominatedSameCond : GuardElimCert::Reason::ImpliedRelational;
                cert.check_op = cmp->opcode();
                cert.witness_inst_or_val_id = w ? w->id() : 0;
                pending_certs_[folded] = cert;
            }
            replace_all_uses(fn_, cur->result(), folded);
            if (opts_.stats) opts_.stats->checks_implied++;
            changed_ = true;
        }
    }

    // What a dominating edge or guard says of `v`, a condition it tested.
    const Known* known_value(const Value* v) const {
        for (auto it = known_.rbegin(); it != known_.rend(); ++it) {
            if (it->value == v) return &*it;
        }
        return nullptr;
    }

    // `and` / `or` of conditions the dominating edges and guards decided:
    // a region guard on `and(a, b)` behind a guard on `a` and one on `b`
    // tests nothing, and with its operands read twice neither comparison
    // fused into its own guard.
    bool fold_known_bool(Instruction* cur) {
        if (known_.empty() || cur->operand_count() != 2 || !cur->produces_value()) return false;
        const Opcode op = cur->opcode();
        if ((op != Opcode::and_ && op != Opcode::or_) || cur->type() != Type::i32() || !is_bool_expr(cur->result())) return false;
        const Known* ka = known_value(cur->operand(0));
        const Known* kb = known_value(cur->operand(1));
        const bool a_true = ka && ka->holds, a_false = ka && !ka->holds;
        const bool b_true = kb && kb->holds, b_false = kb && !kb->holds;
        std::optional<bool> out;
        if (op == Opcode::and_) {
            if (a_true && b_true) out = true;
            else if (a_false || b_false) out = false;
        } else {
            if (a_true || b_true) out = true;
            else if (a_false && b_false) out = false;
        }
        if (!out) return false;
        Builder bld(mod_);
        bld.set_function(&fn_);
        bld.position_before(cur);
        Value* folded = bld.build_iconst_i32(*out ? 1 : 0);
        if (*out) {
            GuardElimCert cert;
            cert.reason = GuardElimCert::Reason::DominatedSameCond;
            cert.check_op = op;
            cert.witness_inst_or_val_id = (a_true ? ka : kb)->tested->id();
            pending_certs_[folded] = cert;
        }
        replace_all_uses(fn_, cur->result(), folded);
        if (opts_.stats) opts_.stats->checks_implied++;
        changed_ = true;
        return true;
    }

    Function& fn_;
    Module& mod_;
    const DominatorTree& dom_;
    const LoopAnalysis& loops_;
    const RangeAnalysis& ra_;
    const AliasAnalysis& aa_;
    const RangeAnalysisOptions& opts_;
    std::unordered_map<const Value*, GuardElimCert>& pending_certs_;
    std::vector<Fact> facts_;
    std::vector<Known> known_;
    std::vector<const Instruction*> dom_loads_;
    std::vector<DomExpr> dom_exprs_;
    bool changed_ = false;

    struct CanonKey {
        const Value* v;
        const BasicBlock* bb;
        int depth;
        bool operator==(const CanonKey& o) const { return v == o.v && bb == o.bb && depth == o.depth; }
    };
    struct CanonKeyHash {
        size_t operator()(const CanonKey& k) const {
            size_t h = std::hash<const void*>{}(k.v);
            h ^= std::hash<const void*>{}(k.bb) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            return h ^ static_cast<size_t>(k.depth);
        }
    };
    struct PairHash {
        size_t operator()(const std::pair<const Instruction*, const Instruction*>& p) const {
            size_t h = std::hash<const void*>{}(p.first);
            return h ^ (std::hash<const void*>{}(p.second) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
        }
    };
    // dom_loads_ and dom_exprs_ by what a lookup matches on, each bucket the
    // indices in scope order; kept with the lists as scopes open and close.
    static uint64_t load_key(const Instruction* l) {
        return static_cast<uint32_t>(l->offset()) | (static_cast<uint64_t>(l->memory_type().kind()) << 32) |
               (static_cast<uint64_t>(l->type().kind()) << 40);
    }
    struct ExprKey {
        Opcode op;
        Type type;
        const Value* op0;
        bool operator==(const ExprKey& o) const { return op == o.op && type == o.type && op0 == o.op0; }
    };
    struct ExprKeyHash {
        size_t operator()(const ExprKey& k) const {
            size_t h = std::hash<const void*>{}(k.op0);
            const size_t tag = (static_cast<size_t>(k.op) << 8) | static_cast<size_t>(k.type.kind());
            return h ^ (tag + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
        }
    };
    void push_load(const Instruction* l) {
        load_index_[load_key(l)].push_back(dom_loads_.size());
        dom_loads_.push_back(l);
    }
    void push_expr(const DomExpr& e) {
        expr_index_[ExprKey{e.op, e.type, e.op0}].push_back(dom_exprs_.size());
        dom_exprs_.push_back(e);
    }
    void truncate_loads(size_t n) {
        while (dom_loads_.size() > n) {
            auto it = load_index_.find(load_key(dom_loads_.back()));
            it->second.pop_back();
            if (it->second.empty()) load_index_.erase(it);
            dom_loads_.pop_back();
        }
    }
    void truncate_exprs(size_t n) {
        while (dom_exprs_.size() > n) {
            const DomExpr& e = dom_exprs_.back();
            auto it = expr_index_.find(ExprKey{e.op, e.type, e.op0});
            it->second.pop_back();
            if (it->second.empty()) expr_index_.erase(it);
            dom_exprs_.pop_back();
        }
    }
    std::unordered_map<uint64_t, std::vector<size_t>> load_index_;
    std::unordered_map<ExprKey, std::vector<size_t>, ExprKeyHash> expr_index_;
    std::vector<const Instruction*> non_call_writers_;
    std::unordered_map<const BasicBlock*, std::vector<const Instruction*>> calls_in_block_;

    mutable std::unordered_map<CanonKey, const Value*, CanonKeyHash> canon_memo_;
    mutable std::unordered_map<std::pair<const Instruction*, const Instruction*>, bool, PairHash> preserved_memo_;
    mutable int canon_budget_ = 0;
};

// ---------------------------------------------------------------------------
// Comparisons, guards and branches whose outcome value ranges decide.

bool eliminate_range_decided_checks(
    Function& fn,
    Module& mod,
    const RangeAnalysis& ra,
    const RangeAnalysisOptions& opts,
    bool& branches_folded,
    std::unordered_map<const Value*, GuardElimCert>& pending_certs
) {
    bool changed = false;

    for (BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;

        Instruction* cur = bb->head();
        while (cur) {
            Instruction* next = cur->next();

            if (as_int_comparison(cur->result()) && is_int_value(cur->operand(0)) && is_int_value(cur->operand(1))) {
                ValueRange r = ra.get_range_at(cur->result(), bb);
                if (r.is_constant() && (r.min_val == 0 || r.min_val == 1)) {
                    Builder b(mod);
                    b.set_function(&fn);
                    b.position_before(cur);
                    Value* folded = b.build_iconst_i32(static_cast<int32_t>(r.min_val));
                    if (r.min_val == 1) {
                        GuardElimCert cert;
                        cert.check_op = cur->opcode();
                        const Value* lhs = cur->operand(0);
                        cert.witness_inst_or_val_id = lhs ? lhs->id() : 0;
                        int64_t mask_c = 0;
                        if (lhs && lhs->is_instruction() && lhs->defining_instruction() &&
                            lhs->defining_instruction()->opcode() == Opcode::and_ &&
                            ((get_const_int(lhs->defining_instruction()->operand(1), mask_c) && mask_c >= 0) ||
                             (get_const_int(lhs->defining_instruction()->operand(0), mask_c) && mask_c >= 0))) {
                            cert.reason = GuardElimCert::Reason::NonNegativeMask;
                            cert.bound_min = 0;
                            cert.bound_max = mask_c;
                        } else {
                            ValueRange r_lhs = ra.get_range_at(lhs, bb);
                            cert.reason = GuardElimCert::Reason::RangeProven;
                            cert.bound_min = r_lhs.is_empty() ? 0 : r_lhs.min_val;
                            cert.bound_max = r_lhs.is_empty() ? 0 : r_lhs.max_val;
                        }
                        pending_certs[folded] = cert;
                    }
                    replace_all_uses(fn, cur->result(), folded);

                    Instruction* term = bb->terminator();
                    if (term && term->opcode() == Opcode::br_if && term->operand(0) == folded) {
                        fold_branch(term, r.min_val != 0);
                        if (opts.stats) opts.stats->branches_folded++;
                        branches_folded = true;
                    }
                    if (opts.stats) opts.stats->bounds_checks_eliminated++;
                    changed = true;
                }
            } else if (cur->opcode() == Opcode::guard) {
                ValueRange r_cond = ra.get_range_at(cur->operand(0), bb);
                if (r_cond.is_constant() && r_cond.min_val != 0) {
                    GuardElimCert cert;
                    auto it = pending_certs.find(cur->operand(0));
                    if (it != pending_certs.end()) {
                        cert = it->second;
                    } else {
                        cert.reason = GuardElimCert::Reason::RangeProven;
                        cert.bound_min = r_cond.min_val;
                        cert.bound_max = r_cond.max_val;
                    }
                    cert.eliminated_resume_id = cur->resume_id();
                    cert.block_id = bb->id();
                    cert.same_id_guards = count_guards_with_resume_id(*bb, cur->resume_id());
                    fn.add_guard_elim_cert(cert);
                    bb->remove_instruction(cur);
                    if (opts.stats) opts.stats->guards_eliminated++;
                    changed = true;
                }
            } else if (cur->opcode() == Opcode::br_if) {
                ValueRange r_cond = ra.get_range_at(cur->operand(0), bb);
                if (r_cond.is_constant()) {
                    fold_branch(cur, r_cond.min_val != 0);
                    if (opts.stats) opts.stats->branches_folded++;
                    branches_folded = true;
                    changed = true;
                }
            }

            cur = next;
        }
    }

    return changed;
}

bool fold_boolean_and_branches(Function& fn, Module& mod, const RangeAnalysisOptions& opts, bool& branches_folded) {
    bool changed = false;
    for (BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (Instruction* cur = bb->head(); cur; cur = cur->next()) {
            if ((cur->opcode() == Opcode::and_ || cur->opcode() == Opcode::or_) && cur->operand_count() == 2 && cur->type() == Type::i32()) {
                int64_t c0 = 0, c1 = 0;
                bool has0 = get_const_int(cur->operand(0), c0);
                bool has1 = get_const_int(cur->operand(1), c1);
                Value* rep = nullptr;
                if (has0 && has1) {
                    Builder b(mod);
                    b.set_function(&fn);
                    b.position_before(cur);
                    int32_t res = (cur->opcode() == Opcode::and_) ? static_cast<int32_t>(c0 & c1) : static_cast<int32_t>(c0 | c1);
                    rep = b.build_iconst_i32(res);
                } else if (cur->opcode() == Opcode::and_) {
                    if (has0 && c0 == 1 && ImpliedCheckFolder::is_bool_expr(cur->operand(1))) rep = cur->operand(1);
                    else if (has1 && c1 == 1 && ImpliedCheckFolder::is_bool_expr(cur->operand(0))) rep = cur->operand(0);
                    else if ((has0 && c0 == 0) || (has1 && c1 == 0)) {
                        Builder b(mod);
                        b.set_function(&fn);
                        b.position_before(cur);
                        rep = b.build_iconst_i32(0);
                    }
                } else if (cur->opcode() == Opcode::or_) {
                    if (has0 && c0 == 0) rep = cur->operand(1);
                    else if (has1 && c1 == 0) rep = cur->operand(0);
                    else if ((has0 && c0 == 1 && ImpliedCheckFolder::is_bool_expr(cur->operand(1))) ||
                             (has1 && c1 == 1 && ImpliedCheckFolder::is_bool_expr(cur->operand(0)))) {
                        Builder b(mod);
                        b.set_function(&fn);
                        b.position_before(cur);
                        rep = b.build_iconst_i32(1);
                    }
                }
                if (rep && rep->type() == cur->type()) {
                    replace_all_uses(fn, cur->result(), rep);
                    changed = true;
                }
            } else if (cur->opcode() == Opcode::br_if) {
                int64_t c = 0;
                if (get_const_int(cur->operand(0), c)) {
                    fold_branch(cur, c != 0);
                    if (opts.stats) opts.stats->branches_folded++;
                    branches_folded = true;
                    changed = true;
                }
            }
        }
    }
    return changed;
}

void remove_dead_pure_instructions(Function& fn) {
    bool progress = true;
    while (progress) {
        progress = false;
        auto uses = compute_use_counts(fn);
        for (BasicBlock* bb : fn.blocks()) {
            if (!bb) continue;
            Instruction* cur = bb->head();
            while (cur) {
                Instruction* next = cur->next();
                if (!cur->has_side_effects() && cur->produces_value() && uses[cur->result()] == 0) {
                    bb->remove_instruction(cur);
                    progress = true;
                }
                cur = next;
            }
        }
    }
}

} // namespace

bool run_bounds_check_elimination(Function& fn, Module& mod, const RangeAnalysisOptions& opts) {
    if (fn.blocks().empty() || !fn.entry_block()) return false;
    if (!opts.enable_bce && !opts.enable_implied_checks) return false;

    bool any_changed = false;
    std::unordered_map<const Value*, GuardElimCert> pending_certs;
    constexpr size_t kMaxRounds = 4;
    for (size_t round = 0; round < kMaxRounds; ++round) {
        fn.rebuild_cfg_predecessors();
        DominatorTree dom(fn);
        LoopAnalysis loops(fn, dom);
        RangeAnalysis ra(fn, dom, loops);
        AliasAnalysis aa(fn);

        bool round_changed = false;
        bool branches_folded = false;
        if (opts.enable_implied_checks) {
            round_changed |= ImpliedCheckFolder(fn, mod, dom, loops, ra, aa, opts, pending_certs).run();
        }
        if (opts.enable_bce) {
            round_changed |= eliminate_range_decided_checks(fn, mod, ra, opts, branches_folded, pending_certs);
        }
        if (round == 0 || round_changed) {
            round_changed |= fold_boolean_and_branches(fn, mod, opts, branches_folded);
        }
        if (round_changed) {
            any_changed = true;
            fn.rebuild_cfg_predecessors();
            cfg_simplify_function(fn);
            fn.rebuild_cfg_predecessors();
            remove_dead_pure_instructions(fn);
            fn.rebuild_cfg_predecessors();
        }
        if (!branches_folded) break;
    }

    if (opts.enable_bce) {
        LoopUnswitchOptions uo;
        for (size_t round = 0; round < kMaxRounds; ++round) {
            fn.rebuild_cfg_predecessors();
            DominatorTree dom(fn);
            LoopAnalysis loops(fn, dom);
            bool unswitched = false;
            bool cfg_changed = false;
            for (LoopInfo* loop : loops.post_order_loops()) {
                if (!loop) continue;
                const size_t blocks_before = fn.blocks().size();
                if (unswitch_fast_slow_loop(fn, *loop, dom, uo)) {
                    unswitched = true;
                    any_changed = true;
                    break;
                }
                // A preheader it made for a loop it then left: the analyses
                // above no longer describe the CFG.
                if (fn.blocks().size() != blocks_before) {
                    cfg_changed = true;
                    any_changed = true;
                    break;
                }
            }
            if (!unswitched && !cfg_changed) break;
        }
        // The checks that skip an access rather than call out (a typed
        // array's read or write out of bounds), which have no slow path for
        // the unswitch above to split off.
        if (version_loops_on_range_checks(fn)) {
            any_changed = true;
            fn.rebuild_cfg_predecessors();
            cfg_simplify_function(fn);
        }
        if (any_changed) {
            fn.rebuild_cfg_predecessors();
            remove_dead_pure_instructions(fn);
            fn.rebuild_cfg_predecessors();
        }
    }

    fn.reconcile_guard_elim_certs();
    return any_changed;
}

bool run_bounds_check_elimination(Module& mod, const RangeAnalysisOptions& opts) {
    bool changed = false;
    for (Function* fn : mod.functions()) {
        if (fn) {
            changed |= run_bounds_check_elimination(*fn, mod, opts);
        }
    }
    return changed;
}

} // namespace brass
