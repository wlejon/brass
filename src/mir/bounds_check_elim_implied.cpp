#include "bounds_check_elim_internal.hpp"
#include <array>
#include <brass/mir/builder.hpp>
#include <brass/mir/dense_id_map.hpp>
#include <brass/mir/memory_ssa.hpp>
#include <brass/mir/uses.hpp>
#include <cstdint>
#include <functional>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace brass::detail {

namespace {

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

constexpr int32_t kMaxCanonLoadOffset = 96;
constexpr uint64_t kNanBoxNumberMax = 0xFFF0000000000000ULL;
constexpr uint64_t kNanBoxMinTag = 0xFFF8000000000000ULL;
constexpr uint64_t kNanBoxPayloadLimit = 1ULL << 48;
constexpr uint64_t kNanBoxPayloadMask = kNanBoxPayloadLimit - 1;

// Strip `bitcast_i64_tagged` ONLY when reasoning about GC-invariant NaN-box
// upper-16-bit tag/number partition predicates (moving GC relocates only the
// low 48-bit pointer payload and never alters the NaN-box tag partition).
const Value* nanbox_partition_root(const Value* v) noexcept {
    while (v && v->is_instruction()) {
        const Instruction* d = v->defining_instruction();
        if (d && d->opcode() == Opcode::bitcast_i64_tagged && d->operand_count() == 1 && d->operand(0)) {
            v = d->operand(0);
            continue;
        }
        if (d && d->opcode() == Opcode::bitcast_tagged_i64 && d->operand_count() == 1 && d->operand(0)) {
            v = d->operand(0);
            continue;
        }
        break;
    }
    return v;
}

bool match_nanbox_tag_check(Opcode op, const Value* lhs, const Value* rhs,
                            const Value*& out_val, uint64_t& out_tag) noexcept {
    int64_t bound = 0;
    const Value* x = nullptr;
    if (op == Opcode::ult && bce_get_const_int(rhs, bound) &&
        static_cast<uint64_t>(bound) == kNanBoxPayloadLimit) {
        x = lhs;
    } else if (op == Opcode::ugt && bce_get_const_int(lhs, bound) &&
               static_cast<uint64_t>(bound) == kNanBoxPayloadLimit) {
        x = rhs;
    } else {
        return false;
    }
    if (!x || !x->is_instruction()) return false;
    const Instruction* xd = x->defining_instruction();
    if (!xd || xd->opcode() != Opcode::xor_ || xd->operand_count() != 2) return false;
    int64_t c = 0;
    const Value* inner = nullptr;
    if (bce_get_const_int(xd->operand(1), c)) inner = xd->operand(0);
    else if (bce_get_const_int(xd->operand(0), c)) inner = xd->operand(1);
    else return false;
    const uint64_t tag = static_cast<uint64_t>(c);
    if ((tag & kNanBoxPayloadMask) != 0 || tag < kNanBoxMinTag) return false;
    out_val = inner;
    out_tag = tag;
    return true;
}

bool match_nanbox_number_check(Opcode op, const Value* lhs, const Value* rhs,
                               const Value*& out_val, bool& out_is_num) noexcept {
    int64_t c = 0;
    if (bce_get_const_int(rhs, c) && static_cast<uint64_t>(c) == kNanBoxNumberMax) {
        if (op == Opcode::ule) { out_val = lhs; out_is_num = true; return true; }
        if (op == Opcode::ugt) { out_val = lhs; out_is_num = false; return true; }
    } else if (bce_get_const_int(lhs, c) && static_cast<uint64_t>(c) == kNanBoxNumberMax) {
        if (op == Opcode::uge) { out_val = rhs; out_is_num = true; return true; }
        if (op == Opcode::ult) { out_val = rhs; out_is_num = false; return true; }
    }
    return false;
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
                    has_calls_ = true;
                } else if (op == Opcode::store || op == Opcode::store_indexed || op == Opcode::vstore ||
                           is_atomic(op) || is_coro_op(op)) {
                    non_call_writers_.push_back(inst);
                }
            }
        }
    }

    bool run() {
        bool any_branch_or_guard = false;
        for (const BasicBlock* bb : fn_.blocks()) {
            if (!bb) continue;
            for (const Instruction* inst : *bb) {
                if (inst && (inst->opcode() == Opcode::guard || inst->opcode() == Opcode::br_if)) {
                    any_branch_or_guard = true;
                    break;
                }
            }
            if (any_branch_or_guard) break;
        }
        if (!any_branch_or_guard) return false;
        struct Marks {
            size_t facts;
            size_t loads;
            size_t exprs;
            size_t known;
            size_t partitions;
        };
        std::vector<Marks> marks;
        walk_dominator_tree(
            dom_, fn_.entry_block(),
            [&](const BasicBlock* bb) {
                marks.push_back({facts_.size(), dom_loads_.size(), dom_exprs_.size(), known_.size(), partitions_.size()});
                visit(const_cast<BasicBlock*>(bb));
            },
            [&](const BasicBlock*) {
                facts_.resize(marks.back().facts);
                known_.resize(marks.back().known);
                partitions_.resize(marks.back().partitions);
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

    const MemorySSA* ensure_mssa() const {
        if (non_call_writers_.empty() && !has_calls_) return nullptr;
        if (!mssa_) mssa_.emplace(fn_, dom_, aa_);
        return &*mssa_;
    }

    void ensure_calls_in_block() const {
        if (calls_built_ || !has_calls_) return;
        calls_built_ = true;
        for (const BasicBlock* bb : fn_.blocks()) {
            if (!bb) continue;
            for (const Instruction* inst : *bb) {
                if (inst && is_call(inst->opcode())) {
                    calls_in_block_[bb].push_back(inst);
                }
            }
        }
    }

    bool is_load_preserved_uncached(const Instruction* dom_load, const Instruction* cur_load) const {
        const BasicBlock* dom_bb = dom_load->parent();
        const BasicBlock* cur_bb = cur_load->parent();
        if (!dom_bb || !cur_bb) return false;
        if (const MemorySSA* mssa = ensure_mssa()) {
            if (MemoryUse* du = mssa->get_memory_use(dom_load)) {
                if (MemoryUse* cu = mssa->get_memory_use(cur_load)) {
                    MemoryAccess* c1 = du->defining_access();
                    MemoryAccess* c2 = cu->defining_access();
                    if (c1 && c1 == c2) return true;
                }
            }
        }
        if (non_call_writers_.size() > 1024) return false;
        ensure_calls_in_block();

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

    static bool is_canon_opcode(Opcode op) noexcept {
        switch (op) {
            case Opcode::sext_i64: case Opcode::zext_i64: case Opcode::load:
            case Opcode::lshr: case Opcode::ashr: case Opcode::shl:
            case Opcode::add: case Opcode::sub: case Opcode::mul:
            case Opcode::and_: case Opcode::xor_: return true;
            default: return false;
        }
    }

    const Value* canonicalize(const Value* v, const BasicBlock* bb, int depth = 0) const {
        if (depth == 0) {
            if (!v || !v->is_instruction()) return v;
            const Instruction* d = v->defining_instruction();
            if (!d || !is_canon_opcode(d->opcode())) return v;
            if (++canon_gen_ == 0) {
                for (CanonSlot& s : canon_memo_) s.gen = 0;
                canon_gen_ = 1;
            }
            canon_budget_ = 64;
        }
        if (!v || depth > 4 || canon_budget_ <= 0) return v;
        const CanonKey key{v, bb, depth};
        const size_t mask = canon_memo_.size() - 1;
        size_t slot = CanonKeyHash{}(key) & mask;
        for (size_t step = 0; step <= mask; ++step) {
            CanonSlot& cs = canon_memo_[slot];
            if (cs.gen != canon_gen_) break;
            if (cs.key == key) return cs.val;
            slot = (slot + 1) & mask;
        }
        --canon_budget_;
        const Value* c = canonicalize_uncached(v, bb, depth);
        size_t wslot = CanonKeyHash{}(key) & mask;
        for (size_t step = 0; step <= mask; ++step) {
            CanonSlot& ws = canon_memo_[wslot];
            if (ws.gen != canon_gen_ || ws.key == key) {
                ws = {key, c, canon_gen_};
                break;
            }
            wslot = (wslot + 1) & mask;
        }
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
        if (d->opcode() == Opcode::load && d->offset() >= 0 && d->offset() <= kMaxCanonLoadOffset) {
            const Value* c_base = canonicalize(d->operand(0), bb, depth + 1);
            const auto bucket = load_index_.find(load_key(d));
            if (bucket == load_index_.end()) return v;
            int scanned = 0;
            for (size_t cur_i = bucket->second; cur_i != kNone && scanned < 32 && canon_budget_ > 0; cur_i = prev_load_[cur_i], ++scanned) {
                const Instruction* dl = dom_loads_[cur_i];
                if (dl == d) continue;
                if (canonicalize(dl->operand(0), dl->parent(), depth + 1) == c_base && is_load_preserved(dl, d)) {
                    return dl->result();
                }
            }
        } else if (d->opcode() == Opcode::lshr || d->opcode() == Opcode::ashr ||
                   d->opcode() == Opcode::shl || d->opcode() == Opcode::add ||
                   d->opcode() == Opcode::sub || d->opcode() == Opcode::mul ||
                   d->opcode() == Opcode::and_ || d->opcode() == Opcode::xor_) {
            const Value* c0 = d->operand_count() >= 1 ? canonicalize(d->operand(0), bb, depth + 1) : nullptr;
            const Value* c1 = d->operand_count() >= 2 ? canonicalize(d->operand(1), bb, depth + 1) : nullptr;
            int64_t c1_const = 0;
            bool has_c1 = bce_get_const_int(c1, c1_const);
            const auto bucket = expr_index_.find(ExprKey{d->opcode(), d->type(), c0});
            if (bucket == expr_index_.end()) return v;
            int scanned = 0;
            for (size_t cur_i = bucket->second; cur_i != kNone && scanned < 32; cur_i = prev_expr_[cur_i], ++scanned) {
                const DomExpr& de = dom_exprs_[cur_i];
                int64_t de_const = 0;
                if (de.op1 == c1 || (has_c1 && bce_get_const_int(de.op1, de_const) && de_const == c1_const)) {
                    return de.result;
                }
            }
        }
        return v;
    }

    struct Known {
        const Value* value;
        const Value* tested;
        bool holds;
    };

    void collect_edge_facts(const Value* cond, bool on_true, const BasicBlock* bb, const Value* tested = nullptr) {
        if (!cond || !cond->is_instruction()) return;
        const Instruction* def = cond->defining_instruction();
        if (!def) return;
        if (!tested) tested = cond;
        known_.push_back(Known{cond, tested, on_true});
        if (const Instruction* cmp = bce_as_int_comparison(cond)) {
            Opcode op = on_true ? cmp->opcode() : bce_invert_comparison_opcode(cmp->opcode());
            const Value* lhs = canonicalize(cmp->operand(0), bb);
            const Value* rhs = canonicalize(cmp->operand(1), bb);
            facts_.push_back(Fact{op, lhs, rhs, cond});
            const Value* pval = nullptr;
            uint64_t ptag = 0;
            bool is_num = false;
            if (match_nanbox_tag_check(op, cmp->operand(0), cmp->operand(1), pval, ptag)) {
                const Value* cp = canonicalize(pval, bb);
                partitions_.push_back({nanbox_partition_root(cp), false, ptag, cond});
            } else if (match_nanbox_number_check(op, cmp->operand(0), cmp->operand(1), pval, is_num) && is_num) {
                const Value* cp = canonicalize(pval, bb);
                partitions_.push_back({nanbox_partition_root(cp), true, 0, cond});
            }
            return;
        }
        if (def->opcode() == Opcode::and_ && on_true && bce_is_bool_expr(cond)) {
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
        if (d->opcode() == Opcode::shl && bce_get_const_int(d->operand(1), c) && c >= 1 && c <= 4) {
            out_idx = canonicalize(d->operand(0), bb);
            out_shift = c;
            return true;
        }
        if (d->opcode() == Opcode::mul) {
            const Value* idx_op = nullptr;
            if (bce_get_const_int(d->operand(1), c)) idx_op = d->operand(0);
            else if (bce_get_const_int(d->operand(0), c)) idx_op = d->operand(1);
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
                    bce_get_const_int(inner->operand(1), sc) && sc == shift &&
                    canonicalize(inner->operand(0), bb) == cbl) {
                    return true;
                }
            }
            int64_t sc = 0;
            if ((d->opcode() == Opcode::lshr || d->opcode() == Opcode::ashr) &&
                d->type() == shifted_type &&
                bce_get_const_int(d->operand(1), sc) && sc == shift &&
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
            if (f.rhs && f.rhs->is_instruction()) {
                const Instruction* rd = f.rhs->defining_instruction();
                int64_t sc = 0;
                if ((rd->opcode() == Opcode::lshr || rd->opcode() == Opcode::ashr) &&
                    rd->type() == shifted_type &&
                    bce_get_const_int(rd->operand(1), sc) && sc == shift &&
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
        if (bce_get_const_int(raw_y, yc)) y = raw_y;

        for (auto it = facts_.rbegin(); it != facts_.rend(); ++it) {
            int64_t f_rc = 0;
            Fact f = *it;
            if (bce_get_const_int(raw_y, yc) && bce_get_const_int(f.rhs, f_rc) && yc == f_rc) {
                f.rhs = y;
            }
            if (auto outcome = implied_by(f, check_op, x, y, both_non_negative)) {
                if (out_witness) *out_witness = it->witness;
                return outcome;
            }
        }

        auto check_pred = predicate_of(check_op);
        if (!check_pred) return std::nullopt;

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

        if (!partitions_.empty()) {
            auto check_partition = [&](const Value* target, bool& known_is_num, uint64_t& known_tag,
                                       const Value*& wit) -> bool {
                const Value* root = nanbox_partition_root(canonicalize(target, bb));
                for (auto it = partitions_.rbegin(); it != partitions_.rend(); ++it) {
                    if (it->root == root) {
                        known_is_num = it->is_number;
                        known_tag = it->tag;
                        wit = it->witness;
                        return true;
                    }
                }
                return false;
            };
            const Value* pval = nullptr;
            uint64_t qtag = 0;
            bool qnum = false;
            bool knum = false;
            uint64_t ktag = 0;
            const Value* wit = nullptr;
            if (match_nanbox_tag_check(check_op, raw_x, raw_y, pval, qtag) &&
                check_partition(pval, knum, ktag, wit)) {
                if (out_witness) *out_witness = wit;
                if (knum) return false;
                return ktag == qtag;
            }
            if (match_nanbox_number_check(check_op, raw_x, raw_y, pval, qnum) &&
                check_partition(pval, knum, ktag, wit)) {
                if (out_witness) *out_witness = wit;
                return knum == qnum;
            }
            if (check_op == Opcode::eq || check_op == Opcode::ne) {
                int64_t kc = 0;
                const Value* vside = nullptr;
                if (bce_get_const_int(raw_y, kc)) vside = raw_x;
                else if (bce_get_const_int(raw_x, kc)) vside = raw_y;
                if (vside && check_partition(vside, knum, ktag, wit)) {
                    const uint64_t ku = static_cast<uint64_t>(kc);
                    const bool in_num = ku <= kNanBoxNumberMax;
                    const bool disjoint = knum ? !in_num
                                               : (in_num || ((ku & ~kNanBoxPayloadMask) != ktag));
                    if (disjoint) {
                        if (out_witness) *out_witness = wit;
                        return check_op == Opcode::ne;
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
            if (cur->opcode() == Opcode::load && cur->offset() >= 0 && cur->offset() <= kMaxCanonLoadOffset) {
                push_load(cur);
            } else if (cur->produces_value() &&
                       (cur->opcode() == Opcode::lshr || cur->opcode() == Opcode::ashr ||
                        cur->opcode() == Opcode::shl || cur->opcode() == Opcode::add ||
                        cur->opcode() == Opcode::sub || cur->opcode() == Opcode::mul ||
                        cur->opcode() == Opcode::and_ || cur->opcode() == Opcode::xor_)) {
                const Value* c0 = cur->operand_count() >= 1 ? canonicalize(cur->operand(0), bb) : nullptr;
                const Value* c1 = cur->operand_count() >= 2 ? canonicalize(cur->operand(1), bb) : nullptr;
                push_expr({cur->opcode(), cur->type(), c0, c1, cur->imm_i64(), cur->result()});
            } else if (cur->opcode() == Opcode::guard) {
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
            const Instruction* cmp = bce_as_int_comparison(cur->result());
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
            replace_uses_fast(cur->result(), folded);
            if (opts_.stats) opts_.stats->checks_implied++;
            changed_ = true;
        }
    }

    const Known* known_value(const Value* v) const {
        for (auto it = known_.rbegin(); it != known_.rend(); ++it) {
            if (it->value == v) return &*it;
        }
        return nullptr;
    }

    bool fold_known_bool(Instruction* cur) {
        if (known_.empty() || cur->operand_count() != 2 || !cur->produces_value()) return false;
        const Opcode op = cur->opcode();
        if ((op != Opcode::and_ && op != Opcode::or_) || cur->type() != Type::i32() || !bce_is_bool_expr(cur->result())) {
            return false;
        }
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
        replace_uses_fast(cur->result(), folded);
        if (opts_.stats) opts_.stats->checks_implied++;
        changed_ = true;
        return true;
    }

    void replace_uses_fast(const Value* old_val, Value* new_val) {
        if (!old_val || !new_val || old_val == new_val) return;
        if (!users_built_) {
            users_built_ = true;
            users_.clear();
            users_.reserve(fn_.current_next_value_id());
            for (BasicBlock* bb : fn_.blocks()) {
                if (!bb) continue;
                for (Instruction* inst : *bb) {
                    if (!inst) continue;
                    for_each_use(*inst, [&](const Value* v) {
                        if (!v) return;
                        auto& list = users_[v];
                        if (list.empty() || list.back() != inst) list.push_back(inst);
                    });
                }
            }
        }
        if (auto* list = users_.find(old_val)) {
            for (Instruction* inst : *list) {
                if (inst) replace_uses_in(*inst, old_val, new_val);
            }
            list->clear();
        }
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
    static constexpr size_t kNone = SIZE_MAX;
    void push_load(const Instruction* l) {
        const size_t idx = dom_loads_.size();
        auto [it, inserted] = load_index_.emplace(load_key(l), idx);
        prev_load_.push_back(inserted ? kNone : it->second);
        it->second = idx;
        dom_loads_.push_back(l);
    }
    void push_expr(const DomExpr& e) {
        const size_t idx = dom_exprs_.size();
        auto [it, inserted] = expr_index_.emplace(ExprKey{e.op, e.type, e.op0}, idx);
        prev_expr_.push_back(inserted ? kNone : it->second);
        it->second = idx;
        dom_exprs_.push_back(e);
    }
    void truncate_loads(size_t n) {
        while (dom_loads_.size() > n) {
            const size_t idx = dom_loads_.size() - 1;
            auto it = load_index_.find(load_key(dom_loads_[idx]));
            it->second = prev_load_[idx];
            prev_load_.pop_back();
            dom_loads_.pop_back();
        }
    }
    void truncate_exprs(size_t n) {
        while (dom_exprs_.size() > n) {
            const size_t idx = dom_exprs_.size() - 1;
            const DomExpr& e = dom_exprs_[idx];
            auto it = expr_index_.find(ExprKey{e.op, e.type, e.op0});
            it->second = prev_expr_[idx];
            prev_expr_.pop_back();
            dom_exprs_.pop_back();
        }
    }
    struct PartitionFact {
        const Value* root;
        bool is_number;
        uint64_t tag;
        const Value* witness;
    };
    std::vector<PartitionFact> partitions_;
    mutable std::optional<MemorySSA> mssa_;
    std::unordered_map<uint64_t, size_t> load_index_;
    std::vector<size_t> prev_load_;
    std::unordered_map<ExprKey, size_t, ExprKeyHash> expr_index_;
    std::vector<size_t> prev_expr_;
    std::vector<const Instruction*> non_call_writers_;
    bool has_calls_ = false;
    mutable bool calls_built_ = false;
    mutable std::unordered_map<const BasicBlock*, std::vector<const Instruction*>> calls_in_block_;
    bool users_built_ = false;
    DenseIdMap<Value, std::vector<Instruction*>> users_;

    struct CanonSlot {
        CanonKey key{nullptr, nullptr, 0};
        const Value* val = nullptr;
        uint32_t gen = 0;
    };
    mutable std::array<CanonSlot, 256> canon_memo_{};
    mutable uint32_t canon_gen_ = 1;
    mutable std::unordered_map<std::pair<const Instruction*, const Instruction*>, bool, PairHash> preserved_memo_;
    mutable int canon_budget_ = 0;
};

} // namespace

bool bce_is_bool_expr(const Value* v, int depth) {
    if (!v || !v->is_instruction() || depth > 6) return false;
    if (bce_as_int_comparison(v)) return true;
    int64_t c = 0;
    if (bce_get_const_int(v, c)) return c == 0 || c == 1;
    const Instruction* d = v->defining_instruction();
    if (!d || (d->opcode() != Opcode::and_ && d->opcode() != Opcode::or_) || d->operand_count() != 2) return false;
    return bce_is_bool_expr(d->operand(0), depth + 1) && bce_is_bool_expr(d->operand(1), depth + 1);
}

bool run_implied_check_folder(
    Function& fn,
    Module& mod,
    const DominatorTree& dom,
    const LoopAnalysis& loops,
    const RangeAnalysis& ra,
    const AliasAnalysis& aa,
    const RangeAnalysisOptions& opts,
    std::unordered_map<const Value*, GuardElimCert>& pending_certs
) {
    return ImpliedCheckFolder(fn, mod, dom, loops, ra, aa, opts, pending_certs).run();
}

} // namespace brass::detail
