#include "carry_stored_element.hpp"
#include "counted_affine.hpp"
#include "ir_clone.hpp"
#include <brass/mir/alias_analysis.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/mir/uses.hpp>
#include <brass/mir/verifier.hpp>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Promotes loop-invariant element accumulators (`acc[inv] += ...`) and
// loop-invariant array loads (`mass[inv]`) out of counted loops into header
// block parameters (registers).
//
// Soundness:
// - Other accesses to the same base are proven disjoint either statically
//   (constant non-zero offset difference, e.g. `i3` vs `i3 + 1`) or via affine
//   inequality (`ma(init) - la >= 1` with `ma.iv_coef > 0`, e.g. `j * 3` vs
//   `i * 3 + 2` for `j >= i + 1`) backed by a preheader no-wrap check.
// - Accesses to other bases of the same alias class are guarded by an O(1)
//   unsigned byte-range disjointness check in the preheader's guard block
//   (falling back to the unmodified loop if buffers alias or indices wrap).
// - On every cold interrupt-poll latch, promoted accumulators are flushed to
//   memory before the poll call and reloaded afterward from the rematerialized
//   base pointer; on loop exit, they are written back once to memory.
namespace brass {

namespace {

using counted_affine::Affine;
using counted_affine::Counted;

constexpr int kMaxPromoteRounds = 16;
constexpr int kMaxExpandDepth = 6;

bool is_tls_load(const Instruction* inst) {
    if (!inst || inst->opcode() != Opcode::load || inst->operand_count() < 1) return false;
    const Value* ptr = inst->operand(0);
    if (!ptr || !ptr->is_instruction()) return false;
    const Instruction* def = ptr->defining_instruction();
    return def && def->opcode() == Opcode::pinned_tls_read;
}

bool is_mem_read(Opcode op) {
    return op == Opcode::load || op == Opcode::load_indexed || op == Opcode::vload;
}

bool is_mem_write(Opcode op) {
    return op == Opcode::store || op == Opcode::store_indexed || op == Opcode::vstore || is_atomic(op);
}

bool is_pure_op(Opcode op) {
    switch (op) {
        case Opcode::iconst_i32: case Opcode::iconst_i64:
        case Opcode::add: case Opcode::sub: case Opcode::mul: case Opcode::shl:
        case Opcode::zext_i64: case Opcode::sext_i64: case Opcode::trunc_i32:
            return true;
        default:
            return false;
    }
}

bool supported_elem_type(Type t) {
    return t == Type::i32() || t == Type::i64() || t == Type::f32() || t == Type::f64();
}

bool const_int(const Value* v, int64_t& out) {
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

// Expand an integer expression into an affine form of `iv` AND outer-scope
// values (recursing through pure add/sub/mul/shl even outside the loop so
// `i * 3 + 1` and `(i + 1) * 3` normalize onto the same base term `i`).
bool expand_affine_raw(Value* v, const Value* iv, Affine& out, bool is_i32, int depth) {
    out = Affine{};
    if (!v || depth > kMaxExpandDepth) return false;
    if (v == iv) {
        out.iv_coef = 1;
        return true;
    }
    int64_t k = 0;
    if (const_int(v, k)) {
        out.c = k;
        return true;
    }
    if (v->is_instruction()) {
        Instruction* d = v->defining_instruction();
        if (d && (d->opcode() == Opcode::add || d->opcode() == Opcode::sub) && d->operand_count() == 2) {
            Affine a, b;
            if (expand_affine_raw(d->operand(0), iv, a, is_i32, depth + 1) &&
                expand_affine_raw(d->operand(1), iv, b, is_i32, depth + 1)) {
                out = a;
                if (out.plus(b, d->opcode() == Opcode::add ? 1 : -1)) return true;
            }
        } else if (d && d->opcode() == Opcode::mul && d->operand_count() == 2) {
            int64_t factor = 0;
            Value* other = nullptr;
            if (const_int(d->operand(1), factor)) other = d->operand(0);
            else if (const_int(d->operand(0), factor)) other = d->operand(1);
            if (other && factor != 0 && std::abs(factor) <= counted_affine::kMaxCoef) {
                Affine a;
                if (expand_affine_raw(other, iv, a, is_i32, depth + 1) && a.scale(factor)) {
                    out = a;
                    return true;
                }
            }
        } else if (d && d->opcode() == Opcode::shl && d->operand_count() == 2) {
            int64_t sh = 0;
            if (const_int(d->operand(1), sh) && sh >= 0 && sh <= 6) {
                Affine a;
                if (expand_affine_raw(d->operand(0), iv, a, is_i32, depth + 1) && a.scale(int64_t{1} << sh)) {
                    out = a;
                    return true;
                }
            }
        } else if (!is_i32 && d && d->opcode() == Opcode::sext_i64 && d->operand_count() == 1 &&
                   d->operand(0)->type() == Type::i32()) {
            return expand_affine_raw(d->operand(0), iv, out, true, depth + 1);
        }
    }
    if ((is_i32 && v->type() == Type::i32()) || (!is_i32 && v->type() == Type::i64())) {
        return out.add_term(v, 1);
    }
    return false;
}

bool match_expanded_index(Value* idx, const Value* iv, Affine& out, bool& narrow) {
    if (!idx) return false;
    Instruction* d = idx->is_instruction() ? idx->defining_instruction() : nullptr;
    if (d && d->opcode() == Opcode::zext_i64 && d->operand_count() == 1 && d->operand(0)->type() == Type::i32()) {
        narrow = true;
        return expand_affine_raw(d->operand(0), iv, out, /*is_i32=*/true, 0);
    }
    narrow = false;
    return expand_affine_raw(idx, iv, out, /*is_i32=*/false, 0);
}

Value* entry_value_of(const LoopInfo& loop, BasicBlock* preheader, Value* v) {
    BasicBlock* header = loop.header();
    if (!v) return nullptr;
    if (v->is_block_param() && v->defining_block() == header) {
        Value* found = nullptr;
        for_each_edge(*preheader->terminator(), [&](const BranchTarget& bt) {
            if (bt.block == header && v->param_index() < bt.args.size()) {
                found = bt.args[v->param_index()];
            }
        });
        return found;
    }
    return loop.is_loop_invariant(v) ? v : nullptr;
}

Value* latch_value_of(const LoopInfo& loop, BasicBlock* latch, Value* v) {
    BasicBlock* header = loop.header();
    if (!v) return nullptr;
    if (!v->is_block_param() || v->defining_block() != header) {
        return loop.is_loop_invariant(v) ? v : nullptr;
    }
    const size_t idx = v->param_index();
    Value* found = nullptr;
    for_each_edge(*latch->terminator(), [&](const BranchTarget& bt) {
        if (bt.block == header && idx < bt.args.size()) found = bt.args[idx];
    });
    return found;
}

bool can_materialize_at(const Value* v, const BasicBlock* target, const BasicBlock* preheader,
                        const DominatorTree& dom, int depth = 0) {
    if (!v || depth > kMaxExpandDepth) return false;
    if (v->is_block_param()) {
        return dom.dominates(v->defining_block(), target);
    }
    if (!v->is_instruction()) return false;
    const Instruction* def = v->defining_instruction();
    if (!def || !def->parent()) return false;
    if (dom.dominates(def->parent(), target) && def->parent() != target) return true;
    if (def->parent() == target) return true;
    if (def->parent() == preheader && is_pure_op(def->opcode())) {
        for (size_t i = 0; i < def->operand_count(); ++i) {
            if (!can_materialize_at(def->operand(i), target, preheader, dom, depth + 1)) return false;
        }
        return true;
    }
    return false;
}

Value* materialize_at_guard(Builder& b, Value* v, const BasicBlock* guard_bb, const BasicBlock* preheader,
                            const DominatorTree& dom, std::unordered_map<Value*, Value*>& memo) {
    if (!v) return nullptr;
    if (auto it = memo.find(v); it != memo.end()) return it->second;
    if (v->is_block_param()) return v;
    Instruction* def = v->defining_instruction();
    if (!def || def->parent() != preheader) return v;
    Value* res = nullptr;
    switch (def->opcode()) {
        case Opcode::iconst_i32: res = b.build_iconst_i32(def->imm_i32()); break;
        case Opcode::iconst_i64: res = b.build_iconst_i64(def->imm_i64()); break;
        case Opcode::zext_i64:
            res = b.build_zext_i64(materialize_at_guard(b, def->operand(0), guard_bb, preheader, dom, memo));
            break;
        case Opcode::sext_i64:
            res = b.build_sext_i64(materialize_at_guard(b, def->operand(0), guard_bb, preheader, dom, memo));
            break;
        case Opcode::trunc_i32:
            res = b.build_trunc_i32(materialize_at_guard(b, def->operand(0), guard_bb, preheader, dom, memo));
            break;
        case Opcode::add:
            res = b.build_add(materialize_at_guard(b, def->operand(0), guard_bb, preheader, dom, memo),
                              materialize_at_guard(b, def->operand(1), guard_bb, preheader, dom, memo));
            break;
        case Opcode::sub:
            res = b.build_sub(materialize_at_guard(b, def->operand(0), guard_bb, preheader, dom, memo),
                              materialize_at_guard(b, def->operand(1), guard_bb, preheader, dom, memo));
            break;
        case Opcode::mul:
            res = b.build_mul(materialize_at_guard(b, def->operand(0), guard_bb, preheader, dom, memo),
                              materialize_at_guard(b, def->operand(1), guard_bb, preheader, dom, memo));
            break;
        case Opcode::shl:
            res = b.build_shl(materialize_at_guard(b, def->operand(0), guard_bb, preheader, dom, memo),
                              materialize_at_guard(b, def->operand(1), guard_bb, preheader, dom, memo));
            break;
        default:
            return v;
    }
    memo[v] = res;
    return res;
}

Value* emit_affine_i64(Builder& b, const Affine& a, Value* iv_i64, const BasicBlock* guard_bb,
                       const BasicBlock* preheader, const DominatorTree& dom,
                       std::unordered_map<Value*, Value*>& memo) {
    Value* sum = b.build_iconst_i64(a.c);
    for (const auto& [t, coef] : a.terms) {
        if (coef == 0) continue;
        Value* tv = materialize_at_guard(b, t, guard_bb, preheader, dom, memo);
        if (tv->type() == Type::i32()) tv = b.build_sext_i64(tv);
        Value* term = coef == 1 ? tv : b.build_mul(tv, b.build_iconst_i64(coef));
        sum = b.build_add(sum, term);
    }
    if (a.iv_coef != 0) {
        Value* term = a.iv_coef == 1 ? iv_i64 : b.build_mul(iv_i64, b.build_iconst_i64(a.iv_coef));
        sum = b.build_add(sum, term);
    }
    return sum;
}

struct LoopShape {
    BasicBlock* header = nullptr;
    BasicBlock* preheader = nullptr;
    BasicBlock* guard_bb = nullptr;  // optional br_if guard -> (preheader, fallback)
    bool preheader_on_true = true;
    BasicBlock* body = nullptr;
    BasicBlock* exit = nullptr;
    std::vector<BasicBlock*> polls;
    Counted cl;
};

bool analyze_loop_shape(LoopInfo& loop, BasicBlock* preheader, const DominatorTree& dom, LoopShape& out) {
    out = LoopShape{};
    out.header = loop.header();
    out.preheader = preheader;
    if (!out.header || out.header->is_cold() || !preheader || !loop.sub_loops().empty()) return false;
    if (!counted_affine::counted_loop(loop, preheader, out.cl, /*allow_i32=*/true)) return false;

    Instruction* hterm = out.header->terminator();
    if (!hterm || hterm->opcode() != Opcode::br_if) return false;
    BasicBlock* t_bb = hterm->true_target().block;
    BasicBlock* f_bb = hterm->false_target().block;
    if (loop.contains(t_bb) && !loop.contains(f_bb)) {
        out.body = t_bb;
        out.exit = f_bb;
    } else if (loop.contains(f_bb) && !loop.contains(t_bb)) {
        out.body = f_bb;
        out.exit = t_bb;
    } else {
        return false;
    }
    if (!out.body || out.body == out.header || !out.exit) return false;

    // Header must have only loop latches + preheader as predecessors.
    for (BasicBlock* pred : out.header->predecessors()) {
        if (pred != preheader && !loop.contains(pred)) return false;
    }

    // Body may branch only to header or to single-predecessor poll blocks that
    // jump straight back to header. No side exits out of the loop from body.
    Instruction* bterm = out.body->terminator();
    if (!bterm || (bterm->opcode() != Opcode::br && bterm->opcode() != Opcode::br_if)) return false;
    bool body_hits_header = false;
    bool ok_edges = true;
    for_each_edge(*bterm, [&](const BranchTarget& bt) {
        if (bt.block == out.header) {
            body_hits_header = true;
        } else if (loop.contains(bt.block) && bt.block != out.body) {
            BasicBlock* p = bt.block;
            if (p->predecessors().size() == 1 && p->predecessors()[0] == out.body && p->terminator() &&
                p->terminator()->opcode() == Opcode::br && p->terminator()->branch_target().block == out.header) {
                if (std::find(out.polls.begin(), out.polls.end(), p) == out.polls.end()) out.polls.push_back(p);
            } else {
                ok_edges = false;
            }
        } else {
            ok_edges = false;
        }
    });
    if (!ok_edges || !body_hits_header) return false;
    if (loop.blocks().size() != 2 + out.polls.size()) return false;

    // Body must contain no calls, invokes, guards, or non-indexed stores.
    for (Instruction* inst : *out.body) {
        if (!inst || inst == bterm) continue;
        const Opcode op = inst->opcode();
        if (is_call(op) || op == Opcode::invoke || op == Opcode::guard || op == Opcode::throw_ ||
            op == Opcode::store || op == Opcode::vstore || op == Opcode::alloca_) {
            return false;
        }
        if (op == Opcode::load && !is_tls_load(inst)) return false;
    }

    // Detect `guard_bb -> br_if ok, preheader, fallback` (as emitted by
    // range_check_version), checking that preheader has only pure ops.
    if (preheader->predecessors().size() == 1) {
        BasicBlock* g = preheader->predecessors()[0];
        Instruction* gterm = g ? g->terminator() : nullptr;
        if (g && g != preheader && !loop.contains(g) && gterm && gterm->opcode() == Opcode::br_if) {
            bool pure_ph = true;
            for (Instruction* inst : *preheader) {
                if (!inst || inst == preheader->terminator()) continue;
                const Opcode op = inst->opcode();
                if (!is_pure_op(op) && op != Opcode::load_indexed && op != Opcode::load) {
                    pure_ph = false;
                    break;
                }
            }
            if (pure_ph) {
                if (gterm->true_target().block == preheader && gterm->false_target().block != preheader) {
                    out.guard_bb = g;
                    out.preheader_on_true = true;
                } else if (gterm->false_target().block == preheader && gterm->true_target().block != preheader) {
                    out.guard_bb = g;
                    out.preheader_on_true = false;
                }
            }
        }
    }
    (void)dom;
    return true;
}

struct DisjointCheck {
    enum class Kind { SameBaseNoWrap, OtherBaseRange };
    Kind kind = Kind::SameBaseNoWrap;
    Value* other_entry_base = nullptr;
    Affine ma;
    bool narrow = false;
    uint8_t scale = 0;
    int32_t offset = 0;
    uint64_t size = 0;
};

struct Candidate {
    bool is_accum = false;  // true = load+store accumulator, false = read-only invariant load
    Value* base = nullptr;
    Value* entry_base = nullptr;
    Value* inv_idx = nullptr;
    Affine la;
    bool narrow = false;
    Type mem_type = Type::void_type();
    uint8_t scale = 0;
    int32_t offset = 0;
    uint8_t alias_class = 0;
    std::vector<DisjointCheck> dyn_checks;
};

bool same_access_key(const Instruction* inst, const Candidate& c) {
    return inst && inst->operand(0) == c.base && inst->operand(1) == c.inv_idx &&
           inst->memory_type() == c.mem_type && inst->scale() == c.scale && inst->offset() == c.offset;
}

bool check_candidate_disjoint(const LoopInfo& loop, const LoopShape& ls, const DominatorTree& dom,
                              const AliasAnalysis& aa, const Instruction* ref_inst, Candidate& cand) {
    // All terms in `la` and `entry_base` / `inv_idx` must be available at guard_bb
    // whenever dynamic checks are needed.
    auto affine_available_at_guard = [&](const Affine& a) {
        if (!ls.guard_bb) return false;
        if (a.iv_scale) return false;
        for (const auto& [t, coef] : a.terms) {
            if (coef != 0 && !can_materialize_at(t, ls.guard_bb, ls.preheader, dom)) return false;
        }
        return true;
    };

    Affine init_aff;
    const bool have_init_aff =
        expand_affine_raw(ls.cl.init, nullptr, init_aff, ls.cl.init->type() == Type::i32(), 0) &&
        init_aff.is_invariant();

    for (Instruction* m : *ls.body) {
        if (!m || is_tls_load(m)) continue;
        const Opcode op = m->opcode();
        const bool reads = is_mem_read(op);
        const bool writes = is_mem_write(op);
        if (!reads && !writes) continue;
        // For read-only invariant loads, only writes can clobber.
        if (!cand.is_accum && !writes) continue;
        // Matching accesses to the candidate itself are rewritten.
        if ((op == Opcode::load_indexed || op == Opcode::store_indexed) && same_access_key(m, cand)) continue;

        const bool clobber =
            (cand.is_accum && aa.can_clobber(ref_inst, m)) || (writes && aa.can_clobber(m, ref_inst));
        if (!clobber) continue;

        if (op != Opcode::load_indexed && op != Opcode::store_indexed) return false;

        Affine ma;
        bool m_narrow = false;
        if (!match_expanded_index(m->operand(1), ls.cl.iv, ma, m_narrow) || ma.iv_scale) return false;

        if (m->operand(0) == cand.base && m->memory_type() == cand.mem_type &&
            m->scale() == cand.scale && m->offset() == cand.offset && m_narrow == cand.narrow) {
            auto all_zero_terms = [](const Affine& x) {
                for (const auto& t : x.terms) {
                    if (t.second != 0) return false;
                }
                return true;
            };
            if (ma.is_invariant()) {
                Affine diff = ma;
                if (diff.plus(cand.la, -1) && all_zero_terms(diff) && !diff.iv_scale && diff.iv_coef == 0) {
                    const bool nonzero = cand.narrow ? (static_cast<uint32_t>(diff.c) != 0) : (diff.c != 0);
                    if (nonzero) continue;  // statically disjoint!
                }
                return false;
            }
            if (ma.iv_coef > 0 && have_init_aff && cand.narrow) {
                Affine ma_at_init = ma;
                ma_at_init.iv_coef = 0;
                Affine scaled_init = init_aff;
                if (scaled_init.scale(ma.iv_coef) && ma_at_init.plus(scaled_init, 1)) {
                    Affine diff = ma_at_init;
                    if (diff.plus(cand.la, -1) && all_zero_terms(diff) && !diff.iv_scale && diff.iv_coef == 0 &&
                        diff.c >= 1) {
                        if (!ls.guard_bb || !affine_available_at_guard(cand.la) || !affine_available_at_guard(ma)) {
                            return false;
                        }
                        DisjointCheck dc;
                        dc.kind = DisjointCheck::Kind::SameBaseNoWrap;
                        dc.ma = ma;
                        dc.narrow = m_narrow;
                        cand.dyn_checks.push_back(std::move(dc));
                        continue;
                    }
                }
            }
            return false;
        }

        // Different base pointer of the same alias class: emit O(1) byte-range
        // disjointness check in guard_bb.
        if (m->operand(0) != cand.base && ls.guard_bb && ma.iv_coef >= 0 && m_narrow) {
            Value* other_entry = entry_value_of(loop, ls.preheader, m->operand(0));
            if (!other_entry || !can_materialize_at(other_entry, ls.guard_bb, ls.preheader, dom)) return false;
            if (!affine_available_at_guard(ma)) return false;
            DisjointCheck dc;
            dc.kind = DisjointCheck::Kind::OtherBaseRange;
            dc.other_entry_base = other_entry;
            dc.ma = ma;
            dc.narrow = m_narrow;
            dc.scale = m->scale();
            dc.offset = m->offset();
            dc.size = static_cast<uint64_t>(m->memory_type().size_in_bytes());
            cand.dyn_checks.push_back(std::move(dc));
            continue;
        }
        return false;
    }

    if (!cand.dyn_checks.empty() || true) {
        // Right now require guard_bb so we have a safe zero-duplication fallback
        // for `init <= last` and all dynamic disjointness/no-wrap checks.
        if (!ls.guard_bb) return false;
        if (!can_materialize_at(cand.entry_base, ls.guard_bb, ls.preheader, dom) ||
            !can_materialize_at(cand.inv_idx, ls.guard_bb, ls.preheader, dom) ||
            !can_materialize_at(ls.cl.init, ls.guard_bb, ls.preheader, dom) ||
            !can_materialize_at(ls.cl.last, ls.guard_bb, ls.preheader, dom)) {
            return false;
        }
    }
    return true;
}

bool find_candidate(const LoopInfo& loop, const LoopShape& ls, const DominatorTree& dom, const AliasAnalysis& aa,
                    Candidate& out) {
    // Pass 1: look for invariant accumulators (load_indexed + store_indexed on same invariant index).
    for (Instruction* s : *ls.body) {
        if (!s || s->opcode() != Opcode::store_indexed || s->operand_count() < 3) continue;
        Value* base = s->operand(0);
        Value* idx = s->operand(1);
        Value* val = s->operand(2);
        const Type t = s->memory_type();
        if (!supported_elem_type(t) || !val || val->type() != t) continue;
        if (s->scale() != t.size_in_bytes()) continue;
        if (!loop.is_loop_invariant(idx)) continue;
        Value* entry_base = entry_value_of(loop, ls.preheader, base);
        if (!entry_base || latch_value_of(loop, ls.body, base) != base) continue;
        bool polls_ok = true;
        for (BasicBlock* p : ls.polls) {
            if (!latch_value_of(loop, p, base)) {
                polls_ok = false;
                break;
            }
        }
        if (!polls_ok) continue;

        Candidate cand;
        cand.is_accum = true;
        cand.base = base;
        cand.entry_base = entry_base;
        cand.inv_idx = idx;
        cand.mem_type = t;
        cand.scale = s->scale();
        cand.offset = s->offset();
        cand.alias_class = s->alias_class();
        if (!match_expanded_index(idx, ls.cl.iv, cand.la, cand.narrow) || !cand.la.is_invariant()) continue;

        // Require at least one matching load in body.
        bool has_load = false;
        for (Instruction* l : *ls.body) {
            if (l && l->opcode() == Opcode::load_indexed && same_access_key(l, cand) && l->type() == t) {
                has_load = true;
                break;
            }
        }
        if (!has_load) continue;
        if (!check_candidate_disjoint(loop, ls, dom, aa, s, cand)) continue;
        out = std::move(cand);
        return true;
    }

    // Pass 2: look for read-only loop-invariant load_indexed (e.g. `mass[i]`).
    for (Instruction* l : *ls.body) {
        if (!l || l->opcode() != Opcode::load_indexed || l->operand_count() < 2) continue;
        Value* base = l->operand(0);
        Value* idx = l->operand(1);
        const Type t = l->memory_type();
        if (!supported_elem_type(t) || l->type() != t || l->scale() != t.size_in_bytes()) continue;
        if (!loop.is_loop_invariant(idx)) continue;
        Value* entry_base = entry_value_of(loop, ls.preheader, base);
        if (!entry_base || latch_value_of(loop, ls.body, base) != base) continue;
        bool polls_ok = true;
        for (BasicBlock* p : ls.polls) {
            if (!latch_value_of(loop, p, base)) {
                polls_ok = false;
                break;
            }
        }
        if (!polls_ok) continue;

        Candidate cand;
        cand.is_accum = false;
        cand.base = base;
        cand.entry_base = entry_base;
        cand.inv_idx = idx;
        cand.mem_type = t;
        cand.scale = l->scale();
        cand.offset = l->offset();
        cand.alias_class = l->alias_class();
        if (!match_expanded_index(idx, ls.cl.iv, cand.la, cand.narrow) || !cand.la.is_invariant()) continue;
        if (!check_candidate_disjoint(loop, ls, dom, aa, l, cand)) continue;
        out = std::move(cand);
        return true;
    }
    return false;
}

bool apply_promotion(Function& fn, const LoopInfo& loop, const LoopShape& ls, const DominatorTree& dom,
                     const Candidate& cand) {
    Builder b(*fn.parent());
    b.set_function(&fn);

    // 1. Add runtime preconditions (`init <= last` plus any no-wrap /
    //    range-disjointness checks) into `guard_bb`'s br_if condition so
    //    the loop executes >= 1 time and all non-aliasing assumptions hold.
    Instruction* gterm = ls.guard_bb->terminator();
    b.position_before(gterm);
    std::unordered_map<Value*, Value*> memo;

    Value* init_g = materialize_at_guard(b, ls.cl.init, ls.guard_bb, ls.preheader, dom, memo);
    Value* last_g = materialize_at_guard(b, ls.cl.last, ls.guard_bb, ls.preheader, dom, memo);
    Value* init_i64 = init_g->type() == Type::i32() ? b.build_sext_i64(init_g) : init_g;
    Value* lim_i64 = last_g->type() == Type::i32() ? b.build_sext_i64(last_g) : last_g;
    Value* last_i64 = ls.cl.inclusive ? lim_i64 : b.build_sub(lim_i64, b.build_iconst_i64(1));

    // Loop must run at least once (and `lim - 1` must not underflow INT64_MIN).
    Value* extra = ls.cl.inclusive ? b.build_sle(init_i64, lim_i64) : b.build_slt(init_i64, lim_i64);

    Value* inv_base_g = materialize_at_guard(b, cand.entry_base, ls.guard_bb, ls.preheader, dom, memo);
    Value* inv_idx_g = materialize_at_guard(b, cand.inv_idx, ls.guard_bb, ls.preheader, dom, memo);
    Value* inv_lo = b.build_add(inv_base_g, b.build_mul(inv_idx_g, b.build_iconst_i64(cand.scale)));
    if (cand.offset != 0) inv_lo = b.build_add(inv_lo, b.build_iconst_i64(cand.offset));
    const int64_t inv_size = static_cast<int64_t>(cand.mem_type.size_in_bytes());
    Value* inv_hi = b.build_add(inv_lo, b.build_iconst_i64(inv_size));

    Value* la_val = nullptr;
    Value* zero64 = b.build_iconst_i64(0);
    Value* max32 = b.build_iconst_i64(INT32_MAX);
    bool checked_inv_ptr_nowrap = false;

    for (const DisjointCheck& dc : cand.dyn_checks) {
        if (dc.kind == DisjointCheck::Kind::SameBaseNoWrap) {
            if (!la_val) la_val = emit_affine_i64(b, cand.la, init_i64, ls.guard_bb, ls.preheader, dom, memo);
            Value* ma_init = emit_affine_i64(b, dc.ma, init_i64, ls.guard_bb, ls.preheader, dom, memo);
            Value* ma_last = emit_affine_i64(b, dc.ma, last_i64, ls.guard_bb, ls.preheader, dom, memo);
            Value* c1 = b.build_sge(la_val, zero64);
            Value* c2 = b.build_sgt(ma_init, la_val);
            Value* c3 = b.build_sle(ma_last, max32);
            extra = b.build_and(extra, b.build_and(c1, b.build_and(c2, c3)));
        } else {
            if (!checked_inv_ptr_nowrap) {
                extra = b.build_and(extra, b.build_ule(inv_lo, inv_hi));
                checked_inv_ptr_nowrap = true;
            }
            Value* ob_g = materialize_at_guard(b, dc.other_entry_base, ls.guard_bb, ls.preheader, dom, memo);
            Value* omin_idx = emit_affine_i64(b, dc.ma, init_i64, ls.guard_bb, ls.preheader, dom, memo);
            Value* omax_idx = emit_affine_i64(b, dc.ma, last_i64, ls.guard_bb, ls.preheader, dom, memo);
            Value* idx_ok = b.build_and(b.build_sge(omin_idx, zero64), b.build_sle(omax_idx, max32));
            Value* o_lo = b.build_add(ob_g, b.build_mul(omin_idx, b.build_iconst_i64(dc.scale)));
            Value* o_hi = b.build_add(ob_g, b.build_mul(omax_idx, b.build_iconst_i64(dc.scale)));
            if (dc.offset != 0) {
                Value* offv = b.build_iconst_i64(dc.offset);
                o_lo = b.build_add(o_lo, offv);
                o_hi = b.build_add(o_hi, offv);
            }
            o_hi = b.build_add(o_hi, b.build_iconst_i64(static_cast<int64_t>(dc.size)));
            Value* no_wrap = b.build_ule(o_lo, o_hi);
            Value* disj = b.build_or(b.build_ule(inv_hi, o_lo), b.build_ule(o_hi, inv_lo));
            extra = b.build_and(extra, b.build_and(idx_ok, b.build_and(no_wrap, disj)));
        }
    }

    Value* orig_cond = gterm->operand(0);
    Value* new_cond = ls.preheader_on_true
                          ? b.build_and(orig_cond, extra)
                          : b.build_or(orig_cond, b.build_xor(extra, b.build_iconst_i32(1)));
    gterm->set_operand(0, new_cond);

    // 2. Load the initial value in preheader and add a carried header param.
    b.position_before(ls.preheader->terminator());
    Value* init_val = b.build_load_indexed(cand.mem_type, cand.entry_base, cand.inv_idx, cand.scale, cand.offset);
    if (init_val->is_instruction()) init_val->defining_instruction()->set_alias_class(cand.alias_class);

    Value* carried = ir::new_block_param(fn, ls.header, cand.mem_type);
    for_each_edge(*ls.preheader->terminator(), [&](BranchTarget& bt) {
        if (bt.block == ls.header) bt.args.push_back(init_val);
    });

    // 3. Rewrite matching loads and stores inside body.
    Value* cur = carried;
    std::vector<Instruction*> to_remove;
    for (Instruction* inst : *ls.body) {
        if (!inst) continue;
        if (inst->opcode() == Opcode::load_indexed && same_access_key(inst, cand)) {
            replace_all_uses(fn, inst->result(), cur);
            to_remove.push_back(inst);
        } else if (cand.is_accum && inst->opcode() == Opcode::store_indexed && same_access_key(inst, cand)) {
            cur = inst->operand(2);
            to_remove.push_back(inst);
        }
    }
    for (Instruction* inst : to_remove) ls.body->remove_instruction(inst);

    // 4. Pass `cur` along body -> header backedge.
    for_each_edge(*ls.body->terminator(), [&](BranchTarget& bt) {
        if (bt.block == ls.header) bt.args.push_back(cur);
    });

    // 5. On every cold interrupt-poll latch: flush before poll call (if accum)
    //    and reload from post-poll rematerialized base before jumping to header.
    for (BasicBlock* poll : ls.polls) {
        if (cand.is_accum) {
            Instruction* first = poll->is_empty() ? nullptr : *poll->begin();
            if (first) b.position_before(first);
            else b.position_at_end(poll);
            Instruction* flush = b.build_store_indexed(cand.mem_type, cand.base, cand.inv_idx, cand.scale,
                                                       cand.offset, cur);
            flush->set_alias_class(cand.alias_class);
        }
        b.position_before(poll->terminator());
        Value* post_base = latch_value_of(loop, poll, cand.base);
        Value* reloaded = b.build_load_indexed(cand.mem_type, post_base, cand.inv_idx, cand.scale, cand.offset);
        if (reloaded->is_instruction()) reloaded->defining_instruction()->set_alias_class(cand.alias_class);
        for_each_edge(*poll->terminator(), [&](BranchTarget& bt) {
            if (bt.block == ls.header) bt.args.push_back(reloaded);
        });
    }

    // 6. On loop exit (header -> exit), insert a store-back block if accum.
    if (cand.is_accum) {
        BasicBlock* store_exit = ir::new_block(fn, std::string(ls.header->name()) + "_promo_exit");
        store_exit->set_cold(ls.exit->is_cold());
        b.position_at_end(store_exit);
        Instruction* st = b.build_store_indexed(cand.mem_type, cand.base, cand.inv_idx, cand.scale, cand.offset,
                                                carried);
        st->set_alias_class(cand.alias_class);
        Instruction* hterm = ls.header->terminator();
        BranchTarget& exit_bt = (hterm->true_target().block == ls.exit) ? hterm->true_target() : hterm->false_target();
        std::vector<Value*> exit_args = exit_bt.args;
        b.build_br(ls.exit, Span<Value* const>(exit_args.data(), exit_args.size()));
        exit_bt.block = store_exit;
        exit_bt.args.clear();
    }

    fn.rebuild_cfg_predecessors();
    return true;
}

// Local redundant load_indexed CSE in a single block after stores are promoted out.
bool local_cse_loads(Function& fn, BasicBlock* bb) {
    if (!bb) return false;
    AliasAnalysis aa(fn);
    std::vector<Instruction*> avail;
    std::vector<Instruction*> dead;
    for (Instruction* inst : *bb) {
        if (!inst) continue;
        const Opcode op = inst->opcode();
        if (op == Opcode::load_indexed && inst->operand_count() >= 2 && inst->result()) {
            Instruction* hit = nullptr;
            for (Instruction* prev : avail) {
                if (prev->operand(0) == inst->operand(0) && prev->operand(1) == inst->operand(1) &&
                    prev->memory_type() == inst->memory_type() && prev->scale() == inst->scale() &&
                    prev->offset() == inst->offset() && prev->type() == inst->type()) {
                    hit = prev;
                    break;
                }
            }
            if (hit) {
                replace_all_uses(fn, inst->result(), hit->result());
                dead.push_back(inst);
            } else {
                avail.push_back(inst);
            }
        } else if (is_mem_write(op) || is_call(op) || op == Opcode::invoke) {
            avail.erase(std::remove_if(avail.begin(), avail.end(),
                                       [&](const Instruction* l) { return aa.can_clobber(inst, l); }),
                        avail.end());
        }
    }
    for (Instruction* d : dead) bb->remove_instruction(d);
    return !dead.empty();
}

} // namespace

bool promote_invariant_elements(Function& fn) {
    if (!fn.parent() || fn.blocks().empty()) return false;
    bool changed = false;
    std::unordered_set<BasicBlock*> touched_bodies;
    std::unordered_set<BasicBlock*> used_fallbacks;
    for (int round = 0; round < kMaxPromoteRounds; ++round) {
        fn.rebuild_cfg_predecessors();
        DominatorTree dom(fn);
        LoopAnalysis loops(fn, dom);
        AliasAnalysis aa(fn);
        bool any = false;
        for (LoopInfo* loop : loops.post_order_loops()) {
            if (!loop || !loop->sub_loops().empty()) continue;
            if (used_fallbacks.count(loop->header())) continue;
            BasicBlock* preheader = loop->preheader();
            if (!preheader) {
                preheader = LoopAnalysis::ensure_preheader(fn, *loop);
                if (!preheader) continue;
                fn.rebuild_cfg_predecessors();
                dom = DominatorTree(fn);
            }
            if (used_fallbacks.count(preheader)) continue;
            LoopShape ls;
            if (!analyze_loop_shape(*loop, preheader, dom, ls)) continue;
            Candidate cand;
            if (!find_candidate(*loop, ls, dom, aa, cand)) continue;
            if (apply_promotion(fn, *loop, ls, dom, cand)) {
                touched_bodies.insert(ls.body);
                if (ls.guard_bb) {
                    Instruction* gterm = ls.guard_bb->terminator();
                    BasicBlock* fb = ls.preheader_on_true ? gterm->false_target().block : gterm->true_target().block;
                    used_fallbacks.insert(fb);
                }
                any = changed = true;
                break;
            }
        }
        if (!any) break;
    }
    if (changed) {
        for (BasicBlock* body : touched_bodies) local_cse_loads(fn, body);
    }
    return changed;
}

} // namespace brass
