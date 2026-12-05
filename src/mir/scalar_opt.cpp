#include <brass/mir/scalar_opt.hpp>
#include <brass/mir/alias_analysis.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/gc_refs.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <brass/mir/runtime_symbols.hpp>
#include <brass/mir/uses.hpp>
#include <brass/core/scratch_alloc.hpp>
#include "gc_remat.hpp"
#include "int_fold.hpp"
#include "number_bits.hpp"
#include "nanbox_fold.hpp"
#include <cmath>
#include <cstring>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brass {

namespace {

bool get_const_int(const Value* val, int64_t& out_val) {
    if (!val || !val->is_instruction()) return false;
    const Instruction* def = val->defining_instruction();
    if (!def) return false;
    if (def->opcode() == Opcode::iconst_i32) {
        out_val = static_cast<int64_t>(def->imm_i32());
        return true;
    }
    if (def->opcode() == Opcode::iconst_i64) {
        out_val = def->imm_i64();
        return true;
    }
    return false;
}

// The bits of a tagged value, read out of it: a tagged value is a GC root
// with a home in the frame, and each read of its bits is a load from there.
// A double made of such bits is an untracked copy, and turning the double
// back into bits (a move between registers) must not be answered with the
// earlier read: that would keep the read, and through GVN the root, live to
// the turn-back, across whatever calls lie between, where the double alone
// was. Front ends rebuild a boxed number from its double for that reason.
bool reads_tagged_bits(const Value* v) {
    const Instruction* def = v && v->is_instruction() ? v->defining_instruction() : nullptr;
    return def && def->opcode() == Opcode::bitcast_i64_tagged;
}

bool no_gc_between_in_block(const Instruction* from, const Instruction* to) noexcept {
    if (!from || !to || from->parent() != to->parent()) return false;
    for (const Instruction* it = from->next(); it; it = it->next()) {
        if (it == to) return true;
        if (may_trigger_gc(*it)) return false;
    }
    return false;
}

} // namespace

// Pure and safe to execute speculatively: LICM hoists these out of loops
// and CSE merges them.
bool is_pure_instruction(const Instruction* inst) {
    if (!inst) return false;
    // Pure, but tied to its block: hoisting or merging a derived gcref could
    // keep it live across a GC point (gc_refs.hpp).
    if (is_derived_gcref(inst->result())) return false;
    Opcode op = inst->opcode();
    switch (op) {
        case Opcode::iconst_i32: case Opcode::iconst_i64: case Opcode::fconst_f64:
        case Opcode::sext_i64: case Opcode::zext_i64: case Opcode::trunc_i32:
        case Opcode::fptosi_i32: case Opcode::fptosi_i64:
        case Opcode::sitofp_f64_i32: case Opcode::sitofp_f64_i64:
        case Opcode::ceil_f64: case Opcode::floor_f64:
        case Opcode::bitcast_i64_f64: case Opcode::bitcast_f64_i64: case Opcode::bitcast_tagged_i64:
        case Opcode::bitcast_i32_f32: case Opcode::bitcast_f32_i32:
        case Opcode::add: case Opcode::sub: case Opcode::mul: case Opcode::neg:
        case Opcode::and_: case Opcode::or_: case Opcode::xor_:
        case Opcode::shl: case Opcode::lshr: case Opcode::ashr: case Opcode::not_:
        case Opcode::clz: case Opcode::ctz: case Opcode::popcnt:
        case Opcode::eq: case Opcode::ne: case Opcode::slt: case Opcode::ult:
        case Opcode::sle: case Opcode::ule: case Opcode::sgt: case Opcode::ugt: case Opcode::sge: case Opcode::uge:
        case Opcode::select: return true;
        case Opcode::call: return callee_has_role(*inst, SymbolRole::Pure);
        case Opcode::sdiv: case Opcode::udiv: case Opcode::smod: case Opcode::umod: {
            if (inst->type().is_float()) return true;
            // LICM executes pure instructions speculatively, so a division is
            // pure only when its constant divisor rules out every trap.
            if (inst->operand_count() < 2 || !inst->operand(1)) return false;
            int64_t divisor = 0;
            if (!get_const_int(inst->operand(1), divisor)) return false;
            const unsigned width = int_fold::width_of(inst->type());
            return width != 0 && !int_fold::division_may_trap(op, width, divisor);
        }
        default: return false;
    }
}

namespace {

// Replace-all-uses deferred to one sweep. MIR keeps no use lists, so an
// eager replace_all_uses walks the whole function for every fold, which made
// folding an n-deep chain quadratic. A pass records each replacement here,
// renames the operands of every instruction it visits before looking at it,
// and applies the rest in one sweep at the end. Removed instructions stay
// allocated in the function, so a recorded pointer is never reused.
class PendingReplacements {
public:
    Value* resolve(Value* v) {
        Value* root = v;
        for (Value** next = map_.find(root); next; next = map_.find(root)) root = *next;
        while (v != root) {  // path compression
            Value** slot = map_.find(v);
            Value* next = *slot;
            *slot = root;
            v = next;
        }
        return root;
    }

    void remap(Instruction& inst) {
        if (map_.empty()) return;
        for_each_use_slot(inst, [&](Value*& slot) {
            if (slot) slot = resolve(slot);
        });
    }

    void replace_and_remove(BasicBlock* bb, Instruction* inst, Value* replacement) {
        Value* target = resolve(replacement);
        if (target != inst->result()) map_[inst->result()] = target;

        bb->remove_instruction(inst);
    }

    void apply(Function& fn) {
        if (map_.empty()) return;
        for (BasicBlock* bb : fn.blocks()) {
            if (!bb) continue;
            for (Instruction* inst : *bb) {
                if (inst) remap(*inst);
            }
        }
        map_.clear();
    }

private:
    // Looked up for every operand of every instruction a pass visits, so
    // indexed by value id rather than hashed.
    DenseIdMap<Value, Value*> map_;
};

// The key two pure instructions share exactly when they compute the same
// value: opcode, type, immediate, callee and every operand.
struct ExprKey {
    Opcode op = Opcode::iconst_i64;
    Type type;
    const Value* op0 = nullptr;
    const Value* op1 = nullptr;
    const Value* op2 = nullptr;
    uint64_t imm_bits = 0;
    std::string_view symbol;

    bool operator==(const ExprKey& o) const noexcept {
        return op == o.op && type == o.type && op0 == o.op0 && op1 == o.op1 && op2 == o.op2 &&
               imm_bits == o.imm_bits && symbol == o.symbol;
    }
};

struct ExprKeyHash {
    size_t operator()(const ExprKey& k) const noexcept {
        size_t h = static_cast<size_t>(k.op);
        h = h * 31 + std::hash<const void*>()(k.op0);
        h = h * 31 + std::hash<const void*>()(k.op1);
        h = h * 31 + std::hash<const void*>()(k.op2);
        h = h * 31 + static_cast<size_t>(k.imm_bits);
        h = h * 31 + std::hash<std::string_view>()(k.symbol);
        return h;
    }
};

// Float add/mul keep their operand order: the lhs NaN wins.
bool is_commutative(Opcode op, Type type) {
    if (op == Opcode::add || op == Opcode::mul) return !type.is_float();
    return op == Opcode::and_ || op == Opcode::or_ || op == Opcode::xor_ || op == Opcode::eq || op == Opcode::ne;
}

// Builds the CSE key of `inst`; nullopt when the key could not tell it apart
// from a different computation (more operands than the key holds).
std::optional<ExprKey> expr_key(const Instruction* inst) {
    if (inst->operand_count() > 3) return std::nullopt;
    ExprKey key;
    key.op = inst->opcode();
    key.type = inst->type();
    if (inst->opcode() == Opcode::fconst_f64) {
        const double fval = inst->imm_f64();
        std::memcpy(&key.imm_bits, &fval, sizeof(double));
    } else {
        key.imm_bits = static_cast<uint64_t>(inst->imm_i64());
    }
    if (is_call(inst->opcode())) key.symbol = inst->symbol();
    if (inst->operand_count() >= 1) key.op0 = inst->operand(0);
    if (inst->operand_count() >= 2) key.op1 = inst->operand(1);
    if (inst->operand_count() >= 3) key.op2 = inst->operand(2);
    if (is_commutative(key.op, key.type) &&std::less<const Value*>()(key.op1, key.op0)) std::swap(key.op0, key.op1);
    return key;
}

} // namespace

namespace {

// Whether `x` counts up by one from a whole number: an f64 block parameter
// that every edge hands a whole constant in [0, 2^53] or `x + 1`. Such a
// value is always a whole number in [0, 2^53]: below 2^53 the sum is exact,
// and 2^53 + 1 rounds back to 2^53. (`for (let i = 0; i !== n; ++i)`, whose
// bound says nothing about how far it goes.)
bool counts_up_by_one(const Value* x) {
    if (!x || !x->is_block_param() || x->type() != Type::f64()) return false;
    const BasicBlock* bb = x->defining_block();
    if (!bb) return false;
    const uint32_t idx = x->param_index();
    bool ok = true, any = false;
    for (BasicBlock* p : bb->predecessors()) {
        Instruction* term = p ? p->terminator() : nullptr;
        if (!term) return false;
        for_each_edge(*term, [&](BranchTarget& t) {
            if (t.block != bb) return;
            any = true;
            const Value* arg = idx < t.args.size() ? t.args[idx] : nullptr;
            const Instruction* def = arg && arg->is_instruction() ? arg->defining_instruction() : nullptr;
            if (!def) {
                ok = false;
            } else if (def->opcode() == Opcode::fconst_f64) {
                const double c = def->imm_f64();
                ok = ok && c >= 0.0 && c <= 9007199254740992.0 && std::floor(c) == c;
            } else if (def->opcode() == Opcode::add && def->type() == Type::f64() && def->operand_count() == 2) {
                const Value* other = def->operand(0) == x ? def->operand(1) : def->operand(1) == x ? def->operand(0) : nullptr;
                const Instruction* one = other && other->is_instruction() ? other->defining_instruction() : nullptr;
                ok = ok && one && one->opcode() == Opcode::fconst_f64 && one->imm_f64() == 1.0;
            } else {
                ok = false;
            }
        });
    }
    return ok && any;
}

// `a` is `x` converted to an i64 and back, of an `x` that conversion is exact for.
bool exact_round_trip(const Value* a, const Value* x) {
    const Instruction* back = a && a->is_instruction() ? a->defining_instruction() : nullptr;
    if (!back || back->opcode() != Opcode::sitofp_f64_i64 || back->operand_count() != 1) return false;
    const Value* whole = back->operand(0);
    const Instruction* to = whole && whole->is_instruction() ? whole->defining_instruction() : nullptr;
    return to && to->opcode() == Opcode::fptosi_i64 && to->operand_count() == 1 && to->operand(0) == x &&
           counts_up_by_one(x);
}

}  // namespace

bool fold_constants(Function& fn) {
    if (!fn.parent()) return false;
    bool changed = false;
    Builder b(*fn.parent());
    b.set_function(&fn);
    PendingReplacements pending;
    std::optional<number_bits::Facts> facts;

    for (BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        Instruction* cur = bb->head();
        while (cur) {
            Instruction* next = cur->next();
            pending.remap(*cur);
            if ((cur->opcode() == Opcode::load_indexed && cur->operand_count() == 2) ||
                (cur->opcode() == Opcode::store_indexed && cur->operand_count() == 3)) {
                int64_t idx_c = 0;
                if (get_const_int(cur->operand(1), idx_c)) {
                    int64_t new_off = static_cast<int64_t>(cur->offset()) +
                                      idx_c * static_cast<int64_t>(cur->scale());
                    if (new_off >= INT32_MIN && new_off <= INT32_MAX) {
                        cur->set_opcode(cur->opcode() == Opcode::load_indexed ? Opcode::load : Opcode::store);
                        cur->set_offset(static_cast<int32_t>(new_off));
                        cur->set_scale(1);
                        cur->operands().erase(cur->operands().begin() + 1);
                        changed = true;
                        cur = next;
                        continue;
                    }
                }
            }
            if (!is_pure_instruction(cur) || !cur->produces_value()) {
                cur = next;
                continue;
            }

            Opcode op = cur->opcode();
            Value* replacement = nullptr;
            if (cur->operand_count() == 2) {
                Value* op0 = cur->operand(0);
                Value* op1 = cur->operand(1);
                int64_t c0 = 0, c1 = 0;
                bool has_c0 = get_const_int(op0, c0);
                bool has_c1 = get_const_int(op1, c1);
                Type res_type = cur->type();
                // Identities below only hold for integer arithmetic, and only a
                // result of the same type as the replacement may stand in for it.
                const unsigned width = op0 ? int_fold::width_of(op0->type()) : 0;
                const bool int_result = res_type == Type::i32() || res_type == Type::i64();
                auto same_type = [&](const Value* v) { return v && v->type() == res_type; };
                auto build_int = [&](int64_t v) -> Value* {
                    b.position_before(cur);
                    return (res_type == Type::i32()) ? b.build_iconst_i32(static_cast<int32_t>(v)) : b.build_iconst_i64(v);
                };

                if (op == Opcode::eq && res_type == Type::i32() && op0 && op1 && op0->type() == Type::f64() &&
                    (exact_round_trip(op0, op1) || exact_round_trip(op1, op0))) {
                    // The test an index makes of itself (is it a whole
                    // number an i64 holds) is true of a counter.
                    replacement = build_int(1);
                } else if (has_c0 && has_c1) {
                    if (int_result && width != 0) {
                        if (auto folded = int_fold::binary(op, width, c0, c1)) replacement = build_int(*folded);
                    }
                } else if (res_type == Type::f64() && op0 && op1 &&
                           op0->type() == Type::f64() && op1->type() == Type::f64()) {
                    const Instruction* d0 = op0->is_instruction() ? op0->defining_instruction() : nullptr;
                    const Instruction* d1 = op1->is_instruction() ? op1->defining_instruction() : nullptr;
                    const bool f0 = d0 && d0->opcode() == Opcode::fconst_f64;
                    const bool f1 = d1 && d1->opcode() == Opcode::fconst_f64;
                    if (f0 && f1) {
                        const double v0 = d0->imm_f64(), v1 = d1->imm_f64();
                        if (op == Opcode::add || op == Opcode::sub || op == Opcode::mul || op == Opcode::sdiv) {
                            const double fv = (op == Opcode::add) ? (v0 + v1)
                                            : (op == Opcode::sub) ? (v0 - v1)
                                            : (op == Opcode::mul) ? (v0 * v1) : (v0 / v1);
                            b.position_before(cur);
                            replacement = b.build_fconst_f64(fv);
                        }
                    } else if (f1 && d1->imm_f64() == 1.0 && (op == Opcode::mul || op == Opcode::sdiv)) {
                        replacement = op0;
                    } else if (f0 && d0->imm_f64() == 1.0 && op == Opcode::mul) {
                        replacement = op1;
                    }
                }
                if (!replacement && has_c1 && width != 0) {
                    if ((op == Opcode::add || op == Opcode::sub || op == Opcode::or_ || op == Opcode::xor_ ||
                         op == Opcode::shl || op == Opcode::ashr || op == Opcode::lshr) && c1 == 0) {
                        if (same_type(op0)) replacement = op0;
                    } else if (op == Opcode::mul && c1 == 1) {
                        if (same_type(op0)) replacement = op0;
                    } else if ((op == Opcode::mul || op == Opcode::and_) && c1 == 0 && int_result) {
                        replacement = build_int(0);
                    } else if (op == Opcode::and_ && same_type(op0) &&
                               (c1 == -1 || (c1 == 1 && op0->is_instruction() && is_comparison(op0->defining_instruction()->opcode())))) {
                        replacement = op0;
                    } else if (op == Opcode::shl && same_type(op0) && op0->is_instruction()) {
                        // `((x >> s) & m) << s` -> `x & (m << s)`
                        const uint32_t sh_mask = (width == 32) ? 31u : 63u;
                        const uint32_t s = static_cast<uint32_t>(c1) & sh_mask;
                        const Instruction* d_and = op0->defining_instruction();
                        int64_t m_c = 0;
                        if (s > 0 && d_and && d_and->opcode() == Opcode::and_ && d_and->operand_count() == 2 &&
                            get_const_int(d_and->operand(1), m_c) && d_and->operand(0) &&
                            d_and->operand(0)->is_instruction()) {
                            const Instruction* d_shr = d_and->operand(0)->defining_instruction();
                            int64_t s2_c = 0;
                            if (d_shr && (d_shr->opcode() == Opcode::ashr || d_shr->opcode() == Opcode::lshr) &&
                                d_shr->operand_count() == 2 && get_const_int(d_shr->operand(1), s2_c) &&
                                (static_cast<uint32_t>(s2_c) & sh_mask) == s &&
                                same_type(d_shr->operand(0))) {
                                const uint64_t shifted_mask = static_cast<uint64_t>(m_c) << s;
                                Value* mask_v = build_int(static_cast<int64_t>(shifted_mask));
                                b.position_before(cur);
                                replacement = b.build_and(d_shr->operand(0), mask_v);
                            }
                        }
                    }
                } else if (has_c0 && op1 && int_fold::width_of(op1->type()) != 0) {
                    if ((op == Opcode::add || op == Opcode::or_ || op == Opcode::xor_) && c0 == 0) {
                        if (same_type(op1)) replacement = op1;
                    } else if (op == Opcode::mul && c0 == 1) {
                        if (same_type(op1)) replacement = op1;
                    } else if ((op == Opcode::mul || op == Opcode::and_) && c0 == 0 && int_result) {
                        replacement = build_int(0);
                    } else if (op == Opcode::and_ && same_type(op1) &&
                               (c0 == -1 || (c0 == 1 && op1->is_instruction() && is_comparison(op1->defining_instruction()->opcode())))) {
                        replacement = op1;
                    }
                } else if (op0 == op1 && (op == Opcode::sub || op == Opcode::xor_)) {
                    if (int_result && width != 0) {
                        replacement = build_int(0);
                    } else if (op == Opcode::sub && res_type == Type::f64() &&
                               fn.allow_fp_reassociation()) {
                        b.position_before(cur);
                        replacement = b.build_fconst_f64(0.0);
                    }
                } else if (op0 == op1 && int_result && width != 0 && is_comparison(op)) {
                    const bool refl = (op == Opcode::eq || op == Opcode::sle || op == Opcode::ule ||
                                       op == Opcode::sge || op == Opcode::uge);
                    replacement = build_int(refl ? 1 : 0);
                } else if ((op == Opcode::eq || op == Opcode::ne) && int_result &&
                           op0 && (op0->type() == Type::f64() || op0->type() == Type::f32())) {
                    auto is_non_nan_sitofp = [](const Value* v) -> const Instruction* {
                        if (!v || !v->is_instruction()) return nullptr;
                        const Instruction* d = v->defining_instruction();
                        if (!d) return nullptr;
                        Opcode dop = d->opcode();
                        if (dop == Opcode::sitofp_f64_i32 || dop == Opcode::sitofp_f64_i64 ||
                            dop == Opcode::sitofp_f32_i32 || dop == Opcode::sitofp_f32_i64) {
                            return d;
                        }
                        if (dop == Opcode::fconst_f64 && !std::isnan(d->imm_f64())) return d;
                        return nullptr;
                    };
                    const Instruction* d0 = is_non_nan_sitofp(op0);
                    const Instruction* d1 = is_non_nan_sitofp(op1);
                    if (d0 && d1 && (op0 == op1 ||
                        (d0->opcode() == d1->opcode() && d0->operand_count() == 1 && d0->operand(0) == d1->operand(0)))) {
                        replacement = build_int(op == Opcode::eq ? 1 : 0);
                    }
                } else if (op0 == op1 && (op == Opcode::and_ || op == Opcode::or_) && same_type(op0)) {
                    replacement = op0;
                }
                // Fold `eq`/`ne` of an integer comparison against 0 or 1.
                if (!replacement && (op == Opcode::eq || op == Opcode::ne) && res_type == Type::i32() &&
                    (has_c0 != has_c1)) {
                    const int64_t k = has_c0 ? c0 : c1;
                    Value* x = has_c0 ? op1 : op0;
                    const Instruction* cmp = (x && x->is_instruction()) ? x->defining_instruction() : nullptr;
                    if ((k == 0 || k == 1) && cmp && is_comparison(cmp->opcode()) && cmp->operand_count() == 2 &&
                        cmp->type() == Type::i32() && cmp->operand(0) && cmp->operand(0)->type().is_integer()) {
                        if ((op == Opcode::ne && k == 0) || (op == Opcode::eq && k == 1)) {
                            replacement = x;
                        } else {
                            Value* a = pending.resolve(cmp->operand(0));
                            Value* c = pending.resolve(cmp->operand(1));
                            b.position_before(cur);
                            switch (cmp->opcode()) {
                                case Opcode::eq: replacement = b.build_ne(a, c); break;
                                case Opcode::ne: replacement = b.build_eq(a, c); break;
                                case Opcode::slt: replacement = b.build_sge(a, c); break;
                                case Opcode::sle: replacement = b.build_sgt(a, c); break;
                                case Opcode::sgt: replacement = b.build_sle(a, c); break;
                                case Opcode::sge: replacement = b.build_slt(a, c); break;
                                case Opcode::ult: replacement = b.build_uge(a, c); break;
                                case Opcode::ule: replacement = b.build_ugt(a, c); break;
                                case Opcode::ugt: replacement = b.build_ule(a, c); break;
                                case Opcode::uge: replacement = b.build_ult(a, c); break;
                                default: break;
                            }
                        }
                    }
                }
                // Narrow unsigned 32-bit float comparisons `(a >>> 0) OP (b >>> 0)` to integer compares.
                if (!replacement && is_comparison(op) && res_type == Type::i32() && op0 && op1 &&
                    op0->type() == Type::f64() && op1->type() == Type::f64()) {
                    auto match_u32 = [&](Value* v, uint32_t& c, bool& is_c) -> Value* {
                        const Instruction* d = (v && v->is_instruction()) ? v->defining_instruction() : nullptr;
                        if (!d) return nullptr;
                        if (d->opcode() == Opcode::sitofp_f64_i64 && d->operand_count() == 1 &&
                            d->operand(0) && d->operand(0)->is_instruction()) {
                            const Instruction* z = d->operand(0)->defining_instruction();
                            if (z && z->opcode() == Opcode::zext_i64 && z->operand_count() == 1 &&
                                z->operand(0) && z->operand(0)->type() == Type::i32()) {
                                is_c = false;
                                return pending.resolve(z->operand(0));
                            }
                        } else if (d->opcode() == Opcode::fconst_f64) {
                            const double fv = d->imm_f64();
                            if (std::isfinite(fv) && fv >= 0.0 && fv <= 4294967295.0 && std::trunc(fv) == fv) {
                                c = static_cast<uint32_t>(fv);
                                is_c = true;
                                return v;
                            }
                        }
                        return nullptr;
                    };
                    uint32_t c_lhs = 0, c_rhs = 0;
                    bool is_c0 = false, is_c1 = false;
                    Value* lhs_i = match_u32(op0, c_lhs, is_c0);
                    Value* rhs_i = match_u32(op1, c_rhs, is_c1);
                    if (lhs_i && rhs_i && (!is_c0 || !is_c1)) {
                        b.position_before(cur);
                        if (is_c0) lhs_i = b.build_iconst_i32(static_cast<int32_t>(c_lhs));
                        if (is_c1) rhs_i = b.build_iconst_i32(static_cast<int32_t>(c_rhs));
                        switch (op) {
                            case Opcode::slt: replacement = b.build_ult(lhs_i, rhs_i); break;
                            case Opcode::sle: replacement = b.build_ule(lhs_i, rhs_i); break;
                            case Opcode::sgt: replacement = b.build_ugt(lhs_i, rhs_i); break;
                            case Opcode::sge: replacement = b.build_uge(lhs_i, rhs_i); break;
                            case Opcode::eq: replacement = b.build_eq(lhs_i, rhs_i); break;
                            case Opcode::ne: replacement = b.build_ne(lhs_i, rhs_i); break;
                            default: break;
                        }
                    }
                }
                // A boxed number's check against the bound of the numbers
                // (number_bits.hpp).
                if (!replacement && int_result && width == 64 && (has_c0 != has_c1) &&
                    (op == Opcode::ule || op == Opcode::ult || op == Opcode::uge || op == Opcode::ugt)) {
                    // As `x OP k`, the constant on the right.
                    Opcode xop = op;
                    if (has_c0) {
                        xop = op == Opcode::ule ? Opcode::uge : op == Opcode::ult ? Opcode::ugt
                            : op == Opcode::uge ? Opcode::ule : Opcode::ult;
                    }
                    const uint64_t k = static_cast<uint64_t>(has_c0 ? c0 : c1);
                    const Value* x = has_c0 ? op1 : op0;
                    const uint64_t m = number_bits::kMaxOrderedBits;
                    const bool decides = (xop == Opcode::ule && k >= m) || (xop == Opcode::ult && k > m) ||
                                         (xop == Opcode::ugt && k >= m) || (xop == Opcode::uge && k > m);
                    if (decides) {
                        if (!facts) facts.emplace(fn);
                        if (facts->at_most_ordered_max(x)) replacement = build_int(xop == Opcode::ule || xop == Opcode::ult ? 1 : 0);
                    }
                }
                if (!replacement) if (auto folded = nanbox_fold::try_fold(cur)) replacement = build_int(*folded);
            } else if (cur->operand_count() == 1 && !is_call(op)) {
                Value* op0 = cur->operand(0);
                int64_t c0 = 0;
                if (get_const_int(op0, c0)) {
                    std::optional<int64_t> folded;
                    if (op == Opcode::sext_i64 || op == Opcode::zext_i64 || op == Opcode::trunc_i32) {
                        folded = int_fold::convert(op, op0->type(), c0);
                    } else if (cur->type() == Type::i32() || cur->type() == Type::i64()) {
                        folded = int_fold::unary(op, int_fold::width_of(cur->type()), c0);
                    }
                    if (folded) {
                        b.position_before(cur);
                        replacement = (cur->type() == Type::i32()) ? b.build_iconst_i32(static_cast<int32_t>(*folded))
                                                                   : b.build_iconst_i64(*folded);
                    }
                } else if (op0 && op0->is_instruction()) {
                    const Instruction* def = op0->defining_instruction();
                    Opcode dop = def ? def->opcode() : Opcode::unreachable;
                    if (op == Opcode::bitcast_f64_i64 && dop == Opcode::bitcast_i64_f64 && def->operand(0)->type() == cur->type()) {
                        replacement = def->operand(0);
                    } else if (op == Opcode::bitcast_i64_f64 && dop == Opcode::bitcast_f64_i64 && def->operand(0)->type() == cur->type() &&
                               !reads_tagged_bits(def->operand(0))) {
                        replacement = def->operand(0);
                    } else if (op == Opcode::bitcast_f32_i32 && dop == Opcode::bitcast_i32_f32 && def->operand(0)->type() == cur->type()) {
                        replacement = def->operand(0);
                    } else if (op == Opcode::bitcast_i32_f32 && dop == Opcode::bitcast_f32_i32 && def->operand(0)->type() == cur->type()) {
                        replacement = def->operand(0);
                    } else if (op == Opcode::bitcast_i64_tagged && dop == Opcode::bitcast_tagged_i64 &&
                               def->operand_count() == 1 && def->operand(0) && def->operand(0)->type() == cur->type() &&
                               no_gc_between_in_block(def, cur)) {
                        replacement = def->operand(0);
                    } else if (op == Opcode::bitcast_tagged_i64 && dop == Opcode::bitcast_i64_tagged &&
                               def->operand_count() == 1 && def->operand(0) && def->operand(0)->type() == cur->type() &&
                               no_gc_between_in_block(def, cur)) {
                        replacement = def->operand(0);
                    } else if (op == Opcode::trunc_i32 && (dop == Opcode::sext_i64 || dop == Opcode::zext_i64) &&
                               def->operand(0) && def->operand(0)->type() == Type::i32()) {
                        replacement = def->operand(0);
                    } else if (op == Opcode::trunc_i32 &&
                               (dop == Opcode::add || dop == Opcode::sub || dop == Opcode::mul ||
                                dop == Opcode::and_ || dop == Opcode::or_ || dop == Opcode::xor_) &&
                               def->type() == Type::i64() && def->operand_count() == 2) {
                        auto can_narrow_free = [](const Value* v) -> bool {
                            int64_t dummy = 0;
                            if (get_const_int(v, dummy)) return true;
                            if (!v || !v->is_instruction()) return false;
                            const Instruction* d = v->defining_instruction();
                            return d && (d->opcode() == Opcode::sext_i64 || d->opcode() == Opcode::zext_i64) &&
                                   d->operand_count() == 1 && d->operand(0) && d->operand(0)->type() == Type::i32();
                        };
                        if (can_narrow_free(def->operand(0)) || can_narrow_free(def->operand(1))) {
                            b.position_before(cur);
                            auto narrow_op = [&](Value* v) -> Value* {
                                int64_t cv = 0;
                                if (get_const_int(v, cv)) return b.build_iconst_i32(static_cast<int32_t>(cv));
                                if (v && v->is_instruction()) {
                                    const Instruction* d = v->defining_instruction();
                                    if (d && (d->opcode() == Opcode::sext_i64 || d->opcode() == Opcode::zext_i64) &&
                                        d->operand_count() == 1 && d->operand(0) && d->operand(0)->type() == Type::i32()) {
                                        return d->operand(0);
                                    }
                                }
                                return b.build_trunc_i32(v);
                            };
                            Value* lhs32 = narrow_op(def->operand(0));
                            Value* rhs32 = narrow_op(def->operand(1));
                            switch (dop) {
                                case Opcode::add:  replacement = b.build_add(lhs32, rhs32); break;
                                case Opcode::sub:  replacement = b.build_sub(lhs32, rhs32); break;
                                case Opcode::mul:  replacement = b.build_mul(lhs32, rhs32); break;
                                case Opcode::and_: replacement = b.build_and(lhs32, rhs32); break;
                                case Opcode::or_:  replacement = b.build_or(lhs32, rhs32); break;
                                case Opcode::xor_: replacement = b.build_xor(lhs32, rhs32); break;
                                default: break;
                            }
                        }
                    } else if (op == Opcode::sext_i64 && op0->type() == Type::i32()) {
                        bool known_non_negative = false;
                        int64_t imm_c = 0;
                        if (dop == Opcode::and_ && def->operand_count() == 2) {
                            if ((get_const_int(def->operand(0), imm_c) && static_cast<int32_t>(imm_c) >= 0) ||
                                (get_const_int(def->operand(1), imm_c) && static_cast<int32_t>(imm_c) >= 0)) {
                                known_non_negative = true;
                            }
                        } else if (dop == Opcode::lshr && def->operand_count() == 2 &&
                                   get_const_int(def->operand(1), imm_c) &&
                                   (static_cast<uint32_t>(imm_c) & 31u) > 0) {
                            known_non_negative = true;
                        }
                        if (known_non_negative) {
                            b.position_before(cur);
                            replacement = b.build_zext_i64(op0);
                        }
                    } else if (op == Opcode::bitcast_f64_i64 && dop == Opcode::select && def->operand_count() == 3) {
                        int64_t nan_c = 0;
                        const Value* bits_v = nullptr;
                        if (get_const_int(def->operand(1), nan_c) &&
                            (static_cast<uint64_t>(nan_c) & 0x7FF8000000000000ULL) == 0x7FF8000000000000ULL) {
                            bits_v = def->operand(2);
                        } else if (get_const_int(def->operand(2), nan_c) &&
                                   (static_cast<uint64_t>(nan_c) & 0x7FF8000000000000ULL) == 0x7FF8000000000000ULL) {
                            bits_v = def->operand(1);
                        }
                        const Instruction* bits = (bits_v && bits_v->is_instruction()) ? bits_v->defining_instruction() : nullptr;
                        if (bits && bits->opcode() == Opcode::bitcast_i64_f64 &&
                            bits->operand(0) && bits->operand(0)->type() == Type::f64()) {
                            replacement = bits->operand(0);
                        }
                    } else if (op == Opcode::fptosi_i32 && dop == Opcode::sitofp_f64_i32 && def->operand(0)->type() == Type::i32()) {
                        replacement = def->operand(0);
                    } else if (op == Opcode::fptosi_i64 && dop == Opcode::sitofp_f64_i32 && def->operand(0)->type() == Type::i32()) {
                        b.position_before(cur);
                        replacement = b.build_sext_i64(def->operand(0));
                    } else if (op == Opcode::fptosi_i64 && dop == Opcode::sitofp_f64_i64 &&
                               def->operand(0) && def->operand(0)->is_instruction() &&
                               (def->operand(0)->defining_instruction()->opcode() == Opcode::sext_i64 ||
                                def->operand(0)->defining_instruction()->opcode() == Opcode::zext_i64)) {
                        replacement = def->operand(0);
                    } else if (op == Opcode::fptosi_i32 && dop == Opcode::sitofp_f64_i64 &&
                               def->operand(0) && def->operand(0)->is_instruction() &&
                               def->operand(0)->defining_instruction()->opcode() == Opcode::sext_i64 &&
                               def->operand(0)->defining_instruction()->operand(0)->type() == Type::i32()) {
                        replacement = def->operand(0)->defining_instruction()->operand(0);
                    }
                }
            } else if (cur->operand_count() == 3 && op == Opcode::select) {
                Value* cond = cur->operand(0);
                Value* true_v = cur->operand(1);
                Value* false_v = cur->operand(2);
                int64_t cond_c = 0;
                if (get_const_int(cond, cond_c)) {
                    replacement = (cond_c != 0) ? true_v : false_v;
                } else if (true_v == false_v) {
                    replacement = true_v;
                }
            }
            if (replacement) {
                fn.retarget_guard_elim_witness(cur->result(), replacement);
                pending.replace_and_remove(bb, cur, replacement);
                changed = true;
            }
            cur = next;
        }
    }
    pending.apply(fn);
    return changed;
}

bool dominator_cse(Function& fn) {
    if (!fn.entry_block()) return false;
    fn.rebuild_cfg_predecessors();
    DominatorTree dom(fn);
    bool changed = false;
    ScratchMap<ExprKey, Value*, ExprKeyHash> expr_map;
    PendingReplacements pending;

    // An explicit stack: a deep dominator tree must not overflow the C++ one.
    struct Frame {
        BasicBlock* bb;
        ScratchVector<ExprKey> added;
        bool entered = false;
    };
    std::vector<Frame> stack;
    stack.push_back({fn.entry_block(), {}, false});
    while (!stack.empty()) {
        if (stack.back().entered) {
            for (const ExprKey& key : stack.back().added) expr_map.erase(key);
            stack.pop_back();
            continue;
        }
        stack.back().entered = true;
        BasicBlock* bb = stack.back().bb;
        ScratchVector<ExprKey> added;
        Instruction* cur = bb->head();
        while (cur) {
            Instruction* next = cur->next();
            pending.remap(*cur);
            if (is_pure_instruction(cur) && cur->produces_value()) {
                if (std::optional<ExprKey> key = expr_key(cur)) {
                    auto it = expr_map.find(*key);
                    if (it != expr_map.end()) {
                        pending.replace_and_remove(bb, cur, it->second);
                        changed = true;
                    } else {
                        expr_map.emplace(*key, cur->result());
                        added.push_back(*key);
                    }
                }
            }
            cur = next;
        }
        stack.back().added = std::move(added);
        const auto children = dom.children(bb);
        for (auto it = children.rbegin(); it != children.rend(); ++it) {
            if (*it) stack.push_back({const_cast<BasicBlock*>(*it), {}, false});
        }
    }
    pending.apply(fn);
    return changed;
}

bool eliminate_dead_code(Function& fn) {
    bool changed = false;
    bool progress = true;
    while (progress) {
        progress = false;
        auto use_counts = compute_use_counts(fn);
        // Backwards, releasing a removed instruction's operands, so a dead
        // chain goes in one sweep rather than one link per round.
        const auto& blocks = fn.blocks();
        for (auto bit = blocks.rbegin(); bit != blocks.rend(); ++bit) {
            BasicBlock* bb = *bit;
            if (!bb) continue;
            Instruction* cur = bb->tail();
            while (cur) {
                Instruction* prev = cur->prev();
                if (!cur->has_side_effects() && cur->produces_value()) {
                    Value* res = cur->result();
                    if (!res || use_counts.value_or(res, 0) == 0) {
                        for_each_use(*cur, [&](const Value* v) {
                            if (uint32_t* n = use_counts.find(v); n && *n > 0) --*n;
                        });
                        // A certificate that named the dead value as its witness has none now.
                        if (cur->result()) fn.retarget_guard_elim_witness(cur->result(), nullptr);
                        bb->remove_instruction(cur);
                        progress = true;
                        changed = true;
                    }
                }
                cur = prev;
            }
        }

        if (progress) use_counts = compute_use_counts(fn);
        std::unordered_set<const BasicBlock*> resume_blocks;
        for (const auto& rp : fn.resume_points()) {
            if (rp.second) resume_blocks.insert(rp.second);
        }
        for (BasicBlock* bb : fn.blocks()) {
            if (!bb || bb == fn.entry_block() || resume_blocks.count(bb)) continue;
            size_t p_i = 0;
            while (p_i < bb->param_count()) {
                Value* p = bb->param(p_i);
                if (p && use_counts.value_or(p, 0) == 0) {
                    // The edge arguments that fed it go with it: each loses
                    // a use (recounting the function per parameter was
                    // quadratic in large functions).
                    for (BasicBlock* pred : fn.blocks()) {
                        Instruction* term = pred ? pred->terminator() : nullptr;
                        if (!term) continue;
                        for_each_edge(*term, [&](BranchTarget& bt) {
                            if (bt.block != bb || p_i >= bt.args.size()) return;
                            if (uint32_t* n = use_counts.find(bt.args[p_i]); n && *n > 0) --*n;
                        });
                    }
                    remove_block_param(*bb, p_i);
                    progress = true;
                    changed = true;
                } else {
                    ++p_i;
                }
            }
        }
    }
    return changed;
}

namespace {

// Whether any block reaches itself, reachable from the entry or not: a value
// can flow back to a block parameter only along a cycle of edges.
bool has_cfg_cycle(const Function& fn) {
    // 0: unseen, 1: on the walk's path, 2: done.
    DenseIdMap<BasicBlock, uint8_t> state(fn.current_next_block_id());
    struct Frame {
        const BasicBlock* bb;
        SuccessorList succs;
        size_t next;
    };
    std::vector<Frame> stack;
    for (const BasicBlock* root : fn.blocks()) {
        if (!root || state.value_or(root, 0) != 0) continue;
        state[root] = 1;
        stack.push_back({root, root->successors(), 0});
        while (!stack.empty()) {
            Frame& f = stack.back();
            if (f.next == f.succs.size()) {
                state[f.bb] = 2;
                stack.pop_back();
                continue;
            }
            const BasicBlock* s = f.succs[f.next++];
            if (!s) continue;
            const uint8_t st = state.value_or(s, 0);
            if (st == 1) return true;
            if (st == 0) {
                state[s] = 1;
                stack.push_back({s, s->successors(), 0});
            }
        }
    }
    return false;
}

} // namespace

bool eliminate_dead_induction_cycles(Function& fn) {
    // Without a cycle in the CFG there is no induction cycle, and indexing
    // every value's users first was most of loop_cleanup on a straight-line
    // function (three.js' Matrix4.invert).
    if (!has_cfg_cycle(fn)) return false;
    bool changed = false;
    bool progress = true;
    while (progress) {
        progress = false;
        // The instructions that mention each value, built once per round:
        // scanning the whole function for every parameter was quadratic.
        // An instruction removed during the round keeps its entries and is
        // skipped by its null parent. Laid out flat (each value's users one
        // run of `user_list`) rather than a vector per value, which was an
        // allocation per value used.
        DenseIdMap<Value, uint32_t> user_slot(fn.current_next_value_id());
        std::vector<uint32_t> user_start;
        std::vector<const Instruction*> last_user;
        for (BasicBlock* u_bb : fn.blocks()) {
            if (!u_bb) continue;
            for (Instruction* inst : *u_bb) {
                if (!inst) continue;
                for_each_use(*inst, [&](const Value* v) {
                    uint32_t& slot = user_slot.get_or_insert(v, static_cast<uint32_t>(user_start.size()));
                    if (slot == user_start.size()) {
                        user_start.push_back(0);
                        last_user.push_back(nullptr);
                    }
                    if (last_user[slot] != inst) {
                        last_user[slot] = inst;
                        ++user_start[slot];
                    }
                });
            }
        }
        // Counts to run starts; each run fills from its start upwards.
        uint32_t running = 0;
        for (uint32_t& start : user_start) {
            const uint32_t n = start;
            start = running;
            running += n;
        }
        user_start.push_back(running);
        std::vector<Instruction*> user_list(running);
        std::vector<uint32_t> fill(user_start.begin(), user_start.end() - 1);
        std::fill(last_user.begin(), last_user.end(), nullptr);
        for (BasicBlock* u_bb : fn.blocks()) {
            if (!u_bb) continue;
            for (Instruction* inst : *u_bb) {
                if (!inst) continue;
                for_each_use(*inst, [&](const Value* v) {
                    const uint32_t slot = *user_slot.find(v);
                    if (last_user[slot] == inst) return;
                    last_user[slot] = inst;
                    user_list[fill[slot]++] = inst;
                });
            }
        }
        std::unordered_set<const BasicBlock*> resume_blocks;
        for (const auto& rp : fn.resume_points()) {
            if (rp.second) resume_blocks.insert(rp.second);
        }
        // Per parameter, reused: the cycles are a handful of values.
        std::vector<Instruction*> cycle_insts;
        std::vector<Value*> worklist;
        std::vector<Value*> visited;
        for (BasicBlock* bb : fn.blocks()) {
            if (!bb || bb == fn.entry_block() || resume_blocks.count(bb)) continue;
            size_t p_i = 0;
            while (p_i < bb->param_count()) {
                Value* p = bb->param(p_i);
                if (!p) { ++p_i; continue; }

                // The values reachable from `p` through add/sub; the cycle is
                // dead when they reach nothing else and flow back only into
                // `p` itself.
                cycle_insts.clear();
                worklist.assign(1, p);
                visited.assign(1, p);
                bool is_pure_cycle = true;
                while (!worklist.empty() && is_pure_cycle) {
                    Value* cur_v = worklist.back();
                    worklist.pop_back();
                    const uint32_t* slot = user_slot.find(cur_v);
                    if (!slot) continue;
                    {
                        for (uint32_t u = user_start[*slot]; u < user_start[*slot + 1]; ++u) {
                            Instruction* inst = user_list[u];
                            if (!inst || !inst->parent()) continue;
                            for (Value* sv : inst->state_map()) {
                                if (sv == cur_v) is_pure_cycle = false;
                            }
                            for (Value* op : inst->operands()) {
                                if (op != cur_v) continue;
                                if (inst->has_side_effects() || !inst->produces_value() ||
                                    (inst->opcode() != Opcode::add && inst->opcode() != Opcode::sub)) {
                                    is_pure_cycle = false;
                                    break;
                                }
                                if (std::find(cycle_insts.begin(), cycle_insts.end(), inst) == cycle_insts.end()) {
                                    cycle_insts.push_back(inst);
                                }
                                Value* res = inst->result();
                                if (res && std::find(visited.begin(), visited.end(), res) == visited.end()) {
                                    visited.push_back(res);
                                    worklist.push_back(res);
                                }
                            }
                            for_each_edge(*inst, [&](const BranchTarget& bt) {
                                for (size_t arg_idx = 0; arg_idx < bt.args.size(); ++arg_idx) {
                                    if (bt.args[arg_idx] == cur_v && !(bt.block == bb && arg_idx == p_i)) {
                                        is_pure_cycle = false;
                                    }
                                }
                            });
                            if (!is_pure_cycle) break;
                        }
                    }
                }

                if (is_pure_cycle && !cycle_insts.empty()) {
                    for (Instruction* inst : cycle_insts) {
                        if (inst && inst->parent()) inst->parent()->remove_instruction(inst);
                    }
                    remove_block_param(*bb, p_i);
                    progress = true;
                    changed = true;
                } else {
                    ++p_i;
                }
            }
        }
    }
    return changed;
}

bool scalar_cleanup(Function& fn) {
    bool changed = fold_constants(fn);
    changed |= dominator_cse(fn);
    changed |= eliminate_dead_code(fn);
    return changed;
}

bool loop_cleanup(Function& fn, const LoopCleanupOptions& options) {
    bool any_changed = false;
    auto cleanups = [&] {
        bool c = fold_constants(fn);
        c |= dominator_cse(fn);
        c |= eliminate_dead_code(fn);
        c |= eliminate_dead_induction_cycles(fn);
        c |= eliminate_dead_code(fn);
        return c;
    };
    for (size_t iter = 0; iter < options.max_iterations; ++iter) {
        bool iter_changed = false;
        if (options.fold_and_dce) iter_changed |= cleanups();
        // The second cleanup is for what hoisting exposed: after a round
        // LICM left alone the next iteration's first one is the same run.
        const bool hoisted = options.licm && hoist_loop_invariants(fn);
        iter_changed |= hoisted;
        if (hoisted && options.fold_and_dce) iter_changed |= cleanups();
        fn.rebuild_cfg_predecessors();
        any_changed |= iter_changed;
        // Without LICM a second round would find nothing the first missed.
        if (!iter_changed || !options.licm) break;
    }
    return any_changed;
}

} // namespace brass
