#include <brass/mir/float_rem_inline.hpp>
#include <brass/mir/block.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <brass/mir/runtime_symbols.hpp>
#include <brass/mir/uses.hpp>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace brass {

namespace {

// `v` as an i64 and whether that is exactly `v`: a conversion from an
// integer is exact by construction and a constant is decided here, so only
// a double of unknown origin pays the round trip. The round trip compares
// BITS, an integer compare the branch fuses with, where an f64 `eq` is
// materialized from two flags: a NaN fails it, an out-of-range double
// (converted to INT64_MIN, back to -2^63) fails it, and so does -0, whose
// bits are not +0's — a -0 operand takes the call. On a target whose
// conversion saturates (arm64's fcvtzs), 2^63 converts to INT64_MAX, which
// converts back to 2^63 and would pass; INT64_MAX is no double's exact value,
// so excluding it refuses exactly that case.
struct IntOperand {
    Value* i64 = nullptr;
    Value* ok = nullptr;  // null: always exact
    bool is_const = false;
    int64_t value = 0;
};

// Whether `v` is a constant the integer path can never take: not an integer
// a 64-bit integer holds (a fraction, a NaN, an infinity, 2^63 or past it).
bool const_refused(const Value* v) {
    const Instruction* def = v->is_instruction() ? v->defining_instruction() : nullptr;
    if (!def || def->opcode() != Opcode::fconst_f64) return false;
    const double c = def->imm_f64();
    // The i64 range is [-2^63, 2^63); the compares are false for a NaN.
    const bool in_range = c >= -9223372036854775808.0 && c < 9223372036854775808.0;
    return !in_range || std::floor(c) != c;
}

// Fills `out` for an operand const_refused passed.
void operand_int(Builder& b, Value* v, IntOperand& out) {
    if (const Instruction* def = v->is_instruction() ? v->defining_instruction() : nullptr) {
        if (def->opcode() == Opcode::sitofp_f64_i32 && def->operand_count() == 1) {
            out.i64 = b.build_sext_i64(def->operand(0));
            return;
        }
        if (def->opcode() == Opcode::sitofp_f64_i64 && def->operand_count() == 1) {
            out.i64 = def->operand(0);
            return;
        }
        if (def->opcode() == Opcode::fconst_f64) {
            out.is_const = true;
            out.value = static_cast<int64_t>(def->imm_f64());
            out.i64 = b.build_iconst_i64(out.value);
            return;
        }
    }
    out.i64 = b.build_fptosi_i64(v);
    Value* same_bits =
        b.build_eq(b.build_bitcast_i64_f64(b.build_sitofp_f64_i64(out.i64)), b.build_bitcast_i64_f64(v));
    out.ok = b.build_and(same_bits, b.build_ne(out.i64, b.build_iconst_i64(INT64_MAX)));
}

bool is_frem_call(const Instruction* inst) {
    return inst && inst->opcode() == Opcode::call && inst->operand_count() == 2 && inst->type() == Type::f64() &&
           inst->result() && inst->operand(0)->type() == Type::f64() && inst->operand(1)->type() == Type::f64() &&
           callee_has_role(*inst, SymbolRole::FloatRem);
}

}  // namespace

size_t inline_float_rem(Function& fn) {
    std::vector<Instruction*> sites;
    for (BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (Instruction* inst : *bb) {
            if (!is_frem_call(inst)) continue;
            // A constant operand the integer path can never take keeps the
            // plain call: a divisor of 0 or -1 (-0 compares equal to 0) as
            // well as any operand const_refused names.
            if (const_refused(inst->operand(0)) || const_refused(inst->operand(1))) continue;
            const Instruction* ddef =
                inst->operand(1)->is_instruction() ? inst->operand(1)->defining_instruction() : nullptr;
            if (ddef && ddef->opcode() == Opcode::fconst_f64 && (ddef->imm_f64() == 0.0 || ddef->imm_f64() == -1.0)) {
                continue;
            }
            sites.push_back(inst);
        }
    }
    if (sites.empty()) return 0;

    fn.rebuild_cfg_predecessors();
    DominatorTree dom(fn);
    LoopAnalysis loops(fn, dom);
    const std::vector<LoopInfo*> all_loops = loops.post_order_loops();

    auto find_preheader_for = [&](BasicBlock* use_bb, Value* v) -> BasicBlock* {
        const LoopInfo* best = nullptr;
        BasicBlock* best_ph = nullptr;
        for (const LoopInfo* lp : all_loops) {
            if (!lp || !lp->contains(use_bb) || !lp->is_loop_invariant(v)) continue;
            BasicBlock* hdr = lp->header();
            if (!hdr) continue;
            BasicBlock* ph = nullptr;
            size_t out_preds = 0;
            for (BasicBlock* p : hdr->predecessors()) {
                if (lp->contains(p)) continue;
                ph = p;
                ++out_preds;
            }
            if (out_preds != 1 || !ph || !ph->terminator() || ph->terminator()->opcode() != Opcode::br) continue;
            if (!dom.dominates(ph, use_bb)) continue;
            if (!best || lp->depth() < best->depth()) {
                best = lp;
                best_ph = ph;
            }
        }
        return best_ph;
    };

    std::unordered_map<Instruction*, BasicBlock*> site_preheader;
    for (Instruction* call : sites) {
        if (BasicBlock* ph = find_preheader_for(call->parent(), call->operand(1))) {
            site_preheader.emplace(call, ph);
        }
    }

    struct HoistedDivisor {
        Value* i64 = nullptr;
        Value* ok = nullptr;
        bool is_const = false;
    };
    struct PairHash {
        size_t operator()(const std::pair<BasicBlock*, Value*>& p) const noexcept {
            return std::hash<const void*>()(p.first) ^ (std::hash<const void*>()(p.second) * 1315423911ULL);
        }
    };
    std::unordered_map<std::pair<BasicBlock*, Value*>, HoistedDivisor, PairHash> hoisted_divisors;

    Builder b(fn);
    for (Instruction* call : sites) {
        BasicBlock* bb = call->parent();
        const std::string prefix = "frem_" + std::to_string(fn.next_block_id());
        BasicBlock* fast = b.append_block(prefix + "_int");
        BasicBlock* slow = b.append_block(prefix + "_cold");
        BasicBlock* cont = b.append_block(prefix + "_cont");
        while (Instruction* moved = call->next()) {
            bb->remove_instruction(moved);
            cont->append_instruction(moved);
        }
        // A certificate names the block its eliminated guard stood in, and
        // not where in it. Its witness may be among the instructions just
        // moved, which the head no longer holds; the tail is dominated by
        // everything that dominated the head, so the certificate is checked
        // there.
        for (GuardElimCert& cert : fn.guard_elim_certs()) {
            if (cert.block_id == bb->id()) cert.block_id = cont->id();
        }
        Value* result = b.add_block_param(cont, Type::f64());
        replace_all_uses(fn, call->result(), result);
        bb->remove_instruction(call);
        slow->append_instruction(call);

        Value* a = call->operand(0);
        Value* d = call->operand(1);
        IntOperand ai, di;
        Value* div_ok = nullptr;
        auto ph_it = site_preheader.find(call);
        if (ph_it != site_preheader.end()) {
            BasicBlock* ph = ph_it->second;
            auto key = std::make_pair(ph, d);
            auto it = hoisted_divisors.find(key);
            if (it == hoisted_divisors.end()) {
                b.position_before(ph->terminator());
                operand_int(b, d, di);
                Value* dok = di.ok;
                if (!di.is_const) {
                    Value* nz = b.build_ugt(b.build_add(di.i64, b.build_iconst_i64(1)), b.build_iconst_i64(1));
                    dok = dok ? b.build_and(dok, nz) : nz;
                }
                it = hoisted_divisors.emplace(key, HoistedDivisor{di.i64, dok, di.is_const}).first;
            }
            di.i64 = it->second.i64;
            di.is_const = it->second.is_const;
            div_ok = it->second.ok;
        }
        b.position_at_end(bb);
        operand_int(b, a, ai);
        if (!di.i64) {
            operand_int(b, d, di);
            div_ok = di.ok;
            if (!di.is_const) {
                Value* nz = b.build_ugt(b.build_add(di.i64, b.build_iconst_i64(1)), b.build_iconst_i64(1));
                div_ok = div_ok ? b.build_and(div_ok, nz) : nz;
            }
        }
        // srem traps on a zero divisor and on INT64_MIN / -1; fmod answers
        // NaN for the first, and -1 is cheap enough to leave to the call.
        // (d + 1) >u 1 is d not in {0, -1}.
        Value* ok = nullptr;
        auto conj = [&](Value* c) { ok = ok ? b.build_and(ok, c) : c; };
        if (ai.ok) conj(ai.ok);
        if (div_ok) conj(div_ok);
        if (ok) {
            b.build_br_if(ok, fast, slow);
        } else {
            b.build_br(fast);
        }

        // The integer remainder is fmod's exact value, so its conversion is
        // exact, and it already has the dividend's sign unless it is zero;
        // OR-ing the dividend's sign bit in makes a zero -0 for a negative
        // dividend, as fmod does, and changes nothing else.
        b.position_at_end(fast);
        Value* rem = nullptr;
        if (di.is_const) {
            rem = b.build_smod(ai.i64, di.i64);   // no division: a multiply or a mask
        } else {
            // An index being wrapped is seldom as far out as twice the
            // divisor (`((k % n) + n) % n` never is), and then nothing is
            // divided: for 0 <= a < 2d the remainder is a, or a - d. The bound
            // on d keeps 2d, and so every such a, a positive integer.
            Value* small = b.build_ult(b.build_sub(di.i64, b.build_iconst_i64(1)), b.build_iconst_i64(INT64_C(1) << 61));
            Value* near = b.build_ult(ai.i64, b.build_shl(di.i64, b.build_iconst_i64(1)));
            BasicBlock* once = b.append_block(prefix + "_near");
            BasicBlock* divide = b.append_block(prefix + "_div");
            BasicBlock* done = b.append_block(prefix + "_rem");
            rem = b.add_block_param(done, Type::i64());
            b.position_at_end(fast);
            b.build_br_if(b.build_and(small, near), once, divide);
            b.position_at_end(once);
            b.build_br(done, {b.build_select(b.build_uge(ai.i64, di.i64), b.build_sub(ai.i64, di.i64), ai.i64)});
            b.position_at_end(divide);
            b.build_br(done, {b.build_smod(ai.i64, di.i64)});
            b.position_at_end(done);
        }
        Value* rem_bits = b.build_bitcast_i64_f64(b.build_sitofp_f64_i64(rem));
        Value* sign = b.build_and(b.build_bitcast_i64_f64(a), b.build_iconst_i64(INT64_MIN));
        b.build_br(cont, {b.build_bitcast_f64_i64(b.build_or(rem_bits, sign))});

        b.position_at_end(slow);
        b.build_br(cont, {call->result()});
    }
    fn.rebuild_cfg_predecessors();
    return sites.size();
}

}  // namespace brass
