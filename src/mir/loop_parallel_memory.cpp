#include "loop_parallel_memory.hpp"
#include "loop_affine.hpp"
#include <brass/mir/opcodes.hpp>
#include <algorithm>
#include <cstdlib>
#include <map>
#include <unordered_map>
#include <vector>

namespace brass::detail {

namespace {

bool header_param_used_after_loop(const Function& fn, const LoopInfo& loop) {
    for (Value* p : loop.header()->params()) {
        if (affine::used_outside(fn, loop, p)) return true;
    }
    return false;
}

struct InnerIV {
    const Value* iv = nullptr;
    Value* init = nullptr;
    Value* limit = nullptr;
    bool inclusive = false;
    bool is_unsigned = false;
};

Value* resolve_inv(const LoopInfo& outer, const std::unordered_map<const Value*, Value*>& inv_map, Value* v) {
    for (int depth = 0; v && depth < 16; ++depth) {
        if (affine::defined_outside(outer, v)) return v;
        auto it = inv_map.find(v);
        if (it == inv_map.end() || it->second == v) break;
        v = it->second;
    }
    return v;
}

// Resolve `v` inside a loop nest through already-known invariant params and
// single-predecessor pass-through block parameters (e.g. join blocks after
// inner loops).
Value* resolve_chain(const std::unordered_map<const Value*, Value*>& inv_map, Value* v) {
    for (int depth = 0; v && depth < 16; ++depth) {
        auto it = inv_map.find(v);
        if (it != inv_map.end() && it->second != v) {
            v = it->second;
            continue;
        }
        if (v->is_block_param() && v->defining_block()) {
            BasicBlock* bb = v->defining_block();
            if (bb->predecessors().size() == 1) {
                Instruction* pt = bb->predecessors()[0]->terminator();
                if (pt) {
                    Value* incoming = nullptr;
                    int edges = 0;
                    for_each_edge(*pt, [&](const BranchTarget& bt) {
                        if (bt.block == bb && v->param_index() < bt.args.size()) {
                            incoming = bt.args[v->param_index()];
                            ++edges;
                        }
                    });
                    if (edges == 1 && incoming && incoming != v) {
                        v = incoming;
                        continue;
                    }
                }
            }
        }
        break;
    }
    return v;
}

void collect_invariant_params(const LoopInfo& cur, std::unordered_map<const Value*, Value*>& inv_map) {
    // Bottom-up: resolve inner sub-loops first so outer latches passing an
    // inner loop's unchanged header param back to the outer header resolve.
    for (const auto& sub : cur.sub_loops()) {
        if (sub) collect_invariant_params(*sub, inv_map);
    }
    BasicBlock* hdr = cur.header();
    if (!hdr || cur.latches().size() != 1) return;
    BasicBlock* latch = cur.latches()[0];
    Instruction* lt = latch ? latch->terminator() : nullptr;
    BasicBlock* ph = nullptr;
    bool single_entry = true;
    for (BasicBlock* pred : hdr->predecessors()) {
        if (!pred || cur.contains(pred)) continue;
        if (ph && ph != pred) { single_entry = false; break; }
        ph = pred;
    }
    Instruction* pht = single_entry && ph ? ph->terminator() : nullptr;
    if (lt && lt->opcode() == Opcode::br && lt->branch_target().block == hdr &&
        lt->branch_target().args.size() == hdr->param_count() &&
        pht && pht->opcode() == Opcode::br && pht->branch_target().block == hdr &&
        pht->branch_target().args.size() == hdr->param_count()) {
        for (size_t i = 0; i < hdr->param_count(); ++i) {
            Value* p = hdr->param(i);
            Value* next = lt->branch_target().args[i];
            if (next == p || resolve_chain(inv_map, next) == p) {
                inv_map[p] = pht->branch_target().args[i];
            }
        }
    }
}

bool is_outer_inv_or_const(const LoopInfo& outer, const Value* v) {
    int64_t k = 0;
    return v && (affine::defined_outside(outer, v) || affine::is_int_constant(v, k));
}

Value* strip_sext_inv(const LoopInfo& outer, const std::unordered_map<const Value*, Value*>& inv_map, Value* v) {
    v = resolve_inv(outer, inv_map, v);
    if (v && v->is_instruction() && v->defining_instruction() &&
        v->defining_instruction()->opcode() == Opcode::sext_i64 &&
        v->defining_instruction()->operand_count() == 1) {
        Value* inner = resolve_inv(outer, inv_map, v->defining_instruction()->operand(0));
        if (inner && affine::defined_outside(outer, inner)) return inner;
    }
    return v;
}

void collect_inner_ivs(const LoopInfo& outer, const LoopInfo& cur,
                       const std::unordered_map<const Value*, Value*>& inv_map,
                       std::unordered_map<const Value*, InnerIV>& out) {
    for (const auto& sub : cur.sub_loops()) {
        if (!sub) continue;
        BasicBlock* hdr = sub->header();
        if (hdr && sub->latches().size() == 1) {
            BasicBlock* latch = sub->latches()[0];
            Instruction* lt = latch ? latch->terminator() : nullptr;
            BasicBlock* ph = nullptr;
            bool one_entry = true;
            for (BasicBlock* pred : hdr->predecessors()) {
                if (!pred || sub->contains(pred)) continue;
                if (ph && ph != pred) { one_entry = false; break; }
                ph = pred;
            }
            Instruction* pht = one_entry && ph ? ph->terminator() : nullptr;
            Instruction* ht = hdr->terminator();
            if (lt && lt->opcode() == Opcode::br && lt->branch_target().block == hdr &&
                lt->branch_target().args.size() == hdr->param_count() &&
                pht && pht->opcode() == Opcode::br && pht->branch_target().block == hdr &&
                pht->branch_target().args.size() == hdr->param_count() &&
                ht && ht->opcode() == Opcode::br_if) {
                const bool stays_true = sub->contains(ht->true_target().block);
                if (stays_true != sub->contains(ht->false_target().block)) {
                    Value* cond = ht->operand(0);
                    Instruction* cmp = cond && cond->is_instruction() ? cond->defining_instruction() : nullptr;
                    if (cmp && cmp->operand_count() == 2) {
                        Opcode op = cmp->opcode();
                        if (!stays_true) {
                            if (op == Opcode::sge) op = Opcode::slt;
                            else if (op == Opcode::sgt) op = Opcode::sle;
                            else if (op == Opcode::uge) op = Opcode::ult;
                            else if (op == Opcode::ugt) op = Opcode::ule;
                            else op = Opcode::unreachable;
                        }
                        if (op == Opcode::slt || op == Opcode::sle || op == Opcode::ult || op == Opcode::ule) {
                            Value* lhs = cmp->operand(0);
                            if (lhs && lhs->is_instruction() && lhs->defining_instruction() &&
                                lhs->defining_instruction()->opcode() == Opcode::sext_i64) {
                                lhs = lhs->defining_instruction()->operand(0);
                            }
                            if (lhs && lhs->is_block_param() && lhs->defining_block() == hdr &&
                                (lhs->type() == Type::i32() || lhs->type() == Type::i64())) {
                                const size_t idx = lhs->param_index();
                                Value* next = lt->branch_target().args[idx];
                                Instruction* inc = next && next->is_instruction() ? next->defining_instruction() : nullptr;
                                int64_t step = 0;
                                if (inc && inc->opcode() == Opcode::add &&
                                    ((inc->operand(0) == lhs && affine::is_int_constant(inc->operand(1), step)) ||
                                     (inc->operand(1) == lhs && affine::is_int_constant(inc->operand(0), step))) &&
                                    step == 1) {
                                    Value* init = resolve_inv(outer, inv_map, pht->branch_target().args[idx]);
                                    Value* lim = resolve_inv(outer, inv_map, cmp->operand(1));
                                    if (is_outer_inv_or_const(outer, init) && is_outer_inv_or_const(outer, lim)) {
                                        InnerIV iiv;
                                        iiv.iv = lhs;
                                        iiv.init = init;
                                        iiv.limit = lim;
                                        iiv.inclusive = (op == Opcode::sle || op == Opcode::ule);
                                        iiv.is_unsigned = (op == Opcode::ult || op == Opcode::ule);
                                        out[lhs] = iiv;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        collect_inner_ivs(outer, *sub, inv_map, out);
    }
}

struct IdxLin {
    std::map<std::pair<const Value*, Value*>, int64_t> iv_terms;
    std::map<Value*, int64_t> inv_terms;
    int64_t c = 0;
    bool uses_i32 = false;
    bool i32_zext = false;
};

bool accum_idx(IdxLin& dst, const IdxLin& src, int64_t factor) {
    int64_t t = 0;
    for (const auto& [k, v] : src.iv_terms) {
        if (!affine::checked_mul(v, factor, t) || !affine::checked_add(dst.iv_terms[k], t, dst.iv_terms[k])) return false;
    }
    for (const auto& [k, v] : src.inv_terms) {
        if (!affine::checked_mul(v, factor, t) || !affine::checked_add(dst.inv_terms[k], t, dst.inv_terms[k])) return false;
    }
    if (!affine::checked_mul(src.c, factor, t) || !affine::checked_add(dst.c, t, dst.c)) return false;
    dst.uses_i32 |= src.uses_i32;
    dst.i32_zext |= src.i32_zext;
    return true;
}

void prune_idx(IdxLin& l) {
    for (auto it = l.iv_terms.begin(); it != l.iv_terms.end();) it = it->second == 0 ? l.iv_terms.erase(it) : std::next(it);
    for (auto it = l.inv_terms.begin(); it != l.inv_terms.end();) it = it->second == 0 ? l.inv_terms.erase(it) : std::next(it);
}

bool parse_idx_expr(const LoopInfo& outer, const Value* outer_iv,
                    const std::unordered_map<const Value*, Value*>& inv_map,
                    const std::unordered_map<const Value*, InnerIV>& inner_ivs,
                    Value* v, IdxLin& out, int depth = 0) {
    if (!v || depth > 16) return false;
    int64_t k = 0;
    if (affine::is_int_constant(v, k)) {
        out.c = k;
        return true;
    }
    if (v == outer_iv || inner_ivs.count(v)) {
        out.iv_terms[{v, nullptr}] = 1;
        if (v->type() == Type::i32()) out.uses_i32 = true;
        return true;
    }
    Value* rv = resolve_inv(outer, inv_map, v);
    if (rv && affine::defined_outside(outer, rv)) {
        if (rv->is_instruction() && rv->defining_instruction()) {
            const Instruction* d = rv->defining_instruction();
            if (d->opcode() == Opcode::sext_i64 && d->operand_count() == 1) {
                return parse_idx_expr(outer, outer_iv, inv_map, inner_ivs, d->operand(0), out, depth + 1);
            }
            if (d->opcode() == Opcode::neg && d->operand_count() == 1) {
                IdxLin a;
                if (parse_idx_expr(outer, outer_iv, inv_map, inner_ivs, d->operand(0), a, depth + 1)) {
                    return accum_idx(out, a, -1);
                }
            }
            if (d->opcode() == Opcode::mul && d->operand_count() == 2) {
                int64_t mk = 0;
                if (affine::is_int_constant(d->operand(1), mk) && std::llabs(mk) <= 64) {
                    IdxLin a;
                    if (parse_idx_expr(outer, outer_iv, inv_map, inner_ivs, d->operand(0), a, depth + 1)) {
                        return accum_idx(out, a, mk);
                    }
                } else if (affine::is_int_constant(d->operand(0), mk) && std::llabs(mk) <= 64) {
                    IdxLin a;
                    if (parse_idx_expr(outer, outer_iv, inv_map, inner_ivs, d->operand(1), a, depth + 1)) {
                        return accum_idx(out, a, mk);
                    }
                }
            }
        }
        out.inv_terms[rv] = 1;
        return true;
    }
    if (!v->is_instruction() || !v->defining_instruction()) return false;
    const Instruction* inst = v->defining_instruction();
    const Opcode op = inst->opcode();
    if (op == Opcode::sext_i64 || op == Opcode::zext_i64) {
        if (!parse_idx_expr(outer, outer_iv, inv_map, inner_ivs, inst->operand(0), out, depth + 1)) return false;
        out.uses_i32 = true;
        if (op == Opcode::zext_i64) out.i32_zext = true;
        return true;
    }
    if (op == Opcode::add || op == Opcode::sub) {
        IdxLin a, b;
        if (!parse_idx_expr(outer, outer_iv, inv_map, inner_ivs, inst->operand(0), a, depth + 1) ||
            !parse_idx_expr(outer, outer_iv, inv_map, inner_ivs, inst->operand(1), b, depth + 1)) {
            return false;
        }
        if (inst->type() == Type::i32()) out.uses_i32 = true;
        return accum_idx(out, a, 1) && accum_idx(out, b, op == Opcode::add ? 1 : -1);
    }
    if (op == Opcode::shl) {
        int64_t s = 0;
        if (!affine::is_int_constant(inst->operand(1), s) || s < 0 || s > 20) return false;
        IdxLin a;
        if (!parse_idx_expr(outer, outer_iv, inv_map, inner_ivs, inst->operand(0), a, depth + 1)) return false;
        if (inst->type() == Type::i32()) out.uses_i32 = true;
        return accum_idx(out, a, int64_t{1} << s);
    }
    if (op == Opcode::mul) {
        Value* lhs = inst->operand(0);
        Value* rhs = inst->operand(1);
        if (affine::is_int_constant(lhs, k)) std::swap(lhs, rhs);
        if (affine::is_int_constant(rhs, k)) {
            IdxLin a;
            if (!parse_idx_expr(outer, outer_iv, inv_map, inner_ivs, lhs, a, depth + 1)) return false;
            if (inst->type() == Type::i32()) out.uses_i32 = true;
            return accum_idx(out, a, k);
        }
        Value* r0 = strip_sext_inv(outer, inv_map, lhs);
        Value* r1 = strip_sext_inv(outer, inv_map, rhs);
        Value* sym = nullptr;
        Value* other = nullptr;
        if (r1 && affine::defined_outside(outer, r1)) { sym = r1; other = lhs; }
        else if (r0 && affine::defined_outside(outer, r0)) { sym = r0; other = rhs; }
        else return false;
        IdxLin a;
        if (!parse_idx_expr(outer, outer_iv, inv_map, inner_ivs, other, a, depth + 1) || !a.inv_terms.empty()) {
            return false;
        }
        if (inst->type() == Type::i32()) out.uses_i32 = true;
        out.uses_i32 |= a.uses_i32;
        out.i32_zext |= a.i32_zext;
        for (const auto& [key, coeff] : a.iv_terms) {
            if (key.second != nullptr) return false;
            if (!affine::checked_add(out.iv_terms[{key.first, sym}], coeff, out.iv_terms[{key.first, sym}])) return false;
        }
        if (a.c != 0) {
            if (!affine::checked_add(out.inv_terms[sym], a.c, out.inv_terms[sym])) return false;
        }
        return true;
    }
    return false;
}

struct StructAccess {
    enum class Kind : uint8_t { Invariant, Linear1D, Row2D, Inner2D };
    Kind kind = Kind::Invariant;
    bool is_store = false;
    Value* base = nullptr;
    Value* row_stride = nullptr;
    int64_t const_stride = 1;
    const InnerIV* row_iv = nullptr;
    const InnerIV* col_iv = nullptr;
    int64_t row_off = 0;
    int64_t col_off = 0;
    int64_t byte_off = 0;
    int64_t scale = 1;
    int64_t i32_factor = 1;
    int64_t elem_size = 1;
    bool uses_i32 = false;
    bool i32_zext = false;
};

bool classify_mem_access(const Instruction& inst, const LoopInfo& outer, const Value* outer_iv,
                         const std::unordered_map<const Value*, Value*>& inv_map,
                         const std::unordered_map<const Value*, InnerIV>& inner_ivs,
                         StructAccess& out) {
    out = StructAccess{};
    out.is_store = affine::is_plain_store(inst.opcode());
    out.elem_size = static_cast<int64_t>(inst.memory_type().size_in_bytes());
    if (out.elem_size <= 0 || out.elem_size > 64) return false;
    out.byte_off = inst.offset();

    Value* base = nullptr;
    Value* idx_val = nullptr;
    int64_t scale = 1;
    const Opcode op = inst.opcode();
    if (op == Opcode::load_indexed || op == Opcode::store_indexed) {
        base = resolve_inv(outer, inv_map, inst.operand(0));
        idx_val = inst.operand(1);
        scale = inst.scale() > 0 ? static_cast<int64_t>(inst.scale()) : 1;
    } else if (op == Opcode::load || op == Opcode::store) {
        Value* ptr = resolve_inv(outer, inv_map, inst.operand(0));
        if (ptr && affine::defined_outside(outer, ptr)) {
            base = ptr;
        } else if (inst.operand(0) && inst.operand(0)->is_instruction() && inst.operand(0)->defining_instruction()) {
            const Instruction* pd = inst.operand(0)->defining_instruction();
            if (pd->opcode() == Opcode::add && pd->operand_count() == 2) {
                Value* b0 = resolve_inv(outer, inv_map, pd->operand(0));
                Value* b1 = resolve_inv(outer, inv_map, pd->operand(1));
                Value* off = nullptr;
                if (b0 && affine::defined_outside(outer, b0)) { base = b0; off = pd->operand(1); }
                else if (b1 && affine::defined_outside(outer, b1)) { base = b1; off = pd->operand(0); }
                if (base && off) {
                    idx_val = off;
                    scale = 1;
                    if (off->is_instruction() && off->defining_instruction()) {
                        const Instruction* od = off->defining_instruction();
                        int64_t k = 0;
                        if (od->opcode() == Opcode::shl && affine::is_int_constant(od->operand(1), k) && k >= 0 && k <= 6) {
                            idx_val = od->operand(0);
                            scale = int64_t{1} << k;
                        } else if (od->opcode() == Opcode::mul && affine::is_int_constant(od->operand(1), k) && k > 0 && k <= 64) {
                            idx_val = od->operand(0);
                            scale = k;
                        } else if (od->opcode() == Opcode::mul && affine::is_int_constant(od->operand(0), k) && k > 0 && k <= 64) {
                            idx_val = od->operand(1);
                            scale = k;
                        }
                    }
                }
            }
        }
    } else {
        return false;
    }
    int64_t ignored_c = 0;
    if (!base || !affine::defined_outside(outer, base) || affine::is_int_constant(base, ignored_c)) return false;
    if (scale <= 0 || scale > 64) return false;
    out.base = base;
    out.scale = scale;

    if (!idx_val) {
        out.kind = StructAccess::Kind::Invariant;
        return true;
    }

    IdxLin lin;
    if (!parse_idx_expr(outer, outer_iv, inv_map, inner_ivs, idx_val, lin)) return false;
    prune_idx(lin);
    out.uses_i32 = lin.uses_i32;
    out.i32_zext = lin.i32_zext;

    if (lin.iv_terms.empty()) {
        if (!lin.inv_terms.empty()) return false;
        int64_t extra_bytes = 0;
        if (!affine::checked_mul(lin.c, scale, extra_bytes) ||
            !affine::checked_add(out.byte_off, extra_bytes, out.byte_off)) {
            return false;
        }
        out.kind = StructAccess::Kind::Invariant;
        return true;
    }

    bool has_outer = false;
    Value* outer_sym = nullptr;
    int64_t outer_coef = 0;
    const InnerIV* inner_row = nullptr;
    Value* inner_row_sym = nullptr;
    int64_t inner_row_coef = 0;
    const InnerIV* inner_col = nullptr;

    for (const auto& [key, coeff] : lin.iv_terms) {
        const Value* iv = key.first;
        Value* sym = key.second;
        if (iv == outer_iv) {
            if (has_outer) return false;
            has_outer = true;
            outer_sym = sym;
            outer_coef = coeff;
        } else {
            auto it = inner_ivs.find(iv);
            if (it == inner_ivs.end()) return false;
            if (sym != nullptr || coeff > 1) {
                if (inner_row) return false;
                inner_row = &it->second;
                inner_row_sym = sym;
                inner_row_coef = coeff;
            } else if (coeff == 1) {
                if (inner_col) return false;
                inner_col = &it->second;
            } else {
                return false;
            }
        }
    }

    if (has_outer) {
        if (outer_sym != nullptr && outer_coef > 1 && outer_coef <= 16 && !inner_col) {
            // Interleaved channel 2D access, e.g. RGBA `(y * w + x) * 4 + c`.
            const int64_t K = outer_coef;
            const InnerIV* scaled_col = nullptr;
            if (inner_row) {
                if (inner_row_sym != nullptr || inner_row_coef != K) return false;
                scaled_col = inner_row;
            }
            int64_t row_off = 0;
            for (const auto& [sym, c] : lin.inv_terms) {
                if (sym != outer_sym || c % K != 0) return false;
                row_off += c / K;
            }
            int64_t new_scale = 0;
            if (!affine::checked_mul(scale, K, new_scale) || new_scale > 64) return false;
            const int64_t col_off = lin.c >= 0 ? (lin.c / K) : -((-lin.c + K - 1) / K);
            const int64_t sub_off = lin.c - col_off * K;
            int64_t extra_bytes = 0;
            if (!affine::checked_mul(sub_off, scale, extra_bytes) ||
                !affine::checked_add(out.byte_off, extra_bytes, out.byte_off)) {
                return false;
            }
            out.scale = new_scale;
            out.i32_factor = K;
            out.kind = StructAccess::Kind::Row2D;
            out.row_stride = outer_sym;
            out.const_stride = 0;
            out.row_off = row_off;
            out.col_iv = scaled_col;
            out.col_off = col_off;
            return true;
        }
        if (inner_row) return false;
        if (outer_sym == nullptr && outer_coef == 1 && !inner_col && lin.inv_terms.empty()) {
            out.kind = StructAccess::Kind::Linear1D;
            out.col_off = lin.c;
            return true;
        }
        if (outer_sym != nullptr && outer_coef == 1) {
            int64_t row_off = 0;
            for (const auto& [sym, c] : lin.inv_terms) {
                if (sym != outer_sym) return false;
                row_off += c;
            }
            out.kind = StructAccess::Kind::Row2D;
            out.row_stride = outer_sym;
            out.const_stride = 0;
            out.row_off = row_off;
            out.col_iv = inner_col;
            out.col_off = lin.c;
            return true;
        }
        if (outer_sym == nullptr && outer_coef > 1 && lin.inv_terms.empty()) {
            out.kind = StructAccess::Kind::Row2D;
            out.row_stride = nullptr;
            out.const_stride = outer_coef;
            out.row_off = 0;
            out.col_iv = inner_col;
            out.col_off = lin.c;
            return true;
        }
        return false;
    }

    if (inner_row) {
        if (inner_row_sym != nullptr && inner_row_coef == 1) {
            int64_t row_off = 0;
            for (const auto& [sym, c] : lin.inv_terms) {
                if (sym != inner_row_sym) return false;
                row_off += c;
            }
            out.kind = StructAccess::Kind::Inner2D;
            out.row_iv = inner_row;
            out.row_stride = inner_row_sym;
            out.const_stride = 0;
            out.row_off = row_off;
            out.col_iv = inner_col;
            out.col_off = lin.c;
            return true;
        }
        if (inner_row_sym == nullptr && inner_row_coef > 1 && lin.inv_terms.empty()) {
            out.kind = StructAccess::Kind::Inner2D;
            out.row_iv = inner_row;
            out.row_stride = nullptr;
            out.const_stride = inner_row_coef;
            out.row_off = 0;
            out.col_iv = inner_col;
            out.col_off = lin.c;
            return true;
        }
        return false;
    }
    if (inner_col && lin.inv_terms.empty()) {
        out.kind = StructAccess::Kind::Inner2D;
        out.row_iv = inner_col;
        out.row_stride = nullptr;
        out.const_stride = 1;
        out.row_off = 0;
        out.col_iv = nullptr;
        out.col_off = lin.c;
        return true;
    }
    return false;
}

} // namespace

bool is_unchanged_outer_param(const LoopInfo& loop, const Value* param, Value* next) {
    if (next == param) return true;
    std::unordered_map<const Value*, Value*> inv_map;
    for (const auto& sub : loop.sub_loops()) {
        if (sub) collect_invariant_params(*sub, inv_map);
    }
    return resolve_chain(inv_map, next) == param;
}

bool analyze_structured_parallel_memory(
    const Function& fn,
    const LoopInfo& loop,
    const AliasAnalysis& aa,
    ParallelLoopInfo& pli
) {
    std::unordered_map<const Value*, Value*> inv_map;
    collect_invariant_params(loop, inv_map);
    std::unordered_map<const Value*, InnerIV> inner_ivs;
    collect_inner_ivs(loop, loop, inv_map, inner_ivs);

    std::vector<StructAccess> accesses;
    for (BasicBlock* bb : loop.blocks()) {
        for (Instruction* inst : *bb) {
            if (!affine::is_plain_memory_access(inst->opcode())) continue;
            StructAccess sa;
            if (!classify_mem_access(*inst, loop, pli.iv_param, inv_map, inner_ivs, sa)) return false;
            accesses.push_back(sa);
        }
    }
    if (accesses.empty()) return true;

    std::vector<Value*> bases;
    std::unordered_map<Value*, std::vector<size_t>> by_base;
    for (size_t i = 0; i < accesses.size(); ++i) {
        Value* b = accesses[i].base;
        if (!by_base.count(b)) bases.push_back(b);
        by_base[b].push_back(i);
    }

    auto make_range = [&](const StructAccess& a) {
        ParallelLoopInfo::BufferRange br;
        br.base = a.base;
        br.scale = a.scale;
        br.i32_factor = a.i32_factor;
        br.max_elem_size = a.elem_size;
        br.min_byte_off = a.byte_off;
        br.max_byte_off = a.byte_off;
        br.needs_i32_nowrap = a.uses_i32;
        br.i32_zext = a.i32_zext;
        if (a.kind == StructAccess::Kind::Invariant) {
            br.is_invariant = true;
            return br;
        }
        if (a.kind == StructAccess::Kind::Linear1D) {
            br.row_init = pli.init_iv;
            br.row_limit = pli.limit_val;
            br.row_inclusive = (pli.cmp_opcode == Opcode::sle || pli.cmp_opcode == Opcode::ule);
            br.row_unsigned = (pli.cmp_opcode == Opcode::ult || pli.cmp_opcode == Opcode::ule);
            br.const_stride = 1;
            br.min_col_off = a.col_off;
            br.max_col_off = a.col_off;
            return br;
        }
        if (a.kind == StructAccess::Kind::Row2D) {
            br.row_init = pli.init_iv;
            br.row_limit = pli.limit_val;
            br.row_inclusive = (pli.cmp_opcode == Opcode::sle || pli.cmp_opcode == Opcode::ule);
            br.row_unsigned = (pli.cmp_opcode == Opcode::ult || pli.cmp_opcode == Opcode::ule);
            br.row_stride = a.row_stride;
            br.const_stride = a.const_stride;
            br.min_row_off = a.row_off;
            br.max_row_off = a.row_off;
            if (a.col_iv) {
                br.col_init = a.col_iv->init;
                br.col_limit = a.col_iv->limit;
                br.col_inclusive = a.col_iv->inclusive;
                br.col_unsigned = a.col_iv->is_unsigned;
            }
            br.min_col_off = a.col_off;
            br.max_col_off = a.col_off;
            return br;
        }
        br.row_init = a.row_iv->init;
        br.row_limit = a.row_iv->limit;
        br.row_inclusive = a.row_iv->inclusive;
        br.row_unsigned = a.row_iv->is_unsigned;
        br.row_stride = a.row_stride;
        br.const_stride = a.const_stride;
        br.min_row_off = a.row_off;
        br.max_row_off = a.row_off;
        if (a.col_iv) {
            br.col_init = a.col_iv->init;
            br.col_limit = a.col_iv->limit;
            br.col_inclusive = a.col_iv->inclusive;
            br.col_unsigned = a.col_iv->is_unsigned;
        }
        br.min_col_off = a.col_off;
        br.max_col_off = a.col_off;
        return br;
    };

    auto same_range_shape = [](const ParallelLoopInfo::BufferRange& x, const ParallelLoopInfo::BufferRange& y) {
        return x.base == y.base && x.is_invariant == y.is_invariant && x.row_init == y.row_init &&
               x.row_limit == y.row_limit && x.row_inclusive == y.row_inclusive && x.row_unsigned == y.row_unsigned &&
               x.row_stride == y.row_stride && x.const_stride == y.const_stride && x.col_init == y.col_init &&
               x.col_limit == y.col_limit && x.col_inclusive == y.col_inclusive && x.col_unsigned == y.col_unsigned &&
               x.scale == y.scale && x.i32_factor == y.i32_factor;
    };

    struct BaseInfo {
        Value* base = nullptr;
        bool has_store = false;
        std::vector<ParallelLoopInfo::BufferRange> ranges;
    };
    std::vector<BaseInfo> base_infos;
    std::vector<ParallelLoopInfo::RowDisjointGuard> row_guards;

    for (Value* b : bases) {
        BaseInfo bi;
        bi.base = b;
        const auto& idxs = by_base[b];
        for (size_t i : idxs) bi.has_store |= accesses[i].is_store;

        if (bi.has_store) {
            const StructAccess& first = accesses[idxs[0]];
            if (first.kind != StructAccess::Kind::Linear1D && first.kind != StructAccess::Kind::Row2D) return false;
            if (first.scale < first.elem_size) return false;
            int64_t min_c = first.col_off, max_c = first.col_off;
            bool any_i32 = false, any_zext = false;
            for (size_t i : idxs) {
                const StructAccess& a = accesses[i];
                const bool sub_slot_ok = (a.byte_off == first.byte_off) ||
                                         (first.byte_off >= 0 && first.byte_off + first.elem_size <= first.scale &&
                                          a.byte_off >= 0 && a.byte_off + a.elem_size <= a.scale);
                if (a.kind != first.kind || a.scale != first.scale || !sub_slot_ok ||
                    a.elem_size != first.elem_size || a.i32_factor != first.i32_factor) {
                    return false;
                }
                if (a.kind == StructAccess::Kind::Row2D) {
                    if (a.row_off != 0 || a.row_stride != first.row_stride || a.const_stride != first.const_stride) {
                        return false;
                    }
                }
                min_c = std::min(min_c, a.col_off);
                max_c = std::max(max_c, a.col_off);
                any_i32 |= a.uses_i32;
                any_zext |= a.i32_zext;
            }
            if (first.kind == StructAccess::Kind::Linear1D) {
                if (max_c - min_c >= pli.step) return false;
                if (any_i32) {
                    ParallelLoopInfo::RowDisjointGuard g;
                    g.const_stride = 1;
                    g.min_col_off = min_c;
                    g.max_col_off = max_c;
                    g.needs_i32_nowrap = true;
                    g.i32_zext = any_zext;
                    row_guards.push_back(g);
                }
            } else {
                std::vector<ParallelLoopInfo::RowDisjointGuard> local_guards;
                for (size_t i : idxs) {
                    const StructAccess& a = accesses[i];
                    Value* ci = a.col_iv ? a.col_iv->init : nullptr;
                    Value* cl = a.col_iv ? a.col_iv->limit : nullptr;
                    bool inc = a.col_iv ? a.col_iv->inclusive : false;
                    bool uns = a.col_iv ? a.col_iv->is_unsigned : false;
                    bool merged = false;
                    for (auto& g : local_guards) {
                        if (g.col_init == ci && g.col_limit == cl && g.col_inclusive == inc &&
                            g.col_unsigned == uns && g.i32_factor == a.i32_factor) {
                            g.min_col_off = std::min(g.min_col_off, a.col_off);
                            g.max_col_off = std::max(g.max_col_off, a.col_off);
                            g.needs_i32_nowrap |= a.uses_i32;
                            g.i32_zext |= a.i32_zext;
                            merged = true;
                            break;
                        }
                    }
                    if (!merged) {
                        ParallelLoopInfo::RowDisjointGuard g;
                        g.row_stride = a.row_stride;
                        g.const_stride = a.const_stride;
                        g.col_init = ci;
                        g.col_limit = cl;
                        g.col_inclusive = inc;
                        g.col_unsigned = uns;
                        g.min_col_off = a.col_off;
                        g.max_col_off = a.col_off;
                        g.i32_factor = a.i32_factor;
                        g.needs_i32_nowrap = a.uses_i32;
                        g.i32_zext = a.i32_zext;
                        local_guards.push_back(g);
                    }
                }
                for (const auto& g : local_guards) row_guards.push_back(g);
            }
        }

        for (size_t i : idxs) {
            ParallelLoopInfo::BufferRange br = make_range(accesses[i]);
            bool merged = false;
            for (auto& ex : bi.ranges) {
                if (same_range_shape(ex, br)) {
                    ex.min_row_off = std::min(ex.min_row_off, br.min_row_off);
                    ex.max_row_off = std::max(ex.max_row_off, br.max_row_off);
                    ex.min_col_off = std::min(ex.min_col_off, br.min_col_off);
                    ex.max_col_off = std::max(ex.max_col_off, br.max_col_off);
                    ex.min_byte_off = std::min(ex.min_byte_off, br.min_byte_off);
                    ex.max_byte_off = std::max(ex.max_byte_off, br.max_byte_off);
                    ex.max_elem_size = std::max(ex.max_elem_size, br.max_elem_size);
                    ex.needs_i32_nowrap |= br.needs_i32_nowrap;
                    ex.i32_zext |= br.i32_zext;
                    merged = true;
                    break;
                }
            }
            if (!merged) bi.ranges.push_back(br);
        }
        base_infos.push_back(std::move(bi));
    }

    std::vector<ParallelLoopInfo::AliasRangeGuard> alias_guards;
    for (size_t i = 0; i < base_infos.size(); ++i) {
        for (size_t j = i + 1; j < base_infos.size(); ++j) {
            if (!base_infos[i].has_store && !base_infos[j].has_store) continue;
            if (affine::distinct_objects(aa, base_infos[i].base, base_infos[j].base)) continue;
            if (base_infos[i].base->type() != base_infos[j].base->type()) return false;
            for (const auto& ra : base_infos[i].ranges) {
                for (const auto& rb : base_infos[j].ranges) {
                    alias_guards.push_back({ra, rb});
                }
            }
        }
    }

    if ((!row_guards.empty() || !alias_guards.empty()) && header_param_used_after_loop(fn, loop)) {
        return false;
    }
    pli.row_guards = std::move(row_guards);
    pli.alias_guards = std::move(alias_guards);
    return true;
}

} // namespace brass::detail
