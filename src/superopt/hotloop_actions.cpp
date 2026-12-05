#include <brass/superopt/hotloop_actions.hpp>
#include <brass/codegen/div_magic.hpp>
#include <brass/mir/block.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/cfg_simplify.hpp>
#include <brass/mir/dense_id_map.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/egraph.hpp>
#include <brass/mir/fma_opt.hpp>
#include <brass/mir/gvn.hpp>
#include <brass/mir/instruction.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <brass/mir/loop_opt.hpp>
#include <brass/mir/loop_unroll.hpp>
#include <brass/mir/loop_vectorize.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/mir/scalar_opt.hpp>
#include <brass/mir/sccp.hpp>
#include <brass/mir/select_opt.hpp>
#include <brass/mir/slp_vectorize.hpp>
#include <brass/mir/superopt.hpp>
#include <brass/mir/topology_opt.hpp>
#include <brass/mir/uses.hpp>
#include <brass/mir/verifier.hpp>
#include <algorithm>
#include <bit>
#include <cstdint>
#include <vector>

namespace brass::superopt {

namespace {

bool is_iconst(const Value* v, int64_t& out) noexcept {
    const Instruction* inst = v ? v->defining_instruction() : nullptr;
    if (!inst) return false;
    if (inst->opcode() == Opcode::iconst_i32 || inst->opcode() == Opcode::iconst_i64) {
        out = inst->imm_i64();
        return true;
    }
    return false;
}

bool match_and_pair(const Value* v, Value*& x, Value*& y) noexcept {
    const Instruction* inst = v ? v->defining_instruction() : nullptr;
    if (!inst || inst->opcode() != Opcode::and_ || inst->operand_count() != 2) return false;
    x = inst->operand(0);
    y = inst->operand(1);
    return x != nullptr && y != nullptr;
}

bool same_unordered_pair(Value* a, Value* b, Value* c, Value* d) noexcept {
    return (a == c && b == d) || (a == d && b == c);
}

// Match ((a & b) OP (a & c)) OP (b & c) for OP in {xor_, or_} (any association).
bool match_majority3(const Instruction* root, Value*& out_a, Value*& out_b, Value*& out_c) noexcept {
    const Opcode op = root->opcode();
    if ((op != Opcode::xor_ && op != Opcode::or_) || root->operand_count() != 2) return false;
    if (root->type() != Type::i32() && root->type() != Type::i64()) return false;

    auto try_split = [&](const Value* inner_v, const Value* leaf_v) -> bool {
        const Instruction* inner = inner_v ? inner_v->defining_instruction() : nullptr;
        if (!inner || inner->opcode() != op || inner->operand_count() != 2) return false;
        Value *p0 = nullptr, *p1 = nullptr;
        Value *q0 = nullptr, *q1 = nullptr;
        Value *r0 = nullptr, *r1 = nullptr;
        if (!match_and_pair(inner->operand(0), p0, p1)) return false;
        if (!match_and_pair(inner->operand(1), q0, q1)) return false;
        if (!match_and_pair(leaf_v, r0, r1)) return false;

        Value* cand[6] = {p0, p1, q0, q1, r0, r1};
        Value* uniq[3] = {nullptr, nullptr, nullptr};
        int n = 0;
        for (Value* v : cand) {
            bool seen = false;
            for (int k = 0; k < n; ++k) {
                if (uniq[k] == v) { seen = true; break; }
            }
            if (!seen) {
                if (n == 3) return false;
                uniq[n++] = v;
            }
        }
        if (n != 3) return false;
        Value* a = uniq[0];
        Value* b = uniq[1];
        Value* c = uniq[2];
        bool has_ab = same_unordered_pair(p0, p1, a, b) || same_unordered_pair(q0, q1, a, b) || same_unordered_pair(r0, r1, a, b);
        bool has_ac = same_unordered_pair(p0, p1, a, c) || same_unordered_pair(q0, q1, a, c) || same_unordered_pair(r0, r1, a, c);
        bool has_bc = same_unordered_pair(p0, p1, b, c) || same_unordered_pair(q0, q1, b, c) || same_unordered_pair(r0, r1, b, c);
        if (has_ab && has_ac && has_bc) {
            out_a = a;
            out_b = b;
            out_c = c;
            return true;
        }
        return false;
    };

    return try_split(root->operand(0), root->operand(1)) ||
           try_split(root->operand(1), root->operand(0));
}

} // namespace

std::string_view hotloop_action_name(HotloopAction act) noexcept {
    switch (act) {
        case HotloopAction::LicmCleanup:                   return "LicmCleanup";
        case HotloopAction::IvsrPointerWalk:               return "IvsrPointerWalk";
        case HotloopAction::Unroll2:                       return "Unroll2";
        case HotloopAction::Unroll4:                       return "Unroll4";
        case HotloopAction::Unroll8:                       return "Unroll8";
        case HotloopAction::Unroll2ReductionJam:           return "Unroll2ReductionJam";
        case HotloopAction::Unroll4ReductionJam:           return "Unroll4ReductionJam";
        case HotloopAction::VectorizeSimd128:              return "VectorizeSimd128";
        case HotloopAction::VectorizeAvx2_256:             return "VectorizeAvx2_256";
        case HotloopAction::SlpBlockVectorize:             return "SlpBlockVectorize";
        case HotloopAction::ConstOrPow2UdivStrengthReduce: return "ConstOrPow2UdivStrengthReduce";
        case HotloopAction::DiamondToBranchlessSelect:     return "DiamondToBranchlessSelect";
        case HotloopAction::BitwiseLogicCompress:          return "BitwiseLogicCompress";
        case HotloopAction::EGraphSaturate:                return "EGraphSaturate";
        case HotloopAction::MirSuperoptAndTopology:        return "MirSuperoptAndTopology";
        case HotloopAction::FmaFusion:                     return "FmaFusion";
        case HotloopAction::SccpAndGvn:                    return "SccpAndGvn";
        case HotloopAction::AssociativeTreeBalance:        return "AssociativeTreeBalance";
        case HotloopAction::LoadAheadSchedule:             return "LoadAheadSchedule";
        case HotloopAction::SwarAsciiByteScan:             return "SwarAsciiByteScan";
    }
    return "Unknown";
}

bool apply_bitwise_majority_compress(Function& fn, uint32_t* rewrites_out) {
    bool changed = false;
    uint32_t count = 0;
    Builder b(fn);

    for (BasicBlock* bb : fn.blocks()) {
        std::vector<Instruction*> work;
        work.reserve(bb->instruction_count());
        for (Instruction* inst : *bb) work.push_back(inst);

        for (Instruction* inst : work) {
            Value *a = nullptr, *bv = nullptr, *c = nullptr;
            if (!inst->result() || !match_majority3(inst, a, bv, c)) continue;
            b.position_before(inst);
            Value* ab = b.build_and(a, bv);
            Value* axb = b.build_xor(a, bv);
            Value* c_axb = b.build_and(c, axb);
            Value* maj = b.build_or(ab, c_axb);
            replace_all_uses(fn, inst->result(), maj);
            changed = true;
            ++count;
        }
    }
    if (changed) {
        eliminate_dead_code(fn);
        if (rewrites_out) *rewrites_out += count;
    }
    return changed;
}

bool apply_pow2_and_const_udiv_reduce(Function& fn, uint32_t* pow2_out, uint32_t* const_out) {
    bool changed = false;
    uint32_t p2_cnt = 0;
    uint32_t c_cnt = 0;
    Builder b(fn);

    for (BasicBlock* bb : fn.blocks()) {
        std::vector<Instruction*> work;
        work.reserve(bb->instruction_count());
        for (Instruction* inst : *bb) work.push_back(inst);

        for (Instruction* inst : work) {
            const Opcode op = inst->opcode();
            if ((op != Opcode::udiv && op != Opcode::umod) || !inst->result() || inst->operand_count() != 2) continue;
            const Type ty = inst->type();
            if (ty != Type::i32() && ty != Type::i64()) continue;

            Value* lhs = inst->operand(0);
            Value* rhs = inst->operand(1);

            // Case 1: rhs == shl(1, s) where s is masked to < bit_width
            if (Instruction* shl_i = rhs ? rhs->defining_instruction() : nullptr;
                shl_i && shl_i->opcode() == Opcode::shl && shl_i->operand_count() == 2) {
                int64_t one = 0;
                if (is_iconst(shl_i->operand(0), one) && one == 1) {
                    Value* s = shl_i->operand(1);
                    const int64_t max_mask = (ty == Type::i32()) ? 31 : 63;
                    bool safe_shift = false;
                    int64_t sc = 0;
                    if (is_iconst(s, sc) && sc >= 0 && sc <= max_mask) {
                        safe_shift = true;
                    } else if (Instruction* am = s ? s->defining_instruction() : nullptr;
                               am && am->opcode() == Opcode::and_ && am->operand_count() == 2) {
                        int64_t m = 0;
                        if ((is_iconst(am->operand(1), m) || is_iconst(am->operand(0), m)) &&
                            m >= 0 && m <= max_mask) {
                            safe_shift = true;
                        }
                    }
                    if (safe_shift) {
                        b.position_before(inst);
                        Value* repl = nullptr;
                        if (op == Opcode::udiv) {
                            repl = b.build_lshr(lhs, s);
                        } else {
                            Value* one_v = (ty == Type::i32()) ? b.build_iconst_i32(1) : b.build_iconst_i64(1);
                            Value* mask = b.build_sub(rhs, one_v);
                            repl = b.build_and(lhs, mask);
                        }
                        replace_all_uses(fn, inst->result(), repl);
                        changed = true;
                        ++p2_cnt;
                        continue;
                    }
                }
            }

            // Case 2: constant divisor
            int64_t d_imm = 0;
            if (!is_iconst(rhs, d_imm)) continue;
            if (ty == Type::i32()) {
                uint32_t d = static_cast<uint32_t>(d_imm);
                if (d == 0) continue;
                b.position_before(inst);
                if (d == 1) {
                    Value* repl = (op == Opcode::udiv) ? lhs : b.build_iconst_i32(0);
                    replace_all_uses(fn, inst->result(), repl);
                    changed = true;
                    ++p2_cnt;
                    continue;
                }
                if (std::has_single_bit(d)) {
                    uint32_t sh = static_cast<uint32_t>(std::countr_zero(d));
                    Value* repl = (op == Opcode::udiv)
                        ? b.build_lshr(lhs, b.build_iconst_i32(static_cast<int32_t>(sh)))
                        : b.build_and(lhs, b.build_iconst_i32(static_cast<int32_t>(d - 1u)));
                    replace_all_uses(fn, inst->result(), repl);
                    changed = true;
                    ++p2_cnt;
                    continue;
                }
                if (codegen::takes_unsigned_div_magic32(d)) {
                    auto mg = codegen::unsigned_div_magic32(d);
                    Value* x_in = (mg.pre_shift > 0)
                        ? b.build_lshr(lhs, b.build_iconst_i32(static_cast<int32_t>(mg.pre_shift)))
                        : lhs;
                    Value* lhs64 = b.build_zext_i64(x_in);
                    Value* mul64 = b.build_mul(lhs64, b.build_iconst_i64(static_cast<int64_t>(mg.multiplier)));
                    Value* hi32 = b.build_trunc_i32(b.build_lshr(mul64, b.build_iconst_i64(32)));
                    Value* q = nullptr;
                    if (!mg.needs_add) {
                        q = (mg.post_shift > 0)
                            ? b.build_lshr(hi32, b.build_iconst_i32(static_cast<int32_t>(mg.post_shift)))
                            : hi32;
                    } else {
                        Value* diff = b.build_sub(x_in, hi32);
                        Value* half = b.build_lshr(diff, b.build_iconst_i32(1));
                        Value* sum = b.build_add(half, hi32);
                        q = (mg.post_shift > 1)
                            ? b.build_lshr(sum, b.build_iconst_i32(static_cast<int32_t>(mg.post_shift - 1)))
                            : sum;
                    }
                    Value* repl = (op == Opcode::udiv)
                        ? q
                        : b.build_sub(lhs, b.build_mul(q, b.build_iconst_i32(static_cast<int32_t>(d))));
                    replace_all_uses(fn, inst->result(), repl);
                    changed = true;
                    ++c_cnt;
                }
            } else {
                uint64_t d = static_cast<uint64_t>(d_imm);
                if (d == 0) continue;
                b.position_before(inst);
                if (d == 1) {
                    Value* repl = (op == Opcode::udiv) ? lhs : b.build_iconst_i64(0);
                    replace_all_uses(fn, inst->result(), repl);
                    changed = true;
                    ++p2_cnt;
                } else if (std::has_single_bit(d)) {
                    uint32_t sh = static_cast<uint32_t>(std::countr_zero(d));
                    Value* repl = (op == Opcode::udiv)
                        ? b.build_lshr(lhs, b.build_iconst_i64(static_cast<int64_t>(sh)))
                        : b.build_and(lhs, b.build_iconst_i64(static_cast<int64_t>(d - 1ULL)));
                    replace_all_uses(fn, inst->result(), repl);
                    changed = true;
                    ++p2_cnt;
                }
            }
        }
    }

    if (changed) {
        eliminate_dead_code(fn);
        if (pow2_out) *pow2_out += p2_cnt;
        if (const_out) *const_out += c_cnt;
    }
    return changed;
}

bool apply_swar_ascii_prefix_transform(Function& fn, uint32_t* rewrites_out) {
    if (fn.param_count() != 2 || fn.return_type() != Type::i64()) return false;
    if (!fn.param_type(0).is_pointer_or_gcref() || fn.param_type(1) != Type::i64()) return false;

    DominatorTree dom(fn);
    LoopAnalysis la(fn, dom);
    auto all_loops = la.post_order_loops();
    if (all_loops.size() != 1) return false;
    const LoopInfo* lp = all_loops[0];
    BasicBlock* hdr = lp->header();
    if (!hdr || hdr->param_count() != 1 || hdr->param(0)->type() != Type::i64()) return false;

    BasicBlock* entry = fn.entry_block();
    if (!entry || entry == hdr) return false;
    Value* p_param = entry->param(0);
    Value* n_param = entry->param(1);
    Value* i_param = hdr->param(0);

    Instruction* entry_term = entry->terminator();
    if (!entry_term || entry_term->opcode() != Opcode::br ||
        entry_term->branch_target().block != hdr || entry_term->branch_target().args.size() != 1) {
        return false;
    }
    int64_t init_i = -1;
    if (!is_iconst(entry_term->branch_target().args[0], init_i) || init_i != 0) return false;

    Instruction* hdr_term = hdr->terminator();
    if (!hdr_term || hdr_term->opcode() != Opcode::br_if || hdr_term->operand_count() != 1) return false;
    Instruction* hdr_cmp = hdr_term->operand(0) ? hdr_term->operand(0)->defining_instruction() : nullptr;
    if (!hdr_cmp || (hdr_cmp->opcode() != Opcode::slt && hdr_cmp->opcode() != Opcode::ult) ||
        hdr_cmp->operand_count() != 2 || hdr_cmp->operand(0) != i_param || hdr_cmp->operand(1) != n_param) {
        return false;
    }
    const bool is_signed_cmp = (hdr_cmp->opcode() == Opcode::slt);
    BasicBlock* body = hdr_term->true_target().block;
    BasicBlock* exit_bb = hdr_term->false_target().block;
    if (!body || !exit_bb || body == hdr || exit_bb == hdr) return false;

    Instruction* exit_term = exit_bb->terminator();
    if (!exit_term || exit_term->opcode() != Opcode::ret || exit_term->operand_count() != 1) return false;
    const bool exit_uses_param = (exit_bb->param_count() == 1 && exit_term->operand(0) == exit_bb->param(0));
    if (!exit_uses_param && !(exit_bb->param_count() == 0 && exit_term->operand(0) == i_param)) {
        return false;
    }

    Instruction* load_inst = nullptr;
    for (Instruction* inst : *body) {
        if (inst->opcode() == Opcode::load && inst->type() == Type::i8()) {
            load_inst = inst;
            break;
        }
        if (inst->opcode() == Opcode::store || inst->opcode() == Opcode::store_indexed ||
            inst->opcode() == Opcode::call) {
            return false;
        }
    }
    if (!load_inst || !load_inst->result() || load_inst->operand_count() != 1 || load_inst->offset() != 0) return false;
    Instruction* addr_add = load_inst->operand(0) ? load_inst->operand(0)->defining_instruction() : nullptr;
    if (!addr_add || addr_add->opcode() != Opcode::add || addr_add->operand_count() != 2) return false;
    if (!((addr_add->operand(0) == p_param && addr_add->operand(1) == i_param) ||
          (addr_add->operand(1) == p_param && addr_add->operand(0) == i_param))) {
        return false;
    }

    Instruction* body_term = body->terminator();
    if (!body_term || body_term->opcode() != Opcode::br_if || body_term->operand_count() != 1) return false;
    Instruction* ascii_cmp = body_term->operand(0) ? body_term->operand(0)->defining_instruction() : nullptr;
    if (!ascii_cmp || ascii_cmp->operand_count() != 2) return false;

    bool valid_ascii_test = false;
    bool cont_on_true = true;
    auto unwrap_byte = [&](Value* v) -> bool {
        if (v == load_inst->result()) return true;
        if (Instruction* cv = v ? v->defining_instruction() : nullptr;
            cv && (cv->opcode() == Opcode::zext_i64 || cv->opcode() == Opcode::sext_i64)) {
            return cv->operand(0) == load_inst->result();
        }
        return false;
    };
    if (ascii_cmp->opcode() == Opcode::eq || ascii_cmp->opcode() == Opcode::ne) {
        int64_t zero = -1;
        Instruction* and_i = ascii_cmp->operand(0) ? ascii_cmp->operand(0)->defining_instruction() : nullptr;
        if (and_i && and_i->opcode() == Opcode::and_ && is_iconst(ascii_cmp->operand(1), zero) && zero == 0) {
            int64_t mask = 0;
            if ((unwrap_byte(and_i->operand(0)) && is_iconst(and_i->operand(1), mask) && mask == 0x80) ||
                (unwrap_byte(and_i->operand(1)) && is_iconst(and_i->operand(0), mask) && mask == 0x80)) {
                valid_ascii_test = true;
                cont_on_true = (ascii_cmp->opcode() == Opcode::eq);
            }
        }
    } else if (ascii_cmp->opcode() == Opcode::ult) {
        int64_t c128 = 0;
        if (unwrap_byte(ascii_cmp->operand(0)) && is_iconst(ascii_cmp->operand(1), c128) && c128 == 128) {
            valid_ascii_test = true;
            cont_on_true = true;
        }
    }
    if (!valid_ascii_test) return false;

    BranchTarget& cont_tgt = cont_on_true ? body_term->true_target() : body_term->false_target();
    BranchTarget& fail_tgt = cont_on_true ? body_term->false_target() : body_term->true_target();
    BasicBlock* cont_bb = cont_tgt.block;
    BasicBlock* fail_bb = fail_tgt.block;
    if (fail_bb != exit_bb) return false;

    Value* step_val = nullptr;
    if (cont_bb == hdr) {
        if (cont_tgt.args.size() != 1) return false;
        step_val = cont_tgt.args[0];
    } else {
        Instruction* ct = cont_bb->terminator();
        if (!ct || ct->opcode() != Opcode::br || ct->branch_target().block != hdr ||
            ct->branch_target().args.size() != 1) {
            return false;
        }
        step_val = ct->branch_target().args[0];
    }
    Instruction* step_add = step_val ? step_val->defining_instruction() : nullptr;
    int64_t one = 0;
    if (!step_add || step_add->opcode() != Opcode::add || step_add->operand_count() != 2 ||
        !((step_add->operand(0) == i_param && is_iconst(step_add->operand(1), one) && one == 1) ||
          (step_add->operand(1) == i_param && is_iconst(step_add->operand(0), one) && one == 1))) {
        return false;
    }

    // Build 8-byte SWAR main loop before the existing scalar tail loop.
    Builder b(fn);
    BasicBlock* swar_hdr = b.append_block("swar_hdr");
    BasicBlock* swar_body = b.append_block("swar_body");
    Value* si = b.add_block_param(swar_hdr, Type::i64());

    entry_term->branch_target().block = swar_hdr;

    b.position_at_end(swar_hdr);
    Value* c8 = b.build_iconst_i64(8);
    Value* si_p8 = b.build_add(si, c8);
    Value* has8 = is_signed_cmp ? b.build_sge(n_param, c8) : b.build_uge(n_param, c8);
    Value* lim = b.build_sub(n_param, c8);
    Value* in_lim = is_signed_cmp ? b.build_sle(si, lim) : b.build_ule(si, lim);
    Value* can_swar = b.build_and(has8, in_lim);
    b.build_br_if(can_swar, swar_body, {}, hdr, {si});

    b.position_at_end(swar_body);
    Value* ptr8 = b.build_add(p_param, si);
    Value* word = b.build_load(Type::i64(), ptr8, 0);
    Value* mask80 = b.build_iconst_i64(static_cast<int64_t>(0x8080808080808080ULL));
    Value* hi_bits = b.build_and(word, mask80);
    Value* all_ascii = b.build_eq(hi_bits, b.build_iconst_i64(0));
    b.build_br_if(all_ascii, swar_hdr, {si_p8}, hdr, {si});

    fn.rebuild_cfg_predecessors();
    if (rewrites_out) *rewrites_out += 1;
    return true;
}

bool apply_associative_tree_balance(Function& fn) {
    bool changed = false;
    auto uses = compute_use_counts(fn);
    Builder b(fn);

    for (BasicBlock* bb : fn.blocks()) {
        std::vector<Instruction*> work;
        work.reserve(bb->instruction_count());
        for (Instruction* inst : *bb) work.push_back(inst);

        for (Instruction* root : work) {
            const Opcode op = root->opcode();
            if (op != Opcode::add && op != Opcode::xor_ && op != Opcode::and_ && op != Opcode::or_) continue;
            if (!root->type().is_integer() || root->operand_count() != 2) continue;

            Value* op0 = root->operand(0);
            Instruction* n2 = op0 ? op0->defining_instruction() : nullptr;
            if (!n2 || n2->opcode() != op || n2->parent() != bb || uses[op0] != 1) continue;
            Value* n2_op0 = n2->operand(0);
            Instruction* n1 = n2_op0 ? n2_op0->defining_instruction() : nullptr;
            if (!n1 || n1->opcode() != op || n1->parent() != bb || uses[n2_op0] != 1) continue;

            Value* v_c = n2->operand(1);
            Value* v_d = root->operand(1);
            if (!v_c || !v_d) continue;

            b.position_before(root);
            Value* cd = nullptr;
            if (op == Opcode::add) cd = b.build_add(v_c, v_d);
            else if (op == Opcode::xor_) cd = b.build_xor(v_c, v_d);
            else if (op == Opcode::and_) cd = b.build_and(v_c, v_d);
            else cd = b.build_or(v_c, v_d);

            root->set_operand(0, n1->result());
            root->set_operand(1, cd);
            changed = true;
            break;
        }
    }
    if (changed) eliminate_dead_code(fn);
    return changed;
}

bool apply_load_ahead_schedule(Function& fn) {
    bool changed = false;
    for (BasicBlock* bb : fn.blocks()) {
        bool has_store_or_call = false;
        for (Instruction* inst : *bb) {
            Opcode op = inst->opcode();
            if (op == Opcode::store || op == Opcode::store_indexed || op == Opcode::vstore ||
                op == Opcode::call || op == Opcode::call_indirect || op == Opcode::patchable_call ||
                op == Opcode::guard || op == Opcode::safepoint) {
                has_store_or_call = true;
                break;
            }
        }
        if (has_store_or_call || bb->instruction_count() < 4) continue;

        std::vector<Instruction*> loads;
        for (Instruction* inst : *bb) {
            if (inst->opcode() == Opcode::load || inst->opcode() == Opcode::vload) {
                loads.push_back(inst);
            }
        }
        for (Instruction* ld : loads) {
            Value* base = ld->operand(0);
            Instruction* def = (base && base->defining_instruction() && base->defining_instruction()->parent() == bb)
                ? base->defining_instruction() : nullptr;
            if (def) {
                if (def->next() != ld) {
                    bb->remove_instruction(ld);
                    bb->insert_after(ld, def);
                    changed = true;
                }
            } else if (bb->head() != ld) {
                bb->remove_instruction(ld);
                bb->prepend_instruction(ld);
                changed = true;
            }
        }
    }
    return changed;
}

uint32_t compute_legal_hotloop_actions(const Function& fn, uint32_t depth) {
    if (!fn.entry_block() || fn.block_count() == 0) return 0;
    uint32_t mask = 0;

    DominatorTree dom(const_cast<Function&>(fn));
    LoopAnalysis la(const_cast<Function&>(fn), dom);
    const size_t nloops = la.post_order_loops().size();

    bool has_udiv = false, has_fp_mul = false, has_fp_add = false;
    bool has_bitwise = false, has_load_i8 = false, has_load = false;
    bool has_branch_in_loop = false, has_vec = false, has_store = false;
    size_t total_insts = 0;

    for (const BasicBlock* bb : fn.blocks()) {
        total_insts += bb->instruction_count();
        for (const Instruction* ip : *bb) {
            Opcode op = ip->opcode();
            if (op == Opcode::udiv || op == Opcode::umod) has_udiv = true;
            if (op == Opcode::mul && ip->type().is_float()) has_fp_mul = true;
            if ((op == Opcode::add || op == Opcode::sub) && ip->type().is_float()) has_fp_add = true;
            if (op == Opcode::and_ || op == Opcode::or_ || op == Opcode::xor_) has_bitwise = true;
            if (op == Opcode::load || op == Opcode::load_indexed) {
                has_load = true;
                if (ip->type() == Type::i8()) has_load_i8 = true;
            }
            if (op == Opcode::store || op == Opcode::store_indexed) has_store = true;
            if (op == Opcode::vadd || op == Opcode::vload || op == Opcode::vmul) has_vec = true;
            if (op == Opcode::br_if) has_branch_in_loop = true;
        }
    }

    auto enable = [&](HotloopAction a) { mask |= (1u << static_cast<uint32_t>(a)); };

    enable(HotloopAction::LicmCleanup);
    enable(HotloopAction::SccpAndGvn);
    if (total_insts <= 260) {
        enable(HotloopAction::EGraphSaturate);
        enable(HotloopAction::MirSuperoptAndTopology);
    }
    if (nloops >= 1) {
        enable(HotloopAction::IvsrPointerWalk);
        if (nloops == 1 && total_insts <= 180 && depth < 3) {
            enable(HotloopAction::Unroll2);
            enable(HotloopAction::Unroll4);
            enable(HotloopAction::Unroll2ReductionJam);
            enable(HotloopAction::Unroll4ReductionJam);
            if (total_insts <= 80) enable(HotloopAction::Unroll8);
        }
        if (nloops == 1 && !has_vec && has_load && depth < 2) {
            enable(HotloopAction::VectorizeSimd128);
            enable(HotloopAction::VectorizeAvx2_256);
        }
        if (has_branch_in_loop && fn.block_count() >= 5) {
            enable(HotloopAction::DiamondToBranchlessSelect);
        }
        if (has_load_i8 && nloops == 1 && fn.param_count() == 2 && fn.return_type() == Type::i64()) {
            enable(HotloopAction::SwarAsciiByteScan);
        }
    }
    if (total_insts >= 10 && total_insts <= 240) {
        enable(HotloopAction::SlpBlockVectorize);
        enable(HotloopAction::AssociativeTreeBalance);
    }
    if (has_udiv) enable(HotloopAction::ConstOrPow2UdivStrengthReduce);
    if (has_bitwise) enable(HotloopAction::BitwiseLogicCompress);
    if (has_fp_mul && has_fp_add) enable(HotloopAction::FmaFusion);
    if (has_load && !has_store) enable(HotloopAction::LoadAheadSchedule);

    return mask;
}

bool apply_hotloop_action(Function& fn, Module& mod, HotloopAction act) {
    bool changed = false;
    switch (act) {
        case HotloopAction::LicmCleanup: {
            LoopCleanupOptions o;
            o.licm = true;
            o.fold_and_dce = true;
            changed = loop_cleanup(fn, o);
            break;
        }
        case HotloopAction::IvsrPointerWalk: {
            changed = strength_reduce_induction_variables(fn);
            if (changed) scalar_cleanup(fn);
            break;
        }
        case HotloopAction::Unroll2: {
            DominatorTree dom(fn);
            LoopUnrollOptions o;
            o.unroll_factor = 2;
            o.enable_reduction_jam = false;
            changed = loop_unroll_pass(fn, dom, o);
            break;
        }
        case HotloopAction::Unroll4: {
            DominatorTree dom(fn);
            LoopUnrollOptions o;
            o.unroll_factor = 4;
            o.enable_reduction_jam = false;
            changed = loop_unroll_pass(fn, dom, o);
            break;
        }
        case HotloopAction::Unroll8: {
            DominatorTree dom(fn);
            LoopUnrollOptions o;
            o.unroll_factor = 8;
            o.enable_reduction_jam = true;
            changed = loop_unroll_pass(fn, dom, o);
            break;
        }
        case HotloopAction::Unroll2ReductionJam: {
            DominatorTree dom(fn);
            LoopUnrollOptions o;
            o.unroll_factor = 2;
            o.enable_reduction_jam = true;
            changed = loop_unroll_pass(fn, dom, o);
            break;
        }
        case HotloopAction::Unroll4ReductionJam: {
            DominatorTree dom(fn);
            LoopUnrollOptions o;
            o.unroll_factor = 4;
            o.enable_reduction_jam = true;
            changed = loop_unroll_pass(fn, dom, o);
            break;
        }
        case HotloopAction::VectorizeSimd128: {
            DominatorTree dom(fn);
            LoopVectorizeOptions o;
            o.enable_i32x4 = true;
            o.enable_f32x4 = true;
            o.enable_f64x2 = true;
            o.enable_avx2 = false;
            o.vector_width = 4;
            changed = loop_vectorize_pass(fn, dom, o);
            break;
        }
        case HotloopAction::VectorizeAvx2_256: {
            DominatorTree dom(fn);
            LoopVectorizeOptions o;
            o.enable_i32x4 = true;
            o.enable_f32x4 = true;
            o.enable_f64x2 = true;
            o.enable_avx2 = true;
            o.vector_width = 8;
            changed = loop_vectorize_pass(fn, dom, o);
            break;
        }
        case HotloopAction::SlpBlockVectorize: {
            SlpOptions o;
            o.enable_f32x4 = true;
            o.enable_i32x4 = true;
            o.enable_f64x2 = true;
            changed = slp_vectorize_function(fn, o);
            break;
        }
        case HotloopAction::ConstOrPow2UdivStrengthReduce: {
            changed = apply_pow2_and_const_udiv_reduce(fn);
            break;
        }
        case HotloopAction::DiamondToBranchlessSelect: {
            changed = simplify_cfg_diamonds(fn, 16);
            if (changed) cfg_simplify_function(fn, CfgSimplifyOptions{});
            break;
        }
        case HotloopAction::BitwiseLogicCompress: {
            changed = apply_bitwise_majority_compress(fn);
            break;
        }
        case HotloopAction::EGraphSaturate: {
            SuperoptOptions so;
            so.enable_egraph = true;
            so.egraph_max_enodes = 384;
            so.egraph_max_iters = 3;
            so.max_sat_conflicts = 1500;
            changed = run_mir_egraph_superopt(fn, mod, so);
            break;
        }
        case HotloopAction::MirSuperoptAndTopology: {
            bool c1 = run_topology_opt(fn, mod, TopologyOptOptions{});
            SuperoptOptions so;
            so.enable_egraph = false;
            so.max_sat_conflicts = 1500;
            bool c2 = run_mir_superopt(fn, mod, so);
            changed = c1 || c2;
            break;
        }
        case HotloopAction::FmaFusion: {
            changed = fma_opt_pass(fn, FmaOptOptions{});
            break;
        }
        case HotloopAction::SccpAndGvn: {
            bool c1 = gvn_function(fn);
            SccpOptions so;
            so.enable_guard_elim = true;
            bool c2 = sccp_function(fn, so);
            bool c3 = cfg_simplify_function(fn, CfgSimplifyOptions{});
            changed = c1 || c2 || c3;
            break;
        }
        case HotloopAction::AssociativeTreeBalance: {
            changed = apply_associative_tree_balance(fn);
            break;
        }
        case HotloopAction::LoadAheadSchedule: {
            changed = apply_load_ahead_schedule(fn);
            break;
        }
        case HotloopAction::SwarAsciiByteScan: {
            changed = apply_swar_ascii_prefix_transform(fn);
            break;
        }
    }

    if (!changed) return false;
    fn.rebuild_cfg_predecessors();
    return verify_function(fn);
}

} // namespace brass::superopt
