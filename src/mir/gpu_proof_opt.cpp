#include <brass/mir/gpu_opt.hpp>

#include <brass/mir/block.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/instruction.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/mir/uses.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/target/gpu_intrinsics.hpp>
#include <brass/verify/gpu_kernel_prover.hpp>

#include <algorithm>
#include <cstdint>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace brass {

namespace {

struct RangeU32 {
    uint64_t lo = 0;
    uint64_t hi = 0xFFFFFFFFULL;

    bool is_nonneg_i32() const noexcept { return lo <= hi && hi < 0x80000000ULL; }
    bool is_pos_i32() const noexcept { return lo >= 1 && lo <= hi && hi < 0x80000000ULL; }
};

RangeU32 full_u32() noexcept { return {0, 0xFFFFFFFFULL}; }

void tighten_range(std::unordered_map<const Value*, RangeU32>& map, const Value* v, RangeU32 r) {
    if (!v || r.lo > r.hi) return;
    auto it = map.find(v);
    if (it == map.end()) {
        map.emplace(v, r);
    } else {
        it->second.lo = std::max(it->second.lo, r.lo);
        it->second.hi = std::min(it->second.hi, r.hi);
    }
}

RangeU32 get_range(const std::unordered_map<const Value*, RangeU32>& map, const Value* v) noexcept {
    if (!v) return full_u32();
    auto it = map.find(v);
    return (it != map.end()) ? it->second : full_u32();
}

void seed_contract_and_entry_ranges(
    const Function& fn,
    const verify::GpuKernelContract* contract,
    std::unordered_map<const Value*, RangeU32>& ranges) {
    const BasicBlock* entry = fn.entry_block();
    if (!entry || !contract) return;

    for (const auto& pc : contract->param_constraints) {
        if (pc.param_index >= entry->param_count()) continue;
        const Value* pv = entry->param(pc.param_index);
        if (!pv || pv->type() != Type::i32()) continue;
        RangeU32 r{pc.min_val, pc.max_val > 0 ? std::min<uint64_t>(pc.max_val, 0xFFFFFFFFULL) : 0xFFFFFFFFULL};
        tighten_range(ranges, pv, r);
    }

    for (const auto& bs : contract->buffers) {
        if (bs.static_byte_size > 0) continue;
        int32_t raw[3] = {bs.length_param_index, bs.length_param_index2, bs.length_param_index3};
        std::vector<uint32_t> dims;
        for (int32_t d : raw) {
            if (d >= 0 && static_cast<size_t>(d) < entry->param_count()) {
                dims.push_back(static_cast<uint32_t>(d));
            }
        }
        uint64_t scale = std::max<uint64_t>(1, bs.elem_scale);
        uint64_t off = std::min<uint64_t>(bs.elem_offset, verify::kMaxProverDim1D);
        uint64_t avail = verify::kMaxProverDim1D - off;
        auto apply_cap = [&](uint32_t idx, uint64_t cap) {
            const Value* pv = entry->param(idx);
            if (pv && pv->type() == Type::i32()) tighten_range(ranges, pv, {0, cap});
        };
        if (dims.size() == 1) {
            apply_cap(dims[0], avail / scale);
        } else if (dims.size() == 2) {
            apply_cap(dims[0], verify::kMaxProverDim2D);
            apply_cap(dims[1], std::min<uint64_t>(verify::kMaxProverDim2D / scale,
                                                  avail / (verify::kMaxProverDim2D * scale)));
        } else if (dims.size() >= 3) {
            apply_cap(dims[0], verify::kMaxProverDim3D);
            apply_cap(dims[1], verify::kMaxProverDim3D);
            apply_cap(dims[2], std::min<uint64_t>(verify::kMaxProverDim3D / scale,
                                                  avail / (verify::kMaxProverDim3D * verify::kMaxProverDim3D * scale)));
        }
    }
}

RangeU32 infer_intrinsic_range(std::string_view raw_sym, const GpuOptOptions& opts) noexcept {
    const std::string_view sym = target::canonical_gpu_intrinsic(raw_sym);
    if (sym == "ptx_tid_x" || sym == "ptx_tid_y" || sym == "ptx_tid_z") return {0, 1023};
    if (sym == "ptx_ntid_x" || sym == "ptx_ntid_y" || sym == "ptx_ntid_z") return {1, 1024};
    if (sym == "ptx_ctaid_x" || sym == "ptx_ctaid_y" || sym == "ptx_ctaid_z") {
        uint64_t lim = opts.gpu_max_ctaid > 0 ? opts.gpu_max_ctaid - 1 : 65534ULL;
        return {0, lim};
    }
    if (sym == "ptx_nctaid_x" || sym == "ptx_nctaid_y" || sym == "ptx_nctaid_z") {
        return {1, std::max<uint64_t>(1, opts.gpu_max_ctaid)};
    }
    if (sym == "ptx_global_tid_x" || sym == "ptx_global_tid_y" || sym == "ptx_global_tid_z" ||
        sym == "ptx_global_id_x" || sym == "ptx_global_id_y" || sym == "ptx_global_id_z") {
        return {0, opts.gpu_max_global_tid};
    }
    if (sym == "ptx_laneid") return {0, 31};
    return full_u32();
}

bool match_zero_cmp(const Value* cond, const Value*& out_v, bool& out_nonneg_on_true) noexcept {
    if (!cond || !cond->is_instruction()) return false;
    const Instruction* ci = cond->defining_instruction();
    if (!ci || ci->operand_count() != 2) return false;
    auto is_zero = [](const Value* x) {
        return x && x->is_instruction() && x->defining_instruction() &&
               x->defining_instruction()->opcode() == Opcode::iconst_i32 &&
               x->defining_instruction()->imm_i32() == 0;
    };
    const Opcode op = ci->opcode();
    if (op == Opcode::slt && is_zero(ci->operand(1))) {
        out_v = ci->operand(0);
        out_nonneg_on_true = false;
        return true;
    }
    if (op == Opcode::sgt && is_zero(ci->operand(0))) {
        out_v = ci->operand(1);
        out_nonneg_on_true = false;
        return true;
    }
    if (op == Opcode::sge && is_zero(ci->operand(1))) {
        out_v = ci->operand(0);
        out_nonneg_on_true = true;
        return true;
    }
    if (op == Opcode::sle && is_zero(ci->operand(0))) {
        out_v = ci->operand(1);
        out_nonneg_on_true = true;
        return true;
    }
    return false;
}

bool is_const_zero_i32(const Value* v) noexcept {
    return v && v->is_instruction() && v->defining_instruction() &&
           v->defining_instruction()->opcode() == Opcode::iconst_i32 &&
           v->defining_instruction()->imm_i32() == 0;
}

void propagate_i32_ranges(
    const Function& fn,
    const LoopAnalysis& la,
    const GpuOptOptions& opts,
    std::unordered_map<const Value*, RangeU32>& ranges) {
    bool changed = true;
    for (int pass = 0; pass < 8 && changed; ++pass) {
        changed = false;
        auto update = [&](const Value* v, RangeU32 nr) {
            RangeU32 old = get_range(ranges, v);
            tighten_range(ranges, v, nr);
            RangeU32 cur = get_range(ranges, v);
            if (cur.lo != old.lo || cur.hi != old.hi) changed = true;
        };

        for (BasicBlock* bb : fn.blocks()) {
            if (!bb) continue;
            for (const Instruction* inst : *bb) {
                if (!inst || !inst->produces_value()) continue;
                const Value* res = inst->result();
                if (!res || res->type() != Type::i32()) continue;

                switch (inst->opcode()) {
                case Opcode::iconst_i32: {
                    uint64_t u = static_cast<uint32_t>(inst->imm_i32());
                    update(res, {u, u});
                    break;
                }
                case Opcode::call:
                    if (!inst->symbol().empty()) {
                        update(res, infer_intrinsic_range(inst->symbol(), opts));
                    }
                    break;
                case Opcode::and_: {
                    RangeU32 ra = get_range(ranges, inst->operand(0));
                    RangeU32 rb = get_range(ranges, inst->operand(1));
                    update(res, {0, std::min(ra.hi, rb.hi)});
                    break;
                }
                case Opcode::lshr: {
                    RangeU32 ra = get_range(ranges, inst->operand(0));
                    RangeU32 rb = get_range(ranges, inst->operand(1));
                    uint64_t hi = (rb.lo < 32) ? (ra.hi >> rb.lo) : 0;
                    uint64_t lo = (rb.hi < 32) ? (ra.lo >> rb.hi) : 0;
                    update(res, {lo, hi});
                    break;
                }
                case Opcode::udiv: {
                    RangeU32 ra = get_range(ranges, inst->operand(0));
                    RangeU32 rb = get_range(ranges, inst->operand(1));
                    if (rb.lo >= 1) update(res, {ra.lo / rb.hi, ra.hi / rb.lo});
                    break;
                }
                case Opcode::sdiv: {
                    RangeU32 ra = get_range(ranges, inst->operand(0));
                    RangeU32 rb = get_range(ranges, inst->operand(1));
                    if (ra.is_nonneg_i32() && rb.is_pos_i32()) {
                        update(res, {ra.lo / rb.hi, ra.hi / rb.lo});
                    }
                    break;
                }
                case Opcode::umod: {
                    RangeU32 rb = get_range(ranges, inst->operand(1));
                    if (rb.lo >= 1) update(res, {0, rb.hi - 1});
                    break;
                }
                case Opcode::add: {
                    RangeU32 ra = get_range(ranges, inst->operand(0));
                    RangeU32 rb = get_range(ranges, inst->operand(1));
                    if (ra.hi <= 0xFFFFFFFFULL - rb.hi) {
                        update(res, {ra.lo + rb.lo, ra.hi + rb.hi});
                    }
                    break;
                }
                case Opcode::mul: {
                    RangeU32 ra = get_range(ranges, inst->operand(0));
                    RangeU32 rb = get_range(ranges, inst->operand(1));
                    if (ra.hi == 0 || rb.hi <= 0xFFFFFFFFULL / ra.hi) {
                        update(res, {ra.lo * rb.lo, ra.hi * rb.hi});
                    }
                    break;
                }
                case Opcode::shl: {
                    RangeU32 ra = get_range(ranges, inst->operand(0));
                    RangeU32 rb = get_range(ranges, inst->operand(1));
                    if (rb.lo == rb.hi && rb.lo < 32 && ra.hi <= (0xFFFFFFFFULL >> rb.lo)) {
                        update(res, {ra.lo << rb.lo, ra.hi << rb.lo});
                    }
                    break;
                }
                case Opcode::select: {
                    RangeU32 rt = get_range(ranges, inst->operand(1));
                    RangeU32 rf = get_range(ranges, inst->operand(2));
                    update(res, {std::min(rt.lo, rf.lo), std::max(rt.hi, rf.hi)});
                    break;
                }
                default:
                    break;
                }
            }
        }

        // Affine non-negative loop induction variables: init >= 0, positive step, exit guard iv < bound.
        for (const LoopInfo* loop : la.post_order_loops()) {
            if (!loop || !loop->header() || loop->latches().size() != 1) continue;
            const BasicBlock* hdr = loop->header();
            const BasicBlock* latch = loop->latches()[0];
            const Instruction* hterm = hdr->terminator();
            const Instruction* lterm = latch ? latch->terminator() : nullptr;
            if (!hterm || hterm->opcode() != Opcode::br_if || !lterm || lterm->opcode() != Opcode::br) continue;
            const Instruction* cmp = (hterm->operand(0) && hterm->operand(0)->is_instruction())
                ? hterm->operand(0)->defining_instruction() : nullptr;
            if (!cmp || cmp->operand_count() != 2) continue;
            const Value* iv = cmp->operand(0);
            if (!iv || !iv->is_block_param() || iv->defining_block() != hdr || iv->type() != Type::i32()) continue;
            if (!loop->contains(hterm->true_target().block) || loop->contains(hterm->false_target().block)) continue;

            const size_t pidx = iv->param_index();
            bool init_nonneg = true;
            uint64_t init_lo = 0xFFFFFFFFULL;
            for (const BasicBlock* pred : hdr->predecessors()) {
                if (!pred || !pred->terminator() || loop->contains(pred)) continue;
                for_each_edge(*pred->terminator(), [&](const BranchTarget& bt) {
                    if (bt.block != hdr || pidx >= bt.args.size()) return;
                    RangeU32 ir = get_range(ranges, bt.args[pidx]);
                    if (!ir.is_nonneg_i32()) init_nonneg = false;
                    init_lo = std::min(init_lo, ir.lo);
                });
            }
            const BranchTarget& back = lterm->branch_target();
            if (!init_nonneg || back.block != hdr || pidx >= back.args.size()) continue;
            const Instruction* step_i = (back.args[pidx] && back.args[pidx]->is_instruction())
                ? back.args[pidx]->defining_instruction() : nullptr;
            if (!step_i || step_i->opcode() != Opcode::add || step_i->operand_count() != 2 || step_i->operand(0) != iv) {
                continue;
            }
            RangeU32 sr = get_range(ranges, step_i->operand(1));
            RangeU32 br = get_range(ranges, cmp->operand(1));
            const Opcode cop = cmp->opcode();
            if ((cop == Opcode::ult || (cop == Opcode::slt && br.is_nonneg_i32())) &&
                sr.is_pos_i32() && br.hi > 0 && br.hi < 0x80000000ULL &&
                (br.hi - 1ULL) + sr.hi < 0x80000000ULL) {
                update(iv, {init_lo, br.hi - 1ULL});
            }
        }
    }
}

} // namespace

bool run_proof_guided_gpu_opt(
    Function& fn,
    Module& mod,
    const verify::GpuKernelContract* contract,
    const GpuOptOptions& opts) {
    if (fn.blocks().empty()) return false;
    fn.rebuild_cfg_predecessors();
    DominatorTree dom(fn);
    LoopAnalysis la(fn, dom);

    std::unordered_map<const Value*, RangeU32> ranges;
    seed_contract_and_entry_ranges(fn, contract, ranges);
    propagate_i32_ranges(fn, la, opts, ranges);

    bool changed = false;
    std::vector<Instruction*> work;
    for (BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (Instruction* inst : *bb) {
            if (inst) work.push_back(inst);
        }
    }

    std::unordered_map<const Value*, Value*> replacements;
    auto resolve = [&](Value* v) -> Value* {
        Value* cur = v;
        while (cur) {
            auto it = replacements.find(cur);
            if (it == replacements.end() || it->second == cur) break;
            cur = it->second;
        }
        return cur;
    };
    auto remap_inst = [&](Instruction& inst) {
        if (replacements.empty()) return;
        for_each_use_slot(inst, [&](Value*& slot) {
            if (slot) slot = resolve(slot);
        });
    };

    Builder b(mod);
    b.set_function(&fn);

    for (Instruction* inst : work) {
        if (!inst || !inst->parent()) continue;
        remap_inst(*inst);
        const Opcode op = inst->opcode();
        if ((op == Opcode::sdiv || op == Opcode::smod) && inst->type() == Type::i32() &&
            inst->operand_count() == 2) {
            RangeU32 ra = get_range(ranges, inst->operand(0));
            RangeU32 rb = get_range(ranges, inst->operand(1));
            if (ra.is_nonneg_i32() && rb.is_pos_i32()) {
                b.position_before(inst);
                b.set_current_loc(inst->loc());
                Value* rep = (op == Opcode::sdiv)
                    ? b.build_udiv(inst->operand(0), inst->operand(1))
                    : b.build_umod(inst->operand(0), inst->operand(1));
                replacements[inst->result()] = rep;
                inst->parent()->remove_instruction(inst);
                changed = true;
            }
        } else if (op == Opcode::select && inst->type() == Type::i32() && inst->operand_count() == 3) {
            const Value* v = nullptr;
            bool nonneg_on_true = false;
            if (!match_zero_cmp(inst->operand(0), v, nonneg_on_true) || !v) continue;
            const bool is_lower_clamp = nonneg_on_true
                ? (inst->operand(1) == v && is_const_zero_i32(inst->operand(2)))
                : (is_const_zero_i32(inst->operand(1)) && inst->operand(2) == v);
            if (is_lower_clamp && get_range(ranges, v).is_nonneg_i32()) {
                replacements[inst->result()] = resolve(const_cast<Value*>(v));
                inst->parent()->remove_instruction(inst);
                changed = true;
            }
        }
    }

    if (!replacements.empty()) {
        for (BasicBlock* bb : fn.blocks()) {
            if (!bb) continue;
            for (Instruction* inst : *bb) {
                if (inst) remap_inst(*inst);
            }
        }
    }

    if (changed) {
        b.clear_current_loc();
        fn.rebuild_cfg_predecessors();
        verify_function(fn);
    }
    return changed;
}

} // namespace brass
