#include <brass/verify/regalloc_verify.hpp>

#include <brass/codegen/lir_verifier.hpp>
#include <brass/codegen/live_range.hpp>
#include <brass/mir/module.hpp>
#include <brass/runtime/code_installer.hpp>
#include <brass/runtime/deopt.hpp>
#include <brass/target/aarch64/aarch64_frame.hpp>
#include <brass/target/x64/x64_frame.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace brass::verify {

namespace {

using codegen::FrameInfo;
using codegen::LirBlock;
using codegen::LirFunction;
using codegen::LirInst;
using codegen::LirOpcode;
using codegen::LirOperand;
using codegen::LiveInterval;
using codegen::LivenessAnalysis;
using codegen::PReg;
using codegen::VReg;
using codegen::VRegInfo;

bool slot_span(int32_t slot, uint8_t size, bool is_aarch64, int32_t& lo, int32_t& hi) noexcept {
    const int32_t words = (size == 32) ? 4 : (size == 16 ? 2 : 1);
    if (is_aarch64) {
        lo = slot;
        hi = slot + words - 1;
    } else {
        lo = slot - (words - 1);
        hi = slot;
    }
    return lo >= 0;
}

uint64_t pair_key(uint32_t a, uint32_t b) noexcept {
    return a < b ? (uint64_t{a} << 32) | b : (uint64_t{b} << 32) | a;
}

bool valid_preg(PReg p, bool is_aarch64) noexcept {
    if (!p.is_valid()) return false;
    if (is_aarch64) {
        if (p.is_gpr()) return p.code <= 32;
        if (p.is_xmm()) return p.code < 32;
        return false;
    }
    return p.code < 16;
}

bool is_gc_point_inst(const LirInst& inst) noexcept {
    if (inst.no_gc_point) return false;
    return inst.is_call() || inst.opcode == LirOpcode::Safepoint;
}

// Mirrors EmitContext::analyze_tail_calls() so verify_emitted_stack_map knows
// the exact set of x64 tail calls that emit JMP instead of CALL + StackMapRecord.
bool has_256_operand(const ScratchVector<LirOperand>& ops) noexcept {
    for (const LirOperand& op : ops) {
        if (op.size == 32) return true;
    }
    return false;
}

bool is_identity_preg_move(const LirInst& inst, const LirInst& call) noexcept {
    if (inst.defs.size() != 1 || inst.uses.size() != 1) return false;
    const LirOperand& d = inst.defs[0];
    const LirOperand& u = inst.uses[0];
    if (!d.is_preg() || !u.is_preg() || d.preg_val != u.preg_val) return false;
    switch (inst.opcode) {
        case LirOpcode::Mov:
        case LirOpcode::Movsd:
        case LirOpcode::Movss:
        case LirOpcode::Movaps:
            return d.size == u.size;
        case LirOpcode::Mov32:
            return call.defs.size() == 1 && call.defs[0].size == 4;
        default:
            return false;
    }
}

bool ret_matches_call(const LirInst& ret, const LirInst& call) noexcept {
    if (ret.uses.empty()) return true;
    if (ret.uses.size() != 1 || call.defs.size() != 1) return false;
    const LirOperand& ru = ret.uses[0];
    const LirOperand& cd = call.defs[0];
    return ru.is_preg() && cd.is_preg() && ru.preg_val == cd.preg_val && ru.size == cd.size;
}

std::unordered_set<const LirInst*> predict_x64_tail_calls(const LirFunction& fn, const FrameInfo& layout) {
    std::unordered_set<const LirInst*> tails;
    if (!fn.allow_tail_calls ||
        fn.calling_conv.kind() != CallingConvKind::SysV ||
        layout.local_frame_bytes != 0 ||
        !layout.tagged_locals.empty() ||
        layout.outgoing_arg_space != 0 ||
        fn.forced_saved_gprs != 0 ||
        fn.return_type.is_v256() ||
        !fn.resume_entries.empty()) {
        return tails;
    }
    for (const auto& block : fn.blocks) {
        if (!block) continue;
        const auto& ins = block->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            const LirInst& inst = *ins[i];
            if (inst.opcode != LirOpcode::Call && inst.opcode != LirOpcode::CallIndirect) continue;
            bool ok = !inst.is_invoke && !inst.is_patchable &&
                      inst.live_gcrefs.empty() && !has_256_operand(inst.uses);
            if (ok && inst.opcode == LirOpcode::CallIndirect) {
                ok = !inst.uses.empty() && inst.uses.back().is_preg() && inst.uses.back().preg_val.is_gpr();
            }
            if (ok) {
                size_t j = i + 1;
                while (j < ins.size() &&
                       (ins[j]->opcode == LirOpcode::Nop || is_identity_preg_move(*ins[j], inst))) {
                    ++j;
                }
                ok = (j + 1 == ins.size()) && ins[j]->opcode == LirOpcode::Ret &&
                     ret_matches_call(*ins[j], inst);
            }
            if (ok) tails.insert(&inst);
        }
    }
    return tails;
}

// Collect copy positions from pre-RA LIR (matching LinearScanAllocator::build_coalesce_hints).
std::unordered_map<uint64_t, std::vector<uint32_t>> collect_copy_positions(const LirFunction& pre_ra) {
    std::unordered_map<uint64_t, std::vector<uint32_t>> copies;
    for (const auto& blk : pre_ra.blocks) {
        if (!blk) continue;
        for (const auto& ip : blk->instructions) {
            if (!ip) continue;
            const LirInst& inst = *ip;
            const uint32_t pos = inst.id;
            if (inst.opcode == LirOpcode::ParallelCopy) {
                const size_t n = std::min(inst.defs.size(), inst.uses.size());
                for (size_t i = 0; i < n; ++i) {
                    if (inst.defs[i].is_vreg() && inst.uses[i].is_vreg()) {
                        const VReg d = inst.defs[i].vreg_val;
                        const VReg u = inst.uses[i].vreg_val;
                        if (d.id != u.id && d.reg_class == u.reg_class) {
                            copies[pair_key(d.id, u.id)].push_back(pos);
                        }
                    }
                }
            } else if ((inst.opcode == LirOpcode::Mov || inst.opcode == LirOpcode::Mov32 ||
                        inst.opcode == LirOpcode::Movsd || inst.opcode == LirOpcode::Movss ||
                        inst.opcode == LirOpcode::Movaps || inst.opcode == LirOpcode::Vmovaps ||
                        inst.opcode == LirOpcode::Vmovups) &&
                       inst.defs.size() >= 1 && inst.uses.size() >= 1 &&
                       inst.defs[0].is_vreg() && inst.uses[0].is_vreg()) {
                const VReg d = inst.defs[0].vreg_val;
                const VReg u = inst.uses[0].vreg_val;
                if (d.id != u.id && d.reg_class == u.reg_class) {
                    copies[pair_key(d.id, u.id)].push_back(pos);
                }
            }
        }
    }
    return copies;
}

// Returns true when intervals `a` and `b` strictly interfere (same semantics as
// LinearScanAllocator's slot-sharing contract: odd-only block-boundary touch or
// length <= 1 touch at a direct copy position are non-interfering).
bool intervals_interfere(
    const LiveInterval& a,
    const LiveInterval& b,
    const std::unordered_map<uint64_t, std::vector<uint32_t>>& copies
) {
    if (a.end_id < b.start_id || b.end_id < a.start_id) return false;
    const std::vector<uint32_t>* cp = nullptr;
    if (auto it = copies.find(pair_key(a.vreg.id, b.vreg.id)); it != copies.end()) {
        cp = &it->second;
    }
    size_t ia = 0;
    size_t ib = 0;
    while (ia < a.segments.size() && ib < b.segments.size()) {
        const auto& x = a.segments[ia];
        const auto& y = b.segments[ib];
        const uint32_t lo = std::max(x.start, y.start);
        const uint32_t hi = std::min(x.end, y.end);
        if (lo <= hi) {
            const bool odd_touch = (lo == hi && (lo & 1u) != 0);
            if (!odd_touch) {
                bool at_copy = false;
                if (cp && hi - lo <= 1) {
                    for (uint32_t c : *cp) {
                        if (lo >= c && hi <= c + 1) {
                            at_copy = true;
                            break;
                        }
                    }
                }
                if (!at_copy) return true;
            }
        }
        if (x.end <= y.end) ++ia;
        if (y.end <= x.end) ++ib;
    }
    return false;
}

// Recovers actual rewritten SpillSlot operands from `post_ra` instructions for
// EVERY VReg (including split non-GC VRegs whose piece 0 was in a register so
// `vreg_table[id].is_spilled == false`!). Matches non-copy instructions by
// opcode + operand counts sequentially within each matching block ID.
void harvest_rewritten_spill_slots(
    const LirFunction& pre_ra,
    const LirFunction& post_ra,
    std::unordered_map<uint32_t, std::unordered_set<int32_t>>& vreg_slots
) {
    std::unordered_map<uint32_t, const LirBlock*> post_blocks;
    for (const auto& blk : post_ra.blocks) {
        if (blk) post_blocks[blk->id] = blk.get();
    }
    auto is_split_move = [](LirOpcode op) noexcept {
        return op == LirOpcode::Mov || op == LirOpcode::Mov32 || op == LirOpcode::Movsd ||
               op == LirOpcode::Movss || op == LirOpcode::Movaps || op == LirOpcode::Vmovaps ||
               op == LirOpcode::Vmovups || op == LirOpcode::ParallelCopy;
    };
    for (const auto& pre_blk : pre_ra.blocks) {
        if (!pre_blk) continue;
        auto bit = post_blocks.find(pre_blk->id);
        if (bit == post_blocks.end()) continue;
        const LirBlock& post_blk = *bit->second;
        size_t pi = 0;
        for (const auto& pre_ip : pre_blk->instructions) {
            if (!pre_ip) continue;
            const LirInst& pre_inst = *pre_ip;
            if (is_split_move(pre_inst.opcode)) continue;
            for (size_t scan = pi; scan < post_blk.instructions.size(); ++scan) {
                const LirInst* cand = post_blk.instructions[scan].get();
                if (!cand) continue;
                // LivenessAnalysis assigns unique even IDs (0, 2, 4, ...) preserved by
                // linear_scan_rewrite on original instructions; inserted spill/reload moves
                // keep id == 0. Matching `cand->id == pre_inst.id` prevents desync when
                // rewrite transforms an instruction's opcode (e.g. Movq_gx -> Movsd).
                if (cand->id == pre_inst.id &&
                    cand->opcode == pre_inst.opcode &&
                    cand->defs.size() == pre_inst.defs.size() &&
                    cand->uses.size() == pre_inst.uses.size() &&
                    cand->mir_origin == pre_inst.mir_origin) {
                    for (size_t k = 0; k < pre_inst.defs.size(); ++k) {
                        if (pre_inst.defs[k].is_vreg() && cand->defs[k].is_spill_slot()) {
                            vreg_slots[pre_inst.defs[k].vreg_val.id].insert(cand->defs[k].spill_slot);
                        }
                    }
                    for (size_t k = 0; k < pre_inst.uses.size(); ++k) {
                        if (pre_inst.uses[k].is_vreg() && cand->uses[k].is_spill_slot()) {
                            vreg_slots[pre_inst.uses[k].vreg_val.id].insert(cand->uses[k].spill_slot);
                        }
                    }
                    pi = scan + 1;
                    break;
                }
            }
        }
    }
}

// Mirrors x64_isel_call_guard.cpp and aarch64_isel_call_guard.cpp exactly.
runtime::DeoptValueKind expected_deopt_kind(Type t) noexcept {
    switch (t.kind()) {
        case TypeKind::I8:
        case TypeKind::I16:
        case TypeKind::I32:
        case TypeKind::F16:
        case TypeKind::BF16:
            return runtime::DeoptValueKind::Int32;
        case TypeKind::I64:
            return runtime::DeoptValueKind::Int64;
        case TypeKind::F32:
            return runtime::DeoptValueKind::Float32;
        case TypeKind::F64:
            return runtime::DeoptValueKind::Float64;
        case TypeKind::Ptr:
            return runtime::DeoptValueKind::Pointer;
        case TypeKind::GCRef:
            return runtime::DeoptValueKind::GcRef;
        case TypeKind::Tagged:
            return runtime::DeoptValueKind::Tagged;
        default:
            return runtime::DeoptValueKind::Int64;
    }
}

bool deopt_kind_compatible(Type mir_type, runtime::DeoptValueKind lir_kind) noexcept {
    const runtime::DeoptValueKind expected = expected_deopt_kind(mir_type);
    if (lir_kind == expected) return true;
    if (mir_type.kind() == TypeKind::I32 && lir_kind == runtime::DeoptValueKind::Boolean) return true;
    return false;
}

} // namespace

std::string RegallocVerifyReport::format_summary() const {
    std::ostringstream os;
    if (ok) {
        os << "[regalloc-verify] PASS: vregs=" << vregs_checked
           << ", spill_pairs=" << spill_pairs_checked
           << ", gc_points=" << gc_points_checked
           << ", stack_maps=" << stack_map_records_checked
           << " (roots=" << stack_map_roots_checked << ")"
           << ", deopt_guards=" << deopt_guards_checked;
        return os.str();
    }
    os << "[regalloc-verify] FAIL (" << errors.size() << " error(s)): ";
    if (!errors.empty()) os << errors.front();
    return os.str();
}

RegallocVerifyReport verify_linear_scan_invariants(
    LirFunction& pre_ra,
    const LirFunction& post_ra,
    const CallingConvention& cc,
    const RegallocVerifyOptions& opts
) {
    RegallocVerifyReport rep;
    const bool is_a64 = cc.target().is_aarch64();

    // 0) Verify pre_ra and post_ra share a compatible VReg table.
    if (pre_ra.vreg_table.size() != post_ra.vreg_table.size()) {
        rep.add_error("pre_ra/post_ra vreg_table size mismatch (" +
                      std::to_string(pre_ra.vreg_table.size()) + " vs " +
                      std::to_string(post_ra.vreg_table.size()) + ")");
    } else {
        for (size_t i = 0; i < pre_ra.vreg_table.size(); ++i) {
            const VReg a = pre_ra.vreg_table[i].vreg;
            const VReg b = post_ra.vreg_table[i].vreg;
            if (a.id != b.id || a.reg_class != b.reg_class || a.size != b.size ||
                a.is_gcref != b.is_gcref || a.is_tagged != b.is_tagged) {
                rep.add_error("pre_ra/post_ra vreg_table mismatch at index " + std::to_string(i));
                break;
            }
        }
    }

    // 1) Run structural, callee-saved, clobber dataflow, and GC-slot liveness verifier.
    codegen::LirVerifyResult lir_res = codegen::verify_post_ra_lir(post_ra, cc);
    if (!lir_res.ok) {
        for (const std::string& e : lir_res.errors) rep.add_error(e);
    }

    // 2) Recompute liveness independently on pre_ra and verify pairwise spill-slot
    //    non-interference across BOTH vreg_table metadata AND actual rewritten
    //    SpillSlot operands in post_ra (catching split non-GC VRegs & operand mutations!).
    LivenessAnalysis live(pre_ra);
    live.run();
    const auto copies = collect_copy_positions(pre_ra);

    std::unordered_map<uint32_t, std::unordered_set<int32_t>> vreg_slots;
    for (const VRegInfo& vi : post_ra.vreg_table) {
        ++rep.vregs_checked;
        if (vi.is_spilled && vi.assigned_spill_slot >= 0) {
            vreg_slots[vi.vreg.id].insert(vi.assigned_spill_slot);
        }
    }
    harvest_rewritten_spill_slots(pre_ra, post_ra, vreg_slots);

    struct SpilledEntry {
        uint32_t vreg_id = 0;
        int32_t lo = 0;
        int32_t hi = 0;
        const LiveInterval* iv = nullptr;
    };
    std::vector<SpilledEntry> spilled;
    for (const auto& [vid, slots] : vreg_slots) {
        if (vid >= post_ra.vreg_table.size()) continue;
        const VRegInfo& vi = post_ra.vreg_table[vid];
        const LiveInterval* iv = live.get_interval(vi.vreg);
        if (!iv || iv->segments.empty()) continue;
        for (int32_t slot : slots) {
            int32_t lo = 0, hi = 0;
            if (!slot_span(slot, vi.vreg.size, is_a64, lo, hi)) {
                rep.add_error("Spilled VReg %v" + std::to_string(vi.vreg.id) +
                              " has invalid slot span starting at " + std::to_string(slot));
                continue;
            }
            spilled.push_back(SpilledEntry{vi.vreg.id, lo, hi, iv});
        }
    }

    for (size_t i = 0; i < spilled.size(); ++i) {
        for (size_t j = i + 1; j < spilled.size(); ++j) {
            const auto& a = spilled[i];
            const auto& b = spilled[j];
            if (a.vreg_id == b.vreg_id) continue;
            if (a.hi < b.lo || b.hi < a.lo) continue;
            ++rep.spill_pairs_checked;
            if (intervals_interfere(*a.iv, *b.iv, copies)) {
                rep.add_error("Interfering VRegs %v" + std::to_string(a.vreg_id) +
                              " and %v" + std::to_string(b.vreg_id) +
                              " share overlapping spill slots [" + std::to_string(a.lo) + ".." +
                              std::to_string(a.hi) + "] vs [" + std::to_string(b.lo) + ".." +
                              std::to_string(b.hi) + "]");
            }
        }
    }

    // 3) Check GC points for duplicate live_gcrefs.
    for (const auto& blk : post_ra.blocks) {
        if (!blk) continue;
        for (const auto& ip : blk->instructions) {
            if (!ip || !is_gc_point_inst(*ip)) continue;
            ++rep.gc_points_checked;
            std::unordered_set<uint32_t> seen;
            for (const VReg& v : ip->live_gcrefs) {
                if (!seen.insert(v.id).second) {
                    rep.add_error("Duplicate VReg %v" + std::to_string(v.id) +
                                  " in live_gcrefs at GC point in block '" + blk->name + "'");
                }
            }
        }
    }

    // 4) Optional machine-code clobber verification via the target emitter.
    if (opts.verify_emitter_clobbers && rep.ok) {
        codegen::LirVerifyResult clob_res = is_a64
            ? codegen::verify_aarch64_emitter_clobbers(post_ra, cc.target())
            : codegen::verify_x64_emitter_clobbers(post_ra, cc.target());
        if (!clob_res.ok) {
            for (const std::string& e : clob_res.errors) rep.add_error(e);
        }
    }

    return rep;
}

RegallocVerifyReport verify_emitted_stack_map(
    const LirFunction& post_ra,
    const FunctionStackMap& stack_map,
    const CallingConvention& cc,
    const FrameInfo* emitted_frame,
    const RegallocVerifyOptions& opts
) {
    RegallocVerifyReport rep;
    const bool is_a64 = cc.target().is_aarch64();

    // Mirror EmitContext's callee-saved-gcref slot allocation so both emitted_frame==nullptr
    // and emitted_frame!=nullptr produce exact frame layout and exact CalleeSavedReg offsets!
    FrameInfo layout = emitted_frame ? *emitted_frame : post_ra.frame;
    std::unordered_map<uint8_t, int32_t> x64_callee_gpr_to_slot;
    if (!is_a64) {
        size_t next_slot = post_ra.frame.num_spill_slots;
        for (const auto& block : post_ra.blocks) {
            if (!block) continue;
            for (const auto& inst : block->instructions) {
                if (!inst) continue;
                if (inst->is_call() || inst->opcode == LirOpcode::Safepoint) {
                    for (const auto& v : inst->live_gcrefs) {
                        if (!v.is_valid() || v.id >= post_ra.vreg_table.size()) continue;
                        const auto& info = post_ra.vreg_table[v.id];
                        if (!info.is_spilled && info.assigned_preg.is_valid() && info.assigned_preg.is_gpr()) {
                            const uint8_t code = info.assigned_preg.code;
                            if (x64_callee_gpr_to_slot.find(code) == x64_callee_gpr_to_slot.end()) {
                                const int32_t slot = static_cast<int32_t>(next_slot++);
                                x64_callee_gpr_to_slot[code] = slot;
                                if (!emitted_frame) {
                                    layout.num_spill_slots = next_slot;
                                    layout.spill_slot_is_gcref.push_back(true);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (!emitted_frame) {
        if (is_a64) {
            aarch64::AArch64FrameLayout::compute_layout(layout, cc);
        } else {
            x64::X64FrameLayout::compute_layout(layout, cc);
        }
    }

    // Verify exact slot_area_lo / slot_area_hi against computed frame layout.
    const int32_t expected_lo = is_a64
        ? static_cast<int32_t>(aarch64::AArch64FrameLayout::spill_slot_address(0, layout).offset)
        : x64::X64FrameLayout::local_frame_address(0, layout).disp;
    const int32_t expected_hi = is_a64
        ? static_cast<int32_t>(
              aarch64::AArch64FrameLayout::local_frame_address(static_cast<int32_t>(layout.local_frame_bytes), layout).offset)
        : x64::X64FrameLayout::spill_slot_address(0, layout).disp + 8;

    if (stack_map.slot_area_hi < stack_map.slot_area_lo) {
        rep.add_error("StackMap '" + stack_map.function_name + "' has inverted slot_area [" +
                      std::to_string(stack_map.slot_area_lo) + ", " +
                      std::to_string(stack_map.slot_area_hi) + ")");
    } else if (stack_map.slot_area_lo != expected_lo || stack_map.slot_area_hi != expected_hi) {
        rep.add_error("StackMap '" + stack_map.function_name + "' slot_area [" +
                      std::to_string(stack_map.slot_area_lo) + ", " +
                      std::to_string(stack_map.slot_area_hi) + ") != expected [" +
                      std::to_string(expected_lo) + ", " + std::to_string(expected_hi) + ")");
    }

    // Collect EVERY instruction that x64 / AArch64 emitters call record_gc_point() for:
    //   - every non-tail Call / CallIndirect (INCLUDING no_gc_point calls!)
    //   - every Safepoint
    //   - every GuardExit with twin_exit == true
    const auto x64_tails = is_a64 ? std::unordered_set<const LirInst*>{} : predict_x64_tail_calls(post_ra, layout);
    std::vector<const LirInst*> map_insts;
    for (const auto& blk : post_ra.blocks) {
        if (!blk) continue;
        for (const auto& ip : blk->instructions) {
            if (!ip) continue;
            const bool emits_record =
                ip->opcode == LirOpcode::Safepoint ||
                (ip->opcode == LirOpcode::GuardExit && ip->twin_exit) ||
                ((ip->opcode == LirOpcode::Call || ip->opcode == LirOpcode::CallIndirect) &&
                 !x64_tails.count(ip.get()));
            if (emits_record) map_insts.push_back(ip.get());
        }
    }

    if (stack_map.records.size() != map_insts.size()) {
        rep.add_error("StackMap '" + stack_map.function_name + "' record count (" +
                      std::to_string(stack_map.records.size()) +
                      ") != emitter-expected record count (" + std::to_string(map_insts.size()) + ")");
    }

    // Expected tagged-local roots present in every StackMapRecord.
    std::vector<StackMapRootLocation> tagged_local_roots;
    for (const auto& [start, bytes] : layout.tagged_locals) {
        for (uint32_t off = 0; off + 8 <= bytes; off += 8) {
            const int32_t disp = is_a64
                ? static_cast<int32_t>(
                      aarch64::AArch64FrameLayout::local_frame_address(static_cast<int32_t>(start + off), layout).offset)
                : x64::X64FrameLayout::local_frame_address(static_cast<int32_t>(start + off), layout).disp;
            tagged_local_roots.push_back(StackMapRootLocation::frame_slot(disp, StackMapValueKind::Tagged));
        }
    }

    // Verify each StackMapRecord structurally AND for exact bidirectional root set equality!
    std::unordered_set<uint32_t> seen_offsets;
    for (size_t ri = 0; ri < stack_map.records.size(); ++ri) {
        const StackMapRecord& rec = stack_map.records[ri];
        ++rep.stack_map_records_checked;

        if (stack_map.code_size > 0 && rec.instruction_offset > stack_map.code_size) {
            rep.add_error("StackMap record #" + std::to_string(ri) + " offset " +
                          std::to_string(rec.instruction_offset) + " exceeds code_size " +
                          std::to_string(stack_map.code_size));
        }
        if (!seen_offsets.insert(rec.instruction_offset).second) {
            rep.add_error("StackMap '" + stack_map.function_name + "' has duplicate instruction_offset " +
                          std::to_string(rec.instruction_offset));
        }
        if (layout.total_frame_size > 0 && rec.frame_size != static_cast<uint32_t>(layout.total_frame_size)) {
            rep.add_error("StackMap record #" + std::to_string(ri) + " frame_size (" +
                          std::to_string(rec.frame_size) + ") != FrameInfo::total_frame_size (" +
                          std::to_string(layout.total_frame_size) + ")");
        }

        // Duplicate/conflicting root check + FrameSlot bounds check.
        for (size_t a = 0; a < rec.roots.size(); ++a) {
            ++rep.stack_map_roots_checked;
            const auto& ra = rec.roots[a];
            if (ra.kind == StackMapRootKind::FrameSlot &&
                (ra.offset_from_rbp < stack_map.slot_area_lo ||
                 ra.offset_from_rbp + 8 > stack_map.slot_area_hi)) {
                rep.add_error("StackMap record #" + std::to_string(ri) + " FrameSlot root offset " +
                              std::to_string(ra.offset_from_rbp) + " lies outside slot_area [" +
                              std::to_string(stack_map.slot_area_lo) + ", " +
                              std::to_string(stack_map.slot_area_hi) + ")");
            }
            for (size_t b = a + 1; b < rec.roots.size(); ++b) {
                const auto& rb = rec.roots[b];
                if (ra.kind == rb.kind && ra.offset_from_rbp == rb.offset_from_rbp && ra.reg == rb.reg) {
                    rep.add_error("StackMap record #" + std::to_string(ri) +
                                  " has duplicate/conflicting root at offset " +
                                  std::to_string(ra.offset_from_rbp) + " (GcRef vs Tagged collision or duplicate)");
                }
            }
        }

        if (stack_map.records.size() != map_insts.size()) continue;

        // Build EXACT expected root set for record `ri` and verify expected == actual (both directions)!
        const LirInst& inst = *map_insts[ri];
        StackMapRecord expected;
        for (const VReg& v : inst.live_gcrefs) {
            if (!v.is_valid() || v.id >= post_ra.vreg_table.size()) {
                rep.add_error("Record #" + std::to_string(ri) + " has invalid live_gcref %v" +
                              std::to_string(v.id));
                continue;
            }
            const VRegInfo& info = post_ra.vreg_table[v.id];
            const StackMapValueKind val_kind = StackMapRootLocation::value_kind_of(info.vreg);
            if (info.is_spilled) {
                const int32_t off = is_a64
                    ? static_cast<int32_t>(
                          aarch64::AArch64FrameLayout::spill_slot_address(info.assigned_spill_slot, layout).offset)
                    : layout.spill_slot_offset(info.assigned_spill_slot);
                expected.add_root(StackMapRootLocation::frame_slot(off, val_kind));
            } else if (info.assigned_preg.is_valid() && info.assigned_preg.is_gpr()) {
                int32_t off = 0;
                if (is_a64) {
                    off = static_cast<int32_t>(
                        aarch64::AArch64FrameLayout::callee_gpr_address(info.assigned_preg.as_aarch64_gpr(), layout).offset);
                } else {
                    auto it = x64_callee_gpr_to_slot.find(info.assigned_preg.code);
                    if (it == x64_callee_gpr_to_slot.end()) {
                        rep.add_error("Record #" + std::to_string(ri) + " CalleeSavedReg %v" +
                                      std::to_string(v.id) + " has no x64 callee shadow spill slot");
                        continue;
                    }
                    off = layout.spill_slot_offset(it->second);
                }
                expected.add_root(StackMapRootLocation::callee_saved(off, info.assigned_preg, val_kind));
            } else {
                rep.add_error("Record #" + std::to_string(ri) + " live_gcref %v" + std::to_string(v.id) +
                              " is neither spilled nor in a valid GPR");
            }
        }
        for (const auto& tl : tagged_local_roots) expected.roots.push_back(tl);

        // Direction 1: expected ⊆ rec.roots (missing root, wrong kind, or wrong CalleeSavedReg offset!)
        for (const auto& er : expected.roots) {
            if (std::find(rec.roots.begin(), rec.roots.end(), er) == rec.roots.end()) {
                rep.add_error("StackMap record #" + std::to_string(ri) + " missing expected root (" +
                              std::string(to_string(er.kind)) + ", offset=" +
                              std::to_string(er.offset_from_rbp) + ", " +
                              (er.value == StackMapValueKind::Tagged ? "Tagged" : "GcRef") + ")");
            }
        }
        // Direction 2: rec.roots ⊆ expected (rejects extra/bogus non-live roots!)
        for (const auto& ar : rec.roots) {
            if (std::find(expected.roots.begin(), expected.roots.end(), ar) == expected.roots.end()) {
                rep.add_error("StackMap record #" + std::to_string(ri) + " contains unexpected/bogus root (" +
                              std::string(to_string(ar.kind)) + ", offset=" +
                              std::to_string(ar.offset_from_rbp) + ", " +
                              (ar.value == StackMapValueKind::Tagged ? "Tagged" : "GcRef") + ")");
            }
        }
    }

    // Optional V3 binary encode/decode round-trip invariance check.
    if (opts.verify_stack_map_roundtrip && rep.ok) {
        ModuleStackMap mod_in;
        mod_in.add_function(stack_map);
        const std::vector<uint8_t> encoded = encode_stack_maps(mod_in);
        ModuleStackMap mod_out;
        if (!decode_stack_maps_into(encoded, mod_out, 0)) {
            rep.add_error("StackMap V3 binary decode failed on encoded map for '" + stack_map.function_name + "'");
        } else {
            const FunctionStackMap* dec = mod_out.find_function_by_name(stack_map.function_name);
            if (!dec) {
                rep.add_error("StackMap V3 round-trip lost function '" + stack_map.function_name + "'");
            } else if (dec->slot_area_lo != stack_map.slot_area_lo ||
                       dec->slot_area_hi != stack_map.slot_area_hi ||
                       dec->code_size != stack_map.code_size ||
                       dec->records != stack_map.records) {
                rep.add_error("StackMap V3 round-trip mismatch for '" + stack_map.function_name + "'");
            }
        }
    }

    return rep;
}

RegallocVerifyReport verify_deopt_and_osr_contracts(
    const Function& optimized,
    const Function& tier0,
    const LirFunction* post_ra
) {
    RegallocVerifyReport rep;

    std::string why;
    if (!runtime::deopt_targets_valid(optimized, &tier0, why)) {
        rep.add_error("deopt_targets_valid failed: " + why);
    }

    // Index all MIR guards in `optimized` by resume_id (supporting duplicated resume_ids
    // from jump threading / loop unswitching) and verify state-map & resume-target contracts.
    std::unordered_map<uint32_t, std::vector<const Instruction*>> mir_guards;
    for (const BasicBlock* bb : optimized.blocks()) {
        if (!bb) continue;
        for (const Instruction* inst : *bb) {
            if (!inst || inst->opcode() != Opcode::guard) continue;
            ++rep.deopt_guards_checked;
            mir_guards[inst->resume_id()].push_back(inst);
            for (size_t i = 0; i < inst->state_map().size(); ++i) {
                if (!inst->state_map()[i]) {
                    rep.add_error("MIR guard resume_id=" + std::to_string(inst->resume_id()) +
                                  " has null state_map entry #" + std::to_string(i));
                }
            }
            // OSR / resume-target block parameter contract when resuming in-function
            // (matches src/mir/verifier.cpp:761-778: only consulted when no exit stub,
            // and rt->param_count() <= inst->state_map().size() is valid).
            const bool has_tier0_stub = tier0.parent() && !inst->symbol().empty() &&
                                        tier0.parent()->get_function(inst->symbol()) != nullptr;
            if (!has_tier0_stub) {
                if (const BasicBlock* rt = tier0.get_resume_target(inst->resume_id())) {
                    if (rt->param_count() > inst->state_map().size()) {
                        rep.add_error("MIR guard resume_id=" + std::to_string(inst->resume_id()) +
                                      " state_map count (" + std::to_string(inst->state_map().size()) +
                                      ") < tier0 resume target block param count (" +
                                      std::to_string(rt->param_count()) + ")");
                    } else {
                        for (size_t i = 0; i < rt->param_count(); ++i) {
                            const Value* sv = inst->state_map()[i];
                            const Value* pv = rt->param(i);
                            if (sv && pv && sv->type() != pv->type()) {
                                rep.add_error("MIR guard resume_id=" + std::to_string(inst->resume_id()) +
                                              " state value #" + std::to_string(i) + " type " +
                                              std::string(sv->type().name()) + " != resume block param type " +
                                              std::string(pv->type().name()));
                            }
                        }
                    }
                }
            }
        }
    }

    if (!post_ra) return rep;

    const bool is_a64 = post_ra->calling_conv.target().is_aarch64();
    const size_t num_slots = post_ra->frame.num_spill_slots;

    // Verify every LIR resume_entry names an existing block in post_ra.
    std::unordered_set<uint32_t> lir_block_ids;
    for (const auto& blk : post_ra->blocks) {
        if (blk) lir_block_ids.insert(blk->id);
    }
    for (const auto& [rid, blk_id] : post_ra->resume_entries) {
        if (!lir_block_ids.count(blk_id)) {
            rep.add_error("LIR resume_entry resume_id=" + std::to_string(rid) +
                          " references missing LirBlock id " + std::to_string(blk_id));
        }
    }

    std::unordered_set<uint32_t> covered_resume_ids;
    for (const auto& blk : post_ra->blocks) {
        if (!blk) continue;
        for (const auto& ip : blk->instructions) {
            if (!ip || ip->opcode != LirOpcode::GuardExit) continue;
            const LirInst& ge = *ip;
            covered_resume_ids.insert(ge.resume_id);

            // Mandatory per-value deopt_kinds (both emitters throw if deopt_kinds.size() != uses.size()).
            if (ge.deopt_kinds.size() != ge.uses.size()) {
                rep.add_error("GuardExit resume_id=" + std::to_string(ge.resume_id) +
                              " deopt_kinds count (" + std::to_string(ge.deopt_kinds.size()) +
                              ") != uses count (" + std::to_string(ge.uses.size()) + ")");
            }
            if (!ge.state_convs.empty() &&
                (ge.state_convs.size() != ge.uses.size() || ge.state_conv_imms.size() != ge.uses.size())) {
                rep.add_error("GuardExit resume_id=" + std::to_string(ge.resume_id) +
                              " state_convs/state_conv_imms size mismatch with uses");
            }
            for (size_t i = 0; i < ge.uses.size(); ++i) {
                const LirOperand& u = ge.uses[i];
                if (u.is_vreg()) {
                    rep.add_error("GuardExit resume_id=" + std::to_string(ge.resume_id) +
                                  " operand #" + std::to_string(i) + " is unallocated VReg");
                } else if (u.is_preg()) {
                    if (!valid_preg(u.preg_val, is_a64)) {
                        rep.add_error("GuardExit resume_id=" + std::to_string(ge.resume_id) +
                                      " operand #" + std::to_string(i) + " is invalid PReg");
                    }
                } else if (u.is_spill_slot()) {
                    if (u.spill_slot < 0 || static_cast<size_t>(u.spill_slot) >= num_slots) {
                        rep.add_error("GuardExit resume_id=" + std::to_string(ge.resume_id) +
                                      " operand #" + std::to_string(i) + " spill slot out of bounds");
                    }
                } else if (u.is_mem()) {
                    if (u.mem_val.base_vreg.is_valid() || u.mem_val.index_vreg.is_valid() ||
                        (u.mem_val.base_preg.is_valid() && !valid_preg(u.mem_val.base_preg, is_a64)) ||
                        (u.mem_val.index_preg.is_valid() && !valid_preg(u.mem_val.index_preg, is_a64))) {
                        rep.add_error("GuardExit resume_id=" + std::to_string(ge.resume_id) +
                                      " operand #" + std::to_string(i) + " has invalid memory operand");
                    }
                } else if (u.is_imm_int() || u.is_imm_float()) {
                    // Valid immediate state value.
                } else {
                    rep.add_error("GuardExit resume_id=" + std::to_string(ge.resume_id) +
                                  " operand #" + std::to_string(i) + " has unsupported operand kind");
                }
            }

            auto it = mir_guards.find(ge.resume_id);
            if (it == mir_guards.end() || it->second.empty()) {
                rep.add_error("GuardExit resume_id=" + std::to_string(ge.resume_id) +
                              " has no matching MIR guard in @" + std::string(optimized.name()));
                continue;
            }
            const Instruction& mg = *it->second.front();
            if (ge.uses.size() != mg.state_map().size()) {
                rep.add_error("GuardExit resume_id=" + std::to_string(ge.resume_id) +
                              " state count (" + std::to_string(ge.uses.size()) +
                              ") != MIR guard state_map count (" + std::to_string(mg.state_map().size()) + ")");
                continue;
            }
            // Symmetric exit_symbol check (unless twin_exit redirects to a resume twin symbol).
            if (!ge.twin_exit) {
                const bool has_stub = optimized.parent() && !mg.symbol().empty() &&
                                      optimized.parent()->get_function(mg.symbol()) != nullptr;
                if (mg.symbol().empty() && !ge.exit_symbol.empty()) {
                    rep.add_error("GuardExit resume_id=" + std::to_string(ge.resume_id) +
                                  " has unexpected exit_symbol '" + ge.exit_symbol + "' for stubless guard");
                } else if (has_stub && ge.exit_symbol != mg.symbol()) {
                    rep.add_error("GuardExit resume_id=" + std::to_string(ge.resume_id) +
                                  " exit_symbol '" + ge.exit_symbol + "' != MIR guard symbol '" +
                                  std::string(mg.symbol()) + "'");
                }
            }
            if (ge.deopt_kinds.size() == mg.state_map().size()) {
                for (size_t i = 0; i < mg.state_map().size(); ++i) {
                    const Value* mv = mg.state_map()[i];
                    if (!mv) continue;
                    const auto dk = static_cast<runtime::DeoptValueKind>(ge.deopt_kinds[i]);
                    if (!deopt_kind_compatible(mv->type(), dk)) {
                        rep.add_error("GuardExit resume_id=" + std::to_string(ge.resume_id) +
                                      " operand #" + std::to_string(i) + " deopt kind incompatible with MIR type " +
                                      std::string(mv->type().name()));
                    }
                }
            }
        }
    }

    // Reverse check: every MIR guard in `optimized` must be backed by a GuardExit in `post_ra`!
    for (const auto& [rid, guards] : mir_guards) {
        if (!covered_resume_ids.count(rid)) {
            rep.add_error("MIR guard resume_id=" + std::to_string(rid) +
                          " in @" + std::string(optimized.name()) + " has no GuardExit in post_ra LIR");
        }
    }

    return rep;
}

} // namespace brass::verify
