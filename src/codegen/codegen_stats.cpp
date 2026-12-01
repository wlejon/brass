#include <brass/codegen/codegen_stats.hpp>
#include <brass/codegen/lir.hpp>
#include <brass/object/object_writer.hpp>
#include <algorithm>
#include <cstdio>
#include <iomanip>
#include <sstream>

namespace brass::codegen {

namespace {

bool is_move_like(LirOpcode op) noexcept {
    switch (op) {
        case LirOpcode::Mov:
        case LirOpcode::Mov32:
        case LirOpcode::Movsd:
        case LirOpcode::Movss:
        case LirOpcode::Movaps:
        case LirOpcode::Movups:
        case LirOpcode::Vmovaps:
        case LirOpcode::Vmovups:
        case LirOpcode::Movq_gx:
        case LirOpcode::Movq_xg:
        case LirOpcode::Movd_gx:
        case LirOpcode::Movd_xg:
            return true;
        default:
            return false;
    }
}

const char* shuffle_cause_name(uint8_t shuffle) noexcept {
    switch (static_cast<ShuffleCause>(shuffle & 0x0F)) {
        case ShuffleCause::None: return nullptr;
        case ShuffleCause::IselCopy: return "isel_copy";
        case ShuffleCause::IselToPreg: return "isel_to_preg";
        case ShuffleCause::IselFromPreg: return "isel_from_preg";
        case ShuffleCause::BlockArgs: return "block_args";
        case ShuffleCause::SplitMove: return "split_move";
        case ShuffleCause::EdgeMove: return "edge_move";
        case ShuffleCause::BackEdgeMove: return "backedge_move";
        case ShuffleCause::DefStore: return "def_store";
        case ShuffleCause::Reload: return "reload";
        case ShuffleCause::SpillDef: return "spill_def";
        case ShuffleCause::ScratchSave: return "scratch_save";
        case ShuffleCause::CrossClass: return "cross_class";
    }
    return nullptr;
}

void accumulate_stats(CodegenStats& dst, const CodegenStats& src) {
    dst.total_insts += src.total_insts;
    dst.hot_insts += src.hot_insts;
    dst.cold_insts += src.cold_insts;
    dst.hot_spill_loads += src.hot_spill_loads;
    dst.hot_spill_stores += src.hot_spill_stores;
    dst.cold_spill_loads += src.cold_spill_loads;
    dst.cold_spill_stores += src.cold_spill_stores;
    dst.hot_reg_moves += src.hot_reg_moves;
    dst.cold_reg_moves += src.cold_reg_moves;
    dst.hot_movabs += src.hot_movabs;
    dst.cold_movabs += src.cold_movabs;
    dst.hot_rip_pool_loads += src.hot_rip_pool_loads;
    dst.cold_rip_pool_loads += src.cold_rip_pool_loads;
    dst.hot_pinned_loads += src.hot_pinned_loads;
    dst.cold_pinned_loads += src.cold_pinned_loads;
    dst.hot_folded_spills += src.hot_folded_spills;
    dst.cold_folded_spills += src.cold_folded_spills;
    dst.spill_slots += src.spill_slots;
    dst.prologue_bytes += src.prologue_bytes;
    dst.hot_bytes += src.hot_bytes;
    dst.cold_bytes += src.cold_bytes;
    dst.align_pad_bytes += src.align_pad_bytes;
    dst.const_pool_bytes += src.const_pool_bytes;
    dst.reg_moves_eliminated += src.reg_moves_eliminated;
    dst.reloads_reused += src.reloads_reused;
    dst.load_after_store_eliminated += src.load_after_store_eliminated;
}

} // namespace

void record_lir_inst_stats(CodegenStats& st, const LirInst& inst, bool cold,
                           const std::unordered_set<int32_t>& pool_slots,
                           const std::unordered_set<int32_t>& pinned_slots) {
    if (inst.opcode == LirOpcode::Nop) return;
    st.total_insts++;
    if (cold) st.cold_insts++;
    else st.hot_insts++;

    auto bump_slot_read = [&](int32_t slot, bool pure_reload) {
        if (pool_slots.count(slot)) {
            if (cold) st.cold_rip_pool_loads++;
            else st.hot_rip_pool_loads++;
        } else if (pinned_slots.count(slot)) {
            if (cold) st.cold_pinned_loads++;
            else st.hot_pinned_loads++;
        } else if (pure_reload) {
            if (cold) st.cold_spill_loads++;
            else st.hot_spill_loads++;
        } else {
            if (cold) st.cold_folded_spills++;
            else st.hot_folded_spills++;
        }
    };

    if (inst.opcode == LirOpcode::ParallelCopy) {
        const size_t n = std::min(inst.defs.size(), inst.uses.size());
        for (size_t i = 0; i < n; ++i) {
            const LirOperand& d = inst.defs[i];
            const LirOperand& u = inst.uses[i];
            if (d.is_preg() && u.is_preg() && d.preg_val == u.preg_val) continue;
            if (d.is_spill_slot() && u.is_spill_slot() && d.spill_slot == u.spill_slot) continue;
            if (u.is_spill_slot()) bump_slot_read(u.spill_slot, true);
            if (d.is_spill_slot()) {
                if (cold) st.cold_spill_stores++;
                else st.hot_spill_stores++;
            }
            if (d.is_preg() && u.is_preg()) {
                if (cold) st.cold_reg_moves++;
                else st.hot_reg_moves++;
            }
        }
        return;
    }

    const bool mov_op = is_move_like(inst.opcode);
    if (mov_op && inst.defs.size() == 1 && inst.uses.size() == 1) {
        const LirOperand& d = inst.defs[0];
        const LirOperand& u = inst.uses[0];
        if (d.is_preg() && u.is_preg()) {
            if (!(d.preg_val == u.preg_val)) {
                if (cold) st.cold_reg_moves++;
                else st.hot_reg_moves++;
            }
            return;
        }
        if (d.is_preg() && u.is_spill_slot()) {
            bump_slot_read(u.spill_slot, true);
            return;
        }
        if (d.is_spill_slot()) {
            if (cold) st.cold_spill_stores++;
            else st.hot_spill_stores++;
            if (u.is_spill_slot()) bump_slot_read(u.spill_slot, true);
            return;
        }
    }

    for (const LirOperand& d : inst.defs) {
        if (d.is_spill_slot()) {
            if (cold) st.cold_folded_spills++;
            else st.hot_folded_spills++;
        }
    }
    for (const LirOperand& u : inst.uses) {
        if (u.is_spill_slot()) {
            bump_slot_read(u.spill_slot, false);
        }
    }
}

std::string format_lir_annotated(const LirFunction& fn) {
    std::ostringstream os;
    os << "lir func @" << fn.name << " (blocks=" << fn.blocks.size()
       << ", spill_slots=" << fn.frame.num_spill_slots
       << ", const_slots=" << fn.frame.constant_slots.size()
       << ", local_bytes=" << fn.frame.local_frame_bytes
       << ", frame_bytes=" << fn.frame.total_frame_size
       << ", avx=" << (fn.x64_avx ? 1 : 0) << "):\n";
    for (const auto& blk : fn.blocks) {
        if (!blk) continue;
        os << "  " << blk->name << " [id=" << blk->id << ", depth=" << blk->loop_depth
           << (blk->cold ? ", cold" : "") << (blk->is_landing_pad ? ", lpad" : "") << "]";
        if (!blk->predecessors.empty()) {
            os << " preds=(";
            for (size_t i = 0; i < blk->predecessors.size(); ++i) {
                if (i) os << ",";
                os << blk->predecessors[i]->name;
            }
            os << ")";
        }
        os << ":\n";
        for (const auto& inst : blk->instructions) {
            if (!inst) continue;
            os << "    " << to_string(*inst);
            if (const char* cause = shuffle_cause_name(inst->shuffle)) {
                os << "  ; shuffle=" << cause;
            }
            os << "\n";
        }
    }
    return os.str();
}

std::string format_asm_hex_annotated(const std::string& name, const std::vector<uint8_t>& code,
                                     const std::vector<std::pair<std::string, size_t>>& block_offsets) {
    std::ostringstream os;
    os << "asm-hex @" << name << " (" << code.size() << " bytes):\n";
    std::vector<std::pair<size_t, std::string>> sorted;
    sorted.reserve(block_offsets.size());
    for (const auto& [bname, off] : block_offsets) sorted.emplace_back(off, bname);
    std::sort(sorted.begin(), sorted.end());

    size_t b_idx = 0;
    for (size_t i = 0; i < code.size();) {
        while (b_idx < sorted.size() && sorted[b_idx].first <= i) {
            os << "  <" << sorted[b_idx].second << " +0x" << std::hex << sorted[b_idx].first << std::dec << ">:\n";
            b_idx++;
        }
        size_t next_stop = (b_idx < sorted.size()) ? std::min(code.size(), sorted[b_idx].first) : code.size();
        size_t chunk_end = std::min(next_stop, i + 16);
        if (chunk_end == i) chunk_end = std::min(code.size(), i + 16);
        char hdr[32];
        std::snprintf(hdr, sizeof(hdr), "    0x%04zx: ", i);
        os << hdr;
        for (size_t j = i; j < chunk_end; ++j) {
            char hb[4];
            std::snprintf(hb, sizeof(hb), "%02x ", code[j]);
            os << hb;
        }
        os << "\n";
        i = chunk_end;
    }
    return os.str();
}

std::string format_codegen_stats_report(const brass::object::ObjectFile& obj, size_t top_n) {
    CodegenStats tot;
    for (const auto& fn : obj.functions) accumulate_stats(tot, fn.codegen_stats);
    const uint64_t total_spills_hot = tot.hot_spill_loads + tot.hot_spill_stores + tot.hot_folded_spills;
    const double spills_per_100 =
        tot.hot_insts ? (100.0 * static_cast<double>(total_spills_hot) / static_cast<double>(tot.hot_insts)) : 0.0;
    const double moves_per_100 =
        tot.hot_insts ? (100.0 * static_cast<double>(tot.hot_reg_moves) / static_cast<double>(tot.hot_insts)) : 0.0;

    std::ostringstream os;
    os << "\n=== Brass Codegen Stats (" << obj.functions.size() << " functions) ===\n";
    os << "  insts       : total=" << tot.total_insts << " hot=" << tot.hot_insts << " cold=" << tot.cold_insts << "\n";
    os << "  spills(hot) : loads=" << tot.hot_spill_loads << " stores=" << tot.hot_spill_stores
       << " folded=" << tot.hot_folded_spills << " (" << std::fixed << std::setprecision(2) << spills_per_100
       << "/100 hot insts), slots=" << tot.spill_slots << "\n";
    os << "  spills(cold): loads=" << tot.cold_spill_loads << " stores=" << tot.cold_spill_stores
       << " folded=" << tot.cold_folded_spills << "\n";
    os << "  reg moves   : hot=" << tot.hot_reg_moves << " (" << moves_per_100 << "/100) cold=" << tot.cold_reg_moves
       << " | peephole: elim_moves=" << tot.reg_moves_eliminated
       << " reused_reloads=" << tot.reloads_reused << " elim_store_load=" << tot.load_after_store_eliminated << "\n";
    os << "  consts(hot) : movabs=" << tot.hot_movabs << " rip_pool=" << tot.hot_rip_pool_loads
       << " pinned=" << tot.hot_pinned_loads << " | cold: movabs=" << tot.cold_movabs
       << " rip_pool=" << tot.cold_rip_pool_loads << " pinned=" << tot.cold_pinned_loads << "\n";
    os << "  code bytes  : prologue=" << tot.prologue_bytes << " hot=" << tot.hot_bytes
       << " cold=" << tot.cold_bytes << " align_pad=" << tot.align_pad_bytes
       << " const_pool=" << tot.const_pool_bytes << "\n";

    std::vector<const brass::object::CompiledFunctionInfo*> by_spill;
    by_spill.reserve(obj.functions.size());
    for (const auto& fn : obj.functions) by_spill.push_back(&fn);
    std::sort(by_spill.begin(), by_spill.end(), [](const auto* a, const auto* b) {
        const uint64_t sa = a->codegen_stats.hot_spill_loads + a->codegen_stats.hot_spill_stores + a->codegen_stats.hot_folded_spills;
        const uint64_t sb = b->codegen_stats.hot_spill_loads + b->codegen_stats.hot_spill_stores + b->codegen_stats.hot_folded_spills;
        if (sa != sb) return sa > sb;
        return a->text_size > b->text_size;
    });

    const size_t limit = std::min(top_n, by_spill.size());
    if (limit > 0) {
        os << "  top " << limit << " functions by hot spills:\n";
        for (size_t i = 0; i < limit; ++i) {
            const auto& f = *by_spill[i];
            const auto& s = f.codegen_stats;
            const uint64_t hs = s.hot_spill_loads + s.hot_spill_stores + s.hot_folded_spills;
            if (hs == 0 && s.hot_movabs == 0 && i >= 10) break;
            os << "    " << std::setw(40) << std::left << f.name << std::right
               << " sz=" << std::setw(6) << f.text_size
               << " hotB=" << std::setw(5) << s.hot_bytes
               << " coldB=" << std::setw(5) << s.cold_bytes
               << " hSpill=" << std::setw(4) << hs
               << " (" << s.hot_spill_loads << "L/" << s.hot_spill_stores << "S/" << s.hot_folded_spills << "F)"
               << " mv=" << std::setw(4) << s.hot_reg_moves
               << " movabs=" << s.hot_movabs
               << " pool=" << s.hot_rip_pool_loads << "\n";
        }
    }
    return os.str();
}

} // namespace brass::codegen
