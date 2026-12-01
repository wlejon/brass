#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace brass::object {
struct ObjectFile;
}

namespace brass::codegen {

class LirFunction;
struct LirInst;

struct CodegenStats {
    uint64_t total_insts = 0;
    uint64_t hot_insts = 0;
    uint64_t cold_insts = 0;

    uint64_t hot_spill_loads = 0;
    uint64_t hot_spill_stores = 0;
    uint64_t cold_spill_loads = 0;
    uint64_t cold_spill_stores = 0;

    uint64_t hot_reg_moves = 0;
    uint64_t cold_reg_moves = 0;

    uint64_t hot_movabs = 0;
    uint64_t cold_movabs = 0;

    uint64_t hot_rip_pool_loads = 0;
    uint64_t cold_rip_pool_loads = 0;

    uint64_t hot_pinned_loads = 0;
    uint64_t cold_pinned_loads = 0;

    uint64_t hot_folded_spills = 0;
    uint64_t cold_folded_spills = 0;

    uint64_t spill_slots = 0;

    uint64_t prologue_bytes = 0;
    uint64_t hot_bytes = 0;
    uint64_t cold_bytes = 0;
    uint64_t align_pad_bytes = 0;
    uint64_t const_pool_bytes = 0;

    uint64_t reg_moves_eliminated = 0;
    uint64_t reloads_reused = 0;
    uint64_t load_after_store_eliminated = 0;
};

struct FunctionDumpOptions {
    std::string fn_filter;
    bool dump_mir = false;
    bool dump_lir_isel = false;
    bool dump_lir_ra = false;
    bool dump_lir_final = false;
    bool dump_asm_hex = false;

    bool any_enabled() const noexcept {
        return dump_mir || dump_lir_isel || dump_lir_ra || dump_lir_final || dump_asm_hex;
    }
    bool matches(std::string_view fn_name) const noexcept {
        return fn_filter.empty() || fn_name.find(fn_filter) != std::string_view::npos;
    }
};

void record_lir_inst_stats(CodegenStats& st, const LirInst& inst, bool cold,
                           const std::unordered_set<int32_t>& pool_slots,
                           const std::unordered_set<int32_t>& pinned_slots);

std::string format_lir_annotated(const LirFunction& fn);

std::string format_asm_hex_annotated(const std::string& name, const std::vector<uint8_t>& code,
                                     const std::vector<std::pair<std::string, size_t>>& block_offsets);

std::string format_codegen_stats_report(const brass::object::ObjectFile& obj, size_t top_n = 25);

} // namespace brass::codegen
