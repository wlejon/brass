#pragma once

#include <brass/target/aarch64/code_buffer.hpp>
#include <brass/target/aarch64/aarch64_encoder.hpp>
#include <brass/target/aarch64/aarch64_frame.hpp>
#include <brass/codegen/lir.hpp>
#include <brass/codegen/emit_context.hpp>
#include <brass/gc/stack_map.hpp>
#include <vector>
#include <unordered_map>
#include <optional>
#include <cstddef>
#include <cstdint>

#include <brass/runtime/resume_table.hpp>
#include <brass/runtime/patcher.hpp>
#include <brass/runtime/deopt.hpp>
#include <brass/runtime/exception.hpp>
#include <brass/debug/debug_section.hpp>
#include <brass/target/x64/x64_registers.hpp>

namespace brass::codegen {
class BranchThreading;
struct LirVerifyResult;
}

namespace brass::aarch64 {

inline Condition to_aarch64_cond(brass::x64::Condition cond) noexcept {
    switch (cond) {
        case brass::x64::Condition::O:   return Condition::VS;
        case brass::x64::Condition::NO:  return Condition::VC;
        case brass::x64::Condition::B:   return Condition::CC;
        case brass::x64::Condition::AE:  return Condition::CS;
        case brass::x64::Condition::E:   return Condition::EQ;
        case brass::x64::Condition::NE:  return Condition::NE;
        case brass::x64::Condition::BE:  return Condition::LS;
        case brass::x64::Condition::A:   return Condition::HI;
        case brass::x64::Condition::S:   return Condition::MI;
        case brass::x64::Condition::NS:  return Condition::PL;
        case brass::x64::Condition::P:   return Condition::VS;
        case brass::x64::Condition::NP:  return Condition::VC;
        case brass::x64::Condition::L:   return Condition::LT;
        case brass::x64::Condition::GE:  return Condition::GE;
        case brass::x64::Condition::LE:  return Condition::LE;
        case brass::x64::Condition::G:   return Condition::GT;
        default:                         return Condition::AL;
    }
}

struct AArch64CompilationResult {
    aarch64::CodeBuffer code_buffer;
    std::vector<codegen::SafepointRecord> safepoints;
    FunctionStackMap stack_map;
    size_t entry_offset = 0;
    std::unordered_map<uint32_t, size_t> block_offsets;
    runtime::FunctionResumeTable resume_table;
    std::vector<runtime::PatchSite> patch_sites;
    FunctionDebugTable debug_table;
    runtime::FunctionExceptionTable exception_table;
};

class AArch64EmitContext {
public:
    AArch64EmitContext(const codegen::LirFunction& fn, const Target& target);

    void set_clobber_verify(codegen::LirVerifyResult* out) noexcept { clobber_verify_ = out; }
    AArch64CompilationResult compile();

private:
    const codegen::LirFunction& fn_;
    codegen::FrameInfo frame_;
    Target target_;
    aarch64::CodeBuffer buffer_;
    aarch64::AArch64Encoder enc_;
    std::vector<codegen::SafepointRecord> safepoints_;
    std::vector<StackMapRecord> stack_map_records_;
    std::vector<aarch64::Label> block_labels_dense_;
    std::unordered_map<uint32_t, aarch64::Label> block_labels_;
    aarch64::Label& block_label(uint32_t id) {
        if (id < block_labels_dense_.size()) return block_labels_dense_[id];
        return block_labels_[id];
    }
    std::vector<runtime::PatchSite> patch_sites_;
    std::unordered_map<int32_t, uint64_t> constant_slot_values_;
    std::unordered_map<uint64_t, aarch64::Label> pool_labels_;
    std::vector<uint64_t> pool_order_;
    const codegen::BranchThreading* threading_ = nullptr;
    codegen::LirVerifyResult* clobber_verify_ = nullptr;

    struct PendingExceptionScope {
        size_t call_start = 0;
        size_t call_end = 0;
        uint32_t unwind_block_id = UINT32_MAX;
    };
    std::vector<PendingExceptionScope> pending_exception_scopes_;
    bool can_coalesce_last_invoke_ = false;
    bool last_invoke_is_cold_ = false;
    bool current_block_is_cold_ = false;

    void record_invoke_scope(size_t call_start, size_t return_offset, uint32_t unwind_block_id) {
        if (can_coalesce_last_invoke_ &&
            last_invoke_is_cold_ == current_block_is_cold_ &&
            !pending_exception_scopes_.empty() &&
            pending_exception_scopes_.back().unwind_block_id == unwind_block_id &&
            pending_exception_scopes_.back().call_end <= call_start) {
            pending_exception_scopes_.back().call_end = return_offset;
        } else {
            pending_exception_scopes_.push_back({call_start, return_offset, unwind_block_id});
        }
        can_coalesce_last_invoke_ = true;
        last_invoke_is_cold_ = current_block_is_cold_;
    }

    AArch64CompilationResult compile_pass(const std::vector<uint32_t>& long_branch_sites);
    MemAddress to_mem_address(const codegen::LirOperand& op, GPR addr_scratch = GPR::X16);
    // `mem` as an address the access can encode, through `scratch` when its
    // offset is out of the access's reach. `size_bytes` is the access's size;
    // 0 (a site that does not say, or one address shared by accesses of
    // several sizes) keeps only an offset every size up to 16 bytes reaches.
    MemAddress ensure_accessible_mem(const MemAddress& mem, GPR scratch = GPR::X16, int size_bytes = 0);
    GPR to_gpr(const codegen::LirOperand& op) const;
    FPR to_fpr(const codegen::LirOperand& op) const;

    void emit_instruction(const codegen::LirInst& inst, bool is_entry_block, bool is_first_inst);
    bool try_emit_load_store_pair(const codegen::LirBlock& block, size_t start_idx, size_t limit,
                                  const std::vector<uint8_t>& skip_inst, std::vector<uint8_t>& consumed);
    void emit_mov_instruction(const codegen::LirInst& inst);
    void emit_alu_instruction(const codegen::LirInst& inst);
    void emit_fp_instruction(const codegen::LirInst& inst);
    void emit_vec_instruction(const codegen::LirInst& inst);
    void emit_vec_lane_instruction(const codegen::LirInst& inst);
    void emit_parallel_copy(const codegen::LirInst& inst);
    void emit_control_instruction(const codegen::LirInst& inst);
    // The stack map record of a GC point (a call or safepoint): every live
    // root, and every word of every `alloca.tagged` buffer.
    void record_gc_point(const codegen::LirInst& inst, size_t return_offset, codegen::SafepointRecord* sp);
    // Zeroes the `alloca.tagged` buffers (after the prologue).
    void zero_tagged_locals();
    void emit_guard_exit(const codegen::LirInst& inst);
    void emit_twin_guard_exit(const codegen::LirInst& inst);
    void store_guard_state(const codegen::LirInst& inst, size_t slots_off);
    void open_guard_exit_area(size_t bytes);
    void move_sp_for_guard_exit(bool allocate, size_t bytes);

    void begin_constant_pool();
    void emit_constant_pool();
    std::optional<int32_t> pinned_constant(uint64_t value) const;
    std::optional<uint64_t> constant_slot_value(int32_t slot) const;
    aarch64::Label get_or_create_pool_label(uint64_t value);
    void emit_load_constant_gpr(GPR dst, uint64_t val, GPR addr_scratch = GPR::X16);
    void emit_load_constant_fpr(FPR dst, uint64_t val, GPR addr_scratch = GPR::X16);
    void emit_load_constant_fpr32(FPR dst, uint32_t val);
};

AArch64CompilationResult compile_lir_to_aarch64(const codegen::LirFunction& fn, const Target& target);

} // namespace brass::aarch64
