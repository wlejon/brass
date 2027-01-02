#pragma once

#include <brass/target/target.hpp>
#include <brass/target/calling_conv.hpp>
#include <brass/target/x64/x64_operands.hpp>
#include <brass/target/aarch64/aarch64_registers.hpp>
#include <brass/mir/dense_id_map.hpp>
#include <brass/mir/function.hpp>
#include <brass/codegen/lir.hpp>
#include <brass/core/scratch_alloc.hpp>
#include <memory>
#include <unordered_map>
#include <unordered_set>

namespace brass::aarch64 {

// The register a module with Module::pinned_tls_register() keeps its
// thread-local block in (callee-saved under AAPCS64). See x64::kPinnedTlsGpr.
inline constexpr GPR kPinnedTlsGpr = GPR::X28;

class AArch64ISel {
public:
    AArch64ISel();
    explicit AArch64ISel(const Target& target);
    AArch64ISel(const Target& target, const CallingConvention& cc);

    std::unique_ptr<codegen::LirFunction> lower(const Function& mir_fn);

    // The module coro_create callees are looked up in, when the function
    // being lowered is a clone in a scratch module (default: its parent).
    void set_callee_module(const Module* mod) noexcept { callee_module_ = mod; }

    const Target& target() const noexcept { return target_; }
    const CallingConvention& calling_conv() const noexcept { return cc_; }

private:
    Target target_;
    CallingConvention cc_;
    const Module* callee_module_ = nullptr;

    struct VRegPair {
        codegen::VReg lo;
        codegen::VReg hi;
    };

    codegen::LirFunction* lir_fn_ = nullptr;
    const Function* mir_fn_ = nullptr;
    DenseIdMap<Value, codegen::VReg> val_to_vreg_;
    DenseIdMap<Value, VRegPair> val_to_vreg_pair_;
    DenseIdMap<Value, uint32_t> use_count_;
    // Values every use of which is the address operand of a load or store.
    DenseIdMap<Value, uint8_t> address_only_;
    DenseIdMap<Value, uint8_t> skipped_vals_;
    // Comparisons recomputed at each of their users, in whatever block, in
    // place of one materialized 0/1 (aarch64_isel_fused_cmp.cpp,
    // find_remat_compares). Each is also in skipped_vals_.
    DenseIdMap<Value, uint8_t> remat_cmp_vals_;
    bool has_elidable_insts_ = false;
    bool has_bitcast_tagged_i64_ = false;

    bool is_skipped(const Instruction* inst) const {
        return inst && inst->result() && skipped_vals_.contains(inst->result());
    }
    void mark_skipped(const Instruction* inst) {
        if (inst && inst->result()) skipped_vals_.insert(inst->result(), 1);
    }
    bool is_remat_cmp(const Instruction* inst) const {
        return inst && inst->result() && remat_cmp_vals_.contains(inst->result());
    }
    void mark_remat_cmp(const Instruction* inst) {
        if (inst && inst->result()) remat_cmp_vals_.insert(inst->result(), 1);
    }

    struct GuardStateFold {
        const Value* src = nullptr;
        codegen::GuardStateConv conv = codegen::GuardStateConv::None;
        int64_t imm = 0;
    };
    DenseIdMap<Value, GuardStateFold> guard_state_folds_;

    struct NanCanonStore {
        const Value* f = nullptr;
        int64_t canon = 0;
    };
    ScratchMap<const Instruction*, NanCanonStore> nan_canon_stores_;

    struct XmmConstant {
        codegen::LirBlock* block = nullptr;
        size_t end = 0;
        codegen::VReg vreg;
    };
    std::unordered_map<int64_t, XmmConstant> xmm_constants_;

    struct IndexedEaKey {
        uint32_t base_id = 0;
        uint32_t idx_id = 0;
        uint8_t scale = 0;
        bool operator==(const IndexedEaKey&) const = default;
    };
    struct IndexedEaHash {
        size_t operator()(const IndexedEaKey& k) const noexcept {
            return (static_cast<size_t>(k.base_id) * 1315423911u) ^
                   (static_cast<size_t>(k.idx_id) * 2654435761u) ^ k.scale;
        }
    };
    struct BaseDispKey {
        uint32_t base_id = 0;
        int32_t disp = 0;
        bool operator==(const BaseDispKey&) const = default;
    };
    struct BaseDispHash {
        size_t operator()(const BaseDispKey& k) const noexcept {
            return (static_cast<size_t>(k.base_id) * 1315423911u) ^
                   static_cast<size_t>(static_cast<uint32_t>(k.disp));
        }
    };
    std::unordered_map<IndexedEaKey, codegen::VReg, IndexedEaHash> indexed_ea_cache_;
    std::unordered_map<BaseDispKey, codegen::VReg, BaseDispHash> base_disp_cache_;
    void clear_ea_caches() {
        indexed_ea_cache_.clear();
        base_disp_cache_.clear();
    }
    codegen::VReg get_or_emit_indexed_ea(codegen::VReg base, codegen::VReg idx, x64::Scale scale,
                                         codegen::LirBlock& lir_bb);
    codegen::VReg get_or_emit_base_disp(codegen::VReg base, int32_t disp, codegen::LirBlock& lir_bb);

    struct ImmIntInfo {
        bool is_imm = false;
        int64_t val = 0;
        bool fits_i32 = false;
        const Instruction* def_inst = nullptr;
    };

    struct MemFold {
        const Value* base_val = nullptr;
        const Value* index_val = nullptr;
        x64::Scale scale = x64::Scale::One;
        int32_t disp = 0;
        const Instruction* folded_instructions[6]{};
        uint8_t folded_count = 0;
        void add_folded(const Instruction* inst) noexcept {
            if (inst && folded_count < 6) folded_instructions[folded_count++] = inst;
        }
    };

    ImmIntInfo get_imm_int_info(const Value* val) const;
    // `user_bb` is the block of the memory operation: a register + register sum
    // that is also a value of its own is folded into its address only there
    // (x64 the same; x64_isel_mem.cpp).
    MemFold match_address(const Value* ptr, int32_t offset, uint8_t access_size, const BasicBlock* user_bb) const;
    bool fold_two_register_sum(const Instruction* sum, const Value* ptr, const BasicBlock* user_bb) const;
    MemFold match_indexed_address(const Value* base, const Value* index, x64::Scale scale, int32_t offset,
                                  uint8_t access_size) const;
    codegen::LirOperand legalize_mem_operand(const MemFold& mf, uint8_t sz, codegen::LirBlock& lir_bb);
    void analyze_function(const Function& mir_fn);
    bool is_elidable_materialization(const Instruction& inst) const;
    void eliminate_dead_materializations();
    static bool is_self_nan_test(const Instruction& cmp) noexcept;
    void find_guard_state_folds(const Function& mir_fn, DenseIdMap<Value, uint32_t>& folded_uses);
    void find_nan_canon_stores(const Function& mir_fn, DenseIdMap<Value, uint32_t>& folded_uses);
    codegen::VReg xmm_constant(codegen::LirBlock& lir_bb, int64_t bits);
    bool lower_nan_canon_store(const Instruction& inst, const codegen::LirOperand& mem_op, codegen::LirBlock& lir_bb);
    void name_tagged_sources(const Function& mir_fn);

    codegen::VReg get_or_alloc_vreg(const Value* val);
    codegen::VReg get_vreg(const Value* val) const;
    VRegPair get_or_alloc_vreg_pair(const Value* val);
    VRegPair get_vreg_pair(const Value* val) const;

    void lower_entry_parameters(const Function& mir_fn);
    void lower_block(const BasicBlock& bb);
    void lower_instruction(const Instruction& inst, codegen::LirBlock& lir_bb);

    static bool narrow_compare(const Instruction& cmp) noexcept;
    std::vector<std::pair<const Value*, codegen::VReg>> widen_narrow_operands(const Instruction& inst,
                                                                              codegen::LirBlock& lir_bb);
    void restore_narrow_operands(const std::vector<std::pair<const Value*, codegen::VReg>>& saved);
    // Lowers clz / ctz and the overflow checks on i8 / i16 operands, whose
    // results depend on the width itself. Returns false for anything else.
    bool lower_narrow_width_op(const Instruction& inst, codegen::LirBlock& lir_bb);

    void lower_binary_alu(const Instruction& inst, codegen::LirBlock& lir_bb, codegen::LirOpcode op32, codegen::LirOpcode op64, codegen::LirOpcode op_f64, codegen::LirOpcode op_f32);
    void lower_div_mod(const Instruction& inst, codegen::LirBlock& lir_bb, bool is_signed, bool is_mod);
    void lower_shift(const Instruction& inst, codegen::LirBlock& lir_bb, codegen::LirOpcode op32, codegen::LirOpcode op64);
    void lower_comparison(const Instruction& inst, codegen::LirBlock& lir_bb, x64::Condition cond, x64::Condition float_cond);
    void lower_select(const Instruction& inst, codegen::LirBlock& lir_bb);
    x64::Condition emit_fused_compare(const Instruction& cmp_inst, codegen::LirBlock& lir_bb);
    void find_remat_compares(const Function& mir_fn);
    // Whether `cmp` is fused into the br_if, select or guard `user` lowers: a
    // single-use comparison of the user's block, or a rematerialized one
    // (remat_cmp_vals_), from any block.
    bool fused_into(const Instruction* cmp, const Instruction& user) const;
    void lower_pinned_tls_read(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_pinned_tls_write(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_read_sp(const Instruction& inst, codegen::LirBlock& lir_bb);
    // bitcast_i64_tagged / bitcast_tagged_i64: a 64-bit register move.
    void lower_tagged_bitcast(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_call(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_invoke(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_throw(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_resume(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_landing_pad(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_branch(const Instruction& inst, codegen::LirBlock& lir_bb);
    void emit_target_args(codegen::LirBlock& bb, const BranchTarget& target);
    codegen::LirBlock* create_branch_trampoline(const BranchTarget& target, const char* name, codegen::LirBlock* pred);
    void lower_branch_if(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_switch(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_overflow_check(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_return(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_alloca(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_load(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_store(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_load_indexed(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_store_indexed(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_write_barrier(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_atomic(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_safepoint(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_guard(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_vector_instruction(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_vector_lane_instruction(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_vshuffle(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_fp_instruction(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_coro(const Instruction& inst, codegen::LirBlock& lir_bb);
};

std::unique_ptr<codegen::LirFunction> lower_to_aarch64_lir(
    const Function& mir_fn,
    const Target& target,
    const CallingConvention& cc
);

} // namespace brass::aarch64
