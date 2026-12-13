#pragma once

#include <brass/target/target.hpp>
#include <brass/target/calling_conv.hpp>
#include <brass/mir/function.hpp>
#include <brass/codegen/lir.hpp>
#include <memory>
#include <unordered_map>
#include <unordered_set>

namespace brass::x64 {

// The register a module with Module::pinned_tls_register() keeps its
// thread-local block in: callee-saved on both x64 conventions, so a C++
// helper called from generated code hands it back untouched.
inline constexpr GPR kPinnedTlsGpr = GPR::R13;

// The register-to-register copy of a value of `size` bytes: a whole YMM for a
// 32-byte vector, a whole XMM for 16, the scalar move below that.
inline codegen::LirOpcode copy_opcode(bool is_xmm, uint8_t size) {
    using codegen::LirOpcode;
    if (is_xmm) return size == 32 ? LirOpcode::Vmovaps : size == 16 ? LirOpcode::Movaps : LirOpcode::Movsd;
    return size == 4 ? LirOpcode::Mov32 : LirOpcode::Mov;
}

class X64ISel {
public:
    X64ISel();
    explicit X64ISel(const Target& target);
    X64ISel(const Target& target, const CallingConvention& cc);

    std::unique_ptr<codegen::LirFunction> lower(const Function& mir_fn);

    // The module coro_create callees are looked up in, when the function
    // being lowered is a clone in a scratch module (default: its parent).
    void set_callee_module(const Module* mod) noexcept { callee_module_ = mod; }

    // Three-operand VEX scalar arithmetic (LirFunction::x64_avx): only for
    // code that runs on a CPU with AVX (Target::host_has_avx). Off by
    // default: the baseline is SSE2.
    void set_avx(bool enable) noexcept { avx_ = enable; }
    bool avx() const noexcept { return avx_; }

    const Target& target() const noexcept { return target_; }
    const CallingConvention& calling_conv() const noexcept { return cc_; }

private:
    Target target_;
    CallingConvention cc_;
    const Module* callee_module_ = nullptr;
    bool avx_ = false;
    // A select's 64-bit constant, per value: the block it was made in, the
    // instruction count there just after it, its register
    // (recent_select_constant).
    struct SelectConstant {
        const codegen::LirBlock* block = nullptr;
        size_t end = 0;
        codegen::VReg vreg;
    };
    std::unordered_map<int64_t, SelectConstant> select_constants_;
    codegen::VReg recent_select_constant(const codegen::LirBlock& lir_bb, int64_t value) const;

    codegen::LirFunction* lir_fn_ = nullptr;
    const Function* mir_fn_ = nullptr;
    std::unordered_map<const Value*, codegen::VReg> val_to_vreg_;
    std::unordered_map<const Value*, uint32_t> use_count_;
    // i32 values some user may read as a whole register (a call argument, a
    // guard's state): their definition must leave the upper half zero.
    std::unordered_set<const Value*> wide_read_i32_;
    struct ValueUseSpan {
        const BasicBlock* single_bb = nullptr;
        uint32_t last_inst_idx = 0;
        bool multi_bb_or_non_op = false;
    };
    std::unordered_map<const Value*, ValueUseSpan> use_span_;
    std::unordered_map<const Instruction*, uint32_t> inst_order_;
    // Values every use of which is the address operand of a load or store
    // (analyze_function; match_address).
    std::unordered_set<const Value*> address_only_;
    std::unordered_set<const Instruction*> skipped_insts_;
    // br_if -> the leaves of its `and` / `or` condition, tested one branch each
    // (x64_isel_and_chain.cpp).
    std::unordered_map<const Instruction*, std::vector<const Value*>> and_chains_;
    // The `and` / `or` nodes of their conditions.
    std::unordered_set<const Instruction*> chain_nodes_;
    // Comparisons recomputed at each of their users, in whatever block, in
    // place of one materialized 0/1 (x64_isel_cmp.cpp, find_remat_compares).
    // Each is also in skipped_insts_.
    std::unordered_set<const Instruction*> remat_cmps_;
    // br_if -> the comparison its condition reduces to through `and c, 1`,
    // `eq c, 0` and `ne c, 0` of comparisons, each single-use in the branch's
    // block (x64_isel_branch.cpp). The branch tests the comparison's flags,
    // inverted when `negate`; `parity` is a float eq / ne, tested with the
    // parity flag beside the zero flag. Every one of them is in skipped_insts_.
    // `cmp` may also be an overflow check (sadd/ssub/smul/uadd/usub
    // _overflow): the branch is the arithmetic and `jo` / `jb`, and `sum` is
    // the same arithmetic on the same operands in the successor the check
    // passes to (its only predecessor this block), which then reads the
    // register the branch's arithmetic left (x64_isel_branch.cpp); `sum` is
    // in skipped_insts_ too.
    struct PeeledBranch {
        const Instruction* cmp = nullptr;
        const Instruction* sum = nullptr;
        bool negate = false;
        bool parity = false;
        std::vector<const Instruction*> peeled;
    };
    std::unordered_map<const Instruction*, PeeledBranch> peeled_branches_;
    // Guards whose condition is a float `eq` of their own block read by
    // nothing else: the guard leaves on the parity flag (unordered) and on
    // the zero flag, two jumps to its exit after one ucomis, where the 0/1
    // of the comparison costs two setcc, two movzx, an and and a test. The
    // comparison is in skipped_insts_.
    std::unordered_set<const Instruction*> parity_guards_;

    struct ImmIntInfo {
        bool is_imm = false;
        int64_t val = 0;
        bool fits_i32 = false;
        const Instruction* def_inst = nullptr;
    };

    struct MemFold {
        const Value* base_val = nullptr;
        const Value* index_val = nullptr;
        Scale scale = Scale::One;
        int32_t disp = 0;
        std::string_view rip_symbol;
        std::vector<const Instruction*> folded_instructions;
    };
    // The memory operand for a matched address. Its base and index values
    // must have registers: one without would silently drop out of the
    // address, so that is a hard error.
    codegen::LirOperand mem_operand(const MemFold& mf, uint8_t size) const;

    ImmIntInfo get_imm_int_info(const Value* val) const;
    // True when lower_div_mod turns division by this constant into shifts
    // and masks, so the divisor needs no register. The use analysis and the
    // lowering must agree on this, or the divisor is left without one.
    static bool divisor_folds(const ImmIntInfo& divisor, bool is_mod) noexcept;
    // Likewise for integer multiplication by a constant (lower_binary_alu).
    static bool mul_imm_folds(const ImmIntInfo& factor) noexcept;
    // A floating-point comparison fused into a branch, select or guard is
    // one ucomis and one flags condition. That is exact only for the ordered
    // relations: a < b is ucomis(b, a) + A, a <= b is ucomis(b, a) + AE, and
    // so on, all false on unordered operands. Equality needs the parity
    // flag as well, so eq / ne (and the unsigned predicates) are not fused,
    // except a value against itself (the NaN test: parity alone).
    static bool fused_float_compare(Opcode cmp, Condition& cond, bool& swap_operands) noexcept;
    static bool is_self_nan_test(const Instruction& cmp) noexcept;
    // Whether analyze_function may fold this comparison into its single
    // branch / select / guard user.
    static bool comparison_fusible(const Instruction& cmp) noexcept;
    // The shift a two-register add `a + (b << k)` (k 1 to 3) takes as a
    // lea's scaled index: single use, in the add's block. Null if none.
    const Instruction* scaled_lea_shift(const Instruction& add);
    // i8 / i16 operands (x64_isel_narrow.cpp): a comparison of narrow
    // values, and the sign / zero extension of the narrow operands an
    // instruction reads through, swapped into val_to_vreg_ while it is
    // lowered and swapped back after.
    static bool narrow_compare(const Instruction& cmp) noexcept;
    std::vector<std::pair<const Value*, codegen::VReg>> widen_narrow_operands(const Instruction& inst,
                                                                              codegen::LirBlock& lir_bb);
    void restore_narrow_operands(const std::vector<std::pair<const Value*, codegen::VReg>>& saved);
    // Lowers clz / ctz and the overflow checks on i8 / i16 operands, whose
    // results depend on the width itself. Returns false for anything else.
    bool lower_narrow_width_op(const Instruction& inst, codegen::LirBlock& lir_bb);
    // Emits the ucomis of a fused floating-point comparison and returns the
    // condition that holds exactly when the comparison is true.
    void append_fused_float_compare(const Instruction& cmp, codegen::LirBlock& lir_bb, Condition& cond);
    // `user_bb` is the block of the memory operation: a register + register
    // sum is folded into its address only there (x64_isel_mem.cpp).
    bool is_local_data_addr(const Value* v) const;
    MemFold match_address(const Value* ptr, int32_t offset, const BasicBlock* user_bb, bool allow_rip_sym = false) const;
    bool fold_two_register_sum(const Instruction* sum, const Value* ptr, const BasicBlock* user_bb) const;
    bool lower_local_addr_add(const Instruction& inst, codegen::VReg dst, const Value* op0, const Value* op1,
                              const ImmIntInfo& imm0, const ImmIntInfo& imm1, codegen::LirBlock& lir_bb);
    // Fills address_only_ from use_count_ (x64_isel_mem.cpp).
    void find_address_only(const Function& mir_fn);
    // True when the lowering of this sdiv / udiv / smod / umod never reads its
    // divisor's register (x64_isel_shift_div.cpp). The use analysis and
    // lower_div_mod must agree, or the divisor is left without one.
    bool divisor_unread(const Instruction& inst) const;
    MemFold match_indexed_address(const Value* base, const Value* index, Scale scale, int32_t offset) const;
    // Whether `v` will be in a register where an address names it: anything
    // but the result of an instruction the isel skips (a lea fusion's
    // multiply or shift, a folded constant), which is computed inside its one
    // user and never on its own.
    bool materialized(const Value* v) const;
    bool can_fuse_load(const Instruction* load_inst, const Instruction* user_inst) const;
    // A compare-with-immediate's load side, folded into a `cmp [mem], imm`
    // (x64_isel.cpp append_fused_compare).
    bool fuses_compare_imm_load(const Value* side, const Instruction* user) const;
    codegen::LirOperand compare_imm_side(const Value* side, uint8_t sz);
    const Value* int64_min_equality_operand(const Instruction& cmp) const;
    codegen::LirOperand get_load_mem_operand(const Instruction* load_inst) const;
    bool is_value_dead_after(const Function& mir_fn, const BasicBlock& bb, const Instruction* inst, const Value* val) const;
    void analyze_function(const Function& mir_fn);

    codegen::VReg get_or_alloc_vreg(const Value* val);
    codegen::VReg get_vreg(const Value* val) const;

    void lower_entry_parameters(const Function& mir_fn);
    void lower_block(const BasicBlock& bb);
    void lower_instruction(const Instruction& inst, codegen::LirBlock& lir_bb);

    void lower_binary_alu(const Instruction& inst, codegen::LirBlock& lir_bb, codegen::LirOpcode op32, codegen::LirOpcode op64, codegen::LirOpcode op_f64, codegen::LirOpcode op_f32);
    bool lower_three_operand_float(const Instruction& inst, codegen::LirBlock& lir_bb, codegen::LirOpcode alu_op);
    void lower_div_mod(const Instruction& inst, codegen::LirBlock& lir_bb, bool is_signed, bool is_mod);
    void lower_signed_div_magic(const Instruction& inst, codegen::LirBlock& lir_bb, bool is_mod, const ImmIntInfo& divisor);
    void lower_signed_div_magic32(const Instruction& inst, codegen::LirBlock& lir_bb, bool is_mod, const ImmIntInfo& divisor);
    void lower_unsigned_div_magic32(const Instruction& inst, codegen::LirBlock& lir_bb, bool is_mod, const ImmIntInfo& divisor);
    void lower_unsigned_div_magic64(const Instruction& inst, codegen::LirBlock& lir_bb, bool is_mod, const ImmIntInfo& divisor);
    void lower_shift(const Instruction& inst, codegen::LirBlock& lir_bb, codegen::LirOpcode op32, codegen::LirOpcode op64);
    struct FunnelShiftMatch {
        const Instruction* shr_inst = nullptr;
        const Instruction* shl_inst = nullptr;
        const Value* lo_val = nullptr;
        const Value* hi_val = nullptr;
        uint8_t count = 0;
    };
    FunnelShiftMatch match_funnel_shift(const Instruction& or_inst) const;
    bool lower_funnel_shift(const Instruction& or_inst, codegen::LirBlock& lir_bb);
    void lower_comparison(const Instruction& inst, codegen::LirBlock& lir_bb, Condition cond, Condition float_cond);
    void lower_select(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_call(const Instruction& inst, codegen::LirBlock& lir_bb);
    // Marks `call` as clobbering the caller-saved registers and defining the
    // return register (RAX, or XMM0 for float/vector) for a non-void `ret_t`.
    // Every Call the isel emits goes through this.
    void finish_call(codegen::LirInst& call, Type ret_t) const;
    void lower_invoke(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_throw(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_resume(const Instruction& inst, codegen::LirBlock& lir_bb);
    void append_noreturn_trap(codegen::LirBlock& lir_bb);
    void lower_landing_pad(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_branch(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_branch_if(const Instruction& inst, codegen::LirBlock& lir_bb);
    // Records `br` in peeled_branches_ when its condition reduces to a
    // comparison it can branch on directly; false leaves it to the ordinary
    // fused or tested condition.
    bool find_peeled_branch(const Instruction& br);
    // Records `guard` in parity_guards_ when its condition is such an `eq`.
    bool find_parity_guard(const Instruction& guard);
    // The constants the peeled `and` / `eq` / `ne` instructions of `pb` read,
    // none of which is emitted.
    void count_peeled_folds(const PeeledBranch& pb, std::unordered_map<const Value*, uint32_t>& folded_uses) const;
    bool can_fold_target_arg_imm(const Value* arg, const Value* param) const;
    void emit_target_args(codegen::LirBlock& bb, const BranchTarget& target);
    codegen::LirBlock* create_branch_trampoline(const BranchTarget& target, const char* name, codegen::LirBlock* pred);
    void lower_parity_branch(const Instruction& inst, const PeeledBranch& pb, codegen::LirBlock& lir_bb);
    // The flags of a comparison folded into branch `user`, and the condition
    // true exactly when it is.
    Condition append_fused_compare(const Instruction& cmp, const Instruction& user, codegen::LirBlock& lir_bb);
    void find_and_chains(const Function& mir_fn);
    void find_remat_compares(const Function& mir_fn);
    // Whether `cmp` is fused into the branch, select or chain leaf `user`
    // lowers: a single-use comparison of the user's block, or a
    // rematerialized one (remat_cmps_), from any block.
    bool fused_into(const Instruction* cmp, const Instruction& user) const;
    void lower_and_chain_branch(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_and_chain_guard(const Instruction& inst, codegen::LirBlock& lir_bb, codegen::LirBlock& deopt_block);
    void lower_switch(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_overflow_check(const Instruction& inst, codegen::LirBlock& lir_bb);
    // A peeled branch on an overflow check: the arithmetic into `sum`'s
    // register (or a fresh one), and the flag condition overflow sets.
    Condition append_overflow_arith(const Instruction& check, const Instruction* sum, codegen::LirBlock& lir_bb);
    const Instruction* matching_sum(const Instruction& check, const BasicBlock* passes, const BasicBlock* from) const;
    struct OverflowImm {
        const Value* imm = nullptr;  // the constant operand taken as an immediate
        const Value* reg = nullptr;  // the other operand
        int64_t val = 0;
    };
    OverflowImm overflow_imm(const Instruction& check) const;
    void count_overflow_imm_folds(const Instruction& check, const Instruction* sum,
                                  std::unordered_map<const Value*, uint32_t>& folded_uses) const;
    void lower_return(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_alloca(const Instruction& inst, codegen::LirBlock& lir_bb);
    // bitcast_i64_tagged / bitcast_tagged_i64: a 64-bit register move.
    // Gives a raw word and the tagged value made of it one register
    // (x64_isel_mem.cpp).
    void name_tagged_sources(const Function& mir_fn);
    void lower_tagged_bitcast(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_pinned_tls_read(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_pinned_tls_write(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_read_sp(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_load(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_store(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_load_indexed(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_store_indexed(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_write_barrier(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_atomic(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_safepoint(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_guard(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_vector_instruction(const Instruction& inst, codegen::LirBlock& lir_bb);
    // vcmp_*, vselect, the shifts, vconvert, vbitcast, the roundings and vany
    // (x64_isel_vec_lanes.cpp).
    void lower_vector_lanes(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_vshuffle(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_vfma(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_fp_instruction(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_coro(const Instruction& inst, codegen::LirBlock& lir_bb);
    void lower_zext_i64(const Instruction& inst, codegen::LirBlock& lir_bb);

    // NaN-CANONICALIZING STORES (x64_isel_nan_canon.cpp): a store of
    // `select(ne f, f, K, bitcast_i64_f64 f)` (a NaN-boxing front end's boxed
    // double) as vcmpunordsd, vblendvpd with K held in an xmm, movsd.
    struct NanCanonStore {
        const Value* f = nullptr;
        int64_t canon = 0;
        bool raw = false;
    };
    std::unordered_map<const Instruction*, NanCanonStore> nan_canon_stores_;
    // EXIT-ONLY STATE (x64_isel_guard_state.cpp): a guard state value read
    // by nothing but guards' states that is a conversion GuardStateConv
    // names (through tagged bitcasts) is not computed on the guarded path:
    // each exit writes it from its source.
    struct GuardStateFold {
        const Value* src = nullptr;
        codegen::GuardStateConv conv = codegen::GuardStateConv::None;
        int64_t imm = 0;
    };
    std::unordered_map<const Value*, GuardStateFold> guard_state_folds_;
    void find_guard_state_folds(const Function& mir_fn, std::unordered_map<const Value*, uint32_t>& folded_uses);
    struct XmmConstant {
        const codegen::LirBlock* block = nullptr;
        size_t end = 0;
        codegen::VReg vreg;
    };
    std::unordered_map<int64_t, XmmConstant> xmm_constants_;
    codegen::VReg xmm_constant(codegen::LirBlock& lir_bb, int64_t bits);
    void find_nan_canon_stores(const Function& mir_fn, std::unordered_map<const Value*, uint32_t>& folded_uses);
    // True when `inst` is such a store, emitted to `mem_op`.
    bool lower_nan_canon_store(const Instruction& inst, const codegen::LirOperand& mem_op, codegen::LirBlock& lir_bb);
};

std::unique_ptr<codegen::LirFunction> lower_to_x64_lir(
    const Function& mir_fn,
    const Target& target,
    const CallingConvention& cc
);

} // namespace brass::x64
