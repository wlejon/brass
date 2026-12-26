#pragma once

#include <brass/mir/loop_vectorize.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <brass/mir/dominators.hpp>
#include <vector>
#include <unordered_set>

namespace brass {

struct AffineIndexTerm {
    Value* val = nullptr;
    bool negate = false;
    bool operator==(const AffineIndexTerm& o) const noexcept {
        return val == o.val && negate == o.negate;
    }
};

struct VectorizableMemOp {
    Instruction* inst = nullptr;
    bool is_store = false;
    Value* base = nullptr;
    Value* index = nullptr;
    uint8_t scale = 0;
    int32_t offset = 0;
    Type elem_type;
    std::vector<AffineIndexTerm> index_terms;
    // Intermediate prefix offsets (in order from iv outward) for i32 wrap checks.
    std::vector<std::pair<std::vector<AffineIndexTerm>, int64_t>> i32_prefixes;
    int64_t const_elem_offset = 0;
    bool index_is_i32 = false;
    // The index is made of the low half of a 64-bit counter, which must then
    // stay within 0 .. INT32_MAX.
    bool truncates_iv = false;
    bool index_is_zext = false;
};

struct VectorizableLoopInfo {
    bool is_vectorizable = false;
    BasicBlock* header = nullptr;
    BasicBlock* body = nullptr;
    BasicBlock* latch = nullptr;
    BasicBlock* preheader = nullptr;
    BasicBlock* exit_bb = nullptr;
    bool exit_on_false = true;

    size_t primary_iv_index = 0;
    Type iv_type = Type::i64();
    Value* init_iv = nullptr;
    Value* limit_val = nullptr;
    Opcode cmp_opcode = Opcode::slt;

    uint32_t vector_width = 4;
    Type elem_type = Type::f32();
    Type vec_type = Type::f32x4();
    bool f32_through_f64 = false;  // elem_type is f64, and memory may hold f32

    bool has_reduction = false;
    size_t reduction_param_index = 0;
    Type reduction_type = Type::f32();
    Instruction* reduction_update_inst = nullptr;
    Value* reduction_init_val = nullptr;

    std::vector<VectorizableMemOp> mem_ops;
    std::unordered_set<const Instruction*> index_only_insts;
    struct RuntimeAliasCheck {
        VectorizableMemOp op1;
        VectorizableMemOp op2;
    };
    std::vector<RuntimeAliasCheck> alias_checks;
};

// The lane compare that says what `op` says of `t`, or `op` itself for none.
Opcode lane_compare(Opcode op, Type t);

// Whether a value of type `t` goes in the loop's lanes.
inline bool has_lanes(const VectorizableLoopInfo& vli, Type t) {
    return t.size_in_bytes() == vli.elem_type.size_in_bytes() || (vli.f32_through_f64 && t == Type::f32());
}

bool analyze_vectorizable_loop(
    Function& fn,
    LoopInfo& loop,
    const DominatorTree& dom,
    VectorizableLoopInfo& vli,
    const LoopVectorizeOptions& options
);

} // namespace brass