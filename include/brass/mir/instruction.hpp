#pragma once

#include <brass/core/span.hpp>
#include <brass/mir/types.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/mir/proof_cert.hpp>
#include <brass/debug/source_loc.hpp>
#include <bit>
#include <cstdint>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

namespace brass {

class BasicBlock;
class Function;
class Instruction;

enum class ValueKind : uint8_t {
    InstructionResult,
    BlockParam
};

class Value {
public:
    Value() noexcept = default;
    Value(uint32_t id, Type type, ValueKind kind) noexcept
        : id_(id), type_(type), kind_(kind) {}

    uint32_t id() const noexcept { return id_; }
    void set_id(uint32_t id) noexcept { id_ = id; }

    Type type() const noexcept { return type_; }
    void set_type(Type type) noexcept { type_ = type; }

    ValueKind kind() const noexcept { return kind_; }
    bool is_block_param() const noexcept { return kind_ == ValueKind::BlockParam; }
    bool is_instruction() const noexcept { return kind_ == ValueKind::InstructionResult; }

    Instruction* defining_instruction() const noexcept { return is_instruction() ? def_inst_ : nullptr; }
    void set_defining_instruction(Instruction* inst) noexcept {
        def_inst_ = inst;
        kind_ = ValueKind::InstructionResult;
    }

    // The block a parameter belongs to; null for an instruction's result.
    BasicBlock* defining_block() const noexcept { return is_block_param() ? def_block_ : nullptr; }
    uint32_t param_index() const noexcept { return param_index_; }
    void set_block_param(BasicBlock* block, uint32_t idx) noexcept {
        def_block_ = block;
        param_index_ = idx;
        kind_ = ValueKind::BlockParam;
    }

    bool is_noalias() const noexcept { return is_noalias_; }
    void set_noalias(bool noalias = true) noexcept { is_noalias_ = noalias; }

private:
    uint32_t id_ = 0;
    Type type_ = Type::void_type();
    ValueKind kind_ = ValueKind::InstructionResult;
    bool is_noalias_ = false;
    uint32_t param_index_ = 0;
    // By kind_: what defines the value.
    union {
        Instruction* def_inst_ = nullptr;
        BasicBlock* def_block_;
    };
};

struct BranchTarget {
    BasicBlock* block = nullptr;
    std::vector<Value*> args;

    BranchTarget() = default;
    explicit BranchTarget(BasicBlock* b) : block(b) {}
    BranchTarget(BasicBlock* b, std::vector<Value*> a) : block(b), args(std::move(a)) {}
};

struct SwitchCase {
    int64_t value = 0;
    BranchTarget target;

    SwitchCase() = default;
    SwitchCase(int64_t v, BasicBlock* b) : value(v), target(b) {}
    SwitchCase(int64_t v, BasicBlock* b, std::vector<Value*> a) : value(v), target(b, std::move(a)) {}
    SwitchCase(int64_t v, BranchTarget t) : value(v), target(std::move(t)) {}
};

// Inline small-vector for MIR instruction operands: 2 inline pointers, which
// hold the operands of 97% of a large program's instructions (it has millions,
// so two slots more would be 16 bytes of each for nothing); more go to the heap.
class SmallOperandVec {
public:
    static constexpr uint32_t kInline = 2;
    using value_type = Value*;
    using iterator = Value**;
    using const_iterator = Value* const*;

    SmallOperandVec() noexcept = default;
    ~SmallOperandVec() {
        if (cap_ > kInline) delete[] heap_;
    }
    SmallOperandVec(const SmallOperandVec& o) : count_(o.count_) {
        if (count_ <= kInline) {
            cap_ = kInline;
            for (uint32_t i = 0; i < count_; ++i) inline_[i] = o.inline_[i];
        } else {
            cap_ = count_;
            heap_ = new Value*[cap_];
            Value* const* src = o.data();
            for (uint32_t i = 0; i < count_; ++i) heap_[i] = src[i];
        }
    }
    SmallOperandVec& operator=(const SmallOperandVec& o) {
        if (this == &o) return *this;
        if (o.count_ > cap_) {
            if (cap_ > kInline) delete[] heap_;
            cap_ = o.count_;
            heap_ = new Value*[cap_];
        }
        count_ = o.count_;
        Value** dst = data();
        Value* const* src = o.data();
        for (uint32_t i = 0; i < count_; ++i) dst[i] = src[i];
        return *this;
    }
    SmallOperandVec(SmallOperandVec&& o) noexcept : count_(o.count_), cap_(o.cap_) {
        if (cap_ > kInline) {
            heap_ = o.heap_;
        } else {
            for (uint32_t i = 0; i < count_; ++i) inline_[i] = o.inline_[i];
        }
        o.count_ = 0;
        o.cap_ = kInline;
    }
    SmallOperandVec& operator=(SmallOperandVec&& o) noexcept {
        if (this == &o) return *this;
        if (cap_ > kInline) delete[] heap_;
        count_ = o.count_;
        cap_ = o.cap_;
        if (cap_ > kInline) {
            heap_ = o.heap_;
        } else {
            for (uint32_t i = 0; i < count_; ++i) inline_[i] = o.inline_[i];
        }
        o.count_ = 0;
        o.cap_ = kInline;
        return *this;
    }

    size_t size() const noexcept { return count_; }
    bool empty() const noexcept { return count_ == 0; }
    Value** data() noexcept { return cap_ <= kInline ? inline_ : heap_; }
    Value* const* data() const noexcept { return cap_ <= kInline ? inline_ : heap_; }
    Value** begin() noexcept { return data(); }
    Value** end() noexcept { return data() + count_; }
    Value* const* begin() const noexcept { return data(); }
    Value* const* end() const noexcept { return data() + count_; }
    Value*& operator[](size_t i) noexcept { return data()[i]; }
    Value* operator[](size_t i) const noexcept { return data()[i]; }
    Value*& front() noexcept { return data()[0]; }
    Value* front() const noexcept { return data()[0]; }
    Value*& back() noexcept { return data()[count_ - 1]; }
    Value* back() const noexcept { return data()[count_ - 1]; }

    void push_back(Value* v) {
        if (count_ == cap_) grow(count_ + 1);
        data()[count_++] = v;
    }
    void pop_back() noexcept {
        if (count_ > 0) --count_;
    }
    void clear() noexcept { count_ = 0; }
    void reserve(size_t n) {
        if (n > cap_) grow(static_cast<uint32_t>(n));
    }
    void resize(size_t n, Value* v = nullptr) {
        if (n > cap_) grow(static_cast<uint32_t>(n));
        Value** dst = data();
        for (size_t i = count_; i < n; ++i) dst[i] = v;
        count_ = static_cast<uint32_t>(n);
    }
    Value** erase(Value** pos) noexcept {
        Value** base = data();
        const uint32_t idx = static_cast<uint32_t>(pos - base);
        if (idx >= count_) return base + count_;
        for (uint32_t i = idx; i + 1 < count_; ++i) base[i] = base[i + 1];
        --count_;
        return base + idx;
    }
    template <typename It>
    void assign(It first, It last) {
        clear();
        for (; first != last; ++first) push_back(*first);
    }

private:
    void grow(uint32_t min_cap) {
        uint32_t new_cap = cap_ * 2u;
        while (new_cap < min_cap) new_cap *= 2u;
        Value** buf = new Value*[new_cap];
        Value* const* src = data();
        for (uint32_t i = 0; i < count_; ++i) buf[i] = src[i];
        if (cap_ > kInline) delete[] heap_;
        heap_ = buf;
        cap_ = new_cap;
    }

    union {
        Value* inline_[kInline]{};
        Value** heap_;
    };
    uint32_t count_ = 0;
    uint32_t cap_ = kInline;
};

class Instruction {
public:
    explicit Instruction(Opcode op = Opcode::unreachable, Type type = Type::void_type()) noexcept
        : opcode_(op), type_(type) {}

    Opcode opcode() const noexcept { return opcode_; }
    void set_opcode(Opcode op) noexcept { opcode_ = op; }

    Type type() const noexcept { return type_; }
    void set_type(Type type) noexcept { type_ = type; }

    Value* result() const noexcept { return result_; }
    void set_result(Value* res) noexcept { result_ = res; }

    BasicBlock* parent() const noexcept { return parent_; }
    void set_parent(BasicBlock* bb) noexcept { parent_ = bb; }

    Instruction* prev() const noexcept { return prev_; }
    void set_prev(Instruction* p) noexcept { prev_ = p; }

    Instruction* next() const noexcept { return next_; }
    void set_next(Instruction* n) noexcept { next_ = n; }

    const SmallOperandVec& operands() const noexcept { return operands_; }
    SmallOperandVec& operands() noexcept { return operands_; }
    Value* operand(size_t idx) const noexcept {
        return (idx < operands_.size()) ? operands_[idx] : nullptr;
    }
    size_t operand_count() const noexcept { return operands_.size(); }

    void add_operand(Value* val) { operands_.push_back(val); }
    void set_operand(size_t idx, Value* val) {
        if (idx < operands_.size()) {
            operands_[idx] = val;
        }
    }

    int64_t imm_i64() const noexcept { return imm_bits_; }
    void set_imm_i64(int64_t val) noexcept { imm_bits_ = val; }

    int32_t imm_i32() const noexcept { return static_cast<int32_t>(imm_bits_); }
    void set_imm_i32(int32_t val) noexcept { imm_bits_ = static_cast<int64_t>(val); }

    double imm_f64() const noexcept { return std::bit_cast<double>(imm_bits_); }
    void set_imm_f64(double val) noexcept { imm_bits_ = std::bit_cast<int64_t>(val); }

    uint8_t scale() const noexcept { return scale_; }
    void set_scale(uint8_t scale) noexcept { scale_ = scale; }

    int32_t offset() const noexcept { return offset_; }
    void set_offset(int32_t offset) noexcept { offset_ = offset; }

    Type memory_type() const noexcept { return memory_type_; }
    void set_memory_type(Type t) noexcept { memory_type_ = t; }

    // The memory a load or store touches, as its front end names it: two
    // accesses of different non-zero classes never overlap (a table's
    // header fields and its array's elements). 0 is any memory.
    uint8_t alias_class() const noexcept { return alias_class_; }
    void set_alias_class(uint8_t c) noexcept { alias_class_ = c; }

    // A call its front end wants inlined (a call it has bet the callee of,
    // in a hot path): the inliner weighs the callee against its hinted
    // budget (InlinerOptions::hinted_callee_instruction_count), not the
    // general one.
    bool inline_hint() const noexcept { return inline_hint_; }
    void set_inline_hint(bool hint = true) noexcept { inline_hint_ = hint; }

    // An `alloca` whose contents never live across a guard (scratch, such as
    // a buffer a call stages its arguments in): a guard's state need not
    // carry it, and a resume twin makes one of its own (resume_twin.hpp).
    bool fresh_in_twin() const noexcept { return fresh_in_twin_; }
    void set_fresh_in_twin(bool fresh = true) noexcept { fresh_in_twin_ = fresh; }

    // A load (e.g. a runtime object's verified internal header field) that
    // may safely be hoisted past in-loop bounds checks whose bound came from an
    // already-invariant load on the same object, provided no in-loop test of
    // the object's own identity/kind remains before it.
    bool non_trapping_load() const noexcept { return non_trapping_load_; }
    void set_non_trapping_load(bool non_trapping = true) noexcept { non_trapping_load_ = non_trapping; }

    // A load whose loaded word is a non-moving runtime address or metadata
    // value (never a movable GC object address or NaN-boxed GC reference,
    // e.g. a Shape* in a non-moving arena). Its result is not GcSensitive
    // even when its base address was derived from a tagged GC root.
    bool non_moving_load() const noexcept { return non_moving_load_; }
    void set_non_moving_load(bool non_moving = true) noexcept { non_moving_load_ = non_moving; }

    // A load that is safe only behind the tests before it (a bounds check in
    // the same loop). It may be merged with an equal load that dominates it,
    // but no pass computes it anywhere else.
    bool checked_load() const noexcept { return checked_load_; }
    void set_checked_load(bool checked = true) noexcept { checked_load_ = checked; }

    bool no_contraction() const noexcept { return no_contraction_; }
    void set_no_contraction(bool on = true) noexcept { no_contraction_ = on; }

    // The plain attributes a copy of `src` keeps: immediates, scale, offset,
    // memory type, alias class, inline hint, fresh-in-twin, non-trapping-load,
    // non-moving-load, checked-load, no-contraction (not symbols, which live in a module's
    // pool, nor the debug location or a barrier certificate).
    void copy_attributes_from(const Instruction& src) noexcept {
        imm_bits_ = src.imm_bits_;
        scale_ = src.scale_;
        offset_ = src.offset_;
        memory_type_ = src.memory_type_;
        alias_class_ = src.alias_class_;
        inline_hint_ = src.inline_hint_;
        fresh_in_twin_ = src.fresh_in_twin_;
        non_trapping_load_ = src.non_trapping_load_;
        non_moving_load_ = src.non_moving_load_;
        checked_load_ = src.checked_load_;
        no_contraction_ = src.no_contraction_;
    }

    bool has_extra() const noexcept { return extra_ != nullptr; }

    std::string_view symbol() const noexcept { return symbol_; }
    void set_symbol(std::string_view sym) noexcept { symbol_ = sym; }

    // A patchable_call's default target. On a `call` or `invoke`: the call's
    // entry cell, a word of the image that holds the address called (x64:
    // `call [rip + cell]`). Whatever the cell holds computes what the named
    // callee computes, which is all the passes read; a front end stores
    // another entry of the callee there (a resume twin's generic entry,
    // docs/speculation_and_deopt.md 7.3.7).
    std::string_view extra_symbol() const noexcept {
        return extra_ && extra_->rare ? extra_->rare->extra_symbol : std::string_view{};
    }
    void set_extra_symbol(std::string_view sym) {
        if (sym.empty() && !(extra_ && extra_->rare)) return;
        ensure_rare().extra_symbol = sym;
    }

    uint32_t resume_id() const noexcept { return static_cast<uint32_t>(imm_bits_); }
    // A guard's id is reported to its function (Function::
    // note_guard_resume_id), which hands out the next fresh one.
    void set_resume_id(uint32_t id) noexcept;

    uint32_t site_id() const noexcept { return static_cast<uint32_t>(imm_bits_); }
    void set_site_id(uint32_t id) noexcept { imm_bits_ = static_cast<int64_t>(id); }

    uint32_t lane() const noexcept { return static_cast<uint32_t>(imm_bits_); }
    void set_lane(uint32_t l) noexcept { imm_bits_ = static_cast<int64_t>(l); }

    uint32_t shuffle_mask() const noexcept { return static_cast<uint32_t>(imm_bits_); }
    void set_shuffle_mask(uint32_t m) noexcept { imm_bits_ = static_cast<int64_t>(m); }

    const BranchTarget& branch_target() const noexcept {
        return extra_ ? extra_->branch_target : empty_branch_target();
    }
    BranchTarget& branch_target() { return ensure_extra().branch_target; }
    void set_branch_target(BranchTarget target) { ensure_extra().branch_target = std::move(target); }

    const BranchTarget& default_target() const noexcept { return branch_target(); }
    BranchTarget& default_target() { return branch_target(); }
    void set_default_target(BranchTarget target) { set_branch_target(std::move(target)); }

    const std::vector<SwitchCase>& switch_cases() const noexcept {
        return extra_ && extra_->rare ? extra_->rare->switch_cases : empty_switch_cases();
    }
    std::vector<SwitchCase>& switch_cases() { return ensure_rare().switch_cases; }
    void add_switch_case(int64_t value, BranchTarget target) {
        ensure_rare().switch_cases.push_back(SwitchCase(value, std::move(target)));
    }
    void add_switch_case(int64_t value, BasicBlock* block, std::vector<Value*> args = {}) {
        ensure_rare().switch_cases.push_back(SwitchCase(value, block, std::move(args)));
    }

    const BranchTarget& true_target() const noexcept {
        return extra_ ? extra_->true_target : empty_branch_target();
    }
    BranchTarget& true_target() { return ensure_extra().true_target; }
    void set_true_target(BranchTarget target) { ensure_extra().true_target = std::move(target); }

    const BranchTarget& false_target() const noexcept {
        return extra_ ? extra_->false_target : empty_branch_target();
    }
    BranchTarget& false_target() { return ensure_extra().false_target; }
    void set_false_target(BranchTarget target) { ensure_extra().false_target = std::move(target); }

    const BranchTarget& normal_target() const noexcept { return true_target(); }
    BranchTarget& normal_target() { return true_target(); }
    void set_normal_target(BranchTarget target) { set_true_target(std::move(target)); }

    const BranchTarget& unwind_target() const noexcept { return false_target(); }
    BranchTarget& unwind_target() { return false_target(); }
    void set_unwind_target(BranchTarget target) { set_false_target(std::move(target)); }

    const std::vector<Value*>& state_map() const noexcept {
        return extra_ && extra_->rare ? extra_->rare->state_map : empty_state_map();
    }
    std::vector<Value*>& state_map() { return ensure_rare().state_map; }
    void add_state_value(Value* val) { ensure_rare().state_map.push_back(val); }

    bool is_terminator() const noexcept { return brass::is_terminator(opcode_); }
    bool is_branch() const noexcept { return brass::is_branch(opcode_); }
    bool is_call() const noexcept { return brass::is_call(opcode_); }
    bool has_side_effects() const noexcept { return brass::has_side_effects(opcode_); }
    bool produces_value() const noexcept { return result_ != nullptr && !type_.is_void(); }

    DebugLoc loc() const noexcept { return loc_; }
    void set_loc(DebugLoc loc) noexcept { loc_ = loc; }
    void set_loc(uint32_t file_id, uint32_t line, uint32_t col = 0, uint32_t inlined = 0) noexcept {
        loc_ = DebugLoc(file_id, line, col, inlined);
    }

    BarrierCertKind barrier_cert() const noexcept { return barrier_cert_; }
    void set_barrier_cert(BarrierCertKind cert) noexcept { barrier_cert_ = cert; }

private:
    // What a switch, a guard and a call through a cell have besides.
    struct RareData {
        std::vector<SwitchCase> switch_cases;
        std::vector<Value*> state_map;
        std::string_view extra_symbol;
    };
    // A branch's targets: one instruction in seven has them.
    struct ExtraData {
        BranchTarget branch_target;
        BranchTarget true_target;
        BranchTarget false_target;
        std::unique_ptr<RareData> rare;
    };

    ExtraData& ensure_extra();
    RareData& ensure_rare();
    static const BranchTarget& empty_branch_target() noexcept;
    static const std::vector<SwitchCase>& empty_switch_cases() noexcept;
    static const std::vector<Value*>& empty_state_map() noexcept;

    Value* result_ = nullptr;
    BasicBlock* parent_ = nullptr;
    Instruction* prev_ = nullptr;
    Instruction* next_ = nullptr;
    int64_t imm_bits_ = 0;

    std::string_view symbol_;
    SmallOperandVec operands_;
    std::unique_ptr<ExtraData> extra_;
    DebugLoc loc_;

    int32_t offset_ = 0;
    Opcode opcode_ = Opcode::unreachable;
    Type type_ = Type::void_type();
    Type memory_type_ = Type::void_type();
    uint8_t scale_ = 1;
    uint8_t alias_class_ = 0;
    bool inline_hint_ : 1 = false;
    bool fresh_in_twin_ : 1 = false;
    bool non_trapping_load_ : 1 = false;
    bool non_moving_load_ : 1 = false;
    bool checked_load_ : 1 = false;
    bool no_contraction_ : 1 = false;
    BarrierCertKind barrier_cert_ = BarrierCertKind::None;
};

} // namespace brass
