#pragma once

#include <brass/mir/instruction.hpp>
#include <brass/mir/types.hpp>
#include <brass/mir/opcodes.hpp>
#include <vector>
#include <unordered_map>
#include <string_view>
#include <cstring>
#include <cstdint>

namespace brass {

bool is_pure_gvn_op(const Instruction* inst) noexcept;
// True when `op` producing `type` may have its two operands swapped: float
// (and float-lane) add/mul may not, since the lhs NaN wins.
bool is_commutative_op(Opcode op, Type type) noexcept;

struct GvnExpression {
    Opcode opcode = Opcode::unreachable;
    Type type = Type::void_type();
    const Value* op0 = nullptr;
    const Value* op1 = nullptr;
    const Value* op2 = nullptr;
    uint64_t imm_bits = 0;
    int32_t offset = 0;
    uint8_t scale = 1;
    std::string_view symbol;

    static GvnExpression from_instruction(const Instruction* inst);

    bool operator==(const GvnExpression& other) const noexcept;
};

struct GvnExprHash {
    size_t operator()(const GvnExpression& expr) const noexcept;
};

struct AvailableLoadKey {
    const Value* base = nullptr;
    int32_t offset = 0;
    Type memory_type = Type::void_type();
    uint32_t memory_access_id = 0;

    bool operator==(const AvailableLoadKey& o) const noexcept {
        return base == o.base && offset == o.offset &&
               memory_type == o.memory_type &&
               memory_access_id == o.memory_access_id;
    }
};

struct AvailableLoadHash {
    size_t operator()(const AvailableLoadKey& k) const noexcept {
        size_t h = std::hash<const void*>()(k.base);
        h = h * 31 + static_cast<size_t>(k.offset);
        h = h * 31 + static_cast<size_t>(k.memory_type.kind());
        h = h * 31 + static_cast<size_t>(k.memory_access_id);
        return h;
    }
};

template <typename K, typename V, typename Hash>
class FlatScopedMap {
public:
    void enter_scope() { scope_marks_.push_back(undo_.size()); }

    void exit_scope() {
        if (scope_marks_.empty()) return;
        const size_t mark = scope_marks_.back();
        scope_marks_.pop_back();
        while (undo_.size() > mark) {
            const UndoEntry& u = undo_.back();
            erase_with_hash(u.key, u.hash);
            undo_.pop_back();
        }
    }

    V lookup(const K& key) const noexcept {
        if (buckets_.empty()) return nullptr;
        const size_t h = Hash{}(key);
        const size_t mask = buckets_.size() - 1;
        size_t i = h & mask;
        for (;;) {
            const Slot& s = buckets_[i];
            if (s.state == 0) return nullptr;
            if (s.state == 1 && s.hash == h && s.key == key) return s.val;
            i = (i + 1) & mask;
        }
    }

    // Single hash + probe: returns the existing value if present, otherwise
    // inserts `val` and returns nullptr.
    V lookup_or_insert(const K& key, V val) {
        if (scope_marks_.empty()) enter_scope();
        if (buckets_.empty()) rehash(64);
        else if ((live_ + tombstones_ + 1) * 10 >= buckets_.size() * 7) {
            size_t next_cap = buckets_.size();
            if ((live_ + 1) * 2 >= next_cap) next_cap *= 2;
            rehash(next_cap);
        }
        const size_t h = Hash{}(key);
        const size_t mask = buckets_.size() - 1;
        size_t i = h & mask;
        size_t first_tomb = ~size_t(0);
        for (;;) {
            Slot& s = buckets_[i];
            if (s.state == 0) {
                size_t dst = (first_tomb != ~size_t(0)) ? first_tomb : i;
                if (buckets_[dst].state == 2) --tombstones_;
                buckets_[dst] = Slot{key, val, h, 1};
                ++live_;
                undo_.push_back({key, h});
                return nullptr;
            }
            if (s.state == 1 && s.hash == h && s.key == key) return s.val;
            if (s.state == 2 && first_tomb == ~size_t(0)) first_tomb = i;
            i = (i + 1) & mask;
        }
    }

    void clear() {
        for (Slot& s : buckets_) s.state = 0;
        live_ = 0;
        tombstones_ = 0;
        undo_.clear();
        scope_marks_.clear();
    }

    void insert(const K& key, V val) {
        (void)lookup_or_insert(key, val);
    }

private:
    struct Slot {
        K key{};
        V val = nullptr;
        size_t hash = 0;
        uint8_t state = 0; // 0 = empty, 1 = live, 2 = tombstone
    };
    struct UndoEntry {
        K key;
        size_t hash;
    };

    void erase_with_hash(const K& key, size_t h) noexcept {
        const size_t mask = buckets_.size() - 1;
        size_t i = h & mask;
        for (;;) {
            Slot& s = buckets_[i];
            if (s.state == 0) return;
            if (s.state == 1 && s.hash == h && s.key == key) {
                s.state = 2;
                --live_;
                ++tombstones_;
                return;
            }
            i = (i + 1) & mask;
        }
    }

    void rehash(size_t cap) {
        std::vector<Slot> old = std::move(buckets_);
        buckets_.assign(cap, Slot{});
        tombstones_ = 0;
        const size_t mask = cap - 1;
        for (const Slot& s : old) {
            if (s.state != 1) continue;
            size_t i = s.hash & mask;
            while (buckets_[i].state != 0) i = (i + 1) & mask;
            buckets_[i] = s;
        }
    }

    std::vector<Slot> buckets_;
    size_t live_ = 0;
    size_t tombstones_ = 0;
    std::vector<UndoEntry> undo_;
    std::vector<size_t> scope_marks_;
};

class GvnTable {
public:
    void enter_scope();
    void exit_scope();

    Value* lookup_expression(const GvnExpression& expr) const;
    void insert_expression(const GvnExpression& expr, Value* val);
    Value* lookup_or_insert_expression(const GvnExpression& expr, Value* val);

    Value* lookup_load(const AvailableLoadKey& key) const;
    void insert_load(const AvailableLoadKey& key, Value* val);
    Value* lookup_or_insert_load(const AvailableLoadKey& key, Value* val);
    void clear();

private:
    FlatScopedMap<GvnExpression, Value*, GvnExprHash> expr_map_;
    FlatScopedMap<AvailableLoadKey, Value*, AvailableLoadHash> load_map_;
};

} // namespace brass
