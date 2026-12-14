#pragma once

// A map from MIR objects that carry a per-function id (Value, BasicBlock)
// to a small payload, stored in a vector indexed by the id.
//
// Compiler passes look up every operand of every instruction and every
// block of a CFG walk, and a hash map keyed by pointer made those lookups,
// and above all the node allocated per entry, a large share of compiling a
// function: one tier-2 compile of a big function made hundreds of thousands
// of allocations, and the allocator's locks and heap growth were a third of
// every compile thread's time. Ids are dense within a function, so a vector
// serves; ids are not a proven invariant of every producer, though (a cloner
// or a parser may repeat one, and module-level values have ids of their
// own), so a second object with an id already taken goes to a hash map
// instead, and the answer stays exact either way.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace brass {

template <typename Key, typename T>
class DenseIdMap {
public:
    DenseIdMap() = default;
    explicit DenseIdMap(size_t ids) { reserve(ids); }

    void reserve(size_t ids) {
        if (slots_.size() < ids) {
            slots_.resize(ids);
        }
    }

    // Inserts `v` for `k`; false (and nothing changes) when `k` is present.
    bool insert(const Key* k, const T& v) {
        const uint32_t id = k->id();
        if (id >= slots_.size()) {
            // An id far past any function's count is no index to size by.
            if (id >= kMaxDenseId) return spill(k, v);
            reserve(grow_to(id));
        }
        Slot& s = slots_[id];
        if (s.owner == nullptr) {
            s.owner = k;
            s.val = v;
            ++size_;
            return true;
        }
        if (s.owner == k) return false;
        return spill(k, v);
    }

    // The payload of `k`, inserting `init` first when it is absent.
    T& get_or_insert(const Key* k, const T& init) {
        const uint32_t id = k->id();
        if (id < slots_.size()) {
            Slot& s = slots_[id];
            if (s.owner == k) return s.val;
            if (s.owner == nullptr) {
                s.owner = k;
                s.val = init;
                ++size_;
                return s.val;
            }
            auto [it, inserted] = spill_.emplace(k, init);
            if (inserted) ++size_;
            return it->second;
        }
        if (id >= kMaxDenseId) {
            auto [it, inserted] = spill_.emplace(k, init);
            if (inserted) ++size_;
            return it->second;
        }
        reserve(grow_to(id));
        Slot& s = slots_[id];
        s.owner = k;
        s.val = init;
        ++size_;
        return s.val;
    }
    T& operator[](const Key* k) { return get_or_insert(k, T{}); }

    T* find(const Key* k) {
        const uint32_t id = k->id();
        if (id < slots_.size() && slots_[id].owner == k) return &slots_[id].val;
        if (spill_.empty()) return nullptr;
        auto it = spill_.find(k);
        return it == spill_.end() ? nullptr : &it->second;
    }
    const T* find(const Key* k) const { return const_cast<DenseIdMap*>(this)->find(k); }
    bool contains(const Key* k) const { return find(k) != nullptr; }
    // The payload of `k`, or `absent` when it has none.
    T value_or(const Key* k, const T& absent) const {
        const T* found = find(k);
        return found ? *found : absent;
    }

    size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }

    // Drops every entry and keeps the storage for the next fill.
    void clear() {
        for (Slot& s : slots_) {
            if (s.owner) {
                s.owner = nullptr;
                if constexpr (!std::is_trivially_destructible_v<T>) s.val = T{};
            }
        }
        spill_.clear();
        size_ = 0;
    }

    bool erase(const Key* k) {
        const uint32_t id = k->id();
        if (id < slots_.size() && slots_[id].owner == k) {
            slots_[id].owner = nullptr;
            if constexpr (!std::is_trivially_destructible_v<T>) slots_[id].val = T{};
            --size_;
            return true;
        }
        if (spill_.empty()) return false;
        const size_t removed = spill_.erase(k);
        size_ -= removed;
        return removed != 0;
    }

    // Every (key, payload) pair, in no particular order.
    template <typename Fn>
    void for_each(Fn&& fn) const {
        for (const Slot& s : slots_) {
            if (s.owner) fn(s.owner, s.val);
        }
        for (const auto& [k, v] : spill_) fn(k, v);
    }

    template <typename Fn>
    void for_each_mut(Fn&& fn) {
        for (Slot& s : slots_) {
            if (s.owner) fn(s.owner, s.val);
        }
        for (auto& [k, v] : spill_) fn(k, v);
    }

private:
    static constexpr uint32_t kMaxDenseId = 1u << 24;

    struct Slot {
        const Key* owner = nullptr;
        T val{};
    };

    bool spill(const Key* k, const T& v) {
        const bool fresh = spill_.emplace(k, v).second;
        if (fresh) ++size_;
        return fresh;
    }
    static size_t grow_to(uint32_t id) {
        const size_t want = static_cast<size_t>(id) + 1;
        return want < 64 ? 64 : want + want / 2;
    }
    std::vector<Slot> slots_;
    std::unordered_map<const Key*, T> spill_;
    size_t size_ = 0;
};

} // namespace brass
