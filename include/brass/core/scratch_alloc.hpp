#pragma once

// A per-thread pool for the short-lived containers of a compile: liveness
// sets, intervals, pass-local maps. Freed blocks go onto a free list of
// their size class and the next allocation of that size takes one back, so
// a pass that builds and drops the same tables per function never reaches
// the system allocator once the pool is warm.
//
// Why: on the eight compile threads, glibc's per-thread cache holds seven
// blocks per size, and every allocation or free past that took its arena's
// lock. A tier-2 compile of a big function makes hundreds of thousands of
// node allocations, so those locks (and the heap growth behind them: one
// mprotect per page) were a third of each compile thread's time.
//
// A block belongs to the thread that allocated it: ScratchAllocator records
// its pool, and freeing it on another thread is a fatal error rather than a
// corrupted free list. So only containers that live and die inside one
// compile on one thread may use it. When a thread's live scratch bytes fall
// to zero the pool resets, keeping kRetainedBytes of chunks for the next
// compile and returning the rest.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <map>
#include <new>
#include <set>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace brass {

class ScratchPool {
public:
    // The calling thread's pool.
    static ScratchPool& local() noexcept;

    void* allocate(size_t bytes, size_t align);
    void deallocate(void* p, size_t bytes, size_t align) noexcept;

    // For a class's operator new / delete, which has no allocator to carry
    // the pool: the block records its pool in a header, so a delete on
    // another thread is caught (a fatal error) like any other.
    static void* allocate_owned(size_t bytes);
    static void deallocate_owned(void* p, size_t bytes) noexcept;

    ScratchPool() = default;
    ~ScratchPool();
    ScratchPool(const ScratchPool&) = delete;
    ScratchPool& operator=(const ScratchPool&) = delete;

private:
    // Classes of 16-byte steps up to 256 bytes, then powers of two to
    // kMaxPooled; anything larger is the system allocator's (a large block
    // is rare, and a free list of them would hold memory for nothing).
    static constexpr size_t kMaxPooled = 64 * 1024;
    static constexpr size_t kClasses = 16 + 8;
    static constexpr size_t kChunkBytes = 256 * 1024;
    static constexpr size_t kRetainedBytes = 4 * 1024 * 1024;

    static size_t class_of(size_t bytes) noexcept;
    static size_t class_bytes(size_t cls) noexcept;
    void* refill(size_t cls);
    void reset() noexcept;

    struct FreeBlock { FreeBlock* next; };
    FreeBlock* free_[kClasses] = {};
    std::vector<void*> chunks_;   // every chunk, oldest first
    size_t chunk_in_use_ = 0;     // index of the chunk being carved
    char* bump_ = nullptr;
    char* bump_end_ = nullptr;
    size_t live_bytes_ = 0;
};

template <typename T>
class ScratchAllocator {
public:
    using value_type = T;
    using propagate_on_container_copy_assignment = std::true_type;
    using propagate_on_container_move_assignment = std::true_type;
    using propagate_on_container_swap = std::true_type;
    using is_always_equal = std::false_type;

    ScratchAllocator() noexcept : pool_(&ScratchPool::local()) {}
    template <typename U>
    ScratchAllocator(const ScratchAllocator<U>& other) noexcept : pool_(other.pool()) {}

    T* allocate(size_t n) { return static_cast<T*>(pool_->allocate(n * sizeof(T), alignof(T))); }
    void deallocate(T* p, size_t n) noexcept { pool_->deallocate(p, n * sizeof(T), alignof(T)); }

    // A copy made on another thread draws from that thread's pool.
    ScratchAllocator select_on_container_copy_construction() const noexcept { return ScratchAllocator(); }

    ScratchPool* pool() const noexcept { return pool_; }

    template <typename U>
    bool operator==(const ScratchAllocator<U>& other) const noexcept { return pool_ == other.pool(); }

private:
    ScratchPool* pool_;
};

template <typename T>
using ScratchVector = std::vector<T, ScratchAllocator<T>>;
template <typename K, typename V, typename H = std::hash<K>, typename E = std::equal_to<K>>
using ScratchMap = std::unordered_map<K, V, H, E, ScratchAllocator<std::pair<const K, V>>>;
template <typename K, typename H = std::hash<K>, typename E = std::equal_to<K>>
using ScratchSet = std::unordered_set<K, H, E, ScratchAllocator<K>>;
template <typename K, typename V, typename C = std::less<K>>
using ScratchOrderedMap = std::map<K, V, C, ScratchAllocator<std::pair<const K, V>>>;
template <typename K, typename C = std::less<K>>
using ScratchOrderedSet = std::set<K, C, ScratchAllocator<K>>;

template <typename T, size_t InlineN>
class SmallScratchVector {
    static_assert(std::is_trivially_copyable_v<T>);
public:
    using value_type = T;
    using iterator = T*;
    using const_iterator = const T*;

    SmallScratchVector() noexcept = default;
    ~SmallScratchVector() noexcept { release_heap(); }

    SmallScratchVector(const SmallScratchVector& o) { copy_from(o); }
    SmallScratchVector& operator=(const SmallScratchVector& o) {
        if (this != &o) {
            clear();
            copy_from(o);
        }
        return *this;
    }

    SmallScratchVector(SmallScratchVector&& o) noexcept { move_from(std::move(o)); }
    SmallScratchVector& operator=(SmallScratchVector&& o) noexcept {
        if (this != &o) {
            release_heap();
            move_from(std::move(o));
        }
        return *this;
    }

    SmallScratchVector& operator=(std::initializer_list<T> list) {
        if (list.size() > cap_) grow(list.size());
        size_ = 0;
        for (const T& v : list) data()[size_++] = v;
        return *this;
    }

    T* data() noexcept { return heap_ ? heap_ : inline_; }
    const T* data() const noexcept { return heap_ ? heap_ : inline_; }
    size_t size() const noexcept { return size_; }
    size_t capacity() const noexcept { return cap_; }
    bool empty() const noexcept { return size_ == 0; }

    T& operator[](size_t i) noexcept { return data()[i]; }
    const T& operator[](size_t i) const noexcept { return data()[i]; }
    T& front() noexcept { return data()[0]; }
    const T& front() const noexcept { return data()[0]; }
    T& back() noexcept { return data()[size_ - 1]; }
    const T& back() const noexcept { return data()[size_ - 1]; }

    T* begin() noexcept { return data(); }
    T* end() noexcept { return data() + size_; }
    const T* begin() const noexcept { return data(); }
    const T* end() const noexcept { return data() + size_; }
    const T* cbegin() const noexcept { return data(); }
    const T* cend() const noexcept { return data() + size_; }

    void clear() noexcept { size_ = 0; }
    void pop_back() noexcept { --size_; }

    void reserve(size_t n) {
        if (n > cap_) grow(n);
    }

    void push_back(const T& v) {
        const T copy = v;
        if (size_ == cap_) grow(std::max<size_t>(cap_ ? static_cast<size_t>(cap_) * 2 : 4, InlineN));
        data()[size_++] = copy;
    }

    template <typename... Args>
    T& emplace_back(Args&&... args) {
        T val(std::forward<Args>(args)...);
        if (size_ == cap_) grow(std::max<size_t>(cap_ ? static_cast<size_t>(cap_) * 2 : 4, InlineN));
        T& slot = data()[size_++];
        slot = val;
        return slot;
    }

    void resize(size_t n, const T& fill = T{}) {
        const T copy = fill;
        if (n > cap_) grow(std::max(n, cap_ ? static_cast<size_t>(cap_) * 2 : size_t{4}));
        if (n > size_) {
            T* p = data();
            for (size_t i = size_; i < n; ++i) p[i] = copy;
        }
        size_ = static_cast<uint32_t>(n);
    }

    void assign(size_t n, const T& val) {
        const T copy = val;
        if (n > cap_) grow(n);
        T* p = data();
        for (size_t i = 0; i < n; ++i) p[i] = copy;
        size_ = static_cast<uint32_t>(n);
    }

private:
    void release_heap() noexcept {
        if (heap_) {
            ScratchPool::local().deallocate(heap_, static_cast<size_t>(cap_) * sizeof(T), alignof(T));
            heap_ = nullptr;
        }
    }

    void grow(size_t new_cap) {
        T* next = static_cast<T*>(ScratchPool::local().allocate(new_cap * sizeof(T), alignof(T)));
        if (size_ > 0) std::memcpy(next, data(), static_cast<size_t>(size_) * sizeof(T));
        release_heap();
        heap_ = next;
        cap_ = static_cast<uint32_t>(new_cap);
    }

    void copy_from(const SmallScratchVector& o) {
        if (o.size_ > cap_) grow(o.size_);
        if (o.size_ > 0) std::memcpy(data(), o.data(), static_cast<size_t>(o.size_) * sizeof(T));
        size_ = o.size_;
    }

    void move_from(SmallScratchVector&& o) noexcept {
        if (o.heap_) {
            heap_ = o.heap_;
            size_ = o.size_;
            cap_ = o.cap_;
            o.heap_ = nullptr;
            o.size_ = 0;
            o.cap_ = static_cast<uint32_t>(InlineN);
        } else {
            heap_ = nullptr;
            cap_ = static_cast<uint32_t>(InlineN);
            size_ = o.size_;
            if (size_ > 0) std::memcpy(inline_, o.inline_, static_cast<size_t>(size_) * sizeof(T));
            o.size_ = 0;
        }
    }

    T* heap_ = nullptr;
    uint32_t size_ = 0;
    uint32_t cap_ = static_cast<uint32_t>(InlineN);
    T inline_[InlineN]{};
};

template <typename T>
class SmallScratchVector<T, 0> {
    static_assert(std::is_trivially_copyable_v<T>);
public:
    using value_type = T;
    using iterator = T*;
    using const_iterator = const T*;

    SmallScratchVector() noexcept = default;
    ~SmallScratchVector() noexcept { release_heap(); }

    SmallScratchVector(const SmallScratchVector& o) { copy_from(o); }
    SmallScratchVector& operator=(const SmallScratchVector& o) {
        if (this != &o) {
            clear();
            copy_from(o);
        }
        return *this;
    }

    SmallScratchVector(SmallScratchVector&& o) noexcept
        : heap_(o.heap_), size_(o.size_), cap_(o.cap_) {
        o.heap_ = nullptr;
        o.size_ = 0;
        o.cap_ = 0;
    }
    SmallScratchVector& operator=(SmallScratchVector&& o) noexcept {
        if (this != &o) {
            release_heap();
            heap_ = o.heap_;
            size_ = o.size_;
            cap_ = o.cap_;
            o.heap_ = nullptr;
            o.size_ = 0;
            o.cap_ = 0;
        }
        return *this;
    }

    SmallScratchVector& operator=(std::initializer_list<T> list) {
        if (list.size() > cap_) grow(list.size());
        size_ = 0;
        for (const T& v : list) heap_[size_++] = v;
        return *this;
    }

    T* data() noexcept { return heap_; }
    const T* data() const noexcept { return heap_; }
    size_t size() const noexcept { return size_; }
    size_t capacity() const noexcept { return cap_; }
    bool empty() const noexcept { return size_ == 0; }

    T& operator[](size_t i) noexcept { return heap_[i]; }
    const T& operator[](size_t i) const noexcept { return heap_[i]; }
    T& front() noexcept { return heap_[0]; }
    const T& front() const noexcept { return heap_[0]; }
    T& back() noexcept { return heap_[size_ - 1]; }
    const T& back() const noexcept { return heap_[size_ - 1]; }

    T* begin() noexcept { return heap_; }
    T* end() noexcept { return heap_ + size_; }
    const T* begin() const noexcept { return heap_; }
    const T* end() const noexcept { return heap_ + size_; }
    const T* cbegin() const noexcept { return heap_; }
    const T* cend() const noexcept { return heap_ + size_; }

    void clear() noexcept { size_ = 0; }
    void pop_back() noexcept { --size_; }

    void reserve(size_t n) {
        if (n > cap_) grow(n);
    }

    void push_back(const T& v) {
        const T copy = v;
        if (size_ == cap_) grow(cap_ ? static_cast<size_t>(cap_) * 2 : size_t{4});
        heap_[size_++] = copy;
    }

    template <typename... Args>
    T& emplace_back(Args&&... args) {
        T val(std::forward<Args>(args)...);
        if (size_ == cap_) grow(cap_ ? static_cast<size_t>(cap_) * 2 : size_t{4});
        T& slot = heap_[size_++];
        slot = val;
        return slot;
    }

    void resize(size_t n, const T& fill = T{}) {
        const T copy = fill;
        if (n > cap_) grow(std::max(n, cap_ ? static_cast<size_t>(cap_) * 2 : size_t{4}));
        if (n > size_) {
            for (size_t i = size_; i < n; ++i) heap_[i] = copy;
        }
        size_ = static_cast<uint32_t>(n);
    }

    void assign(size_t n, const T& val) {
        const T copy = val;
        if (n > cap_) grow(n);
        for (size_t i = 0; i < n; ++i) heap_[i] = copy;
        size_ = static_cast<uint32_t>(n);
    }

private:
    void release_heap() noexcept {
        if (heap_) {
            ScratchPool::local().deallocate(heap_, static_cast<size_t>(cap_) * sizeof(T), alignof(T));
            heap_ = nullptr;
        }
    }

    void grow(size_t new_cap) {
        T* next = static_cast<T*>(ScratchPool::local().allocate(new_cap * sizeof(T), alignof(T)));
        if (size_ > 0) std::memcpy(next, heap_, static_cast<size_t>(size_) * sizeof(T));
        release_heap();
        heap_ = next;
        cap_ = static_cast<uint32_t>(new_cap);
    }

    void copy_from(const SmallScratchVector& o) {
        if (o.size_ > cap_) grow(o.size_);
        if (o.size_ > 0) std::memcpy(heap_, o.heap_, static_cast<size_t>(o.size_) * sizeof(T));
        size_ = o.size_;
    }

    T* heap_ = nullptr;
    uint32_t size_ = 0;
    uint32_t cap_ = 0;
};

} // namespace brass
