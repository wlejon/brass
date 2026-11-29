#pragma once

#include <brass/gc/heap.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>

namespace brass::gc {

enum class HeapRootKind : uint8_t {
    Permanent = 0,
    RootSource = 1,
    Stack = 2,
};

/// Read-only full-graph walk over every live object, outgoing strong reference, and GC root.
/// Callbacks must NOT allocate on `heap` or trigger a collection.
void walk_heap_graph(
    Heap& heap,
    const std::function<void(uintptr_t object, size_t bytes, bool isYoung)>& on_object,
    const std::function<void(uintptr_t src, uintptr_t dst)>& on_edge,
    const std::function<void(uintptr_t target, HeapRootKind kind)>& on_root);

} // namespace brass::gc
