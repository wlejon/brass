#include <brass/runtime/coroutine.hpp>
#include <brass/gc/runtime_gc.hpp>
#include <brass/gc/heap.hpp>
#include <brass/gc/fiber.hpp>
#include <brass/gc/native_frames.hpp>
#include <brass/embedding/nanbox.hpp>
#include <brass/interpreter/interpreter.hpp>
#include <brass/runtime/exception.hpp>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_set>

#if defined(_MSC_VER)
#define BRASS_CORO_NOINLINE __declspec(noinline)
#define BRASS_CORO_EXPORT
#else
#define BRASS_CORO_NOINLINE __attribute__((noinline))
#define BRASS_CORO_EXPORT __attribute__((visibility("default")))
#endif

namespace brass::runtime {

namespace {

static MicrotaskQueue g_microtask_queue;

} // namespace

// The set of live registries, and every CoroFrameCell's state and owner
// (leaked: heaps may die during static destruction). Recursive: a visitor
// may register frames.
BRASS_CORO_EXPORT std::recursive_mutex& registries_mutex() {
    static auto* m = new std::recursive_mutex();
    return *m;
}
BRASS_CORO_EXPORT std::vector<CoroFrameRegistry*>& live_registries() {
    static auto* v = new std::vector<CoroFrameRegistry*>();
    return *v;
}

// One registered frame. `addr` is the root slot a collection of the owning
// heap updates (under the registry's lock); `state` and `owner` are guarded
// by registries_mutex(). Holders outside the heap (CoroFrameRef) keep the
// cell alive after it leaves its registry.
struct CoroFrameCell {
    enum class State : uint8_t { Live, Finished, HeapGone };
    uintptr_t addr = 0;
    CoroFrameRegistry* owner = nullptr;
    State state = State::Live;
};

struct FrameEntry {
    uintptr_t addr = 0;
    std::shared_ptr<CoroFrameCell> cell;
    uintptr_t& addr_slot() noexcept { return cell ? cell->addr : addr; }
    uintptr_t current_addr() const noexcept { return cell ? cell->addr : addr; }
};

std::atomic<size_t> g_active_coro_frames{0};

// One heap's frames. Cells do not move, so a collection may update an entry
// through the slot it was handed while other heaps' registries change.
class CoroFrameRegistry {
public:
    explicit CoroFrameRegistry(CoroFrameHolds h) : holds(std::move(h)) {
        std::lock_guard<std::recursive_mutex> lock(registries_mutex());
        live_registries().push_back(this);
    }
    ~CoroFrameRegistry() {
        std::lock_guard<std::recursive_mutex> lock(registries_mutex());
        auto& all = live_registries();
        all.erase(std::remove(all.begin(), all.end(), this), all.end());
        // The heap's memory goes with it: a frame still registered here is
        // unfinished, and every reference to it is now stale.
        std::lock_guard<std::recursive_mutex> own(mutex);
        if (!frames.empty()) {
            g_active_coro_frames.fetch_sub(frames.size(), std::memory_order_acq_rel);
        }
        for (auto& entry : frames) {
            if (entry.cell) {
                entry.cell->state = CoroFrameCell::State::HeapGone;
                entry.cell->owner = nullptr;
            }
        }
        frames.clear();
    }
    CoroFrameRegistry(const CoroFrameRegistry&) = delete;
    CoroFrameRegistry& operator=(const CoroFrameRegistry&) = delete;

    // Guards `frames` and every entry's address. Held by the heap's collection
    // for as long as it updates root slots (CoroRootsLock).
    std::recursive_mutex mutex;
    std::vector<FrameEntry> frames;
    // Whether the heap holds a frame at an address (coroutine.hpp). Guarded
    // by `mutex`.
    CoroFrameHolds holds;
};

std::shared_ptr<CoroFrameRegistry> make_coro_frame_registry(CoroFrameHolds holds) {
    if (!holds) throw std::logic_error("make_coro_frame_registry: a heap's registry needs its holds predicate");
    return std::make_shared<CoroFrameRegistry>(std::move(holds));
}

CoroRootsLock::CoroRootsLock(CoroFrameRegistry& registry) : registry_(&registry) {
    registry_->mutex.lock();
}

CoroRootsLock::~CoroRootsLock() {
    registry_->mutex.unlock();
}

// Every frame allocated outside any heap: they are never freed, so an
// address here stays a frame. Guarded by unmanaged_frames()' lock.
BRASS_CORO_EXPORT std::unordered_set<uintptr_t>& unmanaged_frame_addrs() {
    static auto* s = new std::unordered_set<uintptr_t>();
    return *s;
}
BRASS_CORO_EXPORT CoroFrameRegistry& unmanaged_frames() {
    static auto* r = new CoroFrameRegistry([](uintptr_t addr) {
        return unmanaged_frame_addrs().count(addr) != 0;
    });
    return *r;
}

namespace {

// The frame `handle` names, once some live heap is known to hold it (its
// registry's `holds`); otherwise a hard error, before any access through it.
BrassCoroFrame* checked_coro_frame(uintptr_t handle, const char* what) {
    if (gc::Heap* heap = gc::Heap::current();
        heap && heap->is_valid_object(handle) && heap->type_tag_of(handle) == TYPE_TAG_CORO_FRAME) {
        return reinterpret_cast<BrassCoroFrame*>(handle);
    }
    std::lock_guard<std::recursive_mutex> lock(registries_mutex());
    for (CoroFrameRegistry* r : live_registries()) {
        std::lock_guard<std::recursive_mutex> own(r->mutex);
        if (r->holds(handle)) return reinterpret_cast<BrassCoroFrame*>(handle);
    }
    // A registered frame is unfinished and live wherever it is.
    for (CoroFrameRegistry* r : live_registries()) {
        std::lock_guard<std::recursive_mutex> own(r->mutex);
        for (const auto& entry : r->frames) {
            if (entry.current_addr() == handle) return reinterpret_cast<BrassCoroFrame*>(handle);
        }
    }
    char msg[256];
    std::snprintf(msg, sizeof msg,
                  "%s: coroutine handle %p names no frame a live heap holds (a stale handle: its heap "
                  "was torn down, a collection moved the frame, or it is not a coroutine frame)",
                  what, reinterpret_cast<void*>(handle));
    throw std::logic_error(msg);
}

// The registry of the heap allocate_coro_frame allocates from on this thread
// (the same order of choice).
CoroFrameRegistry& current_coro_registry() {
    if (gc::Heap* heap = gc::Heap::current()) return heap->coro_frames();
    return unmanaged_frames();
}

// Whether `r` currently holds `frame` (no cell allocation). Caller holds registries_mutex().
bool has_in(CoroFrameRegistry& r, uintptr_t frame) {
    std::lock_guard<std::recursive_mutex> own(r.mutex);
    for (size_t i = r.frames.size(); i-- > 0;) {
        if (r.frames[i].current_addr() == frame) return true;
    }
    return false;
}

// The cell of `frame` in `r` (allocated lazily), or null. Caller holds registries_mutex().
std::shared_ptr<CoroFrameCell> find_or_create_cell(CoroFrameRegistry& r, uintptr_t frame) {
    std::lock_guard<std::recursive_mutex> own(r.mutex);
    for (size_t i = r.frames.size(); i-- > 0;) {
        FrameEntry& entry = r.frames[i];
        if (entry.current_addr() != frame) continue;
        if (!entry.cell) {
            auto cell = std::make_shared<CoroFrameCell>();
            cell->addr = entry.addr;
            cell->owner = &r;
            cell->state = CoroFrameCell::State::Live;
            entry.cell = std::move(cell);
        }
        return entry.cell;
    }
    return nullptr;
}

// Caller holds registries_mutex().
bool erase_from(CoroFrameRegistry& r, uintptr_t frame) {
    std::lock_guard<std::recursive_mutex> own(r.mutex);
    for (size_t i = r.frames.size(); i-- > 0;) {
        FrameEntry& entry = r.frames[i];
        if (entry.current_addr() != frame) continue;
        if (entry.cell) {
            entry.cell->state = CoroFrameCell::State::Finished;
            entry.cell->owner = nullptr;
        }
        if (i + 1 != r.frames.size()) r.frames[i] = std::move(r.frames.back());
        r.frames.pop_back();
        g_active_coro_frames.fetch_sub(1, std::memory_order_acq_rel);
        return true;
    }
    return false;
}

// The cell of a registered frame, the thread's own heap first. Caller holds
// registries_mutex().
std::shared_ptr<CoroFrameCell> find_registered(CoroFrameRegistry& mine, uintptr_t frame) {
    if (auto cell = find_or_create_cell(mine, frame)) return cell;
    for (CoroFrameRegistry* r : live_registries()) {
        if (r == &mine) continue;
        if (auto cell = find_or_create_cell(*r, frame)) return cell;
    }
    return nullptr;
}

// Owning registry of a registered frame, or null. Caller holds registries_mutex().
CoroFrameRegistry* find_owner_registry(CoroFrameRegistry& mine, uintptr_t frame) {
    if (has_in(mine, frame)) return &mine;
    for (CoroFrameRegistry* r : live_registries()) {
        if (r != &mine && has_in(*r, frame)) return r;
    }
    return nullptr;
}

} // namespace

MicrotaskQueue& get_global_microtask_queue() {
    return g_microtask_queue;
}

void MicrotaskQueue::enqueue(Task task) {
    tasks_.push_back(std::move(task));
}

CoroFrameRef coro_frame_ref(BrassCoroFrame* frame) {
    if (!frame) return nullptr;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(frame);
    CoroFrameRegistry& mine = current_coro_registry(); // may create it: before the lock
    std::lock_guard<std::recursive_mutex> lock(registries_mutex());
    if (auto cell = find_registered(mine, addr)) return cell;
    // Every unregistered frame is finished (it finished, threw, or was
    // destroyed); anything else is not a coroutine frame.
    if (checked_coro_frame(addr, "coroutine frame reference")->is_done == 0) {
        throw std::logic_error("coroutine frame reference: not a registered coroutine frame");
    }
    auto done = std::make_shared<CoroFrameCell>();
    done->addr = addr;
    done->state = CoroFrameCell::State::Finished;
    return done;
}

BrassCoroFrame* resolve_coro_frame_ref(const CoroFrameRef& ref) {
    if (!ref) return nullptr;
    std::lock_guard<std::recursive_mutex> lock(registries_mutex());
    switch (ref->state) {
        case CoroFrameCell::State::Finished:
            return nullptr;
        case CoroFrameCell::State::HeapGone:
            throw std::logic_error("coroutine frame reference: the frame's heap was torn down while it "
                                   "was unfinished (a stale coroutine handle)");
        case CoroFrameCell::State::Live:
            break;
    }
    std::lock_guard<std::recursive_mutex> own(ref->owner->mutex);
    auto* frame = reinterpret_cast<BrassCoroFrame*>(ref->addr);
    return frame->is_done ? nullptr : frame;
}

void MicrotaskQueue::enqueue_coro(BrassCoroFrame* frame, uint64_t input_val) {
    if (!frame) return;
    enqueue_coro(coro_frame_ref(frame), input_val);
}

void MicrotaskQueue::enqueue_coro(CoroFrameRef frame, uint64_t input_val) {
    if (!frame) return;
    tasks_.push_back([frame = std::move(frame), input_val]() {
        // The frame's address now: a collection may have moved it.
        if (BrassCoroFrame* live = resolve_coro_frame_ref(frame)) {
            brass_coro_resume(reinterpret_cast<uintptr_t>(live), input_val);
        }
    });
}

void MicrotaskQueue::run_all() {
    size_t idx = 0;
    while (idx < tasks_.size()) {
        auto task = std::move(tasks_[idx++]);
        if (task) {
            task();
        }
    }
    tasks_.clear();
}

void Promise::fulfill(uint64_t val) {
    if (state_ != PromiseState::Pending) return;
    state_ = PromiseState::Fulfilled;
    value_ = val;

    for (auto& cb : callbacks_) {
        if (cb) cb(val);
    }
    callbacks_.clear();

    // Each waiter is resolved when the queue runs it (a finished one is
    // skipped there, one whose heap died is a hard error there).
    auto waiters = std::move(awaiting_frames_);
    awaiting_frames_.clear();
    for (auto& frame : waiters) {
        get_global_microtask_queue().enqueue_coro(std::move(frame), val);
    }
}

void Promise::reject(uint64_t reason) {
    if (state_ != PromiseState::Pending) return;
    state_ = PromiseState::Rejected;
    value_ = reason;
}

void Promise::then(std::function<void(uint64_t)> on_fulfilled) {
    if (state_ == PromiseState::Fulfilled) {
        on_fulfilled(value_);
    } else if (state_ == PromiseState::Pending) {
        callbacks_.push_back(std::move(on_fulfilled));
    }
}

void Promise::await_in(BrassCoroFrame* frame) {
    if (!frame) return;
    if (state_ == PromiseState::Fulfilled) {
        get_global_microtask_queue().enqueue_coro(frame, value_);
    } else if (state_ == PromiseState::Pending) {
        awaiting_frames_.push_back(coro_frame_ref(frame));
    }
}

void register_active_coro_frame(BrassCoroFrame* frame) {
    if (!frame) return;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(frame);
    CoroFrameRegistry& r = current_coro_registry(); // may create it: before the lock
    std::lock_guard<std::recursive_mutex> lock(registries_mutex());
    std::lock_guard<std::recursive_mutex> own(r.mutex);
    r.frames.push_back(FrameEntry{addr, nullptr});
    g_active_coro_frames.fetch_add(1, std::memory_order_release);
}

void unregister_active_coro_frame(BrassCoroFrame* frame) {
    if (!frame || g_active_coro_frames.load(std::memory_order_acquire) == 0) return;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(frame);
    // The thread's own heap first. Another heap's entries are read under
    // that registry's lock, which its collection holds while it updates them.
    CoroFrameRegistry& mine = current_coro_registry(); // may create it: before the lock
    std::lock_guard<std::recursive_mutex> lock(registries_mutex());
    if (erase_from(mine, addr)) return;
    for (CoroFrameRegistry* r : live_registries()) {
        if (r != &mine && erase_from(*r, addr)) return;
    }
}

bool is_active_coro_frame(uintptr_t frame) {
    if (!frame || g_active_coro_frames.load(std::memory_order_acquire) == 0) return false;
    std::lock_guard<std::recursive_mutex> lock(registries_mutex());
    for (CoroFrameRegistry* r : live_registries()) {
        if (has_in(*r, frame)) return true;
    }
    return false;
}

void visit_active_coro_frames(const std::function<void(uintptr_t*)>& visitor) {
    std::lock_guard<std::recursive_mutex> lock(registries_mutex());
    for (CoroFrameRegistry* r : live_registries()) {
        std::lock_guard<std::recursive_mutex> own(r->mutex);
        for (auto& entry : r->frames) {
            uintptr_t& slot = entry.addr_slot();
            auto* frame = reinterpret_cast<BrassCoroFrame*>(slot);
            if (frame && !frame->is_done) {
                visitor(&slot);
            }
        }
    }
}

void append_active_coro_roots(CoroFrameRegistry& registry, std::vector<uintptr_t*>& roots) {
    std::lock_guard<std::recursive_mutex> own(registry.mutex);
    for (auto& entry : registry.frames) {
        uintptr_t& slot = entry.addr_slot();
        auto* frame = reinterpret_cast<BrassCoroFrame*>(slot);
        if (frame && !frame->is_done) {
            roots.push_back(&slot);
        }
    }
}

void finish_thrown_coro_frame(BrassCoroFrame* frame) noexcept {
    if (!frame) return;
    frame->is_done = 1;
    frame->state_id = ~0U;
    frame->yielded_val = 0;
    unregister_active_coro_frame(frame);
}

namespace {

// The coroutine frame, from the thread's heap. A collection this allocation
// triggers must update the gcref slots of the generated frames from
// (caller_fp, caller_ip) upward, as brass_gc_alloc's does: the caller holds
// gcrefs across brass_coro_create. Both 0 (an interpreter, whose roots reach
// the heap through its scope and provider) has no generated frame to report;
// the heap's other roots (interpreter scopes and providers, native frames
// under re-entered Tier-0 code, suspended coroutines) are gathered as always.
// A caller frame that no stack maps describe cannot have its gcrefs found:
// a collection there is fatal, as it is for brass_gc_alloc.
[[noreturn]] void coro_fatal_no_maps() {
    std::fprintf(stderr, "brass: fatal: brass_coro_create needs a collection but no stack maps are "
                         "active and the calling code has none registered, so live gcrefs in native "
                         "frames cannot be found; call brass_set_active_stack_maps with the running "
                         "code's maps\n");
    std::fflush(stderr);
    std::abort();
}

} // namespace

// The frame object, from the thread's heap (or outside any heap). A frame
// allocated straight into the old generation is remembered: its creator
// stores the arguments (young references among them) with no barrier, and
// no collection can come between.
uintptr_t allocate_coro_frame_object(size_t total_size, gc::LayoutId layout, uintptr_t caller_fp,
                                     uintptr_t caller_ip) {
    if (gc::Heap* heap = gc::Heap::current()) {
        // The frame is an object of the heap; its slots are traced through
        // its layout like any other, and while suspended it is also a root
        // through the heap's frame registry.
        const bool has_caller = caller_fp != 0 && caller_ip != 0;
        if (has_caller && !brass::brass_stack_maps_for_caller(caller_ip)) {
            const size_t total = gc::payload_bytes_for(total_size) + gc::kHeaderBytes;
            const auto* buffer = heap->allocation_buffer();
            if (total > static_cast<size_t>(buffer->end - buffer->top)) coro_fatal_no_maps();
        }
        // Generated code, interpreters and resumers hold a frame by its raw
        // address. A heap that does not take raw addresses for references
        // could not update those when the frame moved, so there the frame
        // is allocated old, where nothing moves.
        const uint32_t flags = heap->raw_addresses_are_references() ? 0u : gc::kAllocOld;
        const uintptr_t frame = heap->allocate_at(total_size, layout, flags, 0, has_caller ? caller_fp : 0,
                                                  has_caller ? caller_ip : 0);
        if (frame) heap->remember(frame);
        return frame;
    }
    const uintptr_t frame = reinterpret_cast<uintptr_t>(std::calloc(1, total_size));
    if (frame) {
        CoroFrameRegistry& r = unmanaged_frames();
        std::lock_guard<std::recursive_mutex> own(r.mutex);
        unmanaged_frame_addrs().insert(frame);
    }
    return frame;
}

void coro_resume_value_barrier(uintptr_t frame, uint64_t value) noexcept {
    if (gc::Heap* heap = gc::Heap::current()) {
        if (heap->contains(frame)) heap->write_barrier(frame, value);
    }
}

void init_coro_frame(BrassCoroFrame* frame, void* fn_ptr, uint32_t slot_count, uint32_t flags) {
    frame->state_id = 0;
    frame->is_done = 0;
    frame->fn_ptr = fn_ptr;
    frame->yielded_val = 0;
    frame->resume_arg = 0;
    frame->slot_count = slot_count;
    frame->flags = flags;
    frame->resume_mode = 0;
    frame->reserved = 0;
    frame->awaiter = 0;
    register_active_coro_frame(frame);
}

uintptr_t create_coro_frame_at(const CoroBody& body, uint32_t min_slots, uintptr_t caller_fp, uintptr_t caller_ip);

} // namespace brass::runtime

extern "C" {

using namespace brass;
using namespace brass::runtime;

uintptr_t brass_coro_create_at(void* fn_ptr, uint32_t slot_count, uint64_t pointer_mask,
                               uintptr_t caller_fp, uintptr_t caller_ip) {
    if (slot_count == 0) slot_count = 1;
    const size_t total_size = CORO_FRAME_HEADER_SIZE + static_cast<size_t>(slot_count) * sizeof(uint64_t);

    // A Mask layout: the awaiter word, then slot i at word (i + header
    // words); bit 63 of the object mask covers every word from 63 on.
    constexpr unsigned header_words = CORO_FRAME_HEADER_SIZE / sizeof(uint64_t);
    constexpr unsigned precise_slots = 63 - header_words;
    uint64_t frame_mask = (uint64_t{1} << (CORO_OFFSET_AWAITER / 8)) |
                          ((pointer_mask & ((uint64_t{1} << precise_slots) - 1)) << header_words);
    if (pointer_mask >> precise_slots) frame_mask |= (uint64_t{1} << 63);

    auto* frame = reinterpret_cast<BrassCoroFrame*>(allocate_coro_frame_object(
        total_size, gc::mask_layout(frame_mask, TYPE_TAG_CORO_FRAME), caller_fp, caller_ip));
    if (!frame) return 0;
    init_coro_frame(frame, fn_ptr, slot_count, 0);
    return reinterpret_cast<uintptr_t>(frame);
}

uintptr_t brass_coro_create_body_at(const void* body, uintptr_t caller_fp, uintptr_t caller_ip) {
    if (!body) return 0;
    return create_coro_frame_at(*static_cast<const CoroBody*>(body), 0, caller_fp, caller_ip);
}

// Generated code calls brass_coro_create / brass_coro_create_body with no
// frame argument, so they take their caller's frame as brass_gc_alloc does.
// MSVC: the stubs in gc_msvc_x64.asm / gc_msvc_arm64.asm, which call the
// _at functions.
#if !defined(_MSC_VER)
uintptr_t brass_default_coro_create(void* fn_ptr, uint32_t slot_count, uint64_t pointer_mask) {
    void* frame = __builtin_frame_address(0);
    uintptr_t caller_fp = frame ? *reinterpret_cast<uintptr_t*>(frame) : 0;
    uintptr_t caller_ip = reinterpret_cast<uintptr_t>(__builtin_return_address(0));
    return brass_coro_create_at(fn_ptr, slot_count, pointer_mask, caller_fp, caller_ip);
}

uintptr_t brass_coro_create_body(const void* body) {
    void* frame = __builtin_frame_address(0);
    uintptr_t caller_fp = frame ? *reinterpret_cast<uintptr_t*>(frame) : 0;
    uintptr_t caller_ip = reinterpret_cast<uintptr_t>(__builtin_return_address(0));
    return brass_coro_create_body_at(body, caller_fp, caller_ip);
}
#endif

namespace {

// The body of both resume entries; `caller_*` name the frame that called the
// entry (brass_capture_caller_frame, taken there). Every scope it opens lives
// in this frame, so an exception leaving it has already destroyed them.
uint64_t coro_resume_impl(uintptr_t coro_frame, uint64_t input_val, uint32_t mode, bool have_caller,
                          uintptr_t caller_rbp, uintptr_t caller_ip) {
    if (!coro_frame) return 0;
    BrassCoroFrame* frame = checked_coro_frame(coro_frame, "brass_coro_resume");

    if (frame->is_done != 0) {
        unregister_active_coro_frame(frame);
        return frame->yielded_val;
    }

    frame->resume_arg = input_val;
    frame->resume_mode = mode;
    coro_resume_value_barrier(coro_frame, input_val);

    if (frame->fn_ptr == nullptr) {
        // Not a jump into non-code: nothing can run this frame. (A
        // FastInterpreter's unlowered coroutine keeps its state in that
        // interpreter; only it resumes the handle.)
        std::fprintf(stderr, "brass: fatal: brass_coro_resume of coroutine frame %p, which has no body "
                             "(a FastInterpreter coroutine of a body not lowered by CoroTransformPass "
                             "is resumed only by that interpreter)\n",
                     static_cast<void*>(frame));
        std::fflush(stderr);
        std::abort();
    }

    // The body (generated code, or a MIR body run in Tier 0) may collect.
    // The generated frames that called this function hold gcrefs across the
    // call: record them (native_frames.hpp), since a walk from the body
    // cannot rely on following frame pointers through this C++ frame
    // everywhere. The frame itself may move; `coro_frame` is a root so the
    // writes below reach the live copy. (A C++ caller has no generated frame
    // to record; its captured frame reports nothing.)
    NativeFramesScope native_frames(have_caller ? caller_rbp : 0, have_caller ? caller_ip : 0);
    ThreadRootsScope frame_root([](void* ctx, std::vector<uintptr_t*>& roots) {
        roots.push_back(static_cast<uintptr_t*>(ctx));
    }, &coro_frame);
    RunningCoroScope running(&coro_frame);
    uint64_t result;
    try {
        if (coro_body(frame) != nullptr) {
            result = resume_coro_body(coro_frame);
        } else {
            // A native body is generated code entered from this C++ frame: a
            // throw in it searches for pads no further than here and leaves as
            // a C++ exception, which unwinds the scopes above (an SEH exception
            // raised past this frame would skip their destructors, /EHs).
            GeneratedCodeEntryScope entry;
            using CoroFn = uint64_t (*)(BrassCoroFrame*);
            result = reinterpret_cast<CoroFn>(frame->fn_ptr)(frame);
        }
    } catch (...) {
        // `coro_frame` is still a root here: it names the live copy.
        finish_thrown_coro_frame(reinterpret_cast<BrassCoroFrame*>(coro_frame));
        throw;
    }
    frame = reinterpret_cast<BrassCoroFrame*>(coro_frame);
    frame->yielded_val = result;
    if (frame->is_done != 0) {
        unregister_active_coro_frame(frame);
    }
    return result;
}

} // namespace

// The C++ entry (hosts, interpreters, the microtask queue): an exception the
// body throws reaches the caller as a C++ exception.
BRASS_CORO_NOINLINE uint64_t brass_coro_resume(uintptr_t coro_frame, uint64_t input_val) {
#if !defined(_MSC_VER) && (defined(__x86_64__) || defined(__aarch64__))
    const auto* fp = static_cast<const uintptr_t*>(__builtin_frame_address(0));
    const uintptr_t caller_rbp = fp ? fp[0] : 0;
    uintptr_t caller_ip = reinterpret_cast<uintptr_t>(__builtin_return_address(0));
#if defined(__aarch64__)
    caller_ip &= (uintptr_t{1} << 48) - 1;
#endif
    const bool have_caller = caller_rbp != 0 && caller_ip != 0;
#else
    uintptr_t caller_rbp = 0, caller_ip = 0;
    const bool have_caller = brass_capture_caller_frame(caller_rbp, caller_ip);
#endif
    return coro_resume_impl(coro_frame, input_val, 0, have_caller, caller_rbp, caller_ip);
}

BRASS_CORO_NOINLINE uint64_t brass_coro_resume_with(uintptr_t coro_frame, uint64_t input_val, uint32_t mode) {
#if !defined(_MSC_VER) && (defined(__x86_64__) || defined(__aarch64__))
    const auto* fp = static_cast<const uintptr_t*>(__builtin_frame_address(0));
    const uintptr_t caller_rbp = fp ? fp[0] : 0;
    uintptr_t caller_ip = reinterpret_cast<uintptr_t>(__builtin_return_address(0));
#if defined(__aarch64__)
    caller_ip &= (uintptr_t{1} << 48) - 1;
#endif
    const bool have_caller = caller_rbp != 0 && caller_ip != 0;
#else
    uintptr_t caller_rbp = 0, caller_ip = 0;
    const bool have_caller = brass_capture_caller_frame(caller_rbp, caller_ip);
#endif
    return coro_resume_impl(coro_frame, input_val, mode, have_caller, caller_rbp, caller_ip);
}

// The entry generated code calls (the JIT's "brass_coro_resume"). Its caller's
// landing pads see only native throws (the personality ignores C++
// exceptions), so an exception the body throws is caught here, once
// coro_resume_impl's scopes are gone, and raised again natively from this
// frame, which holds nothing to unwind.
BRASS_CORO_NOINLINE uint64_t brass_coro_resume_from_generated(uintptr_t coro_frame, uint64_t input_val,
                                                              uint32_t mode) {
#if !defined(_MSC_VER) && (defined(__x86_64__) || defined(__aarch64__))
    const auto* fp = static_cast<const uintptr_t*>(__builtin_frame_address(0));
    const uintptr_t caller_rbp = fp ? fp[0] : 0;
    uintptr_t caller_ip = reinterpret_cast<uintptr_t>(__builtin_return_address(0));
#if defined(__aarch64__)
    caller_ip &= (uintptr_t{1} << 48) - 1;
#endif
    const bool have_caller = caller_rbp != 0 && caller_ip != 0;
#else
    uintptr_t caller_rbp = 0, caller_ip = 0;
    const bool have_caller = brass_capture_caller_frame(caller_rbp, caller_ip);
#endif
    HostValue pending{};
    try {
        return coro_resume_impl(coro_frame, input_val, mode, have_caller, caller_rbp, caller_ip);
    } catch (const BrassException& ex) {
        pending = ex.value();
    } catch (const InterpreterThrownException& ex) {
        pending = HostValue::from_raw(ex.value().raw_bits());
    }
    brass_default_throw(pending);
}

uint32_t brass_coro_is_done(uintptr_t coro_frame) {
    if (!coro_frame) return 1;
    return checked_coro_frame(coro_frame, "brass_coro_is_done")->is_done;
}

void brass_coro_destroy(uintptr_t coro_frame) {
    if (!coro_frame) return;
    if (g_active_coro_frames.load(std::memory_order_acquire) == 0) {
        (void)checked_coro_frame(coro_frame, "brass_coro_destroy");
        return;
    }
    // Only a registered frame is written. Every frame leaves its registry
    // finished (is_done set), so an unregistered handle a live heap holds is
    // already done; one no live heap holds is stale (a hard error).
    CoroFrameRegistry& mine = current_coro_registry(); // may create it: before the lock
    std::lock_guard<std::recursive_mutex> lock(registries_mutex());
    CoroFrameRegistry* owner = find_owner_registry(mine, coro_frame);
    if (!owner) {
        (void)checked_coro_frame(coro_frame, "brass_coro_destroy");
        return;
    }
    std::lock_guard<std::recursive_mutex> own(owner->mutex);
    reinterpret_cast<BrassCoroFrame*>(coro_frame)->is_done = 1;
    erase_from(*owner, coro_frame);
}

void brass_coro_set_awaiter(uintptr_t coro_frame, uintptr_t awaiter) {
    if (!coro_frame) return;
    BrassCoroFrame* frame = checked_coro_frame(coro_frame, "brass_coro_set_awaiter");
    if (awaiter) (void)checked_coro_frame(awaiter, "brass_coro_set_awaiter (awaiter)");
    // Kept under the heap's raw-address tag, so the frame's layout traces it
    // on a heap whose reference tags leave raw addresses out.
    uint64_t word = awaiter;
    gc::Heap* heap = gc::Heap::current();
    if (awaiter && heap && heap->contains(awaiter)) word |= heap->raw_address_tag();
    frame->awaiter = word;
    if (heap && heap->contains(coro_frame)) heap->write_barrier(coro_frame, word);
}

uintptr_t brass_coro_awaiter(uintptr_t coro_frame) {
    if (!coro_frame) return 0;
    return static_cast<uintptr_t>(checked_coro_frame(coro_frame, "brass_coro_awaiter")->awaiter &
                                  gc::kAddressMask);
}

void brass_coro_unroot(uintptr_t coro_frame) {
    if (!coro_frame) return;
    BrassCoroFrame* frame = checked_coro_frame(coro_frame, "brass_coro_unroot");
    unregister_active_coro_frame(frame);
}

} // extern "C"

namespace brass::runtime {

namespace {
// The root slots of the frames being resumed on this thread, innermost
// last (each is a root its resumer registered, so it names the live copy).
thread_local std::vector<uintptr_t*> t_running_frames;
// Per stack (gc::StackLocal): a body resumed on a fiber is that stack's
// current frame, not the one a suspended stack was resuming. The slot keeps
// one vector per stack, swapped with the thread's.
[[maybe_unused]] const int k_running_frames_local = gc::register_stack_local(gc::StackLocal{
    [](void** slot) {
        auto* box = static_cast<std::vector<uintptr_t*>*>(*slot);
        if (!box) {
            if (t_running_frames.empty()) return;
            box = new std::vector<uintptr_t*>();
            *slot = box;
        }
        box->swap(t_running_frames);
    },
    [](void** slot, bool) {
        auto* box = static_cast<std::vector<uintptr_t*>*>(*slot);
        if (box) box->swap(t_running_frames);
        else t_running_frames.clear();
    },
    [](void* value) { delete static_cast<std::vector<uintptr_t*>*>(value); }});
} // namespace

RunningCoroScope::RunningCoroScope(uintptr_t* frame_root) {
    t_running_frames.push_back(frame_root);
}

RunningCoroScope::~RunningCoroScope() {
    t_running_frames.pop_back();
}

uintptr_t current_coro_frame() noexcept {
    return t_running_frames.empty() ? 0 : *t_running_frames.back();
}

std::vector<CoroStackEntry> coro_async_stack(uintptr_t frame) {
    std::vector<CoroStackEntry> out;
    std::unordered_set<uintptr_t> seen;
    while (frame && seen.insert(frame).second) {
        const auto* f = reinterpret_cast<const BrassCoroFrame*>(frame);
        const CoroBody* body = coro_body(f);
        out.push_back({frame, body ? std::string_view(body->name) : std::string_view(), f->state_id});
        frame = static_cast<uintptr_t>(f->awaiter & gc::kAddressMask);
    }
    return out;
}

std::vector<CoroStackEntry> current_async_stack() {
    return coro_async_stack(current_coro_frame());
}

} // namespace brass::runtime
