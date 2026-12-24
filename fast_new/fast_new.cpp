// operator new and delete from blocks each thread keeps for itself.
//
// The Windows heap takes a lock and some 100 ns for each block made and freed,
// a third of the time a compile takes. Here a block of up to 8 KiB comes off a
// free list only its thread touches: a handful of instructions.
//
// Memory is one reserved range cut into 64 KiB pages, each of blocks of one
// size. What is kept about a page is in a table beside the range (at the start
// of the page itself, every page's would compete for the same few lines of the
// cache), and names the thread's heap the page belongs to. A block freed by its own thread goes back on
// the page's list. One freed by another thread is pushed on the page's
// `remote` list, and the first such push also puts the page on its heap's list
// of pages to look at; only the owner takes either list, whole. A heap outlives
// its thread and is the next new thread's.
//
// Larger blocks are malloc's, and a pointer outside the range is given to
// free: one that another module's operator new made may be deleted here.
// Over-aligned new is not replaced.
//
// Compiled into each program and shared library that names brass::fast_new.
// They hand each other blocks to delete, so a process has one of these: the
// first module to ask publishes its functions under a name of the process's,
// and the others call those. A module without this may delete no block made
// here; one that is given such blocks (it links a library whose C++ interface
// returns a std::string, say) names the target too. Windows only: elsewhere operator new is one for the whole process, and the
// system's has a cache per thread.

#if defined(_WIN32) && defined(_WIN64) && !defined(_DEBUG) && !defined(__SANITIZE_ADDRESS__)

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <intrin.h>
#include <new>

#pragma warning(disable : 4324)  // the padding asked for

namespace {

constexpr size_t kPage = 64 * 1024;
constexpr size_t kRange = size_t{1} << 40;      // address space, not memory
constexpr size_t kBatch = 16;                   // pages committed at a time
constexpr size_t kLargest = 8 * 1024;
constexpr size_t kKeptPages = 2048;             // free pages kept committed: 128 MB
constexpr uint32_t kClasses = 8 + 4 * 6 + 1;    // see classOf

struct Block {
    Block* next;
};

struct Heap;

struct alignas(128) Page {
    Block* free;                    // the owner's
    char* fresh;                    // blocks never handed out begin here
    char* end;
    uint32_t used;                  // handed out and not back on `free`
    uint32_t size;
    uint32_t cls;
    bool listed;                    // on its heap's list of pages with room
    Heap* heap;
    Page* next;
    Page* prev;
    std::atomic<Block*> remote;     // freed by other threads
    Page* nextRemote;               // on Heap::remotes
};
static_assert(sizeof(Page) == 128);

struct Heap {
    Page* room[kClasses];           // pages with a block to give, the one in use first
    std::atomic<Page*> remotes;     // pages with something on `remote`
    Heap* nextIdle;
};

// Up to 128 bytes in steps of 16, then four sizes to each doubling, to 8 KiB.
inline uint32_t classOf(size_t bytes) {
    if (bytes <= 128) return bytes == 0 ? 0 : static_cast<uint32_t>((bytes - 1) >> 4);
    unsigned long top = 0;
    _BitScanReverse64(&top, bytes - 1);         // 7 for 129..256
    return 8 + (top - 7) * 4 + static_cast<uint32_t>(((bytes - 1) >> (top - 2)) & 3);
}

inline uint32_t sizeOf(uint32_t cls) {
    if (cls < 8) return (cls + 1) * 16;
    const uint32_t doubling = (cls - 8) / 4, step = (cls - 8) % 4;
    return (32u << doubling) * (5 + step);
}

SRWLOCK g_lock = SRWLOCK_INIT;      // the four below
Page* g_freePages = nullptr;        // committed
size_t g_freeCount = 0;
Page* g_bare = nullptr;             // their memory given back to the system
Heap* g_idle = nullptr;

char* g_base = nullptr;
Page* g_table = nullptr;            // of each page of the range
size_t g_next = 0;                  // bytes of the range in use, committed ones only
INIT_ONCE g_once = INIT_ONCE_STATIC_INIT;

BOOL CALLBACK reserve(PINIT_ONCE, PVOID, PVOID*) {
    for (size_t bytes = kRange; bytes >= (size_t{1} << 34) && !g_base; bytes >>= 1) {
        void* table = VirtualAlloc(nullptr, bytes / kPage * sizeof(Page), MEM_RESERVE, PAGE_READWRITE);
        if (!table) continue;
        if (void* p = VirtualAlloc(nullptr, bytes, MEM_RESERVE, PAGE_READWRITE)) {
            g_table = static_cast<Page*>(table);
            g_base = static_cast<char*>(p);
            g_next = bytes;  // the end, for the moment
        } else {
            VirtualFree(table, 0, MEM_RELEASE);
        }
    }
    return TRUE;
}

size_t g_rangeEnd = 0;

struct Lock {
    Lock() { AcquireSRWLockExclusive(&g_lock); }
    ~Lock() { ReleaseSRWLockExclusive(&g_lock); }
};

inline bool ours(const void* p) {
    // No range yet: nothing is ours, and `p - 0` is past any end.
    return static_cast<size_t>(static_cast<const char*>(p) - g_base) < g_rangeEnd;
}

inline char* memoryOf(const Page* p) { return g_base + static_cast<size_t>(p - g_table) * kPage; }

Page* takePage() {
    InitOnceExecuteOnce(&g_once, reserve, nullptr, nullptr);
    Lock lock;
    if (!g_base) return nullptr;
    if (!g_rangeEnd) g_rangeEnd = g_next, g_next = 0;
    if (Page* p = g_freePages) {
        g_freePages = p->next;
        --g_freeCount;
        return p;
    }
    if (Page* p = g_bare) {
        if (!VirtualAlloc(memoryOf(p), kPage, MEM_COMMIT, PAGE_READWRITE)) return nullptr;
        g_bare = p->next;
        return p;
    }
    if (g_next + kPage * kBatch > g_rangeEnd) return nullptr;
    Page* first = g_table + g_next / kPage;
    if (!VirtualAlloc(g_base + g_next, kPage * kBatch, MEM_COMMIT, PAGE_READWRITE) ||
        !VirtualAlloc(first, sizeof(Page) * kBatch, MEM_COMMIT, PAGE_READWRITE)) return nullptr;
    g_next += kPage * kBatch;
    for (size_t i = kBatch; i-- > 1;) {
        Page* p = first + i;
        p->next = g_freePages;
        g_freePages = p;
        ++g_freeCount;
    }
    return first;
}

void givePage(Page* p) {
    Lock lock;
    if (g_freeCount < kKeptPages) {
        p->next = g_freePages;
        g_freePages = p;
        ++g_freeCount;
        return;
    }
    VirtualFree(memoryOf(p), kPage, MEM_DECOMMIT);
    p->next = g_bare;
    g_bare = p;
}

void list(Heap* h, Page* p) {
    Page*& first = h->room[p->cls];
    p->prev = nullptr;
    p->next = first;
    if (first) first->prev = p;
    first = p;
    p->listed = true;
}

void unlist(Heap* h, Page* p) {
    if (p->prev) p->prev->next = p->next;
    else h->room[p->cls] = p->next;
    if (p->next) p->next->prev = p->prev;
    p->listed = false;
}

// A block back on its page, by the page's owner.
inline void back(Heap* h, Page* p, Block* b) {
    b->next = p->free;
    p->free = b;
    --p->used;
    if (!p->listed) {
        list(h, p);
    } else if (p->used == 0 && (p->prev || p->next)) {
        // Not the only one of its size: that one is kept, or a block made and
        // freed over and over would take a page each time.
        unlist(h, p);
        givePage(p);
    }
}

void collect(Heap* h) {
    Page* p = h->remotes.exchange(nullptr, std::memory_order_acquire);
    while (p) {
        // Read first: once `remote` is empty another thread may list the page
        // again.
        Page* next = p->nextRemote;
        Block* b = p->remote.exchange(nullptr, std::memory_order_acq_rel);
        while (b) {
            Block* after = b->next;
            // The last one may give the page away.
            back(h, p, b);
            b = after;
        }
        p = next;
    }
}

Heap* newHeap() {
    {
        Lock lock;
        if (Heap* h = g_idle) {
            g_idle = h->nextIdle;
            return h;
        }
    }
    return static_cast<Heap*>(std::calloc(1, sizeof(Heap)));
}

thread_local Heap* t_heap = nullptr;

// Hands the thread's heap on when the thread ends. A thread that frees or
// makes a block after that (another thread_local's destructor) takes a heap
// again, which is then no one's: its blocks stay usable, its memory unused.
struct Leave {
    ~Leave() {
        if (!t_heap) return;
        Lock lock;
        t_heap->nextIdle = g_idle;
        g_idle = t_heap;
        t_heap = nullptr;
    }
    char touched = 0;
};
thread_local Leave t_leave;

__declspec(noinline) void* slow(Heap* h, uint32_t cls) {
    if (!h) {
        h = newHeap();
        if (!h) return nullptr;
        t_heap = h;
        t_leave.touched = 1;
    }
    if (h->remotes.load(std::memory_order_relaxed)) collect(h);
    Page* p = h->room[cls];
    if (!p) {
        p = takePage();
        if (!p) return nullptr;
        const uint32_t size = sizeOf(cls);
        p->free = nullptr;
        // Not all from the start of their pages, for the cache's sake again.
        const size_t from = static_cast<size_t>(p - g_table) % 16 * 64;
        p->fresh = memoryOf(p) + from;
        p->end = p->fresh + (kPage - from) / size * size;
        p->used = 0;
        p->size = size;
        p->cls = cls;
        p->heap = h;
        new (&p->remote) std::atomic<Block*>(nullptr);
        p->nextRemote = nullptr;
        list(h, p);
    }
    void* out;
    if (Block* b = p->free) {
        p->free = b->next;
        out = b;
    } else {
        // Some more onto the list with it, up to 4 KiB: the next few come from
        // there, and memory no one has asked for is not touched.
        out = p->fresh;
        p->fresh += p->size;
        Block** tail = &p->free;
        for (uint32_t bytes = p->size; bytes + p->size <= 4096 && p->fresh != p->end; bytes += p->size) {
            Block* more = reinterpret_cast<Block*>(p->fresh);
            p->fresh += p->size;
            *tail = more;
            tail = &more->next;
        }
        *tail = nullptr;
    }
    ++p->used;
    if (!p->free && p->fresh == p->end) unlist(h, p);
    return out;
}

inline void* take(size_t bytes) {
    if (bytes > kLargest) return std::malloc(bytes);
    const uint32_t cls = classOf(bytes);
    Heap* h = t_heap;
    if (h) {
        if (Page* p = h->room[cls]) {
            if (Block* b = p->free; b && (b->next || p->fresh != p->end)) {
                p->free = b->next;
                ++p->used;
                return b;
            }
        }
    }
    if (void* p = slow(h, cls)) return p;
    return std::malloc(bytes);
}

__declspec(noinline) void giveRemote(Page* p, Block* b) {
    Block* first = p->remote.load(std::memory_order_relaxed);
    do {
        b->next = first;
    } while (!p->remote.compare_exchange_weak(first, b, std::memory_order_acq_rel, std::memory_order_relaxed));
    // Past here `p` may be given away only if this block was not the first:
    // the owner looks at a page's list through `remotes`, where it is not yet.
    if (first) return;
    Heap* h = p->heap;
    Page* top = h->remotes.load(std::memory_order_relaxed);
    do {
        p->nextRemote = top;
    } while (!h->remotes.compare_exchange_weak(top, p, std::memory_order_release, std::memory_order_relaxed));
}

inline void give(void* ptr) {
    if (!ours(ptr)) {
        std::free(ptr);
        return;
    }
    Page* p = g_table + static_cast<size_t>(static_cast<char*>(ptr) - g_base) / kPage;
    Block* b = static_cast<Block*>(ptr);
    if (p->heap == t_heap) back(p->heap, p, b);
    else giveRemote(p, b);
}

struct Functions {
    void* (*take)(size_t);
    void (*give)(void*);
};
const Functions g_mine = {[](size_t bytes) -> void* { return take(bytes); }, [](void* p) { give(p); }};
const Functions* g_functions = nullptr;    // the process's; g_mine's when this module was the first
INIT_ONCE g_found = INIT_ONCE_STATIC_INIT;

BOOL CALLBACK find(PINIT_ONCE, PVOID, PVOID*) {
    wchar_t name[] = L"Local\\brass-fast-new-........";
    DWORD id = GetCurrentProcessId();
    for (size_t i = sizeof name / sizeof *name - 1; i-- > 0 && name[i] == L'.'; id >>= 4) name[i] = L"0123456789abcdef"[id & 15];
    const HANDLE shared = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, sizeof(void*), name);
    auto* place = shared ? static_cast<void* volatile*>(MapViewOfFile(shared, FILE_MAP_WRITE, 0, 0, sizeof(void*))) : nullptr;
    const Functions* theirs = nullptr;
    // Two modules at once: one's is put there, and the other finds it.
    if (place)
        theirs = static_cast<const Functions*>(InterlockedCompareExchangePointer(place, const_cast<Functions*>(&g_mine), nullptr));
    if (!theirs) {
        // Kept loaded, and the handle open, for as long as the process runs.
        HMODULE self = nullptr;
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                           reinterpret_cast<LPCWSTR>(&g_mine), &self);
    }
    g_functions = theirs ? theirs : &g_mine;
    return TRUE;
}

__declspec(noinline) const Functions* findFunctions() {
    InitOnceExecuteOnce(&g_found, find, nullptr, nullptr);
    return g_functions;
}

inline const Functions* functions() { return g_functions ? g_functions : findFunctions(); }

inline void* takeAny(size_t bytes) {
    const Functions* f = functions();
    return f == &g_mine ? take(bytes) : f->take(bytes);
}

inline void giveAny(void* p) {
    const Functions* f = functions();
    if (f == &g_mine) give(p);
    else f->give(p);
}

void* takeOrThrow(size_t bytes) {
    for (;;) {
        if (void* p = takeAny(bytes)) return p;
        const std::new_handler handler = std::get_new_handler();
        if (!handler) throw std::bad_alloc();
        handler();
    }
}

}  // namespace

void* operator new(size_t bytes) { return takeOrThrow(bytes); }
void* operator new[](size_t bytes) { return takeOrThrow(bytes); }
void* operator new(size_t bytes, const std::nothrow_t&) noexcept { return takeAny(bytes); }
void* operator new[](size_t bytes, const std::nothrow_t&) noexcept { return takeAny(bytes); }
void operator delete(void* p) noexcept { giveAny(p); }
void operator delete[](void* p) noexcept { giveAny(p); }
void operator delete(void* p, size_t) noexcept { giveAny(p); }
void operator delete[](void* p, size_t) noexcept { giveAny(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { giveAny(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { giveAny(p); }

#endif
