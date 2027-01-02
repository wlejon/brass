#include <brass/gc/code_stack_maps.hpp>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace brass {

namespace {

// One function's map still encoded (register_encoded_code_stack_maps),
// decoded by the first lookup that needs it. Racing lookups may each decode
// it; the first to publish wins and the others drop theirs.
struct LazyMap {
    const uint8_t* encoded = nullptr;
    uint32_t encoded_size = 0;
    uintptr_t code_start = 0;
    uint32_t code_size = 0;
    mutable std::atomic<FunctionStackMap*> decoded{nullptr};
};

// A chunk of encoded stack maps (BSMZ v1 header + optionally compressed
// multi-function BSCM blob), inflated and decoded on first lookup.
struct LazyChunk {
    const uint8_t* header = nullptr;
    uint8_t codec = 0;
    uint32_t raw_size = 0;
    uint32_t comp_size = 0;
    StackMapDecompressor decompress = nullptr;
    mutable std::atomic<std::vector<FunctionStackMap>*> decoded{nullptr};
};

// One function's reference into a LazyChunk. Multiple functions (deduped) may
// share (chunk, fn_index), so each ref materializes its own FunctionStackMap
// with its own function_address and code_size without mutating the chunk.
struct ChunkLazyRef {
    const LazyChunk* chunk = nullptr;
    uint32_t fn_index = 0;
    uintptr_t code_start = 0;
    uint32_t code_size = 0;
    mutable std::atomic<FunctionStackMap*> materialized{nullptr};
};

// The maps of one registration. It lives as long as a segment indexes it, so
// an entry's map stays readable after the code is unregistered; lookups skip
// the entries of a registration that is no longer alive.
struct RegistrationData {
    std::vector<FunctionStackMap> maps;
    std::unique_ptr<LazyMap[]> lazy;
    size_t lazy_count = 0;
    std::unique_ptr<LazyChunk[]> chunks;
    size_t chunk_count = 0;
    std::unique_ptr<ChunkLazyRef[]> chunk_refs;
    size_t chunk_ref_count = 0;
    std::atomic<bool> alive{true};

    ~RegistrationData() {
        for (size_t i = 0; i < lazy_count; ++i) delete lazy[i].decoded.load(std::memory_order_acquire);
        for (size_t i = 0; i < chunk_ref_count; ++i) delete chunk_refs[i].materialized.load(std::memory_order_acquire);
        for (size_t i = 0; i < chunk_count; ++i) delete chunks[i].decoded.load(std::memory_order_acquire);
    }
    // Every map of a registration has a code range: one entry each.
    size_t entry_count() const noexcept { return maps.size() + lazy_count + chunk_ref_count; }
};

struct Entry {
    uintptr_t begin = 0;
    uintptr_t end = 0; // exclusive
    const FunctionStackMap* map = nullptr; // null: `lazy` or `chunk_ref` holds it
    const LazyMap* lazy = nullptr;
    const ChunkLazyRef* chunk_ref = nullptr;
    const RegistrationData* owner = nullptr;
};

uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

const std::vector<FunctionStackMap>* resolve_chunk(const LazyChunk& c) {
    if (auto* existing = c.decoded.load(std::memory_order_acquire)) return existing;
    const uint8_t* payload = c.header + kStackMapChunkHeaderSize;
    std::span<const uint8_t> raw_bytes;
    std::vector<uint8_t> inflated;
    bool ok = true;
    if (c.codec == 0) {
        raw_bytes = std::span<const uint8_t>(payload, c.raw_size);
    } else {
        ok = c.decompress && c.decompress(c.codec, std::span<const uint8_t>(payload, c.comp_size), c.raw_size, inflated) &&
             inflated.size() == c.raw_size;
        raw_bytes = inflated;
    }
    auto fresh = std::make_unique<std::vector<FunctionStackMap>>();
    if (ok) {
        ModuleStackMap mod;
        if (decode_stack_maps_into(raw_bytes, mod)) {
            fresh->reserve(mod.size());
            for (FunctionStackMap& fn : mod.functions()) {
                fn.sort_records();
                fresh->push_back(std::move(fn));
            }
        }
    }
    std::vector<FunctionStackMap>* expected = nullptr;
    if (c.decoded.compare_exchange_strong(expected, fresh.get(), std::memory_order_acq_rel,
                                          std::memory_order_acquire)) {
        return fresh.release();
    }
    return expected;
}

const FunctionStackMap* resolve_chunk_ref(const ChunkLazyRef& ref) {
    if (FunctionStackMap* m = ref.materialized.load(std::memory_order_acquire)) return m;
    const auto* fns = resolve_chunk(*ref.chunk);
    auto fresh = std::make_unique<FunctionStackMap>();
    if (fns && ref.fn_index < fns->size()) {
        *fresh = (*fns)[ref.fn_index];
    }
    fresh->function_address = ref.code_start;
    fresh->code_size = ref.code_size;
    fresh->sort_records();
    FunctionStackMap* expected = nullptr;
    if (ref.materialized.compare_exchange_strong(expected, fresh.get(), std::memory_order_acq_rel,
                                                 std::memory_order_acquire)) {
        return fresh.release();
    }
    return expected;
}

const FunctionStackMap* resolve(const LazyMap& l) {
    if (FunctionStackMap* m = l.decoded.load(std::memory_order_acquire)) return m;
    auto fresh = std::make_unique<FunctionStackMap>();
    ModuleStackMap one;
    if (decode_stack_maps_into(std::span<const uint8_t>(l.encoded, l.encoded_size), one) && !one.empty()) {
        *fresh = std::move(one.functions().front());
    }
    fresh->function_address = l.code_start;
    fresh->code_size = l.code_size;
    fresh->sort_records();
    FunctionStackMap* expected = nullptr;
    if (l.decoded.compare_exchange_strong(expected, fresh.get(), std::memory_order_acq_rel,
                                          std::memory_order_acquire)) {
        return fresh.release();
    }
    return expected;
}

const FunctionStackMap* entry_map(const Entry& e) {
    if (e.map) return e.map;
    return e.lazy ? resolve(*e.lazy) : resolve_chunk_ref(*e.chunk_ref);
}

// An immutable run of entries, sorted by begin and disjoint, with the
// registrations they point into.
struct Segment {
    std::vector<Entry> entries;
    std::vector<std::shared_ptr<const RegistrationData>> owners;
};

} // namespace

// The published index: a few segments (a log-structured merge, newest last).
// A registration adds a small segment and merges it with its neighbours of
// similar size, so each entry is copied O(log n) times over its life rather
// than once per registration. An unregistration only clears its alive flag;
// dead entries are dropped when their segment is next merged, and all of them
// once they outnumber the live ones.
class CodeStackMapSnapshot {
public:
    std::vector<std::shared_ptr<const Segment>> segments;
};

namespace {

// std::atomic<std::shared_ptr> is C++20, but libc++ (every Xcode through at
// least 16.4) does not ship it. Its stand-in there is the shared_ptr overloads
// of std::atomic_load / std::atomic_store: deprecated in C++20 for exactly this
// class template, and the same guarantee.
template <typename T>
class AtomicSharedPtr {
public:
    explicit AtomicSharedPtr(std::shared_ptr<T> p) : p_(std::move(p)) {}
#if defined(__cpp_lib_atomic_shared_ptr)
    std::shared_ptr<T> load(std::memory_order o) const noexcept { return p_.load(o); }
    void store(std::shared_ptr<T> p, std::memory_order o) noexcept { p_.store(std::move(p), o); }

private:
    std::atomic<std::shared_ptr<T>> p_;
#else
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
    std::shared_ptr<T> load(std::memory_order o) const noexcept { return std::atomic_load_explicit(&p_, o); }
    void store(std::shared_ptr<T> p, std::memory_order o) noexcept { std::atomic_store_explicit(&p_, std::move(p), o); }
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

private:
    std::shared_ptr<T> p_;
#endif
};

struct Registry {
    std::mutex write_mutex; // serializes writers; readers only load `current`
    size_t live_entries = 0;
    size_t dead_entries = 0; // still indexed by a segment
    AtomicSharedPtr<const CodeStackMapSnapshot> current{
        std::make_shared<const CodeStackMapSnapshot>()};
};

// Never destroyed: code may be unregistered from static destructors.
Registry& registry() {
    static auto* r = new Registry();
    return *r;
}

bool code_range(const FunctionStackMap& fn, uintptr_t& begin, uintptr_t& end) {
    if (fn.function_address == 0 || fn.records.empty()) return false;
    begin = fn.function_address;
    if (fn.code_size > 0) {
        end = begin + fn.code_size;
    } else {
        // Without a size, the code is known to extend past its last record.
        uint32_t last = 0;
        for (const auto& r : fn.records) last = std::max(last, r.instruction_offset);
        end = begin + static_cast<uintptr_t>(last) + 1;
    }
    return true;
}

[[noreturn]] void fatal_overlap(const Entry& e, const Entry& o) {
    const FunctionStackMap& fn = *entry_map(e);
    const FunctionStackMap& other = *entry_map(o);
    std::fprintf(stderr,
                 "brass: fatal: stack maps registered for '%s' at %p overlap the registered code of '%s' at %p; "
                 "the owner of freed code did not drop its stack map registration\n",
                 fn.function_name.c_str(), reinterpret_cast<void*>(fn.function_address),
                 other.function_name.c_str(), reinterpret_cast<void*>(other.function_address));
    std::fflush(stderr);
    std::abort();
}

bool is_alive(const Entry& e) noexcept { return e.owner->alive.load(std::memory_order_acquire); }

// The live entry of `seg` that overlaps [begin, end), or null.
const Entry* live_overlap(const Segment& seg, uintptr_t begin, uintptr_t end) noexcept {
    const auto& v = seg.entries;
    auto it = std::lower_bound(v.begin(), v.end(), end, [](const Entry& e, uintptr_t x) { return e.begin < x; });
    // Entries are disjoint and sorted, so their ends are sorted too: only
    // those starting before `end` and ending after `begin` overlap, and they
    // are the last ones before `it`.
    while (it != v.begin()) {
        --it;
        if (it->end <= begin) return nullptr;
        if (is_alive(*it)) return &*it;
    }
    return nullptr;
}

// Merges segments into one, dropping dead entries (and their owners).
std::shared_ptr<const Segment> merge(const std::vector<std::shared_ptr<const Segment>>& parts, size_t& dropped) {
    auto out = std::make_shared<Segment>();
    size_t total = 0;
    for (const auto& p : parts) total += p->entries.size();
    out->entries.reserve(total);
    for (const auto& p : parts) {
        for (const auto& e : p->entries) {
            if (is_alive(e)) {
                out->entries.push_back(e);
            } else {
                ++dropped;
            }
        }
        for (const auto& o : p->owners) {
            if (o->alive.load(std::memory_order_acquire)) out->owners.push_back(o);
        }
    }
    std::sort(out->entries.begin(), out->entries.end(), [](const Entry& a, const Entry& b) { return a.begin < b.begin; });
    // A registration's entries may span several segments: one owner each.
    std::sort(out->owners.begin(), out->owners.end());
    out->owners.erase(std::unique(out->owners.begin(), out->owners.end()), out->owners.end());
    return out;
}

// Publishes `segs`, first merging the newest segments while the one below is
// no more than twice as large (a binary counter of segment sizes), or all of
// them once dead entries outnumber live ones. Holds write_mutex.
void publish_segments(Registry& r, std::vector<std::shared_ptr<const Segment>> segs) {
    if (r.dead_entries > 64 && r.dead_entries > r.live_entries && !segs.empty()) {
        size_t dropped = 0;
        auto all = merge(segs, dropped);
        r.dead_entries -= dropped;
        segs.clear();
        if (!all->entries.empty()) segs.push_back(std::move(all));
    }
    while (segs.size() >= 2 && segs[segs.size() - 2]->entries.size() <= 2 * segs.back()->entries.size()) {
        size_t dropped = 0;
        auto merged = merge({segs[segs.size() - 2], segs.back()}, dropped);
        r.dead_entries -= dropped;
        segs.pop_back();
        segs.pop_back();
        if (!merged->entries.empty()) segs.push_back(std::move(merged));
    }
    auto next = std::make_shared<CodeStackMapSnapshot>();
    next->segments = std::move(segs);
    r.current.store(std::move(next), std::memory_order_release);
}

// Returned to the registrant: dropping it unregisters the maps.
struct Token {
    std::shared_ptr<RegistrationData> data;
    ~Token();
};

std::shared_ptr<const void> publish(std::shared_ptr<RegistrationData> data) {
    auto seg = std::make_shared<Segment>();
    seg->entries.reserve(data->entry_count());
    for (const auto& fn : data->maps) {
        Entry e;
        if (!code_range(fn, e.begin, e.end)) continue;
        e.map = &fn;
        e.owner = data.get();
        seg->entries.push_back(e);
    }
    for (size_t i = 0; i < data->lazy_count; ++i) {
        const LazyMap& l = data->lazy[i];
        Entry e;
        e.begin = l.code_start;
        e.end = l.code_start + l.code_size;
        e.lazy = &l;
        e.owner = data.get();
        seg->entries.push_back(e);
    }
    for (size_t i = 0; i < data->chunk_ref_count; ++i) {
        const ChunkLazyRef& ref = data->chunk_refs[i];
        Entry e;
        e.begin = ref.code_start;
        e.end = ref.code_start + ref.code_size;
        e.chunk_ref = &ref;
        e.owner = data.get();
        seg->entries.push_back(e);
    }
    std::sort(seg->entries.begin(), seg->entries.end(), [](const Entry& a, const Entry& b) { return a.begin < b.begin; });
    for (size_t i = 1; i < seg->entries.size(); ++i) {
        if (seg->entries[i].begin < seg->entries[i - 1].end) {
            fatal_overlap(seg->entries[i], seg->entries[i - 1]);
        }
    }
    seg->owners.push_back(data);

    Registry& r = registry();
    std::lock_guard<std::mutex> lock(r.write_mutex);
    auto old = r.current.load(std::memory_order_acquire);
    for (const auto& e : seg->entries) {
        for (const auto& s : old->segments) {
            if (const Entry* other = live_overlap(*s, e.begin, e.end)) fatal_overlap(e, *other);
        }
    }
    r.live_entries += seg->entries.size();
    auto segs = old->segments;
    segs.push_back(std::move(seg));
    publish_segments(r, std::move(segs));
    auto token = std::make_shared<Token>();
    token->data = std::move(data);
    return token;
}

Token::~Token() {
    if (!data) return;
    Registry& r = registry();
    std::lock_guard<std::mutex> lock(r.write_mutex);
    const size_t n = data->entry_count();
    data->alive.store(false, std::memory_order_release);
    r.live_entries -= n;
    r.dead_entries += n;
    if (r.dead_entries > 64 && r.dead_entries > r.live_entries) {
        publish_segments(r, r.current.load(std::memory_order_acquire)->segments);
    }
}

} // namespace

std::shared_ptr<const void> register_code_stack_maps(const ModuleStackMap& maps) {
    auto data = std::make_shared<RegistrationData>();
    data->maps.reserve(maps.size());
    for (const auto& fn : maps.functions()) {
        uintptr_t b = 0, e = 0;
        if (code_range(fn, b, e)) {
            data->maps.push_back(fn);
            data->maps.back().sort_records();
        }
    }
    if (data->maps.empty()) return nullptr;
    return publish(std::move(data));
}

std::shared_ptr<const void> register_code_stack_map(const FunctionStackMap& map) {
    uintptr_t b = 0, e = 0;
    if (!code_range(map, b, e)) return nullptr;
    auto data = std::make_shared<RegistrationData>();
    data->maps.push_back(map);
    data->maps.back().sort_records();
    return publish(std::move(data));
}

std::shared_ptr<const void> register_encoded_code_stack_maps(std::span<const EncodedCodeStackMap> ranges) {
    auto data = std::make_shared<RegistrationData>();
    // What a range is: 0 skipped, 1 decoded on first use, 2 decoded now.
    auto kind = [](const EncodedCodeStackMap& r) {
        uint32_t functions = 0, records = 0;
        if (!r.map || r.map_size == 0 || r.code_start == 0) return 0;
        if (!peek_stack_maps(std::span<const uint8_t>(r.map, r.map_size), functions, records)) return 0;
        // One function: with no records nothing a walk needs (not indexed,
        // as when decoded); without a code size its extent is in its records.
        if (functions == 1 && records == 0) return 0;
        return functions == 1 && r.code_size > 0 ? 1 : 2;
    };
    size_t lazy = 0;
    for (const auto& r : ranges) lazy += kind(r) == 1 ? 1 : 0;
    data->lazy = std::make_unique<LazyMap[]>(lazy);
    for (const auto& r : ranges) {
        const int k = kind(r);
        if (k == 0) continue;
        if (k == 1) {
            LazyMap& l = data->lazy[data->lazy_count++];
            l.encoded = r.map;
            l.encoded_size = r.map_size;
            l.code_start = r.code_start;
            l.code_size = r.code_size;
            continue;
        }
        // Several functions over one range, or no code size: decoded now.
        ModuleStackMap one;
        if (!decode_stack_maps_into(std::span<const uint8_t>(r.map, r.map_size), one)) continue;
        for (FunctionStackMap& fn : one.functions()) {
            fn.function_address = r.code_start;
            fn.code_size = r.code_size;
            uintptr_t b = 0, e = 0;
            if (!code_range(fn, b, e)) continue;
            data->maps.push_back(std::move(fn));
            data->maps.back().sort_records();
        }
    }
    if (data->entry_count() == 0) return nullptr;
    return publish(std::move(data));
}

std::shared_ptr<const void> register_chunked_code_stack_maps(
    std::span<const ChunkedCodeStackMap> ranges,
    StackMapDecompressor decompress) {
    if (ranges.empty()) return nullptr;

    struct ParsedChunk {
        const uint8_t* header = nullptr;
        uint8_t codec = 0;
        uint32_t raw_size = 0;
        uint32_t comp_size = 0;
    };
    std::unordered_map<const uint8_t*, uint32_t> chunk_ids;
    std::vector<ParsedChunk> parsed_chunks;
    struct ValidRef {
        uint32_t chunk_id;
        uint32_t fn_index;
        uintptr_t code_start;
        uint32_t code_size;
    };
    std::vector<ValidRef> valid_refs;
    valid_refs.reserve(ranges.size());

    for (const auto& r : ranges) {
        if (!r.chunk || r.code_start == 0 || r.code_size == 0) continue;
        if (r.code_start > UINTPTR_MAX - static_cast<uintptr_t>(r.code_size)) continue;
        auto it = chunk_ids.find(r.chunk);
        uint32_t cid = 0;
        if (it == chunk_ids.end()) {
            const uint32_t magic = read_u32_le(r.chunk);
            const uint32_t version = read_u32_le(r.chunk + 4);
            const uint8_t codec = r.chunk[8];
            const uint32_t raw_size = read_u32_le(r.chunk + 12);
            const uint32_t comp_size = read_u32_le(r.chunk + 16);
            const bool valid = magic == kStackMapChunkMagic &&
                               version == kStackMapChunkVersion &&
                               raw_size > 0 &&
                               ((codec == 0 && comp_size == raw_size) ||
                                (codec != 0 && comp_size > 0 && decompress != nullptr));
            if (!valid) {
                chunk_ids.emplace(r.chunk, UINT32_MAX);
                continue;
            }
            cid = static_cast<uint32_t>(parsed_chunks.size());
            parsed_chunks.push_back({r.chunk, codec, raw_size, comp_size});
            chunk_ids.emplace(r.chunk, cid);
        } else {
            cid = it->second;
            if (cid == UINT32_MAX) continue;
        }
        valid_refs.push_back({cid, r.fn_index, r.code_start, r.code_size});
    }
    if (valid_refs.empty()) return nullptr;

    auto data = std::make_shared<RegistrationData>();
    data->chunks = std::make_unique<LazyChunk[]>(parsed_chunks.size());
    data->chunk_count = parsed_chunks.size();
    for (size_t i = 0; i < parsed_chunks.size(); ++i) {
        data->chunks[i].header = parsed_chunks[i].header;
        data->chunks[i].codec = parsed_chunks[i].codec;
        data->chunks[i].raw_size = parsed_chunks[i].raw_size;
        data->chunks[i].comp_size = parsed_chunks[i].comp_size;
        data->chunks[i].decompress = decompress;
    }
    data->chunk_refs = std::make_unique<ChunkLazyRef[]>(valid_refs.size());
    data->chunk_ref_count = valid_refs.size();
    for (size_t i = 0; i < valid_refs.size(); ++i) {
        ChunkLazyRef& ref = data->chunk_refs[i];
        ref.chunk = &data->chunks[valid_refs[i].chunk_id];
        ref.fn_index = valid_refs[i].fn_index;
        ref.code_start = valid_refs[i].code_start;
        ref.code_size = valid_refs[i].code_size;
    }
    return publish(std::move(data));
}

std::shared_ptr<const CodeStackMapSnapshot> code_stack_map_snapshot() noexcept {
    return registry().current.load(std::memory_order_acquire);
}

namespace {

// The live entry containing ip, or null.
const Entry* find_entry(const CodeStackMapSnapshot* snapshot, uintptr_t ip) noexcept {
    if (!snapshot) return nullptr;
    // Live entries are disjoint across segments: at most one contains ip.
    for (auto s = snapshot->segments.rbegin(); s != snapshot->segments.rend(); ++s) {
        const auto& v = (*s)->entries;
        auto it = std::upper_bound(v.begin(), v.end(), ip, [](uintptr_t x, const Entry& e) { return x < e.begin; });
        if (it == v.begin()) continue;
        --it;
        if (ip < it->end && is_alive(*it)) return &*it;
    }
    return nullptr;
}

} // namespace

const FunctionStackMap* find_code_stack_map(const CodeStackMapSnapshot* snapshot, uintptr_t ip) noexcept {
    const Entry* e = find_entry(snapshot, ip);
    // A map decoded on first use: decoding allocates, and running out of
    // memory in the middle of a stack walk is fatal either way.
    return e ? entry_map(*e) : nullptr;
}

bool code_stack_maps_cover(uintptr_t ip) noexcept {
    auto snap = code_stack_map_snapshot();
    return find_entry(snap.get(), ip) != nullptr;
}

size_t code_stack_map_segment_count() noexcept {
    return code_stack_map_snapshot()->segments.size();
}

} // namespace brass
