// The process-wide code-address index of stack maps (code_stack_maps.hpp):
// registering and unregistering tens of thousands of functions one at a time
// (a program tiering up function by function) must stay cheap. Each
// registration used to copy the whole index, O(n^2) over a run.
#include "test_framework.hpp"
#include <brass/gc/code_stack_maps.hpp>
#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

using namespace brass;

namespace {

constexpr size_t kFunctions = 50000;
constexpr uintptr_t kCodeSize = 16;

FunctionStackMap fake_function(uintptr_t addr, size_t i) {
    FunctionStackMap fn;
    fn.function_name = "csm_fn_" + std::to_string(i);
    fn.function_address = addr;
    fn.code_size = static_cast<uint32_t>(kCodeSize);
    StackMapRecord rec;
    rec.instruction_offset = 4;
    fn.add_record(rec);
    return fn;
}

} // namespace

TEST_CASE("Code stack maps - 50k registrations and unregistrations stay cheap") {
    // Heap addresses, which no loaded code can overlap.
    std::vector<uint8_t> code(kFunctions * kCodeSize);
    const uintptr_t base = reinterpret_cast<uintptr_t>(code.data());
    auto addr = [&](size_t i) { return base + i * kCodeSize; };

    const auto start = std::chrono::steady_clock::now();
    std::vector<std::shared_ptr<const void>> tokens(kFunctions);
    for (size_t i = 0; i < kFunctions; ++i) {
        tokens[i] = register_code_stack_map(fake_function(addr(i), i));
        REQUIRE(tokens[i] != nullptr);
    }
    CHECK(code_stack_map_segment_count() <= 40);
    {
        auto snap = code_stack_map_snapshot();
        for (size_t i = 0; i < kFunctions; i += 97) {
            const FunctionStackMap* m = find_code_stack_map(snap.get(), addr(i) + 5);
            REQUIRE(m != nullptr);
            CHECK_EQ(m->function_address, addr(i));
        }
    }

    // Unregister every other function; the rest stay found, the dropped ones
    // do not, and their addresses can be registered again.
    for (size_t i = 0; i < kFunctions; i += 2) tokens[i].reset();
    {
        auto snap = code_stack_map_snapshot();
        for (size_t i = 0; i < 2000; ++i) {
            const FunctionStackMap* m = find_code_stack_map(snap.get(), addr(i) + 1);
            if (i % 2 == 0) {
                CHECK(m == nullptr);
            } else {
                REQUIRE(m != nullptr);
                CHECK_EQ(m->function_address, addr(i));
            }
        }
    }
    for (size_t i = 0; i < kFunctions; i += 2) {
        tokens[i] = register_code_stack_map(fake_function(addr(i), i));
        REQUIRE(tokens[i] != nullptr);
    }
    CHECK(code_stack_maps_cover(addr(0)));
    CHECK(code_stack_maps_cover(addr(kFunctions - 1) + kCodeSize - 1));
    CHECK(!code_stack_maps_cover(addr(kFunctions - 1) + kCodeSize));

    for (auto& t : tokens) t.reset();
    const auto elapsed = std::chrono::steady_clock::now() - start;
    for (size_t i = 0; i < kFunctions; i += 1013) CHECK(!code_stack_maps_cover(addr(i)));
    CHECK(code_stack_map_segment_count() <= 40);
    // Amortized O(log n) per operation takes well under a second here; the
    // old index copied and re-sorted every entry on each registration.
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count();
    CHECK(ms < 5000);
}

TEST_CASE("Code stack maps - encoded maps are indexed now and decoded on first lookup") {
    constexpr size_t n = 64;
    std::vector<uint8_t> code(n * kCodeSize);
    const uintptr_t base = reinterpret_cast<uintptr_t>(code.data());
    auto addr = [&](size_t i) { return base + i * kCodeSize; };

    // One function's maps each, encoded as an image carries them; every
    // eighth has no records and is not indexed, like a decoded one.
    std::vector<std::vector<uint8_t>> blobs(n);
    std::vector<EncodedCodeStackMap> ranges;
    for (size_t i = 0; i < n; ++i) {
        ModuleStackMap one;
        FunctionStackMap fn = fake_function(0, i);
        fn.code_offset = 0;
        if (i % 8 == 7) fn.records.clear();
        else {
            StackMapRecord rec;
            rec.instruction_offset = 9;
            rec.frame_size = 48;
            rec.add_root(StackMapRootLocation::frame_slot(-16));
            fn.add_record(rec);
        }
        one.add_function(fn);
        blobs[i] = encode_stack_maps(one);
        ranges.push_back({addr(i), static_cast<uint32_t>(kCodeSize), blobs[i].data(),
                          static_cast<uint32_t>(blobs[i].size())});
    }
    auto token = register_encoded_code_stack_maps(ranges);
    REQUIRE(token != nullptr);
    for (size_t i = 0; i < n; ++i) CHECK_EQ(code_stack_maps_cover(addr(i) + 3), i % 8 != 7);

    auto snap = code_stack_map_snapshot();
    const FunctionStackMap* m = find_code_stack_map(snap.get(), addr(5) + 2);
    REQUIRE(m != nullptr);
    CHECK_EQ(m->function_address, addr(5));
    CHECK_EQ(m->code_size, static_cast<uint32_t>(kCodeSize));
    CHECK_EQ(m->function_name, std::string("csm_fn_5"));
    REQUIRE(m->records.size() == size_t{2});
    const StackMapRecord* rec = m->find_record_by_ip(addr(5) + 9);
    REQUIRE(rec != nullptr);
    CHECK_EQ(rec->frame_size, uint32_t{48});
    REQUIRE(rec->roots.size() == size_t{1});
    CHECK_EQ(rec->roots[0].offset_from_rbp, -16);
    // Decoded once: a second lookup finds the same map.
    CHECK(find_code_stack_map(snap.get(), addr(5) + 12) == m);
    CHECK(find_code_stack_map(snap.get(), addr(7) + 1) == nullptr);

    snap.reset();
    token.reset();
    for (size_t i = 0; i < n; ++i) CHECK(!code_stack_maps_cover(addr(i)));
}

TEST_CASE("Code stack maps - chunked maps inflate lazily and isolate deduped entries") {
    auto write_u32_le = [](std::vector<uint8_t>& dst, uint32_t v) {
        dst.push_back(static_cast<uint8_t>(v & 0xFFu));
        dst.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
        dst.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
        dst.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    };
    auto make_chunk = [&](const ModuleStackMap& mod, uint8_t codec) {
        const std::vector<uint8_t> raw = encode_stack_maps(mod);
        std::vector<uint8_t> out;
        write_u32_le(out, kStackMapChunkMagic);
        write_u32_le(out, kStackMapChunkVersion);
        out.push_back(codec);
        out.push_back(0); out.push_back(0); out.push_back(0);
        write_u32_le(out, static_cast<uint32_t>(raw.size()));
        write_u32_le(out, static_cast<uint32_t>(raw.size()));
        for (uint8_t b : raw) out.push_back(codec == 0 ? b : static_cast<uint8_t>(b ^ 0x5Au));
        return out;
    };
    static int calls = 0;
    calls = 0;
    auto xor_decompress = [](uint8_t codec, std::span<const uint8_t> comp, uint32_t raw_size,
                             std::vector<uint8_t>& out) -> bool {
        if (codec != 1 || comp.size() != raw_size) return false;
        ++calls;
        out.resize(raw_size);
        for (size_t i = 0; i < raw_size; ++i) out[i] = static_cast<uint8_t>(comp[i] ^ 0x5Au);
        return true;
    };

    ModuleStackMap mod0;
    mod0.add_function(fake_function(0, 0));
    mod0.add_function(fake_function(0, 1));
    const std::vector<uint8_t> chunk_stored = make_chunk(mod0, 0);
    const std::vector<uint8_t> chunk_comp = make_chunk(mod0, 1);

    std::vector<uint8_t> code(4 * kCodeSize);
    const uintptr_t base = reinterpret_cast<uintptr_t>(code.data());
    auto addr = [&](size_t i) { return base + i * kCodeSize; };

    // Functions 0 and 2 share (chunk_stored, fn_index=0); 1 and 3 share (chunk_comp, fn_index=1).
    const ChunkedCodeStackMap ranges[] = {
        {addr(0), 12, chunk_stored.data(), 0},
        {addr(1), 16, chunk_comp.data(), 1},
        {addr(2), 16, chunk_stored.data(), 0},
        {addr(3), 10, chunk_comp.data(), 1},
    };
    auto token = register_chunked_code_stack_maps(ranges, xor_decompress);
    REQUIRE(token != nullptr);
    CHECK_EQ(calls, 0); // lazy: not decompressed at registration time

    auto snap = code_stack_map_snapshot();
    const FunctionStackMap* m0 = find_code_stack_map(snap.get(), addr(0) + 4);
    const FunctionStackMap* m2 = find_code_stack_map(snap.get(), addr(2) + 4);
    REQUIRE(m0 != nullptr && m2 != nullptr);
    CHECK(m0 != m2);
    CHECK_EQ(m0->function_address, addr(0));
    CHECK_EQ(m0->code_size, uint32_t{12});
    CHECK_EQ(m0->function_name, std::string("csm_fn_0"));
    REQUIRE(m0->records.size() == size_t{1});
    CHECK(m0->find_record_by_ip(addr(0) + 4) != nullptr);
    CHECK_EQ(m2->function_address, addr(2));
    CHECK_EQ(m2->code_size, uint32_t{16});
    CHECK_EQ(m2->function_name, std::string("csm_fn_0"));
    REQUIRE(m2->records.size() == size_t{1});
    CHECK(m2->find_record_by_ip(addr(2) + 4) != nullptr);
    CHECK(find_code_stack_map(snap.get(), addr(0) + 5) == m0);
    CHECK_EQ(calls, 0); // stored chunk didn't invoke decompressor

    const FunctionStackMap* m1 = find_code_stack_map(snap.get(), addr(1) + 4);
    const FunctionStackMap* m3 = find_code_stack_map(snap.get(), addr(3) + 4);
    REQUIRE(m1 != nullptr && m3 != nullptr);
    CHECK(m1 != m3);
    CHECK_EQ(m1->function_address, addr(1));
    CHECK_EQ(m1->code_size, uint32_t{16});
    CHECK_EQ(m1->function_name, std::string("csm_fn_1"));
    REQUIRE(m1->records.size() == size_t{1});
    CHECK(m1->find_record_by_ip(addr(1) + 4) != nullptr);
    CHECK_EQ(m3->function_address, addr(3));
    CHECK_EQ(m3->code_size, uint32_t{10});
    CHECK_EQ(m3->function_name, std::string("csm_fn_1"));
    REQUIRE(m3->records.size() == size_t{1});
    CHECK(m3->find_record_by_ip(addr(3) + 4) != nullptr);
    CHECK(find_code_stack_map(snap.get(), addr(1) + 5) == m1);
    CHECK_EQ(calls, 1); // chunk inflated exactly once across both deduped refs

    snap.reset();
    token.reset();
    for (size_t i = 0; i < 4; ++i) CHECK(!code_stack_maps_cover(addr(i)));

    // Error paths: invalid headers, missing decompressor, overflow, and OOB fn_index.
    std::vector<uint8_t> bad_magic = chunk_stored;
    bad_magic[0] ^= 0xFFu;
    std::vector<uint8_t> bad_size = chunk_stored;
    bad_size[16] ^= 1u; // comp_size != raw_size for codec 0
    const ChunkedCodeStackMap bad_ranges[] = {
        {addr(0), 16, bad_magic.data(), 0},
        {addr(1), 16, bad_size.data(), 0},
        {addr(2), 16, chunk_comp.data(), 0}, // decompress == nullptr
        {UINTPTR_MAX - 4, 16, chunk_stored.data(), 0}, // overflow
    };
    CHECK(register_chunked_code_stack_maps(bad_ranges, nullptr) == nullptr);

    const ChunkedCodeStackMap oob_ranges[] = {{addr(0), 16, chunk_stored.data(), 99}};
    auto oob_tok = register_chunked_code_stack_maps(oob_ranges, nullptr);
    REQUIRE(oob_tok != nullptr);
    auto oob_snap = code_stack_map_snapshot();
    const FunctionStackMap* oob_m = find_code_stack_map(oob_snap.get(), addr(0) + 4);
    REQUIRE(oob_m != nullptr);
    CHECK(oob_m->records.empty());
    oob_snap.reset();
    oob_tok.reset();

    // Empty function names must NOT collapse inside a multi-function BSMZ chunk.
    ModuleStackMap mod_empty;
    FunctionStackMap ef0 = fake_function(0, 0);
    ef0.function_name.clear();
    ef0.records[0].instruction_offset = 3;
    ef0.records[0].frame_size = 32;
    FunctionStackMap ef1 = fake_function(0, 1);
    ef1.function_name.clear();
    ef1.records[0].instruction_offset = 7;
    ef1.records[0].frame_size = 64;
    mod_empty.functions().push_back(std::move(ef0));
    mod_empty.functions().push_back(std::move(ef1));
    const std::vector<uint8_t> chunk_empty = make_chunk(mod_empty, 0);
    const ChunkedCodeStackMap empty_ranges[] = {
        {addr(0), 16, chunk_empty.data(), 0},
        {addr(1), 16, chunk_empty.data(), 1},
    };
    auto empty_tok = register_chunked_code_stack_maps(empty_ranges, nullptr);
    REQUIRE(empty_tok != nullptr);
    auto empty_snap = code_stack_map_snapshot();
    const FunctionStackMap* em0 = find_code_stack_map(empty_snap.get(), addr(0) + 3);
    const FunctionStackMap* em1 = find_code_stack_map(empty_snap.get(), addr(1) + 7);
    REQUIRE(em0 != nullptr && em1 != nullptr);
    CHECK(em0->function_name.empty());
    CHECK(em1->function_name.empty());
    REQUIRE(em0->records.size() == size_t{1});
    REQUIRE(em1->records.size() == size_t{1});
    const StackMapRecord* er0 = em0->find_record_by_ip(addr(0) + 3);
    const StackMapRecord* er1 = em1->find_record_by_ip(addr(1) + 7);
    REQUIRE(er0 != nullptr && er1 != nullptr);
    CHECK_EQ(er0->frame_size, uint32_t{32});
    CHECK_EQ(er1->frame_size, uint32_t{64});
    empty_snap.reset();
    empty_tok.reset();
}
