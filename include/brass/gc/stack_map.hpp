#pragma once

#include <brass/codegen/lir.hpp>
#include <brass/target/x64/x64_registers.hpp>
#include <cstdint>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>
#include <span>
#include <iosfwd>

namespace brass {

enum class StackMapRootKind : uint8_t {
    FrameSlot = 0,
    CalleeSavedReg = 1
};

std::string_view to_string(StackMapRootKind kind) noexcept;
std::ostream& operator<<(std::ostream& os, StackMapRootKind kind);

// What the root's word holds: a gcref (an object's address) or a tagged
// value (a word whose low 48 bits are an object's address when its high 16
// bits are one of the heap's reference tags, and which is otherwise not a
// reference). The collector visits both through Tracer::visit, which checks
// the tag and rewrites only the low 48 bits.
enum class StackMapValueKind : uint8_t {
    GcRef = 0,
    Tagged = 1
};

struct StackMapRootLocation {
    StackMapRootKind kind = StackMapRootKind::FrameSlot;
    int32_t offset_from_rbp = 0; // Relative to RBP (e.g. -24)
    codegen::PReg reg;           // Callee-saved physical register (if applicable)
    StackMapValueKind value = StackMapValueKind::GcRef;

    static StackMapRootLocation frame_slot(int32_t offset,
                                           StackMapValueKind value = StackMapValueKind::GcRef) noexcept {
        StackMapRootLocation loc;
        loc.kind = StackMapRootKind::FrameSlot;
        loc.offset_from_rbp = offset;
        loc.reg = codegen::PReg();
        loc.value = value;
        return loc;
    }

    static StackMapRootLocation callee_saved(int32_t offset, codegen::PReg r,
                                             StackMapValueKind value = StackMapValueKind::GcRef) noexcept {
        StackMapRootLocation loc;
        loc.kind = StackMapRootKind::CalleeSavedReg;
        loc.offset_from_rbp = offset;
        loc.reg = r;
        loc.value = value;
        return loc;
    }

    static StackMapValueKind value_kind_of(const codegen::VReg& v) noexcept {
        return v.is_tagged ? StackMapValueKind::Tagged : StackMapValueKind::GcRef;
    }

    bool operator==(const StackMapRootLocation& other) const noexcept = default;
};

std::ostream& operator<<(std::ostream& os, const StackMapRootLocation& loc);

struct StackMapRecord {
    uint32_t instruction_offset = 0; // Return address offset from function entry
    uint32_t frame_size = 0;         // Total frame size in bytes
    std::vector<StackMapRootLocation> roots;
    uint32_t safepoint_id = 0;

    void add_root(StackMapRootLocation loc) {
        for (const auto& r : roots) {
            if (r.kind == loc.kind && r.offset_from_rbp == loc.offset_from_rbp && r.reg == loc.reg) return;
        }
        roots.push_back(loc);
    }

    bool operator==(const StackMapRecord& other) const noexcept = default;
};

std::ostream& operator<<(std::ostream& os, const StackMapRecord& rec);

struct FunctionStackMap {
    std::string function_name;
    uintptr_t function_address = 0; // Absolute runtime code address (or 0)
    uint32_t code_offset = 0;       // Offset in .text section
    uint32_t code_size = 0;         // Function size in bytes
    std::vector<StackMapRecord> records;
    // The frame's stack slots, its spill slots and its locals (the allocas),
    // as fp-relative offsets [slot_area_lo, slot_area_hi): every word there
    // that a reference live across a GC point is kept in is one of the
    // record's roots at that point (a spill slot, or a word of an
    // `alloca.tagged`; a plain alloca holds none across one), so a word
    // there that the record does not list is dead, and the collector's stack
    // scan does not pin what it names (gc_contract.md 2.5), nor what a
    // frame-slot root names, which the walk updates. Only the optimizing
    // emitters, whose maps are exact, set it; an empty range (the default,
    // the baseline tier, a map encoded before version 2) leaves the whole
    // frame, its roots included, to the conservative scan.
    int32_t slot_area_lo = 0;
    int32_t slot_area_hi = 0;
    // Set by sort_records: lookups then binary-search the records.
    bool records_sorted = false;

    const StackMapRecord* find_record_by_offset(uint32_t call_offset) const noexcept;
    void sort_records();
    const StackMapRecord* find_record_by_ip(uintptr_t return_ip) const noexcept;

    void add_record(StackMapRecord rec) {
        if (records_sorted && !records.empty() &&
            rec.instruction_offset < records.back().instruction_offset) {
            records_sorted = false;
        }
        records.push_back(std::move(rec));
    }
};

class ModuleStackMap {
public:
    ModuleStackMap() = default;

    void add_function(FunctionStackMap fn_map);
    const FunctionStackMap* find_function_by_name(std::string_view name) const noexcept;
    const FunctionStackMap* find_function_by_ip(uintptr_t ip) const noexcept;
    const StackMapRecord* find_record(uintptr_t return_ip) const noexcept;

    void relocate(uintptr_t text_base_address) noexcept;
    void register_function_address(std::string_view name, uintptr_t address, uint32_t code_size = 0) noexcept;

    const std::vector<FunctionStackMap>& functions() const noexcept { return functions_; }
    std::vector<FunctionStackMap>& functions() noexcept { return functions_; }
    size_t size() const noexcept { return functions_.size(); }
    bool empty() const noexcept { return functions_.empty(); }
    void clear() noexcept { functions_.clear(); }

    // An aggregate whose every function's code registers its own maps in the
    // code registry (code_stack_maps.hpp), and which may be added to while
    // other threads walk their stacks: a stack walk resolves frames through
    // the registry only and never reads it.
    void set_indexed_by_code_registry(bool v) noexcept { indexed_by_code_registry_ = v; }
    bool indexed_by_code_registry() const noexcept { return indexed_by_code_registry_; }

private:
    std::vector<FunctionStackMap> functions_;
    bool indexed_by_code_registry_ = false;
};

// Binary serialization format
// Magic: 0x4D435342 ("BSCM")
// Version: 3, compact (varints, each record only what differs from the one
// before it; stack_map.cpp encode_stack_maps has the layout). Versions 1 and
// 2 (fixed-width words, 16 bytes a record and 8 a root; 2 adds the slot
// area) still decode.
constexpr uint32_t STACK_MAP_MAGIC = 0x4D435342;
constexpr uint32_t STACK_MAP_VERSION = 3;

std::vector<uint8_t> encode_stack_maps(const ModuleStackMap& stack_maps);
ModuleStackMap decode_stack_maps(std::span<const uint8_t> data, uintptr_t text_base_address = 0);
bool decode_stack_maps_into(std::span<const uint8_t> data, ModuleStackMap& out, uintptr_t text_base_address = 0);
// The shape of encoded maps without decoding them: how many functions, and
// how many records the first one has. False when the header is not one
// decode_stack_maps accepts.
bool peek_stack_maps(std::span<const uint8_t> data, uint32_t& function_count, uint32_t& first_record_count);

} // namespace brass
