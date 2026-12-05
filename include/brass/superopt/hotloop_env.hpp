#pragma once

#include <brass/mir/function.hpp>
#include <brass/mir/module.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace brass::superopt {

inline constexpr size_t kHotloopFeatureDim = 64;

enum class HotloopAbiKind : uint8_t {
    PtrU8LenToI64,       // (u8* p, i64 n) -> i64
    PtrU32LenToU32,      // (u32* p, i64 n) -> u32
    I32I32ToI32,         // (i32 n, i32 k) -> i32
    PtrI32LenI32ToI32,   // (i32* p, i64 n, i32 sh) -> i32
    PtrI32LenToI32,      // (i32* p, i64 n) -> i32
    PtrI32PtrI32LenToI32,// (i32* a, i32* b, i64 n) -> i32
    PtrU8LenToI32,       // (u8* p, i64 n) -> i32
    PtrU8LenToU32,       // (u8* p, i64 n) -> u32
    PtrI64LenToI64,      // (i64* p, i64 n) -> i64
    PtrF32LenToF32,      // (f32* p, i64 n) -> f32
    GenericInterpreter   // Arbitrary MIR signature (timed/verified via interpreter or generic invoke)
};

struct HotloopSpec {
    std::string name;
    std::string source_origin; // e.g. "builtin", "bronze:crypto_noble.mjs"
    HotloopAbiKind abi = HotloopAbiKind::GenericInterpreter;
    std::unique_ptr<Module> module;
    std::string fn_name;
    uint64_t structural_hash = 0;

    const Function* function() const noexcept {
        return module ? module->get_function(fn_name) : nullptr;
    }
    Function* function() noexcept {
        return module ? module->get_function(fn_name) : nullptr;
    }
};

// Extract a 64-dim normalized structural & dataflow feature vector from a MIR hotloop function.
std::array<float, kHotloopFeatureDim> extract_hotloop_features(const Function& fn);

// Compute a deterministic 64-bit structural hash of a MIR function (for deduplicating search states).
uint64_t canonical_mir_hash(const Function& fn);

// Infer HotloopAbiKind from a MIR function signature.
HotloopAbiKind infer_hotloop_abi(const Function& fn);

// Extract loop-bearing functions from a parsed MIR module into standalone HotloopSpec entries.
std::vector<HotloopSpec> extract_hotloops_from_module(const Module& mod, std::string_view origin);

} // namespace brass::superopt
