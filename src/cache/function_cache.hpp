#pragma once

// Per-function codegen cache codec (key computation + EmittedFunction
// serialization) for ModuleCompiler::compile using brass::cache::ArtifactCache.

#include <brass/cache/artifact_cache.hpp>
#include <brass/mir/loop_distribution.hpp>
#include <brass/mir/module.hpp>
#include "object/function_codegen.hpp"

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace brass::cache {

// Per-function symbol remap table shared between cache key computation and
// artifact encode/decode so identical functions across distinct module graphs
// (e.g. page vs Workers) share a single compiled cache entry.
struct FunctionCacheMapping {
    std::string wrap_callee;
    std::string wb_stub;
    std::vector<std::string> syms;
};

// Computes a content-addressed key for `fn` under `cfg` and `mod`.
// Returns an invalid CacheKey when `fn` must bypass the cache (e.g. deopt
// stress, function dumps, or BRASS_BLOCK_MAP diagnostics).
CacheKey compute_function_cache_key(
    const Module& mod,
    const Function& fn,
    const object::detail::FunctionCodegenConfig& raw_cfg,
    const PureLeafFunctions* pure_leaves,
    FunctionCacheMapping* out_mapping = nullptr);

// Encodes `emitted` into a self-contained byte blob (normalizing function-local
// and module-local symbols to placeholders via `mapping`).
std::vector<uint8_t> encode_emitted_function(
    const object::detail::EmittedFunction& emitted,
    const DebugContext& src_debug,
    std::string_view fn_name,
    const FunctionCacheMapping& mapping);

// Decodes a cached blob back into an EmittedFunction specialized for `fn_name`
// and `mapping` (carrying local debug tables for place_function to remap).
std::optional<object::detail::EmittedFunction> decode_emitted_function(
    std::span<const uint8_t> bytes,
    const CallingConvention& cc,
    std::string_view fn_name,
    const FunctionCacheMapping& mapping);

} // namespace brass::cache
