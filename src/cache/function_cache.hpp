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

// Computes a content-addressed key for `fn` under `cfg` and `mod`.
// Returns an invalid CacheKey when `fn` must bypass the cache (e.g. deopt
// stress, function dumps, or BRASS_BLOCK_MAP diagnostics).
// When `fn` is a `__wrapper_<X>` ABI wrapper, `*out_wrap_callee` (if non-null)
// receives `<X>` so identical wrappers across distinct callees share one entry.
CacheKey compute_function_cache_key(
    const Module& mod,
    const Function& fn,
    const object::detail::FunctionCodegenConfig& raw_cfg,
    const PureLeafFunctions* pure_leaves,
    std::string* out_wrap_callee = nullptr);

// Encodes `emitted` into a self-contained byte blob (normalizing `fn_name` and
// `wrap_callee` to placeholders and capturing function-local debug tables).
std::vector<uint8_t> encode_emitted_function(
    const object::detail::EmittedFunction& emitted,
    const DebugContext& src_debug,
    std::string_view fn_name,
    std::string_view wrap_callee);

// Decodes a cached blob back into an EmittedFunction specialized for `fn_name`
// and `wrap_callee` (carrying local debug tables for place_function to remap).
std::optional<object::detail::EmittedFunction> decode_emitted_function(
    std::span<const uint8_t> bytes,
    const CallingConvention& cc,
    std::string_view fn_name,
    std::string_view wrap_callee);

} // namespace brass::cache
