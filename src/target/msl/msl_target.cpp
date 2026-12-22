#include "msl_isel.hpp"
#include <brass/mir/module.hpp>
#include <sstream>
#include <string_view>

namespace brass::target {

namespace {

std::string msl_preamble(bool needs_bf16, bool needs_sdot4, bool needs_atom_f32,
                         bool needs_atom_cas, bool uses_coopmat) {
    std::ostringstream ss;
    ss << "#include <metal_stdlib>\n";
    if (uses_coopmat) ss << "#include <metal_simdgroup_matrix>\n";
    ss << "using namespace metal;\n\n";
    if (needs_bf16) {
        ss << "inline int32_t _brass_f32_to_bf16(float x) {\n"
           << "    uint32_t u = as_type<uint32_t>(x);\n"
           << "    uint32_t hi = u >> 16;\n"
           << "    uint32_t rnd = (u + 0x7FFFu + (hi & 1u)) >> 16;\n"
           << "    bool is_nan = ((u & 0x7F800000u) == 0x7F800000u) && ((u & 0x007FFFFFu) != 0u);\n"
           << "    return as_type<int32_t>(is_nan ? (hi | 0x40u) : rnd);\n"
           << "}\n\n";
    }
    if (needs_sdot4) {
        ss << "inline int32_t _brass_sdot4(int32_t a, int32_t b, int32_t acc) {\n"
           << "    char4 va = as_type<char4>(a);\n"
           << "    char4 vb = as_type<char4>(b);\n"
           << "    return static_cast<int32_t>(va.x) * static_cast<int32_t>(vb.x) +\n"
           << "           static_cast<int32_t>(va.y) * static_cast<int32_t>(vb.y) +\n"
           << "           static_cast<int32_t>(va.z) * static_cast<int32_t>(vb.z) +\n"
           << "           static_cast<int32_t>(va.w) * static_cast<int32_t>(vb.w) + acc;\n"
           << "}\n\n";
    }
    if (needs_atom_f32) {
        for (const char* sp : {"device", "threadgroup"}) {
            // Metal 3 adds floats in device memory itself. Retrying a
            // compare-exchange, thousands of threads adding to one cell mostly
            // undo each other, which is over ten times slower.
            const bool native = std::string_view(sp) == "device";
            ss << "inline float _brass_atom_add_f32(" << sp << " atomic_uint* p, float val) {\n";
            if (native) {
                ss << "#if __METAL_VERSION__ >= 300\n"
                   << "    return atomic_fetch_add_explicit(reinterpret_cast<device atomic_float*>(p), val, "
                   << "memory_order_relaxed);\n"
                   << "#else\n";
            }
            ss << "    uint32_t old = atomic_load_explicit(p, memory_order_relaxed);\n"
               << "    while (!atomic_compare_exchange_weak_explicit(p, &old, "
               << "as_type<uint32_t>(as_type<float>(old) + val), memory_order_relaxed, memory_order_relaxed)) {}\n"
               << "    return as_type<float>(old);\n"
               << (native ? "#endif\n" : "")
               << "}\n\n";
        }
    }
    if (needs_atom_cas) {
        for (const char* sp : {"device", "threadgroup"}) {
            ss << "inline int32_t _brass_atom_cas_i32(" << sp << " atomic_int* p, int32_t cmp, int32_t val) {\n"
               << "    int32_t expected = cmp;\n"
               << "    while (!atomic_compare_exchange_weak_explicit(p, &expected, val, "
               << "memory_order_relaxed, memory_order_relaxed) && expected == cmp) {}\n"
               << "    return expected;\n"
               << "}\n\n";
        }
    }
    return ss.str();
}

} // namespace

MslKernel MslTarget::compile(const Function& fn, const MslOptions& opts) {
    msl::MslEmitter::KernelResult lowered = msl::MslEmitter::lower(fn, opts);
    MslKernel k;
    k.entry_name = std::string(fn.name());
    k.num_buffers = lowered.num_buffers;
    k.scalar_param_offsets = std::move(lowered.scalar_param_offsets);
    k.scalar_params_bytes = lowered.scalar_params_bytes;
    k.workgroup_x = opts.workgroup_x;
    k.workgroup_y = opts.workgroup_y;
    k.workgroup_z = opts.workgroup_z;
    k.uses_shared_memory = lowered.uses_shared_memory;
    k.shared_memory_bytes = lowered.shared_memory_bytes;
    k.source = msl_preamble(lowered.needs_bf16_helper, lowered.needs_sdot4_helper,
                            lowered.needs_atom_f32_helper, lowered.needs_atom_cas_helper,
                            lowered.uses_coopmat) +
               lowered.params_struct_code +
               (lowered.params_struct_code.empty() ? "" : "\n") +
               lowered.function_code;
    return k;
}

std::string MslTarget::compile_module(const Module& mod, const MslOptions& opts) {
    std::vector<msl::MslEmitter::KernelResult> kernels;
    bool needs_bf16 = false;
    bool needs_sdot4 = false;
    bool needs_atom_f32 = false;
    bool needs_atom_cas = false;
    bool uses_coopmat = false;
    for (const auto* fn : mod.functions()) {
        if (!fn || fn->blocks().empty()) continue;
        auto kr = msl::MslEmitter::lower(*fn, opts);
        needs_bf16 |= kr.needs_bf16_helper;
        needs_sdot4 |= kr.needs_sdot4_helper;
        needs_atom_f32 |= kr.needs_atom_f32_helper;
        needs_atom_cas |= kr.needs_atom_cas_helper;
        uses_coopmat |= kr.uses_coopmat;
        kernels.push_back(std::move(kr));
    }
    std::ostringstream ss;
    ss << msl_preamble(needs_bf16, needs_sdot4, needs_atom_f32, needs_atom_cas, uses_coopmat);
    for (size_t i = 0; i < kernels.size(); ++i) {
        if (i) ss << "\n";
        if (!kernels[i].params_struct_code.empty()) {
            ss << kernels[i].params_struct_code << "\n";
        }
        ss << kernels[i].function_code;
    }
    return ss.str();
}

} // namespace brass::target
