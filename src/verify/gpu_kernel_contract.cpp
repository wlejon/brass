#include <brass/verify/gpu_kernel_prover.hpp>

#include <algorithm>
#include <sstream>

namespace brass::verify {

namespace {

bool fail_contract(std::string* err_out, const std::string& msg) {
    if (err_out) *err_out = msg;
    return false;
}

uint64_t prover_last_axis_cap(uint64_t other_axes_max_prod, uint32_t scale, uint32_t elem_offset, uint64_t axis_cap) {
    uint64_t s = std::max<uint64_t>(1, scale);
    uint64_t off = std::min<uint64_t>(elem_offset, kMaxProverDim1D);
    uint64_t avail = kMaxProverDim1D - off;
    uint64_t denom = (other_axes_max_prod > UINT64_MAX / s) ? UINT64_MAX : (other_axes_max_prod * s);
    uint64_t fit = denom ? (avail / denom) : 0ULL;
    return std::min<uint64_t>(axis_cap / s, fit);
}

} // namespace

GpuProverOptions GpuKernelContract::to_prover_options(
    uint32_t loop_unroll_bound,
    uint32_t max_sat_conflicts) const {
    GpuProverOptions opts;
    opts.stage = stage;
    opts.local_size_x = std::max(1u, local_size_x);
    opts.local_size_y = std::max(1u, local_size_y);
    opts.local_size_z = std::max(1u, local_size_z);
    opts.loop_unroll_bound = loop_unroll_bound;
    opts.max_sat_conflicts = max_sat_conflicts;
    opts.buffers = buffers;
    opts.param_constraints = param_constraints;
    return opts;
}

bool validate_gpu_dispatch_contract(
    const GpuKernelContract& contract,
    std::span<const GpuDispatchArg> args,
    std::string* err_out,
    bool enforce_per_axis_prover_caps) {
    for (const auto& c : contract.param_constraints) {
        if (c.param_index >= args.size() || args[c.param_index].is_buffer) {
            std::ostringstream oss;
            oss << "Parameter constraint refers to missing or buffer param " << c.param_index;
            return fail_contract(err_out, oss.str());
        }
        const uint64_t val = args[c.param_index].value;
        if (c.min_val > 0 && val < c.min_val) {
            std::ostringstream oss;
            oss << "Param " << c.param_index << " value " << val << " < min " << c.min_val;
            return fail_contract(err_out, oss.str());
        }
        if (c.max_val > 0 && val > c.max_val) {
            std::ostringstream oss;
            oss << "Param " << c.param_index << " value " << val << " > max " << c.max_val;
            return fail_contract(err_out, oss.str());
        }
        if (c.rhs_param_index != UINT32_MAX) {
            if (c.rhs_param_index >= args.size() || args[c.rhs_param_index].is_buffer) {
                std::ostringstream oss;
                oss << "Param constraint rhs " << c.rhs_param_index << " invalid";
                return fail_contract(err_out, oss.str());
            }
            if (val > args[c.rhs_param_index].value) {
                std::ostringstream oss;
                oss << "Param " << c.param_index << " (" << val << ") > param "
                    << c.rhs_param_index << " (" << args[c.rhs_param_index].value << ")";
                return fail_contract(err_out, oss.str());
            }
        }
        if (c.divisor_param != UINT32_MAX) {
            if (c.divisor_param >= args.size() || args[c.divisor_param].is_buffer) {
                std::ostringstream oss;
                oss << "Param divisor " << c.divisor_param << " invalid";
                return fail_contract(err_out, oss.str());
            }
            const uint64_t div = args[c.divisor_param].value;
            if (div == 0 || (val % div) != 0) {
                std::ostringstream oss;
                oss << "Param " << c.param_index << " (" << val << ") not divisible by param "
                    << c.divisor_param << " (" << div << ")";
                return fail_contract(err_out, oss.str());
            }
        }
        if (c.divisor_const > 1 && (val % c.divisor_const) != 0) {
            std::ostringstream oss;
            oss << "Param " << c.param_index << " (" << val << ") not divisible by " << c.divisor_const;
            return fail_contract(err_out, oss.str());
        }
    }

    for (const auto& b : contract.buffers) {
        if (b.param_index >= args.size() || !args[b.param_index].is_buffer) {
            std::ostringstream oss;
            oss << "Buffer contract refers to missing or scalar param " << b.param_index;
            return fail_contract(err_out, oss.str());
        }
        const GpuDispatchArg& barg = args[b.param_index];
        if (barg.device_addr != 0 && b.base_alignment > 1 &&
            (barg.device_addr % b.base_alignment) != 0) {
            std::ostringstream oss;
            oss << "Buffer param " << b.param_index << " address 0x" << std::hex << barg.device_addr
                << std::dec << " misaligned for " << b.base_alignment << " bytes";
            return fail_contract(err_out, oss.str());
        }

        uint64_t req_bytes = 0;
        if (b.static_byte_size > 0) {
            req_bytes = b.static_byte_size;
        } else {
            uint64_t dim_vals[3] = {0, 0, 0};
            uint32_t ndims = 0;
            const int32_t raw[3] = {b.length_param_index, b.length_param_index2, b.length_param_index3};
            for (int32_t idx : raw) {
                if (idx >= 0) {
                    const uint32_t uidx = static_cast<uint32_t>(idx);
                    if (uidx >= args.size() || args[uidx].is_buffer) {
                        std::ostringstream oss;
                        oss << "Buffer " << b.param_index << " length param " << idx << " invalid";
                        return fail_contract(err_out, oss.str());
                    }
                    dim_vals[ndims++] = args[uidx].value;
                }
            }
            if (ndims == 0) {
                std::ostringstream oss;
                oss << "Buffer " << b.param_index << " has neither static size nor dimension params";
                return fail_contract(err_out, oss.str());
            }

            if (enforce_per_axis_prover_caps) {
                if (ndims == 1) {
                    uint64_t hi = prover_last_axis_cap(1, b.elem_scale, b.elem_offset, kMaxProverDim1D);
                    if (dim_vals[0] > hi) return fail_contract(err_out, "Buffer 1D dimension exceeds prover cap");
                } else if (ndims == 2) {
                    uint64_t hi1 = prover_last_axis_cap(kMaxProverDim2D, b.elem_scale, b.elem_offset, kMaxProverDim2D);
                    if (dim_vals[0] > kMaxProverDim2D || dim_vals[1] > hi1) {
                        return fail_contract(err_out, "Buffer 2D dimension exceeds prover cap");
                    }
                } else {
                    uint64_t hi2 = prover_last_axis_cap(
                        kMaxProverDim3D * kMaxProverDim3D, b.elem_scale, b.elem_offset, kMaxProverDim3D);
                    if (dim_vals[0] > kMaxProverDim3D || dim_vals[1] > kMaxProverDim3D || dim_vals[2] > hi2) {
                        return fail_contract(err_out, "Buffer 3D dimension exceeds prover cap");
                    }
                }
            }

            uint64_t prod = 1;
            for (uint32_t i = 0; i < ndims; ++i) {
                if (dim_vals[i] > 0 && prod > UINT64_MAX / dim_vals[i]) {
                    return fail_contract(err_out, "Buffer dimension product overflow");
                }
                prod *= dim_vals[i];
            }
            const uint64_t scale = std::max<uint64_t>(1, b.elem_scale);
            if (prod > UINT64_MAX / scale) {
                return fail_contract(err_out, "Buffer scaled element count overflow");
            }
            const uint64_t scaled = prod * scale;
            if (scaled > UINT64_MAX - b.elem_offset) {
                return fail_contract(err_out, "Buffer element count + offset overflow");
            }
            const uint64_t elems = scaled + b.elem_offset;
            if (elems > kMaxProverDim1D) {
                std::ostringstream oss;
                oss << "Buffer " << b.param_index << " element count " << elems
                    << " exceeds prover safe 30-bit cap " << kMaxProverDim1D;
                return fail_contract(err_out, oss.str());
            }
            const uint64_t eb = std::max<uint64_t>(1, b.elem_bytes);
            if (elems > UINT64_MAX / eb) {
                return fail_contract(err_out, "Buffer byte size overflow");
            }
            req_bytes = elems * eb;
        }

        if (barg.value < req_bytes) {
            std::ostringstream oss;
            oss << "Buffer param " << b.param_index << " byte size " << barg.value
                << " < required " << req_bytes;
            return fail_contract(err_out, oss.str());
        }
    }

    return true;
}

} // namespace brass::verify
