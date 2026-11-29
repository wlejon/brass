// The parallel runtime's entry points under their C names. bronze's shared
// runtime exports exactly these (bronze_abi_functions.h). Nothing in brass
// refers to them (it uses the brass::runtime functions they forward to), and
// they are an object of their own, so an executable linking both bronze's DLL
// and brass.lib pulls at most one definition of each.

#include <brass/runtime/parallel_runtime.hpp>

namespace rt = brass::runtime;

extern "C" {

void brass_parallel_for(
    uint64_t trip_count,
    uint64_t grain_size,
    rt::ParallelKernelFn kernel,
    void* context,
    rt::ReductionKind reduction,
    void* red_target
) {
    rt::parallel_for_entry(trip_count, grain_size, kernel, context, reduction, red_target);
}

void brass_parallel_reduce_i64(int64_t val) { rt::parallel_reduce_i64(val); }
void brass_parallel_reduce_f64(double val) { rt::parallel_reduce_f64(val); }
void* brass_parallel_alloc_context(uint64_t bytes) { return rt::parallel_alloc_context(bytes); }
void brass_parallel_free_context(void* ptr) { rt::parallel_free_context(ptr); }

}
