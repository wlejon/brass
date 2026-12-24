#pragma once

// What a tier-2 compile (CodeInstaller::install_tier2) and an OSR entry
// compile (OsrCoordinator, osr_coordinator.cpp) of one program's code share: the optimization
// passes, the engine with the program's symbols, the program's function
// pointers and stubs linked in, and the deopt continuation.

#include <atomic>
#include <brass/codegen/jit_exec.hpp>
#include <brass/mir/module.hpp>
#include <brass/runtime/code_installer.hpp>
#include <brass/target/target.hpp>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace brass::runtime {
class MultiTierPipeline;
class DeoptFrame;
}

namespace brass::runtime::detail {

// The call targets the type feedback of `fn_name` names (at most a
// polymorphic site's), for their bodies to be copied in for speculative
// inlining.
std::vector<std::string> speculated_call_targets(FunctionDispatchTable& table, std::string_view fn_name);

// Gives each program function `copy` declares but does not define a handle
// bound to its definition in `src` (as the program's first call to it
// would), so the copy links to its stub.
void bind_declared_handles(FunctionDispatchTable& table, const Module& copy, const Module& src);

// For clone_callee_closure's declare_only: the callees too large for any
// inlining step of the program's tier-2 passes, which link through their
// stubs. Copied, they would be dropped again (drop_carried_bodies) once the
// inliner had passed them over.
std::function<bool(const Function&)> uninlinable_callees(FunctionDispatchTable& table);

// Drops from `mod` every body the code of `keep` no longer needs: callees
// that can be called through their stubs become external symbols, and
// bodies nothing kept names go. What its guards name, and callees with no
// code of their own on the way (links_through_stub in tier2_link.cpp), keep
// their bodies.
// Nothing is dropped from a program whose pipeline does not run it: its
// copy is the whole module, and each body is that function's code.
void drop_carried_bodies(Module& mod, FunctionDispatchTable& table, std::string_view keep);

// Runs the program's tier-2 passes (MultiTierPipeline::tier2_passes) over
// `mod`, a copy made to compile `target` (a function or an OSR entry), and
// verifies it; false with the verifier's report in `errors`. The other
// bodies the copy carries are dropped once the inliner has used them
// (drop_carried_bodies). `cancel` is looked at after each pass: once it is
// set the rest are not run and it is false.
bool run_tier2_optimization_pipeline(Module& mod, FunctionDispatchTable& table, std::string_view target,
                                     std::string& errors, bool allow_spec_devirt = true,
                                     const std::atomic<bool>* cancel = nullptr);

// An engine for `target` that resolves the runtime's GC and feedback
// symbols, the host's, and the program's own (its data tables).
std::shared_ptr<codegen::JitExecutionEngine> make_tier2_engine(FunctionDispatchTable& table, const Target& target);

// Makes every func_addr of `mod` naming a program function `known` accepts
// yield the program's one address of it, its lazy stub (the address every
// other tier's func_addr yields), so a pointer compares equal whichever
// tier made it.
void canonicalize_function_addresses(Module& mod, const std::function<bool(std::string_view)>& known,
                                     MultiTierPipeline& pipeline, codegen::JitExecutionEngine& jit);

// Makes every coro_create of `mod` naming a lowered coroutine body of the
// program create a frame of the program's descriptor of that body (the
// instruction's extra symbol, bound in `jit`): the frame resumes in the
// body's best tier, as the lower tiers' frames do, whatever the tier-2
// module holds.
void link_coroutine_bodies(Module& mod, FunctionDispatchTable& table, codegen::JitExecutionEngine& jit);

// Links the program functions `mod` names but does not define against
// their stubs: a call reaches whatever code each has.
void link_declared_functions(const Module& mod, FunctionDispatchTable& table, codegen::JitExecutionEngine& jit);

// Whether every program function `mod` names but does not define can be
// called through its stub: it has native code, or a native-to-Tier-0 bridge
// can call it, or it compiles to Tier 1 now. A stub that resolves to none of
// these traps. Tier-1 code is only installed once its callees are callable;
// a function tier 1 rejected reaches tier 2 without that check, so its copy
// makes it here. Unlinkable says why; Pending is a callee compiling on
// another thread, or one tier 1 rejected that has no tier-2 code yet, which
// a later attempt may find done.
enum class DeclaredLink { Linkable, Pending, Unlinkable };
DeclaredLink check_declared_functions(const Module& mod, FunctionDispatchTable& table, std::string& why);

// Registers the deopt continuation of the tier-2 code at `entry`, compiled
// from `compiled_from` for `handle`'s function: a failed guard finishes
// the call in Tier 0 (MultiTierPipeline::resume_after_deopt). `before`, when
// set, runs first on every failure, before the continuation: an OSR entry
// uses it to stop being entered once its speculation is invalid, because the
// continuation runs the loop in a Tier-0 frame nested under the failing code
// and would otherwise re-enter it at the next backedge.
void register_tier2_resumer(FunctionDispatchTable& table, FunctionHandle& handle, void* entry,
                            const Function* compiled_from,
                            std::function<void(const DeoptFrame&)> before = {});

} // namespace brass::runtime::detail
