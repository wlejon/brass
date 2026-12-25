#pragma once

#include <brass/mir/pass_manager.hpp>
#include <brass/mir/loop_opt.hpp>
#include <brass/mir/inliner.hpp>
#include <brass/mir/smt_guard_elim.hpp>
#include <brass/mir/superopt.hpp>
#include <brass/mir/topology_opt.hpp>
#include <brass/mir/hotloop_opt.hpp>
#include <cstddef>
#include <iosfwd>
#include <string>

// The pass catalog: one PassStep factory per optimizer pass, each naming its
// step and wiring its options, statistics and follow-up cleanup. Every
// pipeline (pass_pipeline.hpp, loop_opt.hpp, inliner.hpp, the JIT tiers,
// brass-opt and the fuzzer) is a list of these, so a pass is configured the
// same way wherever it runs.
//
// Factories that take LoopOptOptions read the fields for their pass (and its
// statistics sink); the enable_* switches are the pipeline's business, not
// the factory's. A step whose options ask for cleanup (enable_dce) runs
// scalar_cleanup or eliminate_dead_code on each function it changed.
namespace brass::runtime {
class FeedbackRegistry;
}

namespace brass {

struct GvnPreStats;
struct RangeAnalysisStats;
struct PartialEscapeStats;
struct DemoteStats;
struct WbeStats;

namespace passes {

// True when `forced` or `fn` or its module allows FP reassociation.
bool fp_reassociation_allowed(const Function& fn, bool forced) noexcept;

// --- Scalar and CFG passes ---------------------------------------------
PassStep sroa(std::string name = "sroa", FunctionFilter filter = FunctionFilter::All);
PassStep gvn(FunctionFilter filter = FunctionFilter::NonWrapper);
PassStep gvn_pre(GvnPreStats* stats = nullptr, FunctionFilter filter = FunctionFilter::NonWrapper);
PassStep sccp(bool guard_elim = true, FunctionFilter filter = FunctionFilter::NonWrapper);
// GVN again once the first round's folds have reshaped the blocks: a test
// below a branch that asked the same thing, a check a removed join was
// hiding. Where it finds something, SCCP and the CFG cleanup follow.
PassStep gvn_follow_up(bool guard_elim = true, FunctionFilter filter = FunctionFilter::NonWrapper);
PassStep cfg_simplify(std::string name = "cfg_simplify", FunctionFilter filter = FunctionFilter::NonWrapper);
// Gated by options.profile_data (hot loops only) when a profile is given;
// `cfg_follow_up` runs CFG simplification on each function it changed.
PassStep loop_unswitch(const LoopOptOptions& options, bool cfg_follow_up, std::string name = "loop_unswitch");
PassStep jump_threading(const LoopOptOptions& options, bool cfg_follow_up, std::string name = "jump_threading");
// Range-analysis bounds-check elimination with implied-check folding.
PassStep bce(std::string name, bool dump_stats, RangeAnalysisStats* stats, bool cleanup_follow_up,
             FunctionFilter filter = FunctionFilter::All);
PassStep allocation_sinking(PartialEscapeStats* stats, FunctionFilter filter, bool cfg_follow_up);
PassStep dce(std::string name = "dce", FunctionFilter filter = FunctionFilter::LoopEligible);
PassStep split_critical_edges();
PassStep split_branch_conditions();
// A counted loop's element stored on one iteration and loaded on the next,
// carried in a header parameter (carry_stored_element.hpp).
PassStep carry_stored_elements();
PassStep reassociate_loop_minmax();
PassStep unbox_double_params();
// Every function: the integer path of each remaining `frem` call
// (float_rem_inline.hpp).
PassStep float_rem_inline();
// Every function: a sine and a cosine of one value as one call
// (sincos_fuse.hpp).
PassStep sincos_fuse();
// Every function: a pure computation only one outgoing edge needs moves to
// that edge (code_sinking.hpp).
PassStep code_sinking();
// Every function: a reference's untagged address is carried through a join
// to the read after it (untag_reuse.hpp).
PassStep untag_reuse();
PassStep fp_load();
// Every function: a float division by a power of two as the multiplication
// by its reciprocal (fdiv_pow2.hpp).
PassStep fdiv_pow2();
PassStep smt_guard_elim(const SmtGuardElimOptions& opts = {}, size_t max_func_insts = 2000,
                        FunctionFilter filter = FunctionFilter::NonWrapper);
PassStep mir_superopt(const SuperoptOptions& opts = {}, size_t max_func_insts = 1200,
                      FunctionFilter filter = FunctionFilter::NonWrapper);
PassStep topology_opt(std::string name = "topology_opt", const TopologyOptOptions& opts = {},
                      FunctionFilter filter = FunctionFilter::NonWrapper);
PassStep hotloop_opt(std::string name = "hotloop_opt", const HotloopOptOptions& opts = {},
                     FunctionFilter filter = FunctionFilter::NonWrapper);
PassStep write_barrier_elim(bool dump_stats = false, std::ostream* report = nullptr, WbeStats* stats = nullptr);

// --- Loop passes (FunctionFilter::LoopEligible) -------------------------
PassStep f64_demote(DemoteStats* stats);
PassStep select_opt(std::string name = "select_opt");
// LICM and the scalar cleanups iterated to a fixed point.
PassStep loop_cleanup(const LoopOptOptions& options);
PassStep loop_tile(const LoopOptOptions& options);
PassStep loop_distribution(const LoopOptOptions& options);
PassStep loop_fusion(const LoopOptOptions& options);
PassStep array_contraction(const LoopOptOptions& options);
PassStep parallel_loops(const LoopOptOptions& options);
// f64 sums of integers run in an i64 while that is exact (exact_sum.hpp).
PassStep exact_sum(const LoopOptOptions& options);
// Integer sums over 32-bit elements in vector lanes (sum_vectorize.hpp).
PassStep sum_vectorize(const LoopOptOptions& options);
PassStep slp_vectorize(const LoopOptOptions& options);
PassStep loop_vectorize(const LoopOptOptions& options);
PassStep fma(const LoopOptOptions& options);
// Gated by options.profile_data (loops hot enough to unroll) when given.
PassStep loop_unroll(const LoopOptOptions& options);
// Induction-variable strength reduction. It rewrites indexed accesses into
// a form the vectorizer does not match, so pipelines run it after the
// vectorizer. The loop pipeline runs it on each side of the unroller: before
// it, so the unrolled copies share one scaled variable per access; after
// it, for the loops only unrolling exposed.
PassStep ivsr(const LoopOptOptions& options, std::string name = "ivsr");

// --- Module passes ------------------------------------------------------
// Rewrites every patchable_call to a direct call (see InlinerOptions).
PassStep devirtualize();
// Feedback-driven devirtualization and inlining from the default program's
// FeedbackRegistry.
PassStep speculative_devirtualization(size_t max_callee_instruction_count = 120);
// The same from `registry` (one program's type feedback), which must outlive
// every run of the step.
PassStep speculative_devirtualization(const runtime::FeedbackRegistry& registry,
                                      size_t max_callee_instruction_count = 120);
// Bottom-up inlining. Never devirtualizes: a pipeline that wants that runs
// devirtualize() as its own step.
PassStep inline_calls(const InlinerOptions& options);

} // namespace passes
} // namespace brass
