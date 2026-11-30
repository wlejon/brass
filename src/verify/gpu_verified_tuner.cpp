#include <brass/verify/gpu_verified_tuner.hpp>

#include <brass/core/diagnostics.hpp>
#include <brass/mir/block.hpp>
#include <brass/mir/cross_module.hpp>
#include <brass/mir/gpu_portability.hpp>
#include <brass/mir/instruction.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/target/spirv/spirv_binary_reader.hpp>

#include <limits>

namespace brass::verify {

namespace {

double default_gpu_cost(const Function& fn, const target::SpirvKernel& spv) {
    double mem_ops = 0.0;
    double div_ops = 0.0;
    double total_insts = 0.0;
    for (const BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (const Instruction* inst : *bb) {
            if (!inst) continue;
            total_insts += 1.0;
            const Opcode op = inst->opcode();
            if (op == Opcode::load || op == Opcode::vload || op == Opcode::load_indexed ||
                op == Opcode::store || op == Opcode::vstore || op == Opcode::store_indexed) {
                mem_ops += 1.0;
            } else if (op == Opcode::udiv || op == Opcode::sdiv || op == Opcode::umod || op == Opcode::smod) {
                div_ops += 1.0;
            }
        }
    }
    return 10.0 * mem_ops + 15.0 * div_ops + total_insts + 0.05 * static_cast<double>(spv.words.size());
}

} // namespace

GpuTuneResult tune_gpu_kernel_verified(
    const Function& ref_fn,
    const GpuKernelContract& contract,
    std::span<const GpuTuneCandidate> candidates,
    const GpuTuneOptions& opts,
    GpuTuneCostFn cost_fn) {
    GpuTuneResult out;
    if (!ref_fn.parent()) return out;

    double best_score = std::numeric_limits<double>::infinity();
    const GpuProverOptions popts = contract.to_prover_options(opts.loop_unroll_bound, opts.max_sat_conflicts);

    for (size_t i = 0; i < candidates.size(); ++i) {
        const GpuTuneCandidate& cand = candidates[i];
        GpuTuneCandidateReport rep;
        rep.name = cand.name;

        Module cand_mod("tuned_candidate");
        CrossModuleLinkResult clr = import_function_into_module(cand_mod, *ref_fn.parent(), ref_fn.name());
        if (!clr.ok || !clr.imported) {
            rep.reject_reason = clr.diagnostic.empty() ? "failed to clone reference MIR function" : clr.diagnostic;
            out.reports.push_back(std::move(rep));
            continue;
        }
        Function* cand_fn = clr.imported;

        if (cand.custom_transform) {
            (void)cand.custom_transform(*cand_fn, cand_mod);
        }
        GpuOptOptions opt_opts = cand.opt_opts;
        if (!opt_opts.contract) opt_opts.contract = &contract;
        optimize_gpu_function(*cand_fn, cand_mod, opt_opts);
        cand_fn->rebuild_cfg_predecessors();

        DiagnosticReporter mir_diag;
        if (!verify_function(*cand_fn, &mir_diag)) {
            rep.reject_reason = "MIR verification failed: " + mir_diag.format_all();
            out.reports.push_back(std::move(rep));
            continue;
        }

        DiagnosticReporter port_diag;
        rep.portable_ok = verify_gpu_portability(*cand_fn, {}, &port_diag);
        if (!rep.portable_ok) {
            rep.reject_reason = "GPU portability failed: " + port_diag.format_all();
            out.reports.push_back(std::move(rep));
            continue;
        }

        target::SpirvOptions spv_opts = opts.spirv_opts;
        spv_opts.stage = target::SpirvStage::Compute;
        if (spv_opts.local_size_x == 1 && contract.local_size_x > 1) {
            spv_opts.local_size_x = contract.local_size_x;
            spv_opts.local_size_y = contract.local_size_y;
            spv_opts.local_size_z = contract.local_size_z;
        }
        target::SpirvKernel spv = target::SpirvTarget::compile(*cand_fn, spv_opts);
        if (spv.words.empty()) {
            rep.reject_reason = "SPIR-V compilation produced empty binary";
            out.reports.push_back(std::move(rep));
            continue;
        }

        spirv::Module spv_mod;
        std::string parse_err;
        if (!spirv::parse_binary(spv.words, spv_mod, &parse_err)) {
            rep.reject_reason = "SPIR-V parse failed: " + parse_err;
            out.reports.push_back(std::move(rep));
            continue;
        }

        const auto audit = brass::verify::prove_spirv_shader_safety(spv_mod);
        const auto mem = verify_spirv_memory_safety(spv_mod, popts);
        const auto bar = verify_spirv_barrier_uniformity(spv_mod, popts);
        rep.memory_safe = mem.is_safe() && audit.structural_ok && audit.shared_bounds_ok;
        rep.barrier_uniform = bar.is_uniform() && audit.barriers_uniform;
        if (!rep.memory_safe || !rep.barrier_uniform) {
            rep.reject_reason = !mem.diagnostic.empty()
                ? mem.diagnostic
                : (!bar.diagnostic.empty() ? bar.diagnostic
                                           : (mem.violations.empty() ? "failed static/SMT SPIR-V safety check"
                                                                     : mem.violations.front().description));
            out.reports.push_back(std::move(rep));
            continue;
        }

        if (opts.check_mir_equivalence) {
            const EquivResult eq = verify_mir_equivalence(ref_fn, *cand_fn, opts.equiv_opts);
            rep.equiv_ok = eq.is_equivalent();
            if (!rep.equiv_ok) {
                rep.reject_reason = eq.diagnostic.empty() ? "MIR equivalence check failed" : eq.diagnostic;
                out.reports.push_back(std::move(rep));
                continue;
            }
        }

        rep.receipt = issue_gpu_proof_receipt(spv.words, contract, mem, bar, HardeningTier::PureSmtZeroOverhead, 0);
        rep.cost = cost_fn ? cost_fn(*cand_fn, spv) : default_gpu_cost(*cand_fn, spv);
        rep.accepted = true;

        if (!out.found || rep.cost < best_score) {
            best_score = rep.cost;
            out.found = true;
            out.best_index = i;
            out.best_name = cand.name;
            out.best_cost = rep.cost;
            out.best_spirv = std::move(spv);
            out.best_receipt = rep.receipt;
        }
        out.reports.push_back(std::move(rep));
    }

    return out;
}

} // namespace brass::verify
