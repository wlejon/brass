#include <brass/verify/pipeline_tv.hpp>
#include <brass/verify/arm64_lir_equiv.hpp>
#include <brass/verify/regalloc_verify.hpp>
#include <brass/codegen/emit_context.hpp>
#include <brass/codegen/linear_scan.hpp>
#include <brass/codegen/live_range.hpp>
#include <brass/core/env.hpp>
#include <brass/mir/loop_opt.hpp>
#include <brass/mir/printer.hpp>
#include <brass/target/aarch64/aarch64_emit.hpp>
#include <brass/target/aarch64/aarch64_isel.hpp>
#include <brass/target/x64/x64_isel.hpp>
#include <cstring>
#include <memory>
#include <sstream>
#include <unordered_map>

namespace brass::verify {

namespace {

void record_failure(PipelineTvReport& report, const PassTvRecord& rec) {
    report.ok = false;
    if (report.first_failure_pass.empty()) {
        report.first_failure_pass = rec.pass_name;
        report.first_failure_function = rec.function_name;
        report.first_failure_diagnostic = rec.diagnostic;
    }
}

std::vector<std::pair<std::string, uint64_t>> extract_counterexample_args(
    const Function& fn,
    const std::vector<RuntimeValue>& cex
) {
    std::vector<std::pair<std::string, uint64_t>> out;
    out.reserve(cex.size());
    const BasicBlock* entry = fn.entry_block();
    for (size_t i = 0; i < cex.size(); ++i) {
        std::string pname;
        if (entry && i < entry->param_count() && entry->param(i)) {
            pname = "%v" + std::to_string(entry->param(i)->id());
        } else {
            pname = "arg" + std::to_string(i);
        }
        uint64_t val = cex[i].as_u64();
        if (cex[i].is_vector()) {
            std::memcpy(&val, cex[i].vec_bytes(), sizeof(uint64_t));
        }
        out.emplace_back(std::move(pname), val);
    }
    return out;
}

// Exact O(V+E) 3-color DFS cycle detection across the function's CFG.
bool has_loop_backedge(const Function& fn) {
    const auto& blocks = fn.blocks();
    const size_t n = blocks.size();
    if (n == 0) return false;

    std::unordered_map<const BasicBlock*, size_t> idx;
    idx.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (blocks[i]) idx.emplace(blocks[i], i);
    }

    // 0 = unvisited, 1 = on DFS stack, 2 = finished
    std::vector<uint8_t> color(n, 0);
    struct Frame {
        size_t node = 0;
        SuccessorList succs;
        size_t next = 0;
    };
    std::vector<Frame> stack;

    for (size_t start = 0; start < n; ++start) {
        if (color[start] != 0 || !blocks[start]) continue;
        color[start] = 1;
        stack.push_back(Frame{start, blocks[start]->successors(), 0});
        while (!stack.empty()) {
            Frame& top = stack.back();
            if (top.next >= top.succs.size()) {
                color[top.node] = 2;
                stack.pop_back();
                continue;
            }
            BasicBlock* succ = top.succs[top.next++];
            if (!succ) continue;
            auto it = idx.find(succ);
            if (it == idx.end()) continue;
            const size_t v = it->second;
            if (color[v] == 1) return true;
            if (color[v] == 0) {
                color[v] = 1;
                stack.push_back(Frame{v, blocks[v]->successors(), 0});
            }
        }
    }
    return false;
}

// Textual equality PLUS bit-exact float constant comparison (since MIR printing
// renders all NaN payloads/signs identically as "nan").
bool functions_structurally_identical(const Function& a, const Function& b) {
    if (a.blocks().size() != b.blocks().size()) return false;
    if (to_string(a) != to_string(b)) return false;

    for (size_t bi = 0; bi < a.blocks().size(); ++bi) {
        const BasicBlock* bba = a.blocks()[bi];
        const BasicBlock* bbb = b.blocks()[bi];
        if (!bba || !bbb || bba->instruction_count() != bbb->instruction_count()) return false;
        auto ita = bba->begin();
        auto itb = bbb->begin();
        for (; ita != bba->end() && itb != bbb->end(); ++ita, ++itb) {
            const Instruction* ia = *ita;
            const Instruction* ib = *itb;
            if (!ia || !ib || ia->opcode() != ib->opcode()) return false;
            if (ia->opcode() == Opcode::fconst_f64) {
                if (ia->imm_i64() != ib->imm_i64()) return false;
            }
        }
    }
    return true;
}

CertifiedMirEquivOptions effective_cert_opts(const PipelineTvOptions& opts) {
    CertifiedMirEquivOptions copts = opts.cert_opts;
    if (opts.verify_certificates) {
        copts.retain_sat_proof = true;
        copts.prefer_lrat_only = true;
    }
    return copts;
}

std::unique_ptr<codegen::LirFunction> clone_lir_function_for_tv(const codegen::LirFunction& fn) {
    auto copy = std::make_unique<codegen::LirFunction>();
    copy->name = fn.name;
    copy->return_type = fn.return_type;
    copy->calling_conv = fn.calling_conv;
    copy->vreg_table = fn.vreg_table;
    copy->frame = fn.frame;
    copy->resume_entries = fn.resume_entries;
    copy->reserved_gprs = fn.reserved_gprs;
    copy->forced_saved_gprs = fn.forced_saved_gprs;
    copy->pinned_constants = fn.pinned_constants;
    copy->clear_dead_roots_at_calls = fn.clear_dead_roots_at_calls;
    copy->loop_depths_computed = fn.loop_depths_computed;
    copy->x64_avx = fn.x64_avx;
    copy->allow_tail_calls = fn.allow_tail_calls;

    std::unordered_map<uint32_t, codegen::LirBlock*> id_map;
    for (const auto& blk : fn.blocks) {
        auto cloned = std::make_unique<codegen::LirBlock>(blk->id, blk->name);
        cloned->loop_depth = blk->loop_depth;
        cloned->is_landing_pad = blk->is_landing_pad;
        cloned->cold = blk->cold;
        for (const auto& inst : blk->instructions) {
            if (inst) cloned->append_inst(std::make_unique<codegen::LirInst>(*inst));
        }
        id_map[cloned->id] = cloned.get();
        copy->blocks.push_back(std::move(cloned));
    }
    for (size_t i = 0; i < fn.blocks.size(); ++i) {
        for (const codegen::LirBlock* succ : fn.blocks[i]->successors) {
            if (succ && id_map.count(succ->id)) codegen::link_blocks(*copy->blocks[i], *id_map[succ->id]);
        }
    }
    return copy;
}

} // namespace

bool env_verify_tv_enabled() {
    const std::string v = brass::env_value("BRASS_VERIFY_TV");
    return v == "1" || v == "true" || v == "TRUE" || v == "yes";
}

std::string PipelineTvReport::format_summary() const {
    std::ostringstream os;
    if (ok) {
        os << "[certified-tv] PASS: " << passes_checked << " pass(es), "
           << functions_checked << " function check(s) ("
           << proven_certified << " certified";
        if (proven_loop_certified > 0) {
            os << ", " << proven_loop_certified << " loop-inductive";
        }
        if (skipped_unchanged > 0) {
            os << ", " << skipped_unchanged << " unchanged";
        }
        if (unknowns > 0 || unsupported > 0) {
            os << ", " << unknowns << " unknown, " << unsupported << " unsupported";
        }
        os << "; " << total_proof_steps_checked << " proof step(s) verified)";
        return os.str();
    }

    os << "[certified-tv] FAIL in pass '" << first_failure_pass
       << "' on @" << first_failure_function << ": " << first_failure_diagnostic;
    for (const auto& rec : records) {
        if (rec.pass_name == first_failure_pass && rec.function_name == first_failure_function &&
            !rec.counterexample_args.empty()) {
            os << " [witness:";
            for (const auto& [name, val] : rec.counterexample_args) {
                os << " " << name << "=0x" << std::hex << val << std::dec;
            }
            os << "]";
            break;
        }
    }
    os << " (counterexamples=" << counterexamples
       << ", cert_failures=" << certificate_failures
       << ", unknowns=" << unknowns
       << ", unsupported=" << unsupported << ")";
    return os.str();
}

bool verify_mir_module_equivalence_certified(
    const Module& before,
    const Module& after,
    std::string_view pass_name,
    const PipelineTvOptions& opts,
    PipelineTvReport& report
) {
    ++report.passes_checked;
    bool step_ok = true;
    const CertifiedMirEquivOptions copts = effective_cert_opts(opts);

    for (const Function* fb : before.functions()) {
        if (!fb || fb->blocks().empty()) continue;
        const Function* fa = after.get_function(fb->name());
        if (!fa || fa->blocks().empty()) {
            ++report.functions_checked;
            PassTvRecord rec;
            rec.pass_name = std::string(pass_name);
            rec.function_name = std::string(fb->name());
            rec.status = EquivStatus::Counterexample;
            rec.certified = false;
            rec.diagnostic = !fa
                ? "pass removed or renamed defined function @" + std::string(fb->name())
                : "pass emptied body of defined function @" + std::string(fb->name());
            ++report.counterexamples;
            record_failure(report, rec);
            report.records.push_back(std::move(rec));
            step_ok = false;
            continue;
        }

        if (fb->param_types() != fa->param_types() || fb->return_type() != fa->return_type()) {
            ++report.functions_checked;
            PassTvRecord rec;
            rec.pass_name = std::string(pass_name);
            rec.function_name = std::string(fb->name());
            rec.status = EquivStatus::Counterexample;
            rec.certified = false;
            rec.diagnostic = "pass changed signature of function @" + std::string(fb->name());
            ++report.counterexamples;
            record_failure(report, rec);
            report.records.push_back(std::move(rec));
            step_ok = false;
            continue;
        }

        // Fast skip when a pass left this function structurally and bit-for-bit identical.
        if (functions_structurally_identical(*fb, *fa)) {
            ++report.skipped_unchanged;
            continue;
        }

        ++report.functions_checked;
        PassTvRecord rec;
        rec.pass_name = std::string(pass_name);
        rec.function_name = std::string(fb->name());

        CertifiedMirEquivResult res = verify_mir_equivalence_certified(*fb, *fa, copts);
        bool used_loop_cert = false;

        if (!res.is_equivalent() && !res.equiv.is_counterexample() &&
            opts.try_loop_induction && (has_loop_backedge(*fb) || has_loop_backedge(*fa))) {
            CertifiedMirEquivResult lres = verify_mir_loop_equivalence_certified(*fb, *fa, copts);
            if (lres.is_equivalent() || lres.equiv.is_counterexample()) {
                res = std::move(lres);
                used_loop_cert = res.is_equivalent();
            }
        }

        rec.status = res.equiv.status;
        rec.certified = res.is_equivalent();
        rec.cert_kind = res.cert_kind;
        rec.proof_steps_checked = res.proof_steps_checked;
        rec.diagnostic = res.equiv.diagnostic;
        rec.counterexample_args = extract_counterexample_args(*fb, res.equiv.counterexample);

        if (res.is_equivalent()) {
            if (opts.verify_certificates) {
                std::string cert_err;
                const bool rechecked = used_loop_cert
                    ? verify_mir_loop_equivalence_certificate(*fb, *fa, res, copts, &cert_err)
                    : verify_mir_equivalence_certificate(*fb, *fa, res, copts, &cert_err);
                rec.certificate_rechecked = rechecked;
                if (!rechecked) {
                    rec.certified = false;
                    rec.diagnostic = "zero-SAT certificate verification failed: " + cert_err;
                    ++report.certificate_failures;
                    record_failure(report, rec);
                    report.records.push_back(std::move(rec));
                    step_ok = false;
                    continue;
                }
            }
            ++report.proven_certified;
            if (used_loop_cert) ++report.proven_loop_certified;
            report.total_proof_steps_checked += res.proof_steps_checked;
        } else if (res.equiv.is_equivalent()) {
            // Unverified ProvenEquivalent MUST fail unconditionally (never misclassify as Unsupported).
            rec.certified = false;
            rec.diagnostic = rec.diagnostic.empty()
                ? "prover returned ProvenEquivalent without an independently verified certificate"
                : rec.diagnostic;
            ++report.certificate_failures;
            record_failure(report, rec);
            step_ok = false;
        } else if (res.equiv.is_counterexample()) {
            ++report.counterexamples;
            record_failure(report, rec);
            step_ok = false;
        } else if (res.equiv.status == EquivStatus::Unknown) {
            ++report.unknowns;
            if (opts.strict_require_proven) {
                if (rec.diagnostic.empty()) rec.diagnostic = "solver returned Unknown under strict TV";
                record_failure(report, rec);
                step_ok = false;
            }
        } else {
            ++report.unsupported;
            if (opts.strict_require_proven) {
                if (rec.diagnostic.empty()) rec.diagnostic = "function unsupported under strict TV";
                record_failure(report, rec);
                step_ok = false;
            }
        }

        report.records.push_back(std::move(rec));
    }

    return step_ok;
}

PipelineTvReport run_pipeline_with_certified_tv(
    Module& mod,
    const Pipeline& pipeline,
    const PipelineTvOptions& opts,
    const PassPipelineHooks& inner_hooks,
    const PipelineRunOptions& run_opts
) {
    PipelineTvReport report;
    std::unique_ptr<Module> snapshot;

    PassPipelineHooks hooks;
    hooks.before_pass = [&](std::string_view step) {
        if (inner_hooks.before_pass) inner_hooks.before_pass(step);
        snapshot = clone_module(mod);
    };
    hooks.after_pass = [&](std::string_view step) -> bool {
        if (inner_hooks.after_pass && !inner_hooks.after_pass(step)) {
            snapshot.reset();
            report.ok = false;
            if (report.first_failure_pass.empty()) {
                report.first_failure_pass = std::string(step);
                report.first_failure_function = "<module>";
                report.first_failure_diagnostic = "inner after_pass hook rejected module";
            }
            return false;
        }
        if (!snapshot) {
            PassTvRecord rec;
            rec.pass_name = std::string(step);
            rec.function_name = "<module>";
            rec.status = EquivStatus::Unknown;
            rec.diagnostic = "internal TV error: missing pre-pass module snapshot";
            ++report.unknowns;
            record_failure(report, rec);
            report.records.push_back(std::move(rec));
            return false;
        }
        const bool ok = verify_mir_module_equivalence_certified(*snapshot, mod, step, opts, report);
        snapshot.reset();
        return ok;
    };

    PipelineResult pr = run_pipeline(mod, pipeline, hooks, run_opts);
    if (!pr.completed && report.ok) {
        report.ok = false;
        report.first_failure_pass = "<pipeline>";
        report.first_failure_function = "<module>";
        report.first_failure_diagnostic = "pipeline did not complete";
    }
    return report;
}

PipelineTvReport verify_module_isel_certified(
    const Module& mod,
    bool check_x64,
    bool check_arm64,
    bool x64_avx,
    const PipelineTvOptions& opts
) {
    PipelineTvReport report;
    const CertifiedMirEquivOptions copts = effective_cert_opts(opts);

    if (check_x64) ++report.passes_checked;
    if (check_x64 && opts.verify_regalloc) ++report.passes_checked;
    if (check_x64 && opts.verify_stack_maps) ++report.passes_checked;
    if (check_x64 && opts.verify_x64_peephole) ++report.passes_checked;
    if (check_arm64) ++report.passes_checked;
    if (check_arm64 && opts.verify_regalloc) ++report.passes_checked;
    if (check_arm64 && opts.verify_stack_maps) ++report.passes_checked;
    if (check_arm64 && opts.verify_arm64_peephole) ++report.passes_checked;

    for (const Function* fn : mod.functions()) {
        if (!fn || fn->blocks().empty()) continue;

        if (check_x64) {
            ++report.functions_checked;
            PassTvRecord rec;
            rec.pass_name = x64_avx ? "x64_isel_avx" : "x64_isel";
            rec.function_name = std::string(fn->name());

            x64::X64ISel isel(Target::x64_linux(), CallingConvention::sysv64());
            isel.set_callee_module(&mod);
            isel.set_avx(x64_avx);
            auto lir_fn = isel.lower(*fn);
            if (!lir_fn) {
                rec.status = EquivStatus::Unsupported;
                rec.diagnostic = "X64ISel::lower returned null";
                ++report.unsupported;
                if (opts.strict_require_proven) record_failure(report, rec);
                report.records.push_back(std::move(rec));
            } else {
                lir_fn->sort_blocks_rpo();
                CertifiedMirEquivResult res = verify_x64_isel_equivalence_certified(*fn, *lir_fn, copts);
                rec.status = res.equiv.status;
                rec.certified = res.is_equivalent();
                rec.cert_kind = res.cert_kind;
                rec.proof_steps_checked = res.proof_steps_checked;
                rec.diagnostic = res.equiv.diagnostic;
                rec.counterexample_args = extract_counterexample_args(*fn, res.equiv.counterexample);

                if (res.is_equivalent()) {
                    if (opts.verify_certificates) {
                        std::string err;
                        rec.certificate_rechecked = verify_x64_isel_certificate(*fn, *lir_fn, res, copts, &err);
                        if (!rec.certificate_rechecked) {
                            rec.certified = false;
                            rec.diagnostic = "x64 ISel zero-SAT certificate check failed: " + err;
                            ++report.certificate_failures;
                            record_failure(report, rec);
                        }
                    }
                    if (rec.certified) {
                        ++report.proven_certified;
                        report.total_proof_steps_checked += res.proof_steps_checked;
                    }
                } else if (res.equiv.is_equivalent()) {
                    rec.certified = false;
                    rec.diagnostic = rec.diagnostic.empty()
                        ? "x64 ISel returned ProvenEquivalent without an independently verified certificate"
                        : rec.diagnostic;
                    ++report.certificate_failures;
                    record_failure(report, rec);
                } else if (res.equiv.is_counterexample()) {
                    ++report.counterexamples;
                    record_failure(report, rec);
                } else if (res.equiv.status == EquivStatus::Unknown) {
                    ++report.unknowns;
                    if (opts.strict_require_proven) {
                        if (rec.diagnostic.empty()) rec.diagnostic = "x64 ISel solver returned Unknown under strict TV";
                        record_failure(report, rec);
                    }
                } else {
                    ++report.unsupported;
                    if (opts.strict_require_proven) {
                        if (rec.diagnostic.empty()) rec.diagnostic = "x64 ISel unsupported under strict TV";
                        record_failure(report, rec);
                    }
                }
                report.records.push_back(std::move(rec));

                // Certified post-regalloc x64 regalloc, stack-map & peephole checks on RPO-sorted LIR.
                if (opts.verify_regalloc || opts.verify_x64_peephole || opts.verify_stack_maps) {
                    std::unique_ptr<codegen::LirFunction> pre_ra_copy;
                    if (opts.verify_regalloc || opts.verify_stack_maps) pre_ra_copy = clone_lir_function_for_tv(*lir_fn);
                    codegen::LivenessAnalysis live(*lir_fn);
                    live.run();
                    codegen::run_linear_scan_regalloc(*lir_fn, live, CallingConvention::sysv64());

                    if (opts.verify_stack_maps) {
                        ++report.functions_checked;
                        PassTvRecord srec;
                        srec.pass_name = "x64_stack_map";
                        srec.function_name = std::string(fn->name());
                        auto ra_rep = verify_linear_scan_invariants(*pre_ra_copy, *lir_fn, CallingConvention::sysv64());
                        if (!ra_rep.ok) {
                            srec.status = EquivStatus::Counterexample;
                            srec.certified = false;
                            srec.diagnostic = ra_rep.format_summary();
                            ++report.certificate_failures;
                            record_failure(report, srec);
                        } else {
                            try {
                                auto cr = codegen::compile_lir_to_x64(*lir_fn, Target::x64_linux());
                                auto sm_rep = verify_emitted_stack_map(
                                    *lir_fn, cr.stack_map, CallingConvention::sysv64(), &cr.frame_info);
                                if (sm_rep.ok) {
                                    srec.status = EquivStatus::ProvenEquivalent;
                                    srec.certified = true;
                                    srec.certificate_rechecked = true;
                                    ++report.proven_certified;
                                } else {
                                    srec.status = EquivStatus::Counterexample;
                                    srec.certified = false;
                                    srec.diagnostic = sm_rep.format_summary();
                                    ++report.certificate_failures;
                                    record_failure(report, srec);
                                }
                            } catch (const std::exception& ex) {
                                srec.status = EquivStatus::Unsupported;
                                srec.certified = false;
                                srec.diagnostic = std::string("x64 emitter exception during stack-map check: ") + ex.what();
                                ++report.unsupported;
                                if (opts.strict_require_proven) record_failure(report, srec);
                            }
                        }
                        report.records.push_back(std::move(srec));
                    }

                    if (opts.verify_regalloc) {
                        ++report.functions_checked;
                        PassTvRecord rrec;
                        rrec.pass_name = "x64_regalloc";
                        rrec.function_name = std::string(fn->name());
                        CertifiedMirEquivResult rres =
                            verify_x64_regalloc_equivalence_certified(*fn, *pre_ra_copy, *lir_fn, copts);
                        rrec.status = rres.equiv.status;
                        rrec.certified = rres.is_equivalent();
                        rrec.cert_kind = rres.cert_kind;
                        rrec.proof_steps_checked = rres.proof_steps_checked;
                        rrec.diagnostic = rres.equiv.diagnostic;
                        if (rres.is_equivalent()) {
                            if (opts.verify_certificates) {
                                std::string err;
                                rrec.certificate_rechecked =
                                    verify_x64_regalloc_certificate(*fn, *pre_ra_copy, *lir_fn, rres, copts, &err);
                                if (!rrec.certificate_rechecked) {
                                    rrec.certified = false;
                                    rrec.diagnostic = "x64 regalloc zero-SAT certificate check failed: " + err;
                                    ++report.certificate_failures;
                                    record_failure(report, rrec);
                                }
                            }
                            if (rrec.certified) {
                                ++report.proven_certified;
                                report.total_proof_steps_checked += rres.proof_steps_checked;
                            }
                        } else if (rres.equiv.is_equivalent()) {
                            rrec.certified = false;
                            rrec.diagnostic = "x64 regalloc returned ProvenEquivalent without an independently verified certificate";
                            ++report.certificate_failures;
                            record_failure(report, rrec);
                        } else if (rres.equiv.is_counterexample()) {
                            ++report.counterexamples;
                            record_failure(report, rrec);
                        } else if (rres.equiv.status == EquivStatus::Unknown) {
                            ++report.unknowns;
                            if (opts.strict_require_proven) {
                                if (rrec.diagnostic.empty()) rrec.diagnostic = "x64 regalloc solver returned Unknown under strict TV";
                                record_failure(report, rrec);
                            }
                        } else {
                            ++report.unsupported;
                            if (opts.strict_require_proven) {
                                if (rrec.diagnostic.empty()) rrec.diagnostic = "x64 regalloc unsupported under strict TV";
                                record_failure(report, rrec);
                            }
                        }
                        report.records.push_back(std::move(rrec));
                    }

                    if (opts.verify_x64_peephole) {
                        ++report.functions_checked;
                        PassTvRecord prec;
                        prec.pass_name = "x64_peephole";
                        prec.function_name = std::string(fn->name());
                        CertifiedLirEquivResult pres = verify_x64_peephole_certified(*lir_fn, copts);
                        prec.status = pres.equiv.status;
                        prec.certified = pres.is_equivalent();
                        prec.cert_kind = pres.cert_kind;
                        prec.proof_steps_checked = pres.proof_steps_checked;
                        prec.diagnostic = pres.equiv.diagnostic;
                        if (pres.is_equivalent()) {
                            if (opts.verify_certificates) {
                                std::string err;
                                prec.certificate_rechecked = verify_x64_peephole_certificate(*lir_fn, pres, copts, &err);
                                if (!prec.certificate_rechecked) {
                                    prec.certified = false;
                                    prec.diagnostic = "x64 peephole zero-SAT certificate check failed: " + err;
                                    ++report.certificate_failures;
                                    record_failure(report, prec);
                                }
                            }
                            if (prec.certified) {
                                ++report.proven_certified;
                                report.total_proof_steps_checked += pres.proof_steps_checked;
                            }
                        } else if (pres.equiv.is_equivalent()) {
                            prec.certified = false;
                            prec.diagnostic = prec.diagnostic.empty()
                                ? "x64 peephole returned ProvenEquivalent without an independently verified certificate"
                                : prec.diagnostic;
                            ++report.certificate_failures;
                            record_failure(report, prec);
                        } else if (pres.equiv.is_counterexample()) {
                            ++report.counterexamples;
                            record_failure(report, prec);
                        } else if (pres.equiv.status == EquivStatus::Unknown) {
                            ++report.unknowns;
                            if (opts.strict_require_proven) {
                                if (prec.diagnostic.empty()) {
                                    prec.diagnostic = "x64 peephole solver returned Unknown under strict TV";
                                }
                                record_failure(report, prec);
                            }
                        } else {
                            ++report.unsupported;
                            if (opts.strict_require_proven) {
                                if (prec.diagnostic.empty()) {
                                    prec.diagnostic = "x64 peephole unsupported under strict TV";
                                }
                                record_failure(report, prec);
                            }
                        }
                        report.records.push_back(std::move(prec));
                    }
                }
            }
        }

        if (check_arm64) {
            ++report.functions_checked;
            PassTvRecord rec;
            rec.pass_name = "arm64_isel";
            rec.function_name = std::string(fn->name());

            aarch64::AArch64ISel isel(Target::aarch64_macos(), CallingConvention::apple_aapcs64());
            isel.set_callee_module(&mod);
            auto lir_fn = isel.lower(*fn);
            if (!lir_fn) {
                rec.status = EquivStatus::Unsupported;
                rec.diagnostic = "AArch64ISel::lower returned null";
                ++report.unsupported;
                if (opts.strict_require_proven) record_failure(report, rec);
                report.records.push_back(std::move(rec));
            } else {
                lir_fn->sort_blocks_rpo();
                CertifiedMirEquivResult res = verify_arm64_isel_equivalence_certified(*fn, *lir_fn, copts);
                rec.status = res.equiv.status;
                rec.certified = res.is_equivalent();
                rec.cert_kind = res.cert_kind;
                rec.proof_steps_checked = res.proof_steps_checked;
                rec.diagnostic = res.equiv.diagnostic;
                rec.counterexample_args = extract_counterexample_args(*fn, res.equiv.counterexample);

                if (res.is_equivalent()) {
                    if (opts.verify_certificates) {
                        std::string err;
                        rec.certificate_rechecked = verify_arm64_isel_certificate(*fn, *lir_fn, res, copts, &err);
                        if (!rec.certificate_rechecked) {
                            rec.certified = false;
                            rec.diagnostic = "ARM64 ISel zero-SAT certificate check failed: " + err;
                            ++report.certificate_failures;
                            record_failure(report, rec);
                        }
                    }
                    if (rec.certified) {
                        ++report.proven_certified;
                        report.total_proof_steps_checked += res.proof_steps_checked;
                    }
                } else if (res.equiv.is_equivalent()) {
                    rec.certified = false;
                    rec.diagnostic = rec.diagnostic.empty()
                        ? "ARM64 ISel returned ProvenEquivalent without an independently verified certificate"
                        : rec.diagnostic;
                    ++report.certificate_failures;
                    record_failure(report, rec);
                } else if (res.equiv.is_counterexample()) {
                    ++report.counterexamples;
                    record_failure(report, rec);
                } else if (res.equiv.status == EquivStatus::Unknown) {
                    ++report.unknowns;
                    if (opts.strict_require_proven) {
                        if (rec.diagnostic.empty()) {
                            rec.diagnostic = "ARM64 ISel solver returned Unknown under strict TV";
                        }
                        record_failure(report, rec);
                    }
                } else {
                    ++report.unsupported;
                    if (opts.strict_require_proven) {
                        if (rec.diagnostic.empty()) rec.diagnostic = "ARM64 ISel unsupported under strict TV";
                        record_failure(report, rec);
                    }
                }
                report.records.push_back(std::move(rec));

                if (opts.verify_regalloc || opts.verify_arm64_peephole || opts.verify_stack_maps) {
                    std::unique_ptr<codegen::LirFunction> pre_ra_copy;
                    if (opts.verify_regalloc || opts.verify_stack_maps) pre_ra_copy = clone_lir_function_for_tv(*lir_fn);
                    codegen::LivenessAnalysis live(*lir_fn);
                    live.run();
                    codegen::run_linear_scan_regalloc(*lir_fn, live, CallingConvention::apple_aapcs64());

                    if (opts.verify_stack_maps) {
                        ++report.functions_checked;
                        PassTvRecord srec;
                        srec.pass_name = "arm64_stack_map";
                        srec.function_name = std::string(fn->name());
                        auto ra_rep = verify_linear_scan_invariants(*pre_ra_copy, *lir_fn, CallingConvention::apple_aapcs64());
                        if (!ra_rep.ok) {
                            srec.status = EquivStatus::Counterexample;
                            srec.certified = false;
                            srec.diagnostic = ra_rep.format_summary();
                            ++report.certificate_failures;
                            record_failure(report, srec);
                        } else {
                            try {
                                auto cr = aarch64::compile_lir_to_aarch64(*lir_fn, Target::aarch64_macos());
                                auto sm_rep = verify_emitted_stack_map(
                                    *lir_fn, cr.stack_map, CallingConvention::apple_aapcs64(), nullptr);
                                if (sm_rep.ok) {
                                    srec.status = EquivStatus::ProvenEquivalent;
                                    srec.certified = true;
                                    srec.certificate_rechecked = true;
                                    ++report.proven_certified;
                                } else {
                                    srec.status = EquivStatus::Counterexample;
                                    srec.certified = false;
                                    srec.diagnostic = sm_rep.format_summary();
                                    ++report.certificate_failures;
                                    record_failure(report, srec);
                                }
                            } catch (const std::exception& ex) {
                                srec.status = EquivStatus::Unsupported;
                                srec.certified = false;
                                srec.diagnostic = std::string("ARM64 emitter exception during stack-map check: ") + ex.what();
                                ++report.unsupported;
                                if (opts.strict_require_proven) record_failure(report, srec);
                            }
                        }
                        report.records.push_back(std::move(srec));
                    }

                    if (opts.verify_regalloc) {
                        ++report.functions_checked;
                        PassTvRecord rrec;
                        rrec.pass_name = "arm64_regalloc";
                        rrec.function_name = std::string(fn->name());
                        CertifiedMirEquivResult rres =
                            verify_arm64_regalloc_equivalence_certified(*fn, *pre_ra_copy, *lir_fn, copts);
                        rrec.status = rres.equiv.status;
                        rrec.certified = rres.is_equivalent();
                        rrec.cert_kind = rres.cert_kind;
                        rrec.proof_steps_checked = rres.proof_steps_checked;
                        rrec.diagnostic = rres.equiv.diagnostic;
                        if (rres.is_equivalent()) {
                            if (opts.verify_certificates) {
                                std::string err;
                                rrec.certificate_rechecked =
                                    verify_arm64_regalloc_certificate(*fn, *pre_ra_copy, *lir_fn, rres, copts, &err);
                                if (!rrec.certificate_rechecked) {
                                    rrec.certified = false;
                                    rrec.diagnostic = "ARM64 regalloc zero-SAT certificate check failed: " + err;
                                    ++report.certificate_failures;
                                    record_failure(report, rrec);
                                }
                            }
                            if (rrec.certified) {
                                ++report.proven_certified;
                                report.total_proof_steps_checked += rres.proof_steps_checked;
                            }
                        } else if (rres.equiv.is_equivalent()) {
                            rrec.certified = false;
                            rrec.diagnostic = "ARM64 regalloc returned ProvenEquivalent without an independently verified certificate";
                            ++report.certificate_failures;
                            record_failure(report, rrec);
                        } else if (rres.equiv.is_counterexample()) {
                            ++report.counterexamples;
                            record_failure(report, rrec);
                        } else if (rres.equiv.status == EquivStatus::Unknown) {
                            ++report.unknowns;
                            if (opts.strict_require_proven) {
                                if (rrec.diagnostic.empty()) rrec.diagnostic = "ARM64 regalloc solver returned Unknown under strict TV";
                                record_failure(report, rrec);
                            }
                        } else {
                            ++report.unsupported;
                            if (opts.strict_require_proven) {
                                if (rrec.diagnostic.empty()) rrec.diagnostic = "ARM64 regalloc unsupported under strict TV";
                                record_failure(report, rrec);
                            }
                        }
                        report.records.push_back(std::move(rrec));
                    }

                    if (opts.verify_arm64_peephole) {
                        ++report.functions_checked;
                        PassTvRecord prec;
                        prec.pass_name = "arm64_peephole";
                        prec.function_name = std::string(fn->name());
                        CertifiedLirEquivResult pres = verify_arm64_peephole_certified(*lir_fn, copts);
                        prec.status = pres.equiv.status;
                        prec.certified = pres.is_equivalent();
                        prec.cert_kind = pres.cert_kind;
                        prec.proof_steps_checked = pres.proof_steps_checked;
                        prec.diagnostic = pres.equiv.diagnostic;
                        if (pres.is_equivalent()) {
                            if (opts.verify_certificates) {
                                std::string err;
                                prec.certificate_rechecked = verify_arm64_peephole_certificate(*lir_fn, pres, copts, &err);
                                if (!prec.certificate_rechecked) {
                                    prec.certified = false;
                                    prec.diagnostic = "ARM64 peephole zero-SAT certificate check failed: " + err;
                                    ++report.certificate_failures;
                                    record_failure(report, prec);
                                }
                            }
                            if (prec.certified) {
                                ++report.proven_certified;
                                report.total_proof_steps_checked += pres.proof_steps_checked;
                            }
                        } else if (pres.equiv.is_equivalent()) {
                            prec.certified = false;
                            prec.diagnostic = "ARM64 peephole returned ProvenEquivalent without an independently verified certificate";
                            ++report.certificate_failures;
                            record_failure(report, prec);
                        } else if (pres.equiv.is_counterexample()) {
                            ++report.counterexamples;
                            record_failure(report, prec);
                        } else if (pres.equiv.status == EquivStatus::Unknown) {
                            ++report.unknowns;
                            if (opts.strict_require_proven) {
                                if (prec.diagnostic.empty()) prec.diagnostic = "ARM64 peephole solver returned Unknown under strict TV";
                                record_failure(report, prec);
                            }
                        } else {
                            ++report.unsupported;
                            if (opts.strict_require_proven) {
                                if (prec.diagnostic.empty()) prec.diagnostic = "ARM64 peephole unsupported under strict TV";
                                record_failure(report, prec);
                            }
                        }
                        report.records.push_back(std::move(prec));
                    }
                }
            }
        }
    }

    return report;
}

} // namespace brass::verify
