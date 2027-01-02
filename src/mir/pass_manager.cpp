#include <brass/mir/pass_manager.hpp>
#include <brass/core/parallel_for.hpp>
#include <brass/core/phase_times.hpp>
#include <brass/mir/block.hpp>
#include <brass/mir/dense_id_map.hpp>
#include <brass/mir/instruction.hpp>
#include <algorithm>
#include <stdexcept>
#include <unordered_set>

namespace brass {

namespace {

bool matches(std::string_view step, std::string_view name) {
    if (step == name) return true;
    // "cfg_simplify 2" is a numbered repeat of "cfg_simplify".
    return step.size() > name.size() && step.substr(0, name.size()) == name && step[name.size()] == ' ';
}

void check_step(const PassStep& step) {
    if (step.name.empty()) throw std::logic_error("pass step without a name");
    const bool callable = step.scope == PassScope::Module ? static_cast<bool>(step.run_module)
                                                          : static_cast<bool>(step.run_function);
    if (!callable) throw std::logic_error("pass step '" + step.name + "' has nothing to run for its scope");
}

bool admitted(const PassStep& step, const Function& fn) {
    if (fn.is_cold()) return false;
    switch (step.filter) {
        case FunctionFilter::All: return true;
        case FunctionFilter::NonWrapper: return !fn.name().starts_with("__wrapper_");
        case FunctionFilter::LoopEligible: return loop_eligible(fn);
    }
    return true;
}

std::string_view step_family(std::string_view name) noexcept {
    const size_t sp = name.find(' ');
    return sp == std::string_view::npos ? name : name.substr(0, sp);
}

struct FunctionPassState {
    uint8_t preds_valid = 0;
    int8_t has_cycle = -1;
    std::vector<std::string_view> no_change_marks;

    void mark_changed() {
        preds_valid = 0;
        has_cycle = -1;
        no_change_marks.clear();
    }

    bool already_no_change(std::string_view family) const noexcept {
        return std::find(no_change_marks.begin(), no_change_marks.end(), family) != no_change_marks.end();
    }

    void record_no_change(std::string_view family) {
        if (!already_no_change(family)) no_change_marks.push_back(family);
    }
};

bool run_on_function(const PassStep& step, Function& fn, FunctionPassState& st) {
    if (!admitted(step, fn)) return false;
    if (step.requires_loops) {
        if (st.has_cycle < 0) st.has_cycle = reaches_a_cycle(fn) ? 1 : 0;
        if (st.has_cycle == 0) return false;
    }
    const std::string_view family = step.idempotent_repeat ? step_family(step.name) : std::string_view{};
    if (step.idempotent_repeat && st.already_no_change(family)) return false;
    if (!st.preds_valid) {
        fn.rebuild_cfg_predecessors();
        st.preds_valid = 1;
    }
    bool changed = step.run_function(fn);
    if (changed) {
        fn.rebuild_cfg_predecessors();
        if (step.follow_up) {
            if (step.follow_up(fn)) fn.rebuild_cfg_predecessors();
        }
        st.mark_changed();
        st.preds_valid = 1;
    } else if (step.idempotent_repeat) {
        st.record_no_change(family);
    }
    return changed;
}

} // namespace

bool reaches_a_cycle(const Function& fn) {
    const BasicBlock* entry = fn.entry_block();
    if (!entry) return false;
    DenseIdMap<BasicBlock, uint8_t> state(fn.current_next_block_id());  // 1 on path, 2 done
    struct Frame {
        const BasicBlock* bb;
        SuccessorList succs;
        size_t next;
    };
    std::vector<Frame> stack;
    state.insert(entry, 1);
    stack.push_back({entry, entry->successors(), 0});
    while (!stack.empty()) {
        Frame& f = stack.back();
        if (f.next == f.succs.size()) {
            *state.find(f.bb) = 2;
            stack.pop_back();
            continue;
        }
        const BasicBlock* succ = f.succs[f.next++];
        if (!succ) continue;
        if (const uint8_t* st = state.find(succ)) {
            if (*st == 1) return true;
            continue;
        }
        state.insert(succ, 1);
        stack.push_back({succ, succ->successors(), 0});
    }
    return false;
}

Pipeline& Pipeline::add(PassStep step) {
    check_step(step);
    if (contains(step.name)) {
        throw std::logic_error("pipeline already runs a step named '" + step.name +
                               "'; name a deliberate repeat (e.g. '" + step.name + " 2')");
    }
    steps_.push_back(std::move(step));
    return *this;
}

Pipeline& Pipeline::append(const Pipeline& other) {
    for (const PassStep& step : other.steps_) add(step);
    marks_loop_optimized_ |= other.marks_loop_optimized_;
    return *this;
}

Pipeline& Pipeline::prepend(PassStep step) {
    check_step(step);
    if (contains(step.name)) {
        throw std::logic_error("pipeline already runs a step named '" + step.name + "'");
    }
    steps_.insert(steps_.begin(), std::move(step));
    return *this;
}

Pipeline Pipeline::without(const std::vector<std::string>& names) const {
    Pipeline out;
    out.marks_loop_optimized_ = marks_loop_optimized_;
    for (const PassStep& step : steps_) {
        bool drop = false;
        for (const std::string& n : names) drop |= matches(step.name, n);
        if (!drop) out.steps_.push_back(step);
    }
    return out;
}

std::vector<std::string> Pipeline::names() const {
    std::vector<std::string> out;
    out.reserve(steps_.size());
    for (const PassStep& step : steps_) out.push_back(step.name);
    return out;
}

bool Pipeline::contains(std::string_view name) const noexcept {
    for (const PassStep& step : steps_) {
        if (step.name == name) return true;
    }
    return false;
}

bool loop_eligible(const Function& fn) {
    return fn.resume_points().empty() && !fn.name().starts_with("__wrapper_");
}

namespace {

// Indices of the snapshot's functions still in the module (a module step may
// have removed some).
std::vector<size_t> live_function_indices(const Module& mod, const std::vector<Function*>& fns) {
    const std::unordered_set<const Function*> live(mod.functions().begin(), mod.functions().end());
    std::vector<size_t> out;
    out.reserve(fns.size());
    for (size_t i = 0; i < fns.size(); ++i) {
        if (fns[i] && live.count(fns[i])) out.push_back(i);
    }
    return out;
}

// Runs steps [first, last) of a concurrent stage on every live function:
// each function through all of them, functions on up to `threads` threads.
// The changed flags land per function and are or-ed in function order.
bool run_concurrent(const std::vector<PassStep>& steps, size_t first, size_t last,
                    const std::vector<Function*>& fns, const std::vector<size_t>& live,
                    std::vector<FunctionPassState>& states, const PipelineRunOptions& run) {
    std::vector<size_t> weights(live.size());
    size_t total = 0;
    for (size_t i = 0; i < live.size(); ++i) {
        weights[i] = fns[live[i]]->block_count() + 1;
        total += weights[i];
    }
    const size_t n = threads_for_work(run.threads, live.size(), total, run.min_blocks_per_thread);
    std::vector<uint8_t> changed(live.size(), 0);
    parallel_for_each(heaviest_first(weights), n, [&](size_t i) {
        const size_t fn_idx = live[i];
        Function& fn = *fns[fn_idx];
        FunctionWorkScope work(fn);
        bool any = false;
        for (size_t s = first; s < last; ++s) {
            if (run.cancel && run.cancel->load(std::memory_order_relaxed)) return;
            PhaseTimeScope timing(steps[s].name);
            any |= run_on_function(steps[s], fn, states[fn_idx]);
        }
        changed[i] = any ? 1 : 0;
    });
    bool out = false;
    for (uint8_t c : changed) out |= c != 0;
    return out;
}

} // namespace

PipelineResult run_pipeline(Module& mod, const Pipeline& pipeline, const PassPipelineHooks& hooks,
                            const PipelineRunOptions& run) {
    PipelineResult result;
    if (pipeline.marks_loop_optimized()) mod.set_has_loop_optimizations(true);
    std::vector<Function*> fns = mod.functions();
    std::vector<FunctionPassState> states(fns.size());
    auto sync_new_functions = [&]() {
        const std::vector<Function*>& cur = mod.functions();
        if (cur.size() <= fns.size()) return;
        std::unordered_set<const Function*> known(fns.begin(), fns.end());
        for (Function* f : cur) {
            if (f && known.insert(f).second) {
                fns.push_back(f);
                states.emplace_back();
            }
        }
    };
    const std::vector<PassStep>& steps = pipeline.steps();
    const bool stepwise = static_cast<bool>(hooks.before_pass) || static_cast<bool>(hooks.after_pass);
    // Runs the hooks around one step; false: a hook stopped the pipeline.
    auto after = [&](const PassStep& step) { return !hooks.after_pass || hooks.after_pass(step.name); };

    for (size_t i = 0; i < steps.size();) {
        if (run.cancel && run.cancel->load(std::memory_order_acquire)) {
            result.completed = false;
            return result;
        }
        const PassStep& step = steps[i];
        if (step.scope == PassScope::Module || !step.concurrent) {
            if (hooks.before_pass) hooks.before_pass(step.name);
            {
                PhaseTimeScope timing(step.name);
                if (step.scope == PassScope::Module) {
                    const bool mod_changed = step.run_module(mod, run.threads);
                    result.changed |= mod_changed;
                    sync_new_functions();
                    if (mod_changed) {
                        for (FunctionPassState& st : states) st.mark_changed();
                    }
                } else {
                    for (size_t fn_idx : live_function_indices(mod, fns)) {
                        result.changed |= run_on_function(step, *fns[fn_idx], states[fn_idx]);
                    }
                    sync_new_functions();
                }
            }
            if (!after(step)) {
                result.completed = false;
                return result;
            }
            ++i;
            continue;
        }
        // A maximal run of concurrent function steps: one stage.
        size_t end = i;
        while (end < steps.size() && steps[end].scope == PassScope::Function && steps[end].concurrent) ++end;
        if (!run.skip_prepare) {
            for (size_t s = i; s < end; ++s) {
                if (steps[s].prepare) steps[s].prepare(mod);
            }
        }
        const std::vector<size_t> stage_live = live_function_indices(mod, fns);
        if (!stepwise) {
            result.changed |= run_concurrent(steps, i, end, fns, stage_live, states, run);
            i = end;
            continue;
        }
        for (; i < end; ++i) {
            if (hooks.before_pass) hooks.before_pass(steps[i].name);
            result.changed |= run_concurrent(steps, i, i + 1, fns, stage_live, states, run);
            if (!after(steps[i])) {
                result.completed = false;
                return result;
            }
        }
    }
    return result;
}

PipelineResult run_pipeline(Function& fn, const Pipeline& pipeline, const PassPipelineHooks& hooks) {
    for (const PassStep& step : pipeline.steps()) {
        if (step.scope != PassScope::Function) {
            throw std::logic_error("pipeline step '" + step.name + "' is module-scoped and cannot run on one function");
        }
    }
    PipelineResult result;
    FunctionPassState st;
    for (const PassStep& step : pipeline.steps()) {
        if (hooks.before_pass) hooks.before_pass(step.name);
        {
            PhaseTimeScope timing(step.name);
            result.changed |= run_on_function(step, fn, st);
        }
        if (hooks.after_pass && !hooks.after_pass(step.name)) {
            result.completed = false;
            return result;
        }
    }
    return result;
}

} // namespace brass
