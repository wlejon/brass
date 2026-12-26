// Functions the baseline tier rejects: why it rejected each, and their way
// to Tier 2 without tier-1 code. A rejected function stays interpreted only
// until it is as hot as tier-1 code is when it asks for Tier 2; it is then
// compiled to Tier 2 straight from Tier 0, from the feedback Tier 0
// collected, and a failed guard of that code finishes the call back in
// Tier 0 (tier_deopt.cpp), from where it may tier up again.
#include <brass/runtime/multi_tier_pipeline.hpp>
#include <brass/runtime/code_installer.hpp>
#include <brass/runtime/osr_coordinator.hpp>
#include <algorithm>
#include <thread>

namespace brass::runtime {

bool MultiTierPipeline::record_rejection_locked(std::string_view name, std::string reason) {
    if (reason.empty()) reason = "rejected by the baseline tier";
    return baseline_rejected_.emplace(std::string(name), std::move(reason)).second;
}

void MultiTierPipeline::note_rejected(std::string_view name) {
    stats_.tier1_rejections.fetch_add(1, std::memory_order_relaxed);
    tiering().get_feedback(name).mark_tier1_rejected();
}

std::string MultiTierPipeline::baseline_rejection(std::string_view fn_name) const {
    std::lock_guard<std::mutex> lock(compiling_mutex_);
    auto it = baseline_rejected_.find(std::string(fn_name));
    return it != baseline_rejected_.end() ? it->second : std::string();
}

std::vector<BaselineRejection> MultiTierPipeline::baseline_rejections() const {
    std::vector<BaselineRejection> out;
    {
        std::lock_guard<std::mutex> lock(compiling_mutex_);
        out.reserve(baseline_rejected_.size());
        for (const auto& [name, reason] : baseline_rejected_) out.push_back({name, reason});
    }
    std::sort(out.begin(), out.end(),
              [](const BaselineRejection& a, const BaselineRejection& b) { return a.name < b.name; });
    return out;
}

bool MultiTierPipeline::promote_tier0(TieringFeedback& fb) {
    const std::string_view fn_name = fb.function_name();
    if (!initialized_ || config_.max_tier < TierLevel::Tier2_Optimized || fb.is_bailout_set()) return true;
    const bool osr_active = table_ && table_->osr().has_active_entry(fn_name);
    if (!is_baseline_rejected(fn_name) && !osr_active) {
        // The rejections were forgotten (clear_baseline_cache): Tier 1 is
        // tried again first.
        fb.clear_tier1_rejected();
        return false;
    }
    FunctionHandle* handle = table_->find(fn_name);
    // Native code installed some other way, or tier 2 rejected the function
    // already: it stays where it is.
    if (!handle || handle->has_native_entry() || handle->tier2_rejected()) return true;
    if (fb.tier2_held()) return false;
    const bool background = config_.enable_background_compile || tiering().is_background_compile_enabled();
    const bool requested = background ? enqueue_tier2(fn_name, nullptr, handle) : compile_tier2_now(fn_name, handle);
    if (requested) stats_.tier0_promotions.fetch_add(1, std::memory_order_relaxed);
    // Checked again until the code is installed (which ends the checks) or
    // tier 2 rejects the function: a compile that finished with neither (a
    // function its code calls still compiling) is asked for again, and a
    // request already queued is not queued twice.
    return handle->tier2_rejected() || handle->has_native_entry();
}

void* MultiTierPipeline::compile_tier1_on_demand(std::string_view name) {
    FunctionHandle* handle = table_->find(name);
    if (!handle) return nullptr;
    // Nothing of the program is compiled: the call runs it in Tier 0.
    if (config_.max_tier < TierLevel::Tier1_Baseline) return tier0_bridge(name);
    // Tier 0 until the function is warm (TieringConfig::
    // native_call_requests_tier1): its invocation count asks for tier 1.
    if ((!config_.native_call_requests_tier1 || (table_ && table_->osr().holds_tier1(name))) &&
        !handle->native_entry()) {
        const Function* fn = handle->mir_function();
        if (fn && tier0_bridge_supported(*fn)) {
            if (void* bridge = tier0_bridge(name)) return bridge;
        }
    }
    // In the background: this call and the ones after it run in Tier 0
    // through the bridge until the worker installs the code, which points
    // the stub at it (install_tier1_group). The stub keeps whichever of the
    // two reaches it first, so an install that wins is never overwritten.
    if (config_.enable_background_tier1 && !handle->native_entry()) {
        const Function* fn = handle->mir_function();
        if (fn && !is_baseline_rejected(name) && tier0_bridge_supported(*fn)) {
            request_tier1(name);
            if (void* bridge = tier0_bridge(name)) return bridge;
        }
    }
    for (;;) {
        if (void* entry = handle->native_entry()) return entry;
        if (compile_and_install_tier1(name)) continue;
        // The baseline tier rejects it (or a function it calls): the call
        // runs it in Tier 0.
        if (is_baseline_rejected(name)) return tier0_bridge(name);
        // It, or a function it calls, is being compiled on another thread,
        // which publishes it or gives it up without waiting on this one.
        std::this_thread::yield();
    }
}

void MultiTierPipeline::tier_invocation(TieringFeedback& fb, std::string_view fn_name, FunctionHandle* handle) {
    TierLevel tier = fb.current_tier();
    uint64_t count = fb.record_invocation();

    if (tier == TierLevel::Tier0_Interpreter) {
        stats_.tier0_invocations.fetch_add(1, std::memory_order_relaxed);
        if (table_ && table_->osr().holds_tier1(fn_name)) {
            if (count >= config_.invocation_tier2_threshold && !fb.is_bailout_set()) {
                promote_tier0(fb);
            }
        } else if (count >= config_.invocation_tier1_threshold && !fb.is_bailout_set()) {
            if (config_.enable_background_tier1) request_tier1(fn_name);
            else compile_and_install_tier1(fn_name);
        }
    } else if (tier == TierLevel::Tier1_Baseline) {
        stats_.tier1_invocations.fetch_add(1, std::memory_order_relaxed);
        if (count >= config_.invocation_tier2_threshold) promote_tier1(fb, fn_name, handle);
    } else if (tier == TierLevel::Tier2_Optimized) {
        stats_.tier2_invocations.fetch_add(1, std::memory_order_relaxed);
    }
}

} // namespace brass::runtime
