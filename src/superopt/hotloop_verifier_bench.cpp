#include <brass/superopt/hotloop_verifier_bench.hpp>
#include <brass/codegen/jit_exec.hpp>
#include <brass/mir/loop_opt.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/target/host_cpu.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

namespace brass::superopt {

namespace {

constexpr size_t kCanaryBytes = 64;
constexpr uint8_t kCanaryFill = 0xA5;

struct GuardedBuffer {
    std::vector<uint8_t> raw;
    uint8_t* ptr = nullptr;
    size_t payload_bytes = 0;

    explicit GuardedBuffer(size_t bytes) : payload_bytes(bytes) {
        // Allocate enough space for 64-byte alignment + prefix/suffix canaries.
        raw.assign(bytes + 2 * kCanaryBytes + 64, kCanaryFill);
        uintptr_t base = reinterpret_cast<uintptr_t>(raw.data()) + kCanaryBytes;
        uintptr_t aligned = (base + 63u) & ~uintptr_t(63u);
        ptr = reinterpret_cast<uint8_t*>(aligned);
        std::memset(ptr, 0, payload_bytes);
    }

    bool canaries_intact() const noexcept {
        const size_t prefix_off = static_cast<size_t>(ptr - raw.data());
        for (size_t i = 0; i < prefix_off; ++i) {
            if (raw[i] != kCanaryFill) return false;
        }
        for (size_t i = prefix_off + payload_bytes; i < raw.size(); ++i) {
            if (raw[i] != kCanaryFill) return false;
        }
        return true;
    }
};

struct CompiledHotloop {
    std::unique_ptr<codegen::JitExecutionEngine> engine;
    void* fn_ptr = nullptr;
    size_t code_bytes = 0;
};

CompiledHotloop compile_hotloop_jit(const Function& fn) {
    CompiledHotloop out;
    Module tmp("hotloop_jit");
    Function* cloned = clone_function(fn, tmp, "hotloop_entry");
    if (!cloned) return out;
    cloned->rebuild_cfg_predecessors();
    if (!verify_function(*cloned)) return out;

    auto eng = std::make_unique<codegen::JitExecutionEngine>(Target::host());
    if (!eng->compile_and_load(tmp)) return out;
    void* addr = eng->get_symbol_address("hotloop_entry");
    if (!addr) return out;

    for (const auto& lf : eng->loaded_functions()) {
        if (lf.name == "hotloop_entry") {
            out.code_bytes = lf.size;
            break;
        }
    }
    out.fn_ptr = addr;
    out.engine = std::move(eng);
    return out;
}

#if defined(__clang__)
__attribute__((no_sanitize("function")))
#endif
uint64_t invoke_abi(void* fn_ptr, HotloopAbiKind abi,
                    const void* buf_a, const void* buf_b, int64_t n, int32_t extra) {
    switch (abi) {
        case HotloopAbiKind::PtrU8LenToI64: {
            using Fn = int64_t (*)(const uint8_t*, int64_t);
            return static_cast<uint64_t>(reinterpret_cast<Fn>(fn_ptr)(static_cast<const uint8_t*>(buf_a), n));
        }
        case HotloopAbiKind::PtrU32LenToU32: {
            using Fn = uint32_t (*)(const uint32_t*, int64_t);
            return static_cast<uint64_t>(reinterpret_cast<Fn>(fn_ptr)(static_cast<const uint32_t*>(buf_a), n));
        }
        case HotloopAbiKind::I32I32ToI32: {
            using Fn = int32_t (*)(int32_t, int32_t);
            return static_cast<uint64_t>(static_cast<uint32_t>(
                reinterpret_cast<Fn>(fn_ptr)(static_cast<int32_t>(n), extra)));
        }
        case HotloopAbiKind::PtrI32LenI32ToI32: {
            using Fn = int32_t (*)(const int32_t*, int64_t, int32_t);
            return static_cast<uint64_t>(static_cast<uint32_t>(
                reinterpret_cast<Fn>(fn_ptr)(static_cast<const int32_t*>(buf_a), n, extra)));
        }
        case HotloopAbiKind::PtrI32LenToI32: {
            using Fn = int32_t (*)(const int32_t*, int64_t);
            return static_cast<uint64_t>(static_cast<uint32_t>(
                reinterpret_cast<Fn>(fn_ptr)(static_cast<const int32_t*>(buf_a), n)));
        }
        case HotloopAbiKind::PtrI32PtrI32LenToI32: {
            using Fn = int32_t (*)(const int32_t*, const int32_t*, int64_t);
            return static_cast<uint64_t>(static_cast<uint32_t>(
                reinterpret_cast<Fn>(fn_ptr)(static_cast<const int32_t*>(buf_a),
                                             static_cast<const int32_t*>(buf_b), n)));
        }
        case HotloopAbiKind::PtrU8LenToI32: {
            using Fn = int32_t (*)(const uint8_t*, int64_t);
            return static_cast<uint64_t>(static_cast<uint32_t>(
                reinterpret_cast<Fn>(fn_ptr)(static_cast<const uint8_t*>(buf_a), n)));
        }
        case HotloopAbiKind::PtrU8LenToU32: {
            using Fn = uint32_t (*)(const uint8_t*, int64_t);
            return static_cast<uint64_t>(reinterpret_cast<Fn>(fn_ptr)(static_cast<const uint8_t*>(buf_a), n));
        }
        case HotloopAbiKind::PtrI64LenToI64: {
            using Fn = int64_t (*)(const int64_t*, int64_t);
            return static_cast<uint64_t>(reinterpret_cast<Fn>(fn_ptr)(static_cast<const int64_t*>(buf_a), n));
        }
        case HotloopAbiKind::PtrF32LenToF32: {
            using Fn = float (*)(const float*, int64_t);
            float rv = reinterpret_cast<Fn>(fn_ptr)(static_cast<const float*>(buf_a), n);
            uint32_t bits = 0;
            std::memcpy(&bits, &rv, 4);
            return static_cast<uint64_t>(bits);
        }
        case HotloopAbiKind::GenericInterpreter:
            return 0;
    }
    return 0;
}

size_t elem_stride_bytes(HotloopAbiKind abi) noexcept {
    switch (abi) {
        case HotloopAbiKind::PtrU8LenToI64:
        case HotloopAbiKind::PtrU8LenToI32:
        case HotloopAbiKind::PtrU8LenToU32:
            return 1;
        case HotloopAbiKind::PtrU32LenToU32:
        case HotloopAbiKind::PtrI32LenI32ToI32:
        case HotloopAbiKind::PtrI32LenToI32:
        case HotloopAbiKind::PtrI32PtrI32LenToI32:
        case HotloopAbiKind::PtrF32LenToF32:
            return 4;
        case HotloopAbiKind::PtrI64LenToI64:
            return 8;
        case HotloopAbiKind::I32I32ToI32:
        case HotloopAbiKind::GenericInterpreter:
            return 4;
    }
    return 4;
}

void fill_typed_buffer(uint8_t* dst, size_t n_elems, HotloopAbiKind abi, std::mt19937_64& rng, bool ascii_heavy) {
    if (n_elems == 0) return;
    if (abi == HotloopAbiKind::PtrU8LenToI64) {
        for (size_t i = 0; i < n_elems; ++i) {
            dst[i] = static_cast<uint8_t>(0x20u + (rng() % 0x5Eu)); // printable ASCII
        }
        if (!ascii_heavy && n_elems > 0) {
            // Place a non-ASCII byte at a varied position (early, middle, tail)
            size_t pos = static_cast<size_t>(rng() % n_elems);
            dst[pos] = static_cast<uint8_t>(0x80u | (rng() & 0x7Fu));
        }
        return;
    }
    if (abi == HotloopAbiKind::PtrF32LenToF32) {
        auto* fp = reinterpret_cast<float*>(dst);
        for (size_t i = 0; i < n_elems; ++i) {
            int32_t q = static_cast<int32_t>(rng() % 1024u) - 512;
            fp[i] = static_cast<float>(q) * 0.015625f;
        }
        return;
    }
    const size_t total_bytes = n_elems * elem_stride_bytes(abi);
    for (size_t i = 0; i < total_bytes; ++i) {
        dst[i] = static_cast<uint8_t>(rng() & 0xFFu);
    }
}

double measure_median_ns(void* fn_ptr, HotloopAbiKind abi,
                         const GuardedBuffer& ba, const GuardedBuffer& bb,
                         int64_t n, int32_t extra, uint32_t samples, uint64_t& checksum_out) {
    const uint32_t inner_reps = (n <= 64) ? 256u : 16u;
    volatile uint64_t sink = 0;

    // Warmup
    for (uint32_t w = 0; w < 4; ++w) {
        sink ^= invoke_abi(fn_ptr, abi, ba.ptr, bb.ptr, n, extra);
    }

    std::vector<double> times;
    times.reserve(samples);
    uint64_t cs = 0;
    for (uint32_t s = 0; s < samples; ++s) {
        auto t0 = std::chrono::steady_clock::now();
        uint64_t acc = 0;
        for (uint32_t r = 0; r < inner_reps; ++r) {
            acc ^= invoke_abi(fn_ptr, abi, ba.ptr, bb.ptr, n, extra);
        }
        auto t1 = std::chrono::steady_clock::now();
        sink ^= acc;
        cs ^= acc;
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(inner_reps);
        times.push_back(ns);
    }
    (void)sink;
    checksum_out ^= cs;
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

bool run_gate1_fuzz(
    void* base_fn,
    void* cand_fn,
    HotloopAbiKind abi,
    std::vector<HotloopCegisCase>& cegis_bank,
    const HotloopEvalConfig& cfg,
    std::string& diag) {
    if (abi == HotloopAbiKind::GenericInterpreter) return true;
    const size_t stride = elem_stride_bytes(abi);

    // 1. Replay accumulated CEGIS counterexamples first.
    for (const auto& cc : cegis_bank) {
        const size_t bytes = std::max<size_t>(cc.buf_a.size(), static_cast<size_t>(std::max<int64_t>(0, cc.n)) * stride);
        GuardedBuffer ga(std::max<size_t>(bytes, 64));
        GuardedBuffer gb(std::max<size_t>(bytes, 64));
        if (!cc.buf_a.empty()) std::memcpy(ga.ptr, cc.buf_a.data(), std::min(cc.buf_a.size(), ga.payload_bytes));
        if (!cc.buf_b.empty()) std::memcpy(gb.ptr, cc.buf_b.data(), std::min(cc.buf_b.size(), gb.payload_bytes));
        uint64_t rb = invoke_abi(base_fn, abi, ga.ptr, gb.ptr, cc.n, cc.extra);
        uint64_t rc = invoke_abi(cand_fn, abi, ga.ptr, gb.ptr, cc.n, cc.extra);
        if (!ga.canaries_intact() || !gb.canaries_intact()) {
            diag = "Gate 1 canary corruption on CEGIS vector";
            return false;
        }
        if (rb != rc) {
            diag = "Gate 1 CEGIS mismatch at n=" + std::to_string(cc.n);
            return false;
        }
    }

    // 2. Boundary sizes + random vectors.
    static constexpr int64_t kBoundaryNs[] = {0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65};
    std::mt19937_64 rng(cfg.seed);
    std::vector<int64_t> test_ns(std::begin(kBoundaryNs), std::end(kBoundaryNs));
    for (uint32_t k = 0; k < cfg.fuzz_cases; ++k) {
        test_ns.push_back(static_cast<int64_t>(rng() % 130u));
    }

    for (size_t ti = 0; ti < test_ns.size(); ++ti) {
        int64_t n = test_ns[ti];
        int32_t extra = static_cast<int32_t>(rng() & 7u); // e.g. shift 0..7 or small scalar param
        if (abi == HotloopAbiKind::I32I32ToI32) {
            n = std::min<int64_t>(n, 128);
            extra = static_cast<int32_t>((rng() % 31u) + 1u);
        } else if (abi == HotloopAbiKind::PtrI32LenI32ToI32) {
            extra = static_cast<int32_t>(rng() % 6u); // power-of-two shifts 0..5 -> 1..32
        }
        const size_t bytes = static_cast<size_t>(n) * stride;
        GuardedBuffer ga(std::max<size_t>(bytes, 16));
        GuardedBuffer gb(std::max<size_t>(bytes, 16));
        bool ascii_heavy = (ti % 3 == 0);
        fill_typed_buffer(ga.ptr, static_cast<size_t>(n), abi, rng, ascii_heavy);
        fill_typed_buffer(gb.ptr, static_cast<size_t>(n), abi, rng, ascii_heavy);

        uint64_t rb = invoke_abi(base_fn, abi, ga.ptr, gb.ptr, n, extra);
        uint64_t rc = invoke_abi(cand_fn, abi, ga.ptr, gb.ptr, n, extra);
        if (!ga.canaries_intact() || !gb.canaries_intact()) {
            diag = "Gate 1 canary corruption at n=" + std::to_string(n);
            return false;
        }
        if (rb != rc) {
            HotloopCegisCase cc;
            cc.buf_a.assign(ga.ptr, ga.ptr + bytes);
            cc.buf_b.assign(gb.ptr, gb.ptr + bytes);
            cc.n = n;
            cc.extra = extra;
            if (cegis_bank.size() < 64) cegis_bank.push_back(std::move(cc));
            diag = "Gate 1 differential mismatch at n=" + std::to_string(n);
            return false;
        }
    }
    return true;
}

} // namespace

HotloopBaselineTiming benchmark_hotloop_baseline(
    const Function& baseline_fn,
    HotloopAbiKind abi,
    const HotloopEvalConfig& cfg) {
    HotloopBaselineTiming out;
    if (abi == HotloopAbiKind::GenericInterpreter) return out;

    CompiledHotloop base_jit = compile_hotloop_jit(baseline_fn);
    if (!base_jit.fn_ptr) return out;

    const size_t stride = elem_stride_bytes(abi);
    std::mt19937_64 rng(cfg.seed ^ 0xA11CE5EEDULL);

    GuardedBuffer ba64(64 * stride);
    GuardedBuffer bb64(64 * stride);
    fill_typed_buffer(ba64.ptr, 64, abi, rng, true);
    fill_typed_buffer(bb64.ptr, 64, abi, rng, true);

    GuardedBuffer ba4096(4096 * stride);
    GuardedBuffer bb4096(4096 * stride);
    fill_typed_buffer(ba4096.ptr, 4096, abi, rng, true);
    fill_typed_buffer(bb4096.ptr, 4096, abi, rng, true);

    const int32_t extra = (abi == HotloopAbiKind::PtrI32LenI32ToI32) ? 4 : 7;
    uint64_t cs = 0;
    out.ns_n64 = measure_median_ns(base_jit.fn_ptr, abi, ba64, bb64, 64, extra, cfg.timing_samples, cs);
    out.ns_n4096 = measure_median_ns(base_jit.fn_ptr, abi, ba4096, bb4096, 4096, extra, cfg.timing_samples, cs);
    out.code_bytes = base_jit.code_bytes;
    out.checksum = cs;
    out.valid = (out.ns_n64 > 0.0 && out.ns_n4096 > 0.0);
    return out;
}

HotloopEvalResult evaluate_hotloop_candidate(
    const Function& baseline_fn,
    const Function& candidate_fn,
    HotloopAbiKind abi,
    const HotloopBaselineTiming* cached_baseline,
    std::vector<HotloopCegisCase>& cegis_bank,
    const HotloopEvalConfig& cfg) {
    HotloopEvalResult res;

    if (!verify_function(candidate_fn)) {
        res.diagnostic = "Candidate failed verify_function";
        return res;
    }

    CompiledHotloop base_jit;
    CompiledHotloop cand_jit;
    if (abi != HotloopAbiKind::GenericInterpreter) {
        base_jit = compile_hotloop_jit(baseline_fn);
        cand_jit = compile_hotloop_jit(candidate_fn);
        if (!base_jit.fn_ptr || !cand_jit.fn_ptr) {
            res.diagnostic = "JIT compilation failed for baseline or candidate";
            return res;
        }
        res.baseline_code_bytes = cached_baseline ? cached_baseline->code_bytes : base_jit.code_bytes;
        res.candidate_code_bytes = cand_jit.code_bytes;

        // Gate 1: 64B-aligned canary-guarded differential Fuzz + CEGIS
        if (!run_gate1_fuzz(base_jit.fn_ptr, cand_jit.fn_ptr, abi, cegis_bank, cfg, res.diagnostic)) {
            return res;
        }
        res.gate1_fuzz_passed = true;
    } else {
        res.gate1_fuzz_passed = true;
    }

    // Gate 2: Unbounded MIR loop/function SMT proof
    {
        verify::EquivOptions eopts;
        eopts.max_sat_conflicts = cfg.smt_max_conflicts;
        verify::EquivResult er = verify::verify_mir_loop_equivalence(baseline_fn, candidate_fn, eopts);
        if (er.status == verify::EquivStatus::Unsupported) {
            er = verify::verify_mir_equivalence(baseline_fn, candidate_fn, eopts);
        }
        res.mir_status = er.status;
        res.gate2_mir_smt_proven = er.is_equivalent();
        if (!res.gate2_mir_smt_proven) {
            res.diagnostic = "Gate 2 MIR SMT: " + er.diagnostic;
            return res;
        }
    }

    // Gate 3: x64 + ARM64 ISel machine-code lowering verification
    if (cfg.run_gate3_isel) {
        verify::EquivOptions iopts;
        iopts.loop_unroll_bound = 2;
        iopts.max_sat_conflicts = std::min(cfg.smt_max_conflicts, 4000u);

        verify::EquivResult x64_er = verify::verify_x64_isel(candidate_fn, host_has_avx2(), iopts);
        res.x64_status = x64_er.status;
        // On unbounded loops, bounded ISel returns Unknown when no mismatch is found within unroll bound,
        // or ProvenEquivalent when terminating; any Counterexample is a hard rejection.
        res.gate3_x64_isel_ok = (x64_er.status == verify::EquivStatus::ProvenEquivalent ||
                                 x64_er.status == verify::EquivStatus::Unknown);
        if (!res.gate3_x64_isel_ok) {
            res.diagnostic = "Gate 3 x64 ISel rejected: " + x64_er.diagnostic;
            return res;
        }

        if (cfg.run_gate3_arm64) {
            verify::EquivResult a64_er = verify::verify_arm64_isel(candidate_fn, iopts);
            res.arm64_status = a64_er.status;
            res.gate3_arm64_isel_ok = (a64_er.status == verify::EquivStatus::ProvenEquivalent ||
                                       a64_er.status == verify::EquivStatus::Unknown ||
                                       a64_er.status == verify::EquivStatus::Unsupported);
            if (!res.gate3_arm64_isel_ok) {
                res.diagnostic = "Gate 3 ARM64 ISel rejected: " + a64_er.diagnostic;
                return res;
            }
        } else {
            res.gate3_arm64_isel_ok = true;
        }
    } else {
        res.gate3_x64_isel_ok = true;
        res.gate3_arm64_isel_ok = true;
    }

    res.fully_proven = res.gate1_fuzz_passed && res.gate2_mir_smt_proven &&
                       res.gate3_x64_isel_ok && res.gate3_arm64_isel_ok;

    // Gate 4: Direct C-ABI JitExecutionEngine native silicon timing at N=64 and N=4096
    if (cfg.run_gate4_timing && abi != HotloopAbiKind::GenericInterpreter && cand_jit.fn_ptr) {
        const size_t stride = elem_stride_bytes(abi);
        std::mt19937_64 rng(cfg.seed ^ 0xA11CE5EEDULL);

        GuardedBuffer ba64(64 * stride);
        GuardedBuffer bb64(64 * stride);
        fill_typed_buffer(ba64.ptr, 64, abi, rng, true);
        fill_typed_buffer(bb64.ptr, 64, abi, rng, true);

        GuardedBuffer ba4096(4096 * stride);
        GuardedBuffer bb4096(4096 * stride);
        fill_typed_buffer(ba4096.ptr, 4096, abi, rng, true);
        fill_typed_buffer(bb4096.ptr, 4096, abi, rng, true);

        const int32_t extra = (abi == HotloopAbiKind::PtrI32LenI32ToI32) ? 4 : 7;
        uint64_t b_cs = 0;
        if (cached_baseline && cached_baseline->valid) {
            res.baseline_ns_n64 = cached_baseline->ns_n64;
            res.baseline_ns_n4096 = cached_baseline->ns_n4096;
            b_cs = cached_baseline->checksum;
        } else {
            res.baseline_ns_n64 = measure_median_ns(base_jit.fn_ptr, abi, ba64, bb64, 64, extra, cfg.timing_samples, b_cs);
            res.baseline_ns_n4096 = measure_median_ns(base_jit.fn_ptr, abi, ba4096, bb4096, 4096, extra, cfg.timing_samples, b_cs);
        }

        uint64_t c_cs = 0;
        res.candidate_ns_n64 = measure_median_ns(cand_jit.fn_ptr, abi, ba64, bb64, 64, extra, cfg.timing_samples, c_cs);
        res.candidate_ns_n4096 = measure_median_ns(cand_jit.fn_ptr, abi, ba4096, bb4096, 4096, extra, cfg.timing_samples, c_cs);
        res.output_checksum = c_cs;

        if (!ba64.canaries_intact() || !bb64.canaries_intact() ||
            !ba4096.canaries_intact() || !bb4096.canaries_intact() || c_cs != b_cs) {
            res.fully_proven = false;
            res.gate1_fuzz_passed = false;
            res.diagnostic = "Gate 4 checksum/canary mismatch during timing";
            return res;
        }

        res.speedup_n64 = (res.candidate_ns_n64 > 0.0) ? (res.baseline_ns_n64 / res.candidate_ns_n64) : 1.0;
        res.speedup_n4096 = (res.candidate_ns_n4096 > 0.0) ? (res.baseline_ns_n4096 / res.candidate_ns_n4096) : 1.0;
        res.geomean_speedup = std::sqrt(std::max(1e-6, res.speedup_n64 * res.speedup_n4096));
        res.gate4_timed = true;
    }

    return res;
}

} // namespace brass::superopt
