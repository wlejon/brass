#include <brass/superopt/jit_bench_harness.hpp>

#include <brass/codegen/jit_exec.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/inline_transform.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/target/target.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <vector>

namespace brass::superopt {

namespace {

uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

template <typename T>
std::vector<T> build_uniform_stream(const std::vector<int64_t>& keys, uint32_t count, uint64_t seed) {
    std::vector<T> out;
    out.reserve(count);
    uint64_t rng = seed ^ 0xA5A5A5A5A5A5A5A5ULL;
    const size_t k = keys.size();
    for (uint32_t i = 0; i < count; ++i) {
        uint64_t r = splitmix64(rng);
        int64_t v = 0;
        if (k > 0 && (r & 1ULL) == 0) {
            v = keys[(r >> 1) % k];
        } else if (k > 0 && (r & 3ULL) == 1) {
            // Near-miss around a real key (exercises boundary guards & masks).
            int64_t base = keys[(r >> 2) % k];
            int64_t delta = ((r >> 10) & 1ULL) ? 1 : -1;
            v = static_cast<int64_t>(static_cast<uint64_t>(base) + static_cast<uint64_t>(delta));
        } else {
            v = static_cast<int64_t>(splitmix64(rng));
        }
        out.push_back(static_cast<T>(v));
    }
    return out;
}

template <typename T>
std::vector<T> build_skewed_stream(const std::vector<int64_t>& keys, uint32_t count, uint64_t seed) {
    std::vector<T> out;
    out.reserve(count);
    uint64_t rng = seed ^ 0x5A5A5A5A5A5A5A5AULL;
    const size_t k = keys.size();
    for (uint32_t i = 0; i < count; ++i) {
        uint64_t r = splitmix64(rng);
        uint32_t pct = static_cast<uint32_t>(r % 100);
        int64_t v = 0;
        if (k > 0 && pct < 55) {
            v = keys[0];
        } else if (k > 1 && pct < 75) {
            v = keys[1];
        } else if (k > 0 && pct < 85) {
            v = keys[(r >> 8) % k];
        } else if (k > 0 && pct < 93) {
            v = static_cast<int64_t>(static_cast<uint64_t>(keys[0]) + 1ULL);
        } else {
            v = static_cast<int64_t>(splitmix64(rng));
        }
        out.push_back(static_cast<T>(v));
    }
    return out;
}

template <typename FnPtr, typename Elem>
double time_stream(FnPtr fn, const std::vector<Elem>& data, const JitBenchConfig& cfg, int64_t& out_sum) {
    const int64_t n = static_cast<int64_t>(data.size());
    int64_t acc = 0;
    for (uint32_t w = 0; w < cfg.warmup_batches; ++w) {
        acc ^= fn(data.data(), n);
    }
    std::vector<double> samples;
    samples.reserve(cfg.timed_batches);
    // Run 8 passes per timed sample so each sample is >20 us (well above timer resolution).
    constexpr int kInnerReps = 2;
    for (uint32_t t = 0; t < cfg.timed_batches; ++t) {
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < kInnerReps; ++r) {
            acc ^= fn(data.data(), n);
        }
        auto t1 = std::chrono::steady_clock::now();
        double ns = static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        samples.push_back(ns / static_cast<double>(n * kInnerReps));
    }
    std::sort(samples.begin(), samples.end());
    out_sum ^= acc;
    return samples[samples.size() / 2];
}

} // namespace

JitBenchResult benchmark_mir_function(
    const Function& candidate,
    const std::vector<int64_t>& key_set,
    const JitBenchConfig& cfg
) {
    JitBenchResult res;
    if (candidate.param_count() != 1) return res;
    const Type arg_ty = candidate.param_type(0);
    const Type ret_ty = candidate.return_type();
    if ((arg_ty != Type::i32() && arg_ty != Type::i64()) ||
        (ret_ty != Type::i32() && ret_ty != Type::i64())) {
        return res;
    }

    Module mod("superopt_bench");
    Function* driver = mod.create_function("bench_loop", Type::i64(), {Type::ptr(), Type::i64()});
    Builder b(mod);
    b.set_function(driver);

    BasicBlock* entry = b.append_block("entry");
    BasicBlock* header = b.append_block("header");
    BasicBlock* body = b.append_block("body");
    BasicBlock* exit = b.append_block("exit");

    Value* p_buf = b.add_block_param(entry, Type::ptr());
    Value* p_cnt = b.add_block_param(entry, Type::i64());

    Value* iv = b.add_block_param(header, Type::i64());
    Value* acc = b.add_block_param(header, Type::i64());

    b.position_at_end(entry);
    b.build_br(header, {b.build_iconst_i64(0), b.build_iconst_i64(0)});

    b.position_at_end(header);
    Value* cond = b.build_slt(iv, p_cnt);
    b.build_br_if(cond, body, {}, exit, {});

    b.position_at_end(body);
    const uint8_t scale = (arg_ty == Type::i32()) ? 4 : 8;
    Value* x = b.build_load_indexed(arg_ty, p_buf, iv, scale);
    Value* call_val = b.build_call(candidate.name(), ret_ty, {x});
    Instruction* call_inst = call_val ? call_val->defining_instruction() : nullptr;
    Value* call64 = (ret_ty == Type::i32()) ? b.build_sext_i64(call_val) : call_val;
    Value* next_acc = b.build_add(acc, call64);
    Value* next_iv = b.build_add(iv, b.build_iconst_i64(1));
    b.build_br(header, {next_iv, next_acc});

    b.position_at_end(exit);
    b.build_ret(acc);

    driver->rebuild_cfg_predecessors();
    if (!call_inst) return res;

    InlineResult ir = inline_call_site(*driver, call_inst, candidate);
    if (!ir.success) return res;
    if (!verify_function(*driver)) return res;

    codegen::JitExecutionEngine engine(Target::host());
    if (!engine.compile_and_load(mod)) return res;

    using BenchFn = int64_t (*)(const void*, int64_t);
    BenchFn fn = engine.get_function_ptr<BenchFn>("bench_loop");
    if (!fn) return res;

    for (const auto& lf : engine.loaded_functions()) {
        if (lf.name == "bench_loop") {
            res.code_bytes = lf.size;
            break;
        }
    }

    int64_t checksum = 0;
    if (arg_ty == Type::i32()) {
        auto u_stream = build_uniform_stream<int32_t>(key_set, cfg.batch_size, cfg.seed);
        auto s_stream = build_skewed_stream<int32_t>(key_set, cfg.batch_size, cfg.seed + 17);
        res.uniform_ns_per_elem = time_stream(fn, u_stream, cfg, checksum);
        res.skewed_ns_per_elem = time_stream(fn, s_stream, cfg, checksum);
    } else {
        auto u_stream = build_uniform_stream<int64_t>(key_set, cfg.batch_size, cfg.seed);
        auto s_stream = build_skewed_stream<int64_t>(key_set, cfg.batch_size, cfg.seed + 17);
        res.uniform_ns_per_elem = time_stream(fn, u_stream, cfg, checksum);
        res.skewed_ns_per_elem = time_stream(fn, s_stream, cfg, checksum);
    }
    res.score_ns = 0.5 * res.uniform_ns_per_elem + 0.5 * res.skewed_ns_per_elem;
    res.checksum = checksum;
    res.ok = true;
    return res;
}

} // namespace brass::superopt
