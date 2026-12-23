#include <brass/verify/gpu_proof_receipt.hpp>

#include <cstring>
#include <string_view>

namespace brass {
std::string_view codegen_fingerprint() noexcept;
std::string_view gpu_codegen_fingerprint() noexcept;
} // namespace brass

namespace brass::verify {

namespace {

constexpr uint32_t kReceiptSchemaVersionV1 = 1;
constexpr uint32_t kReceiptSchemaVersionV2 = 2;
constexpr size_t kSerializedReceiptBytesV1 = 71;
constexpr size_t kSerializedReceiptBytesV2 = 95;

class Hash128 {
public:
    void mix_u64(uint64_t v) noexcept {
        lo_ ^= splitmix64(v);
        lo_ *= 0x9E3779B97F4A7C15ULL;
        hi_ ^= splitmix64(v ^ 0xBF58476D1CE4E5B9ULL);
        hi_ = (hi_ << 27) | (hi_ >> 37);
        hi_ *= 0x94D049BB133111EBULL;
    }

    void mix_u32(uint32_t v) noexcept { mix_u64(static_cast<uint64_t>(v)); }
    void mix_i32(int32_t v) noexcept { mix_u64(static_cast<uint64_t>(static_cast<uint32_t>(v))); }

    std::pair<uint64_t, uint64_t> finish() const noexcept {
        return {splitmix64(lo_ ^ hi_), splitmix64(hi_ ^ (lo_ + 0x517CC1B727220A95ULL))};
    }

private:
    static uint64_t splitmix64(uint64_t x) noexcept {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }

    uint64_t lo_ = 0xCBF29CE484222325ULL;
    uint64_t hi_ = 0x100000001B3ULL;
};

void write_u32_le(std::vector<uint8_t>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

void write_u64_le(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

bool read_u32_le(std::span<const uint8_t> in, size_t& pos, uint32_t& out) noexcept {
    if (pos + 4 > in.size()) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(in[pos++]) << (8 * i);
    out = v;
    return true;
}

bool read_u64_le(std::span<const uint8_t> in, size_t& pos, uint64_t& out) noexcept {
    if (pos + 8 > in.size()) return false;
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(in[pos++]) << (8 * i);
    out = v;
    return true;
}

bool fail_receipt(std::string* err_out, const char* msg) {
    if (err_out) *err_out = msg;
    return false;
}

} // namespace

std::pair<uint64_t, uint64_t> hash_spirv_words(std::span<const uint32_t> words) noexcept {
    Hash128 h;
    h.mix_u64(words.size());
    for (uint32_t w : words) h.mix_u32(w);
    return h.finish();
}

std::pair<uint64_t, uint64_t> hash_gpu_contract(const GpuKernelContract& contract) noexcept {
    Hash128 h;
    h.mix_u32(static_cast<uint32_t>(contract.stage));
    h.mix_u32(contract.local_size_x);
    h.mix_u32(contract.local_size_y);
    h.mix_u32(contract.local_size_z);
    h.mix_u64(contract.buffers.size());
    for (const auto& b : contract.buffers) {
        h.mix_u32(b.param_index);
        h.mix_u64(b.static_byte_size);
        h.mix_i32(b.length_param_index);
        h.mix_u32(b.elem_bytes);
        h.mix_u32(b.base_alignment);
        h.mix_i32(b.length_param_index2);
        h.mix_i32(b.length_param_index3);
        h.mix_u32(b.elem_scale);
        h.mix_u32(b.elem_offset);
    }
    h.mix_u64(contract.param_constraints.size());
    for (const auto& c : contract.param_constraints) {
        h.mix_u32(c.param_index);
        h.mix_u32(c.rhs_param_index);
        h.mix_u64(c.min_val);
        h.mix_u64(c.max_val);
        h.mix_u32(c.divisor_param);
        h.mix_u32(c.divisor_const);
    }
    return h.finish();
}

std::pair<uint64_t, uint64_t> hash_gpu_proof_bundle(std::span<const SatProof> proofs) noexcept {
    Hash128 h;
    h.mix_u64(0x47505550524F4F46ULL); // "GPUPROOF"
    h.mix_u64(proofs.size());
    for (const SatProof& p : proofs) {
        const auto [plo, phi] = hash_sat_proof(p);
        h.mix_u64(plo);
        h.mix_u64(phi);
    }
    return h.finish();
}

uint64_t current_codegen_fingerprint_hash() noexcept {
    const std::string_view fp = brass::gpu_codegen_fingerprint();
    Hash128 h;
    h.mix_u64(fp.size());
    for (char ch : fp) h.mix_u32(static_cast<unsigned char>(ch));
    return h.finish().first;
}

GpuProofReceipt issue_gpu_proof_receipt(
    std::span<const uint32_t> spirv_words,
    const GpuKernelContract& contract,
    const GpuMemorySafetyResult& mem,
    const BarrierUniformityResult& bar,
    HardeningTier tier,
    uint32_t clamped_accesses) noexcept {
    GpuProofReceipt r;
    r.schema_version = kReceiptSchemaVersionV1;
    const auto [spv_lo, spv_hi] = hash_spirv_words(spirv_words);
    const auto [ctr_lo, ctr_hi] = hash_gpu_contract(contract);
    r.spirv_hash_lo = spv_lo;
    r.spirv_hash_hi = spv_hi;
    r.contract_hash_lo = ctr_lo;
    r.contract_hash_hi = ctr_hi;
    r.codegen_fp_hash = current_codegen_fingerprint_hash();
    r.memory_status = static_cast<uint8_t>(mem.status);
    r.barrier_status = static_cast<uint8_t>(bar.status);
    r.hardening_tier = static_cast<uint8_t>(tier);
    r.global_accesses_proven = mem.global_accesses_proven;
    r.shared_accesses_proven = mem.shared_accesses_proven;
    r.alignments_proven = mem.alignments_proven;
    r.barriers_proven = bar.barriers_proven;
    r.clamped_accesses = clamped_accesses;
    return r;
}

GpuProofBundle issue_gpu_proof_bundle(
    std::span<const uint32_t> spirv_words,
    const GpuKernelContract& contract,
    const GpuMemorySafetyResult& mem,
    const BarrierUniformityResult& bar,
    std::vector<SatProof> sat_proofs,
    HardeningTier tier,
    uint32_t clamped_accesses) {
    GpuProofBundle bundle;
    bundle.receipt = issue_gpu_proof_receipt(spirv_words, contract, mem, bar, tier, clamped_accesses);
    bundle.receipt.schema_version = kReceiptSchemaVersionV2;
    const auto [blo, bhi] = hash_gpu_proof_bundle(sat_proofs);
    bundle.receipt.proof_bundle_hash_lo = blo;
    bundle.receipt.proof_bundle_hash_hi = bhi;
    bundle.receipt.proof_count = static_cast<uint32_t>(sat_proofs.size());
    uint64_t total_steps = 0;
    for (const SatProof& p : sat_proofs) {
        total_steps += p.steps.size();
    }
    bundle.receipt.checked_proof_steps = static_cast<uint32_t>(
        total_steps > UINT32_MAX ? UINT32_MAX : total_steps);
    bundle.sat_proofs = std::move(sat_proofs);
    return bundle;
}

bool verify_gpu_proof_receipt(
    const GpuProofReceipt& receipt,
    std::span<const uint32_t> spirv_words,
    const GpuKernelContract& contract,
    std::string* err_out,
    bool require_pure_smt) {
    if (receipt.schema_version != kReceiptSchemaVersionV1 &&
        receipt.schema_version != kReceiptSchemaVersionV2) {
        return fail_receipt(err_out, "GPU proof receipt schema_version mismatch");
    }
    if (receipt.codegen_fp_hash != current_codegen_fingerprint_hash()) {
        return fail_receipt(err_out, "GPU proof receipt brass codegen_fingerprint mismatch");
    }
    const auto [spv_lo, spv_hi] = hash_spirv_words(spirv_words);
    if (receipt.spirv_hash_lo != spv_lo || receipt.spirv_hash_hi != spv_hi) {
        return fail_receipt(err_out, "GPU proof receipt SPIR-V hash mismatch");
    }
    const auto [ctr_lo, ctr_hi] = hash_gpu_contract(contract);
    if (receipt.contract_hash_lo != ctr_lo || receipt.contract_hash_hi != ctr_hi) {
        return fail_receipt(err_out, "GPU proof receipt GpuKernelContract hash mismatch");
    }
    if (receipt.barrier_status != static_cast<uint8_t>(EquivStatus::ProvenEquivalent)) {
        return fail_receipt(err_out, "GPU proof receipt barrier uniformity not proven");
    }
    const bool mem_proven = (receipt.memory_status == static_cast<uint8_t>(EquivStatus::ProvenEquivalent));
    const bool hybrid_ok = !require_pure_smt &&
                           (receipt.hardening_tier == static_cast<uint8_t>(HardeningTier::HybridSmtClamped)) &&
                           (receipt.memory_status != static_cast<uint8_t>(EquivStatus::Counterexample));
    if (require_pure_smt && !receipt.is_pure_proven()) {
        return fail_receipt(err_out, "GPU proof receipt is not pure SMT zero-overhead proven");
    }
    if (!mem_proven && !hybrid_ok) {
        return fail_receipt(err_out, "GPU proof receipt memory safety not proven");
    }
    if (receipt.schema_version >= kReceiptSchemaVersionV2 &&
        (receipt.proof_count == 0 || receipt.checked_proof_steps == 0)) {
        return fail_receipt(err_out, "GPU proof receipt v2 requires non-empty proof bundle metadata");
    }
    return true;
}

bool verify_gpu_proof_bundle(
    const GpuProofBundle& bundle,
    std::span<const uint32_t> spirv_words,
    const GpuKernelContract& contract,
    std::string* err_out,
    bool require_pure_smt) {
    if (!verify_gpu_proof_receipt(bundle.receipt, spirv_words, contract, err_out, require_pure_smt)) {
        return false;
    }
    if (bundle.receipt.schema_version < kReceiptSchemaVersionV2) {
        return fail_receipt(err_out, "GPU proof bundle requires schema_version >= 2");
    }
    if (bundle.sat_proofs.empty() || bundle.sat_proofs.size() != bundle.receipt.proof_count) {
        return fail_receipt(err_out, "GPU proof bundle SAT proof count mismatch");
    }
    const auto [blo, bhi] = hash_gpu_proof_bundle(bundle.sat_proofs);
    if (bundle.receipt.proof_bundle_hash_lo != blo || bundle.receipt.proof_bundle_hash_hi != bhi) {
        return fail_receipt(err_out, "GPU proof bundle SAT proof digest mismatch");
    }
    uint64_t total_steps = 0;
    for (size_t i = 0; i < bundle.sat_proofs.size(); ++i) {
        const SatProofCheckResult chk = verify_lrat_proof(bundle.sat_proofs[i]);
        if (!chk.valid) {
            if (err_out) {
                *err_out = "GPU proof bundle LRAT proof[" + std::to_string(i) +
                           "] failed verification: " + chk.diagnostic;
            }
            return false;
        }
        total_steps += chk.steps_checked;
    }
    const uint32_t clamped_steps = static_cast<uint32_t>(
        total_steps > UINT32_MAX ? UINT32_MAX : total_steps);
    if (clamped_steps != bundle.receipt.checked_proof_steps) {
        return fail_receipt(err_out, "GPU proof bundle checked step count mismatch");
    }
    return true;
}

std::vector<uint8_t> serialize_gpu_proof_receipt(const GpuProofReceipt& r) {
    const bool is_v2 = (r.schema_version >= kReceiptSchemaVersionV2);
    std::vector<uint8_t> out;
    out.reserve(is_v2 ? kSerializedReceiptBytesV2 : kSerializedReceiptBytesV1);
    out.push_back('B');
    out.push_back('G');
    out.push_back('P');
    out.push_back('R');
    write_u32_le(out, r.schema_version);
    write_u64_le(out, r.spirv_hash_lo);
    write_u64_le(out, r.spirv_hash_hi);
    write_u64_le(out, r.contract_hash_lo);
    write_u64_le(out, r.contract_hash_hi);
    write_u64_le(out, r.codegen_fp_hash);
    out.push_back(r.memory_status);
    out.push_back(r.barrier_status);
    out.push_back(r.hardening_tier);
    write_u32_le(out, r.global_accesses_proven);
    write_u32_le(out, r.shared_accesses_proven);
    write_u32_le(out, r.alignments_proven);
    write_u32_le(out, r.barriers_proven);
    write_u32_le(out, r.clamped_accesses);
    if (is_v2) {
        write_u64_le(out, r.proof_bundle_hash_lo);
        write_u64_le(out, r.proof_bundle_hash_hi);
        write_u32_le(out, r.proof_count);
        write_u32_le(out, r.checked_proof_steps);
    }
    return out;
}

bool deserialize_gpu_proof_receipt(std::span<const uint8_t> bytes, GpuProofReceipt& out) {
    if (bytes.size() != kSerializedReceiptBytesV1 && bytes.size() != kSerializedReceiptBytesV2) {
        return false;
    }
    if (bytes[0] != 'B' || bytes[1] != 'G' || bytes[2] != 'P' || bytes[3] != 'R') return false;
    size_t pos = 4;
    GpuProofReceipt r;
    if (!read_u32_le(bytes, pos, r.schema_version) ||
        !read_u64_le(bytes, pos, r.spirv_hash_lo) ||
        !read_u64_le(bytes, pos, r.spirv_hash_hi) ||
        !read_u64_le(bytes, pos, r.contract_hash_lo) ||
        !read_u64_le(bytes, pos, r.contract_hash_hi) ||
        !read_u64_le(bytes, pos, r.codegen_fp_hash)) {
        return false;
    }
    if (pos + 3 > bytes.size()) return false;
    r.memory_status = bytes[pos++];
    r.barrier_status = bytes[pos++];
    r.hardening_tier = bytes[pos++];
    if (!read_u32_le(bytes, pos, r.global_accesses_proven) ||
        !read_u32_le(bytes, pos, r.shared_accesses_proven) ||
        !read_u32_le(bytes, pos, r.alignments_proven) ||
        !read_u32_le(bytes, pos, r.barriers_proven) ||
        !read_u32_le(bytes, pos, r.clamped_accesses)) {
        return false;
    }
    if (r.schema_version == kReceiptSchemaVersionV1) {
        if (pos != bytes.size()) return false;
    } else if (r.schema_version == kReceiptSchemaVersionV2) {
        if (!read_u64_le(bytes, pos, r.proof_bundle_hash_lo) ||
            !read_u64_le(bytes, pos, r.proof_bundle_hash_hi) ||
            !read_u32_le(bytes, pos, r.proof_count) ||
            !read_u32_le(bytes, pos, r.checked_proof_steps) ||
            pos != bytes.size()) {
            return false;
        }
    } else {
        return false;
    }
    out = r;
    return true;
}

} // namespace brass::verify
