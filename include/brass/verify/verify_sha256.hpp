#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace brass::verify {

struct Sha256Digest {
    std::array<uint8_t, 32> bytes{};

    bool operator==(const Sha256Digest& o) const noexcept = default;
    bool is_zero() const noexcept {
        for (uint8_t b : bytes) {
            if (b != 0) return false;
        }
        return true;
    }
    std::string hex() const;
};

/// Minimal zero-dependency FIPS 180-4 SHA-256 implementation.
class Sha256 {
public:
    Sha256() noexcept;

    void reset() noexcept;
    void update(std::span<const uint8_t> data) noexcept;
    void update(std::string_view s) noexcept;
    void update_u32_le(uint32_t v) noexcept;
    void update_u64_le(uint64_t v) noexcept;

    Sha256Digest finish() const noexcept;

private:
    void compress(const uint8_t block[64]) noexcept;

    uint32_t state_[8]{};
    uint8_t buffer_[64]{};
    size_t buffer_len_ = 0;
    uint64_t total_bytes_ = 0;
};

Sha256Digest sha256_bytes(std::span<const uint8_t> data) noexcept;
Sha256Digest sha256_string(std::string_view s) noexcept;

} // namespace brass::verify
