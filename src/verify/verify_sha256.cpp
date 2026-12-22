#include <brass/verify/verify_sha256.hpp>
#include <cstring>

namespace brass::verify {

namespace {

constexpr uint32_t kK[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffa,  0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

inline constexpr uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

inline uint32_t load_be32(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

inline void store_be32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[3] = static_cast<uint8_t>(v & 0xFFu);
}

} // namespace

std::string Sha256Digest::hex() const {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint8_t b : bytes) {
        out.push_back(kHex[(b >> 4) & 0xFu]);
        out.push_back(kHex[b & 0xFu]);
    }
    return out;
}

Sha256::Sha256() noexcept {
    reset();
}

void Sha256::reset() noexcept {
    state_[0] = 0x6a09e667u;
    state_[1] = 0xbb67ae85u;
    state_[2] = 0x3c6ef372u;
    state_[3] = 0xa54ff53au;
    state_[4] = 0x510e527fu;
    state_[5] = 0x9b05688cu;
    state_[6] = 0x1f83d9abu;
    state_[7] = 0x5be0cd19u;
    buffer_len_ = 0;
    total_bytes_ = 0;
}

void Sha256::compress(const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = load_be32(block + i * 4);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state_[0];
    uint32_t b = state_[1];
    uint32_t c = state_[2];
    uint32_t d = state_[3];
    uint32_t e = state_[4];
    uint32_t f = state_[5];
    uint32_t g = state_[6];
    uint32_t h = state_[7];

    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
        const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }

    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
}

void Sha256::update(std::span<const uint8_t> data) noexcept {
    if (data.empty()) return;
    total_bytes_ += data.size();
    const uint8_t* ptr = data.data();
    size_t rem = data.size();

    if (buffer_len_ > 0) {
        const size_t take = (rem < (64u - buffer_len_)) ? rem : (64u - buffer_len_);
        std::memcpy(buffer_ + buffer_len_, ptr, take);
        buffer_len_ += take;
        ptr += take;
        rem -= take;
        if (buffer_len_ == 64u) {
            compress(buffer_);
            buffer_len_ = 0;
        }
    }

    while (rem >= 64u) {
        compress(ptr);
        ptr += 64u;
        rem -= 64u;
    }

    if (rem > 0) {
        std::memcpy(buffer_, ptr, rem);
        buffer_len_ = rem;
    }
}

void Sha256::update(std::string_view s) noexcept {
    update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(s.data()), s.size()));
}

void Sha256::update_u32_le(uint32_t v) noexcept {
    uint8_t b[4] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu)
    };
    update(b);
}

void Sha256::update_u64_le(uint64_t v) noexcept {
    uint8_t b[8] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu),
        static_cast<uint8_t>((v >> 32) & 0xFFu),
        static_cast<uint8_t>((v >> 40) & 0xFFu),
        static_cast<uint8_t>((v >> 48) & 0xFFu),
        static_cast<uint8_t>((v >> 56) & 0xFFu)
    };
    update(b);
}

Sha256Digest Sha256::finish() const noexcept {
    Sha256 tmp = *this;
    const uint64_t total_bits = tmp.total_bytes_ * 8ULL;
    const uint8_t pad_one = 0x80u;
    tmp.update(std::span<const uint8_t>(&pad_one, 1));
    static constexpr uint8_t kZeros[64] = {};
    if (tmp.buffer_len_ > 56u) {
        tmp.update(std::span<const uint8_t>(kZeros, 64u - tmp.buffer_len_));
    }
    if (tmp.buffer_len_ < 56u) {
        tmp.update(std::span<const uint8_t>(kZeros, 56u - tmp.buffer_len_));
    }
    uint8_t len_be[8];
    store_be32(len_be, static_cast<uint32_t>(total_bits >> 32));
    store_be32(len_be + 4, static_cast<uint32_t>(total_bits & 0xFFFFFFFFu));
    std::memcpy(tmp.buffer_ + 56u, len_be, 8u);
    tmp.compress(tmp.buffer_);
    tmp.buffer_len_ = 0;

    Sha256Digest out;
    for (int i = 0; i < 8; ++i) {
        store_be32(out.bytes.data() + i * 4, tmp.state_[i]);
    }
    return out;
}

Sha256Digest sha256_bytes(std::span<const uint8_t> data) noexcept {
    Sha256 h;
    h.update(data);
    return h.finish();
}

Sha256Digest sha256_string(std::string_view s) noexcept {
    Sha256 h;
    h.update(s);
    return h.finish();
}

} // namespace brass::verify
