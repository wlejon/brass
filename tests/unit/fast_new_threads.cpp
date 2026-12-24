// Blocks of every size made, filled, handed between threads that come and go,
// checked and freed: none is given out twice, and none is lost to the next.

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Held {
    unsigned char* at;
    size_t bytes;
    unsigned char mark;
};

std::mutex g_mu;
std::vector<Held> g_passed;
std::atomic<int> g_bad{0};

uint32_t next(uint32_t& s) {
    s ^= s << 13, s ^= s >> 17, s ^= s << 5;
    return s;
}

Held make(uint32_t& s) {
    const uint32_t kind = next(s) % 100;
    const size_t bytes = kind < 70 ? next(s) % 200 : kind < 97 ? next(s) % 9000 : next(s) % 100000;
    Held h{static_cast<unsigned char*>(::operator new(bytes)), bytes, static_cast<unsigned char>(next(s))};
    if (reinterpret_cast<uintptr_t>(h.at) % 16) ++g_bad;
    std::memset(h.at, h.mark, bytes);
    return h;
}

void drop(const Held& h) {
    for (size_t i = 0; i < h.bytes; ++i)
        if (h.at[i] != h.mark) {
            ++g_bad;
            break;
        }
    ::operator delete(h.at);
}

void work(uint32_t seed, int steps) {
    uint32_t s = seed * 2654435761u + 1;
    std::vector<Held> mine;
    for (int i = 0; i < steps; ++i) {
        const uint32_t what = next(s) % 16;
        if (what < 8 || mine.empty()) {
            mine.push_back(make(s));
        } else if (what < 14) {
            const size_t k = next(s) % mine.size();
            drop(mine[k]);
            mine[k] = mine.back();
            mine.pop_back();
        } else {
            // Some to another thread, some from one.
            std::lock_guard<std::mutex> lock(g_mu);
            for (int n = 0; n < 8 && !mine.empty(); ++n) g_passed.push_back(mine.back()), mine.pop_back();
            for (int n = 0; n < 8 && !g_passed.empty(); ++n) {
                const size_t k = next(s) % g_passed.size();
                mine.push_back(g_passed[k]);
                g_passed[k] = g_passed.back();
                g_passed.pop_back();
            }
        }
        // All of one size at once, and none: pages fill, empty and move on.
        if (i % 5000 == 4999) {
            for (const Held& h : mine) drop(h);
            mine.clear();
            std::vector<std::unique_ptr<std::string>> many;
            for (int n = 0; n < 3000; ++n) many.push_back(std::make_unique<std::string>(40 + seed % 7, 'x'));
        }
    }
    for (const Held& h : mine) drop(h);
}

}  // namespace

int main() {
    uint32_t seed = 1;
    for (int round = 0; round < 12; ++round) {
        std::vector<std::thread> threads;
        for (int t = 0; t < 8; ++t) threads.emplace_back(work, seed++, 40000);
        for (std::thread& t : threads) t.join();
    }
    for (const Held& h : g_passed) drop(h);
    if (g_bad) std::printf("%d blocks were not as they were left\n", g_bad.load());
    else std::printf("every block as it was left\n");
    return g_bad ? 1 : 0;
}
