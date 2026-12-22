#include "mc_decode_arm64.hpp"

#include <algorithm>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <set>

namespace brass::verify {

namespace {

uint32_t read_u32_le(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

bool classify_arm64_word(size_t pc, uint32_t w, size_t code_len, Arm64WordInfo& info, std::string& err) {
    info = Arm64WordInfo{pc, w, false, false, 0, false, false};
    if (w == 0xD65F03C0u) { info.is_ret = true; return true; }
    if ((w & 0xFFE0001Fu) == 0xD4200000u) { info.is_trap = true; return true; }
    if ((w & 0xFC000000u) == 0x14000000u) {
        int64_t off = arm64_sign_extend(w & 0x03FFFFFFu, 26) * 4;
        int64_t tgt = static_cast<int64_t>(pc) + off;
        if (tgt < 0 || static_cast<size_t>(tgt) + 4 > code_len || (tgt & 3) != 0) {
            err = "AArch64 B target out of bounds"; return false;
        }
        info.is_branch = true;
        info.branch_target = static_cast<size_t>(tgt);
        return true;
    }
    if ((w & 0xFF000010u) == 0x54000000u) {
        int64_t off = arm64_sign_extend((w >> 5) & 0x7FFFFu, 19) * 4;
        int64_t tgt = static_cast<int64_t>(pc) + off;
        if (tgt < 0 || static_cast<size_t>(tgt) + 4 > code_len || (tgt & 3) != 0) {
            err = "AArch64 B.cond target out of bounds"; return false;
        }
        info.is_branch = true;
        info.is_cond_branch = true;
        info.branch_target = static_cast<size_t>(tgt);
        return true;
    }
    if ((w & 0x7E000000u) == 0x34000000u) {
        int64_t off = arm64_sign_extend((w >> 5) & 0x7FFFFu, 19) * 4;
        int64_t tgt = static_cast<int64_t>(pc) + off;
        if (tgt < 0 || static_cast<size_t>(tgt) + 4 > code_len || (tgt & 3) != 0) {
            err = "AArch64 CBZ/CBNZ target out of bounds"; return false;
        }
        info.is_branch = true;
        info.is_cond_branch = true;
        info.branch_target = static_cast<size_t>(tgt);
        return true;
    }
    if ((w & 0x7E000000u) == 0x36000000u) {
        int64_t off = arm64_sign_extend((w >> 5) & 0x3FFFu, 14) * 4;
        int64_t tgt = static_cast<int64_t>(pc) + off;
        if (tgt < 0 || static_cast<size_t>(tgt) + 4 > code_len || (tgt & 3) != 0) {
            err = "AArch64 TBZ/TBNZ target out of bounds"; return false;
        }
        info.is_branch = true;
        info.is_cond_branch = true;
        info.branch_target = static_cast<size_t>(tgt);
        return true;
    }
    return true;
}

} // namespace

int64_t arm64_sign_extend(uint64_t val, unsigned bits) {
    const uint64_t m = 1ULL << (bits - 1);
    return static_cast<int64_t>((val ^ m) - m);
}

bool decode_arm64_logical_imm(uint32_t sf, uint32_t N, uint32_t immr, uint32_t imms, uint64_t& out) {
    if (sf == 0 && N != 0) return false;
    uint32_t combined = (N << 6) | (~imms & 0x3Fu);
    int len = -1;
    for (int b = 6; b >= 1; --b) {
        if ((combined >> b) & 1u) { len = b; break; }
    }
    if (len < 1) return false;
    uint32_t esize = 1u << len;
    uint32_t levels = esize - 1u;
    uint32_t S = imms & levels;
    uint32_t R = immr & levels;
    if (S == levels) return false;
    uint32_t welem_ones = S + 1u;
    uint64_t welem = (welem_ones == 64u) ? ~0ULL : ((1ULL << welem_ones) - 1ULL);
    uint64_t mask = (esize == 64u) ? ~0ULL : ((1ULL << esize) - 1ULL);
    uint64_t rot = (R == 0u) ? welem : (((welem >> R) | (welem << (esize - R))) & mask);
    uint64_t rep = 0;
    const uint32_t total = sf ? 64u : 32u;
    for (uint32_t pos = 0; pos < total; pos += esize) rep |= (rot << pos);
    out = rep;
    return true;
}

bool build_arm64_mc_cfg(const std::vector<uint8_t>& bytes, Arm64McCfg& cfg, std::string& err) {
    cfg = Arm64McCfg{};
    if (bytes.empty() || (bytes.size() & 3u) != 0) {
        err = "Invalid AArch64 machine code buffer size";
        return false;
    }

    std::set<size_t> leaders = {0};
    std::map<size_t, Arm64WordInfo> decoded;
    std::deque<size_t> work = {0};
    std::set<size_t> seen = {0};
    while (!work.empty()) {
        size_t pc = work.front();
        work.pop_front();
        while (pc + 4 <= bytes.size() && !decoded.count(pc)) {
            Arm64WordInfo info;
            if (!classify_arm64_word(pc, read_u32_le(&bytes[pc]), bytes.size(), info, err)) return false;
            decoded[pc] = info;
            if (info.is_branch) {
                leaders.insert(info.branch_target);
                if (seen.insert(info.branch_target).second) work.push_back(info.branch_target);
                if (info.is_cond_branch) {
                    if (pc + 8 > bytes.size()) { err = "AArch64 cond branch falls off end"; return false; }
                    leaders.insert(pc + 4);
                    if (seen.insert(pc + 4).second) work.push_back(pc + 4);
                }
                break;
            }
            if (info.is_ret || info.is_trap) break;
            pc += 4;
            if (pc + 4 > bytes.size()) { err = "AArch64 code falls off end without ret/brk"; return false; }
        }
    }

    for (size_t lp : leaders) {
        if (!decoded.count(lp)) continue;
        cfg.leader_to_idx[lp] = cfg.blocks.size();
        Arm64McBlock blk;
        blk.start = lp;
        size_t pc = lp;
        while (decoded.count(pc)) {
            const Arm64WordInfo& info = decoded.at(pc);
            blk.insns.push_back(info);
            if (info.is_branch) {
                blk.succs.push_back(info.branch_target);
                if (info.is_cond_branch) blk.succs.push_back(pc + 4);
                break;
            }
            if (info.is_ret || info.is_trap) break;
            pc += 4;
            if (leaders.count(pc)) { blk.succs.push_back(pc); break; }
        }
        cfg.blocks.push_back(std::move(blk));
    }

    std::vector<uint8_t> vis(cfg.blocks.size(), 0);
    std::function<void(size_t)> dfs = [&](size_t bi) {
        if (bi >= cfg.blocks.size() || vis[bi]) return;
        vis[bi] = 1;
        for (size_t s : cfg.blocks[bi].succs) {
            auto it = cfg.leader_to_idx.find(s);
            if (it != cfg.leader_to_idx.end()) dfs(it->second);
        }
        cfg.rpo_order.push_back(bi);
    };
    dfs(0);
    std::reverse(cfg.rpo_order.begin(), cfg.rpo_order.end());
    cfg.rpo_pos.assign(cfg.blocks.size(), SIZE_MAX);
    for (size_t i = 0; i < cfg.rpo_order.size(); ++i) cfg.rpo_pos[cfg.rpo_order[i]] = i;
    return true;
}

} // namespace brass::verify
