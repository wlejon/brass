#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace brass::verify {

struct Arm64WordInfo {
    size_t pc = 0;
    uint32_t word = 0;
    bool is_branch = false;
    bool is_cond_branch = false;
    size_t branch_target = 0;
    bool is_ret = false;
    bool is_trap = false;
};

struct Arm64McBlock {
    size_t start = 0;
    std::vector<Arm64WordInfo> insns;
    std::vector<size_t> succs;
};

struct Arm64McCfg {
    std::vector<Arm64McBlock> blocks;
    std::unordered_map<size_t, size_t> leader_to_idx;
    std::vector<size_t> rpo_order;
    std::vector<size_t> rpo_pos;
};

int64_t arm64_sign_extend(uint64_t val, unsigned bits);
bool decode_arm64_logical_imm(uint32_t sf, uint32_t N, uint32_t immr, uint32_t imms, uint64_t& out);
bool build_arm64_mc_cfg(const std::vector<uint8_t>& bytes, Arm64McCfg& cfg, std::string& err);

} // namespace brass::verify
