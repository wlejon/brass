#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace brass::verify {

struct DecodedX64Mem {
    bool is_reg = true;
    uint8_t rm_reg = 0;
    bool rip_rel = false;
    bool has_base = false;
    uint8_t base_reg = 0;
    bool has_index = false;
    uint8_t index_reg = 0;
    uint8_t scale = 1;
    int32_t disp = 0;
};

struct DecodedX64Insn {
    size_t start = 0;
    size_t end = 0;
    bool has_66 = false;
    bool has_f2 = false;
    bool has_f3 = false;
    bool has_rex = false;
    uint8_t rex_w = 0, rex_r = 0, rex_x = 0, rex_b = 0;
    bool is_vex = false;
    uint8_t vex_map = 0, vex_pp = 0, vex_vvvv = 0, vex_l = 0;
    uint8_t esc = 0; // 0 = 1-byte, 1 = 0F
    uint8_t op = 0;
    bool has_modrm = false;
    uint8_t reg = 0;
    DecodedX64Mem modrm;
    uint64_t imm = 0;
    uint8_t imm_size = 0;
    bool is_branch = false;
    bool is_cond_branch = false;
    uint8_t cc = 0;
    size_t branch_target = 0;
    bool is_ret = false;
    bool is_trap = false;
};

struct X64McBlock {
    size_t start = 0;
    std::vector<DecodedX64Insn> insns;
    std::vector<size_t> succs;
};

struct X64McCfg {
    std::vector<X64McBlock> blocks;
    std::unordered_map<size_t, size_t> leader_to_idx;
    std::vector<size_t> rpo_order;
    std::vector<size_t> rpo_pos;
};

bool decode_x64_insn(const std::vector<uint8_t>& bytes, size_t pos, DecodedX64Insn& out, std::string& err);
bool build_x64_mc_cfg(const std::vector<uint8_t>& bytes, X64McCfg& cfg, std::string& err);

} // namespace brass::verify
