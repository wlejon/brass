#include "mc_decode_x64.hpp"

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

uint64_t read_u64_le(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    return v;
}

} // namespace

bool decode_x64_insn(const std::vector<uint8_t>& bytes, size_t pos, DecodedX64Insn& out, std::string& err) {
    out = DecodedX64Insn{};
    out.start = pos;
    const size_t len = bytes.size();
    if (pos >= len) { err = "x64 decode past end of buffer"; return false; }

    while (pos < len) {
        uint8_t b = bytes[pos];
        if (b == 0x66) { out.has_66 = true; ++pos; }
        else if (b == 0xF2) { out.has_f2 = true; ++pos; }
        else if (b == 0xF3) { out.has_f3 = true; ++pos; }
        else if (b == 0x2E || b == 0x3E) { ++pos; }
        else break;
    }
    if (pos >= len) { err = "truncated x64 prefix"; return false; }

    uint8_t p = bytes[pos];
    if (p == 0xC5) {
        if (out.has_66 || out.has_f2 || out.has_f3) { err = "legacy 66/F2/F3 prefix before 2-byte VEX"; return false; }
        if (pos + 2 >= len) { err = "truncated 2-byte VEX"; return false; }
        out.is_vex = true;
        uint8_t v1 = bytes[pos + 1];
        out.rex_r = (~(v1 >> 7)) & 1u;
        out.vex_vvvv = (~(v1 >> 3)) & 0xFu;
        out.vex_l = (v1 >> 2) & 1u;
        out.vex_pp = v1 & 3u;
        out.vex_map = 1;
        pos += 2;
    } else if (p == 0xC4) {
        if (out.has_66 || out.has_f2 || out.has_f3) { err = "legacy 66/F2/F3 prefix before 3-byte VEX"; return false; }
        if (pos + 3 >= len) { err = "truncated 3-byte VEX"; return false; }
        out.is_vex = true;
        uint8_t v1 = bytes[pos + 1], v2 = bytes[pos + 2];
        out.rex_r = (~(v1 >> 7)) & 1u;
        out.rex_x = (~(v1 >> 6)) & 1u;
        out.rex_b = (~(v1 >> 5)) & 1u;
        out.vex_map = v1 & 0x1Fu;
        out.rex_w = (v2 >> 7) & 1u;
        out.vex_vvvv = (~(v2 >> 3)) & 0xFu;
        out.vex_l = (v2 >> 2) & 1u;
        out.vex_pp = v2 & 3u;
        pos += 3;
    } else if ((p & 0xF0u) == 0x40u) {
        out.has_rex = true;
        out.rex_w = (p >> 3) & 1u;
        out.rex_r = (p >> 2) & 1u;
        out.rex_x = (p >> 1) & 1u;
        out.rex_b = p & 1u;
        ++pos;
    }
    if (pos >= len) { err = "truncated after REX/VEX"; return false; }

    auto parse_modrm = [&]() -> bool {
        if (pos >= len) { err = "truncated ModRM"; return false; }
        out.has_modrm = true;
        uint8_t m = bytes[pos++];
        uint8_t mod = (m >> 6) & 3u;
        out.reg = static_cast<uint8_t>(((m >> 3) & 7u) | (out.rex_r << 3));
        uint8_t rm_low = m & 7u;
        if (mod == 3u) {
            out.modrm.is_reg = true;
            out.modrm.rm_reg = static_cast<uint8_t>(rm_low | (out.rex_b << 3));
            return true;
        }
        out.modrm.is_reg = false;
        if (rm_low == 4u) {
            if (pos >= len) { err = "truncated SIB"; return false; }
            uint8_t sib = bytes[pos++];
            uint8_t scale = static_cast<uint8_t>(1u << ((sib >> 6) & 3u));
            uint8_t idx = static_cast<uint8_t>(((sib >> 3) & 7u) | (out.rex_x << 3));
            uint8_t base_low = sib & 7u;
            uint8_t base = static_cast<uint8_t>(base_low | (out.rex_b << 3));
            if (idx != 4u) {
                out.modrm.has_index = true;
                out.modrm.index_reg = idx;
                out.modrm.scale = scale;
            }
            if (mod == 0u && base_low == 5u) {
                if (pos + 4 > len) { err = "truncated SIB disp32"; return false; }
                out.modrm.disp = static_cast<int32_t>(read_u32_le(&bytes[pos]));
                pos += 4;
            } else {
                out.modrm.has_base = true;
                out.modrm.base_reg = base;
            }
        } else if (mod == 0u && rm_low == 5u) {
            if (pos + 4 > len) { err = "truncated RIP disp32"; return false; }
            out.modrm.rip_rel = true;
            out.modrm.disp = static_cast<int32_t>(read_u32_le(&bytes[pos]));
            pos += 4;
        } else {
            out.modrm.has_base = true;
            out.modrm.base_reg = static_cast<uint8_t>(rm_low | (out.rex_b << 3));
        }
        if (mod == 1u) {
            if (pos + 1 > len) { err = "truncated disp8"; return false; }
            out.modrm.disp = static_cast<int8_t>(bytes[pos++]);
        } else if (mod == 2u) {
            if (pos + 4 > len) { err = "truncated disp32"; return false; }
            out.modrm.disp = static_cast<int32_t>(read_u32_le(&bytes[pos]));
            pos += 4;
        }
        return true;
    };

    auto read_imm = [&](uint8_t sz) -> bool {
        if (pos + sz > len) { err = "truncated immediate"; return false; }
        out.imm_size = sz;
        if (sz == 1) out.imm = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(bytes[pos])));
        else if (sz == 2) { int16_t v = 0; std::memcpy(&v, &bytes[pos], 2); out.imm = static_cast<uint64_t>(static_cast<int64_t>(v)); }
        else if (sz == 4) out.imm = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(read_u32_le(&bytes[pos]))));
        else if (sz == 8) out.imm = read_u64_le(&bytes[pos]);
        pos += sz;
        return true;
    };

    if (out.is_vex) {
        out.op = bytes[pos++];
        if (out.vex_map == 1 && out.op == 0x77) { out.end = pos; return true; }
        if (!parse_modrm()) return false;
        const bool map1_has_imm8 = (out.vex_map == 1 &&
            (out.op == 0x70 || out.op == 0x71 || out.op == 0x72 || out.op == 0x73 ||
             out.op == 0xC2 || out.op == 0xC4 || out.op == 0xC5 || out.op == 0xC6));
        if ((out.vex_map == 3 || map1_has_imm8) && !read_imm(1)) return false;
        out.end = pos;
        return true;
    }

    uint8_t op = bytes[pos++];
    out.op = op;

    if (op == 0x0F) {
        if (pos >= len) { err = "truncated 0F escape"; return false; }
        out.esc = 1;
        uint8_t op2 = bytes[pos++];
        if (op2 == 0x38 || op2 == 0x3A) {
            if (pos >= len) { err = "truncated 0F38/0F3A escape"; return false; }
            out.esc = (op2 == 0x38) ? 2 : 3;
            out.op = bytes[pos++];
            if (!parse_modrm()) return false;
            if (out.esc == 3 && !read_imm(1)) return false;
            out.end = pos;
            return true;
        }
        out.op = op2;
        if (op2 == 0x0B) { out.is_trap = true; out.end = pos; return true; }
        if (op2 >= 0x80 && op2 <= 0x8F) {
            if (!read_imm(4)) return false;
            out.is_branch = true;
            out.is_cond_branch = true;
            out.cc = static_cast<uint8_t>(op2 & 0xFu);
            int64_t tgt = static_cast<int64_t>(pos) + static_cast<int64_t>(out.imm);
            if (tgt < 0 || static_cast<size_t>(tgt) >= len) { err = "Jcc rel32 out of bounds"; return false; }
            out.branch_target = static_cast<size_t>(tgt);
            out.end = pos;
            return true;
        }
        if (op2 == 0x1F || (op2 >= 0x40 && op2 <= 0x4F) || (op2 >= 0x90 && op2 <= 0x9F) ||
            op2 == 0xAF || op2 == 0xB6 || op2 == 0xB7 || op2 == 0xB8 || op2 == 0xBC ||
            op2 == 0xBD || op2 == 0xBE || op2 == 0xBF ||
            op2 == 0x10 || op2 == 0x11 || op2 == 0x12 || op2 == 0x28 || op2 == 0x29 ||
            op2 == 0x2A || op2 == 0x2C || op2 == 0x2E || op2 == 0x50 || op2 == 0x51 ||
            op2 == 0x54 || op2 == 0x56 || op2 == 0x57 || op2 == 0x58 || op2 == 0x59 ||
            op2 == 0x5A || op2 == 0x5B || op2 == 0x5C || op2 == 0x5D || op2 == 0x5E ||
            op2 == 0x5F || op2 == 0x60 || op2 == 0x63 || op2 == 0x64 || op2 == 0x65 ||
            op2 == 0x66 || op2 == 0x6B || op2 == 0x6E || op2 == 0x70 || op2 == 0x71 ||
            op2 == 0x72 || op2 == 0x73 || op2 == 0x74 || op2 == 0x75 || op2 == 0x76 ||
            op2 == 0x7E || op2 == 0xAC || op2 == 0xAD || op2 == 0xC2 || op2 == 0xC4 ||
            op2 == 0xC5 || op2 == 0xC6 || op2 == 0xD4 || op2 == 0xD5 || op2 == 0xD6 ||
            op2 == 0xD7 || op2 == 0xDB || op2 == 0xDF || op2 == 0xE6 || op2 == 0xEA ||
            op2 == 0xEB || op2 == 0xEE || op2 == 0xEF || op2 == 0xF8 || op2 == 0xF9 ||
            op2 == 0xFA || op2 == 0xFB || op2 == 0xFC || op2 == 0xFD || op2 == 0xFE) {
            if (!parse_modrm()) return false;
            if ((op2 == 0xAC || op2 == 0x70 || op2 == 0x71 || op2 == 0x72 || op2 == 0x73 ||
                 op2 == 0xC2 || op2 == 0xC4 || op2 == 0xC5 || op2 == 0xC6) &&
                !read_imm(1)) return false;
            out.end = pos;
            return true;
        }
        err = "unsupported 0F opcode 0x" + std::to_string(op2);
        return false;
    }

    if (op == 0x90 || op == 0x98 || op == 0x99 || op == 0xC9 || (op >= 0x50 && op <= 0x5F)) {
        out.end = pos;
        return true;
    }
    if (op == 0xC3) { out.is_ret = true; out.end = pos; return true; }
    if (op == 0xCC) { out.is_trap = true; out.end = pos; return true; }
    if ((op >= 0x70 && op <= 0x7F) || op == 0xEB) {
        if (!read_imm(1)) return false;
        out.is_branch = true;
        out.is_cond_branch = (op != 0xEB);
        out.cc = static_cast<uint8_t>(op & 0xFu);
        int64_t tgt = static_cast<int64_t>(pos) + static_cast<int64_t>(out.imm);
        if (tgt < 0 || static_cast<size_t>(tgt) >= len) { err = "short branch target out of bounds"; return false; }
        out.branch_target = static_cast<size_t>(tgt);
        out.end = pos;
        return true;
    }
    if (op == 0xE9) {
        if (!read_imm(4)) return false;
        out.is_branch = true;
        out.is_cond_branch = false;
        int64_t tgt = static_cast<int64_t>(pos) + static_cast<int64_t>(out.imm);
        if (tgt < 0 || static_cast<size_t>(tgt) >= len) { err = "JMP rel32 target out of bounds"; return false; }
        out.branch_target = static_cast<size_t>(tgt);
        out.end = pos;
        return true;
    }
    if (op >= 0xB8 && op <= 0xBF) {
        if (!read_imm(out.rex_w ? 8 : (out.has_66 ? 2 : 4))) return false;
        out.end = pos;
        return true;
    }
    if (op >= 0xB0 && op <= 0xB7) {
        if (!read_imm(1)) return false;
        out.end = pos;
        return true;
    }
    if (op <= 0x3B && (op & 7u) <= 3u) {
        if (!parse_modrm()) return false;
        out.end = pos;
        return true;
    }
    const uint8_t word_imm_sz = (!out.rex_w && out.has_66) ? 2 : 4;
    if (op <= 0x3D && ((op & 7u) == 4u || (op & 7u) == 5u)) {
        if (!read_imm((op & 1u) == 0u ? 1 : word_imm_sz)) return false;
        out.end = pos;
        return true;
    }
    if (op == 0x63 || op == 0x69 || op == 0x6B || op == 0x84 || op == 0x85 || op == 0x87 ||
        op == 0x88 || op == 0x89 || op == 0x8A || op == 0x8B || op == 0x8D) {
        if (!parse_modrm()) return false;
        if (op == 0x69 && !read_imm(word_imm_sz)) return false;
        if (op == 0x6B && !read_imm(1)) return false;
        out.end = pos;
        return true;
    }
    if (op == 0xA8 || op == 0xA9) {
        if (!read_imm(op == 0xA8 ? 1 : word_imm_sz)) return false;
        out.end = pos;
        return true;
    }
    if (op == 0x80 || op == 0x81 || op == 0x83 || op == 0xC6 || op == 0xC7) {
        if (!parse_modrm()) return false;
        uint8_t isz = (op == 0x81 || op == 0xC7) ? word_imm_sz : 1;
        if (!read_imm(isz)) return false;
        out.end = pos;
        return true;
    }
    if (op == 0xC0 || op == 0xC1 || op == 0xD0 || op == 0xD1 || op == 0xD2 || op == 0xD3) {
        if (!parse_modrm()) return false;
        if ((op == 0xC0 || op == 0xC1) && !read_imm(1)) return false;
        out.end = pos;
        return true;
    }
    if (op == 0xF6 || op == 0xF7) {
        if (!parse_modrm()) return false;
        if (((out.reg & 7u) == 0u || (out.reg & 7u) == 1u) &&
            !read_imm(op == 0xF6 ? 1 : word_imm_sz)) return false;
        out.end = pos;
        return true;
    }
    if (op == 0xFF) {
        if (!parse_modrm()) return false;
        out.end = pos;
        return true;
    }
    err = "unsupported x64 opcode 0x" + std::to_string(op);
    return false;
}

bool build_x64_mc_cfg(const std::vector<uint8_t>& bytes, X64McCfg& cfg, std::string& err) {
    cfg = X64McCfg{};
    if (bytes.empty()) { err = "Empty x64 machine code buffer"; return false; }

    std::set<size_t> leaders = {0};
    std::map<size_t, DecodedX64Insn> decoded;
    std::deque<size_t> work = {0};
    std::set<size_t> seen_pc = {0};
    while (!work.empty()) {
        size_t pc = work.front();
        work.pop_front();
        while (pc < bytes.size() && !decoded.count(pc)) {
            DecodedX64Insn ins;
            if (!decode_x64_insn(bytes, pc, ins, err)) {
                err = "x64 MC decode failed at offset " + std::to_string(pc) + ": " + err;
                return false;
            }
            decoded[pc] = ins;
            if (ins.is_branch) {
                leaders.insert(ins.branch_target);
                if (seen_pc.insert(ins.branch_target).second) work.push_back(ins.branch_target);
                if (ins.is_cond_branch) {
                    if (ins.end >= bytes.size()) { err = "Conditional branch falls off end of x64 buffer"; return false; }
                    leaders.insert(ins.end);
                    if (seen_pc.insert(ins.end).second) work.push_back(ins.end);
                }
                break;
            }
            if (ins.is_ret || ins.is_trap) break;
            pc = ins.end;
            if (pc >= bytes.size()) { err = "x64 code falls off end of buffer without ret/trap"; return false; }
        }
    }

    for (size_t lp : leaders) {
        if (!decoded.count(lp)) continue;
        cfg.leader_to_idx[lp] = cfg.blocks.size();
        X64McBlock blk;
        blk.start = lp;
        size_t pc = lp;
        while (decoded.count(pc)) {
            const DecodedX64Insn& ins = decoded.at(pc);
            blk.insns.push_back(ins);
            if (ins.is_branch) {
                blk.succs.push_back(ins.branch_target);
                if (ins.is_cond_branch) blk.succs.push_back(ins.end);
                break;
            }
            if (ins.is_ret || ins.is_trap) break;
            pc = ins.end;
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
