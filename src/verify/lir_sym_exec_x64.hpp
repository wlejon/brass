#pragma once

#include "bv_solver.hpp"
#include <brass/codegen/lir.hpp>

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace brass::verify::x64_lir_detail {

struct LirFlagsState {
    BVNodeId zf = 0;
    BVNodeId sf = 0;
    BVNodeId of = 0;
    BVNodeId cf = 0;
    BVNodeId pf = 0;
};

struct LirSymMemStore {
    BVNodeId addr = 0;
    uint32_t size = 8;
    BVNodeId val = 0;
};

struct LirInitEnv {
    BVNodeId gpr_init[16]{};
    BVNodeId xmm_lo_init[16]{};
    BVNodeId xmm_hi_init[16]{};
    LirFlagsState flags_init{};
    std::unordered_map<uint32_t, BVNodeId> vreg_init;
    std::unordered_map<int32_t, BVNodeId> spill_init;
    std::unordered_map<int32_t, BVNodeId> local_init;

    struct MemReadEntry {
        BVNodeId addr;
        uint32_t size;
        BVNodeId val;
    };
    std::vector<MemReadEntry> mem_reads;

    void init_defaults(BVContext& ctx) {
        for (uint8_t i = 0; i < 16; ++i) {
            auto g = static_cast<x64::GPR>(i);
            gpr_init[i] = ctx.make_var(std::string(x64::to_string(g, x64::OperandSize::Qword)), 64, false);
        }
        for (uint8_t i = 0; i < 16; ++i) {
            auto x = static_cast<x64::XMM>(i);
            std::string xname(x64::to_string(x));
            xmm_lo_init[i] = ctx.make_var(xname + "_lo", 64, true);
            xmm_hi_init[i] = ctx.make_var(xname + "_hi", 64, true);
        }
        flags_init.zf = ctx.make_var("init_zf", 1, false);
        flags_init.sf = ctx.make_var("init_sf", 1, false);
        flags_init.of = ctx.make_var("init_of", 1, false);
        flags_init.cf = ctx.make_var("init_cf", 1, false);
        flags_init.pf = ctx.make_var("init_pf", 1, false);
    }

    BVNodeId get_vreg_init(BVContext& ctx, uint32_t id) {
        auto it = vreg_init.find(id);
        if (it != vreg_init.end()) return it->second;
        BVNodeId v = ctx.make_var("vreg" + std::to_string(id), 64, false);
        vreg_init[id] = v;
        return v;
    }

    BVNodeId get_spill_init(BVContext& ctx, int32_t slot) {
        auto it = spill_init.find(slot);
        if (it != spill_init.end()) return it->second;
        BVNodeId v = ctx.make_var("spill_" + std::to_string(slot), 64, false);
        spill_init[slot] = v;
        return v;
    }

    BVNodeId get_local_init(BVContext& ctx, int32_t off) {
        auto it = local_init.find(off);
        if (it != local_init.end()) return it->second;
        BVNodeId v = ctx.make_var("local_" + std::to_string(off), 64, false);
        local_init[off] = v;
        return v;
    }

    BVNodeId read_init_mem(BVContext& ctx, BVNodeId addr, uint32_t sz) {
        uint32_t bits = sz * 8;
        for (const auto& e : mem_reads) {
            if (e.addr == addr && e.size == sz) return e.val;
        }
        BVNodeId v = ctx.make_var("lirmem_" + std::to_string(mem_reads.size()), bits, false);
        for (const auto& e : mem_reads) {
            if (e.size == sz) {
                BVNodeId eq = ctx.make_binary(BVOp::Eq, addr, e.addr, 1);
                v = ctx.make_ite(eq, e.val, v);
            }
        }
        mem_reads.push_back({addr, sz, v});
        return v;
    }
};

struct LirExecState {
    bool supported = true;
    std::string error_msg;

    BVNodeId gpr[16]{};
    BVNodeId xmm_lo[16]{};
    BVNodeId xmm_hi[16]{};
    LirFlagsState flags{};
    std::unordered_map<uint32_t, BVNodeId> vregs;
    std::unordered_map<int32_t, BVNodeId> spill_slots;
    std::unordered_map<int32_t, BVNodeId> local_slots;
    std::vector<LirSymMemStore> mem_stores;

    bool flags_defined = true;
    bool has_branch = false;
    BVNodeId branch_taken = 0;
    uint32_t taken_label = UINT32_MAX;
    uint32_t fallthrough_label = UINT32_MAX;
};

LirExecState execute_x64_lir_block(
    BVContext& ctx,
    const codegen::LirBlock& block,
    LirInitEnv& env,
    std::string_view side_prefix);

} // namespace brass::verify::x64_lir_detail
