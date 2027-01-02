#pragma once

#include <brass/codegen/lir.hpp>
#include <brass/target/target.hpp>
#include <array>
#include <vector>
#include <cstdint>
#include <cstddef>
#include <string_view>

namespace brass::codegen {

enum class EdgeKind : uint8_t {
    RAW,     // True data dependence
    WAR,     // Anti-dependence
    WAW,     // Output dependence
    MemRAW,  // Store -> Load memory hazard
    MemWAR,  // Load -> Store memory hazard
    MemWAW,  // Store -> Store memory hazard
    Barrier  // Scheduling barrier (calls, safepoints, volatile, terminators)
};

std::string_view to_string(EdgeKind kind) noexcept;

struct SchedEdge {
    uint32_t target_node = 0;
    EdgeKind kind = EdgeKind::RAW;
    uint32_t latency = 1;
    // The same edge's index in the other end's list (a succ's in its
    // target's preds, a pred's in its target's succs).
    uint32_t mirror = 0;
};

struct SchedNode {
    uint32_t id = 0;
    LirInst* inst = nullptr;
    uint32_t latency = 1;
    uint32_t height = 0;
    uint32_t depth = 0;
    bool is_pre_ra = true;
    bool is_load = false;
    bool is_store = false;
    bool is_barrier = false;

    std::vector<SchedEdge> preds;
    std::vector<SchedEdge> succs;

    uint32_t unscheduled_preds = 0;
};

class SchedDAG {
public:
    // `arch` is the target the block was selected for: what writes the
    // condition flags differs (x64 `add` does, AArch64 `add` does not).
    SchedDAG(LirBlock& block, Arch arch, bool is_pre_ra = true);

    // Points the DAG at another block, for a build that reuses the node and
    // edge storage of the last one.
    void rebind(LirBlock& block, bool is_pre_ra) noexcept {
        block_ = &block;
        is_pre_ra_ = is_pre_ra;
    }

    void build();

    const std::vector<SchedNode>& nodes() const noexcept { return nodes_; }
    std::vector<SchedNode>& nodes() noexcept { return nodes_; }
    const SchedNode& node(size_t i) const { return nodes_[i]; }
    SchedNode& node(size_t i) { return nodes_[i]; }
    size_t size() const noexcept { return nodes_.size(); }

    void add_edge(uint32_t from, uint32_t to, EdgeKind kind, uint32_t latency);

    struct MemoryRef {
        bool is_spill_slot = false;
        int32_t spill_slot_idx = -1;
        bool is_rbp_spill = false;
        int32_t rbp_offset = 0;
        bool is_heap_or_other = false;
        bool has_base = false;
        VReg base_vreg;
        PReg base_preg;
        int32_t disp = 0;
        bool has_index = false;
        uint8_t size = 8;
    };

private:
    struct UseLink {
        uint32_t node;
        uint32_t next;
    };

    LirBlock* block_;
    Arch arch_;
    bool is_pre_ra_;
    std::vector<SchedNode> nodes_;

    // Reusable per-block scratch state (avoid per-block heap allocations).
    std::array<uint32_t, 512> last_def_preg_{};
    std::array<uint32_t, 512> last_use_preg_{};
    std::array<uint32_t, 512> preg_stamp_{};
    uint32_t preg_stamp_cur_ = 0;
    std::vector<UseLink> use_links_;
    std::vector<uint32_t> uses_vregs_;
    std::vector<uint32_t> uses_pregs_;
    std::vector<uint32_t> defs_vregs_;
    std::vector<uint32_t> defs_pregs_;
    std::vector<uint32_t> last_flag_uses_;
    std::vector<uint32_t> mem_nodes_;
    std::vector<uint32_t> mem_ref_off_;
    std::vector<MemoryRef> mem_refs_;
    std::vector<uint32_t> full_barriers_;
    std::vector<uint32_t> call_barriers_;

    void build_nodes();
    void build_register_dependencies();
    void build_memory_dependencies();
    void build_barrier_dependencies();
    void compute_metrics();
};

uint32_t get_instruction_latency(const LirInst& inst);
bool is_scheduling_barrier(const LirInst& inst) noexcept;

} // namespace brass::codegen
