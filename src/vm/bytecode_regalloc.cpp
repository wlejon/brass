#include "bytecode_regalloc.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace brass::detail {

std::vector<const BranchTarget*> branch_targets_of(const Instruction& inst) {
    std::vector<const BranchTarget*> out;
    for_each_branch_target(inst, [&](const BranchTarget& t) { out.push_back(&t); });
    return out;
}

BlockLayout build_block_layout(const Function& fn) {
    BlockLayout layout;
    const BasicBlock* entry = fn.entry_block();
    layout.order.reserve(fn.blocks().size());
    if (entry) layout.order.push_back(entry);
    for (const BasicBlock* bb : fn.blocks()) {
        if (bb && bb != entry) layout.order.push_back(bb);
    }
    layout.index.reserve(fn.current_next_block_id());
    for (uint32_t i = 0; i < layout.order.size(); ++i) {
        layout.index.insert(layout.order[i], i);
    }

    auto block_index = [&](const BasicBlock* bb) -> uint32_t {
        const uint32_t* found = layout.index.find(bb);
        if (!found) {
            throw std::runtime_error("Function @" + std::string(fn.name()) +
                                     ": branch to a block that is not in the function");
        }
        return *found;
    };

    std::unordered_map<uint32_t, const BasicBlock*> resume_targets;
    for (const auto& [id, target] : fn.resume_points()) resume_targets.emplace(id, target);

    const size_t n = layout.order.size();
    layout.succs.assign(n, {});
    layout.preds.assign(n, {});
    for (uint32_t bi = 0; bi < n; ++bi) {
        auto add_edge = [&](const BasicBlock* to) {
            if (!to) return;
            uint32_t ti = block_index(to);
            auto& s = layout.succs[bi];
            if (std::find(s.begin(), s.end(), ti) == s.end()) {
                s.push_back(ti);
                layout.preds[ti].push_back(bi);
            }
        };
        // Only a block's terminator branches, and only a guard adds an
        // edge of its own.
        for (const Instruction* inst : *layout.order[bi]) {
            if (!inst) continue;
            for_each_branch_target(*inst, [&](const BranchTarget& t) { add_edge(t.block); });
            if (inst->opcode() == Opcode::guard && !resume_targets.empty()) {
                // A failing guard may re-enter this frame at its resume block.
                auto it = resume_targets.find(inst->resume_id());
                if (it != resume_targets.end()) add_edge(it->second);
            }
        }
    }
    return layout;
}

namespace {

struct ValueInfo {
    const Value* value = nullptr;
    uint32_t def_block = 0;
    uint32_t def_pos = 0;
    uint32_t lo = 0;
    uint32_t hi = 0;
    int32_t fixed_reg = -1; // entry block parameter i: register i
};

size_t type_class(Type t) { return static_cast<size_t>(t.kind()); }

constexpr uint32_t kLivenessChunkBits = 1024;
constexpr size_t kLivenessChunkWords = kLivenessChunkBits / 64;

// Iterative DFS postorder over all blocks (including unreachable components),
// plus each block's position in that postorder.
void compute_postorder(size_t nblocks, const std::vector<std::vector<uint32_t>>& succs, std::vector<uint32_t>& po,
                       std::vector<uint32_t>& po_pos) {
    po.clear();
    po.reserve(nblocks);
    po_pos.assign(nblocks, 0);
    std::vector<uint8_t> vis(nblocks, 0);
    std::vector<std::pair<uint32_t, uint32_t>> stack;
    stack.reserve(std::min<size_t>(nblocks, 4096));
    for (uint32_t root = 0; root < nblocks; ++root) {
        if (vis[root]) continue;
        vis[root] = 1;
        stack.emplace_back(root, 0u);
        while (!stack.empty()) {
            auto& top = stack.back();
            const uint32_t u = top.first;
            if (top.second < succs[u].size()) {
                const uint32_t v = succs[u][top.second++];
                if (!vis[v]) {
                    vis[v] = 1;
                    stack.emplace_back(v, 0u);
                }
            } else {
                po_pos[u] = static_cast<uint32_t>(po.size());
                po.push_back(u);
                stack.pop_back();
            }
        }
    }
}

// Backward bitset liveness fixpoint over `words` 64-bit lanes per block.
// Caller seeds `live_in`, `def_bits`, `dirty_po`, `touched_in_bi`, `touched_out_bi`,
// and `in_touched_list` before calling.
void run_backward_liveness(const BlockLayout& layout, size_t words, const std::vector<uint32_t>& po,
                           const std::vector<uint32_t>& po_pos, std::vector<uint64_t>& live_in,
                           const std::vector<uint64_t>& def_bits, std::vector<uint64_t>& dirty_po,
                           std::vector<uint64_t>& touched_in_bi, std::vector<uint64_t>& touched_out_bi,
                           std::vector<uint32_t>& in_touched_list) {
    const size_t po_words = dirty_po.size();
    uint64_t tmp_out[kLivenessChunkWords];
    bool any_changed = true;
    while (any_changed) {
        any_changed = false;
        for (size_t pw = 0; pw < po_words; ++pw) {
            while (dirty_po[pw]) {
                const uint32_t bit = static_cast<uint32_t>(std::countr_zero(dirty_po[pw]));
                dirty_po[pw] &= ~(1ULL << bit);
                const uint32_t pi = static_cast<uint32_t>((pw << 6) + bit);
                const uint32_t b = po[pi];
                const auto& succs = layout.succs[b];
                if (succs.empty()) continue;
                std::memset(tmp_out, 0, words * sizeof(uint64_t));
                for (uint32_t s : succs) {
                    const uint64_t* sin = live_in.data() + static_cast<size_t>(s) * words;
                    for (size_t w = 0; w < words; ++w) tmp_out[w] |= sin[w];
                }
                uint64_t* bin = live_in.data() + static_cast<size_t>(b) * words;
                const uint64_t* bdef = def_bits.data() + static_cast<size_t>(b) * words;
                bool changed_b = false;
                for (size_t w = 0; w < words; ++w) {
                    const uint64_t next = bin[w] | (tmp_out[w] & ~bdef[w]);
                    if (next != bin[w]) {
                        bin[w] = next;
                        changed_b = true;
                    }
                }
                if (changed_b) {
                    any_changed = true;
                    const uint64_t bmask = 1ULL << (b & 63);
                    if ((touched_in_bi[b >> 6] & bmask) == 0) {
                        touched_in_bi[b >> 6] |= bmask;
                        in_touched_list.push_back(b);
                    }
                    for (uint32_t p : layout.preds[b]) {
                        const uint32_t pp = po_pos[p];
                        dirty_po[pp >> 6] |= 1ULL << (pp & 63);
                        touched_out_bi[p >> 6] |= 1ULL << (p & 63);
                    }
                }
            }
        }
    }
}

} // namespace

RegisterAssignment allocate_bytecode_registers(const Function& fn, const BlockLayout& layout) {
    const size_t nblocks = layout.order.size();
    std::vector<uint32_t> block_start(nblocks, 0), block_end(nblocks, 0);

    std::vector<ValueInfo> values;
    DenseIdMap<Value, uint32_t> vindex;
    vindex.reserve(fn.current_next_value_id());
    values.reserve(fn.current_next_value_id());
    auto define = [&](const Value* v, uint32_t block, uint32_t pos, int32_t fixed) {
        if (!v) return;
        if (!vindex.insert(v, static_cast<uint32_t>(values.size()))) {
            throw std::runtime_error("Function @" + std::string(fn.name()) + ": value %" +
                                     std::to_string(v->id()) + " is defined twice");
        }
        ValueInfo vi;
        vi.value = v;
        vi.def_block = block;
        vi.def_pos = pos;
        vi.lo = pos;
        vi.hi = pos;
        vi.fixed_reg = fixed;
        values.push_back(vi);
    };

    // Positions: one for each block start (where its parameters are
    // defined) and one for each instruction.
    uint32_t pos = 0;
    std::vector<std::pair<uint32_t, const Instruction*>> safepoints; // in position order
    // The blocks holding a safepoint, numbered in layout order, and the first
    // of each one's safepoints.
    std::vector<int32_t> sp_slot(nblocks, -1);
    std::vector<uint32_t> sp_block;    // per slot: the block
    std::vector<uint32_t> sp_first;    // per slot: its first safepoint
    for (uint32_t bi = 0; bi < nblocks; ++bi) {
        const BasicBlock* bb = layout.order[bi];
        block_start[bi] = pos;
        for (size_t p = 0; p < bb->param_count(); ++p) define(bb->param(p), bi, pos, bi == 0 ? static_cast<int32_t>(p) : -1);
        ++pos;
        for (const Instruction* inst : *bb) {
            if (!inst) continue;
            if (inst->produces_value() && inst->result()) define(inst->result(), bi, pos, -1);
            if (is_gc_safepoint(*inst)) {
                if (sp_slot[bi] < 0) {
                    sp_slot[bi] = static_cast<int32_t>(sp_block.size());
                    sp_block.push_back(bi);
                    sp_first.push_back(static_cast<uint32_t>(safepoints.size()));
                }
                safepoints.emplace_back(pos, inst);
            }
            ++pos;
        }
        block_end[bi] = pos - 1;
    }

    // Uses, and the live-range hull of every value. Cross-block uses are
    // propagated in parallel via chunked backward bitset dataflow in CFG
    // postorder so large functions with thousands of long-lived values stay
    // O(B * ceil(C / 64)) rather than O(C * B) per-value CFG walks.
    std::vector<std::pair<uint32_t, uint32_t>> cross_uses; // (value index, block)
    auto use = [&](const Value* v, uint32_t bi, uint32_t at) {
        if (!v) return;
        const uint32_t* idx = vindex.find(v);
        if (!idx) {
            throw std::runtime_error("Function @" + std::string(fn.name()) + ": value %" +
                                     std::to_string(v->id()) + " is used but never defined");
        }
        ValueInfo& vi = values[*idx];
        vi.lo = std::min(vi.lo, at);
        vi.hi = std::max(vi.hi, at);
        if (bi != vi.def_block) cross_uses.emplace_back(*idx, bi);
    };
    for (uint32_t bi = 0; bi < nblocks; ++bi) {
        uint32_t at = block_start[bi];
        for (const Instruction* inst : *layout.order[bi]) {
            if (!inst) continue;
            ++at;
            for (size_t i = 0; i < inst->operand_count(); ++i) use(inst->operand(i), bi, at);
            for (const Value* v : inst->state_map()) use(v, bi, at);
            for_each_branch_target(*inst, [&](const BranchTarget& t) {
                for (const Value* v : t.args) use(v, bi, at);
            });
        }
    }

    // Reusable CFG postorder and bitset scratch across both value liveness
    // (for live-range hulls) and register liveness (for GC safepoints).
    std::vector<uint32_t> po, po_pos;
    const size_t bwords = (nblocks + 63) / 64;
    std::vector<uint64_t> dirty_po, touched_in_bi, touched_out_bi;
    std::vector<uint64_t> live_in, def_bits;
    std::vector<uint32_t> in_touched_list, def_touched_list;
    auto ensure_liveness_scratch = [&](size_t words) {
        if (po.empty() && nblocks > 0) compute_postorder(nblocks, layout.succs, po, po_pos);
        if (dirty_po.size() < bwords) {
            dirty_po.assign(bwords, 0);
            touched_in_bi.assign(bwords, 0);
            touched_out_bi.assign(bwords, 0);
        }
        const size_t need = nblocks * words;
        if (live_in.size() < need) {
            live_in.assign(need, 0);
            def_bits.assign(need, 0);
        }
    };

    if (!cross_uses.empty()) {
        std::sort(cross_uses.begin(), cross_uses.end());
        cross_uses.erase(std::unique(cross_uses.begin(), cross_uses.end()), cross_uses.end());

        std::vector<uint32_t> cross_vidx;
        std::vector<uint32_t> cross_use_start;
        cross_vidx.reserve(cross_uses.size());
        cross_use_start.reserve(cross_uses.size() + 1);
        for (size_t i = 0; i < cross_uses.size();) {
            const uint32_t vidx = cross_uses[i].first;
            cross_vidx.push_back(vidx);
            cross_use_start.push_back(static_cast<uint32_t>(i));
            while (i < cross_uses.size() && cross_uses[i].first == vidx) ++i;
        }
        cross_use_start.push_back(static_cast<uint32_t>(cross_uses.size()));

        const uint32_t num_cross = static_cast<uint32_t>(cross_vidx.size());
        const size_t max_words =
            std::min<size_t>(kLivenessChunkWords, (static_cast<size_t>(num_cross) + 63) / 64);
        ensure_liveness_scratch(max_words);
        std::vector<uint32_t> def_mark(nblocks, 0);

        for (uint32_t c0 = 0; c0 < num_cross; c0 += kLivenessChunkBits) {
            const uint32_t c1 = std::min(num_cross, c0 + kLivenessChunkBits);
            const uint32_t clen = c1 - c0;
            const size_t words = (clen + 63) / 64;
            const uint32_t chunk_tag = (c0 / kLivenessChunkBits) + 1;

            def_touched_list.clear();
            in_touched_list.clear();
            for (uint32_t local = 0; local < clen; ++local) {
                const uint32_t cv = c0 + local;
                const uint32_t vidx = cross_vidx[cv];
                const uint32_t db = values[vidx].def_block;
                if (def_mark[db] != chunk_tag) {
                    def_mark[db] = chunk_tag;
                    def_touched_list.push_back(db);
                }
                def_bits[static_cast<size_t>(db) * words + (local >> 6)] |= 1ULL << (local & 63);

                for (uint32_t ui = cross_use_start[cv]; ui < cross_use_start[cv + 1]; ++ui) {
                    const uint32_t bi = cross_uses[ui].second;
                    live_in[static_cast<size_t>(bi) * words + (local >> 6)] |= 1ULL << (local & 63);
                    const uint64_t bmask = 1ULL << (bi & 63);
                    if ((touched_in_bi[bi >> 6] & bmask) == 0) {
                        touched_in_bi[bi >> 6] |= bmask;
                        in_touched_list.push_back(bi);
                        for (uint32_t p : layout.preds[bi]) {
                            const uint32_t pp = po_pos[p];
                            dirty_po[pp >> 6] |= 1ULL << (pp & 63);
                            touched_out_bi[p >> 6] |= 1ULL << (p & 63);
                        }
                    }
                }
            }

            run_backward_liveness(layout, words, po, po_pos, live_in, def_bits, dirty_po, touched_in_bi,
                                  touched_out_bi, in_touched_list);

            // block_start[bi] and block_end[bi] are strictly increasing with bi,
            // so the first/last block where a value is live-in/live-out yields
            // its exact hull endpoints in O(|touched| * words + clen).
            uint64_t seen[kLivenessChunkWords];
            uint64_t tmp_out[kLivenessChunkWords];

            // live_in -> min block_start
            std::memset(seen, 0, words * sizeof(uint64_t));
            uint32_t rem = clen;
            for (size_t bw = 0; bw < bwords && rem > 0; ++bw) {
                uint64_t bm = touched_in_bi[bw];
                while (bm && rem > 0) {
                    const uint32_t bbit = static_cast<uint32_t>(std::countr_zero(bm));
                    bm &= bm - 1;
                    const uint32_t bi = static_cast<uint32_t>((bw << 6) + bbit);
                    const uint64_t* bin = live_in.data() + static_cast<size_t>(bi) * words;
                    const uint32_t bs = block_start[bi];
                    for (size_t w = 0; w < words; ++w) {
                        uint64_t m = bin[w] & ~seen[w];
                        if (!m) continue;
                        seen[w] |= m;
                        while (m) {
                            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(m));
                            m &= m - 1;
                            --rem;
                            ValueInfo& vi = values[cross_vidx[c0 + (w << 6) + bit]];
                            if (bs < vi.lo) vi.lo = bs;
                        }
                    }
                }
            }

            // live_in -> max block_start
            std::memset(seen, 0, words * sizeof(uint64_t));
            rem = clen;
            for (size_t bw = bwords; bw-- > 0 && rem > 0;) {
                uint64_t bm = touched_in_bi[bw];
                while (bm && rem > 0) {
                    const uint32_t bbit = 63u - static_cast<uint32_t>(std::countl_zero(bm));
                    bm &= ~(1ULL << bbit);
                    const uint32_t bi = static_cast<uint32_t>((bw << 6) + bbit);
                    const uint64_t* bin = live_in.data() + static_cast<size_t>(bi) * words;
                    const uint32_t bs = block_start[bi];
                    for (size_t w = 0; w < words; ++w) {
                        uint64_t m = bin[w] & ~seen[w];
                        if (!m) continue;
                        seen[w] |= m;
                        while (m) {
                            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(m));
                            m &= m - 1;
                            --rem;
                            ValueInfo& vi = values[cross_vidx[c0 + (w << 6) + bit]];
                            if (bs > vi.hi) vi.hi = bs;
                        }
                    }
                }
            }

            // live_out -> min block_end
            std::memset(seen, 0, words * sizeof(uint64_t));
            rem = clen;
            for (size_t bw = 0; bw < bwords && rem > 0; ++bw) {
                uint64_t bm = touched_out_bi[bw];
                while (bm && rem > 0) {
                    const uint32_t bbit = static_cast<uint32_t>(std::countr_zero(bm));
                    bm &= bm - 1;
                    const uint32_t p = static_cast<uint32_t>((bw << 6) + bbit);
                    std::memset(tmp_out, 0, words * sizeof(uint64_t));
                    for (uint32_t s : layout.succs[p]) {
                        const uint64_t* sin = live_in.data() + static_cast<size_t>(s) * words;
                        for (size_t w = 0; w < words; ++w) tmp_out[w] |= sin[w];
                    }
                    const uint32_t be = block_end[p];
                    for (size_t w = 0; w < words; ++w) {
                        uint64_t m = tmp_out[w] & ~seen[w];
                        if (!m) continue;
                        seen[w] |= m;
                        while (m) {
                            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(m));
                            m &= m - 1;
                            --rem;
                            ValueInfo& vi = values[cross_vidx[c0 + (w << 6) + bit]];
                            if (be < vi.lo) vi.lo = be;
                        }
                    }
                }
            }

            // live_out -> max block_end
            std::memset(seen, 0, words * sizeof(uint64_t));
            rem = clen;
            for (size_t bw = bwords; bw-- > 0 && rem > 0;) {
                uint64_t bm = touched_out_bi[bw];
                while (bm && rem > 0) {
                    const uint32_t bbit = 63u - static_cast<uint32_t>(std::countl_zero(bm));
                    bm &= ~(1ULL << bbit);
                    const uint32_t p = static_cast<uint32_t>((bw << 6) + bbit);
                    std::memset(tmp_out, 0, words * sizeof(uint64_t));
                    for (uint32_t s : layout.succs[p]) {
                        const uint64_t* sin = live_in.data() + static_cast<size_t>(s) * words;
                        for (size_t w = 0; w < words; ++w) tmp_out[w] |= sin[w];
                    }
                    const uint32_t be = block_end[p];
                    for (size_t w = 0; w < words; ++w) {
                        uint64_t m = tmp_out[w] & ~seen[w];
                        if (!m) continue;
                        seen[w] |= m;
                        while (m) {
                            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(m));
                            m &= m - 1;
                            --rem;
                            ValueInfo& vi = values[cross_vidx[c0 + (w << 6) + bit]];
                            if (be > vi.hi) vi.hi = be;
                        }
                    }
                }
            }

            for (uint32_t b : in_touched_list) {
                std::memset(live_in.data() + static_cast<size_t>(b) * words, 0, words * sizeof(uint64_t));
            }
            for (uint32_t db : def_touched_list) {
                std::memset(def_bits.data() + static_cast<size_t>(db) * words, 0, words * sizeof(uint64_t));
            }
            std::memset(touched_in_bi.data(), 0, bwords * sizeof(uint64_t));
            std::memset(touched_out_bi.data(), 0, bwords * sizeof(uint64_t));
        }
    }

    // Linear scan over the hulls, reusing registers per type.
    RegisterAssignment out;
    out.num_values = static_cast<uint32_t>(values.size());
    std::vector<uint32_t> order(values.size());
    for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return values[a].lo < values[b].lo;
    });

    using Active = std::pair<uint32_t, uint32_t>; // (hi, value index)
    std::priority_queue<Active, std::vector<Active>, std::greater<Active>> active;
    std::vector<std::vector<BcReg>> free_regs;
    uint32_t next_reg = 0;

    auto fresh = [&](Type t) -> BcReg {
        if (next_reg >= kMaxBytecodeRegisters - 2) {
            throw std::runtime_error("Function @" + std::string(fn.name()) + " needs more than " +
                                     std::to_string(kMaxBytecodeRegisters - 2) +
                                     " simultaneously live bytecode registers");
        }
        out.register_types.push_back(t);
        return static_cast<BcReg>(next_reg++);
    };

    // Entry parameters hold the arguments in registers 0..n-1, including
    // parameters that are absent or never used.
    const BasicBlock* entry = nblocks ? layout.order[0] : nullptr;
    const size_t nparams = entry ? entry->param_count() : fn.param_count();
    for (size_t p = 0; p < nparams; ++p) {
        const Value* v = entry ? entry->param(p) : nullptr;
        Type t = v ? v->type() : (p < fn.param_count() ? fn.param_type(p) : Type::i64());
        fresh(t);
    }

    // Each value's register by its index, as the scan assigns them.
    std::vector<BcReg> assigned(values.size(), 0);
    out.reg.reserve(fn.current_next_value_id());
    for (uint32_t vi_idx : order) {
        const ValueInfo& vi = values[vi_idx];
        while (!active.empty() && active.top().first < vi.lo) {
            const ValueInfo& done = values[active.top().second];
            BcReg r = assigned[active.top().second];
            size_t cls = type_class(done.value->type());
            if (free_regs.size() <= cls) free_regs.resize(cls + 1);
            free_regs[cls].push_back(r);
            active.pop();
        }
        BcReg r = 0;
        if (vi.fixed_reg >= 0) {
            r = static_cast<BcReg>(vi.fixed_reg);
        } else {
            size_t cls = type_class(vi.value->type());
            if (cls < free_regs.size() && !free_regs[cls].empty()) {
                r = free_regs[cls].back();
                free_regs[cls].pop_back();
            } else {
                r = fresh(vi.value->type());
            }
        }
        out.reg.insert(vi.value, r);
        assigned[vi_idx] = r;
        active.emplace(vi.hi, vi_idx);
    }
    out.num_registers = next_reg;

    // The registers live at a safepoint are those of the values live there,
    // not those whose intervals hold it. Because linear scan assigns disjoint
    // intervals to values sharing a register, at most one value per register is
    // live at any program point, so register-level backward bitset liveness
    // followed by a reverse instruction walk in each safepoint block yields the
    // exact, already-sorted live register set for every safepoint.
    if (!safepoints.empty()) {
        out.safepoint_insts.reserve(safepoints.size());
        for (const auto& sp : safepoints) out.safepoint_insts.push_back(sp.second);
        out.safepoint_offsets.reserve(safepoints.size() + 1);

        if (out.num_registers == 0) {
            out.safepoint_offsets.assign(safepoints.size() + 1, 0u);
        } else {
            const uint32_t nregs = out.num_registers;
            const uint32_t num_chunks = (nregs + kLivenessChunkBits - 1) / kLivenessChunkBits;
            const size_t max_words =
                std::min<size_t>(kLivenessChunkWords, (static_cast<size_t>(nregs) + 63) / 64);
            ensure_liveness_scratch(max_words);

            // Bucket value definitions and cross-block uses by register chunk.
            std::vector<std::vector<std::pair<uint32_t, uint16_t>>> defs_by_chunk(num_chunks);
            std::vector<std::vector<std::pair<uint32_t, uint16_t>>> uses_by_chunk(num_chunks);
            for (uint32_t vidx = 0; vidx < values.size(); ++vidx) {
                const uint32_t r = assigned[vidx];
                defs_by_chunk[r / kLivenessChunkBits].emplace_back(
                    values[vidx].def_block, static_cast<uint16_t>(r % kLivenessChunkBits));
            }
            for (const auto& [vidx, bi] : cross_uses) {
                const uint32_t r = assigned[vidx];
                uses_by_chunk[r / kLivenessChunkBits].emplace_back(
                    bi, static_cast<uint16_t>(r % kLivenessChunkBits));
            }

            std::vector<uint32_t> def_mark(nblocks, 0);
            const bool single_chunk = (num_chunks == 1);
            std::vector<std::vector<BcReg>> multi_live;
            if (!single_chunk) multi_live.resize(safepoints.size());

            std::vector<BcReg> block_sp_buf;
            std::vector<std::pair<uint32_t, uint32_t>> block_sp_slices;
            if (single_chunk) out.safepoint_offsets.push_back(0u);

            for (uint32_t c = 0; c < num_chunks; ++c) {
                const uint32_t r0 = c * kLivenessChunkBits;
                const uint32_t r1 = std::min(nregs, r0 + kLivenessChunkBits);
                const size_t words = (r1 - r0 + 63) / 64;
                const uint32_t chunk_tag = c + 1;

                def_touched_list.clear();
                in_touched_list.clear();
                for (const auto& [db, lr] : defs_by_chunk[c]) {
                    if (def_mark[db] != chunk_tag) {
                        def_mark[db] = chunk_tag;
                        def_touched_list.push_back(db);
                    }
                    def_bits[static_cast<size_t>(db) * words + (lr >> 6)] |= 1ULL << (lr & 63);
                }
                for (const auto& [bi, lr] : uses_by_chunk[c]) {
                    live_in[static_cast<size_t>(bi) * words + (lr >> 6)] |= 1ULL << (lr & 63);
                    const uint64_t bmask = 1ULL << (bi & 63);
                    if ((touched_in_bi[bi >> 6] & bmask) == 0) {
                        touched_in_bi[bi >> 6] |= bmask;
                        in_touched_list.push_back(bi);
                        for (uint32_t p : layout.preds[bi]) {
                            const uint32_t pp = po_pos[p];
                            dirty_po[pp >> 6] |= 1ULL << (pp & 63);
                            touched_out_bi[p >> 6] |= 1ULL << (p & 63);
                        }
                    }
                }

                if (!in_touched_list.empty()) {
                    run_backward_liveness(layout, words, po, po_pos, live_in, def_bits, dirty_po,
                                          touched_in_bi, touched_out_bi, in_touched_list);
                }

                uint64_t cur[kLivenessChunkWords];
                auto emit_cur_bits = [&](std::vector<BcReg>& dst) {
                    for (size_t w = 0; w < words; ++w) {
                        uint64_t m = cur[w];
                        while (m) {
                            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(m));
                            m &= m - 1;
                            dst.push_back(static_cast<BcReg>(r0 + (w << 6) + bit));
                        }
                    }
                };

                for (uint32_t k = 0; k < sp_block.size(); ++k) {
                    const uint32_t bi = sp_block[k];
                    const uint32_t sp_beg = sp_first[k];
                    const uint32_t sp_end =
                        k + 1 < sp_block.size() ? sp_first[k + 1] : static_cast<uint32_t>(safepoints.size());
                    const uint32_t sp_cnt = sp_end - sp_beg;

                    std::memset(cur, 0, words * sizeof(uint64_t));
                    for (uint32_t s : layout.succs[bi]) {
                        const uint64_t* sin = live_in.data() + static_cast<size_t>(s) * words;
                        for (size_t w = 0; w < words; ++w) cur[w] |= sin[w];
                    }

                    if (single_chunk && sp_cnt > 1) {
                        block_sp_buf.clear();
                        block_sp_slices.clear();
                    }

                    uint32_t sp_idx = sp_end;
                    for (const Instruction* inst = layout.order[bi]->tail(); inst; inst = inst->prev()) {
                        if (inst->produces_value() && inst->result()) {
                            const uint32_t r = assigned[*vindex.find(inst->result())];
                            if (r >= r0 && r < r1) {
                                const uint32_t lr = r - r0;
                                cur[lr >> 6] &= ~(1ULL << (lr & 63));
                            }
                        }
                        auto mark_read = [&](const Value* v) {
                            if (!v) return;
                            const uint32_t r = assigned[*vindex.find(v)];
                            if (r >= r0 && r < r1) {
                                const uint32_t lr = r - r0;
                                cur[lr >> 6] |= 1ULL << (lr & 63);
                            }
                        };
                        for (size_t i = 0; i < inst->operand_count(); ++i) mark_read(inst->operand(i));
                        for (const Value* v : inst->state_map()) mark_read(v);
                        for_each_branch_target(*inst, [&](const BranchTarget& t) {
                            for (const Value* v : t.args) mark_read(v);
                        });
                        if (is_gc_safepoint(*inst)) {
                            --sp_idx;
                            if (!single_chunk) {
                                emit_cur_bits(multi_live[sp_idx]);
                            } else if (sp_cnt == 1) {
                                emit_cur_bits(out.safepoint_regs);
                                out.safepoint_offsets.push_back(static_cast<uint32_t>(out.safepoint_regs.size()));
                            } else {
                                const uint32_t slice_beg = static_cast<uint32_t>(block_sp_buf.size());
                                emit_cur_bits(block_sp_buf);
                                block_sp_slices.emplace_back(
                                    slice_beg, static_cast<uint32_t>(block_sp_buf.size()) - slice_beg);
                            }
                            if (sp_idx == sp_beg) break;
                        }
                    }

                    if (single_chunk && sp_cnt > 1) {
                        for (size_t si = block_sp_slices.size(); si-- > 0;) {
                            const auto [slice_beg, slice_len] = block_sp_slices[si];
                            out.safepoint_regs.insert(out.safepoint_regs.end(),
                                                      block_sp_buf.data() + slice_beg,
                                                      block_sp_buf.data() + slice_beg + slice_len);
                            out.safepoint_offsets.push_back(static_cast<uint32_t>(out.safepoint_regs.size()));
                        }
                    }
                }

                for (uint32_t b : in_touched_list) {
                    std::memset(live_in.data() + static_cast<size_t>(b) * words, 0, words * sizeof(uint64_t));
                }
                for (uint32_t db : def_touched_list) {
                    std::memset(def_bits.data() + static_cast<size_t>(db) * words, 0, words * sizeof(uint64_t));
                }
                std::memset(touched_in_bi.data(), 0, bwords * sizeof(uint64_t));
                std::memset(touched_out_bi.data(), 0, bwords * sizeof(uint64_t));
            }

            if (!single_chunk) {
                size_t total_regs = 0;
                for (const auto& v : multi_live) total_regs += v.size();
                out.safepoint_regs.reserve(total_regs);
                out.safepoint_offsets.push_back(0u);
                for (const auto& v : multi_live) {
                    out.safepoint_regs.insert(out.safepoint_regs.end(), v.begin(), v.end());
                    out.safepoint_offsets.push_back(static_cast<uint32_t>(out.safepoint_regs.size()));
                }
            }
        }
    }
    return out;
}

bool is_gc_safepoint(const Instruction& inst) noexcept {
    switch (inst.opcode()) {
        case Opcode::call:
        case Opcode::patchable_call:
        case Opcode::call_indirect:
        case Opcode::invoke:
        case Opcode::safepoint: return true;
        default: return false;
    }
}

} // namespace brass::detail
