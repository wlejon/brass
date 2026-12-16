// Shared GPU CFG structurizer: MIR CFG -> structured control flow (see
// gpu_structurize.hpp and docs/spirv_backend_design.md).
//
// 1. Build one node per reachable MIR block plus the prologue; a br_if with
//    both edges to one block gets a forward node on its false edge.
// 2. Find back edges (DFS retreating edges); a retreating edge whose target
//    does not dominate its source makes the CFG irreducible -> diagnostic.
// 3. Every loop head h gets a header node H (a forward node in front of h,
//    taking all of h's incoming edges) and a continue node C (taking every
//    back edge, branching to H). The MIR head becomes an ordinary block
//    inside the loop, so its br_if is a selection like any other.
// 4. Headers are visited in reverse postorder (outer before inner), each
//    choosing its merge:
//      loop       the unique target of its exit edges (none: an unreachable
//                 merge; several: diagnostic);
//      selection  edges to the innermost loop's continue/merge are
//                 continue/break and need no merge; with two ordinary arms
//                 the merge is the first block in RPO reachable from both
//                 (no such block: the arm reaching more blocks), with one it
//                 is that arm, with none an unreachable merge.
//    A merge that another header already claimed, or that the header does
//    not dominate, is replaced by a fresh forward node taking the edges into
//    it from the header's region -- that is how an inner if whose arms jump
//    straight to an outer join gets its own merge.

#include "gpu_structurize.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <queue>
#include <stdexcept>
#include <unordered_map>

namespace brass::gpu {

std::string block_name(const BasicBlock* bb) {
    if (!bb) return "<null>";
    std::string s = "bb" + std::to_string(bb->id());
    if (!bb->name().empty()) s += " ('" + std::string(bb->name()) + "')";
    return s;
}

namespace {

class Structurizer {
public:
    explicit Structurizer(const brass::Function& fn, std::string_view backend_name)
        : fn_(fn), backend_name_(backend_name) {}

    StructuredCfg run() {
        build();
        compute_order();
        make_loops();
        compute_order();
        place_merges();
        if (order_dirty_) compute_order();
        g_.order = rpo_;
        for (size_t n = 0; n < g_.nodes.size(); ++n) {
            if (g_.nodes[n].kind == CfgNode::Kind::unreachable) g_.order.push_back(n);
        }
        return std::move(g_);
    }

private:
    const brass::Function& fn_;
    std::string_view backend_name_;
    StructuredCfg g_;
    std::vector<size_t> rpo_;
    std::vector<size_t> rpo_index_; // kNoNode when unreachable
    std::vector<uint64_t> order_key_; // topological key matching RPO; midpoint-split on claim()
    std::vector<size_t> idom_;
    bool order_dirty_ = false;
    std::vector<size_t> loops_;     // loop header nodes, outer before inner
    std::unordered_map<size_t, size_t> loop_index_of_; // loop header node -> index in loops_
    std::unordered_map<size_t, std::vector<size_t>> absorbed_; // loop header -> returning exit regions taken into the loop
    std::vector<bool> claimed_;
    // Loop nesting forest: every node maps to its innermost loop index (or
    // kNoNode), and Euler-tour intervals (loop_tin_/loop_tout_) answer
    // "is node inside loop i?" in O(1) without storing L x N bitsets.
    bool loops_dirty_ = true;
    std::vector<size_t> innermost_;         // node -> index into loops_ of its innermost loop, or kNoNode
    std::vector<size_t> loop_parent_;       // loop idx -> enclosing loop idx, or kNoNode
    std::vector<size_t> loop_tin_;
    std::vector<size_t> loop_tout_;
    mutable std::vector<uint32_t> stamp_;   // reusable visited marks
    mutable uint32_t stamp_gen_ = 0;
    std::vector<uint8_t> side_;             // first_common's marks (bit 0: from a, bit 1: from b); zero between calls

    uint32_t next_stamp() const {
        if (stamp_.size() < g_.nodes.size()) stamp_.resize(g_.nodes.size(), 0);
        if (++stamp_gen_ == 0) {
            std::fill(stamp_.begin(), stamp_.end(), 0);
            stamp_gen_ = 1;
        }
        return stamp_gen_;
    }

    bool in_loop(size_t node, size_t loop_idx) const {
        if (loop_idx == kNoNode) return true;
        size_t cur = innermost_[node];
        return cur != kNoNode && loop_tin_[loop_idx] <= loop_tin_[cur] && loop_tin_[cur] <= loop_tout_[loop_idx];
    }

    [[noreturn]] void fail(const std::string& what) const {
        throw std::runtime_error(std::string(backend_name_) + ": kernel '" + std::string(fn_.name()) + "': " + what);
    }

    std::string node_name(size_t n) const { return g_.nodes[n].name; }

    // ---- graph editing ----------------------------------------------------

    size_t add_node(CfgNode::Kind kind, const BasicBlock* block, const BasicBlock* params, std::string name) {
        CfgNode node;
        node.kind = kind;
        node.block = block;
        node.params = params;
        node.name = std::move(name);
        g_.nodes.push_back(std::move(node));
        claimed_.push_back(false);
        return g_.nodes.size() - 1;
    }

    size_t add_edge(size_t from, size_t to, const BranchTarget* target) {
        g_.edges.push_back(CfgEdge{from, to, target});
        size_t e = g_.edges.size() - 1;
        g_.nodes[from].out.push_back(e);
        g_.nodes[to].in.push_back(e);
        return e;
    }

    void redirect(size_t e, size_t to) {
        auto& old_in = g_.nodes[g_.edges[e].to].in;
        old_in.erase(std::remove(old_in.begin(), old_in.end(), e), old_in.end());
        g_.edges[e].to = to;
        g_.nodes[to].in.push_back(e);
    }

    // A forward node in front of `target`: it carries target's phis and
    // branches to it. Edges are redirected into it by the caller.
    size_t make_forward(size_t target, CfgNode::Kind kind, const std::string& prefix) {
        size_t f = add_node(kind, nullptr, g_.nodes[target].params, prefix + "_" + g_.nodes[target].name);
        add_edge(f, target, nullptr);
        return f;
    }

    // ---- 1. build -----------------------------------------------------------

    bool branches_to(const BasicBlock* target) const {
        for (const BasicBlock* bb : fn_.blocks()) {
            const brass::Instruction* t = bb->terminator();
            if (!t) continue;
            if (t->branch_target().block == target || t->true_target().block == target ||
                t->false_target().block == target) {
                return true;
            }
        }
        return false;
    }

    void build() {
        const BasicBlock* entry = fn_.entry_block();
        if (!entry) fail("function has no entry block");
        add_node(CfgNode::Kind::prologue, nullptr, nullptr, "prologue");

        std::unordered_map<const BasicBlock*, size_t> node_of;
        std::vector<const BasicBlock*> work = {entry};
        std::vector<const BasicBlock*> reachable;
        while (!work.empty()) {
            const BasicBlock* bb = work.back();
            work.pop_back();
            if (node_of.count(bb)) continue;
            // The entry carries phis only when something branches back to
            // it; otherwise its parameters are the prologue's loads.
            const BasicBlock* params = bb;
            if (bb == entry && !branches_to(entry)) params = nullptr;
            std::string name = "bb" + std::to_string(bb->id());
            if (!bb->name().empty()) name += "_" + std::string(bb->name());
            node_of[bb] = add_node(CfgNode::Kind::block, bb, params, name);
            reachable.push_back(bb);
            const brass::Instruction* term = bb->terminator();
            if (!term) fail("block " + block_name(bb) + " has no terminator");
            if (term->opcode() == brass::Opcode::br) {
                if (!term->branch_target().block) fail("block " + block_name(bb) + " has null branch target");
                work.push_back(term->branch_target().block);
            }
            if (term->opcode() == brass::Opcode::br_if) {
                if (!term->true_target().block || !term->false_target().block)
                    fail("block " + block_name(bb) + " has null conditional branch target");
                work.push_back(term->true_target().block);
                work.push_back(term->false_target().block);
            }
        }

        add_edge(0, node_of.at(entry), nullptr);
        for (const BasicBlock* bb : reachable) {
            size_t n = node_of.at(bb);
            const brass::Instruction* term = bb->terminator();
            switch (term->opcode()) {
                case brass::Opcode::br:
                    add_edge(n, node_of.at(term->branch_target().block), &term->branch_target());
                    break;
                case brass::Opcode::br_if: {
                    size_t t = node_of.at(term->true_target().block);
                    size_t f = node_of.at(term->false_target().block);
                    add_edge(n, t, &term->true_target());
                    if (t == f) f = make_forward(f, CfgNode::Kind::forward, "split");
                    add_edge(n, f, &term->false_target());
                    break;
                }
                case brass::Opcode::ret:
                case brass::Opcode::unreachable:
                    break;
                default:
                    fail("block " + block_name(bb) + " ends in '" + std::string(brass::opcode_name(term->opcode())) +
                         "', which the SPIR-V target does not lower (only br, br_if, ret, unreachable)");
            }
        }
    }

    // ---- orders and dominators ------------------------------------------------

    void compute_order() {
        size_t n = g_.nodes.size();
        std::vector<int> state(n, 0);
        std::vector<size_t> post;
        std::vector<std::pair<size_t, size_t>> stack = {{0, 0}};
        state[0] = 1;
        while (!stack.empty()) {
            auto& [node, next] = stack.back();
            if (next < g_.nodes[node].out.size()) {
                size_t to = g_.edges[g_.nodes[node].out[next++]].to;
                if (state[to] == 0) {
                    state[to] = 1;
                    stack.emplace_back(to, 0);
                }
            } else {
                post.push_back(node);
                stack.pop_back();
            }
        }
        rpo_.assign(post.rbegin(), post.rend());
        rpo_index_.assign(n, kNoNode);
        order_key_.assign(n, 0);
        for (size_t i = 0; i < rpo_.size(); ++i) {
            rpo_index_[rpo_[i]] = i;
            order_key_[rpo_[i]] = (static_cast<uint64_t>(i) + 1) << 32;
        }
        order_dirty_ = false;

        // Cooper, Harvey, Kennedy: "A Simple, Fast Dominance Algorithm".
        idom_.assign(n, kNoNode);
        idom_[0] = 0;
        bool changed = true;
        while (changed) {
            changed = false;
            for (size_t i = 1; i < rpo_.size(); ++i) {
                size_t b = rpo_[i];
                size_t new_idom = kNoNode;
                for (size_t e : g_.nodes[b].in) {
                    size_t p = g_.edges[e].from;
                    if (idom_[p] == kNoNode) continue;
                    new_idom = new_idom == kNoNode ? p : intersect(p, new_idom);
                }
                if (new_idom != idom_[b]) {
                    idom_[b] = new_idom;
                    changed = true;
                }
            }
        }
    }

    size_t intersect(size_t a, size_t b) const {
        while (a != b) {
            while (rpo_index_[a] > rpo_index_[b]) a = idom_[a];
            while (rpo_index_[b] > rpo_index_[a]) b = idom_[b];
        }
        return a;
    }

    bool dominates(size_t a, size_t b) const {
        if (idom_[b] == kNoNode || idom_[a] == kNoNode) return false;
        while (true) {
            if (a == b) return true;
            if (b == 0) return false;
            b = idom_[b];
        }
    }

    // Lowest common ancestor in the dominator tree without needing rpo_index_.
    size_t dom_lca(size_t a, size_t b) const {
        uint32_t s = next_stamp();
        for (size_t x = a;; x = idom_[x]) {
            stamp_[x] = s;
            if (x == 0) break;
        }
        for (size_t y = b;; y = idom_[y]) {
            if (stamp_[y] == s) return y;
            if (y == 0) break;
        }
        return 0;
    }

    // ---- 2./3. loops ------------------------------------------------------------

    void make_loops() {
        // Retreating edges of a DFS from the prologue.
        size_t n = g_.nodes.size();
        std::vector<int> state(n, 0);
        std::vector<size_t> back_edges;
        std::vector<std::pair<size_t, size_t>> stack = {{0, 0}};
        state[0] = 1;
        while (!stack.empty()) {
            auto& [node, next] = stack.back();
            if (next < g_.nodes[node].out.size()) {
                size_t e = g_.nodes[node].out[next++];
                size_t to = g_.edges[e].to;
                if (state[to] == 1) back_edges.push_back(e);
                else if (state[to] == 0) {
                    state[to] = 1;
                    stack.emplace_back(to, 0);
                }
            } else {
                state[node] = 2;
                stack.pop_back();
            }
        }

        std::vector<size_t> heads;
        std::unordered_map<size_t, std::vector<size_t>> latches; // head -> back edges
        for (size_t e : back_edges) {
            size_t from = g_.edges[e].from;
            size_t to = g_.edges[e].to;
            if (!dominates(to, from)) {
                fail("irreducible control flow: the edge " + node_name(from) + " -> " + node_name(to) +
                     " enters a cycle at a block that does not dominate it; SPIR-V needs structured, reducible loops");
            }
            if (!latches.count(to)) heads.push_back(to);
            latches[to].push_back(e);
        }
        std::sort(heads.begin(), heads.end(), [&](size_t a, size_t b) { return rpo_index_[a] < rpo_index_[b]; });

        for (size_t h : heads) {
            std::vector<size_t> incoming = g_.nodes[h].in;
            size_t header = make_forward(h, CfgNode::Kind::forward, "loop");
            for (size_t e : incoming) redirect(e, header);
            size_t cont = add_node(CfgNode::Kind::loop_continue, nullptr, g_.nodes[h].params,
                                   "continue_" + g_.nodes[h].name);
            add_edge(cont, header, nullptr);
            for (size_t e : latches[h]) redirect(e, cont);
            g_.nodes[header].cont = cont;
            loop_index_of_[header] = loops_.size();
            loops_.push_back(header);
        }
        loops_dirty_ = true;
    }

    // The loop's blocks: its header plus everything that reaches the
    // continue node backward without passing the header, plus absorbed exits.
    // Touches only nodes inside the loop (O(|body|), not O(N)).
    std::vector<size_t> loop_body_nodes(size_t header) const {
        uint32_t s = next_stamp();
        std::vector<size_t> members;
        stamp_[header] = s;
        members.push_back(header);
        std::vector<size_t> work = {g_.nodes[header].cont};
        while (!work.empty()) {
            size_t n = work.back();
            work.pop_back();
            if (stamp_[n] == s) continue;
            stamp_[n] = s;
            members.push_back(n);
            for (size_t e : g_.nodes[n].in) work.push_back(g_.edges[e].from);
        }
        auto it = absorbed_.find(header);
        if (it != absorbed_.end()) {
            for (size_t n : it->second) {
                if (stamp_[n] != s) {
                    stamp_[n] = s;
                    members.push_back(n);
                }
            }
        }
        return members;
    }

    // Nodes reachable from `start` without taking a back edge.
    std::vector<bool> forward(size_t start) const {
        std::vector<bool> seen(g_.nodes.size(), false);
        std::vector<size_t> work = {start};
        while (!work.empty()) {
            size_t n = work.back();
            work.pop_back();
            if (seen[n]) continue;
            seen[n] = true;
            if (g_.nodes[n].kind == CfgNode::Kind::loop_continue) continue;
            for (size_t e : g_.nodes[n].out) work.push_back(g_.edges[e].to);
        }
        return seen;
    }

    // A loop that returns from inside (`if (x) return;` in the body) has the
    // returning block among its exit targets. Such a target, whose region
    // the header dominates and that shares no block with another target's
    // region, is part of the loop construct (it leaves by returning), so it
    // is absorbed into the loop and only the remaining target becomes the
    // merge. With every target returning, the one with the larger region
    // stays the merge (on a tie, the one the earliest block exits to).
    void absorb_returning_exits(size_t h, std::vector<size_t>& targets,
                                const std::vector<std::pair<size_t, size_t>>& exit_edges) {
        std::vector<std::vector<bool>> regions;
        for (size_t t : targets) regions.push_back(forward(t));
        std::vector<size_t> live;
        std::vector<size_t> dead;
        for (size_t i = 0; i < targets.size(); ++i) {
            bool returning = true;
            for (size_t n = 0; n < g_.nodes.size() && returning; ++n) {
                if (!regions[i][n]) continue;
                if (!dominates(h, n)) returning = false;
                for (size_t j = 0; j < targets.size() && returning; ++j) {
                    if (j != i && regions[j][n]) returning = false;
                }
            }
            (returning ? dead : live).push_back(i);
        }
        if (live.size() > 1) return; // a real multi-exit loop: the caller reports it
        size_t keep = live.empty() ? dead.front() : live.front();
        if (live.empty()) {
            auto size = [&](size_t i) { return std::count(regions[i].begin(), regions[i].end(), true); };
            auto first_source = [&](size_t i) {
                size_t best = kNoNode;
                for (const auto& [from, to] : exit_edges) {
                    if (to == targets[i]) best = std::min(best, rpo_index_[from]);
                }
                return best;
            };
            for (size_t i : dead) {
                if (size(i) > size(keep) || (size(i) == size(keep) && first_source(i) < first_source(keep))) keep = i;
            }
        }
        for (size_t i : dead) {
            if (i == keep) continue;
            loops_dirty_ = true;
            for (size_t n = 0; n < g_.nodes.size(); ++n) {
                if (regions[i][n]) absorbed_[h].push_back(n);
            }
        }
        targets = {targets[keep]};
    }

    // ---- 4. merges ----------------------------------------------------------------

    void place_merges() {
        std::vector<size_t> headers;
        for (size_t n : rpo_) {
            if (g_.nodes[n].cont != kNoNode || g_.nodes[n].out.size() == 2) headers.push_back(n);
        }
        for (size_t h : headers) {
            if (g_.nodes[h].cont != kNoNode) place_loop_merge(h);
            else place_selection_merge(h);
        }
    }

    size_t unreachable_merge(size_t header) {
        size_t u = add_node(CfgNode::Kind::unreachable, nullptr, nullptr, "unreachable_" + node_name(header));
        claimed_[u] = true;
        rpo_index_.push_back(kNoNode);
        order_key_.push_back(0);
        idom_.push_back(kNoNode);
        if (!loops_dirty_) innermost_.push_back(kNoNode);
        return u;
    }

    // Claims `m` as the merge of `header`. If that is not possible, a fresh
    // forward node takes the edges into `m` that come from the header's
    // region (`region(from)`), and becomes the merge instead.
    void claim(size_t header, size_t m, const std::function<bool(size_t)>& region) {
        if (claimed_[m] || !dominates(header, m)) {
            size_t f = make_forward(m, CfgNode::Kind::forward, "merge");
            rpo_index_.push_back(kNoNode);
            order_key_.push_back(0);
            idom_.push_back(kNoNode);
            if (!loops_dirty_) {
                // f has sole outgoing edge f -> m, so f is in the same loops as m
                // except any loop whose header IS m.
                size_t im = innermost_[m];
                if (g_.nodes[m].cont != kNoNode) {
                    auto it = loop_index_of_.find(m);
                    im = (it != loop_index_of_.end()) ? loop_parent_[it->second] : im;
                }
                innermost_.push_back(im);
            }

            std::vector<size_t> into = g_.nodes[m].in;
            for (size_t e : into) {
                size_t from = g_.edges[e].from;
                if (from != f && region(from)) redirect(e, f);
            }

            // Incremental dominator & topological key update for f (O(deg(f) + deg(m))):
            // inserting f on edges into m never alters dominance between existing nodes.
            size_t new_idom_f = kNoNode;
            uint64_t max_from_key = 0;
            for (size_t e : g_.nodes[f].in) {
                size_t p = g_.edges[e].from;
                if (idom_[p] == kNoNode) continue;
                new_idom_f = (new_idom_f == kNoNode) ? p : dom_lca(p, new_idom_f);
                if (order_key_[p] > max_from_key) max_from_key = order_key_[p];
            }
            idom_[f] = new_idom_f;
            if (new_idom_f != kNoNode) {
                // f dominates m iff every other reachable predecessor of m is dominated by m.
                bool m_has_other_entry = false;
                for (size_t e : g_.nodes[m].in) {
                    size_t p = g_.edges[e].from;
                    if (p == f || idom_[p] == kNoNode) continue;
                    if (!dominates(m, p)) {
                        m_has_other_entry = true;
                        break;
                    }
                }
                if (!m_has_other_entry) idom_[m] = f;

                uint64_t hi = order_key_[m];
                if (max_from_key < hi && (hi - max_from_key) >= 2) {
                    order_key_[f] = max_from_key + (hi - max_from_key) / 2;
                    order_dirty_ = true;
                } else {
                    compute_order();
                }
            } else {
                order_dirty_ = true;
            }
            m = f;
        }
        claimed_[m] = true;
        g_.nodes[header].merge = m;
    }

    void place_loop_merge(size_t h) {
        std::vector<size_t> members = loop_body_nodes(h);
        uint32_t s = next_stamp();
        for (size_t n : members) stamp_[n] = s;
        std::vector<size_t> targets;
        std::vector<std::pair<size_t, size_t>> exit_edges;
        for (size_t n : members) {
            for (size_t e : g_.nodes[n].out) {
                size_t to = g_.edges[e].to;
                if (stamp_[to] == s) continue;
                exit_edges.emplace_back(n, to);
                if (std::find(targets.begin(), targets.end(), to) == targets.end()) targets.push_back(to);
            }
        }
        if (targets.size() > 1) {
            if (order_dirty_) compute_order();
            absorb_returning_exits(h, targets, exit_edges);
            members = loop_body_nodes(h);
            s = next_stamp();
            for (size_t n : members) stamp_[n] = s;
        }
        if (targets.empty()) {
            g_.nodes[h].merge = unreachable_merge(h);
            return;
        }
        if (targets.size() > 1) {
            std::string list;
            for (size_t t : targets) list += (list.empty() ? "" : ", ") + node_name(t);
            fail("the loop headed by " + node_name(g_.edges[g_.nodes[h].out[0]].to) + " exits to more than one block (" +
                 list + "); a SPIR-V loop has a single merge block, so route every break through one exit block");
        }
        // Snapshot membership via a small hash/vector since claim() won't mutate members,
        // and dom_lca() inside claim() reuses stamp_.
        std::vector<uint8_t> in_body(g_.nodes.size(), 0);
        for (size_t n : members) in_body[n] = 1;
        claim(h, targets[0], [&](size_t from) { return from < in_body.size() && in_body[from] != 0; });
    }

    // Recomputes the loop nesting forest (innermost_, loop_parent_, Euler tour)
    // in O(sum |body(L)|) without storing L x N bitsets.
    void refresh_loops() {
        if (!loops_dirty_) return;
        loops_dirty_ = false;
        size_t n = g_.nodes.size();
        size_t L = loops_.size();
        innermost_.assign(n, kNoNode);
        loop_parent_.assign(L, kNoNode);
        loop_tin_.assign(L, 0);
        loop_tout_.assign(L, 0);
        if (L == 0) return;

        std::vector<size_t> best_size(n, 0);
        std::vector<size_t> header_parent_size(L, 0);
        for (size_t i = 0; i < L; ++i) {
            std::vector<size_t> members = loop_body_nodes(loops_[i]);
            size_t sz = members.size();
            for (size_t m : members) {
                if (innermost_[m] == kNoNode || sz < best_size[m]) {
                    innermost_[m] = i;
                    best_size[m] = sz;
                }
                if (g_.nodes[m].cont != kNoNode && m != loops_[i]) {
                    auto it = loop_index_of_.find(m);
                    if (it != loop_index_of_.end()) {
                        size_t child = it->second;
                        if (loop_parent_[child] == kNoNode || sz < header_parent_size[child]) {
                            loop_parent_[child] = i;
                            header_parent_size[child] = sz;
                        }
                    }
                }
            }
        }

        // Build children lists and Euler tour (tin/tout) over the L-node loop forest.
        std::vector<std::vector<size_t>> children(L);
        std::vector<size_t> roots;
        for (size_t i = 0; i < L; ++i) {
            if (loop_parent_[i] == kNoNode) roots.push_back(i);
            else children[loop_parent_[i]].push_back(i);
        }
        size_t timer = 0;
        std::function<void(size_t)> dfs = [&](size_t u) {
            loop_tin_[u] = ++timer;
            for (size_t c : children[u]) dfs(c);
            loop_tout_[u] = timer;
        };
        for (size_t r : roots) dfs(r);
    }

    void place_selection_merge(size_t x) {
        refresh_loops();
        size_t loop_idx = innermost_[x];
        size_t loop = (loop_idx == kNoNode) ? kNoNode : loops_[loop_idx];
        auto terminal = [&](size_t to) {
            return loop != kNoNode && (to == g_.nodes[loop].cont || to == g_.nodes[loop].merge);
        };

        std::vector<size_t> arms;
        for (size_t e : g_.nodes[x].out) {
            size_t to = g_.edges[e].to;
            if (terminal(to)) continue;
            if (loop != kNoNode && !in_loop(to, loop_idx)) {
                fail("the branch " + node_name(x) + " -> " + node_name(to) +
                     " leaves its loop other than through the loop's merge block (a multi-level break or continue)");
            }
            arms.push_back(to);
        }

        size_t m = kNoNode;
        if (arms.empty()) {
            g_.nodes[x].merge = unreachable_merge(x);
            return;
        }
        if (arms.size() == 1) {
            m = arms[0];
        } else {
            m = first_common(arms[0], arms[1], loop, loop_idx);
            if (m == kNoNode) {
                size_t ca = reach_count(arms[0], loop, loop_idx);
                size_t cb = reach_count(arms[1], loop, loop_idx);
                m = ca > cb ? arms[0] : arms[1];
            }
        }
        size_t merge_target = m;
        claim(x, m, [&](size_t from) { return dominates(x, from) && !dominates(merge_target, from); });
    }

    // Whether reach() takes the edge into `to`.
    bool reach_takes(size_t to, size_t loop, size_t loop_idx) const {
        return loop == kNoNode || (to != g_.nodes[loop].cont && to != g_.nodes[loop].merge && in_loop(to, loop_idx));
    }

    // Count nodes reachable from `start` without taking a back edge, and, inside
    // a loop, without leaving it through its continue or merge node.
    size_t reach_count(size_t start, size_t loop, size_t loop_idx) const {
        uint32_t s = next_stamp();
        size_t count = 0;
        std::vector<size_t> work = {start};
        while (!work.empty()) {
            size_t n = work.back();
            work.pop_back();
            if (stamp_[n] == s) continue;
            stamp_[n] = s;
            ++count;
            if (g_.nodes[n].kind == CfgNode::Kind::loop_continue) continue;
            for (size_t e : g_.nodes[n].out) {
                size_t to = g_.edges[e].to;
                if (reach_takes(to, loop, loop_idx)) work.push_back(to);
            }
        }
        return count;
    }

    // The first node in reverse postorder that reach(a) and reach(b) both
    // hold, or kNoNode. Every edge but a continue node's runs forward in
    // reverse postorder (each cycle passes a continue node), so a walk that
    // takes nodes in that order has seen every way into a node before it
    // takes it: the first node it takes from both is the answer, found
    // without walking the rest of either region.
    size_t first_common(size_t a, size_t b, size_t loop, size_t loop_idx) {
        side_.resize(g_.nodes.size(), 0);
        std::vector<size_t> touched;
        std::priority_queue<std::pair<uint64_t, size_t>, std::vector<std::pair<uint64_t, size_t>>, std::greater<>> heap;
        auto visit = [&](size_t n, uint8_t side) {
            if (side_[n] == 0) {
                touched.push_back(n);
                heap.emplace(order_key_[n], n);
            }
            side_[n] |= side;
        };
        visit(a, 1);
        visit(b, 2);
        size_t found = kNoNode;
        while (!heap.empty()) {
            size_t n = heap.top().second;
            heap.pop();
            if (side_[n] == 3) {
                found = n;
                break;
            }
            if (g_.nodes[n].kind == CfgNode::Kind::loop_continue) continue;
            for (size_t e : g_.nodes[n].out) {
                size_t to = g_.edges[e].to;
                if (reach_takes(to, loop, loop_idx)) visit(to, side_[n]);
            }
        }
        for (size_t n : touched) side_[n] = 0;
        return found;
    }
};

} // namespace

StructuredCfg structurize(const brass::Function& fn, std::string_view backend_name) {
    return Structurizer(fn, backend_name).run();
}

} // namespace brass::gpu
