#include <brass/mir/topology_opt.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/dense_id_map.hpp>
#include <brass/mir/uses.hpp>
#include <brass/superopt/topology_builders.hpp>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <unordered_set>
#include <utility>
#include <vector>

namespace brass {

namespace {

#include "topology_thresholds_builtin.inc"

bool get_const_int(const Value* v, int64_t& out) noexcept {
    if (!v || !v->is_instruction()) return false;
    const Instruction* d = v->defining_instruction();
    if (!d) return false;
    if (d->opcode() == Opcode::iconst_i32) {
        out = static_cast<int64_t>(d->imm_i32());
        return true;
    }
    if (d->opcode() == Opcode::iconst_i64) {
        out = d->imm_i64();
        return true;
    }
    return false;
}

bool match_cmp_const(const Instruction* inst, Opcode want_op, Value*& out_x, int64_t& out_c) noexcept {
    if (!inst || inst->opcode() != want_op || inst->operand_count() != 2) return false;
    Value* a = inst->operand(0);
    Value* b = inst->operand(1);
    if (!a || !b) return false;
    if (a->type() != Type::i32() && a->type() != Type::i64()) return false;
    if (a->type() != b->type()) return false;
    int64_t c = 0;
    if (get_const_int(b, c)) {
        out_x = a;
        out_c = c;
        return true;
    }
    if (get_const_int(a, c)) {
        out_x = b;
        out_c = c;
        return true;
    }
    return false;
}

struct PredTreeInfo {
    Value* key = nullptr;
    std::vector<int64_t> consts;
    uint32_t max_depth = 0;
    uint32_t node_count = 0;
};

bool collect_pred_tree(const Instruction* inst, Opcode combine_op, Opcode leaf_op,
                       uint32_t depth, PredTreeInfo& info) {
    if (!inst || depth > 24 || info.node_count > 64) return false;
    ++info.node_count;
    if (inst->opcode() == leaf_op) {
        Value* x = nullptr;
        int64_t c = 0;
        if (!match_cmp_const(inst, leaf_op, x, c)) return false;
        if (!info.key) info.key = x;
        else if (info.key != x) return false;
        info.consts.push_back(c);
        if (depth > info.max_depth) info.max_depth = depth;
        return true;
    }
    if (inst->opcode() != combine_op || inst->operand_count() != 2) return false;
    Value* lhs = inst->operand(0);
    Value* rhs = inst->operand(1);
    if (!lhs || !rhs || !lhs->is_instruction() || !rhs->is_instruction()) return false;
    return collect_pred_tree(lhs->defining_instruction(), combine_op, leaf_op, depth + 1, info) &&
           collect_pred_tree(rhs->defining_instruction(), combine_op, leaf_op, depth + 1, info);
}

uint32_t ceil_log2(size_t n) noexcept {
    uint32_t r = 0;
    size_t p = 1;
    while (p < n) {
        p <<= 1;
        ++r;
    }
    return r;
}

bool rewrite_predicate_trees(Function& fn, Module& mod, TopologyOptStats* stats) {
    bool has_combine = false;
    for (const BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (const Instruction* inst : *bb) {
            if (!inst || !inst->result() || inst->type() != Type::i32()) continue;
            const Opcode op = inst->opcode();
            if (op == Opcode::or_ || op == Opcode::and_) {
                has_combine = true;
                break;
            }
        }
        if (has_combine) break;
    }
    if (!has_combine) return false;

    struct CombineUseInfo {
        const Instruction* first_user = nullptr;
        bool single_same_combine = false;
    };
    DenseIdMap<Value, CombineUseInfo> use_info;
    for (const BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (const Instruction* u : *bb) {
            if (!u) continue;
            for_each_use(*u, [&](Value* v) {
                if (!v->is_instruction() || v->type() != Type::i32()) return;
                const Instruction* def = v->defining_instruction();
                if (!def || (def->opcode() != Opcode::or_ && def->opcode() != Opcode::and_)) return;
                CombineUseInfo& ci = use_info[v];
                if (!ci.first_user) {
                    ci.first_user = u;
                    ci.single_same_combine = (u->opcode() == def->opcode());
                } else if (ci.first_user != u) {
                    ci.single_same_combine = false;
                }
            });
        }
    }

    struct Candidate {
        Instruction* root;
        Value* key;
        std::vector<int64_t> consts;
        bool negated;
        superopt::PredicateTopologyKind kind;
        superopt::PredicateAnalysis analysis;
    };

    std::vector<Candidate> work;
    for (BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (Instruction* inst : *bb) {
            if (!inst || !inst->result() || inst->type() != Type::i32()) continue;
            const Opcode op = inst->opcode();
            if (op != Opcode::or_ && op != Opcode::and_) continue;
            if (const CombineUseInfo* ci = use_info.find(inst->result());
                ci && ci->single_same_combine) {
                continue;
            }

            const bool negated = (op == Opcode::and_);
            const Opcode leaf_op = negated ? Opcode::ne : Opcode::eq;
            PredTreeInfo info;
            if (!collect_pred_tree(inst, op, leaf_op, 0, info)) continue;
            if (!info.key || info.consts.size() < 2) continue;

            superopt::PredicateAnalysis pa = superopt::analyze_predicate_set(info.key->type(), info.consts);
            const size_t k = pa.sorted_unique.size();
            if (k == 0) continue;

            std::optional<superopt::PredicateTopologyKind> chosen;
            if (k == 1) {
                chosen = superopt::PredicateTopologyKind::LinearOrChain; // folds duplicate eq/ne
            } else if (pa.contiguous) {
                chosen = superopt::PredicateTopologyKind::ContiguousRange;
            } else if (pa.single_bit_mask) {
                chosen = superopt::PredicateTopologyKind::SingleBitMaskEq;
            } else if (pa.strided_pow2 && k >= 3) {
                chosen = superopt::PredicateTopologyKind::StridedRangeMask;
            } else if (pa.fits_bitmask64 && k >= kMinBitmaskSetCardinality) {
                chosen = superopt::PredicateTopologyKind::BitmaskSet64;
            } else if (k >= kMinBalancedOrTreeCardinality && info.max_depth > ceil_log2(k) + 1) {
                chosen = superopt::PredicateTopologyKind::BalancedOrTree;
            }
            if (!chosen) continue;

            work.push_back(Candidate{inst, info.key, std::move(info.consts), negated, *chosen, std::move(pa)});
        }
    }

    if (work.empty()) return false;
    Builder b(mod);
    b.set_function(&fn);
    DenseIdMap<Value, Value*> repl_map;
    bool changed = false;
    for (const auto& cand : work) {
        b.position_before(cand.root);
        Value* repl = superopt::emit_predicate_expr(b, cand.key, cand.analysis, cand.kind, cand.negated);
        if (!repl) continue;
        repl_map.insert(cand.root->result(), repl);
        changed = true;
        if (stats) ++stats->predicate_rewrites;
    }
    if (!changed) return false;

    for (BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (Instruction* inst : *bb) {
            if (!inst) continue;
            for_each_use_slot(*inst, [&](Value*& slot) {
                if (!slot) return;
                if (Value** r = repl_map.find(slot)) slot = *r;
            });
        }
    }
    return true;
}

// Describes the pure constant outcome of an arm block: either `br merge(iconst)`
// or `ret iconst` with no other side-effecting/live instructions.
struct PureConstArm {
    bool is_ret = false;
    BasicBlock* merge_bb = nullptr;
    Type val_type = Type::void_type();
    int64_t const_val = 0;
};

bool is_pure_local_iconst(const Instruction* inst) noexcept {
    return inst && (inst->opcode() == Opcode::iconst_i32 || inst->opcode() == Opcode::iconst_i64);
}

std::optional<PureConstArm> match_pure_const_block(const BasicBlock* bb) {
    if (!bb || !bb->params().empty()) return std::nullopt;
    const Instruction* term = bb->terminator();
    if (!term) return std::nullopt;
    // Allow only pure iconst instructions before the terminator in the arm block.
    for (const Instruction* inst : *bb) {
        if (inst == term) break;
        if (!is_pure_local_iconst(inst)) return std::nullopt;
    }
    if (term->opcode() == Opcode::ret) {
        if (term->operand_count() != 1) return std::nullopt;
        Value* rv = term->operand(0);
        int64_t c = 0;
        if (!rv || (rv->type() != Type::i32() && rv->type() != Type::i64())) return std::nullopt;
        if (!get_const_int(rv, c)) return std::nullopt;
        return PureConstArm{true, nullptr, rv->type(), c};
    }
    if (term->opcode() == Opcode::br) {
        const auto& bt = term->branch_target();
        if (!bt.block || bt.args.size() != 1) return std::nullopt;
        Value* av = bt.args[0];
        int64_t c = 0;
        if (!av || (av->type() != Type::i32() && av->type() != Type::i64())) return std::nullopt;
        if (!get_const_int(av, c)) return std::nullopt;
        return PureConstArm{false, bt.block, av->type(), c};
    }
    return std::nullopt;
}

// Extract a pure constant outcome directly from a BranchTarget: either
// `target` directly branches to `merge_bb` with a single constant arg, or
// `target` jumps (with 0 args) to a single-predecessor pure forwarding block.
std::optional<PureConstArm> match_branch_target_const(const BranchTarget& tgt, bool& out_forwarding_block) {
    out_forwarding_block = false;
    if (!tgt.block) return std::nullopt;
    if (tgt.args.size() == 1) {
        Value* av = tgt.args[0];
        int64_t c = 0;
        if (!av || (av->type() != Type::i32() && av->type() != Type::i64())) return std::nullopt;
        if (!get_const_int(av, c)) return std::nullopt;
        return PureConstArm{false, tgt.block, av->type(), c};
    }
    if (tgt.args.empty()) {
        auto arm = match_pure_const_block(tgt.block);
        if (arm) out_forwarding_block = true;
        return arm;
    }
    return std::nullopt;
}

Value* emit_best_const_lookup(Builder& b, Value* key, Type val_type,
                              const std::vector<std::pair<int64_t, int64_t>>& cases,
                              int64_t default_val) {
    // 1. Hardware-proven fastest: BitPackedLookup64 when power-of-two scale (zero mul).
    if (cases.size() >= kMinBitPackedSwitchCases) {
        if (auto bp = superopt::try_plan_bitpacked_lookup(key->type(), val_type, cases, default_val)) {
            const bool pow2_scale = bp->val_scale != 0 && (bp->val_scale & (bp->val_scale - 1)) == 0;
            if (pow2_scale) {
                return superopt::emit_bitpacked_lookup_expr(b, key, val_type, *bp);
            }
        }
    }
    // 2. Hardware-proven for small sparse constant maps (k <= max(kMaxLinearSelectChainCases, 6)):
    //    branchless cmov select chain (0.62–0.84ns vs 3.1–4.1ns switch).
    if (cases.size() <= std::max<uint32_t>(kMaxLinearSelectChainCases, 6u)) {
        return superopt::emit_linear_select_chain_expr(b, key, val_type, cases, default_val);
    }
    // 3. Hardware-proven O(1) register-packed perfect hash for larger sparse constant maps (k = 7..8).
    if (cases.size() >= kMinPerfectHashSwitchCases) {
        if (auto ph = superopt::try_plan_perfect_hash_lookup(key->type(), val_type, cases, default_val)) {
            return superopt::emit_perfect_hash_lookup_expr(b, key, val_type, *ph);
        }
    }
    return nullptr;
}

void prune_unreachable_blocks(Function& fn) {
    fn.rebuild_cfg_predecessors();
    BasicBlock* entry = fn.entry_block();
    if (!entry) return;
    std::unordered_set<BasicBlock*> reachable;
    std::vector<BasicBlock*> stack;
    reachable.insert(entry);
    stack.push_back(entry);
    // Keep resume targets pinned so deopt/resume blocks stay intact.
    for (const auto& [rid, rbb] : fn.resume_points()) {
        if (rbb && reachable.insert(rbb).second) stack.push_back(rbb);
    }
    while (!stack.empty()) {
        BasicBlock* cur = stack.back();
        stack.pop_back();
        if (const Instruction* term = cur->terminator()) {
            for_each_edge(*term, [&](const BranchTarget& tgt) {
                if (tgt.block && reachable.insert(tgt.block).second) {
                    stack.push_back(tgt.block);
                }
            });
        }
    }
    std::unordered_set<BasicBlock*> dead;
    for (BasicBlock* bb : fn.blocks()) {
        if (bb && !reachable.count(bb)) dead.insert(bb);
    }
    if (!dead.empty()) {
        fn.remove_blocks(dead);
        fn.rebuild_cfg_predecessors();
    }
}

bool rewrite_const_switches(Function& fn, Module& mod, TopologyOptStats* stats) {
    bool changed = false;
    Builder b(mod);
    b.set_function(&fn);

    for (BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        Instruction* term = bb->terminator();
        if (!term || term->opcode() != Opcode::switch_ || term->operand_count() < 1) continue;
        Value* key = term->operand(0);
        if (!key || (key->type() != Type::i32() && key->type() != Type::i64())) continue;

        const auto& sw_cases = term->switch_cases();
        if (sw_cases.size() < 3 || sw_cases.size() > 8) continue;

        bool def_fwd = false;
        auto def_arm = match_branch_target_const(term->default_target(), def_fwd);
        if (!def_arm) continue;

        std::vector<std::pair<int64_t, int64_t>> pairs;
        pairs.reserve(sw_cases.size());
        std::unordered_set<int64_t> seen_keys;
        bool all_ok = true;
        for (const SwitchCase& sc : sw_cases) {
            bool fwd = false;
            auto arm = match_branch_target_const(sc.target, fwd);
            if (!arm || arm->is_ret != def_arm->is_ret || arm->merge_bb != def_arm->merge_bb ||
                arm->val_type != def_arm->val_type) {
                all_ok = false;
                break;
            }
            int64_t nk = superopt::normalize_const(key->type(), sc.value);
            if (!seen_keys.insert(nk).second) {
                all_ok = false;
                break;
            }
            pairs.emplace_back(nk, arm->const_val);
        }
        if (!all_ok) continue;

        b.position_before(term);
        Value* val = emit_best_const_lookup(b, key, def_arm->val_type, pairs, def_arm->const_val);
        if (!val) continue;

        bb->remove_instruction(term);
        b.position_at_end(bb);
        if (def_arm->is_ret) {
            b.build_ret(val);
        } else {
            b.build_br(def_arm->merge_bb, {val});
        }
        changed = true;
        if (stats) ++stats->switch_rewrites;
    }

    if (changed) prune_unreachable_blocks(fn);
    return changed;
}

bool rewrite_const_branch_chains(Function& fn, Module& mod, TopologyOptStats* stats) {
    bool preds_built = false;
    bool changed = false;
    Builder b(mod);
    b.set_function(&fn);

    std::unordered_set<BasicBlock*> consumed;
    for (BasicBlock* head : fn.blocks()) {
        if (!head || consumed.count(head)) continue;
        Instruction* term = head->terminator();
        if (!term || term->opcode() != Opcode::br_if || term->operand_count() < 1) continue;
        Value* cond = term->operand(0);
        if (!cond || !cond->is_instruction()) continue;

        Value* key = nullptr;
        int64_t c0 = 0;
        if (!match_cmp_const(cond->defining_instruction(), Opcode::eq, key, c0)) continue;

        bool fwd0 = false;
        auto arm0 = match_branch_target_const(term->true_target(), fwd0);
        if (!arm0) continue;

        if (!preds_built) {
            fn.rebuild_cfg_predecessors();
            preds_built = true;
        }

        std::vector<std::pair<int64_t, int64_t>> pairs;
        std::unordered_set<int64_t> seen_keys;
        std::vector<BasicBlock*> chain_blocks;

        int64_t nk0 = superopt::normalize_const(key->type(), c0);
        seen_keys.insert(nk0);
        pairs.emplace_back(nk0, arm0->const_val);

        BasicBlock* cur = term->false_target().block;
        std::optional<PureConstArm> def_arm;
        bool valid_chain = term->false_target().args.empty();

        while (valid_chain && cur && pairs.size() < 8) {
            if (cur == head || consumed.count(cur) || cur->predecessors().size() != 1 || !cur->params().empty()) {
                valid_chain = false;
                break;
            }
            if (auto end_arm = match_pure_const_block(cur)) {
                if (end_arm->is_ret == arm0->is_ret && end_arm->merge_bb == arm0->merge_bb &&
                    end_arm->val_type == arm0->val_type) {
                    def_arm = end_arm;
                    chain_blocks.push_back(cur);
                    break;
                }
                valid_chain = false;
                break;
            }
            Instruction* cterm = cur->terminator();
            if (!cterm || cterm->opcode() != Opcode::br_if || cterm->operand_count() < 1) {
                valid_chain = false;
                break;
            }
            // Verify intermediate chain block has only pure iconst + eq + br_if.
            Value* ccond = cterm->operand(0);
            const Instruction* cmp_inst = (ccond && ccond->is_instruction()) ? ccond->defining_instruction() : nullptr;
            Value* ckey = nullptr;
            int64_t ck = 0;
            if (!match_cmp_const(cmp_inst, Opcode::eq, ckey, ck) || ckey != key) {
                valid_chain = false;
                break;
            }
            bool pure_mid = true;
            for (const Instruction* inst : *cur) {
                if (inst == cterm || inst == cmp_inst || is_pure_local_iconst(inst)) continue;
                pure_mid = false;
                break;
            }
            if (!pure_mid || !cterm->false_target().args.empty()) {
                valid_chain = false;
                break;
            }
            bool cfwd = false;
            auto carm = match_branch_target_const(cterm->true_target(), cfwd);
            if (!carm || carm->is_ret != arm0->is_ret || carm->merge_bb != arm0->merge_bb ||
                carm->val_type != arm0->val_type) {
                valid_chain = false;
                break;
            }
            int64_t nck = superopt::normalize_const(key->type(), ck);
            if (!seen_keys.insert(nck).second) {
                valid_chain = false;
                break;
            }
            pairs.emplace_back(nck, carm->const_val);
            chain_blocks.push_back(cur);

            // Check if false target directly branches to merge_bb(iconst).
            if (cterm->false_target().args.size() == 1) {
                bool dfwd = false;
                auto darm = match_branch_target_const(cterm->false_target(), dfwd);
                if (darm && darm->is_ret == arm0->is_ret && darm->merge_bb == arm0->merge_bb &&
                    darm->val_type == arm0->val_type) {
                    def_arm = darm;
                    break;
                }
            }
            cur = cterm->false_target().block;
        }

        if (!valid_chain || !def_arm || pairs.size() < 3) continue;

        b.position_before(term);
        Value* val = emit_best_const_lookup(b, key, arm0->val_type, pairs, def_arm->const_val);
        if (!val) continue;

        head->remove_instruction(term);
        b.position_at_end(head);
        if (arm0->is_ret) {
            b.build_ret(val);
        } else {
            b.build_br(arm0->merge_bb, {val});
        }
        for (BasicBlock* cb : chain_blocks) consumed.insert(cb);
        changed = true;
        if (stats) ++stats->branch_chain_rewrites;
    }

    if (changed) prune_unreachable_blocks(fn);
    return changed;
}

} // namespace

bool run_topology_opt(Function& fn, Module& mod, const TopologyOptOptions& opts) {
    bool changed = false;
    if (opts.enable_predicate_rewrites) {
        changed |= rewrite_predicate_trees(fn, mod, opts.stats);
    }
    if (opts.enable_switch_rewrites) {
        changed |= rewrite_const_switches(fn, mod, opts.stats);
    }
    if (opts.enable_branch_chain_rewrites) {
        changed |= rewrite_const_branch_chains(fn, mod, opts.stats);
    }
    return changed;
}

} // namespace brass
