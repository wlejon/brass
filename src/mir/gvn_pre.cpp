#include <brass/mir/gvn_pre.hpp>
#include <brass/mir/critical_edge.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/alias_analysis.hpp>
#include <brass/mir/memory_ssa.hpp>
#include <brass/mir/uses.hpp>
#include "gvn_pre_dataflow.hpp"
#include <algorithm>
#include <cstring>
#include <sstream>
#include <unordered_set>
#include <unordered_map>
#include <vector>

namespace brass {

std::string GvnPreStats::format_report() const {
    std::ostringstream ss;
    ss << "[gvn-pre] Expressions hoisted: " << expressions_hoisted << "\n"
       << "[gvn-pre] Expressions eliminated: " << expressions_eliminated << "\n"
       << "[gvn-pre] Critical edges split: " << critical_edges_split << "\n"
       << "[gvn-pre] Block parameters inserted: " << block_params_inserted;
    return ss.str();
}

void GvnPreStats::dump(std::ostream& os) const {
    os << format_report() << "\n";
}

namespace {

void append_branch_arg_to_target(Instruction* term, BasicBlock* target_bb, Value* arg) {
    if (!term || !target_bb || !arg) return;

    if (term->opcode() == Opcode::br) {
        if (term->branch_target().block == target_bb) {
            term->branch_target().args.push_back(arg);
        }
    } else if (term->opcode() == Opcode::br_if) {
        if (term->true_target().block == target_bb) {
            term->true_target().args.push_back(arg);
        }
        if (term->false_target().block == target_bb) {
            term->false_target().args.push_back(arg);
        }
    } else if (term->opcode() == Opcode::switch_) {
        if (term->default_target().block == target_bb) {
            term->default_target().args.push_back(arg);
        }
        for (auto& sc : term->switch_cases()) {
            if (sc.target.block == target_bb) {
                sc.target.args.push_back(arg);
            }
        }
    } else if (term->opcode() == Opcode::invoke) {
        if (term->normal_target().block == target_bb) {
            term->normal_target().args.push_back(arg);
        }
        if (term->unwind_target().block == target_bb) {
            term->unwind_target().args.push_back(arg);
        }
    }
}

Value* ensure_operand_available(Builder& b, Value* op, BasicBlock* bb, const DominatorTree& dom) {
    if (!op || !op->is_instruction()) return op;
    Instruction* def = op->defining_instruction();
    if (!def) return op;
    if (def->opcode() == Opcode::iconst_i32 ||
        def->opcode() == Opcode::iconst_i64 ||
        def->opcode() == Opcode::fconst_f64) {
        if (!def->parent() || !dom.dominates(def->parent(), bb)) {
            if (def->opcode() == Opcode::iconst_i32) {
                return b.build_iconst_i32(static_cast<int32_t>(def->imm_i64()));
            } else if (def->opcode() == Opcode::iconst_i64) {
                return b.build_iconst_i64(def->imm_i64());
            } else if (def->opcode() == Opcode::fconst_f64) {
                return def->type() == Type::f32()
                    ? b.build_fconst_f32(static_cast<float>(def->imm_f64()))
                    : b.build_fconst_f64(def->imm_f64());
            }
        }
    }
    return op;
}

Value* insert_hoisted_expression(
    Builder& b,
    const PreExpression& expr,
    const Instruction* exemplar,
    BasicBlock* bb,
    const DominatorTree& dom
) {
    Instruction* term = bb->terminator();
    if (term) {
        b.position_before(term);
    } else {
        b.position_at_end(bb);
    }

    Value* op0 = ensure_operand_available(b, const_cast<Value*>(expr.op0), bb, dom);
    Value* op1 = ensure_operand_available(b, const_cast<Value*>(expr.op1), bb, dom);
    Value* op2 = ensure_operand_available(b, const_cast<Value*>(expr.op2), bb, dom);

    Instruction* inst = b.arena().make<Instruction>(expr.opcode, expr.type);
    uint32_t val_id = b.current_function()->next_value_id();
    Value* res = b.arena().make<Value>(val_id, expr.type, ValueKind::InstructionResult);
    res->set_defining_instruction(inst);
    inst->set_result(res);

    if (op0) inst->add_operand(op0);
    if (op1) inst->add_operand(op1);
    if (op2) inst->add_operand(op2);
    if (expr.opcode == Opcode::fconst_f64) {
        double f = 0.0;
        std::memcpy(&f, &expr.imm_bits, sizeof(double));
        inst->set_imm_f64(f);
    } else {
        inst->set_imm_i64(static_cast<int64_t>(expr.imm_bits));
    }
    inst->set_offset(expr.offset);
    inst->set_scale(expr.scale);
    inst->set_memory_type(expr.memory_type);
    inst->set_symbol(expr.symbol);

    if (exemplar) {
        inst->set_loc(exemplar->loc());
        if (expr.opcode == Opcode::load) {
            inst->set_alias_class(exemplar->alias_class());
            if (exemplar->non_trapping_load()) {
                inst->set_non_trapping_load(true);
            }
            if (exemplar->non_moving_load()) {
                inst->set_non_moving_load(true);
            }
        }
    }

    b.insert(inst);
    return res;
}

} // namespace

bool gvn_pre_function(Function& fn) {
    GvnPreOptions options;
    return gvn_pre_function(fn, options);
}

bool gvn_pre_function(Function& fn, const GvnPreOptions& options) {
    if (fn.name().starts_with("__wrapper_")) {
        return false;
    }
    fn.rebuild_cfg_predecessors();
    bool overall_changed = false;

    // 1. Critical Edge Splitting
    if (options.enable_critical_edge_splitting) {
        CriticalEdgeStats ce_stats;
        bool ce_changed = split_critical_edges(fn, &ce_stats);
        if (ce_changed) {
            overall_changed = true;
            if (options.stats) {
                options.stats->critical_edges_split += ce_stats.critical_edges_split;
            }
        }
    }

    if (!options.enable_pre) {
        return overall_changed;
    }

    // 2. Iterative GVN-PRE optimization loop. The dominator tree is built
    // once: an iteration inserts and removes only non-terminator
    // instructions, adds block parameters and appends branch arguments, so
    // the blocks and edges it was built from stay as they are. The alias
    // analysis is per iteration, since it answers for the values the
    // previous iteration made.
    fn.rebuild_cfg_predecessors();
    const DominatorTree dom(fn);

    // Block list, ordinals, natural loops, and CFG cycles stay unchanged
    // across iterations because an iteration only inserts/removes
    // non-terminator instructions, adds block parameters, and appends branch
    // arguments. Build them once before the loop.
    std::vector<BasicBlock*> cfg_blocks;
    DenseIdMap<BasicBlock, uint32_t> cfg_ord(fn.current_next_block_id());
    cfg_blocks.reserve(fn.blocks().size());
    for (BasicBlock* b : fn.blocks()) {
        if (!b) continue;
        const uint32_t ord = static_cast<uint32_t>(cfg_blocks.size());
        cfg_blocks.push_back(b);
        cfg_ord.insert(b, ord);
    }
    const size_t n_blocks = cfg_blocks.size();

    // The natural loops — a backedge latch -> header with a preheader, and
    // the blocks that reach the latch without passing the header — in the
    // (latch, header) order the LICM step visits them.
    struct NaturalLoop {
        BasicBlock* header;
        BasicBlock* latch;
        BasicBlock* preheader;
        std::vector<uint8_t> has_block;
        std::vector<BasicBlock*> blocks;
    };
    std::vector<NaturalLoop> loops;
    for (BasicBlock* latch : cfg_blocks) {
        if (!dom.is_reachable(latch)) continue;
        for (BasicBlock* header : latch->successors()) {
            if (!header || !dom.is_reachable(header)) continue;
            if (!dom.dominates(header, latch)) continue; // Not a backedge

            // Find loop preheader: a predecessor of `header` that dominates `header` and is not dominated by header
            BasicBlock* preheader = nullptr;
            for (BasicBlock* pred : header->predecessors()) {
                if (pred && pred != latch && !dom.dominates(header, pred) && dom.dominates(pred, header)) {
                    preheader = pred;
                    break;
                }
            }
            if (!preheader) continue;

            NaturalLoop loop{header, latch, preheader, std::vector<uint8_t>(n_blocks, 0), {}};
            auto add_loop_block = [&](BasicBlock* blk) -> bool {
                const uint32_t* o = cfg_ord.find(blk);
                if (!o || loop.has_block[*o]) return false;
                loop.has_block[*o] = 1;
                loop.blocks.push_back(blk);
                return true;
            };
            add_loop_block(header);
            if (latch != header) {
                add_loop_block(latch);
                std::vector<BasicBlock*> worklist;
                worklist.push_back(latch);
                while (!worklist.empty()) {
                    BasicBlock* cur = worklist.back();
                    worklist.pop_back();
                    for (BasicBlock* pred : cur->predecessors()) {
                        if (pred && add_loop_block(pred)) {
                            worklist.push_back(pred);
                        }
                    }
                }
            }
            loops.push_back(std::move(loop));
        }
    }

    // Blocks on some CFG cycle (a non-trivial strongly connected
    // component, so irreducible cycles count too). An expression with a
    // single evaluation outside every cycle has nothing this pass can do
    // for it: hoisting out of a loop needs an evaluation in one, and a
    // join is only partially redundant when the expression is both
    // anticipated below it and available above it — one evaluation is
    // both only from inside a cycle. A load is the exception, since a
    // must-alias store can make it available; that is filtered on the
    // store types the index recorded.
    std::vector<uint8_t> is_cyclic(n_blocks, 0);
    {
        constexpr uint32_t kUnvisited = ~uint32_t{0};
        std::vector<uint32_t> dfs_index(n_blocks, kUnvisited);
        std::vector<uint32_t> low_link(n_blocks, 0);
        std::vector<uint8_t> on_stack(n_blocks, 0);
        std::vector<uint32_t> scc_stack;
        scc_stack.reserve(n_blocks);
        struct Frame {
            uint32_t ord;
            SuccessorList succs;
            size_t next_succ;
        };
        uint32_t next_index = 0;
        std::vector<Frame> frames;
        for (uint32_t root = 0; root < n_blocks; ++root) {
            if (dfs_index[root] != kUnvisited) continue;
            frames.clear();
            frames.push_back(Frame{root, cfg_blocks[root]->successors(), 0});
            dfs_index[root] = low_link[root] = next_index++;
            scc_stack.push_back(root);
            on_stack[root] = 1;
            while (!frames.empty()) {
                Frame& frame = frames.back();
                const uint32_t u = frame.ord;
                if (frame.next_succ < frame.succs.size()) {
                    const BasicBlock* succ = frame.succs[frame.next_succ++];
                    if (!succ) continue;
                    const uint32_t v = cfg_ord.value_or(succ, kUnvisited);
                    if (v == kUnvisited) continue;
                    if (dfs_index[v] == kUnvisited) {
                        dfs_index[v] = low_link[v] = next_index++;
                        scc_stack.push_back(v);
                        on_stack[v] = 1;
                        frames.push_back(Frame{v, succ->successors(), 0});
                    } else if (on_stack[v]) {
                        low_link[u] = std::min(low_link[u], dfs_index[v]);
                    }
                    continue;
                }
                if (low_link[u] == dfs_index[u]) {
                    size_t comp_begin = scc_stack.size();
                    while (comp_begin > 0) {
                        --comp_begin;
                        const uint32_t member = scc_stack[comp_begin];
                        on_stack[member] = 0;
                        if (member == u) break;
                    }
                    const size_t count = scc_stack.size() - comp_begin;
                    bool cyclic = count > 1;
                    if (!cyclic) {
                        for (const BasicBlock* succ : frame.succs) {
                            if (succ == cfg_blocks[u]) { cyclic = true; break; }
                        }
                    }
                    if (cyclic) {
                        for (size_t k = comp_begin; k < scc_stack.size(); ++k) {
                            is_cyclic[scc_stack[k]] = 1;
                        }
                    }
                    scc_stack.resize(comp_begin);
                }
                frames.pop_back();
                if (!frames.empty()) {
                    const uint32_t parent = frames.back().ord;
                    low_link[parent] = std::min(low_link[parent], low_link[u]);
                }
            }
        }
    }

    for (size_t iter = 0; iter < options.max_iterations; ++iter) {
        bool iter_changed = false;

        AliasAnalysis aa(fn);

        PreLeaders value_leaders;

        // Populate value leaders for constant instructions so equivalent constants share a leader
        struct ConstKey {
            Opcode op;
            Type type;
            uint64_t bits;
            bool operator==(const ConstKey& other) const noexcept {
                return op == other.op && type == other.type && bits == other.bits;
            }
        };
        struct ConstKeyHash {
            size_t operator()(const ConstKey& k) const noexcept {
                size_t h = (static_cast<size_t>(k.op) * 31) ^ (static_cast<size_t>(k.type.kind()) * 131);
                return h ^ static_cast<size_t>(k.bits);
            }
        };
        std::unordered_map<ConstKey, const Value*, ConstKeyHash> const_leaders;

        for (const BasicBlock* bb : fn.blocks()) {
            if (!bb) continue;
            for (const Instruction* inst : *bb) {
                if (!inst || !inst->produces_value()) continue;
                Opcode op = inst->opcode();
                if (op == Opcode::iconst_i32 || op == Opcode::iconst_i64 || op == Opcode::fconst_f64) {
                    uint64_t bits = 0;
                    if (op == Opcode::fconst_f64) {
                        double f = inst->imm_f64();
                        std::memcpy(&bits, &f, sizeof(double));
                    } else {
                        bits = static_cast<uint64_t>(inst->imm_i64());
                    }
                    ConstKey key{op, inst->type(), bits};
                    auto it = const_leaders.find(key);
                    if (it == const_leaders.end()) {
                        const_leaders[key] = inst->result();
                        value_leaders[inst->result()] = inst->result();
                    } else {
                        value_leaders[inst->result()] = it->second;
                    }
                }
            }
        }

        // One walk indexes every candidate's evaluations, every operand
        // definition and every memory writer; each expression below is then
        // analysed from its own events (gvn_pre_dataflow.hpp).
        PreFunctionIndex index;
        index.build(fn, value_leaders, options.enable_load_pre);

        PreDataflow dataflow(fn, dom, aa, index);

        for (const PreExpression& expr : index.candidates) {
            const Instruction* exemplar = index.exemplars.at(expr);
            const auto& evals = index.evaluations.at(expr);
            if (evals.size() == 1) {
                // A lone evaluation can only be hoisted out of a cycle or fed
                // by a store of its type; anything else has nothing to gain
                // from the dataflow, and skipping it is most of the pass on
                // straight-line code.
                const PreFunctionIndex::Position* pos = index.positions.find(evals.front());
                const bool in_cycle = pos != nullptr && is_cyclic[pos->block] != 0;
                const bool store_may_supply = expr.is_load() && index.has_store_of_type(expr.memory_type);
                if (!in_cycle && !store_may_supply) continue;
            }
            dataflow.analyze_expression(expr, exemplar);

            // A. Check for Loop Invariant Code Motion (LICM):
            // If an expression is computed inside a loop, all its operands dominate the loop preheader,
            // and no instruction in the loop clobbers it, hoist it to the preheader.
            // Asked from the evaluations' side: a loop holds one when one of
            // the (few) evaluating blocks is in it, which costs nothing like a
            // walk over every loop's blocks for every expression.
            const std::vector<BasicBlock*> eval_blocks = dataflow.evaluation_blocks();
            for (const NaturalLoop& loop : loops) {
                BasicBlock* preheader = loop.preheader;

                bool has_loop_eval = false;
                for (BasicBlock* b_block : eval_blocks) {
                    const uint32_t* o = cfg_ord.find(b_block);
                    if (o && loop.has_block[*o]) {
                        has_loop_eval = true;
                        break;
                    }
                }
                if (!has_loop_eval) continue;

                // Expression operands must dominate the preheader
                if (!dataflow.can_evaluate_at_end(preheader, expr, exemplar)) continue;

                // If expression is memory load, the entire loop must be transparent
                if (expr.is_load()) {
                    bool loop_transparent = true;
                    for (BasicBlock* b_block : loop.blocks) {
                        if (!dataflow.is_transparent(b_block)) {
                            loop_transparent = false;
                            break;
                        }
                    }
                    if (!loop_transparent) continue;
                }

                // Hoist expression to preheader if not already available at exit
                Value* hoisted_val = dataflow.available_at_exit(preheader);
                if (!hoisted_val) {
                    Builder b(fn);
                    hoisted_val = insert_hoisted_expression(b, expr, exemplar, preheader, dom);
                    if (options.stats) options.stats->expressions_hoisted++;
                }

                // Eliminate all evaluations in the loop
                for (BasicBlock* b_block : loop.blocks) {
                    const auto& b_info = dataflow.get_local_info(b_block);
                    std::vector<Instruction*> to_remove(b_info.evaluations.begin(), b_info.evaluations.end());
                    for (Instruction* inst : to_remove) {
                        if (inst && inst->parent()) {
                            replace_all_uses(fn, inst->result(), hoisted_val);
                            inst->parent()->remove_instruction(inst);
                            if (options.stats) options.stats->expressions_eliminated++;
                        }
                    }
                }

                iter_changed = true;
                break;
            }

            if (iter_changed) break;

            // B. Check Join/Merge blocks for Partial Redundancy. Only a block
            // the expression is anticipated at can be one, and the dataflow
            // lists exactly those, in block order.
            for (BasicBlock* bb : dataflow.anticipated_blocks()) {
                if (!bb) continue;
                if (bb->predecessors().size() <= 1) continue;

                // Loop headers must not be treated as join/merge blocks for PRE.
                // Hoisting out of loops is handled by LICM (Part A).
                bool is_loop_header = false;
                for (BasicBlock* pred : bb->predecessors()) {
                    if (pred && dom.dominates(bb, pred)) {
                        is_loop_header = true;
                        break;
                    }
                }
                if (is_loop_header) continue;

                // Must be anticipated at entry of bb
                if (!dataflow.is_anticipated_at_entry(bb)) {
                    const auto& info = dataflow.get_local_info(bb);
                    if (!info.ant_loc) continue;
                }

                // Check availability across predecessors
                std::vector<BasicBlock*> missing_preds;
                std::vector<BasicBlock*> avail_preds;

                for (BasicBlock* pred : bb->predecessors()) {
                    if (!pred) continue;
                    Value* avail_v = dataflow.available_at_exit(pred);
                    if (avail_v) {
                        avail_preds.push_back(pred);
                    } else {
                        missing_preds.push_back(pred);
                    }
                }

                // Partial redundancy requires some available and some missing
                if (avail_preds.empty() || missing_preds.empty()) {
                    continue;
                }

                // Check if all missing predecessors can safely evaluate expr
                bool can_hoist_all = true;
                for (BasicBlock* pred : missing_preds) {
                    if (!dataflow.can_evaluate_at_end(pred, expr, exemplar)) {
                        can_hoist_all = false;
                        break;
                    }
                }
                if (!can_hoist_all) continue;

                // Hoist computation to all missing predecessors
                Builder b(fn);
                std::unordered_map<BasicBlock*, Value*> incoming_values;

                for (BasicBlock* pred : avail_preds) {
                    incoming_values[pred] = dataflow.available_at_exit(pred);
                }

                for (BasicBlock* pred : missing_preds) {
                    Value* v_new = insert_hoisted_expression(b, expr, exemplar, pred, dom);
                    incoming_values[pred] = v_new;
                    if (options.stats) options.stats->expressions_hoisted++;
                }

                // Check if all incoming values are identical
                bool all_identical = true;
                Value* first_val = incoming_values[bb->predecessors()[0]];
                for (BasicBlock* pred : bb->predecessors()) {
                    if (incoming_values[pred] != first_val) {
                        all_identical = false;
                        break;
                    }
                }

                Value* unified_val = nullptr;
                if (all_identical) {
                    unified_val = first_val;
                } else {
                    // Inject a block parameter at bb
                    unified_val = b.add_block_param(bb, expr.type);
                    if (options.stats) options.stats->block_params_inserted++;

                    // Update all predecessor branch targets to pass the incoming value
                    for (BasicBlock* pred : bb->predecessors()) {
                        Instruction* term = pred->terminator();
                        if (term) {
                            append_branch_arg_to_target(term, bb, incoming_values[pred]);
                        }
                    }
                }

                // Eliminate evaluations of expr in bb and dominated blocks
                const auto& info = dataflow.get_local_info(bb);
                std::vector<Instruction*> to_remove(info.evaluations.begin(), info.evaluations.end());
                for (Instruction* inst : to_remove) {
                    if (inst && inst->parent()) {
                        replace_all_uses(fn, inst->result(), unified_val);
                        inst->parent()->remove_instruction(inst);
                        if (options.stats) options.stats->expressions_eliminated++;
                    }
                }

                iter_changed = true;
                break;
            }

            if (iter_changed) break;
        }

        if (iter_changed) {
            overall_changed = true;
            fn.rebuild_cfg_predecessors();
        } else {
            break;
        }
    }

    return overall_changed;
}

bool gvn_pre_module(Module& mod) {
    GvnPreOptions options;
    return gvn_pre_module(mod, options);
}

bool gvn_pre_module(Module& mod, const GvnPreOptions& options) {
    bool changed = false;
    for (Function* fn : mod.functions()) {
        if (fn && !fn->name().starts_with("__wrapper_")) {
            changed |= gvn_pre_function(*fn, options);
        }
    }
    return changed;
}

} // namespace brass
