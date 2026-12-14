#include <brass/mir/sccp.hpp>
#include "sccp_lattice.hpp"
#include <brass/mir/builder.hpp>
#include <brass/mir/uses.hpp>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>

namespace brass {

namespace {

struct Edge {
    BasicBlock* from = nullptr;
    BasicBlock* to = nullptr;

    bool operator==(const Edge& o) const noexcept {
        return from == o.from && to == o.to;
    }
};

struct EdgeHash {
    size_t operator()(const Edge& e) const noexcept {
        return std::hash<void*>()(e.from) ^ (std::hash<void*>()(e.to) << 1);
    }
};

struct PhiArgUse {
    BasicBlock* from_bb = nullptr;
    BasicBlock* dest_bb = nullptr;
    size_t param_idx = 0;
};

// A constant for `lat`, built just before `at`: where the value it stands for
// was defined, so it dominates exactly the uses that value did. Materializing
// every folded constant in the entry block instead made each one live from
// the entry to its use — on a bundled library's straight-line top level,
// thousands of registers live across tens of thousands of blocks, which
// liveness and register allocation pay for per block — and finding the
// entry's existing copy was a scan of an entry block that kept growing.
Value* make_constant(Function& fn, const LatticeValue& lat, Instruction* at) {
    if (!at) return nullptr;
    Builder b(*fn.parent());
    b.position_before(at);
    if (lat.type() == Type::i32()) {
        return b.build_iconst_i32(lat.as_i32());
    }
    if (lat.type() == Type::i64()) {
        return b.build_iconst_i64(lat.as_i64());
    }
    if (lat.type() == Type::ptr()) {
        return b.build_iconst_i64(static_cast<int64_t>(lat.as_ptr()));
    }
    if (lat.type() == Type::f64()) {
        return b.build_fconst_f64(lat.as_f64());
    }
    if (lat.type() == Type::f32()) {
        return b.build_fconst_f32(lat.as_f32());
    }

    return nullptr;
}

class SccpEngine {
public:
    SccpEngine(Function& fn, const SccpOptions& options)
        : fn_(fn), options_(options) {}

    bool run() {
        if (fn_.blocks().empty() || !fn_.entry_block()) {
            return false;
        }

        build_def_use_info();
        initialize_worklists();
        solve_fixed_point();
        return materialize();
    }

private:
    Function& fn_;
    const SccpOptions& options_;

    std::vector<Edge> cfg_worklist_;
    std::unordered_set<Edge, EdgeHash> extra_executable_edges_;
    DenseIdMap<BasicBlock, uint8_t> exec_out_bits_; // bit 0: br / br_if.true, bit 1: br_if.false
    DenseIdMap<BasicBlock, uint8_t> executable_blocks_;

    struct LatEntry {
        LatticeValue val = LatticeValue::make_top();
        uint8_t in_worklist = 0;
    };
    struct Range {
        uint32_t off = 0;
        uint32_t cnt = 0;
    };

    std::vector<Value*> ssa_worklist_;
    DenseIdMap<Value, LatEntry> lattice_;

    // Flat CSR def-use tables (zero per-value heap allocations, single map each).
    DenseIdMap<Value, Range> user_range_;
    std::vector<Instruction*> user_data_;

    DenseIdMap<Value, Range> phi_range_;
    std::vector<PhiArgUse> phi_data_;

    std::unordered_set<BasicBlock*> resume_targets_;

    LatticeValue get_lattice(const Value* v) const {
        if (!v) return LatticeValue::make_top();
        if (const LatEntry* found = lattice_.find(v)) {
            return found->val;
        }
        return LatticeValue::make_top();
    }

    void set_lattice(Value* v, const LatticeValue& new_val) {
        if (!v) return;
        LatEntry& slot = lattice_.get_or_insert(v, LatEntry{});
        if (slot.val != new_val) {
            slot.val = new_val;
            if (!slot.in_worklist) {
                slot.in_worklist = 1;
                ssa_worklist_.push_back(v);
            }
        }
    }

    static uint8_t fast_edge_mask(BasicBlock* from, BasicBlock* to) noexcept {
        if (!from) return 0;
        const Instruction* term = from->terminator();
        if (!term) return 0;
        const Opcode op = term->opcode();
        if (op == Opcode::br) {
            return (term->branch_target().block == to) ? 1u : 0u;
        }
        if (op == Opcode::br_if) {
            uint8_t mask = 0;
            if (term->true_target().block == to) mask |= 1u;
            if (term->false_target().block == to) mask |= 2u;
            return mask;
        }
        return 0;
    }

    bool is_edge_executable(BasicBlock* from, BasicBlock* to) const {
        if (const uint8_t mask = fast_edge_mask(from, to)) {
            return (exec_out_bits_.value_or(from, 0) & mask) != 0;
        }
        return extra_executable_edges_.find(Edge{from, to}) != extra_executable_edges_.end();
    }

    void mark_edge_executable(BasicBlock* from, BasicBlock* to) {
        if (!to) return;
        if (const uint8_t mask = fast_edge_mask(from, to)) {
            uint8_t& bits = exec_out_bits_.get_or_insert(from, 0);
            if ((bits & mask) == 0) {
                bits |= mask;
                cfg_worklist_.push_back(Edge{from, to});
            }
            return;
        }
        Edge edge{from, to};
        if (extra_executable_edges_.insert(edge).second) {
            cfg_worklist_.push_back(edge);
        }
    }

    void build_def_use_info() {
        const size_t n_blocks = fn_.current_next_block_id();
        const size_t n_vals = fn_.current_next_value_id();
        exec_out_bits_.reserve(n_blocks);
        executable_blocks_.reserve(n_blocks);
        lattice_.reserve(n_vals);
        user_range_.reserve(n_vals);
        phi_range_.reserve(n_vals);

        for (const auto& rp : fn_.resume_points()) {
            if (rp.second) {
                resume_targets_.insert(rp.second);
            }
        }

        // Pass 1: count uses per Value for flat CSR sizing.
        size_t total_users = 0;
        size_t total_phis = 0;
        for (BasicBlock* bb : fn_.blocks()) {
            if (!bb) continue;
            for (Instruction* inst : *bb) {
                if (!inst) continue;
                for (size_t i = 0; i < inst->operand_count(); ++i) {
                    if (Value* op = inst->operand(i)) {
                        ++user_range_[op].cnt;
                        ++total_users;
                    }
                }
                if (inst->has_extra()) {
                    for (Value* sv : inst->state_map()) {
                        if (sv) {
                            ++user_range_[sv].cnt;
                            ++total_users;
                        }
                    }
                    auto count_target_args = [&](const BranchTarget& bt) {
                        if (!bt.block) return;
                        for (Value* arg : bt.args) {
                            if (arg) {
                                ++phi_range_[arg].cnt;
                                ++total_phis;
                            }
                        }
                    };
                    const Opcode op = inst->opcode();
                    if (op == Opcode::br) {
                        count_target_args(inst->branch_target());
                    } else if (op == Opcode::br_if) {
                        count_target_args(inst->true_target());
                        count_target_args(inst->false_target());
                    } else if (op == Opcode::switch_) {
                        count_target_args(inst->default_target());
                        for (const auto& sc : inst->switch_cases()) count_target_args(sc.target);
                    } else if (op == Opcode::invoke) {
                        count_target_args(inst->normal_target());
                        count_target_args(inst->unwind_target());
                    }
                }
            }
        }

        user_data_.resize(total_users);
        phi_data_.resize(total_phis);
        uint32_t u_pos = 0;
        user_range_.for_each_mut([&](const Value*, Range& r) {
            r.off = u_pos;
            u_pos += r.cnt;
            r.cnt = 0;
        });
        uint32_t p_pos = 0;
        phi_range_.for_each_mut([&](const Value*, Range& r) {
            r.off = p_pos;
            p_pos += r.cnt;
            r.cnt = 0;
        });

        // Pass 2: fill CSR arrays in-place using `r.cnt` as the write cursor.
        for (BasicBlock* bb : fn_.blocks()) {
            if (!bb) continue;
            for (Instruction* inst : *bb) {
                if (!inst) continue;
                for (size_t i = 0; i < inst->operand_count(); ++i) {
                    if (Value* op = inst->operand(i)) {
                        Range& r = *user_range_.find(op);
                        user_data_[r.off + r.cnt++] = inst;
                    }
                }
                if (inst->has_extra()) {
                    for (Value* sv : inst->state_map()) {
                        if (sv) {
                            Range& r = *user_range_.find(sv);
                            user_data_[r.off + r.cnt++] = inst;
                        }
                    }
                    auto record_target_args = [&](const BranchTarget& bt) {
                        if (!bt.block) return;
                        for (size_t i = 0; i < bt.args.size(); ++i) {
                            if (Value* arg = bt.args[i]) {
                                Range& r = *phi_range_.find(arg);
                                phi_data_[r.off + r.cnt++] = PhiArgUse{bb, bt.block, i};
                            }
                        }
                    };
                    const Opcode op = inst->opcode();
                    if (op == Opcode::br) {
                        record_target_args(inst->branch_target());
                    } else if (op == Opcode::br_if) {
                        record_target_args(inst->true_target());
                        record_target_args(inst->false_target());
                    } else if (op == Opcode::switch_) {
                        record_target_args(inst->default_target());
                        for (const auto& sc : inst->switch_cases()) record_target_args(sc.target);
                    } else if (op == Opcode::invoke) {
                        record_target_args(inst->normal_target());
                        record_target_args(inst->unwind_target());
                    }
                }
            }
        }
    }

    void initialize_worklists() {
        BasicBlock* entry = fn_.entry_block();
        // Function parameters on entry block start at Bottom
        for (Value* param : entry->params()) {
            if (param) {
                set_lattice(param, LatticeValue::make_bottom(param->type()));
            }
        }

        // Resume point targets are external entry points; their params start at Bottom
        for (BasicBlock* r_target : resume_targets_) {
            for (Value* param : r_target->params()) {
                if (param) {
                    set_lattice(param, LatticeValue::make_bottom(param->type()));
                }
            }
            mark_edge_executable(nullptr, r_target);
        }

        mark_edge_executable(nullptr, entry);
    }

    void evaluate_block_param(BasicBlock* dest, size_t idx) {
        if (dest == fn_.entry_block() || resume_targets_.find(dest) != resume_targets_.end()) {
            return;
        }
        if (idx >= dest->param_count()) return;

        Value* param = dest->param(idx);
        LatticeValue merged = LatticeValue::make_top();

        for (BasicBlock* pred : dest->predecessors()) {
            if (!is_edge_executable(pred, dest)) {
                continue;
            }
            Instruction* term = pred->terminator();
            if (!term) continue;

            auto check_bt = [&](const BranchTarget& bt) {
                if (bt.block == dest && idx < bt.args.size()) {
                    Value* arg = bt.args[idx];
                    LatticeValue arg_lat = get_lattice(arg);
                    merged = merged.meet(arg_lat);
                }
            };

            if (term->opcode() == Opcode::br) {
                check_bt(term->branch_target());
            } else if (term->opcode() == Opcode::br_if) {
                check_bt(term->true_target());
                check_bt(term->false_target());
            } else if (term->opcode() == Opcode::switch_) {
                check_bt(term->default_target());
                for (const auto& sc : term->switch_cases()) {
                    check_bt(sc.target);
                }
            } else if (term->opcode() == Opcode::invoke) {
                check_bt(term->normal_target());
                check_bt(term->unwind_target());
            }
        }

        set_lattice(param, merged);
    }

    void evaluate_block_params(BasicBlock* dest) {
        for (size_t i = 0; i < dest->param_count(); ++i) {
            evaluate_block_param(dest, i);
        }
    }

    void evaluate_instruction(Instruction* inst) {
        Opcode op = inst->opcode();

        if (op == Opcode::iconst_i32) {
            set_lattice(inst->result(), LatticeValue::make_i32(inst->imm_i32()));
            return;
        }
        if (op == Opcode::iconst_i64) {
            set_lattice(inst->result(), LatticeValue::make_i64(inst->imm_i64()));
            return;
        }
        if (op == Opcode::fconst_f64) {
            if (inst->type() == Type::f32()) {
                set_lattice(inst->result(), LatticeValue::make_f32(static_cast<float>(inst->imm_f64())));
            } else {
                set_lattice(inst->result(), LatticeValue::make_f64(inst->imm_f64()));
            }
            return;
        }

        if (op == Opcode::br) {
            mark_edge_executable(inst->parent(), inst->branch_target().block);
            return;
        }

        if (op == Opcode::invoke) {
            mark_edge_executable(inst->parent(), inst->normal_target().block);
            mark_edge_executable(inst->parent(), inst->unwind_target().block);
            if (inst->produces_value()) {
                set_lattice(inst->result(), LatticeValue::make_bottom(inst->type()));
            }
            return;
        }

        if (op == Opcode::landing_pad) {
            if (inst->produces_value()) {
                set_lattice(inst->result(), LatticeValue::make_bottom(inst->type()));
            }
            return;
        }

        if (op == Opcode::br_if) {
            Value* cond = inst->operand(0);
            LatticeValue c_lat = get_lattice(cond);
            if (c_lat.is_constant()) {
                if (!c_lat.is_int_zero()) {
                    mark_edge_executable(inst->parent(), inst->true_target().block);
                } else {
                    mark_edge_executable(inst->parent(), inst->false_target().block);
                }
            } else if (c_lat.is_bottom()) {
                mark_edge_executable(inst->parent(), inst->true_target().block);
                mark_edge_executable(inst->parent(), inst->false_target().block);
            }
            return;
        }

        if (op == Opcode::switch_) {
            Value* sel = inst->operand(0);
            LatticeValue s_lat = get_lattice(sel);
            if (s_lat.is_constant()) {
                int64_t val = s_lat.as_i64();
                bool matched = false;
                for (const auto& sc : inst->switch_cases()) {
                    if (sc.value == val) {
                        mark_edge_executable(inst->parent(), sc.target.block);
                        matched = true;
                        break;
                    }
                }
                if (!matched) {
                    mark_edge_executable(inst->parent(), inst->default_target().block);
                }
            } else if (s_lat.is_bottom()) {
                mark_edge_executable(inst->parent(), inst->default_target().block);
                for (const auto& sc : inst->switch_cases()) {
                    mark_edge_executable(inst->parent(), sc.target.block);
                }
            }
            return;
        }

        if (op == Opcode::select) {
            LatticeValue cond = get_lattice(inst->operand(0));
            LatticeValue tv = get_lattice(inst->operand(1));
            LatticeValue fv = get_lattice(inst->operand(2));
            set_lattice(inst->result(), evaluate_select(cond, tv, fv));
            return;
        }

        if (is_arithmetic(op) || is_bitwise(op) || is_comparison(op)) {
            if (inst->operand_count() == 1) {
                LatticeValue op0 = get_lattice(inst->operand(0));
                set_lattice(inst->result(), evaluate_unary(op, inst->type(), op0));
            } else if (inst->operand_count() == 2) {
                LatticeValue op0 = get_lattice(inst->operand(0));
                LatticeValue op1 = get_lattice(inst->operand(1));
                set_lattice(inst->result(), evaluate_binary(op, inst->type(), op0, op1));
            } else if ((op == Opcode::fma_f32 || op == Opcode::fma_f64) && inst->operand_count() == 3) {
                set_lattice(inst->result(), evaluate_fma(op, inst->type(), get_lattice(inst->operand(0)),
                                                         get_lattice(inst->operand(1)), get_lattice(inst->operand(2))));
            } else if (inst->produces_value()) {
                // A value this pass does not evaluate is unknown, never left
                // at Top: Top meets a constant as that constant, so a loop
                // accumulator fed by it would fold to its initial value.
                set_lattice(inst->result(), LatticeValue::make_bottom(inst->type()));
            }
            return;
        }

        if (is_conversion(op)) {
            LatticeValue op0 = get_lattice(inst->operand(0));
            set_lattice(inst->result(), evaluate_conversion(op, inst->type(), op0));
            return;
        }

        if (op == Opcode::guard || op == Opcode::resume_point) {
            return;
        }

        if (inst->produces_value()) {
            set_lattice(inst->result(), LatticeValue::make_bottom(inst->type()));
        }
    }

    void solve_fixed_point() {
        while (!cfg_worklist_.empty() || !ssa_worklist_.empty()) {
            while (!cfg_worklist_.empty()) {
                Edge edge = cfg_worklist_.back();
                cfg_worklist_.pop_back();

                BasicBlock* dest = edge.to;
                uint8_t& exec = executable_blocks_.get_or_insert(dest, 0);
                const bool first_visit = (exec == 0);
                exec = 1;

                if (first_visit) {
                    evaluate_block_params(dest);
                    for (Instruction* inst : *dest) {
                        evaluate_instruction(inst);
                    }
                } else {
                    evaluate_block_params(dest);
                }
            }

            while (!ssa_worklist_.empty()) {
                Value* val = ssa_worklist_.back();
                ssa_worklist_.pop_back();
                if (LatEntry* e = lattice_.find(val)) e->in_worklist = 0;

                if (const Range* r = user_range_.find(val)) {
                    const uint32_t end = r->off + r->cnt;
                    for (uint32_t i = r->off; i < end; ++i) {
                        Instruction* user_inst = user_data_[i];
                        if (executable_blocks_.value_or(user_inst->parent(), 0)) {
                            evaluate_instruction(user_inst);
                        }
                    }
                }

                if (const Range* r = phi_range_.find(val)) {
                    const uint32_t end = r->off + r->cnt;
                    for (uint32_t i = r->off; i < end; ++i) {
                        const auto& entry = phi_data_[i];
                        if (is_edge_executable(entry.from_bb, entry.dest_bb)) {
                            evaluate_block_param(entry.dest_bb, entry.param_idx);
                        }
                    }
                }
            }
        }
    }

    bool materialize() {
        bool changed = false;

        // 1. Guard Elimination
        if (options_.enable_guard_elim) {
            for (BasicBlock* bb : fn_.blocks()) {
                if (!bb || !executable_blocks_.value_or(bb, 0)) {
                    continue;
                }
                Instruction* cur = bb->head();
                while (cur) {
                    Instruction* next = cur->next();
                    if (cur->opcode() == Opcode::guard) {
                        Value* cond = cur->operand(0);
                        LatticeValue c_lat = get_lattice(cond);
                        if (c_lat.is_constant()) {
                            if (c_lat.as_i32() != 0) {
                                // Guard provably succeeds: remove guard completely
                                bb->remove_instruction(cur);
                                if (options_.stats) options_.stats->guards_eliminated++;
                                changed = true;
                            } else {
                                // Guard provably fails: remove subsequent instructions and insert unreachable
                                Instruction* rem = cur->next();
                                while (rem) {
                                    Instruction* rem_next = rem->next();
                                    bb->remove_instruction(rem);
                                    rem = rem_next;
                                }
                                Builder b(*fn_.parent());
                                b.position_at_end(bb);
                                b.build_unreachable();
                                if (options_.stats) options_.stats->guards_always_failing++;
                                changed = true;
                                break;
                            }
                        }
                    }
                    cur = next;
                }
            }
        }

        // 2. Branch Folding
        if (options_.enable_branch_folding) {
            for (BasicBlock* bb : fn_.blocks()) {
                if (!bb || !executable_blocks_.value_or(bb, 0)) {
                    continue;
                }
                Instruction* term = bb->terminator();
                if (!term) continue;

                if (term->opcode() == Opcode::br_if) {
                    Value* cond = term->operand(0);
                    LatticeValue c_lat = get_lattice(cond);
                    if (c_lat.is_constant()) {
                        BranchTarget target = (c_lat.as_i32() != 0) ? term->true_target() : term->false_target();
                        term->set_opcode(Opcode::br);
                        term->true_target() = BranchTarget();
                        term->false_target() = BranchTarget();
                        term->set_branch_target(std::move(target));
                        term->operands().clear();
                        if (options_.stats) options_.stats->branches_folded++;
                        changed = true;
                    }
                } else if (term->opcode() == Opcode::switch_) {
                    Value* sel = term->operand(0);
                    LatticeValue s_lat = get_lattice(sel);
                    if (s_lat.is_constant()) {
                        int64_t val = s_lat.as_i64();
                        BranchTarget chosen = term->default_target();
                        for (const auto& sc : term->switch_cases()) {
                            if (sc.value == val) {
                                chosen = sc.target;
                                break;
                            }
                        }
                        term->set_opcode(Opcode::br);
                        term->set_branch_target(std::move(chosen));
                        term->switch_cases().clear();
                        term->operands().clear();
                        if (options_.stats) options_.stats->branches_folded++;
                        changed = true;
                    }
                }
            }
        }

        // 3. Constant Value Propagation & Instruction Folding
        //
        // The uses are rewritten in ONE sweep at the end, from a map of every
        // value folded here and in step 4. Rewriting them per folded value
        // walked the whole function each time — folded values times
        // instructions, which on a bundled library's fourteen-thousand-block
        // top level was five seconds of this pass. A value folded here is
        // removed at once; nothing between here and the sweep reads the uses
        // of a removed instruction.
        DenseIdMap<Value, Value*> replacements(fn_.current_next_value_id());
        for (BasicBlock* bb : fn_.blocks()) {
            if (!bb || !executable_blocks_.value_or(bb, 0)) {
                continue;
            }
            Instruction* cur = bb->head();
            while (cur) {
                Instruction* next = cur->next();
                if (cur->produces_value() && !is_constant(cur->opcode())) {
                    LatticeValue lat = get_lattice(cur->result());
                    if (lat.is_constant()) {
                        Value* c_val = make_constant(fn_, lat, cur);
                        if (c_val) {
                            replacements[cur->result()] = c_val;
                            bb->remove_instruction(cur);
                            if (options_.stats) {
                                options_.stats->constants_propagated++;
                                options_.stats->instructions_folded++;
                            }
                            changed = true;
                        }
                    }
                }
                cur = next;
            }
        }

        // 4. Constant Block Parameter Replacement
        for (BasicBlock* bb : fn_.blocks()) {
            if (!bb || !executable_blocks_.value_or(bb, 0)) {
                continue;
            }
            if (bb == fn_.entry_block() || resume_targets_.find(bb) != resume_targets_.end()) {
                continue;
            }
            for (size_t i = 0; i < bb->param_count(); ++i) {
                Value* p = bb->param(i);
                if (!p) continue;
                LatticeValue lat = get_lattice(p);
                if (lat.is_constant()) {
                    // At the head of the parameter's own block, which
                    // dominates every use of it, after the landing pad a
                    // handler block has to open with.
                    Instruction* at = bb->head();
                    if (at && at->opcode() == Opcode::landing_pad) at = at->next();
                    Value* c_val = make_constant(fn_, lat, at);
                    if (c_val) {
                        replacements[p] = c_val;
                        if (options_.stats) options_.stats->constants_propagated++;
                        changed = true;
                    }
                }
            }
        }

        if (!replacements.empty()) {
            for (BasicBlock* bb : fn_.blocks()) {
                if (!bb) continue;
                for (Instruction* inst : *bb) {
                    if (!inst) continue;
                    for_each_use_slot(*inst, [&](Value*& slot) {
                        if (!slot) return;
                        if (Value* const* rep = replacements.find(slot)) {
                            slot = *rep;
                        }
                    });
                }
            }
        }

        if (changed) {
            fn_.rebuild_cfg_predecessors();
        }

        return changed;
    }
};

} // namespace

bool sccp_function(Function& fn) {
    SccpOptions opts;
    return sccp_function(fn, opts);
}

bool sccp_function(Function& fn, const SccpOptions& options) {
    if (fn.name().starts_with("__wrapper_")) return false;
    SccpEngine engine(fn, options);
    return engine.run();
}

bool sccp_module(Module& mod) {
    SccpOptions opts;
    return sccp_module(mod, opts);
}

bool sccp_module(Module& mod, const SccpOptions& options) {
    bool changed = false;
    for (Function* fn : mod.functions()) {
        if (fn && !fn->name().starts_with("__wrapper_")) {
            changed |= sccp_function(*fn, options);
        }
    }
    return changed;
}

} // namespace brass
