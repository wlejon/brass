#include <brass/mir/function.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/instruction.hpp>
#include <algorithm>
#include <cstdint>
#include <unordered_map>

namespace brass {

void Function::append_block(BasicBlock* bb) {
    if (!bb) return;
    bb->set_parent(this);
    blocks_.push_back(bb);
}

void Function::prepend_block(BasicBlock* bb) {
    if (!bb) return;
    bb->set_parent(this);
    blocks_.insert(blocks_.begin(), bb);
}

void Function::remove_block(BasicBlock* bb) {
    if (!bb) return;
    auto it = std::find(blocks_.begin(), blocks_.end(), bb);
    if (it != blocks_.end()) {
        blocks_.erase(it);
    }
    // A certificate says where a guard was eliminated; with that block gone it
    // says nothing, and the verifier refuses one that names no block.
    std::erase_if(guard_elim_certs_, [&](const GuardElimCert& c) { return c.block_id == bb->id(); });
}

void Function::remove_blocks(const std::unordered_set<BasicBlock*>& dead) {
    if (dead.empty()) return;
    std::erase_if(blocks_, [&](BasicBlock* bb) { return dead.count(bb) != 0; });
    if (!guard_elim_certs_.empty()) {
        std::unordered_set<uint32_t> dead_ids;
        dead_ids.reserve(dead.size());
        for (const BasicBlock* bb : dead) {
            if (bb) dead_ids.insert(bb->id());
        }
        std::erase_if(guard_elim_certs_, [&](const GuardElimCert& c) { return dead_ids.count(c.block_id) != 0; });
    }
}

void Function::retarget_guard_elim_witness(const Value* from, const Value* to) {
    if (!from || guard_elim_certs_.empty()) return;
    const Instruction* def = to && to->is_instruction() ? to->defining_instruction() : nullptr;
    const bool constant = def && (def->opcode() == Opcode::iconst_i32 || def->opcode() == Opcode::iconst_i64 ||
                                  def->opcode() == Opcode::fconst_f64);
    for (GuardElimCert& c : guard_elim_certs_) {
        if (c.witness_inst_or_val_id != from->id()) continue;
        if (to && !constant) {
            c.witness_inst_or_val_id = to->id();
            continue;
        }
        c.witness_inst_or_val_id = 0;
    }
    std::erase_if(guard_elim_certs_, [](const GuardElimCert& c) {
        return c.witness_inst_or_val_id == 0 &&
               (c.reason == GuardElimCert::Reason::DominatedSameCond ||
                c.reason == GuardElimCert::Reason::NonNegativeMask);
    });
}

void Function::reconcile_guard_elim_certs() {
    if (guard_elim_certs_.empty()) return;
    std::unordered_map<uint32_t, const Value*> live_vals;
    for (const BasicBlock* bb : blocks_) {
        if (!bb) continue;
        for (size_t i = 0; i < bb->param_count(); ++i) {
            if (bb->param(i)) live_vals[bb->param(i)->id()] = bb->param(i);
        }
        for (const Instruction* inst : *bb) {
            if (inst && inst->result()) live_vals[inst->result()->id()] = inst->result();
        }
    }
    bool has_dom_cert = false;
    std::erase_if(guard_elim_certs_, [&](GuardElimCert& c) {
        const BasicBlock* bb = get_block_by_id(c.block_id);
        if (!bb) return true;
        if (c.witness_inst_or_val_id != 0 && live_vals.find(c.witness_inst_or_val_id) == live_vals.end()) {
            c.witness_inst_or_val_id = 0;
            if (c.reason == GuardElimCert::Reason::DominatedSameCond ||
                c.reason == GuardElimCert::Reason::NonNegativeMask) {
                return true;
            }
        }
        if (c.reason == GuardElimCert::Reason::DominatedSameCond) has_dom_cert = true;
        return false;
    });
    if (!has_dom_cert || blocks_.empty()) return;

    rebuild_cfg_predecessors();
    DominatorTree dom(*this);
    auto const_zero = [](const Value* v) -> bool {
        if (!v || !v->is_instruction()) return false;
        const Instruction* d = v->defining_instruction();
        return d && (d->opcode() == Opcode::iconst_i32 || d->opcode() == Opcode::iconst_i64) && d->imm_i64() == 0;
    };
    auto guard_est = [](auto& self, const Value* cond, const Value* target, int depth) -> bool {
        if (!cond || !target || depth > 8) return false;
        if (cond == target) return true;
        const Instruction* def = cond->is_instruction() ? cond->defining_instruction() : nullptr;
        if (def && def->opcode() == Opcode::and_ && def->operand_count() == 2) {
            return self(self, def->operand(0), target, depth + 1) ||
                   self(self, def->operand(1), target, depth + 1);
        }
        return false;
    };
    auto false_edge_est = [](auto& self, const Value* cond, const Value* target, int depth) -> bool {
        if (!cond || !target || depth > 8) return false;
        if (cond == target) return true;
        const Instruction* def = cond->is_instruction() ? cond->defining_instruction() : nullptr;
        if (def && def->opcode() == Opcode::or_ && def->operand_count() == 2) {
            return self(self, def->operand(0), target, depth + 1) ||
                   self(self, def->operand(1), target, depth + 1);
        }
        return false;
    };
    std::erase_if(guard_elim_certs_, [&](const GuardElimCert& c) {
        if (c.reason != GuardElimCert::Reason::DominatedSameCond) return false;
        const BasicBlock* bb = get_block_by_id(c.block_id);
        auto it = live_vals.find(c.witness_inst_or_val_id);
        if (!bb || it == live_vals.end()) return true;
        const Value* w_val = it->second;
        const bool always_leaves = const_zero(w_val);
        auto edge_dom = [&](const BasicBlock* from, const BasicBlock* target) -> bool {
            if (!from || !target || target == from || !dom.dominates(target, bb)) return false;
            for (const BasicBlock* pred : target->predecessors()) {
                if (pred != from && !dom.dominates(target, pred)) return false;
            }
            return true;
        };
        for (const BasicBlock* dbb : blocks_) {
            if (!dbb || !dom.dominates(dbb, bb)) continue;
            for (const Instruction* inst : *dbb) {
                if (!inst) continue;
                if (inst->opcode() == Opcode::guard &&
                    (guard_est(guard_est, inst->operand(0), w_val, 0) ||
                     (always_leaves && const_zero(inst->operand(0))))) {
                    return false;
                }
                if (inst->opcode() == Opcode::br_if && dbb != bb && !always_leaves &&
                    inst->true_target().block != inst->false_target().block) {
                    if ((edge_dom(dbb, inst->true_target().block) &&
                         guard_est(guard_est, inst->operand(0), w_val, 0)) ||
                        (edge_dom(dbb, inst->false_target().block) &&
                         false_edge_est(false_edge_est, inst->operand(0), w_val, 0))) {
                        return false;
                    }
                }
            }
        }
        return true;
    });
}

namespace {
// A body arena's first chunk when the body's size is not known yet, and the
// largest chunk it grows to.
constexpr size_t kBodyArenaFirstChunk = 2 * 1024;
constexpr size_t kBodyArenaMaxChunk = Arena::DefaultChunkSize;
} // namespace

void Function::own_body_arena() {
    provided_body_.store(true, std::memory_order_release);
    // Built again, the body is the same size: one chunk holds it.
    const size_t first = body_bytes_ ? body_bytes_ + 64 : kBodyArenaFirstChunk;
    body_arena_ = std::make_unique<Arena>(first, std::max(first, kBodyArenaMaxChunk));
    body_first_value_id_ = next_value_id_;
    body_first_block_id_ = next_block_id_;
}

Arena& Function::work_arena() {
    // Most functions need a few kilobytes; the largest grow to the module
    // arena's chunk size and past it.
    if (!work_arena_) work_arena_ = std::make_unique<Arena>(4 * 1024, 4 * Arena::DefaultChunkSize);
    return *work_arena_;
}

StringPool& Function::work_strings() {
    if (!work_strings_) work_strings_ = std::make_unique<StringPool>(4 * 1024);
    return *work_strings_;
}

size_t Function::release_body() {
    if (!body_releasable()) return 0;
    body_state_.store(kBodyLazy, std::memory_order_release);
    std::vector<BasicBlock*>().swap(blocks_);
    std::vector<std::pair<uint32_t, BasicBlock*>>().swap(resume_points_);
    std::unordered_map<uint32_t, uint32_t>().swap(resume_index_);
    next_value_id_ = body_first_value_id_;
    next_block_id_ = body_first_block_id_;
    next_guard_id_ = 0;
    guard_id_known_ = false;
    const size_t bytes = body_arena_->bytes_capacity();
    body_bytes_ = body_arena_->bytes_allocated();
    body_arena_.reset();
    return bytes;
}

size_t Function::discard_body_and_work() {
    if (body_pinned() || !has_body()) return 0;
    body_state_.store(kBodyLazy, std::memory_order_release);
    std::vector<BasicBlock*>().swap(blocks_);
    std::vector<std::pair<uint32_t, BasicBlock*>>().swap(resume_points_);
    std::unordered_map<uint32_t, uint32_t>().swap(resume_index_);
    std::vector<std::pair<uint32_t, uint32_t>>().swap(source_values_);
    std::vector<GuardElimCert>().swap(guard_elim_certs_);
    next_guard_id_ = 0;
    guard_id_known_ = false;
    size_t bytes = 0;
    if (body_arena_) {
        bytes += body_arena_->bytes_capacity();
        body_arena_.reset();
    }
    if (work_arena_) {
        bytes += work_arena_->bytes_capacity();
        work_arena_.reset();
    }
    return bytes;
}

BasicBlock* Function::get_block_by_name(std::string_view name) const noexcept {
    for (BasicBlock* bb : blocks_) {
        if (bb && bb->name() == name) {
            return bb;
        }
    }
    return nullptr;
}

BasicBlock* Function::get_block_by_id(uint32_t id) const noexcept {
    for (BasicBlock* bb : blocks_) {
        if (bb && bb->id() == id) {
            return bb;
        }
    }
    return nullptr;
}

// Past a handful of entries the resume table is looked up through an index
// (id -> position): a body with a speculation guard per site adds thousands,
// and a scan per add or lookup made building and verifying one quadratic.
namespace {
constexpr size_t kResumeIndexFrom = 16;
}

size_t Function::resume_point_position(uint32_t resume_id) const noexcept {
    if (resume_points_.size() < kResumeIndexFrom) {
        for (size_t i = 0; i < resume_points_.size(); ++i) {
            if (resume_points_[i].first == resume_id) return i;
        }
        return SIZE_MAX;
    }
    if (resume_index_.size() != resume_points_.size()) {
        resume_index_.clear();
        resume_index_.reserve(resume_points_.size() * 2);
        for (size_t i = 0; i < resume_points_.size(); ++i) {
            resume_index_.emplace(resume_points_[i].first, static_cast<uint32_t>(i));
        }
    }
    auto it = resume_index_.find(resume_id);
    return it == resume_index_.end() ? SIZE_MAX : it->second;
}

void Function::add_resume_point(uint32_t resume_id, BasicBlock* target) {
    const size_t at = resume_point_position(resume_id);
    if (at != SIZE_MAX) {
        resume_points_[at].second = target;
        return;
    }
    resume_points_.push_back({resume_id, target});
    if (!resume_index_.empty()) {
        resume_index_.emplace(resume_id, static_cast<uint32_t>(resume_points_.size() - 1));
    }
}

void Function::remove_resume_point(uint32_t resume_id) {
    std::erase_if(resume_points_, [&](const auto& entry) { return entry.first == resume_id; });
    resume_index_.clear();
}

BasicBlock* Function::get_resume_target(uint32_t resume_id) const noexcept {
    const size_t at = resume_point_position(resume_id);
    return at == SIZE_MAX ? nullptr : resume_points_[at].second;
}

const Instruction* Function::find_guard(uint32_t resume_id) const noexcept {
    for (const auto* bb : blocks_) {
        if (!bb) continue;
        for (const auto* inst : *bb) {
            if (inst && inst->opcode() == Opcode::guard && inst->resume_id() == resume_id) return inst;
        }
    }
    return nullptr;
}

std::unordered_map<uint32_t, const Instruction*> Function::guards_by_resume_id() const {
    std::unordered_map<uint32_t, const Instruction*> out;
    for (const auto* bb : blocks_) {
        if (!bb) continue;
        for (const auto* inst : *bb) {
            if (inst && inst->opcode() == Opcode::guard) out.emplace(inst->resume_id(), inst);
        }
    }
    return out;
}

uint32_t Function::next_guard_resume_id() const noexcept {
    bool any = false;
    uint32_t max_id = 0;
    for (const auto* bb : blocks_) {
        if (!bb) continue;
        for (const auto* inst : *bb) {
            if (inst && inst->opcode() == Opcode::guard) {
                any = true;
                if (inst->resume_id() > max_id) max_id = inst->resume_id();
            }
        }
    }
    return any ? max_id + 1 : 0;
}

uint32_t Function::take_guard_resume_id() noexcept {
    if (!guard_id_known_) {
        next_guard_id_ = next_guard_resume_id();
        guard_id_known_ = true;
    }
    return next_guard_id_++;
}

const Function* Function::guard_exit_stub(const Instruction& guard) const noexcept {
    if (!parent_ || guard.symbol().empty()) return nullptr;
    return parent_->get_function(guard.symbol());
}

bool Function::guard_exit_stub_matches(const Instruction& guard, const Function& stub, std::string& why) const {
    const auto& state = guard.state_map();
    const auto& params = stub.param_types();
    if (stub.is_resume_twin()) {
        const std::string twin = "resume twin '" + std::string(stub.name()) + "'";
        if (params.size() != 2 || params[0] != Type::i32() || params[1] != Type::ptr()) {
            why = twin + " must take (i32 resume id, ptr state)";
            return false;
        }
        if (stub.return_type() != return_type_) {
            why = twin + " returns " + std::string(stub.return_type().name()) + " but '" + std::string(name_) +
                  "' returns " + std::string(return_type_.name()) + " (the twin's result is the function's)";
            return false;
        }
        for (const Value* v : state) {
            if (v && v->type().is_vector()) {
                why = twin + " cannot take a vector state value (a state value is one 8-byte word)";
                return false;
            }
        }
        if (stub.twin_states().empty()) return true;
        const std::vector<Type>* want = stub.twin_state_types(guard.resume_id());
        if (!want) {
            why = twin + " has no resume point " + std::to_string(guard.resume_id());
            return false;
        }
        if (want->size() != state.size()) {
            why = twin + " reads " + std::to_string(want->size()) + " state values at resume point " +
                  std::to_string(guard.resume_id()) + " but the guard has " + std::to_string(state.size());
            return false;
        }
        for (size_t i = 0; i < state.size(); ++i) {
            if (!state[i] || state[i]->type() != (*want)[i]) {
                why = twin + " reads state value " + std::to_string(i) + " of resume point " +
                      std::to_string(guard.resume_id()) + " as " + std::string((*want)[i].name()) +
                      " but the guard passes " + (state[i] ? std::string(state[i]->type().name()) : "nothing");
                return false;
            }
        }
        return true;
    }
    const std::string who = "exit stub '" + std::string(stub.name()) + "'";
    if (params.size() != state.size()) {
        why = who + " takes " + std::to_string(params.size()) + " parameters but the guard has " +
              std::to_string(state.size()) + " state values (it is called as stub(state values...))";
        return false;
    }
    for (size_t i = 0; i < state.size(); ++i) {
        if (state[i] && state[i]->type() != params[i]) {
            why = who + " parameter " + std::to_string(i) + " is " + std::string(params[i].name()) +
                  " but state value " + std::to_string(i) + " is " + std::string(state[i]->type().name());
            return false;
        }
    }
    if (stub.return_type() != return_type_) {
        why = who + " returns " + std::string(stub.return_type().name()) + " but '" + std::string(name_) +
              "' returns " + std::string(return_type_.name()) + " (the stub's result is the function's)";
        return false;
    }
    return true;
}

void Function::rebuild_cfg_predecessors() {
    for (BasicBlock* bb : blocks_) {
        if (bb) {
            bb->clear_predecessors();
        }
    }

    // Each block adds itself to its successors' lists in block order, so a
    // block already listed as a predecessor is the last one listed (a br_if
    // with both edges to one block): no scan of the list, which a block with
    // thousands of predecessors made quadratic.
    for (BasicBlock* bb : blocks_) {
        if (!bb) continue;
        for (BasicBlock* succ : bb->successors()) {
            if (!succ) continue;
            std::vector<BasicBlock*>& preds = succ->predecessors();
            if (preds.empty() || preds.back() != bb) preds.push_back(bb);
        }
    }
}

void Function::sort_blocks_rpo() {
    if (blocks_.size() <= 1) return;
    BasicBlock* entry = entry_block();
    if (!entry) return;

    std::unordered_map<const BasicBlock*, size_t> block_idx;
    block_idx.reserve(blocks_.size());
    for (size_t i = 0; i < blocks_.size(); ++i) {
        if (blocks_[i]) block_idx[blocks_[i]] = i;
    }

    std::vector<bool> visited(blocks_.size(), false);
    std::vector<BasicBlock*> entry_po;
    entry_po.reserve(blocks_.size());

    // An explicit stack, not recursion: a chain of many thousands of blocks
    // overflowed the native stack.
    struct Frame {
        BasicBlock* bb;
        std::vector<BasicBlock*> succs;
        size_t next;
    };
    std::vector<Frame> stack;
    auto dfs = [&](BasicBlock* root, std::vector<BasicBlock*>& po) {
        auto enter = [&](BasicBlock* bb) {
            auto it = block_idx.find(bb);
            if (it == block_idx.end() || visited[it->second]) return;
            visited[it->second] = true;
            stack.push_back({bb, bb->successors(), 0});
        };
        enter(root);
        while (!stack.empty()) {
            Frame& f = stack.back();
            if (f.next == f.succs.size()) {
                po.push_back(f.bb);
                stack.pop_back();
                continue;
            }
            BasicBlock* succ = f.succs[f.next++];
            if (succ) enter(succ);
        }
    };

    dfs(entry, entry_po);
    std::reverse(entry_po.begin(), entry_po.end());

    std::vector<BasicBlock*> other_po;
    for (const auto& rp : resume_points_) {
        if (rp.second) dfs(rp.second, other_po);
    }

    for (BasicBlock* bb : blocks_) {
        if (bb) dfs(bb, other_po);
    }

    std::reverse(other_po.begin(), other_po.end());

    entry_po.insert(entry_po.end(), other_po.begin(), other_po.end());
    blocks_ = std::move(entry_po);
}

} // namespace brass

