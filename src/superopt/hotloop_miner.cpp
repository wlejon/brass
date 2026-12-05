#include <brass/superopt/hotloop_env.hpp>
#include <brass/mir/block.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/dominators.hpp>
#include <brass/mir/instruction.hpp>
#include <brass/mir/loop_analysis.hpp>
#include <brass/mir/loop_opt.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/mir/uses.hpp>
#include <brass/mir/verifier.hpp>
#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

namespace brass::superopt {

namespace {

float norm_log(double v, double scale = 6.0) noexcept {
    if (v <= 0.0) return 0.0f;
    return static_cast<float>(std::min(1.0, std::log1p(v) / scale));
}

uint64_t fnv1a_mix(uint64_t h, uint64_t v) noexcept {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

} // namespace

std::array<float, kHotloopFeatureDim> extract_hotloop_features(const Function& fn) {
    std::array<float, kHotloopFeatureDim> f{};

    uint32_t total_insts = 0;
    uint32_t total_blocks = static_cast<uint32_t>(fn.block_count());
    uint32_t loop_count = 0;
    uint32_t max_loop_depth = 0;
    uint32_t loop_body_insts = 0;
    uint32_t header_params = 0;

    uint32_t c_add_sub = 0, c_mul = 0, c_div_mod = 0, c_udiv_umod = 0;
    uint32_t c_const_div = 0, c_pow2_shl = 0;
    uint32_t c_bitwise = 0, c_shift = 0, c_cmp = 0, c_select = 0;
    uint32_t c_br_if = 0, c_switch = 0;
    uint32_t c_load = 0, c_store = 0, c_load_i8 = 0, c_load_i32 = 0, c_load_i64 = 0, c_load_f32 = 0;
    uint32_t c_load_indexed = 0, c_store_indexed = 0;
    uint32_t c_fp_add_sub = 0, c_fp_mul = 0, c_fma = 0, c_fp_div = 0;
    uint32_t c_vec_arith = 0, c_vec_mem = 0, c_vec_256 = 0;
    uint32_t c_conv = 0, c_const = 0, c_call = 0, c_guard = 0;
    uint32_t c_and_or_xor = 0, c_maj_cand = 0, c_high_bit_mask = 0;
    uint32_t max_block_insts = 0;
    uint32_t max_crit_depth = 0;
    uint32_t live_reg_pressure = 0;
    uint32_t reduction_chains = 0;
    uint32_t ptr_params = 0;

    std::unordered_set<const BasicBlock*> loop_blocks;
    if (fn.entry_block() && fn.block_count() > 0) {
        DominatorTree dom(const_cast<Function&>(fn));
        LoopAnalysis la(const_cast<Function&>(fn), dom);
        auto all_loops = la.post_order_loops();
        loop_count = static_cast<uint32_t>(all_loops.size());
        for (const LoopInfo* lp : all_loops) {
            max_loop_depth = std::max(max_loop_depth, static_cast<uint32_t>(lp->depth()));
            if (lp->header()) {
                header_params += static_cast<uint32_t>(lp->header()->param_count());
            }
            for (const BasicBlock* bb : lp->blocks()) {
                loop_blocks.insert(bb);
            }
        }
    }

    for (size_t i = 0; i < fn.param_count(); ++i) {
        if (fn.param_type(i).is_pointer_or_gcref()) ++ptr_params;
    }

    std::unordered_map<const Value*, uint32_t> depth_map;
    for (const BasicBlock* bb : fn.blocks()) {
        const bool in_loop = loop_blocks.count(bb) > 0;
        uint32_t b_insts = static_cast<uint32_t>(bb->instruction_count());
        max_block_insts = std::max(max_block_insts, b_insts);
        total_insts += b_insts;
        if (in_loop) loop_body_insts += b_insts;

        for (size_t pi = 0; pi < bb->param_count(); ++pi) {
            depth_map[bb->param(pi)] = 0;
        }

        uint32_t block_live_est = static_cast<uint32_t>(bb->param_count());
        for (const Instruction* inst : *bb) {
            const Opcode op = inst->opcode();
            const Type ty = inst->type();

            uint32_t d = 0;
            for (size_t oi = 0; oi < inst->operand_count(); ++oi) {
                if (auto it = depth_map.find(inst->operand(oi)); it != depth_map.end()) {
                    d = std::max(d, it->second + 1);
                }
            }
            if (inst->result()) {
                depth_map[inst->result()] = d;
                max_crit_depth = std::max(max_crit_depth, d);
                ++block_live_est;
            }

            if (ty.is_vector() && ty.size_in_bytes() >= 32) {
                ++c_vec_256;
            }

            if (brass::is_vector_op(op)) {
                if (op == Opcode::vload || op == Opcode::vstore) ++c_vec_mem;
                else ++c_vec_arith;
            }

            switch (op) {
                case Opcode::iconst_i32:
                case Opcode::iconst_i64:
                    ++c_const;
                    if (inst->imm_i64() == 0x80 || inst->imm_i64() == 128) {
                        ++c_high_bit_mask;
                    }
                    break;
                case Opcode::fconst_f64:
                    ++c_const;
                    break;
                case Opcode::add:
                case Opcode::sub:
                    if (ty.is_float()) ++c_fp_add_sub;
                    else ++c_add_sub;
                    if (in_loop && inst->operand_count() == 2) {
                        if ((inst->operand(0) && inst->operand(0)->is_block_param()) ||
                            (inst->operand(1) && inst->operand(1)->is_block_param())) {
                            ++reduction_chains;
                        }
                    }
                    break;
                case Opcode::mul:
                    if (ty.is_float()) ++c_fp_mul;
                    else ++c_mul;
                    break;
                case Opcode::fma_f32:
                case Opcode::fma_f64:
                case Opcode::vfma:
                    ++c_fma;
                    break;
                case Opcode::sdiv:
                case Opcode::smod:
                    if (ty.is_float()) ++c_fp_div;
                    else ++c_div_mod;
                    break;
                case Opcode::udiv:
                case Opcode::umod:
                    ++c_div_mod;
                    ++c_udiv_umod;
                    if (inst->operand_count() == 2 && inst->operand(1)) {
                        if (const Instruction* rhs = inst->operand(1)->defining_instruction()) {
                            if (rhs->opcode() == Opcode::iconst_i32 || rhs->opcode() == Opcode::iconst_i64) {
                                ++c_const_div;
                            } else if (rhs->opcode() == Opcode::shl) {
                                ++c_pow2_shl;
                            }
                        }
                    }
                    break;
                case Opcode::and_:
                case Opcode::or_:
                case Opcode::xor_:
                    ++c_bitwise;
                    ++c_and_or_xor;
                    if ((op == Opcode::xor_ || op == Opcode::or_) && inst->operand_count() == 2) {
                        const Instruction* lhs = inst->operand(0) ? inst->operand(0)->defining_instruction() : nullptr;
                        const Instruction* rhs = inst->operand(1) ? inst->operand(1)->defining_instruction() : nullptr;
                        if ((lhs && lhs->opcode() == Opcode::and_) || (rhs && rhs->opcode() == Opcode::and_)) {
                            ++c_maj_cand;
                        }
                    }
                    break;
                case Opcode::not_:
                case Opcode::clz:
                case Opcode::ctz:
                case Opcode::popcnt:
                    ++c_bitwise;
                    break;
                case Opcode::shl:
                case Opcode::lshr:
                case Opcode::ashr:
                    ++c_shift;
                    break;
                case Opcode::eq:
                case Opcode::ne:
                case Opcode::slt:
                case Opcode::ult:
                case Opcode::sle:
                case Opcode::ule:
                case Opcode::sgt:
                case Opcode::ugt:
                case Opcode::sge:
                case Opcode::uge:
                    ++c_cmp;
                    break;
                case Opcode::select:
                    ++c_select;
                    break;
                case Opcode::br_if:
                    ++c_br_if;
                    break;
                case Opcode::switch_:
                    ++c_switch;
                    break;
                case Opcode::load:
                case Opcode::load_indexed:
                    ++c_load;
                    if (op == Opcode::load_indexed) ++c_load_indexed;
                    if (ty == Type::i8()) ++c_load_i8;
                    else if (ty == Type::i32()) ++c_load_i32;
                    else if (ty == Type::i64() || ty.is_pointer_or_gcref()) ++c_load_i64;
                    else if (ty == Type::f32()) ++c_load_f32;
                    break;
                case Opcode::store:
                case Opcode::store_indexed:
                    ++c_store;
                    if (op == Opcode::store_indexed) ++c_store_indexed;
                    break;
                case Opcode::sext_i64:
                case Opcode::zext_i64:
                case Opcode::trunc_i32:
                case Opcode::trunc_i8:
                    ++c_conv;
                    break;
                case Opcode::call:
                case Opcode::call_indirect:
                case Opcode::patchable_call:
                    ++c_call;
                    break;
                case Opcode::guard:
                    ++c_guard;
                    break;
                default:
                    break;
            }
        }
        live_reg_pressure = std::max(live_reg_pressure, block_live_est);
    }

    const float inv_insts = (total_insts > 0) ? (1.0f / static_cast<float>(total_insts)) : 0.0f;

    f[0] = norm_log(total_insts, 6.5);
    f[1] = norm_log(total_blocks, 4.0);
    f[2] = norm_log(loop_count, 2.5);
    f[3] = norm_log(max_loop_depth, 2.0);
    f[4] = norm_log(loop_body_insts, 6.0);
    f[5] = norm_log(header_params, 3.0);
    f[6] = norm_log(max_block_insts, 5.5);
    f[7] = (total_insts > 0) ? static_cast<float>(loop_body_insts) * inv_insts : 0.0f;

    f[8]  = static_cast<float>(c_add_sub) * inv_insts;
    f[9]  = static_cast<float>(c_mul) * inv_insts;
    f[10] = static_cast<float>(c_div_mod) * inv_insts;
    f[11] = static_cast<float>(c_udiv_umod) * inv_insts;
    f[12] = static_cast<float>(c_bitwise) * inv_insts;
    f[13] = static_cast<float>(c_shift) * inv_insts;
    f[14] = static_cast<float>(c_cmp) * inv_insts;
    f[15] = static_cast<float>(c_select) * inv_insts;
    f[16] = static_cast<float>(c_br_if) * inv_insts;
    f[17] = static_cast<float>(c_conv) * inv_insts;
    f[18] = static_cast<float>(c_const) * inv_insts;
    f[19] = static_cast<float>(c_and_or_xor) * inv_insts;

    f[20] = static_cast<float>(c_load) * inv_insts;
    f[21] = static_cast<float>(c_store) * inv_insts;
    f[22] = static_cast<float>(c_load_i8) * inv_insts;
    f[23] = static_cast<float>(c_load_i32) * inv_insts;
    f[24] = static_cast<float>(c_load_i64) * inv_insts;
    f[25] = static_cast<float>(c_load_f32) * inv_insts;
    f[26] = static_cast<float>(c_load_indexed) * inv_insts;
    f[27] = static_cast<float>(c_store_indexed) * inv_insts;
    f[28] = norm_log(ptr_params, 2.0);
    f[29] = norm_log(static_cast<double>(fn.param_count()), 2.5);

    f[30] = static_cast<float>(c_fp_add_sub) * inv_insts;
    f[31] = static_cast<float>(c_fp_mul) * inv_insts;
    f[32] = static_cast<float>(c_fma) * inv_insts;
    f[33] = static_cast<float>(c_fp_div) * inv_insts;
    f[34] = static_cast<float>(c_vec_arith) * inv_insts;
    f[35] = static_cast<float>(c_vec_mem) * inv_insts;
    f[36] = (c_vec_256 > 0) ? 1.0f : 0.0f;
    f[37] = (c_vec_arith + c_vec_mem > 0) ? 1.0f : 0.0f;
    f[38] = (c_fp_mul > 0 && c_fp_add_sub > 0 && c_fma == 0) ? 1.0f : 0.0f;
    f[39] = (fn.return_type().is_float()) ? 1.0f : 0.0f;

    f[40] = (c_const_div > 0) ? 1.0f : 0.0f;
    f[41] = (c_pow2_shl > 0) ? 1.0f : 0.0f;
    f[42] = norm_log(c_maj_cand, 3.0);
    f[43] = (c_load_i8 > 0 && c_high_bit_mask > 0 && loop_count == 1) ? 1.0f : 0.0f;
    f[44] = (c_br_if >= 2 && loop_count >= 1) ? 1.0f : 0.0f;
    f[45] = (c_switch > 0) ? 1.0f : 0.0f;
    f[46] = (c_call > 0) ? 1.0f : 0.0f;
    f[47] = (c_guard > 0) ? 1.0f : 0.0f;
    f[48] = norm_log(max_crit_depth, 4.5);
    f[49] = norm_log(live_reg_pressure, 4.5);
    f[50] = norm_log(reduction_chains, 3.0);
    f[51] = (loop_count == 2) ? 1.0f : 0.0f;

    f[52] = norm_log(c_add_sub, 4.5);
    f[53] = norm_log(c_mul, 4.0);
    f[54] = norm_log(c_div_mod, 3.0);
    f[55] = norm_log(c_bitwise, 4.5);
    f[56] = norm_log(c_load, 4.0);
    f[57] = norm_log(c_store, 4.0);
    f[58] = norm_log(c_select, 3.5);
    f[59] = norm_log(c_br_if, 3.0);
    f[60] = norm_log(c_vec_arith + c_vec_mem, 4.0);
    f[61] = (c_load > 0 && c_store == 0) ? 1.0f : 0.0f;
    f[62] = (loop_count == 1 && header_params >= 2 && header_params <= 4) ? 1.0f : 0.0f;
    f[63] = (max_crit_depth > 0 && total_insts > 0)
                ? std::min(1.0f, static_cast<float>(max_crit_depth) / static_cast<float>(total_insts))
                : 0.0f;
    return f;
}

uint64_t canonical_mir_hash(const Function& fn) {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_mix(h, static_cast<uint64_t>(fn.return_type().kind()));
    h = fnv1a_mix(h, fn.param_count());
    for (size_t i = 0; i < fn.param_count(); ++i) {
        h = fnv1a_mix(h, static_cast<uint64_t>(fn.param_type(i).kind()));
    }
    h = fnv1a_mix(h, fn.block_count());
    for (const BasicBlock* bb : fn.blocks()) {
        h = fnv1a_mix(h, bb->param_count());
        h = fnv1a_mix(h, bb->instruction_count());
        for (const Instruction* inst : *bb) {
            const Opcode op = inst->opcode();
            h = fnv1a_mix(h, static_cast<uint64_t>(op));
            h = fnv1a_mix(h, static_cast<uint64_t>(inst->type().kind()));
            h = fnv1a_mix(h, inst->operand_count());
            if (op == Opcode::iconst_i32 || op == Opcode::iconst_i64 || op == Opcode::fconst_f64) {
                h = fnv1a_mix(h, static_cast<uint64_t>(inst->imm_i64()));
            }
            if (op == Opcode::load || op == Opcode::store || op == Opcode::load_indexed ||
                op == Opcode::store_indexed || op == Opcode::vload || op == Opcode::vstore) {
                h = fnv1a_mix(h, static_cast<uint64_t>(inst->offset()));
            }
        }
    }
    return h;
}

HotloopAbiKind infer_hotloop_abi(const Function& fn) {
    const Type ret = fn.return_type();
    const size_t np = fn.param_count();
    if (np == 2 && fn.param_type(0).is_pointer_or_gcref() && fn.param_type(1) == Type::i64()) {
        if (ret == Type::i64()) return HotloopAbiKind::PtrI64LenToI64;
        if (ret == Type::i32()) return HotloopAbiKind::PtrI32LenToI32;
        if (ret == Type::f32()) return HotloopAbiKind::PtrF32LenToF32;
    }
    if (np == 2 && fn.param_type(0) == Type::i32() && fn.param_type(1) == Type::i32() && ret == Type::i32()) {
        return HotloopAbiKind::I32I32ToI32;
    }
    if (np == 3 && fn.param_type(0).is_pointer_or_gcref() &&
        fn.param_type(1).is_pointer_or_gcref() && fn.param_type(2) == Type::i64() && ret == Type::i32()) {
        return HotloopAbiKind::PtrI32PtrI32LenToI32;
    }
    if (np == 3 && fn.param_type(0).is_pointer_or_gcref() &&
        fn.param_type(1) == Type::i64() && fn.param_type(2) == Type::i32() && ret == Type::i32()) {
        return HotloopAbiKind::PtrI32LenI32ToI32;
    }
    return HotloopAbiKind::GenericInterpreter;
}

namespace {

bool is_disallowed_loop_op(Opcode op) noexcept {
    return op == Opcode::call || op == Opcode::call_indirect ||
           op == Opcode::patchable_call || op == Opcode::invoke ||
           op == Opcode::throw_ || op == Opcode::pinned_tls_read ||
           op == Opcode::pinned_tls_write || op == Opcode::guard ||
           op == Opcode::alloca_ || op == Opcode::safepoint;
}

bool try_outline_inner_loop(const Function& fn, const LoopInfo& lp, std::string_view origin,
                            uint32_t loop_idx, std::vector<HotloopSpec>& out) {
    if (!lp.sub_loops().empty() || !lp.header() || lp.blocks().empty() || lp.blocks().size() > 6) return false;
    BasicBlock* hdr = lp.header();
    if (hdr->param_count() == 0) return false;

    std::unordered_set<const BasicBlock*> lp_set(lp.blocks().begin(), lp.blocks().end());
    size_t lp_insts = 0;
    std::vector<const Value*> live_ins;
    std::unordered_set<const Value*> live_seen;

    for (const BasicBlock* bb : lp.blocks()) {
        lp_insts += bb->instruction_count();
        if (lp_insts > 80) return false;
        for (const Instruction* inst : *bb) {
            if (is_disallowed_loop_op(inst->opcode())) return false;
            if (inst->type().kind() == TypeKind::Tagged || inst->type().kind() == TypeKind::GCRef) return false;
            for_each_use(*inst, [&](Value* v) {
                if (!v) return;
                const BasicBlock* def_bb = v->is_block_param()
                    ? v->defining_block()
                    : (v->defining_instruction() ? v->defining_instruction()->parent() : nullptr);
                if (def_bb && lp_set.count(def_bb) == 0 && live_seen.insert(v).second) {
                    live_ins.push_back(v);
                }
            });
        }
    }

    // Choose last integer/float header parameter as return value
    size_t ret_param_idx = hdr->param_count();
    for (size_t k = hdr->param_count(); k-- > 0;) {
        Type t = hdr->param(k)->type();
        if (t.is_integer() || t.is_float()) {
            ret_param_idx = k;
            break;
        }
    }
    if (ret_param_idx >= hdr->param_count()) return false;

    std::vector<Type> param_types;
    for (size_t k = 0; k < hdr->param_count(); ++k) param_types.push_back(hdr->param(k)->type());
    for (const Value* lv : live_ins) {
        if (lv->type().kind() == TypeKind::Tagged || lv->type().kind() == TypeKind::GCRef) return false;
        param_types.push_back(lv->type());
    }

    std::string out_name = std::string(fn.name()) + "_loop" + std::to_string(loop_idx);
    auto isolated = std::make_unique<Module>(std::string("outlined_") + out_name);
    Function* nf = isolated->create_function(out_name, hdr->param(ret_param_idx)->type(), param_types);
    Builder b(*isolated);
    b.set_function(nf);

    BasicBlock* entry = b.append_block("entry");
    BasicBlock* exit_bb = b.append_block("exit");
    std::vector<Value*> entry_params;
    entry_params.reserve(param_types.size());
    for (Type pt : param_types) entry_params.push_back(b.add_block_param(entry, pt));

    std::unordered_map<const Value*, Value*> vmap;
    std::unordered_map<const BasicBlock*, BasicBlock*> bmap;
    for (size_t k = 0; k < live_ins.size(); ++k) {
        vmap[live_ins[k]] = entry_params[hdr->param_count() + k];
    }
    for (const BasicBlock* bb : lp.blocks()) {
        BasicBlock* nbb = b.append_block(bb->name());
        bmap[bb] = nbb;
        for (size_t k = 0; k < bb->param_count(); ++k) {
            vmap[bb->param(k)] = b.add_block_param(nbb, bb->param(k)->type());
        }
    }

    b.position_at_end(entry);
    std::vector<Value*> init_args(entry_params.begin(), entry_params.begin() + static_cast<ptrdiff_t>(hdr->param_count()));
    b.build_br(bmap[hdr], init_args);

    for (const BasicBlock* bb : lp.blocks()) {
        BasicBlock* nbb = bmap[bb];
        b.position_at_end(nbb);
        for (const Instruction* inst : *bb) {
            auto map_v = [&](Value* v) -> Value* {
                auto it = vmap.find(v);
                return (it != vmap.end()) ? it->second : v;
            };
            if (inst->opcode() == Opcode::br) {
                BasicBlock* tgt = inst->branch_target().block;
                if (lp_set.count(tgt)) {
                    std::vector<Value*> args;
                    for (Value* a : inst->branch_target().args) args.push_back(map_v(a));
                    b.build_br(bmap[tgt], args);
                } else {
                    b.build_br(exit_bb, {});
                }
            } else if (inst->opcode() == Opcode::br_if) {
                auto map_tgt = [&](const BranchTarget& bt, BasicBlock*& out_b, std::vector<Value*>& out_a) {
                    if (lp_set.count(bt.block)) {
                        out_b = bmap[bt.block];
                        for (Value* a : bt.args) out_a.push_back(map_v(a));
                    } else {
                        out_b = exit_bb;
                    }
                };
                BasicBlock *tb = nullptr, *fb = nullptr;
                std::vector<Value*> ta, fa;
                map_tgt(inst->true_target(), tb, ta);
                map_tgt(inst->false_target(), fb, fa);
                b.build_br_if(map_v(inst->operand(0)), tb, ta, fb, fa);
            } else if (inst->is_terminator()) {
                return false;
            } else {
                Instruction* ni = isolated->arena().make<Instruction>(inst->opcode(), inst->type());
                ni->copy_attributes_from(*inst);
                for (Value* opv : inst->operands()) ni->add_operand(map_v(opv));
                if (inst->result()) {
                    Value* nr = isolated->arena().make<Value>(nf->next_value_id(), inst->type(), ValueKind::InstructionResult);
                    nr->set_defining_instruction(ni);
                    ni->set_result(nr);
                    vmap[inst->result()] = nr;
                }
                nbb->append_instruction(ni);
            }
        }
    }

    b.position_at_end(exit_bb);
    b.build_ret(vmap[hdr->param(ret_param_idx)]);
    nf->rebuild_cfg_predecessors();
    if (!verify_function(*nf)) return false;

    HotloopSpec spec;
    spec.name = out_name;
    spec.source_origin = std::string(origin);
    spec.abi = infer_hotloop_abi(*nf);
    spec.fn_name = out_name;
    spec.structural_hash = canonical_mir_hash(*nf);
    spec.module = std::move(isolated);
    out.push_back(std::move(spec));
    return true;
}

} // namespace

std::vector<HotloopSpec> extract_hotloops_from_module(const Module& mod, std::string_view origin) {
    std::vector<HotloopSpec> out;
    for (const Function* fn : mod.functions()) {
        if (!fn || !fn->has_body() || !fn->body_ready() || !fn->entry_block() || fn->block_count() < 2) continue;

        DominatorTree dom(const_cast<Function&>(*fn));
        LoopAnalysis la(const_cast<Function&>(*fn), dom);
        auto all_loops = la.post_order_loops();
        if (all_loops.empty()) continue;

        bool has_disallowed = false;
        size_t inst_count = 0;
        for (const BasicBlock* bb : fn->blocks()) {
            inst_count += bb->instruction_count();
            for (const Instruction* inst : *bb) {
                if (is_disallowed_loop_op(inst->opcode())) {
                    has_disallowed = true;
                    break;
                }
            }
            if (has_disallowed) break;
        }

        if (!has_disallowed && inst_count > 0 && inst_count <= 600) {
            auto isolated = std::make_unique<Module>(std::string("mined_") + std::string(fn->name()));
            Function* cloned = clone_function(*fn, *isolated, fn->name());
            if (!cloned) continue;
            cloned->rebuild_cfg_predecessors();
            if (!verify_function(*cloned)) continue;

            HotloopSpec spec;
            spec.name = std::string(fn->name());
            spec.source_origin = std::string(origin);
            spec.abi = infer_hotloop_abi(*cloned);
            spec.fn_name = std::string(cloned->name());
            spec.structural_hash = canonical_mir_hash(*cloned);
            spec.module = std::move(isolated);
            out.push_back(std::move(spec));
            continue;
        }

        // Otherwise attempt to outline pure inner loops (e.g. from Bronze JS functions with runtime prologues).
        uint32_t idx = 0;
        for (const LoopInfo* lp : all_loops) {
            try_outline_inner_loop(*fn, *lp, origin, idx++, out);
        }
    }
    return out;
}

} // namespace brass::superopt
