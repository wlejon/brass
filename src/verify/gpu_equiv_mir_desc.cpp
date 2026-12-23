#include "gpu_equiv_internal.hpp"
#include <brass/mir/block.hpp>
#include <brass/mir/function.hpp>
#include <brass/mir/instruction.hpp>
#include <brass/mir/opcodes.hpp>
#include <spirv/unified1/spirv.hpp>
#include <algorithm>
#include <cstdint>
#include <unordered_map>

namespace brass::verify {

namespace {

constexpr uint64_t kMaxDescSet = 1023ULL;
constexpr uint64_t kMaxDescBinding = 1023ULL;

bool extract_const_i64_op(const Value* v, int64_t& out) {
    if (!v || !v->is_instruction() || !v->defining_instruction()) return false;
    const Instruction* d = v->defining_instruction();
    if (d->opcode() == Opcode::iconst_i32) {
        out = d->imm_i32();
        return true;
    }
    if (d->opcode() == Opcode::iconst_i64) {
        out = d->imm_i64();
        return true;
    }
    return false;
}

bool extract_const_desc_triple(
    const BVContext& ctx,
    BVNodeId set_v,
    BVNodeId bind_v,
    BVNodeId desc_v,
    uint64_t& out_set,
    uint64_t& out_bind,
    uint64_t& out_desc) {
    const BVNode sn = bv_node(ctx, set_v);
    const BVNode bn = bv_node(ctx, bind_v);
    const BVNode dn = bv_node(ctx, desc_v);
    if (sn.op != BVOp::Const || bn.op != BVOp::Const || dn.op != BVOp::Const) return false;
    if (sn.imm > kMaxDescSet || bn.imm > kMaxDescBinding) return false;
    out_set = sn.imm;
    out_bind = bn.imm;
    out_desc = dn.imm;
    return true;
}

uint32_t image_desc_coord_count(uint32_t desc) {
    const uint32_t dim = desc & 3u;
    const bool arrayed = (desc & 4u) != 0u;
    const uint32_t base = (dim == 0u) ? 1u : (dim == 1u ? 2u : 3u);
    return base + (arrayed ? 1u : 0u);
}

uint32_t canonical_image_desc_sig(uint32_t desc, bool storage) {
    return (desc & 0x7Fu) | (storage ? ((desc & 0xFF00u) | (2u << 16)) : (1u << 16));
}

BVNodeId make_img_slot_base(
    BVContext& ctx,
    GpuSymEnv& env,
    uint64_t set_c,
    uint64_t bind_c,
    uint32_t desc_sig,
    const std::vector<BVNodeId>& coords) {
    std::vector<BVNodeId> args;
    args.reserve(3 + coords.size());
    args.push_back(bv_const(ctx, 32, set_c));
    args.push_back(bv_const(ctx, 32, bind_c));
    args.push_back(bv_const(ctx, 32, desc_sig));
    for (BVNodeId c : coords) args.push_back(c);
    BVNodeId coord_key = env.eval_uf(ctx, "spirv_img_coord", args, 32, false);
    // Non-overlapping injective 64-bit address encoding:
    // bits 56..63: tag 0x62, bits 46..55: set (10b), bits 36..45: binding (10b),
    // bits 4..35: coord_key (32b), bits 0..3: lane_index * 4 (0, 4, 8, 12).
    const uint64_t base64 = 0x6200000000000000ULL | (set_c << 46) | (bind_c << 36);
    return gpu_add_addr64(
        ctx, bv_const(ctx, 64, base64),
        bv_bin(ctx, BVOp::Shl, 64, gpu_coerce_width(ctx, coord_key, 64, false), bv_const(ctx, 64, 4)));
}

BVNodeId make_desc_buf_addr64(
    BVContext& ctx,
    bool is_storage,
    uint64_t set_c,
    uint64_t bind_c,
    BVNodeId off32,
    uint32_t sh) {
    // Non-overlapping injective 64-bit address encoding:
    // bits 56..63: tag 0x63 (StorageBuffer) or 0x64 (Uniform),
    // bits 46..55: set (10b), bits 36..45: binding (10b),
    // bits 0..35: full 64-bit byte offset zext64(off32 >> sh) << sh (zero 32-bit truncation).
    const uint64_t tag = is_storage ? 0x6300000000000000ULL : 0x6400000000000000ULL;
    const uint64_t base64 = tag | (set_c << 46) | (bind_c << 36);
    BVNodeId idx32 = bv_bin(ctx, BVOp::LShr, 32, off32, bv_const(ctx, 32, sh));
    BVNodeId byte_off64 = bv_bin(ctx, BVOp::Shl, 64, gpu_coerce_width(ctx, idx32, 64, false), bv_const(ctx, 64, sh));
    return gpu_add_addr64(ctx, bv_const(ctx, 64, base64), byte_off64);
}

} // namespace

void collect_mir_desc_buffer_row_bytes(
    const Function& fn,
    std::unordered_map<uint64_t, uint32_t>& out_row_bytes) {
    for (const BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (const Instruction* inst : *bb) {
            if (!inst || inst->opcode() != Opcode::call) continue;
            const std::string_view sym = inst->symbol();
            const bool is_load = (sym == "spirv_buffer_load" || sym == "spirv_buffer_load_i64");
            const bool is_store = (sym == "spirv_buffer_store" || sym == "spirv_buffer_store_i64");
            const bool is_atom = sym.rfind("spirv_buffer_atomic_", 0) == 0;
            if (!is_load && !is_store && !is_atom) continue;
            if (inst->operand_count() < 3) continue;
            int64_t set = 0, bind = 0, desc = 0;
            if (!extract_const_i64_op(inst->operand(0), set) ||
                !extract_const_i64_op(inst->operand(1), bind) ||
                !extract_const_i64_op(inst->operand(2), desc) ||
                set < 0 || bind < 0) {
                continue;
            }
            const uint64_t key = (static_cast<uint64_t>(set) << 32) | static_cast<uint32_t>(bind);
            const bool storage = (desc & 1) != 0;
            const Value* val_op = is_store && inst->operand_count() >= 5 ? inst->operand(4) : nullptr;
            const bool is_vec4 = (is_load && (inst->type() == Type::f32x4() || inst->type() == Type::i32x4())) ||
                                 (is_store && val_op && (val_op->type() == Type::f32x4() || val_op->type() == Type::i32x4()));
            const bool is_wide = (sym == "spirv_buffer_load_i64" || sym == "spirv_buffer_store_i64") ||
                                 ((is_load || is_atom) && inst->type() == Type::i64()) ||
                                 (is_store && val_op && val_op->type() == Type::i64());
            uint32_t rb = is_wide ? 8u : ((!storage || is_vec4) ? 16u : 4u);
            auto it = out_row_bytes.find(key);
            if (it == out_row_bytes.end() || rb > it->second) {
                out_row_bytes[key] = rb;
            }
        }
    }
}

bool handle_mir_desc_and_image_call(
    BVContext& ctx,
    GpuSymEnv& env,
    GpuExecTrace& trace,
    const Instruction* inst,
    std::string_view sym,
    BVNodeId reach_cond,
    const std::unordered_map<uint64_t, uint32_t>& desc_row_bytes,
    std::unordered_map<uint32_t, std::vector<BVNodeId>>& composites,
    const std::function<BVNodeId(const Value*)>& get_v,
    BVNodeId& out_res) {
    if (sym == "spirv_tex_sample_lod") {
        if (inst->operand_count() < 7) {
            trace.supported = false;
            trace.error_msg = "Malformed spirv_tex_sample_lod arity in GPU MIR tracer";
            return true;
        }
        uint64_t set_c = 0, bind_c = 0, desc_c = 0;
        if (!extract_const_desc_triple(ctx,
                                       gpu_coerce_width(ctx, get_v(inst->operand(0)), 32),
                                       gpu_coerce_width(ctx, get_v(inst->operand(1)), 32),
                                       gpu_coerce_width(ctx, get_v(inst->operand(2)), 32),
                                       set_c, bind_c, desc_c)) {
            trace.supported = false;
            trace.error_msg = "spirv_tex_sample_lod requires constant in-range descriptor set/binding/desc";
            return true;
        }
        const BVNode sset_n = bv_node(ctx, gpu_coerce_width(ctx, get_v(inst->operand(3)), 32));
        const BVNode sbind_n = bv_node(ctx, gpu_coerce_width(ctx, get_v(inst->operand(4)), 32));
        if (sset_n.op != BVOp::Const || sbind_n.op != BVOp::Const) {
            trace.supported = false;
            trace.error_msg = "spirv_tex_sample_lod requires constant sampler set/binding";
            return true;
        }
        const int32_t sset = static_cast<int32_t>(static_cast<uint32_t>(sset_n.imm));
        const int32_t sbind = static_cast<int32_t>(static_cast<uint32_t>(sbind_n.imm));
        const bool combined = (sset == -1 && sbind == -1);
        const bool separate = (sset >= 0 && static_cast<uint64_t>(sset) <= kMaxDescSet &&
                               sbind >= 0 && static_cast<uint64_t>(sbind) <= kMaxDescBinding);
        if ((!combined && !separate) || (desc_c & 8ULL) != 0ULL || (desc_c & 64ULL) != 0ULL) {
            trace.supported = false;
            trace.error_msg = "spirv_tex_sample_lod requires valid sampler binding and non-depth/non-MS image";
            return true;
        }
        const uint32_t ncoords = image_desc_coord_count(static_cast<uint32_t>(desc_c));
        if (inst->operand_count() != 5u + ncoords + 1u) {
            trace.supported = false;
            trace.error_msg = "spirv_tex_sample_lod operand count does not match image dimensionality";
            return true;
        }
        if (!inst->type().is_vector() || inst->type().vector_lanes() != 4 ||
            gpu_type_bv_width(inst->type().element_type()) != 32u) {
            trace.supported = false;
            trace.error_msg = "spirv_tex_sample_lod result must be a 4x32-bit vector";
            return true;
        }
        const uint32_t dsig = canonical_image_desc_sig(static_cast<uint32_t>(desc_c), false);
        std::vector<BVNodeId> args = {
            bv_const(ctx, 32, set_c), bv_const(ctx, 32, bind_c), bv_const(ctx, 32, dsig),
            bv_const(ctx, 32, static_cast<uint32_t>(sset)),
            bv_const(ctx, 32, static_cast<uint32_t>(sbind))
        };
        for (size_t k = 5; k < inst->operand_count(); ++k) {
            args.push_back(gpu_coerce_width(ctx, get_v(inst->operand(k)), 32));
        }
        const bool elem_fl = inst->type().element_type().is_float();
        std::vector<BVNodeId> lanes;
        lanes.reserve(4);
        for (uint32_t c = 0; c < 4; ++c) {
            lanes.push_back(env.eval_uf(ctx, "spirv_tex_sample_lod_" + std::to_string(c), args, 32, elem_fl));
        }
        if (inst->result()) composites[inst->result()->id()] = std::move(lanes);
        return true;
    }
    if (sym == "spirv_tex_fetch") {
        if (inst->operand_count() < 7) {
            trace.supported = false;
            trace.error_msg = "Malformed spirv_tex_fetch arity in GPU MIR tracer";
            return true;
        }
        uint64_t set_c = 0, bind_c = 0, desc_c = 0;
        if (!extract_const_desc_triple(ctx,
                                       gpu_coerce_width(ctx, get_v(inst->operand(0)), 32),
                                       gpu_coerce_width(ctx, get_v(inst->operand(1)), 32),
                                       gpu_coerce_width(ctx, get_v(inst->operand(2)), 32),
                                       set_c, bind_c, desc_c)) {
            trace.supported = false;
            trace.error_msg = "spirv_tex_fetch requires constant in-range descriptor set/binding/desc";
            return true;
        }
        const uint32_t ncoords = image_desc_coord_count(static_cast<uint32_t>(desc_c));
        if (inst->operand_count() != 5u + ncoords + 1u || (desc_c & 64ULL) != 0ULL) {
            trace.supported = false;
            trace.error_msg = "spirv_tex_fetch operand count or multisampled image unsupported";
            return true;
        }
        const uint32_t dsig = canonical_image_desc_sig(static_cast<uint32_t>(desc_c), false);
        std::vector<BVNodeId> args = {bv_const(ctx, 32, set_c), bv_const(ctx, 32, bind_c), bv_const(ctx, 32, dsig)};
        for (size_t k = 5; k < inst->operand_count(); ++k) {
            args.push_back(gpu_coerce_width(ctx, get_v(inst->operand(k)), 32));
        }
        const bool elem_fl = inst->type().is_vector() && inst->type().element_type().is_float();
        std::vector<BVNodeId> lanes;
        lanes.reserve(4);
        for (uint32_t c = 0; c < 4; ++c) {
            lanes.push_back(env.eval_uf(ctx, "spirv_tex_fetch_" + std::to_string(c), args, 32, elem_fl));
        }
        if (inst->result()) composites[inst->result()->id()] = std::move(lanes);
        return true;
    }
    if (sym == "spirv_img_load") {
        if (inst->operand_count() < 6) {
            trace.supported = false;
            trace.error_msg = "Malformed spirv_img_load arity in GPU MIR tracer";
            return true;
        }
        uint64_t set_c = 0, bind_c = 0, desc_c = 0;
        if (!extract_const_desc_triple(ctx,
                                       gpu_coerce_width(ctx, get_v(inst->operand(0)), 32),
                                       gpu_coerce_width(ctx, get_v(inst->operand(1)), 32),
                                       gpu_coerce_width(ctx, get_v(inst->operand(2)), 32),
                                       set_c, bind_c, desc_c)) {
            trace.supported = false;
            trace.error_msg = "spirv_img_load requires constant in-range descriptor set/binding/desc";
            return true;
        }
        const uint32_t ncoords = image_desc_coord_count(static_cast<uint32_t>(desc_c));
        if (inst->operand_count() != 5u + ncoords || ((desc_c >> 8) & 0xFFu) == 0u) {
            trace.supported = false;
            trace.error_msg = "spirv_img_load operand count or storage format invalid";
            return true;
        }
        std::vector<BVNodeId> coords;
        coords.reserve(ncoords);
        for (size_t k = 5; k < inst->operand_count(); ++k) {
            coords.push_back(gpu_coerce_width(ctx, get_v(inst->operand(k)), 32));
        }
        const uint32_t dsig = canonical_image_desc_sig(static_cast<uint32_t>(desc_c), true);
        BVNodeId slot_base = make_img_slot_base(ctx, env, set_c, bind_c, dsig, coords);
        std::vector<BVNodeId> lanes;
        lanes.reserve(4);
        for (uint32_t c = 0; c < 4; ++c) {
            BVNodeId lane_addr = gpu_add_addr64(ctx, slot_base, bv_const(ctx, 64, static_cast<uint64_t>(c) * 4ULL));
            lanes.push_back(env.read_mem(ctx, false, trace.global_stores, lane_addr, 4));
        }
        if (inst->result()) composites[inst->result()->id()] = std::move(lanes);
        return true;
    }
    if (sym == "spirv_img_store") {
        if (inst->operand_count() < 7) {
            trace.supported = false;
            trace.error_msg = "Malformed spirv_img_store arity in GPU MIR tracer";
            return true;
        }
        uint64_t set_c = 0, bind_c = 0, desc_c = 0;
        if (!extract_const_desc_triple(ctx,
                                       gpu_coerce_width(ctx, get_v(inst->operand(0)), 32),
                                       gpu_coerce_width(ctx, get_v(inst->operand(1)), 32),
                                       gpu_coerce_width(ctx, get_v(inst->operand(2)), 32),
                                       set_c, bind_c, desc_c)) {
            trace.supported = false;
            trace.error_msg = "spirv_img_store requires constant in-range descriptor set/binding/desc";
            return true;
        }
        const uint32_t ncoords = image_desc_coord_count(static_cast<uint32_t>(desc_c));
        if (inst->operand_count() != 5u + ncoords + 1u || ((desc_c >> 8) & 0xFFu) == 0u) {
            trace.supported = false;
            trace.error_msg = "spirv_img_store operand count or storage format invalid";
            return true;
        }
        std::vector<BVNodeId> coords;
        coords.reserve(ncoords);
        for (size_t k = 5; k + 1 < inst->operand_count(); ++k) {
            coords.push_back(gpu_coerce_width(ctx, get_v(inst->operand(k)), 32));
        }
        const uint32_t dsig = canonical_image_desc_sig(static_cast<uint32_t>(desc_c), true);
        BVNodeId slot_base = make_img_slot_base(ctx, env, set_c, bind_c, dsig, coords);
        const Value* tex_op = inst->operand(inst->operand_count() - 1);
        auto tit = tex_op ? composites.find(tex_op->id()) : composites.end();
        if (tit == composites.end() || tit->second.size() != 4) {
            trace.supported = false;
            trace.error_msg = "spirv_img_store texel operand missing valid 4-lane composite";
            return true;
        }
        for (size_t c = 0; c < 4; ++c) {
            BVNodeId lane_addr = gpu_add_addr64(ctx, slot_base, bv_const(ctx, 64, static_cast<uint64_t>(c) * 4ULL));
            trace.global_stores.push_back({reach_cond, lane_addr, 4, gpu_coerce_width(ctx, tit->second[c], 32)});
        }
        return true;
    }
    if (sym == "spirv_buffer_load" || sym == "spirv_buffer_load_i64") {
        if (inst->operand_count() != 4) {
            trace.supported = false;
            trace.error_msg = "Malformed spirv_buffer_load arity in GPU MIR tracer";
            return true;
        }
        const bool is_vec4 = (inst->type() == Type::f32x4() || inst->type() == Type::i32x4());
        const bool wide = (sym == "spirv_buffer_load_i64") || inst->type() == Type::i64();
        if (!is_vec4 && !wide && inst->type() != Type::i32() && inst->type() != Type::f32()) {
            trace.supported = false;
            trace.error_msg = "Unsupported spirv_buffer_load result type in GPU MIR tracer";
            return true;
        }
        uint64_t set_c = 0, bind_c = 0, desc_c = 0;
        if (!extract_const_desc_triple(ctx,
                                       gpu_coerce_width(ctx, get_v(inst->operand(0)), 32),
                                       gpu_coerce_width(ctx, get_v(inst->operand(1)), 32),
                                       gpu_coerce_width(ctx, get_v(inst->operand(2)), 32),
                                       set_c, bind_c, desc_c)) {
            trace.supported = false;
            trace.error_msg = "spirv_buffer_load requires constant in-range descriptor set/binding/desc";
            return true;
        }
        const bool is_storage = (desc_c & 1ULL) != 0ULL;
        const uint32_t nb = wide ? 8u : 4u;
        const uint32_t sh = is_vec4 ? 4u : (wide ? 3u : 2u);
        BVNodeId off32 = gpu_coerce_width(ctx, get_v(inst->operand(3)), 32, false);
        BVNodeId addr64 = make_desc_buf_addr64(ctx, is_storage, set_c, bind_c, off32, sh);
        if (is_vec4) {
            std::vector<BVNodeId> lanes;
            lanes.reserve(4);
            for (uint32_t c = 0; c < 4; ++c) {
                BVNodeId la = (c == 0) ? addr64 : gpu_add_addr64(ctx, addr64, bv_const(ctx, 64, c * 4ULL));
                lanes.push_back(env.read_mem(ctx, false, trace.global_stores, la, 4));
            }
            if (inst->result()) composites[inst->result()->id()] = std::move(lanes);
        } else {
            out_res = env.read_mem(ctx, false, trace.global_stores, addr64, nb);
        }
        return true;
    }
    if (sym == "spirv_buffer_store" || sym == "spirv_buffer_store_i64") {
        if (inst->operand_count() != 5) {
            trace.supported = false;
            trace.error_msg = "Malformed spirv_buffer_store arity in GPU MIR tracer";
            return true;
        }
        const Value* val_op = inst->operand(4);
        const bool is_vec4 = val_op && (val_op->type() == Type::f32x4() || val_op->type() == Type::i32x4());
        const bool wide = (sym == "spirv_buffer_store_i64") || (val_op && val_op->type() == Type::i64());
        if (!val_op || (!is_vec4 && !wide && val_op->type() != Type::i32() && val_op->type() != Type::f32())) {
            trace.supported = false;
            trace.error_msg = "Unsupported spirv_buffer_store value type in GPU MIR tracer";
            return true;
        }
        uint64_t set_c = 0, bind_c = 0, desc_c = 0;
        if (!extract_const_desc_triple(ctx,
                                       gpu_coerce_width(ctx, get_v(inst->operand(0)), 32),
                                       gpu_coerce_width(ctx, get_v(inst->operand(1)), 32),
                                       gpu_coerce_width(ctx, get_v(inst->operand(2)), 32),
                                       set_c, bind_c, desc_c)) {
            trace.supported = false;
            trace.error_msg = "spirv_buffer_store requires constant in-range descriptor set/binding/desc";
            return true;
        }
        const bool is_storage = (desc_c & 1ULL) != 0ULL;
        if (!is_storage) {
            trace.supported = false;
            trace.error_msg = "spirv_buffer_store to read-only Uniform buffer";
            return true;
        }
        const uint32_t nb = wide ? 8u : 4u;
        const uint32_t sh = is_vec4 ? 4u : (wide ? 3u : 2u);
        BVNodeId off32 = gpu_coerce_width(ctx, get_v(inst->operand(3)), 32, false);
        BVNodeId addr64 = make_desc_buf_addr64(ctx, true, set_c, bind_c, off32, sh);
        if (is_vec4) {
            auto vit = composites.find(val_op->id());
            if (vit == composites.end() || vit->second.size() != 4) {
                trace.supported = false;
                trace.error_msg = "spirv_buffer_store vec4 operand missing 4-lane composite";
                return true;
            }
            for (uint32_t c = 0; c < 4; ++c) {
                BVNodeId la = (c == 0) ? addr64 : gpu_add_addr64(ctx, addr64, bv_const(ctx, 64, c * 4ULL));
                trace.global_stores.push_back({reach_cond, la, 4, gpu_coerce_width(ctx, vit->second[c], 32)});
            }
        } else {
            BVNodeId val = gpu_coerce_width(ctx, get_v(val_op), nb * 8u);
            trace.global_stores.push_back({reach_cond, addr64, nb, val});
        }
        return true;
    }
    if (sym == "spirv_buffer_length") {
        if (inst->operand_count() != 3) {
            trace.supported = false;
            trace.error_msg = "Malformed spirv_buffer_length arity in GPU MIR tracer";
            return true;
        }
        uint64_t set_c = 0, bind_c = 0, desc_c = 0;
        if (!extract_const_desc_triple(ctx,
                                       gpu_coerce_width(ctx, get_v(inst->operand(0)), 32),
                                       gpu_coerce_width(ctx, get_v(inst->operand(1)), 32),
                                       gpu_coerce_width(ctx, get_v(inst->operand(2)), 32),
                                       set_c, bind_c, desc_c)) {
            trace.supported = false;
            trace.error_msg = "spirv_buffer_length requires constant in-range descriptor set/binding/desc";
            return true;
        }
        if ((desc_c & 1ULL) == 0ULL) {
            trace.supported = false;
            trace.error_msg = "spirv_buffer_length requires a StorageBuffer descriptor";
            return true;
        }
        const uint64_t key = (set_c << 32) | static_cast<uint32_t>(bind_c);
        uint32_t rb = 4u;
        if (auto it = desc_row_bytes.find(key); it != desc_row_bytes.end()) rb = it->second;
        BVNodeId raw = env.eval_uf(
            ctx, "spirv_array_length",
            {bv_const(ctx, 32, set_c), bv_const(ctx, 32, bind_c), bv_const(ctx, 32, rb)},
            32, false);
        if (rb == 16u) {
            out_res = bv_bin(ctx, BVOp::Shl, 32, raw, bv_const(ctx, 32, 2));
        } else if (rb == 8u) {
            out_res = bv_bin(ctx, BVOp::Shl, 32, raw, bv_const(ctx, 32, 1));
        } else {
            out_res = raw;
        }
        return true;
    }
    if (sym.rfind("spirv_buffer_atomic_", 0) == 0) {
        const std::string_view rest = sym.substr(20);
        uint32_t op_tag = 0;
        bool is_cas = false;
        bool wide = false;
        bool is_f32 = false;
        if (rest == "add_i32" || rest == "add_u32") { op_tag = 1u; }
        else if (rest == "add_i64") { op_tag = 1u; wide = true; }
        else if (rest == "min_i32") { op_tag = 2u; }
        else if (rest == "min_u32") { op_tag = 3u; }
        else if (rest == "min_i64") { op_tag = 2u; wide = true; }
        else if (rest == "min_u64") { op_tag = 3u; wide = true; }
        else if (rest == "max_i32") { op_tag = 4u; }
        else if (rest == "max_u32") { op_tag = 5u; }
        else if (rest == "max_i64") { op_tag = 4u; wide = true; }
        else if (rest == "max_u64") { op_tag = 5u; wide = true; }
        else if (rest == "exch_i32" || rest == "exch_u32") { op_tag = 6u; }
        else if (rest == "exch_f32") { op_tag = 6u; is_f32 = true; }
        else if (rest == "exch_i64") { op_tag = 6u; wide = true; }
        else if (rest == "and_i32" || rest == "and_u32") { op_tag = 7u; }
        else if (rest == "and_i64") { op_tag = 7u; wide = true; }
        else if (rest == "or_i32" || rest == "or_u32") { op_tag = 8u; }
        else if (rest == "or_i64") { op_tag = 8u; wide = true; }
        else if (rest == "xor_i32" || rest == "xor_u32") { op_tag = 9u; }
        else if (rest == "xor_i64") { op_tag = 9u; wide = true; }
        else if (rest == "cas_i32" || rest == "cas_u32") { op_tag = 10u; is_cas = true; }
        else if (rest == "cas_i64") { op_tag = 10u; is_cas = true; wide = true; }
        else {
            trace.supported = false;
            trace.error_msg = "Unsupported descriptor buffer atomic intrinsic: " + std::string(sym);
            return true;
        }
        const size_t expected_ops = is_cas ? 6u : 5u;
        if (inst->operand_count() != expected_ops) {
            trace.supported = false;
            trace.error_msg = "Malformed spirv_buffer_atomic arity in GPU MIR tracer";
            return true;
        }
        const Type expect_ty = wide ? Type::i64() : (is_f32 ? Type::f32() : Type::i32());
        const Value* cmp_op = is_cas ? inst->operand(4) : nullptr;
        const Value* val_op = inst->operand(is_cas ? 5 : 4);
        if (inst->type() != expect_ty || !val_op || val_op->type() != expect_ty ||
            (is_cas && (!cmp_op || cmp_op->type() != expect_ty))) {
            trace.supported = false;
            trace.error_msg = "spirv_buffer_atomic operand/result type mismatch";
            return true;
        }
        uint64_t set_c = 0, bind_c = 0, desc_c = 0;
        if (!extract_const_desc_triple(ctx,
                                       gpu_coerce_width(ctx, get_v(inst->operand(0)), 32),
                                       gpu_coerce_width(ctx, get_v(inst->operand(1)), 32),
                                       gpu_coerce_width(ctx, get_v(inst->operand(2)), 32),
                                       set_c, bind_c, desc_c)) {
            trace.supported = false;
            trace.error_msg = "spirv_buffer_atomic requires constant in-range descriptor set/binding/desc";
            return true;
        }
        if ((desc_c & 1ULL) == 0ULL) {
            trace.supported = false;
            trace.error_msg = "spirv_buffer_atomic requires a StorageBuffer descriptor";
            return true;
        }
        const uint32_t nb = wide ? 8u : 4u;
        const uint32_t rw = nb * 8u;
        const uint32_t sh = wide ? 3u : 2u;
        BVNodeId off32 = gpu_coerce_width(ctx, get_v(inst->operand(3)), 32, false);
        BVNodeId addr64 = make_desc_buf_addr64(ctx, true, set_c, bind_c, off32, sh);
        BVNodeId arg_v = gpu_coerce_width(ctx, get_v(val_op), rw);
        BVNodeId cmp_v = is_cas ? gpu_coerce_width(ctx, get_v(cmp_op), rw) : 0;
        BVNodeId old_v = env.read_mem(ctx, false, trace.global_stores, addr64, nb);
        BVNodeId new_v = arg_v;
        if (op_tag == 1u) new_v = bv_bin(ctx, BVOp::Add, rw, old_v, arg_v);
        else if (op_tag == 2u) new_v = bv_ite(ctx, rw, bv_bin(ctx, BVOp::Slt, 1, old_v, arg_v), old_v, arg_v);
        else if (op_tag == 3u) new_v = bv_ite(ctx, rw, bv_bin(ctx, BVOp::Ult, 1, old_v, arg_v), old_v, arg_v);
        else if (op_tag == 4u) new_v = bv_ite(ctx, rw, bv_bin(ctx, BVOp::Sgt, 1, old_v, arg_v), old_v, arg_v);
        else if (op_tag == 5u) new_v = bv_ite(ctx, rw, bv_bin(ctx, BVOp::Ugt, 1, old_v, arg_v), old_v, arg_v);
        else if (op_tag == 7u) new_v = bv_bin(ctx, BVOp::And, rw, old_v, arg_v);
        else if (op_tag == 8u) new_v = bv_bin(ctx, BVOp::Or, rw, old_v, arg_v);
        else if (op_tag == 9u) new_v = bv_bin(ctx, BVOp::Xor, rw, old_v, arg_v);
        else if (op_tag == 10u) new_v = bv_ite(ctx, rw, bv_bin(ctx, BVOp::Eq, 1, old_v, cmp_v), arg_v, old_v);
        trace.global_stores.push_back({reach_cond, addr64, nb, new_v});
        trace.atomics.push_back({reach_cond, addr64, nb, op_tag,
                                 static_cast<uint32_t>(spv::ScopeDevice), 0u, arg_v, cmp_v});
        out_res = old_v;
        return true;
    }
    if (sym.rfind("spirv_buffer_", 0) == 0 || sym.rfind("spirv_img_", 0) == 0 || sym.rfind("spirv_tex_", 0) == 0) {
        trace.supported = false;
        trace.error_msg = "Unsupported descriptor/image MIR intrinsic in GPU tracer: " + std::string(sym);
        return true;
    }
    return false;
}

bool handle_mir_extra_math_call(
    BVContext& ctx,
    GpuSymEnv& env,
    const Instruction* inst,
    std::string_view sym,
    uint32_t rw,
    const std::function<BVNodeId(const Value*)>& get_v,
    BVNodeId& out_res) {
    if (sym == "tanf" || sym == "tan" || sym == "ptx_tan") {
        out_res = env.eval_uf(ctx, "gpu_tan", {gpu_coerce_width(ctx, get_v(inst->operand(0)), rw)}, rw, true);
        return true;
    }
    if (sym == "asinf") {
        out_res = env.eval_uf(ctx, "gpu_asin", {gpu_coerce_width(ctx, get_v(inst->operand(0)), rw)}, rw, true);
        return true;
    }
    if (sym == "acosf") {
        out_res = env.eval_uf(ctx, "gpu_acos", {gpu_coerce_width(ctx, get_v(inst->operand(0)), rw)}, rw, true);
        return true;
    }
    if (sym == "atanf") {
        out_res = env.eval_uf(ctx, "gpu_atan", {gpu_coerce_width(ctx, get_v(inst->operand(0)), rw)}, rw, true);
        return true;
    }
    if (sym == "sinhf") {
        out_res = env.eval_uf(ctx, "gpu_sinh", {gpu_coerce_width(ctx, get_v(inst->operand(0)), rw)}, rw, true);
        return true;
    }
    if (sym == "coshf") {
        out_res = env.eval_uf(ctx, "gpu_cosh", {gpu_coerce_width(ctx, get_v(inst->operand(0)), rw)}, rw, true);
        return true;
    }
    if (sym == "atan2f") {
        out_res = env.eval_uf(ctx, "gpu_atan2", {
            gpu_coerce_width(ctx, get_v(inst->operand(0)), rw),
            gpu_coerce_width(ctx, get_v(inst->operand(1)), rw)}, rw, true);
        return true;
    }
    if (sym == "powf") {
        out_res = env.eval_uf(ctx, "gpu_pow", {
            gpu_coerce_width(ctx, get_v(inst->operand(0)), rw),
            gpu_coerce_width(ctx, get_v(inst->operand(1)), rw)}, rw, true);
        return true;
    }
    if (sym == "ptx_ldexp_f32") {
        out_res = env.eval_uf(ctx, "gpu_ldexp", {
            gpu_coerce_width(ctx, get_v(inst->operand(0)), rw),
            gpu_coerce_width(ctx, get_v(inst->operand(1)), 32, true)}, rw, true);
        return true;
    }
    return false;
}

} // namespace brass::verify
