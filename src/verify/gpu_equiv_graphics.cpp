#include "gpu_equiv_graphics.hpp"
#include <brass/mir/instruction.hpp>
#include <brass/target/spirv_target.hpp>
#include <spirv/unified1/spirv.hpp>
#include <algorithm>
#include <cstdint>
#include <string>

namespace brass::verify {

namespace {

constexpr uint64_t kMaxDescSet = 1023ULL;
constexpr uint64_t kMaxDescBinding = 1023ULL;
constexpr uint64_t kMaxStageLocation = 1023ULL;
constexpr uint64_t kStagePosBase = 0x6000000000000000ULL;
constexpr uint64_t kStageFragDepthAddr = 0x6000000000000010ULL;
constexpr uint64_t kStageDemoteAddr = 0x6000000000000020ULL;
constexpr uint64_t kStageOutLocBase = 0x6000000000001000ULL;

bool extract_const_desc_triple_gfx(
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

uint32_t image_desc_coord_count_gfx(uint32_t desc) {
    const uint32_t dim = desc & 3u;
    const bool arrayed = (desc & 4u) != 0u;
    const uint32_t base = (dim == 0u) ? 1u : (dim == 1u ? 2u : 3u);
    return base + (arrayed ? 1u : 0u);
}

uint32_t image_desc_size_count_gfx(uint32_t desc) {
    const uint32_t dim = desc & 3u;
    const bool arrayed = (desc & 4u) != 0u;
    if (dim == 3u) return 2u + (arrayed ? 1u : 0u);
    return image_desc_coord_count_gfx(desc);
}

uint32_t canonical_image_desc_sig_gfx(uint32_t desc, bool storage) {
    return (desc & 0x7Fu) | (storage ? ((desc & 0xFF00u) | (2u << 16)) : (1u << 16));
}

bool parse_mir_sampler_binding(
    const BVContext& ctx,
    BVNodeId sset_v,
    BVNodeId sbind_v,
    int32_t& out_sset,
    int32_t& out_sbind) {
    const BVNode ssn = bv_node(ctx, sset_v);
    const BVNode sbn = bv_node(ctx, sbind_v);
    if (ssn.op != BVOp::Const || sbn.op != BVOp::Const) return false;
    const int32_t sset = static_cast<int32_t>(static_cast<uint32_t>(ssn.imm));
    const int32_t sbind = static_cast<int32_t>(static_cast<uint32_t>(sbn.imm));
    const bool combined = (sset == -1 && sbind == -1);
    const bool separate = (sset >= 0 && static_cast<uint64_t>(sset) <= kMaxDescSet &&
                           sbind >= 0 && static_cast<uint64_t>(sbind) <= kMaxDescBinding);
    if (!combined && !separate) return false;
    out_sset = sset;
    out_sbind = sbind;
    return true;
}

} // namespace

bool handle_mir_graphics_call(
    BVContext& ctx,
    GpuSymEnv& env,
    GpuExecTrace& trace,
    const Instruction* inst,
    std::string_view sym,
    BVNodeId reach_cond,
    BVNodeId& demoted,
    std::unordered_map<uint32_t, std::vector<BVNodeId>>& composites,
    const std::function<BVNodeId(const Value*)>& get_v,
    BVNodeId& out_res) {
    if (sym == "spirv_vertex_index") {
        if (inst->operand_count() != 0) {
            trace.supported = false;
            trace.error_msg = "Malformed spirv_vertex_index arity in GPU MIR tracer";
            return true;
        }
        out_res = env.eval_uf(ctx, "spirv_vertex_index", {}, 32, false);
        return true;
    }
    if (sym == "spirv_instance_index") {
        if (inst->operand_count() != 0) {
            trace.supported = false;
            trace.error_msg = "Malformed spirv_instance_index arity in GPU MIR tracer";
            return true;
        }
        out_res = env.eval_uf(ctx, "spirv_instance_index", {}, 32, false);
        return true;
    }
    if (sym == "spirv_frag_coord_x" || sym == "spirv_frag_coord_y" ||
        sym == "spirv_frag_coord_z" || sym == "spirv_frag_coord_w") {
        if (inst->operand_count() != 0) {
            trace.supported = false;
            trace.error_msg = "Malformed spirv_frag_coord_* arity in GPU MIR tracer";
            return true;
        }
        const uint32_t c = sym.ends_with("_x") ? 0u : sym.ends_with("_y") ? 1u : sym.ends_with("_z") ? 2u : 3u;
        out_res = env.eval_uf(ctx, "spirv_frag_coord", {bv_const(ctx, 32, c)}, 32, true);
        return true;
    }
    if (sym == "spirv_frag_coord_vec4") {
        if (inst->operand_count() != 0 || !inst->result()) {
            trace.supported = false;
            trace.error_msg = "Malformed spirv_frag_coord_vec4 in GPU MIR tracer";
            return true;
        }
        composites[inst->result()->id()] = {
            env.eval_uf(ctx, "spirv_frag_coord", {bv_const(ctx, 32, 0)}, 32, true),
            env.eval_uf(ctx, "spirv_frag_coord", {bv_const(ctx, 32, 1)}, 32, true),
            env.eval_uf(ctx, "spirv_frag_coord", {bv_const(ctx, 32, 2)}, 32, true),
            env.eval_uf(ctx, "spirv_frag_coord", {bv_const(ctx, 32, 3)}, 32, true)};
        return true;
    }
    if (sym == "spirv_stage_in") {
        if (inst->operand_count() != 3) {
            trace.supported = false;
            trace.error_msg = "Malformed spirv_stage_in arity in GPU MIR tracer";
            return true;
        }
        const BVNode loc_n = bv_node(ctx, gpu_coerce_width(ctx, get_v(inst->operand(0)), 32));
        const BVNode desc_n = bv_node(ctx, gpu_coerce_width(ctx, get_v(inst->operand(1)), 32));
        const BVNode lane_n = bv_node(ctx, gpu_coerce_width(ctx, get_v(inst->operand(2)), 32));
        if (loc_n.op != BVOp::Const || desc_n.op != BVOp::Const || lane_n.op != BVOp::Const ||
            loc_n.imm > kMaxStageLocation) {
            trace.supported = false;
            trace.error_msg = "spirv_stage_in requires constant in-range location, desc, and lane";
            return true;
        }
        const uint32_t desc = static_cast<uint32_t>(desc_n.imm);
        const uint32_t lanes = desc & 0xFu;
        if (lanes < 1u || lanes > 4u || lane_n.imm >= lanes) {
            trace.supported = false;
            trace.error_msg = "spirv_stage_in lane or lane count out of range";
            return true;
        }
        const bool is_int = (desc & target::kSpirvStageInt) != 0u;
        if (inst->type().is_float() != !is_int) {
            trace.supported = false;
            trace.error_msg = "spirv_stage_in result type disagrees with desc int/float flag";
            return true;
        }
        uint32_t interp = 0u;
        if (env.stage == GpuShaderStage::Fragment) {
            if (is_int || (desc & target::kSpirvStageFlat) != 0u) interp = 1u;
            else if ((desc & target::kSpirvStageNoPerspective) != 0u) interp = 2u;
        }
        out_res = env.eval_uf(
            ctx, "spirv_stage_in",
            {bv_const(ctx, 32, loc_n.imm), bv_const(ctx, 32, lane_n.imm), bv_const(ctx, 32, interp),
             bv_const(ctx, 32, is_int ? 1u : 0u), bv_const(ctx, 32, lanes)},
            32, !is_int);
        return true;
    }
    if (sym == "spirv_stage_out") {
        if (inst->operand_count() < 3) {
            trace.supported = false;
            trace.error_msg = "Malformed spirv_stage_out arity in GPU MIR tracer";
            return true;
        }
        const BVNode loc_n = bv_node(ctx, gpu_coerce_width(ctx, get_v(inst->operand(0)), 32));
        const BVNode desc_n = bv_node(ctx, gpu_coerce_width(ctx, get_v(inst->operand(1)), 32));
        if (loc_n.op != BVOp::Const || desc_n.op != BVOp::Const || loc_n.imm > kMaxStageLocation) {
            trace.supported = false;
            trace.error_msg = "spirv_stage_out requires constant in-range location and desc";
            return true;
        }
        const uint32_t desc = static_cast<uint32_t>(desc_n.imm);
        const uint32_t lanes = desc & 0xFu;
        const bool is_int = (desc & target::kSpirvStageInt) != 0u;
        if (lanes < 1u || lanes > 4u || inst->operand_count() != 2u + lanes) {
            trace.supported = false;
            trace.error_msg = "spirv_stage_out lane count mismatch in GPU MIR tracer";
            return true;
        }
        const BVNodeId wcond = gpu_effective_write_cond(ctx, reach_cond, demoted);
        const uint64_t base_addr = kStageOutLocBase + (loc_n.imm << 8) +
                                   (static_cast<uint64_t>(lanes & 7u) << 5) + (is_int ? 16ULL : 0ULL);
        for (uint32_t c = 0; c < lanes; ++c) {
            const Value* op_c = inst->operand(2 + c);
            if (!op_c || op_c->type().is_float() != !is_int) {
                trace.supported = false;
                trace.error_msg = "spirv_stage_out lane type disagrees with desc int/float flag";
                return true;
            }
            BVNodeId cv = gpu_coerce_width(ctx, get_v(op_c), 32);
            trace.global_stores.push_back(
                {wcond, bv_const(ctx, 64, base_addr + c * 4ULL), 4, cv});
        }
        return true;
    }
    if (sym == "spirv_set_vertex_position") {
        const BVNodeId wcond = gpu_effective_write_cond(ctx, reach_cond, demoted);
        if (inst->operand_count() == 4) {
            for (uint32_t c = 0; c < 4; ++c) {
                BVNodeId cv = gpu_coerce_width(ctx, get_v(inst->operand(c)), 32);
                trace.global_stores.push_back({wcond, bv_const(ctx, 64, kStagePosBase + c * 4ULL), 4, cv});
            }
            return true;
        }
        if (inst->operand_count() == 1 && inst->operand(0)) {
            auto cit = composites.find(inst->operand(0)->id());
            if (cit != composites.end() && cit->second.size() == 4) {
                for (uint32_t c = 0; c < 4; ++c) {
                    BVNodeId cv = gpu_coerce_width(ctx, cit->second[c], 32);
                    trace.global_stores.push_back({wcond, bv_const(ctx, 64, kStagePosBase + c * 4ULL), 4, cv});
                }
                return true;
            }
        }
        trace.supported = false;
        trace.error_msg = "Malformed spirv_set_vertex_position operands in GPU MIR tracer";
        return true;
    }
    if (sym == "spirv_set_frag_depth" || sym == "spirv_set_frag_depth_less") {
        if (env.stage != GpuShaderStage::Fragment || inst->operand_count() != 1) {
            trace.supported = false;
            trace.error_msg = "Malformed or non-fragment spirv_set_frag_depth in GPU MIR tracer";
            return true;
        }
        const BVNodeId wcond = gpu_effective_write_cond(ctx, reach_cond, demoted);
        BVNodeId dv = gpu_coerce_width(ctx, get_v(inst->operand(0)), 32);
        trace.global_stores.push_back({wcond, bv_const(ctx, 64, kStageFragDepthAddr), 4, dv});
        return true;
    }
    if (sym == "spirv_front_facing") {
        if (env.stage != GpuShaderStage::Fragment || inst->operand_count() != 0) {
            trace.supported = false;
            trace.error_msg = "Malformed or non-fragment spirv_front_facing in GPU MIR tracer";
            return true;
        }
        BVNodeId ff = env.eval_uf(ctx, "spirv_front_facing", {}, 1, false);
        out_res = bv_ext(ctx, false, 32, ff);
        return true;
    }
    if (sym == "spirv_demote_to_helper") {
        if (env.stage != GpuShaderStage::Fragment || inst->operand_count() != 0) {
            trace.supported = false;
            trace.error_msg = "Malformed or non-fragment spirv_demote_to_helper in GPU MIR tracer";
            return true;
        }
        trace.global_stores.push_back({reach_cond, bv_const(ctx, 64, kStageDemoteAddr), 4, bv_const(ctx, 32, 1)});
        demoted = bv_true(ctx);
        return true;
    }
    if (sym == "spirv_is_helper_invocation") {
        if (env.stage != GpuShaderStage::Fragment || inst->operand_count() != 0) {
            trace.supported = false;
            trace.error_msg = "Malformed or non-fragment spirv_is_helper_invocation in GPU MIR tracer";
            return true;
        }
        BVNodeId init_h = env.eval_uf(ctx, "spirv_initial_helper", {}, 1, false);
        const BVNode dn = bv_node(ctx, demoted);
        BVNodeId h = (dn.op == BVOp::Const && dn.imm == 0) ? init_h : bv_bin(ctx, BVOp::Or, 1, demoted, init_h);
        out_res = bv_ext(ctx, false, 32, h);
        return true;
    }
    if (sym == "spirv_dpdx_f32" || sym == "spirv_dpdy_f32" || sym == "spirv_fwidth_f32") {
        if (env.stage != GpuShaderStage::Fragment || inst->operand_count() != 1) {
            trace.supported = false;
            trace.error_msg = "Malformed or non-fragment screen-space derivative in GPU MIR tracer";
            return true;
        }
        const char* uf = (sym == "spirv_dpdx_f32") ? "spirv_dpdx"
                       : (sym == "spirv_dpdy_f32") ? "spirv_dpdy" : "spirv_fwidth";
        out_res = env.eval_uf(ctx, uf, {gpu_coerce_width(ctx, get_v(inst->operand(0)), 32)}, 32, true);
        return true;
    }
    if (sym == "spirv_tex_sample" || sym == "spirv_tex_sample_offset" || sym == "spirv_tex_sample_lod_offset") {
        const bool has_off = (sym != "spirv_tex_sample");
        const bool has_lod = (sym == "spirv_tex_sample_lod_offset");
        if (!has_lod && env.stage != GpuShaderStage::Fragment) {
            trace.supported = false;
            trace.error_msg = "Implicit-LOD spirv_tex_sample* is only valid in Fragment stage";
            return true;
        }
        if (inst->operand_count() < 6) {
            trace.supported = false;
            trace.error_msg = "Malformed spirv_tex_sample* arity in GPU MIR tracer";
            return true;
        }
        uint64_t set_c = 0, bind_c = 0, desc_c = 0;
        int32_t sset = 0, sbind = 0;
        if (!extract_const_desc_triple_gfx(ctx,
                                           gpu_coerce_width(ctx, get_v(inst->operand(0)), 32),
                                           gpu_coerce_width(ctx, get_v(inst->operand(1)), 32),
                                           gpu_coerce_width(ctx, get_v(inst->operand(2)), 32),
                                           set_c, bind_c, desc_c) ||
            !parse_mir_sampler_binding(ctx,
                                       gpu_coerce_width(ctx, get_v(inst->operand(3)), 32),
                                       gpu_coerce_width(ctx, get_v(inst->operand(4)), 32),
                                       sset, sbind)) {
            trace.supported = false;
            trace.error_msg = "spirv_tex_sample* requires constant in-range image/sampler descriptors";
            return true;
        }
        if ((desc_c & 8ULL) != 0ULL || (desc_c & 64ULL) != 0ULL) {
            trace.supported = false;
            trace.error_msg = "spirv_tex_sample* requires non-depth/non-MS image";
            return true;
        }
        const uint32_t dim = static_cast<uint32_t>(desc_c & 3ULL);
        const bool arrayed = (desc_c & 4ULL) != 0ULL;
        if (has_off && dim == 3u) {
            trace.supported = false;
            trace.error_msg = "spirv_tex_sample*_offset does not support cube images";
            return true;
        }
        const uint32_t ncoords = image_desc_coord_count_gfx(static_cast<uint32_t>(desc_c));
        const uint32_t space = ncoords - (arrayed ? 1u : 0u);
        const size_t expected_ops = 5u + ncoords + (has_lod ? 1u : 0u) + (has_off ? space : 0u);
        if (inst->operand_count() != expected_ops) {
            trace.supported = false;
            trace.error_msg = "spirv_tex_sample* operand count mismatches image dimensionality";
            return true;
        }
        if (!inst->type().is_vector() || inst->type().vector_lanes() != 4 ||
            gpu_type_bv_width(inst->type().element_type()) != 32u) {
            trace.supported = false;
            trace.error_msg = "spirv_tex_sample* result must be a 4x32-bit vector";
            return true;
        }
        const uint32_t dsig = canonical_image_desc_sig_gfx(static_cast<uint32_t>(desc_c), false);
        const bool elem_fl = inst->type().element_type().is_float();
        if (elem_fl != ((dsig & 0x30u) == 0u)) {
            trace.supported = false;
            trace.error_msg = "spirv_tex_sample* result scalar kind mismatches image descriptor";
            return true;
        }
        std::vector<BVNodeId> args = {
            bv_const(ctx, 32, set_c), bv_const(ctx, 32, bind_c), bv_const(ctx, 32, dsig),
            bv_const(ctx, 32, static_cast<uint32_t>(sset)),
            bv_const(ctx, 32, static_cast<uint32_t>(sbind))
        };
        const size_t off_start = 5u + ncoords + (has_lod ? 1u : 0u);
        for (size_t k = 5; k < off_start; ++k) {
            args.push_back(gpu_coerce_width(ctx, get_v(inst->operand(k)), 32));
        }
        if (has_off) {
            for (size_t k = off_start; k < expected_ops; ++k) {
                BVNodeId ov = gpu_coerce_width(ctx, get_v(inst->operand(k)), 32);
                if (bv_node(ctx, ov).op != BVOp::Const) {
                    trace.supported = false;
                    trace.error_msg = "spirv_tex_sample*_offset requires constant integer offsets";
                    return true;
                }
                args.push_back(ov);
            }
        }
        const std::string pfx = has_lod ? "spirv_tex_sample_lod_off_"
                              : (has_off ? "spirv_tex_sample_off_" : "spirv_tex_sample_");
        std::vector<BVNodeId> lanes;
        lanes.reserve(4);
        for (uint32_t c = 0; c < 4; ++c) {
            lanes.push_back(env.eval_uf(ctx, pfx + std::to_string(c), args, 32, elem_fl));
        }
        if (inst->result()) composites[inst->result()->id()] = std::move(lanes);
        return true;
    }
    if (sym == "spirv_tex_size" || sym == "spirv_img_size") {
        const bool storage = (sym == "spirv_img_size");
        if (inst->operand_count() != (storage ? 5u : 6u)) {
            trace.supported = false;
            trace.error_msg = "Malformed spirv_tex_size/spirv_img_size arity in GPU MIR tracer";
            return true;
        }
        if (!inst->type().is_vector() || inst->type().vector_lanes() != 4 ||
            inst->type().element_type().is_float() || gpu_type_bv_width(inst->type().element_type()) != 32u) {
            trace.supported = false;
            trace.error_msg = "spirv_tex_size/spirv_img_size result must be i32x4";
            return true;
        }
        uint64_t set_c = 0, bind_c = 0, desc_c = 0;
        if (!extract_const_desc_triple_gfx(ctx,
                                           gpu_coerce_width(ctx, get_v(inst->operand(0)), 32),
                                           gpu_coerce_width(ctx, get_v(inst->operand(1)), 32),
                                           gpu_coerce_width(ctx, get_v(inst->operand(2)), 32),
                                           set_c, bind_c, desc_c)) {
            trace.supported = false;
            trace.error_msg = "spirv_tex_size/spirv_img_size requires constant in-range descriptors";
            return true;
        }
        const BVNode ssn = bv_node(ctx, gpu_coerce_width(ctx, get_v(inst->operand(3)), 32));
        const BVNode sbn = bv_node(ctx, gpu_coerce_width(ctx, get_v(inst->operand(4)), 32));
        if (ssn.op != BVOp::Const || sbn.op != BVOp::Const) {
            trace.supported = false;
            trace.error_msg = "spirv_tex_size/spirv_img_size requires constant sampler binding metadata";
            return true;
        }
        const int32_t sset = static_cast<int32_t>(static_cast<uint32_t>(ssn.imm));
        const int32_t sbind = static_cast<int32_t>(static_cast<uint32_t>(sbn.imm));
        const bool from_comb = (!storage && sset == -1 && sbind == -1);
        const bool valid_sep = (sset == -2 && sbind == -2) ||
                               (storage && sset == -1 && sbind == -1) ||
                               (sset >= 0 && static_cast<uint64_t>(sset) <= kMaxDescSet &&
                                sbind >= 0 && static_cast<uint64_t>(sbind) <= kMaxDescBinding);
        if (!from_comb && !valid_sep) {
            trace.supported = false;
            trace.error_msg = "spirv_tex_size/spirv_img_size has invalid sampler binding metadata";
            return true;
        }
        if ((desc_c & 64ULL) != 0ULL) {
            trace.supported = false;
            trace.error_msg = "spirv_tex_size/spirv_img_size does not support multisampled images";
            return true;
        }
        if (storage && (((desc_c >> 8) & 0xFFULL) == 0ULL || (desc_c & 8ULL) != 0ULL || (desc_c & 3ULL) == 3ULL)) {
            trace.supported = false;
            trace.error_msg = "spirv_img_size requires formatted non-depth non-cube storage image";
            return true;
        }
        const uint32_t dsig = canonical_image_desc_sig_gfx(static_cast<uint32_t>(desc_c), storage);
        const uint32_t n = image_desc_size_count_gfx(static_cast<uint32_t>(desc_c));
        std::vector<BVNodeId> base_args = {
            bv_const(ctx, 32, set_c), bv_const(ctx, 32, bind_c), bv_const(ctx, 32, dsig),
            bv_const(ctx, 32, from_comb ? 1u : 0u)
        };
        if (!storage) base_args.push_back(gpu_coerce_width(ctx, get_v(inst->operand(5)), 32));
        std::vector<BVNodeId> lanes;
        lanes.reserve(4);
        for (uint32_t i = 0; i < 4; ++i) {
            if (i < n) {
                auto args = base_args;
                args.push_back(bv_const(ctx, 32, i));
                lanes.push_back(env.eval_uf(ctx, storage ? "spirv_img_size" : "spirv_tex_size", args, 32, false));
            } else {
                lanes.push_back(bv_const(ctx, 32, 0));
            }
        }
        if (inst->result()) composites[inst->result()->id()] = std::move(lanes);
        return true;
    }
    if (sym == "spirv_tex_levels") {
        if (inst->operand_count() != 5) {
            trace.supported = false;
            trace.error_msg = "Malformed spirv_tex_levels arity in GPU MIR tracer";
            return true;
        }
        uint64_t set_c = 0, bind_c = 0, desc_c = 0;
        if (!extract_const_desc_triple_gfx(ctx,
                                           gpu_coerce_width(ctx, get_v(inst->operand(0)), 32),
                                           gpu_coerce_width(ctx, get_v(inst->operand(1)), 32),
                                           gpu_coerce_width(ctx, get_v(inst->operand(2)), 32),
                                           set_c, bind_c, desc_c)) {
            trace.supported = false;
            trace.error_msg = "spirv_tex_levels requires constant in-range descriptors";
            return true;
        }
        const BVNode ssn = bv_node(ctx, gpu_coerce_width(ctx, get_v(inst->operand(3)), 32));
        const BVNode sbn = bv_node(ctx, gpu_coerce_width(ctx, get_v(inst->operand(4)), 32));
        if (ssn.op != BVOp::Const || sbn.op != BVOp::Const) {
            trace.supported = false;
            trace.error_msg = "spirv_tex_levels requires constant sampler binding metadata";
            return true;
        }
        const int32_t sset = static_cast<int32_t>(static_cast<uint32_t>(ssn.imm));
        const int32_t sbind = static_cast<int32_t>(static_cast<uint32_t>(sbn.imm));
        const bool from_comb = (sset == -1 && sbind == -1);
        const bool valid_sep = (sset == -2 && sbind == -2) ||
                               (sset >= 0 && static_cast<uint64_t>(sset) <= kMaxDescSet &&
                                sbind >= 0 && static_cast<uint64_t>(sbind) <= kMaxDescBinding);
        if (!from_comb && !valid_sep) {
            trace.supported = false;
            trace.error_msg = "spirv_tex_levels has invalid sampler binding metadata";
            return true;
        }
        if ((desc_c & 64ULL) != 0ULL) {
            trace.supported = false;
            trace.error_msg = "spirv_tex_levels does not support multisampled images";
            return true;
        }
        const uint32_t dsig = canonical_image_desc_sig_gfx(static_cast<uint32_t>(desc_c), false);
        out_res = env.eval_uf(
            ctx, "spirv_tex_levels",
            {bv_const(ctx, 32, set_c), bv_const(ctx, 32, bind_c), bv_const(ctx, 32, dsig),
             bv_const(ctx, 32, from_comb ? 1u : 0u)},
            32, false);
        return true;
    }
    return false;
}

namespace spirv_detail {

bool handle_spirv_graphics_op(
    SpirvExecContext& sc,
    SpirvExecState& cur,
    const spirv::Inst& inst,
    uint32_t rw,
    bool is_fl,
    const spirv::TypeInfo* rti,
    BVNodeId& out_res) {
    BVContext& ctx = sc.ctx;
    const spirv::Module& mod = sc.mod;
    GpuSymEnv& env = sc.env;
    SpirvModuleInfo& minfo = sc.minfo;
    GpuExecTrace& trace = sc.trace;

    auto get_v_strict = [&](spirv::Id id, BVNodeId& out) -> bool {
        auto it = cur.vals.find(id);
        if (it == cur.vals.end()) return false;
        out = it->second;
        return true;
    };
    auto collect_coords = [&](spirv::Id cid, std::vector<BVNodeId>& args) -> bool {
        if (auto cit = cur.composites.find(cid); cit != cur.composites.end() && !cit->second.empty()) {
            for (BVNodeId cv : cit->second) args.push_back(gpu_coerce_width(ctx, cv, 32));
            return true;
        }
        BVNodeId v = 0;
        if (!get_v_strict(cid, v)) return false;
        args.push_back(gpu_coerce_width(ctx, v, 32));
        return true;
    };
    auto is_f32_scalar_or_vec = [&](spirv::Id vid, bool allow_vec) -> bool {
        auto tit = minfo.value_types.find(vid);
        if (tit == minfo.value_types.end()) return false;
        const spirv::TypeInfo* vti = mod.type_info(tit->second);
        if (!vti) return false;
        if (vti->op == spv::OpTypeFloat && vti->width == 32u) return true;
        if (allow_vec && vti->op == spv::OpTypeVector) {
            const spirv::TypeInfo* eti = mod.type_info(vti->elem);
            return eti && eti->op == spv::OpTypeFloat && eti->width == 32u;
        }
        return false;
    };
    auto extract_const_offsets = [&](spirv::Id oid, uint32_t space, std::vector<BVNodeId>& out_args) -> bool {
        if (!minfo.const_ids.count(oid)) return false;
        auto tit = minfo.value_types.find(oid);
        if (tit == minfo.value_types.end()) return false;
        if (space == 1u) {
            if (!minfo.signed_i32_types.count(tit->second)) return false;
        } else {
            const spirv::TypeInfo* vti = mod.type_info(tit->second);
            if (!vti || vti->op != spv::OpTypeVector || vti->width != space ||
                !minfo.signed_i32_types.count(vti->elem)) {
                return false;
            }
        }
        std::vector<BVNodeId> offs;
        if (!collect_coords(oid, offs) || offs.size() != space) return false;
        for (BVNodeId ov : offs) {
            if (bv_node(ctx, ov).op != BVOp::Const) return false;
            out_args.push_back(ov);
        }
        return true;
    };

    if (inst.op == spv::OpDemoteToHelperInvocation) {
        if (env.stage != GpuShaderStage::Fragment || !inst.operands.empty()) {
            trace.supported = false;
            trace.error_msg = "Malformed or non-fragment OpDemoteToHelperInvocation in SPIR-V tracer";
            return false;
        }
        trace.global_stores.push_back({cur.cond, bv_const(ctx, 64, kStageDemoteAddr), 4, bv_const(ctx, 32, 1)});
        cur.demoted = bv_true(ctx);
        return true;
    }
    if (inst.op == spv::OpIsHelperInvocationEXT) {
        if (env.stage != GpuShaderStage::Fragment || !inst.operands.empty() || rw != 1u) {
            trace.supported = false;
            trace.error_msg = "Malformed or non-fragment OpIsHelperInvocationEXT in SPIR-V tracer";
            return false;
        }
        BVNodeId init_h = env.eval_uf(ctx, "spirv_initial_helper", {}, 1, false);
        const BVNode dn = bv_node(ctx, cur.demoted);
        out_res = (dn.op == BVOp::Const && dn.imm == 0) ? init_h : bv_bin(ctx, BVOp::Or, 1, cur.demoted, init_h);
        return true;
    }
    if (inst.op == spv::OpDPdx || inst.op == spv::OpDPdy || inst.op == spv::OpFwidth) {
        BVNodeId arg = 0;
        if (env.stage != GpuShaderStage::Fragment || inst.operands.size() != 1 || rw != 32u || !is_fl ||
            (rti && rti->op != spv::OpTypeFloat) || !get_v_strict(inst.operands[0].value, arg)) {
            trace.supported = false;
            trace.error_msg = "Unsupported, malformed, or non-fragment SPIR-V screen-space derivative op";
            return false;
        }
        const char* uf = (inst.op == spv::OpDPdx) ? "spirv_dpdx"
                       : (inst.op == spv::OpDPdy) ? "spirv_dpdy" : "spirv_fwidth";
        out_res = env.eval_uf(ctx, uf, {gpu_coerce_width(ctx, arg, 32)}, 32, true);
        return true;
    }
    if (inst.op == spv::OpImageSampleImplicitLod ||
        (inst.op == spv::OpImageSampleExplicitLod && inst.operands.size() == 5)) {
        const bool is_explicit = (inst.op == spv::OpImageSampleExplicitLod);
        if (!is_explicit && env.stage != GpuShaderStage::Fragment) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpImageSampleImplicitLod is only valid in Fragment stage";
            return false;
        }
        if (inst.operands.size() < 2 || !cur.img_refs.count(inst.operands[0].value)) {
            trace.supported = false;
            trace.error_msg = "Malformed or unresolved sampled image in SPIR-V OpImageSample*";
            return false;
        }
        const bool has_off = is_explicit ? true : (inst.operands.size() == 4);
        if (is_explicit) {
            const uint32_t want_mask = static_cast<uint32_t>(spv::ImageOperandsLodMask) |
                                       static_cast<uint32_t>(spv::ImageOperandsConstOffsetMask);
            if (inst.operands[2].value != want_mask) {
                trace.supported = false;
                trace.error_msg = "Unsupported ImageOperands mask in 5-operand SPIR-V OpImageSampleExplicitLod";
                return false;
            }
        } else {
            if (inst.operands.size() != 2 &&
                !(inst.operands.size() == 4 &&
                  inst.operands[2].value == static_cast<uint32_t>(spv::ImageOperandsConstOffsetMask))) {
                trace.supported = false;
                trace.error_msg = "Unsupported operand layout in SPIR-V OpImageSampleImplicitLod";
                return false;
            }
        }
        if (!rti || rti->op != spv::OpTypeVector || rti->width != 4 || spirv_type_width(mod, rti->elem) != 32u) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpImageSample* result must be a 4x32-bit vector";
            return false;
        }
        const auto& img = cur.img_refs[inst.operands[0].value];
        if (img.sampled != 1u || !img.is_combined || (img.desc_sig & 8u) != 0u || (img.desc_sig & 64u) != 0u) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpImageSample* requires a non-depth/non-MS combined sampled image";
            return false;
        }
        const uint32_t dim = img.desc_sig & 3u;
        const bool arrayed = (img.desc_sig & 4u) != 0u;
        if (has_off && dim == 3u) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpImageSample* with ConstOffset does not support cube images";
            return false;
        }
        const spirv::Id coord_id = inst.operands[1].value;
        std::vector<BVNodeId> coords;
        if (!is_f32_scalar_or_vec(coord_id, true) || !collect_coords(coord_id, coords) ||
            coords.size() != img.n_coords) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpImageSample* requires resolved f32 coords matching image dimension";
            return false;
        }
        bool elem_fl = is_fl;
        spirv_type_width(mod, rti->elem, &elem_fl);
        if (elem_fl != ((img.desc_sig & 0x30u) == 0u)) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpImageSample* result scalar kind mismatches image type";
            return false;
        }
        std::vector<BVNodeId> args = {
            bv_const(ctx, 32, img.set), bv_const(ctx, 32, img.binding), bv_const(ctx, 32, img.desc_sig),
            bv_const(ctx, 32, static_cast<uint32_t>(img.sampler_set)),
            bv_const(ctx, 32, static_cast<uint32_t>(img.sampler_binding))
        };
        for (BVNodeId c : coords) args.push_back(c);
        if (is_explicit) {
            BVNodeId lod_v = 0;
            if (!is_f32_scalar_or_vec(inst.operands[3].value, false) ||
                !get_v_strict(inst.operands[3].value, lod_v)) {
                trace.supported = false;
                trace.error_msg = "SPIR-V OpImageSampleExplicitLod requires resolved f32 lod";
                return false;
            }
            args.push_back(gpu_coerce_width(ctx, lod_v, 32));
        }
        if (has_off) {
            const uint32_t space = img.n_coords - (arrayed ? 1u : 0u);
            const spirv::Id off_id = is_explicit ? inst.operands[4].value : inst.operands[3].value;
            if (!extract_const_offsets(off_id, space, args)) {
                trace.supported = false;
                trace.error_msg = "SPIR-V OpImageSample* ConstOffset must be constant integer vector matching dim";
                return false;
            }
        }
        const std::string pfx = is_explicit ? "spirv_tex_sample_lod_off_"
                              : (has_off ? "spirv_tex_sample_off_" : "spirv_tex_sample_");
        std::vector<BVNodeId> lanes;
        lanes.reserve(4);
        for (uint32_t c = 0; c < 4; ++c) {
            lanes.push_back(env.eval_uf(ctx, pfx + std::to_string(c), args, 32, elem_fl));
        }
        cur.composites[inst.result] = std::move(lanes);
        return true;
    }
    if (inst.op == spv::OpImageQuerySizeLod || inst.op == spv::OpImageQuerySize) {
        const bool storage = (inst.op == spv::OpImageQuerySize);
        if (inst.operands.size() != (storage ? 1u : 2u) || !cur.img_refs.count(inst.operands[0].value)) {
            trace.supported = false;
            trace.error_msg = "Unresolved image in SPIR-V OpImageQuerySize*";
            return false;
        }
        const auto& img = cur.img_refs[inst.operands[0].value];
        if (img.is_combined || img.sampled != (storage ? 2u : 1u) || (img.desc_sig & 64u) != 0u) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpImageQuerySize* image kind mismatch or multisampled";
            return false;
        }
        const uint32_t n = image_desc_size_count_gfx(img.desc_sig);
        std::vector<BVNodeId> base_args = {
            bv_const(ctx, 32, img.set), bv_const(ctx, 32, img.binding), bv_const(ctx, 32, img.desc_sig),
            bv_const(ctx, 32, (!storage && img.from_combined) ? 1u : 0u)
        };
        if (!storage) {
            BVNodeId lod_v = 0;
            auto ltit = minfo.value_types.find(inst.operands[1].value);
            const spirv::TypeInfo* lti = (ltit != minfo.value_types.end()) ? mod.type_info(ltit->second) : nullptr;
            if (!lti || lti->op != spv::OpTypeInt || lti->width != 32u ||
                !get_v_strict(inst.operands[1].value, lod_v)) {
                trace.supported = false;
                trace.error_msg = "Unresolved or non-int32 lod in SPIR-V OpImageQuerySizeLod";
                return false;
            }
            base_args.push_back(gpu_coerce_width(ctx, lod_v, 32));
        }
        const char* uf = storage ? "spirv_img_size" : "spirv_tex_size";
        if (n == 1u) {
            if (!rti || rti->op != spv::OpTypeInt || rti->width != 32u) {
                trace.supported = false;
                trace.error_msg = "1D SPIR-V OpImageQuerySize* must return 32-bit int";
                return false;
            }
            base_args.push_back(bv_const(ctx, 32, 0));
            out_res = env.eval_uf(ctx, uf, base_args, 32, false);
        } else {
            const spirv::TypeInfo* eti = (rti && rti->op == spv::OpTypeVector) ? mod.type_info(rti->elem) : nullptr;
            if (!rti || rti->op != spv::OpTypeVector || rti->width != n ||
                !eti || eti->op != spv::OpTypeInt || eti->width != 32u) {
                trace.supported = false;
                trace.error_msg = "Multi-dim SPIR-V OpImageQuerySize* must return int32 vector matching dim";
                return false;
            }
            std::vector<BVNodeId> lanes;
            lanes.reserve(n);
            for (uint32_t i = 0; i < n; ++i) {
                auto args = base_args;
                args.push_back(bv_const(ctx, 32, i));
                lanes.push_back(env.eval_uf(ctx, uf, args, 32, false));
            }
            cur.composites[inst.result] = std::move(lanes);
        }
        return true;
    }
    if (inst.op == spv::OpImageQueryLevels) {
        if (inst.operands.size() != 1 || !cur.img_refs.count(inst.operands[0].value) ||
            !rti || rti->op != spv::OpTypeInt || rti->width != 32u) {
            trace.supported = false;
            trace.error_msg = "Malformed or unresolved SPIR-V OpImageQueryLevels";
            return false;
        }
        const auto& img = cur.img_refs[inst.operands[0].value];
        if (img.is_combined || img.sampled != 1u || (img.desc_sig & 64u) != 0u) {
            trace.supported = false;
            trace.error_msg = "SPIR-V OpImageQueryLevels requires an unwrapped non-MS sampled image";
            return false;
        }
        out_res = env.eval_uf(
            ctx, "spirv_tex_levels",
            {bv_const(ctx, 32, img.set), bv_const(ctx, 32, img.binding), bv_const(ctx, 32, img.desc_sig),
             bv_const(ctx, 32, img.from_combined ? 1u : 0u)},
            32, false);
        return true;
    }
    return false;
}

} // namespace spirv_detail

} // namespace brass::verify
