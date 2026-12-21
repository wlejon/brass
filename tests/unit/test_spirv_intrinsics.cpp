// SPIR-V intrinsics: every entry of the SpirvISel table has a signature row
// below (the coverage test fails for names it does not know) and lowers to
// a module spirv-val accepts; every PTX intrinsic is either in the SPIR-V
// table or on the unsupported list, and each unsupported one throws with its
// reason. spirv-dis checks the opcode each family lowers to, and the
// KernelBuilder warp/block reductions validate as whole kernels.

#include "spirv_test_support.hpp"

#include <brass/target/ptx/ptx_isel.hpp>

#include <map>

using namespace brass;
using brass::codegen::KernelBuilder;
using brass::spirv::SpirvISel;
using namespace spvtest;

namespace {

enum class Sig {
    void_i32, void_i64, f32_f32, f32f32_f32, f32x3_f32, f64_f64, i32_f32, i64_f32, f32_i32, f32_f64, f64_f32,
    shfl_f32, shfl_i32, shfl_sync_f32, bar, bar_id, atom_f32, atom_i32, atom_i64, atom_cas_i32, atom_cas_i64,
    atom_shared_f32, atom_shared_i32, atom_shared_cas_i32,
    i32i32_i64, i32i32_i32, i32x3_i32, shared_alloc,
    shared_ld, shared_ldx, shared_st, shared_stx, // element type from the name's suffix
    shared_alloc_v4, shared_ldx_v4, shared_stx_v4, shared_ldf_v4,
    shared_alloc_u16, shared_ldx_u16, shared_stx_u16,
    f32i32_f32, f32f32_i32,
    coop_alloc_a, coop_alloc_b, coop_alloc_acc, coop_fill,
    coop_load_a, coop_load_b, coop_load_acc, coop_mma, coop_store_acc, coop_scale, coop_add,
    coop_acc_len, coop_get_acc, coop_set_acc,
    load_narrow, store_narrow,
    ldg_f32, ldg_i32, ldg_i64, ldg_f32x4, ldg_i32x4,
    // textures and images (a 2D image unless named; KernelBuilder::ImageRef)
    tex_sample, tex_sample_lod, tex_sample_grad, tex_sample_offset, tex_sample_lod_offset, tex_sample_grad_offset,
    tex_compare, tex_compare_lod, tex_fetch, tex_gather, tex_size, tex_levels, img_load, img_store, img_size,
    vert_i32, vert_pos, frag_f32, frag_v4, stage_in, stage_out, frag_depth, buf_load, buf_store, buf_len,
    buf_atom_i32, buf_atom_f32, buf_atom_cas_i32, buf_atom_i64, buf_atom_cas_i64,
    frag_f32_f32, frag_i32, frag_void, i32_i32,
    mat_times_vec, vec_times_mat, mat_times_mat,
    rq_alloc, rq_init, rq_void, rq_i32, rq_gen, rq_get_i32, rq_get_f32, rq_get_v4, rq_get_mat_col,
};

const std::map<std::string, Sig>& signatures() {
    static const std::map<std::string, Sig> kSigs = {
        {"ptx_tid_x", Sig::void_i32}, {"ptx_tid_y", Sig::void_i32}, {"ptx_tid_z", Sig::void_i32},
        {"ptx_ctaid_x", Sig::void_i32}, {"ptx_ctaid_y", Sig::void_i32}, {"ptx_ctaid_z", Sig::void_i32},
        {"ptx_ntid_x", Sig::void_i32}, {"ptx_ntid_y", Sig::void_i32}, {"ptx_ntid_z", Sig::void_i32},
        {"ptx_nctaid_x", Sig::void_i32}, {"ptx_nctaid_y", Sig::void_i32}, {"ptx_nctaid_z", Sig::void_i32},
        {"ptx_laneid", Sig::void_i32}, {"ptx_lane_id", Sig::void_i32},
        {"ptx_subgroup_id", Sig::void_i32},
        {"ptx_global_tid_x", Sig::void_i32}, {"ptx_global_id_x", Sig::void_i32},
        {"ptx_clock", Sig::void_i32}, {"ptx_clock64", Sig::void_i64},

        {"rsqrtf", Sig::f32_f32}, {"rsqrt", Sig::f32_f32}, {"ptx_rsqrt", Sig::f32_f32},
        {"sqrtf", Sig::f32_f32}, {"sqrt", Sig::f32_f32}, {"ptx_sqrt", Sig::f32_f32},
        {"sinf", Sig::f32_f32}, {"sin", Sig::f32_f32}, {"ptx_sin", Sig::f32_f32},
        {"cosf", Sig::f32_f32}, {"cos", Sig::f32_f32}, {"ptx_cos", Sig::f32_f32},
        {"ex2f", Sig::f32_f32}, {"ex2", Sig::f32_f32}, {"ptx_ex2", Sig::f32_f32},
        {"lg2f", Sig::f32_f32}, {"ptx_lg2", Sig::f32_f32},
        {"ptx_rcp", Sig::f32_f32}, {"ptx_rcp_approx", Sig::f32_f32},
        {"expf", Sig::f32_f32}, {"exp", Sig::f32_f32}, {"ptx_exp", Sig::f32_f32},
        {"logf", Sig::f32_f32}, {"log", Sig::f32_f32}, {"ptx_log", Sig::f32_f32},
        {"ptx_sqrt_rn", Sig::f64_f64},
        {"fabsf", Sig::f32_f32}, {"fabs", Sig::f64_f64}, {"ptx_fabs", Sig::f32_f32},
        {"fminf", Sig::f32f32_f32}, {"fmin", Sig::f32f32_f32}, {"ptx_fmin", Sig::f32f32_f32},
        {"fmaxf", Sig::f32f32_f32}, {"fmax", Sig::f32f32_f32}, {"ptx_fmax", Sig::f32f32_f32},
        {"tanhf", Sig::f32_f32}, {"ptx_tanh", Sig::f32_f32},
        {"signf", Sig::f32_f32}, {"ptx_sign", Sig::f32_f32},
        {"fractf", Sig::f32_f32}, {"ptx_fract", Sig::f32_f32},
        {"stepf", Sig::f32f32_f32}, {"ptx_step", Sig::f32f32_f32},
        {"clampf", Sig::f32x3_f32}, {"ptx_clamp", Sig::f32x3_f32},
        {"mixf", Sig::f32x3_f32}, {"ptx_mix", Sig::f32x3_f32},
        {"smoothstepf", Sig::f32x3_f32}, {"ptx_smoothstep", Sig::f32x3_f32},
        {"ptx_div_approx", Sig::f32f32_f32},

        {"i32_to_f32", Sig::i32_f32}, {"ptx_i32_to_f32", Sig::i32_f32}, {"ptx_u32_to_f32", Sig::i32_f32},
        {"ptx_u64_to_f32", Sig::i64_f32}, {"ptx_i64_to_f32", Sig::i64_f32},
        {"ptx_f32_to_i32", Sig::f32_i32}, {"ptx_f32_to_u32", Sig::f32_i32},
        {"ptx_f16_to_f32", Sig::i32_f32}, {"ptx_f16_hi_to_f32", Sig::i32_f32},
        {"ptx_f32_to_f16", Sig::f32_i32}, {"ptx_pack_f16x2", Sig::f32f32_i32},
        {"ptx_f32_to_bf16", Sig::f32_i32}, {"ptx_bf16_to_f32", Sig::i32_f32},
        {"ptx_ldexp_f32", Sig::f32i32_f32},
        {"ptx_sdot4", Sig::i32x3_i32},
        {"ptx_f32_to_f64", Sig::f32_f64}, {"ptx_f64_to_f32", Sig::f64_f32},

        {"bar.sync", Sig::bar}, {"ptx_sync", Sig::bar}, {"ptx_bar_sync", Sig::bar_id},
        {"ptx_subgroup_barrier", Sig::bar},

        {"ptx_shfl_down_sync_f32", Sig::shfl_sync_f32}, {"shfl_down_sync_f32", Sig::shfl_sync_f32},
        {"ptx_shfl_down_f32", Sig::shfl_f32}, {"ptx_shfl_up_f32", Sig::shfl_f32},
        {"ptx_shfl_bfly_f32", Sig::shfl_f32}, {"ptx_shfl_xor_f32", Sig::shfl_f32}, {"ptx_shfl_idx_f32", Sig::shfl_f32},
        {"ptx_shfl_down_i32", Sig::shfl_i32}, {"ptx_shfl_up_i32", Sig::shfl_i32},
        {"ptx_shfl_bfly_i32", Sig::shfl_i32}, {"ptx_shfl_xor_i32", Sig::shfl_i32}, {"ptx_shfl_idx_i32", Sig::shfl_i32},

        {"ptx_atom_add_f32", Sig::atom_f32}, {"ptx_atom_add_i32", Sig::atom_i32}, {"ptx_atom_add_u32", Sig::atom_i32},
        {"ptx_atom_add_i64", Sig::atom_i64}, {"ptx_atom_min_i32", Sig::atom_i32}, {"ptx_atom_min_u32", Sig::atom_i32},
        {"ptx_atom_max_i32", Sig::atom_i32}, {"ptx_atom_max_u32", Sig::atom_i32},
        {"ptx_atom_exch_i32", Sig::atom_i32}, {"ptx_atom_exch_u32", Sig::atom_i32}, {"ptx_atom_exch_f32", Sig::atom_f32},
        {"ptx_atom_and_i32", Sig::atom_i32}, {"ptx_atom_and_u32", Sig::atom_i32},
        {"ptx_atom_or_i32", Sig::atom_i32}, {"ptx_atom_or_u32", Sig::atom_i32},
        {"ptx_atom_xor_i32", Sig::atom_i32}, {"ptx_atom_xor_u32", Sig::atom_i32},
        {"ptx_atom_cas_i32", Sig::atom_cas_i32}, {"ptx_atom_cas_u32", Sig::atom_cas_i32},
        {"ptx_atom_min_i64", Sig::atom_i64}, {"ptx_atom_min_u64", Sig::atom_i64},
        {"ptx_atom_max_i64", Sig::atom_i64}, {"ptx_atom_max_u64", Sig::atom_i64},
        {"ptx_atom_exch_i64", Sig::atom_i64}, {"ptx_atom_and_i64", Sig::atom_i64},
        {"ptx_atom_or_i64", Sig::atom_i64}, {"ptx_atom_xor_i64", Sig::atom_i64},
        {"ptx_atom_cas_i64", Sig::atom_cas_i64},
        {"ptx_atom_shared_add_f32", Sig::atom_shared_f32}, {"ptx_atom_shared_add_i32", Sig::atom_shared_i32},
        {"ptx_atom_shared_add_u32", Sig::atom_shared_i32},
        {"ptx_atom_shared_min_i32", Sig::atom_shared_i32}, {"ptx_atom_shared_min_u32", Sig::atom_shared_i32},
        {"ptx_atom_shared_max_i32", Sig::atom_shared_i32}, {"ptx_atom_shared_max_u32", Sig::atom_shared_i32},
        {"ptx_atom_shared_exch_i32", Sig::atom_shared_i32}, {"ptx_atom_shared_exch_u32", Sig::atom_shared_i32},
        {"ptx_atom_shared_exch_f32", Sig::atom_shared_f32},
        {"ptx_atom_shared_and_i32", Sig::atom_shared_i32}, {"ptx_atom_shared_and_u32", Sig::atom_shared_i32},
        {"ptx_atom_shared_or_i32", Sig::atom_shared_i32}, {"ptx_atom_shared_or_u32", Sig::atom_shared_i32},
        {"ptx_atom_shared_xor_i32", Sig::atom_shared_i32}, {"ptx_atom_shared_xor_u32", Sig::atom_shared_i32},
        {"ptx_atom_shared_cas_i32", Sig::atom_shared_cas_i32}, {"ptx_atom_shared_cas_u32", Sig::atom_shared_cas_i32},

        {"ptx_mul_wide_u32", Sig::i32i32_i64}, {"ptx_mul_wide_s32", Sig::i32i32_i64},
        {"ptx_mul_hi_u32", Sig::i32i32_i32}, {"ptx_mad_lo_u32", Sig::i32x3_i32},

        {"ptx_shared_alloc_f32", Sig::shared_alloc}, {"ptx_shared_alloc_i32", Sig::shared_alloc},
        {"ptx_shared_alloc_f64", Sig::shared_alloc}, {"ptx_shared_alloc_i64", Sig::shared_alloc},
        {"ptx_shared_load_f32", Sig::shared_ld}, {"ptx_shared_load_i32", Sig::shared_ld},
        {"ptx_shared_load_f64", Sig::shared_ld}, {"ptx_shared_load_i64", Sig::shared_ld},
        {"ptx_shared_load_f32_indexed", Sig::shared_ldx}, {"ptx_shared_load_i32_indexed", Sig::shared_ldx},
        {"ptx_shared_load_f64_indexed", Sig::shared_ldx}, {"ptx_shared_load_i64_indexed", Sig::shared_ldx},
        {"ptx_shared_store_f32", Sig::shared_st}, {"ptx_shared_store_i32", Sig::shared_st},
        {"ptx_shared_store_f64", Sig::shared_st}, {"ptx_shared_store_i64", Sig::shared_st},
        {"ptx_shared_store_f32_indexed", Sig::shared_stx}, {"ptx_shared_store_i32_indexed", Sig::shared_stx},
        {"ptx_shared_store_f64_indexed", Sig::shared_stx}, {"ptx_shared_store_i64_indexed", Sig::shared_stx},
        {"ptx_shared_alloc_i32x4", Sig::shared_alloc_v4},
        {"ptx_shared_load_i32x4_indexed", Sig::shared_ldx_v4},
        {"ptx_shared_store_i32x4_indexed", Sig::shared_stx_v4},
        {"ptx_shared_load_f32_from_v4", Sig::shared_ldf_v4},
        {"ptx_shared_alloc_u16", Sig::shared_alloc_u16},
        {"ptx_shared_load_u16_indexed", Sig::shared_ldx_u16},
        {"ptx_shared_store_u16_indexed", Sig::shared_stx_u16},
        {"ptx_coop_alloc_a", Sig::coop_alloc_a},
        {"ptx_coop_alloc_b", Sig::coop_alloc_b},
        {"ptx_coop_alloc_acc", Sig::coop_alloc_acc},
        {"ptx_coop_fill_acc", Sig::coop_fill},
        {"ptx_coop_load_a", Sig::coop_load_a},
        {"ptx_coop_load_b", Sig::coop_load_b},
        {"ptx_coop_load_acc", Sig::coop_load_acc},
        {"ptx_coop_mma", Sig::coop_mma},
        {"ptx_coop_store_acc", Sig::coop_store_acc},
        {"ptx_coop_scale_acc", Sig::coop_scale},
        {"ptx_coop_add_acc", Sig::coop_add},
        {"ptx_coop_acc_len", Sig::coop_acc_len},
        {"ptx_coop_get_acc", Sig::coop_get_acc},
        {"ptx_coop_set_acc", Sig::coop_set_acc},

        {"ptx_load_u8", Sig::load_narrow}, {"ptx_load_s8", Sig::load_narrow},
        {"ptx_load_u16", Sig::load_narrow}, {"ptx_load_s16", Sig::load_narrow},
        {"ptx_store_u8", Sig::store_narrow}, {"ptx_store_u16", Sig::store_narrow},
        {"ptx_ldg_f32", Sig::ldg_f32}, {"ptx_ldg_i32", Sig::ldg_i32}, {"ptx_ldg_i64", Sig::ldg_i64},
        {"ptx_ldg_f32x4", Sig::ldg_f32x4}, {"ptx_ldg_i32x4", Sig::ldg_i32x4},

        {"tanf", Sig::f32_f32}, {"tan", Sig::f32_f32}, {"ptx_tan", Sig::f32_f32}, {"asinf", Sig::f32_f32}, {"acosf", Sig::f32_f32}, {"atanf", Sig::f32_f32},
        {"sinhf", Sig::f32_f32}, {"coshf", Sig::f32_f32}, {"atan2f", Sig::f32f32_f32}, {"powf", Sig::f32f32_f32},

        {"spirv_tex_sample", Sig::tex_sample},
        {"spirv_tex_sample_lod", Sig::tex_sample_lod},
        {"spirv_tex_sample_grad", Sig::tex_sample_grad},
        {"spirv_tex_sample_offset", Sig::tex_sample_offset},
        {"spirv_tex_sample_lod_offset", Sig::tex_sample_lod_offset},
        {"spirv_tex_sample_grad_offset", Sig::tex_sample_grad_offset},
        {"spirv_tex_sample_compare", Sig::tex_compare},
        {"spirv_tex_sample_compare_lod", Sig::tex_compare_lod},
        {"spirv_tex_fetch", Sig::tex_fetch},
        {"spirv_tex_gather", Sig::tex_gather},
        {"spirv_tex_size", Sig::tex_size},
        {"spirv_tex_levels", Sig::tex_levels},
        {"spirv_img_load", Sig::img_load},
        {"spirv_img_store", Sig::img_store},
        {"spirv_img_size", Sig::img_size},

        {"spirv_vertex_index", Sig::vert_i32},
        {"spirv_instance_index", Sig::vert_i32},
        {"spirv_set_vertex_position", Sig::vert_pos},
        {"spirv_frag_coord_x", Sig::frag_f32},
        {"spirv_frag_coord_y", Sig::frag_f32},
        {"spirv_frag_coord_z", Sig::frag_f32},
        {"spirv_frag_coord_w", Sig::frag_f32},
        {"spirv_frag_coord_vec4", Sig::frag_v4},
        {"spirv_stage_in", Sig::stage_in},
        {"spirv_stage_out", Sig::stage_out},
        {"spirv_set_frag_depth", Sig::frag_depth},
        {"spirv_set_frag_depth_less", Sig::frag_depth},
        {"spirv_buffer_load", Sig::buf_load},
        {"spirv_buffer_store", Sig::buf_store},
        {"spirv_buffer_length", Sig::buf_len},
        {"spirv_buffer_atomic_add_i32", Sig::buf_atom_i32}, {"spirv_buffer_atomic_add_u32", Sig::buf_atom_i32},
        {"spirv_buffer_atomic_min_i32", Sig::buf_atom_i32}, {"spirv_buffer_atomic_min_u32", Sig::buf_atom_i32},
        {"spirv_buffer_atomic_max_i32", Sig::buf_atom_i32}, {"spirv_buffer_atomic_max_u32", Sig::buf_atom_i32},
        {"spirv_buffer_atomic_exch_i32", Sig::buf_atom_i32}, {"spirv_buffer_atomic_exch_u32", Sig::buf_atom_i32},
        {"spirv_buffer_atomic_exch_f32", Sig::buf_atom_f32},
        {"spirv_buffer_atomic_and_i32", Sig::buf_atom_i32}, {"spirv_buffer_atomic_and_u32", Sig::buf_atom_i32},
        {"spirv_buffer_atomic_or_i32", Sig::buf_atom_i32}, {"spirv_buffer_atomic_or_u32", Sig::buf_atom_i32},
        {"spirv_buffer_atomic_xor_i32", Sig::buf_atom_i32}, {"spirv_buffer_atomic_xor_u32", Sig::buf_atom_i32},
        {"spirv_buffer_atomic_cas_i32", Sig::buf_atom_cas_i32}, {"spirv_buffer_atomic_cas_u32", Sig::buf_atom_cas_i32},
        {"spirv_buffer_atomic_add_i64", Sig::buf_atom_i64}, {"spirv_buffer_atomic_min_i64", Sig::buf_atom_i64},
        {"spirv_buffer_atomic_min_u64", Sig::buf_atom_i64}, {"spirv_buffer_atomic_max_i64", Sig::buf_atom_i64},
        {"spirv_buffer_atomic_max_u64", Sig::buf_atom_i64}, {"spirv_buffer_atomic_exch_i64", Sig::buf_atom_i64},
        {"spirv_buffer_atomic_and_i64", Sig::buf_atom_i64}, {"spirv_buffer_atomic_or_i64", Sig::buf_atom_i64},
        {"spirv_buffer_atomic_xor_i64", Sig::buf_atom_i64}, {"spirv_buffer_atomic_cas_i64", Sig::buf_atom_cas_i64},
        {"spirv_front_facing", Sig::frag_i32}, {"spirv_is_helper_invocation", Sig::frag_i32}, {"spirv_demote_to_helper", Sig::frag_void},
        {"spirv_subgroup_all", Sig::i32_i32}, {"spirv_subgroup_any", Sig::i32_i32},
        {"spirv_dpdx_f32", Sig::frag_f32_f32}, {"spirv_dpdy_f32", Sig::frag_f32_f32},
        {"spirv_fwidth_f32", Sig::frag_f32_f32},
        {"spirv_matrix_times_vector", Sig::mat_times_vec},
        {"spirv_vector_times_matrix", Sig::vec_times_mat},
        {"spirv_matrix_times_matrix", Sig::mat_times_mat},

        {"spirv_subgroup_add_f32", Sig::f32_f32}, {"spirv_subgroup_add_i32", Sig::i32_i32},
        {"spirv_subgroup_min_f32", Sig::f32_f32}, {"spirv_subgroup_min_i32", Sig::i32_i32},
        {"spirv_subgroup_max_f32", Sig::f32_f32}, {"spirv_subgroup_max_i32", Sig::i32_i32},
        {"spirv_subgroup_broadcast_first_f32", Sig::f32_f32},
        {"spirv_subgroup_broadcast_first_i32", Sig::i32_i32},
        {"spirv_subgroup_size", Sig::void_i32}, {"spirv_subgroup_local_id", Sig::void_i32},

        {"spirv_rq_alloc", Sig::rq_alloc},
        {"spirv_rq_init", Sig::rq_init},
        {"spirv_rq_proceed", Sig::rq_i32},
        {"spirv_rq_terminate", Sig::rq_void},
        {"spirv_rq_confirm", Sig::rq_void},
        {"spirv_rq_generate", Sig::rq_gen},
        {"spirv_rq_type", Sig::rq_get_i32},
        {"spirv_rq_t", Sig::rq_get_f32},
        {"spirv_rq_instance_custom_index", Sig::rq_get_i32},
        {"spirv_rq_instance_id", Sig::rq_get_i32},
        {"spirv_rq_geometry_index", Sig::rq_get_i32},
        {"spirv_rq_primitive_index", Sig::rq_get_i32},
        {"spirv_rq_barycentrics", Sig::rq_get_v4},
        {"spirv_rq_front_face", Sig::rq_get_i32},
        {"spirv_rq_candidate_aabb_opaque", Sig::rq_i32},
        {"spirv_rq_object_ray_origin", Sig::rq_get_v4},
        {"spirv_rq_object_ray_direction", Sig::rq_get_v4},
        {"spirv_rq_object_to_world_col", Sig::rq_get_mat_col},
        {"spirv_rq_world_to_object_col", Sig::rq_get_mat_col},
    };
    return kSigs;
}

// Element type named by a shared intrinsic ("..._f32", "..._i64_indexed", ...).
Type shared_type(const std::string& name) {
    if (has(name, "_f64")) return Type::f64();
    if (has(name, "_i64")) return Type::i64();
    if (has(name, "_i32")) return Type::i32();
    return Type::f32();
}

// A kernel (i32 i, f32 x, f64 d, i64 l, ptr p) that calls `name` per its
// signature and stores any result through p. Shared arrays match the
// accessed element type (Workgroup arrays are typed on SPIR-V).
Function* build(Module& mod, const std::string& name, Sig sig) {
    Function* f = mod.create_function("intrin", Type::void_type(),
                                      {Type::i32(), Type::f32(), Type::f64(), Type::i64(), Type::ptr()});
    Builder b(mod);
    b.set_function(f);
    BasicBlock* e = b.append_block("entry");
    b.position_at_end(e);
    Value* i = b.add_block_param(e, Type::i32());
    Value* x = b.add_block_param(e, Type::f32());
    Value* d = b.add_block_param(e, Type::f64());
    Value* l = b.add_block_param(e, Type::i64());
    Value* p = b.add_block_param(e, Type::ptr());
    Value* c8 = b.build_iconst_i32(8);
    auto alloc = [&](Type t) {
        const char* n = t == Type::f64() ? "ptx_shared_alloc_f64" : t == Type::i64() ? "ptx_shared_alloc_i64"
                      : t == Type::i32() ? "ptx_shared_alloc_i32" : "ptx_shared_alloc_f32";
        return b.build_call(n, Type::ptr(), {b.build_iconst_i32(64)});
    };
    // A texture or image call's operands: the image (set 0, binding 0) of
    // packed description `desc`, its sampler (set 0, binding `sampler`; -1
    // combined), then `rest`.
    Value* c1 = b.build_iconst_i32(1);
    Value* cm1 = b.build_iconst_i32(-1);
    auto img = [&](int32_t desc, std::vector<Value*> rest, int32_t sampler = -1) {
        std::vector<Value*> ops = {b.build_iconst_i32(0), b.build_iconst_i32(0), b.build_iconst_i32(desc),
                                   b.build_iconst_i32(sampler < 0 ? -1 : 0), b.build_iconst_i32(sampler)};
        ops.insert(ops.end(), rest.begin(), rest.end());
        return ops;
    };
    Type st = shared_type(name);
    Value* sval = st == Type::f64() ? d : st == Type::i64() ? l : st == Type::i32() ? i : x;

    Value* r = nullptr;
    switch (sig) {
        case Sig::void_i32: r = b.build_call(name, Type::i32()); break;
        case Sig::void_i64: r = b.build_call(name, Type::i64()); break;
        case Sig::f32_f32: r = b.build_call(name, Type::f32(), {x}); break;
        case Sig::f32f32_f32: r = b.build_call(name, Type::f32(), {x, x}); break;
        case Sig::f32x3_f32: r = b.build_call(name, Type::f32(), {x, x, x}); break;
        case Sig::f64_f64: r = b.build_call(name, Type::f64(), {d}); break;
        case Sig::i32_f32: r = b.build_call(name, Type::f32(), {i}); break;
        case Sig::i64_f32: r = b.build_call(name, Type::f32(), {l}); break;
        case Sig::f32_i32: r = b.build_call(name, Type::i32(), {x}); break;
        case Sig::f32_f64: r = b.build_call(name, Type::f64(), {x}); break;
        case Sig::f64_f32: r = b.build_call(name, Type::f32(), {d}); break;
        case Sig::shfl_f32: r = b.build_call(name, Type::f32(), {x, i}); break;  // register delta
        case Sig::shfl_i32: r = b.build_call(name, Type::i32(), {i, b.build_iconst_i32(4)}); break;
        case Sig::shfl_sync_f32: r = b.build_call(name, Type::f32(), {i, x, i}); break;
        case Sig::bar: b.build_call(name, Type::void_type()); break;
        case Sig::bar_id: b.build_call(name, Type::void_type(), {b.build_iconst_i32(1)}); break;
        case Sig::atom_f32: r = b.build_call(name, Type::f32(), {p, x}); break;
        case Sig::atom_i32: r = b.build_call(name, Type::i32(), {p, i}); break;
        case Sig::atom_i64: r = b.build_call(name, Type::i64(), {p, l}); break;
        case Sig::atom_cas_i32: r = b.build_call(name, Type::i32(), {p, i, i}); break;
        case Sig::atom_cas_i64: r = b.build_call(name, Type::i64(), {p, l, l}); break;
        case Sig::atom_shared_f32: r = b.build_call(name, Type::f32(), {alloc(Type::f32()), x}); break;
        case Sig::atom_shared_i32: r = b.build_call(name, Type::i32(), {alloc(Type::i32()), i}); break;
        case Sig::atom_shared_cas_i32: r = b.build_call(name, Type::i32(), {alloc(Type::i32()), i, i}); break;
        case Sig::i32i32_i64: r = b.build_call(name, Type::i64(), {i, i}); break;
        case Sig::i32i32_i32: r = b.build_call(name, Type::i32(), {i, i}); break;
        case Sig::i32x3_i32: r = b.build_call(name, Type::i32(), {i, i, i}); break;
        case Sig::shared_alloc: {
            Value* s = b.build_call(name, Type::ptr(), {b.build_iconst_i32(16)});
            // round trip one element through the array, at a pointer offset with add
            Value* s8 = b.build_add(s, b.build_iconst_i64(static_cast<int64_t>(st.size_in_bytes())));
            std::string t = has(name, "f64") ? "f64" : has(name, "i64") ? "i64" : has(name, "i32") ? "i32" : "f32";
            b.build_call("ptx_shared_store_" + t, Type::void_type(), {s8, sval});
            r = b.build_call("ptx_shared_load_" + t, st, {s8});
            break;
        }
        case Sig::shared_ld: r = b.build_call(name, st, {alloc(st), b.build_iconst_i32(static_cast<int32_t>(st.size_in_bytes()))}); break;
        case Sig::shared_ldx: r = b.build_call(name, st, {alloc(st), i}); break;            // register index
        case Sig::shared_st: b.build_call(name, Type::void_type(), {alloc(st), sval, l}); break; // register byte offset
        case Sig::shared_stx: b.build_call(name, Type::void_type(), {alloc(st), c8, sval}); break;
        case Sig::shared_alloc_v4: {
            Value* s = b.build_call(name, Type::ptr(), {b.build_iconst_i32(16)});
            Value* v = b.build_vload(Type::i32x4(), p, 0);
            b.build_call("ptx_shared_store_i32x4_indexed", Type::void_type(), {s, i, v});
            r = b.build_call("ptx_shared_load_i32x4_indexed", Type::i32x4(), {s, i});
            break;
        }
        case Sig::shared_ldx_v4: {
            Value* s = b.build_call("ptx_shared_alloc_i32x4", Type::ptr(), {b.build_iconst_i32(16)});
            r = b.build_call(name, Type::i32x4(), {s, i});
            break;
        }
        case Sig::shared_stx_v4: {
            Value* s = b.build_call("ptx_shared_alloc_i32x4", Type::ptr(), {b.build_iconst_i32(16)});
            Value* v = b.build_vload(Type::i32x4(), p, 0);
            b.build_call(name, Type::void_type(), {s, i, v});
            break;
        }
        case Sig::shared_ldf_v4: {
            Value* s = b.build_call("ptx_shared_alloc_i32x4", Type::ptr(), {b.build_iconst_i32(16)});
            r = b.build_call(name, Type::f32(), {s, i});
            break;
        }
        case Sig::shared_alloc_u16: {
            Value* s = b.build_call(name, Type::ptr(), {b.build_iconst_i32(16)});
            b.build_call("ptx_shared_store_u16_indexed", Type::void_type(), {s, c8, i});
            r = b.build_call("ptx_shared_load_u16_indexed", Type::i32(), {s, c8});
            break;
        }
        case Sig::shared_ldx_u16: {
            Value* s = b.build_call("ptx_shared_alloc_u16", Type::ptr(), {b.build_iconst_i32(16)});
            r = b.build_call(name, Type::i32(), {s, i});
            break;
        }
        case Sig::shared_stx_u16: {
            Value* s = b.build_call("ptx_shared_alloc_u16", Type::ptr(), {b.build_iconst_i32(16)});
            b.build_call(name, Type::void_type(), {s, i, i});
            break;
        }
        case Sig::f32i32_f32: r = b.build_call(name, Type::f32(), {x, i}); break;
        case Sig::f32f32_i32: r = b.build_call(name, Type::i32(), {x, x}); break;
        case Sig::coop_alloc_a: {
            Value* ca = b.build_call(name, Type::ptr());
            b.build_call("ptx_coop_load_a", Type::void_type(), {ca, p, b.build_iconst_i32(16), b.build_iconst_i32(0)});
            break;
        }
        case Sig::coop_alloc_b: {
            Value* cb = b.build_call(name, Type::ptr());
            b.build_call("ptx_coop_load_b", Type::void_type(), {cb, p, b.build_iconst_i32(16), b.build_iconst_i32(1)});
            break;
        }
        case Sig::coop_alloc_acc: {
            Value* cc = b.build_call(name, Type::ptr());
            b.build_call("ptx_coop_fill_acc", Type::void_type(), {cc, x});
            b.build_call("ptx_coop_store_acc", Type::void_type(), {cc, p, b.build_iconst_i32(16), b.build_iconst_i32(0), b.build_iconst_i32(0)});
            break;
        }
        case Sig::coop_fill: {
            Value* cc = b.build_call("ptx_coop_alloc_acc", Type::ptr());
            b.build_call(name, Type::void_type(), {cc, x});
            break;
        }
        case Sig::coop_load_a: {
            Value* s = b.build_call("ptx_shared_alloc_i32x4", Type::ptr(), {b.build_iconst_i32(64)});
            Value* ca = b.build_call("ptx_coop_alloc_a", Type::ptr());
            b.build_call(name, Type::void_type(), {ca, s, b.build_iconst_i32(32), b.build_iconst_i32(0)});
            break;
        }
        case Sig::coop_load_b: {
            Value* s = b.build_call("ptx_shared_alloc_i32x4", Type::ptr(), {b.build_iconst_i32(64)});
            Value* cb = b.build_call("ptx_coop_alloc_b", Type::ptr());
            b.build_call(name, Type::void_type(), {cb, s, b.build_iconst_i32(32), b.build_iconst_i32(1)});
            break;
        }
        case Sig::coop_load_acc: {
            Value* cc = b.build_call("ptx_coop_alloc_acc", Type::ptr());
            b.build_call(name, Type::void_type(), {cc, p, b.build_iconst_i32(16), b.build_iconst_i32(0), b.build_iconst_i32(1)});
            break;
        }
        case Sig::coop_mma: {
            Value* ca = b.build_call("ptx_coop_alloc_a", Type::ptr());
            Value* cb = b.build_call("ptx_coop_alloc_b", Type::ptr());
            Value* cc = b.build_call("ptx_coop_alloc_acc", Type::ptr());
            b.build_call("ptx_coop_fill_acc", Type::void_type(), {cc, b.build_fconst_f32(0.0f)});
            b.build_call("ptx_coop_load_a", Type::void_type(), {ca, p, b.build_iconst_i32(16), b.build_iconst_i32(0)});
            b.build_call("ptx_coop_load_b", Type::void_type(), {cb, p, b.build_iconst_i32(16), b.build_iconst_i32(1)});
            b.build_call(name, Type::void_type(), {cc, ca, cb});
            b.build_call("ptx_coop_store_acc", Type::void_type(), {cc, p, b.build_iconst_i32(16), b.build_iconst_i32(0), b.build_iconst_i32(1)});
            break;
        }
        case Sig::coop_store_acc: {
            Value* cc = b.build_call("ptx_coop_alloc_acc", Type::ptr());
            b.build_call("ptx_coop_fill_acc", Type::void_type(), {cc, x});
            b.build_call(name, Type::void_type(), {cc, p, b.build_iconst_i32(16), b.build_iconst_i32(0), b.build_iconst_i32(0)});
            break;
        }
        case Sig::coop_scale: {
            Value* cc = b.build_call("ptx_coop_alloc_acc", Type::ptr());
            b.build_call("ptx_coop_fill_acc", Type::void_type(), {cc, x});
            b.build_call(name, Type::void_type(), {cc, x});
            break;
        }
        case Sig::coop_add: {
            Value* c0 = b.build_call("ptx_coop_alloc_acc", Type::ptr());
            Value* c1 = b.build_call("ptx_coop_alloc_acc", Type::ptr());
            b.build_call("ptx_coop_fill_acc", Type::void_type(), {c0, x});
            b.build_call("ptx_coop_fill_acc", Type::void_type(), {c1, x});
            b.build_call(name, Type::void_type(), {c0, c1});
            break;
        }
        case Sig::coop_acc_len: {
            Value* cc = b.build_call("ptx_coop_alloc_acc", Type::ptr());
            r = b.build_call(name, Type::i32(), {cc});
            break;
        }
        case Sig::coop_get_acc: {
            Value* cc = b.build_call("ptx_coop_alloc_acc", Type::ptr());
            b.build_call("ptx_coop_fill_acc", Type::void_type(), {cc, x});
            r = b.build_call(name, Type::f32(), {cc, i});
            break;
        }
        case Sig::coop_set_acc: {
            Value* cc = b.build_call("ptx_coop_alloc_acc", Type::ptr());
            b.build_call("ptx_coop_fill_acc", Type::void_type(), {cc, x});
            b.build_call(name, Type::void_type(), {cc, i, x});
            b.build_call("ptx_coop_store_acc", Type::void_type(), {cc, p, b.build_iconst_i32(16), b.build_iconst_i32(0), b.build_iconst_i32(0)});
            break;
        }
        case Sig::load_narrow: r = b.build_call(name, Type::i32(), {p, b.build_iconst_i32(3)}); break;
        case Sig::store_narrow: b.build_call(name, Type::void_type(), {p, i, i}); break;
        case Sig::ldg_f32: r = b.build_call(name, Type::f32(), {p, b.build_iconst_i32(4)}); break;
        case Sig::ldg_i32: r = b.build_call(name, Type::i32(), {p, b.build_iconst_i32(4)}); break;
        case Sig::ldg_i64: r = b.build_call(name, Type::i64(), {p, b.build_iconst_i32(8)}); break;
        case Sig::ldg_f32x4: r = b.build_call(name, Type::f32x4(), {p, b.build_iconst_i32(16)}); break;
        case Sig::ldg_i32x4: r = b.build_call(name, Type::i32x4(), {p, b.build_iconst_i32(16)}); break;
        case Sig::tex_sample: r = b.build_call(name, Type::f32x4(), img(1, {x, x})); break;
        case Sig::tex_sample_lod: r = b.build_call(name, Type::f32x4(), img(1, {x, x, x})); break;
        case Sig::tex_sample_grad: r = b.build_call(name, Type::f32x4(), img(1, {x, x, x, x, x, x})); break;
        case Sig::tex_sample_offset: r = b.build_call(name, Type::f32x4(), img(1, {x, x, c1, cm1})); break;
        case Sig::tex_sample_lod_offset: r = b.build_call(name, Type::f32x4(), img(1, {x, x, x, c1, cm1})); break;
        case Sig::tex_sample_grad_offset: r = b.build_call(name, Type::f32x4(), img(1, {x, x, x, x, x, x, c1, cm1})); break;
        case Sig::tex_compare: r = b.build_call(name, Type::f32(), img(1 | 8, {x, x, x})); break;
        case Sig::tex_compare_lod: r = b.build_call(name, Type::f32(), img(1 | 8, {x, x, x, x}, 1)); break;
        case Sig::tex_fetch: r = b.build_call(name, Type::f32x4(), img(1, {i, i, i})); break;
        case Sig::tex_gather: r = b.build_call(name, Type::f32x4(), img(1, {x, x, b.build_iconst_i32(2)})); break;
        case Sig::tex_size: r = b.build_call(name, Type::i32x4(), img(1, {i})); break;
        case Sig::tex_levels: r = b.build_call(name, Type::i32(), img(1, {})); break;
        case Sig::img_load: r = b.build_call(name, Type::f32x4(), img(1 | (2 << 8), {i, i})); break;   // rgba16f
        case Sig::img_store: b.build_call(name, Type::void_type(), img(1 | (2 << 8), {i, i, b.build_vbroadcast(Type::f32x4(), x)})); break;
        case Sig::img_size: r = b.build_call(name, Type::i32x4(), img(1 | (2 << 8), {})); break;
        case Sig::vert_i32: r = b.build_call(name, Type::i32()); break;
        case Sig::vert_pos: b.build_call(name, Type::void_type(), {x, x, x, x}); break;
        case Sig::frag_f32: r = b.build_call(name, Type::f32()); break;
        case Sig::frag_v4: r = b.build_call(name, Type::f32x4()); break;
        case Sig::stage_in:   // location 0, a vec2's lane 1
            r = b.build_call(name, Type::f32(), {b.build_iconst_i32(0), b.build_iconst_i32(2), b.build_iconst_i32(1)});
            break;
        case Sig::stage_out: b.build_call(name, Type::void_type(), {b.build_iconst_i32(0), b.build_iconst_i32(2), x, x}); break;
        case Sig::frag_depth: b.build_call(name, Type::void_type(), {x}); break;
        case Sig::buf_load:   // a 32-byte uniform block's word at byte 8
            r = b.build_call(name, Type::f32(),
                             {b.build_iconst_i32(0), b.build_iconst_i32(0), b.build_iconst_i32(4), b.build_iconst_i32(8)});
            break;
        case Sig::buf_store:
            b.build_call(name, Type::void_type(),
                         {b.build_iconst_i32(0), b.build_iconst_i32(1), b.build_iconst_i32(1), b.build_iconst_i32(8), x});
            break;
        case Sig::buf_len:
            r = b.build_call(name, Type::i32(), {b.build_iconst_i32(0), b.build_iconst_i32(1), b.build_iconst_i32(1)});
            break;
        case Sig::buf_atom_i32:
            r = b.build_call(name, Type::i32(),
                             {b.build_iconst_i32(0), b.build_iconst_i32(1), b.build_iconst_i32(1), b.build_iconst_i32(8), i});
            break;
        case Sig::buf_atom_f32:
            r = b.build_call(name, Type::f32(),
                             {b.build_iconst_i32(0), b.build_iconst_i32(1), b.build_iconst_i32(1), b.build_iconst_i32(8), x});
            break;
        case Sig::buf_atom_cas_i32:
            r = b.build_call(name, Type::i32(),
                             {b.build_iconst_i32(0), b.build_iconst_i32(1), b.build_iconst_i32(1), b.build_iconst_i32(8), i, i});
            break;
        case Sig::buf_atom_i64:
            r = b.build_call(name, Type::i64(),
                             {b.build_iconst_i32(0), b.build_iconst_i32(1), b.build_iconst_i32(1), b.build_iconst_i32(8), l});
            break;
        case Sig::buf_atom_cas_i64:
            r = b.build_call(name, Type::i64(),
                             {b.build_iconst_i32(0), b.build_iconst_i32(1), b.build_iconst_i32(1), b.build_iconst_i32(8), l, l});
            break;
        case Sig::frag_f32_f32: r = b.build_call(name, Type::f32(), {x}); break;
        case Sig::frag_i32: r = b.build_call(name, Type::i32()); break;
        case Sig::frag_void: b.build_call(name, Type::void_type()); break;
        case Sig::i32_i32: r = b.build_call(name, Type::i32(), {i}); break;
        case Sig::mat_times_vec:
            r = b.build_call(name, Type::f32x4(),
                             {b.build_iconst_i32(3), b.build_iconst_i32(3),
                              x, x, x, x, x, x, x, x, x, x, x, x});
            break;
        case Sig::vec_times_mat:
            r = b.build_call(name, Type::f32x4(),
                             {b.build_iconst_i32(3), b.build_iconst_i32(3),
                              x, x, x, x, x, x, x, x, x, x, x, x});
            break;
        case Sig::mat_times_mat:
            r = b.build_call(name, Type::f32x4(),
                             {b.build_iconst_i32(2), b.build_iconst_i32(2), b.build_iconst_i32(2), b.build_iconst_i32(0),
                              x, x, x, x, x, x, x, x});
            break;
        case Sig::rq_alloc: {
            Value* rq = b.build_call("spirv_rq_alloc", Type::ptr());
            b.build_call("spirv_rq_terminate", Type::void_type(), {rq});
            break;
        }
        case Sig::rq_init: {
            Value* rq = b.build_call("spirv_rq_alloc", Type::ptr());
            b.build_call(name, Type::void_type(),
                         {rq, b.build_iconst_i32(0), b.build_iconst_i32(0), i, i, x, x, x, x, x, x, x, x});
            break;
        }
        case Sig::rq_void: {
            Value* rq = b.build_call("spirv_rq_alloc", Type::ptr());
            b.build_call(name, Type::void_type(), {rq});
            break;
        }
        case Sig::rq_i32: {
            Value* rq = b.build_call("spirv_rq_alloc", Type::ptr());
            r = b.build_call(name, Type::i32(), {rq});
            break;
        }
        case Sig::rq_gen: {
            Value* rq = b.build_call("spirv_rq_alloc", Type::ptr());
            b.build_call(name, Type::void_type(), {rq, x});
            break;
        }
        case Sig::rq_get_i32: {
            Value* rq = b.build_call("spirv_rq_alloc", Type::ptr());
            r = b.build_call(name, Type::i32(), {rq, b.build_iconst_i32(1)});
            break;
        }
        case Sig::rq_get_f32: {
            Value* rq = b.build_call("spirv_rq_alloc", Type::ptr());
            r = b.build_call(name, Type::f32(), {rq, b.build_iconst_i32(1)});
            break;
        }
        case Sig::rq_get_v4: {
            Value* rq = b.build_call("spirv_rq_alloc", Type::ptr());
            r = b.build_call(name, Type::f32x4(), {rq, b.build_iconst_i32(1)});
            break;
        }
        case Sig::rq_get_mat_col: {
            Value* rq = b.build_call("spirv_rq_alloc", Type::ptr());
            r = b.build_call(name, Type::f32x4(), {rq, b.build_iconst_i32(1), b.build_iconst_i32(0)});
            break;
        }
    }
    if (r) {
        if (r->type().is_vector()) b.build_vstore(r->type(), p, 0, r);
        else b.build_store(r->type(), p, 0, r);
    }
    b.build_ret_void();
    return f;
}

std::vector<uint32_t> intrinsic_words(const std::string& name, Sig sig, std::string* dis = nullptr) {
    Module mod("intrin");
    Function* f = build(mod, name, sig);
    target::SpirvOptions opts;
    if (sig == Sig::vert_i32 || sig == Sig::vert_pos) {
        opts.stage = target::SpirvStage::Vertex;
    } else if (sig == Sig::frag_f32 || sig == Sig::frag_v4 ||
               sig == Sig::stage_in || sig == Sig::stage_out || sig == Sig::frag_depth ||
               sig == Sig::frag_f32_f32 || sig == Sig::frag_i32 || sig == Sig::frag_void ||
               sig == Sig::tex_sample || sig == Sig::tex_sample_offset || sig == Sig::tex_compare) {
        opts.stage = target::SpirvStage::Fragment;
    }
    target::SpirvKernel k = compile_checked(*f, opts);
    if (dis) *dis = disassemble(k.words);
    return k.words;
}

TEST_CASE("SPIR-V intrinsics - every table entry has a signature and validates") {
    const auto& sigs = signatures();
    for (const auto& [name, sig] : sigs) {
        if (!SpirvISel::is_intrinsic(name)) std::cerr << "SPIR-V intrinsic table is missing " << name << "\n";
        CHECK(SpirvISel::is_intrinsic(name));
    }
    for (std::string_view name : SpirvISel::intrinsic_names()) {
        auto it = sigs.find(std::string(name));
        if (it == sigs.end()) {
            std::cerr << "test_spirv_intrinsics.cpp has no signature for " << name << "\n";
            CHECK(false);
            continue;
        }
        intrinsic_words(it->first, it->second); // compile_checked REQUIREs ISel + verify + spirv-val
    }
}

TEST_CASE("SPIR-V intrinsics - every PTX intrinsic is lowered or diagnosed with a reason") {
    for (std::string_view name : ptx::PtxISel::intrinsic_names()) {
        bool lowered = SpirvISel::is_intrinsic(name);
        const char* reason = SpirvISel::unsupported_reason(name);
        if (lowered == (reason != nullptr)) std::cerr << name << ": lowered=" << lowered << " reason=" << (reason ? reason : "-") << "\n";
        CHECK(lowered != (reason != nullptr));
    }
    for (std::string_view name : SpirvISel::unsupported_names()) {
        CHECK(ptx::PtxISel::is_intrinsic(name)); // the list names real PTX intrinsics
        Module mod("u");
        Function* f = mod.create_function("unsupported_k", Type::void_type(), {Type::ptr()});
        Builder b(mod);
        b.set_function(f);
        BasicBlock* e = b.append_block("entry");
        b.position_at_end(e);
        Value* p = b.add_block_param(e, Type::ptr());
        Type rt = (name == "ptx_globaltimer" ||
                   name == "ptx_l2_evict_first_policy" ||
                   name == "ptx_mma_m16n8k16_f16_f16")
                      ? Type::i64()
                      : (name == "ptx_shared_dynamic" ? Type::ptr() : Type::i32());
        if (name == "ptx_bar_sync_count") {
            b.build_call(std::string(name), Type::void_type(), {b.build_iconst_i32(1), b.build_iconst_i32(64)});
        } else if (name == "ptx_mma_m16n8k16_f16_f16") {
            Value* zero = b.build_iconst_i32(0);
            b.build_store(rt, p, 0, b.build_call(std::string(name), rt, {b.build_vzero(Type::i32x4()), zero, zero, zero, zero}));
        } else {
            b.build_store(rt == Type::ptr() ? Type::i64() : rt, p, 0, b.build_call(std::string(name), rt));
        }
        b.build_ret_void();
        std::string reason = SpirvISel::unsupported_reason(name);
        require_diagnostic(*f, {"kernel 'unsupported_k'", std::string(name).c_str(), "no SPIR-V lowering", reason.c_str()});
    }
}

TEST_CASE("SPIR-V intrinsics - families lower to the expected SPIR-V (spirv-dis)") {
    if (!spirv_dis_available()) return;
    const auto& sigs = signatures();
    struct Expect { const char* name; std::vector<const char*> ops; };
    const Expect expects[] = {
        {"ptx_tid_x", {"BuiltIn LocalInvocationId", "OpCompositeExtract"}},
        {"ptx_ctaid_y", {"BuiltIn WorkgroupId"}},
        {"ptx_nctaid_z", {"BuiltIn NumWorkgroups"}},
        {"ptx_ntid_x", {"SpecId 0", "BuiltIn WorkgroupSize", "OpSpecConstantComposite"}},
        {"ptx_global_tid_x", {"BuiltIn GlobalInvocationId"}},
        {"ptx_laneid", {"BuiltIn SubgroupLocalInvocationId", "OpCapability GroupNonUniform"}},
        {"ptx_clock64", {"OpReadClockKHR", "OpCapability ShaderClockKHR", "SPV_KHR_shader_clock"}},
        {"ptx_rsqrt", {"InverseSqrt"}},
        {"ptx_ex2", {"Exp2"}},
        {"ptx_lg2", {"Log2"}},
        {"ptx_exp", {"Exp "}},
        {"ptx_rcp", {"OpFDiv"}},
        {"ptx_sqrt_rn", {"Sqrt", "OpTypeFloat 64"}},
        {"fminf", {"NMin"}},
        {"fmaxf", {"NMax"}},
        {"ptx_u32_to_f32", {"OpConvertUToF"}},
        {"ptx_f32_to_i32", {"OpConvertFToS"}},
        {"ptx_f16_to_f32", {"UnpackHalf2x16"}},
        {"ptx_f32_to_f16", {"OpFConvert"}},
        {"ptx_sync", {"OpControlBarrier"}},
        {"ptx_shfl_down_f32", {"OpGroupNonUniformShuffle ", "OpCapability GroupNonUniformShuffle"}},
        {"ptx_shfl_idx_i32", {"OpGroupNonUniformShuffle "}},
        {"ptx_atom_add_f32", {"OpAtomicFAddEXT", "SPV_EXT_shader_atomic_float_add", "AtomicFloat32AddEXT"}},
        {"ptx_atom_add_i64", {"OpAtomicIAdd", "Int64Atomics"}},
        {"ptx_atom_max_u64", {"OpAtomicUMax", "Int64Atomics"}},
        {"spirv_buffer_atomic_max_u64", {"OpAtomicUMax", "Int64Atomics", "ArrayStride 8"}},
        {"spirv_buffer_atomic_cas_i64", {"OpAtomicCompareExchange", "Int64Atomics", "ArrayStride 8"}},
        {"ptx_atom_min_i32", {"OpAtomicSMin"}},
        {"ptx_atom_exch_i32", {"OpAtomicExchange"}},
        {"ptx_atom_shared_add_i32", {"OpAtomicIAdd", "Workgroup"}},
        {"ptx_mul_hi_u32", {"OpUMulExtended"}},
        {"ptx_shared_load_f32_indexed", {"OpAccessChain", "Workgroup"}},
        {"ptx_load_s8", {"OpCapability StorageBuffer8BitAccess", "OpSConvert", "OpTypeInt 8 0"}},
        {"ptx_store_u16", {"OpCapability StorageBuffer16BitAccess", "OpTypeInt 16 0"}},
        {"spirv_front_facing", {"BuiltIn FrontFacing", "OpSelect"}},
        {"spirv_dpdx_f32", {"OpDPdx "}},
        {"spirv_fwidth_f32", {"OpFwidth "}},
        {"spirv_subgroup_add_f32", {"OpGroupNonUniformFAdd", "Reduce", "OpCapability GroupNonUniformArithmetic"}},
        {"spirv_subgroup_min_i32", {"OpGroupNonUniformSMin", "Reduce"}},
        {"spirv_subgroup_broadcast_first_i32", {"OpGroupNonUniformBroadcastFirst", "OpCapability GroupNonUniformBallot"}},
        {"spirv_subgroup_size", {"BuiltIn SubgroupSize"}},
        {"spirv_subgroup_any", {"OpGroupNonUniformAny ", "OpCapability GroupNonUniformVote"}},
        {"spirv_demote_to_helper", {"OpDemoteToHelperInvocation", "SPV_EXT_demote_to_helper_invocation"}},
        {"spirv_is_helper_invocation", {"OpIsHelperInvocationEXT", "OpSelect", "SPV_EXT_demote_to_helper_invocation"}},
        {"spirv_matrix_times_vector", {"OpTypeMatrix", "OpMatrixTimesVector"}},
        {"spirv_vector_times_matrix", {"OpTypeMatrix", "OpVectorTimesMatrix"}},
        {"spirv_matrix_times_matrix", {"OpTypeMatrix", "OpMatrixTimesMatrix"}},
        {"spirv_rq_init", {"OpTypeAccelerationStructureKHR", "OpTypeRayQueryKHR", "OpRayQueryInitializeKHR", "SPV_KHR_ray_query"}},
        {"spirv_rq_proceed", {"OpRayQueryProceedKHR", "OpCapability RayQueryKHR"}},
        {"spirv_rq_t", {"OpRayQueryGetIntersectionTKHR"}},
        {"spirv_rq_barycentrics", {"OpRayQueryGetIntersectionBarycentricsKHR"}},
        {"spirv_rq_object_to_world_col", {"OpRayQueryGetIntersectionObjectToWorldKHR"}},
    };
    for (const Expect& ex : expects) {
        std::string dis;
        intrinsic_words(ex.name, sigs.at(ex.name), &dis);
        for (const char* op : ex.ops) {
            if (!has(dis, op)) std::cerr << ex.name << ": spirv-dis output lacks '" << op << "'\n" << dis;
            CHECK(has(dis, op));
        }
    }
}

TEST_CASE("SPIR-V intrinsics - shared accesses must match the array element size") {
    Module mod("bad");
    Function* f = mod.create_function("mixed", Type::void_type(), {Type::ptr()});
    Builder b(mod);
    b.set_function(f);
    BasicBlock* e = b.append_block("entry");
    b.position_at_end(e);
    Value* p = b.add_block_param(e, Type::ptr());
    Value* s = b.build_call("ptx_shared_alloc_f32", Type::ptr(), {b.build_iconst_i32(64)});
    b.build_store(Type::f64(), p, 0, b.build_call("ptx_shared_load_f64", Type::f64(), {s}));
    b.build_ret_void();
    require_diagnostic(*f, {"kernel 'mixed'", "8-byte shared access", "f32"});

    // A non-constant element count.
    Module mod2("bad2");
    Function* g = mod2.create_function("dyn", Type::void_type(), {Type::i32()});
    Builder b2(mod2);
    b2.set_function(g);
    BasicBlock* e2 = b2.append_block("entry");
    b2.position_at_end(e2);
    Value* n = b2.add_block_param(e2, Type::i32());
    b2.build_call("ptx_shared_alloc_f32", Type::ptr(), {n});
    b2.build_ret_void();
    require_diagnostic(*g, {"kernel 'dyn'", "compile-time constant element count"});
}

TEST_CASE("SPIR-V intrinsics - KernelBuilder warp and block reductions validate") {
    Module mod("red");
    Function* f = mod.create_function("block_sum", Type::void_type(), {Type::ptr(), Type::ptr(), Type::i32()});
    KernelBuilder kb(mod, f);
    Builder& b = kb.builder();
    BasicBlock* e = b.append_block("entry");
    b.position_at_end(e);
    Value* in = b.add_block_param(e, Type::ptr());
    Value* out = b.add_block_param(e, Type::ptr());
    Value* n = b.add_block_param(e, Type::i32());
    Value* scratch = kb.shared_alloc_f32(32);
    Value* tid = kb.tid_x();
    Value* v = kb.for_range_reduce(tid, n, kb.ntid_x(), kb.const_f32(0.0f), [&](Value* i, Value* acc) {
        return b.build_add(acc, kb.load_f32_indexed(in, i));
    });
    Value* wmax = kb.warp_reduce_max_f32(v);
    Value* total = kb.block_reduce_sum_f32(v, scratch);
    kb.if_then(b.build_eq(tid, kb.const_i32(0)), [&] {
        kb.store_f32(out, total);
        kb.store_f32(out, wmax, 4);
        kb.atom_add_f32(out, total);
    });
    b.build_ret_void();
    target::SpirvKernel k = compile_checked(*f);
    CHECK_EQ(k.shared_bytes, 128u);
    std::string d = dump_of(*f);
    CHECK_EQ(count_of(d, "OpControlBarrier"), 2u);
    CHECK_EQ(count_of(d, "OpGroupNonUniformShuffle "), 16u); // 3 x 5-step butterflies + 1 broadcast

    Module m2("bf16");
    Function* f2 = m2.create_function("bf16_k", Type::void_type(), {Type::ptr(), Type::ptr(), Type::i32()});
    KernelBuilder kb2(m2, f2);
    Builder& b2 = kb2.builder();
    BasicBlock* e2 = b2.append_block("entry");
    b2.position_at_end(e2);
    Value* p_in = b2.add_block_param(e2, Type::ptr());
    Value* p_out = b2.add_block_param(e2, Type::ptr());
    Value* cnt = b2.add_block_param(e2, Type::i32());
    Value* idx = kb2.global_tid_x();
    kb2.if_then(b2.build_slt(idx, cnt), [&] {
        Value* x = kb2.load_f32_indexed(p_in, idx);
        Value* bf = kb2.f32_to_bf16(kb2.tanh_approx(x));
        kb2.store_i32_indexed(p_out, idx, bf);
    });
    b2.build_ret_void();
    target::SpirvKernel k2 = compile_checked(*f2);
    CHECK(!k2.words.empty());
    std::string d2 = dump_of(*f2);
    CHECK(d2.find("OpExtInst") != std::string::npos);
    CHECK(d2.find("OpSelect") != std::string::npos);
    std::string dis2 = disassemble(k2.words);
    if (!dis2.empty()) CHECK(dis2.find("Tanh") != std::string::npos);
}

TEST_CASE("SPIR-V ray queries - traversal loop, binary round-trip, and serialization") {
    Module mod("rq_loop");
    Function* f = mod.create_function("trace_ray", Type::void_type(), {Type::ptr()});
    KernelBuilder kb(mod, f);
    Builder& b = kb.builder();
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* loop_head = b.append_block("loop_head");
    BasicBlock* loop_body = b.append_block("loop_body");
    BasicBlock* loop_exit = b.append_block("loop_exit");

    b.position_at_end(entry);
    Value* out = b.add_block_param(entry, Type::ptr());
    Value* rq = kb.rq_alloc();
    Value* zero = kb.const_f32(0.0f);
    Value* one = kb.const_f32(1.0f);
    kb.rq_init(rq, 1, 22, kb.const_i32(0), kb.const_i32(0xFF),
               zero, zero, zero, kb.const_f32(0.01f),
               zero, zero, one, kb.const_f32(100.0f));
    b.build_br(loop_head);

    b.position_at_end(loop_head);
    Value* more = kb.rq_proceed(rq);
    b.build_br_if(b.build_ne(more, kb.const_i32(0)), loop_body, loop_exit);

    b.position_at_end(loop_body);
    Value* ctype = kb.rq_type(rq, false);
    kb.if_then(b.build_eq(ctype, kb.const_i32(1)), [&] {
        kb.rq_generate(rq, kb.const_f32(2.5f));
    });
    kb.if_then(b.build_eq(ctype, kb.const_i32(0)), [&] {
        kb.rq_confirm(rq);
    });
    b.build_br(loop_head);

    b.position_at_end(loop_exit);
    Value* hit_t = kb.rq_t(rq, true);
    Value* bary = kb.rq_barycentrics(rq, true);
    Value* col0 = kb.rq_object_to_world_col(rq, true, 0);
    Value* sum = b.build_add(hit_t, b.build_add(b.build_vextract_lane(bary, 0), b.build_vextract_lane(col0, 0)));
    kb.store_f32(out, sum);
    b.build_ret_void();

    target::SpirvKernel k = compile_checked(*f);
    REQUIRE_EQ(k.descriptors.size(), 1u);
    CHECK_EQ(k.descriptors[0].set, 1u);
    CHECK_EQ(k.descriptors[0].binding, 22u);
    CHECK(k.descriptors[0].kind == target::SpirvDescriptorKind::AccelerationStructure);

    // Binary parse + verify round-trip.
    std::string err;
    CHECK(brass::spirv::verify_spirv_module(k.words, &err));
    if (!err.empty()) std::cerr << "verify_spirv_module failed: " << err << "\n";

    // SpirvKernel serialize / deserialize round-trip.
    std::vector<uint8_t> blob = target::serialize_spirv_kernel(k);
    target::SpirvKernel restored;
    CHECK(target::deserialize_spirv_kernel(blob, restored, &err));
    REQUIRE_EQ(restored.descriptors.size(), 1u);
    CHECK(restored.descriptors[0].kind == target::SpirvDescriptorKind::AccelerationStructure);
    CHECK_EQ(restored.words.size(), k.words.size());
}

} // namespace
