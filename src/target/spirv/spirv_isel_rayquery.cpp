// SpirvISel: hardware ray-query lowering (SPV_KHR_ray_query).
// RayQueryKHR variables are opaque non-value Function-storage handles hoisted
// to the entry block (matching the CoopRef provenance pattern).

#include "spirv_isel_intrinsics.hpp"

#include <limits>
#include <string>

namespace brass::spirv {

Id SpirvISel::Intrinsics::rq_var(SpirvISel& isel, const Value* v, const char* what) {
    auto it = isel.ray_queries_.find(v);
    if (it == isel.ray_queries_.end()) {
        isel.fail(std::string(what) + " must come from spirv_rq_alloc");
    }
    return it->second;
}

Id SpirvISel::Intrinsics::rq_intersection_kind(SpirvISel& isel, const brass::Instruction& inst, size_t op_idx) {
    int64_t committed = 0;
    if (op_idx >= inst.operand_count() || !isel.const_int(inst.operand(op_idx), &committed) ||
        (committed != 0 && committed != 1)) {
        isel.fail(std::string(inst.symbol()) + " requires a compile-time constant intersection kind (0 or 1)");
    }
    return isel.m_.c_u32(committed ? static_cast<uint32_t>(spv::RayQueryIntersectionRayQueryCommittedIntersectionKHR)
                                   : static_cast<uint32_t>(spv::RayQueryIntersectionRayQueryCandidateIntersectionKHR));
}

void SpirvISel::Intrinsics::rq_alloc(SpirvISel& isel, const brass::Instruction& inst) {
    Module& m = isel.m_;
    Id rq_t = m.t_ray_query();
    Id ptr_t = m.t_pointer(spv::StorageClassFunction, rq_t);
    Id var_id = m.new_id();
    m.register_value_type(var_id, ptr_t);
    m.set_name(var_id, "rq_" + std::to_string(var_id));
    Inst vinst(spv::OpVariable, ptr_t, var_id);
    vinst.lit(spv::StorageClassFunction);
    auto& entry_insts = isel.fn().blocks[0].insts;
    entry_insts.insert(entry_insts.begin() + static_cast<std::ptrdiff_t>(isel.num_local_vars_++),
                       std::move(vinst));
    isel.ray_queries_[inst.result()] = var_id;
}

// Operands: (rq, set, binding, flags, mask, ox, oy, oz, tmin, dx, dy, dz, tmax)
void SpirvISel::Intrinsics::rq_init(SpirvISel& isel, const brass::Instruction& inst) {
    if (inst.operand_count() < 13) isel.malformed(inst, "spirv_rq_init requires 13 operands");
    Module& m = isel.m_;
    Id rq = rq_var(isel, inst.operand(0), "spirv_rq_init target");

    int64_t s = 0, b = 0;
    if (!isel.const_int(inst.operand(1), &s) || s < 0 || s > std::numeric_limits<int32_t>::max() ||
        !isel.const_int(inst.operand(2), &b) || b < 0 || b > std::numeric_limits<int32_t>::max()) {
        isel.fail("spirv_rq_init requires non-negative compile-time constant descriptor set and binding");
    }

    target::SpirvDescriptorBinding db;
    db.set = static_cast<uint32_t>(s);
    db.binding = static_cast<uint32_t>(b);
    db.kind = target::SpirvDescriptorKind::AccelerationStructure;
    Id as_t = m.t_acceleration_structure();
    Id as_var = isel.descriptor_var(db, as_t, spv::StorageClassUniformConstant);
    Id as_val = isel.op(spv::OpLoad, as_t, {as_var});

    Id flags = isel.as_u32(inst.operand(3), "ray flags");
    Id mask = isel.as_u32(inst.operand(4), "cull mask");
    Id f3 = m.t_vector(isel.t_f32(), 3);
    Id origin = isel.op(spv::OpCompositeConstruct, f3, {
        isel.id_of(inst.operand(5), "origin.x"),
        isel.id_of(inst.operand(6), "origin.y"),
        isel.id_of(inst.operand(7), "origin.z"),
    });
    Id tmin = isel.id_of(inst.operand(8), "tmin");
    Id dir = isel.op(spv::OpCompositeConstruct, f3, {
        isel.id_of(inst.operand(9), "dir.x"),
        isel.id_of(inst.operand(10), "dir.y"),
        isel.id_of(inst.operand(11), "dir.z"),
    });
    Id tmax = isel.id_of(inst.operand(12), "tmax");

    isel.emit(Inst(spv::OpRayQueryInitializeKHR)
                  .id(rq)
                  .id(as_val)
                  .id(flags)
                  .id(mask)
                  .id(origin)
                  .id(tmin)
                  .id(dir)
                  .id(tmax));
}

void SpirvISel::Intrinsics::rq_proceed(SpirvISel& isel, const brass::Instruction& inst) {
    if (inst.operand_count() < 1) isel.malformed(inst, "spirv_rq_proceed requires rq operand");
    Id rq = rq_var(isel, inst.operand(0), "spirv_rq_proceed target");
    Id b = isel.op(spv::OpRayQueryProceedKHR, isel.t_bool(), {rq});
    const Id u32 = isel.t_u32();
    isel.define(inst.result(), isel.op(spv::OpSelect, u32, {b, isel.m_.c_u32(1), isel.m_.c_u32(0)}));
}

void SpirvISel::Intrinsics::rq_terminate(SpirvISel& isel, const brass::Instruction& inst) {
    if (inst.operand_count() < 1) isel.malformed(inst, "spirv_rq_terminate requires rq operand");
    Id rq = rq_var(isel, inst.operand(0), "spirv_rq_terminate target");
    isel.emit(Inst(spv::OpRayQueryTerminateKHR).id(rq));
}

void SpirvISel::Intrinsics::rq_confirm(SpirvISel& isel, const brass::Instruction& inst) {
    if (inst.operand_count() < 1) isel.malformed(inst, "spirv_rq_confirm requires rq operand");
    Id rq = rq_var(isel, inst.operand(0), "spirv_rq_confirm target");
    isel.emit(Inst(spv::OpRayQueryConfirmIntersectionKHR).id(rq));
}

void SpirvISel::Intrinsics::rq_generate(SpirvISel& isel, const brass::Instruction& inst) {
    if (inst.operand_count() < 2) isel.malformed(inst, "spirv_rq_generate requires (rq, hit_t)");
    Id rq = rq_var(isel, inst.operand(0), "spirv_rq_generate target");
    Id hit_t = isel.id_of(inst.operand(1), "hit_t");
    isel.emit(Inst(spv::OpRayQueryGenerateIntersectionKHR).id(rq).id(hit_t));
}

template <spv::Op O>
void SpirvISel::Intrinsics::rq_get_u32(SpirvISel& isel, const brass::Instruction& inst) {
    if (inst.operand_count() < 2) isel.malformed(inst, "ray query getter requires (rq, committed)");
    Id rq = rq_var(isel, inst.operand(0), "ray query target");
    Id kind = rq_intersection_kind(isel, inst, 1);
    isel.define(inst.result(), isel.op(O, isel.t_u32(), {rq, kind}));
}
template void SpirvISel::Intrinsics::rq_get_u32<spv::OpRayQueryGetIntersectionTypeKHR>(SpirvISel&, const brass::Instruction&);
template void SpirvISel::Intrinsics::rq_get_u32<spv::OpRayQueryGetIntersectionInstanceCustomIndexKHR>(SpirvISel&, const brass::Instruction&);
template void SpirvISel::Intrinsics::rq_get_u32<spv::OpRayQueryGetIntersectionInstanceIdKHR>(SpirvISel&, const brass::Instruction&);
template void SpirvISel::Intrinsics::rq_get_u32<spv::OpRayQueryGetIntersectionGeometryIndexKHR>(SpirvISel&, const brass::Instruction&);
template void SpirvISel::Intrinsics::rq_get_u32<spv::OpRayQueryGetIntersectionPrimitiveIndexKHR>(SpirvISel&, const brass::Instruction&);

void SpirvISel::Intrinsics::rq_get_t(SpirvISel& isel, const brass::Instruction& inst) {
    if (inst.operand_count() < 2) isel.malformed(inst, "spirv_rq_t requires (rq, committed)");
    Id rq = rq_var(isel, inst.operand(0), "spirv_rq_t target");
    Id kind = rq_intersection_kind(isel, inst, 1);
    isel.define(inst.result(), isel.op(spv::OpRayQueryGetIntersectionTKHR, isel.t_f32(), {rq, kind}));
}

void SpirvISel::Intrinsics::rq_get_barycentrics(SpirvISel& isel, const brass::Instruction& inst) {
    if (inst.operand_count() < 2) isel.malformed(inst, "spirv_rq_barycentrics requires (rq, committed)");
    Id rq = rq_var(isel, inst.operand(0), "spirv_rq_barycentrics target");
    Id kind = rq_intersection_kind(isel, inst, 1);
    Id f2 = isel.m_.t_vector(isel.t_f32(), 2);
    Id bary = isel.op(spv::OpRayQueryGetIntersectionBarycentricsKHR, f2, {rq, kind});
    isel.define(inst.result(), pad_to_fvec4(isel, bary, 2));
}

void SpirvISel::Intrinsics::rq_get_front_face(SpirvISel& isel, const brass::Instruction& inst) {
    if (inst.operand_count() < 2) isel.malformed(inst, "spirv_rq_front_face requires (rq, committed)");
    Id rq = rq_var(isel, inst.operand(0), "spirv_rq_front_face target");
    Id kind = rq_intersection_kind(isel, inst, 1);
    Id b = isel.op(spv::OpRayQueryGetIntersectionFrontFaceKHR, isel.t_bool(), {rq, kind});
    const Id u32 = isel.t_u32();
    isel.define(inst.result(), isel.op(spv::OpSelect, u32, {b, isel.m_.c_u32(1), isel.m_.c_u32(0)}));
}

void SpirvISel::Intrinsics::rq_get_candidate_aabb_opaque(SpirvISel& isel, const brass::Instruction& inst) {
    if (inst.operand_count() < 1) isel.malformed(inst, "spirv_rq_candidate_aabb_opaque requires rq");
    Id rq = rq_var(isel, inst.operand(0), "spirv_rq_candidate_aabb_opaque target");
    Id b = isel.op(spv::OpRayQueryGetIntersectionCandidateAABBOpaqueKHR, isel.t_bool(), {rq});
    const Id u32 = isel.t_u32();
    isel.define(inst.result(), isel.op(spv::OpSelect, u32, {b, isel.m_.c_u32(1), isel.m_.c_u32(0)}));
}

template <spv::Op O>
void SpirvISel::Intrinsics::rq_get_vec3(SpirvISel& isel, const brass::Instruction& inst) {
    if (inst.operand_count() < 2) isel.malformed(inst, "ray query vec3 getter requires (rq, committed)");
    Id rq = rq_var(isel, inst.operand(0), "ray query target");
    Id kind = rq_intersection_kind(isel, inst, 1);
    Id f3 = isel.m_.t_vector(isel.t_f32(), 3);
    Id v = isel.op(O, f3, {rq, kind});
    isel.define(inst.result(), pad_to_fvec4(isel, v, 3));
}
template void SpirvISel::Intrinsics::rq_get_vec3<spv::OpRayQueryGetIntersectionObjectRayOriginKHR>(SpirvISel&, const brass::Instruction&);
template void SpirvISel::Intrinsics::rq_get_vec3<spv::OpRayQueryGetIntersectionObjectRayDirectionKHR>(SpirvISel&, const brass::Instruction&);

template <spv::Op O>
void SpirvISel::Intrinsics::rq_get_mat4x3_col(SpirvISel& isel, const brass::Instruction& inst) {
    if (inst.operand_count() < 3) isel.malformed(inst, "ray query matrix getter requires (rq, committed, col)");
    Id rq = rq_var(isel, inst.operand(0), "ray query target");
    Id kind = rq_intersection_kind(isel, inst, 1);
    int64_t col = 0;
    if (!isel.const_int(inst.operand(2), &col) || col < 0 || col > 3) {
        isel.fail(std::string(inst.symbol()) + " requires a compile-time constant column index 0..3");
    }
    Id f3 = isel.m_.t_vector(isel.t_f32(), 3);
    Id m43 = isel.m_.t_matrix(f3, 4);
    Id mat = isel.op(O, m43, {rq, kind});
    Id c = isel.m_.new_id();
    isel.emit(Inst(spv::OpCompositeExtract, f3, c).id(mat).lit(static_cast<uint32_t>(col)));
    isel.define(inst.result(), pad_to_fvec4(isel, c, 3));
}
template void SpirvISel::Intrinsics::rq_get_mat4x3_col<spv::OpRayQueryGetIntersectionObjectToWorldKHR>(SpirvISel&, const brass::Instruction&);
template void SpirvISel::Intrinsics::rq_get_mat4x3_col<spv::OpRayQueryGetIntersectionWorldToObjectKHR>(SpirvISel&, const brass::Instruction&);

} // namespace brass::spirv
