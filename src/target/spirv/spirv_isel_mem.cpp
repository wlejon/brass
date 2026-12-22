// SpirvISel: memory. MIR `ptr` values are 64-bit buffer device addresses;
// every access is `OpConvertUToPtr` of the byte address to a
// PhysicalStorageBuffer pointer of the accessed type, then OpLoad/OpStore
// with an Aligned operand (the element size; 16 for vector parts). The same
// pointer can therefore be read as f32 in one place and as i32x4 in another
// with no per-type buffer views.
//
// Shared memory is Workgroup arrays reached through SharedRef provenance
// (the ptx_shared_* intrinsics, spirv_isel_intrinsics_mem.cpp, use the
// helpers at the end of this file).

#include <brass/target/spirv/spirv_isel.hpp>
#include <brass/mir/block.hpp>
#include <brass/mir/opcodes.hpp>

#include <cstring>

namespace brass::spirv {

namespace {

uint32_t log2_of(uint32_t v) {
    uint32_t s = 0;
    while ((1u << s) < v) ++s;
    return s;
}

} // namespace

Id SpirvISel::address(Id base_u64, int64_t offset) {
    if (offset == 0) return base_u64;
    const Id u64 = t_u64();
    return op(spv::OpIAdd, u64, {base_u64, m_.c_int(64, static_cast<uint64_t>(offset))});
}

// base + sext(index) * scale + offset; a constant index folds into the
// displacement.
Id SpirvISel::indexed_address(const brass::Instruction& inst, const Value* base, const Value* index) {
    if (!base || !index) malformed(inst, "missing operand");
    Id b = id_of(base, "base pointer");
    int64_t c = 0;
    if (const_int(index, &c)) return address(b, c * inst.scale() + inst.offset());
    Id idx = as_u64(index, "index");
    const Id u64 = t_u64();
    if (inst.scale() > 1) idx = op(spv::OpIMul, u64, {idx, m_.c_int(64, inst.scale())});
    return address(op(spv::OpIAdd, u64, {b, idx}), inst.offset());
}

Id SpirvISel::load_global(Id addr, Id type, uint32_t align) {
    Id p = op(spv::OpConvertUToPtr, psb_pointer(type), {addr});
    if (opts_.loads_through_variable) {
        // (SpirvOptions::loads_through_variable.) One variable a type, in
        // the entry block with the allocas.
        Id& var = load_vars_[type];
        if (!var) {
            Id ptr_t = m_.t_pointer(spv::StorageClassFunction, psb_pointer(type));
            var = m_.new_id();
            m_.register_value_type(var, ptr_t);
            m_.decorate(var, spv::DecorationAliasedPointer);
            Inst vinst(spv::OpVariable, ptr_t, var);
            vinst.lit(spv::StorageClassFunction);
            fn().blocks[0].insts.insert(fn().blocks[0].insts.begin() + static_cast<std::ptrdiff_t>(num_local_vars_++),
                                        std::move(vinst));
        }
        emit(Inst(spv::OpStore).id(var).id(p));
        p = op(spv::OpLoad, psb_pointer(type), {var});
    }
    Id r = m_.new_id();
    emit(Inst(spv::OpLoad, type, r).id(p).lit(spv::MemoryAccessAlignedMask).lit(align));
    return r;
}

void SpirvISel::store_global(Id addr, Id value, Id type, uint32_t align) {
    Id p = op(spv::OpConvertUToPtr, psb_pointer(type), {addr});
    emit(Inst(spv::OpStore).id(p).id(value).lit(spv::MemoryAccessAlignedMask).lit(align));
}

void SpirvISel::analyze_allocas() {
    struct Derived {
        const Value* root = nullptr;
        bool is_const = true;
        int64_t off = 0;
    };
    std::vector<const brass::Instruction*> allocas;
    std::vector<const brass::Instruction*> ptr_adds;
    std::vector<std::pair<const BasicBlock*, const brass::Instruction*>> mem_ops;

    for (const BasicBlock* bb : mir_->blocks()) {
        for (const brass::Instruction* u : *bb) {
            using brass::Opcode;
            const Opcode op = u->opcode();
            if (op == Opcode::alloca_) {
                allocas.push_back(u);
            } else if (op == Opcode::add) {
                if (u->type() == Type::ptr() || (u->operand_count() >= 2 &&
                    ((u->operand(0) && u->operand(0)->type() == Type::ptr()) ||
                     (u->operand(1) && u->operand(1)->type() == Type::ptr())))) {
                    ptr_adds.push_back(u);
                }
            } else if (op == Opcode::load || op == Opcode::load_indexed || op == Opcode::vload ||
                       op == Opcode::store || op == Opcode::store_indexed || op == Opcode::vstore) {
                mem_ops.emplace_back(bb, u);
            } else if (op == Opcode::call && u->operand_count() >= 4 && u->symbol().rfind("spirv_buffer_", 0) == 0) {
                // The last operand of a store or an atomic is its value.
                const Value* last = u->operand(u->operand_count() - 1);
                const bool wide = u->type() == Type::i64() ||
                                  (u->symbol() == "spirv_buffer_store" && last && last->type() == Type::i64());
                int64_t iset = -1, ibind = -1;
                if ((wide || u->type().is_vector()) && const_int(u->operand(0), &iset) &&
                    const_int(u->operand(1), &ibind) && iset >= 0 && ibind >= 0) {
                    (wide ? wide_buffer_bindings_ : vec4_buffer_bindings_)
                        .insert((static_cast<uint64_t>(iset) << 32) | static_cast<uint32_t>(ibind));
                }
            }
        }
    }
    if (allocas.empty()) return;

    DenseIdMap<Value, Derived> derived(mir_->current_next_value_id());
    for (const brass::Instruction* a : allocas) {
        AllocaAnalysis info;
        info.can_const_init = (a->parent() == mir_->entry_block());
        alloca_analysis_[a->result()] = std::move(info);
        derived.insert(a->result(), Derived{a->result(), true, 0});
    }

    for (bool changed = true; changed;) {
        changed = false;
        for (const brass::Instruction* u : ptr_adds) {
            if (derived.contains(u->result())) continue;
            const Derived* lhs = derived.find(u->operand(0));
            const Derived* rhs = derived.find(u->operand(1));
            if (!lhs && !rhs) continue;
            const Derived base = lhs ? *lhs : *rhs;
            const Value* off_v = lhs ? u->operand(1) : u->operand(0);
            int64_t c = 0;
            if (base.is_const && const_int(off_v, &c)) {
                derived.insert(u->result(), Derived{base.root, true, base.off + c});
            } else {
                derived.insert(u->result(), Derived{base.root, false, 0});
            }
            changed = true;
        }
    }

    auto record_type = [](AllocaAnalysis& info, Type t) {
        if (t.is_vector()) t = t.element_type();
        if (t.size_in_bytes() == 8) {
            info.has_8 = true;
            if (t.kind() == TypeKind::F64) info.any_float = true;
            else info.all_float = false;
        } else if (t.size_in_bytes() == 4) {
            info.has_4 = true;
            if (t.kind() == TypeKind::F32) info.any_float = true;
            else info.all_float = false;
        }
    };

    for (const auto& [bb, u] : mem_ops) {
        const Derived* d = derived.find(u->operand(0));
        if (!d) continue;
        AllocaAnalysis& info = alloca_analysis_.at(d->root);
        using brass::Opcode;
        const Opcode op = u->opcode();
        if (op == Opcode::load || op == Opcode::load_indexed || op == Opcode::vload) {
            record_type(info, u->type());
            if (bb == mir_->entry_block()) info.seen_load_in_entry = true;
        } else {
            const Value* val = op == Opcode::store_indexed ? u->operand(2) : u->operand(1);
            if (val) record_type(info, val->type());
            int64_t dummy_i = 0;
            double dummy_f = 0.0;
            if (bb != mir_->entry_block() || info.seen_load_in_entry || op != Opcode::store ||
                !d->is_const || !val || val->type().is_vector() ||
                (!const_int(val, &dummy_i) && !const_float(val, &dummy_f))) {
                info.can_const_init = false;
            } else {
                info.entry_stores.emplace_back(u, d->off);
            }
        }
    }
}

void SpirvISel::lower_alloca(const brass::Instruction& inst) {
    int64_t bytes = inst.imm_i32();
    if (bytes <= 0) fail("alloca requires a positive byte size");

    const AllocaAnalysis& info = alloca_analysis_.at(inst.result());
    if (info.has_4 && info.has_8) fail("alloca mixes 32-bit and 64-bit accesses on SPIR-V");
    Type elem = info.has_8 ? ((info.any_float && info.all_float) ? Type::f64() : Type::i64())
                           : ((info.any_float && info.all_float) ? Type::f32() : Type::i32());
    auto esz = static_cast<uint32_t>(elem.size_in_bytes());
    auto count = static_cast<uint32_t>((bytes + esz - 1) / esz);
    if (count == 0) count = 1;
    bool can_const_init = info.can_const_init;
    if (info.entry_stores.empty() || count > 4096) can_const_init = false;
    if (can_const_init) {
        for (const auto& [s, base_off] : info.entry_stores) {
            int64_t off = base_off + s->offset();
            if (off < 0 || (off % esz) != 0 || static_cast<uint64_t>(off / esz) >= count) {
                can_const_init = false;
                break;
            }
        }
    }

    Id elem_spv_t = scalar_type(elem);
    Id array_t = m_.t_array(elem_spv_t, count);
    Id init_id = 0;
    if (can_const_init) {
        std::vector<Id> elems(count, m_.c_null(elem_spv_t));
        for (const auto& [s, base_off] : info.entry_stores) {
            int64_t off = base_off + s->offset();
            auto idx = static_cast<size_t>(off / esz);
            const Value* val = s->operand(1);
            int64_t ci = 0;
            double cf = 0.0;
            bool is_ci = const_int(val, &ci);
            if (!is_ci) const_float(val, &cf);
            if (elem.kind() == TypeKind::F32) {
                float f = 0.0f;
                if (is_ci) {
                    auto u = static_cast<uint32_t>(ci);
                    std::memcpy(&f, &u, 4);
                } else {
                    f = static_cast<float>(cf);
                }
                elems[idx] = m_.c_f32(f);
            } else if (elem.kind() == TypeKind::I32) {
                uint32_t u = 0;
                if (is_ci) {
                    u = static_cast<uint32_t>(ci);
                } else {
                    float f = static_cast<float>(cf);
                    std::memcpy(&u, &f, 4);
                }
                elems[idx] = m_.c_u32(u);
            } else if (elem.kind() == TypeKind::F64) {
                double d = 0.0;
                if (is_ci) {
                    auto u = static_cast<uint64_t>(ci);
                    std::memcpy(&d, &u, 8);
                } else {
                    d = cf;
                }
                elems[idx] = m_.c_f64(d);
            } else {
                uint64_t u = 0;
                if (is_ci) {
                    u = static_cast<uint64_t>(ci);
                } else {
                    std::memcpy(&u, &cf, 8);
                }
                elems[idx] = m_.c_int(64, u);
            }
        }
        init_id = m_.c_composite(array_t, elems);
    }

    Id ptr_t = m_.t_pointer(spv::StorageClassFunction, array_t);
    Id var_id = m_.new_id();
    m_.register_value_type(var_id, ptr_t);
    m_.set_name(var_id, "local_" + std::to_string(var_id));
    Inst vinst(spv::OpVariable, ptr_t, var_id);
    vinst.lit(spv::StorageClassFunction);
    if (init_id) vinst.id(init_id);
    fn().blocks[0].insts.insert(fn().blocks[0].insts.begin() + static_cast<std::ptrdiff_t>(num_local_vars_++),
                                std::move(vinst));
    local_[inst.result()] = LocalRef{var_id, elem, 0, 0, init_id != 0};
}

Id SpirvISel::local_element_pointer(const LocalRef& ref, int64_t inst_offset, const Value* index, uint32_t scale,
                                    Type access) {
    auto esz = static_cast<uint32_t>(ref.elem.size_in_bytes());
    if (access.size_in_bytes() != esz) {
        fail("a " + std::to_string(access.size_in_bytes()) + "-byte local access of an array of " +
             std::string(ref.elem.name()));
    }
    int64_t const_bytes = ref.const_off + inst_offset;
    uint32_t shift = log2_of(esz);
    Id dyn = 0;
    auto add_dyn = [&](Id x) { dyn = dyn ? op(spv::OpIAdd, t_u32(), {dyn, x}) : x; };
    if (ref.dyn_off) {
        if (shift > 0) {
            const Id u32 = t_u32();
            add_dyn(op(spv::OpShiftRightLogical, u32, {ref.dyn_off, m_.c_u32(shift)}));
        } else {
            add_dyn(ref.dyn_off);
        }
    }
    if (index) {
        int64_t c = 0;
        if (const_int(index, &c)) {
            const_bytes += c * static_cast<int64_t>(scale);
        } else {
            Id x = as_u32(index, "local index");
            const Id u32 = t_u32();
            if (scale == esz) {
                add_dyn(x);
            } else if (scale > esz && (scale % esz) == 0) {
                add_dyn(op(spv::OpIMul, u32, {x, m_.c_u32(scale / esz)}));
            } else {
                Id b_off = scale > 1 ? op(spv::OpIMul, u32, {x, m_.c_u32(scale)}) : x;
                add_dyn(shift > 0 ? op(spv::OpShiftRightLogical, u32, {b_off, m_.c_u32(shift)}) : b_off);
            }
        }
    }
    if (const_bytes % esz != 0) {
        fail("local pointer offset " + std::to_string(const_bytes) + " is not a multiple of the element size " +
             std::to_string(esz));
    }
    int64_t const_index = const_bytes / esz;
    Id elem_idx = m_.c_u32(static_cast<uint32_t>(const_index));
    if (dyn) elem_idx = const_index ? op(spv::OpIAdd, t_u32(), {dyn, elem_idx}) : dyn;
    return op(spv::OpAccessChain, m_.t_pointer(spv::StorageClassFunction, scalar_type(ref.elem)), {ref.var, elem_idx});
}

void SpirvISel::lower_load(const brass::Instruction& inst) {
    Type t = inst.type();
    if (t.is_vector()) {
        lower_vload(inst);
        return;
    }
    if (auto it = local_.find(inst.operand(0)); it != local_.end()) {
        Id p = local_element_pointer(it->second, inst.offset(), nullptr, 1, t);
        Id elem_t = scalar_type(it->second.elem);
        Id v = op(spv::OpLoad, elem_t, {p});
        Id want = scalar_type(t);
        define(inst.result(), want == elem_t ? v : op(spv::OpBitcast, want, {v}));
        return;
    }
    Id base = id_of(inst.operand(0), "pointer");
    Id addr = address(base, inst.offset());
    if (t.is_half_float()) {
        m_.add_capability(spv::CapabilityStorageBuffer16BitAccess);
        Id i16_t = m_.t_int(16);
        Id raw = load_global(addr, i16_t, 2);
        define(inst.result(), op(spv::OpUConvert, t_u32(), {raw}));
        return;
    }
    define(inst.result(), load_global(addr, scalar_type(t), static_cast<uint32_t>(t.size_in_bytes())));
}

void SpirvISel::lower_store(const brass::Instruction& inst) {
    const Value* value = inst.operand(1);
    if (!inst.operand(0) || !value) malformed(inst, "missing operand");
    if (value->type().is_vector()) {
        lower_vstore(inst);
        return;
    }
    if (auto it = local_.find(inst.operand(0)); it != local_.end()) {
        if (it->second.const_init) return;
        Id p = local_element_pointer(it->second, inst.offset(), nullptr, 1, value->type());
        Id elem_t = scalar_type(it->second.elem);
        Id v = id_of(value, "value");
        if (scalar_type(value->type()) != elem_t) v = op(spv::OpBitcast, elem_t, {v});
        emit(Inst(spv::OpStore).id(p).id(v));
        return;
    }
    Id base = id_of(inst.operand(0), "pointer");
    Id addr = address(base, inst.offset());
    Type vt = value->type();
    Id v = id_of(value, "value");
    if (vt.is_half_float()) {
        m_.add_capability(spv::CapabilityStorageBuffer16BitAccess);
        Id i16_t = m_.t_int(16);
        store_global(addr, op(spv::OpUConvert, i16_t, {v}), i16_t, 2);
        return;
    }
    store_global(addr, v, scalar_type(vt), static_cast<uint32_t>(vt.size_in_bytes()));
}

// One 16-byte OpLoad per part (vec4 of 32-bit lanes, vec2 of 64-bit ones),
// or 4/8-byte part for narrow 8/16-bit vectors.
void SpirvISel::lower_vload(const brass::Instruction& inst) {
    Type t = inst.type();
    if (!t.is_vector()) malformed(inst, "vector load of a non-vector type");
    if (t.kind() == TypeKind::I8x16) m_.add_capability(spv::CapabilityStorageBuffer8BitAccess);
    else if (t.kind() == TypeKind::I16x8) m_.add_capability(spv::CapabilityStorageBuffer16BitAccess);
    Id base = id_of(inst.operand(0), "pointer");
    Id pt = part_type(t);
    const uint32_t parts_n = part_count(t);
    const uint32_t part_bytes = static_cast<uint32_t>(t.size_in_bytes() / parts_n);
    std::vector<Id> parts;
    for (uint32_t k = 0; k < parts_n; ++k) {
        parts.push_back(load_global(
            address(base, inst.offset() + static_cast<int64_t>(part_bytes) * static_cast<int64_t>(k)),
            pt, part_bytes));
    }
    define(inst.result(), std::move(parts));
}

void SpirvISel::lower_vstore(const brass::Instruction& inst) {
    const Value* value = inst.operand(1);
    if (!inst.operand(0) || !value) malformed(inst, "missing operand");
    Type t = value->type();
    if (!t.is_vector()) malformed(inst, "vector store of a non-vector value");
    if (t.kind() == TypeKind::I8x16) m_.add_capability(spv::CapabilityStorageBuffer8BitAccess);
    else if (t.kind() == TypeKind::I16x8) m_.add_capability(spv::CapabilityStorageBuffer16BitAccess);
    Id base = id_of(inst.operand(0), "pointer");
    const IdList parts = ids_of(value, "value");
    Id pt = part_type(t);
    const uint32_t part_bytes = static_cast<uint32_t>(t.size_in_bytes() / part_count(t));
    for (uint32_t k = 0; k < parts.size(); ++k) {
        store_global(
            address(base, inst.offset() + static_cast<int64_t>(part_bytes) * static_cast<int64_t>(k)),
            parts[k], pt, part_bytes);
    }
}

void SpirvISel::lower_load_indexed(const brass::Instruction& inst) {
    Type t = inst.type();
    if (t.is_vector()) malformed(inst, "indexed vector load");
    if (auto it = local_.find(inst.operand(0)); it != local_.end()) {
        Id p = local_element_pointer(it->second, inst.offset(), inst.operand(1), inst.scale(), t);
        Id elem_t = scalar_type(it->second.elem);
        Id v = op(spv::OpLoad, elem_t, {p});
        Id want = scalar_type(t);
        define(inst.result(), want == elem_t ? v : op(spv::OpBitcast, want, {v}));
        return;
    }
    Id addr = indexed_address(inst, inst.operand(0), inst.operand(1));
    if (t.is_half_float()) {
        m_.add_capability(spv::CapabilityStorageBuffer16BitAccess);
        Id i16_t = m_.t_int(16);
        Id raw = load_global(addr, i16_t, 2);
        define(inst.result(), op(spv::OpUConvert, t_u32(), {raw}));
        return;
    }
    define(inst.result(), load_global(addr, scalar_type(t), static_cast<uint32_t>(t.size_in_bytes())));
}

void SpirvISel::lower_store_indexed(const brass::Instruction& inst) {
    const Value* value = inst.operand(2);
    if (!value) malformed(inst, "missing value");
    if (value->type().is_vector()) malformed(inst, "indexed vector store");
    if (auto it = local_.find(inst.operand(0)); it != local_.end()) {
        Id p = local_element_pointer(it->second, inst.offset(), inst.operand(1), inst.scale(), value->type());
        Id elem_t = scalar_type(it->second.elem);
        Id v = id_of(value, "value");
        if (scalar_type(value->type()) != elem_t) v = op(spv::OpBitcast, elem_t, {v});
        emit(Inst(spv::OpStore).id(p).id(v));
        return;
    }
    Id addr = indexed_address(inst, inst.operand(0), inst.operand(1));
    Type vt = value->type();
    Id v = id_of(value, "value");
    if (vt.is_half_float()) {
        m_.add_capability(spv::CapabilityStorageBuffer16BitAccess);
        Id i16_t = m_.t_int(16);
        store_global(addr, op(spv::OpUConvert, i16_t, {v}), i16_t, 2);
        return;
    }
    store_global(addr, v, scalar_type(vt), static_cast<uint32_t>(vt.size_in_bytes()));
}

// ---------------------------------------------------------------------------
// Shared memory
// ---------------------------------------------------------------------------

const SpirvISel::SharedRef& SpirvISel::shared_ref(const Value* v, const char* what) const {
    auto it = shared_.find(v);
    if (it == shared_.end()) {
        fail(std::string(what) + " is not a shared-memory pointer; on SPIR-V the ptx_shared_* intrinsics take the result "
                                 "of ptx_shared_alloc_* (optionally offset with add), traced at compile time");
    }
    return it->second;
}

Id SpirvISel::shared_storage_type(Type elem) {
    if (elem == Type::i32x4()) return m_.t_vector(t_u32(), 4);
    if (elem.is_i16()) {
        m_.add_capability(spv::CapabilityInt16);
        return m_.t_int(16);
    }
    return scalar_type(elem);
}

// Pointer to element (ref + extra) of the Workgroup array. `extra` is a
// byte offset, or an element index when `extra_is_index`; either may be
// null. The access must have the array's element size (an i32 access of an
// f32 array is a bitcast; a 64-bit access of a 32-bit array is refused).
Id SpirvISel::shared_element_pointer(const SharedRef& ref, const Value* extra, bool extra_is_index, Type access) {
    auto esz = static_cast<uint32_t>(ref.elem.size_in_bytes());
    if (access.size_in_bytes() != esz) {
        fail("a " + std::to_string(access.size_in_bytes()) + "-byte shared access of an array of " +
             std::string(ref.elem.name()) + "; the SPIR-V Workgroup array is typed, so accesses must match its element size");
    }
    if (ref.const_off % esz != 0) {
        fail("shared pointer offset " + std::to_string(ref.const_off) + " is not a multiple of the element size " +
             std::to_string(esz));
    }
    uint32_t shift = log2_of(esz);
    int64_t const_index = ref.const_off / esz;
    Id dyn = 0;
    auto add_dyn = [&](Id x) { dyn = dyn ? op(spv::OpIAdd, t_u32(), {dyn, x}) : x; };
    if (ref.dyn_idx) {
        add_dyn(ref.dyn_idx);
    }
    if (ref.dyn_off) {
        const Id u32 = t_u32();
        add_dyn(op(spv::OpShiftRightLogical, u32, {ref.dyn_off, m_.c_u32(shift)}));
    }
    if (extra) {
        int64_t c = 0;
        if (const_int(extra, &c)) {
            if (!extra_is_index && c % esz != 0) {
                fail("shared byte offset " + std::to_string(c) + " is not a multiple of the element size " + std::to_string(esz));
            }
            const_index += extra_is_index ? c : c / esz;
        } else {
            Id x = as_u32(extra, extra_is_index ? "shared index" : "shared byte offset");
            const Id u32 = t_u32();
            add_dyn(extra_is_index ? x : op(spv::OpShiftRightLogical, u32, {x, m_.c_u32(shift)}));
        }
    }
    Id index = m_.c_u32(static_cast<uint32_t>(const_index));
    if (dyn) index = const_index ? op(spv::OpIAdd, t_u32(), {dyn, index}) : dyn;
    return op(spv::OpAccessChain, m_.t_pointer(spv::StorageClassWorkgroup, shared_storage_type(ref.elem)), {ref.var, index});
}

Id SpirvISel::shared_load(const SharedRef& ref, const Value* extra, bool extra_is_index, Type access) {
    if (ref.elem.is_i16()) {
        Id p = shared_element_pointer(ref, extra, extra_is_index, Type::i16());
        Id v = op(spv::OpLoad, shared_storage_type(ref.elem), {p});
        return op(spv::OpUConvert, t_u32(), {v});
    }
    Id p = shared_element_pointer(ref, extra, extra_is_index, access);
    Id elem_t = shared_storage_type(ref.elem);
    Id v = op(spv::OpLoad, elem_t, {p});
    Id want = (access == Type::i32x4()) ? elem_t : scalar_type(access);
    return want == elem_t ? v : op(spv::OpBitcast, want, {v});
}

void SpirvISel::shared_store(const SharedRef& ref, const Value* extra, bool extra_is_index, const Value* value) {
    if (!value) fail("shared store without a value");
    if (ref.elem.is_i16()) {
        Id p = shared_element_pointer(ref, extra, extra_is_index, Type::i16());
        Id elem_t = shared_storage_type(ref.elem);
        Id v = op(spv::OpUConvert, elem_t, {as_u32(value, "shared store value")});
        emit(Inst(spv::OpStore).id(p).id(v));
        return;
    }
    Id p = shared_element_pointer(ref, extra, extra_is_index, value->type());
    Id elem_t = shared_storage_type(ref.elem);
    Id v = id_of(value, "shared store value");
    if (value->type() != Type::i32x4() && scalar_type(value->type()) != elem_t) {
        v = op(spv::OpBitcast, elem_t, {v});
    }
    emit(Inst(spv::OpStore).id(p).id(v));
}

Id SpirvISel::shared_load_f32_from_v4(const SharedRef& ref, const Value* f32_index) {
    if (ref.elem != Type::i32x4()) {
        fail("ptx_shared_load_f32_from_v4 requires a ptx_shared_alloc_i32x4 pointer");
    }
    if ((ref.const_off % 4) != 0) {
        fail("ptx_shared_load_f32_from_v4 base offset must be 4-byte aligned");
    }
    Id idx = as_u32(f32_index, "f32 index");
    const Id u32 = t_u32();
    if (ref.const_off != 0) {
        idx = op(spv::OpIAdd, u32, {idx, m_.c_u32(static_cast<uint32_t>(ref.const_off / 4))});
    }
    if (ref.dyn_off) {
        Id d4 = op(spv::OpShiftRightLogical, u32, {ref.dyn_off, m_.c_u32(2)});
        idx = op(spv::OpIAdd, u32, {idx, d4});
    }
    Id v4_idx = op(spv::OpShiftRightLogical, u32, {idx, m_.c_u32(2)});
    if (ref.dyn_idx) {
        v4_idx = op(spv::OpIAdd, u32, {v4_idx, ref.dyn_idx});
    }
    Id lane = op(spv::OpBitwiseAnd, u32, {idx, m_.c_u32(3)});
    Id p = op(spv::OpAccessChain, m_.t_pointer(spv::StorageClassWorkgroup, u32), {ref.var, v4_idx, lane});
    Id bits = op(spv::OpLoad, u32, {p});
    return op(spv::OpBitcast, t_f32(), {bits});
}

} // namespace brass::spirv
