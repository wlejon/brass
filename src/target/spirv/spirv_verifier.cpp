// spirv::verify: the structural rules the SPIR-V backend relies on, checked
// on the typed module without spirv-val. It is not a replacement for
// spirv-val (the tests run both); it catches the mistakes an ISel bug would
// make -- undefined or duplicate ids, non-type result types, malformed
// blocks, phis that disagree with the CFG, a block named as the merge of two
// headers, a PhysicalStorageBuffer access without an alignment, a 64-bit type
// without its capability, an entry point whose interface misses a global.

#include <brass/target/spirv/spirv_ir.hpp>

#include <algorithm>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace brass::spirv {

namespace {

class Verifier {
public:
    explicit Verifier(const Module& m)
        : m_(m), defined_(m.bound(), 0), value_type_(m.bound(), 0), global_vars_(m.bound(), 0) {}

    std::vector<Diagnostic> run() {
        collect_definitions();
        check_globals();
        for (const Function& f : m_.functions) check_function(f);
        check_entry_points();
        check_capabilities();
        return std::move(diags_);
    }

private:
    const Module& m_;
    std::vector<Diagnostic> diags_;
    std::vector<uint8_t> defined_;
    std::vector<Id> value_type_;       // result id -> result type id
    std::vector<uint8_t> global_vars_;

    void report(const std::string& fn, Id block, size_t index, std::string msg, const Inst* inst = nullptr) {
        diags_.push_back(Diagnostic{fn, block, index, std::move(msg), inst ? to_string(*inst) : std::string()});
    }

    void define(Id id, const std::string& fn, Id block, size_t index, const Inst* inst) {
        if (id == 0 || id >= m_.bound()) {
            report(fn, block, index, "result id %" + std::to_string(id) + " is outside the id bound " +
                                         std::to_string(m_.bound()), inst);
            return;
        }
        if (defined_[id]) {
            report(fn, block, index, "id %" + std::to_string(id) + " is defined twice", inst);
            return;
        }
        defined_[id] = 1;
    }

    void collect_definitions() {
        for (const auto& imp : m_.ext_imports) define(imp.first, "", 0, 0, nullptr);
        for (size_t i = 0; i < m_.globals.size(); ++i) {
            const Inst& g = m_.globals[i];
            if (g.op != spv::OpTypeForwardPointer) define(g.result, "", 0, i, &g);
            if (g.type && g.result < value_type_.size()) value_type_[g.result] = g.type;
            if (g.op == spv::OpVariable) {
                bool must_list = m_.version() >= 0x00010400;
                if (!must_list && !g.operands.empty()) {
                    auto sc = static_cast<spv::StorageClass>(g.operands[0].value);
                    must_list = (sc == spv::StorageClassInput || sc == spv::StorageClassOutput);
                }
                if (must_list && g.result < global_vars_.size()) global_vars_[g.result] = 1;
            }
        }
        for (const Function& f : m_.functions) {
            define(f.id, f.name, 0, 0, nullptr);
            for (size_t i = 0; i < f.params.size(); ++i) {
                const Inst& p = f.params[i];
                define(p.result, f.name, 0, i, &p);
                if (p.result && p.type && p.result < value_type_.size()) value_type_[p.result] = p.type;
            }
            for (const Block& b : f.blocks) {
                define(b.label, f.name, b.label, 0, nullptr);
                for (size_t i = 0; i < b.insts.size(); ++i) {
                    const Inst& inst = b.insts[i];
                    if (inst.result) define(inst.result, f.name, b.label, i, &inst);
                    if (inst.result && inst.type && inst.result < value_type_.size()) value_type_[inst.result] = inst.type;
                }
            }
        }
    }

    void check_operands(const Inst& inst, const std::string& fn, Id block, size_t index) {
        if (inst.type && !m_.type_info(inst.type)) {
            report(fn, block, index, "result type %" + std::to_string(inst.type) + " is not a type", &inst);
        }
        for (const Operand& o : inst.operands) {
            if (o.is_id() && (o.value >= defined_.size() || !defined_[o.value])) {
                report(fn, block, index, "operand %" + std::to_string(o.value) + " is not defined", &inst);
            }
        }
    }

    void check_globals() {
        std::unordered_set<Id> has_desc_set;
        std::unordered_set<Id> has_binding;
        std::unordered_set<Id> has_io_decor;
        std::unordered_set<Id> struct_has_io_decor;
        for (const Inst& a : m_.annotations) {
            check_operands(a, "", 0, 0);
            if (a.op == spv::OpDecorate && a.operands.size() >= 2) {
                Id target = a.operands[0].value;
                auto dec = static_cast<spv::Decoration>(a.operands[1].value);
                if (dec == spv::DecorationDescriptorSet) has_desc_set.insert(target);
                if (dec == spv::DecorationBinding) has_binding.insert(target);
                if (dec == spv::DecorationBuiltIn || dec == spv::DecorationLocation) has_io_decor.insert(target);
                if (dec == spv::DecorationBlock) struct_has_io_decor.insert(target);
            } else if (a.op == spv::OpMemberDecorate && a.operands.size() >= 3) {
                auto dec = static_cast<spv::Decoration>(a.operands[2].value);
                if (dec == spv::DecorationBuiltIn || dec == spv::DecorationLocation) {
                    struct_has_io_decor.insert(a.operands[0].value);
                }
            }
        }
        for (size_t i = 0; i < m_.globals.size(); ++i) {
            const Inst& g = m_.globals[i];
            check_operands(g, "", 0, i);
            if (g.op == spv::OpTypeSampledImage && !g.operands.empty()) {
                const TypeInfo* img = m_.type_info(g.operands[0].value);
                if (!img || img->op != spv::OpTypeImage || img->sampled != 1) {
                    report("", 0, i, "OpTypeSampledImage base type must be a sampled OpTypeImage (Sampled=1)", &g);
                }
            } else if (g.op == spv::OpVariable && !g.operands.empty()) {
                auto sc = static_cast<spv::StorageClass>(g.operands[0].value);
                if (sc == spv::StorageClassUniformConstant) {
                    if (!has_desc_set.count(g.result) || !has_binding.count(g.result)) {
                        report("", 0, i, "UniformConstant variable %" + std::to_string(g.result) +
                                             " is missing DescriptorSet or Binding decoration", &g);
                    }
                } else if (sc == spv::StorageClassInput || sc == spv::StorageClassOutput) {
                    const TypeInfo* pt = m_.type_info(g.type);
                    Id pointee = pt ? pt->elem : 0;
                    if (!has_io_decor.count(g.result) && !struct_has_io_decor.count(pointee)) {
                        report("", 0, i, "stage Input/Output variable %" + std::to_string(g.result) +
                                             " is missing BuiltIn or Location decoration", &g);
                    }
                }
            }
        }
        for (const Inst& e : m_.execution_modes) check_operands(e, "", 0, 0);
    }

    const TypeInfo* type_of(Id value) const {
        if (value >= value_type_.size() || value_type_[value] == 0) return nullptr;
        return m_.type_info(value_type_[value]);
    }

    const TypeInfo* pointer_type_of(Id value) const {
        const TypeInfo* ti = type_of(value);
        return (ti && ti->op == spv::OpTypePointer) ? ti : nullptr;
    }

    void check_image_op(const Inst& inst, const std::string& fn, Id block, size_t index) {
        if (inst.op == spv::OpImageRead) {
            if (inst.operands.size() < 2) {
                report(fn, block, index, "OpImageRead requires image and coordinate operands", &inst);
                return;
            }
            const TypeInfo* img = type_of(inst.operands[0].value);
            if (!img || img->op != spv::OpTypeImage || img->sampled != 2) {
                report(fn, block, index, "OpImageRead image operand is not a storage OpTypeImage (Sampled=2)", &inst);
            }
            const TypeInfo* rt = m_.type_info(inst.type);
            if (!rt || rt->op != spv::OpTypeVector || rt->width != 4) {
                report(fn, block, index, "OpImageRead result type must be a 4-component vector", &inst);
            }
        } else if (inst.op == spv::OpImageWrite) {
            if (inst.operands.size() < 3) {
                report(fn, block, index, "OpImageWrite requires image, coordinate and texel operands", &inst);
                return;
            }
            const TypeInfo* img = type_of(inst.operands[0].value);
            if (!img || img->op != spv::OpTypeImage || img->sampled != 2) {
                report(fn, block, index, "OpImageWrite image operand is not a storage OpTypeImage (Sampled=2)", &inst);
            }
        } else if (inst.op == spv::OpImageSampleImplicitLod) {
            if (inst.operands.size() < 2) {
                report(fn, block, index, "OpImageSampleImplicitLod requires sampled image and coordinate", &inst);
                return;
            }
            const TypeInfo* simg = type_of(inst.operands[0].value);
            if (!simg || simg->op != spv::OpTypeSampledImage) {
                report(fn, block, index, "OpImageSampleImplicitLod operand 0 is not an OpTypeSampledImage", &inst);
            }
            const TypeInfo* rt = m_.type_info(inst.type);
            if (!rt || rt->op != spv::OpTypeVector || rt->width != 4) {
                report(fn, block, index, "OpImageSampleImplicitLod result type must be a 4-component vector", &inst);
            }
        } else if (inst.op == spv::OpImageSampleExplicitLod) {
            if (inst.operands.size() < 4) {
                report(fn, block, index, "OpImageSampleExplicitLod requires sampled image, coordinate, mask and LOD", &inst);
                return;
            }
            const TypeInfo* simg = type_of(inst.operands[0].value);
            if (!simg || simg->op != spv::OpTypeSampledImage) {
                report(fn, block, index, "OpImageSampleExplicitLod operand 0 is not an OpTypeSampledImage", &inst);
            }
            const TypeInfo* rt = m_.type_info(inst.type);
            if (!rt || rt->op != spv::OpTypeVector || rt->width != 4) {
                report(fn, block, index, "OpImageSampleExplicitLod result type must be a 4-component vector", &inst);
            }
        }
    }

    // OpLoad: pointer at operand 0, memory operands from 1; OpStore: pointer
    // at 0, object at 1, memory operands from 2.
    void check_memory_access(const Inst& inst, const std::string& fn, Id block, size_t index) {
        size_t mask_at = inst.op == spv::OpLoad ? 1 : 2;
        if (inst.operands.empty()) return;
        const TypeInfo* pt = pointer_type_of(inst.operands[0].value);
        if (!pt || pt->storage != spv::StorageClassPhysicalStorageBuffer) return;
        bool aligned = inst.operands.size() > mask_at + 1 &&
                       (inst.operands[mask_at].value & spv::MemoryAccessAlignedMask) != 0 &&
                       inst.operands[mask_at + 1].value != 0;
        if (!aligned) report(fn, block, index, "PhysicalStorageBuffer access without an Aligned memory operand", &inst);
    }

    static void successors(const Inst& term, std::vector<Id>& out) {
        if (term.op == spv::OpBranch && !term.operands.empty()) out.push_back(term.operands[0].value);
        if (term.op == spv::OpBranchConditional && term.operands.size() >= 3) {
            out.push_back(term.operands[1].value);
            out.push_back(term.operands[2].value);
        }
        if (term.op == spv::OpSwitch && term.operands.size() >= 2) {
            out.push_back(term.operands[1].value);
            for (size_t i = 2; i < term.operands.size(); ++i) {
                if (term.operands[i].is_id()) out.push_back(term.operands[i].value);
            }
        }
    }

    void check_function(const Function& f) {
        for (size_t i = 0; i < f.params.size(); ++i) check_operands(f.params[i], f.name, 0, i);
        if (f.blocks.empty()) {
            report(f.name, 0, 0, "function has no blocks");
            return;
        }
        constexpr uint32_t kNoBlock = ~0u;
        std::vector<uint32_t> label_to_idx(m_.bound(), kNoBlock);
        for (size_t bi = 0; bi < f.blocks.size(); ++bi) {
            if (f.blocks[bi].label < label_to_idx.size()) {
                label_to_idx[f.blocks[bi].label] = static_cast<uint32_t>(bi);
            }
        }
        std::vector<std::vector<Id>> preds(f.blocks.size());
        std::vector<Id> merge_of(f.blocks.size(), 0); // block idx -> declaring header label
        std::vector<Id> succ;
        succ.reserve(4);

        for (const Block& b : f.blocks) {
            if (b.insts.empty()) {
                report(f.name, b.label, 0, "block is empty");
                continue;
            }
            bool phis_done = false;
            for (size_t i = 0; i < b.insts.size(); ++i) {
                const Inst& inst = b.insts[i];
                check_operands(inst, f.name, b.label, i);
                bool last = i + 1 == b.insts.size();
                if (is_terminator(inst.op) != last) {
                    report(f.name, b.label, i, last ? "block does not end in a terminator"
                                                    : "terminator in the middle of a block", &inst);
                }
                if (inst.op == spv::OpPhi) {
                    if (phis_done) report(f.name, b.label, i, "OpPhi after a non-phi instruction", &inst);
                } else {
                    phis_done = true;
                }
                if (inst.op == spv::OpLoad || inst.op == spv::OpStore) check_memory_access(inst, f.name, b.label, i);
                if (inst.op == spv::OpImageRead || inst.op == spv::OpImageWrite ||
                    inst.op == spv::OpImageSampleImplicitLod ||
                    inst.op == spv::OpImageSampleExplicitLod) {
                    check_image_op(inst, f.name, b.label, i);
                }
                if (inst.op == spv::OpSelectionMerge || inst.op == spv::OpLoopMerge) {
                    check_merge(f, b, i, label_to_idx, merge_of);
                }
                if (is_terminator(inst.op)) {
                    succ.clear();
                    successors(inst, succ);
                    for (Id s : succ) {
                        const uint32_t s_idx = s < label_to_idx.size() ? label_to_idx[s] : kNoBlock;
                        if (s_idx == kNoBlock) {
                            report(f.name, b.label, i, "branch target %" + std::to_string(s) + " is not a block of the function", &inst);
                        } else {
                            auto& ps = preds[s_idx];
                            if (std::find(ps.begin(), ps.end(), b.label) == ps.end()) {
                                ps.push_back(b.label);
                            }
                        }
                    }
                }
            }
        }
        if (!preds[0].empty()) {
            report(f.name, f.blocks.front().label, 0, "the entry block is the target of a branch");
        }
        std::vector<Id> parents_buf;
        std::vector<Id> expected_buf;
        for (size_t bi = 0; bi < f.blocks.size(); ++bi) {
            check_phis(f, f.blocks[bi], preds[bi], parents_buf, expected_buf);
        }
    }

    void check_merge(const Function& f, const Block& b, size_t i, const std::vector<uint32_t>& label_to_idx,
                     std::vector<Id>& merge_of) {
        constexpr uint32_t kNoBlock = ~0u;
        const Inst& inst = b.insts[i];
        bool loop = inst.op == spv::OpLoopMerge;
        if (i + 2 != b.insts.size()) {
            report(f.name, b.label, i, "merge instruction is not immediately before the terminator", &inst);
            return;
        }
        spv::Op next = b.insts[i + 1].op;
        bool ok_next = loop ? (next == spv::OpBranch || next == spv::OpBranchConditional)
                            : (next == spv::OpBranchConditional || next == spv::OpSwitch);
        if (!ok_next) report(f.name, b.label, i, std::string("merge instruction followed by ") + op_name(next), &inst);
        size_t targets = loop ? 2 : 1;
        for (size_t k = 0; k < targets && k < inst.operands.size(); ++k) {
            Id t = inst.operands[k].value;
            const uint32_t t_idx = t < label_to_idx.size() ? label_to_idx[t] : kNoBlock;
            if (t_idx == kNoBlock) {
                report(f.name, b.label, i, "merge/continue target %" + std::to_string(t) + " is not a block of the function", &inst);
                continue;
            }
            if (k == 1) continue; // a continue target may also be reached otherwise; only merges must be unique
            if (merge_of[t_idx] != 0) {
                report(f.name, b.label, i, "block %" + std::to_string(t) + " is already the merge block of header %" +
                                               std::to_string(merge_of[t_idx]), &inst);
            } else {
                merge_of[t_idx] = b.label;
            }
        }
    }

    void check_phis(const Function& f, const Block& b, const std::vector<Id>& preds,
                    std::vector<Id>& parents, std::vector<Id>& expected) {
        if (b.insts.empty() || b.insts[0].op != spv::OpPhi) return;
        expected = preds;
        std::sort(expected.begin(), expected.end());
        for (size_t i = 0; i < b.insts.size() && b.insts[i].op == spv::OpPhi; ++i) {
            const Inst& phi = b.insts[i];
            if (phi.operands.size() % 2 != 0) {
                report(f.name, b.label, i, "OpPhi operands are not (value, parent) pairs", &phi);
                continue;
            }
            const size_t n_pairs = phi.operands.size() / 2;
            bool ok = (n_pairs == expected.size());
            if (ok) {
                parents.clear();
                parents.reserve(n_pairs);
                for (size_t k = 1; k < phi.operands.size(); k += 2) parents.push_back(phi.operands[k].value);
                std::sort(parents.begin(), parents.end());
                ok = (parents == expected);
            }
            if (!ok) {
                report(f.name, b.label, i, "OpPhi parents do not match the block's " + std::to_string(preds.size()) +
                                               " predecessor(s)", &phi);
            }
        }
    }

    void check_entry_points() {
        std::vector<uint8_t> listed(m_.bound(), 0);
        for (const EntryPoint& ep : m_.entry_points) {
            auto fit = std::find_if(m_.functions.begin(), m_.functions.end(),
                                    [&](const Function& f) { return f.id == ep.function; });
            if (fit == m_.functions.end()) {
                report("", 0, 0, "entry point '" + ep.name + "' names a function that does not exist");
                continue;
            }
            for (Id id : ep.interface_ids) {
                if (id < listed.size()) listed[id] = 1;
            }
            std::set<Id> missing;
            for (const Block& b : fit->blocks) {
                for (const Inst& inst : b.insts) {
                    for (const Operand& o : inst.operands) {
                        if (o.is_id() && o.value < global_vars_.size() && global_vars_[o.value] && !listed[o.value]) {
                            missing.insert(o.value);
                        }
                    }
                }
            }
            for (Id id : ep.interface_ids) {
                if (id < listed.size()) listed[id] = 0;
            }
            for (Id v : missing) {
                report(fit->name, 0, 0, "global variable %" + std::to_string(v) + " is used but not in the entry point interface");
            }
            bool has_local_size = false;
            bool has_origin = false;
            for (const Inst& em : m_.execution_modes) {
                if (em.operands.size() < 2 || em.operands[0].value != ep.function) continue;
                auto mode = static_cast<spv::ExecutionMode>(em.operands[1].value);
                if (mode == spv::ExecutionModeLocalSize || mode == spv::ExecutionModeLocalSizeId) has_local_size = true;
                if (mode == spv::ExecutionModeOriginUpperLeft || mode == spv::ExecutionModeOriginLowerLeft) has_origin = true;
            }
            if ((ep.model == spv::ExecutionModelVertex || ep.model == spv::ExecutionModelFragment) && has_local_size) {
                report(fit->name, 0, 0, "graphics entry point '" + ep.name + "' must not declare LocalSize execution mode");
            }
            if (ep.model == spv::ExecutionModelFragment && !has_origin) {
                report(fit->name, 0, 0, "Fragment entry point '" + ep.name + "' requires OriginUpperLeft (or OriginLowerLeft) execution mode");
            }
        }
    }

    void check_capabilities() {
        for (const Inst& g : m_.globals) {
            if (g.op == spv::OpTypeInt && !g.operands.empty() && g.operands[0].value == 64 &&
                !m_.has_capability(spv::CapabilityInt64)) {
                report("", 0, 0, "64-bit integer type without the Int64 capability", &g);
            }
            if (g.op == spv::OpTypeFloat && !g.operands.empty() && g.operands[0].value == 64 &&
                !m_.has_capability(spv::CapabilityFloat64)) {
                report("", 0, 0, "64-bit float type without the Float64 capability", &g);
            }
            if ((g.op == spv::OpTypeRayQueryKHR || g.op == spv::OpTypeAccelerationStructureKHR) &&
                !m_.has_capability(spv::CapabilityRayQueryKHR)) {
                report("", 0, 0, "ray-query or acceleration-structure type without the RayQueryKHR capability", &g);
            }
        }
    }
};

} // namespace

std::vector<Diagnostic> verify(const Module& m) {
    return Verifier(m).run();
}

std::string format_diagnostics(const std::vector<Diagnostic>& diags) {
    std::ostringstream os;
    for (const Diagnostic& d : diags) {
        os << "spirv verify";
        if (!d.function.empty()) os << " [" << d.function << "]";
        if (d.block) os << " block %" << d.block << " #" << d.index;
        os << ": " << d.message;
        if (!d.inst_text.empty()) os << "\n    " << d.inst_text;
        os << "\n";
    }
    return os.str();
}

} // namespace brass::spirv
