#include "cache/function_cache.hpp"

#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace brass::cache {

namespace {

constexpr uint32_t kFnArtifactMagic = 0x314E4642u; // "BFN1"
constexpr uint32_t kFnArtifactVersion = 1;
constexpr std::string_view kEntryCellPrefix = "__bronze_entry_";

struct Writer {
    std::vector<uint8_t> buf;

    void u8(uint8_t v) { buf.push_back(v); }
    void b(bool v) { buf.push_back(v ? 1u : 0u); }
    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>(v >> (i * 8)));
    }
    void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }
    void u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>(v >> (i * 8)));
    }
    void i64(int64_t v) { u64(static_cast<uint64_t>(v)); }
    void str(std::string_view s) {
        u32(static_cast<uint32_t>(s.size()));
        const auto* p = reinterpret_cast<const uint8_t*>(s.data());
        buf.insert(buf.end(), p, p + s.size());
    }
    void bytes(std::span<const uint8_t> data) {
        u32(static_cast<uint32_t>(data.size()));
        buf.insert(buf.end(), data.begin(), data.end());
    }
};

struct Reader {
    const uint8_t* p = nullptr;
    const uint8_t* end = nullptr;
    bool ok = true;

    explicit Reader(std::span<const uint8_t> data) : p(data.data()), end(data.data() + data.size()) {}

    bool take(size_t n) {
        if (!ok || static_cast<size_t>(end - p) < n) {
            ok = false;
            return false;
        }
        return true;
    }
    uint8_t u8() {
        if (!take(1)) return 0;
        return *p++;
    }
    bool b() { return u8() != 0; }
    uint32_t u32() {
        if (!take(4)) return 0;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(p[i]) << (i * 8);
        p += 4;
        return v;
    }
    int32_t i32() { return static_cast<int32_t>(u32()); }
    uint64_t u64() {
        if (!take(8)) return 0;
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (i * 8);
        p += 8;
        return v;
    }
    int64_t i64() { return static_cast<int64_t>(u64()); }
    std::string str() {
        const uint32_t n = u32();
        if (!take(n)) return {};
        std::string s(reinterpret_cast<const char*>(p), n);
        p += n;
        return s;
    }
    std::vector<uint8_t> bytes() {
        const uint32_t n = u32();
        if (!take(n)) return {};
        std::vector<uint8_t> out(p, p + n);
        p += n;
        return out;
    }
    uint32_t count(size_t min_bytes_per_elem) {
        const uint32_t n = u32();
        if (!ok) return 0;
        const size_t rem = static_cast<size_t>(end - p);
        if (min_bytes_per_elem > 0 && static_cast<size_t>(n) > rem / min_bytes_per_elem) {
            ok = false;
            return 0;
        }
        return n;
    }
    bool at_end() const noexcept { return ok && p == end; }
};

struct SymSubst {
    std::string fn_name;
    std::string fn_cold;
    std::string fn_hot;
    std::string fn_entry_cell;
    std::string wrap_callee;
    std::string wrap_entry_cell;
    std::string wb_stub;
    const std::vector<std::string>* syms = nullptr;
    std::unordered_map<std::string_view, std::string> sym_to_ph;

    SymSubst(std::string_view fn, const FunctionCacheMapping& mapping)
        : fn_name(fn),
          fn_cold(std::string(fn) + ".cold"),
          fn_hot(std::string(fn) + ".hot"),
          fn_entry_cell(std::string(kEntryCellPrefix) + std::string(fn)),
          wrap_callee(mapping.wrap_callee),
          wrap_entry_cell(mapping.wrap_callee.empty()
                              ? std::string{}
                              : std::string(kEntryCellPrefix) + mapping.wrap_callee),
          wb_stub(mapping.wb_stub),
          syms(&mapping.syms) {
        sym_to_ph.reserve(mapping.syms.size());
        for (size_t i = 0; i < mapping.syms.size(); ++i) {
            sym_to_ph.emplace(mapping.syms[i], "<SYM" + std::to_string(i) + ">");
        }
    }

    std::string_view to_placeholder(std::string_view s) const noexcept {
        if (s.empty()) return s;
        if (s == fn_name) return "<SELF>";
        if (s == fn_entry_cell) return "__bronze_entry_<SELF>";
        if (!wrap_callee.empty()) {
            if (s == wrap_callee) return "<WRAP_CALLEE>";
            if (s == wrap_entry_cell) return "__bronze_entry_<WRAP_CALLEE>";
        }
        if (!wb_stub.empty() && s == wb_stub) return "<WB_STUB>";
        if (auto it = sym_to_ph.find(s); it != sym_to_ph.end()) return it->second;
        if (s == fn_cold) return "<SELF>.cold";
        if (s == fn_hot) return "<SELF>.hot";
        return s;
    }

    std::string from_placeholder(const std::string& s, bool& ok) const {
        if (s == "<SELF>") return fn_name;
        if (s == "<SELF>.cold") return fn_cold;
        if (s == "<SELF>.hot") return fn_hot;
        if (s == "__bronze_entry_<SELF>") return fn_entry_cell;
        if (s == "<WRAP_CALLEE>") {
            if (wrap_callee.empty()) {
                ok = false;
                return {};
            }
            return wrap_callee;
        }
        if (s == "__bronze_entry_<WRAP_CALLEE>") {
            if (wrap_callee.empty()) {
                ok = false;
                return {};
            }
            return wrap_entry_cell;
        }
        if (s == "<WB_STUB>") {
            if (wb_stub.empty()) {
                ok = false;
                return {};
            }
            return wb_stub;
        }
        if (s.size() > 5 && s.compare(0, 4, "<SYM") == 0 && s.back() == '>') {
            if (s.size() > 6 && s[4] == '0') {
                ok = false;
                return {};
            }
            size_t idx = 0;
            for (size_t i = 4; i + 1 < s.size(); ++i) {
                const char c = s[i];
                if (c < '0' || c > '9') {
                    ok = false;
                    return {};
                }
                const size_t digit = static_cast<size_t>(c - '0');
                if (idx > (SIZE_MAX - digit) / 10) {
                    ok = false;
                    return {};
                }
                idx = idx * 10 + digit;
            }
            if (!syms || idx >= syms->size()) {
                ok = false;
                return {};
            }
            return (*syms)[idx];
        }
        return s;
    }
};

struct LocalDebugBuilder {
    const DebugContext& src;
    std::vector<std::string> files;
    std::unordered_map<uint32_t, uint32_t> file_map;
    std::vector<InlinedScope> scopes;
    std::unordered_map<uint32_t, uint32_t> scope_map;

    explicit LocalDebugBuilder(const DebugContext& s) : src(s) {}

    uint32_t map_file(uint32_t src_id) {
        if (src_id == 0 || src_id > src.file_count()) return 0;
        auto [it, inserted] = file_map.emplace(src_id, 0u);
        if (inserted) {
            files.push_back(src.get_file(src_id));
            it->second = static_cast<uint32_t>(files.size());
        }
        return it->second;
    }

    uint32_t map_scope(uint32_t src_id) {
        if (src_id == 0) return 0;
        auto it = scope_map.find(src_id);
        if (it != scope_map.end()) return it->second;
        const InlinedScope* sc = src.get_inlined_scope(src_id);
        if (!sc) return 0;
        // Map parent first so `scopes` is parent-before-child.
        const uint32_t parent_local = map_scope(sc->parent_inlined_at_id);
        DebugLoc cs = sc->callsite_loc;
        cs.file_id = map_file(cs.file_id);
        cs.inlined_at_id = map_scope(cs.inlined_at_id);
        scopes.emplace_back(sc->callee_name, cs, parent_local);
        const uint32_t local_id = static_cast<uint32_t>(scopes.size());
        scope_map.emplace(src_id, local_id);
        return local_id;
    }

    DebugLoc map_loc(DebugLoc loc) {
        loc.file_id = map_file(loc.file_id);
        loc.inlined_at_id = map_scope(loc.inlined_at_id);
        return loc;
    }
};

void write_one_emitted(Writer& w, const object::detail::EmittedFunction& fn,
                       const SymSubst& sub, LocalDebugBuilder& dbg) {
    w.b(fn.emitted);
    w.u32(fn.alignment);
    w.u8(static_cast<uint8_t>(fn.symbol_binding));
    w.str(sub.to_placeholder(fn.local_alias_name));
    w.bytes(fn.code);

    w.u32(static_cast<uint32_t>(fn.relocations.size()));
    for (const auto& r : fn.relocations) {
        w.u64(r.offset);
        w.u8(static_cast<uint8_t>(r.kind));
        w.str(sub.to_placeholder(r.symbol_name));
        w.i64(r.addend);
    }

    const object::CompiledFunctionInfo& cfi = fn.info;
    w.str(sub.to_placeholder(cfi.name));
    w.str(sub.to_placeholder(cfi.cold_parent));
    w.u64(cfi.text_size);
    w.u64(cfi.prologue_size);
    w.u8(static_cast<uint8_t>(cfi.return_type.kind()));
    w.u32(static_cast<uint32_t>(cfi.param_types.size()));
    for (Type t : cfi.param_types) w.u8(static_cast<uint8_t>(t.kind()));

    // FrameInfo
    const codegen::FrameInfo& fi = cfi.frame_info;
    w.u64(fi.num_spill_slots);
    w.u64(fi.local_frame_bytes);
    w.u32(static_cast<uint32_t>(fi.tagged_locals.size()));
    for (const auto& [off, bytes] : fi.tagged_locals) {
        w.u32(off);
        w.u32(bytes);
    }
    w.u32(static_cast<uint32_t>(fi.spill_slot_is_gcref.size()));
    for (bool g : fi.spill_slot_is_gcref) w.b(g);
    w.u32(static_cast<uint32_t>(fi.constant_slots.size()));
    for (const auto& [slot, val] : fi.constant_slots) {
        w.i32(slot);
        w.i64(val);
    }
    w.u32(fi.saved_callee_gprs);
    w.u32(fi.saved_callee_xmms);
    w.u64(fi.outgoing_arg_space);
    w.u64(fi.total_frame_size);
    w.b(fi.has_calls);
    w.b(fi.has_stack_args);
    w.b(fi.is_leaf);

    // Safepoints
    w.u32(static_cast<uint32_t>(cfi.safepoints.size()));
    for (const auto& sp : cfi.safepoints) {
        w.u64(sp.code_offset);
        w.u32(sp.safepoint_id);
        w.u32(static_cast<uint32_t>(sp.live_gcref_spill_offsets.size()));
        for (int32_t off : sp.live_gcref_spill_offsets) w.i32(off);
        w.u32(static_cast<uint32_t>(sp.live_gcref_registers.size()));
        for (x64::GPR r : sp.live_gcref_registers) w.u8(static_cast<uint8_t>(r));
    }

    // FunctionStackMap
    const FunctionStackMap& sm = cfi.stack_map;
    w.str(sub.to_placeholder(sm.function_name));
    w.u32(sm.code_size);
    w.i32(sm.slot_area_lo);
    w.i32(sm.slot_area_hi);
    w.b(sm.records_sorted);
    w.u32(static_cast<uint32_t>(sm.records.size()));
    for (const auto& rec : sm.records) {
        w.u32(rec.instruction_offset);
        w.u32(rec.frame_size);
        w.u32(rec.safepoint_id);
        w.u32(static_cast<uint32_t>(rec.roots.size()));
        for (const auto& root : rec.roots) {
            w.u8(static_cast<uint8_t>(root.kind));
            w.i32(root.offset_from_rbp);
            w.u8(static_cast<uint8_t>(root.reg.reg_class));
            w.u8(root.reg.code);
            w.u8(static_cast<uint8_t>(root.value));
        }
    }

    // ResumeTable
    const auto& rentries = cfi.resume_table.entries();
    w.u32(static_cast<uint32_t>(rentries.size()));
    for (const auto& re : rentries) {
        w.u32(re.resume_id);
        w.u64(re.code_offset);
        w.str(re.block_name);
    }

    // PatchSites
    w.u32(static_cast<uint32_t>(cfi.patch_sites.size()));
    for (const auto& ps : cfi.patch_sites) {
        w.str(sub.to_placeholder(ps.name));
        w.u8(static_cast<uint8_t>(ps.kind));
        w.u64(ps.code_offset);
        w.u64(ps.imm_offset);
        w.u64(ps.inst_size);
        w.i64(ps.initial_value);
        w.str(sub.to_placeholder(ps.target_symbol));
    }

    // ExceptionTable
    const runtime::FunctionExceptionTable& et = cfi.exception_table;
    w.str(sub.to_placeholder(et.function_name()));
    w.u32(et.code_size());
    w.u32(et.frame_size());
    w.u32(et.saved_callee_gprs());
    w.u32(static_cast<uint32_t>(et.scopes().size()));
    for (const auto& sc : et.scopes()) {
        w.u32(sc.begin_offset);
        w.u32(sc.end_offset);
        w.u32(sc.landing_pad_offset);
    }

    // StackAdjustRegions
    w.u32(static_cast<uint32_t>(cfi.stack_adjust_regions.size()));
    for (const auto& reg : cfi.stack_adjust_regions) {
        w.u32(reg.begin);
        w.u32(reg.end);
        w.u32(reg.bytes);
    }

    // CodegenStats
    const codegen::CodegenStats& st = cfi.codegen_stats;
    w.u64(st.total_insts); w.u64(st.hot_insts); w.u64(st.cold_insts);
    w.u64(st.hot_spill_loads); w.u64(st.hot_spill_stores);
    w.u64(st.cold_spill_loads); w.u64(st.cold_spill_stores);
    w.u64(st.hot_reg_moves); w.u64(st.cold_reg_moves);
    w.u64(st.hot_movabs); w.u64(st.cold_movabs);
    w.u64(st.hot_rip_pool_loads); w.u64(st.cold_rip_pool_loads);
    w.u64(st.hot_pinned_loads); w.u64(st.cold_pinned_loads);
    w.u64(st.hot_folded_spills); w.u64(st.cold_folded_spills);
    w.u64(st.spill_slots);
    w.u64(st.prologue_bytes); w.u64(st.hot_bytes); w.u64(st.cold_bytes);
    w.u64(st.align_pad_bytes); w.u64(st.const_pool_bytes);
    w.u64(st.reg_moves_eliminated); w.u64(st.reloads_reused);
    w.u64(st.load_after_store_eliminated);

    // FunctionDebugTable (remapped to function-local file & inlined scope IDs)
    const FunctionDebugTable& dt = fn.debug_table;
    w.str(sub.to_placeholder(dt.function_name()));
    w.u32(dt.code_size());
    w.u32(dbg.map_file(dt.decl_file()));
    w.u32(dt.decl_line());
    w.u32(dt.prologue_size());
    w.u32(static_cast<uint32_t>(dt.line_entries().size()));
    for (const auto& le : dt.line_entries()) {
        const DebugLoc m = dbg.map_loc(le.loc);
        w.u32(le.code_offset);
        w.u32(m.file_id);
        w.u32(m.line);
        w.u32(m.column);
        w.u32(m.inlined_at_id);
    }
    w.u32(static_cast<uint32_t>(dt.variables().size()));
    for (const auto& dv : dt.variables()) {
        w.str(dv.name);
        w.i32(dv.stack_offset);
        w.u32(dv.type_index);
        w.b(dv.is_parameter);
        w.u32(dbg.map_file(dv.decl_file));
        w.u32(dv.decl_line);
        w.u32(dv.decl_column);
    }
}

bool read_one_emitted(Reader& r, object::detail::EmittedFunction& out,
                      const CallingConvention& cc, const SymSubst& sub) {
    out.emitted = r.b();
    out.alignment = r.u32();
    out.symbol_binding = static_cast<object::SymbolBinding>(r.u8());
    out.local_alias_name = sub.from_placeholder(r.str(), r.ok);
    out.code = r.bytes();

    const uint32_t reloc_n = r.count(21);
    if (!r.ok) return false;
    out.relocations.resize(reloc_n);
    for (uint32_t i = 0; i < reloc_n; ++i) {
        auto& rel = out.relocations[i];
        rel.offset = static_cast<size_t>(r.u64());
        rel.kind = static_cast<object::RelocKind>(r.u8());
        rel.symbol_name = sub.from_placeholder(r.str(), r.ok);
        rel.addend = r.i64();
        rel.symbol_index = 0;
        if (!r.ok || rel.offset >= out.code.size()) return false;
    }

    object::CompiledFunctionInfo& cfi = out.info;
    cfi.name = sub.from_placeholder(r.str(), r.ok);
    cfi.cold_parent = sub.from_placeholder(r.str(), r.ok);
    cfi.text_size = static_cast<size_t>(r.u64());
    cfi.prologue_size = static_cast<size_t>(r.u64());
    cfi.return_type = Type(static_cast<TypeKind>(r.u8()));
    const uint32_t param_n = r.count(1);
    if (!r.ok) return false;
    cfi.param_types.resize(param_n);
    for (uint32_t i = 0; i < param_n; ++i) {
        cfi.param_types[i] = Type(static_cast<TypeKind>(r.u8()));
    }
    cfi.cc = cc;

    // FrameInfo
    codegen::FrameInfo& fi = cfi.frame_info;
    fi.num_spill_slots = static_cast<size_t>(r.u64());
    fi.local_frame_bytes = static_cast<size_t>(r.u64());
    const uint32_t tl_n = r.count(8);
    if (!r.ok) return false;
    fi.tagged_locals.resize(tl_n);
    for (uint32_t i = 0; i < tl_n; ++i) {
        fi.tagged_locals[i].first = r.u32();
        fi.tagged_locals[i].second = r.u32();
    }
    const uint32_t gcr_n = r.count(1);
    if (!r.ok) return false;
    fi.spill_slot_is_gcref.resize(gcr_n);
    for (uint32_t i = 0; i < gcr_n; ++i) fi.spill_slot_is_gcref[i] = r.b();
    const uint32_t cs_n = r.count(12);
    if (!r.ok) return false;
    fi.constant_slots.resize(cs_n);
    for (uint32_t i = 0; i < cs_n; ++i) {
        fi.constant_slots[i].first = r.i32();
        fi.constant_slots[i].second = r.i64();
    }
    fi.saved_callee_gprs = r.u32();
    fi.saved_callee_xmms = r.u32();
    fi.outgoing_arg_space = static_cast<size_t>(r.u64());
    fi.total_frame_size = static_cast<size_t>(r.u64());
    fi.has_calls = r.b();
    fi.has_stack_args = r.b();
    fi.is_leaf = r.b();

    // Safepoints
    const uint32_t sp_n = r.count(20);
    if (!r.ok) return false;
    cfi.safepoints.resize(sp_n);
    for (uint32_t i = 0; i < sp_n; ++i) {
        auto& sp = cfi.safepoints[i];
        sp.code_offset = static_cast<size_t>(r.u64());
        sp.safepoint_id = r.u32();
        const uint32_t off_n = r.count(4);
        if (!r.ok) return false;
        sp.live_gcref_spill_offsets.resize(off_n);
        for (uint32_t j = 0; j < off_n; ++j) sp.live_gcref_spill_offsets[j] = r.i32();
        const uint32_t reg_n = r.count(1);
        if (!r.ok) return false;
        sp.live_gcref_registers.resize(reg_n);
        for (uint32_t j = 0; j < reg_n; ++j) sp.live_gcref_registers[j] = static_cast<x64::GPR>(r.u8());
    }

    // FunctionStackMap
    FunctionStackMap& sm = cfi.stack_map;
    sm.function_name = sub.from_placeholder(r.str(), r.ok);
    sm.code_size = r.u32();
    sm.slot_area_lo = r.i32();
    sm.slot_area_hi = r.i32();
    sm.records_sorted = r.b();
    const uint32_t sm_n = r.count(16);
    if (!r.ok) return false;
    sm.records.resize(sm_n);
    for (uint32_t i = 0; i < sm_n; ++i) {
        auto& rec = sm.records[i];
        rec.instruction_offset = r.u32();
        rec.frame_size = r.u32();
        rec.safepoint_id = r.u32();
        const uint32_t root_n = r.count(8);
        if (!r.ok) return false;
        rec.roots.resize(root_n);
        for (uint32_t j = 0; j < root_n; ++j) {
            auto& root = rec.roots[j];
            root.kind = static_cast<StackMapRootKind>(r.u8());
            root.offset_from_rbp = r.i32();
            root.reg.reg_class = static_cast<codegen::RegClass>(r.u8());
            root.reg.code = r.u8();
            root.value = static_cast<StackMapValueKind>(r.u8());
        }
    }

    // ResumeTable
    const uint32_t rt_n = r.count(16);
    if (!r.ok) return false;
    for (uint32_t i = 0; i < rt_n; ++i) {
        const uint32_t rid = r.u32();
        const size_t off = static_cast<size_t>(r.u64());
        const std::string bname = r.str();
        if (!r.ok) return false;
        cfi.resume_table.add_entry(rid, off, bname);
    }

    // PatchSites
    const uint32_t ps_n = r.count(41);
    if (!r.ok) return false;
    cfi.patch_sites.resize(ps_n);
    for (uint32_t i = 0; i < ps_n; ++i) {
        auto& ps = cfi.patch_sites[i];
        ps.name = sub.from_placeholder(r.str(), r.ok);
        ps.kind = static_cast<runtime::PatchKind>(r.u8());
        ps.code_offset = static_cast<size_t>(r.u64());
        ps.imm_offset = static_cast<size_t>(r.u64());
        ps.inst_size = static_cast<size_t>(r.u64());
        ps.initial_value = r.i64();
        ps.target_symbol = sub.from_placeholder(r.str(), r.ok);
        if (!r.ok) return false;
    }

    // ExceptionTable
    const std::string et_name = sub.from_placeholder(r.str(), r.ok);
    const uint32_t et_code_sz = r.u32();
    runtime::FunctionExceptionTable et(et_name, 0, et_code_sz);
    et.set_frame_size(r.u32());
    et.set_saved_callee_gprs(r.u32());
    const uint32_t sc_n = r.count(12);
    if (!r.ok) return false;
    for (uint32_t i = 0; i < sc_n; ++i) {
        const uint32_t b = r.u32();
        const uint32_t e = r.u32();
        const uint32_t lp = r.u32();
        if (!r.ok) return false;
        et.add_scope(b, e, lp);
    }
    cfi.exception_table = std::move(et);

    // StackAdjustRegions
    const uint32_t sar_n = r.count(12);
    if (!r.ok) return false;
    cfi.stack_adjust_regions.resize(sar_n);
    for (uint32_t i = 0; i < sar_n; ++i) {
        cfi.stack_adjust_regions[i].begin = r.u32();
        cfi.stack_adjust_regions[i].end = r.u32();
        cfi.stack_adjust_regions[i].bytes = r.u32();
    }

    // CodegenStats
    codegen::CodegenStats& st = cfi.codegen_stats;
    st.total_insts = r.u64(); st.hot_insts = r.u64(); st.cold_insts = r.u64();
    st.hot_spill_loads = r.u64(); st.hot_spill_stores = r.u64();
    st.cold_spill_loads = r.u64(); st.cold_spill_stores = r.u64();
    st.hot_reg_moves = r.u64(); st.cold_reg_moves = r.u64();
    st.hot_movabs = r.u64(); st.cold_movabs = r.u64();
    st.hot_rip_pool_loads = r.u64(); st.cold_rip_pool_loads = r.u64();
    st.hot_pinned_loads = r.u64(); st.cold_pinned_loads = r.u64();
    st.hot_folded_spills = r.u64(); st.cold_folded_spills = r.u64();
    st.spill_slots = r.u64();
    st.prologue_bytes = r.u64(); st.hot_bytes = r.u64(); st.cold_bytes = r.u64();
    st.align_pad_bytes = r.u64(); st.const_pool_bytes = r.u64();
    st.reg_moves_eliminated = r.u64(); st.reloads_reused = r.u64();
    st.load_after_store_eliminated = r.u64();

    // FunctionDebugTable
    out.debug_table.set_function_name(sub.from_placeholder(r.str(), r.ok));
    out.debug_table.set_code_size(r.u32());
    out.debug_table.set_decl_file(r.u32());
    out.debug_table.set_decl_line(r.u32());
    out.debug_table.set_prologue_size(r.u32());
    const uint32_t le_n = r.count(20);
    if (!r.ok) return false;
    std::vector<DebugLineEntry> lines(le_n);
    for (uint32_t i = 0; i < le_n; ++i) {
        lines[i].code_offset = r.u32();
        lines[i].loc.file_id = r.u32();
        lines[i].loc.line = r.u32();
        lines[i].loc.column = r.u32();
        lines[i].loc.inlined_at_id = r.u32();
    }
    out.debug_table.set_line_entries(std::move(lines));
    const uint32_t dv_n = r.count(25);
    if (!r.ok) return false;
    std::vector<DebugVariable> vars(dv_n);
    for (uint32_t i = 0; i < dv_n; ++i) {
        vars[i].name = r.str();
        vars[i].stack_offset = r.i32();
        vars[i].type_index = r.u32();
        vars[i].is_parameter = r.b();
        vars[i].decl_file = r.u32();
        vars[i].decl_line = r.u32();
        vars[i].decl_column = r.u32();
        if (!r.ok) return false;
    }
    out.debug_table.set_variables(std::move(vars));
    return r.ok;
}

} // namespace

std::vector<uint8_t> encode_emitted_function(
    const object::detail::EmittedFunction& emitted,
    const DebugContext& src_debug,
    std::string_view fn_name,
    const FunctionCacheMapping& mapping) {
    SymSubst sub(fn_name, mapping);
    LocalDebugBuilder dbg(src_debug);

    Writer body;
    body.buf.reserve(emitted.code.size() + 256);
    write_one_emitted(body, emitted, sub, dbg);
    body.b(emitted.cold_part != nullptr);
    if (emitted.cold_part) {
        write_one_emitted(body, *emitted.cold_part, sub, dbg);
    }

    Writer out;
    out.buf.reserve(body.buf.size() + dbg.files.size() * 32 + 32);
    out.u32(kFnArtifactMagic);
    out.u32(kFnArtifactVersion);
    out.u32(static_cast<uint32_t>(dbg.files.size()));
    for (const std::string& f : dbg.files) out.str(f);
    out.u32(static_cast<uint32_t>(dbg.scopes.size()));
    for (const InlinedScope& sc : dbg.scopes) {
        out.str(sc.callee_name);
        out.u32(sc.callsite_loc.file_id);
        out.u32(sc.callsite_loc.line);
        out.u32(sc.callsite_loc.column);
        out.u32(sc.callsite_loc.inlined_at_id);
        out.u32(sc.parent_inlined_at_id);
    }
    out.buf.insert(out.buf.end(), body.buf.begin(), body.buf.end());
    return out.buf;
}

std::optional<object::detail::EmittedFunction> decode_emitted_function(
    std::span<const uint8_t> bytes,
    const CallingConvention& cc,
    std::string_view fn_name,
    const FunctionCacheMapping& mapping) {
    Reader r(bytes);
    const uint32_t magic = r.u32();
    const uint32_t version = r.u32();
    if (!r.ok || magic != kFnArtifactMagic || version != kFnArtifactVersion) return std::nullopt;

    const uint32_t file_n = r.count(4);
    if (!r.ok) return std::nullopt;
    std::vector<std::string> local_files(file_n);
    for (uint32_t i = 0; i < file_n; ++i) local_files[i] = r.str();

    const uint32_t scope_n = r.count(24);
    if (!r.ok) return std::nullopt;
    std::vector<InlinedScope> local_scopes(scope_n);
    for (uint32_t i = 0; i < scope_n; ++i) {
        local_scopes[i].callee_name = r.str();
        local_scopes[i].callsite_loc.file_id = r.u32();
        local_scopes[i].callsite_loc.line = r.u32();
        local_scopes[i].callsite_loc.column = r.u32();
        local_scopes[i].callsite_loc.inlined_at_id = r.u32();
        local_scopes[i].parent_inlined_at_id = r.u32();
    }
    if (!r.ok) return std::nullopt;

    SymSubst sub(fn_name, mapping);
    object::detail::EmittedFunction out;
    if (!read_one_emitted(r, out, cc, sub)) return std::nullopt;

    const bool has_cold = r.b();
    if (has_cold) {
        out.cold_part = std::make_unique<object::detail::EmittedFunction>();
        if (!read_one_emitted(r, *out.cold_part, cc, sub)) return std::nullopt;
        out.cold_part->local_debug_files = local_files;
        out.cold_part->local_inlined_scopes = local_scopes;
    }
    if (!r.at_end()) return std::nullopt;

    out.local_debug_files = std::move(local_files);
    out.local_inlined_scopes = std::move(local_scopes);
    return out;
}

} // namespace brass::cache
