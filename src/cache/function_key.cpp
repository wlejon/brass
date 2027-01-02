#include "cache/function_cache.hpp"

#include <brass/core/env.hpp>
#include <brass/mir/block.hpp>
#include <brass/mir/coro_transform.hpp>
#include <brass/mir/escape_analysis.hpp>
#include <brass/mir/instruction.hpp>

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace brass::cache {

namespace {

constexpr std::string_view kWrapperPrefix = "__wrapper_";
constexpr std::string_view kEntryCellPrefix = "__bronze_entry_";

struct ByteSink {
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
    void type(Type t) { u8(static_cast<uint8_t>(t.kind())); }
};

bool block_map_active() {
    static const bool active = !env_value("BRASS_BLOCK_MAP").empty();
    return active;
}

void hash_cc(ByteSink& out, const CallingConvention& cc) {
    out.u8(static_cast<uint8_t>(cc.kind()));
    out.u64(cc.shadow_space());
    if (cc.kind() != CallingConvKind::Custom) return;
    out.u32(static_cast<uint32_t>(cc.arg_gprs().size()));
    for (auto r : cc.arg_gprs()) out.u8(static_cast<uint8_t>(r));
    out.u32(static_cast<uint32_t>(cc.arg_xmms().size()));
    for (auto r : cc.arg_xmms()) out.u8(static_cast<uint8_t>(r));
    out.u32(static_cast<uint32_t>(cc.ret_gprs().size()));
    for (auto r : cc.ret_gprs()) out.u8(static_cast<uint8_t>(r));
    out.u32(static_cast<uint32_t>(cc.ret_xmms().size()));
    for (auto r : cc.ret_xmms()) out.u8(static_cast<uint8_t>(r));
    out.u64(cc.callee_saved_gpr_mask());
    out.u64(cc.callee_saved_xmm_mask());
    out.u64(cc.caller_saved_gpr_mask());
    out.u64(cc.caller_saved_xmm_mask());
    out.u64(cc.gcref_preserved_gpr_mask());
    out.u32(static_cast<uint32_t>(cc.aarch64_arg_gprs().size()));
    for (auto r : cc.aarch64_arg_gprs()) out.u8(static_cast<uint8_t>(r));
    out.u32(static_cast<uint32_t>(cc.aarch64_arg_fprs().size()));
    for (auto r : cc.aarch64_arg_fprs()) out.u8(static_cast<uint8_t>(r));
    out.u32(static_cast<uint32_t>(cc.aarch64_ret_gprs().size()));
    for (auto r : cc.aarch64_ret_gprs()) out.u8(static_cast<uint8_t>(r));
    out.u32(static_cast<uint32_t>(cc.aarch64_ret_fprs().size()));
    for (auto r : cc.aarch64_ret_fprs()) out.u8(static_cast<uint8_t>(r));
    out.u64(cc.aarch64_callee_saved_gpr_mask());
    out.u64(cc.aarch64_callee_saved_fpr_mask());
    out.u64(cc.aarch64_caller_saved_gpr_mask());
    out.u64(cc.aarch64_caller_saved_fpr_mask());
}

void hash_debug_loc(ByteSink& out, const DebugContext& dbg, DebugLoc loc, unsigned depth = 0) {
    if (!loc.is_valid() && loc.inlined_at_id == 0) {
        out.u8(0);
        return;
    }
    out.u8(1);
    if (loc.file_id > 0 && loc.file_id <= dbg.file_count()) {
        out.str(dbg.get_file(loc.file_id));
    } else {
        out.str({});
    }
    out.u32(loc.line);
    out.u32(loc.column);
    if (loc.inlined_at_id != 0 && depth < 32) {
        if (const InlinedScope* sc = dbg.get_inlined_scope(loc.inlined_at_id)) {
            out.u8(1);
            out.str(sc->callee_name);
            hash_debug_loc(out, dbg, sc->callsite_loc, depth + 1);
            if (sc->parent_inlined_at_id != 0) {
                DebugLoc parent_loc(0, 0, 0, sc->parent_inlined_at_id);
                hash_debug_loc(out, dbg, parent_loc, depth + 1);
            } else {
                out.u8(0);
            }
            return;
        }
    }
    out.u8(0);
}

} // namespace

CacheKey compute_function_cache_key(
    const Module& mod,
    const Function& fn,
    const object::detail::FunctionCodegenConfig& raw_cfg,
    const PureLeafFunctions* pure_leaves,
    FunctionCacheMapping* out_mapping) {
    if (out_mapping) {
        out_mapping->wrap_callee.clear();
        out_mapping->wb_stub.clear();
        out_mapping->syms.clear();
    }
    if (!fn.has_body() || fn.blocks().empty()) return CacheKey{};
    if (raw_cfg.deopt_stress.period != 0) return CacheKey{};
    if (raw_cfg.dump.any_enabled() && raw_cfg.dump.matches(fn.name())) return CacheKey{};
    if (block_map_active()) return CacheKey{};

    // Effective config matches compile_function (function_codegen.cpp).
    object::detail::FunctionCodegenConfig cfg = raw_cfg;
    if (fn.is_cold()) {
        cfg.mir_pipe = nullptr;
        cfg.mir_pipeline_tag = {};
        cfg.loop_pipes[0] = cfg.loop_pipes[1] = nullptr;
        cfg.sched.enable_post_ra = false;
        cfg.sched.enable_software_pipelining = false;
        cfg.sched.enable_lir_superopt = false;
        cfg.enable_trace_layout = false;
        cfg.enable_cold_splitting = false;
    }

    const std::string_view fn_name = fn.name();
    const bool is_wrapper =
        fn_name.size() > kWrapperPrefix.size() && fn_name.rfind(kWrapperPrefix, 0) == 0;
    const std::string_view wrap_callee = is_wrapper ? fn_name.substr(kWrapperPrefix.size()) : std::string_view{};
    const std::string_view wb_stub = mod.write_barrier_symbol();
    const std::string fn_cold = std::string(fn_name) + ".cold";
    const std::string fn_hot = std::string(fn_name) + ".hot";
    if (fn_name.empty() || fn_name.front() == '<' ||
        fn_name == "__bronze_entry_<SELF>" || fn_name == "__bronze_entry_<WRAP_CALLEE>") {
        return CacheKey{};
    }
    if (!wb_stub.empty() &&
        (wb_stub.front() == '<' || wb_stub == fn_name || wb_stub == wrap_callee ||
         wb_stub == fn_cold || wb_stub == fn_hot ||
         wb_stub == "__bronze_entry_<SELF>" || wb_stub == "__bronze_entry_<WRAP_CALLEE>")) {
        return CacheKey{};
    }
    if (out_mapping) {
        if (is_wrapper) out_mapping->wrap_callee = std::string(wrap_callee);
        out_mapping->wb_stub = std::string(wb_stub);
    }

    const std::string self_entry_cell = std::string(kEntryCellPrefix) + std::string(fn_name);
    const std::string wrap_entry_cell =
        is_wrapper ? (std::string(kEntryCellPrefix) + std::string(wrap_callee)) : std::string{};

    auto is_reserved_name = [](std::string_view sym) -> bool {
        return is_allocation_callee(sym) || sym == "unbox_f64" || sym == "box_f64" ||
               sym == "brass_gc_write_barrier" || sym == "brass_deopt_exit";
    };

    auto is_normalizable_local_sym = [&](std::string_view sym) -> bool {
        if (sym.empty() || sym.front() == '<') return false;
        if (is_reserved_name(sym)) return false;
        if (const Function* f = mod.get_function(sym)) {
            return f->has_body();
        }
        if (mod.string_symbol(sym) != nullptr) return true;
        if (mod.has_symbol_role(sym, SymbolRole::Data)) return true;
        return sym.starts_with("__bronze_module_slot") ||
               sym.starts_with("__bronze_fn_slots") ||
               sym.starts_with("__bronze_template_cells") ||
               sym.starts_with("__bronze_proto_cells") ||
               sym.starts_with("__bronze_member_cells") ||
               sym.starts_with("__bronze_fn_desc_") ||
               sym.starts_with("__bronze_file_table") ||
               sym.starts_with("__bronze_fn_sources") ||
               sym.starts_with("__bronze_ic_table") ||
               sym.starts_with("__bronze_ic_identity") ||
               sym.starts_with("__bronze_key_map") ||
               sym.starts_with("__bronze_module_env") ||
               sym.starts_with("__bronze_literal_shapes") ||
               sym.starts_with("__bronze_shape_cell") ||
               sym.starts_with("__bronze_elem_cells") ||
               sym.starts_with("__bronze_deopt_") ||
               sym.starts_with("__bronze_method_ic_sites") ||
               sym.starts_with("__bronze_number_slot_keys") ||
               sym.starts_with("__bronze_pretenure_sites") ||
               sym.starts_with("__bronze_cold_") ||
               sym.starts_with("__bronze_spec_cells") ||
               sym.starts_with("__bronze_slow_counts") ||
               sym.starts_with("__bronze_instance") ||
               sym.starts_with("__bronze_entry_") ||
               sym.starts_with("__bronze_source_") ||
               sym.starts_with("__bronze_global_cache") ||
               sym.starts_with("__bronze_global_read_") ||
               sym.ends_with("_key_constants") ||
               sym.ends_with("_native_imports") ||
               sym.ends_with("_code_ranges") ||
               sym.ends_with("_code_range_count");
    };

    std::vector<std::string> local_sym_storage;
    std::vector<std::string>& local_syms = out_mapping ? out_mapping->syms : local_sym_storage;
    std::unordered_map<std::string, std::string> sym_placeholders;

    auto normalize_sym = [&](std::string_view sym) -> std::string_view {
        if (sym.empty()) return sym;
        if (sym == fn_name) return "<SELF>";
        if (sym == self_entry_cell) return "__bronze_entry_<SELF>";
        if (is_wrapper) {
            if (sym == wrap_callee) return "<WRAP_CALLEE>";
            if (sym == wrap_entry_cell) return "__bronze_entry_<WRAP_CALLEE>";
        }
        if (!wb_stub.empty() && sym == wb_stub) return "<WB_STUB>";
        if (auto it = sym_placeholders.find(std::string(sym)); it != sym_placeholders.end()) {
            return it->second;
        }
        if (is_normalizable_local_sym(sym)) {
            const uint32_t idx = static_cast<uint32_t>(local_syms.size());
            local_syms.emplace_back(sym);
            auto [it, _] = sym_placeholders.emplace(std::string(sym), "<SYM" + std::to_string(idx) + ">");
            return it->second;
        }
        return sym;
    };

    const bool reassoc = fn.allow_fp_reassociation() || mod.allow_fp_reassociation();
    const bool has_mir_pipe = cfg.mir_pipe != nullptr;
    const bool has_loop_pipe = !has_mir_pipe && cfg.loop_pipes[reassoc ? 1 : 0] != nullptr;

    // 3: normalize module-local symbols (<WB_STUB>, <SYM0>...) across units.
    KeyBuilder kb("brass.fn/3");
    kb.add_brass_codegen(cfg.target);

    ByteSink cfg_out;
    hash_cc(cfg_out, cfg.cc);
    cfg_out.b(cfg.sched.enable_pre_ra);
    cfg_out.b(cfg.sched.enable_post_ra);
    cfg_out.b(cfg.sched.enable_software_pipelining);
    cfg_out.b(cfg.sched.enable_lir_superopt);
    cfg_out.u64(cfg.sched.max_block_instructions);
    cfg_out.u64(cfg.sched.gpr_pressure_threshold);
    cfg_out.u64(cfg.sched.xmm_pressure_threshold);
    cfg_out.b(cfg.sched.balance_issue_ports);
    cfg_out.b(cfg.enable_trace_layout);
    cfg_out.b(cfg.enable_cold_splitting);
    cfg_out.b(cfg.x64_avx);
    cfg_out.b(has_mir_pipe);
    if (has_mir_pipe) {
        cfg_out.str(cfg.mir_pipeline_tag);
        cfg_out.b(cfg.mir_pipe->marks_loop_optimized());
    }
    cfg_out.b(has_loop_pipe);
    // Cold-splitting suppresses splitting if `<fn>.cold` or `<fn>.hot` already
    // exists in the module.
    bool split_collision = false;
    if (cfg.enable_cold_splitting && cfg.all_function_names) {
        const std::string cold_name = std::string(fn_name) + ".cold";
        const std::string hot_name = std::string(fn_name) + ".hot";
        split_collision = cfg.all_function_names->count(cold_name) != 0 ||
                          cfg.all_function_names->count(hot_name) != 0;
    }
    cfg_out.b(split_collision);
    kb.add_bytes("cfg", cfg_out.buf);

    ByteSink mod_out;
    mod_out.b(reassoc);
    mod_out.b(mod.pinned_tls_register());
    mod_out.b(mod.precise_stack_roots());
    const auto& poll = mod.interrupt_poll();
    mod_out.b(static_cast<bool>(poll));
    if (poll) {
        mod_out.i32(poll.tls_offset);
        mod_out.str(poll.handler);
    }
    const auto& yr = mod.young_range();
    mod_out.b(static_cast<bool>(yr));
    if (yr) {
        mod_out.i32(yr.base_offset);
        mod_out.i32(yr.span_offset);
    }
    mod_out.b(!wb_stub.empty());
    const auto& ta = mod.tagged_allocator();
    mod_out.b(static_cast<bool>(ta));
    if (ta) {
        mod_out.str(ta.symbol);
        mod_out.i32(ta.top_offset);
        mod_out.i32(ta.end_offset);
        mod_out.u64(ta.tag);
    }
    const auto& pinned = mod.pinned_constants();
    mod_out.u32(static_cast<uint32_t>(pinned.size()));
    for (const auto& pc : pinned) {
        mod_out.u64(pc.value);
        mod_out.i32(pc.tls_offset);
    }
    kb.add_bytes("mod", mod_out.buf);

    // Dense numbering for blocks and values.
    const auto& blocks = fn.blocks();
    std::unordered_map<const BasicBlock*, uint32_t> block_idx;
    block_idx.reserve(blocks.size() * 2);
    std::unordered_map<const Value*, uint32_t> val_idx;
    val_idx.reserve(blocks.size() * 8);
    uint32_t next_v = 0;
    for (size_t bi = 0; bi < blocks.size(); ++bi) {
        const BasicBlock* bb = blocks[bi];
        if (!bb) continue;
        block_idx.emplace(bb, static_cast<uint32_t>(bi));
        for (const Value* p : bb->params()) {
            if (p) val_idx.emplace(p, next_v++);
        }
        for (const Instruction* inst : *bb) {
            if (inst && inst->result()) {
                val_idx.emplace(inst->result(), next_v++);
            }
        }
    }

    auto b_id = [&](const BasicBlock* bb) -> uint32_t {
        if (!bb) return UINT32_MAX;
        auto it = block_idx.find(bb);
        return it == block_idx.end() ? UINT32_MAX : it->second;
    };
    auto v_id = [&](const Value* v) -> uint32_t {
        if (!v) return UINT32_MAX;
        auto it = val_idx.find(v);
        return it == val_idx.end() ? UINT32_MAX : it->second;
    };

    ByteSink ir_out;
    ir_out.buf.reserve(blocks.size() * 64 + 128);
    ir_out.b(is_wrapper);
    ir_out.b(fn_name.starts_with("__bronze_shared_"));
    ir_out.b(fn_name.find("_par_k_") != std::string_view::npos);
    {
        const auto self_roles = mod.symbol_roles(fn_name);
        ir_out.u32(static_cast<uint32_t>(self_roles.size()));
        for (SymbolRole r : self_roles) ir_out.u8(static_cast<uint8_t>(r));
    }
    ir_out.type(fn.return_type());
    ir_out.u32(static_cast<uint32_t>(fn.param_count()));
    for (size_t i = 0; i < fn.param_count(); ++i) {
        ir_out.type(fn.param_type(i));
        ir_out.b(fn.is_param_noalias(i));
    }
    ir_out.b(fn.allow_fp_reassociation());
    ir_out.b(fn.allow_tail_calls());
    ir_out.b(fn.is_cold());
    ir_out.b(fn.requires_barrier_certs());
    ir_out.b(fn.is_resume_twin());
    {
        std::vector<uint32_t> twin_ids;
        twin_ids.reserve(fn.twin_states().size());
        for (const auto& [rid, _] : fn.twin_states()) twin_ids.push_back(rid);
        std::sort(twin_ids.begin(), twin_ids.end());
        ir_out.u32(static_cast<uint32_t>(twin_ids.size()));
        for (uint32_t rid : twin_ids) {
            ir_out.u32(rid);
            const auto& tys = fn.twin_states().at(rid);
            ir_out.u32(static_cast<uint32_t>(tys.size()));
            for (Type t : tys) ir_out.type(t);
        }
    }
    ir_out.b(fn.has_coro_frame_layout());
    if (fn.has_coro_frame_layout()) {
        ir_out.u32(fn.coro_frame_slot_count());
        ir_out.u32(static_cast<uint32_t>(fn.coro_frame_ref_bits().size()));
        for (uint64_t w : fn.coro_frame_ref_bits()) ir_out.u64(w);
    }
    ir_out.u32(static_cast<uint32_t>(fn.resume_points().size()));
    for (const auto& [rid, bb] : fn.resume_points()) {
        ir_out.u32(rid);
        ir_out.u32(b_id(bb));
    }
    ir_out.u32(static_cast<uint32_t>(fn.guard_elim_certs().size()));
    for (const auto& cert : fn.guard_elim_certs()) {
        ir_out.u32(cert.eliminated_resume_id);
        ir_out.u32(cert.block_id);
        ir_out.u8(static_cast<uint8_t>(cert.reason));
        ir_out.u32(cert.witness_inst_or_val_id);
        ir_out.u32(static_cast<uint32_t>(cert.check_op));
        ir_out.i64(cert.bound_min);
        ir_out.i64(cert.bound_max);
        ir_out.u32(cert.same_id_guards);
    }

    std::vector<std::string_view> ref_syms;
    std::unordered_set<std::string_view> ref_sym_seen;
    auto note_sym = [&](std::string_view s) {
        if (!s.empty() && ref_sym_seen.insert(s).second) ref_syms.push_back(s);
    };

    auto hash_target = [&](const BranchTarget& t) {
        ir_out.u32(b_id(t.block));
        ir_out.u32(static_cast<uint32_t>(t.args.size()));
        for (const Value* a : t.args) ir_out.u32(v_id(a));
    };

    const DebugContext& dbg = mod.debug_context();
    ir_out.u32(static_cast<uint32_t>(blocks.size()));
    for (const BasicBlock* bb : blocks) {
        if (!bb) {
            ir_out.u8(0);
            continue;
        }
        ir_out.u8(1);
        ir_out.b(bb->is_cold());
        ir_out.str(bb->name());
        ir_out.u32(static_cast<uint32_t>(bb->param_count()));
        for (const Value* p : bb->params()) {
            ir_out.type(p ? p->type() : Type::void_type());
            ir_out.b(p && p->is_noalias());
        }
        ir_out.u32(static_cast<uint32_t>(bb->instruction_count()));
        for (const Instruction* inst : *bb) {
            ir_out.u32(static_cast<uint32_t>(inst->opcode()));
            ir_out.type(inst->type());
            ir_out.b(inst->result() != nullptr);
            ir_out.b(inst->result() && inst->result()->is_noalias());
            ir_out.u32(static_cast<uint32_t>(inst->operand_count()));
            for (const Value* op : inst->operands()) ir_out.u32(v_id(op));
            ir_out.i64(inst->imm_i64());
            ir_out.u8(inst->scale());
            ir_out.i32(inst->offset());
            ir_out.type(inst->memory_type());
            ir_out.u8(inst->alias_class());
            ir_out.b(inst->inline_hint());
            ir_out.b(inst->fresh_in_twin());
            ir_out.b(inst->non_trapping_load());
            ir_out.b(inst->non_moving_load());
            ir_out.b(inst->checked_load());
            ir_out.b(inst->no_contraction());
            ir_out.u8(static_cast<uint8_t>(inst->barrier_cert()));
            const std::string_view sym = inst->symbol();
            const std::string_view xsym = inst->extra_symbol();
            if ((!sym.empty() && (sym.front() == '<' || sym == "__bronze_entry_<SELF>" ||
                                  sym == "__bronze_entry_<WRAP_CALLEE>")) ||
                (!xsym.empty() && (xsym.front() == '<' || xsym == "__bronze_entry_<SELF>" ||
                                   xsym == "__bronze_entry_<WRAP_CALLEE>"))) {
                return CacheKey{};
            }
            if (inst->opcode() == Opcode::coro_create && xsym.empty() && !sym.empty()) {
                if (const Function* callee = mod.get_function(sym);
                    callee && is_lowered_coro_body(*callee) && !callee->has_coro_frame_layout()) {
                    return CacheKey{};
                }
            }
            ir_out.str(normalize_sym(sym));
            ir_out.str(normalize_sym(xsym));
            note_sym(sym);
            note_sym(xsym);
            if (inst->has_extra()) {
                ir_out.u8(1);
                hash_target(inst->branch_target());
                hash_target(inst->true_target());
                hash_target(inst->false_target());
                const auto& cases = inst->switch_cases();
                ir_out.u32(static_cast<uint32_t>(cases.size()));
                for (const auto& sc : cases) {
                    ir_out.i64(sc.value);
                    hash_target(sc.target);
                }
                const auto& smap = inst->state_map();
                ir_out.u32(static_cast<uint32_t>(smap.size()));
                for (const Value* sv : smap) ir_out.u32(v_id(sv));
            } else {
                ir_out.u8(0);
            }
            hash_debug_loc(ir_out, dbg, inst->loc());
            // A guard whose exit label names a module function (e.g. a resume twin)
            // depends on that stub's twin-ness and state signature.
            if (inst->opcode() == Opcode::guard && !sym.empty()) {
                const Function* stub = mod.get_function(sym);
                ir_out.b(stub != nullptr);
                if (stub) {
                    ir_out.b(stub->is_resume_twin());
                    ir_out.type(stub->return_type());
                    ir_out.u32(static_cast<uint32_t>(stub->param_count()));
                    for (Type pt : stub->param_types()) ir_out.type(pt);
                    ir_out.b(stub->twin_states().empty());
                    if (const auto* st = stub->twin_state_types(inst->resume_id())) {
                        ir_out.u32(static_cast<uint32_t>(st->size()));
                        for (Type t : *st) ir_out.type(t);
                    } else {
                        ir_out.u32(UINT32_MAX);
                    }
                }
            }
        }
    }
    kb.add_bytes("ir", ir_out.buf);

    ByteSink sym_out;
    sym_out.u32(static_cast<uint32_t>(ref_syms.size()));
    for (std::string_view sym : ref_syms) {
        sym_out.str(normalize_sym(sym));
        const auto roles = mod.symbol_roles(sym);
        sym_out.u32(static_cast<uint32_t>(roles.size()));
        for (SymbolRole r : roles) sym_out.u8(static_cast<uint8_t>(r));
        const char* sdata = mod.string_symbol(sym);
        sym_out.b(sdata != nullptr);
        if (sdata) sym_out.str(sdata);
        const bool is_pure_leaf = pure_leaves && pure_leaves->names.count(sym) != 0;
        sym_out.b(is_pure_leaf);
        const Function* target_fn = mod.get_function(sym);
        sym_out.b(target_fn != nullptr);
        if (target_fn) {
            sym_out.b(target_fn->has_body());
            sym_out.type(target_fn->return_type());
            sym_out.u32(static_cast<uint32_t>(target_fn->param_count()));
            for (Type pt : target_fn->param_types()) sym_out.type(pt);
            sym_out.b(target_fn->is_resume_twin());
            sym_out.b(target_fn->has_coro_frame_layout());
            if (target_fn->has_coro_frame_layout()) {
                sym_out.u32(target_fn->coro_frame_slot_count());
                sym_out.u32(static_cast<uint32_t>(target_fn->coro_frame_ref_bits().size()));
                for (uint64_t w : target_fn->coro_frame_ref_bits()) sym_out.u64(w);
            }
        }
    }
    kb.add_bytes("syms", sym_out.buf);

    return kb.finish();
}

} // namespace brass::cache
