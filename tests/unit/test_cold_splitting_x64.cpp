// Hot/cold function splitting on x64: each function's trailing cold blocks
// (along with cold-only constant pool entries) are separated into `<fn>.cold`,
// placed at the end of .text after all hot/normal functions so hot code stays
// dense in the L1 instruction cache.

#include "test_framework.hpp"
#include <brass/codegen/block_layout.hpp>
#include <brass/codegen/jit_exec.hpp>
#include <brass/codegen/lir.hpp>
#include <brass/gc/code_stack_maps.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/object/coff_writer.hpp>
#include <brass/object/elf_writer.hpp>
#include <brass/object/macho_writer.hpp>
#include <brass/object/object_writer.hpp>
#include <brass/runtime/exception.hpp>
#include <brass/target/elf_so_writer.hpp>

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace brass;

namespace {

int64_t cold_ext_add(int64_t a, int64_t b, int64_t c, int64_t d) {
    return a * 3 + b * 5 + c * 7 + d * 11;
}

void noop_safepoint() {}

int64_t stub_add_one(int64_t x) {
    return x + 1000;
}

// Emits a cold block large enough (>128 B) to trigger function splitting,
// exercising external calls, callee-saved register pressure, constant-pool
// floats shared with hot code, and a branch back to a hot merge block.
void build_splittable_fn(Module& mod, const char* name, int64_t bias) {
    Function* fn = mod.create_function(name, Type::i64(), {Type::i64()});
    Builder b(mod);
    b.set_function(fn);

    BasicBlock* entry = b.append_block("entry");
    BasicBlock* hot = b.append_block("hot");
    BasicBlock* cold = b.append_block("slow");
    BasicBlock* merge = b.append_block("merge");
    cold->set_cold();

    Value* x = b.add_block_param(entry, Type::i64());
    Value* m_val = b.add_block_param(merge, Type::i64());

    b.position_at_end(entry);
    // Keep several values live across the cold calls so the frame saves
    // callee-saved GPRs and exercises CFI/SEH unwind rules on both halves.
    Value* p1 = b.build_add(x, b.build_iconst_i64(bias));
    Value* p2 = b.build_mul(x, b.build_iconst_i64(3));
    Value* p3 = b.build_xor(x, b.build_iconst_i64(0x5A));
    // Large float constant shared between hot and cold paths -> pooled.
    Value* fc = b.build_fconst_f64(1.25);
    Value* is_hot = b.build_slt(x, b.build_iconst_i64(100));
    b.build_br_if(is_hot, hot, {}, cold, {});

    b.position_at_end(hot);
    Value* fhot = b.build_fadd(b.build_sitofp_f64_i64(x), fc);
    Value* ih = b.build_fptosi_i64(fhot);
    b.build_br(merge, {b.build_add(ih, p1)});

    b.position_at_end(cold);
    Value* acc = b.build_iconst_i64(0);
    for (int i = 0; i < 5; ++i) {
        Value* call_r = b.build_call("cold_ext_add", Type::i64(), {p1, p2, p3, b.build_iconst_i64(i + 1)});
        acc = b.build_add(acc, call_r);
    }
    Value* cold_only_f = b.build_fconst_f64(2.75);
    Value* fsum = b.build_fadd(fc, cold_only_f);
    Value* isum = b.build_fptosi_i64(fsum);
    b.build_br(merge, {b.build_add(acc, isum)});

    b.position_at_end(merge);
    b.build_ret(b.build_add(m_val, p3));
    fn->rebuild_cfg_predecessors();
}

std::unique_ptr<Module> build_split_module() {
    auto mod = std::make_unique<Module>("cold_split_mod");
    mod->add_external_symbol("cold_ext_add");
    build_splittable_fn(*mod, "fnA", 7);
    build_splittable_fn(*mod, "fnB", 19);
    DiagnosticReporter diag;
    if (!verify_module(*mod, &diag)) {
        throw std::runtime_error(diag.format_all());
    }
    return mod;
}

const object::CompiledFunctionInfo* find_cfi(const object::ObjectFile& obj, std::string_view name) {
    for (const auto& f : obj.functions) {
        if (f.name == name) return &f;
    }
    return nullptr;
}

object::ObjectFile compile_split(const Module& mod, const Target& target) {
    object::ModuleCompiler compiler(target);
    compiler.set_enable_mir_opts(false);
    compiler.set_enable_trace_layout(true);
    compiler.set_enable_cold_splitting(true);
    return compiler.compile(mod);
}

} // namespace

TEST_CASE("x64 cold splitting - hot bodies pack first, cold tails at end of text, both paths execute in JIT") {
    auto mod = build_split_module();
    object::ObjectFile obj = compile_split(*mod, Target::x64_linux());

    const object::CompiledFunctionInfo* fa = find_cfi(obj, "fnA");
    const object::CompiledFunctionInfo* fb = find_cfi(obj, "fnB");
    const object::CompiledFunctionInfo* fa_cold = find_cfi(obj, "fnA.cold");
    const object::CompiledFunctionInfo* fb_cold = find_cfi(obj, "fnB.cold");
    REQUIRE(fa != nullptr);
    REQUIRE(fb != nullptr);
    REQUIRE(fa_cold != nullptr);
    REQUIRE(fb_cold != nullptr);

    CHECK_FALSE(fa->is_cold_split());
    CHECK_FALSE(fb->is_cold_split());
    CHECK(fa_cold->is_cold_split());
    CHECK(fb_cold->is_cold_split());
    CHECK(fa_cold->cold_parent == "fnA");
    CHECK(fb_cold->cold_parent == "fnB");
    CHECK_EQ(fa_cold->prologue_size, size_t{0});
    CHECK_EQ(fb_cold->prologue_size, size_t{0});
    CHECK(fa_cold->text_size >= size_t{128});
    CHECK(fb_cold->text_size >= size_t{128});

    // All hot bodies strictly precede all split cold tails in .text.
    CHECK(fa->text_offset + fa->text_size <= fb->text_offset);
    CHECK(fb->text_offset + fb->text_size <= fa_cold->text_offset);
    CHECK(fa_cold->text_offset + fa_cold->text_size <= fb_cold->text_offset);

    const object::ObjectSymbol* sym_cold = obj.find_symbol("fnA.cold");
    REQUIRE(sym_cold != nullptr);
    CHECK(sym_cold->binding == object::SymbolBinding::Local);
    const object::ObjectSymbol* sym_hot_alias = obj.find_symbol("fnA.hot");
    REQUIRE(sym_hot_alias != nullptr);
    CHECK(sym_hot_alias->binding == object::SymbolBinding::Local);
    CHECK_EQ(sym_hot_alias->value, static_cast<uint64_t>(fa->text_offset));

    if (Target::host().is_x64()) {
        // Compiled for the host: the Linux object takes its arguments as
        // SysV passes them, which a Windows caller does not.
        object::ObjectFile host_obj = compile_split(*mod, Target::host());
        codegen::JitExecutionEngine jit(Target::host());
        jit.register_external_symbol("cold_ext_add", reinterpret_cast<void*>(&cold_ext_add));
        REQUIRE(jit.load_object(host_obj));
        auto pA = jit.get_function_ptr<int64_t (*)(int64_t)>("fnA");
        auto pB = jit.get_function_ptr<int64_t (*)(int64_t)>("fnB");
        REQUIRE(pA != nullptr);
        REQUIRE(pB != nullptr);

        // Hot path: x = 10 (< 100): (int(10 + 1.25) + (10 + 7)) + (10 ^ 0x5A) = 28 + 80 = 108
        CHECK_EQ(pA(10), int64_t{108});
        // Hot path fnB(10): (11 + 29) + 80 = 120
        CHECK_EQ(pB(10), int64_t{120});

        // Cold path fnA(200): 5 calls to cold_ext_add + int(1.25 + 2.75) + (200 ^ 0x5A)
        int64_t expected_a = 0;
        const int64_t p1 = 207, p2 = 600, p3 = 200 ^ 0x5A;
        for (int i = 1; i <= 5; ++i) expected_a += cold_ext_add(p1, p2, p3, i);
        expected_a += 4 + p3;
        CHECK_EQ(pA(200), expected_a);
        CHECK(pB(200) != pA(200));
    }
}

TEST_CASE("x64 cold splitting - ELF, ELF so, COFF, and Mach-O writers handle split objects and unwind info") {
    auto mod = build_split_module();

    // ELF .o + .so + .eh_frame
    {
        object::ObjectFile elf_obj = compile_split(*mod, Target::x64_linux());
        std::vector<uint8_t> elf_bytes = object::emit_elf_object(elf_obj);
        CHECK(elf_bytes.size() > 512u);

        object::ObjectFile eh_copy = elf_obj;
        auto& eh = eh_copy.get_or_create_section(
            ".eh_frame", object::SectionKind::EhFrame,
            object::SectionFlags::Read | object::SectionFlags::Alloc, 8);
        object::ElfCfiBuilder::build_eh_frame(eh_copy, eh, /*with_personality=*/false);
        CHECK(eh.data.size() > 32u);

        target::ElfSoOptions so_opts;
        so_opts.imports.push_back({"libext.so", {"cold_ext_add"}});
        target::ElfSoWriter so_writer(elf_obj, so_opts);
        std::vector<uint8_t> so_bytes = so_writer.write();
        if (!so_writer.error().empty()) std::fprintf(stderr, "ElfSoWriter err: %s\n", so_writer.error().c_str());
        CHECK(so_writer.error().empty());
        CHECK(so_bytes.size() > 1024u);
    }

    // COFF .o: verify cold split .xdata UNWIND_INFO has PrologSize == 0
    {
        object::ObjectFile coff_obj = compile_split(*mod, Target::x64_windows());
        std::vector<uint8_t> coff_bytes = object::emit_coff_object(coff_obj);
        CHECK(coff_bytes.size() > 512u);

        object::ObjectFile coff_unwind = coff_obj;
        auto& pdata_sec = coff_unwind.get_or_create_section(
            ".pdata", object::SectionKind::PData, object::SectionFlags::Read | object::SectionFlags::Alloc, 4);
        auto& xdata_sec = coff_unwind.get_or_create_section(
            ".xdata", object::SectionKind::XData, object::SectionFlags::Read | object::SectionFlags::Alloc, 4);
        object::CoffUnwindBuilder::build_unwind_info(coff_unwind, pdata_sec, xdata_sec);
        const object::Section* pdata = coff_unwind.get_section(".pdata");
        const object::Section* xdata = coff_unwind.get_section(".xdata");
        REQUIRE(pdata != nullptr);
        REQUIRE(xdata != nullptr);
        bool checked_cold_xdata = false;
        for (const auto& r : pdata->relocations) {
            if (r.symbol_name == "fnA.cold" && (r.offset % 12) == 0) {
                for (const auto& r2 : pdata->relocations) {
                    if (r2.offset == r.offset + 8 && r2.symbol_name == ".xdata") {
                        const uint32_t xoff = static_cast<uint32_t>(r2.addend);
                        REQUIRE(xoff + 4 <= xdata->data.size());
                        CHECK_EQ(xdata->data[xoff + 1], uint8_t{0}); // SizeOfProlog == 0
                        checked_cold_xdata = true;
                        break;
                    }
                }
            }
        }
        CHECK(checked_cold_xdata);
    }

    // Mach-O .o
    {
        object::ObjectFile macho_obj = compile_split(*mod, Target::x64_macos());
        std::vector<uint8_t> macho_bytes = object::emit_macho_object(macho_obj);
        CHECK(macho_bytes.size() > 512u);
    }
}

TEST_CASE("x64 cold splitting - GC stack map and safepoints in cold tail align with JIT code range") {
    auto mod = std::make_unique<Module>("cold_split_gc");
    mod->add_external_symbol("brass_gc_safepoint");
    mod->add_external_symbol("cold_ext_add");

    Function* fn = mod->create_function("gc_split_fn", Type::i64(), {Type::gcref(), Type::i64()});
    Builder b(*mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    BasicBlock* cold = b.append_block("slow");
    BasicBlock* hot = b.append_block("hot");
    cold->set_cold();

    Value* ref = b.add_block_param(entry, Type::gcref());
    Value* flag = b.add_block_param(entry, Type::i64());

    b.position_at_end(entry);
    b.build_br_if(b.build_slt(flag, b.build_iconst_i64(1)), hot, {}, cold, {});

    b.position_at_end(hot);
    b.build_ret(b.build_iconst_i64(42));

    b.position_at_end(cold);
    Value* sum = flag;
    for (int i = 0; i < 4; ++i) {
        b.build_safepoint();
        Value* call_r = b.build_call("cold_ext_add", Type::i64(), {flag, sum, b.build_iconst_i64(i), flag});
        sum = b.build_add(sum, call_r);
    }
    Value* loaded = b.build_load(Type::i64(), ref, 0);
    b.build_ret(b.build_add(sum, loaded));
    fn->rebuild_cfg_predecessors();

    DiagnosticReporter diag;
    REQUIRE(verify_module(*mod, &diag));

    object::ObjectFile obj = compile_split(*mod, Target::x64_linux());
    const object::CompiledFunctionInfo* cfi_cold = find_cfi(obj, "gc_split_fn.cold");
    REQUIRE(cfi_cold != nullptr);
    CHECK(cfi_cold->safepoints.size() >= 4u);
    CHECK(cfi_cold->stack_map.records.size() >= 4u);
    CHECK(cfi_cold->stack_map.slot_area_lo < cfi_cold->stack_map.slot_area_hi);
    for (const auto& rec : cfi_cold->stack_map.records) {
        CHECK(rec.instruction_offset < cfi_cold->text_size);
        CHECK(!rec.roots.empty());
    }

    if (Target::host().is_x64()) {
        // Compiled for the host: the Linux object takes its arguments as
        // SysV passes them, which a Windows caller does not.
        object::ObjectFile host_obj = compile_split(*mod, Target::host());
        cfi_cold = find_cfi(host_obj, "gc_split_fn.cold");
        REQUIRE(cfi_cold != nullptr);
        REQUIRE(!cfi_cold->stack_map.records.empty());
        codegen::JitExecutionEngine jit(Target::host());
        jit.register_external_symbol("brass_gc_safepoint", reinterpret_cast<void*>(&noop_safepoint));
        jit.register_external_symbol("cold_ext_add", reinterpret_cast<void*>(&cold_ext_add));
        REQUIRE(jit.load_object(host_obj));

        auto p = jit.get_function_ptr<int64_t (*)(const int64_t*, int64_t)>("gc_split_fn");
        REQUIRE(p != nullptr);
        int64_t dummy_obj = 99;
        CHECK_EQ(p(&dummy_obj, 0), int64_t{42});
        CHECK(p(&dummy_obj, 2) > 99);

        void* cold_entry = jit.get_symbol_address("gc_split_fn.cold");
        REQUIRE(cold_entry != nullptr);
        auto snap = code_stack_map_snapshot();
        const uintptr_t probe_ip =
            reinterpret_cast<uintptr_t>(cold_entry) + cfi_cold->stack_map.records.front().instruction_offset;
        const FunctionStackMap* found = find_code_stack_map(snap.get(), probe_ip);
        REQUIRE(found != nullptr);
        CHECK(found->function_name == "gc_split_fn.cold");
        CHECK(found->find_record_by_ip(probe_ip) != nullptr);
    }
}

TEST_CASE("x64 cold splitting - guard exit inside cold tail partitions stack adjust regions") {
    auto mod = std::make_unique<Module>("cold_split_guard");
    mod->add_external_symbol("cold_ext_add");

    Function* twin = mod->create_function("guard_fn__twin", Type::i64(), {Type::i32(), Type::ptr()});
    twin->set_resume_twin(true);
    {
        Builder b(*mod);
        b.set_function(twin);
        BasicBlock* entry = b.append_block("entry");
        Value* rid = b.add_block_param(entry, Type::i32());
        Value* slots = b.add_block_param(entry, Type::ptr());
        Value* v0 = b.build_load(Type::i64(), slots, 0);
        b.build_ret(b.build_add(v0, b.build_sext_i64(rid)));
        twin->rebuild_cfg_predecessors();
    }

    Function* fn = mod->create_function("guard_fn", Type::i64(), {Type::i64()});
    {
        Builder b(*mod);
        b.set_function(fn);
        BasicBlock* entry = b.append_block("entry");
        BasicBlock* hot = b.append_block("hot");
        BasicBlock* cold = b.append_block("slow");
        cold->set_cold();

        Value* x = b.add_block_param(entry, Type::i64());
        b.position_at_end(entry);
        b.build_br_if(b.build_slt(x, b.build_iconst_i64(10)), hot, {}, cold, {});

        b.position_at_end(hot);
        b.build_ret(b.build_add(x, b.build_iconst_i64(5)));

        b.position_at_end(cold);
        Value* sum = x;
        for (int i = 0; i < 4; ++i) {
            sum = b.build_add(sum, b.build_call("cold_ext_add", Type::i64(), {sum, x, b.build_iconst_i64(i), x}));
        }
        Value* ok = b.build_slt(x, b.build_iconst_i64(50));
        b.build_guard(ok, "guard_fn__twin", {sum});
        b.build_ret(sum);
        fn->rebuild_cfg_predecessors();
    }

    DiagnosticReporter diag;
    REQUIRE(verify_module(*mod, &diag));

    object::ObjectFile coff_obj = compile_split(*mod, Target::x64_windows());
    const object::CompiledFunctionInfo* cfi_cold = find_cfi(coff_obj, "guard_fn.cold");
    REQUIRE(cfi_cold != nullptr);
    CHECK(!cfi_cold->stack_adjust_regions.empty());
    for (const auto& reg : cfi_cold->stack_adjust_regions) {
        CHECK(reg.begin < reg.end);
        CHECK(reg.end <= cfi_cold->text_size);
    }
    CHECK(object::emit_coff_object(coff_obj).size() > 512u);

    if (Target::host().is_x64()) {
        object::ObjectFile host_obj = compile_split(*mod, Target::host());
        codegen::JitExecutionEngine jit(Target::host());
        jit.register_external_symbol("cold_ext_add", reinterpret_cast<void*>(&cold_ext_add));
        jit.register_external_symbol("stub_add_one", reinterpret_cast<void*>(&stub_add_one));
        REQUIRE(jit.load_object(host_obj));
        auto p = jit.get_function_ptr<int64_t (*)(int64_t)>("guard_fn");
        REQUIRE(p != nullptr);
        CHECK_EQ(p(3), int64_t{8});
        // Cold path x=25 passes guard (< 50)
        CHECK(p(25) > 25);
        // Cold path x=100 fails guard -> branches to twin(0, &sum) -> returns sum + 0
        CHECK(p(100) > 100);
    }
}

TEST_CASE("x64 cold splitting - multi-Jcc switch block stays hot when one arm is cold") {
    codegen::LirFunction fn;
    fn.name = "multi_jcc_switch";
    codegen::LirBlock* entry = fn.create_block("entry");
    codegen::LirBlock* disp = fn.create_block("switch_lt");
    codegen::LirBlock* hot1 = fn.create_block("hot1");
    codegen::LirBlock* hot2 = fn.create_block("hot2");
    codegen::LirBlock* cold_def = fn.create_block("cold_default");
    codegen::LirBlock* join = fn.create_block("join");
    cold_def->cold = true;

    auto mk_jmp = [](codegen::LirBlock* from, codegen::LirBlock* to) {
        auto j = std::make_unique<codegen::LirInst>(codegen::LirOpcode::Jmp);
        j->add_use(codegen::LirOperand::label(to->id));
        from->append_inst(std::move(j));
        from->successors.push_back(to);
    };
    auto mk_jcc = [](codegen::LirBlock* from, x64::Condition cond, codegen::LirBlock* to) {
        auto j = std::make_unique<codegen::LirInst>(codegen::LirOpcode::Jcc);
        j->condition = cond;
        j->add_use(codegen::LirOperand::label(to->id));
        from->append_inst(std::move(j));
        from->successors.push_back(to);
    };

    mk_jmp(entry, disp);
    mk_jcc(disp, x64::Condition::E, hot1);
    mk_jcc(disp, x64::Condition::L, cold_def);
    mk_jmp(disp, hot2);
    mk_jmp(hot1, join);
    mk_jmp(hot2, join);
    cold_def->append_inst(std::make_unique<codegen::LirInst>(codegen::LirOpcode::Trap));
    join->append_inst(std::make_unique<codegen::LirInst>(codegen::LirOpcode::Ret));

    codegen::optimize_block_layout(fn);
    CHECK_FALSE(disp->cold);
    CHECK_FALSE(hot1->cold);
    CHECK_FALSE(hot2->cold);
    CHECK_FALSE(join->cold);
    CHECK(cold_def->cold);
}

TEST_CASE("x64 cold splitting - cross-split invoke unwinds through landing-pad trampoline in JIT and ELF so") {
    auto mod = std::make_unique<Module>("cold_split_eh");
    mod->add_external_symbol("cold_ext_add");

    {
        Function* fail = mod->create_function("split_fail", Type::i64(), {Type::i64()});
        Builder b(*mod);
        b.set_function(fail);
        BasicBlock* bb = b.append_block("entry");
        Value* v = b.add_block_param(bb, Type::i64());
        b.build_throw(v);
        fail->rebuild_cfg_predecessors();
    }

    Function* fn = mod->create_function("split_eh_fn", Type::i64(), {Type::i64()});
    {
        Builder b(*mod);
        b.set_function(fn);
        BasicBlock* entry = b.append_block("entry");
        BasicBlock* hot = b.append_block("hot");
        BasicBlock* hot_ok = b.append_block("hot_ok");
        BasicBlock* cold = b.append_block("slow");
        BasicBlock* cold_ok = b.append_block("slow_ok");
        BasicBlock* pad = b.append_block("unwind_pad");
        cold->set_cold();
        cold_ok->set_cold();

        Value* x = b.add_block_param(entry, Type::i64());
        b.position_at_end(entry);
        b.build_br_if(b.build_slt(x, b.build_iconst_i64(10)), hot, {}, cold, {});

        b.position_at_end(hot);
        Instruction* hot_inv = b.build_invoke("split_fail", Type::i64(), {x}, hot_ok, pad);

        b.position_at_end(hot_ok);
        b.build_ret(hot_inv->result());

        b.position_at_end(cold);
        Value* sum = x;
        for (int i = 0; i < 8; ++i) {
            sum = b.build_add(sum, b.build_call("cold_ext_add", Type::i64(), {sum, x, b.build_iconst_i64(i), x}));
        }
        Instruction* cold_inv = b.build_invoke("split_fail", Type::i64(), {sum}, cold_ok, pad);

        b.position_at_end(cold_ok);
        b.build_ret(cold_inv->result());

        b.position_at_end(pad);
        Value* exc = b.build_landing_pad(Type::i64());
        b.build_ret(b.build_add(exc, b.build_iconst_i64(7)));
        fn->rebuild_cfg_predecessors();
    }

    DiagnosticReporter diag;
    REQUIRE(verify_module(*mod, &diag));

    object::ObjectFile linux_obj = compile_split(*mod, Target::x64_linux());
    const object::CompiledFunctionInfo* cfi_hot = find_cfi(linux_obj, "split_eh_fn");
    const object::CompiledFunctionInfo* cfi_cold = find_cfi(linux_obj, "split_eh_fn.cold");
    REQUIRE(cfi_hot != nullptr);
    REQUIRE(cfi_cold != nullptr);
    CHECK(cfi_hot->exception_table.has_scopes());
    CHECK(cfi_cold->exception_table.has_scopes());
    CHECK(linux_obj.find_symbol("split_eh_fn.hot") != nullptr);

    const object::Section* text = linux_obj.get_section(".text");
    REQUIRE(text != nullptr);
    for (const auto& sc : cfi_cold->exception_table.scopes()) {
        CHECK(sc.landing_pad_offset < cfi_cold->text_size);
        CHECK_EQ(text->data[cfi_cold->text_offset + sc.landing_pad_offset], uint8_t{0xE9});
    }

    target::ElfSoOptions so_opts;
    so_opts.imports.push_back({"libext.so", {"cold_ext_add", "brass_throw", "brass_sysv_personality"}});
    target::ElfSoWriter so_writer(linux_obj, so_opts);
    std::vector<uint8_t> so_bytes = so_writer.write();
    if (!so_writer.error().empty()) std::fprintf(stderr, "ElfSoWriter err: %s\n", so_writer.error().c_str());
    CHECK(so_writer.error().empty());
    CHECK(so_bytes.size() > 1024u);

    object::ObjectFile coff_obj = compile_split(*mod, Target::x64_windows());
    CHECK(object::emit_coff_object(coff_obj).size() > 512u);

    if (Target::host().is_x64()) {
        object::ObjectFile host_obj = compile_split(*mod, Target::host());
        codegen::JitExecutionEngine jit(Target::host());
        jit.register_external_symbol("cold_ext_add", reinterpret_cast<void*>(&cold_ext_add));
        REQUIRE(jit.load_object(host_obj));
        auto p = jit.get_function_ptr<int64_t (*)(int64_t)>("split_eh_fn");
        REQUIRE(p != nullptr);
        CHECK_EQ(p(5), int64_t{12});
        int64_t s = 20;
        for (int i = 0; i < 8; ++i) s += cold_ext_add(s, 20, i, 20);
        CHECK_EQ(p(20), s + 7);
    }
}

TEST_CASE("x64 cold splitting - cold landing pad never gets zero LSDA offset") {
    auto mod = std::make_unique<Module>("cold_split_cold_pad");
    mod->add_external_symbol("cold_ext_add");

    {
        Function* fail = mod->create_function("cold_pad_fail", Type::i64(), {Type::i64()});
        Builder b(*mod);
        b.set_function(fail);
        BasicBlock* bb = b.append_block("entry");
        Value* v = b.add_block_param(bb, Type::i64());
        b.build_throw(v);
        fail->rebuild_cfg_predecessors();
    }

    Function* fn = mod->create_function("cold_pad_fn", Type::i64(), {Type::i64()});
    {
        Builder b(*mod);
        b.set_function(fn);
        BasicBlock* entry = b.append_block("entry");
        BasicBlock* hot = b.append_block("hot");
        BasicBlock* pad = b.append_block("cold_unwind_pad");
        BasicBlock* cold = b.append_block("slow");
        BasicBlock* cold_ok = b.append_block("slow_ok");
        pad->set_cold();
        cold->set_cold();
        cold_ok->set_cold();

        Value* x = b.add_block_param(entry, Type::i64());
        b.position_at_end(entry);
        b.build_br_if(b.build_slt(x, b.build_iconst_i64(10)), hot, {}, cold, {});

        b.position_at_end(hot);
        b.build_ret(b.build_add(x, b.build_iconst_i64(3)));

        b.position_at_end(pad);
        Value* exc = b.build_landing_pad(Type::i64());
        b.build_ret(b.build_add(exc, b.build_iconst_i64(11)));

        b.position_at_end(cold);
        Value* sum = x;
        for (int i = 0; i < 8; ++i) {
            sum = b.build_add(sum, b.build_call("cold_ext_add", Type::i64(), {sum, x, b.build_iconst_i64(i), x}));
        }
        Instruction* inv = b.build_invoke("cold_pad_fail", Type::i64(), {sum}, cold_ok, pad);

        b.position_at_end(cold_ok);
        b.build_ret(inv->result());
        fn->rebuild_cfg_predecessors();
    }

    DiagnosticReporter diag;
    REQUIRE(verify_module(*mod, &diag));

    object::ObjectFile elf_obj = compile_split(*mod, Target::x64_linux());
    const object::CompiledFunctionInfo* cfi_cold = find_cfi(elf_obj, "cold_pad_fn.cold");
    REQUIRE(cfi_cold != nullptr);
    REQUIRE(cfi_cold->exception_table.has_scopes());
    for (const auto& sc : cfi_cold->exception_table.scopes()) {
        CHECK(sc.landing_pad_offset > uint32_t{0});
        CHECK(sc.landing_pad_offset < cfi_cold->text_size);
    }

    if (Target::host().is_x64()) {
        object::ObjectFile host_obj = compile_split(*mod, Target::host());
        codegen::JitExecutionEngine jit(Target::host());
        jit.register_external_symbol("cold_ext_add", reinterpret_cast<void*>(&cold_ext_add));
        REQUIRE(jit.load_object(host_obj));
        auto p = jit.get_function_ptr<int64_t (*)(int64_t)>("cold_pad_fn");
        REQUIRE(p != nullptr);
        CHECK_EQ(p(4), int64_t{7});
        int64_t s = 20;
        for (int i = 0; i < 8; ++i) s += cold_ext_add(s, 20, i, 20);
        CHECK_EQ(p(20), s + 11);
    }
}

#ifdef BRASS_STANDALONE_TEST
BRASS_TEST_MAIN()
#endif
