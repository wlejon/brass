#include "test_framework.hpp"
#include <brass/mir/module.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/verifier.hpp>
#include <brass/mir/parser.hpp>
#include <brass/object/object_writer.hpp>
#include <brass/object/macho_writer.hpp>
#include <brass/target/macho_dylib_writer.hpp>
#include <brass/target/aot_linker.hpp>
#include "../../src/target/macho_dyld_info.hpp"
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <vector>
#include <string>
#if defined(__APPLE__)
#include <dlfcn.h>
#include <unistd.h>
#endif

using namespace brass;
using namespace brass::object;
using namespace brass::target;

namespace {

uint32_t read_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0] | (static_cast<uint32_t>(p[1]) << 8) |
                                 (static_cast<uint32_t>(p[2]) << 16) |
                                 (static_cast<uint32_t>(p[3]) << 24));
}

uint64_t read_u64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= (static_cast<uint64_t>(p[i]) << (i * 8));
    }
    return v;
}

} // namespace

TEST_CASE("Mach-O Writer - Header and Section Table Layout") {
    Module mod("test_macho");
    Function* fn = mod.create_function("simple_macho_add", Type::i64(), {Type::i64(), Type::i64()});

    Builder b(mod);
    b.set_function(fn);

    BasicBlock* entry = b.append_block("entry");
    Value* a = b.add_block_param(entry, Type::i64());
    Value* c = b.add_block_param(entry, Type::i64());
    Value* sum = b.build_add(a, c);
    b.build_ret(sum);

    fn->rebuild_cfg_predecessors();
    CHECK(verify_function(*fn));

    ObjectFile obj = compile_module_to_object(mod, Target::x64_macos());
    std::vector<uint8_t> macho_bytes = emit_macho_object(obj);

    CHECK(!macho_bytes.empty());
    CHECK(macho_bytes.size() >= 32);

    // 1. mach_header_64 (32 bytes)
    const uint8_t* hdr = macho_bytes.data();
    uint32_t magic = read_u32(hdr + 0);
    int32_t cputype = static_cast<int32_t>(read_u32(hdr + 4));
    int32_t cpusubtype = static_cast<int32_t>(read_u32(hdr + 8));
    uint32_t filetype = read_u32(hdr + 12);
    uint32_t ncmds = read_u32(hdr + 16);
    uint32_t sizeofcmds = read_u32(hdr + 20);

    CHECK_EQ(magic, macho::MH_MAGIC_64);
    CHECK_EQ(cputype, macho::CPU_TYPE_X86_64);
    CHECK_EQ(cpusubtype, macho::CPU_SUBTYPE_X86_64_ALL);
    CHECK_EQ(filetype, macho::MH_OBJECT);
    CHECK_EQ(ncmds, 4u); // LC_SEGMENT_64, LC_BUILD_VERSION, LC_SYMTAB, LC_DYSYMTAB
    CHECK(sizeofcmds > 0);

    // 2. Read LC_SEGMENT_64
    const uint8_t* cmd_ptr = hdr + 32;
    uint32_t seg_cmd = read_u32(cmd_ptr + 0);
    uint32_t seg_cmdsize = read_u32(cmd_ptr + 4);
    CHECK_EQ(seg_cmd, macho::LC_SEGMENT_64);

    uint32_t nsects = read_u32(cmd_ptr + 64);
    CHECK(nsects >= 2u); // __text and __eh_frame (and __const if stack maps present)

    bool found_text = false;
    bool found_unwind = false;

    const uint8_t* sec_ptr = cmd_ptr + 72;
    for (uint32_t i = 0; i < nsects; ++i) {
        char sectname[17] = {0};
        char segname[17] = {0};
        std::memcpy(sectname, sec_ptr + i * 80, 16);
        std::memcpy(segname, sec_ptr + i * 80 + 16, 16);

        uint64_t size = read_u64(sec_ptr + i * 80 + 40);
        uint32_t offset = read_u32(sec_ptr + i * 80 + 48);
        uint32_t align_pow2 = read_u32(sec_ptr + i * 80 + 52);
        uint32_t flags = read_u32(sec_ptr + i * 80 + 64);

        if (std::strcmp(sectname, "__text") == 0) {
            found_text = true;
            CHECK_EQ(std::string(segname), "__TEXT");
            CHECK(size > 0);
            CHECK(offset >= 32 + sizeofcmds);
            // 2^5: an x64 function's loop heads are 32-byte aligned from its start
            // (ModuleCompiler's kTextAlignment), so the section is too.
            CHECK_EQ(align_pow2, 5u);
            CHECK((flags & macho::S_ATTR_PURE_INSTRUCTIONS) != 0);
        } else if (std::strcmp(sectname, "__compact_unwind") == 0 || std::strcmp(sectname, "__eh_frame") == 0) {
            found_unwind = true;
            CHECK(size > 0);
            CHECK(align_pow2 >= 3u); // At least 8-byte aligned
        }
    }

    CHECK(found_text);
    CHECK(found_unwind);

    // 3. LC_BUILD_VERSION: ld warns about an object without one
    cmd_ptr += seg_cmdsize;
    REQUIRE_EQ(read_u32(cmd_ptr + 0), macho::LC_BUILD_VERSION);
    CHECK_EQ(read_u32(cmd_ptr + 4), 24u);
    CHECK_EQ(read_u32(cmd_ptr + 8), macho::PLATFORM_MACOS);
    CHECK(read_u32(cmd_ptr + 12) >= 0x000A0F00u);  // minos: at least 10.15
    CHECK(read_u32(cmd_ptr + 16) >= read_u32(cmd_ptr + 12));  // sdk
    CHECK_EQ(read_u32(cmd_ptr + 20), 0u);  // ntools
    cmd_ptr += 24;

    // 4. Read LC_SYMTAB
    uint32_t symtab_cmd = read_u32(cmd_ptr + 0);
    uint32_t symtab_cmdsize = read_u32(cmd_ptr + 4);
    CHECK_EQ(symtab_cmd, macho::LC_SYMTAB);
    CHECK_EQ(symtab_cmdsize, 24u);

    uint32_t symoff = read_u32(cmd_ptr + 8);
    uint32_t nsyms = read_u32(cmd_ptr + 12);
    uint32_t stroff = read_u32(cmd_ptr + 16);
    uint32_t strsize = read_u32(cmd_ptr + 20);

    CHECK(symoff > 0);
    CHECK(nsyms > 0);
    CHECK(stroff > symoff);
    CHECK(strsize > 0);

    // Verify symbol names have leading underscore
    const char* strtab = reinterpret_cast<const char*>(macho_bytes.data() + stroff);
    bool found_macho_fn = false;

    for (uint32_t i = 0; i < nsyms; ++i) {
        const uint8_t* sym = macho_bytes.data() + symoff + i * 16;
        uint32_t n_strx = read_u32(sym + 0);
        uint8_t n_type = sym[4];
        uint8_t n_sect = sym[5];

        if (n_strx < strsize) {
            const char* name = strtab + n_strx;
            if (std::strcmp(name, "_simple_macho_add") == 0) {
                found_macho_fn = true;
                CHECK_EQ(n_type, macho::N_SECT | macho::N_EXT);
                CHECK_EQ(n_sect, 1u); // 1st section is __text
            }
        }
    }

    CHECK(found_macho_fn);

    // 4. Read LC_DYSYMTAB
    cmd_ptr += symtab_cmdsize;
    uint32_t dysymtab_cmd = read_u32(cmd_ptr + 0);
    uint32_t dysymtab_cmdsize = read_u32(cmd_ptr + 4);
    CHECK_EQ(dysymtab_cmd, macho::LC_DYSYMTAB);
    CHECK_EQ(dysymtab_cmdsize, 80u);
}

TEST_CASE("Mach-O Writer - Relocations for Function Calls and Branches") {
    Module mod("test_macho_relocs");
    Function* f1 = mod.create_function("macho_callee", Type::i64(), {Type::i64()});
    Function* f2 = mod.create_function("macho_caller", Type::i64(), {Type::i64()});

    {
        Builder b(mod);
        b.set_function(f1);
        BasicBlock* entry = b.append_block("entry");
        Value* x = b.add_block_param(entry, Type::i64());
        Value* two = b.build_iconst_i64(2);
        Value* res = b.build_mul(x, two);
        b.build_ret(res);
        f1->rebuild_cfg_predecessors();
        CHECK(verify_function(*f1));
    }

    {
        Builder b(mod);
        b.set_function(f2);
        BasicBlock* entry = b.append_block("entry");
        Value* x = b.add_block_param(entry, Type::i64());
        Value* call_res = b.build_call("macho_callee", Type::i64(), {x});
        b.build_ret(call_res);
        f2->rebuild_cfg_predecessors();
        CHECK(verify_function(*f2));
    }

    ObjectFile obj = compile_module_to_object(mod, Target::x64_macos());
    std::vector<uint8_t> macho_bytes = emit_macho_object(obj);

    const uint8_t* hdr = macho_bytes.data();
    const uint8_t* cmd_ptr = hdr + 32;
    uint32_t nsects = read_u32(cmd_ptr + 64);

    bool found_branch_reloc = false;
    const uint8_t* sec_ptr = cmd_ptr + 72;
    for (uint32_t i = 0; i < nsects; ++i) {
        char sectname[17] = {0};
        std::memcpy(sectname, sec_ptr + i * 80, 16);

        if (std::strcmp(sectname, "__text") == 0) {
            uint32_t reloff = read_u32(sec_ptr + i * 80 + 56);
            uint32_t nreloc = read_u32(sec_ptr + i * 80 + 60);

            if (nreloc > 0 && reloff > 0) {
                const uint8_t* reloc_ptr = macho_bytes.data() + reloff;
                for (uint32_t r = 0; r < nreloc; ++r) {
                    uint32_t r_info = read_u32(reloc_ptr + r * 8 + 4);
                    uint32_t r_pcrel = (r_info >> 24) & 1;
                    uint32_t r_length = (r_info >> 25) & 3;
                    uint32_t r_extern = (r_info >> 27) & 1;
                    uint32_t r_type = (r_info >> 28) & 0xF;

                    if (r_type == macho::X86_64_RELOC_BRANCH) {
                        found_branch_reloc = true;
                        CHECK_EQ(r_pcrel, 1u);
                        CHECK_EQ(r_length, 2u); // 4-byte displacement
                        CHECK_EQ(r_extern, 1u);
                    }
                }
            }
        }
    }

    CHECK(found_branch_reloc);
}

TEST_CASE("Mach-O Writer - RoData Stack Maps Placement in __TEXT,__const") {
    Module mod("test_macho_const");
    Function* fn = mod.create_function("fn_stack_map", Type::i64(), {Type::i64()});

    Builder b(mod);
    b.set_function(fn);

    BasicBlock* entry = b.append_block("entry");
    Value* x = b.add_block_param(entry, Type::i64());
    b.build_ret(x);

    fn->rebuild_cfg_predecessors();
    CHECK(verify_function(*fn));

    ObjectFile obj = compile_module_to_object(mod, Target::x64_macos());
    std::vector<uint8_t> macho_bytes = emit_macho_object(obj);

    const uint8_t* hdr = macho_bytes.data();
    const uint8_t* cmd_ptr = hdr + 32;
    uint32_t nsects = read_u32(cmd_ptr + 64);

    bool found_const_sec = false;
    const uint8_t* sec_ptr = cmd_ptr + 72;
    for (uint32_t i = 0; i < nsects; ++i) {
        char sectname[17] = {0};
        char segname[17] = {0};
        std::memcpy(sectname, sec_ptr + i * 80, 16);
        std::memcpy(segname, sec_ptr + i * 80 + 16, 16);

        if (std::strcmp(sectname, "__const") == 0) {
            found_const_sec = true;
            CHECK_EQ(std::string(segname), "__TEXT");
        }
    }

    CHECK(found_const_sec);
}

TEST_CASE("Mach-O Dylib Writer - Direct Emission Structure") {
    Module mod("test_macho_dylib");
    Function* fn = mod.create_function("dylib_mult", Type::i64(), {Type::i64(), Type::i64()});

    Builder b(mod);
    b.set_function(fn);

    BasicBlock* entry = b.append_block("entry");
    Value* a = b.add_block_param(entry, Type::i64());
    Value* c = b.add_block_param(entry, Type::i64());
    Value* prod = b.build_mul(a, c);
    b.build_ret(prod);

    fn->rebuild_cfg_predecessors();
    CHECK(verify_function(*fn));

    LinkerOptions opts;
    opts.format = OutputFormat::MacOSMachODylib;
    opts.soname = "libdylib_mult.dylib";
    opts.export_all_functions = true;

    std::vector<uint8_t> dylib_bytes = AotLinker::link(mod, Target::x64_macos(), opts);
    REQUIRE(dylib_bytes.size() >= 4096);

    const uint8_t* hdr = dylib_bytes.data();
    uint32_t magic = read_u32(hdr + 0);
    int32_t cputype = static_cast<int32_t>(read_u32(hdr + 4));
    uint32_t filetype = read_u32(hdr + 12);
    uint32_t ncmds = read_u32(hdr + 16);
    uint32_t flags = read_u32(hdr + 24);

    CHECK_EQ(magic, macho::MH_MAGIC_64);
    CHECK_EQ(cputype, macho::CPU_TYPE_X86_64);
    CHECK_EQ(filetype, macho::MH_DYLIB);
    CHECK(ncmds >= 7u);
    CHECK((flags & macho::MH_NOUNDEFS) != 0);
    CHECK((flags & macho::MH_DYLDLINK) != 0);
    CHECK((flags & macho::MH_TWOLEVEL) != 0);

    // Verify load commands
    const uint8_t* p = hdr + 32;
    bool has_text_seg = false;
    bool has_linkedit_seg = false;
    bool has_id_dylib = false;
    bool has_load_dylib = false;
    bool has_dyld_info = false;
    bool has_symtab = false;
    bool has_dysymtab = false;

    for (uint32_t c = 0; c < ncmds; ++c) {
        uint32_t cmd = read_u32(p + 0);
        uint32_t cmdsize = read_u32(p + 4);

        if (cmd == macho::LC_SEGMENT_64) {
            char segname[17] = {0};
            std::memcpy(segname, p + 8, 16);
            if (std::strcmp(segname, "__TEXT") == 0) has_text_seg = true;
            if (std::strcmp(segname, "__LINKEDIT") == 0) has_linkedit_seg = true;
        } else if (cmd == macho::LC_ID_DYLIB) {
            has_id_dylib = true;
        } else if (cmd == macho::LC_LOAD_DYLIB) {
            has_load_dylib = true;
        } else if (cmd == macho::LC_DYLD_INFO_ONLY) {
            has_dyld_info = true;
        } else if (cmd == macho::LC_SYMTAB) {
            has_symtab = true;
        } else if (cmd == macho::LC_DYSYMTAB) {
            has_dysymtab = true;
        }

        p += cmdsize;
    }

    CHECK(has_text_seg);
    CHECK(has_linkedit_seg);
    CHECK(has_id_dylib);
    CHECK(has_load_dylib);
    CHECK(has_dyld_info);
    CHECK(has_symtab);
    CHECK(has_dysymtab);
}

// A function with landing pads is described to the unwinder with its LSDA
// and the CIE naming brass_sysv_personality, bound by dyld, as the ELF
// shared-object writer does. The dylib once carried only the plain "zR" CIE,
// so a C++ BrassException a helper or host function threw passed through
// the module's frames and missed every pad.
TEST_CASE("Mach-O Dylib Writer - a function with landing pads names the personality and its LSDA") {
    const char* src = R"(module @dylib_eh
func @dy_thrower(%x: i64) -> i64 {
b0:
  throw %x
}
func @dy_catcher(%x: i64) -> i64 {
b0:
  %v = invoke.i64 @dy_thrower(%x), ok, bad
ok:
  ret %v
bad:
  %e = landing_pad.i64
  ret %e
}
)";
    for (const Target target : {Target::x64_macos(), Target::aarch64_macos()}) {
        DiagnosticReporter diag;
        auto mod = parse_module(src, &diag);
        REQUIRE(mod != nullptr);
        REQUIRE(verify_module(*mod, &diag));
        ObjectFile obj = compile_module_to_object(*mod, target);
        bool any_scopes = false;
        for (const auto& fn : obj.functions) any_scopes = any_scopes || fn.exception_table.has_scopes();
        REQUIRE(any_scopes);

        ImportLibrary rt{"@rpath/libbrass_rt.dylib", {"brass_sysv_personality"}};
        for (const auto& s : obj.symbols) {
            if (s.section_index == SECTION_UNDEF) rt.symbols.push_back(s.name);
        }
        MachODylibOptions opts;
        opts.imports.push_back(rt);
        std::string err;
        std::vector<uint8_t> dylib = MachODylibWriter::emit(obj, opts, &err);
        CHECK_EQ(err, std::string());
        REQUIRE(!dylib.empty());
        auto contains = [&](const char* s) {
            const size_t n = std::strlen(s) + 1;  // with the terminator
            return std::search(dylib.begin(), dylib.end(), s, s + n) != dylib.end();
        };
        CHECK(contains("zR"));
        CHECK(contains("zPLR"));
        CHECK(contains("_brass_sysv_personality"));
    }
}

// What ld needs from a relocatable object to give each function its own
// pads: an FDE per function under a CIE whose personality is a GOT-pointer
// relocation against the symbol, and each LSDA under a symbol of its own in
// __TEXT,__gcc_except_tab, with the FDE's resolved pointers landing on the
// function and on that symbol. The object once carried __compact_unwind
// entries whose LSDA fields were bare offsets into a section it named
// __const: ld resolved all of them to the first function's table, so only
// the first function with a pad in an object ever caught.
TEST_CASE("Mach-O Writer - every function with landing pads gets its own LSDA atom") {
    const char* src = R"(module @obj_eh
func @ob_thrower(%x: i64) -> i64 {
b0:
  throw %x
}
func @ob_first(%x: i64) -> i64 {
b0:
  %v = invoke.i64 @ob_thrower(%x), ok, bad
ok:
  ret %v
bad:
  %e = landing_pad.i64
  ret %e
}
func @ob_second(%x: i64) -> i64 {
b0:
  %v = invoke.i64 @ob_first(%x), ok, bad
ok:
  ret %v
bad:
  %e = landing_pad.i64
  %r = add %e, %x
  ret %r
}
)";
    for (const Target target : {Target::x64_macos(), Target::aarch64_macos()}) {
        DiagnosticReporter diag;
        auto mod = parse_module(src, &diag);
        REQUIRE(mod != nullptr);
        REQUIRE(verify_module(*mod, &diag));
        ObjectFile obj = compile_module_to_object(*mod, target);
        const std::vector<uint8_t> bytes = emit_macho_object(obj);
        REQUIRE(bytes.size() >= 32);

        struct Sec {
            std::string name, seg;
            uint64_t addr = 0, size = 0;
            uint32_t offset = 0, reloff = 0, nreloc = 0;
        };
        std::vector<Sec> secs;
        const uint8_t* seg = bytes.data() + 32;
        REQUIRE_EQ(read_u32(seg), macho::LC_SEGMENT_64);
        const uint32_t nsects = read_u32(seg + 64);
        for (uint32_t i = 0; i < nsects; ++i) {
            const uint8_t* p = seg + 72 + i * 80;
            char sectname[17] = {0};
            char segname[17] = {0};
            std::memcpy(sectname, p, 16);
            std::memcpy(segname, p + 16, 16);
            secs.push_back({sectname, segname, read_u64(p + 32), read_u64(p + 40), read_u32(p + 48),
                            read_u32(p + 56), read_u32(p + 60)});
        }
        const Sec* eh = nullptr;
        const Sec* lsda = nullptr;
        uint8_t lsda_sect = 0;
        for (size_t i = 0; i < secs.size(); ++i) {
            CHECK(secs[i].name != "__compact_unwind");
            if (secs[i].name == "__eh_frame") eh = &secs[i];
            if (secs[i].name == "__gcc_except_tab") {
                lsda = &secs[i];
                lsda_sect = static_cast<uint8_t>(i + 1);
            }
        }
        REQUIRE(eh != nullptr);
        REQUIRE(lsda != nullptr);
        CHECK_EQ(lsda->seg, std::string("__TEXT"));

        const uint8_t* symtab = seg + read_u32(seg + 4) + 24;  // past LC_BUILD_VERSION
        REQUIRE_EQ(read_u32(symtab), macho::LC_SYMTAB);
        const uint32_t symoff = read_u32(symtab + 8);
        const uint32_t nsyms = read_u32(symtab + 12);
        const char* strtab = reinterpret_cast<const char*>(bytes.data() + read_u32(symtab + 16));
        auto sym_name = [&](uint32_t i) { return std::string(strtab + read_u32(bytes.data() + symoff + i * 16)); };
        auto sym_value = [&](uint32_t i) { return read_u64(bytes.data() + symoff + i * 16 + 8); };
        std::vector<uint64_t> lsda_atoms;
        std::vector<uint64_t> fn_starts;
        for (uint32_t i = 0; i < nsyms; ++i) {
            const uint8_t* s = bytes.data() + symoff + i * 16;
            const std::string name = sym_name(i);
            if (name.rfind("_GCC_except_table", 0) == 0) {
                CHECK_EQ(s[4], macho::N_SECT);  // local
                CHECK_EQ(s[5], lsda_sect);
                lsda_atoms.push_back(sym_value(i));
            }
            if (name == "_ob_first" || name == "_ob_second") fn_starts.push_back(sym_value(i));
        }
        std::sort(lsda_atoms.begin(), lsda_atoms.end());
        REQUIRE_EQ(lsda_atoms.size(), size_t{2});
        REQUIRE_EQ(fn_starts.size(), size_t{2});
        CHECK(lsda_atoms[0] == lsda->addr);
        CHECK(lsda_atoms[0] < lsda_atoms[1]);
        CHECK(lsda_atoms[1] < lsda->addr + lsda->size);

        // The one relocation of __eh_frame: the personality, through the GOT.
        REQUIRE_EQ(eh->nreloc, 1u);
        const uint32_t r_info = read_u32(bytes.data() + eh->reloff + 4);
        CHECK_EQ((r_info >> 24) & 1, 1u);  // pcrel
        CHECK_EQ((r_info >> 25) & 3, 2u);  // 4 bytes
        CHECK_EQ((r_info >> 27) & 1, 1u);  // extern
        CHECK_EQ((r_info >> 28) & 0xF, target.is_aarch64() ? uint32_t{macho::ARM64_RELOC_POINTER_TO_GOT}
                                                           : uint32_t{macho::X86_64_RELOC_GOT});
        CHECK_EQ(sym_name(r_info & 0x00FFFFFFu), std::string("_brass_sysv_personality"));

        // Each FDE that has an LSDA: its function start and its LSDA, as
        // resolved in place, are a catcher and that catcher's own table.
        std::vector<uint64_t> fde_fns;
        std::vector<uint64_t> fde_lsdas;
        const uint8_t* ehp = bytes.data() + eh->offset;
        for (uint64_t at = 0; at + 8 <= eh->size;) {
            const uint32_t len = read_u32(ehp + at);
            if (len == 0) break;
            const bool is_fde = read_u32(ehp + at + 4) != 0;
            if (is_fde && ehp[at + 16] == 4) {
                auto pcrel = [&](uint64_t field) {
                    return eh->addr + field + static_cast<int64_t>(static_cast<int32_t>(read_u32(ehp + field)));
                };
                fde_fns.push_back(pcrel(at + 8));
                fde_lsdas.push_back(pcrel(at + 17));
            }
            at += 4 + len;
        }
        std::sort(fde_fns.begin(), fde_fns.end());
        std::sort(fde_lsdas.begin(), fde_lsdas.end());
        std::sort(fn_starts.begin(), fn_starts.end());
        CHECK(fde_fns == fn_starts);
        CHECK(fde_lsdas == lsda_atoms);
    }
}

TEST_CASE("Mach-O Writer - LC_BUILD_VERSION carries the requested or resolved platform and versions") {
    CHECK_EQ(MachOBuildVersion::parse_version("11").value_or(0), 0x000B0000u);
    CHECK_EQ(MachOBuildVersion::parse_version("10.15").value_or(0), 0x000A0F00u);
    CHECK_EQ(MachOBuildVersion::parse_version("13.3.1").value_or(0), 0x000D0301u);
    CHECK(!MachOBuildVersion::parse_version(""));
    CHECK(!MachOBuildVersion::parse_version("11."));
    CHECK(!MachOBuildVersion::parse_version("1.2.3.4"));
    CHECK(!MachOBuildVersion::parse_version("11.256"));
    CHECK(!MachOBuildVersion::parse_version("v11"));

    // An arm64 macOS minimum is never below 11.0, its first release.
    MachOBuildVersion old;
    old.minos = 0x000A0D00u;
    CHECK_EQ(MachOBuildVersion::resolve(Target::aarch64_macos(), old).minos, 0x000B0000u);
    CHECK_EQ(MachOBuildVersion::resolve(Target::x64_macos(), old).minos, 0x000A0D00u);

    Module mod("test_macho_bv");
    Function* fn = mod.create_function("bv_fn", Type::i64(), {Type::i64()});
    Builder b(mod);
    b.set_function(fn);
    BasicBlock* entry = b.append_block("entry");
    b.build_ret(b.add_block_param(entry, Type::i64()));
    fn->rebuild_cfg_predecessors();
    REQUIRE(verify_function(*fn));
    ObjectFile obj = compile_module_to_object(mod, Target::aarch64_macos());

    // An iOS simulator object: the same code, another platform.
    MachOBuildVersion sim;
    sim.platform = macho::PLATFORM_IOSSIMULATOR;
    sim.minos = 0x000F0200u;
    std::vector<uint8_t> bytes = MachOWriter(obj, sim).write();
    REQUIRE(bytes.size() >= 32);
    const uint32_t ncmds = read_u32(bytes.data() + 16);
    const uint8_t* cmd = bytes.data() + 32;
    bool found = false;
    for (uint32_t i = 0; i < ncmds; ++i) {
        if (read_u32(cmd) == macho::LC_BUILD_VERSION) {
            found = true;
            CHECK_EQ(read_u32(cmd + 8), macho::PLATFORM_IOSSIMULATOR);
            CHECK_EQ(read_u32(cmd + 12), 0x000F0200u);
            CHECK(read_u32(cmd + 16) >= 0x000F0200u);
        }
        cmd += read_u32(cmd + 4);
    }
    CHECK(found);
}

TEST_CASE("Mach-O Dylib Writer - zero-tail .data splits into S_ZEROFILL __bss") {
    constexpr size_t kTailBytes = 128 * 1024;
    constexpr uint64_t kInitVal = 0x123456789ABCDEF0ULL;
    constexpr size_t kTailSymOffset = 64 * 1024;

    for (const Target target : {Target::x64_macos(), Target::aarch64_macos()}) {
        Module mod("test_macho_bss");
        Function* fn = mod.create_function("read_bss_pair", Type::i64(), {});
        mod.add_external_symbol("init_word");
        mod.add_external_symbol("bss_word");
        Builder b(mod);
        b.set_function(fn);
        b.append_block("entry");
        Value* init_addr = b.build_func_addr("init_word");
        Value* tail_addr = b.build_func_addr("bss_word");
        Value* init_v = b.build_load(Type::i64(), init_addr, 0);
        Value* tail_v = b.build_load(Type::i64(), tail_addr, 0);
        b.build_ret(b.build_add(init_v, tail_v));
        fn->rebuild_cfg_predecessors();
        REQUIRE(verify_function(*fn));

        ObjectFile obj = compile_module_to_object(mod, target);
        auto& data = obj.get_or_create_section(
            ".data", SectionKind::Data, SectionFlags::Read | SectionFlags::Write | SectionFlags::Alloc, 8);
        const int32_t data_idx = obj.get_section_index(".data");
        REQUIRE(data_idx >= 0);
        data.data.assign(16 + kTailBytes, 0);
        std::memcpy(data.data.data(), &kInitVal, sizeof(kInitVal));
        obj.add_symbol({"init_word", data_idx, 0, 8, SymbolBinding::Global, SymbolType::Object});
        obj.add_symbol({"bss_word", data_idx, kTailSymOffset, 8, SymbolBinding::Global, SymbolType::Object});

        MachODylibOptions opts;
        opts.export_all_functions = true;
        opts.explicit_exports = {"init_word", "bss_word"};
        std::string err;
        std::vector<uint8_t> dylib = MachODylibWriter::emit(obj, opts, &err);
        CHECK_EQ(err, std::string());
        REQUIRE(!dylib.empty());
        CHECK(dylib.size() < 64u * 1024u);

        const uint32_t ncmds = read_u32(dylib.data() + 16);
        const uint8_t* cmd = dylib.data() + 32;
        bool saw_data_sec = false;
        bool saw_bss_sec = false;
        uint64_t data_vmend = 0;
        uint64_t data_filesize = 0;
        uint64_t data_vmsize = 0;
        uint64_t linkedit_vmaddr = 0;
        uint64_t data_vaddr = 0;
        uint64_t data_sec_size = 0;
        uint64_t bss_vaddr = 0;
        uint32_t sect_ord_base = 1;
        uint8_t data_ordinal = 0;
        uint8_t bss_ordinal = 0;
        uint32_t symoff = 0, nsyms = 0, stroff = 0;
        for (uint32_t i = 0; i < ncmds; ++i) {
            if (read_u32(cmd) == macho::LC_SEGMENT_64) {
                char segname[17] = {};
                std::memcpy(segname, cmd + 8, 16);
                const uint64_t seg_vmaddr = read_u64(cmd + 24);
                const uint64_t seg_vmsize = read_u64(cmd + 32);
                const uint64_t seg_filesize = read_u64(cmd + 48);
                const uint32_t nsects = read_u32(cmd + 64);
                if (std::strcmp(segname, "__DATA") == 0) {
                    data_vmend = seg_vmaddr + seg_vmsize;
                    data_vmsize = seg_vmsize;
                    data_filesize = seg_filesize;
                    const uint8_t* sec = cmd + 72;
                    for (uint32_t s = 0; s < nsects; ++s, sec += 80) {
                        char sectname[17] = {};
                        std::memcpy(sectname, sec, 16);
                        const uint64_t sec_addr = read_u64(sec + 32);
                        const uint64_t sec_size = read_u64(sec + 40);
                        const uint32_t sec_fileoff = read_u32(sec + 48);
                        const uint32_t sec_flags = read_u32(sec + 64);
                        if (std::strcmp(sectname, "__data") == 0) {
                            saw_data_sec = true;
                            data_vaddr = sec_addr;
                            data_sec_size = sec_size;
                            data_ordinal = static_cast<uint8_t>(sect_ord_base + s);
                            CHECK(sec_size > 0);
                            CHECK(sec_fileoff > 0);
                        } else if (std::strcmp(sectname, "__bss") == 0) {
                            saw_bss_sec = true;
                            bss_vaddr = sec_addr;
                            bss_ordinal = static_cast<uint8_t>(sect_ord_base + s);
                            CHECK_EQ(sec_flags & 0xFFu, macho::S_ZEROFILL);
                            CHECK_EQ(sec_fileoff, 0u);
                            CHECK(sec_size >= 120u * 1024u);
                        }
                    }
                } else if (std::strcmp(segname, "__LINKEDIT") == 0) {
                    linkedit_vmaddr = seg_vmaddr;
                }
                sect_ord_base += nsects;
            } else if (read_u32(cmd) == macho::LC_SYMTAB) {
                symoff = read_u32(cmd + 8);
                nsyms = read_u32(cmd + 12);
                stroff = read_u32(cmd + 16);
            }
            cmd += read_u32(cmd + 4);
        }
        CHECK(saw_data_sec);
        CHECK(saw_bss_sec);
        CHECK_EQ(bss_vaddr, data_vaddr + data_sec_size);
        CHECK(data_vmsize > data_filesize);
        CHECK(linkedit_vmaddr >= data_vmend);
        // Verify n_sect mapping in LC_SYMTAB for head (__data) and tail (__bss).
        bool checked_init_sect = false, checked_tail_sect = false;
        for (uint32_t i = 0; i < nsyms; ++i) {
            const uint8_t* nl = dylib.data() + symoff + static_cast<size_t>(i) * 16;
            const uint32_t strx = read_u32(nl);
            const uint8_t n_sect = nl[5];
            const char* name = reinterpret_cast<const char*>(dylib.data() + stroff + strx);
            if (std::strcmp(name, "_init_word") == 0) {
                CHECK_EQ(n_sect, data_ordinal);
                checked_init_sect = true;
            } else if (std::strcmp(name, "_bss_word") == 0) {
                CHECK_EQ(n_sect, bss_ordinal);
                checked_tail_sect = true;
            }
        }
        CHECK(checked_init_sect);
        CHECK(checked_tail_sect);

#if defined(__APPLE__)
        if (target == Target::host()) {
            const std::filesystem::path tmp =
                std::filesystem::temp_directory_path() /
                ("brass_test_macho_bss_" + std::to_string(getpid()) + ".dylib");
            struct ScopedRm {
                std::filesystem::path p;
                ~ScopedRm() { std::filesystem::remove(p); }
            } rm{tmp};
            std::filesystem::remove(tmp);
            MachODylibWriter writer(obj, opts);
            REQUIRE(writer.write_to_file(tmp.string()));
            void* handle = dlopen(tmp.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!handle) std::fprintf(stderr, "dlopen failed: %s\n", dlerror() ? dlerror() : "unknown");
            REQUIRE(handle != nullptr);
            auto* fn_ptr = reinterpret_cast<uint64_t (*)()>(dlsym(handle, "read_bss_pair"));
            auto* init_ptr = reinterpret_cast<uint64_t*>(dlsym(handle, "init_word"));
            auto* tail_ptr = reinterpret_cast<uint64_t*>(dlsym(handle, "bss_word"));
            REQUIRE(fn_ptr != nullptr);
            REQUIRE(init_ptr != nullptr);
            REQUIRE(tail_ptr != nullptr);
            CHECK_EQ(*init_ptr, kInitVal);
            CHECK_EQ(*tail_ptr, 0ULL);
            CHECK_EQ(fn_ptr(), kInitVal);
            *tail_ptr = 42ULL;
            CHECK_EQ(fn_ptr(), kInitVal + 42ULL);
            dlclose(handle);
        }
#endif
    }
}

TEST_CASE("Mach-O Dylib Writer - EH personality in __DATA_CONST keeps __bss split") {
    const char* src = R"(module @dylib_eh_bss
func @eb_thrower(%x: i64) -> i64 {
b0:
  throw %x
}
func @eb_catcher(%x: i64) -> i64 {
b0:
  %v = invoke.i64 @eb_thrower(%x), ok, bad
ok:
  ret %v
bad:
  %e = landing_pad.i64
  ret %e
}
)";
    DiagnosticReporter diag;
    auto mod = parse_module(src, &diag);
    REQUIRE(mod != nullptr);
    REQUIRE(verify_module(*mod, &diag));
    ObjectFile obj = compile_module_to_object(*mod, Target::aarch64_macos());
    auto& data = obj.get_or_create_section(
        ".data", SectionKind::Data, SectionFlags::Read | SectionFlags::Write | SectionFlags::Alloc, 8);
    data.data.assign(16 + 128u * 1024u, 0);
    const uint64_t head = 0x55AAULL;
    std::memcpy(data.data.data(), &head, sizeof(head));

    ImportLibrary rt{"@rpath/libbrass_rt.dylib", {"brass_sysv_personality"}};
    for (const auto& s : obj.symbols) {
        if (s.section_index == SECTION_UNDEF) rt.symbols.push_back(s.name);
    }
    MachODylibOptions opts;
    opts.imports.push_back(rt);
    std::string err;
    std::vector<uint8_t> dylib = MachODylibWriter::emit(obj, opts, &err);
    CHECK_EQ(err, std::string());
    REQUIRE(!dylib.empty());
    CHECK(dylib.size() < 64u * 1024u);

    const uint32_t ncmds = read_u32(dylib.data() + 16);
    const uint8_t* cmd = dylib.data() + 32;
    bool saw_const = false, saw_bss = false;
    for (uint32_t i = 0; i < ncmds; ++i) {
        if (read_u32(cmd) == macho::LC_SEGMENT_64) {
            char segname[17] = {};
            std::memcpy(segname, cmd + 8, 16);
            const uint32_t nsects = read_u32(cmd + 64);
            const uint8_t* sec = cmd + 72;
            for (uint32_t s = 0; s < nsects; ++s, sec += 80) {
                char sectname[17] = {};
                std::memcpy(sectname, sec, 16);
                if (std::strcmp(segname, "__DATA_CONST") == 0 && std::strcmp(sectname, "__const") == 0) {
                    saw_const = true;
                }
                if (std::strcmp(segname, "__DATA") == 0 && std::strcmp(sectname, "__bss") == 0) {
                    saw_bss = true;
                    CHECK_EQ(read_u32(sec + 64) & 0xFFu, macho::S_ZEROFILL);
                }
            }
        }
        cmd += read_u32(cmd + 4);
    }
    CHECK(saw_const);
    CHECK(saw_bss);
}

TEST_CASE("Mach-O Dyld Info - build_rebase_opcodes coalesces runs and encodes deltas") {
    using macho_dyld::RebaseEntry;
    using macho_dyld::build_rebase_opcodes;

    // Empty input produces empty opcode stream.
    CHECK(build_rebase_opcodes({}).empty());

    // Unsorted + duplicate + singleton + short run (<=15) + long run (>15) +
    // scaled gap (8..120) + large ULEB gap + segment transition.
    std::vector<RebaseEntry> entries;
    // Segment 1: singleton at 0x10 (1)
    entries.push_back({1, 0x10});
    entries.push_back({1, 0x10});  // duplicate
    // Scaled gap: cur_off = 0x18 -> 0x30 (delta = 0x18 = 3 * 8), run of 3 (0x30, 0x38, 0x40)
    entries.push_back({1, 0x40});
    entries.push_back({1, 0x30});
    entries.push_back({1, 0x38});
    // Large gap: cur_off = 0x48 -> 0x148 (delta = 0x100 = 256), run of 20 (ULEB times)
    for (uint64_t i = 0; i < 20; ++i) {
        entries.push_back({1, 0x148 + i * 8});
    }
    // Segment 2: run of 15 (IMM times max)
    for (uint64_t i = 0; i < 15; ++i) {
        entries.push_back({2, 0x08 + i * 8});
    }

    const std::vector<uint8_t> ops = build_rebase_opcodes(entries);
    REQUIRE(!ops.empty());
    CHECK_EQ(ops.size() % 8, size_t{0});

    const std::vector<uint8_t> expected_prefix = {
        0x11,              // SET_TYPE_IMM | POINTER
        0x21, 0x10,        // SET_SEGMENT_AND_OFFSET_ULEB seg=1, off=0x10
        0x51,              // DO_REBASE_IMM_TIMES | 1
        0x43,              // ADD_ADDR_IMM_SCALED | 3 (delta 0x18)
        0x53,              // DO_REBASE_IMM_TIMES | 3
        0x30, 0x80, 0x02,  // ADD_ADDR_ULEB 0x100
        0x60, 0x14,        // DO_REBASE_ULEB_TIMES 20
        0x22, 0x08,        // SET_SEGMENT_AND_OFFSET_ULEB seg=2, off=0x08
        0x5F,              // DO_REBASE_IMM_TIMES | 15
        0x00,              // DONE
    };
    REQUIRE(ops.size() >= expected_prefix.size());
    CHECK(std::equal(expected_prefix.begin(), expected_prefix.end(), ops.begin()));
}

TEST_CASE("Mach-O Dylib Writer - strip_local_symbols drops local functions and keeps exports/imports") {
    const char* src = R"(module @strip_locals
extern @ext_noop() -> i64
func @local_helper(%x: i64) -> i64 { b0: %k = iconst.i64 7  %y = add.i64 %x, %k  ret %y }
func @exported_entry(%x: i64) -> i64 { b0: %a = call.i64 @local_helper(%x)  %b = call.i64 @ext_noop()  %c = add.i64 %a, %b  ret %c })";
    DiagnosticReporter diag;
    auto mod = parse_module(src, &diag);
    REQUIRE(mod != nullptr && verify_module(*mod, &diag));
    ObjectFile obj = compile_module_to_object(*mod, Target::aarch64_macos());
    for (auto& sym : obj.symbols) {
        if (sym.name == "local_helper") sym.binding = SymbolBinding::Local;
    }
    MachODylibOptions opts;
    opts.export_all_functions = false;
    opts.explicit_exports = {"exported_entry"};
    opts.strip_local_symbols = true;
    opts.imports.push_back({"@rpath/libext.dylib", {"ext_noop"}});
    std::string err;
    std::vector<uint8_t> dylib = MachODylibWriter::emit(obj, opts, &err);
    CHECK_EQ(err, std::string());
    REQUIRE(!dylib.empty());
    MachODylibOptions keep_opts = opts;
    keep_opts.strip_local_symbols = false;
    std::vector<uint8_t> kept = MachODylibWriter::emit(obj, keep_opts, &err);
    CHECK_EQ(err, std::string());
    REQUIRE(!kept.empty());

    auto read_sym_counts = [](const std::vector<uint8_t>& img, uint32_t& nsyms, uint32_t& nlocal,
                              uint32_t& iextdef, uint32_t& nextdef, uint32_t& iundef, uint32_t& nundef) {
        const uint32_t ncmds = read_u32(img.data() + 16);
        const uint8_t* cmd = img.data() + 32;
        for (uint32_t i = 0; i < ncmds; ++i, cmd += read_u32(cmd + 4)) {
            const uint32_t c = read_u32(cmd);
            if (c == macho::LC_SYMTAB) nsyms = read_u32(cmd + 12);
            if (c == macho::LC_DYSYMTAB) {
                nlocal = read_u32(cmd + 12); iextdef = read_u32(cmd + 16); nextdef = read_u32(cmd + 20);
                iundef = read_u32(cmd + 24); nundef = read_u32(cmd + 28);
            }
        }
    };
    uint32_t s_ns = 0, s_nl = 0, s_ie = 0, s_ne = 0, s_iu = 0, s_nu = 0;
    uint32_t k_ns = 0, k_nl = 0, k_ie = 0, k_ne = 0, k_iu = 0, k_nu = 0;
    read_sym_counts(dylib, s_ns, s_nl, s_ie, s_ne, s_iu, s_nu);
    read_sym_counts(kept, k_ns, k_nl, k_ie, k_ne, k_iu, k_nu);
    CHECK(k_nl >= 1);
    CHECK_EQ(s_nl, uint32_t(0));
    CHECK_EQ(s_ie, uint32_t(0));
    CHECK_EQ(s_ne, k_ne);
    CHECK_EQ(s_iu, s_ne);
    CHECK_EQ(s_nu, k_nu);
    CHECK_EQ(s_ns, s_ne + s_nu);
    CHECK(dylib.size() < kept.size());

    const uint32_t ncmds = read_u32(dylib.data() + 16);
    const uint8_t* cmd = dylib.data() + 32;
    for (uint32_t i = 0; i < ncmds; ++i, cmd += read_u32(cmd + 4)) {
        if (read_u32(cmd) == macho::LC_DYSYMTAB) {
            const uint32_t ind_off = read_u32(cmd + 56), n_ind = read_u32(cmd + 60);
            CHECK(n_ind > 0);
            for (uint32_t j = 0; j < n_ind; ++j) {
                const uint32_t sym_idx = read_u32(dylib.data() + ind_off + j * 4);
                CHECK(sym_idx >= s_iu && sym_idx < s_ns);
            }
        }
    }
#if defined(__APPLE__)
    const char* host_src = R"(module @strip_locals_host
func @local_add(%x: i64) -> i64 { b0: %k = iconst.i64 9  %y = add.i64 %x, %k  ret %y }
func @host_entry(%x: i64) -> i64 { b0: %a = call.i64 @local_add(%x)  ret %a })";
    auto hmod = parse_module(host_src, &diag);
    REQUIRE(hmod != nullptr && verify_module(*hmod, &diag));
    ObjectFile hobj = compile_module_to_object(*hmod, Target::host());
    for (auto& sym : hobj.symbols) { if (sym.name == "local_add") sym.binding = SymbolBinding::Local; }
    LinkerOptions lopts;
    lopts.format = OutputFormat::MacOSMachODylib;
    lopts.export_all_functions = false;
    lopts.explicit_exports = {"host_entry"};
    lopts.strip_local_symbols = true;
    const auto tmp = std::filesystem::temp_directory_path() / ("brass_strip_locals_" + std::to_string(getpid()) + ".dylib");
    struct ScopedRm { std::filesystem::path p; ~ScopedRm() { std::filesystem::remove(p); } } rm{tmp};
    std::filesystem::remove(tmp);
    REQUIRE(AotLinker::link_to_file(hobj, tmp.string(), lopts, &err));
    void* handle = dlopen(tmp.c_str(), RTLD_NOW | RTLD_LOCAL);
    REQUIRE(handle != nullptr);
    auto* entry = reinterpret_cast<int64_t (*)(int64_t)>(dlsym(handle, "host_entry"));
    REQUIRE(entry != nullptr);
    CHECK_EQ(entry(33), int64_t(42));
    dlclose(handle);
#endif
}
