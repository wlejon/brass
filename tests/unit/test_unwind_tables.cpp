#include "test_framework.hpp"
#include <brass/brass.hpp>
#include <brass/runtime/exception.hpp>
#include <brass/object/object_writer.hpp>
#include <brass/object/coff_writer.hpp>

using namespace brass;
using namespace brass::runtime;
using namespace brass::object;

TEST_CASE("Unwind Tables - FunctionExceptionTable Scope Lookup") {
    FunctionExceptionTable table("test_fn", 0, 100);
    table.add_scope(10, 20, 50);
    table.add_scope(30, 45, 80);

    CHECK(table.has_scopes());
    CHECK_EQ(table.scopes().size(), 2u);

    // If call is at 15 (return address is 20):
    // find_scope with return IP = 20: func_ip_offset = 20, call_ip = 19 -> matches [10, 20)
    const ExceptionScopeEntry* s1 = table.find_scope(20);
    REQUIRE(s1 != nullptr);
    CHECK_EQ(s1->begin_offset, 10u);
    CHECK_EQ(s1->end_offset, 20u);
    CHECK_EQ(s1->landing_pad_offset, 50u);

    // Call at 35 (return address 40): matches [30, 45)
    const ExceptionScopeEntry* s2 = table.find_scope(40);
    REQUIRE(s2 != nullptr);
    CHECK_EQ(s2->landing_pad_offset, 80u);

    // Unprotected offset
    const ExceptionScopeEntry* s_none = table.find_scope(25);
    CHECK(s_none == nullptr);
}

TEST_CASE("Unwind Tables - Win64 SEH Scope Table Emitter") {
    FunctionExceptionTable table("win64_fn", 0, 200);
    table.add_scope(0x10, 0x25, 0x80);
    table.add_scope(0x40, 0x60, 0xC0);

    Section xdata;
    emit_win64_seh_scope_table(xdata, table, "win64_fn");

    // DWORD count = 2
    // then 2 scopes of 3 DWORDs = 6 DWORDs. Total = 7 * 4 = 28 bytes.
    REQUIRE_EQ(xdata.data.size(), 28u);

    auto read_u32 = [&](size_t off) -> uint32_t {
        return static_cast<uint32_t>(xdata.data[off]) |
               (static_cast<uint32_t>(xdata.data[off + 1]) << 8) |
               (static_cast<uint32_t>(xdata.data[off + 2]) << 16) |
               (static_cast<uint32_t>(xdata.data[off + 3]) << 24);
    };

    CHECK_EQ(read_u32(0), 2u);        // ScopeCount
    CHECK_EQ(read_u32(4), 0x10u);     // Scope 0 begin
    CHECK_EQ(read_u32(8), 0x25u);     // Scope 0 end
    CHECK_EQ(read_u32(12), 0x80u);    // Scope 0 landing pad
    CHECK_EQ(read_u32(16), 0x40u);    // Scope 1 begin
    CHECK_EQ(read_u32(20), 0x60u);    // Scope 1 end
    CHECK_EQ(read_u32(24), 0xC0u);    // Scope 1 landing pad
}

TEST_CASE("Unwind Tables - COFF UNW_FLAG_EHANDLER & Personality Relocation") {
    ObjectFile obj;
    obj.target = Target::x64_windows();
    Section& text_sec = obj.get_or_create_section(".text", SectionKind::Text, SectionFlags::Read | SectionFlags::Execute);
    text_sec.emit32(0x90909090); // 4 dummy nops

    CompiledFunctionInfo cfi;
    cfi.name = "seh_fn";
    cfi.text_offset = 0;
    cfi.text_size = 4;
    cfi.frame_info.is_leaf = false;
    cfi.frame_info.total_frame_size = 32;
    cfi.exception_table.set_function_name("seh_fn");
    cfi.exception_table.add_scope(1, 3, 4);
    obj.functions.push_back(std::move(cfi));

    Section& pdata_sec = obj.get_or_create_section(".pdata", SectionKind::Data, SectionFlags::Read);
    Section& xdata_sec = obj.get_or_create_section(".xdata", SectionKind::Data, SectionFlags::Read);

    CoffUnwindBuilder::build_unwind_info(obj, pdata_sec, xdata_sec);

    // Check UNWIND_INFO header has UNW_FLAG_EHANDLER: 0x01 | 0x08 = 0x09
    REQUIRE(!xdata_sec.data.empty());
    uint8_t version_flags = xdata_sec.data[0];
    CHECK_EQ(version_flags & 0x08, 0x08); // UNW_FLAG_EHANDLER bit set

    // Check relocation to brass_seh_personality exists
    bool found_personality_reloc = false;
    for (const auto& r : xdata_sec.relocations) {
        if (r.symbol_name == "brass_seh_personality") {
            found_personality_reloc = true;
            break;
        }
    }
    CHECK(found_personality_reloc);
}

TEST_CASE("Unwind Tables - COFF ARM64 Packed Unwind & .xdata EHANDLER") {
    // 1. Packed unwind without exception scopes
    {
        ObjectFile obj;
        obj.target = Target::aarch64_windows();
        Section& text_sec = obj.get_or_create_section(".text", SectionKind::Text, SectionFlags::Read | SectionFlags::Execute);
        text_sec.emit32(0xD503201F); // nop

        CompiledFunctionInfo cfi;
        cfi.name = "leaf_fn";
        cfi.text_offset = 0;
        cfi.text_size = 4;
        cfi.frame_info.is_leaf = true;
        cfi.frame_info.total_frame_size = 0;
        obj.functions.push_back(std::move(cfi));

        obj.get_or_create_section(".pdata", SectionKind::Data, SectionFlags::Read);
        obj.get_or_create_section(".xdata", SectionKind::Data, SectionFlags::Read);

        Section* pdata_sec = obj.get_section(".pdata");
        Section* xdata_sec = obj.get_section(".xdata");
        REQUIRE(pdata_sec != nullptr);
        REQUIRE(xdata_sec != nullptr);

        CoffUnwindBuilder::build_unwind_info(obj, *pdata_sec, *xdata_sec);

        pdata_sec = obj.get_section(".pdata");
        xdata_sec = obj.get_section(".xdata");
        REQUIRE_EQ(pdata_sec->data.size(), 8u);
        uint32_t packed_word = 0;
        std::memcpy(&packed_word, pdata_sec->data.data() + 4, 4);
        CHECK_EQ(packed_word & 0x3, 0x1u); // Flag = 01 (packed unwind data)
        // FunctionLength 1 instruction; RegF, RegI, H, CR and FrameSize all
        // zero: no prologue.
        CHECK_EQ(packed_word, 0x1u | (1u << 2));
    }

    // 2. Full .xdata with exception scopes (X=1)
    {
        ObjectFile obj;
        obj.target = Target::aarch64_windows();
        Section& text_sec = obj.get_or_create_section(".text", SectionKind::Text, SectionFlags::Read | SectionFlags::Execute);
        text_sec.emit32(0xD503201F); // nop

        CompiledFunctionInfo cfi;
        cfi.name = "seh_fn";
        cfi.text_offset = 0;
        cfi.text_size = 4;
        cfi.frame_info.is_leaf = false;
        cfi.frame_info.total_frame_size = 32;
        cfi.exception_table.set_function_name("seh_fn");
        cfi.exception_table.add_scope(1, 3, 4);
        obj.functions.push_back(std::move(cfi));

        obj.get_or_create_section(".pdata", SectionKind::Data, SectionFlags::Read);
        obj.get_or_create_section(".xdata", SectionKind::Data, SectionFlags::Read);

        Section* pdata_sec = obj.get_section(".pdata");
        Section* xdata_sec = obj.get_section(".xdata");
        REQUIRE(pdata_sec != nullptr);
        REQUIRE(xdata_sec != nullptr);

        CoffUnwindBuilder::build_unwind_info(obj, *pdata_sec, *xdata_sec);

        pdata_sec = obj.get_section(".pdata");
        xdata_sec = obj.get_section(".xdata");
        REQUIRE_EQ(pdata_sec->data.size(), 8u);
        REQUIRE(!xdata_sec->data.empty());
        uint32_t xdata_hdr = 0;
        std::memcpy(&xdata_hdr, xdata_sec->data.data(), 4);
        CHECK((xdata_hdr & (1u << 20)) != 0); // X bit set

        bool found_personality_reloc = false;
        for (const auto& r : xdata_sec->relocations) {
            if (r.symbol_name == "brass_seh_personality") {
                found_personality_reloc = true;
                break;
            }
        }
        CHECK(found_personality_reloc);
    }
}

TEST_CASE("Unwind Tables - SysV DWARF LSDA Emitter") {
    FunctionExceptionTable table("sysv_fn", 0, 200);
    table.add_scope(0x10, 0x20, 0x70);
    table.add_scope(0x200, 0x208, 0x300);  // exercises multi-byte ULEB128 fields

    Section lsda_sec;
    emit_sysv_lsda(lsda_sec, table);

    REQUIRE(lsda_sec.data.size() >= 8u);
    CHECK_EQ(lsda_sec.data[0], 0xFF);  // LPStart: DW_EH_PE_omit
    CHECK_EQ(lsda_sec.data[1], 0xFF);  // TType: DW_EH_PE_omit
    CHECK_EQ(lsda_sec.data[2], 0x01);  // Call-site encoding: DW_EH_PE_uleb128

    auto read_uleb = [](const uint8_t*& p) -> uint64_t {
        uint64_t v = 0;
        unsigned shift = 0;
        uint8_t b = 0;
        do {
            b = *p++;
            v |= static_cast<uint64_t>(b & 0x7F) << shift;
            shift += 7;
        } while (b & 0x80);
        return v;
    };
    const uint8_t* p = lsda_sec.data.data() + 3;
    const uint64_t cs_len = read_uleb(p);
    const uint8_t* end = p + cs_len;
    REQUIRE(end <= lsda_sec.data.data() + lsda_sec.data.size());

    CHECK_EQ(read_uleb(p), 0x10u);
    CHECK_EQ(read_uleb(p), 0x10u);
    CHECK_EQ(read_uleb(p), 0x70u);
    CHECK_EQ(read_uleb(p), 1u);

    CHECK_EQ(read_uleb(p), 0x200u);
    CHECK_EQ(read_uleb(p), 0x08u);
    CHECK_EQ(read_uleb(p), 0x300u);
    CHECK_EQ(read_uleb(p), 1u);
    CHECK_EQ(p, end);
}

TEST_CASE("Unwind Tables - Coalescing same-LP invokes respects non-throwing call and LP barriers") {
    const char* src = R"(module @lsda_coalesce
func @callee(%x: i64) -> i64 {
b0:
  ret %x
}
func @host_coalesce(%x: i64) -> i64 {
b0:
  %a = invoke.i64 @callee(%x), b1, lp1
b1:
  %b = invoke.i64 @callee(%a), b2, lp1
b2:
  %c = call.i64 @callee(%b)
  %d = invoke.i64 @callee(%c), b3, lp1
b3:
  %e = invoke.i64 @callee(%d), b4, lp2
b4:
  ret %e
lp1:
  %e1 = landing_pad.i64
  ret %e1
lp2:
  %e2 = landing_pad.i64
  ret %e2
}
)";
    DiagnosticReporter diag;
    auto mod = parse_module(src, &diag);
    REQUIRE(mod != nullptr);
    REQUIRE(verify_module(*mod, &diag));
    for (const Target target : {Target::aarch64_macos(), Target::x64_linux()}) {
        ObjectFile obj = compile_module_to_object(*mod, target);
        bool found = false;
        for (const auto& fn : obj.functions) {
            if (fn.name == "host_coalesce") {
                found = true;
                // 4 invokes: first two share lp1 and coalesce into 1;
                // non-throwing call splits the third (lp1); fourth targets lp2.
                CHECK_EQ(fn.exception_table.scopes().size(), size_t{3});
                CHECK_EQ(fn.exception_table.scopes()[0].landing_pad_offset,
                         fn.exception_table.scopes()[1].landing_pad_offset);
                CHECK(fn.exception_table.scopes()[1].landing_pad_offset !=
                      fn.exception_table.scopes()[2].landing_pad_offset);
            }
        }
        CHECK(found);
    }
}
