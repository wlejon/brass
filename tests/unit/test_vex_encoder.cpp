#include "test_framework.hpp"
#include <brass/target/x64/x64_encoder.hpp>
#include <vector>
#include <iomanip>
#include <sstream>

using namespace brass::x64;

static void check_vex_match(const CodeBuffer& buf, std::initializer_list<uint8_t> expected, const char* file, int line) {
    const auto& bytes = buf.bytes();
    std::vector<uint8_t> exp(expected);
    if (bytes.size() != exp.size()) {
        std::ostringstream oss;
        oss << "Size mismatch: got " << bytes.size() << " bytes, expected " << exp.size() << " bytes\nGot:      ";
        for (uint8_t b : bytes) oss << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(b) << " ";
        oss << "\nExpected: ";
        for (uint8_t b : exp) oss << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(b) << " ";
        ::brass::test::report_failure(file, line, "check_vex_match", oss.str(), true);
    }
    for (size_t i = 0; i < bytes.size(); ++i) {
        if (bytes[i] != exp[i]) {
            std::ostringstream oss;
            oss << "Byte mismatch at offset " << i << ": got 0x"
                << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(bytes[i])
                << ", expected 0x" << static_cast<int>(exp[i]) << "\nGot:      ";
            for (uint8_t b : bytes) oss << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(b) << " ";
            oss << "\nExpected: ";
            for (uint8_t b : exp) oss << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(b) << " ";
            ::brass::test::report_failure(file, line, "check_vex_match", oss.str(), true);
        }
    }
}

#define CHECK_VEX_BYTES(buf, ...) check_vex_match((buf), { __VA_ARGS__ }, __FILE__, __LINE__)

TEST_CASE("x64 VEX - 256-Bit Moves and Memory") {
    CodeBuffer buf;
    X64Encoder enc(buf);

    // vmovaps XMM0, XMM1 (256-bit) -> C5 FC 28 C1
    enc.vmovaps(XMM::XMM0, XMM::XMM1);
    CHECK_VEX_BYTES(buf, 0xC5, 0xFC, 0x28, 0xC1);

    buf.clear();
    // vmovups XMM0, [RAX] (256-bit load) -> C5 FC 10 00
    enc.vmovups(XMM::XMM0, MemAddress::base_only(GPR::RAX));
    CHECK_VEX_BYTES(buf, 0xC5, 0xFC, 0x10, 0x00);

    buf.clear();
    // vmovups [RAX], XMM1 (256-bit store) -> C5 FC 11 08
    enc.vmovups(MemAddress::base_only(GPR::RAX), XMM::XMM1);
    CHECK_VEX_BYTES(buf, 0xC5, 0xFC, 0x11, 0x08);
}

TEST_CASE("x64 VEX - 256-Bit Floating Point Arithmetic") {
    CodeBuffer buf;
    X64Encoder enc(buf);

    // vaddps XMM0, XMM1, XMM2 -> C5 F4 58 C2
    enc.vaddps(XMM::XMM0, XMM::XMM1, XMM::XMM2);
    CHECK_VEX_BYTES(buf, 0xC5, 0xF4, 0x58, 0xC2);

    buf.clear();
    // vaddpd XMM0, XMM1, XMM2 -> C5 F5 58 C2
    enc.vaddpd(XMM::XMM0, XMM::XMM1, XMM::XMM2);
    CHECK_VEX_BYTES(buf, 0xC5, 0xF5, 0x58, 0xC2);

    buf.clear();
    // vsubps XMM3, XMM4, XMM5 -> C5 DC 5C DD
    enc.vsubps(XMM::XMM3, XMM::XMM4, XMM::XMM5);
    CHECK_VEX_BYTES(buf, 0xC5, 0xDC, 0x5C, 0xDD);

    buf.clear();
    // vsubpd XMM0, XMM1, XMM2 -> C5 F5 5C C2
    enc.vsubpd(XMM::XMM0, XMM::XMM1, XMM::XMM2);
    CHECK_VEX_BYTES(buf, 0xC5, 0xF5, 0x5C, 0xC2);

    buf.clear();
    // vmulps XMM0, XMM1, XMM2 -> C5 F4 59 C2
    enc.vmulps(XMM::XMM0, XMM::XMM1, XMM::XMM2);
    CHECK_VEX_BYTES(buf, 0xC5, 0xF4, 0x59, 0xC2);

    buf.clear();
    // vmulpd XMM0, XMM1, XMM2 -> C5 F5 59 C2
    enc.vmulpd(XMM::XMM0, XMM::XMM1, XMM::XMM2);
    CHECK_VEX_BYTES(buf, 0xC5, 0xF5, 0x59, 0xC2);

    buf.clear();
    // vdivps XMM0, XMM1, XMM2 -> C5 F4 5E C2
    enc.vdivps(XMM::XMM0, XMM::XMM1, XMM::XMM2);
    CHECK_VEX_BYTES(buf, 0xC5, 0xF4, 0x5E, 0xC2);

    buf.clear();
    // vdivpd XMM0, XMM1, XMM2 -> C5 F5 5E C2
    enc.vdivpd(XMM::XMM0, XMM::XMM1, XMM::XMM2);
    CHECK_VEX_BYTES(buf, 0xC5, 0xF5, 0x5E, 0xC2);
}

TEST_CASE("x64 VEX - 256-Bit Integer Arithmetic") {
    CodeBuffer buf;
    X64Encoder enc(buf);

    // vpaddd XMM0, XMM1, XMM2 -> C5 F5 FE C2
    enc.vpaddd(XMM::XMM0, XMM::XMM1, XMM::XMM2);
    CHECK_VEX_BYTES(buf, 0xC5, 0xF5, 0xFE, 0xC2);

    buf.clear();
    // vpaddq XMM0, XMM1, XMM2 -> C5 F5 D4 C2
    enc.vpaddq(XMM::XMM0, XMM::XMM1, XMM::XMM2);
    CHECK_VEX_BYTES(buf, 0xC5, 0xF5, 0xD4, 0xC2);

    buf.clear();
    // vpsubd XMM0, XMM1, XMM2 -> C5 F5 FA C2
    enc.vpsubd(XMM::XMM0, XMM::XMM1, XMM::XMM2);
    CHECK_VEX_BYTES(buf, 0xC5, 0xF5, 0xFA, 0xC2);

    buf.clear();
    // vpsubq XMM0, XMM1, XMM2 -> C5 F5 FB C2
    enc.vpsubq(XMM::XMM0, XMM::XMM1, XMM::XMM2);
    CHECK_VEX_BYTES(buf, 0xC5, 0xF5, 0xFB, 0xC2);

    buf.clear();
    // vpmulld XMM0, XMM1, XMM2 (0x0F38 Map) -> C4 E2 75 40 C2
    enc.vpmulld(XMM::XMM0, XMM::XMM1, XMM::XMM2);
    CHECK_VEX_BYTES(buf, 0xC4, 0xE2, 0x75, 0x40, 0xC2);
}

TEST_CASE("x64 VEX - 256-Bit Bitwise and Broadcast") {
    CodeBuffer buf;
    X64Encoder enc(buf);

    // vandps XMM0, XMM1, XMM2 -> C5 F4 54 C2
    enc.vandps(XMM::XMM0, XMM::XMM1, XMM::XMM2);
    CHECK_VEX_BYTES(buf, 0xC5, 0xF4, 0x54, 0xC2);

    buf.clear();
    // vorps XMM0, XMM1, XMM2 -> C5 F4 56 C2
    enc.vorps(XMM::XMM0, XMM::XMM1, XMM::XMM2);
    CHECK_VEX_BYTES(buf, 0xC5, 0xF4, 0x56, 0xC2);

    buf.clear();
    // vxorps XMM0, XMM1, XMM2 -> C5 F4 57 C2
    enc.vxorps(XMM::XMM0, XMM::XMM1, XMM::XMM2);
    CHECK_VEX_BYTES(buf, 0xC5, 0xF4, 0x57, 0xC2);

    buf.clear();
    // vpand XMM0, XMM1, XMM2 -> C5 F5 DB C2
    enc.vpand(XMM::XMM0, XMM::XMM1, XMM::XMM2);
    CHECK_VEX_BYTES(buf, 0xC5, 0xF5, 0xDB, 0xC2);

    buf.clear();
    // vpor XMM0, XMM1, XMM2 -> C5 F5 EB C2
    enc.vpor(XMM::XMM0, XMM::XMM1, XMM::XMM2);
    CHECK_VEX_BYTES(buf, 0xC5, 0xF5, 0xEB, 0xC2);

    buf.clear();
    // vpxor XMM0, XMM1, XMM2 -> C5 F5 EF C2
    enc.vpxor(XMM::XMM0, XMM::XMM1, XMM::XMM2);
    CHECK_VEX_BYTES(buf, 0xC5, 0xF5, 0xEF, 0xC2);

    buf.clear();
    // vbroadcastss XMM0, XMM1 -> C4 E2 7D 18 C1
    enc.vbroadcastss(XMM::XMM0, XMM::XMM1);
    CHECK_VEX_BYTES(buf, 0xC4, 0xE2, 0x7D, 0x18, 0xC1);

    buf.clear();
    // vbroadcastsd XMM0, XMM1 -> C4 E2 7D 19 C1
    enc.vbroadcastsd(XMM::XMM0, XMM::XMM1);
    CHECK_VEX_BYTES(buf, 0xC4, 0xE2, 0x7D, 0x19, 0xC1);

    buf.clear();
    // vpbroadcastd XMM0, XMM1 -> C4 E2 7D 58 C1
    enc.vpbroadcastd(XMM::XMM0, XMM::XMM1);
    CHECK_VEX_BYTES(buf, 0xC4, 0xE2, 0x7D, 0x58, 0xC1);

    buf.clear();
    // vpbroadcastq XMM0, XMM1 -> C4 E2 7D 59 C1
    enc.vpbroadcastq(XMM::XMM0, XMM::XMM1);
    CHECK_VEX_BYTES(buf, 0xC4, 0xE2, 0x7D, 0x59, 0xC1);
}

TEST_CASE("x64 VEX - FMA3 Instructions") {
    CodeBuffer buf;
    X64Encoder enc(buf);

    // Vector 256-bit FMA
    // vfmadd213ps XMM0, XMM1, XMM2 -> C4 E2 75 A8 C2
    enc.vfmadd213ps(XMM::XMM0, XMM::XMM1, XMM::XMM2, true);
    CHECK_VEX_BYTES(buf, 0xC4, 0xE2, 0x75, 0xA8, 0xC2);

    buf.clear();
    // vfmadd213pd XMM0, XMM1, XMM2 -> C4 E2 F5 A8 C2
    enc.vfmadd213pd(XMM::XMM0, XMM::XMM1, XMM::XMM2, true);
    CHECK_VEX_BYTES(buf, 0xC4, 0xE2, 0xF5, 0xA8, 0xC2);

    buf.clear();
    // vfmadd231ps XMM0, XMM1, XMM2 -> C4 E2 75 B8 C2
    enc.vfmadd231ps(XMM::XMM0, XMM::XMM1, XMM::XMM2, true);
    CHECK_VEX_BYTES(buf, 0xC4, 0xE2, 0x75, 0xB8, 0xC2);

    buf.clear();
    // vfmadd231pd XMM0, XMM1, XMM2 -> C4 E2 F5 B8 C2
    enc.vfmadd231pd(XMM::XMM0, XMM::XMM1, XMM::XMM2, true);
    CHECK_VEX_BYTES(buf, 0xC4, 0xE2, 0xF5, 0xB8, 0xC2);

    // Scalar FMA
    buf.clear();
    // vfmadd213ss XMM0, XMM1, XMM2 (L=0) -> C4 E2 71 A9 C2
    enc.vfmadd213ss(XMM::XMM0, XMM::XMM1, XMM::XMM2);
    CHECK_VEX_BYTES(buf, 0xC4, 0xE2, 0x71, 0xA9, 0xC2);

    buf.clear();
    // vfmadd213sd XMM0, XMM1, XMM2 (L=0, W=1) -> C4 E2 F1 A9 C2
    enc.vfmadd213sd(XMM::XMM0, XMM::XMM1, XMM::XMM2);
    CHECK_VEX_BYTES(buf, 0xC4, 0xE2, 0xF1, 0xA9, 0xC2);

    buf.clear();
    // vfmadd231ss XMM0, XMM1, XMM2 -> C4 E2 71 B9 C2
    enc.vfmadd231ss(XMM::XMM0, XMM::XMM1, XMM::XMM2);
    CHECK_VEX_BYTES(buf, 0xC4, 0xE2, 0x71, 0xB9, 0xC2);

    buf.clear();
    // vfmadd231sd XMM0, XMM1, XMM2 -> C4 E2 F1 B9 C2
    enc.vfmadd231sd(XMM::XMM0, XMM::XMM1, XMM::XMM2);
    CHECK_VEX_BYTES(buf, 0xC4, 0xE2, 0xF1, 0xB9, 0xC2);
}

TEST_CASE("x64 VEX - Extended Registers (XMM8-15)") {
    CodeBuffer buf;
    X64Encoder enc(buf);

    // Destination is XMM8 (R bit set, can use 2-byte VEX)
    // vaddps XMM8, XMM0, XMM1 -> C5 7C 58 C1
    enc.vaddps(XMM::XMM8, XMM::XMM0, XMM::XMM1);
    CHECK_VEX_BYTES(buf, 0xC5, 0x7C, 0x58, 0xC1);

    buf.clear();
    // Source 2 is XMM8 (B bit set, requires 3-byte VEX)
    // vaddps XMM0, XMM1, XMM8 -> C4 C1 74 58 C0
    enc.vaddps(XMM::XMM0, XMM::XMM1, XMM::XMM8);
    CHECK_VEX_BYTES(buf, 0xC4, 0xC1, 0x74, 0x58, 0xC0);
}

// The scalar three-operand forms the x64 isel emits under AVX
// (LirFunction::x64_avx): VEX.128 (L = 0), F2 (sd) / F3 (ss), checked
// against GNU as.
TEST_CASE("x64 VEX - Scalar three-operand arithmetic") {
    CodeBuffer buf;
    X64Encoder enc(buf);

    // vaddsd xmm0, xmm1, xmm2 -> C5 F3 58 C2
    enc.vaddsd(XMM::XMM0, XMM::XMM1, XMM::XMM2);
    CHECK_VEX_BYTES(buf, 0xC5, 0xF3, 0x58, 0xC2);

    buf.clear();
    // vmulsd xmm11, xmm4, xmm9 (R and B: 3-byte VEX) -> C4 41 5B 59 D9
    enc.vmulsd(XMM::XMM11, XMM::XMM4, XMM::XMM9);
    CHECK_VEX_BYTES(buf, 0xC4, 0x41, 0x5B, 0x59, 0xD9);

    buf.clear();
    // vmulsd xmm2, xmm8, [rbp - 0x200] (vvvv = xmm8) -> C5 BB 59 95 00 FE FF FF
    enc.vmulsd(XMM::XMM2, XMM::XMM8, MemAddress::base_disp(GPR::RBP, -0x200));
    CHECK_VEX_BYTES(buf, 0xC5, 0xBB, 0x59, 0x95, 0x00, 0xFE, 0xFF, 0xFF);

    buf.clear();
    // vsubsd xmm13, xmm14, xmm15 -> C4 41 0B 5C EF
    enc.vsubsd(XMM::XMM13, XMM::XMM14, XMM::XMM15);
    CHECK_VEX_BYTES(buf, 0xC4, 0x41, 0x0B, 0x5C, 0xEF);

    buf.clear();
    // vdivsd xmm0, xmm1, xmm2 -> C5 F3 5E C2
    enc.vdivsd(XMM::XMM0, XMM::XMM1, XMM::XMM2);
    CHECK_VEX_BYTES(buf, 0xC5, 0xF3, 0x5E, 0xC2);

    buf.clear();
    // vsubss xmm1, xmm2, xmm3 -> C5 EA 5C CB
    enc.vsubss(XMM::XMM1, XMM::XMM2, XMM::XMM3);
    CHECK_VEX_BYTES(buf, 0xC5, 0xEA, 0x5C, 0xCB);

    buf.clear();
    // vaddss xmm7, xmm0, [rax + r12*8 + 8] (X: 3-byte VEX) -> C4 A1 7A 58 7C E0 08
    enc.vaddss(XMM::XMM7, XMM::XMM0, MemAddress::base_index(GPR::RAX, GPR::R12, Scale::Eight, 8));
    CHECK_VEX_BYTES(buf, 0xC4, 0xA1, 0x7A, 0x58, 0x7C, 0xE0, 0x08);

    buf.clear();
    // vmulss xmm0, xmm0, xmm0 -> C5 FA 59 C0
    enc.vmulss(XMM::XMM0, XMM::XMM0, XMM::XMM0);
    CHECK_VEX_BYTES(buf, 0xC5, 0xFA, 0x59, 0xC0);

    buf.clear();
    // vdivss xmm12, xmm6, xmm5 -> C5 4A 5E E5
    enc.vdivss(XMM::XMM12, XMM::XMM6, XMM::XMM5);
    CHECK_VEX_BYTES(buf, 0xC5, 0x4A, 0x5E, 0xE5);
}

TEST_CASE("x64 VEX - Scalar 128-bit moves, sqrt, cmp, cvt, round") {
    CodeBuffer buf;
    X64Encoder enc(buf);

    // vmovaps xmm0, xmm1 (128-bit) -> C5 F8 28 C1
    enc.vmovaps128(XMM::XMM0, XMM::XMM1);
    CHECK_VEX_BYTES(buf, 0xC5, 0xF8, 0x28, 0xC1);
    CHECK(!enc.wrote_256());

    buf.clear();
    // vmovsd xmm0, [rax] -> C5 FB 10 00
    enc.vmovsd(XMM::XMM0, MemAddress::base_disp(GPR::RAX, 0));
    CHECK_VEX_BYTES(buf, 0xC5, 0xFB, 0x10, 0x00);

    buf.clear();
    // vmovsd [rax], xmm1 -> C5 FB 11 08
    enc.vmovsd(MemAddress::base_disp(GPR::RAX, 0), XMM::XMM1);
    CHECK_VEX_BYTES(buf, 0xC5, 0xFB, 0x11, 0x08);

    buf.clear();
    // vmovq xmm0, rax -> C4 E1 F9 6E C0
    enc.vmovq(XMM::XMM0, GPR::RAX);
    CHECK_VEX_BYTES(buf, 0xC4, 0xE1, 0xF9, 0x6E, 0xC0);

    buf.clear();
    // vmovq rax, xmm0 -> C4 E1 F9 7E C0
    enc.vmovq(GPR::RAX, XMM::XMM0);
    CHECK_VEX_BYTES(buf, 0xC4, 0xE1, 0xF9, 0x7E, 0xC0);

    buf.clear();
    // vsqrtsd xmm0, xmm1, xmm1 -> C5 F3 51 C1
    enc.vsqrtsd(XMM::XMM0, XMM::XMM1, XMM::XMM1);
    CHECK_VEX_BYTES(buf, 0xC5, 0xF3, 0x51, 0xC1);

    buf.clear();
    // vucomisd xmm0, xmm1 -> C5 F9 2E C1
    enc.vucomisd(XMM::XMM0, XMM::XMM1);
    CHECK_VEX_BYTES(buf, 0xC5, 0xF9, 0x2E, 0xC1);

    buf.clear();
    // vcvtsi2sd xmm0, xmm0, rax -> C4 E1 FB 2A C0
    enc.vcvtsi2sd(XMM::XMM0, XMM::XMM0, GPR::RAX);
    CHECK_VEX_BYTES(buf, 0xC4, 0xE1, 0xFB, 0x2A, 0xC0);

    buf.clear();
    // vcvtsi2sd xmm0, xmm0, eax -> C5 FB 2A C0
    enc.vcvtsi2sd32(XMM::XMM0, XMM::XMM0, GPR::RAX);
    CHECK_VEX_BYTES(buf, 0xC5, 0xFB, 0x2A, 0xC0);

    buf.clear();
    // vcvttsd2si rax, xmm0 -> C4 E1 FB 2C C0
    enc.vcvttsd2si(GPR::RAX, XMM::XMM0);
    CHECK_VEX_BYTES(buf, 0xC4, 0xE1, 0xFB, 0x2C, 0xC0);

    buf.clear();
    // vroundsd xmm0, xmm1, xmm1, 1 -> C4 E3 71 0B C1 01
    enc.vroundsd(XMM::XMM0, XMM::XMM1, XMM::XMM1, 1);
    CHECK_VEX_BYTES(buf, 0xC4, 0xE3, 0x71, 0x0B, 0xC1, 0x01);

    CHECK(!enc.wrote_256());
}

// The two-address vector instructions are legacy SSE, or VEX.128 with the
// destination as first source once set_vex(true) (bytes checked against clang's
// assembler).
TEST_CASE("x64 VEX - two-address vector instructions in both encodings") {
    CodeBuffer buf;
    X64Encoder enc(buf);
    const MemAddress mem = MemAddress::base_index(GPR::RAX, GPR::R12, Scale::Eight, 8);
#define CHECK_NEXT(call, ...) do { buf.clear(); enc.call; CHECK_VEX_BYTES(buf, __VA_ARGS__); } while (0)

    CHECK_NEXT(movd(XMM::XMM9, GPR::RAX), 0x66, 0x44, 0x0F, 0x6E, 0xC8);
    CHECK_NEXT(movq(GPR::RAX, XMM::XMM12), 0x66, 0x4C, 0x0F, 0x7E, 0xE0);
    CHECK_NEXT(movq(XMM::XMM3, XMM::XMM11), 0xF3, 0x41, 0x0F, 0x7E, 0xDB);
    CHECK_NEXT(paddd(XMM::XMM9, mem), 0x66, 0x46, 0x0F, 0xFE, 0x4C, 0xE0, 0x08);
    CHECK_NEXT(pmulld(XMM::XMM3, XMM::XMM4), 0x66, 0x0F, 0x38, 0x40, 0xDC);
    CHECK_NEXT(pslld(XMM::XMM9, 23), 0x66, 0x41, 0x0F, 0x72, 0xF1, 0x17);
    CHECK_NEXT(pinsrq(XMM::XMM1, GPR::R9, 1), 0x66, 0x49, 0x0F, 0x3A, 0x22, 0xC9, 0x01);
    CHECK_NEXT(pextrd(GPR::R8, XMM::XMM1, 2), 0x66, 0x41, 0x0F, 0x3A, 0x16, 0xC8, 0x02);
    CHECK_NEXT(insertps(XMM::XMM9, XMM::XMM1, 0x10), 0x66, 0x44, 0x0F, 0x3A, 0x21, 0xC9, 0x10);

    enc.set_vex(true);
    CHECK_NEXT(movd(XMM::XMM9, GPR::RAX), 0xC5, 0x79, 0x6E, 0xC8);
    CHECK_NEXT(movd(GPR::R10, XMM::XMM1), 0xC4, 0xC1, 0x79, 0x7E, 0xCA);
    CHECK_NEXT(movq(XMM::XMM2, GPR::R11), 0xC4, 0xC1, 0xF9, 0x6E, 0xD3);
    CHECK_NEXT(movq(GPR::RAX, XMM::XMM12), 0xC4, 0x61, 0xF9, 0x7E, 0xE0);
    CHECK_NEXT(movq(XMM::XMM1, MemAddress::base_disp(GPR::RAX, 8)), 0xC5, 0xFA, 0x7E, 0x48, 0x08);
    CHECK_NEXT(paddd(XMM::XMM9, mem), 0xC4, 0x21, 0x31, 0xFE, 0x4C, 0xE0, 0x08);
    CHECK_NEXT(pmulld(XMM::XMM3, XMM::XMM4), 0xC4, 0xE2, 0x61, 0x40, 0xDC);
    CHECK_NEXT(xorps(XMM::XMM8, XMM::XMM8), 0xC4, 0x41, 0x38, 0x57, 0xC0);
    CHECK_NEXT(sqrtps(XMM::XMM2, XMM::XMM9), 0xC4, 0xC1, 0x78, 0x51, 0xD1);
    CHECK_NEXT(pslld(XMM::XMM9, 23), 0xC4, 0xC1, 0x31, 0x72, 0xF1, 0x17);
    CHECK_NEXT(psrad(XMM::XMM3, 31), 0xC5, 0xE1, 0x72, 0xE3, 0x1F);
    CHECK_NEXT(shufps(XMM::XMM1, XMM::XMM2, 0x44), 0xC5, 0xF0, 0xC6, 0xCA, 0x44);
    CHECK_NEXT(pshufd(XMM::XMM12, XMM::XMM3, 0x55), 0xC5, 0x79, 0x70, 0xE3, 0x55);
    CHECK_NEXT(pshuflw(XMM::XMM1, XMM::XMM2, 0), 0xC5, 0xFB, 0x70, 0xCA, 0x00);
    CHECK_NEXT(movddup(XMM::XMM1, XMM::XMM9), 0xC4, 0xC1, 0x7B, 0x12, 0xC9);
    CHECK_NEXT(pinsrd(XMM::XMM10, GPR::RDX, 3), 0xC4, 0x63, 0x29, 0x22, 0xD2, 0x03);
    CHECK_NEXT(pinsrq(XMM::XMM1, GPR::R9, 1), 0xC4, 0xC3, 0xF1, 0x22, 0xC9, 0x01);
    CHECK_NEXT(pinsrw(XMM::XMM1, GPR::RAX, 5), 0xC5, 0xF1, 0xC4, 0xC8, 0x05);
    CHECK_NEXT(pextrd(GPR::R8, XMM::XMM1, 2), 0xC4, 0xC3, 0x79, 0x16, 0xC8, 0x02);
    CHECK_NEXT(pextrq(GPR::RAX, XMM::XMM9, 1), 0xC4, 0x63, 0xF9, 0x16, 0xC8, 0x01);
    CHECK_NEXT(pextrw(GPR::RCX, XMM::XMM9, 3), 0xC4, 0xC1, 0x79, 0xC5, 0xC9, 0x03);
    CHECK_NEXT(insertps(XMM::XMM9, XMM::XMM1, 0x10), 0xC4, 0x63, 0x31, 0x21, 0xC9, 0x10);
    CHECK_NEXT(extractps(GPR::RAX, XMM::XMM9, 2), 0xC4, 0x63, 0x79, 0x17, 0xC8, 0x02);
#undef CHECK_NEXT
    CHECK(!enc.wrote_256());
}
