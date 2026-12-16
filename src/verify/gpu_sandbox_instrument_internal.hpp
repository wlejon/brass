#pragma once

#include <brass/core/diagnostics.hpp>
#include <brass/mir/cross_module.hpp>
#include <brass/mir/instruction.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/mir/verifier.hpp>

#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace brass::verify::gpu_sandbox_detail {

inline std::string join_messages(const std::vector<std::string>& msgs) {
    std::ostringstream oss;
    for (size_t i = 0; i < msgs.size(); ++i) {
        if (i > 0) oss << "; ";
        oss << msgs[i];
    }
    return oss.str();
}

// Verifies `fn` after a pass rewrote it; when it is invalid, records `what`
// followed by the verifier's first error.
inline bool verify_rewritten(const Function& fn, const char* what, std::vector<std::string>& violations) {
    DiagnosticReporter diag;
    if (verify_function(fn, &diag)) return true;
    std::string msg = what;
    for (const auto& d : diag.diagnostics()) {
        if (d.severity == DiagnosticSeverity::Error || d.severity == DiagnosticSeverity::Fatal) {
            msg += ": " + d.message;
            break;
        }
    }
    violations.push_back(std::move(msg));
    return false;
}

inline std::string with_loc(const DebugContext* dbg, DebugLoc loc, std::string msg) {
    if (!dbg) return msg;
    const std::string f = format_debug_loc(*dbg, loc);
    if (f.empty()) return msg;
    return f + ": " + msg;
}

inline bool get_const_i64(const Value* v, int64_t& out) noexcept {
    if (!v || !v->is_instruction()) return false;
    const Instruction* inst = v->defining_instruction();
    if (!inst) return false;
    if (inst->opcode() == Opcode::iconst_i32) {
        out = inst->imm_i32();
        return true;
    }
    if (inst->opcode() == Opcode::iconst_i64) {
        out = inst->imm_i64();
        return true;
    }
    return false;
}

} // namespace brass::verify::gpu_sandbox_detail
