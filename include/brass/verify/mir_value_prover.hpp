#pragma once
// Value proofs over one MIR function: for every input inside a stated domain,
// which instructions can produce a NaN or an infinity from finite operands,
// divide by zero, or convert an out-of-range float to an integer, and the
// ranges of the values it stores and returns.
//
// The function runs symbolically (mir_sym_exec, loops unrolled to a bound);
// each hazard site is then a query to the float interval solver (ICP): a
// refutation is a proof, a solution is checked by evaluating the function's
// terms concretely, with the modelled math calls (sin, acos, ...) re-run on
// the counterexample's own arguments, before it is reported.
//
// A site is checked as an origin: its operands are assumed finite, so a NaN
// is reported where it is made, not everywhere it flows. With every site
// proven and no loop truncated, every value the function computes is finite.

#include <brass/debug/source_loc.hpp>

#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace brass {
class Function;
class Instruction;
}

namespace brass::verify {

// The values one input may take: a float is finite and inside [lo, hi], an
// integer is a signed value inside [lo, hi].
struct MirInputDomain {
    double lo = -1e6;
    double hi = 1e6;
};

struct MirParamDomain {
    // One per lane (one for a scalar parameter); empty takes the defaults.
    std::vector<MirInputDomain> lanes;
    // A pointer parameter: the floats read through it.
    std::optional<MirInputDomain> loads;
};

struct MirInputRef;

struct MirValueProverOptions {
    std::unordered_map<uint32_t, MirParamDomain> params;   // by MIR parameter index
    // Called for each value read through a descriptor (a buffer or a
    // texture), with its set, binding and constant byte offset when known:
    // may rename it (its label) and narrow its domain.
    std::function<void(MirInputRef&, MirInputDomain&)> describe_input;
    MirInputDomain default_float{-1e6, 1e6};
    MirInputDomain default_int{-2147483648.0, 2147483647.0};
    // A 64-bit integer parameter (a buffer's element count beside its pointer).
    MirInputDomain default_i64{0.0, 1073741824.0};
    // Floats read from memory, descriptor buffers and textures.
    MirInputDomain loaded_float{-1e6, 1e6};
    // A fragment's screen derivative (dpdx / dpdy; fwidth is |dpdx| + |dpdy|).
    MirInputDomain derivative{-1e6, 1e6};
    // The workgroup size a compute stage runs with, by axis (0: not known, so
    // the coordinates take the executor's bounds): ntid is that size and tid
    // inside [0, size).
    uint32_t workgroup_size[3] = {0, 0, 0};
    uint32_t loop_unroll_bound = 4;
    uint32_t max_boxes = 256;          // interval boxes per query
    uint64_t query_timeout_ms = 200;
    uint64_t total_timeout_ms = 10000; // the function's queries; past it, what is left is unknown (0: none)
    uint32_t max_visits_per_site = 8;  // unrolled visits of one instruction checked
    bool ranges = true;                // compute the ranges of stored / returned floats
};

enum class MirHazardKind : uint8_t {
    InvalidOperation,   // a NaN from non-NaN operands: 0/0, inf - inf, 0 * inf, sqrt(-1), acos(2)
    DivisionByZero,     // a float division whose divisor can be zero
    Overflow,           // an infinity from finite operands
    IntDivisionByZero,  // an integer division or remainder by zero, or INT_MIN / -1
    FloatToIntRange,    // a float converted to an integer it does not fit (undefined on GPUs)
};
const char* mir_hazard_kind_name(MirHazardKind k) noexcept;

enum class MirProofStatus : uint8_t {
    Proven,          // no input in the domain reaches it
    Counterexample,  // an input reaches it (checked concretely)
    Unknown,         // neither within the budget
};
const char* mir_proof_status_name(MirProofStatus s) noexcept;

// Where an input of the proof comes from.
struct MirInputRef {
    enum class Kind : uint8_t { Param, Load, Call } kind = Kind::Param;
    uint32_t param = 0;                 // Param: MIR parameter; Load: the pointer parameter, if known
    uint32_t lane = 0;                  // Param: vector lane; Load/Call: result lane
    const Instruction* inst = nullptr;  // Load / Call: the instruction
    std::string label;                  // "%3", "%7[2]", "load %12", "spirv_buffer_load %19"
    bool is_float = false;
    // A descriptor read: its set and binding, and the byte offset of this
    // lane when it is a constant (-1 otherwise).
    int32_t set = -1;
    int32_t binding = -1;
    int64_t offset = -1;
    bool length = false;   // the buffer's element count, not a value in it
};

struct MirInputValue {
    MirInputRef ref;
    double value = 0.0;
};

struct MirHazard {
    MirHazardKind kind = MirHazardKind::InvalidOperation;
    MirProofStatus status = MirProofStatus::Unknown;
    const Instruction* inst = nullptr;
    DebugLoc loc;
    std::string op;                         // the opcode, or the called function
    uint32_t lane = 0;                      // the lane of a vector instruction
    std::vector<MirInputValue> counterexample;
    std::vector<double> operands;           // at the counterexample
    double result = 0.0;                    // at the counterexample
    std::string detail;
};

// A float the function stores or returns.
struct MirValueRange {
    const Instruction* inst = nullptr;      // the store or ret
    DebugLoc loc;
    int32_t param = -1;                     // the pointer parameter stored through; -1: the return value
    int64_t offset = 0;                     // constant byte offset from it
    bool offset_known = false;              // false: a variable index is added too
    uint32_t lane = 0;
    double lo = -std::numeric_limits<double>::infinity();
    double hi = std::numeric_limits<double>::infinity();
    bool may_be_nan = true;
};

struct MirValueProofResult {
    bool supported = true;
    std::string diagnostic;
    bool loops_truncated = false;           // a loop ran past loop_unroll_bound: later iterations unchecked
    std::vector<MirHazard> sites;           // every site checked, any status
    std::vector<MirValueRange> outputs;
    std::vector<std::string> unmodelled_calls;  // calls given an unconstrained result
    size_t proven = 0;
    size_t counterexamples = 0;
    size_t unknown = 0;
};

MirValueProofResult prove_mir_values(const Function& fn, const MirValueProverOptions& opts = {});

} // namespace brass::verify
