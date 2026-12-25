#pragma once

#include <brass/mir/function.hpp>
#include <brass/mir/loop_analysis.hpp>

namespace brass {

// Makes the body of a counted loop one block: what branches only choose
// between values become selects, and every instruction runs each time round.
// For lanes, which take both ways anyhow; a scalar loop is as a rule better
// off with its branches. Innermost loops left only at their header, whose
// conditional blocks neither touch memory, nor call, nor trap. False, with
// nothing changed, for any other.
bool flatten_loop_body(Function& fn, LoopInfo& loop);

} // namespace brass
