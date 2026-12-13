#pragma once

#include <brass/mir/function.hpp>

namespace brass {

// Reorders a tree of signed integer minimums (or maximums) in a loop so the
// one operand that depends on a value carried round the loop is taken last:
// `min(min(left + 1, up + 1), diag)` becomes `min(left + 1, min(up + 1,
// diag))`. The other operands' minimum no longer waits for the carried
// value, so the loop-carried chain is one compare and select, not one per
// operand. Returns whether any tree was rewritten.
bool reassociate_loop_minmax(Function& fn);

} // namespace brass
