#pragma once

#include <brass/mir/function.hpp>

namespace brass {

// Carries an element a counted loop stores on one iteration to the load of
// the same element on the next (a dynamic-programming row, `cur[j] = ...`
// then `cur[j - 1]`), through a parameter of the loop header instead of
// through memory. Returns whether any load was rewritten.
bool carry_stored_elements(Function& fn);
bool promote_invariant_elements(Function& fn);

} // namespace brass
