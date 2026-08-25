#pragma once
/** Internal helpers shared between successors.cpp and action.cpp —
    NOT public API. */
#include <ax/sym/expr.hpp>

namespace ax::search::detail {

using sym::expr;

/** Replace every occurrence of target (a subtree) with repl, rebuilding
    through the canonicalizing factories (value-level semantics). */
expr replace_node(const expr& e, const expr& target, const expr& repl);

}  // namespace ax::search::detail
