#pragma once
/** @file integrate.hpp Symbolic integration: table + linearity + power rule,
    u-substitution, integration by parts, partial fractions ("Risch-lite"). */
#include <ax/sym/expr.hpp>

#include <optional>

namespace ax::sym {

/** Antiderivative of e with respect to x (no +C), or nullopt when no rule
    applies — never a wrong answer: any returned value satisfies
    d(result)/dx == e (the test oracle). x must be a symbol
    (std::invalid_argument). */
std::optional<expr> integrate(const expr& e, const expr& x);

/** Exact univariate rational integration over Q(x): polynomial division,
    Horowitz-Ostrogradsky (Hermite) squarefree reduction, rational-root
    logarithmic residues, quadratic atan / real-radical logs, and Descartes
    cubic-resolvent quartic factorization. Returns nullopt if e is not a
    rational function of x or requires algebraic extensions beyond degree-2
    radicals / reducible quartics. */
std::optional<expr> integrate_rational(const expr& e, const expr& x);

}  // namespace ax::sym
