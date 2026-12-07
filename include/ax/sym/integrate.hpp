#pragma once
/** @file integrate.hpp Symbolic integration: table + linearity + power rule,
    u-substitution, integration by parts, partial fractions, and Rothstein-Trager
    logarithmic rational integration ("Risch-lite"). */
#include <ax/sym/expr.hpp>
#include <ax/sym/oracle.hpp>

#include <optional>

namespace ax::sym {

/** Certify d(candidate)/dx == integrand symbolically via exact algebraic
    canonicalization (`equivalent_mod_const`). Never uses floating-point
    sample evaluation; returns `verdict::undecided` if the symbolic work
    budget expires or algebraic canonicalization cannot prove zero. */
verdict verify_antiderivative(const expr& integrand, const expr& candidate,
                              const expr& x);

/** Antiderivative of e with respect to x (no +C), or nullopt when no rule
    applies or exact symbolic verification cannot certify d(result)/dx == e.
    x must be a symbol (std::invalid_argument). */
std::optional<expr> integrate(const expr& e, const expr& x);

/** Exact univariate rational integration over Q(x): polynomial division,
    Horowitz-Ostrogradsky (Hermite) squarefree reduction, rational-root
    logarithmic residues, Rothstein-Trager resultant logarithmic integration
    over arbitrary-degree irreducible factors, quadratic atan / real-radical
    logs, and Descartes / Sophie-Germain quartic splitting. Certified strictly
    by exact symbolic differentiation (`verify_antiderivative`). */
std::optional<expr> integrate_rational(const expr& e, const expr& x);

/** Complete univariate rational integration over Q(x) via Lazard-Rioboo-Trager
    / D5 dynamic algebraic evaluation: extends `integrate_rational` by emitting
    exact symbolic `RootSum(S(t), t, t*log(G(x, t)))` terms whenever residues
    live in a non-rational algebraic extension Q[t]/(S(t)). Certified strictly
    by exact symbolic Newton-power-sum trace differentiation (`verify_antiderivative`). */
std::optional<expr> integrate_rational_complete(const expr& e, const expr& x);

/** Complete mixed elementary + algebraic `RootSum` integration over Q(x):
    combines `integrate` (linearity, u-substitution, integration by parts),
    `integrate_rational_complete` (Lazard-Rioboo-Trager `RootSum` algebraic
    residues), and arbitrary-degree polynomial x damped/undamped exponential
    and trigonometric Risch differential-system integration
    (`P(x) * exp(a*x + b) * {1, sin(w*x + phi), cos(w*x + phi)}`). Certified
    strictly via `verify_antiderivative`. */
std::optional<expr> integrate_complete(const expr& e, const expr& x);

}  // namespace ax::sym
