#pragma once
/** @file print_lean.hpp Lean 4 certificate emitter for EQUIVALENT verdicts.

    Emits, for the tactic-closable subset, a kernel-checkable statement of
    the GENERALIZED identity: every distinct fn-subterm of the parsed
    lhs/rhs maps to a fresh universally-quantified real (the atom table);
    the statement is rational in x and the atoms. Eligibility rule (relay
    2026-08-03-1): no fractional exponents at ring level — sqrt and
    non-integer/symbolic pow exponents outside fn-atoms are fenced out;
    anything frozen inside an opaque fn argument is eligible unless it
    divides by a literal zero. Atom identity is structural identity of the
    RAW PARSED subterm — canonical() (and its intra-argument sqrt->pow(1/2)
    merging) is never consulted, so a verdict that leaned on an unsound
    merge yields a loudly-failing certificate, not a quietly-matching one.
    When the same function symbol appears at distinct raw argument ASTs
    that are themselves ring/rational-eligible, it is emitted as an
    uninterpreted function `(fn_f : ℝ → ... → ℝ)` applied to the raw
    arguments so Lean's own kernel verifies congruence (`u = v → f u = f v`)
    without trusting axiom's canonicalizer. Divisions quantify a nonzero hypothesis per
    syntactic denominator and close by fraction-bubbling `simp` (clearing all
    divisions over `ℝ` directly from the emitted syntactic hypotheses under
    `with_reducible_and_instances`, avoiding `field_simp` normal-form/atom-order
    mismatches and missing backward factor-dischargers) followed by `try ring_nf`.
    Rows whose printed sides are byte-identical close by rfl and are flagged
    reflexive. */
#include <ax/sym/expr.hpp>

#include <string>
#include <utility>
#include <vector>

namespace ax::sym {

struct lean_cert {
  /** Lexical EMISSION eligibility (the fractional-pow fence passed),
      not provability: analytically-true identities (sin^2+cos^2=1)
      emit eligible statements that fail `by ring` over free reals —
      the lean4 kernel is the rejector of record (relay
      2026-08-14-6). */
  bool eligible = false;
  /** Printed lhs and rhs are byte-identical (X = X after normalization).
      Closed by rfl; degenerate for any verified-AND-distinct consumer
      (relay 2026-08-05-1) — filter on this before training/reward use. */
  bool reflexive = false;
  std::string statement;  // full `example ... := by <tactic>` line
  std::string tactic;     // "rfl", "ring", "ring_nf", or division-clearing simp + ring_nf
  std::string lhs;        // sstr of the parsed lhs (sidecar provenance)
  std::string rhs;
  /** atom name -> sstr of the generalized subterm, first-appearance order. */
  std::vector<std::pair<std::string, std::string>> atoms;
};

/** Emission semantics for transcendental functions in `to_lean`:
    - `algebraic` (default): all function symbols generalize to free real atoms
      or uninterpreted functions `ℝ → ℝ` (zero trig/analytic imports).
    - `mathlib_real_trig` (opt-in): unary `sin`, `cos`, `tan` with ring/atom-
      eligible arguments emit typed Mathlib `Real.sin`, `Real.cos`, `Real.tan`
      and apply `Real.tan_eq_sin_div_cos` without adding non-syntactic domain
      assumptions. */
enum class lean_mode {
  algebraic = 0,
  mathlib_real_trig = 1,
};

/** Build the certificate for lhs == rhs (identity in x; all other free
    symbols are universally quantified alongside the atoms). Takes the RAW
    sstr strings, not exprs: expr construction already merges fractional
    pows (x**(1/2)*x**(1/2) -> x), so the fence must run lexically on the
    input before parsing or it can never fire. */
lean_cert to_lean(const std::string& lhs_raw, const std::string& rhs_raw,
                  const expr& x, lean_mode mode = lean_mode::algebraic);

/** One sidecar JSONL row:
    {"id","lhs","rhs","lean","tactic","reflexive","atoms":{...}}. */
std::string sidecar_line(const std::string& id, const lean_cert& c);

/** Assumption-transparent, zero-`sorry`, zero-`native_decide` Lean 4
    algebraic-trace and pointwise real rational-derivative certificate for
    rational + logarithmic + Lazard-Rioboo-Trager `RootSum` antiderivatives.
    Separates exact differential-field polynomial/companion-trace verification
    over Z[x] and Z[x][t] from real/complex analytic `log` branch continuity:
    real denominator and root-locus non-vanishing hypotheses (`Q_in(x) != 0`,
    `V_0(x) != 0`, `D_red,l(x) != 0`, `Delta_inv,l(x) != 0`) are emitted
    explicitly in `<theorem_name>_pointwise_real` and listed in
    `domain_conditions`. Unsupported or invalid inputs (radicals, `atan`,
    decimals, foreign symbols, zero denominators, non-squarefree `R(t)`,
    non-coprime `G(x,t)`, or false antiderivatives) fail closed with
    `eligible = false` and a deterministic `reject_reason`. */
struct rootsum_lean_cert {
  bool eligible = false;
  std::string reject_reason;
  std::string theorem_name;
  std::string integrand;
  std::string antiderivative;
  int num_rootsum_terms = 0;
  std::vector<int> extension_degrees;
  int num_obligations = 0;
  std::vector<std::string> domain_conditions;
  std::string lean_theorem_block;
};

/** Self-contained Lean 4 prelude (`0` `sorry`) defining `PolyZ`, `PolyZXT`,
    proved `evalPolyZ` ring homomorphisms, and `scaledCompanionTracePolyXZ`. */
std::string lean_rootsum_trace_prelude();

/** Construct a formal Lean 4 `RootSum` polynomial-trace certificate from raw
    `sstr` integrand and antiderivative strings with respect to symbol `x`. */
rootsum_lean_cert to_lean_rootsum(const std::string& integrand_raw,
                                  const std::string& antiderivative_raw,
                                  const std::string& theorem_name,
                                  const expr& x);

/** Assumption-transparent, zero-`sorry`, zero-`native_decide` Lean 4
    differential-module, algebraic-trace, and typed Mathlib `Real.exp` /
    `Real.sin` / `Real.cos` pointwise real certificate for mixed elementary +
    algebraic `RootSum` antiderivatives:
      F(x) = U_0(x)/V_0(x)
           + sum_j c_j * log(V_j(x))
           + sum_l RootSum(R_l(t), t, C_l(t) * log(G_l(x, t)))
           + sum_k exp(U_k(x)) * [(P_k(x)/D_k(x)) * cos(W_k(x))
                                + (Q_k(x)/D_k(x)) * sin(W_k(x))]
    with `U_k, W_k in Q[x]` (including pure exponential `W_k == 0`, pure
    trigonometric `U_k == 0`, polynomial u-substitutions `deg(U_k) >= 2`, and
    rational-exponential/oscillatory products).
    Emits:
      1. `<theorem_name>_diff_module_and_trace_cert` (`by decide`): exact
         univariate/bivariate polynomial quotient, squarefree Bezout, modular
         coprimality, Newton-Girard scaled companion-trace, AND per-carrier
         Risch exponential-oscillatory differential-module identities over Z[x];
      2. `<theorem_name>_pointwise_real`: typed Mathlib `Real.exp`, `Real.sin`,
         `Real.cos` equality over `(x : ℝ)` under explicit raw denominator and
         root-locus non-vanishing hypotheses (`domain_conditions`), preserving
         un-cancelled removable poles (`x/x -> x != 0`).
    Fails closed (`eligible = false` + `reject_reason`) on malformed inputs,
    decimals, radicals, `atan`, foreign symbols, zero denominators, nested
    transcendentals inside `exp`/`sin`/`cos`/`log`, non-squarefree `R(t)`, or
    false antiderivatives. */
struct mixed_integral_lean_cert {
  bool eligible = false;
  std::string reject_reason;
  std::string theorem_name;
  std::string integrand;
  std::string antiderivative;
  int num_rootsum_terms = 0;
  int num_log_terms = 0;
  int num_transcendental_carriers = 0;
  std::vector<int> extension_degrees;
  int num_obligations = 0;
  std::vector<std::string> domain_conditions;
  std::string lean_theorem_block;
};

/** Self-contained Lean 4 prelude (`0` `sorry`, `0` `native_decide`) importing
    `Mathlib.Analysis.Complex.Trigonometric` and defining `PolyZ`, `PolyZXT`,
    proved `evalPolyZ` homomorphisms, `scaledCompanionTracePolyXZ`, and
    `oscDerivCosNumZ` / `oscDerivSinNumZ` over `Z[x]`. */
std::string lean_mixed_integral_prelude();

/** Construct a formal Lean 4 mixed transcendental + rational + `RootSum`
    antiderivative certificate from raw `sstr` integrand and antiderivative
    strings with respect to symbol `x`. */
mixed_integral_lean_cert to_lean_mixed_integral(
    const std::string& integrand_raw, const std::string& antiderivative_raw,
    const std::string& theorem_name, const expr& x);

}  // namespace ax::sym
