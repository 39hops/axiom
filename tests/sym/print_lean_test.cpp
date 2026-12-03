#include <ax/sym/print_lean.hpp>

#include <ax/sym/expr.hpp>
#include <ax/sym/harness.hpp>

#include <algorithm>
#include <sstream>
#include <gtest/gtest.h>

namespace {

using ax::sym::expr;
using ax::sym::lean_cert;
using ax::sym::to_lean;

const expr x = expr::symbol("x");

// ------------------------------------------------------------- eligibility

TEST(LeanCert, PolynomialIsRingClosable) {
  const lean_cert c = to_lean("(x + 1)**2", "x**2 + 2*x + 1", x);
  ASSERT_TRUE(c.eligible);
  EXPECT_EQ(c.tactic, "ring");
  EXPECT_EQ(c.statement,
            "example (x : ℝ) : (x + 1)^2 = x^2 + 2*x + 1 := by ring");
  EXPECT_TRUE(c.atoms.empty());
}

TEST(LeanCert, FnSubtermsGeneralizeToAtoms) {
  // sin(x)*(x + sin(x)) == x*sin(x) + sin(x)**2, rational in the atom.
  const lean_cert c =
      to_lean("sin(x)*(x + sin(x))", "x*sin(x) + sin(x)**2", x);
  ASSERT_TRUE(c.eligible);
  ASSERT_EQ(c.atoms.size(), 1u);
  EXPECT_EQ(c.atoms[0].first, "a1");
  EXPECT_EQ(c.atoms[0].second, "sin(x)");
  EXPECT_EQ(c.statement,
            "example (a1 x : ℝ) : a1*(x + a1) = x*a1 + a1^2 := by ring");
}

TEST(LeanCert, DistinctAtomsGetDistinctNames) {
  const lean_cert c =
      to_lean("sin(x) + exp(x)", "exp(x) + sin(x)", x);
  ASSERT_TRUE(c.eligible);
  EXPECT_EQ(c.atoms.size(), 2u);
}

TEST(LeanCert, SqrtAtRingLevelIsFencedOut) {
  const lean_cert c = to_lean("sqrt(x)*sqrt(x)", "x", x);
  EXPECT_FALSE(c.eligible);
}

TEST(LeanCert, FractionalPowAtRingLevelIsFencedOut) {
  const lean_cert c = to_lean("x**(1/2)*x**(1/2)", "x", x);
  EXPECT_FALSE(c.eligible);
}

TEST(LeanCert, SymbolicExponentIsFencedOut) {
  const lean_cert c = to_lean("x**k*x", "x**(k + 1)", x);
  EXPECT_FALSE(c.eligible);
}

TEST(LeanCert, SqrtInsideFnArgumentIsFrozenAndEligible) {
  // The sqrt lives inside the opaque atom sin(sqrt(x)); never touches ring.
  const lean_cert c =
      to_lean("2*sin(sqrt(x))", "sin(sqrt(x)) + sin(sqrt(x))", x);
  ASSERT_TRUE(c.eligible);
  ASSERT_EQ(c.atoms.size(), 1u);
  EXPECT_EQ(c.atoms[0].second, "sin(sqrt(x))");
}

// -------------------------------------------------------------- divisions

TEST(LeanCert, DivisionEmitsNonzeroHypothesesAndFractionClear) {
  const lean_cert c = to_lean("(x**2 - 1)/(x - 1)", "x + 1", x);
  ASSERT_TRUE(c.eligible);
  EXPECT_NE(c.tactic.find("div_eq_div_iff"), std::string::npos);
  EXPECT_NE(c.tactic.find("try ring_nf"), std::string::npos);
  EXPECT_EQ(c.statement,
            "example (x : ℝ) (h1 : x - 1 ≠ 0) : "
            "(x^2 - 1)/(x - 1) = x + 1 := by " +
                c.tactic);
}

TEST(LeanCert, NumericDenominatorNeedsNoHypothesis) {
  // Raw AST preserves x/2 + x/2 (no pre-canonicalization collapse to x),
  // so Lean's `ring` verifies the identity and no nonzero hypothesis is needed.
  const lean_cert c = to_lean("x/2 + x/2", "x", x);
  ASSERT_TRUE(c.eligible);
  EXPECT_FALSE(c.reflexive);
  EXPECT_EQ(c.tactic, "ring");
  EXPECT_EQ(c.statement.find("≠ 0"), std::string::npos);
}

// ------------------------------------------- reflexive rows (relay 2026-08-05-1)

TEST(LeanCert, ReflexiveRowClosesByRflAndIsFlagged) {
  const lean_cert c = to_lean("x + 1", "x + 1", x);
  ASSERT_TRUE(c.eligible);
  EXPECT_TRUE(c.reflexive);
  EXPECT_EQ(c.tactic, "rfl");
  EXPECT_EQ(c.statement, "example (x : ℝ) : x + 1 = x + 1 := by rfl");
}

TEST(LeanCert, ReflexiveAfterMergeNormalizationIsRfl) {
  // Distinct raw strings that print identically after parse normalization.
  const lean_cert c = to_lean("1/(x - 1)", "(x - 1)**(-1)", x);
  ASSERT_TRUE(c.eligible);
  EXPECT_TRUE(c.reflexive);
  EXPECT_EQ(c.tactic, "rfl");
}

TEST(LeanCert, DivisionTacticSoftenedToTryRingNf) {
  const lean_cert c = to_lean("(x**2 - 1)/(x - 1)", "x + 1", x);
  ASSERT_TRUE(c.eligible);
  EXPECT_FALSE(c.reflexive);
  EXPECT_NE(c.tactic.find("with_reducible_and_instances"), std::string::npos);
  EXPECT_NE(c.tactic.find("try ring_nf"), std::string::npos);
}

TEST(LeanCert, DivisionPreservesExactPropositionWithoutAddingFactorHypotheses) {
  // e9317 pattern: x^2 - 3*x and x - 3 stay exact raw hypotheses; no extra x != 0
  // hypothesis is injected to weaken the theorem statement.
  const lean_cert c = to_lean(
      "1/(x - 3) - 1/(x**2 - 3*x)", "(x - 1)/(x**2 - 3*x)", x);
  ASSERT_TRUE(c.eligible);
  EXPECT_FALSE(c.reflexive);
  EXPECT_NE(c.statement.find("(h1 : x - 3 ≠ 0)"), std::string::npos);
  EXPECT_NE(c.statement.find("(h2 : x^2 - 3*x ≠ 0)"), std::string::npos);
  EXPECT_EQ(c.statement.find("h3"), std::string::npos);
}

TEST(LeanCert, NonReflexiveRingRowIsUnflagged) {
  const lean_cert c = to_lean("(x + 1)**2", "x**2 + 2*x + 1", x);
  ASSERT_TRUE(c.eligible);
  EXPECT_FALSE(c.reflexive);
}

// ------------------------------------------------------------- sidecar row

TEST(LeanCert, SidecarLineIsWellFormedJson) {
  const lean_cert c =
      to_lean("sin(x)*(x + sin(x))", "x*sin(x) + sin(x)**2", x);
  const std::string line = sidecar_line("row7", c);
  EXPECT_NE(line.find("\"id\":\"row7\""), std::string::npos);
  EXPECT_NE(line.find("\"tactic\":\"ring\""), std::string::npos);
  EXPECT_NE(line.find("\"reflexive\":false"), std::string::npos);
  EXPECT_NE(line.find("\"atoms\":{\"a1\":\"sin(x)\"}"), std::string::npos);
  EXPECT_NE(line.find("\"lean\":\"example"), std::string::npos);
}

// --------------------------------------------------------- harness sidecar

TEST(LeanSidecar, HarnessEmitsEligibleRowsAndCountsFenced) {
  std::istringstream in(
      "{\"id\":\"r1\",\"task\":\"equiv\",\"var\":\"x\","
      "\"lhs\":\"(x + 1)**2\",\"rhs\":\"x**2 + 2*x + 1\"}\n"
      "{\"id\":\"r2\",\"task\":\"equiv\",\"var\":\"x\","
      "\"lhs\":\"sqrt(x)*sqrt(x)\",\"rhs\":\"x\"}\n"
      "{\"id\":\"r3\",\"task\":\"equiv\",\"var\":\"x\","
      "\"lhs\":\"x\",\"rhs\":\"x + 1\"}\n");
  std::ostringstream out, lean;
  ax::sym::lean_stats stats;
  ax::sym::run_oracle(in, out, &lean, &stats);
  // r1: EQUIVALENT + eligible -> one sidecar line. r2: EQUIVALENT but
  // fenced (sqrt at ring level) -> counted. r3: NOT_EQUIVALENT -> ignored.
  EXPECT_EQ(stats.emitted, 1);
  EXPECT_EQ(stats.fenced, 1);
  const std::string side = lean.str();
  EXPECT_NE(side.find("\"id\":\"r1\""), std::string::npos);
  EXPECT_EQ(side.find("\"id\":\"r2\""), std::string::npos);
  EXPECT_EQ(std::count(side.begin(), side.end(), '\n'), 1);
}

TEST(LeanCert, TypedRealTrigModeClosesTanSinCosWithoutWeakeningDefault) {
  // Default mode keeps uninterpreted functions/atoms (no Real.tan_eq_sin_div_cos).
  const lean_cert def_c = to_lean(
      "2/tan(x) - 3*sin(log(-x))/x", "2*cos(x)/sin(x) - 3*sin(log(-x))/x", x);
  ASSERT_TRUE(def_c.eligible);
  EXPECT_EQ(def_c.statement.find("Real.tan"), std::string::npos);
  EXPECT_EQ(def_c.tactic.find("Real.tan_eq_sin_div_cos"), std::string::npos);

  // Opt-in typed mode emits Real.sin/Real.cos/Real.tan, preserves log(-x) as
  // atom a1, and unfolds Real.tan via Mathlib's Real.tan_eq_sin_div_cos.
  const lean_cert tri_c = to_lean(
      "2/tan(x) - 3*sin(log(-x))/x", "2*cos(x)/sin(x) - 3*sin(log(-x))/x", x,
      ax::sym::lean_mode::mathlib_real_trig);
  ASSERT_TRUE(tri_c.eligible);
  EXPECT_FALSE(tri_c.reflexive);
  ASSERT_EQ(tri_c.atoms.size(), 1u);
  EXPECT_EQ(tri_c.atoms[0].second, "log(-x)");
  EXPECT_NE(tri_c.statement.find("Real.tan (x)"), std::string::npos);
  EXPECT_NE(tri_c.statement.find("Real.sin (a1)"), std::string::npos);
  EXPECT_NE(tri_c.tactic.find("Real.tan_eq_sin_div_cos"), std::string::npos);

  // Sqrt inside sin(sqrt(x)) gracefully stays frozen as an opaque real atom.
  const lean_cert sq_c = to_lean(
      "2*sin(sqrt(x))", "sin(sqrt(x)) + sin(sqrt(x))", x,
      ax::sym::lean_mode::mathlib_real_trig);
  ASSERT_TRUE(sq_c.eligible);
  ASSERT_EQ(sq_c.atoms.size(), 1u);
  EXPECT_EQ(sq_c.atoms[0].second, "sin(sqrt(x))");

  // Rational identities over Real.tan without cos(u) != 0 try direct clearing
  // before unfolding Real.tan = Real.sin / Real.cos.
  const lean_cert rat_tan = to_lean(
      "-15*tan(3*x)", "-5*(6*tan(3*x)**2 + 6)*tan(3*x)/(2*(tan(3*x)**2 + 1))",
      x, ax::sym::lean_mode::mathlib_real_trig);
  ASSERT_TRUE(rat_tan.eligible);
  EXPECT_NE(rat_tan.tactic.find("first | ("), std::string::npos);
}

}  // namespace
