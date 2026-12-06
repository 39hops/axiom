// Integration. Oracle: diff(integrate(f)) numerically equals f at sample
// points (never trusts a copied antiderivative).
#include <ax/sym/calc.hpp>
#include <ax/sym/expand.hpp>
#include <ax/sym/integrate.hpp>
#include <ax/sym/parse.hpp>
#include <ax/sym/print_sstr.hpp>

#include <gtest/gtest.h>

#include <cmath>

using namespace ax::sym;

namespace {
const expr x = expr::symbol("x");

/** Verify d/dx integrate(f) == f on [lo, hi]. */
void check_roundtrip(const expr& f, double lo, double hi) {
  auto af = integrate(f, x);
  ASSERT_TRUE(af.has_value()) << "integrate returned nullopt";
  const expr d = diff(*af, x);
  for (int i = 0; i < 8; ++i) {
    const double t = lo + (hi - lo) * (i + 0.5) / 8.0;
    const double want = f.eval({{"x", t}});
    EXPECT_NEAR(d.eval({{"x", t}}), want, 1e-7 * (1.0 + std::abs(want)))
        << "at x = " << t;
  }
}
}  // namespace

// ---------- Task 3: table, linearity, power rule ----------

TEST(integrate_core, constant) {
  const expr f = expr::num(5);
  auto af = integrate(f, x);
  ASSERT_TRUE(af.has_value());
  EXPECT_TRUE(af->same(expr::num(5) * x));
}

TEST(integrate_core, power_rule) {
  check_roundtrip(x.pow(expr::num(3)), -2.0, 2.0);
  auto af = integrate(x.pow(expr::num(3)), x);
  const expr want =
      expr::num(ax::rational(ax::bigint(1), ax::bigint(4))) * x.pow(expr::num(4));
  EXPECT_TRUE(af->same(want));
}

TEST(integrate_core, polynomial_linearity) {
  const expr f =
      expr::num(3) * x.pow(expr::num(2)) + expr::num(2) * x + expr::num(1);
  check_roundtrip(f, -3.0, 3.0);
}

TEST(integrate_core, reciprocal_gives_log) {
  const expr f = x.pow(expr::num(-1));
  auto af = integrate(f, x);
  ASSERT_TRUE(af.has_value());
  EXPECT_TRUE(af->same(expr::fn("log", x)));
}

TEST(integrate_core, sin_of_linear) {
  const expr f = expr::fn("sin", expr::num(2) * x + expr::num(1));
  check_roundtrip(f, -2.0, 2.0);
}

TEST(integrate_core, exp_of_linear) {
  const expr f = expr::fn("exp", expr::num(3) * x);
  check_roundtrip(f, -1.0, 1.0);
}

TEST(integrate_core, linear_base_power) {
  const expr f = (expr::num(2) * x + expr::num(5)).pow(expr::num(7));
  check_roundtrip(f, -1.0, 1.0);
}

TEST(integrate_core, fractional_power) {
  const expr f = x.pow(expr::num(ax::rational(ax::bigint(1), ax::bigint(2))));
  check_roundtrip(f, 0.5, 4.0);
}

TEST(integrate_core, log_of_linear) {
  const expr f = expr::fn("log", x);
  check_roundtrip(f, 0.5, 5.0);
}

TEST(integrate_core, other_symbols_are_constants) {
  const expr y = expr::symbol("y");
  auto af = integrate(y, x);
  ASSERT_TRUE(af.has_value());
  EXPECT_TRUE(af->same(y * x));
}

TEST(integrate_core, honest_failure_gaussian) {
  const expr f = expr::fn("sin", x.pow(expr::num(2)));
  EXPECT_FALSE(integrate(f, x).has_value());
}

// ---------- Task 4: u-substitution ----------

TEST(integrate_usub, gaussian_kernel_with_matching_factor) {
  // 2x e^(x^2) -> e^(x^2)
  const expr f = expr::num(2) * x * expr::fn("exp", x.pow(expr::num(2)));
  check_roundtrip(f, -1.5, 1.5);
}

TEST(integrate_usub, cos_times_sin_squared) {
  // cos x sin^2 x -> sin^3 x / 3
  const expr f =
      expr::fn("cos", x) * expr::fn("sin", x).pow(expr::num(2));
  check_roundtrip(f, -1.5, 1.5);
}

TEST(integrate_usub, dlog_pattern) {
  // (2x+1)/(x^2+x+3) -> log(x^2+x+3)
  const expr g = x.pow(expr::num(2)) + x + expr::num(3);
  const expr f = (expr::num(2) * x + expr::num(1)) * g.pow(expr::num(-1));
  check_roundtrip(f, -2.0, 2.0);
}

// ---------- Task 4: integration by parts ----------

TEST(integrate_parts, x_times_exp) {
  const expr f = x * expr::fn("exp", x);
  check_roundtrip(f, -2.0, 2.0);
}

TEST(integrate_parts, x_times_sin) {
  const expr f = x * expr::fn("sin", x);
  check_roundtrip(f, -3.0, 3.0);
}

TEST(integrate_parts, atan_alone) {
  const expr f = expr::fn("atan", x);
  check_roundtrip(f, -2.0, 2.0);
}

TEST(integrate_parts, x_squared_times_exp) {
  const expr f = x.pow(expr::num(2)) * expr::fn("exp", x);
  check_roundtrip(f, -1.5, 1.5);
}

// ---------- Task 4: partial fractions ----------

TEST(integrate_pf, one_over_x2_minus_1) {
  const expr f = (x.pow(expr::num(2)) - expr::num(1)).pow(expr::num(-1));
  check_roundtrip(f, 2.0, 5.0);  // outside the poles
}

TEST(integrate_pf, one_over_1_plus_x2_is_atan) {
  const expr f = (expr::num(1) + x.pow(expr::num(2))).pow(expr::num(-1));
  auto af = integrate(f, x);
  ASSERT_TRUE(af.has_value());
  check_roundtrip(f, -3.0, 3.0);
}

TEST(integrate_pf, improper_rational) {
  // (x^3+1)/(x-1) = x^2 + x + 1 + 2/(x-1)
  const expr f =
      (x.pow(expr::num(3)) + expr::num(1)) * (x - expr::num(1)).pow(
          expr::num(-1));
  check_roundtrip(f, 2.0, 6.0);
}

TEST(integrate_pf, irreducible_quadratic_completed_square) {
  // 1/(x^2+2x+5) -> atan((x+1)/2)/2
  const expr f = (x.pow(expr::num(2)) + expr::num(2) * x + expr::num(5))
                     .pow(expr::num(-1));
  check_roundtrip(f, -3.0, 3.0);
}

TEST(integrate_pf, repeated_linear_factor) {
  // 1/(x-2)^2 -> -1/(x-2)   (also reachable via the linear-base power rule)
  const expr f = (x - expr::num(2)).pow(expr::num(-2));
  check_roundtrip(f, 3.0, 6.0);
}

TEST(integrate_heuristics, huge_exponent_fails_fast_no_hang) {
  // x^1000000 * sin(x): heuristics must refuse the poly conversion instead
  // of expanding a million-term power
  const expr f = x.pow(expr::num(1000000)) * expr::fn("sin", x);
  EXPECT_FALSE(integrate(f, x).has_value());
}

TEST(integrate_heuristics, honest_failures) {
  EXPECT_FALSE(integrate(expr::fn("exp", x.pow(expr::num(2))), x));
  EXPECT_FALSE(
      integrate(expr::fn("sin", x) * x.pow(expr::num(-1)), x));
  // Domain-empty expression where none of verify()'s sample points are real:
  // must NOT silently accept a bogus candidate via checked == 0.
  EXPECT_FALSE(integrate(
      expr::fn("sin", expr::fn("sqrt", -x.pow(expr::num(2)) - expr::num(10))), x));
}

TEST(integrate_rational_horowitz_and_quartic, repeated_quadratic_and_resolvent_l6) {
  // L6 seed 2100153: 2*(12*x^4 + 24*x^3 + 51*x^2 - 4)/(9*x^4 + 18*x^3 + 33*x^2 + 24*x + 16)
  // where denominator is (3*x^2 + 3*x + 4)^2 (repeated irreducible quadratic).
  const expr num1 = expr::num(2) * (expr::num(12) * x.pow(expr::num(4)) +
                                    expr::num(24) * x.pow(expr::num(3)) +
                                    expr::num(51) * x.pow(expr::num(2)) -
                                    expr::num(4));
  const expr den1 = expr::num(9) * x.pow(expr::num(4)) +
                    expr::num(18) * x.pow(expr::num(3)) +
                    expr::num(33) * x.pow(expr::num(2)) +
                    expr::num(24) * x + expr::num(16);
  check_roundtrip(num1 / den1, -2.0, 2.0);

  // L6 seed 2100175: (80*x^4 - 128*x^3 + 53*x^2 - 10*x + 4)/(x^2*(25*x^2 - 40*x + 16))
  const expr num2 = expr::num(80) * x.pow(expr::num(4)) -
                    expr::num(128) * x.pow(expr::num(3)) +
                    expr::num(53) * x.pow(expr::num(2)) -
                    expr::num(10) * x + expr::num(4);
  const expr den2 = x.pow(expr::num(2)) *
                    (expr::num(25) * x.pow(expr::num(2)) -
                     expr::num(40) * x + expr::num(16));
  check_roundtrip(num2 / den2, 1.5, 4.0);

  // Descartes cubic-resolvent quartic: product of two distinct irreducible quadratics
  // (x^2 + x + 1)*(4*x^2 - 2*x + 3) = 4*x^4 + 2*x^3 + 5*x^2 + x + 3
  const expr num3 = expr::num(5) * x.pow(expr::num(3)) -
                    expr::num(3) * x.pow(expr::num(2)) +
                    expr::num(7) * x + expr::num(2);
  const expr den3 = expr::num(4) * x.pow(expr::num(4)) +
                    expr::num(2) * x.pow(expr::num(3)) +
                    expr::num(5) * x.pow(expr::num(2)) + x + expr::num(3);
  check_roundtrip(num3 / den3, -2.0, 2.0);

  // Real-irrational quadratic roots (disc > 0): 1/(x^2 - 2)
  check_roundtrip((x.pow(expr::num(2)) - expr::num(2)).pow(expr::num(-1)), 2.0, 5.0);

  // Sophie-Germain irreducible quartic over Q: (x^2 + 3)/(x^4 + 1)
  check_roundtrip((x.pow(expr::num(2)) + expr::num(3)) /
                      (x.pow(expr::num(4)) + expr::num(1)),
                  -2.0, 2.0);
}

TEST(integrate_symbolic_verify_and_rothstein_trager,
     certifies_symbolically_and_rejects_sample_vanishing_perturbation) {
  const expr f = x;
  const expr exact_anti =
      expr::num(ax::rational(ax::bigint(1), ax::bigint(2))) * x.pow(expr::num(2));
  EXPECT_EQ(verify_antiderivative(f, exact_anti + expr::num(7), x),
            verdict::equivalent);

  // Construct polynomial P(x) vanishing identically at all 7 legacy sample
  // points {31/100, 67/100, -43/100, 172/100, 294/100, -137/100, 413/100}.
  // Adding int(P(x) dx) to exact_anti would have fooled a 7-point numerical
  // derivative check with 0.0 pointwise residual, yet must be REJECTED!
  const long long num_pts[7] = {31, 67, -43, 172, 294, -137, 413};
  expr vanish = expr::num(1);
  for (long long n : num_pts) {
    vanish = vanish * (x - expr::num(ax::rational(ax::bigint(n), ax::bigint(100))));
  }
  const auto vanish_int = integrate(expand(vanish), x);
  ASSERT_TRUE(vanish_int.has_value());
  const expr spoof_anti = exact_anti + (*vanish_int);
  EXPECT_EQ(verify_antiderivative(f, spoof_anti, x), verdict::not_equivalent);

  // Rational cancellation of free atoms: d/dx atan(sin(x)/cos(x)) =
  // ((cos^2 + sin^2)/cos^2) / (1 + sin^2/cos^2) == 1 identically as a rational
  // function of (sin(x), cos(x)), so symbolic canonicalization proves EQUIVALENT:
  const expr rat_trig_cand =
      expr::fn("atan", expr::fn("sin", x) / expr::fn("cos", x));
  EXPECT_EQ(verify_antiderivative(expr::num(1), rat_trig_cand, x),
            verdict::equivalent);

  // Uninterpretable / uncertified candidate where canonicalization cannot prove
  // zero and numerical witnesses cannot refute returns UNDECIDED (never EQUIVALENT):
  const expr undecided_cand = expr::fn("opaque_antideriv", x);
  EXPECT_EQ(verify_antiderivative(expr::num(1), undecided_cand, x),
            verdict::undecided);
}

TEST(integrate_symbolic_verify_and_rothstein_trager,
     rothstein_trager_irreducible_cubic_quintic_and_mixed) {
  // 1) Irreducible cubic logarithmic integral: (6*x^2 + 4)/(x^3 + 2*x + 5)
  const expr f_cubic =
      (expr::num(6) * x.pow(expr::num(2)) + expr::num(4)) /
      (x.pow(expr::num(3)) + expr::num(2) * x + expr::num(5));
  const auto a_cubic = integrate_rational(f_cubic, x);
  ASSERT_TRUE(a_cubic.has_value());
  EXPECT_EQ(verify_antiderivative(f_cubic, *a_cubic, x), verdict::equivalent);
  check_roundtrip(f_cubic, -1.0, 2.0);

  // 2) Degree-6 unfactored product of two distinct irreducible cubics:
  //    2*(3*x^2 + 1)/(x^3 + x + 1) - 5*(3*x^2 - 2)/(x^3 - 2*x + 4)
  const expr c1 = x.pow(expr::num(3)) + x + expr::num(1);
  const expr c2 = x.pow(expr::num(3)) - expr::num(2) * x + expr::num(4);
  const expr num6 = expand(
      expr::num(2) * (expr::num(3) * x.pow(expr::num(2)) + expr::num(1)) * c2 -
      expr::num(5) * (expr::num(3) * x.pow(expr::num(2)) - expr::num(2)) * c1);
  const expr den6 = expand(c1 * c2);
  const expr f_deg6 = num6 / den6;
  const auto a_deg6 = integrate_rational(f_deg6, x);
  ASSERT_TRUE(a_deg6.has_value());
  EXPECT_EQ(verify_antiderivative(f_deg6, *a_deg6, x), verdict::equivalent);
  check_roundtrip(f_deg6, 0.2, 2.5);

  // 3) Irreducible quintic over Q: 7*(5*x^4 + 2*x - 1)/(x^5 + x^2 - x + 3)
  const expr f_quintic =
      expr::num(7) * (expr::num(5) * x.pow(expr::num(4)) + expr::num(2) * x -
                      expr::num(1)) /
      (x.pow(expr::num(5)) + x.pow(expr::num(2)) - x + expr::num(3));
  const auto a_quintic = integrate_rational(f_quintic, x);
  ASSERT_TRUE(a_quintic.has_value());
  EXPECT_EQ(verify_antiderivative(f_quintic, *a_quintic, x),
            verdict::equivalent);
  check_roundtrip(f_quintic, 0.2, 2.0);

  // 4) Mixed degree-5 unfactored denominator (x^3 + x + 1)*(x^2 + 1):
  //    (3*x^2 + 1)/(x^3 + x + 1) + 1/(x^2 + 1) -> log(x^3 + x + 1) + atan(x)
  const expr q_quad = x.pow(expr::num(2)) + expr::num(1);
  const expr f_mixed5 =
      expand((expr::num(3) * x.pow(expr::num(2)) + expr::num(1)) * q_quad + c1) /
      expand(c1 * q_quad);
  const auto a_mixed5 = integrate_rational(f_mixed5, x);
  ASSERT_TRUE(a_mixed5.has_value());
  EXPECT_EQ(verify_antiderivative(f_mixed5, *a_mixed5, x), verdict::equivalent);
  check_roundtrip(f_mixed5, 0.2, 2.0);

  // 5) Real-radical depressed biquadratic (tau2 < 0): (x^2 + 2)/(x^4 - 4*x^2 + 1)
  const expr f_real_biq =
      (x.pow(expr::num(2)) + expr::num(2)) /
      (x.pow(expr::num(4)) - expr::num(4) * x.pow(expr::num(2)) + expr::num(1));
  const auto a_real_biq = integrate_rational(f_real_biq, x);
  ASSERT_TRUE(a_real_biq.has_value());
  EXPECT_EQ(verify_antiderivative(f_real_biq, *a_real_biq, x),
            verdict::equivalent);
  check_roundtrip(f_real_biq, 2.5, 4.5);

  // 6) Product-of-sums linear expansion fallback in integrate():
  const expr f_prod_sum =
      (x + expr::num(1)) * (expr::fn("sin", x) + expr::fn("exp", x));
  const auto a_prod_sum = integrate(f_prod_sum, x);
  ASSERT_TRUE(a_prod_sum.has_value());
  EXPECT_EQ(verify_antiderivative(f_prod_sum, *a_prod_sum, x),
            verdict::equivalent);
  check_roundtrip(f_prod_sum, -1.5, 1.5);
}

TEST(IntegrateTest, LazardRiobooTragerAlgebraicRootSumAndNewtonTraceVerify) {
  const expr x = expr::symbol("x");

  // 1) Irreducible cubic with non-rational algebraic residues: 1/(x^3 + x + 1)
  const expr f_cub = expr::num(1) / (x.pow(expr::num(3)) + x + expr::num(1));
  EXPECT_FALSE(integrate_rational(f_cub, x).has_value());  // elementary stays nullopt
  const auto a_cub = integrate_rational_complete(f_cub, x);
  ASSERT_TRUE(a_cub.has_value());
  EXPECT_EQ(verify_antiderivative(f_cub, *a_cub, x), verdict::equivalent);
  // Verify sstr print + parse round-trip preserves RootSum carrier & derivative!
  const expr parsed_cub = parse(to_sstr(*a_cub));
  EXPECT_EQ(verify_antiderivative(f_cub, parsed_cub, x), verdict::equivalent);

  // 2) Irreducible quartic & quintic with algebraic residues:
  const expr f_qrt = (x.pow(expr::num(2)) + expr::num(1)) /
                     (x.pow(expr::num(4)) + x + expr::num(1));
  const auto a_qrt = integrate_rational_complete(f_qrt, x);
  ASSERT_TRUE(a_qrt.has_value());
  EXPECT_EQ(verify_antiderivative(f_qrt, *a_qrt, x), verdict::equivalent);

  const expr f_qnt = expr::num(1) / (x.pow(expr::num(5)) + x + expr::num(1));
  const auto a_qnt = integrate_rational_complete(f_qnt, x);
  ASSERT_TRUE(a_qnt.has_value());
  EXPECT_EQ(verify_antiderivative(f_qnt, *a_qnt, x), verdict::equivalent);

  // 3) MixedHermite + rational root + algebraic RootSum + D5 split:
  const expr q_mix = expand((x - expr::num(2)) *
                            (x.pow(expr::num(3)) + x + expr::num(1)) *
                            (x.pow(expr::num(2)) + expr::num(1)));
  const expr f_mix = (x.pow(expr::num(3)) - expr::num(2) * x + expr::num(5)) / q_mix;
  const auto a_mix = integrate_rational_complete(f_mix, x);
  ASSERT_TRUE(a_mix.has_value());
  EXPECT_EQ(verify_antiderivative(f_mix, *a_mix, x), verdict::equivalent);
}
