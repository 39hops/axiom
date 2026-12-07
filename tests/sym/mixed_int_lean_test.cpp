#include <ax/sym/print_lean.hpp>

#include <ax/sym/expr.hpp>
#include <ax/sym/integrate.hpp>
#include <ax/sym/parse.hpp>
#include <ax/sym/print_sstr.hpp>

#include <gtest/gtest.h>

#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using ax::sym::expr;
using ax::sym::integrate_complete;
using ax::sym::lean_mixed_integral_prelude;
using ax::sym::mixed_integral_lean_cert;
using ax::sym::parse;
using ax::sym::to_lean_mixed_integral;
using ax::sym::to_sstr;

const expr x = expr::symbol("x");

TEST(MixedIntegralLeanCert, PreludeHasZeroSorryAndTypedRealTrigImports) {
  const std::string pre = lean_mixed_integral_prelude();
  EXPECT_EQ(pre.find("sorry"), std::string::npos);
  EXPECT_EQ(pre.find("native_decide"), std::string::npos);
  EXPECT_NE(pre.find("import Mathlib.Analysis.Complex.Trigonometric"),
            std::string::npos);
  EXPECT_NE(pre.find("def scaledCompanionTracePolyXZ"), std::string::npos);
  EXPECT_NE(pre.find("def oscDerivCosNumZ"), std::string::npos);
  EXPECT_NE(pre.find("def oscDerivSinNumZ"), std::string::npos);
}

TEST(MixedIntegralLeanCert, EndToEndIntegrateCompleteAndLeanEmissionCorpus) {
  // Each case: (name, integrand, expected_min_rootsum, expected_min_carriers)
  const std::vector<std::tuple<std::string, std::string, int, int>> cases = {
      {"s5_plus_exp_poly",
       "1/(x**5 - x + 1) + (2*x**2 - 3*x + 1)*exp(2*x + 1)", 1, 1},
      {"cubic_rootsum_plus_damped_osc",
       "1/(x**3 + x + 1) + (3*x + 2)*exp(-2*x)*cos(3*x + 1)", 1, 1},
      {"hermite_log_s4_exp_sincos",
       "1/(x + 2)**2 + 3/(2*x - 1) + 1/(x**4 + x + 1) + x*exp(3*x) + "
       "(x**2 + 1)*sin(2*x)",
       1, 2},
      {"s6_plus_high_deg_damped_sin",
       "1/(x**6 + x + 1) + x**4*exp(x)*sin(2*x)", 1, 1},
      {"usub_quad_exp_and_cubic_trig_plus_rootsum",
       "2*x*exp(x**2 + 1) + (3*x**2 + 1)*cos(x**3 + x) + x/(x**3 - 2*x - 2)",
       1, 2},
      {"two_cubics_d5_plus_two_osc_carriers",
       "(3*x**5 + 2*x**3 + 4*x**2 + x + 2)/((x**3 + x + 1)*(x**3 + 2*x + 1)) "
       "+ (x + 1)*exp(2*x)*cos(x) + (2*x - 1)*exp(-x)*sin(4*x)",
       1, 2},
      {"pure_transcendental_ibp_deg5",
       "(x**5 - 2*x**3 + x)*exp(-3*x)*cos(2*x - 1)", 0, 1},
      {"pure_rational_hermite_and_log",
       "(2*x + 5)/((x + 1)**2*(x - 3))", 0, 0},
  };

  for (const auto& [name, ing_s, min_rs, min_osc] : cases) {
    const auto anti_opt = integrate_complete(parse(ing_s), x);
    ASSERT_TRUE(anti_opt.has_value()) << "integrate_complete failed on " << name;
    const std::string anti_s = to_sstr(*anti_opt);

    const mixed_integral_lean_cert cert =
        to_lean_mixed_integral(ing_s, anti_s, "mcert_" + name, x);
    ASSERT_TRUE(cert.eligible)
        << name << " rejected (" << cert.reject_reason
        << ") on anti=" << anti_s;
    EXPECT_TRUE(cert.reject_reason.empty());
    EXPECT_GE(cert.num_rootsum_terms, min_rs);
    EXPECT_GE(cert.num_transcendental_carriers, min_osc);
    EXPECT_EQ(cert.lean_theorem_block.find("sorry"), std::string::npos);
    EXPECT_EQ(cert.lean_theorem_block.find("native_decide"), std::string::npos);
    EXPECT_NE(cert.lean_theorem_block.find(
                  "theorem mcert_" + name + "_diff_module_and_trace_cert"),
              std::string::npos);
    EXPECT_NE(cert.lean_theorem_block.find("theorem mcert_" + name +
                                           "_pointwise_real"),
              std::string::npos);

    // Determinism check:
    const mixed_integral_lean_cert cert2 =
        to_lean_mixed_integral(ing_s, anti_s, "mcert_" + name, x);
    EXPECT_EQ(cert.lean_theorem_block, cert2.lean_theorem_block);
  }
}

TEST(MixedIntegralLeanCert, SupportsRationalExpQuotientsNegTrigAndPreservesPoles) {
  // 1. Rational-exponential quotient d/dx(exp(2*x)/(x + 1)) = (2*x + 1)*exp(2*x)/(x + 1)**2:
  const mixed_integral_lean_cert c_rexp = to_lean_mixed_integral(
      "(2*x + 1)*exp(2*x)/(x + 1)**2", "exp(2*x)/(x + 1)", "mcert_rat_exp", x);
  ASSERT_TRUE(c_rexp.eligible) << c_rexp.reject_reason;
  EXPECT_EQ(c_rexp.num_transcendental_carriers, 1);
  EXPECT_NE(c_rexp.lean_theorem_block.find("≠ 0"), std::string::npos);

  // 2. Removable pole (x/x)*exp(x) MUST keep `x != 0` in emitted real theorem:
  const mixed_integral_lean_cert c_pole = to_lean_mixed_integral(
      "(x/x)*exp(x)", "exp(x)", "mcert_rem_pole", x);
  ASSERT_TRUE(c_pole.eligible) << c_pole.reject_reason;
  EXPECT_NE(c_pole.lean_theorem_block.find("(hraw_0 : x ≠ 0)"),
            std::string::npos);

  // 3. Negative-leading-coeff trigonometric argument sin(1 - 3*x):
  // d/dx((1/3)*cos(1 - 3*x)) = sin(1 - 3*x)
  const mixed_integral_lean_cert c_neg_trig = to_lean_mixed_integral(
      "sin(1 - 3*x)", "cos(1 - 3*x)/3", "mcert_neg_trig", x);
  ASSERT_TRUE(c_neg_trig.eligible) << c_neg_trig.reject_reason;
  EXPECT_NE(c_neg_trig.lean_theorem_block.find("Real.sin_neg"),
            std::string::npos);

  // 4. Lean keyword variable `in` escaped cleanly as `«in»`:
  const mixed_integral_lean_cert c_kw = to_lean_mixed_integral(
      "1/(in + 1) + 2*exp(2*in)", "log(in + 1) + exp(2*in)", "mcert_kw_in",
      expr::symbol("in"));
  ASSERT_TRUE(c_kw.eligible) << c_kw.reject_reason;
  EXPECT_NE(c_kw.lean_theorem_block.find("(«in» : ℝ)"), std::string::npos);
}

TEST(MixedIntegralLeanCert, FailsClosedOnAdversarialAndFalseInputs) {
  // 1. Zero denominators (literal & algebraic):
  EXPECT_FALSE(
      to_lean_mixed_integral("1/0 + exp(x)", "exp(x)", "bad_div0", x).eligible);
  EXPECT_FALSE(
      to_lean_mixed_integral("exp(x)/(x - x)", "exp(x)", "bad_alg0", x)
          .eligible);

  // 2. Decimals, radicals, atan, transcendental denominators, nested exp(sin(x)):
  EXPECT_FALSE(
      to_lean_mixed_integral("0.5*exp(x)", "0.5*exp(x)", "bad_dec", x).eligible);
  EXPECT_FALSE(
      to_lean_mixed_integral("sqrt(x) + exp(x)", "exp(x)", "bad_sqrt", x)
          .eligible);
  EXPECT_FALSE(to_lean_mixed_integral("1/(x**2 + 1) + exp(x)",
                                      "atan(x) + exp(x)", "bad_atan", x)
                   .eligible);
  EXPECT_FALSE(
      to_lean_mixed_integral("1/sin(x)", "log(x)", "bad_tden", x).eligible);
  EXPECT_FALSE(
      to_lean_mixed_integral("cos(x)*exp(sin(x))", "exp(sin(x))", "bad_nest", x)
          .eligible);

  // 3. Foreign free symbols & reserved non-finite symbols:
  EXPECT_FALSE(
      to_lean_mixed_integral("exp(x + y)", "exp(x + y)", "bad_sym", x).eligible);
  EXPECT_FALSE(
      to_lean_mixed_integral("exp(I*x)", "exp(I*x)", "bad_imag", x).eligible);

  // 4. Non-squarefree RootSum polynomial R(t) = (t - 1)**2:
  EXPECT_FALSE(to_lean_mixed_integral(
                   "2/(x - 1) + exp(x)",
                   "RootSum(t**2 - 2*t + 1, t, t*log(x - t)) + exp(x)",
                   "bad_nonsqfree", x)
                   .eligible);

  // 5. Perturbed wrong antiderivative coefficients / wrong frequency / missing term:
  EXPECT_FALSE(
      to_lean_mixed_integral("2*exp(2*x)", "2*exp(2*x)", "bad_exp_coeff", x)
          .eligible);
  EXPECT_FALSE(
      to_lean_mixed_integral("cos(3*x)", "sin(2*x)/3", "bad_freq", x).eligible);
  EXPECT_FALSE(to_lean_mixed_integral(
                   "1/(x**5 - x + 1) + exp(x)", "exp(x)", "bad_missing_rs", x)
                   .eligible);
  EXPECT_FALSE(
      to_lean_mixed_integral("exp(x)", "exp(x) + sin(x)", "bad_extra_osc", x)
          .eligible);

  // 6. Invalid theorem names:
  EXPECT_FALSE(
      to_lean_mixed_integral("exp(x)", "exp(x)", "theorem", x).eligible);
  EXPECT_FALSE(to_lean_mixed_integral("exp(x)", "exp(x)", "x", x).eligible);
}

}  // namespace
