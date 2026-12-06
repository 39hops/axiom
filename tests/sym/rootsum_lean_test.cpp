#include <ax/sym/print_lean.hpp>

#include <ax/sym/expr.hpp>
#include <ax/sym/integrate.hpp>
#include <ax/sym/parse.hpp>
#include <ax/sym/print_sstr.hpp>

#include <gtest/gtest.h>

#include <string>
#include <utility>
#include <vector>

namespace {

using ax::sym::expr;
using ax::sym::integrate_rational_complete;
using ax::sym::lean_rootsum_trace_prelude;
using ax::sym::parse;
using ax::sym::rootsum_lean_cert;
using ax::sym::to_lean_rootsum;
using ax::sym::to_sstr;

const expr x = expr::symbol("x");

TEST(RootSumLeanCert, PreludeHasZeroSorryAndNoNativeDecide) {
  const std::string pre = lean_rootsum_trace_prelude();
  EXPECT_EQ(pre.find("sorry"), std::string::npos);
  EXPECT_EQ(pre.find("native_decide"), std::string::npos);
  EXPECT_NE(pre.find("theorem evalPolyZ_add"), std::string::npos);
  EXPECT_NE(pre.find("theorem evalPolyZ_mul"), std::string::npos);
  EXPECT_NE(pre.find("def scaledCompanionTracePolyXZ"), std::string::npos);
}

TEST(RootSumLeanCert, EmitsAllTwelveCorpusIntegralsPlusExtraIrreducibleS5) {
  const std::vector<std::pair<std::string, std::string>> cases = {
      {"cubic_x3_x_1", "1/(x**3 + x + 1)"},
      {"cubic_num_x", "x/(x**3 + x + 1)"},
      {"cubic_num_quad", "(2*x**2 + 3*x + 1)/(x**3 + x + 1)"},
      {"cubic_shifted", "1/(x**3 - 2*x - 2)"},
      {"quartic_irred_S4", "1/(x**4 + x + 1)"},
      {"quartic_num_x2", "(x**2 + 1)/(x**4 + x + 1)"},
      {"quintic_reducible_x5_x_1", "1/(x**5 + x + 1)"},
      {"quintic_reducible_x3", "x**3/(x**5 + x + 1)"},
      {"quintic_irred_S5_1", "1/(x**5 - x + 1)"},
      {"d5_two_cubics_split",
       "(3*x**5 + 2*x**3 + 4*x**2 + x + 2)/((x**3 + x + 1)*(x**3 + 2*x + 1))"},
      {"hermite_plus_rootsum", "(x**4 + 2*x + 1)/((x + 1)**2*(x**3 + x + 1))"},
      {"sextic_irred_S6", "1/(x**6 + x + 1)"},
      // Additional irreducible S_5 quintic numerator test:
      {"quintic_irred_S5_x2", "x**2/(x**5 - x + 1)"},
  };

  for (const auto& [name, ing_s] : cases) {
    const auto anti_opt = integrate_rational_complete(parse(ing_s), x);
    ASSERT_TRUE(anti_opt.has_value()) << "integration failed on " << name;
    const std::string anti_s = to_sstr(*anti_opt);

    const rootsum_lean_cert cert =
        to_lean_rootsum(ing_s, anti_s, "cert_" + name, x);
    ASSERT_TRUE(cert.eligible)
        << name << " rejected: " << cert.reject_reason;
    EXPECT_TRUE(cert.reject_reason.empty());
    EXPECT_GE(cert.num_rootsum_terms, 1);
    EXPECT_GE(cert.num_obligations, 9);
    EXPECT_GE(cert.domain_conditions.size(), 2u);
    EXPECT_EQ(cert.lean_theorem_block.find("sorry"), std::string::npos);
    EXPECT_EQ(cert.lean_theorem_block.find("native_decide"), std::string::npos);
    EXPECT_NE(cert.lean_theorem_block.find("theorem cert_" + name +
                                           "_poly_and_trace_cert"),
              std::string::npos);
    EXPECT_NE(cert.lean_theorem_block.find("theorem cert_" + name +
                                           "_pointwise_real"),
              std::string::npos);

    // Determinism check: repeated emission is byte-identical.
    const rootsum_lean_cert cert2 =
        to_lean_rootsum(ing_s, anti_s, "cert_" + name, x);
    EXPECT_EQ(cert.lean_theorem_block, cert2.lean_theorem_block);
  }
}

TEST(RootSumLeanCert, HandlesPureHermiteConstantZeroAndPreservesRawXDivX) {
  const rootsum_lean_cert c_herm =
      to_lean_rootsum("1/(x + 1)**2", "-1/(x + 1)", "cert_hermite", x);
  ASSERT_TRUE(c_herm.eligible) << c_herm.reject_reason;
  EXPECT_EQ(c_herm.num_rootsum_terms, 0);
  EXPECT_NE(c_herm.lean_theorem_block.find("hv_0"), std::string::npos);

  const rootsum_lean_cert c_zero = to_lean_rootsum("0", "0", "cert_zero", x);
  ASSERT_TRUE(c_zero.eligible) << c_zero.reject_reason;
  EXPECT_EQ(c_zero.num_rootsum_terms, 0);

  // Removable pole x/x must NOT pre-cancel denominator x in raw AST:
  const rootsum_lean_cert c_xdivx =
      to_lean_rootsum("x/x", "x", "cert_xdivx", x);
  ASSERT_TRUE(c_xdivx.eligible) << c_xdivx.reject_reason;
  EXPECT_NE(c_xdivx.lean_theorem_block.find("(hq_in : ((1 : ℝ) * x) ≠ 0)"),
            std::string::npos);

  // Lean keyword variable `in` is escaped cleanly as `«in»`:
  const rootsum_lean_cert c_kw = to_lean_rootsum(
      "1/(in + 1)", "log(in + 1)", "cert_kw_in", expr::symbol("in"));
  ASSERT_TRUE(c_kw.eligible) << c_kw.reject_reason;
  EXPECT_NE(c_kw.lean_theorem_block.find("(«in» : ℝ)"), std::string::npos);
}

TEST(RootSumLeanCert, FailsClosedOnMalformedUnsupportedAndFalseInputs) {
  // 1. Literal and algebraic zero denominators:
  EXPECT_FALSE(to_lean_rootsum("1/0", "0", "bad_div0", x).eligible);
  EXPECT_FALSE(to_lean_rootsum("0/0", "0", "bad_0div0", x).eligible);
  EXPECT_FALSE(to_lean_rootsum("1/(x - x)", "0", "bad_alg_div0", x).eligible);

  // 2. Decimal literals, radicals, and atan:
  EXPECT_FALSE(to_lean_rootsum("0.5*x", "x**2/4", "bad_dec", x).eligible);
  EXPECT_FALSE(to_lean_rootsum("sqrt(x)", "x", "bad_sqrt", x).eligible);
  EXPECT_FALSE(
      to_lean_rootsum("1/(x**2 + 1)", "atan(x)", "bad_atan", x).eligible);

  // 3. Non-squarefree RootSum polynomial R(t) = (t - 1)^2:
  const rootsum_lean_cert non_sqf = to_lean_rootsum(
      "2/(x - 1)", "RootSum((t - 1)**2, t, t*log(x - t))", "bad_nonsqf", x);
  EXPECT_FALSE(non_sqf.eligible);
  EXPECT_NE(non_sqf.reject_reason.find("squarefree"), std::string::npos);

  // 4. Constant-in-x log argument:
  const rootsum_lean_cert const_log = to_lean_rootsum(
      "0", "RootSum(t**2 + 1, t, t*log(t + 2))", "bad_constlog", x);
  EXPECT_FALSE(const_log.eligible);

  // 5. Non-coprime G(x, t) = (t - 1)*x vs R(t) = t^2 - 1:
  const rootsum_lean_cert non_cop = to_lean_rootsum(
      "1/x", "RootSum(t**2 - 1, t, t*log((t - 1)*x))", "bad_noncop", x);
  EXPECT_FALSE(non_cop.eligible);
  EXPECT_NE(non_cop.reject_reason.find("coprime"), std::string::npos);

  // 6. Wrong antiderivative (d/dx != integrand):
  const auto anti_wrong =
      integrate_rational_complete(parse("x/(x**3 + x + 1)"), x);
  ASSERT_TRUE(anti_wrong.has_value());
  const rootsum_lean_cert wrong_cert = to_lean_rootsum(
      "1/(x**3 + x + 1)", to_sstr(*anti_wrong), "bad_wrong", x);
  EXPECT_FALSE(wrong_cert.eligible);
  EXPECT_NE(wrong_cert.reject_reason.find("match"), std::string::npos);

  // 7. Bound variable collision t == x and foreign free variable y:
  EXPECT_FALSE(
      to_lean_rootsum("1/(x - 1)", "RootSum(x - 1, x, x*log(x - 1))", "bad_tx",
                      x)
          .eligible);
  EXPECT_FALSE(to_lean_rootsum("y", "x*y", "bad_sym", x).eligible);
  EXPECT_FALSE(to_lean_rootsum("1", "x", "theorem", x).eligible);
}

}  // namespace
