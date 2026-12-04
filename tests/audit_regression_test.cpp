/** @file audit_regression_test.cpp Independent audit regression tests
    covering exact arithmetic, symbolic CAS, Lean fencing, search cache
    isolation, numerical/statistics edge cases, and intbirth precision-32. */
#include <ax/core/bigint.hpp>
#include <ax/core/fft.hpp>
#include <ax/core/int256.hpp>
#include <ax/core/nt.hpp>
#include <ax/la/decomp.hpp>
#include <ax/la/mat.hpp>
#include <ax/nn/intbirth_core.hpp>
#include <ax/num/ode.hpp>
#include <ax/num/opt.hpp>
#include <ax/num/quad.hpp>
#include <ax/num/root.hpp>
#include <ax/search/search.hpp>
#include <ax/st/desc.hpp>
#include <ax/st/dist.hpp>
#include <ax/st/htest.hpp>
#include <ax/st/mcmc.hpp>
#include <ax/st/reg.hpp>
#include <ax/st/sf.hpp>
#include <ax/sym/calc.hpp>
#include <ax/sym/expr.hpp>
#include <ax/sym/oracle.hpp>
#include <ax/sym/parse.hpp>
#include <ax/sym/poly.hpp>
#include <ax/sym/print.hpp>
#include <ax/sym/print_lean.hpp>
#include <ax/sym/risch.hpp>
#include <ax/sym/series.hpp>
#include <ax/sym/solve.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

using ax::bigint;
using ax::rational;
using ax::sym::expr;
using ax::sym::parse;

TEST(AuditExact, ExtGcdAndModinvNegativeInputs) {
  auto [g, x, y] = ax::ext_gcd(bigint{-1}, bigint{5});
  EXPECT_EQ(g, bigint{1});
  EXPECT_EQ(bigint{-1} * x + bigint{5} * y, g);

  EXPECT_EQ(ax::modinv(bigint{-1}, bigint{5}), bigint{4});
  EXPECT_EQ(ax::modinv(bigint{-2}, bigint{5}), bigint{2});
  EXPECT_THROW(ax::modinv(bigint{1}, bigint{0}), std::domain_error);
  EXPECT_THROW(ax::modinv(bigint{1}, bigint{-5}), std::domain_error);
  EXPECT_THROW(ax::crt({{bigint{1}, bigint{-3}}, {bigint{2}, bigint{5}}}),
               std::domain_error);
}

TEST(AuditExact, IsPrimeBigintSmallAndPollardRhoLarge) {
  EXPECT_TRUE(ax::is_prime(bigint{2}));
  EXPECT_TRUE(ax::is_prime(bigint{3}));
  EXPECT_FALSE(ax::is_prime(bigint{4}));
  EXPECT_TRUE(ax::is_prime(bigint{5}));

  // Odd composite > 2^63 where mulmod(v, v, n) + c can overflow uint64_t
  const std::uint64_t p = 4294967291ULL;
  const auto fs = ax::factor(p * p);
  ASSERT_EQ(fs.size(), 2u);
  EXPECT_EQ(fs[0], p);
  EXPECT_EQ(fs[1], p);
}

TEST(AuditExact, ModpowNegativeExpAndModOne) {
  EXPECT_THROW(ax::modpow(bigint{3}, bigint{-1}, bigint{7}), std::domain_error);
  EXPECT_EQ(ax::modpow(bigint{5}, bigint{0}, bigint{1}), bigint{0});
}

TEST(AuditExact, NttConvolveValidatesModulusAndSize) {
  EXPECT_THROW(ax::ntt_convolve({1, 2}, {3, 4}, (1ull << 32) + 1),
               std::domain_error);
  // mod = 5 has mod - 1 = 4, which does not divide transform size 8
  EXPECT_THROW(ax::ntt_convolve({1, 1, 1, 1}, {1, 1, 1, 1}, 5),
               std::domain_error);
}

TEST(AuditExact, Int256MinDivisionAndDivByZeroAndNarrow) {
  ax::core::i256 int256_min;
  int256_min.l = {0, 0, 0, 1ull << 63};
  EXPECT_EQ(int256_min / ax::core::i256(1), int256_min);
  EXPECT_THROW((void)(ax::core::i256(5) / ax::core::i256(0)),
               std::domain_error);

  const ax::core::i256 big = ax::core::i256(1) << 100;
  EXPECT_THROW((void)static_cast<long long>(big), std::runtime_error);
}

TEST(AuditSym, RationalPowLlongMinNoUbAndNoWrongFold) {
  const expr x = expr::symbol("x");
  const expr e = parse("2**(-9223372036854775808)");
  EXPECT_FALSE(e.same(expr::num(1)));
  EXPECT_NE(ax::sym::equivalent(e, expr::num(1), x),
            ax::sym::verdict::equivalent);
}

TEST(AuditSym, SeriesPowIntLlongMinNoStackOverflow) {
  const expr x = expr::symbol("x");
  const auto s = ax::sym::series::of_expr(
      parse("(1+x)**(-9223372036854775808)"), x, 3);
  EXPECT_EQ(s.coeff(0), rational(bigint(1)));
}

TEST(AuditSym, PolyRationalRootsLlongMinNoUb) {
  const long long mn = std::numeric_limits<long long>::min();
  // x - mn = 0 has root mn, and x + 1 = 0 has root -1
  ax::sym::poly p({rational(bigint(mn)), rational(bigint(1))});
  const auto roots = p.rational_roots();
  bool found_neg_mn = false;
  for (const auto& r : roots)
    if (r == rational(-bigint(mn))) found_neg_mn = true;
  EXPECT_TRUE(found_neg_mn);
}

TEST(AuditSym, DiffNestedIntegralAndSubsExplicitVar) {
  const expr x = expr::symbol("x");
  const expr d_int = ax::sym::diff(parse("Integral(1, x, y)"), x);
  EXPECT_EQ(ax::sym::equivalent(d_int, parse("Integral(1, y)"), x),
            ax::sym::verdict::equivalent);

  const expr d_subs = ax::sym::diff(parse("Subs(u + x, u, x**2)"), x);
  // d/dx (x^2 + x) = 2x + 1
  EXPECT_EQ(ax::sym::equivalent(
                ax::search::subs_eval_pass(d_subs),
                parse("2*x + 1"), x),
            ax::sym::verdict::equivalent);
}

TEST(AuditSym, PrintRationalPowRoundtrip) {
  const expr x = expr::symbol("x");
  const expr orig = expr::num(rational(bigint(2), bigint(3))).pow(x);
  const std::string s = ax::sym::to_string(orig);
  const expr reparsed = parse(s);
  EXPECT_TRUE(reparsed.same(orig)) << "printed as: " << s;
}

TEST(AuditSym, LeanRawFencedCatchesCaretSpaceAndDecimal) {
  const expr x = expr::symbol("x");
  EXPECT_FALSE(ax::sym::to_lean("x^(1/2)*x^(1/2)", "x", x).eligible);
  EXPECT_FALSE(ax::sym::to_lean("x ** (1/2) * x ** (1/2)", "x", x).eligible);
  EXPECT_FALSE(ax::sym::to_lean("x**0.5 * x**0.5", "x", x).eligible);
}

TEST(AuditSearch, RuleCacheIsolatedAcrossTemporaryRuleSets) {
  const expr root = parse("Integral(sin(x), x)");
  for (int i = 0; i < 20; ++i) {
    ax::search::rule_set r1;
    r1.integral.push_back(
        {"r_custom", [](const expr&) { return std::vector<expr>{}; }});
    ax::search::rule_set r2;
    r2.integral.push_back(
        {"r_other", [](const expr&) { return std::vector<expr>{parse("-cos(x)")}; }});
    const auto s1 = ax::search::successors(ax::search::state{root}, r1, {});
    const auto s2 = ax::search::successors(ax::search::state{root}, r2, {});
    EXPECT_TRUE(s1.empty());
    EXPECT_EQ(s2.size(), 1u);
  }
}

TEST(AuditNumStats, KsTestNearPerfectFitNotZero) {
  std::vector<double> u(1000);
  for (std::size_t i = 0; i < u.size(); ++i)
    u[i] = (static_cast<double>(i) + 0.5) / static_cast<double>(u.size());
  const auto res = ax::st::ks_test(u, [](double x) {
    return std::clamp(x, 0.0, 1.0);
  });
  EXPECT_GT(res.p_value, 0.99);
}

TEST(AuditNumStats, IntegrateTsReversedLimitsAndBisectAndBfgsNan) {
  const auto q = ax::num::integrate_ts([](double x) { return x; }, 1.0, 0.0);
  EXPECT_NEAR(q.value, -0.5, 1e-10);

  const auto r = ax::num::bisect([](double x) { return x - 0.5; }, 2.0, 0.0);
  EXPECT_TRUE(r.converged);
  EXPECT_NEAR(r.x, 0.5, 1e-9);

  const auto b = ax::num::bfgs(
      [](const ax::la::vec&) { return std::numeric_limits<double>::quiet_NaN(); },
      [](const ax::la::vec&) {
        return ax::la::vec({std::numeric_limits<double>::quiet_NaN()});
      },
      ax::la::vec({1.0}), 1e-6, 5);
  EXPECT_FALSE(b.converged);
}

TEST(AuditNumStats, SpecialFuncsLargeAndNanAndFDistAndApproxEqual) {
  EXPECT_DOUBLE_EQ(ax::st::sf::erf(1e200), 1.0);
  EXPECT_DOUBLE_EQ(ax::st::sf::erf(-1e200), -1.0);
  EXPECT_DOUBLE_EQ(ax::st::sf::erfc(1e200), 0.0);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(ax::st::sf::gamma_p(1.0, nan), std::domain_error);
  EXPECT_THROW(ax::st::sf::beta_inc(1.0, 1.0, nan), std::domain_error);

  const ax::st::f_dist fd(1.0, 0.1);
  EXPECT_TRUE(std::isfinite(fd.cdf(1e308)));
  EXPECT_NEAR(fd.cdf(1e308), 1.0, 1e-6);

  EXPECT_FALSE(ax::la::approx_equal(ax::la::vec({nan}), ax::la::vec({0.0}), 1e-9));
}

TEST(AuditNN, IsqrtNewtonNearInt64MaxNoUb) {
  const std::int64_t x = std::numeric_limits<std::int64_t>::max();
  const std::int64_t r = ax::nn::ib::core::isqrt_newton(x);
  EXPECT_EQ(r, 3037000499LL);
}

TEST(AuditLean, RawAstPreservesDivisionAndHypothesisForXDivX) {
  const expr x = expr::symbol("x");
  const auto c = ax::sym::to_lean("x/x", "1", x);
  ASSERT_TRUE(c.eligible);
  EXPECT_FALSE(c.reflexive);
  EXPECT_NE(c.statement.find("(h1 : x ≠ 0)"), std::string::npos) << c.statement;
  EXPECT_NE(c.statement.find("x/x = 1"), std::string::npos) << c.statement;
  EXPECT_EQ(c.statement.find("by rfl"), std::string::npos) << c.statement;
}

TEST(AuditLean, ZeroDivZeroRejectedAndKeywordsEscapedAndHypNoCollision) {
  const expr x = expr::symbol("x");
  EXPECT_FALSE(ax::sym::to_lean("0/0", "0", x).eligible);
  EXPECT_FALSE(ax::sym::to_lean("1/0", "1/0", x).eligible);

  const auto kw = ax::sym::to_lean("in + 1", "1 + in", x);
  ASSERT_TRUE(kw.eligible);
  EXPECT_NE(kw.statement.find("«in»"), std::string::npos) << kw.statement;

  const auto hc = ax::sym::to_lean("h1/x", "h1/x", x);
  ASSERT_TRUE(hc.eligible);
  EXPECT_NE(hc.statement.find("(hd1 : x ≠ 0)"), std::string::npos)
      << hc.statement;
}

TEST(AuditSym, ZeroDivZeroDoesNotFoldToZeroAndEvenNumFracPowSound) {
  const expr x = expr::symbol("x");
  const expr z = parse("0/0");
  EXPECT_FALSE(z.same(expr::num(0)));
  EXPECT_NE(ax::sym::equivalent(z, expr::num(0), x),
            ax::sym::verdict::equivalent);

  // Over reals at x = -1: ((-1)^(2/3))^(3/2) = 1 != -1 = x.
  const expr p = parse("(x**(2/3))**(3/2)");
  EXPECT_FALSE(p.same(x));
}

TEST(AuditSym, OracleCancellationGuardNoFalseNotEquivalent) {
  const expr x = expr::symbol("x");
  const expr a = parse("sin(x + 1000000000)");
  const expr b = parse("sin(1000000000)*cos(x) + cos(1000000000)*sin(x)");
  EXPECT_NE(ax::sym::equivalent(a, b, x), ax::sym::verdict::not_equivalent);
  // Genuine inequality still returns NOT_EQUIVALENT:
  EXPECT_EQ(ax::sym::equivalent(parse("sin(x)"), parse("cos(x)"), x),
            ax::sym::verdict::not_equivalent);
}

TEST(AuditSym, HugeRationalToDoubleAndParseDepthAndSolveSymbolicZeroPivot) {
  const std::string big = "1" + std::string(400, '0');
  const rational q(bigint(big), bigint(big) + bigint(1));
  const double v = expr::num(q).eval({});
  EXPECT_NEAR(v, 1.0, 1e-12);

  std::string deep(300, '(');
  deep += "x";
  deep += std::string(300, ')');
  EXPECT_THROW((void)parse(deep), ax::sym::parse_error);

  // Unexpanded zero pivot (x+1)^2 - x^2 - 2*x - 1 must be detected as singular.
  const expr zero_unexp = parse("(x + 1)**2 - x**2 - 2*x - 1");
  EXPECT_THROW(
      (void)ax::sym::solve_linear_system({{zero_unexp}}, {expr::num(1)}),
      std::domain_error);
}

TEST(AuditSearch, RuleCacheIsolatedForSameRuleNameAcrossRuleSets) {
  const expr root = parse("Integral(sin(x), x)");
  ax::search::rule_set r1;
  r1.integral.push_back(
      {"r_same", [](const expr&) { return std::vector<expr>{}; }});
  ax::search::rule_set r2;
  r2.integral.push_back(
      {"r_same", [](const expr&) { return std::vector<expr>{parse("-cos(x)")}; }});
  const auto s1 = ax::search::successors(ax::search::state{root}, r1, {});
  const auto s2 = ax::search::successors(ax::search::state{root}, r2, {});
  EXPECT_TRUE(s1.empty());
  EXPECT_EQ(s2.size(), 1u);
}

TEST(AuditNumStats, OdeEmptyAndBackwardAndCholeskyNan) {
  auto f = [](double, const ax::la::vec& y) { return y; };
  EXPECT_THROW((void)ax::num::solve_ivp(f, 0.0, 1.0, ax::la::vec(0)),
               std::invalid_argument);
  EXPECT_THROW((void)ax::num::solve_ivp(f, 1.0, 0.0, ax::la::vec({1.0})),
               std::invalid_argument);

  const double nan = std::numeric_limits<double>::quiet_NaN();
  ax::la::mat m(2, 2);
  m(0, 0) = nan;
  m(1, 1) = 1.0;
  EXPECT_THROW((void)ax::la::cholesky(m), std::domain_error);
  ax::la::mat rect(2, 3);
  EXPECT_THROW((void)ax::la::cholesky_solve(rect, ax::la::vec({1.0, 1.0})),
               std::invalid_argument);
}

TEST(AuditLean, UninterpretedFnCongruenceAndUnsoundMergeStaysOpaque) {
  const expr x = expr::symbol("x");
  const auto c = ax::sym::to_lean(
      "sin(log(3*x + 4*x**2 + 3))", "sin(log(4*x**2 + 3*x + 3))", x);
  ASSERT_TRUE(c.eligible);
  EXPECT_FALSE(c.reflexive);
  EXPECT_EQ(c.tactic, "ring_nf");
  EXPECT_NE(c.statement.find("(fn_sin : ℝ → ℝ)"), std::string::npos)
      << c.statement;
  EXPECT_NE(c.statement.find("(fn_log : ℝ → ℝ)"), std::string::npos)
      << c.statement;

  // Unsound radical argument must NOT lift to uninterpreted congruence:
  const auto u = ax::sym::to_lean("sin(sqrt(x)*sqrt(x))", "sin(x)", x);
  ASSERT_TRUE(u.eligible);
  EXPECT_EQ(u.atoms.size(), 2u);
  EXPECT_EQ(u.statement.find("fn_sin"), std::string::npos) << u.statement;

  // Literal zero denominator inside opaque fn is rejected:
  EXPECT_FALSE(ax::sym::to_lean("sin(1/0)", "sin(1/0)", x).eligible);
}

TEST(AuditNumStats, GlmFinalFisherAndBoundaryPdfsAndFastDiscQuantile) {
  ax::la::mat X(4, 1);
  X(0, 0) = -2.0;
  X(1, 0) = -1.0;
  X(2, 0) = 1.0;
  X(3, 0) = 2.0;
  const ax::la::vec y({0.0, 0.0, 1.0, 1.0});
  EXPECT_THROW((void)ax::st::glm_fit(X, y, ax::st::glm_family::logistic, true, 0),
               std::invalid_argument);
  const auto r1 =
      ax::st::glm_fit(X, y, ax::st::glm_family::logistic, true, 1, 1e-9);
  // At beta_0 = 0, logistic deviance on n=4 is 4*ln(2) ≈ 2.7725887; after 1
  // IRLS step, deviance at beta_1 must be strictly smaller than 4*ln(2).
  EXPECT_LT(r1.deviance, 4.0 * std::log(2.0) - 0.5);

  EXPECT_TRUE(std::isinf(ax::st::chi2_dist(1.0).pdf(0.0)));
  EXPECT_DOUBLE_EQ(ax::st::f_dist(2.0, 5.0).pdf(0.0), 1.0);
  EXPECT_DOUBLE_EQ(ax::st::gamma_dist(1.0, 2.0).pdf(0.0), 0.5);
  EXPECT_DOUBLE_EQ(ax::st::beta_dist(1.0, 3.0).pdf(0.0), 3.0);
  EXPECT_DOUBLE_EQ(ax::st::beta_dist(2.0, 1.0).pdf(1.0), 2.0);

  const int q = ax::st::poisson_dist(1e8).quantile(0.5);
  EXPECT_NEAR(static_cast<double>(q), 1e8, 50.0);
}

TEST(AuditSym, RischDegreeCapAndParseAxp3Overflow) {
  const expr hi = parse("Integral(x**500 * exp(x), x)");
  EXPECT_FALSE(ax::sym::risch_certify(hi).dead);

  // Crafted AXP3 with 2 dimensions of 2^33 (product wraps uint64_t to 0 if unchecked).
  std::string blob("AXP3", 4);
  const std::uint32_t cnt = 1;
  blob.append(reinterpret_cast<const char*>(&cnt), 4);
  const std::uint16_t nl = 1;
  blob.append(reinterpret_cast<const char*>(&nl), 2);
  blob.push_back('w');
  blob.push_back(static_cast<char>(2));  // nd = 2
  const std::uint64_t huge_dim = 1ULL << 33;
  blob.append(reinterpret_cast<const char*>(&huge_dim), 8);
  blob.append(reinterpret_cast<const char*>(&huge_dim), 8);
  EXPECT_THROW((void)ax::nn::ib::core::parse_axp3(blob), std::runtime_error);
}

TEST(AuditExactness20261203, BrentUnderflowAndNanBisectOverflowHouseholderScaleAndQuantileNan) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  // 1) brent: fa * fb underflows to 0.0 when fa = fb = 1e-200 (same sign!); must reject.
  EXPECT_THROW((void)ax::num::brent([](double) { return 1e-200; }, 0.0, 1.0),
               std::invalid_argument);
  EXPECT_THROW((void)ax::num::brent([nan](double) { return nan; }, 0.0, 1.0),
               std::invalid_argument);
  // newton: non-finite derivative must throw rather than step = 0 -> converged = true.
  EXPECT_THROW(
      (void)ax::num::newton([](double) { return 1.0; },
                            [](double) { return std::numeric_limits<double>::infinity(); },
                            0.0),
      std::runtime_error);
  // bisect: midpoint near DBL_MAX must not overflow a + b.
  const auto br = ax::num::bisect([](double z) { return z - 1.2e308; },
                                  1.0e308, 1.5e308, 1e295, 80);
  EXPECT_TRUE(br.converged);
  EXPECT_NEAR(br.x / 1e308, 1.2, 1e-6);

  // 2) householder QR / lstsq at extreme 1e160 and 1e-160 scales (no norm^2 overflow/underflow).
  for (const double scale : {1e160, 1e-160}) {
    ax::la::mat A(3, 2);
    A(0, 0) = 3.0 * scale; A(0, 1) = 1.0 * scale;
    A(1, 0) = 4.0 * scale; A(1, 1) = 2.0 * scale;
    A(2, 0) = 0.0;         A(2, 1) = 1.0 * scale;
    ax::la::vec b({5.0 * scale, 8.0 * scale, 2.0 * scale});
    const ax::la::vec sol = ax::la::lstsq(A, b);
    EXPECT_TRUE(std::isfinite(sol[0]) && std::isfinite(sol[1]));
    EXPECT_NEAR(sol[0], 1.0, 1e-10);
    EXPECT_NEAR(sol[1], 2.0, 1e-10);
  }

  // 3) quantile / moments / correlation NaN & zero-variance safety.
  EXPECT_THROW((void)ax::st::quantile({1.0, nan, 3.0}, 0.5), std::invalid_argument);
  ax::st::moments mom;
  EXPECT_THROW(mom.push(nan), std::invalid_argument);
  ax::la::mat zcol(3, 2);
  zcol(0, 0) = 1.0; zcol(1, 0) = 1.0; zcol(2, 0) = 1.0;
  zcol(0, 1) = 1.0; zcol(1, 1) = 2.0; zcol(2, 1) = 3.0;
  EXPECT_THROW((void)ax::st::correlation(zcol), std::domain_error);

  // 4) poly::rational_roots content normalization on >64-bit scaled integer polynomial.
  const expr x = expr::symbol("x");
  const bigint huge("1000000000000000000000000000000");  // 10^30 > 2^64
  const ax::sym::poly scaled =
      ax::sym::poly({rational(huge)}) *
      ax::sym::poly({rational(bigint(-3)), rational(bigint(1))}) *
      ax::sym::poly({rational(bigint(5)), rational(bigint(2))});
  const auto rts = scaled.rational_roots();
  ASSERT_EQ(rts.size(), 2u);
}

}  // namespace
