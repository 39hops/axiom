/** @file audit_regression_test.cpp Independent audit regression tests
    covering exact arithmetic, symbolic CAS, Lean fencing, search cache
    isolation, numerical/statistics edge cases, and intbirth precision-32. */
#include <ax/core/bigint.hpp>
#include <ax/core/fft.hpp>
#include <ax/core/int256.hpp>
#include <ax/core/nt.hpp>
#include <ax/la/mat.hpp>
#include <ax/nn/intbirth_core.hpp>
#include <ax/num/opt.hpp>
#include <ax/num/quad.hpp>
#include <ax/num/root.hpp>
#include <ax/search/search.hpp>
#include <ax/st/dist.hpp>
#include <ax/st/htest.hpp>
#include <ax/st/mcmc.hpp>
#include <ax/st/sf.hpp>
#include <ax/sym/calc.hpp>
#include <ax/sym/expr.hpp>
#include <ax/sym/oracle.hpp>
#include <ax/sym/parse.hpp>
#include <ax/sym/poly.hpp>
#include <ax/sym/print.hpp>
#include <ax/sym/print_lean.hpp>
#include <ax/sym/series.hpp>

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

}  // namespace
