#include <ax/sym/calc.hpp>
#include <ax/sym/math_ir.hpp>
#include <ax/sym/oracle.hpp>
#include <ax/sym/parse.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <string>
#include <vector>

namespace ax::sym {
namespace {

TEST(MathIRTest, TanhSinhCoshParseEvalAndDiff) {
  const expr x = expr::symbol("x");
  const expr f = parse("cos(pi * tanh(6 * x / 5))");
  const double v = f.eval({{"x", 0.5}, {"pi", std::numbers::pi}});
  const double expected = std::cos(std::numbers::pi * std::tanh(0.6));
  EXPECT_NEAR(v, expected, 1e-13);

  const expr df = diff(f, x);
  const double dv = df.eval({{"x", 0.5}, {"pi", std::numbers::pi}});
  const double th = std::tanh(0.6);
  const double expected_dv =
      -std::sin(std::numbers::pi * th) * std::numbers::pi * (1.0 - th * th) * 1.2;
  EXPECT_NEAR(dv, expected_dv, 1e-12);

  const expr sh = parse("cosh(x)^2 - sinh(x)^2");
  EXPECT_NEAR(sh.eval({{"x", 1.3}}), 1.0, 1e-12);
  EXPECT_EQ(equivalent(diff(parse("sinh(2*x)"), x), parse("2*cosh(2*x)"), x),
            verdict::equivalent);
}

TEST(MathIRTest, MultiOutputDagCSEAndBinaryRoundTrip) {
  const std::vector<std::string> raw = {
      "sin(x*x + y*y)",
      "cos(x*x + y*y)",
      "exp(-(x*x + y*y))",
  };
  const math_ir_program prog = lower_raw_strings_to_math_ir(raw, {"x", "y"});
  // Unshared tree ops: (2 mul + 1 add + 1 sin) + (2 mul + 1 add + 1 cos) + (2 mul + 1 add + 1 neg + 1 exp) = 13
  // Shared DAG ops: x*x, y*y, r2=add, sin(r2), cos(r2), -r2, exp(-r2) = 7!
  EXPECT_EQ(prog.tree_op_count, 13U);
  EXPECT_EQ(prog.dag_op_count, 7U);
  EXPECT_LT(prog.dag_op_count, prog.tree_op_count);

  const std::string blob = serialize_math_ir(prog);
  const math_ir_program dec = deserialize_math_ir(blob);
  EXPECT_EQ(dec.input_vars, prog.input_vars);
  EXPECT_EQ(dec.dag_op_count, prog.dag_op_count);
  EXPECT_EQ(dec.tree_op_count, prog.tree_op_count);

  const auto r1 = eval_math_ir_double(prog, {0.6, 0.8});
  const auto r2 = eval_math_ir_double(dec, {0.6, 0.8});
  ASSERT_EQ(r1.status, math_ir_status::ok);
  ASSERT_EQ(r2.status, math_ir_status::ok);
  ASSERT_EQ(r1.values.size(), 3U);
  EXPECT_DOUBLE_EQ(r1.values[0], r2.values[0]);
  EXPECT_NEAR(r1.values[0], std::sin(1.0), 1e-14);
  EXPECT_NEAR(r1.values[1], std::cos(1.0), 1e-14);
  EXPECT_NEAR(r1.values[2], std::exp(-1.0), 1e-14);

  // Flip one byte -> CRC-32 must fail closed!
  std::string corrupted = blob;
  corrupted[10] ^= 0x01;
  EXPECT_THROW(deserialize_math_ir(corrupted), std::invalid_argument);
}

TEST(MathIRTest, SixExecutionContractsFailClosedOverflowAndPoles) {
  auto make_sq = [](int depth_L) {
    std::string s = "x";
    for (int i = 0; i < depth_L; ++i) s = "(" + s + "*" + s + ")";
    return s;
  };
  // Repeated squaring: x -> x^2 -> x^4 -> ... -> x^64 (6 multiplications vs 63 in flat tree!)
  const math_ir_program sq6 = lower_raw_strings_to_math_ir({make_sq(6)}, {"x"});
  EXPECT_EQ(sq6.tree_op_count, 63U);
  EXPECT_EQ(sq6.dag_op_count, 6U);

  // At x = 2: 2^64 overflows signed int64_t, while exact rational succeeds!
  const auto i_res2 = eval_math_ir_int64(sq6, {2});
  EXPECT_EQ(i_res2.status, math_ir_status::int64_overflow);

  // At x = 3: 3^64 = 3433683820292512484657849089281 exact in rational!
  const auto q_res3 = eval_math_ir_rational(sq6, {rational(bigint(3))});
  ASSERT_EQ(q_res3.status, math_ir_status::ok);
  EXPECT_EQ(q_res3.values[0].to_string(), "3433683820292512484657849089281");

  // At x = 3 for x^16 (4 squarings): fits in int64_t (43,046,721)
  const math_ir_program sq4 = lower_raw_strings_to_math_ir({make_sq(4)}, {"x"});
  EXPECT_EQ(sq4.tree_op_count, 15U);
  EXPECT_EQ(sq4.dag_op_count, 4U);
  const auto i_res_ok = eval_math_ir_int64(sq4, {3});
  ASSERT_EQ(i_res_ok.status, math_ir_status::ok);
  EXPECT_EQ(i_res_ok.values[0], 43046721LL);

  // Pole & domain checks:
  const math_ir_program rat_pole =
      lower_raw_strings_to_math_ir({"(x^2 - 1) / (x - 1)"}, {"x"});
  EXPECT_EQ(eval_math_ir_rational(rat_pole, {rational(bigint(1))}).status,
            math_ir_status::div_by_zero);
  const auto q_ok =
      eval_math_ir_rational(rat_pole, {rational(bigint(7), bigint(3))});
  ASSERT_EQ(q_ok.status, math_ir_status::ok);
  EXPECT_EQ(q_ok.values[0], rational(bigint(10), bigint(3)));

  const math_ir_program log_ir = lower_raw_strings_to_math_ir({"log(x)"}, {"x"});
  EXPECT_EQ(eval_math_ir_int64(log_ir, {2}).status,
            math_ir_status::non_integer_op);
  EXPECT_EQ(eval_math_ir_rational(log_ir, {rational(bigint(2))}).status,
            math_ir_status::non_rational_op);
  EXPECT_EQ(eval_math_ir_double(log_ir, {-0.5}).status,
            math_ir_status::domain_error);
}

TEST(MathIRTest, DomainAwareFunctionalEquivalenceClassification) {
  const auto exact_mv = classify_functional_equivalence(
      "(x + y)^2", "x^2 + 2*x*y + y^2", {"x", "y"});
  EXPECT_EQ(exact_mv.classification, "EXACT_IDENTITY");
  EXPECT_TRUE(exact_mv.extra_conditions_required.empty());

  const auto cond_pole = classify_functional_equivalence(
      "(x^2 - 1) / (x - 1)", "x + 1", {"x"});
  EXPECT_EQ(cond_pole.classification, "CONDITIONAL_IDENTITY");
  EXPECT_FALSE(cond_pole.extra_conditions_required.empty());

  const auto cond_sqrt = classify_functional_equivalence(
      "(sqrt(x))^2", "x", {"x"});
  EXPECT_EQ(cond_sqrt.classification, "CONDITIONAL_IDENTITY");

  const auto wrong_sqrt = classify_functional_equivalence(
      "sqrt(x^2)", "x", {"x"});
  EXPECT_EQ(wrong_sqrt.classification, "NOT_EQUIVALENT");
  EXPECT_GT(wrong_sqrt.witness_abs_diff, 0.5);

  const auto adv_grid = classify_functional_equivalence(
      "x^2 + 1", "x^2 + 1 + x*(x - 1)*(x + 1)", {"x"});
  EXPECT_EQ(adv_grid.classification, "NOT_EQUIVALENT");

  const auto pyth_trig = classify_functional_equivalence(
      "sin(x)^2 + cos(x)^2", "1", {"x"});
  EXPECT_EQ(pyth_trig.classification, "UNRESOLVED");
}

}  // namespace
}  // namespace ax::sym
