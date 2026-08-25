/** Structured ActionProgram surface (Tranche A) regressions —
    docs/specs/2026-08-25-mathcyber-action-abi.md, bars BAR-AGREE,
    BAR-REPLAY, BAR-SEMANTIC. BAR-LEGACY is the rest of the suite plus
    the byte-parity check here. */
#include <ax/search/action.hpp>
#include <ax/search/search.hpp>

#include <ax/sym/calc.hpp>
#include <ax/sym/count_ops.hpp>
#include <ax/sym/parse.hpp>
#include <ax/sym/print_sstr.hpp>

#include <gtest/gtest.h>

#include <set>
#include <string>
#include <vector>

namespace {

using ax::search::action_program;
using ax::search::action_record;
using ax::search::apply_program;
using ax::search::default_rules;
using ax::search::param_kind;
using ax::search::preorder_sites;
using ax::search::site_kind;
using ax::search::state;
using ax::search::structured_successors;
using ax::search::successor_options;
using ax::search::successors;
using ax::sym::expr;
using ax::sym::parse;
using ax::sym::to_sstr;

const expr x = expr::symbol("x");

std::set<std::string> child_set_legacy(const expr& e, bool macros) {
  successor_options opt;
  opt.use_macros = macros;
  std::set<std::string> out;
  for (const auto& [r, ch] : successors(state{e}, default_rules(), opt))
    out.insert(to_sstr(ch.e));
  return out;
}

std::vector<action_record> records(const expr& e, bool macros = true) {
  successor_options opt;
  opt.use_macros = macros;
  return structured_successors(state{e}, default_rules(), opt);
}

std::set<std::string> child_set_structured(const expr& e, bool macros) {
  std::set<std::string> out;
  for (const auto& rec : records(e, macros)) out.insert(to_sstr(rec.child.e));
  return out;
}

const std::vector<std::string> kBattery = {
    "Integral(x*cos(x), x)",
    "Integral(2*x*exp(x**2), x)",
    "Derivative(x**2*sin(x), x)",
    "Derivative(sin(x**2), x) + Derivative(sin(x**2), x)*cos(x)",
    "Integral(sin(x) + 2*x*cos(x**2), x)",
    "Integral(x*log(x)*sin(3*x), x)",
    "Integral(x**2, x) + Derivative(x**3, x)",
    "x + 1",
};

// BAR-AGREE: distinct child set identical to legacy successors()
TEST(ActionABI, ChildSetAgreesWithLegacy) {
  for (const auto& s : kBattery) {
    const expr e = parse(s);
    for (bool macros : {false, true}) {
      EXPECT_EQ(child_set_legacy(e, macros), child_set_structured(e, macros))
          << s << " macros=" << macros;
    }
  }
}

// BAR-REPLAY: every record's program decodes back to its child,
// deterministically across repeated enumeration
TEST(ActionABI, ProgramReplayDeterministic) {
  for (const auto& s : kBattery) {
    const expr e = parse(s);
    const auto recs = records(e);
    const auto recs2 = records(e);
    ASSERT_EQ(recs.size(), recs2.size()) << s;
    for (std::size_t i = 0; i < recs.size(); ++i) {
      EXPECT_TRUE(recs[i].program == recs2[i].program) << s;
      EXPECT_TRUE(recs[i].child.e.same(recs2[i].child.e)) << s;
      const auto matches =
          apply_program(state{e}, recs[i].program, default_rules());
      bool found = false;
      for (const auto& m : matches) found = found || m.e.same(recs[i].child.e);
      EXPECT_TRUE(found) << s << " program not replaying its own child";
    }
  }
}

// i_parts semantic u-choice: eligible ordinals skip du==0 factors and
// the decoded child is exactly the frozen-law formula for that factor
TEST(ActionABI, IPartsUChoiceSemantic) {
  const expr e = parse("Integral(2*x*cos(x), x)");
  const expr f = e.args()[0];  // 2*x*cos(x), canonical Mul
  ASSERT_TRUE(f.is_mul());
  // expected children per eligible (du != 0) factor, stored order
  std::vector<expr> expected;
  for (std::size_t i = 0; i < f.args().size(); ++i) {
    const expr u = f.args()[i];
    const expr du = ax::sym::diff(u, x);
    if (du.is_num() && du.value() == ax::rational{}) continue;  // 2 skipped
    expr dv = expr::num(1);
    for (std::size_t j = 0; j < f.args().size(); ++j)
      if (j != i) dv = dv * f.args()[j];
    const expr v = expr::integral(dv, x);
    expected.push_back(u * v - expr::integral(v * du, x));
  }
  ASSERT_EQ(expected.size(), 2u);  // x and cos(x); the constant 2 is not u
  for (std::size_t uc = 0; uc < expected.size(); ++uc) {
    bool found = false;
    for (const auto& rec : records(e)) {
      if (rec.program.rule != "i_parts") continue;
      if (rec.program.pk != param_kind::u_choice) continue;
      if (rec.program.param_index != static_cast<long long>(uc)) continue;
      found = found || rec.child.e.same(expected[uc]);
    }
    EXPECT_TRUE(found) << "u_choice " << uc;
  }
  // no u_choice ordinal beyond the eligible count in the single loop
  for (const auto& rec : records(e))
    if (rec.program.rule == "i_parts" &&
        rec.program.pk == param_kind::u_choice)
      EXPECT_LT(rec.program.param_index, 2);
}

// i_unprod semantic term-index: the attacked additive term's stored
// ordinal, never a child-key artifact
TEST(ActionABI, IUnprodTermIndexSemantic) {
  const expr e = parse("Integral(sin(x) + 2*x*cos(x**2), x)");
  const expr f = e.args()[0];
  ASSERT_TRUE(f.is_add());
  // locate the stored ordinal of each term
  long long ord_sin = -1, ord_prod = -1;
  for (std::size_t i = 0; i < f.args().size(); ++i) {
    if (f.args()[i].same(parse("sin(x)"))) ord_sin = i;
    if (f.args()[i].same(parse("2*x*cos(x**2)"))) ord_prod = i;
  }
  ASSERT_GE(ord_sin, 0);
  ASSERT_GE(ord_prod, 0);
  bool saw_unprod = false;
  for (const auto& rec : records(e)) {
    if (rec.program.rule != "i_unprod") continue;
    saw_unprod = true;
    ASSERT_EQ(rec.program.pk, param_kind::term_index);
    // family-1 hit on cos(x**2) inside the product term attributes to
    // ord_prod; a sin(x) attack attributes to ord_sin — either way the
    // index must be one of the two stored ordinals
    EXPECT_TRUE(rec.program.param_index == ord_sin ||
                rec.program.param_index == ord_prod);
    // and A = sin(x**2) (+ residual integral) can only come from the
    // product term
    if (to_sstr(rec.child.e).find("sin(x**2)") != std::string::npos)
      EXPECT_EQ(rec.program.param_index, ord_prod);
  }
  EXPECT_TRUE(saw_unprod);
}

// duplicate/value-level operator sites: structurally identical carriers
// are ONE site
TEST(ActionABI, ValueLevelDuplicateSites) {
  const expr e =
      parse("Derivative(sin(x**2), x) + Derivative(sin(x**2), x)*cos(x)");
  EXPECT_EQ(preorder_sites(e, "Derivative").size(), 1u);
  for (const auto& rec : records(e))
    if (rec.program.kind == site_kind::Derivative)
      EXPECT_EQ(rec.program.site_ordinal, 0);
}

// first-preorder ordinal deliberately differs from the legacy
// count_ops-ascending sorted_atoms order: a nested Integral is
// preorder-later but count_ops-smaller than its enclosing site
TEST(ActionABI, PreorderOrdinalIsNotCountOpsOrder) {
  const expr e = parse("Integral(x*Integral(sin(x), x), x)");
  const auto sites = preorder_sites(e, "Integral");
  ASSERT_EQ(sites.size(), 2u);
  EXPECT_TRUE(sites[0].same(e));  // outer first in preorder
  EXPECT_TRUE(sites[1].same(parse("Integral(sin(x), x)")));
  // legacy order is the reverse (inner has fewer ops)
  EXPECT_LT(ax::sym::count_ops(sites[1]), ax::sym::count_ops(sites[0]));
}

// nested multi-limit Integral peel stays rule semantics and the
// structured child set still equals legacy (natively constructed only:
// the house corpus leg is vacuous/fenced)
TEST(ActionABI, NestedIntegralPeelParity) {
  const expr y = expr::symbol("y");
  const expr nested =
      expr::fn("Integral", {parse("x**2"), x, y});  // Integral(x**2, x, y)
  const expr e = nested;
  EXPECT_EQ(child_set_legacy(e, true), child_set_structured(e, true));
  for (const auto& rec : records(e))
    if (rec.program.kind == site_kind::Integral)
      EXPECT_EQ(rec.program.site_ordinal, 0);
}

// BAR-LEGACY byte parity: legacy successors() output (names + children,
// in order) is identical whether or not the structured surface was just
// exercised on the same thread (the trace must never leak)
TEST(ActionABI, LegacyByteParityWithSurfaceLinked) {
  const expr e = parse("Integral(x*cos(x), x)");
  const auto before = successors(state{e}, default_rules(), {});
  (void)records(e);  // exercise the structured layer (arms + disarms)
  const auto after = successors(state{e}, default_rules(), {});
  ASSERT_EQ(before.size(), after.size());
  for (std::size_t i = 0; i < before.size(); ++i) {
    EXPECT_EQ(before[i].first, after[i].first);
    EXPECT_TRUE(before[i].second.e.same(after[i].second.e));
  }
}

}  // namespace
