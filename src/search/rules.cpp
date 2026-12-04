#include <ax/search/search.hpp>

#include <ax/search/action.hpp>
#include <ax/sym/calc.hpp>
#include <ax/sym/count_ops.hpp>
#include <ax/sym/expand.hpp>
#include <ax/sym/integrate.hpp>
#include <ax/sym/oracle.hpp>

#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

/** Rules tranche 1 (Phase C task 3): line-for-line port of
    llmopt/search/rules.py CORE_RULES + MACRO_RULES and the L1-L4
    integral closers (i_const, i_power, i_sum, i_const_factor, i_table,
    i_usub, i_parts). Candidate enumeration is deterministic in tree
    order (llmopt: matching sympy's chain choice is not required; run
    determinism and oracle-validity are). */

namespace ax::search {

namespace {

using sym::expr;

const expr kU = expr::symbol("u_");  // reserved substitution symbol

bool contains(const expr& e, const expr& target) {
  if (e.same(target)) return true;
  for (const expr& a : e.args())
    if (contains(a, target)) return true;
  return false;
}

/** Structural subtree substitution (sympy .subs(g, U) for our rules). */
expr replace_subtree(const expr& e, const expr& target, const expr& repl) {
  if (e.same(target)) return repl;
  switch (e.k()) {
    case sym::kind::num:
    case sym::kind::sym:
      return e;
    case sym::kind::fn: {
      std::vector<expr> mapped;
      mapped.reserve(e.args().size());
      for (const expr& a : e.args())
        mapped.push_back(replace_subtree(a, target, repl));
      return expr::fn(e.name(), std::move(mapped));
    }
    case sym::kind::add: {
      expr out = expr::num(0);
      for (const expr& t : e.args())
        out = out + replace_subtree(t, target, repl);
      return out;
    }
    case sym::kind::mul: {
      expr out = expr::num(1);
      for (const expr& f : e.args())
        out = out * replace_subtree(f, target, repl);
      return out;
    }
    case sym::kind::pow:
      return replace_subtree(e.args()[0], target, repl)
          .pow(replace_subtree(e.args()[1], target, repl));
  }
  return e;
}

/** (f, x) for first-order single-variable Derivative carriers. */
std::optional<std::pair<expr, expr>> unpack_d(const expr& node) {
  if (!node.is_fn() || node.name() != "Derivative" ||
      node.args().size() != 2 || !node.args()[1].is_sym())
    return std::nullopt;
  return std::make_pair(node.args()[0], node.args()[1]);
}

/** (f, x) for single-variable indefinite Integral carriers. */
std::optional<std::pair<expr, expr>> unpack_i(const expr& node) {
  if (!node.is_fn() || node.name() != "Integral" ||
      node.args().size() != 2 || !node.args()[1].is_sym())
    return std::nullopt;
  return std::make_pair(node.args()[0], node.args()[1]);
}

expr mul_except(std::span<const expr> args, std::size_t skip) {
  expr out = expr::num(1);
  for (std::size_t j = 0; j < args.size(); ++j)
    if (j != skip) out = out * args[j];
  return out;
}

// -------------------------------------------------------- diff rules

std::vector<expr> d_const(const expr& node) {
  if (const auto u = unpack_d(node); u && !contains(u->first, u->second))
    return {expr::num(0)};
  return {};
}

std::vector<expr> d_x(const expr& node) {
  if (const auto u = unpack_d(node); u && u->first.same(u->second))
    return {expr::num(1)};
  return {};
}

std::vector<expr> d_sum(const expr& node) {
  const auto u = unpack_d(node);
  if (!u || !u->first.is_add()) return {};
  expr out = expr::num(0);
  for (const expr& t : u->first.args())
    out = out + expr::derivative(t, u->second);
  return {out};
}

std::vector<expr> d_product(const expr& node) {
  const auto u = unpack_d(node);
  if (!u || !u->first.is_mul() || !contains(u->first, u->second)) return {};
  std::vector<expr> out;
  const auto args = u->first.args();
  for (std::size_t i = 0; i < args.size(); ++i) {
    const expr rest = mul_except(args, i);
    out.push_back(expr::derivative(args[i], u->second) * rest +
                  args[i] * expr::derivative(rest, u->second));
  }
  return out;
}

std::vector<expr> d_power(const expr& node) {
  const auto u = unpack_d(node);
  if (!u) return {};
  const auto& [f, x] = *u;
  if (!f.is_pow() || contains(f.args()[1], x) || !contains(f.args()[0], x))
    return {};
  const expr& base = f.args()[0];
  const expr& n = f.args()[1];
  return {n * base.pow(n - expr::num(1)) * expr::derivative(base, x)};
}

std::vector<expr> d_chain_table(const expr& node) {
  const auto u = unpack_d(node);
  if (!u) return {};
  const auto& [f, x] = *u;
  if (!f.is_fn() || f.args().size() != 1) return {};
  const expr& inner = f.args()[0];
  const std::string& n = f.name();
  expr outer = expr::num(0);
  if (n == "sin") outer = expr::fn("cos", inner);
  else if (n == "cos") outer = -expr::fn("sin", inner);
  else if (n == "tan")
    outer = expr::num(1) / expr::fn("cos", inner).pow(expr::num(2));
  else if (n == "exp") outer = expr::fn("exp", inner);
  else if (n == "log") outer = expr::num(1) / inner;
  else if (n == "sqrt")  // sympy sqrt is Pow (d_power covers it); axiom's
    outer = expr::num(1) /  // fn form takes the table route instead
            (expr::num(2) * expr::fn("sqrt", inner));
  else return {};
  return {outer * expr::derivative(inner, x)};
}

std::vector<expr> d_quotient(const expr& node) {
  const auto u = unpack_d(node);
  if (!u) return {};
  const auto& [f, x] = *u;
  // as_numer_denom: split mul factors by negative numeric exponents
  expr num = expr::num(1);
  expr den = expr::num(1);
  const auto add_factor = [&](const expr& g) {
    if (g.is_pow() && g.args()[1].is_num() &&
        g.args()[1].value() < ax::rational{}) {
      const auto flipped = -g.args()[1].value();
      den = den * (flipped == ax::rational(ax::bigint(1))
                       ? g.args()[0]
                       : g.args()[0].pow(expr::num(flipped)));
    } else if (g.is_num()) {
      num = num * expr::num(ax::rational(g.value().num(), ax::bigint(1)));
      if (!(g.value().den() == ax::bigint(1)))
        den = den * expr::num(ax::rational(g.value().den(), ax::bigint(1)));
    } else {
      num = num * g;
    }
  };
  if (f.is_mul())
    for (const expr& g : f.args()) add_factor(g);
  else
    add_factor(f);
  if ((den.is_num() && den.value() == ax::rational(ax::bigint(1))) ||
      !contains(den, x))
    return {};
  return {(expr::derivative(num, x) * den - num * expr::derivative(den, x)) /
          den.pow(expr::num(2))};
}

std::vector<expr> d_const_factor(const expr& node) {
  const auto u = unpack_d(node);
  if (!u || !u->first.is_mul()) return {};
  const auto& [f, x] = *u;
  expr cpart = expr::num(1);
  expr rest = expr::num(1);
  for (const expr& a : f.args())
    (contains(a, x) ? rest : cpart) = (contains(a, x) ? rest : cpart) * a;
  const expr one = expr::num(1);
  if (cpart.same(one) || rest.same(one)) return {};
  return {cpart * expr::derivative(rest, x)};
}

// ---------------------------------------------------- integral rules

std::vector<expr> i_const(const expr& node) {
  if (const auto u = unpack_i(node); u && !contains(u->first, u->second))
    return {u->first * u->second};
  return {};
}

std::vector<expr> i_power(const expr& node) {
  const auto u = unpack_i(node);
  if (!u) return {};
  const auto& [f, x] = *u;
  if (f.same(x)) return {x.pow(expr::num(2)) / expr::num(2)};
  if (!f.is_pow() || !f.args()[0].same(x) || contains(f.args()[1], x))
    return {};
  const expr& n = f.args()[1];
  if (n.is_num() && n.value() == ax::rational(ax::bigint(-1)))
    return {expr::fn("log", x)};
  const expr n1 = n + expr::num(1);
  return {x.pow(n1) / n1};
}

std::vector<expr> i_sum(const expr& node) {
  const auto u = unpack_i(node);
  if (!u || !u->first.is_add()) return {};
  expr out = expr::num(0);
  for (const expr& t : u->first.args())
    out = out + expr::integral(t, u->second);
  return {out};
}

std::vector<expr> i_const_factor(const expr& node) {
  const auto u = unpack_i(node);
  if (!u || !u->first.is_mul()) return {};
  const auto& [f, x] = *u;
  expr cpart = expr::num(1);
  expr rest = expr::num(1);
  for (const expr& a : f.args())
    (contains(a, x) ? rest : cpart) = (contains(a, x) ? rest : cpart) * a;
  const expr one = expr::num(1);
  if (cpart.same(one) || rest.same(one)) return {};
  return {cpart * expr::integral(rest, x)};
}

std::vector<expr> i_table(const expr& node) {
  const auto u = unpack_i(node);
  if (!u) return {};
  const auto& [f, x] = *u;
  // tan-square closer (E4 log-constant audit): tan(x)**2 -> tan(x) - x
  if (f.is_pow() && f.args()[1].is_num() &&
      f.args()[1].value() == ax::rational(ax::bigint(2)) &&
      f.args()[0].is_fn() && f.args()[0].name() == "tan" &&
      f.args()[0].args()[0].same(x))
    return {expr::fn("tan", x) - x};
  if (f.is_fn() && f.args().size() == 1 && f.args()[0].same(x)) {
    if (f.name() == "sin") return {-expr::fn("cos", x)};
    if (f.name() == "cos") return {expr::fn("sin", x)};
    if (f.name() == "exp") return {expr::fn("exp", x)};
    if (f.name() == "log")  // the invisible-*1 by-parts case
      return {x * expr::fn("log", x) - x};
    if (f.name() == "tan")  // the log-constant family
      return {-expr::fn("log", expr::fn("cos", x))};
    // inverse-trig invisible-*1 by-parts closers (E4 21-miss audit:
    // Integral(asin(x)) / Integral(atan(x)) were unreachable)
    const expr one = expr::num(1);
    if (f.name() == "asin")
      return {x * f + expr::fn("sqrt", one - x.pow(expr::num(2)))};
    if (f.name() == "acos")
      return {x * f - expr::fn("sqrt", one - x.pow(expr::num(2)))};
    if (f.name() == "atan")
      return {x * f -
              expr::fn("log", x.pow(expr::num(2)) + one) / expr::num(2)};
  }
  return {};
}

/** u-candidates: fn-atom arguments + pow bases, deterministic tree
    order, deduped by handle, must contain x and differ from x. */
void usub_candidates(const expr& f, const expr& x, std::vector<expr>& out) {
  if (f.is_fn()) out.push_back(f.args()[0]);
  if (f.is_pow()) {
    out.push_back(f.args()[0]);
    // even-power halving (E4 audit: x/(x**4 + 1) needs u = x**2, which
    // is never a subtree of pow(x, 4))
    if (f.args()[0].same(x) && f.args()[1].is_num() &&
        f.args()[1].value().den() == ax::bigint(1) &&
        ax::rational(ax::bigint(2)) < f.args()[1].value())
      out.push_back(x.pow(expr::num(2)));
  }
  for (const expr& a : f.args()) usub_candidates(a, x, out);
}

std::vector<expr> i_usub(const expr& node) {
  const auto u = unpack_i(node);
  if (!u) return {};
  const auto& [f, x] = *u;
  const std::size_t f_ops = sym::count_ops(f);

  // On large pure univariate rational functions (ops > 20, e.g. degree-4 L6
  // rational quotients), i_apart's exact Horowitz-Ostrogradsky + resolvent
  // integrator closes directly without burning seconds in canonical(f / dg).
  if (f_ops > 20) {
    const std::function<bool(const expr&)> pure_rat = [&](const expr& q) {
      switch (q.k()) {
        case sym::kind::num:
          return true;
        case sym::kind::sym:
          return q.same(x);
        case sym::kind::fn:
          return false;
        case sym::kind::add:
        case sym::kind::mul:
          for (const expr& a : q.args())
            if (!pure_rat(a)) return false;
          return true;
        case sym::kind::pow:
          return pure_rat(q.args()[0]) && q.args()[1].is_num() &&
                 q.args()[1].value().den() == ax::bigint(1);
      }
      return false;
    };
    if (pure_rat(f) && sym::integrate_rational(f, x).has_value()) return {};
  }

  std::vector<expr> cands;
  usub_candidates(f, x, cands);
  std::vector<expr> uniq;
  for (const expr& g : cands) {
    if (!contains(g, x) || g.same(x)) continue;
    bool dup = false;
    for (const expr& q : uniq) dup = dup || q.same(g);
    if (!dup) uniq.push_back(g);
  }

  // Collect x-dependent transcendental fn atoms in f for fast deterministic
  // pre-screening on large mixed integrands (f_ops > 25).
  std::vector<expr> trans_atoms;
  if (f_ops > 25) {
    const std::function<void(const expr&)> collect_tr = [&](const expr& e) {
      if (e.is_fn() && e.args().size() == 1 && e.name() != "sqrt" &&
          contains(e.args()[0], x)) {
        bool seen = false;
        for (const expr& t : trans_atoms) seen = seen || t.same(e);
        if (!seen) trans_atoms.push_back(e);
      }
      for (const expr& a : e.args()) collect_tr(a);
    };
    collect_tr(f);
  }

  std::vector<expr> out;
  for (const expr& g : uniq) {
    const expr dg = sym::diff(g, x);
    if (dg.is_num() && dg.value() == ax::rational{}) continue;
    // cancel + simplify(doit=False) ~ canonical rational normalization.
    // canonical rewrites sqrt-fn atoms to pow form, so the substitution
    // target must be matched in BOTH spellings (measured: every
    // sqrt-argument u-sub chain in the L4 worklist missed because the
    // original g node no longer existed after canonicalization).
    // Power-divisible fallback (E4 audit): u = x**m never appears as a
    // subtree of x**(k*m) (canonical keeps pow(x, k*m) flat), so
    // substitute pow-wise when every power of x divides m.
    const std::function<expr(const expr&, long long)> subst_pow =
        [&](const expr& q, long long m) -> expr {
      if (q.is_pow() && q.args()[0].same(x) && q.args()[1].is_num() &&
          q.args()[1].value().den() == ax::bigint(1)) {
        const auto n = q.args()[1].value();
        const ax::rational md{ax::bigint(m)};
        const ax::rational quo = n / md;
        if (quo.den() == ax::bigint(1))
          return kU.pow(expr::num(quo));
        return q;
      }
      switch (q.k()) {
        case sym::kind::fn: {
          std::vector<expr> mapped;
          for (const expr& a : q.args()) mapped.push_back(subst_pow(a, m));
          return expr::fn(q.name(), std::move(mapped));
        }
        case sym::kind::add: {
          expr o = expr::num(0);
          for (const expr& t : q.args()) o = o + subst_pow(t, m);
          return o;
        }
        case sym::kind::mul: {
          expr o = expr::num(1);
          for (const expr& f2 : q.args()) o = o * subst_pow(f2, m);
          return o;
        }
        case sym::kind::pow:
          return subst_pow(q.args()[0], m).pow(subst_pow(q.args()[1], m));
        default:
          return q;
      }
    };
    const auto match = [&](const expr& fq) -> std::optional<expr> {
      expr q = replace_subtree(fq, g, kU);
      if (contains(q, x)) q = replace_subtree(q, sym::canonical(g, x), kU);
      if (contains(q, x) && g.is_pow() && g.args()[0].same(x) &&
          g.args()[1].is_num() &&
          g.args()[1].value().den() == ax::bigint(1)) {
        if (const auto m = [&]() -> std::optional<long long> {
              const std::string s = g.args()[1].value().num().to_string();
              if (s.size() > 9) return std::nullopt;
              return std::stoll(s);
            }();
            m && *m >= 2)
          q = subst_pow(fq, *m);
      }
      if (contains(q, x) || !contains(q, kU)) return std::nullopt;
      return q;
    };

    // Deterministic structural pre-screen on large mixed expressions: if an
    // x-dependent transcendental atom T = fn(arg) in f appears in neither g nor
    // dg, and arg cannot become x-free under u = g, canonical(f / dg) cannot
    // eliminate x from T.
    if (!trans_atoms.empty()) {
      bool impossible = false;
      for (const expr& tr : trans_atoms) {
        if (contains(g, tr) || contains(dg, tr)) continue;
        if (!match(tr.args()[0]).has_value()) {
          impossible = true;
          break;
        }
      }
      if (impossible) continue;
    }
    auto q = match(sym::canonical(f / dg, x));
    if (!q && dg.is_add()) {
      // sympy's together: dg with embedded fractions (sqrt(5)/(2*sqrt(x))
      // + 10*x - 4 from sqrt-mixed arguments) defeats the factored trial
      // because as_ratio never combines Add terms over a common
      // denominator. Clear the term denominators from BOTH sides and
      // retry; the emitted candidate is still edge-verified downstream.
      expr d = expr::num(1);
      const auto collect_den = [&](const expr& fac) {
        if (fac.is_pow() && fac.args()[1].is_num() &&
            fac.args()[1].value() < ax::rational{})
          d = d * fac.args()[0].pow(expr::num(-fac.args()[1].value()));
        else if (fac.is_num() && !(fac.value().den() == ax::bigint(1)))
          d = d * expr::num(ax::rational(fac.value().den(), ax::bigint(1)));
      };
      for (const expr& t : dg.args()) {
        if (t.is_mul())
          for (const expr& fac : t.args()) collect_den(fac);
        else
          collect_den(t);
      }
      if (!(d.is_num() && d.value() == ax::rational(ax::bigint(1))))
        q = match(sym::canonical((f * d) / sym::expand(dg * d), x));
    }
    if (!q) continue;
    out.push_back(expr::subs_carrier(expr::integral(*q, kU), kU, g));
  }
  return out;
}

std::vector<expr> i_parts(const expr& node) {
  const auto u = unpack_i(node);
  if (!u || !u->first.is_mul()) return {};
  const auto& [f, x] = *u;
  std::vector<expr> out;
  const auto args = f.args();
  const auto emit_parts = [&](const expr& uu, const expr& dv) {
    const expr du = sym::diff(uu, x);
    if (du.is_num() && du.value() == ax::rational{}) return;
    const expr v = expr::integral(dv, x);
    out.push_back(uu * v - expr::integral(v * du, x));
  };
  // structured ActionProgram attribution (action.hpp): the eligible-u
  // ordinal is the number of prior single-factor emissions — the loop
  // emits exactly once per eligible (du != 0) factor in stored order.
  // Pushes are no-ops unless the structured layer armed the trace.
  long long elig = 0;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::size_t before = out.size();
    emit_parts(args[i], mul_except(args, i));
    if (out.size() > before) action_trace_push(param_kind::u_choice, elig++);
  }
  // pair-u branches (E4 log-constant audit): u = x*log(x) style
  // composites are never single factors; bounded to x-dependent pairs
  // (measured: 4*I(log(x)*sin(3x)) + 4*I(3x*log(x)*cos(3x)) + ... only
  // closes through u = x*log(x), after which the emitted residual
  // integrals cancel against the wave's other atoms by hash-consing).
  if (args.size() >= 3) {
    for (std::size_t i = 0; i < args.size(); ++i)
      for (std::size_t j = i + 1; j < args.size(); ++j) {
        if (!contains(args[i], x) || !contains(args[j], x)) continue;
        expr rest = expr::num(1);
        for (std::size_t m = 0; m < args.size(); ++m)
          if (m != i && m != j) rest = rest * args[m];
        const std::size_t before = out.size();
        emit_parts(args[i] * args[j], rest);
        if (out.size() > before)  // fenced axiom extension (u_pair)
          action_trace_push(param_kind::u_pair, static_cast<long long>(i),
                            static_cast<long long>(j));
      }
  }
  return out;
}

}  // namespace

void add_tranche2(rule_set& r);  // rules2.cpp
void add_tranche3(rule_set& r);  // rules3.cpp

const rule_set& default_rules() {
  static const rule_set rs = [] {
    rule_set r;
    r.core = {
        {"d_const", d_const},   {"d_x", d_x},
        {"d_sum", d_sum},       {"d_product", d_product},
        {"d_power", d_power},   {"d_chain_table", d_chain_table},
    };
    r.macros = {
        {"d_quotient", d_quotient},
        {"d_const_factor", d_const_factor},
    };
    r.integral = {
        {"i_const", i_const},
        {"i_power", i_power},
        {"i_sum", i_sum},
        {"i_const_factor", i_const_factor},
        {"i_table", i_table},
        {"i_usub", i_usub},
        {"i_parts", i_parts},
    };
    add_tranche2(r);
    add_tranche3(r);
    r.algebra.emplace_back(
        "cancel", [](const expr& e) -> std::optional<expr> {
          const expr n = sym::canonical(e, expr::symbol("x"));
          if (n.same(e)) return std::nullopt;
          return n;
        });
    r.algebra.emplace_back(
        "expand", [](const expr& e) -> std::optional<expr> {
          const expr n = sym::expand(e);
          if (n.same(e)) return std::nullopt;
          return n;
        });
    r.algebra.emplace_back(
        "subs_eval", [](const expr& e) -> std::optional<expr> {
          const expr n = subs_eval_pass(e);
          if (n.same(e)) return std::nullopt;
          return n;
        });
    return r;
  }();
  return rs;
}

}  // namespace ax::search
