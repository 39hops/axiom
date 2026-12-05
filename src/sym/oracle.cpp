#include <ax/sym/oracle.hpp>

#include <ax/sym/budget.hpp>
#include <ax/sym/calc.hpp>
#include <ax/sym/count_ops.hpp>
#include <ax/sym/expand.hpp>
#include <ax/sym/poly.hpp>

#include <array>
#include <functional>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <map>
#include <numbers>
#include <optional>
#include <set>
#include <utility>
#include <iostream>
#include <string>

namespace ax::sym {

namespace {

const rational kZero{};
const rational kOne{bigint(1)};

/** Numerator/denominator pair; both canonical exprs, den never literal 0. */
struct ratio {
  expr num;
  expr den;
};

/** Integer exponents beyond this are kept opaque (matches the guard the
    poly-conversion layer already applies to huge powers). */
constexpr long long kMaxExpandedExponent = 64;

ratio as_ratio(const expr& e, const expr& x);

/** Rebuild e with canonicalized sub-parts, then split into num/den. */
ratio ratio_pow(const expr& base, const expr& ex, const expr& x) {
  if (ex.is_num() && ex.value().den() == bigint(1)) {
    const bigint& n = ex.value().num();
    const std::string ns = n.to_string();
    // Small integer exponent: distribute over the base's num/den.
    if (ns.size() <= 2 ||
        (ns.size() <= 3 && ns[0] == '-')) {  // fits easily in long long
      const long long k = std::strtoll(ns.c_str(), nullptr, 10);
      // blowup guard: distributing base^k through the ratio machinery
      // feeds expand(); bound k by the base's additive width up front
      const double bw = static_cast<double>(
          base.is_add() ? base.args().size() : 1);
      double est = 1.0;
      for (long long i = 1; i <= std::llabs(k) && est < 1e9; ++i)
        est *= (bw + static_cast<double>(std::llabs(k) - i)) /
               static_cast<double>(i);
      if (k != 0 && std::llabs(k) <= kMaxExpandedExponent &&
          est <= 3000.0) {
        ratio b = as_ratio(base, x);
        const expr kk = expr::num(std::llabs(k));
        if (k > 0) return {b.num.pow(kk), b.den.pow(kk)};
        return {b.den.pow(kk), b.num.pow(kk)};
      }
      if (k == 0) return {expr::num(1), expr::num(1)};
    }
  }
  // Fractional negative exponent (e.g. u^(-1/2) from 1/sqrt(u)): route the
  // positive power into the denominator so sqrt shapes share a common
  // denominator and cancel via pow merging.
  if (ex.is_num() && !(ex.value().den() == bigint(1)) &&
      ex.value() < rational{}) {
    return {expr::num(1), canonical(base, x).pow(expr::num(-ex.value()))};
  }
  // Opaque power: canonicalize both parts, keep as an atom.
  return {canonical(base, x).pow(canonical(ex, x)), expr::num(1)};
}

ratio as_ratio(const expr& e, const expr& x) {
  check_work_budget();
  switch (e.k()) {
    case kind::num:
    case kind::sym:
      return {e, expr::num(1)};
    case kind::fn: {
      // sqrt(u) -> u^(1/2): lets expr's pow merging do the algebra
      // (sqrt(u)*sqrt(u) -> u, sqrt(u)/u -> u^(-1/2), ...). Sound because
      // sqrt defined implies u >= 0.
      if (e.name() == "sqrt")
        return {canonical(e.args()[0], x)
                    .pow(expr::num(rational(bigint(1), bigint(2)))),
                expr::num(1)};
      // rebuild ALL args (carriers are n-ary; rebuilding unary silently
      // truncated Subs to one arg -> span assertion downstream)
      std::vector<expr> mapped;
      mapped.reserve(e.args().size());
      for (const expr& a : e.args()) mapped.push_back(canonical(a, x));
      return {expr::fn(e.name(), std::move(mapped)), expr::num(1)};
    }
    case kind::pow:
      return ratio_pow(e.args()[0], e.args()[1], x);
    case kind::mul: {
      ratio r{expr::num(1), expr::num(1)};
      for (const expr& f : e.args()) {
        ratio rf = as_ratio(f, x);
        r.num = r.num * rf.num;
        r.den = r.den * rf.den;
      }
      return r;
    }
    case kind::add: {
      ratio r{expr::num(0), expr::num(1)};
      for (const expr& t : e.args()) {
        ratio rt = as_ratio(t, x);
        r.num = r.num * rt.den + rt.num * r.den;
        r.den = r.den * rt.den;
      }
      return r;
    }
  }
  return {e, expr::num(1)};  // unreachable
}

/** Reduce num/den by polynomial gcd when both are polynomials in x;
    denominator made monic. Returns true on success. */
bool poly_reduce(expr& num, expr& den, const expr& x) {
  try {
    poly pn = poly::from_expr(num, x);
    poly pd = poly::from_expr(den, x);
    if (pd.degree() < 0) return false;  // structurally zero denominator
    poly g = gcd(pn, pd);
    if (g.degree() > 0) {
      pn = pn.divmod(g).first;
      pd = pd.divmod(g).first;
    }
    const rational lc = pd.coeff(static_cast<std::size_t>(pd.degree()));
    if (!(lc == kOne)) {
      const poly scale({rational(lc.den(), lc.num())});
      pn = pn * scale;
      pd = pd * scale;
    }
    num = pn.to_expr(x);
    den = pd.to_expr(x);
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

// --------------------------------------------------------------- sampling

/** Collect free symbol names. */
void free_symbols(const expr& e, std::set<std::string>& out) {
  if (e.is_sym()) {
    out.insert(e.name());
    return;
  }
  for (const expr& a : e.args()) free_symbols(a, out);
}

/** Deterministic parameter binding for symbols other than x: irrational-ish
    values chosen to dodge coincidental algebraic relations. */
std::map<std::string, double> parameter_env(const expr& a, const expr& b,
                                            const std::string& xname) {
  std::set<std::string> syms;
  free_symbols(a, syms);
  free_symbols(b, syms);
  std::map<std::string, double> env;
  env["pi"] = std::numbers::pi;
  env["E"] = std::numbers::e;
  double v = 1.0;
  for (const std::string& s : syms) {
    if (s == xname || s == "pi" || s == "E") continue;
    v += 0.31830988618;  // 1/pi increments: distinct, non-integer
    env[s] = v;
  }
  return env;
}

constexpr std::array<double, 14> kSamplePoints = {
    0.37, 1.71, 2.93, 5.41, 0.123, 7.77, 12.3, -0.37, -1.71, -2.93, -5.41,
    -0.123, -7.77, -12.3};

constexpr int kMinValidPoints = 3;
constexpr int kMinWitnesses = 2;

bool eval_at(const expr& e, std::map<std::string, double>& env, double& out) {
  try {
    out = e.eval(env);
  } catch (const std::exception&) {
    return false;
  }
  return std::isfinite(out);
}

/** Heuristic first-order IEEE-754 condition/roundoff estimate for evaluating
    e at env.

    IMPORTANT SCOPE NOTE: This is a first-order linearized floating-point
    error estimate, NOT certified outward-rounded interval arithmetic (it
    uses point evaluations and does not bound higher-order Taylor remainders
    or libm ULP envelopes with directed rounding). In equivalent(), it is
    used ONLY as a negative-witness screen to suppress false NOT_EQUIVALENT
    verdicts under catastrophic cancellation (routing ambiguous points to
    UNDECIDED rather than NOT_EQUIVALENT); it is NEVER used to certify
    EQUIVALENT, which requires exact algebraic canonicalization to 0. */
bool eval_with_bound(const expr& e, const std::map<std::string, double>& env,
                     double& val, double& err) {
  constexpr double kEps = 2.220446049250313e-16;
  switch (e.k()) {
    case kind::num:
      try {
        val = e.eval(env);
      } catch (const std::exception&) {
        return false;
      }
      if (!std::isfinite(val)) return false;
      err = std::abs(val) * kEps;
      return true;
    case kind::sym: {
      const auto it = env.find(e.name());
      if (it == env.end()) return false;
      val = it->second;
      if (!std::isfinite(val)) return false;
      err = std::abs(val) * kEps;
      return true;
    }
    case kind::add: {
      double s = 0.0;
      double abs_s = 0.0;
      double err_s = 0.0;
      for (const expr& t : e.args()) {
        double tv = 0.0, te = 0.0;
        if (!eval_with_bound(t, env, tv, te)) return false;
        s += tv;
        abs_s += std::abs(tv);
        err_s += te;
      }
      if (!std::isfinite(s)) return false;
      val = s;
      err = err_s + abs_s * kEps * static_cast<double>(e.args().size());
      return true;
    }
    case kind::mul: {
      double p = 1.0;
      double pe = 0.0;
      for (const expr& f : e.args()) {
        double fv = 0.0, fe = 0.0;
        if (!eval_with_bound(f, env, fv, fe)) return false;
        pe = std::abs(p) * fe + std::abs(fv) * pe + std::abs(p * fv) * kEps;
        p *= fv;
      }
      if (!std::isfinite(p) || !std::isfinite(pe)) return false;
      val = p;
      err = pe;
      return true;
    }
    case kind::pow: {
      double bv = 0.0, be = 0.0, ev = 0.0, ee = 0.0;
      if (!eval_with_bound(e.args()[0], env, bv, be) ||
          !eval_with_bound(e.args()[1], env, ev, ee))
        return false;
      val = std::pow(bv, ev);
      if (!std::isfinite(val)) return false;
      double deriv_b = (bv != 0.0) ? std::abs(ev * val / bv) : 0.0;
      double deriv_e = (bv > 0.0) ? std::abs(val * std::log(bv)) : 0.0;
      err = deriv_b * be + deriv_e * ee + std::abs(val) * 4.0 * kEps;
      return std::isfinite(err);
    }
    case kind::fn: {
      if (e.args().empty()) return false;
      double av = 0.0, ae = 0.0;
      if (!eval_with_bound(e.args()[0], env, av, ae)) return false;
      try {
        val = e.eval(env);
      } catch (const std::exception&) {
        return false;
      }
      if (!std::isfinite(val)) return false;
      const std::string& nm = e.name();
      if (nm == "sin" || nm == "cos") {
        // Argument reduction for large |av| incurs |av|*kEps phase error.
        err = ae + std::abs(av) * kEps + 2.0 * kEps;
      } else if (nm == "tan") {
        const double sec2 = 1.0 + val * val;
        err = sec2 * (ae + std::abs(av) * kEps) + std::abs(val) * 4.0 * kEps;
      } else if (nm == "exp") {
        err = std::abs(val) * (ae + 2.0 * kEps);
      } else if (nm == "log") {
        err = (av != 0.0 ? ae / std::abs(av) : 0.0) + std::abs(val) * 2.0 * kEps;
      } else if (nm == "sqrt") {
        err = (val > 0.0 ? ae / (2.0 * val) : ae) + std::abs(val) * 2.0 * kEps;
      } else if (nm == "asin" || nm == "acos") {
        const double denom = std::sqrt(std::max(1.0 - av * av, kEps));
        err = ae / denom + std::abs(val) * 4.0 * kEps;
      } else if (nm == "atan") {
        err = ae / (1.0 + av * av) + std::abs(val) * 2.0 * kEps;
      } else if (nm == "sinh" || nm == "cosh") {
        const double deriv = std::cosh(std::abs(av));
        err = deriv * ae + std::abs(val) * 4.0 * kEps;
      } else if (nm == "tanh") {
        const double sech2 = std::max(0.0, 1.0 - val * val);
        err = sech2 * ae + std::abs(val) * 2.0 * kEps;
      } else if (nm == "abs") {
        err = ae + std::abs(val) * kEps;
      } else {
        err = ae + std::abs(val) * 4.0 * kEps;
      }
      return std::isfinite(err);
    }
  }
  return false;
}

}  // namespace

/** @param use_trial run the pre-expand factored-form cancellation.
    The trial and the plain path both return correct canonical forms,
    but DIFFERENT ones; canonical() below runs both and keeps the
    smaller, so a trial that helps L4 cannot cost L7 a beam path. */
/** tan(u) -> sin(u)/cos(u). diff() spells tan derivatives as
    1 + tan^2 and log-derivatives as sin/cos, so a tan-spelled input and
    its own derivative never cancel structurally — canonical would call
    them UNDECIDED forever (measured: the entire L7 log(cos(u)) family).
    The identity holds wherever both sides are defined; at the poles
    both spellings are undefined, and the numeric sampler already skips
    non-finite points, so no witness changes hands. */
expr untan(const expr& e) {
  if (e.is_fn() && e.name() == "tan")
    return expr::fn("sin", untan(e.args()[0])) /
           expr::fn("cos", untan(e.args()[0]));
  switch (e.k()) {
    case kind::num:
    case kind::sym:
      return e;
    case kind::fn: {
      std::vector<expr> mapped;
      mapped.reserve(e.args().size());
      for (const expr& a : e.args()) mapped.push_back(untan(a));
      return expr::fn(e.name(), std::move(mapped));
    }
    case kind::add: {
      expr o = expr::num(0);
      for (const expr& t : e.args()) o = o + untan(t);
      return o;
    }
    case kind::mul: {
      expr o = expr::num(1);
      for (const expr& g : e.args()) o = o * untan(g);
      return o;
    }
    case kind::pow:
      return untan(e.args()[0]).pow(untan(e.args()[1]));
  }
  return e;
}

bool has_tan(const expr& e) {
  if (e.is_fn() && e.name() == "tan") return true;
  for (const expr& a : e.args())
    if (has_tan(a)) return true;
  return false;
}

// ---- sqrt content normalization (E4 21-miss audit, the asin/atan
// spelling class): sqrt(q * prim) with rational content q pulls the
// content out — sqrt(1 - x**2/9) -> sqrt(9 - x**2)/3, sqrt(2/3) ->
// sqrt(6)/3, sqrt(9/4) -> 3/2. Without this the inverse-trig
// diff-backs never merge with the integrand spelling and every
// non-unit-radius asin/atan edge dies UNDECIDED (measured:
// Integral(1/sqrt(9 - x**2)) -> asin(x/3) rejected by verify_edge).
// Changed-tracking rebuilds only (the untan lesson: an unconditional
// rebuild perturbs as_ratio term ordering).

std::optional<long long> small_ll(const ax::bigint& b) {
  const std::string s = b.to_string();
  if (s.size() > 18) return std::nullopt;
  return std::stoll(s);
}

/** Exact square root of a nonnegative bigint (nullopt if not square
    or too large to check cheaply). */
std::optional<ax::bigint> exact_sqrt(const ax::bigint& n) {
  const auto v = small_ll(n);
  if (!v || *v < 0) return std::nullopt;
  const auto r = static_cast<long long>(std::llround(std::sqrt(
      static_cast<double>(*v))));
  for (long long c : {r - 1, r, r + 1})
    if (c >= 0 && c * c == *v) return ax::bigint(c);
  return std::nullopt;
}

ax::rational rat_pow(const ax::rational& q, long long k) {
  if (k > 4096 || k < -4096)
    throw std::overflow_error("rat_pow: exponent exceeds bound");
  ax::rational out{ax::bigint(1)};
  const ax::rational base = k >= 0 ? q : ax::rational(q.den(), q.num());
  const long long mag = k >= 0 ? k : -k;
  for (long long i = 0; i < mag; ++i) {
    check_work_budget();
    out = out * base;
  }
  return out;
}

/** Normalize q^(k/2) for positive rational q = n/d: returns
    (radicand, multiplier) with q^(k/2) == radicand^(k/2) * multiplier,
    radicand a squarefree-content INTEGER (or 1 when the radical
    resolves exactly). Nullopt = leave unchanged. */
std::optional<std::pair<ax::rational, ax::rational>> sqrt_split(
    const ax::rational& q, long long k) {
  if (!(ax::rational{} < q)) return std::nullopt;  // nonpositive: keep
  const auto pn = exact_sqrt(q.num());
  const auto pd = exact_sqrt(q.den());
  if (pn && pd)  // perfect square: radical resolves to a rational
    return std::make_pair(ax::rational(ax::bigint(1)),
                          rat_pow(ax::rational(*pn, *pd), k));
  if (q.den() == ax::bigint(1)) return std::nullopt;  // integer: keep
  // (n/d)^(k/2) = (n*d)^(k/2) * d^(-k)
  return std::make_pair(ax::rational(q.num() * q.den(), ax::bigint(1)),
                        rat_pow(ax::rational(q.den(), ax::bigint(1)), -k));
}

/** Positive rational content of an Add (gcd of term coefficients). */
ax::rational add_content(const expr& u) {
  ax::bigint gn{0}, ld{1};
  for (const expr& t : u.args()) {
    ax::rational c{ax::bigint(1)};
    if (t.is_num()) {
      c = t.value();
    } else if (t.is_mul()) {
      for (const expr& f : t.args())
        if (f.is_num()) c = c * f.value();
    }
    gn = ax::gcd(gn, c.num());
    ld = ld / ax::gcd(ld, c.den()) * c.den();  // lcm
  }
  if (gn.is_zero()) return ax::rational(ax::bigint(1));
  return ax::rational(gn, ld);
}

expr sqrt_norm(const expr& e) {
  check_work_budget();
  const auto rebuild_radical = [&](const expr& base, const expr& expo,
                                   bool fn_spelling) -> std::optional<expr> {
    // expo = k/2 (den == 2) for pow spelling; k = 1 for fn sqrt
    long long k = 1;
    if (!fn_spelling) {
      if (!expo.is_num() || !(expo.value().den() == ax::bigint(2)))
        return std::nullopt;
      const auto kk = small_ll(expo.value().num());
      if (!kk) return std::nullopt;
      k = *kk;
    }
    ax::rational q;
    expr prim = expr::num(1);
    bool has_prim = false;
    if (base.is_num()) {
      q = base.value();
    } else if (base.is_add() || base.is_mul()) {
      // expand first: diff spellings keep pow-of-mul shapes like
      // -(x/3)**2 whose 1/9 hides INSIDE the pow (measured: the asin
      // diff-back stayed UNDECIDED with content extraction alone)
      const expr xb = expand(base);
      if (xb.is_add()) {
        q = add_content(xb);
        if (q == ax::rational(ax::bigint(1))) return std::nullopt;
        prim = xb / expr::num(q);
        has_prim = true;
      } else if (xb.is_mul()) {
        // numeric coefficient times a non-add rest
        q = ax::rational(ax::bigint(1));
        expr rest = expr::num(1);
        for (const expr& g : xb.args()) {
          if (g.is_num()) q = q * g.value();
          else rest = rest * g;
        }
        if (q == ax::rational(ax::bigint(1))) return std::nullopt;
        prim = rest;
        has_prim = true;
      } else {
        return std::nullopt;
      }
    } else {
      return std::nullopt;
    }
    const auto split = sqrt_split(q, k);
    if (!split) return std::nullopt;
    const auto& [rad, mult] = *split;
    expr out = expr::num(mult);
    if (!(rad == ax::rational(ax::bigint(1)))) {
      const expr rb = expr::num(rad);
      out = out * (fn_spelling ? expr::fn("sqrt", rb)
                               : rb.pow(expo));
    } else if (has_prim && k != 1 && !fn_spelling) {
      // radical content fully resolved; prim keeps the exponent below
    }
    if (has_prim)
      out = out * (fn_spelling ? expr::fn("sqrt", prim)
                               : prim.pow(expo));
    return out;
  };

  switch (e.k()) {
    case kind::num:
    case kind::sym:
      return e;
    case kind::fn: {
      if (e.name() == "sqrt") {
        const expr inner = sqrt_norm(e.args()[0]);
        if (const auto r = rebuild_radical(inner, expr::num(1), true))
          return *r;
        if (!inner.same(e.args()[0])) return expr::fn("sqrt", inner);
        return e;
      }
      std::vector<expr> mapped;
      mapped.reserve(e.args().size());
      bool changed = false;
      for (const expr& a : e.args()) {
        mapped.push_back(sqrt_norm(a));
        changed = changed || !mapped.back().same(a);
      }
      if (!changed) return e;
      return expr::fn(e.name(), std::move(mapped));
    }
    case kind::add: {
      expr out = expr::num(0);
      bool changed = false;
      for (const expr& t : e.args()) {
        const expr m = sqrt_norm(t);
        changed = changed || !m.same(t);
        out = out + m;
      }
      return changed ? out : e;
    }
    case kind::mul: {
      expr out = expr::num(1);
      bool changed = false;
      for (const expr& g : e.args()) {
        const expr m = sqrt_norm(g);
        changed = changed || !m.same(g);
        out = out * m;
      }
      return changed ? out : e;
    }
    case kind::pow: {
      const expr b = sqrt_norm(e.args()[0]);
      const expr x2 = sqrt_norm(e.args()[1]);
      if (const auto r = rebuild_radical(b, x2, false)) return *r;
      if (b.same(e.args()[0]) && x2.same(e.args()[1])) return e;
      return b.pow(x2);
    }
  }
  return e;
}

bool has_half_pow(const expr& e) {
  if (e.is_fn() && e.name() == "sqrt") return true;
  if (e.is_pow() && e.args()[1].is_num() &&
      e.args()[1].value().den() == ax::bigint(2))
    return true;
  for (const expr& a : e.args())
    if (has_half_pow(a)) return true;
  return false;
}

expr canonical_impl(const expr& e0, const expr& x, bool use_trial) {
  // untan rebuilds through the operator overloads, so it must run ONLY
  // when a tan is actually present — otherwise it perturbs the term
  // ordering as_ratio relies on (regressed a sqrt-recombination row).
  const expr e1 = has_tan(e0) ? untan(e0) : e0;
  // sqrt content pre-pass, same guard discipline as untan: fires only
  // when a radical is actually present
  const expr e = has_half_pow(e1) ? sqrt_norm(e1) : e1;
  ratio r = as_ratio(e, x);
  // factored-form cancellation BEFORE expand: hash-consing makes shared
  // factors (incl. radical sums like 2*sqrt(x)+sqrt(5)) pointer-equal
  // across num/den, and expand destroys that structure. Divide the
  // factored numerator by each denominator factor; accept only a clean
  // result (no negative powers / no inverted-Add wrappers survive).
  // short-circuit: the trial's unique value over the end-stage factor
  // division is Add-factor cancellation (expand destroys those); skip
  // the whole attempt when the denominator has no Add factor. (Perf:
  // the unconditional trial taxed every canonical call and pushed 7
  // borderline L7 roots over the search deadline.)
  const auto has_add_factor = [](const expr& d) {
    if (d.is_add()) return true;
    if (!d.is_mul()) return false;
    for (const expr& f : d.args())
      if (f.is_add() || (f.is_pow() && f.args()[0].is_add())) return true;
    return false;
  };
  if (use_trial && !(r.den.is_num()) && has_add_factor(r.den)) {
    const std::function<bool(const expr&)> dirty = [&](const expr& q) {
      if (q.is_pow() && q.args()[1].is_num() && q.args()[1].value() < kZero)
        return true;
      for (const expr& a : q.args())
        if (dirty(a)) return true;
      return false;
    };
    // scalar-multiple adds: make_mul distributes numerics into Add
    // factors, so the numerator may hold c*f where the denominator
    // holds f (18*sqrt(x)+9*sqrt(5) vs 2*sqrt(x)+sqrt(5)). Detect via
    // the first-term ratio and cancel to the constant.
    const auto divide_factor = [&](expr t, const expr& f) {
      if (f.is_add() && t.is_mul()) {
        for (const expr& g0 : t.args()) {
          if (!g0.is_add()) continue;
          // the numerator factor may hold nested products (24*sqrt(x)*
          // (5*x - 2) + 6*sqrt(5)) where the denominator is distributed;
          // expand it for the term-count/ratio match, but divide out the
          // ORIGINAL factor g0 so the quotient stays factored.
          const expr g = g0.args().size() == f.args().size()
                             ? g0
                             : expand(g0);
          if (!g.is_add() || g.args().size() != f.args().size()) continue;
          // term ratio g0/fi, dividing factor-wise (a bare g0/fi with a
          // Mul fi builds pow(mul,-1) and never cancels). Add ordering
          // is not scale-invariant (135*x**2 + 9*cos(x) + 27 leads with
          // the cos term while 15*x**2 + cos(x) + 3 leads with x**2), so
          // g0 is ratioed against EVERY term of f, not just f0.
          for (const expr& fi : f.args()) {
            expr c = g.args()[0];
            if (fi.is_mul())
              for (const expr& h : fi.args()) c = c / h;
            else
              c = c / fi;
            if (!c.is_num()) continue;
            if (g.same(expr::num(c.value()) * f))
              return (t / g0) * c;
          }
        }
      }
      return t / f;
    };
    expr trial = r.num;
    if (r.den.is_mul())
      for (const expr& f : r.den.args()) trial = divide_factor(trial, f);
    else
      trial = divide_factor(trial, r.den);
    if (!dirty(trial)) r = {trial, expr::num(1)};
  }
  expr num = expand(r.num);
  expr den = expand(r.den);
  if (num.is_num() && num.value() == kZero) return expr::num(0);
  if (den.is_num()) return num / den;
  if (!poly_reduce(num, den, x)) {
    // opaque factors (fn nodes, radicals) block whole-expression poly
    // reduction; cancel the polynomial PART of the numerator against the
    // denominator instead: num = P(x)*rest -> gcd-reduce P/den.
    expr pprod = expr::num(1);
    expr opaque = expr::num(1);
    if (num.is_mul()) {
      for (const expr& f : num.args()) {
        bool is_poly = true;
        try {
          (void)poly::from_expr(f, x);
        } catch (const std::exception&) {
          is_poly = false;
        }
        if (is_poly)
          pprod = pprod * f;
        else
          opaque = opaque * f;
      }
      if (!(opaque.is_num() && opaque.value() == kOne)) {
        expr pn = expand(pprod);
        expr pd = den;
        if (poly_reduce(pn, pd, x)) {
          num = pn * opaque;
          den = pd;
        }
      }
    }
  }
  // shared-opaque-factor cancellation (the radicand-tax fix): a
  // non-numeric factor present in EVERY additive term of both numerator
  // and denominator divides through — e.g.
  // (a*sqrt(P) + b*sqrt(P)) / (q1*sqrt(P) + q2*sqrt(P)) -> (a+b)/(q1+q2).
  {
    const auto factor_list = [](const expr& t) {
      std::vector<expr> fs;
      if (t.is_mul())
        for (const expr& a : t.args()) fs.push_back(a);
      else
        fs.push_back(t);
      return fs;
    };
    const auto has_factor = [&](const expr& t, const expr& f) {
      for (const expr& a : factor_list(t)) {
        if (a.same(f)) return true;
        if (a.is_pow() && a.args()[0].same(f) && a.args()[1].is_num() &&
            kZero < a.args()[1].value())
          return true;
      }
      return false;
    };
    const auto terms_of = [](const expr& e2) {
      std::vector<expr> ts;
      if (e2.is_add())
        for (const expr& t : e2.args()) ts.push_back(t);
      else
        ts.push_back(e2);
      return ts;
    };
    bool progress = true;
    while (progress && !den.is_num()) {
      check_work_budget();  // the (x^n)^(p/q) wedge polled nothing
      progress = false;
      // candidate factors: non-numeric factors of the first num term
      for (const expr& f : factor_list(terms_of(num).front())) {
        const expr base =
            f.is_pow() && f.args()[1].is_num() && kZero < f.args()[1].value()
                ? f.args()[0]
                : f;
        // a pow base (e.g. x**2 from (x**2)**(1/2)) can never merge-
        // cancel: make_pow(x**2, -1) normalizes to x**(-2) under base
        // key x, so t/base leaves the radical intact and the loop
        // divides forever (v5 farm wedge, root m-l8-v5s1-330). Add and
        // atom bases keep their key through pow(-1) and cancel fine.
        if (base.is_num() || base.is_pow()) continue;
        bool all = true;
        for (const expr& t : terms_of(num)) all = all && has_factor(t, base);
        for (const expr& t : terms_of(den)) all = all && has_factor(t, base);
        if (!all) continue;
        expr new_num = expr::num(0);
        for (const expr& t : terms_of(num)) new_num = new_num + t / base;
        expr new_den = expr::num(0);
        for (const expr& t : terms_of(den)) new_den = new_den + t / base;
        num = new_num;
        den = new_den;
        progress = true;
        break;
      }
    }
    if (den.is_num()) return num / den;
    // the cancel may have re-enabled full polynomial reduction
    poly_reduce(num, den, x);
  }
  // per-opaque-group exact division (sympy cancel on mixed-opaque
  // sums): group the expanded numerator's terms by their opaque
  // monomial, and when every group's polynomial coefficient divides the
  // poly denominator exactly, replace the fraction by the quotient sum
  // — (p1(x)*atan + p2(x)*log)/q(x) with q | p1, q | p2. Without this,
  // ansatz rules see phantom 1/q monomials and their linear systems go
  // inconsistent (the L7 atan*log root cause).
  if (num.is_add()) {
    poly pd_g;
    bool den_poly = true;
    try {
      pd_g = poly::from_expr(expand(den), x);
    } catch (const std::exception&) {
      den_poly = false;
    }
    if (den_poly && pd_g.degree() >= 1) {
      std::vector<std::pair<expr, expr>> groups;  // opaque -> poly sum
      bool shape_ok = true;
      for (const expr& t : num.args()) {
        expr pprod = expr::num(1);
        expr opaque = expr::num(1);
        const auto push = [&](const expr& f) {
          try {
            (void)poly::from_expr(expand(f), x);
            pprod = pprod * f;
          } catch (const std::exception&) {
            opaque = opaque * f;
          }
        };
        if (t.is_mul())
          for (const expr& f : t.args()) push(f);
        else
          push(t);
        bool found = false;
        for (auto& [op, ps] : groups)
          if (op.same(opaque)) {
            ps = ps + pprod;
            found = true;
          }
        if (!found) groups.emplace_back(opaque, pprod);
        (void)shape_ok;
      }
      expr new_num = expr::num(0);
      bool all_divide = !groups.empty();
      for (const auto& [op, ps] : groups) {
        poly pg;
        try {
          pg = poly::from_expr(expand(ps), x);
        } catch (const std::exception&) {
          all_divide = false;
          break;
        }
        auto [q, r] = pg.divmod(pd_g);
        if (r.degree() >= 0) {
          all_divide = false;
          break;
        }
        new_num = new_num + q.to_expr(x) * op;
      }
      if (all_divide) return new_num;
    }
  }
  // divide factor-wise so shared factors cancel via pow merging
  // (num/mul{a,b} as pow(mul,-1) would block a*x/(2*x)-style cancels)
  if (den.is_mul()) {
    expr out = num;
    for (const expr& f : den.args()) out = out / f;
    return out;
  }
  return num / den;
}

expr canonical(const expr& e, const expr& x) {
  const expr plain = canonical_impl(e, x, false);
  if (plain.is_num() || plain.is_sym()) return plain;
  // The trial path is a different-but-equal canonical form, not a better
  // one: measured, enabling it unconditionally bought L4 (+11, factored
  // radical sums survive) and cost L7 (-7, changed forms changed HCE and
  // rerouted beams). Run both and keep the smaller — ties go to the
  // plain path, so the search's historical trajectories are preserved.
  const expr trial = canonical_impl(e, x, true);
  if (trial.same(plain)) return plain;
  return count_ops(trial) < count_ops(plain) ? trial : plain;
}

bool has_zero_neg_pow(const expr& e) {
  if (e.is_pow() && e.args()[0].is_num() && e.args()[0].value().is_zero() &&
      e.args()[1].is_num() && e.args()[1].value() < kZero)
    return true;
  for (const expr& a : e.args())
    if (has_zero_neg_pow(a)) return true;
  return false;
}

verdict equivalent(const expr& a, const expr& b, const expr& x) {
  if (has_zero_neg_pow(a) || has_zero_neg_pow(b)) return verdict::undecided;
  const expr c = canonical(a - b, x);
  if (c.is_num() && c.value() == kZero) return verdict::equivalent;

  std::map<std::string, double> env = parameter_env(a, b, x.name());
  int valid = 0;
  int witnesses = 0;
  for (const double p : kSamplePoints) {
    env[x.name()] = p;
    double va = 0.0, ea = 0.0;
    double vb = 0.0, eb = 0.0;
    if (!eval_with_bound(a, env, va, ea) || !eval_with_bound(b, env, vb, eb))
      continue;
    ++valid;
    const double scale = std::max(std::abs(va), std::abs(vb));
    const double tol = 1e-9 + 1e-9 * scale + 64.0 * (ea + eb);
    if (std::abs(va - vb) > tol) {
      // Confirm at a nearby point to rule out a conditioning fluke.
      env[x.name()] = p + 1e-3;
      double wa = 0.0, wea = 0.0;
      double wb = 0.0, web = 0.0;
      if (eval_with_bound(a, env, wa, wea) &&
          eval_with_bound(b, env, wb, web)) {
        const double wtol = 1e-9 +
                            1e-9 * std::max(std::abs(wa), std::abs(wb)) +
                            64.0 * (wea + web);
        if (std::abs(wa - wb) > wtol) ++witnesses;
      }
    }
  }
  if (witnesses >= kMinWitnesses && valid >= kMinValidPoints)
    return verdict::not_equivalent;
  return verdict::undecided;
}

verdict equivalent_mod_const(const expr& candidate, const expr& integrand,
                             const expr& x) {
  return equivalent(diff(candidate, x), integrand, x);
}

// ---------------------------------------------------- L9: check_odesol

namespace {

/** Substitute the candidate for the unknown y: Derivative(y(x), x...n)
    carriers become the candidate's nth derivative (whole-node, so the
    inner y(x) never escapes), then bare y(x) becomes the candidate.
    Precomputed derivative table keeps repeated carriers cheap. */
expr subst_y(const expr& e, const expr& x,
             const std::vector<expr>& cand_derivs) {
  if (e.is_fn() && e.name() == "Derivative" && e.args().size() >= 2 &&
      e.args()[0].is_fn() && e.args()[0].name() == "y") {
    std::size_t order = 0;
    bool all_x = true;
    for (std::size_t i = 1; i < e.args().size(); ++i) {
      all_x = all_x && e.args()[i].same(x);
      ++order;
    }
    if (all_x && order < cand_derivs.size()) return cand_derivs[order];
  }
  if (e.is_fn() && e.name() == "y" && e.args().size() == 1 &&
      e.args()[0].same(x))
    return cand_derivs[0];
  switch (e.k()) {
    case kind::num:
    case kind::sym:
      return e;
    case kind::fn: {
      std::vector<expr> mapped;
      mapped.reserve(e.args().size());
      for (const expr& a : e.args())
        mapped.push_back(subst_y(a, x, cand_derivs));
      return expr::fn(e.name(), std::move(mapped));
    }
    case kind::add: {
      expr o = expr::num(0);
      for (const expr& t : e.args()) o = o + subst_y(t, x, cand_derivs);
      return o;
    }
    case kind::mul: {
      expr o = expr::num(1);
      for (const expr& g : e.args()) o = o * subst_y(g, x, cand_derivs);
      return o;
    }
    case kind::pow:
      return subst_y(e.args()[0], x, cand_derivs)
          .pow(subst_y(e.args()[1], x, cand_derivs));
  }
  return e;
}

std::size_t max_y_order(const expr& e, const expr& x) {
  std::size_t best = 0;
  if (e.is_fn() && e.name() == "Derivative" && e.args().size() >= 2 &&
      e.args()[0].is_fn() && e.args()[0].name() == "y")
    best = e.args().size() - 1;
  for (const expr& a : e.args())
    best = std::max(best, max_y_order(a, x));
  return best;
}

bool contains_y(const expr& e) {
  if (e.is_fn() && e.name() == "y") return true;
  for (const expr& a : e.args())
    if (contains_y(a)) return true;
  return false;
}

}  // namespace

verdict check_odesol(const expr& eq, const expr& candidate, const expr& x) {
  // a candidate that still mentions y cannot be substituted-closed
  if (contains_y(candidate)) return verdict::undecided;
  expr lhs = eq;
  expr rhs = expr::num(0);
  if (eq.is_fn() && eq.name() == "Eq" && eq.args().size() == 2) {
    lhs = eq.args()[0];
    rhs = eq.args()[1];
  }
  const std::size_t order =
      std::max(max_y_order(lhs, x), max_y_order(rhs, x));
  std::vector<expr> cand_derivs{candidate};
  for (std::size_t k = 0; k < order; ++k)
    cand_derivs.push_back(diff(cand_derivs.back(), x));
  const expr slhs = subst_y(lhs, x, cand_derivs);
  const expr srhs = subst_y(rhs, x, cand_derivs);
  // any y left (e.g. an order beyond the table, or y(g(x)) composition)
  // is out of scope: honestly UNDECIDED, never guessed
  if (contains_y(slhs) || contains_y(srhs)) return verdict::undecided;
  return equivalent(slhs, srhs, x);
}

bool check_ic(const expr& candidate, const expr& x, double x0, double v,
              int order) {
  expr g = candidate;
  for (int k = 0; k < order; ++k) g = diff(g, x);
  std::map<std::string, double> env =
      parameter_env(g, expr::num(0), x.name());
  env[x.name()] = x0;
  double got = 0.0;
  if (!eval_at(g, env, got)) return false;
  return std::abs(got - v) <= 1e-9 + 1e-9 * std::max(std::abs(got),
                                                     std::abs(v));
}

}  // namespace ax::sym
