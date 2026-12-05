#include <ax/sym/calc.hpp>
#include <ax/sym/poly.hpp>

#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ax::sym {

namespace {

struct RatFnX {
  poly num;
  poly den{std::vector<rational>{rational(bigint(1))}};

  static RatFnX zero() { return RatFnX{poly{}, poly({rational(bigint(1))})}; }
  static RatFnX one() {
    return RatFnX{poly({rational(bigint(1))}), poly({rational(bigint(1))})};
  }
  static RatFnX from_rat(const rational& r) {
    if (r.is_zero()) return zero();
    return RatFnX{poly({r}), poly({rational(bigint(1))})};
  }

  bool is_zero() const { return num == poly{}; }

  static RatFnX make(poly n, poly d) {
    if (d == poly{}) throw std::domain_error("RatFnX: zero denominator");
    if (n == poly{}) return zero();
    poly g = gcd(n, d);
    if (g.degree() >= 1) {
      n = n.divmod(g).first;
      d = d.divmod(g).first;
    }
    const rational ld = d.coeff(static_cast<std::size_t>(d.degree()));
    if (!(ld == rational(bigint(1)))) {
      const poly inv_ld({rational(bigint(1)) / ld});
      n = n * inv_ld;
      d = d * inv_ld;
    }
    return RatFnX{std::move(n), std::move(d)};
  }

  friend RatFnX operator+(const RatFnX& a, const RatFnX& b) {
    if (a.is_zero()) return b;
    if (b.is_zero()) return a;
    return make(a.num * b.den + b.num * a.den, a.den * b.den);
  }
  friend RatFnX operator-(const RatFnX& a, const RatFnX& b) {
    if (b.is_zero()) return a;
    return make(a.num * b.den - b.num * a.den, a.den * b.den);
  }
  friend RatFnX operator*(const RatFnX& a, const RatFnX& b) {
    if (a.is_zero() || b.is_zero()) return zero();
    return make(a.num * b.num, a.den * b.den);
  }
  RatFnX inv() const { return make(den, num); }
  friend RatFnX operator/(const RatFnX& a, const RatFnX& b) {
    return a * b.inv();
  }
};

struct PolyT {
  std::vector<RatFnX> c;

  void trim() {
    while (!c.empty() && c.back().is_zero()) c.pop_back();
  }
  int deg() const { return static_cast<int>(c.size()) - 1; }
  bool is_zero() const { return c.empty(); }
  RatFnX coeff(std::size_t k) const {
    return (k < c.size()) ? c[k] : RatFnX::zero();
  }

  static PolyT constant(RatFnX v) {
    PolyT p;
    if (!v.is_zero()) p.c.push_back(std::move(v));
    return p;
  }

  friend PolyT operator+(const PolyT& a, const PolyT& b) {
    PolyT out;
    const std::size_t n = std::max(a.c.size(), b.c.size());
    out.c.resize(n);
    for (std::size_t i = 0; i < n; ++i) out.c[i] = a.coeff(i) + b.coeff(i);
    out.trim();
    return out;
  }
  friend PolyT operator-(const PolyT& a, const PolyT& b) {
    PolyT out;
    const std::size_t n = std::max(a.c.size(), b.c.size());
    out.c.resize(n);
    for (std::size_t i = 0; i < n; ++i) out.c[i] = a.coeff(i) - b.coeff(i);
    out.trim();
    return out;
  }
  friend PolyT operator*(const PolyT& a, const PolyT& b) {
    if (a.is_zero() || b.is_zero()) return PolyT{};
    PolyT out;
    out.c.assign(a.c.size() + b.c.size() - 1U, RatFnX::zero());
    for (std::size_t i = 0; i < a.c.size(); ++i) {
      if (a.c[i].is_zero()) continue;
      for (std::size_t j = 0; j < b.c.size(); ++j) {
        if (b.c[j].is_zero()) continue;
        out.c[i + j] = out.c[i + j] + (a.c[i] * b.c[j]);
      }
    }
    out.trim();
    return out;
  }
  std::pair<PolyT, PolyT> divmod(const PolyT& d) const {
    if (d.is_zero()) throw std::domain_error("PolyT::divmod by zero");
    PolyT rem = *this;
    const int dd = d.deg();
    if (rem.deg() < dd) return {PolyT{}, rem};
    PolyT quo;
    quo.c.assign(static_cast<std::size_t>(rem.deg() - dd + 1), RatFnX::zero());
    const RatFnX inv_lead = d.c[static_cast<std::size_t>(dd)].inv();
    while (!rem.is_zero() && rem.deg() >= dd) {
      const int shift = rem.deg() - dd;
      const RatFnX factor = rem.c.back() * inv_lead;
      quo.c[static_cast<std::size_t>(shift)] = factor;
      for (int j = 0; j <= dd; ++j) {
        const auto idx = static_cast<std::size_t>(shift + j);
        rem.c[idx] = rem.c[idx] - factor * d.c[static_cast<std::size_t>(j)];
      }
      rem.trim();
    }
    quo.trim();
    return {std::move(quo), std::move(rem)};
  }
};

std::optional<std::pair<PolyT, PolyT>> as_bivariate_ratfn(
    const expr& e, const expr& x_sym, const expr& t_sym) {
  if (e.is_num()) {
    return std::pair{PolyT::constant(RatFnX::from_rat(e.value())),
                     PolyT::constant(RatFnX::one())};
  }
  if (e.same(x_sym)) {
    RatFnX rx = RatFnX::make(poly({rational{}, rational(bigint(1))}),
                             poly({rational(bigint(1))}));
    return std::pair{PolyT::constant(std::move(rx)),
                     PolyT::constant(RatFnX::one())};
  }
  if (e.same(t_sym)) {
    PolyT pt;
    pt.c = {RatFnX::zero(), RatFnX::one()};
    return std::pair{std::move(pt), PolyT::constant(RatFnX::one())};
  }
  if (e.is_sym() || e.is_fn()) return std::nullopt;
  if (e.is_add()) {
    PolyT num = PolyT{};
    PolyT den = PolyT::constant(RatFnX::one());
    for (const expr& arg : e.args()) {
      auto sub = as_bivariate_ratfn(arg, x_sym, t_sym);
      if (!sub) return std::nullopt;
      num = num * sub->second + sub->first * den;
      den = den * sub->second;
      if (den.is_zero()) return std::nullopt;
    }
    return std::pair{std::move(num), std::move(den)};
  }
  if (e.is_mul()) {
    PolyT num = PolyT::constant(RatFnX::one());
    PolyT den = PolyT::constant(RatFnX::one());
    for (const expr& arg : e.args()) {
      auto sub = as_bivariate_ratfn(arg, x_sym, t_sym);
      if (!sub) return std::nullopt;
      num = num * sub->first;
      den = den * sub->second;
      if (den.is_zero()) return std::nullopt;
    }
    return std::pair{std::move(num), std::move(den)};
  }
  if (e.is_pow()) {
    const expr& base = e.args()[0];
    const expr& exp_e = e.args()[1];
    if (!exp_e.is_num() || !(exp_e.value().den() == bigint(1)))
      return std::nullopt;
    const bigint& n_exp = exp_e.value().num();
    if (n_exp < bigint(-16) || bigint(16) < n_exp) return std::nullopt;
    long long k = 0;
    for (int cand = -16; cand <= 16; ++cand) {
      if (n_exp == bigint(cand)) {
        k = cand;
        break;
      }
    }
    if (k == 0) {
      return std::pair{PolyT::constant(RatFnX::one()),
                       PolyT::constant(RatFnX::one())};
    }
    auto sub = as_bivariate_ratfn(base, x_sym, t_sym);
    if (!sub) return std::nullopt;
    PolyT b_num = (k > 0) ? sub->first : sub->second;
    PolyT b_den = (k > 0) ? sub->second : sub->first;
    if (b_den.is_zero()) return std::nullopt;
    const long long ak = (k > 0) ? k : -k;
    PolyT p_num = PolyT::constant(RatFnX::one());
    PolyT p_den = PolyT::constant(RatFnX::one());
    for (long long i = 0; i < ak; ++i) {
      p_num = p_num * b_num;
      p_den = p_den * b_den;
    }
    return std::pair{std::move(p_num), std::move(p_den)};
  }
  return std::nullopt;
}

/** Exact algebraic trace sum_{R(t)=0} d_body(s, t) over Q(s)[t]/(R(t)) using
    extended Euclidean inversion + Newton-Girard power sums. */
std::optional<expr> try_eval_rootsum_trace(const expr& r_expr,
                                           const expr& t_sym,
                                           const expr& d_body,
                                           const expr& s) {
  if (!t_sym.is_sym()) return std::nullopt;
  poly r_q;
  try {
    r_q = poly::from_expr(r_expr, t_sym);
  } catch (const std::exception&) {
    return std::nullopt;
  }
  const int d = r_q.degree();
  if (d < 1 || d > 16) return std::nullopt;
  // Require squarefree defining polynomial R(t) in Q[t].
  if (gcd(r_q, r_q.derivative()).degree() != 0) return std::nullopt;
  const rational lead_r = r_q.coeff(static_cast<std::size_t>(d));
  const poly r_monic = r_q * poly({rational(bigint(1)) / lead_r});

  try {
    auto pq = as_bivariate_ratfn(d_body, s, t_sym);
    if (!pq || pq->second.is_zero()) return std::nullopt;

    PolyT mod_t;
    mod_t.c.resize(static_cast<std::size_t>(d + 1));
    for (int i = 0; i <= d; ++i) {
      mod_t.c[static_cast<std::size_t>(i)] =
          RatFnX::from_rat(r_monic.coeff(static_cast<std::size_t>(i)));
    }

    PolyT a_rem = pq->first.divmod(mod_t).second;
    PolyT b_rem = pq->second.divmod(mod_t).second;
    if (b_rem.is_zero()) return std::nullopt;
    if (a_rem.is_zero()) return expr::num(0);

    // Extended GCD in Q(s)[t]: invert b_rem modulo mod_t.
    PolyT r0 = mod_t;
    PolyT r1 = b_rem;
    PolyT t0 = PolyT{};
    PolyT t1 = PolyT::constant(RatFnX::one());
    while (!r1.is_zero()) {
      auto [q_div, rem] = r0.divmod(r1);
      r0 = std::move(r1);
      r1 = std::move(rem);
      PolyT next_t = t0 - q_div * t1;
      t0 = std::move(t1);
      t1 = std::move(next_t);
    }
    if (r0.deg() != 0) return std::nullopt;  // non-coprime denominator
    const PolyT b_inv =
        t0 * PolyT::constant(r0.c[0].inv());
    const PolyT h_mod = (a_rem * b_inv).divmod(mod_t).second;

    // Newton-Girard power sums S_0..S_{d-1} in Q for monic r_monic(t):
    std::vector<rational> p_sums(static_cast<std::size_t>(d));
    p_sums[0] = rational(bigint(d));
    for (int k = 1; k < d; ++k) {
      rational acc{};
      for (int j = 1; j < k; ++j) {
        acc = acc + r_monic.coeff(static_cast<std::size_t>(d - j)) *
                        p_sums[static_cast<std::size_t>(k - j)];
      }
      acc = acc + rational(bigint(k)) *
                      r_monic.coeff(static_cast<std::size_t>(d - k));
      p_sums[static_cast<std::size_t>(k)] = -acc;
    }

    RatFnX trace_val = RatFnX::zero();
    for (int k = 0; k <= h_mod.deg() && k < d; ++k) {
      const rational& sk = p_sums[static_cast<std::size_t>(k)];
      if (sk.is_zero()) continue;
      trace_val = trace_val +
                  h_mod.coeff(static_cast<std::size_t>(k)) *
                      RatFnX::from_rat(sk);
    }
    if (trace_val.is_zero()) return expr::num(0);
    if (trace_val.den == poly({rational(bigint(1))})) {
      return trace_val.num.to_expr(s);
    }
    return trace_val.num.to_expr(s) / trace_val.den.to_expr(s);
  } catch (const std::exception&) {
    return std::nullopt;
  }
}

/** Derivative of fn(name, u) w.r.t. u (outer derivative, chain rule applies
    the du factor at the call site). */
expr fn_outer_derivative(const std::string& name, const expr& u) {
  if (name == "sin") return expr::fn("cos", u);
  if (name == "cos") return -expr::fn("sin", u);
  if (name == "tan")
    return expr::num(1) + expr::fn("tan", u).pow(expr::num(2));
  if (name == "exp") return expr::fn("exp", u);
  if (name == "log") return u.pow(expr::num(-1));
  if (name == "sqrt")
    return expr::num(rational(bigint(1), bigint(2))) *
           u.pow(expr::num(rational(bigint(-1), bigint(2))));
  if (name == "atan")  // 1/(1+u^2)
    return (expr::num(1) + u.pow(expr::num(2))).pow(expr::num(-1));
  if (name == "asin")  // 1/sqrt(1-u^2)
    return (expr::num(1) - u.pow(expr::num(2)))
        .pow(expr::num(rational(bigint(-1), bigint(2))));
  if (name == "acos")  // -1/sqrt(1-u^2)
    return -((expr::num(1) - u.pow(expr::num(2)))
                 .pow(expr::num(rational(bigint(-1), bigint(2)))));
  throw std::logic_error("diff: unknown function " + name);
}

}  // namespace

expr diff(const expr& e, const expr& s) {
  if (!s.is_sym()) throw std::invalid_argument("diff: s must be a symbol");
  if (e.same(s)) return expr::num(1);
  if (e.is_num() || e.is_sym()) return expr::num(0);
  if (e.is_add()) {
    expr sum = expr::num(0);
    for (const expr& t : e.args()) sum = sum + diff(t, s);
    return sum;
  }
  if (e.is_mul()) {
    // n-ary product rule: sum over i of (d f_i) * prod_{j != i} f_j
    const auto fs = e.args();
    expr sum = expr::num(0);
    for (std::size_t i = 0; i < fs.size(); ++i) {
      expr term = diff(fs[i], s);
      for (std::size_t j = 0; j < fs.size(); ++j)
        if (j != i) term = term * fs[j];
      sum = sum + term;
    }
    return sum;
  }
  if (e.is_pow()) {
    const expr& u = e.args()[0];
    const expr& v = e.args()[1];
    const expr du = diff(u, s);
    const expr dv = diff(v, s);
    if (dv.same(expr::num(0))) {
      // power rule: d(u^v) = v u^(v-1) du
      return v * u.pow(v - expr::num(1)) * du;
    }
    // general: u^v (dv log u + v du / u)
    return e * (dv * expr::fn("log", u) + v * du / u);
  }
  // Unevaluated carriers (Phase C search states):
  if (e.is_fn() && e.name() == "Integral") {
    // d/dx Integral(f, ..., x, ...) = drop matching integration variable;
    // this is the verify identity that never asks anyone to integrate.
    const auto a = e.args();
    for (std::size_t i = a.size(); i-- > 1;) {
      if (a[i].same(s)) {
        if (a.size() == 2) return a[0];
        std::vector<expr> rem;
        rem.reserve(a.size() - 1);
        for (std::size_t j = 0; j < a.size(); ++j)
          if (j != i) rem.push_back(a[j]);
        return expr::fn("Integral", std::move(rem));
      }
    }
    // independent variable: differentiate under the integral sign
    const expr df = diff(a[0], s);
    if (df.same(expr::num(0))) return expr::num(0);
    std::vector<expr> mapped(a.begin(), a.end());
    mapped[0] = df;
    return expr::fn("Integral", std::move(mapped));
  }
  if (e.is_fn() && e.name() == "Subs") {
    // chain rule through the carrier: d/dx Subs(F, u, g) =
    // Subs(dF/du, u, g) * dg/dx + (if x != u) Subs(dF/dx, u, g)
    const expr inner = diff(e.args()[0], e.args()[1]);
    expr res = expr::subs_carrier(inner, e.args()[1], e.args()[2]) *
               diff(e.args()[2], s);
    if (!s.same(e.args()[1])) {
      const expr explicit_d = diff(e.args()[0], s);
      if (!explicit_d.same(expr::num(0)))
        res = res + expr::subs_carrier(explicit_d, e.args()[1], e.args()[2]);
    }
    return res;
  }
  if (e.is_fn() && e.name() == "Derivative") {
    // stays symbolic: append a derivative wrapper (resolved by doit
    // upstream, never differentiated through here)
    return expr::derivative(e, s);
  }
  if (e.is_fn() && e.name() == "RootSum" && e.args().size() == 3) {
    const expr& r_poly = e.args()[0];
    const expr& t_sym = e.args()[1];
    const expr& body = e.args()[2];
    if (s.same(t_sym)) return expr::num(0);
    const expr d_body = diff(body, s);
    if (d_body.same(expr::num(0))) return expr::num(0);
    if (auto traced = try_eval_rootsum_trace(r_poly, t_sym, d_body, s)) {
      return *traced;
    }
    return expr::fn("RootSum", std::vector<expr>{r_poly, t_sym, d_body});
  }
  // fn: chain rule
  const expr& u = e.args()[0];
  return fn_outer_derivative(e.name(), u) * diff(u, s);
}

}  // namespace ax::sym
