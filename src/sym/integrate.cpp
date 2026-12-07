#include <ax/sym/budget.hpp>
#include <ax/sym/calc.hpp>
#include <ax/sym/count_ops.hpp>
#include <ax/sym/expand.hpp>
#include <ax/sym/integrate.hpp>
#include <ax/sym/oracle.hpp>
#include <ax/sym/poly.hpp>

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ax::sym {

namespace {

constexpr int kmax_parts_depth = 3;  ///< integration-by-parts recursion cap

bool depends_on(const expr& e, const expr& x) {
  if (e.same(x)) return true;
  for (const expr& a : e.args())
    if (depends_on(a, x)) return true;
  return false;
}

/** e == a*x + b with rational a != 0? */
std::optional<rational> linear_coefficient(const expr& e, const expr& x) {
  auto term_coeff = [&](const expr& t) -> std::optional<rational> {
    if (t.same(x)) return rational(bigint(1));
    if (t.is_mul()) {
      const auto fs = t.args();
      if (fs.size() == 2 && fs[0].is_num() && fs[1].same(x))
        return fs[0].value();
    }
    return std::nullopt;
  };
  if (auto c = term_coeff(e)) return c;
  if (e.is_add()) {
    std::optional<rational> coeff;
    for (const expr& t : e.args()) {
      if (!depends_on(t, x)) continue;
      if (coeff) return std::nullopt;
      coeff = term_coeff(t);
      if (!coeff) return std::nullopt;
    }
    return coeff;
  }
  return std::nullopt;
}

expr inv(const rational& a) { return expr::num(rational(bigint(1)) / a); }

constexpr long long kmax_poly_exponent = 512;  ///< from_expr degree guard

bool exponents_bounded(const expr& e) {
  if (e.is_pow() && e.args()[1].is_num()) {
    const rational& n = e.args()[1].value();
    if (n.den() == bigint(1) && abs(n.num()) > bigint(kmax_poly_exponent))
      return false;
  }
  for (const expr& a : e.args())
    if (!exponents_bounded(a)) return false;
  return true;
}

/** poly::from_expr with cost and exception guards. */
std::optional<poly> try_poly(const expr& e, const expr& x) {
  if (!exponents_bounded(e)) return std::nullopt;
  try {
    return poly::from_expr(e, x);
  } catch (const std::invalid_argument&) {
    return std::nullopt;
  } catch (const std::overflow_error&) {
    return std::nullopt;
  }
}

expr rat(long long n, long long d = 1) {
  return expr::num(rational(bigint(n), bigint(d)));
}

/** Table antiderivative of fn(name, u), du absorbed by the caller. */
std::optional<expr> fn_table(const std::string& name, const expr& u) {
  if (name == "sin") return -(expr::fn("cos", u));
  if (name == "cos") return expr::fn("sin", u);
  if (name == "tan") return -(expr::fn("log", expr::fn("cos", u)));
  if (name == "exp") return expr::fn("exp", u);
  if (name == "log") return u * expr::fn("log", u) - u;
  if (name == "sqrt")
    return rat(2, 3) * u.pow(rat(3, 2));
  return std::nullopt;
}

/** Antiderivative of u^n d u. */
std::optional<expr> pow_table(const expr& u, const rational& n) {
  if (n == rational(bigint(-1))) return expr::fn("log", u);
  const rational n1 = n + rational(bigint(1));
  return u.pow(expr::num(n1)) * expr::num(rational(bigint(1)) / n1);
}

std::optional<expr> integrate_impl(const expr& e, const expr& x, int depth,
                                   bool allow_rootsum = false);

// ---------------------------------------------------------------- core rules

std::optional<expr> integrate_pow_core(const expr& base, const expr& ex,
                                       const expr& x) {
  if (depends_on(ex, x) || !ex.is_num()) return std::nullopt;
  const auto a = linear_coefficient(base, x);
  if (!a) return std::nullopt;
  auto t = pow_table(base, ex.value());
  if (!t) return std::nullopt;
  return *t * inv(*a);
}

std::optional<expr> integrate_core(const expr& e, const expr& x, int depth,
                                   bool allow_rootsum = false) {
  if (!depends_on(e, x)) return e * x;
  if (e.same(x)) return rat(1, 2) * x.pow(expr::num(2));
  if (e.is_add()) {
    expr sum = expr::num(0);
    for (const expr& t : e.args()) {
      auto part = integrate_impl(t, x, depth, allow_rootsum);
      if (!part) return std::nullopt;
      sum = sum + *part;
    }
    return sum;
  }
  if (e.is_mul()) {
    // pull x-free factors out; a single dependent factor recurses
    expr c = expr::num(1);
    std::vector<expr> dep;
    for (const expr& f : e.args()) {
      if (depends_on(f, x))
        dep.push_back(f);
      else
        c = c * f;
    }
    if (dep.size() == 1) {
      auto part = integrate_impl(dep[0], x, depth, allow_rootsum);
      if (part) return c * *part;
    }
    return std::nullopt;  // products of dependents: heuristics
  }
  if (e.is_pow()) return integrate_pow_core(e.args()[0], e.args()[1], x);
  if (e.is_fn()) {
    const expr& u = e.args()[0];
    if (const auto a = linear_coefficient(u, x)) {
      auto t = fn_table(e.name(), u);
      if (t) return *t * inv(*a);
    }
    return std::nullopt;
  }
  return std::nullopt;
}

// ------------------------------------------------------------ u-substitution

/** c with h == c * d (c x-free), matched structurally or via exact
    polynomial division. */
std::optional<expr> constant_ratio(const expr& h, const expr& d,
                                   const expr& x) {
  if (h.same(d)) return expr::num(1);
  auto split_num = [](const expr& e) -> std::pair<rational, expr> {
    if (e.is_mul()) {
      const auto fs = e.args();
      if (fs[0].is_num()) {
        expr rest = expr::num(1);
        for (std::size_t i = 1; i < fs.size(); ++i) rest = rest * fs[i];
        return {fs[0].value(), rest};
      }
    }
    return {rational(bigint(1)), e};
  };
  auto [ch, rh] = split_num(h);
  auto [cd, rd] = split_num(d);
  if (rh.same(rd)) return expr::num(ch / cd);
  const auto ph = try_poly(h, x);
  const auto pd = try_poly(d, x);
  if (ph && pd && pd->degree() >= 0) {
    auto [q, rem] = ph->divmod(*pd);
    if (rem == poly{} && q.degree() == 0) return expr::num(q.coeff(0));
  }
  return std::nullopt;
}

std::optional<expr> integrate_usub(const expr& e, const expr& x) {
  if (!e.is_mul()) return std::nullopt;
  std::vector<expr> dep;
  expr cfree = expr::num(1);
  for (const expr& f : e.args()) {
    if (depends_on(f, x))
      dep.push_back(f);
    else
      cfree = cfree * f;
  }
  if (dep.size() < 2) return std::nullopt;
  for (std::size_t i = 0; i < dep.size(); ++i) {
    // candidate composite factor: fn(g) or g^n with non-trivial inner g
    const expr& f = dep[i];
    expr g = expr::num(0);
    std::optional<expr> table;
    if (f.is_fn() && depends_on(f.args()[0], x)) {
      g = f.args()[0];
      table = fn_table(f.name(), g);
    } else if (f.is_pow() && f.args()[1].is_num() &&
               depends_on(f.args()[0], x)) {
      g = f.args()[0];
      table = pow_table(g, f.args()[1].value());
    }
    if (!table) continue;
    expr h = expr::num(1);
    for (std::size_t j = 0; j < dep.size(); ++j)
      if (j != i) h = h * dep[j];
    const expr dg = diff(g, x);
    if (const auto c = constant_ratio(h, dg, x)) return cfree * *c * *table;
  }
  return std::nullopt;
}

// ------------------------------------------------------- partial fractions

/** Gaussian elimination over rationals; a is n x (n+1) augmented. */
std::optional<std::vector<rational>> gauss_rational(
    std::vector<std::vector<rational>> a) {
  const std::size_t n = a.size();
  for (std::size_t col = 0; col < n; ++col) {
    std::size_t piv = col;
    while (piv < n && a[piv][col].is_zero()) ++piv;
    if (piv == n) return std::nullopt;
    std::swap(a[col], a[piv]);
    for (std::size_t r = 0; r < n; ++r) {
      if (r == col || a[r][col].is_zero()) continue;
      const rational f = a[r][col] / a[col][col];
      for (std::size_t k = col; k <= n; ++k)
        a[r][k] = a[r][k] - f * a[col][k];
    }
  }
  std::vector<rational> sol(n);
  for (std::size_t i = 0; i < n; ++i) sol[i] = a[i][n] / a[i][i];
  return sol;
}

/** Exact determinant of an n x n matrix over Q via Gaussian elimination. */
rational det_rational(std::vector<std::vector<rational>> m) {
  const std::size_t n = m.size();
  if (n == 0) return rational(bigint(1));
  rational sign(bigint(1));
  rational det(bigint(1));
  for (std::size_t col = 0; col < n; ++col) {
    std::size_t piv = col;
    while (piv < n && m[piv][col].is_zero()) ++piv;
    if (piv == n) return rational{};
    if (piv != col) {
      std::swap(m[col], m[piv]);
      sign = -sign;
    }
    const rational diag = m[col][col];
    det = det * diag;
    for (std::size_t r = col + 1; r < n; ++r) {
      if (m[r][col].is_zero()) continue;
      const rational factor = m[r][col] / diag;
      m[r][col] = rational{};
      for (std::size_t k = col + 1; k < n; ++k) {
        m[r][k] = m[r][k] - factor * m[col][k];
      }
    }
  }
  return sign * det;
}

/** Exact bigint square root when n >= 0 is a perfect square, else nullopt.
    Pure bigint binary search — zero double precision limits. */
std::optional<bigint> bigint_isqrt_exact(const bigint& n) {
  if (n.is_negative()) return std::nullopt;
  if (n.is_zero()) return bigint(0);
  unsigned bit_hi = 1;
  while (!(n >> bit_hi).is_zero()) bit_hi *= 2;
  bigint lo = bigint(1) << ((bit_hi / 4 > 0) ? (bit_hi / 4 - 1) : 0);
  bigint hi = bigint(1) << (bit_hi / 2 + 1);
  while (lo <= hi) {
    const bigint mid = (lo + hi) >> 1;
    const bigint sq = mid * mid;
    if (sq == n) return mid;
    if (sq < n)
      lo = mid + bigint(1);
    else
      hi = mid - bigint(1);
  }
  return std::nullopt;
}

std::optional<rational> rational_sqrt_exact(const rational& r) {
  if (r < rational{}) return std::nullopt;
  const auto pn = bigint_isqrt_exact(r.num());
  const auto pd = bigint_isqrt_exact(r.den());
  if (!pn || !pd) return std::nullopt;
  return rational(*pn, *pd);
}

/** Exact rational expr when r is a rational square; sqrt(r) atom otherwise. */
expr sqrt_expr_of(const rational& r) {
  if (const auto sr = rational_sqrt_exact(r)) return expr::num(*sr);
  return expr::fn("sqrt", expr::num(r));
}

bool is_univariate_rational(const expr& e, const expr& x) {
  switch (e.k()) {
    case kind::num:
      return true;
    case kind::sym:
      return e.same(x);
    case kind::fn:
      return false;
    case kind::add:
    case kind::mul: {
      for (const expr& a : e.args())
        if (!is_univariate_rational(a, x)) return false;
      return true;
    }
    case kind::pow: {
      if (!is_univariate_rational(e.args()[0], x)) return false;
      return e.args()[1].is_num() && e.args()[1].value().den() == bigint(1) &&
             abs(e.args()[1].value().num()) <= bigint(kmax_poly_exponent);
    }
  }
  return false;
}

/** Split a general univariate rational expression e(x) (including sums of
    fractions) into coprime numerator and monic denominator polynomials. */
bool as_rational_function(const expr& e, const expr& x, poly& p, poly& q) {
  if (!is_univariate_rational(e, x)) return false;
  expr c = e;
  if (e.is_add()) {
    try {
      c = canonical(e, x);
    } catch (const std::exception&) {
      return false;
    }
  }
  expr num_e = expr::num(1), den_e = expr::num(1);
  auto classify = [&](const expr& f) {
    if (f.is_num()) {
      num_e = num_e * expr::num(rational(f.value().num(), bigint(1)));
      if (!(f.value().den() == bigint(1)))
        den_e = den_e * expr::num(rational(f.value().den(), bigint(1)));
      return;
    }
    if (f.is_pow() && f.args()[1].is_num()) {
      const rational& n = f.args()[1].value();
      if (n.den() == bigint(1) && n.num().is_negative()) {
        const rational pos = -n;
        den_e = den_e * (pos == rational(bigint(1))
                             ? f.args()[0]
                             : f.args()[0].pow(expr::num(pos)));
        return;
      }
    }
    num_e = num_e * f;
  };
  if (c.is_mul())
    for (const expr& f : c.args()) classify(f);
  else
    classify(c);
  const auto pn = try_poly(expand(num_e), x);
  const auto pq = try_poly(expand(den_e), x);
  if (!pn || !pq || pq->degree() < 1) return false;
  poly g = gcd(*pn, *pq);
  p = (g.degree() >= 1) ? pn->divmod(g).first : *pn;
  q = (g.degree() >= 1) ? pq->divmod(g).first : *pq;
  if (q.degree() < 0) return false;
  const rational lead = q.coeff(static_cast<std::size_t>(q.degree()));
  if (lead.is_zero()) return false;
  if (!(lead == rational(bigint(1)))) {
    const poly scale({rational(bigint(1)) / lead});
    p = p * scale;
    q = q * scale;
  }
  return true;
}

/** Integrate (b1*x + b0) / (x^2 + qb*x + qc) where qb^2 - 4*qc != 0. */
expr integrate_monic_quadratic(const rational& b1, const rational& b0,
                               const rational& qb, const rational& qc,
                               const expr& x) {
  const rational kZero{};
  const rational kHalf(bigint(1), bigint(2));
  const rational kTwo(bigint(2));
  const rational kFour(bigint(4));
  expr out = expr::num(0);
  const expr quad_e = x.pow(expr::num(2)) + expr::num(qb) * x + expr::num(qc);
  if (!b1.is_zero()) {
    out = out + expr::num(b1 * kHalf) * expr::fn("log", quad_e);
  }
  // Remainder numerator: c_rem = b0 - b1*qb/2
  const rational c_rem = b0 - b1 * qb * kHalf;
  if (c_rem.is_zero()) return out;

  const rational disc = qb * qb - kFour * qc;
  const expr two_x_b = expr::num(kTwo) * x + expr::num(qb);
  if (disc < kZero) {
    // Irreducible over R: int c_rem/(x^2+qb*x+qc) = (2*c_rem/s)*atan((2x+qb)/s)
    // where s = sqrt(4*qc - qb^2).
    const expr s = sqrt_expr_of(-disc);
    out = out + (expr::num(kTwo * c_rem) / s) * expr::fn("atan", two_x_b / s);
  } else {
    // Real irrational roots: (c_rem/s) * (log(2x+qb - s) - log(2x+qb + s))
    // where s = sqrt(qb^2 - 4*qc).
    const expr s = sqrt_expr_of(disc);
    out = out + (expr::num(c_rem) / s) *
                    (expr::fn("log", two_x_b - s) - expr::fn("log", two_x_b + s));
  }
  return out;
}

/** Factor a monic squarefree quartic x^4 + p3*x^3 + p2*x^2 + p1*x + p0 (with
    no rational linear roots) into two monic quadratics over Q via Descartes'
    cubic resolvent, if reducible over Q. */
std::optional<std::pair<poly, poly>> factor_monic_quartic_over_q(
    const poly& v) {
  if (v.degree() != 4) return std::nullopt;
  const rational kOne(bigint(1));
  const rational p0 = v.coeff(0);
  const rational p1 = v.coeff(1);
  const rational p2 = v.coeff(2);
  const rational p3 = v.coeff(3);

  // Depress x = y - s, s = p3 / 4 => y^4 + P*y^2 + Q*y + S
  const rational s = p3 * rational(bigint(1), bigint(4));
  const rational s2 = s * s;
  const rational s3 = s2 * s;
  const rational s4 = s2 * s2;
  // Direct exact evaluation of v(y - s) coefficients:
  // v(y - s) = (y-s)^4 + p3*(y-s)^3 + p2*(y-s)^2 + p1*(y-s) + p0
  const rational c_y2 =
      rational(bigint(6)) * s2 - rational(bigint(3)) * p3 * s + p2;
  const rational c_y1 =
      rational(bigint(-4)) * s3 + rational(bigint(3)) * p3 * s2 -
      rational(bigint(2)) * p2 * s + p1;
  const rational c_y0 = s4 - p3 * s3 + p2 * s2 - p1 * s + p0;

  // Biquadratic y^4 + c_y2*y^2 + c_y0 with u = 0:
  if (c_y1.is_zero()) {
    const rational bdisc = c_y2 * c_y2 - rational(bigint(4)) * c_y0;
    if (const auto delta = rational_sqrt_exact(bdisc)) {
      const rational v0 = (c_y2 - *delta) * rational(bigint(1), bigint(2));
      const rational w0 = (c_y2 + *delta) * rational(bigint(1), bigint(2));
      // Unshift y = x + s: (x + s)^2 + v0 = x^2 + 2*s*x + (s^2 + v0)
      poly q1({s2 + v0, rational(bigint(2)) * s, kOne});
      poly q2({s2 + w0, rational(bigint(2)) * s, kOne});
      if (q1 * q2 == v) return std::make_pair(std::move(q1), std::move(q2));
    }
  }

  // Descartes resolvent cubic for z = u^2 > 0:
  // z^3 + 2*c_y2*z^2 + (c_y2^2 - 4*c_y0)*z - c_y1^2 = 0
  const poly resolvent({-(c_y1 * c_y1),
                        c_y2 * c_y2 - rational(bigint(4)) * c_y0,
                        rational(bigint(2)) * c_y2, kOne});
  std::vector<rational> z_roots;
  try {
    z_roots = resolvent.rational_roots();
  } catch (const std::overflow_error&) {
    return std::nullopt;
  }
  for (const rational& z : z_roots) {
    if (!(rational{} < z)) continue;
    const auto u = rational_sqrt_exact(z);
    if (!u || u->is_zero()) continue;
    const rational v0 =
        (c_y2 + z - c_y1 / *u) * rational(bigint(1), bigint(2));
    const rational w0 =
        (c_y2 + z + c_y1 / *u) * rational(bigint(1), bigint(2));
    // (y^2 + u*y + v0)|_{y=x+s} = x^2 + (2s + u)x + (s^2 + u*s + v0)
    // (y^2 - u*y + w0)|_{y=x+s} = x^2 + (2s - u)x + (s^2 - u*s + w0)
    poly q1({s2 + (*u) * s + v0, rational(bigint(2)) * s + *u, kOne});
    poly q2({s2 - (*u) * s + w0, rational(bigint(2)) * s - *u, kOne});
    if (q1 * q2 == v) return std::make_pair(std::move(q1), std::move(q2));
  }
  return std::nullopt;
}

std::optional<expr> d5_gcd_rootsum(const poly& q, const poly& a_rem,
                                   const poly& s_mod, const expr& x,
                                   const expr& t_sym) {
  const int ds = s_mod.degree();
  if (ds <= 0) return expr::num(0);
  if (ds == 1) {
    const rational c = -s_mod.coeff(0) / s_mod.coeff(1);
    if (c.is_zero()) return expr::num(0);
    poly g_c = gcd(q, a_rem - poly({c}) * q.derivative());
    if (g_c.degree() < 1) return expr::num(0);
    return expr::num(c) * expr::fn("log", g_c.to_expr(x));
  }

  // Polynomials in (Q[t]/(s_mod))[x]: c_x[k] is a poly in t of degree < ds.
  auto trim_x = [](std::vector<poly>& px) {
    while (!px.empty() && px.back() == poly{}) px.pop_back();
  };
  auto mod_s = [&](const poly& pt) -> poly {
    return (pt.degree() >= ds) ? pt.divmod(s_mod).second : pt;
  };

  std::vector<poly> ax(static_cast<std::size_t>(q.degree() + 1));
  for (int i = 0; i <= q.degree(); ++i) {
    ax[static_cast<std::size_t>(i)] =
        poly({q.coeff(static_cast<std::size_t>(i))});
  }
  trim_x(ax);

  const poly dq = q.derivative();
  const int db_max = std::max(a_rem.degree(), dq.degree());
  std::vector<poly> bx(static_cast<std::size_t>(db_max + 1));
  for (int i = 0; i <= db_max; ++i) {
    const rational ai =
        (i <= a_rem.degree()) ? a_rem.coeff(static_cast<std::size_t>(i))
                              : rational{};
    const rational dqi =
        (i <= dq.degree()) ? dq.coeff(static_cast<std::size_t>(i)) : rational{};
    bx[static_cast<std::size_t>(i)] = mod_s(poly({ai, -dqi}));
  }
  trim_x(bx);

  while (!bx.empty()) {
    const poly lead_b = bx.back();
    // Extended Euclidean GCD of (lead_b, s_mod) in Q[t]:
    poly r0 = s_mod;
    poly r1 = lead_b;
    poly t0{};
    poly t1({rational(bigint(1))});
    while (!(r1 == poly{})) {
      auto [q_div, rem] = r0.divmod(r1);
      r0 = std::move(r1);
      r1 = std::move(rem);
      poly next_t = t0 - q_div * t1;
      t0 = std::move(t1);
      t1 = std::move(next_t);
    }
    if (r0.degree() > 0 && r0.degree() < ds) {
      // D5 dynamic split: r0 is a nontrivial factor of s_mod!
      const rational lr = r0.coeff(static_cast<std::size_t>(r0.degree()));
      const poly f1 = r0 * poly({rational(bigint(1)) / lr});
      const poly f2 = s_mod.divmod(f1).first;
      auto p1 = d5_gcd_rootsum(q, a_rem, f1, x, t_sym);
      auto p2 = d5_gcd_rootsum(q, a_rem, f2, x, t_sym);
      if (!p1 || !p2) return std::nullopt;
      return *p1 + *p2;
    }
    if (r0.degree() != 0) return std::nullopt;

    const poly inv_lead =
        mod_s(t0 * poly({rational(bigint(1)) / r0.coeff(0)}));
    for (poly& coeff_t : bx) coeff_t = mod_s(coeff_t * inv_lead);
    // Guarantee exact monic top coefficient 1 in Q[t]/(s_mod)
    bx.back() = poly({rational(bigint(1))});

    const int deg_b = static_cast<int>(bx.size()) - 1;
    while (static_cast<int>(ax.size()) - 1 >= deg_b) {
      const int shift = (static_cast<int>(ax.size()) - 1) - deg_b;
      const poly factor = ax.back();
      for (int j = 0; j <= deg_b; ++j) {
        const auto idx = static_cast<std::size_t>(shift + j);
        ax[idx] = mod_s(ax[idx] - factor * bx[static_cast<std::size_t>(j)]);
      }
      trim_x(ax);
    }
    std::swap(ax, bx);
  }

  if (ax.size() < 2U) return std::nullopt;  // deg_x(G) must be >= 1
  expr g_expr = expr::num(0);
  for (std::size_t i = 0; i < ax.size(); ++i) {
    if (ax[i] == poly{}) continue;
    const expr c_expr = ax[i].to_expr(t_sym);
    if (i == 0U) {
      g_expr = g_expr + c_expr;
    } else if (i == 1U) {
      g_expr = g_expr + c_expr * x;
    } else {
      g_expr = g_expr + c_expr * x.pow(expr::num(static_cast<long long>(i)));
    }
  }
  const expr body = t_sym * expr::fn("log", g_expr);
  return expr::fn("RootSum", std::vector<expr>{s_mod.to_expr(t_sym), t_sym, body});
}

std::optional<expr> integrate_lazard_rioboo_rootsum(const poly& q,
                                                    const poly& a_rem,
                                                    const expr& x) {
  const int d = q.degree();
  if (d < 2 || d > 12) return std::nullopt;
  const poly dq = q.derivative();
  const std::size_t n_syl = static_cast<std::size_t>(2 * d - 1);
  std::vector<rational> y_vals(static_cast<std::size_t>(d + 1));
  for (int k = 0; k <= d; ++k) {
    const rational tk{bigint(k)};
    const poly b_t = a_rem - poly({tk}) * dq;
    std::vector<std::vector<rational>> syl(
        n_syl, std::vector<rational>(n_syl, rational{}));
    for (int r = 0; r < d - 1; ++r) {
      for (int j = 0; j <= d; ++j) {
        syl[static_cast<std::size_t>(r)][static_cast<std::size_t>(r + j)] =
            q.coeff(static_cast<std::size_t>(d - j));
      }
    }
    for (int r = 0; r < d; ++r) {
      for (int j = 0; j <= d - 1; ++j) {
        syl[static_cast<std::size_t>(d - 1 + r)]
           [static_cast<std::size_t>(r + j)] =
               b_t.coeff(static_cast<std::size_t>(d - 1 - j));
      }
    }
    y_vals[static_cast<std::size_t>(k)] = det_rational(std::move(syl));
  }

  std::vector<std::vector<rational>> vand(
      static_cast<std::size_t>(d + 1),
      std::vector<rational>(static_cast<std::size_t>(d + 2)));
  for (int k = 0; k <= d; ++k) {
    const rational tk{bigint(k)};
    rational tp{bigint(1)};
    for (int j = 0; j <= d; ++j) {
      vand[static_cast<std::size_t>(k)][static_cast<std::size_t>(j)] = tp;
      tp = tp * tk;
    }
    vand[static_cast<std::size_t>(k)][static_cast<std::size_t>(d + 1)] =
        y_vals[static_cast<std::size_t>(k)];
  }
  auto r_coeffs = gauss_rational(std::move(vand));
  if (!r_coeffs) return std::nullopt;
  poly r_poly(std::move(*r_coeffs));
  if (r_poly.degree() < 1) return std::nullopt;

  // Strip t = 0 roots (zero residues contribute 0) and monic-normalize:
  const poly t_lin({rational{}, rational(bigint(1))});
  while (r_poly.degree() >= 1 && r_poly.coeff(0).is_zero()) {
    r_poly = r_poly.divmod(t_lin).first;
  }
  if (r_poly == poly{} || r_poly.degree() == 0) return expr::num(0);
  const rational lr = r_poly.coeff(static_cast<std::size_t>(r_poly.degree()));
  r_poly = r_poly * poly({rational(bigint(1)) / lr});

  // Musser squarefree decomposition R(t) = prod_{m>=1} S_m(t)^m:
  poly c_sq = gcd(r_poly, r_poly.derivative());
  poly w_sq = (c_sq.degree() >= 1) ? r_poly.divmod(c_sq).first : r_poly;
  const expr t_sym = (x.name() == "_t") ? expr::symbol("_tau") : expr::symbol("_t");
  expr total = expr::num(0);
  while (w_sq.degree() >= 1) {
    poly y_sq = gcd(w_sq, c_sq);
    poly s_m = (y_sq.degree() >= 1) ? w_sq.divmod(y_sq).first : w_sq;
    if (s_m.degree() >= 1) {
      const rational ls = s_m.coeff(static_cast<std::size_t>(s_m.degree()));
      s_m = s_m * poly({rational(bigint(1)) / ls});
      auto term = d5_gcd_rootsum(q, a_rem, s_m, x, t_sym);
      if (!term) return std::nullopt;
      total = total + *term;
    }
    w_sq = std::move(y_sq);
    if (w_sq.degree() >= 1 && c_sq.degree() >= 1) {
      c_sq = c_sq.divmod(w_sq).first;
    } else {
      break;
    }
  }
  return total;
}

std::optional<expr> integrate_rational_fn(const expr& e, const expr& x,
                                          bool allow_rootsum = false) {
  poly p, q;
  if (!as_rational_function(e, x, p, q)) return std::nullopt;
  if (p == poly{}) return expr::num(0);
  if (q.degree() >= 1) {
    const poly g_pq = gcd(p, q);
    if (g_pq.degree() >= 1) {
      p = p.divmod(g_pq).first;
      q = q.divmod(g_pq).first;
    }
    if (q.degree() >= 0) {
      const rational lq = q.coeff(static_cast<std::size_t>(q.degree()));
      if (!(lq == rational(bigint(1)))) {
        const poly inv_lq({rational(bigint(1)) / lq});
        p = p * inv_lq;
        q = q * inv_lq;
      }
    }
  }

  expr result = expr::num(0);
  if (q.degree() == 0) {
    for (int k = 0; k <= p.degree(); ++k) {
      const rational& c = p.coeff(static_cast<std::size_t>(k));
      if (c.is_zero()) continue;
      const rational kk(bigint(k + 1));
      result = result + expr::num(c / kk) * x.pow(expr::num(kk));
    }
    return result;
  }

  auto [s_quo, a_rem] = p.divmod(q);
  if (s_quo.degree() >= 0) {
    for (int k = 0; k <= s_quo.degree(); ++k) {
      const rational& c = s_quo.coeff(static_cast<std::size_t>(k));
      if (c.is_zero()) continue;
      const rational kk(bigint(k + 1));
      result = result + expr::num(c / kk) * x.pow(expr::num(kk));
    }
  }
  if (a_rem == poly{}) return result;

  // Step 1: Horowitz-Ostrogradsky (Hermite) squarefree reduction
  // int a_rem / q = C / u + int E / v, where u = gcd(q, q'), v = q / u.
  poly u = gcd(q, q.derivative());
  poly v = (u.degree() >= 1) ? q.divmod(u).first : q;
  if (v.degree() >= 0 &&
      !(v.coeff(static_cast<std::size_t>(v.degree())) == rational(bigint(1)))) {
    const rational lv = v.coeff(static_cast<std::size_t>(v.degree()));
    v = v * poly({rational(bigint(1)) / lv});
  }

  if (u.degree() >= 1) {
    const int du = u.degree();
    const int dv = v.degree();
    const int n_sys = du + dv;  // == deg(q)
    if (n_sys > 64) return std::nullopt;
    const auto [w, w_rem] = (u.derivative() * v).divmod(u);
    if (!(w_rem == poly{})) return std::nullopt;

    // Unknowns: c_0..c_{du-1} (coeffs of C), e_0..e_{dv-1} (coeffs of E)
    // Identity: C'*v - C*w + E*u = a_rem
    std::vector<std::vector<rational>> aug(
        static_cast<std::size_t>(n_sys),
        std::vector<rational>(static_cast<std::size_t>(n_sys) + 1));
    for (int j = 0; j < du; ++j) {
      std::vector<rational> xj_cs(static_cast<std::size_t>(j) + 1);
      xj_cs[static_cast<std::size_t>(j)] = rational(bigint(1));
      poly col = poly({rational(bigint(-1))}) * (poly(std::move(xj_cs)) * w);
      if (j > 0) {
        std::vector<rational> dxj_cs(static_cast<std::size_t>(j));
        dxj_cs[static_cast<std::size_t>(j - 1)] = rational(bigint(j));
        col = col + poly(std::move(dxj_cs)) * v;
      }
      for (int row = 0; row < n_sys; ++row) {
        aug[static_cast<std::size_t>(row)][static_cast<std::size_t>(j)] =
            col.coeff(static_cast<std::size_t>(row));
      }
    }
    for (int j = 0; j < dv; ++j) {
      std::vector<rational> xj_cs(static_cast<std::size_t>(j) + 1);
      xj_cs[static_cast<std::size_t>(j)] = rational(bigint(1));
      poly col = poly(std::move(xj_cs)) * u;
      for (int row = 0; row < n_sys; ++row) {
        aug[static_cast<std::size_t>(row)]
           [static_cast<std::size_t>(du + j)] =
               col.coeff(static_cast<std::size_t>(row));
      }
    }
    for (int row = 0; row < n_sys; ++row) {
      aug[static_cast<std::size_t>(row)][static_cast<std::size_t>(n_sys)] =
          a_rem.coeff(static_cast<std::size_t>(row));
    }
    const auto sol = gauss_rational(std::move(aug));
    if (!sol) return std::nullopt;

    std::vector<rational> c_coeffs(static_cast<std::size_t>(du));
    for (int j = 0; j < du; ++j)
      c_coeffs[static_cast<std::size_t>(j)] = (*sol)[static_cast<std::size_t>(j)];
    std::vector<rational> e_coeffs(static_cast<std::size_t>(dv));
    for (int j = 0; j < dv; ++j)
      e_coeffs[static_cast<std::size_t>(j)] =
          (*sol)[static_cast<std::size_t>(du + j)];

    const poly C_poly(std::move(c_coeffs));
    if (!(C_poly == poly{})) {
      result = result + C_poly.to_expr(x) / u.to_expr(x);
    }
    a_rem = poly(std::move(e_coeffs));
    q = v;
    if (a_rem == poly{}) return result;
  }

  // Step 2: Strip all distinct rational linear roots from monic squarefree q.
  std::vector<rational> roots;
  try {
    roots = q.rational_roots();
  } catch (const std::overflow_error&) {
    return std::nullopt;
  }
  std::sort(roots.begin(), roots.end());
  for (const rational& rt : roots) {
    const poly lin_fac({-rt, rational(bigint(1))});
    auto [h_cof, z_rem] = q.divmod(lin_fac);
    if (!(z_rem == poly{})) continue;
    const rational h_at_r = h_cof.eval(rt);
    if (h_at_r.is_zero()) return std::nullopt;
    const rational alpha = a_rem.eval(rt) / h_at_r;
    if (!alpha.is_zero()) {
      result = result + expr::num(alpha) * expr::fn("log", x - expr::num(rt));
    }
    auto [next_e, rem_e] = (a_rem - poly({alpha}) * h_cof).divmod(lin_fac);
    if (!(rem_e == poly{})) return std::nullopt;
    a_rem = std::move(next_e);
    q = std::move(h_cof);
  }
  if (a_rem == poly{} || q.degree() == 0) return result;

  // Step 3: Remaining monic squarefree q has no rational roots.
  if (q.degree() == 2) {
    return result + integrate_monic_quadratic(a_rem.coeff(1), a_rem.coeff(0),
                                              q.coeff(1), q.coeff(0), x);
  }

  // Step 3a: Exact Rothstein-Trager resultant rational integration over Q.
  // For monic squarefree q(x) of degree d >= 2, R(t) = Res_x(q(x), a_rem(x) - t*q'(x))
  // has degree d in t. Any rational root c of R(t) yields the exact factor
  // G_c(x) = gcd(q(x), a_rem(x) - c*q'(x)) with logarithmic term c * log(G_c(x)).
  // Peeling all rational-residue factors handles arbitrary-degree irreducible
  // logarithmic integrals over Q AND reduces mixed denominators (e.g., cubic * quadratic)
  // down to degree 2 or 4 for Step 3b!
  if (q.degree() >= 3 && q.degree() <= 12) {
    const int d = q.degree();
    const poly dq = q.derivative();
    const std::size_t n_syl = static_cast<std::size_t>(2 * d - 1);
    std::vector<rational> y_vals(static_cast<std::size_t>(d + 1));
    for (int k = 0; k <= d; ++k) {
      const rational tk{bigint(k)};
      const poly b_t = a_rem - poly({tk}) * dq;
      std::vector<std::vector<rational>> syl(
          n_syl, std::vector<rational>(n_syl, rational{}));
      for (int r = 0; r < d - 1; ++r) {
        for (int j = 0; j <= d; ++j) {
          syl[static_cast<std::size_t>(r)][static_cast<std::size_t>(r + j)] =
              q.coeff(static_cast<std::size_t>(d - j));
        }
      }
      for (int r = 0; r < d; ++r) {
        for (int j = 0; j <= d - 1; ++j) {
          syl[static_cast<std::size_t>(d - 1 + r)]
             [static_cast<std::size_t>(r + j)] =
                 b_t.coeff(static_cast<std::size_t>(d - 1 - j));
        }
      }
      y_vals[static_cast<std::size_t>(k)] = det_rational(std::move(syl));
    }

    // Interpolate R(t) = sum_{j=0}^d r_j t^j at t = 0..d over Q:
    std::vector<std::vector<rational>> vand(
        static_cast<std::size_t>(d + 1),
        std::vector<rational>(static_cast<std::size_t>(d + 2)));
    for (int k = 0; k <= d; ++k) {
      const rational tk{bigint(k)};
      rational tp{bigint(1)};
      for (int j = 0; j <= d; ++j) {
        vand[static_cast<std::size_t>(k)][static_cast<std::size_t>(j)] = tp;
        tp = tp * tk;
      }
      vand[static_cast<std::size_t>(k)][static_cast<std::size_t>(d + 1)] =
          y_vals[static_cast<std::size_t>(k)];
    }
    if (auto r_coeffs = gauss_rational(std::move(vand))) {
      const poly r_poly(std::move(*r_coeffs));
      std::vector<rational> c_roots;
      bool roots_ok = true;
      try {
        c_roots = r_poly.rational_roots();
      } catch (const std::overflow_error&) {
        roots_ok = false;
      }
      if (roots_ok && !c_roots.empty()) {
        std::sort(c_roots.begin(), c_roots.end());
        poly a_work = a_rem;
        poly q_work = q;
        expr rt_logs = expr::num(0);
        bool peeled_ok = true;
        bool peeled_any = false;
        for (const rational& c : c_roots) {
          if (c.is_zero()) continue;
          poly g_c = gcd(q_work, a_work - poly({c}) * q_work.derivative());
          if (g_c.degree() < 1) continue;
          const rational lg = g_c.coeff(static_cast<std::size_t>(g_c.degree()));
          if (!(lg == rational(bigint(1)))) {
            g_c = g_c * poly({rational(bigint(1)) / lg});
          }
          auto [q_quo, q_chk] = q_work.divmod(g_c);
          if (!(q_chk == poly{})) {
            peeled_ok = false;
            break;
          }
          auto [a_next, a_chk] =
              (a_work - poly({c}) * g_c.derivative() * q_quo).divmod(g_c);
          if (!(a_chk == poly{})) {
            peeled_ok = false;
            break;
          }
          rt_logs = rt_logs + expr::num(c) * expr::fn("log", g_c.to_expr(x));
          a_work = std::move(a_next);
          q_work = std::move(q_quo);
          peeled_any = true;
          if (a_work == poly{} || q_work.degree() == 0) break;
        }
        if (peeled_ok && peeled_any) {
          result = result + rt_logs;
          a_rem = std::move(a_work);
          q = std::move(q_work);
          if (a_rem == poly{} || q.degree() == 0) return result;
          if (q.degree() == 2) {
            return result +
                   integrate_monic_quadratic(a_rem.coeff(1), a_rem.coeff(0),
                                             q.coeff(1), q.coeff(0), x);
          }
        }
      }
    }
  }

  // Step 3b: Remaining degree-4 squarefree quartic over Q / R.
  if (q.degree() == 4) {
    if (const auto fq = factor_monic_quartic_over_q(q)) {
      const auto& [q1, q2] = *fq;
      // Partial-fraction solve: (a0 + a1*x)*q2 + (d0 + d1*x)*q1 = a_rem
      const poly x_poly({rational{}, rational(bigint(1))});
      const poly b_cols[4] = {q2, x_poly * q2, q1, x_poly * q1};
      std::vector<std::vector<rational>> aug(4, std::vector<rational>(5));
      for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
          aug[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)] =
              b_cols[col].coeff(static_cast<std::size_t>(row));
        }
        aug[static_cast<std::size_t>(row)][4] =
            a_rem.coeff(static_cast<std::size_t>(row));
      }
      const auto sol = gauss_rational(std::move(aug));
      if (!sol) return std::nullopt;
      result = result +
               integrate_monic_quadratic((*sol)[1], (*sol)[0], q1.coeff(1),
                                         q1.coeff(0), x) +
               integrate_monic_quadratic((*sol)[3], (*sol)[2], q2.coeff(1),
                                         q2.coeff(0), x);
      return result;
    }

    // Irreducible depressed biquadratic y^4 + c_y2*y^2 + c_y0 over R when
    // c_y0 = s0^2 > 0 and rho2 = 2*s0 - c_y2 > 0:
    // (y^2 + s0)^2 - (2*s0 - c_y2)*y^2 = (y^2 - rho*y + s0)*(y^2 + rho*y + s0)
    const rational p3 = q.coeff(3);
    const rational s = p3 * rational(bigint(1), bigint(4));
    const rational s2 = s * s;
    const rational s3 = s2 * s;
    const rational s4 = s2 * s2;
    const rational c_y2 =
        rational(bigint(6)) * s2 - rational(bigint(3)) * p3 * s + q.coeff(2);
    const rational c_y1 =
        rational(bigint(-4)) * s3 + rational(bigint(3)) * p3 * s2 -
        rational(bigint(2)) * q.coeff(2) * s + q.coeff(1);
    const rational c_y0 =
        s4 - p3 * s3 + q.coeff(2) * s2 - q.coeff(1) * s + q.coeff(0);
    if (c_y1.is_zero()) {
      if (const auto s0 = rational_sqrt_exact(c_y0); s0 && rational{} < *s0) {
        const rational rho2 = rational(bigint(2)) * (*s0) - c_y2;
        const rational tau2 = rational(bigint(4)) * (*s0) - rho2;
        if (rational{} < rho2 && !tau2.is_zero()) {
          const expr y = x + expr::num(s);
          const poly y_sub({-s, rational(bigint(1))});
          poly num_y;
          poly yp({rational(bigint(1))});
          for (int k = 0; k <= a_rem.degree(); ++k) {
            if (!a_rem.coeff(static_cast<std::size_t>(k)).is_zero()) {
              num_y = num_y + poly({a_rem.coeff(static_cast<std::size_t>(k))}) * yp;
            }
            yp = yp * y_sub;
          }
          const rational e0 = num_y.coeff(0);
          const rational e1 = num_y.coeff(1);
          const rational e2 = num_y.coeff(2);
          const rational e3 = num_y.coeff(3);
          const expr rho = sqrt_expr_of(rho2);
          const expr q_minus =
              y.pow(expr::num(2)) - rho * y + expr::num(*s0);
          const expr q_plus =
              y.pow(expr::num(2)) + rho * y + expr::num(*s0);
          if (!e3.is_zero() || !e1.is_zero()) {
            const expr u_sym = expr::symbol("ubiq_");
            const expr odd_u = integrate_monic_quadratic(
                e3 * rational(bigint(1), bigint(2)),
                e1 * rational(bigint(1), bigint(2)), c_y2, c_y0, u_sym);
            result = result + odd_u.subs(u_sym, y.pow(expr::num(2)));
          }
          if (!e2.is_zero() || !e0.is_zero()) {
            const rational alpha_ev =
                (e2 + e0 / (*s0)) * rational(bigint(1), bigint(2));
            const rational beta_ev =
                (e2 - e0 / (*s0)) * rational(bigint(1), bigint(2));
            if (!alpha_ev.is_zero()) {
              if (rational{} < tau2) {
                const expr tau = sqrt_expr_of(tau2);
                result = result +
                         (expr::num(alpha_ev) / tau) *
                             (expr::fn("atan", (expr::num(2) * y - rho) / tau) +
                              expr::fn("atan", (expr::num(2) * y + rho) / tau));
              } else {
                const expr sig = sqrt_expr_of(-tau2);
                const expr two_y = expr::num(2) * y;
                result =
                    result +
                    (expr::num(alpha_ev * rational(bigint(1), bigint(2))) / sig) *
                        (expr::fn("log", two_y - rho - sig) -
                         expr::fn("log", two_y - rho + sig) +
                         expr::fn("log", two_y + rho - sig) -
                         expr::fn("log", two_y + rho + sig));
              }
            }
            if (!beta_ev.is_zero()) {
              result = result + (expr::num(beta_ev) / (expr::num(2) * rho)) *
                                    (expr::fn("log", q_minus) -
                                     expr::fn("log", q_plus));
            }
          }
          return result;
        }
      }
    }
  }

  if (allow_rootsum) {
    if (auto rs = integrate_lazard_rioboo_rootsum(q, a_rem, x)) {
      return result + *rs;
    }
  }

  return std::nullopt;
}

// ------------------------------------------------------ integration by parts

/** LIATE priority: lower = better u. */
int liate_priority(const expr& f, const expr& x) {
  if (f.is_fn()) {
    const std::string& n = f.name();
    if (n == "log" || n == "atan" || n == "asin" || n == "acos") return 0;
    return 2;  // trig / exp: prefer as dv
  }
  if (try_poly(f, x)) return 1;  // algebraic
  return 2;
}

std::optional<expr> integrate_parts(const expr& e, const expr& x, int depth) {
  if (depth <= 0) return std::nullopt;
  expr u = expr::num(0), dv = expr::num(0);
  expr cfree = expr::num(1);
  if (e.is_fn()) {
    if (liate_priority(e, x) != 0) return std::nullopt;
    u = e;
    dv = expr::num(1);
  } else if (e.is_mul()) {
    std::vector<expr> dep;
    for (const expr& f : e.args()) {
      if (depends_on(f, x))
        dep.push_back(f);
      else
        cfree = cfree * f;
    }
    if (dep.size() != 2) return std::nullopt;
    const int p0 = liate_priority(dep[0], x), p1 = liate_priority(dep[1], x);
    if (p0 == p1) return std::nullopt;
    u = (p0 < p1) ? dep[0] : dep[1];
    dv = (p0 < p1) ? dep[1] : dep[0];
  } else {
    return std::nullopt;
  }
  auto v = integrate_impl(dv, x, depth - 1);
  if (!v) return std::nullopt;
  const expr du = diff(u, x);
  auto rest = integrate_impl(*v * du, x, depth - 1);
  if (!rest) return std::nullopt;
  return cfree * (u * *v - *rest);
}

/** Exact Risch differential-system solver for `P(x) * exp(gamma*x + delta) *
    {1, cos(omega*x + phi), sin(omega*x + phi)}` with `P in Q[x]` of arbitrary
    degree and `(gamma, omega) != (0, 0)` over Q. Solves
      (A' + gamma*A + omega*B) = C_cos,  (B' + gamma*B - omega*A) = C_sin
    top-down from deg(P) to 0 in exact rational arithmetic. */
std::optional<expr> integrate_exp_oscillatory_poly(const expr& e,
                                                   const expr& x) {
  if (!e.is_mul()) return std::nullopt;
  expr poly_part = expr::num(1);
  bool has_exp = false;
  expr exp_arg = expr::num(0);
  rational gamma{};
  int trig_kind = 0;  // 0 = none, 1 = cos, 2 = sin
  expr trig_arg = expr::num(0);
  rational omega{};

  for (const expr& f : e.args()) {
    if (f.is_fn() && f.args().size() == 1 &&
        (f.name() == "exp" || f.name() == "cos" || f.name() == "sin")) {
      const auto p_arg = try_poly(f.args()[0], x);
      if (!p_arg || p_arg->degree() > 1) return std::nullopt;
      const rational slope = (p_arg->degree() >= 1) ? p_arg->coeff(1) : rational{};
      if (f.name() == "exp") {
        if (has_exp) {
          exp_arg = exp_arg + f.args()[0];
          gamma = gamma + slope;
        } else {
          has_exp = true;
          exp_arg = f.args()[0];
          gamma = slope;
        }
        continue;
      }
      if (trig_kind != 0 || slope.is_zero()) return std::nullopt;
      trig_kind = (f.name() == "cos") ? 1 : 2;
      trig_arg = f.args()[0];
      omega = slope;
      continue;
    }
    poly_part = poly_part * f;
  }

  if (!has_exp && trig_kind == 0) return std::nullopt;
  const rational det = gamma * gamma + omega * omega;
  if (det.is_zero()) return std::nullopt;
  const auto p_opt = try_poly(poly_part, x);
  if (!p_opt || p_opt->degree() < 0) return std::nullopt;

  const int n = p_opt->degree();
  std::vector<rational> a_cs(static_cast<std::size_t>(n + 1), rational{});
  std::vector<rational> b_cs(static_cast<std::size_t>(n + 1), rational{});
  for (int m = n; m >= 0; --m) {
    const rational pm = p_opt->coeff(static_cast<std::size_t>(m));
    rational rhs_cos = (trig_kind <= 1) ? pm : rational{};
    rational rhs_sin = (trig_kind == 2) ? pm : rational{};
    if (m < n) {
      const rational m1(bigint(static_cast<long long>(m + 1)));
      rhs_cos = rhs_cos - m1 * a_cs[static_cast<std::size_t>(m + 1)];
      rhs_sin = rhs_sin - m1 * b_cs[static_cast<std::size_t>(m + 1)];
    }
    a_cs[static_cast<std::size_t>(m)] = (gamma * rhs_cos - omega * rhs_sin) / det;
    b_cs[static_cast<std::size_t>(m)] = (omega * rhs_cos + gamma * rhs_sin) / det;
  }

  auto build_poly_expr = [&](const std::vector<rational>& cs) -> expr {
    expr acc = expr::num(0);
    for (std::size_t k = 0; k < cs.size(); ++k) {
      if (cs[k].is_zero()) continue;
      expr term = expr::num(cs[k]);
      if (k == 1) {
        term = term * x;
      } else if (k > 1) {
        term = term * x.pow(expr::num(static_cast<long long>(k)));
      }
      acc = acc + term;
    }
    return acc;
  };

  const expr a_expr = build_poly_expr(a_cs);
  const expr b_expr = build_poly_expr(b_cs);
  expr osc = (trig_kind == 0)
                 ? a_expr
                 : (a_expr * expr::fn("cos", trig_arg) +
                    b_expr * expr::fn("sin", trig_arg));
  if (has_exp) osc = osc * expr::fn("exp", exp_arg);
  return osc;
}

// ----------------------------------------------------------------- dispatch

/** Certify d(candidate)/dx == e strictly via exact symbolic equivalence
    (`equivalent_mod_const == verdict::equivalent`). Never accepts via
    floating-point sample-point evaluation. */
bool verify(const expr& e, const expr& anti, const expr& x) {
  return verify_antiderivative(e, anti, x) == verdict::equivalent;
}

std::optional<expr> integrate_impl(const expr& e, const expr& x, int depth,
                                   bool allow_rootsum) {
  if (auto r = integrate_core(e, x, depth, allow_rootsum)) return r;
  if (auto r = integrate_usub(e, x)) return r;
  if (auto r = integrate_rational_fn(e, x, allow_rootsum)) return r;
  if (allow_rootsum) {
    if (auto r = integrate_exp_oscillatory_poly(e, x)) return r;
  }
  if (auto r = integrate_parts(e, x, depth)) return r;
  if (depth > 0 && (e.is_mul() || e.is_pow()) &&
      count_ops(e) <= 64 && exponents_bounded(e)) {
    const expr exp_e = expand(e);
    if (!exp_e.same(e) && exp_e.is_add() && count_ops(exp_e) <= 256) {
      if (auto r = integrate_core(exp_e, x, depth - 1, allow_rootsum)) return r;
    }
  }
  return std::nullopt;
}

}  // namespace

verdict verify_antiderivative(const expr& integrand, const expr& candidate,
                              const expr& x) {
  if (!x.is_sym())
    throw std::invalid_argument("verify_antiderivative: x must be a symbol");
  try {
    work_budget_scope budget(std::chrono::milliseconds(15000));
    return equivalent_mod_const(candidate, integrand, x);
  } catch (const std::exception&) {
    return verdict::undecided;
  }
}

std::optional<expr> integrate_rational(const expr& e, const expr& x) {
  if (!x.is_sym())
    throw std::invalid_argument("integrate_rational: x must be a symbol");
  auto r = integrate_rational_fn(e, x, false);
  if (r && !verify(e, *r, x)) return std::nullopt;
  return r;
}

std::optional<expr> integrate_rational_complete(const expr& e, const expr& x) {
  if (!x.is_sym())
    throw std::invalid_argument(
        "integrate_rational_complete: x must be a symbol");
  auto r = integrate_rational_fn(e, x, true);
  if (r && !verify(e, *r, x)) return std::nullopt;
  return r;
}

std::optional<expr> integrate_complete(const expr& e, const expr& x) {
  if (!x.is_sym())
    throw std::invalid_argument("integrate_complete: x must be a symbol");
  auto r = integrate_impl(e, x, kmax_parts_depth, true);
  if (r && !verify(e, *r, x)) return std::nullopt;
  return r;
}

std::optional<expr> integrate(const expr& e, const expr& x) {
  if (!x.is_sym())
    throw std::invalid_argument("integrate: x must be a symbol");
  auto r = integrate_impl(e, x, kmax_parts_depth, false);
  if (r && !verify(e, *r, x)) return std::nullopt;  // safety net
  return r;
}

}  // namespace ax::sym
