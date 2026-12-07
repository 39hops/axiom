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

/** Exact Gaussian elimination over Q returning both det(A) and x solving A*x = b.
    Returns nullopt if A is singular. */
std::optional<std::pair<rational, std::vector<rational>>>
gauss_solve_with_det_q(std::vector<std::vector<rational>> a,
                       std::vector<rational> b) {
  const std::size_t n = a.size();
  int swaps = 0;
  rational det_acc{bigint(1)};
  for (std::size_t col = 0; col < n; ++col) {
    std::size_t piv = col;
    while (piv < n && a[piv][col].is_zero()) ++piv;
    if (piv == n) return std::nullopt;
    if (piv != col) {
      std::swap(a[piv], a[col]);
      std::swap(b[piv], b[col]);
      ++swaps;
    }
    const rational pv = a[col][col];
    det_acc = det_acc * pv;
    const rational inv_pv = rational(bigint(1)) / pv;
    for (std::size_t j = col; j < n; ++j) a[col][j] = a[col][j] * inv_pv;
    b[col] = b[col] * inv_pv;
    for (std::size_t row = 0; row < n; ++row) {
      if (row == col || a[row][col].is_zero()) continue;
      const rational f = a[row][col];
      for (std::size_t j = col; j < n; ++j) {
        a[row][j] = a[row][j] - f * a[col][j];
      }
      b[row] = b[row] - f * b[col];
    }
  }
  if ((swaps & 1) != 0) det_acc = -det_acc;
  return std::pair{std::move(det_acc), std::move(b)};
}

std::optional<poly> interpolate_poly_q(const std::vector<rational>& xs,
                                       const std::vector<rational>& ys,
                                       std::size_t deg_bound) {
  const std::size_t m = deg_bound + 1U;
  if (xs.size() < m || ys.size() < m) return std::nullopt;
  std::vector<std::vector<rational>> vand(m, std::vector<rational>(m));
  std::vector<rational> rhs(m);
  for (std::size_t i = 0; i < m; ++i) {
    rational xp{bigint(1)};
    for (std::size_t j = 0; j < m; ++j) {
      vand[i][j] = xp;
      xp = xp * xs[i];
    }
    rhs[i] = ys[i];
  }
  auto sol = gauss_solve_with_det_q(std::move(vand), std::move(rhs));
  if (!sol) return std::nullopt;
  return poly(std::move(sol->second));
}

poly poly_lcm_monic(const poly& a, const poly& b) {
  poly prod = a * b;
  if (prod == poly{}) return poly{};
  poly g = gcd(a, b);
  poly l = (g.degree() >= 1) ? prod.divmod(g).first : std::move(prod);
  if (l.degree() >= 0) {
    const rational ld = l.coeff(static_cast<std::size_t>(l.degree()));
    if (!(ld == rational(bigint(1)))) {
      l = l * poly({rational(bigint(1)) / ld});
    }
  }
  return l;
}

/** Exact algebraic trace sum_{R(t)=0} d_body(s, t) over Q(s)[t]/(R(t)) using
    Cramer-degree exact rational evaluation-interpolation + Newton-Girard power sums
    (avoids bivariate PRS coefficient swell). */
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

    // Clear s-denominators: A(s,t) = A_tilde(s,t)/D_A(s), B(s,t) = B_tilde(s,t)/D_B(s).
    poly d_a({rational(bigint(1))});
    for (int k = 0; k < d; ++k) {
      const RatFnX ck = a_rem.coeff(static_cast<std::size_t>(k));
      if (!ck.is_zero()) d_a = poly_lcm_monic(d_a, ck.den);
    }
    poly d_b({rational(bigint(1))});
    for (int k = 0; k < d; ++k) {
      const RatFnX ck = b_rem.coeff(static_cast<std::size_t>(k));
      if (!ck.is_zero()) d_b = poly_lcm_monic(d_b, ck.den);
    }

    std::vector<poly> a_tilde(static_cast<std::size_t>(d));
    std::vector<poly> b_tilde(static_cast<std::size_t>(d));
    int m_a = 0;
    int m_b = 0;
    for (int k = 0; k < d; ++k) {
      const RatFnX ca = a_rem.coeff(static_cast<std::size_t>(k));
      if (!ca.is_zero()) {
        a_tilde[static_cast<std::size_t>(k)] = ca.num * d_a.divmod(ca.den).first;
        m_a = std::max(m_a, a_tilde[static_cast<std::size_t>(k)].degree());
      }
      const RatFnX cb = b_rem.coeff(static_cast<std::size_t>(k));
      if (!cb.is_zero()) {
        b_tilde[static_cast<std::size_t>(k)] = cb.num * d_b.divmod(cb.den).first;
        m_b = std::max(m_b, b_tilde[static_cast<std::size_t>(k)].degree());
      }
    }

    const int deg_den = d * m_b;
    const int deg_num = (d - 1) * m_b + m_a;
    if (deg_den > 64 || deg_num > 64) return std::nullopt;
    const std::size_t n_pts =
        static_cast<std::size_t>(std::max(deg_den, deg_num) + 1);

    // Precompute t^j mod r_monic(t) for j = 0 .. 2*d - 2:
    std::vector<poly> t_pow_mod(static_cast<std::size_t>(2 * d - 1));
    for (int j = 0; j <= 2 * d - 2; ++j) {
      std::vector<rational> tj(static_cast<std::size_t>(j + 1));
      tj[static_cast<std::size_t>(j)] = rational(bigint(1));
      poly pj(std::move(tj));
      t_pow_mod[static_cast<std::size_t>(j)] =
          (pj.degree() >= d) ? pj.divmod(r_monic).second : std::move(pj);
    }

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

    // Evaluate at exact rational points s_i where det(M(s_i)) != 0.
    // By Cramer's rule, det(M(s)) has degree <= deg_den and det(M(s))*Tr(M(s)^-1 a(s))
    // has degree <= deg_num, so interpolation at n_pts points is algebraically exact.
    std::vector<rational> xs_eval;
    std::vector<rational> ys_den;
    std::vector<rational> ys_num;
    xs_eval.reserve(n_pts);
    ys_den.reserve(n_pts);
    ys_num.reserve(n_pts);

    int singular_skips = 0;
    for (int idx = 0; xs_eval.size() < n_pts; ++idx) {
      const int s_int = (idx == 0) ? 0
                                   : ((idx & 1) != 0 ? (idx + 1) / 2 : -(idx / 2));
      const rational sv{bigint(s_int)};

      std::vector<rational> b_at_s(static_cast<std::size_t>(d));
      std::vector<rational> a_at_s(static_cast<std::size_t>(d));
      for (int k = 0; k < d; ++k) {
        b_at_s[static_cast<std::size_t>(k)] =
            b_tilde[static_cast<std::size_t>(k)].eval(sv);
        a_at_s[static_cast<std::size_t>(k)] =
            a_tilde[static_cast<std::size_t>(k)].eval(sv);
      }

      std::vector<std::vector<rational>> mat(
          static_cast<std::size_t>(d),
          std::vector<rational>(static_cast<std::size_t>(d)));
      for (int col = 0; col < d; ++col) {
        for (int k = 0; k < d; ++k) {
          const rational& bk = b_at_s[static_cast<std::size_t>(k)];
          if (bk.is_zero()) continue;
          const poly& mod_vec =
              t_pow_mod[static_cast<std::size_t>(col + k)];
          for (int row = 0; row <= mod_vec.degree() && row < d; ++row) {
            mat[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)] =
                mat[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)] +
                bk * mod_vec.coeff(static_cast<std::size_t>(row));
          }
        }
      }

      auto solved = gauss_solve_with_det_q(std::move(mat), std::move(a_at_s));
      if (!solved) {
        ++singular_skips;
        if (singular_skips > deg_den) return std::nullopt;  // det(M(s)) === 0
        continue;
      }
      const rational& det_v = solved->first;
      const auto& h_vec = solved->second;
      rational tr_v{};
      for (int k = 0; k < d; ++k) {
        if (!p_sums[static_cast<std::size_t>(k)].is_zero()) {
          tr_v = tr_v + p_sums[static_cast<std::size_t>(k)] *
                            h_vec[static_cast<std::size_t>(k)];
        }
      }
      xs_eval.push_back(sv);
      ys_den.push_back(det_v);
      ys_num.push_back(det_v * tr_v);
    }

    auto q_den_poly =
        interpolate_poly_q(xs_eval, ys_den, static_cast<std::size_t>(deg_den));
    auto p_num_poly =
        interpolate_poly_q(xs_eval, ys_num, static_cast<std::size_t>(deg_num));
    if (!q_den_poly || !p_num_poly || *q_den_poly == poly{}) return std::nullopt;

    RatFnX trace_val = RatFnX::make((*p_num_poly) * d_b, (*q_den_poly) * d_a);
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
  if (name == "tanh")  // 1 - tanh(u)^2
    return expr::num(1) - expr::fn("tanh", u).pow(expr::num(2));
  if (name == "sinh") return expr::fn("cosh", u);
  if (name == "cosh") return expr::fn("sinh", u);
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
