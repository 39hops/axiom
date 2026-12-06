#include <ax/sym/print_lean.hpp>

#include <ax/core/bigint.hpp>
#include <ax/core/rational.hpp>
#include <ax/sym/poly.hpp>

#include <algorithm>
#include <cctype>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace ax::sym {

namespace {

// ------------------------------------------------ raw non-canonical syntax AST

enum class rkind { num, sym, fn, neg, add, sub, mul, div, pow };

struct rnode {
  rkind k;
  std::string text;
  std::vector<std::shared_ptr<const rnode>> ch;
};
using rptr = std::shared_ptr<const rnode>;

struct cert_reject : std::runtime_error {
  using std::runtime_error::runtime_error;
};

class raw_parser {
 public:
  explicit raw_parser(std::string_view src) : s_(src) {}

  rptr run() {
    skip_ws();
    if (i_ >= s_.size()) throw cert_reject("empty expression");
    rptr e = sum();
    skip_ws();
    if (i_ != s_.size()) throw cert_reject("trailing input");
    return e;
  }

 private:
  static constexpr int kMaxDepth = 256;
  std::string_view s_;
  std::size_t i_ = 0;
  int depth_ = 0;

  void enter() {
    if (++depth_ > kMaxDepth) throw cert_reject("expression nesting too deep");
  }
  void leave() { --depth_; }

  void skip_ws() {
    while (i_ < s_.size() &&
           std::isspace(static_cast<unsigned char>(s_[i_]))) {
      ++i_;
    }
  }
  char peek() {
    skip_ws();
    return i_ < s_.size() ? s_[i_] : '\0';
  }
  bool eat(char c) {
    if (peek() == c) {
      ++i_;
      return true;
    }
    return false;
  }
  bool eat_pow() {
    skip_ws();
    if (i_ + 1 < s_.size() && s_[i_] == '*' && s_[i_ + 1] == '*') {
      i_ += 2;
      return true;
    }
    if (i_ < s_.size() && s_[i_] == '^') {
      ++i_;
      return true;
    }
    return false;
  }

  rptr sum() {
    enter();
    rptr lhs = prod();
    for (;;) {
      if (eat('+')) {
        rptr rhs = prod();
        lhs = std::make_shared<rnode>(rnode{rkind::add, {}, {lhs, rhs}});
      } else if (eat('-')) {
        rptr rhs = prod();
        lhs = std::make_shared<rnode>(rnode{rkind::sub, {}, {lhs, rhs}});
      } else {
        break;
      }
    }
    leave();
    return lhs;
  }

  rptr prod() {
    enter();
    rptr lhs = unary();
    for (;;) {
      skip_ws();
      if (i_ < s_.size() && s_[i_] == '*' &&
          !(i_ + 1 < s_.size() && s_[i_ + 1] == '*')) {
        ++i_;
        rptr rhs = unary();
        lhs = std::make_shared<rnode>(rnode{rkind::mul, {}, {lhs, rhs}});
      } else if (eat('/')) {
        rptr rhs = unary();
        lhs = std::make_shared<rnode>(rnode{rkind::div, {}, {lhs, rhs}});
      } else {
        break;
      }
    }
    leave();
    return lhs;
  }

  rptr unary() {
    enter();
    rptr res;
    if (eat('+')) {
      res = unary();
    } else if (eat('-')) {
      res = std::make_shared<rnode>(rnode{rkind::neg, {}, {unary()}});
    } else {
      res = power();
    }
    leave();
    return res;
  }

  rptr power() {
    enter();
    rptr base = atom();
    if (eat_pow()) {
      rptr ex = unary();
      base = std::make_shared<rnode>(rnode{rkind::pow, {}, {base, ex}});
    }
    leave();
    return base;
  }

  rptr atom() {
    skip_ws();
    if (i_ >= s_.size()) throw cert_reject("unexpected EOF");
    if (eat('(')) {
      rptr e = sum();
      if (!eat(')')) throw cert_reject("expected ')'");
      return e;
    }
    const char c = s_[i_];
    if (std::isdigit(static_cast<unsigned char>(c)) || c == '.') {
      const std::size_t start = i_;
      while (i_ < s_.size() &&
             (std::isdigit(static_cast<unsigned char>(s_[i_])) ||
              s_[i_] == '.')) {
        if (s_[i_] == '.') throw cert_reject("decimal literal not allowed");
        ++i_;
      }
      return std::make_shared<rnode>(
          rnode{rkind::num, std::string(s_.substr(start, i_ - start)), {}});
    }
    if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
      const std::size_t start = i_;
      while (i_ < s_.size() &&
             (std::isalnum(static_cast<unsigned char>(s_[i_])) ||
              s_[i_] == '_')) {
        ++i_;
      }
      std::string name(s_.substr(start, i_ - start));
      if (eat('(')) {
        std::vector<rptr> args;
        if (!eat(')')) {
          do {
            args.push_back(sum());
          } while (eat(','));
          if (!eat(')')) throw cert_reject("expected ')' in function call");
        }
        return std::make_shared<rnode>(
            rnode{rkind::fn, std::move(name), std::move(args)});
      }
      return std::make_shared<rnode>(rnode{rkind::sym, std::move(name), {}});
    }
    throw cert_reject("unexpected character");
  }
};

// --------------------------------------------------- Lean identifier hygiene

bool is_lean_keyword(std::string_view s) {
  static const std::set<std::string_view> kKeywords = {
      "abbrev",   "axiom",      "by",        "calc",      "chase",
      "class",    "def",        "deriving",  "do",        "else",
      "end",      "example",    "exists",    "extends",   "false",
      "for",      "fun",        "have",      "if",        "import",
      "in",       "inductive",  "infix",     "infixl",    "infixr",
      "instance", "lemma",      "let",       "local",     "macro",
      "match",    "mutual",     "namespace", "noncomputable", "notation",
      "open",     "opaque",     "partial",   "postfix",   "prefix",
      "private",  "protected",  "Real",      "rec",       "return",
      "section",  "set_option", "show",      "sorry",     "structure",
      "syntax",   "then",       "theorem",   "true",      "try",
      "Type",     "universe",   "unsafe",    "variable",  "where",
      "with",     "Prop",       "Nat",       "Int",       "PolyZ",
      "PolyZXT",  "MatZ",
  };
  return kKeywords.count(s) > 0;
}

bool is_reserved_nonfinite_sym(std::string_view s) {
  return s == "oo" || s == "zoo" || s == "nan" || s == "I";
}

bool is_valid_theorem_ident(std::string_view s) {
  if (s.empty() || is_lean_keyword(s)) return false;
  const unsigned char c0 = static_cast<unsigned char>(s[0]);
  if (!(std::isalpha(c0) || c0 == '_')) return false;
  for (char ch : s) {
    const unsigned char u = static_cast<unsigned char>(ch);
    if (!(std::isalnum(u) || u == '_')) return false;
  }
  return true;
}

std::string lean_ident(std::string_view s) {
  if (is_lean_keyword(s)) return "«" + std::string(s) + "»";
  return std::string(s);
}

// -------------------------------------------- arbitrary-precision helpers

using PolyZ = std::vector<bigint>;
using PolyZXT = std::vector<PolyZ>;
using PolyQ = std::vector<rational>;
using PolyQXT = std::vector<PolyQ>;

bigint lcm_bigint(const bigint& a, const bigint& b) {
  const bigint aa = ax::abs(a);
  const bigint bb = ax::abs(b);
  if (aa.is_zero() || bb.is_zero()) return bigint(0);
  return (aa / ax::gcd(aa, bb)) * bb;
}

void trim_z(PolyZ& p) {
  while (!p.empty() && p.back().is_zero()) p.pop_back();
}

void trim_zxt(PolyZXT& b) {
  for (PolyZ& px : b) trim_z(px);
  while (!b.empty() && b.back().empty()) b.pop_back();
}

void trim_q(PolyQ& p) {
  while (!p.empty() && p.back().is_zero()) p.pop_back();
}

void trim_qxt(PolyQXT& b) {
  for (PolyQ& px : b) trim_q(px);
  while (!b.empty() && b.back().empty()) b.pop_back();
}

PolyQ q_add(const PolyQ& a, const PolyQ& b) {
  const std::size_t n = std::max(a.size(), b.size());
  PolyQ out(n, rational{});
  for (std::size_t i = 0; i < n; ++i) {
    const rational ca = (i < a.size()) ? a[i] : rational{};
    const rational cb = (i < b.size()) ? b[i] : rational{};
    out[i] = ca + cb;
  }
  trim_q(out);
  return out;
}

PolyQ q_sub(const PolyQ& a, const PolyQ& b) {
  const std::size_t n = std::max(a.size(), b.size());
  PolyQ out(n, rational{});
  for (std::size_t i = 0; i < n; ++i) {
    const rational ca = (i < a.size()) ? a[i] : rational{};
    const rational cb = (i < b.size()) ? b[i] : rational{};
    out[i] = ca - cb;
  }
  trim_q(out);
  return out;
}

PolyQ q_scale(const rational& s, const PolyQ& a) {
  if (s.is_zero() || a.empty()) return {};
  PolyQ out;
  out.reserve(a.size());
  for (const rational& c : a) out.push_back(s * c);
  trim_q(out);
  return out;
}

PolyQ q_mul(const PolyQ& a, const PolyQ& b) {
  if (a.empty() || b.empty()) return {};
  PolyQ out(a.size() + b.size() - 1, rational{});
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i].is_zero()) continue;
    for (std::size_t j = 0; j < b.size(); ++j) {
      out[i + j] = out[i + j] + a[i] * b[j];
    }
  }
  trim_q(out);
  return out;
}

PolyQ q_deriv(const PolyQ& a) {
  if (a.size() <= 1) return {};
  PolyQ out;
  out.reserve(a.size() - 1);
  for (std::size_t k = 1; k < a.size(); ++k) {
    out.push_back(rational(bigint(static_cast<long long>(k))) * a[k]);
  }
  trim_q(out);
  return out;
}

std::pair<PolyQ, PolyQ> q_divmod(const PolyQ& a, const PolyQ& b) {
  PolyQ rem = a;
  PolyQ den = b;
  trim_q(rem);
  trim_q(den);
  if (den.empty()) throw cert_reject("zero polynomial divisor");
  const int db = static_cast<int>(den.size()) - 1;
  const rational lb = den.back();
  if (static_cast<int>(rem.size()) - 1 < db) return {{}, rem};
  PolyQ quo(rem.size() - den.size() + 1, rational{});
  while (!rem.empty() && static_cast<int>(rem.size()) - 1 >= db) {
    const std::size_t sh = rem.size() - den.size();
    const rational coeff = rem.back() / lb;
    quo[sh] = quo[sh] + coeff;
    for (std::size_t j = 0; j < den.size(); ++j) {
      rem[sh + j] = rem[sh + j] - coeff * den[j];
    }
    trim_q(rem);
  }
  trim_q(quo);
  return {quo, rem};
}

std::tuple<PolyQ, PolyQ, PolyQ> q_xgcd(const PolyQ& a, const PolyQ& b) {
  PolyQ r0 = a, r1 = b;
  trim_q(r0);
  trim_q(r1);
  PolyQ s0{rational(bigint(1))}, s1{};
  PolyQ t0{}, t1{rational(bigint(1))};
  while (!r1.empty()) {
    auto [q, r] = q_divmod(r0, r1);
    PolyQ ns = q_sub(s0, q_mul(q, s1));
    PolyQ nt = q_sub(t0, q_mul(q, t1));
    r0 = std::move(r1);
    r1 = std::move(r);
    s0 = std::move(s1);
    s1 = std::move(ns);
    t0 = std::move(t1);
    t1 = std::move(nt);
  }
  if (!r0.empty()) {
    const rational inv = rational(bigint(1)) / r0.back();
    r0 = q_scale(inv, r0);
    s0 = q_scale(inv, s0);
    t0 = q_scale(inv, t0);
  }
  return {r0, s0, t0};
}

PolyQ q_gcd(const PolyQ& a, const PolyQ& b) {
  PolyQ r0 = a, r1 = b;
  trim_q(r0);
  trim_q(r1);
  if (!r0.empty()) r0 = q_scale(rational(bigint(1)) / r0.back(), r0);
  if (!r1.empty()) r1 = q_scale(rational(bigint(1)) / r1.back(), r1);
  while (!r1.empty()) {
    PolyQ r = q_divmod(r0, r1).second;
    if (!r.empty()) r = q_scale(rational(bigint(1)) / r.back(), r);
    r0 = std::move(r1);
    r1 = std::move(r);
  }
  return r0;
}

rational q_eval(const PolyQ& p, const rational& x) {
  rational acc{};
  for (std::size_t i = p.size(); i-- > 0;) acc = acc * x + p[i];
  return acc;
}

/** Exact Gaussian elimination over Q solving `mat * [u | h] = [rhs1 | rhs2]`
    and returning `{det(mat), u, h}`, or `{0, {}, {}}` if singular. */
std::tuple<rational, std::vector<rational>, std::vector<rational>>
gauss_solve_two_rhs_with_det(std::vector<std::vector<rational>> mat,
                             const std::vector<rational>& rhs1,
                             const std::vector<rational>& rhs2) {
  const std::size_t n = mat.size();
  std::vector<std::vector<rational>> aug(
      n, std::vector<rational>(n + 2, rational{}));
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t c = 0; c < n; ++c) aug[r][c] = mat[r][c];
    aug[r][n] = rhs1[r];
    aug[r][n + 1] = rhs2[r];
  }
  rational det_val(bigint(1));
  for (std::size_t col = 0; col < n; ++col) {
    std::size_t piv = col;
    while (piv < n && aug[piv][col].is_zero()) ++piv;
    if (piv == n) return {rational{}, {}, {}};
    if (piv != col) {
      std::swap(aug[piv], aug[col]);
      det_val = -det_val;
    }
    const rational pv = aug[col][col];
    det_val = det_val * pv;
    const rational inv_pv = rational(bigint(1)) / pv;
    for (std::size_t j = col; j < n + 2; ++j) aug[col][j] = aug[col][j] * inv_pv;
    for (std::size_t r = 0; r < n; ++r) {
      if (r == col || aug[r][col].is_zero()) continue;
      const rational fac = aug[r][col];
      for (std::size_t j = col; j < n + 2; ++j) {
        aug[r][j] = aug[r][j] - fac * aug[col][j];
      }
    }
  }
  std::vector<rational> u_sol(n), h_sol(n);
  for (std::size_t i = 0; i < n; ++i) {
    u_sol[i] = aug[i][n];
    h_sol[i] = aug[i][n + 1];
  }
  return {det_val, std::move(u_sol), std::move(h_sol)};
}

/** Exact Newton divided-difference polynomial interpolation over Q. */
PolyQ interpolate_poly_q(const std::vector<rational>& xs,
                         const std::vector<rational>& ys) {
  const std::size_t n = xs.size();
  if (n == 0) return {};
  std::vector<rational> dd = ys;
  for (std::size_t j = 1; j < n; ++j) {
    for (std::size_t i = n - 1; i >= j; --i) {
      dd[i] = (dd[i] - dd[i - 1]) / (xs[i] - xs[i - j]);
      if (i == j) break;
    }
  }
  PolyQ acc{dd[n - 1]};
  trim_q(acc);
  for (std::size_t i = n - 1; i-- > 0;) {
    const PolyQ lin{-xs[i], rational(bigint(1))};
    acc = q_add(PolyQ{dd[i]}, q_mul(acc, lin));
  }
  return acc;
}

/** Exact polynomial division of `a(x, t)` in Q[x][t] by MONIC `r_mon(t)` in Q[t]. */
std::pair<PolyQXT, PolyQXT> bivar_divmod_monic_t(PolyQXT rem,
                                                 const PolyQ& r_mon) {
  trim_qxt(rem);
  const int dr = static_cast<int>(r_mon.size()) - 1;
  if (dr < 1) throw cert_reject("invalid monic R(t) degree");
  if (static_cast<int>(rem.size()) - 1 < dr) return {{}, rem};
  PolyQXT quo(rem.size() - r_mon.size() + 1);
  while (!rem.empty() && static_cast<int>(rem.size()) - 1 >= dr) {
    const std::size_t sh = rem.size() - r_mon.size();
    const PolyQ lead_px = rem.back();
    quo[sh] = q_add(quo[sh], lead_px);
    for (std::size_t j = 0; j < r_mon.size(); ++j) {
      if (r_mon[j].is_zero()) continue;
      rem[sh + j] = q_sub(rem[sh + j], q_scale(r_mon[j], lead_px));
    }
    trim_qxt(rem);
  }
  trim_qxt(quo);
  return {std::move(quo), std::move(rem)};
}

PolyQ q_pow(PolyQ base, long long exp) {
  PolyQ res{rational(bigint(1))};
  long long e = exp;
  while (e > 0) {
    if (e & 1LL) res = q_mul(res, base);
    base = q_mul(base, base);
    e >>= 1LL;
  }
  return res;
}

std::pair<PolyZ, bigint> clear_poly_to_primitive_z(const PolyQ& p) {
  if (p.empty()) return {{}, bigint(1)};
  bigint lcm_d(1);
  for (const rational& c : p) lcm_d = lcm_bigint(lcm_d, c.den());
  PolyZ z_cs;
  z_cs.reserve(p.size());
  bigint g_n(0);
  for (const rational& c : p) {
    const bigint v = c.num() * (lcm_d / c.den());
    g_n = ax::gcd(g_n, ax::abs(v));
    z_cs.push_back(v);
  }
  if (!g_n.is_zero() && g_n > bigint(1)) {
    for (bigint& v : z_cs) v = v / g_n;
  }
  trim_z(z_cs);
  if (!z_cs.empty() && z_cs.back().is_negative()) {
    for (bigint& v : z_cs) v = -v;
  }
  const bigint lead_z = z_cs.empty() ? bigint(1) : z_cs.back();
  const rational lead_q = p.back();
  const rational scale_q = rational(lead_z) / lead_q;
  if (!(scale_q.den() == bigint(1)) || scale_q.num() <= bigint(0)) {
    throw cert_reject("failed to clear polynomial to positive primitive Z[t]");
  }
  return {z_cs, scale_q.num()};
}

// ----------------------------------------- rational functions over Q(x)

struct RawRatFnX {
  PolyQ num;
  PolyQ den;  // strictly non-empty; NOT gcd-cancelled so x/x preserves den = x

  static RawRatFnX from_q(const rational& c) {
    return {c.is_zero() ? PolyQ{} : PolyQ{c}, PolyQ{rational(bigint(1))}};
  }

  RawRatFnX neg() const { return {q_scale(rational(bigint(-1)), num), den}; }

  RawRatFnX add(const RawRatFnX& o) const {
    return {q_add(q_mul(num, o.den), q_mul(o.num, den)), q_mul(den, o.den)};
  }

  RawRatFnX sub(const RawRatFnX& o) const { return add(o.neg()); }

  RawRatFnX mul(const RawRatFnX& o) const {
    return {q_mul(num, o.num), q_mul(den, o.den)};
  }

  RawRatFnX div(const RawRatFnX& o) const {
    if (o.num.empty()) throw cert_reject("zero denominator");
    return {q_mul(num, o.den), q_mul(den, o.num)};
  }
};

struct RatFnX {
  PolyQ num;
  PolyQ den;  // monic, non-empty, gcd(num, den) == 1

  static RatFnX zero() { return {{}, PolyQ{rational(bigint(1))}}; }
  static RatFnX one() {
    return {PolyQ{rational(bigint(1))}, PolyQ{rational(bigint(1))}};
  }
  static RatFnX from_q(const rational& c) {
    return c.is_zero() ? zero()
                       : RatFnX{PolyQ{c}, PolyQ{rational(bigint(1))}};
  }

  static RatFnX make(PolyQ n, PolyQ d) {
    trim_q(n);
    trim_q(d);
    if (d.empty()) throw cert_reject("zero denominator");
    if (n.empty()) return zero();
    const PolyQ g = q_gcd(n, d);
    if (g.size() > 1) {
      n = q_divmod(n, g).first;
      d = q_divmod(d, g).first;
    }
    const rational inv = rational(bigint(1)) / d.back();
    return {q_scale(inv, n), q_scale(inv, d)};
  }

  bool is_zero() const { return num.empty(); }

  bool operator==(const RatFnX& o) const {
    return num == o.num && den == o.den;
  }

  RatFnX neg() const { return {q_scale(rational(bigint(-1)), num), den}; }

  RatFnX add(const RatFnX& o) const {
    return make(q_add(q_mul(num, o.den), q_mul(o.num, den)), q_mul(den, o.den));
  }

  RatFnX sub(const RatFnX& o) const { return add(o.neg()); }

  RatFnX mul(const RatFnX& o) const {
    return make(q_mul(num, o.num), q_mul(den, o.den));
  }

  RatFnX div(const RatFnX& o) const {
    if (o.is_zero()) throw cert_reject("zero denominator");
    return make(q_mul(num, o.den), q_mul(den, o.num));
  }

  RatFnX deriv_x() const {
    if (is_zero()) return zero();
    return make(q_sub(q_mul(q_deriv(num), den), q_mul(num, q_deriv(den))),
                q_mul(den, den));
  }
};

// ----------------------------------------- AST evaluation & validation

long long eval_bounded_int_exp(const rptr& node, long long max_abs = 256) {
  if (!node) throw cert_reject("missing exponent");
  if (node->k == rkind::neg) {
    const long long inner = eval_bounded_int_exp(node->ch[0], max_abs);
    return -inner;
  }
  if (node->k != rkind::num) {
    throw cert_reject("non-integer exponent");
  }
  if (node->text.size() > 6) throw cert_reject("exponent too large");
  const long long val = std::stoll(node->text);
  if (val < -max_abs || val > max_abs) throw cert_reject("exponent out of bounds");
  return val;
}

rational eval_const_rational(const rptr& node) {
  switch (node->k) {
    case rkind::num:
      return rational(bigint(node->text));
    case rkind::neg:
      return -eval_const_rational(node->ch[0]);
    case rkind::add:
      return eval_const_rational(node->ch[0]) + eval_const_rational(node->ch[1]);
    case rkind::sub:
      return eval_const_rational(node->ch[0]) - eval_const_rational(node->ch[1]);
    case rkind::mul:
      return eval_const_rational(node->ch[0]) * eval_const_rational(node->ch[1]);
    case rkind::div: {
      const rational d = eval_const_rational(node->ch[1]);
      if (d.is_zero()) throw cert_reject("zero denominator");
      return eval_const_rational(node->ch[0]) / d;
    }
    case rkind::pow: {
      const rational base = eval_const_rational(node->ch[0]);
      const long long exp = eval_bounded_int_exp(node->ch[1], 64);
      if (exp == 0) return rational(bigint(1));
      if (exp < 0 && base.is_zero()) throw cert_reject("zero denominator");
      const unsigned long long aexp =
          static_cast<unsigned long long>(exp < 0 ? -exp : exp);
      const rational p(ax::pow(base.num(), aexp), ax::pow(base.den(), aexp));
      return exp < 0 ? (rational(bigint(1)) / p) : p;
    }
    case rkind::sym:
    case rkind::fn:
      throw cert_reject("expected rational constant");
  }
  throw cert_reject("invalid constant expression");
}

RawRatFnX eval_raw_ratfn_x(const rptr& node, std::string_view var_x) {
  switch (node->k) {
    case rkind::num:
      return RawRatFnX::from_q(rational(bigint(node->text)));
    case rkind::sym:
      if (is_reserved_nonfinite_sym(node->text)) {
        throw cert_reject("non-finite or complex symbol: " + node->text);
      }
      if (node->text != var_x) {
        throw cert_reject("unexpected free symbol: " + node->text);
      }
      return {PolyQ{rational{}, rational(bigint(1))},
              PolyQ{rational(bigint(1))}};
    case rkind::neg:
      return eval_raw_ratfn_x(node->ch[0], var_x).neg();
    case rkind::add:
      return eval_raw_ratfn_x(node->ch[0], var_x)
          .add(eval_raw_ratfn_x(node->ch[1], var_x));
    case rkind::sub:
      return eval_raw_ratfn_x(node->ch[0], var_x)
          .sub(eval_raw_ratfn_x(node->ch[1], var_x));
    case rkind::mul:
      return eval_raw_ratfn_x(node->ch[0], var_x)
          .mul(eval_raw_ratfn_x(node->ch[1], var_x));
    case rkind::div:
      return eval_raw_ratfn_x(node->ch[0], var_x)
          .div(eval_raw_ratfn_x(node->ch[1], var_x));
    case rkind::pow: {
      const RawRatFnX base = eval_raw_ratfn_x(node->ch[0], var_x);
      const long long exp = eval_bounded_int_exp(node->ch[1], 128);
      if (exp == 0) return RawRatFnX::from_q(rational(bigint(1)));
      if (exp > 0) {
        return {q_pow(base.num, exp), q_pow(base.den, exp)};
      }
      if (base.num.empty()) throw cert_reject("zero denominator");
      return {q_pow(base.den, -exp), q_pow(base.num, -exp)};
    }
    case rkind::fn:
      throw cert_reject("unsupported function in rational part: " + node->text);
  }
  throw cert_reject("invalid rational expression");
}

PolyQ eval_univar_poly_q(const rptr& node, std::string_view var_s) {
  switch (node->k) {
    case rkind::num: {
      const bigint v(node->text);
      return v.is_zero() ? PolyQ{} : PolyQ{rational(v)};
    }
    case rkind::sym:
      if (is_reserved_nonfinite_sym(node->text)) {
        throw cert_reject("non-finite or complex symbol: " + node->text);
      }
      if (node->text != var_s) {
        throw cert_reject("unexpected symbol in univariate polynomial: " +
                          node->text);
      }
      return PolyQ{rational{}, rational(bigint(1))};
    case rkind::neg:
      return q_scale(rational(bigint(-1)), eval_univar_poly_q(node->ch[0], var_s));
    case rkind::add:
      return q_add(eval_univar_poly_q(node->ch[0], var_s),
                   eval_univar_poly_q(node->ch[1], var_s));
    case rkind::sub:
      return q_sub(eval_univar_poly_q(node->ch[0], var_s),
                   eval_univar_poly_q(node->ch[1], var_s));
    case rkind::mul:
      return q_mul(eval_univar_poly_q(node->ch[0], var_s),
                   eval_univar_poly_q(node->ch[1], var_s));
    case rkind::div: {
      const rational d = eval_const_rational(node->ch[1]);
      if (d.is_zero()) throw cert_reject("zero denominator");
      return q_scale(rational(bigint(1)) / d,
                     eval_univar_poly_q(node->ch[0], var_s));
    }
    case rkind::pow: {
      const PolyQ base = eval_univar_poly_q(node->ch[0], var_s);
      const long long exp = eval_bounded_int_exp(node->ch[1], 128);
      if (exp < 0) throw cert_reject("negative exponent in polynomial");
      return q_pow(base, exp);
    }
    case rkind::fn:
      throw cert_reject("unsupported function in polynomial: " + node->text);
  }
  throw cert_reject("invalid polynomial expression");
}

PolyQXT bivar_add(const PolyQXT& a, const PolyQXT& b) {
  const std::size_t n = std::max(a.size(), b.size());
  PolyQXT out(n);
  for (std::size_t i = 0; i < n; ++i) {
    const PolyQ ca = (i < a.size()) ? a[i] : PolyQ{};
    const PolyQ cb = (i < b.size()) ? b[i] : PolyQ{};
    out[i] = q_add(ca, cb);
  }
  trim_qxt(out);
  return out;
}

PolyQXT bivar_scale_q(const rational& s, const PolyQXT& a) {
  if (s.is_zero() || a.empty()) return {};
  PolyQXT out;
  out.reserve(a.size());
  for (const PolyQ& px : a) out.push_back(q_scale(s, px));
  trim_qxt(out);
  return out;
}

PolyQXT bivar_mul(const PolyQXT& a, const PolyQXT& b) {
  if (a.empty() || b.empty()) return {};
  PolyQXT out(a.size() + b.size() - 1);
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i].empty()) continue;
    for (std::size_t j = 0; j < b.size(); ++j) {
      if (b[j].empty()) continue;
      out[i + j] = q_add(out[i + j], q_mul(a[i], b[j]));
    }
  }
  trim_qxt(out);
  return out;
}

PolyQXT eval_bivar_poly_qxt(const rptr& node, std::string_view var_x,
                            std::string_view var_t) {
  switch (node->k) {
    case rkind::num: {
      const bigint v(node->text);
      return v.is_zero() ? PolyQXT{} : PolyQXT{PolyQ{rational(v)}};
    }
    case rkind::sym:
      if (is_reserved_nonfinite_sym(node->text)) {
        throw cert_reject("non-finite or complex symbol: " + node->text);
      }
      if (node->text == var_x) {
        return PolyQXT{PolyQ{rational{}, rational(bigint(1))}};
      }
      if (node->text == var_t) {
        return PolyQXT{PolyQ{}, PolyQ{rational(bigint(1))}};
      }
      throw cert_reject("unexpected symbol in bivariate log argument: " +
                        node->text);
    case rkind::neg:
      return bivar_scale_q(rational(bigint(-1)),
                           eval_bivar_poly_qxt(node->ch[0], var_x, var_t));
    case rkind::add:
      return bivar_add(eval_bivar_poly_qxt(node->ch[0], var_x, var_t),
                       eval_bivar_poly_qxt(node->ch[1], var_x, var_t));
    case rkind::sub:
      return bivar_add(
          eval_bivar_poly_qxt(node->ch[0], var_x, var_t),
          bivar_scale_q(rational(bigint(-1)),
                        eval_bivar_poly_qxt(node->ch[1], var_x, var_t)));
    case rkind::mul:
      return bivar_mul(eval_bivar_poly_qxt(node->ch[0], var_x, var_t),
                       eval_bivar_poly_qxt(node->ch[1], var_x, var_t));
    case rkind::div: {
      const rational d = eval_const_rational(node->ch[1]);
      if (d.is_zero()) throw cert_reject("zero denominator");
      return bivar_scale_q(rational(bigint(1)) / d,
                           eval_bivar_poly_qxt(node->ch[0], var_x, var_t));
    }
    case rkind::pow: {
      PolyQXT base = eval_bivar_poly_qxt(node->ch[0], var_x, var_t);
      long long exp = eval_bounded_int_exp(node->ch[1], 64);
      if (exp < 0) throw cert_reject("negative exponent in polynomial log argument");
      PolyQXT res{PolyQ{rational(bigint(1))}};
      while (exp > 0) {
        if (exp & 1LL) res = bivar_mul(res, base);
        base = bivar_mul(base, base);
        exp >>= 1LL;
      }
      return res;
    }
    case rkind::fn:
      throw cert_reject("unsupported nested function in log argument: " +
                        node->text);
  }
  throw cert_reject("invalid bivariate polynomial");
}

struct RootSumTermSpec {
  PolyQ r_monic_q;
  PolyQ c_poly_q;
  PolyQXT g_bivar_q;
};

int max_deg_x(const PolyQXT& g) {
  int mx = -1;
  for (const PolyQ& px : g) {
    mx = std::max(mx, static_cast<int>(px.size()) - 1);
  }
  return mx;
}

void flatten_signed_terms(const rptr& node, const rational& sign_scale,
                          std::vector<std::pair<rational, rptr>>& out) {
  if (node->k == rkind::add) {
    flatten_signed_terms(node->ch[0], sign_scale, out);
    flatten_signed_terms(node->ch[1], sign_scale, out);
    return;
  }
  if (node->k == rkind::sub) {
    flatten_signed_terms(node->ch[0], sign_scale, out);
    flatten_signed_terms(node->ch[1], -sign_scale, out);
    return;
  }
  if (node->k == rkind::neg) {
    flatten_signed_terms(node->ch[0], -sign_scale, out);
    return;
  }
  out.emplace_back(sign_scale, node);
}

void collect_mul_div_factors(const rptr& node, bool invert,
                             std::vector<std::pair<bool, rptr>>& factors) {
  if (node->k == rkind::mul) {
    collect_mul_div_factors(node->ch[0], invert, factors);
    collect_mul_div_factors(node->ch[1], invert, factors);
    return;
  }
  if (node->k == rkind::div) {
    collect_mul_div_factors(node->ch[0], invert, factors);
    collect_mul_div_factors(node->ch[1], !invert, factors);
    return;
  }
  if (node->k == rkind::neg) {
    factors.emplace_back(false,
                         std::make_shared<rnode>(rnode{
                             rkind::neg,
                             {},
                             {std::make_shared<rnode>(rnode{rkind::num, "1", {}})}}));
    collect_mul_div_factors(node->ch[0], invert, factors);
    return;
  }
  factors.emplace_back(invert, node);
}

bool contains_fn_call(const rptr& node) {
  if (!node) return false;
  if (node->k == rkind::fn) return true;
  for (const rptr& c : node->ch) {
    if (contains_fn_call(c)) return true;
  }
  return false;
}

void parse_rootsum_body(const rptr& body_node, const PolyQ& r_monic_q,
                        const rational& outer_scale, std::string_view var_x,
                        std::string_view var_t,
                        std::vector<RootSumTermSpec>& rs_terms) {
  std::vector<std::pair<rational, rptr>> bterms;
  flatten_signed_terms(body_node, outer_scale, bterms);
  for (const auto& [bscale, bnode] : bterms) {
    std::vector<std::pair<bool, rptr>> factors;
    collect_mul_div_factors(bnode, false, factors);
    rptr log_node = nullptr;
    PolyQ c_poly{bscale};
    trim_q(c_poly);
    for (const auto& [inv, f] : factors) {
      if (!inv && f->k == rkind::fn && f->text == "log" && f->ch.size() == 1 &&
          !log_node) {
        log_node = f;
      } else if (inv) {
        const rational d = eval_const_rational(f);
        if (d.is_zero()) throw cert_reject("zero denominator");
        c_poly = q_scale(rational(bigint(1)) / d, c_poly);
      } else {
        c_poly = q_mul(c_poly, eval_univar_poly_q(f, var_t));
      }
    }
    if (!log_node) {
      throw cert_reject("RootSum body summand must have form c(t)*log(G(x, t))");
    }
    PolyQXT g_biv = eval_bivar_poly_qxt(log_node->ch[0], var_x, var_t);
    if (max_deg_x(g_biv) < 1) {
      throw cert_reject("RootSum log argument must have positive degree in x");
    }
    if (!c_poly.empty()) {
      rs_terms.push_back({r_monic_q, std::move(c_poly), std::move(g_biv)});
    }
  }
}

std::pair<RawRatFnX, std::vector<RootSumTermSpec>> parse_antiderivative_raw(
    const rptr& root, std::string_view var_x) {
  std::vector<std::pair<rational, rptr>> terms;
  flatten_signed_terms(root, rational(bigint(1)), terms);
  RawRatFnX rat_acc = RawRatFnX::from_q(rational{});
  std::vector<RootSumTermSpec> rs_terms;

  for (const auto& [sgn, tnode] : terms) {
    if (!contains_fn_call(tnode)) {
      const RawRatFnX piece = eval_raw_ratfn_x(tnode, var_x);
      rat_acc = rat_acc.add(RawRatFnX::from_q(sgn).mul(piece));
      continue;
    }
    std::vector<std::pair<bool, rptr>> factors;
    collect_mul_div_factors(tnode, false, factors);
    rptr fn_main = nullptr;
    rational coeff = sgn;
    for (const auto& [inv, f] : factors) {
      if (!inv && f->k == rkind::fn && !fn_main &&
          (f->text == "RootSum" || f->text == "log")) {
        fn_main = f;
      } else if (inv) {
        const rational d = eval_const_rational(f);
        if (d.is_zero()) throw cert_reject("zero denominator");
        coeff = coeff / d;
      } else {
        coeff = coeff * eval_const_rational(f);
      }
    }
    if (!fn_main) {
      // Surface the exact unsupported function name if present:
      for (const auto& [inv, f] : factors) {
        (void)inv;
        if (f->k == rkind::fn) {
          throw cert_reject("unsupported function in antiderivative: " + f->text);
        }
      }
      throw cert_reject("unsupported non-rational summand in antiderivative");
    }
    if (fn_main->text == "log") {
      if (fn_main->ch.size() != 1) throw cert_reject("log expects 1 argument");
      const PolyQ g_x = eval_univar_poly_q(fn_main->ch[0], var_x);
      if (static_cast<int>(g_x.size()) - 1 < 1) {
        throw cert_reject("constant log argument");
      }
      if (!coeff.is_zero()) {
        rs_terms.push_back({PolyQ{-coeff, rational(bigint(1))},
                            PolyQ{rational{}, rational(bigint(1))},
                            PolyQXT{g_x}});
      }
    } else {
      if (fn_main->ch.size() != 3) {
        throw cert_reject("RootSum expects 3 arguments");
      }
      if (fn_main->ch[1]->k != rkind::sym) {
        throw cert_reject("RootSum second argument must be a bound symbol");
      }
      const std::string& var_t = fn_main->ch[1]->text;
      if (var_t == var_x || is_reserved_nonfinite_sym(var_t)) {
        throw cert_reject("invalid RootSum bound variable: " + var_t);
      }
      PolyQ r_q = eval_univar_poly_q(fn_main->ch[0], var_t);
      if (static_cast<int>(r_q.size()) - 1 < 1) {
        throw cert_reject("RootSum defining polynomial must have degree >= 1");
      }
      const rational inv_lr = rational(bigint(1)) / r_q.back();
      PolyQ r_monic = q_scale(inv_lr, r_q);
      parse_rootsum_body(fn_main->ch[2], r_monic, coeff, var_x, var_t,
                         rs_terms);
    }
  }
  return {rat_acc, rs_terms};
}

// ------------------------------------------------ Lean 4 formatting helpers

std::string fmt_poly_z(const PolyZ& p) {
  if (p.empty()) return "([] : PolyZ)";
  std::string out = "[";
  for (std::size_t i = 0; i < p.size(); ++i) {
    if (i > 0) out += ", ";
    out += p[i].to_string();
  }
  out += "]";
  return out;
}

std::string fmt_bivar_z(const PolyZXT& biv) {
  if (biv.empty()) return "([] : PolyZXT)";
  std::string out = "[";
  for (std::size_t i = 0; i < biv.size(); ++i) {
    if (i > 0) out += ", ";
    out += fmt_poly_z(biv[i]);
  }
  out += "]";
  return out;
}

std::string fmt_real_poly(const PolyZ& p, std::string_view var_lean) {
  std::vector<std::string> terms;
  for (std::size_t k = 0; k < p.size(); ++k) {
    if (p[k].is_zero()) continue;
    const std::string c = p[k].to_string();
    if (k == 0) {
      terms.push_back("(" + c + " : ℝ)");
    } else if (k == 1) {
      terms.push_back("(" + c + " : ℝ) * " + std::string(var_lean));
    } else {
      terms.push_back("(" + c + " : ℝ) * " + std::string(var_lean) + " ^ " +
                      std::to_string(k));
    }
  }
  if (terms.empty()) return "((0 : ℝ))";
  std::string out = "(";
  for (std::size_t i = 0; i < terms.size(); ++i) {
    if (i > 0) out += " + ";
    out += terms[i];
  }
  out += ")";
  return out;
}

std::pair<PolyZ, PolyZ> clear_pair_to_z(const PolyQ& a, const PolyQ& b) {
  bigint lcm_d(1);
  for (const rational& c : a) lcm_d = lcm_bigint(lcm_d, c.den());
  for (const rational& c : b) lcm_d = lcm_bigint(lcm_d, c.den());
  PolyZ az, bz;
  az.reserve(a.size());
  bz.reserve(b.size());
  for (const rational& c : a) az.push_back(c.num() * (lcm_d / c.den()));
  for (const rational& c : b) bz.push_back(c.num() * (lcm_d / c.den()));
  trim_z(az);
  trim_z(bz);
  return {az, bz};
}

PolyZ poly_deriv_z(const PolyZ& p) {
  if (p.size() <= 1) return {};
  PolyZ out;
  out.reserve(p.size() - 1);
  for (std::size_t k = 1; k < p.size(); ++k) {
    out.push_back(bigint(static_cast<long long>(k)) * p[k]);
  }
  trim_z(out);
  return out;
}

PolyZ poly_add_z(const PolyZ& a, const PolyZ& b) {
  const std::size_t n = std::max(a.size(), b.size());
  PolyZ out(n, bigint(0));
  for (std::size_t i = 0; i < n; ++i) {
    const bigint ca = (i < a.size()) ? a[i] : bigint(0);
    const bigint cb = (i < b.size()) ? b[i] : bigint(0);
    out[i] = ca + cb;
  }
  trim_z(out);
  return out;
}

PolyZ poly_sub_z(const PolyZ& a, const PolyZ& b) {
  const std::size_t n = std::max(a.size(), b.size());
  PolyZ out(n, bigint(0));
  for (std::size_t i = 0; i < n; ++i) {
    const bigint ca = (i < a.size()) ? a[i] : bigint(0);
    const bigint cb = (i < b.size()) ? b[i] : bigint(0);
    out[i] = ca - cb;
  }
  trim_z(out);
  return out;
}

PolyZ poly_mul_z(const PolyZ& a, const PolyZ& b) {
  if (a.empty() || b.empty()) return {};
  PolyZ out(a.size() + b.size() - 1, bigint(0));
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i].is_zero()) continue;
    for (std::size_t j = 0; j < b.size(); ++j) {
      out[i + j] = out[i + j] + a[i] * b[j];
    }
  }
  trim_z(out);
  return out;
}

}  // namespace

std::string lean_rootsum_trace_prelude() {
  return
      "import Mathlib.Tactic.Ring\n"
      "import Mathlib.Tactic.FieldSimp\n"
      "import Mathlib.Tactic.Linarith\n"
      "import Mathlib.Tactic.NormNum\n"
      "import Mathlib.Data.Real.Basic\n\n"
      "set_option linter.unusedVariables false\n"
      "set_option linter.unusedSimpArgs false\n"
      "set_option linter.unnecessarySeqFocus false\n\n"
      "abbrev PolyZ := List Int\n\n"
      "def getZ : List Int → Nat → Int\n"
      "  | [], _ => 0\n"
      "  | x :: _, 0 => x\n"
      "  | _ :: xs, k + 1 => getZ xs k\n\n"
      "def getRowZ : List (List Int) → Nat → List Int\n"
      "  | [], _ => []\n"
      "  | r :: _, 0 => r\n"
      "  | _ :: rs, k + 1 => getRowZ rs k\n\n"
      "def polyTrimZ : PolyZ → PolyZ\n"
      "  | [] => []\n"
      "  | c :: cs =>\n"
      "    let rest := polyTrimZ cs\n"
      "    if rest.isEmpty && decide (c = 0) then [] else c :: rest\n\n"
      "def polyAddAuxZ : PolyZ → PolyZ → PolyZ\n"
      "  | [], q => q\n"
      "  | p, [] => p\n"
      "  | a :: as_, b :: bs => (a + b) :: polyAddAuxZ as_ bs\n\n"
      "def polyAddZ (p q : PolyZ) : PolyZ := polyTrimZ (polyAddAuxZ p q)\n"
      "def polyScaleZ (s : Int) (p : PolyZ) : PolyZ := polyTrimZ (p.map (fun c => s * c))\n"
      "def polySubZ (p q : PolyZ) : PolyZ := polyAddZ p (polyScaleZ (-1) q)\n\n"
      "def polyMulAuxZ : PolyZ → PolyZ → PolyZ\n"
      "  | [], _ => []\n"
      "  | a :: as_, q => polyAddAuxZ (q.map (fun b => a * b)) (0 :: polyMulAuxZ as_ q)\n\n"
      "def polyMulZ (p q : PolyZ) : PolyZ := polyTrimZ (polyMulAuxZ p q)\n\n"
      "def polyDerivAuxZ : Int → PolyZ → PolyZ\n"
      "  | _, [] => []\n"
      "  | k, c :: cs => (k * c) :: polyDerivAuxZ (k + 1) cs\n\n"
      "def polyDerivZ (p : PolyZ) : PolyZ :=\n"
      "  match p with\n"
      "  | [] => []\n"
      "  | _ :: cs => polyTrimZ (polyDerivAuxZ 1 cs)\n\n"
      "def evalPolyZ : PolyZ → ℝ → ℝ\n"
      "  | [], _ => 0\n"
      "  | c :: cs, x => (c : ℝ) + x * evalPolyZ cs x\n\n"
      "lemma evalPolyZ_trim (p : PolyZ) (x : ℝ) : evalPolyZ (polyTrimZ p) x = evalPolyZ p x := by\n"
      "  induction p with\n"
      "  | nil => rfl\n"
      "  | cons c cs ih =>\n"
      "    simp only [polyTrimZ]\n"
      "    split_ifs with h\n"
      "    · rcases Bool.and_eq_true_iff.mp h with ⟨hemp, hc0⟩\n"
      "      have htrim_nil : polyTrimZ cs = [] := List.isEmpty_iff.mp hemp\n"
      "      have hc_zero : c = 0 := of_decide_eq_true hc0\n"
      "      rw [htrim_nil] at ih\n"
      "      simp [evalPolyZ, hc_zero, ← ih]\n"
      "    · simp [evalPolyZ, ih]\n\n"
      "lemma evalPolyZ_addAux (p q : PolyZ) (x : ℝ) :\n"
      "    evalPolyZ (polyAddAuxZ p q) x = evalPolyZ p x + evalPolyZ q x := by\n"
      "  induction p generalizing q with\n"
      "  | nil => simp [polyAddAuxZ, evalPolyZ]\n"
      "  | cons a as_ ih =>\n"
      "    cases q with\n"
      "    | nil => simp [polyAddAuxZ, evalPolyZ]\n"
      "    | cons b bs =>\n"
      "      simp only [polyAddAuxZ, evalPolyZ, ih, Int.cast_add]\n"
      "      ring\n\n"
      "theorem evalPolyZ_add (p q : PolyZ) (x : ℝ) :\n"
      "    evalPolyZ (polyAddZ p q) x = evalPolyZ p x + evalPolyZ q x := by\n"
      "  rw [polyAddZ, evalPolyZ_trim, evalPolyZ_addAux]\n\n"
      "lemma evalPolyZ_map_mul (a : Int) (q : PolyZ) (x : ℝ) :\n"
      "    evalPolyZ (q.map (fun b => a * b)) x = (a : ℝ) * evalPolyZ q x := by\n"
      "  induction q with\n"
      "  | nil => simp [evalPolyZ]\n"
      "  | cons b bs ih =>\n"
      "    simp only [List.map_cons, evalPolyZ, ih, Int.cast_mul]\n"
      "    ring\n\n"
      "lemma evalPolyZ_mulAux (p q : PolyZ) (x : ℝ) :\n"
      "    evalPolyZ (polyMulAuxZ p q) x = evalPolyZ p x * evalPolyZ q x := by\n"
      "  induction p with\n"
      "  | nil => simp [polyMulAuxZ, evalPolyZ]\n"
      "  | cons a as_ ih =>\n"
      "    simp only [polyMulAuxZ, evalPolyZ_addAux, evalPolyZ_map_mul, evalPolyZ, ih, Int.cast_zero]\n"
      "    ring\n\n"
      "theorem evalPolyZ_mul (p q : PolyZ) (x : ℝ) :\n"
      "    evalPolyZ (polyMulZ p q) x = evalPolyZ p x * evalPolyZ q x := by\n"
      "  rw [polyMulZ, evalPolyZ_trim, evalPolyZ_mulAux]\n\n"
      "abbrev MatZ := List (List Int)\n\n"
      "def dotZ : List Int → List Int → Int\n"
      "  | a :: as_, b :: bs => a * b + dotZ as_ bs\n"
      "  | _, _ => 0\n\n"
      "def rangeNat : Nat → List Nat\n"
      "  | 0 => []\n"
      "  | n + 1 => rangeNat n ++ [n]\n\n"
      "def transposeZ (d : Nat) (m : MatZ) : MatZ :=\n"
      "  (rangeNat d).map (fun j => m.map (fun row => getZ row j))\n\n"
      "def matMulZ (d : Nat) (a b : MatZ) : MatZ :=\n"
      "  let bt := transposeZ d b\n"
      "  a.map (fun row => bt.map (fun col => dotZ row col))\n\n"
      "def matScaleIdZ (d : Nat) (s : Int) : MatZ :=\n"
      "  (rangeNat d).map (fun i => (rangeNat d).map (fun j => if decide (i = j) then s else 0))\n\n"
      "def matPowZ (d : Nat) (m : MatZ) : Nat → MatZ\n"
      "  | 0 => matScaleIdZ d 1\n"
      "  | k + 1 => matMulZ d m (matPowZ d m k)\n\n"
      "def sumListZ : List Int → Int\n"
      "  | [] => 0\n"
      "  | x :: xs => x + sumListZ xs\n\n"
      "def matTraceZ (d : Nat) (m : MatZ) : Int :=\n"
      "  sumListZ ((rangeNat d).map (fun i => getZ (getRowZ m i) i))\n\n"
      "def scaledCompanionMatZ (rPrim : PolyZ) : MatZ :=\n"
      "  let d := rPrim.length - 1\n"
      "  let mR := getZ rPrim d\n"
      "  (rangeNat d).map (fun row =>\n"
      "    (rangeNat d).map (fun col =>\n"
      "      if decide (col + 1 < d) then\n"
      "        if decide (row = col + 1) then mR else 0\n"
      "      else\n"
      "        -(getZ rPrim row)))\n\n"
      "abbrev PolyZXT := List PolyZ\n\n"
      "def getPolyZ : PolyZXT → Nat → PolyZ\n"
      "  | [], _ => []\n"
      "  | p :: _, 0 => p\n"
      "  | _ :: ps, k + 1 => getPolyZ ps k\n\n"
      "def bivarTrimZ : PolyZXT → PolyZXT\n"
      "  | [] => []\n"
      "  | c :: cs =>\n"
      "    let rest := bivarTrimZ cs\n"
      "    if rest.isEmpty && c.isEmpty then [] else c :: rest\n\n"
      "def bivarAddAuxZ : PolyZXT → PolyZXT → PolyZXT\n"
      "  | [], q => q\n"
      "  | p, [] => p\n"
      "  | a :: as_, b :: bs => polyAddZ a b :: bivarAddAuxZ as_ bs\n\n"
      "def bivarAddZ (p q : PolyZXT) : PolyZXT := bivarTrimZ (bivarAddAuxZ p q)\n"
      "def bivarScaleXZ (s : PolyZ) (p : PolyZXT) : PolyZXT := bivarTrimZ (p.map (fun c => polyMulZ s c))\n"
      "def bivarSubZ (p q : PolyZXT) : PolyZXT := bivarAddZ p (bivarScaleXZ [-1] q)\n\n"
      "def bivarMulAuxZ : PolyZXT → PolyZXT → PolyZXT\n"
      "  | [], _ => []\n"
      "  | a :: as_, q => bivarAddAuxZ (q.map (fun b => polyMulZ a b)) ([] :: bivarMulAuxZ as_ q)\n\n"
      "def bivarMulZ (p q : PolyZXT) : PolyZXT := bivarTrimZ (bivarMulAuxZ p q)\n"
      "def bivarDerivXZ (p : PolyZXT) : PolyZXT := bivarTrimZ (p.map polyDerivZ)\n"
      "def liftPolyTZ (r : PolyZ) : PolyZXT := bivarTrimZ (r.map (fun c => if decide (c = 0) then [] else [c]))\n\n"
      "def sumPolyListZ : List PolyZ → PolyZ\n"
      "  | [] => []\n"
      "  | p :: ps => polyAddZ p (sumPolyListZ ps)\n\n"
      "def powInt : Int → Nat → Int\n"
      "  | _, 0 => 1\n"
      "  | b, k + 1 => b * powInt b k\n\n"
      "def scaledCompanionTracePolyXZ (rPrim : PolyZ) (wZXT : PolyZXT) : PolyZ :=\n"
      "  let d := rPrim.length - 1\n"
      "  let mR := getZ rPrim d\n"
      "  let comp := scaledCompanionMatZ rPrim\n"
      "  sumPolyListZ ((rangeNat d).map (fun k =>\n"
      "    let tr_k := matTraceZ d (matPowZ d comp k)\n"
      "    let weight := powInt mR (d - 1 - k) * tr_k\n"
      "    polyScaleZ weight (getPolyZ wZXT k)))\n\n";
}

rootsum_lean_cert to_lean_rootsum(const std::string& integrand_raw,
                                  const std::string& antiderivative_raw,
                                  const std::string& theorem_name,
                                  const expr& x) {
  rootsum_lean_cert out;
  out.theorem_name = theorem_name;
  out.integrand = integrand_raw;
  out.antiderivative = antiderivative_raw;

  if (!x.is_sym()) {
    out.reject_reason = "integration variable must be a symbol";
    return out;
  }
  const std::string& var_x = x.name();
  if (is_reserved_nonfinite_sym(var_x)) {
    out.reject_reason = "invalid integration variable symbol";
    return out;
  }
  if (!is_valid_theorem_ident(theorem_name) || theorem_name == var_x) {
    out.reject_reason = "invalid or colliding theorem_name";
    return out;
  }
  const std::string var_lean = lean_ident(var_x);

  try {
    const rptr ing_ast = raw_parser(integrand_raw).run();
    const rptr anti_ast = raw_parser(antiderivative_raw).run();

    const RawRatFnX ing_raw_rf = eval_raw_ratfn_x(ing_ast, var_x);
    const RatFnX ing_rf = RatFnX::make(ing_raw_rf.num, ing_raw_rf.den);

    auto [rat_raw_rf, rs_terms] = parse_antiderivative_raw(anti_ast, var_x);
    const RatFnX rat_rf = RatFnX::make(rat_raw_rf.num, rat_raw_rf.den);

    // Preserve un-cancelled raw integrand denominator `q_in_z` (so `x/x` keeps `x != 0`):
    auto [p_in_z, q_in_z] = clear_pair_to_z(ing_raw_rf.num, ing_raw_rf.den);
    if (q_in_z.empty()) throw cert_reject("zero denominator");

    // Preserve un-cancelled raw rational-part denominator `v0_z`:
    auto [u0_z, v0_z] = clear_pair_to_z(rat_raw_rf.num, rat_raw_rf.den);
    if (v0_z.empty()) throw cert_reject("zero denominator");

    std::vector<std::string> decide_conjuncts = {
        "(" + fmt_poly_z(q_in_z) + " ≠ [])",
        "(" + fmt_poly_z(v0_z) + " ≠ [])",
    };
    std::vector<std::string> real_den_hyps = {
        "(hq_in : " + fmt_real_poly(q_in_z, var_lean) + " ≠ 0)",
    };
    out.domain_conditions.push_back(fmt_real_poly(q_in_z, var_lean) + " ≠ 0");

    RatFnX total_deriv_rf = rat_rf.deriv_x();
    std::vector<std::string> real_sum_terms;

    const PolyZ du0_z = poly_deriv_z(u0_z);
    const PolyZ dv0_z = poly_deriv_z(v0_z);
    PolyZ poly_sum_num_z =
        poly_sub_z(poly_mul_z(du0_z, v0_z), poly_mul_z(u0_z, dv0_z));
    PolyZ poly_sum_den_z = poly_mul_z(v0_z, v0_z);

    if (!u0_z.empty()) {
      const std::string v0_r = fmt_real_poly(v0_z, var_lean);
      real_den_hyps.push_back("(hv_0 : " + v0_r + " ≠ 0)");
      out.domain_conditions.push_back(v0_r + " ≠ 0");
      real_sum_terms.push_back("((" + fmt_real_poly(du0_z, var_lean) + " * " +
                               v0_r + " - " + fmt_real_poly(u0_z, var_lean) +
                               " * " + fmt_real_poly(dv0_z, var_lean) +
                               ") / (" + v0_r + " ^ 2))");
    }

    for (std::size_t idx_l = 0; idx_l < rs_terms.size(); ++idx_l) {
      const RootSumTermSpec& term = rs_terms[idx_l];
      const PolyQ& r_mon = term.r_monic_q;
      const int d_l = static_cast<int>(r_mon.size()) - 1;
      out.extension_degrees.push_back(d_l);

      // (a) Squarefree Bezout certificate in Z[t]:
      auto [r_prim_z, m_r] = clear_poly_to_primitive_z(r_mon);
      const PolyQ dr_q = q_deriv(r_mon);
      auto [g_sq, u_sq_q, v_sq_q] = q_xgcd(r_mon, dr_q);
      if (g_sq.size() != 1 || !(g_sq[0] == rational(bigint(1)))) {
        throw cert_reject("RootSum defining polynomial is not squarefree");
      }
      auto [u_sq_z, v_sq_z] = clear_pair_to_z(u_sq_q, v_sq_q);
      bigint lcm_uv(1);
      for (const rational& c : u_sq_q) lcm_uv = lcm_bigint(lcm_uv, c.den());
      for (const rational& c : v_sq_q) lcm_uv = lcm_bigint(lcm_uv, c.den());
      const PolyZ disc_rhs_z{m_r * lcm_uv};

      decide_conjuncts.push_back("(" + fmt_poly_z(r_prim_z) + ".length = " +
                                 std::to_string(d_l + 1) + ")");
      decide_conjuncts.push_back("(getZ " + fmt_poly_z(r_prim_z) + " " +
                                 std::to_string(d_l) + " = " + m_r.to_string() +
                                 ")");
      decide_conjuncts.push_back(
          "(polyAddZ (polyMulZ " + fmt_poly_z(u_sq_z) + " " +
          fmt_poly_z(r_prim_z) + ") (polyMulZ " + fmt_poly_z(v_sq_z) +
          " (polyDerivZ " + fmt_poly_z(r_prim_z) +
          ")) = " + fmt_poly_z(disc_rhs_z) + ")");

      // (b) Bivariate coprimality & modular quotient via exact Cramer
      // evaluation-interpolation on M_G(x) in Q[x]^{d x d} + exact Q[x][t]
      // division verification (eliminates Q(x)[t] PRS blowup completely):
      const int deg_gx = std::max(1, max_deg_x(term.g_bivar_q));
      const std::size_t n_pts =
          static_cast<std::size_t>(d_l * deg_gx + 1);

      // Precompute `t^m mod R(t)` for `m = 0 .. 2*d_l - 2` over Q[t]:
      std::vector<PolyQ> t_pow_mod(static_cast<std::size_t>(2 * d_l));
      for (int m = 0; m < 2 * d_l; ++m) {
        PolyQ tm(static_cast<std::size_t>(m + 1), rational{});
        tm[static_cast<std::size_t>(m)] = rational(bigint(1));
        t_pow_mod[static_cast<std::size_t>(m)] = q_divmod(tm, r_mon).second;
      }

      PolyQXT g_mod = bivar_divmod_monic_t(term.g_bivar_q, r_mon).second;
      PolyQXT dg_biv;
      for (const PolyQ& px : term.g_bivar_q) dg_biv.push_back(q_deriv(px));
      trim_qxt(dg_biv);
      PolyQXT c_lift;
      for (const rational& c : term.c_poly_q) {
        c_lift.push_back(c.is_zero() ? PolyQ{} : PolyQ{c});
      }
      trim_qxt(c_lift);
      const PolyQXT num_biv = bivar_mul(c_lift, dg_biv);
      const PolyQXT num_mod = bivar_divmod_monic_t(num_biv, r_mon).second;

      std::vector<rational> xs_pts;
      std::vector<rational> ys_det;
      std::vector<std::vector<rational>> ys_u(static_cast<std::size_t>(d_l));
      std::vector<std::vector<rational>> ys_h(static_cast<std::size_t>(d_l));
      xs_pts.reserve(n_pts);
      ys_det.reserve(n_pts);

      int singular_skips = 0;
      const int max_skips = d_l * deg_gx;
      for (int idx = 0; xs_pts.size() < n_pts; ++idx) {
        const long long s_int =
            (idx == 0) ? 0LL : ((idx & 1) != 0 ? (idx + 1) / 2 : -(idx / 2));
        const rational sv{bigint(s_int)};

        std::vector<rational> g_at_s(static_cast<std::size_t>(d_l), rational{});
        std::vector<rational> n_at_s(static_cast<std::size_t>(d_l), rational{});
        for (int k = 0; k < d_l; ++k) {
          if (static_cast<std::size_t>(k) < g_mod.size()) {
            g_at_s[static_cast<std::size_t>(k)] =
                q_eval(g_mod[static_cast<std::size_t>(k)], sv);
          }
          if (static_cast<std::size_t>(k) < num_mod.size()) {
            n_at_s[static_cast<std::size_t>(k)] =
                q_eval(num_mod[static_cast<std::size_t>(k)], sv);
          }
        }

        std::vector<std::vector<rational>> mat(
            static_cast<std::size_t>(d_l),
            std::vector<rational>(static_cast<std::size_t>(d_l), rational{}));
        for (int col = 0; col < d_l; ++col) {
          for (int k = 0; k < d_l; ++k) {
            const rational& gk = g_at_s[static_cast<std::size_t>(k)];
            if (gk.is_zero()) continue;
            const PolyQ& mv = t_pow_mod[static_cast<std::size_t>(col + k)];
            for (std::size_t row = 0;
                 row < mv.size() && row < static_cast<std::size_t>(d_l); ++row) {
              mat[row][static_cast<std::size_t>(col)] =
                  mat[row][static_cast<std::size_t>(col)] + gk * mv[row];
            }
          }
        }
        std::vector<rational> e0_rhs(static_cast<std::size_t>(d_l), rational{});
        e0_rhs[0] = rational(bigint(1));

        auto [det_v, u_vec, h_vec] =
            gauss_solve_two_rhs_with_det(std::move(mat), e0_rhs, n_at_s);
        if (det_v.is_zero()) {
          ++singular_skips;
          if (singular_skips > max_skips) {
            throw cert_reject("log argument G(x, t) is not coprime to R(t)");
          }
          continue;
        }
        xs_pts.push_back(sv);
        ys_det.push_back(det_v);
        for (int k = 0; k < d_l; ++k) {
          ys_u[static_cast<std::size_t>(k)].push_back(
              det_v * u_vec[static_cast<std::size_t>(k)]);
          ys_h[static_cast<std::size_t>(k)].push_back(
              det_v * h_vec[static_cast<std::size_t>(k)]);
        }
      }

      const PolyQ det_poly_x = interpolate_poly_q(xs_pts, ys_det);
      if (det_poly_x.empty()) {
        throw cert_reject("log argument G(x, t) is not coprime to R(t)");
      }
      PolyQXT u_cramer_qxt(static_cast<std::size_t>(d_l));
      PolyQXT h_cramer_qxt(static_cast<std::size_t>(d_l));
      for (int k = 0; k < d_l; ++k) {
        u_cramer_qxt[static_cast<std::size_t>(k)] =
            interpolate_poly_q(xs_pts, ys_u[static_cast<std::size_t>(k)]);
        h_cramer_qxt[static_cast<std::size_t>(k)] =
            interpolate_poly_q(xs_pts, ys_h[static_cast<std::size_t>(k)]);
      }

      // Cancel common Q[x] factor across `(det_poly_x, u_cramer_qxt)` -> `(den_inv_x, u_inv_qxt)`:
      PolyQ g_u_x = det_poly_x;
      for (const PolyQ& px : u_cramer_qxt) {
        if (!px.empty()) g_u_x = q_gcd(g_u_x, px);
      }
      PolyQ den_inv_x = (g_u_x.size() > 1) ? q_divmod(det_poly_x, g_u_x).first
                                           : det_poly_x;
      const rational inv_ld_u = rational(bigint(1)) / den_inv_x.back();
      den_inv_x = q_scale(inv_ld_u, den_inv_x);
      PolyQXT u_inv_qxt;
      for (const PolyQ& px : u_cramer_qxt) {
        PolyQ q_px = (g_u_x.size() > 1 && !px.empty())
                         ? q_divmod(px, g_u_x).first
                         : px;
        u_inv_qxt.push_back(q_scale(inv_ld_u, q_px));
      }
      trim_qxt(u_inv_qxt);

      // Exact polynomial quotient `v_inv_qxt = (den_inv_x - u_inv_qxt * G) / R` in Q[x][t]:
      const PolyQXT diff_inv = bivar_add(
          PolyQXT{den_inv_x},
          bivar_scale_q(rational(bigint(-1)),
                        bivar_mul(u_inv_qxt, term.g_bivar_q)));
      auto [v_inv_qxt, rem_inv_chk] = bivar_divmod_monic_t(diff_inv, r_mon);
      if (!rem_inv_chk.empty()) {
        throw cert_reject("log argument G(x, t) is not coprime to R(t)");
      }

      bigint lcm_g_q(1);
      for (const PolyQ& px : term.g_bivar_q) {
        for (const rational& c : px) lcm_g_q = lcm_bigint(lcm_g_q, c.den());
      }
      PolyZXT g_zxt;
      for (const PolyQ& px : term.g_bivar_q) {
        PolyZ row;
        for (const rational& c : px) {
          row.push_back(c.num() * (lcm_g_q / c.den()));
        }
        g_zxt.push_back(std::move(row));
      }
      trim_zxt(g_zxt);

      bigint lcm_inv_s(1);
      for (const rational& c : den_inv_x) {
        lcm_inv_s = lcm_bigint(lcm_inv_s, c.den());
      }
      for (const PolyQ& px : u_inv_qxt) {
        for (const rational& c : px) lcm_inv_s = lcm_bigint(lcm_inv_s, c.den());
      }
      for (const PolyQ& px : v_inv_qxt) {
        for (const rational& c : px) lcm_inv_s = lcm_bigint(lcm_inv_s, c.den());
      }

      PolyZXT u_inv_zxt, v_inv_zxt;
      for (const PolyQ& px : u_inv_qxt) {
        PolyZ row;
        for (const rational& c : px) {
          row.push_back(c.num() * ((m_r * lcm_inv_s) / c.den()));
        }
        u_inv_zxt.push_back(std::move(row));
      }
      for (const PolyQ& px : v_inv_qxt) {
        PolyZ row;
        for (const rational& c : px) {
          row.push_back(c.num() * ((lcm_g_q * lcm_inv_s) / c.den()));
        }
        v_inv_zxt.push_back(std::move(row));
      }
      PolyZ delta_inv_z;
      for (const rational& c : den_inv_x) {
        delta_inv_z.push_back(c.num() * ((lcm_g_q * m_r * lcm_inv_s) / c.den()));
      }
      bigint g_inv_all(0);
      for (const PolyZ& px : u_inv_zxt)
        for (const bigint& v : px) g_inv_all = ax::gcd(g_inv_all, ax::abs(v));
      for (const PolyZ& px : v_inv_zxt)
        for (const bigint& v : px) g_inv_all = ax::gcd(g_inv_all, ax::abs(v));
      for (const bigint& v : delta_inv_z)
        g_inv_all = ax::gcd(g_inv_all, ax::abs(v));
      if (!g_inv_all.is_zero() && g_inv_all > bigint(1)) {
        for (PolyZ& px : u_inv_zxt)
          for (bigint& v : px) v = v / g_inv_all;
        for (PolyZ& px : v_inv_zxt)
          for (bigint& v : px) v = v / g_inv_all;
        for (bigint& v : delta_inv_z) v = v / g_inv_all;
      }
      trim_zxt(u_inv_zxt);
      trim_zxt(v_inv_zxt);
      trim_z(delta_inv_z);

      decide_conjuncts.push_back("(" + fmt_poly_z(delta_inv_z) + " ≠ [])");
      decide_conjuncts.push_back(
          "(bivarAddZ (bivarMulZ " + fmt_bivar_z(u_inv_zxt) + " " +
          fmt_bivar_z(g_zxt) + ") (bivarMulZ " + fmt_bivar_z(v_inv_zxt) +
          " (liftPolyTZ " + fmt_poly_z(r_prim_z) + ")) = [" +
          fmt_poly_z(delta_inv_z) + "])");

      // Cancel common Q[x] factor across `(det_poly_x, h_cramer_qxt)` -> `(den_h_x, h_qxt)`:
      PolyQ g_h_x = det_poly_x;
      for (const PolyQ& px : h_cramer_qxt) {
        if (!px.empty()) g_h_x = q_gcd(g_h_x, px);
      }
      PolyQ den_h_x = (g_h_x.size() > 1) ? q_divmod(det_poly_x, g_h_x).first
                                         : det_poly_x;
      const rational inv_ld_h = rational(bigint(1)) / den_h_x.back();
      den_h_x = q_scale(inv_ld_h, den_h_x);
      PolyQXT h_qxt;
      for (const PolyQ& px : h_cramer_qxt) {
        PolyQ q_px = (g_h_x.size() > 1 && !px.empty())
                         ? q_divmod(px, g_h_x).first
                         : px;
        h_qxt.push_back(q_scale(inv_ld_h, q_px));
      }
      trim_qxt(h_qxt);

      // Exact polynomial quotient `quo_qxt = (G * h_qxt - den_h_x * c * dG/dx) / R` in Q[x][t]:
      const PolyQXT scaled_num_biv = bivar_mul(PolyQXT{den_h_x}, num_biv);
      const PolyQXT diff_mod = bivar_add(
          bivar_mul(term.g_bivar_q, h_qxt),
          bivar_scale_q(rational(bigint(-1)), scaled_num_biv));
      auto [quo_qxt, rem_chk] = bivar_divmod_monic_t(diff_mod, r_mon);
      if (!rem_chk.empty()) {
        throw cert_reject("nonzero remainder in modular log-derivative check");
      }

      bigint lcm_c_q(1);
      for (const rational& c : term.c_poly_q) {
        lcm_c_q = lcm_bigint(lcm_c_q, c.den());
      }
      PolyZ c_z;
      for (const rational& c : term.c_poly_q) {
        c_z.push_back(c.num() * (lcm_c_q / c.den()));
      }
      trim_z(c_z);

      bigint lcm_hq(1);
      for (const rational& c : den_h_x) {
        lcm_hq = lcm_bigint(lcm_hq, c.den());
      }
      for (const PolyQ& px : h_qxt) {
        for (const rational& c : px) lcm_hq = lcm_bigint(lcm_hq, c.den());
      }
      for (const PolyQ& px : quo_qxt) {
        for (const rational& c : px) lcm_hq = lcm_bigint(lcm_hq, c.den());
      }

      PolyZXT w_zxt, k_zxt;
      for (const PolyQ& px : h_qxt) {
        PolyZ row;
        for (const rational& c : px) {
          row.push_back(c.num() * ((m_r * lcm_c_q * lcm_hq) / c.den()));
        }
        w_zxt.push_back(std::move(row));
      }
      PolyZ delta_mod_z;
      for (const rational& c : den_h_x) {
        delta_mod_z.push_back(c.num() * ((m_r * lcm_hq) / c.den()));
      }
      for (const PolyQ& px : quo_qxt) {
        PolyZ row;
        for (const rational& c : px) {
          row.push_back(c.num() * ((lcm_g_q * lcm_c_q * lcm_hq) / c.den()));
        }
        k_zxt.push_back(std::move(row));
      }

      bigint g_all(0);
      for (const PolyZ& px : w_zxt)
        for (const bigint& v : px) g_all = ax::gcd(g_all, ax::abs(v));
      for (const PolyZ& px : k_zxt)
        for (const bigint& v : px) g_all = ax::gcd(g_all, ax::abs(v));
      for (const bigint& v : delta_mod_z)
        g_all = ax::gcd(g_all, ax::abs(v));
      if (!g_all.is_zero() && g_all > bigint(1)) {
        for (PolyZ& px : w_zxt)
          for (bigint& v : px) v = v / g_all;
        for (PolyZ& px : k_zxt)
          for (bigint& v : px) v = v / g_all;
        for (bigint& v : delta_mod_z) v = v / g_all;
      }
      trim_zxt(w_zxt);
      trim_zxt(k_zxt);
      trim_z(delta_mod_z);

      decide_conjuncts.push_back("(" + fmt_poly_z(delta_mod_z) + " ≠ [])");
      decide_conjuncts.push_back(
          "(bivarSubZ (bivarMulZ " + fmt_bivar_z(g_zxt) + " " +
          fmt_bivar_z(w_zxt) + ") (bivarScaleXZ " + fmt_poly_z(delta_mod_z) +
          " (bivarMulZ (liftPolyTZ " + fmt_poly_z(c_z) + ") (bivarDerivXZ " +
          fmt_bivar_z(g_zxt) + "))) = bivarMulZ " + fmt_bivar_z(k_zxt) +
          " (liftPolyTZ " + fmt_poly_z(r_prim_z) + "))");

      // (c) Newton-Girard power sums & scaled companion trace in Z[x]:
      std::vector<rational> s_pows = {
          rational(bigint(static_cast<long long>(d_l)))};
      for (int kp = 1; kp < d_l; ++kp) {
        rational acc{};
        for (int jp = 1; jp < kp; ++jp) {
          acc = acc + r_mon[static_cast<std::size_t>(d_l - jp)] *
                          s_pows[static_cast<std::size_t>(kp - jp)];
        }
        acc = acc + rational(bigint(static_cast<long long>(kp))) *
                        r_mon[static_cast<std::size_t>(d_l - kp)];
        s_pows.push_back(-acc);
      }

      PolyZ t_scaled_z;
      const std::size_t k_lim =
          std::min(static_cast<std::size_t>(d_l), w_zxt.size());
      for (std::size_t kp = 0; kp < k_lim; ++kp) {
        const rational tr_q =
            rational(ax::pow(m_r, static_cast<unsigned long long>(kp))) *
            s_pows[kp];
        if (!(tr_q.den() == bigint(1))) {
          throw cert_reject("non-integer scaled companion trace");
        }
        const bigint weight_k =
            ax::pow(m_r, static_cast<unsigned long long>(d_l - 1 - static_cast<int>(kp))) *
            tr_q.num();
        PolyZ term_z;
        for (const bigint& v : w_zxt[kp]) term_z.push_back(weight_k * v);
        t_scaled_z = poly_add_z(t_scaled_z, term_z);
      }
      trim_z(t_scaled_z);

      decide_conjuncts.push_back("(scaledCompanionTracePolyXZ " +
                                 fmt_poly_z(r_prim_z) + " " +
                                 fmt_bivar_z(w_zxt) + " = " +
                                 fmt_poly_z(t_scaled_z) + ")");

      const bigint den_scale =
          ax::pow(m_r, static_cast<unsigned long long>(d_l - 1)) * lcm_c_q;
      PolyZ den_trace_z;
      for (const bigint& v : delta_mod_z) den_trace_z.push_back(den_scale * v);
      trim_z(den_trace_z);

      bigint g_td(0);
      for (const bigint& v : t_scaled_z) g_td = ax::gcd(g_td, ax::abs(v));
      for (const bigint& v : den_trace_z) g_td = ax::gcd(g_td, ax::abs(v));
      PolyZ t_red_z = t_scaled_z;
      PolyZ d_red_z = den_trace_z;
      if (!g_td.is_zero() && g_td > bigint(1)) {
        for (bigint& v : t_red_z) v = v / g_td;
        for (bigint& v : d_red_z) v = v / g_td;
        decide_conjuncts.push_back("(polyScaleZ " + g_td.to_string() + " " +
                                   fmt_poly_z(t_red_z) + " = " +
                                   fmt_poly_z(t_scaled_z) + ")");
        decide_conjuncts.push_back("(polyScaleZ " + g_td.to_string() + " " +
                                   fmt_poly_z(d_red_z) + " = " +
                                   fmt_poly_z(den_trace_z) + ")");
      }

      const std::string d_red_r = fmt_real_poly(d_red_z, var_lean);
      const std::string delta_inv_r = fmt_real_poly(delta_inv_z, var_lean);
      real_den_hyps.push_back("(hden_" + std::to_string(idx_l) + " : " +
                              d_red_r + " ≠ 0)");
      out.domain_conditions.push_back(d_red_r + " ≠ 0");
      if (delta_inv_z.size() > 1) {
        real_den_hyps.push_back("(hdom_" + std::to_string(idx_l) + " : " +
                                delta_inv_r + " ≠ 0)");
        out.domain_conditions.push_back(delta_inv_r + " ≠ 0");
      }
      real_sum_terms.push_back("(" + fmt_real_poly(t_red_z, var_lean) + " / " +
                               d_red_r + ")");

      // Accumulate into `poly_sum_num_z / poly_sum_den_z` in Z[x]:
      poly_sum_num_z = poly_add_z(poly_mul_z(poly_sum_num_z, d_red_z),
                                  poly_mul_z(t_red_z, poly_sum_den_z));
      poly_sum_den_z = poly_mul_z(poly_sum_den_z, d_red_z);
      bigint g_acc(0);
      for (const bigint& v : poly_sum_num_z) g_acc = ax::gcd(g_acc, ax::abs(v));
      for (const bigint& v : poly_sum_den_z) g_acc = ax::gcd(g_acc, ax::abs(v));
      if (!g_acc.is_zero() && g_acc > bigint(1)) {
        for (bigint& v : poly_sum_num_z) v = v / g_acc;
        for (bigint& v : poly_sum_den_z) v = v / g_acc;
      }

      PolyQ t_red_q, d_red_q;
      for (const bigint& v : t_red_z) t_red_q.push_back(rational(v));
      for (const bigint& v : d_red_z) d_red_q.push_back(rational(v));
      total_deriv_rf = total_deriv_rf.add(RatFnX::make(t_red_q, d_red_q));
    }

    if (!(total_deriv_rf == ing_rf)) {
      throw cert_reject("candidate derivative does not match integrand");
    }

    decide_conjuncts.push_back(
        "(polyMulZ " + fmt_poly_z(poly_sum_num_z) + " " + fmt_poly_z(q_in_z) +
        " = polyMulZ " + fmt_poly_z(p_in_z) + " " +
        fmt_poly_z(poly_sum_den_z) + ")");

    std::string lhs_real = "(0 : ℝ)";
    if (!real_sum_terms.empty()) {
      lhs_real.clear();
      for (std::size_t i = 0; i < real_sum_terms.size(); ++i) {
        if (i > 0) lhs_real += " + ";
        lhs_real += real_sum_terms[i];
      }
    }
    const std::string rhs_real = "(" + fmt_real_poly(p_in_z, var_lean) + " / " +
                                 fmt_real_poly(q_in_z, var_lean) + ")";

    std::string hyps_str;
    for (std::size_t i = 0; i < real_den_hyps.size(); ++i) {
      if (i > 0) hyps_str += " ";
      hyps_str += real_den_hyps[i];
    }

    std::string decide_prop;
    for (std::size_t i = 0; i < decide_conjuncts.size(); ++i) {
      if (i > 0) decide_prop += " ∧\n    ";
      decide_prop += decide_conjuncts[i];
    }

    const std::string pw_tactic =
        (lhs_real == rhs_real)
            ? "  rfl"
            : "  (repeat simp (disch := with_reducible_and_instances repeat' "
              "(first | assumption | refine mul_ne_zero ?_ ?_ | refine pow_ne_zero _ ?_ "
              "| refine neg_ne_zero.mpr ?_ | exact one_ne_zero | apply NeZero.ne "
              "| exact And.left ‹_› | exact And.right ‹_›)) only "
              "[← neg_div, div_pow, div_div, div_div_eq_mul_div, div_mul_eq_mul_div, "
              "← mul_div_assoc, div_add_div, div_add', add_div', div_sub_div, div_sub', "
              "sub_div', div_self, div_eq_div_iff, div_eq_iff, eq_div_iff]); ring";

    out.lean_theorem_block =
        "-- Integrand: " + integrand_raw + "\n" +
        "-- Antiderivative: " + antiderivative_raw + "\n" +
        "-- Scope: exact differential-field polynomial & companion-trace certificate + pointwise ℝ rational identity away from emitted pole/branch-zero hypotheses.\n" +
        "theorem " + theorem_name + "_poly_and_trace_cert :\n    " +
        decide_prop + " := by\n  decide\n\n" +
        "theorem " + theorem_name + "_pointwise_real (" + var_lean + " : ℝ) " +
        hyps_str + " :\n    " + lhs_real + " = " + rhs_real + " := by\n" +
        pw_tactic + "\n";

    out.eligible = true;
    out.num_rootsum_terms = static_cast<int>(rs_terms.size());
    out.num_obligations = static_cast<int>(decide_conjuncts.size()) + 1;
    return out;
  } catch (const cert_reject& e) {
    out = rootsum_lean_cert{};
    out.eligible = false;
    out.reject_reason = e.what();
    out.theorem_name = theorem_name;
    out.integrand = integrand_raw;
    out.antiderivative = antiderivative_raw;
    return out;
  } catch (const std::exception& e) {
    out = rootsum_lean_cert{};
    out.eligible = false;
    out.reject_reason = e.what();
    out.theorem_name = theorem_name;
    out.integrand = integrand_raw;
    out.antiderivative = antiderivative_raw;
    return out;
  }
}

}  // namespace ax::sym
