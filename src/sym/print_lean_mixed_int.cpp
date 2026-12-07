#include <ax/sym/print_lean.hpp>

#include <ax/core/bigint.hpp>
#include <ax/core/rational.hpp>
#include <ax/sym/poly.hpp>

#include <algorithm>
#include <cctype>
#include <map>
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

std::pair<PolyZ, bigint> clear_poly_to_scaled_z(const PolyQ& p) {
  bigint lcm_d(1);
  for (const rational& c : p) lcm_d = lcm_bigint(lcm_d, c.den());
  if (lcm_d.is_zero()) lcm_d = bigint(1);
  PolyZ z_cs;
  z_cs.reserve(p.size());
  for (const rational& c : p) {
    z_cs.push_back(c.num() * (lcm_d / c.den()));
  }
  trim_z(z_cs);
  return {z_cs, lcm_d};
}

// ----------------------------------------- rational functions over Q(x)

struct RawRatFnX {
  PolyQ num;
  PolyQ den;  // strictly non-empty; NOT gcd-cancelled so x/x preserves den = x

  static RawRatFnX zero() { return {{}, PolyQ{rational(bigint(1))}}; }
  static RawRatFnX one() {
    return {PolyQ{rational(bigint(1))}, PolyQ{rational(bigint(1))}};
  }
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
      throw cert_reject("unsupported function in rational expression: " +
                        node->text);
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
      throw cert_reject("unsupported nested function in polynomial argument: " +
                        node->text);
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

int max_deg_x(const PolyQXT& g) {
  int mx = -1;
  for (const PolyQ& px : g) {
    mx = std::max(mx, static_cast<int>(px.size()) - 1);
  }
  return mx;
}

bool contains_fn_call(const rptr& node) {
  if (!node) return false;
  if (node->k == rkind::fn) return true;
  for (const rptr& c : node->ch) {
    if (contains_fn_call(c)) return true;
  }
  return false;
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
    factors.emplace_back(
        false, std::make_shared<rnode>(rnode{
                   rkind::neg,
                   {},
                   {std::make_shared<rnode>(rnode{rkind::num, "1", {}})}}));
    collect_mul_div_factors(node->ch[0], invert, factors);
    return;
  }
  factors.emplace_back(invert, node);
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

std::string fmt_real_poly_q(const PolyQ& p, std::string_view var_lean) {
  auto [pz, scale_z] = clear_poly_to_scaled_z(p);
  const std::string num_s = fmt_real_poly(pz, var_lean);
  if (scale_z == bigint(1) || pz.empty()) return num_s;
  return "(" + num_s + " / (" + scale_z.to_string() + " : ℝ))";
}

std::pair<PolyZ, PolyZ> clear_pair_to_z(const PolyQ& a, const PolyQ& b) {
  bigint lcm_d(1);
  for (const rational& c : a) lcm_d = lcm_bigint(lcm_d, c.den());
  for (const rational& c : b) lcm_d = lcm_bigint(lcm_d, c.den());
  if (lcm_d.is_zero()) lcm_d = bigint(1);
  PolyZ az, bz;
  az.reserve(a.size());
  bz.reserve(b.size());
  for (const rational& c : a) az.push_back(c.num() * (lcm_d / c.den()));
  for (const rational& c : b) bz.push_back(c.num() * (lcm_d / c.den()));
  trim_z(az);
  trim_z(bz);
  return {az, bz};
}

std::tuple<PolyZ, PolyZ, PolyZ> clear_triple_to_z(const PolyQ& a,
                                                  const PolyQ& b,
                                                  const PolyQ& d) {
  bigint lcm_d(1);
  for (const rational& c : a) lcm_d = lcm_bigint(lcm_d, c.den());
  for (const rational& c : b) lcm_d = lcm_bigint(lcm_d, c.den());
  for (const rational& c : d) lcm_d = lcm_bigint(lcm_d, c.den());
  if (lcm_d.is_zero()) lcm_d = bigint(1);
  PolyZ az, bz, dz;
  for (const rational& c : a) az.push_back(c.num() * (lcm_d / c.den()));
  for (const rational& c : b) bz.push_back(c.num() * (lcm_d / c.den()));
  for (const rational& c : d) dz.push_back(c.num() * (lcm_d / c.den()));
  trim_z(az);
  trim_z(bz);
  trim_z(dz);
  return {az, bz, dz};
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

PolyZ poly_scale_z(const bigint& s, const PolyZ& a) {
  if (s.is_zero() || a.empty()) return {};
  PolyZ out;
  out.reserve(a.size());
  for (const bigint& v : a) out.push_back(s * v);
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

// ----------------------------------------- raw Real printer & raw denominators

struct TrigNegRewrite {
  std::string fn_name;   // "sin" or "cos"
  std::string raw_arg;   // printed raw argument
  std::string pos_arg;   // printed canonical positive-leading-coeff argument
};

std::string print_raw_real_integrand(
    const rptr& n, std::string_view var_x, std::string_view var_lean,
    std::vector<std::string>& raw_dens,
    std::vector<TrigNegRewrite>& trig_neg_rewrites) {
  auto add_raw_den = [&](const rptr& dnode) {
    // Must be a non-zero rational/polynomial denominator in x:
    if (contains_fn_call(dnode)) {
      throw cert_reject("transcendental denominator not supported");
    }
    const RawRatFnX drf = eval_raw_ratfn_x(dnode, var_x);
    if (drf.num.empty()) throw cert_reject("zero denominator");
    // Constant nonzero numeric denominators need no hypothesis (NeZero/norm):
    if (dnode->k == rkind::num) return;
    if (dnode->k == rkind::neg && dnode->ch[0]->k == rkind::num) return;
    const std::string d_str = print_raw_real_integrand(
        dnode, var_x, var_lean, raw_dens, trig_neg_rewrites);
    if (std::find(raw_dens.begin(), raw_dens.end(), d_str) == raw_dens.end()) {
      raw_dens.push_back(d_str);
    }
  };

  switch (n->k) {
    case rkind::num:
      return "(" + n->text + " : ℝ)";
    case rkind::sym:
      if (is_reserved_nonfinite_sym(n->text)) {
        throw cert_reject("non-finite or complex symbol: " + n->text);
      }
      if (n->text != var_x) {
        throw cert_reject("unexpected free symbol: " + n->text);
      }
      return std::string(var_lean);
    case rkind::neg:
      return "(-" +
             print_raw_real_integrand(n->ch[0], var_x, var_lean, raw_dens,
                                      trig_neg_rewrites) +
             ")";
    case rkind::add:
      return "(" +
             print_raw_real_integrand(n->ch[0], var_x, var_lean, raw_dens,
                                      trig_neg_rewrites) +
             " + " +
             print_raw_real_integrand(n->ch[1], var_x, var_lean, raw_dens,
                                      trig_neg_rewrites) +
             ")";
    case rkind::sub:
      return "(" +
             print_raw_real_integrand(n->ch[0], var_x, var_lean, raw_dens,
                                      trig_neg_rewrites) +
             " - " +
             print_raw_real_integrand(n->ch[1], var_x, var_lean, raw_dens,
                                      trig_neg_rewrites) +
             ")";
    case rkind::mul:
      return "(" +
             print_raw_real_integrand(n->ch[0], var_x, var_lean, raw_dens,
                                      trig_neg_rewrites) +
             " * " +
             print_raw_real_integrand(n->ch[1], var_x, var_lean, raw_dens,
                                      trig_neg_rewrites) +
             ")";
    case rkind::div: {
      const std::string lhs = print_raw_real_integrand(
          n->ch[0], var_x, var_lean, raw_dens, trig_neg_rewrites);
      const std::string rhs = print_raw_real_integrand(
          n->ch[1], var_x, var_lean, raw_dens, trig_neg_rewrites);
      add_raw_den(n->ch[1]);
      return "(" + lhs + " / " + rhs + ")";
    }
    case rkind::pow: {
      const long long ex = eval_bounded_int_exp(n->ch[1], 128);
      const std::string b = print_raw_real_integrand(
          n->ch[0], var_x, var_lean, raw_dens, trig_neg_rewrites);
      if (ex == 0) {
        if (!contains_fn_call(n->ch[0])) {
          const RawRatFnX brf = eval_raw_ratfn_x(n->ch[0], var_x);
          if (brf.num.empty()) {
            // 0**0 = 1 in Lean/SymPy; fine, no division
          }
        }
        return "(1 : ℝ)";
      }
      if (ex > 0) {
        return "(" + b + " ^ " + std::to_string(ex) + ")";
      }
      add_raw_den(n->ch[0]);
      const long long aex = -ex;
      if (aex == 1) return "((1 : ℝ) / " + b + ")";
      return "((1 : ℝ) / (" + b + " ^ " + std::to_string(aex) + "))";
    }
    case rkind::fn: {
      if ((n->text == "exp" || n->text == "sin" || n->text == "cos") &&
          n->ch.size() == 1) {
        const PolyQ arg_q = eval_univar_poly_q(n->ch[0], var_x);
        const std::string raw_arg = print_raw_real_integrand(
            n->ch[0], var_x, var_lean, raw_dens, trig_neg_rewrites);
        if ((n->text == "sin" || n->text == "cos") && !arg_q.empty() &&
            arg_q.back() < rational{}) {
          const PolyQ pos_q = q_scale(rational(bigint(-1)), arg_q);
          const std::string pos_arg = fmt_real_poly_q(pos_q, var_lean);
          bool exists = false;
          for (const auto& rw : trig_neg_rewrites) {
            if (rw.fn_name == n->text && rw.raw_arg == raw_arg) {
              exists = true;
              break;
            }
          }
          if (!exists) {
            trig_neg_rewrites.push_back({n->text, raw_arg, pos_arg});
          }
        }
        return "(Real." + n->text + " " + raw_arg + ")";
      }
      throw cert_reject("unsupported function in integrand: " + n->text);
    }
  }
  throw cert_reject("invalid integrand node");
}

// ----------------------------------------- Risch exponential-oscillatory module

struct PolyQLess {
  bool operator()(const PolyQ& a, const PolyQ& b) const {
    if (a.size() != b.size()) return a.size() < b.size();
    for (std::size_t i = a.size(); i-- > 0;) {
      if (!(a[i] == b[i])) return a[i] < b[i];
    }
    return false;
  }
};

struct OscCarrierKey {
  PolyQ u_exp;   // U(x) in Q[x]
  PolyQ w_trig;  // W(x) in Q[x], canonicalized so w_trig.empty() or w_trig.back() > 0
};

struct OscCarrierLess {
  bool operator()(const OscCarrierKey& a, const OscCarrierKey& b) const {
    PolyQLess pl;
    if (pl(a.u_exp, b.u_exp)) return true;
    if (pl(b.u_exp, a.u_exp)) return false;
    return pl(a.w_trig, b.w_trig);
  }
};

struct RawOscPair {
  RawRatFnX cos_rf = RawRatFnX::zero();
  RawRatFnX sin_rf = RawRatFnX::zero();
};

struct RootSumTermSpec {
  PolyQ r_monic_q;
  PolyQ c_poly_q;
  PolyQXT g_bivar_q;
  bool is_plain_log = false;
};

struct DecomposedExpr {
  RawRatFnX rat_raw = RawRatFnX::zero();
  std::vector<RootSumTermSpec> rs_terms;
  std::map<OscCarrierKey, RawOscPair, OscCarrierLess> osc_terms;
};

// Distribute products over sums ONLY when at least one factor contains `exp`,
// `sin`, or `cos` (e.g., `(A*cos(w*x) + B*sin(w*x)) * exp(g*x)`), keeping pure
// rational subexpressions un-expanded so `x/x` and `(x+1)**12` stay intact.
bool contains_exp_or_trig(const rptr& node) {
  if (!node) return false;
  if (node->k == rkind::fn &&
      (node->text == "exp" || node->text == "sin" || node->text == "cos")) {
    return true;
  }
  for (const rptr& c : node->ch) {
    if (contains_exp_or_trig(c)) return true;
  }
  return false;
}

std::vector<std::pair<rational, rptr>> expand_transcendental_summands(
    const rptr& node, const rational& scale) {
  if (node->k == rkind::add) {
    auto a = expand_transcendental_summands(node->ch[0], scale);
    auto b = expand_transcendental_summands(node->ch[1], scale);
    a.insert(a.end(), b.begin(), b.end());
    return a;
  }
  if (node->k == rkind::sub) {
    auto a = expand_transcendental_summands(node->ch[0], scale);
    auto b = expand_transcendental_summands(node->ch[1], -scale);
    a.insert(a.end(), b.begin(), b.end());
    return a;
  }
  if (node->k == rkind::neg) {
    return expand_transcendental_summands(node->ch[0], -scale);
  }
  if (node->k == rkind::mul && contains_exp_or_trig(node)) {
    auto lhs = expand_transcendental_summands(node->ch[0], rational(bigint(1)));
    auto rhs = expand_transcendental_summands(node->ch[1], rational(bigint(1)));
    if (lhs.size() > 1 || rhs.size() > 1) {
      if (lhs.size() * rhs.size() > 256) {
        throw cert_reject("transcendental product expansion too large");
      }
      std::vector<std::pair<rational, rptr>> out;
      out.reserve(lhs.size() * rhs.size());
      for (const auto& [sl, nl] : lhs) {
        for (const auto& [sr, nr] : rhs) {
          out.emplace_back(
              scale * sl * sr,
              std::make_shared<rnode>(rnode{rkind::mul, {}, {nl, nr}}));
        }
      }
      return out;
    }
  }
  if (node->k == rkind::div && contains_exp_or_trig(node->ch[0]) &&
      !contains_fn_call(node->ch[1])) {
    auto lhs = expand_transcendental_summands(node->ch[0], rational(bigint(1)));
    if (lhs.size() > 1) {
      std::vector<std::pair<rational, rptr>> out;
      out.reserve(lhs.size());
      for (const auto& [sl, nl] : lhs) {
        out.emplace_back(scale * sl, std::make_shared<rnode>(rnode{
                                         rkind::div, {}, {nl, node->ch[1]}}));
      }
      return out;
    }
  }
  return {{scale, node}};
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
      rs_terms.push_back({r_monic_q, std::move(c_poly), std::move(g_biv), false});
    }
  }
}

DecomposedExpr decompose_mixed_ast(const rptr& root, std::string_view var_x,
                                   bool allow_log_and_rootsum) {
  DecomposedExpr out;
  const auto terms =
      expand_transcendental_summands(root, rational(bigint(1)));

  for (const auto& [sgn, tnode] : terms) {
    if (!contains_fn_call(tnode)) {
      const RawRatFnX piece = eval_raw_ratfn_x(tnode, var_x);
      out.rat_raw = out.rat_raw.add(RawRatFnX::from_q(sgn).mul(piece));
      continue;
    }

    std::vector<std::pair<bool, rptr>> factors;
    collect_mul_div_factors(tnode, false, factors);

    rptr log_or_rs = nullptr;
    bool has_exp = false;
    PolyQ u_exp{};
    int trig_kind = 0;  // 0 = none, 1 = cos, 2 = sin
    PolyQ w_trig{};
    rational trig_sign(bigint(1));
    RawRatFnX rat_coeff = RawRatFnX::from_q(sgn);

    for (const auto& [inv, f] : factors) {
      if (f->k == rkind::fn) {
        if (inv) {
          throw cert_reject("transcendental denominator not supported: " +
                            f->text);
        }
        if (f->text == "exp") {
          if (f->ch.size() != 1) throw cert_reject("exp expects 1 argument");
          const PolyQ arg_q = eval_univar_poly_q(f->ch[0], var_x);
          if (!arg_q.empty()) {
            has_exp = true;
            u_exp = q_add(u_exp, arg_q);
          }
          continue;
        }
        if (f->text == "cos" || f->text == "sin") {
          if (f->ch.size() != 1) {
            throw cert_reject(f->text + " expects 1 argument");
          }
          if (trig_kind != 0) {
            throw cert_reject(
                "products of multiple trigonometric factors must be "
                "linearized first");
          }
          PolyQ arg_q = eval_univar_poly_q(f->ch[0], var_x);
          if (arg_q.empty()) {
            // cos(0) = 1, sin(0) = 0:
            if (f->text == "sin") {
              rat_coeff = RawRatFnX::zero();
            }
            continue;
          }
          if (static_cast<int>(arg_q.size()) - 1 == 0) {
            throw cert_reject("nonzero constant trigonometric argument");
          }
          if (arg_q.back() < rational{}) {
            arg_q = q_scale(rational(bigint(-1)), arg_q);
            if (f->text == "sin") trig_sign = -trig_sign;
          }
          trig_kind = (f->text == "cos") ? 1 : 2;
          w_trig = std::move(arg_q);
          continue;
        }
        if (allow_log_and_rootsum &&
            (f->text == "log" || f->text == "RootSum") && !log_or_rs) {
          log_or_rs = f;
          continue;
        }
        throw cert_reject("unsupported function: " + f->text);
      }

      if (f->k == rkind::pow && f->ch[0]->k == rkind::fn &&
          f->ch[0]->text == "exp" && f->ch[0]->ch.size() == 1) {
        const long long ex = eval_bounded_int_exp(f->ch[1], 64);
        const long long signed_ex = inv ? -ex : ex;
        const PolyQ arg_q = eval_univar_poly_q(f->ch[0]->ch[0], var_x);
        const PolyQ scaled =
            q_scale(rational(bigint(signed_ex)), arg_q);
        if (!scaled.empty()) {
          has_exp = true;
          u_exp = q_add(u_exp, scaled);
        }
        continue;
      }

      if (contains_fn_call(f)) {
        throw cert_reject("unsupported nested function expression");
      }
      const RawRatFnX rf = eval_raw_ratfn_x(f, var_x);
      rat_coeff = inv ? rat_coeff.div(rf) : rat_coeff.mul(rf);
    }

    if (log_or_rs) {
      if (has_exp || !u_exp.empty() || trig_kind != 0) {
        throw cert_reject("product of log/RootSum with exp/trig not supported");
      }
      // Coefficient on log / RootSum must be a rational constant:
      const RatFnX c_rf = RatFnX::make(rat_coeff.num, rat_coeff.den);
      if (c_rf.den.size() > 1 || c_rf.num.size() > 1) {
        throw cert_reject(
            "non-constant rational multiplier on log/RootSum in antiderivative");
      }
      // Also guard un-cancelled x in rat_coeff denominator (e.g. (x/x)*log(x)):
      if (rat_coeff.den.size() > 1) {
        throw cert_reject(
            "variable denominator on log/RootSum coefficient not supported");
      }
      const rational coeff = c_rf.num.empty() ? rational{} : c_rf.num[0];
      if (log_or_rs->text == "log") {
        if (log_or_rs->ch.size() != 1) {
          throw cert_reject("log expects 1 argument");
        }
        const PolyQ g_x = eval_univar_poly_q(log_or_rs->ch[0], var_x);
        if (static_cast<int>(g_x.size()) - 1 < 1) {
          throw cert_reject("constant log argument");
        }
        if (!coeff.is_zero()) {
          out.rs_terms.push_back({PolyQ{-coeff, rational(bigint(1))},
                                  PolyQ{rational{}, rational(bigint(1))},
                                  PolyQXT{g_x}, true});
        }
      } else {
        if (log_or_rs->ch.size() != 3) {
          throw cert_reject("RootSum expects 3 arguments");
        }
        if (log_or_rs->ch[1]->k != rkind::sym) {
          throw cert_reject("RootSum second argument must be a bound symbol");
        }
        const std::string& var_t = log_or_rs->ch[1]->text;
        if (var_t == var_x || is_reserved_nonfinite_sym(var_t)) {
          throw cert_reject("invalid RootSum bound variable: " + var_t);
        }
        PolyQ r_q = eval_univar_poly_q(log_or_rs->ch[0], var_t);
        if (static_cast<int>(r_q.size()) - 1 < 1) {
          throw cert_reject("RootSum defining polynomial must have degree >= 1");
        }
        const rational inv_lr = rational(bigint(1)) / r_q.back();
        PolyQ r_monic = q_scale(inv_lr, r_q);
        parse_rootsum_body(log_or_rs->ch[2], r_monic, coeff, var_x, var_t,
                           out.rs_terms);
      }
      continue;
    }

    if (u_exp.empty() && trig_kind == 0) {
      // e.g. exp(0) == 1 or cos(0) == 1 reduced back to rational:
      out.rat_raw = out.rat_raw.add(rat_coeff);
      continue;
    }
    if (!u_exp.empty() && static_cast<int>(u_exp.size()) - 1 == 0 &&
        trig_kind == 0) {
      // Pure constant `exp(c)` with no x-dependence in `u_exp` is still valid
      // as carrier `(u_exp = [c], w_trig = [])` (e.g. `x * exp(1)` -> `exp(1)`).
    }

    rat_coeff = rat_coeff.mul(RawRatFnX::from_q(trig_sign));
    OscCarrierKey key{u_exp, (trig_kind == 0) ? PolyQ{} : w_trig};
    RawOscPair& slot = out.osc_terms[key];
    if (trig_kind <= 1) {
      slot.cos_rf = slot.cos_rf.add(rat_coeff);
    } else {
      slot.sin_rf = slot.sin_rf.add(rat_coeff);
    }
  }
  return out;
}

}  // namespace

std::string lean_mixed_integral_prelude() {
  return
      "import Mathlib.Tactic.Ring\n"
      "import Mathlib.Tactic.FieldSimp\n"
      "import Mathlib.Tactic.Linarith\n"
      "import Mathlib.Tactic.NormNum\n"
      "import Mathlib.Data.Real.Basic\n"
      "import Mathlib.Analysis.Complex.Trigonometric\n\n"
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
      "    polyScaleZ weight (getPolyZ wZXT k)))\n\n"
      "-- Exact Risch exponential-oscillatory differential module over Z[x]:\n"
      "-- For F_k(x) = exp(uZ(x)/sU) * [(pZ(x)/dZ(x))*cos(wZ(x)/sW) + (qZ(x)/dZ(x))*sin(wZ(x)/sW)],\n"
      "-- dF_k/dx = exp(uZ(x)/sU) * [(oscDerivCosNumZ / oscDerivDenZ)*cos + (oscDerivSinNumZ / oscDerivDenZ)*sin].\n"
      "def oscDerivDenZ (sU sW : Int) (dZ : PolyZ) : PolyZ :=\n"
      "  polyScaleZ (sU * sW) (polyMulZ dZ dZ)\n\n"
      "def oscDerivCosNumZ (sU sW : Int) (uZ wZ pZ qZ dZ : PolyZ) : PolyZ :=\n"
      "  let quotPart := polyScaleZ (sU * sW) (polySubZ (polyMulZ (polyDerivZ pZ) dZ) (polyMulZ pZ (polyDerivZ dZ)))\n"
      "  let chainPart := polyMulZ dZ (polyAddZ (polyScaleZ sW (polyMulZ (polyDerivZ uZ) pZ)) (polyScaleZ sU (polyMulZ (polyDerivZ wZ) qZ)))\n"
      "  polyAddZ quotPart chainPart\n\n"
      "def oscDerivSinNumZ (sU sW : Int) (uZ wZ pZ qZ dZ : PolyZ) : PolyZ :=\n"
      "  let quotPart := polyScaleZ (sU * sW) (polySubZ (polyMulZ (polyDerivZ qZ) dZ) (polyMulZ qZ (polyDerivZ dZ)))\n"
      "  let chainPart := polyMulZ dZ (polySubZ (polyScaleZ sW (polyMulZ (polyDerivZ uZ) qZ)) (polyScaleZ sU (polyMulZ (polyDerivZ wZ) pZ)))\n"
      "  polyAddZ quotPart chainPart\n\n";
}

mixed_integral_lean_cert to_lean_mixed_integral(
    const std::string& integrand_raw, const std::string& antiderivative_raw,
    const std::string& theorem_name, const expr& x) {
  mixed_integral_lean_cert out;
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

    // 1. Walk raw integrand AST first to print exact raw RHS over Real and
    // capture all raw syntactic denominators (preserving removable poles x/x):
    std::vector<std::string> raw_ing_dens;
    std::vector<TrigNegRewrite> trig_neg_rewrites;
    const std::string rhs_real = print_raw_real_integrand(
        ing_ast, var_x, var_lean, raw_ing_dens, trig_neg_rewrites);

    // 2. Decompose integrand (no log/RootSum allowed in integrand here; pure
    // rational + exponential + trigonometric Risch differential module) and
    // antiderivative (rational + log + RootSum + exponential + trigonometric):
    const DecomposedExpr ing_dec = decompose_mixed_ast(ing_ast, var_x, false);
    const DecomposedExpr anti_dec = decompose_mixed_ast(anti_ast, var_x, true);

    const RatFnX ing_rat_rf =
        RatFnX::make(ing_dec.rat_raw.num, ing_dec.rat_raw.den);
    const RatFnX anti_rat_rf =
        RatFnX::make(anti_dec.rat_raw.num, anti_dec.rat_raw.den);

    auto [p_in_z, q_in_z] =
        clear_pair_to_z(ing_dec.rat_raw.num, ing_dec.rat_raw.den);
    if (q_in_z.empty()) throw cert_reject("zero denominator");

    auto [u0_z, v0_z] =
        clear_pair_to_z(anti_dec.rat_raw.num, anti_dec.rat_raw.den);
    if (v0_z.empty()) throw cert_reject("zero denominator");

    std::vector<std::string> decide_conjuncts = {
        "(" + fmt_poly_z(q_in_z) + " ≠ [])",
        "(" + fmt_poly_z(v0_z) + " ≠ [])",
    };

    std::vector<std::string> real_den_hyps;
    std::set<std::string> seen_den_exprs;
    auto push_den_hyp = [&](const std::string& prefix, std::size_t idx,
                            const std::string& expr_r) {
      if (seen_den_exprs.insert(expr_r).second) {
        real_den_hyps.push_back("(" + prefix + "_" + std::to_string(idx) +
                                " : " + expr_r + " ≠ 0)");
        out.domain_conditions.push_back(expr_r + " ≠ 0");
      }
    };

    for (std::size_t i = 0; i < raw_ing_dens.size(); ++i) {
      push_den_hyp("hraw", i, raw_ing_dens[i]);
    }
    if (q_in_z.size() > 1) {
      push_den_hyp("hq_in", 0, fmt_real_poly(q_in_z, var_lean));
    }

    // 3. Rational + log + RootSum sector verification:
    RatFnX total_rat_deriv_rf = anti_rat_rf.deriv_x();
    std::vector<std::string> real_sum_terms;

    const PolyZ du0_z = poly_deriv_z(u0_z);
    const PolyZ dv0_z = poly_deriv_z(v0_z);
    PolyZ poly_sum_num_z =
        poly_sub_z(poly_mul_z(du0_z, v0_z), poly_mul_z(u0_z, dv0_z));
    PolyZ poly_sum_den_z = poly_mul_z(v0_z, v0_z);

    if (!u0_z.empty() && !poly_sum_num_z.empty()) {
      const std::string v0_r = fmt_real_poly(v0_z, var_lean);
      if (v0_z.size() > 1) push_den_hyp("hv", 0, v0_r);
      real_sum_terms.push_back("((" + fmt_real_poly(du0_z, var_lean) + " * " +
                               v0_r + " - " + fmt_real_poly(u0_z, var_lean) +
                               " * " + fmt_real_poly(dv0_z, var_lean) +
                               ") / (" + v0_r + " ^ 2))");
    } else if (!u0_z.empty() && v0_z.size() > 1) {
      push_den_hyp("hv", 0, fmt_real_poly(v0_z, var_lean));
    }

    int count_rootsum = 0;
    int count_log = 0;
    for (std::size_t idx_l = 0; idx_l < anti_dec.rs_terms.size(); ++idx_l) {
      const RootSumTermSpec& term = anti_dec.rs_terms[idx_l];
      if (term.is_plain_log) {
        ++count_log;
      } else {
        ++count_rootsum;
      }
      const PolyQ& r_mon = term.r_monic_q;
      const int d_l = static_cast<int>(r_mon.size()) - 1;
      if (!term.is_plain_log) out.extension_degrees.push_back(d_l);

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

      const int deg_gx = std::max(1, max_deg_x(term.g_bivar_q));
      const std::size_t n_pts = static_cast<std::size_t>(d_l * deg_gx + 1);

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

      PolyQ g_u_x = det_poly_x;
      for (const PolyQ& px : u_cramer_qxt) {
        if (!px.empty()) g_u_x = q_gcd(g_u_x, px);
      }
      PolyQ den_inv_x =
          (g_u_x.size() > 1) ? q_divmod(det_poly_x, g_u_x).first : det_poly_x;
      const rational inv_ld_u = rational(bigint(1)) / den_inv_x.back();
      den_inv_x = q_scale(inv_ld_u, den_inv_x);
      PolyQXT u_inv_qxt;
      for (const PolyQ& px : u_cramer_qxt) {
        PolyQ q_px =
            (g_u_x.size() > 1 && !px.empty()) ? q_divmod(px, g_u_x).first : px;
        u_inv_qxt.push_back(q_scale(inv_ld_u, q_px));
      }
      trim_qxt(u_inv_qxt);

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
        delta_inv_z.push_back(
            c.num() * ((lcm_g_q * m_r * lcm_inv_s) / c.den()));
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

      PolyQ g_h_x = det_poly_x;
      for (const PolyQ& px : h_cramer_qxt) {
        if (!px.empty()) g_h_x = q_gcd(g_h_x, px);
      }
      PolyQ den_h_x =
          (g_h_x.size() > 1) ? q_divmod(det_poly_x, g_h_x).first : det_poly_x;
      const rational inv_ld_h = rational(bigint(1)) / den_h_x.back();
      den_h_x = q_scale(inv_ld_h, den_h_x);
      PolyQXT h_qxt;
      for (const PolyQ& px : h_cramer_qxt) {
        PolyQ q_px =
            (g_h_x.size() > 1 && !px.empty()) ? q_divmod(px, g_h_x).first : px;
        h_qxt.push_back(q_scale(inv_ld_h, q_px));
      }
      trim_qxt(h_qxt);

      const PolyQXT scaled_num_biv = bivar_mul(PolyQXT{den_h_x}, num_biv);
      const PolyQXT diff_mod =
          bivar_add(bivar_mul(term.g_bivar_q, h_qxt),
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
            ax::pow(m_r, static_cast<unsigned long long>(
                             d_l - 1 - static_cast<int>(kp))) *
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
      if (d_red_z.size() > 1) push_den_hyp("hden", idx_l, d_red_r);
      if (delta_inv_z.size() > 1) push_den_hyp("hdom", idx_l, delta_inv_r);
      real_sum_terms.push_back("(" + fmt_real_poly(t_red_z, var_lean) + " / " +
                               d_red_r + ")");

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
      total_rat_deriv_rf =
          total_rat_deriv_rf.add(RatFnX::make(t_red_q, d_red_q));
    }

    if (!(total_rat_deriv_rf == ing_rat_rf)) {
      throw cert_reject(
          "rational/log/RootSum sector derivative does not match integrand");
    }

    decide_conjuncts.push_back(
        "(polyMulZ " + fmt_poly_z(poly_sum_num_z) + " " + fmt_poly_z(q_in_z) +
        " = polyMulZ " + fmt_poly_z(p_in_z) + " " +
        fmt_poly_z(poly_sum_den_z) + ")");

    // 4. Transcendental Risch exponential-oscillatory sector verification:
    std::set<OscCarrierKey, OscCarrierLess> all_keys;
    for (const auto& [k, _] : anti_dec.osc_terms) all_keys.insert(k);
    for (const auto& [k, _] : ing_dec.osc_terms) all_keys.insert(k);

    int active_carriers = 0;
    std::size_t carrier_idx = 0;
    for (const OscCarrierKey& key : all_keys) {
      ++carrier_idx;
      const auto it_anti = anti_dec.osc_terms.find(key);
      const auto it_ing = ing_dec.osc_terms.find(key);

      const RawOscPair anti_pair = (it_anti != anti_dec.osc_terms.end())
                                       ? it_anti->second
                                       : RawOscPair{};
      const RawOscPair ing_pair =
          (it_ing != ing_dec.osc_terms.end()) ? it_ing->second : RawOscPair{};

      const RatFnX a_rf =
          RatFnX::make(anti_pair.cos_rf.num, anti_pair.cos_rf.den);
      const RatFnX b_rf =
          RatFnX::make(anti_pair.sin_rf.num, anti_pair.sin_rf.den);
      const RatFnX c_cos_ing =
          RatFnX::make(ing_pair.cos_rf.num, ing_pair.cos_rf.den);
      const RatFnX c_sin_ing =
          RatFnX::make(ing_pair.sin_rf.num, ing_pair.sin_rf.den);

      if (a_rf.is_zero() && b_rf.is_zero() && c_cos_ing.is_zero() &&
          c_sin_ing.is_zero()) {
        continue;
      }
      ++active_carriers;

      // Exact derivative in Q(x):
      const RatFnX du_rf = RatFnX{q_deriv(key.u_exp), PolyQ{rational(bigint(1))}};
      const RatFnX dw_rf =
          RatFnX{q_deriv(key.w_trig), PolyQ{rational(bigint(1))}};
      const RatFnX d_cos_rf =
          a_rf.deriv_x().add(du_rf.mul(a_rf)).add(dw_rf.mul(b_rf));
      const RatFnX d_sin_rf =
          b_rf.deriv_x().add(du_rf.mul(b_rf)).sub(dw_rf.mul(a_rf));

      if (!(d_cos_rf == c_cos_ing) || !(d_sin_rf == c_sin_ing)) {
        throw cert_reject(
            "transcendental carrier derivative does not match integrand");
      }

      // Common denominator D_k(x) for (A_k, B_k) preserving raw anti denominators:
      const PolyQ raw_d_ab =
          q_mul(anti_pair.cos_rf.den, anti_pair.sin_rf.den);
      const PolyQ raw_p_a =
          q_mul(anti_pair.cos_rf.num, anti_pair.sin_rf.den);
      const PolyQ raw_q_b =
          q_mul(anti_pair.sin_rf.num, anti_pair.cos_rf.den);
      auto [p_z, q_z, d_z] = clear_triple_to_z(raw_p_a, raw_q_b, raw_d_ab);
      if (d_z.empty()) throw cert_reject("zero denominator");

      // Reduce common Z[x] factor only when degree of d_z is preserved, OR keep
      // integer content reduced:
      bigint g_pqd(0);
      for (const bigint& v : p_z) g_pqd = ax::gcd(g_pqd, ax::abs(v));
      for (const bigint& v : q_z) g_pqd = ax::gcd(g_pqd, ax::abs(v));
      for (const bigint& v : d_z) g_pqd = ax::gcd(g_pqd, ax::abs(v));
      if (!g_pqd.is_zero() && g_pqd > bigint(1)) {
        for (bigint& v : p_z) v = v / g_pqd;
        for (bigint& v : q_z) v = v / g_pqd;
        for (bigint& v : d_z) v = v / g_pqd;
      }

      auto [u_z, s_u] = clear_poly_to_scaled_z(key.u_exp);
      auto [w_z, s_w] = clear_poly_to_scaled_z(key.w_trig);
      auto [i_cos_z, j_cos_z] =
          clear_pair_to_z(ing_pair.cos_rf.num, ing_pair.cos_rf.den);
      auto [i_sin_z, j_sin_z] =
          clear_pair_to_z(ing_pair.sin_rf.num, ing_pair.sin_rf.den);

      decide_conjuncts.push_back("(" + fmt_poly_z(d_z) + " ≠ [])");
      decide_conjuncts.push_back("(" + fmt_poly_z(j_cos_z) + " ≠ [])");
      decide_conjuncts.push_back("(" + fmt_poly_z(j_sin_z) + " ≠ [])");

      const std::string su_s = "(" + s_u.to_string() + " : Int)";
      const std::string sw_s = "(" + s_w.to_string() + " : Int)";
      const std::string den_call =
          "(oscDerivDenZ " + su_s + " " + sw_s + " " + fmt_poly_z(d_z) + ")";
      const std::string cos_call =
          "(oscDerivCosNumZ " + su_s + " " + sw_s + " " + fmt_poly_z(u_z) +
          " " + fmt_poly_z(w_z) + " " + fmt_poly_z(p_z) + " " +
          fmt_poly_z(q_z) + " " + fmt_poly_z(d_z) + ")";
      const std::string sin_call =
          "(oscDerivSinNumZ " + su_s + " " + sw_s + " " + fmt_poly_z(u_z) +
          " " + fmt_poly_z(w_z) + " " + fmt_poly_z(p_z) + " " +
          fmt_poly_z(q_z) + " " + fmt_poly_z(d_z) + ")";

      decide_conjuncts.push_back("(polyMulZ " + cos_call + " " +
                                 fmt_poly_z(j_cos_z) + " = polyMulZ " +
                                 fmt_poly_z(i_cos_z) + " " + den_call + ")");
      decide_conjuncts.push_back("(polyMulZ " + sin_call + " " +
                                 fmt_poly_z(j_sin_z) + " = polyMulZ " +
                                 fmt_poly_z(i_sin_z) + " " + den_call + ")");

      // Compute exact oscDeriv numerators/denominator in C++ to emit the
      // explicit Real product/chain/quotient derivative term on LHS:
      const bigint su_sw = s_u * s_w;
      const PolyZ cos_quot = poly_scale_z(
          su_sw, poly_sub_z(poly_mul_z(poly_deriv_z(p_z), d_z),
                            poly_mul_z(p_z, poly_deriv_z(d_z))));
      const PolyZ cos_chain = poly_mul_z(
          d_z, poly_add_z(poly_scale_z(s_w, poly_mul_z(poly_deriv_z(u_z), p_z)),
                          poly_scale_z(s_u, poly_mul_z(poly_deriv_z(w_z), q_z))));
      const PolyZ osc_cos_num_z = poly_add_z(cos_quot, cos_chain);

      const PolyZ sin_quot = poly_scale_z(
          su_sw, poly_sub_z(poly_mul_z(poly_deriv_z(q_z), d_z),
                            poly_mul_z(q_z, poly_deriv_z(d_z))));
      const PolyZ sin_chain = poly_mul_z(
          d_z, poly_sub_z(poly_scale_z(s_w, poly_mul_z(poly_deriv_z(u_z), q_z)),
                          poly_scale_z(s_u, poly_mul_z(poly_deriv_z(w_z), p_z))));
      const PolyZ osc_sin_num_z = poly_add_z(sin_quot, sin_chain);

      const std::string dz_r = fmt_real_poly(d_z, var_lean);
      if (d_z.size() > 1) {
        push_den_hyp("hd_osc", carrier_idx, dz_r);
      }

      const std::string den_r =
          (d_z.size() == 1 && d_z[0] == bigint(1) && su_sw == bigint(1))
              ? "((1 : ℝ))"
              : "((" + su_sw.to_string() + " : ℝ) * (" + dz_r + " ^ 2))";
      std::vector<std::string> trig_pieces;
      if (!osc_cos_num_z.empty()) {
        const std::string c_rat_r =
            "(" + fmt_real_poly(osc_cos_num_z, var_lean) + " / " + den_r + ")";
        if (key.w_trig.empty()) {
          trig_pieces.push_back(c_rat_r);
        } else {
          trig_pieces.push_back(
              "(" + c_rat_r + " * (Real.cos " +
              fmt_real_poly_q(key.w_trig, var_lean) + "))");
        }
      }
      if (!osc_sin_num_z.empty() && !key.w_trig.empty()) {
        const std::string s_rat_r =
            "(" + fmt_real_poly(osc_sin_num_z, var_lean) + " / " + den_r + ")";
        trig_pieces.push_back("(" + s_rat_r + " * (Real.sin " +
                              fmt_real_poly_q(key.w_trig, var_lean) + "))");
      }

      if (!trig_pieces.empty()) {
        std::string bracket = trig_pieces[0];
        if (trig_pieces.size() == 2) {
          bracket = "(" + trig_pieces[0] + " + " + trig_pieces[1] + ")";
        }
        if (key.u_exp.empty()) {
          real_sum_terms.push_back(bracket);
        } else {
          real_sum_terms.push_back(
              "((Real.exp " + fmt_real_poly_q(key.u_exp, var_lean) + ") * " +
              bracket + ")");
        }
      }
    }

    std::string lhs_real = "(0 : ℝ)";
    if (!real_sum_terms.empty()) {
      lhs_real.clear();
      for (std::size_t i = 0; i < real_sum_terms.size(); ++i) {
        if (i > 0) lhs_real += " + ";
        lhs_real += real_sum_terms[i];
      }
    }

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

    std::string pre_rewrites;
    for (std::size_t i = 0; i < trig_neg_rewrites.size(); ++i) {
      const auto& rw = trig_neg_rewrites[i];
      const std::string hname = "htrig_neg_" + std::to_string(i);
      const std::string harg = "htrig_arg_" + std::to_string(i);
      pre_rewrites += "  have " + harg + " : " + rw.raw_arg + " = -(" +
                      rw.pos_arg + ") := by ring\n";
      if (rw.fn_name == "sin") {
        pre_rewrites += "  have " + hname + " : Real.sin " + rw.raw_arg +
                        " = -Real.sin " + rw.pos_arg + " := by rw [" + harg +
                        ", Real.sin_neg]\n";
      } else {
        pre_rewrites += "  have " + hname + " : Real.cos " + rw.raw_arg +
                        " = Real.cos " + rw.pos_arg + " := by rw [" + harg +
                        ", Real.cos_neg]\n";
      }
      pre_rewrites += "  rw [" + hname + "]\n";
    }

    // Bridge any canonical denominator hypothesis needed by LHS (`d_z` etc.)
    // plus raw integrand denominator hypotheses (`hraw_*`):
    const std::string pw_tactic =
        (lhs_real == rhs_real && pre_rewrites.empty())
            ? "  rfl"
            : pre_rewrites +
                  "  try simp only [← Real.exp_add, Real.exp_zero, "
                  "Real.sin_zero, Real.cos_zero, Real.sin_neg, Real.cos_neg]\n"
                  "  (repeat simp (disch := with_reducible_and_instances "
                  "repeat' (first | assumption | refine mul_ne_zero ?_ ?_ "
                  "| refine pow_ne_zero _ ?_ | refine neg_ne_zero.mpr ?_ "
                  "| exact one_ne_zero | apply NeZero.ne "
                  "| exact And.left ‹_› | exact And.right ‹_›)) only "
                  "[← neg_div, div_pow, div_div, div_div_eq_mul_div, "
                  "div_mul_eq_mul_div, ← mul_div_assoc, div_add_div, div_add', "
                  "add_div', div_sub_div, div_sub', sub_div', div_self, "
                  "div_eq_div_iff, div_eq_iff, eq_div_iff]); ring_nf";

    const std::string hyps_sep = hyps_str.empty() ? "" : (" " + hyps_str);
    out.lean_theorem_block =
        "-- Integrand: " + integrand_raw + "\n" +
        "-- Antiderivative: " + antiderivative_raw + "\n" +
        "-- Scope: exact differential-module & companion-trace certificate over Z[x,t] + typed Mathlib Real.exp/sin/cos pointwise identity over ℝ away from emitted pole/branch-zero hypotheses.\n" +
        "theorem " + theorem_name + "_diff_module_and_trace_cert :\n    " +
        decide_prop + " := by\n  decide\n\n" +
        "theorem " + theorem_name + "_pointwise_real (" + var_lean + " : ℝ)" +
        hyps_sep + " :\n    " + lhs_real + " = " + rhs_real + " := by\n" +
        pw_tactic + "\n";

    out.eligible = true;
    out.num_rootsum_terms = count_rootsum;
    out.num_log_terms = count_log;
    out.num_transcendental_carriers = active_carriers;
    out.num_obligations = static_cast<int>(decide_conjuncts.size()) + 1;
    return out;
  } catch (const cert_reject& e) {
    out = mixed_integral_lean_cert{};
    out.eligible = false;
    out.reject_reason = e.what();
    out.theorem_name = theorem_name;
    out.integrand = integrand_raw;
    out.antiderivative = antiderivative_raw;
    return out;
  } catch (const std::exception& e) {
    out = mixed_integral_lean_cert{};
    out.eligible = false;
    out.reject_reason = e.what();
    out.theorem_name = theorem_name;
    out.integrand = integrand_raw;
    out.antiderivative = antiderivative_raw;
    return out;
  }
}

}  // namespace ax::sym
