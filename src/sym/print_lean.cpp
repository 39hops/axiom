#include <ax/sym/print_lean.hpp>

#include <ax/sym/jsonl.hpp>

#include <algorithm>
#include <cctype>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ax::sym {

namespace {

// --------------------------------------------------- raw non-canonical AST
//
// print_lean parses lhs/rhs into a RAW syntax tree that performs ZERO
// algebraic canonicalization:
//   - x/x stays div(x, x) and emits (h1 : x ≠ 0), never collapsing to 1 = 1.
//   - 0/0 and 1/0 are rejected as ineligible (zero denominator).
//   - Fractional, decimal, and symbolic exponents are rejected by typed
//     structure, not by string-pattern hacks alone.
//   - Reflexive `by rfl` certificates fire ONLY when the raw inputs
//     themselves print identically without any algebraic rewriting.

enum class rkind { num, sym, fn, neg, add, sub, mul, div, pow };

struct rnode {
  rkind k;
  std::string text;  // digits for num, identifier for sym/fn
  std::vector<std::shared_ptr<const rnode>> ch;
};
using rptr = std::shared_ptr<const rnode>;

bool rnode_eq(const rptr& a, const rptr& b) {
  if (a.get() == b.get()) return true;
  if (!a || !b || a->k != b->k || a->text != b->text ||
      a->ch.size() != b->ch.size())
    return false;
  for (std::size_t i = 0; i < a->ch.size(); ++i)
    if (!rnode_eq(a->ch[i], b->ch[i])) return false;
  return true;
}

bool is_zero_literal(const rptr& n) {
  if (!n) return false;
  if (n->k == rkind::neg) return is_zero_literal(n->ch[0]);
  if (n->k != rkind::num) return false;
  for (char c : n->text)
    if (c != '0' && c != '.') return false;
  return !n->text.empty();
}

bool is_nonzero_int_literal(const rptr& n) {
  if (!n) return false;
  if (n->k == rkind::neg) return is_nonzero_int_literal(n->ch[0]);
  if (n->k != rkind::num) return false;
  if (n->text.find('.') != std::string::npos) return false;
  return !is_zero_literal(n);
}

/** Extract signed integer literal from a raw exponent node (empty = not int). */
struct raw_int_exp {
  bool ok = false;
  bool neg = false;
  std::string digits;
};

raw_int_exp as_raw_int_exp(const rptr& n) {
  if (!n) return {};
  if (n->k == rkind::neg) {
    raw_int_exp inner = as_raw_int_exp(n->ch[0]);
    if (!inner.ok) return {};
    inner.neg = !inner.neg;
    return inner;
  }
  if (n->k != rkind::num) return {};
  if (n->text.find('.') != std::string::npos) return {};
  return {true, false, n->text};
}

class raw_parser {
 public:
  explicit raw_parser(std::string_view src) : s_(src) {}

  rptr run() {
    rptr e = sum();
    skip_ws();
    if (i_ != s_.size()) throw std::runtime_error("print_lean: trailing input");
    return e;
  }

 private:
  static constexpr int kMaxDepth = 256;
  std::string_view s_;
  std::size_t i_ = 0;
  int depth_ = 0;

  void enter() {
    if (++depth_ > kMaxDepth)
      throw std::runtime_error("print_lean: expression nesting too deep");
  }
  void leave() { --depth_; }

  void skip_ws() {
    while (i_ < s_.size() &&
           std::isspace(static_cast<unsigned char>(s_[i_])))
      ++i_;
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
    if (i_ >= s_.size()) throw std::runtime_error("print_lean: unexpected EOF");
    if (eat('(')) {
      rptr e = sum();
      if (!eat(')')) throw std::runtime_error("print_lean: expected ')'");
      return e;
    }
    const char c = s_[i_];
    if (std::isdigit(static_cast<unsigned char>(c)) || c == '.') {
      const std::size_t start = i_;
      bool seen_dot = false;
      while (i_ < s_.size() &&
             (std::isdigit(static_cast<unsigned char>(s_[i_])) ||
              (!seen_dot && s_[i_] == '.'))) {
        if (s_[i_] == '.') seen_dot = true;
        ++i_;
      }
      return std::make_shared<rnode>(
          rnode{rkind::num, std::string(s_.substr(start, i_ - start)), {}});
    }
    if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
      const std::size_t start = i_;
      while (i_ < s_.size() &&
             (std::isalnum(static_cast<unsigned char>(s_[i_])) ||
              s_[i_] == '_'))
        ++i_;
      std::string name(s_.substr(start, i_ - start));
      if (eat('(')) {
        std::vector<rptr> args;
        if (!eat(')')) {
          do {
            args.push_back(sum());
          } while (eat(','));
          if (!eat(')'))
            throw std::runtime_error("print_lean: expected ')' in call");
        }
        return std::make_shared<rnode>(
            rnode{rkind::fn, std::move(name), std::move(args)});
      }
      return std::make_shared<rnode>(rnode{rkind::sym, std::move(name), {}});
    }
    throw std::runtime_error("print_lean: unexpected character");
  }
};

// --------------------------------------------------- Lean identifier hygiene

bool is_lean_keyword(std::string_view s) {
  static const std::set<std::string_view> kKeywords = {
      "in",       "fun",      "let",       "by",        "end",      "if",
      "then",     "else",     "match",     "with",      "do",       "have",
      "show",     "from",     "where",     "def",       "theorem",  "example",
      "import",   "open",     "namespace", "section",   "variable", "Prop",
      "Type",     "Sort",     "true",      "false",     "return",   "for",
      "try",      "catch",    "class",     "structure", "inductive",
      "instance", "sorry",    "axiom",     "lemma",     "private",  "protected",
      "noncomputable", "abbrev", "opaque", "mutual",    "macro",    "syntax",
      "elab",     "set_option"};
  return kKeywords.count(s) != 0;
}

std::string lean_ident(const std::string& raw) {
  if (is_lean_keyword(raw)) return "«" + raw + "»";
  return raw;
}

/** Deterministic raw sstr-style string for atom documentation (atoms map). */
std::string raw_sstr(const rptr& n) {
  switch (n->k) {
    case rkind::num:
    case rkind::sym:
      return n->text;
    case rkind::fn: {
      std::string out = n->text + "(";
      for (std::size_t i = 0; i < n->ch.size(); ++i) {
        if (i) out += ", ";
        out += raw_sstr(n->ch[i]);
      }
      return out + ")";
    }
    case rkind::neg:
      return "-" + raw_sstr(n->ch[0]);
    case rkind::add:
      return "(" + raw_sstr(n->ch[0]) + " + " + raw_sstr(n->ch[1]) + ")";
    case rkind::sub:
      return "(" + raw_sstr(n->ch[0]) + " - " + raw_sstr(n->ch[1]) + ")";
    case rkind::mul:
      return raw_sstr(n->ch[0]) + "*" + raw_sstr(n->ch[1]);
    case rkind::div:
      return raw_sstr(n->ch[0]) + "/" + raw_sstr(n->ch[1]);
    case rkind::pow:
      return raw_sstr(n->ch[0]) + "**" + raw_sstr(n->ch[1]);
  }
  return "?";
}

// ------------------------------------------------ typed eligibility & walk

bool has_zero_denom_anywhere(const rptr& n) {
  if (!n) return false;
  if (n->k == rkind::div && is_zero_literal(n->ch[1])) return true;
  if (n->k == rkind::pow) {
    const raw_int_exp ex = as_raw_int_exp(n->ch[1]);
    if (ex.ok && ex.neg && is_zero_literal(n->ch[0])) return true;
  }
  for (const rptr& c : n->ch)
    if (has_zero_denom_anywhere(c)) return true;
  return false;
}

bool is_fenced_fn_name(std::string_view name) {
  return name == "sqrt" || name == "Integral" || name == "Derivative" ||
         name == "Subs" || name == "Eq";
}

bool is_ufn_expandable(const rptr& n) {
  if (!n) return false;
  switch (n->k) {
    case rkind::num:
      return n->text.find('.') == std::string::npos;
    case rkind::sym:
      return n->text != "oo" && n->text != "zoo" && n->text != "nan" &&
             n->text != "I";
    case rkind::fn:
      if (n->ch.empty() || is_fenced_fn_name(n->text)) return false;
      for (const rptr& c : n->ch)
        if (!is_ufn_expandable(c)) return false;
      return true;
    case rkind::neg:
      return is_ufn_expandable(n->ch[0]);
    case rkind::add:
    case rkind::sub:
    case rkind::mul:
      return is_ufn_expandable(n->ch[0]) && is_ufn_expandable(n->ch[1]);
    case rkind::div:
      return !is_zero_literal(n->ch[1]) && is_ufn_expandable(n->ch[0]) &&
             is_ufn_expandable(n->ch[1]);
    case rkind::pow: {
      const raw_int_exp ex = as_raw_int_exp(n->ch[1]);
      if (!ex.ok) return false;
      if (ex.neg && is_zero_literal(n->ch[0])) return false;
      return is_ufn_expandable(n->ch[0]);
    }
  }
  return false;
}

using fn_sig = std::pair<std::string, std::size_t>;

bool is_real_trig_sig(const fn_sig& sig) {
  return sig.second == 1 &&
         (sig.first == "sin" || sig.first == "cos" || sig.first == "tan");
}

bool is_typed_trig_arg_eligible(const rptr& n, bool typed_trig) {
  if (!n) return false;
  switch (n->k) {
    case rkind::num:
      return n->text.find('.') == std::string::npos;
    case rkind::sym:
      return n->text != "oo" && n->text != "zoo" && n->text != "nan" &&
             n->text != "I";
    case rkind::fn: {
      if (is_fenced_fn_name(n->text) || has_zero_denom_anywhere(n))
        return false;
      return true;  // either expands as typed trig / ufn or freezes as atom
    }
    case rkind::neg:
      return is_typed_trig_arg_eligible(n->ch[0], typed_trig);
    case rkind::add:
    case rkind::sub:
    case rkind::mul:
      return is_typed_trig_arg_eligible(n->ch[0], typed_trig) &&
             is_typed_trig_arg_eligible(n->ch[1], typed_trig);
    case rkind::div:
      return !is_zero_literal(n->ch[1]) &&
             is_typed_trig_arg_eligible(n->ch[0], typed_trig) &&
             is_typed_trig_arg_eligible(n->ch[1], typed_trig);
    case rkind::pow: {
      const raw_int_exp ex = as_raw_int_exp(n->ch[1]);
      if (!ex.ok) return false;
      if (ex.neg && is_zero_literal(n->ch[0])) return false;
      return is_typed_trig_arg_eligible(n->ch[0], typed_trig);
    }
  }
  return false;
}

bool expands_as_typed_real_trig(const rptr& n, bool typed_trig) {
  if (!typed_trig || !n || n->k != rkind::fn) return false;
  const fn_sig sig{n->text, n->ch.size()};
  if (!is_real_trig_sig(sig) || has_zero_denom_anywhere(n)) return false;
  return is_typed_trig_arg_eligible(n->ch[0], typed_trig);
}

void collect_visible_fns(const rptr& n, const std::set<fn_sig>& lifted,
                         bool typed_trig, std::vector<rptr>& out) {
  if (!n) return;
  if (n->k == rkind::fn) {
    if (expands_as_typed_real_trig(n, typed_trig)) {
      collect_visible_fns(n->ch[0], lifted, typed_trig, out);
      return;
    }
    out.push_back(n);
    if (lifted.count({n->text, n->ch.size()}) != 0) {
      for (const rptr& c : n->ch)
        collect_visible_fns(c, lifted, typed_trig, out);
    }
    return;
  }
  for (const rptr& c : n->ch) collect_visible_fns(c, lifted, typed_trig, out);
}

std::set<fn_sig> compute_lifted_ufns(const rptr& lhs, const rptr& rhs,
                                     bool typed_trig) {
  std::set<fn_sig> lifted;
  for (;;) {
    std::vector<rptr> fns;
    collect_visible_fns(lhs, lifted, typed_trig, fns);
    collect_visible_fns(rhs, lifted, typed_trig, fns);
    bool added = false;
    for (std::size_t i = 0; i < fns.size(); ++i) {
      const fn_sig sig{fns[i]->text, fns[i]->ch.size()};
      if (lifted.count(sig) != 0 || sig.second == 0 ||
          is_fenced_fn_name(sig.first))
        continue;
      bool all_expandable = true;
      bool has_distinct_ast = false;
      for (const rptr& m : fns) {
        if (m->text != sig.first || m->ch.size() != sig.second) continue;
        if (!is_ufn_expandable(m)) {
          all_expandable = false;
          break;
        }
        if (!rnode_eq(fns[i], m)) has_distinct_ast = true;
      }
      if (all_expandable && has_distinct_ast) {
        lifted.insert(sig);
        added = true;
      }
    }
    if (!added) break;
  }
  return lifted;
}

struct raw_walk {
  bool typed_trig = false;
  bool saw_typed_trig = false;
  bool saw_typed_tan = false;
  std::set<fn_sig> lifted;
  std::vector<fn_sig> ufns;    // distinct lifted uninterpreted fn signatures
  std::vector<rptr> atoms;     // distinct opaque scalar fn subterms
  std::vector<rptr> dens;      // distinct symbolic denominators
  std::set<std::string> syms;  // raw free symbol names
  bool eligible = true;

  void add_ufn(const fn_sig& sig) {
    for (const fn_sig& ex : ufns)
      if (ex == sig) return;
    ufns.push_back(sig);
  }

  int atom_index(const rptr& n) {
    for (std::size_t i = 0; i < atoms.size(); ++i)
      if (rnode_eq(atoms[i], n)) return static_cast<int>(i);
    atoms.push_back(n);
    return static_cast<int>(atoms.size() - 1);
  }

  void add_den(const rptr& d) {
    if (is_nonzero_int_literal(d)) return;  // nonzero integer constant
    for (const rptr& ex : dens)
      if (rnode_eq(ex, d)) return;
    dens.push_back(d);
  }

  void collect_free_syms(const rptr& n) {
    if (n->k == rkind::sym) {
      syms.insert(n->text);
      return;
    }
    for (const rptr& c : n->ch) collect_free_syms(c);
  }

  void visit(const rptr& n) {
    if (!eligible || !n) return;
    switch (n->k) {
      case rkind::num:
        if (n->text.find('.') != std::string::npos) eligible = false;
        return;
      case rkind::sym:
        if (n->text == "oo" || n->text == "zoo" || n->text == "nan" ||
            n->text == "I") {
          eligible = false;
          return;
        }
        syms.insert(n->text);
        return;
      case rkind::fn: {
        if (is_fenced_fn_name(n->text) || has_zero_denom_anywhere(n)) {
          eligible = false;
          return;
        }
        if (expands_as_typed_real_trig(n, typed_trig)) {
          saw_typed_trig = true;
          if (n->text == "tan") saw_typed_tan = true;
          visit(n->ch[0]);
          return;
        }
        const fn_sig sig{n->text, n->ch.size()};
        if (lifted.count(sig) != 0) {
          add_ufn(sig);
          for (const rptr& c : n->ch) visit(c);
          return;
        }
        atom_index(n);
        collect_free_syms(n);
        return;
      }
      case rkind::neg:
        visit(n->ch[0]);
        return;
      case rkind::add:
      case rkind::sub:
      case rkind::mul:
        visit(n->ch[0]);
        visit(n->ch[1]);
        return;
      case rkind::div:
        if (is_zero_literal(n->ch[1])) {
          eligible = false;
          return;
        }
        add_den(n->ch[1]);
        visit(n->ch[0]);
        visit(n->ch[1]);
        return;
      case rkind::pow: {
        const raw_int_exp ex = as_raw_int_exp(n->ch[1]);
        if (!ex.ok) {
          eligible = false;
          return;
        }
        if (ex.neg) {
          if (is_zero_literal(n->ch[0])) {
            eligible = false;
            return;
          }
          add_den(n->ch[0]);
        }
        visit(n->ch[0]);
        return;
      }
    }
  }
};

// ----------------------------------------------------------- Lean printer

enum prec { p_add = 0, p_mul = 1, p_pow = 2, p_atom = 3 };

struct raw_printer {
  const raw_walk& w;
  const std::vector<std::string>& names;
  const std::vector<std::string>& fnames;

  std::string atom_name(const rptr& n) const {
    for (std::size_t i = 0; i < w.atoms.size(); ++i)
      if (rnode_eq(w.atoms[i], n)) return names[i];
    throw std::logic_error("print_lean: unregistered atom");
  }

  std::string ufn_name(const fn_sig& sig) const {
    for (std::size_t i = 0; i < w.ufns.size(); ++i)
      if (w.ufns[i] == sig) return fnames[i];
    throw std::logic_error("print_lean: unregistered ufn");
  }

  static std::string wrap(const std::string& s, prec have, prec need) {
    return have < need ? "(" + s + ")" : s;
  }

  std::string print(const rptr& n, prec need) const {
    switch (n->k) {
      case rkind::num:
        return n->text;
      case rkind::sym:
        return lean_ident(n->text);
      case rkind::fn: {
        if (expands_as_typed_real_trig(n, w.typed_trig)) {
          std::string app = "Real." + n->text + " (" + print(n->ch[0], p_add) + ")";
          return wrap(app, p_mul, need);
        }
        const fn_sig sig{n->text, n->ch.size()};
        if (w.lifted.count(sig) != 0) {
          std::string app = ufn_name(sig);
          for (const rptr& c : n->ch) app += " (" + print(c, p_add) + ")";
          return wrap(app, p_mul, need);
        }
        return atom_name(n);
      }
      case rkind::neg:
        return wrap("-" + print(n->ch[0], p_pow), p_add, need);
      case rkind::add:
        return wrap(print(n->ch[0], p_add) + " + " + print(n->ch[1], p_add),
                    p_add, need);
      case rkind::sub:
        return wrap(print(n->ch[0], p_add) + " - " + print(n->ch[1], p_mul),
                    p_add, need);
      case rkind::mul:
        return wrap(print(n->ch[0], p_mul) + "*" + print(n->ch[1], p_mul),
                    p_mul, need);
      case rkind::div:
        return wrap(print(n->ch[0], p_mul) + "/" + print(n->ch[1], p_pow),
                    p_mul, need);
      case rkind::pow: {
        const raw_int_exp ex = as_raw_int_exp(n->ch[1]);
        const std::string b = print(n->ch[0], p_atom);
        if (ex.neg) {
          const std::string p = ex.digits == "1" ? b : b + "^" + ex.digits;
          return wrap("1/" + p, p_mul, need);
        }
        return wrap(b + "^" + ex.digits, p_pow, need);
      }
    }
    return "?";
  }
};

std::vector<std::string> choose_names(const std::set<std::string>& used,
                                      std::size_t count,
                                      std::initializer_list<const char*> prefixes) {
  for (const char* prefix : prefixes) {
    std::vector<std::string> out;
    bool clash = false;
    for (std::size_t i = 0; i < count && !clash; ++i) {
      out.push_back(std::string(prefix) + std::to_string(i + 1));
      clash = used.count(out.back()) != 0;
    }
    if (!clash) return out;
  }
  throw std::runtime_error("print_lean: identifier namespace exhausted");
}

static constexpr std::string_view kDivClearTactic =
    "(repeat simp (disch := with_reducible_and_instances repeat' "
    "(first | assumption | refine mul_ne_zero ?_ ?_ | refine pow_ne_zero _ ?_ "
    "| refine neg_ne_zero.mpr ?_ | exact one_ne_zero | apply NeZero.ne "
    "| exact And.left ‹_› | exact And.right ‹_›)) only "
    "[← neg_div, div_pow, div_div, div_div_eq_mul_div, div_mul_eq_mul_div, "
    "← mul_div_assoc, div_add_div, div_add', add_div', div_sub_div, div_sub', "
    "sub_div', div_self, div_ne_zero_iff, div_eq_div_iff, div_eq_iff, "
    "eq_div_iff] at *); try ring_nf";

static constexpr std::string_view kTanUnfoldPrefix =
    "try simp only [Real.tan_eq_sin_div_cos, one_mul, mul_one] at *; ";

}  // namespace

lean_cert to_lean(const std::string& lhs_raw, const std::string& rhs_raw,
                  const expr& /*x*/, lean_mode mode) {
  lean_cert c;
  c.lhs = lhs_raw;
  c.rhs = rhs_raw;
  rptr lhs, rhs;
  try {
    lhs = raw_parser(lhs_raw).run();
    rhs = raw_parser(rhs_raw).run();
  } catch (const std::exception&) {
    return c;  // unparseable -> ineligible
  }
  const bool typed_trig = (mode == lean_mode::mathlib_real_trig);
  raw_walk w;
  w.typed_trig = typed_trig;
  w.lifted = compute_lifted_ufns(lhs, rhs, typed_trig);
  w.visit(lhs);
  w.visit(rhs);
  if (!w.eligible) return c;

  std::set<std::string> used_syms = w.syms;
  if (w.saw_typed_trig) used_syms.insert("Real");
  const std::vector<std::string> anames =
      choose_names(used_syms, w.atoms.size(), {"a", "u", "w", "ax_"});
  for (const std::string& n : anames) used_syms.insert(n);
  std::vector<std::string> fnames;
  fnames.reserve(w.ufns.size());
  for (const fn_sig& sig : w.ufns) {
    std::string cand = "fn_" + sig.first;
    if (sig.second != 1) cand += "_" + std::to_string(sig.second);
    int suffix = 1;
    while (used_syms.count(cand) != 0 || is_lean_keyword(cand)) {
      cand = "fn_" + sig.first + "_" + std::to_string(suffix++);
    }
    used_syms.insert(cand);
    fnames.push_back(std::move(cand));
  }
  const std::vector<std::string> hnames =
      choose_names(used_syms, w.dens.size(), {"h", "hd", "hz", "hnz_"});

  const raw_printer pr{w, anames, fnames};

  std::string vars;
  for (const std::string& n : anames) vars += (vars.empty() ? "" : " ") + n;
  for (const std::string& s : w.syms) {
    const std::string s_id =
        (w.saw_typed_trig && s == "Real") ? "«Real»" : lean_ident(s);
    vars += (vars.empty() ? "" : " ") + s_id;
  }
  if (vars.empty()) vars = "x";  // constant identity; bind x anyway

  std::string fn_binders;
  for (std::size_t i = 0; i < w.ufns.size(); ++i) {
    std::string ftype;
    for (std::size_t a = 0; a < w.ufns[i].second; ++a) ftype += "ℝ → ";
    ftype += "ℝ";
    fn_binders += " (" + fnames[i] + " : " + ftype + ")";
  }

  std::string hyps;
  for (std::size_t i = 0; i < w.dens.size(); ++i)
    hyps += " (" + hnames[i] + " : " + pr.print(w.dens[i], p_add) + " ≠ 0)";

  const std::string lhs_p = pr.print(lhs, p_add);
  const std::string rhs_p = pr.print(rhs, p_add);
  c.reflexive = (lhs_p == rhs_p);
  if (c.reflexive) {
    c.tactic = "rfl";
  } else if (w.saw_typed_tan) {
    c.tactic = "first | ((" + std::string(kDivClearTactic) + "); done) | (" +
               std::string(kTanUnfoldPrefix) + std::string(kDivClearTactic) +
               ")";
  } else if (!w.dens.empty()) {
    c.tactic = std::string(kDivClearTactic);
  } else if (!w.ufns.empty() || w.saw_typed_trig) {
    c.tactic = "ring_nf";
  } else {
    c.tactic = "ring";
  }
  c.statement = "example (" + vars + " : ℝ)" + fn_binders + hyps + " : " +
                lhs_p + " = " + rhs_p + " := by " + c.tactic;
  c.eligible = true;
  for (std::size_t i = 0; i < w.atoms.size(); ++i)
    c.atoms.emplace_back(anames[i], raw_sstr(w.atoms[i]));
  return c;
}

std::string sidecar_line(const std::string& id, const lean_cert& c) {
  std::string atoms;
  for (const auto& [name, sstr] : c.atoms) {
    if (!atoms.empty()) atoms += ",";
    atoms += "\"" + jsonl::escape(name) + "\":\"" + jsonl::escape(sstr) + "\"";
  }
  return "{\"id\":\"" + jsonl::escape(id) + "\",\"lhs\":\"" +
         jsonl::escape(c.lhs) + "\",\"rhs\":\"" + jsonl::escape(c.rhs) +
         "\",\"lean\":\"" + jsonl::escape(c.statement) + "\",\"tactic\":\"" +
         jsonl::escape(c.tactic) + "\",\"reflexive\":" +
         (c.reflexive ? "true" : "false") + ",\"atoms\":{" + atoms + "}}";
}

}  // namespace ax::sym
