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

struct raw_walk {
  std::vector<rptr> atoms;     // distinct opaque fn subterms
  std::vector<rptr> dens;      // distinct symbolic denominators
  std::set<std::string> syms;  // raw free symbol names
  bool eligible = true;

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
      case rkind::fn:
        if (n->text == "sqrt" || n->text == "Integral" ||
            n->text == "Derivative" || n->text == "Subs" || n->text == "Eq") {
          eligible = false;
          return;
        }
        atom_index(n);
        collect_free_syms(n);
        return;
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

  std::string atom_name(const rptr& n) const {
    for (std::size_t i = 0; i < w.atoms.size(); ++i)
      if (rnode_eq(w.atoms[i], n)) return names[i];
    throw std::logic_error("print_lean: unregistered atom");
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
      case rkind::fn:
        return atom_name(n);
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

}  // namespace

lean_cert to_lean(const std::string& lhs_raw, const std::string& rhs_raw,
                  const expr& /*x*/) {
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
  raw_walk w;
  w.visit(lhs);
  w.visit(rhs);
  if (!w.eligible) return c;

  std::set<std::string> used_syms = w.syms;
  const std::vector<std::string> anames =
      choose_names(used_syms, w.atoms.size(), {"a", "u", "w", "ax_"});
  for (const std::string& n : anames) used_syms.insert(n);
  const std::vector<std::string> hnames =
      choose_names(used_syms, w.dens.size(), {"h", "hd", "hz", "hnz_"});

  const raw_printer pr{w, anames};

  std::string vars;
  for (const std::string& n : anames) vars += (vars.empty() ? "" : " ") + n;
  for (const std::string& s : w.syms)
    vars += (vars.empty() ? "" : " ") + lean_ident(s);
  if (vars.empty()) vars = "x";  // constant identity; bind x anyway

  std::string hyps;
  for (std::size_t i = 0; i < w.dens.size(); ++i)
    hyps += " (" + hnames[i] + " : " + pr.print(w.dens[i], p_add) + " ≠ 0)";

  const std::string lhs_p = pr.print(lhs, p_add);
  const std::string rhs_p = pr.print(rhs, p_add);
  c.reflexive = (lhs_p == rhs_p);
  c.tactic = c.reflexive ? "rfl"
             : w.dens.empty() ? "ring"
                              : "ring_nf at *; try field_simp; try ring";
  c.statement = "example (" + vars + " : ℝ)" + hyps + " : " + lhs_p +
                " = " + rhs_p + " := by " + c.tactic;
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
