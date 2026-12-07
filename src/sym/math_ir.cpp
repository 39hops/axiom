#include <ax/sym/math_ir.hpp>

#include <ax/sym/oracle.hpp>
#include <ax/sym/parse.hpp>
#include <ax/sym/print.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numbers>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ax::sym {

const char* math_ir_op_name(math_ir_op op) noexcept {
  switch (op) {
    case math_ir_op::input: return "INPUT";
    case math_ir_op::const_rat: return "CONST";
    case math_ir_op::const_pi: return "PI";
    case math_ir_op::const_e: return "E";
    case math_ir_op::add: return "ADD";
    case math_ir_op::sub: return "SUB";
    case math_ir_op::mul: return "MUL";
    case math_ir_op::div: return "DIV";
    case math_ir_op::neg: return "NEG";
    case math_ir_op::pow_int: return "POW_INT";
    case math_ir_op::sin: return "SIN";
    case math_ir_op::cos: return "COS";
    case math_ir_op::tan: return "TAN";
    case math_ir_op::tanh: return "TANH";
    case math_ir_op::sinh: return "SINH";
    case math_ir_op::cosh: return "COSH";
    case math_ir_op::exp: return "EXP";
    case math_ir_op::log: return "LOG";
    case math_ir_op::sqrt: return "SQRT";
  }
  return "UNKNOWN";
}

const char* math_ir_status_name(math_ir_status st) noexcept {
  switch (st) {
    case math_ir_status::ok: return "OK";
    case math_ir_status::int64_overflow: return "INT64_OVERFLOW";
    case math_ir_status::div_by_zero: return "DIV_BY_ZERO";
    case math_ir_status::domain_error: return "DOMAIN_ERROR";
    case math_ir_status::non_integer_const: return "NON_INTEGER_CONST";
    case math_ir_status::non_integer_op: return "NON_INTEGER_OP";
    case math_ir_status::non_rational_op: return "NON_RATIONAL_OP";
    case math_ir_status::exponent_too_large: return "EXPONENT_TOO_LARGE";
    case math_ir_status::non_finite_output: return "NON_FINITE_OUTPUT";
    case math_ir_status::invalid_program: return "INVALID_PROGRAM";
  }
  return "INVALID_PROGRAM";
}

namespace {

bool is_costed_op(math_ir_op op) noexcept {
  switch (op) {
    case math_ir_op::input:
    case math_ir_op::const_rat:
    case math_ir_op::const_pi:
    case math_ir_op::const_e:
      return false;
    default:
      return true;
  }
}

bool bigint_fits_int64(const bigint& b, std::int64_t& out) {
  static const bigint kMin(std::numeric_limits<std::int64_t>::min());
  static const bigint kMax(std::numeric_limits<std::int64_t>::max());
  if (b < kMin || b > kMax) return false;
  out = std::stoll(b.to_string());
  return true;
}

double rational_to_double_exact_or_nearest(const rational& r) {
  // Use expr::num(r).eval() which converts normalized arbitrary-precision rationals cleanly.
  return expr::num(r).eval();
}

// IEEE 802.3 CRC-32 (polynomial 0xEDB88320) for AXIR binary container integrity.
std::uint32_t crc32_ieee(const std::uint8_t* data, std::size_t len) noexcept {
  std::uint32_t crc = 0xFFFFFFFFU;
  for (std::size_t i = 0; i < len; ++i) {
    crc ^= static_cast<std::uint32_t>(data[i]);
    for (int k = 0; k < 8; ++k) {
      const std::uint32_t mask = -(crc & 1U);
      crc = (crc >> 1U) ^ (0xEDB88320U & mask);
    }
  }
  return ~crc;
}

void put_u32_le(std::string& out, std::uint32_t v) {
  out.push_back(static_cast<char>(v & 0xFFU));
  out.push_back(static_cast<char>((v >> 8U) & 0xFFU));
  out.push_back(static_cast<char>((v >> 16U) & 0xFFU));
  out.push_back(static_cast<char>((v >> 24U) & 0xFFU));
}

void put_i64_le(std::string& out, std::int64_t v) {
  const auto u = static_cast<std::uint64_t>(v);
  for (unsigned s = 0; s < 64; s += 8) {
    out.push_back(static_cast<char>((u >> s) & 0xFFU));
  }
}

void put_str(std::string& out, const std::string& s) {
  put_u32_le(out, static_cast<std::uint32_t>(s.size()));
  out.append(s);
}

std::uint32_t get_u32_le(const std::string& b, std::size_t& pos) {
  if (pos + 4 > b.size()) throw std::invalid_argument("AXIR: truncated u32");
  const auto b0 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(b[pos]));
  const auto b1 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(b[pos + 1]));
  const auto b2 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(b[pos + 2]));
  const auto b3 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(b[pos + 3]));
  pos += 4;
  return b0 | (b1 << 8U) | (b2 << 16U) | (b3 << 24U);
}

std::int64_t get_i64_le(const std::string& b, std::size_t& pos) {
  if (pos + 8 > b.size()) throw std::invalid_argument("AXIR: truncated i64");
  std::uint64_t u = 0;
  for (unsigned s = 0; s < 64; s += 8) {
    u |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(b[pos++])) << s;
  }
  return static_cast<std::int64_t>(u);
}

std::string get_str(const std::string& b, std::size_t& pos) {
  const std::uint32_t len = get_u32_le(b, pos);
  if (pos + len > b.size()) throw std::invalid_argument("AXIR: truncated string");
  std::string s = b.substr(pos, len);
  pos += len;
  return s;
}

// Key for deduplicating instructions inside a straight-line DAG builder.
struct instr_key {
  math_ir_op op;
  std::uint32_t a;
  std::uint32_t b;
  std::int64_t param;
  std::string rat_str;

  bool operator<(const instr_key& o) const {
    return std::tie(op, a, b, param, rat_str) <
           std::tie(o.op, o.a, o.b, o.param, o.rat_str);
  }
};

class dag_builder {
 public:
  explicit dag_builder(std::vector<std::string> input_vars)
      : input_vars_(std::move(input_vars)) {
    for (std::size_t i = 0; i < input_vars_.size(); ++i) {
      var_to_slot_[input_vars_[i]] = static_cast<std::uint32_t>(i);
    }
  }

  std::uint32_t emit(const math_ir_instr& ins, bool count_tree = true) {
    if (count_tree && is_costed_op(ins.op)) ++tree_ops_;
    instr_key k{
        ins.op,
        ins.a,
        ins.b,
        ins.param,
        ins.op == math_ir_op::const_rat ? ins.rat_val.to_string() : std::string{},
    };
    const auto it = memo_.find(k);
    if (it != memo_.end()) return it->second;
    const auto reg = static_cast<std::uint32_t>(instrs_.size());
    instrs_.push_back(ins);
    if (is_costed_op(ins.op)) ++dag_ops_;
    memo_.emplace(std::move(k), reg);
    return reg;
  }

  std::uint32_t emit_input(const std::string& name) {
    if (name == "pi") return emit(math_ir_instr{math_ir_op::const_pi, 0, 0, 0, {}}, false);
    if (name == "E") return emit(math_ir_instr{math_ir_op::const_e, 0, 0, 0, {}}, false);
    const auto it = var_to_slot_.find(name);
    if (it == var_to_slot_.end()) {
      throw std::invalid_argument("MathIR: unbound symbol '" + name + "'");
    }
    return emit(math_ir_instr{math_ir_op::input, it->second, 0, 0, {}}, false);
  }

  std::uint32_t emit_const(const rational& q) {
    return emit(math_ir_instr{math_ir_op::const_rat, 0, 0, 0, q}, false);
  }

  std::uint32_t lower_canonical_expr(const expr& e) {
    // Count tree ops on every traversal while reusing DAG registers for identical subtrees!
    switch (e.k()) {
      case kind::num:
        return emit_const(e.value());
      case kind::sym:
        return emit_input(e.name());
      case kind::add: {
        const auto args = e.args();
        if (args.empty()) return emit_const(rational{});
        std::uint32_t acc = lower_canonical_expr(args[0]);
        for (std::size_t i = 1; i < args.size(); ++i) {
          const std::uint32_t rhs = lower_canonical_expr(args[i]);
          acc = emit(math_ir_instr{math_ir_op::add, acc, rhs, 0, {}});
        }
        return acc;
      }
      case kind::mul: {
        const auto args = e.args();
        if (args.empty()) return emit_const(rational(bigint(1)));
        // Check for pure negation `-u` (`-1 * u`):
        if (args.size() == 2 && args[0].is_num() &&
            args[0].value() == rational(bigint(-1))) {
          const std::uint32_t u = lower_canonical_expr(args[1]);
          return emit(math_ir_instr{math_ir_op::neg, u, 0, 0, {}});
        }
        std::uint32_t acc = lower_canonical_expr(args[0]);
        for (std::size_t i = 1; i < args.size(); ++i) {
          // If factor is `base^(-1)`, emit `DIV(acc, base)` cleanly:
          if (args[i].is_pow() && args[i].args()[1].is_num() &&
              args[i].args()[1].value() == rational(bigint(-1))) {
            const std::uint32_t den = lower_canonical_expr(args[i].args()[0]);
            acc = emit(math_ir_instr{math_ir_op::div, acc, den, 0, {}});
          } else {
            const std::uint32_t rhs = lower_canonical_expr(args[i]);
            acc = emit(math_ir_instr{math_ir_op::mul, acc, rhs, 0, {}});
          }
        }
        return acc;
      }
      case kind::pow: {
        const expr& base = e.args()[0];
        const expr& ex = e.args()[1];
        if (ex.is_num()) {
          const rational& q = ex.value();
          if (q.den() == bigint(1)) {
            std::int64_t k = 0;
            if (!bigint_fits_int64(q.num(), k)) {
              throw std::invalid_argument("MathIR: pow exponent exceeds int64");
            }
            const std::uint32_t b_reg = lower_canonical_expr(base);
            if (k == -1) {
              const std::uint32_t one = emit_const(rational(bigint(1)));
              return emit(math_ir_instr{math_ir_op::div, one, b_reg, 0, {}});
            }
            return emit(math_ir_instr{math_ir_op::pow_int, b_reg, 0, k, {}});
          }
          if (q == rational(bigint(1), bigint(2))) {
            const std::uint32_t b_reg = lower_canonical_expr(base);
            return emit(math_ir_instr{math_ir_op::sqrt, b_reg, 0, 0, {}});
          }
          if (q == rational(bigint(-1), bigint(2))) {
            const std::uint32_t b_reg = lower_canonical_expr(base);
            const std::uint32_t sq = emit(math_ir_instr{math_ir_op::sqrt, b_reg, 0, 0, {}});
            const std::uint32_t one = emit_const(rational(bigint(1)));
            return emit(math_ir_instr{math_ir_op::div, one, sq, 0, {}});
          }
        }
        // General `u^v = exp(v * log(u))`
        const std::uint32_t b_reg = lower_canonical_expr(base);
        const std::uint32_t e_reg = lower_canonical_expr(ex);
        const std::uint32_t lg = emit(math_ir_instr{math_ir_op::log, b_reg, 0, 0, {}});
        const std::uint32_t prod = emit(math_ir_instr{math_ir_op::mul, e_reg, lg, 0, {}});
        return emit(math_ir_instr{math_ir_op::exp, prod, 0, 0, {}});
      }
      case kind::fn: {
        if (e.args().size() != 1) {
          throw std::invalid_argument("MathIR: unsupported non-unary carrier '" + e.name() + "'");
        }
        const std::uint32_t arg = lower_canonical_expr(e.args()[0]);
        const std::string& nm = e.name();
        if (nm == "sin") return emit(math_ir_instr{math_ir_op::sin, arg, 0, 0, {}});
        if (nm == "cos") return emit(math_ir_instr{math_ir_op::cos, arg, 0, 0, {}});
        if (nm == "tan") return emit(math_ir_instr{math_ir_op::tan, arg, 0, 0, {}});
        if (nm == "tanh") return emit(math_ir_instr{math_ir_op::tanh, arg, 0, 0, {}});
        if (nm == "sinh") return emit(math_ir_instr{math_ir_op::sinh, arg, 0, 0, {}});
        if (nm == "cosh") return emit(math_ir_instr{math_ir_op::cosh, arg, 0, 0, {}});
        if (nm == "exp") return emit(math_ir_instr{math_ir_op::exp, arg, 0, 0, {}});
        if (nm == "log") return emit(math_ir_instr{math_ir_op::log, arg, 0, 0, {}});
        if (nm == "sqrt") return emit(math_ir_instr{math_ir_op::sqrt, arg, 0, 0, {}});
        throw std::invalid_argument("MathIR: unsupported unary function '" + nm + "'");
      }
    }
    throw std::invalid_argument("MathIR: unreachable expr kind");
  }

  math_ir_program finish(std::vector<std::uint32_t> out_regs) {
    math_ir_program p;
    p.input_vars = std::move(input_vars_);
    p.instrs = std::move(instrs_);
    p.output_regs = std::move(out_regs);
    p.tree_op_count = tree_ops_;
    p.dag_op_count = dag_ops_;
    return p;
  }

 private:
  std::vector<std::string> input_vars_;
  std::map<std::string, std::uint32_t> var_to_slot_;
  std::vector<math_ir_instr> instrs_;
  std::map<instr_key, std::uint32_t> memo_;
  std::size_t tree_ops_{0};
  std::size_t dag_ops_{0};
};

// Raw syntactic AST (no constant folding, no power merging, no GCD cancellation)
// used for BOTH `lower_raw_strings_to_math_ir` AND `classify_functional_equivalence`!
struct raw_ast {
  enum class tag { rat, sym, unary, binary, pow_int, call };
  tag t{tag::rat};
  rational q{};
  std::string name;
  char op{'+'};
  std::int64_t exp_int{0};
  std::vector<raw_ast> ch;
};

rational parse_decimal_or_int_to_rational(std::string_view tok) {
  const auto dot = tok.find('.');
  if (dot == std::string_view::npos) {
    return rational(bigint(tok));
  }
  const std::string int_part(tok.substr(0, dot));
  const std::string frac_part(tok.substr(dot + 1));
  if (frac_part.empty() && int_part.empty()) {
    throw std::invalid_argument("raw_parser: invalid numeric token");
  }
  const std::string digits = int_part + frac_part;
  bigint num(digits);
  bigint den = pow(bigint(10), static_cast<unsigned long long>(frac_part.size()));
  return rational(std::move(num), std::move(den));
}

class raw_parser {
 public:
  explicit raw_parser(std::string_view s) : s_(s) {}

  raw_ast parse_all() {
    raw_ast r = parse_sum();
    skip_ws();
    if (i_ != s_.size()) {
      throw std::invalid_argument("raw_parser: unexpected trailing input");
    }
    return r;
  }

 private:
  std::string_view s_;
  std::size_t i_{0};
  int depth_{0};

  void skip_ws() {
    while (i_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[i_]))) ++i_;
  }

  bool eat(char c) {
    skip_ws();
    if (i_ < s_.size() && s_[i_] == c) {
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

  raw_ast parse_sum() {
    if (++depth_ > 256) throw std::invalid_argument("raw_parser: nesting too deep");
    raw_ast lhs = parse_term();
    for (;;) {
      skip_ws();
      if (i_ < s_.size() && (s_[i_] == '+' || s_[i_] == '-')) {
        const char c = s_[i_++];
        raw_ast rhs = parse_term();
        raw_ast node;
        node.t = raw_ast::tag::binary;
        node.op = c;
        node.ch = {std::move(lhs), std::move(rhs)};
        lhs = std::move(node);
      } else {
        --depth_;
        return lhs;
      }
    }
  }

  raw_ast parse_term() {
    raw_ast lhs = parse_unary();
    for (;;) {
      skip_ws();
      if (i_ + 1 < s_.size() && s_[i_] == '*' && s_[i_ + 1] == '*') break;
      if (i_ < s_.size() && (s_[i_] == '*' || s_[i_] == '/')) {
        const char c = s_[i_++];
        raw_ast rhs = parse_unary();
        raw_ast node;
        node.t = raw_ast::tag::binary;
        node.op = c;
        node.ch = {std::move(lhs), std::move(rhs)};
        lhs = std::move(node);
      } else {
        return lhs;
      }
    }
    return lhs;
  }

  raw_ast parse_unary() {
    skip_ws();
    if (eat('+')) return parse_unary();
    if (eat('-')) {
      raw_ast arg = parse_unary();
      raw_ast node;
      node.t = raw_ast::tag::unary;
      node.op = '-';
      node.ch = {std::move(arg)};
      return node;
    }
    return parse_power();
  }

  raw_ast parse_power() {
    raw_ast base = parse_atom();
    if (eat_pow()) {
      raw_ast ex = parse_unary();
      // Check if ex is an integer literal (possibly negated):
      if (ex.t == raw_ast::tag::rat && ex.q.den() == bigint(1)) {
        std::int64_t k = 0;
        if (bigint_fits_int64(ex.q.num(), k)) {
          raw_ast node;
          node.t = raw_ast::tag::pow_int;
          node.exp_int = k;
          node.ch = {std::move(base)};
          return node;
        }
      }
      if (ex.t == raw_ast::tag::unary && ex.op == '-' &&
          ex.ch[0].t == raw_ast::tag::rat && ex.ch[0].q.den() == bigint(1)) {
        std::int64_t k = 0;
        if (bigint_fits_int64(-ex.ch[0].q.num(), k)) {
          raw_ast node;
          node.t = raw_ast::tag::pow_int;
          node.exp_int = k;
          node.ch = {std::move(base)};
          return node;
        }
      }
      // General power `base ^ ex`: represent as `exp(ex * log(base))` in raw AST
      raw_ast lg;
      lg.t = raw_ast::tag::call;
      lg.name = "log";
      lg.ch = {std::move(base)};
      raw_ast mul;
      mul.t = raw_ast::tag::binary;
      mul.op = '*';
      mul.ch = {std::move(ex), std::move(lg)};
      raw_ast ep;
      ep.t = raw_ast::tag::call;
      ep.name = "exp";
      ep.ch = {std::move(mul)};
      return ep;
    }
    return base;
  }

  raw_ast parse_atom() {
    skip_ws();
    if (eat('(')) {
      raw_ast inner = parse_sum();
      if (!eat(')')) throw std::invalid_argument("raw_parser: missing ')'");
      return inner;
    }
    if (i_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[i_])) || s_[i_] == '.')) {
      const std::size_t start = i_;
      bool seen_dot = false;
      while (i_ < s_.size()) {
        if (std::isdigit(static_cast<unsigned char>(s_[i_]))) {
          ++i_;
        } else if (s_[i_] == '.' && !seen_dot) {
          seen_dot = true;
          ++i_;
        } else {
          break;
        }
      }
      raw_ast node;
      node.t = raw_ast::tag::rat;
      node.q = parse_decimal_or_int_to_rational(s_.substr(start, i_ - start));
      return node;
    }
    if (i_ < s_.size() && (std::isalpha(static_cast<unsigned char>(s_[i_])) || s_[i_] == '_')) {
      const std::size_t start = i_;
      while (i_ < s_.size() &&
             (std::isalnum(static_cast<unsigned char>(s_[i_])) || s_[i_] == '_')) {
        ++i_;
      }
      const std::string ident(s_.substr(start, i_ - start));
      if (ident == "oo" || ident == "zoo" || ident == "nan" || ident == "I") {
        throw std::invalid_argument("raw_parser: rejected non-real atom " + ident);
      }
      skip_ws();
      if (eat('(')) {
        raw_ast arg = parse_sum();
        if (!eat(')')) throw std::invalid_argument("raw_parser: missing ')' in call");
        raw_ast node;
        node.t = raw_ast::tag::call;
        node.name = ident;
        node.ch = {std::move(arg)};
        return node;
      }
      raw_ast node;
      node.t = raw_ast::tag::sym;
      node.name = ident;
      return node;
    }
    throw std::invalid_argument("raw_parser: unexpected token");
  }
};

std::uint32_t lower_raw_ast(const raw_ast& a, dag_builder& b) {
  switch (a.t) {
    case raw_ast::tag::rat:
      return b.emit_const(a.q);
    case raw_ast::tag::sym:
      return b.emit_input(a.name);
    case raw_ast::tag::unary: {
      const std::uint32_t u = lower_raw_ast(a.ch[0], b);
      return b.emit(math_ir_instr{math_ir_op::neg, u, 0, 0, {}});
    }
    case raw_ast::tag::binary: {
      const std::uint32_t l = lower_raw_ast(a.ch[0], b);
      const std::uint32_t r = lower_raw_ast(a.ch[1], b);
      math_ir_op op = math_ir_op::add;
      if (a.op == '-') op = math_ir_op::sub;
      else if (a.op == '*') op = math_ir_op::mul;
      else if (a.op == '/') op = math_ir_op::div;
      return b.emit(math_ir_instr{op, l, r, 0, {}});
    }
    case raw_ast::tag::pow_int: {
      const std::uint32_t u = lower_raw_ast(a.ch[0], b);
      return b.emit(math_ir_instr{math_ir_op::pow_int, u, 0, a.exp_int, {}});
    }
    case raw_ast::tag::call: {
      const std::uint32_t u = lower_raw_ast(a.ch[0], b);
      if (a.name == "sin") return b.emit(math_ir_instr{math_ir_op::sin, u, 0, 0, {}});
      if (a.name == "cos") return b.emit(math_ir_instr{math_ir_op::cos, u, 0, 0, {}});
      if (a.name == "tan") return b.emit(math_ir_instr{math_ir_op::tan, u, 0, 0, {}});
      if (a.name == "tanh") return b.emit(math_ir_instr{math_ir_op::tanh, u, 0, 0, {}});
      if (a.name == "sinh") return b.emit(math_ir_instr{math_ir_op::sinh, u, 0, 0, {}});
      if (a.name == "cosh") return b.emit(math_ir_instr{math_ir_op::cosh, u, 0, 0, {}});
      if (a.name == "exp") return b.emit(math_ir_instr{math_ir_op::exp, u, 0, 0, {}});
      if (a.name == "log") return b.emit(math_ir_instr{math_ir_op::log, u, 0, 0, {}});
      if (a.name == "sqrt") return b.emit(math_ir_instr{math_ir_op::sqrt, u, 0, 0, {}});
      throw std::invalid_argument("MathIR: unsupported function '" + a.name + "'");
    }
  }
  throw std::invalid_argument("MathIR: unreachable raw_ast tag");
}

expr raw_ast_to_expr(const raw_ast& a) {
  switch (a.t) {
    case raw_ast::tag::rat:
      return expr::num(a.q);
    case raw_ast::tag::sym:
      return expr::symbol(a.name);
    case raw_ast::tag::unary:
      return -raw_ast_to_expr(a.ch[0]);
    case raw_ast::tag::binary: {
      const expr l = raw_ast_to_expr(a.ch[0]);
      const expr r = raw_ast_to_expr(a.ch[1]);
      if (a.op == '+') return l + r;
      if (a.op == '-') return l - r;
      if (a.op == '*') return l * r;
      if (a.op == '/') return l / r;
      throw std::invalid_argument("raw_ast_to_expr: bad binary op");
    }
    case raw_ast::tag::pow_int:
      return raw_ast_to_expr(a.ch[0]).pow(expr::num(a.exp_int));
    case raw_ast::tag::call:
      return expr::fn(a.name, raw_ast_to_expr(a.ch[0]));
  }
  throw std::invalid_argument("raw_ast_to_expr: unreachable");
}

expr canonical_multi(expr e, const std::vector<std::string>& vars) {
  if (vars.empty()) return simplify(e);
  for (const std::string& v : vars) {
    e = canonical(e, expr::symbol(v));
  }
  return e;
}

void collect_raw_domain_conditions(
    const raw_ast& a,
    const std::vector<std::string>& vars,
    std::set<std::string>& conds,
    bool& literal_empty_domain) {
  for (const raw_ast& c : a.ch) {
    collect_raw_domain_conditions(c, vars, conds, literal_empty_domain);
  }
  if (a.t == raw_ast::tag::binary && a.op == '/') {
    const expr den_c = canonical_multi(raw_ast_to_expr(a.ch[1]), vars);
    if (den_c.is_num()) {
      if (den_c.value().is_zero()) literal_empty_domain = true;
    } else {
      conds.insert("den(" + to_string(den_c) + ") != 0");
    }
  } else if (a.t == raw_ast::tag::pow_int && a.exp_int < 0) {
    const expr base_c = canonical_multi(raw_ast_to_expr(a.ch[0]), vars);
    if (base_c.is_num()) {
      if (base_c.value().is_zero()) literal_empty_domain = true;
    } else {
      conds.insert("den(" + to_string(base_c) + ") != 0");
    }
  } else if (a.t == raw_ast::tag::call) {
    const expr arg_c = canonical_multi(raw_ast_to_expr(a.ch[0]), vars);
    if (a.name == "log") {
      if (arg_c.is_num()) {
        if (arg_c.value() <= rational{}) literal_empty_domain = true;
      } else {
        conds.insert("log_arg(" + to_string(arg_c) + ") > 0");
      }
    } else if (a.name == "sqrt") {
      if (arg_c.is_num()) {
        if (arg_c.value() < rational{}) literal_empty_domain = true;
      } else {
        conds.insert("sqrt_arg(" + to_string(arg_c) + ") >= 0");
      }
    } else if (a.name == "tan") {
      conds.insert("cos(" + to_string(arg_c) + ") != 0");
    }
  }
}

}  // namespace

math_ir_program lower_to_math_ir(
    const std::vector<expr>& outputs,
    const std::vector<std::string>& input_vars) {
  dag_builder b(input_vars);
  std::vector<std::uint32_t> out_regs;
  out_regs.reserve(outputs.size());
  for (const expr& e : outputs) {
    out_regs.push_back(b.lower_canonical_expr(e));
  }
  return b.finish(std::move(out_regs));
}

math_ir_program lower_raw_strings_to_math_ir(
    const std::vector<std::string>& raw_outputs,
    const std::vector<std::string>& input_vars) {
  dag_builder b(input_vars);
  std::vector<std::uint32_t> out_regs;
  out_regs.reserve(raw_outputs.size());
  for (const std::string& s : raw_outputs) {
    raw_parser p(s);
    const raw_ast ast = p.parse_all();
    out_regs.push_back(lower_raw_ast(ast, b));
  }
  return b.finish(std::move(out_regs));
}

std::vector<expr> math_ir_to_exprs(const math_ir_program& prog) {
  std::vector<expr> regs;
  regs.reserve(prog.instrs.size());
  for (std::size_t idx = 0; idx < prog.instrs.size(); ++idx) {
    const math_ir_instr& ins = prog.instrs[idx];
    auto get_reg = [&](std::uint32_t r) -> const expr& {
      if (r >= idx) throw std::invalid_argument("math_ir_to_exprs: non-topological register ref");
      return regs[r];
    };
    switch (ins.op) {
      case math_ir_op::input:
        if (ins.a >= prog.input_vars.size()) {
          throw std::invalid_argument("math_ir_to_exprs: input slot out of range");
        }
        regs.push_back(expr::symbol(prog.input_vars[ins.a]));
        break;
      case math_ir_op::const_rat:
        regs.push_back(expr::num(ins.rat_val));
        break;
      case math_ir_op::const_pi:
        regs.push_back(expr::symbol("pi"));
        break;
      case math_ir_op::const_e:
        regs.push_back(expr::symbol("E"));
        break;
      case math_ir_op::add:
        regs.push_back(get_reg(ins.a) + get_reg(ins.b));
        break;
      case math_ir_op::sub:
        regs.push_back(get_reg(ins.a) - get_reg(ins.b));
        break;
      case math_ir_op::mul:
        regs.push_back(get_reg(ins.a) * get_reg(ins.b));
        break;
      case math_ir_op::div:
        regs.push_back(get_reg(ins.a) / get_reg(ins.b));
        break;
      case math_ir_op::neg:
        regs.push_back(-get_reg(ins.a));
        break;
      case math_ir_op::pow_int:
        regs.push_back(get_reg(ins.a).pow(expr::num(ins.param)));
        break;
      case math_ir_op::sin:
        regs.push_back(expr::fn("sin", get_reg(ins.a)));
        break;
      case math_ir_op::cos:
        regs.push_back(expr::fn("cos", get_reg(ins.a)));
        break;
      case math_ir_op::tan:
        regs.push_back(expr::fn("tan", get_reg(ins.a)));
        break;
      case math_ir_op::tanh:
        regs.push_back(expr::fn("tanh", get_reg(ins.a)));
        break;
      case math_ir_op::sinh:
        regs.push_back(expr::fn("sinh", get_reg(ins.a)));
        break;
      case math_ir_op::cosh:
        regs.push_back(expr::fn("cosh", get_reg(ins.a)));
        break;
      case math_ir_op::exp:
        regs.push_back(expr::fn("exp", get_reg(ins.a)));
        break;
      case math_ir_op::log:
        regs.push_back(expr::fn("log", get_reg(ins.a)));
        break;
      case math_ir_op::sqrt:
        regs.push_back(expr::fn("sqrt", get_reg(ins.a)));
        break;
    }
  }
  std::vector<expr> outs;
  outs.reserve(prog.output_regs.size());
  for (std::uint32_t r : prog.output_regs) {
    if (r >= regs.size()) throw std::invalid_argument("math_ir_to_exprs: output reg out of range");
    outs.push_back(regs[r]);
  }
  return outs;
}

std::string math_ir_to_text(const math_ir_program& prog) {
  std::ostringstream os;
  for (std::size_t idx = 0; idx < prog.instrs.size(); ++idx) {
    const math_ir_instr& ins = prog.instrs[idx];
    os << "t" << idx << " = " << math_ir_op_name(ins.op) << "(";
    switch (ins.op) {
      case math_ir_op::input:
        os << ins.a << ")";
        if (ins.a < prog.input_vars.size()) os << "  # " << prog.input_vars[ins.a];
        break;
      case math_ir_op::const_rat:
        os << ins.rat_val.to_string() << ")";
        break;
      case math_ir_op::const_pi:
      case math_ir_op::const_e:
        os << ")";
        break;
      case math_ir_op::add:
      case math_ir_op::sub:
      case math_ir_op::mul:
      case math_ir_op::div:
        os << "t" << ins.a << ", t" << ins.b << ")";
        break;
      case math_ir_op::pow_int:
        os << "t" << ins.a << ", " << ins.param << ")";
        break;
      default:
        os << "t" << ins.a << ")";
        break;
    }
    os << "\n";
  }
  os << "RETURN(";
  for (std::size_t i = 0; i < prog.output_regs.size(); ++i) {
    if (i > 0) os << ", ";
    os << "t" << prog.output_regs[i];
  }
  os << ")\n";
  return os.str();
}

std::string serialize_math_ir(const math_ir_program& prog) {
  std::string out;
  out.append("AXIR", 4);
  out.push_back(static_cast<char>(1));  // format version 1
  put_u32_le(out, static_cast<std::uint32_t>(prog.input_vars.size()));
  put_u32_le(out, static_cast<std::uint32_t>(prog.instrs.size()));
  put_u32_le(out, static_cast<std::uint32_t>(prog.output_regs.size()));
  put_u32_le(out, static_cast<std::uint32_t>(prog.tree_op_count));
  for (const std::string& v : prog.input_vars) {
    put_str(out, v);
  }
  for (const math_ir_instr& ins : prog.instrs) {
    out.push_back(static_cast<char>(static_cast<std::uint8_t>(ins.op)));
    switch (ins.op) {
      case math_ir_op::input:
        put_u32_le(out, ins.a);
        break;
      case math_ir_op::const_rat:
        put_str(out, ins.rat_val.num().to_string());
        put_str(out, ins.rat_val.den().to_string());
        break;
      case math_ir_op::const_pi:
      case math_ir_op::const_e:
        break;
      case math_ir_op::add:
      case math_ir_op::sub:
      case math_ir_op::mul:
      case math_ir_op::div:
        put_u32_le(out, ins.a);
        put_u32_le(out, ins.b);
        break;
      case math_ir_op::pow_int:
        put_u32_le(out, ins.a);
        put_i64_le(out, ins.param);
        break;
      default:
        put_u32_le(out, ins.a);
        break;
    }
  }
  for (std::uint32_t r : prog.output_regs) {
    put_u32_le(out, r);
  }
  const std::uint32_t crc = crc32_ieee(
      reinterpret_cast<const std::uint8_t*>(out.data()), out.size());
  put_u32_le(out, crc);
  return out;
}

math_ir_program deserialize_math_ir(const std::string& blob) {
  if (blob.size() < 25 || blob.substr(0, 4) != "AXIR") {
    throw std::invalid_argument("AXIR: bad magic or truncated header");
  }
  if (static_cast<std::uint8_t>(blob[4]) != 1U) {
    throw std::invalid_argument("AXIR: unsupported version");
  }
  std::size_t crc_pos = blob.size() - 4;
  const std::uint32_t stored_crc = get_u32_le(blob, crc_pos);
  const std::uint32_t actual_crc = crc32_ieee(
      reinterpret_cast<const std::uint8_t*>(blob.data()), blob.size() - 4);
  if (stored_crc != actual_crc) {
    throw std::invalid_argument("AXIR: CRC-32 integrity check failed");
  }

  std::size_t pos = 5;
  const std::uint32_t n_in = get_u32_le(blob, pos);
  const std::uint32_t n_ins = get_u32_le(blob, pos);
  const std::uint32_t n_out = get_u32_le(blob, pos);
  const std::uint32_t tree_ops = get_u32_le(blob, pos);

  math_ir_program prog;
  prog.tree_op_count = tree_ops;
  prog.input_vars.reserve(n_in);
  for (std::uint32_t i = 0; i < n_in; ++i) {
    prog.input_vars.push_back(get_str(blob, pos));
  }
  prog.instrs.reserve(n_ins);
  std::size_t dag_ops = 0;
  for (std::uint32_t idx = 0; idx < n_ins; ++idx) {
    if (pos >= blob.size() - 4) throw std::invalid_argument("AXIR: truncated instructions");
    const auto op_u8 = static_cast<std::uint8_t>(blob[pos++]);
    if (op_u8 > static_cast<std::uint8_t>(math_ir_op::sqrt)) {
      throw std::invalid_argument("AXIR: invalid opcode");
    }
    math_ir_instr ins;
    ins.op = static_cast<math_ir_op>(op_u8);
    if (is_costed_op(ins.op)) ++dag_ops;
    switch (ins.op) {
      case math_ir_op::input:
        ins.a = get_u32_le(blob, pos);
        if (ins.a >= n_in) throw std::invalid_argument("AXIR: input slot out of range");
        break;
      case math_ir_op::const_rat: {
        const std::string ns = get_str(blob, pos);
        const std::string ds = get_str(blob, pos);
        ins.rat_val = rational(bigint(ns), bigint(ds));
        break;
      }
      case math_ir_op::const_pi:
      case math_ir_op::const_e:
        break;
      case math_ir_op::add:
      case math_ir_op::sub:
      case math_ir_op::mul:
      case math_ir_op::div:
        ins.a = get_u32_le(blob, pos);
        ins.b = get_u32_le(blob, pos);
        if (ins.a >= idx || ins.b >= idx) {
          throw std::invalid_argument("AXIR: non-topological binary operand");
        }
        break;
      case math_ir_op::pow_int:
        ins.a = get_u32_le(blob, pos);
        ins.param = get_i64_le(blob, pos);
        if (ins.a >= idx) throw std::invalid_argument("AXIR: non-topological pow operand");
        break;
      default:
        ins.a = get_u32_le(blob, pos);
        if (ins.a >= idx) throw std::invalid_argument("AXIR: non-topological unary operand");
        break;
    }
    prog.instrs.push_back(std::move(ins));
  }
  prog.dag_op_count = dag_ops;
  prog.output_regs.reserve(n_out);
  for (std::uint32_t i = 0; i < n_out; ++i) {
    const std::uint32_t r = get_u32_le(blob, pos);
    if (r >= n_ins) throw std::invalid_argument("AXIR: output reg out of range");
    prog.output_regs.push_back(r);
  }
  if (pos != blob.size() - 4) {
    throw std::invalid_argument("AXIR: trailing unconsumed bytes");
  }
  return prog;
}

math_ir_int64_result eval_math_ir_int64(
    const math_ir_program& prog,
    const std::vector<std::int64_t>& inputs,
    std::size_t max_ops) {
  if (inputs.size() != prog.input_vars.size()) {
    return {math_ir_status::invalid_program, {}, "input arity mismatch"};
  }
  if (prog.instrs.size() > max_ops) {
    return {math_ir_status::invalid_program, {}, "instruction count exceeds max_ops"};
  }
  std::vector<std::int64_t> regs(prog.instrs.size(), 0);
  for (std::size_t idx = 0; idx < prog.instrs.size(); ++idx) {
    const math_ir_instr& ins = prog.instrs[idx];
    switch (ins.op) {
      case math_ir_op::input:
        if (ins.a >= inputs.size()) return {math_ir_status::invalid_program, {}, "bad input slot"};
        regs[idx] = inputs[ins.a];
        break;
      case math_ir_op::const_rat: {
        if (!(ins.rat_val.den() == bigint(1))) {
          return {math_ir_status::non_integer_const, {}, "non-integer constant in int64 contract"};
        }
        std::int64_t v = 0;
        if (!bigint_fits_int64(ins.rat_val.num(), v)) {
          return {math_ir_status::int64_overflow, {}, "constant overflows int64"};
        }
        regs[idx] = v;
        break;
      }
      case math_ir_op::const_pi:
      case math_ir_op::const_e:
        return {math_ir_status::non_integer_const, {}, "irrational constant in int64 contract"};
      case math_ir_op::add:
      case math_ir_op::sub:
      case math_ir_op::mul: {
        if (ins.a >= idx || ins.b >= idx) return {math_ir_status::invalid_program, {}, "bad reg"};
        const bigint ba(regs[ins.a]);
        const bigint bb(regs[ins.b]);
        const bigint br = (ins.op == math_ir_op::add)   ? (ba + bb)
                          : (ins.op == math_ir_op::sub) ? (ba - bb)
                                                        : (ba * bb);
        std::int64_t v = 0;
        if (!bigint_fits_int64(br, v)) {
          return {math_ir_status::int64_overflow, {}, "arithmetic overflow in int64 contract"};
        }
        regs[idx] = v;
        break;
      }
      case math_ir_op::div: {
        if (ins.a >= idx || ins.b >= idx) return {math_ir_status::invalid_program, {}, "bad reg"};
        if (regs[ins.b] == 0) {
          return {math_ir_status::div_by_zero, {}, "division by zero in int64 contract"};
        }
        const auto [q, rem] = bigint::divmod(bigint(regs[ins.a]), bigint(regs[ins.b]));
        if (!rem.is_zero()) {
          return {math_ir_status::non_integer_op, {}, "inexact integer division in int64 contract"};
        }
        std::int64_t v = 0;
        if (!bigint_fits_int64(q, v)) {
          return {math_ir_status::int64_overflow, {}, "quotient overflows int64"};
        }
        regs[idx] = v;
        break;
      }
      case math_ir_op::neg: {
        if (ins.a >= idx) return {math_ir_status::invalid_program, {}, "bad reg"};
        std::int64_t v = 0;
        if (!bigint_fits_int64(-bigint(regs[ins.a]), v)) {
          return {math_ir_status::int64_overflow, {}, "negation overflows int64"};
        }
        regs[idx] = v;
        break;
      }
      case math_ir_op::pow_int: {
        if (ins.a >= idx) return {math_ir_status::invalid_program, {}, "bad reg"};
        if (ins.param < 0) {
          if (regs[ins.a] == 0) return {math_ir_status::div_by_zero, {}, "0^negative"};
          if (regs[ins.a] != 1 && regs[ins.a] != -1) {
            return {math_ir_status::non_integer_op, {}, "negative exponent yields fraction"};
          }
          const bool odd = ((-ins.param) & 1LL) != 0;
          regs[idx] = (regs[ins.a] == 1 || !odd) ? 1 : -1;
          break;
        }
        if (ins.param > 63 && regs[ins.a] != 0 && regs[ins.a] != 1 && regs[ins.a] != -1) {
          return {math_ir_status::int64_overflow, {}, "power overflows int64"};
        }
        const bigint bp = pow(bigint(regs[ins.a]), static_cast<unsigned long long>(ins.param));
        std::int64_t v = 0;
        if (!bigint_fits_int64(bp, v)) {
          return {math_ir_status::int64_overflow, {}, "power overflows int64"};
        }
        regs[idx] = v;
        break;
      }
      default:
        return {math_ir_status::non_integer_op, {}, "transcendental/root op forbidden in int64 contract"};
    }
  }
  std::vector<std::int64_t> outs;
  outs.reserve(prog.output_regs.size());
  for (std::uint32_t r : prog.output_regs) {
    if (r >= regs.size()) return {math_ir_status::invalid_program, {}, "bad output reg"};
    outs.push_back(regs[r]);
  }
  return {math_ir_status::ok, std::move(outs), {}};
}

math_ir_rational_result eval_math_ir_rational(
    const math_ir_program& prog,
    const std::vector<rational>& inputs,
    std::size_t max_ops,
    std::size_t max_decimal_digits) {
  if (inputs.size() != prog.input_vars.size()) {
    return {math_ir_status::invalid_program, {}, "input arity mismatch"};
  }
  if (prog.instrs.size() > max_ops) {
    return {math_ir_status::invalid_program, {}, "instruction count exceeds max_ops"};
  }
  std::vector<rational> regs(prog.instrs.size());
  auto check_size = [&](const rational& q) -> bool {
    return q.num().to_string().size() <= max_decimal_digits &&
           q.den().to_string().size() <= max_decimal_digits;
  };
  for (std::size_t idx = 0; idx < prog.instrs.size(); ++idx) {
    const math_ir_instr& ins = prog.instrs[idx];
    switch (ins.op) {
      case math_ir_op::input:
        if (ins.a >= inputs.size()) return {math_ir_status::invalid_program, {}, "bad input slot"};
        regs[idx] = inputs[ins.a];
        break;
      case math_ir_op::const_rat:
        regs[idx] = ins.rat_val;
        break;
      case math_ir_op::const_pi:
      case math_ir_op::const_e:
        return {math_ir_status::non_rational_op, {}, "irrational constant in exact rational contract"};
      case math_ir_op::add:
      case math_ir_op::sub:
      case math_ir_op::mul:
        if (ins.a >= idx || ins.b >= idx) return {math_ir_status::invalid_program, {}, "bad reg"};
        regs[idx] = (ins.op == math_ir_op::add)   ? (regs[ins.a] + regs[ins.b])
                    : (ins.op == math_ir_op::sub) ? (regs[ins.a] - regs[ins.b])
                                                  : (regs[ins.a] * regs[ins.b]);
        if (!check_size(regs[idx])) {
          return {math_ir_status::exponent_too_large, {}, "rational bit budget exceeded"};
        }
        break;
      case math_ir_op::div:
        if (ins.a >= idx || ins.b >= idx) return {math_ir_status::invalid_program, {}, "bad reg"};
        if (regs[ins.b].is_zero()) {
          return {math_ir_status::div_by_zero, {}, "pole / zero denominator in exact rational contract"};
        }
        regs[idx] = regs[ins.a] / regs[ins.b];
        if (!check_size(regs[idx])) {
          return {math_ir_status::exponent_too_large, {}, "rational bit budget exceeded"};
        }
        break;
      case math_ir_op::neg:
        if (ins.a >= idx) return {math_ir_status::invalid_program, {}, "bad reg"};
        regs[idx] = -regs[ins.a];
        break;
      case math_ir_op::pow_int: {
        if (ins.a >= idx) return {math_ir_status::invalid_program, {}, "bad reg"};
        if (ins.param < -4096 || ins.param > 4096) {
          return {math_ir_status::exponent_too_large, {}, "pow_int exponent exceeds 4096"};
        }
        if (ins.param < 0 && regs[ins.a].is_zero()) {
          return {math_ir_status::div_by_zero, {}, "0^negative pole in exact rational contract"};
        }
        const auto abs_e = static_cast<unsigned long long>(
            ins.param < 0 ? -ins.param : ins.param);
        const bigint pn = pow(regs[ins.a].num(), abs_e);
        const bigint pd = pow(regs[ins.a].den(), abs_e);
        regs[idx] = (ins.param >= 0) ? rational(pn, pd) : rational(pd, pn);
        if (!check_size(regs[idx])) {
          return {math_ir_status::exponent_too_large, {}, "rational bit budget exceeded"};
        }
        break;
      }
      default:
        return {math_ir_status::non_rational_op, {}, "transcendental/root op forbidden in exact rational contract"};
    }
  }
  std::vector<rational> outs;
  outs.reserve(prog.output_regs.size());
  for (std::uint32_t r : prog.output_regs) {
    if (r >= regs.size()) return {math_ir_status::invalid_program, {}, "bad output reg"};
    outs.push_back(regs[r]);
  }
  return {math_ir_status::ok, std::move(outs), {}};
}

math_ir_double_result eval_math_ir_double(
    const math_ir_program& prog,
    const std::vector<double>& inputs,
    std::size_t max_ops) {
  if (inputs.size() != prog.input_vars.size()) {
    return {math_ir_status::invalid_program, {}, "input arity mismatch"};
  }
  if (prog.instrs.size() > max_ops) {
    return {math_ir_status::invalid_program, {}, "instruction count exceeds max_ops"};
  }
  std::vector<double> regs(prog.instrs.size(), 0.0);
  for (std::size_t idx = 0; idx < prog.instrs.size(); ++idx) {
    const math_ir_instr& ins = prog.instrs[idx];
    switch (ins.op) {
      case math_ir_op::input:
        if (ins.a >= inputs.size()) return {math_ir_status::invalid_program, {}, "bad input slot"};
        regs[idx] = inputs[ins.a];
        break;
      case math_ir_op::const_rat:
        regs[idx] = rational_to_double_exact_or_nearest(ins.rat_val);
        break;
      case math_ir_op::const_pi:
        regs[idx] = std::numbers::pi;
        break;
      case math_ir_op::const_e:
        regs[idx] = std::numbers::e;
        break;
      case math_ir_op::add:
        if (ins.a >= idx || ins.b >= idx) return {math_ir_status::invalid_program, {}, "bad reg"};
        regs[idx] = regs[ins.a] + regs[ins.b];
        break;
      case math_ir_op::sub:
        if (ins.a >= idx || ins.b >= idx) return {math_ir_status::invalid_program, {}, "bad reg"};
        regs[idx] = regs[ins.a] - regs[ins.b];
        break;
      case math_ir_op::mul:
        if (ins.a >= idx || ins.b >= idx) return {math_ir_status::invalid_program, {}, "bad reg"};
        regs[idx] = regs[ins.a] * regs[ins.b];
        break;
      case math_ir_op::div:
        if (ins.a >= idx || ins.b >= idx) return {math_ir_status::invalid_program, {}, "bad reg"};
        if (regs[ins.b] == 0.0) {
          return {math_ir_status::div_by_zero, {}, "zero denominator in double contract"};
        }
        regs[idx] = regs[ins.a] / regs[ins.b];
        break;
      case math_ir_op::neg:
        if (ins.a >= idx) return {math_ir_status::invalid_program, {}, "bad reg"};
        regs[idx] = -regs[ins.a];
        break;
      case math_ir_op::pow_int:
        if (ins.a >= idx) return {math_ir_status::invalid_program, {}, "bad reg"};
        if (ins.param < 0 && regs[ins.a] == 0.0) {
          return {math_ir_status::div_by_zero, {}, "0^negative pole in double contract"};
        }
        regs[idx] = std::pow(regs[ins.a], static_cast<double>(ins.param));
        break;
      case math_ir_op::sin:
        if (ins.a >= idx) return {math_ir_status::invalid_program, {}, "bad reg"};
        regs[idx] = std::sin(regs[ins.a]);
        break;
      case math_ir_op::cos:
        if (ins.a >= idx) return {math_ir_status::invalid_program, {}, "bad reg"};
        regs[idx] = std::cos(regs[ins.a]);
        break;
      case math_ir_op::tan:
        if (ins.a >= idx) return {math_ir_status::invalid_program, {}, "bad reg"};
        regs[idx] = std::tan(regs[ins.a]);
        break;
      case math_ir_op::tanh:
        if (ins.a >= idx) return {math_ir_status::invalid_program, {}, "bad reg"};
        regs[idx] = std::tanh(regs[ins.a]);
        break;
      case math_ir_op::sinh:
        if (ins.a >= idx) return {math_ir_status::invalid_program, {}, "bad reg"};
        regs[idx] = std::sinh(regs[ins.a]);
        break;
      case math_ir_op::cosh:
        if (ins.a >= idx) return {math_ir_status::invalid_program, {}, "bad reg"};
        regs[idx] = std::cosh(regs[ins.a]);
        break;
      case math_ir_op::exp:
        if (ins.a >= idx) return {math_ir_status::invalid_program, {}, "bad reg"};
        regs[idx] = std::exp(regs[ins.a]);
        break;
      case math_ir_op::log:
        if (ins.a >= idx) return {math_ir_status::invalid_program, {}, "bad reg"};
        if (regs[ins.a] <= 0.0) {
          return {math_ir_status::domain_error, {}, "log(x <= 0) domain error"};
        }
        regs[idx] = std::log(regs[ins.a]);
        break;
      case math_ir_op::sqrt:
        if (ins.a >= idx) return {math_ir_status::invalid_program, {}, "bad reg"};
        if (regs[ins.a] < 0.0) {
          return {math_ir_status::domain_error, {}, "sqrt(x < 0) domain error"};
        }
        regs[idx] = std::sqrt(regs[ins.a]);
        break;
    }
    if (!std::isfinite(regs[idx])) {
      return {math_ir_status::non_finite_output, {}, "non-finite intermediate value"};
    }
  }
  std::vector<double> outs;
  outs.reserve(prog.output_regs.size());
  for (std::uint32_t r : prog.output_regs) {
    if (r >= regs.size()) return {math_ir_status::invalid_program, {}, "bad output reg"};
    outs.push_back(regs[r]);
  }
  return {math_ir_status::ok, std::move(outs), {}};
}

math_ir_double_result eval_math_ir_double_batch(
    const math_ir_program& prog,
    const std::vector<double>& inputs_flat,
    std::size_t n_rows,
    std::size_t max_ops_per_row) {
  const std::size_t d_in = prog.input_vars.size();
  const std::size_t d_out = prog.output_regs.size();
  if (inputs_flat.size() != n_rows * d_in) {
    return {math_ir_status::invalid_program, {}, "inputs_flat size != n_rows * d_in"};
  }
  std::vector<double> out_all;
  out_all.reserve(n_rows * d_out);
  std::vector<double> row_in(d_in);
  for (std::size_t row = 0; row < n_rows; ++row) {
    for (std::size_t j = 0; j < d_in; ++j) {
      row_in[j] = inputs_flat[row * d_in + j];
    }
    math_ir_double_result r = eval_math_ir_double(prog, row_in, max_ops_per_row);
    if (r.status != math_ir_status::ok) {
      return {r.status, {}, "row " + std::to_string(row) + ": " + r.message};
    }
    out_all.insert(out_all.end(), r.values.begin(), r.values.end());
  }
  return {math_ir_status::ok, std::move(out_all), {}};
}

domain_equivalence_report classify_functional_equivalence(
    const std::string& raw_lhs,
    const std::string& raw_rhs,
    const std::vector<std::string>& vars) {
  domain_equivalence_report rep;
  const std::vector<std::string> eff_vars =
      vars.empty() ? std::vector<std::string>{"x"} : vars;

  raw_parser pl(raw_lhs);
  raw_parser pr(raw_rhs);
  const raw_ast ast_l = pl.parse_all();
  const raw_ast ast_r = pr.parse_all();

  std::set<std::string> conds_l;
  std::set<std::string> conds_r;
  bool empty_l = false;
  bool empty_r = false;
  collect_raw_domain_conditions(ast_l, eff_vars, conds_l, empty_l);
  collect_raw_domain_conditions(ast_r, eff_vars, conds_r, empty_r);

  rep.lhs_domain_conditions.assign(conds_l.begin(), conds_l.end());
  rep.rhs_domain_conditions.assign(conds_r.begin(), conds_r.end());
  for (const std::string& c : conds_l) {
    if (!conds_r.contains(c)) rep.extra_conditions_required.push_back(c);
  }
  for (const std::string& c : conds_r) {
    if (!conds_l.contains(c)) rep.extra_conditions_required.push_back(c);
  }

  if (empty_l || empty_r) {
    rep.classification = "UNRESOLVED";
    return rep;
  }

  // Important sound guard against `log(x^2)` vs `2*log(x)` or `sqrt(x^2)` vs `x`:
  // `raw_ast_to_expr` does NOT collapse `sqrt(x)^2 -> x`? Wait: `expr::pow(sqrt(x), 2)`:
  // let's check via raw numerical evaluation over BOTH positive and negative sample points FIRST
  // so domain-changing simplifications (`(sqrt(x))^2` undefined for x < 0 vs `x` defined on all R,
  // or `sqrt(x^2) = |x|` vs `x` disagreeing for x < 0) are caught immediately!
  const math_ir_program ir_l = lower_raw_strings_to_math_ir({raw_lhs}, eff_vars);
  const math_ir_program ir_r = lower_raw_strings_to_math_ir({raw_rhs}, eff_vars);

  static constexpr std::array<double, 12> kProbes = {
      0.37, -0.37, 1.71, -1.71, 2.93, -2.93, 0.6180339887, -0.6180339887,
      3.1415926535 / 5.0, -3.1415926535 / 7.0, 4.19, -4.19};

  std::size_t shared_valid_pts = 0;
  for (std::size_t p = 0; p < kProbes.size(); ++p) {
    std::vector<double> pt(eff_vars.size());
    std::map<std::string, double> env_map;
    for (std::size_t j = 0; j < eff_vars.size(); ++j) {
      const double val = kProbes[(p + 3 * j) % kProbes.size()] + 0.013 * static_cast<double>(j);
      pt[j] = val;
      env_map[eff_vars[j]] = val;
    }
    const auto rl = eval_math_ir_double(ir_l, pt);
    const auto rr = eval_math_ir_double(ir_r, pt);
    if (rl.status == math_ir_status::ok && rr.status == math_ir_status::ok) {
      ++shared_valid_pts;
      const double diff = std::abs(rl.values[0] - rr.values[0]);
      const double scale = 1.0 + std::abs(rl.values[0]) + std::abs(rr.values[0]);
      if (diff > 1e-8 * scale) {
        rep.classification = "NOT_EQUIVALENT";
        rep.witness_point = std::move(env_map);
        rep.witness_abs_diff = diff;
        return rep;
      }
    }
  }

  const expr el = raw_ast_to_expr(ast_l);
  const expr er = raw_ast_to_expr(ast_r);

  // Check exact multi-variable symbolic equivalence sequentially across `eff_vars`:
  expr diff_e = canonical_multi(el - er, eff_vars);
  bool algebraically_zero = diff_e.same(expr::num(0));
  if (!algebraically_zero && eff_vars.size() == 1) {
    const verdict v = equivalent(el, er, expr::symbol(eff_vars[0]));
    if (v == verdict::not_equivalent) {
      rep.classification = "NOT_EQUIVALENT";
      return rep;
    }
    if (v == verdict::equivalent) {
      algebraically_zero = true;
    }
  }

  if (algebraically_zero && shared_valid_pts > 0) {
    if (rep.extra_conditions_required.empty()) {
      rep.classification = "EXACT_IDENTITY";
    } else {
      rep.classification = "CONDITIONAL_IDENTITY";
    }
    return rep;
  }

  rep.classification = "UNRESOLVED";
  return rep;
}

}  // namespace ax::sym
