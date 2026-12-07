#pragma once
/** @file math_ir.hpp Typed deterministic straight-line mathematical DAG IR,
    exact common-subexpression elimination (CSE), AXIR bytecode serialization,
    fail-closed integer / rational / double execution contracts, and
    raw-domain-aware symbolic equivalence verification (Phase D §3, §4D, §13).

    Design invariants:
      - 100% STL-only C++23 runtime (`ax::bigint`, `ax::rational`, `ax::sym::expr`).
      - Strictly typed finite instruction set (no arbitrary code execution).
      - Explicit fail-closed status codes on overflow, zero denominators,
        branch-cut domain violations, and non-rational operations.
      - Raw-AST domain extraction preserves syntactic pole/domain obligations
        before polynomial GCD cancellation (`(x^2 - 1)/(x - 1)` vs `x + 1` ->
        `CONDITIONAL_IDENTITY` with `den(x - 1) != 0`). */

#include <ax/core/rational.hpp>
#include <ax/sym/expr.hpp>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ax::sym {

enum class math_ir_op : std::uint8_t {
  input = 0,
  const_rat = 1,
  const_pi = 2,
  const_e = 3,
  add = 4,
  sub = 5,
  mul = 6,
  div = 7,
  neg = 8,
  pow_int = 9,
  sin = 10,
  cos = 11,
  tan = 12,
  tanh = 13,
  sinh = 14,
  cosh = 15,
  exp = 16,
  log = 17,
  sqrt = 18,
};

const char* math_ir_op_name(math_ir_op op) noexcept;

struct math_ir_instr {
  math_ir_op op{math_ir_op::const_rat};
  std::uint32_t a{0};      ///< Input slot (for `input`) or LHS register index.
  std::uint32_t b{0};      ///< RHS register index (for binary ops).
  std::int64_t param{0};   ///< Integer exponent (for `pow_int`).
  rational rat_val{};      ///< Exact rational constant (for `const_rat`).
};

struct math_ir_program {
  std::vector<std::string> input_vars;
  std::vector<math_ir_instr> instrs;
  std::vector<std::uint32_t> output_regs;
  std::size_t tree_op_count{0};  ///< Arithmetic/function ops without CSE sharing.
  std::size_t dag_op_count{0};   ///< Arithmetic/function ops after DAG CSE sharing.
};

enum class math_ir_status : std::uint8_t {
  ok = 0,
  int64_overflow = 1,
  div_by_zero = 2,
  domain_error = 3,
  non_integer_const = 4,
  non_integer_op = 5,
  non_rational_op = 6,
  exponent_too_large = 7,
  non_finite_output = 8,
  invalid_program = 9,
};

const char* math_ir_status_name(math_ir_status st) noexcept;

struct math_ir_int64_result {
  math_ir_status status{math_ir_status::ok};
  std::vector<std::int64_t> values;
  std::string message;
};

struct math_ir_rational_result {
  math_ir_status status{math_ir_status::ok};
  std::vector<rational> values;
  std::string message;
};

struct math_ir_double_result {
  math_ir_status status{math_ir_status::ok};
  std::vector<double> values;
  std::string message;
};

/** Lower one or more `ax::sym::expr` outputs into a deduplicated, topologically
    ordered `math_ir_program` with exact common-subexpression elimination. */
math_ir_program lower_to_math_ir(
    const std::vector<expr>& outputs,
    const std::vector<std::string>& input_vars);

/** Lower raw syntactic mathematical expressions WITHOUT algebraic expansion or
    pole cancellation (preserving repeated squaring `t1=x*x; t2=t1*t1` and raw
    division `(x^2 - 1)/(x - 1)` poles while still deduplicating identical
    syntactic subexpressions across outputs). */
math_ir_program lower_raw_strings_to_math_ir(
    const std::vector<std::string>& raw_outputs,
    const std::vector<std::string>& input_vars);

/** Reconstruct `ax::sym::expr` handles from a `math_ir_program`. */
std::vector<expr> math_ir_to_exprs(const math_ir_program& prog);

/** Human-readable SSA instruction listing (`t0 = INPUT(0) # x`, ...). */
std::string math_ir_to_text(const math_ir_program& prog);

/** Deterministic self-contained `AXIR` binary container serialization
    (header + input var table + instructions + output table + IEEE CRC-32). */
std::string serialize_math_ir(const math_ir_program& prog);

/** Deserialize and CRC-verify an `AXIR` binary container; throws
    `std::invalid_argument` on malformed magic, bounds, or CRC mismatch. */
math_ir_program deserialize_math_ir(const std::string& blob);

/** Contract 1: Checked 64-bit integer evaluation (fail-closed on overflow,
    non-integer constants, division with remainder/poles, or transcendentals). */
math_ir_int64_result eval_math_ir_int64(
    const math_ir_program& prog,
    const std::vector<std::int64_t>& inputs,
    std::size_t max_ops = 100000);

/** Contract 2: Exact arbitrary-precision `ax::rational` evaluation (fail-closed
    on zero denominators, transcendentals, or bit-growth > `max_num_bits`). */
math_ir_rational_result eval_math_ir_rational(
    const math_ir_program& prog,
    const std::vector<rational>& inputs,
    std::size_t max_ops = 100000,
    std::size_t max_decimal_digits = 20000);

/** Contract 5: Deterministic IEEE-754 binary64 evaluation on a single point
    (fail-closed on division by zero, `log(<=0)`, `sqrt(<0)`, or `NaN`/`Inf`). */
math_ir_double_result eval_math_ir_double(
    const math_ir_program& prog,
    const std::vector<double>& inputs,
    std::size_t max_ops = 100000);

/** Batch IEEE-754 binary64 evaluation over `n_rows` points (`inputs_flat` has
    length `n_rows * d_in`, row-major); returns `n_rows * d_out` flat outputs if
    every point succeeds, or stops at the first domain/pole error. */
math_ir_double_result eval_math_ir_double_batch(
    const math_ir_program& prog,
    const std::vector<double>& inputs_flat,
    std::size_t n_rows,
    std::size_t max_ops_per_row = 100000);

struct domain_equivalence_report {
  /// "EXACT_IDENTITY" | "CONDITIONAL_IDENTITY" | "NOT_EQUIVALENT" | "UNRESOLVED"
  std::string classification;
  std::vector<std::string> lhs_domain_conditions;
  std::vector<std::string> rhs_domain_conditions;
  std::vector<std::string> extra_conditions_required;
  std::map<std::string, double> witness_point;
  double witness_abs_diff{0.0};
};

/** Classify functional equivalence of two raw expression strings over `vars`,
    separating unconditional algebraic identities (`(x + y)^2 == x^2 + 2*x*y + y^2`)
    from domain-restricted identities (`(x^2 - 1)/(x - 1) == x + 1` conditioned on
    `den(x - 1) != 0`, `(sqrt(x))^2 == x` conditioned on `sqrt_arg(x) >= 0`),
    confirmed counterexample witnesses (`NOT_EQUIVALENT`), and uninterpreted
    transcendental identities (`UNRESOLVED`). */
domain_equivalence_report classify_functional_equivalence(
    const std::string& raw_lhs,
    const std::string& raw_rhs,
    const std::vector<std::string>& vars);

}  // namespace ax::sym
