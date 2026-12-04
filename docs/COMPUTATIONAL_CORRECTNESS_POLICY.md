# Computational Correctness & Exactness Policy (`axiom`)

This document defines the binding computational correctness, numerical precision, determinism, and verification contracts for `axiom`. Every mathematical kernel, symbolic manipulation rule, oracle, numerical solver, and lossless serializer in `axiom` is governed by an explicit guarantee class below.

---

## 1. Seven-Concept Taxonomy (Never Conflated)

All design notes, docstrings, and test suites MUST distinguish seven distinct mathematical and computational properties:

1. **Arithmetic Exactness:** Every intermediate and final value equals the true mathematical value in an exact algebraic structure ($\mathbb{Z}$, $\mathbb{Q}$, $\mathbb{Z}/m\mathbb{Z}$, or $\mathbb{Q}[x]$) with zero rounding error (e.g., `ax::bigint`, `ax::rational`, `ax::sym::poly`, 32-bit integer arithmetic coding in `ax::marc`).
2. **Deterministic Reproducibility:** Identical inputs, platform-independent seeds (`ax::pyrand`), and thread counts ($t = 1$ vs $t = N$) produce bit-identical or value-identical outputs across runs. *Determinism does NOT imply accuracy* (a deterministic `float32` normal-equations solver can deterministically return 100% relative error on an ill-conditioned system).
3. **Floating-Point Rounding Error:** Representation and operation rounding introduced by finite-precision IEEE-754 formats (`binary16`, `bfloat16`, `binary32`, `binary64`), including overflow to $\pm\infty$, underflow to subnormals/zero, catastrophic cancellation ($a - b$ when $a \approx b$), and non-associative summation order.
4. **Mathematical Approximation Error (Truncation / Discretization Error):** Error inherent to replacing an infinite-dimensional or continuous operator by a finite algorithm (e.g., Taylor/Laurent series truncation $O(x^N)$, Gauss-Kronrod quadrature, Dormand-Prince RK5(4) step error, truncated Newton iterations), which persists even in exact rational arithmetic.
5. **Statistical Uncertainty:** Finite-sample variance, censoring bias, and multiple-hypothesis look-elsewhere inflation when estimating population quantities from sampled inputs, trajectories, or seeds.
6. **Algorithmic Correctness:** Termination, domain soundness, invariant preservation, and absence of undefined behavior (signed overflow, strict-weak-ordering violations on `NaN`, out-of-bounds memory access) on all admissible inputs.
7. **Formal Mathematical Verification:** Machine-checked proof in an independent trusted kernel (`Lean 4` kernel via `ax::sym::to_lean`) with explicit hypotheses and zero unverified axioms (`sorry`-free). **Higher floating-point precision (`float64`, `long double`, or multi-hundred-bit software floats) is NEVER classified as formal exactness.**

---

## 2. Five Guarantee Tiers for `axiom` Subsystems

Every computational path that feeds downstream mathematical decisions, certificates, archives, or measurements MUST declare and uphold one of five guarantee tiers:

| Tier | Label | Contract & Failure Semantics | Canonical `axiom` Examples |
| :--- | :--- | :--- | :--- |
| **Tier 1** | `Exact` | Exact integer, rational, modular, polynomial, or bijective bitstream arithmetic. Overflow beyond fixed-width machine words MUST either promote to `ax::bigint` or throw an explicit exception (`std::overflow_error` / `ok = false`); silent wraparound is forbidden. | `ax::bigint`, `ax::rational`, `ax::sym::poly` (`divmod`, `gcd`, Horowitz-Ostrogradsky reduction, resolvent factorization), `ax::rns` (held-out prime verified CRT), `ax::marc` / `MARB` |
| **Tier 2** | `Formally Bounded` | Outward-rounded interval arithmetic (`ax::dyi` `[lo, hi] * 2^e`) or symbolic decision procedures whose positive/negative answers carry a sound mathematical invariant, returning `verdict::undecided` whenever interval straddling, domain restrictions, or budget limits prevent certainty. | `ax::dyi` dyadic shadow intervals, `ax::sym::equivalent` / `equivalent_mod_const`, `ax::search::verify_edge`, `ax::sym::to_lean` + Lean 4 kernel |
| **Tier 3** | `Empirically Validated Approximation` | IEEE-754 `double` numerical routines with explicit convergence flags (`converged`), scale-aware tolerances, non-finite (`NaN`/`Inf`) guards, and overflow-safe scaling. Never accepted as sole proof of a symbolic identity. | `ax::la` (scaled Householder QR, pivoted LU, Cholesky), `ax::num` (`bisect`, `brent`, `newton`, `gk15`, `integrate_ts`, `solve_ivp`), `ax::st` (`moments`, `quantile`) |
| **Tier 4** | `Heuristic` | Proposal generators, beam-ordering scores (`hce`), and incomplete fast pre-screens. Allowed to miss coverage; **forbidden** from bypassing downstream Tier 1/2 verification. | `ax::search` proposal rules (`rules*.cpp` prior to `verify_edge`), `MARC` Mode 5 predictors (prior to exact residual encoding) |
| **Tier 5** | `Unresolved` | Any computation where conditioning, interval straddling, branch cuts, zero sample points, or work-budget expiry prevents a sound decision. Must surface explicitly as `verdict::undecided`, `std::nullopt`, or `converged = false`. | Budget-expired `verify_edge` (fails closed), `dyi::sign() == 2` (straddles zero) |

---

## 3. Mandatory Engineering Rules

### 3.1 Three-Valued Symbolic & Equivalence Oracles (`EQUIVALENT` / `NOT_EQUIVALENT` / `UNDECIDED`)
- Symbolic equivalence (`ax::sym::equivalent`, `ax::sym::equivalent_mod_const`) MUST remain three-valued.
- **Zero-sample / non-finite silent acceptance is forbidden:** Any numerical spot check (`integrate.cpp:verify`, `oracle.cpp`) MUST require a minimum count of finite, domain-valid evaluations AND must never return `true` merely because zero sample points were real-evaluable (`checked == 0`). Symbolic canonicalization (`equivalent_mod_const`) takes priority over floating-point sampling.
- **Exact algebraic predicates over `double` proxies:** Sign and zero tests on exact rational/radical quantities (e.g., discriminant or biquadratic root classification in `solve.cpp`) MUST inspect exact symbolic/rational structure before falling back to `double` evaluation.

### 3.2 Overflow, Underflow, Cancellation, and `NaN` Hygiene
- **Sign-change brackets (`ax::num::bisect`, `ax::num::brent`):** Never test opposite signs via `fa * fb > 0.0` (which underflows to `0.0` for `|fa|, |fb| < 1e-162` and evaluates `false` on `NaN`). Always validate `std::isfinite(fa) && std::isfinite(fb)` first and compare `(fa > 0.0) == (fb > 0.0)`. Compute midpoints via `a + 0.5 * (b - a)` rather than `0.5 * (a + b)` to avoid overflow near `DBL_MAX`.
- **Scaled Euclidean norms (`ax::la::decomp`):** Householder reflector norms and vector norms MUST scale by the maximum absolute entry (`col_max`) or `std::hypot` so columns with magnitudes $> 10^{155}$ or $< 10^{-155}$ neither overflow nor underflow to zero.
- **Strict-weak-ordering safety (`ax::st`):** Never pass unvalidated `double` spans containing `NaN` to `std::sort` (undefined behavior in C++). Validate `std::isfinite` on all statistical inputs and clamp unit-diagonal correlation entries against rounding drift outside `[-1.0, 1.0]`.
- **Polynomial content normalization (`ax::sym::poly`):** Clear rational denominators AND divide out the exact `bigint` greatest common divisor of all numerator coefficients before converting leading/trailing coefficients to fixed-width integers in `rational_roots()`.

### 3.3 Determinism, Threading, and Resource Bounds
- **Thread-count invariance:** Parallel algorithms (`ax::marc` `MARB` streaming encoder/decoder) MUST produce **byte-for-byte identical outputs** at `--threads 1` and `--threads N` (`N > 1`). Shared dictionaries, content-defined chunk cutpoints, and canonical deduplication slots MUST be assigned in deterministic stream order independent of worker scheduling.
- **Hash-table determinism:** Never let pointer addresses or nondeterministic iteration order over `std::unordered_map` determine serialized output order or search successor priority without an explicit canonical tie-breaker.
- **Cooperative budgets & adversarial input caps:** Symbolic expansion/canonicalization must poll `ax::sym::check_work_budget()`, and binary decoders (`MARC` / `MARB`) must enforce `max_output_bytes`, `max_trie_nodes`, `max_index_entries`, and IEEE 802.3 CRC-32 checks before trusting untrusted archive headers.
- **STL-only runtime:** `axiom`'s C++23 core library maintains zero external runtime dependencies beyond the C++23 standard library.
