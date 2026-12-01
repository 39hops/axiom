#pragma once
/** @file search.hpp Derivation-search chassis (Phase C task 2).

    Port of llmopt/search/derivation.py: State, successors (rule moves
    targeting one carrier node + whole-expression algebra moves), native
    three-valued verify_edge, beam_search with the full hook surface, and
    the replay_verify soundness boundary.

    Differences kept deliberately (docs/plans/2026-07-18-phase-c-solver.md):
    no signal timeboxes (native rules are deterministic; external bridge
    rules keep Python-side walls), verify_p defaults to 1 (native oracle is
    cheap), and verification is three-valued — UNDECIDED rejects the edge
    unless an external equivalence slot decides it (absent slot = reject:
    conservative-sound). */
#include <ax/sym/expr.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace ax::search {

using sym::expr;

// ------------------------------------------------------------------ state

struct state {
  expr e;
  int plies = 0;
  std::vector<std::string> history;  // bare rule names (llmopt contract)
};

/** No unsolved carriers (Integral/Derivative/Subs) anywhere. */
bool is_solved(const expr& e);
inline bool is_solved(const state& s) { return is_solved(s.e); }

/** Count of unsolved carrier atoms. */
int unsolved_count(const expr& e);

/** Hand-crafted evaluation v0, sympy-number-exact:
    100*unsolved + count_ops + 0.1*plies. Lower is better. */
double hce(const state& s);

// ------------------------------------------------------------------ rules

/** A rule maps one carrier node to candidate rewrites (empty = no fire).
    Pure functions of the node; memoized per (rule, node) by successors. */
using rule_fn = std::function<std::vector<expr>(const expr& node)>;
using rule = std::pair<std::string, rule_fn>;

/** Whole-expression algebra move (nullopt = no change / not applicable). */
using algebra_fn = std::function<std::optional<expr>(const expr&)>;
using algebra_move = std::pair<std::string, algebra_fn>;

/** External slots (bridge-gated): sympy-side fallback rules and the
    UNDECIDED-equivalence decider for the hybrid config. All optional;
    absence costs coverage, never soundness. */
struct external_slots {
  /** Bridge-served Integral rules. Convention with llmopt: the sympy
      leaf-closer registers here under the name "i_heurisch" (op-capped,
      timeboxed, diff-verified Python-side); the C++ engine treats it as
      any other rule — fires memoized, children verified, absence = pure
      native. */
  std::vector<rule> int_rules;
  std::vector<algebra_move> algebra;  // e.g. factor/trigsimp
  /** Decide an UNDECIDED edge: return true iff externally verified
      equivalent. Absent -> UNDECIDED rejects. */
  std::function<bool(const expr& parent, const expr& child)> equivalence;
};

/** The rule tables (filled by tranches C3-C5; C2 ships the chassis and
    a starter set used by its tests). */
struct rule_set {
  std::vector<rule> core;      // Derivative-node rules
  std::vector<rule> macros;    // promoted macros (d_const_factor, ...)
  std::vector<rule> integral;  // Integral-node rules
  std::vector<algebra_move> algebra;
  external_slots external;
  /** Unique identity per rule_set instance so thread-local rule_cache never
      cross-contaminates distinct rule sets or same-name rules with different
      implementations. */
  std::uint64_t cache_id = next_cache_id();

  static std::uint64_t next_cache_id() {
    static std::atomic<std::uint64_t> counter{1};
    return counter.fetch_add(1, std::memory_order_relaxed);
  }
  rule_set() = default;
  rule_set(const rule_set& o)
      : core(o.core),
        macros(o.macros),
        integral(o.integral),
        algebra(o.algebra),
        external(o.external),
        cache_id(next_cache_id()) {}
  rule_set& operator=(const rule_set& o) {
    if (this != &o) {
      core = o.core;
      macros = o.macros;
      integral = o.integral;
      algebra = o.algebra;
      external = o.external;
      cache_id = next_cache_id();
    }
    return *this;
  }
  rule_set(rule_set&&) noexcept = default;
  rule_set& operator=(rule_set&&) noexcept = default;
};

/** The default native rule set (grows with tranches). */
const rule_set& default_rules();

// ------------------------------------------------------------- verification

/** Back-substitute solved Subs carriers (the subs_eval algebra move). */
expr subs_eval_pass(const expr& e);

/** Resolve Derivative carriers natively (repeated diff per limit) and
    solved Subs carriers; Integrals stay unevaluated — the exact analogue
    of sympy doit(integrals=False). */
expr doit_no_integrals(const expr& e);

/** Oracle check that a move preserves value. Integral edges verify
    modulo an additive constant by differentiating the difference per
    free symbol; Derivative edges resolve carriers then require
    equivalence. Three-valued: only a structural/witness-clean EQUIVALENT
    accepts; NOT_EQUIVALENT and UNDECIDED reject (external.equivalence,
    when present, may decide UNDECIDED). */
bool verify_edge(const expr& parent, const expr& child,
                 const external_slots& ext);

/** Running count of verify_edge size-gate rejections (thread-local).
    The gate reads per-root deltas so the size-gate's coverage cost is a
    measured ledger column, never an assumption. */
long long verify_size_reject_count();

// -------------------------------------------------------------- successors

struct successor_options {
  bool use_macros = false;
  /** Hard wall for this expansion: checked between rule fires (rules are
      finite, so between-fire checks bound the wall without preemption).
      Expired -> return the children found so far. */
  std::optional<std::chrono::steady_clock::time_point> deadline;
  double verify_p = 1.0;  // deterministic sampling in the child key
  const std::vector<std::string>* only_rules = nullptr;
  std::function<bool(const std::string& rule_name)> move_filter;
};

/** Legal, non-identity, verified successor states (bare-name labels). */
std::vector<std::pair<std::string, state>> successors(
    const state& s, const rule_set& rules, const successor_options& opt = {});

// ------------------------------------------------------------------- beam

struct search_result {
  bool solved = false;
  state best;
  long long nodes = 0;
  bool corrupted = false;  // sampled-mode winning path failed full replay
  bool deadline_expired = false;  // the wall, not the search, ended this
};

struct beam_options {
  int width = 8;
  /** Per-search wall, forwarded to successors and checked per ply. */
  std::optional<std::chrono::steady_clock::time_point> deadline;
  int max_plies = 12;
  std::optional<long long> max_nodes;
  bool use_macros = false;
  double verify_p = 1.0;
  std::function<double(const state&)> eval_fn;  // default hce
  /** Reorder (and optionally truncate via propose_k) the children. */
  std::function<std::vector<std::pair<std::string, state>>(
      const state&, std::vector<std::pair<std::string, state>>)>
      proposer;
  std::optional<int> propose_k;  // never guillotines a solved kid
  std::function<bool(const state&)> state_filter;  // false = prune
  std::function<bool(int ply, const std::vector<state>& beam,
                     long long nodes)>
      ply_hook;  // true = abort (regret gate)
  std::vector<state>* trace = nullptr;
};

/** Re-verify a winning path (bare names, backtracking over same-name
    siblings) with verify_p = 1. The soundness boundary. */
bool replay_verify(
    const expr& root, const std::vector<std::string>& history,
    const rule_set& rules,
    std::optional<std::chrono::steady_clock::time_point> deadline = {});

search_result beam_search(const expr& root, const rule_set& rules,
                          const beam_options& opt = {});

// ----------------------------------------------- Phase D: chain emission

/** replay_verify's walk, returning the full state sequence root..answer
    (history.size() + 1 states) instead of a bool; nullopt when the
    history does not replay (same-label backtracking, verify_p = 1). */
std::optional<std::vector<state>> replay_chain(
    const expr& root, const std::vector<std::string>& history,
    const rule_set& rules,
    std::optional<std::chrono::steady_clock::time_point> deadline = {});

/** Farm-row annotation (llmopt expert_iter_steps.py annotate): hints =
    names of integral rules that fire on the largest Integral node of
    cur (count_ops-largest, registry order); think = the fired ansatz
    rule's verbalized derivation (i_linear_basis / i_sqrt_basis only),
    matching llmopt's _trace message conventions byte-for-byte. */
struct annotation {
  std::vector<std::string> hints;
  std::optional<std::string> think;
};
annotation annotate(const expr& cur, const rule_set& rules,
                    const std::string& fired_rule = {});

// ------------------------------------------- Arc 3: persistent fire-mask

/** Persistent (rule, node) NO-FIRE memo ("magic math boards" rung 1).
    Records rules that produced zero rewrites on a node, keyed by a
    stable structural hash (FNV-1a over sstr), and skips re-firing them
    in later runs. Proposal-side only: a hit suppresses a known-empty
    fire; positives are never cached across runs, and verify_edge still
    guards every emitted child — a stale mask (guarded further by the
    rule-set fingerprint) can cost coverage, never soundness. All
    functions are process-global and thread-safe. */
void fire_mask_enable(const rule_set& rules);  // arm for this rule set
/** Drop the in-memory per-(rule,node) memo on the calling thread's next
    successors() call (tests; the persistent mask sits below it). */
void successors_cache_clear();
void fire_mask_reset();                        // disarm and clear
bool fire_mask_load(const std::string& path, const rule_set& rules);
bool fire_mask_save(const std::string& path);
std::size_t fire_mask_size();
std::size_t fire_mask_hits();
/** successors() integration: returns true when (rule, node) is a known
    no-fire; records observed no-fires when armed. */
bool fire_mask_check(const std::string& rule_name, const expr& node);
void fire_mask_record(const std::string& rule_name, const expr& node);

/** Thread-local verbalized-derivation slot for ansatz rules (the
    DERIV_TRACE analogue; no global mutable state). Armed by annotate()
    around a re-fire of the ansatz rule. */
void deriv_trace_arm();
std::optional<std::string> deriv_trace_take();
void deriv_trace_push(const std::string& msg);

// ----------------------------------------------------------------- engine

/** Rule-bigram prior (llmopt's zero-NN 316/360 brain). Loaded from the
    TSV export (U	name	count / B	prev	next	count rows). */
struct markov_prior {
  std::map<std::string, long long> unigram;
  std::map<std::string, std::map<std::string, long long>> bigram;

  static markov_prior load_tsv(const std::string& path);
  double median_unigram() const;
  /** The proposer's scoring convention as a standalone value: seen ->
      0.01*unigram[rule] (+ bigram[prev][rule] when prev seen), unseen
      rule -> 0.5*median unigram (the measured trial-mass rule). */
  double score(const std::string& rule_name, const std::string& prev,
               double med) const;
  /** Children reranker: bigram[prev][rule] + 0.01*unigram[rule];
      unseen rules get 0.5*median trial mass (the measured rule). */
  std::function<std::vector<std::pair<std::string, state>>(
      const state&, std::vector<std::pair<std::string, state>>)>
  proposer() const;
};

/** The measured-best native configuration: markov3 @ width 3, 24 plies,
    macros on, verify_p = 1. */
search_result solve(
    const expr& root, const rule_set& rules, const markov_prior& prior,
    long long budget = 200,
    std::optional<std::chrono::steady_clock::time_point> deadline = {});

}  // namespace ax::search
