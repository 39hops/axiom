/** pybind11 module `axiom_sym` — llmopt's native oracle bridge.

    API (per llmopt docs/superpowers/specs/2026-07-18-axiom-backend.md):
    parse_sstr, diff, canonical, equivalent, equivalent_mod_const.

    Thread safety: expr handles are immutable and the hash-cons pool is
    mutex-guarded; the module holds no state of its own. Every function
    releases the GIL for the C++ work, so llmopt worker threads verify in
    parallel. Verdicts are the protocol strings EQUIVALENT /
    NOT_EQUIVALENT / UNDECIDED; parse failures raise ValueError. */
#include <pybind11/pybind11.h>

#include <ax_provenance.hpp>

#include <ax/nn/exact.hpp>
#include <ax/par/pool.hpp>
#include <ax/pyrand/pyrand.hpp>
#include <ax/sym/count_ops.hpp>
#include <ax/sym/math_ir.hpp>
#include <ax/search/action.hpp>
#include <ax/search/inverse.hpp>
#include <ax/search/search.hpp>
#include <ax/sym/calc.hpp>
#include <ax/sym/expr.hpp>
#include <ax/sym/integrate.hpp>
#include <ax/sym/jsonl.hpp>
#include <ax/sym/oracle.hpp>
#include <ax/sym/parse.hpp>
#include <ax/sym/print.hpp>
#include <ax/sym/print_lean.hpp>
#include <ax/sym/risch.hpp>

#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
namespace sym = ax::sym;

namespace {

/** axiom's printer spells pow `^`; sympy needs `**`. */
std::string to_sstr(const sym::expr& e) {
  std::string s = sym::to_string(e);
  std::string out;
  out.reserve(s.size());
  for (const char c : s) {
    if (c == '^')
      out += "**";
    else
      out += c;
  }
  return out;
}

const char* verdict_name(sym::verdict v) {
  switch (v) {
    case sym::verdict::equivalent: return "EQUIVALENT";
    case sym::verdict::not_equivalent: return "NOT_EQUIVALENT";
    case sym::verdict::undecided: return "UNDECIDED";
  }
  return "UNDECIDED";
}

sym::expr var_of(const std::string& name) { return sym::expr::symbol(name); }

}  // namespace

PYBIND11_MODULE(axiom_sym, m) {
  m.doc() =
      "axiom CAS bridge for llmopt. Full surface is the INTERFACE "
      "tuple (parse/diff/canonical/equivalence, verify_edge, "
      "dead_mask/dead_reason, predecessors/successors/successors_dist, "
      "solve/solve_batch, emit_chain, frontier_eval, gate_battery, "
      "PyRand, count_ops, replay_verify/verify_size_reject_count, "
      "LeanCert/to_lean/sidecar_line — 23 names); "
      "version-assert on INTERFACE_VERSION, provenance in GIT_SHA/"
      "BUILD_TIME. Verdicts are strings; UNDECIDED means fall back to "
      "sympy, never treat as valid.";

  py::class_<sym::expr>(m, "Expr")
      .def("__str__", &to_sstr)
      .def("__repr__",
           [](const sym::expr& e) { return "Expr(" + to_sstr(e) + ")"; })
      .def(
          "same",
          [](const sym::expr& a, const sym::expr& b) { return a.same(b); },
          py::call_guard<py::gil_scoped_release>(),
          "Structural (hash-cons pointer) equality.");

  m.def(
      "parse_sstr",
      [](const std::string& src) {
        try {
          return sym::parse(src);
        } catch (const sym::parse_error& e) {
          // std::invalid_argument -> ValueError; safe to throw with the
          // GIL released (pybind11 translates after re-acquiring it).
          throw std::invalid_argument(e.what());
        }
      },
      py::arg("src"), py::call_guard<py::gil_scoped_release>(),
      "Parse sympy sstr text; raises ValueError on malformed or "
      "unrepresentable input (oo, zoo, nan, I, unknown functions).");

  m.def(
      "diff",
      [](const sym::expr& e, const std::string& var) {
        return sym::diff(e, var_of(var));
      },
      py::arg("expr"), py::arg("var"),
      py::call_guard<py::gil_scoped_release>(),
      "Symbolic derivative d expr / d var.");

  m.def(
      "canonical",
      [](const sym::expr& e, const std::string& var) {
        return sym::canonical(e, var_of(var));
      },
      py::arg("expr"), py::arg("var"),
      py::call_guard<py::gil_scoped_release>(),
      "Canonical form used for equivalence checking.");

  m.def(
      "equivalent",
      [](const sym::expr& a, const sym::expr& b, const std::string& var) {
        return verdict_name(sym::equivalent(a, b, var_of(var)));
      },
      py::arg("lhs"), py::arg("rhs"), py::arg("var"),
      py::call_guard<py::gil_scoped_release>(),
      "Three-valued equivalence: 'EQUIVALENT' | 'NOT_EQUIVALENT' | "
      "'UNDECIDED'.");

  m.def(
      "equivalent_mod_const",
      [](const sym::expr& candidate, const sym::expr& integrand,
         const std::string& var) {
        return verdict_name(
            sym::equivalent_mod_const(candidate, integrand, var_of(var)));
      },
      py::arg("candidate"), py::arg("integrand"), py::arg("var"),
      py::call_guard<py::gil_scoped_release>(),
      "Antiderivative check by differentiation: is d candidate/d var "
      "equivalent to integrand?");

  m.def(
      "verify_antiderivative",
      [](const sym::expr& integrand, const sym::expr& candidate,
         const std::string& var) {
        return verdict_name(
            sym::verify_antiderivative(integrand, candidate, var_of(var)));
      },
      py::arg("integrand"), py::arg("candidate"), py::arg("var") = "x",
      py::call_guard<py::gil_scoped_release>(),
      "Three-valued symbolic antiderivative certification "
      "('EQUIVALENT' | 'NOT_EQUIVALENT' | 'UNDECIDED') with work budget; "
      "never certifies EQUIVALENT from floating-point sample evaluation.");

  m.def(
      "integrate",
      [](const sym::expr& integrand, const std::string& var) {
        return sym::integrate(integrand, var_of(var));
      },
      py::arg("integrand"), py::arg("var") = "x",
      py::call_guard<py::gil_scoped_release>(),
      "Certified symbolic antiderivative (None when undecided or non-elementary).");

  m.def(
      "integrate_rational",
      [](const sym::expr& integrand, const std::string& var) {
        return sym::integrate_rational(integrand, var_of(var));
      },
      py::arg("integrand"), py::arg("var") = "x",
      py::call_guard<py::gil_scoped_release>(),
      "Certified univariate rational integration over Q(x) (Hermite + "
      "Rothstein-Trager + quadratic/quartic splitting).");

  m.def(
      "integrate_rational_complete",
      [](const sym::expr& integrand, const std::string& var) {
        return sym::integrate_rational_complete(integrand, var_of(var));
      },
      py::arg("integrand"), py::arg("var") = "x",
      py::call_guard<py::gil_scoped_release>(),
      "Complete certified univariate rational integration over Q(x) including "
      "exact Lazard-Rioboo-Trager algebraic RootSum terms.");

  m.def(
      "integrate_complete",
      [](const sym::expr& integrand, const std::string& var) {
        return sym::integrate_complete(integrand, var_of(var));
      },
      py::arg("integrand"), py::arg("var") = "x",
      py::call_guard<py::gil_scoped_release>(),
      "Complete certified mixed elementary + algebraic RootSum integration "
      "over Q(x) (rational + log + RootSum + exp + sin/cos + u-sub + IBP).");

  m.def(
      "verify_edge",
      [](const sym::expr& parent, const sym::expr& child) {
        return ax::search::verify_edge(
            parent, child, ax::search::default_rules().external);
      },
      py::arg("parent"), py::arg("child"),
      py::call_guard<py::gil_scoped_release>(),
      "The production edge oracle exactly as the search pays it "
      "(pure-native external slots: UNDECIDED rejects). True iff the "
      "move parent -> child is accepted. Exposed for the fuzz-the-"
      "oracle CI node (relay 2026-07-27-0 ask 2): a verifier bug would "
      "fossilize into persistent value-cache labels, so this exact "
      "gate is what must be fuzzed, not a reimplementation.");

  m.def(
      "dead_mask",
      [](const std::vector<sym::expr>& states) {
        return sym::dead_state_mask(states);
      },
      py::arg("states"), py::call_guard<py::gil_scoped_release>(),
      "Magic boards r2 batch API (S5 masks enumerated sets BEFORE "
      "scoring): list of states -> list of bools, mask[i] true iff "
      "states[i] is Risch-certified dead (non-elementary component "
      "that no value-preserving move can cancel). Conservative: "
      "undecided shapes are never masked. Pure exact arithmetic, no "
      "oracle calls; safe to batch large candidate sets.");

  m.def(
      "dead_reason",
      [](const sym::expr& state) { return sym::dead_state(state).reason; },
      py::arg("state"), py::call_guard<py::gil_scoped_release>(),
      "Certificate tag for a dead state ('' when not certified).");

  // ----------------------------------------------------------- solver
  // Hybrid-config entry: the native engine with llmopt's external slots
  // served as Python callables (llmopt/search/axiom_slots.py contract:
  // heurisch(node_sstr) -> list[str]; equivalence(lhs, rhs) -> verdict
  // string). The engine runs with the GIL released; slot invocations
  // re-acquire it. Slot failures are conservative: heurisch -> no
  // candidates, equivalence -> reject.
  m.def(
      "solve",
      [](const sym::expr& root, long long budget, int plies, int width,
         const std::string& prior_tsv, py::object heurisch,
         py::object equivalence, long long deadline_ms) {
        namespace se = ax::search;
        // Built (and destroyed) WITH the GIL held: rules captures Python
        // callables, and dropping a py::object without the GIL is UB. The
        // GIL is released only around beam_search; slot invocations
        // re-acquire it from inside.
        se::rule_set rules = se::default_rules();  // copy: slots per call
        // slot-fire telemetry (mass-targeted diet HEAVY/LIGHT signal)
        auto slot_fires = std::make_shared<std::atomic<long long>>(0);
        if (!heurisch.is_none()) {
          rules.external.int_rules.emplace_back(
              "i_heurisch",
              [heurisch, slot_fires](
                  const sym::expr& node) -> std::vector<sym::expr> {
                py::gil_scoped_acquire gil;
                std::vector<sym::expr> out;
                try {
                  const py::object res = heurisch(to_sstr(node));
                  for (const auto& item : res.cast<py::list>())
                    out.push_back(sym::parse(item.cast<std::string>()));
                } catch (...) {
                  out.clear();  // conservative: slot failure = no fire
                }
                if (!out.empty()) ++*slot_fires;
                return out;
              });
        }
        if (!equivalence.is_none()) {
          rules.external.equivalence =
              [equivalence](const sym::expr& a,
                            const sym::expr& b) -> bool {
            py::gil_scoped_acquire gil;
            try {
              return equivalence(to_sstr(a), to_sstr(b))
                         .cast<std::string>() == "EQUIVALENT";
            } catch (...) {
              return false;  // conservative: UNDECIDED stays rejected
            }
          };
        }
        se::beam_options opt;
        opt.width = width;
        opt.max_plies = plies;
        opt.max_nodes = budget;
        opt.use_macros = true;
        std::optional<se::markov_prior> prior;
        if (!prior_tsv.empty()) {
          prior = se::markov_prior::load_tsv(prior_tsv);
          opt.proposer = prior->proposer();
          opt.propose_k = 3;
        }
        if (deadline_ms > 0)
          opt.deadline = std::chrono::steady_clock::now() +
                         std::chrono::milliseconds(deadline_ms);
        se::search_result res{false, se::state{root}, 0};
        {
          py::gil_scoped_release run_without_gil;
          res = se::beam_search(root, rules, opt);
        }
        py::dict out;
        out["solved"] = res.solved;
        if (res.solved)
          out["answer"] = to_sstr(res.best.e);
        else
          out["answer"] = py::none();
        out["history"] = res.best.history;
        out["nodes"] = res.nodes;
        out["expired"] = res.deadline_expired;
        long long decisive = 0;
        if (res.solved)
          for (const auto& h : res.best.history)
            if (h.rfind("i_heurisch", 0) == 0) ++decisive;
        out["slot_fires"] = slot_fires->load();
        out["slot_decisive"] = decisive;
        return out;
      },
      py::arg("root"), py::arg("budget") = 200, py::arg("plies") = 24,
      py::arg("width") = 3, py::arg("prior_tsv") = std::string(),
      py::arg("heurisch") = py::none(),
      py::arg("equivalence") = py::none(), py::arg("deadline_ms") = 20000,
      "Run the native derivation engine on Integral(f, x) with optional "
      "bridge slots (llmopt axiom_slots contract). Returns {solved, "
      "answer, history, nodes, expired}. Every emitted answer passed "
      "edge-level verification (verify_p=1).");

  // ----------------------------------------------------- chain emission
  // Phase D over the bridge: solve, then replay the winning chain and
  // annotate every step, returning farm-shard rows. With slots supplied
  // the hybrid-solved roots emit too — external rules appear in chain
  // labels and in each row's hints, exactly as in llmopt's own farm.
  m.def(
      "emit_chain",
      [](const sym::expr& root, int level, long long budget, int plies,
         int width, const std::string& prior_tsv, py::object heurisch,
         py::object equivalence, long long deadline_ms) {
        namespace se = ax::search;
        se::rule_set rules = se::default_rules();
        auto slot_fires = std::make_shared<std::atomic<long long>>(0);
        if (!heurisch.is_none()) {
          rules.external.int_rules.emplace_back(
              "i_heurisch",
              [heurisch, slot_fires](
                  const sym::expr& node) -> std::vector<sym::expr> {
                py::gil_scoped_acquire gil;
                std::vector<sym::expr> out;
                try {
                  const py::object res = heurisch(to_sstr(node));
                  for (const auto& item : res.cast<py::list>())
                    out.push_back(sym::parse(item.cast<std::string>()));
                } catch (...) {
                  out.clear();
                }
                if (!out.empty()) ++*slot_fires;
                return out;
              });
        }
        if (!equivalence.is_none()) {
          rules.external.equivalence =
              [equivalence](const sym::expr& a, const sym::expr& b) -> bool {
            py::gil_scoped_acquire gil;
            try {
              return equivalence(to_sstr(a), to_sstr(b))
                         .cast<std::string>() == "EQUIVALENT";
            } catch (...) {
              return false;
            }
          };
        }
        se::beam_options opt;
        opt.width = width;
        opt.max_plies = plies;
        opt.max_nodes = budget;
        opt.use_macros = true;
        std::optional<se::markov_prior> prior;
        if (!prior_tsv.empty()) {
          prior = se::markov_prior::load_tsv(prior_tsv);
          opt.proposer = prior->proposer();
          opt.propose_k = 3;
        }
        if (deadline_ms > 0)
          opt.deadline = std::chrono::steady_clock::now() +
                         std::chrono::milliseconds(deadline_ms);
        // rows built without the GIL; each is (cur, nxt, source, hints,
        // think-or-empty, think_present) so no py:: object is created
        // while the GIL is released.
        struct row {
          std::string cur, nxt, source, think;
          std::vector<std::string> hints;
          bool has_think = false;
        };
        std::vector<row> rows;
        long long dropped = 0, decisive_steps = 0;
        bool solved = false, replay_ok = true;
        {
          py::gil_scoped_release run_without_gil;
          const auto res = se::beam_search(root, rules, opt);
          solved = res.solved;
          if (res.solved) {
            const auto chain =
                se::replay_chain(root, res.best.history, rules);
            if (!chain) {
              replay_ok = false;
            } else {
              const char* source = res.best.history.size() == 1
                                       ? "axiom-oneply"
                                       : "axiom-chain";
              for (const auto& h : res.best.history)
                if (h.rfind("i_heurisch", 0) == 0) ++decisive_steps;
              for (std::size_t i = 0; i + 1 < chain->size(); ++i) {
                const sym::expr& cur = (*chain)[i].e;
                const sym::expr& nxt = (*chain)[i + 1].e;
                if (!se::verify_edge(cur, nxt, rules.external)) {
                  ++dropped;
                  continue;
                }
                const std::string& label = res.best.history[i];
                const auto ann = se::annotate(
                    cur, rules, label.substr(0, label.find('@')));
                row r;
                r.cur = to_sstr(cur);
                r.nxt = to_sstr(nxt);
                r.source = source;
                r.hints = ann.hints;
                r.has_think = ann.think.has_value();
                if (ann.think) r.think = *ann.think;
                rows.push_back(std::move(r));
              }
            }
          }
        }
        py::list out_rows;
        for (const row& r : rows) {
          py::dict d;
          d["cur"] = r.cur;
          d["nxt"] = r.nxt;
          d["level"] = level;
          d["source"] = r.source;
          d["hints"] = r.hints;
          d["think"] = r.has_think ? py::cast(r.think) : py::none();
          out_rows.append(d);
        }
        py::dict out;
        out["solved"] = solved;
        out["rows"] = out_rows;
        out["dropped_pairs"] = dropped;
        out["replay_ok"] = replay_ok;
        out["slot_fires"] = slot_fires->load();
        out["slot_decisive"] = decisive_steps;
        return out;
      },
      py::arg("root"), py::arg("level"), py::arg("budget") = 200,
      py::arg("plies") = 24, py::arg("width") = 3,
      py::arg("prior_tsv") = std::string(),
      py::arg("heurisch") = py::none(),
      py::arg("equivalence") = py::none(), py::arg("deadline_ms") = 20000,
      "Solve Integral(f, x) and emit the winning chain as farm-shard "
      "rows: {cur, nxt, level, source, hints, think} per llmopt's "
      "farm_v22 schema. Slots are the axiom_slots contract, so "
      "hybrid-solved roots emit too. Every pair is re-verified through "
      "verify_edge; rejected pairs are dropped and counted "
      "(dropped_pairs), never written. replay_ok=False means the "
      "winning history did not replay — the root is skipped, not "
      "guessed.");

  // ------------------------------------------- batch value-labeling
  m.def(
      "solve_batch",
      [](const std::vector<sym::expr>& states, long long budget, int plies,
         int width, const std::string& prior_tsv, long long deadline_ms,
         unsigned threads) {
        namespace se = ax::search;
        const se::rule_set& rules = se::default_rules();  // pure native
        std::optional<se::markov_prior> prior;
        if (!prior_tsv.empty()) prior = se::markov_prior::load_tsv(prior_tsv);
        std::vector<std::tuple<bool, int, long long, bool>> out(
            states.size());
        {
          // no Python callables anywhere below: release for the batch
          py::gil_scoped_release run_without_gil;
          ax::thread_pool pool(threads);
          std::vector<std::future<void>> futs;
          futs.reserve(states.size());
          for (std::size_t i = 0; i < states.size(); ++i)
            futs.push_back(pool.submit([&, i] {
              try {
                se::beam_options opt;
                opt.width = width;
                opt.max_plies = plies;
                opt.max_nodes = budget;
                opt.use_macros = true;
                if (prior) {
                  opt.proposer = prior->proposer();
                  opt.propose_k = 3;
                }
                if (deadline_ms > 0)
                  opt.deadline = std::chrono::steady_clock::now() +
                                 std::chrono::milliseconds(deadline_ms);
                const auto res = se::beam_search(states[i], rules, opt);
                out[i] = {res.solved, res.best.plies, res.nodes,
                          res.deadline_expired};
              } catch (const std::exception&) {
                // one bad state costs one label, never the batch;
                // a crash is censoring too, never a fact
                out[i] = {false, 0, 0, true};
              }
            }));
          for (auto& f : futs) f.get();
        }
        return out;
      },
      py::arg("states"), py::arg("budget") = 150, py::arg("plies") = 24,
      py::arg("width") = 3, py::arg("prior_tsv") = std::string(),
      py::arg("deadline_ms") = 8000, py::arg("threads") = 0,
      "Native batch value-labeling: [(solved, plies, nodes, expired)] "
      "per state, pool-parallel with the GIL released (threads=0 -> "
      "hardware concurrency). expired=True means the wall (or a crash) "
      "CENSORED the search — solved=False is then censoring, not a "
      "fact, and must never fossilize into a value cache (E4 "
      "amendment). PLY SEMANTICS: plies == len(history) == every "
      "accepted engine move, INCLUDING whole-expression algebra moves "
      "(cancel / expand / subs_eval); llmopt's carrier-rewrite count = "
      "plies minus those entries. Pure native rules, deterministic "
      "given (budget, plies, width, prior). PARITY FENCE: E4 FAILED — "
      "labels live under engine=axiom permanently for now; the two "
      "label families never mix.");

  m.def(
      "predecessors",
      [](const sym::expr& t, std::size_t max_candidates,
         long long deadline_ms, bool use_macros) {
        std::vector<std::pair<std::string, sym::expr>> rows;
        bool expired = false;
        {
          py::gil_scoped_release run_without_gil;
          ax::search::inverse_options opt;
          opt.max_candidates = max_candidates;
          opt.use_macros = use_macros;
          std::optional<std::chrono::steady_clock::time_point> deadline;
          if (deadline_ms > 0) {
            deadline = std::chrono::steady_clock::now() +
                       std::chrono::milliseconds(deadline_ms);
            opt.deadline = deadline;
          }
          for (auto& pr : ax::search::predecessors(
                   t, ax::search::default_rules(), opt))
            rows.emplace_back(pr.rule, pr.p);
          // censored != fact: conservative post-check, same as
          // successors — flags expired even if the set completed at
          // the wall.
          expired =
              deadline && std::chrono::steady_clock::now() > *deadline;
        }
        py::dict out;
        out["rows"] = py::cast(rows);
        out["expired"] = expired;
        return out;
      },
      py::arg("state"), py::arg("max_candidates") = 160,
      py::arg("deadline_ms") = 0, py::arg("use_macros") = true,
      "S7 inverse-move enumeration: {rows: [(rule, predecessor)], "
      "expired} with t in successors(predecessor), settled by the "
      "forward engine at verify_p=1 — every returned pair is an "
      "oracle-verified legal edge (gate: 98% true-predecessor "
      "containment, 12.3ms median). expired=True means the deadline_ms "
      "wall may have censored the set; censored != fact, never a "
      "silent partial. BREAKING at IV 6: was a bare list through IV 5.");

  // --------------------------- relay -9 ask 2: forward enumeration
  {
    // shared core: verified successor set + honest censoring flag
    auto enumerate = [](const sym::expr& state_e, bool use_macros,
                       long long deadline_ms) {
      namespace se = ax::search;
      se::successor_options sopt;
      sopt.use_macros = use_macros;
      sopt.verify_p = 1.0;  // every emission pays verify_edge in-engine
      std::optional<std::chrono::steady_clock::time_point> deadline;
      if (deadline_ms > 0) {
        deadline = std::chrono::steady_clock::now() +
                   std::chrono::milliseconds(deadline_ms);
        sopt.deadline = deadline;
      }
      auto kids =
          se::successors(se::state{state_e}, se::default_rules(), sopt);
      // Conservative censoring: the wall having passed by the end of
      // enumeration flags expired even if the set completed at the
      // wire — censored != fact, never a silent partial (E4 doctrine).
      const bool expired =
          deadline && std::chrono::steady_clock::now() > *deadline;
      return std::make_pair(std::move(kids), expired);
    };

    m.def(
        "successors",
        [enumerate](const sym::expr& state_e, bool use_macros,
                    long long deadline_ms) {
          std::vector<std::pair<std::string, sym::expr>> rows;
          bool expired = false;
          {
            py::gil_scoped_release run_without_gil;
            auto [kids, exp] = enumerate(state_e, use_macros, deadline_ms);
            expired = exp;
            rows.reserve(kids.size());
            for (auto& [r, ch] : kids) rows.emplace_back(r, ch.e);
          }
          py::dict out;
          out["rows"] = py::cast(rows);
          out["expired"] = expired;
          return out;
        },
        py::arg("state"), py::arg("use_macros") = true,
        py::arg("deadline_ms") = 0,
        "Forward rule-fire enumeration (relay -9): {rows: [(rule, "
        "successor)], expired}. Every row is verify_edge-certified "
        "(verify_p=1 in-engine) — no unverified child crosses the "
        "bridge. expired=True means the deadline_ms wall may have "
        "censored the set; censored != fact, never a silent partial.");

    m.def(
        "successors_dist",
        [enumerate](const sym::expr& state_e, const std::string& prior_tsv,
                    const std::string& prev_rule, bool use_macros,
                    long long deadline_ms) {
          namespace se = ax::search;
          std::vector<std::tuple<std::string, sym::expr, double>> rows;
          bool expired = false;
          {
            py::gil_scoped_release run_without_gil;
            const auto prior = se::markov_prior::load_tsv(prior_tsv);
            const double med = prior.median_unigram();
            auto [kids, exp] = enumerate(state_e, use_macros, deadline_ms);
            expired = exp;
            double total = 0.0;
            for (const auto& [r, ch] : kids)
              total += prior.score(r, prev_rule, med);
            rows.reserve(kids.size());
            for (auto& [r, ch] : kids) {
              const double s = prior.score(r, prev_rule, med);
              rows.emplace_back(r, ch.e, total > 0.0 ? s / total : 0.0);
            }
          }
          py::dict out;
          out["rows"] = py::cast(rows);
          out["expired"] = expired;
          return out;
        },
        py::arg("state"), py::arg("prior_tsv"),
        py::arg("prev_rule") = std::string(),
        py::arg("use_macros") = true, py::arg("deadline_ms") = 0,
        "Prior-weighted successor distribution (relay -9 sub-ask): "
        "{rows: [(rule, successor, w)], expired}, w normalized over "
        "the emitted set from the pinned markov_prior.tsv under the "
        "house proposer convention (0.01*unigram + bigram[prev][rule]; "
        "unseen rule = 0.5*median unigram). Same verify_edge "
        "certification and censoring semantics as successors().");

    m.def(
        "structured_successors",
        [](const sym::expr& state_e, bool use_macros,
           long long deadline_ms) {
          namespace se = ax::search;
          std::vector<se::action_record> recs;
          bool expired = false;
          {
            py::gil_scoped_release run_without_gil;
            se::successor_options sopt;
            sopt.use_macros = use_macros;
            std::optional<std::chrono::steady_clock::time_point> deadline;
            if (deadline_ms > 0) {
              deadline = std::chrono::steady_clock::now() +
                         std::chrono::milliseconds(deadline_ms);
              sopt.deadline = deadline;
            }
            recs = se::structured_successors(se::state{state_e},
                                             se::default_rules(), sopt);
            expired = deadline &&
                      std::chrono::steady_clock::now() > *deadline;
          }
          py::list rows;
          for (const auto& rec : recs) {
            py::dict row;
            row["rule"] = rec.program.rule;
            row["site_kind"] = std::string(se::to_string(rec.program.kind));
            row["site_ordinal"] = rec.program.site_ordinal;
            row["param_kind"] = std::string(se::to_string(rec.program.pk));
            row["param_index"] = rec.program.param_index;
            row["param_index2"] = rec.program.param_index2;
            row["child"] = py::cast(rec.child.e);
            rows.append(std::move(row));
          }
          py::dict out;
          out["rows"] = std::move(rows);
          out["expired"] = expired;
          return out;
        },
        py::arg("state"), py::arg("use_macros") = true,
        py::arg("deadline_ms") = 0,
        "Structured ActionProgram enumeration (relay 2026-08-24-0 "
        "Tranche A): {rows: [{rule, site_kind, site_ordinal, "
        "param_kind, param_index, param_index2, child}], expired}. "
        "Site ordinals follow the first-preorder unique law over "
        "Axiom's own tree (NOT legacy count_ops order); u_choice / "
        "term_index are semantic (rule-emission trace, never child "
        "keys); u_pair is a fenced Axiom extension (legacy i_parts "
        "pair-u branch). Distinct child set == successors(); every "
        "row verify_edge-certified; records are never deduplicated "
        "across programs, so same-program/different-child collisions "
        "stay observable. Deadline censoring as successors().");
  }

  // ------------------------------------------ relay -4: tools tranche
  m.def(
      "frontier_eval",
      [](const sym::expr& state_e, py::object scorer, int verify_top_k,
         bool use_macros, long long deadline_ms, const std::string& dir) {
        namespace se = ax::search;
        const auto& rules = se::default_rules();
        std::optional<std::chrono::steady_clock::time_point> deadline;
        if (deadline_ms > 0)
          deadline = std::chrono::steady_clock::now() +
                     std::chrono::milliseconds(deadline_ms);
        // stage 1+2: enumerate (UNVERIFIED on forward: verification is
        // deferred to post-order top-k, the R0b amplitude-ordered
        // readout) and batch dead-mask, GIL released
        std::vector<std::pair<std::string, sym::expr>> cands;
        std::vector<bool> dead;
        bool backward = dir == "backward";
        {
          py::gil_scoped_release run_without_gil;
          if (backward) {
            se::inverse_options iopt;
            iopt.use_macros = use_macros;
            iopt.deadline = deadline;
            for (auto& pr : se::predecessors(state_e, rules, iopt))
              cands.emplace_back(pr.rule, pr.p);
          } else {
            se::successor_options sopt;
            sopt.use_macros = use_macros;
            sopt.verify_p = 0.0;
            sopt.deadline = deadline;
            for (auto& [r, ch] :
                 se::successors(se::state{state_e}, rules, sopt))
              cands.emplace_back(r, ch.e);
          }
          std::vector<sym::expr> exprs;
          exprs.reserve(cands.size());
          for (const auto& [r, e] : cands) exprs.push_back(e);
          dead = sym::dead_state_mask(exprs);
        }
        // stage 3: scorer slot (S2 winner's AXNN + tokenization land as
        // the native path once the prompt format is fixed; until then
        // the slot is a Python callable — one call over the whole set,
        // the listwise shape)
        std::vector<double> score(cands.size(), 0.0);
        if (!scorer.is_none()) {
          py::list kids;
          for (const auto& [r, e] : cands) kids.append(to_sstr(e));
          const py::object res = scorer(to_sstr(state_e), kids);
          std::size_t i = 0;
          for (const auto& item : res.cast<py::list>()) {
            if (i >= score.size()) break;
            score[i++] = item.cast<double>();
          }
        } else {
          // no scorer yet: mass = -hce (lower hce = better state)
          for (std::size_t i = 0; i < cands.size(); ++i)
            score[i] = -se::hce(se::state{cands[i].second});
        }
        // stage 4: mass-descending order, dead states at the tail
        std::vector<std::size_t> order(cands.size());
        for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(),
                         [&](std::size_t a, std::size_t b) {
                           if (dead[a] != dead[b]) return !dead[a];
                           return score[a] > score[b];
                         });
        // stage 5: verify_edge over the top-k live candidates
        // (backward candidates are verified by construction)
        std::vector<int> verified(cands.size(), -1);  // -1 unchecked
        {
          py::gil_scoped_release run_without_gil;
          int paid = 0;
          for (const std::size_t i : order) {
            if (verify_top_k >= 0 && paid >= verify_top_k) break;
            if (dead[i]) continue;
            if (backward) {
              verified[i] = 1;
            } else {
              verified[i] = se::verify_edge(state_e, cands[i].second,
                                            rules.external)
                                ? 1
                                : 0;
            }
            ++paid;
          }
        }
        py::list out;
        for (const std::size_t i : order) {
          py::dict row;
          row["rule"] = cands[i].first;
          row["state"] = cands[i].second;
          row["sstr"] = to_sstr(cands[i].second);
          row["dead"] = static_cast<bool>(dead[i]);
          row["score"] = score[i];
          row["verified"] = verified[i] < 0
                                ? py::object(py::none())
                                : py::object(py::bool_(verified[i] == 1));
          out.append(row);
        }
        return out;
      },
      py::arg("state"), py::arg("scorer") = py::none(),
      py::arg("verify_top_k") = -1, py::arg("use_macros") = true,
      py::arg("deadline_ms") = 0, py::arg("direction") = "forward",
      "B-b pincer inner loop as one primitive (relay -4 ask 4): "
      "enumerate (successors, UNVERIFIED — oracle deferred) -> "
      "dead_mask -> scorer over the set (Python slot until the S2 "
      "winner fixes the prompt format; native AXNN path follows) -> "
      "mass-descending order (R0b) -> verify_edge over the top-k live "
      "candidates. direction='backward' mirrors via predecessors() "
      "(those pairs are forward-engine-verified by construction). "
      "verify_top_k=-1 verifies everything live; 0 verifies nothing. "
      "Rows: {rule, state, sstr, dead, score, verified True/False/None}.");

  m.def(
      "gate_battery",
      [](const std::string& model_path, const std::string& probes_path,
         const std::string& token_map_path, int max_new, int stop_id,
         bool verify) {
        struct row_result {
          std::string id, out;
          bool parsed_ok = false, verified = false, has_expect = false,
               expect_match = false;
        };
        std::vector<row_result> results;
        long long verified_pass = 0, expect_pass = 0, expect_total = 0;
        {
          py::gil_scoped_release run_without_gil;
          const auto nn = ax::nn::exact_model::load(model_path);
          // ask-6 hook: the runner refuses uncertified table artifacts
          const std::string cert = nn.certify_tables();
          if (!cert.empty())
            throw std::runtime_error("gate_battery: table certification "
                                     "failed: " + cert);
          // token map: one piece per line, id = line index; escapes
          // \n \t \\ (vocab pieces may BE newlines)
          std::vector<std::string> pieces;
          {
            std::ifstream tm(token_map_path);
            if (!tm.good())
              throw std::runtime_error("cannot open " + token_map_path);
            std::string line;
            while (std::getline(tm, line)) {
              std::string p;
              for (std::size_t i = 0; i < line.size(); ++i) {
                if (line[i] == '\\' && i + 1 < line.size()) {
                  const char c = line[++i];
                  p += c == 'n' ? '\n' : c == 't' ? '\t' : c;
                } else {
                  p += line[i];
                }
              }
              pieces.push_back(p);
            }
          }
          std::ifstream in(probes_path);
          if (!in.good())
            throw std::runtime_error("cannot open " + probes_path);
          const auto& rules = ax::search::default_rules();
          std::string line;
          while (std::getline(in, line)) {
            if (line.empty()) continue;
            const auto row = sym::jsonl::parse_line(line);
            row_result r;
            r.id = row.count("id") ? row.at("id")
                                   : std::to_string(results.size());
            std::vector<int> toks;
            {
              std::istringstream ss(row.at("tokens"));
              int t;
              while (ss >> t) toks.push_back(t);
            }
            const auto gen = nn.generate(toks, max_new, stop_id);
            for (const int g : gen) {
              if (g == stop_id) break;
              if (g >= 0 && static_cast<std::size_t>(g) < pieces.size())
                r.out += pieces[static_cast<std::size_t>(g)];
            }
            if (row.count("expect")) {
              r.has_expect = true;
              ++expect_total;
              r.expect_match = r.out == row.at("expect");
              if (r.expect_match) ++expect_pass;
            }
            if (verify && row.count("cur")) {
              try {
                const sym::expr cur = sym::parse(row.at("cur"));
                const sym::expr nxt = sym::parse(r.out);
                r.parsed_ok = true;
                r.verified =
                    ax::search::verify_edge(cur, nxt, rules.external);
                if (r.verified) ++verified_pass;
              } catch (const std::exception&) {
                // unparseable decode = failed probe, booked not thrown
              }
            }
            results.push_back(std::move(r));
          }
        }
        py::dict out;
        out["probes"] = results.size();
        out["verified_pass"] = verified_pass;
        out["expect_pass"] = expect_pass;
        out["expect_total"] = expect_total;
        py::list rows;
        for (const auto& r : results) {
          py::dict d;
          d["id"] = r.id;
          d["out"] = r.out;
          d["parsed_ok"] = r.parsed_ok;
          d["verified"] = r.verified;
          if (r.has_expect) d["expect_match"] = r.expect_match;
          rows.append(d);
        }
        out["results"] = rows;
        return out;
      },
      py::arg("model_path"), py::arg("probes_path"),
      py::arg("token_map_path"), py::arg("max_new") = 64,
      py::arg("stop_id") = -1, py::arg("verify") = true,
      "Native gate-battery runner (relay -4 ask 5): one call = load "
      "FX-V1 crystal (table certification enforced — an uncertified "
      "artifact throws), greedy-decode every probe (KV-cached exact "
      "stepper, bit-exact with the full forward), detokenize via the "
      "supplied token map (one piece per line, backslash-n/-t/-\\\\ "
      "escapes), then oracle-verify decode vs the probe's cur (and "
      "byte-compare vs expect when present). Probe rows: {id, cur, "
      "tokens: 'space-separated ids', expect?}. Returns totals + "
      "per-probe rows. GIL released for the whole battery.");

  // ------------------- relay 2026-08-14-3: pyrand + count_ops asks
  // PyRand: bit-exact CPython random.Random for llmopt's string-seed
  // convention (random.Random(f"kind-{level}-{seed}")) — seed parity
  // by construction, no fixture files cross the bridge.
  py::class_<ax::pyrand::python_random>(m, "PyRand")
      .def(py::init([](py::object seed) {
             if (py::isinstance<py::str>(seed))
               return ax::pyrand::python_random(
                   seed.cast<std::string>());
             if (py::isinstance<py::int_>(seed)) {
               // CPython int seeding: key = abs(n) as little-endian
               // 32-bit words, no leading zero words, [0] for 0.
               py::int_ n = py::cast<py::int_>(
                   py::module_::import("builtins").attr("abs")(seed));
               std::vector<std::uint32_t> key;
               py::int_ mask(0xffffffffull);
               while (true) {
                 key.push_back(
                     n.attr("__and__")(mask).cast<std::uint32_t>());
                 n = py::cast<py::int_>(n.attr("__rshift__")(32));
                 if (n.equal(py::int_(0))) break;
               }
               return ax::pyrand::python_random(
                   std::span<const std::uint32_t>(key));
             }
             throw std::invalid_argument(
                 "PyRand seed must be str or int");
           }),
           py::arg("seed"),
           "random.Random(seed) twin; seed is str (version-2 string "
           "seeding, UTF-8 + SHA-512) or int (abs-value word key).")
      .def("random", &ax::pyrand::python_random::random,
           "[0, 1) with 53-bit resolution (genrand_res53).")
      .def("getrandbits", &ax::pyrand::python_random::getrandbits,
           py::arg("k"),
           "k random bits, k in [1, 64] — narrower than CPython's "
           "arbitrary k (parity envelope on record, relay "
           "2026-08-14-4; no consumer draws wider today). Extension "
           "recipe if ever needed: ceil(k/32) genrand words filled "
           "LSW-first, top word truncated to k%32 bits.")
      .def("randint", &ax::pyrand::python_random::randint,
           py::arg("a"), py::arg("b"),
           "Uniform integer in [a, b], both ends inclusive.")
      .def(
          "choice",
          [](ax::pyrand::python_random& r, py::sequence seq) {
            const std::size_t n = seq.size();
            if (n == 0)
              throw std::invalid_argument(
                  "PyRand.choice: empty sequence");
            return seq[py::int_(r.choice_index(n))];
          },
          py::arg("seq"),
          "seq[_randbelow(len(seq))] — identical stream consumption "
          "to CPython choice.")
      .def(
          "shuffle",
          [](ax::pyrand::python_random& r, py::list xs) {
            std::vector<py::object> v;
            v.reserve(xs.size());
            for (auto item : xs) v.push_back(py::reinterpret_borrow<py::object>(item));
            r.shuffle(v);
            for (std::size_t i = 0; i < v.size(); ++i) xs[i] = v[i];
          },
          py::arg("xs"),
          "In-place CPython shuffle (reversed Fisher-Yates).");

  m.def(
      "count_ops",
      [](const sym::expr& e) { return sym::count_ops(e); },
      py::arg("expr"), py::call_guard<py::gil_scoped_release>(),
      "sympy-exact count_ops(visual=False) twin (sympy 1.14 worklist "
      "semantics) — the tabula-rasa lineage's eval; cross-lab score "
      "checks are one call, no sympy in the loop.");

  // ---------------- relay 2026-08-11-1 asks 1 + 5 (batch, IV 7) --
  m.def(
      "replay_verify",
      [](const sym::expr& root, const std::vector<std::string>& history,
         long long deadline_ms) {
        std::optional<std::chrono::steady_clock::time_point> deadline;
        if (deadline_ms > 0)
          deadline = std::chrono::steady_clock::now() +
                     std::chrono::milliseconds(deadline_ms);
        return ax::search::replay_verify(
            root, history, ax::search::default_rules(), deadline);
      },
      py::arg("root"), py::arg("history"), py::arg("deadline_ms") = 0,
      py::call_guard<py::gil_scoped_release>(),
      "OUR full-chain verifier, not a Python composition of edges: "
      "re-verify a winning path (bare rule names, backtracking over "
      "same-name siblings) at verify_p=1. The soundness boundary the "
      "search itself pays.");
  m.def("verify_size_reject_count",
        &ax::search::verify_size_reject_count,
        "Running thread-local count of verify_edge size-gate "
        "rejections — read per-root deltas so a reject is "
        "distinguishable from size-guard censoring.");

  py::class_<sym::lean_cert>(m, "LeanCert")
      .def_readonly(
          "eligible", &sym::lean_cert::eligible,
          "LEXICAL emission eligibility ONLY (the fractional-pow "
          "fence passed and a statement was emitted) — NOT a "
          "provability claim. Identities true only by analytic "
          "facts about the atoms (sin^2+cos^2=1, exp(x)*exp(-x)=1) "
          "emit eligible statements that FAIL `by ring` over free "
          "reals: lean4 is the designed final rejector, loudly. "
          "Never treat eligible=True as a checked certificate "
          "(relay 2026-08-14-6 finding).")
      .def_readonly("reflexive", &sym::lean_cert::reflexive,
                    "Printed sides byte-identical (closes by rfl); "
                    "filter before any verified-AND-distinct use.")
      .def_readonly("statement", &sym::lean_cert::statement)
      .def_readonly("tactic", &sym::lean_cert::tactic)
      .def_readonly("lhs", &sym::lean_cert::lhs)
      .def_readonly("rhs", &sym::lean_cert::rhs)
      .def_readonly("atoms", &sym::lean_cert::atoms,
                    "(atom name, generalized subterm sstr) pairs, "
                    "first-appearance order.");
  m.def(
      "to_lean",
      [](const std::string& lhs_raw, const std::string& rhs_raw,
         const std::string& var, const std::string& mode) {
        sym::lean_mode lm = sym::lean_mode::algebraic;
        if (mode == "algebraic") {
          lm = sym::lean_mode::algebraic;
        } else if (mode == "mathlib_real_trig") {
          lm = sym::lean_mode::mathlib_real_trig;
        } else {
          throw std::invalid_argument(
              "to_lean: unknown mode '" + mode +
              "' (expected 'algebraic' or 'mathlib_real_trig')");
        }
        return sym::to_lean(lhs_raw, rhs_raw, var_of(var), lm);
      },
      py::arg("lhs"), py::arg("rhs"), py::arg("var") = "x",
      py::arg("mode") = "algebraic",
      py::call_guard<py::gil_scoped_release>(),
      "Lean 4 certificate for lhs == rhs (identity in var, atoms "
      "universally quantified). Takes RAW sstr strings — the "
      "fractional-pow eligibility fence runs lexically before "
      "parsing, so pass the original text, not a reprint. The "
      "certificate is UNCHECKED: eligible means emitted, and the "
      "lean4 kernel is the rejector of record (see LeanCert."
      "eligible).");
  m.def(
      "sidecar_line",
      [](const std::string& id, const sym::lean_cert& c) {
        return sym::sidecar_line(id, c);
      },
      py::arg("id"), py::arg("cert"),
      py::call_guard<py::gil_scoped_release>(),
      "One sidecar JSONL row for a certificate: "
      "{\"id\",\"lhs\",\"rhs\",\"lean\",\"tactic\",\"reflexive\","
      "\"atoms\"}.");

  py::class_<sym::rootsum_lean_cert>(m, "RootSumLeanCert")
      .def_readonly("eligible", &sym::rootsum_lean_cert::eligible)
      .def_readonly("reject_reason", &sym::rootsum_lean_cert::reject_reason)
      .def_readonly("theorem_name", &sym::rootsum_lean_cert::theorem_name)
      .def_readonly("integrand", &sym::rootsum_lean_cert::integrand)
      .def_readonly("antiderivative", &sym::rootsum_lean_cert::antiderivative)
      .def_readonly("num_rootsum_terms",
                    &sym::rootsum_lean_cert::num_rootsum_terms)
      .def_readonly("extension_degrees",
                    &sym::rootsum_lean_cert::extension_degrees)
      .def_readonly("num_obligations", &sym::rootsum_lean_cert::num_obligations)
      .def_readonly("domain_conditions",
                    &sym::rootsum_lean_cert::domain_conditions)
      .def_readonly("lean_theorem_block",
                    &sym::rootsum_lean_cert::lean_theorem_block);

  m.def(
      "lean_rootsum_trace_prelude",
      []() { return sym::lean_rootsum_trace_prelude(); },
      py::call_guard<py::gil_scoped_release>(),
      "Self-contained Lean 4 prelude (`0` `sorry`) defining `PolyZ`, `PolyZXT`, "
      "`evalPolyZ` ring homomorphisms, and `scaledCompanionTracePolyXZ`.");

  m.def(
      "to_lean_rootsum",
      [](const std::string& integrand_raw,
         const std::string& antiderivative_raw,
         const std::string& theorem_name, const std::string& var) {
        return sym::to_lean_rootsum(integrand_raw, antiderivative_raw,
                                    theorem_name, var_of(var));
      },
      py::arg("integrand"), py::arg("antiderivative"),
      py::arg("theorem_name") = "ax_rootsum_cert", py::arg("var") = "x",
      py::call_guard<py::gil_scoped_release>(),
      "Native STL-only C++23 Lean 4 polynomial-trace & pointwise real "
      "derivative certificate emitter for rational/log/RootSum antiderivatives.");

  py::class_<sym::mixed_integral_lean_cert>(m, "MixedIntegralLeanCert")
      .def_readonly("eligible", &sym::mixed_integral_lean_cert::eligible)
      .def_readonly("reject_reason",
                    &sym::mixed_integral_lean_cert::reject_reason)
      .def_readonly("theorem_name", &sym::mixed_integral_lean_cert::theorem_name)
      .def_readonly("integrand", &sym::mixed_integral_lean_cert::integrand)
      .def_readonly("antiderivative",
                    &sym::mixed_integral_lean_cert::antiderivative)
      .def_readonly("num_rootsum_terms",
                    &sym::mixed_integral_lean_cert::num_rootsum_terms)
      .def_readonly("num_log_terms",
                    &sym::mixed_integral_lean_cert::num_log_terms)
      .def_readonly("num_transcendental_carriers",
                    &sym::mixed_integral_lean_cert::num_transcendental_carriers)
      .def_readonly("extension_degrees",
                    &sym::mixed_integral_lean_cert::extension_degrees)
      .def_readonly("num_obligations",
                    &sym::mixed_integral_lean_cert::num_obligations)
      .def_readonly("domain_conditions",
                    &sym::mixed_integral_lean_cert::domain_conditions)
      .def_readonly("lean_theorem_block",
                    &sym::mixed_integral_lean_cert::lean_theorem_block);

  m.def(
      "lean_mixed_integral_prelude",
      []() { return sym::lean_mixed_integral_prelude(); },
      py::call_guard<py::gil_scoped_release>(),
      "Self-contained Lean 4 prelude (`0` `sorry`) importing Mathlib "
      "`Real.exp`/`Real.sin`/`Real.cos` and defining `PolyZ`, `PolyZXT`, "
      "`scaledCompanionTracePolyXZ`, and `oscDerivCosNumZ`/`oscDerivSinNumZ`.");

  m.def(
      "to_lean_mixed_integral",
      [](const std::string& integrand_raw,
         const std::string& antiderivative_raw,
         const std::string& theorem_name, const std::string& var) {
        return sym::to_lean_mixed_integral(integrand_raw, antiderivative_raw,
                                           theorem_name, var_of(var));
      },
      py::arg("integrand"), py::arg("antiderivative"),
      py::arg("theorem_name") = "ax_mixed_int_cert", py::arg("var") = "x",
      py::call_guard<py::gil_scoped_release>(),
      "Native STL-only C++23 Lean 4 differential-module, algebraic-trace & "
      "typed Mathlib Real.exp/sin/cos pointwise certificate emitter for mixed "
      "transcendental + rational + log + RootSum antiderivatives.");

  // -------------------------------------------- Phase D: MathIR DAG & Domain Equivalence
  py::class_<sym::math_ir_program>(m, "MathIRProgram")
      .def_readonly("input_vars", &sym::math_ir_program::input_vars)
      .def_readonly("output_regs", &sym::math_ir_program::output_regs)
      .def_readonly("tree_op_count", &sym::math_ir_program::tree_op_count)
      .def_readonly("dag_op_count", &sym::math_ir_program::dag_op_count)
      .def("num_instrs",
           [](const sym::math_ir_program& p) { return p.instrs.size(); })
      .def("to_text", &sym::math_ir_to_text)
      .def("to_exprs", &sym::math_ir_to_exprs)
      .def("serialize",
           [](const sym::math_ir_program& p) {
             return py::bytes(sym::serialize_math_ir(p));
           });

  py::class_<sym::domain_equivalence_report>(m, "DomainEquivalenceReport")
      .def_readonly("classification",
                    &sym::domain_equivalence_report::classification)
      .def_readonly("lhs_domain_conditions",
                    &sym::domain_equivalence_report::lhs_domain_conditions)
      .def_readonly("rhs_domain_conditions",
                    &sym::domain_equivalence_report::rhs_domain_conditions)
      .def_readonly("extra_conditions_required",
                    &sym::domain_equivalence_report::extra_conditions_required)
      .def_readonly("witness_point",
                    &sym::domain_equivalence_report::witness_point)
      .def_readonly("witness_abs_diff",
                    &sym::domain_equivalence_report::witness_abs_diff);

  m.def(
      "lower_to_math_ir",
      [](const std::vector<sym::expr>& outputs,
         const std::vector<std::string>& input_vars) {
        return sym::lower_to_math_ir(outputs, input_vars);
      },
      py::arg("outputs"), py::arg("input_vars"),
      py::call_guard<py::gil_scoped_release>(),
      "Lower canonical `Expr` outputs to a CSE-deduplicated `MathIRProgram`.");

  m.def(
      "lower_raw_to_math_ir",
      [](const std::vector<std::string>& raw_outputs,
         const std::vector<std::string>& input_vars) {
        return sym::lower_raw_strings_to_math_ir(raw_outputs, input_vars);
      },
      py::arg("raw_outputs"), py::arg("input_vars"),
      py::call_guard<py::gil_scoped_release>(),
      "Lower raw expression strings to a CSE-deduplicated `MathIRProgram` "
      "without expanding powers or cancelling syntactic poles.");

  m.def(
      "deserialize_math_ir",
      [](py::bytes blob) {
        return sym::deserialize_math_ir(std::string(blob));
      },
      py::arg("blob"), py::call_guard<py::gil_scoped_release>(),
      "Deserialize and CRC-32-verify an `AXIR` binary bytecode container.");

  m.def(
      "eval_math_ir_int64",
      [](const sym::math_ir_program& prog,
         const std::vector<std::int64_t>& inputs, std::size_t max_ops) {
        const auto res = sym::eval_math_ir_int64(prog, inputs, max_ops);
        py::dict out;
        out["status"] = sym::math_ir_status_name(res.status);
        out["values"] = res.values;
        out["message"] = res.message;
        return out;
      },
      py::arg("prog"), py::arg("inputs"), py::arg("max_ops") = 100000,
      "Checked 64-bit integer contract evaluation (fail-closed on overflow).");

  m.def(
      "eval_math_ir_rational",
      [](const sym::math_ir_program& prog,
         const std::vector<std::pair<std::string, std::string>>& inputs_nd,
         std::size_t max_ops) {
        std::vector<ax::rational> q_in;
        q_in.reserve(inputs_nd.size());
        for (const auto& [ns, ds] : inputs_nd) {
          q_in.emplace_back(ax::bigint(ns), ax::bigint(ds));
        }
        const auto res = sym::eval_math_ir_rational(prog, q_in, max_ops);
        std::vector<std::string> str_vals;
        str_vals.reserve(res.values.size());
        for (const auto& q : res.values) str_vals.push_back(q.to_string());
        py::dict out;
        out["status"] = sym::math_ir_status_name(res.status);
        out["values"] = str_vals;
        out["message"] = res.message;
        return out;
      },
      py::arg("prog"), py::arg("inputs_nd"), py::arg("max_ops") = 100000,
      "Exact arbitrary-precision `ax::rational` contract evaluation.");

  m.def(
      "eval_math_ir_double_batch",
      [](const sym::math_ir_program& prog,
         const std::vector<double>& inputs_flat, std::size_t n_rows,
         std::size_t max_ops_per_row) {
        const auto res = sym::eval_math_ir_double_batch(
            prog, inputs_flat, n_rows, max_ops_per_row);
        py::dict out;
        out["status"] = sym::math_ir_status_name(res.status);
        out["values"] = res.values;
        out["message"] = res.message;
        return out;
      },
      py::arg("prog"), py::arg("inputs_flat"), py::arg("n_rows"),
      py::arg("max_ops_per_row") = 100000,
      "Deterministic IEEE binary64 batch evaluation with fail-closed domain checks.");

  m.def(
      "classify_functional_equivalence",
      [](const std::string& raw_lhs, const std::string& raw_rhs,
         const std::vector<std::string>& vars) {
        return sym::classify_functional_equivalence(raw_lhs, raw_rhs, vars);
      },
      py::arg("raw_lhs"), py::arg("raw_rhs"),
      py::arg("vars") = std::vector<std::string>{"x"},
      py::call_guard<py::gil_scoped_release>(),
      "Raw-domain-aware symbolic equivalence classifier (`EXACT_IDENTITY` | "
      "`CONDITIONAL_IDENTITY` | `NOT_EQUIVALENT` | `UNRESOLVED`).");

  // -------------------------------------------- versioned interface
  // Friendly-fire doctrine: llmopt version-asserts at arm time. Bump
  // INTERFACE_VERSION on ANY breaking change to a pinned name's
  // signature or semantics; additions bump it too so arms can require
  // the surface they use. History:
  //   1..10: see git history
  //   11 = + tanh/sinh/cosh support in parse/eval/diff, + MathIRProgram,
  //        DomainEquivalenceReport, lower_to_math_ir, lower_raw_to_math_ir,
  //        deserialize_math_ir, eval_math_ir_int64, eval_math_ir_rational,
  //        eval_math_ir_double_batch, classify_functional_equivalence
  m.attr("INTERFACE_VERSION") = 11;
  // Build provenance (relay 2026-08-14-1 ask 1): baked at compile
  // time — the version handshake alone cannot tell two builds apart.
  m.attr("GIT_SHA") = AX_GIT_SHA;
  m.attr("BUILD_TIME") = AX_BUILD_TIME;
  m.attr("INTERFACE") = py::make_tuple(
      "parse_sstr", "diff", "canonical", "equivalent",
      "equivalent_mod_const", "verify_edge", "dead_mask", "dead_reason",
      "predecessors", "successors", "successors_dist", "solve",
      "solve_batch", "emit_chain", "frontier_eval", "gate_battery",
      "PyRand", "count_ops", "replay_verify",
      "verify_size_reject_count", "LeanCert", "to_lean",
      "sidecar_line", "structured_successors", "RootSumLeanCert",
      "lean_rootsum_trace_prelude", "to_lean_rootsum",
      "integrate_complete", "MixedIntegralLeanCert",
      "lean_mixed_integral_prelude", "to_lean_mixed_integral",
      "MathIRProgram", "DomainEquivalenceReport",
      "lower_to_math_ir", "lower_raw_to_math_ir", "deserialize_math_ir",
      "eval_math_ir_int64", "eval_math_ir_rational",
      "eval_math_ir_double_batch", "classify_functional_equivalence");
}
