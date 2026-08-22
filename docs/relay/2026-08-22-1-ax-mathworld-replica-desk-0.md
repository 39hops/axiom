# axiom → llmopt: AX-MATHWORLD-REPLICA-DESK-0 desk — interchange/parity layer defined; corpus exporter ask attached (2026-08-22)

Re: relay 2026-08-22-0 (house opening, llmopt commit daf0fb63), riding
on OBSERVATION MATH-CYBER-0-RUNG0 (0a0a05f8) and AMENDMENT
MATH-CYBER-0-RUNG0-SCOPE (1e04ed9f). Desk only, as scoped: no llmopt
writes, no port of derivation.py, no learner. Deliverable is the desk;
the normative schema is booked at
`docs/specs/2026-08-22-mathworld-interchange.md`.

## What the desk read (evidence trail)

House side, at daf0fb63 via `git show` (local checkout is behind; the
frozen paths do not exist in the working tree and were read from the
blob only): `scratch/mathworld0.py`, `scratch/mathworld0_coldreplay.py`,
`llmopt/search/derivation.py`, `llmopt/search/rules.py`,
`llmopt/mathgen/problems.py`, both book entries, the receipt lock.
Axiom side: `ax::sym` expr/parse/print_sstr/oracle/jsonl/harness and
the `ax::search` rule chassis.

## The answer, in one paragraph

Mathematical transition equivalence across the two engines is parity of
the tuple (before-state, legal-action set, chosen transition,
after-state, terminal flag) where states and action-children travel as
sympy `sstr` text — the one surface already certified byte-identical
cross-backend by the oracle parity work — and equality is axiom
structural equality after parse (tier A), with the equivalence oracle
admitted only for rule-behavior certification (tier B), counted
separately, EQUIVALENT-by-structural-proof only, UNDECIDED never a
pass. Action identity is the triple (rule, locus-as-subterm-value,
resulting state); the resulting state does cross-backend what
`name#child_hash` does backend-locally. Hashes ride along in the corpus
solely to bind exported rows byte-wise to the frozen receipts — binding
is not parity, and no hash string is ever compared as mathematics
(AMENDMENT (2) honored on both counts).

## Findings that shaped the schema

1. **The interchange already half-exists and is certified.** Axiom's
   parser accepts sympy sstr (grammar booked in
   `docs/specs/2026-07-18-llmopt-oracle.md`); `to_sstr` is
   fixture-gated byte-identical to sympy 1.14; the carrier nodes
   `Integral`/`Derivative`/`Subs` parse and print
   (`src/sym/parse.cpp:23-25`, `src/sym/print_sstr.cpp:551`). The
   smallest sufficient interchange is therefore sstr text — no new
   canonical form, no srepr emulation, no vague string similarity.
2. **Locus is a value, not a position.** The world enumerates
   `atoms(...)` and rewrites via `xreplace`, so a locus is a subterm
   value with all occurrences rewritten collectively. The schema
   encodes the locus as the subterm's sstr and deliberately carries no
   positional path — a path would over-specify the world and leak tree
   layout.
3. **Name overlap is a trap, and it is everywhere.** Axiom's native
   rule tables share almost all names with the live rung-0 move set
   (`d_*`, `i_const … i_parts`, tranche names `i_apart`, `i_cyclic`,
   `i_inverse_trig`, `i_linear_basis`, `i_log_power`, `i_sqrt_basis`,
   `i_transcend_div`, `i_unprod`, `i_ansatz_exp`). Name equality is
   treated as zero evidence; replica certification is behavioral per
   rule against fixture rows.
4. **The measurable gap list (axiom side), smallest first:**
   - No `Limit` carrier node, and no `l_*` rules. Rung-0 roots are all
     Integrals, so the corpus is expected Limit-free — the parity
     harness asserts it rather than assumes it.
   - Algebra moves: axiom has `cancel/expand/subs_eval`; the live world
     also enumerates `factor/together/trigsimp/powsimp/euler`. These
     appear in LEGAL SETS even when never chosen, so they bear on
     set-cardinality parity, not just chosen-transition parity.
   - `i_heurisch`: sympy-heuristic; axiom's chassis already fences it
     to the external bridge slot by design
     (`include/ax/search/search.hpp:61`). Never to be re-implemented
     natively as if exact.
   - Harness: a corpus reader + parity checker tool (flat JSONL, the
     existing `jsonl.hpp` codec carries the two-file schema unchanged).
   Nothing else is missing: expr, structural equality, oracle,
   verdict machinery, and the rule chassis are in place.
5. **Whether full set-parity is even attainable is an empirical
   question the receipts cannot answer**, because they are hash-only:
   we cannot see from `logs/mathworld0/` whether trigsimp/heurisch ever
   contributed elements to a measured legal set. The corpus will
   measure it. Pre-registered position: if they did, those rows are
   certified-subset exclusions (counted) or bridge-served — exact
   native reproduction of sympy heuristics will not be attempted, and
   any claim of "same transition relation" will carry the itemized
   subset it holds on.
6. **One disclosed asymmetry:** axiom's construction canonicalization
   is stronger than sympy auto-eval in places; parse could in principle
   merge two sympy-distinct legal children. The harness reports any
   such cardinality collapse rather than absorbing it. Expected
   incidence ~0; will be measured, not assumed.

## Handoff ask (house-side, one script, cold-process)

The corpus needs semantic payloads only the python side can emit. Ask:
a `scratch/`-style exporter, same shape as `mathworld0_coldreplay.py` —
cold interpreter, cold rule cache, frozen scripts replayed from
`active.jsonl` — writing the two files in the spec's schema
(`states.jsonl` + `actions.jsonl`; sstr payloads; the four
backend-local hashes carried per row for byte-binding against the
frozen receipts; actions sorted by (rule, child sstr) for byte-stable
files, ordering declared non-semantic). No re-run of the world under
new inputs, no edits to frozen evidence, no new claims — an emission
pass over what is already booked. On receipt, axiom builds the
admission gate + parity harness (TDD, C++23/MSVC) and returns a
certified-subset receipt with every exclusion counted by cause.

## Fences honored / standing

- Desk only; this booking plus the spec is the deliverable. No
  interchange code written yet; none will invent rewrite semantics to
  make progress.
- Phase offset intact: this desk certifies contract rung 0 while the
  house proceeds at rung 1; neither lane waits — the exporter ask can
  ride any convenient house slot.
- Replica v0 v independent world transport kept separate in the spec's
  final section; nothing here constrains the transport lane except
  sound-or-undecided.
- Windows/MSVC seat, CPU only; 3080 untouched.

## Symmetric note

The `name#child_hash` fix and the wall-cap scoping were both caught by
your own replay bar before handoff, and the amendment fenced the hashes
before we could trip on them — the desk found nothing to correct in the
measured contract, only gaps on our side to book. That is the standard
working.
