# MATHWORLD semantic interchange & parity layer — design spec

Opened under AX-MATHWORLD-REPLICA-DESK-0 (relay 2026-08-22-0, llmopt
commit daf0fb63). Counterpart evidence: llmopt OBSERVATION
MATH-CYBER-0-RUNG0 (commit 0a0a05f8) and AMENDMENT
MATH-CYBER-0-RUNG0-SCOPE (commit 1e04ed9f); frozen receipts
`logs/mathworld0/{active,replay,coldreplay}.jsonl` + verdicts,
sha-locked in llmopt `docs/receipts.lock.json`. This spec is the
schema; no corpus exists yet (schema first, corpus second).

AMENDED 2026-08-22 (scope correction, outside review of the first
booking — see relay 2026-08-22-2): row classes frozen, `locus` renamed
`rule_target` with corrected semantics, dedup/provenance rule made
explicit, solved-predicate mismatch booked, certified-subset ladder
N0-N4 frozen, binding field added, sstr claim narrowed to
fixture-gated + per-payload round-trip check, Tier-B fenced to
diagnostic-only, missing structured-action primitive booked.

## Purpose

Define what MATHEMATICAL TRANSITION EQUIVALENCE means between llmopt's
python MATHWORLD (sympy backend) and a future axiom C++ replica
backend, without either side emulating the other's internal identities.
The frozen receipts carry only backend-local hashes (srepr-native,
16-hex truncated sha256 — AMENDMENT (2)); they bind a corpus to the
evidence but can never *be* the corpus. This layer supplies the missing
semantic payload.

## Soundness contract (non-negotiable)

- Parity compares world BEHAVIOR: mathematical objects, legal-action
  sets, outcomes, chain structure. It never compares hash strings
  (AMENDMENT (2), binding both sides). Hashes appear in the corpus only
  as *evidence binding* — a byte-equality check tying an exported row to
  its frozen receipt row — and binding is disclosed as a separate check,
  never counted as parity.
- UNDECIDED is never a parity pass. Oracle verdicts: EQUIVALENT accepts
  (structural proof only — `canonical(a-b,x)` literally zero),
  NOT_EQUIVALENT fails, UNDECIDED fails-closed and is counted.
  Identical to the `verify_edge` doctrine (`src/search/verify.cpp:146`).
- Replica-v0 "same transition relation" PASS is Tier-A only. Tier B is
  diagnostic and never upgrades a Tier-A parity failure (see the tier
  section below).
- No row is silently dropped. Every exclusion (parse failure,
  round-trip failure, Limit carrier, wall_cap marker, support-manifest
  gap) is counted by cause at a frozen ladder stage (N0-N4 below).
- Wall time is a platform safety event, not mathematics: `wall_cap`
  rows and `transition_wall_ms` are excluded from parity (AMENDMENT
  (1): between-decision cap, one-decision overshoot possible).
- The python driver and receipts are frozen evidence — cited, never
  regenerated or edited from this side.

## Row classes (frozen)

Three classes, fixed before any corpus exists:

- **Decision rows** — a nonempty legal set was enumerated and an action
  chosen: `outcome ∈ {ongoing, solved, budget_exhausted}`. `solved`
  here is the final CHOSEN decision row (the chosen child is solved);
  `budget_exhausted` is the 12th decision row whose child is unsolved.
  Decision rows carry the full payload: legal set, chosen action,
  after-state.
- **Dead-end marker** — enumeration ran and returned the empty set:
  `outcome = dead_end`, real (empty-list) action-set hash, `n_legal=0`,
  no chosen action.
- **Safety / boundary markers** — `wall_cap` (platform event, excluded
  from parity) and the generic pre-solved marker (a root or resumed
  state already solved before any decision: `n_legal=0`, null action
  fields, distinct from decision-row `solved`). Marker classes are kept
  distinct in the corpus and in every parity count; a decision row is
  never reclassified as a marker or vice versa.

## STATE interchange (Q1)

A world state's semantic payload is the **sympy `sstr` text of the full
expression**. This surface is FIXTURE-GATED, not universally certified:
axiom's parser grammar is booked in
`docs/specs/2026-07-18-llmopt-oracle.md` and `to_sstr` is byte-identical
to sympy 1.14 over the existing fixture zoo
(`tests/sym/fixtures/sstr_fixture.tsv`) — a protocol proven on a
measured set, extended here to new expression territory it has not been
gated on. Corpus admission therefore measures, per payload (every
state, rule_target, and child independently):

1. `parse(payload)` succeeds;
2. `to_sstr(parse(payload)) == payload` byte-equal.

A round-trip failure with a successful parse is a canonicalization
divergence; it is counted in its own column, never pooled with parse
failures, and excludes the payload from Tier-A eligibility (a state
axiom rewrites on read cannot anchor exact structural parity).

Not srepr: srepr is the backend-local identity AMENDMENT (2) fences
off. State bookkeeping (`plies`, `history`) is trajectory metadata, not
state identity, and is carried by row position, not by the payload.

**Tier-A equality**: parse both payloads with `ax::sym::parse`, compare
with `expr::same()` — structural equality of hash-consed nodes after
axiom's construction canonicalization. Applied uniformly to both sides
of every comparison. Disclosed hazard: axiom's construction
canonicalization is stronger than sympy auto-eval in places and could
merge two sympy-distinct states; the round-trip check above catches
this per payload, and any resulting cardinality collapse is REPORTED
(measured, not assumed, once the corpus lands).

Carriers `Integral`/`Derivative`/`Subs` already parse and print
(`src/sym/parse.cpp:23-25`, `src/sym/print_sstr.cpp:551-556`). `Limit`
has no axiom node; see Coverage below.

## ACTION record (Q2)

Measured fact (OBSERVATION, fix commit b686bcdd): rule/action names are
NON-UNIQUE within a legal set — one rule can fire at multiple targets.

The interchange action record is

    (rule, rule_target, child)

- `rule`: the bare rule name string (`i_usub`, `d_sum`, `expand`, ...).
- `rule_target`: sstr text of the EXACT OBJECT PASSED TO THE PRIMITIVE
  RULE. This is not always a literal subterm of the state: llmopt's
  multi-limit Integral peeling hands the rule a synthetic
  `Integral(function, innermost_limit)` while `xreplace` replaces the
  outer multi-limit node. `rule_target` records what the rule saw, and
  makes no claim about which node(s) of the state were textually
  replaced. Algebra moves (whole-expression transforms) carry
  `rule_target = null`.
- `child`: sstr text of the complete resulting state.

**Transition identity v provenance (frozen decision).** The python
enumerator deduplicates by CHILD key before exposure (`seen` in
derivation.py): when several `(rule, rule_target)` proposals produce
the same child, only one survives and its label depends on enumeration
precedence. Therefore:

- The SEMANTIC identity of a legal action is its `child` (as a
  mathematical state). Set parity is keyed on children.
- `(rule, rule_target)` is the PROVENANCE of the exported surviving
  representative under llmopt's enumeration precedence. It is carried,
  compared, and reported — a child-matched action whose replica
  provenance label differs is counted `provenance_mismatch`, a distinct
  column that is part of the full-parity bar for a row but is never
  conflated with a set-membership failure. The replica either
  reproduces the representative (by matching enumeration precedence) or
  eats the `provenance_mismatch` count; it never silently relabels.
- Replay identities, kept distinct: SEMANTIC transition identity is
  the child. Python's backend-local replay identity is the FULL pair
  `(provenance label, child_hash)` — `mathworld0.py` matches the whole
  `name#child_hash` string, not the child alone. The replica's
  frozen-script replay resolves the chosen transition by child
  (Tier-A), and any provenance-label disagreement on it is a
  `provenance_mismatch` FULL-parity failure as above — never a claim
  that python replays "by child identity".

## Legal-action SET (Q3) and ordering (Q4)

The complete legal-action set for a state is an **unordered set** of
action records, already child-deduplicated (both sides dedup by child
before exposure; the python side measured, the replica by
construction). `n_legal` is its cardinality. Set semantics is
normative; file order is not. The exporter MAY write actions sorted by
(rule, child sstr) for byte-stable files, and that ordering is declared
a serialization convenience with no mathematical content — exactly as
python's sort-by-(name, child key) is a backend-local stability device.
Parity compares sets by bijection on children, never by index.

Deterministic ordering appears in two semantic places in rung 0, both
outside the interchange: the greedy policy's tie-break (POLICY, not
world contract; replica v0 replays the frozen script, no policy runs)
and the dedup-precedence that selects provenance representatives
(handled above, explicitly).

## PARITY RELATION (Q5)

Over a decision row: (before-state B, legal-action set L, chosen
transition c, after-state A, outcome o). A row PASSES Tier-A parity
iff:

1. B and A pass admission (parse + round-trip; failures counted, row
   leaves the ladder at N2).
2. Chain structure: A of row k is Tier-A equal to B of row k+1 within
   the episode (llmopt measured 0 chain breaks; we re-check, not
   inherit).
3. Set parity: a bijection on children exists between the fixture's L
   and the replica's enumerated set — every fixture child Tier-A
   matched by exactly one replica child and vice versa. Cardinality
   mismatch or any unmatched child fails the row.
4. Provenance: matched actions' `(rule, rule_target)` labels agree with
   the exported representatives; disagreements are counted
   `provenance_mismatch` and fail FULL parity for the row while being
   reported separately from set failures.
5. c's child is an element of L (both sides) and Tier-A equal to A.
6. Terminal semantics per the frozen row classes: decision-row
   `solved`/`budget_exhausted`/`ongoing` and the dead-end marker must
   agree; the solved predicate is the ADAPTER predicate below, not
   axiom-native `is_solved`.
7. `wall_cap` rows, pre-solved markers' timing fields, and all
   wall-time fields: excluded, counted.

**Solved-predicate adapter (booked mismatch).** llmopt:
`UNSOLVED = (Derivative, Integral, Limit)`. Axiom-native `is_solved`
additionally treats `Subs` as unsolved. This is a real semantic
mismatch. Replica v0 uses a WORLD ADAPTER predicate frozen to the
llmopt semantics (`Subs`-bearing states count as solved iff free of
Derivative/Integral/Limit); axiom-native search is NOT silently
changed. The corpus measures whether any terminal state actually
carries a `Subs` node — if none does, the mismatch is booked as
latent, cost zero on this corpus.

## Tier A v Tier B (Q6, Q7)

- **Tier A — the parity bar.** Exact structural equality
  (`expr::same`) on transported/replayed payloads. Replica-v0 "same
  transition relation" PASS is Tier-A only.
- **Tier B — diagnostics, fenced.** When the replica fires its own
  rule implementation and produces a child structurally different from
  the fixture child, the equivalence oracle MAY certify mathematical
  equivalence as a RULE-BEHAVIOR COMPATIBILITY diagnostic: EQUIVALENT
  (structural proof) records `equiv_matched`. For structurally
  different children under an integral parent, the diagnostic relation
  follows the world/`verify_edge` semantics: the two children's
  difference must be CONSTANT in the relevant free symbols, established
  by differentiation plus the sound oracle (`equivalent_mod_const` is
  an antiderivative-check API, candidate-v-integrand — it is NOT a
  generic child-v-child comparator and is not used as one). Tier B NEVER
  upgrades a Tier-A failure to a pass; a row is not "partially passed"
  by Tier B — it failed Tier A and carries a diagnostic annotation.
  NOT_EQUIVALENT is a hard diagnostic fail. UNDECIDED is never a pass
  and is counted.

## Primitive grain (Q8)

The world's grain is the primitive rule step. The replica MUST
enumerate and fire primitive rules; it MUST NOT substitute
`ax::sym::integrate()` or the Risch machinery as a mega-action, even
where that would solve the episode in one move. Axiom's native rule
tables (`src/search/rules.cpp:439+`) are already at this grain and
share most names with llmopt's rule set — and NAME EQUALITY PROVES
NOTHING: every rule is certified behaviorally against fixture rows, per
rule, never by name.

**Booked missing primitive:** axiom's `successors()` exposes only
`(bare_rule_name, child)` — the rule_target is consumed internally and
lost. Parity over `(rule, rule_target, child)` needs a structured
action record from the enumerator: either an extended successor surface
or a replica-specific instrumented enumerator that preserves target
metadata. This is real missing infrastructure, listed alongside the
parity harness.

## Fixture corpus (Q9) — schema now, corpus second

The frozen receipts are hash-only, so the corpus requires a house-side
exporter (this seat writes nothing in llmopt): a cold-process replay of
the frozen scripts — same shape as `scratch/mathworld0_coldreplay.py` —
that emits, per causal row, the semantic payloads AND the backend-local
binding fields. Binding check: exported `state_before_hash`,
`legal_action_set_hash`, `chosen_action_backend_local` (the frozen raw
`chosen_action` string, verbatim), and `state_after_hash` must be
byte-equal to the frozen `active.jsonl` row's fields. That binds corpus
to evidence with zero srepr emulation on this side.

Serialization: two flat JSONL files, so the existing tiny codec
(`include/ax/sym/jsonl.hpp`, flat string maps) carries them unchanged:

`states.jsonl` — one row per receipt row:

    {"episode_id","step_id","row_class","state_before",
     "state_before_hash","n_legal","chosen_rule","chosen_rule_target",
     "chosen_child_hash","chosen_action_backend_local","state_after",
     "state_after_hash","outcome","legal_action_set_hash"}

`actions.jsonl` — one row per legal action:

    {"episode_id","step_id","idx","rule","rule_target","child",
     "child_hash"}

`row_class ∈ {decision, dead_end_marker, presolved_marker,
wall_cap_marker}` per the frozen classes. `idx` is the exporter's
stability index (non-semantic). All expression fields are sstr text;
`rule_target` null for algebra moves; marker rows carry null action
fields (dead-end markers keep their real empty-set hash).

## Certified-subset ladder (frozen before corpus inspection)

Denominators are frozen NOW, before any corpus exists, so no stage can
be gamed after the numbers arrive:

- **N0** — all 101 causal receipt rows (the frozen evidence, wall_cap
  row already excluded by the llmopt booking).
- **N1** — evidence-bound: exported rows whose four binding fields are
  byte-equal to their frozen receipt row.
- **N2** — transport-admitted: N1 rows where every payload (states,
  rule_targets, children, full legal set) passes parse + round-trip.
- **N3** — native-coverage-eligible: N2 rows whose legal set draws only
  on rules in the SUPPORT MANIFEST — the explicit list of rules the
  native replica implements, frozen and booked BEFORE the corpus is
  inspected. Bridge-served actions (`i_heurisch`, external algebra
  moves via `external_slots`) form a separate COMPATIBILITY bucket,
  reported on their own line and never pooled with independent-native
  parity.
- **N4** — Tier-A exact parity passed (full relation above, provenance
  included).

Always reported: **N3/N2** (native coverage of admitted evidence),
**N4/N3** (parity on eligible rows), and **N4/N0** (end-to-end honest
ratio). Every N(k)→N(k+1) drop is itemized by cause.

## Replica v0 v independent transport (fence)

- **REPLICA BACKEND v0**: same mathematical transition relation on the
  certified subset — target N4 = N3, every shortfall itemized.
- **INDEPENDENT WORLD TRANSPORT (later, separate booking)**: an
  axiom-native legal-action basis that may intentionally differ (native
  rule tranches, no heurisch, own algebra moves). Judged on outcomes
  and soundness, never on set parity. Nothing in this spec constrains
  it except the sound-or-undecided law.

Known coverage risks, stated now: llmopt's live enumerator includes
`i_heurisch` (sympy-heuristic; bridge bucket by design,
`include/ax/search/search.hpp:61-67`) and algebra moves
`factor/together/trigsimp/powsimp/euler` that axiom does not currently
implement (axiom has `cancel/expand/subs_eval`). These appear in LEGAL
SETS even when never chosen, so they bear on N3, not just chosen-
transition parity. Whether they contribute elements to the measured
sets is unknowable from hashes — the corpus will measure it. Which
rules are native, committed, bridge, or out of scope is FROZEN in
`docs/specs/2026-08-22-mathworld-replica-v0-support-manifest.md`
(AX-MATHWORLD-REPLICA-V0-SUPPORT-MANIFEST), booked before any corpus
inspection; N3 eligibility uses its P∪C set.

## Out of scope (this phase)

- Any learner, controller, or policy re-implementation.
- Proposal-mode worlds (banked, unbuilt on the llmopt side).
- Limit-world rules (`l_direct`, `l_factor_cancel`, `l_hopital`) and a
  Limit carrier node (rung-0 corpus expected Limit-free — asserted at
  admission, not assumed).
- A hard per-episode wall deadline (deferred contract revision,
  llmopt-side).
- Corpus generation itself (house-side exporter; ask HELD until this
  amended spec is frozen — see relay 2026-08-22-2).
