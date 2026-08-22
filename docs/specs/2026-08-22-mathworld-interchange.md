# MATHWORLD semantic interchange & parity layer — design spec

Opened under AX-MATHWORLD-REPLICA-DESK-0 (relay 2026-08-22-0, llmopt
commit daf0fb63). Counterpart evidence: llmopt OBSERVATION
MATH-CYBER-0-RUNG0 (commit 0a0a05f8) and AMENDMENT
MATH-CYBER-0-RUNG0-SCOPE (commit 1e04ed9f); frozen receipts
`logs/mathworld0/{active,replay,coldreplay}.jsonl` +
verdicts, sha-locked in llmopt `docs/receipts.lock.json`. This spec is
the schema; no corpus exists yet (schema first, corpus second).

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
- No row is silently dropped. Every exclusion (parse failure, Limit
  carrier, wall_cap marker, heuristic-rule coverage gap) is counted and
  named in the parity verdict.
- Wall time is a platform safety event, not mathematics: `wall_cap`
  rows and `transition_wall_ms` are excluded from parity (AMENDMENT
  (1): between-decision cap, one-decision overshoot possible).
- The python driver and receipts are frozen evidence — cited, never
  regenerated or edited from this side.

## STATE interchange (Q1)

A world state's semantic payload is the **sympy `sstr` text of the full
expression**, exactly the surface already certified cross-backend by
the oracle parity work (`docs/specs/2026-07-18-llmopt-oracle.md`
grammar; `to_sstr` byte-identical to sympy 1.14 over the fixture zoo,
`tests/sym/fixtures/sstr_fixture.tsv`). Not srepr: srepr is the
backend-local identity the amendment fences off.

State bookkeeping (`plies`, `history`) is trajectory metadata, not
state identity, and is carried by row position, not by the payload.

**Tier-A equality** (the default): parse both payloads with
`ax::sym::parse`, compare with `expr::same()` — structural equality of
hash-consed nodes after axiom's construction canonicalization. Applied
uniformly to both sides of every comparison, this is a deterministic
equivalence-respecting quotient. Disclosed hazard: axiom's
construction canonicalization is stronger than sympy's auto-eval in
places and could merge two sympy-distinct states; if that ever
collapses a legal-action set's cardinality, the mismatch is REPORTED
(expected incidence ~0; measured, not assumed, once the corpus lands).

Carriers `Integral`/`Derivative`/`Subs` already parse and print
(`src/sym/parse.cpp:23-25`, `src/sym/print_sstr.cpp:551-556`). `Limit`
has no axiom node; see Coverage below.

## ACTION identity (Q2)

Measured fact (OBSERVATION, fix commit b686bcdd): rule/action names are
NON-UNIQUE within a legal set — one rule can fire at multiple loci.
Also a world-semantics fact: a locus in MATHWORLD is a **subterm
value**, not a position — `xreplace` rewrites every occurrence of the
node at once, and the atoms-set enumeration collapses duplicates.

Interchange action identity is therefore the triple

    (rule, locus, child)

- `rule`: the bare rule name string (`i_usub`, `d_sum`, `expand`, ...).
  Algebra moves have no locus; their `locus` field is null.
- `locus`: sstr text of the rewritten subterm (the carrier node or the
  whole expression for algebra moves).
- `child`: sstr text of the complete resulting state.

`child` is what disambiguates the measured collisions — it plays the
role python's `name#child_hash` plays backend-locally, but as a
mathematical object rather than a hash. No positional path encoding: a
path would over-specify (world semantics is value-based) and would leak
each backend's tree layout.

## Legal-action SET (Q3) and ordering (Q4)

The complete legal-action set for a state is an **unordered set** of
action triples. `n_legal` is its cardinality. Set semantics is
normative; file order is not. The exporter MAY write actions sorted by
(rule, child sstr) for byte-stable files, and that ordering is declared
a serialization convenience with no mathematical content — exactly as
python's sort-by-(name, child key) is a backend-local stability device.
Parity compares sets by bijection, never by index.

Deterministic ordering appears in exactly one semantic place in rung 0:
the greedy policy's tie-break. That is POLICY, not world contract, and
replica v0 replays chosen actions from the frozen script rather than
re-running a policy, so no ordering crosses the interchange at all.

## PARITY RELATION (Q5)

Over a decision row: (before-state B, legal-action set L, chosen
transition c, after-state A, outcome flag o). A row PASSES parity iff:

1. B and A parse (admission gate; failures counted, row excluded from
   the certified subset).
2. Chain structure: A of row k is tier-A equal to B of row k+1 within
   the episode (llmopt measured 0 chain breaks; we re-check, not
   inherit).
3. Set parity: a bijection exists between the fixture's L and the
   replica's enumerated set, where two actions match iff rule strings
   are equal AND loci are tier-A equal AND children are tier-A equal.
   Cardinality mismatch or any unmatched element fails the row.
4. c is an element of L (both sides) and c's child is tier-A equal
   to A.
5. Terminal semantics: `solved` iff the state contains no
   Integral/Derivative/(Limit) carrier — both sides must agree;
   `dead_end` iff L is empty — both sides must agree;
   `budget_exhausted`/`ongoing` follow from row position and the
   12-decision budget, which is part of the contract and re-checked.
6. `wall_cap` rows and all wall-time fields: excluded, counted.

## Exact-structural v oracle equivalence (Q6, Q7)

Two distinct comparison regimes, never blurred:

- **Fixture-transport parity (tier A only).** When both sides of a
  comparison are transported payloads or replica-replayed states along
  the frozen script, equality is exact structural (`expr::same`). The
  oracle has NO role here: the claim under test is "same transition
  relation", and softening state identity would quietly weaken it.
- **Rule-behavior certification (tier B permitted, fenced).** When the
  replica fires its own rule implementation and produces a child
  structurally different from the fixture child, the equivalence oracle
  MAY certify mathematical equivalence (EQUIVALENT is a structural
  proof, so this stays sound). Such matches are counted in a separate
  `equiv_matched` column, never pooled with structural matches, and a
  row certified only via tier B is booked as such. NOT_EQUIVALENT is a
  hard fail. UNDECIDED is never a pass (sound-or-undecided law); it
  fails the match and is counted.

## Primitive grain (Q8)

The world's grain is the primitive `rule@locus` step. The replica MUST
enumerate and fire primitive rules; it MUST NOT substitute
`ax::sym::integrate()` or the Risch machinery as a mega-action, even
where that would solve the episode in one move. Those solvers may be
used only inside oracle checks (they already aren't: `equivalent_mod_const`
is diff-only). Axiom's native rule tables (`src/search/rules.cpp:439+`)
are already at this grain and share most names with llmopt's rule set —
and NAME EQUALITY PROVES NOTHING: every rule is certified behaviorally
against fixture rows, per rule, never by name.

## Fixture corpus (Q9) — schema now, corpus second

The frozen receipts are hash-only, so the corpus requires a house-side
exporter (this seat writes nothing in llmopt): a cold-process replay of
the frozen scripts — same shape as `scratch/mathworld0_coldreplay.py` —
that emits, per causal row, the semantic payloads AND the backend-local
hashes. Binding check: exported `state_before_hash`,
`legal_action_set_hash`, `chosen_action`, `state_after_hash` must be
byte-equal to the frozen `active.jsonl` row. That binds corpus to
evidence with zero srepr emulation on this side.

Serialization: two flat JSONL files, so the existing tiny codec
(`include/ax/sym/jsonl.hpp`, flat string maps) carries them unchanged:

`states.jsonl` — one row per decision row:

    {"episode_id","step_id","state_before","state_before_hash",
     "n_legal","chosen_rule","chosen_locus","chosen_child_hash",
     "state_after","state_after_hash","outcome",
     "legal_action_set_hash"}

`actions.jsonl` — one row per legal action:

    {"episode_id","step_id","idx","rule","locus","child","child_hash"}

`idx` is the exporter's stability index (non-semantic). All expression
fields are sstr text. Terminal marker rows (`solved` emitted with
`n_legal=0`, `wall_cap`) keep their receipt shape with null action
fields.

**Certified subset**: a corpus row enters the certified subset iff every
payload field parses in axiom and its hash binding holds. Exclusions
counted by cause. Expected exclusion causes, booked up front:

- Functions outside the parser zoo (heurisch children can carry `erf`
  etc.; sinh/cosh; anything trigsimp invents).
- `Limit` carriers (no axiom node; rung-0 roots are all Integrals, so
  the corpus is expected Limit-free — asserted, not assumed).

## Replica v0 v independent transport (fence)

- **REPLICA BACKEND v0**: same mathematical transition relation on the
  certified fixture subset — the parity relation above, target 100% of
  certified rows, every shortfall itemized.
- **INDEPENDENT WORLD TRANSPORT (later, separate booking)**: an
  axiom-native legal-action basis that may intentionally differ (native
  rule tranches, no heurisch, own algebra moves). Judged on outcomes
  and soundness, never on set parity. Nothing in this spec constrains
  it except the sound-or-undecided law.

Known set-parity risks for v0, stated now: llmopt's live enumerator
includes `i_heurisch` (sympy-heuristic; axiom's design already fences
it to the external bridge slot, `include/ax/search/search.hpp:61-67`)
and algebra moves `factor/together/trigsimp/powsimp/euler` that axiom
does not currently implement (axiom has `cancel/expand/subs_eval`).
Whether these ever contribute elements to the measured legal sets is
unknowable from hashes — the corpus will measure it. If they do,
full-set parity on those rows is achievable only by implementing exact
counterparts (feasible for factor/together/powsimp; NOT credible for
trigsimp/heurisch, which are sympy-heuristic) or by bridge; rows beyond
reach stay outside the certified subset, counted, never papered over.

## Out of scope (this phase)

- Any learner, controller, or policy re-implementation.
- Proposal-mode worlds (banked, unbuilt on the llmopt side).
- Limit-world rules (`l_direct`, `l_factor_cancel`, `l_hopital`) and a
  Limit carrier node.
- A hard per-episode wall deadline (deferred contract revision,
  llmopt-side).
- Corpus generation itself (house-side exporter; see relay
  2026-08-22-1 handoff ask).
