# AX-MATHWORLD-REPLICA-V0-SUPPORT-MANIFEST — frozen before corpus inspection

Companion to `docs/specs/2026-08-22-mathworld-interchange.md` (the
N0-N4 ladder). Frozen 2026-08-22, BEFORE any corpus row has been
inspected — no `states.jsonl`/`actions.jsonl` exists on either side at
freeze time; the only evidence read is the hash-only frozen receipts
and source at llmopt `daf0fb63`.

**P-set pin:** `native_present_now` is defined against axiom source at
commit `dd70ae0` (rule tables `src/search/rules.cpp:439-478`,
`src/search/rules2.cpp:745-749`, `src/search/rules3.cpp:692-695`).

## Categories (binding)

- **P — native_present_now**: a native axiom implementation exists
  under this name at the pinned SHA. Presence claim only — behavioral
  parity with the llmopt rule of the same name is NOT claimed and is
  exactly what the corpus certifies.
- **C — native_committed_for_v0**: no implementation yet; committed to
  build natively for replica v0. This is a real pre-corpus commitment:
  rows drawing on C rules are N3-ELIGIBLE regardless; if the
  implementation later fails or underperforms, N4 takes the failure —
  the denominator is never shrunk after the fact.
- **B — bridge_only**: served, if at all, via `external_slots`
  (`include/ax/search/search.hpp:61-67`). Reported in the separate
  compatibility bucket; never pooled with independent-native parity;
  rows whose legal sets depend on B rules are outside N3.
- **X — unsupported/out_of_scope**: excluded for replica v0 even if the
  corpus later reveals it matters. Rows depending on X rules leave the
  ladder at N3, counted.

No edits to this manifest after corpus inspection. A future replica
that moves a rule between categories does so in a NEW, explicitly
versioned manifest; this one stands as booked.

## Rule entries — live llmopt rung-0 move set (34 entries)

Source of the move list: llmopt `derivation.py`/`rules.py` at
`daf0fb63` — CORE + INT + LIM + ALGEBRA, macros off.

### CORE (Derivative rules)

| rule | kind | cat | evidence | rationale |
|---|---|---|---|---|
| d_const | core | P | `src/search/rules.cpp:443` | native table entry present |
| d_x | core | P | `src/search/rules.cpp:443` | native table entry present |
| d_sum | core | P | `src/search/rules.cpp:444` | native table entry present |
| d_product | core | P | `src/search/rules.cpp:444` | native table entry present |
| d_power | core | P | `src/search/rules.cpp:445` | native table entry present |
| d_chain_table | core | P | `src/search/rules.cpp:445` | native table entry present |

### INT (Integral rules)

| rule | kind | cat | evidence | rationale |
|---|---|---|---|---|
| i_const | integral | P | `src/search/rules.cpp:452` | native table entry present |
| i_power | integral | P | `src/search/rules.cpp:453` | native table entry present |
| i_sum | integral | P | `src/search/rules.cpp:454` | native table entry present |
| i_const_factor | integral | P | `src/search/rules.cpp:455` | native table entry present |
| i_table | integral | P | `src/search/rules.cpp:456` | native table entry present |
| i_usub | integral | P | `src/search/rules.cpp:457` | native table entry present |
| i_parts | integral | P | `src/search/rules.cpp:458` | native table entry present |
| i_apart | integral | P | `src/search/rules2.cpp:745` | tranche-2 native |
| i_log_power | integral | P | `src/search/rules2.cpp:746` | tranche-2 native |
| i_transcend_div | integral | P | `src/search/rules2.cpp:747` | tranche-2 native |
| i_inverse_trig | integral | P | `src/search/rules2.cpp:748` | tranche-2 native |
| i_sqrt_basis | integral | P | `src/search/rules2.cpp:749` | tranche-2 native |
| i_cyclic | integral | P | `src/search/rules3.cpp:692` | tranche-3 native |
| i_unprod | integral | P | `src/search/rules3.cpp:693` | tranche-3 native |
| i_ansatz_exp | integral | P | `src/search/rules3.cpp:694` | tranche-3 native |
| i_linear_basis | integral | P | `src/search/rules3.cpp:695` | tranche-3 native |
| i_heurisch | integral | B | `include/ax/search/search.hpp:61-67` (slot by design) | sympy-heuristic leaf-closer; exact native reproduction not credible; chassis already fences it to the bridge slot under this exact name |

### LIM (Limit rules)

| rule | kind | cat | evidence | rationale |
|---|---|---|---|---|
| l_direct | limit | X | — | no Limit carrier node in ax::sym; rung-0 roots are all Integrals, corpus expected Limit-free (asserted at admission) |
| l_factor_cancel | limit | X | — | same |
| l_hopital | limit | X | — | same |

### ALGEBRA (whole-expression moves, rule_target = null)

| rule | kind | cat | evidence | rationale |
|---|---|---|---|---|
| expand | algebra | P | `src/search/rules.cpp:469` | native move present |
| cancel | algebra | P | `src/search/rules.cpp:463` | native move present |
| subs_eval | algebra | P | `src/search/rules.cpp:475` | native move present |
| factor | algebra | C | — (commitment) | exact polynomial factorization is deterministic mathematics; committed native for v0 |
| together | algebra | C | — (commitment) | common-denominator combination is deterministic; axiom's `canonical` already contains the machinery; committed native for v0 |
| powsimp | algebra | C | — (commitment) | power-combination rules are deterministic and specifiable; committed native for v0 |
| trigsimp | algebra | B | `search.hpp:66` (algebra bridge slot, "e.g. factor/trigsimp") | sympy-heuristic pipeline; exact native reproduction not credible; bridge-eligible only |
| euler | algebra | B | — | semantics under-specified on this side (llmopt-local exp/trig rewrite move); deterministic but unaudited; bridge-eligible, not committed native |

Category counts: P 25, C 3, B 3, X 3. N3 eligibility = P∪C (28
rules). MACRO_RULES (`d_quotient`, `d_const_factor`) are OFF in the
live rung-0 world (`use_macros=False`) and are deliberately not manifest
entries; if a corpus row somehow draws on them, that is an evidence
surprise reported at N1/N2, not a manifest matter.

## C-rule implementation contract (pre-corpus addendum, 2026-08-22)

Appended before any corpus inspection (no corpus exists on either side
at booking time); anti-overfit freeze for the three C entries. Binding
doctrine, all three rules:

- Implementation is GENERIC and INDEPENDENT: derived from mathematical
  definitions and already-public source/API semantics — never from the
  exported fixture examples.
- No corpus-specific case tables, pattern patches, or
  fixture-conditioned rewrite rules, ever.
- C rows remain N3-eligible regardless of implementation success (the
  standing rule, restated here where it binds).
- A mathematically valid but structurally different native result
  still FAILS Tier A; it may receive Tier-B diagnostic annotation
  only, never an upgrade.
- Python reference actions are pinned as `sp.factor(expr)`,
  `sp.together(expr)`, `sp.powsimp(expr)` — library-default calls
  under the frozen llmopt/SymPy environment (interpreter and package
  set recorded in the receipts' `start_provenance` block). Reference
  pins semantics of the OPERATION, not internal-algorithm mimicry.

Per-rule frozen semantics and domain:

- **factor** — reference `sp.factor(expr)`, defaults. Operation:
  factorization of polynomial (sub)structure over the rationals;
  non-polynomial parts carried opaquely as generators. Domain: the
  rational/polynomial fragment; a native result must be a product form
  mathematically equal to the input.
- **together** — reference `sp.together(expr)`, defaults (`deep=False`
  is the library default; top-level rational combination). Operation:
  combine a sum of quotients over a common denominator WITHOUT
  cancellation of the resulting fraction (cancellation is `cancel`'s
  job, a separate move). Domain: rational combination in commutative
  terms; mathematically equal output required.
- **powsimp** — reference `sp.powsimp(expr)`, library defaults spelled
  out so the operation cannot be redefined after corpus inspection:
  `deep=False, combine='all', force=False, measure=count_ops`.
  Operation: combine powers by same base (`x**a * x**b -> x**(a+b)`)
  and by same exponent (`x**a * y**a -> (x*y)**a`), applying a
  combination ONLY where it is valid under the symbols' assumptions
  without forcing — and the frozen world builds all symbols as plain
  `sp.Symbol` (no positivity/integrality assumptions; `X =
  sp.Symbol("x")` in the driver), so only assumption-free-valid
  combinations occur (base-combining generally; exponent-combining
  where exponents/bases license it, e.g. integer exponents).
  `combine='all'` and non-deep application per default; result must be
  mathematically equal to input.

## Ladder charging clarification

An excluded row is charged to the FIRST stage it fails, once: e.g. an
unparseable Limit payload dies at N2 (transport) and is NOT counted
again as an X-rule exclusion at N3. Stage counts are disjoint by
construction; N4/N0 remains the end-to-end ratio over everything.

## Capability notes (NOT rule entries)

- **Limit carrier**: no `Limit` node exists in ax::sym (expr kinds and
  parser carrier table, `src/sym/parse.cpp:23-25`). Corpus admission
  asserts Limit-free payloads; any Limit occurrence drops the row at
  N2 (transport), counted — consistent with the X entries above.
- **Solved-predicate adapter**: replica v0 terminal semantics use the
  llmopt-frozen predicate (`UNSOLVED = Derivative/Integral/Limit`);
  axiom-native `is_solved` additionally counts `Subs` unsolved and is
  NOT changed. Adapter is interchange-layer capability, not a rule.
- **P is presence, not parity**: every P entry still faces behavioral
  certification row-by-row; a P rule producing wrong/missing children
  fails at N4 with the rule named in the itemization.
