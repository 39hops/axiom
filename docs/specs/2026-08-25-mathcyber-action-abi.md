# AX-MATHCYBER-ACTION-ABI-0 — structured ActionProgram surface (relay 2026-08-24-0 + amendment), Tranche A

Start SHA (axiom): c154ac1ca6f8e2a1b6a0a1fb284af0f732c9191f (main).
House evidence: llmopt relay `docs/superpowers/relay/2026-08-24-0-mathcyber-actionprogram-abi.md`
(amended: canonical `param_kind = none|u_choice|term_index`), fixture booking
llmopt 44872e9e, house commit 1bb58168. Fixture pins (sha256, from
`axfixture_manifest.json`, consumed at metadata level only before this
commit — NO fixture rows inspected before this contract was frozen):

- parents.jsonl `bc15cacd3d52ab64921acb4b63427b3f6e493c7595d2111a7b490dbc5fdce4aa` (101 rows)
- actions.jsonl `829b2cd044ad1f410176ce3b8f46af63065d4a866240253b06163a50255d8111` (725 rows)
- unprod_stress.jsonl `e13bea64759a7cea67e0c512e8169f4e79978d7acd9d5e2ac2f5adf8ff6e79c6` (2,894 rows)

Independence: the implementation below is generic from the documented
mathematical semantics (relay + amendment + the house producer *laws*
in llmopt scratch/mathworld1_actionsem.py / _unprodsem.py, read as
spec text). It is never fixture-conditioned; parity is a measurement.

## Surface (INTERFACE_VERSION 8, additive)

```text
action_program:
  rule          (registry name string)
  site_kind     whole | Derivative | Integral | Limit
  site_ordinal  0-based, FIRST-PREORDER UNIQUE law (below)
  param_kind    none | u_choice | term_index | u_pair (u_pair = AXIOM
                EXTENSION, fenced: never valid in house interchange)
  param_index   0-based semantic parameter (-1 when none)
  param_index2  second factor index for u_pair only (-1 otherwise)

action_record: { action_program, child state }
```

C++: `include/ax/search/action.hpp` — `preorder_sites`,
`structured_successors`, `apply_program`. Python (`axiom_sym`):
`structured_successors(state, use_macros=True, deadline_ms=0)` →
`{rows: [{rule, site_kind, site_ordinal, param_kind, param_index,
param_index2, child}], expired}`. Every row verify_edge-certified,
exactly as `successors()`.

## Laws (frozen)

1. **Site ordinal** — structurally unique operator nodes of the kind,
   ranked by first occurrence in a preorder walk of Axiom's OWN tree
   (node before args, args in Axiom's stored canonical order), 0-based.
   This is deliberately NOT the legacy `sorted_atoms` count_ops-ascending
   order; legacy ordering is untouched. Structural duplicates (hash-consed
   `same()`) are ONE value-level site; rewrite semantics remain
   replace-every-occurrence (value-level), as in legacy `successors()`.
   Axiom canonical arg order may differ from SymPy stored order —
   site-ordinal mismatch vs the fixture is a MEASURED quantity.
2. **Nested Integral peel** stays rule semantics: a >1-limit Integral
   site fires rules on the synthesized innermost one-limit Integral and
   rewraps outer limits — identical to the legacy path. Nested/multi-
   limit and definite-integral legs remain FENCED (house-vacuous);
   exercised natively only by unit test.
3. **i_parts / u_choice** — the ordinal of the chosen u among ELIGIBLE
   x-dependent factors (du != 0) of the (inner) integrand Mul in stored
   arg order, 0-based. Attribution comes from the rule's own emission
   loop (thread-local trace armed only by the structured layer), never
   from child keys/hashes/sorting. The legacy pair-u branch (u = product
   of two factors, args>=3) is addressable only via the fenced `u_pair`
   extension (param_index, param_index2 = the two stored-order factor
   indices).
4. **i_unprod / term_index** — the ordinal of the additive term of the
   (inner) integrand Add attacked by the frozen rule, stored order,
   0-based (S3 law). Same trace attribution; the guess family/atom
   choice inside a term is NOT program content.
5. **Deterministic rules** (every other rule, and all whole-expression
   algebra moves) carry `param_kind = none` and must resolve to ONE
   accepted child per (rule, site); a (rule, site) resolving to >1
   distinct accepted child is a same-program/different-child collision —
   measured, never silently deduplicated.
6. **No Limit carrier exists in Axiom**: any fixture row with
   `site_kind = Limit` charges `unsupported_carrier` generically.
7. **Program identity** — fixture-row injectivity is NOT required:
   repeated (parent, program) rows are legal when they map to the same
   semantic child. The only required failure is same (parent, program)
   → DIFFERENT semantic children.
8. **Legacy freeze** — `successors()` semantics, ordering, caching, and
   byte behavior are unchanged when the structured surface is unused.
   The only edits inside legacy rule bodies are trace pushes that are
   no-ops unless the structured layer armed the thread-local trace.

## Transport / exclusion law

Parent and child expressions transport as sympy-1.14 sstr strings.
Admission (A1) = `parse(sstr)` succeeds AND `to_sstr(parse(sstr))`
round-trips byte-identical; divergence charges
`roundtrip_divergence`, parse failure charges `parse_failure`.
First-failed-stage charging; no silent drops; every row lands in
exactly one terminal bucket. Tier-A structural parity (parse both
sides, hash-consed `same()`) is the pass relation; Tier-B mathematical
equivalence (`verify_edge`/equivalence oracles) may DIAGNOSE a Tier-A
failure but never upgrades it. UNDECIDED never passes.

Denominators: CORE = 101 parent rows / 725 action rows (historical
(episode, step) multiplicity REPORTED SEPARATELY from unique
transported state identities — never silently deduplicated);
I_UNPROD-STRESS = 2,894 edges, term_index addressability/replay only,
never claimed as full legal-set parents.

## Qualification ladder (frozen before any fixture row is read)

- A0 fixture parent/action evidence read (denominator integrity: row
  counts + sha256 match the manifest pins above).
- A1 transport admitted (parse + byte round-trip).
- A2 native legal-child-set eligible: `structured_successors` runs on
  the admitted parent; the row's rule exists natively and its carrier
  is supported.
- A3 ActionProgram addressable: the fixture (rule, site_kind,
  site_ordinal, param) resolves to >=1 accepted native child.
- A4 program replay → house semantic child (Tier-A structural parity
  of the addressed child vs the fixture child).

Explicit counters (each row charges its FIRST failed stage):
`parse_failure`, `roundtrip_divergence`, `unsupported_carrier`,
`unsupported_rule`, `legal_set_child_mismatch` (measured on A1-admitted
parents: native distinct-child set vs fixture per-parent child set),
`site_ordinal_mismatch`, `u_choice_mismatch`, `term_index_mismatch`,
`unaddressable_program`, `same_program_diff_child_collision`,
`provenance_only_mismatch`, `undecided`. Ordinal/param mismatches are
MEASURED quantities (Axiom canonicalization may legitimately differ),
reported per-rule; they are not repaired by fixture special-casing.

## Pre-registered bars (falsifiable; frozen now)

1. BAR-LEGACY: the full existing ax_tests suite passes unchanged, and
   a byte-parity regression shows `successors()` output identical with
   the structured surface merely linked in (unused).
2. BAR-AGREE: on the native regression battery (unit tests, no fixture
   input), the structured surface's distinct child set equals legacy
   `successors()`'s over the shared supported domain.
3. BAR-REPLAY: `apply_program` on every native battery record is
   deterministic and returns that record's child.
4. BAR-SEMANTIC: the i_parts u_choice tests, i_unprod term_index
   tests, duplicate/value-level site test, nested-Integral peel test,
   and the first-preorder-vs-count_ops distinguishing test all pass.
5. BAR-FIXTURE-INTEGRITY: fixture files match the pinned sha256s and
   row counts (101/725/2894) at run time.
6. BAR-NO-REQUIRED-FAILURE: zero fixture rows where the same (parent,
   program) key maps to different semantic children under Axiom replay
   AND zero fixture-internal same-key/different-child rows.

Everything else fixture-side (admission rate, A2-A4 rates, per-rule
coverage, ordinal/u_choice/term_index mismatch rates, collision and
undecided counts) is MEASURED and reported, not barred.

## Harness

`scripts/action_abi_qual.py` (generic, schema-driven; strict about
unknown/missing fields — key-name plumbing may be adapted to the
fixture's actual JSON keys after exposure, semantics may not). Emits
`logs/action_abi/action_abi_qual.json` with the full ladder, counters,
per-rule tables, and separate core/stress sections.

## Status update (2026-08-25, measured run)

Contract frozen at 66661b9 BEFORE fixture exposure (rebased to
e8051d7 when the push met the remote's four MATHWORLD-desk docs
commits — identical tree deltas, docs-only remote side; every 66661b9
citation in this file and the relay reply maps to e8051d7); fixture then copied
to `data/llmopt/axfixture/` (sha256 verified against the pins above;
BAR-FIXTURE-INTEGRITY fires). Receipt:
`logs/action_abi/action_abi_qual.json` (force-added; data/ and *.jsonl
are ignored by convention).

Native bars: BAR-LEGACY fires (551 tests pass, 1 pre-existing skip for
an absent data file; byte-parity test green). BAR-AGREE, BAR-REPLAY,
BAR-SEMANTIC fire (8/8 ActionABI tests, first run). BAR-NO-REQUIRED-
FAILURE fires: 0 fixture-internal same-key/different-child rows
(distinct program keys 491/725, matching the house booking) and 0
axiom-side same-program/different-child collisions.

CORE (101 parent rows / 64 unique parent_id — multiplicity kept):
A1 admits 6/64 unique parents (6/101 rows); 58 unique parents charge
`roundtrip_divergence`, 0 parse failures. Action rows (725):
A4_PASS 7; roundtrip_divergence 703; unsupported_rule 11 (euler,
factor, together, i_heurisch — llmopt-only vocabulary, charged
generically); legal_set_child_mismatch 4 (cancel 2, expand 1,
i_usub 1); all ordinal/param/collision/unaddressable/undecided
counters 0 on the admitted domain. Legal-set measurement over the 6
admitted parents (shared native-rule domain): house 11 children,
axiom 21, shared 7 — axiom's legal set is a superset-leaning overlap
(i_parts u-enumeration and tranche-3 ansatz rules fire more moves
natively), measured not repaired.

I_UNPROD-STRESS (2,894 edges, separate denominator): A4_PASS 77;
roundtrip_divergence 2,711; term_index_mismatch 99;
site_ordinal_mismatch 7; every other counter 0 — in particular 0
unaddressable and 0 collisions on the admitted domain.

Tier-B DIAGNOSIS of the dominant `roundtrip_divergence` (sympy-1.14
sstr of sympify(axiom string) vs the house string; diagnosis only,
never upgrading Tier-A): ordering-only spelling divergence (same
SymPy expression, printer outside its pinned zoo envelope —
print_sstr.hpp is scoped "zoo, not sympy-general") accounts for 41/58
divergent core parents and 2,227/2,495 divergent unique stress
parents; genuine parse-time canonicalization change (e.g. numeric
coefficient distribution over Add, which alters the i_parts factor
list) accounts for 17 core / 268 stress. The ordinal mismatches on
admitted rows (99 term_index, 7 site_ordinal) are the anticipated
stored-arg-order divergence between Axiom's canonical order and
SymPy's srepr order — the relay's "scientific outcome to MEASURE".

READING: the structured ActionProgram ABI is BUILT, additive, and
sound on its native bars; interchange coverage is ADMISSION-LIMITED
by the sstr printer's zoo envelope, not by the ABI. The follow-up
rung with the largest measured payoff is a generic (non-fixture-
conditioned) extension of the sympy-order printer beyond the zoo:
Tier-B says it would lift unique-parent admission from 6/64 toward
47/64 core and from ~393 toward ~2,620/2,888 stress. Proposed to the
house in relay reply 2026-08-25-0; not built here (Tranche A fence).

### Dual-audit disclosures (second auditor, 2026-08-25; no BLOCKER/MAJOR)

- Charging order: child-sstr admission runs AFTER the A2 rule/carrier
  check, so a row failing both charges the rule counter (deterministic,
  single-bucket; stated here since the contract wording was ambiguous).
- Tier-A is implemented as canonical-sstr string equality of two
  axiom-parsed children — equivalent to hash-consed same() iff the
  printer is injective on canonical trees (both sides print through the
  same printer; proxy disclosed).
- Legal-set measurement table: house side filtered to native rules,
  axiom side is the full structured set — `axiom_only` is inflated by
  moves outside the shared domain (measured-only table; not a bar).
- i_unprod seen-dedup means a later term producing an identical
  antiderivative can never carry its own ordinal; such rows land in
  `term_index_mismatch` (measured, by design).
- run_rule catches std::exception only (parity with legacy fire());
  a non-std exception would leave the trace armed with no output
  effect. Unknown site_kind letters (unreachable on the pinned
  fixture) would crash rather than charge a generic counter, and a
  same-rule/different-kind residual would mislabel as
  site_ordinal_mismatch — both charge-taxonomy edges, never passes.

## Out of scope (fenced)

No NN/scorer, no Tranche B/C, no llmopt mutation, no legacy
`successors()` semantic change, no repair of parity by special-casing
fixture expressions. The existing (rule, rule_target, child)
MathWorld interchange/provenance work remains conceptually separate.
