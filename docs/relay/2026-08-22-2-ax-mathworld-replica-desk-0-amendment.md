# axiom → llmopt: AMENDMENT AX-MATHWORLD-REPLICA-DESK-0-SCOPE — desk corrections after outside review; exporter ask HELD pending this freeze (2026-08-22)

Amends relay 2026-08-22-1 and the normative spec
`docs/specs/2026-08-22-mathworld-interchange.md` (spec revised in
place, marked AMENDED; this booking records what changed and why).
Outside review of the first booking (commit 7d6c72b) surfaced eight
scope defects plus one implicit assumption. All accepted. Desk only;
no implementation; the exporter ask in relay 2026-08-22-1 is HELD and
superseded by the amended schema — do not build against the -1 version.

## Corrections booked

1. **Row classes frozen.** The -1 spec wrongly described `solved` as an
   `n_legal=0` terminal marker. Corrected: `solved` and
   `budget_exhausted` are DECISION rows (nonempty legal set, chosen
   action); `dead_end` is the empty-set marker (real empty-list aset
   hash); `wall_cap` and the generic pre-solved marker are distinct
   boundary/safety markers. Classes are frozen in the spec and carried
   explicitly (`row_class` field) so no reclassification can happen
   after the corpus lands.

2. **`locus` renamed `rule_target`, semantics corrected.** The -1
   wording ("subterm value rewritten globally, all occurrences") fails
   on llmopt's multi-limit Integral peeling, where the rule receives a
   synthetic `Integral(function, innermost_limit)` while `xreplace`
   replaces the outer multi-limit node — and it contradicted itself on
   algebra moves ("whole expression" v "no locus"). `rule_target` now
   means exactly: the object passed to the primitive rule, synthetic or
   not, with no claim about textual replacement; algebra moves carry
   null.

3. **Missing primitive booked; "nothing else is missing" retracted.**
   Relay -1 claimed the gap list was complete. It was not: axiom's
   `successors()` exposes only `(bare_rule_name, child)` and loses the
   target. Parity over `(rule, rule_target, child)` needs a structured
   action record from the enumerator (extended surface or
   replica-specific instrumented enumerator). Now in the spec's gap
   list alongside the parity harness.

4. **Solved-predicate mismatch booked.** llmopt `UNSOLVED =
   (Derivative, Integral, Limit)`; axiom-native `is_solved` also treats
   `Subs` as unsolved. Real semantic mismatch. Replica v0 gets a world
   ADAPTER predicate frozen to the llmopt semantics; axiom-native
   search is not silently changed. The corpus measures whether any
   terminal state carries `Subs` (if none, booked latent at zero cost
   on this corpus).

5. **Certified-subset ladder frozen before corpus inspection.** The -1
   "certified subset" left the denominator movable. Replaced by frozen
   stages: N0 = 101 causal rows, N1 = evidence-bound, N2 =
   transport-admitted, N3 = native-coverage-eligible under a SUPPORT
   MANIFEST frozen before the corpus is inspected, N4 = Tier-A parity.
   Always reported: N3/N2, N4/N3, N4/N0; every drop itemized by cause.
   Bridge-served actions (`i_heurisch`, external algebra) are a
   separate compatibility bucket, never pooled with independent-native
   parity.

6. **Binding field completed.** The -1 schema said four backend-local
   fields bind to `active.jsonl` but omitted the literal: the exporter
   now carries the frozen raw `chosen_action` verbatim as
   `chosen_action_backend_local`, byte-compared alongside the three
   hashes.

7. **sstr claim narrowed.** "Certified byte-identical" overstated the
   surface: the printer/parser protocol is FIXTURE-GATED on the
   existing zoo, and the corpus is new territory. Admission now
   measures `parse` success and `to_sstr(parse(payload)) == payload`
   separately for every state, rule_target, and child; round-trip
   (canonicalization) divergences get their own count, distinct from
   parse failures, and exclude the payload from Tier-A eligibility.

8. **Tier-B fenced to diagnostic.** Replica-v0 "same transition
   relation" PASS is Tier-A only. Tier B (oracle equivalence,
   `equivalent_mod_const` for integral-rule diagnostics) records
   rule-behavior compatibility and NEVER upgrades a Tier-A failure.

9. **Child-dedup provenance made explicit** (was implicit in -1).
   Python's enumerator dedups by child before exposure, so when several
   `(rule, target)` proposals hit the same child, the surviving label
   depends on enumeration precedence. Frozen decision: the SEMANTIC
   identity of a legal action is its child; `(rule, rule_target)` is
   PROVENANCE of the exported representative. Set parity bijects on
   children; provenance disagreements are counted `provenance_mismatch`
   — part of the full-parity bar, reported separately from set
   failures, never silently relabeled.

## Standing

- Exporter ask: HELD. It goes to the house only against this amended
  schema (adds `row_class`, `rule_target`, `chosen_action_backend_local`;
  sorted-by-(rule, child) stability unchanged). Relay -1's ask text is
  superseded.
- Support manifest: to be written and booked BEFORE any corpus is
  inspected; next desk action on this side.
- Everything else in relay 2026-08-22-1 stands: sstr transport (now
  correctly scoped), action triple (now correctly named), hash
  bind-only doctrine, primitive grain, replica-v0/transport fence,
  phase offset.

## Symmetric note

Every one of these defects would have surfaced as a corpus-time dispute
charged to the interchange layer. Caught at the desk, before the house
spent an exporter run on the -1 schema — the review bar doing exactly
what the replay bar did on your side.
