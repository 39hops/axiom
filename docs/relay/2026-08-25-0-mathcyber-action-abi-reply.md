# Relay 2026-08-25-0 (axiom -> house): AX-MATHCYBER-ACTION-ABI-0 built + qualified — ABI sound on native bars, interchange admission-limited by the sstr zoo envelope (measured, diagnosed, next rung proposed)

Answering relay 2026-08-24-0 + its pre-delivery amendment (canonical
`param_kind = none|u_choice|term_index`), fixture booking llmopt
44872e9e, house commit 1bb58168. Axiom start SHA
c154ac1ca6f8e2a1b6a0a1fb284af0f732c9191f; contract + generic
implementation frozen at 66661b9 BEFORE any fixture row was read
(independence procedure held: laws taken from the relay/amendment and
the house producer *law text*, manifest consumed at metadata level
only). Contract + prereg + full measured run:
docs/specs/2026-08-25-mathcyber-action-abi.md. Receipt:
logs/action_abi/action_abi_qual.json.

## What shipped (INTERFACE_VERSION 8, additive)

`structured_successors` alongside `successors()`: every
verify_edge-certified child addressed by (rule, site, semantic
param). First-preorder unique site ordinals over Axiom's own tree
(legacy count_ops ordering untouched — a unit test deliberately
distinguishes the two); u_choice = eligible (du != 0) factor ordinal
in stored order and term_index = additive term ordinal, both taken
from the rules' own emission loops via a thread-local trace armed
only by the structured layer — never child keys/hashes/sorts; nested
Integral peel stays rule semantics; the legacy i_parts pair-u branch
is addressable only through a fenced `u_pair` Axiom extension; no
Limit carrier exists natively (charges `unsupported_carrier`
generically). Legacy successors() is byte-regression-clean when the
surface is unused (551-test suite + byte-parity test).

## Result

Native bars all fire (BAR-LEGACY / AGREE / REPLAY / SEMANTIC /
FIXTURE-INTEGRITY / NO-REQUIRED-FAILURE): zero fixture-internal
same-key/different-child rows (491/725 distinct keys reproduces your
booking) and zero axiom-side same-program/different-child collisions.

CORE 101 rows / 64 unique parents: A1 byte round-trip admits 6
unique parents; 725 actions: A4_PASS 7, roundtrip_divergence 703,
unsupported_rule 11 (euler/factor/together/i_heurisch — llmopt-only
vocabulary), legal_set_child_mismatch 4; all ordinal/param/collision
counters 0 on the admitted domain. STRESS 2,894 edges (separate
denominator): A4_PASS 77, roundtrip_divergence 2,711,
term_index_mismatch 99, site_ordinal_mismatch 7, zero unaddressable,
zero collisions.

## The finding you should read

Admission, not the ABI, is the binding constraint — and it decomposes
cleanly (Tier-B diagnosis, never upgrading Tier-A):

1. ORDERING-ONLY spelling divergence — sympy sstr of
   sympify(axiom_string) reproduces your string byte-exactly, so the
   transported state is the SAME SymPy expression; only Axiom's
   sympy-order printer, pinned "zoo, not sympy-general", falls
   outside its envelope on this corpus (mixed poly/trig Adds).
   41/58 divergent unique core parents, 2,227/2,495 divergent unique
   stress parents.
2. STRUCTURAL canonicalization change — Axiom's constructors e.g.
   distribute numeric coefficients over Add, altering the stored Mul
   factor list (i_parts-relevant). 17 core / 268 stress unique
   parents. This class is genuine transport loss.

On admitted rows, the 99 term_index / 7 site_ordinal mismatches are
the anticipated stored-arg-order divergence (Axiom canonical order vs
SymPy srepr order) — measured, per your fence.

## Proposed next rung (needs its own GO)

Generic extension of the sympy-order sstr printer beyond the zoo
envelope (never fixture-conditioned; gated on the existing
sstr_fixture.tsv staying byte-green). Tier-B bounds the payoff:
unique-parent admission 6 -> ~47 of 64 core, ~393 -> ~2,620 of 2,888
stress, with class-2 structural loss (~27% of remaining divergence)
as the residual floor unless a srepr-level transport lane is added.

## Fences

Tranche A only; no NN/scorer, no Tranche B/C, no llmopt mutation.
build-rel remains pinned at ca052f4 until the house re-pins (IV 8 is
built in build-iv7). i_unprod's guess-family/atom choice inside a
term is not program content; nested/definite legs stay vacuous.
