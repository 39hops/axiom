#!/usr/bin/env python3
"""AX-MATHCYBER-ACTION-ABI-0 qualification harness (Tranche A).

Contract + prereg: docs/specs/2026-08-25-mathcyber-action-abi.md
(frozen at 66661b9 BEFORE fixture exposure). Generic, schema-driven:
runs the frozen A0-A4 ladder with first-failed-stage charging over the
llmopt ActionProgram interchange fixture. Never fixture-conditioned.

Transport mappings (plumbing, fixed at exposure time; semantics frozen):
  site_kind letters W/D/I/L <-> whole/Derivative/Integral/Limit;
  whole rows carry site_ordinal -1 house-side, 0 axiom-side (no
  ordinal exists for a whole-expression move; equated).

Usage:
    python3.12 scripts/action_abi_qual.py data/llmopt/axfixture \
        [--out logs/action_abi/action_abi_qual.json]
"""
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import axiom_sym as ax  # noqa: E402

PINS = {  # frozen in the contract; BAR-FIXTURE-INTEGRITY
    "parents.jsonl":
        "bc15cacd3d52ab64921acb4b63427b3f6e493c7595d2111a7b490dbc5fdce4aa",
    "actions.jsonl":
        "829b2cd044ad1f410176ce3b8f46af63065d4a866240253b06163a50255d8111",
    "unprod_stress.jsonl":
        "e13bea64759a7cea67e0c512e8169f4e79978d7acd9d5e2ac2f5adf8ff6e79c6",
}
COUNTS = {"parents.jsonl": 101, "actions.jsonl": 725,
          "unprod_stress.jsonl": 2894}
KIND = {"W": "whole", "D": "Derivative", "I": "Integral", "L": "Limit"}
NATIVE_RULES = {  # axiom registry (default_rules + tranches 2/3)
    "d_const", "d_x", "d_sum", "d_product", "d_power", "d_chain_table",
    "d_quotient", "d_const_factor",
    "i_const", "i_power", "i_sum", "i_const_factor", "i_table", "i_usub",
    "i_parts", "i_apart", "i_log_power", "i_transcend_div",
    "i_inverse_trig", "i_sqrt_basis", "i_cyclic", "i_unprod",
    "i_ansatz_exp", "i_linear_basis",
    "cancel", "expand", "subs_eval",
}
COUNTERS = [
    "parse_failure", "roundtrip_divergence", "unsupported_carrier",
    "unsupported_rule", "legal_set_child_mismatch",
    "site_ordinal_mismatch", "u_choice_mismatch", "term_index_mismatch",
    "unaddressable_program", "same_program_diff_child_collision",
    "provenance_only_mismatch", "undecided",
]


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_jsonl(p):
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]


def admit(sstr):
    """A1 transport law: parse + byte round-trip -> (expr|None, why)."""
    try:
        e = ax.parse_sstr(sstr)
    except Exception:
        return None, "parse_failure"
    if str(e) != sstr:
        return None, "roundtrip_divergence"
    return e, None


class Enumerator:
    """structured_successors, cached per parent sstr."""

    def __init__(self, deadline_ms=60000):
        self.cache = {}
        self.deadline_ms = deadline_ms

    def rows(self, sstr, e):
        if sstr in self.cache:
            return self.cache[sstr]
        out = ax.structured_successors(e, True, self.deadline_ms)
        rows = None if out["expired"] else out["rows"]
        self.cache[sstr] = rows
        return rows  # None = censored (undecided), never a fact


def prog_key(row):
    """Program identity under the transport mapping (whole ordinal
    equated across the -1/0 spelling)."""
    kind = KIND[row["site_kind"]]
    ordinal = 0 if kind == "whole" else row["site_ordinal"]
    return (row["rule"], kind, ordinal, row["param_kind"],
            row["param_index"])


def ax_prog_key(r):
    return (r["rule"], r["site_kind"], r["site_ordinal"], r["param_kind"],
            r["param_index"])


def classify(row, parent_e, ax_rows, charge):
    """Frozen classification (contract ladder): returns the terminal
    bucket for one action row given the parent's axiom records."""
    kind = KIND[row["site_kind"]]
    if kind == "Limit":
        return charge("unsupported_carrier")
    if row["rule"] not in NATIVE_RULES:
        return charge("unsupported_rule")
    # A2 passed structurally; child transport next
    child_e, why = admit(row["child_sstr"])
    if child_e is None:
        return charge(why)
    if ax_rows is None:
        return charge("undecided")  # censored enumeration
    want = prog_key(row)
    exact = [r for r in ax_rows if ax_prog_key(r) == want]
    if exact:
        kids = {str(r["child"]) for r in exact}
        if len(kids) > 1:
            return charge("same_program_diff_child_collision")
    # Tier-A structural parity: hash-consed equality via canonical sstr
    child_s = str(child_e)
    matching = [r for r in ax_rows if str(r["child"]) == child_s]
    if not matching:
        return charge("legal_set_child_mismatch")
    if any(ax_prog_key(r) == want for r in matching):
        return charge("A4_PASS")
    # child present, addressed differently -> mismatch taxonomy
    same_rule = [r for r in matching if r["rule"] == row["rule"]]
    if not same_rule:
        return charge("provenance_only_mismatch")
    same_rk = [r for r in same_rule if r["site_kind"] == want[1]]
    if same_rk and all(r["site_ordinal"] != want[2] for r in same_rk):
        return charge("site_ordinal_mismatch")
    if row["param_kind"] == "u_choice":
        return charge("u_choice_mismatch")
    if row["param_kind"] == "term_index":
        return charge("term_index_mismatch")
    return charge("site_ordinal_mismatch")


def main():
    apr = argparse.ArgumentParser()
    apr.add_argument("fixture_dir")
    apr.add_argument("--out", default="logs/action_abi/action_abi_qual.json")
    args = apr.parse_args()
    fdir = Path(args.fixture_dir)

    report = {"interface_version": ax.INTERFACE_VERSION,
              "git_sha": getattr(ax, "GIT_SHA", "?"),
              "integrity": {}, "core": {}, "stress": {}}

    # ---- A0 / BAR-FIXTURE-INTEGRITY
    ok = True
    for name, pin in PINS.items():
        h = sha256(fdir / name)
        n = len(load_jsonl(fdir / name))
        report["integrity"][name] = {"sha256": h, "rows": n,
                                     "pin_ok": h == pin,
                                     "count_ok": n == COUNTS[name]}
        ok = ok and h == pin and n == COUNTS[name]
    report["integrity"]["BAR_FIXTURE_INTEGRITY"] = ok
    if not ok:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))
        print("FIXTURE INTEGRITY FAILED")
        return 1

    parents = load_jsonl(fdir / "parents.jsonl")
    actions = load_jsonl(fdir / "actions.jsonl")
    stress = load_jsonl(fdir / "unprod_stress.jsonl")
    enum = Enumerator()

    # ---- CORE: parent admission (101 historical rows / unique states)
    padmit = {}  # parent_id -> (expr|None, why)
    for p in parents:
        if p["parent_id"] not in padmit:
            padmit[p["parent_id"]] = admit(p["state_sstr"]) + (
                p["state_sstr"],)
    uniq = len(padmit)
    admitted = {pid: v for pid, v in padmit.items() if v[0] is not None}
    report["core"]["parents"] = {
        "rows": len(parents), "unique_parent_id": uniq,
        "row_multiplicity_note":
            "historical (episode, step) multiplicity kept; unique "
            "transported identities reported separately, never deduped "
            "out of the booked denominator",
        "A1_admitted_unique": len(admitted),
        "A1_admitted_rows": sum(
            1 for p in parents if p["parent_id"] in admitted),
        "admission_fail_by": dict(Counter(
            v[1] for v in padmit.values() if v[0] is None)),
    }

    # fixture-internal required-failure scan (BAR-NO-REQUIRED-FAILURE)
    bykey = defaultdict(set)
    for a in actions:
        bykey[(a["parent_id"],) + prog_key(a)].add(a["child_hash"])
    fixture_internal_collisions = sum(
        1 for v in bykey.values() if len(v) > 1)
    distinct_program_keys = len(bykey)

    # ---- CORE action ladder (725 rows, first-failed-stage)
    counts = Counter()
    per_rule = defaultdict(Counter)
    ax_collisions_on_admitted = 0

    def charge_mk(rule):
        def charge(bucket):
            counts[bucket] += 1
            per_rule[rule][bucket] += 1
            return bucket
        return charge

    for a in actions:
        charge = charge_mk(a["rule"])
        pe, why, psstr = padmit[a["parent_id"]]
        if pe is None:
            charge(why)
            continue
        rows = enum.rows(psstr, pe)
        b = classify(a, pe, rows, charge)
        if b == "same_program_diff_child_collision":
            ax_collisions_on_admitted += 1
    report["core"]["actions"] = {
        "rows": len(actions),
        "A4_PASS": counts["A4_PASS"],
        "counters": {c: counts[c] for c in COUNTERS},
        "per_rule": {r: dict(c) for r, c in sorted(per_rule.items())},
        "distinct_program_keys": distinct_program_keys,
        "fixture_internal_same_key_diff_child":
            fixture_internal_collisions,
        "axiom_same_program_diff_child": ax_collisions_on_admitted,
    }
    report["core"]["BAR_NO_REQUIRED_FAILURE"] = (
        fixture_internal_collisions == 0 and ax_collisions_on_admitted == 0)

    # legal-set parity measurement (A1-admitted parents, shared
    # supported rule domain: house rows with native rules)
    hs = defaultdict(set)
    for a in actions:
        if a["rule"] in NATIVE_RULES and a["parent_id"] in admitted:
            ce, _ = admit(a["child_sstr"])
            if ce is not None:
                hs[a["parent_id"]].add(str(ce))
    legal = {"parents_compared": len(hs), "house_children": 0,
             "axiom_children": 0, "shared": 0, "house_only": 0,
             "axiom_only": 0}
    for pid, house in hs.items():
        pe, _, psstr = padmit[pid]
        rows = enum.rows(psstr, pe)
        axset = set() if rows is None else {
            str(r["child"]) for r in rows}
        legal["house_children"] += len(house)
        legal["axiom_children"] += len(axset)
        legal["shared"] += len(house & axset)
        legal["house_only"] += len(house - axset)
        legal["axiom_only"] += len(axset - house)
    report["core"]["legal_set_measurement"] = legal

    # ---- I_UNPROD-STRESS (2,894 edges; separate denominator)
    sc = Counter()

    def scharge(bucket):
        sc[bucket] += 1
        return bucket

    senum = Enumerator()
    for r in stress:
        pe, why = admit(r["cur"])
        if pe is None:
            scharge(why)
            continue
        rows = senum.rows(r["cur"], pe)
        classify(r, pe, rows, scharge)
    report["stress"] = {
        "rows": len(stress),
        "A4_PASS": sc["A4_PASS"],
        "counters": {c: sc[c] for c in COUNTERS},
        "denominator_note":
            "term_index replay/addressability only — never full "
            "legal-set parents",
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in
                      ("core", "stress")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
