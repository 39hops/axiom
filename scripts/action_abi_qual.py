#!/usr/bin/env python3
"""AX-MATHCYBER-ACTION-ABI-0 qualification harness (Tranche A).

Contract + prereg: docs/specs/2026-08-25-mathcyber-action-abi.md.
Generic, schema-driven: consumes the frozen llmopt ActionProgram
interchange fixture (parents.jsonl / actions.jsonl / unprod_stress.jsonl
+ axfixture_manifest.json) and runs the frozen A0-A4 ladder with
first-failed-stage charging. Never fixture-conditioned: every decision
is made by the documented laws through the axiom_sym structured surface.

Usage:
    python3 scripts/action_abi_qual.py <fixture_dir> [--out <json>]

Key-name plumbing (which JSON field carries the parent sstr, etc.) may
be adapted to the fixture's actual keys after exposure; semantics may
not. Unknown param_kind values, site_kinds, or rules charge their
generic counters — never a special case.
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
CANON_PARAMS = {"none", "u_choice", "term_index"}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_jsonl(p: Path):
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]


def admit(sstr: str):
    """A1 transport law: parse + byte round-trip. -> (expr|None, why)."""
    try:
        e = ax.parse_sstr(sstr)
    except Exception:
        return None, "parse_failure"
    if str(e) != sstr:  # module __str__ is the sympy-sstr printer
        return None, "roundtrip_divergence"
    return e, None


def main() -> int:
    apr = argparse.ArgumentParser()
    apr.add_argument("fixture_dir")
    apr.add_argument("--out", default="logs/action_abi/action_abi_qual.json")
    args = apr.parse_args()
    fdir = Path(args.fixture_dir)

    report = {"interface_version": ax.INTERFACE_VERSION,
              "git_sha": getattr(ax, "GIT_SHA", "?"),
              "integrity": {}, "core": {}, "stress": {}}

    # ---- BAR-FIXTURE-INTEGRITY
    ok = True
    for name, pin in PINS.items():
        h = sha256(fdir / name)
        rows = len(load_jsonl(fdir / name))
        report["integrity"][name] = {"sha256": h, "rows": rows,
                                     "pin_ok": h == pin,
                                     "count_ok": rows == COUNTS[name]}
        ok = ok and h == pin and rows == COUNTS[name]
    report["integrity"]["BAR_FIXTURE_INTEGRITY"] = ok

    # The ladder proper is filled in at fixture-exposure time against the
    # actual row keys; the stage machine below is frozen NOW:
    #   charge = first failed stage of
    #   [A1 admit(parent)] ->
    #   [A2 rule native + carrier supported; legal-set comparison] ->
    #   [A3 program addressable in structured_successors rows] ->
    #   [A4 addressed child Tier-A same() as admitted fixture child]
    # counters: parse_failure roundtrip_divergence unsupported_carrier
    #   unsupported_rule legal_set_child_mismatch site_ordinal_mismatch
    #   u_choice_mismatch term_index_mismatch unaddressable_program
    #   same_program_diff_child_collision provenance_only_mismatch
    #   undecided
    report["core"]["status"] = "SKELETON — run after fixture exposure"
    report["stress"]["status"] = "SKELETON — run after fixture exposure"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report["integrity"], indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
