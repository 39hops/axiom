#!/usr/bin/env python3
"""Independent differential verification of axiom-oracle against Python/SymPy.

Testing-only script (keeps axiom's C++ STL-only runtime contract untouched).
"""
import json
import subprocess
import sys
import sympy as sp


def run_oracle(binary: str, rows: list[dict], emit_lean: bool = False):
    cmd = [binary, "-", "-"]
    lean_out = None
    if emit_lean:
        import tempfile
        tf = tempfile.NamedTemporaryFile(mode="r+", suffix=".jsonl", delete=False)
        lean_out = tf.name
        tf.close()
        cmd += ["--lean-cert", lean_out]
    payload = "\n".join(json.dumps(r) for r in rows) + "\n"
    proc = subprocess.run(
        cmd, input=payload, text=True, capture_output=True, check=True
    )
    results = [json.loads(line) for line in proc.stdout.strip().splitlines() if line]
    lean_rows = []
    if lean_out:
        with open(lean_out) as f:
            lean_rows = [json.loads(line) for line in f if line.strip()]
    return results, lean_rows


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: differential_oracle.py <path/to/axiom-oracle>", file=sys.stderr)
        return 2
    binary = sys.argv[1]

    cases = [
        # (id, lhs, rhs, expected_not_verdict_or_exact)
        ("poly_eq", "(x + 1)**2", "x**2 + 2*x + 1", "EQUIVALENT"),
        ("rat_eq", "(x**2 - 1)/(x - 1)", "x + 1", "EQUIVALENT"),
        ("neq_trig", "sin(x)", "cos(x)", "NOT_EQUIVALENT"),
        ("llong_min_pow", "2**(-9223372036854775808)", "1", "!EQUIVALENT"),
        ("zero_div_zero", "0/0", "0", "!EQUIVALENT"),
        (
            "cancel_trig",
            "sin(x + 1000000000)",
            "sin(1000000000)*cos(x) + cos(1000000000)*sin(x)",
            "!NOT_EQUIVALENT",
        ),
        ("x_div_x", "x/x", "1", "EQUIVALENT"),
    ]
    rows = [
        {"id": cid, "task": "equiv", "var": "x", "lhs": lhs, "rhs": rhs}
        for cid, lhs, rhs, _ in cases
    ]
    results, lean_rows = run_oracle(binary, rows, emit_lean=True)
    by_id = {r["id"]: r for r in results}
    lean_by_id = {r["id"]: r for r in lean_rows}

    for cid, lhs, rhs, expect in cases:
        v = by_id[cid]["verdict"]
        if expect.startswith("!"):
            forbidden = expect[1:]
            assert v != forbidden, f"{cid}: got forbidden {v}"
        else:
            assert v == expect, f"{cid}: expected {expect}, got {v}"

    # Verify Lean trust boundary on x/x = 1: must NOT be reflexive and MUST carry x != 0
    assert "x_div_x" in lean_by_id, "x/x = 1 should emit a non-reflexive Lean cert"
    xc = lean_by_id["x_div_x"]
    assert xc["reflexive"] is False, f"x/x collapsed to rfl: {xc}"
    assert "x ≠ 0" in xc["lean"], f"x/x dropped nonzero hypothesis: {xc}"

    # Differential check of derivatives against SymPy
    x = sp.Symbol("x")
    diff_exprs = [
        "x**3 + 2*x - 5",
        "sin(x)*cos(x)",
        "exp(x**2)",
        "log(x**2 + 1)",
        "atan(3*x)",
    ]
    diff_rows = [
        {"id": f"d{i}", "task": "diff", "var": "x", "expr": s}
        for i, s in enumerate(diff_exprs)
    ]
    dres, _ = run_oracle(binary, diff_rows)
    for i, s in enumerate(diff_exprs):
        got = sp.sympify(dres[i]["result"])
        ref = sp.diff(sp.sympify(s), x)
        assert sp.simplify(got - ref) == 0, f"diff({s}): got {got}, ref {ref}"

    print(f"differential_oracle: {len(cases)} equiv + {len(diff_exprs)} diff checks PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
