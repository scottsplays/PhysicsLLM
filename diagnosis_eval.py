"""How well does the answer checker (checker.py) recognize correct answers and name the kind of mistake?

Test cases are built from real problem steps (the 13 hand-written practice problems, plus any cached
workbook step plans on this computer) by injecting errors of a known kind into the correct answer:

  units       the number for another unit of the same quantity (e.g. cm typed while m is selected),
              or off by a power of ten (x1000, x0.001, x100)
  algebraic   a factor of 2 or 4 (x2, x0.5, x4), or squared instead of square-rooted;
              for formulas: a factor of 2, a sign, a wrong power
  numerical   a small arithmetic slip (x1.07, x0.93)
  conceptual  the right size with the wrong sign (direction); for formulas a missing quantity
plus correct answers written differently (other units, rearranged or Unicode formulas, alternative
variables such as m*omega^2*r for m*v^2/r), which must be accepted.

This measures the checker against its own error model. It shows coverage and consistency, not how well
it labels real students' mistakes; that would need labeled student answers.

    python diagnosis_eval.py        # writes evaluation/diagnosis_eval/cases.csv and summary.json
"""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import checker
import study_builtin as B
import study_engine as E
import units

HERE = Path(__file__).resolve().parent
OUT = HERE / "evaluation" / "diagnosis_eval"


def fmt(x):
    return f"{x:.6g}"


def number_cases(step):
    want = float(step["answer"])
    if want == 0:
        return []
    u = step.get("unit") or None
    cases = [("correct", fmt(want), u, "plain value")]
    for label, factor in [c for c in (units.choices(u) if u else []) if abs(c[1] - 1) > 1e-9][:2]:
        cases.append(("correct", fmt(want / factor), label, f"same value in {label}"))
        cases.append(("units", fmt(want / factor), u, f"{label} number with {u} selected"))
    cases += [("units", fmt(want * 1000), u, "x1000"), ("units", fmt(want / 1000), u, "x0.001"),
              ("units", fmt(want * 100), u, "x100"),
              ("algebraic", fmt(want * 2), u, "x2"), ("algebraic", fmt(want / 2), u, "x0.5"),
              ("algebraic", fmt(want * 4), u, "x4"),
              ("numerical", fmt(want * 1.07), u, "x1.07"), ("numerical", fmt(want * 0.93), u, "x0.93"),
              ("conceptual", fmt(-want), u, "sign flipped"),
              # two slips at once: the rules can only name one, so these show the limits (no single right label)
              ("combined", fmt(want * 2000), u, "x2 and x1000"), ("combined", fmt(-want * 2), u, "x2 and sign"),
              ("combined", fmt(want * 1.07 * 100), u, "slip and x100")]
    if want > 0 and abs(want - 1) > 0.2:
        cases.append(("algebraic", fmt(want * want), u, "squared"))
    return cases


FORMULA_CASES = [   # (expected, student, true kind or "correct", note)
    ("m*v^2/r", "mv²/r", "correct", "unicode power, juxtaposed letters"),
    ("m*v^2/r", "\\frac{m v^2}{r}", "correct", "LaTeX"),
    ("m*v^2/r", "m*ω^2*r", "correct", "alternative variables: v = ωr"),
    ("m*v^2/r", "v^2/r", "conceptual", "missing m"),
    ("m*v^2/r", "2*m*v^2/r", "algebraic", "factor 2"),
    ("m*v^2/r", "-m*v^2/r", "algebraic", "sign"),
    ("m*v^2/r", "m*v/r", "algebraic", "wrong power of v"),
    ("m*v/(q*B)", "mv/qB", "correct", "juxtaposed letters"),
    ("m*v/(q*B)", "q*B/(m*v)", "algebraic", "inverted"),
    ("m*v/(q*B)", "m*v/q", "conceptual", "missing B"),
    ("sqrt(2*g*h)", "(2gh)^(1/2)", "correct", "power one half"),
    ("sqrt(2*g*h)", "2*g*h", "algebraic", "forgot the square root"),
    ("sqrt(2*g*h)", "sqrt(g*h)", "algebraic", "factor √2"),
    ("1/2*m*v^2", "p^2/(2m)", "correct", "alternative variables: p = mv"),
    ("1/2*m*v^2", "m*v^2", "algebraic", "missing ½"),
    ("2*pi*sqrt(m/k)", "2π√(m/k)", "correct", "unicode π and √"),
    ("2*pi*sqrt(m/k)", "2*pi*sqrt(k/m)", "algebraic", "inverted ratio"),
    ("2*pi*sqrt(m/k)", "2*pi/ω", "correct", "alternative variables: ω = √(k/m)"),
    ("g*sin(θ)", "g sin θ", "correct", "spaces"),
    ("g*sin(θ)", "g*cos(θ)", "algebraic", "cos instead of sin"),
    ("k*q1*q2/r^2", "k q1 q2 / r^2", "correct", "subscripts as names"),
    ("k*q1*q2/r^2", "k*q1*q2/r", "algebraic", "1/r instead of 1/r²"),
]


def steps_to_test():
    out = []
    for p in B.BUILTIN:
        for s in p["steps"]:
            if s["answer_type"] == "number":
                out.append((p["id"], s))
    cache = HERE / "evaluation" / "study_cache"
    for f in sorted(cache.glob("*.json")) if cache.exists() else []:
        try:
            plan = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            continue
        for s in plan.get("steps", []):
            if s.get("answer_type") == "number":
                out.append((f.stem, s))
    return out


def run():
    rows = []
    for pid, step in steps_to_test():
        for truth, ans, unit, note in number_cases(step):
            r = checker.check_detail(step, ans, unit=unit)
            rows.append({"source": pid, "type": "number", "truth": truth, "answer": ans, "unit": unit or "",
                         "note": note, "accepted": r.ok, "predicted": "correct" if r.ok else (r.kind or "unknown"),
                         "message": r.message})
    for exp, ans, truth, note in FORMULA_CASES:
        step = {"answer_type": "short", "answer": exp, "prompt": ""}
        r = checker.check_detail(step, ans)
        rows.append({"source": "formula set", "type": "formula", "truth": truth, "answer": ans, "unit": "",
                     "note": note, "accepted": r.ok, "predicted": "correct" if r.ok else (r.kind or "unknown"),
                     "message": r.message})
    return rows


def summarize(rows):
    def acc(rs):
        return {"n": len(rs), "correct": sum(r["truth"] == r["predicted"] for r in rs)}
    combined = [r for r in rows if r["truth"] == "combined"]
    rows = [r for r in rows if r["truth"] != "combined"]
    by_truth = defaultdict(list)
    for r in rows:
        by_truth[(r["type"], r["truth"])].append(r)
    confusion = Counter((r["truth"], r["predicted"]) for r in rows)
    right = [r for r in rows if r["truth"] == "correct"]
    wrong = [r for r in rows if r["truth"] != "correct"]
    return {
        "cases": len(rows), "steps": len({(r["source"]) for r in rows if r["type"] == "number"}),
        "overall": acc(rows),
        "correct_accepted": sum(r["accepted"] for r in right), "correct_total": len(right),
        "wrong_rejected": sum(not r["accepted"] for r in wrong), "wrong_total": len(wrong),
        "by_kind": {f"{t}|{k}": acc(v) for (t, k), v in sorted(by_truth.items())},
        "confusion": {f"{a}|{b}": n for (a, b), n in sorted(confusion.items())},
        "sympy": _has_sympy(),
        "combined_slips": {"n": len(combined), "rejected": sum(not r["accepted"] for r in combined),
                           "labels": dict(Counter(r["predicted"] for r in combined))},
    }


def _has_sympy():
    try:
        import sympy  # noqa: F401
        return True
    except ImportError:
        return False


def main():
    rows = run()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "cases.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    s = summarize(rows)
    (OUT / "summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    print(f"{s['cases']} cases from {s['steps']} problem sources (SymPy: {s['sympy']})")
    print(f"correct answers accepted: {s['correct_accepted']}/{s['correct_total']}   "
          f"wrong answers rejected: {s['wrong_rejected']}/{s['wrong_total']}   "
          f"kind named right: {s['overall']['correct']}/{s['overall']['n']}")
    c = s["combined_slips"]
    print(f"two slips at once: {c['rejected']}/{c['n']} rejected, labeled as {c['labels']}")
    for k, v in s["by_kind"].items():
        print(f"  {k:22s} {v['correct']}/{v['n']}")
    return s


if __name__ == "__main__":
    main()
