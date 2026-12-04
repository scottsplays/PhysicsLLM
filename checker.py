"""Answer checking with a diagnosis of what went wrong.

check_detail(step, answer, ...) -> Result(ok, message, kind, verified_by)

  ok           True / False
  message      feedback for the student (never states the answer)
  kind         for a wrong answer, the kind of mistake:
                 "units"       right physics and arithmetic, wrong unit or power of ten from a unit conversion
                 "numerical"   arithmetic or rounding slip (close, or a constant like g = 10 instead of 9.8)
                 "algebraic"   right quantities, wrong algebra (a factor of 2, a sign, a power)
                 "conceptual"  wrong idea: wrong choice, missing quantity, or no common slip explains it
                 "format"      the answer couldn't be read
               None when correct or when the kind can't be told
  verified_by  how the verdict was reached: "answer key", "numeric check with units", "SymPy",
               "exact match", or "AI grader" (the only unverified one)

Diagnosis is rule-based (no model), so it is reproducible and testable; see tests and diagnosis_eval.py.
"""
import math
import re
from dataclasses import dataclass

KINDS = {"conceptual": "Concept", "algebraic": "Algebra", "numerical": "Arithmetic", "units": "Units",
         "format": "Format"}
KIND_TIPS = {
    "conceptual": "Revisit which principle applies before calculating: draw the situation and list what you know.",
    "algebraic": "Solve symbolically first, then check each factor, sign and power before plugging in numbers.",
    "numerical": "Recompute carefully, keep 3 significant figures, and use g = 9.8 m/s².",
    "units": "Convert everything to SI units first and write the unit after every number.",
    "format": "Enter a plain number like 4.9 or 2.0e6, or a formula like m*v^2/r.",
}


@dataclass
class Result:
    ok: bool
    message: str
    kind: str = None
    verified_by: str = None

    def __iter__(self):            # so `ok, msg = check(...)` keeps working
        return iter((self.ok, self.message))

    def __getitem__(self, i):
        return (self.ok, self.message)[i]

    def __eq__(self, other):
        if isinstance(other, tuple):
            return (self.ok, self.message) == other
        return isinstance(other, Result) and (self.ok, self.message, self.kind) == (other.ok, other.message,
                                                                                    other.kind)


# ------------------------------------------------------------------ numbers

def _close(x, y, tol):
    return abs(x - y) <= tol * abs(y) if y != 0 else abs(x) <= 1e-9


def diagnose_number(x, want, tol=0.03, raw=None, unit=None, step_unit=None):
    """x: the student's value in the step's unit; raw: as typed (in `unit`). Returns (kind, message)."""
    if want == 0:
        return "conceptual", "Not quite. Think about whether this quantity should be zero."
    # 1) the typed number is right for another unit than the one picked
    if raw is not None and step_unit:
        import units
        for label, factor in units.choices(step_unit):
            if label != unit and _close(raw * factor, want, tol):
                return "units", f"Your number would be right in {label}, but you picked {unit or step_unit}."
    ratio = x / want if want else 0
    if ratio and _close(abs(ratio), 1, tol):
        return "conceptual", "Right size, wrong sign: think about the direction."
    if ratio > 0:
        k = math.log10(ratio)
        if abs(k - round(k)) < 0.013 and round(k) != 0:
            return "units", (f"Right digits, wrong power of ten (off by 10^{round(k)}): check unit conversions "
                             "(cm, g, µC, km/h…).")
    for f, what in ((2, "a factor of 2"), (0.5, "a factor of 2"), (4, "a factor of 4"), (0.25, "a factor of 4"),
                    (math.sqrt(2), "a factor of √2"), (1 / math.sqrt(2), "a factor of √2"),
                    (math.pi, "a factor of π"), (1 / math.pi, "a factor of π"),
                    (2 * math.pi, "a factor of 2π"), (1 / (2 * math.pi), "a factor of 2π")):
        if ratio and _close(ratio, f, tol):
            return "algebraic", f"Off by {what}: check for a missing ½, a square, or 2π."
    if x > 0 and want > 0 and (_close(x, want * want, tol) or _close(x * x, want, tol)):
        return "algebraic", "That looks like a square where you need a square root (or the other way round)."
    if ratio and _close(ratio, 9.8 / 10, 0.01) or ratio and _close(ratio, 10 / 9.8, 0.01):
        return "numerical", "Very close: did you use g = 10 instead of 9.8 m/s²?"
    if ratio and abs(ratio - 1) <= max(0.12, 4 * tol):
        return "numerical", "Close, but not within rounding: recheck the arithmetic and keep 3 significant figures."
    return "conceptual", "That doesn't match any common slip: recheck which equation or principle applies."


# ------------------------------------------------------------------ formulas (SymPy)

def _sympy_pair(student, expected, positive=True):
    """Both answers as SymPy expressions over shared symbols, or None if either can't be read."""
    import ast
    import study_engine as E
    try:
        import sympy as sp
    except ImportError:
        return None
    try:
        sa, sb = E._sym_prepare(student), E._sym_prepare(expected)
        a0, b0 = ast.parse(sa, mode="eval"), ast.parse(sb, mode="eval")
        names = E._sym_names(a0) | E._sym_names(b0)
        atoms = {n for n in names if len(n) == 1} | (E._sym_names(a0) & E._sym_names(b0))
        sa, sb = E._split_names(sa, atoms), E._split_names(sb, atoms)
        names = E._sym_names(ast.parse(sa, mode="eval")) | E._sym_names(ast.parse(sb, mode="eval"))
    except SyntaxError:
        return None
    local = {n: (sp.Symbol(n, positive=True) if positive else sp.Symbol(n)) for n in names}
    local.update({"pi": sp.pi, "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "exp": sp.exp,
                  "ln": sp.log, "log": lambda x: sp.log(x, 10), "abs": sp.Abs})
    try:
        from sympy.parsing.sympy_parser import parse_expr
        return sp, parse_expr(sa, local_dict=local), parse_expr(sb, local_dict=local)
    except Exception:  # noqa: BLE001 - anything SymPy can't read is "undecided"
        return None


# Standard relations a student may use instead of the expected variables (alternative valid methods).
RELATIONS = ["ω = v/r", "ω = 2*pi/T", "ω = 2*pi*f", "ω = sqrt(k/m)", "ω = sqrt(g/L)", "f = 1/T", "v = ω*r", "p = m*v", "K = m*v^2/2",
             "a = v^2/r", "F = m*a", "W = m*g", "τ = r*F", "L = I*ω", "V = I*R", "P = I*V", "q = C*V",
             "λ = v/f", "v = λ*f", "E = F/q", "U = m*g*h"]


def _via_relations(sp, a, b):
    """If substituting one or two standard relations makes the answers equal, return those relations."""
    import itertools
    rels = []
    for rel in RELATIONS:
        lhs, rhs = (x.strip() for x in rel.split("="))
        sym = next((s for s in (a.free_symbols | b.free_symbols) if str(s) == lhs), None)
        if sym is None:
            continue
        loc = {str(s): s for s in a.free_symbols | b.free_symbols}
        loc.update({"pi": sp.pi})
        try:
            expr = sp.sympify(rhs.replace("^", "**"), locals={**{n: sp.Symbol(n, positive=True)
                                                              for n in re.findall(r"[A-Za-zω-ωλτ]+", rhs)
                                                              if n not in ("pi", "sqrt", "sin", "cos")},
                                                           **loc, "sqrt": sp.sqrt})
        except Exception:  # noqa: BLE001
            continue
        rels.append((rel, sym, expr))
    for n in (1, 2):
        for combo in itertools.combinations(rels, n):
            sub = {sym: expr for _, sym, expr in combo}
            try:
                if sp.simplify(a.subs(sub) - b.subs(sub)) == 0 and (a.subs(sub).free_symbols ==
                                                                     b.subs(sub).free_symbols):
                    return ", ".join(r for r, _, _ in combo)
            except Exception:  # noqa: BLE001
                continue
    return None


def sym_check(student, expected):
    """(True/False/None, kind, message). None: can't be decided by algebra (e.g. a different but possibly
    valid set of variables); then a model grader or the student decides."""
    got = _sympy_pair(student, expected)
    if got is None:
        return None, None, ""
    sp, a, b = got
    try:
        if sp.simplify(a - b) == 0:
            return True, None, "Correct: SymPy confirms it's equivalent to the expected expression."
    except Exception:  # noqa: BLE001
        return None, None, ""
    fa, fb = a.free_symbols, b.free_symbols
    if fa != fb:
        alt = _via_relations(sp, a, b)
        if alt:
            return True, None, f"Correct: an equivalent form (using {alt}), confirmed by SymPy."
        missing, extra = fb - fa, fa - fb
        if missing and not extra:
            names = ", ".join(sorted(str(s) for s in missing))
            return False, "conceptual", f"Your expression doesn't depend on {names}, but this quantity does."
        names = ", ".join(sorted(str(s) for s in extra))
        return None, None, (f"You used {names}, which the expected answer doesn't. That can be a valid "
                            "alternative if the quantities are related; I can't confirm it by algebra alone.")
    try:
        r = sp.simplify(a / b)
    except Exception:  # noqa: BLE001
        return False, "algebraic", "Not equivalent to what this step needs. Check each factor and power."
    if r.is_number:
        c = float(r)
        if abs(c + 1) < 1e-9:
            return False, "algebraic", "Right pieces, wrong sign."
        for f, what in ((2, "2"), (0.5, "2"), (4, "4"), (0.25, "4")):
            if abs(c - f) < 1e-9:
                return False, "algebraic", f"Right quantities, but off by a factor of {what}: check for ½ or a square."
        return False, "algebraic", "Right quantities, but a constant factor is off."
    off = ", ".join(sorted(str(s) for s in r.free_symbols))
    return False, "algebraic", f"Right quantities, but the dependence on {off} is off: check its power."


# ------------------------------------------------------------------ one entry point

def check_detail(step, answer, model=None, chat=None, unit=None):
    import study_engine as E
    answer = (answer or "").strip()
    if not answer:
        return Result(False, "Type an answer first.", "format")
    t = step["answer_type"]
    if t == "number":
        raw = E.parse_number(answer)
        if raw is None:
            return Result(False, "I couldn't find a number in that. Enter a value, e.g. 4.9", "format")
        x = raw
        if unit and step.get("unit"):
            import units
            x = units.to_step_unit(raw, unit, step["unit"])
        want = float(step["answer"])
        tol = float(step.get("tolerance") or 0.03)
        if _close(x, want, tol) if want else abs(x) <= 1e-3:
            return Result(True, "Correct.", None, "numeric check with units" if step.get("unit") else "numeric check")
        kind, msg = diagnose_number(x, want, tol, raw, unit, step.get("unit"))
        return Result(False, msg, kind, "numeric check with units" if step.get("unit") else "numeric check")
    if t == "choice":
        ok = E._norm(answer) == E._norm(step["answer"])
        return Result(ok, "Correct." if ok else "Not that one. Think about the idea again, or take a hint.",
                      None if ok else "conceptual", "answer key")
    # formulas and short answers
    if E._norm(answer) == E._norm(step["answer"]):
        return Result(True, "Correct.", None, "exact match")
    ok, kind, msg = sym_check(answer, step["answer"])
    if ok is None and E.sym_equal(answer, step["answer"]) is True:    # fallback without SymPy
        ok, kind, msg = True, None, "Correct: that's equivalent to the expected expression."
    if ok is not None:
        return Result(ok, msg, kind, "SymPy")
    if chat is None or model is None:
        if msg:
            return Result(False, msg, None)
        if E.parse_number(answer) is None and any(ch.isalpha() for ch in answer):
            return Result(False, "I can't compare that automatically. Check it against a hint, or use the "
                                 "variables in the problem.", None)
        return Result(False, "I can't grade free-form answers without a model.", None)
    from llm_vision import parse_json
    user = (f"Step question: {step['prompt']}\nExpected answer: {step['answer']}\nStudent answer: {answer}\n"
            + (f"Note: {msg}\n" if msg else "")
            + 'Also include "kind": one of "conceptual", "algebraic", "numerical", "units" when wrong.')
    r = chat(model, E.JUDGE_SYSTEM, user, temperature=0, max_tokens=300, want_json=True)
    j = parse_json(r.text) or {}
    if r.error or "correct" not in j:
        return Result(False, "I couldn't check that automatically; compare with a hint.", None)
    kind = j.get("kind") if j.get("kind") in KINDS and not j["correct"] else None
    return Result(bool(j["correct"]), j.get("feedback") or ("Correct." if j["correct"] else "Not quite."),
                  kind, "AI grader")


# ------------------------------------------------------------------ hints must not give the answer away

def _numbers(text):
    return re.findall(r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?", str(text).replace("×10^", "e"))


def hint_leaks(step):
    """Indexes of hints that state the step's own answer."""
    out = []
    for i, h in enumerate(step.get("hints") or []):
        if step["answer_type"] == "number":
            a = float(step["answer"])
            if a not in (0, 1, 2) and any(abs(float(x) - a) <= 0.02 * max(abs(a), 1e-12) for x in _numbers(h)):
                out.append(i)
        else:
            ans = re.sub(r"[\s$\\{}]", "", str(step["answer"])).lower()
            if len(ans) >= 3 and ans in re.sub(r"[\s$\\{}]", "", h).lower():
                out.append(i)
    return out


def redact_hints(step):
    """Hints with the answer hidden: a leaking number becomes '…' and a leaking phrase is replaced by a
    pointer to the step, so hints guide without telling."""
    hints = list(step.get("hints") or [])
    for i in hint_leaks(step):
        h = hints[i]
        if step["answer_type"] == "number":
            a = float(step["answer"])
            for x in _numbers(h):
                if abs(float(x) - a) <= 0.02 * max(abs(a), 1e-12):
                    h = h.replace(x, "…")
        else:
            h = "Look again at what this step asks and which quantity or idea it depends on."
        hints[i] = h
    return hints

