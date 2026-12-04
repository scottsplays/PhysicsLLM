"""A safe scientific calculator for the Study page (no eval of arbitrary code).

    evaluate("(1.67e-27 * 2.0e6) / (1.60e-19 * 0.50)")  -> 0.04175
Understands: + - * / ^ (or **), x and × for times, ÷, parentheses, scientific notation
(2.0e6, 2.0 x 10^6, 2.0×10^-6), π, sqrt, sin/cos/tan (degrees or radians), asin/acos/atan,
ln, log (base 10), exp, abs, and physics constants (g, k, G, c, e, me, mp, eps0, mu0, h).
"""
import ast
import math
import operator
import re

CONSTANTS = {
    "pi": (math.pi, "π"), "g": (9.8, "gravitational acceleration, m/s²"),
    "k": (8.99e9, "Coulomb constant, N·m²/C²"), "G": (6.67e-11, "gravitational constant, N·m²/kg²"),
    "c": (3.00e8, "speed of light, m/s"), "e": (1.60e-19, "elementary charge, C"),
    "me": (9.11e-31, "electron mass, kg"), "mp": (1.67e-27, "proton mass, kg"),
    "eps0": (8.85e-12, "permittivity of free space, C²/(N·m²)"), "mu0": (1.26e-6, "permeability of free space, T·m/A"),
    "h": (6.63e-34, "Planck constant, J·s"),
}
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}


def _funcs(degrees):
    to = (lambda a: math.radians(a)) if degrees else (lambda a: a)
    back = (lambda a: math.degrees(a)) if degrees else (lambda a: a)
    return {"sqrt": math.sqrt, "sin": lambda a: math.sin(to(a)), "cos": lambda a: math.cos(to(a)),
            "tan": lambda a: math.tan(to(a)), "asin": lambda a: back(math.asin(a)),
            "acos": lambda a: back(math.acos(a)), "atan": lambda a: back(math.atan(a)),
            "ln": math.log, "log": math.log10, "exp": math.exp, "abs": abs}


def clean(expr):
    t = expr.strip().replace("−", "-").replace("–", "-").replace("÷", "/").replace("·", "*")
    t = t.replace("π", "pi").replace("√", "sqrt").replace("²", "^2").replace("³", "^3")
    # 2.0 x 10^-6, 2.0×10^(−6) -> 2.0e-6
    t = re.sub(r"(\d)\s*[x×*]\s*10\s*\^\s*(?:\(\s*([+-]?\d+)\s*\)|([+-]?\d+))",
               lambda m: f"{m.group(1)}e{m.group(2) or m.group(3)}", t)
    t = t.replace("×", "*").replace("^", "**")
    t = re.sub(r"(?<=[\d)])\s*x\s*(?=[\d(a-zA-Z])", "*", t)   # 'x' between numbers means times
    t = re.sub(r"(\d)\s*(pi|sqrt|sin|cos|tan|g\b|k\b|G\b|c\b)", r"\1*\2", t)  # 2pi, 3sqrt(2)
    return t


def evaluate(expr, degrees=True, x=None):
    funcs = _funcs(degrees)

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 1000:
                raise ValueError("exponent too large")
            return _OPS[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Name):
            if n.id == "x" and x is not None:
                return x
            if n.id in CONSTANTS:
                return CONSTANTS[n.id][0]
            raise ValueError(f"unknown name '{n.id}'")
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in funcs and len(n.args) == 1:
            return funcs[n.func.id](ev(n.args[0]))
        raise ValueError("not allowed here")
    tree = ast.parse(clean(expr), mode="eval")
    return float(ev(tree))


def fmt(v):
    if v == 0:
        return "0"
    if 1e-3 <= abs(v) < 1e6:
        return f"{v:.6g}"
    m, ex = f"{v:.4e}".split("e")
    return f"{float(m):g} × 10^{int(ex)}"
