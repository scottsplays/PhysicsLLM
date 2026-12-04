"""Physics diagrams drawn from a few parameters, instead of image generation.

An LLM (or a hand-written problem) picks a template and fills in its numbers;
matplotlib draws it. Labels and angles come out exactly right, and it costs
nothing. Templates: projectile, graph, free_body, incline, atwood, circuit.

    fig = diagrams.draw({"template": "incline", "params": {"angle": 30}})
"""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle  # noqa: E402

INK, ACCENT, MUTED, FILL = "#1f2a44", "#e07a2f", "#7a8696", "#dfe6f0"

TEMPLATES = {
    "projectile": "object launched horizontally from a height: params height (m), speed (m/s)",
    "graph": "a line graph: params points [[x, y], ...], xlabel, ylabel, shade (area under, true/false)",
    "free_body": "a free-body diagram: params forces [{label, angle (degrees, 0 = right, 90 = up), size 0-1}]",
    "incline": "a block on a ramp: params angle (degrees), friction (true/false), optional label",
    "atwood": "two masses over a pulley: params m1, m2 (kg)",
    "circuit": "a battery with resistors in series: params emf (V), resistors [ohms, ...]",
    "charge_in_field": "a charge moving in a circle in a magnetic field: params charge_sign (+1/-1), "
                       "field ('out' or 'in' of the page), label (e.g. 'proton')",
    "point_charges": "two point charges a distance apart: params q1, q2 (labels like '+2.0 μC'), distance (label)",
    "collision": "two objects on a line before a collision: params m1, v1, m2, v2 (labels), sticky (true/false)",
    "lever": "a force applied to a lever or wrench at a distance from a pivot: params force, distance (labels), angle (deg)",
    "spring": "a mass on a horizontal spring: params m, k (labels)",
    "orbit": "a satellite in a circular orbit around a planet: params r_label",
}


def _arrow(ax, x0, y0, x1, y1, color=ACCENT, lw=2.2):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16,
                                 color=color, lw=lw))


def _fig(w=4.6, h=3.4):
    fig, ax = plt.subplots(figsize=(w, h), dpi=110)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def projectile(height=1.25, speed=3.0, **_):
    fig, ax = _fig()
    h = 1.0
    ax.add_patch(Rectangle((0, 0), 0.9, h, color=FILL, ec=INK))
    ax.plot([-0.2, 3.2], [0, 0], color=INK, lw=1.5)
    t = math.sqrt(2 * height / 9.8)
    xs = [i / 40 * t for i in range(41)]
    sx = 2.1 / max(speed * t, 1e-9)
    ax.plot([0.9 + speed * x * sx for x in xs], [h - 0.5 * 9.8 * x * x / height * h for x in xs],
            ls="--", color=MUTED)
    ax.add_patch(Circle((0.95, h + 0.06), 0.06, color=INK))
    _arrow(ax, 1.02, h + 0.06, 1.6, h + 0.06)
    ax.text(1.65, h + 0.06, f"{speed:g} m/s", va="center", color=ACCENT)
    ax.annotate("", (-0.1, 0), (-0.1, h), arrowprops=dict(arrowstyle="<->", color=INK))
    ax.text(-0.15, h / 2, f"{height:g} m", ha="right", va="center", color=INK)
    ax.text(2.0, -0.12, "lands here?", ha="center", va="top", color=MUTED)
    ax.set_xlim(-0.8, 3.3); ax.set_ylim(-0.35, h + 0.35)
    return fig


def graph(points=((0, 0), (4, 12)), xlabel="t (s)", ylabel="v (m/s)", shade=False, **_):
    fig, ax = plt.subplots(figsize=(4.6, 3.2), dpi=110)
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    ax.plot(xs, ys, color=INK, lw=2.2, marker="o")
    if shade:
        ax.fill_between(xs, ys, color=ACCENT, alpha=0.25, label="area = displacement")
        ax.legend(frameon=False, loc="upper left")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.3)
    ax.set_xlim(left=min(0, min(xs))); ax.set_ylim(bottom=min(0, min(ys)))
    fig.tight_layout()
    return fig


def free_body(forces=(), **_):
    fig, ax = _fig(4.2, 4.2)
    ax.add_patch(Rectangle((-0.35, -0.35), 0.7, 0.7, color=FILL, ec=INK, lw=1.5))
    for f in forces:
        a = math.radians(float(f.get("angle", 0)))
        L = 0.45 + 0.9 * max(0.1, min(1.0, float(f.get("size", 0.7))))
        sx, sy = 0.35 * math.cos(a) * 1.0, 0.35 * math.sin(a) * 1.0
        ex, ey = math.cos(a) * L + sx, math.sin(a) * L + sy
        _arrow(ax, sx * 0.0, sy * 0.0, ex, ey)
        c, si = math.cos(a), math.sin(a)
        ha = "left" if c > 0.3 else ("right" if c < -0.3 else "center")
        va = "bottom" if si > 0.3 else ("top" if si < -0.3 else "center")
        ax.text(ex + 0.1 * c, ey + 0.1 * si, f.get("label", ""), ha=ha, va=va, color=INK, fontsize=9)
    ax.set_xlim(-2.9, 2.9); ax.set_ylim(-2.1, 2.1)
    return fig


def incline(angle=30, friction=False, label=None, **_):
    fig, ax = _fig()
    a = math.radians(float(angle))
    W = 3.0
    H = W * math.tan(a)
    ax.add_patch(Polygon([(0, 0), (W, 0), (0, H)], color=FILL, ec=INK, lw=1.5))
    # block on the slope
    s, bw = 0.45, 0.45
    cx, cy = s * W, H * (1 - s)
    ux, uy = math.cos(a), -math.sin(a)          # down the slope
    nx, ny = math.sin(a), math.cos(a)           # normal, out of the slope
    corners = [(cx, cy), (cx + ux * bw, cy + uy * bw), (cx + ux * bw + nx * bw, cy + uy * bw + ny * bw),
               (cx + nx * bw, cy + ny * bw)]
    ax.add_patch(Polygon(corners, color=INK, alpha=0.85))
    mx, my = cx + (ux + nx) * bw / 2, cy + (uy + ny) * bw / 2
    _arrow(ax, mx, my, mx, my - 0.8); ax.text(mx - 0.08, my - 0.6, "mg", color=INK, ha="right")
    _arrow(ax, mx, my, mx + nx * 0.7, my + ny * 0.7); ax.text(mx + nx * 0.8, my + ny * 0.8, "N", color=INK)
    if friction:
        _arrow(ax, mx, my, mx - ux * 0.6, my - uy * 0.6, color=MUTED)
        ax.text(mx - ux * 0.75, my - uy * 0.75, "f", color=MUTED)
    ax.text(W - 0.75, 0.06, f"{float(angle):g}°", color=INK)
    if label:
        ax.text(-0.1, H / 2, label, ha="right", va="center", color=INK)
    ax.set_xlim(-1.3, W + 0.3); ax.set_ylim(-0.3, H + 0.6)
    return fig


def atwood(m1=3.0, m2=1.0, **_):
    fig, ax = _fig(3.6, 4.2)
    ax.plot([-1, 1], [3, 3], color=INK, lw=3)
    ax.plot([0, 0], [3, 2.6], color=INK)
    ax.add_patch(Circle((0, 2.3), 0.3, fill=False, ec=INK, lw=2))
    for x, m, y in ((-0.3, m1, 0.6), (0.3, m2, 1.3)):
        ax.plot([x, x], [2.3, y + 0.35], color=INK)
        ax.add_patch(Rectangle((x - 0.25 + (x < 0) * -0.1, y - 0.35), 0.5 + (x < 0) * 0.2, 0.7, color=FILL, ec=INK))
        ax.text(x, y, f"{m:g} kg", ha="center", va="center", color=INK, fontsize=9)
    ax.set_xlim(-1.4, 1.4); ax.set_ylim(0, 3.2)
    return fig


def circuit(emf=12, resistors=(4.0, 2.0), **_):
    fig, ax = _fig(4.8, 3.0)
    n = max(1, len(resistors))
    ax.plot([0, 0, 4, 4, 0], [0, 2, 2, 0, 0], color=INK, lw=1.8)
    ax.add_patch(Rectangle((-0.15, 0.7), 0.3, 0.6, color="white", zorder=2))
    ax.plot([-0.25, 0.25], [1.1, 1.1], color=INK, lw=2.5, zorder=3)
    ax.plot([-0.12, 0.12], [0.9, 0.9], color=INK, lw=4, zorder=3)
    ax.text(-0.35, 1.0, f"{emf:g} V", ha="right", va="center", color=INK)
    for i, r in enumerate(resistors):
        x0 = 0.6 + i * (2.8 / n)
        w = 2.8 / n * 0.7
        zig = [(x0 + w * k / 8, 2 + (0.15 if k % 2 else -0.15) * (0 < k < 8)) for k in range(9)]
        ax.add_patch(Rectangle((x0, 1.85), w, 0.3, color="white", zorder=2))
        ax.plot([p[0] for p in zig], [p[1] for p in zig], color=ACCENT, lw=2, zorder=3)
        ax.text(x0 + w / 2, 2.3, f"{r:g} Ω", ha="center", color=INK)
    ax.set_xlim(-1.2, 4.4); ax.set_ylim(-0.3, 2.6)
    return fig


def charge_in_field(charge_sign=1, field="out", label="charge", **_):
    fig, ax = _fig(4.2, 4.2)
    for x in range(-3, 4):
        for y in range(-3, 4):
            if field == "out":
                ax.add_patch(Circle((x * 0.55, y * 0.55), 0.06, color=MUTED))
            else:
                ax.text(x * 0.55, y * 0.55, "×", ha="center", va="center", color=MUTED, fontsize=11)
    R = 1.25
    t = [i / 60 * 2 * math.pi for i in range(61)]
    ax.plot([R * math.cos(a) for a in t], [R * math.sin(a) for a in t], ls="--", color=INK, lw=1.4)
    ax.add_patch(Circle((R, 0), 0.13, color=ACCENT, zorder=3))
    ax.text(R, 0, "+" if float(charge_sign) > 0 else "–", ha="center", va="center", color="white", zorder=4,
            fontsize=12, fontweight="bold")
    # F = q v × B must point to the center: with B out of the page a positive charge moves down at this point
    s_ = (1 if float(charge_sign) > 0 else -1) * (1 if field == "out" else -1)
    vy = -1 if s_ > 0 else 1
    _arrow(ax, R, 0.15 * vy, R, 0.95 * vy, color=INK)
    ax.text(R + 0.12, 0.95 * vy, "v", color=INK, fontsize=12, va="center")
    _arrow(ax, R - 0.17, 0, 0.45, 0)
    ax.text(0.8, 0.28 if vy < 0 else -0.32, "F (toward center)", color=ACCENT, fontsize=9, ha="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.plot([0, R * math.cos(2.4)], [0, R * math.sin(2.4)], color=INK, lw=1)
    ax.text(0.5 * R * math.cos(2.4) - 0.1, 0.5 * R * math.sin(2.4) + 0.08, "r", color=INK, fontsize=12)
    ax.text(0, -1.95, f"{label}; B {'out of' if field == 'out' else 'into'} the page", ha="center", color=INK, fontsize=9)
    ax.set_xlim(-2, 2.2); ax.set_ylim(-2.1, 2)
    return fig


def point_charges(q1="+q1", q2="-q2", distance="r", **_):
    fig, ax = _fig(4.6, 2.0)
    for x, q in ((0, str(q1)), (3, str(q2))):
        pos = not q.strip().startswith(("-", "–", "−"))
        ax.add_patch(Circle((x, 0), 0.32, color=ACCENT if pos else "#7FB3F5"))
        ax.text(x, 0, "+" if pos else "–", ha="center", va="center", color="white", fontsize=16, fontweight="bold")
        ax.text(x, -0.62, q, ha="center", color=INK, fontsize=10)
    ax.annotate("", (0.35, 0.55), (2.65, 0.55), arrowprops=dict(arrowstyle="<->", color=INK))
    ax.text(1.5, 0.7, str(distance), ha="center", color=INK, fontsize=10)
    ax.set_xlim(-0.6, 3.6); ax.set_ylim(-1, 1.1)
    return fig


def collision(m1="m1", v1="v1", m2="m2", v2="0", sticky=False, **_):
    fig, ax = _fig(4.8, 2.0)
    ax.plot([-0.4, 4.4], [0, 0], color=INK, lw=1.5)
    for x, m, v, w in ((0.3, m1, v1, 0.8), (2.6, m2, v2, 1.1)):
        ax.add_patch(Rectangle((x, 0), w, 0.55, color=FILL, ec=INK, lw=1.5))
        ax.text(x + w / 2, 0.27, str(m), ha="center", va="center", color=INK, fontsize=9)
        vs = str(v).strip()
        if vs not in ("0", "0 m/s", "at rest"):
            _arrow(ax, x + w / 2, 0.85, x + w / 2 + 0.7, 0.85)
            ax.text(x + w / 2 + 0.35, 1.0, vs, ha="center", color=ACCENT, fontsize=9)
        else:
            ax.text(x + w / 2, 0.85, "at rest", ha="center", color=MUTED, fontsize=9)
    if sticky:
        ax.text(2.0, -0.35, "they stick together", ha="center", color=MUTED, fontsize=9)
    ax.set_xlim(-0.5, 4.5); ax.set_ylim(-0.6, 1.3)
    return fig


def lever(force="F", distance="r", angle=90, **_):
    fig, ax = _fig(4.6, 2.6)
    ax.add_patch(Circle((0, 0), 0.12, color=INK))
    ax.text(0, -0.3, "pivot", ha="center", color=INK, fontsize=9)
    ax.add_patch(Rectangle((0, -0.07), 3, 0.14, color=FILL, ec=INK))
    a = math.radians(float(angle))
    _arrow(ax, 3, 0, 3 + 0.9 * math.cos(a), 0.9 * math.sin(a))
    ax.text(3 + 0.95 * math.cos(a), 0.95 * math.sin(a) + 0.1, str(force), color=ACCENT, fontsize=10)
    ax.annotate("", (0, -0.5), (3, -0.5), arrowprops=dict(arrowstyle="<->", color=INK))
    ax.text(1.5, -0.75, str(distance), ha="center", color=INK, fontsize=10)
    ax.set_xlim(-0.5, 4.2); ax.set_ylim(-1, 1.2)
    return fig


def spring(m="m", k="k", **_):
    fig, ax = _fig(4.6, 1.8)
    ax.plot([0, 0], [-0.1, 0.9], color=INK, lw=4)
    xs = [0] + [0.2 + i * 0.15 for i in range(13)] + [2.2]
    ys = [0.4] + [0.4 + (0.18 if i % 2 else -0.18) for i in range(13)] + [0.4]
    ax.plot(xs, ys, color=ACCENT, lw=2)
    ax.add_patch(Rectangle((2.2, 0), 0.8, 0.8, color=FILL, ec=INK, lw=1.5))
    ax.text(2.6, 0.4, str(m), ha="center", va="center", color=INK, fontsize=10)
    ax.text(1.1, 0.75, str(k), ha="center", color=INK, fontsize=10)
    ax.plot([-0.2, 3.4], [0, 0], color=INK, lw=1.2)
    ax.set_xlim(-0.3, 3.5); ax.set_ylim(-0.3, 1.1)
    return fig


def orbit(r_label="r", **_):
    fig, ax = _fig(3.8, 3.8)
    ax.add_patch(Circle((0, 0), 0.45, color="#7FB3F5"))
    ax.text(0, 0, "M", ha="center", va="center", color="white", fontsize=12, fontweight="bold")
    t = [i / 60 * 2 * math.pi for i in range(61)]
    ax.plot([1.4 * math.cos(a) for a in t], [1.4 * math.sin(a) for a in t], ls="--", color=INK, lw=1.2)
    ax.add_patch(Circle((1.4, 0), 0.12, color=ACCENT))
    ax.plot([0, 1.4], [0, 0], color=INK, lw=1)
    ax.text(0.7, 0.18, str(r_label), color=INK, fontsize=11, ha="center")
    _arrow(ax, 1.3, 0, 0.75, 0, color=ACCENT)
    ax.set_xlim(-1.8, 1.9); ax.set_ylim(-1.8, 1.8)
    return fig


def draw(spec):
    """spec: {"template": name, "params": {...}} -> matplotlib Figure, or None."""
    if not spec or spec.get("template") not in TEMPLATES:
        return None
    fn = globals()[spec["template"]]
    try:
        return fn(**(spec.get("params") or {}))
    except (TypeError, ValueError, KeyError):
        return None


def describe(spec):
    """Plain-language description of a diagram (for the tutor's "Explain the diagram")."""
    if not spec:
        return ""
    t, q = spec.get("template"), spec.get("params") or {}
    text = {
        "projectile": f"A ball leaves the edge of a table {q.get('height', 'h')} m high, moving horizontally at "
                      f"{q.get('speed', 'v')} m/s. The dashed curve is its path: horizontal speed stays the same while "
                      "gravity speeds it up downward.",
        "graph": f"A graph of {q.get('ylabel', 'y')} against {q.get('xlabel', 'x')}." +
                 (" The shaded area under the line is the displacement." if q.get("shade") else ""),
        "free_body": "A free-body diagram: the box is the object and each arrow is one force on it: " +
                     ", ".join(f.get("label", "") for f in q.get("forces", [])) + ".",
        "incline": f"A block on a ramp tilted {q.get('angle', 'θ')}°. Weight mg points straight down and the normal "
                   "force N points out of the ramp" + (", with friction along the ramp." if q.get("friction") else "."),
        "atwood": f"Two blocks ({q.get('m1')} kg and {q.get('m2')} kg) hang from one rope over a pulley, so they move "
                  "together: the heavier one goes down.",
        "circuit": f"A {q.get('emf')} V battery in a single loop with resistors " +
                   ", ".join(f"{r} Ω" for r in q.get("resistors", [])) + " in series, so the same current flows through each.",
        "charge_in_field": f"A {q.get('label', 'charge')} moves on a circle. The dots show B pointing out of the page; "
                           "the velocity v is along the circle and the magnetic force F points to the center, which is "
                           "what keeps it circling. r is the radius.",
        "point_charges": f"Two charges, {q.get('q1')} and {q.get('q2')}, a distance {q.get('distance')} apart.",
        "collision": f"A {q.get('m1')} object moving at {q.get('v1')} heads toward a {q.get('m2')} object"
                     + (" at rest" if str(q.get('v2', '0')).strip() in ("0", "") else f" moving at {q.get('v2')}")
                     + (". They stick together." if q.get("sticky") else "."),
        "lever": f"A force {q.get('force')} pushes on a bar at {q.get('distance')} from the pivot, at {q.get('angle', 90)}° to it.",
        "spring": f"A block of mass {q.get('m')} on a horizontal spring ({q.get('k')}).",
        "orbit": f"A satellite circles a planet of mass M at distance r; the arrow is the gravitational pull toward the "
                 f"planet's center ({q.get('r_label', '')}).",
    }.get(t, "")
    return text
