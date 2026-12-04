"""Interactive simulations for the practice problems (Plotly + sliders on the Study page).

Each simulation computes the physics from the slider values, so its readouts can give away an
answer: the Study page keeps them closed until the student asks for one, and counts that as help.

    controls(kind, defaults) -> [(key, label, lo, hi, value, step)]
    run(kind, values)        -> (plotly figure, [(label, value text)])
"""
import math

ORANGE, NAVY, MUTED, BLUE = "#E07A2F", "#1F2A44", "#9AA3AF", "#3A78C2"
G = 9.8


def _fig(title_x="", title_y="", equal=False, height=300):
    import plotly.graph_objects as go
    fig = go.Figure()
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                      paper_bgcolor="white", showlegend=False, font=dict(size=12, color=NAVY),
                      xaxis=dict(title=title_x, gridcolor="#EEF1F5", zeroline=False),
                      yaxis=dict(title=title_y, gridcolor="#EEF1F5", zeroline=False))
    if equal:
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def _line(fig, xs, ys, color=NAVY, dash=None, width=3, name=""):
    import plotly.graph_objects as go
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=width, dash=dash),
                             name=name, hoverinfo="skip"))


def _dot(fig, x, y, color=ORANGE, size=14, text=None):
    import plotly.graph_objects as go
    fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers+text" if text else "markers",
                             marker=dict(size=size, color=color), text=[text] if text else None,
                             textposition="top center", hoverinfo="skip"))


def _arrow(fig, x0, y0, x1, y1, color=ORANGE, text=""):
    fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                       arrowhead=3, arrowsize=1.2, arrowwidth=2.5, arrowcolor=color, text=text,
                       font=dict(color=color, size=12))


def _bars(labels, values, colors, title):
    import plotly.graph_objects as go
    fig = _fig(title_y=title)
    fig.add_trace(go.Bar(x=labels, y=values, marker_color=colors, text=[f"{v:.3g}" for v in values],
                         textposition="outside"))
    return fig


# ------------------------------------------------------------------ the simulations

def projectile(height=1.25, speed=3.0):
    t = math.sqrt(2 * height / G)
    xs = [speed * t * i / 60 for i in range(61)]
    ys = [height - 0.5 * G * (x / speed) ** 2 if speed else height for x in xs]
    fig = _fig("x (m)", "y (m)", equal=True)
    _line(fig, [-0.4, 0, 0], [height, height, 0], color=MUTED, width=6)
    _line(fig, [-0.4, max(xs) + 0.5], [0, 0], color=NAVY, width=2)
    _line(fig, xs, ys, color=ORANGE, dash="dot")
    _dot(fig, xs[-1], 0, text=f"{xs[-1]:.2f} m")
    return fig, [("time in the air", f"{t:.3f} s"), ("lands at", f"{speed * t:.2f} m")]


def vt(v_final=12.0, time=4.0):
    import plotly.graph_objects as go
    fig = _fig("t (s)", "v (m/s)")
    fig.add_trace(go.Scatter(x=[0, time], y=[0, v_final], fill="tozeroy", mode="lines",
                             line=dict(color=ORANGE, width=3), fillcolor="rgba(224,122,47,0.2)", hoverinfo="skip"))
    return fig, [("acceleration", f"{v_final / time:.2f} m/s²"), ("distance (area)", f"{0.5 * v_final * time:.1f} m")]


def push(mass=2.0, force=10.0, friction=4.0):
    net = force - friction
    fig = _bars(["pull", "friction", "net force"], [force, -friction, net], [ORANGE, BLUE, NAVY], "force (N)")
    return fig, [("net force", f"{net:.1f} N"), ("acceleration", f"{net / mass:.2f} m/s²")]


def incline(angle=30.0):
    a = math.radians(angle)
    fig = _fig(equal=True)
    _line(fig, [0, 3, 0, 0], [0, 0, 3 * math.tan(a), 0], color=NAVY, width=3)
    cx, cy = 1.2, (3 - 1.2) * math.tan(a)
    _dot(fig, cx, cy + 0.1, color=NAVY, size=18)
    _arrow(fig, cx, cy + 0.1, cx, cy + 0.1 - 0.9, text="mg")
    _arrow(fig, cx, cy + 0.1, cx + 0.8 * math.cos(a), cy + 0.1 - 0.8 * math.sin(a), color=BLUE, text="mg sin θ")
    fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
    return fig, [("acceleration along the ramp", f"{G * math.sin(a):.2f} m/s²"), ("g sin θ", f"9.8 × sin {angle:.0f}°")]


def atwood(m1=3.0, m2=1.0):
    a = (m1 - m2) * G / (m1 + m2)
    t = (m1 - m2) * 0 + 2 * m1 * m2 * G / (m1 + m2)
    fig = _bars(["m₁ weight", "m₂ weight", "tension"], [m1 * G, m2 * G, t], [NAVY, BLUE, ORANGE], "force (N)")
    return fig, [("acceleration", f"{abs(a):.2f} m/s²"), ("tension", f"{t:.1f} N")]


def drop(height=0.8, mass=0.5):
    hs = [height * i / 40 for i in range(41)]
    fig = _fig("height fallen (m)", "energy (J)")
    _line(fig, hs, [mass * G * (height - h) for h in hs], color=BLUE, name="potential")
    _line(fig, hs, [mass * G * h for h in hs], color=ORANGE, name="kinetic")
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.1))
    return fig, [("energy at the top", f"{mass * G * height:.2f} J"), ("speed at the bottom", f"{math.sqrt(2 * G * height):.2f} m/s")]


def collision(m1=1.0, v1=4.0, m2=3.0):
    vf = m1 * v1 / (m1 + m2)
    ke0, ke1 = 0.5 * m1 * v1 ** 2, 0.5 * (m1 + m2) * vf ** 2
    fig = _bars(["momentum before", "momentum after", "KE before", "KE after"],
                [m1 * v1, (m1 + m2) * vf, ke0, ke1], [NAVY, NAVY, ORANGE, ORANGE], "value (SI units)")
    return fig, [("speed after", f"{vf:.2f} m/s"), ("kinetic energy lost", f"{ke0 - ke1:.2f} J")]


def lever(force=20.0, distance=0.25):
    angles = list(range(0, 181, 5))
    fig = _fig("angle between force and wrench (°)", "torque (N·m)")
    _line(fig, angles, [distance * force * math.sin(math.radians(x)) for x in angles], color=ORANGE)
    _dot(fig, 90, distance * force)
    return fig, [("torque at 90°", f"{distance * force:.2f} N·m")]


def coulomb(q1=2.0, q2=-3.0, r=0.30):
    rs = [0.05 + i * 0.01 for i in range(96)]
    fig = _fig("distance r (m)", "force (N)")
    _line(fig, rs, [8.99e9 * abs(q1 * q2) * 1e-12 / x ** 2 for x in rs], color=ORANGE)
    f = 8.99e9 * abs(q1 * q2) * 1e-12 / r ** 2
    _dot(fig, r, f)
    fig.update_yaxes(type="log")
    return fig, [("force", f"{f:.3f} N"), ("direction", "attractive" if q1 * q2 < 0 else "repulsive")]


def series(emf=12.0, r1=4.0, r2=2.0):
    i = emf / (r1 + r2)
    fig = _bars(["V across R₁", "V across R₂", "battery"], [i * r1, i * r2, emf], [ORANGE, BLUE, NAVY], "voltage (V)")
    return fig, [("current", f"{i:.2f} A"), ("V across R₁", f"{i * r1:.2f} V")]


def cyclotron(v=2.0e6, B=0.5):
    m, q = 1.67e-27, 1.60e-19
    r = m * v / (q * B)
    fig = _fig("x (cm)", "y (cm)", equal=True)
    t = [k / 80 * 2 * math.pi for k in range(81)]
    _line(fig, [100 * r * math.cos(a) for a in t], [100 * r * math.sin(a) for a in t], color=ORANGE)
    _dot(fig, 100 * r, 0, color=ORANGE)
    _arrow(fig, 100 * r, 0, 100 * r, -0.6 * 100 * r, color=NAVY, text="v")
    _arrow(fig, 100 * r, 0, 0.45 * 100 * r, 0, color=ORANGE, text="F")
    lim = max(6.0, 130 * r)
    fig.update_xaxes(range=[-lim, lim]); fig.update_yaxes(range=[-lim, lim])
    return fig, [("radius", f"{r:.4f} m"), ("period", f"{2 * math.pi * m / (q * B):.2e} s")]


def gravity(factor=2.0):
    ks = [1 + i * 0.05 for i in range(61)]
    fig = _fig("distance (× original r)", "force (× original F)")
    _line(fig, ks, [1 / k ** 2 for k in ks], color=ORANGE)
    _dot(fig, factor, 1 / factor ** 2)
    return fig, [("force becomes", f"{1 / factor ** 2:.3f} × F")]


def spring(mass=0.5, k=200.0):
    w = math.sqrt(k / mass)
    T = 2 * math.pi / w
    ts = [2 * T * i / 120 for i in range(121)]
    fig = _fig("t (s)", "x (cm)")
    _line(fig, ts, [5 * math.cos(w * t) for t in ts], color=ORANGE)
    return fig, [("period", f"{T:.3f} s"), ("frequency", f"{1 / T:.2f} Hz")]


SIMS = {  # kind: (function, [(key, label, lo, hi, step)])
    "projectile": (projectile, [("height", "table height (m)", 0.2, 3.0, 0.05), ("speed", "launch speed (m/s)", 0.5, 8.0, 0.1)]),
    "vt": (vt, [("v_final", "final speed (m/s)", 1.0, 30.0, 0.5), ("time", "time (s)", 1.0, 10.0, 0.5)]),
    "push": (push, [("mass", "mass (kg)", 0.5, 10.0, 0.1), ("force", "pull (N)", 0.0, 30.0, 0.5),
                    ("friction", "friction (N)", 0.0, 15.0, 0.5)]),
    "incline": (incline, [("angle", "ramp angle (°)", 0.0, 80.0, 1.0)]),
    "atwood": (atwood, [("m1", "m₁ (kg)", 0.5, 10.0, 0.1), ("m2", "m₂ (kg)", 0.5, 10.0, 0.1)]),
    "drop": (drop, [("height", "height (m)", 0.1, 3.0, 0.05), ("mass", "mass (kg)", 0.1, 5.0, 0.1)]),
    "collision": (collision, [("m1", "moving cart (kg)", 0.5, 5.0, 0.1), ("v1", "its speed (m/s)", 0.5, 10.0, 0.1),
                              ("m2", "cart at rest (kg)", 0.5, 5.0, 0.1)]),
    "lever": (lever, [("force", "force (N)", 1.0, 50.0, 1.0), ("distance", "distance from bolt (m)", 0.05, 0.6, 0.01)]),
    "coulomb": (coulomb, [("q1", "q₁ (μC)", -5.0, 5.0, 0.5), ("q2", "q₂ (μC)", -5.0, 5.0, 0.5), ("r", "distance (m)", 0.05, 1.0, 0.01)]),
    "series": (series, [("emf", "battery (V)", 1.0, 24.0, 0.5), ("r1", "R₁ (Ω)", 0.5, 20.0, 0.5), ("r2", "R₂ (Ω)", 0.5, 20.0, 0.5)]),
    "cyclotron": (cyclotron, [("v", "speed (m/s)", 2e5, 4e6, 1e5), ("B", "field B (T)", 0.1, 2.0, 0.05)]),
    "gravity": (gravity, [("factor", "distance × original", 1.0, 4.0, 0.1)]),
    "spring": (spring, [("mass", "mass (kg)", 0.1, 3.0, 0.05), ("k", "spring constant (N/m)", 20.0, 500.0, 5.0)]),
}


def controls(sim):
    """Slider specs with the problem's own numbers as the starting values."""
    kind = (sim or {}).get("sim")
    if kind not in SIMS:
        return None, []
    fn, specs = SIMS[kind]
    out = []
    for key, label, lo, hi, step in specs:
        default = float(sim.get(key, (lo + hi) / 2 if key != "factor" else 2.0))
        out.append((key, label, lo, hi, min(hi, max(lo, default)), step))
    return kind, out


def run(kind, values):
    return SIMS[kind][0](**values)
