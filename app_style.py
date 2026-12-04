"""Design system for the tutor app: tokens, base styles and small reusable components.

Everything visual that is shared lives here, so pages stay consistent:
  inject()            global styles (call once per run, from tutor_app.main)
  page_header()       compact page title + subtitle
  chip(), chips()     small labels (topic, difficulty, source, status)
  quantity_cards()    known quantities as compact cards
  tutor_card()        a tutor's avatar, name and model
  image_html()        an image with a capped height (diagrams)
  empty_state()       friendly placeholder when there is nothing to show yet
"""
import base64
import html
import re

import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Fraunces:opsz,wght@9..144,600;9..144,700&display=swap');

:root {
  --orange: #E07A2F; --orange-600: #C4621B; --orange-50: #FDF1E8;
  --navy: #1F2A44; --ink-2: #44506A; --muted: #6B7685;
  --line: #E3E7EE; --bg: #F7F8FA; --card: #FFFFFF;
  --green: #23875A; --green-50: #E8F5EE; --red: #C93C3C; --red-50: #FCECEC; --blue-50: #EAF1FB;
  --radius: 12px; --shadow: 0 1px 2px rgba(31,42,68,.06), 0 1px 1px rgba(31,42,68,.03);
}

/* type: Inter for the interface, Fraunces only for titles. Icons are a font too, so they keep theirs. */
body, p, li, label, input, textarea, .stMarkdown, .stCaption, button p, [data-testid="stWidgetLabel"] {
  font-family: 'Inter', system-ui, sans-serif;
}
[data-testid="stIconMaterial"], .material-symbols-rounded, span[class*="material"] {
  font-family: 'Material Symbols Rounded' !important;
}
h1, h2 { font-family: 'Fraunces', Georgia, serif !important; color: var(--navy); letter-spacing: -.01em; }
h1 { font-size: 1.6rem !important; padding: 0 0 .1rem 0 !important; }
h2 { font-size: 1.3rem !important; }
h3, h4, h5 { font-family: 'Inter', system-ui, sans-serif !important; color: var(--navy); font-weight: 650 !important; }
h3 { font-size: 1.08rem !important; } h4 { font-size: 1rem !important; } h5 { font-size: .92rem !important; }
.stMarkdown p, .stMarkdown li { line-height: 1.55; color: var(--navy); }
.stCaption, [data-testid="stCaptionContainer"] { color: var(--muted) !important; }
.katex { font-size: 1.05em; color: var(--navy); }

/* less default Streamlit: no top bar colour, compact top padding, faint graph paper */
[data-testid="stDecoration"] { display: none; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding: 1.2rem 2rem 2.5rem 2rem !important; max-width: 1720px; }
[data-testid="stMain"] {
  background-color: var(--bg);
  background-image: linear-gradient(rgba(31,42,68,.022) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(31,42,68,.022) 1px, transparent 1px);
  background-size: 32px 32px;
}
[data-testid="stSidebar"] { background: #FBFAF8; border-right: 1px solid var(--line); }
[data-testid="stSidebarNav"] [data-testid="stNavSectionHeader"] {
  font-size: .7rem; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); font-weight: 700;
}

/* cards */
[data-testid="stVerticalBlockBorderWrapper"] { background: var(--card); border-radius: var(--radius) !important;
  border-color: var(--line) !important; box-shadow: var(--shadow); }
[data-testid="stExpander"] details { background: var(--card); border-radius: var(--radius); border-color: var(--line); }
[data-testid="stChatMessage"] { background: var(--card); border: 1px solid var(--line); border-radius: var(--radius);
  padding: .55rem .75rem; }
[data-testid="stChatMessage"] img { width: 32px !important; height: 32px !important; }

/* controls */
.stButton button, .stFormSubmitButton button, [data-testid="stPopover"] button {
  border-radius: 10px; font-weight: 600; min-height: 2.4rem; }
.stButton button[kind="primary"], .stFormSubmitButton button[kind="primary"] { box-shadow: 0 1px 2px rgba(196,98,27,.3); }
input, textarea, [data-baseweb="select"] > div { border-radius: 10px !important; }
*:focus-visible { outline: 2px solid var(--orange) !important; outline-offset: 2px; }
[data-testid="stTabs"] button[role="tab"] { padding: .35rem .2rem; }
[data-testid="stProgress"] > div > div { height: 6px !important; }

/* problem workspace (mockup layout) */
.pt-crumbs { font-size: .8rem; color: var(--muted); }
.pt-ptitle { font-family: 'Fraunces', Georgia, serif; font-size: 1.55rem; font-weight: 700; color: var(--navy);
  line-height: 1.2; margin: .15rem 0 .2rem; }
.pt-meta { font-size: .82rem; color: var(--muted); margin-bottom: .45rem; }
.pt-meta .pt-chip { margin: 0 0 0 .35rem; }
.pt-bar { height: 5px; border-radius: 3px; background: #DFE3E8; overflow: hidden; margin-bottom: .6rem; }
.pt-bar > div { height: 100%; background: var(--orange); border-radius: 3px; }
.pt-label { font-weight: 700; color: var(--navy); font-size: .92rem; margin-bottom: .15rem; }
.pt-label.small { font-size: .68rem; letter-spacing: .08em; text-transform: uppercase; color: var(--muted);
  margin: .5rem 0 .1rem; }
.pt-eyebrow { font-size: .76rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase;
  color: var(--orange-600); margin-bottom: .15rem; }
.pt-muted { color: var(--muted); font-size: .85rem; }
.pt-opts { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: .45rem; margin: .5rem 0; }
.pt-opt { border: 1px solid var(--line); border-radius: 8px; background: #F9FAFB; padding: .4rem .6rem;
  font-size: .9rem; color: var(--navy); display: flex; gap: .5rem; align-items: baseline; }
.pt-opt b { color: var(--navy); }
/* tutor panel */
.st-key-tutorchat [data-testid="stChatMessage"] { background: #F2F5F8; border: none; }
.st-key-tools { gap: .3rem !important; }
.st-key-tools .stButton button { justify-content: flex-start !important; min-height: 2.05rem; font-weight: 500;
  color: var(--ink-2); padding-left: .75rem; }
.st-key-tools .stButton button > div { justify-content: flex-start !important; }
.st-key-refbox { background: #F8F7F3; border-radius: 8px; padding: .55rem .7rem; margin: .5rem 0; }
/* the research section of the navigation is quieter than the learning one */
[data-testid="stSidebarNav"] li:has(a[href*="breakdown"]) ~ li a span,
[data-testid="stSidebarNav"] li:has(a[href*="breakdown"]) a span { font-size: .86rem; color: var(--muted); }

.pt-research { display: flex; gap: .5rem; align-items: baseline; background: #fff; border: 1px solid var(--line);
  border-radius: 10px; padding: .45rem .7rem; margin-bottom: .6rem; font-size: .86rem; color: var(--ink-2); }

/* exam question map keeps its grid on phones */
.st-key-exammap [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; gap: .35rem; }
.st-key-exammap [data-testid="stColumn"] { min-width: 0 !important; }

/* home cards */
.pt-home .ic { font-size: 1.7rem; line-height: 1; }
.pt-home .t { font-family: 'Fraunces', Georgia, serif; font-weight: 700; font-size: 1.12rem; color: var(--navy);
  margin: .35rem 0 .15rem; }
.pt-home .d { color: var(--ink-2); font-size: .88rem; min-height: 2.6em; }

/* compact markdown tables */
.stMarkdown table { font-size: .86rem; border-collapse: collapse; width: 100%; background: var(--card); }
.stMarkdown th, .stMarkdown td { padding: .3rem .55rem !important; line-height: 1.3; }
.stMarkdown th { background: #F3F5F8; color: var(--ink-2); font-weight: 650; }

/* components */
.pt-header { margin: 0 0 .7rem 0; }
.pt-header .pt-eyebrow { font-size: .72rem; letter-spacing: .08em; text-transform: uppercase; color: var(--orange-600);
  font-weight: 700; }
.pt-header .pt-title { font-family: 'Fraunces', Georgia, serif; font-size: 1.6rem; font-weight: 700; color: var(--navy);
  line-height: 1.2; margin: .1rem 0 .15rem 0; }
.pt-header .pt-sub { color: var(--muted); font-size: .92rem; }
.pt-chip { display: inline-flex; align-items: center; gap: .25rem; padding: .12rem .55rem; border-radius: 999px;
  font-size: .76rem; font-weight: 600; border: 1px solid transparent; margin: 0 .3rem .3rem 0; white-space: nowrap; }
.pt-chip.orange { background: var(--orange-50); color: var(--orange-600); border-color: #F6D3B8; }
.pt-chip.gray { background: #F1F3F6; color: var(--ink-2); border-color: var(--line); }
.pt-chip.blue { background: var(--blue-50); color: #2E5E9E; border-color: #D3E1F5; }
.pt-chip.green { background: var(--green-50); color: var(--green); border-color: #CBE8D8; }
.pt-chip.red { background: var(--red-50); color: var(--red); border-color: #F3CFCF; }
.pt-qgrid { display: grid; grid-template-columns: repeat(auto-fill, minmax(118px, 1fr)); gap: .45rem; margin: .4rem 0 .2rem; }
.pt-q { border: 1px solid var(--line); border-radius: 10px; padding: .35rem .6rem; background: #FAFBFC; }
.pt-q .s { font-family: 'Fraunces', Georgia, serif; font-style: italic; color: var(--orange-600); font-size: .95rem; }
.pt-q .v { font-weight: 700; color: var(--navy); font-size: .95rem; }
.pt-q .n { color: var(--muted); font-size: .72rem; }
.pt-tutor { display: flex; gap: .65rem; align-items: center; }
.pt-tutor img { width: 44px; height: 44px; flex: none; }
.pt-tutor .nm { font-family: 'Fraunces', Georgia, serif; font-weight: 700; font-size: 1.05rem; color: var(--navy); }
.pt-tutor .md { color: var(--muted); font-size: .78rem; }
.pt-tutor .tg { color: var(--ink-2); font-size: .82rem; }
.pt-tutor.big img { width: 60px; height: 60px; }
.pt-img { display: flex; justify-content: center; background: #fff; border-radius: 10px; }
.pt-img img { width: 100%; object-fit: contain; }
.pt-empty { text-align: center; padding: 1.6rem 1rem; color: var(--muted); }
.pt-empty .t { color: var(--navy); font-weight: 650; margin: .3rem 0; }
.pt-steps { display: flex; flex-wrap: wrap; gap: .3rem; margin: .1rem 0 .35rem; }
.pt-mastery { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: .45rem; }
.pt-m { border: 1px solid var(--line); border-radius: 10px; padding: .4rem .6rem; background: var(--card); }
.pt-m .k { font-size: .78rem; color: var(--ink-2); font-weight: 600; }
.pt-m .bar { height: 5px; border-radius: 3px; background: #EEF1F5; margin: .3rem 0 .15rem; overflow: hidden; }
.pt-m .bar > div { height: 100%; background: var(--orange); }
.pt-m .l { font-size: .72rem; color: var(--muted); }
.pt-m.nodata { background: #FAFBFC; border-style: dashed; }
.pt-m.bare { border: 0; padding: 0; background: transparent; }
.pt-m.bare .l { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
[class*="st-key-tcard_"] { padding: .55rem .7rem .3rem !important; gap: .2rem !important; }
[class*="st-key-tcard_"]:hover { border-color: var(--orange) !important; }
[class*="st-key-tcard_"] button { min-height: 1.9rem; padding: .1rem .4rem; }
[class*="st-key-tcard_"] button p { font-size: .8rem; }
.pt-m.nodata .k { color: var(--muted); }

/* tablets and phones: the tutor panel moves below the workspace, the diagram below the text */
@media (max-width: 1200px) {
  .st-key-study_layout > div > [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
  .st-key-study_layout > div > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
    min-width: 100% !important; flex: 1 1 100% !important; }
}
@media (max-width: 1000px) {
  .st-key-statement > div > [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
  .st-key-statement > div > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
    min-width: 100% !important; flex: 1 1 100% !important; }
}
@media (max-width: 900px) {
  .block-container { padding-left: 1rem !important; padding-right: 1rem !important; padding-top: 1rem !important; }
  .pt-header .pt-title { font-size: 1.35rem; }
}
@media (max-width: 640px) {
  .block-container { padding-top: 3.6rem !important; }
  .pt-qgrid { grid-template-columns: repeat(2, 1fr); }
  .pt-mastery { grid-template-columns: repeat(2, 1fr); }
}
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def esc(text):
    return html.escape(str(text))


def page_header(title, subtitle="", eyebrow=""):
    st.markdown(
        '<div class="pt-header">' + (f'<div class="pt-eyebrow">{esc(eyebrow)}</div>' if eyebrow else "")
        + f'<div class="pt-title">{esc(title)}</div>'
        + (f'<div class="pt-sub">{esc(subtitle)}</div>' if subtitle else "") + "</div>", unsafe_allow_html=True)


def research_note(status, text):
    """A one-line banner at the top of a Research lab page: what it is and whether it shows a completed
    experiment (saved results), an interactive tool (live model calls) or an experimental model."""
    tone = {"Completed experiment": "green", "Interactive tool": "blue", "Experimental": "orange",
            "Documentation": "gray"}.get(status, "gray")
    st.markdown(f'<div class="pt-research">{chip(status, tone)}<span>{esc(text)}</span></div>',
                unsafe_allow_html=True)


def chip(text, tone="gray", title=""):
    t = f' title="{esc(title)}"' if title else ""
    return f'<span class="pt-chip {tone}"{t}>{esc(text)}</span>'


def chips(*items):
    """items: (text, tone[, tooltip])"""
    st.markdown("".join(chip(*i) for i in items if i and i[0]), unsafe_allow_html=True)


_GREEK = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "Delta": "Δ", "theta": "θ", "lambda": "λ",
          "mu": "μ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ", "Phi": "Φ", "omega": "ω",
          "Omega": "Ω", "epsilon": "ε", "varepsilon": "ε"}
_SUPS = str.maketrans("0123456789-+", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺")


def sym_html(sym):
    """A variable symbol as HTML: r_0 -> r<sub>0</sub>, \theta -> θ, v_{max} -> v<sub>max</sub>."""
    t = str(sym).replace("$", "").strip()
    t = re.sub(r"\\?\b(" + "|".join(_GREEK) + r")\b", lambda m: _GREEK[m.group(1)], t).replace("\\", "")
    t = re.sub(r"^([A-Za-zα-ωΑ-Ω])(\d+)$", r"\1_\2", t)          # u0 -> u_0
    m = re.match(r"^(.+?)_\{?([^{}]+?)\}?$", t)
    return f"{esc(m.group(1))}<sub>{esc(m.group(2))}</sub>" if m else esc(t)


def value_html(val, unit=""):
    """A value: 2.0e6 -> 2.0 × 10⁶; symbolic values in italics; the unit only once; m/s^2 -> m/s²."""
    v = str(val).replace("$", "").strip()
    u = re.sub(r"\^(-?\d+)", lambda m: m.group(1).translate(_SUPS), str(unit or "").strip())
    v = re.sub(r"\^\(?(-?\d+)\)?", lambda m: m.group(1).translate(_SUPS), v)
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)[eE]([-+]?\d+)", v)
    if m:
        v = f"{m.group(1)} × 10{str(int(m.group(2))).translate(_SUPS)}"
    if u and (v.endswith(u) or v.endswith(unit or "\0")):
        u = ""
    symbolic = bool(re.search(r"[A-Za-zα-ωΑ-Ω]", re.sub(r"×\s*10", "", v))) and not re.search(r"\d", v[:1] or "x")
    body = f"<i>{sym_html(v)}</i>" if symbolic else esc(v)
    return body + (f" {esc(u)}" if u else "")


def quantity_cards(givens):
    """Known quantities as cards. givens: [(symbol, value, unit, name)]. Handles 'v = 2.0' values,
    repeated entries, scientific notation, symbolic values and units written twice."""
    if not givens:
        return
    cards, seen = [], set()
    for sym, val, unit, name in givens:
        val = re.sub(r"^\s*" + re.escape(str(sym)) + r"\s*=\s*", "", str(val))
        if (sym, val) in seen or not str(sym).strip():
            continue
        seen.add((sym, val))
        v = str(val).strip()
        symbolic_self = not v or v.replace("$", "").replace("\\", "").replace(" ", "") == \
            str(sym).replace("$", "").replace("\\", "").replace(" ", "")
        shown = "" if symbolic_self else value_html(val, unit)   # a symbol "given" as itself: just name it
        cards.append(f'<div class="pt-q" role="listitem"><span class="s">{sym_html(sym)}</span> '
                     f'<span class="v">{shown}</span>'
                     + (f'<div class="n">{esc(name)}</div>' if name else "") + "</div>")
    st.markdown('<div class="pt-qgrid" role="list" aria-label="Known quantities">' + "".join(cards) + "</div>",
                unsafe_allow_html=True)


def _b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def tutor_card(model_key, label="", big=False, show_tagline=True):
    """Avatar, name, model and personality of the tutor for one model."""
    import llm_clients
    import tutor_personas as TP
    p = TP.persona(model_key)
    av = TP.avatar(model_key)
    model = llm_clients.ALL_MODELS.get(model_key, {}).get("label", "")
    img = f'<img alt="{esc(p["name"])}" src="data:image/png;base64,{_b64(av)}"/>' if av else ""
    st.markdown(f'<div class="pt-tutor{" big" if big else ""}">{img}<div><div class="nm">{esc(p["name"])}</div>'
                f'<div class="md">{esc(model)}{(" · " + esc(label)) if label else ""}</div>'
                + (f'<div class="tg">{esc(p["tagline"])}</div>' if show_tagline and p.get("tagline") else "")
                + "</div></div>", unsafe_allow_html=True)


def style_picker(model_key, page="study"):
    """Teaching style controls, shared by every page through st.session_state["style_spec"] (a dict, see
    tutor_personas.PRESETS). Shows a text box for the personalized presets and a button to save the
    style as the default for next time. Returns the spec."""
    import study_engine as E
    import tutor_personas as TP
    ss = st.session_state
    if "style_spec" not in ss:
        ss.style_spec = {**TP.DEFAULT_SPEC, **(E.load_prefs().get("style_spec") or {})}
    spec = dict(ss.style_spec)
    keys = list(TP.PRESETS)
    spec["preset"] = st.selectbox(
        "Teaching style", keys, index=keys.index(spec.get("preset", "direct")) if spec.get("preset") in keys else 0,
        key=f"style_preset_{page}", format_func=lambda k: TP.PRESETS[k][0],
        help="How the tutor explains things, separate from which AI model answers. Math, units and the "
             "no-spoilers rules stay the same in every style.")
    st.caption(TP.PRESETS[spec["preset"]][1])
    if spec["preset"] == "familiar":
        spec["interests"] = st.text_input("Your interests", value=spec.get("interests", ""), key=f"style_int_{page}",
                                          placeholder="Minecraft, basketball, Magic: The Gathering…")
    elif spec["preset"] == "character":
        spec["character"] = st.text_input("Character", value=spec.get("character", ""), key=f"style_chr_{page}",
                                          placeholder="e.g. a wizard, a pirate captain, Sherlock Holmes")
    elif spec["preset"] == "group":
        spec["characters"] = st.text_input("Characters (comma-separated)", value=spec.get("characters", ""),
                                           key=f"style_grp_{page}", placeholder="Mario, SpongeBob, Vegeta, Steve")
    elif spec["preset"] == "custom":
        spec["custom"] = st.text_area("How should the tutor teach?", value=spec.get("custom", ""), height=80,
                                      key=f"style_cus_{page}", max_chars=300,
                                      placeholder="Explain like a university physics professor would.")
    elif spec["preset"] == "personality":
        sigs = ["own"] + list(TP.STYLES)
        cur = spec.get("signature") or "own"
        sig = st.selectbox("Signature style", sigs, index=sigs.index(cur) if cur in sigs else 0,
                           key=f"style_sig_{page}",
                           format_func=lambda k: TP.style_label(model_key) if k == "own" else k)
        spec["signature"] = "" if sig == "own" else sig
    ss.style_spec = spec
    if st.button("Save as my default", key=f"style_save_{page}", icon=":material/bookmark:", type="tertiary"):
        prefs = E.load_prefs()
        prefs["style_spec"] = spec
        E.save_prefs(prefs)
        st.toast("Teaching style saved for next time.", icon=":material/check:")
    return spec


def option_tiles(options, fmt=lambda t: t):
    """Multiple-choice options as a grid of small cards; falls back to a list when an option has math."""
    if any(c in str(v) for v in options.values() for c in ("$", "\\", "_", "^")):   # math: let Streamlit render it
        cols = st.columns(min(3, len(options)))
        for n, (k, v) in enumerate(options.items()):
            with cols[n % len(cols)], st.container(border=True, key=f"opt_{k}_{abs(hash(v)) % 10**6}"):
                st.markdown(f"**{k}** &nbsp; {fmt(v)}")
        return
    st.markdown('<div class="pt-opts" role="list" aria-label="Answer options">' + "".join(
        f'<div class="pt-opt" role="listitem"><b>{esc(k)}</b><span>{esc(v)}</span></div>'
        for k, v in options.items()) + "</div>", unsafe_allow_html=True)


def image_html(data, mime="image/png", max_height=320, alt="diagram"):
    b64 = base64.b64encode(data).decode()
    st.markdown(f'<div class="pt-img"><img alt="{esc(alt)}" style="max-height:{max_height}px" '
                f'src="data:{mime};base64,{b64}"/></div>', unsafe_allow_html=True)


def empty_state(icon, title, text=""):
    st.markdown(f'<div class="pt-empty"><div style="font-size:1.8rem">{icon}</div><div class="t">{esc(title)}</div>'
                f'<div>{esc(text)}</div></div>', unsafe_allow_html=True)


def mastery_grid(ratings, skills, level_name, counts=None, min_evidence=3):
    """Topic levels. A level is only shown once a topic has enough solved problems; before that the card
    says how many more are needed (no unearned mastery)."""
    cells = []
    for s in skills:
        r = ratings.get(s, 1000)
        n = (counts or {}).get(s, 0)
        if n < min_evidence:
            cells.append(f'<div class="pt-m nodata"><div class="k">{esc(s)}</div><div class="bar"><div style="width:0%">'
                         f'</div></div><div class="l">Not enough data yet · {n}/{min_evidence} problems</div></div>')
            continue
        pct = int(max(4, min(100, (r - 800) / 5)))
        cells.append(f'<div class="pt-m"><div class="k">{esc(s)}</div><div class="bar"><div style="width:{pct}%"></div>'
                     f'</div><div class="l">{esc(level_name(r))} · {n} solved</div></div>')
    st.markdown('<div class="pt-mastery">' + "".join(cells) + "</div>", unsafe_allow_html=True)
