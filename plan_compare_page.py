"""Streamlit page: how different models break the same problems into steps (results of plan_compare.py)."""
import json

import plotly.graph_objects as go
import streamlit as st

import app_style as UI
import plan_compare as PC
import study_engine as E
import tutor_personas as TP

T = E.tex
NAVY, ORANGE, GRAY, BLUE = "#1F2A44", "#E07A2F", "#B8C0CC", "#5B8DD6"


def _load():
    path = PC.OUT / "summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _plan(model, pid):
    path = PC.OUT / model / f"{pid}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _short(label):
    return label.split(" (")[0]


def _layout(fig, h=300, title=""):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40 if title else 10, b=10), title=title,
                      plot_bgcolor="white", paper_bgcolor="white", font=dict(family="Inter, sans-serif", size=13),
                      legend=dict(orientation="h", y=-0.28), bargap=0.35)
    fig.update_yaxes(gridcolor="#EEF1F5")
    fig.update_xaxes(tickangle=0, automargin=True, tickfont=dict(size=11))
    return fig


def _table(ms):
    head = ("| Tutor | Model | Usable plans | Correct pick | 95% CI | Steps / problem | Hint leaks | "
            "Fixes / plan | Seconds | Output tokens | Cost / plan |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
    rows = "".join(
        f"| {TP.persona(m['model'])['name']} | {_short(m['label'])}{'' if m['vision'] else ' (text only)'} | "
        f"{m['valid']}/{m['n']} | **{m['correct']}/{m['n']}** ({m['accuracy']:.0%}) | "
        f"{m['ci'][0]:.0%}–{m['ci'][1]:.0%} | {m['avg_steps']:.1f} | {m['leak_rate']:.0%} | "
        f"{m['fixes_per_plan']:.1f} | {m['seconds']:.0f} | {m.get('tokens_out', 0):,} | "
        f"{'local, free' if not m['vision'] and m['model'] in ('qwen2.5-1.5b', 'llama3.2-1b') else ('$%.4f' % m['cost_per_plan'] if m.get('cost_per_plan') is not None else '—')} |\n"
        for m in ms)
    st.markdown(head + rows)


def _findings(ms):
    if len(ms) < 2:
        return
    top = max(m["accuracy"] for m in ms)
    best = sorted((m for m in ms if m["accuracy"] == top), key=lambda m: -m["n"])
    reliable = [m for m in ms if m["accuracy"] >= 0.8 and m["valid"]]
    most = max(reliable or ms, key=lambda m: m["avg_steps"])
    fewest = min(reliable or ms, key=lambda m: m["avg_steps"])
    leak = min(reliable, key=lambda m: m["leak_rate"], default=None)
    unusable = [m for m in ms if m["valid"] < m["n"] / 2 or m["accuracy"] < 0.5]
    tied = [m for m in reliable if m["ci"][1] >= best[0]["ci"][0]]
    pts = ["Most correct: " + ", ".join(f"**{_short(m['label'])}** ({m['correct']}/{m['n']})" for m in best) + "."]
    if len(tied) > 1:
        pts.append("The 95% ranges of " + ", ".join(_short(m["label"]) for m in tied) +
                   " overlap, so with this many problems none is measurably more accurate.")
    if most["model"] != fewest["model"]:
        pts.append(f"Step sizes differ: **{_short(most['label'])}** used {most['avg_steps']:.1f} steps per problem, "
                   f"**{_short(fewest['label'])}** {fewest['avg_steps']:.1f}.")
    if leak:
        worst = max(reliable, key=lambda m: m["leak_rate"])
        pts.append(f"Among the accurate models, **{_short(leak['label'])}** wrote the hints that least often gave "
                   f"away the step's answer ({leak['leak_rate']:.0%}); **{_short(worst['label'])}** the most "
                   f"({worst['leak_rate']:.0%}).")
    if unusable:
        pts.append("Not reliable for planning: " + ", ".join(
            f"**{_short(m['label'])}** ({m['valid']}/{m['n']} usable plans, {m['correct']}/{m['n']} correct)"
            for m in unusable) + ".")
    small = [m for m in ms if m["n"] < max(x["n"] for x in ms)]
    if small:
        pts.append("Tested on fewer problems: " + ", ".join(f"{_short(m['label'])} ({m['n']})" for m in small) + ".")
    st.markdown("\n".join(f"- {p}" for p in pts))

def _charts(ms, agreement):
    names = [_short(m["label"]).replace(" ", "<br>", 1) for m in ms]
    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(border=True):
        fig = go.Figure()
        fig.add_bar(x=names, y=[m["valid"] / m["n"] for m in ms], name="Usable plan", marker_color=GRAY)
        fig.add_bar(x=names, y=[m["accuracy"] for m in ms], name="Correct pick", marker_color=ORANGE,
                    error_y=dict(type="data", symmetric=False, array=[m["ci"][1] - m["accuracy"] for m in ms],
                                 arrayminus=[m["accuracy"] - m["ci"][0] for m in ms], color=NAVY, thickness=1.2))
        fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
        st.plotly_chart(_layout(fig, h=340, title="Can it plan, and does it solve it?"), width="stretch",
                        config={"displayModeBar": False})
    with c2, st.container(border=True):
        fig = go.Figure()
        for t, color, label in (("number", NAVY, "Number"), ("choice", ORANGE, "Multiple choice"),
                                ("short", BLUE, "Formula / words")):
            fig.add_bar(x=names, y=[m["types"][t] / max(1, m["valid"]) for m in ms], name=label, marker_color=color)
        fig.update_layout(barmode="stack")
        fig.update_yaxes(title="steps per problem")
        st.plotly_chart(_layout(fig, h=340, title="How each model breaks a problem down"), width="stretch",
                        config={"displayModeBar": False})
    models = [m["model"] for m in ms]
    if agreement and len(models) > 2:
        z, text = [], []
        for a in models:
            row, trow = [], []
            for b in models:
                if a == b:
                    row.append(1.0); trow.append("")
                    continue
                k, n = agreement.get(f"{min(a, b)}|{max(a, b)}", [0, 0])
                row.append(k / n if n else None); trow.append(f"{k}/{n}" if n else "")
            z.append(row); text.append(trow)
        with st.container(border=True):
            fig = go.Figure(go.Heatmap(z=z, x=names, y=names, text=text, texttemplate="%{text}",
                                       colorscale=[[0, "#FFFFFF"], [1, ORANGE]], zmin=0, zmax=1, showscale=False))
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(_layout(fig, h=320, title="How often two models pick the same option"),
                            width="stretch", config={"displayModeBar": False})


def _steps_card(rec, key):
    plan = rec and rec.get("plan")
    name = TP.persona(rec["model"])["name"] if rec else ""
    with st.container(border=True):
        UI.tutor_card(rec["model"], show_tagline=False)
        if not plan:
            st.error("No usable plan" + (f": {rec['error'][:160]}" if rec.get("error") else "."), icon=":material/block:")
            if rec.get("raw"):
                with st.expander("What it wrote"):
                    st.text(rec["raw"][:1500])
            return
        pick = str(plan.get("final_choice") or "?").strip("() .").upper()[:1]
        ok = pick == key
        UI.chips((f"{len(plan['steps'])} steps", "gray"),
                 (f"picked ({pick})", "green" if ok else "red", "matches the key" if ok else f"key is ({key})"))
        for n, s in enumerate(plan["steps"], 1):
            kind = {"number": "number", "choice": "choice", "short": "formula"}[s["answer_type"]]
            ans = f"{s['answer']} {s.get('unit') or ''}".strip()
            st.markdown(f"**{n}. {T(s['title'])}** <span style='color:#6B7685;font-size:.8rem'>· {kind}</span>  \n"
                        f"{T(s['prompt'])}  \n<span style='color:#6B7685;font-size:.85rem'>answer: {T(ans)}</span>",
                        unsafe_allow_html=True)
        if name and plan.get("key_doubt"):
            st.caption("Doubt about the problem: " + T(plan["key_doubt"]))


def _viewer(summary, ms):
    bank = {p["id"]: p for p in E.load_bank()}
    ids = [i for i in summary["problems"] if i in bank]
    if not ids:
        return
    pid = st.selectbox("Problem", ids, format_func=lambda i: E.title_of(bank[i]))
    p = bank[pid]
    with st.container(border=True):
        st.markdown(T(p["text"]))
        st.markdown("\n".join(f"- **({k})** {T(v)}" for k, v in p["options"].items()))
        st.caption(f"Workbook key: ({p['key']})")
        if p.get("image"):
            with st.expander("Problem as printed"):
                UI.image_html(open(p["image"], "rb").read(), max_height=420, alt="problem as printed")
    recs = [_plan(m["model"], pid) for m in ms]
    recs = [r for r in recs if r]
    for i in range(0, len(recs), 2):
        cols = st.columns(2, gap="medium")
        for col, rec in zip(cols, recs[i:i + 2]):
            with col:
                _steps_card(rec, p["key"])


def page():
    UI.page_header("Problem breakdown by model",
                   "The same workbook problems, the same planning prompt, no answer key: how does each model split a "
                   "problem into steps, and does it get the right answer?", eyebrow="Research lab")
    summary = _load()
    if not summary or not summary.get("models"):
        with st.container(border=True):
            UI.empty_state("🧩", "No results yet",
                           "Run python plan_compare.py on your computer (about 20–40 minutes), then reload.")
        return
    ms = summary["models"]
    st.caption(f"{len(summary['problems'])} multiple-choice problems from the AP Physics C workbooks, spread over the "
               "chapters. Image-capable models also see the printed page with its figure; Qwen and Llama get the "
               "text only. The answer key is hidden from every model. Run: `python plan_compare.py`.")
    _findings(ms)
    _table(ms)
    st.caption("Usable plan: the app could tutor with it (readable, 2+ steps). Hint leaks: hints that state their "
               "own step's answer. Fixes: things the app had to repair (e.g. a missing choice). Output tokens "
               "include hidden reasoning tokens where the API counts them. Cost: only shown when you add the "
               "providers' current prices to model_prices.json and rerun `python plan_compare.py --summary`; "
               "this project does not guess prices.")
    _charts(ms, summary.get("agreement"))
    st.markdown("##### :material/compare_arrows: Side by side")
    _viewer(summary, ms)
