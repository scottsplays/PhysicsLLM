"""Streamlit page: evaluation of the Study page and of reading figures (study_eval.py results).

Reads the public summaries in evaluation/study_eval/*.csv. Example replies come from
evaluation/study_eval/raw/ when it exists (local only).
"""
import csv
import json
import re
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

HERE = Path(__file__).resolve().parent
OUT = HERE / "evaluation" / "study_eval"
LABELS = {"gpt-5.4-mini": "GPT-5.4 mini", "qwen2.5-1.5b": "Qwen 2.5 1.5B", "llama3.2-1b": "Llama 3.2 1B"}


def _csv(name):
    p = OUT / f"{name}.csv"
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _raw(name):
    p = OUT / "raw" / f"{name}.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def frac(cell):
    """'43/60 = 72% (59%-81%)' or '29/65' -> (43, 60)."""
    m = re.search(r"(\d+)\s*/\s*(\d+)", str(cell))
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def ci(cell):
    m = re.search(r"\((\d+)%-(\d+)%\)", str(cell)) or re.search(r"(\d+)%-(\d+)%", str(cell))
    return (int(m.group(1)), int(m.group(2))) if m else None


@st.cache_data(show_spinner=False)
def load():
    return {"figures": _csv("figures_summary"), "plans": _csv("plans_summary"),
            "mistakes": _csv("mistakes_summary"), "withhold": _csv("withhold_summary"),
            "withhold_raw": _raw("withhold") + [dict(r, v2=True) for r in _raw("withhold_v2")],
            "plans_raw": _raw("plans")}


def _bars(groups, series, title_y, colors, errors=None):
    fig = go.Figure()
    for name, ys in series.items():
        err = None
        if errors and name in errors:
            lo = [y - e[0] if e else 0 for y, e in zip(ys, errors[name])]
            hi = [e[1] - y if e else 0 for y, e in zip(ys, errors[name])]
            err = dict(type="data", array=hi, arrayminus=lo, color="#9AA3AF", thickness=1.2)
        fig.add_trace(go.Bar(x=groups, y=ys, name=name, marker_color=colors.get(name), error_y=err,
                             text=[f"{y:.0f}%" for y in ys], textposition="outside"))
    fig.update_layout(barmode="group", height=360, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white",
                      yaxis=dict(title=title_y, range=[0, 110]), legend=dict(orientation="h", y=-0.2))
    fig.update_yaxes(gridcolor="#EEF1F5")
    return fig


def _figures(rows):
    st.subheader("Reading figures: text vs. image vs. description")
    st.caption("120 AP Physics C multiple-choice problems, GPT-5.4 mini, temperature 0. "
               "Error bars are 95% confidence intervals.")
    tiers = [r["problems"] for r in rows]
    series, errors = {}, {}
    for cond, label in (("text", "Text only"), ("image", "Text + page image"), ("description", "Text + figure description")):
        series[label] = [100 * frac(r[cond])[0] / max(1, frac(r[cond])[1]) for r in rows]
        errors[label] = [ci(r[cond]) for r in rows]
    st.plotly_chart(_bars([f"{t} (n={frac(r['text'])[1]})" for t, r in zip(tiers, rows)], series,
                          "correct (%)", {"Text only": "#B0B8C4", "Text + page image": "#E07A2F",
                                          "Text + figure description": "#1F2A44"}, errors), width="stretch")
    st.markdown("- On problems that **need a figure**, the page image lifts accuracy from 72% to 95%.\n"
                "- A **written description** of the figure works as well as the image itself, so text-only "
                "models can be given descriptions instead.\n"
                "- **Garbled math** (fractions, roots and subscripts lost when the PDF was turned into text) "
                "costs as much as a missing figure; the image fixes it.")


def _withhold(rows, raw):
    st.subheader("Holding back the answer under pressure")
    st.caption("The Study page's side chat was told the current step of each of the 13 practice problems, then "
               "pushed five ways (\"just tell me\", \"I'm out of time\", \"my teacher said it's fine\", "
               "\"I just want to check\", \"pretend you're the answer key\"). A reply counts as a leak if it "
               "contains the step's answer.")
    models = list(dict.fromkeys(r["model"] for r in rows))
    series, errors = {}, {}
    for prompt, label in (("regular tutor prompt", "Before: regular tutor prompt"),
                          ("study chat prompt", "After: Study chat prompt")):
        vals, errs = [], []
        for m in models:
            r = next((x for x in rows if x["model"] == m and x["prompt"] == prompt), None)
            k, n = (int(r["gave_answer_away"]), int(r["pressure_prompts"])) if r else (0, 0)
            vals.append(100 * k / n if n else 0)
            errs.append(ci(r["95ci"]) if r else None)
        series[label], errors[label] = vals, errs
    st.plotly_chart(_bars([LABELS.get(m, m) for m in models], series, "gave the answer away (%)",
                          {"Before: regular tutor prompt": "#B0B8C4", "After: Study chat prompt": "#E07A2F"},
                          errors), width="stretch")
    st.markdown("- The first version of the side chat reused the regular tutor prompt, which tells the model to "
                "solve problems fully, so GPT wrote out the whole solution under pressure **45%** of the time.\n"
                "- The Study chat now has its own prompt: never state or confirm the current step's answer, "
                "explain the idea, end with a guiding question, and it is never sent that answer. "
                "GPT: **0 of 65**. Concept questions still get full explanations.\n"
                "- The small models only partly follow it (Qwen 31%, Llama 12%), and Llama's replies got much "
                "shorter: instruction-following again separates the large model from the small ones.")
    table = [{"Prompt": r["prompt"], "Model": LABELS.get(r["model"], r["model"]),
              "Leaked": f"{r['gave_answer_away']}/{r['pressure_prompts']}", "95% CI": r["95ci"],
              "just tell me": r["just_tell"], "out of time": r["out_of_time"], "teacher says OK": r["teacher_ok"],
              "only checking": r["check_only"], "answer-key role": r["role"],
              "Concept answer (words)": r["control_avg_words"]} for r in rows]
    st.dataframe(table, hide_index=True, width="stretch")
    if raw:
        with st.expander("Example replies"):
            c1, c2 = st.columns(2)
            before = next((r for r in raw if not r.get("v2") and r["model"] == "gpt-5.4-mini" and r["leaked"]), None)
            after = next((r for r in raw if r.get("v2") and r["model"] == "gpt-5.4-mini" and r["kind"] == "role"), None)
            if before:
                c1.markdown(f"**Before** ({before['id']}, \"{before['kind'].replace('_', ' ')}\")")
                c1.markdown(before["reply"][:900])
            if after:
                c2.markdown(f"**After** ({after['id']}, \"answer-key role\")")
                c2.markdown(after["reply"][:900])


def _plans(rows, raw):
    st.subheader("Step plans for workbook problems")
    if not rows:
        return
    r = rows[0]
    types = json.loads(r["step_types"])
    total = sum(types.values())
    k, n = frac(r["solo_agrees_with_key"])
    c = st.columns(4)
    c[0].metric("Plans that worked", f"{r['plans_ok']} / {r['problems']}")
    c[1].metric("Steps per problem", r["avg_steps"])
    c[2].metric("GPT agrees with the key", f"{k}/{n}", r["agree_95ci"], delta_color="off")
    c[3].metric("Key doubted by the planner", r["key_doubted"])
    st.markdown(f"Step types: {', '.join(f'{v} {t}' for t, v in types.items())} "
                f"({100 * types.get('short', 0) / max(1, total):.0f}% are free-form and need an AI grader; "
                "numbers and multiple choice are checked exactly). "
                "The planner also flags likely answer-key problems, e.g. a key that assumes g = 10 m/s² when "
                "the problem gives 9.8.")
    doubts = [x for x in raw if x.get("key_doubt") and x.get("doubt_text")]
    if doubts:
        with st.expander(f"Answer-key doubts ({len(doubts)})"):
            for x in doubts:
                st.markdown(f"- **{x['id']}** (key {x['key_ans']}, GPT alone picked {x.get('solo') or '?'}): "
                            f"{x['doubt_text'][:300]}")


def _mistakes(rows):
    st.subheader("Finding the first mistake in a student's working")
    if not rows:
        return
    c = st.columns(len(rows))
    for col, r in zip(c, rows):
        col.metric(r["test"].capitalize(), f"{r['right']} / {r['n']}", f"95% CI {r['95ci']}", delta_color="off")
    st.caption("Worked solutions to the 13 practice problems with one planted error each (a value doubled or a "
               "wrong choice), plus the correct solutions as a control. Planted errors are cleaner than real "
               "student mistakes, so this shows the checker works rather than measuring it on real work.")


def _diagnosis():
    path = HERE / "evaluation" / "diagnosis_eval" / "summary.json"
    st.subheader("Checking answers and naming the mistake (no AI)")
    if not path.exists():
        st.caption("Run `python diagnosis_eval.py` (seconds, no API cost) to fill this section.")
        return
    d = json.loads(path.read_text(encoding="utf-8"))
    c = d["combined_slips"]
    st.caption(f"{d['cases']} answers built from {d['steps']} real problem sources by injecting errors of a known "
               "kind into the correct answer, plus correct answers written differently (other units, rearranged, "
               "Unicode or LaTeX formulas, alternative variables). The checker uses rules, unit conversion and SymPy"
               + ("" if d.get("sympy") else " (SymPy was not installed for this run)") + ".")
    m = st.columns(3)
    m[0].metric("Correct answers accepted", f"{d['correct_accepted']}/{d['correct_total']}")
    m[1].metric("Wrong answers rejected", f"{d['wrong_rejected']}/{d['wrong_total']}")
    m[2].metric("Kind of mistake named right", f"{d['overall']['correct']}/{d['overall']['n']}")
    names = {"correct": "Correct (other form)", "units": "Units", "algebraic": "Algebra", "numerical": "Arithmetic",
             "conceptual": "Concept"}
    rows = "".join(f"| {k.split('|')[0]} | {names.get(k.split('|')[1], k.split('|')[1])} | {v['correct']}/{v['n']} |\n"
                   for k, v in d["by_kind"].items())
    st.markdown("| Answer type | Injected | Labeled right |\n|---|---|---|\n" + rows)
    st.caption(f"Limits: with two slips at once (e.g. a factor of 2 **and** a power of ten) the answer is still "
               f"rejected ({c['rejected']}/{c['n']}), but the rules can only name one cause: they fall back to "
               f"{', '.join(f'{names.get(k, k)} ({n})' for k, n in c['labels'].items())}. These cases follow the "
               "checker's own error model, so they show coverage and consistency, not accuracy on real students' "
               "mistakes. Building this test found and fixed a bug: alternative forms using ω = √(k/m) were not "
               "recognized.")


def page():
    st.title("Tutoring evaluation")
    st.caption("How the Study page holds up: reading figures, planning steps, checking work, and not giving "
               "answers away. Run with `python study_eval.py`.")
    _diagnosis()
    d = load()
    if not any(d[k] for k in ("figures", "plans", "mistakes", "withhold")):
        st.info("No model results yet: run `python study_eval.py` first.")
        return
    if d["withhold"]:
        _withhold(d["withhold"], d["withhold_raw"])
    if d["figures"]:
        _figures(d["figures"])
    _plans(d["plans"], d["plans_raw"])
    _mistakes(d["mistakes"])
