"""Streamlit page: big LLMs teach the from-scratch Transformer (results + a live student)."""
import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

import teach_data as D

HERE = Path(__file__).resolve().parent
COLORS = {"gpt": "#E07A2F", "qwen": "#2A9D8F", "llama": "#6C5CE7"}


def _color(key):
    return COLORS.get(key.split("_")[0], "#7A8696")


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.0f}%"


@st.cache_data(show_spinner=False)
def _load():
    t = D.teachers()
    return t, D.rounds_table(t), D.student_compare(), D.stage0(), D.confirm_runs()


def _round_chart(rows, compare):
    fig = go.Figure()
    for key in dict.fromkeys(r["key"] for r in rows):
        rs = [r for r in rows if r["key"] == key]
        fig.add_trace(go.Scatter(
            x=[r["round"] for r in rs], y=[None if r["hidden"] is None else 100 * r["hidden"] for r in rs],
            mode="lines+markers", name=rs[0]["teacher"],
            line=dict(color=_color(key), width=3, dash="dash" if key.endswith("examples") else "solid"),
            hovertemplate="round %{x}: %{y:.0f}%<extra>" + rs[0]["teacher"] + "</extra>"))
    hw = compare.get("v2 (hand-written)", {}).get("plus_batch16")
    if hw:
        v = 100 * sum(hw) / len(hw)
        fig.add_hline(y=v, line=dict(color="#1F2A44", dash="dot"),
                      annotation_text=f"my hand-written corpus ({v:.0f}%)", annotation_position="top left")
    fig.add_hline(y=100 * D.CHANCE, line=dict(color="#B0B8C4", dash="dot"),
                  annotation_text="guessing (29%)", annotation_position="bottom left")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), yaxis=dict(title="hidden probes correct (%)",
                      range=[0, 100]), xaxis=dict(title="feedback round", dtick=1),
                      legend=dict(orientation="h", y=-0.25), plot_bgcolor="white")
    fig.update_yaxes(gridcolor="#EEF1F5")
    return fig


def _student_chart(compare):
    names = {"original_recipe": "Original training recipe", "plus_batch16": "Improved training",
             "plus_bigger": "Improved + bigger"}
    colors = {"original_recipe": "#B0B8C4", "plus_batch16": "#E07A2F", "plus_bigger": "#1F2A44"}
    corpora = list(compare)
    fig = go.Figure()
    for s, label in names.items():
        ys = [100 * sum(compare[c].get(s, [0])) / max(1, len(compare[c].get(s, []))) for c in corpora]
        fig.add_trace(go.Bar(x=corpora, y=ys, name=label, marker_color=colors[s],
                             text=[f"{y:.0f}" for y in ys], textposition="outside"))
    fig.update_layout(barmode="group", height=380, margin=dict(l=10, r=10, t=30, b=10),
                      yaxis=dict(title="hidden probes correct (%)", range=[0, 100]),
                      legend=dict(orientation="h", y=-0.25), plot_bgcolor="white")
    fig.update_yaxes(gridcolor="#EEF1F5")
    return fig


def _stage0_chart(s0):
    fig = go.Figure()
    for name, label, color in (("v2", "hand-written corpus", "#E07A2F"), ("shuffled", "same words, shuffled", "#B0B8C4")):
        for i, curve in enumerate(s0.get(name, [])):
            fig.add_trace(go.Scatter(x=[c[0] for c in curve], y=[100 * c[1] for c in curve], mode="lines+markers",
                                     name=label if i == 0 else None, showlegend=i == 0,
                                     line=dict(color=color, width=2.5)))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="training step",
                      yaxis=dict(title="probes correct (%)", range=[0, 100]), plot_bgcolor="white",
                      legend=dict(orientation="h", y=-0.3))
    return fig


# ------------------------------------------------------------------ live student

@st.cache_resource(show_spinner=False)
def _train_student(corpus_name, sentences_key):
    sys.path[:0] = [str(HERE / "teach"), str(HERE / "improved")]
    import stage1_teachers as S
    import teach_slm as T
    sentences = _corpus(corpus_name)
    state = S.train_improved(S.fill(sentences, 0), 0)
    acc = T.summarize(T.score_probes(state, T.load_probes(HERE / "teach" / "probes_hidden.csv")))
    return state, acc


def _corpus(name):
    data, *_ = _load()
    if name == "My hand-written corpus":
        return D.handwritten_sentences()
    key, rnd = name.rsplit(" round ", 1)
    key = {v: k for k, v in D.LABELS.items()}[key]
    return data[key][int(rnd)]["kept_sentences_all"]


def _live_student(data):
    st.markdown("Pick a corpus, train a student on it (about 15 seconds), then type the start of a sentence "
                "and see which words the student expects next.")
    choices = ["My hand-written corpus"]
    for key, recs in data.items():
        best = D.best_by_feedback(recs)
        if best:
            choices.append(f"{D.LABELS.get(key, key)} round {best['round']}")
    c1, c2 = st.columns([2, 1])
    name = c1.selectbox("Training corpus", choices, key="teach_corpus")
    if c2.button("Train the student", type="primary", width="stretch"):
        st.session_state["teach_trained"] = name
    if st.session_state.get("teach_trained") != name:
        return
    with st.spinner("Training the improved PhysicsSLM copy..."):
        state, acc = _train_student(name, name)
    st.success(f"Trained on {len(set(_corpus(name)))} different sentences. Hidden probes: {acc['choice_acc']:.0%} correct "
               f"(facts {acc.get('acc_fact', 0):.0%}, relations {acc.get('acc_relation', 0):.0%}, "
               f"new phrasings {acc.get('acc_novel', 0):.0%}).")
    prefix = st.text_input("Start of a sentence", "force equals mass times", key="teach_prefix")
    stoi, itos = state["stoi"], state["itos"]
    words = prefix.lower().split()
    unknown = [w for w in words if w not in stoi]
    if unknown:
        st.warning("Not in the student's 133-word vocabulary: " + ", ".join(unknown))
        return
    ids = ([stoi["<eos>"]] + [stoi[w] for w in words])[-state["block_size"]:]
    probs = state["model"].forward(ids)[len(ids) - 1].to_list()
    top = sorted(range(len(probs)), key=lambda i: -probs[i])[:5]
    st.markdown("**Next word:** " + "  ·  ".join(f"`{itos[i]}` {probs[i]:.0%}" for i in top))


# ------------------------------------------------------------------ page

def page():
    st.title("Can big LLMs teach my Transformer?")
    st.caption("GPT, Qwen and Llama each write a training corpus for PhysicsSLM using only its 133-word vocabulary. "
               "The student trains on it and is tested on 48 hidden fill-in-the-blank questions that no teacher "
               "ever sees. After each round the teacher sees which feedback questions the student missed and "
               "writes more.")
    data, rows, compare, s0, confirm = _load()
    if not rows:
        st.info("No results yet. Run `python teach/stage1_teachers.py` first (see teach/stage1_teachers.py).")
        return

    best = {k: D.best_by_feedback(v) for k, v in data.items()}
    hw = compare.get("v2 (hand-written)", {}).get("plus_batch16")
    m = st.columns(4)
    if best.get("gpt"):
        m[0].metric("GPT-5.4 mini, best round", _pct(best["gpt"]["hidden_acc"]),
                    f"round {best['gpt']['round']}, picked by feedback score", delta_color="off")
    if hw:
        m[1].metric("My hand-written corpus", _pct(sum(hw) / len(hw)), "same student", delta_color="off")
    for col, key in ((m[2], "qwen_examples"), (m[3], "llama_examples")):
        b = best.get(key) or best.get(key.split("_")[0])
        if b:
            col.metric(D.LABELS.get(key, key), _pct(b["hidden_acc"]), f"keeps {b['kept_rate']:.0%} of its sentences",
                       delta_color="off")

    st.subheader("Feedback rounds")
    st.plotly_chart(_round_chart(rows, compare), width="stretch")
    st.markdown(
        "- **GPT teaches about as well as my hand-written corpus**, and the feedback loop is what gets it there "
        "(60% → 86% by round 5). The gains show up on the hidden questions, including new phrasings, so it "
        "taught ideas, not the test.\n"
        "- **The small models can't follow the vocabulary rule.** Qwen wrote ordinary textbook prose (almost "
        "nothing survived the filter); Llama strung allowed words together (\"conserved conserved increases "
        "speed\"). Ten example sentences in the prompt help a little but not much.\n"
        "- After round 5 GPT's student misses almost no feedback questions, so there is little left to correct "
        "and the hidden score stops rising.")

    st.subheader("The student matters as much as the teacher")
    if compare:
        st.plotly_chart(_student_chart(compare), width="stretch")
        st.markdown(
            "Same corpora, three students (3 seeds each). With the **original training recipe** (all-positive "
            "starting weights, plain gradient descent, one window per step), GPT's feedback rounds make no "
            "difference: the student can't absorb varied text. With **improved training** (zero-mean weights, "
            "Adam, mini-batches; same architecture and size), the same corpora go from 60% to 85%. My hand-written "
            "corpus does best on the weak student because it repeats 136 sentences many times.")
    if confirm:
        st.caption("Confirmed on the real Transformer.py: " + "; ".join(
            f"{c['name'].replace('stage1_', '')}: {c['acc']:.0%} ({c['minutes']:.0f} min)" for c in confirm))

    st.subheader("Per teacher")
    table = []
    for key, recs in data.items():
        b = best[key]
        fc = D.factcheck(key)
        table.append({"Teacher": D.LABELS.get(key, key), "Rounds": len(recs),
                      "Sentences kept (in vocabulary)": f"{sum(r['kept'] for r in recs)} / {sum(r['candidates'] for r in recs)}",
                      "Unique sentences": recs[-1]["unique_sentences_all"],
                      "Best round (by feedback)": b["round"] if b else "none",
                      "Hidden score": _pct(b["hidden_acc"]) if b else "n/a",
                      "Judged false by GPT": f"{fc['false']}/{fc['checked']}" if fc else "not checked",
                      "Teacher time (min)": round(recs[-1]["teacher_seconds"] / 60, 1)})
    st.dataframe(table, hide_index=True, width="stretch")

    st.subheader("What the teachers wrote")
    tabs = st.tabs([D.LABELS.get(k, k) for k in data])
    for tab, key in zip(tabs, data):
        with tab:
            first, added = D.samples(data[key])
            c1, c2 = st.columns(2)
            c1.markdown("**Round 0 (kept)**")
            c1.markdown("\n".join(f"- {s}" for s in first) or "_nothing survived the vocabulary filter_")
            c2.markdown(f"**Added in round {data[key][-1]['round']}**")
            c2.markdown("\n".join(f"- {s}" for s in added) or "_nothing new survived_")
            if data[key][0]["kept_rate"] < 0.2:
                with st.expander("Raw output (first round)"):
                    st.code(D.raw_excerpt(key), language=None)
            missed = data[key][-1]["missed"]
            if missed:
                st.caption("Still missed after the last round: " +
                           "; ".join(f"\"{m['prefix']} ___\" ({m['answer']})" for m in missed[:6]))

    with st.expander("Stage 0: can the probes tell good teaching from bad? (original Transformer)"):
        if s0:
            st.plotly_chart(_stage0_chart(s0), width="stretch")
            st.markdown("Before any LLM was involved: my hand-written corpus vs. the same words shuffled. "
                        "Real sentences reach 67–71%; shuffled words stay at guessing. A wrong-physics corpus "
                        "(fluent but false) also scored 15–21 points below the correct one, so the probes reward "
                        "correct physics, not just fluent text.")

    st.subheader("Try a student yourself")
    _live_student(data)
