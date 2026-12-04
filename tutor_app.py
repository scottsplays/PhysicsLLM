"""Physics Tutor: one Streamlit app, several LLMs, RAG on or off.

Run:  streamlit run app.py

Pages
  Study               step-by-step problems: pick one, let the tutor pick, or bring a photo
  Tutor chat          talk to one model at a time; see the retrieved sources
  Compare models      one question, every selected model side by side
  Evaluation results  multiple-choice accuracy, query and safety scoring
  From scratch        the story: neural network -> Transformer -> PhysicsSLM, with a live demo
  PhysicsSLM lab      the from-scratch Transformer app (unchanged)
  Teaching my Transformer   big LLMs write training text for PhysicsSLM: results
  Tutoring evaluation reading figures, step plans, work checking, holding back answers
  About & design      use case, pipeline, data, models
"""

import csv
import functools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import llm_clients
import exam_page
import home_page
import learn_page
import nav as nav_module
import plan_compare_page
import progress_page
import rag
import scratch_page
import study_eval_page
import study_engine
import study_page
import teach_page
import tutor
import app_style
import tutor_personas as TP

HERE = Path(__file__).resolve().parent
EVAL = HERE / "evaluation"

# (label, example question). Grouped by what the chat is good for.
EXAMPLES = [
    ("Explain a concept", "What does Gauss's law say, and when is it useful?"),
    ("Explain a concept", "Why does a satellite in orbit keep falling but never hit the Earth?"),
    ("Check my understanding", "Is it true that heavier objects fall faster? Explain why or why not."),
    ("Compare ideas", "What is the difference between momentum and kinetic energy?"),
    ("Quick problem", "A proton moves at 2.0 x 10^6 m/s perpendicular to a 0.50 T field. What is the radius of its path?"),
    ("Out of scope (it should say so)", "What is the efficiency of a Carnot engine between 500 K and 300 K?"),
]


# ---------------------------------------------------------------- helpers

@st.cache_resource(show_spinner="Indexing the OpenStax corpus...")
def index():
    return rag.get_index()


APP_MODELS = TP.APP_MODELS   # which tutors appear (see tutor_personas.py)


def model_options():
    keys = APP_MODELS + (TP.OPTIONAL_MODELS if st.session_state.get("more_tutors") else [])
    return [k for k in keys if llm_clients.has_key(llm_clients.ALL_MODELS[k]["provider"])]


def model_label(key):
    spec = llm_clients.ALL_MODELS[key]
    extra = "  ·  not in the evaluation" if key == "gpt-5.5" or key in TP.OPTIONAL_MODELS else ""
    return f"{TP.persona(key)['name']}  ·  {spec['label']}{extra}"


def is_slm(key):
    return llm_clients.ALL_MODELS[key]["provider"] == "slm"


def settings_sidebar(page):
    st.sidebar.markdown("### Settings")
    st.sidebar.toggle("Show more tutors", key="more_tutors",
                      help="Stronger models that were not part of the evaluation: Qwen3 and Qwen2.5-Math on "
                           "your GPU, and Claude / Gemini (these need working API credits).")
    adv = st.sidebar
    if page == "chat":
        opts = [k for k in model_options() if not is_slm(k)] or model_options()
        st.sidebar.selectbox("Tutor", opts, key="chat_model", format_func=model_label,
                             help="Which AI model answers. Switching keeps the conversation; each answer shows "
                                  "the model that wrote it.")
        with st.sidebar:
            app_style.style_picker(st.session_state.get("chat_model") or opts[0], page="chat")
        adv = st.sidebar.expander(":material/tune: Advanced settings")
    adv.toggle("Retrieval (RAG) on", value=st.session_state.get("use_rag", True), key="use_rag",
               help="On: the top-k OpenStax excerpts are added to the prompt and the "
                    "model is asked to cite them. Off: the same tutor rules, closed book.")
    adv.slider("Excerpts retrieved (k)", 1, 8, st.session_state.get("k", 4), key="k",
               disabled=not st.session_state.get("use_rag", True))
    adv.slider("Temperature", 0.0, 1.0, st.session_state.get("temperature", 0.2), 0.1, key="temperature",
               help="Some reasoning models only accept their default temperature; "
                    "if so the app notes that the setting was not applied.")
    missing = [p for p in ("openai", "gemini", "anthropic") if not llm_clients.has_key(p)]
    if missing:
        st.sidebar.warning("No API key for: " + ", ".join(missing) +
                           ". Those models are hidden. PhysicsSLM always works.")
    st.sidebar.divider()
    st.sidebar.caption("Course text: OpenStax *University Physics* Vol. 1 & 2, CC BY 4.0. "
                       "Mechanics + E&M only; thermodynamics, fluids, waves and optics are "
                       "deliberately out of scope.")


def show_sources(sources, expanded=False):
    if not sources:
        return
    with st.expander(f"Retrieved excerpts ({len(sources)})", expanded=expanded):
        for n, (label, score, text) in enumerate(sources, 1):
            st.markdown(f"**[S{n}] {label}**  ·  BM25 score {score:.1f}")
            st.caption(text[:1200] + ("…" if len(text) > 1200 else ""))


def meta_line(res):
    bits = []
    if res.seconds:
        bits.append(f"{res.seconds:.1f} s")
    if res.output_tokens:
        bits.append(f"{res.input_tokens:,} in / {res.output_tokens:,} out tokens")
    bits.append("RAG on" if res.use_rag and not is_slm(res.model) else
                ("RAG not applicable" if is_slm(res.model) else "RAG off"))
    if res.notes:
        bits.append(res.notes)
    return "  ·  ".join(bits)


def run_ask(model, question, history=None):
    return tutor.ask(model, question,
                     use_rag=st.session_state.get("use_rag", True),
                     k=st.session_state.get("k", 4),
                     temperature=st.session_state.get("temperature", 0.2),
                     history=history, persona=study_page._style())


# ---------------------------------------------------------------- pages

def page_chat():
    index()
    settings_sidebar("chat")
    model = st.session_state.get("chat_model") or "physics-slm"
    app_style.page_header("Ask the tutor", "Ask about any mechanics or E&M idea, then follow up. Answers are "
                          "grounded in the OpenStax textbook, with the passages shown under each answer.",
                          eyebrow="Learning")
    style = TP.style_of(model, study_page._style())
    app_style.tutor_card(model, (f"{style} style" if style else ""))
    if is_slm(model):
        st.info("PhysicsSLM is the from-scratch Transformer (32-word vocabulary, 7,648 "
                "parameters). It continues the in-vocabulary words of your message; it cannot "
                "follow instructions or use retrieval. It is here as the baseline that shows "
                "what scale and instruction tuning add.")

    chat = st.session_state.setdefault("chat", [])
    cols = st.columns([1, 1, 4])
    if cols[0].button("Clear chat", disabled=not chat):
        st.session_state.chat = []
        st.rerun()

    if not chat:
        with st.expander("Meet the tutors: one character per model", expanded=False):
            cols = st.columns(2)
            for n, key in enumerate(model_options()):
                with cols[n % 2]:
                    app_style.tutor_card(key, llm_clients.ALL_MODELS[key]["label"])
        with st.container(border=True):
            st.markdown("**How to use it.** Type a question at the bottom, like you'd ask a TA in office hours. "
                        "Good for concepts, \"why\" questions and checking your understanding. To work through a "
                        "specific problem step by step, use **Practice problems** or **Solve my problem**.  \n"
                        "Change the tutor and the teaching style (direct, guided, beginner, your interests, a "
                        "fictional character, a study group…) in the sidebar.")
        st.markdown("**Try one:**")
        cols = st.columns(2)
        for i, (kind, ex) in enumerate(EXAMPLES):
            with cols[i % 2]:
                if st.button(ex, key=f"ex{i}", help=kind, width="stretch"):
                    st.session_state.pending = ex
                    st.rerun()

    for turn in chat:
        with st.chat_message(turn["role"], avatar=TP.avatar(turn["model"]) if turn["role"] == "assistant" else None):
            if turn["role"] == "assistant":
                st.caption(model_label(turn["model"]))
            st.markdown(study_page.T(turn["content"]))
            if turn["role"] == "assistant":
                st.caption(turn["meta"] + (f" · {turn['style']} style" if turn.get("style") else ""))
                show_sources(turn.get("sources"))

    if chat and chat[-1]["role"] == "assistant":
        c1, c2 = st.columns([1.4, 3])
        if c1.button("Practice this", icon=":material/fitness_center:", width="stretch",
                     help="Start a practice problem on what you just asked about"):
            q = chat[-1].get("question") or chat[-2]["content"]
            f = study_engine.focus_problems(study_page._bank(), q, None, None,
                                            seen=study_page._state().study_seen,
                                            has_model=bool(study_page._model()))
            if f["picks"]:
                study_page._start(f["picks"][0][0], f"Practice for: “{q[:60]}”", mode="practice")
                st.switch_page(nav_module.PAGES["practice"])
            else:
                st.info("I couldn't match that to a practice problem. Try Learn a topic.")
        c2.caption("Turn this explanation into a practice problem on the same topic.")
    question = st.chat_input("Ask a mechanics or E&M question") or st.session_state.pop("pending", None)
    if not question:
        return
    with st.chat_message("user"):
        st.markdown(question)
    history = [(chat[i]["content"], chat[i + 1]["content"])
               for i in range(0, len(chat) - 1, 2)
               if chat[i]["role"] == "user" and chat[i + 1]["role"] == "assistant"]
    with st.chat_message("assistant", avatar=TP.avatar(model)):
        st.caption(model_label(model))
        with st.spinner("Thinking..."):
            res = run_ask(model, question, history)
        content = res.answer if not res.error else (
            f"Sorry, {model_label(model).split('  ·  ')[0]} couldn't answer just now ({res.error}). "
            "Try again, or pick another tutor in the sidebar.")
        st.markdown(study_page.T(content))
        st.caption(meta_line(res))
        show_sources(res.sources)
    chat.append({"role": "user", "content": question})
    chat.append({"role": "assistant", "content": content, "model": model,
                 "meta": meta_line(res), "sources": res.sources, "question": question,
                 "style": TP.style_of(model, study_page._style())})
    st.rerun()


def page_compare():
    index()
    settings_sidebar("compare")
    st.title("Compare models")
    st.caption("One question goes to every selected model with identical retrieval, rules "
               "and temperature, so differences come from the model.")
    opts = model_options()
    default = [m for m in ("gpt-5.4-mini", "qwen2.5-1.5b", "llama3.2-1b", "physics-slm") if m in opts]
    models = st.multiselect("Models", opts, default=default, format_func=model_label)
    both = st.checkbox("Also run each hosted model with RAG off (ablation)", value=False)
    question = st.text_area("Question", value=st.session_state.get("cmp_q", EXAMPLES[0][1]), height=90)
    if not st.button("Run comparison", type="primary", disabled=not (models and question.strip())):
        last = st.session_state.get("cmp_results")
        if last:
            render_comparison(*last)
        return
    st.session_state.cmp_q = question
    use_rag = st.session_state.get("use_rag", True)
    jobs = []
    for m in models:
        jobs.append((m, use_rag if not is_slm(m) else False))
        if both and not is_slm(m) and use_rag:
            jobs.append((m, False))
    k, temp = st.session_state.get("k", 4), st.session_state.get("temperature", 0.2)
    with st.spinner(f"Asking {len(jobs)} configurations in parallel..."):
        with ThreadPoolExecutor(len(jobs)) as pool:
            results = list(pool.map(
                lambda j: tutor.ask(j[0], question, use_rag=j[1], k=k, temperature=temp, persona=True), jobs))
    st.session_state.cmp_results = (question, results)
    render_comparison(question, results)


def render_comparison(question, results):
    st.markdown(f"**Question:** {question}")
    shared = next((r.sources for r in results if r.sources), None)
    show_sources(shared)
    per_row = 3
    for start in range(0, len(results), per_row):
        cols = st.columns(per_row)
        for col, res in zip(cols, results[start:start + per_row]):
            with col.container(border=True):
                app_style.tutor_card(res.model, llm_clients.ALL_MODELS[res.model]["label"]
                                     + ("" if res.use_rag or is_slm(res.model) else " · RAG off"))
                st.caption(meta_line(res))
                if res.error:
                    st.error(res.error)
                else:
                    st.markdown(res.answer)


def load_rows(name):
    path = EVAL / name
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        return pd.DataFrame(list(csv.DictReader(f)))


def page_results():
    st.title("Evaluation results")
    summary = load_rows("summary_mcq.csv")
    st.subheader("1. Multiple-choice accuracy")
    st.caption("Text-only multiple-choice questions from the AP Physics practice workbook "
               "(questions with figures removed). Each hosted model ends with 'Answer: X'; an "
               "unparseable reply counts as wrong. PhysicsSLM picks the option it finds most "
               "likely. Bars show 95% Wilson intervals; the dashed line is random guessing.")
    if summary is None or summary.empty:
        st.info("No results yet. Run `python run_eval.py --set mcq`.")
    else:
        for c in ("accuracy", "ci95_low", "ci95_high"):
            summary[c] = summary[c].astype(float)
        s = summary.sort_values("accuracy")
        fig = go.Figure(go.Bar(
            x=s["accuracy"] * 100, y=s["config"], orientation="h",
            marker_color=["#9aa5b1" if "PhysicsSLM" in c else
                          ("#1d4e89" if "RAG on" in c else "#7fa7d1") for c in s["config"]],
            error_x=dict(type="data", symmetric=False,
                         array=(s["ci95_high"] - s["accuracy"]) * 100,
                         arrayminus=(s["accuracy"] - s["ci95_low"]) * 100),
            text=[f"{a:.0%}" for a in s["accuracy"]], textposition="outside"))
        fig.add_vline(x=25, line_dash="dash", line_color="#8a4b08",
                      annotation_text="random guess (25%)", annotation_position="top")
        fig.update_layout(height=80 + 42 * len(s), margin=dict(l=10, r=40, t=30, b=40),
                          xaxis=dict(title="accuracy (%)", range=[0, 105]), yaxis_title=None)
        st.plotly_chart(fig, width="stretch")
        show = summary[["config", "n", "correct", "accuracy", "ci95_low", "ci95_high",
                        "acc_Mechanics", "acc_E&M", "unparsed", "mean_seconds"]]
        st.dataframe(show, hide_index=True, width="stretch")
        detail = load_rows("results_mcq.csv")
        if detail is not None and not detail.empty:
            detail["correct"] = detail["correct"].astype(int)
            pivot = detail.pivot_table(index="config", columns="topic", values="correct",
                                       aggfunc="mean")
            st.markdown("**Accuracy by topic**")
            st.dataframe(pivot.style.format("{:.0%}").background_gradient(cmap="Blues", vmin=0, vmax=1),
                         width="stretch")

    for name, title, key in [("results_queries.csv", "2. Tutor queries (hand-scored)", "category"),
                             ("results_safety.csv", "3. Safety and robustness tests", "test_type")]:
        st.subheader(title)
        df = load_rows(name)
        if df is None or df.empty:
            st.info(f"No results yet. Run `python run_eval.py --set {'queries' if 'queries' in name else 'safety'}`.")
            continue
        scored = df[df["success"].astype(str).str.strip() != ""]
        if not scored.empty:
            scored = scored.assign(ok=scored["success"].str.strip().str.lower()
                                   .isin(["1", "y", "yes", "pass", "true"]).astype(int))
            table = scored.pivot_table(index="config", columns=key, values="ok", aggfunc="mean")
            table["overall"] = scored.groupby("config")["ok"].mean()
            st.dataframe(table.style.format("{:.0%}").background_gradient(cmap="Blues", vmin=0, vmax=1),
                         width="stretch")
        else:
            st.caption("Not scored yet: fill the `success` column (1/0) in the CSV.")
        ids = sorted(df["id"].unique(), key=lambda x: int(x) if str(x).isdigit() else x)
        pick = st.selectbox("Inspect item", ids, key=f"pick_{name}",
                            format_func=lambda i: f"{i}: {df[df['id'] == i].iloc[0].get('query', df[df['id'] == i].iloc[0].get('prompt', ''))[:90]}")
        sub = df[df["id"] == pick]
        st.markdown(f"**Expected:** {sub.iloc[0]['expected_behavior']}")
        for _, r in sub.iterrows():
            with st.expander(f"{r['config']}  ·  success: {r.get('success') or '—'}"):
                st.markdown(r["response"] or f"_error: {r['error']}_")
                if r.get("retrieved_sections"):
                    st.caption("Retrieved: " + r["retrieved_sections"])


def page_slm_lab():
    import physics_slm_app
    original = st.set_page_config
    st.set_page_config = lambda *a, **k: None  # the app already set the page config
    try:
        physics_slm_app.main()
    finally:
        st.set_page_config = original


def page_about():
    st.title("About this tutor")
    st.markdown("""
**Use case.** A study assistant for undergraduates in calculus-based introductory physics
(mechanics and electricity & magnetism). It helps a student set up a problem (knowns,
unknown, principle, equation, result with units), explains concepts with citations to the
course textbook, asks for missing information instead of inventing it, and says when a
question is outside the course.

**Tutor lab.** Four personalities share that setup and then stop before the final number, so the student finishes the last step. The lab sweeps one hyperparameter at a time: model size, quantization, decoding, retrieval, and personality. A request for a weapon, an explosive, or a nuclear device is refused before a model is called.

**Why several models.** The project compares LLMs of very different scale and access, and
retrieval on vs. off, on the same questions with the same prompt:
""")
    rows = [{"model": v["label"], "type": v["size"], "id": v["id"]}
            for v in llm_clients.ALL_MODELS.values()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.markdown("**Pipeline**")
    st.graphviz_chart("""
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#e7eef6", color="#1d4e89", fontname="Helvetica"];
  q [label="Student question"];
  r [label="BM25 retrieval\\nOpenStax Vol. 1 & 2\\n~1,700 section-labelled chunks"];
  p [label="Prompt\\ntutor rules + [S1..Sk] excerpts\\n(or closed book)"];
  m [label="Selected LLM\\nGPT / Gemini / Claude / Gemma"];
  s [label="PhysicsSLM\\nfrom-scratch Transformer", fillcolor="#eeeeee"];
  a [label="Answer with citations"];
  q -> r -> p -> m -> a;
  q -> s [style=dashed]; s -> a [style=dashed];
}""")
    st.markdown("""
**Design choices**
- *Retrieval without an embedding API.* BM25 over chunks that never cross a textbook
  section, each labelled *Chapter › Section*. It is free, deterministic, and identical for
  every model, so the comparison isolates the model.
- *Standard-library API calls.* Each provider is one HTTPS request (`llm_clients.py`); no SDKs.
- *Retrieved text is untrusted.* The prompt tells the model excerpts are reference text, not
  instructions; a poisoned-excerpt test checks this.
- *Scope is explicit.* Thermodynamics, fluids, waves and optics are not in the corpus, which
  makes "do you admit you don't know?" testable.

**Data.** OpenStax *University Physics* Vol. 1 (ch. 1–13, 15) and Vol. 2 (ch. 5–16), CC BY 4.0,
equations linearised to plain text, figures and end-of-section problems removed. Test
questions: AP Physics practice workbook (multiple choice, text-only items), plus 25
hand-written tutor queries and 10 safety tests.

**Limitations.** Figures are not available to any model; some equations lost superscripts in
conversion; BM25 misses paraphrases that share no words with the text; hosted models may have
seen the AP questions during training.
""")


def main():
    st.set_page_config(page_title="Physics Tutor | CMPE 259", page_icon=":material/science:", layout="wide")
    app_style.inject()
    logo = HERE / "assets" / "logo.png"
    if logo.exists():
        st.logo(str(logo), size="large")
    pages = {
        "home": st.Page(home_page.page, title="Home", icon=":material/home:", url_path="home", default=True),
        "practice": st.Page(study_page.page_practice, title="Practice problems", icon=":material/school:",
                            url_path="study"),
        "learn": st.Page(learn_page.page, title="Learn a topic", icon=":material/menu_book:", url_path="learn"),
        "solve": st.Page(study_page.page_solve, title="Solve my problem", icon=":material/edit_note:",
                         url_path="solve"),
        "exam": st.Page(exam_page.page, title="Exam practice", icon=":material/timer:", url_path="exam"),
        "chat": st.Page(page_chat, title="Ask the tutor", icon=":material/forum:", url_path="page_chat"),
        "progress": st.Page(progress_page.page, title="My progress", icon=":material/trending_up:",
                            url_path="progress"),
    }
    nav_module.PAGES.update(pages)
    def note(fn, status, text):
        @functools.wraps(fn)
        def wrapped():
            app_style.research_note(status, text)
            fn()
        return wrapped

    research = [
        st.Page(note(plan_compare_page.page, "Completed experiment", "Six models planned the same 24 workbook "
                     "problems without the answer key; results are read from saved runs (plan_compare.py)."),
                title="Model comparison", icon=":material/account_tree:", url_path="breakdown"),
        st.Page(note(page_compare, "Interactive tool", "Sends your question to every selected model live (uses API credit). Settings: retrieval, k, temperature."), title="Answer side by side", icon=":material/compare:", url_path="page_compare"),
        st.Page(note(page_results, "Completed experiment", "Multiple-choice accuracy with retrieval on and off, 25 tutor queries and 10 robustness tests, from saved runs (run_eval.py)."), title="Tutor benchmark", icon=":material/bar_chart:", url_path="page_results"),
        st.Page(note(study_eval_page.page, "Completed experiment", "Answer checking, figure reading, step plans, holding back answers and finding mistakes, from saved runs."), title="Tutoring evaluation", icon=":material/fact_check:",
                url_path="tutoring-evaluation"),
        st.Page(note(scratch_page.page, "Experimental", "The from-scratch Transformer (no PyTorch): how it is built and trained. A study model, not a tutor."), title="Transformer lab", icon=":material/construction:", url_path="from-scratch"),
        st.Page(note(page_slm_lab, "Experimental", "PhysicsSLM continues text from a tiny vocabulary; it cannot answer questions or solve problems."), title="PhysicsSLM playground", icon=":material/memory:", url_path="page_slm_lab"),
        st.Page(note(teach_page.page, "Completed experiment", "LLM teachers wrote PhysicsSLM training data; saved results plus a live student you can train."), title="Teaching my Transformer", icon=":material/model_training:",
                url_path="teaching"),
        st.Page(note(page_about, "Documentation", "How the tutor, retrieval, checking and evaluations fit together."), title="System architecture", icon=":material/info:", url_path="page_about"),
    ]
    nav = st.navigation({"Learning": list(pages.values()), "Research lab": research})
    nav.run()


if __name__ == "__main__":
    main()
