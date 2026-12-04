"""Streamlit page: Learn a topic. An interactive textbook chapter per topic: the idea, why it matters,
equations with every symbol defined, a diagram and worked example, misconceptions, OpenStax excerpts,
videos, quick comprehension questions, and a button to practice the topic.

Lessons are hand-written (topics.py): no model call unless the student asks for an explanation in
their own teaching style."""
import streamlit as st

import app_style as UI
import diagrams
import nav
import study_builtin as B
import study_engine as E
import study_page as SP
import study_resources as R
import topics

T = E.tex


def _grid():
    UI.page_header("Learn a topic", "Short, interactive lessons on every AP Physics C topic: the big idea, the "
                   "equations, a worked example, common mistakes and a quick check.", eyebrow="Learning")
    stats = E.skill_stats(E.history())
    for n, skill in enumerate(B.SKILLS):
        if n % 3 == 0:
            cols = st.columns(3, gap="small")
        les = topics.lesson(skill)
        with cols[n % 3], st.container(border=True, key=f"topic_{n}"):
            solved = stats.get(skill, {}).get("solved", 0)
            st.markdown(f"**{les['icon']} {skill}**  \n<span class='pt-muted'>{UI.esc(les['blurb'])}</span>"
                        + (f"<br><span class='pt-muted'>✓ {solved} problem{'s' if solved != 1 else ''} solved</span>"
                           if solved else ""), unsafe_allow_html=True)
            if st.button("Open lesson", key=f"open_{skill}", icon=":material/menu_book:", width="stretch"):
                st.session_state.learn_topic = skill
                st.rerun()


def _equations(les):
    for latex, symbols in les["equations"]:
        with st.container(border=True):
            st.latex(latex)
            defs = [f"${k}$: {v}" if k else v for k, v in symbols.items()]
            st.markdown("  \n".join(f"<span class='pt-muted'>{T(d)}</span>" for d in defs), unsafe_allow_html=True)


def _example(les):
    p = next((x for x in B.BUILTIN if x["id"] == les["example"]), None)
    if not p:
        return
    c1, c2 = st.columns([3, 2], gap="medium")
    with c1:
        st.markdown(T(p["text"]))
        UI.quantity_cards(p.get("givens"))
        for n, s in enumerate(p["steps"], 1):
            ans = f"{s['answer']} {s.get('unit') or ''}".strip()
            with st.expander(f"Step {n}: {s['title']}"):
                st.markdown(f"**{T(s['prompt'])}**")
                st.markdown(T(s["explanation"]))
                st.markdown(f"Answer: **{T(ans)}**")
    with c2:
        fig = diagrams.draw(p["diagram"]) if p.get("diagram") else None
        if fig is not None:
            import io
            buf = io.BytesIO()
            fig.savefig(buf, format="svg", bbox_inches="tight")
            diagrams.plt.close(fig)
            UI.image_html(buf.getvalue(), "image/svg+xml", max_height=300, alt="diagram for the worked example")
            if p.get("diagram"):
                st.caption(diagrams.describe(p["diagram"]) or "")


def _quiz(skill, les):
    done = st.session_state.setdefault("learn_quiz", {})
    for i, (q, opts, right, why) in enumerate(les["questions"]):
        key = f"{skill}_{i}"
        with st.container(border=True):
            pick = st.radio(f"**{i + 1}.** {q}", opts, index=None, key=f"lq_{key}")
            if st.button("Check", key=f"lqc_{key}", disabled=pick is None):
                done[key] = pick == opts[right]
            if key in done:
                if done[key]:
                    st.success(f"Right. {why}", icon=":material/check_circle:")
                else:
                    st.error(f"Not quite. {why}", icon=":material/error:")


def _excerpts(skill, les):
    try:
        import rag
        hits = rag.retrieve(f"{skill} {les['blurb']}", 3)
    except Exception:  # noqa: BLE001 - the corpus is optional
        st.caption("The textbook corpus isn't available here.")
        return
    for chunk, _ in hits:
        with st.expander(f"OpenStax · {chunk.label}"):
            st.markdown(chunk.text[:1500] + ("…" if len(chunk.text) > 1500 else ""))


def _my_style(skill):
    """Optional: the tutor explains the topic in the student's saved teaching style (one model call)."""
    import llm_clients
    import tutor
    model = SP._tutor()
    if not model:
        st.caption("Add an API key to have the tutor explain this topic in your teaching style.")
        return
    key = f"learn_style_{skill}"
    if st.button("Explain it in my teaching style", icon=":material/auto_awesome:", key="learn_style_btn",
                 help="Uses your teaching style from Study settings"):
        with st.spinner("Writing your explanation…"):
            try:
                res = tutor.ask(model, f"Teach me the key ideas of {skill} for AP Physics C: the main concept, the "
                                       "most important equations, and one example.", use_rag=True,
                                persona=SP._style())
                st.session_state[key] = (model, res.answer or f"Sorry, that failed: {res.error}")
            except Exception as e:  # noqa: BLE001
                st.session_state[key] = (model, f"Sorry, that failed: {e}")
    if key in st.session_state:
        m, text = st.session_state[key]
        with st.chat_message("assistant", avatar=SP.TP.avatar(m)):
            st.caption(f"{SP.TP.persona(m)['name']} · {llm_clients.ALL_MODELS[m]['label']}")
            st.markdown(T(text))


def _lesson(skill):
    les = topics.lesson(skill)
    c1, c2 = st.columns([5, 1.6], vertical_alignment="bottom")
    with c1:
        st.markdown(f'<div class="pt-crumbs">Learn a topic / {UI.esc(skill)}</div>'
                    f'<div class="pt-ptitle">{les["icon"]} {UI.esc(skill)}</div>'
                    f'<div class="pt-meta">{UI.esc(les["blurb"])}</div>', unsafe_allow_html=True)
    with c2:
        if st.button("All topics", icon=":material/apps:", type="tertiary"):
            st.session_state.learn_topic = None
            st.rerun()
    left, right = st.columns([7, 4], gap="medium")
    with left:
        with st.container(border=True):
            c1, c2 = st.columns([2, 2], vertical_alignment="center")
            c1.markdown('<div class="pt-label">The big idea</div>', unsafe_allow_html=True)
            how = c2.segmented_control("Explanation", ["Standard", "In plain words"], default="Standard",
                                       key=f"learn_level_{skill}", label_visibility="collapsed",
                                       help="New to this topic, or rusty? Try the plain-words version first.")
            if how == "In plain words" and les.get("simple"):
                st.markdown(T(les["simple"]))
                st.success("**Everyday example:** " + T(les["simple_example"]), icon=":material/emoji_objects:")
                st.caption("Ready for the real thing? Switch back to Standard for the equations-level version.")
            else:
                st.markdown(T(les["concept"]))
            st.info(T(les["why"]), icon=":material/lightbulb:")
        st.markdown("##### :material/function: Key equations")
        _equations(les)
        st.markdown("##### :material/school: Worked example")
        with st.container(border=True):
            _example(les)
        st.markdown("##### :material/report: Common misconceptions")
        with st.container(border=True):
            st.markdown("\n".join(f"- {T(m)}" for m in les["misconceptions"]))
    with right:
        with st.container(border=True):
            st.markdown('<div class="pt-label">Ready to practice?</div>', unsafe_allow_html=True)
            st.caption(f"Start a {skill} problem at your level, one step at a time.")
            if st.button(f"Practice {skill}", type="primary", icon=":material/play_arrow:", width="stretch"):
                if SP.start_topic(skill):
                    st.switch_page(nav.PAGES["practice"])
                else:
                    st.info("You've seen every problem on this topic in this session.")
        st.markdown("##### :material/quiz: Check your understanding")
        _quiz(skill, les)
        st.markdown("##### :material/menu_book: From the textbook")
        _excerpts(skill, les)
        st.markdown("##### :material/smart_display: Videos")
        for group, title, url in R.for_skills([skill]):
            st.markdown(f":material/play_circle: [{title}]({url})")
        with st.expander(":material/auto_awesome: Explain it my way"):
            _my_style(skill)


def page():
    SP._state()
    SP._sidebar(st.session_state)
    skill = st.session_state.get("learn_topic")
    if skill in topics.LESSONS:
        _lesson(skill)
    else:
        _grid()
