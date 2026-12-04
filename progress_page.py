"""Streamlit page: My progress. An actionable dashboard computed from the study log (so it persists):
what you've solved alone vs with help, topic levels (only with enough evidence), recurring kinds of
mistakes, what to review, and one clear next action."""
import streamlit as st

import app_style as UI
import checker
import nav
import session
import study_builtin as B
import study_engine as E
import study_page as SP


def _next_action(summary):
    """The single most useful next step."""
    ss = st.session_state
    unfinished = session.get(ss, "practice")
    with st.container(border=True, key="next_action"):
        c1, c2 = st.columns([3, 1.3], vertical_alignment="center")
        if unfinished and not unfinished.get("finished"):
            c1.markdown(f"**Continue studying:** {E.title_of(unfinished['problem'], unfinished.get('plan'))}  \n"
                        f"<span class='pt-muted'>You stopped at step {unfinished['step'] + 1}.</span>",
                        unsafe_allow_html=True)
            if c2.button("Continue", type="primary", icon=":material/play_arrow:", width="stretch"):
                st.switch_page(nav.PAGES["practice"])
            return
        topic = (summary["review_topics"] or summary["untried"] or B.SKILLS)[0]
        why = ("your weakest topic so far" if summary["review_topics"] else "a topic you haven't tried yet")
        c1.markdown(f"**Recommended next lesson:** {topic}  \n<span class='pt-muted'>{why}. Read the lesson, "
                    "then practice it.</span>", unsafe_allow_html=True)
        b1, b2 = c2.columns(2)
        if b1.button("Learn", icon=":material/menu_book:", width="stretch", key="go_learn"):
            ss.learn_topic = topic
            st.switch_page(nav.PAGES["learn"])
        if b2.button("Practice", type="primary", icon=":material/play_arrow:", width="stretch", key="go_practice"):
            if SP.start_topic(topic):
                st.switch_page(nav.PAGES["practice"])


def _stats(summary):
    c = st.columns(4)
    c[0].metric("Problems solved", summary["total"])
    c[1].metric("Solved on your own", f"{summary['independent']}",
                help="No hints, no wrong tries, no step shown")
    rate = summary["independent_rate"]
    c[2].metric("Independent success rate", "—" if rate is None else f"{rate:.0%}",
                help="Share of solved problems done with no help at all")
    c[3].metric("Hints per problem", "—" if summary["avg_hints"] is None else f"{summary['avg_hints']:.1f}")


def _topics(summary, ratings):
    st.markdown("##### :material/trending_up: Topic proficiency")
    SP.topic_cards({k: v["solved"] for k, v in summary["by_topic"].items()}, "progress", per_row=3)
    rows = list(summary["by_topic"].items())
    if rows:
        st.markdown("| Topic | Solved | On your own | With help |\n|---|---|---|---|\n" + "".join(
            f"| {k} | {v['solved']} | {v['independent']} | {v['solved'] - v['independent']} |\n" for k, v in rows))


def _mistakes(summary):
    st.markdown("##### :material/troubleshoot: Recurring mistakes")
    if not summary["mistakes"]:
        st.caption("No mistakes recorded yet. When you check an answer, a wrong one is classified as a concept, "
                   "algebra, arithmetic or units mistake.")
        return
    if not summary["recurring"]:
        st.caption("Not enough evidence for a pattern yet (a kind of mistake needs 3+ occurrences in 2+ problems). "
                   "So far: " + ", ".join(f"{checker.KINDS.get(k, k)} {n}" for k, n in summary["mistakes"].items())
                   + ".")
        return
    for k in summary["recurring"]:
        st.markdown(f"- **{checker.KINDS.get(k, k)}** ({summary['mistakes'][k]} times): {checker.KIND_TIPS.get(k, '')}")


def _review(records):
    bank = {p["id"]: p for p in E.load_bank()}
    items = [(pid, why) for pid, why in E.review_list(records, E.bookmarks()) if pid in bank]
    st.markdown("##### :material/replay: Problems to review")
    if not items:
        st.caption("Problems you missed, needed a step for, or bookmarked will appear here.")
        return
    for pid, why in items[:8]:
        p = bank[pid]
        c1, c2 = st.columns([5, 1.3], vertical_alignment="center")
        c1.markdown(f"**{E.title_of(p)}** <span class='pt-muted'>· {UI.esc(p['skill'])} · {UI.esc(why)}</span>",
                    unsafe_allow_html=True)
        if c2.button("Try again", key=f"rev_{pid}", icon=":material/replay:", width="stretch"):
            SP._start(p, f"Review: {why}", mode="practice")
            st.switch_page(nav.PAGES["practice"])


def page():
    UI.page_header("My progress", "Everything here is computed from the problems you've actually solved.",
                   eyebrow="Learning")
    ss = SP._state()
    records = E.history()
    summary = E.progress_summary(records, ss.study_ratings)
    _next_action(summary)
    if not records:
        with st.container(border=True):
            UI.empty_state("📈", "No problems solved yet",
                           "Solve a problem on Practice problems and your progress will show up here.")
    else:
        _stats(summary)
    left, right = st.columns([3, 2], gap="medium")
    with left:
        _topics(summary, ss.study_ratings)
    with right:
        _mistakes(summary)
        _review(records)
    if records:
        with st.expander(":material/history: Recent problems"):
            head = ("| When | Problem | Topic | Hints | Wrong tries | Step shown | On your own |\n"
                    "|---|---|---|---|---|---|---|\n")
            st.markdown(head + "".join(
                f"| {r.get('time', '')[:16]} | {r.get('problem', '')} | {r.get('skill', '')} | {r.get('hints', 0)} | "
                f"{r.get('wrong', 0)} | {'yes' if r.get('revealed') else ''} | {'✓' if E.independent(r) else ''} |\n"
                for r in reversed(records[-25:])))
    with st.expander(":material/quiz: Set my starting level (placement quiz)"):
        SP.placement(ss)
