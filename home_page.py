"""Streamlit page: Home. A welcoming dashboard: pick how to study, continue where you left off."""
import streamlit as st

import app_style as UI
import nav
import session
import study_engine as E
import study_page as SP

CARDS = [
    ("practice", "🎯", "Practice problems", "Adaptive problems broken into steps, with hints when you need them."),
    ("learn", "📘", "Learn a topic", "Short lessons: the big idea, equations, a worked example, a quick check."),
    ("solve", "📷", "Solve my problem", "Type or photograph your own problem and get guided help."),
    ("exam", "⏱️", "Exam practice", "Timed multiple choice under exam conditions, then review."),
    ("chat", "💬", "Ask the tutor", "Ask anything about mechanics or E&M, in your teaching style."),
    ("progress", "📈", "My progress", "What you've mastered, your recurring mistakes, what to review."),
]


def page():
    ss = SP._state()
    UI.page_header("Welcome to Physics Tutor",
                   "AP Physics C and calculus-based physics, one step at a time. Choose how you want to study.",
                   eyebrow="Learning")
    unfinished = [(m, session.get(ss, m)) for m in ("practice", "solve")]
    unfinished = [(m, s) for m, s in unfinished if s and not s.get("finished")]
    if unfinished:
        m, s = unfinished[0]
        with st.container(border=True, key="continue_card"):
            c1, c2 = st.columns([4, 1.2], vertical_alignment="center")
            c1.markdown(f"**Continue where you left off:** {UI.esc(E.title_of(s['problem'], s.get('plan')))}  \n"
                        f"<span class='pt-muted'>{'Practice problems' if m == 'practice' else 'Solve my problem'} · "
                        f"step {s['step'] + 1}</span>", unsafe_allow_html=True)
            if c2.button("Continue", type="primary", icon=":material/play_arrow:", width="stretch"):
                st.switch_page(nav.PAGES[m])
    cols = st.columns(3, gap="medium")
    for n, (key, icon, title, text) in enumerate(CARDS):
        with cols[n % 3], st.container(border=True, key=f"home_{key}"):
            st.markdown(f'<div class="pt-home"><div class="ic">{icon}</div><div class="t">{UI.esc(title)}</div>'
                        f'<div class="d">{UI.esc(text)}</div></div>', unsafe_allow_html=True)
            if st.button("Open", key=f"home_go_{key}", width="stretch",
                         type="primary" if key == "practice" else "secondary"):
                st.switch_page(nav.PAGES[key])
    s = E.progress_summary(E.history(), ss.study_ratings)
    if s["total"]:
        st.caption(f"{s['total']} problems solved · {s['independent']} on your own"
                   + (f" · most practice: {max(s['by_topic'], key=lambda k: s['by_topic'][k]['solved'])}"
                      if s["by_topic"] else ""))
