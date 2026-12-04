"""Streamlit page: Study.

Layout: navigation sidebar | problem workspace | persistent tutor panel.
A problem is solved one subproblem at a time; the next step unlocks only when the current
one is answered correctly. Hints get stronger; after three hints (or three wrong tries) a
step can be shown, but it still has to be entered to move on. The tutor panel answers
questions about the problem without giving away the current step. Logic lives in
study_engine.py; shared visual pieces in app_style.py.
"""
import io

import streamlit as st

import app_style as UI
import calc
import checker
import diagrams
import llm_clients
import llm_vision
import session
import sims
import study_builtin as B
import study_engine as E
import study_resources as R
import tutor_personas as TP
import units

DEFAULT_MODEL = "gpt-5.4-mini"
T = E.tex   # model math -> Streamlit math
ACTIONS = [("start", "Help me get started", ":material/flag:", "What to figure out first on this step"),
           ("hint", "Give me a hint", ":material/lightbulb:", "The next hint for this step (they get stronger)"),
           ("equation", "Explain this concept", ":material/function:", "The idea and equation behind this step"),
           ("diagram", "Explain the diagram", ":material/image:", "What the diagram shows and what matters"),
           ("similar", "Show a similar example", ":material/content_copy:", "A worked example of a similar problem"),
           ("reason", "Check my reasoning", ":material/fact_check:", "Type or photograph your work; I'll point "
            "out the first thing to fix")]
MECH_OR_EM = {"Electrostatics": "E&M", "Circuits": "E&M", "Magnetism": "E&M"}
MODES = {"practice": "Practice", "learn": "Learn a topic", "solve": "My problem"}


# ------------------------------------------------------------------ state

def _state():
    ss = st.session_state
    if "study_ratings" not in ss:
        past = [] if ss.get("study_fresh") else E.history()
        ss.study_ratings = E.ratings_from_history(past, _bank())
        ss.study_seen = set()
        ss.study_done = []
        ss.study_placed = False
    return ss


@st.cache_data(show_spinner=False)
def _bank():
    return E.load_bank()


# Models that can plan steps, grade written answers and read photos (they need to see images),
# in order of preference. Any tutor can talk; when the tutor can't do these jobs, the first
# available model here does them behind the scenes.
WORKERS = ["gpt-5.4-mini", "gpt-5.5", "gemini-3.8-flash", "claude-sonnet-5-5", "claude-haiku-5-5",
           "gemini-3.1-pro-preview"]


def _ready(k):
    return k in llm_clients.ALL_MODELS and llm_clients.has_key(llm_clients.ALL_MODELS[k]["provider"])


def _models():
    """Tutors you can talk to. PhysicsSLM is left out here: it continues text but can't hold a conversation
    (it is on the Tutor chat and PhysicsSLM lab pages)."""
    keys = TP.APP_MODELS + (TP.OPTIONAL_MODELS if st.session_state.get("more_tutors") else [])
    return [k for k in keys if k != "physics-slm" and _ready(k)]


def _tutor():
    """The model the student talks to."""
    t = st.session_state.get("study_model")
    return t if t and _ready(t) else None


def _model():
    """The model that plans steps, grades and reads photos: the tutor if it can, otherwise the best available."""
    t = _tutor()
    if t and llm_vision.supports_vision(t):
        return t
    return next((k for k in WORKERS if _ready(k) and llm_vision.supports_vision(k)), None)


def _style():
    """The student's teaching style (Direct by default), shared by all pages."""
    import tutor_personas
    if "style_spec" not in st.session_state:
        st.session_state.style_spec = {**tutor_personas.DEFAULT_SPEC, **(E.load_prefs().get("style_spec") or {})}
    return st.session_state.style_spec


def _tutor_key():
    return _tutor() or DEFAULT_MODEL


def _tutor_note():
    t, w = _tutor(), _model()
    style = TP.style_of(_tutor_key(), _style())
    bits = [f"{style} style"] if style else []
    if t and w and t != w:
        bits.append(f"steps & grading by {llm_clients.ALL_MODELS[w]['label']}")
    return " · ".join(bits)


def _tutor_avatar():
    return TP.avatar(_tutor_key())


def _start(problem, reason="", mode=None):
    """Start a problem on a learning page (default: the page showing). Other pages' problems are kept."""
    ss = st.session_state
    mode = mode or ss.get("study_active_mode") or "practice"
    new = {"problem": problem, "plan": None, "plan_error": "", "step": 0, "answers": {},
                "hints": {}, "wrong": {}, "revealed": {}, "finished": False, "reason": reason,
                "mode": "Guided", "chat": [], "diagram": problem.get("diagram"), "fb": None,
                "sim_used": False, "reason_open": False, "mc": {}, "final_wrong": 0, "mistakes": [],
                "verified": {},
                "shortcut": False, "eq_open": False, "origin": mode}
    session.put(ss, mode, new)
    ss.study_seen.add(problem["id"])
    try:   # remembered so it shows in "My past problems" and can be tried again later
        if problem["id"].startswith(("OWN-", "GEN-")):
            E.save_problem(problem)
        E.log_event({"started": problem["id"], "topic": problem.get("skill")})
    except OSError:
        pass


def _ensure_plan(s):
    if s["plan"] is not None or s["plan_error"]:
        return
    p = s["problem"]
    msg = ("Breaking the problem into steps" + (" and checking the answer with a second solution (about 30 s)…"
           if not p.get("key") else "…"))
    with st.spinner(msg if not p.get("steps") else ""):
        plan, issues = E.get_plan(p, _model(), llm_vision.chat if _model() else None)
    if plan is None:
        s["plan_error"] = "; ".join(issues)
    else:
        s["plan"] = plan
        if not p.get("skill") and plan.get("skill"):
            p["skill"] = plan["skill"]


# ------------------------------------------------------------------ sidebar (settings, collapsible)

def _sidebar(ss):
    with st.sidebar.expander(":material/tune: Study settings", expanded=False):
        st.toggle("Show more tutors", key="more_tutors",
                  help="Also offer models that were not part of the evaluation (they need working API credits).")
        models = _models()
        if models:
            st.selectbox("Tutor", models, key="study_model",
                         index=models.index(DEFAULT_MODEL) if DEFAULT_MODEL in models else 0,
                         format_func=lambda k: f"{TP.persona(k)['name']} · {llm_clients.ALL_MODELS[k]['label']}"
                         + (" · runs on this computer" if llm_clients.ALL_MODELS[k]["provider"] == "local" else ""),
                         help="Who you talk to. Qwen and Llama run on this computer (the first reply loads the "
                              "model, which takes a little while). Planning steps, grading written answers and "
                              "reading photos need a model that can see images, so for Qwen and Llama a GPT, "
                              "Gemini or Claude model does those jobs.")
            UI.style_picker(_tutor_key(), page="study")
            if _model() and _model() != _tutor():
                st.caption(f":material/engineering: Steps, grading and photos: "
                           f"{llm_clients.ALL_MODELS[_model()]['label']}")
            elif not _model():
                st.caption(":material/info: No OpenAI, Gemini or Claude key: workbook problems and photos are off; "
                           "the 13 practice problems and the tutor chat still work.")
        else:
            st.session_state["study_model"] = None
            st.caption(":material/info: No API key found: the 13 practice problems work fully; workbook "
                       "problems, photos and the tutor chat need a key.")
        if st.button("Reset my progress", icon=":material/restart_alt:",
                     help="Start from scratch in this session (the study log is kept for the evaluation)."):
            for k in ("study_ratings", "study_seen", "study_done", "study_placed"):
                st.session_state.pop(k, None)
            session.clear_all(st.session_state)
            st.session_state["study_fresh"] = True
            st.rerun()


# ------------------------------------------------------------------ choosing a problem

DIFFICULTIES = ["Any", "Easier", "Medium", "Harder", "Hardest"]
SOURCES = {"Any": None, "Practice set": ["Practice"], "AP Physics C workbook": ["AP"]}


def _skills_filter():
    t = st.session_state.get("pf_topic")
    return [t] if t and t != "Any" else (st.session_state.get("study_focus_skills") or None)


def _filtered_bank(bank):
    d = st.session_state.get("pf_difficulty", "Any")
    return [p for p in bank if d == "Any" or _difficulty(p.get("difficulty", 1000))[1] == d]


def _next(bank, skills=None):
    """Next problem for the Practice filters (or `skills`); when focus topics run out, widen to all topics."""
    ss = st.session_state
    kw = dict(sources=SOURCES.get(ss.get("pf_source", "Any")), has_model=bool(_model()))
    pool = _filtered_bank(bank)
    p, reason = E.next_problem(pool, ss.study_ratings, ss.study_seen, skills=skills or _skills_filter(), **kw)
    if p is None and ss.get("study_focus_skills") and not skills:
        ss.study_focus_skills = None
        p, reason = E.next_problem(pool, ss.study_ratings, ss.study_seen, skills=None, **kw)
        if p is not None:
            reason = "No more problems on your focus topic, so: " + reason
    return p, reason


def start_topic(skill):
    """Start the best next problem on one topic, on the Practice page. Returns False if none is left."""
    _state()
    p, reason = E.next_problem(_bank(), st.session_state.study_ratings, st.session_state.study_seen,
                               skills=[skill], has_model=bool(_model()))
    if p is None:
        return False
    _start(p, f"Practice for {skill}. " + reason, mode="practice")
    return True


def topic_cards(counts, where="practice", per_row=5):
    """Your topic levels as cards you can act on: Practice starts a problem on that topic at your level,
    Lesson opens it on Learn a topic. A level only shows once there is enough evidence (3+ problems)."""
    import nav
    ss = st.session_state
    ratings = ss.study_ratings.r
    for n, skill in enumerate(B.SKILLS):
        if n % per_row == 0:
            cols = st.columns(per_row, gap="small")
        solved = counts.get(skill, 0)
        enough = solved >= E.MIN_EVIDENCE
        r = ratings.get(skill, 1000)
        pct = int(max(4, min(100, (r - 800) / 5))) if enough else 0
        label = (f"{E.level_name(r)} · {solved} solved" if enough else
                 f"Not rated yet · {solved}/{E.MIN_EVIDENCE}")
        with cols[n % per_row], st.container(border=True, key=f"tcard_{where}_{n}"):
            st.markdown(f'<div class="pt-m bare{"" if enough else " nodata"}"><div class="k">{UI.esc(skill)}</div>'
                        f'<div class="bar"><div style="width:{pct}%"></div></div><div class="l">{label}</div></div>',
                        unsafe_allow_html=True)
            b1 = b2 = st
            if b1.button("Practice", key=f"tc_p_{where}_{n}", type="secondary", icon=":material/play_arrow:",
                         help=f"Start a {skill} problem at your level", width="stretch"):
                if start_topic(skill):
                    if where != "practice":
                        st.switch_page(nav.PAGES["practice"])
                    st.rerun()
                else:
                    st.toast(f"You've seen every {skill} problem in this session.")
            if b2.button("Lesson", key=f"tc_l_{where}_{n}", type="tertiary", icon=":material/menu_book:",
                         help=f"Open the {skill} lesson", width="stretch"):
                ss.learn_topic = skill
                st.switch_page(nav.PAGES["learn"])


def _videos(skills, query=None):
    items = R.for_skills(skills)
    if not items and not query:
        st.caption("No videos for this topic yet.")
    for group, title, url in items:
        st.markdown(f":material/play_circle: [{title}]({url})  \n<small style='color:#6B7685'>{group}</small>",
                    unsafe_allow_html=True)
    if query:
        st.markdown(f":material/search: [Search YouTube for “{query}”]({R.youtube_search(query)})")


def _focus(ss, bank):
    with st.form("focus_form", border=False):
        c1, c2 = st.columns([4, 1.3], vertical_alignment="bottom")
        req = c1.text_input("What do you want to practice?", key="focus_req",
                            placeholder="e.g. rolling without slipping, or when is momentum conserved?")
        go_ = c2.form_submit_button("Find problems", type="primary", icon=":material/search:", width="stretch")
    if go_ and req.strip():
        with st.spinner("Finding the best problems…"):
            ss.study_focus = E.focus_problems(bank, req.strip(), _model(), llm_vision.chat if _model() else None,
                                              seen=ss.study_seen, has_model=bool(_model()))
            ss.study_focus["request"] = req.strip()
            ss.study_focus_skills = ss.study_focus["skills"] or None
    f = ss.get("study_focus")
    if not f:
        st.caption("Describe a topic or something that confuses you; the tutor picks three problems, "
                   "easiest first, and finds videos on it.")
        return
    if f.get("summary"):
        st.markdown(f"**{f['summary']}**")
    if f["skills"]:
        UI.chips(*[(sk, "orange") for sk in f["skills"]])
    if not f["picks"]:
        st.info("No problems matched. Try different words, or choose topics in Study settings.",
                icon=":material/search_off:")
    left, right = st.columns([3, 2], gap="medium")
    with left:
        for n, (p, why) in enumerate(f["picks"]):
            with st.container(border=True):
                st.markdown(f"**{n + 1}. {E.title_of(p)}**")
                st.caption(T(why))
                if st.button("Start", key=f"focus_go_{p['id']}", icon=":material/play_arrow:"):
                    _start(p, f"Picked for “{f['request']}”")
                    st.rerun()
        if f.get("reading"):
            st.caption(":material/menu_book: Read first (OpenStax): " + "; ".join(f["reading"]))
    with right:
        st.markdown("##### :material/smart_display: Videos")
        _videos(f["skills"], f.get("search_query") or f["request"])


def _pick_next(ss):
    bank = _bank()
    rec, choose, describe, new, past = st.tabs([
        ":material/recommend: Recommended", ":material/tune: Choose", ":material/edit_note: Describe",
        ":material/auto_awesome: New problem", ":material/history: My past problems"])
    with rec:
        c1, c2 = st.columns([1.3, 2], vertical_alignment="center")
        if c1.button("Start my next problem", type="primary", width="stretch", icon=":material/play_arrow:"):
            p, reason = _next(bank)
            if p is None:
                st.info(reason)
            else:
                _start(p, reason)
                st.rerun()
        c2.caption("Picked from your weakest topic at about your level, with a review problem every fourth time. "
                   "Filters from “Choose a problem” apply.")
    with choose:
        c1, c2, c3 = st.columns(3)
        c1.selectbox("Topic", ["Any"] + B.SKILLS, key="pf_topic")
        c2.selectbox("Difficulty", DIFFICULTIES, key="pf_difficulty")
        has_wb = any(p["source"].startswith("AP") for p in bank)
        c3.selectbox("Source", list(SOURCES) if has_wb else ["Any", "Practice set"], key="pf_source",
                     help=None if has_wb else "The AP Physics C workbook problems are not on this computer.")
        pool = [p for p in _filtered_bank(bank) if E.playable(p, bool(_model()))
                and (not _skills_filter() or p["skill"] in _skills_filter())
                and (SOURCES.get(ss.get("pf_source", "Any")) is None
                     or any(p["source"].startswith(x) for x in SOURCES[ss.get("pf_source", "Any")]))]
        st.caption(f"{len(pool)} problem{'s' if len(pool) != 1 else ''} match.")
        c1, c2 = st.columns([1.3, 2])
        if c1.button("Start a matching problem", type="primary", icon=":material/play_arrow:", width="stretch",
                     disabled=not pool):
            p, reason = _next(bank)
            if p is None:
                st.info(reason)
            else:
                _start(p, reason)
                st.rerun()
        if pool:
            with c2.popover("Pick one from the list", icon=":material/list:", width="stretch"):
                choice = st.selectbox("Problem", pool, format_func=lambda p: f"{p['skill']} · {E.title_of(p)} · "
                                      f"{_difficulty(p.get('difficulty', 1000))[1]}", key="study_browse")
                if st.button("Start this problem", icon=":material/play_arrow:"):
                    _start(choice, "Chosen from the list.")
                    st.rerun()
    with describe:
        _focus(ss, bank)
    with new:
        _generate(ss)
    with past:
        _past(ss, bank)


def _topic_rating(skill):
    return st.session_state.study_ratings.r.get(skill, 1000)


def _generate(ss):
    """A brand-new problem at the student's level, written by the tutor model (not from any book)."""
    if not _model():
        st.info("Writing new problems needs an API key (see Study settings). Everything else works without one.",
                icon=":material/key:")
        return
    weakest = min(B.SKILLS, key=lambda k: (_topic_rating(k), k))
    c1, c2, c3 = st.columns([1.4, 1.2, 1.2])
    skill = c1.selectbox("Topic", B.SKILLS, index=B.SKILLS.index(weakest), key="gen_topic",
                         help="Starts on your weakest topic")
    level = c2.selectbox("Difficulty", ["At my level", "A bit easier", "A bit harder"], key="gen_level")
    kind = c3.selectbox("Format", ["Multiple choice", "Number or formula"], key="gen_kind")
    sub = st.text_input("Anything specific? (optional)", key="gen_sub",
                        placeholder="e.g. inclined planes with friction, or RC circuits charging")
    target = _topic_rating(skill) + {"At my level": 0, "A bit easier": -100, "A bit harder": 100}[level]
    target = max(900, min(1300, target))
    c1, c2 = st.columns([1.3, 2], vertical_alignment="center")
    go_ = c1.button("Write me a new problem", type="primary", icon=":material/auto_awesome:", width="stretch",
                    key="gen_go")
    c2.caption(f"Your {skill} level: **{E.level_name(_topic_rating(skill))}**, so this one will be "
               f"**{_difficulty(target)[1].lower()}**. It is written fresh, not taken from a book: its steps are "
               "checked by a second, independent solution and flagged if the two disagree.")
    if go_:
        recent = [q.get("title") or q["text"][:50] for q in E.saved_problems().values()
                  if q["id"].startswith("GEN-") and q.get("skill") == skill][-6:]
        with st.spinner("Writing a new problem for you…"):
            p, err = E.generate_problem(skill, target, _model(), llm_vision.chat, kind=kind,
                                        subtopic=sub.strip(), avoid=recent)
        if p is None:
            st.error(err, icon=":material/error:")
            return
        _start(p, f"A new {skill} problem written for your level ({E.level_name(_topic_rating(skill))}).")
        st.rerun()


def _past(ss, bank):
    """Every problem you've started, with how it went, and Try again from the beginning."""
    known = {p["id"]: p for p in bank}
    known.update(E.saved_problems())
    items = [a for a in E.attempts() if a["problem"] in known]
    if not items:
        st.caption("Problems you start will be listed here, so you can come back and try them again.")
        return
    c1, c2 = st.columns(2)
    topic = c1.selectbox("Topic", ["All topics"] + B.SKILLS, key="past_topic")
    status = c2.selectbox("Show", ["All", "Needs another try", "Not finished", "Solved on your own"],
                          key="past_status")
    def keep(a):
        label = E.outcome(a)[0]
        sk = a["skill"] or known[a["problem"]].get("skill")
        return ((topic == "All topics" or sk == topic) and
                (status == "All" or status == "Not finished" and label == "Not finished"
                 or status == "Solved on your own" and label == "Solved on your own"
                 or status == "Needs another try" and label in ("Needed a step shown", "Solved with help")))
    items = [a for a in items if keep(a)]
    st.caption(f"{len(items)} problem{'s' if len(items) != 1 else ''}. Try again starts it fresh: "
               "no hints or answers carried over.")
    limit = ss.get("past_limit", 10)
    for a in items[:limit]:
        p = known[a["problem"]]
        label, color = E.outcome(a)
        rec = a["record"] or {}
        detail = (f" · {rec.get('hints', 0)} hint{'s' if rec.get('hints', 0) != 1 else ''}, "
                  f"{rec.get('wrong', 0)} wrong tr{'ies' if rec.get('wrong', 0) != 1 else 'y'}" if rec else "")
        with st.container(border=True, key=f"past_{a['problem']}"):
            c1, c2 = st.columns([5, 1.4], vertical_alignment="center")
            c1.markdown(f"**{T(E.title_of(p))}** :{color}-badge[{label}]  \n"
                        f"<span class='pt-muted'>{UI.esc(a['skill'] or p.get('skill') or '')} · "
                        f"{UI.esc(p.get('source', ''))} · last {a['last'][:16]} · "
                        f"{a['tries']} attempt{'s' if a['tries'] != 1 else ''}{detail}</span>",
                        unsafe_allow_html=True)
            if c2.button("Try again", key=f"past_go_{a['problem']}", icon=":material/replay:", width="stretch"):
                _start(p, f"Trying again ({label.lower()} last time).", mode="practice")
                st.rerun()
    if len(items) > limit and st.button("Show more", key="past_more", type="tertiary"):
        ss.past_limit = limit + 10
        st.rerun()


def _own(ss):
    """Solve my problem: enter → confirm what the tutor understood → choose guided / worked / conceptual."""
    d = ss.get("solve_draft")
    if d is None:
        _own_input(ss)
    else:
        _own_confirm(ss, d)


def _own_input(ss):
    c1, c2 = st.columns([1, 1], gap="medium")
    text = c1.text_area("Type a problem (multiple choice or free response)", key="own_text", height=150,
                        placeholder="A 3.0 kg box slides down a 20° ramp with friction coefficient 0.2. "
                                    "What is its acceleration?")
    photo = c2.file_uploader("…or upload a photo or screenshot", type=["png", "jpg", "jpeg", "webp"],
                             key="own_photo")
    if not _model():
        st.info("Reading and planning your own problems needs an API key for an image-capable model "
                "(see Study settings). The practice problems work without one.", icon=":material/key:")
    if st.button("Read my problem", type="primary", key="own_read", icon=":material/document_scanner:",
                 disabled=not _model()):
        if not (text.strip() or photo):
            st.warning("Type a problem or upload a photo first.", icon=":material/edit:")
            return
        with st.spinner("Reading your problem…"):
            if photo is not None:
                p, err = E.transcribe(photo.getvalue(), photo.type or "image/png", _model(), llm_vision.chat)
                if p is None:
                    st.error(f"I couldn't read a physics problem in that image ({err}). Try a sharper, "
                             "straight-on photo, or type the problem.", icon=":material/error:")
                    return
                if text.strip():
                    p["text"] = text.strip() + "\n\n" + p["text"]
            else:
                p = E.own_problem(*E.split_options(text.strip()))   # typed (A)…(E) become real choices
            body = p["text"] + ("\n" + "\n".join(f"({k}) {v}" for k, v in p["options"].items())
                                if p.get("options") else "")
            a, err = E.analyze_problem(body, _model(), llm_vision.chat)
        if a is None:
            st.error(f"Something went wrong reading the problem: {err}", icon=":material/error:")
            return
        ss.solve_draft = {"problem": p, "analysis": a}
        st.rerun()


def _own_confirm(ss, d):
    p, a = d["problem"], d["analysis"]
    if not a.get("is_physics", True):
        st.warning("This doesn't look like a physics problem I can tutor. Try rewording it, or ask it on "
                   "**Ask the tutor**.", icon=":material/help:")
        if st.button("Start over", icon=":material/restart_alt:"):
            ss.solve_draft = None
            st.rerun()
        return
    st.markdown('<div class="pt-eyebrow">Step 1 · Check what I understood</div>', unsafe_allow_html=True)
    raw = a.get("problem_text") or p["text"]
    if p.get("options") and not E.split_options(raw)[1]:
        raw += "\n" + "\n".join(f"({k}) {v}" for k, v in p["options"].items())
    with st.expander(":material/edit: Something wrong? Edit the problem text"):
        edited = st.text_area("Problem text (math in $…$)", value=raw, height=150, key="own_confirm_text")
    stem, opts = E.split_options(edited)
    with st.container(border=True):
        st.markdown(T(stem))           # the problem, rendered with its math
        if opts:
            UI.option_tiles(opts, T)
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown("**Known**")
        UI.quantity_cards(a["knowns"]) if a["knowns"] else st.caption("No values found.")
    with c2:
        st.markdown("**To find**")
        st.markdown("  \n".join(f"{T('$' + u.get('symbol', '?') + '$')} — {u.get('name', '')}"
                                 for u in a["unknowns"]) or "Not clear yet.")
        if a.get("concepts"):
            UI.chips(*[(c, "blue") for c in a["concepts"][:5]])
    for issue in a["issues"]:
        st.warning(f"**Missing or unclear:** {issue} You can add it with “Edit the problem text”.",
                   icon=":material/help:")
    st.markdown('<div class="pt-eyebrow">Step 2 · How do you want help?</div>', unsafe_allow_html=True)
    b1, b2, b3, b4 = st.columns([1, 1, 1, .7])
    prob = {**E.own_problem(stem, opts or None, p.get("image_bytes"), p.get("mime") or "image/png",
                            p.get("figure_description") or ""), "skill": a.get("topic")}
    if b1.button("Guide me", type="primary", icon=":material/stairs:", width="stretch",
                 help="Solve it one step at a time with hints, like Practice problems"):
        _start(prob, "Your problem.", mode="solve")
        ss.solve_draft = None
        st.rerun()
    if b2.button("Worked solution", icon=":material/description:", width="stretch",
                 help="The complete solution, checked against a second independent solution"):
        with st.spinner("Solving it and checking with a second, independent solution (about 30 s)…"):
            plan, issues = E.get_plan(prob, _model(), llm_vision.chat)
        d["worked"] = (plan, issues)
    if b3.button("Concepts only", icon=":material/lightbulb:", width="stretch",
                 help="The ideas and strategy, without solving it"):
        import tutor
        with st.spinner("Explaining…"):
            try:
                res = tutor.ask(_tutor() or _model(), "Explain the physics concepts and the strategy for this "
                                "problem, without solving it or giving the final answer:\n\n" + prob["text"]
                                + "".join(f"\n({k}) {v}" for k, v in (prob.get("options") or {}).items()),
                                use_rag=True, persona=_style())
                d["concept"] = (res.model, res.answer or f"Sorry, that failed: {res.error}", res.sources)
            except Exception as e:  # noqa: BLE001
                d["concept"] = (_model(), f"Sorry, that failed: {e}", [])
    if b4.button("Start over", icon=":material/restart_alt:", width="stretch", type="tertiary"):
        ss.solve_draft = None
        st.rerun()
    if d.get("worked"):
        _worked_solution(*d["worked"])
    if d.get("concept"):
        m, text, sources = d["concept"]
        with st.chat_message("assistant", avatar=TP.avatar(m)):
            st.caption(f"{TP.persona(m)['name']} · {llm_clients.ALL_MODELS.get(m, {}).get('label', m)}")
            st.markdown(T(text))
            if sources:
                with st.expander("Textbook passages used"):
                    for label, _, txt in sources:
                        st.markdown(f"**{label}**")
                        st.caption(txt[:500] + "…")


def _worked_solution(plan, issues):
    if plan is None:
        st.error("I couldn't produce a reliable solution: " + "; ".join(issues), icon=":material/error:")
        return
    with st.container(border=True):
        st.markdown("#### :material/description: Worked solution")
        check = plan.get("check", "")
        if check.startswith("agreed"):
            st.caption(":material/verified: A second, independent AI solution reached the same answer.")
        elif check == "disagreed":
            st.warning("Two independent AI solutions disagreed. Treat this solution with caution.",
                       icon=":material/warning:")
        st.caption(":material/smart_toy: Written by an AI model; your problem has no answer key.")
        for n, stp in enumerate(plan["steps"], 1):
            ans = f"{stp['answer']} {stp.get('unit') or ''}".strip()
            st.markdown(f"**{n}. {T(stp['title'])}** — {T(stp['prompt'])}  \n{T(stp.get('explanation') or '')}  \n"
                        f"→ **{T(ans)}**")
        if plan.get("final_answer"):
            st.success(f"**Final answer:** {T(plan['final_answer'])}", icon=":material/flag:")


def placement(ss):
    """Quick placement quiz: one question per area sets the starting levels."""
    if ss.study_placed:
        st.success("Placement done. Your starting levels are set; retake it any time.", icon=":material/check:")
    with st.form("placement", border=False):
        picks = {}
        cols = st.columns(2, gap="medium")
        for i, q in enumerate(B.PLACEMENT):
            with cols[i % 2]:
                picks[q["skill"]] = st.radio(f"**{i + 1}.** {q['q']}", q["options"], index=None, key=f"place_{i}")
        if st.form_submit_button("Score my quiz", type="primary"):
            results = {q["skill"]: picks[q["skill"]] == q["answer"] for q in B.PLACEMENT}
            ss.study_ratings.seed_from_placement(results)
            ss.study_placed = True
            st.success(f"{sum(results.values())} / {len(results)} correct. Starting levels set.")


def _intro_card():
    with st.container(border=True):
        UI.tutor_card(_tutor_key(), f"{TP.style_of(_tutor_key(), _style())} style", big=True, show_tagline=False)
        st.markdown("")
        st.markdown("**How a session works**\n\n"
                    "1. Pick a problem, or describe what you want to practice.\n"
                    "2. Answer one small step at a time: numbers, formulas or choices.\n"
                    "3. Stuck? Ask for a hint or ask me a question. I'll guide you without giving "
                    "the answer away.")


def _landing(ss, mode):
    left, right = st.columns([7, 3.6], gap="large")
    with left:
        if mode == "solve":
            UI.page_header("Solve my problem", "Type or photograph any mechanics or E&M problem, multiple choice or "
                           "free response. The tutor breaks it into steps you solve one at a time.", eyebrow="Learning")
            with st.container(border=True):
                _own(ss)
        else:
            UI.page_header("Practice problems", "Multiple-choice and numeric problems, one step at a time. Each step "
                           "unlocks when you solve the one before it.", eyebrow="Learning")
            with st.container(border=True):
                _pick_next(ss)
            stats = E.skill_stats(E.history())
            shown = B.SKILLS
            st.markdown("##### :material/trending_up: Your topic levels")
            st.caption("Pick a topic to practice it at your level, or open its lesson.")
            topic_cards({k: v["solved"] for k, v in stats.items()}, "practice")
    with right:
        _intro_card()


# ------------------------------------------------------------------ problem header and statement

def _difficulty(d):
    n = 1 + (d >= 1000) + (d >= 1100) + (d >= 1200)
    return "●" * n + "○" * (4 - n), ["", "Easier", "Medium", "Harder", "Hardest"][n]


def _header(s):
    p, plan = s["problem"], s["plan"] or {}
    skill = p.get("skill") or plan.get("skill") or "Topic to be decided"
    _, word = _difficulty(p.get("difficulty", 1000))
    src = (f"AP Physics C · Question {p.get('num') or p['id'].split('-')[-1]}" if p["source"].startswith("AP")
           else "Practice set" if p.get("steps") else
           "New problem written by the tutor" if p["id"].startswith("GEN-") else "Your problem")
    crumbs = [MODES.get(s.get("origin"), "Practice"), MECH_OR_EM.get(skill, "Mechanics"), skill]
    c1, c2 = st.columns([5, 1.3], vertical_alignment="center")
    c1.markdown(f'<div class="pt-crumbs">{" / ".join(UI.esc(c) for c in crumbs)}</div>', unsafe_allow_html=True)
    if c2.button("Leave problem", icon=":material/close:", key="leave", type="tertiary",
                 help="Go back to choosing a problem (this one won't count)"):
        session.put(st.session_state, st.session_state.get("study_active_mode", "practice"), None)
        st.rerun()
    check = plan.get("check")
    badge = (UI.chip("✓ Answer checked twice", "green", "A second, independent solution agreed")
             if check in ("agreed", "agreed after a recheck") else
             UI.chip("⚠ Solutions disagreed", "red", "Two independent solutions disagreed") if check == "disagreed" else
             UI.chip("✓ Steps reach the answer key", "green", "The steps' numbers match the key's answer")
             if check == "matches the key" else
             UI.chip("⚠ Steps may not match the key", "red", "The AI's steps did not reach the answer key even "
                     "after a retry: trust the key") if check == "steps may not match the key" else "")
    if plan:
        badge += (UI.chip("Steps written by hand", "gray", "A person wrote and checked these steps")
                  if plan.get("source") == "hand-written" else
                  UI.chip("AI-written steps", "gray", "An AI model wrote the steps from the workbook answer key")
                  if p.get("key") else
                  UI.chip("AI steps · no answer key", "gray", "An AI model wrote the steps and there is no key: "
                          "the expected answers are the model's own, cross-checked by a second solution"))
    steps = len(plan.get("steps") or []) or 1
    done = min(s["step"], steps)
    solved = s["finished"] or s["step"] >= steps
    frac = 1.0 if solved else done / steps
    st.markdown(f'<div class="pt-ptitle">{UI.esc(E.title_of(p, plan))}</div>'
                f'<div class="pt-meta">{UI.esc(src)} · {UI.esc(word)}'
                f'{" · " + UI.esc(s["reason"]) if s["reason"] else ""} {badge}</div>'
                f'<div class="pt-bar" role="progressbar" aria-valuenow="{int(frac * 100)}" aria-valuemin="0" '
                f'aria-valuemax="100" title="{"Solved" if solved else f"Step {done + 1} of {steps}"}">'
                f'<div style="width:{max(frac, .02) * 100:.0f}%"></div></div>', unsafe_allow_html=True)

def _render_fig(fig, height=300, key="d"):
    buf = io.BytesIO()
    fig.savefig(buf, format="svg", bbox_inches="tight")
    diagrams.plt.close(fig)
    data = buf.getvalue()
    UI.image_html(data, "image/svg+xml", max_height=height, alt="diagram")
    with st.popover("Expand", icon=":material/open_in_full:"):
        UI.image_html(data, "image/svg+xml", max_height=640, alt="diagram, enlarged")


def _diagram(s):
    spec = s.get("diagram")
    if spec:
        fig = diagrams.draw(spec)
        if fig is not None:
            _render_fig(fig)
            return True
    if s.get("diagram_tried") or s["problem"].get("image") or not _model():
        return False
    if st.button("Draw a diagram", key="draw_diag", icon=":material/draw:"):
        with st.spinner("Choosing a diagram…"):
            text = (s["plan"] or {}).get("problem_text") or s["problem"]["text"]
            s["diagram"] = E.diagram_spec(text, _model(), llm_vision.chat)
        s["diagram_tried"] = True
        st.rerun()
    return False


def _statement(s):
    p, plan = s["problem"], s["plan"] or {}
    givens = p.get("givens") or plan.get("givens")
    with st.container(border=True):
        st.markdown('<div class="pt-label">Problem</div>', unsafe_allow_html=True)
        if p.get("image"):
            if p.get("num"):
                st.caption(f":material/arrow_downward: Solve **question {p['num']}** in this picture "
                           "(it may also show part of a neighboring question).")
            UI.image_html(open(p["image"], "rb").read(), "image/png", max_height=340, alt="problem as printed")
            c1, c2 = st.columns([1, 3])
            with c1.popover("Expand", icon=":material/open_in_full:"):
                UI.image_html(open(p["image"], "rb").read(), "image/png", max_height=900, alt="problem, enlarged")
            if plan.get("problem_text"):
                with c2.expander("Problem as text"):
                    st.markdown(T(plan["problem_text"]))
            UI.quantity_cards(givens)
            return
        has_diagram = bool(s.get("diagram")) or bool(_model() and not s.get("diagram_tried"))
        cols = (st.container(key="statement").columns([11, 9], gap="medium") if has_diagram
                else [st.container()])
        with cols[0]:
            if p.get("image_bytes"):
                UI.image_html(p["image_bytes"], p.get("mime", "image/png"), max_height=220, alt="your photo")
            st.markdown(T(plan.get("problem_text") or p["text"]))
            if p.get("figure_description"):
                st.caption("Figure, as read from your photo: " + T(p["figure_description"]))
            if p.get("options"):
                UI.option_tiles(p["options"], T)
            UI.quantity_cards(givens)
        if has_diagram:
            with cols[1]:
                _diagram(s)


def _simulation(s):
    kind, ctl = sims.controls(s["problem"].get("sim"))
    if not kind:
        return
    with st.expander(":material/science: Explore with a simulation"):
        if not s["sim_used"]:
            st.caption("The simulation calculates the physics for you, so it can give away answers. "
                       "Try the steps first; opening it counts as asking for help.")
            if st.button("Open the simulation", icon=":material/play_circle:", key="sim_open"):
                s["sim_used"] = True
                st.rerun()
            return
        cols = st.columns(min(3, len(ctl)))
        vals = {}
        for n, (key, label, lo, hi, v, step) in enumerate(ctl):
            vals[key] = cols[n % len(cols)].slider(label, float(lo), float(hi), float(v), float(step),
                                                   key=f"sim_{s['problem']['id']}_{key}")
        fig, readouts = sims.run(kind, vals)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        UI.chips(*[(f"{a}: {b}", "blue") for a, b in readouts])


# ------------------------------------------------------------------ steps

def _mc_toggle(s, step, key, idx):
    """For number and formula steps: optionally answer from four choices instead of typing. Returns the step
    to use. Word answers have no safe automatic wrong options, so they stay typed."""
    if step["answer_type"] not in ("number", "short") or E.as_choices(step) is None:
        return step
    on = st.toggle("Choices", key=f"mc_{key}", value=bool(s["mc"].get(idx)),
                   help="Pick from four options instead of typing. Counts like using one hint.")
    if on:
        s["mc"][idx] = True
        return E.as_choices(step) or step
    s["mc"].pop(idx, None)
    return step


def _answer_row(step, key):
    """The answer input (with a unit picker for numbers). Returns (answer, unit)."""
    t = step["answer_type"]
    if t == "choice":
        key = key + "_c"   # a different widget than the typed answer, so it needs its own key
    if t == "choice":
        return st.radio("Your answer", step["choices"], index=None, key=key, format_func=T,
                        label_visibility="collapsed"), None
    if t == "number":
        opts = units.choices(step.get("unit"))
        if opts:
            c1, c2 = st.columns([3, 1.2])
            ans = c1.text_input("Your answer", key=key, placeholder="e.g. 4.9 or 2.0e6",
                                help="Numbers like 0.042, 4.2e-2 or 4.2 × 10^-2 all work.")
            unit = c2.selectbox("Unit", [u for u, _ in opts], key=f"{key}_unit")
            return ans, unit
        return st.text_input("Your answer", key=key, placeholder="e.g. 0.25"), None
    return st.text_input("Your answer (a formula or short phrase)", key=key,
                         placeholder="e.g. m*v^2/r", help="Use * for times and ^ for powers; "
                         "equivalent forms like mv²/r are accepted."), None


def _verified_note(by, plan=None):
    """Says how an answer was checked: by math (verified) or by an AI grader (not verified)."""
    if not by:
        return
    if by == "AI grader":
        st.caption(":material/smart_toy: Graded by the AI model (not verified by math).")
    else:
        st.caption(f":material/verified: Checked by {by}.")


def _done_steps(s, steps):
    n = min(s["step"], len(steps))
    if s.get("shortcut"):
        n = len(s["answers"])
    if not n:
        return
    with st.expander(f":material/check_circle: Your work so far ({n} step{'s' if n > 1 else ''} done)",
                     expanded=False):
        for i in range(n):
            by = s.get("verified", {}).get(i)
            st.markdown(f":green[:material/check:] **{i + 1}. {T(steps[i]['title'])}** — "
                        f"{T(str(s['answers'].get(i, '')))}"
                        + (f" <span class='pt-muted'>· {'AI-graded' if by == 'AI grader' else 'checked by ' + by}"
                           "</span>" if by else ""), unsafe_allow_html=True)
            if steps[i].get("explanation"):
                st.caption(T(steps[i]["explanation"]))


def _current_step(s):
    plan = s["plan"]
    steps = plan["steps"]
    _done_steps(s, steps)
    if s["step"] >= len(steps):
        _finish(s)
        return
    i = s["step"]
    step = steps[i]
    key = f"ans_{s['problem']['id']}_{i}"
    with st.container(border=True):
        fb = s.get("fb")
        if fb and fb.get("ok") and fb.get("i") == i - 1 and not fb.get("toasted"):
            st.toast(f"Step {i} correct. On to step {i + 1}.", icon=":material/check_circle:")
            fb["toasted"] = True
        st.markdown(f'<div class="pt-eyebrow">Step {i + 1} of {len(steps)} — {UI.esc(step["title"])}</div>',
                    unsafe_allow_html=True)
        c_prompt, c_mc = st.columns([4, 1.3], vertical_alignment="center")
        c_prompt.markdown(f"**{T(step['prompt'])}**")
        with c_mc:
            step = _mc_toggle(s, step, key, i)
        ans, unit = _answer_row(step, key)
        hints, wrong = s["hints"].get(i, 0), s["wrong"].get(i, 0)
        c1, c2, c3 = st.columns([1, 1, .9])
        if c1.button("Check answer", type="primary", width="stretch", key=f"chk_{key}", icon=":material/check:"):
            res = E.check(step, ans if isinstance(ans, str) else (ans or ""), _model(),
                          llm_vision.chat if _model() else None, unit=unit)
            ok, msg = res.ok, res.message
            s["fb"] = {"i": i, "ok": ok, "msg": msg, "kind": res.kind, "by": res.verified_by}
            if res.kind and res.kind != "format":
                s["mistakes"].append({"step": i, "kind": res.kind, "answer": str(ans)[:60]})
            if ok:
                s["verified"][i] = res.verified_by
                s["answers"][i] = f"{ans} {unit}" if unit and unit != step.get("unit") else ans
                s["step"] += 1
                st.rerun()
            if res.kind != "format":   # an empty or unreadable answer is not a wrong attempt
                s["wrong"][i] = wrong + 1
                wrong += 1
        if c2.button(f"Show a hint ({hints}/3)", width="stretch", key=f"hint_{key}", disabled=hints >= 3,
                     icon=":material/lightbulb:", help="Hints get more specific each time."):
            s["hints"][i] = hints + 1
            st.rerun()
        can_show = hints >= 3 or wrong >= 3
        if c3.button("Show this step", width="stretch", key=f"show_{key}", disabled=not can_show, type="tertiary",
                     icon=":material/visibility:",
                     help="Available after 3 hints or 3 tries. You still enter the answer to move on."):
            s["revealed"][i] = True
            st.rerun()
        fb = s.get("fb")
        if fb and fb.get("i") == i and not fb.get("ok"):
            kind = checker.KINDS.get(fb.get("kind"))
            st.error((f"**{kind} mistake.** " if kind else "") + T(fb["msg"]), icon=":material/error:")
            _verified_note(fb.get("by"))
        for n, h in enumerate(step["hints"][: s["hints"].get(i, 0)]):
            st.info(f"**Hint {n + 1}.** {T(h)}", icon=":material/lightbulb:")
        if s["revealed"].get(i):
            u = f" {step['unit']}" if step.get("unit") else ""
            how = "Select it above to continue." if step["answer_type"] == "choice" else "Enter it above to continue."
            st.success(f"**How this step works:** {T(step['explanation'])}  \n**Answer:** "
                       f"{T(str(step['answer']))}{u}  \n_{how}_", icon=":material/school:")


def _shortcut(s):
    """Answer the original question at any point; a right answer finishes the problem."""
    steps = s["plan"]["steps"]
    q = E.final_question(s["problem"], s["plan"])
    if q is None or s["step"] >= len(steps) - 1:   # nothing to check, or the next step already is the final one
        return
    key = f"final_{s['problem']['id']}"
    mc = s["problem"].get("options") and q["answer_type"] == "choice"
    label = ("Know the answer? Pick it from the original options" if mc
             else "Know the final answer? Skip ahead and enter it")
    with st.expander(f":material/bolt: {label}", expanded=bool(s.get("final_fb"))):
        c_prompt, c_mc = st.columns([4, 1.5], vertical_alignment="center")
        c_prompt.markdown(T(q["prompt"]))
        with c_mc:
            q = _mc_toggle(s, q, key, "final")
        ans, unit = _answer_row(q, key)
        if st.button("Check final answer", type="primary", key=f"chk_{key}", icon=":material/done_all:"):
            res = E.check(q, ans if isinstance(ans, str) else (ans or ""), _model(),
                          llm_vision.chat if _model() else None, unit=unit)
            ok, msg = res.ok, res.message
            if res.kind and res.kind != "format":
                s["mistakes"].append({"step": "final", "kind": res.kind, "answer": str(ans)[:60]})
            if ok:
                s["shortcut"] = True
                s["step"] = len(steps)
                s["final_fb"] = None
                st.rerun()
            if res.kind != "format":
                s["final_wrong"] += 1
            s["final_fb"] = ((f"**{checker.KINDS[res.kind]} mistake.** {msg} " if res.kind in checker.KINDS
                              and res.kind != "format" else "Not quite. ")
                             + "The steps below lead to the answer.")
        if s.get("final_fb"):
            st.error(s["final_fb"], icon=":material/error:")


def _equations(s):
    eqs = E.equations_for(s["problem"], s["plan"]) if s["plan"] else []
    if not eqs:
        if _model() and s["plan"]:
            st.caption("No equations listed for this problem yet.")
            if st.button("Find the relevant equations", icon=":material/function:", key="eq_find"):
                with st.spinner("Finding the relevant equations…"):
                    E.equations_for(s["problem"], s["plan"], _model(), llm_vision.chat)
                st.rerun()
        else:
            st.caption("No equations listed for this problem.")
        return
    for e in eqs:
        with st.container(key=f"eq_{abs(hash(e['latex'])) % 10**8}"):
            st.latex(e["latex"])
            if e["meaning"]:
                st.caption(e["meaning"])
    st.caption("General equations only: you still choose how to use them. Looking costs nothing.")

def _finish(s):
    if not s["finished"]:
        s["finished"] = True
        hints = sum(s["hints"].values()) + len(s["mc"])
        wrong = sum(s["wrong"].values()) + s["final_wrong"]
        revealed = any(s["revealed"].values())
        p = s["problem"]
        skill = p.get("skill") or (s["plan"] or {}).get("skill")
        score = E.step_score(hints + (1 if s["sim_used"] else 0), revealed, wrong)
        if skill in B.SKILLS:
            st.session_state.study_ratings.update(skill, p.get("difficulty", 1000), score)
        st.session_state.study_done.append(p["id"])
        E.log_event({"problem": p["id"], "skill": skill, "mode": "Guided", "model": _tutor(), "worker": _model(),
                     "steps": len(s["plan"]["steps"]), "hints": hints, "wrong": wrong,
                     "revealed": revealed, "sim": s["sim_used"], "score": round(score, 2),
                     "shortcut": s["shortcut"], "multiple_choice": len(s["mc"]),
                     "mistakes": _mistake_counts(s)})
    _summary(s)


def _mistake_counts(s):
    out = {}
    for m in s.get("mistakes", []):
        out[m["kind"]] = out.get(m["kind"], 0) + 1
    return out


def _summary(s):
    """Post-problem learning summary: how it went, what kinds of mistakes, the key ideas, what next."""
    p, plan = s["problem"], s["plan"]
    hints = sum(s["hints"].values()) + len(s["mc"])
    wrong = sum(s["wrong"].values()) + s["final_wrong"]
    revealed = any(s["revealed"].values())
    kinds = _mistake_counts(s)
    with st.container(border=True):
        st.markdown('<div class="pt-eyebrow">Problem solved · your summary</div>', unsafe_allow_html=True)
        clean = not hints and not wrong and not revealed
        st.markdown("#### " + (":green[:material/emoji_events:] Solved with no help!" if clean
                               else ":green[:material/check_circle:] Problem solved"))
        UI.chips((f"{hints} hint{'s' if hints != 1 else ''}", "gray"),
                 (f"{wrong} wrong tr{'ies' if wrong != 1 else 'y'}", "gray"),
                 ("a step was shown", "red") if revealed else ("no steps shown", "green"),
                 ("answered the original question directly", "green") if s["shortcut"] else None)
        last = plan["steps"][-1]
        final = plan.get("final_answer") or (
            f"{last['answer']} {last.get('unit') or ''}".strip() if last["answer_type"] == "number" else "")
        if final:
            st.markdown(f"**Final answer:** {T(final)}")
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            st.markdown("**What tripped you up**")
            if kinds:
                for k, n in sorted(kinds.items(), key=lambda kv: -kv[1]):
                    st.markdown(f"- **{checker.KINDS[k]}** ×{n}: {checker.KIND_TIPS[k]}")
            else:
                st.caption("No mistakes recorded on this problem.")
        with c2:
            st.markdown("**Key ideas**")
            eqs = E.equations_for(p, plan)
            for e in eqs[:3]:
                st.markdown(f"- ${e['latex']}$" + (f" — {e['meaning']}" if e["meaning"] else ""))
            if not eqs:
                for stp in plan["steps"][:3]:
                    st.markdown(f"- {T(stp['title'])}")
        with st.expander(":material/description: Full worked solution"):
            for n, stp in enumerate(plan["steps"], 1):
                ans = f"{stp['answer']} {stp.get('unit') or ''}".strip()
                st.markdown(f"**{n}. {T(stp['title'])}** — {T(stp['prompt'])}  \n"
                            f"{T(stp.get('explanation') or '')}  \n→ **{T(ans)}**")
            if plan.get("solution"):
                st.markdown("**The tutor's full solution**")
                st.markdown(T(plan["solution"]))
        b1, b2, b3 = st.columns([1.2, 1.2, 2])
        if b1.button("Next problem", type="primary", icon=":material/arrow_forward:", width="stretch"):
            nxt, reason = _next(_bank())
            if nxt is None:
                session.put(st.session_state, st.session_state.get("study_active_mode", "practice"), None)
            else:
                _start(nxt, reason)
            st.rerun()
        marked = p["id"] in E.bookmarks()
        if b2.button("Bookmarked" if marked else "Bookmark", icon=":material/bookmark:" if marked
                     else ":material/bookmark_add:", width="stretch", key="bm",
                     help="Bookmarked problems appear under Review on My progress"):
            E.toggle_bookmark(p["id"])
            st.rerun()
        if wrong or revealed:
            b3.caption(":material/replay: This problem will be in your Review list on My progress.")


# ------------------------------------------------------------------ tutor panel

def _chat_history(s):
    out, last_user = [], None
    for m in s["chat"]:
        if m["role"] == "user":
            last_user = m["text"]
        elif last_user is not None:
            out.append((last_user, m["text"]))
            last_user = None
    return out[-3:]


def _ask(s, question, shown=None):
    """Send a message to the tutor (the model), keeping the conversation for this problem."""
    s["chat"].append({"role": "user", "text": shown or question})
    if not _tutor():
        s["chat"].append({"role": "tutor", "text": "I need an API key to answer questions. Hints still work."})
        return
    model = _tutor()
    with st.spinner(f"{TP.persona(model)['name']} is thinking…"):
        try:
            text, err = E.study_chat(model, (s["plan"] or {}).get("problem_text") or s["problem"]["text"],
                                     s["plan"], s["step"] if not s["finished"] else None, question,
                                     history=_chat_history(s), persona=_style())
        except Exception as e:  # noqa: BLE001 - a failing model must not break the page
            text, err = None, f"{type(e).__name__}: {e}"
    s["chat"].append({"role": "tutor", "model": model, "text": text or (
        f"Sorry, I couldn't answer just now ({err}). Hints and answer checking still work; try again or "
        "pick another tutor in Study settings.")})


def _action(s, kind):
    steps = (s["plan"] or {}).get("steps") or []
    i = s["step"]
    step = steps[i] if i < len(steps) else None
    if kind == "hint":
        if step is None:
            s["chat"].append({"role": "tutor", "text": "You've finished this problem: no hints needed!"})
        elif s["hints"].get(i, 0) >= 3:
            s["chat"].append({"role": "tutor", "text": "That was the last hint for this step. "
                              "You can now use **Show this step**."})
        else:
            s["hints"][i] = s["hints"].get(i, 0) + 1
            s["chat"].append({"role": "tutor", "text": f"**Hint {s['hints'][i]}.** {step['hints'][s['hints'][i] - 1]}"})
        return
    if kind == "reason":
        s["reason_open"] = not s["reason_open"]
        return
    if not _tutor():   # offline versions of the other actions
        if kind == "start" and step:
            g = s["problem"].get("givens") or []
            known = ", ".join(f"{a} = {b} {c}".strip() for a, b, c, _ in g if b)
            s["chat"].append({"role": "tutor", "text": "Start by writing down what you know"
                              + (f" ({known})" if known else "") + f" and what this step asks: *{step['prompt']}*"})
        elif kind == "equation":
            eqs = E.equations_for(s["problem"], s["plan"])
            s["chat"].append({"role": "tutor", "text": (
                "These are the equations this problem uses:\n\n" + "\n".join(
                    f"- ${e['latex']}$: {e['meaning']}" for e in eqs) + "\n\nWhich one connects what you know "
                "to what this step asks?") if eqs else "I need an API key for that one. Try **Give a hint**."})
        elif kind == "similar":
            skill = s["problem"].get("skill") or (s["plan"] or {}).get("skill")
            other = next((p for p in B.BUILTIN if p["skill"] == skill and p["id"] != s["problem"]["id"]), None) \
                or next((p for p in B.BUILTIN if p["id"] != s["problem"]["id"]), None)
            if other:
                worked = "\n".join(f"{n}. {st_['explanation']}" for n, st_ in enumerate(other["steps"], 1))
                s["chat"].append({"role": "tutor", "text": f"Here's a similar worked example.\n\n**{other['text']}**"
                                  f"\n\n{worked}\n\nNow try the same idea on your problem."})
        elif kind == "diagram":
            d = diagrams.describe(s.get("diagram")) or "This problem has no diagram yet."
            s["chat"].append({"role": "tutor", "text": d})
        else:
            s["chat"].append({"role": "tutor", "text": "I need an API key for that one. Try **Give me a hint**."})
        return
    prompts = {
        "start": ("Help me get started", "Help me get started on this step: what should I figure out first? "
                  "Don't give me the answer."),
        "diagram": ("Explain the diagram", "Explain what the diagram shows and which parts matter for this step. "
                    + ("Diagram: " + diagrams.describe(s.get("diagram")) if s.get("diagram") else "")),
        "similar": ("Show a similar example", "Show me a short worked example of a SIMILAR problem (a different "
                    "situation and different numbers) that uses the same idea as this step. Do not solve or give "
                    "the answer to my problem."),
        "equation": ("Explain this concept", "Which equation or principle applies to this step, and why? Explain "
                     "what each symbol means, but don't plug in numbers or give me the result. "
                     + ("Equations listed for this problem: " + "; ".join(
                         e["latex"] for e in E.equations_for(s["problem"], s["plan"]))
                        if E.equations_for(s["problem"], s["plan"]) else "")),
    }
    shown, q = prompts[kind]
    _ask(s, q, shown)


def _opening(s):
    steps = (s["plan"] or {}).get("steps") or []
    if s["finished"] or s["step"] >= len(steps):
        return "Nicely done! Ask me anything about this problem, or try a similar one."
    step = steps[s["step"]]
    return (f"Let's work on **step {s['step'] + 1}: {step['title']}**. Give it a try, or use one of the tools "
            "below if you get stuck. I won't give the answer away.")


def _reference(s):
    skill = s["problem"].get("skill") or (s["plan"] or {}).get("skill")
    with st.container(key="refbox"):
        st.markdown(f"**Reference material**  \n<span class='pt-muted'>{UI.esc(skill or 'This problem')}</span>",
                    unsafe_allow_html=True)
        with st.popover("View relevant source", icon=":material/menu_book:", width="stretch"):
            try:
                import rag
                text = (s["plan"] or {}).get("problem_text") or s["problem"]["text"]
                for chunk, _ in rag.retrieve(text, 2):
                    st.markdown(f"**OpenStax: {chunk.label}**")
                    st.caption(chunk.text[:600] + "…")
            except Exception:  # noqa: BLE001 - the textbook index is optional
                st.caption("Textbook search isn't available.")
            st.markdown("**Videos**")
            _videos([skill] if skill else [], None)


def _tutor_tab(s):
    box = st.container(height=280 if len(s["chat"]) > 1 else "content", border=False, key="tutorchat")
    with box:
        with st.chat_message("assistant", avatar=_tutor_avatar()):
            st.markdown(T(_opening(s)))
        for m in s["chat"]:
            with st.chat_message("user" if m["role"] == "user" else "assistant",
                                 avatar=None if m["role"] == "user" else TP.avatar(m.get("model") or _tutor_key())):
                if m["role"] != "user" and m.get("model") and m["model"] != _tutor_key():
                    st.caption(f"{TP.persona(m['model'])['name']} · {llm_clients.ALL_MODELS[m['model']]['label']}")
                st.markdown(T(m["text"]))
    st.markdown('<div class="pt-label small">Learning tools</div>', unsafe_allow_html=True)
    with st.container(key="tools"):
        for kind, label, icon, tip in ACTIONS:
            if kind == "diagram" and not s.get("diagram"):
                continue
            if st.button(label, icon=icon, key=f"act_{kind}", width="stretch", help=tip):
                _action(s, kind)
                st.rerun()
    if s["reason_open"]:
        with st.container(border=True):
            with st.form("reason_form", clear_on_submit=True, border=False):
                txt = st.text_area("Your reasoning so far", height=90,
                                   placeholder="I set qvB equal to mv²/r because…")
                photo = st.file_uploader("or a photo of your written work", type=["png", "jpg", "jpeg", "webp"])
                sent = st.form_submit_button("Check it", type="primary", icon=":material/fact_check:")
            if sent and (txt.strip() or photo is not None):
                if photo is not None and _model():
                    with st.spinner("Reading your work…"):
                        w = E.check_work_photo((s["plan"] or {}).get("problem_text") or s["problem"]["text"],
                                               s["plan"], s["step"], photo.getvalue(), photo.type or "image/png",
                                               _model(), llm_vision.chat)
                    s["chat"].append({"role": "user", "text": "(photo of my work)"})
                    s["chat"].append({"role": "tutor", "text": (
                        "Your work looks right so far. Keep going!" if w.get("all_correct") else
                        f"**First thing to fix:** {w.get('first_error', '')}  \n{w.get('hint', '')}")})
                else:
                    _ask(s, "Check my reasoning (don't give me the answer, point out the first problem if any): "
                         + txt.strip(), f"Check my reasoning: {txt.strip()}")
                s["reason_open"] = False
                st.rerun()
    _reference(s)
    with st.form(f"chat_{s['problem']['id']}", clear_on_submit=True, border=False):
        c1, c2 = st.columns([5, 1.1], vertical_alignment="bottom")
        q = c1.text_input("Message your tutor", placeholder="Ask your tutor…", label_visibility="collapsed")
        sent = c2.form_submit_button(":material/arrow_upward:", type="primary", width="stretch", help="Send")
    if sent and q.strip():
        _ask(s, q.strip())
        st.rerun()

def _calculator():
    ss = st.session_state
    hist = ss.setdefault("calc_history", [])
    with st.form("calc_form", clear_on_submit=False, border=False):
        expr = st.text_input("Expression", key="calc_expr", placeholder="(1.67e-27 * 2.0e6) / (1.60e-19 * 0.50)")
        c1, c2 = st.columns([1, 1], vertical_alignment="center")
        deg = c1.toggle("Degrees", value=True, key="calc_deg")
        go_ = c2.form_submit_button("=", type="primary", width="stretch")
    if go_ and expr.strip():
        try:
            hist.insert(0, (expr.strip(), calc.fmt(calc.evaluate(expr, degrees=deg))))
        except Exception as e:  # noqa: BLE001 - friendly message for any bad input
            st.warning(f"Couldn't work that out: {e}", icon=":material/error:")
        del hist[8:]
    for n, (e, v) in enumerate(hist[:5]):
        if n == 0:
            st.markdown(f"<div style='font-size:1.45rem;font-weight:700;color:#1F2A44'>= {v}</div>",
                        unsafe_allow_html=True)
            st.caption(e)
        else:
            st.caption(f"{e} = **{v}**")
    c1, c2 = st.columns(2)
    with c1.popover("Constants", icon=":material/menu_book:", width="stretch"):
        st.markdown("\n".join(f"- `{k}` = {calc.fmt(v)} ({d})" for k, (v, d) in calc.CONSTANTS.items()))
        st.caption("Functions: sqrt, sin, cos, tan, asin, acos, atan, ln, log, exp, abs. Powers: ^. "
                   "2.0 × 10^6 and 2.0e6 both work. e is the elementary charge (exp(1) for Euler's number).")
    with c2.popover("Graph", icon=":material/show_chart:", width="stretch"):
        f = st.text_input("y =", key="calc_graph", placeholder="0.5*9.8*x^2")
        a, b = st.columns(2)
        lo = a.number_input("x from", value=0.0, key="calc_lo")
        hi = b.number_input("x to", value=5.0, key="calc_hi")
        if f.strip() and hi > lo:
            xs = [lo + (hi - lo) * i / 200 for i in range(201)]
            try:
                ys = [calc.evaluate(f, degrees=deg, x=x) for x in xs]
                fig, ax = diagrams.plt.subplots(figsize=(4, 2.6), dpi=110)
                ax.plot(xs, ys, color=diagrams.ACCENT, lw=2)
                ax.grid(alpha=.3); ax.set_xlabel("x"); ax.set_ylabel("y")
                ax.spines[["top", "right"]].set_visible(False)
                st.pyplot(fig)
                diagrams.plt.close(fig)
            except Exception as e:  # noqa: BLE001
                st.warning(f"Couldn't graph that: {e}")


def _tutor_panel(s):
    with st.container(border=True):
        UI.tutor_card(_tutor_key(), "Guided learning mode" + (" · " + _tutor_note() if _tutor_note() else ""),
                      show_tagline=False)
        t1, t2, t3 = st.tabs(["Tutor", "Equations", "Calculator"])
        with t1:
            _tutor_tab(s)
        with t2:
            _equations(s)
        with t3:
            _calculator()


# ------------------------------------------------------------------ page

def page(mode="practice"):
    ss = _state()
    ss["study_mode"] = mode
    session.activate(ss, mode)
    _sidebar(ss)
    s = ss.study
    if s is None:
        _landing(ss, mode)
        return
    _ensure_plan(s)
    work, tutor = st.container(key="study_layout").columns([7, 3.6], gap="medium")
    with work:
        _header(s)
        _statement(s)
        if s["plan_error"]:
            st.error("Couldn't set up steps for this problem: " + s["plan_error"], icon=":material/error:")
            if st.button("Try again", icon=":material/refresh:"):
                s["plan_error"] = ""
                st.rerun()
        elif s["plan"]:
            if s["plan"].get("check") == "disagreed":
                st.warning("This is your own problem, so there is no answer key, and two independent solutions "
                           "disagreed. Treat the steps with caution.", icon=":material/warning:")
            if s["plan"].get("key_doubt"):
                st.caption(":material/info: Note on the answer key: " + T(s["plan"]["key_doubt"]))
            _current_step(s)
            if not s["finished"]:
                _shortcut(s)
        _simulation(s)
    with tutor:
        _tutor_panel(s)


def page_practice():
    page("practice")


def page_solve():
    page("solve")
