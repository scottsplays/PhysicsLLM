"""Streamlit page: Exam practice. Like a real multiple-choice exam: one question at a time, a question
map, flags, an optional timer, and no tutoring until it is submitted. Afterwards: score, performance by
topic, explanations where a checked solution exists, and any missed question can be worked through step
by step on Practice problems."""
import json
import random
import time

import streamlit as st

import app_style as UI
import nav
import study_builtin as B
import study_engine as E
import study_page as SP

T = E.tex


def _questions_pool(skills, difficulty, source):
    """Workbook multiple-choice questions with a key, plus (if chosen) the practice problems turned into
    multiple choice from their final step."""
    out = []
    if source in ("Any", "AP Physics C workbook"):
        import os
        out += [p for p in SP._bank() if p["source"].startswith("AP") and p.get("key")
                and len(p.get("options") or {}) >= 4
                # text the PDF garbled is only usable with the printed problem next to it
                and (not p.get("garbled") or p.get("image") and os.path.exists(p["image"]))
                # a question that refers to a figure needs its picture
                and (p.get("image") and os.path.exists(p["image"])
                     or not (p.get("needs_figure") == "yes" or "shown" in p["text"] or "figure" in p["text"].lower()))]
    if source in ("Any", "Practice set"):
        for p in B.BUILTIN:
            last = E.as_choices(p["steps"][-1])
            if last:
                letters = "ABCD"
                opts = dict(zip(letters, last["choices"]))
                key = next(k for k, v in opts.items() if v == last["answer"])
                out.append({**p, "options": opts, "key": key, "exam_from_practice": True})
    if skills:
        out = [p for p in out if p["skill"] in skills]
    if difficulty != "Any":
        out = [p for p in out if SP._difficulty(p.get("difficulty", 1000))[1] == difficulty]
    return out


def _setup(ss):
    with st.container(border=True):
        c1, c2 = st.columns([3, 1.2])
        skills = c1.multiselect("Topics", B.SKILLS, placeholder="All topics", key="exam_skills")
        difficulty = c2.selectbox("Difficulty", SP.DIFFICULTIES, key="exam_difficulty")
        c1, c2, c3 = st.columns([1.6, 1, 1.4])
        has_wb = any(p["source"].startswith("AP") for p in SP._bank())
        source = c1.selectbox("Questions from", ["Any", "AP Physics C workbook", "Practice set"] if has_wb
                              else ["Practice set"], key="exam_source")
        n = c2.selectbox("Questions", [5, 10, 15, 20], key="exam_n")
        minutes = c3.selectbox("Timer", [0, 10, 20, 30, 45], key="exam_minutes",
                               format_func=lambda m: "No timer" if not m else f"{m} minutes")
        pool = _questions_pool(skills, difficulty, source)
        st.caption(f"{len(pool)} questions match. During the exam there are no hints or tutor; you can flag "
                   "questions and come back to them before submitting.")
        if st.button("Start the exam", type="primary", icon=":material/play_arrow:", disabled=not pool):
            qs = random.sample(pool, min(n, len(pool)))
            ss.exam = {"qs": qs, "i": 0, "answers": {}, "flags": set(), "done": False, "start": time.time(),
                       "limit": minutes * 60}
            st.rerun()


def _time_left(ex):
    if not ex["limit"]:
        return None
    return max(0, ex["limit"] - (time.time() - ex["start"]))


@st.fragment(run_every="1s")
def _timer():
    ex = st.session_state.get("exam")
    if not ex or ex["done"]:
        return
    left = _time_left(ex)
    if left is None:
        st.caption(f":material/schedule: {int((time.time() - ex['start']) // 60)} min elapsed")
        return
    m, s = divmod(int(left), 60)
    color = "red" if left < 60 else "orange" if left < 300 else "gray"
    st.markdown(f":{color}[:material/timer: **{m}:{s:02d}** left]" if left else
                ":red[:material/timer_off: **Time's up** — submit to see your results]")


def _map(ex):
    st.markdown('<div class="pt-label small">Questions</div>', unsafe_allow_html=True)
    cols = st.container(key="exammap").columns(5)
    for i, p in enumerate(ex["qs"]):
        done = p["id"] in ex["answers"]
        label = f"{i + 1}" + (" ⚑" if p["id"] in ex["flags"] else "")
        kind = "primary" if i == ex["i"] else "secondary"
        if cols[i % 5].button(label, key=f"exmap_{i}", type=kind, width="stretch",
                              help=("answered" if done else "not answered") + (", flagged" if p["id"] in ex["flags"] else "")):
            ex["i"] = i
            st.rerun()
    answered = len(ex["answers"])
    st.caption(f"{answered}/{len(ex['qs'])} answered · {len(ex['flags'])} flagged")


def _question(ex):
    i = ex["i"]
    p = ex["qs"][i]
    left, right = st.columns([7, 2.6], gap="medium")
    with left, st.container(border=True):
        st.markdown(f'<div class="pt-eyebrow">Question {i + 1} of {len(ex["qs"])} · {UI.esc(p["skill"])}</div>',
                    unsafe_allow_html=True)
        printed = p.get("image") and (p.get("garbled") or p.get("needs_figure") == "yes")
        if printed:   # the printed problem is the reliable version: show it, not the extracted text
            UI.image_html(open(p["image"], "rb").read(), max_height=460, alt="problem as printed")
            with st.expander("Problem as text"):
                st.markdown(T(p["text"]))
        else:
            st.markdown(T(p["text"]))
            if p.get("image"):
                with st.expander("Problem as printed"):
                    UI.image_html(open(p["image"], "rb").read(), max_height=420, alt="problem as printed")
        letters = list(p["options"])
        cur = ex["answers"].get(p["id"])
        pick = st.radio("Your answer", letters, index=letters.index(cur) if cur in letters else None,
                        key=f"exam_{p['id']}", horizontal=bool(p.get("garbled")),
                        format_func=(lambda k: f"({k})") if p.get("garbled") else
                        (lambda k: f"({k})  {T(p['options'][k])}"),
                        label_visibility="collapsed")
        if pick is not None:
            ex["answers"][p["id"]] = pick
        c1, c2, c3 = st.columns([1, 1, 1.2])
        if c1.button("Previous", icon=":material/arrow_back:", disabled=i == 0, width="stretch"):
            ex["i"] -= 1
            st.rerun()
        flagged = p["id"] in ex["flags"]
        if c2.button("Unflag" if flagged else "Flag", icon=":material/flag:", width="stretch"):
            ex["flags"].symmetric_difference_update({p["id"]})
            st.rerun()
        if c3.button("Next", icon=":material/arrow_forward:", type="primary", disabled=i == len(ex["qs"]) - 1,
                     width="stretch"):
            ex["i"] += 1
            st.rerun()
    with right, st.container(border=True):
        _timer()
        _map(ex)
        unanswered = len(ex["qs"]) - len(ex["answers"])
        if st.button("Submit exam", type="primary", icon=":material/done_all:", width="stretch"):
            if unanswered and not st.session_state.get("exam_confirm"):
                st.session_state.exam_confirm = True
                st.rerun()
            _submit(ex)
        if st.session_state.get("exam_confirm") and unanswered:
            st.warning(f"{unanswered} unanswered. Press Submit again to finish anyway.", icon=":material/warning:")
        st.caption("No hints or tutor during the exam.")


def _submit(ex):
    ex["done"] = True
    ex["end"] = time.time()
    st.session_state.exam_confirm = False
    ratings = SP._state().study_ratings
    for p in ex["qs"]:
        ratings.update(p["skill"], p.get("difficulty", 1000), 1.0 if ex["answers"].get(p["id"]) == p["key"] else 0.0)
    E.log_event({"exam": [p["id"] for p in ex["qs"]], "correct": sum(ex["answers"].get(p["id"]) == p["key"]
                                                                   for p in ex["qs"])})
    st.rerun()


def _explanation(p):
    """A checked explanation if one exists: the hand-written steps, or a cached plan made with the key."""
    if p.get("exam_from_practice"):
        return "  \n".join(T(s["explanation"]) for s in p["steps"] if s.get("explanation"))
    path = E.CACHE / f"{p['id']}.json"
    if path.exists():
        try:
            plan = json.loads(path.read_text(encoding="utf-8"))
            return T(plan.get("solution") or "")
        except ValueError:
            return ""
    return ""


def _results(ss):
    ex = ss.exam
    right = [p for p in ex["qs"] if ex["answers"].get(p["id"]) == p["key"]]
    mins = (ex.get("end", time.time()) - ex["start"]) / 60
    with st.container(border=True):
        c1, c2 = st.columns([2, 3])
        with c1:
            st.markdown(f'<div class="pt-ptitle">{len(right)} / {len(ex["qs"])} correct</div>'
                        f'<div class="pt-meta">{len(right) / len(ex["qs"]):.0%} · {mins:.0f} min</div>',
                        unsafe_allow_html=True)
            if st.button("New exam", icon=":material/refresh:"):
                ss.exam = None
                st.rerun()
        with c2:
            by = {}
            for p in ex["qs"]:
                b = by.setdefault(p["skill"], [0, 0])
                b[0] += ex["answers"].get(p["id"]) == p["key"]
                b[1] += 1
            st.markdown("| Topic | Score |\n|---|---|\n" + "".join(
                f"| {k} | {a}/{n} |\n" for k, (a, n) in sorted(by.items(), key=lambda kv: kv[1][0] / kv[1][1])))
    for i, p in enumerate(ex["qs"]):
        mine = ex["answers"].get(p["id"])
        ok = mine == p["key"]
        with st.expander(f"{'✓' if ok else '✗'} {i + 1}. {E.title_of(p)} · {p['skill']}", expanded=not ok):
            if p.get("image") and (p.get("garbled") or p.get("needs_figure") == "yes"):
                UI.image_html(open(p["image"], "rb").read(), max_height=420, alt="problem as printed")
            else:
                st.markdown(T(p["text"]))
            st.markdown("\n".join(
                f"- **({k})**" + ("" if p.get("garbled") else f" {T(v)}") + (" ← correct" if k == p["key"] else "")
                + (" ← your answer" if k == mine and not ok else "") for k, v in p["options"].items()))
            if not mine:
                st.caption("Not answered.")
            exp = _explanation(p)
            if exp:
                st.markdown(f"**Explanation:** {exp}")
            else:
                st.caption("No checked explanation saved for this question yet: work through it to get one.")
            if not ok and st.button("Work through it step by step", key=f"exam_go_{p['id']}", icon=":material/stairs:",
                                    help="Opens it on Practice problems with hints and the tutor"):
                q = {k: v for k, v in p.items() if k not in ("exam_from_practice",)}
                if p.get("exam_from_practice"):
                    q["options"] = {}
                    q["key"] = None
                SP._start(q, "Missed in exam practice", mode="practice")
                st.switch_page(nav.PAGES["practice"])


def page():
    ss = SP._state()
    UI.page_header("Exam practice", "Multiple choice under exam conditions: one question at a time, flag and "
                   "return, optional timer, no hints. Review and learn from your misses afterwards.",
                   eyebrow="Learning")
    ex = ss.get("exam")
    if not ex:
        _setup(ss)
    elif not ex["done"]:
        if ex["limit"] and _time_left(ex) == 0:
            st.warning("Time's up. Submit to see your results.", icon=":material/timer_off:")
        _question(ex)
    else:
        _results(ss)
