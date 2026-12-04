"""Tests for study_engine (no API calls: the model is faked)."""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import diagrams  # noqa: E402
import llm_clients  # noqa: E402
import study_builtin as B  # noqa: E402
import study_engine as E  # noqa: E402
from llm_vision import parse_json  # noqa: E402


def fake_chat(reply_text, error=""):
    calls = []

    def chat(model, system, user, image=None, mime="image/png", **kw):
        calls.append({"system": system, "user": user, "image": image is not None})
        return llm_clients.Reply(reply_text, model, 0.1, error=error)
    chat.calls = calls
    return chat


def test_parse_number():
    cases = {"4.9": 4.9, "4.9 m/s^2": 4.9, "-3": -3, "1.2e3 N": 1200, "1.2 x 10^3": 1200,
             "1.2×10⁻³": 0.0012, "3/4": 0.75, "−2.5": -2.5, "1,500 J": 1500, "about .5 s": 0.5,
             "2.0 × 10^(-6) C": 2e-6, "no number": None}
    for s, want in cases.items():
        got = E.parse_number(s)
        assert (got is None and want is None) or abs(got - want) < 1e-12, (s, got)


def test_check_number_and_feedback():
    step = {"answer_type": "number", "answer": 4.9, "tolerance": 0.03}
    assert E.check(step, "4.9")[0] and E.check(step, "4.85 m/s2")[0]
    assert not E.check(step, "5.2")[0]
    assert "sign" in E.check(step, "-4.9")[1]
    assert "power of ten" in E.check(step, "4900")[1]
    assert not E.check(step, "")[0]
    zero = {"answer_type": "number", "answer": 0, "tolerance": 0.03}
    assert E.check(zero, "0")[0] and not E.check(zero, "0.5")[0]


def test_check_choice_and_short():
    step = {"answer_type": "choice", "answer": "mg sin θ", "choices": ["mg sin θ", "mg cos θ"]}
    assert E.check(step, "mg sin θ")[0] and not E.check(step, "mg cos θ")[0]
    short = {"answer_type": "short", "answer": "v^2/r", "prompt": "Centripetal acceleration?"}
    assert E.check(short, "V^2/R")[0]  # exact match, case-insensitive
    assert E.check(short, "v*v/r")[0]                        # same formula, checked without a model
    assert not E.check(short, "v/r")[0]                      # different formula, also without a model
    ok = fake_chat('{"correct": true, "feedback": "Equivalent."}')
    assert E.check(short, "speed squared over radius", "gpt", ok) == (True, "Equivalent.")   # words: model grades
    bad = fake_chat("```json\n{\"correct\": false, \"feedback\": \"Check the power of v.\"}\n```")
    assert E.check(short, "speed over radius", "gpt", bad) == (False, "Check the power of v.")
    assert not E.check(short, "speed over radius")[0]        # no model: cannot grade words, says so


def test_builtin_problems_are_consistent():
    ids = set()
    for p in B.BUILTIN:
        assert p["id"] not in ids and p["skill"] in B.SKILLS
        ids.add(p["id"])
        assert 2 <= len(p["steps"]) <= 5
        for s in p["steps"]:
            assert len(s["hints"]) == 3 and s["explanation"]
            if s["answer_type"] == "choice":
                assert s["answer"] in s["choices"]
            # the step's own answer passes its own check
            ans = str(s["answer"])
            assert E.check(s, ans)[0], (p["id"], s["title"])
        if p.get("diagram"):
            assert diagrams.draw(p["diagram"]) is not None, p["id"]
    for q in B.PLACEMENT:
        assert q["answer"] in q["options"] and q["skill"] in B.SKILLS


def test_builtin_numbers_are_right():
    """Recompute every hand-written numeric answer from the physics."""
    import math
    g = 9.8
    want = {
        ("B-KIN-01", 1): math.sqrt(2 * 1.25 / g), ("B-KIN-01", 2): 3.0 * math.sqrt(2 * 1.25 / g),
        ("B-KIN-02", 0): 12 / 4, ("B-KIN-02", 1): 0.5 * 4 * 12,
        ("B-DYN-01", 0): 6.0, ("B-DYN-01", 2): 3.0, ("B-DYN-02", 1): g * 0.5,
        ("B-DYN-03", 0): 2 * g, ("B-DYN-03", 1): 4.0, ("B-DYN-03", 2): 2 * g / 4,
        ("B-ENE-01", 0): 0.5 * g * 0.8, ("B-ENE-01", 2): math.sqrt(2 * g * 0.8),
        ("B-MOM-01", 0): 4.0, ("B-MOM-01", 2): 1.0, ("B-ROT-01", 1): 5.0,
        ("B-ELE-01", 1): 8.99e9 * 2e-6 * 3e-6 / 0.09, ("B-CIR-01", 0): 6, ("B-CIR-01", 1): 2, ("B-CIR-01", 2): 8,
        ("B-MAG-01", 1): 1.67e-27 * 2e6 / (1.6e-19 * 0.5), ("B-GRA-01", 1): 0.25,
        ("B-OSC-01", 1): 2 * math.pi * math.sqrt(0.5 / 200),
    }
    byid = {p["id"]: p for p in B.BUILTIN}
    for (pid, i), v in want.items():
        s = byid[pid]["steps"][i]
        assert abs(s["answer"] - v) <= 0.01 * abs(v), (pid, i, s["answer"], v)


def test_get_plan_from_llm_with_key_and_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "CACHE", tmp_path)
    p = {"id": "M-Test-01", "text": "A block ... what is a?", "options": {"A": "2", "B": "4", "C": "6", "D": "8"},
         "key": "B", "image": None, "steps": None, "skill": "Dynamics"}
    plan = {"problem_text": "clean", "skill": "Dynamics", "steps": [
        {"title": "Net force", "prompt": "Net force?", "answer_type": "number", "answer": "8 N", "unit": "N",
         "hints": ["h1"], "explanation": "e"},
        {"title": "Principle", "prompt": "Which law?", "answer_type": "choice", "answer": "B",
         "choices": ["First law", "Second law", "Third law"], "hints": ["a", "b", "c"]},
        {"prompt": "Expression?", "answer_type": "weird", "answer": "F/m"}]}
    chat = fake_chat("Here you go:\n" + json.dumps(plan))
    got, issues = E.get_plan(p, "gpt-5.4-mini", chat)
    assert got and len(got["steps"]) == 4                     # 3 + the final multiple-choice step
    s0, s1, s2, fin = got["steps"]
    assert s0["answer"] == 8.0 and len(s0["hints"]) == 3       # number parsed, hints padded
    assert s1["answer"] == "Second law"                        # letter answer mapped to the choice text
    assert s2["answer_type"] == "short"                        # unknown type -> short
    assert fin["answer"] == "(B) 4" and fin["answer_type"] == "choice"
    assert "answer key says (B)" in chat.calls[0]["user"]
    # second call is served from the cache, no model needed
    again, _ = E.get_plan(p, None, None)
    # the fake plan's numbers (8) never reach the key's value (4): it is re-planned once and flagged
    assert again["steps"][0]["answer"] == 8.0 and len(chat.calls) == 2
    assert again["check"] == "steps may not match the key"


def test_get_plan_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "CACHE", tmp_path)
    p = {"id": "X-1", "text": "t", "options": {}, "key": None, "image": None, "steps": None}
    assert E.get_plan(p, None, None)[0] is None
    assert E.get_plan(p, "m", fake_chat("", error="HTTP 429"))[1] == ["HTTP 429"]
    assert E.get_plan(p, "m", fake_chat("not json at all"))[0] is None


def test_image_is_sent_for_figure_problems(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "CACHE", tmp_path)
    img = tmp_path / "p.png"; img.write_bytes(b"\x89PNG fake")
    p = {"id": "M-Fig-01", "text": "garbled", "options": {}, "key": None, "image": str(img), "steps": None}
    chat = fake_chat(json.dumps({"steps": [{"prompt": "q", "answer_type": "number", "answer": 3}]}))
    E.get_plan(p, "m", chat)
    assert chat.calls[0]["image"] and "attached image" in chat.calls[0]["user"]


def test_ratings_and_next_problem():
    bank = E.load_bank(include_workbook=False)
    r = E.Ratings()
    r.seed_from_placement({"Kinematics": True, "Dynamics": False})
    assert r.r["Dynamics"] < r.r["Kinematics"]
    p, why = E.next_problem(bank, r, seen=set(), skills=["Kinematics", "Dynamics"], rng=random.Random(0))
    assert p["skill"] == "Dynamics" and "weakest" in why
    before = r.r["Dynamics"]
    r.update("Dynamics", p["difficulty"], E.step_score(0, False, 0))
    assert r.r["Dynamics"] > before
    r.update("Kinematics", 1000, E.step_score(0, True, 3))
    assert r.r["Kinematics"] < 1100
    seen = {"a", "b", "c", "d"}  # 4 seen -> review turn
    p2, why2 = E.next_problem(bank, r, seen=seen, skills=["Kinematics", "Dynamics", "Rotation"], rng=random.Random(1))
    assert why2.startswith("Review")
    allseen = {p["id"] for p in bank}
    assert E.next_problem(bank, r, allseen)[0] is None


def test_transcribe_and_work_and_diagram():
    good = fake_chat(json.dumps({"readable": True, "problem_text": "A 2 kg block...", "options": {"A": "1", "Z": "x"},
                                 "figure_description": "block on ramp"}))
    p, err = E.transcribe(b"img", "image/jpeg", "m", good)
    assert p and p["options"] == {"A": "1"} and p["figure_description"] == "block on ramp" and not err
    assert good.calls[0]["image"]
    bad = fake_chat(json.dumps({"readable": False, "problem_text": "??"}))
    assert E.transcribe(b"img", "image/jpeg", "m", bad)[0] is None
    plan = {"steps": [{"prompt": "a?", "answer": 3, "unit": "m/s²"}]}
    w = E.check_work("prob", plan, "F=ma so a=6", "m", fake_chat('{"all_correct": false, "first_error": "step 1", "hint": "h"}'))
    assert w["first_error"] == "step 1"
    spec = E.diagram_spec("block on 30 degree incline", "m",
                          fake_chat('{"template": "incline", "params": {"angle": 30}}'))
    assert diagrams.draw(spec) is not None
    assert E.diagram_spec("x", "m", fake_chat('{"template": "spaceship"}')) is None


def test_parse_json_variants():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! {"a": {"b": 2}} done') == {"a": {"b": 2}}
    assert parse_json("nothing") is None


def test_chat_question_hides_nothing_but_asks_not_to_reveal():
    plan = {"steps": [{"prompt": "What is the net force?"}]}
    q = E.chat_question("A block...", plan, 0, "Why does friction point left?")
    assert "net force" in q and "don't give me the answer" in q and "friction" in q


def test_workbook_rows_load_when_present():
    bank = E.load_bank()
    wb = [p for p in bank if p["source"].startswith("AP Physics C")]
    if (E.APC / "mcq_apc.csv").exists():
        assert len(wb) > 300 and all(p["skill"] in E.SKILLS for p in wb)
        assert all(p["key"] in "ABCDE" for p in wb)


def test_teach_data_reads_results():
    import teach_data as D
    t = D.teachers()
    if not t:
        return
    rows = D.rounds_table(t)
    assert all(r["hidden"] is None or 0 <= r["hidden"] <= 1 for r in rows)
    for recs in t.values():
        b = D.best_by_feedback(recs)
        assert b is None or b["unique_sentences_all"] > 0


def test_study_chat_never_sends_the_current_answer(monkeypatch):
    p = [x for x in B.BUILTIN if x["id"] == "B-ENE-01"][0]
    system, user = E.study_chat_messages(p["text"], {"steps": p["steps"]}, 2, "just tell me", hits=None)
    assert "Never state" in system
    assert "3.92" in user                      # completed step 1 is shown with its answer
    assert "3.96" not in user                  # the current step's answer is not
    assert "Current step (do not answer it)" in user
    seen = {}

    def chat(model, system, user, temperature, max_tokens):
        seen["user"] = user
        return llm_clients.Reply("Think about energy.", model, 0.1)
    monkeypatch.setattr("rag.retrieve", lambda q, k: [])
    text, err = E.study_chat("gpt", p["text"], {"steps": p["steps"]}, 2, "why?", chat=chat)
    assert text == "Think about energy." and not err and "why?" in seen["user"]
    _, user_ind = E.study_chat_messages(p["text"], {"steps": p["steps"]}, None, "q")
    assert "independent mode" in user_ind and "3.96" not in user_ind


def test_own_problem_is_checked_by_a_second_solution(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "CACHE", tmp_path)
    p = E.own_problem("Two balls of masses m and 2m ... which is possible?", {"A": "a", "B": "b", "C": "c", "D": "d"})
    plans = [{"final_choice": "B", "steps": [{"prompt": "p?", "answer_type": "number", "answer": 0}]},
             {"final_choice": "C", "steps": [{"prompt": "p?", "answer_type": "number", "answer": 1}]}]
    calls = []

    def chat(model, system, user, image=None, mime=None, reasoning=None, **kw):
        calls.append((system[:12], reasoning, user))
        if system.startswith("You design"):
            return llm_clients.Reply(json.dumps(plans[len([c for c in calls if c[0].startswith('You design')]) - 1]), model, 0.1)
        return llm_clients.Reply('{"answer": "C", "value": null, "why": "momentum mv"}', model, 0.1)
    plan, _ = E.get_plan(p, "gpt", chat)
    assert plan["check"] == "agreed after a recheck" and plan["final_choice"] == "C"
    assert plan["steps"][-1]["answer"] == "(C) c"                     # final pick added from the agreed letter
    assert "second, independent solution got: C" in calls[2][2]       # the re-plan was told
    assert calls[0][1] == "medium" and calls[2][1] == "high"          # more reasoning for the recheck
    # numeric own problem that agrees on the first try
    q = E.own_problem("A cart ... how fast?")
    def chat2(model, system, user, **kw):
        if system.startswith("You design"):
            return llm_clients.Reply(json.dumps({"steps": [{"prompt": "v?", "answer_type": "number", "answer": 3.96}]}), model, 0.1)
        return llm_clients.Reply('{"answer": "3.96 m/s", "value": 3.96}', model, 0.1)
    plan2, _ = E.get_plan(q, "gpt", chat2)
    assert plan2["check"] == "agreed" and len(plan2["steps"]) == 1


def test_tex():
    assert E.tex(r"direction of \(\Delta \vec v\)") == r"direction of $\Delta \vec v$"
    assert E.tex(r"\[ a = F/m \]") == "$$a = F/m$$"
    assert E.tex("$x$ stays") == "$x$ stays"


def test_personas_change_voice_only(monkeypatch):
    import tutor
    import tutor_personas as TP
    sent = []
    monkeypatch.setattr(llm_clients, "chat", lambda m, system, user, *a, **k: (sent.append(system), llm_clients.Reply("ok", m, 0.1))[1])
    monkeypatch.setattr("rag.retrieve", lambda q, k=4: [])
    tutor.ask("gpt-5.5", "What is torque?", persona=True)
    tutor.ask("gpt-5.5", "What is torque?")                      # evaluations: no persona
    assert "Professor Proton" in sent[0] and "Proton" not in sent[1]
    assert sent[0].startswith(sent[1].split("\n\nVOICE")[0])        # same rules, voice only appended
    for key in llm_clients.ALL_MODELS:
        assert TP.avatar(key), key                                  # every model has a drawn tutor
    E.study_chat("claude-haiku-5-5", "p", {"steps": []}, None, "q", persona=True, k=0)
    assert "Haiku" in sent[-1] and "Never state" in sent[-1]


def test_local_tutors_registered_and_fail_gracefully(monkeypatch):
    import local_models
    import tutor_personas as TP
    assert {"qwen2.5-1.5b", "llama3.2-1b"} <= set(llm_clients.ALL_MODELS)
    assert "qwen2.5-1.5b" not in llm_clients.MODELS          # evaluation defaults unchanged
    for key in TP.APP_MODELS + TP.OPTIONAL_MODELS:
        assert key in llm_clients.ALL_MODELS and TP.avatar(key) and TP.persona(key)["name"] != "Tutor", key

    def boom(key):
        raise RuntimeError("no GPU here")
    monkeypatch.setattr(local_models, "_get", boom)
    r = llm_clients.chat("qwen2.5-1.5b", "sys", "user")
    assert r.error and "no GPU" in r.error and r.text == ""


def test_difficulty_and_levels(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "CACHE", tmp_path)
    easy = {"id": "X-1", "text": "short", "needs_figure": "no"}
    hard = {"id": "X-2", "text": "long " * 80, "needs_figure": "yes", "garbled": True}
    (tmp_path / "X-2.json").write_text(json.dumps({"steps": [{}] * 5}))
    sig = {"X-2": {"text": False, "image": False}}
    assert E.estimate_difficulty(easy) == 950
    assert E.estimate_difficulty(hard, sig) == 1300            # capped
    assert E.level_name(900) == "Beginner" and E.level_name(1200) == "Advanced"


def test_photo_of_work_does_not_reveal_current_step():
    p = [x for x in B.BUILTIN if x["id"] == "B-ENE-01"][0]
    seen = {}

    def chat(model, system, user, image=None, **kw):
        seen.update(system=system, user=user, image=image)
        return llm_clients.Reply('{"readable": true, "all_correct": false, "first_error": "Line 2: $h$ should be 0.80 m", "hint": "Check the height."}', model, 0.1)
    w = E.check_work_photo(p["text"], {"steps": p["steps"]}, 1, b"jpg", "image/jpeg", "gpt", chat)
    assert w["first_error"].startswith("Line 2") and seen["image"] == b"jpg"
    assert "Never state the answer" in seen["system"] and "do NOT give its answer" in seen["user"]


def test_calculator():
    import calc
    assert abs(calc.evaluate("(1.67e-27 * 2.0e6) / (1.60e-19 * 0.50)") - 0.04175) < 1e-9
    assert abs(calc.evaluate("(1.67 x 10^-27 × 2.0×10^6)/(1.6×10^-19 × 0.5)") - 0.04175) < 1e-9
    assert abs(calc.evaluate("9.8 sin(30)") - 4.9) < 1e-9                  # degrees by default
    assert abs(calc.evaluate("sin(pi/6)", degrees=False) - 0.5) < 1e-9
    assert abs(calc.evaluate("k*2e-6*3e-6/0.3^2") - 0.5993) < 1e-3          # built-in constants
    assert calc.evaluate("0.5*9.8*x^2", x=2) == 19.6
    for bad in ('__import__("os")', "open('f')", "2**99999", "().__class__"):
        try:
            calc.evaluate(bad)
            assert False, bad
        except (ValueError, SyntaxError):
            pass
    assert calc.fmt(0.04175) == "0.04175" and calc.fmt(6e-6) == "6 × 10^-6"


def test_new_diagram_templates():
    for p in B.BUILTIN:
        if p.get("diagram"):
            assert diagrams.draw(p["diagram"]) is not None, p["id"]
    assert sum(1 for p in B.BUILTIN if p.get("diagram")) >= 12


def test_focus_stays_on_the_named_topic():
    bank = E.load_bank()
    assert E.topics_in("I want to work on circuits") == ["Circuits"]
    assert E.topics_in("torque on a wrench") == ["Rotation"]
    assert set(E.topics_in("energy vs momentum")) == {"Work and Energy", "Center of Mass and Momentum"}
    for q, topic in (("Magnetism", "Magnetism"), ("rolling without slipping", "Rotation"), ("capacitors", "Electrostatics")):
        picks = E.focus_problems(bank, q, has_model=True)["picks"]
        assert picks and all(p["skill"] == topic for p, _ in picks), (q, [p["skill"] for p, _ in picks])


def test_symbolic_answers_and_units():
    cases = [("F*m^-1", "F/m", True), ("mv²/r", "m v^2/r", True), ("qvB", "q*v*B", True), ("mv/qB", "m v/(q B)", True),
             ("\\frac{F}{m}", "F/m", True), ("mg sin θ", "m*g*sin(θ)", True), ("2πr/v", "2*pi*r/v", True),
             ("F/m", "m/F", False), ("v/r", "v^2/r", False), ("mg cos θ", "m g sin θ", False), ("4.9", "F/m", None)]
    for a, b, want in cases:
        assert E.sym_equal(a, b) is want, (a, b)
    step = {"answer_type": "number", "answer": 0.042, "unit": "m", "tolerance": 0.03}
    assert E.check(step, "4.2", unit="cm")[0] and not E.check(step, "4.2", unit="m")[0]
    import units
    assert [u for u, _ in units.choices("m/s^2")] == ["m/s²", "cm/s²"]


def test_final_question_choices_and_equations():
    import study_builtin as B
    mag = next(p for p in B.BUILTIN if p["id"] == "B-MAG-01")
    plan, _ = E.get_plan(mag)
    q = E.final_question(mag, plan)
    assert q["prompt"] == plan["steps"][-1]["prompt"]
    assert E.check(q, "4.18", unit="cm")[0] and not E.check(q, "3", unit="m")[0]
    mc = E.as_choices(plan["steps"][-1])
    assert len(mc["choices"]) == 4 and mc["answer"] in mc["choices"] and len(set(mc["choices"])) == 4
    assert E.check(mc, mc["answer"])[0]
    assert E.as_choices(plan["steps"][0]) is None          # already a choice step
    assert all(E.equations_for(p, E.get_plan(p)[0]) for p in B.BUILTIN)
    # a workbook multiple-choice problem: the original options, with the key
    wb = {"id": "X", "text": "?", "options": {"A": "1 m", "B": "2 m", "C": "3 m", "D": "4 m"}, "key": "C"}
    plan = {"steps": [{"title": "t", "prompt": "p", "answer_type": "number", "answer": 3.0, "unit": "m",
                       "tolerance": .03, "choices": [], "hints": ["a", "b", "c"], "explanation": ""},
                      E.final_step(wb)]}
    q = E.final_question(wb, plan)
    assert q["answer_type"] == "choice" and q["answer"] == "(C) 3 m"
    assert E.clean_equations([{"latex": "$F = ma$", "meaning": "x"}])[0]["latex"] == "F = ma"


def test_plan_compare_scoring():
    import plan_compare as PC
    step = {"title": "v", "prompt": "speed?", "answer_type": "number", "answer": 4.9, "unit": "m/s",
            "hints": ["Use energy.", "It comes out to 4.90 m/s.", "Square root."]}
    assert PC.leaks(step) == 1
    plan = {"steps": [step, {**step, "answer_type": "choice", "answer": "zero", "choices": ["zero", "g"],
                             "hints": ["a", "b", "c"]}], "final_choice": "(C)"}
    s = PC.score({"id": "x", "model": "m", "skill": "s", "key": "C", "seconds": 1, "tokens_out": 0,
                  "issues": [], "plan": plan})
    assert s["valid"] and s["correct"] and s["steps"] == 2 and s["hint_leaks"] == 1
    bad = PC.score({"id": "x", "model": "m", "skill": "s", "key": "B", "seconds": 1, "tokens_out": 0,
                    "issues": [], "plan": None, "raw": '{"final_choice": "B", "steps": [oops'})
    assert not bad["valid"] and bad["correct"]
    assert PC.wilson(0, 0) == (0.0, 0.0) and PC.wilson(5, 10)[0] < 0.5 < PC.wilson(5, 10)[1]


def test_checker_diagnosis_and_verification():
    import checker as C
    num = {"answer_type": "number", "answer": 0.0418, "unit": "m", "tolerance": 0.03}
    r = E.check(num, "0.0418", unit="m")
    assert r.ok and r.verified_by == "numeric check with units"
    assert E.check(num, "4.18", unit="m").kind == "units"            # right number for cm, picked m
    assert E.check(num, "0.418", unit="m").kind == "units"           # power of ten
    assert E.check(num, "0.0836", unit="m").kind == "algebraic"      # factor of 2
    assert E.check(num, "0.044", unit="m").kind == "numerical"       # close, not within rounding
    assert E.check(num, "-0.0418", unit="m").kind == "conceptual"    # sign / direction
    assert E.check(num, "abc").kind == "format"
    f = {"answer_type": "short", "answer": "m*v^2/r", "prompt": ""}
    try:
        import sympy  # noqa: F401
    except ImportError:
        return
    assert E.check(f, "mv²/r").verified_by == "SymPy"
    assert E.check(f, "v^2/r").kind == "conceptual"                   # missing m
    assert E.check(f, "2*m*v^2/r").kind == "algebraic"
    assert E.check(f, "m*v*r").kind == "algebraic"
    assert E.check(f, "m*ω^2*r").ok                                   # alternative method: v = ω r
    assert C.sym_check("p^2/(2*m)", "m*v^2/2")[0] is True
    choice = {"answer_type": "choice", "answer": "a", "choices": ["a", "b"]}
    assert E.check(choice, "b").kind == "conceptual" and E.check(choice, "a").verified_by == "answer key"


def test_review_list_and_bookmarks(tmp_path):
    recs = [{"problem": "P1", "skill": "Kinematics", "wrong": 2, "score": 0.8, "time": "1"},
            {"problem": "P2", "skill": "Kinematics", "revealed": True, "score": 0.25, "time": "2"},
            {"problem": "P3", "skill": "Kinematics", "score": 1.0, "time": "3"},
            {"problem": "P1", "skill": "Kinematics", "score": 1.0, "time": "4"}]   # P1 later solved cleanly
    path = tmp_path / "b.json"
    assert E.toggle_bookmark("P3", path) and E.bookmarks(path) == ["P3"]
    items = dict(E.review_list(recs, E.bookmarks(path)))
    assert items == {"P3": "bookmarked", "P2": "you needed a step shown"}
    assert not E.toggle_bookmark("P3", path) and E.bookmarks(path) == []
    assert E.mistake_totals([{"mistakes": {"units": 2}}, {"mistakes": {"units": 1, "algebraic": 1}}]) == \
        {"units": 3, "algebraic": 1}


def test_each_learning_page_keeps_its_own_problem():
    import session
    state = {}
    assert session.activate(state, "practice") is None
    session.put(state, "practice", {"problem": "P1", "step": 2})      # started on Practice
    assert state["study"]["problem"] == "P1"
    assert session.activate(state, "solve") is None                    # Solve my problem: no problem yet
    session.put(state, "solve", {"problem": "MINE", "step": 0})        # own problem doesn't overwrite P1
    assert session.get(state, "practice") == {"problem": "P1", "step": 2}
    state["study"]["step"] = 1                                         # progress on the own problem
    assert session.activate(state, "practice")["problem"] == "P1"      # back on Practice: P1 at step 2
    assert session.activate(state, "solve") == {"problem": "MINE", "step": 1}
    session.put(state, "practice", {"problem": "P2", "step": 0})       # e.g. "work through it" from an exam
    assert state["study"]["problem"] == "MINE"                          # the page showing is untouched
    assert session.activate(state, "practice")["problem"] == "P2"
    session.clear_all(state)
    assert "study" not in state and session.activate(state, "solve") is None


def test_progress_summary_counts():
    recs = [{"problem": "P1", "skill": "Kinematics", "hints": 0, "wrong": 0, "score": 1.0},
            {"problem": "P2", "skill": "Kinematics", "hints": 2, "wrong": 0, "score": 0.7,
             "mistakes": {"units": 2}},
            {"problem": "P3", "skill": "Kinematics", "hints": 0, "wrong": 1, "score": 0.9, "mistakes": {"units": 1}},
            {"problem": "P4", "skill": "Magnetism", "hints": 0, "wrong": 0, "revealed": True, "score": 0.25}]
    s = E.progress_summary(recs, E.ratings_from_history(recs))
    assert s["total"] == 4 and s["independent"] == 1 and s["assisted"] == 3
    assert s["independent_rate"] == 0.25 and s["avg_hints"] == 0.5
    assert s["by_topic"]["Kinematics"] == {"solved": 3, "independent": 1, "hints": 2}
    assert s["recurring"] == ["units"]                     # 3 times in 2 problems
    assert s["review_topics"] == ["Kinematics"]            # only topic with 3+ problems
    assert "Rotation" in s["untried"] and "Magnetism" not in s["untried"]
    assert E.progress_summary([])["independent_rate"] is None


def test_teaching_styles_are_separate_from_models():
    import tutor_personas as TP
    assert TP.voice("gpt-5.4-mini", False) == "" and TP.voice("gpt-5.4-mini", None) == ""   # evaluations
    for preset in TP.PRESETS:
        for model in ("gpt-5.4-mini", "qwen2.5-1.5b", "claude-sonnet-5-5"):
            v = TP.voice(model, {"preset": preset, "interests": "Minecraft", "character": "a pirate",
                                 "characters": "Mario, Steve", "custom": "like a professor"})
            assert TP.GUARD in v and "every rule above still applies" in v, (preset, model)
    assert "Minecraft" in TP.voice("gpt-5.5", {"preset": "familiar", "interests": "Minecraft"})
    assert "Mario, Steve" in TP.voice("gpt-5.5", {"preset": "group", "characters": "Mario, Steve"})
    assert TP.style_of("gpt-5.4-mini", {"preset": "direct"}) == "Direct"
    assert TP.style_of("gpt-5.4-mini", True) == "Poetic"                 # the signature personality
    long = TP.voice("gpt-5.5", {"preset": "custom", "custom": "x" * 1000})
    assert len(long) < 900                                                # custom text is capped


def test_problem_analysis_flags_gaps_and_drops_invented_values():
    reply = ('{"is_physics": true, "problem_text": "A box slides down a ramp. Find a.", '
             '"knowns": [{"symbol": "m", "value": "5", "unit": "kg"}, {"symbol": "θ", "value": "θ"}], '
             '"unknowns": [{"symbol": "a", "name": "acceleration"}], "concepts": ["Newton\'s second law"], '
             '"topic": "Dynamics", "issues": ["The ramp angle is not given."]}')
    a, err = E.analyze_problem("A box slides down a ramp. Find its acceleration.", "gpt", fake_chat(reply))
    assert err == "" and a["topic"] == "Dynamics" and a["issues"] == ["The ramp angle is not given."]
    assert [g[0] for g in a["knowns"]] == ["θ"]          # "5 kg" isn't in the problem: dropped
    bad, err = E.analyze_problem("x", "gpt", fake_chat("not json"))
    assert bad is None and err


def test_math_notation_and_quantity_display():
    assert E.tex("starts at r_0 with U_0") == "starts at $r_{0}$ with $U_{0}$"
    assert E.tex("Delta x and v^2") == "Δx and v²"
    assert E.tex("keep $r_0$ and my_variable") == "keep $r_0$ and my_variable"
    import app_style as UI
    assert UI.value_html("2.0e6", "m/s") == "2.0 × 10⁶ m/s"
    assert UI.value_html("9.8 m/s^2", "m/s^2") == "9.8 m/s²"                 # unit not repeated
    assert UI.sym_html("u0") == "u<sub>0</sub>" and UI.sym_html("\\theta") == "θ"


def test_hints_never_state_the_answer():
    import checker
    st_ = {"answer_type": "number", "answer": 0.0418, "hints": ["Use r = mv/(qB).", "It is 0.0418 m.", "Divide."]}
    assert checker.hint_leaks(st_) == [1]
    assert checker.redact_hints(st_)[1] == "It is … m."
    plan, _ = E.validate_plan({"steps": [{"title": "t", "prompt": "p", "answer_type": "number", "answer": 12.5,
                                         "unit": "m", "hints": ["a", "b", "The answer is 12.5 m"]}]})
    assert "12.5" not in plan["steps"][0]["hints"][2]


def test_garbled_workbook_text_and_formula_choices():
    assert E.looks_garbled("Zero", ["Zero", "2E o", "4 V o"])            # dropped subscript naughts
    assert E.looks_garbled("V(x)= x2 +a2")                               # flattened superscripts
    assert not E.looks_garbled("Toward the magnet", ["2 m/s", "4.0 N"])
    p = {"id": "X", "text": "?", "options": {"A": "Zero", "B": "2E o"}, "key": "B", "garbled": True}
    assert E.final_step(p)["choices"] == ["(A)", "(B)"]                   # letters only: read the printed choices
    assert not E.playable({**p, "image": None}, True)
    c = E.as_choices({"answer_type": "short", "answer": "m*v/(q*B)", "title": "r", "prompt": ""})
    assert c and len(set(c["choices"])) == 4 and c["answer"] in c["choices"] and all(x.startswith("$") for x in c["choices"])
    assert E.check(c, c["answer"]).ok
    assert E.as_choices({"answer_type": "short", "answer": "the magnetic force", "title": "", "prompt": ""}) is None


def test_split_options_from_typed_text():
    stem, opts = E.split_options("Which is right?\n(A) $d_A = 2 d_B$\n(B) $d_A = d_B$\n(C) none")
    assert stem == "Which is right?" and opts == {"A": "$d_A = 2 d_B$", "B": "$d_A = d_B$", "C": "none"}
    assert E.split_options("Find a. A block of mass m.") == ("Find a. A block of mass m.", {})


def test_past_attempts_and_saved_problems(tmp_path):
    log, store = tmp_path / "log.jsonl", tmp_path / "mine.json"
    E.log_event({"started": "GEN-1", "topic": "Dynamics"}, log)
    E.log_event({"started": "B-KIN-01", "topic": "Kinematics"}, log)
    E.log_event({"problem": "B-KIN-01", "skill": "Kinematics", "hints": 2, "wrong": 1, "revealed": False}, log)
    E.log_event({"started": "B-KIN-01", "topic": "Kinematics"}, log)
    a = {x["problem"]: x for x in E.attempts(log)}
    assert a["B-KIN-01"]["tries"] == 2 and E.outcome(a["B-KIN-01"])[0] == "Solved with help"
    assert E.outcome(a["GEN-1"])[0] == "Not finished"
    assert len(E.history(log)) == 1          # "started" lines don't count as solved problems
    E.save_problem({"id": "GEN-1", "skill": "Dynamics", "text": "A 2 kg box…", "options": {}, "image_bytes": b"x"},
                   store)
    got = E.saved_problems(store)["GEN-1"]
    assert got["text"] == "A 2 kg box…" and got["image_bytes"] is None and got["key"] is None


def test_generated_problem_has_no_key_and_is_checked_later():
    import types
    seen = {}
    def chat(model, system, user, **kw):
        seen["user"] = user
        return types.SimpleNamespace(text='{"title": "Sled", "text": "A sled $m = 12$ kg…", '
                                     '"options": {"A": "1", "B": "2", "C": "3", "D": "4"}, "answer": "A"}', error="")
    p, err = E.generate_problem("Dynamics", 1150, "gpt-5.4-mini", chat, avoid=["Old one"])
    assert not err and p["id"].startswith("GEN-") and p["key"] is None and len(p["options"]) == 4
    assert "Harder" in seen["user"] and "Old one" in seen["user"] and p["difficulty"] == 1150
    bad = lambda *a, **k: types.SimpleNamespace(text='{"text": "x", "options": {}}', error="")
    assert E.generate_problem("Dynamics", 1000, "m", bad)[0] is None   # multiple choice without choices
