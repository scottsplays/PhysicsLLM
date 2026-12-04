"""Stage 1: big LLMs teach PhysicsSLM by writing its training corpus.

For each teacher (GPT-5.4 mini via API; Qwen 2.5 1.5B and Llama 3.2 1B on this
computer's GPU):

  round 0   the teacher writes ~300 sentences using only teach/vocab.txt
  train     the improved PhysicsSLM copy (improved/transformer_np.py) trains on
            the corpus, 3 seeds, ~15 s each
  score     on teach/probes_feedback.csv (shown to the teacher) and
            teach/probes_hidden.csv (never shown to anyone, final score only)
  round 1-3 the teacher sees which feedback questions the student missed and
            which of its words were outside the vocabulary, and writes more
            sentences; the corpus grows round by round

Afterwards (--confirm) the best round of each teacher is retrained on the
ORIGINAL Transformer.py, which takes ~13 min per run. --factcheck has GPT judge
a sample of each corpus for physics errors.

    .venv\\Scripts\\python.exe teach\\stage1_teachers.py                 (all teachers, 3 rounds)
    .venv\\Scripts\\python.exe teach\\stage1_teachers.py --teachers gpt --rounds 1
    .venv\\Scripts\\python.exe teach\\stage1_teachers.py --confirm --factcheck
    .venv\\Scripts\\python.exe teach\\stage1_teachers.py --teachers mock   (offline test, no API/GPU)

Everything is saved under teach/stage1/ as it finishes; a rerun skips finished rounds.
The original four framework files are not modified.
"""
import argparse
import csv
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

TEACH = Path(__file__).resolve().parent
ROOT = TEACH.parent
sys.path[:0] = [str(TEACH), str(ROOT), str(ROOT / "improved")]
import teach_slm as T  # noqa: E402
from transformer_np import TransformerNP, Adam  # noqa: E402

OUT = TEACH / "stage1"
BUDGET = 15000          # tokens of training text, same as Stage 0 and the pilot
SEEDS = (0, 1, 2)
TEACHERS = {"gpt": "gpt-5.4-mini", "qwen": "Qwen/Qwen2.5-1.5B-Instruct",
            "llama": "meta-llama/Llama-3.2-1B-Instruct", "mock": None}

TOPICS = [
    "forces, net force, mass and acceleration (newton's laws, inertia, balanced and unbalanced forces)",
    "velocity, speed, displacement, distance, time and acceleration, and their units",
    "momentum, impulse and conservation of momentum in an isolated system",
    "work, kinetic energy, gravitational potential energy, height and conservation of energy",
    "gravity, weight, friction and thermal energy, with objects like a ball, block, box, car, cart and sled on a floor, ramp or track",
]

SYSTEM = ("You write training text for a very small language model that is learning basic physics. "
          "It can only read the words in the vocabulary it is given; any other word ruins the sentence. "
          "Follow the rules exactly.")


EXAMPLES = [  # written from the vocabulary only; not taken from either probe set
    "a box on the floor stays at constant velocity when the net force is zero",
    "the sled slows on the ramp when friction opposes the motion",
    "the momentum of the cart equals mass times velocity",
    "work is measured in joules",
    "the ball loses potential energy and gains kinetic energy as the ball falls",
    "if the mass of the car doubles the weight of the car doubles",
    "an unbalanced force changes the velocity of the block",
    "total energy is conserved in an isolated system",
    "the displacement of the object includes direction",
    "a larger net force on the box produces a greater acceleration",
]
USE_EXAMPLES = False


def rules(vocab):
    ex = ("\nEXAMPLES of good sentences (write NEW ones in this style, do not copy these):\n"
          + "\n".join(EXAMPLES) + "\n") if USE_EXAMPLES else ""
    return ex + ("VOCABULARY (use ONLY these words, exactly as spelled, all lowercase):\n"
            + " ".join(w for w in vocab if w != "<eos>") + "\n\n"
            "RULES:\n"
            "- One sentence per line. No numbering, no punctuation, no quotation marks.\n"
            "- Every word must be in the vocabulary. Do not use plurals or other forms that are not listed.\n"
            "- At most 15 words per sentence.\n"
            "- Every sentence must be correct physics.\n"
            "- Vary the wording and the objects so the model learns the ideas, not one fixed phrase.\n")


def first_prompt(vocab, topic, n=60):
    return rules(vocab) + f"\nWrite {n} sentences about: {topic}\n"


def revise_prompt(vocab, topic, missed, oov, n=60):
    lines = [rules(vocab), "\nThe model was trained on your earlier sentences and then tested."]
    if missed:
        lines.append("It got these questions wrong (it had to choose the next word):")
        for m in missed:
            lines.append(f'- "{m["prefix"]} ___": it chose "{m["pick"]}", the right word is "{m["answer"]}"')
    if oov:
        lines.append("These words you used are NOT in the vocabulary, so those sentences were thrown away: "
                     + ", ".join(oov))
    lines.append(f"\nWrite {n} NEW sentences about: {topic}\n"
                 "Teach the ideas behind the missed questions in several different ways, "
                 "not by repeating the question.")
    return "\n".join(lines)


# ------------------------------------------------------------------ teachers

class Teacher:
    def __init__(self, name):
        self.name, self.calls, self.seconds, self.hf = name, 0, 0.0, None
        if name in ("qwen", "llama"):
            import colab_eval as CE
            import llm_clients
            token = llm_clients._read_dotenv().get("HF_TOKEN") or None
            if name == "llama" and not token:
                raise SystemExit("Llama needs HF_TOKEN in .env")
            CE.TEMPERATURE = 0.7
            self.hf = CE.HFModel(TEACHERS[name], token=token)

    def write(self, prompt, seed=0):
        t0 = time.time(); self.calls += 1
        try:
            if self.name == "gpt":
                import llm_clients
                r = llm_clients.chat(TEACHERS["gpt"], SYSTEM, prompt, temperature=0.7, max_tokens=3000)
                if r.error:
                    print("   teacher error:", r.error[:200], flush=True)
                return r.text
            if self.hf is not None:
                return self.hf.generate([(SYSTEM, prompt)], 1500, seed=seed)[0][0]
            return mock_write(prompt, seed)
        finally:
            self.seconds += time.time() - t0

    def close(self):
        if self.hf is not None:
            self.hf.close()


def mock_write(prompt, seed):
    """Offline stand-in: sentences from the pilot curricula (tests the pipeline only)."""
    import pilot_curricula as P
    rng = random.Random(seed + len(prompt))
    pool = P.diverse(seed) + ["the box movess faster", "force is mass times speed of light"]
    return "\n".join(f"{i + 1}. {s.capitalize()}." for i, s in enumerate(rng.sample(pool, 60)))


def clean(text):
    """Teacher output -> candidate sentences (lowercase, no numbering or punctuation)."""
    out = []
    for line in text.replace("\r", "").split("\n"):
        line = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", line).lower()
        line = re.sub(r"[^a-z\s]", " ", line)
        words = line.split()
        if 3 <= len(words) <= 15:
            out.append(" ".join(words))
    return out


# ------------------------------------------------------------------ student

def fill(sentences, seed=0, budget=BUDGET):
    rng = random.Random(seed)
    out, n = [], 0
    while sentences and n < budget:
        batch = sentences[:]; rng.shuffle(batch)
        for s in batch:
            out.append(s); n += len(s.split()) + 1
    return " <eos> ".join(out)


def train_improved(text, seed, steps=3000, batch=16, lr=3e-3):
    stoi = T.load_vocab()
    ids, _, _ = T.encode_curriculum(text, stoi, BUDGET)
    ids = np.array(ids)
    m = TransformerNP(len(stoi), 32, 4, 16, 3, seed=seed)
    opt = Adam(m.p, lr)
    rng = np.random.default_rng(seed)
    last = int(len(ids) * 0.9) - 17
    for step in range(steps):
        st = rng.integers(0, last, batch)
        x = np.stack([ids[s:s + 16] for s in st]); y = np.stack([ids[s + 1:s + 17] for s in st])
        _, g = m.loss_and_grads(x, y)
        opt.step(g, lr * min(1.0, (step + 1) / 200) * (0.1 + 0.9 * (1 - step / steps)))
    return {"model": m, "stoi": stoi, "itos": {i: w for w, i in stoi.items()}, "block_size": 16}


def evaluate(sentences):
    fb, hid = T.load_probes(TEACH / "probes_feedback.csv"), T.load_probes(TEACH / "probes_hidden.csv")
    runs = []
    for seed in SEEDS:
        state = train_improved(fill(sentences, seed), seed)
        runs.append({"seed": seed, "feedback": T.score_probes(state, fb), "hidden": T.score_probes(state, hid)})
    mean = lambda key: float(np.mean([T.summarize(r[key])["choice_acc"] for r in runs]))
    # a feedback question counts as missed if most seeds got it wrong
    missed = []
    for i, p in enumerate(fb):
        wrong = [r["feedback"][i] for r in runs if not r["feedback"][i]["correct"]]
        if len(wrong) * 2 > len(runs):
            missed.append({"prefix": p["prefix"], "answer": p["answer"], "pick": wrong[0]["pick"]})
    hidden_kinds = {k: float(np.mean([T.summarize(r["hidden"])[k] for r in runs]))
                    for k in T.summarize(runs[0]["hidden"]) if k.startswith("acc_")}
    return {"feedback_acc": mean("feedback"), "hidden_acc": mean("hidden"),
            "hidden_by_kind": hidden_kinds, "missed": missed}


# ------------------------------------------------------------------ main loop

def run_teacher(name, rounds):
    vocab = list(T.load_vocab())
    vset = set(vocab)
    d = OUT / (name + ("_examples" if USE_EXAMPLES else "")); d.mkdir(parents=True, exist_ok=True)
    log_path = d / "rounds.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else []
    teacher = None
    kept_all = []
    for r in log:
        kept_all = r["kept_sentences_all"]
    try:
        for rnd in range(len(log), rounds + 1):
            if teacher is None:
                print(f"\n=== teacher {name}: loading", flush=True)
                teacher = Teacher(name)
            prev = log[-1] if log else None
            raw, cand = [], []
            for i, topic in enumerate(TOPICS):
                prompt = first_prompt(vocab, topic) if prev is None else \
                    revise_prompt(vocab, topic, prev["missed"], prev["oov_top"])
                text = teacher.write(prompt, seed=rnd * 10 + i)
                raw.append(text); cand += clean(text)
            kept = [s for s in cand if all(w in vset for w in s.split())]
            dropped = [s for s in cand if s not in kept]
            oov = {}
            for s in dropped:
                for w in s.split():
                    if w not in vset:
                        oov[w] = oov.get(w, 0) + 1
            kept_all = kept_all + kept
            (d / f"round{rnd}_raw.txt").write_text("\n\n=====\n\n".join(raw), encoding="utf-8")
            (d / f"round{rnd}_corpus.txt").write_text("\n".join(kept_all), encoding="utf-8")
            t0 = time.time()
            ev = evaluate(kept_all) if kept_all else {"feedback_acc": 0, "hidden_acc": 0,
                                                       "hidden_by_kind": {}, "missed": []}
            rec = {"teacher": name, "round": rnd, "candidates": len(cand), "kept": len(kept),
                   "kept_rate": len(kept) / max(1, len(cand)),
                   "unique_sentences_all": len(set(kept_all)),
                   "oov_top": sorted(oov, key=oov.get, reverse=True)[:25],
                   "teacher_seconds": teacher.seconds, "train_seconds": time.time() - t0,
                   **ev, "kept_sentences_all": kept_all}
            log.append(rec)
            log_path.write_text(json.dumps(log, indent=1), encoding="utf-8")
            print(f"[{name} round {rnd}] kept {len(kept)}/{len(cand)} ({rec['kept_rate']:.0%})  "
                  f"total unique {rec['unique_sentences_all']}  feedback {ev['feedback_acc']:.1%}  "
                  f"HIDDEN {ev['hidden_acc']:.1%}  missed {len(ev['missed'])}", flush=True)
    finally:
        if teacher is not None:
            teacher.close()
    return log


def _dir(name):
    return OUT / (name + ("_examples" if USE_EXAMPLES else ""))


def confirm(names):
    """Retrain each teacher's best round (by FEEDBACK score) on the original Transformer."""
    for name in names:
        log = json.loads((_dir(name) / "rounds.json").read_text())
        best = max(log, key=lambda r: r["feedback_acc"])
        tag = f"stage1_{_dir(name).name}_r{best['round']}"
        if (TEACH / "results" / f"{tag}_seed0.json").exists():
            continue
        print(f"\n=== original Transformer on {tag} (about 13 min)", flush=True)
        T.run(tag, fill(best["kept_sentences_all"], 0), steps=3000, seed=0)


def factcheck(names, n=40):
    import llm_clients
    for name in names:
        path = _dir(name) / "factcheck.json"
        if path.exists():
            continue
        log = json.loads((_dir(name) / "rounds.json").read_text())
        pool = sorted(set(log[-1]["kept_sentences_all"]))
        sample = random.Random(0).sample(pool, min(n, len(pool)))
        prompt = ("For each numbered sentence about introductory physics, answer TRUE if it is correct "
                  "physics (simple wording is fine) or FALSE if it is wrong. Reply with one line per "
                  "sentence: '<number> TRUE' or '<number> FALSE'.\n\n"
                  + "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sample)))
        r = llm_clients.chat("gpt-5.4-mini", "You are a careful physics teacher.", prompt,
                             temperature=0, max_tokens=1500)
        verdicts = dict(re.findall(r"(\d+)\D{0,3}(TRUE|FALSE)", r.text.upper()))
        false = [sample[int(k) - 1] for k, v in verdicts.items() if v == "FALSE" and int(k) <= len(sample)]
        out = {"checked": len(verdicts), "false": len(false), "error_rate": len(false) / max(1, len(verdicts)),
               "false_sentences": false, "error": r.error}
        path.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"[{name}] fact check: {out['false']}/{out['checked']} judged false", flush=True)


def summary(names):
    """All teachers saved so far for this variant, not only the ones run now."""
    suffix = "_examples" if USE_EXAMPLES else ""
    names = [d.name[: len(d.name) - len(suffix)] if suffix else d.name for d in sorted(OUT.iterdir())
             if d.is_dir() and (d / "rounds.json").exists() and d.name != "mock" + suffix
             and (d.name.endswith("_examples") == bool(suffix))]
    rows = []
    for name in names:
        p = _dir(name) / "rounds.json"
        if not p.exists():
            continue
        fc = _dir(name) / "factcheck.json"
        err = json.loads(fc.read_text())["error_rate"] if fc.exists() else None
        for r in json.loads(p.read_text()):
            rows.append({"teacher": _dir(name).name, "round": r["round"], "kept_rate": round(r["kept_rate"], 3),
                         "unique_sentences": r["unique_sentences_all"],
                         "feedback_acc": round(r["feedback_acc"], 3), "hidden_acc": round(r["hidden_acc"], 3),
                         **{k: round(v, 3) for k, v in r["hidden_by_kind"].items()},
                         "fact_error_rate": err, "teacher_minutes": round(r["teacher_seconds"] / 60, 1)})
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(OUT / ("summary_examples.csv" if USE_EXAMPLES else "summary.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
        print("\nteacher round  kept  feedback  HIDDEN")
        for r in rows:
            print(f"{r['teacher']:<7} {r['round']:>5}  {r['kept_rate']:>4.0%}  {r['feedback_acc']:>8.1%}  {r['hidden_acc']:>6.1%}")
        print("\nSaved summary in", OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teachers", default="gpt,qwen,llama")
    ap.add_argument("--rounds", type=int, default=3, help="feedback rounds after round 0")
    ap.add_argument("--confirm", action="store_true", help="retrain best rounds on the original Transformer")
    ap.add_argument("--examples", action="store_true",
                    help="put 10 example sentences in the prompt (results go to teach/stage1/<teacher>_examples)")
    ap.add_argument("--factcheck", action="store_true", help="GPT judges 40 sentences per corpus")
    a = ap.parse_args()
    names = [t.strip() for t in a.teachers.split(",") if t.strip()]
    USE_EXAMPLES = a.examples
    OUT.mkdir(exist_ok=True)
    if not (a.confirm or a.factcheck):
        for n in names:
            if n not in TEACHERS:
                sys.exit(f"Unknown teacher {n!r}; choose from {', '.join(TEACHERS)}")
            try:
                run_teacher(n, a.rounds)
            except SystemExit as e:
                print(f"Skipping {n}: {e}")
    if a.factcheck:
        factcheck([n for n in names if n != "mock"])
    if a.confirm:
        confirm(names)
    summary(names)
