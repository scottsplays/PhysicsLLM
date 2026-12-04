"""Results of the "LLMs teach PhysicsSLM" experiment, read from teach/ and improved/.

Used by teach_page.py; kept free of Streamlit so it can be tested.
"""
import csv
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE1 = HERE / "teach" / "stage1"
RESULTS = HERE / "teach" / "results"
IMPROVED = HERE / "improved"

LABELS = {"gpt": "GPT-5.4 mini", "qwen": "Qwen 2.5 1.5B", "llama": "Llama 3.2 1B",
          "qwen_examples": "Qwen 2.5 1.5B + examples", "llama_examples": "Llama 3.2 1B + examples"}
CHANCE = 0.29  # average 1/len(options) over the hidden probes


def teachers():
    """{folder: [round records]} for every teacher run saved so far."""
    out = {}
    if not STAGE1.exists():
        return out
    for d in sorted(STAGE1.iterdir()):
        p = d / "rounds.json"
        if d.is_dir() and p.exists() and not d.name.startswith("mock"):
            out[d.name] = json.loads(p.read_text(encoding="utf-8"))
    return out


def rounds_table(data):
    """One row per teacher per round."""
    rows = []
    for name, recs in data.items():
        fc = factcheck(name)
        for r in recs:
            usable = r["unique_sentences_all"] > 0
            rows.append({"teacher": LABELS.get(name, name), "key": name, "round": r["round"],
                         "hidden": r["hidden_acc"] if usable else None,
                         "feedback": r["feedback_acc"] if usable else None,
                         "kept_rate": r["kept_rate"], "unique": r["unique_sentences_all"],
                         "missed": len(r["missed"]), "minutes": r["teacher_seconds"] / 60,
                         "fact_error": fc["error_rate"] if fc else None,
                         **{k: v for k, v in r.get("hidden_by_kind", {}).items()}})
    return rows


def best_by_feedback(recs):
    """The round a teacher would pick without seeing the hidden probes."""
    usable = [r for r in recs if r["unique_sentences_all"] > 0]
    return max(usable, key=lambda r: (r["feedback_acc"], -r["round"])) if usable else None


def factcheck(name):
    p = STAGE1 / name / "factcheck.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def samples(recs, n=8, seed=0):
    """Example sentences: from the first round and from the last round's additions."""
    if not recs:
        return [], []
    first = recs[0]["kept_sentences_all"]
    last_all = recs[-1]["kept_sentences_all"]
    prev = recs[-2]["kept_sentences_all"] if len(recs) > 1 else []
    added = last_all[len(prev):]
    rng = random.Random(seed)
    pick = lambda xs: rng.sample(sorted(set(xs)), min(n, len(set(xs))))
    return pick(first), pick(added)


def raw_excerpt(name, rnd=0, chars=900):
    p = STAGE1 / name / f"round{rnd}_raw.txt"
    return p.read_text(encoding="utf-8")[:chars] if p.exists() else ""


def student_compare():
    """{corpus: {setting: [acc per seed]}} from improved/student_compare.json."""
    p = IMPROVED / "student_compare.json"
    if not p.exists():
        return {}
    out = {}
    for r in json.loads(p.read_text(encoding="utf-8")):
        out.setdefault(r["corpus"], {}).setdefault(r["setting"], []).append(r["choice_acc"])
    return out


def stage0():
    """Hand-written vs shuffled corpus on the original Transformer: probe accuracy by step."""
    out = {}
    for name in ("v2", "shuffled"):
        for f in sorted(RESULTS.glob(f"{name}_seed*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            out.setdefault(name, []).append([(c["step"], c["choice_acc"]) for c in d["curve"]])
    return out


def confirm_runs():
    """Teacher corpora retrained on the original Transformer (stage1_<teacher>_r<k>_seed0.json)."""
    out = []
    for f in sorted(RESULTS.glob("stage1_*_seed*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        out.append({"name": d["name"], "acc": d["curve"][-1]["choice_acc"],
                    "minutes": d["seconds"] / 60})
    return out


def handwritten_sentences():
    p = HERE / "physicsslm_v2_train.txt"
    if not p.exists():
        return []
    return [" ".join(s.split()) for s in p.read_text(encoding="utf-8").split("<eos>") if s.strip()]
