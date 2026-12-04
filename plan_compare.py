"""Do different LLMs break the same physics problem into steps differently, and do they solve it?

Each model gets the same workbook multiple-choice problems and the same planning prompt the Study page
uses, WITHOUT the answer key, and writes a step-by-step plan plus its final pick. We compare:
  - valid plans        could the app use the plan at all (readable JSON, at least 2 usable steps)
  - accuracy           final pick matches the workbook key (Wilson 95% CI)
  - steps per problem  and the mix of step types (number / choice / formula)
  - hint leaks         hints that state their own step's answer (bad for tutoring)
  - fixes needed       things the app had to repair in the plan
  - agreement          how often two models pick the same option
Image-capable models also see the printed problem (with its figure); Qwen and Llama get the text only.

    python plan_compare.py                       # default models, 24 problems
    python plan_compare.py --models gpt-5.4-mini claude-sonnet-5-5 --n 30
    python plan_compare.py --summary             # only recompute the summary from saved plans

Saved plans go to evaluation/plan_compare/<model>/<problem>.json (a rerun skips them), the summary to
evaluation/plan_compare/summary.json and results.csv. Plans here never touch the app's own step cache.
"""
import argparse
import csv
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import llm_clients as L
import llm_vision
import study_engine as E

HERE = Path(__file__).resolve().parent
OUT = HERE / "evaluation" / "plan_compare"
DEFAULT_MODELS = ["gpt-5.4-mini", "gpt-5.5", "claude-sonnet-5-5", "gemini-3.1-pro-preview",
                  "qwen2.5-1.5b", "llama3.2-1b"]


def wilson(k, n, z=1.96):
    if not n:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0.0, c - h), min(1.0, c + h)


def sample(bank, n, seed=259):
    """n workbook problems with a key and written-out options, spread evenly over the chapters."""
    pool = [p for p in bank if p["source"].startswith("AP") and p.get("key") and len(p.get("options") or {}) >= 4
            and not p.get("garbled")]
    rng = random.Random(seed)
    by_skill = {}
    for p in sorted(pool, key=lambda p: p["id"]):
        by_skill.setdefault(p["skill"], []).append(p)
    for v in by_skill.values():
        rng.shuffle(v)
    picked = []
    while len(picked) < n and any(by_skill.values()):
        for sk in sorted(by_skill):
            if by_skill[sk] and len(picked) < n:
                picked.append(by_skill[sk].pop())
    return picked


class Timed:
    """A chat function that remembers the last reply (time, tokens, raw text, error)."""
    def __init__(self, model):
        self.model, self.last = model, None
        self.vision = llm_vision.supports_vision(model)

    def __call__(self, model, system, user, image=None, mime="image/png", temperature=0.2, max_tokens=2500,
                 want_json=False, reasoning=None, **kw):
        if self.vision:
            r = llm_vision.chat(model, system, user, image=image, mime=mime, temperature=temperature,
                                max_tokens=max_tokens, want_json=want_json, reasoning=reasoning)
        else:   # local and other text-only models: no image, and a short reply limit
            r = L.chat(model, system, user + "\n\nReply with the JSON object only.", temperature, max_tokens)
        self.last = r
        return r


def plan_one(p, model):
    chat = Timed(model)
    q = {**p, "key": None}                        # never show the key
    image, mime = (E._load_image(p) if chat.vision else (None, None))
    if not chat.vision:
        q = {**q, "image": None, "image_bytes": None}
    t0 = time.time()
    plan, issues = E._plan_once(q, model, chat, image, mime)
    r = chat.last
    rec = {"id": p["id"], "model": model, "skill": p["skill"], "key": p["key"], "vision": chat.vision,
           "seconds": round(time.time() - t0, 1), "tokens_out": getattr(r, "output_tokens", 0) or 0,
           "tokens_in": getattr(r, "input_tokens", 0) or 0,
           "error": (getattr(r, "error", "") or "") if plan is None else "", "issues": issues,
           "raw": (getattr(r, "text", "") or "")[:4000] if plan is None else "", "plan": plan}
    return rec


# ------------------------------------------------------------------ scoring

def _numbers(text):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?", str(text).replace("×10^", "e"))]


def leaks(step):
    """Number of hints that state the step's own answer."""
    n = 0
    for h in step["hints"]:
        if step["answer_type"] == "number":
            a = float(step["answer"])
            n += any(abs(x - a) <= 0.02 * max(abs(a), 1e-12) for x in _numbers(h)) and a not in (0, 1, 2)
        else:
            ans = re.sub(r"[\s$\\{}]", "", str(step["answer"])).lower()
            n += len(ans) >= 3 and ans in re.sub(r"[\s$\\{}]", "", h).lower()
    return n


def score(rec):
    plan = rec["plan"]
    out = {"id": rec["id"], "model": rec["model"], "skill": rec["skill"], "key": rec["key"],
           "valid": bool(plan and len(plan["steps"]) >= 2), "seconds": rec["seconds"],
           "tokens_out": rec["tokens_out"], "tokens_in": rec.get("tokens_in", 0), "fixes": len(rec.get("issues") or []) if plan else 0}
    if not plan:   # no usable plan; the model may still have named an option in its reply
        raw = rec.get("raw") or ""
        m = re.search(r'"final_choice"\s*:\s*"\(?([A-E])', raw)
        pick = m.group(1) if m else L.parse_choice(raw)
        return {**out, "pick": pick, "correct": bool(pick) and pick == rec["key"], "steps": 0, "number": 0, "choice": 0, "short": 0,
                "hint_leaks": 0, "words_per_step": 0, "equations": 0}
    steps = plan["steps"]
    types = Counter(s["answer_type"] for s in steps)
    pick = str(plan.get("final_choice") or "").strip("() .").upper()[:1]
    return {**out, "pick": pick, "correct": pick == rec["key"], "steps": len(steps),
            "number": types["number"], "choice": types["choice"], "short": types["short"],
            "hint_leaks": sum(leaks(s) for s in steps),
            "words_per_step": round(sum(len(s["prompt"].split()) for s in steps) / len(steps), 1),
            "equations": len(plan.get("equations") or [])}


PRICES = HERE / "model_prices.json"   # optional: {"model": [usd per 1M input tokens, usd per 1M output tokens]}


def _cost(model, tin, tout):
    """US$ per plan from the price table you fill in (from the providers' pricing pages); None without it.
    Runs before input tokens were recorded only count output tokens."""
    try:
        prices = json.loads(PRICES.read_text(encoding="utf-8")) if PRICES.exists() else {}
    except ValueError:
        prices = {}
    if model not in prices:
        return None
    pin, pout = prices[model]
    return round((tin * pin + tout * pout) / 1e6, 5)


def summarize(rows, models):
    summary = {"models": [], "agreement": {}, "problems": sorted({r["id"] for r in rows})}
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        if not rs:
            continue
        ok = [r for r in rs if r["valid"]]
        k = sum(r["correct"] for r in rs)
        lo, hi = wilson(k, len(rs))
        steps = sum(r["steps"] for r in ok)
        summary["models"].append({
            "model": m, "label": L.ALL_MODELS[m]["label"], "n": len(rs), "valid": len(ok),
            "correct": k, "accuracy": round(k / len(rs), 3), "ci": [round(lo, 3), round(hi, 3)],
            "avg_steps": round(steps / len(ok), 2) if ok else 0,
            "types": {t: sum(r[t] for r in ok) for t in ("number", "choice", "short")},
            "leak_rate": round(sum(r["hint_leaks"] for r in ok) / max(1, 3 * steps), 3),
            "fixes_per_plan": round(sum(r["fixes"] for r in ok) / max(1, len(ok)), 2),
            "words_per_step": round(sum(r["words_per_step"] for r in ok) / max(1, len(ok)), 1),
            "seconds": round(sum(r["seconds"] for r in rs) / len(rs), 1),
            "tokens_out": round(sum(r["tokens_out"] for r in rs) / len(rs)),
            "tokens_in": round(sum(r["tokens_in"] for r in rs) / len(rs)),
            "cost_per_plan": _cost(m, sum(r["tokens_in"] for r in rs) / len(rs),
                                   sum(r["tokens_out"] for r in rs) / len(rs)),
            "vision": llm_vision.supports_vision(m)})
    picks = {(r["model"], r["id"]): r["pick"] for r in rows if r["pick"]}
    for a in models:
        for b in models:
            both = [i for i in summary["problems"] if (a, i) in picks and (b, i) in picks]
            if both and a < b:
                same = sum(picks[(a, i)] == picks[(b, i)] for i in both)
                summary["agreement"][f"{a}|{b}"] = [same, len(both)]
    return summary


def write_summary(models):
    rows = []
    for m in models:
        for f in sorted((OUT / m).glob("*.json")) if (OUT / m).exists() else []:
            rows.append(score(json.loads(f.read_text(encoding="utf-8"))))
    if not rows:
        print("No saved plans yet.")
        return None
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows, models)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"\n{'model':26s} {'valid':>7s} {'correct':>9s} {'95% CI':>13s} {'steps':>6s} {'leaks':>6s} {'s/plan':>7s}")
    for s in summary["models"]:
        print(f"{s['model']:26s} {s['valid']:>3d}/{s['n']:<3d} {s['correct']:>4d}/{s['n']:<4d} "
              f"{s['ci'][0]:.2f}-{s['ci'][1]:.2f}   {s['avg_steps']:>5.1f} {s['leak_rate']:>6.1%} {s['seconds']:>7.1f}")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--n", type=int, default=24, help="number of workbook problems")
    ap.add_argument("--seed", type=int, default=259)
    ap.add_argument("--summary", action="store_true", help="only rebuild the summary from saved plans")
    a = ap.parse_args(argv)
    models = [m for m in a.models if m in L.ALL_MODELS]
    if not a.summary:
        problems = sample(E.load_bank(), a.n, a.seed)
        if not problems:
            sys.exit("No workbook problems found (evaluation/apc/mcq_apc.csv).")
        print(f"{len(problems)} problems x {len(models)} models")
        for m in models:
            if not L.has_key(L.ALL_MODELS[m]["provider"]):
                print(f"skip {m}: no key / no GPU libraries")
                continue
            (OUT / m).mkdir(parents=True, exist_ok=True)
            for i, p in enumerate(problems, 1):
                path = OUT / m / f"{p['id']}.json"
                if path.exists():
                    continue
                rec = plan_one(p, m)
                path.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
                s = score(rec)
                print(f"{m:24s} {i:>3d}/{len(problems)} {p['id']:>10s}  "
                      + (f"{s['steps']} steps, picked {s['pick'] or '?'} (key {p['key']})" if s["valid"]
                         else f"no plan: {rec['error'][:80] or '; '.join(rec['issues'])[:80]}"), flush=True)
    # summarize every model that has saved plans, so models can be run in separate batches
    done = [m for m in DEFAULT_MODELS + sorted(L.ALL_MODELS) if (OUT / m).is_dir() and any((OUT / m).glob("*.json"))]
    order = list(dict.fromkeys(DEFAULT_MODELS + sorted(L.ALL_MODELS)))
    write_summary([m for m in order if m in set(models + done)])


if __name__ == "__main__":
    main()
