"""Qwen and Llama as app tutors, on this computer's GPU (same loader as the evaluation:
colab_eval.HFModel). One model is kept in GPU memory at a time; switching unloads the
other. Llama needs HF_TOKEN in .env (license accepted on Hugging Face).
"""
import importlib.util
import re
import threading
import time

import llm_clients

REPOS = {k: v["id"] for k, v in llm_clients.LOCAL_MODELS.items()}
_lock = threading.Lock()
_loaded = {"key": None, "model": None}


def available():
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers"))


def _get(model_key):
    import colab_eval as CE
    if _loaded["key"] != model_key:
        if _loaded["model"] is not None:
            _loaded["model"].close()
            _loaded.update(key=None, model=None)
        token = llm_clients._read_dotenv().get("HF_TOKEN") or None
        if model_key.startswith("llama") and not token:
            raise RuntimeError("Llama needs HF_TOKEN in .env (license accepted on Hugging Face).")
        _loaded.update(key=model_key, model=CE.HFModel(REPOS[model_key], token=token))
    return _loaded["model"], CE


def chat(model_key, system, user, temperature=0.2, max_tokens=700):
    start = time.time()
    with _lock:   # one generation at a time on the GPU
        try:
            model, CE = _get(model_key)
            CE.TEMPERATURE = max(float(temperature), 0.05)
            text, n_in, n_out = model.generate([(system, user)], min(int(max_tokens), 1200))[0]
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()   # Qwen3 reasoning
            return llm_clients.Reply(text, model_key, time.time() - start, n_in, n_out)
        except Exception as e:  # noqa: BLE001 - show the problem in the app, don't crash it
            return llm_clients.Reply("", model_key, time.time() - start, error=f"{type(e).__name__}: {e}")
