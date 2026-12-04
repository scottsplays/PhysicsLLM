"""Check which AI models this computer can use. Prints OK or the error for each (never the keys).

    .venv\\Scripts\\python.exe check_models.py

(check_keys.py only lists the models each key can see; this sends each one a tiny real request,
so it also catches missing credits.)
"""
import llm_clients as L

CLOUD = ["gpt-5.4-mini", "gpt-5.5", "gemini-3.8-flash", "gemini-3.1-pro-preview", "gemma-4-26b-a4b-it",
         "claude-haiku-5-5", "claude-sonnet-5-5"]

for key in CLOUD:
    spec = L.ALL_MODELS[key]
    if not L.has_key(spec["provider"]):
        print(f"{key:26s} no key  (add {' or '.join(L.KEY_NAMES[spec['provider']])} to .env)")
        continue
    r = L.chat(key, "Reply with the single word: ok", "ok?", max_tokens=200, retries=0)
    print(f"{key:26s} " + ("OK" if r.text and not r.error else f"FAILED: {(r.error or 'empty reply')[:150]}"))

import local_models
print(f"{'qwen / llama (local GPU)':26s} " + ("torch + transformers found" if local_models.available()
                                            else "needs torch and transformers"))
print(f"{'HF_TOKEN (for Llama)':26s} " + ("found" if L._read_dotenv().get("HF_TOKEN") else "missing"))
