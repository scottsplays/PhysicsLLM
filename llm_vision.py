"""Image input and JSON replies for the hosted models.

Adds to llm_clients without changing it: the same keys, the same urllib POST,
the same Reply. Used by the Study page to read a photo of a problem, to plan
a step-by-step solution, and to check a student's answer.
"""

import base64
import json
import re
import time

import llm_clients as L

VISION_PROVIDERS = ("openai", "gemini", "anthropic")


def supports_vision(model_key):
    spec = L.ALL_MODELS.get(model_key, {})
    return spec.get("provider") in VISION_PROVIDERS and not spec.get("id", "").startswith("gemma")


def _attach(provider, payload, image, mime):
    b64 = base64.b64encode(image).decode()
    if provider == "openai":
        msg = payload["messages"][-1]
        msg["content"] = [{"type": "text", "text": msg["content"]},
                          {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}]
    elif provider == "gemini":
        payload["contents"][0]["parts"].append({"inline_data": {"mime_type": mime, "data": b64}})
    elif provider == "anthropic":
        msg = payload["messages"][-1]
        msg["content"] = [{"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}},
                          {"type": "text", "text": msg["content"]}]


def chat(model_key, system, user, image=None, mime="image/png", temperature=0.2,
         max_tokens=2500, want_json=False, retries=2, reasoning=None):
    """Like llm_clients.chat, plus an optional image and JSON mode."""
    spec = L.ALL_MODELS[model_key]
    provider = spec["provider"]
    key = L.get_key(provider)
    if not key:
        return L.Reply("", model_key, 0.0, error=f"No API key for {provider}.")
    build, parse = L.BUILDERS[provider]
    payload, (url, headers) = build(spec["id"], system, user, temperature, max_tokens, key)
    if image is not None:
        _attach(provider, payload, image, mime)
    if reasoning and provider == "openai":
        payload["reasoning_effort"] = reasoning      # "low" (default in llm_clients), "medium", "high"
    if want_json and provider == "openai":
        payload["response_format"] = {"type": "json_object"}
    if want_json and provider == "gemini":
        payload["generationConfig"]["responseMimeType"] = "application/json"
    dropped, attempt, start = [], 0, time.time()
    while True:
        try:
            data = L._post(url, headers, payload)
            text, tin, tout = parse(data)
            return L.Reply(text.strip(), model_key, time.time() - start, tin, tout, tuple(dropped))
        except L.APIError as e:
            if e.status == 400:
                for name in L.OPTIONAL[provider] + ["response_format", "responseMimeType"]:
                    if L._mentions(e.body, name) and (_drop_extra(payload, name) or L._drop(payload, name)):
                        dropped.append(name)
                        break
                else:
                    return L.Reply("", model_key, time.time() - start, error=str(e))
                continue
            if e.status in (429, 500, 502, 503, 529) and attempt < retries:
                attempt += 1
                time.sleep(10 * attempt)
                continue
            return L.Reply("", model_key, time.time() - start, error=str(e))
        except Exception as e:  # noqa: BLE001 - network errors
            if attempt < retries:
                attempt += 1
                time.sleep(5)
                continue
            return L.Reply("", model_key, time.time() - start, error=f"{type(e).__name__}: {e}")


def _drop_extra(payload, name):
    if name == "response_format" and "response_format" in payload:
        payload.pop("response_format")
        return True
    if name == "responseMimeType" and "responseMimeType" in payload.get("generationConfig", {}):
        payload["generationConfig"].pop("responseMimeType")
        return True
    return False


def parse_json(text):
    """The first JSON object in a reply (tolerates ```json fences and chatter)."""
    if not text:
        return None
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    start = t.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(t)):
            depth += {"{": 1, "}": -1}.get(t[i], 0)
            if depth == 0:
                try:
                    return json.loads(t[start:i + 1])
                except json.JSONDecodeError:
                    break
        start = t.find("{", start + 1)
    return None
