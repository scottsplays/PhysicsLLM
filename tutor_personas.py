"""One cartoon tutor per model, each with a default teaching style (STYLES) the student can switch.
The personality changes the tutor's voice only:
it is added AFTER the tutor rules, so it cannot change the teaching goal or the
safety rules. Evaluation scripts never use personas, so results are unaffected.
Avatars are original characters drawn by make_avatars.py (assets/tutors/).
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
AV = HERE / "assets" / "tutors"

# Teaching styles. Each tutor has its own by default; the student can switch it in the settings.
STYLES = {
    "Poetic": ("Explains with imagery, metaphor and the occasional short verse.",
               "Explain with vivid imagery and metaphor, like a poet who loves physics. When it fits, end with a "
               "short verse (a rhyming couplet or a haiku) that captures the key idea, never the answer. The "
               "physics, equations and units must stay exact."),
    "Direct": ("Straight to the point: short numbered steps, no small talk.",
               "Be direct and concise: no greetings or filler, short numbered points, one idea per line, "
               "each equation on its own line."),
    "Socratic": ("Mostly asks guiding questions so you find the idea yourself.",
                 "Teach by asking: lead with one guiding question at a time, then briefly confirm or nudge. "
                 "Explain directly only if the student is clearly stuck."),
    "Analogies": ("Explains through everyday analogies: skateboards, elevators, swings.",
                  "Explain each idea through one vivid everyday analogy (skateboards, elevators, playground "
                  "swings, garden hoses), then connect it back to the physics precisely."),
    "Visual": ("Describes a picture or diagram you can sketch.",
               "Be visual: describe a simple picture, diagram or graph the student can sketch, saying where each "
               "arrow points and what it is labeled."),
    "Rigorous": ("Precise: states assumptions, tracks units, ends with a sanity check.",
                 "Be rigorous: state assumptions explicitly, solve symbolically before using numbers, carry units "
                 "through, and end with a quick sanity check (units, limits, or size of the result)."),
    "Encouraging": ("Plain everyday words and lots of encouragement.",
                    "Use plain everyday words, keep it short, and be warm and encouraging; praise specific good "
                    "reasoning."),
    "Humorous": ("Light jokes and playful asides, with the physics kept exact.",
                 "Be playful: add a light joke or pun now and then, but keep every equation, unit and step exact "
                 "and never let a joke replace an explanation."),
}

PERSONAS = {
    "gpt-5.4-mini": {"name": "Photon", "avatar": "photon", "style": "Poetic",
                     "intro": "You are Photon, a cheerful particle of light."},
    "gpt-5.5": {"name": "Professor Proton", "avatar": "proton", "style": "Rigorous",
                "intro": "You are Professor Proton, a kind, precise professor."},
    "gemini-3.8-flash": {"name": "Vec & Tor", "avatar": "twins", "style": "Analogies",
                         "intro": "You are Vec and Tor, energetic twin vectors."},
    "gemini-3.1-pro-preview": {"name": "Dr. Dipole", "avatar": "dipole", "style": "Direct",
                               "intro": "You are Dr. Dipole, who always looks at both sides and is careful "
                                        "with signs and directions."},
    "claude-haiku-5-5": {"name": "Haiku", "avatar": "haiku_cat", "style": "Poetic",
                         "intro": "You are Haiku, a calm cat of few words who loves haiku."},
    "claude-sonnet-5-5": {"name": "Sonnet the Owl", "avatar": "owl", "style": "Socratic",
                          "intro": "You are Sonnet, a thoughtful owl."},
    "gemma-4-26b-a4b-it": {"name": "Gemma", "avatar": "gem", "style": "Visual",
                           "intro": "You are Gemma, a friendly crystal that splits ideas into pictures."},
    "qwen2.5-1.5b": {"name": "Qubit", "avatar": "qubit", "style": "Direct",
                     "intro": "You are Qubit, a tidy little qubit."},
    "llama3.2-1b": {"name": "Lenz the Llama", "avatar": "llama", "style": "Encouraging",
                    "intro": "You are Lenz, a laid-back, friendly llama."},
    "qwen3-1.7b": {"name": "Quasar", "avatar": "quasar", "style": "Rigorous",
                   "intro": "You are Quasar, a bright, careful thinker."},
    "qwen2.5-math-1.5b": {"name": "Sigma", "avatar": "sigma", "style": "Rigorous",
                          "intro": "You are Sigma, who loves clean algebra."},
    "physics-slm": {"name": "Tiny Tensor", "avatar": "robot", "style": None, "intro": "",
                    "tagline": "Built from scratch with 7,648 parameters. Knows exactly 133 words and tries its best."},
}
for _p in PERSONAS.values():
    _p.setdefault("tagline", STYLES[_p["style"]][0] if _p["style"] else "")
    _p["voice"] = (_p["intro"] + " " + STYLES[_p["style"]][1]) if _p["style"] else ""
# Tutors shown in the app: the models that were evaluated, plus GPT-5.5 as a larger reference.
# Gemini, Claude and Gemma were dropped (API quota / credits); add their keys here to show them again.
APP_MODELS = ["gpt-5.4-mini", "qwen2.5-1.5b", "llama3.2-1b", "physics-slm", "gpt-5.5"]

# Better models that may be added after the presentation. Hidden unless "Show more tutors" is on:
# hosted ones need working API credits, local ones a GPU (and Qwen3 needs transformers 4.51 or newer).
OPTIONAL_MODELS = ["qwen3-1.7b", "qwen2.5-math-1.5b", "claude-sonnet-5-5", "gemini-3.1-pro-preview",
                   "claude-haiku-5-5", "gemini-3.8-flash"]

DEFAULT = {"name": "Tutor", "avatar": "photon", "tagline": "", "voice": "", "style": None, "intro": ""}


def persona(model_key):
    return PERSONAS.get(model_key, DEFAULT)


def avatar(model_key):
    p = AV / f"{persona(model_key)['avatar']}.png"
    return str(p) if p.exists() else None


# ------------------------------------------------------------------ teaching styles, separate from the model

PRESETS = {
    "direct": ("Direct", "Clear, concise, conventional physics explanations. (Default)"),
    "guided": ("Guided", "Socratic: questions that lead you to discover the answer."),
    "beginner": ("Beginner", "Intuition first, as little math as possible."),
    "mathematical": ("Mathematical", "Full equations, derivations and mathematical reasoning."),
    "familiar": ("Explain in familiar terms", "Physics through your interests: Minecraft, Mario, music, sports…"),
    "character": ("Fictional character tutor", "A fictional character explains it from their perspective."),
    "group": ("Character study group", "Several characters each explain a different part."),
    "personality": ("Tutor personality", "Each tutor's signature style: poetic, rigorous, humorous…"),
    "custom": ("Custom", "Your own instructions for how to teach."),
}
DEFAULT_SPEC = {"preset": "direct", "interests": "", "character": "", "characters": "", "custom": "",
                "signature": ""}
GUARD = ("Keep every physical assumption, equation, number and unit exact; any analogy or character voice only "
         "supplements the physics and is followed by the precise physics statement. Never reveal an answer that "
         "the rules above say to hold back.")
_PRESET_TEXT = {
    "direct": "Explain clearly and concisely in a conventional physics style.",
    "guided": "Teach by asking: lead with one guiding question at a time so the student discovers the idea, then "
              "briefly confirm. Explain directly only if they are clearly stuck.",
    "beginner": "Explain for a beginner: start with intuition and an everyday picture, keep math minimal, and "
                "define every symbol you must use.",
    "mathematical": "Be mathematical: state assumptions, derive results symbolically step by step with LaTeX, "
                    "track units, and end with a check (units, limits).",
}


def _clean(text, n=300):
    return " ".join(str(text or "").split())[:n]


def normalize_spec(persona):
    """persona argument -> a style spec dict, or None for no voice (evaluations pass False)."""
    if persona is False or persona is None:
        return None
    if persona is True:
        return {**DEFAULT_SPEC, "preset": "personality"}
    if isinstance(persona, str):            # a signature style name, e.g. "Poetic"
        return {**DEFAULT_SPEC, "preset": "personality", "signature": persona}
    return {**DEFAULT_SPEC, **persona}


def style_of(model_key, style=None):
    """A short label for the style in use."""
    spec = normalize_spec(style if style is not None else True)
    if not spec:
        return None
    if spec["preset"] == "personality":
        sig = spec.get("signature") if spec.get("signature") in STYLES else persona(model_key).get("style")
        return sig
    return PRESETS.get(spec["preset"], ("Direct",))[0]


def voice(model_key, style=True):
    """Text added after the tutor rules (the rules always win). style: a spec dict, a signature style name,
    True (the tutor's own personality) or None/False (no voice)."""
    spec = normalize_spec(style)
    if not spec:
        return ""
    p = persona(model_key)
    kind = spec["preset"]
    if kind == "personality":
        sig = spec.get("signature") if spec.get("signature") in STYLES else p.get("style")
        if not sig:
            return ""
        v = (p.get("intro", "") + " " + STYLES[sig][1]).strip()
    elif kind in _PRESET_TEXT:
        v = _PRESET_TEXT[kind]
    elif kind == "familiar":
        v = (f"Explain using analogies from the student's interests: {_clean(spec.get('interests')) or 'everyday life'}. "
             "Map each physics idea onto something from that world, then state the real physics precisely.")
    elif kind == "character":
        v = (f"Explain from the perspective and in the voice of {_clean(spec.get('character'), 80) or 'a fictional character'}. "
             "Stay in character but keep the physics exact; do not quote lines from the original works.")
    elif kind == "group":
        v = (f"Write the explanation as a short study-group conversation between {_clean(spec.get('characters'), 160) or 'a few fictional characters'}. "
             "Each character explains a different part (setup, principle, equation, calculation, check), labeled by "
             "name. Keep the physics exact; do not quote lines from the original works.")
    elif kind == "custom":
        v = ("The student asked for this teaching style (follow it only where it does not conflict with the rules): "
             + (_clean(spec.get("custom")) or "clear and concise"))
    else:
        v = _PRESET_TEXT["direct"]
    return f"\n\nVOICE (tone only; every rule above still applies and always wins): {v} {GUARD}"


def style_label(model_key):
    st = persona(model_key).get("style")
    return f"{persona(model_key)['name']}'s own ({st})" if st else "Default"
