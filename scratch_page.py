"""Streamlit page: the from-scratch story, from a neural network to PhysicsSLM.

Numbers are the recorded run (physics_slm_run.json, README.md) and the teaching
experiment (teach/). The live demo uses slm_adapter (never imports dataloader.py).
"""
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent

STEPS = [
    (":material/calculate:", "The basics, by hand", "mathematics.py · tensor.py",
     "No NumPy, no PyTorch: a `Vector` and `Matrix` class written from scratch, with dot products, matrix "
     "multiplication, softmax and the math functions (exp, log, ReLU) everything else is built on."),
    (":material/hub:", "A neural network that learns", "layer.py · model.py · backprop_inspector.py",
     "Layers, weights and backpropagation, trained on Iris, Wine and Moons. The backprop inspector shows the "
     "gradients flowing backwards. This is where the idea of building a language model started."),
    (":material/psychology:", "Attention and the Transformer", "Transformer.py",
     "Token and position embeddings, single- and multi-head attention with a causal mask, layer norm, "
     "residual connections, feed-forward layers and cross-entropy loss: a decoder-only Transformer, "
     "every forward and backward pass written by hand."),
    (":material/model_training:", "Training it", "dataloader.py · physics_slm_core.py",
     "A 32-word physics corpus, 3 blocks, 4 heads, 16-token context. In 4 minutes 52 seconds of pure-Python "
     "training the loss falls from 3.91 to 1.28 on held-out text (random guessing is 3.47)."),
]


def _moment():
    st.markdown("### :material/bolt: The moment it worked")
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.markdown("Given the start of a sentence, the model I built picks the next words itself:")
        st.markdown(
            '<div style="font-family: Georgia, serif; font-size: 1.9rem; line-height: 1.5; padding: .8rem 1.1rem; '
            'border-radius: 16px; background: #FFFFFFEE; border: 2px solid #E07A2F55;">'
            '<span style="color:#7A8696">force equals</span> '
            '<b style="color:#E07A2F">mass times acceleration</b></div>', unsafe_allow_html=True)
        st.caption("Greedy decoding, recorded run. Nobody wrote that rule into the model: it learned Newton's "
                   "second law as a pattern from its 32-word corpus.")
        try:
            import slm_adapter
            words = " ".join(slm_adapter.vocabulary())
            prompt = st.text_input("Try it: start a sentence with words it knows", "force equals",
                                   key="scratch_prompt", help="Its whole vocabulary: " + words)
            if prompt.strip():
                out = slm_adapter.answer(prompt, n_new=6)
                if out.get("prompt_used"):
                    st.markdown(f"**PhysicsSLM:** {out['text']}")
                    skipped = [w for w in slm_adapter.words_of(prompt) if w not in out.get("known", [])]
                    if skipped:
                        st.caption("Words it doesn't know (skipped): " + ", ".join(skipped))
                else:
                    st.caption(out["text"])
        except Exception as e:  # noqa: BLE001 - the recorded run may be missing on a fresh clone
            st.caption(f"(Live demo unavailable: {e})")
    with c2:
        vel = HERE / "Velocity.png"
        if vel.exists():
            st.image(str(vel), width="stretch", caption="From the PhysicsSLM app.")


def page():
    st.title("Built from scratch")
    st.markdown("Before calling any LLM API, I built a language model myself, one piece at a time, the way you'd "
                "build a LEGO model: each brick written and tested before the next one went on top.")
    c1, c2 = st.columns([5, 4], gap="large")
    with c1:
        for icon, title, files, text in STEPS:
            with st.container(border=True):
                st.markdown(f"#### {icon} {title}")
                st.caption(files)
                st.markdown(text)
    with c2:
        img = HERE / "assets" / "scratch_stack.png"
        if img.exists():
            st.image(str(img), width="stretch")
        iris = HERE / "assets" / "iris_loss_curve.png"
        if iris.exists():
            st.image(str(iris), width="stretch", caption="The first network learning Iris.")
    _moment()
    st.markdown("### :material/school: What came next")
    a, b, c = st.columns(3)
    a.metric("Parameters, all hand-written", "7,648")
    b.metric("Held-out loss (guessing = 3.47)", "1.28", "-2.63 from the start", delta_color="inverse")
    c.metric("Taught by GPT-5.4 mini (hidden test)", "86%", "same as my own corpus", delta_color="off")
    st.markdown(
        "- **Small model, honest limits:** it continues sentences in its vocabulary. It can't answer questions "
        "or do arithmetic, which is exactly why the tutor uses large models, and why this one is the baseline.\n"
        "- **Then the roles flipped:** GPT, Qwen and Llama wrote training text for it. With a few rounds of "
        "feedback GPT taught it as well as my hand-written corpus; see **Teaching my Transformer**.\n"
        "- **What I'd improve:** zero-mean starting weights, the Adam optimizer and mini-batches. A NumPy copy "
        "with those fixes (same architecture) scored 84–88% instead of 67–71% on the same hidden test.")
    st.caption("The original four files (mathematics.py, tensor.py, Transformer.py, dataloader.py) are unchanged; "
               "the PhysicsSLM lab page has the training app.")
