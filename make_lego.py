"""Draws assets/scratch_stack.png: the from-scratch build as a stack of LEGO-style bricks.
    python make_lego.py
"""
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
BRICKS = [  # bottom to top: (file, what it adds, color)
    ("mathematics.py", "the basics: exp, log, ReLU, mean, random", "#4C78A8"),
    ("tensor.py", "Vector &amp; Matrix, built by hand", "#C9971C"),
    ("layer.py + model.py", "layers, weights, backprop: a neural network (Iris)", "#59A14F"),
    ("Transformer.py", "embeddings, attention, layer norm, blocks", "#E15759"),
    ("dataloader.py", "the training loop", "#B07AA1"),
    ("PhysicsSLM", "7,648 parameters: \u201cforce equals mass times acceleration\u201d", "#E07A2F"),
]


def brick(y, w, color, title, sub, x=40):
    studs = "".join(f'<rect x="{x + 22 + i * 62}" y="{y - 12}" width="34" height="14" rx="4" fill="{color}" '
                    f'stroke="#00000022"/>' for i in range(int(w // 62)))
    return (studs + f'<rect x="{x}" y="{y}" width="{w}" height="58" rx="8" fill="{color}" stroke="#00000033" stroke-width="2"/>'
            f'<rect x="{x}" y="{y}" width="{w}" height="12" rx="6" fill="#FFFFFF33"/>'
            f'<text x="{x + 18}" y="{y + 27}" font-family="Georgia, serif" font-size="21" font-weight="bold" fill="#fff">{title}</text>'
            f'<text x="{x + 18}" y="{y + 49}" font-family="Arial" font-size="15" fill="#ffffffee">{sub}</text>')


def svg():
    h = 52 + 76 * len(BRICKS)
    body = ""
    for n, (title, sub, color) in enumerate(BRICKS):
        y = h - 70 - n * 76
        w = 560 - n * 18
        body += brick(y, w, color, title, sub, x=40 + n * 9)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 {h}" width="640" height="{h}">'
            f'<rect width="640" height="{h}" fill="#FFFFFF"/>{body}</svg>')


if __name__ == "__main__":
    out = HERE / "assets" / "scratch_stack.svg"
    out.write_text(svg(), encoding="utf-8")
    subprocess.run(["rsvg-convert", "-w", "1280", str(out), "-o", str(out.with_suffix(".png"))], check=True)
    print("wrote", out.with_suffix(".png"))
