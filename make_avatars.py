"""Draws the chibi tutor avatars (original characters) as SVG + PNG in assets/tutors/.
    python make_avatars.py
"""
import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parent / "assets" / "tutors"


def eyes(cx=128, y=138, dx=30, r=15, color="#1F2A44", sleepy=False):
    if sleepy:
        return (f'<path d="M{cx-dx-12},{y} q12,10 24,0" stroke="{color}" stroke-width="5" fill="none" stroke-linecap="round"/>'
                f'<path d="M{cx+dx-12},{y} q12,10 24,0" stroke="{color}" stroke-width="5" fill="none" stroke-linecap="round"/>')
    out = ""
    for x in (cx - dx, cx + dx):
        out += (f'<ellipse cx="{x}" cy="{y}" rx="{r}" ry="{r*1.15:.0f}" fill="{color}"/>'
                f'<circle cx="{x+5}" cy="{y-7}" r="{r*0.38:.0f}" fill="#fff"/>'
                f'<circle cx="{x-5}" cy="{y+6}" r="{r*0.18:.0f}" fill="#fff" opacity=".8"/>')
    return out


def face(cx=128, y=138, mouth="smile", blush="#FF9AA2", sleepy=False, ink="#1F2A44"):
    m = {"smile": f'<path d="M{cx-10},{y+28} q10,10 20,0" stroke="{ink}" stroke-width="4" fill="none" stroke-linecap="round"/>',
         "open": f'<path d="M{cx-11},{y+25} q11,16 22,0 z" fill="#E4505F"/>',
         "cat": f'<path d="M{cx-12},{y+26} q6,7 12,0 q6,7 12,0" stroke="{ink}" stroke-width="4" fill="none" stroke-linecap="round"/>',
         "o": f'<ellipse cx="{cx}" cy="{y+29}" rx="6" ry="7" fill="{ink}"/>'}[mouth]
    return (eyes(cx, y, sleepy=sleepy, color=ink) + m +
            f'<ellipse cx="{cx-50}" cy="{y+20}" rx="13" ry="8" fill="{blush}" opacity=".55"/>'
            f'<ellipse cx="{cx+50}" cy="{y+20}" rx="13" ry="8" fill="{blush}" opacity=".55"/>')


def svg(body, bg):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" width="256" height="256">'
            f'<circle cx="128" cy="128" r="124" fill="{bg}"/>{body}</svg>')


def photon():          # GPT-5.4 mini: quick, upbeat light particle
    rays = "".join(f'<rect x="124" y="20" width="8" height="26" rx="4" fill="#FFB703" transform="rotate({a} 128 140)"/>'
                   for a in range(0, 360, 45))
    return svg(rays + '<circle cx="128" cy="140" r="78" fill="#FFD166"/>'
               '<path d="M196,92 l-14,20 h12 l-10,20" stroke="#E07A2F" stroke-width="6" fill="none" stroke-linecap="round"/>'
               + face(mouth="open"), "#FFF4D6")


def proton():          # GPT-5.5: rigorous professor proton
    return svg('<circle cx="128" cy="146" r="80" fill="#F08A8A"/>'
               '<text x="128" y="232" font-size="34" font-family="Arial" font-weight="bold" text-anchor="middle" fill="#B23B3B">+</text>'
               '<rect x="70" y="52" width="116" height="18" rx="3" fill="#1F2A44"/>'
               '<polygon points="128,22 200,52 128,74 56,52" fill="#1F2A44"/>'
               '<line x1="190" y1="54" x2="200" y2="92" stroke="#FFB703" stroke-width="4"/><circle cx="200" cy="96" r="6" fill="#FFB703"/>'
               + face(y=142, mouth="smile") +
               '<circle cx="98" cy="142" r="22" fill="none" stroke="#1F2A44" stroke-width="4"/>'
               '<circle cx="158" cy="142" r="22" fill="none" stroke="#1F2A44" stroke-width="4"/>'
               '<line x1="120" y1="142" x2="136" y2="142" stroke="#1F2A44" stroke-width="4"/>', "#FDE7E7")


def twins():           # Gemini Flash: two energetic vector sprites
    def one(cx, color, mouth):
        return (f'<circle cx="{cx}" cy="150" r="52" fill="{color}"/>'
                f'<path d="M{cx},{98} l0,-40 m-12,14 l12,-14 l12,14" stroke="{color}" stroke-width="8" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
                + eyes(cx, 146, dx=18, r=10) +
                {"open": f'<path d="M{cx-8},{168} q8,12 16,0 z" fill="#E4505F"/>',
                 "smile": f'<path d="M{cx-8},{170} q8,8 16,0" stroke="#1F2A44" stroke-width="4" fill="none" stroke-linecap="round"/>'}[mouth] +
                f'<ellipse cx="{cx-30}" cy="164" rx="9" ry="6" fill="#FF9AA2" opacity=".6"/><ellipse cx="{cx+30}" cy="164" rx="9" ry="6" fill="#FF9AA2" opacity=".6"/>')
    return svg(one(84, "#6FC3F7", "open") + one(172, "#8BD8BD", "smile"), "#E6F6FF")


def dipole():          # Gemini Pro: careful two-sided dipole doctor
    return svg('<path d="M128,62 a78,78 0 0 0 0,156 z" fill="#F08A8A"/><path d="M128,62 a78,78 0 0 1 0,156 z" fill="#7FB3F5"/>'
               '<text x="80" y="214" font-size="30" font-family="Arial" font-weight="bold" fill="#B23B3B">+</text>'
               '<text x="166" y="212" font-size="34" font-family="Arial" font-weight="bold" fill="#2F5FA8">–</text>'
               '<path d="M86,70 q42,-44 84,0" stroke="#1F2A44" stroke-width="6" fill="none"/>'
               '<circle cx="86" cy="76" r="9" fill="#1F2A44"/><circle cx="170" cy="76" r="9" fill="#1F2A44"/>'
               + face(y=140, mouth="smile"), "#EEF2FF")


def haiku_cat():       # Claude Haiku: calm, gentle cat who sums up in a few words
    return svg('<path d="M62,112 l8,-58 l40,34 z" fill="#C9B8F5"/><path d="M194,112 l-8,-58 l-40,34 z" fill="#C9B8F5"/>'
               '<path d="M72,100 l4,-30 l20,18 z" fill="#FFC8D6"/><path d="M184,100 l-4,-30 l-20,18 z" fill="#FFC8D6"/>'
               '<circle cx="128" cy="148" r="80" fill="#C9B8F5"/>'
               + face(y=144, mouth="cat", sleepy=True) +
               '<path d="M60,160 l-30,-6 M60,170 l-30,4 M196,160 l30,-6 M196,170 l30,4" stroke="#1F2A44" stroke-width="3" stroke-linecap="round"/>'
               '<path d="M176,52 q14,-14 28,0 q-14,6 -28,0" fill="#8BD8BD"/>', "#F3EEFF")


def owl():             # Claude Sonnet: thoughtful Socratic owl
    return svg('<path d="M58,90 l18,-36 l26,30 z" fill="#B08968"/><path d="M198,90 l-18,-36 l-26,30 z" fill="#B08968"/>'
               '<ellipse cx="128" cy="150" rx="84" ry="82" fill="#B08968"/>'
               '<ellipse cx="128" cy="178" rx="48" ry="46" fill="#E9D8C4"/>'
               '<circle cx="96" cy="132" r="28" fill="#fff"/><circle cx="160" cy="132" r="28" fill="#fff"/>'
               + eyes(128, 134, dx=32, r=14) +
               '<polygon points="128,150 118,164 138,164" fill="#E07A2F"/>'
               '<ellipse cx="74" cy="160" rx="12" ry="7" fill="#FF9AA2" opacity=".55"/><ellipse cx="182" cy="160" rx="12" ry="7" fill="#FF9AA2" opacity=".55"/>'
               '<text x="196" y="66" font-size="40" font-family="Georgia" font-weight="bold" fill="#1F2A44">?</text>', "#FBF3E8")


def gem():             # Gemma: friendly crystal that splits light into colors
    rainbow = "".join(f'<line x1="196" y1="150" x2="250" y2="{120 + i * 14}" stroke="{c}" stroke-width="6"/>'
                      for i, c in enumerate(["#FF6B6B", "#FFB703", "#8BD8BD", "#6FC3F7", "#9D8CF0"]))
    return svg('<line x1="6" y1="150" x2="60" y2="150" stroke="#fff" stroke-width="7"/>' + rainbow +
               '<polygon points="128,40 200,100 176,210 80,210 56,100" fill="#8EE3EF"/>'
               '<polygon points="128,40 160,100 128,210 96,100" fill="#B8F0F7"/>'
               '<polyline points="56,100 200,100" stroke="#5CC4D6" stroke-width="3"/>'
               + face(y=140, mouth="open"), "#E8FBFD")


def robot():           # PhysicsSLM: tiny from-scratch robot with a 133-word vocabulary
    return svg('<line x1="128" y1="58" x2="128" y2="30" stroke="#7A8696" stroke-width="6"/><circle cx="128" cy="26" r="10" fill="#E07A2F"/>'
               '<rect x="52" y="58" width="152" height="140" rx="40" fill="#C8D3E0"/>'
               '<rect x="70" y="92" width="116" height="74" rx="22" fill="#1F2A44"/>'
               + eyes(128, 122, dx=26, r=12, color="#7CF2C0") +
               '<path d="M118,148 q10,8 20,0" stroke="#7CF2C0" stroke-width="4" fill="none" stroke-linecap="round"/>'
               '<rect x="40" y="110" width="14" height="36" rx="6" fill="#9AA8B8"/><rect x="202" y="110" width="14" height="36" rx="6" fill="#9AA8B8"/>'
               '<text x="128" y="188" font-size="18" font-family="Courier New" font-weight="bold" text-anchor="middle" fill="#1F2A44">133 words</text>', "#EEF2F7")


def qubit():           # Qwen: a tidy qubit (Bloch sphere with a state arrow)
    return svg('<circle cx="128" cy="144" r="80" fill="#9FD8F5"/>'
               '<ellipse cx="128" cy="144" rx="80" ry="24" fill="none" stroke="#5AA9D6" stroke-width="4" stroke-dasharray="8 6"/>'
               '<line x1="128" y1="144" x2="176" y2="70" stroke="#E07A2F" stroke-width="7" stroke-linecap="round"/>'
               '<circle cx="176" cy="70" r="11" fill="#E07A2F"/>'
               '<text x="58" y="74" font-size="30" font-family="Georgia" font-weight="bold" fill="#2F5FA8">|ψ⟩</text>'
               + face(y=146, mouth="smile"), "#E8F6FD")


def llama():           # Llama: a laid-back, fluffy llama
    return svg('<ellipse cx="96" cy="52" rx="11" ry="26" fill="#EAD9C2" transform="rotate(-12 96 52)"/>'
               '<ellipse cx="160" cy="52" rx="11" ry="26" fill="#EAD9C2" transform="rotate(12 160 52)"/>'
               '<ellipse cx="128" cy="150" rx="74" ry="84" fill="#F4E7D3"/>'
               '<circle cx="104" cy="76" r="20" fill="#FFFDF8"/><circle cx="128" cy="68" r="22" fill="#FFFDF8"/>'
               '<circle cx="152" cy="76" r="20" fill="#FFFDF8"/>'
               '<ellipse cx="128" cy="190" rx="34" ry="24" fill="#EAD9C2"/>'
               + eyes(128, 140, dx=30, r=13) +
               '<path d="M118,192 q10,9 20,0" stroke="#1F2A44" stroke-width="4" fill="none" stroke-linecap="round"/>'
               '<ellipse cx="74" cy="164" rx="12" ry="7" fill="#FF9AA2" opacity=".55"/>'
               '<ellipse cx="182" cy="164" rx="12" ry="7" fill="#FF9AA2" opacity=".55"/>', "#FBF6EE")


def quasar():          # Qwen3: a bright little quasar with jets, thinks before it speaks
    return svg('<path d="M128,20 L140,90 L116,90 Z" fill="#B9A6FF"/><path d="M128,252 L116,196 L140,196 Z" fill="#B9A6FF"/>'
               '<circle cx="128" cy="144" r="70" fill="#7C6CF0"/>'
               '<ellipse cx="128" cy="176" rx="104" ry="20" fill="none" stroke="#FFB703" stroke-width="6"/>'
               '<circle cx="200" cy="70" r="16" fill="#FFFFFF" stroke="#7C6CF0" stroke-width="3"/>'
               '<circle cx="182" cy="96" r="6" fill="#FFFFFF" stroke="#7C6CF0" stroke-width="2"/>'
               '<text x="200" y="77" font-size="18" font-family="Georgia" font-weight="bold" text-anchor="middle" fill="#7C6CF0">…</text>'
               + face(y=124, mouth="smile", ink="#1F2A44"), "#EFEBFF")


def sigma():           # Qwen2.5-Math: a math-loving sigma character
    return svg('<rect x="54" y="62" width="148" height="160" rx="44" fill="#FFCF7A"/>'
               '<text x="128" y="214" font-size="58" font-family="Georgia" font-weight="bold" text-anchor="middle" fill="#C4621B">Σ</text>'
               '<text x="40" y="70" font-size="26" font-family="Georgia" fill="#2F5FA8">∫</text>'
               '<text x="204" y="66" font-size="24" font-family="Georgia" fill="#2F5FA8">π</text>'
               + face(y=120, mouth="open"), "#FFF6E5")


AVATARS = {"photon": photon, "proton": proton, "twins": twins, "dipole": dipole, "haiku_cat": haiku_cat,
           "owl": owl, "gem": gem, "robot": robot, "qubit": qubit, "llama": llama, "quasar": quasar,
           "sigma": sigma}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in AVATARS.items():
        p = OUT / f"{name}.svg"
        p.write_text(fn(), encoding="utf-8")
        subprocess.run(["rsvg-convert", "-w", "256", "-h", "256", str(p), "-o", str(OUT / f"{name}.png")], check=True)
    print("drew", ", ".join(AVATARS))
