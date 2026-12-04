"""Video resources per topic for the Study page.

Every link here was taken from the source sites (not written by a model), so none
are invented: Flipping Physics' AP Physics C review videos (one page per topic, each
with the video), their YouTube playlists, and MIT OpenCourseWare lecture courses.
For a student's own wording, youtube_search() builds a YouTube search link.
Checked December 2026; sources: https://www.flippingphysics.com/ap-physics-C-review.html
"""
from urllib.parse import quote_plus

FP = "https://www.flippingphysics.com/"
VIDEOS = {
    "Kinematics": [("Kinematics review", FP + "apc-kinematics-review.html"),
                   ("Integrals in kinematics", FP + "apc-integrals-kinematics-review.html")],
    "Dynamics": [("Dynamics review", FP + "apc-dynamics-review.html")],
    "Work and Energy": [("Work, energy and power review", FP + "apc-work-energy-power-review.html")],
    "Center of Mass and Momentum": [("Momentum, impulse and center of mass review", FP + "apc-momentum-impulse-review.html")],
    "Rotation": [("Rotational kinematics review", FP + "apc-rotational-kinematics-review.html"),
                 ("Rotational dynamics, part 1", FP + "apc-rotational-dynamics-1-review.html"),
                 ("Rotational dynamics, part 2", FP + "apc-rotational-dynamics-2-review.html"),
                 ("Rotational vs. linear", FP + "apc-rotational-vs-linear-review.html")],
    "Gravitation": [("Universal gravitation review", FP + "apc-universal-gravitation-review.html")],
    "Oscillations": [("Simple harmonic motion review", FP + "apc-simple-harmonic-motion-review.html")],
    "Electrostatics": [("Electric charges and electric fields", FP + "apcem-electric-charges-electric-fields.html"),
                       ("Continuous charge distributions", FP + "apcem-continuous-charge-distributions.html"),
                       ("Electric flux and Gauss's law", FP + "apcem-electric-flux-gauss-law.html"),
                       ("Electric potential", FP + "apcem-electric-potential.html"),
                       ("Conductors in electrostatic equilibrium", FP + "apcem-conductors-electrostatic-equilibrium.html"),
                       ("Capacitors", FP + "apcem-capacitors.html")],
    "Circuits": [("Current, resistance and simple circuits", FP + "apcem-current-resistance-simple-circuits.html"),
                 ("Series and parallel circuits", FP + "apcem-series-parallel-circuits.html"),
                 ("Kirchhoff's rules", FP + "kirchhoff.html"),
                 ("RC circuits", FP + "apcem-rc-circuits.html"),
                 ("LR circuits", FP + "apcem-lr-circuits.html"),
                 ("LC circuits", FP + "apcem-lc-circuits.html")],
    "Magnetism": [("Magnetic fields", FP + "apcem-magnetic-fields.html"),
                  ("Biot-Savart and Ampère's law", FP + "apcem-biot-savart-ampere.html"),
                  ("Electromagnetic induction", FP + "apcem-electromagnetic-induction.html"),
                  ("Induced forces", FP + "apcem-induced-forces.html"),
                  ("Inductance", FP + "apcem-inductance.html")],
}
MECHANICS = {"Kinematics", "Dynamics", "Work and Energy", "Center of Mass and Momentum", "Rotation",
             "Gravitation", "Oscillations"}
COURSES = {
    "Mechanics": [("Flipping Physics: all AP Physics C Mechanics reviews (YouTube playlist)",
                   "https://www.youtube.com/playlist?list=PLPyapQSxH6mb0S-Mr97pCB_LF2rZbyZ8L"),
                  ("MIT OpenCourseWare 8.01SC Classical Mechanics (full lectures)",
                   "https://ocw.mit.edu/courses/8-01sc-classical-mechanics-fall-2016/")],
    "E&M": [("Flipping Physics: all AP Physics C E&M reviews (YouTube playlist)",
             "https://www.youtube.com/playlist?list=PLPyapQSxH6mbGfGEK7fq0t02Cg-wT16y_"),
            ("MIT OpenCourseWare 8.02 Electricity and Magnetism (full lectures)",
             "https://ocw.mit.edu/courses/8-02-physics-ii-electricity-and-magnetism-spring-2019/")],
}


def youtube_search(query):
    return "https://www.youtube.com/results?search_query=" + quote_plus(f"{query} AP Physics C")


def for_skills(skills):
    """Topic videos for the given skills, then the matching full courses."""
    out, seen = [], set()
    for s in skills:
        for title, url in VIDEOS.get(s, []):
            if url not in seen:
                out.append((s, title, url)); seen.add(url)
    for part in dict.fromkeys("Mechanics" if s in MECHANICS else "E&M" for s in skills if s in VIDEOS):
        for title, url in COURSES[part]:
            out.append((part, title, url))
    return out
