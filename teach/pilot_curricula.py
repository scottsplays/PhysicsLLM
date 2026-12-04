"""Pilot teacher curricula for the "LLMs teach PhysicsSLM" experiment.

Written by a stand-in teacher (Claude, in the build session) from teach/vocab.txt
only, without reading the hidden probes. Three conditions:

  facts     ~120 core statements, cycled to fill the token budget (like v2)
  diverse   the same physics in many phrasings, objects and situations
  wrong     'diverse' with key terms swapped: fluent sentences, false physics

    python teach/pilot_curricula.py facts 0      (condition, seed)
"""
import random
import sys
from pathlib import Path

TEACH = Path(__file__).resolve().parent
sys.path.insert(0, str(TEACH))

OBJ = ["ball", "block", "box", "car", "cart", "sled", "object"]
SURF = ["floor", "ramp", "track"]

CORE = """
force equals mass times acceleration
net force equals mass times acceleration
acceleration equals net force divided by mass
momentum equals mass times velocity
weight equals mass times gravitational acceleration
kinetic energy equals one half mass times speed squared
work equals force times displacement
impulse equals force times time
impulse equals change in momentum
velocity equals displacement divided by time
speed equals distance divided by time
average speed equals total distance divided by time
acceleration equals change in velocity divided by time
force is measured in newtons
weight is measured in newtons
energy is measured in joules
work is measured in joules
mass is measured in kilograms
distance is measured in meters
height is measured in meters
time is measured in seconds
speed is measured in meters per second
velocity is measured in meters per second
acceleration is measured in meters per second squared
velocity includes direction
displacement includes direction
speed does not include direction
distance does not include direction
acceleration describes change in velocity
inertia opposes change in motion
greater mass means greater inertia
zero net force means zero acceleration
constant velocity means zero acceleration
balanced forces produce zero net force
unbalanced forces produce acceleration
unbalanced forces change velocity
the third law means each force acts with an equal and opposite force
gravity pulls an object downward
gravitational acceleration does not change with mass
friction opposes motion
friction converts kinetic energy into thermal energy
potential energy increases with height
gravitational potential energy depends on mass and height
kinetic energy depends on mass and speed
total energy is conserved in an isolated system
mechanical energy remains constant when friction is zero
total momentum is conserved in an isolated system
positive work increases kinetic energy
negative work decreases kinetic energy
if net force doubles acceleration doubles
if mass doubles acceleration becomes half
if mass doubles momentum doubles
if velocity doubles momentum doubles
if speed doubles kinetic energy becomes four times greater
if height doubles potential energy doubles
if mass doubles weight doubles
"""

def core():
    return [" ".join(l.split()) for l in CORE.strip().splitlines() if l.strip()]


def facts():
    out = core()
    for o in OBJ:
        out += [f"the {o} accelerates when net force acts",
                f"gravity pulls the {o} downward",
                f"the momentum of the {o} equals mass times velocity",
                f"the kinetic energy of the {o} depends on mass and speed"]
    for o in OBJ[:4]:
        for s in SURF:
            out.append(f"friction opposes the motion of the {o} on the {s}")
    return out


def diverse(seed=0):
    rng = random.Random(seed)
    out = core()
    for o in OBJ:
        out += [
            f"the {o} accelerates when net force acts on the {o}",
            f"a larger net force on the {o} produces a greater acceleration",
            f"when the net force on the {o} is zero the {o} moves with constant velocity",
            f"when the {o} moves with constant velocity the net force is zero",
            f"the net force on the {o} equals mass times acceleration",
            f"the acceleration of the {o} equals net force divided by mass",
            f"the momentum of the {o} increases when velocity increases",
            f"the momentum of the {o} equals mass times velocity",
            f"the weight of the {o} equals mass times gravitational acceleration",
            f"the weight of the {o} is measured in newtons",
            f"the mass of the {o} is measured in kilograms",
            f"the {o} gains potential energy when height increases",
            f"the {o} loses potential energy and gains kinetic energy as the {o} falls",
            f"when the {o} falls gravity does positive work on the {o}",
            f"the kinetic energy of the {o} equals one half mass times speed squared",
            f"if the speed of the {o} doubles the kinetic energy becomes four times greater",
            f"if the mass of the {o} doubles the momentum of the {o} doubles",
            f"if the net force on the {o} doubles the acceleration doubles",
            f"if the mass of the {o} doubles the acceleration becomes half",
            f"an impulse on the {o} changes the momentum of the {o}",
            f"the impulse on the {o} equals force times time",
            f"the work on the {o} equals force times displacement",
            f"positive work on the {o} increases the kinetic energy of the {o}",
            f"negative work on the {o} decreases the kinetic energy of the {o}",
            f"greater mass means greater inertia for the {o}",
            f"the force of gravity on the {o} equals the weight of the {o}",
        ]
        for s in SURF:
            out += [f"friction opposes the motion of the {o} on the {s}",
                    f"friction slows the {o} on the {s}",
                    f"friction on the {s} converts kinetic energy of the {o} into thermal energy",
                    f"with zero friction the {o} on the {s} moves with constant velocity"]
    rng.shuffle(out)
    return out


# Fluent but false: swap terms consistently.
SWAPS = {"acceleration": "velocity", "velocity": "acceleration", "newtons": "joules",
         "joules": "newtons", "increases": "decreases", "decreases": "increases",
         "gains": "loses", "loses": "gains", "opposes": "causes", "half": "four",
         "four": "half", "downward": "along", "conserved": "not"}

def wrong(seed=0):
    out = []
    for s in diverse(seed):
        out.append(" ".join(SWAPS.get(w, w) for w in s.split()))
    return out


def build(name, seed=0, budget=15000):
    base = {"facts": facts, "diverse": lambda: diverse(seed), "wrong": lambda: wrong(seed)}[name]()
    rng = random.Random(seed)
    out, n = [], 0
    while n < budget:
        batch = base[:]
        rng.shuffle(batch)
        for s in batch:
            out.append(s); n += len(s.split()) + 1
    return " <eos> ".join(out)


if __name__ == "__main__":
    import teach_slm
    name, seed = sys.argv[1], int(sys.argv[2])
    teach_slm.run(f"pilot_{name}", build(name, seed), steps=3000, seed=seed)
