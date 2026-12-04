"""Original practice problems with hand-written step plans, plus a placement quiz.

These ship with the app (and to GitHub), so the Study page works with no API
key and no workbook: every step, hint, answer and diagram here was written by
hand and checked. Workbook problems are added on top when
evaluation/apc/mcq_apc.csv exists locally; their step plans are made by an LLM.

g = 9.8 m/s^2, k = 8.99e9 N m^2/C^2 throughout.
"""

SKILLS = ["Kinematics", "Dynamics", "Work and Energy", "Center of Mass and Momentum", "Rotation",
          "Gravitation", "Oscillations", "Electrostatics", "Circuits", "Magnetism"]


def _num(title, prompt, answer, unit, hints, explanation, tol=0.03):
    return {"title": title, "prompt": prompt, "answer_type": "number", "answer": answer, "unit": unit,
            "tolerance": tol, "hints": hints, "explanation": explanation}


def _choice(title, prompt, choices, answer, hints, explanation):
    return {"title": title, "prompt": prompt, "answer_type": "choice", "choices": choices,
            "answer": answer, "hints": hints, "explanation": explanation}


BUILTIN = [
    {
        "id": "B-KIN-01", "title": 'Ball rolling off a table', "givens": [('h', '1.25', 'm', 'table height'), ('v₀', '3.0', 'm/s', 'horizontal speed'), ('g', '9.8', 'm/s²', '')], "sim": {'sim': 'projectile', 'height': 1.25, 'speed': 3.0}, "skill": "Kinematics", "difficulty": 950,
        "text": "A ball rolls off the edge of a 1.25 m high table with a horizontal speed of 3.0 m/s. "
                "How far from the base of the table does it land? (Ignore air resistance.)",
        "diagram": {"template": "projectile", "params": {"height": 1.25, "speed": 3.0}},
        "steps": [
            _choice("Starting vertical speed", "Right as the ball leaves the table, what is its vertical speed?",
                    ["0 m/s", "3.0 m/s", "9.8 m/s", "It depends on the mass"], "0 m/s",
                    ["The ball is moving horizontally as it leaves the table.",
                     "Split the velocity into horizontal and vertical parts.",
                     "Purely horizontal motion has no vertical component."],
                    "The ball leaves horizontally, so its initial vertical velocity is 0. "
                    "Horizontal and vertical motion can then be handled separately."),
            _num("Time in the air", "How long does the ball take to fall 1.25 m?", 0.505, "s",
                 ["Only the vertical motion decides the time.",
                  "With zero starting vertical speed, y = ½ g t².",
                  "Solve t = √(2y / g) with y = 1.25 m."],
                 "y = ½ g t², so t = √(2 × 1.25 / 9.8) = 0.505 s."),
            _num("Horizontal distance", "How far does the ball travel horizontally before landing?", 1.52, "m",
                 ["The horizontal speed stays constant (no air resistance).",
                  "distance = horizontal speed × time.",
                  "Multiply 3.0 m/s by the time from the last step."],
                 "x = v t = 3.0 m/s × 0.505 s = 1.52 m."),
        ],
    },
    {
        "id": "B-KIN-02", "title": 'Cart speeding up', "givens": [('v₀', '0', 'm/s', 'starts from rest'), ('v', '12', 'm/s', 'final speed'), ('t', '4.0', 's', '')], "sim": {'sim': 'vt', 'v_final': 12.0, 'time': 4.0}, "skill": "Kinematics", "difficulty": 900,
        "text": "A cart starts from rest and speeds up uniformly to 12 m/s in 4.0 s. "
                "What is its acceleration, and how far does it travel in those 4.0 s?",
        "diagram": {"template": "graph", "params": {"points": [[0, 0], [4, 12]], "xlabel": "t (s)",
                                                    "ylabel": "v (m/s)", "shade": True}},
        "steps": [
            _num("Acceleration", "What is the cart's acceleration?", 3.0, "m/s²",
                 ["Acceleration is the rate of change of velocity.",
                  "a = Δv / Δt.", "Δv = 12 m/s, Δt = 4.0 s."],
                 "a = (12 − 0) m/s / 4.0 s = 3.0 m/s²."),
            _num("Distance", "How far does the cart travel in the 4.0 s?", 24.0, "m",
                 ["On a velocity–time graph, displacement is the area under the line.",
                  "The area here is a triangle.", "Area = ½ × base × height = ½ × 4.0 s × 12 m/s."],
                 "Δx = ½ × 4.0 s × 12 m/s = 24 m (or ½ a t² = ½ × 3.0 × 16 = 24 m)."),
        ],
    },
    {
        "id": "B-DYN-01", "title": 'Block pulled across the floor', "givens": [('m', '2.0', 'kg', ''), ('F', '10', 'N', 'pull'), ('f', '4.0', 'N', 'friction')], "sim": {'sim': 'push', 'mass': 2.0, 'force': 10.0, 'friction': 4.0}, "skill": "Dynamics", "difficulty": 900,
        "text": "A 2.0 kg block is pulled across a level floor by a 10 N horizontal force. "
                "Friction on the block is 4.0 N. What is the block's acceleration?",
        "diagram": {"template": "free_body", "params": {"forces": [
            {"label": "applied 10 N", "angle": 0, "size": 1.0}, {"label": "friction 4.0 N", "angle": 180, "size": 0.4},
            {"label": "weight", "angle": 270, "size": 0.8}, {"label": "normal", "angle": 90, "size": 0.8}]}},
        "steps": [
            _num("Net force", "What is the net horizontal force on the block?", 6.0, "N",
                 ["Friction points opposite to the pull.",
                  "Add the horizontal forces with signs: forward positive.",
                  "F_net = 10 N − 4.0 N."],
                 "F_net = 10 N − 4.0 N = 6.0 N forward. Weight and normal force cancel vertically."),
            _choice("Principle", "Which law connects the net force to the acceleration?",
                    ["Newton's second law", "Conservation of energy", "Newton's third law", "Hooke's law"],
                    "Newton's second law",
                    ["You know a force and a mass and want an acceleration.",
                     "Which law has F, m and a in it?", "F_net = m a."],
                    "Newton's second law: F_net = m a."),
            _num("Acceleration", "What is the block's acceleration?", 3.0, "m/s²",
                 ["Rearrange F_net = m a.", "a = F_net / m.", "Divide 6.0 N by 2.0 kg."],
                 "a = 6.0 N / 2.0 kg = 3.0 m/s²."),
        ],
    },
    {
        "id": "B-DYN-02", "title": 'Block on a frictionless ramp', "givens": [('θ', '30', '°', 'ramp angle'), ('g', '9.8', 'm/s²', '')], "sim": {'sim': 'incline', 'angle': 30.0}, "skill": "Dynamics", "difficulty": 1000,
        "text": "A block slides down a frictionless ramp inclined at 30° above the horizontal. "
                "What is the magnitude of its acceleration?",
        "diagram": {"template": "incline", "params": {"angle": 30, "friction": False}},
        "steps": [
            _choice("Force along the ramp", "Which part of the weight pulls the block along the ramp?",
                    ["mg sin θ", "mg cos θ", "mg", "the normal force"], "mg sin θ",
                    ["Tilt your axes: one along the ramp, one perpendicular to it.",
                     "The normal force is perpendicular to the ramp, so it can't push along it.",
                     "The component along the ramp uses the side opposite the angle."],
                    "Along the ramp, the weight component is mg sin θ; mg cos θ is balanced by the normal force."),
            _num("Acceleration", "What is the block's acceleration?", 4.9, "m/s²",
                 ["Newton's second law along the ramp: m a = mg sin θ.",
                  "The mass cancels: a = g sin θ.", "sin 30° = 0.5."],
                 "a = g sin 30° = 9.8 × 0.5 = 4.9 m/s². The mass does not matter."),
        ],
    },
    {
        "id": "B-DYN-03", "title": 'Atwood machine', "givens": [('m₁', '3.0', 'kg', ''), ('m₂', '1.0', 'kg', ''), ('g', '9.8', 'm/s²', '')], "sim": {'sim': 'atwood', 'm1': 3.0, 'm2': 1.0}, "skill": "Dynamics", "difficulty": 1100,
        "text": "Two blocks, 3.0 kg and 1.0 kg, hang on either side of a light, frictionless pulley (an Atwood machine). "
                "What is the magnitude of their acceleration?",
        "diagram": {"template": "atwood", "params": {"m1": 3.0, "m2": 1.0}},
        "steps": [
            _num("Driving force", "What is the net force that makes the system move (heavier weight minus lighter weight)?",
                 19.6, "N",
                 ["The tension pulls on both blocks and cancels for the system as a whole.",
                  "Net force = (m₁ − m₂) g.", "(3.0 − 1.0) kg × 9.8 m/s²."],
                 "F_net = (3.0 − 1.0) × 9.8 = 19.6 N."),
            _num("Mass being accelerated", "What total mass does that force accelerate?", 4.0, "kg",
                 ["Both blocks speed up together.", "Add the two masses.", "3.0 kg + 1.0 kg."],
                 "Both blocks move together, so the total mass is 4.0 kg."),
            _num("Acceleration", "What is the acceleration of the blocks?", 4.9, "m/s²",
                 ["Newton's second law for the whole system.", "a = F_net / m_total.", "19.6 N / 4.0 kg."],
                 "a = 19.6 N / 4.0 kg = 4.9 m/s²."),
        ],
    },
    {
        "id": "B-ENE-01", "title": 'Cart rolling down a track', "givens": [('m', '0.50', 'kg', ''), ('h', '0.80', 'm', 'starting height'), ('g', '9.8', 'm/s²', '')], "sim": {'sim': 'drop', 'height': 0.8, 'mass': 0.5}, "skill": "Work and Energy", "difficulty": 950,
        "text": "A 0.50 kg cart is released from rest at a height of 0.80 m on a frictionless track. "
                "How fast is it moving at the bottom?",
        "diagram": {"template": "incline", "params": {"angle": 25, "friction": False, "label": "h = 0.80 m"}},
        "steps": [
            _num("Starting energy", "How much gravitational potential energy does the cart have at the top (relative to the bottom)?",
                 3.92, "J",
                 ["Gravitational potential energy depends on mass, g and height.",
                  "U = m g h.", "0.50 kg × 9.8 m/s² × 0.80 m."],
                 "U = 0.50 × 9.8 × 0.80 = 3.92 J."),
            _choice("Principle", "With no friction, which statement is true as the cart rolls down?",
                    ["Mechanical energy is conserved", "Momentum is conserved", "Kinetic energy stays constant",
                     "The speed stays constant"], "Mechanical energy is conserved",
                    ["Nothing removes energy from the cart.", "Potential energy turns into another form.",
                     "U + K stays the same."],
                    "Without friction, all the potential energy becomes kinetic energy: mechanical energy is conserved."),
            _num("Speed at the bottom", "What is the cart's speed at the bottom?", 3.96, "m/s",
                 ["Set the kinetic energy at the bottom equal to 3.92 J.",
                  "½ m v² = m g h, so v = √(2 g h).", "√(2 × 9.8 × 0.80)."],
                 "v = √(2 g h) = √(15.68) = 3.96 m/s. The mass cancels."),
        ],
    },
    {
        "id": "B-MOM-01", "title": 'Two carts stick together', "givens": [('m₁', '1.0', 'kg', ''), ('v₁', '4.0', 'm/s', ''), ('m₂', '3.0', 'kg', 'at rest')], "sim": {'sim': 'collision', 'm1': 1.0, 'v1': 4.0, 'm2': 3.0}, "skill": "Center of Mass and Momentum", "difficulty": 950,
        "text": "A 1.0 kg cart moving at 4.0 m/s hits a stationary 3.0 kg cart, and the two stick together. "
                "What is their speed just after the collision?",
        "diagram": {"template": "collision", "params": {"m1": "1.0 kg", "v1": "4.0 m/s", "m2": "3.0 kg", "v2": "0", "sticky": True}},
        "steps": [
            _num("Momentum before", "What is the total momentum before the collision?", 4.0, "kg·m/s",
                 ["Momentum = mass × velocity.", "The 3.0 kg cart is not moving.", "1.0 kg × 4.0 m/s."],
                 "p = 1.0 × 4.0 + 3.0 × 0 = 4.0 kg·m/s."),
            _choice("What is conserved", "In this sticky collision, which quantity is conserved?",
                    ["Momentum only", "Kinetic energy only", "Both momentum and kinetic energy", "Neither"],
                    "Momentum only",
                    ["No outside horizontal force acts during the collision.",
                     "Sticking together is a perfectly inelastic collision.",
                     "Inelastic collisions lose kinetic energy to heat and deformation."],
                    "Momentum is conserved in every collision without external forces; kinetic energy is not "
                    "conserved when objects stick together."),
            _num("Final speed", "What is the speed of the combined carts?", 1.0, "m/s",
                 ["Total momentum after = total momentum before.",
                  "(m₁ + m₂) v = 4.0 kg·m/s.", "Divide by 4.0 kg."],
                 "v = 4.0 / (1.0 + 3.0) = 1.0 m/s."),
        ],
    },
    {
        "id": "B-ROT-01", "title": 'Torque on a wrench', "givens": [('F', '20', 'N', 'perpendicular'), ('r', '0.25', 'm', 'from the bolt')], "sim": {'sim': 'lever', 'force': 20.0, 'distance': 0.25}, "skill": "Rotation", "difficulty": 1000,
        "text": "A 20 N force is applied perpendicular to a wrench at 0.25 m from the bolt. "
                "What torque does it produce about the bolt?",
        "diagram": {"template": "lever", "params": {"force": "20 N", "distance": "0.25 m", "angle": 90}},
        "steps": [
            _choice("Formula", "Which expression gives the torque?",
                    ["τ = r F sin θ", "τ = F / r", "τ = m r²", "τ = F + r"], "τ = r F sin θ",
                    ["Torque depends on the force and how far from the pivot it acts.",
                     "Only the perpendicular part of the force twists.", "τ = r F sin θ."],
                    "τ = r F sin θ, where θ is the angle between the lever arm and the force."),
            _num("Torque", "What is the torque?", 5.0, "N·m",
                 ["The force is perpendicular, so sin θ = 1.", "τ = r F.", "0.25 m × 20 N."],
                 "τ = 0.25 m × 20 N × sin 90° = 5.0 N·m."),
        ],
    },
    {
        "id": "B-ELE-01", "title": 'Force between two charges', "givens": [('q₁', '+2.0', 'μC', ''), ('q₂', '−3.0', 'μC', ''), ('r', '0.30', 'm', '')], "sim": {'sim': 'coulomb', 'q1': 2.0, 'q2': -3.0, 'r': 0.3}, "skill": "Electrostatics", "difficulty": 1050,
        "text": "A +2.0 μC charge and a −3.0 μC charge are 0.30 m apart. "
                "What is the magnitude of the force between them, and is it attractive or repulsive?",
        "diagram": {"template": "point_charges", "params": {"q1": "+2.0 μC", "q2": "−3.0 μC", "distance": "0.30 m"}},
        "steps": [
            _choice("Direction", "Is the force attractive or repulsive?",
                    ["Attractive", "Repulsive", "Zero", "It depends on the distance"], "Attractive",
                    ["Look at the signs of the two charges.", "Like charges repel; unlike charges ...",
                     "One is positive and one is negative."],
                    "Opposite signs attract."),
            _num("Magnitude", "What is the magnitude of the force?", 0.60, "N",
                 ["Coulomb's law: F = k |q₁ q₂| / r².",
                  "Convert μC to C: 2.0 μC = 2.0 × 10⁻⁶ C.",
                  "8.99 × 10⁹ × (2.0 × 10⁻⁶)(3.0 × 10⁻⁶) / 0.30²."],
                 "F = 8.99e9 × 6.0e-12 / 0.090 = 0.60 N."),
        ],
    },
    {
        "id": "B-CIR-01", "title": 'Two resistors in series', "givens": [('ℰ', '12', 'V', 'battery'), ('R₁', '4.0', 'Ω', ''), ('R₂', '2.0', 'Ω', '')], "sim": {'sim': 'series', 'emf': 12.0, 'r1': 4.0, 'r2': 2.0}, "skill": "Circuits", "difficulty": 950,
        "text": "A 12 V battery is connected to a 4.0 Ω resistor and a 2.0 Ω resistor in series. "
                "What is the current, and what is the voltage across the 4.0 Ω resistor?",
        "diagram": {"template": "circuit", "params": {"emf": 12, "resistors": [4.0, 2.0]}},
        "steps": [
            _num("Total resistance", "What is the equivalent resistance of the circuit?", 6.0, "Ω",
                 ["Series resistors carry the same current.", "In series, resistances add.", "4.0 Ω + 2.0 Ω."],
                 "R_eq = 4.0 + 2.0 = 6.0 Ω."),
            _num("Current", "What current flows from the battery?", 2.0, "A",
                 ["Ohm's law for the whole circuit.", "I = V / R_eq.", "12 V / 6.0 Ω."],
                 "I = 12 V / 6.0 Ω = 2.0 A."),
            _num("Voltage across 4.0 Ω", "What is the voltage across the 4.0 Ω resistor?", 8.0, "V",
                 ["The same current flows through each resistor.", "V = I R for that resistor.", "2.0 A × 4.0 Ω."],
                 "V = 2.0 A × 4.0 Ω = 8.0 V (and 4.0 V across the 2.0 Ω resistor; they add to 12 V)."),
        ],
    },
    {
        "id": "B-MAG-01", "title": 'Proton circling in a magnetic field', "givens": [('m', '1.67 × 10⁻²⁷', 'kg', ''), ('q', '1.60 × 10⁻¹⁹', 'C', ''), ('v', '2.0 × 10⁶', 'm/s', ''), ('B', '0.50', 'T', '')], "sim": {'sim': 'cyclotron', 'v': 2000000.0, 'B': 0.5}, "skill": "Magnetism", "difficulty": 1100,
        "text": "A proton (m = 1.67 × 10⁻²⁷ kg, q = 1.60 × 10⁻¹⁹ C) moves at 2.0 × 10⁶ m/s perpendicular to a "
                "0.50 T magnetic field. What is the radius of its circular path?",
        "diagram": {"template": "charge_in_field", "params": {"charge_sign": 1, "field": "out", "label": "proton, v = 2.0 × 10⁶ m/s, B = 0.50 T"}},
        "steps": [
            _choice("What keeps it circling", "Which force acts as the centripetal force?",
                    ["The magnetic force", "Gravity", "The electric force", "Friction"], "The magnetic force",
                    ["Only one force here depends on the field.", "F = q v B is perpendicular to the velocity.",
                     "A force always perpendicular to the velocity bends the path into a circle."],
                    "The magnetic force q v B is always perpendicular to the velocity, so it supplies the centripetal force."),
            _num("Radius", "What is the radius of the path?", 0.042, "m",
                 ["Set q v B equal to m v² / r.", "Solve for r: r = m v / (q B).",
                  "(1.67e-27 × 2.0e6) / (1.60e-19 × 0.50)."],
                 "r = m v / (q B) = 3.34e-21 / 8.0e-20 = 0.042 m (4.2 cm)."),
        ],
    },
    {
        "id": "B-GRA-01", "title": 'Satellite moved twice as far', "givens": [('r → 2r', '', '', 'distance doubles')], "sim": {'sim': 'gravity'}, "skill": "Gravitation", "difficulty": 1050,
        "text": "A satellite's distance from Earth's center doubles. By what factor does the gravitational force on it change?",
        "diagram": {"template": "orbit", "params": {"r_label": "r → 2r"}},
        "steps": [
            _choice("How force depends on distance", "How does gravitational force depend on distance r?",
                    ["F ∝ 1/r²", "F ∝ 1/r", "F ∝ r", "F does not depend on r"], "F ∝ 1/r²",
                    ["Newton's law of gravitation: F = G M m / r².", "The distance appears squared in the denominator.",
                     "It is an inverse-square law."],
                    "F = G M m / r², an inverse-square law."),
            _num("Factor", "If r doubles, the force becomes what fraction of its original value? (decimal)", 0.25, "",
                 ["Replace r with 2r in 1/r².", "1/(2r)² = 1/(4r²).", "One quarter as a decimal."],
                 "F' = F / 2² = F / 4, i.e. 0.25 of the original."),
        ],
    },
    {
        "id": "B-OSC-01", "title": 'Mass on a spring', "givens": [('m', '0.50', 'kg', ''), ('k', '200', 'N/m', '')], "sim": {'sim': 'spring', 'mass': 0.5, 'k': 200.0}, "skill": "Oscillations", "difficulty": 1000,
        "text": "A 0.50 kg mass on a spring with k = 200 N/m oscillates. What is its period?",
        "diagram": {"template": "spring", "params": {"m": "0.50 kg", "k": "k = 200 N/m"}},
        "steps": [
            _choice("Formula", "Which formula gives the period of a mass on a spring?",
                    ["T = 2π √(m/k)", "T = 2π √(k/m)", "T = 2π √(L/g)", "T = k/m"], "T = 2π √(m/k)",
                    ["A heavier mass oscillates more slowly.", "A stiffer spring oscillates faster.",
                     "So m goes on top inside the square root."],
                    "T = 2π √(m/k); heavier mass means a longer period, stiffer spring a shorter one."),
            _num("Period", "What is the period?", 0.314, "s",
                 ["m/k = 0.50 / 200.", "√(0.0025) = 0.05.", "Multiply by 2π."],
                 "T = 2π √(0.50 / 200) = 2π × 0.050 = 0.314 s."),
        ],
    },
]

# Placement quiz: one quick question per area; the answers seed the skill ratings.
PLACEMENT = [
    {"skill": "Kinematics", "q": "A car speeds up from 0 to 20 m/s in 5 s. Its acceleration is:",
     "options": ["4 m/s²", "100 m/s²", "0.25 m/s²", "20 m/s²"], "answer": "4 m/s²"},
    {"skill": "Dynamics", "q": "An object moves at constant velocity. The net force on it is:",
     "options": ["zero", "in the direction of motion", "opposite the motion", "equal to its weight"], "answer": "zero"},
    {"skill": "Work and Energy", "q": "If a ball's speed doubles, its kinetic energy:",
     "options": ["quadruples", "doubles", "stays the same", "halves"], "answer": "quadruples"},
    {"skill": "Center of Mass and Momentum", "q": "In a collision with no outside forces, which is always conserved?",
     "options": ["momentum", "kinetic energy", "speed", "velocity of each object"], "answer": "momentum"},
    {"skill": "Electrostatics", "q": "Doubling the distance between two charges changes the force by a factor of:",
     "options": ["1/4", "1/2", "2", "4"], "answer": "1/4"},
    {"skill": "Circuits", "q": "Two equal resistors in parallel have an equivalent resistance that is:",
     "options": ["half of one resistor", "twice one resistor", "equal to one resistor", "zero"],
     "answer": "half of one resistor"},
]

# Relevant equations for each hand-written problem (general forms; no numbers or results).
EQUATIONS = {
    "B-KIN-01": [(r"y = v_{0y} t + \tfrac{1}{2} g t^2", "vertical drop, starting from vertical speed v₀ᵧ"),
                 (r"x = v_{0x}\, t", "horizontal distance at constant horizontal speed")],
    "B-KIN-02": [(r"v = v_0 + a t", "speed after time t at constant acceleration"),
                 (r"x = v_0 t + \tfrac{1}{2} a t^2", "distance covered at constant acceleration")],
    "B-DYN-01": [(r"\sum F = m a", "Newton's second law"),
                 (r"\sum F = F_{\text{pull}} - f", "net force when friction opposes the pull")],
    "B-DYN-02": [(r"\sum F = m a", "Newton's second law, along the ramp"),
                 (r"F_{\parallel} = m g \sin\theta", "part of gravity pointing down the ramp")],
    "B-DYN-03": [(r"\sum F = m a", "Newton's second law, for each block"),
                 (r"W = m g", "weight of each block"),
                 (r"m_1 g - T = m_1 a,\quad T - m_2 g = m_2 a", "the two blocks share one acceleration and tension T")],
    "B-ENE-01": [(r"K = \tfrac{1}{2} m v^2", "kinetic energy"), (r"U = m g h", "gravitational potential energy"),
                 (r"K_i + U_i = K_f + U_f", "energy is conserved without friction")],
    "B-MOM-01": [(r"p = m v", "momentum"),
                 (r"m_1 v_1 + m_2 v_2 = (m_1 + m_2)\, v_f", "momentum before = after, for objects that stick")],
    "B-ROT-01": [(r"\tau = r F \sin\theta", "torque; θ is the angle between r and F")],
    "B-ELE-01": [(r"F = k \frac{|q_1 q_2|}{r^2}", "Coulomb's law"),
                 (r"k = 8.99 \times 10^{9}\ \text{N·m}^2/\text{C}^2", "Coulomb constant")],
    "B-CIR-01": [(r"R_{\text{eq}} = R_1 + R_2", "resistors in series"), (r"V = I R", "Ohm's law")],
    "B-MAG-01": [(r"F = q v B \sin\theta", "magnetic force on a moving charge"),
                 (r"F_c = \frac{m v^2}{r}", "net force needed for circular motion")],
    "B-GRA-01": [(r"F = \frac{G M m}{r^2}", "Newton's law of gravitation")],
    "B-OSC-01": [(r"\omega = \sqrt{k/m}", "angular frequency of a mass on a spring"),
                 (r"T = \frac{2\pi}{\omega}", "period from angular frequency")],
}
for _p in BUILTIN:
    _p["equations"] = [{"latex": a, "meaning": b} for a, b in EQUATIONS.get(_p["id"], [])]
