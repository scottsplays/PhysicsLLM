"""Lessons for the Learn a topic page: one per topic, written for this project (no model calls).

Each lesson: a short explanation, why it matters, key equations with every symbol defined, common
misconceptions, the worked example (a hand-written practice problem), and comprehension questions.
Textbook excerpts are retrieved from the OpenStax corpus at run time (rag.py).
"""

LESSONS = {
    "Kinematics": {
        "simple": "Kinematics is just keeping track of motion, like reading a car's dashboard. *Position* is where you are (the mile marker), *velocity* is how fast and which way you're going (the speedometer, plus a direction), and *acceleration* is how quickly the speedometer needle is moving (pressing the gas or the brake). A thrown ball is two simple motions at once: sideways it coasts at a steady speed, and up-and-down gravity slows it, stops it for an instant at the top, and speeds it back down.",
        "simple_example": 'Car on a highway: 60 mph is the velocity; going from 0 to 60 in 6 s is the acceleration.',
        "icon": "🚀", "blurb": "Describing motion: position, velocity and acceleration.",
        "concept": "Kinematics describes *how* things move without asking *why*. Position $x$ says where an object "
                   "is, velocity $v = dx/dt$ how fast that changes, and acceleration $a = dv/dt$ how fast the velocity "
                   "changes. With constant acceleration, four equations connect them. In two dimensions the horizontal "
                   "and vertical motions are independent: a projectile moves at constant horizontal speed while "
                   "gravity accelerates it downward.",
        "why": "Every later topic (forces, energy, orbits, charges in fields) ends with a kinematics question: where "
               "is it, how fast is it moving, when does it get there.",
        "equations": [
            (r"v = v_0 + a t", {"v": "velocity at time t", "v_0": "initial velocity", "a": "constant acceleration",
                                "t": "time"}),
            (r"x = x_0 + v_0 t + \tfrac{1}{2} a t^2", {"x": "position at time t", "x_0": "initial position"}),
            (r"v^2 = v_0^2 + 2a(x - x_0)", {"": "use it when time is not given or not asked"}),
            (r"v = \frac{dx}{dt},\quad a = \frac{dv}{dt}", {"": "the definitions, valid even when a is not constant"}),
        ],
        "misconceptions": ["At the top of its flight a ball's acceleration is zero. (It is still $g$ downward; only "
                           "the vertical velocity is zero.)",
                           "A heavier object falls faster. (Without air resistance all objects fall with the same $g$.)",
                           "Velocity and speed are the same. (Velocity has a direction and can be negative.)"],
        "example": "B-KIN-01",
        "questions": [
            ("A ball is thrown straight up. At its highest point, its acceleration is", ["zero", "9.8 m/s² downward",
                                                                                        "9.8 m/s² upward"], 1,
             "Gravity still acts at the top; only the velocity is momentarily zero."),
            ("A ball rolls off a table at 3 m/s. Ignoring air, its horizontal speed while falling", [
                "stays 3 m/s", "increases", "decreases"], 0,
             "No horizontal force acts, so the horizontal velocity stays constant."),
        ],
    },
    "Dynamics": {
        "simple": "A force is a push or a pull. Things don't need a force to *keep* moving; they need a force to *change* how they move (speed up, slow down, turn). Newton's big rule: the bigger the push and the lighter the object, the faster it speeds up ($F = ma$). Every push comes with an equal push back: when you push a wall, it pushes you.",
        "simple_example": 'Pushing an empty shopping cart vs a full one: same push, the empty one speeds up much more.',
        "icon": "🧱", "blurb": "Forces and Newton's laws: why things accelerate.",
        "concept": "Dynamics explains motion with forces. Newton's second law $\\sum \\vec F = m\\vec a$ says the "
                   "*net* force sets the acceleration. To use it, draw a free-body diagram, choose axes (along a ramp "
                   "is usually easiest), write the law for each axis and each object, then solve. Friction opposes "
                   "sliding and is at most $\\mu N$; the normal force $N$ is whatever the surface must push to stop "
                   "objects passing through it, so it is not always $mg$.",
        "why": "Free-body diagrams and $\\sum F = ma$ are the core problem-solving method of mechanics.",
        "equations": [
            (r"\sum \vec F = m \vec a", {"\\sum \\vec F": "vector sum of all forces on the object", "m": "mass",
                                         "\\vec a": "acceleration"}),
            (r"f_k = \mu_k N", {"f_k": "kinetic friction", "\\mu_k": "coefficient of kinetic friction",
                                "N": "normal force"}),
            (r"W = m g", {"W": "weight", "g": "9.8 m/s² near Earth's surface"}),
            (r"F_{\parallel} = m g \sin\theta,\quad F_{\perp} = m g \cos\theta",
             {"\\theta": "ramp angle; components of gravity along and into the ramp"}),
        ],
        "misconceptions": ["A moving object needs a net force to keep moving. (Constant velocity means zero net force.)",
                           "The normal force always equals $mg$. (Not on a ramp, in an elevator, or when pushed.)",
                           "Action and reaction forces cancel. (They act on *different* objects.)"],
        "example": "B-DYN-02",
        "questions": [
            ("A hockey puck slides at constant velocity on frictionless ice. The net force on it is", [
                "zero", "in the direction of motion", "opposite the motion"], 0,
             "Constant velocity means zero acceleration, so the net force is zero."),
            ("A block rests on a ramp at angle θ. The normal force on it is", ["mg", "mg cos θ", "mg sin θ"], 1,
             "Only the component of gravity into the ramp, mg cos θ, is balanced by the normal force."),
        ],
    },
    "Work and Energy": {
        "simple": 'Energy is like money for motion: it can change form but the total stays the same unless something adds or removes it. A raised object has stored energy (potential energy); as it falls, that turns into energy of motion (kinetic energy). *Work* is how energy gets moved in or out: a push over a distance.',
        "simple_example": 'A roller coaster: high on the first hill it has lots of stored energy, which turns into speed at the bottom.',
        "icon": "⚡", "blurb": "Work, kinetic and potential energy, and conservation.",
        "concept": "Work $W = \\vec F \\cdot \\Delta \\vec r$ transfers energy. The work-energy theorem says the net work "
                   "equals the change in kinetic energy. For conservative forces (gravity, springs) we can store work as "
                   "potential energy, and then mechanical energy $K + U$ is conserved. Energy methods skip the details "
                   "of the path: they are often much faster than forces when you only need speeds or heights.",
        "why": "Conservation of energy solves problems where forces change along the way (curved tracks, springs).",
        "equations": [
            (r"K = \tfrac{1}{2} m v^2", {"K": "kinetic energy", "m": "mass", "v": "speed"}),
            (r"U_g = m g h,\quad U_s = \tfrac{1}{2} k x^2", {"h": "height above a reference level",
                                                            "k": "spring constant", "x": "stretch or compression"}),
            (r"W_{\text{net}} = \Delta K", {"W_{\\text{net}}": "work done by all forces"}),
            (r"K_i + U_i = K_f + U_f", {"": "when only conservative forces do work"}),
        ],
        "misconceptions": ["Potential energy has an absolute value. (Only changes in $U$ matter; you choose the zero.)",
                           "A force always does work. (A force perpendicular to the motion, like the normal force on "
                           "a level floor, does none.)",
                           "Energy is conserved, so friction can be ignored. (Friction turns mechanical energy into heat.)"],
        "example": "B-ENE-01",
        "questions": [
            ("A ball falls from rest from height h (no air). Its speed at the ground is", [
                "√(2gh)", "2gh", "gh/2"], 0, "mgh = ½mv², so v = √(2gh)."),
            ("Carrying a box at constant height across a room, the work done by gravity is", [
                "mgd", "zero", "−mgd"], 1, "Gravity is perpendicular to the horizontal displacement."),
        ],
    },
    "Center of Mass and Momentum": {
        "simple": 'Momentum is how hard something is to stop: heavy *and* fast means lots of momentum. In a crash or a push-off, the total momentum before equals the total after, because the two objects push on each other equally and opposite. The center of mass is the balance point of an object or a group of objects.',
        "simple_example": 'Two skaters push off each other: the lighter one slides away faster, but their momenta are equal and opposite.',
        "icon": "🎱", "blurb": "Momentum, impulse, collisions and the center of mass.",
        "concept": "Momentum $\\vec p = m\\vec v$ is conserved whenever the net external force on a system is zero, "
                   "which makes collisions and explosions solvable even when the forces between objects are "
                   "complicated. Impulse $\\vec J = \\int \\vec F\\,dt = \\Delta \\vec p$ connects force and time. In a "
                   "perfectly inelastic collision objects stick together; kinetic energy is conserved only in "
                   "elastic collisions. The center of mass moves as if all external forces acted on one point.",
        "why": "Conservation of momentum handles collisions, recoil and rockets, where forces are unknown.",
        "equations": [
            (r"\vec p = m \vec v", {"\\vec p": "momentum (a vector)"}),
            (r"\vec J = \Delta \vec p = \int \vec F\, dt", {"\\vec J": "impulse"}),
            (r"m_1 v_1 + m_2 v_2 = m_1 v_1' + m_2 v_2'", {"v'": "velocities after the collision"}),
            (r"x_{cm} = \frac{\sum m_i x_i}{\sum m_i}", {"x_{cm}": "center-of-mass position"}),
        ],
        "misconceptions": ["Kinetic energy is conserved in every collision. (Only in elastic ones.)",
                           "Momentum is a number. (It is a vector: directions and signs matter.)",
                           "A heavier object exerts a larger force in a collision. (Forces are equal and opposite.)"],
        "example": "B-MOM-01",
        "questions": [
            ("Two carts stick together after colliding. Which is always conserved (no external force)?", [
                "kinetic energy", "momentum", "both"], 1, "Momentum is conserved; kinetic energy is partly lost."),
            ("Catching a ball with your hands moving back reduces the force because it", [
                "reduces the impulse", "increases the stopping time", "reduces the momentum change"], 1,
             "The same Δp over a longer time needs a smaller force."),
        ],
    },
    "Rotation": {
        "simple": 'Rotation is the spinning version of ordinary motion. Instead of distance you track angle, instead of speed you track how fast it spins, and instead of force you use *torque*: a push applied far from the hinge turns things more easily. How hard something is to spin depends on where its mass is: far from the center is harder.',
        "simple_example": 'A door opens easily when you push at the handle, and barely moves when you push near the hinges.',
        "icon": "🎡", "blurb": "Torque, moment of inertia, and angular momentum.",
        "concept": "Rotation mirrors linear motion: angle $\\theta$, angular velocity $\\omega$ and angular acceleration "
                   "$\\alpha$ play the roles of $x$, $v$ and $a$; torque $\\tau$ replaces force and moment of inertia $I$ "
                   "replaces mass, so $\\sum \\tau = I\\alpha$. Torque depends on where and at what angle a force is "
                   "applied. Angular momentum $L = I\\omega$ is conserved when the net external torque is zero, which is "
                   "why a skater spins faster when pulling the arms in.",
        "why": "Wheels, doors, levers, rolling objects and spinning planets all need rotational dynamics.",
        "equations": [
            (r"\tau = r F \sin\theta", {"\\tau": "torque", "r": "distance from the axis", "\\theta": "angle between r and F"}),
            (r"\sum \tau = I \alpha", {"I": "moment of inertia", "\\alpha": "angular acceleration"}),
            (r"L = I \omega", {"L": "angular momentum", "\\omega": "angular velocity"}),
            (r"v = \omega r,\quad K_{rot} = \tfrac{1}{2} I \omega^2", {"v": "speed of a point at radius r"}),
        ],
        "misconceptions": ["Torque only depends on the force. (Lever arm and angle matter just as much.)",
                           "Moment of inertia is a fixed property of an object. (It depends on the axis.)",
                           "A rolling ball has only translational kinetic energy. (It also has $\\tfrac{1}{2}I\\omega^2$.)"],
        "example": "B-ROT-01",
        "questions": [
            ("Pushing a door at its hinge (r = 0) produces", ["the most torque", "no torque", "half the torque"], 1,
             "τ = rF sin θ is zero when r = 0."),
            ("A skater pulls in her arms. Her angular velocity", ["increases", "decreases", "stays the same"], 0,
             "L = Iω is conserved and I decreases, so ω increases."),
        ],
    },
    "Gravitation": {
        "simple": 'Every mass pulls on every other mass. The pull gets stronger with more mass and weaker quickly with distance: twice as far means a quarter of the pull. An orbiting satellite is falling the whole time, but it moves sideways so fast that the ground curves away beneath it and it never lands.',
        "simple_example": 'The Moon is falling toward Earth right now; it just keeps missing.',
        "icon": "🪐", "blurb": "Newton's law of gravitation, orbits and escape.",
        "concept": "Every two masses attract with a force proportional to both masses and inversely proportional to the "
                   "square of the distance between their centers. Near Earth's surface this becomes $mg$. For a "
                   "circular orbit, gravity provides the centripetal force, which fixes the orbital speed for each "
                   "radius. Gravitational potential energy $U = -GMm/r$ is negative and rises toward zero far away; "
                   "escaping needs enough kinetic energy to reach $U = 0$.",
        "why": "Orbits, satellites, tides and planetary motion are all the same law.",
        "equations": [
            (r"F = \frac{G M m}{r^2}", {"G": "6.67 × 10⁻¹¹ N·m²/kg²", "M, m": "the two masses",
                                        "r": "center-to-center distance"}),
            (r"\frac{G M m}{r^2} = \frac{m v^2}{r}", {"": "circular orbit: gravity is the centripetal force"}),
            (r"U = -\frac{G M m}{r}", {"U": "gravitational potential energy, zero at infinity"}),
            (r"v_{esc} = \sqrt{\frac{2 G M}{r}}", {"v_{esc}": "escape speed from distance r"}),
        ],
        "misconceptions": ["Astronauts in orbit are weightless because there is no gravity. (They are in free fall.)",
                           "Doubling the distance halves the force. (It quarters it: $1/r^2$.)",
                           "$U = mgh$ works everywhere. (Only near the surface; use $-GMm/r$ in general.)"],
        "example": "B-GRA-01",
        "questions": [
            ("If the distance between two masses triples, the gravitational force becomes", [
                "1/3 as large", "1/9 as large", "3 times larger"], 1, "F ∝ 1/r², so 1/3² = 1/9."),
            ("As two masses move closer together, their gravitational potential energy", [
                "becomes more negative", "increases toward zero", "stays constant"], 0,
             "U = −GMm/r: smaller r makes U more negative."),
        ],
    },
    "Oscillations": {
        "simple": 'Oscillation means back-and-forth motion that repeats, like a swing or a mass on a spring. Something always pulls it back toward the middle, it overshoots, and comes back again. It moves fastest in the middle and stops for an instant at each end. How long one swing takes depends on how stiff the spring (or how long the pendulum) is, not on how big the swing is.',
        "simple_example": 'A playground swing takes about the same time per swing whether you go a little or a lot.',
        "icon": "〰️", "blurb": "Springs, pendulums and simple harmonic motion.",
        "concept": "Simple harmonic motion happens when the restoring force is proportional to the displacement, "
                   "$F = -kx$. The motion is a sine or cosine with angular frequency $\\omega = \\sqrt{k/m}$, and its "
                   "period does not depend on the amplitude. Energy sloshes between the spring ($\\tfrac{1}{2}kx^2$) and "
                   "motion ($\\tfrac{1}{2}mv^2$): speed is greatest at equilibrium and zero at the turning points. A "
                   "small-angle pendulum behaves the same way with $\\omega = \\sqrt{g/L}$.",
        "why": "Vibrations, clocks, sound, AC circuits and molecules all oscillate.",
        "equations": [
            (r"F = -k x", {"k": "spring constant", "x": "displacement from equilibrium"}),
            (r"x(t) = A \cos(\omega t + \phi)", {"A": "amplitude", "\\phi": "phase constant"}),
            (r"\omega = \sqrt{k/m},\quad T = \frac{2\pi}{\omega}", {"\\omega": "angular frequency", "T": "period"}),
            (r"T_{pend} = 2\pi \sqrt{L/g}", {"L": "pendulum length (small angles)"}),
        ],
        "misconceptions": ["A bigger amplitude means a longer period. (Not for SHM: $T$ is independent of $A$.)",
                           "Acceleration is zero at the turning points. (It is largest there; velocity is zero.)",
                           "A heavier pendulum bob swings more slowly. (The pendulum period doesn't depend on mass.)"],
        "example": "B-OSC-01",
        "questions": [
            ("Quadrupling the mass on a spring changes the period by a factor of", ["2", "4", "1/2"], 0,
             "T = 2π√(m/k), so 4× the mass gives √4 = 2× the period."),
            ("Where is a mass on a spring moving fastest?", ["at the turning points", "at equilibrium",
                                                             "halfway out"], 1,
             "All the energy is kinetic at equilibrium."),
        ],
    },
    "Electrostatics": {
        "simple": "Electric charge comes in two kinds, positive and negative. Like charges push each other away and opposite charges pull together, more strongly the closer they are. An electric *field* is a map of that push or pull around a charge, and *voltage* is like height on a hill: charges 'roll' from high to low voltage.",
        "simple_example": 'Rubbing a balloon on your hair: your hair and the balloon get opposite charges and attract.',
        "icon": "🎈", "blurb": "Charge, Coulomb's law, fields and potential.",
        "concept": "Like charges repel and opposite charges attract, with a force given by Coulomb's law: proportional "
                   "to both charges and to $1/r^2$, like gravity but much stronger and with two signs. The electric "
                   "field $\\vec E = \\vec F/q$ describes the force per unit charge at each point, pointing away from "
                   "positive charges. Electric potential $V$ is potential energy per unit charge; charges accelerate "
                   "toward lower potential energy. Gauss's law relates the field through a closed surface to the "
                   "charge inside.",
        "why": "Fields and potentials are the language of all of E&M, from capacitors to circuits.",
        "equations": [
            (r"F = k \frac{|q_1 q_2|}{r^2}", {"k": "8.99 × 10⁹ N·m²/C²", "q_1, q_2": "charges", "r": "separation"}),
            (r"\vec E = \frac{\vec F}{q},\quad E = k\frac{|Q|}{r^2}", {"\\vec E": "electric field",
                                                                     "Q": "source charge"}),
            (r"V = k\frac{Q}{r},\quad U = qV", {"V": "electric potential", "U": "potential energy of charge q"}),
            (r"\oint \vec E \cdot d\vec A = \frac{Q_{enc}}{\varepsilon_0}", {"Q_{enc}": "charge enclosed",
                                                                            "\\varepsilon_0": "8.85 × 10⁻¹² C²/(N·m²)"}),
        ],
        "misconceptions": ["The field of a negative charge points away from it. (It points toward it.)",
                           "Potential and potential energy are the same. (Potential is energy per charge.)",
                           "A larger charge feels a larger force from a smaller one. (Forces are equal and opposite.)"],
        "example": "B-ELE-01",
        "questions": [
            ("Doubling one of two charges changes the force between them by a factor of", ["2", "4", "1/2"], 0,
             "F ∝ q₁q₂, so doubling one charge doubles the force."),
            ("The electric field of a negative point charge points", ["away from it", "toward it",
                                                                     "around it in circles"], 1,
             "Field lines end on negative charges."),
        ],
    },
    "Circuits": {
        "simple": 'A circuit is a loop that charge flows around, like water in pipes. The battery is the pump (voltage), the flow is the current, and resistors are narrow pipes that slow the flow. In series, the current has one path and must go through everything; in parallel, it splits into several paths, so the total flow goes up.',
        "simple_example": 'Holiday lights in series: one bulb out and the whole string goes dark. In parallel, the rest stay lit.',
        "icon": "🔋", "blurb": "Current, resistance, Ohm's law and circuit rules.",
        "concept": "Current is the rate charge flows, driven by a potential difference. Ohm's law $V = IR$ links them. "
                   "In series, the same current flows through each resistor and resistances add; in parallel, each "
                   "branch has the same voltage and the reciprocals add, so the total is smaller than any branch. "
                   "Kirchhoff's rules (charge is conserved at junctions; voltages around a loop sum to zero) solve "
                   "any circuit. Capacitors store charge $Q = CV$ and in RC circuits charge with time constant $RC$.",
        "why": "Every electrical device is a circuit; the same rules scale from flashlights to computers.",
        "equations": [
            (r"V = I R", {"V": "potential difference", "I": "current", "R": "resistance"}),
            (r"R_{series} = R_1 + R_2,\quad \frac{1}{R_{par}} = \frac{1}{R_1} + \frac{1}{R_2}",
             {"": "combining resistors"}),
            (r"P = I V = I^2 R", {"P": "power"}),
            (r"Q = C V,\quad \tau = R C", {"C": "capacitance", "\\tau": "time constant"}),
        ],
        "misconceptions": ["Current is used up by resistors. (The same current leaves as enters.)",
                           "Adding a resistor in parallel increases the total resistance. (It decreases it.)",
                           "A battery supplies a constant current. (It supplies a roughly constant voltage.)"],
        "example": "B-CIR-01",
        "questions": [
            ("Two equal resistors R in parallel have a total resistance of", ["2R", "R", "R/2"], 2,
             "1/R_total = 1/R + 1/R = 2/R."),
            ("In a series circuit, the current through each resistor is", ["the same", "larger in the bigger resistor",
                                                                          "smaller in the first resistor"], 0,
             "There is only one path, so the same current flows everywhere."),
        ],
    },
    "Magnetism": {
        "simple": "Magnets push and pull through a magnetic field, and moving charges both make and feel that field. A current in a wire makes a field that circles around the wire. A charge moving through a field gets pushed sideways, at right angles to its motion, so it curves instead of speeding up. Changing the field through a loop of wire makes a current flow: that's how generators work.",
        "simple_example": 'An electric motor: current in a coil inside a magnet gets pushed sideways, and that push spins the motor.',
        "icon": "🧲", "blurb": "Magnetic forces on moving charges and currents.",
        "concept": "A magnetic field pushes only on *moving* charges, with a force perpendicular to both the velocity and "
                   "the field: $\\vec F = q\\vec v \\times \\vec B$ (right-hand rule; flip it for negative charges). "
                   "Because the force is perpendicular to the velocity it does no work: it changes the direction of "
                   "motion, not the speed, so a charge in a uniform field moves in a circle. Currents feel forces too, "
                   "and currents create magnetic fields; a changing magnetic flux induces an emf (Faraday's law).",
        "why": "Motors, generators, mass spectrometers, MRI and particle accelerators all rely on magnetic forces.",
        "equations": [
            (r"\vec F = q \vec v \times \vec B,\quad F = q v B \sin\theta", {"B": "magnetic field (tesla)",
                                                                            "\\theta": "angle between v and B"}),
            (r"r = \frac{m v}{q B}", {"r": "radius of the circular path"}),
            (r"F = I L B \sin\theta", {"I": "current", "L": "wire length in the field"}),
            (r"\mathcal{E} = -\frac{d\Phi_B}{dt}", {"\\mathcal{E}": "induced emf", "\\Phi_B": "magnetic flux"}),
        ],
        "misconceptions": ["A magnetic field speeds charges up. (It only turns them; the speed stays the same.)",
                           "A charge at rest feels a magnetic force. (Only moving charges do.)",
                           "The force points along the field lines. (It is perpendicular to the field.)"],
        "example": "B-MAG-01",
        "questions": [
            ("A proton moves through a uniform magnetic field, perpendicular to it. Its speed", [
                "increases", "stays the same", "decreases"], 1,
             "The magnetic force is perpendicular to the velocity, so it does no work."),
            ("Doubling the speed of a charge in a magnetic field changes the radius of its circle by", [
                "×2", "×4", "×½"], 0, "r = mv/(qB) is proportional to v."),
        ],
    },
}


def lesson(skill):
    return LESSONS.get(skill)
