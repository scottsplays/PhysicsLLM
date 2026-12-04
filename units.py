"""Unit choices for numeric answers: the student can answer in any listed unit of the
same kind, and the value is converted to the step's unit before it is checked."""
import re

GROUPS = [  # (unit, factor to the group's SI unit)
    [("m", 1), ("cm", 1e-2), ("mm", 1e-3), ("km", 1e3)],
    [("s", 1), ("ms", 1e-3), ("min", 60)],
    [("kg", 1), ("g", 1e-3)],
    [("m/s", 1), ("cm/s", 1e-2), ("km/h", 1 / 3.6)],
    [("m/s²", 1), ("cm/s²", 1e-2)],
    [("N", 1), ("kN", 1e3), ("mN", 1e-3)],
    [("J", 1), ("kJ", 1e3), ("mJ", 1e-3)],
    [("W", 1), ("kW", 1e3)],
    [("kg·m/s", 1), ("N·s", 1)],
    [("N·m", 1)],
    [("C", 1), ("mC", 1e-3), ("μC", 1e-6), ("nC", 1e-9)],
    [("V", 1), ("mV", 1e-3), ("kV", 1e3)],
    [("A", 1), ("mA", 1e-3)],
    [("Ω", 1), ("kΩ", 1e3)],
    [("T", 1), ("mT", 1e-3), ("μT", 1e-6)],
    [("rad/s", 1)], [("Hz", 1), ("kHz", 1e3)], [("F", 1), ("μF", 1e-6), ("nF", 1e-9), ("pF", 1e-12)],
]
_ALIASES = {"m/s^2": "m/s²", "m/s2": "m/s²", "kg m/s": "kg·m/s", "kg*m/s": "kg·m/s", "n m": "N·m", "n·m": "N·m",
            "nm": "N·m", "ohm": "Ω", "ohms": "Ω", "uc": "μC", "µc": "μC", "us": "μs", "µt": "μT", "ut": "μT",
            "n*m": "N·m", "n-m": "N·m", "kgm/s": "kg·m/s"}


def norm(u):
    u = (u or "").strip()
    return _ALIASES.get(u.lower(), u)


def choices(step_unit):
    """[(label, factor relative to the step's unit)], the step's unit first."""
    su = norm(step_unit)
    if not su:
        return []
    for group in GROUPS:
        names = [n for n, _ in group]
        if su in names:
            base = dict(group)[su]
            return [(su, 1.0)] + [(n, f / base) for n, f in group if n != su]
    return [(su, 1.0)]


def to_step_unit(value, unit, step_unit):
    for label, factor in choices(step_unit):
        if label == norm(unit):
            return value * factor
    return value
