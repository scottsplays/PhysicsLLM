"""Which problem is on screen, per learning page.

The Practice problems and Solve my problem pages each keep their own problem session (problem, steps,
hints, answers, tutor chat). The page being rendered is "activated": its session is put in
state["study"] (which the Study page code reads), and the previously active page's session is stored
away untouched, so it is still there when the student comes back. Shared progress (ratings, seen
problems, preferences) lives in other keys and is not affected.

Works on any mutable mapping, so it can be tested without Streamlit.
"""
MODES = ("practice", "solve")


def activate(state, mode):
    """Make `mode` the active page: save the session that was showing, restore this page's session."""
    by = state.setdefault("study_by_mode", {})
    active = state.get("study_active_mode")
    if active == mode:
        return state.get("study")
    if active is not None:
        by[active] = state.get("study")
    state["study"] = by.get(mode)
    state["study_active_mode"] = mode
    return state["study"]


def put(state, mode, session):
    """Set the session of `mode` (None clears it), whether or not that page is showing."""
    by = state.setdefault("study_by_mode", {})
    by[mode] = session
    if state.get("study_active_mode") == mode:
        state["study"] = session


def get(state, mode):
    """The session of `mode` (the live one if that page is showing)."""
    if state.get("study_active_mode") == mode:
        return state.get("study")
    return state.setdefault("study_by_mode", {}).get(mode)


def clear_all(state):
    for k in ("study", "study_by_mode", "study_active_mode"):
        if k in state:
            del state[k]
