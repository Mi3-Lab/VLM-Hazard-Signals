"""Frame states and evaluation targets.

Intervals are [start, end) in zero-based frame numbers, so `end` is not part of the interval.
When intervals overlap, Action takes precedence over Appearance, and Appearance over Alert.
"""
import numpy as np

ROUTINE, ALERT, APPEARANCE, ACTION = 0, 1, 2, 3
KINDS = {"alert": ALERT, "appearance": APPEARANCE, "action": ACTION}
TASKS = ("action", "relevance", "incident")


def runs(mask):
    """[start, end) of every unbroken run of True values."""
    edges = np.diff(np.concatenate([[0], np.asarray(mask, np.int8), [0]]))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def frame_states(label, n_frames):
    """One state per frame. `label` is one entry of data/annotations/labels.json."""
    state = np.zeros(n_frames, np.uint8)
    for kind, code in KINDS.items():
        for start, end in label[kind]:
            state[start:end] = np.maximum(state[start:end], code)
    return state


def targets(state, task):
    """1 positive, 0 negative, -1 not scored.

    action:    Action against every other frame (Active Hazard Detection)
    relevance: Action against Appearance
    incident:  Action or Appearance against routine driving
    """
    y = np.full(len(state), -1, np.int8)
    if task == "action":
        y[:] = state == ACTION
    elif task == "relevance":
        y[state == APPEARANCE], y[state == ACTION] = 0, 1
    elif task == "incident":
        y[state == ROUTINE], y[state >= APPEARANCE] = 0, 1
    else:
        raise ValueError(f"unknown task: {task}")
    return y


def sample_frames(timestamps, hz=10):
    """Frame shown at each regular time step: the most recent one, never a future frame."""
    pts = np.asarray(timestamps, float)
    steps = int(np.floor((pts[-1] - pts[0]) * hz + 1e-6)) + 1
    times = pts[0] + np.arange(steps) / hz
    return np.searchsorted(pts, times + 1e-6, side="right") - 1, times
