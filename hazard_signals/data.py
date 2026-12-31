"""Labels, splits, and stored embeddings as arrays with one row per 10 Hz observation."""
import csv
import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import OUTPUTS, ROOT
from .labels import ACTION, TASKS, frame_states, runs, sample_frames, targets

DATA = ROOT / "data"
EMBEDDINGS = Path(os.environ.get("HAZARD_EMBEDDINGS", OUTPUTS / "embeddings"))
CATEGORIES = Path(os.environ.get("HAZARD_CATEGORIES", DATA / "annotations/categories.json"))


@dataclass
class Event:
    """One continuous interval of positive frames. `rows` index the table that holds the event."""
    video: str
    rows: np.ndarray
    onset: float
    observable: bool  # the event does not begin at the first frame of the clip


@dataclass
class Table:
    """Observations of a set of videos, in time order within each video."""
    video: np.ndarray
    group: np.ndarray
    fold: np.ndarray
    frame: np.ndarray
    time: np.ndarray
    weight: np.ndarray  # seconds of video that the observation stands for
    state: np.ndarray
    target: dict = field(repr=False)
    events: list = field(repr=False)

    def __len__(self):
        return len(self.video)

    @property
    def starts(self):
        """True at the first observation of every video."""
        return np.append(True, self.video[1:] != self.video[:-1])


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, columns, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


@lru_cache(1)
def labels():
    return json.loads((DATA / "annotations/labels.json").read_text())


@lru_cache(1)
def splits():
    return {r["video"]: r for r in read_csv(DATA / "splits/splits.csv")}


@lru_cache(1)
def timestamps():
    with np.load(DATA / "timestamps.npz") as z:
        return {f"{k}.mp4": z[k] for k in z.files}


def videos(split):
    """Videos of `train`, `val`, or `test`, sorted by number."""
    return sorted((v for v, r in splits().items() if r["split"] == split), key=lambda v: int(v[:-4]))


def events_from_mask(video, mask, pts, frames, offset):
    out = []
    for start, end in runs(mask):
        rows = offset + np.flatnonzero((frames >= start) & (frames < end))
        out.append(Event(video, rows, float(pts[start]), start > 0))
    return out


@lru_cache(8)
def table(split, hz=10):
    columns = {k: [] for k in ("video", "group", "fold", "frame", "time", "weight", "state")}
    events, offset = [], 0
    for video in videos(split):
        pts, info = timestamps()[video], splits()[video]
        state = frame_states(labels()[video], len(pts))
        frames, times = sample_frames(pts, hz)
        end = pts[-1] + float(np.median(np.diff(pts)))
        n = len(frames)
        events += events_from_mask(video, state == ACTION, pts, frames, offset)
        row = dict(video=[video] * n, group=[info["source_group"]] * n, fold=[int(info["fold"] or -1)] * n,
                   frame=frames, time=times, weight=np.diff(np.append(times, end)), state=state[frames])
        for k, x in row.items():
            columns[k].append(np.asarray(x))
        offset += n
    columns = {k: np.concatenate(v) for k, v in columns.items()}
    return Table(**columns, target={t: targets(columns["state"], t) for t in TASKS}, events=events)


def embeddings(encoder, split, hz=10):
    """Unit-length image embeddings, one row per observation of `table(split)`."""
    out, t = [], table(split, hz)
    for video in videos(split):
        with np.load(EMBEDDINGS / encoder / f"{Path(video).stem}.npz") as z:
            index, emb = z["frame_idx"], z["emb"]
        frames = t.frame[t.video == video]
        rows = np.searchsorted(index, frames)
        if rows.max() >= len(index) or not np.array_equal(index[rows], frames):
            raise ValueError(f"{encoder}/{video}: embeddings are missing for some observations")
        out.append(emb[rows])
    return np.concatenate(out).astype(np.float32)


@lru_cache(1)
def categories():
    """Hazard categories of every interval, parallel to the intervals in labels.json.

    This file is not part of the release (see data/README.md):
    {"1.mp4": {"alert": [["pedestrian"]], "appearance": [], "action": [["motorist"], ["animal"]]}, ...}
    """
    if not CATEGORIES.exists():
        raise FileNotFoundError(f"{CATEGORIES} is needed for the experiments that withhold a hazard category. "
                                "See data/README.md for its format.")
    return json.loads(CATEGORIES.read_text())
