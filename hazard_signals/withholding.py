"""Rows, labels, and events when one hazard category is withheld. Needs the category of every interval."""
from functools import lru_cache

import numpy as np

from .data import Table, categories, events_from_mask, labels, splits, table, timestamps, videos
from .labels import ACTION

TARGETS = {"ANIMAL": "animal", "PEDESTRIAN": "pedestrian", "ROADDEBRIS": "road_debris"}
PROXIES = {"CYCLIST": "bicycles", "AIRBORNE": "airborne_falling", "LOWVISIBILITY": "low_visibility"}
CLASS = TARGETS | PROXIES


@lru_cache(None)
def videos_with(category, split):
    """Videos of every source in which any clip shows the category in any interval."""
    shown = lambda v: any(CLASS[category] in c for kind in categories()[v].values() for c in kind)
    groups = {splits()[v]["source_group"] for v in videos(split) if shown(v)}
    return frozenset(v for v in videos(split) if splits()[v]["source_group"] in groups)


@lru_cache(None)
def contains(category, split):
    return np.isin(table(split).video, sorted(videos_with(category, split)))


def _action_mask(video, category):
    mask = np.zeros(len(timestamps()[video]), bool)
    for (start, end), names in zip(labels()[video]["action"], categories()[video]["action"], strict=True):
        if CLASS[category] in names:
            mask[start:end] = True
    return mask


@lru_cache(None)
def target_labels(category, split):
    """1 Action of this category, 0 non-Action, -1 Action of other categories only."""
    t = table(split)
    y = np.where(t.state == ACTION, -1, 0).astype(np.int8)
    for video in videos_with(category, split):
        rows = np.flatnonzero(t.video == video)
        y[rows[_action_mask(video, category)[t.frame[rows]]]] = 1
    return y


@lru_cache(None)
def target_events(category, split):
    t, out = table(split), []
    for video in videos(split):
        if video in videos_with(category, split):
            rows = np.flatnonzero(t.video == video)
            out += events_from_mask(video, _action_mask(video, category), timestamps()[video], t.frame[rows], rows[0])
    return out


def familiar_labels(category, split):
    """Action labels, with every video that shows the category left out."""
    return np.where(contains(category, split), -1, table(split).target["action"])


@lru_cache(None)
def example_videos(category):
    """Training videos with an Action interval of the category, the pool of real examples."""
    return sorted(v for v in videos("train") if any(CLASS[category] in c for c in categories()[v]["action"]))
