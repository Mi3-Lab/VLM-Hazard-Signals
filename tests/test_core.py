import json

import numpy as np
import pytest

from hazard_signals import bootstrap, labels, metrics
from hazard_signals import prompts as P
from hazard_signals.data import Event, Table, read_csv, splits, table, videos
from hazard_signals.data import labels as load_labels
from hazard_signals.update import GRID, additive_update, select


def make_table(state, dt=0.1):
    n, state = len(state), np.array(state)
    rows = [Event("a", np.arange(a, b), a * dt, a > 0) for a, b in labels.runs(state == labels.ACTION)]
    return Table(np.array(["a"] * n), np.array(["g"] * n), np.zeros(n), np.arange(n), np.arange(n) * dt, np.full(n, dt),
                 state, {t: labels.targets(state, t) for t in labels.TASKS}, rows)


def test_action_takes_precedence_and_end_is_excluded():
    state = labels.frame_states(dict(alert=[[0, 4]], appearance=[[2, 6]], action=[[3, 5]]), 8)
    assert state.tolist() == [1, 1, 2, 3, 3, 2, 0, 0]
    assert labels.targets(state, "action").tolist() == [0, 0, 0, 1, 1, 0, 0, 0]
    assert labels.targets(state, "relevance").tolist() == [-1, -1, 0, 1, 1, 0, -1, -1]
    assert labels.targets(state, "incident").tolist() == [-1, -1, 1, 1, 1, 1, 0, 0]


def test_sampling_never_uses_a_future_frame():
    pts = np.arange(100) / 30
    frames, times = labels.sample_frames(pts)
    assert (pts[frames] <= times + 1e-6).all() and (pts[np.minimum(frames + 1, 99)] > times).sum() >= len(times) - 1


def test_average_precision_and_auroc_match_scikit_learn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    y, s = rng.integers(0, 2, 500), rng.integers(0, 40, 500) / 40
    assert metrics.average_precision(y, s) == pytest.approx(sk.average_precision_score(y, s))
    assert metrics.auroc(y, s) == pytest.approx(sk.roc_auc_score(y, s))
    weights = bootstrap.bootstrap_ap(y, s, np.arange(500), np.ones((1, 500), int))
    assert weights[0] == pytest.approx(metrics.average_precision(y, s))


def test_events_and_false_activations():
    t = make_table([0] * 10 + [3] * 10 + [0] * 10)
    active = np.zeros(30, bool)
    active[3:5] = active[14:22] = True
    e = metrics.event_metrics(metrics.event_records(t, active))
    assert (e["event_recall"], e["onset_recall"], e["within_0_5s"]) == (1, 1, 1)
    assert e["median_delay"] == pytest.approx(0.4) and e["coverage"] == pytest.approx(0.6)
    f = metrics.false_activations(t, active, t.target["action"])
    assert f["false_starts"] == pytest.approx(1 / (2 / 60)) and f["negative_time"] == pytest.approx(4 / 20)


def test_alarm_that_is_already_on_is_not_a_new_activation():
    t = make_table([0] * 5 + [3] * 5)
    r = metrics.event_records(t, np.ones(10, bool))[0]
    assert r["detected"] and not r["new_activation"]


def test_holm():
    assert bootstrap.holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])


def test_update_changes_only_scores_above_beta():
    assert additive_update(np.zeros(3), np.array([-1.0, 1.0, 3.0]), 2.0, 1.0).tolist() == [0, 0, 4]
    rows = [{"lambda": l, "beta": b, "gain": 0.1 if l == 1 else 0.0, "ap": 0, "negative_time": 0, "false_starts": 0}
            for l, b in GRID]
    assert select(rows) == (1.0, 30.0)
    assert select([r | {"ap": -0.02 if r["lambda"] else 0} for r in rows]) == (0.0, 0.0)


def test_released_labels_and_splits():
    assert [len(videos(s)) for s in ("train", "val", "test")] == [383, 128, 128]
    groups = [{splits()[v]["source_group"] for v in videos(s)} for s in ("train", "val", "test")]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert set(load_labels()) == set(splits())
    assert all(set(r) == {"annotator", "alert", "appearance", "action"} for r in load_labels().values())
    t = table("test")
    assert len(t.events) == 78 and sum(e.observable for e in t.events) == 73
    assert t.target["action"].mean() == pytest.approx(0.223, abs=5e-4)


def test_released_descriptions():
    banks, known = P.banks(), P.descriptions()
    assert all(i in known for ids in banks.values() for i in ids)
    assert len(banks["hazard"]) == len(banks["generic"]) == 240
    for t in ("ANIMAL", "PEDESTRIAN", "ROADDEBRIS"):
        assert [len(banks[f"{k}_{t}"]) for k in ("without", "named", "generic")] == [220, 20, 20]


def test_synthetic_pairs():
    rows = read_csv(P.ROOT / "synthetic/pairs.csv")
    assert len(rows) == 50 and sum(r["automated_review"] == "accepted" for r in rows) == 40


def test_reported_results():
    r = {(x["encoder"], x["method"]): float(x["ap_action"]) for x in read_csv(P.ROOT / "results/table2_frame_level.csv")}
    assert round(r["SigLIP2 Giant", "Visual MLP"], 3) == 0.657
    planned = read_csv(P.ROOT / "results/planned_comparisons.csv")
    assert len(planned) == 112 and len({x["family"] for x in planned}) == 14
