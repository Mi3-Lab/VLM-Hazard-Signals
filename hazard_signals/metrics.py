"""Frame-level and event-level metrics.

An activation is an unbroken period in which the score stays at or above the threshold.
"""
import numpy as np
from scipy.stats import rankdata


def _curve(y, s):
    """True positives and predicted positives at every distinct score, highest first."""
    keep = np.asarray(y) >= 0
    y, s = np.asarray(y)[keep], np.asarray(s, float)[keep]
    order = np.argsort(-s, kind="stable")
    y, s = y[order], s[order]
    last = np.append(np.flatnonzero(np.diff(s)), len(s) - 1)
    return np.cumsum(y == 1)[last], last + 1, s[last], int((y == 1).sum())


def average_precision(y, s):
    """Non-interpolated average precision. Equal scores share one threshold."""
    if not (np.asarray(y) == 1).any():
        return np.nan
    tp, n, _, positives = _curve(y, s)
    return float((np.diff(np.append(0, tp / positives)) * tp / n).sum())


def auroc(y, s):
    keep = np.asarray(y) >= 0
    y, s = np.asarray(y)[keep] == 1, np.asarray(s)[keep]
    p, n = int(y.sum()), int((~y).sum())
    return float((rankdata(s)[y].sum() - p * (p + 1) / 2) / (p * n)) if p and n else np.nan


def best_f1_threshold(y, s):
    """Threshold with the highest F1. Ties take the higher threshold."""
    tp, n, scores, positives = _curve(y, s)
    return float(scores[int(np.argmax(2 * tp / (n + positives)))])


def precision_recall_f1(y, s, threshold):
    y, p = np.asarray(y), np.asarray(s) >= threshold
    tp, predicted, positives = int((p & (y == 1)).sum()), int((p & (y >= 0)).sum()), int((y == 1).sum())
    return dict(precision=tp / predicted if predicted else np.nan, recall=tp / positives if positives else np.nan,
                f1=2 * tp / (predicted + positives) if predicted + positives else np.nan)


def activation_starts(table, active):
    """True where an activation begins. Activations never continue into the next video."""
    active = np.asarray(active, bool)
    return active & (table.starts | ~np.append(False, active[:-1]))


def event_records(table, active, events=None):
    """What the detector does during each event."""
    active, begins = np.asarray(active, bool), activation_starts(table, active)
    out = []
    for e in table.events if events is None else events:
        rows, new = e.rows, e.rows[begins[e.rows]]
        w = table.weight[rows]
        out.append(dict(video=e.video, observable=e.observable, detected=bool(active[rows].any()),
                        new_activation=len(new) > 0, coverage=float(w[active[rows]].sum() / w.sum()) if len(rows) else 0.0,
                        delay=float(table.time[new[0]] - e.onset) if len(new) and e.observable else np.nan))
    return out


def event_metrics(records):
    visible = [r for r in records if r["observable"]]
    delay = np.array([r["delay"] for r in visible])
    found = np.array([r["new_activation"] for r in visible], bool)
    mean = lambda x: float(np.mean(x)) if len(x) else np.nan
    return dict(event_recall=mean([r["detected"] for r in records]), onset_recall=mean(found),
                within_0_5s=mean(found & (np.nan_to_num(delay, nan=np.inf) <= 0.5 + 1e-9)),
                within_1s=mean(found & (np.nan_to_num(delay, nan=np.inf) <= 1 + 1e-9)),
                coverage=mean([r["coverage"] for r in records]),
                median_delay=float(np.median(delay[found])) if found.any() else np.nan)


def false_activations(table, active, y):
    """Activations that begin on a negative frame, per minute of negative time, and the share of that time under alarm."""
    active, negative = np.asarray(active, bool), np.asarray(y) == 0
    seconds = table.weight[negative].sum()
    count = int((activation_starts(table, active) & negative).sum())
    return dict(false_starts=count / (seconds / 60), negative_time=float(table.weight[negative & active].sum() / seconds))


def evaluate(table, score, threshold):
    """Every metric of the main detection task, plus the ranking metrics of the other two."""
    y, active = table.target["action"], np.asarray(score) >= threshold
    out = dict(threshold=float(threshold))
    for task, target in table.target.items():
        out[f"ap_{task}"], out[f"auroc_{task}"] = average_precision(target, score), auroc(target, score)
    return out | precision_recall_f1(y, score, threshold) | event_metrics(event_records(table, active)) \
        | false_activations(table, active, y)


def paired_delay(records_a, records_b):
    """Mean delay of A minus delay of B over the events that both newly detect. Positive: A responds later."""
    d = [a["delay"] - b["delay"] for a, b in zip(records_a, records_b, strict=True)
         if a["observable"] and a["new_activation"] and b["new_activation"]]
    return float(np.mean(d)) if d else np.nan
